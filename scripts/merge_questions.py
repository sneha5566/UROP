"""Merge the team's question drafts into one questions.csv, checking them first.

Usage:
    python scripts/merge_questions.py                 # check + write questions.csv
    python scripts/merge_questions.py --check-links   # also run the entity linker (loads the KG)

Input:  every *.csv in config.yaml `questions.drafts_dir` (one per disease),
        columns: id, disease, type, question, reference_answer, key_points, source.
Output: `questions.out_csv` (rows in file-name order, then draft order), with the
        disease written as our code's key (e.g. "Type 2 Diabetes Mellitus" ->
        type_2_diabetes, mapping in config.yaml `questions.disease_names`).

Checks (every problem is printed with file + line; nothing is fixed silently):
    - header is exactly the 7 columns; every row has 7 values, none empty,
      no leading/trailing spaces
    - disease name is in the mapping, and the same in the whole file
    - ids unique across all files, and start with that disease's prefix
    - type is one of the allowed types
    - key_points has 2-4 items separated by " | ", none empty
    - no duplicate / near-duplicate questions (all pairs, across files too):
      word-based similarity >= questions.near_duplicate_ratio is a problem.
      The 5 closest pairs by MEANING (bge embeddings) are also printed for a
      human to judge; they do not block, because "same topic" questions (e.g.
      two albuminuria questions for two diseases) can be legitimately similar.
If any check fails, questions.csv is NOT written and the exit code is 1.
Blank lines are skipped (and reported as a note, not a problem).
Re-run whenever a draft changes.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg.loader import _abs, load_config  # noqa: E402

Problem = tuple[str, int | None, str]       # (file name, line number, message)


def read_draft(path: Path) -> tuple[list[str], list[tuple[int, list[str]]], int]:
    """Header, (line number, values) per non-blank row, number of blank lines skipped.
    Line numbers count physical lines in the file (1 = first line)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header, rows, blanks = None, [], 0
        start = 1
        for values in reader:
            line, start = start, reader.line_num + 1   # a quoted value may span lines
            if not any(v.strip() for v in values):
                blanks += 1
            elif header is None:
                header = values
            else:
                rows.append((line, values))
    return header or [], rows, blanks


def _norm(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", q.lower()).strip()


def near_duplicates(questions: list[tuple[str, str]], threshold: int) -> list[tuple[float, str, str]]:
    """All question pairs, most similar first: (ratio, id_a, id_b).
    token_sort_ratio ignores word order, so a reworded question still scores high."""
    from rapidfuzz import fuzz

    pairs = [(fuzz.token_sort_ratio(_norm(qa), _norm(qb)), a, b)
             for (a, qa), (b, qb) in combinations(questions, 2)]
    return sorted(pairs, reverse=True)


def check_and_merge(drafts: list[Path], qc: dict) -> tuple[list[dict], list[Problem], list[str], list]:
    """Validate all drafts. Output: merged rows, problems, notes, closest question pairs."""
    cols, types = qc["columns"], set(qc["types"])
    sep = qc["key_points_sep"]
    problems: list[Problem] = []
    notes: list[str] = []
    merged: list[dict] = []
    where: dict[str, tuple[str, int]] = {}      # id -> (file, line) of first use
    for path in drafts:
        name = path.name
        header, rows, blanks = read_draft(path)
        if blanks:
            notes.append(f"{name}: {blanks} blank line(s) skipped")
        if header != cols:
            problems.append((name, None, f"header {header} != expected {cols}"))
            continue
        file_diseases = Counter()
        for line, values in rows:
            def bad(msg: str) -> None:
                problems.append((name, line, msg))

            if len(values) != len(cols):
                bad(f"{len(values)} values, expected {len(cols)}")
                continue
            row = dict(zip(cols, values))
            for c, v in row.items():
                if not v.strip():
                    bad(f"column '{c}' is empty")
                elif v != v.strip():
                    bad(f"column '{c}' has leading/trailing spaces")
            rid = row["id"]
            if rid in where:
                bad(f"duplicate id {rid} (first in {where[rid][0]} line {where[rid][1]})")
            else:
                where[rid] = (name, line)
            file_diseases[row["disease"]] += 1
            key = qc["disease_names"].get(row["disease"])
            if key is None:
                bad(f"unknown disease name {row['disease']!r}; add it to config.yaml "
                    f"questions.disease_names")
            elif not re.fullmatch(rf"{qc['id_prefixes'][key]}-?\d+", rid):
                bad(f"id {rid!r} does not match prefix {qc['id_prefixes'][key]} for {key}")
            if row["type"] not in types:
                bad(f"type {row['type']!r} not in {sorted(types)}")
            items = row["key_points"].split(sep)
            if not qc["key_points_min"] <= len(items) <= qc["key_points_max"]:
                bad(f"key_points has {len(items)} item(s), expected "
                    f"{qc['key_points_min']}-{qc['key_points_max']} separated by {sep!r}")
            elif any(not i.strip() for i in items):
                bad("key_points has an empty item")
            merged.append({**row, "disease": key or row["disease"],
                           "_file": name, "_line": line})
        if len(file_diseases) > 1:
            problems.append((name, None, f"mixed disease names in one file: {dict(file_diseases)}"))

    pairs = near_duplicates([(r["id"], r["question"]) for r in merged], qc["near_duplicate_ratio"])
    loc = {r["id"]: (r["_file"], r["_line"]) for r in merged}
    for ratio, a, b in pairs:
        if ratio < qc["near_duplicate_ratio"]:
            break
        problems.append((loc[a][0], loc[a][1], f"question {a} is a near-duplicate of {b} "
                         f"({loc[b][0]} line {loc[b][1]}), similarity {ratio:.0f}"))
    return merged, problems, notes, pairs


def closest_by_meaning(rows: list[dict], cfg: dict, top: int = 5) -> list[tuple[float, str, str]]:
    """Most similar question pairs by cosine similarity of the retrieval embeddings."""
    import numpy as np

    from src.rag.index import get_model

    model = get_model(cfg["retrieval"]["docs"]["embedding_model"])
    v = model.encode([r["question"] for r in rows], normalize_embeddings=True)
    sim = v @ v.T
    pairs = [(float(sim[i, j]), rows[i]["id"], rows[j]["id"])
             for i, j in combinations(range(len(rows)), 2)]
    return sorted(pairs, reverse=True)[:top]


def summary_table(rows: list[dict], diseases: list[str], types: list[str]) -> str:
    """Questions per disease x type, as a plain-text table with totals."""
    n = Counter((r["disease"], r["type"]) for r in rows)
    w = max(len(d) for d in diseases + ["total"])
    head = f"{'':{w}} " + " ".join(f"{t[:12]:>12}" for t in types) + f" {'total':>6}"
    lines = [head]
    for d in diseases + ["total"]:
        cells = [sum(n[(x, t)] for x in diseases) if d == "total" else n[(d, t)] for t in types]
        lines.append(f"{d:{w}} " + " ".join(f"{c:>12}" for c in cells) + f" {sum(cells):>6}")
    return "\n".join(lines)


def check_links(rows: list[dict], cfg: dict) -> None:
    """Run the entity linker on every question; count (a) no links, (b) only disease
    seeds, (c) at least one other entity, and list the (a) and (b) questions."""
    from src.kg.loader import load_graph
    from src.linking.entity_linker import link

    graph = load_graph(cfg)
    none, disease_only = [], []
    for r in rows:
        links = link(r["question"], graph, cfg)
        if not links:
            none.append(r)
        elif all(m["disease"] for m in links):
            disease_only.append(r)
    other = len(rows) - len(none) - len(disease_only)
    print(f"\n[links] {len(rows)} questions: (a) nothing linked {len(none)}, "
          f"(b) only the disease {len(disease_only)}, (c) at least one other entity {other}")
    print("[links] (the systems still start KG retrieval from the questions.csv disease "
          "for (a) and (b))")
    print(f"[links] NO entity linked ({len(none)}):")
    for r in none:
        print(f"  {r['id']:7} {r['question']}")
    print(f"[links] only the disease itself linked ({len(disease_only)}; KG retrieval starts "
          f"from the disease node only, no top-up unless a lifestyle term matches):")
    for r in disease_only:
        print(f"  {r['id']:7} {r['question']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check-links", action="store_true", help="also run the entity linker")
    args = ap.parse_args(argv)
    cfg = load_config()
    qc = cfg["questions"]
    drafts = sorted(_abs(qc["drafts_dir"]).glob("*.csv"))
    if not drafts:
        print(f"no drafts in {qc['drafts_dir']}")
        return 1
    rows, problems, notes, pairs = check_and_merge(drafts, qc)
    print(f"[merge] {len(drafts)} draft files, {len(rows)} rows")
    for n in notes:
        print(f"[note] {n}")
    used = sorted({k for k in qc["disease_names"] if any(
        r["disease"] == qc["disease_names"][k] for r in rows)})
    for k in used:
        print(f"[note] disease name {k!r} -> {qc['disease_names'][k]}")
    print("[merge] closest question pairs (token_sort_ratio):")
    for ratio, a, b in pairs[:5]:
        print(f"  {ratio:5.1f}  {a} / {b}")
    print("[merge] closest question pairs by meaning (cosine; for human review, not blocking):")
    for sim, a, b in closest_by_meaning(rows, cfg):
        print(f"  {sim:5.3f}  {a} / {b}")
    if problems:
        print(f"\n[merge] {len(problems)} PROBLEM(S); {qc['out_csv']} NOT written:")
        for f, line, msg in problems:
            print(f"  {f}{f' line {line}' if line else ''}: {msg}")
        return 1
    out = _abs(qc["out_csv"])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=qc["columns"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] no problems; wrote {len(rows)} questions to {qc['out_csv']}\n")
    print(summary_table(rows, list(qc["id_prefixes"]), qc["types"]))
    if args.check_links:
        check_links(rows, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
