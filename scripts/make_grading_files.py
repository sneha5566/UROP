"""Make blind grading spreadsheets from the benchmark answers (no API calls).

Usage:
    python scripts/make_grading_files.py            # settings from config.yaml `grading:`
    python scripts/make_grading_files.py --force    # overwrite existing (possibly graded!) files

Input:  config.yaml `grading.results_file` (run_benchmark.py output, one json line
        per (question, system), with csv_extra.reference_answer / key_points).
Output: in `grading.out_dir`
        - grade_<prefix>.xlsx per disease (prefix from questions.id_prefixes,
          e.g. grade_T2D.xlsx). One row per answer, columns:
          row_id, question, reference_answer, key_points, answer_text,
          key_points_hit, key_points_total, wrong_statement, harmful, reason
          (the last five empty, for the grader). Rows are shuffled with a fixed
          seed so the 4 systems are mixed; nothing in the file says which
          system wrote an answer.
        - `grading.key_file`: row_id, file, question_id, system. Graders must
          not open it; scripts/score_grades.py joins it back.

Citation labels ([F3], [PMID:123], [F1, F5]) are removed from answer_text,
because only S2-S4 can cite and the label type would reveal the system.
The rest of the answer is NOT changed, so wording such as "the provided
evidence ..." can still hint at a system (see NOTES.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg.loader import _abs, load_config  # noqa: E402

GIVEN_COLS = ["row_id", "question", "reference_answer", "key_points", "answer_text"]
GRADE_COLS = ["key_points_hit", "key_points_total", "wrong_statement", "harmful", "reason"]
COLUMNS = GIVEN_COLS + GRADE_COLS
KEY_COLS = ["row_id", "file", "question_id", "system"]
COL_WIDTHS = {"row_id": 10, "question": 40, "reference_answer": 45, "key_points": 35,
              "answer_text": 80, "key_points_hit": 10, "key_points_total": 10,
              "wrong_statement": 10, "harmful": 10, "reason": 40}

# One citation label: F7, PMID:12345 (also "PMID 12345" / "PMID: 12345").
_LABEL = r"(?:F\d+|PMID:?\s*\d+)"
# A bracket holding only labels ("[F1]", "[F1, F5]", "[PMID:1; PMID:2]") plus the
# space before it. "[Lp(a)]" and other bracketed text are left alone.
_CITATION = re.compile(rf"\s*\[\s*{_LABEL}(?:\s*[,;]\s*{_LABEL})*\s*\]")
# Anything label-like still left after removal = a format we did not expect.
_LEFTOVER = re.compile(r"\[\s*F\d+|PMID", re.IGNORECASE)


def strip_citations(text: str) -> str:
    """Answer text without citation labels. Raises ValueError if a label-like
    string survives, so an unexpected citation format cannot leak into a file."""
    out = _CITATION.sub("", text)
    if _LEFTOVER.search(out):
        raise ValueError(f"citation-like text left after stripping: {out!r}")
    return out


def build(results: list[dict], prefixes: dict[str, str], seed: int
          ) -> tuple[dict[str, list[dict]], list[dict]]:
    """Grading rows per file name and the key rows.

    Input: result dicts (id, disease, system, question, answer, csv_extra),
           disease key -> id prefix, shuffle seed.
    Output: ({"grade_T2D.xlsx": [row dicts with COLUMNS], ...},
             [key dicts with KEY_COLS]). Rows of each file are shuffled with
             random.Random(seed); row_ids are numbered after shuffling, so they
             carry no information about question or system.
    """
    seen = set()
    by_disease: dict[str, list[dict]] = {}
    for r in results:
        k = (r["id"], r["system"])
        if k in seen:
            raise ValueError(f"duplicate answer for {k}")
        seen.add(k)
        if r["disease"] not in prefixes:
            raise ValueError(f"{r['id']}: no id prefix for disease {r['disease']!r}")
        by_disease.setdefault(r["disease"], []).append(r)

    files, key = {}, []
    for disease in sorted(by_disease):
        prefix = prefixes[disease]
        fname = f"grade_{prefix}.xlsx"
        items = sorted(by_disease[disease], key=lambda r: (r["id"], r["system"]))  # input order can't matter
        random.Random(seed).shuffle(items)
        rows = []
        for i, r in enumerate(items, 1):
            row_id = f"{prefix}-{i:03d}"
            rows.append({"row_id": row_id, "question": r["question"],
                         "reference_answer": r["csv_extra"]["reference_answer"],
                         "key_points": r["csv_extra"]["key_points"],
                         "answer_text": strip_citations(r["answer"]),
                         **{c: None for c in GRADE_COLS}})
            key.append({"row_id": row_id, "file": fname, "question_id": r["id"], "system": r["system"]})
        files[fname] = rows
    return files, key


def write_xlsx(path: Path, rows: list[dict], columns: list[str] = COLUMNS) -> None:
    """One sheet "grading" with `columns`: bold frozen header, wrapped text,
    yes/no dropdowns and whole-number checks on the grade columns present."""
    wb = Workbook()
    ws = wb.active
    ws.title = "grading"
    ws.append(columns)
    for row in rows:
        ws.append([row[c] for c in columns])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for i, c in enumerate(columns, 1):
        letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[letter].width = COL_WIDTHS[c]
    for r in ws.iter_rows(min_row=2):
        for cell in r:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    last = len(rows) + 1
    yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    whole = DataValidation(type="whole", operator="between", formula1="0", formula2="20", allow_blank=True)
    ws.add_data_validation(yes_no)
    ws.add_data_validation(whole)
    col = {c: ws.cell(row=1, column=i).column_letter for i, c in enumerate(columns, 1)}
    for c in ("wrong_statement", "harmful"):
        if c in col:
            yes_no.add(f"{col[c]}2:{col[c]}{last}")
    for c in ("key_points_hit", "key_points_total"):
        if c in col:
            whole.add(f"{col[c]}2:{col[c]}{last}")
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing grading files")
    ap.add_argument("--results", default=None, help="override grading.results_file (e.g. a second model's run)")
    ap.add_argument("--out-dir", default=None, help="override grading.out_dir (keep each run's files apart)")
    args = ap.parse_args()
    cfg = load_config()
    gc = cfg["grading"]
    if args.results:
        gc["results_file"] = args.results
    if args.out_dir:
        gc["out_dir"] = args.out_dir
    results_path = _abs(gc["results_file"])
    with open(results_path, encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    files, key = build(results, cfg["questions"]["id_prefixes"], gc["shuffle_seed"])

    out = _abs(gc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # The files get filled in by graders; rebuilding would wipe their grades.
    existing = [p.name for p in [out / f for f in files] + [out / gc["key_file"]] if p.exists()]
    if existing and not args.force:
        sys.exit(f"Refusing to overwrite {existing} in {out} (may contain grades). Use --force.")
    for fname, rows in files.items():
        write_xlsx(out / fname, rows)
        print(f"{out / fname}: {len(rows)} rows")
    with open(out / gc["key_file"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEY_COLS)
        w.writeheader()
        w.writerows(key)
    print(f"{out / gc['key_file']}: {len(key)} rows  (from {results_path.name}, seed {gc['shuffle_seed']})")


if __name__ == "__main__":
    main()
