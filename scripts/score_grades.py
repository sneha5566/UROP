"""Score the filled-in blind grading files, per system.

Usage:
    python scripts/score_grades.py             # all rows must be graded
    python scripts/score_grades.py --partial   # skip rows with no grade yet (progress check)

Input:  the grade_*.xlsx files named in `grading.key_file` (in `grading.out_dir`,
        made by scripts/make_grading_files.py and filled in by the graders) + the key.
Output: printed table, one line per system (order of config.yaml systems.ids):
        n graded, % key points hit (sum of hits / sum of key points, over all
        answers), % answers with a wrong statement, % answers marked harmful.

Checks (every problem printed with file + row_id; any problem -> no table, exit 1):
    - row_ids in the files == row_ids in the key for that file (none missing, extra, duplicated)
    - key_points_hit and key_points_total whole numbers, 0 <= hit <= total, total >= 1
    - wrong_statement and harmful are "yes" or "no" (any case, spaces ignored)
    - a row is either fully graded or (with --partial) fully empty; "reason" is optional
Notes (printed, do not block): key_points_total different from the number of
key points in the key_points column.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg.loader import _abs, load_config  # noqa: E402

REQUIRED = ["key_points_hit", "key_points_total", "wrong_statement", "harmful"]


def _int(v) -> int | None:
    """Whole number from a cell (Excel may give 3.0 or "3"), else None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else None


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""


def check_grades(sheets: dict[str, pd.DataFrame], key: pd.DataFrame, kp_sep: str,
                 partial: bool = False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate the graded sheets and join them with the key.

    Input: {file name: DataFrame of that sheet}, key DataFrame (row_id, file,
           question_id, system), key-point separator, partial flag.
    Output: (graded rows: row_id, file, system, hit, total, wrong, harmful;
             problems; notes). Callers must not score when problems is non-empty.
    """
    problems, notes, graded = [], [], []
    for fname, keyf in key.groupby("file"):
        if fname not in sheets:
            problems.append(f"{fname}: file missing")
            continue
        df = sheets[fname]
        missing_cols = [c for c in ["row_id", "key_points"] + REQUIRED if c not in df.columns]
        if missing_cols:
            problems.append(f"{fname}: missing columns {missing_cols}")
            continue
        ids = df["row_id"].astype(str).str.strip()
        for d in sorted(ids[ids.duplicated()].unique()):
            problems.append(f"{fname} {d}: row_id appears more than once")
        expected = set(keyf["row_id"])
        for m in sorted(expected - set(ids)):
            problems.append(f"{fname} {m}: row missing")
        for x in sorted(set(ids) - expected):
            problems.append(f"{fname} {x}: row_id not in the key")
        system = dict(zip(keyf["row_id"], keyf["system"]))

        for rid, (_, r) in zip(ids, df.iterrows()):
            if rid not in system:
                continue
            empty = [c for c in REQUIRED if _blank(r[c])]
            if len(empty) == len(REQUIRED) and partial:
                continue
            if empty:
                problems.append(f"{fname} {rid}: not filled: {', '.join(empty)}")
                continue
            hit, total = _int(r["key_points_hit"]), _int(r["key_points_total"])
            yn = {c: str(r[c]).strip().lower() for c in ("wrong_statement", "harmful")}
            bad = []
            if hit is None or total is None:
                bad.append("key_points_hit/total must be whole numbers")
            elif total < 1 or not 0 <= hit <= total:
                bad.append(f"need 0 <= hit <= total and total >= 1 (hit={hit}, total={total})")
            bad += [f"{c} must be yes/no (got {r[c]!r})" for c, v in yn.items() if v not in ("yes", "no")]
            if bad:
                problems.extend(f"{fname} {rid}: {b}" for b in bad)
                continue
            n_kp = len([k for k in str(r["key_points"]).split(kp_sep) if k.strip()])
            if total != n_kp:
                notes.append(f"{fname} {rid}: key_points_total={total}, but key_points lists {n_kp}")
            graded.append({"row_id": rid, "file": fname, "system": system[rid], "hit": hit,
                           "total": total, "wrong": yn["wrong_statement"] == "yes",
                           "harmful": yn["harmful"] == "yes"})
    cols = ["row_id", "file", "system", "hit", "total", "wrong", "harmful"]
    return pd.DataFrame(graded, columns=cols), problems, notes


def summarise(graded: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    """Per system: n, % key points hit (pooled), % wrong statement, % harmful."""
    rows = []
    for s in systems:
        g = graded[graded["system"] == s]
        n = len(g)
        rows.append({"system": s, "n": n,
                     "key_points_hit_%": 100 * g["hit"].sum() / g["total"].sum() if n else float("nan"),
                     "wrong_statement_%": 100 * g["wrong"].mean() if n else float("nan"),
                     "harmful_%": 100 * g["harmful"].mean() if n else float("nan")})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true", help="skip rows that have no grade yet")
    ap.add_argument("--out-dir", default=None, help="override grading.out_dir (e.g. grading_small)")
    args = ap.parse_args()

    cfg = load_config()
    gc = cfg["grading"]
    if args.out_dir:
        gc["out_dir"] = args.out_dir
    out = _abs(gc["out_dir"])
    key = pd.read_csv(out / gc["key_file"], dtype=str)
    sheets = {f: pd.read_excel(out / f, dtype=object) for f in key["file"].unique() if (out / f).exists()}

    graded, problems, notes = check_grades(sheets, key, cfg["questions"]["key_points_sep"], args.partial)
    for n in notes:
        print("note:", n)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        print(f"{len(problems)} problem(s); fix the grading files and re-run. No scores printed.")
        sys.exit(1)

    print(f"Graded answers: {len(graded)} of {len(key)}")
    table = summarise(graded, cfg["systems"]["ids"])
    print(table.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
