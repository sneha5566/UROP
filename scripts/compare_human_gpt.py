"""Compare the human spot-check grades with ChatGPT's grades on the same rows.

Usage:
    python scripts/compare_human_gpt.py            # all spot-check rows must be filled
    python scripts/compare_human_gpt.py --partial  # skip rows not filled yet

Input:  `grading.human_check_file` (filled by a human; made by
        scripts/make_human_check.py) + the ChatGPT-graded grade_*.xlsx files,
        joined by row_id (config.yaml `grading:`).
Output: printed % agreement per column over the compared rows:
        key_points_hit (agrees if |human - ChatGPT| <= grading.hit_tolerance),
        wrong_statement and harmful (agree if the same yes/no), plus the
        row_ids that disagree, so they can be looked at. No per-system scores.

Checks (problem -> no agreement printed, exit 1): every spot-check row_id is
in a grading file; human key_points_hit is a whole number between 0 and the
number of key points; yes/no columns are yes/no; ChatGPT's row is fully graded;
a row is fully filled or (with --partial) fully empty.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_grades import _blank, _int  # noqa: E402
from src.kg.loader import _abs, load_config  # noqa: E402

COLS = ["key_points_hit", "wrong_statement", "harmful"]
YES_NO = ("wrong_statement", "harmful")


def _clean(r, label: str, rid: str, n_kp: int, problems: list[str]) -> dict | None:
    """Parsed {hit, wrong_statement, harmful} for one row, or None (problem added)."""
    hit = _int(r["key_points_hit"])
    yn = {c: str(r[c]).strip().lower() for c in YES_NO}
    bad = []
    if hit is None or not 0 <= hit <= n_kp:
        bad.append(f"key_points_hit must be a whole number 0..{n_kp} (got {r['key_points_hit']!r})")
    bad += [f"{c} must be yes/no (got {r[c]!r})" for c, v in yn.items() if v not in ("yes", "no")]
    if bad:
        problems.extend(f"{label} {rid}: {b}" for b in bad)
        return None
    return {"key_points_hit": hit, **yn}


def compare(human: pd.DataFrame, gpt: pd.DataFrame, kp_sep: str, tolerance: int,
            partial: bool = False) -> tuple[pd.DataFrame, list[str], int]:
    """Join human and ChatGPT grades by row_id.

    Input: human spot-check sheet, all ChatGPT grading sheets concatenated,
           key-point separator, hit tolerance, partial flag.
    Output: (one row per compared row_id with a bool column per COLS = agree,
             problems, number of rows skipped as unfilled).
    """
    problems, out, skipped = [], [], 0
    gpt = gpt.assign(row_id=gpt["row_id"].astype(str).str.strip()).set_index("row_id")
    ids = human["row_id"].astype(str).str.strip()
    for d in sorted(ids[ids.duplicated()].unique()):
        problems.append(f"human {d}: row_id appears more than once")
    for rid, (_, h) in zip(ids, human.iterrows()):
        if rid not in gpt.index:
            problems.append(f"human {rid}: row_id not in any grading file")
            continue
        empty = [c for c in COLS if _blank(h[c])]
        if len(empty) == len(COLS) and partial:
            skipped += 1
            continue
        if empty:
            problems.append(f"human {rid}: not filled: {', '.join(empty)}")
            continue
        g = gpt.loc[rid]
        if any(_blank(g[c]) for c in COLS):
            problems.append(f"ChatGPT {rid}: not fully graded in the grading file")
            continue
        n_kp = len([k for k in str(g["key_points"]).split(kp_sep) if k.strip()])
        hh = _clean(h, "human", rid, n_kp, problems)
        gg = _clean(g, "ChatGPT", rid, n_kp, problems)
        if hh is None or gg is None:
            continue
        out.append({"row_id": rid,
                    "key_points_hit": abs(hh["key_points_hit"] - gg["key_points_hit"]) <= tolerance,
                    **{c: hh[c] == gg[c] for c in YES_NO}})
    return pd.DataFrame(out, columns=["row_id"] + COLS), problems, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true", help="skip spot-check rows not filled yet")
    args = ap.parse_args()

    cfg = load_config()
    gc = cfg["grading"]
    out = _abs(gc["out_dir"])
    key = pd.read_csv(out / gc["key_file"], dtype=str)
    human = pd.read_excel(out / gc["human_check_file"], dtype=object)
    gpt = pd.concat([pd.read_excel(out / f, dtype=object) for f in sorted(key["file"].unique())])

    res, problems, skipped = compare(human, gpt, cfg["questions"]["key_points_sep"],
                                     gc["hit_tolerance"], args.partial)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        print(f"{len(problems)} problem(s); fix the files and re-run. No agreement printed.")
        sys.exit(1)
    print(f"Compared rows: {len(res)} of {len(human)}" + (f" ({skipped} not filled, skipped)" if skipped else ""))
    if res.empty:
        return
    for c in COLS:
        rule = f"within {gc['hit_tolerance']}" if c == "key_points_hit" else "same yes/no"
        dis = res.loc[~res[c], "row_id"].tolist()
        print(f"{c:16s} agreement {100 * res[c].mean():5.1f}%  ({res[c].sum()}/{len(res)}, {rule})"
              + (f"  disagree: {', '.join(dis)}" if dis else ""))


if __name__ == "__main__":
    main()
