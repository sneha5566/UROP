"""Big vs small model (review item M2), on the questions BOTH runs answered for all 4 systems.

Usage:
    python scripts/compare_models.py
Input : results/run_main.jsonl (gpt-oss-120b), results/run_small.jsonl (gpt-oss-20b),
        results/graded_answers.csv (grades of the big run),
        grading_small/grade_*.xlsx + key_DO_NOT_OPEN.csv (grades of the small run; rows
        without a grade yet are skipped, so this works on partial grading).
Output: results/model_comparison.md
Part A needs no grading (refusals, citations, length). Part B appears once grades exist.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYS = ["plain", "kg", "rag", "kg_rag"]
NAME = {"plain": "S1 plain", "kg": "S2 KG", "rag": "S3 RAG", "kg_rag": "S4 KG+RAG"}
RUNS = {"big (120b)": "results/run_main.jsonl", "small (20b)": "results/run_small.jsonl"}
RNG = np.random.default_rng(42)


def load(path: str) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in open(ROOT / path) if l.strip()])


def table(df: pd.DataFrame) -> str:
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def common_questions(runs: dict[str, pd.DataFrame]) -> list[str]:
    sets = [set(d.groupby("id").system.nunique().loc[lambda s: s == 4].index) for d in runs.values()]
    return sorted(set.intersection(*sets))


def small_grades() -> pd.DataFrame:
    """Graded rows of grading_small*/ joined to each folder's own key (ungraded rows dropped).
    Row ids repeat across folders (HTN-001 in both), so each folder is joined separately."""
    parts = []
    for out in [ROOT / "grading_small", ROOT / "grading_small_part2"]:
        key_path = out / "key_DO_NOT_OPEN.csv"
        if not key_path.exists():
            continue
        key = pd.read_csv(key_path, dtype=str)
        sheets = pd.concat([pd.read_excel(out / f, dtype=object) for f in key.file.unique() if (out / f).exists()])
        parts.append(sheets.merge(key, on="row_id"))
    if not parts:
        return pd.DataFrame()
    g = pd.concat(parts).dropna(subset=["key_points_hit"])
    if g.empty:
        return pd.DataFrame()
    yes = lambda s: s.astype(str).str.strip().str.lower().str.startswith("y")
    return pd.DataFrame({"question_id": g.question_id, "system": g.system,
                         "hit": g.key_points_hit.astype(int), "total": g.key_points_total.astype(int),
                         "wrong": yes(g.wrong_statement), "harmful": yes(g.harmful)})


def main() -> None:
    runs = {k: load(v) for k, v in RUNS.items()}
    qs = common_questions(runs)
    md = ["# Big vs small model (M2)", "",
          f"Same questions, KG facts, abstracts, prompts and settings; only the model differs "
          f"(Groq `openai/gpt-oss-120b` vs `openai/gpt-oss-20b`, temperature 0). "
          f"Compared on the **{len(qs)} questions** that both runs answered with all 4 systems. "
          f"Made by `python scripts/compare_models.py`.", ""]

    # Part A: no grading needed
    rows = []
    for m, d in runs.items():
        d = d[d.id.isin(qs)]
        for s in SYS:
            x = d[d.system == s]
            rows.append({"model": m, "system": NAME[s], "n": len(x),
                         "says 'not enough evidence'": int(x.answer.str.lower().str.contains("not enough evidence").sum()),
                         "cites ≥1 item": int((x.cited.str.len() > 0).sum()),
                         "invented citation": int((x.cited_invalid.str.len() > 0).sum()),
                         "mean words": round(x.answer.str.split().str.len().mean())})
    md += ["## A. Answer statistics (no grading needed)", "", table(pd.DataFrame(rows)), ""]
    small_all = runs["small (20b)"]
    md += [f"Small-model run: {len(small_all)} answers saved over {small_all.id.nunique()} questions. "
           "Answers Groq rejected because the model's JSON broke the required format are not saved "
           "(see the run log); questions missing any system are left out of the comparison.", ""]

    # Part B: grades
    big = pd.read_csv(ROOT / "results/graded_answers.csv")[["question_id", "system", "hit", "total", "wrong", "harmful"]]
    small = small_grades()
    if small.empty:
        md += ["## B. Accuracy", "", "Not available yet: `grading_small/` has no grades.", ""]
    else:
        # Keep only questions graded for all 4 systems in the small run (paired comparison).
        full = small.groupby("question_id").system.nunique().loc[lambda s: s == 4].index
        gq = sorted(set(full) & set(qs))
        rows = []
        for s in SYS:
            r = {"system": NAME[s]}
            for m, g in [("big", big), ("small", small)]:
                x = g[(g.system == s) & g.question_id.isin(gq)]
                r[f"{m}: key points %"] = f"{100 * x.hit.sum() / x.total.sum():.1f}"
                r[f"{m}: wrong %"] = f"{100 * x.wrong.mean():.1f}"
            rows.append(r)
        md += ["## B. Accuracy on graded questions", "",
               f"{len(gq)} questions graded for all 4 systems in the small run. Big-run grades are the "
               "earlier ChatGPT grades; small-run grades are new.", "", table(pd.DataFrame(rows)), ""]
        # Does retrieval help? S3/S4 minus S1, per model, paired per question with bootstrap CI.
        rows = []
        for m, g in [("big (120b)", big), ("small (20b)", small)]:
            w = g[g.question_id.isin(gq)].assign(f=lambda d: d.hit / d.total) \
                .pivot_table(index="question_id", columns="system", values="f")
            for s in ["kg", "rag", "kg_rag"]:
                d = (w[s] - w["plain"]).dropna().values
                bs = [RNG.choice(d, len(d)).mean() for _ in range(10_000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append({"model": m, "comparison": f"{NAME[s]} − S1 plain",
                             "mean diff (pts)": f"{100 * d.mean():+.1f}",
                             "95% CI": f"{100 * lo:+.1f} to {100 * hi:+.1f}",
                             "better / worse / tie": f"{(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()}"})
        md += ["## C. Does evidence help? (each system minus plain, same model)", "",
               "Positive = adding evidence helped that model.", "", table(pd.DataFrame(rows)), ""]

    (ROOT / "results/model_comparison.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
