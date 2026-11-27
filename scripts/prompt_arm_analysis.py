"""Results of the S2 prompt arm (review item 3). No model calls.

Input : results/auto_grades.csv (Qwen grades, scripts/auto_grade.py),
        results/graded_answers.csv (October ChatGPT grades),
        results/run_main.jsonl (S2 strict, October), results/run_s2_drift.jsonl
        (S2 strict re-asked, November), results/run_s2_fallback.jsonl (S2 fallback, November).
Output: results/prompt_arm.md

Plan fixed in NOTES.md before the runs ("Prompt arm for S2 — written BEFORE any run").
Primary: S2 strict vs S2 fallback, per-question key-point fraction, both graded by the
same automatic grader: exact sign test + 95% bootstrap CI (10,000 resamples, seed 42).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_analyses import holm, table  # noqa: E402

RNG = np.random.default_rng(42)
B = 10_000
ABSTAIN = "not enough evidence"   # same rule as the paper (IV-D)
RUNS = {"strict_oct": "run_main.jsonl", "strict_nov": "run_s2_drift.jsonl",
        "fallback_nov": "run_s2_fallback.jsonl"}
LABEL = {"strict_oct": "S2 original prompt (Oct)", "strict_nov": "S2 original prompt (Nov re-run)",
         "fallback_nov": "S2 fallback prompt (Nov)"}


def answers(run_file: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(ROOT / "results" / run_file)]
    d = pd.DataFrame([{"question_id": r["id"], "answer": r["answer"]} for r in rows
                      if r["system"] == "kg"])
    d["abstain"] = d.answer.str.lower().str.contains(ABSTAIN)
    return d


def boot_mean_ci(x: np.ndarray) -> tuple[float, float]:
    bs = [RNG.choice(x, len(x)).mean() for _ in range(B)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def sign_test(d: pd.Series) -> tuple[int, int, int, float]:
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return w, l, int((d == 0).sum()), stats.binomtest(w, w + l, 0.5).pvalue if w + l else 1.0


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def main() -> None:
    ag_all = pd.read_csv(ROOT / "results/auto_grades.csv")
    ag = ag_all[ag_all.system == "kg"]
    arms = {}
    for k, f in RUNS.items():
        g = ag[ag.run_file == f].set_index("question_id")
        a = answers(f).set_index("question_id")
        arms[k] = a.join(g[["hit", "total", "wrong", "harmful"]], how="inner")
        arms[k]["frac"] = arms[k].hit / arms[k].total
    md = ["# S2 prompt arm: original vs fallback prompt (review item 3)", "",
          "Made by `python scripts/prompt_arm_analysis.py`. No model calls. Plan and expected "
          "results were written in NOTES.md before the runs. Grader for this file: "
          f"`{ag.grader_model.iloc[0]}` (automatic, blind, non-OpenAI). Bootstrap: 10,000 "
          "resamples of questions, seed 42.", ""]

    # 1. Is the automatic grader usable? Compare with October ChatGPT grades, S2 original answers.
    cg = pd.read_csv(ROOT / "results/graded_answers.csv")
    cg = cg[cg.system == "kg"].set_index("question_id")
    j = arms["strict_oct"].join(cg[["hit", "wrong", "harmful"]], rsuffix="_cg", how="inner")
    rows = [{"measure": "key points hit (count)", "n": len(j),
             "exact agreement": f"{100*(j.hit == j.hit_cg).mean():.0f}%",
             "within 1 point": f"{100*((j.hit - j.hit_cg).abs() <= 1).mean():.0f}%",
             "Cohen's κ": f"{cohen_kappa_score(j.hit, j.hit_cg, weights='linear'):.2f} (linear-weighted)"}]
    for c in ("wrong", "harmful"):
        rows.append({"measure": c, "n": len(j),
                     "exact agreement": f"{100*(j[c] == j[c + '_cg']).mean():.0f}%", "within 1 point": "–",
                     "Cohen's κ": f"{cohen_kappa_score(j[c], j[c + '_cg']):.2f}"})
    md += ["## 1. Automatic grader vs ChatGPT (60 original S2 answers)", "",
           f"Key points hit: automatic {100*j.hit.sum()/j.total.sum():.1f}% vs ChatGPT "
           f"{100*j.hit_cg.sum()/j.total.sum():.1f}%. Wrong: {int(j.wrong.sum())} vs "
           f"{int(j.wrong_cg.sum())}. Harmful: {int(j.harmful.sum())} vs {int(j.harmful_cg.sum())}.", "",
           table(rows), ""]

    # 2. Drift: did the same prompt give the same answer a month later?
    o, n = arms["strict_oct"], arms["strict_nov"]
    same = (o.answer == n.reindex(o.index).answer)
    md += ["## 2. Drift check (original prompt, October vs November)", "",
           f"{int(same.sum())} of {len(o)} answers are word-for-word identical. "
           f"Abstentions: {int(o.abstain.sum())} (Oct) vs {int(n.abstain.sum())} (Nov). "
           f"Key points hit (automatic grader): {100*o.hit.sum()/o.total.sum():.1f}% vs "
           f"{100*n.hit.sum()/n.total.sum():.1f}%.", ""]

    # 3. Main result: original vs fallback prompt.
    rows, pw, ph = [], [], []
    for base in ("strict_oct", "strict_nov"):
        a, b = arms[base], arms["fallback_nov"].reindex(arms[base].index)
        d = b.frac - a.frac
        w, l, t, p = sign_test(d)
        lo, hi = boot_mean_ci(d.values)
        rows.append({"comparison": f"fallback − {LABEL[base]}", "mean diff (pts)": f"{100*d.mean():+.1f}",
                     "95% CI": f"{100*lo:+.1f} to {100*hi:+.1f}", "fallback better": w,
                     "original better": l, "ties": t, "sign test p": f"{p:.4f}"})
    summ = []
    for k in RUNS:
        a = arms[k]
        summ.append({"arm": LABEL[k], "key points hit %": f"{100*a.hit.sum()/a.total.sum():.1f}",
                     "abstentions": int(a.abstain.sum()), "wrong": int(a.wrong.sum()),
                     "harmful": int(a.harmful.sum())})
    md += ["## 3. Main result: original vs fallback prompt (same automatic grader)", "",
           table(summ), "", table(rows), ""]

    # 3b. Where did the change come from? Split by October abstention.
    abst = arms["strict_oct"].abstain
    rows = []
    for name, mask in (("18 q S2 abstained on (Oct)", abst), ("42 q S2 answered (Oct)", ~abst)):
        r = {"questions": name}
        for k in RUNS:
            a = arms[k][mask.reindex(arms[k].index).fillna(False)]
            r[LABEL[k]] = f"{100*a.hit.sum()/a.total.sum():.1f}"
        rows.append(r)
    md += ["### Split by whether S2 abstained in October (key points hit %)", "", table(rows), ""]

    # 3c. Wrong / harmful, paired exact McNemar (fallback vs October original).
    rows = []
    for c in ("wrong", "harmful"):
        a, b = arms["strict_oct"][c].astype(bool), arms["fallback_nov"][c].reindex(arms["strict_oct"].index).astype(bool)
        oa, ob, p = mcnemar(b, a)
        rows.append({"measure": c, "fallback": int(b.sum()), "original (Oct)": int(a.sum()),
                     "only fallback": oa, "only original": ob, "McNemar p": f"{p:.3f}"})
    for r, padj in zip(rows, holm([float(r["McNemar p"]) for r in rows])):
        r["p (Holm, 2 tests)"] = f"{padj:.3f}"
    md += ["### Wrong and harmful answers (fallback vs original, October)", "", table(rows), ""]

    # 4. S1 vs S2 under the same automatic grader (S1's prompt has no evidence, so the
    #    fallback wording does not change it; its October answers are reused).
    s1 = ag_all[(ag_all.system == "plain") & (ag_all.run_file == "run_main.jsonl")].set_index("question_id")
    if len(s1):
        s1 = s1.assign(frac=s1.hit / s1.total)
        cited = {r["id"]: bool(r["cited"]) for r in map(json.loads, open(ROOT / "results/run_s2_fallback.jsonl"))
                 if r["system"] == "kg"}
        rows = []
        for k in ("strict_oct", "fallback_nov"):
            d = (arms[k].frac - s1.frac.reindex(arms[k].index)).dropna()
            w, l, t, p = sign_test(d)
            lo, hi = boot_mean_ci(d.values)
            rows.append({"comparison": f"{LABEL[k]} − S1 plain", "mean diff (pts)": f"{100*d.mean():+.1f}",
                         "95% CI": f"{100*lo:+.1f} to {100*hi:+.1f}", "S2 better": w, "S1 better": l,
                         "ties": t, "sign test p": f"{p:.4f}"})
        fb = arms["fallback_nov"]
        used = pd.Series(fb.index.map(cited), index=fb.index).astype(bool)
        md += ["## 4. S1 plain vs S2, same automatic grader", "",
               f"S1 plain (October answers): {100*s1.hit.sum()/s1.total.sum():.1f}% key points hit, "
               f"{int(s1.wrong.sum())} wrong, {int(s1.harmful.sum())} harmful.", "", table(rows), "",
               f"With the fallback prompt S2 cited at least one KG fact in {int(used.sum())} of 60 answers "
               f"({100*fb[used].hit.sum()/fb[used].total.sum():.1f}% key points hit) and none in "
               f"{int((~used).sum())} ({100*fb[~used].hit.sum()/fb[~used].total.sum():.1f}%).", ""]

    md += ["## 5. Context only: October ChatGPT grades for the other systems", "",
           "Not comparable with the tables above (different grader and, for S1/S3/S4, the "
           "original prompt). S1 plain 82.8%, S2 KG 51.3%, S3 RAG 78.2%, S4 KG+RAG 75.6% "
           "key points hit (ChatGPT). On the same 60 S2 answers the automatic grader gave "
           f"{100*j.hit.sum()/j.total.sum():.1f}% (section 1).", ""]

    (ROOT / "results/prompt_arm.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
