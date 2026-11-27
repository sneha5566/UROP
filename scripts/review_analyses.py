"""Extra analyses asked for in the supervisor's manuscript review (no new LLM calls).

Input : results/graded_answers.csv, results/run_main.jsonl, grading/*.xlsx,
        grading/human_check.xlsx, data/questions/questions.csv
Output: results/review_analyses.md

Covers: bootstrap CIs + paired TOST (M3), S2 abstention split (M6), Cohen's kappa on the
human spot-check (M4), excluding answers that mention "evidence" (blinding leak),
macro vs micro coverage, a post-training-cutoff subset (M7, approximated by source year), and
paired exact McNemar tests + bootstrap CIs on the wrong-statement and harmful rates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
SYS = ["plain", "kg", "rag", "kg_rag"]
NAME = {"plain": "S1 plain", "kg": "S2 KG", "rag": "S3 RAG", "kg_rag": "S4 KG+RAG"}
RNG = np.random.default_rng(42)
B = 10_000
# gpt-oss-120b model card: knowledge cutoff June 2024. Sources dated 2025+ are treated as
# "probably after the cutoff" (an approximation: a new guideline does not always change the answer).
CUTOFF_YEAR = 2025
TOST_MARGINS = [0.05, 0.10]  # equivalence margins on per-question key-point fraction
PAIRS = [("plain", "rag"), ("plain", "kg_rag"), ("rag", "kg_rag"), ("plain", "kg"), ("kg_rag", "kg")]


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def micro(g: pd.DataFrame) -> float:
    return 100 * g.hit.sum() / g.total.sum()


def macro(g: pd.DataFrame) -> float:
    return 100 * (g.hit / g.total).mean()


def boot_ci(g: pd.DataFrame, fn) -> tuple[float, float]:
    """Resample questions (not answers) with replacement; 95% percentile CI."""
    qs = g.question_id.unique()
    by_q = {q: d for q, d in g.groupby("question_id")}
    vals = [fn(pd.concat([by_q[q] for q in RNG.choice(qs, len(qs))])) for _ in range(B)]
    return tuple(np.percentile(vals, [2.5, 97.5]))


def paired_frac(g: pd.DataFrame, a: str, b: str) -> pd.Series:
    w = g.assign(f=g.hit / g.total).pivot(index="question_id", columns="system", values="f")
    return (w[a] - w[b]).dropna()


def tost(d: pd.Series, m: float) -> float:
    """Paired TOST: p-value for 'mean difference lies inside (-m, +m)'."""
    n, mu, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p_low = 1 - stats.t.cdf((mu + m) / se, n - 1)
    p_high = stats.t.cdf((mu - m) / se, n - 1)
    return max(p_low, p_high)


def table(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main() -> None:
    g = pd.read_csv(ROOT / "results/graded_answers.csv")
    runs = pd.DataFrame([json.loads(l) for l in open(ROOT / "results/run_main.jsonl")])
    runs = runs.rename(columns={"id": "question_id"})[["question_id", "system", "answer"]]
    g = g.merge(runs, on=["question_id", "system"])
    g["abstain"] = g.answer.str.lower().str.contains("not enough evidence")
    sheets = pd.concat([pd.read_excel(ROOT / f"grading/grade_{d}.xlsx") for d in ["T2D", "HTN", "CAD"]])
    leak_rows = set(sheets.loc[sheets.answer_text.str.lower().str.contains("evidence"), "row_id"])
    g["leak"] = g.row_id.isin(leak_rows)
    q = pd.read_csv(ROOT / "data/questions/questions.csv")
    q["src_year"] = q.source.str.findall(r"(20\d\d)").apply(lambda l: max(map(int, l)) if l else 0)
    g = g.merge(q[["id", "src_year"]], left_on="question_id", right_on="id")

    md = ["# Extra analyses for the manuscript review",
          "",
          "All numbers come from the existing 240 graded answers (Groq `openai/gpt-oss-120b`, "
          "temperature 0, graded by ChatGPT). No new model calls were made. "
          "Made by `python scripts/review_analyses.py`. Bootstrap: 10,000 resamples of questions, seed 42.",
          ""]

    # 1. Micro vs macro with CIs (M3 + metric comment)
    rows = []
    for s in SYS:
        d = g[g.system == s]
        lo, hi = boot_ci(d, micro)
        lo2, hi2 = boot_ci(d, macro)
        rows.append({"system": NAME[s], "micro %": f"{micro(d):.1f}", "micro 95% CI": f"{lo:.1f}–{hi:.1f}",
                     "macro %": f"{macro(d):.1f}", "macro 95% CI": f"{lo2:.1f}–{hi2:.1f}"})
    md += ["## 1. Key points hit: micro vs macro, with 95% bootstrap CIs (M3, metric)",
           "", "micro = all hits / all key points; macro = mean of each question's fraction.", "",
           table(rows), ""]

    # 2. Paired differences: CI + TOST (M3)
    rows = []
    for a, b in PAIRS:
        d = paired_frac(g, a, b)
        bs = [RNG.choice(d.values, len(d)).mean() for _ in range(B)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r = {"comparison": f"{NAME[a]} − {NAME[b]}", "mean diff (pts)": f"{100*d.mean():+.1f}",
             "95% CI": f"{100*lo:+.1f} to {100*hi:+.1f}",
             "Wilcoxon p": f"{stats.wilcoxon(d[d != 0]).pvalue:.3f}" if (d != 0).sum() else "–"}
        for m in TOST_MARGINS:
            p = tost(d, m)
            r[f"TOST ±{int(m*100)} pts p"] = f"{p:.3f}" + (" (equiv.)" if p < 0.05 else "")
        rows.append(r)
    md += ["## 2. Paired differences per question, equivalence test (M3)",
           "", "Difference in per-question key-point fraction, in percentage points. "
           "TOST p < 0.05 means the difference is shown to lie inside the margin (equivalent).", "",
           table(rows), ""]

    # 3. Abstention split (M6)
    rows = []
    s2 = g[g.system == "kg"]
    answered_q = set(s2.loc[~s2.abstain, "question_id"])
    for s in SYS:
        d = g[g.system == s]
        rows.append({"system": NAME[s], "all 60 q": f"{micro(d):.1f}",
                     f"{len(answered_q)} q where S2 answered": f"{micro(d[d.question_id.isin(answered_q)]):.1f}",
                     f"{60-len(answered_q)} q where S2 abstained": f"{micro(d[~d.question_id.isin(answered_q)]):.1f}"})
    md += ["## 3. S2 abstention split (M6)", "",
           f"S2 said 'not enough evidence' on {s2.abstain.sum()} questions. Key points hit %:", "",
           table(rows), ""]

    # 4. Kappa on human spot-check (M4)
    h = pd.read_excel(ROOT / "grading/human_check.xlsx")
    h = h[["row_id", "key_points_hit", "wrong_statement", "harmful"]].rename(
        columns={"harmful": "harmful_human"}).merge(g, on="row_id")
    yn = lambda s: s.astype(str).str.lower().str.startswith(("y", "t"))
    rows = []
    for col, hc, gc, w in [("key points hit (count)", "key_points_hit", "hit", "linear"),
                           ("wrong statement", "wrong_statement", "wrong", None),
                           ("harmful", "harmful_human", "harmful", None)]:
        hv = h[hc].astype(int) if w else yn(h[hc])
        gv = h[gc].astype(int) if w else h[gc].astype(bool)
        agree = (hv.values == gv.values).mean()
        k = cohen_kappa_score(hv, gv, weights=w) if len(set(hv) | set(gv)) > 1 else float("nan")
        rows.append({"column": col, "n": len(h), "exact agreement": f"{100*agree:.0f}%",
                     "Cohen's κ": f"{k:.2f}" + (" (linear-weighted)" if w else "")})
    md += ["## 4. Human vs ChatGPT grader agreement (M4)", "", table(rows), ""]

    # 5. Blinding leak (moderate issue)
    leak_q = set(g.loc[g.leak, "question_id"])
    rows = []
    for s in SYS:
        d = g[g.system == s]
        rows.append({"system": NAME[s], "all 60 q": f"{micro(d):.1f}",
                     f"drop leaky answers only": f"{micro(d[~d.leak]):.1f}",
                     f"drop whole questions ({60-len(leak_q)} left)": f"{micro(d[~d.question_id.isin(leak_q)]):.1f}"})
    md += ["## 5. Excluding answers that mention 'evidence' (blinding leak)", "",
           f"{g.leak.sum()} graded answer texts (after citation stripping) contain the word 'evidence' "
           f"({', '.join(f'{NAME[s]}: {n}' for s, n in g[g.leak].system.value_counts().items())}), "
           f"spread over {len(leak_q)} questions.", "", table(rows), ""]

    # 6. Post-cutoff subset (M7)
    late = g.src_year >= CUTOFF_YEAR
    rows = []
    for s in SYS:
        d = g[g.system == s]
        rows.append({"system": NAME[s], f"source ≥ {CUTOFF_YEAR} ({d[late[d.index]].question_id.nunique()} q)": f"{micro(d[late[d.index]]):.1f}",
                     f"source ≤ {CUTOFF_YEAR-1} ({d[~late[d.index]].question_id.nunique()} q)": f"{micro(d[~late[d.index]]):.1f}",
                     "wrong % (≥ 2025)": f"{100*d[late[d.index]].wrong.mean():.1f}",
                     "wrong % (≤ 2024)": f"{100*d[~late[d.index]].wrong.mean():.1f}"})
    d13 = paired_frac(g[late], "plain", "rag")
    md += ["## 6. Questions whose reference source post-dates the model's training cutoff (M7, approximate)", "",
           f"gpt-oss-120b's stated knowledge cutoff is June 2024. Questions are split by the newest year in their "
           f"`source` column. This is only an approximation: we did not check whether the correct answer actually "
           f"changed in the newer guideline.", "", table(rows), "",
           f"S1 − S3 on the ≥ {CUTOFF_YEAR} subset: {100*d13.mean():+.1f} pts "
           f"(S1 better on {(d13>0).sum()}, S3 better on {(d13<0).sum()}, ties {(d13==0).sum()}).", ""]

    # 7. Wrong and harmful rates, paired (review item 5: "also test the wrong and harmful rates").
    # Placed last so the shared RNG gives sections 1-6 exactly the same numbers as before.
    md += ["## 7. Wrong-statement and harmful rates, paired tests", "",
           "Same five comparisons as Table II. Exact McNemar test = two-sided binomial test on the "
           "questions where only one of the two systems was marked yes (discordant pairs). "
           "Holm correction over the five comparisons, separately for each outcome. "
           "CI = 95% bootstrap CI of the difference in rate (percentage points), resampling questions.", ""]
    for col in ["wrong", "harmful"]:
        w = g.pivot(index="question_id", columns="system", values=col).astype(int)
        rows, ps = [], []
        for a, b in PAIRS:
            only_a, only_b = int(((w[a] == 1) & (w[b] == 0)).sum()), int(((w[a] == 0) & (w[b] == 1)).sum())
            p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            diff = (w[a] - w[b]).values
            bs = [RNG.choice(diff, len(diff)).mean() for _ in range(B)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ps.append(p)
            rows.append({"comparison": f"{NAME[a]} − {NAME[b]}", f"{col} A": int(w[a].sum()),
                         f"{col} B": int(w[b].sum()), "only A": only_a, "only B": only_b,
                         "diff (pts)": f"{100*diff.mean():+.1f}", "95% CI": f"{100*lo:+.1f} to {100*hi:+.1f}",
                         "McNemar p": f"{p:.3f}"})
        for r, ph in zip(rows, holm(ps)):
            r["p (Holm)"] = f"{ph:.3f}"
        md += [f"### {col} (yes out of 60 answers per system)", "", table(rows), ""]

    (ROOT / "results/review_analyses.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
