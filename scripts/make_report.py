"""Final score tables and figures from the graded benchmark answers. No API calls.

Usage:
    python scripts/make_report.py

Input:  the filled grading files + key (same as scripts/score_grades.py, which does
        the checking), data/questions/questions.csv (disease, type per question),
        results/run_main.jsonl (answers, citations).
Output: results/scores.md           tables: overall, per disease, per question type,
                                    paired sign test vs plain, answer statistics
        results/graded_answers.csv  one row per answer: grades joined with question + system
        results/figures/*.png       key points per system, wrong statements per system,
                                    key points per system by disease

Stops (exit 1) if score_grades' checks find any problem, so tables are only made
from complete, valid grades.
"""

from __future__ import annotations

import json
import re
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score_grades import check_grades, summarise  # noqa: E402
from src.kg.loader import _abs, load_config  # noqa: E402

LABELS = {"plain": "S1 plain", "kg": "S2 KG", "rag": "S3 RAG", "kg_rag": "S4 KG+RAG"}
DISEASE_LABELS = {"type_2_diabetes": "Type 2 diabetes", "hypertension": "Hypertension",
                  "coronary_artery_disease": "Coronary artery disease"}
LABEL_RE = re.compile(r"F\d+|PMID:\d+")
# Categorical colours, fixed order (dataviz reference palette, light mode).
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_graded(cfg: dict) -> pd.DataFrame:
    """Checked grades joined with key (question_id) and questions.csv (disease, type)."""
    gc = cfg["grading"]
    out = _abs(gc["out_dir"])
    key = pd.read_csv(out / gc["key_file"], dtype=str)
    sheets = {f: pd.read_excel(out / f, dtype=object) for f in key["file"].unique() if (out / f).exists()}
    graded, problems, _ = check_grades(sheets, key, cfg["questions"]["key_points_sep"])
    if problems:
        print("\n".join(problems))
        sys.exit("Grading files have problems (see scripts/score_grades.py). No report written.")
    reasons = pd.concat([s[["row_id", "reason"]] for s in sheets.values() if "reason" in s.columns])
    q = pd.read_csv(_abs("data/questions/questions.csv"), dtype=str)[["id", "disease", "type"]]
    g = (graded.merge(key[["row_id", "question_id"]], on="row_id")
         .merge(q, left_on="question_id", right_on="id").drop(columns="id")
         .merge(reasons, on="row_id", how="left"))
    return g


def md_table(df: pd.DataFrame) -> str:
    """DataFrame -> GitHub markdown table (no extra dependency like tabulate)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def score_table(g: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    t = summarise(g, systems)
    t["system"] = t["system"].map(LABELS)
    return t.rename(columns={"key_points_hit_%": "key points hit %", "wrong_statement_%": "wrong statement %",
                             "harmful_%": "harmful %"})


def wide(g: pd.DataFrame, systems: list[str], by: str, col: str, names: dict | None = None) -> pd.DataFrame:
    """One row per value of `by`, one column per system, cell = summarise()[col]."""
    rows = []
    for v, sub in g.groupby(by, sort=False):
        s = summarise(sub, systems).set_index("system")[col]
        rows.append({by: (names or {}).get(v, v), "n questions": sub["question_id"].nunique(),
                     **{LABELS[k]: s[k] for k in systems}})
    return pd.DataFrame(rows)


def sign_test(g: pd.DataFrame, a: str, b: str) -> dict:
    """Paired two-sided exact sign test on per-question key-point fraction, a vs b.

    Each question gives one pair (same question, two systems). Ties are dropped.
    Output: wins for a, wins for b, ties, p-value.
    """
    frac = g.assign(f=g["hit"] / g["total"]).pivot(index="question_id", columns="system", values="f")
    d = frac[a] - frac[b]
    wa, wb, ties = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    n, k = wa + wb, min(wa, wb)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a": a, "b": b, "wins_a": wa, "wins_b": wb, "ties": ties, "p": p}


def answer_stats(run_file: Path, systems: list[str]) -> pd.DataFrame:
    """Per system: answers citing anything, invented labels, 'not enough evidence', mean words/tokens."""
    rows = [json.loads(line) for line in open(run_file)]
    out = []
    for s in systems:
        r = [x for x in rows if x["system"] == s]
        out.append({"system": LABELS[s], "n": len(r),
                    "cite >= 1 item": sum(bool(x["cited"]) for x in r),
                    # only label-shaped ones: "[Lp(a)]" in CAD011's text is also listed as invalid
                    "invented citation": sum(any(LABEL_RE.fullmatch(c) for c in x["cited_invalid"]) for x in r),
                    "says 'not enough evidence'": sum("not enough evidence" in x["answer"].lower() for x in r),
                    "mean words": round(sum(len(x["answer"].split()) for x in r) / len(r)),
                    "mean tokens": round(sum(x["usage"]["total_tokens"] for x in r) / len(r))})
    return pd.DataFrame(out)


def _style(ax, ylabel: str, ymax: float) -> None:
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)


def bar_chart(values: pd.Series, title: str, ylabel: str, ymax: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.bar([LABELS[s] for s in values.index], values.values, color=COLOURS[0], width=0.6)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values.values], padding=3, color=INK)
    _style(ax, ylabel, ymax)
    ax.set_title(title, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def grouped_chart(df: pd.DataFrame, systems: list[str], title: str, path: Path) -> None:
    """df: rows = diseases (column 'disease'), columns = system labels."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    width = 0.26
    for i, (_, r) in enumerate(df.iterrows()):
        xs = [j + (i - 1) * width for j in range(len(systems))]
        vals = [r[LABELS[s]] for s in systems]
        bars = ax.bar(xs, vals, width=width - 0.02, color=COLOURS[i], label=r["disease"])
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], padding=2, fontsize=8, color=INK)
    ax.set_xticks(range(len(systems)), [LABELS[s] for s in systems])
    _style(ax, "% of key points hit", 100)
    ax.set_title(title, color=INK, loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    systems = cfg["systems"]["ids"]
    g = load_graded(cfg)
    res = _abs(cfg["paths"]["results_dir"])
    figs = res / "figures"
    figs.mkdir(exist_ok=True)
    g.sort_values(["question_id", "system"]).to_csv(res / "graded_answers.csv", index=False)

    overall = score_table(g, systems)
    kp_dis = wide(g, systems, "disease", "key_points_hit_%", DISEASE_LABELS)
    wr_dis = wide(g, systems, "disease", "wrong_statement_%", DISEASE_LABELS)
    kp_type = wide(g, systems, "type", "key_points_hit_%")
    wr_type = wide(g, systems, "type", "wrong_statement_%")
    tests = pd.DataFrame([sign_test(g, "plain", s) for s in systems[1:]]
                         + [sign_test(g, "kg_rag", "kg"), sign_test(g, "kg_rag", "rag")])
    tests["a"], tests["b"] = tests["a"].map(LABELS), tests["b"].map(LABELS)
    tests = tests.rename(columns={"a": "system A", "b": "system B", "wins_a": "A wins", "wins_b": "B wins"})
    tests["p"] = tests["p"].map(lambda p: f"{p:.3f}" if p >= 0.001 else "< 0.001")
    stats = answer_stats(_abs(cfg["grading"]["results_file"]), systems)

    md = f"""# Scores (60 questions x 4 systems = {len(g)} graded answers)

Made by `python scripts/make_report.py` from the blind grading files (graded by
ChatGPT; a human re-graded 20 rows, 95% agreement on each column, see NOTES.md).
Model for all answers: Groq `openai/gpt-oss-120b`, temperature 0.

- **key points hit %** = all key points hit / all key points, pooled over the answers.
- **wrong statement %** = % of answers with at least one wrong statement.
- **harmful %** = % of answers marked harmful.

## Overall, per system

{md_table(overall)}

## Key points hit %, per disease

{md_table(kp_dis)}

## Wrong statement %, per disease

{md_table(wr_dis)}

## Key points hit %, per question type (4 questions per type per disease)

{md_table(kp_type)}

## Wrong statement %, per question type

{md_table(wr_type)}

## Paired comparison (sign test)

For each question, compare the fraction of key points hit by two systems on the
*same* question. "wins" = questions where that system scored higher; ties are
dropped. Two-sided exact sign test. 60 questions; no correction for doing 5 tests.

{md_table(tests)}

## Answer statistics (from `results/run_main.jsonl`, not from the grades)

"invented citation" = the answer cites an `[F..]` or `[PMID:..]` label that was not in
its evidence (S4: HTN009 cites PMID:27884284, which it was not shown).

{md_table(stats)}
"""
    (res / "scores.md").write_text(md)

    s = summarise(g, systems).set_index("system")
    bar_chart(s["key_points_hit_%"], "Key points hit, per system (60 questions each)",
              "% of key points hit", 100, figs / "key_points_per_system.png")
    bar_chart(s["wrong_statement_%"], "Answers with a wrong statement, per system (60 each)",
              "% of answers", max(25, s["wrong_statement_%"].max() * 1.3), figs / "wrong_statements_per_system.png")
    grouped_chart(kp_dis, systems, "Key points hit, per system and disease (20 questions each)",
                  figs / "key_points_by_disease.png")
    print(md)
    print("Wrote", res / "scores.md", res / "graded_answers.csv", "and 3 figures in", figs)


if __name__ == "__main__":
    main()
