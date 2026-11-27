# S2 prompt arm: original vs fallback prompt (review item 3)

Made by `python scripts/prompt_arm_analysis.py`. No model calls. Plan and expected results were written in NOTES.md before the runs. Grader for this file: `qwen/qwen3.8-27b` (automatic, blind, non-OpenAI). Bootstrap: 10,000 resamples of questions, seed 42.

## 1. Automatic grader vs ChatGPT (60 original S2 answers)

Key points hit: automatic 43.7% vs ChatGPT 51.3%. Wrong: 5 vs 9. Harmful: 3 vs 5.

| measure | n | exact agreement | within 1 point | Cohen's κ |
|---|---|---|---|---|
| key points hit (count) | 60 | 72% | 97% | 0.81 (linear-weighted) |
| wrong | 60 | 93% | – | 0.68 |
| harmful | 60 | 97% | – | 0.73 |

## 2. Drift check (original prompt, October vs November)

9 of 60 answers are word-for-word identical. Abstentions: 18 (Oct) vs 17 (Nov). Key points hit (automatic grader): 43.7% vs 44.1%.

## 3. Main result: original vs fallback prompt (same automatic grader)

| arm | key points hit % | abstentions | wrong | harmful |
|---|---|---|---|---|
| S2 original prompt (Oct) | 43.7 | 18 | 5 | 3 |
| S2 original prompt (Nov re-run) | 44.1 | 17 | 4 | 3 |
| S2 fallback prompt (Nov) | 77.3 | 0 | 6 | 2 |

| comparison | mean diff (pts) | 95% CI | fallback better | original better | ties | sign test p |
|---|---|---|---|---|---|---|
| fallback − S2 original prompt (Oct) | +33.6 | +23.8 to +43.6 | 33 | 2 | 25 | 0.0000 |
| fallback − S2 original prompt (Nov re-run) | +32.8 | +22.8 to +42.9 | 33 | 2 | 25 | 0.0000 |

### Split by whether S2 abstained in October (key points hit %)

| questions | S2 original prompt (Oct) | S2 original prompt (Nov re-run) | S2 fallback prompt (Nov) |
|---|---|---|---|
| 18 q S2 abstained on (Oct) | 0.0 | 15.5 | 78.9 |
| 42 q S2 answered (Oct) | 62.3 | 56.3 | 76.6 |

### Wrong and harmful answers (fallback vs original, October)

| measure | fallback | original (Oct) | only fallback | only original | McNemar p | p (Holm, 2 tests) |
|---|---|---|---|---|---|---|
| wrong | 6 | 5 | 4 | 3 | 1.000 | 1.000 |
| harmful | 2 | 3 | 1 | 2 | 1.000 | 1.000 |

## 4. S1 plain vs S2, same automatic grader

S1 plain (October answers): 81.5% key points hit, 1 wrong, 0 harmful.

| comparison | mean diff (pts) | 95% CI | S2 better | S1 better | ties | sign test p |
|---|---|---|---|---|---|---|
| S2 original prompt (Oct) − S1 plain | -37.8 | -47.5 to -28.2 | 1 | 37 | 22 | 0.0000 |
| S2 fallback prompt (Nov) − S1 plain | -4.2 | -8.5 to +0.0 | 6 | 13 | 41 | 0.1671 |

With the fallback prompt S2 cited at least one KG fact in 21 of 60 answers (69.0% key points hit) and none in 39 (81.8%).

## 5. Context only: October ChatGPT grades for the other systems

Not comparable with the tables above (different grader and, for S1/S3/S4, the original prompt). S1 plain 82.8%, S2 KG 51.3%, S3 RAG 78.2%, S4 KG+RAG 75.6% key points hit (ChatGPT). On the same 60 S2 answers the automatic grader gave 43.7% (section 1).
