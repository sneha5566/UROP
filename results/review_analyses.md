# Extra analyses for the manuscript review

All numbers come from the existing 240 graded answers (Groq `openai/gpt-oss-120b`, temperature 0, graded by ChatGPT). No new model calls were made. Made by `python scripts/review_analyses.py`. Bootstrap: 10,000 resamples of questions, seed 42.

## 1. Key points hit: micro vs macro, with 95% bootstrap CIs (M3, metric)

micro = all hits / all key points; macro = mean of each question's fraction.

| system | micro % | micro 95% CI | macro % | macro 95% CI |
|---|---|---|---|---|
| S1 plain | 82.8 | 77.3–87.9 | 82.6 | 77.2–87.8 |
| S2 KG | 51.3 | 41.0–61.3 | 51.4 | 41.1–61.3 |
| S3 RAG | 78.2 | 71.7–84.1 | 77.9 | 71.4–83.9 |
| S4 KG+RAG | 75.6 | 68.8–81.7 | 75.3 | 68.6–81.7 |

## 2. Paired differences per question, equivalence test (M3)

Difference in per-question key-point fraction, in percentage points. TOST p < 0.05 means the difference is shown to lie inside the margin (equivalent).

| comparison | mean diff (pts) | 95% CI | Wilcoxon p | TOST ±5 pts p | TOST ±10 pts p |
|---|---|---|---|---|---|
| S1 plain − S3 RAG | +4.7 | +0.4 to +9.7 | 0.051 | 0.453 | 0.015 (equiv.) |
| S1 plain − S4 KG+RAG | +7.4 | +3.3 to +11.7 | 0.001 | 0.866 | 0.109 |
| S3 RAG − S4 KG+RAG | +2.6 | -2.5 to +7.5 | 0.124 | 0.183 | 0.003 (equiv.) |
| S1 plain − S2 KG | +31.2 | +20.8 to +41.9 | 0.000 | 1.000 | 1.000 |
| S4 KG+RAG − S2 KG | +23.9 | +13.8 to +34.6 | 0.000 | 1.000 | 0.994 |

## 3. S2 abstention split (M6)

S2 said 'not enough evidence' on 18 questions. Key points hit %:

| system | all 60 q | 42 q where S2 answered | 18 q where S2 abstained |
|---|---|---|---|
| S1 plain | 82.8 | 83.8 | 80.3 |
| S2 KG | 51.3 | 72.5 | 1.4 |
| S3 RAG | 78.2 | 80.2 | 73.2 |
| S4 KG+RAG | 75.6 | 79.0 | 67.6 |

## 4. Human vs ChatGPT grader agreement (M4)

| column | n | exact agreement | Cohen's κ |
|---|---|---|---|
| key points hit (count) | 20 | 65% | 0.76 (linear-weighted) |
| wrong statement | 20 | 95% | 0.77 |
| harmful | 20 | 95% | 0.00 |

## 5. Excluding answers that mention 'evidence' (blinding leak)

38 graded answer texts (after citation stripping) contain the word 'evidence' (S2 KG: 26, S4 KG+RAG: 6, S3 RAG: 5, S1 plain: 1), spread over 30 questions.

| system | all 60 q | drop leaky answers only | drop whole questions (30 left) |
|---|---|---|---|
| S1 plain | 82.8 | 82.5 | 82.5 |
| S2 KG | 51.3 | 74.8 | 72.5 |
| S3 RAG | 78.2 | 78.9 | 80.8 |
| S4 KG+RAG | 75.6 | 75.8 | 77.5 |

## 6. Questions whose reference source post-dates the model's training cutoff (M7, approximate)

gpt-oss-120b's stated knowledge cutoff is June 2024. Questions are split by the newest year in their `source` column. This is only an approximation: we did not check whether the correct answer actually changed in the newer guideline.

| system | source ≥ 2025 (44 q) | source ≤ 2024 (16 q) | wrong % (≥ 2025) | wrong % (≤ 2024) |
|---|---|---|---|---|
| S1 plain | 81.0 | 87.5 | 9.1 | 6.2 |
| S2 KG | 51.1 | 51.6 | 11.4 | 25.0 |
| S3 RAG | 77.0 | 81.2 | 11.4 | 6.2 |
| S4 KG+RAG | 76.4 | 73.4 | 6.8 | 18.8 |

S1 − S3 on the ≥ 2025 subset: +4.2 pts (S1 better on 6, S3 better on 3, ties 35).

## 7. Wrong-statement and harmful rates, paired tests

Same five comparisons as Table II. Exact McNemar test = two-sided binomial test on the questions where only one of the two systems was marked yes (discordant pairs). Holm correction over the five comparisons, separately for each outcome. CI = 95% bootstrap CI of the difference in rate (percentage points), resampling questions.

### wrong (yes out of 60 answers per system)

| comparison | wrong A | wrong B | only A | only B | diff (pts) | 95% CI | McNemar p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| S1 plain − S3 RAG | 5 | 6 | 2 | 3 | -1.7 | -10.0 to +5.0 | 1.000 | 1.000 |
| S1 plain − S4 KG+RAG | 5 | 6 | 4 | 5 | -1.7 | -11.7 to +8.3 | 1.000 | 1.000 |
| S3 RAG − S4 KG+RAG | 6 | 6 | 3 | 3 | +0.0 | -8.3 to +8.3 | 1.000 | 1.000 |
| S1 plain − S2 KG | 5 | 9 | 4 | 8 | -6.7 | -18.3 to +5.0 | 0.388 | 1.000 |
| S4 KG+RAG − S2 KG | 6 | 9 | 3 | 6 | -5.0 | -15.0 to +5.0 | 0.508 | 1.000 |

### harmful (yes out of 60 answers per system)

| comparison | harmful A | harmful B | only A | only B | diff (pts) | 95% CI | McNemar p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| S1 plain − S3 RAG | 1 | 2 | 0 | 1 | -1.7 | -5.0 to +0.0 | 1.000 | 1.000 |
| S1 plain − S4 KG+RAG | 1 | 2 | 1 | 2 | -1.7 | -8.3 to +3.3 | 1.000 | 1.000 |
| S3 RAG − S4 KG+RAG | 2 | 2 | 1 | 1 | +0.0 | -5.0 to +5.0 | 1.000 | 1.000 |
| S1 plain − S2 KG | 1 | 5 | 1 | 5 | -6.7 | -15.0 to +0.0 | 0.219 | 1.000 |
| S4 KG+RAG − S2 KG | 2 | 5 | 1 | 4 | -5.0 | -11.7 to +1.7 | 0.375 | 1.000 |
