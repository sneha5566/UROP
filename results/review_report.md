# Response to the manuscript review: what changes when we apply the cheap fixes

Date: 2026-11-18. All numbers below come from the **existing** 240 graded answers
(Groq `openai/gpt-oss-120b`, temperature 0, graded by ChatGPT). No new model runs, no new grading.
Full tables: `results/review_analyses.md` (made by `scripts/review_analyses.py`).

## Bottom line

**The main conclusions do not change.** The plain LLM (S1) is still the best or tied for best on
every cut of the data. Retrieval (S3/S4) does not beat it anywhere, and that includes the questions
based on guidelines newer than the model. Three things *do* change, and all three make the paper
more accurate:

1. **S1 vs S3 should not be described as "statistically indistinguishable."** S1 is about 5 points
   ahead. The 95% CI for the paired difference (+0.4 to +9.7) just excludes zero. The
   difference is also *equivalent* within a ±10-point margin, but not within ±5 points.
   Suggested wording: *"S1 scored slightly higher than S3 (+4.7 points, 95% CI +0.4 to +9.7); the
   two are equivalent within a 10-point margin (TOST p = 0.015)."*
2. **S2 (KG only) is much better than its 51% headline when it actually answers.** It reaches 72.5%
   on the 42 questions it attempts. Most of the gap to the other systems comes from the abstain
   instruction.
3. **The grader agreement is weaker than "95%" suggests for key points.** Weighted κ = 0.76 is
   "substantial", but exact agreement on the key-point count is 65%. For *harmful*, κ is 0 even though
   agreement is 95%, because there was only one harmful case in the 20-row sample.

## Item by item

### M3: equivalence test and confidence intervals (done)

| system | key points hit % | 95% CI |
|---|---|---|
| S1 plain | 82.8 | 77.3–87.9 |
| S2 KG | 51.3 | 41.0–61.3 |
| S3 RAG | 78.2 | 71.7–84.1 |
| S4 KG+RAG | 75.6 | 68.8–81.7 |

| comparison | mean diff (pts) | 95% CI | equivalent within ±10? |
|---|---|---|---|
| S1 − S3 | +4.7 | +0.4 to +9.7 | yes (p = 0.015) |
| S1 − S4 | +7.4 | +3.3 to +11.7 | no; S1 is better |
| S3 − S4 | +2.6 | −2.5 to +7.5 | yes (p = 0.003) |

**Change from before:** the old sign test discarded the 48 ties and gave p = 0.146 for S1 vs S3. The
CI uses every question and puts S1 slightly ahead. S1 > S4 and S1, S4 > S2 still hold.

### M6: abstention confound (done)

| system | all 60 q | 42 q where S2 answered | 18 q where S2 abstained |
|---|---|---|---|
| S1 plain | 82.8 | 83.8 | 80.3 |
| S2 KG | **51.3** | **72.5** | 1.4 |
| S3 RAG | 78.2 | 80.2 | 73.2 |
| S4 KG+RAG | 75.6 | 79.0 | 67.6 |

**Change:** on a like-for-like comparison (the 42 questions S2 answered) the KG-only gap to S1 drops
from 31 points to 11 points. The 18 abstention questions are also hard for the other systems (S4 falls
to 67.6%), which suggests the KG simply has nothing useful for them. Suggestion: report both columns in Table I.

### M4: grader agreement as Cohen's κ (done)

| column | n | exact agreement | Cohen's κ |
|---|---|---|---|
| key points hit (count 0–N) | 20 | 65% | 0.76 (linear-weighted) |
| wrong statement | 20 | 95% | 0.77 |
| harmful | 20 | 95% | 0.00 |

In plain words: on wrong statements, agreement is good (κ 0.77). On key points it is substantial,
but ChatGPT tends to give one more point than the human. **Harmful** can't be judged: in the
20-row sample ChatGPT marked nothing harmful and the human marked one row. When a category is
this rare, κ falls to 0 even at 95% agreement. Report that the harmful column was not validated.

### Blinding leak (done)

After citations are stripped, 38 of 240 answer texts still contain the word "evidence"
(S2: 26, S4: 6, S3: 5, S1: 1). Most of the S2 ones are the "not enough evidence" abstentions.

| system | all | drop the 38 answers | drop their 30 questions entirely |
|---|---|---|---|
| S1 plain | 82.8 | 82.5 | 82.5 |
| S2 KG | 51.3 | 74.8 | 72.5 |
| S3 RAG | 78.2 | 78.9 | 80.8 |
| S4 KG+RAG | 75.6 | 75.8 | 77.5 |

**Change:** none for S1/S3/S4. The ranking is the same. S2 rises only because removing these rows
mostly removes its abstentions (same effect as M6). So the leak did not bias the grader against
retrieval systems.

### Macro vs micro coverage (done)

Macro (per-question mean) is within 0.4 points of micro for every system (S1 82.6, S2 51.4, S3 77.9,
S4 75.3). **No change.**

### M7: questions newer than the model's training cutoff (done, approximately)

We assumed the cutoff is June 2024 (**check this against the gpt-oss model card before
quoting it**). We marked a question as "post-cutoff" if its reference source is from 2025 or 2026.
That covers 44 of the 60 questions, because most references are the 2025/2026 guidelines.

| system | source ≥ 2025 (44 q) | source ≤ 2024 (16 q) |
|---|---|---|
| S1 plain | 81.0 | 87.5 |
| S2 KG | 51.1 | 51.6 |
| S3 RAG | 77.0 | 81.2 |
| S4 KG+RAG | 76.4 | 73.4 |

**No positive finding.** On the newer-guideline questions S1 still leads S3 (S1 better on 6, S3 better
on 3, 35 ties). All systems score a bit lower on the newer questions, which fits the cutoff idea, but
retrieval does not close the gap. That is probably because our PubMed abstracts are not
guidelines. **Caveat:** we split by the guideline's year. We did *not* check whether the answer actually
changed in the new guideline. Doing that by hand (comparing old vs new guideline per question) is
what the professor really asked for, and it would give a smaller, sharper subset.

## Not done (needs new model runs, new people, or more time)

| item | why not done here |
|---|---|
| M1 clinician review | needs a clinician |
| M2 weaker model (gpt-oss-20b) | needs 240 new answers + 240 new grades |
| M4 second judge from another model family | needs 240 new grades |
| M5 recency-restricted corpus, S2 fallback prompt, k ablations | each needs new runs + grading |
| M8 claim-level grounding | needs claim splitting + checking (planned module M7) |
| Public benchmark (MedQA/PubMedQA) | new runs |
| Severity-graded wrong statements | needs re-grading |

## Text changes you can make now

- Replace "statistically indistinguishable" with the M3 wording above.
- Table I: add the "42 answered" column for S2, and the 95% CIs.
- Add κ values and say that *harmful* was not validated.
- Name the grader model, version and date in III-G (we have not recorded these. Fill them in from
  the ChatGPT account used).
- Label Table III (per question type, 12 questions each) as descriptive only.
- Limitations: mention the post-cutoff analysis and that retrieval did not help even there.
