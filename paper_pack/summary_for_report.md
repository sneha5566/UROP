# Summary for the report

All numbers come from files in this repo (`results/scores.md`, `NOTES.md`,
`results/run_main.jsonl`). This is a research prototype, not a clinical tool.

## What we tested

Does giving an LLM a **knowledge graph (KG)** and/or **PubMed abstracts** make
its answers to medical questions better? Same model, same prompt template, same
questions for four systems: **S1 plain** (no evidence), **S2 KG** (10 KG facts),
**S3 RAG** (5 abstracts), **S4 KG+RAG** (both).

## Data and setup

| Item | Number |
|---|---|
| PrimeKG | 8,100,498 rows → **1,175,845 facts** after dropping 3 relation types and duplicates; 122,044 nodes |
| KG neighbourhood (2 hops) | T2D 32,911 · hypertension 47,773 · CAD 69,206 facts (all ranked per question) |
| PubMed abstracts | **2,954** (≈1,000 per disease, 2015–2026, English, no case reports/comments/editorials/letters) |
| Per-question PubMed top-up | up to 20 extra abstracts; 38 of 60 questions got one |
| Questions | **60**, written by the team from guidelines: 3 diseases × 5 types × 4, each with a reference answer and 2–4 key points |
| Answers | **240** (60 × 4), all generated, all graded |
| Model | Groq `openai/gpt-oss-120b`, temperature 0, reasoning effort low, seed 42; run on 2026-10-19 (178 answers) and 2026-10-24 (62), same model id; 266,698 tokens in total |
| Grading | blind (system hidden, citation labels removed, rows shuffled), by ChatGPT: key points hit, wrong statement yes/no, harmful yes/no |
| Human check | one team member re-graded 20 answers blind (5 per system) |

## Main scores

| System | Key points hit | Answers with a wrong statement | Harmful answers |
|---|---|---|---|
| S1 plain | **82.8%** | **8.3%** (5/60) | **1.7%** (1/60) |
| S2 KG | 51.3% | 15.0% (9/60) | 8.3% (5/60) |
| S3 RAG | 78.2% | 10.0% (6/60) | 3.3% (2/60) |
| S4 KG+RAG | 75.6% | 10.0% (6/60) | 3.3% (2/60) |

Paired sign test on per-question key-point fraction (60 questions, ties dropped,
no correction for 5 tests): S1 > S2 (32 vs 6 questions, p < 0.001); S1 vs S3
not significant (9 vs 3, p = 0.15); S1 > S4 (17 vs 3, p = 0.003); S4 > S2 (24 vs 6,
p = 0.001); S4 vs S3 not significant (4 vs 11, p = 0.12).

By disease, every system scored lowest on type 2 diabetes (S1: CAD 86%, HTN 86%,
T2D 76%). The ranking S1 ≥ S3 ≥ S4 > S2 holds for all three diseases except
hypertension, where S3 and S4 tie (79.7%).

## Grader reliability (ChatGPT vs human, 20 answers)

Agreement 95% (19/20) on each of: key points hit (within ±1), wrong statement,
harmful. **Caveats:** exact key-point agreement is only 65% (13/20) and ChatGPT
gave *more* points than the human in 6 of the 7 differences, so all key-point
scores are probably a little high. ChatGPT marked no answer in the 20 as harmful
and the human marked one, so "harmful" agreement is mostly chance agreement and
ChatGPT's harmful % is probably a lower bound. One human, 20 rows: each
disagreement is 5 points. We also saw one ChatGPT reason that belongs to another
question (HTN009, S1).

## Main findings

1. **Evidence did not beat the plain model on these questions.** S1 had the most
   key points and the fewest wrong and harmful answers. RAG came close (no
   significant difference); KG+RAG was significantly lower than plain.
2. **The KG alone was the weakest, mostly because it often had nothing
   relevant.** S2 said "not enough evidence" on 18/60 questions; those answers
   hit 1.4% of key points, while S2's other 42 answers hit 72.5%. The refusals
   were honest (none was marked wrong or harmful) but cost points. PrimeKG has
   no relation for things like "complication of" or "first-line treatment", and
   misses some links entirely (no SGLT2 inhibitor → heart failure edge).
3. **Flat KG facts can mislead.** PrimeKG stores "Drug — contraindication →
   disease" with no conditions (e.g. no eGFR threshold). 3 of S2's 5 harmful
   answers repeat a fact it was shown: chlorthalidone contraindicated in CKD
   (HTN020), glyburide contraindicated in kidney disease (T2D020), fendiline
   "indicated" for CAD (CAD002). When the KG fact fits the question exactly
   (metformin + kidney disease, T2D005), S2 and S4 scored 4/4.
4. **Abstracts can pull the model toward older advice.** For the general BP
   target (HTN003) S1 said < 130/80; S3 and S4, shown 2015–2018 reviews (one says
   < 140/90 for adults with diabetes), said < 140/90 and were marked harmful.
5. **Adding the KG to RAG did not help** (S4 75.6% vs S3 78.2%, not
   significant), but it repaired most of S2's gaps (S4 > S2).
6. **Citations were almost always real.** S3 and S4 cited at least one item in
   57/60 and 58/60 answers. Only **1 of 240** answers cited a label it was not
   shown (HTN009, S4: PMID:27884284; the abstract shown was 27884229 with the
   same claim, so probably a mis-copied number).

## Limitations

- **Small:** 60 questions, 12 per question type; one grader model; one human on
  20 rows. Differences of a few points are within noise.
- **Grader:** ChatGPT, not clinicians; more generous than our human on key
  points; "harmful" hardly tested. Blinding is imperfect: 23 answers (mostly S2)
  say "the provided evidence…", which reveals they were not S1.
- **Grading ignores grounding.** Citation labels were removed for blind grading,
  so the scores measure correctness/coverage, not whether claims are supported
  by the cited evidence. The planned claim-by-claim verifier (M7) was not built.
- **Questions favour the plain model.** They are textbook guideline questions
  that a large model has likely seen many times; the reference answers are the
  team's summaries of guidelines, not checked by a clinician.
- **One model**, low reasoning effort, run on two dates (same model id; every
  answer records its timestamp).
- **Retrieval limits:** 22/60 questions link only the disease in the KG (drug
  classes etc. are not PrimeKG nodes); PubMed pool is ≈1,000 abstracts per
  disease, mostly reviews, from 2015 onwards (can be out of date); only 10 facts
  and 5 abstracts shown; settings untuned.
- **Not done:** public benchmarks (MedQA, MedMCQA, PubMedQA), ablations
  (1 vs 2 hops, 3 vs 10 abstracts), KG enrichment, human rating study, demo.
