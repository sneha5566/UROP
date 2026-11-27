# M2: does evidence help a weaker model? (gpt-oss-120b vs gpt-oss-20b)

Date: 2026-11-18. Full tables: `results/model_comparison.md` (`python scripts/compare_models.py`).

## Setup
- Same 4 systems, questions, KG facts, abstracts, prompts and settings (temperature 0); only the
  model changed: Groq `openai/gpt-oss-120b` (big, earlier run) vs `openai/gpt-oss-20b` (small, new run).
- Small run: 175 answers over 44 questions (Groq's 200k tokens/day limit stopped a full 60).
- **Compared on 42 questions** answered by both models with all 4 systems and graded:
  19 coronary artery disease, 11 hypertension, 12 type 2 diabetes.
  Left out: CAD010 (the small model's reply failed Groq's JSON format check twice, so S2/S3 have no answer)
  and HTN001 (not graded).
- Grading: blind sheets, graded by ChatGPT with the same instructions as before. The big-model grades
  are the earlier ones; the small-model grades were done on 2026-11-18 (model name: _fill in_).

## Results (42 questions)

| system | big: key points % | small: key points % | big: wrong % | small: wrong % |
|---|---|---|---|---|
| S1 plain | 84.3 | 75.9 | 9.5 | 19.0 |
| S2 KG | 53.6 | 46.4 | 14.3 | 26.2 |
| S3 RAG | 77.7 | 71.1 | 14.3 | 16.7 |
| S4 KG+RAG | 74.1 | 71.1 | 11.9 | 23.8 |

How much does adding evidence change the score, compared with the same model answering alone (S1)?

| evidence added | big (120b) | small (20b) |
|---|---|---|
| S3 RAG − S1 | −6.7 pts (CI −13.5 to −0.8) | −5.0 pts (CI −13.1 to +3.0) |
| S4 KG+RAG − S1 | **−10.5 pts (CI −16.3 to −5.0)** | **−4.8 pts (CI −11.3 to +1.8)** |
| S2 KG − S1 | −30.4 pts | −29.4 pts |

## What this means
1. **The small model is weaker**: about 8 points lower on plain answers (75.9 vs 84.3), and it makes about twice
   as many wrong statements (19.0% vs 9.5%).
2. **Evidence still does not beat the plain model**, even for the small model. No system with evidence scores
   higher than S1.
3. **But evidence hurts the small model less.** For the big model, adding KG+abstracts *significantly* lowers
   the score (−10.5 points, CI excludes zero). For the small model the drop halves (−4.8) and is no longer
   significant. With RAG, the small model's wrong-statement rate (16.7%) is also slightly lower than its
   plain rate (19.0%).
4. **The trend matches the professor's idea (retrieval matters more for weaker models), but it is weak.**
   The two models' confidence intervals overlap, so with 42 questions we cannot claim a real interaction.
   Honest wording: *"the cost of adding evidence was smaller for the weaker model (−4.8 vs −10.5 points),
   a trend consistent with a model-strength × retrieval interaction, but not statistically confirmed with
   42 questions."*
5. KG-only (S2) is equally poor for both models (−30 points), so its problem is the KG evidence and the
   abstain rule, not model size.

## Caveats
- The small-model grades come from a newer ChatGPT session than the big-model grades; small grading
  differences could shift numbers by a few points.
- 42 questions, not 60; hypertension has 11 instead of 12.
- The small model failed the answer format on 1 question (CAD010); the big model never did.
