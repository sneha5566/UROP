# Big vs small model (M2)

Same questions, KG facts, abstracts, prompts and settings; only the model differs (Groq `openai/gpt-oss-120b` vs `openai/gpt-oss-20b`, temperature 0). Compared on the **43 questions** that both runs answered with all 4 systems. Made by `python scripts/compare_models.py`.

## A. Answer statistics (no grading needed)

| model | system | n | says 'not enough evidence' | cites ≥1 item | invented citation | mean words |
|---|---|---|---|---|---|---|
| big (120b) | S1 plain | 43 | 0 | 0 | 0 | 90 |
| big (120b) | S2 KG | 43 | 12 | 22 | 0 | 63 |
| big (120b) | S3 RAG | 43 | 1 | 40 | 1 | 80 |
| big (120b) | S4 KG+RAG | 43 | 1 | 41 | 1 | 78 |
| small (20b) | S1 plain | 43 | 0 | 0 | 0 | 82 |
| small (20b) | S2 KG | 43 | 13 | 20 | 0 | 51 |
| small (20b) | S3 RAG | 43 | 2 | 40 | 1 | 85 |
| small (20b) | S4 KG+RAG | 43 | 0 | 40 | 1 | 87 |

Small-model run: 175 answers saved over 44 questions. Answers Groq rejected because the model's JSON broke the required format are not saved (see the run log); questions missing any system are left out of the comparison.

## B. Accuracy on graded questions

42 questions graded for all 4 systems in the small run. Big-run grades are the earlier ChatGPT grades; small-run grades are new.

| system | big: key points % | big: wrong % | small: key points % | small: wrong % |
|---|---|---|---|---|
| S1 plain | 84.3 | 9.5 | 75.9 | 19.0 |
| S2 KG | 53.6 | 14.3 | 46.4 | 26.2 |
| S3 RAG | 77.7 | 14.3 | 71.1 | 16.7 |
| S4 KG+RAG | 74.1 | 11.9 | 71.1 | 23.8 |

## C. Does evidence help? (each system minus plain, same model)

Positive = adding evidence helped that model.

| model | comparison | mean diff (pts) | 95% CI | better / worse / tie |
|---|---|---|---|---|
| big (120b) | S2 KG − S1 plain | -30.4 | -42.9 to -18.3 | 5 / 24 / 13 |
| big (120b) | S3 RAG − S1 plain | -6.7 | -13.5 to -0.8 | 3 / 9 / 30 |
| big (120b) | S4 KG+RAG − S1 plain | -10.5 | -16.3 to -5.0 | 3 / 17 / 22 |
| small (20b) | S2 KG − S1 plain | -29.4 | -40.1 to -19.0 | 3 / 25 / 14 |
| small (20b) | S3 RAG − S1 plain | -5.0 | -13.1 to +3.0 | 8 / 12 / 22 |
| small (20b) | S4 KG+RAG − S1 plain | -4.8 | -11.3 to +1.8 | 5 / 11 / 26 |
