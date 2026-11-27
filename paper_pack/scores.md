# Scores (60 questions x 4 systems = 240 graded answers)

Made by `python scripts/make_report.py` from the blind grading files (graded by
ChatGPT; a human re-graded 20 rows, 95% agreement on each column, see NOTES.md).
Model for all answers: Groq `openai/gpt-oss-120b`, temperature 0.

- **key points hit %** = all key points hit / all key points, pooled over the answers.
- **wrong statement %** = % of answers with at least one wrong statement.
- **harmful %** = % of answers marked harmful.

## Overall, per system

| system | n | key points hit % | wrong statement % | harmful % |
|---|---|---|---|---|
| S1 plain | 60 | 82.8 | 8.3 | 1.7 |
| S2 KG | 60 | 51.3 | 15.0 | 8.3 |
| S3 RAG | 60 | 78.2 | 10.0 | 3.3 |
| S4 KG+RAG | 60 | 75.6 | 10.0 | 3.3 |

## Key points hit %, per disease

| disease | n questions | S1 plain | S2 KG | S3 RAG | S4 KG+RAG |
|---|---|---|---|---|---|
| Coronary artery disease | 20 | 86.2 | 53.8 | 82.5 | 76.2 |
| Hypertension | 20 | 86.1 | 49.4 | 79.7 | 79.7 |
| Type 2 diabetes | 20 | 75.9 | 50.6 | 72.2 | 70.9 |

## Wrong statement %, per disease

| disease | n questions | S1 plain | S2 KG | S3 RAG | S4 KG+RAG |
|---|---|---|---|---|---|
| Coronary artery disease | 20 | 5.0 | 20.0 | 10.0 | 15.0 |
| Hypertension | 20 | 15.0 | 15.0 | 15.0 | 5.0 |
| Type 2 diabetes | 20 | 5.0 | 10.0 | 5.0 | 10.0 |

## Key points hit %, per question type (4 questions per type per disease)

| type | n questions | S1 plain | S2 KG | S3 RAG | S4 KG+RAG |
|---|---|---|---|---|---|
| symptoms_or_complications | 12 | 77.1 | 47.9 | 77.1 | 75.0 |
| drugs_to_avoid_or_safety | 12 | 83.3 | 50.0 | 77.1 | 83.3 |
| treatment | 12 | 78.3 | 50.0 | 71.7 | 65.2 |
| genes_or_genetics | 12 | 89.6 | 62.5 | 79.2 | 72.9 |
| multi_hop | 12 | 85.4 | 45.8 | 85.4 | 81.2 |

## Wrong statement %, per question type

| type | n questions | S1 plain | S2 KG | S3 RAG | S4 KG+RAG |
|---|---|---|---|---|---|
| symptoms_or_complications | 12 | 0.0 | 8.3 | 8.3 | 0.0 |
| drugs_to_avoid_or_safety | 12 | 8.3 | 16.7 | 0.0 | 8.3 |
| treatment | 12 | 16.7 | 16.7 | 33.3 | 25.0 |
| genes_or_genetics | 12 | 8.3 | 8.3 | 8.3 | 0.0 |
| multi_hop | 12 | 8.3 | 25.0 | 0.0 | 16.7 |

## Paired comparison (sign test)

For each question, compare the fraction of key points hit by two systems on the
*same* question. "wins" = questions where that system scored higher; ties are
dropped. Two-sided exact sign test. 60 questions; no correction for doing 5 tests.

| system A | system B | A wins | B wins | ties | p |
|---|---|---|---|---|---|
| S1 plain | S2 KG | 32 | 6 | 22 | < 0.001 |
| S1 plain | S3 RAG | 9 | 3 | 48 | 0.146 |
| S1 plain | S4 KG+RAG | 17 | 3 | 40 | 0.003 |
| S4 KG+RAG | S2 KG | 24 | 6 | 30 | 0.001 |
| S4 KG+RAG | S3 RAG | 4 | 11 | 45 | 0.118 |

## Answer statistics (from `results/run_main.jsonl`, not from the grades)

"invented citation" = the answer cites an `[F..]` or `[PMID:..]` label that was not in
its evidence (S4: HTN009 cites PMID:27884284, which it was not shown).

| system | n | cite >= 1 item | invented citation | says 'not enough evidence' | mean words | mean tokens |
|---|---|---|---|---|---|---|
| S1 plain | 60 | 0 | 0 | 0 | 92 | 511 |
| S2 KG | 60 | 27 | 0 | 18 | 63 | 662 |
| S3 RAG | 60 | 57 | 0 | 1 | 78 | 1562 |
| S4 KG+RAG | 60 | 58 | 1 | 1 | 78 | 1710 |
