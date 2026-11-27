# Failure taxonomy (review item 12)

Made by `python scripts/failure_taxonomy.py` from the stored answers and ChatGPT grades. No model calls. A failure = missed at least one key point or marked wrong. Tags can overlap, so a row can sum to more than its failures. `abstention` and `kg_gap` are automatic; `flat_fact` and `outdated_abstract` are rule matches that still need a human to confirm (column `human_tag` in `results/failure_taxonomy.csv`). Rules are in the script's docstring.

| system | failed / 60 | abstention | kg_gap | flat_fact | outdated_abstract | no_rule |
|---|---|---|---|---|---|---|
| S1 plain | 31 / 60 | 0 | 0 | 0 | 0 | 31 |
| S2 KG | 47 / 60 | 18 | 22 | 6 | 0 | 11 |
| S3 RAG | 35 / 60 | 1 | 0 | 0 | 5 | 29 |
| S4 KG+RAG | 39 / 60 | 1 | 18 | 3 | 5 | 17 |

Total failed answers: 152 of 240.
