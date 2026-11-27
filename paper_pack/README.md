# Paper pack

Everything needed to write the report, without reading code. Start with
`summary_for_report.md`.

| File | What it is | Use it for |
|---|---|---|
| `summary_for_report.md` | One page: dataset sizes, model, main scores, grader check, main findings, limitations | The backbone of the Results, Discussion and Limitations sections |
| `method_notes.md` | Plain-English description of every step (knowledge graph, PubMed search, linking, fact ranking, the four systems, questions, grading) and why each choice was made | The Methods section |
| `scores.md` | All score tables: overall, per disease, per question type, question-by-question comparisons (sign tests), answer statistics | Results tables; checking any number |
| `examples.md` | Four worked examples, each with the question, all four answers (shortened) and what happened | Illustrative examples / case studies in the Discussion |
| `figures/key_points_per_system.png` | Bar chart: % of key points covered, per system | Main results figure |
| `figures/wrong_statements_per_system.png` | Bar chart: % of answers with a wrong statement, per system | Results figure |
| `figures/key_points_by_disease.png` | Grouped bar chart: % of key points covered, per system and disease | Results figure (per-disease breakdown) |
| `questions.csv` | The 60 team-written questions (opens in Excel) | Appendix; describing the question set |

**Columns in `questions.csv`:** `id` (e.g. T2D005), `disease`, `type` (one of
five question types), `question`, `reference_answer` (the team's expected answer),
`key_points` (2–4 points a good answer should cover, separated by `|`), `source`
(the guideline the answer is based on).

**Names used throughout.** S1 plain = model alone; S2 KG = model + knowledge-graph
facts; S3 RAG = model + PubMed abstracts; S4 KG+RAG = model + both. T2D = type 2
diabetes, HTN = hypertension, CAD = coronary artery disease.

**Notes.**
- The tables and summaries were copied from the project, so they sometimes mention
  a file or script name (e.g. `run_main.jsonl`, `make_report.py`). You can ignore
  those; they only say where a number came from.
- All model answers are research outputs, not medical advice. Do not quote an
  answer's medical content as fact.
- Please do not add numbers that are not in these files; ask the team if something
  is missing.
