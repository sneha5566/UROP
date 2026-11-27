# KG-augmented LLM for medical question answering

A university UROP research prototype. **Not a clinical tool and not medical
advice.** No patient data is used.

## What the project does

We ask whether giving a large language model (LLM) extra evidence makes its
answers to medical questions better. We cover three diseases: type 2 diabetes,
hypertension and coronary artery disease. The same model answers the same
questions in four ways:

| ID | Name | What the model is given |
|---|---|---|
| S1 | plain | only the question |
| S2 | kg | the question + 10 facts from a knowledge graph (PrimeKG) |
| S3 | rag | the question + 5 PubMed abstracts found by search |
| S4 | kg_rag | the question + the 10 facts + the 5 abstracts |

A **knowledge graph** is a big table of facts like "Metformin —
contraindication → chronic kidney disease". We use **PrimeKG** (a public
biomedical knowledge graph) and keep the part around our three diseases.
**RAG** (retrieval-augmented generation) means we search a collection of
documents (here ~3,000 PubMed abstracts, plus up to 20 extra per question) and
show the best matches to the model.

The model must cite what it uses (`[F3]` for a fact, `[PMID:12345]` for an
abstract), so we can check that every citation was really shown to it.

The team wrote 60 questions (20 per disease) with reference answers and key
points. All 240 answers (60 × 4) were graded blind: the grader did not know which
system wrote which answer. The main results are in
[`results/summary_for_report.md`](results/summary_for_report.md).

## Install

Python 3.10 or newer (we used 3.11).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a file `.env` in the repo folder (never commit it):

```
GROQ_API_KEY=...       # the LLM used for the benchmark (Groq, openai/gpt-oss-120b)
NCBI_EMAIL=you@example.com   # PubMed requires an email
NCBI_API_KEY=...       # optional, allows faster PubMed downloads
GEMINI_API_KEY=...     # optional, only if llm.provider is set to gemini
```

Download PrimeKG's `kg.csv` from Harvard Dataverse (doi:10.7910/DVN/IXA7BM)
and put it at `data/raw/dataverse_files/kg.csv`.

All settings (model, number of facts and abstracts, hop depth, rate limits,
file paths) are in `config.yaml`.

## How to run each step

Every LLM and PubMed call is cached in `data/cache/`, so running a step again
gives the same result and costs nothing.

| Step | Command | What it makes |
|---|---|---|
| 1. Clean the knowledge graph | `python -m src.kg.loader` | `data/processed/kg_clean.parquet` (1,175,845 facts) |
| 2. Download PubMed abstracts | `python -m src.rag.pubmed_fetch` | `data/raw/pubmed/<disease>.jsonl` |
| 3. Build the abstract search index | `python -m src.rag.index` | `data/processed/pubmed_index/` |
| 4. Pre-compute KG fact embeddings (optional, ~3.5 min) | `python -m src.retrieval.graph_retriever --build-cache` | `data/cache/fact_embeddings/` |
| 5. Check and merge the team's questions | `python scripts/merge_questions.py` (add `--check-links` to test entity linking) | `data/questions/questions.csv` |
| 6. Try one question with all 4 systems | `python scripts/run_one.py --disease type_2_diabetes "Is metformin safe in CKD?"` | printed answers (up to 4 LLM calls) |
| 7. Run the benchmark (240 answers) | `python scripts/run_benchmark.py --out results/run_main.jsonl` | `results/run_main.jsonl` (resumable) |
| 8. Make blind grading sheets | `python scripts/make_grading_files.py` | `grading/grade_{T2D,HTN,CAD}.xlsx` + key |
| 9. Check the grades are complete | `python scripts/score_grades.py` | per-system table (printed) |
| 10. Human spot-check of the grades | `python scripts/make_human_check.py`, then after filling it in `python scripts/compare_human_gpt.py` | `grading/human_check.xlsx`, agreement table |
| 11. Final tables and charts | `python scripts/make_report.py` | `results/scores.md`, `results/graded_answers.csv`, `results/figures/*.png` |

Steps 8–11 make no API calls. Step 7 needs the Groq free tier's daily limits
(200,000 tokens/day): the 240 answers took two days; just re-run the same command
to continue.

Tests: `pytest` (one test in `tests/test_run_benchmark.py` takes ~2 minutes).

## Where the results are

| File | What it is |
|---|---|
| `results/summary_for_report.md` | one-page summary: numbers, findings, limitations |
| `results/scores.md` | all score tables (overall, per disease, per question type, paired tests) |
| `results/figures/` | bar charts (PNG) |
| `results/examples.md` | four worked examples with all four answers |
| `results/graded_answers.csv` | one row per answer with its grade |
| `results/run_main.jsonl` | the 240 raw answers with the evidence each system was shown |
| `grading/` | the grading spreadsheets, the key (system per row) and the human spot-check |
| `NOTES.md` | every design decision, with dates, known weaknesses and viva questions |

`results/run_2026-10-15.jsonl` (Gemini) and `results/run_2026-10-19.jsonl`
(3 sample questions) are development pilots and are **not** part of the results.

## Repository layout

```
config.yaml     settings          config/     hand-made lists (seed nodes, abbreviations, lifestyle terms)
src/kg          PrimeKG loading   src/linking     find KG nodes named in a question
src/retrieval   rank KG facts     src/rag         PubMed download, search, per-question top-up
src/llm         the only code that calls the LLM (cache, rate limits, retries)
src/systems     prompt + S1–S4    scripts/        command-line steps above
tests/          pytest tests      results/, grading/   outputs
```

Not built (planned in `CLAUDE.md` but out of time): the KG enrichment pipeline
(M5), the claim-by-claim verification pass (M7), benchmark datasets
(MedQA/MedMCQA/PubMedQA), ablations and the demo app.

## Note on the released data

The stored answer files in `results/run_*.jsonl` list the evidence each answer was shown.
For PubMed abstracts only the identifiers are kept (PMID, year, journal); the abstract text has
been removed (`"text": null`) because it belongs to the publishers. Every table and figure can
still be regenerated from these files; rebuilding the prompts themselves needs the abstracts,
which can be downloaded again from PubMed by PMID (NCBI Entrez efetch, as used in `src/rag/pubmed_fetch.py`).
