# CLAUDE.md — KG-Augmented LLM for Medical Question Answering

This file is read at the start of every session. Keep it short and accurate. Update it when decisions change.

## 1. Project in one paragraph

A university UROP project (student team, one semester, assessed by report + viva). We test whether giving an LLM a **disease-specific knowledge graph (KG)** plus **retrieved PubMed abstracts** improves the accuracy and evidence-grounding of its answers to medical questions, compared with a plain LLM and with plain RAG. We also build (a) a human-reviewed pipeline that adds new facts to the KG from new literature, and (b) a one-pass verification step that labels each claim in an answer as Supported / Not supported / Contradicted against the evidence given.

This is a **research prototype**. It is not a clinical tool and must never be presented as medical advice. No patient data is used anywhere.

## 2. Scope (do not expand without asking)

- **Diseases:** Type 2 Diabetes, Hypertension, Coronary Artery Disease only.
- **KG source:** PrimeKG (download, filter to the three diseases and their 1–2 hop neighbourhood). We do NOT build a KG from scratch.
- **Documents:** PubMed abstracts only (no full text, no copyrighted guideline text in the repo).
- **Out of scope:** self-correcting retrieval loops, temporal/versioned graphs, fully automatic KG updates, other diseases, clinician-graded studies.

## 3. The four systems we compare (core experiment)

| ID | Name | Evidence given to LLM |
|---|---|---|
| S1 | plain | none |
| S2 | kg | ranked KG facts only |
| S3 | rag | retrieved abstracts only |
| S4 | kg_rag | KG facts + abstracts (+ verification pass) |

Same LLM, same questions, same temperature (0) for all four. Any code change must keep all four runnable.

## 4. Repository layout

```
kg-llm-medqa/
├── CLAUDE.md
├── NOTES.md                 # decisions + plain-English explanation of each module (viva prep)
├── README.md
├── config.yaml              # model names, k values, hop depth, paths. No hard-coded constants in code.
├── config/                  # hand-curated inputs, e.g. seed_nodes.yaml (team-reviewed PrimeKG seed nodes)
├── requirements.txt
├── data/
│   ├── raw/                 # downloaded files. NEVER edit or commit large files.
│   ├── processed/           # filtered KG, embeddings, benchmark subsets
│   ├── dev_slice/           # tiny (~1000 rows) KG slice for fast development
│   └── cache/               # LLM + API response cache (gitignored)
├── src/
│   ├── kg/                  # loader.py, subgraph.py
│   ├── linking/             # entity_linker.py
│   ├── retrieval/           # graph_retriever.py
│   ├── rag/                 # pubmed_fetch.py, index.py (PubMed download + embedding search)
│   ├── enrichment/          # fetch_new.py, extract_facts.py, dedup.py, review_queue.py
│   ├── llm/                 # client.py (the only code that calls the LLM: cache, rate limit, retry)
│   ├── systems/             # prompts.py, fusion.py, systems.py (S1–S4)
│   ├── verification/        # claim_split.py, verifier.py
│   └── eval/                # benchmarks.py, metrics.py, run_eval.py, ablations.py, stats.py
├── app/demo.py              # Streamlit side-by-side demo
├── scripts/                 # command-line entry points: run_one.py "question", run_benchmark.py (batch S1–S4)
├── tests/                   # small pytest tests per module
└── results/                 # tables, figures, raw outputs (csv/json)
```

## 5. Modules and their contracts

Each module has a clear input and output. Do not change a contract without updating this table and telling the team.

| Module | Input | Output |
|---|---|---|
| kg.loader | PrimeKG csv + config/seed_nodes.yaml | `kg_clean.parquet` (deduped table), NetworkX MultiGraph, `get_subgraph(disease, hops, max_facts)` → fact sentences |
| linking.entity_linker | question string | list of dicts: mention, node_index, name, type, score, method, disease (seed nodes returned for our 3 diseases) |
| retrieval.graph_retriever | `get_subgraph_for_question(question, hops, max_facts, disease)` (links entities itself; seeds of `disease` always start nodes) | ranked list of fact dicts: subject, relation, relation_type, object, path, hop, score, linked, sentence |
| rag.pubmed_fetch | MeSH queries in config.yaml | `data/raw/pubmed/<disease>.jsonl` (pmid, title, abstract, year, journal, pub_types, disease) |
| rag.index.search | question, k, optional disease | list of dicts: pmid, title, abstract (chunk text), score, + chunk_id/year/journal/diseases |
| rag.topup | linked entities + question text + question's disease | PubMed query (entities + lifestyle terms from `config/lifestyle_terms.yaml` AND disease MeSH (always) AND same filters), ≤20 abstracts cached in `data/cache/pubmed_topup/`, added to that question's search pool only |
| enrichment.* | new abstracts | `candidate_facts.csv` for human review (never writes to KG directly) |
| llm.client | prompt (+ JSON schema); provider from `llm.provider` (gemini \| groq, no fallback); limits requests/min, tokens/min (estimated), requests/day | parsed JSON reply + provider, model, timestamp, usage, elapsed_s, cached flag; cached in `data/cache/llm/` keyed by provider+model+prompt+params |
| systems.fusion | facts + abstracts | one evidence block with citable items `[F1]…`, `[PMID:xxxx]` |
| systems.systems | question, system id, optional disease | dict: system, question, answer, cited, cited_invalid, context_used, provider, model, timestamp, cached, usage, elapsed_s, pubmed_topup |
| scripts/merge_questions.py | `data/questions/drafts/*.csv` (id, disease, type, question, reference_answer, key_points, source) | checks (problems → no output, exit 1), then `data/questions/questions.csv` with disease as our key (e.g. type_2_diabetes) |
| scripts/run_benchmark.py | questions csv (id, disease, type, question, ...) | `results/run_<date>.jsonl`, one line per (question, system); resumable |
| verification.verifier | answer, evidence | per-claim label + supporting evidence id |
| eval.run_eval | system id, dataset | per-question results file + summary metrics |

## 6. How to work in this repo (rules for Claude Code)

1. **One module per task.** Do only what the task asks. Do not refactor unrelated files.
2. **Plan first.** For anything bigger than one function, propose the approach in a few lines and wait for approval before writing code.
3. **Every task has a "done when".** Run the check yourself (a command, a test, or a printed example) and show the output before saying it is done.
4. **Develop on `data/dev_slice/`.** Only use full data or paid API calls when the task says so.
5. **Cache every LLM and API call** to `data/cache/`, keyed by a hash of (model, prompt, parameters). Never call the same prompt twice.
6. **Config over constants.** Models, k, hop depth, thresholds live in `config.yaml`.
7. **Reproducibility.** Fix random seeds, temperature 0, and log model name + date with every results file.
8. **No secrets in code.** API keys come from environment variables. Never commit `.env`.
9. **Do not modify `data/raw/`.** Derived files go to `data/processed/`.
10. **Small tests.** Add a few pytest tests per module (happy path + one edge case). Keep them fast.
11. **Ask before adding a heavy dependency** or changing the folder structure.
12. **Never invent medical facts, citations, PMIDs, or benchmark numbers.** If something is unknown, say so. Any fact added to the KG must come from PrimeKG or a human-approved candidate.
13. **Teach as you build.** After finishing a module, append a short plain-English section to `NOTES.md`: what it does, why this design, known weaknesses, and 2–3 questions a viva examiner might ask. Write it for a student with no background. Comment non-obvious code.
14. **Commit after each working step** with a clear message. Do not leave the repo in a broken state at the end of a session.

## 7. Conventions

- Python 3.10+, type hints on public functions, docstrings with input/output description.
- Libraries: pandas, networkx, biopython (Entrez), sentence-transformers, faiss-cpu, pytest, streamlit. LLM access through `src/llm/client.py` only, so the model is swappable.
- Always set `Entrez.email` for PubMed calls and respect rate limits.
- Check PrimeKG's actual column names and relation types from the downloaded file before coding against them. Do not assume the schema from memory.
- Benchmarks (MedQA, MedMCQA, PubMedQA) are filtered by keywords for our three diseases. Record the filter and the resulting counts in `NOTES.md`.

## 8. Evaluation summary (what the final results must contain)

- Accuracy of S1–S4 on filtered benchmarks, with a paired significance test.
- Grounding rate on ~50 hand-written, hand-graded questions.
- Verification pass spot-check: precision of its labels on a manually checked sample.
- Ablations: 1-hop vs 2-hop, top-k abstracts (e.g. 3 vs 10).
- Error taxonomy: wrong fact retrieved / right fact misused / nothing relevant found / hallucinated despite good evidence.
- Small human rating study (3–4 raters, 1–5 scale) on usefulness of shown evidence.

## 9. Current status

_Update this section at the end of each session._

- [ ] M0 repo + environment
- [x] M1 KG loader (full PrimeKG; 1,175,845 facts after cleaning)
- [x] M2 entity linking (`src/linking/entity_linker.py`; abbreviations file incl. drug classes added 2026-10-19 needs team review; 60 questions: 0 link nothing, 22 only the disease, 38 another entity)
- [~] M3 graph retrieval (question-aware ranking of ALL neighbourhood facts + question-type relation hints in `src/retrieval/graph_retriever.py`; no path-based scoring yet)
- [x] M4 document retrieval (built as task "M2"; `src/rag/`; re-fetched 2026-10-15 without case reports/comments/editorials/letters, 2,954 abstracts)
- [ ] M5 enrichment pipeline
- [~] M6 systems S1–S4 + fusion (`src/llm/`, `src/systems/`, `scripts/run_one.py`; benchmark provider = Groq gpt-oss-120b (Gemini answers = pilot); per-question PubMed top-up (+ disease always, lifestyle terms need team review); `scripts/run_benchmark.py` on all 60 questions: `results/run_main.jsonl` complete, 240/240 (c15175c; ran on 2026-10-19 (178) and 2026-10-24 (62) because of Groq's 200k tokens/day); S4 verification pass is M7)
- [x] Question set: 60 team-written questions (20/disease, 4 per type) merged into `data/questions/questions.csv` by `scripts/merge_questions.py`
- [~] Blind grading files: `scripts/make_grading_files.py` → `grading/grade_{T2D,HTN,CAD}.xlsx` + `grading/key_DO_NOT_OPEN.csv`; `scripts/score_grades.py` scores them; graded by ChatGPT (240/240 filled); human spot-check (20 rows, filled 2026-10-24): 95% agreement on each column, ChatGPT more generous on key points (exact 13/20), see NOTES.md
- [x] Final write-up (2026-10-24): `scripts/make_report.py` → `results/scores.md`, `results/figures/`, `results/graded_answers.csv`; hand-written `results/examples.md`, `results/summary_for_report.md`, `README.md`. Key points hit: S1 82.8%, S2 51.3%, S3 78.2%, S4 75.6%
- [ ] M7 verification
- [ ] M8 evaluation harness
- [ ] M9 ablations + stats
- [ ] M10 human evaluation
- [ ] M11 demo
