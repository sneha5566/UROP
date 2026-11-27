# Modules, Owners, and Timeline

Plain-English working document for the team. The technical contracts live in `CLAUDE.md`; this file is about **who does what, in what order, and how we know it's finished**.

Role letters match the project plan: **A** = KG and enrichment, **B** = retrieval, **C** = generation and verification, **D** = evaluation. Every module also has a **second owner** who must be able to explain it in the viva.

---

## 1. Module list

| # | Module | What it does (simple) | Owner / 2nd | Main tool | Est. hours |
|---|---|---|---|---|---|
| M0 | Setup | Repo, environment, folders, `CLAUDE.md`, API keys, git | All | Claude Code | 4–6 |
| M1 | KG loader | Load PrimeKG, keep only our 3 diseases and their neighbours, save as a graph | A / B | Claude Code | 8–12 |
| M2 | Entity linking | Match words in a question ("sugar disease") to graph nodes ("type 2 diabetes") | B / A | Claude Code | 10–15 |
| M3 | Graph retrieval | Walk 1–2 steps out in the graph, rank the facts, return the best few | B / C | Claude Code | 15–20 |
| M4 | Document retrieval | Fetch PubMed abstracts, make them searchable, return top-k for a question | B / D | Claude Code | 10–15 |
| M5 | Enrichment pipeline | Read new abstracts, extract candidate facts, remove duplicates, queue for human review | A / C | Claude Code | 15–20 |
| M6 | Systems S1–S4 + fusion | Build the four versions of the answerer and the evidence-combining step | C / B | Claude Code | 10–15 |
| M7 | Verification pass | Split answer into claims, check each against the evidence, label it | C / D | Claude Code | 12–18 |
| M8 | Evaluation harness | Load benchmarks, run all systems, score, save results | D / C | Claude Code | 8–12 |
| M9 | Ablations + statistics | Re-run with different settings, run significance tests, make tables and charts | D / A | Claude Code | 8–12 |
| M10 | Custom questions + human evaluation | Write and grade ~50 questions, collect 1–5 ratings from 3–4 people | D / All | ChatGPT drafts, humans verify | 18–28 |
| M11 | Demo | Streamlit page showing all four systems side by side with verification labels | C / D | Claude Code | 6–10 |
| — | Integration and debugging | Fixing things that break when modules meet | All | Both | 20–30 |

Total roughly **150–215 hours across the team**, consistent with the earlier estimate.

---

## 2. Dependencies (what must exist before what)

```
M0 → M1 → M2 → M3 ─┐
          └→ M5    ├→ M6 → M7 → M8 → M9
M0 → M4 ───────────┘            ↑
M10 (questions) ────────────────┘ (needed by M8)
M11 depends on M6 + M7
```

Practical meaning:
- **M1 is the bottleneck.** Everything about the graph depends on it. Finish it first and carefully.
- **M4 (documents) and M1 (graph) can be built in parallel** by different people.
- **M10 (writing questions) can start early** because it needs no code. Start it while others build.
- **M5 (enrichment) is the most independent** and the first to cut down if time runs short.

---

## 3. Timeline (12 weeks)

| Week | Goal | Modules | Done when |
|---|---|---|---|
| 1 | Setup and understanding | M0, start M1, everyone reads background | Repo runs; `CLAUDE.md` in place; PrimeKG downloaded; each person can explain what a KG is |
| 2 | Graph ready | M1, start M2 | Filtered graph for 3 diseases saved; printing neighbours of "type 2 diabetes" works; dev slice created |
| 3 | Linking + documents begin | M2, start M4 | 20 sample questions each link to the right node(s); PubMed fetch works for 1 disease |
| 4 | Documents + start retrieval | M4, start M3 | Question in, top-5 relevant abstracts out, checked by eye |
| 5 | Graph retrieval | M3 | 1-hop and 2-hop ranked facts for sample questions look sensible; cross-disease path example found (e.g. diabetes to CAD) |
| 6 | Four systems | M6 | S1–S4 all answer a test question end to end; all calls cached |
| 7 | Verification | M7 | Each claim in a test answer gets a label with the evidence it matched; spot-check 20 claims |
| 8 | Evaluation harness + enrichment | M8, M5 (in parallel) | One command runs S1–S4 on filtered benchmarks and writes a results table; enrichment produces a `candidate_facts.csv` and a few facts are reviewed |
| 9 | Full runs | M8, M10 questions finished | Full benchmark results for S1–S4; 50 custom questions written and answers graded |
| 10 | Ablations and stats | M9 | Tables for 1-hop vs 2-hop, top-k 3 vs 10; significance tests run |
| 11 | Human study + error analysis | M10, M11 | 3–4 raters done; errors categorised; demo working |
| 12 | Wrap-up | Report, viva prep | Report drafted; code reproduces main table; every member has rehearsed their modules |

**Checkpoints to show your mentor:** end of week 2 (graph exists), end of week 6 (four systems work), end of week 9 (first full results).

**If you fall behind** (decide at the end of week 6), cut in this order:
1. Make M5 enrichment a one-time manual run instead of a repeatable pipeline.
2. Reduce the custom question set from 50 to 30.
3. Drop the Streamlit demo and show results as tables and example outputs instead.

Never cut: the four-system comparison (M6), the verification pass (M7), or the evaluation (M8, M9). Those are what the project is judged on.

---

## 4. Claude Code vs ChatGPT, per phase

| Phase | Use Claude Code for | Use ChatGPT for |
|---|---|---|
| Weeks 1–2 | Writing the loader and subgraph code on real files | Understanding PrimeKG's columns (paste 5 rows), learning KG basics |
| Weeks 3–5 | Linker, PubMed fetch, ranking code, tests | Brainstorming ranking ideas, explaining embeddings and FAISS |
| Weeks 6–7 | Systems, fusion, verification, caching | Drafting and comparing prompt wording, then paste the best into code |
| Weeks 8–10 | Evaluation harness, ablation runs, stats, charts | Explaining which statistical test to use and why |
| Throughout | — | Drafting the 50 questions (you verify every answer), report text and grammar, viva quizzing |

---

## 5. Task template (copy this for every Claude Code task)

```
Task: <one module, one sentence>
Context: read CLAUDE.md. Relevant files: <paths>
Input: <what goes in>
Output: <what comes out, with an example>
Constraints: use data/dev_slice, use config.yaml, cache API calls
Plan first: propose approach, wait for my OK
Done when: <a command I can run and what it should print>
After: append a plain-English section to NOTES.md with 3 viva questions
```

Example for week 2:

```
Task: Write src/kg/loader.py to load PrimeKG and keep only nodes within 2 hops of
type 2 diabetes, hypertension and coronary artery disease.
Context: read CLAUDE.md. Raw file is in data/raw/. Check the real column names first.
Input: PrimeKG csv path from config.yaml
Output: a NetworkX graph saved to data/processed/kg.pkl, plus a summary printout
(node count, edge count, counts per relation type)
Constraints: also save a ~1000-edge slice to data/dev_slice/
Plan first: propose approach, wait for my OK
Done when: `python -m src.kg.loader` prints the summary and `pytest tests/test_loader.py` passes
After: append a plain-English section to NOTES.md with 3 viva questions
```

---

## 6. Weekly team routine

- **Monday (15 min):** each owner says what they'll finish this week and what could block them.
- **Friday (30 min):** each owner demos their module's "done when" command. Update the checklist at the bottom of `CLAUDE.md`. Commit.
- **Once a week, one person explains another person's module** to the team. This is the cheapest viva preparation there is.
- **Every two weeks:** show the mentor something running, not slides.
