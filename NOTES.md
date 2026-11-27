# NOTES — decisions and plain-English explanations (viva prep)

## M1 — KG loader (`src/kg/loader.py`)

**What it does.** PrimeKG is a big table of medical facts: each row says
"thing A is linked to thing B by relation R" (e.g. a drug *is indicated for* a
disease). The loader reads that table once, cleans it, saves the clean copy,
turns it into a graph (dots = things, lines = facts), and can list the facts
near one of our three diseases as short sentences like
`type 2 diabetes mellitus -- indication --> Metformin`.

**Steps and numbers (run 2026-10-12, full `kg.csv`).**
1. Read `kg.csv` (8,100,498 rows) and drop three relation types:
   `drug_drug` (2.67M rows, drug–drug synergy), `anatomy_protein_present`
   (3.04M) and `anatomy_protein_absent` (40k) (which tissue a protein is found
   in). They are most of the file and rarely help answer disease questions.
   → 2,351,690 rows.
2. Remove duplicates. PrimeKG writes nearly every fact twice (A→B and B→A).
   Key = (smaller node index, larger node index, relation, display_relation).
   → **1,175,845 facts** (was 1,175,660 before display_relation joined the key;
   see fix below).
3. Save as `data/processed/kg_clean.parquet` (16 MB). Building it from the CSV
   takes ~7–15 s; later runs read the parquet in 0.1 s.
4. Build a NetworkX `MultiGraph`: 122,044 nodes, 1,175,845 edges. ~4 s, peak
   memory ~1.45 GB. "Multi" because two nodes can share more than one relation
   (a drug can be both an indication and a contraindication in PrimeKG).
5. `get_subgraph(disease, hops=2, max_facts=50)`: starts from the seed nodes
   in `config/seed_nodes.yaml` and walks outward layer by layer (breadth-first
   search). Facts are written outward from the disease.

**Seed nodes (team-reviewed).** T2D: 28208 + 95076. Hypertension: 36035 +
33577 + 97762. CAD: 36187 + 97690. Myocardial infarction (83824) excluded.

**Known weaknesses.**
- *Fact cap is a placeholder ranking.* Facts are sorted by hop, then by a
  relation priority list in `config.yaml`, then alphabetically. T2D had 346
  1-hop and 32,556 2-hop facts, so with `max_facts=50` you get 49 indications
  + 1 contraindication, alphabetical, and no 2-hop facts at all. Real
  relevance ranking (using the question) is M3's job.
- *Fixed 2026-10-13: dedup used to lose 185 facts.* All were drug–protein
  pairs listed under two display labels (e.g. Ampicillin is both "target" and
  "transporter" of SLC15A1). `display_relation` is now part of the dedup key
  and of the graph's edge key (otherwise the second edge would overwrite the
  first inside the MultiGraph).
- PrimeKG is a 2023 snapshot; newer drugs/findings are missing (that is what M5
  enrichment is for).
- 33577 "hypertensive disorder" is broader than ordinary hypertension.

**Possible viva questions.**
1. Why drop drug–drug and tissue-expression edges — could that remove useful facts?
2. Why is the graph undirected, and how do you still print a direction?
3. With 2 hops there are 30k+ facts for T2D; how do you choose which 50 the LLM sees?

## M2 (= CLAUDE.md M4) — PubMed retrieval (`src/rag/`)

**What it does.** For each disease we ask PubMed for relevant abstracts,
save them, and turn each one into a list of 384 numbers (an *embedding*)
that captures what the text is about. A question is turned into numbers the
same way, and we return the abstracts whose numbers point in the most similar
direction (*cosine similarity*: 1 = same meaning, 0 = unrelated).

**Fetch (`pubmed_fetch.py`, re-run 2026-10-15).** Query per disease =
MeSH term AND `hasabstract AND english[lang] AND 2015:2026[dp] NOT (Case
Reports[pt] OR Comment[pt] OR Editorial[pt] OR Letter[pt])`, sorted by
relevance, first 1000 PMIDs. (`[pt]` = PubMed "publication type".) Exact
queries + hit counts are saved next to the data in
`data/raw/pubmed/<disease>.meta.json`, and each record now also stores its
`pub_types`.

| Disease | MeSH | Hits (old → with NOT) | Saved |
|---|---|---|---|
| T2D | "Diabetes Mellitus, Type 2" | 101,084 → 98,619 | 990 |
| Hypertension | "Hypertension" | 80,559 → 77,421 | 986 |
| CAD | "Coronary Artery Disease" | 35,762 → 34,353 | 995 |

A few records per disease are dropped because the abstract field is empty in
the XML. Fetch took ~55 s in total (rate-limited to 3 requests/s; email from
`NCBI_EMAIL` in `.env`). Files: 2.9 MB. If a `.jsonl` exists **and its
meta.json has the same query** it is not re-downloaded (that file is the
cache); changing the query in config.yaml triggers a re-fetch. The first
(unfiltered, 2026-10-13) download is kept in
`data/raw/pubmed_2026-10-13_unfiltered/` for comparison.

**Why the NOT filter (2026-10-15).** PubMed's relevance sort for a broad MeSH
term favoured short non-research items: the first download had 605 case
reports, 343 comments, 199 editorials and 73 letters among 2,970 records.

| | Unfiltered (10-13) | Filtered (10-15) |
|---|---|---|
| Records | 2,970 | 2,971 (2,954 unique PMIDs) |
| Case reports / comments / editorials / letters | 605 / 343 / 199 / 73 | 0 / 0 / 0 / 0 |
| Reviews | 1,011 | 1,590 |
| Systematic reviews / meta-analyses / RCTs | not counted | 29 / 22 / 18 |
| Median abstract words T2D / HTN / CAD | 67 / 70 / 88 | 91 / 89 / 109 |
| Abstracts under 100 words | 2,157 | 1,637 |

1,874 PMIDs are in both downloads; 1,080 are new. Index rebuilt: 2,954
chunks, 66 s. Other types still present: News (25), Video-Audio Media (20).

**Retrieval check, 3 questions, top 5 (old → new).**
- *"Is metformin safe for T2D patients with kidney disease?"* Old top 5
  included a case report ("Metformin-Associated Lactic Acidosis: An Atypical
  Presentation"); it is gone. New top 5: dapagliflozin/CKD update, three
  reviews on diabetes and the kidney, a DAPA-CKD summary. None is about
  metformin itself, so this question still gets weak abstracts.
- *"Does reducing salt intake lower blood pressure in hypertension?"* Top 2
  unchanged (score 0.844, 0.837); 3 of 5 now reviews, all on salt/diet and BP.
- *"Should patients with coronary artery disease take aspirin?"* Top 2
  unchanged; the rest are now reviews on antithrombotic therapy in CAD. The
  top hit is still about *primary* prevention (see weakness below).

**Index (`index.py`).** One chunk = title + abstract, split on sentence
boundaries only if over 350 words (each piece repeats the title). In practice
no abstract needed splitting. 22 papers came back for two diseases; they are
stored once with both disease tags. 2,948 chunks × 384 dims, model
`BAAI/bge-small-en-v1.5` on CPU. Build: ~93 s (first run includes model
download). Size: 4.3 MB vectors + 1.2 MB metadata. Search: ~13 ms per
question once loaded. Questions get bge's instruction prefix
("Represent this sentence for searching relevant passages: "); abstracts do not.

**Known weaknesses.**
- *Short abstracts.* Before the type filter: median ~70 words (T2D 67, HTN
  70, CAD 88), max ~225. After: ~90–110, max 265 — better, still short.
  Re-checked 2026-10-13 against freshly downloaded XML for all 2,970 records:
  145 records have a structured abstract (several `AbstractText` parts) and
  all 145 keep every part, with its label, in our jsonl; no record has fewer
  words than its XML. So the text is complete, not cut off. (Only 2 records
  differ, and only by inline tags like `<i>` left in the text.) PubMed's "relevance" sort for a broad
  MeSH term favours short-abstract article types: of 2,970 records, 1,011 are
  reviews, 605 case reports, 343 comments, 199 editorials, 73 letters
  (a record can have several types). Fixed 2026-10-15 by the NOT filter above.
- *Now mostly reviews.* 1,590 of 2,971 records are reviews and only 18 are
  RCTs. Reviews summarise well but are second-hand evidence. A further filter
  (e.g. prefer Clinical Trial / Meta-Analysis) is a team decision.
- 1000 per disease is a small sample of 35k–100k papers; answers can only use
  what we fetched.
- Similar meaning ≠ correct answer: an abstract on "aspirin for *primary*
  prevention" scores high for a question about patients who already have CAD.
- Plain numpy search is fine for 3k chunks; it would be slow for millions.

**Possible viva questions.**
1. Why embeddings instead of keyword search? When would keyword search win?
1b. Why exclude case reports? (Hint: one patient's story is weak evidence for
   a general question, and they crowded out research abstracts.) What did you lose?
2. Why normalise the vectors, and why does that make cosine similarity a dot product?
3. How would you know if retrieval is good, separately from the LLM's answers?

## CLAUDE.md M2 — Entity linking (`src/linking/entity_linker.py`)

**What it does.** Before we can look anything up in the KG, we need to know
*which KG nodes the question is talking about*. `link(question)` reads the
question and returns the PrimeKG nodes it mentions, e.g.
"Is metformin safe for T2D patients with kidney disease?" →
Metformin (drug 16588), type 2 diabetes (seeds 28208 + 95076),
kidney disease (disease 35764). Each result has mention, node_index, name,
type, score, method (abbreviation / exact / fuzzy) and disease (our disease
key if the node is one of its seeds).

**How (three steps, most trusted first).**
1. *Abbreviations* — `config/abbreviations.yaml` (hand-made, **needs team
   review**): T2D, HTN, CAD, CHD, MI, CKD, BP, and drug classes. PrimeKG has
   single drugs, not classes, so "statins" expands to the 7 statins in
   PrimeKG; same for ACE inhibitors, ARBs, SGLT2, GLP-1, DPP-4 (Azilsartan
   is not in PrimeKG). The file only says which nodes a word points to; it
   adds no facts.
2. *Exact match* — lowercase, punctuation removed ("GLP-1" → "glp 1"),
   compared with the names of nodes of type disease, drug, gene/protein and
   effect/phenotype (60k names).
3. *Fuzzy match* (for typos) — `rapidfuzz` ratio ≥ 90 on phrases of 6+
   characters. "chronic kidney disese" → chronic kidney disease (97.7).

Phrases are tried longest first, and each word can belong to only one
mention, so "chronic kidney disease" beats "kidney disease". If a mention is
one of our 3 diseases, all its seed nodes are returned.

**Avoiding silly matches.** Phrases may not start/end with a stopword; phrases
under 3 letters are skipped unless in the abbreviation file. Gene symbols must
be written exactly (case-sensitive): PrimeKG has genes called SET, MAX, MET,
INS, CAD, ACE, so "set off diabetes" must not link the SET gene. Genes are
never fuzzy-matched. HPO modifier nodes that are plain words ("Chronic",
"Severe", "Mild", ...) are in an `ignore` list in the abbreviation file.

**Speed.** Building the name table: <0.1 s (once). Linking: ~0.01 s per question.

**Known weaknesses.**
- Threshold 90 misses some typos: "metfromin" scores 88.9 against metformin.
- No synonyms beyond the hand list: "heart attack" works only because we
  added it; "high sugar" or brand names (Glucophage) do not.
- Ambiguity is returned, not resolved: "chronic kidney disease" gives both the
  disease node and the phenotype node.
- An unqualified "diabetes" is mapped to type 2 (assumption, team to confirm).
- "ACE" alone links the ACE gene; "CAD" links the disease, never the CAD gene.

**Possible viva questions.**
1. Why not just use embeddings for linking? (Hint: exact names are precise
   and explainable; embeddings could link a name to a similar-sounding but different drug.)
2. How would you measure linking accuracy? (Hand-label mentions in ~50
   questions; precision/recall.)
3. Why are gene names matched case-sensitively?

## CLAUDE.md M3 (part) — Question-aware fact ranking (`src/retrieval/graph_retriever.py`)

**What it does.** M1's `get_subgraph` picked facts without looking at the
question (49 indications, alphabetical). `get_subgraph_for_question(question,
hops=2, max_facts=50)` picks facts that fit the question:
1. link entities (M2 above);
2. collect **every** fact within 2 hops of the disease seeds (T2D 32,911
   facts, hypertension 47,773, CAD 69,206). If no disease is named, start
   from the linked entities instead;
3. facts that touch a linked entity (other than the disease itself) go first,
   and those touching *two* linked entities (e.g. Metformin → kidney disease)
   go first of all;
4. everything is then sorted by a score = cosine similarity between the fact
   (as text, "Metformin contraindication kidney disease") and the question,
   using the same bge-small model as M4, **plus a question-type bonus**
   (step 5);
5. *question-type hint* (added 2026-10-15): `config.yaml`
   `retrieval.graph.question_type_hints` is a small hand-made list of
   keyword → PrimeKG relation rules, e.g. "gene / protein / genetic" →
   `disease_protein`, "avoid / unsafe / contraindicated" → `contraindication`,
   "side effect" → `drug_effect`. If the question contains a keyword (whole
   word, plural "s" allowed, so "general" does not match "gene"), facts with
   that relation get +0.05 (`relation_boost`). Why 0.05: the top 50 facts'
   similarities usually lie within ~0.05–0.1 of each other, so 0.05 lifts a
   matching fact above most non-matching ones but does not beat a much closer
   match. The rule list needs team review.

**No cap any more (2026-10-15).** Earlier only 5,000 facts per group were
ranked (in M1's order), so for CAD 64k facts could never be chosen. Now all
neighbourhood facts are ranked. The trick: the neighbourhood depends only on
the disease, not on the question, so its fact embeddings are computed **once
per disease**, saved in `data/cache/fact_embeddings/` (key = hash of model +
fact list) and kept in memory. Per question we embed only the question and do
one matrix × vector product.

| Disease | Facts | First-time build | Cache file |
|---|---|---|---|
| T2D | 32,911 | 46 s | 50.6 MB |
| Hypertension | 47,773 | 58 s | 73.4 MB |
| CAD | 69,206 | 91 s | 106.3 MB |
| **Total** | **149,890** | **~3.5 min** (213 s incl. loading) | **230 MB** |

Build in advance with `python -m src.retrieval.graph_retriever --build-cache`
(peak memory ~2.3 GB); otherwise the first question per disease pays that
disease's build time. After that: ranking 0.2–1.0 s per question. Loading
graph + model once: ~15 s. A question naming two diseases (or none) has a
different neighbourhood and gets its own cache file on first use.

**Rerun of the 5 test questions (2026-10-15, top facts).**
- *Metformin + T2D + kidney disease*: unchanged — Metformin contraindication
  kidney disease / CKD / impaired renal function / chronic renal failure /
  ESRD; Metformin side effect Renal insufficiency.
- *"Which genes are linked to CAD?"* (hint: disease_protein): top 5 now LDLR,
  PTGS2, ADIPOQ, APOE, PTGS2 (gene facts). Same ranking with boost 0 puts five
  exposures first ("linked to Nitric Oxide / Carbon / bisphenol A / Lead /
  Carbon Disulfide"); top-50 mix goes from 37 gene + 10 exposure facts to
  49 gene + 1 exposure.
- *"What drugs should be avoided in hypertension?"* (hints: contraindication,
  indication, off-label use — "drugs" and "avoided" both fire): all top 50 are
  contraindications with or without the boost (Antipyrine, Raloxifene,
  Cyclizine, Phenmetrazine, Ibuprofen, ...).
- *SGLT2 + heart failure + T2D*: no hint fires ("risk" alone is not "risk
  factor"). Still gene–heart failure facts first, then T2D indication
  Ertugliflozin / Canagliflozin. PrimeKG gap unchanged.
- *Statins + muscle pain + CAD*: no hint fires ("cause" is not a keyword), but
  linked-entity facts already give Lovastatin/Simvastatin side effect Pain,
  Muscle weakness, Myalgia; contraindication muscular disease.

**Example (2026-10-13).** "Is metformin safe for T2D patients with kidney
disease?" → top facts: Metformin contraindication kidney disease / chronic
kidney disease / impaired renal function / chronic renal failure / end stage
renal failure; Metformin side effect Renal insufficiency.

**Known weaknesses.**
- *Keyword hints are crude.* They only see listed words: "Can statins cause
  muscle pain?" does not trigger the side-effect rule. "What drugs should be
  avoided" fires both the "drug" (indication) and "avoid"
  (contraindication) rules; here similarity sorted it out, but it may not
  always. No negation handling ("not a side effect").
- *Similarity is word-ish.* Without the hint, "Which genes are linked to
  CAD?" puts exposures first, because PrimeKG's exposure relation is
  literally named "linked to".
- *Duplicate-looking facts.* Hypertension has 3 seed nodes, so the same drug
  often appears twice ("hypertension contraindication X" and "hypertensive
  disorder contraindication X"), using two of the 50 slots.
- *Cache size.* 230 MB on disk and ~2.3 GB peak memory while building; fine
  on a laptop, but questions without a disease (start from e.g. a drug) can
  have big 2-hop neighbourhoods that take minutes to embed the first time.
- *The KG has gaps.* For "Do SGLT2 inhibitors reduce heart failure risk in
  T2D?" PrimeKG has no edge between any SGLT2 drug and heart failure, so the
  top facts are gene–heart failure links. The abstracts (M4) must fill this.
- Relation names like "ppi" or "parent-child" mean little to the embedding model.

**Possible viva questions.**
1. Why put facts touching linked entities first instead of trusting similarity?
2. Why can you afford to embed all 150k facts but not do it per question?
   (Hint: the fact list does not depend on the question, only the question
   vector does.)
2b. Where did the 0.05 boost come from, and how would you tune it properly?
   (Hint: grid search on a held-out set of questions, not the test set.)
3. How do you know the ranking helps? (Ablation: M1 ranking vs this, same LLM.)

## CLAUDE.md M6 (part) — LLM client + systems S1–S4 (`src/llm/`, `src/systems/`)

**Small fix first (2026-10-15).** Added `cause`, `adverse`, `harm` to the
`drug_effect` keyword hint (plurals like "causes" match via the plural-s
rule). "Can statins cause muscle pain in patients with CAD?" now fires
`drug_effect`; top 10 unchanged (Lovastatin/Simvastatin side effect Pain,
Muscle weakness, Myalgia, Myopathy...) because linked-entity facts were
already first, so the boost only reorders within them.

**Model.** `gemini-3.8-flash` (google-genai 2.31.0), chosen 2026-10-15 from
`models.list()`: the newest stable full Flash model. Not a `-preview`, not
`-lite`, and not `gemini-flash-latest` (an alias Google can re-point
mid-project, which would silently change our results). The same model is used
for all four systems. Settings: temperature 0, seed 42, `thinking_level: LOW`
(this model rejects `MINIMAL` with HTTP 400), max 2048 output tokens, JSON
output with a schema `{answer: str, cited: [str]}`.

**What the client does (`src/llm/client.py`).** It is the only file that
talks to Gemini.
1. *Cache.* Key = sha256 of (model, prompt, settings). If
   `data/cache/llm/<key>.json` exists it is returned and no call is made, so
   re-running an experiment is free and gives exactly the same text.
2. *Rate limit.* At most 5 requests/minute and 200/day (config.yaml). The
   counter is in `data/cache/llm/usage.json` and resets each day; when the day's
   quota is used up the client raises `DailyLimitReached` instead of calling.
   Every attempt counts, including failed ones.
3. *Retry.* On HTTP 429 (rate limited) or 503 (model overloaded, "high
   demand"), wait 15 s, 30 s, 60 s, 120 s and try again, 5 tries in total.
   The SDK's own retries are switched off so our counter sees every request.
   503 was added because it happened on the very first run.
4. *Key.* Read from `.env` (`GEMINI_API_KEY`), never printed. `.env` wins
   over the shell, because a stale key exported in the shell profile was
   being used instead and got "API key not valid".

**The four systems (`src/systems/`).** One prompt template
(`prompts.py`) for all four; only the "Evidence:" block changes:
S1 none ("(none provided)"), S2 top 20 KG facts `[F1]..[F20]`, S3 top 5
abstracts `[PMID:xxxx]`, S4 both (facts first). `fusion.py` builds the block
and keeps each item as a dict (label, kind, text, source) so we can check
citations afterwards. The model must answer in 3–6 sentences, cite labels,
and say "not enough evidence" when it cannot answer.

Output of `run_system(question, system)`: `system, question, answer, cited,
cited_invalid, context_used, model, timestamp, cached`. `cited` = labels the
model used that really were in its evidence (from the `cited` list *or*
written in the text); `cited_invalid` = labels it made up. This is a first,
cheap hallucination check before M7's verifier. `scripts/run_one.py
"question"` runs all four and prints them one after another (`--json` for raw).

**First run (2026-10-15, one question, `gemini-3.8-flash`).** "Is metformin
safe for T2D patients with chronic kidney disease?"
- *S1 plain:* safety "depends on kidney function": full dose at eGFR 45–59,
  reduced at 30–44, contraindicated below 30 (lactic acidosis risk). No
  citations. These numbers come from the model's memory; **we have not
  checked them** and they must not be quoted as fact.
- *S2 KG:* "generally not safe": metformin is contraindicated in CKD
  [F1]–[F5], renal insufficiency side effect [F6]. Cited 7 of 20 facts, all valid.
- *S3 RAG:* "not enough evidence": none of the 5 abstracts (atrial
  fibrillation in diabetic nephropathy, dapagliflozin for CKD, urological
  complications, weight loss and renal function, cardio-renal-metabolic care)
  is about metformin safety. Cited one abstract for a side remark.
- *S4 KG+RAG:* same as S2 ("not considered safe"), cited F1–F7, no abstracts.
- No invented labels in any answer. Prompt sizes: S1 240 tokens, S2 538, S4 ~1,300.

**What this one example shows (not a result, n = 1).**
1. *The KG loses conditions.* PrimeKG stores a flat "Metformin
   contraindication chronic kidney disease" edge, with no "only below eGFR 30".
   Given that fact, S2 and S4 give a blunter answer than S1. Error-taxonomy
   type "right fact misused", or arguably "fact is too coarse".
2. *S4 followed the KG and ignored the weak abstracts.* With better
   abstracts, would the facts and abstracts agree, or would the model have
   to choose between them?
3. *S3 correctly refused* instead of guessing, which is what the prompt asks
   for. Doc retrieval is the weak link for this question (as noted in M4).

**Cost of the first run.** 13 API requests for 4 answers: 1 rejected
(`MINIMAL` thinking), the rest 503 "high demand" errors and retries. The
whole run took ~15 minutes because of the waits. A full benchmark run will need
the daily limit and retries planned in advance.

**Known weaknesses.**
- *Temperature 0 on Gemini 3.* Google's model card default is 1.0; our rule
  is 0 for reproducibility. Even at 0 the API is not guaranteed to be
  deterministic. That is why the cache matters: results are reproducible
  because we store the text, not because the model repeats it.
- *Thinking cannot be fully switched off* on this model (LOW is the
  minimum), so some hidden reasoning happens before the answer.
- *Citation check is only "was this label shown?"*, not "does this item
  support the sentence?". That is M7's job.
- 20 facts × all systems: F8–F20 were mostly unrelated contraindications
  (gallbladder disease, bladder cancer...) that cost tokens; the 20 is untuned.
- S3 searches all abstracts, not only the linked disease's.

**Possible viva questions.**
1. Why cache by a hash of model + prompt + settings, and what happens to the
   cache if you change one word in the prompt template?
2. Why must all four systems use exactly the same template? What would an
   unfair comparison look like?
3. S2 says metformin is unsafe in CKD and S1 gives eGFR thresholds. Which is
   "right", and how would your evaluation (benchmarks, grounding rate,
   verifier) score each?

## CLAUDE.md M6 (cont.) — Settings, PubMed top-up, batch runner, Groq backup (2026-10-15)

**Settings decided before any benchmark run.**
- `systems.kg_facts_in_prompt: 20 → 10`. In the first run, F8–F20 were mostly
  unrelated contraindications (gallbladder disease, bladder cancer...). Fewer
  facts = shorter prompts and less noise. Even at 10, F8 (thymus gland
  disease) and F10 (adrenal insufficiency) are still off-topic. Untuned; an
  ablation could test 5/10/20.
- `temperature: 0 → 1.0` for Gemini. Google's *Gemini 3.8 Flash* developer
  guide (Vertex AI docs, read 2026-10-15) lists temperature/top_p/top_k as
  deprecated for this model: "These parameters are ignored by the backend",
  and its migration checklist says to remove them. The general Gemini 3 guide
  says "we strongly recommend keeping the temperature parameter at its default
  value of 1.0" and that lower values "may lead to unexpected behavior, such
  as looping or degraded performance". So our 0 was probably never applied.
  We now send 1.0 (the default) so the config says what really happens.
  Reproducibility comes from the **cache**: the saved answer is re-used, so a
  re-run gives the same text. *Caveat:* we found no ai.google.dev page that
  says "ignored" for the Gemini API itself (the quote is from the Vertex docs).
  This departs from CLAUDE.md's "temperature 0", but only for Gemini; Groq
  honours temperature, so it stays at 0.

**Per-question PubMed top-up (`src/rag/topup.py`).** Why: the base pool is 1000
broad abstracts per disease, and the metformin/CKD question found no
abstract about metformin. Now, for each question:
1. Take the entities the linker found. Each non-disease mention becomes
   `(mention OR PrimeKG name)` (e.g. `(acetylsalicylic acid OR aspirin)`);
   each of our diseases becomes its MeSH query. They are joined with AND,
   plus the *same* publication-type filters as the base fetch.
2. Fetch up to 20 abstracts (relevance order), cached in
   `data/cache/pubmed_topup/<hash of query>.json`.
3. Add those not already in the index to **this question's** search pool only
   (base index + extras), then run the normal embedding search, top 5.
   We do not grow a shared pool: then a question's evidence would depend on
   which questions ran before it.
4. If only a disease is linked (no drug/symptom/...), there is no top-up: it
   would repeat the base fetch.
S2/S3/S4 share one `Retriever`, which stores the abstracts per question, so
S3 and S4 see exactly the same abstracts (checked for all 3 sample questions).
Each S3/S4 result line stores the query, hit count and added PMIDs.

| Question | Top-up query terms | Hits | New to pool | Top-up PMIDs in top 5 |
|---|---|---|---|---|
| Metformin + CKD (T2D) | metformin AND CKD AND T2D MeSH | 274 | 20 | 5 of 5 (all about metformin and the kidney) |
| Salt and BP (HTN) | blood pressure AND HTN MeSH | 41,460 | 19 | 1 of 5 ("Sodium Intake and Hypertension") |
| Aspirin (CAD) | aspirin AND CAD MeSH | 874 | 17 | 4 of 5 (2 are about aspirin *desensitisation*, i.e. allergy) |

**Batch runner (`scripts/run_benchmark.py`).** Reads a csv (id, disease, type,
question, ...), runs S1–S4 per question, appends one JSON line per answer to
`results/run_<date>.jsonl` (answer, citations, evidence shown, provider,
model, settings, top-up info). Restartable: answers already in the file are
skipped, a half-written last line is cut off, and when the daily quota is used
up it stops cleanly ("re-run later with --out ..."). `--limit N` runs only the
first N questions. `data/questions/questions.csv` does not exist yet; the
3-question development sample is `data/questions/sample.csv` (one per disease;
not benchmark questions).

**Sample run (2026-10-15): incomplete, 2 of 12 answers. PILOT ONLY.** These
2 Gemini answers (`results/run_2026-10-15.jsonl`, S1 + S2 for metformin) are
a **pilot**: the benchmark is run on Groq (decided 2026-10-19, see next
section), so they must not be mixed into any result table. Gemini answered S1
and S2 for the metformin question, then returned *429 RESOURCE_EXHAUSTED:
free-tier quota 20 requests/day for gemini-3.8-flash*. Our config said 200;
that was a guess, and it was wrong. 13 requests had been used in the morning
(mostly 503 retries), so the rest of the quota went on this run. Fixes:
`requests_per_day: 20`, and a 429 that names a **per-day** quota is no longer
retried (waiting minutes cannot help); the client marks the day as used up so
the runner stops. To finish: `python scripts/run_benchmark.py --questions
data/questions/sample.csv --out results/run_2026-10-15.jsonl` after the quota
resets (Google's reset time, not our local midnight; if our counter resets
first, the 429 now stops the run cleanly).
- *S1 (plain):* same eGFR-threshold answer as before (45–59 full dose, 30–44
  reduced, <30 contraindicated). Still from model memory, **not checked**.
- *S2 (KG, 10 facts):* same "not considered safe" answer, citing F1–F7.

**What 20 requests/day means.** One question = 4 requests (more with
retries). 20/day ≈ 5 questions/day, so ~100 questions would take ~3 weeks on
the free tier. This is a team decision: paid tier, fewer questions, or run the
whole benchmark on Groq (1,000 requests/day) — but **one** provider for the
whole run.

**Groq backup provider.** `llm.provider: gemini | groq` in config.yaml picks
the provider; there is no automatic fallback, because switching models
mid-run would mix two models in one result table. Groq is called through its
OpenAI-compatible REST API with `httpx` (already installed with
google-genai; no new SDK). Model `openai/gpt-oss-120b`, chosen from Groq's
model list on 2026-10-15: the largest "production" chat model, and it supports
strict JSON-schema output. (`qwen/qwen3.8-27b` is newer but "preview", which
Groq says is not for production use.) Settings: temperature 0,
`reasoning_effort: low`. Provider and model are in every cache key and every
result line; each provider has its own daily counter (`usage_<provider>.json`).
One test call: correct JSON, 139 prompt + 36 output tokens. Groq's headers
said 1,000 requests/day and 8,000 tokens/minute.

**Known weaknesses.**
- The top-up only knows what the linker found. "Salt" is not linked, so the
  salt question's query is just "blood pressure AND hypertension" (41k hits,
  generic). Better linking would fix this.
- AND of every entity can be too narrow (0 hits); then nothing is added. We
  have not seen it yet.
- Top-up abstracts are PubMed's "relevance" order for the query, not checked
  for quality. "Aspirin desensitisation" scored high for the aspirin question
  although it is about allergy.
- PubMed changes over time; the cache freezes what we got on the fetch date
  (stored in each cache file).
- Free-tier Gemini: 20 requests/day. See above.

**Possible viva questions.**
1. Why add the top-up abstracts to a per-question pool instead of one growing
   shared index? What would go wrong for reproducibility?
2. You set temperature to 1.0. How can your results still be reproducible?
   What would you report if someone re-ran without your cache?
3. Why not fall back to Groq automatically when Gemini runs out of quota?

## CLAUDE.md M6 (cont.) — Groq for the benchmark, token rate limit, top-up fixes (2026-10-19)

**Provider decision.** `llm.provider: groq` (`openai/gpt-oss-120b`,
temperature 0, `reasoning_effort: low`) for the **whole** benchmark. Reason:
Gemini's free tier is 20 requests/day (≈5 questions/day); Groq allows 1,000
requests/day. The 2 Gemini answers from 2026-10-15 are marked **pilot** above.
One model per run still holds: every line of `results/run_2026-10-19.jsonl`
says `groq / openai/gpt-oss-120b`.

**Tokens-per-minute limiter (`src/llm/client.py`).** Groq also allows only
8,000 tokens per minute (prompt + answer, including hidden reasoning). The
client already limited requests per minute; now it limits tokens too:
1. *Before* a call we only know the prompt, so we **estimate**:
   `len(prompt) / 4 + 500` (≈4 characters per token for English; 500 is a
   guess for the answer, both in config.yaml).
2. If the tokens used in the last 60 seconds + this estimate would exceed
   8,000, wait until the oldest call leaves the 60-second window, then check
   again.
3. *After* the call, the estimate is replaced by Groq's real `total_tokens`,
   so the window is accurate from then on.
The window is saved in `usage_groq.json` (like the request counter), so two
runs at once share it. A single call larger than the whole limit is let
through when the window is empty (otherwise it would wait forever). Gemini
has no `tokens_per_minute` in config, so nothing changes there. Each answer
now also records `usage` (tokens) and `elapsed_s` (wall time of the API call
incl. waits and retries).

**Top-up query fixes (`src/rag/topup.py`).**
- *Disease always in the query.* The question's disease (the `disease`
  column of the questions csv, passed through `run_system(..., disease=)`) is
  always added as its MeSH clause, e.g. `(aspirin) AND ("Coronary Artery
  Disease"[MeSH])`. Before, it was only added if the linker found the disease
  in the question text, so "Should I take aspirin?" in the CAD set would have
  searched aspirin in *all* diseases. We use the MeSH query from config, not
  the plain words, so it matches the base pool's definition of the disease.
  On our 3 sample questions this changed nothing (all three already name
  their disease); it matters for questions that do not.
- *Lifestyle terms (`config/lifestyle_terms.yaml`, NEEDS TEAM REVIEW).* 8
  groups: salt/sodium, exercise/physical activity, diet, weight loss, smoking,
  alcohol, sleep, stress. If a term appears in the question (whole word,
  plural "s" allowed), its whole group is added as `(salt OR sodium)`. Used
  **only** for the PubMed query, never for KG linking: they are not PrimeKG
  nodes and must not create facts. If the linker already matched the same
  word, the two are merged into one clause. Also, a question with only a
  disease + a lifestyle term now gets a top-up (before, it got none).

| Question | Top-up query terms | Hits before → now |
|---|---|---|
| Metformin + CKD (T2D) | metformin AND CKD AND T2D MeSH | 274 → 274 (same query) |
| Salt and BP (HTN) | blood pressure AND **(salt OR sodium)** AND HTN MeSH | 41,460 → 4,533 |
| Aspirin (CAD) | aspirin AND CAD MeSH | 874 → 874 (same query) |

**Sample run on Groq (2026-10-19): 12 of 12 answers,
`results/run_2026-10-19.jsonl`.** 12 API requests, no 429 errors, no retries.
The limiter waited 4 times (30 s, 18 s, 1 s, 52 s) before rag/kg_rag calls.
Total wall time 140 s (incl. ~20 s loading the KG/embeddings and the PubMed
top-ups). No invented citation labels in any answer.

Tokens per answer (Groq's counts; "reasoning" is inside "output"):

| System | Prompt | Output | of which reasoning | Total (mean of 3) |
|---|---|---|---|---|
| S1 plain | 339–344 | 117–163 | 14 | ~477 |
| S2 kg | 472–494 | 98–195 | 20–55 | ~642 |
| S3 rag | 1,390–1,898 | 198–355 | 67–120 | ~1,971 |
| S4 kg_rag | 1,526–2,057 | 188–297 | 64–78 | ~2,098 |

All 12 answers: 15,565 tokens (~1,300 per answer, ~5,200 per question).
API time per call 0.5–1.3 s; the 49 s and 53 s rows are limiter waits.

**Estimate for the full 60-question run** (240 answers): ~311,000 tokens.
At 8,000 tokens/minute that is **≥ 39 minutes**, i.e. ~40–50 minutes with
retrieval and top-up fetches. 240 requests fits the 1,000 requests/day.
*Unknown:* Groq may also have a tokens-per-**day** limit for this model; we
have not seen it in the response headers. If it is hit, Groq's 429 says "per
day", the client stops the run cleanly, and re-running with the same `--out`
resumes. Questions with longer abstracts will cost more.

**Metformin + CKD, Groq, side by side (model output, not checked by us).**
- *S1 plain:* usable with dose adjustment; "safe" down to eGFR 30 with reduced
  dose, contraindicated below 30. From model memory, no citations.
- *S2 KG:* "generally contraindicated" in CKD, citing F1–F6 (contraindication
  edges to CKD, chronic renal failure, kidney disease, impaired renal
  function, end-stage renal failure; renal insufficiency side effect).
- *S3 RAG:* can be used in mild–moderate CKD (eGFR ≥ 30) with dose reduction and
  monitoring; "guideline updates have relaxed previous restrictions". Cites
  3 top-up abstracts (PMID 28770321, 32146997, 33714781).
- *S4 KG+RAG:* combines both: "historically listed as contraindicated"
  [F1–F5], "however recent guidance has relaxed these restrictions" [the two
  PMIDs], plus possible renal protective effects [PMID 33714781].
Compared with the Gemini pilot, S3 no longer says "not enough evidence"
(the top-up now finds metformin/kidney abstracts), and S4 no longer just
copies the KG: when the abstracts disagree with the coarse KG edge, the model
explained the disagreement instead of picking one. n = 1, not a result.
Also seen: S2 for the salt question cited no fact at all (no KG fact is
about salt), which is the "nothing relevant found" error type.

**Known weaknesses.**
- The token estimate is crude (4 chars/token, fixed 500 for the answer);
  real outputs were 98–355 tokens, so it is on the safe (waiting) side.
- Lifestyle matching is plain keyword matching: "stress" also matches
  "oxidative stress"; "salt" would not match "NaCl". Team review needed.
- `elapsed_s` measures only the LLM call, not retrieval.
- Groq's tokens-per-day limit (if any) is unverified.

**Possible viva questions.**
1. Why switch the whole benchmark to Groq instead of finishing the Gemini
   answers and using Groq for the rest?
2. Your limiter has to guess the token cost before the call. What happens if
   the guess is too low? Too high?
3. Why are lifestyle words used for PubMed queries but not for KG linking?

## Question set — merging the team's drafts (`scripts/merge_questions.py`, 2026-10-19)

**What it does.** The team wrote 3 draft files in `data/questions/drafts/`
(one per disease, 20 questions each, with a reference answer, 2–4 key points
and a guideline source). The script checks them and merges them into
`data/questions/questions.csv`, which `scripts/run_benchmark.py` reads by
default. Re-run it whenever a draft changes; the rules live in config.yaml
`questions:`.

**Checks.** Every problem is printed with file + line, and if there is any
problem the csv is **not** written (exit code 1). Nothing is fixed silently.
- header = the 7 columns; 7 values per row, none empty, no stray spaces
- disease name known (and the same in the whole file)
- ids unique across files and starting with the disease's prefix
- type in the 5 allowed types
- key_points: 2–4 items separated by `" | "`
- near-duplicates: word-based similarity (rapidfuzz `token_sort_ratio`,
  word order ignored) ≥ 85 is a problem. The 5 closest pairs by *meaning*
  (bge embeddings, cosine) are also printed for a human to judge, but do not
  block: questions on the same topic for two diseases can legitimately be similar.

**Result (2026-10-19): 60 questions, no problems.**

| | treatment | drugs_to_avoid_or_safety | genes_or_genetics | symptoms_or_complications | multi_hop | total |
|---|---|---|---|---|---|---|
| type_2_diabetes | 4 | 4 | 4 | 4 | 4 | 20 |
| hypertension | 4 | 4 | 4 | 4 | 4 | 20 |
| coronary_artery_disease | 4 | 4 | 4 | 4 | 4 | 20 |

Notes from the run:
- *Disease mapping needed.* Drafts say "Type 2 Diabetes Mellitus",
  "Hypertension", "Coronary Artery Disease"; the code uses the keys
  `type_2_diabetes`, `hypertension`, `coronary_artery_disease` (PubMed queries,
  seed nodes, top-up). The mapping is in config.yaml
  `questions.disease_names`; questions.csv stores the key. The original
  names are not kept in questions.csv.
- *Id format.* Drafts use `T2D001`, `HTN001`, `CAD001` (3 digits, no hyphen).
  The check accepts `<prefix><digits>` with an optional hyphen; ids were kept
  as written.
- Each draft starts with a blank line; skipped (note, not a problem).
- Word-based similarity: highest pair 74 (T2D008 / T2D020), so no
  near-duplicates by that rule.
- *Closest by meaning (for the team to judge):* HTN017 / T2D018 (0.885)
  and HTN017 / HTN018 (0.873). All three ask which blood-pressure drug is
  preferred with albuminuria / CKD (T2D018 and HTN018 add diabetes), so they
  may have the same expected answer. Not duplicates by our rule; kept.

**Entity linking on all 60 questions** (`--check-links`, full KG).
- 58/60 have at least one linked entity.
- **Nothing linked (2):** CAD018 (antiplatelet after stent + anticoagulation
  for atrial fibrillation) and HTN006 (antihypertensives to avoid in
  pregnancy). Reasons: PrimeKG names the node "atrial fibrillation
  (disease)", so the exact match fails and the fuzzy score is below 90;
  HTN006 only says "antihypertensive", which is not the word "hypertension".
  These two will get poor KG retrieval. (Their disease is still added to the
  PubMed top-up, but with no other entity there is no top-up query.)
- **Only the disease itself linked (24):** e.g. CAD005 "NSAIDs", CAD007
  "beta blocker", T2D008 "sulfonylureas". Drug *classes* are not PrimeKG
  nodes (searched kg_clean: no "sulfonylurea", "beta blocker", "NSAID"
  names), so the KG side only starts from the disease node. These are 26/60
  questions (43%) where KG retrieval is weak by design, which matters when
  reading the S2/S4 results. Possible fixes (not done; linking change, team
  decision): an alias for "atrial fibrillation", or mapping drug classes to
  their member drugs.

**Known weaknesses.**
- Word-based duplicate detection misses paraphrases; the meaning-based list
  is only advisory, with no threshold.
- The reference answers and key points are the team's summaries of the cited
  guidelines; the script checks format, not medical correctness.

**Possible viva questions.**
1. Why refuse to write questions.csv when one row is bad, instead of
   skipping that row?
2. 43% of your questions link only the disease, or nothing. How does that
   bias the comparison between S2 (KG) and S3 (RAG)?
3. How did you decide whether two questions were near-duplicates?


## Linking coverage fixes before the benchmark (2026-10-19)

**Made before seeing any benchmark answers.** No S1–S4 answer on the
60-question set existed when these changes were made (the benchmark had only
been run on a 3-question sample). They are based **only on linking coverage**
(the `--check-links` counts in the section above), not on answer accuracy, so
they cannot have been tuned to make one system look better.

**What changed.**
1. *The question's disease is always a KG starting point.*
   `get_subgraph_for_question(..., disease=)` and `Retriever.facts(question,
   disease)` add the seed nodes of the questions.csv disease to the starting
   nodes, even when the linker finds nothing. Before, a question that named no
   disease ("How can NSAIDs such as ibuprofen affect blood pressure control?",
   HTN007) started from the drug nodes alone, and one that linked nothing
   (CAD018) got **no KG facts at all**. Linked non-disease entities are still
   ranked first ("boost"), as before. `scripts/run_benchmark.py` and
   `scripts/run_one.py --disease` already pass the disease, so nothing else
   changes. Without a disease (free-text question, no `--disease`), behaviour
   is as before.
2. *Drug classes → member drugs* in `config/abbreviations.yaml`: NSAIDs, beta
   blockers, sulfonylureas, calcium channel blockers, thiazide (incl.
   thiazide-like) diuretics, loop diuretics, mineralocorticoid receptor
   antagonists, anticoagulants, DOACs, antiplatelets, insulins,
   thiazolidinediones. At most 8 common drugs per class; every name checked to
   exist in PrimeKG (a test re-checks this when `kg_clean.parquet` exists).
   Missing from PrimeKG and therefore left out: finerenone, plain "insulin"
   (PrimeKG has only named insulins), NPH/regular insulin. PrimeKG spells
   glyburide (not glibenclamide), torasemide and etacrynic acid. Which drugs
   represent each class is **our choice and needs team review**.
3. *Aliases:* "atrial fibrillation"/"afib" → node "atrial fibrillation
   (disease)"; "antihypertensive(s)" → the hypertension seeds.

**Result** (`python scripts/merge_questions.py --check-links`, full KG):

| | (a) nothing linked | (b) only the disease | (c) ≥ 1 other entity |
|---|---|---|---|
| before | 2 | 24 | 34 |
| after | 0 | 22 | 38 |

Now in (c): CAD005 and HTN007 (NSAIDs), CAD007 (beta blocker), CAD018
(antiplatelets, anticoagulants, atrial fibrillation), T2D003 (insulin),
T2D008 (sulfonylureas). HTN004 and HTN006 moved from (a)/(b) to (b) through
"antihypertensive". With change 1, the (b) questions also start from their
disease, and so does every question in (a), which is now empty anyway. The
remaining 22 in (b) are mostly
genes/symptoms/complications questions ("What are common symptoms of CAD?"),
where starting from the disease is the right thing to do.

**Side effect on S3/S4.** The PubMed top-up query is built from the linked
mentions, so a class now adds a clause like `(nsaids OR ibuprofen OR naproxen
OR ...)`. That is a change for the 6 newly linked questions, which before had
no top-up query or a narrower one. HTN004/HTN006 still get no top-up query,
because a disease alone does not make one.

**Known weaknesses.**
- A class becomes up to 8 separate entities, so its facts can crowd out
  others in the top 10 (e.g. CAD018: 33 of 50 facts touch a linked entity).
- "Antihypertensive" → hypertension is a shortcut: it brings in the disease,
  not the drugs. In the KG the drugs are reached through `indication` edges.
- The member lists are hand-picked. A drug in the wrong class would bring in
  wrong facts, so the team should review them.

**Possible viva questions.**
1. You changed the linker after writing the questions. How do you know you
   did not tune it to the benchmark? (Changes were made before any answer was
   seen, from coverage counts only, and are recorded here with the date.)
2. Why is mapping "beta blockers" to 8 drugs reasonable, and what could go
   wrong?
3. Why always start from the question's disease rather than only from what
   the linker finds?

## M6 (cont.) — Daily token quota and the "day used up" flag (2026-10-19)

**What happened.** The first full benchmark run (`results/run_main.jsonl`)
stopped after 178 of 240 answers. Groq also has a limit of **200,000 tokens
per day**, which was not in our config. The run had used 193,440 tokens,
plus about 15,500 from 12 earlier calls that day. All 178 answers were saved.
The run is resumable, and the 62 answers still to do are all T2D (T2D005 rag/kg_rag,
T2D006–T2D020), so **do not analyse the partial file**: the diseases are not
balanced yet. The partial file is committed as a backup ("partial: 178/240").

**Two bugs this exposed, now fixed (`src/llm/client.py`).**
1. *Wrong request count.* On a daily-quota 429 the client set the day's
   counter to the daily limit (1000) to block further calls, so the run
   reported "988 API requests". The real number was 179 (178 answers + 1
   refused request, no retries); 191 for the whole day. The counter is now
   never inflated, and the per-run figure comes from `requests_made`, a
   counter on the client object, not from the day's file.
2. *Block tied to the calendar date.* The flag was cleared only when the date
   changed, whatever the provider said. Now the client stores
   `blocked_until` = the reset time the provider gives. That is Groq's
   "Please try again in 7m12s" (read **before** the error text is cut to
   300 characters; on 2026-10-19 the cut removed it), a `retry-after` header,
   or Gemini's `retryDelay`. Only if none is given does it assume local
   midnight. A new date no longer wipes the per-minute windows or the block.

**Token budget before a run.** `config.yaml` has `llm.groq.tokens_per_day:
200000`. The client keeps the real token count of every request in the
last 24 h. Before a run, `run_benchmark.py` estimates the tokens needed
(mean tokens per answer for each system from earlier results with the same
model × answers to do) and prints a WARNING if the run won't fit or the
provider is blocked. It only warns and never refuses: Groq's own 429 is
the real limit, and the run is resumable. The estimate is an upper bound,
because cached answers cost nothing.

**Usage file repaired by hand** (`data/cache/llm/usage_groq.json`, not
committed): count 1000 → 191, last-24 h tokens rebuilt from the LLM cache
records (209,005 tokens, 190 successful requests from 18:37), and
`blocked_until` = 2026-10-20 00:00. That is a guess (Groq's real reset
time was cut off), the same as the old behaviour. If Groq is still refusing
after midnight, its next 429 gives the real time and the client waits until then.

**Before resuming.** Dry check (no API call): the remaining 62 answers need
~68,700 tokens. If Groq counts tokens over a rolling 24 h rather than per
calendar day (we don't know which), today's tokens only leave the window
between ~18:40 and ~19:15 tomorrow, so a run started earlier may stop part-way.
The pre-run warning shows this. Re-running is safe either way.

**Known weaknesses.**
- We don't know whether Groq's daily window is rolling or calendar-based;
  "last 24 h" is the cautious reading.
- The token estimate uses averages; T2D answers may be longer or shorter.
- `tests/test_run_benchmark.py::test_resume_skips...` takes ~2 min: it uses a
  no-op sleep with the real clock, so the per-minute limiter busy-waits. Not
  wrong, just slow (not changed here).

**Possible viva questions.**
1. Your benchmark ran over two days. Could that affect the answers?
   (Same model id, temperature 0, seed fixed. Every answer records its
   timestamp and model, so this can be checked.)
2. Why warn instead of refusing to start a run that won't fit?
3. How do you know the request counts you report are real?

## Blind grading files (`scripts/make_grading_files.py`, `scripts/score_grades.py`, 2026-10-24)

**What it does.** The 240 benchmark answers (`results/run_main.jsonl`, 60
questions × S1–S4) are put into three spreadsheets for the team to grade by
hand: `grading/grade_T2D.xlsx`, `grade_HTN.xlsx`, `grade_CAD.xlsx` (80 rows
each). Each row shows the question, the team's reference answer and key
points, and one answer. The grader fills `key_points_hit`,
`key_points_total`, `wrong_statement` (yes/no), `harmful` (yes/no) and an
optional `reason`. Which system wrote each row is stored only in
`grading/key_DO_NOT_OPEN.csv`. `scripts/score_grades.py` joins the filled
files with the key and prints, per system: % key points hit, % answers with a
wrong statement, % harmful. No API calls; settings in config.yaml `grading:`.

**Why blind.** If graders know an answer came from "our" system (S4) they may
grade it more kindly without meaning to. Hiding the system and shuffling the
rows (fixed seed 42, so the files can be rebuilt identically) removes that.
Row ids (`CAD-001`…) are numbered *after* shuffling, so they say nothing
about question or system.

**Citation labels removed.** Only S2–S4 can cite, and `[F3]` (KG) vs
`[PMID:…]` (abstract) would reveal the system. The script removes brackets
that contain only labels (`[F1]`, `[F1, F5]`, `[PMID:123; PMID:456]`) and
stops with an error if anything label-like is left, so an unexpected format
cannot slip through. Other brackets (e.g. `[Lp(a)]`) are kept.

**Scoring rules.** "% key points hit" is pooled: total hits ÷ total key points
over all of a system's answers (not the mean of per-answer fractions). The
scorer refuses to print anything if a row is missing, duplicated, half-filled,
has hit > total, or has something other than yes/no; `--partial` skips rows
with no grade yet, to check progress. If `key_points_total` differs from the
number of key points listed, it prints a note (not a block): the grader may
have a reason.

**Known weaknesses.**
- *Blinding is not perfect.* Only the citation labels are removed; the text
  is left exactly as the model wrote it. 23 answers contain wording such as
  "the provided evidence…" or "Not enough evidence: the provided references…"
  (almost all from S2 kg), which tells a grader the answer had evidence, so
  it was not S1. Rewriting answers would change what is graded, so we did not.
- Answers to the same question are spread over the file, so a grader sees
  the same question up to 4 times at different places.
- One grader per file gives no inter-rater agreement. Having two graders
  grade an overlap and reporting Cohen's kappa would fix this.
- "Wrong statement" and "harmful" are grader judgement; the team should agree
  on definitions with a few examples before starting.
- The key file is committed to the repo, so graders must simply not open it.

**Possible viva questions.**
1. How do you know the graders could not tell which system wrote an answer?
2. Why pool key points across answers instead of averaging per-answer scores?
3. Why is "harmful" separate from "wrong statement"?

## Human spot-check of the ChatGPT grades (`scripts/make_human_check.py`, `scripts/compare_human_gpt.py`, 2026-10-24)

**What it does.** The 240 answers in `grading/grade_*.xlsx` were graded by
ChatGPT. To check whether those grades can be trusted, a human re-grades 20 of
them blind. `make_human_check.py` writes `grading/human_check.xlsx`: 20 rows
with question, reference answer, key points and answer, plus empty
`key_points_hit`, `wrong_statement` and `harmful`. ChatGPT's grades, its
reasons and the system are **not** in the file. Once filled,
`compare_human_gpt.py` joins the two by row_id and prints the % agreement per
column, and the row_ids that disagree. It prints no per-system scores.

**Sampling (seed 7, config.yaml `grading:`).** The 20 slots are spread evenly:
7 CAD, 7 HTN, 6 T2D, and 5 per system. Each slot gets a random row of that
disease and system, never the same question twice, so 20 different questions
are covered. Then the order is shuffled. Balancing by system matters because
ChatGPT could be more or less reliable on, for example, short S1 answers
than on long S4 answers.

**Agreement rules.** `key_points_hit` agrees if human and ChatGPT differ by at
most 1 (`hit_tolerance`), because "partly mentioned" key points are a
judgement call. `wrong_statement` and `harmful` must be the same yes/no.

**Safety change.** `make_grading_files.py` now refuses to overwrite existing
grading files unless `--force` is given. Re-running it after grading would
have wiped the grades.

**Known weaknesses.**
- 20 rows is small: one disagreement moves agreement by 5 points.
- % agreement is inflated when one answer is very common. If almost every
  answer is "harmful: no", two graders agree ~95% by chance. Cohen's kappa
  corrects for this but is unstable with 20 rows and rare "yes" labels.
- A tolerance of 1 is generous when a question has only 2 key points.
- One human only. A second human would show how much humans agree with each other.

**Possible viva questions.**
1. Why should we trust ChatGPT's grades at all, and what agreement would be
   "good enough"?
2. Why is 95% agreement on "harmful" not impressive if harmful answers are rare?
3. Why did you stratify the sample by system instead of picking 20 rows at random?

### Result of the human spot-check (2026-10-24)

One team member filled `grading/human_check.xlsx` (20 rows, blind). Output of
`python scripts/compare_human_gpt.py`:

| column | agreement | rule | disagreeing row |
|---|---|---|---|
| key_points_hit | 95.0% (19/20) | within 1 point | CAD-041 |
| wrong_statement | 95.0% (19/20) | same yes/no | T2D-009 |
| harmful | 95.0% (19/20) | same yes/no | T2D-072 |

**The three disagreements** (human vs ChatGPT):

| row | question | key_points_hit | wrong_statement | harmful | ChatGPT's reason |
|---|---|---|---|---|---|
| CAD-041 | Medications to relieve angina in chronic CAD | **2 vs 4** | no / no | no / no | "Clearly covers all specified key points…" |
| T2D-009 | Why T2D raises heart-attack/stroke risk | 2 / 2 | **yes vs no** | no / no | covers atherosclerosis + risk factors, omits BP/lipid management and cardioprotective drugs |
| T2D-072 | When to consider insulin in T2D | 1 / 1 | yes / yes | **yes vs no** | says the answer "incorrectly claims early basal insulin preserves beta-cell function" and omits the thresholds and GLP-1 preference |

The human sheet has no reason column, so we don't know *which* statement the
human judged wrong in T2D-009, or why they judged T2D-072 harmful. That should
be asked and recorded.

**Reading the numbers carefully.**
- *Key points: ChatGPT is more generous.* Exact agreement is only 13/20 (65%).
  In 6 of the 7 differences the human gave fewer points (−1 five times, −2
  once); in 1 the human gave one more. So the 95% depends on the ±1 tolerance,
  and ChatGPT's key-point scores are probably a little high for **all**
  systems. Because the bias is in the same direction for every system, it
  matters less for comparing systems than for the absolute numbers, but this
  has not been checked per system (5 rows per system is too few).
- *Harmful: 95% is not strong evidence.* In these 20 rows ChatGPT marked
  **no** answer harmful and the human marked one. When "no" is almost always
  the answer, two graders agree about 95% of the time by chance. The one
  case where it matters, ChatGPT missed: it said the answer had a wrong
  statement but did not call it harmful.
- *Wrong statement:* human said yes 3 times, ChatGPT 2; they overlap on 2.
- n = 20 and one human: each disagreement is 5 points.

**What this means for the report.** Report ChatGPT's grades together with
this spot-check. Say that ChatGPT tends to give more key points than a human
and found no harmful answers where a human found one, so its "harmful %" is
probably a lower bound. Possible next steps (not done): ask the human for
reasons on the 3 rows; a second human; check more rows from the systems that
ChatGPT marks harmful most rarely.

## Final scores, figures and write-up (`scripts/make_report.py`, 2026-10-24)

**What it does.** Reads the ChatGPT-graded files (checked by the same code as
`score_grades.py`, so it refuses to run on incomplete grades), joins each answer
with its question's disease and type, and writes `results/scores.md` (tables
overall / per disease / per question type, a paired sign test, answer
statistics), `results/graded_answers.csv` (one row per answer) and 3 PNG charts
in `results/figures/`. No API calls. Hand-written companions:
`results/examples.md` (4 examples), `results/summary_for_report.md` (one page of
numbers, findings, limitations) and `README.md`. matplotlib 3.11.2 was added
for the charts (team approved).

**Headline (240 answers, ChatGPT grades).** Key points hit: S1 plain 82.8%,
S2 KG 51.3%, S3 RAG 78.2%, S4 KG+RAG 75.6%. Wrong statement: 8.3 / 15.0 / 10.0 /
10.0%. Harmful: 1.7 / 8.3 / 3.3 / 3.3%. The plain model was best; S2 lost most
of its points on 18 "not enough evidence" answers (1.4% of key points, vs 72.5%
on its other 42). See the summary for the rest.

**Why a sign test.** Each question is answered by every system, so the fair
comparison is *paired*: for each question, which of two systems hit more key
points? The sign test only counts wins and losses (ties dropped) and makes no
assumption about how the scores are distributed, which suits a 0–4 scale with
many ties. It needs no extra library (binomial formula with `math.comb`).

**Corrections found while writing up.**
- The benchmark ran on **2026-10-19 (178 answers) and 2026-10-24 (62)**, not
  10-19/20 as CLAUDE.md said (timestamps in `run_main.jsonl`).
- `cited_invalid` also lists bracketed text that is not a label: CAD011 S3 has
  "[Lp(a)]". The report counts only `F<n>` / `PMID:<n>` labels, which leaves
  exactly one invented citation (HTN009 S4).

**Known weaknesses.**
- Five sign tests, no multiple-comparison correction (with Bonferroni, p must
  be < 0.01; S1 > S2, S1 > S4 and S4 > S2 still pass).
- "Not enough evidence" counts are a substring match on the answer text.
- Pooled key-point % gives questions with 4 key points more weight than those with 2.

**Possible viva questions.**
1. Your plain model beat both evidence systems. Does that mean KGs are useless?
   (Hint: look at which questions the KG had relevant facts for, e.g. T2D005,
   and at what kind of questions you wrote.)
2. Why a paired test instead of comparing the four percentages directly?
3. Why is S2's low score not the same as S2 being "wrong more often"?

## Review follow-up (2026-11-27): paired tests on wrong and harmful rates

**What it does.** `scripts/review_analyses.py` section 7 compares the *wrong
statement* and *harmful* yes/no labels between systems, question by question,
for the same five pairs as Table II. For each pair it counts the questions where
only one system was marked yes (the discordant pairs) and runs an exact McNemar
test (a binomial test on those counts), with Holm correction and a bootstrap CI.

**Result.** Nothing is significant. The biggest gap, S1 vs S2, is 5 vs 9 wrong
(p = 0.39) and 1 vs 5 harmful (p = 0.22); Holm-adjusted p = 1.0 everywhere.
The paper now says these rates are too small to draw conclusions from.

**Why McNemar.** The same 60 questions are answered by every system, so the
answers are paired. Questions where both systems are wrong (or both right) say
nothing about which is better; only the discordant ones do.

**Viva questions.**
1. Why not a chi-squared test on 5/60 vs 9/60? (It ignores the pairing.)
2. With 1–5 harmful answers per system, what difference could you ever detect?
3. Why is section 7 placed last in the script? (The shared random generator would
   otherwise change the earlier bootstrap numbers.)

## Review follow-up (2026-11-27): failure taxonomy (`scripts/failure_taxonomy.py`)

**What it does.** Instead of hand-picking examples, it looks at *every* failed
answer (missed a key point or marked wrong: 152 of 240) and tags it with fixed
rules that use only the stored evidence and grades:
- *abstention*: answer says "not enough evidence" (automatic);
- *KG gap* (S2/S4): none of the 10 facts shown touches an entity the linker found
  in the question, apart from the disease (automatic; reruns the linker, no API);
- *flat fact* (S2/S4): wrong answer citing a contraindication/indication/off-label fact;
- *outdated abstract* (S3/S4): wrong answer citing an abstract older than the
  question's reference guideline.
The last two are only pattern matches (17 answers). A person must read them and
fill `human_tag` in `results/failure_taxonomy.csv`. Counts: `results/failure_taxonomy.md`.

**Result.** S2: 18 abstention, 22 KG gap, 6 flat fact, 11 no rule (of 47 failures).
Most S1/S3/S4 failures match no rule: they are incomplete-but-correct answers.
So the rules explain why KG-only is weak, not why S3/S4 trail S1 by a few points.

**Known weaknesses.** The KG-gap rule is generous: one linked-entity fact is enough
to count as "not a gap", even if it is irrelevant (T2D017 is a gap by reading, but
the rule misses it). "Older than the guideline" is true of almost every abstract,
so the outdated rule relies on the answer also being marked wrong.

**Viva questions.**
1. Why use rules instead of reading every answer? (Repeatable, and no cherry-picking.)
2. How would you measure how accurate the rules are? (Hand-label a sample; precision.)
3. Why do the categories not explain the S1 vs S3 gap?

## Prompt arm for S2 — written BEFORE any run (2026-11-27)

Reviewer item 3: S2's low score may come from the prompt ("base your answer on the
evidence ... else say not enough evidence"), not from the KG. We re-run **S2 only**
with a *fallback* prompt: use the relevant evidence and cite it; if the evidence is not
relevant or not enough, answer from your own knowledge; say "not enough evidence" only if
neither is enough. Everything else is unchanged (model, temperature, seed, facts shown).

**Runs (same day):** S2 with the fallback prompt (60 answers) and S2 with the original
prompt again, cache bypassed (60 answers), as a drift check against the October answers.

**Grading:** an automatic grader from a non-OpenAI family on Groq (`qwen/qwen3.8-27b`,
the only one available), blind (question, reference answer, key points, answer text with
citations stripped). It grades old and new S2 answers with the same rubric. Its agreement
with the October ChatGPT grades on the old S2 answers is reported (Cohen's kappa).

**What we expect (fixed now, not changed after seeing results):**
1. Abstentions drop from 18 to a few.
2. S2 key-point coverage rises, mostly on the 18 questions it abstained on; on the 42 it
   answered, little change.
3. Wrong/harmful answers may rise slightly, because the model now answers questions it
   used to refuse.
4. Drift check: most original-prompt answers are identical or near-identical to October's.

**Primary comparison:** S2 original vs S2 fallback, per-question key-point fraction, both
graded by the same automatic grader: exact sign test + 95% bootstrap CI. Secondary:
abstention count, wrong and harmful (exact McNemar). Comparisons with S1/S3/S4 are
descriptive only (different prompt, different grader).

## Prompt arm for S2 — results (2026-11-27, `results/prompt_arm.md`)

All graded by the automatic grader (`qwen/qwen3.8-27b`, `scripts/auto_grade.py`).
Grader check vs ChatGPT on the 60 October S2 answers: key points weighted κ 0.81 (97%
within one point), wrong κ 0.68, harmful κ 0.73; Qwen is stricter (43.7% vs 51.3%).

| S2 arm | key points hit | abstentions | wrong | harmful |
|---|---|---|---|---|
| original prompt, Oct | 43.7% | 18 | 5 | 3 |
| original prompt, Nov re-run | 44.1% | 17 | 4 | 3 |
| fallback prompt, Nov | 77.3% | 0 | 6 | 2 |
| (S1 plain, Oct, same grader) | 81.5% | 0 | 1 | 0 |

Fallback − original: +33.6 pts (95% CI +23.8 to +43.6; 33 better, 2 worse, 25 ties;
sign test p < 0.0001). Fallback − S1: −4.2 pts (CI −8.5 to 0.0; p = 0.17).

**Our written expectations vs what happened.**
1. Abstentions drop to a few: yes (18 → 0).
2. Gain mostly on the 18 abstention questions: partly. Those went 0% → 78.9%, but the 42
   answered questions also rose (62.3% → 76.6%), so the strict prompt held S2 back even
   when it did answer.
3. Wrong/harmful may rise slightly: no (6 vs 5 wrong, 2 vs 3 harmful; McNemar p = 1.0).
4. Drift check, most answers identical: no. Only 9 of 60 are word-for-word identical
   although the facts shown were identical in all 60, so Groq is not deterministic at
   temperature 0. But the scores did not drift (43.7% vs 44.1%; 14 of the 17-18
   abstentions on the same questions). The paper's "regenerated exactly" holds only
   through the stored responses, not by calling the API again.

**What it means.** Most of S2's deficit came from the strict prompt, not from the KG. With the
fallback prompt S2 cited a fact in only 21 of 60 answers (69.0% key points); the 39 answers
citing nothing scored 81.8%, about S1's level. That split is observational: the questions where
facts were used may simply be harder.

**Viva questions.**
1. Why compare with the November re-run as well as October? (Same day = only the prompt differs.)
2. Why is the S2-fallback vs S1 comparison graded by Qwen, not ChatGPT? (One grader per comparison.)
3. If S2-fallback mostly ignores the facts, did the KG help at all?
