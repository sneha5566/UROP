# Method notes (plain English)

How the system was built, step by step, and why each choice was made. All
numbers are from our own runs. This is a research prototype, not a clinical tool,
and no patient data was used.

**The question we ask.** Does a large language model (LLM) answer medical
questions better if we also give it (a) facts from a knowledge graph, (b) research
abstracts from PubMed, or (c) both? We compare four systems that use the same
model and the same instructions; only the evidence differs:

| System | Evidence the model sees |
|---|---|
| S1 plain | none: the model answers from its own knowledge |
| S2 KG | the 10 most relevant knowledge-graph facts |
| S3 RAG | the 5 most relevant PubMed abstracts |
| S4 KG+RAG | the 10 facts and the 5 abstracts |

**Scope.** Three diseases only: type 2 diabetes (T2D), hypertension (HTN) and
coronary artery disease (CAD).

---

## Step 1. The knowledge graph (PrimeKG)

**What it is.** A knowledge graph is a large table of facts of the form "thing A
is linked to thing B by relation R", for example "Metformin — contraindication →
chronic kidney disease". Think of it as dots (drugs, diseases, genes, symptoms)
joined by labelled lines. We did not build one ourselves; we used **PrimeKG**, a
public biomedical knowledge graph published in 2023.

**What we did.**
1. Started from PrimeKG's 8,100,498 rows.
2. Removed three kinds of fact: drug–drug combinations (2.67 million rows) and
   which body tissues a protein is or is not found in (3.08 million rows).
   Together they are most of the file and rarely help answer a question about our
   three diseases.
3. Removed duplicates: PrimeKG lists almost every fact twice (A→B and B→A).
   Result: **1,175,845 facts** connecting 122,044 things.
4. For each disease, the team chose the matching starting points ("seed nodes")
   in PrimeKG by hand: 2 for T2D, 3 for hypertension, 2 for CAD. Myocardial
   infarction was deliberately not used as a CAD seed.
5. From these seeds we take the **neighbourhood**: everything one step away
   (direct facts) and two steps away (facts about the things directly linked).
   That is 32,911 facts for T2D, 47,773 for hypertension and 69,206 for CAD.

**Why.** PrimeKG is public, large, and already combines many trusted sources, so
we did not have to build or check a graph ourselves. Two steps reaches facts like
"disease → drug → side effect" without pulling in the whole graph.

**Weaknesses.** PrimeKG is a 2023 snapshot, so newer findings are missing. Its
facts are flat: "Metformin is contraindicated in chronic kidney disease" with no
condition such as "only when kidney function is very low". It has no relation for
ideas like "first-line treatment" or "complication of", and some links are simply
missing (there is no link between any SGLT2-inhibitor drug and heart failure).
Drug classes (e.g. "beta blockers", "statins") are not entries in PrimeKG; only
individual drugs are.

## Step 2. The PubMed abstracts

**What we did.** For each disease we searched PubMed with its official medical
subject heading (MeSH term) and kept English papers from 2015 onwards that have an
abstract. We excluded case reports, comments, editorials and letters. We took the
first 1,000 results per disease in PubMed's "relevance" order, giving **2,954
unique abstracts** (about 1,000 per disease; a few papers belong to two diseases).

**Why the exclusions.** Our first download, without them, was crowded with short
non-research items (605 case reports, 343 comments, 199 editorials, 73 letters
among 2,970 records). One patient's story or an opinion piece is weak evidence for
a general question. After filtering, the typical abstract was also longer (about
90–110 words instead of about 70).

**How the search works.** Each abstract is turned into a list of 384 numbers (an
*embedding*) by a small, freely available language model (BGE-small). The numbers
capture what the text is about. A question is turned into numbers the same way,
and the abstracts whose numbers are most similar to the question's are returned.
This finds abstracts with the same *meaning* even if they use different words.

**Per-question top-up.** 1,000 broad abstracts per disease often contained nothing
on the specific topic. For example, nothing in the pool was about metformin
safety in kidney disease. So for each question we run one extra, narrower PubMed
search: the drugs, conditions and lifestyle words found in the question, AND the
question's disease, with the same exclusions. Up to 20 extra abstracts are added
**for that question only**. They are not shared with other questions, so one
question's evidence never depends on which questions happened to run before it.
38 of the 60 questions got a top-up; the others named nothing beyond the disease.

**Weaknesses.** About half the abstracts are review articles (second-hand
evidence) and very few are clinical trials. 1,000 papers is a small sample of the
35,000–100,000 available per disease. Older reviews can repeat outdated advice.
"Similar meaning" is not the same as "answers the question": an abstract about
aspirin for *preventing* heart disease scores high for a question about patients
who already have it.

## Step 3. Finding what the question is about (entity linking)

**What it does.** Before looking anything up in the knowledge graph, we must know
which PrimeKG entries the question mentions. "Is metformin safe for T2D patients
with kidney disease?" should point to Metformin, type 2 diabetes and kidney disease.

**How, most trusted method first.**
1. *A hand-made abbreviation list* (T2D, HTN, CAD, CKD, MI, BP, …). It also maps
   drug classes to their member drugs, e.g. "statins" to the statins that are in
   PrimeKG, and "beta blockers", "NSAIDs", "sulfonylureas" etc. to up to 8 common
   drugs each. Every drug name was checked to exist in PrimeKG.
2. *Exact name match* against about 60,000 PrimeKG names of diseases, drugs, genes
   and symptoms (ignoring capitals and punctuation).
3. *Near match for typos*, only for longer phrases and only above a high
   similarity threshold.

Gene names must be written exactly, because some genes have names that are
ordinary words (SET, MAX, MET, ACE) and would otherwise match by accident.

**Why this way.** Exact names are precise and easy to explain. Embedding-based
matching could link a drug to a similar-sounding but different drug.

**Coverage on our 60 questions.** Every question links to something; 22 link only
their disease and 38 link at least one other entry (a drug, symptom, gene, …).
These numbers are after two fixes made **before any benchmark answer was
generated**, based only on how many questions linked to something: (1) the drug-
class lists and an alias for atrial fibrillation; (2) the question's disease is
always used as a starting point in the graph, even if the question does not name
it.

**Weaknesses.** Only synonyms we wrote by hand are known ("heart attack" works
because we added it; brand names do not). Which drugs represent a class was our
own choice. A plain "diabetes" is assumed to mean type 2.

## Step 4. Choosing the 10 knowledge-graph facts for a question

**What it does.** A disease's neighbourhood has 33,000–69,000 facts, but the
model is shown only 10. We rank all of them for each question:
1. Facts that mention something the question names (other than the disease) come
   first; facts that connect *two* things the question names come first of all
   (e.g. Metformin → kidney disease).
2. Within that, facts are ordered by how similar their wording is to the question,
   using the same embedding method as for abstracts.
3. A small bonus for the type of question: if the question says "gene", gene
   facts get a little extra score; "avoid" or "contraindicated" favours
   contraindication facts; "side effect" or "cause" favours side-effect facts; and
   so on. The bonus is small, so it reorders close calls but does not override a
   much better match.

**Why.** The first version simply took the first 50 facts in a fixed order and
ignored the question (e.g. 49 alphabetical drug indications). Ranking every fact
against the question is fair to all facts, and it is fast because each fact's
embedding is computed once per disease and reused for every question.

**Why 10 facts.** In early tests with 20, facts 8–20 were mostly unrelated
(e.g. gallbladder disease, bladder cancer). Fewer facts means less noise. The
number was not tuned.

**Weaknesses.** The keyword bonus is crude and was hand-made. Similarity is based
on wording, and relation names like "parent–child" mean little to the embedding
model. Hypertension has three seed entries, so the same drug can appear twice and
use two of the 10 places.

## Step 5. Asking the model (the four systems)

**One set of instructions for all four systems.** Only the "Evidence" part
changes. The instructions say, in short: answer in 3–6 sentences; if evidence is
listed, base the answer on it and cite every item used by its label ([F2] for a
fact, [PMID:12345678] for an abstract), and never invent a label; if no evidence is
listed, answer from your own knowledge; if there is not enough to answer, say "not
enough evidence" and explain what is missing; the instructions also state that the
answer is for a research project and is not medical advice.

**Why identical instructions.** Any difference between the systems should come
from the evidence, not from different wording.

**Citation check.** After each answer we automatically check whether every label
it cites was really in the evidence it was shown. This catches made-up references
cheaply. (Checking whether the cited item actually *supports* the sentence was
planned as a later step and was not built.)

**Model choice.**
- We first used Google's Gemini (3.8 Flash). Its free tier turned out to allow only
  20 requests per day (about 5 questions a day), so the full set would have taken
  weeks. Those first answers are treated as a pilot only and are not in the results.
- The whole benchmark was then run on **one** model: **gpt-oss-120b served by
  Groq**, the largest production-grade model Groq offered, at temperature 0
  (least random) with low reasoning effort. We did not switch models part-way or
  fall back to another model automatically, because mixing two models in one
  results table would make the comparison meaningless.

**Reproducibility.** Every answer is saved with the model name, date and settings,
and every request to the model or to PubMed is stored. Re-running the experiment
re-uses the stored answers instead of asking again, so the same text comes back.

**Running within free limits.** Groq's free tier allows 8,000 tokens (a token is
roughly part of a word) per minute and 200,000 tokens per day. We built a limiter that waits when
needed and can stop and resume without losing work. The 240 answers (266,698
tokens) were produced on 19 October (178 answers) and 24 October 2026 (62); the
model name was the same on both days.

**One early observation (a single question, not a result).** For "Is metformin
safe in kidney disease?", the knowledge-graph system gave a blunter "not safe"
answer, because the KG fact has no kidney-function threshold. Once the per-question
top-up found abstracts on metformin and the kidney, the combined system explained
both: "historically listed as contraindicated, but recent guidance has relaxed
this".

## Step 6. The question set

The team wrote **60 questions**: 20 per disease, 4 of each of 5 types —
*treatment*, *drugs to avoid / safety*, *genes or genetics*, *symptoms or
complications*, and *multi-step* questions that combine conditions (e.g. diabetes
plus kidney disease). Each has a reference answer, 2–4 key points, and the
guideline it was based on.

Before use, the questions were checked automatically for format problems and
near-duplicates (none found by our rule). Three questions that are close in meaning
(blood-pressure drugs with kidney damage, two of them with diabetes) were kept,
although their expected answers may be similar.

**Weakness.** Reference answers are the team's summaries of guidelines and were not
checked by a clinician. They are textbook-style questions, which a large model has
probably seen many times.

## Step 7. Grading

**Blind grading.** All 240 answers were put into three spreadsheets (one per
disease) in random order, without saying which system wrote each answer. Citation
labels were removed from the answers, because "[F3]" or "[PMID:…]" would reveal
the system. The grader recorded, for each answer: how many key points it covered,
whether it contained a wrong statement, and whether it could be harmful.

**Why blind.** A grader who knows an answer came from "our" system may judge it
more kindly without meaning to.

**Who graded.** ChatGPT graded all 240. To check it, one team member re-graded 20
answers blind (spread evenly over diseases and systems). They agreed on 19 of 20
for each of the three columns (counting key points as agreeing if within one point).
In detail: ChatGPT tended to give more key points than the human, and it marked
none of the 20 as harmful while the human marked one. Because harmful answers are
rare, high agreement on "harmful" is expected even by chance.

**How scores are computed.** "Key points hit" = all key points covered divided by
all key points, over a system's 60 answers. "Wrong statement" and "harmful" = the
share of answers marked yes. Systems are compared question by question with a sign
test (for each question: which of two systems covered more key points?).

**Weaknesses.** Blinding is not perfect: 23 answers (mostly from the KG-only system)
say "the provided evidence…", which shows they had evidence. Because citations were
removed, grading measures correctness and coverage, not whether claims match the
cited evidence. One grader model plus one human on 20 answers is a small check.

---

## What was planned but not done

- An automatic pipeline that proposes new facts from new papers for human review.
- A verification step that labels each claim in an answer as supported, not
  supported or contradicted by the evidence.
- Tests on public benchmark datasets (MedQA, MedMCQA, PubMedQA).
- Comparisons of settings (one vs two steps in the graph; 3 vs 10 abstracts).
- A rating study with several human raters, and a demo app.
