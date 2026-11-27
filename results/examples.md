# Four examples from the benchmark run

From `results/run_main.jsonl` (Groq `openai/gpt-oss-120b`, temperature 0) and
`results/graded_answers.csv` (ChatGPT grades). Answers are **shortened**: "…" marks
cut text, and the words kept are the model's own. These are model outputs, not
medical advice, and we have not checked their medical content ourselves beyond
the grading.

"KP" = key points hit / key points listed for that question.

---

## 1. Metformin and kidney disease (T2D005): the KG helps on a safety question

**Question.** When is metformin contraindicated in a patient with type 2 diabetes
and impaired kidney function?
**Key points (team):** eGFR below 30 | contraindicated | do not generally
initiate at eGFR 30–45 | monitor kidney function.

| System | Answer (shortened) | KP |
|---|---|---|
| S1 plain | "contraindicated when … eGFR falls below 30 … In patients with moderate renal impairment (eGFR 30–45) metformin may be used with dose reduction and close monitoring…" | 3/4 |
| S2 KG | "should not be used in patients whose kidney function is severely reduced … below about 30 … In milder kidney impairment (eGFR 30–45) metformin is generally avoided or used only with dose reduction and close monitoring." Cites F1–F5. | 4/4 |
| S3 RAG | "contraindicated in … moderate to severe renal impairment … eGFR below 30 … between 30 and 45 … generally discouraged or requires dose reduction and close monitoring…" Cites PMID:26773926. | 3/4 |
| S4 KG+RAG | Same as S3, plus "This contraindication also applies to chronic kidney disease and end-stage renal failure…" Cites F1, F3–F5 and PMID:26773926. | 4/4 |

**What happened.** The KG had exactly the right facts here: the top 5 were
"Metformin — contraindication → impaired renal function / kidney disease / chronic
kidney disease / chronic renal failure / end stage renal failure". S2 and S4 cite
them and got 4/4. The eGFR numbers (30, 45) are **not** in the KG; they come from
the model's own knowledge (S2) or from the abstract (S4). All four answers are
correct; the difference is that the grader felt S2 and S4 said "generally avoided"
in the 30–45 range more clearly. A small difference on one question, but it is
the kind of question (a drug + a condition + "contraindicated") the KG is built for.

---

## 2. SGLT2 inhibitors with heart failure and CKD (T2D017): a KG gap

**Question.** Which glucose-lowering medication class is particularly useful for
a patient with type 2 diabetes, heart failure, and chronic kidney disease?
**Key points:** heart failure | chronic kidney disease | SGLT2 inhibitor with
proven benefit | assess eGFR and safety risks.

| System | Answer (shortened) | KP |
|---|---|---|
| S1 plain | "SGLT2 inhibitors are especially beneficial … reduce heart failure hospitalizations and slow the progression of kidney disease … such as empagliflozin or dapagliflozin." | 3/4 |
| S2 KG | "SGLT2 inhibitors are especially beneficial … improve heart failure outcomes and slow kidney disease progression." **Cites nothing.** | 3/4 |
| S3 RAG | "SGLT2 inhibitors … reduce heart-failure hospitalizations and slow CKD progression…" Cites 3 abstracts. | 3/4 |
| S4 KG+RAG | Same message as S3, cites the same 3 abstracts, **no KG fact**. | 3/4 |

**What happened.** PrimeKG has **no edge** between any SGLT2 inhibitor and heart
failure (found in development, see NOTES.md M3). The 10 KG facts shown were
"Metformin — contraindication → CKD", "Saxagliptin — contraindication → CKD" and
gene–CKD links (ADIPOQ, TGFB1, CPT1A, …). None of them answers the question.
S2 still gave the right answer, **but from the model's own memory**, and
correctly cited none of the facts. So S2 scored well here *without* any help from
the KG; the evidence it was given was irrelevant. In S4 the abstracts carried the
answer and the KG facts were ignored. No system mentioned checking eGFR or safety
risks (the 4th key point). Error type: "nothing relevant found" (on the KG side).

---

## 3. Family history of hypertension (HTN009): a made-up PMID

**Question.** Does hypertension run in families, and what does family history mean
for an individual's risk?
**Key points:** inherited susceptibility | multiple genetic and environmental
factors | family history increases risk | not deterministic.

| System | Answer (shortened) | KP |
|---|---|---|
| S1 plain | "does have a hereditary component … genetic factors, shared lifestyle habits, and environmental influences … it does not guarantee it…" | 4/4 |
| S2 KG | "often runs in families … essential hypertension has a genetic component [F2][F3] … multifactorial … [F6]" | 3/4 |
| S3 RAG | "twin and genetic studies indicate that about 50% of the risk … is inherited [PMID:27884229] …" | 4/4 |
| S4 KG+RAG | "… inherited in a multifactorial manner [F2][F3][F6]. Twin studies estimate that about half of an individual's risk … is due to inherited factors **[PMID:27884284]** …" | 4/4 |

**What happened.** S4 cited **PMID:27884284, which was not among the 5 abstracts
it was shown**. The abstract that *was* shown, PMID:27884229 ("What Have We Learned
from the Genetics of Hypertension?"), says "Twin studies show that about half the
risk of hypertension development is inherited", the same claim. So the model most
likely mis-copied the number (the last three digits differ). We have not checked
whether 27884284 is a real PubMed record or what it is about. Either way a reader
following that citation would not find the claim. Our citation check
(`cited_invalid`) caught it automatically; it is the **only** invented `[F..]` /
`[PMID:..]` label in all 240 answers. The grader did not mark it as wrong, because
the grader sees the answer with citation labels removed (to keep grading blind),
so invented citations are **not** reflected in the scores.

Side note: ChatGPT's reason for the S1 grade ("common genetic variants … cannot
replace measured blood pressure") reads like it belongs to a different question
(HTN012). The grade itself (4/4) fits the answer, but this is a sign the grader
sometimes mixes up rows.

---

## 4. Complications of uncontrolled hypertension (HTN014): S2 says "Not enough evidence"

**Question.** What major cardiovascular complications can develop from
long-standing uncontrolled hypertension?
**Key points:** coronary artery disease | heart failure | stroke | risk reduction
through BP control.

| System | Answer (shortened) | KP |
|---|---|---|
| S1 plain | "left ventricular hypertrophy, which can progress to heart failure … coronary artery disease and myocardial infarction … atrial fibrillation … aortic aneurysms … stroke." | 3/4 |
| S2 KG | "**Not enough evidence**: the provided references describe genetic associations with hypertension but do not detail the major cardiovascular complications…" | 0/4 |
| S3 RAG | "myocardial infarction (heart attack), heart failure, and ischemic or hemorrhagic stroke…" Cites PMID:29625630. | 3/4 |
| S4 KG+RAG | Same as S3 plus "chronic kidney disease, coronary artery disease, peripheral arterial disease … dementia." | 3/4 |

**What happened.** The 10 KG facts were gene and exposure links ("hypertension —
associated with → NOS3 / NOS2 / ECE1 / VEGFA", "malignant hypertension — associated
with → REN", "hypertensive disorder — linked to → acenaphthylene"). PrimeKG's
direct disease–disease edges for our 3 hypertension nodes (36 of them) are
"parent–child" (is-a-kind-of) links, and none names heart failure, stroke or
coronary disease. PrimeKG simply has no "X is a complication of hypertension"
relation, so the KG had nothing useful to give.
Following the prompt ("say not enough evidence when you cannot answer"), S2
refused and scored 0/4, while the plain model answered well from memory.

This is the main reason S2 scores lowest overall. S2 said "not enough evidence"
(or "the provided evidence does not…") on **18 of 60** questions; those 18
answers hit 1.4% of their key points. On the other 42 questions S2 hit 72.5%.
The refusal is **honest** (none of the 18 was marked wrong or harmful), but it
means the KG alone often does not contain what a clinical question needs, or
our retrieval does not find it.
