"""The one prompt template shared by S1-S4. Only {evidence} differs between systems.

Keeping the wording identical is what makes the comparison fair: any accuracy
difference should come from the evidence, not from different instructions.
"""

from __future__ import annotations

NO_EVIDENCE = "(none provided)"

TEMPLATE = """You are helping with a university research project on medical question answering. \
Your answer is not medical advice.

Question:
{question}

Evidence:
{evidence}

Instructions:
- Answer the question in 3 to 6 sentences.
- If evidence is listed, base your answer on it and cite the label of every evidence \
item you used, in square brackets in the text, e.g. [F2] or [PMID:12345678]. Only use \
labels that appear in the evidence list; never invent a label.
- If no evidence is listed, answer from your own knowledge and leave "cited" empty.
- If the evidence (or, when none is listed, your knowledge) is not enough to answer, \
say "not enough evidence" and explain what is missing.
- Reply with JSON only: {{"answer": "<your answer>", "cited": ["<label>", ...]}}, where \
"cited" lists the labels you used, without brackets (e.g. "F2", "PMID:12345678")."""

# "fallback" variant (review item 3, NOTES.md 2026-11-27): identical except the two
# evidence bullets. The model may answer from its own knowledge when the listed evidence
# is irrelevant or insufficient, and abstains only if neither is enough. Used for the
# S2 prompt-arm experiment only; the main results use "strict" (TEMPLATE above).
FALLBACK_TEMPLATE = TEMPLATE.replace(
    """- If evidence is listed, base your answer on it and cite the label of every evidence \
item you used,""",
    """- If evidence is listed, use the items that are relevant to the question and cite the \
label of every evidence item you used,""").replace(
    """- If the evidence (or, when none is listed, your knowledge) is not enough to answer, \
say "not enough evidence" and explain what is missing.""",
    """- If the listed evidence is not relevant or not enough, answer from your own knowledge \
instead. Say "not enough evidence" (and explain what is missing) only if neither the \
evidence nor your own knowledge is enough to answer.""")
assert FALLBACK_TEMPLATE.count("own knowledge") == 3, "fallback edit did not apply"

PROMPT_VARIANTS = {"strict": TEMPLATE, "fallback": FALLBACK_TEMPLATE}

# JSON schema passed to Gemini's structured-output mode (response_json_schema).
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "cited"],
}


def build_prompt(question: str, evidence_block: str, variant: str = "strict") -> str:
    """Input: question, evidence block text ("" = no evidence), prompt variant
    ("strict" = main experiment, "fallback" = prompt arm). Output: full prompt."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt variant must be one of {list(PROMPT_VARIANTS)}, got {variant!r}")
    return PROMPT_VARIANTS[variant].format(question=question.strip(),
                                           evidence=evidence_block or NO_EVIDENCE)
