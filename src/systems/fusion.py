"""Turn KG facts and abstracts into one numbered, citable evidence block.

    facts     -> [F1] Metformin -- contraindication --> chronic kidney disease
    abstracts -> [PMID:12345678] <title + abstract text>

Each item also comes back as a dict (label, kind, text, source) so the answer's
citations can be checked against what the model was actually shown.
"""

from __future__ import annotations

import re
from typing import Any


def fact_items(facts: list[dict], n: int) -> list[dict[str, Any]]:
    """Top n KG facts -> evidence items labelled F1..Fn (in ranking order)."""
    return [{"label": f"F{i}", "kind": "kg_fact", "text": f["sentence"],
             "source": {"subject_id": f.get("subject_id"), "object_id": f.get("object_id"),
                        "relation_type": f.get("relation_type"), "score": f.get("score")}}
            for i, f in enumerate(facts[:n], start=1)]


def abstract_items(hits: list[dict], n: int, max_words: int) -> list[dict[str, Any]]:
    """Top n abstracts (one per PMID) -> items labelled PMID:<pmid>.

    Chunks of the same paper are merged into one item, because the label has to
    be unique. Text longer than max_words is cut and marked with "...".
    """
    items: list[dict] = []
    seen: dict[str, dict] = {}
    for h in hits:
        pmid = str(h["pmid"])
        if pmid in seen:
            seen[pmid]["text"] += " " + h["abstract"]
            continue
        if len(items) == n:
            continue
        item = {"label": f"PMID:{pmid}", "kind": "abstract", "text": h["abstract"],
                "source": {"pmid": pmid, "year": h.get("year"), "journal": h.get("journal"),
                           "score": h.get("score")}}
        seen[pmid] = item
        items.append(item)
    for it in items:
        words = it["text"].split()
        if len(words) > max_words:
            it["text"] = " ".join(words[:max_words]) + " ..."
    return items


def evidence_block(items: list[dict]) -> str:
    """Items -> text, one per line: "[label] text". Empty list -> ""."""
    return "\n".join(f"[{it['label']}] {' '.join(it['text'].split())}" for it in items)


def split_citations(cited: list[str], items: list[dict]) -> tuple[list[str], list[str]]:
    """Normalise the model's citation labels and split into (valid, invalid).

    Accepts "F2", "[F2]", "PMID: 123", "pmid:123". Valid = label exists in
    `items`; invalid = the model cited something it was not shown. Order kept,
    duplicates removed.
    """
    known = {it["label"] for it in items}
    valid, invalid = [], []
    for raw in cited:
        lab = re.sub(r"\s+", "", str(raw).strip().strip("[]"))
        lab = re.sub(r"^pmid:", "PMID:", lab, flags=re.I)
        lab = re.sub(r"^f(\d+)$", r"F\1", lab)
        target = valid if lab in known else invalid
        if lab and lab not in target:
            target.append(lab)
    return valid, invalid
