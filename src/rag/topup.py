"""Per-question PubMed top-up: fetch a few abstracts about THIS question's entities.

The base pool (data/raw/pubmed/) is 1000 broad abstracts per disease, so a
specific question ("Is metformin safe in T2D with CKD?") may find nothing about
metformin. The top-up asks PubMed directly:

    linked entities --build_query--> (metformin) AND (chronic kidney disease)
    + lifestyle terms                AND ("Diabetes Mellitus, Type 2"[MeSH])
    + question's disease             AND <same type filters>
                    --fetch--------> up to 20 abstracts, cached by query
    base index + these abstracts --> normal embedding search (top k)

The extra abstracts are added only to THIS question's search pool, never to the
shared index, so a question's evidence does not depend on which questions ran
before it. The cache (data/cache/pubmed_topup/<hash>.json) makes re-runs
identical and free.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import yaml

from src.kg.loader import _abs, load_config

# Keep letters, digits, spaces and hyphens: PubMed treats ( ) [ ] " , as syntax.
_UNSAFE = re.compile(r"[^A-Za-z0-9\- ]+")


def _clean(term: str) -> str:
    return re.sub(r"\s+", " ", _UNSAFE.sub(" ", term)).strip()


def load_lifestyle_terms(cfg: dict) -> dict[str, list[str]]:
    """Group name -> terms, from config/lifestyle_terms.yaml (needs team review)."""
    path = cfg["pubmed"]["topup"].get("lifestyle_terms_file")
    if not path:
        return {}
    return yaml.safe_load(_abs(path).read_text()).get("groups") or {}


def lifestyle_matches(question: str, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Lifestyle groups whose terms occur in the question (whole words; plural s ok).

    Output: group name -> all of that group's terms (lower-case), e.g.
            "Does reducing salt intake ..." -> {"salt": ["salt", "sodium"]}.
    """
    out = {}
    for name, terms in groups.items():
        if any(re.search(rf"\b{re.escape(t)}s?\b", question, re.IGNORECASE) for t in terms):
            out[name] = [t.lower() for t in terms]
    return out


def build_query(links: list[dict], cfg: dict, question: str = "", disease: str | None = None,
                lifestyle: dict[str, list[str]] | None = None) -> str | None:
    """PubMed query from the entity linker output, or None if nothing specific.

    Input:  links from linking.entity_linker.link (mention, name, disease, ...);
            the question text (for lifestyle terms); the question's disease key
            (e.g. "coronary_artery_disease", from the questions csv);
            lifestyle groups (default: load_lifestyle_terms(cfg)).
    Output: one AND-clause per mention / lifestyle group, then one per disease,
            then the pubmed.filters from config:
            - a mention of one of our diseases -> that disease's MeSH query
              (cleaner than PrimeKG names like "hypertension, essential,
              susceptibility to");
            - any other mention -> (mention OR PrimeKG name), unquoted so that
              PubMed's automatic term mapping can add MeSH synonyms
              (e.g. "aspirin OR Acetylsalicylic acid").
            - a lifestyle term in the question (salt, exercise, ...) ->
              (all terms of its group), merged with a linked mention of the
              same word if there is one;
            - the question's `disease` is ALWAYS added (if the question did
              not name it, e.g. "Should I take aspirin?" in the CAD set), so
              a query never drifts to other diseases.
            None if there is nothing besides diseases: the base pool already
            holds 1000 abstracts for that same disease query.
    """
    pc = cfg["pubmed"]
    groups: dict[str, set[str]] = {}       # mention -> alternative terms
    diseases: list[str] = []
    if disease and disease not in pc["queries"]:
        raise ValueError(f"unknown disease {disease!r}; expected one of {list(pc['queries'])}")
    for m in links:
        if m["disease"]:
            if m["disease"] not in diseases:
                diseases.append(m["disease"])
            continue
        alts = groups.setdefault(m["mention"].lower(), set())
        for t in (m["mention"], m["name"]):
            if _clean(t):
                alts.add(_clean(t).lower())
    if lifestyle is None:
        lifestyle = load_lifestyle_terms(cfg)
    for name, terms in lifestyle_matches(question, lifestyle).items():
        # If the linker also matched this word, merge instead of repeating it.
        same = [m for m in groups if m in terms]
        groups.setdefault(same[0] if same else f"lifestyle:{name}", set()).update(terms)
    if disease and disease not in diseases:
        diseases.append(disease)
    if not groups:
        return None
    clauses = [f"({' OR '.join(sorted(alts))})" for alts in groups.values()]
    clauses += [f"({pc['queries'][d]})" for d in diseases]
    return " AND ".join(clauses) + f" AND {pc['filters']}"


def fetch_topup(query: str, cfg: dict | None = None, fetch=None) -> dict[str, Any]:
    """Abstracts for one top-up query, from cache or PubMed.

    Input:  full PubMed query; `fetch(term, retmax, disease, cfg)` can be
            replaced in tests (default: pubmed_fetch.search_and_fetch).
    Output: dict: query, total_hits, pmids, records (pubmed_fetch format with
            disease="topup"), fetched_on, cached (bool).
    """
    cfg = cfg or load_config()
    tc = cfg["pubmed"]["topup"]
    cache_dir = _abs(tc["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({"query": query, "max": tc["max_results"],
                                     "sort": cfg["pubmed"]["sort"]}).encode()).hexdigest()[:24]
    path = cache_dir / f"{key}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "cached": True}
    if fetch is None:
        from src.rag.pubmed_fetch import search_and_fetch as fetch
    count, pmids, records = fetch(query, tc["max_results"], "topup", cfg)
    rec = {"query": query, "total_hits": count, "pmids": pmids, "records": records,
           "fetched_on": date.today().isoformat()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return {**rec, "cached": False}


def extend_index(index: tuple[np.ndarray, pd.DataFrame], records: list[dict],
                 model, cfg: dict) -> tuple[tuple[np.ndarray, pd.DataFrame], list[str]]:
    """Base index + top-up records not already in it (new copy; base unchanged).

    Output: (extended (vectors, chunks) index, PMIDs that were actually added).
    """
    from src.rag.index import embed, make_chunks

    vecs, chunks = index
    have = set(chunks["pmid"].astype(str))
    new = [r for r in records if str(r["pmid"]) not in have]
    if not new:
        return index, []
    dc = cfg["retrieval"]["docs"]
    extra = make_chunks(new, dc["max_chunk_words"])
    extra_vecs = embed(model, extra["text"].tolist(), dc["embed_batch_size"])
    return ((np.vstack([vecs, extra_vecs]), pd.concat([chunks, extra], ignore_index=True)),
            list(dict.fromkeys(extra["pmid"].astype(str))))
