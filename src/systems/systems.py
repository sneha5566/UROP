"""The four systems compared in the core experiment (CLAUDE.md section 3).

    S1 plain  : question only
    S2 kg     : question + top KG facts           [F1], [F2], ...
    S3 rag    : question + top abstracts          [PMID:xxxx]
    S4 kg_rag : question + KG facts + abstracts   (verification pass added in M7)

All four use the same LLM, the same settings and the same prompt template
(src/systems/prompts.py); the only difference is the evidence block.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from src.kg.loader import load_config
from src.llm.client import LLMClient
from src.systems.fusion import abstract_items, evidence_block, fact_items, split_citations
from src.systems.prompts import ANSWER_SCHEMA, build_prompt

SYSTEM_IDS = ("plain", "kg", "rag", "kg_rag")
USES_KG = {"kg", "kg_rag"}
USES_DOCS = {"rag", "kg_rag"}


class Retriever:
    """Loads the KG, embedding model and abstract index once, on first use,
    and remembers results per question (S2/S3/S4 share the same retrieval, so
    S3 and S4 are guaranteed to see exactly the same abstracts)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._graph = self._model = self._index = None
        self._links: dict[str, list] = {}
        self._facts: dict[tuple, list] = {}
        self._docs: dict[str, list] = {}
        self.topup: dict[str, dict] = {}   # question -> what the PubMed top-up did

    def _setup(self) -> None:
        if self._model is None:
            from src.kg.loader import load_graph
            from src.rag.index import get_model, load_index
            self._graph = load_graph(self.cfg)
            self._model = get_model(self.cfg["retrieval"]["docs"]["embedding_model"])
            self._index = load_index(self.cfg)

    def links(self, question: str) -> list[dict]:
        if question not in self._links:
            from src.linking.entity_linker import link
            self._setup()
            self._links[question] = link(question, self._graph, self.cfg)
        return self._links[question]

    def facts(self, question: str, disease: str | None = None) -> list[dict]:
        """Top KG facts; `disease` (questions-csv key) seeds are always starting nodes."""
        key = (question, disease)
        if key not in self._facts:
            from src.retrieval.graph_retriever import get_subgraph_for_question
            links = self.links(question)   # first: runs _setup, so self._graph is loaded
            self._facts[key] = get_subgraph_for_question(
                question, graph=self._graph, cfg=self.cfg, model=self._model,
                links=links, disease=disease)
        return self._facts[key]

    def abstracts(self, question: str, disease: str | None = None) -> list[dict]:
        """Top abstracts; `disease` (questions-csv key) is always put in the top-up query."""
        if question not in self._docs:
            from src.rag.index import search
            from src.rag.topup import build_query, extend_index, fetch_topup
            self._setup()
            index, info = self._index, {"query": None, "total_hits": 0, "added_pmids": []}
            query = build_query(self.links(question), self.cfg, question, disease) \
                if self.cfg["pubmed"]["topup"]["enabled"] else None
            if query:
                got = fetch_topup(query, self.cfg)
                index, added = extend_index(self._index, got["records"], self._model, self.cfg)
                info = {"query": query, "total_hits": got["total_hits"],
                        "fetched_pmids": got["pmids"], "added_pmids": added,
                        "fetched_on": got["fetched_on"]}
            self.topup[question] = info
            # Ask for a few extra chunks in case two belong to the same paper.
            k = self.cfg["systems"]["abstracts_in_prompt"] * 2
            self._docs[question] = search(question, k=k, cfg=self.cfg,
                                          index=index, model=self._model)
        return self._docs[question]


def build_context(question: str, system: str, cfg: dict,
                  facts_fn: Callable[[str], list[dict]],
                  abstracts_fn: Callable[[str], list[dict]]) -> list[dict[str, Any]]:
    """Evidence items for one system (KG facts first, then abstracts). S1 -> []."""
    if system not in SYSTEM_IDS:
        raise ValueError(f"unknown system {system!r}; expected one of {SYSTEM_IDS}")
    sc = cfg["systems"]
    items: list[dict] = []
    if system in USES_KG:
        items += fact_items(facts_fn(question), sc["kg_facts_in_prompt"])
    if system in USES_DOCS:
        items += abstract_items(abstracts_fn(question), sc["abstracts_in_prompt"],
                                sc["max_abstract_words"])
    return items


def inline_labels(answer: str) -> list[str]:
    """Labels written in the answer text, e.g. "... [F1, PMID:123]" -> ["F1", "PMID:123"]."""
    out: list[str] = []
    for group in re.findall(r"\[([^\[\]]+)\]", answer):
        out += [p.strip() for p in re.split(r"[,;]", group) if p.strip()]
    return out


def run_system(question: str, system: str, llm: LLMClient | None = None,
               cfg: dict | None = None, retriever: Retriever | None = None,
               disease: str | None = None) -> dict[str, Any]:
    """Answer one question with one system.

    Input:  question; system id (plain | kg | rag | kg_rag); optional shared
            LLM client / retriever (reuse them across systems and questions);
            optional disease key (questions csv): its seed nodes are always
            KG starting nodes, and it is always added to the PubMed top-up.
    Output: dict: system, question, answer, cited (labels that were really in
            the evidence), cited_invalid (labels the model made up), context_used
            (the evidence items shown: label, kind, text, source), provider,
            model, timestamp (when the model produced the answer), cached,
            usage (tokens of the original call), elapsed_s (wall time of the
            original call incl. rate-limit waits/retries; cache hits keep it),
            pubmed_topup (S3/S4 only: query, hits, PMIDs added; else None).
    """
    cfg = cfg or load_config()
    llm = llm or LLMClient(cfg)
    retriever = retriever or Retriever(cfg)
    items = build_context(question, system, cfg, lambda q: retriever.facts(q, disease),
                          lambda q: retriever.abstracts(q, disease))
    variant = cfg["systems"].get("prompt_variant", "strict")
    rec = llm.generate_json(build_prompt(question, evidence_block(items), variant), ANSWER_SCHEMA)

    parsed = rec.get("parsed") or {}
    answer = parsed.get("answer") or rec.get("text", "")
    # Count a label as cited if it is in the "cited" list OR written in the text.
    cited, invalid = split_citations(list(parsed.get("cited") or []) + inline_labels(answer),
                                     items)
    return {"system": system, "question": question, "answer": answer,
            "cited": cited, "cited_invalid": invalid, "context_used": items,
            "provider": rec["provider"], "model": rec["model"], "timestamp": rec["timestamp"],
            "cached": rec["cached"], "usage": rec.get("usage"), "elapsed_s": rec.get("elapsed_s"),
            "prompt_variant": variant,
            "pubmed_topup": getattr(retriever, "topup", {}).get(question)
            if system in USES_DOCS else None}


def run_all(question: str, systems: tuple[str, ...] = SYSTEM_IDS, llm: LLMClient | None = None,
            cfg: dict | None = None, retriever: Retriever | None = None,
            disease: str | None = None) -> list[dict]:
    """Run several systems on one question, sharing the LLM client and retrieval."""
    cfg = cfg or load_config()
    llm = llm or LLMClient(cfg)
    retriever = retriever or Retriever(cfg)
    return [run_system(question, s, llm, cfg, retriever, disease) for s in systems]
