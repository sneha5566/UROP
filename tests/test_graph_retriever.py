"""Tests for src/retrieval/graph_retriever.py with a tiny graph and a fake
embedding model (no PrimeKG or model download needed).

Node names are placeholders for testing ranking logic only; they are not
medical facts.
"""

import hashlib

import networkx as nx
import numpy as np
import pytest
import yaml

from src.retrieval.graph_retriever import get_subgraph_for_question, hinted_relations


class FakeModel:
    """Bag-of-words vectors: texts sharing words get higher cosine similarity."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def graph():
    g = nx.MultiGraph()
    for i, (name, typ) in {0: ("target illness", "disease"), 1: ("Drugamine", "drug"),
                           2: ("Badrug", "drug"), 3: ("kidney trouble", "disease"),
                           4: ("GENEX", "gene/protein"), 5: ("far node", "disease")}.items():
        g.add_node(i, name=name, type=typ, source="TEST")
    for u, v, rel, disp in [(0, 1, "indication", "indication"),
                            (0, 2, "contraindication", "contraindication"),
                            (0, 4, "disease_protein", "associated with"),
                            (1, 3, "contraindication", "contraindication"),
                            (3, 5, "disease_disease", "parent-child")]:   # 3 hops from 0
        g.add_edge(u, v, key=(rel, disp), relation=rel, display_relation=disp)
    return g


@pytest.fixture
def cfg(tmp_path):
    seeds = tmp_path / "seeds.yaml"
    seeds.write_text(yaml.safe_dump({"target_illness": {"main": 0, "grouped": []}}))
    abbrev = tmp_path / "abbrev.yaml"
    abbrev.write_text(yaml.safe_dump({"diseases": {}, "terms": {}, "ignore": []}))
    return {
        "kg": {"seed_nodes_file": str(seeds), "relation_priority": ["indication"]},
        "linking": {"abbreviations_file": str(abbrev),
                    "node_types": ["disease", "drug", "gene/protein"],
                    "max_ngram": 6, "min_chars": 3,
                    "fuzzy_threshold": 90, "fuzzy_min_chars": 6},
        "retrieval": {"docs": {"embedding_model": "fake", "query_instruction": "",
                               "embed_batch_size": 8},
                      "graph": {"top_n_facts": 50, "hops": 2,
                                "fact_embedding_cache": str(tmp_path / "cache"),
                                "relation_boost": 0.5,
                                "question_type_hints": [
                                    {"keywords": ["gene"], "relations": ["disease_protein"]},
                                    {"keywords": ["side effect"], "relations": ["drug_effect"]}]}},
    }


def test_linked_facts_first_then_similarity(graph, cfg):
    model = FakeModel()
    q = "Is Drugamine safe with kidney trouble in target illness?"
    facts = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=model)
    # Touches both linked entities (Drugamine, kidney trouble) -> first.
    assert facts[0]["sentence"] == "Drugamine -- contraindication --> kidney trouble"
    assert facts[1]["sentence"] == "target illness -- indication --> Drugamine"
    assert [f["linked"] for f in facts] == [True, True, False, False]
    assert "far node" not in " ".join(f["sentence"] for f in facts)   # beyond 2 hops
    others = facts[2:]
    assert others[0]["score"] >= others[1]["score"]
    assert len(get_subgraph_for_question(q, max_facts=1, graph=graph, cfg=cfg,
                                         model=model)) == 1


def test_fact_embeddings_are_cached(graph, cfg):
    model = FakeModel()
    q = "Which genes matter in target illness?"
    first = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=model)
    calls = model.calls                       # question + facts
    second = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=model)
    assert model.calls == calls + 1           # only the question is embedded again
    assert [f["sentence"] for f in first] == [f["sentence"] for f in second]


def test_nothing_linked_returns_empty(graph, cfg):
    assert get_subgraph_for_question("What is the weather?", graph=graph, cfg=cfg,
                                     model=FakeModel()) == []


def test_question_disease_seeds_used_even_when_nothing_linked(graph, cfg):
    q = "What is the weather?"
    facts = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=FakeModel(),
                                      disease="target_illness")
    assert facts and not any(f["linked"] for f in facts)
    assert {f["subject_id"] for f in facts} | {f["object_id"] for f in facts} >= {0}


def test_question_disease_keeps_linked_entity_as_boost_not_seed(graph, cfg):
    # Only "kidney trouble" is linked. Without a disease it is the start node;
    # with the disease, the start is the disease seeds and kidney facts go first.
    q = "Is it bad for kidney trouble?"
    facts = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=FakeModel(),
                                      disease="target_illness")
    assert facts[0]["sentence"] == "Drugamine -- contraindication --> kidney trouble"
    assert facts[0]["linked"] and not any(f["linked"] for f in facts[1:])
    assert "far node" not in " ".join(f["sentence"] for f in facts)   # 3 hops from seed


def test_hinted_relations_match_whole_words(cfg):
    assert hinted_relations("Which GENES are involved?", cfg) == {"disease_protein"}
    assert hinted_relations("Any side effects?", cfg) == {"drug_effect"}
    assert hinted_relations("In general, what helps?", cfg) == set()   # not "gene"


def test_relation_hint_boosts_matching_facts(graph, cfg):
    q = "Which genes matter in target illness?"
    facts = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=FakeModel())
    assert facts[0]["relation_type"] == "disease_protein"
    cfg["retrieval"]["graph"]["relation_boost"] = 0.0
    plain = get_subgraph_for_question(q, graph=graph, cfg=cfg, model=FakeModel())
    gene = next(f for f in plain if f["relation_type"] == "disease_protein")
    assert facts[0]["score"] == pytest.approx(gene["score"] + 0.5)


def test_all_neighbourhood_facts_are_ranked(graph, cfg):
    # No candidate cap: every fact within 2 hops comes back if max_facts allows.
    facts = get_subgraph_for_question("Is Drugamine used in target illness?", graph=graph,
                                      cfg=cfg, model=FakeModel())
    assert len(facts) == 4
