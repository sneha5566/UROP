"""Tests for src/rag/topup.py (no network: PubMed fetch and embedding are faked).
Entity names and PMIDs below are placeholders, not real records."""

import numpy as np
import pandas as pd

import pytest

from src.rag.topup import build_query, extend_index, fetch_topup, lifestyle_matches

CFG = {"pubmed": {"queries": {"type_2_diabetes": '"Diabetes Mellitus, Type 2"[MeSH]',
                              "hypertension": '"Hypertension"[MeSH]'},
                  "filters": "hasabstract", "sort": "relevance",
                  "topup": {"enabled": True, "max_results": 2, "cache_dir": None}},
       "retrieval": {"docs": {"max_chunk_words": 350, "embed_batch_size": 8}}}


def link(mention, name, disease=None):
    return {"mention": mention, "name": name, "disease": disease}


def test_build_query_groups_mentions_and_uses_mesh_for_diseases():
    links = [link("metformin", "Metformin"), link("T2D", "type 2 diabetes mellitus", "type_2_diabetes"),
             link("T2D", "diabetes mellitus, noninsulin-dependent", "type_2_diabetes"),
             link("CKD", "chronic kidney disease"), link("CKD", "Chronic kidney disease")]
    assert build_query(links, CFG) == ('(metformin) AND (chronic kidney disease OR ckd) AND '
                                       '("Diabetes Mellitus, Type 2"[MeSH]) AND hasabstract')


def test_build_query_none_when_only_diseases_or_nothing():
    assert build_query([link("T2D", "x", "type_2_diabetes")], CFG) is None
    assert build_query([], CFG) is None


LIFESTYLE = {"salt": ["salt", "sodium"], "physical_activity": ["exercise", "physical activity"]}


def test_question_disease_is_always_added():
    q = build_query([link("aspirin", "Acetylsalicylic acid")], CFG, "Should I take aspirin?",
                    disease="hypertension", lifestyle={})
    assert q == '(acetylsalicylic acid OR aspirin) AND ("Hypertension"[MeSH]) AND hasabstract'
    # already linked -> not repeated
    links = [link("metformin", "Metformin"), link("T2D", "x", "type_2_diabetes")]
    assert build_query(links, CFG, disease="type_2_diabetes", lifestyle={}).count("MeSH") == 1
    with pytest.raises(ValueError):
        build_query(links, CFG, disease="asthma", lifestyle={})


def test_lifestyle_terms_add_clause_even_with_only_a_disease_linked():
    q = build_query([link("hypertension", "x", "hypertension")], CFG,
                    "Does reducing salt intake lower BP in hypertension?", lifestyle=LIFESTYLE)
    assert q == '(salt OR sodium) AND ("Hypertension"[MeSH]) AND hasabstract'


def test_lifestyle_matching_whole_words_plural_and_merge_with_linked_mention():
    assert lifestyle_matches("Do exercises help?", LIFESTYLE) == {
        "physical_activity": ["exercise", "physical activity"]}
    assert lifestyle_matches("Is basalt relevant?", LIFESTYLE) == {}      # no substring match
    q = build_query([link("exercise", "Exercise intolerance")], CFG, "Does exercise help?",
                    lifestyle=LIFESTYLE)
    assert q == '(exercise OR exercise intolerance OR physical activity) AND hasabstract'


def test_fetch_topup_is_cached_by_query(tmp_path):
    cfg = {**CFG, "pubmed": {**CFG["pubmed"], "topup": {**CFG["pubmed"]["topup"],
                                                         "cache_dir": str(tmp_path)}}}
    calls = []

    def fake_fetch(term, retmax, disease, cfg):
        calls.append(term)
        return 5, ["1", "2"], [{"pmid": "1", "title": "t", "abstract": "a", "disease": disease}]

    first = fetch_topup("q1", cfg, fetch=fake_fetch)
    second = fetch_topup("q1", cfg, fetch=fake_fetch)
    assert calls == ["q1"] and (first["cached"], second["cached"]) == (False, True)
    assert second["pmids"] == ["1", "2"] and second["total_hits"] == 5


class FakeModel:
    def encode(self, texts, **kw):
        return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)


def test_extend_index_adds_only_new_pmids_and_leaves_base_alone():
    base_chunks = pd.DataFrame([{"chunk_id": "1_0", "pmid": "1", "part": 0, "title": "t",
                                 "text": "t a", "year": 2020, "journal": "j", "diseases": ["x"]}])
    base = (np.zeros((1, 2), dtype=np.float32), base_chunks)
    recs = [{"pmid": "1", "title": "t", "abstract": "a", "disease": "topup"},
            {"pmid": "9", "title": "new", "abstract": "b", "disease": "topup"}]
    (vecs, chunks), added = extend_index(base, recs, FakeModel(), CFG)
    assert added == ["9"] and len(chunks) == 2 and vecs.shape == (2, 2)
    assert len(base[1]) == 1                    # base index not modified
    assert extend_index(base, recs[:1], FakeModel(), CFG) == (base, [])
