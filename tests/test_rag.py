"""Tests for src/rag (no network, no model download).

A tiny fake embedder stands in for bge-small: it maps each text to a vector of
word counts over a fixed vocabulary, so "similar words" = "similar vectors".
Titles and abstracts below are placeholders, not real papers.
"""

import numpy as np
import pytest

from src.rag.index import chunk_text, embed, make_chunks, search
import json

from src.rag import pubmed_fetch
from src.rag.pubmed_fetch import build_term, fetch_disease, parse_article

VOCAB = ["insulin", "glucose", "pressure", "salt", "artery", "stent"]


class FakeModel:
    def encode(self, texts, **kw):
        v = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], float) + 1e-6
        return v / np.linalg.norm(v, axis=1, keepdims=True)


CFG = {"retrieval": {"docs": {"query_instruction": ""}}}

RECORDS = [
    {"pmid": "1", "title": "Insulin paper", "abstract": "insulin glucose glucose.",
     "year": 2020, "journal": "J", "disease": "type_2_diabetes"},
    {"pmid": "2", "title": "Salt paper", "abstract": "salt raises pressure.",
     "year": 2021, "journal": "J", "disease": "hypertension"},
    {"pmid": "3", "title": "Stent paper", "abstract": "artery stent stent.",
     "year": 2022, "journal": "J", "disease": "coronary_artery_disease"},
    # Same paper fetched for a second disease: must become one chunk, 2 diseases.
    {"pmid": "2", "title": "Salt paper", "abstract": "salt raises pressure.",
     "year": 2021, "journal": "J", "disease": "coronary_artery_disease"},
]


@pytest.fixture
def index():
    chunks = make_chunks(RECORDS)
    return embed(FakeModel(), chunks["text"].tolist()), chunks


def test_short_text_is_one_chunk_long_text_is_split():
    assert chunk_text("T", "One. Two.", max_words=350) == ["T One. Two."]
    long_abs = " ".join(f"Sentence number {i} has six words." for i in range(100))
    parts = chunk_text("Title", long_abs, max_words=50)
    assert len(parts) > 1
    assert all(p.startswith("Title ") and len(p.split()) <= 50 for p in parts)
    # No words lost or repeated (apart from the repeated title).
    assert sum(len(p.split()) - 1 for p in parts) == len(long_abs.split())


def test_search_ranks_and_filters_by_disease(index):
    assert len(index[1]) == 3                     # duplicate PMID merged
    top = search("blood pressure and salt", k=2, cfg=CFG, index=index, model=FakeModel())
    assert top[0]["pmid"] == "2" and top[0]["score"] >= top[1]["score"]
    only_cad = search("insulin", k=5, disease="coronary_artery_disease",
                      cfg=CFG, index=index, model=FakeModel())
    assert {r["pmid"] for r in only_cad} == {"2", "3"}
    with pytest.raises(KeyError):
        search("x", disease="asthma", cfg=CFG, index=index, model=FakeModel())


def test_parse_article_keeps_section_labels_and_skips_empty():
    class Labelled(str):
        attributes = {"Label": "METHODS"}

    art = {"MedlineCitation": {"PMID": "42", "Article": {
        "ArticleTitle": "A title",
        "Abstract": {"AbstractText": [Labelled("We did  things.")]},
        "PublicationTypeList": ["Journal Article", "Review"],
        "Journal": {"Title": "J", "JournalIssue": {"PubDate": {"MedlineDate": "2016 Jan-Feb"}}},
    }}}
    rec = parse_article(art, "hypertension")
    assert rec["abstract"] == "METHODS: We did things." and rec["year"] == 2016
    assert rec["pub_types"] == ["Journal Article", "Review"]
    art["MedlineCitation"]["Article"]["Abstract"] = {}
    assert parse_article(art, "hypertension") is None


def test_fetch_skips_only_when_query_unchanged(tmp_path, monkeypatch):
    cfg = {"pubmed": {"raw_dir": str(tmp_path), "queries": {"htn": "X[MeSH]"},
                      "filters": "hasabstract NOT (Letter[pt])", "max_results_per_query": 5}}
    assert build_term("htn", cfg) == "X[MeSH] AND hasabstract NOT (Letter[pt])"
    (tmp_path / "htn.jsonl").write_text("")
    (tmp_path / "htn.meta.json").write_text(json.dumps({"query": build_term("htn", cfg)}))
    assert fetch_disease("htn", cfg) == tmp_path / "htn.jsonl"     # cached, no network

    def no_network(*a, **k):
        raise RuntimeError("would re-fetch")

    monkeypatch.setattr(pubmed_fetch, "search_and_fetch", no_network)
    cfg["pubmed"]["filters"] = "hasabstract"                       # query changed
    with pytest.raises(RuntimeError, match="would re-fetch"):
        fetch_disease("htn", cfg)
