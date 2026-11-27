"""Tests for the rule tags in scripts/failure_taxonomy.py (no KG, no API)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "failure_taxonomy", Path(__file__).resolve().parents[1] / "scripts/failure_taxonomy.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


def fact(label, s, o, rel):
    return {"label": label, "kind": "kg_fact", "text": "", "source": {"subject_id": s, "object_id": o,
                                                                      "relation_type": rel}}


def abstract(label, year):
    return {"label": label, "kind": "abstract", "text": "", "source": {"pmid": label[5:], "year": str(year)}}


def test_kg_answer_with_unrelated_facts_that_abstains():
    row = {"system": "kg", "answer": "Not enough evidence to answer.", "cited": [], "wrong": False,
           "context_used": [fact("F1", 1, 2, "disease_protein")]}
    assert ft.tag_answer(row, linked_other={99}, src_year=2025) == ["abstention", "kg_gap"]


def test_wrong_s4_answer_citing_flat_fact_and_old_abstract():
    row = {"system": "kg_rag", "answer": "Avoid drug X.", "cited": ["F1", "PMID:1"], "wrong": True,
           "context_used": [fact("F1", 99, 2, "contraindication"), abstract("PMID:1", 2016)]}
    # the fact touches linked entity 99, so this is not a KG gap
    assert ft.tag_answer(row, linked_other={99}, src_year=2025) == ["flat_fact", "outdated_abstract"]


def test_plain_failure_gets_no_rule():
    row = {"system": "plain", "answer": "Some answer.", "cited": [], "wrong": True, "context_used": []}
    assert ft.tag_answer(row, linked_other=set(), src_year=2025) == ["no_rule"]
