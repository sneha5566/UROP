"""Tests for the S2 prompt arm: fallback prompt variant and cache_tag re-runs."""
import pytest

from src.systems.prompts import TEMPLATE, build_prompt
from tests.test_llm_systems import make_client


def test_strict_is_default_and_unchanged():
    # the main experiment's prompt must stay byte-identical (old cache entries depend on it)
    assert build_prompt("Q?", "E") == TEMPLATE.format(question="Q?", evidence="E")
    assert build_prompt("Q?", "E", "strict") == build_prompt("Q?", "E")


def test_fallback_differs_only_in_evidence_instructions():
    strict, fb = build_prompt("Q?", "[F1] x"), build_prompt("Q?", "[F1] x", "fallback")
    assert fb != strict
    assert "answer from your own knowledge instead" in fb
    assert "use the items that are relevant" in fb
    # everything outside the instructions block is the same
    assert strict.split("Instructions:")[0] == fb.split("Instructions:")[0]
    assert strict.splitlines()[-1] == fb.splitlines()[-1]   # JSON reply line


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        build_prompt("Q?", "", "lenient")


def test_cache_tag_forces_a_new_call_but_keeps_old_entry(tmp_path):
    c, api, _ = make_client(tmp_path)
    c.generate_json("same prompt")
    tagged, api2, _ = make_client(tmp_path, cache_tag="drift-test")
    rec = tagged.generate_json("same prompt")
    assert rec["cached"] is False and len(api2.prompts) == 1   # re-asked
    assert c.generate_json("same prompt")["cached"] is True     # untagged entry still there
    assert tagged.generate_json("same prompt")["cached"] is True
