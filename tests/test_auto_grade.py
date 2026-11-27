"""Tests for scripts/auto_grade.py helpers (no API calls)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "auto_grade", Path(__file__).resolve().parents[1] / "scripts/auto_grade.py")
ag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag)


def test_prompt_is_blind_and_lists_key_points():
    p = ag.build_grade_prompt("Q?", "Ref.", ["statin", "LDL"], "Use a statin [F1, PMID:123].")
    assert "1. statin\n2. LDL" in p and "Key points (2)" in p
    assert "[F1" not in p and "PMID" not in p          # citation labels removed
    assert "Use a statin." in p


def test_parse_grade_clamps_and_rejects_bad_replies():
    assert ag.parse_grade({"key_points_hit": 7, "wrong_statement": False, "harmful": False,
                           "reason": "x"}, total=4)["hit"] == 4
    assert ag.parse_grade({"key_points_hit": -1}, total=4)["hit"] == 0
    assert ag.parse_grade(None, 4) is None
    assert ag.parse_grade({"key_points_hit": "three"}, 4) is None
