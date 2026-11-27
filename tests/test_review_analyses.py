"""Tests for the small statistics helpers in scripts/review_analyses.py."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "review_analyses", Path(__file__).resolve().parents[1] / "scripts/review_analyses.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)


def test_holm_matches_hand_calculation():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04 -> returned in input order
    assert ra.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_is_monotone_and_capped_at_one():
    # 0.5*2 = 1.0 (cap); the larger raw p can never get a smaller adjusted p
    assert ra.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])
