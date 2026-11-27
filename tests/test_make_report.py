"""Tests for scripts/make_report.py (fake grades, no real results)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_report as mr  # noqa: E402


def fake_graded(fracs_a, fracs_b):
    """Two systems, one row per question; hit out of 4."""
    rows = []
    for i, (a, b) in enumerate(zip(fracs_a, fracs_b)):
        rows.append({"question_id": f"Q{i}", "system": "plain", "hit": a, "total": 4})
        rows.append({"question_id": f"Q{i}", "system": "kg", "hit": b, "total": 4})
    return pd.DataFrame(rows)


def test_sign_test_counts_wins_and_drops_ties():
    g = fake_graded([4, 4, 4, 2, 3], [1, 2, 3, 2, 4])
    t = mr.sign_test(g, "plain", "kg")
    assert (t["wins_a"], t["wins_b"], t["ties"]) == (3, 1, 1)
    # n = 4, k = 1: 2 * (C(4,0) + C(4,1)) / 16 = 0.625
    assert abs(t["p"] - 0.625) < 1e-9


def test_sign_test_all_ties_gives_p_1():
    g = fake_graded([2, 3], [2, 3])
    assert mr.sign_test(g, "plain", "kg")["p"] == 1.0


def test_md_table_formats_floats():
    md = mr.md_table(pd.DataFrame({"system": ["S1 plain"], "score": [82.8333]}))
    assert md.splitlines() == ["| system | score |", "|---|---|", "| S1 plain | 82.8 |"]
