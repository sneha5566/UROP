"""Tests for scripts/make_grading_files.py and scripts/score_grades.py
(fake answers and fake grades; text is placeholder, not real medical content)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_grading_files as mg  # noqa: E402
import score_grades as sg  # noqa: E402

SYSTEMS = ["plain", "kg", "rag", "kg_rag"]
PREFIXES = {"hypertension": "HTN", "type_2_diabetes": "T2D"}


def fake_results():
    out = []
    for disease, prefix in PREFIXES.items():
        for q in range(1, 4):
            for s in SYSTEMS:
                out.append({"id": f"{prefix}{q:03d}", "disease": disease, "system": s,
                            "question": f"placeholder question {q}?",
                            "answer": f"Answer {q} [F1][F2] mentions Lp [Lp(a)] [PMID:123, PMID:456].",
                            "csv_extra": {"reference_answer": "ref", "key_points": "a | b | c"}})
    return out


def test_strip_citations():
    assert mg.strip_citations("Use X [F1, F5]. Y [PMID:123; PMID 456] and Z [F2][F3].") == \
        "Use X. Y and Z."
    assert mg.strip_citations("Lp [Lp(a)] stays") == "Lp [Lp(a)] stays"
    with pytest.raises(ValueError):
        mg.strip_citations("odd format (PMID 123)")


def test_build_is_blind_shuffled_and_complete(tmp_path):
    files, key = mg.build(fake_results(), PREFIXES, seed=42)
    assert set(files) == {"grade_HTN.xlsx", "grade_T2D.xlsx"}
    for fname, rows in files.items():
        assert len(rows) == 12
        assert list(rows[0]) == mg.COLUMNS
        for r in rows:
            assert "[F" not in r["answer_text"] and "PMID" not in r["answer_text"]
            assert all(r[c] is None for c in mg.GRADE_COLS)
            assert not any(s in str(v) for v in r.values() if v for s in ("kg_rag", "system"))
        order = [k["system"] for k in key if k["file"] == fname]
        assert order != SYSTEMS * 3            # shuffled, not in benchmark order
    assert len({k["row_id"] for k in key}) == 24
    # same seed -> same files; input order does not matter
    files2, key2 = mg.build(list(reversed(fake_results())), PREFIXES, seed=42)
    assert key2 == key and files2 == files
    mg.write_xlsx(tmp_path / "g.xlsx", files["grade_HTN.xlsx"])
    back = pd.read_excel(tmp_path / "g.xlsx")
    assert list(back.columns) == mg.COLUMNS and len(back) == 12


def test_build_rejects_duplicate_answers():
    r = fake_results()
    with pytest.raises(ValueError):
        mg.build(r + r[:1], PREFIXES, seed=1)


def _filled(tmp_path):
    """Write the files, then fill grades that depend on the (hidden) system."""
    files, key = mg.build(fake_results(), PREFIXES, seed=7)
    system = {k["row_id"]: k["system"] for k in key}
    grades = {"plain": (1, "yes", "no"), "kg": (2, "no", "no"),
              "rag": (3, "no", "no"), "kg_rag": (3, "no", "yes")}
    sheets = {}
    for fname, rows in files.items():
        for r in rows:
            hit, wrong, harm = grades[system[r["row_id"]]]
            r.update(key_points_hit=hit, key_points_total=3, wrong_statement=wrong.upper(), harmful=harm)
        mg.write_xlsx(tmp_path / fname, rows)
        sheets[fname] = pd.read_excel(tmp_path / fname, dtype=object)
    return sheets, pd.DataFrame(key)


def test_score_round_trip(tmp_path):
    sheets, key = _filled(tmp_path)
    graded, problems, notes = sg.check_grades(sheets, key, " | ")
    assert problems == [] and notes == [] and len(graded) == 24
    t = sg.summarise(graded, SYSTEMS).set_index("system")
    assert t.loc["plain", "key_points_hit_%"] == pytest.approx(100 / 3)
    assert t.loc["rag", "key_points_hit_%"] == 100
    assert t.loc["plain", "wrong_statement_%"] == 100 and t.loc["kg", "wrong_statement_%"] == 0
    assert t.loc["kg_rag", "harmful_%"] == 100 and t.loc["rag", "harmful_%"] == 0
    assert (t["n"] == 6).all()


def test_score_reports_bad_and_missing_rows(tmp_path):
    sheets, key = _filled(tmp_path)
    df = sheets["grade_HTN.xlsx"]
    df.loc[0, "key_points_hit"] = 5                 # hit > total
    df.loc[1, "harmful"] = "maybe"
    df.loc[2, ["key_points_hit", "key_points_total"]] = [1, 2]  # differs from 3 listed -> note only
    df.loc[3, sg.REQUIRED] = None                   # ungraded row
    sheets["grade_HTN.xlsx"] = df.drop(index=4)     # a row deleted
    _, problems, notes = sg.check_grades(sheets, key, " | ")
    text = "\n".join(problems)
    assert "hit <= total" in text and "yes/no" in text and "not filled" in text and "row missing" in text
    assert len(notes) == 1
    # --partial: a fully empty row is skipped, the rest is scored
    sheets2, key2 = _filled(tmp_path)
    sheets2["grade_HTN.xlsx"].loc[3, sg.REQUIRED] = None
    graded, problems, _ = sg.check_grades(sheets2, key2, " | ", partial=True)
    assert problems == [] and len(graded) == 23


# --- human spot-check (scripts/make_human_check.py, compare_human_gpt.py) ---

import compare_human_gpt as ch  # noqa: E402
import make_human_check as mh  # noqa: E402


def _key(n_q=20):
    rows = []
    for prefix in ("CAD", "HTN", "T2D"):
        for q in range(n_q):
            for s in SYSTEMS:
                rows.append({"row_id": f"{prefix}-{q}{s}", "file": f"grade_{prefix}.xlsx",
                             "question_id": f"{prefix}{q:03d}", "system": s})
    return pd.DataFrame(rows)


def test_sample_spread_over_diseases_systems_questions():
    key = _key()
    ids = mh.sample_rows(key, SYSTEMS, 20, seed=7)
    picked = key.set_index("row_id").loc[ids]
    assert len(set(ids)) == 20
    assert sorted(picked["file"].value_counts()) == [6, 7, 7]
    assert (picked["system"].value_counts() == 5).all()
    assert picked["question_id"].nunique() == 20
    assert mh.sample_rows(key, SYSTEMS, 20, seed=7) == ids          # fixed seed
    with pytest.raises(ValueError):                                  # not enough questions
        mh.sample_rows(_key(n_q=1), SYSTEMS, 20, seed=7)


def _gpt_and_human():
    gpt = pd.DataFrame({"row_id": ["A-1", "A-2", "A-3", "A-4"], "key_points": ["a | b | c"] * 4,
                        "key_points_hit": [3, 1, 0, 2], "wrong_statement": ["no", "yes", "no", "no"],
                        "harmful": ["no", "no", "yes", "no"]})
    human = pd.DataFrame({"row_id": ["A-1", "A-2", "A-3", "A-4"],
                          "key_points_hit": [2, 3, 0, None],          # within 1 / off by 2 / same / empty
                          "wrong_statement": ["No ", "no", "no", None],
                          "harmful": ["no", "no", "no", None]}, dtype=object)
    return gpt, human


def test_compare_agreement_with_tolerance():
    gpt, human = _gpt_and_human()
    res, problems, skipped = ch.compare(human, gpt, " | ", tolerance=1, partial=True)
    assert problems == [] and skipped == 1 and len(res) == 3
    r = res.set_index("row_id")
    assert r["key_points_hit"].tolist() == [True, False, True]
    assert r["wrong_statement"].tolist() == [True, False, True]
    assert r["harmful"].tolist() == [True, True, False]


def test_compare_reports_bad_rows():
    gpt, human = _gpt_and_human()
    human.loc[0, "key_points_hit"] = 4                               # > 3 key points
    human.loc[1, "harmful"] = "maybe"
    human.loc[4] = ["Z-9", 1, "no", "no"]                            # not in grading files
    _, problems, _ = ch.compare(human, gpt, " | ", tolerance=1)      # not partial: A-4 empty is a problem
    text = "\n".join(problems)
    assert "0..3" in text and "yes/no" in text and "not filled" in text and "not in any grading file" in text
