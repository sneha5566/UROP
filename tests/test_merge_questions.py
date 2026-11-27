"""Tests for scripts/merge_questions.py (tiny fake drafts; text is placeholder,
not real medical content)."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import merge_questions as mq  # noqa: E402

COLS = ["id", "disease", "type", "question", "reference_answer", "key_points", "source"]
QC = {"columns": COLS, "types": ["treatment", "multi_hop"],
      "disease_names": {"Hypertension": "hypertension", "Type 2 Diabetes Mellitus": "type_2_diabetes"},
      "id_prefixes": {"type_2_diabetes": "T2D", "hypertension": "HTN"},
      "key_points_sep": " | ", "key_points_min": 2, "key_points_max": 4,
      "near_duplicate_ratio": 85}


def row(rid, q, disease="Hypertension", typ="treatment", kp="a | b"):
    return [rid, disease, typ, q, "ref answer", kp, "src"]


def write(path, rows, blank_first=True):
    with open(path, "w", newline="") as f:
        if blank_first:
            f.write("\n")
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(COLS)
        w.writerows(rows)
    return path


def test_clean_drafts_merge_and_map_disease(tmp_path):
    a = write(tmp_path / "a.csv", [row("HTN001", "Which drug lowers pressure quickly?"),
                                   row("HTN-02", "Is placebo item two about genes?", typ="multi_hop")])
    b = write(tmp_path / "b.csv", [row("T2D001", "What does placebo item three ask?",
                                       disease="Type 2 Diabetes Mellitus")])
    rows, problems, notes, _ = mq.check_and_merge([a, b], QC)
    assert problems == []
    assert [r["disease"] for r in rows] == ["hypertension", "hypertension", "type_2_diabetes"]
    assert len(notes) == 2                     # blank first line reported, not a problem
    table = mq.summary_table(rows, ["type_2_diabetes", "hypertension"], QC["types"])
    assert table.splitlines()[-1].split()[-1] == "3"


def test_every_problem_reported_with_file_and_line(tmp_path):
    a = write(tmp_path / "a.csv", [
        row("HTN001", "Which drug lowers pressure quickly?"),
        row("HTN001", "Totally different placebo question here?"),          # duplicate id
        row("HTN003", "Another placebo question number three?", typ="cure"),  # bad type
        row("HTN004", "Fourth placebo question about kp?", kp="only one"),    # 1 key point
        row("HTN005", "", ),                                                   # empty question
        row("CAD006", "Wrong prefix placebo question?"),                       # prefix mismatch
        row("HTN007", "Placebo seven?", disease="Asthma"),                     # unknown disease
        row("HTN008", "Which drug lowers  pressure quickly??"),                # near-duplicate
        ["HTN009", "Hypertension", "treatment"],                               # 3 values
    ], blank_first=False)
    _, problems, _, _ = mq.check_and_merge([a], QC)
    msgs = {(line, m.split()[0]) for _, line, m in problems}
    assert (3, "duplicate") in msgs and (4, "type") in msgs and (5, "key_points") in msgs
    assert (6, "column") in msgs and (7, "id") in msgs and (8, "unknown") in msgs
    assert (10, "3") in msgs
    assert any("near-duplicate of HTN008" in m for _, _, m in problems)
    assert any("mixed disease names" in m for _, _, m in problems)
    assert all(f == "a.csv" for f, _, _ in problems)


def test_wrong_header_is_a_problem(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("id,disease,question\nHTN001,Hypertension,q\n")
    rows, problems, _, _ = mq.check_and_merge([p], QC)
    assert rows == [] and "header" in problems[0][2]
