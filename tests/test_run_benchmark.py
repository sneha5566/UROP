"""Tests for scripts/run_benchmark.py: resume/skip logic and --limit (no network)."""

import importlib.util
import json
from pathlib import Path

import pytest

from src.llm.client import LLMClient
from tests.test_llm_systems import FakeAPI, FakeRetriever, make_cfg

spec = importlib.util.spec_from_file_location(
    "run_benchmark", Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def write_csv(path, n):
    path.write_text("id,disease,type,question,notes\n" +
                    "".join(f"q{i},d,t,question {i}?,n{i}\n" for i in range(n)))


def test_resume_skips_done_answers_and_ignores_broken_last_line(tmp_path):
    cfg = make_cfg(tmp_path)
    write_csv(tmp_path / "q.csv", 3)
    out = tmp_path / "run.jsonl"
    api = FakeAPI()
    llm = LLMClient(cfg, api=api, sleep=lambda s: None)
    qs = rb.read_questions(tmp_path / "q.csv", limit=2)
    s1 = rb.run(qs, out, cfg, llm, FakeRetriever())
    assert s1["answered"] == 8 and len(out.read_text().splitlines()) == 8
    with open(out, "a") as f:
        f.write('{"id": "q2", "syst')                      # killed mid-write
    s2 = rb.run(rb.read_questions(tmp_path / "q.csv"), out, cfg, llm, FakeRetriever())
    assert (s2["skipped"], s2["answered"]) == (8, 4)
    lines = [json.loads(l) for l in out.read_text().splitlines()]     # all valid again
    assert {(l["id"], l["system"]) for l in lines} == {(f"q{i}", s) for i in range(3)
                                                      for s in rb.SYSTEM_IDS}
    assert lines[0]["provider"] == "gemini" and lines[0]["csv_extra"] == {"notes": "n0"}


def test_read_questions_rejects_duplicate_ids(tmp_path):
    (tmp_path / "q.csv").write_text("id,disease,type,question\na,d,t,x?\na,d,t,y?\n")
    with pytest.raises(ValueError):
        rb.read_questions(tmp_path / "q.csv")


def test_budget_check_warns_when_run_will_not_fit(tmp_path):
    cfg = make_cfg(tmp_path, tokens_per_day=1000)
    cfg["paths"] = {"results_dir": str(tmp_path / "results")}
    out = tmp_path / "results" / "run.jsonl"
    out.parent.mkdir()
    out.write_text("".join(json.dumps({"id": f"q{i}", "system": s, "provider": "gemini",
                                       "model": "fake-gemini", "usage": {"total_tokens": 100}}) + "\n"
                           for i in range(2) for s in rb.SYSTEM_IDS))
    llm = LLMClient(cfg, api=FakeAPI(), sleep=lambda s: None)
    todo = [({"id": f"q{i}"}, s) for i in range(2, 4) for s in rb.SYSTEM_IDS]   # 8 x 100
    assert rb.budget_check(todo, out, cfg, llm) == []                          # 800 <= 1000
    todo += [({"id": "q4"}, s) for s in rb.SYSTEM_IDS]                          # 1200 > 1000
    warn = rb.budget_check(todo, out, cfg, llm)
    assert len(warn) == 1 and "1,200" in warn[0]
