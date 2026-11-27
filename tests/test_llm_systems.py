"""Tests for src/llm/client.py and src/systems (no network, no real waiting).

A FakeAPI stands in for Gemini and a fake clock/sleep stands in for time, so
rate-limit and retry waits are recorded instead of slept. Facts and abstracts
below are placeholders, not real medical claims or real PMIDs.
"""

import json

import pytest

from src.llm.client import (APIError, DailyLimitReached, LLMClient, cache_key,
                            retry_after_seconds)
from src.systems.fusion import abstract_items, evidence_block, fact_items, split_citations
from src.systems.prompts import build_prompt
from src.systems.systems import SYSTEM_IDS, build_context, inline_labels, run_all, run_system


class Err429(Exception):
    code = 429


class FakeAPI:
    """Returns a fixed JSON answer; can be told to fail with 429 first."""

    def __init__(self, reply=None, fail_first=0):
        self.reply = reply or {"answer": "Placeholder answer [F1].", "cited": ["F1"]}
        self.fail_first = fail_first
        self.prompts = []

    def __call__(self, model, prompt, params, schema):
        self.prompts.append(prompt)
        if self.fail_first:
            self.fail_first -= 1
            raise Err429("rate limited")
        return json.dumps(self.reply), {"model_version": model, "usage": {}}


class FakeTime:
    def __init__(self):
        self.now = 1_760_000_000.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def make_cfg(tmp_path, provider="gemini", **llm):
    """Shared llm settings + one block per provider; **llm overrides the chosen block."""
    common = {"temperature": 0, "requests_per_minute": 5, "requests_per_day": 200,
              "api_key_env": "UNUSED"}
    blocks = {"gemini": {"model": "fake-gemini", "thinking_level": "LOW", **common},
              "groq": {"model": "fake-groq", "reasoning_effort": "low", **common}}
    blocks[provider].update(llm)
    return {
        "llm": {"provider": provider, "max_output_tokens": 100, "seed": 1,
                "cache_dir": str(tmp_path / "llm"), "max_retries": 5,
                "retry_initial_wait_s": 15, "retry_status_codes": [429, 503], **blocks},
        "systems": {"kg_facts_in_prompt": 2, "abstracts_in_prompt": 2, "max_abstract_words": 5},
    }


def make_client(tmp_path, api=None, **llm):
    t = FakeTime()
    api = api or FakeAPI()
    return LLMClient(make_cfg(tmp_path, **llm), api=api, sleep=t.sleep, clock=t.clock), api, t


# ---------------- client ----------------

def test_cache_hit_makes_no_second_call(tmp_path):
    c, api, _ = make_client(tmp_path)
    first = c.generate_json("same prompt")
    second = c.generate_json("same prompt")
    assert len(api.prompts) == 1
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["parsed"] == first["parsed"]
    assert c.calls_today() == 1


def test_cache_key_depends_on_model_prompt_and_params():
    base = cache_key("gemini", "m", "p", {"temperature": 0})
    assert base == cache_key("gemini", "m", "p", {"temperature": 0})
    assert len({base, cache_key("gemini", "m2", "p", {"temperature": 0}),
                cache_key("gemini", "m", "p2", {"temperature": 0}),
                cache_key("gemini", "m", "p", {"temperature": 1}),
                cache_key("groq", "m", "p", {"temperature": 0})}) == 5


def test_provider_setting_picks_model_and_is_recorded(tmp_path):
    g, _, _ = make_client(tmp_path, provider="gemini")
    q, _, _ = make_client(tmp_path, provider="groq")
    rg, rq = g.generate_json("same prompt"), q.generate_json("same prompt")
    assert (rg["provider"], rg["model"]) == ("gemini", "fake-gemini")
    assert (rq["provider"], rq["model"]) == ("groq", "fake-groq")
    assert rq["cached"] is False                 # separate cache entry per provider
    assert "reasoning_effort" in q.params and "thinking_level" not in q.params
    # separate daily counters
    assert g.usage_file.name == "usage_gemini.json" and q.calls_today() == 1


class ErrDaily(Exception):
    code = 429

    def __str__(self):
        return "429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"


def test_daily_quota_429_is_not_retried_and_blocks_later_calls(tmp_path):
    def api(*a):
        raise ErrDaily()
    c, _, t = make_client(tmp_path, api=api, requests_per_day=20)
    with pytest.raises(DailyLimitReached):
        c.generate_json("p")
    # The counter keeps the REAL number of requests (1), not the daily limit.
    assert t.slept == [] and c.calls_today() == 1 and c.requests_made == 1
    with pytest.raises(DailyLimitReached):          # no request even attempted
        c.generate_json("other prompt")
    assert c.requests_made == 1


class ErrGroqTPD(Exception):
    code = 429
    retry_after = None

    def __str__(self):
        return ("HTTP 429: Rate limit reached ... on tokens per day (TPD): Limit 200000, "
                "Used 199500, Requested 900. Please try again in 1h2m3.5s.")


def test_retry_after_seconds_parsing():
    assert retry_after_seconds(ErrGroqTPD()) == 3600 + 120 + 3.5
    assert retry_after_seconds(Exception("Please try again in 450ms")) == pytest.approx(0.45)
    assert retry_after_seconds(Exception("'retryDelay': '41s'")) == 41
    assert retry_after_seconds(APIError(429, "x", retry_after=7)) == 7
    assert retry_after_seconds(Exception("no time here")) is None


def test_daily_block_clears_at_providers_reset_time_not_calendar_date(tmp_path):
    api = FakeAPI()
    calls = {"n": 0}

    def quota_once(*a):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ErrGroqTPD()
        return api(*a)
    c, _, t = make_client(tmp_path, api=quota_once)
    with pytest.raises(DailyLimitReached):
        c.generate_json("p")
    assert c.blocked_until() == pytest.approx(t.now + 3723.5)
    t.now += 3600                                   # still before Groq's reset
    with pytest.raises(DailyLimitReached, match="no calls until"):
        c.generate_json("p")
    t.now += 200                                    # past it: calls allowed again
    assert c.blocked_until() is None and not c.generate_json("p")["cached"]
    assert c.calls_today() == 2                     # refused + successful request


def test_daily_block_without_reset_time_lasts_until_midnight(tmp_path):
    def api(*a):
        raise ErrDaily()
    c, _, t = make_client(tmp_path, api=api)
    with pytest.raises(DailyLimitReached):
        c.generate_json("p")
    from datetime import date, datetime
    assert date.fromtimestamp(c.blocked_until()) > date.fromtimestamp(t.now)
    assert datetime.fromtimestamp(c.blocked_until()).hour == 0


def test_tokens_last_24h_uses_real_counts_and_forgets_old(tmp_path):
    class TokAPI(FakeAPI):
        def __call__(self, *a):
            text, info = super().__call__(*a)
            return text, {**info, "usage": {"total_tokens": 100}}
    c, _, t = make_client(tmp_path, api=TokAPI(), tokens_per_day=1000)
    c.generate_json("a")
    c.generate_json("b")
    assert c.tokens_last_24h() == 200
    t.now += 86_401
    assert c.tokens_last_24h() == 0


def test_unknown_provider_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["llm"]["provider"] = "openai"
    with pytest.raises(ValueError):
        LLMClient(cfg, api=FakeAPI())


def test_groq_request_uses_strict_schema_and_maps_errors(tmp_path, monkeypatch):
    import httpx

    from src.llm import client as client_mod
    sent = {}

    def fake_post(url, json, timeout, headers):
        sent.update(json)
        req = httpx.Request("POST", url)
        if json["messages"][0]["content"] == "fail":
            return httpx.Response(503, text="overloaded", request=req)
        return httpx.Response(200, request=req, json={
            "model": json["model"], "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            "choices": [{"finish_reason": "stop",
                         "message": {"content": '{"answer": "a", "cited": []}'}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(client_mod, "read_api_key", lambda env: "dummy")
    t = FakeTime()
    c = LLMClient(make_cfg(tmp_path, provider="groq"), sleep=t.sleep, clock=t.clock)
    rec = c.generate_json("hi", {"type": "object", "properties": {"answer": {"type": "string"}},
                                 "required": ["answer"]})
    assert rec["parsed"] == {"answer": "a", "cited": []}
    schema = sent["response_format"]["json_schema"]
    assert schema["strict"] and schema["schema"]["additionalProperties"] is False
    assert sent["temperature"] == 0 and sent["reasoning_effort"] == "low"
    with pytest.raises(client_mod.APIError) as e:
        c.generate_json("fail")
    assert e.value.code == 503 and t.slept == [15, 30, 60, 120]   # retried, then gave up


def test_429_retries_with_growing_waits(tmp_path):
    c, api, t = make_client(tmp_path, api=FakeAPI(fail_first=2))
    rec = c.generate_json("p")
    assert rec["parsed"]["cited"] == ["F1"]
    assert t.slept == [15, 30]
    assert c.calls_today() == 3          # failed attempts count too


def test_429_gives_up_after_max_retries(tmp_path):
    c, api, t = make_client(tmp_path, api=FakeAPI(fail_first=99))
    with pytest.raises(Err429):
        c.generate_json("p")
    assert len(api.prompts) == 5 and t.slept == [15, 30, 60, 120]


def test_503_overloaded_is_retried_too(tmp_path):
    class Err503(Exception):
        code = 503
    calls = []
    def api(*a):
        calls.append(1)
        if len(calls) == 1:
            raise Err503("high demand")
        return '{"answer": "ok", "cited": []}', {}
    c, _, t = make_client(tmp_path, api=api)
    assert c.generate_json("p")["parsed"]["answer"] == "ok" and t.slept == [15]


def test_other_errors_are_not_retried(tmp_path):
    def broken(*a):
        raise ValueError("bad request")
    c, _, t = make_client(tmp_path, api=broken)
    with pytest.raises(ValueError):
        c.generate_json("p")
    assert t.slept == []


def test_per_minute_limit_waits(tmp_path):
    c, api, t = make_client(tmp_path, requests_per_minute=2)
    for i in range(3):
        c.generate_json(f"p{i}")
    assert len(t.slept) == 1 and 59 < t.slept[0] <= 61


class TokenAPI(FakeAPI):
    """FakeAPI that reports a fixed real token count, like Groq's usage field."""

    def __init__(self, total):
        super().__init__()
        self.total = total

    def __call__(self, model, prompt, params, schema):
        text, info = super().__call__(model, prompt, params, schema)
        return text, {**info, "usage": {"total_tokens": self.total}}


def test_tokens_per_minute_limit_waits_and_uses_real_counts(tmp_path):
    # Estimate = 400 chars / 4 + 100 = 200 tokens; real count = 450 tokens.
    c, api, t = make_client(tmp_path, api=TokenAPI(450), requests_per_minute=100,
                            tokens_per_minute=1000, chars_per_token=4, expected_output_tokens=100)
    assert c.estimate_tokens("x" * 400) == 200
    c.generate_json("a" * 400)        # window: 450 (real count replaced the estimate)
    c.generate_json("b" * 400)        # 450 + 200 <= 1000: no wait; window 900
    assert t.slept == []
    c.generate_json("c" * 400)        # 900 + 200 > 1000: wait for the window to clear
    assert len(t.slept) == 1 and 59 < t.slept[0] <= 61
    usage = json.loads(c.usage_file.read_text())
    assert [n for _, n in usage["recent_tokens"]] == [450]   # older entries left the window


def test_call_bigger_than_token_limit_still_goes_through_when_window_empty(tmp_path):
    c, api, t = make_client(tmp_path, api=TokenAPI(5000), tokens_per_minute=1000,
                            expected_output_tokens=2000)
    assert not c.generate_json("big")["cached"] and t.slept == []


def test_no_token_limit_configured_means_no_token_waits(tmp_path):
    c, api, t = make_client(tmp_path, api=TokenAPI(10**6), requests_per_minute=100)
    for i in range(3):
        c.generate_json(f"p{i}")
    assert t.slept == []


def test_elapsed_and_usage_are_recorded(tmp_path):
    c, api, t = make_client(tmp_path, api=TokenAPI(42), requests_per_minute=1)
    c.generate_json("p0")
    rec = c.generate_json("p1")          # waits ~60 s for the per-minute limit
    assert rec["usage"]["total_tokens"] == 42 and 59 < rec["elapsed_s"] <= 61
    assert c.generate_json("p1")["elapsed_s"] == rec["elapsed_s"]   # cache keeps it


def test_daily_limit_blocks_call_and_is_kept_in_file(tmp_path):
    c, api, t = make_client(tmp_path, requests_per_day=2)
    c.generate_json("a")
    c.generate_json("b")
    # A new client (= a new run on the same day) reads the counter from the file.
    c2 = LLMClient(make_cfg(tmp_path, requests_per_day=2), api=api, sleep=t.sleep, clock=t.clock)
    with pytest.raises(DailyLimitReached):
        c2.generate_json("c")
    assert c2.generate_json("a")["cached"]        # cached prompts still work
    t.now += 86_400                               # next day: counter resets
    assert not c2.generate_json("c")["cached"]


# ---------------- fusion ----------------

FACTS = [{"sentence": f"Drug{i} -- indication --> DiseaseX", "subject_id": i, "object_id": 0,
          "relation_type": "indication", "score": 0.9} for i in range(5)]
HITS = [{"pmid": "111", "abstract": "Title A. one two three four five six seven", "score": .9},
        {"pmid": "111", "abstract": "second chunk", "score": .8},
        {"pmid": "222", "abstract": "Title B. text", "score": .7},
        {"pmid": "333", "abstract": "Title C. text", "score": .6}]


def test_fact_and_abstract_items_labels_and_limits():
    f = fact_items(FACTS, 2)
    a = abstract_items(HITS, 2, max_words=5)
    assert [x["label"] for x in f] == ["F1", "F2"]
    assert [x["label"] for x in a] == ["PMID:111", "PMID:222"]       # duplicate PMID merged
    assert a[0]["text"].endswith("...") and len(a[0]["text"].split()) == 6
    assert evidence_block(f).splitlines()[0] == "[F1] Drug0 -- indication --> DiseaseX"
    assert evidence_block([]) == ""


def test_split_citations_normalises_and_flags_invented_labels():
    items = fact_items(FACTS, 2) + abstract_items(HITS, 2, 50)
    valid, invalid = split_citations(["[F1]", "f2", "pmid: 222", "F1", "F9", "PMID:999"], items)
    assert valid == ["F1", "F2", "PMID:222"]
    assert invalid == ["F9", "PMID:999"]


def test_inline_labels():
    assert inline_labels("A [F1, F3]. B [PMID:12; F2]. C [x]") == ["F1", "F3", "PMID:12", "F2", "x"]


# ---------------- systems ----------------

def ctx(system, cfg):
    return build_context("q?", system, cfg, lambda q: FACTS, lambda q: HITS)


def test_context_differs_only_by_system(tmp_path):
    cfg = make_cfg(tmp_path)
    kinds = {s: [it["kind"] for it in ctx(s, cfg)] for s in SYSTEM_IDS}
    assert kinds == {"plain": [], "kg": ["kg_fact"] * 2, "rag": ["abstract"] * 2,
                     "kg_rag": ["kg_fact"] * 2 + ["abstract"] * 2}
    # Same template: prompts are identical apart from the evidence block.
    p1 = build_prompt("q?", evidence_block(ctx("plain", cfg)))
    p4 = build_prompt("q?", evidence_block(ctx("kg_rag", cfg)))
    head, tail = p1.split("(none provided)")
    assert p4.startswith(head) and p4.endswith(tail)
    with pytest.raises(ValueError):
        ctx("s5", cfg)


class FakeRetriever:
    def __init__(self):
        self.fact_diseases = []

    def facts(self, q, disease=None):
        self.fact_diseases.append(disease)
        return FACTS

    def abstracts(self, q, disease=None):
        return HITS


def test_run_all_returns_required_fields(tmp_path):
    cfg = make_cfg(tmp_path)
    api = FakeAPI(reply={"answer": "Uses [F1] and [PMID:222]. Also [F7].", "cited": ["F1"]})
    llm = LLMClient(cfg, api=api, sleep=lambda s: None)
    res = run_all("q?", llm=llm, cfg=cfg, retriever=FakeRetriever())
    assert [r["system"] for r in res] == list(SYSTEM_IDS) and len(api.prompts) == 4
    for r in res:
        assert {"system", "question", "answer", "cited", "context_used", "provider", "model",
                "timestamp", "pubmed_topup"} <= r.keys()
    by = {r["system"]: r for r in res}
    assert by["plain"]["cited"] == [] and by["plain"]["cited_invalid"] == ["F1", "PMID:222", "F7"]
    assert by["kg"]["cited"] == ["F1"]
    assert by["kg_rag"]["cited"] == ["F1", "PMID:222"] and by["kg_rag"]["cited_invalid"] == ["F7"]


def test_question_disease_reaches_kg_retrieval(tmp_path):
    cfg = make_cfg(tmp_path)
    llm = LLMClient(cfg, api=FakeAPI(reply={"answer": "a", "cited": []}), sleep=lambda s: None)
    ret = FakeRetriever()
    run_all("q?", llm=llm, cfg=cfg, retriever=ret, disease="hypertension")
    assert ret.fact_diseases == ["hypertension", "hypertension"]   # kg + kg_rag


def test_unparseable_reply_falls_back_to_raw_text(tmp_path):
    cfg = make_cfg(tmp_path)
    llm = LLMClient(cfg, api=lambda *a: ("not json", {}), sleep=lambda s: None)
    r = run_system("q?", "plain", llm=llm, cfg=cfg, retriever=FakeRetriever())
    assert r["answer"] == "not json" and r["cited"] == []
