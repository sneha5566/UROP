"""The only place in the repo that talks to an LLM.

Two providers, chosen by ONE setting, config.yaml `llm.provider`:
    gemini : Google Gemini via the google-genai SDK
    groq   : Groq's OpenAI-compatible REST API via httpx (backup provider)
There is no automatic fallback: a benchmark run must use one model throughout.

    prompt --cache?--> hit: return the saved response (no API call, no quota used)
           --miss--> rate limiter (requests/minute, tokens/minute if set, requests/day)
                 --> provider API (JSON output with a schema)
                 --> on 429/5xx: wait 15 s, 30 s, 60 s, ... and retry (max 5 tries)
                 --> save response to data/cache/llm/<hash>.json

Cache key = sha256 of (provider, model, prompt, generation parameters), so the
same prompt is never paid for twice, but changing e.g. the model gives a new
entry. Usage lives in data/cache/llm/usage_<provider>.json: the request
counter (resets each calendar day), the tokens of the last 24 h, and
`blocked_until`. When the provider says its DAILY quota is used up (a 429
naming a per-day limit), we stop calling it until the reset time the
provider gives ("Please try again in 7m12s", a retry-after header, or
Gemini's retryDelay); only if it gives none do we assume local midnight.

Tokens per minute (Groq: 8,000): before a call we only know the prompt, so we
ESTIMATE its cost as len(prompt) / chars_per_token + expected_output_tokens and
wait until the last 60 s of tokens plus this estimate fit under the limit.
After the call the estimate is replaced by the provider's real token count.

Swapping the model or provider should only require changing this file and
config.yaml (CLAUDE.md section 7).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from src.kg.loader import REPO_ROOT, _abs, load_config


class DailyLimitReached(RuntimeError):
    """Raised instead of calling the API once requests_per_day is used up."""


def read_api_key(env_name: str, env_file: Path = REPO_ROOT / ".env") -> str:
    """API key from .env, falling back to the environment. Never printed or logged.

    .env wins over the shell: a stale key exported in the shell profile must not
    silently override the project key (happened on 2026-10-15).
    """
    from dotenv import dotenv_values

    key = (dotenv_values(env_file).get(env_name) if env_file.exists() else None) \
        or os.environ.get(env_name)
    if not key:
        raise RuntimeError(f"{env_name} not set in .env or the environment")
    return key


PROVIDERS = ("gemini", "groq")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class APIError(RuntimeError):
    """HTTP error from a provider; `.code` is the status (used by the retry rule),
    `.retry_after` the seconds the provider asked us to wait (None if not given)."""

    def __init__(self, code: int, message: str, retry_after: float | None = None):
        super().__init__(f"HTTP {code}: {message}")
        self.code = code
        self.retry_after = retry_after


# "Please try again in 7m12.5s" (Groq; also "1h2m3s", "450ms") and Gemini's
# RetryInfo "retryDelay": "41s".
_TRY_AGAIN = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.I)
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.I)
_UNIT_S = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}


def retry_after_seconds(err: Exception) -> float | None:
    """Seconds until the provider says we may call again, or None if it does not say.
    Uses err.retry_after if set, else parses the error text."""
    if getattr(err, "retry_after", None) is not None:
        return float(err.retry_after)
    text = str(err)
    m = _TRY_AGAIN.search(text)
    if m:
        return sum(float(n) * _UNIT_S[u] for n, u in _DURATION_PART.findall(m.group(1)))
    m = _RETRY_DELAY.search(text)
    return float(m.group(1)) if m else None


def cache_key(provider: str, model: str, prompt: str, params: dict) -> str:
    """Stable hash of everything that changes the response."""
    blob = json.dumps({"provider": provider, "model": model, "prompt": prompt,
                       "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _is_retryable(err: Exception, codes: list[int]) -> bool:
    """429 = rate limited, 500/502 = server error, 503 = overloaded; all temporary."""
    return getattr(err, "code", None) in codes


def _strict(schema: dict) -> dict:
    """Copy of a JSON schema with additionalProperties=false on every object,
    which Groq's strict structured-output mode requires. The shared schema in
    prompts.py is left unchanged so Gemini's prompts (and cache keys) are not."""
    out = dict(schema)
    if "properties" in out:
        out["properties"] = {name: _strict(sub) for name, sub in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = _strict(out["items"])
    if out.get("type") == "object":
        out.setdefault("additionalProperties", False)
    return out


def _is_daily_quota(err: Exception) -> bool:
    """A 429 caused by the provider's PER-DAY quota (not the per-minute one).
    Gemini names the quota id "...PerDay..." (seen 2026-10-15: free tier =
    20 requests/day for gemini-3.8-flash); Groq says "requests per day (RPD)"."""
    text = str(err).lower()
    return getattr(err, "code", None) == 429 and ("perday" in text or "per day" in text)


class LLMClient:
    """Cached, rate-limited JSON-output LLM client.

    Input:  config (default config.yaml `llm`; the provider block named by
            `llm.provider` supplies model, key, temperature and rate limits);
            `api` and `sleep` can be replaced in tests so no real call or real
            wait happens.
            `api(model, prompt, params, schema)` must return
            (response_text, info_dict).
    Output: `generate_json(prompt, schema)` -> dict with
            text, parsed (dict from the JSON text), provider, model, cached (bool),
            timestamp (when the model produced it), usage (tokens), elapsed_s.
    """

    def __init__(self, cfg: dict | None = None, api: Callable | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time):
        cfg = cfg or load_config()
        self.provider: str = cfg["llm"]["provider"]
        if self.provider not in PROVIDERS:
            raise ValueError(f"llm.provider must be one of {PROVIDERS}, got {self.provider!r}")
        # Shared settings, overridden by the chosen provider's block.
        self.lc = {k: v for k, v in cfg["llm"].items() if k not in PROVIDERS}
        self.lc.update(cfg["llm"][self.provider])
        self.model: str = self.lc["model"]
        self.params: dict = {
            "temperature": self.lc["temperature"],
            "max_output_tokens": self.lc["max_output_tokens"],
            "seed": self.lc["seed"],
        }
        for extra in ("thinking_level", "reasoning_effort"):   # provider-specific
            if extra in self.lc:
                self.params[extra] = self.lc[extra]
        self.cache_dir = _abs(self.lc["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_file = self.cache_dir / f"usage_{self.provider}.json"
        self._api = api or {"gemini": self._gemini_call, "groq": self._groq_call}[self.provider]
        self._sdk = None
        self.sleep, self.clock = sleep, clock
        self.tokens_per_minute: int | None = self.lc.get("tokens_per_minute")
        self.tokens_per_day: int | None = self.lc.get("tokens_per_day")
        self.requests_made = 0   # real API requests by THIS client (incl. retries and refusals)

    # ---------- rate limiting ----------
    def estimate_tokens(self, prompt: str) -> int:
        """Rough cost of one call (prompt + answer incl. hidden reasoning), used
        only for the tokens-per-minute limit. ~4 characters per token is the
        usual rule of thumb for English text; the output part is a guess from
        config (expected_output_tokens), corrected after each call."""
        return int(len(prompt) / self.lc.get("chars_per_token", 4)) + \
            self.lc.get("expected_output_tokens", 0)

    def _load_usage(self) -> dict:
        """Usage file contents. A new calendar day resets only `count`; the
        time-based entries (per-minute windows, last-24 h tokens, blocked_until)
        carry over, so a run that crosses midnight keeps its limits."""
        now = self.clock()
        today = date.fromtimestamp(now).isoformat()
        u = json.loads(self.usage_file.read_text()) if self.usage_file.exists() else {}
        if u.get("date") != today:
            u["date"], u["count"] = today, 0
        for k in ("recent", "recent_tokens", "day_tokens"):
            u.setdefault(k, [])
        u.setdefault("blocked_until", None)
        u["day_tokens"] = [e for e in u["day_tokens"] if now - e[0] < 86_400]
        return u

    def _before_request(self, est_tokens: int = 0) -> float:
        """Block until a request is allowed; count it. Every attempt counts,
        including ones that come back 429, because they may use quota too.
        Recent timestamps (and token counts) are kept in the file so that two
        runs started within the same minute still share the per-minute limits.
        Returns the request's timestamp (used to fix its token count later)."""
        u = self._load_usage()
        bu = u["blocked_until"]
        if bu and self.clock() < bu:
            raise DailyLimitReached(
                f"{self.provider} said its daily quota is used up; no calls until "
                f"{datetime.fromtimestamp(bu).isoformat(timespec='minutes')} "
                f"({(bu - self.clock()) / 60:.0f} min from now)")
        if u["count"] >= self.lc["requests_per_day"]:
            raise DailyLimitReached(
                f"{u['count']} {self.provider} calls already made on {u['date']} "
                f"(requests_per_day={self.lc['requests_per_day']})")
        while True:
            now = self.clock()
            recent = [t for t in u["recent"] if now - t < 60]
            recent_tok = [e for e in u.get("recent_tokens", []) if now - e[0] < 60]
            waits = []
            if len(recent) >= self.lc["requests_per_minute"]:
                waits.append(60 - (now - recent[0]) + 0.5)
            # Wait for the oldest token entry to leave the 60 s window, then
            # check again. A single call bigger than the whole limit goes
            # through once the window is empty (else we would wait forever).
            if self.tokens_per_minute and recent_tok and \
                    sum(n for _, n in recent_tok) + est_tokens > self.tokens_per_minute:
                waits.append(60 - (now - recent_tok[0][0]) + 0.5)
            if not waits:
                break
            print(f"[llm] rate limit: waiting {max(waits):.0f}s")
            self.sleep(max(waits))
            u["recent"], u["recent_tokens"] = recent, recent_tok
        u["recent"] = recent + [now]
        u["recent_tokens"] = recent_tok + [[now, est_tokens]]
        u["day_tokens"].append([now, est_tokens])
        u["count"] += 1
        self.requests_made += 1
        self.usage_file.write_text(json.dumps(u))
        return now

    def _record_tokens(self, started: float, tokens: int | None) -> None:
        """Replace the estimate for the request made at `started` by the real
        count (0 for a refused request). None = unknown, keep the estimate."""
        if tokens is None:
            return
        u = self._load_usage()
        for e in u["recent_tokens"] + u["day_tokens"]:
            if e[0] == started:
                e[1] = tokens
        self.usage_file.write_text(json.dumps(u))

    def calls_today(self) -> int:
        """Requests counted for today's calendar date (all runs, real number)."""
        return self._load_usage()["count"]

    def tokens_last_24h(self) -> int:
        """Tokens of the requests made in the last 24 h (real counts where known)."""
        return sum(n for _, n in self._load_usage()["day_tokens"])

    def blocked_until(self) -> float | None:
        """Time (epoch s) until which the provider's daily quota is used up, else None."""
        bu = self._load_usage()["blocked_until"]
        return bu if bu and self.clock() < bu else None

    # ---------- the real API ----------
    def _gemini_call(self, model: str, prompt: str, params: dict,
                     schema: dict | None) -> tuple[str, dict]:
        from google import genai
        from google.genai import types

        if self._sdk is None:
            # attempts=1: switch off the SDK's own retries so ours are the only
            # ones (otherwise the daily counter would undercount).
            self._sdk = genai.Client(
                api_key=read_api_key(self.lc["api_key_env"]),
                http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)))
        config = types.GenerateContentConfig(
            temperature=params["temperature"],
            max_output_tokens=params["max_output_tokens"],
            seed=params["seed"],
            thinking_config=types.ThinkingConfig(thinking_level=params["thinking_level"]),
            response_mime_type="application/json" if schema else None,
            response_json_schema=schema,
        )
        resp = self._sdk.models.generate_content(model=model, contents=prompt, config=config)
        um = resp.usage_metadata
        info = {
            "model_version": resp.model_version,
            "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
            "usage": {"prompt_tokens": um.prompt_token_count,
                      "output_tokens": um.candidates_token_count,
                      "thinking_tokens": um.thoughts_token_count,
                      "total_tokens": um.total_token_count} if um else {},
        }
        return resp.text or "", info

    def _groq_call(self, model: str, prompt: str, params: dict,
                   schema: dict | None) -> tuple[str, dict]:
        import httpx

        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params["temperature"],
            "max_completion_tokens": params["max_output_tokens"],
            "seed": params["seed"],
            "reasoning_effort": params["reasoning_effort"],
            "include_reasoning": False,     # we only want the final JSON
        }
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": _strict(schema)}}
        resp = httpx.post(GROQ_URL, json=body, timeout=120, headers={
            "Authorization": f"Bearer {read_api_key(self.lc['api_key_env'])}"})
        if resp.status_code != 200:
            # The wait time is near the END of Groq's message ("... Please try
            # again in 7m12s"), so read it before the text is cut short.
            # Error text from Groq never contains the key; keep it short anyway.
            wait = retry_after_seconds(APIError(resp.status_code, resp.text))
            if wait is None and resp.headers.get("retry-after"):
                try:
                    wait = float(resp.headers["retry-after"])
                except ValueError:
                    pass
            raise APIError(resp.status_code, resp.text[:300], wait)
        data = resp.json()
        usage = data.get("usage") or {}
        info = {
            "model_version": data.get("model"),
            "finish_reason": data["choices"][0].get("finish_reason"),
            "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                      "output_tokens": usage.get("completion_tokens"),
                      "thinking_tokens": (usage.get("completion_tokens_details") or {})
                      .get("reasoning_tokens"),
                      # completion_tokens already includes the reasoning tokens
                      "total_tokens": usage.get("total_tokens")},
            # Groq's own quota, from the response headers (useful to set our limits).
            "rate_limit": {h: resp.headers.get(h) for h in (
                "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                "x-ratelimit-limit-tokens")},
        }
        return data["choices"][0]["message"].get("content") or "", info

    def _call_with_retry(self, prompt: str, schema: dict | None) -> tuple[str, dict]:
        wait = self.lc["retry_initial_wait_s"]
        tries = self.lc["max_retries"]
        est = self.estimate_tokens(prompt)
        for attempt in range(1, tries + 1):
            started = self._before_request(est)
            try:
                text, info = self._api(self.model, prompt, self.params, schema)
                self._record_tokens(started, (info.get("usage") or {}).get("total_tokens"))
                return text, info
            except Exception as err:  # noqa: BLE001 - re-raised unless retryable
                self._record_tokens(started, 0)   # a failed request produced no answer
                if _is_daily_quota(err):
                    # Waiting minutes cannot help. Block further calls until the
                    # provider's own reset time (next local midnight if it gives
                    # none), so the next call and a batch run stop at once. The
                    # request counter is NOT touched: it stays the real number.
                    wait = retry_after_seconds(err)
                    now = self.clock()
                    if wait is None:
                        tomorrow = date.fromtimestamp(now) + timedelta(days=1)
                        until, how = datetime(tomorrow.year, tomorrow.month,
                                              tomorrow.day).timestamp(), "no reset time given; assumed midnight"
                    else:
                        until, how = now + wait, "reset time from the provider"
                    u = self._load_usage()
                    u["blocked_until"] = until
                    self.usage_file.write_text(json.dumps(u))
                    raise DailyLimitReached(
                        f"{self.provider} says the daily quota is used up; blocked until "
                        f"{datetime.fromtimestamp(until).isoformat(timespec='minutes')} ({how}): "
                        f"{str(err)[:200]}") from err
                if not _is_retryable(err, self.lc["retry_status_codes"]) or attempt == tries:
                    raise
                print(f"[llm] HTTP {err.code} (try {attempt}/{tries}); waiting {wait}s")
                self.sleep(wait)
                wait *= 2
        raise AssertionError("unreachable")

    # ---------- public ----------
    def generate_json(self, prompt: str, schema: dict | None = None) -> dict[str, Any]:
        """Return the model's JSON answer to `prompt`, from cache if seen before."""
        # llm.cache_tag (optional) gives a deliberate re-run its own cache entries, e.g. the
        # drift check that re-asks October's prompts in November. It is NOT sent to the API
        # and, when unset, the key is exactly as before (old cache entries still match).
        key_params = {**self.params, "schema": schema}
        if self.lc.get("cache_tag"):
            key_params["cache_tag"] = self.lc["cache_tag"]
        key = cache_key(self.provider, self.model, prompt, key_params)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            rec["cached"] = True
            return rec
        t0 = self.clock()
        text, info = self._call_with_retry(prompt, schema)
        # Wall time incl. rate-limit waits and retries (for planning a full run).
        info["elapsed_s"] = round(self.clock() - t0, 1)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None   # kept in cache anyway so the bad output is inspectable
        rec = {"provider": self.provider, "model": self.model, "prompt": prompt, "params": self.params,
               "cache_tag": self.lc.get("cache_tag"), "text": text, "parsed": parsed,
               "timestamp": datetime.fromtimestamp(self.clock()).isoformat(timespec="seconds"),
               **info}
        path.write_text(json.dumps(rec, indent=1))
        rec["cached"] = False
        return rec
