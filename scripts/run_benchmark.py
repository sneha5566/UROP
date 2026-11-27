"""Run S1-S4 on every question in a csv; one JSON line per answer.

Usage:
    python scripts/run_benchmark.py                                  # data/questions/questions.csv
    python scripts/run_benchmark.py --questions data/questions/sample.csv
    python scripts/run_benchmark.py --limit 10                       # first 10 questions only
    python scripts/run_benchmark.py --out results/run_2026-10-15.jsonl   # resume an older run
    python scripts/run_benchmark.py --model openai/gpt-oss-20b --out results/run_small.jsonl
                                     # same provider, other model (overrides config.yaml)
    python scripts/run_benchmark.py --systems kg --prompt-variant fallback --out results/run_s2_fallback.jsonl
                                     # S2 prompt arm (review item 3)
    python scripts/run_benchmark.py --systems kg --cache-tag drift-2026-11-27 --out results/run_s2_drift.jsonl
                                     # re-ask October's S2 prompts (drift check)

Input csv columns: id, disease, type, question (others are copied through).
Output: results/run_<today>.jsonl by default. Each line = one (question, system)
answer: the systems.run_system record + question id/disease/type, provider,
the settings used, and the run file name.

Resumable: lines already in the output file (same question id, system,
provider and model) are skipped, and each answer is written (and flushed) as
soon as it arrives, so the script can be stopped and restarted at any time.
If the provider's daily limit is reached it stops cleanly; run it again
tomorrow with the same --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg.loader import _abs, load_config  # noqa: E402
from src.llm.client import APIError, DailyLimitReached, LLMClient  # noqa: E402
from src.systems.systems import SYSTEM_IDS, Retriever, run_system  # noqa: E402

REQUIRED = ("id", "disease", "type", "question")


def read_questions(path: Path, limit: int | None = None) -> list[dict]:
    """Rows of the questions csv (first `limit` only). Fails on missing columns/ids."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in REQUIRED if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate ids")
    return rows[:limit] if limit else rows


def done_keys(out: Path) -> set[tuple[str, str, str, str]]:
    """(question id, system, provider, model) already answered in `out`.
    A half-written last line (script killed mid-write) is ignored and redone."""
    keys = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((r["id"], r["system"], r["provider"], r["model"]))
    return keys


def drop_partial_line(out: Path) -> None:
    """If the script was killed mid-write, the file ends without a newline;
    cut that broken line off so the next answer starts on a fresh line."""
    if out.exists():
        text = out.read_text()
        if text and not text.endswith("\n"):
            out.write_text(text[:text.rfind("\n") + 1])


def tokens_per_answer(files: list[Path], provider: str, model: str) -> dict[str, float]:
    """Mean total tokens per answer for each system, from earlier result lines of
    the same provider + model (the first file that has data for a system wins)."""
    means: dict[str, float] = {}
    for path in files:
        if not path.exists():
            continue
        per: dict[str, list[int]] = {}
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            tok = (r.get("usage") or {}).get("total_tokens")
            if r.get("provider") == provider and r.get("model") == model and tok:
                per.setdefault(r["system"], []).append(tok)
        for s, toks in per.items():
            means.setdefault(s, sum(toks) / len(toks))
    return means


def budget_check(todo: list[tuple[dict, str]], out: Path, cfg: dict, llm: LLMClient) -> list[str]:
    """Warnings (empty if none) about whether the run fits the provider's daily
    token quota. Estimate = per-system mean tokens of earlier answers (this
    output file first, then other results/*.jsonl) x answers to do. An upper
    bound: answers already in the LLM cache cost nothing."""
    warn = []
    until = llm.blocked_until()
    if until:
        warn.append(f"{llm.provider} daily quota used up until "
                    f"{datetime.fromtimestamp(until).isoformat(timespec='minutes')}; "
                    f"the run will stop at the first uncached answer")
    if not llm.tokens_per_day or not todo:
        return warn
    others = sorted(set(_abs(cfg["paths"]["results_dir"]).glob("*.jsonl")) - {out})
    means = tokens_per_answer([out, *others], llm.provider, llm.model)
    unknown = sorted({s for _, s in todo if s not in means})
    need = sum(means.get(s, 0) for _, s in todo)
    left = max(0, llm.tokens_per_day - llm.tokens_last_24h())
    print(f"[budget] estimated tokens for {len(todo)} answers: ~{need:,.0f}"
          f"{' (no estimate for ' + ', '.join(unknown) + ')' if unknown else ''}; "
          f"{llm.provider} tokens used in the last 24 h: {llm.tokens_last_24h():,} "
          f"of {llm.tokens_per_day:,} per day -> ~{left:,} left")
    if need > left:
        warn.append(f"estimated ~{need:,.0f} tokens but only ~{left:,} left in {llm.provider}'s "
                    f"daily quota: the run will probably stop part-way (it is resumable)")
    return warn


def run(questions: list[dict], out: Path, cfg: dict, llm: LLMClient,
        retriever, systems: tuple[str, ...] = SYSTEM_IDS) -> dict:
    """Answer every (question, system) pair not yet in `out`. Returns counts."""
    drop_partial_line(out)
    done = done_keys(out)
    todo = [(q, s) for q in questions for s in systems
            if (q["id"], s, llm.provider, llm.model) not in done]
    stats = {"total": len(questions) * len(systems), "skipped": len(questions) * len(systems)
             - len(todo), "answered": 0, "api_answers": 0, "stopped": None, "failed": []}
    settings = {k: cfg["systems"][k] for k in
                ("kg_facts_in_prompt", "abstracts_in_prompt", "max_abstract_words")}
    settings.update(llm.params)
    settings["prompt_variant"] = cfg["systems"].get("prompt_variant", "strict")
    if llm.lc.get("cache_tag"):
        settings["cache_tag"] = llm.lc["cache_tag"]
    print(f"[run] {stats['total']} answers wanted, {stats['skipped']} already in {out.name}, "
          f"{len(todo)} to do ({llm.provider}/{llm.model})")
    for w in budget_check(todo, out, cfg, llm):
        print(f"[budget] WARNING: {w}")
    out.parent.mkdir(parents=True, exist_ok=True)
    requests_before = llm.requests_made
    t0 = time.time()
    with open(out, "a") as f:
        for i, (q, system) in enumerate(todo, start=1):
            try:
                r = run_system(q["question"], system, llm, cfg, retriever, disease=q["disease"])
            except DailyLimitReached as err:
                stats["stopped"] = str(err)
                print(f"[run] stopped: {err}. Re-run later with --out {out}")
                break
            except APIError as err:
                # e.g. a smaller model whose reply breaks the JSON schema (HTTP 400
                # json_validate_failed). Skip it, keep going; a re-run tries it again.
                if err.code == 429:
                    raise
                stats["failed"].append((q["id"], system))
                print(f"[{i}/{len(todo)}] {q['id']} {system:7s} FAILED: {str(err)[:120]}")
                continue
            extra = {k: v for k, v in q.items() if k not in REQUIRED and k != "question"}
            line = {"id": q["id"], "disease": q["disease"], "type": q["type"], **r,
                    "settings": settings, "run_file": out.name, "csv_extra": extra}
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            f.flush()
            stats["answered"] += 1
            stats["api_answers"] += not r["cached"]
            print(f"[{i}/{len(todo)}] {q['id']} {system:7s} "
                  f"{'cache' if r['cached'] else 'API  '} cited={len(r['cited'])} "
                  f"invalid={len(r['cited_invalid'])} tokens={(r.get('usage') or {}).get('total_tokens')} "
                  f"time={r.get('elapsed_s')}s | {llm.provider} requests today: "
                  f"{llm.calls_today()}/{llm.lc['requests_per_day']} | {time.time() - t0:.0f}s")
    stats["api_requests"] = llm.requests_made - requests_before   # incl. retries and refusals
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--questions", default="data/questions/questions.csv")
    ap.add_argument("--out", default=None, help="default: results/run_<today>.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only")
    ap.add_argument("--model", default=None,
                    help="override llm.<provider>.model from config.yaml (e.g. a smaller model)")
    ap.add_argument("--systems", default=None,
                    help="comma-separated subset of system ids, e.g. kg (default: all four)")
    ap.add_argument("--prompt-variant", default=None, choices=["strict", "fallback"],
                    help="override systems.prompt_variant (fallback = S2 prompt arm)")
    ap.add_argument("--cache-tag", default=None,
                    help="give this run its own cache entries (e.g. drift-2026-11-27) so "
                         "prompts already cached are sent to the API again")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.model:   # only the model changes; retrieval, prompts and settings stay identical
        cfg["llm"][cfg["llm"]["provider"]]["model"] = args.model
    if args.prompt_variant:
        cfg["systems"]["prompt_variant"] = args.prompt_variant
    if args.cache_tag:
        cfg["llm"]["cache_tag"] = args.cache_tag
    systems = tuple(args.systems.split(",")) if args.systems else SYSTEM_IDS
    unknown = set(systems) - set(SYSTEM_IDS)
    if unknown:
        ap.error(f"unknown system ids: {sorted(unknown)}")
    out = _abs(args.out) if args.out else \
        _abs(cfg["paths"]["results_dir"]) / f"run_{date.today().isoformat()}.jsonl"
    questions = read_questions(_abs(args.questions), args.limit)
    llm = LLMClient(cfg)
    stats = run(questions, out, cfg, llm, Retriever(cfg), systems)
    print(f"[done] {stats['answered']} answered ({stats['api_answers']} new from the API, "
          f"{stats['answered'] - stats['api_answers']} from cache), {stats['skipped']} skipped; "
          f"API requests this run incl. retries: {stats['api_requests']}")
    if stats["failed"]:
        print(f"[done] {len(stats['failed'])} failed (not written, re-run to retry): {stats['failed']}")
    print(f"[done] output: {out}")


if __name__ == "__main__":
    main()
