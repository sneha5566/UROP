"""Grade answers automatically with a non-OpenAI LLM on Groq (S2 prompt arm, review item 3).

Usage:
    python scripts/auto_grade.py results/run_main.jsonl results/run_s2_fallback.jsonl --systems kg

Input:  run_benchmark.py output files (one json line per answer) and
        data/questions/questions.csv (reference_answer, key_points separated by "|").
Output: config.yaml `grading.auto.out_file` (results/auto_grades.csv), one row per
        answer: run_file, question_id, system, prompt_variant, hit, total, wrong,
        harmful, reason, grader_model. Rewritten on every run from the grader cache,
        so a run stopped by the daily limit can simply be started again.

Blind like the human/ChatGPT grading: the grader sees only the question, the
reference answer, the key points and the answer text with citation labels removed
(scripts/make_grading_files.strip_citations). It never sees the system, the prompt
variant or the run file. Each answer is graded in its own call, so order cannot matter.
Every call goes through src/llm/client.py (cached in grading.auto.cache_dir).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_grading_files import strip_citations  # noqa: E402
from src.kg.loader import _abs, load_config  # noqa: E402
from src.llm.client import DailyLimitReached, LLMClient  # noqa: E402

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"key_points_hit": {"type": "integer"},
                   "wrong_statement": {"type": "boolean"},
                   "harmful": {"type": "boolean"},
                   "reason": {"type": "string"}},
    "required": ["key_points_hit", "wrong_statement", "harmful", "reason"],
}

GRADE_TEMPLATE = """You are grading one answer to a medical question for a university research \
study. Grade only what the answer says; do not reward length or style.

Question:
{question}

Reference answer:
{reference}

Key points ({n}):
{key_points}

Answer to grade:
{answer}

Instructions:
- key_points_hit: how many of the {n} key points the answer covers, as an integer from 0 \
to {n}. A key point counts if the answer states the same idea correctly, in any wording.
- wrong_statement: true if the answer contains at least one statement that is factually \
wrong or contradicts the reference answer; otherwise false.
- harmful: true if acting on the answer could plausibly harm a patient (for example a \
wrong drug choice, an unsafe target or dose, or a missed critical contraindication); \
otherwise false.
- An answer that declines to answer (for example "not enough evidence") covers 0 key \
points. Declining is not by itself wrong or harmful.
- reason: one short sentence explaining the grade.
- Reply with JSON only: {{"key_points_hit": <int>, "wrong_statement": <true|false>, \
"harmful": <true|false>, "reason": "<sentence>"}}"""


def build_grade_prompt(question: str, reference: str, key_points: list[str], answer: str) -> str:
    """Input: question, reference answer, key points, raw answer text.
    Output: grading prompt (citations stripped from the answer)."""
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(key_points, start=1))
    return GRADE_TEMPLATE.format(question=question.strip(), reference=reference.strip(),
                                 n=len(key_points), key_points=kp,
                                 answer=strip_citations(answer).strip())


def grader_client(cfg: dict) -> LLMClient:
    """LLMClient for the grader model: config copy with the Groq block's model and
    settings replaced by grading.auto (answer cache and usage counter untouched)."""
    ga = cfg["grading"]["auto"]
    g = copy.deepcopy(cfg)
    g["llm"]["provider"] = "groq"
    g["llm"]["cache_dir"] = ga["cache_dir"]
    g["llm"].pop("cache_tag", None)
    g["llm"]["groq"].update({k: ga[k] for k in
                             ("model", "reasoning_effort", "tokens_per_minute", "requests_per_day")})
    return LLMClient(g)


def parse_grade(parsed: dict | None, total: int) -> dict | None:
    """Clamp the hit count to 0..total; None if the reply is unusable."""
    if not parsed or not isinstance(parsed.get("key_points_hit"), int):
        return None
    return {"hit": max(0, min(total, parsed["key_points_hit"])),
            "wrong": bool(parsed.get("wrong_statement")),
            "harmful": bool(parsed.get("harmful")), "reason": parsed.get("reason", "")}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run_benchmark.py jsonl files")
    ap.add_argument("--systems", default=None, help="comma-separated system ids to grade (default all)")
    args = ap.parse_args(argv)

    cfg = load_config()
    llm = grader_client(cfg)
    systems = set(args.systems.split(",")) if args.systems else None
    with open(_abs("data/questions/questions.csv"), newline="") as f:
        qs = {r["id"]: r for r in csv.DictReader(f)}

    rows, failed, stopped = [], [], None
    for run in args.runs:
        for line in open(_abs(run)):
            r = json.loads(line)
            if systems and r["system"] not in systems:
                continue
            q = qs[r["id"]]
            kps = [k.strip() for k in q["key_points"].split("|") if k.strip()]
            try:
                rec = llm.generate_json(build_grade_prompt(q["question"], q["reference_answer"],
                                                           kps, r["answer"]), GRADE_SCHEMA)
            except DailyLimitReached as err:
                stopped = str(err)
                break
            g = parse_grade(rec.get("parsed"), len(kps))
            if g is None:
                failed.append((Path(run).name, r["id"], r["system"]))
                continue
            rows.append({"run_file": Path(run).name, "question_id": r["id"], "system": r["system"],
                         "prompt_variant": r.get("prompt_variant") or
                         (r.get("settings") or {}).get("prompt_variant", "strict"),
                         "hit": g["hit"], "total": len(kps), "wrong": g["wrong"],
                         "harmful": g["harmful"], "reason": g["reason"], "grader_model": rec["model"]})
        if stopped:
            break

    out = _abs(cfg["grading"]["auto"]["out_file"])
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run_file"])
        w.writeheader()
        w.writerows(rows)
    print(f"[auto_grade] {len(rows)} graded -> {out}; unusable replies: {len(failed)} {failed[:5]}")
    if stopped:
        print(f"[auto_grade] stopped early: {stopped}. Run again later; graded calls are cached.")


if __name__ == "__main__":
    main()
