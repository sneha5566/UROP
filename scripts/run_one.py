"""Run S1-S4 on one question and print the answers one after another.

Usage:  python scripts/run_one.py "Is metformin safe for T2D patients with CKD?"
        python scripts/run_one.py --json "..."     # full JSON records instead
        python scripts/run_one.py --disease coronary_artery_disease "..."
                                   # disease key always added to the PubMed top-up

Costs at most 4 LLM calls per new question; re-running is free (cache).
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg.loader import load_config  # noqa: E402
from src.llm.client import LLMClient  # noqa: E402
from src.systems.systems import Retriever, run_all  # noqa: E402

NAMES = {"plain": "S1 plain", "kg": "S2 KG only", "rag": "S3 RAG only", "kg_rag": "S4 KG+RAG"}


def show(r: dict, width: int = 100) -> None:
    print("=" * width)
    print(f"{NAMES[r['system']]}   ({r['provider']}/{r['model']}, {r['timestamp']}"
          f"{', from cache' if r['cached'] else ''})")
    print("-" * width)
    print(textwrap.fill(r["answer"], width))
    print(f"\ncited: {', '.join(r['cited']) or '-'}")
    if r["cited_invalid"]:
        print(f"CITED BUT NOT IN EVIDENCE: {', '.join(r['cited_invalid'])}")
    print(f"evidence shown: {len(r['context_used'])} items")
    for it in r["context_used"]:
        mark = "*" if it["label"] in r["cited"] else " "
        print(f"  {mark} [{it['label']}] {textwrap.shorten(it['text'], width - 20)}")


def main(argv: list[str]) -> None:
    as_json = "--json" in argv
    args = [a for a in argv if a != "--json"]
    disease = None
    if "--disease" in args:
        i = args.index("--disease")
        disease = args[i + 1] if i + 1 < len(args) else sys.exit(__doc__)
        del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    cfg = load_config()
    llm = LLMClient(cfg)
    results = run_all(args[0], llm=llm, cfg=cfg, retriever=Retriever(cfg), disease=disease)
    if as_json:
        print(json.dumps(results, indent=1))
        return
    print(f"\nQ: {args[0]}\n")
    for r in results:
        show(r)
    print("=" * 100)
    print(f"{llm.provider} calls today: {llm.calls_today()} / {llm.lc['requests_per_day']}")


if __name__ == "__main__":
    main(sys.argv[1:])
