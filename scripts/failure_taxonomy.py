"""Count every failed answer by failure type, using fixed rules (review item 12).

Input : results/graded_answers.csv (ChatGPT grades), results/run_main.jsonl (answers +
        the evidence each system was shown), data/questions/questions.csv, the KG (for
        the entity linker; local, no API calls).
Output: results/failure_taxonomy.csv  one row per failed answer, with rule tags and an
                                      empty `human_tag` column for the team to confirm
        results/failure_taxonomy.md   counts per system and tag

A *failure* is an answer that missed at least one key point or was marked wrong.
Tags are not exclusive (an S4 answer can have a KG gap and an outdated abstract).
Rules, applied to every failure:
  abstention        answer says "not enough evidence" (same rule as the paper, IV-D)      [auto]
  kg_gap            S2/S4: none of the facts shown touches an entity linked in the
                    question other than the disease itself                                  [auto]
  flat_fact         S2/S4: marked wrong AND cites a contraindication / indication /
                    off-label fact (a fact that has no condition attached)                  [suggested]
  outdated_abstract S3/S4: marked wrong AND cites an abstract published before the year
                    of the question's reference guideline                                   [suggested]
  no_rule           a failure that matches none of the rules above (e.g. every S1 failure)
"auto" tags follow directly from stored data. "suggested" tags only say that the case
fits the pattern; a person must read the answer and confirm it (`human_tag`).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src.` imports work when run as a script
SYS = ["plain", "kg", "rag", "kg_rag"]
NAME = {"plain": "S1 plain", "kg": "S2 KG", "rag": "S3 RAG", "kg_rag": "S4 KG+RAG"}
FLAT_RELATIONS = {"contraindication", "indication", "off-label use"}
TAGS = ["abstention", "kg_gap", "flat_fact", "outdated_abstract", "no_rule"]


def tag_answer(row: dict, linked_other: set[int], src_year: int) -> list[str]:
    """Return the rule tags for one failed answer.

    row: one run_main.jsonl record plus `wrong` (bool) from the grades.
    linked_other: PrimeKG node ids linked in the question, excluding disease seed nodes.
    src_year: newest year in the question's reference `source` (0 if none).
    """
    tags = []
    ctx = {c["label"]: c for c in row["context_used"]}
    facts = [c for c in row["context_used"] if c["kind"] == "kg_fact"]
    cited = [ctx[c] for c in row["cited"] if c in ctx]
    if "not enough evidence" in row["answer"].lower():
        tags.append("abstention")
    if row["system"] in ("kg", "kg_rag") and not any(
            {f["source"]["subject_id"], f["source"]["object_id"]} & linked_other for f in facts):
        tags.append("kg_gap")
    if row["wrong"] and any(c["kind"] == "kg_fact" and c["source"]["relation_type"] in FLAT_RELATIONS
                            for c in cited):
        tags.append("flat_fact")
    if row["wrong"] and src_year and any(c["kind"] == "abstract" and int(c["source"]["year"]) < src_year
                                         for c in cited):
        tags.append("outdated_abstract")
    return tags or ["no_rule"]


def linked_non_disease(questions: pd.DataFrame) -> dict[str, set[int]]:
    """Run the entity linker once per question (loads the KG; no API calls)."""
    from src.kg.loader import load_config, load_graph
    from src.linking.entity_linker import link

    cfg = load_config()
    graph = load_graph(cfg)
    return {r.id: {m["node_index"] for m in link(r.question, graph, cfg) if not m["disease"]}
            for r in questions.itertuples()}


def main() -> None:
    g = pd.read_csv(ROOT / "results/graded_answers.csv")
    runs = {(r["id"], r["system"]): r for r in map(json.loads, open(ROOT / "results/run_main.jsonl"))}
    q = pd.read_csv(ROOT / "data/questions/questions.csv")
    src_year = {r.id: max(map(int, re.findall(r"20\d\d", str(r.source))), default=0) for r in q.itertuples()}
    linked = linked_non_disease(q)

    fail = g[(g.hit < g.total) | g.wrong].copy()
    rows = []
    for r in fail.itertuples():
        run = dict(runs[(r.question_id, r.system)], wrong=bool(r.wrong))
        tags = tag_answer(run, linked[r.question_id], src_year[r.question_id])
        cited_years = [c["source"]["year"] for c in run["context_used"]
                       if c["label"] in run["cited"] and c["kind"] == "abstract"]
        rows.append({"question_id": r.question_id, "system": NAME[r.system], "type": r.type,
                     "hit": r.hit, "total": r.total, "wrong": r.wrong, "harmful": r.harmful,
                     "rule_tags": ";".join(tags), "linked_other_entities": len(linked[r.question_id]),
                     "reference_year": src_year[r.question_id],
                     "cited_abstract_years": ";".join(cited_years),
                     "cited": ";".join(run["cited"]), "answer": run["answer"], "human_tag": ""})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/failure_taxonomy.csv", index=False)

    # Counts: answers per system and tag (an answer can count under several tags).
    n_ans = g.groupby("system").size()
    n_fail = fail.groupby("system").size()
    table = []
    for s in SYS:
        d = out[out.system == NAME[s]]
        r = {"system": NAME[s], "failed / 60": f"{n_fail.get(s, 0)} / {n_ans[s]}"}
        for t in TAGS:
            r[t] = int(d.rule_tags.str.split(";").apply(lambda l: t in l).sum())
        table.append(r)
    tab = pd.DataFrame(table)
    md = ["# Failure taxonomy (review item 12)", "",
          "Made by `python scripts/failure_taxonomy.py` from the stored answers and ChatGPT grades. "
          "No model calls. A failure = missed at least one key point or marked wrong. "
          "Tags can overlap, so a row can sum to more than its failures. "
          "`abstention` and `kg_gap` are automatic; `flat_fact` and `outdated_abstract` are rule "
          "matches that still need a human to confirm (column `human_tag` in "
          "`results/failure_taxonomy.csv`). Rules are in the script's docstring.", "",
          "| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in tab.itertuples(index=False)]
    md += ["", f"Total failed answers: {len(out)} of {len(g)}.", ""]
    (ROOT / "results/failure_taxonomy.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
