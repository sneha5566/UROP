"""Find PrimeKG nodes mentioned in a question (entity linking).

    "Is metformin safe for T2D patients with kidney disease?"
        -> Metformin (drug), type 2 diabetes seeds (disease), kidney disease (disease)

How it works, in order of trust:
    1. abbreviations  config/abbreviations.yaml ("T2D", "statins", "ACE inhibitor")
    2. exact          normalised phrase == normalised PrimeKG node name
    3. fuzzy          rapidfuzz ratio >= threshold, long phrases only (typos)

The question is cut into word phrases (n-grams), longest first, and a word can
belong to only one mention, so "chronic kidney disease" wins over "kidney
disease". At each phrase length, exact matching is tried before fuzzy. Normalisation = lowercase, keep only letters/digits, single spaces.

Rules that stop silly matches:
    - a phrase may not start or end with a stopword ("is", "for", "with", ...)
    - phrases shorter than `min_chars` are skipped unless they are abbreviations
    - gene/protein names must match exactly and case-sensitively, because many
      gene symbols are English words in lowercase (SET, MAX, MET, INS)
    - genes are never fuzzy-matched
    - phrases in the abbreviation file's `ignore` list (HPO modifier nodes such
      as "Chronic", "Severe") are never linked on their own
"""

from __future__ import annotations

import re
from typing import Any

import networkx as nx
import yaml
from rapidfuzz import fuzz, process

from src.kg.loader import _abs, load_config, load_graph

# Function words that cannot start or end a mention. Not a tunable setting,
# so it lives here rather than in config.yaml.
STOPWORDS = frozenset("""
a an the and or but if of in on at to for from by with without into onto over
under about after before between during than then this that these those there
is are was were be been being am do does did done has have had having can could
should would will shall may might must not no nor so too very
what which who whom whose when where why how
i me my we our you your he him his she her it its they them their
patient patients people person someone use used using take taking
""".split())

_TOKEN = re.compile(r"[A-Za-z0-9]+")
_index_cache: dict[tuple, tuple[nx.MultiGraph, dict[str, Any]]] = {}


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, single spaces: 'GLP-1 Agonist' -> 'glp 1 agonist'."""
    return " ".join(_TOKEN.findall(text.lower()))


def _load_abbreviations(cfg: dict) -> dict[str, dict]:
    with open(_abs(cfg["linking"]["abbreviations_file"])) as f:
        raw = yaml.safe_load(f) or {}
    return {"diseases": {normalize(k): v for k, v in (raw.get("diseases") or {}).items()},
            "terms": {normalize(k): v for k, v in (raw.get("terms") or {}).items()},
            "ignore": {normalize(k) for k in (raw.get("ignore") or [])}}


def _load_seed_map(cfg: dict) -> dict[str, list[int]]:
    with open(_abs(cfg["kg"]["seed_nodes_file"])) as f:
        seeds = yaml.safe_load(f)
    return {d: [e["main"], *e.get("grouped", [])] for d, e in seeds.items()}


def build_index(graph: nx.MultiGraph, cfg: dict) -> dict[str, Any]:
    """Prepare lookup tables for linking (built once per graph).

    Output dict:
        names       normalised name -> list of node ids (allowed types only)
        fuzzy       list of normalised names that may be fuzzy-matched (no genes)
        seeds       disease key -> seed node ids
        seed_of     seed node id -> disease key
        abbrev      parsed abbreviations file
    """
    types = set(cfg["linking"]["node_types"])
    names: dict[str, list[int]] = {}
    fuzzy: set[str] = set()
    for n, d in graph.nodes(data=True):
        if d["type"] not in types:
            continue
        key = normalize(str(d["name"]))
        if not key:
            continue
        names.setdefault(key, []).append(n)
        if d["type"] != "gene/protein":
            fuzzy.add(key)
    seeds = _load_seed_map(cfg)
    return {"names": names, "fuzzy": sorted(fuzzy), "seeds": seeds,
            "seed_of": {s: d for d, ids in seeds.items() for s in ids},
            "abbrev": _load_abbreviations(cfg)}


def _get_index(graph: nx.MultiGraph, cfg: dict) -> dict[str, Any]:
    # Keyed by graph object + the files the index is built from. The graph is
    # stored too and checked with `is`, because Python can reuse id() of a
    # graph that was garbage-collected.
    key = (id(graph), cfg["linking"]["abbreviations_file"], cfg["kg"]["seed_nodes_file"],
           tuple(cfg["linking"]["node_types"]))
    hit = _index_cache.get(key)
    if hit is None or hit[0] is not graph:
        hit = _index_cache[key] = (graph, build_index(graph, cfg))
    return hit[1]


def link(
    question: str,
    graph: nx.MultiGraph | None = None,
    cfg: dict | None = None,
) -> list[dict[str, Any]]:
    """Return the PrimeKG nodes mentioned in a question.

    Input:  question text. `graph` lets tests pass a small graph; default is
            the full PrimeKG graph.
    Output: list of dicts, in question order, one per node (no duplicates):
            mention    the words as written in the question
            node_index PrimeKG node id
            name, type PrimeKG node name and type
            score      100 for abbreviation/exact matches, else rapidfuzz ratio
            method     "abbreviation" | "exact" | "fuzzy"
            disease    our disease key if the node is one of its seeds, else None
            A mention of one of our three diseases returns all of its seed nodes.
    """
    cfg = cfg or load_config()
    graph = graph if graph is not None else load_graph(cfg)
    lc = cfg["linking"]
    idx = _get_index(graph, cfg)

    toks = list(_TOKEN.finditer(question))
    low = [t.group().lower() for t in toks]
    used = [False] * len(toks)
    found: list[tuple[int, str, int, float, str]] = []   # (start, mention, node, score, method)

    def take(i: int, j: int, nodes: list[int], score: float, method: str) -> None:
        mention = question[toks[i].start():toks[j - 1].end()]
        for node in nodes:
            found.append((i, mention, node, score, method))
        used[i:j] = [True] * (j - i)

    def is_gene_ok(i: int, j: int, node: int) -> bool:
        # Gene symbols: the words as written must equal the name exactly.
        if graph.nodes[node]["type"] != "gene/protein":
            return True
        written = [t.group() for t in toks[i:j]]
        return written == _TOKEN.findall(str(graph.nodes[node]["name"]))

    ab = idx["abbrev"]

    def try_exact(i: int, j: int) -> None:
        phrase = " ".join(low[i:j])
        if phrase in ab["diseases"]:
            take(i, j, idx["seeds"][ab["diseases"][phrase]], 100.0, "abbreviation")
            return
        if phrase in ab["terms"]:
            nodes = [n for name in ab["terms"][phrase] for n in idx["names"].get(normalize(name), [])]
            if nodes:
                take(i, j, nodes, 100.0, "abbreviation")
                return
        if (phrase in ab["ignore"] or low[i] in STOPWORDS or low[j - 1] in STOPWORDS
                or len(phrase) < lc["min_chars"] or phrase.isdigit()):
            return
        nodes = [n for n in idx["names"].get(phrase, []) if is_gene_ok(i, j, n)]
        if nodes:
            take(i, j, nodes, 100.0, "exact")

    def try_fuzzy(i: int, j: int) -> None:
        phrase = " ".join(low[i:j])
        if (phrase in ab["ignore"] or low[i] in STOPWORDS or low[j - 1] in STOPWORDS
                or len(phrase) < lc["fuzzy_min_chars"]):
            return
        hit = process.extractOne(phrase, idx["fuzzy"], scorer=fuzz.ratio,
                                 score_cutoff=lc["fuzzy_threshold"])
        if hit:
            nodes = [n for n in idx["names"][hit[0]]
                     if graph.nodes[n]["type"] != "gene/protein"]
            take(i, j, nodes, round(float(hit[1]), 1), "fuzzy")

    # Longest phrases first. At each length: abbreviations/exact names for all
    # positions, then fuzzy. So a long misspelt phrase ("chronic kidney
    # disese") is matched before its shorter words could be taken one by one.
    for n in range(min(lc["max_ngram"], len(toks)), 0, -1):
        for step in (try_exact, try_fuzzy):
            for i in range(len(toks) - n + 1):
                if not any(used[i:i + n]):
                    step(i, i + n)

    # A disease seed found by name (e.g. "hypertension") brings its sibling seeds.
    expanded = []
    for start, mention, node, score, method in found:
        d = idx["seed_of"].get(node)
        for n in (idx["seeds"][d] if d else [node]):
            expanded.append((start, mention, n, score, method))

    out, seen = [], set()
    for start, mention, node, score, method in sorted(expanded, key=lambda x: x[0]):
        if node in seen or node not in graph:
            continue
        seen.add(node)
        out.append({"mention": mention, "node_index": int(node),
                    "name": str(graph.nodes[node]["name"]),
                    "type": str(graph.nodes[node]["type"]),
                    "score": score, "method": method,
                    "disease": idx["seed_of"].get(node)})
    return out


if __name__ == "__main__":
    import sys
    import time

    q = " ".join(sys.argv[1:]) or "Is metformin safe for T2D patients with kidney disease?"
    g = load_graph()
    t0 = time.perf_counter()
    links = link(q, g)
    print(f"{q}\n  ({time.perf_counter() - t0:.2f}s incl. index build)")
    for m in links:
        print(f"  {m['mention']!r:28} -> {m['node_index']:>6} {m['name']} "
              f"[{m['type']}] {m['method']} {m['score']}")
