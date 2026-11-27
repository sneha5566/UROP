"""Pick the KG facts that matter for one question (question-aware ranking).

    question --link--> entities (e.g. Metformin, T2D seeds, kidney disease)
             --neighbourhood--> all facts within `hops` of the disease seeds
             --rank--> 1. facts touching a linked entity (other than the seeds),
                          those touching two linked entities first
                       2. all other facts
                       within that, sorted by score = cosine similarity between
                       the fact sentence and the question (bge-small, as in M4)
                       + a boost if the fact's relation fits the question type
                       ("Which genes ..." -> disease_protein facts)
             --cut--> top `max_facts`

ALL facts in the neighbourhood are ranked (33k-69k per disease at 2 hops).
The neighbourhood depends only on the seed nodes, not on the question, so its
fact embeddings are computed once per seed set (a few minutes on CPU), saved in
data/cache/fact_embeddings/ and kept in memory; each question then needs only
one embedding (the question) and one matrix-vector product.

The question's disease (from questions.csv, `disease=`) is ALWAYS added to
the starting nodes, even if the linker found nothing ("Which antiplatelet
regimen after a stent?" in the CAD set still starts from the CAD seeds).
If no disease is known at all (none given, none named), the linked entities
themselves are used as the starting nodes.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

import networkx as nx
import numpy as np

from src.kg.loader import (_abs, fact_to_sentence, load_config, load_graph, load_seeds,
                           subgraph_facts)
from src.linking.entity_linker import link
from src.rag.index import embed, get_model


def fact_text(fact: dict[str, Any]) -> str:
    """Plain text given to the embedding model: 'Metformin contraindication kidney disease'.

    The arrows of fact_to_sentence are left out; they mean nothing to the model.
    """
    return f"{fact['subject']} {fact['relation']} {fact['object']}"


_vec_cache: dict[str, np.ndarray] = {}   # cache key -> vectors, per process


def embed_cached(texts: list[str], model, cfg: dict) -> np.ndarray:
    """Embed texts, reusing saved vectors if exactly these texts were embedded before.

    Cache key = sha256 of (model name, all texts in order), so a different
    model or a different fact list never reuses old vectors. Vectors are kept
    in memory after the first load and saved as .npy in fact_embedding_cache.
    """
    name = cfg["retrieval"]["docs"]["embedding_model"]
    key = hashlib.sha256("\n".join([name, *texts]).encode()).hexdigest()[:20]
    if key in _vec_cache:
        return _vec_cache[key]
    path = _abs(cfg["retrieval"]["graph"]["fact_embedding_cache"]) / f"{key}.npy"
    if path.exists():
        vecs = np.load(path)
    else:
        vecs = embed(model, texts, cfg["retrieval"]["docs"]["embed_batch_size"]) if texts \
            else np.zeros((0, 0), dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    _vec_cache[key] = vecs
    return vecs


def hinted_relations(question: str, cfg: dict) -> set[str]:
    """PrimeKG relations suggested by keywords in the question (config question_type_hints).

    Keywords match whole words, case-insensitive, with an optional plural "s":
    "Which genes ..." -> {"disease_protein"}. "gene" does NOT match "general".
    """
    q = question.lower()
    rels: set[str] = set()
    for hint in cfg["retrieval"]["graph"].get("question_type_hints", []):
        for kw in hint["keywords"]:
            if re.search(rf"\b{re.escape(kw.lower())}s?\b", q):
                rels.update(hint["relations"])
                break
    return rels


def neighbourhood(graph: nx.MultiGraph, seeds: list[int], hops: int, model, cfg: dict
                  ) -> tuple[list[dict[str, Any]], np.ndarray]:
    """All facts within `hops` of the seeds, plus their (cached) embeddings."""
    facts = subgraph_facts(graph, seeds, hops, None, cfg["kg"].get("relation_priority"))
    return facts, embed_cached([fact_text(f) for f in facts], model, cfg)


def get_subgraph_for_question(
    question: str,
    hops: int | None = None,
    max_facts: int | None = None,
    graph: nx.MultiGraph | None = None,
    cfg: dict | None = None,
    links: list[dict] | None = None,
    model=None,
    disease: str | None = None,
) -> list[dict[str, Any]]:
    """Return the facts most relevant to a question, best first.

    Input:  question text; hop depth and fact cap (default: config.yaml
            retrieval.graph); `graph`, `links` and `model` can be passed in
            (tests, or to reuse work already done); `disease` = our disease
            key (e.g. "hypertension", questions csv): its seed nodes are always
            starting nodes, whatever the linker found.
    Output: list of dicts: subject, relation, relation_type, object, path, hop,
            score (cosine similarity to the question, + relation_boost if the
            relation fits the question type), linked (True if the fact touches
            a linked non-seed entity), sentence, subject_id, object_id.
            Empty list if nothing was linked and no disease was given.
    """
    cfg = cfg or load_config()
    gc = cfg["retrieval"]["graph"]
    hops = hops if hops is not None else gc["hops"]
    max_facts = max_facts if max_facts is not None else gc["top_n_facts"]
    graph = graph if graph is not None else load_graph(cfg)
    links = links if links is not None else link(question, graph, cfg)
    given = set(load_seeds(disease, cfg)) if disease else set()
    if not links and not given:
        return []

    seeds = sorted({m["node_index"] for m in links if m["disease"]} | given)
    if not seeds:                      # no target disease known: start from entities
        seeds = sorted({m["node_index"] for m in links})
    boost = {m["node_index"] for m in links} - set(seeds)

    model = model or get_model(cfg["retrieval"]["docs"]["embedding_model"])
    facts, vecs = neighbourhood(graph, seeds, hops, model, cfg)
    if not facts:
        return []
    # bge expects its instruction prefix on the query only (same as M4 search).
    q = embed(model, [cfg["retrieval"]["docs"].get("query_instruction", "") + question])[0]

    scores = vecs @ q
    hinted = hinted_relations(question, cfg)
    if hinted:
        match = np.array([f["relation_type"] in hinted for f in facts])
        scores = scores + gc.get("relation_boost", 0.0) * match
    # How many linked entities the fact touches (0, 1 or 2). Facts touching any
    # go first; a fact joining two of them (drug -> disease named in the
    # question) goes first of all.
    touch = np.array([(f["subject_id"] in boost) + (f["object_id"] in boost) for f in facts])
    # lexsort: last key is primary. Stable, so ties keep loader order.
    order = np.lexsort((-scores, -touch))[:max_facts]

    ranked = []
    for i in order:
        f = dict(facts[int(i)])
        f.update(score=float(scores[i]), linked=bool(touch[i]), sentence=fact_to_sentence(f))
        ranked.append(f)
    return ranked[:max_facts]


def build_fact_cache(cfg: dict | None = None, graph: nx.MultiGraph | None = None) -> list[dict]:
    """Embed every neighbourhood fact of each disease in config/seed_nodes.yaml once.

    Not required (the first question per disease builds it anyway), but lets
    the slow step happen up front. Output: one summary dict per disease.
    """
    import yaml

    cfg = cfg or load_config()
    graph = graph if graph is not None else load_graph(cfg)
    model = get_model(cfg["retrieval"]["docs"]["embedding_model"])
    with open(_abs(cfg["kg"]["seed_nodes_file"])) as f:
        diseases = list(yaml.safe_load(f))
    out = []
    for d in diseases:
        t0 = time.perf_counter()
        facts, vecs = neighbourhood(graph, load_seeds(d, cfg), cfg["retrieval"]["graph"]["hops"],
                                    model, cfg)
        out.append({"disease": d, "facts": len(facts), "seconds": round(time.perf_counter() - t0, 1),
                    "mb": round(vecs.nbytes / 1e6, 1)})
        print(out[-1])
    return out


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--build-cache"]:
        build_fact_cache()
        sys.exit()
    questions = sys.argv[1:] or [
        "Is metformin safe for T2D patients with kidney disease?",
        "Which genes are linked to coronary artery disease?",
        "What drugs should be avoided in hypertension?",
        "Do SGLT2 inhibitors reduce the risk of heart failure in type 2 diabetes?",
        "Can statins cause muscle pain in patients with CAD?",
    ]
    cfg = load_config()
    t0 = time.perf_counter()
    g = load_graph(cfg)
    get_model(cfg["retrieval"]["docs"]["embedding_model"])
    print(f"setup (graph + model load): {time.perf_counter() - t0:.1f}s")
    for qn in questions:
        t1 = time.perf_counter()
        links = link(qn, g, cfg)
        t2 = time.perf_counter()
        facts = get_subgraph_for_question(qn, graph=g, cfg=cfg, links=links)
        t3 = time.perf_counter()
        print(f"\nQ: {qn}")
        print(f"   time: link {t2 - t1:.2f}s, rank {t3 - t2:.2f}s; "
              f"hinted relations: {sorted(hinted_relations(qn, cfg)) or '-'}")
        for m in links:
            print(f"   entity: {m['mention']!r} -> {m['node_index']} {m['name']} "
                  f"[{m['type']}] ({m['method']} {m['score']})")
        for f in facts[:10]:
            tag = "L" if f["linked"] else " "
            print(f"   {tag} {f['score']:.3f} hop{f['hop']}  {f['sentence']}")
