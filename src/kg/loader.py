"""Load PrimeKG, clean it once, and pull out a disease's neighbourhood.

Pipeline:
    kg.csv (8.1M rows) --read_clean_table--> kg_clean.parquet (~1.2M facts)
                       --build_graph-------> networkx MultiGraph
                       --get_subgraph------> readable facts around one disease

Graph node ids are PrimeKG `x_index` / `y_index` integers, so they match the
indexes in config/seed_nodes.yaml.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Column dtypes for kg.csv (names checked against the file header).
# x_id / y_id mix numbers and strings (e.g. "9796", "MONDO:..."), so read as str.
_CSV_DTYPES = {
    "relation": "category",
    "display_relation": "category",
    "x_index": "int32",
    "x_id": "string",
    "x_type": "category",
    "x_name": "string",
    "x_source": "category",
    "y_index": "int32",
    "y_id": "string",
    "y_type": "category",
    "y_name": "string",
    "y_source": "category",
}

_graph_cache: dict[str, nx.MultiGraph] = {}


def load_config(path: str | Path = REPO_ROOT / "config.yaml") -> dict:
    """Read config.yaml and return it as a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def _abs(p: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def dedup_facts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated facts.

    PrimeKG stores most facts twice, once in each direction (A->B and B->A).
    We treat a fact as the unordered pair of nodes plus the relation and its
    display label, so the key is
    (min(x_index, y_index), max(x_index, y_index), relation, display_relation).
    display_relation is needed because some drug-protein pairs carry two labels
    under one relation (e.g. "target" and "transporter"); both are kept.
    The first row seen for each key is kept.

    Input:  DataFrame with x_index, y_index, relation, display_relation columns.
    Output: same columns, duplicates removed, index reset.
    """
    lo = df[["x_index", "y_index"]].min(axis=1)
    hi = df[["x_index", "y_index"]].max(axis=1)
    key = pd.DataFrame({"lo": lo, "hi": hi,
                        "relation": df["relation"].astype(str),
                        "display_relation": df["display_relation"].astype(str)})
    return df.loc[~key.duplicated(keep="first")].reset_index(drop=True)


def read_clean_table(cfg: dict | None = None, force: bool = False) -> pd.DataFrame:
    """Return the cleaned PrimeKG table, building kg_clean.parquet if needed.

    Input:  config dict (paths.primekg_csv, kg.exclude_relations, kg.clean_parquet).
            force=True rebuilds the parquet even if it exists.
    Output: DataFrame with the 12 kg.csv columns, excluded relations removed,
            duplicate facts removed.
    """
    cfg = cfg or load_config()
    parquet = _abs(cfg["kg"]["clean_parquet"])
    if parquet.exists() and not force:
        return pd.read_parquet(parquet)

    exclude = set(cfg["kg"]["exclude_relations"])
    # Read in chunks and filter each one, so the dropped 5.7M rows never sit in
    # memory all at once.
    chunks = []
    for chunk in pd.read_csv(_abs(cfg["paths"]["primekg_csv"]), dtype=_CSV_DTYPES,
                             chunksize=1_000_000):
        chunks.append(chunk[~chunk["relation"].isin(exclude)])
    # Chunks can end up with different category sets, which concat turns back
    # into plain objects; re-cast so the table stays small in memory.
    df = pd.concat(chunks, ignore_index=True)
    for col, dt in _CSV_DTYPES.items():
        if dt == "category":
            df[col] = df[col].astype(str).astype("category")
    df = dedup_facts(df)

    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    return df


def build_graph(df: pd.DataFrame) -> nx.MultiGraph:
    """Turn the cleaned table into a networkx graph.

    A MultiGraph (undirected, parallel edges allowed) is used because the same
    two nodes can be linked by more than one relation (e.g. a drug can be both
    "indication" and "off-label use" for diseases in different rows).

    Input:  cleaned DataFrame from read_clean_table.
    Output: MultiGraph. Nodes: PrimeKG index with attrs name/type/source.
            Edges: key = (relation, display_relation), attrs relation and
            display_relation. The key must include display_relation, otherwise
            a second label for the same pair would overwrite the first.
    """
    g = nx.MultiGraph()
    for side in ("x", "y"):
        nodes = df[[f"{side}_index", f"{side}_name", f"{side}_type", f"{side}_source"]]
        nodes = nodes.drop_duplicates(f"{side}_index")
        g.add_nodes_from(
            (int(i), {"name": n, "type": t, "source": s})
            for i, n, t, s in nodes.itertuples(index=False, name=None)
        )
    rel = df["relation"].astype(str)
    disp = df["display_relation"].astype(str)
    g.add_edges_from(
        (int(x), int(y), (r, d), {"relation": r, "display_relation": d})
        for x, y, r, d in zip(df["x_index"], df["y_index"], rel, disp)
    )
    return g


def load_graph(cfg: dict | None = None) -> nx.MultiGraph:
    """Load (once per process) the cleaned PrimeKG graph."""
    cfg = cfg or load_config()
    key = str(_abs(cfg["kg"]["clean_parquet"]))
    if key not in _graph_cache:
        _graph_cache[key] = build_graph(read_clean_table(cfg))
    return _graph_cache[key]


def load_seeds(disease: str, cfg: dict | None = None) -> list[int]:
    """Return the seed node indexes for a disease from config/seed_nodes.yaml.

    `disease` may be the YAML key ("type_2_diabetes") or a readable name
    ("Type 2 Diabetes"); case and spaces are ignored.
    """
    cfg = cfg or load_config()
    with open(_abs(cfg["kg"]["seed_nodes_file"])) as f:
        seeds = yaml.safe_load(f)
    key = disease.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in seeds:
        raise KeyError(f"Unknown disease {disease!r}; known: {sorted(seeds)}")
    entry = seeds[key]
    return [entry["main"], *entry.get("grouped", [])]


def subgraph_facts(
    graph: nx.MultiGraph,
    seeds: list[int],
    hops: int = 2,
    max_facts: int | None = 50,
    relation_priority: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Collect facts within `hops` of the seed nodes, nearest first.

    Breadth-first search, one layer at a time. A fact found while expanding
    layer h-1 is a "hop h" fact and is written outward: from the node nearer
    the seeds to the farther one. Order within a hop: relation_priority, then
    names (alphabetical), so results are deterministic.

    This is a placeholder ranking: with max_facts=50 and a well-connected
    disease, every returned fact will be 1-hop. Proper ranking is M3.

    Output: list of dicts with subject, relation (display label), relation_type
            (PrimeKG relation), object, path (node names from a seed to the
            object), hop, and the two node ids.
    """
    prio = {r: i for i, r in enumerate(relation_priority or [])}
    seeds = [s for s in seeds if s in graph]
    dist = {s: 0 for s in seeds}
    parent: dict[int, int | None] = {s: None for s in seeds}
    seen_edges: set[tuple[int, int, tuple[str, str]]] = set()
    facts: list[dict[str, Any]] = []
    layer = sorted(seeds)

    def path_to(n: int) -> list[str]:
        names = []
        while n is not None:
            names.append(graph.nodes[n]["name"])
            n = parent[n]
        return names[::-1]

    for hop in range(1, hops + 1):
        hop_facts = []
        next_layer = []
        for u in layer:
            for _, v, rel, data in graph.edges(u, keys=True, data=True):
                if dist.get(v, hop) < hop - 1:   # edge back toward the seeds
                    continue
                ek = (min(u, v), max(u, v), rel)
                if ek in seen_edges:
                    continue
                seen_edges.add(ek)
                if v not in dist:
                    dist[v], parent[v] = hop, u
                    next_layer.append(v)
                hop_facts.append({
                    "subject": graph.nodes[u]["name"],
                    "relation": data["display_relation"],
                    "object": graph.nodes[v]["name"],
                    "path": path_to(u) + [graph.nodes[v]["name"]],
                    "hop": hop,
                    "subject_id": u,
                    "object_id": v,
                    # PrimeKG's internal relation name, e.g. "drug_effect"
                    # (the display label above would be "side effect").
                    "relation_type": data["relation"],
                })
        hop_facts.sort(key=lambda f: (prio.get(f["relation_type"], len(prio)),
                                      f["relation"], f["subject"], f["object"]))
        facts.extend(hop_facts)
        # Stop early: later hops would only be appended after these anyway.
        if max_facts is not None and len(facts) >= max_facts:
            break
        layer = sorted(next_layer)

    return facts if max_facts is None else facts[:max_facts]


def fact_to_sentence(fact: dict[str, Any]) -> str:
    """Format a fact as 'subject -- relation --> object'."""
    return f"{fact['subject']} -- {fact['relation']} --> {fact['object']}"


def get_subgraph(
    disease: str,
    hops: int = 2,
    max_facts: int | None = 50,
    graph: nx.MultiGraph | None = None,
    cfg: dict | None = None,
) -> list[str]:
    """Return up to `max_facts` readable facts around a disease.

    Input:  disease name/key from config/seed_nodes.yaml, hop depth, fact cap.
            `graph` lets tests pass a small graph; default is the full PrimeKG.
    Output: list of sentences, e.g.
            "type 2 diabetes mellitus -- indication --> Metformin".
    """
    cfg = cfg or load_config()
    graph = graph if graph is not None else load_graph(cfg)
    facts = subgraph_facts(graph, load_seeds(disease, cfg), hops, max_facts,
                           cfg["kg"].get("relation_priority"))
    return [fact_to_sentence(f) for f in facts]


if __name__ == "__main__":
    import resource
    import sys

    disease = sys.argv[1] if len(sys.argv) > 1 else "type_2_diabetes"
    cfg = load_config()
    t0 = time.perf_counter()
    df = read_clean_table(cfg)
    t1 = time.perf_counter()
    g = load_graph(cfg)
    t2 = time.perf_counter()
    facts = get_subgraph(disease, hops=cfg["kg"]["hops"],
                         max_facts=cfg["kg"]["max_facts"], graph=g, cfg=cfg)
    t3 = time.perf_counter()
    print(f"clean table: {len(df):,} facts | graph: {g.number_of_nodes():,} nodes, "
          f"{g.number_of_edges():,} edges")
    print(f"time: table {t1 - t0:.1f}s, graph {t2 - t1:.1f}s, subgraph {t3 - t2:.2f}s")
    # macOS reports ru_maxrss in bytes, Linux in KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    print(f"peak memory: {rss_gb:.2f} GB")
    print(f"\n{len(facts)} facts for {disease}; first 10:")
    for s in facts[:10]:
        print("  " + s)
