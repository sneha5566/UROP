"""Tests for src/kg/loader.py on a tiny hand-made table (no PrimeKG needed).

The node names below are placeholders for testing graph logic only; they are
not medical facts.
"""

import pandas as pd
import pytest
import yaml

from src.kg.loader import build_graph, dedup_facts, get_subgraph

COLS = ["relation", "display_relation", "x_index", "x_id", "x_type", "x_name",
        "x_source", "y_index", "y_id", "y_type", "y_name", "y_source"]


def row(rel, x, xname, xtype, y, yname, ytype, disp=None):
    return [rel, disp or rel, x, str(x), xtype, xname, "TEST",
            y, str(y), ytype, yname, "TEST"]


@pytest.fixture
def table():
    rows = [
        row("indication", 0, "disease A", "disease", 1, "drug B", "drug"),
        row("indication", 1, "drug B", "drug", 0, "disease A", "disease"),  # mirror
        row("contraindication", 0, "disease A", "disease", 1, "drug B", "drug"),
        row("disease_protein", 0, "disease A", "disease", 2, "gene C", "gene/protein"),
        row("protein_protein", 2, "gene C", "gene/protein", 3, "gene D", "gene/protein"),
        row("protein_protein", 3, "gene D", "gene/protein", 4, "gene E", "gene/protein"),
        # Same pair, same relation, two display labels (+ one mirror row).
        row("drug_protein", 1, "drug B", "drug", 5, "gene F", "gene/protein", "target"),
        row("drug_protein", 1, "drug B", "drug", 5, "gene F", "gene/protein", "transporter"),
        row("drug_protein", 5, "gene F", "gene/protein", 1, "drug B", "drug", "target"),
    ]
    return pd.DataFrame(rows, columns=COLS)


@pytest.fixture
def cfg(tmp_path):
    seeds = tmp_path / "seeds.yaml"
    seeds.write_text(yaml.safe_dump({"disease_a": {"main": 0, "grouped": []}}))
    return {"kg": {"seed_nodes_file": str(seeds),
                   "relation_priority": ["indication", "contraindication"]}}


def test_dedup_removes_mirror_but_keeps_other_relation(table):
    out = dedup_facts(table)
    assert len(out) == 7                      # only the 2 mirrored rows are gone
    pair = out[(out.x_index.isin([0, 1])) & (out.y_index.isin([0, 1]))]
    assert sorted(pair.relation) == ["contraindication", "indication"]


def test_dedup_and_graph_keep_both_display_labels(table):
    out = dedup_facts(table)
    dp = out[out.relation == "drug_protein"]
    assert sorted(dp.display_relation) == ["target", "transporter"]
    g = build_graph(out)
    labels = sorted(d["display_relation"] for d in g.get_edge_data(1, 5).values())
    assert labels == ["target", "transporter"]


def test_get_subgraph_hops_order_and_cap(table, cfg):
    g = build_graph(dedup_facts(table))
    one_hop = get_subgraph("Disease A", hops=1, max_facts=None, graph=g, cfg=cfg)
    assert one_hop == [
        "disease A -- indication --> drug B",          # priority order from cfg
        "disease A -- contraindication --> drug B",
        "disease A -- disease_protein --> gene C",
    ]
    two_hop = get_subgraph("disease_a", hops=2, max_facts=None, graph=g, cfg=cfg)
    assert "gene C -- protein_protein --> gene D" in two_hop[3:]  # 2-hop, outward
    assert "drug B -- transporter --> gene F" in two_hop[3:]
    assert "gene E" not in " ".join(two_hop)                        # 3 hops away
    assert len(get_subgraph("disease_a", hops=2, max_facts=2, graph=g, cfg=cfg)) == 2


def test_get_subgraph_unknown_disease(table, cfg):
    g = build_graph(dedup_facts(table))
    with pytest.raises(KeyError):
        get_subgraph("asthma", graph=g, cfg=cfg)
