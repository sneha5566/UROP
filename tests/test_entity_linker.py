"""Tests for src/linking/entity_linker.py on a tiny hand-made graph.

Node names are placeholders for testing string matching only; they are not
medical facts.
"""

import networkx as nx
import pytest
import yaml

from src.linking.entity_linker import link, normalize


@pytest.fixture
def graph():
    g = nx.MultiGraph()
    nodes = {
        0: ("target illness", "disease"),
        9: ("target illness, susceptibility to", "disease"),
        1: ("Drugamine", "drug"),
        2: ("kidney trouble", "disease"),
        3: ("chronic kidney trouble", "disease"),
        4: ("SET", "gene/protein"),
        5: ("Chronic", "effect/phenotype"),
        6: ("ab", "effect/phenotype"),
        7: ("Drugamine", "pathway"),          # type not linked
    }
    for i, (name, typ) in nodes.items():
        g.add_node(i, name=name, type=typ, source="TEST")
    return g


@pytest.fixture
def cfg(tmp_path):
    seeds = tmp_path / "seeds.yaml"
    seeds.write_text(yaml.safe_dump({"target_illness": {"main": 0, "grouped": [9]}}))
    abbrev = tmp_path / "abbrev.yaml"
    abbrev.write_text(yaml.safe_dump({
        "diseases": {"TI": "target_illness"},
        "terms": {"drug class X": ["Drugamine"]},
        "ignore": ["chronic"],
    }))
    return {"kg": {"seed_nodes_file": str(seeds)},
            "linking": {"abbreviations_file": str(abbrev),
                        "node_types": ["disease", "drug", "gene/protein", "effect/phenotype"],
                        "max_ngram": 6, "min_chars": 3,
                        "fuzzy_threshold": 90, "fuzzy_min_chars": 6}}


def ids(links):
    return [m["node_index"] for m in links]


def test_normalize():
    assert normalize("GLP-1  Agonist!") == "glp 1 agonist"


def test_exact_and_abbreviation_with_seed_expansion(graph, cfg):
    out = link("Is drugamine OK for TI patients with kidney trouble?", graph, cfg)
    assert ids(out) == [1, 0, 9, 2]         # question order; TI -> both seeds
    assert out[1]["method"] == "abbreviation" and out[1]["disease"] == "target_illness"
    assert out[0]["mention"] == "drugamine" and out[0]["type"] == "drug"
    # Saying the disease name also returns its sibling seed.
    assert ids(link("about target illness", graph, cfg)) == [0, 9]
    assert ids(link("does drug class X help", graph, cfg)) == [1]


def test_longest_match_and_fuzzy(graph, cfg):
    assert ids(link("chronic kidney trouble", graph, cfg)) == [3]
    out = link("what about kidney troubel", graph, cfg)   # typo
    assert ids(out) == [2] and out[0]["method"] == "fuzzy" and 90 <= out[0]["score"] < 100


def test_silly_matches_avoided(graph, cfg):
    # lowercase "set" is a word, not the gene; "chronic" alone is ignored;
    # "ab" is shorter than min_chars; stopwords alone never match.
    assert link("set a chronic ab for the patient", graph, cfg) == []
    assert ids(link("is SET involved", graph, cfg)) == [4]   # exact case -> gene
    assert link("", graph, cfg) == []


def test_class_and_alias_terms_expand_to_member_nodes(graph, cfg, tmp_path):
    # Drug class -> member drugs; alias to a node whose name has punctuation;
    # a phrase mapped to a disease key returns that disease's seeds.
    graph.add_node(10, name="Otherdrug", type="drug", source="TEST")
    graph.add_node(11, name="heart flutter (disease)", type="disease", source="TEST")
    abbrev = tmp_path / "abbrev.yaml"
    abbrev.write_text(yaml.safe_dump({
        "diseases": {"anti illness": "target_illness"},
        "terms": {"drug classes": ["Drugamine", "Otherdrug", "Not in graph"],
                  "heart flutter": ["heart flutter (disease)"]},
        "ignore": []}))
    out = link("Are drug classes safe with heart flutter?", graph, cfg)
    assert ids(out) == [1, 10, 11]          # missing member name silently skipped
    assert {m["method"] for m in out} == {"abbreviation"}
    assert ids(link("which anti-illness drugs", graph, cfg)) == [0, 9]


# The real config file (no KG needed).
REAL_ABBREV = "config/abbreviations.yaml"


def test_real_abbreviation_file_is_consistent():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / REAL_ABBREV).read_text())
    seeds = yaml.safe_load((root / "config/seed_nodes.yaml").read_text())
    assert set(raw["diseases"].values()) <= set(seeds)
    # Class lists are capped at 8 members (the ACE inhibitor list, 10, predates
    # the cap); keys stay unique after normalising.
    pre_cap = {"ace inhibitor", "ace inhibitors", "acei"}
    assert all(1 <= len(v) <= 8 for k, v in raw["terms"].items() if k not in pre_cap)
    keys = [normalize(k) for k in [*raw["diseases"], *raw["terms"]]]
    assert len(keys) == len(set(keys))


@pytest.mark.skipif(not __import__("pathlib").Path(__file__).resolve().parents[1]
                    .joinpath("data/processed/kg_clean.parquet").exists(),
                    reason="needs data/processed/kg_clean.parquet")
def test_real_abbreviation_names_exist_in_primekg():
    import pandas as pd
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / REAL_ABBREV).read_text())
    df = pd.read_parquet(root / "data/processed/kg_clean.parquet", columns=["x_name", "y_name"])
    names = {normalize(n) for n in pd.concat([df.x_name, df.y_name]).unique()}
    missing = {n for v in raw["terms"].values() for n in v if normalize(n) not in names}
    assert not missing
