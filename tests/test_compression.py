import json

import pytest
import yaml

from conftest import SAMPLE
from src.api.compression import adaptive_budget, compress_cpg
from src.data_prep.python_cpg import build_python_cpg


@pytest.fixture(scope="module")
def G():
    return build_python_cpg(SAMPLE, "s.py")


def _ids(G, label, name):
    return [n for n, a in G.nodes(data=True) if a["label"] == label and a["name"] == name]


def test_budget_and_seeds(G):
    seed = _ids(G, "METHOD", "create")
    schema, text = compress_cpg(G, seed + ["does-not-exist"], k_hop=2, max_budget=20)
    kept = {n["id"] for n in schema["retained_nodes"]}
    assert len(kept) <= 20 and set(seed) <= kept
    assert schema["summary"]["total_flagged_in_original_graph"] == 1   # unknown id ignored
    assert yaml.safe_load(text)["summary"]["nodes_retained"] == len(kept)


def test_neighbourhood_beats_far_declarations(G):
    seed = _ids(G, "METHOD", "save")
    schema, _ = compress_cpg(G, seed, k_hop=1, max_budget=8)
    kept = {n["id"] for n in schema["retained_nodes"]}
    main_def = _ids(G, "METHOD", "main")[0]
    assert main_def not in kept                            # unrelated function is not an "anchor"
    outline_names = {f["name"] for f in schema["structural_hierarchy"]["functions"]}
    assert "main" in outline_names                         # ... but stays visible in the outline


def test_edges_are_induced_and_capped(G):
    seed = _ids(G, "METHOD", "create")
    schema, _ = compress_cpg(G, seed, k_hop=3, max_budget=10)
    kept = {n["id"] for n in schema["retained_nodes"]}
    assert all(e["source"] in kept and e["target"] in kept for e in schema["dependency_graph_edges"])
    assert len(schema["dependency_graph_edges"]) <= 20


def test_scores_and_types_are_carried(G):
    seed = _ids(G, "METHOD", "create")[0]
    schema, _ = compress_cpg(G, [seed], node_scores={seed: 0.91}, node_smell_types={seed: ["Long Method"]})
    hot = schema["flagged_code_smells"][0]
    assert hot["smell_probability"] == 0.91 and hot["smell_types"] == ["Long Method"]


def test_no_flags_and_formats(G):
    schema, text = compress_cpg(G, [], output_format="json", max_budget=None)
    assert json.loads(text)["summary"]["node_budget"] == adaptive_budget(G.number_of_nodes())
    assert all(n["type"] in ("TYPE_DECL", "METHOD", "METHOD_PARAMETER_IN") for n in schema["retained_nodes"])
    with pytest.raises(ValueError):
        compress_cpg(G, [], output_format="xml")


def test_adaptive_budget_bounds():
    assert adaptive_budget(10) == 35 and adaptive_budget(10_000) == 90
