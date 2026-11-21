import numpy as np

from conftest import SAMPLE
from src.common.entities import aggregate, entity_ids
from src.data_prep.graph_converter import CPGGraphConverter
from src.data_prep.python_cpg import build_python_cpg
from src.gnn.label_mapper import LabelIndex, LabelMapper, NameLabel
from src.gnn.train import entity_metrics


def _data():
    return CPGGraphConverter.convert_to_pyg_data(build_python_cpg(SAMPLE, "s.py"), "g", "repo/s.py")


def _line(needle):
    return next(i for i, l in enumerate(SAMPLE.splitlines(), 1) if needle in l)


def test_nodes_belong_to_innermost_entity():
    d = _data()
    ent = entity_ids(d.node_types, d.node_names, d.line_numbers.numpy(), d.end_lines.numpy())
    names = d.node_names
    idx = {(t, n): i for i, (t, n) in enumerate(zip(d.node_types, names)) if t in ("METHOD", "TYPE_DECL")}
    create, helper, cls = idx[("METHOD", "create")], idx[("METHOD", "helper")], idx[("TYPE_DECL", "UserManager")]
    lines = d.line_numbers.numpy()
    adult = _line('user["adult"] = True')
    assert all(ent[i] == create for i in np.flatnonzero(lines == adult))
    assert all(ent[i] == helper for i in np.flatnonzero(lines == _line("y = x + 1")))
    assert ent[create] == create and ent[cls] == cls                 # an entity owns its own node
    assert all(ent[i] == -1 for i in np.flatnonzero(lines == _line("import os")))
    assert ent[idx[("METHOD", "<module>")]] == -1                    # <module> is not an entity


def test_aggregate_and_entity_metrics():
    keys = np.array([0, 0, 1, 1, 2, -1])
    y = np.array([0, 1, 0, 0, 1, 1])
    p = np.array([0.1, 0.9, 0.2, 0.3, 0.8, 0.99])
    learn = np.array([False, True, False, False, False, False])
    g = aggregate(keys, y, p, {"learn": learn})
    assert g["y"].tolist() == [1, 0, 1] and np.allclose(g["p"], [0.9, 0.3, 0.8]) and g["learn"].tolist() == [True, False, False]
    m = entity_metrics(keys, y, p, learn, threshold=0.5)
    assert m["entity"]["n"] == 3 and m["entity"]["pos"] == 2
    assert m["entity_learnable"]["n"] == 2 and m["entity_learnable"]["excluded_unlearnable_positives"] == 1


def test_expert_labels_anchor_to_named_entity(tmp_path):
    raw = tmp_path / "s.py"
    raw.write_text(SAMPLE)
    idx = LabelIndex()
    # statement-scope smell named on a method + a whole-class smell: both mark only the entity node
    idx.expert_by_class["UserManager"].append(NameLabel("UserManager", "create", "Primitive Obsession"))
    idx.expert_by_class["UserManager"].append(NameLabel("UserManager", "", "Large Class"))
    d = _data()
    st = LabelMapper(tmp_path, tmp_path, tmp_path, idx).label_graph(
        d, "SmellyCodeDataset/Python/SmellyAnnotated/s.py", raw, "expert")
    pos = sorted((t, n) for t, n, p in zip(d.node_types, d.node_names, d.y.bool().tolist()) if p)
    assert pos == [("METHOD", "create"), ("TYPE_DECL", "UserManager")]
    assert st["expert_labels"] == 2 and st.get("anchor_missing", 0) == 0


def test_relabel_in_place_only_touches_requested_split(tmp_path):
    import torch
    raw_dir = tmp_path / "raw"
    (raw_dir / "SmellyCodeDataset").mkdir(parents=True)
    (raw_dir / "SmellyCodeDataset" / "s.py").write_text(SAMPLE)
    (raw_dir / "repo").mkdir()
    (raw_dir / "repo" / "s.py").write_text(SAMPLE)
    graphs = tmp_path / "g"
    graphs.mkdir()
    for name, rel, split in (("e", "SmellyCodeDataset/s.py", "expert"), ("t", "repo/s.py", "train")):
        d = CPGGraphConverter.convert_to_pyg_data(build_python_cpg(SAMPLE, "s.py"), name, rel)
        d.split = split
        d.y = torch.full((d.num_nodes,), 7.0)                         # sentinel
        torch.save(d, graphs / f"{name}.pt")
    idx = LabelIndex()
    idx.expert_by_class["UserManager"].append(NameLabel("UserManager", "", "Large Class"))
    st = LabelMapper(graphs, raw_dir, graphs, idx).relabel_in_place(graphs, ["expert"])
    assert st["graphs"] == 1
    e = torch.load(graphs / "e.pt", weights_only=False)
    t = torch.load(graphs / "t.pt", weights_only=False)
    assert int(e.y.sum()) == 1 and e.split == "expert" and bool(e.expert_mask.all())
    assert float(t.y[0]) == 7.0                                       # other splits untouched
