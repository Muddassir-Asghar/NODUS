import torch

from conftest import SAMPLE
from src.common.smells import DESIGN_SMELL_TO_IDX
from src.data_prep.graph_converter import CPGGraphConverter
from src.data_prep.python_cpg import build_python_cpg
from src.gnn.label_mapper import LabelIndex, LabelMapper, LineLabel, NameLabel, SourceSpans


def _line_of(text, needle):
    return next(i for i, l in enumerate(SAMPLE.splitlines(), 1) if needle in l)


def test_scope_projection():
    sp = SourceSpans(SAMPLE, "s.py")
    create = _line_of(SAMPLE, "def create")
    inside = _line_of(SAMPLE, 'user["adult"] = True')
    cls = _line_of(SAMPLE, "class UserManager")
    s, e = sp.project(inside, "function")
    assert s == create and e > inside
    cs, ce = sp.project(inside, "class")
    assert cs == cls and ce > e
    hs, he = sp.project(create, "signature")
    assert hs == he == create                       # header only, not the body
    assert sp.project(inside, "statement") == (inside, inside)
    assert sp.project(create, "statement") == (create, create)   # def line -> header, not whole method
    assert sp.project(_line_of(SAMPLE, "import os"), "class") is None


def _mapper(tmp_path, index, **kw):
    return LabelMapper(tmp_path, tmp_path, tmp_path, index, **kw)


def _data():
    return CPGGraphConverter.convert_to_pyg_data(build_python_cpg(SAMPLE, "s.py"), "g", "repo/s.py")


def test_containment_labels_exclude_containers(tmp_path):
    raw = tmp_path / "s.py"
    raw.write_text(SAMPLE)
    idx = LabelIndex()
    idx.lines["repo/s.py"].append(LineLabel(_line_of(SAMPLE, "def create"), "Long Method"))
    data = _data()
    _mapper(tmp_path, idx, label_mode="containment").label_graph(data, "repo/s.py", raw, "train")
    types = data.node_types
    names = data.node_names
    pos = data.y.bool()
    k = DESIGN_SMELL_TO_IDX["Long Method"]
    create_i = next(i for i, (t, n) in enumerate(zip(types, names)) if t == "METHOD" and n == "create")
    assert pos[create_i] and data.y_smell[create_i, k]
    for i, t in enumerate(types):
        if t in ("FILE", "TYPE_DECL") or (t == "METHOD" and names[i] in ("<module>", "save", "helper")):
            assert not pos[i], (t, names[i])
    assert 0 < int(pos.sum()) < data.num_nodes


def test_graph_split_is_deterministic_and_grouped(tmp_path):
    m = _mapper(tmp_path, LabelIndex(), split_mode="graph", val_ratio=0.15, test_ratio=0.15)
    a = m.assign_split("django/db/models/base.py")
    assert a == m.assign_split("django/db/models/base.py")
    assert m.assign_split("SmellyCodeDataset/Python/SmellyAnnotated/Shop.py") == "expert"
    assert m.assign_split("django/tests/test_x.py") is None
    assert m.assign_split("django/contrib/auth/migrations/0001_initial.py") is None
    assert m.assign_split("SmellyCodeDataset/Analysis/x/SmellyAnnotated_a.py") == \
        m.assign_split("SmellyCodeDataset/Analysis/x/SmellyUnannotated_a.py")
    splits = [m.assign_split(f"repo/m{i}.py") for i in range(2000)]
    frac = {s: splits.count(s) / len(splits) for s in ("train", "val", "test")}
    assert 0.62 < frac["train"] < 0.78 and 0.10 < frac["test"] < 0.20


def test_repo_split(tmp_path):
    m = _mapper(tmp_path, LabelIndex(), split_mode="repo", test_repos=["scipy"], val_repos=["requests"])
    assert m.assign_split("scipy/a.py") == "test"
    assert m.assign_split("requests/a.py") == "val"
    assert m.assign_split("django/a.py") == "train"


def test_masks_are_exclusive(tmp_path):
    raw = tmp_path / "s.py"
    raw.write_text(SAMPLE)
    data = _data()
    _mapper(tmp_path, LabelIndex()).label_graph(data, "repo/s.py", raw, "test")
    stacked = torch.stack([data.train_mask, data.val_mask, data.test_mask, data.expert_mask]).int()
    assert int(stacked.sum(0).max()) == 1 and bool(data.test_mask.all())


def test_expert_labels_by_class_and_method(tmp_path):
    raw = tmp_path / "s.py"
    raw.write_text(SAMPLE)
    idx = LabelIndex()
    idx.expert_by_class["UserManager"].append(NameLabel("UserManager", "create", "Long Parameter List"))
    data = _data()
    st = _mapper(tmp_path, idx).label_graph(data, "SmellyCodeDataset/Python/SmellyAnnotated/s.py", raw, "expert")
    assert st["expert_labels"] == 1 and int(data.y.sum()) > 0 and bool(data.expert_mask.all())


def test_pysmell_paths_map_to_checkout_root():
    from src.gnn.label_mapper import pysmell_rel
    assert pysmell_rel("Django", "django/django/db/models/base.py") == "pysmell@django/django/db/models/base.py"
    assert pysmell_rel("matplotlib", "matplotlib/lib/matplotlib/axes.py") == "pysmell@matplotlib/lib/matplotlib/axes.py"
    assert pysmell_rel("numpy", r"numpy\setup.py") == "pysmell@numpy/setup.py"


def test_old_release_shares_split_with_current_checkout(tmp_path):
    index = LabelIndex()
    for mode, kw in (("graph", {}), ("repo", {"test_repos": ["scipy"]})):
        m = _mapper(tmp_path, index, split_mode=mode, **kw)
        for rel in ("scipy/scipy/linalg/basic.py", "django/django/db/models/base.py", "numpy/numpy/core/numeric.py"):
            assert m.assign_split(rel) == m.assign_split("pysmell@" + rel)
    assert _mapper(tmp_path, index, split_mode="repo", test_repos=["scipy"]).assign_split(
        "pysmell@scipy/scipy/linalg/basic.py") == "test"


def test_anchor_labels_mark_only_the_entity(tmp_path):
    raw = tmp_path / "s.py"
    raw.write_text(SAMPLE)
    idx = LabelIndex()
    idx.lines["repo/s.py"].append(LineLabel(_line_of(SAMPLE, 'user["adult"] = True'), "Long Method"))
    idx.lines["repo/s.py"].append(LineLabel(_line_of(SAMPLE, "class UserManager"), "Large Class"))
    data = _data()
    st = _mapper(tmp_path, idx).label_graph(data, "repo/s.py", raw, "train")   # anchor is the default
    pos = [(t, n) for t, n, p in zip(data.node_types, data.node_names, data.y.bool().tolist()) if p]
    assert sorted(pos) == [("METHOD", "create"), ("TYPE_DECL", "UserManager")]
    assert data.y_smell[:, DESIGN_SMELL_TO_IDX["Long Method"]].sum() == 1
    assert st.get("anchor_missing", 0) == 0
