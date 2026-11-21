import json

import torch

from conftest import SAMPLE
from src.common.cpg_schema import CPG_EDGE_TYPES, STRUCT_DIM, edge_relations
from src.data_prep.graph_converter import CPGGraphConverter, parse_graphson, slug_for
from src.data_prep.python_cpg import build_python_cpg


def _v(i, label, **props):
    return {"id": {"@type": "g:Int64", "@value": i}, "label": label, "@type": "g:Vertex",
            "properties": {k: {"id": {"@value": 0}, "@value": {"@type": "g:List", "@value": [v]},
                               "@type": "g:VertexProperty"} for k, v in props.items()}}


def _e(i, label, out, inn):
    return {"id": {"@value": i}, "label": label, "outV": {"@value": out}, "inV": {"@value": inn},
            "properties": {}, "@type": "g:Edge"}


def test_graphson_import_drops_bookkeeping_and_externals():
    data = {"@type": "tinker:graph", "@value": {
        "vertices": [
            _v(1, "METHOD", NAME="f", CODE="def f(a)", LINE_NUMBER=1, LINE_NUMBER_END=3, IS_EXTERNAL=False),
            _v(2, "METHOD_PARAMETER_IN", NAME="a", CODE="a", LINE_NUMBER=1),
            _v(3, "BLOCK", CODE="<empty>"),                       # no line -> inherits from AST parent
            _v(4, "META_DATA", LANGUAGE="PYTHONSRC"),             # dropped
            _v(5, "METHOD", NAME="print", IS_EXTERNAL=True),      # external stub -> dropped
            _v(6, "CALL", NAME="print", CODE="print(a)", LINE_NUMBER=2),
        ],
        "edges": [
            _e(10, "AST", 1, 2), _e(11, "AST", 1, 3), _e(12, "AST", 3, 6), _e(13, "CFG", 1, 6),
            _e(14, "EVAL_TYPE", 6, 4), _e(15, "CALL", 6, 5), _e(16, "REACHING_DEF", 2, 6), _e(17, "ARGUMENT", 6, 2),
        ]}}
    G = parse_graphson(data)
    assert set(G.nodes) == {"1", "2", "3", "6"}
    assert G.nodes["3"]["line_number"] == 1
    assert G.nodes["1"]["end_line"] == 3
    rels = {r for _, _, d in G.edges(data=True) for r in edge_relations(d)}
    assert rels == {"AST", "CFG", "REACHING_DEF", "ARGUMENT"}


def test_parallel_relations_survive_conversion():
    G = build_python_cpg(SAMPLE, "s.py")
    n_rel = sum(len(edge_relations(d)) for _, _, d in G.edges(data=True))
    data = CPGGraphConverter.convert_to_pyg_data(G, "g", "repo/s.py")
    assert data.edge_index.size(1) == n_rel > G.number_of_edges()   # AST+ARGUMENT pairs kept separately
    assert data.x.shape == (G.number_of_nodes(), STRUCT_DIM)
    assert data.node_ids == list(G.nodes())
    assert data.backend == "python" and data.feature_schema == 2
    assert int(data.edge_attr.max()) < len(CPG_EDGE_TYPES)
    assert torch.isfinite(data.x).all()


def test_slug_is_collision_free():
    assert slug_for("a_b/c.py") != slug_for("a/b_c.py")
    assert slug_for("django/db/models/base.py") == "django__db__models__base"


def test_process_all_python_backend(tmp_path):
    raw = tmp_path / "raw" / "repo"
    raw.mkdir(parents=True)
    (raw / "good.py").write_text(SAMPLE)
    (raw / "bad.py").write_text("def x(:\n")
    (raw / "__pycache__").mkdir()
    (raw / "__pycache__" / "junk.py").write_text("x = 1\n")
    conv = CPGGraphConverter(raw_dir=tmp_path / "raw", backend="python")
    stats = conv.process_all(tmp_path / "cpg", tmp_path / "processed")
    assert stats["converted"] == 1 and stats["skipped"] == 1
    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text())
    assert manifest["graphs"][0]["source_file"] == "repo/good.py"
    assert manifest["skipped"][0]["source_file"] == "repo/bad.py"
    d = torch.load(tmp_path / "processed" / "repo__good.pt", weights_only=False)
    assert d.source_file == "repo/good.py"
