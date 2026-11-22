"""Joern backend: compact export import, definition normalisation, batching, backend guard."""
import json
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.common.entities import entity_ids
from src.data_prep.cpg_extractor import Job, JoernExtractor
from src.data_prep.graph_converter import (
    META_FILE, CPGGraphConverter, def_spans, load_joern_target, normalize_joern_definitions,
    parse_graphson,
)
from src.data_prep.python_cpg import build_python_cpg


def _n(i, label, name="", line=None, end=None, code=""):
    d = {"id": i, "label": label, "NAME": name, "CODE": code}
    if line is not None:
        d["LINE_NUMBER"] = line
    if end is not None:
        d["LINE_NUMBER_END"] = end
    return d


def _pysrc2cpg_like_export():
    """The shapes pysrc2cpg produced for requests/sessions.py (see graph_converter docstring):
        1  def f(): ...            (lines 1-3, + empty TYPE_DECL f)
        5  class C:                (TYPE_DECL C spans one line; body in METHOD <body> 5-12)
        6      @staticmethod
        7      def m(): ...        (lines 7-9, + empty TYPE_DECL m)
       plus C<meta> with synthetic handlers and an unpositioned default __init__ stub."""
    nodes = [
        _n(1, "FILE", "x.py"), _n(2, "NAMESPACE_BLOCK", "<global>", 1),
        _n(3, "METHOD", "<module>", 1, 12), _n(4, "BLOCK", "", 1),
        _n(10, "METHOD", "f", 1, 4), _n(11, "BLOCK", "", 1), _n(12, "RETURN", "", 3, code="return 1"),
        _n(13, "TYPE_DECL", "f", 1, 1),
        _n(20, "TYPE_DECL", "C", 5, 5), _n(21, "METHOD", "<body>", 5, 12), _n(22, "BLOCK", "", 5),
        _n(23, "TYPE_DECL", "<body>", 5, 5),
        _n(30, "METHOD", "m", 7, 11), _n(31, "BLOCK", "", 7), _n(32, "CALL", "print", 8, code="print()"),
        _n(33, "TYPE_DECL", "m", 7, 7),
        _n(40, "TYPE_DECL", "C<meta>", 5, 5), _n(41, "METHOD", "<metaClassCallHandler>", 5, 12),
        _n(42, "METHOD", "m<metaClassAdapter>", 7, 7), _n(43, "BLOCK", "", 5),
        _n(50, "METHOD", "__init__", -1), _n(51, "METHOD_PARAMETER_IN", "self"),
    ]
    ast = [(1, 2), (2, 3), (3, 4), (3, 10), (3, 13), (10, 11), (11, 12), (3, 20), (20, 21), (20, 23),
           (21, 22), (21, 30), (21, 33), (30, 31), (31, 32), (3, 40), (40, 41), (40, 42), (41, 43),
           (20, 50), (50, 51)]
    edges = [{"out": u, "in": v, "label": "AST"} for u, v in ast]
    edges += [{"out": 32, "in": 41, "label": "REACHING_DEF"}, {"out": 10, "in": 12, "label": "CFG"},
              {"out": 1, "in": 2, "label": "SOURCE_FILE"}]
    return {"nodes": nodes, "edges": edges}


def _defs(G):
    return sorted((a["label"], a["name"], a["line_number"], a["end_line"]) for _, a in G.nodes(data=True)
                  if a["label"] in ("METHOD", "TYPE_DECL"))


def test_compact_export_parses_and_drops_negative_lines():
    G = parse_graphson(_pysrc2cpg_like_export())
    assert G.number_of_nodes() == 22
    assert all(a["line_number"] >= 1 for _, a in G.nodes(data=True))      # -1 -> inherited
    assert G.nodes["50"]["positioned"] is False and G.nodes["10"]["positioned"] is True


def test_normalisation_matches_python_definition_model():
    G = normalize_joern_definitions(parse_graphson(_pysrc2cpg_like_export()), {"7": [6, 9], "5": [5, 9]})
    assert _defs(G) == [("METHOD", "<module>", 1, 12), ("METHOD", "f", 1, 3), ("METHOD", "m", 6, 9),
                        ("TYPE_DECL", "C", 5, 9)]
    # without source spans: the last line of the definition's own code
    G2 = normalize_joern_definitions(parse_graphson(_pysrc2cpg_like_export()))
    assert ("TYPE_DECL", "C", 5, 8) in _defs(G2) and ("METHOD", "m", 7, 8) in _defs(G2)
    # <body> folded into the class, <meta> subtree and the unpositioned stub removed
    assert G.has_edge("20", "30") and not any(n in G for n in ("21", "23", "40", "41", "42", "43", "50", "51"))
    assert all("positioned" not in a for _, a in G.nodes(data=True))
    # entity view: the call inside m belongs to m, m's definition to itself, nothing to the stubs
    ids = list(G.nodes())
    a = [G.nodes[n] for n in ids]
    ent = entity_ids([x["label"] for x in a], [x["name"] for x in a],
                     np.array([x["line_number"] for x in a]), np.array([x["end_line"] for x in a]))
    owner = {ids[i]: (ids[e] if e >= 0 else None) for i, e in enumerate(ent)}
    assert owner["32"] == "30" and owner["30"] == "30" and owner["12"] == "10"


def test_def_spans_and_python2():
    src = "@a\n@b(1)\ndef f():\n    pass\n\nclass C:\n    @property\n    def p(self):\n        return (1,\n                2)\n"
    assert def_spans(src) == {"3": [1, 4], "6": [6, 10], "8": [7, 10]}
    assert def_spans('print "py2"\n') is None


def test_make_batches_groups_by_repo_and_line_budget(tmp_path):
    jobs = []
    for repo, sizes in {"a": [50, 50, 50], "b": [500, 10]}.items():
        for k, n in enumerate(sizes):
            p = tmp_path / f"{repo}{k}.py"
            p.write_text("x = 1\n" * n)
            jobs.append(Job(p, f"{repo}/m{k}.py", tmp_path / "out" / f"{repo}{k}"))
    batches = JoernExtractor.make_batches(jobs, batch_lines=120, batch_files=10)
    assert sorted(sorted(j.rel for j in b) for b in batches) == [
        ["a/m0.py", "a/m1.py"], ["a/m2.py"], ["b/m0.py"], ["b/m1.py"]]
    assert {j.rel.split("/")[0] for b in batches for j in b if len(b) > 1} == {"a"}
    assert sum(j.lines for j in batches[0]) == 500                      # largest batch first


def test_converter_refuses_to_mix_backends(tmp_path):
    out = tmp_path / "processed"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({"backend": "python", "graphs": [], "skipped": []}))
    with pytest.raises(SystemExit, match="holds 'python' graphs"):
        CPGGraphConverter(backend="joern").process_all(tmp_path / "cpg_json", out)


def test_python2_export_is_skipped_like_python_backend(tmp_path):
    target = tmp_path / "cpg_json" / "r" / "r__old"
    target.mkdir(parents=True)
    (target / "export.json").write_text(json.dumps(_pysrc2cpg_like_export()))
    (target / META_FILE).write_text(json.dumps({"source": "r/old.py", "backend": "joern",
                                                "python3_parsable": False, "def_starts": {}}))
    stats = CPGGraphConverter(backend="joern").process_all(tmp_path / "cpg_json", tmp_path / "processed")
    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text())
    assert stats.get("converted", 0) == 0 and manifest["skipped"][0]["source_file"] == "r/old.py"


def test_joern_parse_failure_is_skipped_not_a_one_node_graph(tmp_path):
    target = tmp_path / "cpg_json" / "r" / "r__broken"
    target.mkdir(parents=True)
    (target / "export.json").write_text(json.dumps({"nodes": [_n(1, "FILE", "r/broken.py")], "edges": []}))
    (target / META_FILE).write_text(json.dumps({"source": "r/broken.py", "backend": "joern",
                                                "python3_parsable": True, "def_spans": {}}))
    with pytest.raises(ValueError, match="parse failure"):
        load_joern_target(target)
    stats = CPGGraphConverter(backend="joern").process_all(tmp_path / "cpg_json", tmp_path / "processed")
    assert stats.get("converted", 0) == 0 and stats["skipped"] == 1


@pytest.mark.skipif(not JoernExtractor().available, reason="Joern CLI not installed")
def test_real_joern_definitions_match_python_backend(tmp_path):
    src = textwrap.dedent('''
        import functools

        def helper(a, b):
            return a + b

        class Shape:
            """A shape."""
            sides = 0

            def __init__(self, name):
                self.name = name

            @property
            def label(self):
                return self.name.upper()

            @functools.lru_cache(maxsize=None)
            def area(self, scale):
                if scale > 1:
                    return helper(scale, 2)
                return 0

        class Square(Shape):
            pass
    ''').lstrip()
    f = tmp_path / "shapes.py"
    f.write_text(src)
    ex = JoernExtractor(tmp_dir=tmp_path)
    assert ex.parse_and_export(f, tmp_path / "cpg", "pkg/shapes.py")
    G, rel = load_joern_target(tmp_path / "cpg")
    assert rel == "pkg/shapes.py"
    P = build_python_cpg(src, "shapes.py")
    starts = lambda H: sorted((a["label"], a["name"], a["line_number"], a["end_line"])  # noqa: E731
                              for _, a in H.nodes(data=True)
                              if a["label"] in ("METHOD", "TYPE_DECL") and a["name"] != "<module>")
    assert starts(G) == starts(P)
    rels = {r for *_, d in G.edges(data=True) for r in d.get("labels", [d.get("label")])}
    assert {"AST", "CFG", "REACHING_DEF", "CDG", "ARGUMENT"} <= rels
    shutil.rmtree(tmp_path / "cpg")
