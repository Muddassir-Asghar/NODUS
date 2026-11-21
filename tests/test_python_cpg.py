from collections import Counter

import pytest

from conftest import SAMPLE
from src.common.cpg_schema import CPG_NODE_TYPES, edge_relations
from src.data_prep.python_cpg import build_python_cpg


def _by(G, label, name=None):
    return [n for n, a in G.nodes(data=True) if a["label"] == label and (name is None or a["name"] == name)]


def _has(G, u, v, rel):
    return G.has_edge(u, v) and rel in edge_relations(G.edges[u, v])


@pytest.fixture(scope="module")
def G():
    return build_python_cpg(SAMPLE, "sample.py")


def test_only_schema_node_labels(G):
    assert {a["label"] for _, a in G.nodes(data=True)} <= set(CPG_NODE_TYPES)


def test_all_semantic_edge_kinds_present(G):
    rels = Counter(r for _, _, d in G.edges(data=True) for r in edge_relations(d))
    for rel in ("AST", "CFG", "CDG", "REACHING_DEF", "ARGUMENT", "CALL", "REF", "RECEIVER", "CONDITION"):
        assert rels[rel] > 0, rel


def test_declarations(G):
    assert _by(G, "TYPE_DECL", "UserManager")
    names = {G.nodes[n]["name"] for n in _by(G, "METHOD")}
    assert {"<module>", "__init__", "create", "save", "helper", "main"} <= names
    create = _by(G, "METHOD", "create")[0]
    params = [c for c in G.successors(create) if G.nodes[c]["label"] == "METHOD_PARAMETER_IN"]
    assert len(params) == 7  # self + 6


def test_method_spans_cover_body(G):
    create = G.nodes[_by(G, "METHOD", "create")[0]]
    assert create["end_line"] - create["line_number"] >= 10


def test_call_edges_resolve_definitions(G):
    save_def = _by(G, "METHOD", "save")[0]
    helper_def = _by(G, "METHOD", "helper")[0]
    init_def = _by(G, "METHOD", "__init__")[0]
    save_call = [n for n in _by(G, "CALL", "save")]
    helper_call = _by(G, "CALL", "helper")
    ctor_call = _by(G, "CALL", "UserManager")
    assert any(_has(G, c, save_def, "CALL") for c in save_call)          # self.save(...)
    assert any(_has(G, c, helper_def, "CALL") for c in helper_call)      # module function
    assert any(_has(G, c, init_def, "CALL") for c in ctor_call)          # constructor -> __init__


def test_reaching_definitions_respect_kills(G):
    # helper: y = x + 1 ; y = y * 2 ; return y  -> return uses only the 2nd definition
    helper = _by(G, "METHOD", "helper")[0]
    lines = sorted({G.nodes[n]["line_number"] for n in _by(G, "IDENTIFIER", "y")})
    first_def_line, second_def_line, ret_line = lines[0], lines[1], lines[-1]
    defs_reaching_return = {
        G.nodes[u]["line_number"]
        for u, v, d in G.edges(data=True)
        if "REACHING_DEF" in edge_relations(d) and G.nodes[v]["name"] == "y"
        and G.nodes[v]["line_number"] == ret_line
    }
    assert defs_reaching_return == {second_def_line}
    assert first_def_line in {G.nodes[u]["line_number"] for u, v, d in G.edges(data=True)
                              if "REACHING_DEF" in edge_relations(d) and G.nodes[v]["name"] == "y"}
    assert helper


def test_branches_and_loops_in_cfg(G):
    ifs = [n for n in _by(G, "CONTROL_STRUCTURE") if G.nodes[n]["name"] == "if"]
    loops = [n for n in _by(G, "CONTROL_STRUCTURE") if G.nodes[n]["name"] == "for"]
    assert ifs and loops
    # if/else -> two CFG successors
    assert any(sum(1 for s in G.successors(i) if _has(G, i, s, "CFG")) >= 2 for i in ifs)
    # loop back edge: some CFG predecessor of the loop header lies inside the loop body
    loop = loops[0]
    start = G.nodes[loop]["line_number"]
    assert any(_has(G, p, loop, "CFG") and G.nodes[p]["line_number"] > start for p in G.predecessors(loop))


def test_ref_points_to_declaration(G):
    refs = [(u, v) for u, v, d in G.edges(data=True) if "REF" in edge_relations(d)]
    assert refs
    assert all(G.nodes[v]["label"] in ("LOCAL", "METHOD_PARAMETER_IN") for _, v in refs)


def test_syntax_error_raises():
    with pytest.raises(SyntaxError):
        build_python_cpg("def broken(:\n  pass", "x.py")


def test_modern_syntax_does_not_crash():
    src = (
        "async def f(xs):\n"
        "    async with ctx() as c:\n"
        "        async for x in xs:\n"
        "            if (n := len(x)) > 2:\n"
        "                yield [y async for y in x]\n"
        "    match c:\n"
        "        case {'a': 1}:\n"
        "            pass\n"
        "        case _:\n"
        "            raise ValueError(f'{c!r}')\n"
        "    try:\n"
        "        pass\n"
        "    except* OSError:\n"
        "        pass\n"
    )
    G = build_python_cpg(src, "modern.py")
    assert G.number_of_nodes() > 20


def test_deep_expression_recursion():
    src = "x = " + " + ".join(["1"] * 3000) + "\n"
    assert build_python_cpg(src, "deep.py").number_of_nodes() > 3000
