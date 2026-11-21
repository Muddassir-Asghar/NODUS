#!/usr/bin/env python3
"""
Nodus - frozen Phase-4 (feature schema v1) graph featurizer (src/data_prep/legacy_v1.py).

The Phase-4 checkpoint (best_model.pth, epoch 50) was trained on graphs produced by the
old ``parse_raw_python_ast`` fallback (AST + sibling "CFG" edges, 19 node types, 24 raw
structural features). This module reproduces that featurisation *exactly* so the API can
keep serving an old checkpoint correctly until the model is retrained on schema-v2 graphs.
Do not use it for new corpora.
"""

from __future__ import annotations

import ast
from typing import List, Optional, Tuple

import networkx as nx
import torch

V1_NODE_TYPES = ["METHOD", "METHOD_PARAMETER_IN", "METHOD_RETURN", "PARAM", "BLOCK", "CALL",
                 "IDENTIFIER", "LITERAL", "TYPE_REF", "RETURN", "CONTROL_STRUCTURE", "LOCAL",
                 "MEMBER", "MODIFIER", "TYPE_DECL", "FIELD_IDENTIFIER", "FILE", "NAMESPACE_BLOCK",
                 "UNKNOWN"]
V1_TYPE_IDX = {t: i for i, t in enumerate(V1_NODE_TYPES)}
V1_EDGE_TYPES = {"AST": 0, "CFG": 1}


def build_legacy_graph(source: str, filename: str = "snippet.py") -> nx.DiGraph:
    """Phase-4 AST fallback graph. Raises SyntaxError on invalid code."""
    tree = ast.parse(source, filename=filename)
    G = nx.DiGraph()
    counter = 0

    def add(node: ast.AST, parent: Optional[str]) -> str:
        nonlocal counter
        counter += 1
        nid = str(counter)
        cls = node.__class__.__name__
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            label, name, code = "METHOD", node.name, f"def {node.name}(...)"
        elif isinstance(node, ast.ClassDef):
            label, name, code = "TYPE_DECL", node.name, f"class {node.name}"
        elif isinstance(node, ast.Call):
            label = "CALL"
            name = getattr(node.func, "id", getattr(node.func, "attr", "call"))
            code = name
        elif isinstance(node, ast.Name):
            label, name, code = "IDENTIFIER", node.id, node.id
        elif isinstance(node, ast.Constant):
            label = "LITERAL"
            name = code = str(node.value)[:40]
        elif isinstance(node, ast.Return):
            label, name, code = "RETURN", "return", "return"
        elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
            label, name, code = "CONTROL_STRUCTURE", cls.lower(), cls
        elif isinstance(node, (ast.arg, ast.arguments)):
            label = "PARAM"
            name = code = getattr(node, "arg", "param")
        elif isinstance(node, ast.Module):
            label, name, code = "FILE", filename, filename
        else:
            label, name, code = "BLOCK", cls, cls
        line = getattr(node, "lineno", 1)
        G.add_node(nid, label=label, code=code, name=name, line_number=line,
                   end_line=getattr(node, "end_lineno", line) or line)
        if parent is not None:
            G.add_edge(parent, nid, label="AST", labels=["AST"])
        kids = [add(c, nid) for c in ast.iter_child_nodes(node)]
        if hasattr(node, "body") and isinstance(node.body, list) and len(kids) > 1:
            for a, b in zip(kids, kids[1:]):
                G.add_edge(a, b, label="CFG", labels=["CFG"])
        return nid

    add(tree, None)
    return G


def legacy_tensors(G: nx.DiGraph) -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
    """(node_ids, x_struct [N,24] log1p-scaled, edge_index, edge_attr, node_types, node_codes)."""
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    x = torch.zeros((len(nodes), len(V1_NODE_TYPES) + 5), dtype=torch.float32)
    types, codes = [], []
    base = len(V1_NODE_TYPES)
    for i, n in enumerate(nodes):
        a = G.nodes[n]
        lbl = str(a.get("label", "UNKNOWN")).upper()
        x[i, V1_TYPE_IDX.get(lbl, V1_TYPE_IDX["UNKNOWN"])] = 1.0
        x[i, base + 0] = min(float(a.get("line_number", 1)) / 1000.0, 10.0)
        x[i, base + 1] = min(float(len(str(a.get("code", "")))) / 100.0, 10.0)
        x[i, base + 2] = float(G.in_degree(n))
        x[i, base + 3] = float(G.out_degree(n))
        x[i, base + 4] = float(G.degree(n))
        types.append(lbl)
        codes.append(str(a.get("code", "")))
    x[:, base + 2: base + 5] = torch.log1p(x[:, base + 2: base + 5])
    src, dst, et = [], [], []
    for u, v, d in G.edges(data=True):
        src.append(idx[u])
        dst.append(idx[v])
        et.append(V1_EDGE_TYPES.get(d.get("label", "AST"), 0))
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(et, dtype=torch.long) if et else torch.empty((0,), dtype=torch.long)
    return nodes, x, edge_index, edge_attr, types, codes
