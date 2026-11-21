#!/usr/bin/env python3
"""
Nodus - single source of truth for the graph schema (src/common/cpg_schema.py).

Every stage (Joern GraphSON import, the Python-native CPG builder, the PyG converter,
the embedder, the GNN, the compression engine and the API) imports its node/edge
vocabulary and its structural feature layout from here, so training-time and
inference-time graphs can never silently drift apart.

Node vocabulary  : Joern CPG node labels (subset that carries program semantics).
Edge vocabulary  : the semantic CPG relations. Joern bookkeeping relations
                   (EVAL_TYPE, CONTAINS, DOMINATE, POST_DOMINATE, SOURCE_FILE, BINDS,
                   INHERITS_FROM, PARAMETER_LINK, ...) are dropped at import time.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import networkx as nx

FEATURE_SCHEMA_VERSION = 2

# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------
CPG_NODE_TYPES: List[str] = [
    "FILE",
    "NAMESPACE_BLOCK",
    "TYPE_DECL",
    "MEMBER",
    "METHOD",
    "METHOD_PARAMETER_IN",
    "METHOD_RETURN",
    "METHOD_REF",
    "TYPE_REF",
    "BLOCK",
    "CONTROL_STRUCTURE",
    "JUMP_TARGET",
    "RETURN",
    "CALL",
    "IDENTIFIER",
    "FIELD_IDENTIFIER",
    "LITERAL",
    "LOCAL",
    "MODIFIER",
    "UNKNOWN",
]
NODE_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(CPG_NODE_TYPES)}
NUM_NODE_TYPES = len(CPG_NODE_TYPES)

# Joern labels that are pure type-system / bookkeeping and are dropped on import.
DROPPED_NODE_LABELS = {
    "META_DATA", "NAMESPACE", "TYPE", "BINDING", "METHOD_PARAMETER_OUT",
    "TYPE_PARAMETER", "TYPE_ARGUMENT", "CONFIG_FILE", "TAG", "TAG_NODE_PAIR",
    "COMMENT", "ANNOTATION", "ANNOTATION_LITERAL", "ANNOTATION_PARAMETER",
    "ANNOTATION_PARAMETER_ASSIGN", "ARRAY_INITIALIZER", "FINDING", "KEY_VALUE_PAIR",
    "LOCATION", "IMPORT", "DEPENDENCY",
}

# Legacy alias produced by the Phase-1 AST fallback.
NODE_LABEL_ALIASES = {"PARAM": "METHOD_PARAMETER_IN"}


def canonical_node_label(label: str) -> str:
    lbl = str(label or "UNKNOWN").upper()
    lbl = NODE_LABEL_ALIASES.get(lbl, lbl)
    return lbl if lbl in NODE_TYPE_TO_IDX else "UNKNOWN"


# ---------------------------------------------------------------------------
# Edge types
# ---------------------------------------------------------------------------
CPG_EDGE_TYPES: Dict[str, int] = {
    "AST": 0,
    "CFG": 1,
    "CDG": 2,
    "REACHING_DEF": 3,
    "ARGUMENT": 4,
    "CALL": 5,
    "REF": 6,
    "RECEIVER": 7,
    "CONDITION": 8,
    "OTHER": 9,
}
EDGE_TYPE_NAMES: Dict[int, str] = {v: k for k, v in CPG_EDGE_TYPES.items()}
NUM_EDGE_TYPES = len(CPG_EDGE_TYPES)

EDGE_LABEL_ALIASES = {"DDG": "REACHING_DEF", "DFG": "REACHING_DEF"}
# Joern relations that add size but no program semantics for smell detection.
DROPPED_EDGE_LABELS = {
    "EVAL_TYPE", "CONTAINS", "DOMINATE", "POST_DOMINATE", "SOURCE_FILE", "BINDS",
    "BINDS_TO", "INHERITS_FROM", "PARAMETER_LINK", "ALIAS_OF", "TAGGED_BY",
    "IMPORTS", "IS_CALL_FOR_IMPORT", "CAPTURE", "CAPTURED_BY", "POINTS_TO",
}


def canonical_edge_label(label: str) -> Optional[str]:
    """Returns the canonical edge label, or None when the relation should be dropped."""
    lbl = str(label or "OTHER").upper()
    lbl = EDGE_LABEL_ALIASES.get(lbl, lbl)
    if lbl in DROPPED_EDGE_LABELS:
        return None
    return lbl if lbl in CPG_EDGE_TYPES else "OTHER"


def edge_type_index(label: str) -> int:
    lbl = canonical_edge_label(label) or "OTHER"
    return CPG_EDGE_TYPES[lbl]


# Relations that win the display slot ("label") when one node pair carries several.
_EDGE_DISPLAY_PRIORITY = ["CALL", "REACHING_DEF", "CDG", "CFG", "RECEIVER", "ARGUMENT",
                          "CONDITION", "REF", "OTHER", "AST"]


def add_cpg_edge(G: nx.DiGraph, u: str, v: str, label: str) -> None:
    """
    Adds a typed edge to a DiGraph without losing parallel relations.

    A CPG frequently has several relations between the same node pair (e.g. AST *and*
    ARGUMENT from a call to its argument). nx.DiGraph keeps one edge per pair, so all
    relations are stored in the ``labels`` list and ``label`` holds the most informative
    one for display. ``edge_relations()`` is the canonical way to read them back.
    """
    lbl = canonical_edge_label(label)
    if lbl is None or u == v:
        return
    if G.has_edge(u, v):
        data = G.edges[u, v]
        labels = data.setdefault("labels", [data.get("label", "AST")])
        if lbl not in labels:
            labels.append(lbl)
            data["label"] = min(labels, key=_EDGE_DISPLAY_PRIORITY.index)
    else:
        G.add_edge(u, v, label=lbl, labels=[lbl])


def edge_relations(data: dict) -> List[str]:
    """All canonical relations stored on one DiGraph edge (handles legacy single-label edges)."""
    labels = data.get("labels")
    if labels:
        return list(labels)
    lbl = canonical_edge_label(data.get("label", "AST"))
    return [lbl] if lbl else []


# ---------------------------------------------------------------------------
# Structural node features (schema v2)
# ---------------------------------------------------------------------------
# [0 : NUM_NODE_TYPES]   one-hot node type
# +0  AST depth / 32                       (nesting; capped)
# +1  log1p(len(code)) / 8                 (size of the expression)
# +2  log1p(lines spanned) / 8             (METHOD / TYPE_DECL size -> Long Method, Large Class)
# +3  log1p(in-degree) / 8
# +4  log1p(out-degree) / 8
# +5  log1p(AST children) / 8              (fan-out of a declaration: #params, #methods ...)
# Absolute line numbers are deliberately NOT a feature: labels are projected from line
# intervals, so a raw line feature lets a model memorise positions instead of structure.
NUM_NUMERIC_FEATURES = 6
STRUCT_DIM = NUM_NODE_TYPES + NUM_NUMERIC_FEATURES


def _log_scaled(v: float) -> float:
    return math.log1p(max(0.0, float(v))) / 8.0


def ast_depths(G: nx.DiGraph) -> Dict[str, int]:
    """Depth of every node in the AST forest (AST edges only); non-AST nodes get 0."""
    children: Dict[str, List[str]] = {}
    has_parent = set()
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            children.setdefault(u, []).append(v)
            has_parent.add(v)
    depth: Dict[str, int] = {}
    roots = [n for n in G.nodes if n not in has_parent]
    stack = [(r, 0) for r in roots]
    while stack:
        n, d = stack.pop()
        if n in depth:
            continue
        depth[n] = d
        for c in children.get(n, ()):
            if c not in depth:
                stack.append((c, d + 1))
    return depth


def structural_features(G: nx.DiGraph, node_list: List[str]) -> List[List[float]]:
    """Row-major structural feature matrix (len(node_list) x STRUCT_DIM)."""
    depth = ast_depths(G)
    ast_children: Dict[str, int] = {}
    for u, _, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            ast_children[u] = ast_children.get(u, 0) + 1

    rows: List[List[float]] = []
    for nid in node_list:
        a = G.nodes[nid]
        row = [0.0] * STRUCT_DIM
        row[NODE_TYPE_TO_IDX[canonical_node_label(a.get("label"))]] = 1.0
        line = int(a.get("line_number") or 0)
        end = int(a.get("end_line") or line or 0)
        base = NUM_NODE_TYPES
        row[base + 0] = min(depth.get(nid, 0), 32) / 32.0
        row[base + 1] = _log_scaled(len(str(a.get("code", ""))))
        row[base + 2] = _log_scaled(max(1, end - line + 1) if line else 1)
        row[base + 3] = _log_scaled(G.in_degree(nid))
        row[base + 4] = _log_scaled(G.out_degree(nid))
        row[base + 5] = _log_scaled(ast_children.get(nid, 0))
        rows.append(row)
    return rows


def node_text(node_type: str, code: str) -> str:
    """Text fed to the TF-IDF/SVD embedder. Used identically at training and inference."""
    return f"__{str(node_type).lower()}__ {'' if code is None else str(code)}"
