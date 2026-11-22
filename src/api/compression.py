#!/usr/bin/env python3
"""
Nodus - Context Compression Engine (src/api/compression.py).

Turns a full CPG plus GNN smell scores into a compact, smell-centred structural context
for the LLM:

  1. Seeds      - flagged nodes ranked by smell probability (structural declarations first).
  2. Region     - the k-hop neighbourhood of the seeds (undirected, with hop distances)
                  plus the *enclosing* method / class of every seed and their parameters.
                  (Phase 4 added every CALL/PARAM of the whole file as an "anchor", which
                  on large files crowded the smell neighbourhood out of the budget.)
  3. Pruning    - token leaves (IDENTIFIER, LITERAL, LOCAL, ...) and structural filler
                  (BLOCK, METHOD_RETURN) are dropped unless flagged; the remainder is ranked
                  by (flagged, probability, hop distance, declaration weight) and cut to the
                  node budget. Seeds always survive.
  4. Edges      - induced edges among retained nodes, semantic relations (CALL,
                  REACHING_DEF, CDG, CFG, ...) before AST, capped at 2 x budget.
  5. Outline    - a separate, cheap class -> method map of the whole file (names + line
                  spans) so the LLM keeps the architectural overview without spending the
                  node budget on it.

Output: (schema dict, YAML/JSON string). Schema keys used by the dashboard
(summary, retained_nodes, dependency_graph_edges, structural_hierarchy) are stable.
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import networkx as nx
import yaml

from src.common.cpg_schema import EDGE_TYPE_NAMES, add_cpg_edge, edge_relations

logger = logging.getLogger("nodus.compression")

PRUNABLE_LEAF_LABELS: Set[str] = {"IDENTIFIER", "LITERAL", "LOCAL", "MODIFIER", "FIELD_IDENTIFIER",
                                  "COMMENT", "TYPE_REF", "JUMP_TARGET"}
FILLER_LABELS: Set[str] = {"BLOCK", "METHOD_RETURN", "FILE", "NAMESPACE_BLOCK", "UNKNOWN"}
STRUCTURAL_ANCHOR_LABELS: Set[str] = {"TYPE_DECL", "METHOD", "METHOD_PARAMETER_IN", "RETURN",
                                      "CONTROL_STRUCTURE", "CALL", "MEMBER"}
_LABEL_WEIGHT = {"TYPE_DECL": 60, "METHOD": 55, "METHOD_PARAMETER_IN": 40, "MEMBER": 35,
                 "CONTROL_STRUCTURE": 35, "CALL": 30, "RETURN": 25}
_EDGE_PRIORITY = ["CALL", "REACHING_DEF", "CDG", "CFG", "RECEIVER", "ARGUMENT", "CONDITION",
                  "REF", "OTHER", "AST"]
MAX_SEEDS = 20


def adaptive_budget(num_nodes: int, base: int = 35, cap: int = 90) -> int:
    """Budget grows slowly with file size: 35 nodes up to ~230-node files, at most 90."""
    return int(min(cap, max(base, round(0.15 * num_nodes))))


def _label(G: nx.DiGraph, n: str) -> str:
    return str(G.nodes[n].get("label", "UNKNOWN")).upper()


def _line(G: nx.DiGraph, n: str) -> int:
    v = G.nodes[n].get("line_number")
    try:
        return int(v) if v is not None else 0
    except (TypeError, ValueError):
        return 0


def _ensure_networkx_graph(graph: Any) -> nx.DiGraph:
    if isinstance(graph, nx.DiGraph):
        return graph
    try:  # PyG Data produced by graph_converter.convert_to_pyg_data
        from torch_geometric.data import Data
    except ImportError:  # pragma: no cover
        Data = None  # type: ignore
    if Data is not None and isinstance(graph, Data):
        n = int(graph.num_nodes)
        ids = list(getattr(graph, "node_ids", [str(i) for i in range(n)]))
        types = list(getattr(graph, "node_types", ["UNKNOWN"] * n))
        codes = list(getattr(graph, "node_codes", [""] * n))
        names = list(getattr(graph, "node_names", [""] * n))
        lines = graph.line_numbers.tolist() if getattr(graph, "line_numbers", None) is not None else [1] * n
        G = nx.DiGraph()
        for i in range(n):
            G.add_node(ids[i], label=types[i], code=codes[i], name=names[i], line_number=lines[i])
        ei, et = graph.edge_index.tolist(), graph.edge_attr.tolist()
        for (u, v), t in zip(zip(ei[0], ei[1]), et):
            add_cpg_edge(G, ids[u], ids[v], EDGE_TYPE_NAMES.get(int(t), "OTHER"))
        return G
    raise TypeError(f"Unsupported graph type: {type(graph)}")


def extract_khop_subgraph(G: nx.DiGraph, seed_nodes: Iterable[str], k: int = 2) -> Dict[str, int]:
    """Undirected BFS from the seeds; returns {node: hop distance <= k}."""
    dist: Dict[str, int] = {}
    q: deque = deque()
    for s in seed_nodes:
        if s in G and s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        if dist[u] >= k:
            continue
        for v in list(G.successors(u)) + list(G.predecessors(u)):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _ast_parent_map(G: nx.DiGraph) -> Dict[str, str]:
    parent: Dict[str, str] = {}
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            parent.setdefault(v, u)
    return parent


def enclosing_scopes(G: nx.DiGraph, nodes: Iterable[str], parent: Dict[str, str]) -> Set[str]:
    """Nearest enclosing METHOD and TYPE_DECL (ancestors via AST) of each node + their params."""
    out: Set[str] = set()
    for n in nodes:
        cur, found_m, found_t, guard = n, False, False, 0
        while cur is not None and guard < 512 and not (found_m and found_t):
            lbl = _label(G, cur)
            name = str(G.nodes[cur].get("name", ""))
            if lbl == "METHOD" and name != "<module>" and not found_m:
                out.add(cur)
                found_m = True
            elif lbl == "TYPE_DECL" and not found_t:
                out.add(cur)
                found_t = True
            cur = parent.get(cur)
            guard += 1
    for m in list(out):
        if _label(G, m) == "METHOD":
            out.update(c for c in G.successors(m) if _label(G, c) == "METHOD_PARAMETER_IN")
    return out


def file_outline(G: nx.DiGraph, parent: Dict[str, str], flagged: Set[str]) -> Dict[str, Any]:
    classes: Dict[str, Dict[str, Any]] = {}
    functions: List[Dict[str, Any]] = []

    def owner_class(n: str) -> Optional[str]:
        cur, guard = parent.get(n), 0
        while cur is not None and guard < 512:
            if _label(G, cur) == "TYPE_DECL":
                return cur
            if _label(G, cur) == "METHOD" and G.nodes[cur].get("name") != "<module>":
                return None
            cur, guard = parent.get(cur), guard + 1
        return None

    for n, a in G.nodes(data=True):
        lbl = str(a.get("label", "")).upper()
        if lbl == "TYPE_DECL":
            classes.setdefault(n, {"class_name": a.get("name", ""), "line": _line(G, n),
                                   "end_line": a.get("end_line", _line(G, n)),
                                   "flagged": n in flagged, "methods": []})
    for n, a in G.nodes(data=True):
        if str(a.get("label", "")).upper() != "METHOD" or a.get("name") in ("<module>", "<lambda>"):
            continue
        entry = {"name": a.get("name", ""), "line": _line(G, n), "end_line": a.get("end_line", _line(G, n)),
                 "flagged": n in flagged}
        cls = owner_class(n)
        if cls is not None and cls in classes:
            classes[cls]["methods"].append(entry)
        else:
            functions.append(entry)
    cls_list = sorted(classes.values(), key=lambda c: c["line"])
    for c in cls_list:
        c["methods"].sort(key=lambda m: m["line"])
    return {"classes": cls_list, "functions": sorted(functions, key=lambda f: f["line"])}


def compress_cpg(
    graph: Union[nx.DiGraph, Any],
    flagged_node_ids: Sequence[Union[int, str]],
    k_hop: int = 2,
    output_format: str = "yaml",
    max_budget: Optional[int] = 35,
    node_scores: Optional[Dict[str, float]] = None,
    node_smell_types: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Any], str]:
    """
    Compresses ``graph`` around ``flagged_node_ids``.

    node_scores       optional {node_id: P(smelly)} from the GNN (ranking signal)
    node_smell_types  optional {node_id: [smell type, ...]} from the GNN type head
    max_budget        node budget; None = adaptive_budget(|V|)
    """
    if output_format.lower() not in ("yaml", "json"):
        raise ValueError("output_format must be 'yaml' or 'json'")
    G = _ensure_networkx_graph(graph)
    scores = {str(k): float(v) for k, v in (node_scores or {}).items()}
    flagged = {str(f) for f in flagged_node_ids if str(f) in G}
    budget = adaptive_budget(G.number_of_nodes()) if max_budget is None else int(max_budget)
    parent = _ast_parent_map(G)

    # 1. seeds -----------------------------------------------------------------------
    def seed_key(n: str) -> Tuple[int, float, int]:
        return (1 if _label(G, n) in STRUCTURAL_ANCHOR_LABELS else 0, scores.get(n, 0.0), G.degree(n))

    seeds = sorted(flagged, key=seed_key, reverse=True)[:MAX_SEEDS]

    # 2. region -------------------------------------------------------------------------
    dist = extract_khop_subgraph(G, seeds, k=k_hop) if seeds else {}
    scopes = enclosing_scopes(G, seeds, parent) if seeds else set()
    if not seeds:  # nothing flagged: describe the file's declarations only
        scopes = {n for n in G if _label(G, n) in {"TYPE_DECL", "METHOD", "METHOD_PARAMETER_IN"}
                  and G.nodes[n].get("name") != "<module>"}
    candidates = set(dist) | scopes

    # 3. pruning + ranking -------------------------------------------------------------------
    def keep(n: str) -> bool:
        lbl = _label(G, n)
        if n in flagged and lbl not in FILLER_LABELS:
            return True
        return lbl not in PRUNABLE_LEAF_LABELS and lbl not in FILLER_LABELS

    pool = [n for n in candidates if keep(n)]

    def rank(n: str) -> float:
        d = dist.get(n, k_hop + 1)
        return ((1000.0 if n in flagged else 0.0) + 100.0 * scores.get(n, 0.0)
                + 40.0 * (k_hop + 1 - d) + _LABEL_WEIGHT.get(_label(G, n), 10) + min(G.degree(n), 20))

    pool.sort(key=rank, reverse=True)
    retained: List[str] = list(dict.fromkeys(seeds + pool))[: max(budget, len(seeds))]
    retained_set = set(retained)

    # 4. edges -------------------------------------------------------------------------------
    edges: List[Tuple[int, Dict[str, str]]] = []
    for u, v, d in G.edges(data=True):
        if u in retained_set and v in retained_set:
            for rel in edge_relations(d):
                edges.append((_EDGE_PRIORITY.index(rel) if rel in _EDGE_PRIORITY else len(_EDGE_PRIORITY),
                              {"source": str(u), "target": str(v), "relation": rel}))
    edges.sort(key=lambda t: t[0])
    edge_cap = 2 * budget
    edges_out = [e for _, e in edges[:edge_cap]]

    # 5. schema ----------------------------------------------------------------------------------
    types_map = node_smell_types or {}
    retained_nodes = []
    for n in sorted(retained, key=lambda x: (_line(G, x), x)):
        a = G.nodes[n]
        entry = {"id": str(n), "type": _label(G, n), "name": str(a.get("name", "")),
                 "code": str(a.get("code", "")).strip()[:120], "line": _line(G, n),
                 "is_flagged_smell": n in flagged}
        if n in scores:
            entry["smell_probability"] = round(scores[n], 4)
        if types_map.get(n):
            entry["smell_types"] = types_map[n]
        retained_nodes.append(entry)

    hotspots = sorted((e for e in retained_nodes if e["is_flagged_smell"]),
                      key=lambda e: (-e.get("smell_probability", 0.0), e["line"]))[:12]
    outline = file_outline(G, parent, flagged)
    n_orig = G.number_of_nodes()
    schema: Dict[str, Any] = {
        "summary": {
            "total_nodes_original": n_orig,
            "total_edges_original": G.number_of_edges(),
            "nodes_retained": len(retained),
            "edges_retained": len(edges_out),
            "edges_dropped_by_cap": max(0, len(edges) - edge_cap),
            "node_budget": budget,
            "k_hop": k_hop,
            "compression_ratio": round((1.0 - len(retained) / max(n_orig, 1)) * 100, 2),
            "total_flagged_in_original_graph": len(flagged),
            "flagged_smell_nodes_count": sum(1 for e in retained_nodes if e["is_flagged_smell"]),
        },
        "flagged_code_smells": [
            {k: e[k] for k in ("id", "type", "name", "line", "code", "smell_probability", "smell_types") if k in e}
            for e in hotspots
        ],
        "structural_hierarchy": outline,
        "retained_nodes": retained_nodes,
        "dependency_graph_edges": edges_out,
    }
    if output_format.lower() == "json":
        text = json.dumps(schema, indent=2)
    else:
        text = yaml.safe_dump(schema, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return schema, text


def render_prompt_context(schema: Dict[str, Any], min_probability: float = 0.3,
                          max_code_chars: int = 70, max_chars: Optional[int] = None) -> str:
    """See ``_render_prompt_context``. With ``max_chars`` the rendering is shrunk to fit: flagged
    nodes first, then nodes by descending smell probability, and only edges between kept nodes;
    so the graph context never costs more than a set share of the code it describes."""
    text = _render_prompt_context(schema, min_probability, max_code_chars)
    if max_chars is None or len(text) <= max_chars:
        return text
    nodes = schema.get("retained_nodes", [])
    order = sorted(range(len(nodes)), key=lambda i: (not nodes[i].get("is_flagged_smell"),
                                                     -(nodes[i].get("smell_probability") or 0.0),
                                                     nodes[i].get("line") or 0))
    lo, hi, best = 1, len(order), None
    while lo <= hi:                                   # largest node subset that fits the budget
        mid = (lo + hi) // 2
        keep = sorted(order[:mid])
        kept_ids = {nodes[i]["id"] for i in keep}
        sub = dict(schema)
        sub["retained_nodes"] = [nodes[i] for i in keep]
        sub["dependency_graph_edges"] = [e for e in schema.get("dependency_graph_edges", [])
                                         if e["source"] in kept_ids and e["target"] in kept_ids]
        sub["summary"] = {**schema.get("summary", {}), "nodes_retained": len(keep)}
        cand = _render_prompt_context(sub, min_probability, max_code_chars)
        if len(cand) <= max_chars:
            best, lo = cand, mid + 1
        else:
            hi = mid - 1
    if best is None:                                  # even one node is too much: header + flagged only
        best = "\n".join(text.split("\nNODES", 1)[0].splitlines()[:13])
    return best


def _render_prompt_context(schema: Dict[str, Any], min_probability: float = 0.3,
                           max_code_chars: int = 70) -> str:
    """Compact, line-oriented rendering of a ``compress_cpg`` schema for the LLM prompt.

    The YAML/JSON schema (API response, dashboard) spends ~7 lines per node and 3 per edge and
    repeats a hierarchy the prompt already shows as source / outline. The model needs the same
    facts - which nodes, how they connect, where the smell is - so here every node is one line,
    code is omitted when it only repeats the name, probabilities are shown only where they carry
    signal, and edges are grouped by relation."""
    s = schema.get("summary", {})
    nodes = schema.get("retained_nodes", [])
    out = [f"CPG: {s.get('total_nodes_original', '?')} nodes -> {s.get('nodes_retained', len(nodes))} kept "
           f"(k={s.get('k_hop', '?')}); {s.get('total_flagged_in_original_graph', 0)} flagged by the GNN"]
    flagged = schema.get("flagged_code_smells", [])
    if flagged:
        out.append("FLAGGED:")
        for e in flagged:
            types = ",".join(e.get("smell_types") or [])
            out.append(f"  #{e['id']} {e['type']} {e['name']} L{e['line']} P={e.get('smell_probability', 0):.2f}"
                       + (f" types={types}" if types else ""))
    out.append("NODES (#id TYPE Lline name | code):")
    for e in nodes:
        code = " ".join(str(e.get("code", "")).split())
        name = str(e.get("name", ""))
        line = f"  #{e['id']} {e['type']} L{e['line']} {name}"
        if code and code != name and not name.startswith("<operator>"):
            line += " | " + (code if len(code) <= max_code_chars else code[:max_code_chars - 3] + "...")
        elif code and name.startswith("<operator>"):
            line = f"  #{e['id']} {e['type']} L{e['line']} | " + code[:max_code_chars]
        p = e.get("smell_probability")
        if e.get("is_flagged_smell"):
            line += " [FLAGGED]"
        elif p is not None and p >= min_probability:
            line += f" P={p:.2f}"
        out.append(line)
    by_rel: Dict[str, List[str]] = {}
    for ed in schema.get("dependency_graph_edges", []):
        by_rel.setdefault(ed["relation"], []).append(f"{ed['source']}>{ed['target']}")
    if by_rel:
        out.append("EDGES (src>dst):")
        out.extend(f"  {rel}: " + " ".join(pairs) for rel, pairs in by_rel.items())
    return "\n".join(out)


def estimate_tokens(text: str) -> int:
    """Rough fallback when no tokenizer is available (~3.8 chars/token for code/YAML)."""
    return max(1, math.ceil(len(text) / 3.8))
