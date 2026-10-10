#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 3: Context Compression Engine (src/api/compression.py)

Extracts k-hop semantic neighborhoods around GNN-flagged code smells and applies
structural pruning to eliminate non-informative leaf nodes (such as isolated
IDENTIFIER and LITERAL nodes outside the k-hop boundary). Converts the pruned
subgraph into compact YAML / JSON representations suitable for low-footprint
local LLM prompting under strict 8GB VRAM budgets.
"""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import yaml
import json

try:
    import torch
    from torch_geometric.data import Data
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

logger = logging.getLogger("nodus.compression")

# Node labels classified as non-informative leaf tokens if not directly near a smell
PRUNABLE_LEAF_LABELS: Set[str] = {
    "IDENTIFIER",
    "LITERAL",
    "LOCAL",
    "MODIFIER",
    "FIELD_IDENTIFIER",
    "COMMENT"
}

# Structural architectural anchors that should always be retained if present in connected scope
STRUCTURAL_ANCHOR_LABELS: Set[str] = {
    "TYPE_DECL",          # Class definitions
    "METHOD",             # Method signatures / function definitions
    "METHOD_PARAMETER_IN",# Parameter declarations
    "PARAM",              # Parameters
    "RETURN",             # Return statements
    "CONTROL_STRUCTURE",  # Loops, branches
    "CALL"                # Function invocations
}


def _ensure_networkx_graph(
    graph: Union[nx.DiGraph, "Data"],
    flagged_node_ids: Optional[List[Union[int, str]]] = None
) -> Tuple[nx.DiGraph, List[str]]:
    """
    Standardizes input into a NetworkX DiGraph with string node IDs.
    If a PyG Data object is provided, reconstructs node attributes from metadata tensors.
    """
    if isinstance(graph, nx.DiGraph):
        G = graph.copy()
        str_flagged = [str(fid) for fid in (flagged_node_ids or [])]
        return G, str_flagged

    if _TORCH_AVAILABLE and isinstance(graph, Data):
        G = nx.DiGraph()
        num_nodes = int(graph.num_nodes) if graph.num_nodes is not None else 0
        node_codes = getattr(graph, "node_codes", None) or getattr(graph, "CODE", None) or []
        node_types = getattr(graph, "node_types", None) or []
        line_numbers = getattr(graph, "line_numbers", None)

        if isinstance(line_numbers, torch.Tensor):
            line_numbers = line_numbers.cpu().tolist()

        for idx in range(num_nodes):
            str_id = str(idx)
            lbl = str(node_types[idx]) if idx < len(node_types) else "UNKNOWN"
            code_str = str(node_codes[idx]) if idx < len(node_codes) else ""
            line_no = line_numbers[idx] if line_numbers and idx < len(line_numbers) else 1

            G.add_node(
                str_id,
                label=lbl,
                code=code_str,
                line_number=line_no,
                name=code_str[:40]
            )

        edge_index = getattr(graph, "edge_index", None)
        edge_attr = getattr(graph, "edge_attr", None)
        if edge_index is not None and edge_index.numel() > 0:
            edge_index_cpu = edge_index.cpu().numpy()
            has_attr = edge_attr is not None and edge_attr.numel() > 0
            edge_attr_cpu = edge_attr.cpu().numpy() if has_attr else None

            # Mapping for standard CPG edge types
            edge_type_names = {
                0: "AST", 1: "CFG", 2: "CDG", 3: "DDG", 4: "ARGUMENT",
                5: "CALL", 6: "REF", 7: "EVAL_TYPE", 8: "CONTAINS", 9: "OTHER"
            }

            for e_idx in range(edge_index_cpu.shape[1]):
                u = str(int(edge_index_cpu[0, e_idx]))
                v = str(int(edge_index_cpu[1, e_idx]))
                t_val = int(edge_attr_cpu[e_idx]) if edge_attr_cpu is not None else 0
                t_label = edge_type_names.get(t_val, "AST")
                G.add_edge(u, v, label=t_label)

        str_flagged = [str(fid) for fid in (flagged_node_ids or [])]
        return G, str_flagged

    raise TypeError(f"Unsupported graph type: {type(graph)}. Expected NetworkX DiGraph or PyG Data.")


def extract_khop_subgraph(
    G: nx.DiGraph,
    seed_nodes: List[str],
    k: int = 2
) -> Set[str]:
    """
    Computes the k-hop undirected neighborhood around seed_nodes.
    Traverses both predecessors (in-edges) and successors (out-edges) to capture
    full control/data/AST dependencies.
    """
    valid_seeds = {s for s in seed_nodes if s in G}
    if not valid_seeds:
        return set()

    # Treat graph as undirected for structural radius expansion
    undirected_adj = G.to_undirected(as_view=True)
    visited: Set[str] = set(valid_seeds)
    current_frontier: Set[str] = set(valid_seeds)

    for hop in range(k):
        next_frontier: Set[str] = set()
        for node in current_frontier:
            neighbors = set(undirected_adj.neighbors(node))
            unseen = neighbors - visited
            next_frontier.update(unseen)
            visited.update(unseen)
        current_frontier = next_frontier
        if not current_frontier:
            break

    return visited


def extract_structural_anchors(G: nx.DiGraph) -> Set[str]:
    """
    Identifies high-level architectural anchors (Classes, Methods, Signatures)
    across the graph to maintain syntactic context even if distant from the smell.
    """
    anchors: Set[str] = set()
    for node_id, attrs in G.nodes(data=True):
        label = str(attrs.get("label", "")).upper()
        if label in STRUCTURAL_ANCHOR_LABELS:
            anchors.add(node_id)
    return anchors


def prune_leaf_nodes(
    subgraph: nx.DiGraph,
    khop_nodes: Set[str],
    flagged_nodes: Set[str],
    max_budget: int = 40
) -> nx.DiGraph:
    """
    Mathematically prunes uninformative leaf nodes (such as IDENTIFIER, LITERAL,
    LOCAL, and trivial BLOCK nodes) to conserve strict LLM token budgets.
    If the graph exceeds max_budget, aggressively prunes leaf tokens even if flagged,
    retaining high-level structural anchors (TYPE_DECL, METHOD, PARAM, CALL, CONTROL_STRUCTURE).
    """
    pruned_G = subgraph.copy()
    nodes_to_remove: List[str] = []
    current_count = pruned_G.number_of_nodes()

    # Pass 1: Prune token leaves (IDENTIFIER, LITERAL, LOCAL, MODIFIER, etc.)
    for node_id, attrs in pruned_G.nodes(data=True):
        label = str(attrs.get("label", "")).upper()
        if label in STRUCTURAL_ANCHOR_LABELS:
            continue

        degree = pruned_G.degree(node_id)
        is_prunable_type = label in PRUNABLE_LEAF_LABELS

        # If graph is large (exceeds budget), eliminate all leaf tokens regardless of flag status
        if current_count > max_budget:
            if is_prunable_type:
                nodes_to_remove.append(node_id)
            elif label == "BLOCK" and degree <= 2:
                nodes_to_remove.append(node_id)
        else:
            # If graph is within budget, prune only peripheral uninformative leaves
            if (node_id not in khop_nodes and is_prunable_type) or (is_prunable_type and degree <= 1 and node_id not in flagged_nodes):
                nodes_to_remove.append(node_id)

    pruned_G.remove_nodes_from(nodes_to_remove)
    logger.debug(f"Pass 1: Pruned {len(nodes_to_remove)} leaf nodes. Remaining: {pruned_G.number_of_nodes()}")

    # Pass 2: If still exceeding budget, prioritize by structural hierarchy
    if pruned_G.number_of_nodes() > max_budget:
        def node_priority(nid: str) -> int:
            lbl = str(pruned_G.nodes[nid].get("label", "")).upper()
            is_flg = 1 if nid in flagged_nodes else 0
            deg = pruned_G.degree(nid)
            # Priorities: TYPE_DECL > METHOD > PARAM > CALL > CONTROL_STRUCTURE > others
            base_score = 0
            if lbl == "TYPE_DECL":
                base_score = 1000
            elif lbl == "METHOD":
                base_score = 800
            elif lbl in {"PARAM", "METHOD_PARAMETER_IN"}:
                base_score = 600
            elif lbl == "CALL":
                base_score = 400
            elif lbl in {"CONTROL_STRUCTURE", "RETURN"}:
                base_score = 300
            else:
                base_score = 50
            return base_score + (is_flg * 100) + min(deg, 20)

        sorted_nodes = sorted(pruned_G.nodes(), key=node_priority, reverse=True)
        keep_nodes = set(sorted_nodes[:max_budget])
        excess_nodes = set(pruned_G.nodes()) - keep_nodes
        pruned_G.remove_nodes_from(excess_nodes)
        logger.debug(f"Pass 2: Trimmed {len(excess_nodes)} excess nodes to meet budget {max_budget}.")

    return pruned_G


def compress_cpg(
    graph: Union[nx.DiGraph, "Data"],
    flagged_node_ids: List[Union[int, str]],
    k_hop: int = 2,
    output_format: str = "yaml",
    max_budget: int = 35
) -> Tuple[Dict[str, Any], str]:
    """
    Full Context Compression Pipeline:
    1. Extracts k-hop neighborhood around GNN-flagged structural anchors.
    2. Unions with critical structural anchors (Class boundaries, Method signatures, Calls).
    3. Prunes non-informative leaf tokens (IDENTIFIER, LITERAL) under strict node budgets.
    4. Serializes the compressed graph into structured YAML / JSON text string for LLM prompting.

    Returns:
        (compressed_dict, formatted_string)
    """
    G, flagged_str = _ensure_networkx_graph(graph, flagged_node_ids)
    flagged_set = set(flagged_str)

    # 1. Structural anchors across the entire component
    anchor_nodes = extract_structural_anchors(G)

    # 2. Seed selection for K-hop expansion
    # In large God Classes, hundreds of nodes may be flagged. Seeding k-hop from all 400+ nodes
    # expands to the entire graph. We prioritize structural flagged nodes as expansion seeds.
    structural_flagged = [
        fid for fid in flagged_str
        if G.nodes[fid].get("label", "").upper() in STRUCTURAL_ANCHOR_LABELS
    ]
    if structural_flagged:
        expansion_seeds = structural_flagged[:20]
    elif flagged_str:
        # Fallback: pick top flagged nodes by connectivity degree
        sorted_flagged = sorted(flagged_str, key=lambda nid: G.degree(nid) if nid in G else 0, reverse=True)
        expansion_seeds = sorted_flagged[:15]
    else:
        expansion_seeds = []

    if expansion_seeds:
        khop_nodes = extract_khop_subgraph(G, expansion_seeds, k=k_hop)
    else:
        khop_nodes = set()

    # 3. Initial Subgraph Formation
    if not khop_nodes and not anchor_nodes:
        retained_node_ids = set(list(G.nodes())[:max_budget])
    else:
        retained_node_ids = khop_nodes.union(anchor_nodes)

    subgraph = G.subgraph(retained_node_ids).copy()

    # 4. Mathematical Pruning of peripheral leaves with strict budget capping
    compressed_G = prune_leaf_nodes(
        subgraph,
        khop_nodes=khop_nodes,
        flagged_nodes=flagged_set,
        max_budget=max_budget
    )

    # 5. Convert to structured schema
    classes_map: Dict[str, Dict[str, Any]] = {}
    methods_list: List[Dict[str, Any]] = []
    flagged_smells_summary: List[Dict[str, Any]] = []

    # Map node info
    retained_nodes_list: List[Dict[str, Any]] = []
    for node_id, attrs in compressed_G.nodes(data=True):
        label = str(attrs.get("label", "UNKNOWN")).upper()
        code_text = str(attrs.get("code", "")).strip()
        line_no = attrs.get("line_number", 1)
        name = str(attrs.get("name", ""))
        is_smelly = node_id in flagged_set

        entry = {
            "id": node_id,
            "type": label,
            "name": name,
            "code": code_text[:120],  # Bound code length to conserve LLM tokens
            "line": line_no,
            "is_flagged_smell": is_smelly
        }
        retained_nodes_list.append(entry)

        if is_smelly:
            flagged_smells_summary.append({
                "node_id": node_id,
                "type": label,
                "name": name,
                "line": line_no,
                "code_snippet": code_text[:80]
            })

        if label == "TYPE_DECL":
            classes_map[node_id] = {
                "class_name": name,
                "line": line_no,
                "methods": []
            }
        elif label == "METHOD":
            methods_list.append(entry)

    # Prioritize and cap flagged smells in YAML to the most critical structural hotspots
    # to avoid blowing up the LLM prompt when hundreds of nodes are flagged in God Classes
    structural_priority = {"TYPE_DECL": 5, "METHOD": 4, "PARAM": 3, "CALL": 2, "CONTROL_STRUCTURE": 1}
    flagged_smells_summary.sort(
        key=lambda s: (structural_priority.get(s["type"], 0), -s["line"]),
        reverse=True
    )
    capped_smells_for_yaml = flagged_smells_summary[:12]

    # Compile compressed edges (AST, CFG, DDG, CALL)
    edges_list: List[Dict[str, str]] = []
    for u, v, eattrs in compressed_G.edges(data=True):
        edges_list.append({
            "source": str(u),
            "target": str(v),
            "relation": str(eattrs.get("label", "AST"))
        })

    compressed_schema: Dict[str, Any] = {
        "summary": {
            "total_nodes_original": G.number_of_nodes(),
            "total_edges_original": G.number_of_edges(),
            "nodes_retained": compressed_G.number_of_nodes(),
            "edges_retained": compressed_G.number_of_edges(),
            "compression_ratio": round(
                (1.0 - (compressed_G.number_of_nodes() / max(G.number_of_nodes(), 1))) * 100, 2
            ),
            "total_flagged_in_original_graph": len(flagged_set),
            "flagged_smell_nodes_count": len(flagged_smells_summary)
        },
        "flagged_code_smells": capped_smells_for_yaml,
        "structural_hierarchy": {
            "classes": list(classes_map.values()),
            "methods": methods_list
        },
        "retained_nodes": retained_nodes_list,
        "dependency_graph_edges": edges_list[:45]  # Cap edges to prevent token explosion
    }

    # 6. Serialization into YAML or JSON
    if output_format.lower() == "json":
        text_output = json.dumps(compressed_schema, indent=2)
    else:
        text_output = yaml.dump(
            compressed_schema,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True
        )

    return compressed_schema, text_output
