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
    flagged_nodes: Set[str]
) -> nx.DiGraph:
    """
    Mathematically prunes uninformative leaf nodes (degree <= 1 such as isolated
    IDENTIFIER / LITERAL nodes) that do not lie within the immediate k-hop radius
    of the flagged smells and are not structural anchors.
    """
    pruned_G = subgraph.copy()
    nodes_to_remove: List[str] = []

    for node_id, attrs in pruned_G.nodes(data=True):
        # Never prune flagged nodes or structural anchors
        if node_id in flagged_nodes:
            continue

        label = str(attrs.get("label", "")).upper()
        if label in STRUCTURAL_ANCHOR_LABELS:
            continue

        # Check if node is a candidate leaf
        degree = pruned_G.degree(node_id)
        is_prunable_type = label in PRUNABLE_LEAF_LABELS

        # If it is outside the direct k-hop neighborhood OR is an uninformative isolated leaf
        if (node_id not in khop_nodes and is_prunable_type) or (is_prunable_type and degree <= 1 and node_id not in khop_nodes):
            nodes_to_remove.append(node_id)

    pruned_G.remove_nodes_from(nodes_to_remove)
    logger.debug(f"Pruned {len(nodes_to_remove)} redundant leaf nodes from subgraph.")
    return pruned_G


def compress_cpg(
    graph: Union[nx.DiGraph, "Data"],
    flagged_node_ids: List[Union[int, str]],
    k_hop: int = 2,
    output_format: str = "yaml"
) -> Tuple[Dict[str, Any], str]:
    """
    Full Context Compression Pipeline:
    1. Extracts k-hop neighborhood (k=2) around GNN-flagged nodes.
    2. Unions with critical structural anchors (Class boundaries, Method signatures).
    3. Prunes irrelevant leaf tokens.
    4. Serializes the compressed graph into structured YAML / JSON text string for LLM prompting.

    Returns:
        (compressed_dict, formatted_string)
    """
    G, flagged_str = _ensure_networkx_graph(graph, flagged_node_ids)
    flagged_set = set(flagged_str)

    # 1. K-hop neighborhood expansion
    khop_nodes = extract_khop_subgraph(G, flagged_str, k=k_hop)

    # 2. Structural anchors
    anchor_nodes = extract_structural_anchors(G)

    # If no flagged nodes were found, retain all structural anchors to preserve program summary
    if not khop_nodes:
        retained_node_ids = anchor_nodes if anchor_nodes else set(list(G.nodes())[:50])
    else:
        retained_node_ids = khop_nodes.union(anchor_nodes)

    subgraph = G.subgraph(retained_node_ids).copy()

    # 3. Mathematical Pruning of peripheral leaves
    compressed_G = prune_leaf_nodes(subgraph, khop_nodes=khop_nodes, flagged_nodes=flagged_set)

    # 4. Convert to structured schema
    classes_map: Dict[str, Dict[str, Any]] = {}
    methods_list: List[Dict[str, Any]] = []
    flagged_smells_summary: List[Dict[str, Any]] = []

    # Map node info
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
            "code": code_text[:200],  # Bound code length to conserve LLM tokens
            "line": line_no,
            "is_flagged_smell": is_smelly
        }

        if is_smelly:
            flagged_smells_summary.append({
                "node_id": node_id,
                "type": label,
                "line": line_no,
                "code_snippet": code_text[:120]
            })

        if label == "TYPE_DECL":
            classes_map[node_id] = {
                "class_name": name,
                "line": line_no,
                "methods": []
            }
        elif label == "METHOD":
            methods_list.append(entry)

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
            "flagged_smell_nodes_count": len(flagged_smells_summary)
        },
        "flagged_code_smells": flagged_smells_summary,
        "structural_hierarchy": {
            "classes": list(classes_map.values()),
            "methods": methods_list
        },
        "dependency_graph_edges": edges_list[:80]  # Cap edges to prevent token explosion
    }

    # 5. Serialization into YAML or JSON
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
