#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
PyG Data Converter (src/data_prep/graph_converter.py)

Reads Joern CPG outputs (JSON, GraphSON, DOT, ZIP, or extensionless graph files)
from data/cpg_json/, constructs NetworkX directed graphs, extracts node and edge
attributes, converts them into PyTorch Geometric Data objects, and saves individual
.pt files to data/processed/.

Engineered with strict CPU offload, memory-efficient tensor dtypes, streaming
serialization, and resilient fallback to adhere to the 8GB VRAM RTX 5060 hardware envelope.
"""

import argparse
import ast
import gc
import json
import logging
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.graph_converter")

# Canonical Joern CPG Node Types for one-hot encoding
CPG_NODE_TYPES = [
    "METHOD",
    "METHOD_PARAMETER_IN",
    "METHOD_RETURN",
    "PARAM",
    "BLOCK",
    "CALL",
    "IDENTIFIER",
    "LITERAL",
    "TYPE_REF",
    "RETURN",
    "CONTROL_STRUCTURE",
    "LOCAL",
    "MEMBER",
    "MODIFIER",
    "TYPE_DECL",
    "FIELD_IDENTIFIER",
    "FILE",
    "NAMESPACE_BLOCK",
    "UNKNOWN"
]
NODE_TYPE_TO_IDX = {nt: idx for idx, nt in enumerate(CPG_NODE_TYPES)}
NUM_NODE_TYPES = len(CPG_NODE_TYPES)

# Canonical CPG Edge Types
CPG_EDGE_TYPES = {
    "AST": 0,
    "CFG": 1,
    "CDG": 2,
    "DDG": 3,
    "REACHING_DEF": 3,
    "ARGUMENT": 4,
    "CALL": 5,
    "REF": 6,
    "EVAL_TYPE": 7,
    "CONTAINS": 8,
    "OTHER": 9
}

# Standard Code Smells mapping for multi-hot classification targets
SMELL_TYPES = [
    "Large Class",
    "Long Method",
    "Long Parameter List",
    "Primitive Obsession",
    "Data Clumps",
    "Switch Statements",
    "Temporary Field",
    "Shotgun Surgery",
    "Divergent Change",
    "Parallel Inheritance Hierarchies",
    "Speculative Generality",
    "Dead Code",
    "Message Chains",
    "Middle Man",
    "Long Base Class List",
    "Long Lambda Function",
    "Long Scope Chaining",
    "Long Ternary Conditional Expression",
    "Multiply Nested Container",
    "Complex Container Comprehension"
]
SMELL_TO_IDX = {s.lower(): idx for idx, s in enumerate(SMELL_TYPES)}
NUM_SMELLS = len(SMELL_TYPES)


class CPGGraphConverter:
    """
    Parses Joern outputs (JSON, GraphSON, DOT, ZIP, or extensionless files)
    into NetworkX DiGraphs and serializes them into optimized PyTorch Geometric Data tensors.
    """

    def __init__(
        self,
        labels_csv: Optional[Path] = None,
        raw_dir: Optional[Path] = None,
        stream_cleanup: bool = True
    ):
        self.device = torch.device("cpu")  # Ensure CPU-only processing for zero VRAM consumption
        self.labels_map = self._load_labels_map(labels_csv) if labels_csv else {}
        self.raw_dir = raw_dir or Path("data/raw")
        self.stream_cleanup = stream_cleanup
        self._raw_slug_cache: Dict[str, Path] = {}
        self._raw_stem_cache: Dict[str, Path] = {}
        self._cache_initialized = False

    def _ensure_raw_cache(self) -> None:
        if self._cache_initialized or not self.raw_dir.exists():
            return
        logger.info(f"Indexing raw Python files in {self.raw_dir} for instant O(1) fallback matching...")
        for py_file in self.raw_dir.rglob("*.py"):
            py_stem = py_file.stem.lower()
            rel_slug = str(py_file.relative_to(self.raw_dir)).replace(os.sep, "_").replace(".py", "").lower()
            self._raw_slug_cache[rel_slug] = py_file
            if py_stem not in self._raw_stem_cache:
                self._raw_stem_cache[py_stem] = py_file
        self._cache_initialized = True
        logger.info(f"Indexed {len(self._raw_slug_cache)} raw Python files into lookup cache.")

    def cleanup_cpg_json_target(self, target_path: Path) -> int:
        """
        Deletes the raw Joern JSON file(s) or directory from data/cpg_json/
        immediately after successful conversion to PyG binary tensor to prevent SSD exhaustion.
        Returns the count of deleted files.
        """
        deleted_count = 0
        try:
            if target_path.is_file():
                if target_path.exists():
                    os.remove(target_path)
                    deleted_count += 1
                    logger.debug(f"Removed Joern JSON file: {target_path}")
            elif target_path.is_dir():
                for item in list(target_path.rglob("*")):
                    if item.is_file() and not item.name.startswith(".") and item.name != ".gitkeep":
                        try:
                            os.remove(item)
                            deleted_count += 1
                        except OSError as e:
                            logger.debug(f"Could not remove {item}: {e}")
                try:
                    shutil.rmtree(target_path)
                except OSError as e:
                    logger.debug(f"Could not rmtree {target_path}: {e}")
        except Exception as e:
            logger.warning(f"Error during streaming cleanup of {target_path}: {e}")
        return deleted_count

    def _load_labels_map(self, labels_csv: Path) -> Dict[str, List[str]]:
        """
        Loads the unified smell labels catalog and indexes smells by file/class names.
        Specifies low_memory=False and dtype for method_name to eliminate Pandas DtypeWarning.
        """
        labels_map: Dict[str, List[str]] = {}
        if not labels_csv.exists() or labels_csv.stat().st_size == 0:
            logger.warning(f"Labels file {labels_csv} not found or empty.")
            return labels_map

        try:
            df = pd.read_csv(labels_csv, low_memory=False, dtype={"method_name": str})
            for _, row in df.iterrows():
                source_file = str(row.get("source_file", "")).strip().lower()
                class_name = str(row.get("class_name", "")).strip().lower()
                smell = str(row.get("smell_type", "")).strip()

                if smell:
                    # Index by filename stem and full normalized relative path
                    if source_file:
                        stem = Path(source_file).stem.lower()
                        labels_map.setdefault(stem, []).append(smell)
                        labels_map.setdefault(source_file, []).append(smell)
                    if class_name:
                        labels_map.setdefault(class_name, []).append(smell)

            logger.info(f"Loaded ground-truth smell labels for {len(labels_map)} entity keys.")
        except Exception as e:
            logger.warning(f"Error loading labels catalog: {e}")

        return labels_map

    def parse_raw_python_ast(self, py_path: Path) -> nx.DiGraph:
        """
        Fallback parser: Parses Python source code into an AST/CFG DiGraph using the standard ast module.
        Ensures complete graph recovery if Joern export yielded empty directories or syntax warnings.
        """
        G = nx.DiGraph()
        try:
            with open(py_path, "r", encoding="utf-8", errors="replace") as f:
                code_content = f.read()
            tree = ast.parse(code_content, filename=str(py_path))
        except Exception as e:
            logger.warning(f"Could not parse Python AST for {py_path.name}: {e}")
            return G

        node_counter = 0

        def add_ast_node(ast_node: ast.AST, parent_id: Optional[str] = None) -> str:
            nonlocal node_counter
            node_counter += 1
            curr_id = str(node_counter)

            node_class = ast_node.__class__.__name__
            if isinstance(ast_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                label = "METHOD"
                name = ast_node.name
                code = f"def {ast_node.name}(...)"
            elif isinstance(ast_node, ast.ClassDef):
                label = "TYPE_DECL"
                name = ast_node.name
                code = f"class {ast_node.name}"
            elif isinstance(ast_node, ast.Call):
                label = "CALL"
                name = getattr(ast_node.func, "id", getattr(ast_node.func, "attr", "call"))
                code = name
            elif isinstance(ast_node, ast.Name):
                label = "IDENTIFIER"
                name = ast_node.id
                code = ast_node.id
            elif isinstance(ast_node, ast.Constant):
                label = "LITERAL"
                val_str = str(ast_node.value)[:40]
                name = val_str
                code = val_str
            elif isinstance(ast_node, ast.Return):
                label = "RETURN"
                name = "return"
                code = "return"
            elif isinstance(ast_node, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                label = "CONTROL_STRUCTURE"
                name = node_class.lower()
                code = node_class
            elif isinstance(ast_node, (ast.arg, ast.arguments)):
                label = "PARAM"
                name = getattr(ast_node, "arg", "param")
                code = name
            elif isinstance(ast_node, ast.Module):
                label = "FILE"
                name = py_path.name
                code = py_path.name
            else:
                label = "BLOCK"
                name = node_class
                code = node_class

            line_no = getattr(ast_node, "lineno", 1)

            G.add_node(
                curr_id,
                label=label,
                code=code,
                type_full_name=name,
                line_number=line_no,
                name=name
            )

            if parent_id is not None:
                G.add_edge(parent_id, curr_id, label="AST")

            child_ids = []
            for child in ast.iter_child_nodes(ast_node):
                cid = add_ast_node(child, curr_id)
                child_ids.append(cid)

            # Connect sequential statements in bodies with CFG edges
            if hasattr(ast_node, "body") and isinstance(ast_node.body, list) and len(child_ids) > 1:
                for i in range(len(child_ids) - 1):
                    G.add_edge(child_ids[i], child_ids[i + 1], label="CFG")

            return curr_id

        add_ast_node(tree)
        return G

    def parse_dot_text(self, dot_text: str) -> nx.DiGraph:
        """
        Parses Graphviz DOT formatted text into a NetworkX DiGraph.
        Supports both standard quoted attributes and Joern <(...)> HTML-like labels.
        """
        G = nx.DiGraph()

        node_pattern = re.compile(r'^\s*"?([a-zA-Z0-9_.-]+)"?\s*\[(.*)\]\s*;?', re.MULTILINE)
        edge_pattern = re.compile(r'^\s*"?([a-zA-Z0-9_.-]+)"?\s*->\s*"?([a-zA-Z0-9_.-]+)"?\s*\[(.*)\]\s*;?', re.MULTILINE)

        for match in node_pattern.finditer(dot_text):
            node_id = match.group(1).strip()
            attrs_str = match.group(2).strip()

            # Extract label
            label = "UNKNOWN"
            code = ""
            line_no = 1
            name = ""

            lbl_match = re.search(r'label\s*=\s*<([^>]+)>', attrs_str)
            if lbl_match:
                inner = lbl_match.group(1)
                parts = [p.strip() for p in inner.strip("()").split(",")]
                if parts:
                    label = parts[0].upper()
                    if len(parts) > 1:
                        code = parts[1]
                        name = parts[1]
            else:
                lbl_q = re.search(r'label\s*=\s*"([^"]*)"', attrs_str)
                if lbl_q:
                    label = lbl_q.group(1).upper()

            code_match = re.search(r'code\s*=\s*"([^"]*)"', attrs_str, re.IGNORECASE)
            if code_match:
                code = code_match.group(1)

            line_match = re.search(r'line(?:Number)?\s*=\s*"?(\d+)"?', attrs_str, re.IGNORECASE)
            if line_match:
                try:
                    line_no = int(line_match.group(1))
                except ValueError:
                    line_no = 1

            G.add_node(
                node_id,
                label=label,
                code=code,
                type_full_name=name,
                line_number=line_no,
                name=name
            )

        for match in edge_pattern.finditer(dot_text):
            src = match.group(1).strip()
            dst = match.group(2).strip()
            attrs_str = match.group(3).strip()

            edge_label = "AST"
            lbl_m = re.search(r'label\s*=\s*"([^"]*)"', attrs_str)
            if lbl_m:
                edge_label = lbl_m.group(1).upper()

            if not G.has_node(src):
                G.add_node(src, label="UNKNOWN", code="", type_full_name="", line_number=1, name="")
            if not G.has_node(dst):
                G.add_node(dst, label="UNKNOWN", code="", type_full_name="", line_number=1, name="")

            G.add_edge(src, dst, label=edge_label)

        return G

    def parse_json_data(self, data: Any) -> nx.DiGraph:
        """
        Parses structured JSON/GraphSON object into a NetworkX DiGraph.
        """
        G = nx.DiGraph()
        raw_nodes: List[dict] = []
        raw_edges: List[dict] = []

        if isinstance(data, dict):
            if "nodes" in data and "edges" in data:
                raw_nodes = data.get("nodes", [])
                raw_edges = data.get("edges", [])
            elif "vertices" in data and "edges" in data:
                raw_nodes = data.get("vertices", [])
                raw_edges = data.get("edges", [])
            elif "graphs" in data:
                for g in data.get("graphs", []):
                    raw_nodes.extend(g.get("vertices", g.get("nodes", [])))
                    raw_edges.extend(g.get("edges", []))
            else:
                # Dict of node items
                for k, v in data.items():
                    if isinstance(v, dict):
                        v_copy = dict(v)
                        v_copy.setdefault("id", k)
                        raw_nodes.append(v_copy)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    if "nodes" in item or "edges" in item:
                        raw_nodes.extend(item.get("nodes", []))
                        raw_edges.extend(item.get("edges", []))
                    elif "outV" in item or "inV" in item or "src" in item or "dst" in item or "target" in item:
                        raw_edges.append(item)
                    elif "id" in item or "_id" in item:
                        raw_nodes.append(item)

        # 1. Ingest Nodes
        for node in raw_nodes:
            node_id = str(node.get("id", node.get("_id", node.get("key", ""))))
            if not node_id:
                continue

            label = str(node.get("_label", node.get("label", "UNKNOWN"))).upper()
            props = node.get("properties", {})
            if not isinstance(props, dict):
                props = {}

            code = str(props.get("CODE", props.get("code", node.get("CODE", node.get("code", "")))))
            type_full_name = str(props.get("TYPE_FULL_NAME", props.get("typeFullName", node.get("TYPE_FULL_NAME", ""))))
            line_no = props.get("LINE_NUMBER", props.get("lineNumber", node.get("LINE_NUMBER", node.get("lineNumber", 1))))
            name = str(props.get("NAME", props.get("name", node.get("NAME", node.get("name", "")))))

            try:
                line_no = int(line_no) if line_no is not None else 1
            except (ValueError, TypeError):
                line_no = 1

            G.add_node(
                node_id,
                label=label,
                code=code,
                type_full_name=type_full_name,
                line_number=line_no,
                name=name
            )

        # 2. Ingest Edges
        for edge in raw_edges:
            src = str(edge.get("out", edge.get("outV", edge.get("src", edge.get("source", "")))))
            dst = str(edge.get("in", edge.get("inV", edge.get("dst", edge.get("target", "")))))
            label = str(edge.get("_label", edge.get("label", "AST"))).upper()

            if src and dst:
                if not G.has_node(src):
                    G.add_node(src, label="UNKNOWN", code="", type_full_name="", line_number=1, name="")
                if not G.has_node(dst):
                    G.add_node(dst, label="UNKNOWN", code="", type_full_name="", line_number=1, name="")
                G.add_edge(src, dst, label=label)

        return G

    def parse_graph_file(self, file_path: Path) -> nx.DiGraph:
        """
        Opens and parses any CPG graph output format:
        - .zip archives
        - .json / .graphson / .jsonl
        - .dot
        - extensionless files (e.g. 0-cpg, 0-ast, 0-cfg, export)
        """
        G = nx.DiGraph()
        if not file_path.is_file() or file_path.stat().st_size == 0:
            return G

        # Handle zip archives
        if zipfile.is_zipfile(file_path):
            try:
                with zipfile.ZipFile(file_path, "r") as zf:
                    for inner_name in zf.namelist():
                        if inner_name.endswith("/") or inner_name.startswith("__MACOSX"):
                            continue
                        try:
                            content_bytes = zf.read(inner_name)
                            content_str = content_bytes.decode("utf-8", errors="replace").strip()
                            if content_str.startswith("{") or content_str.startswith("["):
                                data = json.loads(content_str)
                                sub_g = self.parse_json_data(data)
                                if sub_g.number_of_nodes() > 0:
                                    G = nx.compose(G, sub_g)
                            elif "digraph" in content_str or "graph" in content_str:
                                sub_g = self.parse_dot_text(content_str)
                                if sub_g.number_of_nodes() > 0:
                                    G = nx.compose(G, sub_g)
                        except Exception as e:
                            logger.debug(f"Could not parse inner zip entry {inner_name}: {e}")
                return G
            except Exception as e:
                logger.warning(f"Error opening zip file {file_path.name}: {e}")

        # Read text content
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read().strip()
        except Exception as e:
            logger.warning(f"Could not read graph file {file_path.name}: {e}")
            return G

        if not content:
            return G

        # Try JSON / GraphSON
        if content.startswith("{") or content.startswith("["):
            try:
                data = json.loads(content)
                return self.parse_json_data(data)
            except Exception:
                # Try JSON Lines format
                lines_nodes = []
                for line in content.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            lines_nodes.append(json.loads(line))
                        except Exception:
                            pass
                if lines_nodes:
                    return self.parse_json_data(lines_nodes)

        # Try DOT / Graphviz
        if "digraph" in content or "graph" in content or file_path.suffix == ".dot":
            return self.parse_dot_text(content)

        # Fallback line-by-line JSON check for extensionless files
        json_lines = []
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    json_lines.append(json.loads(line))
                except Exception:
                    pass
        if json_lines:
            return self.parse_json_data(json_lines)

        return G

    def _find_matching_raw_python(self, slug: str) -> Optional[Path]:
        """
        Locates the original Python source file in data/raw corresponding to a directory slug
        in O(1) time using the precomputed in-memory cache.
        """
        if not slug or not slug.strip():
            return None
        self._ensure_raw_cache()
        slug_clean = slug.replace(".py", "").lower()
        if slug_clean in self._raw_slug_cache:
            return self._raw_slug_cache[slug_clean]

        for rel_slug, path in self._raw_slug_cache.items():
            if slug_clean.endswith(rel_slug) or rel_slug.endswith(slug_clean):
                return path

        slug_parts = [p.lower() for p in slug_clean.split("_") if p]
        if slug_parts and slug_parts[-1] in self._raw_stem_cache:
            return self._raw_stem_cache[slug_parts[-1]]

        return None

    def build_networkx_graph_from_target(self, target_path: Path, slug: str) -> nx.DiGraph:
        """
        Builds a unified NetworkX DiGraph from a target container (directory or file).
        Resiliently falls back to Python AST extraction if Joern produced empty directory output.
        """
        combined_G = nx.DiGraph()

        if target_path.is_file():
            combined_G = self.parse_graph_file(target_path)
        elif target_path.is_dir():
            # Discover any graph files in directory (with or without extensions, zips, dots)
            all_files: List[Path] = []
            for root, _, files in os.walk(target_path):
                for f in files:
                    if not f.startswith(".") and f != ".gitkeep":
                        all_files.append(Path(root) / f)

            for graph_file in all_files:
                sub_g = self.parse_graph_file(graph_file)
                if sub_g.number_of_nodes() > 0:
                    combined_G = nx.compose(combined_G, sub_g)

        # Fallback to raw Python AST if target had no graph nodes
        if combined_G.number_of_nodes() == 0:
            raw_py = self._find_matching_raw_python(slug)
            if raw_py and raw_py.exists():
                logger.info(f"Target {slug} empty; applying AST/CFG fallback from {raw_py.name}")
                combined_G = self.parse_raw_python_ast(raw_py)

        return combined_G

    def convert_to_pyg_data(
        self,
        G: nx.DiGraph,
        graph_id: str,
        source_rel_path: str = ""
    ) -> Optional[Data]:
        """
        Transforms a NetworkX DiGraph into a memory-efficient PyTorch Geometric Data object.
        """
        num_nodes = G.number_of_nodes()
        if num_nodes == 0:
            return None

        # 1. Contiguous node indexing
        node_list = list(G.nodes())
        node2idx = {node_id: idx for idx, node_id in enumerate(node_list)}

        # 2. Edge Index construction
        edge_index_list: List[Tuple[int, int]] = []
        edge_type_list: List[int] = []

        for u, v, data in G.edges(data=True):
            src_idx = node2idx[u]
            dst_idx = node2idx[v]
            edge_index_list.append((src_idx, dst_idx))

            edge_label = data.get("label", "OTHER").upper()
            edge_type = CPG_EDGE_TYPES.get(edge_label, CPG_EDGE_TYPES["OTHER"])
            edge_type_list.append(edge_type)

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long, device=self.device).t().contiguous()
            edge_attr = torch.tensor(edge_type_list, dtype=torch.long, device=self.device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
            edge_attr = torch.empty((0,), dtype=torch.long, device=self.device)

        # 3. Node Feature Tensor (x) Construction:
        # [0 : NUM_NODE_TYPES]  -> One-hot CPG node type (19 dims)
        # [NUM_NODE_TYPES + 0]  -> Normalized line number (1 dim)
        # [NUM_NODE_TYPES + 1]  -> Code token length normalized (1 dim)
        # [NUM_NODE_TYPES + 2]  -> In-degree (1 dim)
        # [NUM_NODE_TYPES + 3]  -> Out-degree (1 dim)
        # [NUM_NODE_TYPES + 4]  -> Total degree (1 dim)
        # Total feature dimensions = 24
        feature_dim = NUM_NODE_TYPES + 5
        x = torch.zeros((num_nodes, feature_dim), dtype=torch.float32, device=self.device)

        line_numbers: List[int] = []
        node_codes: List[str] = []
        node_types: List[str] = []

        for idx, node_id in enumerate(node_list):
            attrs = G.nodes[node_id]
            node_label = attrs.get("label", "UNKNOWN").upper()
            line_no = attrs.get("line_number", 1)
            code_str = attrs.get("code", "")

            # Type one-hot
            type_idx = NODE_TYPE_TO_IDX.get(node_label, NODE_TYPE_TO_IDX["UNKNOWN"])
            x[idx, type_idx] = 1.0

            # Structural / numeric properties
            x[idx, NUM_NODE_TYPES + 0] = min(float(line_no) / 1000.0, 10.0)
            x[idx, NUM_NODE_TYPES + 1] = min(float(len(code_str)) / 100.0, 10.0)
            x[idx, NUM_NODE_TYPES + 2] = float(G.in_degree(node_id))
            x[idx, NUM_NODE_TYPES + 3] = float(G.out_degree(node_id))
            x[idx, NUM_NODE_TYPES + 4] = float(G.degree(node_id))

            line_numbers.append(line_no)
            node_codes.append(code_str)
            node_types.append(node_label)

        # 4. Target Labels (y) Construction
        y = torch.zeros((NUM_SMELLS,), dtype=torch.float32, device=self.device)
        stem_key = Path(graph_id).stem.lower()

        # Multi-hot ground truth indexing
        matched_smells: Set[str] = set(self.labels_map.get(stem_key, []))
        for key, smells in self.labels_map.items():
            if key and (key in stem_key or stem_key.endswith(key) or key in source_rel_path.lower()):
                matched_smells.update(smells)

        for smell in matched_smells:
            s_idx = SMELL_TO_IDX.get(smell.lower())
            if s_idx is not None:
                y[s_idx] = 1.0

        # 5. Assemble PyG Data container
        pyg_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y.unsqueeze(0),  # Shape [1, NUM_SMELLS]
            num_nodes=num_nodes
        )

        # Attach metadata for multi-agent inspection
        pyg_data.graph_id = graph_id
        pyg_data.source_file = source_rel_path
        pyg_data.line_numbers = torch.tensor(line_numbers, dtype=torch.long, device=self.device)
        pyg_data.node_codes = node_codes
        pyg_data.node_types = node_types

        return pyg_data

    def discover_targets(self, cpg_json_dir: Path) -> List[Tuple[str, Path]]:
        """
        Discovers all CPG targets in cpg_json_dir.
        Correctly detects:
        - Output directories created by cpg_extractor (e.g. data/cpg_json/PySmell/pysmell_detection_account)
        - Standalone graph files without .json extension (e.g. 0-cpg, 0-ast)
        - Files with .json, .graphson, .dot, or .zip extensions
        - Nested subdirectories containing graph chunks
        """
        potential_targets: List[Tuple[str, Path]] = []
        seen_paths: Set[Path] = set()

        if not cpg_json_dir.exists():
            return potential_targets

        # 1. Inspect directories using os.walk
        for root_dir, dirs, files in os.walk(cpg_json_dir):
            root_path = Path(root_dir)
            if root_path == cpg_json_dir:
                continue

            valid_files = [f for f in files if not f.startswith(".") and f != ".gitkeep"]

            # If directory directly contains graph files, it is an output target
            if valid_files:
                slug = str(root_path.relative_to(cpg_json_dir)).replace(os.sep, "_")
                potential_targets.append((slug, root_path))
                seen_paths.add(root_path)
            # If it is a leaf directory (e.g. created by cpg_extractor) under a dataset folder
            elif not dirs and root_path not in seen_paths:
                slug = str(root_path.relative_to(cpg_json_dir)).replace(os.sep, "_")
                potential_targets.append((slug, root_path))
                seen_paths.add(root_path)

        # 2. Inspect standalone graph files not already inside a processed target directory
        for item in cpg_json_dir.rglob("*"):
            if item.is_file() and not item.name.startswith(".") and item.name != ".gitkeep":
                if item.parent not in seen_paths and item not in seen_paths:
                    slug = str(item.relative_to(cpg_json_dir).with_suffix("")).replace(os.sep, "_")
                    potential_targets.append((slug, item))
                    seen_paths.add(item)

        # Sort targets for deterministic processing order
        potential_targets.sort(key=lambda t: t[0])
        return potential_targets

    def process_all(
        self,
        cpg_json_dir: Path,
        processed_dir: Path,
        max_graphs: Optional[int] = None
    ) -> dict:
        """
        Iterates over all Joern CPG targets, converts each to PyG Data,
        and saves as <graph_id>.pt in data/processed/.
        """
        processed_dir.mkdir(parents=True, exist_ok=True)
        stats = {"total_evaluated": 0, "converted": 0, "empty_skipped": 0}
        manifest_entries: List[dict] = []

        potential_targets = self.discover_targets(cpg_json_dir)

        if max_graphs:
            potential_targets = potential_targets[:max_graphs]

        stats["total_evaluated"] = len(potential_targets)
        logger.info(f"Discovered {len(potential_targets)} CPG graph targets in {cpg_json_dir}.")

        for slug, target_path in tqdm(potential_targets, desc="Converting CPG to PyG"):
            out_pt_path = processed_dir / f"{slug}.pt"

            if out_pt_path.exists() and out_pt_path.stat().st_size > 0:
                stats["converted"] += 1
                if self.stream_cleanup and target_path.exists():
                    self.cleanup_cpg_json_target(target_path)
                continue

            # Build unified NetworkX graph
            G = self.build_networkx_graph_from_target(target_path, slug=slug)

            if G.number_of_nodes() == 0:
                stats["empty_skipped"] += 1
                continue

            # Convert to PyG Data container
            pyg_data = self.convert_to_pyg_data(
                G=G,
                graph_id=slug,
                source_rel_path=str(target_path)
            )

            if pyg_data is None:
                stats["empty_skipped"] += 1
                continue

            # Save tensor object to disk
            torch.save(pyg_data, out_pt_path)

            # Streaming cleanup: Immediately delete raw Joern JSON to conserve SSD storage
            if out_pt_path.exists() and out_pt_path.stat().st_size > 0:
                stats["converted"] += 1
                if self.stream_cleanup:
                    self.cleanup_cpg_json_target(target_path)

            manifest_entries.append({
                "graph_id": slug,
                "file_path": str(out_pt_path.relative_to(processed_dir)),
                "num_nodes": int(pyg_data.num_nodes),
                "num_edges": int(pyg_data.edge_index.size(1)),
                "has_smell": bool(pyg_data.y.sum().item() > 0),
                "file_size_bytes": out_pt_path.stat().st_size
            })

            # Explicit garbage collection to maintain lean memory footprint
            del G, pyg_data
            gc.collect()

        # Save manifest
        manifest_path = processed_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest_entries, mf, indent=2)

        logger.info(f"Manifest written with {len(manifest_entries)} graph records to {manifest_path}.")
        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Nodus PyG Data Converter (Phase 1)"
    )
    parser.add_argument(
        "--cpg-dir",
        type=str,
        default="data/cpg_json",
        help="Path to Joern JSON outputs directory (default: data/cpg_json)"
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Destination directory for PyG .pt tensors (default: data/processed)"
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Path to raw source code directory for fallback parsing (default: data/raw)"
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        default="data/labels/nodus_unified_smells.csv",
        help="Path to ground truth smell labels CSV."
    )
    parser.add_argument(
        "--max-graphs",
        type=int,
        default=None,
        help="Limit number of graphs to convert (useful for testing)."
    )
    parser.add_argument(
        "--keep-json",
        action="store_true",
        help="Preserve raw Joern JSON files instead of deleting them dynamically (WARNING: high SSD usage)."
    )
    args = parser.parse_args()

    cpg_dir = Path(args.cpg_dir).resolve()
    processed_dir = Path(args.processed_dir).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else None
    labels_csv = Path(args.labels_csv).resolve() if args.labels_csv else None

    logger.info(f"Reading CPG graphs from: {cpg_dir}")
    logger.info(f"Writing PyG .pt files to: {processed_dir}")
    logger.info(f"Streaming JSON cleanup enabled: {not args.keep_json}")

    converter = CPGGraphConverter(
        labels_csv=labels_csv,
        raw_dir=raw_dir,
        stream_cleanup=not args.keep_json
    )
    stats = converter.process_all(
        cpg_json_dir=cpg_dir,
        processed_dir=processed_dir,
        max_graphs=args.max_graphs
    )

    logger.info("=== PyG Conversion Summary ===")
    logger.info(f"Total Targets Evaluated: {stats['total_evaluated']}")
    logger.info(f"Successfully Converted:  {stats['converted']}")
    logger.info(f"Empty/Skipped Graphs:    {stats['empty_skipped']}")
    logger.info("Graph conversion phase completed.")


if __name__ == "__main__":
    main()
