#!/usr/bin/env python3
"""
Nodus - CPG -> PyTorch Geometric converter (src/data_prep/graph_converter.py).

Two interchangeable graph backends produce the *same* schema (src/common/cpg_schema.py):

  --backend python  (default) build the CPG directly from data/raw/**/*.py with the
                    Python-native builder (src/data_prep/python_cpg.py): AST, CFG, CDG,
                    REACHING_DEF, ARGUMENT, RECEIVER, CALL, REF edges. Fast, CPU only.
  --backend joern   import Joern GraphSON exports written by cpg_extractor.py into
                    data/cpg_json/<repo>/<slug>/ (each target carries nodus_meta.json with
                    the exact source path, so no fuzzy file matching is ever needed).

The backend used is stored on every graph (``data.backend``) and in the manifest; the
API refuses to mix backends between training and inference.

Unparsable files are *skipped and logged* (manifest ``skipped``) instead of being turned
into empty or placeholder graphs.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import multiprocessing
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import networkx as nx
import torch
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.cpg_schema import (  # noqa: E402
    CPG_EDGE_TYPES, DROPPED_NODE_LABELS, FEATURE_SCHEMA_VERSION, STRUCT_DIM,
    add_cpg_edge, canonical_node_label, edge_relations, structural_features,
)
from src.common.corpus import SKIP_DIRS, is_test_or_migration  # noqa: E402
from src.data_prep.python_cpg import build_python_cpg  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.graph_converter")

SKIP_DIR_NAMES = set(SKIP_DIRS)
META_FILE = "nodus_meta.json"


def slug_for(rel_path: str) -> str:
    """Collision-free graph id: 'django/db/models/base.py' -> 'django__db__models__base'."""
    rel = rel_path.replace("\\", "/")
    if rel.endswith(".py"):
        rel = rel[:-3]
    return rel.replace("/", "__")


def iter_python_files(raw_dir: Path) -> Iterator[Path]:
    for root, dirs, files in os.walk(raw_dir):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES and not d.startswith("."))
        for f in sorted(files):
            if f.endswith(".py"):
                yield Path(root) / f


# ---------------------------------------------------------------------------
# Joern GraphSON import
# ---------------------------------------------------------------------------
def _gs(value: Any) -> Any:
    """Unwraps GraphSON typed values ({'@type':..., '@value':...}) and singleton lists."""
    while isinstance(value, dict) and "@value" in value:
        value = value["@value"]
    if isinstance(value, list):
        value = [_gs(v) for v in value]
        if len(value) == 1:
            return value[0]
    return value


def parse_graphson(data: Any) -> nx.DiGraph:
    """
    Converts a Joern GraphSON export (``joern-export --repr=all --format=graphson``) into
    a schema-v2 DiGraph: bookkeeping node labels and external stubs are dropped, edge
    relations are canonicalised, and missing line numbers inherit from AST parents.
    """
    G = nx.DiGraph()
    root = _gs(data) if isinstance(data, dict) and "@value" in data else data
    if isinstance(root, dict) and "vertices" in root:
        vertices, edges = root.get("vertices", []), root.get("edges", [])
    elif isinstance(root, dict) and "nodes" in root:          # legacy plain-JSON export
        vertices, edges = root.get("nodes", []), root.get("edges", [])
    else:
        raise ValueError("Unrecognised Joern export layout (expected GraphSON vertices/edges).")

    for v in vertices:
        label = str(v.get("label", v.get("_label", "UNKNOWN"))).upper()
        if label in DROPPED_NODE_LABELS:
            continue
        props = v.get("properties", {}) or {}
        get = lambda k, d=None: _gs(props.get(k, v.get(k, d)))  # noqa: E731
        if str(get("IS_EXTERNAL", False)).lower() == "true":
            continue
        nid = str(_gs(v.get("id")))
        line = get("LINE_NUMBER")
        end = get("LINE_NUMBER_END")
        try:
            line = int(line) if line not in (None, "", []) else None
        except (TypeError, ValueError):
            line = None
        try:
            end = int(end) if end not in (None, "", []) else None
        except (TypeError, ValueError):
            end = None
        # Joern uses -1 / 0 for "no position" (synthetic nodes): inherit from the AST parent below
        line = line if line is not None and line >= 1 else None
        end = end if end is not None and line is not None and end >= line else None
        code = get("CODE", "") or ""
        if isinstance(code, list):
            code = " ".join(map(str, code))
        name = get("NAME", "") or ""
        G.add_node(nid, label=canonical_node_label(label), code=str(code)[:400],
                   name=str(name)[:80], line_number=line, end_line=end, positioned=line is not None)

    for e in edges:
        u, w = str(_gs(e.get("outV", e.get("out")))), str(_gs(e.get("inV", e.get("in"))))
        if u in G and w in G:
            add_cpg_edge(G, u, w, str(e.get("label", e.get("_label", "OTHER"))))

    # Line-number propagation along AST edges (BLOCK/METHOD_RETURN often lack one).
    for _ in range(64):
        changed = False
        for u, w, d in G.edges(data=True):
            if "AST" in edge_relations(d):
                if G.nodes[w]["line_number"] is None and G.nodes[u]["line_number"] is not None:
                    G.nodes[w]["line_number"] = G.nodes[u]["line_number"]
                    changed = True
        if not changed:
            break
    for n, a in G.nodes(data=True):
        if a["line_number"] is None:
            a["line_number"] = 1
        if a["end_line"] is None:
            a["end_line"] = a["line_number"]
    return G


def def_spans(source: str) -> Optional[Dict[str, List[int]]]:
    """{def/class keyword line: [start, end]} for every function and class, with the span the
    Python backend and the label mapper use (start = first decorator, end = ``end_lineno``).
    None if the source is not valid Python 3 (the Python backend skips such files; so does the
    Joern import)."""
    import ast
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    out: Dict[str, List[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[str(node.lineno)] = [start, int(node.end_lineno or node.lineno)]
    return out


def normalize_joern_definitions(G: nx.DiGraph, spans: Optional[Dict[str, List[int]]] = None) -> nx.DiGraph:
    """
    Maps Joern's Python definition model (pysrc2cpg) onto the one the Python backend and the
    labels use: one METHOD per function, one TYPE_DECL per class spanning the class body.

    pysrc2cpg additionally emits, per function, an empty TYPE_DECL of the same name and line
    (the function object's type); per class, a synthetic ``X<meta>`` TYPE_DECL holding
    ``<metaClassCallHandler>``, ``<fakeNew>`` and ``f<metaClassAdapter>`` definitions, and a
    ``<body>`` METHOD (+ TYPE_DECL) that holds the class body while the class TYPE_DECL itself
    spans one line. Left in, a class smell would mark five definition nodes and every function
    would be counted as two entities. Here: the ``<meta>`` subtrees and the function-type /
    ``<body>`` TYPE_DECLs are removed, each ``<body>`` METHOD is folded into its class
    (children re-attached, class end line extended), and ``<lambdaN>`` becomes ``<lambda>``.
    Definitions without a source position of their own (stubs Joern synthesises, e.g. a
    default ``__init__`` or a stand-in for an imported name) are removed with their subtree.
    Finally every definition gets the source span of the Python AST (``spans``, from
    ``def_spans``: decorators included, ``end_lineno`` as end), which the anchor labels match
    exactly; without spans, it ends at the last line of its own subtree.
    """
    parent: dict = {}
    children: dict = {}
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            parent[v] = u
            children.setdefault(u, []).append(v)

    def subtree(n):
        out, stack = [], [n]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(children.get(x, ()))
        return out

    drop = set()
    for n, a in G.nodes(data=True):
        if a["label"] == "TYPE_DECL" and str(a["name"]).endswith("<meta>"):
            drop.update(subtree(n))
        elif a["label"] in ("METHOD", "TYPE_DECL") and not a.get("positioned", True) \
                and a["name"] not in ("<module>", "<body>"):
            drop.update(subtree(n))
    for n, a in G.nodes(data=True):
        if n in drop or a["label"] != "TYPE_DECL" or any(c not in drop for c in children.get(n, ())):
            continue
        name = str(a["name"])
        siblings = children.get(parent.get(n), ())
        if name == "<body>" or name.startswith("<lambda") or any(
                G.nodes[s]["label"] == "METHOD" and G.nodes[s]["name"] == name
                and G.nodes[s]["line_number"] == a["line_number"] for s in siblings):
            drop.add(n)
    for n, a in list(G.nodes(data=True)):
        if n in drop or a["label"] != "METHOD":
            continue
        name = str(a["name"])
        if name.startswith("<lambda"):
            a["name"] = "<lambda>"
        elif name == "<body>" and parent.get(n) in G and G.nodes[parent[n]]["label"] == "TYPE_DECL":
            cls = G.nodes[parent[n]]
            cls["end_line"] = max(int(cls.get("end_line") or 0), int(a.get("end_line") or 0))
            for c in children.get(n, ()):
                add_cpg_edge(G, parent[n], c, "AST")
            drop.add(n)
    G.remove_nodes_from(drop)

    # pysrc2cpg's LINE_NUMBER_END of a definition reaches the line of the next definition,
    # which would put that definition's first-line nodes into this entity: use the last line
    # of the definition's own subtree instead.
    children = {}
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            children.setdefault(u, []).append(v)
    for n, a in G.nodes(data=True):
        if a["label"] in ("METHOD", "TYPE_DECL") and a["name"] != "<module>":
            last = max(G.nodes[x]["line_number"] or 0 for x in subtree(n))
            a["end_line"] = max(int(a["line_number"] or 1), last)
            if spans and str(a["line_number"]) in spans:
                a["line_number"], a["end_line"] = (int(v) for v in spans[str(a["line_number"])])
    for _, a in G.nodes(data=True):
        a.pop("positioned", None)
    return G


def load_joern_target(target_dir: Path) -> Tuple[nx.DiGraph, Optional[str]]:
    """Loads one cpg_extractor output directory -> (graph, source path relative to data/raw)."""
    meta_path = target_dir / META_FILE
    source_rel, spans = None, None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        source_rel, spans = meta.get("source"), meta.get("def_spans")
    if spans is None and source_rel and (PROJECT_ROOT / "data" / "raw" / source_rel).is_file():
        spans = def_spans(
            (PROJECT_ROOT / "data" / "raw" / source_rel).read_text(encoding="utf-8", errors="replace"))
    G = nx.DiGraph()
    for f in sorted(target_dir.rglob("*")):
        if f.is_file() and f.name != META_FILE and f.stat().st_size > 0:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                try:
                    data = json.load(fh)
                except json.JSONDecodeError:
                    continue
            G = nx.compose(G, parse_graphson(data))
    if not any(a.get("label") == "METHOD" and a.get("name") == "<module>" for _, a in G.nodes(data=True)):
        # pysrc2cpg failed on the file but still emitted its FILE node (seen once in the corpus)
        raise ValueError("Joern frontend produced no code for this file (parse failure)")
    return normalize_joern_definitions(G, spans), source_rel


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------
def _graph_entry(gid: str, rel: str, out_pt: Path, data: Data, backend: str) -> dict:
    rel_counts = Counter(data.edge_attr.tolist())
    return {
        "graph_id": gid,
        "file": out_pt.name,
        "source_file": rel,
        "repo": rel.split("/", 1)[0],
        "backend": backend,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "edge_types": {k: rel_counts.get(v, 0) for k, v in CPG_EDGE_TYPES.items()},
    }


def _convert_python_file(job: Tuple[str, str, str, Optional[int]]) -> Tuple[str, str, Any]:
    """Worker (separate process): build + save one Python-backend graph.
    Returns ("ok", rel, manifest entry) or ("skip", rel, reason)."""
    rel, py_str, out_str, max_file_kb = job
    py, out_pt = Path(py_str), Path(out_str)
    try:
        if max_file_kb and py.stat().st_size > max_file_kb * 1024:
            return "skip", rel, f"larger than {max_file_kb} KB"
        G = build_python_cpg(py.read_text(encoding="utf-8", errors="replace"), py.name)
        data = CPGGraphConverter.convert_to_pyg_data(G, out_pt.stem, rel, "python")
        if data is None:
            raise ValueError("empty graph")
        tmp = out_pt.with_suffix(".pt.tmp")
        torch.save(data, tmp)
        os.replace(tmp, out_pt)                     # never leave a truncated .pt behind
        return "ok", rel, _graph_entry(out_pt.stem, rel, out_pt, data, "python")
    except (SyntaxError, ValueError, RecursionError, MemoryError, OSError) as e:
        return "skip", rel, f"{type(e).__name__}: {e}"[:300]


def _require_python3(target_dir: Path) -> None:
    """Same file set as the Python backend: Joern also parses Python-2 sources, but the oracle
    cannot label them (README_RUN.md), so they are skipped here too."""
    meta = json.loads((target_dir / META_FILE).read_text(encoding="utf-8"))
    if meta.get("python3_parsable") is False:
        raise SyntaxError("not valid Python 3 (skipped, as by the Python backend)")


def _convert_joern_target(job: Tuple[str, str, str, Optional[int]]) -> Tuple[str, str, Any]:
    """Worker (separate process): import + save one Joern export directory."""
    rel, target_str, out_str, _ = job
    out_pt = Path(out_str)
    try:
        _require_python3(Path(target_str))
        G, _ = load_joern_target(Path(target_str))
        data = CPGGraphConverter.convert_to_pyg_data(G, out_pt.stem, rel, "joern")
        if data is None:
            raise ValueError("empty graph")
        tmp = out_pt.with_suffix(".pt.tmp")
        torch.save(data, tmp)
        os.replace(tmp, out_pt)
        return "ok", rel, _graph_entry(out_pt.stem, rel, out_pt, data, "joern")
    except (SyntaxError, ValueError, RecursionError, MemoryError, OSError, json.JSONDecodeError) as e:
        return "skip", rel, f"{type(e).__name__}: {e}"[:300]


class CPGGraphConverter:
    def __init__(self, raw_dir: Optional[Path] = None, stream_cleanup: bool = True,
                 backend: str = "python", max_file_kb: Optional[int] = None,
                 include_tests: bool = False, workers: int = 1):
        if backend not in ("python", "joern"):
            raise ValueError(f"Unknown backend '{backend}'")
        self.raw_dir = raw_dir or PROJECT_ROOT / "data" / "raw"
        self.stream_cleanup = stream_cleanup
        self.backend = backend
        self.max_file_kb = max_file_kb
        # test / migration files are excluded from every split (label_mapper), so by default no
        # graphs are built for them; --include-tests pairs with label_mapper --keep-tests
        self.include_tests = include_tests
        self.workers = max(1, workers)

    # ---- graph builders ---------------------------------------------------------
    @staticmethod
    def build_from_source(source: str, filename: str = "snippet.py") -> nx.DiGraph:
        """Python backend on a source string. Raises SyntaxError on invalid code."""
        return build_python_cpg(source, filename)

    def parse_raw_python_ast(self, py_path: Path) -> nx.DiGraph:
        """Backward-compatible name: Python-native CPG of a file; empty graph if unparsable."""
        try:
            source = Path(py_path).read_text(encoding="utf-8", errors="replace")
            return build_python_cpg(source, Path(py_path).name)
        except (SyntaxError, ValueError, RecursionError) as e:
            logger.warning(f"Cannot build CPG for {Path(py_path).name}: {e}")
            return nx.DiGraph()

    @staticmethod
    def build_networkx_graph_from_target(target_path: Path, slug: str = "") -> nx.DiGraph:
        """Joern backend on one export directory (kept for API compatibility)."""
        G, _ = load_joern_target(Path(target_path))
        return G

    # ---- PyG conversion -------------------------------------------------------------
    @staticmethod
    def convert_to_pyg_data(G: nx.DiGraph, graph_id: str, source_rel_path: str = "",
                            backend: str = "python") -> Optional[Data]:
        n = G.number_of_nodes()
        if n == 0:
            return None
        node_list = list(G.nodes())
        idx = {nid: i for i, nid in enumerate(node_list)}

        src, dst, etype = [], [], []
        for u, v, d in G.edges(data=True):
            for rel in edge_relations(d):
                src.append(idx[u])
                dst.append(idx[v])
                etype.append(CPG_EDGE_TYPES[rel])
        if src:
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr = torch.tensor(etype, dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0,), dtype=torch.long)

        x = torch.tensor(structural_features(G, node_list), dtype=torch.float32)
        assert x.shape == (n, STRUCT_DIM)

        attrs = [G.nodes[nid] for nid in node_list]
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=n)
        data.graph_id = graph_id
        data.source_file = source_rel_path
        data.backend = backend
        data.feature_schema = FEATURE_SCHEMA_VERSION
        data.node_ids = [str(nid) for nid in node_list]
        data.node_types = [canonical_node_label(a.get("label")) for a in attrs]
        data.node_codes = [str(a.get("code", "")) for a in attrs]
        data.node_names = [str(a.get("name", "")) for a in attrs]
        data.line_numbers = torch.tensor([int(a.get("line_number") or 1) for a in attrs], dtype=torch.long)
        data.end_lines = torch.tensor([int(a.get("end_line") or a.get("line_number") or 1) for a in attrs],
                                      dtype=torch.long)
        return data

    # ---- corpus processing -------------------------------------------------------------
    def _targets(self, cpg_json_dir: Path) -> Iterator[Tuple[str, Any]]:
        """Yields (source_rel_path, payload) for the active backend."""
        if self.backend == "python":
            for py in iter_python_files(self.raw_dir):
                rel = str(py.relative_to(self.raw_dir)).replace(os.sep, "/")
                if self.include_tests or not is_test_or_migration(rel):
                    yield rel, py
        else:
            for meta in sorted(cpg_json_dir.rglob(META_FILE)):
                rel = json.loads(meta.read_text(encoding="utf-8")).get("source")
                if rel and (self.include_tests or not is_test_or_migration(rel)):
                    yield rel, meta.parent

    def process_all(self, cpg_json_dir: Path, processed_dir: Path,
                    max_graphs: Optional[int] = None, overwrite: bool = False) -> dict:
        processed_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = processed_dir / "manifest.json"
        if manifest_path.exists() and not overwrite:
            try:
                old_backend = json.loads(manifest_path.read_text(encoding="utf-8")).get("backend")
            except (json.JSONDecodeError, AttributeError):
                old_backend = None
            if old_backend and old_backend != self.backend:
                # existing .pt files would be kept as "already present": a silent mix of backends
                raise SystemExit(f"{processed_dir} holds '{old_backend}' graphs; use another --processed-dir "
                                 f"(run_pipeline.sh --run-name) or --overwrite for the '{self.backend}' backend.")
        stats: Counter = Counter()
        graphs: List[dict] = []
        skipped: List[dict] = []

        pending: List[Tuple[str, str, str, Optional[int]]] = []
        for i, (rel, payload) in enumerate(self._targets(cpg_json_dir)):
            if max_graphs is not None and i >= max_graphs:
                break
            stats["evaluated"] += 1
            gid = slug_for(rel)
            out_pt = processed_dir / f"{gid}.pt"
            if out_pt.exists() and not overwrite:
                stats["already_present"] += 1
                continue
            if self.workers > 1:
                pending.append((rel, str(payload), str(out_pt), self.max_file_kb))
                continue
            try:
                if self.backend == "python":
                    py: Path = payload
                    if self.max_file_kb and py.stat().st_size > self.max_file_kb * 1024:
                        skipped.append({"source_file": rel, "reason": f"larger than {self.max_file_kb} KB"})
                        stats["skipped"] += 1
                        continue
                    source = py.read_text(encoding="utf-8", errors="replace")
                    G = build_python_cpg(source, py.name)
                else:
                    _require_python3(payload)
                    G, _ = load_joern_target(payload)
                data = self.convert_to_pyg_data(G, gid, rel, self.backend)
                if data is None:
                    raise ValueError("empty graph")
            except (SyntaxError, ValueError, RecursionError, json.JSONDecodeError) as e:
                skipped.append({"source_file": rel, "reason": f"{type(e).__name__}: {e}"[:300]})
                stats["skipped"] += 1
                logger.warning(f"[skip] {rel}: {type(e).__name__}: {e}")
                continue

            torch.save(data, out_pt)
            stats["converted"] += 1
            graphs.append(_graph_entry(gid, rel, out_pt, data, self.backend))
            if self.backend == "joern" and self.stream_cleanup:
                shutil.rmtree(payload, ignore_errors=True)
            if stats["converted"] % 200 == 0:
                logger.info(f"Converted {stats['converted']} graphs ...")
            del data
            gc.collect()

        if pending:
            logger.info(f"Building {len(pending)} graphs with {self.workers} worker processes ...")
            ctx = multiprocessing.get_context("spawn")      # torch + fork is unsafe
            worker = _convert_python_file if self.backend == "python" else _convert_joern_target
            targets = {job[0]: job[1] for job in pending}
            with ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx) as pool:
                for status, rel, payload in pool.map(worker, pending, chunksize=8):
                    if status == "ok":
                        graphs.append(payload)
                        stats["converted"] += 1
                        if self.backend == "joern" and self.stream_cleanup:
                            shutil.rmtree(targets[rel], ignore_errors=True)
                        if stats["converted"] % 500 == 0:
                            logger.info(f"Converted {stats['converted']} graphs ...")
                    else:
                        skipped.append({"source_file": rel, "reason": payload})
                        stats["skipped"] += 1
                        logger.warning(f"[skip] {rel}: {payload}")

        manifest = {"backend": self.backend, "feature_schema": FEATURE_SCHEMA_VERSION,
                    "include_tests": self.include_tests, "graphs": graphs, "skipped": skipped}
        manifest_path = processed_dir / "manifest.json"
        if manifest_path.exists() and not overwrite:
            # merge with an earlier (resumed) run
            try:
                old = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(old, dict) and old.get("backend") == self.backend:
                    seen = {g["graph_id"] for g in graphs}
                    graphs[:0] = [g for g in old.get("graphs", []) if g["graph_id"] not in seen]
                    skipped[:0] = old.get("skipped", [])
            except (json.JSONDecodeError, KeyError):
                pass
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        logger.info(f"Manifest: {len(graphs)} graphs, {len(skipped)} skipped -> {manifest_path}")
        return dict(stats)


def main() -> None:
    p = argparse.ArgumentParser(description="Nodus CPG -> PyG converter")
    p.add_argument("--backend", default="python", choices=["python", "joern"])
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cpg-dir", default="data/cpg_json", help="Joern exports (joern backend only)")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--max-graphs", type=int, default=None)
    p.add_argument("--max-file-kb", type=int, default=None, help="skip source files larger than this")
    p.add_argument("--overwrite", action="store_true", help="rebuild graphs that already exist")
    p.add_argument("--delete-json", action="store_true",
                   help="joern backend: delete each export after conversion (default: keep, so graphs can be "
                        "rebuilt without re-running Joern)")
    p.add_argument("--keep-json", action="store_true", help=argparse.SUPPRESS)   # old flag; keeping is the default
    p.add_argument("--include-tests", action="store_true",
                   help="also build graphs for test / migration files (needed by label_mapper --keep-tests)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="python backend: parallel worker processes")
    args = p.parse_args()

    conv = CPGGraphConverter(raw_dir=Path(args.raw_dir).resolve(), stream_cleanup=args.delete_json,
                             backend=args.backend, max_file_kb=args.max_file_kb,
                             include_tests=args.include_tests, workers=args.workers)
    stats = conv.process_all(Path(args.cpg_dir).resolve(), Path(args.processed_dir).resolve(),
                             max_graphs=args.max_graphs, overwrite=args.overwrite)
    logger.info(f"=== Conversion summary ({args.backend}) === {stats}")


if __name__ == "__main__":
    main()
