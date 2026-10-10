#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 2 / Step 1: Dataset Label Mapper (src/gnn/label_mapper.py)

Maps code-smell ground truth onto the node level of the PyG graphs produced in
Phase 1 (data/processed/*.pt) and writes labelled copies to data/labeled/.

Label sources (data/labels/):
  * pysmell_result_<Smell>.csv   - line-anchored metric candidates. A row is a
    *real* smell only when the chosen oracle column(s) ("experience-based",
    "statistics-based", "tuning machine") equal 1.
  * nodus_unified_smells.csv     - name-anchored manual labels (SmellyCodeDataset):
    class_name / method_name ("Entire Class" == whole class). Its line_number is a
    placeholder (=1), so spans are resolved from the raw source with `ast`.
    PySmell rows of the unified CSV are ignored (they are unfiltered metric rows
    and are taken from the raw PySmell CSVs with oracle filtering instead).

Mapping algorithm:
  1. Resolve each graph back to its raw Python file in data/raw/ (same slug rule
     as graph_converter.py: relative path, os.sep -> "_", without ".py").
  2. Convert every label into a closed line interval [start, end]:
       - line-anchored:  smallest def/class/lambda/statement that *starts* at the
         labelled line -> [lineno, end_lineno]; falls back to [line, line].
       - name-anchored:  class span, method span inside class, or module-level
         function span.
  3. Node i is smelly  <=>  line_numbers[i] lies in the union of intervals.
     Interval membership is computed vectorised with a difference array over the
     file's line range (O(L + N)), never with Python loops over nodes.

Outputs per graph (all on CPU, compact dtypes):
  y           float32 [N]               binary node target (1 = smelly)
  y_smell     bool    [N, NUM_SMELLS]   multi-hot node smell types (for later agents)
  y_graph     float32 [1, NUM_SMELLS]   original graph-level multi-hot target
  train_mask  bool    [N]
  val_mask    bool    [N]
"""

import argparse
import ast
import gc
import json
import logging
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.label_mapper")

# Keep in sync with src/data_prep/graph_converter.py SMELL_TYPES, extended with
# the PySmell-specific smells and the remaining SmellyCodeDataset categories.
SMELL_TYPES: List[str] = [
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
    "Complex Container Comprehension",
    "Long Message Chain",
    "Inappropriate Intimacy",
    "Duplicate Code",
    "Refused Bequest",
    "Feature Envy",
    "Data Class",
    "Unnecessary Comments",
    "Other",
]
SMELL_TO_IDX: Dict[str, int] = {s.lower(): i for i, s in enumerate(SMELL_TYPES)}
NUM_SMELLS = len(SMELL_TYPES)

PYSMELL_ORACLES = ["experience-based", "statistics-based", "tuning machine"]
ENTIRE_CLASS_TOKENS = {"", "nan", "none", "entire class", "class", "-"}


def smell_index(smell: str) -> int:
    return SMELL_TO_IDX.get(str(smell).strip().lower(), SMELL_TO_IDX["other"])


def pysmell_csv_to_smell(csv_path: Path) -> str:
    """'pysmell_result_LongTernaryConditionalExpression.csv' -> 'Long Ternary Conditional Expression'."""
    camel = csv_path.stem.replace("pysmell_result_", "")
    return re.sub(r"(?<!^)(?=[A-Z])", " ", camel).strip()


def normalise_path(p: str) -> str:
    """Lower-case, forward-slash, no drive letter - comparable across Windows/Linux paths."""
    p = str(p).strip().replace("\\", "/")
    p = re.sub(r"^[a-zA-Z]:", "", p)
    return re.sub(r"/+", "/", p).lower().strip("/")


# ----------------------------------------------------------------------------
# Label records
# ----------------------------------------------------------------------------
@dataclass
class LineLabel:
    path_key: str      # normalised path of the labelled source file
    line: int
    smell_idx: int


@dataclass
class NameLabel:
    path_key: str
    class_name: str
    method_name: str   # "" == entire class
    smell_idx: int


@dataclass
class LabelIndex:
    line_labels: Dict[str, List[LineLabel]] = field(default_factory=dict)  # keyed by basename
    name_labels: Dict[str, List[NameLabel]] = field(default_factory=dict)  # keyed by basename

    def add_line(self, lab: LineLabel) -> None:
        self.line_labels.setdefault(Path(lab.path_key).name, []).append(lab)

    def add_name(self, lab: NameLabel) -> None:
        self.name_labels.setdefault(Path(lab.path_key).name, []).append(lab)

    @staticmethod
    def _suffix_match(label_path: str, raw_rel: str) -> bool:
        """True when the label path and the raw relative path agree on their trailing components."""
        a, b = label_path.split("/"), raw_rel.split("/")
        k = min(2, len(a), len(b))  # filename + parent directory (when both exist)
        return a[-k:] == b[-k:]

    def for_file(self, raw_rel: str, mirror_unannotated: bool = True) -> Tuple[List[LineLabel], List[NameLabel]]:
        base = Path(raw_rel).name
        lines = [l for l in self.line_labels.get(base, []) if self._suffix_match(l.path_key, raw_rel)]
        names = [n for n in self.name_labels.get(base, []) if self._suffix_match(n.path_key, raw_rel)]
        # SmellyCodeDataset: the Unannotated copy has identical classes/methods but no smell
        # comments, so the name-anchored ground truth of the Annotated copy applies verbatim.
        if mirror_unannotated and not names and "/smellyunannotated/" in f"/{raw_rel}":
            twin = raw_rel.replace("smellyunannotated", "smellyannotated")
            names = [n for n in self.name_labels.get(base, []) if self._suffix_match(n.path_key, twin)]
        return lines, names


def load_pysmell_csvs(labels_dir: Path, oracle: str, index: LabelIndex) -> int:
    """Loads raw PySmell CSVs, keeping only rows flagged as smelly by the oracle."""
    added = 0
    for csv_path in sorted(labels_dir.glob("pysmell_result_*.csv")):
        smell = pysmell_csv_to_smell(csv_path)
        s_idx = smell_index(smell)
        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception as e:
            logger.warning(f"Skipping unreadable PySmell CSV {csv_path.name}: {e}")
            continue

        if "file" not in df.columns or "lineno" not in df.columns:
            logger.warning(f"{csv_path.name}: missing 'file'/'lineno' columns; skipped.")
            continue

        oracle_cols = [c for c in PYSMELL_ORACLES if c in df.columns]
        if not oracle_cols:
            logger.warning(f"{csv_path.name}: no oracle columns found; treating every row as smelly.")
            mask = np.ones(len(df), dtype=bool)
        else:
            flags = df[oracle_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() > 0
            if oracle == "any":
                mask = flags.any(axis=1)
            elif oracle == "all":
                mask = flags.all(axis=1)
            elif oracle == "majority":
                mask = flags.sum(axis=1) * 2 > flags.shape[1]
            else:
                if oracle not in oracle_cols:
                    raise ValueError(f"Oracle '{oracle}' not in {oracle_cols} for {csv_path.name}")
                mask = flags[:, oracle_cols.index(oracle)]

        sub = df.loc[mask, ["file", "lineno"]]
        linenos = pd.to_numeric(sub["lineno"], errors="coerce")
        for f, ln in zip(sub["file"].astype(str), linenos):
            if pd.isna(ln) or int(ln) < 1:
                continue
            index.add_line(LineLabel(normalise_path(f), int(ln), s_idx))
            added += 1
        logger.info(f"  {csv_path.name:<55} smell='{smell}' kept {int(mask.sum())}/{len(df)} rows")
    return added


def load_unified_csv(unified_csv: Path, index: LabelIndex) -> Tuple[int, int]:
    """Loads non-PySmell rows of the unified catalogue (name-anchored or line-anchored)."""
    if not unified_csv.exists():
        logger.warning(f"Unified labels CSV not found: {unified_csv}")
        return 0, 0
    df = pd.read_csv(unified_csv, low_memory=False, dtype=str).fillna("")
    df = df[df["dataset"].str.strip().str.lower() != "pysmell"]

    n_name = n_line = 0
    for row in df.itertuples(index=False):
        path_key = normalise_path(row.source_file)
        if not path_key:
            continue
        s_idx = smell_index(row.smell_type)
        try:
            line = int(float(row.line_number)) if row.line_number else 0
        except ValueError:
            line = 0
        cls = str(row.class_name).strip()
        meth = str(row.method_name).strip()
        if meth.lower() in ENTIRE_CLASS_TOKENS:
            meth = ""

        # line_number > 1 is a genuine anchor; 1 / missing is a placeholder -> resolve by name
        if line > 1:
            index.add_line(LineLabel(path_key, line, s_idx))
            n_line += 1
        elif cls or meth:
            index.add_name(NameLabel(path_key, cls, meth, s_idx))
            n_name += 1
    return n_name, n_line


# ----------------------------------------------------------------------------
# AST span resolution
# ----------------------------------------------------------------------------
class SourceSpans:
    """Pre-computes line spans of classes/functions/statements of a Python file."""

    SPAN_NODES = (ast.stmt, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                  ast.GeneratorExp, ast.IfExp, ast.List, ast.Dict, ast.Tuple, ast.Set)

    def __init__(self, source: str, filename: str):
        self.num_lines = max(1, source.count("\n") + 1)
        self.tree: Optional[ast.Module] = None
        try:
            self.tree = ast.parse(source, filename=filename)
        except SyntaxError as e:
            logger.warning(f"AST parse failed for {filename}: {e} (line labels only, no spans)")

        # line -> smallest (end-start) span starting on that line
        self.start_span: Dict[int, Tuple[int, int]] = {}
        # class name -> list of (start, end, {method: (s, e)})
        self.classes: Dict[str, List[Tuple[int, int, Dict[str, Tuple[int, int]]]]] = {}
        self.functions: Dict[str, List[Tuple[int, int]]] = {}
        if self.tree is not None:
            self._index()

    @staticmethod
    def _span(node: ast.AST) -> Tuple[int, int]:
        start = getattr(node, "lineno", 1)
        # include decorators in def/class spans
        decos = getattr(node, "decorator_list", None)
        if decos:
            start = min([start] + [getattr(d, "lineno", start) for d in decos])
        end = getattr(node, "end_lineno", None) or start
        return int(start), int(end)

    def _index(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, self.SPAN_NODES) and hasattr(node, "lineno"):
                s, e = int(node.lineno), int(getattr(node, "end_lineno", node.lineno) or node.lineno)
                prev = self.start_span.get(s)
                # Prefer def/class spans for their header line, else the widest statement
                # starting on the line (e.g. a whole message-chain expression statement).
                if prev is None or (e - s) > (prev[1] - prev[0]):
                    self.start_span[s] = (s, e)
            if isinstance(node, ast.ClassDef):
                methods: Dict[str, Tuple[int, int]] = {}
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods[child.name] = self._span(child)
                cs, ce = self._span(node)
                self.classes.setdefault(node.name, []).append((cs, ce, methods))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(node.name, []).append(self._span(node))

    def line_label_span(self, line: int) -> Tuple[int, int]:
        return self.start_span.get(line, (line, line))

    def name_label_spans(self, class_name: str, method_name: str) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        cls_entries = self.classes.get(class_name, [])
        if method_name:
            for _, _, methods in cls_entries:
                if method_name in methods:
                    spans.append(methods[method_name])
            if not spans:
                # Method may be module-level or nested; fall back to any function with that name
                spans.extend(self.functions.get(method_name, []))
            if not spans:
                # Unresolvable method -> attribute the smell to the owning class
                spans.extend((s, e) for s, e, _ in cls_entries)
        else:
            spans.extend((s, e) for s, e, _ in cls_entries)
        return spans


def intervals_to_line_mask(intervals: List[Tuple[int, int]], max_line: int) -> np.ndarray:
    """Union of closed intervals as a boolean array indexed by line (0..max_line) via a difference array."""
    diff = np.zeros(max_line + 2, dtype=np.int32)
    for s, e in intervals:
        s = max(0, min(int(s), max_line))
        e = max(s, min(int(e), max_line))
        diff[s] += 1
        diff[e + 1] -= 1
    return np.cumsum(diff[:-1]) > 0


# ----------------------------------------------------------------------------
# Mapper
# ----------------------------------------------------------------------------
class LabelMapper:
    def __init__(self, processed_dir: Path, raw_dir: Path, out_dir: Path, index: LabelIndex,
                 val_ratio: float, split_mode: str, seed: int):
        self.processed_dir = processed_dir
        self.raw_dir = raw_dir
        self.out_dir = out_dir
        self.index = index
        self.val_ratio = val_ratio
        self.split_mode = split_mode
        self.seed = seed
        self.slug_to_raw = self._build_raw_slug_index()

    @staticmethod
    def twin_key(graph_id: str) -> str:
        """Annotated/Unannotated copies of a file share one key -> identical split (no leakage)."""
        return re.sub(r"smelly(un)?annotated", "smelly_twin", graph_id.lower())

    def graph_rng(self, graph_id: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(self.twin_key(graph_id).encode("utf-8"))])

    def _build_raw_slug_index(self) -> Dict[str, Path]:
        mapping: Dict[str, Path] = {}
        if not self.raw_dir.exists():
            logger.warning(f"Raw directory {self.raw_dir} missing; spans cannot be resolved.")
            return mapping
        for py in self.raw_dir.rglob("*.py"):
            rel = py.relative_to(self.raw_dir)
            slug = str(rel.with_suffix("")).replace(os.sep, "_").replace("/", "_")
            mapping[slug] = py
            # graph_converter strips '.py' via str.replace -> also index that variant
            mapping[str(rel).replace(os.sep, "_").replace("/", "_").replace(".py", "")] = py
        return mapping

    def resolve_raw(self, graph_id: str, source_file: str) -> Optional[Path]:
        if graph_id in self.slug_to_raw:
            return self.slug_to_raw[graph_id]
        # Fall back to the cpg_json target path recorded by graph_converter
        sf = normalise_path(source_file)
        for slug, path in self.slug_to_raw.items():
            if sf.endswith(slug.lower()) or graph_id.lower().endswith(slug.lower()):
                return path
        return None

    def _split_masks(self, y: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        n = y.numel()
        if self.split_mode == "graph":
            graph_is_val = bool(rng.random() < self.val_ratio)
            val = torch.full((n,), graph_is_val, dtype=torch.bool)
            return ~val, val
        # Stratified node split: sample val_ratio of positives and of negatives independently
        val = np.zeros(n, dtype=bool)
        y_np = y.numpy() > 0.5
        for cls_mask in (y_np, ~y_np):
            idx = np.flatnonzero(cls_mask)
            if idx.size == 0:
                continue
            k = int(round(idx.size * self.val_ratio))
            if idx.size >= 2:
                k = min(max(k, 1), idx.size - 1)  # keep >=1 in each split when possible
            else:
                k = 0
            if k > 0:
                val[rng.choice(idx, size=k, replace=False)] = True
        val_t = torch.from_numpy(val)
        return ~val_t, val_t

    def label_graph(self, data, raw_py: Optional[Path], graph_id: str = "") -> Dict[str, int]:
        line_numbers = getattr(data, "line_numbers", None)
        if line_numbers is None:
            line_numbers = getattr(data, "LINE_NUMBER", None)
        if line_numbers is None:
            raise AttributeError("Graph has neither 'line_numbers' nor 'LINE_NUMBER' attribute.")
        line_numbers = torch.as_tensor(line_numbers, dtype=torch.long).view(-1).cpu()
        n = int(data.num_nodes)
        if line_numbers.numel() != n:
            raise ValueError(f"line_numbers has {line_numbers.numel()} entries but graph has {n} nodes.")

        y_smell = torch.zeros((n, NUM_SMELLS), dtype=torch.bool)
        stats = {"line_labels": 0, "name_labels": 0, "unresolved_names": 0}

        if raw_py is not None:
            raw_rel = normalise_path(str(raw_py.relative_to(self.raw_dir)))
            line_labs, name_labs = self.index.for_file(raw_rel)
            stats["line_labels"], stats["name_labels"] = len(line_labs), len(name_labs)

            if line_labs or name_labs:
                source = raw_py.read_text(encoding="utf-8", errors="replace")
                spans = SourceSpans(source, raw_py.name)

                per_smell: Dict[int, List[Tuple[int, int]]] = {}
                for lab in line_labs:
                    per_smell.setdefault(lab.smell_idx, []).append(spans.line_label_span(lab.line))
                for lab in name_labs:
                    res = spans.name_label_spans(lab.class_name, lab.method_name)
                    if not res:
                        stats["unresolved_names"] += 1
                        continue
                    per_smell.setdefault(lab.smell_idx, []).extend(res)

                max_line = max(spans.num_lines, int(line_numbers.max().item()) if n else 1)
                clamped = line_numbers.clamp(min=0, max=max_line).numpy()
                for s_idx, intervals in per_smell.items():
                    line_mask = intervals_to_line_mask(intervals, max_line)
                    y_smell[:, s_idx] = torch.from_numpy(line_mask[clamped])

        y = y_smell.any(dim=1).to(torch.float32)

        # Preserve the Phase-1 graph-level target under a new name; `y` becomes node-level.
        if getattr(data, "y", None) is not None and data.y.dim() == 2 and data.y.size(0) == 1:
            data.y_graph = data.y.to(torch.float32)
        data.y = y
        data.y_smell = y_smell

        data.train_mask, data.val_mask = self._split_masks(y, self.graph_rng(graph_id or str(getattr(data, "graph_id", ""))))

        stats["num_nodes"] = n
        stats["pos_nodes"] = int(y.sum().item())
        return stats

    def run(self) -> Dict[str, int]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pt_files = sorted(p for p in self.processed_dir.glob("*.pt"))
        if not pt_files:
            raise FileNotFoundError(f"No .pt files in {self.processed_dir}. Run graph_converter.py first.")

        totals = {"graphs": 0, "labelled_graphs": 0, "nodes": 0, "pos_nodes": 0,
                  "unresolved_raw": 0, "unresolved_names": 0, "failed": 0}
        manifest = []
        for pt in pt_files:
            try:
                data = torch.load(pt, map_location="cpu", weights_only=False)
                graph_id = str(getattr(data, "graph_id", pt.stem))
                raw_py = self.resolve_raw(graph_id, str(getattr(data, "source_file", "")))
                if raw_py is None:
                    totals["unresolved_raw"] += 1
                    logger.warning(f"[{graph_id}] raw source not found; all nodes labelled clean.")

                stats = self.label_graph(data, raw_py, graph_id)
                torch.save(data, self.out_dir / pt.name)

                totals["graphs"] += 1
                totals["nodes"] += stats["num_nodes"]
                totals["pos_nodes"] += stats["pos_nodes"]
                totals["unresolved_names"] += stats["unresolved_names"]
                if stats["pos_nodes"] > 0:
                    totals["labelled_graphs"] += 1
                manifest.append({
                    "graph_id": graph_id,
                    "file": pt.name,
                    "raw_source": str(raw_py) if raw_py else None,
                    "num_nodes": stats["num_nodes"],
                    "pos_nodes": stats["pos_nodes"],
                    "train_nodes": int(data.train_mask.sum()),
                    "val_nodes": int(data.val_mask.sum()),
                    "line_labels": stats["line_labels"],
                    "name_labels": stats["name_labels"],
                })
                logger.info(f"[{graph_id}] nodes={stats['num_nodes']} smelly={stats['pos_nodes']} "
                            f"(line-labels={stats['line_labels']}, name-labels={stats['name_labels']})")
                del data
            except Exception as e:
                totals["failed"] += 1
                logger.error(f"Failed to label {pt.name}: {e}", exc_info=True)
            finally:
                gc.collect()

        with open(self.out_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump({"smell_types": SMELL_TYPES, "split_mode": self.split_mode,
                       "val_ratio": self.val_ratio, "graphs": manifest}, f, indent=2)
        return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodus Phase 2 - node-level smell label mapper")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument("--unified-csv", default="data/labels/nodus_unified_smells.csv")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/labeled")
    parser.add_argument("--pysmell-oracle", default="any",
                        choices=["any", "all", "majority"] + PYSMELL_ORACLES,
                        help="Which PySmell detector column(s) define a true smell.")
    parser.add_argument("--split-mode", default="node", choices=["node", "graph"],
                        help="node: stratified per-graph node split; graph: whole graphs go to train or val.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio must be in (0, 1)")

    index = LabelIndex()
    logger.info("Loading PySmell label CSVs ...")
    n_py = load_pysmell_csvs(Path(args.labels_dir), args.pysmell_oracle, index)
    logger.info("Loading unified label catalogue ...")
    n_name, n_line = load_unified_csv(Path(args.unified_csv), index)
    logger.info(f"Label index: {n_py} PySmell line labels, {n_line} unified line labels, "
                f"{n_name} name-anchored labels.")

    mapper = LabelMapper(Path(args.processed_dir), Path(args.raw_dir), Path(args.out_dir), index,
                         args.val_ratio, args.split_mode, args.seed)
    totals = mapper.run()

    ratio = totals["pos_nodes"] / max(1, totals["nodes"])
    logger.info("=== Label Mapping Summary ===")
    logger.info(f"Graphs labelled:          {totals['graphs']} (failed: {totals['failed']})")
    logger.info(f"Graphs with smelly nodes: {totals['labelled_graphs']}")
    logger.info(f"Nodes total / smelly:     {totals['nodes']} / {totals['pos_nodes']} ({ratio:.2%})")
    logger.info(f"Unresolved raw sources:   {totals['unresolved_raw']}")
    logger.info(f"Unresolved name labels:   {totals['unresolved_names']}")
    if totals["pos_nodes"] == 0:
        logger.warning("No smelly nodes found. The PySmell CSVs reference external projects (e.g. tornado); "
                       "make sure the labelled source files exist under data/raw/.")


if __name__ == "__main__":
    main()
