#!/usr/bin/env python3
"""
Nodus - node-level label mapper (src/gnn/label_mapper.py).

Projects code-smell findings onto CPG nodes and assigns leakage-free data splits.

Label sources
-------------
1. Auto-Oracle CSV (data/labels/nodus_unified_smells.csv) - line-anchored tool findings,
   canonicalised by src/common/smells.py. Only *design* smells become positives unless
   --include-hygiene is given (magic numbers, naming rules ... are not design smells).
2. SmellyCodeDataset expert ground truth (data/labels/smellycodedataset_cleaned_groundtruth.csv)
   - name-anchored (class / method) manual annotations. Graphs of
   SmellyCodeDataset/Python/** form a separate EXPERT split: never trained on, used only
   as an independent, human-annotated test set.
3. PySmell CSVs - only applied to files of a PySmell subject checked out at the *exact
   release* PySmell analysed (data/raw/pysmell@<subject>/, see fetch_repo.py
   --pysmell-subjects). Applying them to today's django/numpy/scipy (as Phase 4 did)
   attaches 2015 line numbers to unrelated 2026 code.

Projection (scope-aware, see SmellSpec.scope)
---------------------------------------------
  class      -> innermost enclosing class          function -> innermost enclosing def
  signature  -> header lines of the def/class      statement -> innermost enclosing statement
                                                               (def/class header only)
  module     -> skipped (not node-localisable)
A node is positive for an interval iff its own line span lies *inside* the interval, so
containers (FILE, the class around a smelly method, ...) are not marked smelly.

Splits (no node-level leakage by default)
-----------------------------------------
  --split-mode graph (default)  whole files -> train / val / test (hash of file id,
                                Annotated/Unannotated twins grouped)
  --split-mode repo             --test-repos / --val-repos hold out entire repositories
  --split-mode node             legacy per-node split (leaks; kept only for comparison)
Test and migration files are excluded from every split by default (--keep-tests to keep):
the Pylint/Flake8/AST oracles skip them, so their negatives would be unreliable.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import logging
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corpus import is_test_or_migration, normalise_path  # noqa: E402,F401  (re-exported)
from src.common.smells import (  # noqa: E402
    DESIGN_SMELL_TO_IDX, DESIGN_SMELL_TYPES, NUM_DESIGN_SMELLS, SMELL_SPECS, canonical_smell,
    classify_oracle_record, spec,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.label_mapper")

EXPERT_PREFIX = "smellycodedataset/python/"
PYSMELL_REPO_PREFIX = "pysmell@"
PYSMELL_ORACLES = ["experience-based", "statistics-based", "tuning machine"]
ENTIRE_CLASS_TOKENS = {"", "nan", "none", "entire class", "class", "-"}
SPLITS = ("train", "val", "test", "expert")
LABEL_MODES = ("anchor", "containment")
# anchor mode: entity-level smells are attached to the definition node of the entity
ANCHOR_TYPES = {"function": ["METHOD"], "class": ["TYPE_DECL"], "signature": ["METHOD", "TYPE_DECL"]}
EXPERT_ANCHOR_TYPES = ["METHOD", "TYPE_DECL"]


def pysmell_rel(subject: str, tail: str) -> str:
    """Maps a PySmell path (``subject_raw/<subj>/<subj>/<repo-relative>``) to the corpus key of
    the version-matched checkout ``data/raw/pysmell@<subj>/<repo-relative>``. PySmell stored each
    subject's repository root one directory below ``subject_raw/<subj>/``."""
    subj = subject.lower()
    tail = normalise_path(tail)
    if tail.startswith(subj + "/"):
        tail = tail[len(subj) + 1:]
    return f"{PYSMELL_REPO_PREFIX}{subj}/{tail}"


def canonical_repo_path(rel: str) -> str:
    """``pysmell@django/x.py`` -> ``django/x.py``: an old release of a repository shares the split
    of the current checkout, otherwise near-identical files would sit on both sides of it."""
    r = normalise_path(rel)
    return r[len(PYSMELL_REPO_PREFIX):] if r.startswith(PYSMELL_REPO_PREFIX) else r


# ---------------------------------------------------------------------------
# Label records
# ---------------------------------------------------------------------------
@dataclass
class LineLabel:
    line: int
    smell: str


@dataclass
class NameLabel:
    class_name: str
    method_name: str
    smell: str


class LabelIndex:
    """Labels keyed by exact normalised source path (relative to data/raw)."""

    def __init__(self) -> None:
        self.lines: Dict[str, List[LineLabel]] = defaultdict(list)
        self.names: Dict[str, List[NameLabel]] = defaultdict(list)
        self.expert_by_class: Dict[str, List[NameLabel]] = defaultdict(list)

    def for_file(self, rel: str) -> Tuple[List[LineLabel], List[NameLabel]]:
        key = normalise_path(rel)
        return self.lines.get(key, []), self.names.get(key, [])


def load_oracle_csv(path: Path, index: LabelIndex, include_hygiene: bool) -> Counter:
    stats: Counter = Counter()
    if not path.exists():
        logger.warning(f"Auto-Oracle CSV not found: {path}")
        return stats
    df = pd.read_csv(path, dtype=str, low_memory=False).fillna("")
    for row in df.itertuples(index=False):
        smell = classify_oracle_record(row.dataset, row.description,
                                       getattr(row, "legacy_smell_type", "") or row.smell_type)
        s = spec(smell)
        if s.scope == "module":
            stats["module_scope_skipped"] += 1
            continue
        if not s.design and not include_hygiene:
            stats["hygiene_skipped"] += 1
            continue
        rel = normalise_path(row.source_file or row.file_path)
        try:
            line = int(float(row.line_number or 0))
        except ValueError:
            line = 0
        if line >= 1:
            index.lines[rel].append(LineLabel(line, smell))
            stats["line_labels"] += 1
        elif row.class_name or row.method_name:
            meth = "" if str(row.method_name).strip().lower() in ENTIRE_CLASS_TOKENS else row.method_name
            index.names[rel].append(NameLabel(row.class_name.strip(), meth.strip(), smell))
            stats["name_labels"] += 1
    return stats


def load_expert_csv(path: Path, index: LabelIndex) -> Counter:
    """SmellyCodeDataset ground truth: rows are (Language, Class, Code Smell, Method)."""
    stats: Counter = Counter()
    if not path.exists():
        logger.warning(f"Expert ground truth not found: {path}")
        return stats
    df = pd.read_csv(path, dtype=str).fillna("")
    for row in df.to_dict("records"):
        if str(row.get("Language", "")).strip().lower() != "python":
            continue
        smell = canonical_smell(row.get("Code Smell", ""))
        s = SMELL_SPECS[smell]
        if not s.design or s.scope == "module":
            stats["non_design_or_module"] += 1
            continue
        cls = str(row.get("Class", "")).strip()
        meth = str(row.get("Method", "")).strip()
        if meth.lower() in ENTIRE_CLASS_TOKENS:
            meth = ""
        index.expert_by_class[cls].append(NameLabel(cls, meth, smell))
        stats["expert_labels"] += 1
    return stats


def load_pysmell_csvs(labels_dir: Path, index: LabelIndex, oracle: str) -> Counter:
    """PySmell findings, re-keyed to data/raw/pysmell@<subject>/<path> (version-matched checkouts)."""
    stats: Counter = Counter()
    for csv_path in sorted(labels_dir.glob("pysmell_result_*.csv")):
        smell = canonical_smell(csv_path.stem.replace("pysmell_result_", ""))
        df = pd.read_csv(csv_path, low_memory=False)
        cols = [c for c in PYSMELL_ORACLES if c in df.columns]
        flags = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() > 0
        if oracle == "any":
            mask = flags.any(axis=1)
        elif oracle == "all":
            mask = flags.all(axis=1)
        elif oracle == "majority":
            mask = flags.sum(axis=1) * 2 > flags.shape[1]
        else:
            mask = flags[:, cols.index(oracle)]
        for subj, f, ln in zip(df.loc[mask, "subject"], df.loc[mask, "file"], df.loc[mask, "lineno"]):
            p = normalise_path(f)
            marker = f"subject_raw/{str(subj).lower()}/"
            if marker not in p or pd.isna(ln):
                stats["unmappable"] += 1
                continue
            rel = pysmell_rel(str(subj), p.split(marker, 1)[1])
            index.lines[rel].append(LineLabel(int(ln), smell))
            stats["line_labels"] += 1
    return stats


# ---------------------------------------------------------------------------
# AST span resolution
# ---------------------------------------------------------------------------
class SourceSpans:
    def __init__(self, source: str, filename: str):
        self.tree: Optional[ast.Module] = None
        try:
            self.tree = ast.parse(source, filename=filename)
        except (SyntaxError, ValueError) as e:
            logger.warning(f"AST parse failed for {filename}: {e}")
        self.stmts: List[Tuple[int, int, ast.stmt]] = []
        self.defs: List[Tuple[int, int, ast.AST]] = []
        self.classes: Dict[str, List[Tuple[int, int, Dict[str, Tuple[int, int]]]]] = defaultdict(list)
        self.functions: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        if self.tree is not None:
            self._index()

    @staticmethod
    def span(node: ast.AST) -> Tuple[int, int]:
        s = getattr(node, "lineno", 1)
        decos = getattr(node, "decorator_list", None)
        if decos:
            s = min([s] + [d.lineno for d in decos])
        return int(s), int(getattr(node, "end_lineno", None) or s)

    @classmethod
    def header(cls, node: ast.AST) -> Tuple[int, int]:
        s, e = cls.span(node)
        body = getattr(node, "body", None)
        if body:
            first = body[0]
            e = max(node.lineno, getattr(first, "lineno", node.lineno) - 1)
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                e = max(e, node.lineno)            # docstring is not part of the signature
        return s, max(s, min(e, cls.span(node)[1]))

    def _index(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.stmt):
                s, e = self.span(node)
                self.stmts.append((s, e, node))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s, e = self.span(node)
                self.defs.append((s, e, node))
            if isinstance(node, ast.ClassDef):
                methods = {c.name: self.span(c) for c in node.body
                           if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))}
                s, e = self.span(node)
                self.classes[node.name].append((s, e, methods))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[node.name].append(self.span(node))

    @staticmethod
    def _innermost(items: Sequence[Tuple[int, int, ast.AST]], line: int, kinds=None):
        best = None
        for s, e, n in items:
            if s <= line <= e and (kinds is None or isinstance(n, kinds)):
                if best is None or (e - s) < (best[1] - best[0]) or \
                        ((e - s) == (best[1] - best[0]) and s >= best[0]):
                    best = (s, e, n)
        return best

    def project(self, line: int, scope: str) -> Optional[Tuple[int, int]]:
        if self.tree is None:
            return (line, line) if scope == "statement" else None
        if scope == "class":
            hit = self._innermost(self.defs, line, ast.ClassDef)
            return hit[:2] if hit else None
        if scope == "function":
            hit = self._innermost(self.defs, line, (ast.FunctionDef, ast.AsyncFunctionDef))
            return hit[:2] if hit else None
        if scope == "signature":
            hit = self._innermost(self.defs, line)
            return self.header(hit[2]) if hit else None
        if scope == "statement":
            hit = self._innermost(self.stmts, line)
            if hit is None:
                return None
            if isinstance(hit[2], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return self.header(hit[2])
            return hit[:2]
        return None

    def name_spans(self, class_name: str, method_name: str) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        entries = self.classes.get(class_name, [])
        if method_name:
            for _, _, methods in entries:
                if method_name in methods:
                    out.append(methods[method_name])
            if not out and not class_name:
                out.extend(self.functions.get(method_name, []))
        else:
            out.extend((s, e) for s, e, _ in entries)
        return out


# ---------------------------------------------------------------------------
# Mapper
# ---------------------------------------------------------------------------
class LabelMapper:
    def __init__(self, processed_dir: Path, raw_dir: Path, out_dir: Path, index: LabelIndex,
                 split_mode: str = "graph", val_ratio: float = 0.15, test_ratio: float = 0.15,
                 test_repos: Sequence[str] = (), val_repos: Sequence[str] = (),
                 keep_tests: bool = False, seed: int = 42, label_mode: str = "anchor"):
        if label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode must be one of {LABEL_MODES}")
        # anchor (default): class / function / signature smells mark the entity's definition
        #   node; statement smells mark the nodes of that statement.
        # containment: every node inside the smelly interval (Phase-4-style; with Long Method /
        #   Large Class this marks ~75% of all nodes and the task degenerates to "inside a big
        #   function?", which a size rule already answers).
        self.label_mode = label_mode
        self.processed_dir, self.raw_dir, self.out_dir = processed_dir, raw_dir, out_dir
        self.index = index
        self.split_mode = split_mode
        self.val_ratio, self.test_ratio = val_ratio, test_ratio
        self.test_repos = {r.lower() for r in test_repos}
        self.val_repos = {r.lower() for r in val_repos}
        self.keep_tests = keep_tests
        self.seed = seed
        self._legacy_slugs: Optional[Dict[str, Tuple[str, Path]]] = None

    @staticmethod
    def twin_key(rel: str) -> str:
        return re.sub(r"smelly(un)?annotated", "smelly_twin", canonical_repo_path(rel))

    def _hash01(self, key: str) -> float:
        return zlib.crc32(f"{self.seed}:{key}".encode("utf-8")) / 0xFFFFFFFF

    def assign_split(self, rel: str) -> Optional[str]:
        r = normalise_path(rel)
        if r.startswith(EXPERT_PREFIX):
            return "expert"
        if not self.keep_tests and is_test_or_migration(r):
            return None
        repo = canonical_repo_path(r).split("/", 1)[0]
        if self.split_mode == "repo":
            if repo in self.test_repos:
                return "test"
            if repo in self.val_repos:
                return "val"
            if not self.val_repos:   # carve validation files out of the training repositories
                return "val" if self._hash01(self.twin_key(r)) < self.val_ratio else "train"
            return "train"
        u = self._hash01(self.twin_key(r))
        if u < self.test_ratio:
            return "test"
        if u < self.test_ratio + self.val_ratio:
            return "val"
        return "train"

    def _node_split(self, y: torch.Tensor, rel: str) -> Dict[str, torch.Tensor]:
        n = y.numel()
        rng = np.random.default_rng([self.seed, zlib.crc32(self.twin_key(rel).encode())])
        assign = np.zeros(n, dtype=np.int8)            # 0 train, 1 val, 2 test
        y_np = y.numpy() > 0.5
        for cls in (y_np, ~y_np):
            idx = rng.permutation(np.flatnonzero(cls))
            k_test = int(round(idx.size * self.test_ratio))
            k_val = int(round(idx.size * self.val_ratio))
            assign[idx[:k_test]] = 2
            assign[idx[k_test:k_test + k_val]] = 1
        return {"train": torch.from_numpy(assign == 0), "val": torch.from_numpy(assign == 1),
                "test": torch.from_numpy(assign == 2), "expert": torch.zeros(n, dtype=torch.bool)}

    def label_graph(self, data, rel: str, raw_py: Optional[Path], split: Optional[str]) -> Dict[str, int]:
        n = int(data.num_nodes)
        starts = torch.as_tensor(data.line_numbers, dtype=torch.long).view(-1).numpy()
        ends_attr = getattr(data, "end_lines", None)
        ends = torch.as_tensor(ends_attr, dtype=torch.long).view(-1).numpy() if ends_attr is not None else starts
        y_smell = np.zeros((n, NUM_DESIGN_SMELLS), dtype=bool)
        hygiene = np.zeros(n, dtype=bool)
        st: Counter = Counter()

        if raw_py is not None and raw_py.exists():
            intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
            spans: Optional[SourceSpans] = None

            def get_spans() -> SourceSpans:
                nonlocal spans
                if spans is None:
                    spans = SourceSpans(raw_py.read_text(encoding="utf-8", errors="replace"), raw_py.name)
                return spans

            if split == "expert":
                sp = get_spans()
                for cls in sp.classes:
                    for lab in self.index.expert_by_class.get(cls, []):
                        res = sp.name_spans(lab.class_name, lab.method_name)
                        if res:
                            intervals[lab.smell].extend(res)
                            st["expert_labels"] += 1
                        else:
                            st["unresolved"] += 1
            else:
                line_labs, name_labs = self.index.for_file(rel)
                if line_labs or name_labs:
                    sp = get_spans()
                    for lab in line_labs:
                        iv = sp.project(lab.line, spec(lab.smell).scope)
                        if iv:
                            intervals[lab.smell].append(iv)
                            st["line_labels"] += 1
                        else:
                            st["unresolved"] += 1
                    for lab in name_labs:
                        res = sp.name_spans(lab.class_name, lab.method_name)
                        if res:
                            intervals[lab.smell].extend(res)
                            st["name_labels"] += 1
                        else:
                            st["unresolved"] += 1

            types = np.asarray(getattr(data, "node_types", None) or ["UNKNOWN"] * n)
            for smell, ivs in intervals.items():
                col = np.zeros(n, dtype=bool)
                scope = spec(smell).scope
                # expert labels name an entity ("class Shop", "Shop.__init__"), whatever the smell's
                # usual scope, so in anchor mode they always mark that entity's definition node
                anchor_types = (EXPERT_ANCHOR_TYPES if split == "expert" else ANCHOR_TYPES.get(scope))
                for s, e in set(ivs):
                    if self.label_mode == "anchor" and anchor_types:
                        # the smelly *entity*: its METHOD / TYPE_DECL node (same span as the AST def;
                        # a signature interval is the header, so only the start has to match)
                        hit = np.isin(types, anchor_types) & (starts == s)
                        hit &= (ends >= e) if (scope == "signature" and split != "expert") else (ends == e)
                        if not hit.any():
                            st["anchor_missing"] += 1
                        col |= hit
                    else:
                        col |= (starts >= s) & (ends <= e)
                k = DESIGN_SMELL_TO_IDX.get(smell)
                if k is not None:
                    y_smell[:, k] |= col
                else:                  # hygiene finding kept via --include-hygiene: binary target only
                    hygiene |= col

        y = y_smell.any(axis=1) | hygiene
        data.y = torch.from_numpy(y.astype(np.float32))
        data.y_smell = torch.from_numpy(y_smell)

        if self.split_mode == "node" and split in ("train", "val", "test"):
            masks = self._node_split(data.y, rel)
        else:
            masks = {s: torch.full((n,), split == s, dtype=torch.bool) for s in SPLITS}
        data.train_mask, data.val_mask = masks["train"], masks["val"]
        data.test_mask, data.expert_mask = masks["test"], masks["expert"]
        data.split = split or "excluded"
        data.label_mode = self.label_mode
        st["num_nodes"], st["pos_nodes"] = n, int(y.sum())
        return dict(st)

    def _resolve_raw(self, data, pt: Path) -> Tuple[str, Optional[Path]]:
        rel = str(getattr(data, "source_file", "") or "")
        if rel and (self.raw_dir / rel).exists():
            return rel.replace(os.sep, "/"), self.raw_dir / rel
        # legacy (Phase-4) graphs stored a cpg_json path / slug: last resort, exact slug match
        if self._legacy_slugs is None:
            self._legacy_slugs = {}
            for py in self.raw_dir.rglob("*.py"):
                r = str(py.relative_to(self.raw_dir)).replace(os.sep, "/")
                self._legacy_slugs.setdefault(r[:-3].replace("/", "_"), (r, py))
                self._legacy_slugs.setdefault(r[:-3].replace("/", "__"), (r, py))
        hit = self._legacy_slugs.get(str(getattr(data, "graph_id", pt.stem)))
        return hit if hit else (rel, None)

    def run(self) -> Dict[str, int]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pts = sorted(self.processed_dir.glob("*.pt"))
        if not pts:
            raise FileNotFoundError(f"No .pt files in {self.processed_dir}. Run graph_converter.py first.")
        totals: Counter = Counter()
        per_split: Dict[str, Counter] = defaultdict(Counter)
        per_smell: Counter = Counter()
        manifest = []
        matched: set = set()
        for pt in pts:
            try:
                data = torch.load(pt, map_location="cpu", weights_only=False)
                rel, raw_py = self._resolve_raw(data, pt)
                matched.add(normalise_path(rel))
                if raw_py is None:
                    totals["unresolved_raw"] += 1
                split = self.assign_split(rel) if rel else None
                st = self.label_graph(data, rel, raw_py, split)
                torch.save(data, self.out_dir / pt.name)
                key = split or "excluded"
                per_split[key]["graphs"] += 1
                per_split[key]["nodes"] += st["num_nodes"]
                per_split[key]["pos_nodes"] += st["pos_nodes"]
                for k, name in enumerate(DESIGN_SMELL_TYPES):
                    c = int(data.y_smell[:, k].sum())
                    if c:
                        per_smell[name] += c
                for k in ("line_labels", "name_labels", "expert_labels", "unresolved", "anchor_missing"):
                    totals[k] += st.get(k, 0)
                manifest.append({"graph_id": str(getattr(data, "graph_id", pt.stem)), "file": pt.name,
                                 "source_file": rel, "repo": rel.split("/", 1)[0] if rel else "",
                                 "split": key, "num_nodes": st["num_nodes"], "pos_nodes": st["pos_nodes"]})
                del data
            except Exception as e:  # noqa: BLE001 - one bad graph must not stop the corpus
                totals["failed"] += 1
                logger.error(f"Failed to label {pt.name}: {e}", exc_info=True)
            finally:
                gc.collect()

        # Labels whose file has no graph never reach training. A few are expected (Python-2
        # files, files over --max-file-kb); many mean a path-format mismatch between tools.
        labelled = set(self.index.lines) | set(self.index.names)
        skipped = set()
        try:
            man = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
            if isinstance(man, dict):
                skipped = {normalise_path(x["source_file"]) for x in man.get("skipped", [])}
        except (OSError, json.JSONDecodeError, KeyError):
            pass
        orphans = sorted(labelled - matched)
        why: Dict[str, List[str]] = defaultdict(list)
        for o in orphans:
            if o in skipped:
                why["unparsable_or_too_large"].append(o)       # e.g. Python-2 sources
            elif not self.keep_tests and is_test_or_migration(o):
                why["test_or_migration"].append(o)             # excluded from every split by design
            elif any(part.startswith(".") for part in o.split("/")[:-1]):
                why["hidden_directory"].append(o)              # e.g. numpy/.spin (tool config)
            else:
                why["unmatched"].append(o)
        totals["label_files"] = len(labelled)
        for k, v in why.items():
            totals[f"label_files_without_graph_{k}"] = len(v)
        logger.info(f"Labelled files without a graph: { {k: len(v) for k, v in why.items()} } of {len(labelled)}")
        if why["unmatched"]:
            share = len(why["unmatched"]) / max(1, len(labelled))
            (logger.warning if share > 0.02 else logger.info)(
                f"{len(why['unmatched'])} labelled files ({share:.1%}) match no graph, e.g. {why['unmatched'][:5]}")

        summary = {
            "label_mode": self.label_mode,
            "split_mode": self.split_mode, "val_ratio": self.val_ratio, "test_ratio": self.test_ratio,
            "test_repos": sorted(self.test_repos), "val_repos": sorted(self.val_repos),
            "keep_tests": self.keep_tests, "seed": self.seed,
            "smell_types": DESIGN_SMELL_TYPES,
            "splits": {k: dict(v) for k, v in per_split.items()},
            "positive_nodes_per_smell": dict(per_smell.most_common()),
            "totals": dict(totals),
            "graphs": manifest,
        }
        with open(self.out_dir / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        for k, v in summary["splits"].items():
            rate = v["pos_nodes"] / max(1, v["nodes"])
            logger.info(f"  split {k:<9} graphs={v['graphs']:>5} nodes={v['nodes']:>9} positive={rate:.2%}")
        return dict(totals)

    def relabel_in_place(self, graph_dir: Path, splits: Sequence[str]) -> Counter:
        """Re-project labels onto already-embedded graphs of the given splits (their ``split``
        attribute is kept). Used after a labelling fix that only touches evaluation splits, e.g.
        the expert anchoring, so existing checkpoints can be re-scored without retraining."""
        stats: Counter = Counter()
        pos_by_file: Dict[str, int] = {}
        for pt in sorted(Path(graph_dir).glob("*.pt")):
            data = torch.load(pt, map_location="cpu", weights_only=False)
            split = str(getattr(data, "split", ""))
            if split not in splits:
                continue
            rel, raw_py = self._resolve_raw(data, pt)
            st = self.label_graph(data, rel, raw_py, split)
            tmp = pt.with_suffix(".pt.tmp")
            torch.save(data, tmp)
            os.replace(tmp, pt)
            pos_by_file[pt.name] = int(st.get("pos_nodes", 0))
            stats["graphs"] += 1
            for k in ("num_nodes", "pos_nodes", "expert_labels", "line_labels", "name_labels",
                      "unresolved", "anchor_missing"):
                stats[k] += st.get(k, 0)
        logger.info(f"Relabelled {stats['graphs']} graphs of {list(splits)} in {graph_dir}: {dict(stats)}")
        self._update_manifest(Path(graph_dir) / "manifest.json", pos_by_file, splits, stats)
        return stats

    @staticmethod
    def _update_manifest(path: Path, pos_by_file: Dict[str, int], splits: Sequence[str],
                         stats: Optional[Counter] = None) -> None:
        """Keeps manifest.json (per-graph and per-split positive counts) in step with relabelled
        graphs. ``totals`` stays the record of the full labelling run; the relabel's own counts
        (e.g. anchor_missing of the relabelled splits) are logged under ``relabelled``."""
        if not path.exists() or not pos_by_file:
            return
        m = json.loads(path.read_text(encoding="utf-8"))
        for g in m.get("graphs", []):
            if g.get("file") in pos_by_file:
                g["pos_nodes"] = pos_by_file[g["file"]]
        for s in splits:
            if s in m.get("splits", {}):
                m["splits"][s]["pos_nodes"] = sum(g.get("pos_nodes", 0) for g in m["graphs"] if g.get("split") == s)
        m.setdefault("relabelled", []).append({"splits": list(splits), "graphs": len(pos_by_file),
                                               **({"stats": dict(stats)} if stats else {})})
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        logger.info(f"Updated {path}: " + ", ".join(f"{s} pos_nodes={m['splits'][s]['pos_nodes']}"
                                                   for s in splits if s in m.get("splits", {})))


def main() -> None:
    p = argparse.ArgumentParser(description="Nodus node-level smell label mapper")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--labels-dir", default="data/labels")
    p.add_argument("--unified-csv", default="data/labels/nodus_unified_smells.csv")
    p.add_argument("--expert-csv", default="data/labels/smellycodedataset_cleaned_groundtruth.csv")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/labeled")
    p.add_argument("--split-mode", default="graph", choices=["graph", "repo", "node"])
    p.add_argument("--label-mode", default="anchor", choices=list(LABEL_MODES),
                   help="anchor: entity smells on the definition node (default); containment: every node inside")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--test-repos", nargs="*", default=[], help="repo mode: repositories held out for test")
    p.add_argument("--val-repos", nargs="*", default=[], help="repo mode: repositories held out for validation")
    p.add_argument("--include-hygiene", action="store_true", help="also count hygiene findings as positives")
    p.add_argument("--keep-tests", action="store_true", help="keep test/migration files in the splits")
    p.add_argument("--use-pysmell", action="store_true",
                   help="apply PySmell CSVs to version-matched checkouts under data/raw/pysmell@<subject>/")
    p.add_argument("--pysmell-oracle", default="any", choices=["any", "all", "majority"] + PYSMELL_ORACLES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--relabel-dir", default=None,
                   help="re-project labels in place on graphs in this directory (e.g. data/embedded) "
                        "for the splits in --relabel-splits; splits are not reassigned")
    p.add_argument("--relabel-splits", nargs="+", default=["expert"])
    args = p.parse_args()

    if args.split_mode == "repo" and not args.test_repos and not args.relabel_dir:
        p.error("--split-mode repo requires --test-repos")
    if not (0 < args.val_ratio < 1 and 0 <= args.test_ratio < 1 and args.val_ratio + args.test_ratio < 1):
        p.error("invalid --val-ratio / --test-ratio")
    if args.split_mode == "node":
        logger.warning("split-mode 'node' places validation/test nodes inside training files "
                       "(structural leakage). Use only to reproduce the Phase-4 numbers.")

    if args.keep_tests:
        try:
            man = json.loads((Path(args.processed_dir) / "manifest.json").read_text(encoding="utf-8"))
            if isinstance(man, dict) and not man.get("include_tests", True):
                logger.warning("--keep-tests, but the graphs were built without test files; "
                               "rebuild them with graph_converter.py --include-tests")
        except (OSError, json.JSONDecodeError):
            pass

    index = LabelIndex()
    logger.info(f"Oracle labels :{dict(load_oracle_csv(Path(args.unified_csv), index, args.include_hygiene))}")
    logger.info(f"Expert labels : {dict(load_expert_csv(Path(args.expert_csv), index))}")
    if args.use_pysmell:
        logger.info(f"PySmell labels: {dict(load_pysmell_csvs(Path(args.labels_dir), index, args.pysmell_oracle))}")

    mapper = LabelMapper(Path(args.processed_dir), Path(args.raw_dir), Path(args.out_dir), index,
                         split_mode=args.split_mode, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
                         test_repos=args.test_repos, val_repos=args.val_repos,
                         keep_tests=args.keep_tests, seed=args.seed, label_mode=args.label_mode)
    if args.relabel_dir:
        mapper.relabel_in_place(Path(args.relabel_dir), args.relabel_splits)
        return
    totals = mapper.run()
    logger.info(f"=== Label mapping summary === {totals}")


if __name__ == "__main__":
    main()
