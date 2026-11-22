#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Auto-Oracle Code Smell Label Generator (src/data_prep/auto_oracle.py) - Phase 4

Executes automated static analysis suites (Radon, Pylint, Flake8/mccabe, Smellcheck)
over mined repositories in data/raw/ to autonomously generate ground-truth
code smell labels at scale without manual annotation.

Outputs a consolidated CSV to data/labels/nodus_unified_smells.csv with the required schema:
  - file_path, line_number, smell_type
Along with compatible metadata fields (dataset, source_file, class_name, method_name,
smell_category, description) for seamless integration with src/gnn/label_mapper.py.
"""

import argparse
import ast
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corpus import corpus_key, iter_python_files  # noqa: E402
from src.data_prep import design_rules  # noqa: E402
from src.common.smells import (  # noqa: E402
    PYLINT_ENABLED, PYLINT_SYMBOL_MAP, SMELLCHECK_CODE_MAP, classify_oracle_record, spec,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.auto_oracle")

# bump when tool invocation / mapping changes so cached per-repo results are recomputed
ORACLE_VERSION = 2


@dataclass
class SmellRecord:
    dataset: str
    source_file: str
    file_path: str
    class_name: str
    method_name: str
    line_number: int
    smell_category: str
    smell_type: str
    description: str


class ChunkRunner:
    """
    Runs a tool over many files in parallel chunks. A chunk that times out is split in half and
    retried, down to single files, so one pathological file costs only itself (the Phase-4
    oracle ran Radon once per repository with a 90 s timeout and lost *all* of django).
    """

    def __init__(self, timeout: int, workers: int, name: str):
        self.timeout = timeout
        self.workers = max(1, workers)
        self.name = name
        self.stats: Dict[str, int] = defaultdict(int)

    def _run_one(self, build_cmd: Callable[[List[str]], List[str]], files: List[str],
                 parse: Callable[[str], list]) -> list:
        try:
            res = subprocess.run(build_cmd(files), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, timeout=self.timeout, errors="replace")
        except subprocess.TimeoutExpired:
            if len(files) == 1:
                self.stats["file_timeouts"] += 1
                logger.warning(f"[{self.name}] timed out ({self.timeout}s) on {files[0]}")
                return []
            self.stats["chunk_splits"] += 1
            mid = len(files) // 2
            return (self._run_one(build_cmd, files[:mid], parse)
                    + self._run_one(build_cmd, files[mid:], parse))
        except OSError as e:
            self.stats["errors"] += 1
            logger.warning(f"[{self.name}] could not run: {e}")
            return []
        try:
            out = parse(res.stdout)
            self.stats["files_ok"] += len(files)
            return out
        except (json.JSONDecodeError, ValueError) as e:
            if len(files) > 1:          # one file can break a whole JSON report - isolate it
                mid = len(files) // 2
                return (self._run_one(build_cmd, files[:mid], parse)
                        + self._run_one(build_cmd, files[mid:], parse))
            self.stats["parse_errors"] += 1
            logger.debug(f"[{self.name}] unparseable output for {files[0]}: {e}")
            return []

    def run(self, files: List[Path], chunk: int, build_cmd: Callable[[List[str]], List[str]],
            parse: Callable[[str], list]) -> list:
        paths = [str(f) for f in files]
        chunks = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
        out: list = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for part in pool.map(lambda c: self._run_one(build_cmd, c, parse), chunks):
                out.extend(part)
        return out


def _json_or_empty(text: str):
    text = text.strip()
    return json.loads(text) if text else []


class AutoOracle:
    """
    Static-analysis oracle: Radon (CC, MI), Pylint design checkers, Flake8/mccabe C901,
    direct AST size metrics and Smellcheck, mapped to the canonical taxonomy in
    src/common/smells.py. All tools see the same file list per repository (test and migration
    files excluded unless ``include_tests``), and every reported path is converted to the corpus
    key used by the graph converter and the label mapper (``src/common/corpus.py``).
    """

    def __init__(
        self,
        raw_dir: Path,
        labels_dir: Path,
        cc_threshold: int = 15,
        timeout: int = 120,
        workers: Optional[int] = None,
        include_tests: bool = False,
        cache_dir: Optional[Path] = None,
    ):
        self.raw_dir = Path(raw_dir).resolve()
        self.labels_dir = Path(labels_dir)
        self.cc_threshold = cc_threshold
        self.timeout = timeout
        self.workers = workers or max(1, (os.cpu_count() or 2) - 2)
        self.include_tests = include_tests
        self.cache_dir = Path(cache_dir) if cache_dir else self.labels_dir / ".oracle_cache"
        self.tool_stats: Dict[str, Dict[str, int]] = {}

        # Resolve tools next to the active interpreter first (venv), then PATH.
        venv_bin = Path(sys.executable).parent

        def _tool(name: str) -> str:
            cand = venv_bin / name
            return str(cand) if cand.exists() else (shutil.which(name) or name)

        self.radon_bin = _tool("radon")
        self.pylint_bin = _tool("pylint")
        self.flake8_bin = _tool("flake8")
        self.smellcheck_bin = _tool("smellcheck")

        logger.info(f"AutoOracle initialized for raw root: {self.raw_dir} "
                    f"(workers={self.workers}, timeout={self.timeout}s, include_tests={self.include_tests})")
        logger.info(f"Cyclomatic Complexity threshold: > {self.cc_threshold}")

    def _normalize_rel_path(self, file_path) -> str:
        """Corpus key (relative to data/raw) of a path in any form a tool reports it."""
        return corpus_key(file_path, self.raw_dir, cwd=Path.cwd(), lower=False)

    def _files(self, target_path: Path) -> List[Path]:
        return list(iter_python_files(target_path, include_tests=self.include_tests, raw_dir=self.raw_dir))

    def _runner(self, name: str, timeout: Optional[int] = None) -> ChunkRunner:
        r = ChunkRunner(timeout or self.timeout, self.workers, name)
        self.tool_stats[name] = r.stats
        return r

    # =========================================================================
    # 1. RADON
    # =========================================================================
    def run_radon(self, target_path: Path, files: Optional[List[Path]] = None) -> List[SmellRecord]:
        """Radon CC per function/method (> cc_threshold -> Complex Method) and MI per module."""
        files = self._files(target_path) if files is None else files
        logger.info(f"[Radon] CC + MI on {len(files)} files of {target_path.name} ...")
        records: List[SmellRecord] = []

        def parse_dict(text: str):
            d = _json_or_empty(text)
            return list(d.items()) if isinstance(d, dict) else []

        cc = self._runner("radon_cc").run(files, 50, lambda fs: [self.radon_bin, "cc", "-s", "-j", *fs], parse_dict)
        for file_str, items in cc:
            if not isinstance(items, list):          # {"error": ...} for unparsable (e.g. Python 2) files
                continue
            rel_path = self._normalize_rel_path(file_str)
            stack = list(items)
            seen: Set[tuple] = set()
            while stack:
                item = stack.pop()
                if not isinstance(item, dict):
                    continue
                # A class's CC is an aggregate of its methods, so classes are skipped. Radon lists
                # methods both flat and nested under their class (closures only nested): walk
                # both and keep each block once.
                stack.extend(item.get("methods", []) or [])
                stack.extend(item.get("closures", []) or [])
                if item.get("type") == "class":
                    continue
                key = (item.get("lineno"), item.get("col_offset"), item.get("name"))
                if key in seen:
                    continue
                seen.add(key)
                comp = int(item.get("complexity", 0) or 0)
                if comp <= self.cc_threshold:
                    continue
                records.append(SmellRecord(
                    dataset="AutoOracle_Radon", source_file=rel_path, file_path=rel_path,
                    class_name=item.get("classname", "") or "", method_name=item.get("name", "") or "",
                    line_number=int(item.get("lineno", 1) or 1), smell_category="Complexity Smell",
                    smell_type="Complex Method",
                    description=f"Radon CC={comp} (Rank {item.get('rank', '?')}) exceeds threshold {self.cc_threshold}",
                ))

        mi = self._runner("radon_mi").run(files, 50, lambda fs: [self.radon_bin, "mi", "-j", *fs], parse_dict)
        for file_str, metrics in mi:
            if not isinstance(metrics, dict) or "mi" not in metrics:
                continue
            mi_score, rank = float(metrics.get("mi", 100.0)), metrics.get("rank", "A")
            if rank == "C" or mi_score < 20.0:
                rel_path = self._normalize_rel_path(file_str)
                records.append(SmellRecord(
                    dataset="AutoOracle_Radon", source_file=rel_path, file_path=rel_path,
                    class_name="", method_name="", line_number=1,
                    smell_category="Maintainability Smell", smell_type="Low Maintainability",
                    description=f"Radon Maintainability Index={mi_score:.2f} (Rank {rank})",
                ))
        logger.info(f"[Radon] {len(records)} findings in {target_path.name}")
        return records

    # =========================================================================
    # 2. PYLINT, FLAKE8 (C901) AND AST SIZE METRICS
    # =========================================================================
    def run_pylint_and_flake8(self, target_path: Path, max_files: Optional[int] = None,
                              files: Optional[List[Path]] = None) -> List[SmellRecord]:
        """
        Pylint design checkers + Flake8 (mccabe C901) + direct AST size metrics on every file
        of the repository (Phase 4 capped Pylint at the first 500 files and never ran Flake8).
        """
        files = self._files(target_path) if files is None else files
        if max_files:
            files = files[:max_files]
        records: List[SmellRecord] = []
        if not files:
            return records
        logger.info(f"[Pylint/Flake8/AST] {len(files)} files of {target_path.name} ...")

        # 1. Pylint design checkers (symbols -> smells in src/common/smells.py)
        pylint_cmd = lambda fs: [self.pylint_bin, "--disable=all", f"--enable={PYLINT_ENABLED}",  # noqa: E731
                                 "--output-format=json", "--max-args=6", "--persistent=n",
                                 "--score=n", "--jobs=1", *fs]
        for item in self._runner("pylint", self.timeout * 2).run(files, 20, pylint_cmd, _json_or_empty):
            smell = PYLINT_SYMBOL_MAP.get(item.get("symbol", ""))
            if not smell:
                continue
            obj = item.get("obj", "") or ""
            cls, _, meth = obj.partition(".")
            s = spec(smell)
            if s.scope == "class":
                class_name, method_name = cls or obj, ""
            elif s.scope in ("function", "signature"):
                class_name, method_name = (cls, meth) if meth else ("", obj)
            else:
                class_name, method_name = "", ""
            rel_path = self._normalize_rel_path(item.get("path", ""))
            records.append(SmellRecord(
                dataset="AutoOracle_Pylint", source_file=rel_path, file_path=rel_path,
                class_name=class_name, method_name=method_name,
                line_number=int(item.get("line", 1) or 1),
                smell_category=s.category, smell_type=smell,
                description=f"Pylint {item.get('symbol', '')} ({item.get('message-id', '')}): {item.get('message', '')}",
            ))

        # 2. Flake8 / mccabe cyclomatic complexity (C901)
        def parse_flake8(text: str):
            return [tuple(line.split(":::")) for line in text.splitlines() if line.count(":::") == 2]

        flake8_cmd = lambda fs: [self.flake8_bin, "--select=C901", f"--max-complexity={self.cc_threshold}",  # noqa: E731
                                 "--format=%(path)s:::%(row)d:::%(text)s", "--jobs=1", *fs]
        for path, row, text in self._runner("flake8").run(files, 100, flake8_cmd, parse_flake8):
            m = re.search(r"'([^']+)' is too complex \((\d+)\)", text)
            name = m.group(1) if m else ""
            cls, _, meth = name.rpartition(".")
            rel_path = self._normalize_rel_path(path)
            records.append(SmellRecord(
                dataset="AutoOracle_Flake8", source_file=rel_path, file_path=rel_path,
                class_name=cls, method_name=meth or name,
                line_number=int(row), smell_category="Bloater", smell_type="Complex Method",
                description=f"Flake8 C901: {text}",
            ))

        # 3. Direct AST size metrics (Large Class / Long Method)
        for py_file in files:
            rel_path = self._normalize_rel_path(py_file)
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"), filename=str(py_file))
            except (SyntaxError, ValueError, RecursionError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    loc = (node.end_lineno or node.lineno) - node.lineno + 1
                    n_methods = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in node.body)
                    if loc > 300 or n_methods > 20:
                        records.append(SmellRecord(
                            dataset="AutoOracle_AST", source_file=rel_path, file_path=rel_path,
                            class_name=node.name, method_name="", line_number=node.lineno,
                            smell_category="Bloater", smell_type="Large Class",
                            description=f"Class {node.name} has {loc} LOC and {n_methods} methods"))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    loc = (node.end_lineno or node.lineno) - node.lineno + 1
                    if loc > 60:
                        records.append(SmellRecord(
                            dataset="AutoOracle_AST", source_file=rel_path, file_path=rel_path,
                            class_name="", method_name=node.name, line_number=node.lineno,
                            smell_category="Bloater", smell_type="Long Method",
                            description=f"Method {node.name} has {loc} LOC"))

        logger.info(f"[Pylint/Flake8/AST] {len(records)} findings in {target_path.name}")
        return records

    # =========================================================================
    # 3. SMELLCHECK
    # =========================================================================
    def _smellcheck_records(self, findings: list, allowed: Optional[Set[str]]) -> List[SmellRecord]:
        records: List[SmellRecord] = []
        for item in findings:
            if not isinstance(item, dict):
                continue
            rel_path = self._normalize_rel_path(item.get("file", ""))
            if allowed is not None and rel_path not in allowed:
                continue                     # cross-file findings on excluded (test) files
            pattern = str(item.get("pattern", "")).upper()
            smell = self._map_smellcheck_pattern(pattern)
            records.append(SmellRecord(
                dataset="AutoOracle_Smellcheck", source_file=rel_path, file_path=rel_path,
                class_name="", method_name="", line_number=int(item.get("line", 1) or 1),
                smell_category=spec(smell).category, smell_type=smell,
                description=f"Smellcheck {pattern} ({item.get('name', '')}): {item.get('message', '')}",
            ))
        return records

    def run_smellcheck(self, target_path: Path, files: Optional[List[Path]] = None) -> List[SmellRecord]:
        """
        Smellcheck over the whole repository (its cross-file and OO-metric rules need the import
        graph). If that run times out, the per-file rules are recovered with chunked runs.
        """
        files = self._files(target_path) if files is None else files
        allowed = {self._normalize_rel_path(f) for f in files}
        logger.info(f"[Smellcheck] {target_path.name} ...")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        base = [self.smellcheck_bin, "--format", "json", "--fail-on", "error",
                "--cache-dir", str(self.cache_dir / "smellcheck")]
        stats = self.tool_stats.setdefault("smellcheck", defaultdict(int))
        try:
            res = subprocess.run([*base[:1], str(target_path), *base[1:]], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, errors="replace",
                                 timeout=self.timeout * 30)
            records = self._smellcheck_records(_json_or_empty(res.stdout), allowed)
            stats["whole_repo_runs"] += 1
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            logger.warning(f"[Smellcheck] whole-repo run failed on {target_path.name} ({type(e).__name__}); "
                           f"falling back to per-file rules in chunks (cross-file rules lost)")
            stats["whole_repo_fallbacks"] += 1
            runner = self._runner("smellcheck_chunks")
            findings = runner.run(files, 50, lambda fs: [base[0], *fs, *base[1:], "--scope", "file"], _json_or_empty)
            records = self._smellcheck_records(findings, allowed)
        except OSError as e:
            logger.warning(f"[Smellcheck] could not run on {target_path.name}: {e}")
            return []
        logger.info(f"[Smellcheck] {len(records)} findings in {target_path.name}")
        return records

    @staticmethod
    def _map_smellcheck_pattern(pattern: str, *_ignored) -> str:
        """Explicit rule-code table (src/common/smells.py); unknown codes -> 'Other'."""
        return SMELLCHECK_CODE_MAP.get(str(pattern).upper(), "Other")

    # =========================================================================
    # 4. ORCHESTRATION
    # =========================================================================
    def analyse_repo(self, repo_dir: Path) -> List[SmellRecord]:
        files = self._files(repo_dir)
        records = self.run_radon(repo_dir, files)
        records += self.run_pylint_and_flake8(repo_dir, files=files)
        records += self.run_smellcheck(repo_dir, files)
        return records

    def run_design_rules(self, repo_dir: Path, files: Optional[List[Path]] = None) -> List[SmellRecord]:
        """Rule-based design smells (src/data_prep/design_rules.py); repository-scoped, pure AST."""
        trees = {}
        for py in files if files is not None else self._files(repo_dir):
            try:
                trees[self._normalize_rel_path(py)] = ast.parse(
                    py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
            except (SyntaxError, ValueError, RecursionError):
                continue
        recs = [SmellRecord(dataset="AutoOracle_Design", source_file=f.file_path, file_path=f.file_path,
                            class_name=f.class_name, method_name=f.method_name, line_number=f.line_number,
                            smell_category=spec(f.smell_type).category, smell_type=f.smell_type,
                            description=f.description)
                for f in design_rules.detect(trees)]
        counts = defaultdict(int)
        for r in recs:
            counts[r.smell_type] += 1
        logger.info(f"[Design rules] {repo_dir.name}: {len(trees)} modules, {len(recs)} findings {dict(counts)}")
        return recs

    def merge_design_rules(self, csv_path: Path, target_repos: Optional[List[str]] = None,
                           drop: bool = False) -> None:
        """Replaces (or, with ``drop``, only removes) the AutoOracle_Design rows of an existing
        unified CSV (no tool re-run)."""
        df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
        before = len(df)
        df = df[df["dataset"] != "AutoOracle_Design"]
        recs: List[SmellRecord] = []
        if not drop:
            repo_dirs = [self.raw_dir / r for r in target_repos] if target_repos else \
                sorted(d for d in self.raw_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
            for repo_dir in repo_dirs:
                recs += self.run_design_rules(repo_dir)
        new = pd.DataFrame([asdict(r) for r in recs], columns=list(SmellRecord.__dataclass_fields__)).astype(str)
        new = annotate_taxonomy(new)
        df = pd.concat([df, new], ignore_index=True).fillna("")
        df.to_csv(csv_path, index=False)
        logger.info(f"Design rules merged into {csv_path}: {before} -> {len(df)} rows "
                    f"({len(new)} design findings)")
        if len(new):
            logger.info("=== Design findings by type ===\n" + new["smell_type"].value_counts().to_string())

    def _cache_file(self, repo_dir: Path) -> Path:
        return self.cache_dir / f"{repo_dir.name}.csv"

    def execute_all(
        self,
        target_repos: Optional[List[str]] = None,
        out_csv: Optional[Path] = None,
        resume: bool = True,
        design: bool = False,
    ) -> Path:
        """
        Runs every tool on every selected repository and writes the unified CSV. Results are
        cached per repository in ``cache_dir`` so an interrupted run resumes where it stopped;
        the cache of a repository is invalidated when its commit (repos.lock.json / git HEAD)
        or the oracle configuration changes.
        """
        out_csv = out_csv or (self.labels_dir / "nodus_unified_smells.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if target_repos:
            repo_dirs = []
            for r in target_repos:
                p = self.raw_dir / r
                if p.is_dir():
                    repo_dirs.append(p)
                else:
                    logger.warning(f"Target repository {p} does not exist. Skipping.")
        else:
            repo_dirs = sorted(d for d in self.raw_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
        logger.info(f"AutoOracle analyzing {len(repo_dirs)} repositories: {[r.name for r in repo_dirs]}")

        frames: List[pd.DataFrame] = []
        run_log: Dict[str, Any] = {}
        for repo_dir in repo_dirs:
            fingerprint = self._fingerprint(repo_dir)
            cache = self._cache_file(repo_dir)
            meta = cache.with_suffix(".json")
            if resume and cache.exists() and meta.exists() and \
                    json.loads(meta.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
                logger.info(f"=== {repo_dir.name}: cached result reused ({cache}) ===")
                frames.append(pd.read_csv(cache, dtype=str, keep_default_na=False))
                run_log[repo_dir.name] = json.loads(meta.read_text(encoding="utf-8"))
                continue
            logger.info(f"=== Starting Static Analysis Oracle for: {repo_dir.name} ===")
            start_t = time.time()
            self.tool_stats = {}
            recs = self.analyse_repo(repo_dir)
            df_repo = pd.DataFrame([asdict(r) for r in recs], columns=list(SmellRecord.__dataclass_fields__))
            df_repo.to_csv(cache, index=False)
            info = {"fingerprint": fingerprint, "seconds": round(time.time() - start_t, 1),
                    "findings": len(df_repo), "tool_stats": {k: dict(v) for k, v in self.tool_stats.items()}}
            meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
            run_log[repo_dir.name] = info
            frames.append(df_repo.astype(str))
            logger.info(f"=== Finished {repo_dir.name} in {info['seconds']}s | {len(df_repo)} findings | "
                        f"{info['tool_stats']} ===")

        # design rules (opt-in: they did not improve the expert split, see README_RUN.md §5) are
        # cheap and versioned with the code, so they are never cached
        for repo_dir in (repo_dirs if design else []):
            design = self.run_design_rules(repo_dir)
            if design:
                frames.append(pd.DataFrame([asdict(r) for r in design],
                                           columns=list(SmellRecord.__dataclass_fields__)).astype(str))

        cols = ["file_path", "line_number", "smell_type", "dataset", "source_file",
                "class_name", "method_name", "smell_category", "description"]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        if df.empty:
            logger.warning("No smells detected by any oracle tool. Writing an empty CSV.")
            df = pd.DataFrame(columns=cols)
        else:
            df["line_number"] = pd.to_numeric(df["line_number"], errors="coerce").fillna(1).astype(int).clip(lower=1)
            before = len(df)
            df = df.drop_duplicates(subset=["file_path", "line_number", "smell_type", "dataset"], keep="first")
            logger.info(f"Deduplicated {before - len(df)} duplicate annotations.")
            df = annotate_taxonomy(df[[c for c in cols if c in df.columns]])
        df.to_csv(out_csv, index=False)
        (out_csv.parent / (out_csv.stem + ".run.json")).write_text(
            json.dumps({"cc_threshold": self.cc_threshold, "include_tests": self.include_tests,
                        "repos": run_log}, indent=2), encoding="utf-8")
        logger.info(f"Saved {len(df)} ground-truth smell labels to {out_csv}")
        if not df.empty:
            logger.info("=== By analysis engine ===\n" + df["dataset"].value_counts().to_string())
            logger.info("=== By smell type ===\n" + df["smell_type"].value_counts().to_string())
        return out_csv

    def _fingerprint(self, repo_dir: Path) -> str:
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            head = ""
        if not head:     # not a git checkout: number + total size of the Python files
            files = self._files(repo_dir)
            head = f"files={len(files)}:bytes={sum(f.stat().st_size for f in files)}"
        return f"{ORACLE_VERSION}|cc>{self.cc_threshold}|tests={self.include_tests}|{head}"


def annotate_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Adds/refreshes taxonomy columns: canonical smell_type, scope, design flag."""
    df = df.copy()
    if "legacy_smell_type" not in df.columns:
        df["legacy_smell_type"] = df["smell_type"]
    df["smell_type"] = [
        classify_oracle_record(d, desc, st)
        for d, desc, st in zip(df["dataset"], df["description"].fillna(""), df["legacy_smell_type"])
    ]
    df["smell_category"] = [spec(st).category for st in df["smell_type"]]
    df["scope"] = [spec(st).scope for st in df["smell_type"]]
    df["design"] = [spec(st).design for st in df["smell_type"]]
    return df


def _strip_raw_prefix(path: str) -> str:
    """'data/raw/django/x.py' / '/abs/.../data/raw/django/x.py' -> 'django/x.py' (case kept)."""
    norm = str(path).replace("\\", "/")
    idx = norm.lower().rfind("data/raw/")
    return norm[idx + len("data/raw/"):] if idx >= 0 else norm


def remap_csv(csv_path: Path) -> None:
    """
    Corrects an existing Auto-Oracle CSV in place from the tool evidence in ``description``
    (rule code / Pylint symbol / metric), without re-running the static-analysis tools.
    The original value is preserved in ``legacy_smell_type``.
    """
    df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
    for col in ("file_path", "source_file"):
        if col in df.columns:
            fixed = df[col].map(_strip_raw_prefix)
            logger.info(f"  {(fixed != df[col]).sum()} '{col}' values re-keyed relative to data/raw")
            df[col] = fixed
    df = annotate_taxonomy(df)
    df.to_csv(csv_path, index=False)
    logger.info(f"Remapped {len(df)} rows in {csv_path}")
    changed = (df["smell_type"] != df["legacy_smell_type"]).sum()
    logger.info(f"  {changed} rows changed smell type; design smells: {(df['design'] == True).sum()}")  # noqa: E712
    for st, n in df["smell_type"].value_counts().items():
        logger.info(f"  - {st:<38} {n:>7}  (design={spec(st).design}, scope={spec(st).scope})")


def main():
    parser = argparse.ArgumentParser(
        description="Nodus Auto-Oracle Code Smell Label Generator (Phase 4)"
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Path to raw source code directory (default: data/raw).",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default="data/labels",
        help="Path to output labels directory (default: data/labels).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="data/labels/nodus_unified_smells.csv",
        help="Target output CSV file path.",
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=None,
        help="Specific repositories to analyze (e.g. django numpy). Defaults to all in raw-dir.",
    )
    parser.add_argument(
        "--cc-threshold",
        type=int,
        default=15,
        help="Radon Cyclomatic Complexity threshold to flag Long/Complex Method (default: 15).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout per tool chunk in seconds; chunks that time out are split and retried (default: 120).",
    )
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel tool processes (default: CPU count - 2)")
    parser.add_argument("--include-tests", action="store_true",
                        help="also analyse test / migration files (excluded from the splits by default)")
    parser.add_argument("--no-resume", action="store_true",
                        help="ignore cached per-repository results in data/labels/.oracle_cache/")
    parser.add_argument(
        "--remap",
        action="store_true",
        help="Do not run tools; re-derive canonical smell types of an existing --output-csv in place.",
    )
    parser.add_argument("--design-only", action="store_true",
                        help="Do not run tools; (re)compute the rule-based design smells and merge them "
                             "into an existing --output-csv.")
    parser.add_argument("--design-rules", action="store_true",
                        help="full run: also add the rule-based design smells (off by default)")
    parser.add_argument("--drop-design", action="store_true",
                        help="Do not run tools; remove the rule-based design smells from --output-csv.")
    args = parser.parse_args()

    if args.remap:
        remap_csv(Path(args.output_csv).resolve())
        return
    if args.design_only or args.drop_design:
        AutoOracle(raw_dir=Path(args.raw_dir).resolve(), labels_dir=Path(args.labels_dir).resolve(),
                   cc_threshold=args.cc_threshold, timeout=args.timeout, workers=args.workers,
                   include_tests=args.include_tests).merge_design_rules(Path(args.output_csv).resolve(),
                                                                         args.repos, drop=args.drop_design)
        return

    raw_path = Path(args.raw_dir).resolve()
    labels_path = Path(args.labels_dir).resolve()
    out_csv = Path(args.output_csv).resolve()

    oracle = AutoOracle(
        raw_dir=raw_path,
        labels_dir=labels_path,
        cc_threshold=args.cc_threshold,
        timeout=args.timeout,
        workers=args.workers,
        include_tests=args.include_tests,
    )

    oracle.execute_all(
        target_repos=args.repos,
        out_csv=out_csv,
        resume=not args.no_resume,
        design=args.design_rules,
    )


if __name__ == "__main__":
    main()
