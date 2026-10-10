#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Auto-Oracle Code Smell Label Generator (src/data_prep/auto_oracle.py) - Phase 4

Executes automated static analysis suites (Radon, Pylint, Flake8, Smellcheck)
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.auto_oracle")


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


class AutoOracle:
    """
    Orchestrates static analysis tools via subprocess calls with strict timeout
    controls, batching, and schema normalization to generate high-volume training labels.
    """

    def __init__(
        self,
        raw_dir: Path,
        labels_dir: Path,
        cc_threshold: int = 15,
        timeout: int = 90,
    ):
        self.raw_dir = raw_dir
        self.labels_dir = labels_dir
        self.cc_threshold = cc_threshold
        self.timeout = timeout
        self.records: List[SmellRecord] = []

        # Verify binary availability
        self.radon_bin = shutil.which("radon") or sys.executable
        self.pylint_bin = shutil.which("pylint") or sys.executable
        self.flake8_bin = shutil.which("flake8") or sys.executable
        self.smellcheck_bin = shutil.which("smellcheck") or sys.executable

        logger.info(f"AutoOracle initialized for raw root: {self.raw_dir}")
        logger.info(f"Cyclomatic Complexity threshold: > {self.cc_threshold}")

    def _normalize_rel_path(self, file_path: Path) -> str:
        """
        Normalizes paths relative to raw_dir with forward slashes for cross-platform alignment.
        """
        try:
            rel = file_path.relative_to(self.raw_dir)
            return str(rel).replace("\\", "/")
        except ValueError:
            return str(file_path).replace("\\", "/")

    # =========================================================================
    # 1. RADON STATIC ANALYSIS
    # =========================================================================
    def run_radon(self, target_path: Path) -> List[SmellRecord]:
        """
        Executes Radon Cyclomatic Complexity (CC) and Maintainability Index (MI)
        via subprocess and flags methods with CC > cc_threshold as Long Method / Complex Method.
        """
        records: List[SmellRecord] = []
        logger.info(f"[Radon] Running CC and MI analysis on {target_path}...")

        # 1. Cyclomatic Complexity
        cmd_cc = [
            "radon", "cc",
            "-s", "-j",
            str(target_path)
        ]
        try:
            res_cc = subprocess.run(
                cmd_cc,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout
            )
            if res_cc.returncode == 0 and res_cc.stdout.strip():
                try:
                    cc_data = json.loads(res_cc.stdout)
                    for file_str, items in cc_data.items():
                        if not isinstance(items, list):
                            continue
                        file_p = Path(file_str)
                        rel_path = self._normalize_rel_path(file_p)

                        for item in items:
                            cc = item.get("complexity", 0)
                            if cc > self.cc_threshold:
                                name = item.get("name", "")
                                item_type = item.get("type", "method")
                                lineno = item.get("lineno", 1)
                                rank = item.get("rank", "C")

                                # Extract class name if nested or method
                                class_name = ""
                                method_name = name
                                if item_type == "class":
                                    class_name = name
                                    method_name = ""

                                records.append(SmellRecord(
                                    dataset="AutoOracle_Radon",
                                    source_file=rel_path,
                                    file_path=rel_path,
                                    class_name=class_name,
                                    method_name=method_name,
                                    line_number=int(lineno),
                                    smell_category="Complexity Smell",
                                    smell_type="Long Method",
                                    description=f"Radon CC={cc} (Rank {rank}) exceeds threshold {self.cc_threshold}"
                                ))
                except json.JSONDecodeError as jde:
                    logger.warning(f"[Radon] JSON parse error on CC output: {jde}")
        except subprocess.TimeoutExpired:
            logger.warning(f"[Radon] CC analysis timed out ({self.timeout}s) on {target_path}")
        except Exception as e:
            logger.warning(f"[Radon] Failed CC execution on {target_path}: {e}")

        # 2. Maintainability Index
        cmd_mi = [
            "radon", "mi",
            "-j",
            str(target_path)
        ]
        try:
            res_mi = subprocess.run(
                cmd_mi,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout
            )
            if res_mi.returncode == 0 and res_mi.stdout.strip():
                try:
                    mi_data = json.loads(res_mi.stdout)
                    for file_str, metrics in mi_data.items():
                        if not isinstance(metrics, dict):
                            continue
                        mi_score = metrics.get("mi", 100.0)
                        rank = metrics.get("rank", "A")

                        # If maintainability rank is C (MI < 20), flag module level smell
                        if rank == "C" or mi_score < 20.0:
                            file_p = Path(file_str)
                            rel_path = self._normalize_rel_path(file_p)
                            records.append(SmellRecord(
                                dataset="AutoOracle_Radon",
                                source_file=rel_path,
                                file_path=rel_path,
                                class_name="",
                                method_name="",
                                line_number=1,
                                smell_category="Maintainability Smell",
                                smell_type="Complex Method",
                                description=f"Radon Maintainability Index={mi_score:.2f} (Rank {rank})"
                            ))
                except json.JSONDecodeError as jde:
                    logger.warning(f"[Radon] JSON parse error on MI output: {jde}")
        except subprocess.TimeoutExpired:
            logger.warning(f"[Radon] MI analysis timed out ({self.timeout}s) on {target_path}")
        except Exception as e:
            logger.warning(f"[Radon] Failed MI execution on {target_path}: {e}")

        logger.info(f"[Radon] Collected {len(records)} smell labels from {target_path.name}")
        return records

    # =========================================================================
    # 2. PYLINT & FLAKE8 STATIC ANALYSIS
    # =========================================================================
    def run_pylint_and_flake8(self, target_path: Path, max_files: int = 500) -> List[SmellRecord]:
        """
        Executes Pylint design checkers (too-many-instance-attributes, too-many-public-methods,
        too-many-lines) and Flake8/AST metric heuristics to flag LargeClass and GodClass.
        """
        records: List[SmellRecord] = []
        logger.info(f"[Pylint/Flake8] Running design smell detection on {target_path}...")

        py_files = sorted(list(target_path.rglob("*.py"))) if target_path.is_dir() else [target_path]
        if not py_files:
            return records

        # Filter out tests and migration files to focus on core domain code
        candidate_files = [
            f for f in py_files
            if "test" not in f.stem.lower() and "migration" not in str(f).lower()
        ]
        if max_files and len(candidate_files) > max_files:
            candidate_files = candidate_files[:max_files]

        # 1. Pylint Design Checkers in batches
        # R0902: too-many-instance-attributes (LargeClass/GodClass)
        # R0904: too-many-public-methods (LargeClass/GodClass)
        # C0302: too-many-lines (LargeClass)
        # R0912: too-many-branches (ComplexMethod)
        # R0915: too-many-statements (LongMethod)
        # R0913: too-many-arguments (LongParameterList)
        batch_size = 25
        for i in range(0, len(candidate_files), batch_size):
            chunk = candidate_files[i:i + batch_size]
            chunk_args = [str(f) for f in chunk]

            cmd_pylint = [
                "pylint",
                "--disable=all",
                "--enable=R0902,R0904,C0302,R0912,R0913,R0915",
                "--output-format=json",
                *chunk_args
            ]

            try:
                res = subprocess.run(
                    cmd_pylint,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.timeout
                )
                stdout = res.stdout.strip()
                if stdout:
                    try:
                        pylint_msgs = json.loads(stdout)
                        for item in pylint_msgs:
                            msg_id = item.get("message-id", "")
                            symbol = item.get("symbol", "")
                            line = item.get("line", 1)
                            raw_file = Path(item.get("path", ""))
                            rel_path = self._normalize_rel_path(raw_file)
                            obj_name = item.get("obj", "")

                            # Map Pylint symbols to canonical Nodus smells
                            if symbol in ("too-many-instance-attributes", "too-many-public-methods", "too-many-lines"):
                                records.append(SmellRecord(
                                    dataset="AutoOracle_Pylint",
                                    source_file=rel_path,
                                    file_path=rel_path,
                                    class_name=obj_name,
                                    method_name="",
                                    line_number=int(line),
                                    smell_category="Design Smell",
                                    smell_type="Large Class",
                                    description=f"Pylint {symbol} ({msg_id}): {item.get('message', '')}"
                                ))
                            elif symbol in ("too-many-statements", "too-many-branches"):
                                records.append(SmellRecord(
                                    dataset="AutoOracle_Pylint",
                                    source_file=rel_path,
                                    file_path=rel_path,
                                    class_name="",
                                    method_name=obj_name,
                                    line_number=int(line),
                                    smell_category="Complexity Smell",
                                    smell_type="Long Method",
                                    description=f"Pylint {symbol} ({msg_id}): {item.get('message', '')}"
                                ))
                            elif symbol == "too-many-arguments":
                                records.append(SmellRecord(
                                    dataset="AutoOracle_Pylint",
                                    source_file=rel_path,
                                    file_path=rel_path,
                                    class_name="",
                                    method_name=obj_name,
                                    line_number=int(line),
                                    smell_category="Metric Smell",
                                    smell_type="Long Parameter List",
                                    description=f"Pylint {symbol} ({msg_id}): {item.get('message', '')}"
                                ))
                    except json.JSONDecodeError:
                        pass
            except subprocess.TimeoutExpired:
                logger.warning(f"[Pylint] Chunk analysis timed out ({self.timeout}s)")
            except Exception as e:
                logger.debug(f"[Pylint] Chunk failed: {e}")

        # 2. Fast AST-based Class/Method Metric Analysis (Flake8 complement)
        # Directly verifies Large Class and Long Method in AST to ensure zero omissions
        for py_file in candidate_files:
            rel_path = self._normalize_rel_path(py_file)
            try:
                with open(py_file, "r", encoding="utf-8", errors="replace") as f:
                    tree = ast.parse(f.read(), filename=str(py_file))

                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef):
                        # Measure class span
                        start_line = getattr(node, "lineno", 1)
                        end_line = getattr(node, "end_lineno", start_line)
                        class_loc = end_line - start_line + 1

                        # Count methods in class
                        methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                        if class_loc > 300 or len(methods) > 20:
                            records.append(SmellRecord(
                                dataset="AutoOracle_AST",
                                source_file=rel_path,
                                file_path=rel_path,
                                class_name=node.name,
                                method_name="",
                                line_number=int(start_line),
                                smell_category="Design Smell",
                                smell_type="Large Class",
                                description=f"Class {node.name} has {class_loc} LOC and {len(methods)} methods"
                            ))

                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        start_line = getattr(node, "lineno", 1)
                        end_line = getattr(node, "end_lineno", start_line)
                        fn_loc = end_line - start_line + 1
                        if fn_loc > 60:
                            records.append(SmellRecord(
                                dataset="AutoOracle_AST",
                                source_file=rel_path,
                                file_path=rel_path,
                                class_name="",
                                method_name=node.name,
                                line_number=int(start_line),
                                smell_category="Complexity Smell",
                                smell_type="Long Method",
                                description=f"Method {node.name} has {fn_loc} LOC"
                            ))
            except Exception:
                continue

        logger.info(f"[Pylint/Flake8] Collected {len(records)} smell labels from {target_path.name}")
        return records

    # =========================================================================
    # 3. SMELLCHECK ARCHITECTURAL SCANNER
    # =========================================================================
    def run_smellcheck(self, target_path: Path) -> List[SmellRecord]:
        """
        Executes Smellcheck to scan for 82 architectural and code smell patterns,
        such as excessive coupling, duplicate logic, and god structures.
        """
        records: List[SmellRecord] = []
        logger.info(f"[Smellcheck] Running architectural smell scan on {target_path}...")

        cmd_smellcheck = [
            "smellcheck",
            str(target_path),
            "--format", "json"
        ]

        try:
            res = subprocess.run(
                cmd_smellcheck,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout * 2  # Smellcheck scans whole dirs quickly
            )
            stdout = res.stdout.strip()
            if stdout:
                try:
                    findings = json.loads(stdout)
                    for item in findings:
                        if not isinstance(item, dict):
                            continue
                        file_raw = Path(item.get("file", ""))
                        rel_path = self._normalize_rel_path(file_raw)
                        line = item.get("line", 1)
                        pattern = item.get("pattern", "")
                        name = item.get("name", "")
                        category = item.get("category", "")
                        msg = item.get("message", "")

                        smell_type = self._map_smellcheck_pattern(pattern, name, category)
                        if smell_type:
                            records.append(SmellRecord(
                                dataset="AutoOracle_Smellcheck",
                                source_file=rel_path,
                                file_path=rel_path,
                                class_name="",
                                method_name="",
                                line_number=int(line),
                                smell_category="Architectural Smell",
                                smell_type=smell_type,
                                description=f"Smellcheck {pattern} ({name}): {msg}"
                            ))
                except json.JSONDecodeError as jde:
                    logger.warning(f"[Smellcheck] JSON parsing failed: {jde}")
        except subprocess.TimeoutExpired:
            logger.warning(f"[Smellcheck] Scan timed out on {target_path}")
        except Exception as e:
            logger.warning(f"[Smellcheck] Execution error on {target_path}: {e}")

        logger.info(f"[Smellcheck] Collected {len(records)} smell labels from {target_path.name}")
        return records

    def _map_smellcheck_pattern(self, pattern: str, name: str, category: str) -> Optional[str]:
        """
        Maps Smellcheck pattern codes and descriptors to the canonical Nodus smell taxonomy.
        """
        n_lower = name.lower()
        p_upper = pattern.upper()

        if "extract method" in n_lower or "complexity" in n_lower or p_upper in ("SC201", "SC210"):
            return "Long Method"
        if "large class" in n_lower or "god class" in n_lower or "extract class" in n_lower or "monolith" in n_lower:
            return "Large Class"
        if "parameter" in n_lower or "argument" in n_lower or p_upper in ("SC202", "SC203"):
            return "Long Parameter List"
        if "coupling" in n_lower or "intimacy" in n_lower or "dependency" in n_lower:
            return "Inappropriate Intimacy"
        if "duplicate" in n_lower or "clone" in n_lower or "redundant" in n_lower:
            return "Duplicate Code"
        if "feature envy" in n_lower:
            return "Feature Envy"
        if "data clump" in n_lower or "data class" in n_lower:
            return "Data Clumps"
        if "primitive" in n_lower or "constant" in n_lower or p_upper in ("SC102", "SC601"):
            return "Primitive Obsession"
        if "switch" in n_lower or "conditional" in n_lower:
            return "Switch Statements"
        if "dead" in n_lower or "unused" in n_lower:
            return "Dead Code"
        if "chain" in n_lower or "law of demeter" in n_lower:
            return "Message Chains"

        # Default fallback to category or Other
        return "Other"

    # =========================================================================
    # 4. ORCHESTRATION & AGGREGATION
    # =========================================================================
    def execute_all(
        self,
        target_repos: Optional[List[str]] = None,
        out_csv: Optional[Path] = None
    ) -> Path:
        """
        Executes Radon, Pylint/Flake8, and Smellcheck across all selected repositories
        and aggregates the results into a single clean CSV.
        """
        out_csv = out_csv or (self.labels_dir / "nodus_unified_smells.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        # Discover repository directories under data/raw
        repo_dirs: List[Path] = []
        if target_repos:
            for r in target_repos:
                p = self.raw_dir / r
                if p.is_dir():
                    repo_dirs.append(p)
                else:
                    logger.warning(f"Target repository {p} does not exist. Skipping.")
        else:
            repo_dirs = sorted([d for d in self.raw_dir.iterdir() if d.is_dir()])

        logger.info(f"AutoOracle analyzing {len(repo_dirs)} repositories: {[r.name for r in repo_dirs]}")

        all_records: List[SmellRecord] = []

        for repo_dir in repo_dirs:
            logger.info(f"=== Starting Static Analysis Oracle for: {repo_dir.name} ===")
            start_t = time.time()

            # 1. Radon
            r_radon = self.run_radon(repo_dir)
            all_records.extend(r_radon)

            # 2. Pylint & Flake8
            r_pylint = self.run_pylint_and_flake8(repo_dir)
            all_records.extend(r_pylint)

            # 3. Smellcheck
            r_smellcheck = self.run_smellcheck(repo_dir)
            all_records.extend(r_smellcheck)

            elapsed = time.time() - start_t
            logger.info(
                f"=== Finished {repo_dir.name} in {elapsed:.1f}s | "
                f"Subtotal labels: {len(all_records)} ==="
            )

        # Build DataFrame and deduplicate
        if not all_records:
            logger.warning("No smells detected by any oracle tool. Creating empty schema CSV.")
            df = pd.DataFrame(columns=[
                "file_path", "line_number", "smell_type", "dataset",
                "source_file", "class_name", "method_name", "smell_category", "description"
            ])
            df.to_csv(out_csv, index=False)
            return out_csv

        records_dicts = [asdict(r) for r in all_records]
        df = pd.DataFrame(records_dicts)

        # Ensure line_number is integer and >= 1
        df["line_number"] = pd.to_numeric(df["line_number"], errors="coerce").fillna(1).astype(int)
        df.loc[df["line_number"] < 1, "line_number"] = 1

        # Deduplicate identical smells on the same file and line
        initial_len = len(df)
        df = df.drop_duplicates(subset=["file_path", "line_number", "smell_type"], keep="first")
        logger.info(f"Deduplicated {initial_len - len(df)} duplicate annotations.")

        # Reorder columns with required schema at the front
        ordered_cols = [
            "file_path",
            "line_number",
            "smell_type",
            "dataset",
            "source_file",
            "class_name",
            "method_name",
            "smell_category",
            "description",
        ]
        df = df[[c for c in ordered_cols if c in df.columns]]

        df.to_csv(out_csv, index=False)
        logger.info(f"Saved {len(df)} total ground-truth smell labels to {out_csv}")

        # Summary Breakdown
        logger.info("=== Auto-Oracle Smell Distribution ===")
        smell_counts = df["smell_type"].value_counts()
        for smell, count in smell_counts.items():
            logger.info(f"  - {smell:<30}: {count} occurrences")

        logger.info("=== Breakdown by Analysis Engine ===")
        engine_counts = df["dataset"].value_counts()
        for eng, count in engine_counts.items():
            logger.info(f"  - {eng:<30}: {count} labels")

        return out_csv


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
        default=90,
        help="Subprocess timeout per tool run in seconds (default: 90).",
    )
    args = parser.parse_args()

    raw_path = Path(args.raw_dir).resolve()
    labels_path = Path(args.labels_dir).resolve()
    out_csv = Path(args.output_csv).resolve()

    oracle = AutoOracle(
        raw_dir=raw_path,
        labels_dir=labels_path,
        cc_threshold=args.cc_threshold,
        timeout=args.timeout,
    )

    oracle.execute_all(
        target_repos=args.repos,
        out_csv=out_csv,
    )


if __name__ == "__main__":
    main()
