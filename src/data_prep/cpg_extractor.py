#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Joern CPG Extractor (src/data_prep/cpg_extractor.py)

Subprocess wrapper for the Joern CLI to parse Python source code into Code Property
Graphs (AST, CFG, DFG/CDG) and export them into JSON format under data/cpg_json/.

Includes strict process isolation, timeout controls, JVM heap caps, and graceful
per-file fallback if directory-level parsing encounters syntax errors.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.cpg_extractor")


class JoernExtractor:
    """
    Manages execution of Joern CLI tools (joern-parse, joern-export) with
    resilient error handling, heap limits, and cleanup routines.
    """

    def __init__(
        self,
        joern_bin_dir: Optional[Path] = None,
        timeout: int = 180,
        jvm_max_heap: str = "4G"
    ):
        self.timeout = timeout
        self.jvm_max_heap = jvm_max_heap
        self.joern_parse_cmd, self.joern_export_cmd = self._resolve_joern_binaries(joern_bin_dir)
        self.error_log_path = Path("data/cpg_json/cpg_extraction_errors.log")

    def _resolve_joern_binaries(self, joern_bin_dir: Optional[Path]) -> Tuple[str, str]:
        """
        Locates joern-parse and joern-export binaries across PATH and standard install directories.
        """
        search_paths = []
        if joern_bin_dir:
            search_paths.extend([joern_bin_dir, joern_bin_dir / "bin"])

        home_dir = Path.home()
        search_paths.extend([
            home_dir / "bin" / "joern",
            home_dir / "bin" / "joern" / "bin",
            home_dir / "bin" / "joern" / "joern-cli",
            home_dir / ".local" / "bin",
            Path("/usr/local/bin"),
            Path("/opt/joern")
        ])

        parse_bin = shutil.which("joern-parse")
        export_bin = shutil.which("joern-export")

        if not parse_bin or not export_bin:
            for p in search_paths:
                candidate_parse = p / "joern-parse"
                candidate_export = p / "joern-export"
                if candidate_parse.is_file() and os.access(candidate_parse, os.X_OK):
                    parse_bin = str(candidate_parse)
                if candidate_export.is_file() and os.access(candidate_export, os.X_OK):
                    export_bin = str(candidate_export)
                if parse_bin and export_bin:
                    break

        if not parse_bin or not export_bin:
            logger.warning(
                "Joern CLI binaries (joern-parse / joern-export) not detected in system PATH or standard folders. "
                "Ensure setup.sh has run or specify --joern-path."
            )
            # Default to command names so subprocess provides clear error if invoked
            parse_bin = parse_bin or "joern-parse"
            export_bin = export_bin or "joern-export"

        logger.info(f"Resolved Joern Parse: {parse_bin}")
        logger.info(f"Resolved Joern Export: {export_bin}")
        return parse_bin, export_bin

    def _get_env_with_jvm_opts(self) -> dict:
        """
        Configures JVM memory boundaries to respect the RTX 5060 8GB host memory budget.
        """
        env = os.environ.copy()
        env["JAVA_OPTS"] = f"-Xmx{self.jvm_max_heap} -Xms512M -XX:+UseG1GC"
        return env

    def _log_failure(self, target: Path, stage: str, stderr: str, stdout: str) -> None:
        """
        Logs individual file/module failures to a persistent error audit file.
        """
        self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.error_log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Target: {target} | Stage: {stage}\n")
            f.write(f"--- STDOUT ---\n{stdout[:2000]}\n")
            f.write(f"--- STDERR ---\n{stderr[:2000]}\n")
            f.write("=" * 60 + "\n")

    def parse_and_export(
        self,
        source_target: Path,
        output_dir: Path
    ) -> bool:
        """
        Runs joern-parse followed by joern-export --repr=all --format=json.
        Returns True if successful, False otherwise.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        env = self._get_env_with_jvm_opts()

        with tempfile.TemporaryDirectory(prefix="nodus_cpg_") as temp_dir:
            temp_cpg_path = Path(temp_dir) / "cpg.bin"

            # ------------------------------------------------------------------
            # Stage 1: Parse AST/CFG into CPG binary
            # ------------------------------------------------------------------
            parse_cmd = [
                self.joern_parse_cmd,
                str(source_target),
                "--output", str(temp_cpg_path)
            ]

            try:
                logger.debug(f"Running joern-parse on: {source_target}")
                parse_proc = subprocess.run(
                    parse_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.timeout,
                    env=env
                )
                if parse_proc.returncode != 0:
                    self._log_failure(source_target, "joern-parse", parse_proc.stderr, parse_proc.stdout)
                    logger.warning(f"joern-parse returned error code {parse_proc.returncode} on {source_target.name}")
                    return False

            except subprocess.TimeoutExpired:
                logger.warning(f"joern-parse timed out ({self.timeout}s) on {source_target.name}")
                self._log_failure(source_target, "joern-parse", f"Timeout ({self.timeout}s)", "")
                return False
            except Exception as e:
                logger.warning(f"Execution error on joern-parse for {source_target.name}: {e}")
                self._log_failure(source_target, "joern-parse", str(e), "")
                return False

            if not temp_cpg_path.exists() or temp_cpg_path.stat().st_size == 0:
                logger.warning(f"CPG binary was not generated for {source_target.name}")
                return False

            # ------------------------------------------------------------------
            # Stage 2: Export CPG into JSON representations
            # ------------------------------------------------------------------
            export_cmd = [
                self.joern_export_cmd,
                str(temp_cpg_path),
                "--repr=all",
                "--format=json",
                f"--out={output_dir}"
            ]

            try:
                logger.debug(f"Running joern-export into: {output_dir}")
                export_proc = subprocess.run(
                    export_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.timeout,
                    env=env
                )
                if export_proc.returncode != 0:
                    # In some Joern versions, format is graphson or out flag is --out <dir>
                    fallback_cmd = [
                        self.joern_export_cmd,
                        str(temp_cpg_path),
                        "--repr=all",
                        "--format=graphson",
                        f"--out={output_dir}"
                    ]
                    fallback_proc = subprocess.run(
                        fallback_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=self.timeout,
                        env=env
                    )
                    if fallback_proc.returncode != 0:
                        self._log_failure(source_target, "joern-export", export_proc.stderr, export_proc.stdout)
                        logger.warning(f"joern-export failed on {source_target.name}")
                        return False

            except subprocess.TimeoutExpired:
                logger.warning(f"joern-export timed out ({self.timeout}s) on {source_target.name}")
                self._log_failure(source_target, "joern-export", f"Timeout ({self.timeout}s)", "")
                return False
            except Exception as e:
                logger.warning(f"Execution error on joern-export for {source_target.name}: {e}")
                self._log_failure(source_target, "joern-export", str(e), "")
                return False

        return True

    def process_directory(
        self,
        raw_root: Path,
        cpg_json_root: Path,
        file_by_file: bool = False,
        max_files: Optional[int] = None
    ) -> dict:
        """
        Parses all Python code in data/raw/ and exports JSON graphs to data/cpg_json/.
        Implements automatic per-file fallback if a directory parse fails.
        """
        stats = {"total_files": 0, "successful_exports": 0, "failed_exports": 0}
        all_py_files = sorted(list(raw_root.rglob("*.py")))

        if max_files:
            all_py_files = all_py_files[:max_files]

        stats["total_files"] = len(all_py_files)
        logger.info(f"Identified {len(all_py_files)} Python source files under {raw_root}")

        if not all_py_files:
            logger.warning(f"No Python source files discovered in {raw_root}.")
            return stats

        # Process each dataset repository
        for sub_repo in [d for d in raw_root.iterdir() if d.is_dir()]:
            repo_name = sub_repo.name
            repo_py_files = [f for f in all_py_files if sub_repo in f.parents or f == sub_repo]

            if not repo_py_files:
                continue

            logger.info(f"--- Processing repository: {repo_name} ({len(repo_py_files)} files) ---")
            repo_out_dir = cpg_json_root / repo_name
            repo_out_dir.mkdir(parents=True, exist_ok=True)

            if not file_by_file:
                # Attempt module/repo-level parsing first for performance
                logger.info(f"Attempting batch parse for {repo_name}...")
                success = self.parse_and_export(sub_repo, repo_out_dir)
                if success:
                    exported_files = list(repo_out_dir.glob("*.json"))
                    if exported_files:
                        logger.info(f"Batch parse successful for {repo_name}: {len(exported_files)} JSON graph(s).")
                        stats["successful_exports"] += len(repo_py_files)
                        continue
                logger.info(f"Batch parse not possible or failed. Degrading to resilient file-by-file parsing...")

            # Resilient File-by-File Processing
            for py_file in repo_py_files:
                rel_path = py_file.relative_to(sub_repo)
                file_slug = str(rel_path).replace(os.sep, "_").replace(".py", "")
                target_json_dir = repo_out_dir / file_slug

                if target_json_dir.exists() and any(target_json_dir.glob("*.json")):
                    logger.debug(f"Already exported: {rel_path}. Skipping.")
                    stats["successful_exports"] += 1
                    continue

                success = self.parse_and_export(py_file, target_json_dir)
                if success:
                    stats["successful_exports"] += 1
                    logger.info(f"  [OK] Exported CPG JSON: {rel_path} -> {target_json_dir.name}")
                else:
                    stats["failed_exports"] += 1
                    logger.warning(f"  [SKIP] Failed CPG extraction for {rel_path} (recorded in error log)")

        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Nodus Joern CPG Extractor (Phase 1)"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/raw",
        help="Path to raw source code directory (default: data/raw)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/cpg_json",
        help="Path to output directory for Joern JSON graphs (default: data/cpg_json)"
    )
    parser.add_argument(
        "--joern-path",
        type=str,
        default=None,
        help="Optional custom installation directory for Joern binaries."
    )
    parser.add_argument(
        "--file-by-file",
        action="store_true",
        help="Enforce strict file-by-file isolation rather than attempting batch folder parsing."
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum files to parse (useful for smoke tests)."
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Timeout in seconds per Joern CLI call (default: 180s)."
    )
    parser.add_argument(
        "--heap",
        type=str,
        default="4G",
        help="JVM Max Heap limit (default: 4G for RTX 5060 laptop environment)."
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    joern_bin = Path(args.joern_path).resolve() if args.joern_path else None

    logger.info(f"Source Code Input: {input_dir}")
    logger.info(f"CPG JSON Destination: {output_dir}")

    extractor = JoernExtractor(
        joern_bin_dir=joern_bin,
        timeout=args.timeout,
        jvm_max_heap=args.heap
    )

    stats = extractor.process_directory(
        raw_root=input_dir,
        cpg_json_root=output_dir,
        file_by_file=args.file_by_file,
        max_files=args.max_files
    )

    logger.info("=== Joern Extraction Summary ===")
    logger.info(f"Total Python Files: {stats['total_files']}")
    logger.info(f"Successful Exports: {stats['successful_exports']}")
    logger.info(f"Failed Exports:     {stats['failed_exports']}")
    logger.info("CPG Extraction phase completed.")


if __name__ == "__main__":
    main()
