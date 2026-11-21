#!/usr/bin/env python3
"""
Nodus - Joern CPG extractor (src/data_prep/cpg_extractor.py).

Runs ``joern-parse`` + ``joern-export --repr=all --format=graphson`` per Python file and
writes  data/cpg_json/<repo>/<slug>/{export.json, nodus_meta.json}.

Fixes over the Phase-4 version (which silently produced *zero* Joern graphs):
  * Joern 4.x has no ``--format=json``: it prints "Option --format ... not found" but
    exits 0, so the old code never reached its GraphSON fallback. GraphSON is now used
    directly and success is verified by the exported file, not by the exit code.
  * joern-export refuses to write into an existing directory: export goes to a fresh
    temporary directory and is moved into place atomically.
  * nodus_meta.json records the exact source path -> no fuzzy slug matching downstream.
  * --workers N runs N JVMs in parallel (each capped by --heap); --resume skips done files.

Note: Joern's GraphSON is large (~5 MB for a 40-line module) and a JVM start costs
~3-5 s per file. For corpus construction the Python-native backend
(graph_converter.py --backend python) produces the same schema far faster; this
extractor exists for experiments that need Joern's own analyses.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.graph_converter import META_FILE, iter_python_files, slug_for  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.cpg_extractor")


class JoernExtractor:
    def __init__(self, joern_bin_dir: Optional[Path] = None, timeout: int = 180,
                 jvm_max_heap: str = "3G", error_log: Optional[Path] = None):
        self.timeout = timeout
        self.jvm_max_heap = jvm_max_heap
        self.joern_parse_cmd, self.joern_export_cmd = self._resolve_joern_binaries(joern_bin_dir)
        self.error_log_path = error_log or PROJECT_ROOT / "data" / "cpg_json" / "cpg_extraction_errors.log"

    @property
    def available(self) -> bool:
        return bool(self.joern_parse_cmd and self.joern_export_cmd)

    @staticmethod
    def _resolve_joern_binaries(joern_bin_dir: Optional[Path]) -> Tuple[Optional[str], Optional[str]]:
        candidates: List[Path] = []
        if joern_bin_dir:
            candidates += [joern_bin_dir, joern_bin_dir / "bin", joern_bin_dir / "joern-cli"]
        env_dir = os.environ.get("JOERN_HOME")
        if env_dir:
            candidates += [Path(env_dir), Path(env_dir) / "joern-cli"]
        home = Path.home()
        candidates += [home / "bin" / "joern" / "joern-cli", home / "bin" / "joern",
                       home / "bin" / "joern" / "bin", home / ".local" / "bin",
                       Path("/usr/local/bin"), Path("/opt/joern/joern-cli")]
        parse_bin, export_bin = shutil.which("joern-parse"), shutil.which("joern-export")
        for c in candidates:
            if parse_bin and export_bin:
                break
            p, e = c / "joern-parse", c / "joern-export"
            if not parse_bin and p.is_file() and os.access(p, os.X_OK):
                parse_bin = str(p)
            if not export_bin and e.is_file() and os.access(e, os.X_OK):
                export_bin = str(e)
        if not (parse_bin and export_bin):
            logger.warning("Joern CLI (joern-parse / joern-export) not found; Joern backend unavailable.")
            return None, None
        return parse_bin, export_bin

    def _env(self) -> dict:
        env = os.environ.copy()
        env["JAVA_OPTS"] = f"-Xmx{self.jvm_max_heap} -Xms256M -XX:+UseG1GC"
        return env

    def _log_failure(self, target: Path, stage: str, detail: str) -> None:
        self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.error_log_path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {target} | {stage}\n{detail[:2000]}\n{'=' * 60}\n")

    def _run(self, cmd: List[str], target: Path, stage: str) -> bool:
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  timeout=self.timeout, env=self._env())
        except subprocess.TimeoutExpired:
            self._log_failure(target, stage, f"timeout after {self.timeout}s")
            return False
        except OSError as e:
            self._log_failure(target, stage, str(e))
            return False
        out = (proc.stdout or "") + (proc.stderr or "")
        # Joern's CLI parser exits 0 on unknown options; treat its error banner as failure.
        if proc.returncode != 0 or "Error: Option" in out or "Try --help" in out:
            self._log_failure(target, stage, out)
            return False
        return True

    def parse_and_export(self, source_target: Path, output_dir: Path, source_rel: Optional[str] = None) -> bool:
        """
        Parses one file (or directory) and writes a GraphSON export to ``output_dir``.
        ``output_dir`` is replaced atomically; returns True only if a non-empty export exists.
        """
        if not self.available:
            return False
        with tempfile.TemporaryDirectory(prefix="nodus_cpg_") as tmp:
            tmp = Path(tmp)
            cpg_bin = tmp / "cpg.bin"
            if not self._run([self.joern_parse_cmd, str(source_target), "--output", str(cpg_bin)],
                             source_target, "joern-parse"):
                return False
            if not cpg_bin.exists() or cpg_bin.stat().st_size == 0:
                self._log_failure(source_target, "joern-parse", "no cpg.bin produced")
                return False
            export_dir = tmp / "export"              # must NOT exist beforehand
            if not self._run([self.joern_export_cmd, str(cpg_bin), "--repr=all", "--format=graphson",
                              f"--out={export_dir}"], source_target, "joern-export"):
                return False
            exports = [f for f in export_dir.rglob("*") if f.is_file() and f.stat().st_size > 0] \
                if export_dir.exists() else []
            if not exports:
                self._log_failure(source_target, "joern-export", "export directory empty")
                return False
            (export_dir / META_FILE).write_text(json.dumps({"source": source_rel or str(source_target),
                                                            "backend": "joern"}), encoding="utf-8")
            if output_dir.exists():
                shutil.rmtree(output_dir)
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(export_dir), str(output_dir))
        return True

    def process_directory(self, raw_root: Path, cpg_json_root: Path, max_files: Optional[int] = None,
                          workers: int = 1, resume: bool = True) -> dict:
        files = list(iter_python_files(raw_root))
        if max_files:
            files = files[:max_files]
        stats = {"total_files": len(files), "successful_exports": 0, "failed_exports": 0, "skipped_existing": 0}
        jobs = []
        for py in files:
            rel = str(py.relative_to(raw_root)).replace(os.sep, "/")
            out = cpg_json_root / rel.split("/", 1)[0] / slug_for(rel)
            if resume and (out / META_FILE).exists():
                stats["skipped_existing"] += 1
                continue
            jobs.append((py, out, rel))
        logger.info(f"{len(jobs)} files to export with {workers} worker(s) "
                    f"({stats['skipped_existing']} already exported).")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(self.parse_and_export, py, out, rel): rel for py, out, rel in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                ok = fut.result()
                stats["successful_exports" if ok else "failed_exports"] += 1
                if i % 50 == 0:
                    logger.info(f"  {i}/{len(jobs)} done ({stats['failed_exports']} failed)")
        return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Nodus Joern CPG extractor (GraphSON)")
    p.add_argument("--input-dir", default="data/raw")
    p.add_argument("--output-dir", default="data/cpg_json")
    p.add_argument("--joern-path", default=None)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--heap", default="3G", help="JVM max heap per worker")
    p.add_argument("--workers", type=int, default=1, help="parallel JVMs (RAM: workers x heap)")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    ex = JoernExtractor(Path(args.joern_path).resolve() if args.joern_path else None,
                        timeout=args.timeout, jvm_max_heap=args.heap)
    if not ex.available:
        sys.exit(1)
    stats = ex.process_directory(Path(args.input_dir).resolve(), Path(args.output_dir).resolve(),
                                 max_files=args.max_files, workers=args.workers, resume=not args.no_resume)
    logger.info(f"=== Joern extraction summary === {stats}")


if __name__ == "__main__":
    main()
