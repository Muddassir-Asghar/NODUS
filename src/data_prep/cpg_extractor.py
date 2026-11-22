#!/usr/bin/env python3
"""
Nodus - Joern CPG extractor (src/data_prep/cpg_extractor.py).

Builds Joern 4.0.653 CPGs for the corpus and writes one compact export per Python file:
    data/cpg_json/<repo>/<slug>/{export.json, nodus_meta.json}
which graph_converter.py --backend joern turns into schema-v2 PyG graphs.

How (batched; replaces the per-file GraphSON export):
  1. files are grouped per repository into batches of up to --batch-lines source lines and
     copied, under their path relative to data/raw, into a temporary directory;
  2. one ``joern-parse`` per batch builds the CPG (pysrc2cpg + base, control-flow and
     data-flow layers);
  3. one ``joern --script joern_export.sc`` per batch writes every file's own nodes (FILE +
     AST descendants of its NAMESPACE_BLOCK) and the relations between them, without the
     relations and bookkeeping nodes the schema drops.
Two JVM starts per batch instead of per file, and ~20x less output than ``joern-export
--repr=all --format=graphson`` (which also kept the parameters and blocks of external stubs
such as <operator>.assignment as orphan nodes). Edges between files are not kept, matching
the per-file Python backend.

Robustness: a batch that fails (error, timeout, out of memory) is split in half and retried
down to single files; files missing from a successful CPG are logged; --resume (default)
skips files whose nodus_meta.json exists, so an interrupted run continues where it stopped.
nodus_meta.json is written last and marks a file as done.

The API's Joern pipeline uses the same code path for one file (parse_and_export), so
training and inference graphs are built identically.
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
from threading import Lock
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corpus import is_test_or_migration  # noqa: E402
from src.data_prep.graph_converter import (  # noqa: E402
    META_FILE, def_spans, iter_python_files, slug_for,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.cpg_extractor")

EXPORT_SCRIPT = Path(__file__).resolve().parent / "joern_export.sc"
EXPORT_FILE = "export.json"


class Job:
    """One source file: absolute path, path relative to data/raw, destination directory."""
    __slots__ = ("src", "rel", "dest", "lines")

    def __init__(self, src: Path, rel: str, dest: Path):
        self.src, self.rel, self.dest = src, rel, dest
        try:
            with open(src, "rb") as fh:
                self.lines = max(1, sum(1 for _ in fh))
        except OSError:
            self.lines = 1


class JoernExtractor:
    def __init__(self, joern_bin_dir: Optional[Path] = None, timeout: int = 180,
                 jvm_max_heap: str = "3G", error_log: Optional[Path] = None,
                 tmp_dir: Optional[Path] = None):
        self.timeout = timeout                  # seconds per JVM call for a small batch
        self.jvm_max_heap = jvm_max_heap
        self.tmp_dir = tmp_dir
        self.joern_parse_cmd, self.joern_cmd = self._resolve_joern_binaries(joern_bin_dir)
        self.error_log_path = error_log or PROJECT_ROOT / "data" / "cpg_json" / "cpg_extraction_errors.log"
        self._log_lock = Lock()

    @property
    def available(self) -> bool:
        return bool(self.joern_parse_cmd and self.joern_cmd and EXPORT_SCRIPT.is_file())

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
        found: Dict[str, Optional[str]] = {"joern-parse": shutil.which("joern-parse"), "joern": shutil.which("joern")}
        for name in found:
            for c in candidates:
                if found[name]:
                    break
                p = c / name
                if p.is_file() and os.access(p, os.X_OK):
                    found[name] = str(p)
        if not all(found.values()):
            logger.warning("Joern CLI (joern-parse / joern) not found; Joern backend unavailable.")
            return None, None
        return found["joern-parse"], found["joern"]

    def _env(self) -> dict:
        env = os.environ.copy()
        env["JAVA_OPTS"] = f"-Xmx{self.jvm_max_heap} -Xms256M -XX:+UseG1GC"
        return env

    def _log_failure(self, target: str, stage: str, detail: str) -> None:
        with self._log_lock:
            self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.error_log_path, "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {target} | {stage}\n{detail[-2000:]}\n{'=' * 60}\n")

    def _run(self, cmd: List[str], cwd: Path, timeout: int) -> Tuple[bool, str]:
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  timeout=timeout, env=self._env(), cwd=cwd)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"
        except OSError as e:
            return False, str(e)
        out = proc.stdout or ""
        # Joern's CLI parser exits 0 on unknown options; treat its error banner as failure.
        if proc.returncode != 0 or "Error: Option" in out or "Try --help" in out:
            return False, f"exit {proc.returncode}\n{out}"
        return True, out

    # ---- one batch --------------------------------------------------------------------------
    def _batch_timeout(self, jobs: Sequence[Job]) -> int:
        return int(self.timeout + 0.03 * sum(j.lines for j in jobs))

    def _export_once(self, jobs: Sequence[Job]) -> Tuple[List[Job], List[Job], str]:
        """Parses + exports one batch. Returns (done, missing-from-CPG, error) - error set means
        the whole batch failed and nothing was written."""
        with tempfile.TemporaryDirectory(prefix="nodus_joern_", dir=self.tmp_dir) as tmp:
            tmp = Path(tmp)
            src_root, out_root = tmp / "src", tmp / "out"
            lines = []
            for i, j in enumerate(jobs):
                staged = src_root / j.rel
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(j.src, staged)
                lines.append(f"{j.rel}\t{out_root / str(i)}")
            (tmp / "map.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            timeout = self._batch_timeout(jobs)
            ok, out = self._run([self.joern_parse_cmd, str(src_root), "--output", str(tmp / "cpg.bin")],
                                tmp, timeout)
            if not ok or not (tmp / "cpg.bin").is_file() or (tmp / "cpg.bin").stat().st_size == 0:
                return [], [], f"joern-parse: {out if not ok else 'no cpg.bin produced'}"
            ok, out = self._run([self.joern_cmd, "--script", str(EXPORT_SCRIPT),
                                 "--param", f"cpgFile={tmp / 'cpg.bin'}", "--param", f"mapFile={tmp / 'map.tsv'}"],
                                tmp, timeout)
            if not ok or "NODUS_EXPORTED" not in out:
                return [], [], f"joern-export-script: {out}"
            done, missing = [], []
            for i, j in enumerate(jobs):
                exp = out_root / str(i) / EXPORT_FILE
                # no <module> method = pysrc2cpg could not parse the file (only its FILE node is left)
                if not exp.is_file() or '"NAME":"<module>"' not in exp.read_text(encoding="utf-8"):
                    missing.append(j)
                    continue
                spans = def_spans(j.src.read_text(encoding="utf-8", errors="replace"))
                (out_root / str(i) / META_FILE).write_text(
                    json.dumps({"source": j.rel, "backend": "joern", "export": "compact-v1",
                                "python3_parsable": spans is not None, "def_spans": spans or {}}),
                    encoding="utf-8")
                if j.dest.exists():
                    shutil.rmtree(j.dest)
                j.dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_dest = j.dest.with_name(j.dest.name + ".tmp")
                if tmp_dest.exists():
                    shutil.rmtree(tmp_dest)
                shutil.copytree(out_root / str(i), tmp_dest)
                os.replace(tmp_dest, j.dest)        # nodus_meta.json appears atomically with the export
                done.append(j)
            return done, missing, ""

    def export_batch(self, jobs: Sequence[Job]) -> Tuple[int, int]:
        """Exports a batch, splitting it on failure. Returns (exported, failed)."""
        if not jobs:
            return 0, 0
        done, missing, err = self._export_once(jobs)
        if not err:
            for j in missing:
                self._log_failure(j.rel, "joern-parse", "file not in the CPG (frontend could not parse it)")
            return len(done), len(missing)
        if len(jobs) == 1:
            self._log_failure(jobs[0].rel, "batch of 1", err)
            return 0, 1
        logger.warning(f"batch of {len(jobs)} files failed ({err.splitlines()[0][:120]}); splitting")
        mid = len(jobs) // 2
        a = self.export_batch(jobs[:mid])
        b = self.export_batch(jobs[mid:])
        return a[0] + b[0], a[1] + b[1]

    def parse_and_export(self, source_target: Path, output_dir: Path, source_rel: Optional[str] = None) -> bool:
        """One file -> ``output_dir`` (API inference path; same export as the corpus)."""
        if not self.available:
            return False
        rel = (source_rel or Path(source_target).name).replace("\\", "/").lstrip("/")
        exported, _ = self.export_batch([Job(Path(source_target), rel, Path(output_dir))])
        return exported == 1

    # ---- corpus ---------------------------------------------------------------------------
    @staticmethod
    def make_batches(jobs: List[Job], batch_lines: int, batch_files: int) -> List[List[Job]]:
        by_repo: Dict[str, List[Job]] = {}
        for j in jobs:
            by_repo.setdefault(j.rel.split("/", 1)[0], []).append(j)
        batches: List[List[Job]] = []
        for repo_jobs in by_repo.values():
            cur, cur_lines = [], 0
            for j in repo_jobs:                     # path order keeps packages together
                if cur and (cur_lines + j.lines > batch_lines or len(cur) >= batch_files):
                    batches.append(cur)
                    cur, cur_lines = [], 0
                cur.append(j)
                cur_lines += j.lines
            if cur:
                batches.append(cur)
        batches.sort(key=lambda b: -sum(j.lines for j in b))   # largest first: better load balance
        return batches

    def process_directory(self, raw_root: Path, cpg_json_root: Path, max_files: Optional[int] = None,
                          workers: int = 1, resume: bool = True, include_tests: bool = False,
                          batch_lines: int = 15000, batch_files: int = 300,
                          repos: Optional[List[str]] = None) -> dict:
        files = []
        for py in iter_python_files(raw_root):
            rel = str(py.relative_to(raw_root)).replace(os.sep, "/")
            if repos and rel.split("/", 1)[0] not in repos:
                continue
            if include_tests or not is_test_or_migration(rel):
                files.append((py, rel))
        if max_files:
            files = files[:max_files]
        stats = {"total_files": len(files), "successful_exports": 0, "failed_exports": 0, "skipped_existing": 0}
        jobs: List[Job] = []
        for py, rel in files:
            out = cpg_json_root / rel.split("/", 1)[0] / slug_for(rel)
            if resume and (out / META_FILE).exists():
                stats["skipped_existing"] += 1
                continue
            jobs.append(Job(py, rel, out))
        batches = self.make_batches(jobs, batch_lines, batch_files)
        total_lines = sum(j.lines for j in jobs)
        logger.info(f"{len(jobs)} files ({total_lines:,} lines) in {len(batches)} batches, {workers} worker(s), "
                    f"heap {self.jvm_max_heap} each ({stats['skipped_existing']} already exported).")
        t0, lines_done = time.time(), 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(self.export_batch, b): b for b in batches}
            for i, fut in enumerate(as_completed(futures), 1):
                ok, bad = fut.result()
                stats["successful_exports"] += ok
                stats["failed_exports"] += bad
                lines_done += sum(j.lines for j in futures[fut])
                el = time.time() - t0
                eta = el / max(lines_done, 1) * (total_lines - lines_done)
                logger.info(f"  batch {i}/{len(batches)} | files ok {stats['successful_exports']} "
                            f"failed {stats['failed_exports']} | {el / 60:.1f} min elapsed, ETA {eta / 60:.0f} min")
        stats["minutes"] = round((time.time() - t0) / 60, 1)
        return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Nodus Joern CPG extractor (batched, compact export)")
    p.add_argument("--input-dir", default="data/raw")
    p.add_argument("--output-dir", default="data/cpg_json")
    p.add_argument("--joern-path", default=None)
    p.add_argument("--repos", nargs="*", default=None, help="only these top-level directories of --input-dir")
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--timeout", type=int, default=180, help="seconds per JVM call (+0.03 s per source line)")
    p.add_argument("--heap", default="3G", help="JVM max heap per worker")
    p.add_argument("--workers", type=int, default=3, help="parallel batches (RAM: workers x heap)")
    p.add_argument("--batch-lines", type=int, default=15000, help="max source lines per batch")
    p.add_argument("--batch-files", type=int, default=300, help="max files per batch")
    p.add_argument("--tmp-dir", default=None, help="staging directory (use a Linux filesystem under WSL)")
    p.add_argument("--include-tests", action="store_true", help="also export test / migration files")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    ex = JoernExtractor(Path(args.joern_path).resolve() if args.joern_path else None,
                        timeout=args.timeout, jvm_max_heap=args.heap,
                        tmp_dir=Path(args.tmp_dir) if args.tmp_dir else None)
    if not ex.available:
        sys.exit(1)
    stats = ex.process_directory(Path(args.input_dir).resolve(), Path(args.output_dir).resolve(),
                                 max_files=args.max_files, workers=args.workers, resume=not args.no_resume,
                                 include_tests=args.include_tests, batch_lines=args.batch_lines,
                                 batch_files=args.batch_files, repos=args.repos)
    logger.info(f"=== Joern extraction summary === {stats}")
    if stats["successful_exports"] == 0 and stats["total_files"] > stats["skipped_existing"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
