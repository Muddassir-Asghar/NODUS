"""
Nodus - benchmark cases of the agent ablation (src/evaluation/agent_cases.py).

Shared by build_agent_cases.py (writes data/eval/agent_cases.json once) and agent_benchmark.py
(reads it, verifying its SHA-256 against agent_cases.meta.json on every load).

A case is fixed before any condition runs (instructions_iteration_2.md §5.1): repository, commit,
file, target and size bucket; the target's findings (the task text) and measured target smells;
the Python version and dependency files; the behaviour oracle (a pytest selection, or the frozen
characterization suite stored inline); writable_workspace; and the project root, used for the
repository level of the graph summary and for the external-caller check.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = PROJECT_ROOT / "data" / "eval" / "agent_cases.json"
META_SUFFIX = ".meta.json"
SCHEMA_VERSION = 1
BUCKETS = ("<60", "60-200", ">200")
SKIP_DIRS = {".git", ".hg", ".tox", ".venv", "venv", "env", "node_modules", "__pycache__", "build", "dist",
             "site-packages", ".eggs"}
MAX_SOURCE_BYTES = 400_000


def size_bucket(lines: int) -> str:
    return "<60" if lines < 60 else ("60-200" if lines <= 200 else ">200")


def stratified_order(candidates: Sequence[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """A fixed-seed random order that interleaves the size buckets (round-robin over the shuffled
    buckets), so selection that stops early keeps the buckets balanced."""
    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in sorted(candidates, key=lambda c: (c["file"], c["target"])):
        groups[c["size_bucket"]].append(c)
    for g in groups.values():
        rng.shuffle(g)
    out: List[Dict[str, Any]] = []
    order = [b for b in BUCKETS if groups.get(b)]
    while any(groups[b] for b in order):
        for b in order:
            if groups[b]:
                out.append(groups[b].pop(0))
    return out


def project_sources(root: Path, limit_files: int = 6000) -> Dict[str, str]:
    """Every .py file of a project (repository-relative paths), for the repository level and the
    external-caller check."""
    out: Dict[str, str] = {}
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            if not f.endswith(".py"):
                continue
            p = Path(dirpath) / f
            try:
                if p.stat().st_size > MAX_SOURCE_BYTES:
                    continue
                out[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(out) >= limit_files:
                return out
    return out


def dependency_files(root: Path) -> List[str]:
    return [f for f in ("pyproject.toml", "setup.cfg", "setup.py", "requirements.txt", "requirements-dev.txt")
            if (Path(root) / f).exists()]


def repo_commit(repo: str) -> Optional[str]:
    lock = PROJECT_ROOT / "data" / "raw" / "repos.lock.json"
    try:
        return json.loads(lock.read_text(encoding="utf-8")).get(repo, {}).get("commit")
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------
# frozen case file
# ------------------------------------------------------------------------------------------
def case_hash(case: Dict[str, Any]) -> str:
    """SHA-256 of one case's canonical JSON: a benchmark record is valid only for this exact case
    (so a case file rebuilt with more sets keeps the records of its unchanged cases)."""
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def meta_path(path: Path) -> Path:
    return Path(str(path)[:-len(".json")] + META_SUFFIX) if str(path).endswith(".json") else Path(str(path) + META_SUFFIX)


def write_cases(path: Path, cases: List[Dict[str, Any]], meta: Dict[str, Any], *, overwrite: bool = False) -> str:
    """Write the case file once (refuses to overwrite unless asked) and its hash next to it."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; cases are frozen (pass --overwrite to rebuild deliberately)")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema": SCHEMA_VERSION, "cases": cases}
    path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    digest = file_sha256(path)
    meta_path(path).write_text(json.dumps({**meta, "sha256": digest, "cases": len(cases)}, indent=2) + "\n",
                               encoding="utf-8")
    return digest


def load_cases(path: Path = CASES_PATH) -> Tuple[List[Dict[str, Any]], str]:
    """(cases, sha256); raises if the file does not match the hash recorded when it was written."""
    path = Path(path)
    digest = file_sha256(path)
    meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
    if meta.get("sha256") != digest:
        raise ValueError(f"{path} changed after it was frozen (sha256 {digest[:12]} != recorded "
                         f"{str(meta.get('sha256'))[:12]}); rebuild it with build_agent_cases.py")
    body = json.loads(path.read_text(encoding="utf-8"))
    return body["cases"], digest


# ------------------------------------------------------------------------------------------
# analysis (the API's CPG -> GNN -> findings path, with its loaded model)
# ------------------------------------------------------------------------------------------
@contextmanager
def api_state() -> Iterator[Any]:
    """The API module with its lifespan run (GNN, embedder, LLM clients loaded)."""
    os.environ.setdefault("NODUS_WORKSPACE_ROOTS", "data")
    from fastapi.testclient import TestClient
    from src.api import main_api
    with TestClient(main_api.app):
        yield main_api


def analyse_target(api: Any, root: Path, rel: str, target: str, k_hop: int = 2):
    """(code, scope, findings lines, entity-level context, measured target smells)."""
    from src.agents.orchestrator import measured_smells
    from src.api.refactoring import finding_lines, target_lines
    from src.api.scoping import choose_scope
    code = (Path(root) / rel).read_text(encoding="utf-8")
    an = api.analyse(code, rel, k_hop, "yaml", None)
    scope = choose_scope(code, an.findings, "entity", target_lines(code, target))
    context, _ = api.llm_context(an, scope, k_hop)
    return code, scope, finding_lines(an.findings, scope), context, measured_smells(code, scope.name)


def build_case_task(api: Any, case: Dict[str, Any], sources: Optional[Dict[str, str]]):
    """(TaskInput, notes): the analysis is re-run for the graph context; the task text uses the
    case's frozen findings."""
    from src.api.refactoring import Where, build_task
    root = PROJECT_ROOT / case["project_root"]
    code, scope, findings, context, smells = analyse_target(api, root, case["file"], case["target"])
    notes = []
    if hashlib.sha256(code.encode("utf-8")).hexdigest() != case["source_sha256"]:
        raise ValueError(f"{case['id']}: {case['file']} changed since the cases were built")
    if findings != case["findings"]:
        notes.append("the GNN findings differ from the frozen ones (the frozen ones are used)")
    where = Where(case["file"], sources, root, trusted=True)
    task = build_task([], code, where, scope, context, focus=list(case["findings"]))
    if case.get("mode") == "repository":
        # agents v2 (R1): the frozen call sites are the entities the Programmer may edit besides the target
        from src.api.repo_patch import CallSite
        sites = []
        for cs in case["call_sites"]:
            src = (sources or {}).get(cs["file"])
            if src is None or hashlib.sha256(src.encode("utf-8")).hexdigest() != cs["file_sha256"]:
                raise ValueError(f"{case['id']}: call-site file {cs['file']} changed since the cases were built")
            sites.append(CallSite(file=cs["file"], entity=cs["entity"], lines=list(cs["lines"]),
                                  texts=list(cs["texts"]), source=cs["source"]))
        task.mode, task.call_sites = "repository", sites
    return task, notes


# ------------------------------------------------------------------------------------------
# behaviour oracles
# ------------------------------------------------------------------------------------------
def oracle_spec(oracle: Dict[str, Any]):
    from src.sandbox import docker_runner as dr
    return dr.TestSpec(pytest_args=list(oracle.get("pytest_args") or []), source_root=oracle.get("source_root", "."),
                       extras=tuple(oracle.get("extras") or ()),
                       requirement_files=tuple(oracle.get("requirement_files") or ()),
                       writable_workspace=bool(oracle.get("writable_workspace", False)),
                       python=oracle.get("python") or dr.DEFAULT_PYTHON)


class FrozenCharacterization:
    """The case's frozen characterization suite (no LLM call at benchmark time)."""

    def __init__(self, suite, root: Path, rel: str, spec, request_id: str):
        self.suite, self.root, self.rel, self.spec, self.request_id = suite, root, rel, spec, request_id

    async def prepare(self, task: Any) -> list:
        return []

    async def check(self, original: str, patched: str, attempt: int, files: Optional[Dict[str, str]] = None):
        from src.sandbox import characterize as ch
        return await asyncio.to_thread(ch.compare, self.root, self.rel, patched, self.suite, self.spec,
                                       request_id=self.request_id, attempt=attempt, files=files)


def case_behaviour(case: Dict[str, Any], request_id: str):
    """The behaviour check of a case, always in the Docker sandbox."""
    from src.agents.behaviour import ProjectTests
    from src.sandbox import characterize as ch
    root = PROJECT_ROOT / case["project_root"]
    oracle = case["oracle"]
    spec = oracle_spec(oracle)
    if oracle["kind"] == "tests":
        return ProjectTests(root, case["file"], spec, trusted=False, request_id=request_id)
    if oracle["kind"] == "characterization":
        suite = ch.Suite(**oracle["suite"])
        return FrozenCharacterization(suite, root, case["file"], spec, request_id)
    raise ValueError(f"unknown oracle kind {oracle['kind']!r}")
