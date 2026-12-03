"""
Nodus - refactoring request helpers (src/api/refactoring.py).

What the /refactor-smell and /agents/refactor endpoints (and the agent benchmark) share between
the analysis and the orchestrator:

  Where              where a module lives: project sources for the caller check, the directory the
                     behaviour check runs in, and whether the server may trust it
  make_behaviour     project tests / an extra request test file / characterization
  build_task         findings + HCGS summary -> orchestrator TaskInput
  legacy_writer      the Iteration 1 Programmer (legacy prompts) as an orchestrator writer
  legacy_*           the Iteration 1 response shape of /refactor-smell (HTTP errors, verification)

Nothing here reads the API's global state: the LLM clients are passed in.
"""

from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from src.agents import graph_summary as hcgs
from src.agents.behaviour import Characterization, ProjectTests, test_spec
from src.agents.llm_client import Completion, LLMError
from src.agents.orchestrator import ERR_NO_CODE, ERR_TRUNCATED, TaskInput
from src.agents.schemas import AttemptRecord, RefactoringResponse
from src.api.scoping import RefactorScope
from src.api.verification import repair_feedback, smell_delta
from src.sandbox import docker_runner as dr

EXTRA_TEST_FILE = "test_nodus_request.py"


@dataclass
class Where:
    """Where the module lives, for the caller check, the tests and characterization."""
    rel: str                                # repository-relative path (import name, caller check)
    sources: Optional[Dict[str, str]]       # the project (None: a single file)
    root: Optional[Path]                    # directory holding the file (None: build one on demand)
    trusted: bool                           # a server workspace file (the unsandboxed runner may run it)
    test_root: Optional[Path] = None        # the configured test command applies here
    test_cmd: Optional[str] = None          # that command (default: NODUS_TEST_CMD)


def single_root(rel: str, code: str) -> Path:
    """A private directory holding one uploaded file (for characterization / request tests)."""
    d = dr.sandbox_dir() / "single" / hashlib.sha256(f"{rel}\n{code}".encode("utf-8")).hexdigest()[:16]
    f = d / rel
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(code, encoding="utf-8")
    return d


_SKIP_DIRS = {".git", ".hg", ".tox", ".venv", "venv", "env", "node_modules", "__pycache__", "build", "dist",
              "site-packages"}


def discovered_tests(root: Path, limit: int = 5000) -> Optional[dr.TestSpec]:
    """A pytest spec for a project that ships its own tests (``test_*.py`` / ``*_test.py``), or
    None. Used for uploaded / GitHub projects, which never get a server-configured command; they
    run in the Docker sandbox only."""
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        for f in filenames:
            seen += 1
            if f.endswith(".py") and (f.startswith("test_") or f.endswith("_test.py")):
                src = "src" if (root / "src").is_dir() else "."
                return dr.TestSpec(pytest_args=["-q"], source_root=src, command="pytest -q (the project's own tests)")
            if seen > limit:
                return None
    return None


def characterization_available(scope: RefactorScope, llm: Any) -> bool:
    """Characterization needs one target entity, an LLM and the Docker sandbox."""
    return (scope.mode == "entity" and llm is not None and dr.sandbox_mode() == "docker"
            and dr.docker_available())


def make_behaviour(kind: str, where: Where, code: str, scope: RefactorScope, *, llm: Any, rid: str, seed: int,
                   test_code: Optional[str] = None):
    """The behaviour check for a request (None: not checked)."""
    cmd = (where.test_cmd if where.test_cmd is not None else os.environ.get("NODUS_TEST_CMD", "")).strip()

    def tests():
        if test_code:
            root = where.root or single_root(where.rel, code)
            spec = test_spec(cmd) if (cmd and where.test_root is not None) else dr.TestSpec(pytest_args=["-q"])
            spec.pytest_args = [*spec.pytest_args, EXTRA_TEST_FILE]
            return ProjectTests(root, where.rel, spec, trusted=False, request_id=rid,
                                extra_files={EXTRA_TEST_FILE: test_code})
        if cmd and where.test_root is not None:
            return ProjectTests(where.test_root, where.rel, test_spec(cmd), trusted=where.trusted, request_id=rid)
        # an uploaded / imported project with its own test suite: Docker only (never unsandboxed)
        if where.sources is not None and where.root is not None and not where.trusted \
                and dr.sandbox_mode() == "docker":
            spec = discovered_tests(where.root)
            if spec is not None:
                return ProjectTests(where.root, where.rel, spec, trusted=False, request_id=rid)
        return None

    def characterization():
        if not characterization_available(scope, llm):
            return None
        return Characterization(llm, where.root or single_root(where.rel, code), where.rel, seed=seed,
                                request_id=rid)

    if kind == "tests":
        return tests()
    if kind == "characterization":
        return characterization()
    if kind == "auto":
        return tests() or characterization()
    return None


def finding_lines(findings: List[Dict[str, Any]], scope: RefactorScope) -> List[str]:
    """The target's GNN findings, one line each (the task text)."""
    out = []
    for f in findings:
        if scope.mode == "entity" and not (scope.start <= int(f["line"]) <= scope.end):
            continue
        smells = ", ".join(f"{s['type']} ({s['probability']:.0%})" for s in f.get("predicted_smells", []))
        m = f.get("metrics") or {}
        metrics = ", ".join(f"{k}={v}" for k, v in m.items())
        out.append(f"{f['kind']} {f['name']} (lines {f['line']}-{f['end_line']}): P(smelly) max "
                   f"{f['max_probability']:.2f}" + (f"; {smells}" if smells else "") + (f"; {metrics}" if metrics else ""))
    return out


def build_task(findings: List[Dict[str, Any]], code: str, where: Where, scope: RefactorScope, context: str,
               focus: List[str]) -> TaskInput:
    entity = scope.mode == "entity"
    summary = hcgs.build(where.sources, where.rel, code, target=scope.name if entity else None,
                         target_src=scope.target, outline=scope.outline if entity else "", entity_text=context,
                         entity_nodes=sum(1 for ln in context.splitlines() if ln.startswith("  #")))
    return TaskInput(source=code, rel=where.rel, scope=scope, findings=focus + finding_lines(findings, scope),
                     summary=summary, sources=where.sources)


def target_lines(code: str, target: str) -> List[int]:
    """The first line of a top-level function or class (``Class.method`` selects its class)."""
    top = target.split(".", 1)[0]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise HTTPException(422, f"The source is not valid Python (line {e.lineno}: {e.msg}).")
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == top:
            return [n.lineno]
    raise HTTPException(400, f"target '{target}' is not a top-level function or class of this file")


# ------------------------------------------------------------------------------------------
# Iteration 1 /refactor-smell compatibility
# ------------------------------------------------------------------------------------------
def legacy_writer(client: Any, code: str, context: str, context_small: str, smell_details: str,
                  scope: RefactorScope, metrics: Dict[int, Dict[str, Any]]):
    """The Iteration 1 Programmer (legacy prompts via ``client.generate_refactoring``) as an
    orchestrator writer; a repair re-sends the findings plus the verifier's feedback on the
    previous attempt."""
    async def write(n: int, last: Optional[AttemptRecord]) -> Completion:
        details = smell_details
        if last is not None and last.verification is not None:
            v, run = last.verification, last.verification.behaviour
            details = smell_details + "\n\n" + repair_feedback(
                {"problems": v.problems, "tests": {"verdict": run.verdict, "output_tail": run.output_tail} if run else None})
        res = await client.generate_refactoring(code, context, details, fallback_graph_str=context_small, scope=scope)
        if not res.get("success"):
            raise LLMError(str(res.get("error")), status=413 if res.get("too_long") else 503)
        metrics[n] = res
        return Completion(text=res.get("refactored_patch") or "", role="programmer", model=str(res.get("model") or ""),
                          prompt_tokens=int(res.get("prompt_tokens") or 0),
                          completion_tokens=int(res.get("eval_tokens") or 0),
                          cached_prompt_tokens=res.get("cached_prompt_tokens"), reasoning_tokens=0, estimated=False,
                          latency_ms=float(res.get("duration_seconds") or 0.0) * 1000.0,
                          finish_reason="length" if res.get("truncated") else "stop", sampling={})
    return write


def legacy_http_failure(resp: RefactoringResponse) -> HTTPException:
    """The Iteration 1 HTTP error for a request whose first attempt produced no usable code."""
    a = resp.attempts[0] if resp.attempts else None
    err = (a.error if a is not None else None) or "no attempt produced code"
    if err.startswith("LLM call failed: "):
        return HTTPException(resp.failure_status or 503, f"Coder Agent (Ollama) failed: {err[len('LLM call failed: '):]}")
    if err == ERR_TRUNCATED:
        return HTTPException(422, "The model's answer was cut off at the generation limit; nothing was written. "
                                  "Try a smaller file or class.")
    if err == ERR_NO_CODE:
        return HTTPException(422, "The model did not return a Python code block; nothing was written.")
    if err.startswith("invalid Python ("):
        return HTTPException(422, f"The model returned invalid Python ({err[len('invalid Python ('):-1]}); "
                                  "nothing was written.")
    return HTTPException(resp.failure_status or 422, err)


def legacy_ok(a: AttemptRecord) -> bool:
    """Iteration 1 ``verified``: no verifier problem and no failing / inconclusive behaviour check
    (without a configured check it stays True; ``status`` carries the §4.2 level)."""
    v = a.verification
    return (v is not None and a.module is not None and not v.problems
            and v.behaviour_status in ("tests_pass", "characterized_pass", "not_checked"))


def legacy_verification(code: str, resp: RefactoringResponse, chosen: AttemptRecord,
                        scope: RefactorScope) -> Dict[str, Any]:
    v = chosen.verification
    run = v.behaviour
    tests = None if run is None else {"command": run.command, "returncode_before": run.returncode_before,
                                      "returncode_after": run.returncode_after, "verdict": run.verdict,
                                      "output_tail": run.output_tail, "kind": run.kind}
    history: List[Dict[str, Any]] = []
    for a in resp.attempts:
        if a.module is None:
            history.append({"attempt": a.number, "error": (a.error or "")[:200]})
        else:
            b = a.verification.behaviour
            history.append({"attempt": a.number, "verified": legacy_ok(a), "problems": a.verification.problems,
                            "behaviour": b.verdict if b is not None else "not_checked"})
    return {
        "interface": {"removed": v.removed, "changed": v.incompatible},
        "smells": smell_delta(code, chosen.module, scope.name if scope.mode == "entity" else None),
        "tests": tests, "interface_preserved": v.interface_preserved,
        "behaviour": run.verdict if run is not None else "not_checked", "problems": v.problems,
        "verified": legacy_ok(chosen), "attempts": history, "chosen_attempt": chosen.number,
        # Iteration 2 (instructions_iteration_2.md §4.2)
        "status": resp.status, "safe": v.safe, "verified_strict": v.verified, "improved": v.improved,
        "behaviour_status": v.behaviour_status, "external_callers": v.external_callers,
        "external_resolved": v.external_resolved, "external_breaks": v.external_breaks,
        "target_smells": resp.target_smells, "target_smells_resolved": v.target_smells_resolved,
        "pipeline": resp.pipeline, "notes": resp.warnings,
    }
