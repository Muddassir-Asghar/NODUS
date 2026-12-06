"""
Nodus - behaviour checks the orchestrator can use (src/agents/behaviour.py).

  ProjectTests       the project's pytest suite, original vs patched (Docker sandbox by default;
                     the unsandboxed fallback only for trusted server-workspace code)
  Characterization   the frozen characterization suite of the target (Docker), generated once
                     from the original by the Characterizer role
  choose()           "tests" | "characterization" | "auto" (tests -> characterization -> none) | "none"

A check that cannot run returns None (behaviour ``not_checked``) instead of guessing.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agents.llm_client import LLMError
from src.agents.schemas import BehaviourRun, LLMUsage
from src.sandbox import characterize as ch
from src.sandbox import docker_runner as dr

logger = logging.getLogger("nodus.behaviour")


def test_spec(cmd: str) -> dr.TestSpec:
    """TestSpec from a NODUS_TEST_CMD; a non-pytest command only works with the unsandboxed runner."""
    try:
        return dr.TestSpec.from_command(cmd)
    except ValueError:
        return dr.TestSpec(pytest_args=[], command=cmd)


class ProjectTests:
    def __init__(self, project_root: Path, rel: str, spec: dr.TestSpec, *, trusted: bool,
                 request_id: Optional[str] = None, extra_files: Optional[Dict[str, str]] = None):
        self.root, self.rel, self.spec, self.trusted, self.request_id = project_root, rel, spec, trusted, request_id
        self.extra_files = extra_files or None          # request-supplied tests: Docker only

    async def prepare(self, task: Any) -> List[LLMUsage]:
        return []

    def _run(self, original: str, patched: str, attempt: int,
             files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
        if dr.sandbox_mode() != "none" and not self.spec.pytest_args and self.spec.command:
            try:
                dr.TestSpec.from_command(self.spec.command)
            except ValueError:
                return BehaviourRun(kind="project_tests", sandbox="docker", command=self.spec.command,
                                    returncode_before=None, returncode_after=None, timed_out=False, duration_ms=0.0,
                                    verdict="error", output_tail="the Docker sandbox runs pytest commands only")
        try:
            return dr.run_behaviour_tests(self.root, self.rel, original, patched, self.spec, trusted=self.trusted,
                                          request_id=self.request_id, attempt=attempt, extra_files=self.extra_files,
                                          patched_files=files or None)
        except dr.SandboxError as e:
            return BehaviourRun(kind="project_tests", sandbox="docker", command=self.spec.command or self.spec.display(),
                                returncode_before=None, returncode_after=None, timed_out=False, duration_ms=0.0,
                                verdict="error", output_tail=str(e)[:1500])

    async def check(self, original: str, patched: str, attempt: int,
                    files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
        return await asyncio.to_thread(self._run, original, patched, attempt, files)


class Characterization:
    """Generates (or reuses) the frozen suite in ``prepare`` and compares each patch against it."""

    def __init__(self, llm: Any, project_root: Path, rel: str, *, spec: Optional[dr.TestSpec] = None, seed: int = 0,
                 request_id: Optional[str] = None):
        self.llm, self.root, self.rel = llm, project_root, rel
        self.spec = spec or dr.TestSpec(pytest_args=[], source_root=".")
        self.seed, self.request_id = seed, request_id
        self.suite: Optional[ch.Suite] = None
        self.note = ""

    async def prepare(self, task: Any) -> List[LLMUsage]:
        scope = task.scope
        if scope.mode != "entity":
            self.note = "characterization needs an entity target (file scope: not checked)"
            return []
        kind = "class" if task.source.splitlines()[scope.start - 1].lstrip().startswith("class ") else "function"
        try:
            suite, created = await ch.get_or_create_suite(
                self.llm, self.root, self.rel, task.source, target=scope.name, kind=kind, start=scope.start,
                end=scope.end, target_source=scope.target, outline=scope.outline, spec=self.spec, seed=self.seed)
        except (LLMError, dr.SandboxError) as e:
            self.note = f"characterization unavailable: {e}"
            logger.warning(self.note)
            return []
        self.suite = suite
        if not suite.usable:
            self.note = f"characterization suite not usable: {suite.reason}"
        if created and suite.usage:
            return [LLMUsage(**suite.usage)]
        return []

    async def check(self, original: str, patched: str, attempt: int,
                    files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
        if self.suite is None:
            return None
        return await asyncio.to_thread(ch.compare, self.root, self.rel, patched, self.suite, self.spec,
                                       request_id=self.request_id, attempt=attempt, files=files)
