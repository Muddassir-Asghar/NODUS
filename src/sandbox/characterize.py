"""
Nodus - characterization tests (src/sandbox/characterize.py).

For a target without project tests, behaviour is checked against a *recording of the original*:

  1. cases       the Characterizer (LLM) proposes up to 12 call cases (setup, call, observed names);
                 it never writes expected values
  2. record      every case runs against the ORIGINAL in the Docker sandbox twice, with
                 PYTHONHASHSEED=0 and =1, each case in its own forked process (5 s limit). A case is
                 dropped if its setup fails, it times out, it produces an unsnapshotable value, or
                 the two snapshots differ (hash-order dependence)
  3. coverage    line coverage of the target by the kept cases (coverage.py, in the sandbox)
  4. usable      >= 3 kept cases and >= 50 % target line coverage; otherwise behaviour is
                 "not_checked" (a smoke test is never offered as a behaviour check)
  5. compare     the kept cases run against the PATCHED code; any snapshot difference is a regression
                 (the first 3 go into the repair feedback)

The suite is generated once per target from the original code and frozen before any refactoring
(cached per file content hash + target), so every attempt and every condition is judged by the
same cases. Characterization runs only in the Docker sandbox.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agents.schemas import BehaviourRun, CharacterizationCase, CharacterizationCases, LLMUsage
from src.sandbox import docker_runner as dr

logger = logging.getLogger("nodus.characterize")

MAX_CASES = 12
CHARACTERIZER_MAX_TOKENS = 6000
CASE_TIMEOUT = 5
RUN_TIMEOUT = 60
MIN_CASES = 3
MIN_COVERAGE = 0.5
SNAPSHOT_SRC = Path(__file__).with_name("snapshot.py")
HARNESS_DIR = "_nodus_char"

# Runs inside the sandbox: python /workspace/_nodus_char/harness.py <cases.json> [--coverage FILE START END]
HARNESS = r'''
import json, os, select, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _nodus_snapshot as S

CASE_TIMEOUT = float(os.environ.get("NODUS_CASE_TIMEOUT", "5"))


class _Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_case(case):
    ns = {"__name__": "__nodus_case__"}
    try:
        exec(compile(case["setup"], "<setup>", "exec"), ns)
    except _Timeout:
        raise
    except BaseException as e:
        return {"ok": False, "stage": "setup", "error": S.scrub(f"{type(e).__name__}: {e}")[:300]}
    try:
        try:
            value = eval(compile(case["call"], "<call>", "eval"), ns)
            out = {"returned": S.snapshot_result(value)}
        except (S.Unsnapshotable, _Timeout):
            raise
        except SyntaxError as e:
            return {"ok": False, "stage": "setup", "error": f"SyntaxError in call: {e}"[:300]}
        except Exception as e:
            out = {"raised": S.snapshot_exception(e)}
        observed = {}
        for name in case.get("observe") or []:
            if name in ns:
                observed[name] = S.snapshot(ns[name])
            else:
                observed[name] = ["undefined"]
        out["observed"] = observed
        return {"ok": True, "snapshot": out}
    except S.Unsnapshotable as e:
        return {"ok": False, "stage": "snapshot", "error": str(e)[:300]}


def isolated(case):
    """Run one case in a forked child (fresh module state, hard time limit)."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, CASE_TIMEOUT)
        try:
            res = run_case(case)
        except _Timeout:
            res = {"ok": False, "stage": "timeout", "error": f"case exceeded {CASE_TIMEOUT:.0f}s"}
        except BaseException as e:
            res = {"ok": False, "stage": "harness", "error": S.scrub(repr(e))[:300]}
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            data = json.dumps(res).encode()
        except (TypeError, ValueError) as e:
            data = json.dumps({"ok": False, "stage": "snapshot", "error": str(e)[:300]}).encode()
        view = memoryview(data)
        while view:
            n = os.write(w, view)
            view = view[n:]
        os.close(w)
        os._exit(0)
    os.close(w)
    chunks, deadline = [], time.monotonic() + CASE_TIMEOUT + 2
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(r)
            return {"ok": False, "stage": "timeout", "error": f"case exceeded {CASE_TIMEOUT:.0f}s"}
        ready, _, _ = select.select([r], [], [], left)
        if ready:
            b = os.read(r, 65536)
            if not b:
                break
            chunks.append(b)
    os.close(r)
    os.waitpid(pid, 0)
    try:
        return json.loads(b"".join(chunks).decode() or "null") or {"ok": False, "stage": "harness",
                                                                   "error": "no result (child crashed)"}
    except ValueError:
        return {"ok": False, "stage": "harness", "error": "unreadable result"}


def main():
    cases = json.load(open(sys.argv[1]))
    if len(sys.argv) > 2 and sys.argv[2] == "--coverage":
        import coverage
        target_file, start, end = os.path.abspath(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        cov = coverage.Coverage(data_file=None, include=[target_file])
        signal.signal(signal.SIGALRM, _alarm)
        cov.start()
        for case in cases:
            signal.setitimer(signal.ITIMER_REAL, CASE_TIMEOUT)
            try:
                run_case(case)
            except BaseException:
                pass
            signal.setitimer(signal.ITIMER_REAL, 0)
        cov.stop()
        try:
            _, statements, _, missing, _ = cov.analysis2(target_file)
        except Exception as e:
            print("NODUS_COVERAGE " + json.dumps({"error": str(e)[:200]}))
            return
        stmts = [s for s in statements if start <= s <= end]
        miss = [m for m in missing if start <= m <= end]
        print("NODUS_COVERAGE " + json.dumps({"statements": len(stmts), "missing": len(miss)}))
        return
    results = [isolated(c) for c in cases]
    print("NODUS_RESULTS_BEGIN")
    print(json.dumps(results))
    print("NODUS_RESULTS_END")


main()
'''


# ------------------------------------------------------------------------------------------
# suite
# ------------------------------------------------------------------------------------------
@dataclass
class Suite:
    """A frozen characterization suite for one target of one file version."""
    rel: str
    target: str
    kind: str
    start: int
    end: int
    source_hash: str
    import_name: str
    proposed: int
    cases: List[Dict[str, Any]]                    # kept cases (setup, call, observe)
    recorded: List[Dict[str, Any]]                 # their snapshots on the original (hash seed 0)
    dropped: List[Dict[str, Any]] = field(default_factory=list)   # {case, reason}
    coverage: Optional[float] = None
    usable: bool = False
    reason: str = ""
    usage: Optional[Dict[str, Any]] = None
    boundary: List[str] = field(default_factory=list)   # repository mode: the caller entities the cases call

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> "Suite":
        return cls(**json.loads(text))


def source_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def module_import_name(rel: str, source_root: str = ".") -> str:
    p = Path(rel.replace("\\", "/"))
    root = Path(source_root) if source_root not in ("", ".") else None
    if root is not None:
        try:
            p = p.relative_to(root)
        except ValueError:
            pass
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


async def generate_cases(llm: Any, *, import_name: str, target: str, kind: str, target_source: str,
                         outline: str, seed: int = 0) -> Tuple[List[CharacterizationCase], LLMUsage]:
    """The Characterizer's call cases (temperature 0, JSON schema)."""
    from src.agents import prompts
    msgs = prompts.messages(prompts.CHARACTERIZER_SYSTEM,
                            prompts.characterizer_prompt(import_name, target, kind, target_source, outline, MAX_CASES))
    # 6000: with 3000, answers for large classes (long setup code per case) were cut off mid-JSON
    comp = await llm.complete(msgs, role="characterizer", temperature=0.0, max_tokens=CHARACTERIZER_MAX_TOKENS, seed=seed,
                              json_schema=CharacterizationCases)
    usage = LLMUsage(role="characterizer", step="characterize", model=comp.model,
                     prompt_tokens=comp.prompt_tokens, cached_prompt_tokens=comp.cached_prompt_tokens,
                     completion_tokens=comp.completion_tokens, estimated=comp.estimated,
                     latency_ms=comp.latency_ms, finish_reason=comp.finish_reason)
    return list(comp.parsed.cases)[:MAX_CASES], usage


def _harness_files(cases: List[Dict[str, Any]]) -> Dict[str, str]:
    return {f"{HARNESS_DIR}/harness.py": HARNESS,
            f"{HARNESS_DIR}/_nodus_snapshot.py": SNAPSHOT_SRC.read_text(encoding="utf-8"),
            f"{HARNESS_DIR}/cases.json": json.dumps(cases)}


def _run_harness(project_root: Path, rel: str, code: str, cases: List[Dict[str, Any]], spec: dr.TestSpec,
                 image: str, *, hash_seed: int, coverage: Optional[Tuple[int, int]] = None,
                 run_id: Optional[str] = None, files: Optional[Dict[str, str]] = None) -> Tuple[Optional[Any], str]:
    """(parsed harness output, raw output). Coverage mode returns the coverage dict. ``files``:
    other files of a repository-mode patch."""
    clean, _ = dr.clean_copy(project_root)
    rid = run_id or uuid.uuid4().hex[:16]
    others = {f: c for f, c in (files or {}).items() if f != rel}
    run = dr.make_run_dir(clean, rid, {**others, rel: code, **_harness_files(cases)})
    argv = ["python", f"/workspace/{HARNESS_DIR}/harness.py", f"/workspace/{HARNESS_DIR}/cases.json"]
    if coverage is not None:
        argv += ["--coverage", f"/workspace/{rel}", str(coverage[0]), str(coverage[1])]
    try:
        res = dr.run_container(image, run, argv, name=f"nodus-{rid}", timeout=RUN_TIMEOUT,
                               source_root=spec.source_root,
                               env={"PYTHONHASHSEED": str(hash_seed), "NODUS_CASE_TIMEOUT": str(CASE_TIMEOUT)})
    finally:
        shutil.rmtree(run, ignore_errors=True)
    out = res.output
    if res.timed_out:
        return None, out
    if coverage is not None:
        line = next((ln for ln in out.splitlines() if ln.startswith("NODUS_COVERAGE ")), None)
        return (json.loads(line[len("NODUS_COVERAGE "):]) if line else None), out
    if "NODUS_RESULTS_BEGIN" in out and "NODUS_RESULTS_END" in out:
        body = out.split("NODUS_RESULTS_BEGIN", 1)[1].split("NODUS_RESULTS_END", 1)[0]
        try:
            return json.loads(body.strip()), out
        except ValueError:
            return None, out
    return None, out


def record_suite(project_root: Path, rel: str, code: str, *, target: str, kind: str, start: int, end: int,
                 cases: List[CharacterizationCase], spec: dr.TestSpec, import_name: str,
                 usage: Optional[LLMUsage] = None) -> Suite:
    """Run the proposed cases on the original twice (hash seeds 0 and 1), keep the stable ones and
    measure their target line coverage."""
    from src.sandbox import snapshot as S
    raw = [c.model_dump() for c in cases]
    suite = Suite(rel=rel, target=target, kind=kind, start=start, end=end, source_hash=source_hash(code),
                  import_name=import_name, proposed=len(raw), cases=[], recorded=[],
                  usage=usage.model_dump() if usage else None)
    if not dr.docker_available():
        suite.reason = "Docker is not available: characterization runs only in the sandbox"
        return suite
    try:
        dr.check_pure_python(project_root)
        dep = dr.ensure_dependency_image(project_root, spec.python, spec.extras, spec.requirement_files)
    except dr.SandboxError as e:
        suite.reason = str(e)
        return suite
    if not dep.ok:
        suite.reason = dep.error
        return suite
    if not raw:
        suite.reason = "the Characterizer proposed no cases"
        return suite
    a, out_a = _run_harness(project_root, rel, code, raw, spec, dep.tag, hash_seed=0)
    b, out_b = _run_harness(project_root, rel, code, raw, spec, dep.tag, hash_seed=1)
    if a is None or b is None:
        suite.reason = "the harness did not finish on the original: " + dr.failure_tail(out_a if a is None else out_b, 400)
        return suite
    for case, ra, rb in zip(raw, a, b):
        if not ra.get("ok"):
            suite.dropped.append({"case": case, "reason": f"{ra.get('stage')}: {ra.get('error')}"})
        elif not rb.get("ok"):
            suite.dropped.append({"case": case, "reason": f"{rb.get('stage')} (hash seed 1): {rb.get('error')}"})
        elif S.diff(ra["snapshot"], rb["snapshot"], limit=1):
            suite.dropped.append({"case": case, "reason": "differs between PYTHONHASHSEED=0 and 1 "
                                                          "(depends on hash order)"})
        else:
            suite.cases.append(case)
            suite.recorded.append(ra["snapshot"])
    if suite.cases:
        cov, out_c = _run_harness(project_root, rel, code, suite.cases, spec, dep.tag, hash_seed=0,
                                  coverage=(start, end))
        if cov and cov.get("statements"):
            suite.coverage = round(1.0 - cov["missing"] / cov["statements"], 3)
        elif cov is None:
            logger.warning("coverage run failed: %s", dr.failure_tail(out_c, 300))
    n, c = len(suite.cases), suite.coverage
    suite.usable = n >= MIN_CASES and c is not None and c >= MIN_COVERAGE
    if not suite.usable:
        suite.reason = (f"{n} stable case(s) (need {MIN_CASES}) and "
                        f"{'unknown' if c is None else f'{c:.0%}'} target line coverage (need {MIN_COVERAGE:.0%})")
    return suite


def compare(project_root: Path, rel: str, patched: str, suite: Suite, spec: dr.TestSpec, *,
            request_id: Optional[str] = None, attempt: int = 1,
            files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
    """Run the frozen suite on the patched module (and, in repository mode, the other patched
    ``files``) and compare with the recording. None when the suite is not usable (< 3 cases or
    < 50 % coverage): no behaviour check happened."""
    from src.sandbox import snapshot as S
    cmd = (f"characterization: {len(suite.cases)} case(s) of {suite.target}" if not suite.boundary else
           f"boundary characterization: {len(suite.cases)} case(s) through {len(suite.boundary)} caller(s) of "
           f"{suite.target}")

    def br(verdict: str, rc_after: Optional[int], tail: str = "", ms: float = 0.0, timed_out: bool = False) -> BehaviourRun:
        return BehaviourRun(kind="characterization", sandbox="docker", command=cmd, returncode_before=0,
                            returncode_after=rc_after, timed_out=timed_out, duration_ms=round(ms, 1), verdict=verdict,
                            cases=len(suite.cases), target_line_coverage=suite.coverage,
                            output_tail=tail[:dr.TAIL_CHARS])

    if not suite.usable:
        return None
    if not dr.docker_available():
        return br("error", None, "Docker is not available: characterization runs only in the sandbox")
    try:
        dep = dr.ensure_dependency_image(project_root, spec.python, spec.extras, spec.requirement_files)
    except dr.SandboxError as e:
        return br("error", None, str(e))
    if not dep.ok:
        return br("inconclusive", None, dep.error)
    import time
    t0 = time.perf_counter()
    rid = f"{dr.run_key(request_id)}-{attempt}-char"
    got, out = _run_harness(project_root, rel, patched, suite.cases, spec, dep.tag, hash_seed=0, run_id=rid,
                            files=files)
    ms = (time.perf_counter() - t0) * 1000.0
    if got is None:
        return br("error", None, "the harness did not finish on the patched code:\n" + dr.failure_tail(out), ms,
                  timed_out="killed after" in out)
    diffs: List[str] = []
    for i, (case, rec, res) in enumerate(zip(suite.cases, suite.recorded, got)):
        if not res.get("ok"):
            diffs.append(f"case {i + 1} `{case['call']}`: {res.get('stage')} failed on the patched code "
                         f"({res.get('error')})")
            continue
        d = S.diff(rec, res["snapshot"], limit=3)
        if d:
            diffs.append(f"case {i + 1} `{case['call']}`: " + "; ".join(d))
    if diffs:
        return br("regression", 1, "Characterization differences (original vs patched):\n" + "\n".join(diffs[:3]), ms)
    return br("pass", 0, "", ms)


# ------------------------------------------------------------------------------------------
# cache: one frozen suite per (file content, target)
# ------------------------------------------------------------------------------------------
_suites: Dict[str, Suite] = {}


def _suite_key(code: str, target: str) -> str:
    return hashlib.sha256(f"{source_hash(code)}:{target}".encode()).hexdigest()[:32]


def cached_suite(code: str, target: str) -> Optional[Suite]:
    key = _suite_key(code, target)
    if key in _suites:
        return _suites[key]
    p = dr.sandbox_dir() / "characterization" / f"{key}.json"
    if p.exists():
        try:
            _suites[key] = Suite.from_json(p.read_text(encoding="utf-8"))
            return _suites[key]
        except (ValueError, TypeError):
            return None
    return None


def store_suite(code: str, suite: Suite) -> None:
    key = _suite_key(code, suite.target)
    _suites[key] = suite
    p = dr.sandbox_dir() / "characterization" / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(suite.to_json(), encoding="utf-8")


async def get_or_create_suite(llm: Any, project_root: Path, rel: str, code: str, *, target: str, kind: str,
                              start: int, end: int, target_source: str, outline: str, spec: dr.TestSpec,
                              seed: int = 0) -> Tuple[Suite, bool]:
    """(suite, created). Generated once per file version + target, from the original code."""
    hit = cached_suite(code, target)
    if hit is not None:
        return hit, False
    import_name = module_import_name(rel, spec.source_root)
    cases, usage = await generate_cases(llm, import_name=import_name, target=target, kind=kind,
                                        target_source=target_source, outline=outline, seed=seed)
    import asyncio
    suite = await asyncio.to_thread(record_suite, project_root, rel, code, target=target, kind=kind, start=start,
                                    end=end, cases=cases, spec=spec, import_name=import_name, usage=usage)
    store_suite(code, suite)
    return suite, True


# ------------------------------------------------------------------------------------------
# boundary characterization (repository mode, instructions_agents_v2.md §4)
# ------------------------------------------------------------------------------------------
async def generate_boundary_cases(llm: Any, *, target: str, target_import: str, target_source: str,
                                  callers: List[Dict[str, str]], seed: int = 0
                                  ) -> Tuple[List[CharacterizationCase], LLMUsage]:
    """Call cases that exercise ``target`` only through its callers (``callers``: dicts with import,
    entity, source). In repository mode the target's own signature may change, so a case may not call
    it directly; the callers keep their signatures (repository_check), so cases on them stay valid."""
    from src.agents import prompts
    msgs = prompts.messages(prompts.CHARACTERIZER_SYSTEM,
                            prompts.boundary_characterizer_prompt(target, target_import, target_source, callers,
                                                                  MAX_CASES))
    comp = await llm.complete(msgs, role="characterizer", temperature=0.0, max_tokens=CHARACTERIZER_MAX_TOKENS,
                              seed=seed, json_schema=CharacterizationCases)
    usage = LLMUsage(role="characterizer", step="characterize", model=comp.model,
                     prompt_tokens=comp.prompt_tokens, cached_prompt_tokens=comp.cached_prompt_tokens,
                     completion_tokens=comp.completion_tokens, estimated=comp.estimated,
                     latency_ms=comp.latency_ms, finish_reason=comp.finish_reason)
    return list(comp.parsed.cases)[:MAX_CASES], usage


def calls_target_directly(case: Dict[str, Any], target: str) -> bool:
    """A boundary case whose call expression names the target itself (not allowed: the target's
    signature may change). Calls of callers that mention the target elsewhere in setup are fine."""
    import ast
    try:
        tree = ast.parse(case.get("call", ""), mode="eval")
    except SyntaxError:
        return False
    names = {target, target.split(".")[-1]}
    fn = tree.body.func if isinstance(tree.body, ast.Call) else None
    if isinstance(fn, ast.Name):
        return fn.id in names
    if isinstance(fn, ast.Attribute):
        return fn.attr in names
    return False


async def get_or_create_boundary_suite(llm: Any, project_root: Path, rel: str, code: str, *, target: str,
                                       start: int, end: int, target_source: str, callers: List[Dict[str, str]],
                                       spec: dr.TestSpec, seed: int = 0) -> Tuple[Suite, bool]:
    """(suite, created). Recorded on the original like a target suite; coverage is the target's line
    coverage reached through the callers. Cases that call the target directly are dropped."""
    key_target = f"{target}#boundary"
    hit = cached_suite(code, key_target)
    if hit is not None:
        return hit, False
    import asyncio
    import_name = module_import_name(rel, spec.source_root)
    cases, usage = await generate_boundary_cases(llm, target=target, target_import=import_name,
                                                 target_source=target_source, callers=callers, seed=seed)
    direct = [c for c in cases if calls_target_directly(c.model_dump(), target)]
    kept = [c for c in cases if c not in direct]
    suite = await asyncio.to_thread(record_suite, project_root, rel, code, target=target, kind="boundary",
                                    start=start, end=end, cases=kept, spec=spec, import_name=import_name, usage=usage)
    suite.proposed = len(cases)
    suite.dropped = [{"case": c.model_dump(), "reason": "calls the target directly (its signature may change)"}
                     for c in direct] + suite.dropped
    suite.boundary = [c["entity"] for c in callers]
    store_suite_as(code, key_target, suite)
    return suite, True


def store_suite_as(code: str, key_target: str, suite: Suite) -> None:
    key = _suite_key(code, key_target)
    _suites[key] = suite
    p = dr.sandbox_dir() / "characterization" / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(suite.to_json(), encoding="utf-8")
