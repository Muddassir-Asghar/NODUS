#!/usr/bin/env python3
"""
Nodus - build the frozen TEST set of agents v2 (src/evaluation/build_agent_cases_v2.py;
instructions_agents_v2.md §5.1).

    data/eval/agent_cases_v2.json        the cases (written once; --overwrite to rebuild on purpose)
    data/eval/agent_cases_v2.meta.json   its SHA-256, the parameters, the funnel per set

The 76 Iteration 2 cases (data/eval/agent_cases.json, hash-checked) are the *dev set*: every one of
their targets is excluded here, so the test set is drawn fresh.

Sets
  repository  internal targets for cross-file refactoring (R1): a top-level definition of a non-test
              file whose measured smells include Long Parameter List, Data Clumps or a class-hierarchy
              smell on an entity that is private by convention (repo_patch.is_private), with call
              sites in other files (repo_patch.call_sites), every call site inside an editable entity
              of at most 150 lines, at most 12 call-site entities and 600 call-site lines in all.
              Oracle: the project's tests (requests) or boundary characterization (cases through the
              callers, >= 3 stable cases and >= 50 % target line coverage). Validated before use: a
              neutral rewrite of the target must pass and a breaking variant (every function of the
              target raises) must fail, else the case is dropped and counted.
  entity      GNN-flagged top-level definitions, Iteration 2 eligibility (build_agent_cases.check_candidate:
              tests pass on the original for requests, a usable characterization suite otherwise; at
              least one measured target smell), from django (all splits), BeautifulSoup4 and requests,
              excluding dev targets and repository-set targets.

Selection: fixed-seed random order stratified by size bucket (agent_cases.stratified_order), checked in
order; the repository set takes every eligible case up to REPO_LIMIT, the entity set fills the test set
to TOTAL. Sizes come from the MDE calculation of §5.1 (200 pooled, >= 80 repository); a shortfall is
reported in the meta file, not hidden.

Needs the LLM (Characterizer) and Docker; run in GPU session 1.

Usage:
    python src/evaluation/build_agent_cases_v2.py --dry-run          # candidates and static funnel only
    python src/evaluation/build_agent_cases_v2.py                     # with the model server up
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("NODUS_SANDBOX", "docker")

from src.api import repo_patch as rp  # noqa: E402
from src.evaluation import agent_cases as AC  # noqa: E402

OUT = "data/eval/agent_cases_v2.json"
DEV_CASES = "data/eval/agent_cases.json"
SELECTION_SEED = 2                       # v1 used 0; a different, fixed seed for the fresh draw
TOTAL = 200
REPO_TARGET = 80
REPO_LIMIT = 120
REPO_TYPES = ("Long Parameter List", "Data Clumps", "Refused Bequest", "Speculative Generality",
              "Parallel Inheritance Hierarchies")
REPO_POOLS = ("django", "requests", "BeautifulSoup4")
MAX_SITE_LINES, MAX_SITES, MAX_TOTAL_SITE_LINES = 150, 12, 600
# llm_client's messages for a model that could not be reached (not for an answer it gave)
LLM_OUTAGE = ("LLM server unreachable", "timed out after", "LLM server returned HTTP")
TESTS_ORACLE_REPOS = {"requests": "extended"}


# ------------------------------------------------------------------------------------------
# dev set and helpers
# ------------------------------------------------------------------------------------------
def dev_targets(path: Path = PROJECT_ROOT / DEV_CASES) -> set:
    cases, _ = AC.load_cases(path)
    return {(c["repository"], c["file"], c["target"]) for c in cases}


def is_test_file(rel: str) -> bool:
    parts = Path(rel).parts
    return any(p in ("tests", "test", "testing") for p in parts) or Path(rel).name.startswith("test_") \
        or Path(rel).name.endswith("_test.py")


def _top_spans(tree: ast.Module) -> Dict[str, Tuple[int, int]]:
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = (min([n.lineno] + [d.lineno for d in n.decorator_list]), n.end_lineno)
    return out


def site_dict(cs: rp.CallSite, sources: Dict[str, str]) -> Dict[str, Any]:
    d = asdict(cs)
    d["file_sha256"] = hashlib.sha256(sources[cs.file].encode("utf-8")).hexdigest()
    return d


# ------------------------------------------------------------------------------------------
# repository set: candidates (static)
# ------------------------------------------------------------------------------------------
def candidates_repository(repo: str, sources: Dict[str, str], exclude: set,
                          funnel: Counter) -> List[Dict[str, Any]]:
    """Static part of the repository-set rule; ``funnel`` counts every drop by reason."""
    from src.api import verification as ver
    root = f"data/raw/{repo}"
    out: List[Dict[str, Any]] = []
    for rel, code in sorted(sources.items()):
        if is_test_file(rel):
            continue
        try:
            smells = ver.metric_smells(code)
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            continue
        spans = _top_spans(tree)
        by_target: Dict[str, List[str]] = {}
        for t, e in sorted(smells):
            if t not in REPO_TYPES or e.split(".")[0] not in spans or len(e.split(".")) > 2:
                continue
            funnel["smelly entities"] += 1
            if not rp.is_private(rel, e):
                funnel["dropped: public entity (the public API must not change)"] += 1
                continue
            by_target.setdefault(e.split(".")[0], []).append(e)
        for target, ents in by_target.items():
            ents = sorted(set(ents))
            if (repo, rel, target) in exclude:
                funnel["dropped: dev-set target"] += 1
                continue
            sites, problems = rp.call_sites(sources, rel, target, ents, max_entity_lines=MAX_SITE_LINES)
            if not any(s.file != rel for s in sites):
                funnel["dropped: no call site in another file"] += 1
                continue
            if problems:
                funnel["dropped: call site not editable (module level or entity > 150 lines)"] += 1
                continue
            lines = sum(len(s.source.splitlines()) for s in sites)
            if len(sites) > MAX_SITES or lines > MAX_TOTAL_SITE_LINES:
                funnel["dropped: too many call sites to rewrite"] += 1
                continue
            a, b = spans[target]
            out.append({"set": "repository", "mode": "repository", "repository": repo, "project_root": root,
                        "file": rel, "target": target, "target_lines": b - a + 1,
                        "size_bucket": AC.size_bucket(b - a + 1), "smelly_entities": ents,
                        "call_sites": [site_dict(s, sources) for s in sites]})
            funnel["static candidates"] += 1
    return out


# ------------------------------------------------------------------------------------------
# repository set: oracle and validation (Docker; LLM for characterization)
# ------------------------------------------------------------------------------------------
def boundary_callers(case: Dict[str, Any], source_root: str = ".") -> List[Dict[str, str]]:
    from src.sandbox.characterize import module_import_name
    return [{"entity": s["entity"], "import": module_import_name(s["file"], source_root), "source": s["source"]}
            for s in case["call_sites"]]


def oracle_verdict(case: Dict[str, Any], code: str, variant: str, root: Path, rid: str) -> str:
    """The case's oracle on a variant of the target module: pass / regression / inconclusive / error."""
    from src.sandbox import characterize as ch
    from src.sandbox import docker_runner as dr
    oracle = case["oracle"]
    spec = AC.oracle_spec(oracle)
    if oracle["kind"] == "tests":
        return dr.run_project_tests(root, case["file"], code, variant, spec, request_id=rid).verdict
    run = ch.compare(root, case["file"], variant, ch.Suite(**oracle["suite"]), spec, request_id=rid)
    return run.verdict if run is not None else "not_checked"


async def check_repository(api, c: Dict[str, Any], *, llm, lock: asyncio.Lock) -> Tuple[Optional[Dict[str, Any]], str]:
    from src.evaluation.build_agent_cases import tests_oracle
    from src.evaluation.sandbox_parity import variants
    from src.sandbox import characterize as ch
    from src.sandbox import docker_runner as dr
    root = PROJECT_ROOT / c["project_root"]
    try:
        async with lock:
            code, scope, findings, _ctx, smells = await asyncio.to_thread(AC.analyse_target, api, root, c["file"],
                                                                          c["target"])
    except Exception as e:  # noqa: BLE001
        return None, f"analysis failed: {type(e).__name__}"
    if not smells:
        return None, "no target smell (smell_delta rules)"
    case = {**c, "id": hashlib.sha256(f"repository:{c['file']}:{c['target']}".encode()).hexdigest()[:12],
            "commit": AC.repo_commit(c["repository"]), "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "start": scope.start, "end": scope.end, "findings": findings, "target_smells": smells,
            "python": dr.DEFAULT_PYTHON, "dependency_files": AC.dependency_files(root), "writable_workspace": False}
    if c["repository"] in TESTS_ORACLE_REPOS:
        oracle = tests_oracle(TESTS_ORACLE_REPOS[c["repository"]])
        run = await asyncio.to_thread(dr.run_project_tests, root, c["file"], code, code, AC.oracle_spec(oracle),
                                      request_id=f"build2-{case['id']}")
        if run.verdict != "pass":
            return None, f"tests do not pass on the original ({run.verdict})"
        case["oracle"] = oracle
    else:
        if llm is None:
            return None, "boundary characterization needs the LLM"
        spec = dr.TestSpec(pytest_args=[], source_root=".")
        try:
            suite, _ = await ch.get_or_create_boundary_suite(
                llm, root, c["file"], code, target=scope.name, start=scope.start, end=scope.end,
                target_source=scope.target, callers=boundary_callers(case), spec=spec, seed=0)
        except Exception as e:  # noqa: BLE001
            return None, f"boundary characterization failed: {type(e).__name__}: {str(e)[:120]}"
        if not suite.usable:
            reason = suite.reason or "not usable"
            return None, "boundary characterization unusable: " + ("too few cases / low coverage" if "need" in reason
                                                                    else reason[:80])
        case["oracle"] = {"kind": "characterization", "boundary": True, "source_root": ".",
                          "python": dr.DEFAULT_PYTHON, "suite": json.loads(suite.to_json())}
    # oracle strength (§4 "validated before use")
    vs = variants(code, scope.name)
    neutral = await asyncio.to_thread(oracle_verdict, case, code, vs["neutral"], root, f"build2-{case['id']}-n")
    breaking = await asyncio.to_thread(oracle_verdict, case, code, vs["breaking"], root, f"build2-{case['id']}-b")
    case["oracle"]["strength"] = {"neutral": neutral, "breaking": breaking}
    if neutral != "pass":
        return None, f"oracle fails the neutral rewrite ({neutral})"
    if breaking != "regression":
        return None, f"oracle misses the breaking variant ({breaking})"
    return case, ""


# ------------------------------------------------------------------------------------------
# entity set
# ------------------------------------------------------------------------------------------
def candidates_entity(api, exclude: set) -> List[Dict[str, Any]]:
    """GNN-flagged top-level definitions of django (all splits), BeautifulSoup4 and requests."""
    from src.evaluation import build_agent_cases as B
    out = []
    seen = set()
    for pool in ("base", "extension"):
        for c in B.candidates_c(api, pool):
            key = (c["repository"], c["file"], c["target"])
            if key in exclude or key in seen:
                continue
            seen.add(key)
            out.append({**c, "set": "entity", "pool": pool})
    req_root = "data/raw/requests"
    for rel, code in sorted(AC.project_sources(PROJECT_ROOT / req_root).items()):
        if is_test_file(rel) or not rel.startswith("src/requests/") and not rel.startswith("requests/"):
            continue
        try:
            an = api.analyse(code, rel, 2, "yaml", None)
            spans = _top_spans(ast.parse(code))
        except (SyntaxError, ValueError):
            continue
        flagged = {f["line"] for f in an.findings if f.get("kind") != "module"}
        for name, (a, b) in spans.items():
            key = ("requests", rel, name)
            if key in exclude or key in seen or not any(a <= ln <= b for ln in flagged):
                continue
            seen.add(key)
            out.append({"set": "entity", "repository": "requests", "project_root": req_root, "file": rel,
                        "target": name, "target_lines": b - a + 1, "size_bucket": AC.size_bucket(b - a + 1),
                        "pool": "requests"})
    return out


async def check_entity(api, c: Dict[str, Any], *, llm, lock: asyncio.Lock) -> Tuple[Optional[Dict[str, Any]], str]:
    """Iteration 2 eligibility, unchanged (build_agent_cases.check_candidate)."""
    from src.evaluation import build_agent_cases as B
    legacy_set = "R" if c["repository"] == "requests" else "C"
    case, why = await B.check_candidate(api, {**c, "set": legacy_set}, llm=llm,
                                        r_oracle=TESTS_ORACLE_REPOS.get("requests", "extended"),
                                        strength={}, lock=lock)
    if case is None:
        return None, why
    case = {**case, "set": "entity", "mode": "entity",
            "id": hashlib.sha256(f"entity:{c['file']}:{c['target']}".encode()).hexdigest()[:12]}
    return case, ""


# ------------------------------------------------------------------------------------------
async def select(name: str, cands: List[Dict[str, Any]], limit: Optional[int], check, api, llm,
                 concurrency: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Check candidates in the fixed stratified order until ``limit`` are kept; results past the limit
    are discarded and not counted. Up to ``concurrency`` checks run at once in a sliding window (a
    slow check no longer idles the others), and results are consumed strictly in order, so the kept
    set is the first ``limit`` passing candidates of the order whatever the concurrency."""
    lock = asyncio.Lock()
    order = AC.stratified_order(cands, SELECTION_SEED)
    kept: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    drawn = 0
    width = max(1, concurrency)
    sem = asyncio.Semaphore(width)

    async def run(c):
        async with sem:
            return await check(api, c, llm=llm, lock=lock)

    pending: Dict[int, asyncio.Task] = {}
    nxt = 0

    def top_up(head: int) -> None:
        # look ahead at most 4x the width past the result being waited for
        nonlocal nxt
        while nxt < len(order) and nxt < head + 4 * width:
            pending[nxt] = asyncio.create_task(run(order[nxt]))
            nxt += 1

    try:
        for i, c in enumerate(order):
            if limit is not None and len(kept) >= limit:
                break
            top_up(i)
            case, why = await pending.pop(i)
            if case is None and any(s in why for s in LLM_OUTAGE):
                # an unavailable model says nothing about the candidate: dropping it would change the set
                raise SystemExit(f"stopped at {c['file']}::{c['target']}: {why}. The model was unavailable; "
                                 "rerun the same command once it is back (answers so far are cached).")
            drawn += 1
            if case is None:
                reasons[why] += 1
                print(json.dumps({"set": name, "file": c["file"], "target": c["target"], "dropped": why}), flush=True)
            else:
                kept.append(case)
                print(json.dumps({"set": name, "file": c["file"], "target": c["target"], "kept": True}), flush=True)
    finally:
        for t in pending.values():
            t.cancel()
        await asyncio.gather(*pending.values(), return_exceptions=True)
    return kept, {"candidates": len(cands), "drawn": drawn, "dropped": dict(reasons), "kept": len(kept),
                  "by_bucket": dict(Counter(k["size_bucket"] for k in kept))}


async def build(concurrency: int, dry_run: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from src.agents.llm_client import LLMClient, ResponseCache
    from src.sandbox import docker_runner as dr
    exclude = dev_targets()
    funnel: Dict[str, Any] = {}
    static: Counter = Counter()
    repo_cands: List[Dict[str, Any]] = []
    for repo in REPO_POOLS:
        sources = AC.project_sources(PROJECT_ROOT / "data" / "raw" / repo)
        c0 = Counter()
        repo_cands += candidates_repository(repo, sources, exclude, c0)
        funnel[f"repository static ({repo})"] = dict(c0)
        static.update(c0)
    funnel["repository static (all)"] = dict(static)
    if dry_run:
        return repo_cands, funnel
    llm = LLMClient(cache=ResponseCache(PROJECT_ROOT / "data" / "eval" / "llm_cache.sqlite"))
    try:
        with AC.api_state() as api:
            for root in sorted({c["project_root"] for c in repo_cands}):
                dr.freeze_root(PROJECT_ROOT / root)
            repo_kept, funnel["repository"] = await select("repository", repo_cands, REPO_LIMIT, check_repository,
                                                           api, llm, concurrency)
            taken = {(c["repository"], c["file"], c["target"]) for c in repo_kept}
            ent_cands = candidates_entity(api, exclude | taken)
            for root in sorted({c["project_root"] for c in ent_cands}):
                dr.freeze_root(PROJECT_ROOT / root)
            ent_kept, funnel["entity"] = await select("entity", ent_cands, TOTAL - len(repo_kept), check_entity,
                                                      api, llm, concurrency)
    finally:
        await llm.aclose()
    funnel["shortfall"] = {"repository_below_target": max(0, REPO_TARGET - len(repo_kept)),
                           "total_below_target": max(0, TOTAL - len(repo_kept) - len(ent_kept))}
    return repo_kept + ent_kept, funnel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="static repository funnel only (no LLM, no Docker)")
    a = ap.parse_args()
    out = PROJECT_ROOT / a.out
    if out.exists() and not a.overwrite and not a.dry_run:
        print(f"{out} exists; the test set is frozen. Pass --overwrite to rebuild deliberately.", file=sys.stderr)
        return 1
    t0 = time.time()
    cases, funnel = asyncio.run(build(a.concurrency, a.dry_run))
    if a.dry_run:
        print(json.dumps({"static_repository_candidates": len(cases), "funnel": funnel}, indent=2))
        for c in cases[:40]:
            print(json.dumps({k: c[k] for k in ("repository", "file", "target", "smelly_entities")}
                             | {"sites": len(c["call_sites"])}))
        return 0
    meta = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "design": "v2", "selection_seed": SELECTION_SEED,
            "dev_set": DEV_CASES, "dev_set_sha256": AC.load_cases(PROJECT_ROOT / DEV_CASES)[1],
            "targets": {"total": TOTAL, "repository_min": REPO_TARGET, "repository_limit": REPO_LIMIT},
            "funnel": funnel, "seconds": round(time.time() - t0, 1), "argv": sys.argv[1:]}
    digest = AC.write_cases(out, cases, meta, overwrite=a.overwrite)
    print(json.dumps({"cases": len(cases), "sha256": digest, "by_set": dict(Counter(c["set"] for c in cases)),
                      "shortfall": funnel["shortfall"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
