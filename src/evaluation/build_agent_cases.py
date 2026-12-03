#!/usr/bin/env python3
"""
Nodus - build the frozen cases of the agent ablation (src/evaluation/build_agent_cases.py).

    data/eval/agent_cases.json        the cases (written once; --overwrite to rebuild on purpose)
    data/eval/agent_cases.meta.json   its SHA-256, the selection parameters and the funnel

Sets (instructions_iteration_2.md §5.1, pure-Python projects only):
  R  the 18 `requests` targets of evaluate_refactoring.py; oracle = its test suite (--r-oracle)
  C  GNN-flagged top-level definitions of django (test-split files) and BeautifulSoup4;
     oracle = a characterization suite generated with seed 0 and frozen in the case
  E  classes of the expert split (SmellyCodeDataset), which carry human smell labels;
     oracle = characterization

Eligibility is decided on the original code only: the oracle works (the tests pass on the
original, or the characterization suite reaches >= 3 cases and >= 50 % target coverage) and the
target has at least one smell by smell_delta's rules. Candidates are drawn in a fixed-seed random
order stratified by size bucket; ineligible ones are skipped and counted by reason; selection stops
at R = all eligible, C = 60, E = 30. Sets C and E need the LLM (the Characterizer) and Docker; R
needs Docker only.

Usage:
    python src/evaluation/build_agent_cases.py --sets R
    python src/evaluation/build_agent_cases.py --sets R,C,E --overwrite      # with the model server up
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("NODUS_SANDBOX", "docker")

from src.evaluation import agent_cases as AC  # noqa: E402

SELECTION_SEED = 0
LIMITS = {"R": None, "C": 60, "E": 30}
R_TARGETS = "reports/refactoring_benchmark_qwen38_27b.json"
EXPERT_ROOT = "data/raw/SmellyCodeDataset/Python/SmellyAnnotated"
EXPERT_CSV = "data/labels/smellycodedataset_cleaned_groundtruth.csv"
# rough cost model for the printed estimate (§5.2): seconds per attempt, per debate round
SECONDS_PER_ATTEMPT, SECONDS_PER_ROUND, MEDIAN_ATTEMPTS = 75, 20, 1.5


# ------------------------------------------------------------------------------------------
# candidates
# ------------------------------------------------------------------------------------------
def _cand(set_name: str, repo: str, project_root: str, rel: str, target: str, start: int, end: int,
          **extra) -> Dict[str, Any]:
    lines = end - start + 1
    return {"set": set_name, "repository": repo, "project_root": project_root, "file": rel, "target": target,
            "target_lines": lines, "size_bucket": AC.size_bucket(lines), **extra}


def _top_defs(code: str):
    import ast
    return [(n.name, min([n.lineno] + [d.lineno for d in n.decorator_list]), n.end_lineno)
            for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def candidates_r() -> List[Dict[str, Any]]:
    from src.evaluation.evaluate_refactoring import SUBJECT
    rows = json.loads((PROJECT_ROOT / R_TARGETS).read_text(encoding="utf-8"))["rows"]
    out = []
    for mod, target in dict.fromkeys((r["module"], r["target"]) for r in rows):
        code = (PROJECT_ROOT / SUBJECT / mod).read_text(encoding="utf-8")
        span = next(((a, b) for n, a, b in _top_defs(code) if n == target), None)
        if span:
            out.append(_cand("R", "requests", SUBJECT, mod, target, *span))
    return out


def candidates_c(api) -> List[Dict[str, Any]]:
    """Flagged top-level definitions (GNN findings) of django test-split files and BeautifulSoup4."""
    manifest = json.loads((PROJECT_ROOT / "data" / "labeled" / "manifest.json").read_text(encoding="utf-8"))
    files = sorted({(g["repo"], g["source_file"]) for g in manifest["graphs"]
                    if (g["repo"] == "django" and g["split"] == "test") or g["repo"] == "BeautifulSoup4"})
    out = []
    for repo, source_file in files:
        root = f"data/raw/{repo}"
        rel = source_file.split("/", 1)[1]
        path = PROJECT_ROOT / root / rel
        if not path.exists():
            continue
        code = path.read_text(encoding="utf-8", errors="replace")
        try:
            tops = _top_defs(code)
            an = api.analyse(code, rel, 2, "yaml", None)
        except (SyntaxError, ValueError):
            continue
        flagged = {f["line"] for f in an.findings if f.get("kind") != "module"}
        for name, a, b in tops:
            if any(a <= ln <= b for ln in flagged):
                out.append(_cand("C", repo, root, rel, name, a, b))
    return out


def candidates_e() -> List[Dict[str, Any]]:
    """Top-level classes of the expert split, with their human labels."""
    labels: Dict[str, List[Dict[str, str]]] = {}
    with open(PROJECT_ROOT / EXPERT_CSV, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("Language") == "Python":
                labels.setdefault(row["Class"], []).append({"smell": row["Code Smell"], "method": row["Method"]})
    out = []
    root = PROJECT_ROOT / EXPERT_ROOT
    for path in sorted(root.glob("*.py")):
        code = path.read_text(encoding="utf-8")
        for name, a, b in _top_defs(code):
            if name in labels:
                out.append(_cand("E", "SmellyCodeDataset", EXPERT_ROOT, path.name, name, a, b,
                                 human_labels=labels[name]))
    return out


# ------------------------------------------------------------------------------------------
# eligibility
# ------------------------------------------------------------------------------------------
def tests_oracle(name: str) -> Dict[str, Any]:
    from src.evaluation.evaluate_refactoring import oracle_spec
    s = oracle_spec(name)
    return {"kind": "tests", "name": name, "pytest_args": s.pytest_args, "source_root": s.source_root,
            "extras": list(s.extras), "requirement_files": list(s.requirement_files),
            "writable_workspace": s.writable_workspace, "python": s.python}


def oracle_strength(name: str) -> Dict[tuple, bool]:
    p = PROJECT_ROOT / "reports" / "oracle_strength.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    return {(r["module"], r["target"]): bool(r["detects"]) for r in rows if r["oracle"] == name}


async def check_candidate(api, c: Dict[str, Any], *, llm, r_oracle: str, strength: Dict[tuple, bool]
                          ) -> tuple[Optional[Dict[str, Any]], str]:
    """(case, "") when eligible, else (None, reason)."""
    from src.sandbox import characterize as ch
    from src.sandbox import docker_runner as dr
    root = PROJECT_ROOT / c["project_root"]
    try:
        code, scope, findings, _ctx, smells = await asyncio.to_thread(AC.analyse_target, api, root, c["file"],
                                                                      c["target"])
    except Exception as e:  # noqa: BLE001
        return None, f"analysis failed: {type(e).__name__}"
    if not smells:
        return None, "no target smell (smell_delta rules)"
    case = {**c, "id": hashlib.sha256(f"{c['set']}:{c['file']}:{c['target']}".encode()).hexdigest()[:12],
            "commit": AC.repo_commit(c["repository"]), "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "start": scope.start, "end": scope.end, "findings": findings, "target_smells": smells,
            "python": dr.DEFAULT_PYTHON, "dependency_files": AC.dependency_files(root), "writable_workspace": False}
    if c["set"] == "R":
        oracle = tests_oracle(r_oracle)
        run = await asyncio.to_thread(dr.run_project_tests, root, c["file"], code, code, AC.oracle_spec(oracle),
                                      request_id=f"build-{case['id']}")
        if run.verdict != "pass":
            return None, f"tests do not pass on the original ({run.verdict})"
        oracle["detects_breaking_variant"] = strength.get((c["file"], c["target"]))
        case["oracle"] = oracle
        return case, ""
    if llm is None:
        return None, "characterization needs the LLM (--llm)"
    spec = dr.TestSpec(pytest_args=[], source_root=".")
    kind = "class" if code.splitlines()[scope.start - 1].lstrip().startswith("class ") else "function"
    try:
        suite, _ = await ch.get_or_create_suite(llm, root, c["file"], code, target=scope.name, kind=kind,
                                                start=scope.start, end=scope.end, target_source=scope.target,
                                                outline=scope.outline, spec=spec, seed=0)
    except Exception as e:  # noqa: BLE001
        return None, f"characterization failed: {type(e).__name__}: {str(e)[:120]}"
    if not suite.usable:
        reason = suite.reason or "not usable"
        return None, "characterization unusable: " + ("too few cases / low coverage" if "need" in reason else reason[:80])
    case["oracle"] = {"kind": "characterization", "source_root": ".", "python": dr.DEFAULT_PYTHON,
                      "suite": json.loads(suite.to_json())}
    return case, ""


# ------------------------------------------------------------------------------------------
async def build(sets: List[str], r_oracle: str, use_llm: bool) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from src.agents.llm_client import LLMClient, ResponseCache
    funnel: Dict[str, Any] = {}
    cases: List[Dict[str, Any]] = []
    llm = LLMClient(cache=ResponseCache(PROJECT_ROOT / "data" / "eval" / "llm_cache.sqlite")) if use_llm else None
    strength = oracle_strength(r_oracle)
    try:
        with AC.api_state() as api:
            for s in sets:
                cands = {"R": candidates_r, "E": candidates_e}[s]() if s != "C" else candidates_c(api)
                order = AC.stratified_order(cands, SELECTION_SEED)
                limit = LIMITS[s]
                drawn, reasons, kept = 0, Counter(), []
                for c in order:
                    if limit is not None and len(kept) >= limit:
                        break
                    drawn += 1
                    case, why = await check_candidate(api, c, llm=llm, r_oracle=r_oracle, strength=strength)
                    if case is None:
                        reasons[why] += 1
                        print(json.dumps({"set": s, "file": c["file"], "target": c["target"], "dropped": why}), flush=True)
                    else:
                        kept.append(case)
                        print(json.dumps({"set": s, "file": c["file"], "target": c["target"], "kept": True,
                                          "bucket": c["size_bucket"]}), flush=True)
                funnel[s] = {"candidates": len(cands), "drawn": drawn, "dropped": dict(reasons), "kept": len(kept),
                             "by_bucket": dict(Counter(k["size_bucket"] for k in kept))}
                cases += kept
    finally:
        if llm is not None:
            await llm.aclose()
    return cases, funnel


def estimate(cases: List[Dict[str, Any]], conditions: int = 6, repeats: int = 120) -> Dict[str, Any]:
    runs = len(cases) * conditions + min(repeats, 4 * min(30, len(cases)))
    per_run = MEDIAN_ATTEMPTS * SECONDS_PER_ATTEMPT + SECONDS_PER_ROUND   # debate only in D3/F3; rough
    hours = runs * per_run / 4 / 3600
    return {"runs": runs, "concurrency": 4, "pod_hours_estimate": round(hours, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", default="R")
    ap.add_argument("--r-oracle", default="extended", choices=("core", "extended"))
    ap.add_argument("--out", default=str(AC.CASES_PATH.relative_to(PROJECT_ROOT)))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    sets = [s.strip().upper() for s in a.sets.split(",") if s.strip()]
    if any(s not in LIMITS for s in sets):
        ap.error("sets are R, C, E")
    out = PROJECT_ROOT / a.out
    if out.exists() and not a.overwrite:
        print(f"{out} exists; the cases are frozen. Pass --overwrite to rebuild deliberately.", file=sys.stderr)
        return 1
    t0 = time.time()
    cases, funnel = asyncio.run(build(sets, a.r_oracle, use_llm=any(s in ("C", "E") for s in sets)))
    meta = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "sets": sets, "selection_seed": SELECTION_SEED,
            "limits": {s: LIMITS[s] for s in sets}, "r_oracle": a.r_oracle, "funnel": funnel,
            "estimate": estimate(cases), "seconds": round(time.time() - t0, 1), "argv": sys.argv[1:]}
    digest = AC.write_cases(out, cases, meta, overwrite=a.overwrite)
    print(json.dumps({"cases": len(cases), "sha256": digest, "funnel": funnel, "estimate": meta["estimate"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
