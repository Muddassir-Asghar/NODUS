#!/usr/bin/env python3
"""
Nodus - agent ablation benchmark (src/evaluation/agent_benchmark.py).

Runs the frozen cases (data/eval/agent_cases.json) under the conditions of
instructions_iteration_2.md §5.2, every one with max_attempts = 3 (its x1 variant is attempt 1):

  B3  no graph block                    S3  graph block (the current single agent)
  A3  + Architect plan                  D3  + debate (<= 2 rounds)
  F3  + patch review (the agents preset) SN  N independent S1 samples (equal-compute control)

Phases (all resumable; a (case, condition, seed) already in the records file is skipped):
  1  seed 0, conditions F3, S3, B3, A3, D3, case by case (complete paired blocks if interrupted)
  2  SN at seed 0; N from phase 1 (smallest N with N x median S1 tokens >= median F3 tokens)
  3  S3 and F3 again with seeds 1 and 2 on a fixed random subset of 30 cases

Files (from --out reports/agent_benchmark.json):
  agent_benchmark.records.jsonl     one line per run: the full RefactoringResponse + derived metrics
  agent_benchmark.manifest.json     argv, git commit, case hash, prompt version + template hash,
                                    model, vLLM version, sampling; a run with different ones is refused
  agent_benchmark.traces.jsonl      every message of every agent
  agent_benchmark.cache_metrics.jsonl   vLLM prefix-cache counters after each case block
  agent_benchmark.json / .md / .csv the summary and the reports, generated from the records only

Preflight: the LLM endpoint must answer and Docker must be available (as /health/ready). Every
behaviour check runs in the Docker sandbox. LLM responses are cached (data/eval/llm_cache.sqlite),
so a lost pod only costs the runs that were in flight.

Usage:
    python src/evaluation/agent_benchmark.py --conditions B3,S3,A3,D3,F3 --seeds 0 --concurrency 4
    python src/evaluation/agent_benchmark.py --report-only
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("NODUS_SANDBOX", "docker")

from src.evaluation import agent_cases as AC  # noqa: E402
from src.evaluation import agent_report as AR  # noqa: E402

CONDITIONS: Dict[str, Dict[str, Any]] = {
    "B3": dict(graph_context=False, plan=False, debate_rounds=0, patch_review=False),
    "S3": dict(graph_context=True, plan=False, debate_rounds=0, patch_review=False),
    "A3": dict(graph_context=True, plan=True, debate_rounds=0, patch_review=False),
    "D3": dict(graph_context=True, plan=True, debate_rounds=2, patch_review=False),
    "F3": dict(graph_context=True, plan=True, debate_rounds=2, patch_review=True),
}
PHASE1_ORDER = ("F3", "S3", "B3", "A3", "D3")
# agents v2 (instructions_agents_v2.md §5.2): S1 + S2 for every condition (rule 2), the agent changes
# M1-M4 for M-v2; "routes" maps a role onto another role's endpoint (M-v2-same: Evaluator on Qwen)
_V2_SHARED = dict(graph_context=True, stop_at="improved", explain_smells=True)
_V2_AGENTS = dict(_V2_SHARED, plan=False, debate_rounds=0, plan_candidates=3, patch_review=True,
                  review_mode="advise", diagnose=True)
CONDITIONS_V2: Dict[str, Dict[str, Any]] = {
    "S-v2": dict(_V2_SHARED, plan=False, debate_rounds=0, patch_review=False),
    "M-v2": dict(_V2_AGENTS),
    "M-v2-same": dict(_V2_AGENTS, routes={"evaluator": "programmer"}),
    "M-v2-K1": dict(_V2_AGENTS, plan_candidates=1),
    "M-v2-nodiag": dict(_V2_AGENTS, diagnose=False),
}
DESIGN_SETUP = {
    "v1": {"conditions": CONDITIONS, "order": PHASE1_ORDER, "repeat": ("S3", "F3"), "sn": "SN", "sn_base": "S3"},
    "v2": {"conditions": CONDITIONS_V2, "order": ("M-v2", "S-v2", "M-v2-same", "M-v2-K1", "M-v2-nodiag"),
           "repeat": ("S-v2", "M-v2"), "sn": "SN-v2", "sn_base": "S-v2"},
}
MAX_ATTEMPTS = 3
REPEAT_SEEDS = (1, 2)
REPEAT_CONDITIONS = ("S3", "F3")
REPEAT_SUBSET = 30
SUBSET_SEED = 20261203
SN_SEED_BASE = 70                    # sample i (1..N) of seed s uses s*100 + 70 + i
SAMPLING = {"programmer": {"temperature": 0.2}, "architect": {"temperature": 0.2},
            "evaluator": {"temperature": 0.0}, "characterizer": {"temperature": 0.0},
            "max_attempts": MAX_ATTEMPTS, "seeds": "attempt n: s*100+n; plan: s*100+50; debate r: s*100+50+r; "
                                                   "SN sample i: s*100+70+i"}
# a run is tied to one prompt set and model; each record is tied to its exact case (case_sha256 of
# the case's JSON), so rebuilding the case file with more sets keeps the records of unchanged cases
MANIFEST_KEYS = ("prompt_version", "prompts_hash", "model")


# ------------------------------------------------------------------------------------------
# files and provenance
# ------------------------------------------------------------------------------------------
class Paths:
    def __init__(self, out: Path):
        self.summary = out
        stem = out.with_suffix("")
        self.records = Path(f"{stem}.records.jsonl")
        self.manifest = Path(f"{stem}.manifest.json")
        self.traces = Path(f"{stem}.traces.jsonl")
        self.cache_metrics = Path(f"{stem}.cache_metrics.jsonl")
        self.md = Path(f"{stem}.md")
        self.csv = Path(f"{stem}.csv")


def prompts_hash() -> str:
    from src.agents import prompts
    return hashlib.sha256(inspect.getsource(prompts).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------
# the v2 freeze (instructions_agents_v2.md §7 step 7): the test run may only use the frozen prompts,
# agent and sandbox code, sampling and role models; a change needs a new freeze, which is visible
# ------------------------------------------------------------------------------------------
V2_TEST_CASES = PROJECT_ROOT / "data" / "eval" / "agent_cases_v2.json"
FREEZE_PATH = PROJECT_ROOT / "data" / "eval" / "agent_cases_v2.freeze.json"
FROZEN_CODE = ("src/agents/prompts.py", "src/agents/orchestrator.py", "src/agents/llm_client.py",
               "src/agents/schemas.py", "src/agents/behaviour.py", "src/api/verification.py",
               "src/api/repo_patch.py", "src/sandbox/characterize.py", "src/sandbox/docker_runner.py",
               "src/evaluation/agent_benchmark.py")
# documented, not checked by code (the servers are on the pods): scripts/runpod/setup_pod_v2.sh defaults,
# verified at the start of the test session by scripts/runpod/smoke_test.py
FROZEN_SERVERS = {
    "vllm": "0.28.0", "max_model_len": 32768, "gpu_memory_utilization": 0.90, "compact_json": True,
    "nodus-coder": {"model": "Qwen/Qwen3.8-27B-FP8", "gpu": "A40 48 GB", "transformers": "5.26.0"},
    "nodus-judge": {"model": "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16",
                    "gpu": "RTX A5000 24 GB", "transformers": "5.16.1", "template_kwargs": False},
}
FROZEN_KEYS = ("prompt_version", "prompts_hash", "code_hash", "sampling", "retry_temperature", "role_models",
               "case_file_sha256")


def code_hash(files: Sequence[str] = FROZEN_CODE) -> str:
    """SHA-256 over the frozen code, line endings normalised (a CRLF checkout must not look like a change)."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8") + b"\0")
        h.update((PROJECT_ROOT / rel).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def freeze_state(llm, case_digest: str) -> Dict[str, Any]:
    from src.agents import llm_client as LC
    from src.agents import prompts
    return {"prompt_version": prompts.PROMPT_VERSION, "prompts_hash": prompts_hash(), "code_hash": code_hash(),
            "sampling": SAMPLING, "retry_temperature": LC.RETRY_TEMPERATURE,
            "role_models": {r: llm.for_role(r).model for r in LC.ROLES}, "case_file_sha256": case_digest}


def check_freeze(state: Dict[str, Any], freeze_path: Path = FREEZE_PATH) -> None:
    """Refuse a run on the frozen test set unless prompts, code, sampling and role models are the frozen ones."""
    if not freeze_path.exists():
        raise SystemExit(f"the v2 test set is not frozen yet ({freeze_path.name} is missing): run "
                         "agent_benchmark.py --design v2 --freeze first")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    diff = [k for k in FROZEN_KEYS if json.dumps(frozen.get(k), sort_keys=True) != json.dumps(state.get(k), sort_keys=True)]
    if diff:
        raise SystemExit(f"refusing the test run: {', '.join(diff)} differ from the freeze of {frozen.get('frozen_at')} "
                         f"(commit {frozen.get('git_commit')}). A change after the freeze needs a new freeze and a "
                         "deviation entry (instructions_agents_v2.md §8).")


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=30).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "") if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


async def vllm_version(llm) -> Optional[str]:
    ep = llm.endpoint
    if ep.backend != "openai":
        return None
    base = ep.base_url[:-3] if ep.base_url.endswith("/v1") else ep.base_url
    try:
        r = await llm.http.get(f"{base}/version", timeout=5.0)
        return r.json().get("version") if r.status_code == 200 else None
    except Exception:  # noqa: BLE001
        return None


def check_manifest(paths: Paths, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Write the manifest on the first run; refuse to mix runs with a different case file, prompt
    set or model."""
    if paths.manifest.exists():
        old = json.loads(paths.manifest.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), manifest.get(k)) for k in MANIFEST_KEYS if old.get(k) != manifest.get(k)}
        if (old.get("design") or "v1") != (manifest.get("design") or "v1"):
            diff["design"] = (old.get("design") or "v1", manifest.get("design") or "v1")
        if manifest.get("role_models") is not None and old.get("role_models") != manifest.get("role_models"):
            diff["role_models"] = (old.get("role_models"), manifest["role_models"])
        if diff:
            raise SystemExit(f"{paths.records} was made with a different {', '.join(diff)}: "
                             f"{json.dumps(diff)}. Use a new --out for a new run.")
        resumed = {"argv": manifest["argv"], "git_commit": manifest["git_commit"], "at": manifest["created"]}
        merged = {**old, "resumed": old.get("resumed", []) + [resumed]}
        for k in ("sn_n", "vllm_version"):
            merged[k] = merged.get(k) or manifest.get(k)
        manifest = merged
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_records(paths: Paths, manifest: Optional[Dict[str, Any]] = None,
                 case_hashes: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """The records so far (the last line may be a partial write after a crash: it is ignored).
    Records made with another prompt set or model are refused, and so are records of a case whose
    content differs from the current case file's (``case_hashes``: case id -> case_hash)."""
    if not paths.records.exists():
        return []
    out = []
    lines = paths.records.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                continue
            raise
        if manifest is not None:
            bad = [k for k in MANIFEST_KEYS if r.get(k) != manifest.get(k)]
            if bad:
                raise SystemExit(f"record {r.get('key')} differs from the manifest in {', '.join(bad)}; refusing to mix runs")
        if case_hashes is not None and r.get("case_id") in case_hashes \
                and r.get("case_sha256") != case_hashes[r["case_id"]]:
            raise SystemExit(f"record {r.get('key')} was made with a different version of case {r['case_id']}; "
                             "refusing to mix runs (use a new --out)")
        out.append(r)
    return out


def case_hashes(cases: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    return {c["id"]: AC.case_hash(c) for c in cases}


def job_key(case_id: str, condition: str, seed: int) -> str:
    return f"{case_id}|{condition}|{seed}"


def repeat_subset(cases: Sequence[Dict[str, Any]], k: int = REPEAT_SUBSET) -> List[str]:
    ids = sorted(c["id"] for c in cases)
    return sorted(random.Random(SUBSET_SEED).sample(ids, min(k, len(ids))))


# ------------------------------------------------------------------------------------------
# running
# ------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, api, llm, cases: List[Dict[str, Any]], paths: Paths, manifest: Dict[str, Any],
                 design: str = "v1"):
        self.api, self.llm, self.paths, self.manifest = api, llm, paths, manifest
        self.setup = DESIGN_SETUP[design]
        self.cases = {c["id"]: c for c in cases}
        self.done = {r["key"] for r in load_records(paths, manifest, case_hashes(cases))}
        from src.sandbox import docker_runner as dr
        for root in sorted({c["project_root"] for c in cases if c.get("project_root")}):
            dr.freeze_root(AC.PROJECT_ROOT / root)      # the cases' checkouts are pinned: hash them once
        self._tasks: Dict[str, Any] = {}
        self._sources: Dict[str, Dict[str, str]] = {}
        self._analysis_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    async def task(self, case: Dict[str, Any]):
        async with self._analysis_lock:                 # the GNN analysis runs one case at a time
            if case["id"] not in self._tasks:
                root = case["project_root"]
                if root not in self._sources:
                    self._sources[root] = await asyncio.to_thread(AC.project_sources, AC.PROJECT_ROOT / root)
                self._tasks[case["id"]] = await asyncio.to_thread(AC.build_case_task, self.api, case,
                                                                  self._sources[root])
            return self._tasks[case["id"]]

    def _trace(self, key: str):
        def write(event: Dict[str, Any]) -> None:
            with open(self.paths.traces, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "t": time.time(), **event}) + "\n")
        return write

    async def _one(self, case, task, condition: str, seed: int, rid: str, offset: int = 0) -> Dict[str, Any]:
        from src.agents.orchestrator import RefactoringOrchestrator
        sn = condition == self.setup["sn"]
        params = dict(self.setup["conditions"][self.setup["sn_base"] if sn else condition])
        routes = params.pop("routes", None)
        llm = self.llm.routed(routes) if routes else self.llm
        orch = RefactoringOrchestrator(llm, trace=self._trace(job_key(case["id"], condition, seed)))
        resp = await orch.run(task, pipeline="custom", **params,
                              max_attempts=1 if sn else MAX_ATTEMPTS,
                              behaviour=AC.case_behaviour(case, rid), seed=seed, request_id=rid,
                              attempt_seed_offset=offset)
        return resp.model_dump(mode="json")

    async def run_job(self, case_id: str, condition: str, seed: int) -> Optional[Dict[str, Any]]:
        key = job_key(case_id, condition, seed)
        if key in self.done:
            return None
        case = self.cases[case_id]
        t0 = time.time()
        task, notes = await self.task(case)
        rid = f"bench-{case_id}-{condition}-{seed}-{uuid.uuid4().hex[:6]}"
        extra: Dict[str, Any] = {}
        if condition == self.setup["sn"]:
            n = int(self.manifest["sn_n"])
            samples = []
            for i in range(1, n + 1):
                samples.append(await self._one(case, task, condition, seed, f"{rid}-{i}", offset=SN_SEED_BASE - 1 + i))
            pick = AR.choose_sn_sample(samples)
            response = samples[pick]
            derived = AR.derive(response)
            # the control's cost is all N samples
            for k in ("prompt_tokens", "completion_tokens", "total_tokens", "llm_ms", "sandbox_ms"):
                derived[k] = sum(AR.derive(s)[k] for s in samples)
            cached = [AR.derive(s)["cached_prompt_tokens"] for s in samples]
            derived["cached_prompt_tokens"] = None if any(c is None for c in cached) else sum(cached)
            derived["total_ms"] = sum(s.get("total_latency_ms") or 0 for s in samples)
            extra = {"sn_n": n, "sn_chosen_sample": pick + 1,
                     "sn_samples": [{"status": s["status"], "total_tokens": AR.derive(s)["total_tokens"]} for s in samples]}
        else:
            response = await self._one(case, task, condition, seed, rid)
            derived = AR.derive(response)
        rec = {"key": key, "case_id": case_id, "set": case["set"], "condition": condition, "seed": seed,
               **{k: self.manifest[k] for k in MANIFEST_KEYS}, "case_sha256": AC.case_hash(case), "notes": notes,
               "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "derived": derived, "response": response, **extra}
        async with self._write_lock:
            with open(self.paths.records, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.done.add(key)
        print(json.dumps({"key": key, "status": derived["status"], "attempts": derived["attempts"],
                          "tokens": derived["total_tokens"], "s": rec["seconds"]}), flush=True)
        return rec

    async def cache_snapshot(self, label: str) -> None:
        try:
            stats = await self.llm.prefix_cache_stats()
        except Exception as e:  # noqa: BLE001
            stats = {"error": str(e)[:200]}
        with open(self.paths.cache_metrics, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "t": time.time(), "counters": stats}) + "\n")

    async def run_jobs(self, jobs: List[Tuple[str, str, int]], concurrency: int) -> None:
        """Workers take jobs in order (case by case); counters are snapshotted after each case block."""
        remaining: Dict[str, int] = {}
        for cid, _, _ in jobs:
            remaining[cid] = remaining.get(cid, 0) + 1
        q: asyncio.Queue = asyncio.Queue()
        for j in jobs:
            q.put_nowait(j)
        failures: List[str] = []

        async def worker():
            while True:
                try:
                    cid, cond, seed = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await self.run_job(cid, cond, seed)
                except Exception as e:  # noqa: BLE001 - one broken case must not stop the run
                    failures.append(f"{job_key(cid, cond, seed)}: {type(e).__name__}: {e}")
                    print(json.dumps({"key": job_key(cid, cond, seed), "error": f"{type(e).__name__}: {str(e)[:300]}"}),
                          flush=True)
                remaining[cid] -= 1
                if remaining[cid] == 0:
                    await self.cache_snapshot(f"case {cid}")

        await self.cache_snapshot("start")
        await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
        await self.cache_snapshot("end")
        if failures:
            print(f"{len(failures)} job(s) failed; rerun the same command to retry them.", file=sys.stderr)


def phase_jobs(cases: List[Dict[str, Any]], phase: int, conditions: Sequence[str], seeds: Sequence[int],
               design: str = "v1") -> List[Tuple[str, str, int]]:
    setup = DESIGN_SETUP[design]
    ids = [c["id"] for c in cases]
    if phase == 1:
        order = [c for c in setup["order"] if c in conditions]
        return [(cid, cond, s) for s in seeds for cid in ids for cond in order]
    if phase == 2:
        return [(cid, setup["sn"], s) for s in seeds for cid in ids] if setup["sn"] in conditions else []
    if phase == 3:
        sub = repeat_subset(cases)
        return [(cid, cond, s) for s in REPEAT_SEEDS for cid in sub for cond in setup["repeat"]]
    raise ValueError(phase)


# ------------------------------------------------------------------------------------------
def write_reports(paths: Paths) -> Dict[str, Any]:
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8")) if paths.manifest.exists() else {}
    hashes, buckets = None, None
    if manifest.get("case_file") and (PROJECT_ROOT / manifest["case_file"]).exists():
        cases = AC.load_cases(PROJECT_ROOT / manifest["case_file"])[0]
        hashes, buckets = case_hashes(cases), {c["id"]: c.get("size_bucket") for c in cases}
    records = load_records(paths, manifest or None, hashes)
    # each design has its own human review (review_sheet.py --design); v2 must never read the v1 ratings
    review_dir = "review_v2" if (manifest.get("design") or "v1") == "v2" else "review"
    review_path = PROJECT_ROOT / "reports" / review_dir / "review_results.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else None
    summary = AR.summarize(records, manifest, buckets=buckets, review=review)
    paths.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths.md.write_text(AR.render_md(summary), encoding="utf-8")
    paths.csv.write_text(AR.render_csv(summary), encoding="utf-8")
    return summary


async def preflight(llm) -> None:
    from src.sandbox import docker_runner as dr
    h = await llm.health()
    bad = [f"{k}: {v.get('error') or 'unreachable'}" for k, v in h.items() if not v.get("reachable")]
    if bad:
        raise SystemExit("LLM not ready (start the pod and the tunnel): " + "; ".join(bad))
    if dr.sandbox_mode() != "docker" or not dr.docker_available():
        raise SystemExit("The benchmark runs every behaviour check in the Docker sandbox: Docker is not available.")


async def main_async(a, paths: Paths) -> int:
    from src.agents import prompts
    from src.agents.llm_client import LLMClient, ResponseCache
    cases, digest = AC.load_cases(PROJECT_ROOT / a.cases)
    if a.sets:
        keep = {s.strip().lower() for s in a.sets.split(",")}      # v1 R/C/E, v2 entity/repository
        cases = [c for c in cases if c["set"].lower() in keep]
    if a.limit:
        cases = cases[:a.limit]
    setup = DESIGN_SETUP[a.design]
    conditions = [c.strip() for c in (a.conditions or ",".join([*setup["order"], setup["sn"]])).split(",")
                  if c.strip()]
    unknown = [c for c in conditions if c not in setup["conditions"] and c != setup["sn"]]
    if unknown:
        raise SystemExit(f"unknown condition(s) for design {a.design}: {unknown}")
    seeds = [int(s) for s in a.seeds.split(",")]
    phases = [int(p) for p in a.phases.split(",")]
    llm = LLMClient(cache=ResponseCache(PROJECT_ROOT / a.llm_cache))
    try:
        if a.design == "v2" and (PROJECT_ROOT / a.cases).resolve() == V2_TEST_CASES.resolve():
            check_freeze(freeze_state(llm, digest))        # the test set runs only on the frozen setup
        await preflight(llm)
        manifest = {"argv": sys.argv[1:], "git_commit": git_commit(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "case_file": a.cases, "case_file_sha256": digest, "cases": len(cases),
                    "prompt_version": prompts.PROMPT_VERSION, "prompts_hash": prompts_hash(),
                    "model": llm.endpoint.model, "backend": llm.endpoint.backend, "max_ctx": llm.endpoint.max_ctx,
                    "vllm_version": await vllm_version(llm), "sampling": SAMPLING,
                    "conditions": conditions, "seeds": seeds, "concurrency": a.concurrency,
                    "repeat_subset": repeat_subset(cases), "sn_n": None,
                    "note": "vLLM batching can make outputs slightly non-deterministic; prefix-cache counters "
                            "are snapshotted per case block (conditions of a case run interleaved)"}
        if a.design != "v1":
            from src.agents.llm_client import ROLES
            manifest["design"] = a.design
            manifest["role_models"] = {r: llm.for_role(r).model for r in ROLES}
            manifest["role_endpoints"] = {r: llm.for_role(r).base_url for r in ROLES}
        manifest = check_manifest(paths, manifest)
        if 3 in phases:      # record the subset phase 3 actually uses (the case list may have grown since)
            manifest["repeat_subset"], manifest["cases"] = repeat_subset(cases), len(cases)
            paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        with AC.api_state() as api:
            runner = Runner(api, llm, cases, paths, manifest, design=a.design)
            design = AR.DESIGNS[a.design]
            for phase in phases:
                if phase == 2 and setup["sn"] in conditions:
                    if not manifest.get("sn_n"):
                        n = a.sn_n or AR.choose_sn_n(load_records(paths, manifest, case_hashes(cases)), design=design)
                        if n is None:
                            print(f"{setup['sn']} needs {design.sn_full} and {design.sn_single} records at seed 0 "
                                  "first (phase 1).", file=sys.stderr)
                            continue
                        manifest["sn_n"] = n
                        paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    runner.manifest = manifest
                jobs = phase_jobs(cases, phase, conditions, seeds if phase != 3 else REPEAT_SEEDS, a.design)
                todo = [j for j in jobs if job_key(*j) not in runner.done]
                print(json.dumps({"phase": phase, "jobs": len(jobs), "to_run": len(todo)}), flush=True)
                await runner.run_jobs(todo, a.concurrency)
    finally:
        await llm.aclose()
    summary = write_reports(paths)
    print(json.dumps({"records": summary["records"], "cases": summary["cases"]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", help="default: the Iteration 2 cases (v1), data/eval/agent_cases_v2.json (v2)")
    ap.add_argument("--design", choices=sorted(DESIGN_SETUP), default="v1",
                    help="v1: Iteration 2 (B3..F3, SN); v2: agents v2 (S-v2, M-v2, ..., SN-v2)")
    ap.add_argument("--conditions", default="", help="default: every condition of the design")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--phases", default="1,2,3")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--sets", default="", help="restrict to these sets (v1: R,C,E; v2: entity,repository)")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (smoke runs)")
    ap.add_argument("--sn-n", type=int, default=0, help="override N of the equal-compute control")
    ap.add_argument("--out", help="default: reports/agent_benchmark.json (v1), reports/agent_benchmark_v2.json (v2)")
    ap.add_argument("--llm-cache", default="data/eval/llm_cache.sqlite")
    ap.add_argument("--report-only", action="store_true", help="regenerate the reports from the records")
    ap.add_argument("--freeze", action="store_true",
                    help=f"v2: record the frozen prompts, code, sampling and role models in {FREEZE_PATH.name}; "
                         "runs on the v2 test set are refused unless they match it")
    a = ap.parse_args()
    v2 = a.design == "v2"                   # each design keeps its own cases, records and reports
    a.cases = a.cases or ("data/eval/agent_cases_v2.json" if v2 else str(AC.CASES_PATH.relative_to(PROJECT_ROOT)))
    a.out = a.out or ("reports/agent_benchmark_v2.json" if v2 else "reports/agent_benchmark.json")
    paths = Paths(PROJECT_ROOT / a.out)
    if a.freeze:
        if not v2 or (PROJECT_ROOT / a.cases).resolve() != V2_TEST_CASES.resolve():
            ap.error("--freeze is for the v2 test set (--design v2, data/eval/agent_cases_v2.json)")
        from src.agents.llm_client import LLMClient
        _, digest = AC.load_cases(V2_TEST_CASES)
        state = freeze_state(LLMClient(), digest)
        rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
               "case_file": "data/eval/agent_cases_v2.json", "frozen_code": list(FROZEN_CODE), **state,
               "servers": FROZEN_SERVERS}
        FREEZE_PATH.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rec, indent=2))
        return 0
    if a.report_only:
        s = write_reports(paths)
        print(json.dumps({"records": s["records"], "cases": s["cases"]}))
        return 0
    return asyncio.run(main_async(a, paths))


if __name__ == "__main__":
    sys.exit(main())
