"""End-to-end plumbing of the agent benchmark with a fake model: the API's analysis, the frozen
case, the orchestrator, the behaviour check in the Docker sandbox, the records, resuming, the SN
control and the reports. Skipped when Docker is not available."""

import asyncio
import hashlib
import json

import pytest

from src.agents.llm_client import Completion
from src.agents.orchestrator import measured_smells
from src.agents.schemas import PatchVerdict, PlanCritique, RefactoringPlan
from src.evaluation import agent_benchmark as AB
from src.evaluation import agent_cases as AC
from src.evaluation import agent_report as AR
from src.sandbox import docker_runner as dr

pytestmark = pytest.mark.skipif(not dr.docker_available(), reason="Docker is not available")

MOD = ("def classify(x):\n"
       + "".join(f"    if x == {i}:\n        return {i * 2}\n" for i in range(16))
       + "    return -1\n")
TEST = ("from pkg.m import classify\n\n\ndef test_classify():\n"
        "    assert [classify(i) for i in range(-1, 17)] == [-1] + [2 * i for i in range(16)] + [-1]\n")
GOOD = "def classify(x):\n    return 2 * x if 0 <= x < 16 else -1\n"
BAD = "def classify(x):\n    return 2 * x\n"


class FakeLLM:
    """Programmer: BAD on odd seeds (a behaviour regression), GOOD otherwise; agents approve."""

    endpoint = type("E", (), {"max_ctx": 32768, "backend": "openai", "model": "fake-coder"})()

    def __init__(self):
        self.calls = 0

    async def complete(self, messages, *, role, temperature, max_tokens, seed, json_schema=None, top_p=1.0):
        self.calls += 1
        parsed = None
        if json_schema is RefactoringPlan:
            parsed = RefactoringPlan(target="classify", root_cause="one branch per value",
                                     target_smells=["Complex Method"], steps=["use a range test"],
                                     invariants=["results"])
        elif json_schema is PlanCritique:
            parsed = PlanCritique(approve=True)
        elif json_schema is PatchVerdict:
            parsed = PatchVerdict(approve=True)
        text = parsed.model_dump_json() if parsed else f"```python\n{BAD if seed % 2 else GOOD}```\n- simpler"
        return Completion(text=text, role=role, model="fake-coder", prompt_tokens=100, completion_tokens=20,
                          cached_prompt_tokens=50, reasoning_tokens=0, estimated=False, latency_ms=3.0,
                          finish_reason="stop", sampling={}, parsed=parsed)


@pytest.fixture()
def case(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "m.py").write_text(MOD, encoding="utf-8")
    (root / "tests" / "test_m.py").write_text(TEST, encoding="utf-8")
    smells = measured_smells(MOD, "classify")
    assert smells, "the fixture must have a target smell"
    return {"id": "e2e0001", "set": "R", "repository": "fixture", "project_root": str(root), "file": "pkg/m.py",
            "target": "classify", "start": 1, "end": MOD.count("\n"), "target_lines": MOD.count("\n"),
            "size_bucket": "<60", "findings": ["function classify (lines 1-34): fixture"], "target_smells": smells,
            "source_sha256": hashlib.sha256(MOD.encode()).hexdigest(), "writable_workspace": False,
            "oracle": {"kind": "tests", "pytest_args": ["-q", "tests"], "source_root": "."}}


def test_benchmark_end_to_end_with_a_fake_model(case, tmp_path):
    paths = AB.Paths(tmp_path / "bench.json")
    manifest = {"case_sha256": "h", "prompt_version": "v", "prompts_hash": "p", "model": "fake-coder",
                "argv": [], "git_commit": None, "created": "now", "sn_n": None}
    AB.check_manifest(paths, manifest)
    llm = FakeLLM()
    with AC.api_state() as api:
        runner = AB.Runner(api, llm, [case], paths, manifest)
        jobs = AB.phase_jobs([case], 1, ["B3", "S3", "F3"], [0])
        asyncio.run(runner.run_jobs(jobs, concurrency=2))
        recs = AB.load_records(paths, manifest)
        assert sorted(r["condition"] for r in recs) == ["B3", "F3", "S3"]
        by = {r["condition"]: r for r in recs}
        # seed 0: attempt 1 uses seed 1 (BAD -> regression in Docker), attempt 2 seed 2 (GOOD)
        s3 = by["S3"]["derived"]
        assert s3["improved"] and not s3["improved_x1"] and s3["attempts"] == 2, s3
        att1 = by["S3"]["response"]["attempts"][0]["verification"]
        assert att1["behaviour_status"] == "regression" and att1["behaviour"]["sandbox"] == "docker"
        assert by["F3"]["response"]["plan"]["target"] == "classify" and by["F3"]["derived"]["reviews"] == 1
        assert by["B3"]["response"]["context"]["graph_context"] is False
        traces = [json.loads(ln) for ln in paths.traces.read_text(encoding="utf-8").splitlines()]
        assert {t["role"] for t in traces} >= {"programmer", "architect", "evaluator"}

        # resume: nothing is re-run
        calls = llm.calls
        runner2 = AB.Runner(api, llm, [case], paths, manifest)
        asyncio.run(runner2.run_jobs(jobs, concurrency=2))
        assert llm.calls == calls

        # the equal-compute control: N from F3 / S1 tokens, samples s*100+70+i
        manifest["sn_n"] = AR.choose_sn_n(recs)
        runner2.manifest = manifest
        asyncio.run(runner2.run_jobs([(case["id"], "SN", 0)], concurrency=1))
    sn = next(r for r in AB.load_records(paths, manifest) if r["condition"] == "SN")
    seeds = [s["status"] for s in sn["sn_samples"]]
    assert sn["sn_n"] == manifest["sn_n"] and len(seeds) == sn["sn_n"]
    # sample 1 has seed 71 (BAD), sample 2 seed 72 (GOOD): the first improved sample is chosen
    if sn["sn_n"] >= 2:
        assert sn["sn_chosen_sample"] == 2 and sn["derived"]["improved"]

    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    summary = AB.write_reports(paths)
    assert summary["records"] == 4 and "S3" in summary["pooled"]["conditions"]
    assert "| S1 (attempt 1 of S3)" in paths.md.read_text(encoding="utf-8")
