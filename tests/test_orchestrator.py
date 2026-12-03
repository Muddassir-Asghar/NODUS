"""Multi-agent orchestrator (src/agents/orchestrator.py) with a fake LLM and a fake behaviour runner,
plus the /refactor-smell compatibility check against the pre-orchestrator responses."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.agents import graph_summary as hcgs
from src.agents.llm_client import Completion, LLMError
from src.agents.orchestrator import RefactoringOrchestrator, TaskInput
from src.agents.schemas import BehaviourRun
from src.api.scoping import choose_scope

# Complex Method @ classify (cyclomatic complexity 17 > 15); _scale is private but used elsewhere
MOD = ("def _scale(v):\n    return v * 2\n\n\n"
       "def classify(x):\n"
       + "".join(f"    if x == {i}:\n        return _scale({i})\n" for i in range(16))
       + "    return -1\n\n\ndef main(v):\n    return classify(v)\n")
REL = "pkg/m.py"
FENCE = "```"


def block(code, note="- simplified"):
    return f"{FENCE}python\n{code}{FENCE}\n{note}"


GOOD = "def classify(x):\n    return _scale(x) if x in range(16) else -1\n"
ALT_A = "def classify(x):\n    return _scale(x) if 0 <= x < 16 else -1\n"
ALT_B = "def classify(x):\n    return _scale(x) if 0 <= x <= 15 else -1\n"
RENAMED = "def classify2(x):\n    return _scale(x) if x in range(16) else -1\n"
PLAN = {"target": "classify", "root_cause": "one branch per value", "target_smells": ["Complex Method"],
        "steps": ["replace the branches by a range test"], "invariants": ["classify(x) results"], "new_helpers": []}


class FakeLLM:
    """Scripted answers per role; dict answers are returned as validated JSON."""

    endpoint = SimpleNamespace(max_ctx=32768, backend="openai", model="fake-coder")

    def __init__(self, **script):
        self.script = {r: list(a) for r, a in script.items()}
        self.calls = []

    async def complete(self, messages, *, role, temperature, max_tokens, seed, json_schema=None, top_p=1.0):
        self.calls.append({"role": role, "messages": messages, "seed": seed, "schema": json_schema,
                           "temperature": temperature})
        ans = self.script[role].pop(0)
        if isinstance(ans, Exception):
            raise ans
        finish = "stop"
        if isinstance(ans, tuple):
            ans, finish = ans
        parsed = json_schema.model_validate(ans) if json_schema is not None else None
        return Completion(text=json.dumps(ans) if parsed is not None else ans, role=role, model="fake-coder",
                          prompt_tokens=100, completion_tokens=20, cached_prompt_tokens=60, reasoning_tokens=0,
                          estimated=False, latency_ms=5.0, finish_reason=finish, sampling={}, parsed=parsed)

    def of(self, role):
        return [c for c in self.calls if c["role"] == role]


class FakeRunner:
    def __init__(self, verdicts=()):
        self.verdicts, self.calls = list(verdicts), []

    async def prepare(self, task):
        return []

    async def check(self, original, patched, attempt):
        self.calls.append(attempt)
        v = self.verdicts.pop(0) if self.verdicts else "pass"
        return BehaviourRun(kind="project_tests", sandbox="docker", command="pytest -q", returncode_before=0,
                            returncode_after=0 if v == "pass" else 1, timed_out=False, duration_ms=1.0, verdict=v,
                            output_tail="" if v == "pass" else "FAILED tests/test_m.py::test_classify - assert 4 == 6")


def make_task(sources=None):
    scope = choose_scope(MOD, [], "entity", [MOD.splitlines().index("def classify(x):") + 1])
    assert scope.mode == "entity" and scope.name == "classify"
    summary = hcgs.build(sources, REL, MOD, target="classify", target_src=scope.target, outline=scope.outline,
                         entity_text="CPG: 3 nodes\n  #5 METHOD L5 classify | def classify(x) P=0.91", entity_nodes=1)
    return TaskInput(source=MOD, rel=REL, scope=scope, findings=["function classify (lines 5-38): P(smelly) 0.91"],
                     summary=summary, sources=sources)


def run(llm, runner=None, task=None, **kw):
    return asyncio.run(RefactoringOrchestrator(llm).run(task or make_task(), behaviour=runner, **kw))


def user(call):
    return call["messages"][1]["content"]


def prefix(call):
    """System + user message up to the role-specific part."""
    return call["messages"][0]["content"] + "\x00" + user(call).split("=== ROLE:", 1)[0]


# ------------------------------------------------------------------------------------------
def test_fail_then_verified_on_repair():
    llm = FakeLLM(programmer=[block(ALT_A), block(GOOD)])
    runner = FakeRunner(["regression", "pass"])
    r = run(llm, runner, max_attempts=3)
    assert [a.number for a in r.attempts] == [1, 2] and runner.calls == [1, 2]
    a1, a2 = r.attempts
    assert a1.verification.behaviour_status == "regression" and not a1.verification.safe
    assert "tests regressed" in a1.verification.problems
    assert a2.verification.improved and a2.kind == "repair"
    assert r.status == "improved" and r.chosen_attempt == 2 and "x in range(16)" in r.final_code
    assert "Complex Method @ classify" in r.target_smells
    assert r.total_prompt_tokens == 200 and r.total_cached_prompt_tokens == 120


def test_repair_prompt_holds_only_the_last_attempt():
    llm = FakeLLM(programmer=[block(ALT_A), block(ALT_B), block(GOOD)])
    run(llm, FakeRunner(["regression", "regression", "pass"]), max_attempts=4)
    third = user(llm.of("programmer")[2])
    assert "0 <= x <= 15" in third and "0 <= x < 16" not in third
    assert "tests regressed" in third and "assert 4 == 6" in third
    assert "PROGRAMMER (repair)" in third


def test_static_gate_failure_skips_the_runner():
    runner = FakeRunner()
    r = run(FakeLLM(programmer=[block(RENAMED)]), runner)
    assert runner.calls == [] and r.status == "rejected"
    assert "target 'classify' was renamed or removed" in r.attempts[0].verification.problems


def test_external_caller_failure_skips_the_runner():
    sources = {REL: MOD, "pkg/__init__.py": "", "pkg/app.py": "from pkg.m import _scale\n\n\ndef f():\n    return _scale(3)\n"}
    removed = MOD.replace("def _scale(v):\n    return v * 2\n\n\n", "")
    removed = removed.replace("return _scale(", "return (2 * ")
    runner = FakeRunner()
    # file scope: the whole module comes back without _scale (private: the interface check ignores it)
    scope = choose_scope(MOD, [], "file")
    summary = hcgs.build(sources, REL, MOD, target=None, target_src=MOD, outline="", entity_text="", entity_nodes=0)
    task = TaskInput(source=MOD, rel=REL, scope=scope, findings=[], summary=summary, sources=sources)
    r = run(FakeLLM(programmer=[block(removed)]), runner, task=task)
    v = r.attempts[0].verification
    assert v.interface_preserved and v.external_breaks and "pkg/app.py:1" in v.external_breaks[0]
    assert runner.calls == [] and r.status == "rejected"
    assert "Single file" not in " ".join(r.warnings)


def test_single_file_says_callers_were_not_checked():
    r = run(FakeLLM(programmer=[block(GOOD)]), FakeRunner())
    assert any("callers in other files were not checked" in w for w in r.warnings)
    assert r.attempts[0].verification.external_callers == 0


def test_ast_identical_output_is_no_change():
    same = make_task().scope.target.replace("def classify(x):", "def classify(x):  # tidy") + "\n"
    runner = FakeRunner()
    r = run(FakeLLM(programmer=[block(same)]), runner)
    assert r.status == "no_change" and runner.calls == []
    assert not r.attempts[0].verification.changed


def test_truncated_output_is_never_applied():
    runner = FakeRunner()
    r = run(FakeLLM(programmer=[(block(GOOD), "length")]), runner)
    a = r.attempts[0]
    assert a.truncated and a.module is None and a.verification is None and r.final_code is None
    assert r.status == "truncated" and runner.calls == []


def test_max_attempts_is_respected():
    llm = FakeLLM(programmer=[block(ALT_A)] * 5)
    r = run(llm, FakeRunner(["regression"] * 5), max_attempts=3)
    assert len(r.attempts) == 3 and len(llm.of("programmer")) == 3
    assert r.status == "unverified" and r.final_code is not None


def test_llm_failure_is_recorded_with_its_status():
    r = run(FakeLLM(programmer=[LLMError("context exceeded", status=413)]), FakeRunner())
    assert r.status == "failed" and r.failure_status == 413 and r.final_code is None


def test_debate_stops_early_on_approval():
    llm = FakeLLM(architect=[PLAN], evaluator=[{"approve": True, "objections": []}], programmer=[block(GOOD)])
    r = run(llm, FakeRunner(), plan=True, debate_rounds=2)
    assert len(r.debate) == 1 and r.debate[0].critique.approve
    assert len(llm.of("architect")) == 1 and r.plan.target == "classify"
    assert "Plan to implement" in user(llm.of("programmer")[0])


def test_debate_runs_to_the_limit_and_revise_sees_only_the_latest_round():
    plan2 = {**PLAN, "root_cause": "PLAN-TWO"}
    plan3 = {**PLAN, "root_cause": "PLAN-THREE"}
    llm = FakeLLM(architect=[PLAN, plan2, plan3],
                  evaluator=[{"approve": False, "objections": ["OBJ-ONE"]},
                             {"approve": False, "objections": ["OBJ-TWO"]}],
                  programmer=[block(GOOD)])
    r = run(llm, FakeRunner(), plan=True, debate_rounds=2)
    assert len(r.debate) == 2 and len(llm.of("evaluator")) == 2 and len(llm.of("architect")) == 3
    revise2 = user(llm.of("architect")[2])
    assert "OBJ-TWO" in revise2 and "PLAN-TWO" in revise2
    assert "OBJ-ONE" not in revise2 and "one branch per value" not in revise2
    assert r.plan.root_cause == "PLAN-THREE" and "PLAN-THREE" in user(llm.of("programmer")[0])


def test_plan_smells_outside_the_task_are_dropped():
    llm = FakeLLM(architect=[{**PLAN, "target_smells": ["Complex Method", "God Class"]}], programmer=[block(GOOD)])
    r = run(llm, FakeRunner(), plan=True)
    assert r.plan.target_smells == ["Complex Method"] and any("God Class" in w for w in r.warnings)


def test_rejecting_patch_review_fails_the_attempt():
    llm = FakeLLM(programmer=[block(ALT_A), block(GOOD)],
                  evaluator=[{"approve": False, "concerns": ["drops floats"]}, {"approve": True, "concerns": []}])
    runner = FakeRunner(["pass", "pass"])
    r = run(llm, runner, patch_review=True, max_attempts=2)
    a1, a2 = r.attempts
    assert a1.verification.safe and not a1.verification.verified
    assert any(p.startswith("patch review rejected") for p in a1.verification.problems)
    assert "drops floats" in user(llm.of("programmer")[1])
    assert a2.verification.improved and r.status == "improved" and r.chosen_attempt == 2


def test_patch_review_only_after_deterministic_checks_pass():
    llm = FakeLLM(programmer=[block(ALT_A)], evaluator=[])
    r = run(llm, FakeRunner(["regression"]), patch_review=True)
    assert llm.of("evaluator") == [] and r.attempts[0].verification.patch_review is None


def _first_task_text(call):
    return user(call).split("\n\n=== GRAPH CONTEXT ===", 1)[0].split("\n\n=== ROLE:", 1)[0]


def test_task_block_identical_across_conditions():
    texts = []
    for kw in (dict(graph_context=False), dict(graph_context=True), dict(graph_context=True, plan=True)):
        llm = FakeLLM(architect=[PLAN], programmer=[block(GOOD)])
        run(llm, FakeRunner(), **kw)
        texts.append(_first_task_text(llm.of("programmer")[0]))
    assert texts[0] == texts[1] == texts[2] and texts[0].startswith("=== TASK ===")


def test_all_prompts_of_a_case_share_the_prefix_and_seeds_follow_the_rule():
    llm = FakeLLM(architect=[PLAN, PLAN],
                  evaluator=[{"approve": False, "objections": ["x"]}, {"approve": True, "objections": []},
                             {"approve": False, "concerns": ["y"]}, {"approve": True, "concerns": []}],
                  programmer=[block(ALT_A), block(GOOD)])
    r = run(llm, FakeRunner(), plan=True, debate_rounds=2, patch_review=True, max_attempts=2, seed=3)
    assert r.status == "improved"
    assert len({prefix(c) for c in llm.calls}) == 1 and len(llm.calls) == 8
    assert "=== GRAPH CONTEXT ===" in user(llm.calls[0])
    seeds = [(c["role"], c["seed"]) for c in llm.calls]
    assert seeds == [("architect", 350),                          # plan: s*100+50
                     ("evaluator", 351), ("architect", 351),      # debate round 1: s*100+50+r
                     ("evaluator", 352),                          # round 2 approves
                     ("programmer", 301), ("evaluator", 301),     # attempt n: s*100+n
                     ("programmer", 302), ("evaluator", 302)]
    assert [a.seed for a in r.attempts] == [301, 302]
    assert all(c["temperature"] == 0.0 for c in llm.of("evaluator"))


# ------------------------------------------------------------------------------------------
# /refactor-smell compatibility: same response as the pre-orchestrator implementation
# ------------------------------------------------------------------------------------------
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "refactor_smell_golden.json").read_text())


class LegacyFake:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    async def generate_refactoring(self, source_code, compressed_graph_str, smell_details=None,
                                   system_prompt=None, fallback_graph_str=None, scope=None):
        self.calls.append(smell_details)
        ans = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return {"success": True, "model": "fake", "refactored_patch": ans, "truncated": False,
                "prompt_tokens": 100, "eval_tokens": 50, "duration_seconds": 0.1, "num_ctx": 8192}

    async def check_health(self):
        return {"status": "online"}


def assert_subset(expected, actual, path="response"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        for k, v in expected.items():
            assert k in actual, f"{path}.{k} missing"
            assert_subset(v, actual[k], f"{path}.{k}")
    else:
        assert expected == actual, f"{path}: {expected!r} != {actual!r}"


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_refactor_smell_matches_pre_orchestrator_response(name, tmp_path, monkeypatch):
    from conftest import SAMPLE
    from src.api import main_api
    case = GOLDEN[name]
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "s.py").write_text(SAMPLE)
    cmd = f"{sys.executable} -c pass"
    monkeypatch.setattr(main_api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("NODUS_TEST_CMD", cmd)
    monkeypatch.setenv("NODUS_SANDBOX", "none")
    monkeypatch.setenv("NODUS_ALLOW_UNSANDBOXED", "1")
    monkeypatch.setenv("NODUS_SANDBOX_DIR", str(tmp_path / "sandbox"))
    monkeypatch.delenv("NODUS_TEST_ROOT", raising=False)
    fake = LegacyFake(case["answers"])
    monkeypatch.setattr(main_api.state, "ollama_client", fake)
    # the golden responses were captured without a lifespan run (no model-loading warnings);
    # another test may have run the lifespan in this process
    monkeypatch.setattr(main_api.state, "warnings", [])
    r = TestClient(main_api.app).post("/refactor-smell", json=case["request"])
    assert r.status_code == case["status"], r.text
    expected = json.loads(json.dumps(case["response"]))
    if (expected.get("verification") or {}).get("tests"):
        expected["verification"]["tests"]["command"] = cmd
    got = r.json()
    assert_subset(expected, got)
    assert got["verification"]["status"] in ("verified", "improved") and got["request_id"] == r.headers["x-request-id"]
    assert len(fake.calls) == len(case["answers"])
    assert os.environ.get("NODUS_SANDBOX") == "none"


# ------------------------------------------------------------------------------------------
# POST /agents/refactor, request ids, /health
# ------------------------------------------------------------------------------------------
class HealthyFake(FakeLLM):
    def __init__(self, reachable=True, **script):
        super().__init__(**script)
        self.reachable = reachable

    async def health(self):
        return {"default": {"backend": "openai", "url": "http://fake", "model": "fake-coder",
                            "reachable": self.reachable}}


def test_agents_endpoint_runs_the_pipeline_and_never_writes(monkeypatch, tmp_path):
    from src.api import main_api
    llm = HealthyFake(architect=[PLAN], evaluator=[{"approve": True, "objections": []}], programmer=[block(GOOD)])
    monkeypatch.setattr(main_api.state, "llm", llm)
    monkeypatch.setattr(main_api, "PROJECT_ROOT", tmp_path)
    c = TestClient(main_api.app)
    r = c.post("/agents/refactor", json={"source_code": MOD, "file_path": "samples/m.py", "target": "classify",
                                         "behaviour": "none", "max_attempts": 1},
               headers={"X-Request-ID": "case-0042"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == "case-0042" == r.headers["x-request-id"]
    assert body["pipeline"] == "agents" and body["plan"]["target"] == "classify" and len(body["debate"]) == 1
    # no behaviour check: the patch is never "safe", whatever the smells say
    assert body["status"] == "unverified" and body["attempts"][0]["verification"]["behaviour_status"] == "not_checked"
    assert body["context"]["scope"] == "entity" and body["context"]["target"] == "classify"
    assert body["planning_usage"][0]["role"] == "architect"
    assert not (tmp_path / "samples").exists()
    assert c.post("/agents/refactor", json={"source_code": MOD, "pipeline": "agents", "plan": False}).status_code == 400
    assert c.post("/agents/refactor", json={"source_code": MOD, "target": "nope"}).status_code == 400


def test_request_id_is_generated_and_health_reports_components(monkeypatch):
    from src.api import main_api
    monkeypatch.setattr(main_api.state, "llm", HealthyFake(reachable=False))
    monkeypatch.setattr(main_api.state, "ollama_client", LegacyFake(["x"]))
    monkeypatch.setenv("NODUS_SANDBOX", "none")
    monkeypatch.delenv("NODUS_ALLOW_UNSANDBOXED", raising=False)
    c = TestClient(main_api.app)
    h = c.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert h.status_code == 200 and len(h.headers["x-request-id"]) == 32
    comp = h.json()["components"]
    assert set(comp) == {"gnn", "llm", "sandbox"} and comp["llm"]["default"]["reachable"] is False
    assert h.json()["ollama"] == {"status": "online"}                     # Iteration 1 keys kept
    ready = c.get("/health/ready")
    assert ready.status_code == 503 and ready.json()["llm"] is False and ready.json()["sandbox"] is False
