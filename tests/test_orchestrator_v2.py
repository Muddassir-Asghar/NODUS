"""Agents v2 options of the orchestrator (instructions_agents_v2.md §2-§3), with the fake LLM and
runner of test_orchestrator.py. The defaults keep the Iteration 2 behaviour (test_orchestrator.py)."""

from src.agents import prompts
from src.api import verification as ver
from tests.test_orchestrator import ALT_A, GOOD, MOD, FakeLLM, FakeRunner, block, run, user

# changed (AST differs) but classify keeps its Complex Method: verified, not improved
STILL = ("def classify(x):\n    y = x\n"
         + "".join(f"    if y == {i}:\n        return _scale({i})\n" for i in range(16))
         + "    return -1\n")
# removes the Complex Method but adds a 7-parameter helper: a new Long Parameter List
NEW_SMELL = ("def _pick(a, b, c, d, e, f, g):\n    return a\n\n\n"
             "def classify(x):\n    return _scale(x) if x in range(16) else -1\n")


def plan(strategy, helpers=(), smells=("Complex Method",)):
    return {"strategy": strategy, "target": "classify", "root_cause": "one branch per value",
            "target_smells": list(smells), "steps": ["replace the branches"], "invariants": ["classify(x)"],
            "new_helpers": [h.split("(")[0] for h in helpers], "helper_signatures": list(helpers)}


# ------------------------------------------------------------------------------------------
# S1: stop at improved
def test_verified_without_smell_removal_stops_under_the_iteration2_rule():
    r = run(FakeLLM(programmer=[block(STILL)]), FakeRunner(), max_attempts=3)
    assert len(r.attempts) == 1 and r.status == "verified"


def test_stop_at_improved_asks_for_the_smell_and_repairs():
    llm = FakeLLM(programmer=[block(STILL), block(GOOD)])
    r = run(llm, FakeRunner(), max_attempts=3, stop_at="improved", explain_smells=True)
    assert [a.number for a in r.attempts] == [1, 2]
    assert r.attempts[0].verification.verified and not r.attempts[0].verification.improved
    assert r.status == "improved" and r.chosen_attempt == 2
    repair = user(llm.of("programmer")[1])
    assert prompts.NOT_IMPROVED in repair
    assert "Complex Method @ classify (cyclomatic complexity" in repair and "limit 15" in repair


def test_stop_at_improved_keeps_the_verified_attempt_if_repairs_get_worse():
    llm = FakeLLM(programmer=[block(STILL), block(ALT_A), block(ALT_A)])
    r = run(llm, FakeRunner(["pass", "regression", "regression"]), max_attempts=3, stop_at="improved")
    assert len(r.attempts) == 3 and r.status == "verified" and r.chosen_attempt == 1


# ------------------------------------------------------------------------------------------
# S2: explained new smells
def test_new_smell_problem_names_the_rule_and_the_parameters():
    llm = FakeLLM(programmer=[block(NEW_SMELL), block(GOOD)])
    r = run(llm, FakeRunner(), max_attempts=2, explain_smells=True)
    p = [x for x in r.attempts[0].verification.problems if x.startswith("new smells: ")][0]
    assert "Long Parameter List @ _pick (7 parameters: a, b, c, d, e, f, g; limit 5)" in p
    assert "7 parameters" in user(llm.of("programmer")[1])


def test_new_smell_problem_is_unchanged_without_explanations():
    r = run(FakeLLM(programmer=[block(NEW_SMELL)]), FakeRunner(), max_attempts=1)
    assert "new smells: Long Parameter List @ _pick" in r.attempts[0].verification.problems


def test_explain_smells_and_helper_signature_check():
    code = ("def _h(x, y, z, w):\n    return 1\n\n\ndef _i(x, y, z):\n    return 2\n\n\n"
            "def _j(x, y, z, q):\n    return 3\n")
    out = ver.explain_smells(code, ["Data Clumps @ _h", "Unknown Smell @ nowhere", "plain"])
    assert out[0].startswith("Data Clumps @ _h ((x, y, z) recur in 3 signatures) - ")
    assert out[1] == "Unknown Smell @ nowhere" and out[2] == "plain"
    probs = ver.helper_signature_problems(["_build(self, a, b, c, d, e, f)", "def ok(x, y) -> int:", "bad((("])
    assert probs == ["planned helper _build has 6 parameters (a, b, c, d, e, f); the Long Parameter List limit is 5"]


# ------------------------------------------------------------------------------------------
# M2: advisory patch review
def test_advisory_review_sends_back_and_prefers_the_approved_attempt():
    llm = FakeLLM(programmer=[block(GOOD), block(ALT_A)],
                  evaluator=[{"approve": False, "concerns": ["x = 16 is not covered"]},
                             {"approve": True, "concerns": []}])
    r = run(llm, FakeRunner(), max_attempts=3, patch_review=True, review_mode="advise", stop_at="improved")
    a1, a2 = r.attempts
    assert a1.verification.verified and a1.verification.improved      # deterministic only
    assert not any(p.startswith("patch review") for p in a1.verification.problems)
    assert "patch review concerns: x = 16 is not covered" in user(llm.of("programmer")[1])
    assert r.status == "improved" and r.chosen_attempt == 2


def test_veto_review_still_fails_the_attempt():
    llm = FakeLLM(programmer=[block(GOOD)], evaluator=[{"approve": False, "concerns": ["risky"]}])
    r = run(llm, FakeRunner(), max_attempts=1, patch_review=True)
    assert not r.attempts[0].verification.verified and r.status == "safe"


# ------------------------------------------------------------------------------------------
# M3: alternative plans with a deterministic pre-check
def test_plan_options_precheck_and_one_write_per_surviving_plan():
    opts = {"plans": [plan("extract method"), plan("parameter object", ["_x(a, b, c, d, e, f)"]),
                      plan("Extract  Method"), plan("lookup table", smells=())]}
    llm = FakeLLM(architect=[opts], programmer=[block(ALT_A)])
    r = run(llm, FakeRunner(["pass"]), max_attempts=3, plan_candidates=4, stop_at="improved")
    assert len(r.plans) == 4 and len(r.plans_rejected) == 3
    assert any("6 parameters" in x for x in r.plans_rejected)
    assert any("repeats the strategy" in x for x in r.plans_rejected)
    assert any("names no measured smell" in x for x in r.plans_rejected)
    assert len(llm.of("programmer")) == 1 and r.attempts[0].plan_index == 0
    assert r.status == "improved" and r.plan.target == "classify"


def test_each_plan_is_written_and_the_best_is_kept():
    opts = {"plans": [plan("extract method"), plan("lookup table")]}
    llm = FakeLLM(architect=[opts], programmer=[block(ALT_A), block(GOOD)])
    r = run(llm, FakeRunner(["regression", "pass"]), max_attempts=3, plan_candidates=2, stop_at="improved")
    assert [(a.number, a.kind, a.plan_index) for a in r.attempts] == [(1, "initial", 0), (2, "initial", 1)]
    assert "lookup table" in user(llm.of("programmer")[1])
    assert r.status == "improved" and r.chosen_attempt == 2


def test_repairs_after_several_plans_continue_the_best_attempt():
    opts = {"plans": [plan("extract method"), plan("lookup table")]}
    llm = FakeLLM(architect=[opts], programmer=[block(STILL), block(ALT_A), block(GOOD)])
    r = run(llm, FakeRunner(["pass", "regression", "pass"]), max_attempts=2, plan_candidates=2, stop_at="improved")
    # budget: 2 initial writes + (2 - 1) repairs; the repair continues the verified attempt 1 (plan 0)
    assert [(a.kind, a.plan_index) for a in r.attempts] == [("initial", 0), ("initial", 1), ("repair", 0)]
    assert "y = x" in user(llm.of("programmer")[2])
    assert r.status == "improved" and r.chosen_attempt == 3


def test_failed_plan_options_fall_back_to_writing_without_a_plan():
    llm = FakeLLM(architect=[{"plans": [plan("x", ["_x(a, b, c, d, e, f)"])]}], programmer=[block(GOOD)])
    r = run(llm, FakeRunner(), max_attempts=1, plan_candidates=1)
    assert "writing without a plan" in " ".join(r.warnings) and r.attempts[0].plan_index is None
    assert "Plan to implement" not in user(llm.of("programmer")[0])


# ------------------------------------------------------------------------------------------
# M4: Evaluator diagnosis before a repair
def test_diagnosis_reaches_the_repair_prompt_and_is_recorded():
    llm = FakeLLM(programmer=[block(ALT_A), block(GOOD)],
                  evaluator=[{"cause": "0 <= x < 16 accepts floats", "change": "test membership in range(16)"}])
    r = run(llm, FakeRunner(["regression", "pass"]), max_attempts=3, diagnose=True)
    d = llm.of("evaluator")[0]
    assert d["schema"].__name__ == "Diagnosis" and "=== ROLE: EVALUATOR (diagnosis) ===" in user(d)
    assert "tests regressed" in user(d)
    rep = user(llm.of("programmer")[1])
    assert "The Evaluator's diagnosis:\nCause: 0 <= x < 16 accepts floats\nChange: test membership" in rep
    a2 = r.attempts[1]
    assert a2.diagnosis.change == "test membership in range(16)"
    assert [u.step for u in a2.usage] == ["diagnose", "repair"]
    assert r.status == "improved"


def test_repair_text_without_diagnosis_is_the_iteration2_text():
    args = (None, "def f():\n    pass\n", ["tests regressed"], "FAILED x")
    assert prompts.role_repair(*args) == prompts.role_repair(*args, None) == prompts.role_repair(*args, "  ")
    assert "diagnosis" not in prompts.role_repair(*args)


def test_v2_prompts_share_the_case_prefix():
    llm = FakeLLM(architect=[{"plans": [plan("extract method")]}], programmer=[block(ALT_A), block(GOOD)],
                  evaluator=[{"cause": "c", "change": "d"}])
    run(llm, FakeRunner(["regression", "pass"]), max_attempts=2, plan_candidates=1, diagnose=True)
    from tests.test_orchestrator import prefix
    assert len({prefix(c) for c in llm.calls}) == 1
    assert MOD.splitlines()[4] in user(llm.calls[0])
