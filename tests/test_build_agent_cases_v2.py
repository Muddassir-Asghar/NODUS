"""Test-set builder of agents v2 (src/evaluation/build_agent_cases_v2.py): the repository-set rule,
the oracle validation (neutral must pass, breaking must fail) and the frozen call sites. No model,
no Docker."""

import asyncio
import hashlib
from collections import Counter

import pytest

from src.evaluation import agent_cases as AC
from src.evaluation import build_agent_cases_v2 as B2
from src.sandbox import characterize as ch

PRIVATE = '''def _render(host, port, user, password, timeout, retries):
    return f"{user}@{host}:{port}/{timeout}/{retries}/{password}"


def public_render(host, port, user, password, timeout, retries):
    return _render(host, port, user, password, timeout, retries)
'''
CALLER = '''from pkg.core import _render


def show(c):
    return _render(c.host, c.port, c.user, c.password, c.timeout, c.retries)
'''
MODULE_LEVEL = '''from pkg.core import _render

DEFAULT = _render("h", 1, "u", "p", 5, 1)
'''


def test_repository_rule_keeps_internal_targets_with_cross_file_callers():
    sources = {"pkg/__init__.py": "", "pkg/core.py": PRIVATE, "pkg/views.py": CALLER,
               "tests/test_core.py": "from pkg.core import _render\n\ndef test():\n    _render(1, 2, 3, 4, 5, 6)\n"}
    f = Counter()
    cands = B2.candidates_repository("demo", sources, set(), f)
    assert [(c["file"], c["target"]) for c in cands] == [("pkg/core.py", "_render")]
    c = cands[0]
    assert c["smelly_entities"] == ["_render"] and c["set"] == "repository" and c["mode"] == "repository"
    sites = {(s["file"], s["entity"]) for s in c["call_sites"]}
    assert ("pkg/views.py", "show") in sites and ("pkg/core.py", "public_render") in sites
    assert all(s["file_sha256"] == hashlib.sha256(sources[s["file"]].encode()).hexdigest() for s in c["call_sites"])
    assert f["dropped: public entity (the public API must not change)"] == 1      # public_render's own smell


def test_repository_rule_drops_dev_targets_and_uneditable_call_sites():
    sources = {"pkg/__init__.py": "", "pkg/core.py": PRIVATE, "pkg/views.py": CALLER}
    f = Counter()
    assert B2.candidates_repository("demo", sources, {("demo", "pkg/core.py", "_render")}, f) == []
    assert f["dropped: dev-set target"] == 1
    f2 = Counter()
    assert B2.candidates_repository("demo", {**sources, "pkg/defaults.py": MODULE_LEVEL}, set(), f2) == []
    assert f2["dropped: call site not editable (module level or entity > 150 lines)"] == 1
    f3 = Counter()
    assert B2.candidates_repository("demo", {"pkg/__init__.py": "", "pkg/core.py": PRIVATE}, set(), f3) == []
    assert f3["dropped: no call site in another file"] == 1


def test_test_files_are_not_targets():
    assert B2.is_test_file("tests/test_x.py") and B2.is_test_file("pkg/x_test.py")
    assert B2.is_test_file("django/test/client.py") and not B2.is_test_file("django/db/models.py")


def _candidate():
    sources = {"pkg/__init__.py": "", "pkg/core.py": PRIVATE, "pkg/views.py": CALLER}
    return B2.candidates_repository("demo", sources, set(), Counter())[0]


@pytest.mark.parametrize("neutral,breaking,kept,why", [
    ("pass", "regression", True, ""),
    ("pass", "pass", False, "oracle misses the breaking variant (pass)"),
    ("regression", "regression", False, "oracle fails the neutral rewrite (regression)"),
])
def test_oracle_validation(monkeypatch, tmp_path, neutral, breaking, kept, why):
    from src.api.scoping import choose_scope
    scope = choose_scope(PRIVATE, [], "entity", [1])
    monkeypatch.setattr(AC, "analyse_target", lambda api, root, rel, target: (PRIVATE, scope, ["f"], "", ["Long Parameter List @ _render"]))
    monkeypatch.setattr(AC, "repo_commit", lambda repo: "abc")

    async def boundary(llm, root, rel, code, **kw):
        assert [c["entity"] for c in kw["callers"]] == ["public_render", "show"]
        return ch.Suite(rel=rel, target=kw["target"], kind="boundary", start=1, end=2, source_hash="h",
                        import_name="pkg.core", proposed=3, cases=[{}] * 3, recorded=[{}] * 3, coverage=0.9,
                        usable=True, boundary=["public_render", "show"]), True

    monkeypatch.setattr(ch, "get_or_create_boundary_suite", boundary)
    verdicts = {"n": neutral, "b": breaking}
    monkeypatch.setattr(B2, "oracle_verdict", lambda case, code, variant, root, rid: verdicts[rid[-1]])
    case, reason = asyncio.run(B2.check_repository(None, _candidate(), llm=object(), lock=asyncio.Lock()))
    assert (case is not None) == kept and reason == why
    if kept:
        assert case["oracle"]["boundary"] and case["oracle"]["strength"] == {"neutral": "pass", "breaking": "regression"}
        assert case["target_smells"] == ["Long Parameter List @ _render"] and len(case["id"]) == 12


def test_frozen_call_sites_reach_the_task(monkeypatch):
    from src.api.scoping import choose_scope
    sources = {"pkg/__init__.py": "", "pkg/core.py": PRIVATE, "pkg/views.py": CALLER}
    scope = choose_scope(PRIVATE, [], "entity", [1])
    monkeypatch.setattr(AC, "analyse_target", lambda api, root, rel, target: (PRIVATE, scope, ["f"], "", []))
    c = _candidate()
    case = {**c, "id": "x", "findings": ["f"], "source_sha256": hashlib.sha256(PRIVATE.encode()).hexdigest()}
    task, _ = AC.build_case_task(None, case, sources)
    assert task.mode == "repository" and [s.entity for s in task.call_sites] == ["public_render", "show"]
    with pytest.raises(ValueError, match="call-site file pkg/views.py changed"):
        AC.build_case_task(None, case, {**sources, "pkg/views.py": CALLER + "\n# edited\n"})


def _cands(n):
    return [{"file": f"f{i}.py", "target": f"t{i}", "repository": "demo", "size_bucket": "small", "set": "entity"}
            for i in range(n)]


@pytest.mark.parametrize("concurrency", [1, 3, 12])
def test_select_is_the_same_at_any_concurrency(monkeypatch, concurrency):
    monkeypatch.setattr(AC, "stratified_order", lambda cands, seed: list(cands))

    async def check(api, c, *, llm, lock):
        i = int(c["target"][1:])
        await asyncio.sleep(0.02 if i % 4 == 0 else 0.001)          # uneven durations finish out of order
        return ({**c, "id": c["target"]}, "") if i % 3 == 0 else (None, "no target smell")

    kept, f = asyncio.run(B2.select("entity", _cands(40), 5, check, None, None, concurrency))
    assert [k["id"] for k in kept] == ["t0", "t3", "t6", "t9", "t12"]
    assert f["drawn"] == 13 and f["dropped"] == {"no target smell": 8} and f["kept"] == 5


def test_a_slow_check_does_not_idle_the_others(monkeypatch):
    monkeypatch.setattr(AC, "stratified_order", lambda cands, seed: list(cands))
    started = []

    async def check(api, c, *, llm, lock):
        started.append(c["target"])
        await asyncio.sleep(0.5 if c["target"] == "t0" else 0.01)
        return None, "dropped"

    async def go():
        task = asyncio.create_task(B2.select("entity", _cands(30), None, check, None, None, 3))
        await asyncio.sleep(0.25)                  # t0 still running: the window must have moved on
        n = len(started)
        await task
        return n

    assert asyncio.run(go()) > 3


def test_a_model_outage_stops_the_build_instead_of_dropping(monkeypatch):
    monkeypatch.setattr(AC, "stratified_order", lambda cands, seed: list(cands))

    async def check(api, c, *, llm, lock):
        if c["target"] == "t2":
            return None, "characterization failed: LLMError: LLM server unreachable at http://127.0.0.1:8001/v1"
        return None, "characterization failed: LLMError: characterizer answer did not match CharacterizationCases"

    with pytest.raises(SystemExit, match="stopped at f2.py::t2"):
        asyncio.run(B2.select("entity", _cands(10), None, check, None, None, 4))
