"""Characterization tests (src/sandbox/characterize.py) with a fake Characterizer. Needs Docker."""

import ast
import asyncio
import json

import pytest

from src.agents.llm_client import Completion
from src.agents.schemas import CharacterizationCase, CharacterizationCases
from src.sandbox import characterize as ch
from src.sandbox import docker_runner as dr

pytestmark = pytest.mark.skipif(not dr.docker_available(), reason="Docker is not available")

CALC = '''class Counter:
    def __init__(self, start=0):
        self.n = start

    def bump(self, k):
        self.n += k
        return self.n


def names(xs):
    return list(set(xs))


def classify(x):
    if x > 0:
        return "pos"
    a = 1
    b = 2
    c = a + b
    d = c * 2
    e = d - 1
    return "neg" if e else "zero"
'''
SPEC = dr.TestSpec(pytest_args=[], source_root=".")
REL = "pkg/calc.py"


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("NODUS_SANDBOX_DIR", str(tmp_path / "sandbox"))
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "calc.py").write_text(CALC)
    ch._suites.clear()
    return root


def span(code, name):
    n = next(x for x in ast.parse(code).body if getattr(x, "name", None) == name)
    return n.lineno, n.end_lineno, "class" if isinstance(n, ast.ClassDef) else "function"


def case(setup, call, observe=()):
    return CharacterizationCase(setup=setup, call=call, observe=list(observe))


def record(root, target, cases, code=CALC):
    s, e, kind = span(code, target)
    return ch.record_suite(root, REL, code, target=target, kind=kind, start=s, end=e, cases=cases, spec=SPEC,
                           import_name="pkg.calc")


COUNTER_CASES = [case("from pkg.calc import Counter\nc = Counter(1)", "c.bump(2)", ["c"]),
                 case("from pkg.calc import Counter\nc = Counter()", "c.bump(-5)", ["c"]),
                 case("from pkg.calc import Counter\nc = Counter(10)", "c.bump(0)", ["c"]),
                 case("from pkg.calc import Counter\nc = Counter('a')", "c.bump(1)", ["c"])]   # raises TypeError


def test_self_mutation_is_a_regression_and_pure_refactor_passes(project):
    suite = record(project, "Counter", COUNTER_CASES)
    assert suite.usable and len(suite.cases) == 4 and suite.coverage == 1.0, suite.reason
    # same return values, different object state: only the snapshot of `self` (c) catches it
    sneaky = CALC.replace("        self.n += k\n        return self.n",
                          "        self.n += k + 1\n        return self.n - 1")
    bad = ch.compare(project, REL, sneaky, suite, SPEC)
    assert bad.verdict == "regression" and bad.kind == "characterization" and bad.cases == 4
    assert "observed" in bad.output_tail and bad.output_tail.count("case ") <= 3
    pure = CALC.replace("        self.n += k\n        return self.n",
                        "        self.n = self.n + k\n        return self.n")
    ok = ch.compare(project, REL, pure, suite, SPEC)
    assert ok.verdict == "pass" and ok.target_line_coverage == 1.0 and ok.output_tail == ""


def test_hash_order_dependent_case_dropped(project):
    words = json.dumps([f"word{i}" for i in range(40)])
    cases = [case("from pkg.calc import names", f"names({words})"),
             case("from pkg.calc import names", "names([])"),
             case("from pkg.calc import names", "names(['a'])"),
             case("from pkg.calc import names", "names(['a', 'a'])")]
    suite = record(project, "names", cases)
    assert len(suite.cases) == 3 and len(suite.dropped) == 1
    assert "hash order" in suite.dropped[0]["reason"] and "word0" in suite.dropped[0]["case"]["call"]


def test_too_few_cases_or_low_coverage_is_not_checked(project):
    few = record(project, "Counter", COUNTER_CASES[:2])
    assert not few.usable and "2 stable case(s)" in few.reason
    assert ch.compare(project, REL, CALC, few, SPEC) is None                 # -> behaviour not_checked
    low = record(project, "classify", [case("from pkg.calc import classify", f"classify({x})") for x in (1, 2, 3)])
    assert len(low.cases) == 3 and low.coverage < 0.5 and not low.usable
    assert ch.compare(project, REL, CALC, low, SPEC) is None


def test_broken_setup_and_unsnapshotable_dropped(project):
    cases = COUNTER_CASES[:3] + [case("from pkg.calc import Nope", "Nope()"),
                                 case("import io\nfrom pkg.calc import Counter\nc = Counter(io.StringIO())", "c.n")]
    suite = record(project, "Counter", cases)
    reasons = " ".join(d["reason"] for d in suite.dropped)
    assert len(suite.cases) == 3 and "setup" in reasons and "snapshot" in reasons


class FakeCharacterizer:
    def __init__(self, cases):
        self.cases, self.calls = cases, 0

    async def complete(self, messages, *, role, temperature, max_tokens, seed, json_schema=None, top_p=1.0):
        self.calls += 1
        assert role == "characterizer" and temperature == 0.0 and json_schema is CharacterizationCases
        assert "pkg.calc" in messages[1]["content"]
        return Completion(text="{}", role=role, model="fake", prompt_tokens=10, completion_tokens=5,
                          cached_prompt_tokens=None, reasoning_tokens=0, estimated=False, latency_ms=1.0,
                          finish_reason="stop", sampling={}, parsed=CharacterizationCases(cases=self.cases))


def test_suite_generated_once_and_reused(project):
    fake = FakeCharacterizer(COUNTER_CASES)
    s, e, kind = span(CALC, "Counter")
    kw = dict(target="Counter", kind=kind, start=s, end=e, target_source="...", outline="", spec=SPEC)
    suite1, created1 = asyncio.run(ch.get_or_create_suite(fake, project, REL, CALC, **kw))
    suite2, created2 = asyncio.run(ch.get_or_create_suite(fake, project, REL, CALC, **kw))
    assert created1 and not created2 and fake.calls == 1 and suite1 is suite2
    ch._suites.clear()                                                       # from disk, not memory
    suite3, created3 = asyncio.run(ch.get_or_create_suite(fake, project, REL, CALC, **kw))
    assert not created3 and fake.calls == 1 and suite3.recorded == suite1.recorded
    patch_a = CALC.replace("self.n += k", "self.n = self.n + k")
    patch_b = CALC.replace("self.n += k", "self.n -= -k")      # differs for Counter('a'): another TypeError
    assert ch.compare(project, REL, patch_a, suite1, SPEC).verdict == "pass"
    assert ch.compare(project, REL, patch_b, suite1, SPEC).verdict == "regression"
    assert fake.calls == 1


def test_module_import_name():
    assert ch.module_import_name("src/requests/utils.py", "src") == "requests.utils"
    assert ch.module_import_name("pkg/__init__.py") == "pkg"
    assert ch.module_import_name("snippet.py") == "snippet"


class FakeBoundary:
    def __init__(self, cases):
        self.cases = cases

    async def complete(self, messages, *, role, temperature, max_tokens, seed, json_schema=None, top_p=1.0):
        assert role == "characterizer" and json_schema is CharacterizationCases
        assert "pkg.views" in messages[1]["content"] and "show" in messages[1]["content"]
        return Completion(text="{}", role=role, model="fake", prompt_tokens=10, completion_tokens=5,
                          cached_prompt_tokens=None, reasoning_tokens=0, estimated=False, latency_ms=1.0,
                          finish_reason="stop", sampling={}, parsed=CharacterizationCases(cases=self.cases))


def test_boundary_suite_checks_a_signature_change_through_the_callers(project):
    """R1 in the real sandbox: the suite calls only the caller; a private signature change passes
    when the caller is patched alongside it and fails when the caller is left behind or behaviour moves."""
    fmt = "def _fmt(a, b, c):\n    if a < 0:\n        return 'neg'\n    return f'{a}:{b}:{c}'\n"
    views = "from pkg.calc import _fmt\n\n\ndef show(x):\n    return _fmt(x[0], x[1], x[2])\n"
    (project / "pkg" / "calc.py").write_text(fmt)
    (project / "pkg" / "views.py").write_text(views)
    via = "from pkg.views import show"
    cases = [case(via, "show((1, 2, 3))"), case(via, "show((-1, 0, 0))"), case(via, "show((0, 'a', None))"),
             case("from pkg.calc import _fmt", "_fmt(1, 2, 3)")]                        # direct: dropped
    s, e, _ = span(fmt, "_fmt")
    callers = [{"entity": "show", "import": "pkg.views", "source": views}]
    suite, created = asyncio.run(ch.get_or_create_boundary_suite(
        FakeBoundary(cases), project, REL, fmt, target="_fmt", start=s, end=e, target_source=fmt,
        callers=callers, spec=SPEC))
    assert created and suite.usable and suite.boundary == ["show"] and suite.proposed == 4, suite.reason
    assert len(suite.cases) == 3 and suite.coverage == 1.0
    assert "calls the target directly" in suite.dropped[0]["reason"]
    new_fmt = "def _fmt(parts):\n    a, b, c = parts\n    if a < 0:\n        return 'neg'\n    return f'{a}:{b}:{c}'\n"
    new_views = "from pkg.calc import _fmt\n\n\ndef show(x):\n    return _fmt(tuple(x))\n"
    ok = ch.compare(project, REL, new_fmt, suite, SPEC, files={"pkg/views.py": new_views})
    assert ok.verdict == "pass" and "boundary" in ok.command
    assert ch.compare(project, REL, new_fmt, suite, SPEC).verdict == "regression"            # caller left behind
    moved = new_fmt.replace("'neg'", "'negative'")
    assert ch.compare(project, REL, moved, suite, SPEC, files={"pkg/views.py": new_views}).verdict == "regression"
    assert (project / "pkg" / "views.py").read_text() == views
