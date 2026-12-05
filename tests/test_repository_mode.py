"""Repository mode (instructions_agents_v2.md §4, R1): labelled multi-entity patches, the repository
interface rule, the strict caller check on the patched repository, multi-file behaviour runs and
boundary characterization. No model and no Docker needed."""

import asyncio


from src.agents import graph_summary as hcgs
from src.agents import prompts
from src.agents.orchestrator import RefactoringOrchestrator, TaskInput
from src.agents.schemas import BehaviourRun, CharacterizationCase
from src.api import repo_patch as rp
from src.api import verification as ver
from src.api.scoping import choose_scope
from src.sandbox import characterize as ch
from src.sandbox import docker_runner as dr
from tests.test_orchestrator import FENCE, FakeLLM, user

CORE = '''"""Connections."""
import os


def _build(host, port, user, password, timeout, retries):
    """The connection string."""
    return f"{user}:{password}@{host}:{port}/{timeout}/{retries}"


def connect(cfg):
    return _build(cfg.host, cfg.port, cfg.user, cfg.password, cfg.timeout, cfg.retries)
'''
CLIENT = '''from pkg.core import _build


class Client:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.user, self.password, self.timeout, self.retries = "u", "p", 5, 1

    def url(self):
        return _build(self.host, self.port, self.user, self.password, self.timeout, self.retries)
'''
SOURCES = {"pkg/__init__.py": "", "pkg/core.py": CORE, "pkg/client.py": CLIENT}

NEW_BUILD = 'def _build(cfg):\n    """The connection string."""\n    return f"{cfg.user}:{cfg.password}@{cfg.host}:{cfg.port}/{cfg.timeout}/{cfg.retries}"\n'
NEW_CONNECT = "def connect(cfg):\n    return _build(cfg)\n"
NEW_URL = "def url(self):\n    return _build(self)\n"


def lb(file, entity, code):
    return f"{FENCE}python\n# file: {file}\n# entity: {entity}\n{code}{FENCE}\n"


GOOD_ANSWER = (lb("pkg/core.py", "_build", NEW_BUILD) + lb("pkg/core.py", "connect", NEW_CONNECT)
               + lb("pkg/client.py", "Client.url", NEW_URL) + "- one parameter object")
PARTIAL_ANSWER = lb("pkg/core.py", "_build", NEW_BUILD) + lb("pkg/core.py", "connect", NEW_CONNECT)


# ------------------------------------------------------------------------------------------
# blocks and splicing
def test_parse_blocks_labels_default_and_errors():
    p = rp.parse_blocks(GOOD_ANSWER)
    assert [(b.file, b.entity) for b in p.blocks] == [("pkg/core.py", "_build"), ("pkg/core.py", "connect"),
                                                       ("pkg/client.py", "Client.url")]
    assert p.blocks[0].code.startswith("def _build(cfg):") and p.explanation == "- one parameter object"
    one = rp.parse_blocks(f"{FENCE}python\n{NEW_BUILD}{FENCE}", default=("pkg/core.py", "_build"))
    assert [(b.file, b.entity) for b in one.blocks] == [("pkg/core.py", "_build")] and not one.errors
    two = rp.parse_blocks(f"{FENCE}python\n{NEW_BUILD}{FENCE}\n{FENCE}python\n{NEW_CONNECT}{FENCE}",
                          default=("pkg/core.py", "_build"))
    assert not two.blocks and len(two.errors) == 2


def test_splice_member_reindents_and_hoists_imports():
    snippet = "import json\n\ndef url(self):\n    return json.dumps(self.host)\n"
    out, notes = rp.splice_member(CLIENT, "Client.url", snippet)
    assert "    def url(self):\n        return json.dumps(self.host)" in out
    assert out.splitlines()[0:2] == ["from pkg.core import _build", "import json"]
    assert "def __init__(self, host, port):" in out and notes


def test_apply_blocks_only_edits_listed_entities():
    editable = {("pkg/core.py", "_build"), ("pkg/core.py", "connect"), ("pkg/client.py", "Client.url")}
    ap = rp.apply_blocks(SOURCES, rp.parse_blocks(GOOD_ANSWER).blocks, editable)
    assert not ap.errors and sorted(ap.files) == ["pkg/client.py", "pkg/core.py"]
    assert "return _build(self)" in ap.files["pkg/client.py"]
    bad = rp.apply_blocks(SOURCES, rp.parse_blocks(lb("pkg/client.py", "Client.__init__", "def __init__(self):\n"
                                                                                         "    pass\n")).blocks, editable)
    assert bad.errors and "not an entity of this task" in bad.errors[0] and not bad.files
    overlap = rp.apply_blocks(SOURCES, rp.parse_blocks(lb("pkg/client.py", "Client", "class Client:\n    pass\n")
                                                        + lb("pkg/client.py", "Client.url", NEW_URL)).blocks,
                              editable | {("pkg/client.py", "Client")})
    assert any("overlaps" in e for e in overlap.errors)


def test_private_convention():
    assert rp.is_private("pkg/core.py", "_build") and rp.is_private("pkg/_impl.py", "build")
    assert rp.is_private("pkg/core.py", "Client._send") and not rp.is_private("pkg/core.py", "Client.__init__")
    assert not rp.is_private("pkg/__init__.py", "connect")


def test_call_sites_in_the_module_and_other_files():
    sites, problems = rp.call_sites(SOURCES, "pkg/core.py", "_build", ["_build"])
    assert [(s.file, s.entity) for s in sites] == [("pkg/core.py", "connect"), ("pkg/client.py", "Client.url")]
    assert "def url(self):" in sites[1].source and not problems


# ------------------------------------------------------------------------------------------
# repository check
def _check(answer):
    editable = {("pkg/core.py", "_build"), ("pkg/core.py", "connect"), ("pkg/client.py", "Client.url")}
    ap = rp.apply_blocks(SOURCES, rp.parse_blocks(answer).blocks, editable)
    return ver.repository_check(SOURCES, ap.files, "pkg/core.py", "_build", ap.edited)


def test_repository_check_accepts_a_complete_caller_update():
    c = _check(GOOD_ANSWER)
    assert not c["breaks"] and not c["removed"] and not c["incompatible"] and not c["signature_changes"]
    assert c["smells"]["resolved"] == ["Long Parameter List @ _build"] and not c["smells"]["introduced"]


def test_repository_check_catches_a_caller_left_behind():
    c = _check(PARTIAL_ANSWER)
    assert len(c["breaks"]) == 1 and c["breaks"][0].startswith("pkg/client.py:")
    assert "no longer fit" in c["breaks"][0]


def test_repository_check_catches_an_in_module_caller_left_behind():
    c = _check(lb("pkg/core.py", "_build", NEW_BUILD) + lb("pkg/client.py", "Client.url", NEW_URL))
    assert any(b.startswith("pkg/core.py: call _build(cfg.host") for b in c["breaks"])


def test_repository_check_public_and_call_site_signatures():
    c = _check(lb("pkg/core.py", "connect", "def connect(cfg, extra):\n    return _build(cfg.host, cfg.port, "
                  "cfg.user, cfg.password, cfg.timeout, cfg.retries)\n"))
    assert c["incompatible"] and "connect" in c["incompatible"][0]
    assert c["signature_changes"] and "call-site entities keep their signatures" in c["signature_changes"][0]


def test_a_mismatch_that_existed_before_is_not_blamed_on_the_patch():
    broken = CLIENT + "\n\ndef old():\n    return _build(1, 2)\n"          # never bound
    sources = {**SOURCES, "pkg/client.py": broken}
    editable = {("pkg/core.py", "_build"), ("pkg/core.py", "connect"), ("pkg/client.py", "Client.url")}
    ap = rp.apply_blocks(sources, rp.parse_blocks(GOOD_ANSWER).blocks, editable)
    c = ver.repository_check(sources, ap.files, "pkg/core.py", "_build", ap.edited)
    # _build(1, 2) does not bind to the old signature either; only a NEW mismatch would count
    assert not c["breaks"]


# ------------------------------------------------------------------------------------------
# orchestrator
class RepoRunner:
    def __init__(self, verdicts=()):
        self.verdicts, self.files = list(verdicts), []

    async def prepare(self, task):
        return []

    async def check(self, original, patched, attempt, files=None):
        self.files.append(sorted(files or {}))
        v = self.verdicts.pop(0) if self.verdicts else "pass"
        return BehaviourRun(kind="characterization", sandbox="docker", command="boundary", returncode_before=0,
                            returncode_after=0 if v == "pass" else 1, timed_out=False, duration_ms=1.0, verdict=v)


def repo_task():
    lines = CORE.splitlines()
    scope = choose_scope(CORE, [], "entity", [lines.index("def _build(host, port, user, password, timeout, retries):") + 1])
    sites, _ = rp.call_sites(SOURCES, "pkg/core.py", "_build", ["_build"])
    summary = hcgs.build(SOURCES, "pkg/core.py", CORE, target="_build", target_src=scope.target,
                         outline=scope.outline, entity_text="", entity_nodes=0)
    return TaskInput(source=CORE, rel="pkg/core.py", scope=scope, findings=[], summary=summary, sources=SOURCES,
                     mode="repository", call_sites=sites)


def run_repo(llm, runner, **kw):
    return asyncio.run(RefactoringOrchestrator(llm).run(repo_task(), behaviour=runner, **kw))


def test_repository_mode_repairs_a_missed_caller_and_improves():
    llm = FakeLLM(programmer=[PARTIAL_ANSWER, GOOD_ANSWER])
    runner = RepoRunner()
    r = run_repo(llm, runner, max_attempts=3, stop_at="improved", explain_smells=True)
    a1, a2 = r.attempts
    assert not a1.verification.safe and any("call sites that no longer fit" in p for p in a1.verification.problems)
    assert a2.verification.improved and r.status == "improved" and r.mode == "repository"
    assert sorted(r.final_files) == ["pkg/client.py"] and "return _build(self)" in r.final_files["pkg/client.py"]
    assert a2.verification.files_changed == ["pkg/client.py", "pkg/core.py"]
    assert runner.files == [["pkg/client.py"]]                  # only the complete patch reached behaviour
    first = llm.of("programmer")[0]
    assert first["messages"][0]["content"] == prompts.SYSTEM_REPOSITORY
    assert "pkg/client.py :: Client.url" in user(first) and "# entity: <name>" in user(first)
    repair = user(llm.of("programmer")[1])
    assert "# file: pkg/core.py\n# entity: _build" in repair and "call sites that no longer fit" in repair


def test_repository_mode_rejects_edits_outside_the_task():
    ans = lb("pkg/client.py", "Client.__init__", "def __init__(self):\n    pass\n")
    r = run_repo(FakeLLM(programmer=[ans]), RepoRunner(), max_attempts=1)
    assert not r.attempts[0].verification.safe and "not an entity of this task" in r.attempts[0].error


def test_entity_mode_prompt_is_unchanged():
    t = prompts.Task(module="m.py", scope_mode="entity", target="f", kind="function", start=1, end=2,
                     target_source="def f():\n    pass", outline="", findings=[], measured_smells=[])
    assert prompts.system_for(t) == prompts.SYSTEM and prompts.CODE_RULES_ENTITY in prompts.task_block(t)
    assert "Call sites" not in prompts.task_block(t)
    assert prompts.role_programmer(None) == prompts.role_programmer(None, repository=False)


# ------------------------------------------------------------------------------------------
# sandbox: patched files only in the patched runs; boundary characterization
def test_patched_files_reach_only_the_patched_runs(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(dr, "docker_available", lambda ttl=30.0: True)
    monkeypatch.setattr(dr, "check_pure_python", lambda root: None)
    monkeypatch.setattr(dr, "ensure_dependency_image", lambda *a, **k: dr.DependencyImage(tag="img", ok=True))
    monkeypatch.setattr(dr, "clean_copy", lambda root: (tmp_path, "d" * 64))
    monkeypatch.setattr(dr, "_cached_original", lambda key: None)
    monkeypatch.setattr(dr, "_store_original", lambda key, res: None)

    def make_run_dir(clean, run_id, replacements, writable=False):
        seen.append((run_id.rsplit("-", 1)[-1], sorted(replacements)))
        return tmp_path / run_id

    monkeypatch.setattr(dr, "make_run_dir", make_run_dir)
    monkeypatch.setattr(dr, "run_container", lambda *a, **k: dr.ContainerResult(0, "ok", False, 1.0))
    r = dr.run_project_tests(tmp_path, "pkg/core.py", CORE, "x", dr.TestSpec(pytest_args=["-q"]),
                             request_id="t", patched_files={"pkg/client.py": "y", "pkg/core.py": "ignored"})
    assert r.verdict == "pass"
    assert seen == [("orig", ["pkg/core.py"]), ("patch", ["pkg/client.py", "pkg/core.py"])]


def test_unsandboxed_runner_refuses_multi_file_patches(monkeypatch):
    monkeypatch.setenv("NODUS_SANDBOX", "none")
    monkeypatch.setenv("NODUS_ALLOW_UNSANDBOXED", "1")
    r = dr.run_behaviour_tests(None, "pkg/core.py", CORE, CORE, dr.TestSpec(pytest_args=[]), trusted=True,
                               patched_files={"pkg/client.py": "y"})
    assert r.verdict == "error" and "Docker sandbox" in r.output_tail


def test_boundary_cases_never_call_the_target(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "sandbox_dir", lambda: tmp_path)
    recorded = {}

    def record_suite(root, rel, code, *, target, kind, start, end, cases, spec, import_name, usage=None):
        recorded["cases"] = [c.call for c in cases]
        return ch.Suite(rel=rel, target=target, kind=kind, start=start, end=end, source_hash="h",
                        import_name=import_name, proposed=len(cases), cases=[c.model_dump() for c in cases],
                        recorded=[{} for _ in cases], usable=True)

    monkeypatch.setattr(ch, "record_suite", record_suite)
    llm = FakeLLM(characterizer=[{"cases": [
        {"setup": "from pkg.client import Client\nc = Client('h', 1)", "call": "c.url()", "observe": ["c"]},
        {"setup": "from pkg.core import _build", "call": "_build(1, 2, 3, 4, 5, 6)", "observe": []},
        {"setup": "import pkg.core as m", "call": "m._build(1, 2, 3, 4, 5, 6)", "observe": []}]}])
    callers = [{"entity": "Client.url", "import": "pkg.client", "source": "def url(self): ..."}]
    suite, created = asyncio.run(ch.get_or_create_boundary_suite(
        llm, tmp_path, "pkg/core.py", CORE, target="_build", start=5, end=7, target_source="def _build(...): ...",
        callers=callers, spec=dr.TestSpec(pytest_args=[])))
    assert created and recorded["cases"] == ["c.url()"] and suite.boundary == ["Client.url"]
    assert suite.proposed == 3 and sum("calls the target directly" in d["reason"] for d in suite.dropped) == 2
    prompt = user(llm.calls[0])
    assert "must NOT call it directly" in prompt and "Caller 1: Client.url (import path pkg.client)" in prompt
    again, created2 = asyncio.run(ch.get_or_create_boundary_suite(
        llm, tmp_path, "pkg/core.py", CORE, target="_build", start=5, end=7, target_source="",
        callers=callers, spec=dr.TestSpec(pytest_args=[])))
    assert not created2 and again.boundary == ["Client.url"]
    assert ch.calls_target_directly({"call": "x.y._build(1)"}, "_build")
    assert not ch.calls_target_directly({"call": "c.url()"}, "_build")
    assert CharacterizationCase(setup="", call="c.url()").call == "c.url()"
