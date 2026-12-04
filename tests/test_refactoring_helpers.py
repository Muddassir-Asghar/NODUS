"""Request helpers shared by /refactor-smell, /agents/refactor and the agent benchmark
(src/api/refactoring.py): test discovery for uploaded projects and the behaviour choice."""

from src.agents.behaviour import ProjectTests
from src.api import refactoring as rf
from src.api.scoping import choose_scope
from src.sandbox import docker_runner as dr

CODE = "def f(x):\n    return x + 1\n"


def _project(root, with_tests=True, src_layout=False):
    base = root / "src" if src_layout else root
    base.mkdir(parents=True, exist_ok=True)
    (base / "m.py").write_text(CODE, encoding="utf-8")
    if with_tests:
        (root / "tests").mkdir()
        (root / "tests" / "test_m.py").write_text("from m import f\n\ndef test_f():\n    assert f(1) == 2\n",
                                                  encoding="utf-8")
    return root


def test_discovered_tests(tmp_path):
    assert rf.discovered_tests(_project(tmp_path / "a", with_tests=False)) is None
    spec = rf.discovered_tests(_project(tmp_path / "b"))
    assert spec is not None and spec.pytest_args == ["-q"] and spec.source_root == "."
    assert rf.discovered_tests(_project(tmp_path / "c", src_layout=True)).source_root == "src"


def test_discovery_ignores_virtualenvs(tmp_path):
    root = _project(tmp_path / "p", with_tests=False)
    (root / "venv" / "lib").mkdir(parents=True)
    (root / "venv" / "lib" / "test_site.py").write_text("", encoding="utf-8")
    (root / ".tox").mkdir()
    (root / ".tox" / "test_x.py").write_text("", encoding="utf-8")
    assert rf.discovered_tests(root) is None


def test_uploaded_project_runs_its_own_tests_in_docker_only(tmp_path, monkeypatch):
    monkeypatch.delenv("NODUS_TEST_CMD", raising=False)
    root = _project(tmp_path / "p")
    where = rf.Where("m.py", {"m.py": CODE, "tests/test_m.py": ""}, root, trusted=False)
    scope = choose_scope(CODE, [], "file", [])

    monkeypatch.setattr(dr, "sandbox_mode", lambda: "docker")
    b = rf.make_behaviour("auto", where, CODE, scope, llm=None, rid="r", seed=0)
    assert isinstance(b, ProjectTests) and b.trusted is False and b.root == root

    # never unsandboxed, and a single uploaded file (no project) has no tests to discover
    monkeypatch.setattr(dr, "sandbox_mode", lambda: "none")
    assert rf.make_behaviour("auto", where, CODE, scope, llm=None, rid="r", seed=0) is None
    monkeypatch.setattr(dr, "sandbox_mode", lambda: "docker")
    single = rf.Where("m.py", None, None, trusted=False)
    assert rf.make_behaviour("auto", single, CODE, scope, llm=None, rid="r", seed=0) is None
    assert rf.make_behaviour("none", where, CODE, scope, llm=None, rid="r", seed=0) is None


def test_configured_command_wins_for_trusted_workspace(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    where = rf.Where("m.py", None, root, trusted=True, test_root=root, test_cmd="python -m pytest -q tests")
    b = rf.make_behaviour("tests", where, CODE, choose_scope(CODE, [], "file", []), llm=None, rid="r", seed=0)
    assert isinstance(b, ProjectTests) and b.trusted and b.spec.pytest_args == ["-q", "tests"]
