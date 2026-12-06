"""Docker sandbox (src/sandbox/docker_runner.py). Skipped when Docker is not available.

The first run builds nodus-sandbox:3.13-1 (needs the network once); later runs reuse it."""

import io
import json
import subprocess
import tarfile
import uuid
from pathlib import Path

import pytest

from src.sandbox import docker_runner as dr

pytestmark = pytest.mark.skipif(not dr.docker_available(), reason="Docker is not available")

MOD = "def add(a, b):\n    return a + b\n"
TEST = "from pkg.mod import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


@pytest.fixture()
def sandbox_dir(tmp_path, monkeypatch):
    d = tmp_path / "sandbox"
    monkeypatch.setenv("NODUS_SANDBOX_DIR", str(d))
    monkeypatch.setenv("NODUS_SANDBOX", "docker")
    return d


def make_project(root: Path, mod: str = MOD, test: str = TEST, extra=None) -> Path:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "mod.py").write_text(mod)
    (root / "tests").mkdir()
    (root / "tests" / "test_mod.py").write_text(test)
    for rel, text in (extra or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


SPEC = dr.TestSpec(pytest_args=["-q", "tests"], source_root=".", per_test_timeout=20)


def leftovers(rid: str, sandbox: Path):
    ps = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=nodus-{rid}"], capture_output=True, text=True)
    runs = sandbox / "runs"
    dirs = [d.name for d in runs.iterdir() if d.name.startswith(rid)] if runs.exists() else []
    return ps.stdout.split(), dirs


def run_py(sandbox: Path, code: str, timeout=60):
    """Run a Python snippet in the hardened container against an empty workspace."""
    proj = sandbox.parent / f"empty-{uuid.uuid4().hex[:6]}"
    proj.mkdir()
    (proj / "x.txt").write_text("x")
    clean, _ = dr.clean_copy(proj)
    rid = uuid.uuid4().hex[:12]
    run = dr.make_run_dir(clean, rid, {})
    try:
        return dr.run_container(dr.ensure_base_image(), run, ["python", "-c", code], name=f"nodus-{rid}",
                                timeout=timeout), rid
    finally:
        import shutil
        shutil.rmtree(run, ignore_errors=True)


def test_no_network(sandbox_dir):
    code = ("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    print('CONNECTED')\n"
            "except OSError as e:\n    print('BLOCKED', type(e).__name__)\n")
    res, _ = run_py(sandbox_dir, code)
    assert res.returncode == 0 and "BLOCKED" in res.output and "CONNECTED" not in res.output


def test_filesystem_is_read_only_except_tmp(sandbox_dir):
    code = ("import json\nout = {}\nfor p in ('/workspace/new.txt', '/new.txt', '/tmp/new.txt'):\n"
            "    try:\n        open(p, 'w').write('x'); out[p] = 'ok'\n"
            "    except OSError as e:\n        out[p] = type(e).__name__\nprint(json.dumps(out))\n")
    res, _ = run_py(sandbox_dir, code)
    out = json.loads(res.output.strip().splitlines()[-1])
    assert out["/workspace/new.txt"] != "ok" and out["/new.txt"] != "ok" and out["/tmp/new.txt"] == "ok"


def test_runs_as_unprivileged_user(sandbox_dir):
    res, _ = run_py(sandbox_dir, "import os; print(os.getuid(), os.getgid())")
    assert res.output.split()[-2:] == ["10001", "10001"]


def test_timeout_kills_and_cleans_up(sandbox_dir):
    res, rid = run_py(sandbox_dir, "while True: pass", timeout=5)
    assert res.timed_out and res.returncode is None
    assert leftovers(rid, sandbox_dir) == ([], [])


def test_pass_regression_and_cleanup(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p1")
    rid = uuid.uuid4().hex[:12]
    ok = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD.replace("a + b", "b + a"), SPEC, request_id=rid)
    assert ok.verdict == "pass" and ok.sandbox == "docker" and ok.returncode_before == 0 and ok.output_tail == ""
    bad = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD.replace("a + b", "a - b"), SPEC, request_id=rid,
                               attempt=2)
    assert bad.verdict == "regression" and bad.returncode_after not in (0, None)
    assert "assert" in bad.output_tail and len(bad.output_tail) <= 1500
    assert leftovers(rid, sandbox_dir) == ([], [])


def test_a_failing_patch_run_is_confirmed_once(sandbox_dir, tmp_path, monkeypatch):
    """A flaky failure (fails once, passes on the rerun) is a pass; a real one fails twice."""
    proj = make_project(tmp_path / "p_flaky")
    real, names = dr.run_container, []

    def flaky_once(image, run_dir, argv, *, name, **kw):
        names.append(name)
        if name.endswith("-patch"):              # the first patched run fails, as a flaky test would
            return dr.ContainerResult(1, "FAILED tests/test_mod.py::test_add - ConnectionResetError", False, 10.0)
        return real(image, run_dir, argv, name=name, **kw)

    monkeypatch.setattr(dr, "run_container", flaky_once)
    neutral = MOD.replace("a + b", "b + a")
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, neutral, SPEC, request_id=uuid.uuid4().hex[:12])
    # (the original's result may already be cached from another test)
    assert r.verdict == "pass" and [n.rsplit("-", 1)[-1] for n in names if not n.endswith("orig")] == ["patch", "patch2"]
    names.clear()
    bad = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD.replace("a + b", "a - b"), SPEC,
                               request_id=uuid.uuid4().hex[:12])
    assert bad.verdict == "regression" and [n.rsplit("-", 1)[-1] for n in names] == ["patch", "patch2"]
    monkeypatch.setattr(dr, "CONFIRM_REGRESSIONS", False)
    names.clear()
    once = dr.run_project_tests(proj, "pkg/mod.py", MOD, neutral, SPEC, request_id=uuid.uuid4().hex[:12])
    assert once.verdict == "regression" and len(names) == 1      # original cached, no rerun


def test_timeout_in_suite_is_error(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p2")
    rid = uuid.uuid4().hex[:12]
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, "while True:\n    pass\n", SPEC, request_id=rid, timeout=8)
    assert r.verdict == "error" and r.timed_out
    assert leftovers(rid, sandbox_dir) == ([], [])


def test_clean_copy_unchanged_by_patched_run(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p3")
    clean, digest = dr.clean_copy(proj)
    before = {str(p.relative_to(clean)): p.read_bytes() for p in clean.rglob("*") if p.is_file()}
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD.replace("a + b", "(a + b) * 1"), SPEC)
    assert r.verdict == "pass"
    after = {str(p.relative_to(clean)): p.read_bytes() for p in clean.rglob("*") if p.is_file()}
    assert after == before and dr.content_hash(clean) == digest


def test_original_failing_is_inconclusive(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p4", test=TEST.replace("== 5", "== 6"))
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD, SPEC)
    assert r.verdict == "inconclusive" and r.returncode_before not in (0, None)


def _sdist(dst: Path, name="nodus_nowheel_pkg", version="1.0"):
    """A source-only distribution: with --only-binary=:all: pip must refuse it."""
    dst.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname, text in {f"{name}-{version}/setup.py": "from setuptools import setup\nsetup()\n",
                            f"{name}-{version}/PKG-INFO": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"}.items():
            data = text.encode()
            info = tarfile.TarInfo(fname)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    (dst / f"{name}-{version}.tar.gz").write_bytes(buf.getvalue())
    return dst


def test_dependency_without_wheel_is_inconclusive(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p5", extra={"requirements.txt": "nodus-nowheel-pkg==1.0\n"})
    wheelhouse = _sdist(tmp_path / "wheelhouse")
    dep = dr.ensure_dependency_image(proj, wheelhouse=wheelhouse)
    assert not dep.ok and "ERROR" in dep.error and "nodus" in dep.error.lower()
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD, SPEC, wheelhouse=wheelhouse)
    assert r.verdict == "inconclusive" and "dependency image build failed" in r.output_tail


def test_compiled_project_rejected(sandbox_dir, tmp_path):
    proj = make_project(tmp_path / "p6", extra={"pkg/_speedups.c": "int x;\n"})
    r = dr.run_project_tests(proj, "pkg/mod.py", MOD, MOD, SPEC)
    assert r.verdict == "error" and "pure-Python" in r.output_tail


def test_unsandboxed_fallback_policy(sandbox_dir, tmp_path, monkeypatch):
    proj = make_project(tmp_path / "p7")
    spec = dr.TestSpec.from_command("python -m pytest -q tests")
    monkeypatch.setenv("NODUS_SANDBOX", "none")
    monkeypatch.delenv("NODUS_ALLOW_UNSANDBOXED", raising=False)
    r = dr.run_behaviour_tests(proj, "pkg/mod.py", MOD, MOD, spec, trusted=True)
    assert r.verdict == "error" and "NODUS_ALLOW_UNSANDBOXED" in r.output_tail
    monkeypatch.setenv("NODUS_ALLOW_UNSANDBOXED", "1")
    r = dr.run_behaviour_tests(proj, "pkg/mod.py", MOD, MOD, spec, trusted=False)
    assert r.verdict == "error" and "never runs unsandboxed" in r.output_tail


def test_spec_from_command():
    s = dr.TestSpec.from_command("env PYTHONPATH=src /usr/bin/python3 -m pytest -q -x -p no:cacheprovider "
                                 "tests/test_utils.py tests/test_hooks.py")
    assert s.source_root == "src" and s.pytest_args == ["-q", "-x", "tests/test_utils.py", "tests/test_hooks.py"]
    assert s.container_argv()[-3:] == ["no:cacheprovider", "--basetemp=/tmp/pytest", "--timeout=60"]
    with pytest.raises(ValueError):
        dr.TestSpec.from_command("make test")


def test_repository_mode_patch_changes_target_and_caller_together(sandbox_dir, tmp_path):
    """R1 in the real sandbox: a private signature change passes only when the caller in the other
    file is patched in the same run, and the original run never sees the patched caller."""
    core = "def _render(a, b, c):\n    return f'{a}-{b}-{c}'\n"
    views = "from pkg.mod import _render\n\n\ndef show(x):\n    return _render(x[0], x[1], x[2])\n"
    test = "from pkg.views import show\n\n\ndef test_show():\n    assert show((1, 2, 3)) == '1-2-3'\n"
    proj = make_project(tmp_path / "repo", mod=core, test=test, extra={"pkg/views.py": views})
    new_core = "def _render(parts):\n    return '-'.join(str(p) for p in parts)\n"
    new_views = "from pkg.mod import _render\n\n\ndef show(x):\n    return _render(x)\n"
    rid = uuid.uuid4().hex[:12]
    alone = dr.run_project_tests(proj, "pkg/mod.py", core, new_core, SPEC, request_id=rid)
    assert alone.returncode_before == 0 and alone.verdict == "regression"        # caller left broken
    both = dr.run_project_tests(proj, "pkg/mod.py", core, new_core, SPEC, request_id=rid, attempt=2,
                                patched_files={"pkg/views.py": new_views})
    assert both.verdict == "pass" and both.returncode_before == 0
    assert (proj / "pkg" / "views.py").read_text() == views                       # the project is untouched
    assert leftovers(rid, sandbox_dir)[0] == []


def test_run_key_keeps_requests_apart():
    """2026-12-05: cutting the request id to 24 characters gave M-v2 and M-v2-same of one case the same
    run directory, and concurrent runs deleted each other's files."""
    ids = [f"bench-60ddce9b8b9a-{c}-0-{u}" for c in ("M-v2", "M-v2-same", "M-v2-K1", "M-v2-nodiag")
           for u in ("a1b2c3", "d4e5f6")]
    keys = [dr.run_key(i) for i in ids]
    assert len(set(keys)) == len(ids)
    assert all(k.startswith("bench-60ddce9b8b9a") and len(k) <= 33 for k in keys)
    assert dr.run_key("x") == dr.run_key("x")                 # deterministic for one request
