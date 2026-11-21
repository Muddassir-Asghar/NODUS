import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from conftest import SAMPLE
from src.api import main_api
from src.api.ollama_client import MAX_CTX, MIN_CTX, plan_generation


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "main.py").write_text("x = 1\n")
    monkeypatch.setattr(main_api, "PROJECT_ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize("bad", ["../etc/passwd.py", "/etc/x.py", "C:/x.py", "samples/../../x.py",
                                 "samples/x.txt", "", "samples/a\x00.py"])
def test_sandbox_rejects(sandbox, bad):
    with pytest.raises(HTTPException) as e:
        main_api.resolve_workspace_path(bad)
    assert e.value.status_code == 400


def test_sandbox_maps_display_paths(sandbox):
    target, rel, root = main_api.resolve_workspace_path("src/main.py")
    assert rel == "samples/main.py" and root == "samples" and target == sandbox / "samples" / "main.py"
    _, rel2, _ = main_api.resolve_workspace_path("samples\\sub\\m.py")
    assert rel2 == "samples/sub/m.py"


def test_write_validates_backs_up_and_reverts(sandbox):
    with pytest.raises(HTTPException) as e:
        main_api.execute_file_write("samples/main.py", "def broken(:\n")
    assert e.value.status_code == 422
    assert (sandbox / "samples" / "main.py").read_text() == "x = 1\n"

    main_api.execute_file_write("samples/main.py", "x = 2\n")
    main_api.execute_file_write("samples/main.py", "x = 3\n")
    assert (sandbox / "samples - Copy" / "main.py").read_text() == "x = 1\n"   # pristine original kept
    main_api._revert("samples/main.py", None)
    assert (sandbox / "samples" / "main.py").read_text() == "x = 1\n"
    assert not list((sandbox / "samples").glob(".nodus_*"))                  # no temp files left


def test_extract_code():
    resp = "Intro\n```python\nx = 1\n```\nmid\n```python\nclass A:\n    pass\n```\n- note"
    code, _, expl = main_api.extract_refactored_code_and_explanation(resp)
    assert code.startswith("class A") and "note" in expl
    assert main_api.extract_refactored_code_and_explanation("no code here, sorry")[0] == ""
    assert main_api.extract_refactored_code_and_explanation("y = 2\n")[0] == "y = 2"


def test_public_api_warning():
    assert main_api.public_api_warnings("def a(): pass\nclass B: pass", "class B: pass")
    assert not main_api.public_api_warnings("def a(): pass", "def a(): return 1")


def test_plan_generation():
    ctx, pred, est = plan_generation("x" * 100, "sys", "y = 1")
    assert ctx == MIN_CTX and pred >= 1024
    ctx2, _, _ = plan_generation("x" * 30_000, "sys", "y = 1\n" * 500)
    assert MIN_CTX < ctx2 <= MAX_CTX


@pytest.fixture()
def client():
    return TestClient(main_api.app)      # no lifespan: no checkpoint -> heuristic detector


def test_analyze_heuristic_is_labelled(client):
    r = client.post("/analyze-and-refactor", json={"source_code": SAMPLE, "file_name": "s.py"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["detector"] == "heuristic" and body["total_nodes"] > 50
    assert body["compressed_graph_nodes"] and "summary:" in body["compressed_graph_context"]
    assert any("heuristic" in w for w in body["warnings"])


def test_analyze_rejects_invalid_python(client):
    r = client.post("/analyze-and-refactor", json={"source_code": "def x(:\n", "file_name": "s.py"})
    assert r.status_code == 422


def test_foreign_origin_blocked(client):
    r = client.post("/apply-refactor", json={"file_path": "samples/main.py", "source_code": "x=1"},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_traversal_over_http(client):
    r = client.post("/apply-refactor", json={"file_path": "../../x.py", "source_code": "x = 1\n"})
    assert r.status_code == 400
