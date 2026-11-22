import ast

import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLE
from src.api import main_api
from src.api.ollama_client import ENTITY_SYSTEM_PROMPT, SYSTEM_PROMPT, OllamaClient
from src.api.scoping import MIN_FILE_LINES, choose_scope, module_outline, splice

FILLER = "\n\n".join(f"def filler_{i}(a, b):\n    c = a + b\n    c = c * {i}\n    return c" for i in range(40))
BIG = SAMPLE + "\n\n" + FILLER + "\n"


def _line(code, needle):
    return next(i for i, l in enumerate(code.splitlines(), 1) if needle in l)


def _finding(code, needle, kind="function"):
    return {"kind": kind, "line": _line(code, needle), "max_probability": 0.9}


def test_auto_scope_keeps_small_modules_whole():
    assert len(SAMPLE.splitlines()) < MIN_FILE_LINES
    sc = choose_scope(SAMPLE, [_finding(SAMPLE, "def helper")], "auto")
    assert sc.mode == "file" and "small module" in sc.reason


def test_entity_scope_targets_top_level_definition():
    sc = choose_scope(BIG, [_finding(BIG, 'user["adult"] = True')], "auto")   # inside a method
    assert sc.mode == "entity" and sc.name == "UserManager"                     # -> its top-level class
    assert sc.target.startswith("class UserManager") and "def save" in sc.target
    assert "TARGET CODE" in sc.outline and "def filler_3(a, b):" in sc.outline
    assert "c = c * 3" not in sc.outline                                         # bodies are elided
    assert "import os" in sc.outline


def test_scope_fallbacks():
    assert choose_scope(BIG, [], "auto").mode == "file"
    assert choose_scope(BIG, [{"kind": "module", "line": 1}], "auto").mode == "file"
    assert choose_scope("def f(:\n", [{"kind": "function", "line": 1}], "entity").mode == "file"
    assert choose_scope(BIG, [_finding(BIG, "def helper")], "file").mode == "file"
    with pytest.raises(ValueError):
        choose_scope(BIG, [], "bogus")
    # explicit focus lines beat the GNN ranking
    sc = choose_scope(BIG, [_finding(BIG, "def helper")], "entity", focus_lines=[_line(BIG, "def main")])
    assert sc.name == "main"


def test_splice_replaces_target_and_hoists_imports():
    sc = choose_scope(BIG, [_finding(BIG, "def helper")], "entity")
    new, notes = splice(BIG, sc, "import os\nfrom math import floor\n\n\ndef helper(x):\n    return floor((x + 1) * 2)\n")
    tree = ast.parse(new)
    names = [n.name for n in tree.body if hasattr(n, "name")]
    assert names.count("helper") == 1 and "UserManager" in names and "filler_39" in names
    assert "return floor((x + 1) * 2)" in new and "y = y * 2" not in new
    assert new.count("import os") == 1                                     # deduplicated
    assert _line(new, "from math import floor") < _line(new, "class UserManager")
    assert any("import" in n for n in notes)


def test_splice_accepts_whole_module_answers():
    sc = choose_scope(BIG, [_finding(BIG, "def helper")], "entity")
    new, notes = splice(BIG, sc, BIG.replace("y = y * 2", "y *= 2"))
    assert new.strip() == BIG.replace("y = y * 2", "y *= 2").strip() and notes


def test_splice_rejects_invalid_snippet():
    sc = choose_scope(BIG, [_finding(BIG, "def helper")], "entity")
    with pytest.raises(SyntaxError):
        splice(BIG, sc, "def helper(x:\n")


def test_entity_prompt_is_smaller_than_file_prompt():
    sc = choose_scope(BIG, [_finding(BIG, "def helper")], "entity")
    c = OllamaClient()
    p_file, p_ent = c.build_prompt(BIG, "summary: {}", "f"), c.build_prompt(BIG, "summary: {}", "f", sc)
    assert len(p_ent) < 0.7 * len(p_file) and "REST OF THE MODULE" in p_ent and "ONLY the TARGET CODE" in p_ent
    assert c.system_prompt_for(sc) == ENTITY_SYSTEM_PROMPT and c.system_prompt_for(None) == SYSTEM_PROMPT
    assert "COMPLETE refactored module" not in ENTITY_SYSTEM_PROMPT


def test_outline_handles_one_liners_and_decorators():
    code = "import x\n\n\n@dec\ndef a(): return 1\n\n\nclass B:\n    @property\n    def p(self): return 2\n\n\nZ = [\n 1,\n]\n"
    tree = ast.parse(code)
    out = module_outline(code, tree, (0, 0))
    assert "@dec" in out and "def a(): ..." in out and "def p(self): ..." in out and "Z = ..." in out
    assert out.count("@property") == 1
    ast.parse(out)                                                        # the outline is valid Python


class _FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def generate_refactoring(self, source_code, graph, details, fallback_graph_str=None, scope=None):
        self.calls.append(scope)
        return {"success": True, "refactored_patch": self.answer, "truncated": False, "model": "fake",
                "prompt_tokens": 1, "eval_tokens": 1, "duration_seconds": 0.0, "num_ctx": 4096}


def test_refactor_endpoint_entity_scope(monkeypatch):
    fake = _FakeLLM("```python\nfrom math import floor\n\n\ndef helper(x):\n    return floor((x + 1) * 2)\n```\n- simpler")
    monkeypatch.setattr(main_api.state, "ollama_client", fake)
    G = main_api.build_graph(BIG, "s.py").G
    helper_id = next(n for n, a in G.nodes(data=True) if a.get("label") == "METHOD" and a.get("name") == "helper")
    r = TestClient(main_api.app).post("/refactor-smell", json={
        "source_code": BIG, "file_path": "samples/s.py", "scope": "entity",
        "affected_nodes": [helper_id], "apply_to_file": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["llm_metrics"]["scope"]["mode"] == "entity" and body["llm_metrics"]["scope"]["name"] == "helper"
    new = body["refactored_code"]
    ast.parse(new)
    assert "class UserManager" in new and "def filler_39" in new and "floor((x + 1) * 2)" in new
    assert fake.calls[0].mode == "entity" and not body["applied_to_disk"]


def test_refactor_endpoint_rejects_broken_snippet(monkeypatch):
    monkeypatch.setattr(main_api.state, "ollama_client", _FakeLLM("```python\ndef helper(x:\n```"))
    r = TestClient(main_api.app).post("/refactor-smell", json={
        "source_code": BIG, "file_path": "samples/s.py", "scope": "entity", "apply_to_file": False,
        "custom_threshold": 0.0})
    assert r.status_code == 422


class _SequenceLLM(_FakeLLM):
    """Returns the answers in order and records the findings text of every call."""
    def __init__(self, answers):
        super().__init__(answers[0])
        self.answers, self.details = list(answers), []

    async def generate_refactoring(self, source_code, graph, details, fallback_graph_str=None, scope=None):
        self.details.append(details)
        self.answer = self.answers[min(len(self.details), len(self.answers)) - 1]
        return await super().generate_refactoring(source_code, graph, details, fallback_graph_str, scope)


def _helper_request(G, **extra):
    helper_id = next(n for n, a in G.nodes(data=True) if a.get("label") == "METHOD" and a.get("name") == "helper")
    return {"source_code": BIG, "file_path": "samples/s.py", "scope": "entity", "affected_nodes": [helper_id],
            "apply_to_file": False, **extra}


def test_repair_loop_feeds_verifier_problems_back(monkeypatch):
    renamed = "```python\ndef helper_v2(x):\n    return (x + 1) * 2\n```"
    fixed = "```python\ndef helper(x):\n    return (x + 1) * 2\n```"
    fake = _SequenceLLM([renamed, fixed])
    monkeypatch.setattr(main_api.state, "ollama_client", fake)
    G = main_api.build_graph(BIG, "s.py").G
    r = TestClient(main_api.app).post("/refactor-smell", json=_helper_request(G))
    assert r.status_code == 200, r.text
    v = r.json()["verification"]
    assert len(fake.details) == 2 and "PREVIOUS ATTEMPT REJECTED" in fake.details[1]
    assert "helper" in fake.details[1] and v["verified"] and v["chosen_attempt"] == 2
    assert not v["attempts"][0]["verified"]


def test_require_verified_rejects_when_repair_fails(monkeypatch):
    renamed = "```python\ndef helper_v2(x):\n    return (x + 1) * 2\n```"
    monkeypatch.setattr(main_api.state, "ollama_client", _SequenceLLM([renamed]))
    G = main_api.build_graph(BIG, "s.py").G
    r = TestClient(main_api.app).post("/refactor-smell", json=_helper_request(G, require_verified=True))
    assert r.status_code == 422 and "verification" in r.text
