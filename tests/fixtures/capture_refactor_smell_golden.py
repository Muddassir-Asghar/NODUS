"""Captured /refactor-smell responses of the PRE-orchestrator implementation (main_api @ d1c3433, fake LLM) for the
step-5 compatibility test (tests/test_orchestrator.py). Kept for provenance: re-running it now exercises the
new implementation. Run from the repo root: venv/bin/python tests/fixtures/capture_refactor_smell_golden.py"""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import conftest  # noqa: F401  (CPU, no weights, temp project dir)
from conftest import SAMPLE
from fastapi.testclient import TestClient
from src.api import main_api

FENCE = "```"
GOOD = (FENCE + "python\n" + SAMPLE.replace("    y = x + 1\n    y = y * 2\n    return y", "    return (x + 1) * 2").strip()
        + "\n" + FENCE + "\n- simplified helper")
BAD = (FENCE + "python\n" + SAMPLE.replace("def helper(x)", "def helper2(x)").replace("return helper(m)", "return helper2(m)").strip()
       + "\n" + FENCE + "\n- renamed")          # removes public helper
CLASS_OK = ('```python\nclass UserManager:\n    """Manages users."""\n\n    def __init__(self, db, mailer):\n'
            '        self.db = db\n        self.mailer = mailer\n\n'
            '    def create(self, name, email, age, city, phone, country):\n'
            '        user = {"name": name, "email": email, "adult": age > 18}\n'
            '        user["n"] = 1\n        self.save(user)\n        return user\n\n'
            '    def save(self, user):\n        self.db.insert(user)\n```\n- flattened create')

class Fake:
    def __init__(self, answers): self.answers = list(answers); self.calls = []
    async def generate_refactoring(self, source_code, compressed_graph_str, smell_details=None,
                                   system_prompt=None, fallback_graph_str=None, scope=None):
        self.calls.append({"details": smell_details, "scope": getattr(scope, "mode", None)})
        return {"success": True, "model": "fake", "refactored_patch": self.answers.pop(0) if len(self.answers) > 1 else self.answers[0], "truncated": False,
                "prompt_tokens": 100, "eval_tokens": 50, "duration_seconds": 0.1, "num_ctx": 8192}
    async def check_health(self): return {"status": "online"}

tmp = Path(tempfile.mkdtemp())
(tmp / "samples").mkdir()
(tmp / "samples" / "s.py").write_text(SAMPLE)
main_api.PROJECT_ROOT = tmp
os.environ["NODUS_TEST_CMD"] = f"{sys.executable} -c pass"
c = TestClient(main_api.app)
out = {}
for name, answers, req in [
    ("helper_first_try", [GOOD], {"scope": "file"}),
    ("helper_repaired", [BAD, GOOD], {"scope": "file", "repair_attempts": 1}),
    ("class_entity", [CLASS_OK], {"scope": "entity", "affected_nodes": [
        next(n for n, a in main_api.build_graph(SAMPLE, "s.py").G.nodes(data=True)
             if a.get("label") == "TYPE_DECL" and a.get("name") == "UserManager")]}),
]:
    fake = Fake(answers); main_api.state.ollama_client = fake
    body = {"source_code": SAMPLE, "file_path": "samples/s.py", "apply_to_file": False, **req}
    r = c.post("/refactor-smell", json=body)
    j = r.json()
    j.pop("execution_time_seconds", None)
    if isinstance(j.get("llm_metrics"), dict): j["llm_metrics"].pop("duration_seconds", None)
    out[name] = {"request": body, "answers": answers, "status": r.status_code, "response": j}
    print(name, r.status_code, (j.get("verification") or {}).get("verified"))
Path("tests/fixtures/refactor_smell_golden.json").write_text(json.dumps(out, indent=1, sort_keys=True))
