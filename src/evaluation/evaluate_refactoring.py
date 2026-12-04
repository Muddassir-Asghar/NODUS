#!/usr/bin/env python3
"""
Nodus - end-to-end refactoring benchmark (src/evaluation/evaluate_refactoring.py).

Runs the production /refactor-smell path (CPG -> GNN -> scoped prompt -> local Qwen ->
splice -> compile check -> verification) on GNN-flagged definitions of real modules and
measures what matters for a refactoring tool:

  accepted          the API returned a complete, compiling patch
  interface kept    no public name removed, no incompatible signature
  smell resolved    the oracle rules no longer report the target's smells (resolution rate)
  smells introduced new oracle findings anywhere in the module
  behaviour         the project's own test suite passes before and after (regression otherwise)

Default subject: the `requests` checkout in data/raw, whose offline unit tests (utils,
structures, hooks, adapters, packages; ~250 tests, ~5 s) run against its own src/ tree.
Nothing is written to disk (apply_to_file=false); every test run uses a temporary copy.

Usage:
    python src/evaluation/evaluate_refactoring.py --per-file 3
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

SUBJECT = "data/raw/requests"
MODULES = ["src/requests/utils.py", "src/requests/adapters.py", "src/requests/cookies.py",
           "src/requests/models.py", "src/requests/sessions.py", "src/requests/auth.py"]
TESTS = ["tests/test_utils.py", "tests/test_structures.py", "tests/test_hooks.py",
         "tests/test_adapters.py", "tests/test_packages.py"]
FILE_SCOPE_MAX_LINES = 350          # whole-file comparison only where it fits the 16k context

# Behaviour oracles for set R (oracle_strength.py measures what each can see):
#   core      the 5 unit-test files above (Iteration 1 / step 2)
#   extended  every offline test of requests: local httpbin / test server via the "test" dependency
#             group; the connect-timeout tests need a routable network and are deselected
EXTENDED_TESTS = ["tests/test_requests.py", "tests/test_lowlevel.py", "tests/test_testserver.py",
                  "tests/test_help.py", *TESTS]
EXTENDED_DESELECT = "not test_connect_timeout and not test_total_timeout_connect"
ORACLES = ("core", "extended")


def oracle_spec(name: str):
    """The Docker TestSpec of a set-R behaviour oracle."""
    from src.sandbox import docker_runner as dr
    if name == "core":
        return dr.TestSpec(pytest_args=["-q", "-x", *TESTS], source_root="src")
    if name == "extended":
        return dr.TestSpec(pytest_args=["-q", "-x", "-n", "2", "-k", EXTENDED_DESELECT, *EXTENDED_TESTS],
                           source_root="src", extras=("test",))
    raise ValueError(f"unknown oracle {name!r} (one of {ORACLES})")


def configure_env(subject: Path) -> None:
    """Must run before src.api.main_api is imported (it reads the sandbox roots at import)."""
    py = sys.executable
    os.environ["NODUS_WORKSPACE_ROOTS"] = "data"
    os.environ["NODUS_TEST_ROOT"] = str(subject)
    os.environ["NODUS_TEST_CMD"] = (f"env PYTHONPATH=src {py} -m pytest -q -x -p no:cacheprovider "
                                    + " ".join(TESTS))
    os.environ.setdefault("NODUS_TEST_TIMEOUT", "300")
    # the step-2 numbers came from the host-interpreter runner on this trusted, pinned checkout; keep
    # it reproducible (set NODUS_SANDBOX=docker to run the same suite in the Docker sandbox instead)
    os.environ.setdefault("NODUS_SANDBOX", "none")
    os.environ.setdefault("NODUS_ALLOW_UNSANDBOXED", "1")


def top_level_targets(findings, code, k):
    """The k highest-scoring flagged top-level definitions (distinct), as (name, line)."""
    import ast
    tops = [(n.name, n.lineno, n.end_lineno) for n in ast.parse(code).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    out, seen = [], set()
    for f in findings:
        if f["kind"] == "module":
            continue
        for name, a, b in tops:
            if a <= f["line"] <= b and name not in seen:
                seen.add(name)
                out.append((name, a, b))
        if len(out) >= k:
            break
    return out


def run(per_file: int, out_json: Path, out_md: Path) -> dict:
    subject = (PROJECT_ROOT / SUBJECT).resolve()
    configure_env(subject)
    from fastapi.testclient import TestClient
    from src.api.main_api import app

    rows = []
    with TestClient(app) as c:
        headers = {"origin": "http://localhost:8000"}
        for mod in MODULES:
            path = f"{SUBJECT}/{mod}"
            code = (PROJECT_ROOT / path).read_text(encoding="utf-8")
            an = c.post("/analyze-and-refactor", json={"source_code": code, "file_name": Path(mod).name,
                                                        "invoke_llm": False}, headers=headers).json()
            flagged = an.get("flagged_smelly_nodes", [])
            for name, a, b in top_level_targets(an.get("findings", []), code, per_file):
                nodes = [n["node_id"] for n in flagged if a <= n["line"] <= b][:30]
                modes = ["auto"] + (["file"] if code.count("\n") < FILE_SCOPE_MAX_LINES else [])
                for mode in modes:
                    t = time.time()
                    r = c.post("/refactor-smell", headers=headers, json={
                        "source_code": code, "file_path": path, "affected_nodes": nodes, "scope": mode,
                        "apply_to_file": False})
                    row = {"module": mod, "lines": code.count("\n") + 1, "target": name,
                           "target_lines": b - a + 1, "requested_scope": mode, "status": r.status_code,
                           "seconds": round(time.time() - t, 1)}
                    j = r.json()
                    if r.status_code == 200:
                        v = j.get("verification") or {}
                        sm = v.get("smells", {})
                        row.update(scope=(j["llm_metrics"].get("scope") or {}).get("mode"),
                                   prompt_tokens=j["llm_metrics"].get("prompt_tokens"),
                                   eval_tokens=j["llm_metrics"].get("eval_tokens"),
                                   unchanged=j["refactored_code"].strip() == code.strip(),
                                   interface_preserved=v.get("interface_preserved"),
                                   interface=v.get("interface"),
                                   smells_before=sm.get("before"), resolved=sm.get("resolved"),
                                   introduced=sm.get("introduced"), resolution_rate=sm.get("resolution_rate"),
                                   behaviour=v.get("behaviour"),
                                   test_tail=(v.get("tests") or {}).get("output_tail", "")[-400:],
                                   verified=v.get("verified"),
                                   attempts=len(v.get("attempts") or []),
                                   first_attempt_verified=bool((v.get("attempts") or [{}])[0].get("verified")),
                                   first_attempt_problems=(v.get("attempts") or [{}])[0].get("problems"))
                    else:
                        row["error"] = str(j.get("detail"))[:300]
                    rows.append(row)
                    if mode == "auto" and row.get("scope") == "file":
                        break                          # auto already ran whole-file: no separate file run
                    print(json.dumps({k: row.get(k) for k in ("module", "target", "requested_scope", "status",
                                                             "scope", "seconds", "interface_preserved",
                                                             "resolution_rate", "introduced", "behaviour")}),
                          flush=True)
        llm = c.get("/health").json().get("llm") or {}
    summary = summarise(rows)
    meta = {"backend": llm.get("backend"), "url": llm.get("url"), "model": llm.get("target_model"),
            "served_model_env": os.environ.get("NODUS_LLM_SERVED_AS"),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    out_md.write_text(render_md(summary, rows, meta), encoding="utf-8")
    return summary


def summarise(rows) -> dict:
    out = {}
    for mode in ("auto", "file"):
        rs = [r for r in rows if r["requested_scope"] == mode]
        if not rs:
            continue
        ok = [r for r in rs if r["status"] == 200]
        changed = [r for r in ok if not r.get("unchanged")]
        rates = [r["resolution_rate"] for r in changed if r.get("resolution_rate") is not None]
        beh = [r["behaviour"] for r in changed if r.get("behaviour") in ("pass", "regression")]
        out[mode] = {
            "attempts": len(rs),
            "accepted": len(ok),
            "refused_413_context": sum(r["status"] == 413 for r in rs),
            "rejected_422": sum(r["status"] == 422 for r in rs),
            "unchanged": sum(bool(r.get("unchanged")) for r in ok),
            "interface_preserved": sum(bool(r.get("interface_preserved")) for r in changed),
            "with_target_smells": len(rates),
            "mean_resolution_rate": round(statistics.mean(rates), 3) if rates else None,
            "fully_resolved": sum(x == 1.0 for x in rates),
            "introduced_smells": sum(bool(r.get("introduced")) for r in changed),
            "tests_pass": beh.count("pass"),
            "tests_regression": beh.count("regression"),
            "verified": sum(bool(r.get("verified")) for r in changed),
            "verified_first_attempt": sum(bool(r.get("first_attempt_verified")) for r in changed),
            "repaired": sum(bool(r.get("verified")) and not r.get("first_attempt_verified") for r in changed),
            "changed": len(changed),
            "median_seconds": statistics.median([r["seconds"] for r in ok]) if ok else None,
            "median_prompt_tokens": statistics.median([r["prompt_tokens"] for r in ok if r.get("prompt_tokens")])
            if ok else None,
        }
    return out


def render_md(summary, rows, meta=None) -> str:
    meta = meta or {}
    model = meta.get("served_model_env") or meta.get("model") or "?"
    via = "vLLM (OpenAI-compatible)" if meta.get("backend") == "openai" else "Ollama"
    L = ["# End-to-end refactoring benchmark", "",
         f"Subject: `{SUBJECT}` - flagged top-level definitions of {len(MODULES)} modules; behaviour = "
         f"`{' '.join(TESTS)}` before and after (temporary copy). Model `{model}` via {via}; "
         f"nothing written. Finished {meta.get('finished', '?')}.", "",
         "| Scope | Attempts | Accepted | 413 (context) | 422 | Unchanged | Interface kept | Smell resolution "
         "(mean / fully) | Introduced smells | Tests pass / regress | Verified (1st try + repaired) | Median s | Median prompt tok |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, s in summary.items():
        L.append(f"| {mode} | {s['attempts']} | {s['accepted']} | {s['refused_413_context']} | {s['rejected_422']} | "
                 f"{s['unchanged']} | {s['interface_preserved']}/{s['changed']} | "
                 f"{s['mean_resolution_rate']} / {s['fully_resolved']} of {s['with_target_smells']} | "
                 f"{s['introduced_smells']} | {s['tests_pass']} / {s['tests_regression']} | {s['verified']} ({s['verified_first_attempt']} + {s['repaired']}) | "
                 f"{s['median_seconds']} | {s['median_prompt_tokens']} |")
    L += ["", "## Per refactoring", "",
          "| Module | Target (lines) | Scope | Status | Interface | Resolved | Introduced | Tests |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['module'].split('/')[-1]} | {r['target']} ({r['target_lines']}) | "
                 f"{r.get('scope') or r['requested_scope']} | {r['status']} | "
                 f"{'kept' if r.get('interface_preserved') else ('-' if r['status'] != 200 else 'BROKEN')} | "
                 f"{', '.join(r.get('resolved') or []) or '-'} | {', '.join(r.get('introduced') or []) or '-'} | "
                 f"{r.get('behaviour', '-')} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--per-file", type=int, default=3, help="flagged top-level definitions per module")
    p.add_argument("--out-json", default="reports/refactoring_benchmark.json")
    p.add_argument("--out-md", default="reports/refactoring_benchmark.md")
    a = p.parse_args()
    print(json.dumps(run(a.per_file, PROJECT_ROOT / a.out_json, PROJECT_ROOT / a.out_md), indent=2))


if __name__ == "__main__":
    main()
