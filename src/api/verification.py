#!/usr/bin/env python3
"""
Nodus - patch verification (src/api/verification.py).

A refactoring is only useful if it (1) keeps the module's public interface, (2) removes the
smell it targeted without introducing new ones, and (3) preserves behaviour. This module
checks all three without executing the patched code in-process:

* interface   - public top-level functions / classes / methods must survive with a
                call-compatible signature (no removed parameters, no new required ones).
* smells      - the oracle's deterministic metric rules (same thresholds as auto_oracle.py)
                plus the rule-based design detectors are run before and after; the result
                lists resolved / remaining / introduced smells, per entity.
* tests       - optional. When the server is started with NODUS_TEST_CMD (e.g.
                ``python -m pytest -q -x``), the command is run in a throw-away copy of the
                project (NODUS_TEST_ROOT, default: the workspace root of the file) once with the
                original and once with the patched file. A test suite that passed before and
                fails after is a regression. The command comes only from the server
                environment, never from a request.
"""

from __future__ import annotations

import ast
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.data_prep import design_rules

# same thresholds as src/data_prep/auto_oracle.py / Pylint defaults
LONG_METHOD_LOC = 60
LARGE_CLASS_LOC = 300
LARGE_CLASS_METHODS = 20
COMPLEX_METHOD_CC = 15
LONG_PARAMETER_LIST = 5

_IGNORE_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__", "data", "logs", ".pytest_cache"}


# ------------------------------------------------------------------------------------------
# interface
# ------------------------------------------------------------------------------------------
def _sig(fn) -> Tuple[List[str], int, Set[str], bool, bool]:
    """(positional names, #required positional, kw-only names, *args?, **kwargs?)"""
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    required = len(pos) - len(a.defaults)
    kw_required = {k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None}
    return pos, required, {k.arg for k in a.kwonlyargs} | kw_required, a.vararg is not None, a.kwarg is not None


def _public_api(code: str) -> Dict[str, ast.AST]:
    tree = ast.parse(code)
    out: Dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
            out[n.name] = n
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                            (not m.name.startswith("_") or m.name == "__init__"):
                        out[f"{n.name}.{m.name}"] = m
    return out


def interface_changes(original: str, patched: str) -> Dict[str, List[str]]:
    before, after = _public_api(original), _public_api(patched)
    removed = sorted(k for k in before if k not in after)
    changed = []
    for name, old in before.items():
        new = after.get(name)
        if new is None or isinstance(old, ast.ClassDef) or isinstance(new, ast.ClassDef):
            continue
        o_pos, _, o_kw, _, _ = _sig(old)
        n_pos, n_req, n_kw, n_var, n_varkw = _sig(new)
        problems = []
        if n_pos[:len(o_pos)] != o_pos and not n_var:
            problems.append("positional parameters changed")
        if n_req > _sig(old)[1]:
            problems.append("new required parameter")
        if not n_varkw and (o_kw - n_kw):
            problems.append(f"keyword parameter(s) removed: {', '.join(sorted(o_kw - n_kw))}")
        if problems:
            changed.append(f"{name} ({'; '.join(problems)})")
    return {"removed": removed, "changed": changed}


# ------------------------------------------------------------------------------------------
# smells
# ------------------------------------------------------------------------------------------
def _cyclomatic(fn) -> int:
    try:
        from radon.complexity import cc_visit_ast
        blocks = cc_visit_ast(ast.Module(body=[fn], type_ignores=[]))
        return max((b.complexity for b in blocks if getattr(b, "name", None) == fn.name), default=1)
    except Exception:                               # radon unavailable: McCabe approximation
        return 1 + sum(isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp, ast.ExceptHandler,
                                      ast.With, ast.comprehension)) for n in ast.walk(fn)) + \
            sum(len(n.values) - 1 for n in ast.walk(fn) if isinstance(n, ast.BoolOp))


def metric_smells(code: str) -> Set[Tuple[str, str]]:
    """{(smell type, qualified entity name)} under the oracle's metric rules + design rules."""
    tree = ast.parse(code)
    out: Set[Tuple[str, str]] = set()

    def visit(node, prefix: str):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, ast.ClassDef):
                q = prefix + n.name
                loc = (n.end_lineno or n.lineno) - n.lineno + 1
                meths = sum(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) for c in n.body)
                if loc > LARGE_CLASS_LOC or meths > LARGE_CLASS_METHODS:
                    out.add(("Large Class", q))
                visit(n, q + ".")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + n.name
                if (n.end_lineno or n.lineno) - n.lineno + 1 > LONG_METHOD_LOC:
                    out.add(("Long Method", q))
                if _cyclomatic(n) > COMPLEX_METHOD_CC:
                    out.add(("Complex Method", q))
                params = [a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs
                          if a.arg not in ("self", "cls")]
                if len(params) > LONG_PARAMETER_LIST:
                    out.add(("Long Parameter List", q))
                visit(n, q + ".")
            else:
                visit(n, prefix)

    visit(tree, "")
    for f in design_rules.detect({"m.py": tree}):
        q = ".".join(x for x in (f.class_name, f.method_name) if x)
        out.add((f.smell_type, q))
    return out


def _in_target(entity: str, target: Optional[str]) -> bool:
    return target is None or entity == target or entity.startswith(target + ".")


def smell_delta(original: str, patched: str, target: Optional[str] = None) -> Dict[str, Any]:
    before, after = metric_smells(original), metric_smells(patched)
    tb = {s for s in before if _in_target(s[1], target)}
    # a target that was renamed / removed has not had its smells "resolved": they moved
    target_missing = target is not None and target not in _defined_names(patched)
    resolved = [] if target_missing else sorted(tb - after)
    remaining = sorted(tb) if target_missing else sorted(tb & after)
    introduced = sorted(after - before)
    fmt = lambda xs: [f"{t} @ {e}" for t, e in xs]   # noqa: E731
    return {"target": target or "<module>", "target_missing": target_missing, "before": len(tb),
            "resolved": fmt(resolved), "remaining": fmt(remaining), "introduced": fmt(introduced),
            "resolution_rate": round(len(resolved) / len(tb), 3) if tb and not target_missing else
            (0.0 if tb else None)}


def _defined_names(code: str) -> Set[str]:
    return {n.name for n in ast.parse(code).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


# ------------------------------------------------------------------------------------------
# tests
# ------------------------------------------------------------------------------------------
def _run_tests(root: Path, rel: str, code: str, cmd: List[str], timeout: int) -> Tuple[Optional[int], str]:
    with tempfile.TemporaryDirectory(prefix="nodus_verify_") as tmp:
        dst = Path(tmp) / root.name
        shutil.copytree(root, dst, ignore=lambda d, names: [n for n in names if n in _IGNORE_DIRS])
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / rel).write_text(code, encoding="utf-8")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            p = subprocess.run(cmd, cwd=dst, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return None, f"timeout after {timeout}s"
        return p.returncode, (p.stdout or "")[-1500:]


def run_tests(root: Optional[Path], rel: Optional[str], original: str, patched: str) -> Optional[Dict[str, Any]]:
    cmd_s = os.environ.get("NODUS_TEST_CMD", "").strip()
    if not cmd_s or root is None or rel is None:
        return None
    timeout = int(os.environ.get("NODUS_TEST_TIMEOUT", "300"))
    cmd = shlex.split(cmd_s)
    rc0, _ = _run_tests(root, rel, original, cmd, timeout)
    rc1, tail = _run_tests(root, rel, patched, cmd, timeout)
    if rc0 != 0:
        verdict = "inconclusive"        # suite already failing / timing out on the original
    else:
        verdict = "pass" if rc1 == 0 else "regression"
    return {"command": cmd_s, "returncode_before": rc0, "returncode_after": rc1, "verdict": verdict,
            "output_tail": tail if verdict != "pass" else ""}


# ------------------------------------------------------------------------------------------
def verify_patch(original: str, patched: str, target: Optional[str] = None,
                 test_root: Optional[Path] = None, rel: Optional[str] = None) -> Dict[str, Any]:
    """Interface + smell (+ optional test) verification of a compiled patch."""
    iface = interface_changes(original, patched)
    smells = smell_delta(original, patched, target)
    tests = run_tests(test_root, rel, original, patched)
    problems = []
    if smells.get("target_missing"):
        problems.append(f"target '{target}' was renamed or removed")
    if iface["removed"]:
        problems.append("public names removed: " + ", ".join(iface["removed"]))
    if iface["changed"]:
        problems.append("incompatible signatures: " + ", ".join(iface["changed"]))
    if smells["introduced"]:
        problems.append("new smells: " + ", ".join(smells["introduced"]))
    if tests and tests["verdict"] == "regression":
        problems.append("tests regressed")
    return {
        "interface": iface, "smells": smells, "tests": tests,
        "interface_preserved": not (iface["removed"] or iface["changed"]),
        "behaviour": tests["verdict"] if tests else "not_checked",
        "problems": problems,
        "verified": not problems and (tests is None or tests["verdict"] == "pass"),
    }


def repair_feedback(result: Dict[str, Any]) -> str:
    """Prompt text telling the model why its previous patch was rejected."""
    lines = ["PREVIOUS ATTEMPT REJECTED by automatic verification. Fix these problems and output the "
             "complete replacement again:"]
    lines += [f"- {p}" for p in result["problems"]]
    t = result.get("tests") or {}
    if t.get("verdict") == "regression" and t.get("output_tail"):
        lines.append("Failing test output (tail):\n" + t["output_tail"][-1200:])
    lines.append("Keep every existing public class, function and method name and signature unchanged.")
    return "\n".join(lines)
