#!/usr/bin/env python3
"""
Nodus - Docker sandbox vs subprocess runner parity (src/evaluation/sandbox_parity.py).

Step 3 integration check (instructions_iteration_2.md §6): the `requests` suite, run in its
dependency image, must give the same verdicts as the old subprocess runner on the 18 benchmark
targets. The step-2 run did not keep the model's patches, so each target gets two deterministic
variants instead:

  neutral   the target re-printed through ast.unparse (same behaviour, different text)
  breaking  every function / method of the target raises on entry

Both runners judge both variants (original vs variant, same pytest selection). The check passes
when every pair of verdicts agrees.

Usage:
    python src/evaluation/sandbox_parity.py [--targets reports/refactoring_benchmark_qwen38_27b.json]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate_refactoring import SUBJECT, TESTS  # noqa: E402
from src.sandbox import docker_runner as dr  # noqa: E402


def _top(tree: ast.Module, name: str):
    return next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == name)


def _span(node) -> tuple:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return start, node.end_lineno


def _replace(code: str, node, new_src: str) -> str:
    s, e = _span(node)
    lines = code.splitlines()
    return "\n".join(lines[:s - 1] + new_src.splitlines() + lines[e:]) + "\n"


class _Raise(ast.NodeTransformer):
    def _inject(self, fn):
        body = fn.body
        keep = 1 if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str) else 0
        stmt = ast.parse("raise RuntimeError('nodus parity mutant')").body[0]
        fn.body = body[:keep] + [stmt] + body[keep:]
        return fn

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        return self._inject(node)

    visit_AsyncFunctionDef = visit_FunctionDef


def variants(code: str, target: str) -> dict:
    tree = ast.parse(code)
    node = _top(tree, target)
    neutral = ast.unparse(node)
    broken = ast.unparse(ast.fix_missing_locations(_Raise().visit(ast.parse(ast.unparse(node)).body[0])))
    return {"neutral": _replace(code, node, neutral), "breaking": _replace(code, node, broken)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", default="reports/refactoring_benchmark_qwen38_27b.json")
    ap.add_argument("--out-json", default="reports/sandbox_parity.json")
    ap.add_argument("--out-md", default="reports/sandbox_parity.md")
    a = ap.parse_args()

    subject = (PROJECT_ROOT / SUBJECT).resolve()
    cmd = f"env PYTHONPATH=src {sys.executable} -m pytest -q -x -p no:cacheprovider " + " ".join(TESTS)
    spec = dr.TestSpec.from_command(cmd)
    rows_in = json.loads((PROJECT_ROOT / a.targets).read_text(encoding="utf-8"))["rows"]
    targets = list(dict.fromkeys((r["module"], r["target"]) for r in rows_in))
    if not dr.docker_available():
        print("Docker is not available", file=sys.stderr)
        return 2

    rows = []
    for mod, target in targets:
        code = (subject / mod).read_text(encoding="utf-8")
        for kind, patched in variants(code, target).items():
            t0 = time.time()
            sub = dr.run_project_tests_unsandboxed(subject, mod, code, patched, spec)
            t1 = time.time()
            dock = dr.run_project_tests(subject, mod, code, patched, spec, request_id=uuid.uuid4().hex[:12])
            t2 = time.time()
            row = {"module": mod, "target": target, "variant": kind, "subprocess": sub.verdict,
                   "docker": dock.verdict, "agree": sub.verdict == dock.verdict,
                   "subprocess_s": round(t1 - t0, 1), "docker_s": round(t2 - t1, 1),
                   "docker_tail": dock.output_tail[-300:] if not sub.verdict == dock.verdict else ""}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("module", "target", "variant", "subprocess", "docker", "agree",
                                                   "subprocess_s", "docker_s")}), flush=True)

    agree = sum(r["agree"] for r in rows)
    summary = {"pairs": len(rows), "agree": agree, "targets": len(targets),
               "verdicts": {k: sum(r["docker"] == k for r in rows) for k in ("pass", "regression", "inconclusive", "error")},
               "median_subprocess_s": sorted(r["subprocess_s"] for r in rows)[len(rows) // 2],
               "median_docker_s": sorted(r["docker_s"] for r in rows)[len(rows) // 2]}
    (PROJECT_ROOT / a.out_json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    md = ["# Sandbox parity: Docker vs subprocess runner", "",
          f"Subject `{SUBJECT}`, tests `{' '.join(TESTS)}`. {len(targets)} targets x 2 variants "
          "(neutral = `ast.unparse` of the target, breaking = every function of the target raises on entry).", "",
          f"**{agree} / {len(rows)} verdicts agree.** Docker verdicts: "
          + ", ".join(f"{k} {v}" for k, v in summary["verdicts"].items() if v)
          + f". Median time per original+variant pair: subprocess {summary['median_subprocess_s']} s, "
          f"Docker {summary['median_docker_s']} s (original run cached).", "",
          "| Module | Target | Variant | Subprocess | Docker | Agree |", "|---|---|---|---|---|---|"]
    md += [f"| {r['module'].split('/')[-1]} | {r['target']} | {r['variant']} | {r['subprocess']} | {r['docker']} | "
           f"{'yes' if r['agree'] else '**NO**'} |" for r in rows]
    (PROJECT_ROOT / a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if agree == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
