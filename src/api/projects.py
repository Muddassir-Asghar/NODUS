"""
Nodus - project workspaces for the dashboard (src/api/projects.py).

A *project* is a set of Python files the user brought in (one file, a zip, a public GitHub
repository, or the bundled samples). This module

* ingests them safely into ``data/workspaces/<id>/files`` (zip-slip / symlink / size guards,
  shallow ``git clone`` of https://github.com/<owner>/<repo> only);
* computes static analytics in plain language: hard-to-follow code (size / complexity /
  nesting / parameters), design problems (the design rules + import cycles + oversized
  classes / files), repeated code (function and block clones) and unused code (imports,
  variables, definitions nothing refers to, unreachable statements);
* merges the GNN's per-file findings ("AI review", computed in the background by the API);
* builds the graphs the dashboard shows (module dependencies, calls, class hierarchy);
* compares two versions of a file (metrics, issues fixed / introduced, side-by-side diff).

Everything here is pure Python on the AST; nothing is executed.
"""
from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import io
import json

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from src.api.verification import (
    COMPLEX_METHOD_CC, LARGE_CLASS_LOC, LARGE_CLASS_METHODS, LONG_METHOD_LOC, LONG_PARAMETER_LIST,
    _cyclomatic, interface_changes,
)
from src.common.smells import spec
from src.data_prep import design_rules

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACES_DIR = Path(os.environ.get("NODUS_PROJECTS_DIR", PROJECT_ROOT / "data" / "workspaces"))
SAMPLES_DIR = PROJECT_ROOT / "samples"

MAX_UPLOAD_BYTES = 50 * 1024 * 1024        # request body (zip or file)
MAX_TOTAL_BYTES = 200 * 1024 * 1024        # Python source kept from one project
MAX_FILE_BYTES = 1024 * 1024               # one source file
MAX_FILES = 3000
CLONE_TIMEOUT = 180
DEEP_NESTING = 4                            # control-flow levels inside one function
LARGE_FILE_LINES = 1000
MANY_DEPENDENCIES = 15
CLONE_MIN_LINES = 6                         # repeated-block window (significant lines)
FUNC_CLONE_MIN_STMTS = 5

SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "env", ".env", "node_modules", "site-packages",
             ".tox", ".nox", "build", "dist", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", ".eggs",
             "__MACOSX"}

CATEGORIES = {
    "complexity": {"label": "Hard to follow", "short": "Long or tangled code that is hard to read and change."},
    "design": {"label": "Design problems", "short": "Parts of the code that are organised in a fragile way."},
    "duplication": {"label": "Repeated code", "short": "The same code written more than once."},
    "unused": {"label": "Unused code", "short": "Code that is never used and can probably be removed."},
}
SEVERITY_WEIGHT = {"high": 8.0, "medium": 4.0, "low": 1.5}

# type -> (category, default severity, why it matters, how to fix)  (plain language on purpose)
CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Long Method": ("complexity", "medium",
                    "Very long functions are hard to read, test and change without breaking something.",
                    "Split it into a few smaller functions that each do one clear job."),
    "Complex Method": ("complexity", "medium",
                       "Many if/else branches and loops make it easy to miss a case and introduce bugs.",
                       "Move parts of the logic into well-named helper functions and simplify the conditions."),
    "Long Parameter List": ("complexity", "low",
                            "A function with many inputs is easy to call the wrong way.",
                            "Group inputs that belong together into one object, or give some of them defaults."),
    "Deep Nesting": ("complexity", "medium",
                     "Code nested many levels deep is hard to follow: you have to keep every condition in mind.",
                     "Return early for special cases, or move inner blocks into their own functions."),
    "Large Class": ("design", "medium",
                    "A class that does a lot of different things is hard to understand and risky to change.",
                    "Split it into smaller classes that each have one responsibility."),
    "Large File": ("design", "low",
                   "A very large file mixes many concerns and is hard to find your way around.",
                   "Move related functions and classes into separate, smaller modules."),
    "Feature Envy": ("design", "medium",
                     "This code works mostly with another class's data, so the two are tightly tied together.",
                     "Move this logic into the class whose data it uses."),
    "Data Clumps": ("design", "low",
                    "The same group of values is passed around together in several places.",
                    "Bundle these values into one small class or data object."),
    "Middle Man": ("design", "low",
                   "This class mostly forwards calls to another class and adds little of its own.",
                   "Call the other class directly, or give this class real responsibilities."),
    "Inappropriate Intimacy": ("design", "medium",
                               "This code reaches into another object's private details, so a change there breaks it.",
                               "Use the other object's public methods instead of its private attributes."),
    "Refused Bequest": ("design", "low",
                        "This class inherits behaviour it does not want and switches it off.",
                        "Use composition instead of inheritance, or move the shared part to a smaller base class."),
    "Speculative Generality": ("design", "low",
                               "A general-purpose structure was built but is barely used.",
                               "Remove the unused generality and keep the code simple until it is needed."),
    "Shotgun Surgery": ("design", "medium",
                        "Changing this requires edits in many different places.",
                        "Bring the scattered logic together in one place."),
    "Parallel Inheritance Hierarchies": ("design", "low",
                                         "Two families of classes always have to be extended together.",
                                         "Merge the two hierarchies or let one refer to the other."),
    "Circular Dependency": ("design", "high",
                            "These files import each other in a circle, so none of them can be understood, "
                            "tested or reused on its own (and imports can fail at start-up).",
                            "Move the shared part into a separate module that both can import."),
    "Too Many Dependencies": ("design", "low",
                              "This file depends on many other parts of the project, so changes elsewhere often break it.",
                              "Split the file, or reduce what it needs to know about the rest of the project."),
    "Duplicate Function": ("duplication", "medium",
                           "The same function exists more than once; a bug fixed in one copy stays in the others.",
                           "Keep one copy and call it from every place that needs it."),
    "Duplicate Block": ("duplication", "low",
                        "The same lines appear in several places; every change has to be repeated in each copy.",
                        "Move the repeated lines into one shared function."),
    "Unused Import": ("unused", "low",
                      "An import that is never used makes the file longer and slower to load.",
                      "Delete the import."),
    "Unused Variable": ("unused", "low",
                        "A value is computed and stored but never used, which is confusing and may hide a bug.",
                        "Delete the assignment, or use the value where it was meant to be used."),
    "Possibly Unused Code": ("unused", "low",
                             "Nothing in the project seems to use this; it may be left over from older versions.",
                             "Check whether anything outside the project uses it; if not, delete it."),
    "Unreachable Code": ("unused", "medium",
                         "These lines come after a return/raise/break and can never run.",
                         "Delete them, or move them before the line that ends the block."),
    # smell types the AI model can predict (src/common/smells.py)
    "Duplicate Code": ("duplication", "medium",
                       "This looks like code that also exists elsewhere; every change has to be made twice.",
                       "Keep one version and reuse it."),
    "Dead Code": ("unused", "low", "This code looks like it is never used or never runs.",
                  "Check that nothing needs it, then delete it."),
    "Lazy Class": ("design", "low", "This class does very little on its own, which adds structure without adding value.",
                   "Merge it into the class that uses it, or replace it with a simple function."),
    "Data Class": ("design", "low", "This class only holds data while other code does all the work on it.",
                   "Move the behaviour that uses this data into the class itself."),
    "Primitive Obsession": ("design", "low", "Plain values (strings, numbers) are used where a small dedicated type would be clearer.",
                            "Introduce a small class or named type for these values."),
    "High Coupling": ("design", "medium", "This class depends on many others, so changes elsewhere often break it.",
                      "Reduce what it needs to know: pass in only what it uses, or split it."),
    "Low Cohesion": ("design", "medium", "The parts of this class have little to do with each other.",
                     "Split it so each class groups things that belong together."),
    "Message Chains": ("design", "low", "Code reaches through several objects in a row (a.b().c().d()), so it depends on all of them.",
                       "Ask the first object for what you need instead of walking the chain."),
    "Long Message Chain": ("complexity", "low", "A long chain of calls on one line is hard to read and to debug.",
                           "Break the chain into a few named steps."),
    "Temporary Field": ("design", "low", "Some attributes of this class are only set in special cases, which is confusing.",
                        "Move those attributes into their own small class, or into the method that needs them."),
    "Deep Inheritance": ("design", "low", "This class sits deep in a chain of parent classes, so its behaviour is spread across many files.",
                         "Flatten the hierarchy or use composition instead of inheritance."),
    "Switch Statements": ("complexity", "low", "A long if/elif chain on a type or code is hard to extend.",
                          "Use a dictionary of handlers or separate classes for each case."),
    "Alternative Classes": ("design", "low", "Two classes seem to do the same job in different ways.",
                            "Merge them, or make them share one interface."),
    "Divergent Change": ("design", "medium", "This class has to change for many unrelated reasons.",
                         "Split it so each reason to change has its own class."),
    "Complex Conditional": ("complexity", "medium", "A condition combines many checks and is easy to get wrong.",
                            "Give parts of the condition names (small helper functions or variables)."),
    "Global State": ("design", "medium", "Global variables can be changed from anywhere, which makes bugs hard to trace.",
                     "Pass the values in as parameters or keep them inside an object."),
    "Long Lambda Function": ("complexity", "low", "A long lambda squeezes a lot of logic into one line.",
                             "Turn it into a normal, named function."),
    "Complex Container Comprehension": ("complexity", "low", "A comprehension with many loops or conditions is hard to read.",
                                        "Rewrite it as a normal loop, or split it into steps."),
    "Long Ternary Conditional Expression": ("complexity", "low", "A long 'x if y else z' expression is hard to read.",
                                            "Use a normal if/else statement instead."),
    "Multiply Nested Container": ("complexity", "low", "Lists and dicts nested several levels deep are hard to read and change.",
                                  "Use small classes or named helper structures."),
    "Long Scope Chaining": ("complexity", "low", "Functions are defined inside functions several levels deep.",
                            "Move the inner functions to the module level."),
    "Long Base Class List": ("design", "low", "This class inherits from many classes at once, which makes its behaviour hard to predict.",
                             "Inherit from fewer classes and use composition for the rest."),
    "AI Finding": ("design", "low", "The AI model found patterns that usually mean this code is hard to maintain.",
                   "Review this part and simplify it."),
}

# what the AI model suspects, in words (used in the titles of AI-only findings)
PLAIN = {
    "Large Class": "does too much", "Long Method": "is too long", "Complex Method": "is too complicated",
    "Long Parameter List": "takes too many inputs", "Data Clumps": "passes the same group of values around",
    "Primitive Obsession": "uses plain values where a small type would be clearer",
    "Feature Envy": "uses another class's data more than its own", "Inappropriate Intimacy": "relies on another object's internals",
    "High Coupling": "depends on too many other parts", "Low Cohesion": "mixes unrelated responsibilities",
    "Message Chains": "reaches through chains of objects", "Middle Man": "mostly forwards work to others",
    "Duplicate Code": "repeats code from elsewhere", "Dead Code": "may never be used",
    "Lazy Class": "does very little", "Data Class": "only holds data", "Speculative Generality": "is more general than needed",
    "Temporary Field": "has attributes that are only sometimes set", "Refused Bequest": "ignores what it inherits",
    "Deep Inheritance": "has a deep chain of parent classes", "Switch Statements": "has a long if/elif chain",
    "Alternative Classes": "duplicates another class's job", "Shotgun Surgery": "forces changes in many places",
    "Divergent Change": "changes for many unrelated reasons", "Parallel Inheritance Hierarchies": "must change with another class family",
    "Complex Conditional": "has complicated conditions", "Global State": "uses global state",
    "Long Lambda Function": "has a long lambda", "Complex Container Comprehension": "has a complicated comprehension",
    "Long Ternary Conditional Expression": "has a long inline if/else", "Multiply Nested Container": "nests data structures deeply",
    "Long Scope Chaining": "nests functions deeply", "Long Base Class List": "inherits from many classes",
    "Long Message Chain": "has a long chain of calls",
}
GENERIC = ("complexity", "low", "The AI model found patterns that usually mean this code is hard to maintain.",
           "Review this part and simplify it.")


def describe(type_: str) -> Tuple[str, str, str, str]:
    if type_ in CATALOG:
        return CATALOG[type_]
    try:
        cat = "design" if spec(type_).design else "complexity"
    except Exception:  # noqa: BLE001 - unknown name from a model checkpoint
        cat = "complexity"
    return (cat, GENERIC[1], GENERIC[2], GENERIC[3])


def _issue(file: str, type_: str, title: str, line: int, end_line: Optional[int] = None,
           entity: str = "", severity: Optional[str] = None, source: str = "rules", **extra) -> Dict[str, Any]:
    cat, sev, why, how = describe(type_)
    key = f"{file}|{type_}|{entity}|{line}"
    return {"id": hashlib.sha1(key.encode()).hexdigest()[:12], "file": file, "type": type_, "category": cat,
            "severity": severity or sev, "title": title, "why": why, "how": how, "line": int(line),
            "end_line": int(end_line or line), "entity": entity, "source": source, **extra}


# ============================================================================
# Ingestion
# ============================================================================
class IngestError(ValueError):
    """User-facing ingestion problem (bad zip, nothing to analyse, ...)."""


def _skip_path(parts: Iterable[str]) -> bool:
    return any(p in SKIP_DIRS or (p.startswith(".") and p not in (".", "..")) for p in parts)


def _safe_rel(name: str) -> Optional[str]:
    name = name.replace("\\", "/")
    p = PurePosixPath(name)
    if not p.parts or name.startswith("/") or ":" in p.parts[0]:
        return None                                   # empty, absolute or drive-letter path
    if any(part in ("..", "") for part in p.parts):
        return None                                   # zip-slip
    return str(p)


def _strip_common_root(files: Dict[str, bytes]) -> Dict[str, bytes]:
    tops = {PurePosixPath(k).parts[0] for k in files}
    if len(tops) == 1 and all(len(PurePosixPath(k).parts) > 1 for k in files):
        return {str(PurePosixPath(*PurePosixPath(k).parts[1:])): v for k, v in files.items()}
    return files


def read_zip(data: bytes) -> Tuple[Dict[str, bytes], Dict[str, int]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise IngestError("This file is not a valid .zip archive.") from e
    files: Dict[str, bytes] = {}
    skipped: Counter = Counter()
    total = 0
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                skipped["links"] += 1
                continue
            rel = _safe_rel(info.filename)
            if rel is None:
                skipped["unsafe paths"] += 1
                continue
            parts = PurePosixPath(rel).parts
            if _skip_path(parts[:-1]):
                skipped["tool / environment folders"] += 1
                continue
            if not rel.endswith(".py"):
                skipped["non-Python files"] += 1
                continue
            if info.file_size > MAX_FILE_BYTES:
                skipped["files over 1 MB"] += 1
                continue
            with zf.open(info) as fh:
                blob = fh.read(MAX_FILE_BYTES + 1)
            if len(blob) > MAX_FILE_BYTES:
                skipped["files over 1 MB"] += 1
                continue
            total += len(blob)
            if total > MAX_TOTAL_BYTES or len(files) >= MAX_FILES:
                raise IngestError(f"The project is too large (limit {MAX_FILES} Python files / "
                                  f"{MAX_TOTAL_BYTES // 2 ** 20} MB of code).")
            files[rel] = blob
    return _strip_common_root(files), dict(skipped)


def read_tree(root: Path) -> Tuple[Dict[str, bytes], Dict[str, int]]:
    files: Dict[str, bytes] = {}
    skipped: Counter = Counter()
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = sorted(d for d in dirnames if not _skip_path([d]))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_symlink():
                skipped["links"] += 1
                continue
            if not fn.endswith(".py"):
                skipped["non-Python files"] += 1
                continue
            size = p.stat().st_size
            if size > MAX_FILE_BYTES:
                skipped["files over 1 MB"] += 1
                continue
            total += size
            if total > MAX_TOTAL_BYTES or len(files) >= MAX_FILES:
                raise IngestError(f"The repository is too large (limit {MAX_FILES} Python files / "
                                  f"{MAX_TOTAL_BYTES // 2 ** 20} MB of code).")
            files[str(PurePosixPath(*rel_dir.parts, fn))] = p.read_bytes()
    return files, dict(skipped)


GITHUB_RE = re.compile(r"^https?://(?:www\.)?github\.com/(?P<owner>[A-Za-z0-9][A-Za-z0-9-]{0,38})/"
                       r"(?P<repo>[A-Za-z0-9_.][A-Za-z0-9_.-]{0,99}?)(?:\.git)?"
                       r"(?:/tree/(?P<ref>[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}))?/?$")


def parse_github_url(url: str) -> Tuple[str, str, Optional[str]]:
    m = GITHUB_RE.match((url or "").strip())
    if not m:
        raise IngestError("Paste a GitHub repository link like https://github.com/owner/project")
    ref = m.group("ref")
    if ref and (".." in ref or ref.endswith("/")):
        raise IngestError("That branch name is not valid.")
    return m.group("owner"), m.group("repo"), ref


def clone_github(url: str) -> Tuple[Dict[str, bytes], Dict[str, int], Dict[str, str]]:
    owner, repo, ref = parse_github_url(url)
    clean = f"https://github.com/{owner}/{repo}.git"
    with tempfile.TemporaryDirectory(prefix="nodus_clone_") as tmp:
        dest = Path(tmp) / "repo"
        cmd = ["git", "clone", "--depth", "1", "--single-branch", "--no-tags", "--filter=blob:limit=1m"]
        if ref:
            cmd += ["--branch", ref]
        cmd += ["--", clean, str(dest)]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true"}
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CLONE_TIMEOUT, env=env)
        except subprocess.TimeoutExpired as e:
            raise IngestError("Downloading the repository took too long. Try a smaller repository.") from e
        except FileNotFoundError as e:
            raise IngestError("git is not installed on the server.") from e
        if proc.returncode != 0:
            msg = proc.stderr.lower()
            if "not found" in msg or "could not read username" in msg or "authentication" in msg:
                raise IngestError("Repository not found. Only public GitHub repositories can be connected.")
            if "remote branch" in msg:
                raise IngestError(f"Branch '{ref}' was not found in that repository.")
            raise IngestError("Could not download the repository: " + proc.stderr.strip()[-300:])
        commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        files, skipped = read_tree(dest)
    return files, skipped, {"owner": owner, "repo": repo, "ref": ref or "", "commit": commit, "url": clean[:-4]}


# ============================================================================
# Static analysis of one file
# ============================================================================
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_CONTROL = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try) + \
    ((ast.Match,) if hasattr(ast, "Match") else ()) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())


def _start(node) -> int:
    decos = getattr(node, "decorator_list", None) or []
    return min([node.lineno] + [d.lineno for d in decos])


def _walk_own(node) -> Iterable[ast.AST]:
    """Nodes of a function body without descending into nested functions / classes."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, _DEFS + (ast.Lambda,)):
            stack.extend(ast.iter_child_nodes(n))


def _nesting(fn) -> int:
    best = 0

    def rec(node, depth):
        nonlocal best
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _DEFS + (ast.Lambda,)):
                continue
            d = depth + 1 if isinstance(child, _CONTROL) else depth
            best = max(best, d)
            rec(child, d)
    rec(fn, 0)
    return best


def _entities(tree: ast.Module) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def visit(node, prefix: str, cls: Optional[str]):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, ast.ClassDef):
                q = prefix + n.name
                loc = (n.end_lineno or n.lineno) - _start(n) + 1
                meths = sum(isinstance(c, _FUNCS) for c in n.body)
                out.append({"kind": "class", "name": n.name, "qualname": q, "line": _start(n),
                            "end_line": n.end_lineno or n.lineno, "loc": loc, "methods": meths,
                            "bases": [ast.unparse(b) for b in n.bases], "node": n})
                visit(n, q + ".", n.name)
            elif isinstance(n, _FUNCS):
                q = prefix + n.name
                params = [a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs
                          if a.arg not in ("self", "cls")]
                out.append({"kind": "method" if cls else "function", "name": n.name, "qualname": q,
                            "class": cls, "line": _start(n), "end_line": n.end_lineno or n.lineno,
                            "loc": (n.end_lineno or n.lineno) - _start(n) + 1, "cc": _cyclomatic(n),
                            "params": len(params), "depth": _nesting(n), "node": n})
                visit(n, q + ".", None)
            else:
                visit(n, prefix, cls)
    visit(tree, "", None)
    return out


def _line_kinds(lines: List[str]) -> Tuple[int, int, int]:
    blank = comment = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            blank += 1
        elif s.startswith("#"):
            comment += 1
    return len(lines) - blank - comment, comment, blank


def _maintainability(code: str) -> Optional[float]:
    try:
        from radon.metrics import mi_visit
        return round(float(mi_visit(code, multi=True)), 1)
    except Exception:  # noqa: BLE001 - radon cannot score every file
        return None


def _names_in_strings(tree: ast.Module) -> Set[str]:
    out: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 5000:
            out.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", n.value))
    return out


def _unused_imports(tree: ast.Module, rel: str) -> List[Dict[str, Any]]:
    if rel.endswith("__init__.py"):
        return []                                    # package re-exports
    imported: Dict[str, int] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported.setdefault(a.asname or a.name.split(".")[0], n.lineno)
        elif isinstance(n, ast.ImportFrom) and n.module != "__future__":
            for a in n.names:
                if a.name != "*":
                    imported.setdefault(a.asname or a.name, n.lineno)
    if not imported:
        return []
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= _names_in_strings(tree)                  # __all__, string annotations, getattr names
    return [_issue(rel, "Unused Import", f"'{name}' is imported but never used", line, entity=name)
            for name, line in sorted(imported.items(), key=lambda kv: kv[1]) if name not in used]


def _unused_variables(ents: List[Dict[str, Any]], rel: str) -> List[Dict[str, Any]]:
    out = []
    for e in ents:
        if e["kind"] == "class":
            continue
        fn = e["node"]
        declared = {name for n in _walk_own(fn) if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
        loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Store)}
        if "locals" in loaded or "vars" in loaded:
            continue
        stored: Dict[str, int] = {}
        for n in _walk_own(fn):
            targets = n.targets if isinstance(n, ast.Assign) else \
                [n.target] if isinstance(n, ast.AnnAssign) and n.value is not None else []
            for t in targets:
                if isinstance(t, ast.Name):
                    stored.setdefault(t.id, t.lineno)
        for name, line in stored.items():
            if name not in loaded and name not in declared and not name.startswith("_"):
                out.append(_issue(rel, "Unused Variable", f"'{name}' in '{e['qualname']}' is set but never used",
                                  line, entity=f"{e['qualname']}.{name}"))
    return out


def _unreachable(tree: ast.Module, rel: str) -> List[Dict[str, Any]]:
    out = []
    for n in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(n, field, None)
            if not isinstance(stmts, list):
                continue
            for i, s in enumerate(stmts[:-1]):
                if isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                    nxt = stmts[i + 1]
                    kw = type(s).__name__.lower()
                    # keyed by the statement's text, not its line, so moving code does not "fix" it
                    key = "unreachable:" + ast.unparse(nxt).split("\n")[0][:80]
                    out.append(_issue(rel, "Unreachable Code", f"Code after '{kw}' on line {s.lineno} can never run",
                                      nxt.lineno, stmts[-1].end_lineno or nxt.lineno, entity=key))
                    break
    return out


def _metric_issues(ents: List[Dict[str, Any]], rel: str, total_lines: int) -> List[Dict[str, Any]]:
    out = []
    for e in ents:
        q, a, b = e["qualname"], e["line"], e["end_line"]
        if e["kind"] == "class":
            if e["loc"] > LARGE_CLASS_LOC or e["methods"] > LARGE_CLASS_METHODS:
                out.append(_issue(rel, "Large Class", f"Class '{q}' does too much ({e['loc']} lines, "
                                  f"{e['methods']} methods)", a, b, q, metric=e["loc"]))
            continue
        if e["loc"] > LONG_METHOD_LOC:
            sev = "high" if e["loc"] > 2 * LONG_METHOD_LOC else "medium"
            out.append(_issue(rel, "Long Method", f"'{q}' is very long ({e['loc']} lines)", a, b, q, sev,
                              metric=e["loc"]))
        if e["cc"] > COMPLEX_METHOD_CC:
            sev = "high" if e["cc"] > 2 * COMPLEX_METHOD_CC else "medium"
            out.append(_issue(rel, "Complex Method", f"'{q}' has many decision paths (complexity {e['cc']})",
                              a, b, q, sev, metric=e["cc"]))
        if e["params"] > LONG_PARAMETER_LIST:
            out.append(_issue(rel, "Long Parameter List", f"'{q}' takes {e['params']} inputs", a, a, q,
                              metric=e["params"]))
        if e["depth"] > DEEP_NESTING:
            out.append(_issue(rel, "Deep Nesting", f"'{q}' is nested {e['depth']} levels deep", a, b, q,
                              "high" if e["depth"] > DEEP_NESTING + 2 else "medium", metric=e["depth"]))
    if total_lines > LARGE_FILE_LINES:
        out.append(_issue(rel, "Large File", f"This file is very large ({total_lines} lines)", 1, 1, "<file>",
                          metric=total_lines))
    return out


def _design_issues(trees: Dict[str, ast.Module]) -> List[Dict[str, Any]]:
    out = []
    for f in design_rules.detect(trees):
        ent = ".".join(x for x in (f.class_name, f.method_name) if x) or "<module>"
        title = {
            "Feature Envy": f"'{ent}' uses another class's data more than its own",
            "Data Clumps": f"The same group of inputs keeps appearing together ({ent})",
            "Middle Man": f"Class '{ent}' mostly passes work on to another class",
            "Inappropriate Intimacy": f"'{ent}' reaches into another object's private details",
            "Refused Bequest": f"'{ent}' switches off behaviour it inherits",
            "Speculative Generality": f"'{ent}' is a general structure that is barely used",
            "Shotgun Surgery": f"Changing '{ent}' would require edits in many places",
            "Parallel Inheritance Hierarchies": f"'{ent}' belongs to class families that must change together",
        }.get(f.smell_type, f"{f.smell_type}: {ent}")
        out.append(_issue(f.file_path, f.smell_type, title, f.line_number, entity=ent, detail=f.description))
    return out


def _significant(lines: List[str]) -> List[Tuple[int, str]]:
    """(line number, normalised text) of lines that count for repeated-block detection."""
    out = []
    trivial = {"", "pass", "else:", "try:", "finally:", "return", "break", "continue", ")", "]", "}", "),",
               "],", "},", '"""', "'''"}
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if not s or s.startswith("#") or s in trivial or s.startswith(("import ", "from ", "@")):
            continue
        out.append((i, re.sub(r"\s+", " ", s)))
    return out


class _Norm(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_arg(self, node):
        node.arg, node.annotation = "_", None
        return node

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)


def _function_fingerprint(fn) -> Optional[str]:
    stmts = sum(isinstance(n, ast.stmt) for n in ast.walk(fn)) - 1
    if stmts < FUNC_CLONE_MIN_STMTS:
        return None
    body = copy.deepcopy(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]                               # docstrings differ between copies
    mod = _Norm().visit(ast.Module(body=body, type_ignores=[]))
    return hashlib.sha1((ast.dump(mod, annotate_fields=False) + str(len(fn.args.args))).encode()).hexdigest()


# ============================================================================
# Project analysis
# ============================================================================
def module_name(rel: str) -> str:
    parts = list(PurePosixPath(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class ModuleIndex:
    """Resolves dotted import names to project files (handles src/ layouts and suffixes)."""

    def __init__(self, files: Iterable[str]):
        self.by_name: Dict[str, Set[str]] = defaultdict(set)
        self.mod: Dict[str, str] = {}
        for rel in files:
            name = module_name(rel)
            self.mod[rel] = name
            parts = name.split(".")
            for i in range(len(parts)):
                self.by_name[".".join(parts[i:])].add(rel)

    def resolve(self, dotted: str) -> Optional[str]:
        hits = self.by_name.get(dotted)
        return next(iter(hits)) if hits and len(hits) == 1 else None

    @staticmethod
    def _import_kinds(tree: ast.Module) -> Dict[int, str]:
        """id(import node) -> 'runtime' | 'typing' (under ``if TYPE_CHECKING``) | 'lazy' (inside a
        function: the usual way to break an import cycle, so it does not count as one)."""
        kinds: Dict[int, str] = {}

        def is_tc(test) -> bool:
            return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or \
                (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")

        def rec(node, kind):
            for child in ast.iter_child_nodes(node):
                k = kind
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    kinds[id(child)] = kind
                    continue
                if isinstance(child, ast.If) and is_tc(child.test):
                    for s in child.body:
                        rec_one(s, "typing")
                    for s in child.orelse:
                        rec_one(s, kind)
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and kind == "runtime":
                    k = "lazy"
                rec(child, k)

        def rec_one(stmt, kind):
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                kinds[id(stmt)] = kind
            else:
                rec(stmt, kind)
        rec(tree, "runtime")
        return kinds

    def imports_of(self, rel: str, tree: ast.Module) -> List[Tuple[str, int, str]]:
        out: List[Tuple[str, int, str]] = []
        pkg = self.mod[rel].split(".")
        if not rel.endswith("__init__.py"):
            pkg = pkg[:-1]
        kinds = self._import_kinds(tree)
        for n in ast.walk(tree):
            cands: List[str] = []
            if isinstance(n, ast.Import):
                for a in n.names:
                    p = a.name.split(".")
                    cands += [".".join(p[:k]) for k in range(len(p), 0, -1)][:1] + \
                        [".".join(p[:k]) for k in range(len(p) - 1, 0, -1)]
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    base = pkg[:len(pkg) - (n.level - 1)] if n.level > 1 else pkg
                    mod = ".".join(base + ([n.module] if n.module else []))
                else:
                    mod = n.module or ""
                cands = [f"{mod}.{a.name}" if mod else a.name for a in n.names if a.name != "*"] + ([mod] if mod else [])
            for c in cands:
                tgt = self.resolve(c)
                if tgt and tgt != rel:
                    out.append((tgt, n.lineno, kinds.get(id(n), "runtime")))
                    break
        return out


def file_score(issues: List[Dict[str, Any]], code_lines: int) -> int:
    penalty = sum(SEVERITY_WEIGHT[i["severity"]] for i in issues)
    density = penalty / max(1.0, code_lines / 100.0)
    return int(round(100.0 / (1.0 + density / 25.0)))


def grade(score: float) -> Dict[str, str]:
    for lim, g, label, sentence in ((90, "A", "Excellent", "This code is in great shape."),
                                    (80, "B", "Good", "This code is in good shape, with a few things to tidy up."),
                                    (65, "C", "Fair", "This code works but has several parts that deserve attention."),
                                    (50, "D", "Needs work", "This code has many problems that make it harder to maintain."),
                                    (0, "F", "Poor", "This code has serious maintainability problems.")):
        if score >= lim:
            return {"grade": g, "label": label, "sentence": sentence}
    return {"grade": "F", "label": "Poor", "sentence": ""}


GENERATED_NAME_RE = re.compile(r"_pb2(_grpc)?\.pyi?$")
GENERATED_HEAD_RE = re.compile(r"do not edit|@generated\b|\bauto-?generated\b|generated by the protoc", re.I)


def is_generated(rel: str, code: str) -> bool:
    """Code written by a tool (protobuf/gRPC stubs, files marked DO NOT EDIT): shown, never graded."""
    if GENERATED_NAME_RE.search(rel):
        return True
    return bool(GENERATED_HEAD_RE.search("\n".join(code.splitlines()[:12])))


def analyze_files(sources: Dict[str, str], ai: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Static analytics of a whole project (+ merged AI findings per file)."""
    ai = ai or {}
    trees: Dict[str, ast.Module] = {}
    files: Dict[str, Dict[str, Any]] = {}
    issues: List[Dict[str, Any]] = []
    ents_by_file: Dict[str, List[Dict[str, Any]]] = {}
    generated: Set[str] = set()

    for rel, code in sorted(sources.items()):
        lines = code.splitlines()
        code_lines, comment_lines, blank = _line_kinds(lines)
        info: Dict[str, Any] = {"path": rel, "lines": len(lines), "code_lines": code_lines,
                                "comment_lines": comment_lines, "blank_lines": blank}
        if is_generated(rel, code):
            generated.add(rel)
            info["generated"] = True
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError) as e:
            info["parse_error"] = f"Line {getattr(e, 'lineno', '?')}: {getattr(e, 'msg', str(e))}"
            info.update(functions=0, classes=0, avg_complexity=0, max_complexity=0, maintainability=None)
            files[rel] = info
            continue
        trees[rel] = tree
        ents = _entities(tree)
        ents_by_file[rel] = ents
        funcs = [e for e in ents if e["kind"] != "class"]
        ccs = [e["cc"] for e in funcs]
        info.update(functions=len(funcs), classes=sum(e["kind"] == "class" for e in ents),
                    avg_complexity=round(sum(ccs) / len(ccs), 1) if ccs else 0, max_complexity=max(ccs, default=0),
                    maintainability=_maintainability(code))
        files[rel] = info
        if rel in generated:
            continue
        issues += _metric_issues(ents, rel, len(lines))
        issues += _unused_imports(tree, rel)
        issues += _unused_variables(ents, rel)
        issues += _unreachable(tree, rel)

    own_trees = {r: t for r, t in trees.items() if r not in generated}
    own_ents = {r: e for r, e in ents_by_file.items() if r not in generated}
    if own_trees:
        issues += _design_issues(own_trees)

    # ---- dependencies + cycles --------------------------------------------------------
    index = ModuleIndex(trees.keys())
    dep = nx.DiGraph()
    dep.add_nodes_from(trees)
    first_line: Dict[Tuple[str, str], int] = {}
    runtime = nx.DiGraph()
    for rel, tree in trees.items():
        for tgt, line, kind in index.imports_of(rel, tree):
            if dep.has_edge(rel, tgt):
                # keep the strongest kind: a runtime import wins over a typing-only / lazy one
                if kind == "runtime":
                    dep.edges[rel, tgt]["kind"] = "runtime"
            else:
                dep.add_edge(rel, tgt, kind=kind)
            if kind == "runtime":
                runtime.add_edge(rel, tgt)
                first_line.setdefault((rel, tgt), line)
    cycles: List[List[str]] = []
    for comp in nx.strongly_connected_components(runtime):
        if len(comp) < 2:
            continue
        cyc = [u for u, _ in nx.find_cycle(runtime.subgraph(comp))]
        cycles.append(cyc)
        names = " → ".join(index.mod[c].split(".")[-1] or c for c in cyc + cyc[:1])
        for k, rel in enumerate(cyc):
            nxt = cyc[(k + 1) % len(cyc)]
            issues.append(_issue(rel, "Circular Dependency", f"Files import each other in a circle: {names}",
                                 first_line.get((rel, nxt), 1), entity="cycle:" + "|".join(sorted(comp)),
                                 cycle=cyc))
    for rel in trees:
        k = dep.out_degree(rel)
        if k > MANY_DEPENDENCIES:
            issues.append(_issue(rel, "Too Many Dependencies", f"This file depends on {k} other project files",
                                 1, entity="<deps>", metric=k))

    # ---- repeated code ------------------------------------------------------------------
    duplicates = _duplicates(sources, own_trees, own_ents, issues)

    # ---- possibly unused definitions (project-wide; generated code still counts as a user) ---
    issues += _unused_definitions(trees, own_ents, multi_file=len(trees) > 1)
    issues = [i for i in issues if i["file"] not in generated]

    # ---- AI findings ------------------------------------------------------------------------
    for rel, findings in ai.items():
        if rel in files and rel not in generated:
            issues += _merge_ai(rel, findings, [i for i in issues if i["file"] == rel])

    # ---- scores -----------------------------------------------------------------------------
    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for i in issues:
        by_file[i["file"]].append(i)
    for rel, info in files.items():
        fi = by_file.get(rel, [])
        info["issues"] = len(fi)
        info["by_category"] = dict(Counter(i["category"] for i in fi))
        info["by_severity"] = dict(Counter(i["severity"] for i in fi))
        info["score"] = file_score(fi, info["code_lines"]) \
            if "parse_error" not in info and rel not in generated else None
        info["ai_reviewed"] = rel in ai
    scored = [f for f in files.values() if f["score"] is not None]
    total_code = sum(f["code_lines"] for f in scored) or 1
    proj_score = round(sum(f["score"] * max(1, f["code_lines"]) for f in scored) /
                       sum(max(1, f["code_lines"]) for f in scored)) if scored else None

    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: (order[i["severity"]], -i.get("ai_confidence", 0), i["file"], i["line"]))
    all_funcs = [dict({k: v for k, v in e.items() if k != "node"}, file=rel)
                 for rel, ents in own_ents.items() for e in ents if e["kind"] != "class"]
    summary = {
        "files": len(files), "lines": sum(f["lines"] for f in files.values()),
        "code_lines": sum(f["code_lines"] for f in files.values()),
        "functions": sum(f["functions"] for f in files.values()),
        "classes": sum(f["classes"] for f in files.values()),
        "unreadable_files": [f["path"] for f in files.values() if "parse_error" in f],
        "generated_files": sorted(generated),
        "issues": len(issues),
        "by_category": {c: sum(1 for i in issues if i["category"] == c) for c in CATEGORIES},
        "by_severity": {s: sum(1 for i in issues if i["severity"] == s) for s in ("high", "medium", "low")},
        "score": proj_score, **(grade(proj_score) if proj_score is not None else {}),
        "duplication_percent": duplicates["percent"],
        "avg_complexity": round(sum(e["cc"] for e in all_funcs) / len(all_funcs), 1) if all_funcs else 0,
        "most_complex": sorted(({"file": e["file"], "name": e["qualname"], "line": e["line"], "cc": e["cc"],
                                 "loc": e["loc"]} for e in all_funcs), key=lambda e: -e["cc"])[:8],
        "largest_files": sorted(({"path": f["path"], "lines": f["lines"]} for f in files.values()),
                                key=lambda f: -f["lines"])[:8],
        "cycles": [[index.mod.get(c, c) for c in cyc] for cyc in cycles],
        "maintainability": round(sum(f["maintainability"] * max(1, f["code_lines"]) for f in scored
                                     if f.get("maintainability") is not None) / total_code, 1)
        if any(f.get("maintainability") is not None for f in scored) else None,
    }
    return {"summary": summary, "files": files, "issues": issues, "duplicates": duplicates["groups"],
            "categories": CATEGORIES, "_index": index, "_dep": dep, "_trees": trees, "_ents": ents_by_file}


def _duplicates(sources, trees, ents_by_file, issues) -> Dict[str, Any]:
    groups: List[Dict[str, Any]] = []
    covered: Dict[str, Set[int]] = defaultdict(set)
    # 1) whole functions with the same structure (names and literal values may differ)
    prints: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for rel, ents in ents_by_file.items():
        for e in ents:
            if e["kind"] != "class" and e["loc"] >= CLONE_MIN_LINES:
                fp = _function_fingerprint(e["node"])
                if fp:
                    prints[fp].append((rel, e))
    for members in prints.values():
        if len(members) < 2:
            continue
        gid = f"F{len(groups) + 1}"
        occ = [{"file": r, "line": e["line"], "end_line": e["end_line"], "name": e["qualname"]} for r, e in members]
        groups.append({"id": gid, "kind": "function", "lines": members[0][1]["loc"], "occurrences": occ})
        for r, e in members:
            covered[r].update(range(e["line"], e["end_line"] + 1))
            others = [f"{o['name']} ({o['file']})" for o in occ if (o["file"], o["line"]) != (r, e["line"])]
            issues.append(_issue(r, "Duplicate Function", f"'{e['qualname']}' is a copy of "
                                 f"{len(others)} other function{'s' if len(others) > 1 else ''}",
                                 e["line"], e["end_line"], e["qualname"], group=gid, copies=others[:5]))
    # 2) repeated blocks of >= CLONE_MIN_LINES significant lines
    sig = {rel: _significant(code.splitlines()) for rel, code in sources.items() if rel in trees}
    windows: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for rel, sl in sig.items():
        for k in range(len(sl) - CLONE_MIN_LINES + 1):
            if any(sl[k + j][0] in covered[rel] for j in range(CLONE_MIN_LINES)):
                continue
            h = hashlib.sha1("\n".join(t for _, t in sl[k:k + CLONE_MIN_LINES]).encode()).hexdigest()
            windows[h].append((rel, k))
    dup_windows = {h: locs for h, locs in windows.items() if len(locs) > 1}
    seen: Set[Tuple[str, int]] = set()
    starts = sorted((loc for locs in dup_windows.values() for loc in locs))
    loc_hash = {loc: h for h, locs in dup_windows.items() for loc in locs}
    for loc in starts:
        if loc in seen:
            continue
        locs = dup_windows[loc_hash[loc]]
        # same-file overlapping hits (a line pattern repeated inside one window) are not copies
        if len({(r, k // CLONE_MIN_LINES) for r, k in locs}) < 2:
            continue
        length = CLONE_MIN_LINES
        while True:
            nxt = [(r, k + length - CLONE_MIN_LINES + 1) for r, k in locs]
            if all(n in loc_hash for n in nxt) and len({loc_hash[n] for n in nxt}) == 1:
                length += 1
                seen.update(nxt)
            else:
                break
        for r, k in locs:
            for j in range(length - CLONE_MIN_LINES + 1):
                seen.add((r, k + j))
        gid = f"B{len(groups) + 1}"
        occ = []
        for r, k in locs:
            a, b = sig[r][k][0], sig[r][k + length - 1][0]
            occ.append({"file": r, "line": a, "end_line": b})
            covered[r].update(range(a, b + 1))
        groups.append({"id": gid, "kind": "block", "lines": length, "occurrences": occ})
        for o in occ:
            n_other = len(occ) - 1
            sev = "medium" if length >= 12 else "low"
            issues.append(_issue(o["file"], "Duplicate Block", f"{length} lines here are repeated in "
                                 f"{n_other} other place{'s' if n_other > 1 else ''}", o["line"], o["end_line"],
                                 f"block:{gid}", sev, group=gid,
                                 copies=[f"{p['file']}:{p['line']}" for p in occ if p is not o][:5]))
    total_sig = sum(len(sl) for sl in sig.values()) or 1
    dup_lines = sum(len({ln for ln, _ in sl} & covered[rel]) for rel, sl in sig.items())
    return {"groups": groups, "percent": round(100.0 * dup_lines / total_sig, 1)}


def _unused_definitions(trees, ents_by_file, multi_file: bool) -> List[Dict[str, Any]]:
    refs: Set[str] = set()
    for tree in trees.values():
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                refs.add(n.id)
            elif isinstance(n, ast.Attribute):
                refs.add(n.attr)
            elif isinstance(n, ast.ImportFrom):
                refs.update(a.name for a in n.names)
        refs |= _names_in_strings(tree)
    out = []
    for rel, ents in ents_by_file.items():
        base = PurePosixPath(rel).name
        if base in ("setup.py", "conftest.py", "__main__.py", "manage.py") or base.startswith("test"):
            continue
        for e in ents:
            name = e["name"]
            if name in refs or (name.startswith("__") and name.endswith("__")) or name in ("main", "run") \
                    or name.startswith("test") or getattr(e["node"], "decorator_list", None):
                continue
            if e["kind"] == "method" and not name.startswith("_"):
                continue                              # public methods are often called from outside
            if e["kind"] in ("function", "class") and not name.startswith("_") and not multi_file:
                continue                              # a lone file's public functions are its API
            what = {"class": "Class", "method": "Method", "function": "Function"}[e["kind"]]
            out.append(_issue(rel, "Possibly Unused Code", f"{what} '{e['qualname']}' is never used in this project",
                              e["line"], e["end_line"], e["qualname"]))
    return out


MEASURED_SMELLS = {"Long Method", "Long Parameter List", "Large Class", "Complex Method", "Large File"}


def _merge_ai(rel: str, findings: List[Dict[str, Any]], existing: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """GNN findings -> issues. A finding on an entity that already has a rule-based issue of the
    predicted type only adds its confidence to that issue."""
    out = []
    by_entity = defaultdict(list)
    for i in existing:
        by_entity[(i["entity"].split(".")[-1] if i["entity"] else "", i["type"])].append(i)
    for f in findings:
        name = f.get("name") or "<module>"
        conf = float(f.get("max_probability", 0))
        smells = f.get("predicted_smells") or []
        hit = next((by_entity[(name, s["type"])] for s in smells if (name, s["type"]) in by_entity), None)
        if hit:
            for i in hit:
                i["ai_confidence"] = max(i.get("ai_confidence", 0), round(conf, 3))
                i["source"] = "rules+ai"
            continue
        # size / parameter / complexity smells are measured exactly by the rules: if the rules found
        # nothing, the model's claim is contradicted by the measurement, so it is not reported
        smells = [s for s in smells if s["type"] not in MEASURED_SMELLS]
        if f.get("predicted_smells") and not smells:
            continue
        top = smells[0]["type"] if smells else None
        kind = {"class": "Class", "function": "Function", "module": "Module-level code"}.get(f.get("kind"), "Code")
        what = f"{kind} '{name}'" if f.get("kind") != "module" else "Code at the top level of this file"
        likely = ", ".join(f"{s['type']} ({s['probability']:.0%})" for s in smells[:3])
        # AI-only findings are capped at "worth a look": the model agrees only moderately with
        # hand-labelled smells (README_RUN.md section 5); rule-confirmed issues keep their severity
        sev = "medium" if conf >= 0.95 else "low"
        title = f"{what} {PLAIN[top]} (AI review)" if top in PLAIN else f"{what} looks problematic to the AI model"
        out.append(_issue(rel, top or "AI Finding", title,
                          f.get("line", 1), f.get("end_line"), name, sev, "ai", ai_confidence=round(conf, 3),
                          likely=likely))
    return out


# ============================================================================
# Graphs
# ============================================================================
def module_graph(an: Dict[str, Any]) -> Dict[str, Any]:
    dep: nx.DiGraph = an["_dep"]
    in_cycle = {c for cyc in an["summary"]["cycles"] for c in cyc}
    cyc_edges = set()
    for cyc in an["summary"]["cycles"]:
        files = [r for r, m in an["_index"].mod.items() if m in cyc]
        for u, v, d in dep.subgraph(files).edges(data=True):
            if d.get("kind", "runtime") == "runtime":
                cyc_edges.add((u, v))
    nodes = [{"id": r, "label": PurePosixPath(r).name, "path": r, "module": an["_index"].mod.get(r, r),
              "score": an["files"][r].get("score"), "issues": an["files"][r].get("issues", 0),
              "lines": an["files"][r]["lines"], "in_cycle": an["_index"].mod.get(r) in in_cycle,
              "imports": dep.out_degree(r), "imported_by": dep.in_degree(r)} for r in dep.nodes]
    edges = [{"source": u, "target": v, "cycle": (u, v) in cyc_edges, "import_kind": d.get("kind", "runtime")}
             for u, v, d in dep.edges(data=True)]
    return {"kind": "modules", "nodes": nodes, "edges": edges}


def call_graph(an: Dict[str, Any], only_file: Optional[str] = None, limit: int = 400) -> Dict[str, Any]:
    ents = an["_ents"]
    defs: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for rel, es in ents.items():
        for e in es:
            defs[e["name"]].append((rel, e))          # classes too: a call to one is a constructor call
    issues_at = Counter((i["file"], i["entity"]) for i in an["issues"])
    sev_at: Dict[Tuple[str, str], str] = {}
    order = {"high": 0, "medium": 1, "low": 2}
    for i in an["issues"]:
        k = (i["file"], i["entity"])
        if k not in sev_at or order[i["severity"]] < order[sev_at[k]]:
            sev_at[k] = i["severity"]

    def nid(rel, e):
        return f"{rel}::{e['qualname']}"

    G = nx.DiGraph()
    for rel, es in ents.items():
        for e in es:
            if e["kind"] == "class":
                continue
            G.add_node(nid(rel, e), label=e["qualname"], file=rel, line=e["line"], cc=e["cc"], loc=e["loc"],
                       kind=e["kind"], issues=issues_at.get((rel, e["qualname"]), 0),
                       severity=sev_at.get((rel, e["qualname"])))
            fn = e["node"]
            for n in _walk_own(fn):
                if not isinstance(n, ast.Call):
                    continue
                target = None
                if isinstance(n.func, ast.Name):
                    cands = defs.get(n.func.id, [])
                    same = [c for c in cands if c[0] == rel and c[1]["kind"] != "method"]
                    pick = same or [c for c in cands if c[1]["kind"] != "method"]
                    if len(pick) == 1:
                        target = pick[0]
                elif isinstance(n.func, ast.Attribute):
                    cands = [c for c in defs.get(n.func.attr, []) if c[1]["kind"] == "method"]
                    if isinstance(n.func.value, ast.Name) and n.func.value.id in ("self", "cls") and e.get("class"):
                        cands = [c for c in cands if c[0] == rel and c[1].get("class") == e["class"]] or cands
                    if len(cands) == 1:
                        target = cands[0]
                if target and target[1]["kind"] != "class":
                    G.add_edge(nid(rel, e), nid(*target))
                elif target:                          # constructor call -> the class's __init__ if any
                    init = [c for c in defs.get("__init__", []) if c[0] == target[0]
                            and c[1].get("class") == target[1]["name"]]
                    if init:
                        G.add_edge(nid(rel, e), nid(*init[0]))
    if only_file:
        keep = {n for n, a in G.nodes(data=True) if a["file"] == only_file}
        keep |= {v for u in keep for v in G.successors(u)} | {u for v in keep for u in G.predecessors(v)}
        G = G.subgraph(keep).copy()
    truncated = False
    if G.number_of_nodes() > limit:
        truncated = True
        rank = sorted(G.nodes, key=lambda n: -(G.degree(n) + 3 * G.nodes[n]["issues"]))[:limit]
        G = G.subgraph(rank).copy()
    nodes = [{"id": n, **a} for n, a in G.nodes(data=True)]
    edges = [{"source": u, "target": v} for u, v in G.edges if u != v]
    return {"kind": "calls", "nodes": nodes, "edges": edges, "truncated": truncated}


def class_graph(an: Dict[str, Any]) -> Dict[str, Any]:
    classes = {}
    for rel, es in an["_ents"].items():
        for e in es:
            if e["kind"] == "class":
                classes.setdefault(e["name"], []).append((rel, e))
    issues_at = Counter((i["file"], i["entity"]) for i in an["issues"])
    nodes, edges, external = [], [], set()
    for name, items in classes.items():
        for rel, e in items:
            cid = f"{rel}::{e['qualname']}"
            nodes.append({"id": cid, "label": e["qualname"], "file": rel, "line": e["line"], "methods": e["methods"],
                          "loc": e["loc"], "issues": issues_at.get((rel, e["qualname"]), 0), "external": False})
            for b in e["bases"]:
                bname = b.split(".")[-1].split("[")[0]
                if bname in ("object", "Generic", "Protocol"):
                    continue
                if bname in classes:
                    tgt = classes[bname][0]
                    edges.append({"source": cid, "target": f"{tgt[0]}::{tgt[1]['qualname']}"})
                else:
                    external.add(bname)
                    edges.append({"source": cid, "target": f"ext::{bname}"})
    nodes += [{"id": f"ext::{b}", "label": b, "external": True} for b in sorted(external)]
    return {"kind": "classes", "nodes": nodes, "edges": edges}


# ============================================================================
# Compare two versions of a file
# ============================================================================
def side_by_side(before: str, after: str) -> List[Dict[str, Any]]:
    a, b = before.splitlines(), after.splitlines()
    rows: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            rows += [{"t": "same", "l": i1 + k + 1, "r": j1 + k + 1, "lt": a[i1 + k], "rt": b[j1 + k]}
                     for k in range(i2 - i1)]
        else:
            n = max(i2 - i1, j2 - j1)
            for k in range(n):
                li, rj = i1 + k, j1 + k
                left = a[li] if li < i2 else None
                right = b[rj] if rj < j2 else None
                t = "change" if left is not None and right is not None else ("del" if left is not None else "add")
                rows.append({"t": t, "l": li + 1 if left is not None else None, "r": rj + 1 if right is not None else None,
                             "lt": left, "rt": right})
    return rows


def compare_sources(before: str, after: str, rel: str = "file.py", context: Optional[Dict[str, str]] = None,
                    ai_before: Optional[List[Dict[str, Any]]] = None, ai_after: Optional[List[Dict[str, Any]]] = None,
                    ai_context: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Both versions are analysed exactly like the project view analyses the file: inside the rest
    of the project (``context``: repeated code across files, unused definitions, import cycles) and
    with the AI findings, so the numbers match what the Overview and Code tabs show."""
    ctx = {k: v for k, v in (context or {}).items() if k != rel}
    ai_ctx = {k: v for k, v in (ai_context or {}).items() if k != rel}
    ab = analyze_files({**ctx, rel: before}, {**ai_ctx, **({rel: ai_before} if ai_before is not None else {})})
    aa = analyze_files({**ctx, rel: after}, {**ai_ctx, **({rel: ai_after} if ai_after is not None else {})})

    def side(an):
        f = an["files"][rel]
        keep = ("lines", "code_lines", "comment_lines", "functions", "classes", "avg_complexity", "max_complexity",
                "maintainability", "score", "issues", "by_category", "parse_error", "ai_reviewed")
        return {**{k: f.get(k) for k in keep}, **(grade(f["score"]) if f.get("score") is not None else {}),
                "project_score": an["summary"]["score"] if ctx else None,
                "issue_list": [_public(i) for i in an["issues"] if i["file"] == rel]}

    def key(i):
        return (i["type"], i["entity"].split(":")[0] if i["entity"].startswith("block") else i["entity"])
    kb = {key(i): i for i in ab["issues"] if i["file"] == rel}
    ka = {key(i): i for i in aa["issues"] if i["file"] == rel}
    resolved = [_public(kb[k]) for k in kb if k not in ka]
    introduced = [_public(ka[k]) for k in ka if k not in kb]
    try:
        iface = interface_changes(before, after)
    except SyntaxError:
        iface = {"removed": [], "changed": []}
    return {"file": rel, "before": side(ab), "after": side(aa), "resolved": resolved, "introduced": introduced,
            "interface": iface, "rows": side_by_side(before, after)}


def _public(i: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in i.items() if not k.startswith("_")}


def public_analysis(an: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in an.items() if not k.startswith("_")}


# ============================================================================
# Store
# ============================================================================
class Project:
    def __init__(self, pid: str, root: Path, meta: Dict[str, Any]):
        self.id, self.root, self.meta = pid, root, meta
        self.analysis: Optional[Dict[str, Any]] = None
        self.ai: Dict[str, List[Dict[str, Any]]] = {}
        self.ai_status: Dict[str, Any] = {"state": "idle", "done": 0, "total": 0}
        self.lock = threading.RLock()

    @property
    def files_dir(self) -> Path:
        return self.root / "files"

    @property
    def original_dir(self) -> Path:
        return self.root / "original"

    def paths(self) -> List[str]:
        return list(self.meta.get("files", []))

    def safe_path(self, rel: str, base: Optional[Path] = None) -> Path:
        rel = (rel or "").replace("\\", "/")
        if rel not in self.meta.get("files", []):
            raise KeyError(rel)
        p = ((base or self.files_dir) / rel).resolve()
        if (base or self.files_dir).resolve() not in p.parents:
            raise KeyError(rel)
        return p

    def read(self, rel: str) -> str:
        return self.safe_path(rel).read_text(encoding="utf-8", errors="replace")

    def sources(self) -> Dict[str, str]:
        return {rel: self.read(rel) for rel in self.paths()}

    def save_meta(self) -> None:
        tmp = self.root / "project.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        os.replace(tmp, self.root / "project.json")

    # AI findings survive a server restart; each entry is tied to the exact file content it describes
    def _digest(self, rel: str) -> str:
        return hashlib.sha1(self.read(rel).encode("utf-8", "replace")).hexdigest()

    def load_ai(self) -> None:
        try:
            saved = json.loads((self.root / "ai.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for rel, entry in saved.items():
            try:
                if isinstance(entry, dict) and entry.get("sha") == self._digest(rel):
                    self.ai[rel] = entry.get("findings") or []
            except (KeyError, OSError):
                continue

    def save_ai(self) -> None:
        data = {}
        for rel, findings in list(self.ai.items()):
            try:
                data[rel] = {"sha": self._digest(rel), "findings": findings}
            except (KeyError, OSError):
                continue
        tmp = self.root / "ai.json.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.root / "ai.json")

    def card(self) -> Dict[str, Any]:
        s = (self.analysis or {}).get("summary", {})
        return {"id": self.id, **{k: self.meta.get(k) for k in ("name", "source", "created", "github")},
                "files": len(self.paths()), "score": s.get("score"), "grade": s.get("grade"),
                "issues": s.get("issues"), "changed": sorted(self.meta.get("changed", []))}


class ProjectStore:
    def __init__(self, root: Path = WORKSPACES_DIR):
        self.root = root
        self.projects: Dict[str, Project] = {}
        self.lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        for d in sorted(self.root.iterdir()):
            meta = d / "project.json"
            if d.is_dir() and meta.exists():
                try:
                    p = Project(d.name, d, json.loads(meta.read_text(encoding="utf-8")))
                    p.load_ai()
                    self.projects[d.name] = p
                except (OSError, json.JSONDecodeError):
                    continue

    # ---- create -------------------------------------------------------------------------
    def create(self, name: str, source: str, files: Dict[str, bytes], skipped: Dict[str, int],
               extra: Optional[Dict[str, Any]] = None) -> Project:
        if not files:
            raise IngestError("No Python (.py) files were found to analyse.")
        pid = uuid.uuid4().hex[:12]
        root = self.root / pid
        for sub in ("files", "original"):
            for rel, blob in files.items():
                p = root / sub / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(blob)
        meta = {"name": name[:120] or "Project", "source": source, "created": time.strftime("%Y-%m-%d %H:%M"),
                "files": sorted(files), "skipped": skipped, "changed": [], "history": [], **(extra or {})}
        proj = Project(pid, root, meta)
        proj.save_meta()
        with self.lock:
            self.projects[pid] = proj
        return proj

    def from_upload(self, filename: str, data: bytes) -> Project:
        name = PurePosixPath((filename or "upload").replace("\\", "/")).name
        if len(data) > MAX_UPLOAD_BYTES:
            raise IngestError(f"The upload is larger than {MAX_UPLOAD_BYTES // 2 ** 20} MB.")
        if name.lower().endswith(".zip"):
            files, skipped = read_zip(data)
            return self.create(name[:-4], "zip", files, skipped)
        if name.lower().endswith(".py"):
            if len(data) > MAX_FILE_BYTES:
                raise IngestError("This file is larger than 1 MB.")
            return self.create(name, "file", {name: data}, {})
        raise IngestError("Upload a Python file (.py) or a zipped project (.zip).")

    def from_github(self, url: str) -> Project:
        files, skipped, gh = clone_github(url)
        return self.create(f"{gh['owner']}/{gh['repo']}", "github", files, skipped, {"github": gh})

    def from_samples(self) -> Project:
        files, skipped = read_tree(SAMPLES_DIR)
        return self.create("Sample project", "sample", files, skipped)

    # ---- access -------------------------------------------------------------------------
    def get(self, pid: str) -> Project:
        p = self.projects.get(pid)
        if p is None:
            raise KeyError(pid)
        return p

    def list(self) -> List[Dict[str, Any]]:
        return sorted((p.card() for p in self.projects.values()), key=lambda c: c.get("created") or "", reverse=True)

    def delete(self, pid: str) -> None:
        with self.lock:
            p = self.projects.pop(pid)
        shutil.rmtree(p.root, ignore_errors=True)

    def analysis(self, p: Project, refresh: bool = False) -> Dict[str, Any]:
        with p.lock:
            if p.analysis is None or refresh:
                p.analysis = analyze_files(p.sources(), p.ai)
            return p.analysis

    # ---- edits ----------------------------------------------------------------------------
    def write_file(self, p: Project, rel: str, code: str) -> None:
        compile(code, rel, "exec")                    # never store code that does not parse
        target = p.safe_path(rel)
        with p.lock:
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(code, encoding="utf-8")
            os.replace(tmp, target)
            orig = p.safe_path(rel, p.original_dir).read_text(encoding="utf-8", errors="replace")
            changed = set(p.meta.get("changed", []))
            (changed.add if code != orig else changed.discard)(rel)
            p.meta["changed"] = sorted(changed)
            p.meta.setdefault("history", []).append({"file": rel, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                     "action": "updated" if code != orig else "restored"})
            p.meta["history"] = p.meta["history"][-200:]
            p.save_meta()
            if p.ai.pop(rel, None) is not None:
                p.save_ai()
            p.analysis = None

    def restore_file(self, p: Project, rel: str) -> None:
        self.write_file(p, rel, p.safe_path(rel, p.original_dir).read_text(encoding="utf-8", errors="replace"))

    def zip_bytes(self, p: Project) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel in p.paths():
                zf.write(p.safe_path(rel), arcname=rel)
        return buf.getvalue()

    # ---- background AI review ------------------------------------------------------------------
    def start_ai(self, p: Project, analyse_fn: Callable[[str, str], Optional[List[Dict[str, Any]]]],
                 max_files: int = 400, max_lines: int = 4000) -> None:
        with p.lock:
            if p.ai_status["state"] == "running":
                return
            todo = [r for r in p.paths() if r not in p.ai]
            an = self.analysis(p)
            todo = [r for r in todo if "parse_error" not in an["files"].get(r, {})
                    and not an["files"].get(r, {}).get("generated")
                    and an["files"].get(r, {}).get("lines", 0) <= max_lines][:max_files]
            if not todo:
                p.ai_status = {**p.ai_status, "state": "done"}
                return
            p.ai_status = {"state": "running", "done": 0, "total": len(todo)}

        def run():
            for k, rel in enumerate(todo, 1):
                try:
                    res = analyse_fn(p.read(rel), rel)
                except Exception:  # noqa: BLE001 - one bad file must not stop the review
                    res = []
                if res is None:                          # no trained model: the review is unavailable
                    with p.lock:
                        p.ai_status = {"state": "unavailable", "done": 0, "total": 0}
                    return
                with p.lock:
                    p.ai[rel] = res
                    p.ai_status["done"] = k
                    if k % 10 == 0 or k == len(todo):
                        p.analysis = None
                        p.save_ai()
            with p.lock:
                p.ai_status["state"] = "done"
                p.analysis = None
        threading.Thread(target=run, name=f"nodus-ai-{p.id}", daemon=True).start()
