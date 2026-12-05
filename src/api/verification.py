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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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


def _entities(tree: ast.AST) -> Dict[str, ast.AST]:
    """Qualified name -> definition, with the same naming as metric_smells."""
    out: Dict[str, ast.AST] = {}

    def visit(node, prefix: str):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(prefix + n.name, n)
                visit(n, prefix + n.name + ".")
            else:
                visit(n, prefix)
    visit(tree, "")
    return out


_SMELL_HINTS = {
    "Long Parameter List": "a helper should take the object itself (self) or one small parameter object, not "
                           "its fields one by one",
    "Data Clumps": "the same parameter group recurs; a helper that takes the group again is one more "
                   "occurrence - pass the object that holds them instead",
    "Feature Envy": "the method mostly reads another object's attributes (ATFD = foreign attributes, LAA = "
                    "share of own attributes); keep that logic with the object or pass the computed values",
    "Long Method": "split the body into helpers with few parameters",
    "Complex Method": "replace branch chains by tables, early returns or helpers",
    "Large Class": "move a cohesive group of methods and the state they use into a collaborator",
}


def explain_smells(code: str, items: Sequence[str]) -> List[str]:
    """For each "Type @ entity" (as metric_smells reports it on ``code``): the item plus the measured
    value against its threshold and a short hint, e.g.
    "Long Parameter List @ _build (7 parameters: a, b, c, d, e, f, g; limit 5) - <hint>".
    Deterministic; an item that cannot be explained is returned unchanged."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return list(items)
    ents = _entities(tree)
    design = {}
    for f in design_rules.detect({"m.py": tree}):
        q = ".".join(x for x in (f.class_name, f.method_name) if x)
        design[(f.smell_type, q)] = f.description.split(": ", 1)[-1]
    out = []
    for item in items:
        if " @ " not in item:
            out.append(item)
            continue
        kind, ent = (x.strip() for x in item.split(" @ ", 1))
        node, detail = ents.get(ent), None
        if (kind, ent) in design:
            detail = design[(kind, ent)]
        elif node is not None:
            loc = (node.end_lineno or node.lineno) - node.lineno + 1
            if kind == "Long Method":
                detail = f"{loc} lines; limit {LONG_METHOD_LOC}"
            elif kind == "Complex Method" and not isinstance(node, ast.ClassDef):
                detail = f"cyclomatic complexity {_cyclomatic(node)}; limit {COMPLEX_METHOD_CC}"
            elif kind == "Long Parameter List" and not isinstance(node, ast.ClassDef):
                ps = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                      if a.arg not in ("self", "cls")]
                detail = f"{len(ps)} parameters: {', '.join(ps)}; limit {LONG_PARAMETER_LIST}"
            elif kind == "Large Class" and isinstance(node, ast.ClassDef):
                meths = sum(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) for c in node.body)
                detail = (f"{loc} lines, {meths} methods; limits {LARGE_CLASS_LOC} lines, "
                          f"{LARGE_CLASS_METHODS} methods")
        hint = _SMELL_HINTS.get(kind)
        text = item + (f" ({detail})" if detail else "") + (f" - {hint}" if hint else "")
        out.append(text)
    return out


def helper_signature_problems(signatures: Sequence[str]) -> List[str]:
    """Planned helper signatures ("name(a, b, c)" or "def name(self, a): ...") that would themselves
    trip the Long Parameter List rule. Unparsable signatures are skipped (not guessed)."""
    probs = []
    for sig in signatures:
        s = sig.strip().rstrip(":").strip()
        s = s[4:].strip() if s.startswith("def ") else s
        s = s.split("->", 1)[0].strip()
        try:
            fn = ast.parse(f"def {s}:\n    pass\n").body[0]
        except SyntaxError:
            continue
        ps = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs if a.arg not in ("self", "cls")]
        if len(ps) > LONG_PARAMETER_LIST:
            probs.append(f"planned helper {fn.name} has {len(ps)} parameters ({', '.join(ps)}); the Long Parameter "
                         f"List limit is {LONG_PARAMETER_LIST}")
    return probs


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
# syntax gate / "no change"
# ------------------------------------------------------------------------------------------
def syntax_error(code: str) -> Optional[str]:
    """None if ``code`` parses, else 'line N: message'."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"line {e.lineno}: {e.msg}"
    except (ValueError, RecursionError) as e:
        return f"{type(e).__name__}: {e}"


def ast_unchanged(original: str, patched: str) -> bool:
    """True when the two modules have the same AST (only formatting / comments differ)."""
    try:
        return ast.dump(ast.parse(original)) == ast.dump(ast.parse(patched))
    except SyntaxError:
        return False


# ------------------------------------------------------------------------------------------
# external callers (other files of the repository)
# ------------------------------------------------------------------------------------------
_FN = (ast.FunctionDef, ast.AsyncFunctionDef)


def _bound_names(body: List[ast.stmt]) -> Dict[str, ast.AST]:
    """Names bound at the top level of a module (definitions, assignments, imports), including
    inside top-level if / try / with blocks."""
    out: Dict[str, ast.AST] = {}

    def targets(t, node):
        if isinstance(t, ast.Name):
            out[t.id] = node
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                targets(e, node)
        elif isinstance(t, ast.Starred):
            targets(t.value, node)

    def visit(stmts):
        for n in stmts:
            if isinstance(n, _FN + (ast.ClassDef,)):
                out[n.name] = n
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    targets(t, n)
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
                targets(n.target, n)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    if a.name != "*":
                        out[(a.asname or a.name).split(".")[0]] = n
            elif isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.While)) or \
                    type(n).__name__ == "TryStar":
                for field_name in ("body", "orelse", "finalbody"):
                    visit(getattr(n, field_name, []) or [])
                for h in getattr(n, "handlers", []) or []:
                    visit(h.body)
    visit(body)
    return out


def _class_members(cls: ast.ClassDef) -> Dict[str, ast.AST]:
    out: Dict[str, ast.AST] = {}
    for n in cls.body:
        if isinstance(n, _FN):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = n
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out[n.target.id] = n
    return out


def _decorators(fn) -> Set[str]:
    out = set()
    for d in getattr(fn, "decorator_list", []):
        node = d.func if isinstance(d, ast.Call) else d
        out.add(node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", ""))
    return out


class _ModuleAPI:
    """What a module defines: top-level names and per-class members (with in-module bases)."""

    def __init__(self, code: str):
        tree = ast.parse(code)
        self.names = _bound_names(tree.body)
        self.classes = {n: v for n, v in self.names.items() if isinstance(v, ast.ClassDef)}

    def member(self, cls: str, name: str, _seen: Optional[Set[str]] = None) -> Optional[ast.AST]:
        """The member ``name`` of class ``cls``, following bases defined in this module. None if
        not found here (it may still be inherited from a base outside the module)."""
        seen = _seen or set()
        c = self.classes.get(cls)
        if c is None or cls in seen:
            return None
        m = _class_members(c).get(name)
        if m is not None:
            return m
        for b in c.bases:
            if isinstance(b, ast.Name) and b.id in self.classes:
                found = self.member(b.id, name, seen | {cls})
                if found is not None:
                    return found
        return None

    def has_external_base(self, cls: str) -> bool:
        c = self.classes.get(cls)
        return c is not None and any(not (isinstance(b, ast.Name) and b.id in self.classes) and
                                     ast.unparse(b) != "object" for b in c.bases)


def _signature(fn, drop_first: bool):
    import inspect
    P = inspect.Parameter
    a = fn.args
    params = []
    positional = [(x.arg, P.POSITIONAL_ONLY) for x in a.posonlyargs] + [(x.arg, P.POSITIONAL_OR_KEYWORD) for x in a.args]
    n_def = len(a.defaults)
    for i, (name, kind) in enumerate(positional):
        has_default = i >= len(positional) - n_def
        params.append(P(name, kind, default=None if has_default else P.empty))
    if a.vararg:
        params.append(P(a.vararg.arg, P.VAR_POSITIONAL))
    for k, d in zip(a.kwonlyargs, a.kw_defaults):
        params.append(P(k.arg, P.KEYWORD_ONLY, default=P.empty if d is None else None))
    if a.kwarg:
        params.append(P(a.kwarg.arg, P.VAR_KEYWORD))
    if drop_first and params and params[0].kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD):
        params = params[1:]
    return inspect.Signature(params)


def _binds(fn, call: ast.Call, drop_first: bool) -> Optional[bool]:
    """Whether the call's arguments (as written) bind to ``fn``'s signature. None when the call
    uses *args / **kwargs (the arguments are unknown) or fn is not a function."""
    if not isinstance(fn, _FN):
        return None
    if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return None
    try:
        _signature(fn, drop_first).bind(*([None] * len(call.args)), **{k.arg: None for k in call.keywords})
        return True
    except TypeError:
        return False


def _drop_for(member, via_instance: bool) -> bool:
    decos = _decorators(member)
    if "staticmethod" in decos:
        return False
    if "classmethod" in decos:
        return True
    return via_instance


def _ctor(api: _ModuleAPI, cls: str) -> Tuple[Optional[ast.AST], bool]:
    """(the __init__ that a call of ``cls`` binds to, whether its signature is known)."""
    c = api.classes.get(cls)
    if c is None or "dataclass" in _decorators(c):
        return None, False
    init = api.member(cls, "__init__")
    if init is None:
        return None, not api.has_external_base(cls)      # no __init__ anywhere: object() takes no args
    return init, True


def _dotted(node) -> Optional[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _import_base(index, rel: str, node: ast.ImportFrom) -> str:
    pkg = index.mod[rel].split(".")
    if not rel.endswith("__init__.py"):
        pkg = pkg[:-1]
    if node.level:
        base = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
        return ".".join(base + ([node.module] if node.module else []))
    return node.module or ""


# Parsed files and module indexes, reused across calls: the caller check runs on every attempt and
# repository_check runs it once per changed module, over repositories of thousands of files (django:
# ~2,800). The trees are only read, never modified.
_TREE_CACHE_MAX = 30000
_trees: Dict[Tuple[str, int], Optional[ast.Module]] = {}
_indexes: Dict[int, Any] = {}


def _parsed(rel: str, code: str) -> Optional[ast.Module]:
    key = (rel, hash(code))
    if key not in _trees:
        if len(_trees) >= _TREE_CACHE_MAX:
            _trees.clear()
        try:
            _trees[key] = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            _trees[key] = None
    return _trees[key]


def _module_index(sources: Dict[str, str]):
    from src.api.projects import ModuleIndex
    key = hash(frozenset(sources))
    if key not in _indexes:
        if len(_indexes) > 16:
            _indexes.clear()
        _indexes[key] = ModuleIndex(sources.keys())
    return _indexes[key]


def external_breaks(sources: Dict[str, str], rel: str, original: str, patched: str,
                    collect: Optional[List[Dict[str, Any]]] = None, strict: bool = False) -> Dict[str, Any]:
    """Uses, in *other* files of the project, of names defined in module ``rel``, and the ones the
    patch breaks: a used name that no longer exists, or a call whose arguments (positional count and
    keyword names as written) no longer bind to the new signature. Private names count too.

    Calls through receivers that cannot be resolved to a class of the module are counted in
    ``external_callers`` but not checked (``resolved`` is the checked share). With ``collect``,
    every resolved use is appended as {file, line, symbol, text} (graph_summary's repository level).

    ``strict`` (repository mode, where ``sources`` are the *patched* files and the callers may have
    been rewritten): a checked call that does not bind to the new signature is a break even if it
    did not bind to the old one either. repository_check subtracts the calls that already failed
    to bind before the patch, so a pre-existing mismatch is not blamed on it."""
    if not sources or rel not in sources:
        return {"external_callers": 0, "resolved": 0, "breaks": [], "files": 0}
    index = _module_index(sources)
    before, after = _ModuleAPI(original), _ModuleAPI(patched)
    method_names = {m for c in before.classes.values() for m in _class_members(c)}
    trees: Dict[str, ast.Module] = {}
    for f, code in sources.items():
        if f == rel or not f.endswith(".py"):
            continue
        tree = _parsed(f, code)
        if tree is not None:
            trees[f] = tree

    def resolve(dotted: str) -> Optional[str]:
        return index.resolve(dotted) if dotted else None

    # names re-exported from the module (e.g. pkg/__init__.py: from .sessions import Session)
    exports: Dict[Tuple[str, str], str] = {}          # (file, local name) -> symbol of `rel`
    for _ in range(3):
        changed = False
        for f, tree in trees.items():
            for n in tree.body:
                if not isinstance(n, ast.ImportFrom):
                    continue
                src = resolve(_import_base(index, f, n))
                for a in n.names:
                    if a.name == "*":
                        continue
                    sym = a.name if src == rel else exports.get((src, a.name)) if src else None
                    key = (f, a.asname or a.name)
                    if sym and key not in exports:
                        exports[key] = sym
                        changed = True
        if not changed:
            break

    uses = resolved = 0
    breaks: List[str] = []
    files_using = set()

    def report(f: str, node, text: str) -> None:
        breaks.append(f"{f}:{getattr(node, 'lineno', '?')} {text}")

    def note(f: str, node, symbol: str) -> None:
        if collect is not None:
            collect.append({"file": f, "line": getattr(node, "lineno", 0), "symbol": symbol,
                            "text": " ".join(ast.unparse(node)[:160].split())})

    def check_name(f: str, node, sym: str, what: str) -> None:
        nonlocal uses, resolved
        uses += 1
        resolved += 1
        files_using.add(f)
        note(f, node, sym)
        if sym in before.names and sym not in after.names:
            report(f, node, f"{what} '{sym}', which the patch removes")

    def check_call(f: str, call: ast.Call, sym: str) -> None:
        nonlocal uses, resolved
        uses += 1
        files_using.add(f)
        note(f, call, sym)
        if sym not in after.names:
            resolved += 1
            if sym in before.names:
                report(f, call, f"calls {ast.unparse(call)[:120]}: '{sym}' was removed")
            return
        if sym in before.classes:
            old, known_old = _ctor(before, sym)
            new, known_new = _ctor(after, sym)
            if not (known_old and known_new):
                return
            resolved += 1
            ok_old = _binds(old, call, True) if old is not None else (not call.args and not call.keywords)
            ok_new = _binds(new, call, True) if new is not None else (not call.args and not call.keywords)
        else:
            resolved += 1
            ok_old = _binds(before.names[sym], call, False) if sym in before.names else None
            ok_new = _binds(after.names[sym], call, False)
        if (ok_old or strict) and ok_new is False:
            report(f, call, f"calls {ast.unparse(call)[:120]}: the arguments no longer fit the new signature")

    def check_member(f: str, node, cls: str, name: str, call: Optional[ast.Call], via_instance: bool) -> None:
        nonlocal uses, resolved
        uses += 1
        resolved += 1
        files_using.add(f)
        note(f, node, f"{cls}.{name}")
        old_m, new_m = before.member(cls, name), after.member(cls, name)
        if old_m is None:
            return                                   # inherited from outside the module: not ours
        if new_m is None:
            if not after.has_external_base(cls) or cls not in after.classes:
                report(f, node, f"uses {cls}.{name}, which the patch removes")
            return
        if call is not None and isinstance(old_m, _FN) and "property" not in _decorators(old_m):
            ok_old = _binds(old_m, call, _drop_for(old_m, via_instance))
            ok_new = _binds(new_m, call, _drop_for(new_m, via_instance))
            if (ok_old or strict) and ok_new is False:
                report(f, call, f"calls {ast.unparse(call)[:120]}: the arguments no longer fit "
                                f"{cls}.{name}'s new signature")

    def nonlocal_count():
        nonlocal uses
        uses += 1

    for f, tree in trees.items():
        names: Dict[str, str] = {}                   # local name -> symbol of rel
        aliases: Dict[str, str] = {}                 # dotted alias -> project file
        imports_rel = False
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                base = _import_base(index, f, n)
                src = resolve(base)
                for a in n.names:
                    if a.name == "*":
                        if src == rel:
                            imports_rel = True
                        continue
                    local = a.asname or a.name
                    sub = resolve(f"{base}.{a.name}" if base else a.name)
                    if sub is not None and sub != src:
                        aliases[local] = sub             # from pkg import module
                        imports_rel |= sub == rel
                        continue
                    sym = a.name if src == rel else exports.get((src, a.name)) if src else None
                    if sym:
                        names[local] = sym
                        imports_rel = True
                        check_name(f, n, sym, f"imports {a.name} as {local}" if a.asname else "imports")
            elif isinstance(n, ast.Import):
                for a in n.names:
                    target = resolve(a.name)
                    if target is None:
                        continue
                    aliases[a.asname or a.name] = target
                    imports_rel |= target == rel
        if not names and not aliases:
            continue

        def symbol_of(expr) -> Optional[str]:
            if isinstance(expr, ast.Name) and expr.id in names:
                return names[expr.id]
            if isinstance(expr, ast.Attribute):
                d = _dotted(expr.value)
                tgt = aliases.get(d) if d else None
                if tgt == rel:
                    return expr.attr
                if tgt is not None:
                    return exports.get((tgt, expr.attr))
            return None

        handled: Set[int] = set()

        def scan(body_nodes, inst_vars: Dict[str, str], cls_ctx: Optional[Tuple[str, Set[str]]]):
            """inst_vars: variable -> class symbol; cls_ctx: (base class symbol, own members) inside a
            class of this file that subclasses a class of the module."""
            local_vars = dict(inst_vars)
            for stmt in body_nodes:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) \
                        and isinstance(stmt.value, ast.Call):
                    s = symbol_of(stmt.value.func)
                    if s in before.classes:
                        local_vars[stmt.targets[0].id] = s
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    s = symbol_of(stmt.annotation)
                    if s in before.classes:
                        local_vars[stmt.target.id] = s
            for stmt in body_nodes:
                if isinstance(stmt, ast.ClassDef):
                    base = next((symbol_of(b) for b in stmt.bases if symbol_of(b) in before.classes), None)
                    own = set(_class_members(stmt))
                    for b in stmt.bases:
                        visit_expr(b, local_vars, None)
                    scan(stmt.body, local_vars, (base, own) if base else None)
                    continue
                if isinstance(stmt, _FN):
                    fvars = dict(local_vars)
                    for arg in stmt.args.posonlyargs + stmt.args.args + stmt.args.kwonlyargs:
                        s = symbol_of(arg.annotation) if arg.annotation is not None else None
                        if s in before.classes:
                            fvars[arg.arg] = s
                    for d in stmt.decorator_list + stmt.args.defaults + [x for x in stmt.args.kw_defaults if x]:
                        visit_expr(d, local_vars, cls_ctx)
                    scan(stmt.body, fvars, cls_ctx)
                    continue
                visit_expr(stmt, local_vars, cls_ctx)

        def visit_expr(root, inst_vars, cls_ctx):
            for node in ast.walk(root):
                if id(node) in handled:
                    continue
                if isinstance(node, (ast.ClassDef,) + _FN) and node is not root:
                    continue
                if isinstance(node, ast.Call):
                    func = node.func
                    s = symbol_of(func)
                    if s is not None:
                        handled.add(id(func))
                        check_call(f, node, s)
                        continue
                    if isinstance(func, ast.Attribute):
                        recv, m = func.value, func.attr
                        cls, via_instance = None, True
                        if isinstance(recv, ast.Call) and symbol_of(recv.func) in before.classes:
                            cls = symbol_of(recv.func)
                        elif isinstance(recv, ast.Name) and recv.id in inst_vars:
                            cls = inst_vars[recv.id]
                        elif symbol_of(recv) in before.classes:
                            cls, via_instance = symbol_of(recv), False
                            handled.add(id(recv))
                        elif cls_ctx and isinstance(recv, ast.Name) and recv.id in ("self", "cls") \
                                and m not in cls_ctx[1]:
                            cls = cls_ctx[0]
                        elif cls_ctx and isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name) \
                                and recv.func.id == "super":
                            cls = cls_ctx[0]
                        if cls is not None:
                            handled.add(id(func))
                            check_member(f, node, cls, m, node, via_instance)
                        elif m in method_names and imports_rel:
                            nonlocal_count()
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    s = symbol_of(node)
                    if s is not None and isinstance(node.value, (ast.Name, ast.Attribute)):
                        d = _dotted(node.value)
                        if d in aliases:
                            handled.add(id(node))
                            check_name(f, node, s, "uses")

        scan(tree.body, {}, None)

    return {"external_callers": uses, "resolved": resolved, "breaks": breaks, "files": len(files_using)}


# ------------------------------------------------------------------------------------------
# repository mode (instructions_agents_v2.md §4, R1)
# ------------------------------------------------------------------------------------------
def internal_call_mismatches(code: str) -> Set[str]:
    """Calls inside a module that do not bind to the module's own definitions: ``f(...)`` of a
    top-level function and ``self.m(...)`` / ``cls.m(...)`` of a method of the enclosing top-level
    class. Name shadowing is not resolved, so the result is only meaningful as a difference between
    the original and the patched module (repository_check)."""
    tree = ast.parse(code)
    tops = {n.name: n for n in tree.body if isinstance(n, _FN)}
    out: Set[str] = set()

    def calls(root, cls: Optional[ast.ClassDef]):
        members = _class_members(cls) if cls is not None else {}
        for node in ast.walk(root):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            target, drop = None, False
            if isinstance(fn, ast.Name) and fn.id in tops:
                target = tops[fn.id]
            elif cls is not None and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) \
                    and fn.value.id in ("self", "cls") and isinstance(members.get(fn.attr), _FN):
                target = members[fn.attr]
                drop = _drop_for(target, True)
            if target is not None and _binds(target, node, drop) is False:
                out.add(" ".join(ast.unparse(node).split())[:160])

    for n in tree.body:
        calls(n, n if isinstance(n, ast.ClassDef) else None)
    return out


def _break_key(b: str) -> Tuple[str, str]:
    """'file:line text' -> (file, text): the same mismatch at a shifted line is the same mismatch."""
    head, _, text = b.partition(" ")
    return head.rsplit(":", 1)[0], text


_baseline: Dict[Tuple[str, int], Set[Tuple[str, str]]] = {}


def _sources_key(sources: Dict[str, str]) -> int:
    """A cheap in-process key of a repository version (str hashes are cached by Python)."""
    return hash(frozenset((k, hash(v)) for k, v in sources.items()))


def repository_check(sources: Dict[str, str], patched: Dict[str, str], rel: str, target: str,
                     edited: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """Checks of a multi-file patch (``patched``: the changed files) against the repository
    ``sources``:

    * interface    every public name (not private by convention) of every changed module keeps a
                   call-compatible signature (interface_changes); modules with a private path
                   component are internal and skipped;
    * signatures   the edited call-site entities (every edited entity but the target) keep their
                   own parameters;
    * callers      every use of a changed module's names anywhere in the patched repository still
                   resolves and binds (external_breaks, strict) and the module's own calls still bind
                   (internal_call_mismatches), minus the mismatches that existed before the patch;
    * smells       target smells resolved in the target module (smell_delta) and smells introduced
                   in any changed module."""
    from src.api import repo_patch as rp
    after_sources = {**sources, **patched}
    removed: List[str] = []
    incompatible: List[str] = []
    signature_changes: List[str] = []
    breaks: List[str] = []
    callers = resolved = 0
    introduced: List[str] = []
    repo_key = _sources_key(sources)
    for f in sorted(patched):
        old, new = sources.get(f, ""), patched[f]
        label = "" if f == rel else f"{f}: "
        if not rp.private_module(f):
            ic = interface_changes(old, new)
            removed += [label + x for x in ic["removed"]]
            incompatible += [label + x for x in ic["changed"]]
        # callers of this module anywhere in the patched repository
        key = (f, repo_key)
        if key not in _baseline:
            pre = external_breaks(sources, f, old, old, strict=True)["breaks"]
            _baseline[key] = {_break_key(b) for b in pre}
        ext = external_breaks(after_sources, f, old, new, strict=True)
        callers += ext["external_callers"]
        resolved += ext["resolved"]
        breaks += [b for b in ext["breaks"] if _break_key(b) not in _baseline[key]]
        inner = internal_call_mismatches(new) - internal_call_mismatches(old)
        breaks += [f"{f}: call {c} no longer fits the definition in the same module" for c in sorted(inner)]
        if f != rel:
            before_s = metric_smells(old)
            introduced += [f"{t} @ {f}::{e}" for t, e in sorted(metric_smells(new) - before_s)]
    top_target = target.split(".")[0]
    for f, ent in edited:
        if f == rel and ent.split(".")[0] == top_target:
            continue
        try:
            o = rp.find_entity(ast.parse(sources[f]), ent)
            n = rp.find_entity(ast.parse(after_sources[f]), ent)
        except (KeyError, SyntaxError):
            continue
        if o is not None and n is None:
            signature_changes.append(f"{f} :: {ent} was removed")
        elif o is not None and rp.signature_text(o) != rp.signature_text(n):
            signature_changes.append(f"{f} :: {ent} changed its parameters ({rp.signature_text(o)} -> "
                                     f"{rp.signature_text(n)}); call-site entities keep their signatures")
    target_code = patched.get(rel, sources[rel])
    sd = smell_delta(sources[rel], target_code, top_target)
    return {"removed": removed, "incompatible": incompatible, "signature_changes": signature_changes,
            "breaks": breaks, "external_callers": callers, "external_resolved": resolved,
            "smells": {**sd, "introduced": sd["introduced"] + introduced},
            "target_missing": top_target not in _defined_names(target_code)}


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
