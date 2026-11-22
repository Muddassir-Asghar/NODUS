#!/usr/bin/env python3
"""
Nodus - rule-based design-smell detectors (src/data_prep/design_rules.py).

Why this module exists
----------------------
Radon / Pylint / Flake8 / Smellcheck almost never report the *design* smells that human
annotators label (Feature Envy, Middle Man, Shotgun Surgery, ...): in the post-audit corpus
these types had < 200 training positives each, so the GNN could not learn them and the
expert split (59% such smells) did not transfer.

Each detector below implements a published, metric-based definition with the published or
conventional threshold. Thresholds were fixed up front and were NOT tuned on the expert
(SmellyCodeDataset) files - those remain an untouched test set; label_mapper never uses
oracle rows for the expert split.

    Feature Envy        Lanza & Marinescu (2006): ATFD > FEW and LAA < 1/3 and FDP <= FEW, FEW = 3
    Data Clumps         Fowler (1999): >= 3 parameters that recur together in >= 3 signatures of a module
    Middle Man          Fowler (1999): >= half of a class's (>= 3) methods only delegate to another object
    Inappropriate       Fowler (1999): a class reaches into other objects' private members
      Intimacy            (>= 3 distinct ``obj._attr`` accesses on non-self objects)
    Refused Bequest     Fowler (1999): a subclass overrides a non-trivial inherited method with a stub
                          (pass / raise NotImplementedError)
    Speculative         Fowler (1999): an abstract class (ABC / abstractmethod / NotImplementedError
      Generality          stubs) with at most one subclass in the repository
    Shotgun Surgery     Marinescu (2004): CM > 7 calling methods spread over CC > 5 classes / modules
                          (name-resolved call graph; only names defined once in the repository)
    Parallel            Fowler (1999): two in-repo hierarchies (>= 2 subclasses each) whose subclass
      Inheritance         name stems coincide (>= 2 shared stems, >= half of the smaller hierarchy)

Divergent Change needs change history and is not detected here.

All detectors are pure-AST, repository-scoped, deterministic and fast (no subprocesses).
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Set, Tuple

FEW = 3                      # Lanza & Marinescu "FEW"
SHORT_MEMORY_CAP = 7         # Marinescu, Shotgun Surgery CM threshold
MANY_CLASSES = 5             # Shotgun Surgery CC threshold
CLUMP_SIZE = 3
CLUMP_OCCURRENCES = 3
MIDDLE_MAN_MIN_METHODS = 3
MIDDLE_MAN_RATIO = 0.5
INTIMACY_MIN_ACCESSES = 3

FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_BUILTIN_NAMES = set(dir(builtins))


@dataclass
class DesignFinding:
    file_path: str
    line_number: int
    smell_type: str
    class_name: str
    method_name: str
    description: str


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
def _body(fn) -> list:
    """Function body without a leading docstring."""
    b = list(fn.body)
    if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
            and isinstance(b[0].value.value, str):
        b = b[1:]
    return b


def _is_stub(fn) -> bool:
    """pass / ... / raise NotImplementedError[...] (optionally after a docstring)."""
    b = _body(fn)
    if not b:
        return True
    if len(b) != 1:
        return False
    s = b[0]
    if isinstance(s, ast.Pass):
        return True
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
        return True
    if isinstance(s, ast.Raise) and s.exc is not None:
        exc = s.exc.func if isinstance(s.exc, ast.Call) else s.exc
        return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"
    return False


def _decorator_names(fn) -> Set[str]:
    out = set()
    for d in fn.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        if isinstance(d, ast.Name):
            out.add(d.id)
        elif isinstance(d, ast.Attribute):
            out.add(d.attr)
    return out


def _self_name(fn) -> Optional[str]:
    if "staticmethod" in _decorator_names(fn):
        return None
    args = fn.args.posonlyargs + fn.args.args
    return args[0].arg if args else None


def _param_names(fn, skip_self: bool) -> List[str]:
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    names = [a.arg for a in args]
    if skip_self and names and names[0] in ("self", "cls"):
        names = names[1:]
    return names


def _imported_names(tree: ast.Module) -> Set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.asname or a.name)
    return names


def _base_names(cls: ast.ClassDef) -> List[str]:
    out = []
    for b in cls.bases:
        if isinstance(b, ast.Name):
            out.append(b.id)
        elif isinstance(b, ast.Attribute):
            out.append(b.attr)
    return out


def _walk_no_nested(fn) -> Iterable[ast.AST]:
    """ast.walk over a function body without descending into nested defs / classes."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, FUNC_TYPES + (ast.ClassDef, ast.Lambda)):
                stack.append(child)


def _classes(tree: ast.Module) -> List[ast.ClassDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]


def _methods(cls: ast.ClassDef) -> list:
    return [n for n in cls.body if isinstance(n, FUNC_TYPES)]


def _dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


# ------------------------------------------------------------------------------------------
# per-module detectors
# ------------------------------------------------------------------------------------------
def feature_envy(tree: ast.Module, rel: str) -> List[DesignFinding]:
    imported = _imported_names(tree)
    out = []
    for cls in _classes(tree):
        for fn in _methods(cls):
            me = _self_name(fn)
            if me is None or _dunder(fn.name):
                continue
            params = set(_param_names(fn, skip_self=True))
            local = set(params)
            nodes = list(_walk_no_nested(fn))
            for n in nodes:
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    local.add(n.id)
            called = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
            own, foreign = set(), set()
            for n in nodes:
                if not (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)) or id(n) in called:
                    continue
                v = n.value.id
                if v == me:
                    own.add(n.attr)
                elif v in local and v not in imported and v not in _BUILTIN_NAMES and v != "cls":
                    foreign.add((v, n.attr))
            atfd, fdp = len(foreign), len({v for v, _ in foreign})
            total = len(own) + atfd
            laa = len(own) / total if total else 1.0
            if atfd > FEW and laa < 1 / 3 and fdp <= FEW:
                out.append(DesignFinding(rel, fn.lineno, "Feature Envy", cls.name, fn.name,
                                         f"Design rule feature-envy: ATFD={atfd} LAA={laa:.2f} FDP={fdp}"))
    return out


def data_clumps(tree: ast.Module, rel: str) -> List[DesignFinding]:
    sigs = []                                   # (fn, class name, param set)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for fn in _methods(node):
                sigs.append((fn, node.name, frozenset(_param_names(fn, skip_self=True))))
    in_class = {id(f) for f, _, _ in sigs}
    for node in ast.walk(tree):
        if isinstance(node, FUNC_TYPES) and id(node) not in in_class:
            sigs.append((node, "", frozenset(_param_names(node, skip_self=False))))
    sigs = [s for s in sigs if len(s[2]) >= CLUMP_SIZE]
    clumps: Set[frozenset] = set()
    for (_, _, a), (_, _, b) in combinations(sigs, 2):
        common = a & b
        if len(common) >= CLUMP_SIZE:
            clumps.add(common)
    flagged: Dict[int, Tuple] = {}
    for clump in clumps:
        holders = [s for s in sigs if clump <= s[2]]
        if len({id(h[0]) for h in holders}) >= CLUMP_OCCURRENCES:
            for fn, cname, _ in holders:
                prev = flagged.get(id(fn))
                if prev is None or len(clump) > len(prev[2]):
                    flagged[id(fn)] = (fn, cname, clump, len(holders))
    return [DesignFinding(rel, fn.lineno, "Data Clumps", cname, fn.name,
                          f"Design rule data-clumps: ({', '.join(sorted(clump))}) recur in {k} signatures")
            for fn, cname, clump, k in flagged.values()]


def _delegates(fn) -> bool:
    me = _self_name(fn)
    b = _body(fn)
    if me is None or len(b) != 1:
        return False
    s = b[0]
    call = s.value if isinstance(s, (ast.Return, ast.Expr)) else None
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
        return False
    target = call.func.value                    # self.x.method(...) or self.x.y.method(...)
    if not isinstance(target, ast.Attribute):
        return False
    root = target
    while isinstance(root, ast.Attribute):
        root = root.value
    if not (isinstance(root, ast.Name) and root.id == me):
        return False
    params = set(_param_names(fn, skip_self=True)) | {fn.args.vararg.arg if fn.args.vararg else "",
                                                    fn.args.kwarg.arg if fn.args.kwarg else ""}
    args = list(call.args) + [k.value for k in call.keywords]
    for a in args:
        a = a.value if isinstance(a, ast.Starred) else a
        if not (isinstance(a, ast.Name) and a.id in params):
            return False
    return True


def middle_man(tree: ast.Module, rel: str) -> List[DesignFinding]:
    out = []
    for cls in _classes(tree):
        meths = [m for m in _methods(cls) if not _dunder(m.name)]
        if len(meths) < MIDDLE_MAN_MIN_METHODS:
            continue
        k = sum(_delegates(m) for m in meths)
        if k / len(meths) >= MIDDLE_MAN_RATIO:
            out.append(DesignFinding(rel, cls.lineno, "Middle Man", cls.name, "",
                                     f"Design rule middle-man: {k}/{len(meths)} methods only delegate"))
    return out


def inappropriate_intimacy(tree: ast.Module, rel: str) -> List[DesignFinding]:
    imported = _imported_names(tree)
    out = []
    for cls in _classes(tree):
        hits: Set[Tuple[str, str]] = set()
        for fn in _methods(cls):
            me = _self_name(fn)
            dunder = _dunder(fn.name)
            params = set(_param_names(fn, skip_self=True))
            for n in _walk_no_nested(fn):
                if not isinstance(n, ast.Attribute):
                    continue
                a = n.attr
                if not a.startswith("_") or _dunder(a):
                    continue
                v = n.value
                if isinstance(v, ast.Name):
                    if v.id in (me, "cls", "self", "super") or v.id in imported or v.id == cls.name:
                        continue
                    if dunder and v.id in params:      # __eq__(self, other): other._x is conventional
                        continue
                    hits.add((v.id, a))
                elif isinstance(v, ast.Attribute):     # self.helper._internal
                    hits.add((ast.unparse(v), a))
        if len(hits) >= INTIMACY_MIN_ACCESSES:
            sample = ", ".join(sorted(f"{o}.{a}" for o, a in hits)[:4])
            out.append(DesignFinding(rel, cls.lineno, "Inappropriate Intimacy", cls.name, "",
                                     f"Design rule intimacy: {len(hits)} private accesses ({sample})"))
    return out


# ------------------------------------------------------------------------------------------
# repository-scoped detectors
# ------------------------------------------------------------------------------------------
@dataclass
class _ClassInfo:
    rel: str
    node: ast.ClassDef
    bases: List[str]


def _class_index(trees: Dict[str, ast.Module]) -> Dict[str, List[_ClassInfo]]:
    idx: Dict[str, List[_ClassInfo]] = defaultdict(list)
    for rel, tree in trees.items():
        for c in _classes(tree):
            idx[c.name].append(_ClassInfo(rel, c, _base_names(c)))
    return idx


def _is_abstract(c: ast.ClassDef) -> bool:
    if any(b in ("ABC", "ABCMeta") for b in _base_names(c)):
        return True
    if any(isinstance(k.value, (ast.Name, ast.Attribute)) and
           (getattr(k.value, "id", None) or getattr(k.value, "attr", None)) == "ABCMeta"
           for k in c.keywords if k.arg == "metaclass"):
        return True
    meths = _methods(c)
    return any("abstractmethod" in _decorator_names(m) for m in meths) or \
        any(_is_stub(m) and not _dunder(m.name) and _body(m) and isinstance(_body(m)[0], ast.Raise)
            for m in meths)


def refused_bequest_and_speculative(trees: Dict[str, ast.Module]) -> List[DesignFinding]:
    idx = _class_index(trees)
    unique = {n: infos[0] for n, infos in idx.items() if len(infos) == 1}
    subclasses: Dict[str, int] = defaultdict(int)
    for infos in idx.values():
        for ci in infos:
            for b in ci.bases:
                subclasses[b] += 1
    out = []
    for name, ci in unique.items():
        # Refused Bequest: stub override of a non-trivial inherited method
        refused = []
        own = {m.name: m for m in _methods(ci.node)}
        for b in ci.bases:
            base = unique.get(b)
            if base is None:
                continue
            for bm in _methods(base.node):
                sub = own.get(bm.name)
                if sub is not None and not _dunder(bm.name) and _is_stub(sub) and not _is_stub(bm):
                    refused.append(bm.name)
        if refused:
            out.append(DesignFinding(ci.rel, ci.node.lineno, "Refused Bequest", name, "",
                                     f"Design rule refused-bequest: stubs inherited {', '.join(sorted(set(refused)))}"))
        # Speculative Generality: abstract class with <= 1 subclass in the repository
        if _is_abstract(ci.node) and subclasses.get(name, 0) <= 1:
            out.append(DesignFinding(ci.rel, ci.node.lineno, "Speculative Generality", name, "",
                                     f"Design rule speculative-generality: abstract class with "
                                     f"{subclasses.get(name, 0)} subclass(es) in the repository"))
    return out


def parallel_inheritance(trees: Dict[str, ast.Module]) -> List[DesignFinding]:
    idx = _class_index(trees)
    children: Dict[str, List[str]] = defaultdict(list)
    for infos in idx.values():
        for ci in infos:
            for b in ci.bases:
                if b in idx and len(idx[b]) == 1:
                    children[b].append(ci.node.name)

    def stems(base: str, subs: List[str]) -> Set[str]:
        out = {s.replace(base, "").lower() for s in subs if base in s and s != base}
        if len(out) < 2:                        # fall back to stripping a shared suffix (e.g. ...Renderer)
            suffix = _common_suffix(subs)
            if len(suffix) >= 3:
                out = {s[: -len(suffix)].lower() for s in subs if len(s) > len(suffix)}
        return {s for s in out if s}

    hier = {b: stems(b, subs) for b, subs in children.items() if len(subs) >= 2}
    flagged: Dict[str, str] = {}
    for (a, sa), (b, sb) in combinations(hier.items(), 2):
        common = sa & sb
        if len(common) >= 2 and len(common) >= 0.5 * min(len(sa), len(sb)):
            flagged.setdefault(a, b)
            flagged.setdefault(b, a)
    out = []
    for name, partner in flagged.items():
        ci = idx[name][0]
        out.append(DesignFinding(ci.rel, ci.node.lineno, "Parallel Inheritance Hierarchies", name, "",
                                 f"Design rule parallel-inheritance: subclasses of {name} mirror those of {partner}"))
    return out


def _common_suffix(names: List[str]) -> str:
    if not names:
        return ""
    rev = [n[::-1] for n in names]
    out = []
    for chars in zip(*rev):
        if len(set(chars)) != 1:
            break
        out.append(chars[0])
    return "".join(out)[::-1]


def shotgun_surgery(trees: Dict[str, ast.Module]) -> List[DesignFinding]:
    defs: Dict[str, List[Tuple[str, ast.AST, str]]] = defaultdict(list)
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for m in _methods(node):
                    defs[m.name].append((rel, m, node.name))
        for node in tree.body:
            if isinstance(node, FUNC_TYPES):
                defs[node.name].append((rel, node, ""))
    targets = {n: d[0] for n, d in defs.items()
               if len(d) == 1 and not _dunder(n) and len(n) >= 4 and not n.startswith("test")}
    callers: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)       # name -> {(rel, caller qualname)}
    caller_units: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)  # name -> {(rel, class or <module>)}
    for rel, tree in trees.items():
        units = [(c.name, m) for c in _classes(tree) for m in _methods(c)]
        units += [("", f) for f in tree.body if isinstance(f, FUNC_TYPES)]
        for cname, fn in units:
            for n in _walk_no_nested(fn):
                if not isinstance(n, ast.Call):
                    continue
                f = n.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name in targets and name != fn.name:
                    callers[name].add((rel, f"{cname}.{fn.name}"))
                    caller_units[name].add((rel, cname or "<module>"))
    out = []
    for name, (rel, fn, cname) in targets.items():
        cm, cc = len(callers.get(name, ())), len(caller_units.get(name, ()))
        if cm > SHORT_MEMORY_CAP and cc > MANY_CLASSES:
            out.append(DesignFinding(rel, fn.lineno, "Shotgun Surgery", cname, name,
                                     f"Design rule shotgun-surgery: CM={cm} calling methods in CC={cc} classes"))
    return out


# ------------------------------------------------------------------------------------------
MODULE_DETECTORS = (feature_envy, data_clumps, middle_man, inappropriate_intimacy)
REPO_DETECTORS = (refused_bequest_and_speculative, parallel_inheritance, shotgun_surgery)


def detect(trees: Dict[str, ast.Module]) -> List[DesignFinding]:
    """Runs every detector over a repository given as {corpus-relative path: parsed module}."""
    out: List[DesignFinding] = []
    for rel, tree in trees.items():
        for det in MODULE_DETECTORS:
            out.extend(det(tree, rel))
    for det in REPO_DETECTORS:
        out.extend(det(trees))
    return out


def detect_source(code: str, rel: str = "snippet.py") -> List[DesignFinding]:
    """Single-module convenience wrapper (repository-scoped rules see only this module)."""
    return detect({rel: ast.parse(code)})
