"""
Nodus - repository-mode patches (src/api/repo_patch.py; instructions_agents_v2.md §4, R1).

In repository mode a refactoring may change the signature of an internal (private by convention)
function or method, provided every call site in the repository is updated in the same answer. The
answer is then several replacements in several files: one fenced block per entity, labelled

    ```python
    # file: requests/sessions.py
    # entity: Session._merge
    def _merge(self, settings):
        ...
    ```

``entity`` is a top-level function or class (``name``) or a method of a top-level class
(``Class.method``). Each block holds the complete new definition of that entity plus any new helpers
or imports it needs; it is spliced with scoping.splice (top-level) or splice_member (method). Only
the entities the task lists (the target and its call sites) may be edited.

Also here: the convention that decides which names are public (``is_private``), the call sites of
an entity (``call_sites``), and the per-file unified diff of a multi-file patch.
"""

from __future__ import annotations

import ast
import difflib
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.api.scoping import RefactorScope, _import_key, _span, splice

_FN = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEF = _FN + (ast.ClassDef,)
_BLOCK_RE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_LABEL_RE = re.compile(r"^\s*#\s*(file|entity)\s*:\s*(\S.*?)\s*$", re.IGNORECASE)


# ------------------------------------------------------------------------------------------
# public vs private
# ------------------------------------------------------------------------------------------
def _private_part(part: str) -> bool:
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def private_module(rel: str) -> bool:
    """A module path with a private component (``pkg/_internal.py``, ``_vendor/x.py``)."""
    parts = [p for p in PurePosixPath(rel.replace("\\", "/")).with_suffix("").parts if p != "__init__"]
    return any(_private_part(p) for p in parts)


def is_private(rel: str, entity: str) -> bool:
    """Private by convention: a leading underscore on the name, its class or a module path component
    (dunder names such as ``__init__`` are public). Changing a public name could break users outside
    the repository, so only private entities may change signature in repository mode."""
    return private_module(rel) or any(_private_part(p) for p in entity.split("."))


# ------------------------------------------------------------------------------------------
# entities
# ------------------------------------------------------------------------------------------
def find_entity(tree: ast.Module, entity: str) -> Optional[ast.AST]:
    """The definition of ``name`` (top level) or ``Class.method`` (method of a top-level class)."""
    parts = entity.split(".")
    if len(parts) > 2 or not all(parts):
        return None
    top = next((n for n in tree.body if isinstance(n, _DEF) and n.name == parts[0]), None)
    if top is None or len(parts) == 1:
        return top
    if not isinstance(top, ast.ClassDef):
        return None
    return next((m for m in top.body if isinstance(m, _FN) and m.name == parts[1]), None)


def entity_source(code: str, entity: str) -> Optional[Tuple[int, int, str]]:
    """(start, end, source) of an entity (decorators included, original indentation)."""
    try:
        node = find_entity(ast.parse(code), entity)
    except SyntaxError:
        return None
    if node is None:
        return None
    s, e = _span(node)
    return s, e, "\n".join(code.splitlines()[s - 1:e])


def enclosing_entity(tree: ast.Module, line: int) -> Optional[str]:
    """The innermost editable entity (top-level function / class, or method of a top-level class)
    containing ``line``; None for module-level code."""
    for n in tree.body:
        if not isinstance(n, _DEF):
            continue
        s, e = _span(n)
        if not s <= line <= e:
            continue
        if isinstance(n, ast.ClassDef):
            for m in n.body:
                if isinstance(m, _FN):
                    ms, me = _span(m)
                    if ms <= line <= me:
                        return f"{n.name}.{m.name}"
        return n.name
    return None


def signature_text(node: ast.AST) -> Optional[str]:
    """A canonical text of a function's parameters (None for a class)."""
    if not isinstance(node, _FN):
        return None
    return ast.unparse(node.args)


# ------------------------------------------------------------------------------------------
# blocks
# ------------------------------------------------------------------------------------------
@dataclass
class Block:
    file: str
    entity: str
    code: str


@dataclass
class ParsedPatch:
    blocks: List[Block]
    explanation: str
    errors: List[str] = field(default_factory=list)


def parse_blocks(text: str, default: Optional[Tuple[str, str]] = None) -> ParsedPatch:
    """The labelled blocks of an answer. A block without both labels is an error, except when the
    answer has exactly one block and ``default`` = (file, entity) is given (the target)."""
    matches = list(_BLOCK_RE.finditer(text))
    explanation = text
    for m in reversed(matches):
        explanation = explanation[:m.start()] + explanation[m.end():]
    explanation = explanation.strip()
    blocks: List[Block] = []
    errors: List[str] = []
    for i, m in enumerate(matches):
        lines = m.group(1).strip("\n").splitlines()
        labels: Dict[str, str] = {}
        k = 0
        while k < len(lines) and (not lines[k].strip() or _LABEL_RE.match(lines[k])):
            lm = _LABEL_RE.match(lines[k])
            if lm:
                labels[lm.group(1).lower()] = lm.group(2).strip().strip("`'\"")
            k += 1
        code = "\n".join(lines[k:]).strip("\n")
        if "file" not in labels or "entity" not in labels:
            if default is not None and len(matches) == 1:
                labels = {"file": labels.get("file", default[0]), "entity": labels.get("entity", default[1])}
            else:
                errors.append(f"code block {i + 1} has no '# file:' and '# entity:' label lines")
                continue
        blocks.append(Block(labels["file"].replace("\\", "/").lstrip("./") if labels["file"].startswith("./")
                            else labels["file"].replace("\\", "/"), labels["entity"], code))
    return ParsedPatch(blocks, explanation, errors)


def _hoist_imports(code: str, snippet_tree: ast.Module, snippet_lines: List[str]) -> Tuple[str, Set[int], int]:
    """(module with the snippet's new imports added to its import block, snippet line indexes to drop,
    number of import lines added)."""
    tree = ast.parse(code)
    existing = {_import_key(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    import_end = 0
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            import_end = n.end_lineno or n.lineno
        elif not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)):
            break
    hoist: List[str] = []
    drop: Set[int] = set()
    for n in snippet_tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            drop.update(range(n.lineno - 1, n.end_lineno or n.lineno))
            if _import_key(n) not in existing and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
                hoist.extend(snippet_lines[n.lineno - 1:n.end_lineno or n.lineno])
                existing.add(_import_key(n))
    if not hoist:
        return code, drop, 0
    lines = code.splitlines()
    out = "\n".join(lines[:import_end] + hoist + lines[import_end:]) + ("\n" if code.endswith("\n") else "")
    return out, drop, len(hoist)


def splice_member(code: str, entity: str, snippet: str) -> Tuple[str, List[str]]:
    """Replace the method ``Class.method`` by ``snippet`` (written at any indentation; re-indented to
    the method's). New imports go to the module's import block; other top-level definitions of the
    snippet become members of the class next to the method. Raises ValueError / SyntaxError."""
    cls_name, _ = entity.split(".", 1)
    snippet = textwrap.dedent(snippet).strip("\n")
    snip_tree = ast.parse(snippet)
    snip_lines = snippet.splitlines()
    code, drop, hoisted = _hoist_imports(code, snip_tree, snip_lines)
    tree = ast.parse(code)
    node = find_entity(tree, entity)
    if node is None:
        raise ValueError(f"{entity} is not a method of a top-level class")
    body = [ln for i, ln in enumerate(snip_lines) if i not in drop]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        raise ValueError(f"the block for {entity} holds no definition")
    s, e = _span(node)
    indent = " " * node.col_offset
    new_body = [(indent + ln) if ln.strip() else "" for ln in body]
    lines = code.splitlines()
    out = "\n".join(lines[:s - 1] + new_body + lines[e:]) + ("\n" if code.endswith("\n") else "")
    notes = [f"Moved {hoisted} new import line(s) to the module header."] if hoisted else []
    return out, notes


def splice_entity(code: str, entity: str, snippet: str) -> Tuple[str, List[str]]:
    """Splice a replacement for a top-level entity or a method into ``code``."""
    if "." in entity:
        return splice_member(code, entity, snippet)
    tree = ast.parse(code)
    node = find_entity(tree, entity)
    if node is None:
        raise ValueError(f"{entity} is not a top-level function or class")
    s, e = _span(node)
    lines = code.splitlines()
    scope = RefactorScope("entity", s, e, entity, "\n".join(lines[s - 1:e]))
    new, notes = splice(code, scope, textwrap.dedent(snippet).strip("\n"))
    notes = [n for n in notes if not n.startswith("The model returned the whole module")] + \
        (["A block repeated the whole module; it replaces the file."]
         if any(n.startswith("The model returned the whole module") for n in notes) else [])
    return new, notes


@dataclass
class AppliedPatch:
    files: Dict[str, str]                     # changed files only: rel -> new content
    edited: List[Tuple[str, str]]             # (file, entity) in the order applied
    notes: List[str]
    errors: List[str]


def apply_blocks(sources: Dict[str, str], blocks: Sequence[Block],
                 editable: Iterable[Tuple[str, str]]) -> AppliedPatch:
    """Apply the blocks to copies of ``sources``. A block for an entity that is not ``editable``, a
    second block for the same entity, a method block next to a block of its class, or a block that
    does not splice is an error; nothing is guessed. Every changed file must parse."""
    allowed = set(editable)
    files: Dict[str, str] = {}
    edited: List[Tuple[str, str]] = []
    notes: List[str] = []
    errors: List[str] = []
    seen: Set[Tuple[str, str]] = set()
    for b in blocks:
        key = (b.file, b.entity)
        if key not in allowed:
            errors.append(f"{b.file} :: {b.entity} is not an entity of this task (edit only the target and the "
                          "listed call sites)")
            continue
        if key in seen:
            errors.append(f"{b.file} :: {b.entity} has more than one block")
            continue
        top = b.entity.split(".")[0]
        if (b.file, top) in seen and "." in b.entity or any(f == b.file and e.split(".")[0] == b.entity and "." in e
                                                             for f, e in seen):
            errors.append(f"{b.file} :: {b.entity} overlaps another block (a class and one of its methods)")
            continue
        seen.add(key)
        current = files.get(b.file, sources.get(b.file))
        if current is None:
            errors.append(f"{b.file} is not a file of the repository")
            continue
        try:
            new, ns = splice_entity(current, b.entity, b.code)
            ast.parse(new)
        except SyntaxError as e:
            errors.append(f"{b.file} :: {b.entity}: invalid Python (line {e.lineno}: {e.msg})")
            continue
        except ValueError as e:
            errors.append(f"{b.file} :: {b.entity}: {e}")
            continue
        files[b.file] = new
        edited.append(key)
        notes += [f"{b.file}: {n}" for n in ns]
    files = {f: c for f, c in files.items() if c != sources.get(f)}
    return AppliedPatch(files, edited, notes, errors)


def multi_diff(before: Dict[str, str], after: Dict[str, str], n: int = 3) -> str:
    """Unified diff of every changed file (a/<file>, b/<file>)."""
    out = []
    for f in sorted(after):
        if after[f] == before.get(f):
            continue
        out.append("".join(difflib.unified_diff((before.get(f) or "").splitlines(keepends=True),
                                                after[f].splitlines(keepends=True),
                                                fromfile=f"a/{f}", tofile=f"b/{f}", n=n)))
    return "".join(out)


# ------------------------------------------------------------------------------------------
# call sites
# ------------------------------------------------------------------------------------------
@dataclass
class CallSite:
    file: str
    entity: str                               # the editable entity that holds the use
    lines: List[int]
    texts: List[str]                          # the use(s), one line each
    source: str = ""                          # the entity's source (for the task block)


def _same_module_uses(code: str, names: Set[str], methods: Dict[str, Set[str]],
                      skip: Tuple[int, int]) -> List[Tuple[int, str]]:
    """(line, text) uses in the module itself, outside the ``skip`` span: calls / references of the
    top-level ``names`` and of ``methods`` (class -> method names) through self / cls / the class."""
    tree = ast.parse(code)
    out: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        if line is None or skip[0] <= line <= skip[1]:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
            out.append((line, node.id))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            for cls, ms in methods.items():
                if node.attr in ms and isinstance(node.value, ast.Name) and node.value.id in ("self", "cls", cls):
                    out.append((line, ast.unparse(node)))
    return out


def call_sites(sources: Dict[str, str], rel: str, target: str, entities: Sequence[str],
               max_entity_lines: int = 150) -> Tuple[List[CallSite], List[str]]:
    """The editable entities, in the module and in other files, that use one of ``entities`` (names of
    ``rel``: top-level ``f`` or ``Class.m``), outside the target itself. Returns (call sites, problems):
    a use at module level (no entity holds it) or in an entity longer than ``max_entity_lines`` is a
    problem, because the Programmer could not update it."""
    from src.api import verification as ver
    code = sources[rel]
    tree = ast.parse(code)
    tnode = find_entity(tree, target)
    if tnode is None:
        return [], [f"target {target} not found in {rel}"]
    tspan = _span(tnode)
    top = {e for e in entities if "." not in e}
    methods: Dict[str, Set[str]] = {}
    for e in entities:
        if "." in e:
            c, m = e.split(".", 1)
            methods.setdefault(c, set()).add(m)
    uses: Dict[Tuple[str, str], CallSite] = {}
    problems: List[str] = []

    def add(f: str, ftree: ast.Module, fcode: str, line: int, text: str) -> None:
        if text.startswith(("from ", "import ")):
            return            # an import is not a call to update (removing the name is caught by the check)
        ent = enclosing_entity(ftree, line)
        if ent is None:
            problems.append(f"{f}:{line} uses it at module level ({text[:80]})")
            return
        if f == rel and ent.split(".")[0] == target:
            return
        cs = uses.get((f, ent))
        if cs is None:
            src = entity_source(fcode, ent)
            cs = uses[(f, ent)] = CallSite(f, ent, [], [], src[2] if src else "")
        if line not in cs.lines:
            cs.lines.append(line)
            cs.texts.append(" ".join(text.split())[:160])

    for line, text in _same_module_uses(code, top, methods, tspan):
        add(rel, tree, code, line, text)
    collected: List[Dict] = []
    ver.external_breaks(sources, rel, code, code, collect=collected)
    wanted = top | {f"{c}.{m}" for c, ms in methods.items() for m in ms}
    for c in collected:
        if c["symbol"] not in wanted:
            continue
        f = c["file"]
        try:
            ftree = ast.parse(sources[f])
        except SyntaxError:
            continue
        add(f, ftree, sources[f], int(c["line"]), c["text"])
    out = sorted(uses.values(), key=lambda s: (s.file != rel, s.file, s.lines[0]))
    for s in out:
        n = len(s.source.splitlines())
        if n > max_entity_lines:
            problems.append(f"{s.file} :: {s.entity} is {n} lines (limit {max_entity_lines})")
    return out, problems
