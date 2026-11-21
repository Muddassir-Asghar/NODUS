"""
Entity-scoped refactoring (src/api/scoping.py).

Asking the LLM to rewrite a whole module means the prompt always carries the full source
*plus* the graph context, and the answer repeats every untouched line. For a smell that sits
in one function or class that is wasted context and wasted generation time.

In ``entity`` scope the prompt carries only

  * the flagged top-level definition (function or class, decorators included),
  * a compact outline of the rest of the module (imports, top-level names, signatures),
  * the compressed CPG context and the GNN findings,

and the answer (the replacement definition plus any helpers / imports it needs) is spliced
back into the original file, which is then compile-checked as a whole. ``auto`` falls back to
whole-file scope for small modules, module-level smells, or a target that is most of the file.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCOPES = ("auto", "entity", "file")
MIN_FILE_LINES = 120      # below this, the whole file is cheap enough and keeps full context
MAX_TARGET_FRACTION = 0.6  # a target covering most of the file gains nothing from scoping
MAX_OUTLINE_CHARS = 6000


@dataclass
class RefactorScope:
    mode: str                     # "entity" | "file"
    start: int                    # 1-based, inclusive (file mode: 1 .. last line)
    end: int
    name: str
    target: str                   # source the LLM refactors
    outline: str = ""             # rest of the module (entity mode only)
    reason: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "start_line": self.start, "end_line": self.end,
                "name": self.name, "reason": self.reason}


def _span(node: ast.AST) -> Tuple[int, int]:
    s = node.lineno
    for d in getattr(node, "decorator_list", None) or []:
        s = min(s, d.lineno)
    return s, node.end_lineno or node.lineno


def _file_scope(code: str, reason: str) -> RefactorScope:
    n = max(1, len(code.splitlines()))
    return RefactorScope("file", 1, n, "<module>", code, "", reason)


def _header(lines: Sequence[str], node: ast.AST) -> List[str]:
    """Source lines (original indentation) of a def/class header: decorators + signature."""
    s, _ = _span(node)
    body = getattr(node, "body", None) or []
    if body and body[0].lineno == node.lineno:      # one-liner: "def f(): return 1"
        return [ln.rstrip() for ln in lines[s - 1:node.lineno - 1]] + \
               [lines[node.lineno - 1].split(":", 1)[0].rstrip() + ": ..."]
    # the body starts at its first statement's decorators, not its "def" line
    stop = max(node.lineno, (_span(body[0])[0] - 1) if body else node.lineno)
    return [ln.rstrip() for ln in lines[s - 1:stop]]


def module_outline(code: str, tree: ast.Module, skip: Tuple[int, int]) -> str:
    """Imports verbatim, other top-level definitions as signatures, assignments as one line."""
    lines = code.splitlines()
    out: List[str] = []
    for node in tree.body:
        s, e = _span(node)
        if (s, e) == skip:
            out.append(f"# <<< TARGET CODE (lines {s}-{e}) is refactored here >>>")
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.extend(ln.rstrip() for ln in lines[s - 1:e])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hdr = _header(lines, node)
            out.extend(hdr)
            if not hdr[-1].endswith("..."):
                out.append("    ...")
        elif isinstance(node, ast.ClassDef):
            out.extend(_header(lines, node))
            members = [c for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for m in members:
                hdr = _header(lines, m)
                out.extend(hdr)
                if not hdr[-1].endswith("..."):
                    out.append(" " * (m.col_offset + 4) + "...")
            if not members:
                out.append("    ...")
        elif e == s:
            out.append(lines[s - 1].rstrip())
        elif isinstance(node, ast.Assign):
            out.append(" = ".join(ast.unparse(t) for t in node.targets) + f" = ...  # lines {s}-{e}")
        elif isinstance(node, ast.AnnAssign):
            out.append(f"{ast.unparse(node.target)}: {ast.unparse(node.annotation)} = ...  # lines {s}-{e}")
        elif isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
                and isinstance(node.value.value, str) and node is tree.body[0]:
            out.append('"""<module docstring>"""')
        else:                          # multi-line statement (if / for / try ... at module level)
            out.append(f"# {type(node).__name__.lower()} block, lines {s}-{e}")
    text = "\n".join(out)
    if len(text) > MAX_OUTLINE_CHARS:
        text = text[:MAX_OUTLINE_CHARS].rsplit("\n", 1)[0] + "\n# ... (outline truncated)"
    return text


def _top_level_at(tree: ast.Module, line: int) -> Optional[ast.AST]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s, e = _span(node)
            if s <= line <= e:
                return node
    return None


def choose_scope(code: str, findings: Sequence[Dict[str, Any]], requested: str = "auto",
                 focus_lines: Sequence[int] = ()) -> RefactorScope:
    """Pick what the LLM rewrites. ``focus_lines`` (lines of user-selected nodes) take priority
    over the GNN findings (highest probability first)."""
    if requested not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    if requested == "file":
        return _file_scope(code, "requested")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _file_scope(code, "source does not parse")
    candidates = list(focus_lines) + [int(f["line"]) for f in findings if f.get("kind") != "module"]
    target = None
    for ln in candidates:
        target = _top_level_at(tree, int(ln))
        if target is not None:
            break
    if target is None:
        return _file_scope(code, "no flagged function or class")
    s, e = _span(target)
    total = max(1, len(code.splitlines()))
    if requested == "auto":
        if total < MIN_FILE_LINES:
            return _file_scope(code, f"small module ({total} lines)")
        if (e - s + 1) > MAX_TARGET_FRACTION * total:
            return _file_scope(code, f"target is {100 * (e - s + 1) // total}% of the module")
    lines = code.splitlines()
    return RefactorScope("entity", s, e, target.name, "\n".join(lines[s - 1:e]),
                         module_outline(code, tree, (s, e)), "flagged definition")


def _import_key(node: ast.AST) -> str:
    return ast.dump(node)


def splice(code: str, scope: RefactorScope, snippet: str) -> Tuple[str, List[str]]:
    """Insert the LLM's replacement for ``scope`` into ``code``. Returns (new module, notes).

    * new top-level imports in the snippet are moved to the module's import block (deduplicated);
    * if the model ignored the instruction and returned the whole module (it redefines the other
      top-level definitions), the snippet replaces the file;
    * raises ValueError if the snippet does not parse."""
    if scope.mode == "file":
        return snippet, []
    notes: List[str] = []
    snip_tree = ast.parse(snippet)          # SyntaxError -> caller reports 422
    orig_tree = ast.parse(code)
    top = lambda t: {n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    others = top(orig_tree) - {scope.name}
    if others and others <= top(snip_tree):
        notes.append("The model returned the whole module; it replaces the file.")
        return snippet, notes

    snip_lines = snippet.splitlines()
    existing = {_import_key(n) for n in orig_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    import_end = 0
    for n in orig_tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            import_end = n.end_lineno or n.lineno
        elif not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)):
            break                      # imports after the first real statement stay where they are
    hoist, drop = [], set()
    if import_end < scope.start:
        for n in snip_tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for i in range(n.lineno - 1, n.end_lineno or n.lineno):
                    drop.add(i)
                if _import_key(n) not in existing and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
                    hoist.extend(snip_lines[n.lineno - 1:n.end_lineno or n.lineno])
                    existing.add(_import_key(n))
    body = [ln for i, ln in enumerate(snip_lines) if i not in drop]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()

    lines = code.splitlines()
    trailing_nl = code.endswith("\n")
    new = lines[:scope.start - 1] + body + lines[scope.end:]
    if hoist:
        new = new[:import_end] + hoist + new[import_end:]
        notes.append(f"Moved {len(hoist)} new import line(s) to the module header.")
    out = "\n".join(new) + ("\n" if trailing_nl else "")
    return out, notes
