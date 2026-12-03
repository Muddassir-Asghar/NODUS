"""
Nodus - hierarchical code graph summary, HCGS (src/agents/graph_summary.py).

Agents pass this summary between them instead of raw repository code. Three levels:

  repository  the target module's project imports and importers, the external call sites of the
              target and of the module names it uses (file, line, the call as written), and the
              other-file definitions it calls.              source: projects.ModuleIndex + the
              cross-file use scan of verification.external_breaks; cap 400 tokens, nearest first
  file        the module outline (signatures, class layout)    source: scoping.module_outline
              -> part of the TASK block, so every benchmark condition gets it
  entity      the k-hop CPG neighbourhood of the GNN seeds with probabilities (compression.py),
              at most half the target's tokens (budgeted by the caller, as before)

Only the repository and entity levels are graph-derived; they form the graph block, which only
the graph-context conditions see. For a single uploaded file the repository level is empty and
the graph block says so.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.agents import prompts
from src.api.compression import estimate_tokens

REPO_LEVEL_TOKENS = 400


@dataclass
class GraphSummary:
    repository: str            # "" for a single file or with no cross-file links
    file: str                  # module outline ("" in file scope: the whole module is the target)
    entity: str                # compressed CPG text
    entity_nodes: int
    single_file: bool

    @property
    def repo_tokens(self) -> int:
        return estimate_tokens(self.repository) if self.repository else 0

    @property
    def file_tokens(self) -> int:
        return estimate_tokens(self.file) if self.file else 0

    @property
    def entity_tokens(self) -> int:
        return estimate_tokens(self.entity) if self.entity else 0

    def graph_block(self) -> str:
        return prompts.graph_block(self.repository, self.entity, self.single_file)


def _distance(a: str, b: str) -> Tuple[int, str]:
    """Path distance between two repository files (shared directory prefix), then name."""
    pa, pb = PurePosixPath(a).parts[:-1], PurePosixPath(b).parts[:-1]
    common = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        common += 1
    return (len(pa) - common) + (len(pb) - common), b


def _names_used(target_src: str) -> Set[str]:
    try:
        tree = ast.parse(target_src)
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def _definitions_elsewhere(sources: Dict[str, str], rel: str, code: str, used: Set[str]) -> List[Tuple[str, int, str]]:
    """(file, line, signature) of functions / classes from other project files that the module
    imports by name and the target uses."""
    from src.api.projects import ModuleIndex
    from src.api.verification import _import_base
    index = ModuleIndex(sources.keys())
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    wanted: Dict[str, Tuple[str, str]] = {}              # local name -> (file, name there)
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            src = index.resolve(_import_base(index, rel, n))
            if src and src != rel:
                for a in n.names:
                    if (a.asname or a.name) in used:
                        wanted[a.asname or a.name] = (src, a.name)
    out = []
    for local, (f, name) in wanted.items():
        try:
            t = ast.parse(sources[f])
        except (SyntaxError, KeyError):
            continue
        for d in t.body:
            if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)) and d.name == name:
                out.append((f, d.lineno, f"def {name}({ast.unparse(d.args)})"))
            elif isinstance(d, ast.ClassDef) and d.name == name:
                bases = f"({', '.join(ast.unparse(b) for b in d.bases)})" if d.bases else ""
                out.append((f, d.lineno, f"class {name}{bases}"))
    return out


def repository_level(sources: Optional[Dict[str, str]], rel: str, code: str, target: Optional[str],
                     target_src: str, cap_tokens: int = REPO_LEVEL_TOKENS) -> str:
    """The repository level text ("" without a project)."""
    if not sources or len(sources) < 2 or rel not in sources:
        return ""
    from src.api.projects import ModuleIndex
    from src.api.verification import external_breaks
    index = ModuleIndex(sources.keys())
    try:
        imports = sorted({t for t, _, _ in index.imports_of(rel, ast.parse(code))}, key=lambda f: _distance(rel, f))
    except SyntaxError:
        imports = []
    importers = []
    for f, src in sources.items():
        if f == rel:
            continue
        try:
            if any(t == rel for t, _, _ in index.imports_of(f, ast.parse(src))):
                importers.append(f)
        except SyntaxError:
            continue
    importers.sort(key=lambda f: _distance(rel, f))

    uses: List[Dict] = []
    external_breaks({**sources, rel: code}, rel, code, code, collect=uses)
    used = _names_used(target_src)
    try:
        module_names = {n.name for n in ast.parse(code).body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    except SyntaxError:
        module_names = set()

    def is_target(sym: str) -> bool:
        return target is not None and (sym == target or sym.startswith(target + "."))

    target_sites = [u for u in uses if is_target(u["symbol"])] if target else list(uses)
    sibling_sites = [u for u in uses if target and not is_target(u["symbol"])
                     and u["symbol"].split(".")[0] in used & module_names]
    order = lambda u: (_distance(rel, u["file"]), u["line"])          # noqa: E731
    target_sites.sort(key=order)
    sibling_sites.sort(key=order)

    def dedupe(sites, seen):
        out = []
        for u in sites:                                 # one line per site (an import may name several)
            if (u["file"], u["line"], u["text"]) not in seen:
                seen.add((u["file"], u["line"], u["text"]))
                out.append(u)
        return out
    seen: Set[Tuple[str, int, str]] = set()
    target_sites, sibling_sites = dedupe(target_sites, seen), dedupe(sibling_sites, seen)
    defs = sorted(_definitions_elsewhere(sources, rel, code, used), key=lambda d: (_distance(rel, d[0]), d[1]))

    def listing(label: str, files: Sequence[str]) -> str:
        return f"{label}: " + (", ".join(files) if files else "none")

    items: List[Tuple[str, str]] = []                  # (section, line)
    items += [("calls", f"- {u['file']}:{u['line']} {u['text']}") for u in target_sites]
    items += [("names", f"- {u['file']}:{u['line']} {u['text']}") for u in sibling_sites]
    items += [("defs", f"- {f}:{line} {sig}") for f, line, sig in defs]
    headers = {"calls": f"External call sites of {target or 'the module'}:",
               "names": "External call sites of module names the target uses:",
               "defs": "Definitions in other files that the target uses:"}

    def render(n_items: int, n_imp: int, n_by: int) -> str:
        lines = [f"Module {rel}", listing("imports", imports[:n_imp]) + (f" (+{len(imports) - n_imp} more)"
                                                                         if len(imports) > n_imp else ""),
                 listing("imported by", importers[:n_by]) + (f" (+{len(importers) - n_by} more)"
                                                             if len(importers) > n_by else "")]
        shown = items[:n_items]
        for sec in ("calls", "names", "defs"):
            sec_lines = [ln for s, ln in shown if s == sec]
            if sec_lines:
                lines.append(headers[sec])
                lines += sec_lines
        if len(items) > n_items:
            lines.append(f"(+{len(items) - n_items} more sites not shown)")
        if not target_sites and not sibling_sites:
            lines.append(f"No other file calls {target or 'this module'} directly.")
        return "\n".join(lines)

    n_imp, n_by, n_items = min(len(imports), 8), min(len(importers), 8), len(items)
    text = render(n_items, n_imp, n_by)
    while estimate_tokens(text) > cap_tokens and (n_items or n_imp > 2 or n_by > 2):
        if n_items:
            n_items -= 1
        elif n_by > 2:
            n_by -= 1
        else:
            n_imp -= 1
        text = render(n_items, n_imp, n_by)
    return text


def build(sources: Optional[Dict[str, str]], rel: str, code: str, *, target: Optional[str], target_src: str,
          outline: str, entity_text: str, entity_nodes: int) -> GraphSummary:
    single = not sources or len(sources) < 2
    return GraphSummary(repository=repository_level(sources, rel, code, target, target_src),
                        file=outline, entity=entity_text, entity_nodes=entity_nodes, single_file=single)
