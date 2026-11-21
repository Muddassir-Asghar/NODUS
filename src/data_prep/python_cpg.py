#!/usr/bin/env python3
"""
Nodus - Python-native Code Property Graph builder (src/data_prep/python_cpg.py).

Builds a CPG for a single Python module directly from CPython's ``ast`` with the
*same node/edge vocabulary as a Joern export* (src/common/cpg_schema.py):

  Nodes  FILE, METHOD (incl. a "<module>" method and lambdas), METHOD_PARAMETER_IN,
         METHOD_RETURN, TYPE_DECL, MEMBER, TYPE_REF, MODIFIER, BLOCK, CONTROL_STRUCTURE,
         RETURN, CALL (calls and operators, Joern-style "<operator>.x"), IDENTIFIER,
         FIELD_IDENTIFIER, LITERAL, LOCAL, UNKNOWN
  Edges  AST           syntax tree
         CFG           statement-level control flow (if/else, loops + back edges, break/
                       continue, try/except/else/finally, with, match, return/raise)
         CDG           control dependence of statements on the governing control structure
         CONDITION     control structure -> its condition expression
         REACHING_DEF  def-use chains from an iterative reaching-definitions analysis over
                       the CFG (bit-vector, per method scope)
         ARGUMENT      call/operator -> argument expressions
         RECEIVER      method call -> receiver expression (obj in obj.m())
         CALL          call site -> METHOD defined in the same module (functions, self./cls.
                       methods, constructors -> __init__)
         REF           IDENTIFIER -> its LOCAL / METHOD_PARAMETER_IN declaration

It is fast (pure Python, no JVM), deterministic and needs no 5 MB GraphSON per file,
which is why it is the default backend for corpus construction and live inference.
The Joern backend (cpg_extractor.py + graph_converter.py) produces the same schema.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from src.common.cpg_schema import add_cpg_edge

MAX_CODE_CHARS = 160

_OPERATOR_NAMES = {
    ast.Add: "addition", ast.Sub: "subtraction", ast.Mult: "multiplication",
    ast.Div: "division", ast.FloorDiv: "floorDivision", ast.Mod: "modulo",
    ast.Pow: "exponentiation", ast.MatMult: "matMult", ast.LShift: "shiftLeft",
    ast.RShift: "arithmeticShiftRight", ast.BitOr: "or", ast.BitXor: "xor",
    ast.BitAnd: "and", ast.And: "logicalAnd", ast.Or: "logicalOr", ast.Not: "logicalNot",
    ast.Invert: "not", ast.UAdd: "plus", ast.USub: "minus", ast.Eq: "equals",
    ast.NotEq: "notEquals", ast.Lt: "lessThan", ast.LtE: "lessEqualsThan",
    ast.Gt: "greaterThan", ast.GtE: "greaterEqualsThan", ast.Is: "is", ast.IsNot: "isNot",
    ast.In: "in", ast.NotIn: "notIn",
}

_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
if hasattr(ast, "TryStar"):
    _COMPOUND = _COMPOUND + (ast.TryStar,)
if hasattr(ast, "Match"):
    _COMPOUND = _COMPOUND + (ast.Match,)
_SCOPE_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass
class _Scope:
    """One dataflow/control-flow scope: a function, a lambda, a class body or the module."""
    entry: str
    exit: Optional[str]
    stmts: List[str] = field(default_factory=list)
    cfg: Dict[str, Set[str]] = field(default_factory=dict)
    defs: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)   # stmt -> [(name, ident)]
    uses: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)   # stmt -> [(name, ident)]
    locals: Dict[str, str] = field(default_factory=dict)                   # name -> LOCAL/PARAM node
    entry_defs: List[Tuple[str, str]] = field(default_factory=list)        # params


class PythonCPGBuilder:
    def __init__(self, max_code_chars: int = MAX_CODE_CHARS):
        self.max_code_chars = max_code_chars

    # ------------------------------------------------------------------ public API
    def build(self, source: str, filename: str = "module.py") -> nx.DiGraph:
        """Returns the CPG; raises SyntaxError for unparsable code (callers decide policy)."""
        tree = ast.parse(source, filename=filename)
        self.G = nx.DiGraph()
        self.lines = source.splitlines()
        self._n = 0
        self._ast2id: Dict[int, str] = {}
        self._scopes: List[_Scope] = []
        self._loop_stack: List[Tuple[str, List[str]]] = []
        self._module_funcs: Dict[str, str] = {}
        self._class_methods: Dict[str, Dict[str, str]] = {}
        self._pending_calls: List[Tuple[str, ast.Call, Optional[str]]] = []

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, 20000))
        try:
            n_lines = max(1, len(self.lines))
            file_id = self._add("FILE", filename, filename, 1, n_lines)
            mod_id = self._add("METHOD", "<module>", "<module>", 1, n_lines)
            add_cpg_edge(self.G, file_id, mod_id, "AST")
            mod_ret = self._add("METHOD_RETURN", "RET", "<module>", n_lines, n_lines)
            add_cpg_edge(self.G, mod_id, mod_ret, "AST")
            self._index_definitions(tree)
            scope = _Scope(entry=mod_id, exit=mod_ret)
            self._run_scope(scope, tree.body, mod_id, class_name=None)
            self._resolve_calls()
        finally:
            sys.setrecursionlimit(old_limit)
        return self.G

    # ------------------------------------------------------------------ helpers
    def _add(self, label: str, code: str, name: str, line: int, end_line: Optional[int] = None) -> str:
        self._n += 1
        nid = str(self._n)
        code = str(code)
        if len(code) > self.max_code_chars:
            code = code[: self.max_code_chars - 3] + "..."
        self.G.add_node(nid, label=label, code=code, name=str(name)[:80],
                        line_number=int(line or 1), end_line=int(end_line or line or 1))
        return nid

    def _segment(self, node: ast.AST) -> str:
        """Cheap source snippet (first line of the node) - O(1), unlike ast.unparse."""
        ln = getattr(node, "lineno", None)
        if not ln or ln > len(self.lines):
            return type(node).__name__
        line = self.lines[ln - 1]
        col = getattr(node, "col_offset", 0) or 0
        end_ln = getattr(node, "end_lineno", ln) or ln
        if end_ln == ln:
            end_col = getattr(node, "end_col_offset", None)
            seg = line[col:end_col] if end_col is not None else line[col:]
        else:
            seg = line[col:].rstrip() + " ..."
        return seg.strip() or type(node).__name__

    @staticmethod
    def _lines(node: ast.AST, default: int = 1) -> Tuple[int, int]:
        s = getattr(node, "lineno", None) or default
        decos = getattr(node, "decorator_list", None)
        if decos:
            s = min([s] + [getattr(d, "lineno", s) for d in decos])
        e = getattr(node, "end_lineno", None) or s
        return int(s), int(e)

    def _index_definitions(self, tree: ast.Module) -> None:
        """Pre-pass so calls can be resolved to definitions that appear later in the file."""
        self._def_names: Dict[int, Tuple[str, Optional[str]]] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._def_names[id(node)] = (node.name, None)
            elif isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self._def_names[id(child)] = (child.name, node.name)

    # ------------------------------------------------------------------ scopes
    def _run_scope(self, scope: _Scope, body: List[ast.stmt], parent_id: str,
                   class_name: Optional[str]) -> None:
        self._scopes.append(scope)
        saved_loops, self._loop_stack = self._loop_stack, []
        block = self._block(body, parent_id)
        exits = self._cfg_block(body, [scope.entry], class_name, block)
        if scope.exit:
            for e in exits:
                self._cfg_edge(e, scope.exit)
        self._loop_stack = saved_loops
        self._scopes.pop()
        self._dataflow(scope)

    def _block(self, stmts: List[ast.stmt], parent_id: str) -> Optional[str]:
        if not stmts:
            return None
        s = getattr(stmts[0], "lineno", 1)
        e = getattr(stmts[-1], "end_lineno", s) or s
        bid = self._add("BLOCK", "<block>", "<block>", s, e)
        add_cpg_edge(self.G, parent_id, bid, "AST")
        return bid

    @property
    def _scope(self) -> _Scope:
        return self._scopes[-1]

    def _cfg_edge(self, u: str, v: str) -> None:
        add_cpg_edge(self.G, u, v, "CFG")
        self._scope.cfg.setdefault(u, set()).add(v)

    # ------------------------------------------------------------------ control flow
    def _cfg_block(self, stmts: List[ast.stmt], preds: List[str], class_name: Optional[str],
                   ast_parent: Optional[str], cdg_parent: Optional[str] = None) -> List[str]:
        cur = list(preds)
        for st in stmts:
            sid, exits = self._cfg_stmt(st, cur, class_name, ast_parent)
            if cdg_parent is not None and sid is not None:
                add_cpg_edge(self.G, cdg_parent, sid, "CDG")
            cur = exits
        return cur

    def _cfg_stmt(self, st: ast.stmt, preds: List[str], class_name: Optional[str],
                  ast_parent: Optional[str]) -> Tuple[Optional[str], List[str]]:
        sc = self._scope

        def header(code: str, name: str) -> str:
            s, e = self._lines(st)
            hid = self._add("CONTROL_STRUCTURE", code, name, s, e)
            if ast_parent:
                add_cpg_edge(self.G, ast_parent, hid, "AST")
            for p in preds:
                self._cfg_edge(p, hid)
            sc.stmts.append(hid)
            return hid

        def cond(hid: str, expr: Optional[ast.AST]) -> None:
            if expr is None:
                return
            cid = self._expr(expr, hid, class_name)
            if cid:
                add_cpg_edge(self.G, hid, cid, "CONDITION")
            self._record_names(hid, [expr])

        if isinstance(st, ast.If):
            hid = header("if " + self._segment(st.test), "if")
            cond(hid, st.test)
            b1 = self._block(st.body, hid)
            ex = self._cfg_block(st.body, [hid], class_name, b1, cdg_parent=hid)
            if st.orelse:
                b2 = self._block(st.orelse, hid)
                ex += self._cfg_block(st.orelse, [hid], class_name, b2, cdg_parent=hid)
            else:
                ex.append(hid)
            return hid, ex

        if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(st, ast.While):
                hid = header("while " + self._segment(st.test), "while")
                cond(hid, st.test)
            else:
                hid = header("for " + self._segment(st.target) + " in " + self._segment(st.iter), "for")
                self._expr(st.target, hid, class_name)
                it = self._expr(st.iter, hid, class_name)
                if it:
                    add_cpg_edge(self.G, hid, it, "CONDITION")
                self._record_names(hid, [st.target, st.iter])
            self._loop_stack.append((hid, []))
            b1 = self._block(st.body, hid)
            body_exits = self._cfg_block(st.body, [hid], class_name, b1, cdg_parent=hid)
            for e in body_exits:
                self._cfg_edge(e, hid)                      # back edge
            _, breaks = self._loop_stack.pop()
            if st.orelse:
                b2 = self._block(st.orelse, hid)
                ex = self._cfg_block(st.orelse, [hid], class_name, b2, cdg_parent=hid)
            else:
                ex = [hid]
            return hid, ex + breaks

        try_types = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
        if isinstance(st, try_types):
            hid = header("try", "try")
            b1 = self._block(st.body, hid)
            body_exits = self._cfg_block(st.body, [hid], class_name, b1)
            exits: List[str] = []
            for h in st.handlers:
                hs, he = self._lines(h)
                typ = self._segment(h.type) if h.type is not None else ""
                hn = self._add("CONTROL_STRUCTURE", f"except {typ}".strip(), "except", hs, he)
                add_cpg_edge(self.G, hid, hn, "AST")
                self._cfg_edge(hid, hn)
                for p in body_exits:
                    self._cfg_edge(p, hn)
                sc.stmts.append(hn)
                if h.type is not None:
                    self._expr(h.type, hn, class_name)
                if h.name:
                    ident = self._add("IDENTIFIER", h.name, h.name, hs, hs)
                    add_cpg_edge(self.G, hn, ident, "AST")
                    sc.defs.setdefault(hn, []).append((h.name, ident))
                bh = self._block(h.body, hn)
                exits += self._cfg_block(h.body, [hn], class_name, bh, cdg_parent=hn)
            if st.orelse:
                b2 = self._block(st.orelse, hid)
                exits += self._cfg_block(st.orelse, body_exits, class_name, b2)
            else:
                exits += body_exits
            if st.finalbody:
                b3 = self._block(st.finalbody, hid)
                exits = self._cfg_block(st.finalbody, exits or [hid], class_name, b3)
            return hid, exits

        if isinstance(st, (ast.With, ast.AsyncWith)):
            hid = header("with " + ", ".join(self._segment(i.context_expr) for i in st.items), "with")
            exprs: List[ast.AST] = []
            for item in st.items:
                self._expr(item.context_expr, hid, class_name)
                exprs.append(item.context_expr)
                if item.optional_vars is not None:
                    self._expr(item.optional_vars, hid, class_name)
                    exprs.append(item.optional_vars)
            self._record_names(hid, exprs)
            b1 = self._block(st.body, hid)
            return hid, self._cfg_block(st.body, [hid], class_name, b1, cdg_parent=hid)

        if hasattr(ast, "Match") and isinstance(st, ast.Match):
            hid = header("match " + self._segment(st.subject), "match")
            cond(hid, st.subject)
            exits = [hid]
            for case in st.cases:
                cs = getattr(case.pattern, "lineno", st.lineno)
                cn = self._add("CONTROL_STRUCTURE", "case " + self._segment(case.pattern), "case", cs, cs)
                add_cpg_edge(self.G, hid, cn, "AST")
                add_cpg_edge(self.G, hid, cn, "CDG")
                self._cfg_edge(hid, cn)
                sc.stmts.append(cn)
                bc = self._block(case.body, cn)
                exits += self._cfg_block(case.body, [cn], class_name, bc, cdg_parent=cn)
            return hid, exits

        if isinstance(st, (ast.Break, ast.Continue)):
            word = "break" if isinstance(st, ast.Break) else "continue"
            hid = header(word, word)
            if self._loop_stack:
                loop_head, breaks = self._loop_stack[-1]
                if isinstance(st, ast.Break):
                    breaks.append(hid)
                else:
                    self._cfg_edge(hid, loop_head)
            return hid, []

        # ---- simple statements and nested definitions ------------------------------
        sid = self._simple_stmt(st, ast_parent, class_name)
        for p in preds:
            self._cfg_edge(p, sid)
        sc.stmts.append(sid)
        if isinstance(st, (ast.Return, ast.Raise)):
            if sc.exit:
                self._cfg_edge(sid, sc.exit)
            return sid, []
        return sid, [sid]

    # ------------------------------------------------------------------ statements
    def _simple_stmt(self, st: ast.stmt, parent: Optional[str], class_name: Optional[str]) -> str:
        s, e = self._lines(st)

        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mid = self._function(st, parent, class_name)
            self._scope.defs.setdefault(mid, []).append((st.name, mid))
            return mid

        if isinstance(st, ast.ClassDef):
            return self._class(st, parent)

        if isinstance(st, ast.Return):
            rid = self._add("RETURN", self._segment(st), "return", s, e)
            if parent:
                add_cpg_edge(self.G, parent, rid, "AST")
            if st.value is not None:
                v = self._expr(st.value, rid, class_name)
                if v:
                    add_cpg_edge(self.G, rid, v, "ARGUMENT")
            self._record_names(rid, [st])
            return rid

        if isinstance(st, ast.Raise):
            rid = self._add("CONTROL_STRUCTURE", self._segment(st), "raise", s, e)
            if parent:
                add_cpg_edge(self.G, parent, rid, "AST")
            for x in (st.exc, st.cause):
                if x is not None:
                    self._expr(x, rid, class_name)
            self._record_names(rid, [st])
            return rid

        if isinstance(st, ast.Expr):
            vid = self._expr(st.value, parent, class_name)
            self._record_names(vid, [st])
            return vid

        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if isinstance(st, ast.AugAssign):
                op = "assignment" + _OPERATOR_NAMES.get(type(st.op), "op").capitalize()
                targets = [st.target]
            elif isinstance(st, ast.AnnAssign):
                op, targets = "assignment", [st.target]
            else:
                op, targets = "assignment", list(st.targets)
            cid = self._add("CALL", self._segment(st), f"<operator>.{op}", s, e)
            if parent:
                add_cpg_edge(self.G, parent, cid, "AST")
            for t in targets:
                tid = self._expr(t, cid, class_name)
                if tid:
                    add_cpg_edge(self.G, cid, tid, "ARGUMENT")
            if getattr(st, "value", None) is not None:
                vid = self._expr(st.value, cid, class_name)
                if vid:
                    add_cpg_edge(self.G, cid, vid, "ARGUMENT")
            if class_name is not None and self._scope_is_class():
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            mem = self._add("MEMBER", n.id, n.id, s, s)
                            add_cpg_edge(self.G, self._scope.entry, mem, "AST")
            self._record_names(cid, [st], aug=isinstance(st, ast.AugAssign))
            return cid

        if isinstance(st, (ast.Import, ast.ImportFrom)):
            cid = self._add("CALL", self._segment(st), "import", s, e)
            if parent:
                add_cpg_edge(self.G, parent, cid, "AST")
            for alias in st.names:
                bound = (alias.asname or alias.name).split(".")[0]
                if bound == "*":
                    continue
                ident = self._add("IDENTIFIER", bound, bound, s, s)
                add_cpg_edge(self.G, cid, ident, "AST")
                self._scope.defs.setdefault(cid, []).append((bound, ident))
            return cid

        label, name = "UNKNOWN", type(st).__name__.lower()
        if isinstance(st, ast.Pass):
            label = "BLOCK"
        elif isinstance(st, (ast.Assert, ast.Delete)):
            label, name = "CALL", "assert" if isinstance(st, ast.Assert) else "<operator>.delete"
        uid = self._add(label, self._segment(st), name, s, e)
        if parent:
            add_cpg_edge(self.G, parent, uid, "AST")
        for child in ast.iter_child_nodes(st):
            if isinstance(child, ast.expr):
                self._expr(child, uid, class_name)
        self._record_names(uid, [st])
        return uid

    def _scope_is_class(self) -> bool:
        return self.G.nodes[self._scope.entry].get("label") == "TYPE_DECL"

    def _decorators(self, node, owner: str, class_name: Optional[str]) -> None:
        for d in getattr(node, "decorator_list", []):
            mid = self._add("MODIFIER", "@" + self._segment(d), "decorator",
                            getattr(d, "lineno", node.lineno), getattr(d, "lineno", node.lineno))
            add_cpg_edge(self.G, owner, mid, "AST")

    def _function(self, fn, parent: Optional[str], class_name: Optional[str]) -> str:
        s, e = self._lines(fn)
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        if fn.args.vararg:
            params.append("*" + fn.args.vararg.arg)
        params += [a.arg for a in fn.args.kwonlyargs]
        if fn.args.kwarg:
            params.append("**" + fn.args.kwarg.arg)
        prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
        mid = self._add("METHOD", f"{prefix} {fn.name}({', '.join(params)})", fn.name, s, e)
        if parent:
            add_cpg_edge(self.G, parent, mid, "AST")
        key = self._def_names.get(id(fn))
        if key:
            fname, cname = key
            if cname is None:
                self._module_funcs.setdefault(fname, mid)
            else:
                self._class_methods.setdefault(cname, {}).setdefault(fname, mid)
        self._decorators(fn, mid, class_name)
        ret = self._add("METHOD_RETURN", "RET", fn.name, e, e)
        add_cpg_edge(self.G, mid, ret, "AST")
        scope = _Scope(entry=mid, exit=ret)
        self._add_params(fn.args, mid, scope, class_name)
        self._run_scope(scope, fn.body, mid, class_name)
        return mid

    def _add_params(self, args: ast.arguments, mid: str, scope: _Scope, class_name: Optional[str]) -> None:
        all_args = list(args.posonlyargs) + list(args.args)
        if args.vararg:
            all_args.append(args.vararg)
        all_args += list(args.kwonlyargs)
        if args.kwarg:
            all_args.append(args.kwarg)
        for a in all_args:
            ln = getattr(a, "lineno", None) or self.G.nodes[mid]["line_number"]
            pid = self._add("METHOD_PARAMETER_IN", a.arg, a.arg, ln, ln)
            add_cpg_edge(self.G, mid, pid, "AST")
            scope.locals[a.arg] = pid
            scope.entry_defs.append((a.arg, pid))
        # default values are evaluated in the enclosing scope
        for d in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            self._expr(d, mid, class_name)

    def _class(self, cls: ast.ClassDef, parent: Optional[str]) -> str:
        s, e = self._lines(cls)
        bases = [self._segment(b) for b in cls.bases]
        tid = self._add("TYPE_DECL", f"class {cls.name}" + (f"({', '.join(bases)})" if bases else ""),
                        cls.name, s, e)
        if parent:
            add_cpg_edge(self.G, parent, tid, "AST")
        self._scope.defs.setdefault(tid, []).append((cls.name, tid))
        self._decorators(cls, tid, cls.name)
        for b in cls.bases:
            rid = self._add("TYPE_REF", self._segment(b), self._segment(b), getattr(b, "lineno", s), getattr(b, "lineno", s))
            add_cpg_edge(self.G, tid, rid, "AST")
        # class body: its own scope (Joern models it as a separate method too)
        scope = _Scope(entry=tid, exit=None)
        self._run_scope(scope, cls.body, tid, class_name=cls.name)
        return tid

    # ------------------------------------------------------------------ expressions
    def _expr(self, node: ast.AST, parent: Optional[str], class_name: Optional[str]) -> Optional[str]:
        if node is None:
            return None
        s, e = self._lines(node, default=self.G.nodes[parent]["line_number"] if parent else 1)

        def mk(label: str, name: str, code: Optional[str] = None) -> str:
            nid = self._add(label, code if code is not None else self._segment(node), name, s, e)
            if parent:
                add_cpg_edge(self.G, parent, nid, "AST")
            self._ast2id[id(node)] = nid
            return nid

        def args(owner: str, children: List[ast.AST]) -> None:
            for c in children:
                cid = self._expr(c, owner, class_name)
                if cid:
                    add_cpg_edge(self.G, owner, cid, "ARGUMENT")

        if isinstance(node, ast.Name):
            return mk("IDENTIFIER", node.id, node.id)
        if isinstance(node, ast.Constant):
            return mk("LITERAL", type(node.value).__name__)
        if isinstance(node, ast.JoinedStr):
            nid = mk("LITERAL", "fstring")
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    self._expr(v.value, nid, class_name)
            return nid
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            else:
                name = "<dynamic>"
            nid = mk("CALL", name)
            if isinstance(func, ast.Attribute):
                rid = self._expr(func.value, nid, class_name)
                if rid:
                    add_cpg_edge(self.G, nid, rid, "RECEIVER")
            elif not isinstance(func, ast.Name):
                self._expr(func, nid, class_name)
            args(nid, list(node.args) + [k.value for k in node.keywords])
            self._pending_calls.append((nid, node, class_name))
            return nid
        if isinstance(node, ast.Attribute):
            nid = mk("CALL", "<operator>.fieldAccess")
            args(nid, [node.value])
            fid = self._add("FIELD_IDENTIFIER", node.attr, node.attr, s, s)
            add_cpg_edge(self.G, nid, fid, "AST")
            add_cpg_edge(self.G, nid, fid, "ARGUMENT")
            return nid
        if isinstance(node, ast.BinOp):
            nid = mk("CALL", "<operator>." + _OPERATOR_NAMES.get(type(node.op), "binary"))
            args(nid, [node.left, node.right])
            return nid
        if isinstance(node, ast.BoolOp):
            nid = mk("CALL", "<operator>." + _OPERATOR_NAMES.get(type(node.op), "bool"))
            args(nid, node.values)
            return nid
        if isinstance(node, ast.UnaryOp):
            nid = mk("CALL", "<operator>." + _OPERATOR_NAMES.get(type(node.op), "unary"))
            args(nid, [node.operand])
            return nid
        if isinstance(node, ast.Compare):
            nid = mk("CALL", "<operator>." + _OPERATOR_NAMES.get(type(node.ops[0]), "compare"))
            args(nid, [node.left] + list(node.comparators))
            return nid
        if isinstance(node, ast.Subscript):
            nid = mk("CALL", "<operator>.indexAccess")
            args(nid, [node.value, node.slice])
            return nid
        if isinstance(node, ast.IfExp):
            nid = mk("CALL", "<operator>.conditional")
            args(nid, [node.test, node.body, node.orelse])
            return nid
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            nid = mk("CALL", f"<operator>.{type(node).__name__.lower()}Literal")
            args(nid, node.elts)
            return nid
        if isinstance(node, ast.Dict):
            nid = mk("CALL", "<operator>.dictLiteral")
            args(nid, [k for k in node.keys if k is not None] + list(node.values))
            return nid
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            nid = mk("CONTROL_STRUCTURE", "comprehension")
            elts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for gen in node.generators:
                elts += [gen.target, gen.iter] + list(gen.ifs)
            args(nid, elts)
            return nid
        if isinstance(node, ast.Lambda):
            nid = mk("METHOD", "<lambda>")
            ret = self._add("METHOD_RETURN", "RET", "<lambda>", e, e)
            add_cpg_edge(self.G, nid, ret, "AST")
            scope = _Scope(entry=nid, exit=ret)
            self._add_params(node.args, nid, scope, class_name)
            self._scopes.append(scope)
            body = self._expr(node.body, nid, class_name)
            if body:
                self._cfg_edge(nid, body)
                self._cfg_edge(body, ret)
                scope.stmts.append(body)
                self._record_names(body, [node.body])
            self._scopes.pop()
            self._dataflow(scope)
            return nid
        if isinstance(node, ast.NamedExpr):
            nid = mk("CALL", "<operator>.assignment")
            args(nid, [node.target, node.value])
            return nid
        if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom)):
            nid = mk("CALL", "<operator>." + type(node).__name__.lower())
            if getattr(node, "value", None) is not None:
                args(nid, [node.value])
            return nid
        if isinstance(node, ast.Starred):
            nid = mk("CALL", "<operator>.unpack")
            args(nid, [node.value])
            return nid
        if isinstance(node, ast.Slice):
            nid = mk("CALL", "<operator>.slice")
            args(nid, [x for x in (node.lower, node.upper, node.step) if x is not None])
            return nid
        if isinstance(node, ast.FormattedValue):
            return self._expr(node.value, parent, class_name)
        # Any other expression (patterns, etc.): generic node over its children.
        nid = mk("UNKNOWN", type(node).__name__)
        for c in ast.iter_child_nodes(node):
            if isinstance(c, ast.expr):
                self._expr(c, nid, class_name)
        return nid

    # ------------------------------------------------------------------ dataflow
    def _record_names(self, stmt_id: Optional[str], roots: List[ast.AST], aug: bool = False) -> None:
        """Collects defs (Store/Del) and uses (Load) of plain names under ``roots``,
        without descending into nested function/class/lambda scopes."""
        if stmt_id is None:
            return
        sc = self._scope
        stack = list(roots)
        while stack:
            n = stack.pop()
            if isinstance(n, _SCOPE_DEFS) and n not in roots:
                continue
            if isinstance(n, _SCOPE_DEFS):
                # statement-level def: only decorators/defaults/bases are evaluated here
                for d in getattr(n, "decorator_list", []):
                    stack.append(d)
                continue
            if isinstance(n, ast.Name):
                gid = self._ast2id.get(id(n))
                if gid is None:
                    continue
                if isinstance(n.ctx, ast.Load) or aug:
                    sc.uses.setdefault(stmt_id, []).append((n.id, gid))
                if isinstance(n.ctx, (ast.Store, ast.Del)):
                    sc.defs.setdefault(stmt_id, []).append((n.id, gid))
                continue
            if isinstance(n, _COMPOUND):
                continue          # compound statements record their own header parts
            stack.extend(ast.iter_child_nodes(n))

    def _dataflow(self, sc: _Scope) -> None:
        """Iterative reaching definitions (bit vectors) + REF edges for one scope."""
        # 1. Declarations: LOCAL nodes for every assigned name, REF edges for every occurrence
        for stmt, defs in sc.defs.items():
            for name, ident in defs:
                if name not in sc.locals and self.G.nodes[ident].get("label") == "IDENTIFIER":
                    ln = self.G.nodes[ident]["line_number"]
                    lid = self._add("LOCAL", name, name, ln, ln)
                    add_cpg_edge(self.G, sc.entry, lid, "AST")
                    sc.locals[name] = lid
        for table in (sc.defs, sc.uses):
            for _, pairs in table.items():
                for name, ident in pairs:
                    decl = sc.locals.get(name)
                    if decl and decl != ident and self.G.nodes[ident].get("label") == "IDENTIFIER":
                        add_cpg_edge(self.G, ident, decl, "REF")

        # 2. Reaching definitions over the statement CFG
        all_defs: List[Tuple[str, str]] = list(sc.entry_defs)
        def_bit: Dict[Tuple[str, str], int] = {}
        for stmt in sc.stmts:
            for d in sc.defs.get(stmt, []):
                all_defs.append(d)
        if not all_defs:
            return
        name_mask: Dict[str, int] = {}
        for i, (name, ident) in enumerate(all_defs):
            def_bit[(name, ident)] = i
            name_mask[name] = name_mask.get(name, 0) | (1 << i)

        gen: Dict[str, int] = {}
        kill: Dict[str, int] = {}
        for stmt in sc.stmts:
            g = 0
            k = 0
            for name, ident in sc.defs.get(stmt, []):
                g |= 1 << def_bit[(name, ident)]
                k |= name_mask[name]
            gen[stmt], kill[stmt] = g, k
        entry_out = 0
        for d in sc.entry_defs:
            entry_out |= 1 << def_bit[d]

        preds: Dict[str, List[str]] = {}
        for u, vs in sc.cfg.items():
            for v in vs:
                preds.setdefault(v, []).append(u)
        out: Dict[str, int] = {s: gen[s] for s in sc.stmts}
        out[sc.entry] = entry_out
        in_: Dict[str, int] = {}
        changed = True
        iterations = 0
        while changed and iterations < 200:
            changed = False
            iterations += 1
            for s in sc.stmts:
                i = 0
                for p in preds.get(s, ()):
                    i |= out.get(p, 0)
                o = gen[s] | (i & ~kill[s])
                if i != in_.get(s) or o != out[s]:
                    in_[s], out[s] = i, o
                    changed = True

        for s in sc.stmts:
            reaching = in_.get(s, 0)
            if not reaching:
                continue
            for name, use_ident in sc.uses.get(s, []):
                mask = reaching & name_mask.get(name, 0)
                while mask:
                    low = mask & -mask
                    _, def_ident = all_defs[low.bit_length() - 1]
                    add_cpg_edge(self.G, def_ident, use_ident, "REACHING_DEF")
                    mask ^= low

    # ------------------------------------------------------------------ call graph
    def _resolve_calls(self) -> None:
        for call_id, node, class_name in self._pending_calls:
            func = node.func
            target = None
            if isinstance(func, ast.Name):
                target = self._module_funcs.get(func.id)
                if target is None and func.id in self._class_methods:
                    target = self._class_methods[func.id].get("__init__")
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id in ("self", "cls") and class_name:
                    target = self._class_methods.get(class_name, {}).get(func.attr)
                elif func.value.id in self._class_methods:
                    target = self._class_methods[func.value.id].get(func.attr)
            if target:
                add_cpg_edge(self.G, call_id, target, "CALL")


def build_python_cpg(source: str, filename: str = "module.py") -> nx.DiGraph:
    """Convenience wrapper. Raises SyntaxError on unparsable code."""
    return PythonCPGBuilder().build(source, filename)
