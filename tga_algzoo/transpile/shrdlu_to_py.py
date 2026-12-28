"""Idiomatic, standalone `shrdlu v4 -> Python` detranspiler (`docs/transpiler.md`).

Turns a `shrdlu.Program` (or `.shrdlu` source string) into clean, self-contained,
executable Python 3 code with zero runtime dependency on `tga_algzoo`, `torch`,
`etaoin`, or hidden weights — using only the Python standard library.

Public API:
  - `detranspile(prog, *, simplify=True, func_name="run", include_decorator=True, glosses=None, harden=False, vocab_size=None) -> str`
  - `exec_detranspiled(code, func_name="run") -> Callable`
  - `verify_detranspiled(prog, x, *, decode_token=None, encode_token=None, atol=1e-5, simplify=True, harden=False, vocab_size=None) -> dict[str, Any]`
"""

from __future__ import annotations

import copy
import keyword
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

from .. import shrdlu
from ..etaoin import asm
from ..shrdlu import opt as shrdlu_opt
from ..shrdlu.check import _MacroExpander, _classify_scan_dict_decay, _eval_pure_const_int

# --- Constants & reserved identifiers ------------------------------------------------------------

_RESERVED_IDENTS: frozenset[str] = frozenset(keyword.kwlist) | frozenset(
    {
        "None", "True", "False", "match", "case", "type",
        "int", "float", "str", "bool", "list", "dict", "set", "tuple", "frozenset",
        "min", "max", "abs", "sum", "len", "range", "round", "all", "any", "enumerate", "zip",
        "math", "Any", "Callable", "shrdlu_program", "opaque_hole",
        "s3_mul", "d4_mul", "mode", "tokens", "xs", "outputs", "t", "n",
    }
)

_ATTEND_MACROS = frozenset(
    {
        "mean", "sum", "frac", "count", "exists?", "gather", "lookup", "lookup-last",
        "argmax-of", "max-of", "rank", "kth-largest", "prev-same", "window-argmax",
        "ptr-hop", "hist", "count-of", "mode", "cdf",
    }
)

_SCAN_FORMS = frozenset(
    {
        "scan", "scan~", "scan-dict", "scan-dict~", "scan-group",
        "prefix-sum", "prefix-count", "prefix-any?", "prefix-parity",
        "step-index", "since", "latch", "latch~", "ema", "dict-lookup",
    }
)

_NONLOCAL_FORMS = _ATTEND_MACROS | _SCAN_FORMS | frozenset({"attend", "attend~", "prev", "window", "ngram?"})


# --- Type + nullability + sparse-vector tracking -------------------------------------------------

@dataclass(frozen=True)
class _VType:
    kind: str                       # "real" | "bool" | "int" | "vec" | "dict"
    domain: int | None = None
    length: int | None = None
    elem: str | None = None         # "real" | "bool" | "int" for vec
    nullable: bool = False          # True if scalar (or vec int element) can be None
    sparse: bool = False            # True for tokenizer-backed vec of symbolic length `out`
    dict_key_is_vec: bool = False
    dict_val: _VType | None = None
    dict_mode: str = "overwrite"
    length_py: str | None = None    # Optional dynamic length expression (e.g. "n") when length is None
    domain_py: str | None = None    # Optional dynamic domain expression (e.g. "n", "(n + 1)") when domain is None

    def is_real_like(self) -> bool:
        return self.kind == "real" or (self.kind == "vec" and self.elem == "real")

    def is_discrete(self) -> bool:
        return self.kind in ("int", "bool") or (self.kind == "vec" and self.elem in ("int", "bool"))


_VT_REAL = _VType("real")
_VT_BOOL = _VType("bool", domain=2)


def _vt_int(domain: int | None = None, *, nullable: bool = False, domain_py: str | None = None) -> _VType:
    return _VType("int", domain=domain, nullable=nullable, domain_py=domain_py)


def _vt_vec(
    length: int | None,
    elem: str = "real",
    *,
    nullable: bool = False,
    sparse: bool = False,
    length_py: str | None = None,
) -> _VType:
    return _VType("vec", length=length, elem=elem, nullable=nullable, sparse=sparse, length_py=length_py)


def _vt_dict(
    key_is_vec: bool,
    val_type: _VType,
    mode: str = "overwrite",
) -> _VType:
    return _VType("dict", dict_key_is_vec=key_is_vec, dict_val=val_type, dict_mode=mode)


# --- Pipe-only preprocessor (keeps all idiomatic v4 macros intact) -------------------------------

def _balance_binop_terms(op: str, terms: list[Any]) -> Any:
    """Balance a list of associative binary terms into an O(log K)-depth tree."""
    cur = list(terms)
    while len(cur) > 1:
        nxt: list[Any] = []
        for m in range(0, len(cur), 2):
            if m + 1 < len(cur):
                nxt.append([op, cur[m], cur[m + 1]])
            else:
                nxt.append(cur[m])
        cur = nxt
    return cur[0]


def _balance_add_terms(terms: list[Any]) -> Any:
    """Balance a list of additive terms into an O(log K)-depth binary `+` tree."""
    return _balance_binop_terms("+", terms)


def _flatten_binop_terms(op: str, expr: Any) -> list[Any]:
    """Iteratively flatten a binary `op` tree into a flat list of operands (no recursion)."""
    out: list[Any] = []
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list) and len(cur) == 3 and cur[0] == op:
            stack.append(cur[2])
            stack.append(cur[1])
        else:
            out.append(cur)
    return out


def _expand_pipes(expr: Any) -> Any:
    """Expand only `(-> x step ...)` pipes (balancing contiguous `+` runs) & deep binary `+`/`or`/`and` chains."""
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        return copy.deepcopy(expr)
    if h == "->":
        acc = expr[1]
        steps = expr[2:]
        i = 0
        n_steps = len(steps)
        while i < n_steps:
            step = steps[i]
            if isinstance(step, list) and len(step) == 2 and step[0] == "+":
                j = i
                while j < n_steps and isinstance(steps[j], list) and len(steps[j]) == 2 and steps[j][0] == "+":
                    j += 1
                if j - i > 32:
                    acc = _balance_add_terms([acc, *(steps[k][1] for k in range(i, j))])
                else:
                    for k in range(i, j):
                        acc = ["+", acc, steps[k][1]]
                i = j
            else:
                if isinstance(step, list) and step:
                    acc = [step[0], acc, *step[1:]]
                else:
                    acc = [step, acc]
                i += 1
        return _expand_pipes(acc)
    if h in ("+", "or", "and") and len(expr) == 3:
        c1, c2 = expr[1], expr[2]
        if (isinstance(c1, list) and len(c1) == 3 and c1[0] == h) or (
            isinstance(c2, list) and len(c2) == 3 and c2[0] == h
        ):
            terms = [_expand_pipes(t) for t in _flatten_binop_terms(h, expr)]
            if len(terms) > 32:
                return _balance_binop_terms(h, terms)
            acc = terms[0]
            for t in terms[1:]:
                acc = [h, acc, t]
            return acc
    if h == "if" and len(expr) == 4 and isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
        clauses: list[tuple[Any, Any]] = []
        cur: Any = expr
        while isinstance(cur, list) and len(cur) == 4 and cur[0] == "if":
            clauses.append((_expand_pipes(cur[1]), _expand_pipes(cur[2])))
            cur = cur[3]
        res = _expand_pipes(cur)
        for c_e, t_e in reversed(clauses):
            res = ["if", c_e, t_e, res]
        return res
    if h == "define" and len(expr) == 3:
        return ["define", expr[1], _expand_pipes(expr[2])]
    if h in ("let", "let*") and len(expr) >= 3:
        return [h, [[b[0], _expand_pipes(b[1])] for b in expr[1]], *(_expand_pipes(e) for e in expr[2:])]
    if h == "vec-of" and len(expr) == 3:
        return ["vec-of", [expr[1][0], _expand_pipes(expr[1][1])], _expand_pipes(expr[2])]
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        out = [h, list(expr[1]), _expand_pipes(expr[2]), _expand_pipes(expr[3])]
        if len(expr) == 5:
            out.append(_expand_pipes(expr[4]))
        return out
    if h == "cond":
        return ["cond", *(["else", _expand_pipes(c[1])] if c[0] == "else" else [_expand_pipes(c[0]), _expand_pipes(c[1])] for c in expr[1:])]
    if h == "case":
        return ["case", _expand_pipes(expr[1]), *(["else", _expand_pipes(c[1])] if c[0] == "else" else [_expand_pipes(c[0]), _expand_pipes(c[1])] for c in expr[2:])]
    return [h, *(_expand_pipes(a) for a in expr[1:])]


def _harden_expr(expr: Any) -> Any:
    """Harden soft v4 forms (`attend~`, `scan~`, `scan-dict~`, `latch~`, `if~`, `=~`, `<~`) iteratively."""
    work: list[tuple[str, Any]] = [("eval", expr)]
    res: list[Any] = []

    while work:
        tag, item = work.pop()
        if tag == "eval":
            if not isinstance(item, list) or not item:
                res.append(item)
                continue
            h = item[0]
            if h == "?":
                res.append(copy.deepcopy(item))
                continue
            if h == "define" and len(item) == 3:
                work.append(("define", item[1]))
                work.append(("eval", item[2]))
                continue
            if h in ("let", "let*") and len(item) >= 3:
                bnames = [b[0] for b in item[1]]
                n_body = len(item) - 2
                work.append(("let", (h, bnames, n_body)))
                for e in reversed(item[2:]):
                    work.append(("eval", e))
                for b in reversed(item[1]):
                    work.append(("eval", b[1]))
                continue
            if h == "vec-of" and len(item) == 3:
                work.append(("vec-of", item[1][0]))
                work.append(("eval", item[2]))
                work.append(("eval", item[1][1]))
                continue
            if h in ("attend", "attend~") and len(item) in (4, 5):
                work.append(("attend", (list(item[1]), len(item) - 2)))
                for a in reversed(item[2:]):
                    work.append(("eval", a))
                continue
            if h == "scan~" and len(item) in (3, 4):
                work.append(("call", ("scan", len(item) - 1)))
                for a in reversed(item[1:]):
                    work.append(("eval", a))
                continue
            if h == "scan-dict~" and len(item) in (4, 5):
                work.append(("call", ("scan-dict", len(item) - 1)))
                for a in reversed(item[1:]):
                    work.append(("eval", a))
                continue
            if h == "latch~" and len(item) == 3:
                work.append(("latch~", None))
                work.append(("eval", item[2]))
                work.append(("eval", item[1]))
                continue
            if h == "if~" and len(item) == 4:
                work.append(("if~", None))
                work.append(("eval", item[3]))
                work.append(("eval", item[2]))
                work.append(("eval", item[1]))
                continue
            if h == "=~" and len(item) in (3, 4):
                work.append(("call", ("=", 2)))
                work.append(("eval", item[2]))
                work.append(("eval", item[1]))
                continue
            if h == "<~" and len(item) in (3, 4):
                work.append(("call", ("<", 2)))
                work.append(("eval", item[2]))
                work.append(("eval", item[1]))
                continue
            if h == "cond":
                is_else = [c[0] == "else" for c in item[1:]]
                work.append(("cond", is_else))
                for c in reversed(item[1:]):
                    work.append(("eval", c[1]))
                    if c[0] != "else":
                        work.append(("eval", c[0]))
                continue
            if h == "case":
                is_else = [c[0] == "else" for c in item[2:]]
                work.append(("case", is_else))
                for c in reversed(item[2:]):
                    work.append(("eval", c[1]))
                    if c[0] != "else":
                        work.append(("eval", c[0]))
                work.append(("eval", item[1]))
                continue
            work.append(("call", (h, len(item) - 1)))
            for a in reversed(item[1:]):
                work.append(("eval", a))
        elif tag == "define":
            res.append(["define", item, res.pop()])
        elif tag == "let":
            h, bnames, n_body = item
            n_tot = len(bnames) + n_body
            vals = res[-n_tot:]
            del res[-n_tot:]
            binds = [[nm, v] for nm, v in zip(bnames, vals[: len(bnames)])]
            res.append([h, binds, *vals[len(bnames) :]])
        elif tag == "vec-of":
            body_v = res.pop()
            bnd_v = res.pop()
            res.append(["vec-of", [item, bnd_v], body_v])
        elif tag == "attend":
            jlist, n_args = item
            vals = res[-n_args:]
            del res[-n_args:]
            res.append(["attend", jlist, *vals])
        elif tag == "latch~":
            v2 = res.pop()
            v1 = res.pop()
            res.append(["latch", [">", v1, 0.5], v2])
        elif tag == "if~":
            v3 = res.pop()
            v2 = res.pop()
            v1 = res.pop()
            res.append(["if", [">", v1, 0.5], v2, v3])
        elif tag == "cond":
            is_else = item
            n_vals = sum(1 if ie else 2 for ie in is_else)
            vals = res[-n_vals:] if n_vals else []
            if n_vals:
                del res[-n_vals:]
            clauses_out = []
            idx = 0
            for ie in is_else:
                if ie:
                    clauses_out.append(["else", vals[idx]])
                    idx += 1
                else:
                    clauses_out.append([vals[idx], vals[idx + 1]])
                    idx += 2
            res.append(["cond", *clauses_out])
        elif tag == "case":
            is_else = item
            n_vals = 1 + sum(1 if ie else 2 for ie in is_else)
            vals = res[-n_vals:]
            del res[-n_vals:]
            scrut = vals[0]
            clauses_out = []
            idx = 1
            for ie in is_else:
                if ie:
                    clauses_out.append(["else", vals[idx]])
                    idx += 1
                else:
                    clauses_out.append([vals[idx], vals[idx + 1]])
                    idx += 2
            res.append(["case", scrut, *clauses_out])
        else:  # "call"
            h, n_args = item
            vals = res[-n_args:] if n_args else []
            if n_args:
                del res[-n_args:]
            res.append([h, *vals])
    return res[0]


# --- Static type & expression analyzers ----------------------------------------------------------

def _is_bool_lit(x: Any) -> bool:
    return isinstance(x, bool) or x in ("#t", "#f")


def _is_num(x: Any) -> bool:
    return shrdlu._is_num(x)


def _is_int_lit(x: Any) -> bool:
    return shrdlu._is_int_val(x)


def _fmt_num(x: int | float) -> str:
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    fx = float(x)
    if math.isinf(fx):
        return "float('-inf')" if fx < 0 else "float('inf')"
    if fx.is_integer() and abs(fx) < 1e9:
        return f"{int(fx)}.0"
    return repr(fx)


def _raw_sanitize(name: str) -> str:
    s = name.strip()
    if s.endswith("?"):
        s = s[:-1] + "_q"
    s = s.replace("~", "_soft").replace("-", "_")
    s = re.sub(r"[^0-9a-zA-Z_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "v"
    if s[0].isdigit():
        s = "_" + s
    return s


def _has_any_form(expr: Any, forms: frozenset[str]) -> bool:
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            continue
        if isinstance(h, str):
            if h in forms:
                return True
            stack.extend(cur[1:])
        else:
            stack.extend(cur)
    return False


def _mentions_any(expr: Any, names: set[str], *, shadowed: frozenset[str] = frozenset()) -> bool:
    """Return True if `expr` references any unshadowed identifier in `names` (iterative)."""
    stack: list[tuple[Any, frozenset[str]]] = [(expr, shadowed)]
    while stack:
        cur, sh = stack.pop()
        if isinstance(cur, str):
            if cur in names and cur not in sh:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            for a in cur[1][1:]:
                stack.append((a, sh))
            continue
        if h == "at" and len(cur) == 3:
            if cur[1] in names and cur[1] not in sh:
                return True
            stack.append((cur[2], sh))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5):
            jv = cur[1][0]
            sub = sh | {jv}
            stack.append((cur[2], sub))
            stack.append((cur[3], sub))
            if len(cur) == 5:
                stack.append((cur[4], sh))
            continue
        if h == "vec-of" and len(cur) == 3:
            iv, bnd = cur[1]
            stack.append((bnd, sh))
            stack.append((cur[2], sh | {iv}))
            continue
        if h in ("let", "let*") and len(cur) >= 3:
            c_sh = sh
            for b in cur[1]:
                stack.append((b[1], c_sh if h == "let*" else sh))
                c_sh = c_sh | {b[0]}
            for e in cur[2:]:
                stack.append((e, c_sh))
            continue
        for e in cur[1:]:
            stack.append((e, sh))
    return False


def _subst_var_preserve(expr: Any, var: str, val: Any) -> Any:
    """Capture-avoiding substitution of `var -> val` preserving `id(...)` on untouched subtrees (iterative)."""
    work: list[tuple[int, Any, Any]] = [(0, expr, None)]
    res: list[Any] = []
    while work:
        tag, node, info = work.pop()
        if tag == 0:
            if node == var:
                res.append(val)
                continue
            if not isinstance(node, list) or not node:
                res.append(node)
                continue
            h = node[0]
            if h == "at" and len(node) == 3:
                work.append((1, node, "at"))
                work.append((0, node[2], None))
                continue
            if h == "vec-of" and len(node) == 3 and isinstance(node[1], list) and node[1][0] == var:
                work.append((1, node, "vec-of-sh"))
                work.append((0, node[1][1], None))
                continue
            if h in ("attend", "attend~") and len(node) >= 2 and node[1] == [var]:
                if len(node) == 5:
                    work.append((1, node, "attend-sh"))
                    work.append((0, node[4], None))
                else:
                    res.append(node)
                continue
            if h == "let" and len(node) >= 3 and isinstance(node[1], list):
                binds = node[1]
                shadowed = any(isinstance(b, list) and b[:1] == [var] for b in binds)
                n_rhs = sum(1 for b in binds if isinstance(b, list) and len(b) == 2)
                work.append((1, node, ("let", shadowed, n_rhs)))
                if not shadowed:
                    for e in reversed(node[2:]):
                        work.append((0, e, None))
                for b in reversed(binds):
                    if isinstance(b, list) and len(b) == 2:
                        work.append((0, b[1], None))
                continue
            if h == "let*" and len(node) >= 3 and isinstance(node[1], list):
                binds = node[1]
                sh_idx: int | None = None
                for idx, b in enumerate(binds):
                    if isinstance(b, list) and len(b) == 2 and b[0] == var:
                        sh_idx = idx
                        break
                active = binds[: sh_idx + 1] if sh_idx is not None else binds
                n_rhs = sum(1 for b in active if isinstance(b, list) and len(b) == 2)
                work.append((1, node, ("let*", sh_idx, n_rhs)))
                if sh_idx is None:
                    for e in reversed(node[2:]):
                        work.append((0, e, None))
                for b in reversed(active):
                    if isinstance(b, list) and len(b) == 2:
                        work.append((0, b[1], None))
                continue
            work.append((1, node, "list"))
            for e in reversed(node):
                work.append((0, e, None))
        else:
            if info == "at":
                nv = res.pop()
                res.append(node if nv is node[2] else [node[0], node[1], nv])
            elif info == "vec-of-sh":
                nb = res.pop()
                res.append(node if nb is node[1][1] else [node[0], [node[1][0], nb], node[2]])
            elif info == "attend-sh":
                nd = res.pop()
                res.append(node if nd is node[4] else [node[0], node[1], node[2], node[3], nd])
            elif info == "list":
                k = len(node)
                ch = res[-k:]
                del res[-k:]
                if all(a is b for a, b in zip(ch, node)):
                    res.append(node)
                else:
                    res.append(ch)
            elif info[0] == "let":
                _, shadowed, n_rhs = info
                n_body = 0 if shadowed else (len(node) - 2)
                n_tot = n_rhs + n_body
                vals = res[-n_tot:] if n_tot else []
                if n_tot:
                    del res[-n_tot:]
                rhs_vals = vals[:n_rhs]
                body_vals = vals[n_rhs:]
                new_binds = []
                ri = 0
                changed = False
                for b in node[1]:
                    if isinstance(b, list) and len(b) == 2:
                        nv = rhs_vals[ri]
                        ri += 1
                        if nv is b[1]:
                            new_binds.append(b)
                        else:
                            changed = True
                            new_binds.append([b[0], nv])
                    else:
                        new_binds.append(b)
                if not shadowed:
                    if any(a is not b for a, b in zip(body_vals, node[2:])):
                        changed = True
                    res.append(node if not changed else [node[0], new_binds, *body_vals])
                else:
                    res.append(node if not changed else [node[0], new_binds, *node[2:]])
            else:  # ("let*", sh_idx, n_rhs)
                _, sh_idx, n_rhs = info
                n_body = (len(node) - 2) if sh_idx is None else 0
                n_tot = n_rhs + n_body
                vals = res[-n_tot:] if n_tot else []
                if n_tot:
                    del res[-n_tot:]
                rhs_vals = vals[:n_rhs]
                body_vals = vals[n_rhs:]
                binds = node[1]
                lim = (sh_idx + 1) if sh_idx is not None else len(binds)
                new_binds = []
                ri = 0
                changed = False
                for idx, b in enumerate(binds):
                    if idx < lim and isinstance(b, list) and len(b) == 2:
                        nv = rhs_vals[ri]
                        ri += 1
                        if nv is b[1]:
                            new_binds.append(b)
                        else:
                            changed = True
                            new_binds.append([b[0], nv])
                    else:
                        new_binds.append(b)
                if sh_idx is None:
                    if any(a is not b for a, b in zip(body_vals, node[2:])):
                        changed = True
                    res.append(node if not changed else [node[0], new_binds, *body_vals])
                else:
                    res.append(node if not changed else [node[0], new_binds, *node[2:]])
    return res[0]


def _has_bare_stream_ref(expr: Any, env_streams: set[str], *, shadowed: frozenset[str] = frozenset()) -> bool:
    """Return True if `expr` accesses a stream value outside `(at ...)` (iterative)."""
    stack: list[tuple[Any, frozenset[str]]] = [(expr, shadowed)]
    while stack:
        cur, sh = stack.pop()
        if isinstance(cur, str):
            if cur in env_streams and cur not in sh:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "at":
            continue
        if h in ("cur-pos", "cur-len", "step-index"):
            return True
        if h == "?":
            for a in cur[1][1:]:
                stack.append((a, sh))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5):
            stack.append((cur[2], sh))
            stack.append((cur[3], sh))
            if len(cur) == 5:
                stack.append((cur[4], sh))
            continue
        if h == "vec-of" and len(cur) == 3:
            iv, bnd = cur[1]
            stack.append((bnd, sh))
            stack.append((cur[2], sh | {iv}))
            continue
        if h in ("let", "let*") and len(cur) >= 3:
            c_sh = sh
            for b in cur[1]:
                stack.append((b[1], c_sh if h == "let*" else sh))
                c_sh = c_sh | {b[0]}
            for e in cur[2:]:
                stack.append((e, c_sh))
            continue
        for e in cur[1:]:
            stack.append((e, sh))
    return False


def _free_vars(expr: Any, *, shadowed: frozenset[str] = frozenset()) -> set[str]:
    """Collect all free variable names referenced in `expr` (iterative)."""
    out: set[str] = set()
    stack: list[tuple[Any, frozenset[str]]] = [(expr, shadowed)]
    while stack:
        e, sh = stack.pop()
        if isinstance(e, str):
            if (
                e not in sh
                and not _is_bool_lit(e)
                and not shrdlu._is_neg_inf(e)
                and not asm.is_str_lit(e)
                and not shrdlu._is_sym(e)
            ):
                out.add(e)
            continue
        if not isinstance(e, list) or not e:
            continue
        h = e[0]
        if h == "?":
            for a in e[1][1:]:
                stack.append((a, sh))
            continue
        if h == "at" and len(e) == 3:
            stack.append((e[2], sh))
            continue
        if h in ("attend", "attend~") and len(e) in (4, 5):
            sub = sh | {e[1][0]}
            stack.append((e[2], sub))
            stack.append((e[3], sub))
            if len(e) == 5:
                stack.append((e[4], sh))
            continue
        if h == "vec-of" and len(e) == 3:
            stack.append((e[1][1], sh))
            stack.append((e[2], sh | {e[1][0]}))
            continue
        if h in ("let", "let*") and len(e) >= 3:
            cur = sh
            for b in e[1]:
                stack.append((b[1], cur if h == "let*" else sh))
                cur = cur | {b[0]}
            for sub in e[2:]:
                stack.append((sub, cur))
            continue
        if h == "cond":
            for cl in e[1:]:
                if cl[0] != "else":
                    stack.append((cl[0], sh))
                stack.append((cl[1], sh))
            continue
        if h == "case":
            stack.append((e[1], sh))
            for cl in e[2:]:
                if cl[0] != "else":
                    stack.append((cl[0], sh))
                stack.append((cl[1], sh))
            continue
        for sub in e[1:]:
            stack.append((sub, sh))
    return out


def _used_inside_at(
    expr: Any,
    var_name: str,
    *,
    inside_at: bool = False,
    shadowed: frozenset[str] = frozenset(),
) -> bool:
    """Return True if `var_name` is referenced inside any `(at ...)` or `(prev ...)` (directly or transitively via `let`/`let*`, iterative)."""
    if var_name in shadowed:
        return False
    stack: list[tuple[Any, bool, frozenset[str]]] = [(expr, inside_at, frozenset({var_name}))]
    while stack:
        cur, in_at, watched = stack.pop()
        if not watched:
            continue
        if isinstance(cur, str):
            if in_at and cur in watched:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "at" and len(cur) == 3:
            stack.append((cur[2], True, watched))
            continue
        if h == "prev" and len(cur) >= 2:
            lag_zero = len(cur) >= 3 and cur[2] == 0
            stack.append((cur[1], in_at if lag_zero else True, watched))
            for a in cur[2:]:
                stack.append((a, in_at, watched))
            continue
        if h == "?":
            for a in cur[1][1:]:
                stack.append((a, in_at, watched))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5):
            sub_w = watched - {cur[1][0]}
            stack.append((cur[2], in_at, sub_w))
            stack.append((cur[3], in_at, sub_w))
            if len(cur) == 5:
                stack.append((cur[4], in_at, watched))
            continue
        if h == "vec-of" and len(cur) == 3:
            iv, bnd = cur[1]
            stack.append((bnd, in_at, watched))
            stack.append((cur[2], in_at, watched - {iv}))
            continue
        if h == "let" and len(cur) >= 3 and isinstance(cur[1], list):
            w_set = set(watched)
            body_w = set(watched)
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2:
                    bn, brhs = b[0], b[1]
                    stack.append((brhs, in_at, watched))
                    if isinstance(bn, str):
                        if _mentions_any(brhs, w_set):
                            body_w.add(bn)
                        else:
                            body_w.discard(bn)
            bw_f = frozenset(body_w)
            for e in cur[2:]:
                stack.append((e, in_at, bw_f))
            continue
        if h == "let*" and len(cur) >= 3 and isinstance(cur[1], list):
            cur_w = set(watched)
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2:
                    bn, brhs = b[0], b[1]
                    snap_w = frozenset(cur_w)
                    stack.append((brhs, in_at, snap_w))
                    if isinstance(bn, str):
                        if _mentions_any(brhs, cur_w):
                            cur_w.add(bn)
                        else:
                            cur_w.discard(bn)
            bw_f = frozenset(cur_w)
            for e in cur[2:]:
                stack.append((e, in_at, bw_f))
            continue
        if h == "cond":
            for cl in cur[1:]:
                if cl[0] != "else":
                    stack.append((cl[0], in_at, watched))
                stack.append((cl[1], in_at, watched))
            continue
        if h == "case":
            stack.append((cur[1], in_at, watched))
            for cl in cur[2:]:
                if cl[0] != "else":
                    stack.append((cl[0], in_at, watched))
                stack.append((cl[1], in_at, watched))
            continue
        for e in cur[1:]:
            stack.append((e, in_at, watched))
    return False


def _is_const_init(expr: Any) -> bool:
    """Return True if `expr` is a pure stream-independent constant safe to evaluate before the loop."""
    _const_ops = (
        "+", "-", "*", "/", "div", "%", "max", "min", "abs", "real", "int",
        "vec", "not", "and", "or", "=", "<>", "<", "<=", ">", ">=", "if",
    )
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if (
            _is_bool_lit(cur)
            or _is_num(cur)
            or shrdlu._is_neg_inf(cur)
            or asm.is_str_lit(cur)
            or shrdlu._is_sym(cur)
            or cur in ("n", "out")
        ):
            continue
        if isinstance(cur, list) and cur and cur[0] in _const_ops:
            stack.extend(cur[1:])
            continue
        return False
    return True


def _has_stream_dependent_init(expr: Any) -> bool:
    """Return True if any `scan`/`scan~`/`latch`/`scan-group` has an `init` that depends on streams/locals."""
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            continue
        if h in ("scan", "scan~", "latch", "scan-group") and len(cur) == 4:
            if not _is_const_init(cur[3]):
                return True
        stack.extend(cur[1:])
    return False


def _has_branch_local_stateful(expr: Any, *, in_branch: bool = False) -> bool:
    """Return True if a `cond`/`case`/`if` branch has a `let`/`let*` wrapping a stateful scan or history op."""
    stack: list[tuple[Any, bool]] = [(expr, in_branch)]
    stateful = _SCAN_FORMS | frozenset({"prev", "window", "ngram?"})
    while stack:
        cur, in_br = stack.pop()
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            continue
        if h == "if" and len(cur) == 4:
            stack.append((cur[1], in_br))
            stack.append((cur[2], True))
            stack.append((cur[3], True))
            continue
        if h == "cond":
            for cl in cur[1:]:
                if cl[0] != "else":
                    stack.append((cl[0], True))
                stack.append((cl[1], True))
            continue
        if h == "case":
            stack.append((cur[1], in_br))
            for cl in cur[2:]:
                if cl[0] != "else":
                    stack.append((cl[0], True))
                stack.append((cl[1], True))
            continue
        if in_br and h in ("let", "let*") and len(cur) >= 3:
            if _has_any_form(cur, stateful):
                return True
        for e in cur[1:]:
            stack.append((e, in_br))
    return False


class _TypeInferer:
    """Infer `_VType` (including nullability and sparse tokenizer-vec flag) over unexpanded v4 AST."""

    def __init__(self, prog: shrdlu.Program, *, vocab_size: int | None = None, force_dense: bool = False) -> None:
        self.prog = prog
        self.eff_vocab = vocab_size if vocab_size is not None else prog.vocab
        self.use_sparse_out = (prog.tokenizer is not None) and (prog.out is None) and (not force_dense)
        self.eff_out = prog.out if prog.out is not None else (self.eff_vocab if not self.use_sparse_out else None)
        self.base_env: dict[str, _VType] = {"n": _vt_int(None, domain_py="(n + 1)")}
        # Do NOT put `"n": prog.n` in `base_sints`: `n` is runtime `len(tokens) <= prog.n`.
        self.base_sints: dict[str, int] = {}
        if self.eff_out is not None:
            self.base_env["out"] = _vt_int(self.eff_out + 1)
            self.base_sints["out"] = self.eff_out
        elif self.use_sparse_out:
            self.base_env["out"] = _vt_int(
                self.eff_vocab + 1 if self.eff_vocab is not None else None,
                domain_py="(out + 1)",
            )
        if prog.vocab is not None or prog.tokenizer is not None:
            self.base_env["in"] = _vt_int(self.eff_vocab)
        else:
            self.base_env["x"] = _VT_REAL
        if prog.ape:
            self.base_env["pos"] = _vt_int(prog.n)
        self.dec_classes: dict[str, str] = {"n": "real", "out": "real", "in": "real", "x": "real", "pos": "real"}
        self.const_sints: dict[str, int] = {}
        self.sints_py: dict[str, str] = {"n": "n"}
        if self.eff_out is not None:
            self.sints_py["out"] = str(self.eff_out)

    def record_binding(
        self,
        name: str,
        rhs: Any,
        vt: _VType,
        *,
        env: dict[str, _VType] | None = None,
        sints: dict[str, int] | None = None,
    ) -> None:
        """Record binding decay class, pure-const int, and `n`-derived static int expr metadata."""
        self.dec_classes[name] = _classify_scan_dict_decay(
            rhs,
            vt.kind,
            lambda e: _eval_pure_const_int(e, self.const_sints),
            var_classes=self.dec_classes,
        )
        ci = _eval_pure_const_int(rhs, self.const_sints) if vt.kind == "int" else None
        if ci is not None:
            self.const_sints[name] = ci
        else:
            self.const_sints.pop(name, None)
        spy = (
            self.static_int_py(rhs, self.base_env if env is None else env, self.base_sints if sints is None else sints)
            if vt.kind in ("int", "bool")
            else None
        )
        if spy is not None:
            self.sints_py[name] = spy
        else:
            self.sints_py.pop(name, None)

    def save_decay_state(self) -> tuple[dict[str, str], dict[str, int], dict[str, str]]:
        return dict(self.dec_classes), dict(self.const_sints), dict(self.sints_py)

    def restore_decay_state(self, saved: tuple[dict[str, str], dict[str, int], dict[str, str]]) -> None:
        self.dec_classes, self.const_sints, self.sints_py = saved

    def record_let_bindings(
        self,
        binds: list[Any],
        vts: list[_VType],
        *,
        env: dict[str, _VType] | None = None,
        sints: dict[str, int] | None = None,
    ) -> None:
        """Record parallel `let` bindings using outer decay classes, pure constants, and `n`-derived exprs."""
        outer_d = dict(self.dec_classes)
        outer_c = dict(self.const_sints)
        outer_spy = dict(self.sints_py)
        e_eff = self.base_env if env is None else env
        s_eff = self.base_sints if sints is None else sints
        for b, vt in zip(binds, vts):
            nm, rhs = b[0], b[1]
            self.dec_classes[nm] = _classify_scan_dict_decay(
                rhs,
                vt.kind,
                lambda e, _oc=outer_c: _eval_pure_const_int(e, _oc),
                var_classes=outer_d,
            )
            ci = _eval_pure_const_int(rhs, outer_c) if vt.kind == "int" else None
            if ci is not None:
                self.const_sints[nm] = ci
            else:
                self.const_sints.pop(nm, None)
            spy = self.static_int_py(rhs, e_eff, s_eff, sints_py=outer_spy) if vt.kind in ("int", "bool") else None
            if spy is not None:
                self.sints_py[nm] = spy
            else:
                self.sints_py.pop(nm, None)

    def static_int(self, expr: Any, env: dict[str, _VType], sints: dict[str, int]) -> int | None:
        if _is_int_lit(expr):
            return int(expr)
        if isinstance(expr, str) and expr in sints:
            return sints[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                tot = 0
                stack_s: list[Any] = [expr[2], expr[1]]
                while stack_s:
                    cur = stack_s.pop()
                    if isinstance(cur, list) and len(cur) == 3 and cur[0] == "+":
                        stack_s.append(cur[2])
                        stack_s.append(cur[1])
                    else:
                        v = self.static_int(cur, env, sints)
                        if v is None:
                            return None
                        tot += v
                return tot
            if h == "-" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else a - b
            if h == "-" and len(expr) == 2:
                a = self.static_int(expr[1], env, sints)
                return None if a is None else -a
            if h == "*" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else a * b
            if h == "div" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None or b == 0 else a // b
            if h == "%" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None or b == 0 else a % b
            if h == "max" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else max(a, b)
            if h == "min" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else min(a, b)
            if h == "len" and len(expr) == 2:
                vt = self.infer(expr[1], env, sints)
                return vt.length if vt.kind == "vec" else None
            if h == "domain" and len(expr) == 2:
                st = self.infer(expr[1], env, sints)
                return st.domain if st.kind == "int" else None
        return None

    def static_int_py(
        self,
        expr: Any,
        env: dict[str, _VType],
        sints: dict[str, int],
        *,
        sints_py: dict[str, str] | None = None,
    ) -> str | None:
        """Return a Python expression for a compile-time or `n`-dependent integer bound/domain."""
        cur_spy = self.sints_py if sints_py is None else sints_py
        si = self.static_int(expr, env, sints)
        if si is not None:
            return str(si)
        if isinstance(expr, str):
            if expr in cur_spy:
                return cur_spy[expr]
            if expr == "n":
                return "n"
            return None
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h in ("+", "-", "*", "%") and len(expr) == 3:
                a = self.static_int_py(expr[1], env, sints, sints_py=cur_spy)
                b = self.static_int_py(expr[2], env, sints, sints_py=cur_spy)
                if a is not None and b is not None:
                    return f"({a} {h} {b})"
            if h == "-" and len(expr) == 2:
                a = self.static_int_py(expr[1], env, sints, sints_py=cur_spy)
                if a is not None:
                    return f"(-{a})"
            if h == "div" and len(expr) == 3:
                a = self.static_int_py(expr[1], env, sints, sints_py=cur_spy)
                b = self.static_int_py(expr[2], env, sints, sints_py=cur_spy)
                if a is not None and b is not None:
                    return f"({a} // {b})"
            if h in ("max", "min") and len(expr) == 3:
                a = self.static_int_py(expr[1], env, sints, sints_py=cur_spy)
                b = self.static_int_py(expr[2], env, sints, sints_py=cur_spy)
                if a is not None and b is not None:
                    return f"{h}({a}, {b})"
            if h == "len" and len(expr) == 2:
                vt = self.infer(expr[1], env, sints, sints_py=cur_spy)
                if vt.kind == "vec":
                    if vt.sparse:
                        return str(self.eff_vocab) if self.eff_vocab is not None else "globals().get('_VOCAB_SIZE', 0)"
                    return str(vt.length) if vt.length is not None else vt.length_py
            if h == "domain" and len(expr) == 2:
                st = self.infer(expr[1], env, sints, sints_py=cur_spy)
                if st.kind == "int":
                    return str(st.domain) if st.domain is not None else st.domain_py
        return None

    def default_type_for(self, t: _VType) -> _VType:
        if t.kind == "int":
            return _vt_int(t.domain, nullable=True, domain_py=t.domain_py)
        if t.kind == "bool":
            return _VT_BOOL
        if t.kind == "vec":
            if t.sparse:
                return _vt_vec(None, "real", sparse=True)
            return _vt_vec(t.length, t.elem or "real", nullable=(t.elem == "int"), length_py=t.length_py)
        return _VT_REAL

    def infer(
        self,
        expr: Any,
        env: dict[str, _VType],
        sints: dict[str, int],
        *,
        dec_classes: dict[str, str] | None = None,
        const_sints: dict[str, int] | None = None,
        sints_py: dict[str, str] | None = None,
    ) -> _VType:
        cur_dec = self.dec_classes if dec_classes is None else dec_classes
        cur_const = self.const_sints if const_sints is None else const_sints
        cur_spy = self.sints_py if sints_py is None else sints_py

        def rec(
            sub: Any,
            e: dict[str, _VType] = env,
            s: dict[str, int] = sints,
            d: dict[str, str] = cur_dec,
            c: dict[str, int] = cur_const,
            sp: dict[str, str] = cur_spy,
        ) -> _VType:
            return self.infer(sub, e, s, dec_classes=d, const_sints=c, sints_py=sp)

        if _is_bool_lit(expr):
            return _VT_BOOL
        if shrdlu._is_neg_inf(expr):
            return _VT_REAL
        if isinstance(expr, int) and not isinstance(expr, bool):
            return _vt_int()
        if isinstance(expr, float):
            return _VT_REAL
        if asm.is_str_lit(expr):
            return _vt_int(self.eff_vocab)
        if shrdlu._is_sym(expr):
            if expr == "'none":
                return _vt_int(nullable=True)
            return _vt_int(self.eff_out)
        if isinstance(expr, str):
            return env.get(expr, _VT_REAL)
        if not isinstance(expr, list) or not expr:
            return _VT_REAL

        h = expr[0]
        if h == "define" and len(expr) == 3:
            vt = rec(expr[2])
            env[expr[1]] = vt
            cur_dec[expr[1]] = _classify_scan_dict_decay(
                expr[2],
                vt.kind,
                lambda e: _eval_pure_const_int(e, cur_const),
                var_classes=cur_dec,
            )
            ci = _eval_pure_const_int(expr[2], cur_const) if vt.kind == "int" else None
            if ci is not None:
                cur_const[expr[1]] = ci
            else:
                cur_const.pop(expr[1], None)
            si = self.static_int(expr[2], env, sints)
            if si is not None:
                sints[expr[1]] = si
            else:
                sints.pop(expr[1], None)
            spy = self.static_int_py(expr[2], env, sints, sints_py=cur_spy) if vt.kind in ("int", "bool") else None
            if spy is not None:
                cur_spy[expr[1]] = spy
            else:
                cur_spy.pop(expr[1], None)
            return vt

        if h in ("let", "let*") and len(expr) >= 3:
            loc_env = dict(env)
            loc_s = dict(sints)
            loc_d = dict(cur_dec)
            loc_c = dict(cur_const)
            loc_sp = dict(cur_spy)
            if h == "let":
                vals = [rec(b[1]) for b in expr[1]]
                for b, vt in zip(expr[1], vals):
                    loc_env[b[0]] = vt
                    loc_d[b[0]] = _classify_scan_dict_decay(
                        b[1],
                        vt.kind,
                        lambda e: _eval_pure_const_int(e, cur_const),
                        var_classes=cur_dec,
                    )
                    ci = _eval_pure_const_int(b[1], cur_const) if vt.kind == "int" else None
                    if ci is not None:
                        loc_c[b[0]] = ci
                    else:
                        loc_c.pop(b[0], None)
                    si = self.static_int(b[1], env, sints)
                    if si is not None:
                        loc_s[b[0]] = si
                    else:
                        loc_s.pop(b[0], None)
                    spy = self.static_int_py(b[1], env, sints, sints_py=cur_spy) if vt.kind in ("int", "bool") else None
                    if spy is not None:
                        loc_sp[b[0]] = spy
                    else:
                        loc_sp.pop(b[0], None)
            else:
                for b in expr[1]:
                    vt = rec(b[1], loc_env, loc_s, loc_d, loc_c, loc_sp)
                    loc_env[b[0]] = vt
                    loc_d[b[0]] = _classify_scan_dict_decay(
                        b[1],
                        vt.kind,
                        lambda e: _eval_pure_const_int(e, loc_c),
                        var_classes=loc_d,
                    )
                    ci = _eval_pure_const_int(b[1], loc_c) if vt.kind == "int" else None
                    if ci is not None:
                        loc_c[b[0]] = ci
                    else:
                        loc_c.pop(b[0], None)
                    si = self.static_int(b[1], loc_env, loc_s)
                    if si is not None:
                        loc_s[b[0]] = si
                    else:
                        loc_s.pop(b[0], None)
                    spy = self.static_int_py(b[1], loc_env, loc_s, sints_py=loc_sp) if vt.kind in ("int", "bool") else None
                    if spy is not None:
                        loc_sp[b[0]] = spy
                    else:
                        loc_sp.pop(b[0], None)
            res = _VT_REAL
            for e in expr[2:]:
                res = rec(e, loc_env, loc_s, loc_d, loc_c, loc_sp)
            return res

        if h == "?" and len(expr) == 3:
            tp = expr[2][1]
            if tp == "real":
                return _VT_REAL
            if tp == "bool":
                return _VT_BOOL
            if tp == "dict":
                return _vt_dict(False, _VT_REAL)
            if tp == "int":
                return _vt_int(nullable=True)
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "int":
                dom = self.static_int(tp[1], env, sints)
                dom_py = None if dom is not None else self.static_int_py(tp[1], env, sints)
                return _vt_int(dom, nullable=True, domain_py=dom_py)
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "vec":
                if tp[1] == "out" and self.use_sparse_out:
                    return _vt_vec(None, "real", sparse=True)
                ln = self.static_int(tp[1], env, sints)
                lp = None if ln is not None else self.static_int_py(tp[1], env, sints)
                return _vt_vec(ln, "real", length_py=lp)
            return _VT_REAL

        if h in ("len", "domain", "cur-pos", "cur-len", "step-index"):
            dom = self.prog.n if h in ("cur-pos", "step-index") else None
            return _vt_int(dom)

        if h == "real":
            xt = rec(expr[1])
            if xt.kind == "vec":
                return _vt_vec(xt.length, "real", nullable=xt.nullable, sparse=xt.sparse, length_py=xt.length_py)
            return _VType("real", nullable=xt.nullable)

        if h == "int":
            xt = rec(expr[1])
            return _vt_int(xt.domain, nullable=xt.nullable, domain_py=xt.domain_py)

        if h == "at":
            return rec(expr[2])

        if h == "prev":
            xt = rec(expr[1])
            k = self.static_int(expr[2], env, sints) if len(expr) >= 3 else 1
            if k == 0:
                return xt
            if len(expr) == 4:
                pt = rec(expr[3])
                return _VType(
                    xt.kind, domain=xt.domain, length=xt.length, elem=xt.elem,
                    nullable=xt.nullable or pt.nullable, sparse=xt.sparse,
                    length_py=xt.length_py, domain_py=xt.domain_py,
                )
            dt = self.default_type_for(xt)
            return _VType(
                xt.kind, domain=xt.domain, length=xt.length, elem=xt.elem,
                nullable=xt.nullable or dt.nullable, sparse=xt.sparse,
                length_py=xt.length_py, domain_py=xt.domain_py,
            )

        if h == "window":
            k = self.static_int(expr[1], env, sints)
            kp = None if k is not None else self.static_int_py(expr[1], env, sints, sints_py=cur_spy)
            xt = rec(expr[2])
            return _vt_vec(
                k,
                xt.kind if xt.kind in ("real", "bool", "int") else "real",
                nullable=(xt.kind == "int"),
                length_py=kp,
            )

        if h in ("ngram?", "prefix-any?", "prefix-parity", "exists?", "in?", "between?", "none?", "paired?", "not", "and", "or", "=", "<>", "<", "<=", ">", ">="):
            return _VT_BOOL

        if h in ("=~", "<~", "frac"):
            return _VT_REAL

        if h == "dot":
            ut = rec(expr[1])
            vt = rec(expr[2])
            if ut.elem == "real" or vt.elem == "real" or ut.sparse or vt.sparse:
                return _VT_REAL
            return _vt_int(nullable=ut.nullable or vt.nullable)

        if h in ("prefix-count", "since", "count", "count-of", "rank", "bin"):
            return _vt_int()

        if h == "prefix-sum":
            vt = rec(expr[1])
            if vt.kind == "vec":
                return _vt_vec(vt.length, "real" if vt.elem == "real" else "int", sparse=vt.sparse, length_py=vt.length_py)
            return _vt_int() if vt.kind in ("int", "bool") else _VT_REAL

        if h in ("scan", "scan~"):
            dt = rec(expr[1])
            vt = rec(expr[2])
            it = rec(expr[3]) if len(expr) == 4 else None
            if h == "scan~":
                return _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dt.kind,
                lambda e: _eval_pure_const_int(e, cur_const),
                var_classes=cur_dec,
            )
            dec_is_unit_int = (dt.kind in ("int", "bool")) and (dec_cls != "real")
            if vt.kind == "vec":
                init_is_int = it is None or (
                    it.kind in ("int", "bool") or (it.kind == "vec" and it.elem in ("int", "bool"))
                )
                is_int_vec = dec_is_unit_int and (vt.elem in ("int", "bool")) and init_is_int
                return _vt_vec(
                    vt.length,
                    "int" if is_int_vec else "real",
                    sparse=vt.sparse,
                    length_py=vt.length_py,
                )
            init_ok = it is None or it.kind in ("int", "bool")
            return _vt_int() if (dec_is_unit_int and vt.kind in ("int", "bool") and init_ok) else _VT_REAL

        if h in ("ema", "latch~"):
            vt = rec(expr[2])
            return _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL

        if h == "latch":
            vt = rec(expr[2])
            it = rec(expr[3]) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or it.nullable)),
                sparse=vt.sparse, length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h in ("scan-dict", "scan-dict~"):
            dt = rec(expr[1])
            kt = rec(expr[2])
            vt = rec(expr[3])
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dt.kind,
                lambda e: _eval_pure_const_int(e, cur_const),
                var_classes=cur_dec,
            )
            use_real = (h == "scan-dict~") or (mode == "flip") or vt.is_real_like() or (dec_cls == "real")
            promote_bool_to_int = (not use_real) and (mode == "add" or dec_cls == "unit_signed")
            if use_real:
                out_vt = (
                    _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py)
                    if vt.kind == "vec"
                    else _VT_REAL
                )
            elif promote_bool_to_int:
                if vt.kind == "vec":
                    out_vt = _vt_vec(
                        vt.length,
                        "int" if vt.elem == "bool" else (vt.elem or "int"),
                        nullable=vt.nullable,
                        sparse=vt.sparse,
                        length_py=vt.length_py,
                    )
                elif vt.kind == "bool":
                    out_vt = _vt_int(None, nullable=False)
                else:
                    out_vt = _vt_int(
                        None if mode == "add" else vt.domain,
                        nullable=vt.nullable,
                        domain_py=None if mode == "add" else vt.domain_py,
                    )
            else:
                out_vt = vt
            return _vt_dict(kt.kind == "vec", out_vt, mode)

        if h == "dict-lookup":
            vt = rec(expr[2])
            dt = rec(expr[4]) if len(expr) == 5 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or dt.nullable)), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h == "scan-group":
            grp = expr[1]
            if grp == "s3-mul":
                return _vt_int(6)
            if grp == "d4-mul":
                return _vt_int(8)
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                p_mod = self.static_int(grp[1], env, sints)
                p_py = None if p_mod is not None else self.static_int_py(grp[1], env, sints, sints_py=cur_spy)
                return _vt_int(p_mod, domain_py=p_py)
            return _vt_int()

        if h in ("attend", "attend~"):
            vt = rec(expr[3])
            dt = rec(expr[4]) if len(expr) == 5 else self.default_type_for(vt)
            if h == "attend~":
                return _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or dt.nullable)), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h in ("mean", "sum"):
            vt = rec(expr[1])
            if vt.kind == "vec":
                return _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py)
            return _VT_REAL

        if h == "gather":
            vt = rec(expr[1])
            if len(expr) == 3 and (
                expr[2] == ["cur-pos"]
                or (
                    self.prog.ape
                    and expr[2] == "pos"
                    and "pos" not in sints
                    and env.get("pos") == _vt_int(self.prog.n)
                )
                or ((not self.prog.ape) and expr[2] == ["-", ["scan", 1, 1], 1])
            ):
                return vt
            dt = rec(expr[3]) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or dt.nullable)), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h in ("lookup", "lookup-last"):
            vt = rec(expr[2])
            dt = rec(expr[4]) if len(expr) == 5 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or dt.nullable)), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h == "argmax-of":
            vt = rec(expr[2])
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or (vt.kind == "int") or (vt.kind == "vec" and vt.elem == "int"),
                sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h == "max-of":
            vt = rec(expr[1])
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or (vt.kind == "int"), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h in ("kth-largest", "window-argmax"):
            return _vt_int(self.prog.n, nullable=True)

        if h == "prev-same":
            vt = rec(expr[2])
            dt = rec(expr[3]) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=(False if vt.is_real_like() else (vt.nullable or dt.nullable)), sparse=vt.sparse,
                length_py=vt.length_py, domain_py=vt.domain_py,
            )

        if h == "ptr-hop":
            pt = rec(expr[2])
            k = self.static_int(expr[1], env, sints)
            if k == 0:
                return pt
            return _VType(pt.kind, domain=pt.domain, nullable=True, domain_py=pt.domain_py)

        if h in ("hist", "cdf"):
            st = rec(expr[1])
            if h == "hist" and self.use_sparse_out and (
                (self.eff_vocab is not None and st.domain == self.eff_vocab)
                or (self.eff_vocab is None and st.domain is None and st.domain_py is None)
            ):
                return _vt_vec(None, "real", sparse=True)
            return _vt_vec(st.domain, "real", length_py=st.domain_py)

        if h == "mode":
            st = rec(expr[1])
            return _vt_int(st.domain, domain_py=st.domain_py)

        if h == "one-hot":
            if len(expr) == 2 or expr[2] == "out":
                if self.use_sparse_out:
                    return _vt_vec(None, "real", sparse=True)
                return _vt_vec(self.eff_out, "real")
            c_len = self.static_int(expr[2], env, sints)
            lp = None if c_len is not None else self.static_int_py(expr[2], env, sints, sints_py=cur_spy)
            return _vt_vec(c_len, "real", length_py=lp)

        if h == "vote":
            wn = len(expr) == 4 and rec(expr[3]).nullable
            if self.use_sparse_out:
                return _vt_vec(None, "real", nullable=wn, sparse=True)
            return _vt_vec(self.eff_out, "real", nullable=wn)

        if h == "cumsum":
            vt = rec(expr[1])
            el = "real" if vt.elem == "real" else "int"
            return _vt_vec(vt.length, el, nullable=vt.nullable, length_py=vt.length_py)

        if h == "vec":
            if len(expr) == 1:
                return _vt_vec(0, "real")
            ets = [rec(e) for e in expr[1:]]
            kinds = {e.kind for e in ets}
            el = "real" if "real" in kinds else ("int" if "int" in kinds else "bool")
            return _vt_vec(len(expr) - 1, el, nullable=(False if el == "real" else any(e.nullable for e in ets)))

        if h == "vec-of":
            iv, bnd = expr[1]
            b_in = expr[2]
            is_zero_body = (_is_num(b_in) and float(b_in) == 0.0) or b_in in (["real", 0], ["real", 0.0])
            if bnd == "out" and self.use_sparse_out and is_zero_body:
                return _vt_vec(None, "real", sparse=True)
            c_val = self.static_int(bnd, env, sints)
            lp = None if c_val is not None else self.static_int_py(bnd, env, sints)
            if c_val is None and lp is None and bnd == "out" and self.use_sparse_out:
                lp = str(self.eff_vocab) if self.eff_vocab is not None else "globals().get('_VOCAB_SIZE', 0)"
            loc_e = dict(env)
            loc_e[iv] = _vt_int(c_val, domain_py=lp)
            loc_s = dict(sints)
            loc_s.pop(iv, None)
            loc_d = dict(cur_dec)
            loc_d[iv] = "real"
            loc_c = dict(cur_const)
            loc_c.pop(iv, None)
            bt = rec(expr[2], loc_e, loc_s, loc_d, loc_c)
            el = bt.kind if bt.kind in ("real", "bool", "int") else "real"
            return _vt_vec(
                c_val,
                el,
                nullable=(False if el == "real" else bt.nullable),
                length_py=lp,
            )

        if h == "ref":
            ct = rec(expr[1])
            kt = rec(expr[2])
            if ct.kind == "vec":
                return _VType(ct.elem or "real", nullable=ct.nullable or kt.nullable)
            if ct.kind == "dict":
                vt = ct.dict_val or _VT_REAL
                if ct.dict_mode in ("add", "flip"):
                    if ct.dict_mode == "add" and vt.kind == "int":
                        return _vt_int(nullable=vt.nullable)
                    if ct.dict_mode == "add" and vt.kind == "vec" and vt.elem == "int":
                        return _vt_vec(
                            vt.length, "int", nullable=vt.nullable, sparse=vt.sparse, length_py=vt.length_py
                        )
                    if vt.kind == "vec":
                        return _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py)
                    return _VT_REAL
                dt = rec(expr[3]) if len(expr) == 4 else self.default_type_for(vt)
                return _VType(
                    vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                    nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
                    length_py=vt.length_py, domain_py=vt.domain_py,
                )
            return _VT_REAL

        if h in ("argmax", "argmin"):
            vt = rec(expr[1])
            return _vt_int(vt.length, nullable=vt.sparse, domain_py=vt.length_py)

        if h in ("+", "*", "max", "min"):
            if len(expr) == 2:
                vt = rec(expr[1])
                if vt.elem == "real":
                    return _VT_REAL
                return _vt_int(nullable=vt.nullable)
            if h == "+" and (
                (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "+")
                or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == "+")
            ):
                terms = _flatten_add_terms(expr)
                acc_t = rec(terms[0])
                for tm in terms[1:]:
                    acc_t = self._bin_arith_type(acc_t, rec(tm))
                return acc_t
            a = rec(expr[1])
            b = rec(expr[2])
            return self._bin_arith_type(a, b)

        if h == "-":
            if len(expr) == 2:
                a = rec(expr[1])
                if a.kind == "vec":
                    return _vt_vec(
                        a.length, "real" if a.elem == "real" else "int",
                        nullable=a.nullable, sparse=a.sparse, length_py=a.length_py,
                    )
                return _VType("real" if a.kind == "real" else "int", nullable=a.nullable)
            return self._bin_arith_type(rec(expr[1]), rec(expr[2]))

        if h == "/":
            a = rec(expr[1])
            b = rec(expr[2])
            if a.kind == "vec":
                return _vt_vec(a.length, "real", nullable=a.nullable or b.nullable, sparse=a.sparse, length_py=a.length_py)
            if b.kind == "vec":
                return _vt_vec(b.length, "real", nullable=a.nullable or b.nullable, sparse=b.sparse, length_py=b.length_py)
            return _VType("real", nullable=a.nullable or b.nullable)

        if h in ("div", "%"):
            a = rec(expr[1])
            if h == "%":
                p = self.static_int(expr[2], env, sints)
                p_py = None if p is not None else self.static_int_py(expr[2], env, sints)
                return _vt_int(p, nullable=a.nullable, domain_py=p_py)
            return _vt_int(None, nullable=a.nullable)

        if h == "abs":
            a = rec(expr[1])
            if a.kind == "vec":
                return _vt_vec(
                    a.length,
                    "real" if a.elem == "real" else "int",
                    nullable=a.nullable,
                    sparse=a.sparse,
                    length_py=a.length_py,
                )
            return _VType(
                "real" if a.kind == "real" else "int",
                nullable=a.nullable,
            )

        if h == "if":
            branch_ts: list[_VType] = []
            cur_if: Any = expr
            while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                branch_ts.append(rec(cur_if[2]))
                cur_if = cur_if[3]
            branch_ts.append(rec(cur_if))
            return self._merge_branch_types(branch_ts)

        if h == "if~":
            at = rec(expr[2])
            bt = rec(expr[3])
            if at.kind == "vec":
                return _vt_vec(at.length, "real", sparse=at.sparse or bt.sparse, length_py=at.length_py or bt.length_py)
            return _VT_REAL

        if h == "cond":
            return self._merge_branch_types([rec(cl[1]) for cl in expr[1:]])

        if h == "case":
            return self._merge_branch_types([rec(cl[1]) for cl in expr[2:]])

        return _VT_REAL

    def _bin_arith_type(self, a: _VType, b: _VType) -> _VType:
        if a.kind == "vec" and b.kind == "vec":
            el = "real" if "real" in (a.elem, b.elem) else "int"
            return _vt_vec(
                a.length or b.length,
                el,
                nullable=a.nullable or b.nullable,
                sparse=a.sparse or b.sparse,
                length_py=a.length_py or b.length_py,
            )
        if a.kind == "vec":
            el = "real" if (a.elem == "real" or b.kind == "real") else "int"
            return _vt_vec(a.length, el, nullable=a.nullable or b.nullable, sparse=a.sparse, length_py=a.length_py)
        if b.kind == "vec":
            el = "real" if (b.elem == "real" or a.kind == "real") else "int"
            return _vt_vec(b.length, el, nullable=a.nullable or b.nullable, sparse=b.sparse, length_py=b.length_py)
        if a.kind == "real" or b.kind == "real":
            return _VType("real", nullable=a.nullable or b.nullable)
        return _vt_int(nullable=a.nullable or b.nullable)

    def _merge_branch_types(self, ts: list[_VType]) -> _VType:
        if ts and all(t.kind == "dict" for t in ts):
            val_t = self._merge_branch_types([t.dict_val or _VT_REAL for t in ts])
            # If branches have differing value kinds and any 'overwrite branch has a nullable miss default
            # (e.g. `int` dict mixed with `real`/`bool` dict), mark merged `dict_val` nullable.
            if (
                not val_t.nullable
                and any(
                    t.dict_mode == "overwrite"
                    and t.dict_val is not None
                    and self.default_type_for(t.dict_val).nullable
                    for t in ts
                )
            ):
                val_t = replace(val_t, nullable=True)
            modes = {t.dict_mode for t in ts}
            eff_mode = next(iter(modes)) if len(modes) == 1 else "mixed"
            return _vt_dict(any(t.dict_key_is_vec for t in ts), val_t, eff_mode)
        if any(t.kind == "vec" for t in ts):
            ln = next((t.length for t in ts if t.length is not None), None)
            lp = next((t.length_py for t in ts if t.length_py is not None), None)
            el = (
                "real"
                if any(t.elem == "real" for t in ts)
                else ("int" if any(t.elem == "int" for t in ts) else next((t.elem for t in ts if t.elem), "real"))
            )
            return _vt_vec(ln, el, nullable=any(t.nullable for t in ts), sparse=any(t.sparse for t in ts), length_py=lp)
        if all(t.kind == "bool" for t in ts):
            return _VT_BOOL
        if any(t.kind == "real" for t in ts):
            return _VType("real", nullable=any(t.nullable for t in ts))
        doms = [t.domain for t in ts if t.domain is not None]
        if doms and len(doms) == len(ts):
            return _vt_int(max(doms), nullable=any(t.nullable for t in ts))
        d_pys = [str(t.domain) if t.domain is not None else t.domain_py for t in ts]
        if d_pys and all(dp is not None for dp in d_pys):
            uniq = list(dict.fromkeys(d_pys))
            dp = uniq[0] if len(uniq) == 1 else f"max({', '.join(uniq)})"
            return _vt_int(None, nullable=any(t.nullable for t in ts), domain_py=dp)
        return _vt_int(max(doms) if doms else None, nullable=any(t.nullable for t in ts))


# --- Runtime helper library snippets (emitted on demand only!) -----------------------------------

_HELPER_DEFS: dict[str, str] = {
    "s3_mul": (
        "_S3_TABLE = (\n"
        "    (0, 1, 2, 3, 4, 5),\n"
        "    (1, 2, 0, 4, 5, 3),\n"
        "    (2, 0, 1, 5, 3, 4),\n"
        "    (3, 5, 4, 0, 2, 1),\n"
        "    (4, 3, 5, 1, 0, 2),\n"
        "    (5, 4, 3, 2, 1, 0),\n"
        ")\n\n"
        "def s3_mul(a: int, b: int) -> int:\n"
        "    return _S3_TABLE[a % 6][b % 6]"
    ),
    "d4_mul": (
        "def d4_mul(a: int, b: int) -> int:\n"
        "    ra, fa = (a % 8) % 4, (a % 8) // 4\n"
        "    rb, fb = (b % 8) % 4, (b % 8) // 4\n"
        "    if fb == 0:\n"
        "        return fa * 4 + (ra + rb) % 4\n"
        "    return (1 - fa) * 4 + (rb - ra) % 4"
    ),
    "opaque_hole": (
        "def opaque_hole(*, inputs=(), out_type='real'):\n"
        "    if out_type == 'bool':\n"
        "        return False\n"
        "    if out_type == 'int':\n"
        "        return None\n"
        "    if out_type == 'vec_out':\n"
        "        return {}\n"
        "    if isinstance(out_type, tuple) and out_type[0] == 'vec':\n"
        "        return [0.0] * out_type[1]\n"
        "    return 0.0"
    ),
    "_svec_to_dense": (
        "def _svec_to_dense(d, vocab_size=None):\n"
        "    if not isinstance(d, dict):\n"
        "        return d\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    enc = globals().get('_ENCODE_TOKEN')\n"
        "    if vocab_size is None:\n"
        "        max_i = -1\n"
        "        for k in d:\n"
        "            ki = enc(k) if (enc is not None and isinstance(k, str)) else k\n"
        "            if isinstance(ki, int) and not isinstance(ki, bool) and ki > max_i:\n"
        "                max_i = ki\n"
        "        vocab_size = max_i + 1\n"
        "    out = [0.0] * vocab_size\n"
        "    for k, v in d.items():\n"
        "        ki = enc(k) if (enc is not None and isinstance(k, str)) else k\n"
        "        if isinstance(ki, int) and not isinstance(ki, bool) and 0 <= ki < vocab_size:\n"
        "            out[ki] = v\n"
        "    return out"
    ),
    "_eq": (
        "def _eq(a, b) -> bool:\n"
        "    if a is None or b is None:\n"
        "        return a is None and b is None\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        enc = globals().get('_ENCODE_TOKEN')\n"
        "        na = {(enc(k) if (enc is not None and isinstance(k, str)) else k): v for k, v in a.items()}\n"
        "        nb = {(enc(k) if (enc is not None and isinstance(k, str)) else k): v for k, v in b.items()}\n"
        "        for k in set(na) | set(nb):\n"
        "            va = na.get(k, 0.0)\n"
        "            vb = nb.get(k, 0.0)\n"
        "            if not math.isclose(0.0 if va is None else float(va), 0.0 if vb is None else float(vb), rel_tol=1e-6, abs_tol=1e-7):\n"
        "                return False\n"
        "        return True\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        a = _svec_to_dense(a, len(b))\n"
        "    elif isinstance(a, list) and isinstance(b, dict):\n"
        "        b = _svec_to_dense(b, len(a))\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, float) or isinstance(b, float):\n"
        "        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7)\n"
        "    return a == b"
    ),
    "_svec_eq": (
        "def _svec_eq(a, b) -> bool:\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        enc = globals().get('_ENCODE_TOKEN')\n"
        "        na = {(enc(k) if (enc is not None and isinstance(k, str)) else k): v for k, v in a.items()}\n"
        "        nb = {(enc(k) if (enc is not None and isinstance(k, str)) else k): v for k, v in b.items()}\n"
        "        for k in set(na) | set(nb):\n"
        "            va = na.get(k, 0.0)\n"
        "            vb = nb.get(k, 0.0)\n"
        "            if not math.isclose(0.0 if va is None else float(va), 0.0 if vb is None else float(vb), rel_tol=1e-6, abs_tol=1e-7):\n"
        "                return False\n"
        "        return True\n"
        "    return _eq(a, b)"
    ),
    "_svec_ref": (
        "def _svec_ref(d, idx):\n"
        "    if idx is None:\n"
        "        return None\n"
        "    if isinstance(idx, int) and not isinstance(idx, bool):\n"
        "        vs = globals().get('_VOCAB_SIZE')\n"
        "        if vs is not None and vs > 0:\n"
        "            idx = max(0, min(vs - 1, idx))\n"
        "    if idx in d:\n"
        "        return d[idx]\n"
        "    if isinstance(idx, int) and not isinstance(idx, bool):\n"
        "        dec = globals().get('_DECODE_TOKEN')\n"
        "        if dec is not None:\n"
        "            k = dec(idx)\n"
        "            if k in d:\n"
        "                return d[k]\n"
        "    elif isinstance(idx, str):\n"
        "        enc = globals().get('_ENCODE_TOKEN')\n"
        "        if enc is not None:\n"
        "            k = enc(idx)\n"
        "            if k in d:\n"
        "                return d[k]\n"
        "    return 0.0"
    ),
    "_svec_sum": (
        "def _svec_sum(d) -> float:\n"
        "    return float(sum(0.0 if v is None else float(v) for v in d.values()))"
    ),
    "_svec_prod": (
        "def _svec_prod(d, vocab_size=None) -> float:\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if vocab_size is not None and vocab_size == 0:\n"
        "        return 1.0\n"
        "    if vocab_size is None or len(d) < vocab_size:\n"
        "        return 0.0\n"
        "    return float(math.prod(0.0 if v is None else float(v) for v in d.values()))"
    ),
    "_svec_max": (
        "def _svec_max(d, vocab_size=None) -> float:\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if not d:\n"
        "        return 0.0\n"
        "    m = max(0.0 if v is None else float(v) for v in d.values())\n"
        "    if vocab_size is None or len(d) < vocab_size:\n"
        "        return max(m, 0.0)\n"
        "    return m"
    ),
    "_svec_min": (
        "def _svec_min(d, vocab_size=None) -> float:\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if not d:\n"
        "        return 0.0\n"
        "    m = min(0.0 if v is None else float(v) for v in d.values())\n"
        "    if vocab_size is None or len(d) < vocab_size:\n"
        "        return min(m, 0.0)\n"
        "    return m"
    ),
    "_svec_all": (
        "def _svec_all(d, vocab_size=None) -> bool:\n"
        "    if not isinstance(d, dict):\n"
        "        return all(bool(v) for v in d)\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if vocab_size is not None and vocab_size == 0:\n"
        "        return True\n"
        "    if vocab_size is None or len(d) < vocab_size:\n"
        "        return False\n"
        "    return all(bool(v) for v in d.values())"
    ),
    "_svec_any": (
        "def _svec_any(d) -> bool:\n"
        "    vals = d.values() if isinstance(d, dict) else d\n"
        "    return any(bool(v) for v in vals)"
    ),
    "_lt": (
        "def _lt(a, b) -> bool:\n"
        "    return a is not None and b is not None and a < b"
    ),
    "_le": (
        "def _le(a, b) -> bool:\n"
        "    return a is not None and b is not None and a <= b"
    ),
    "_gt": (
        "def _gt(a, b) -> bool:\n"
        "    return a is not None and b is not None and a > b"
    ),
    "_ge": (
        "def _ge(a, b) -> bool:\n"
        "    return a is not None and b is not None and a >= b"
    ),
    "_f": (
        "def _f(x) -> float:\n"
        "    return 0.0 if x is None else float(x)"
    ),
    "_soft_eq": (
        "def _soft_eq(a, b, w: float = 1.0) -> float:\n"
        "    fa = 0.0 if a is None else float(a)\n"
        "    fb = 0.0 if b is None else float(b)\n"
        "    fw = 0.0 if w is None else float(w)\n"
        "    if fw == 0.0:\n"
        "        return float('nan') if (fa == fb or math.isnan(fa) or math.isnan(fb)) else 0.0\n"
        "    d = (fa - fb) / fw\n"
        "    return math.exp(-(d * d))"
    ),
    "_soft_lt": (
        "def _soft_lt(a, b, w: float = 1.0) -> float:\n"
        "    fa = 0.0 if a is None else float(a)\n"
        "    fb = 0.0 if b is None else float(b)\n"
        "    fw = 0.0 if w is None else float(w)\n"
        "    if fw == 0.0:\n"
        "        return 1.0 if fb > fa else (0.0 if fb < fa else float('nan'))\n"
        "    z = (fb - fa) / fw\n"
        "    if math.isnan(z):\n"
        "        return float('nan')\n"
        "    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))"
    ),
    "_sdiv": (
        "def _sdiv(a, b):\n"
        "    if a is None or b is None:\n"
        "        return None\n"
        "    if b == 0:\n"
        "        return float('inf') if a > 0 else (float('-inf') if a < 0 else float('nan'))\n"
        "    return a / b"
    ),
    "_vadd": (
        "def _vadd(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        out = dict(a)\n"
        "        for k, v in b.items():\n"
        "            if k in out:\n"
        "                out[k] = _vadd(out[k], v)\n"
        "            else:\n"
        "                z = [0.0] * len(v) if isinstance(v, list) else ({} if isinstance(v, dict) else 0.0)\n"
        "                out[k] = _vadd(z, v)\n"
        "        return out\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vadd(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vadd(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vadd(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vadd(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vadd(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vadd(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vadd(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else a + b"
    ),
    "_vsub": (
        "def _vsub(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        out = dict(a)\n"
        "        for k, v in b.items():\n"
        "            if k in out:\n"
        "                out[k] = _vsub(out[k], v)\n"
        "            else:\n"
        "                z = [0.0] * len(v) if isinstance(v, list) else ({} if isinstance(v, dict) else 0.0)\n"
        "                out[k] = _vsub(z, v)\n"
        "        return out\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vsub(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vsub(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vsub(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vsub(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vsub(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vsub(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vsub(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else a - b"
    ),
    "_vmul": (
        "def _vmul(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        return {k: _vmul(a[k], b[k]) for k in a if k in b}\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vmul(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vmul(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vmul(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vmul(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vmul(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vmul(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vmul(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else a * b"
    ),
    "_vdiv": (
        "def _vdiv(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        out = {}\n"
        "        for k, v in a.items():\n"
        "            if k in b:\n"
        "                out[k] = _vdiv(v, b[k])\n"
        "            else:\n"
        "                z = [0.0] * len(v) if isinstance(v, list) else ({} if isinstance(v, dict) else 0.0)\n"
        "                out[k] = _vdiv(v, z)\n"
        "        return out\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vdiv(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vdiv(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vdiv(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vdiv(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vdiv(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vdiv(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vdiv(a, y) for y in b]\n"
        "    return _sdiv(a, b)"
    ),
    "_vneg": (
        "def _vneg(a):\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vneg(v) for k, v in a.items()}\n"
        "    if isinstance(a, list):\n"
        "        return [_vneg(x) for x in a]\n"
        "    return None if a is None else -a"
    ),
    "_vmax": (
        "def _vmax(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        out = {}\n"
        "        for k in set(a) | set(b):\n"
        "            v = _vmax(a.get(k, 0.0), b.get(k, 0.0))\n"
        "            if v != 0.0:\n"
        "                out[k] = v\n"
        "        return out\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vmax(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vmax(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vmax(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vmax(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vmax(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vmax(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vmax(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else max(a, b)"
    ),
    "_vmin": (
        "def _vmin(a, b):\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        out = {}\n"
        "        for k in set(a) | set(b):\n"
        "            v = _vmin(a.get(k, 0.0), b.get(k, 0.0))\n"
        "            if v != 0.0:\n"
        "                out[k] = v\n"
        "        return out\n"
        "    if isinstance(a, dict) and isinstance(b, list):\n"
        "        return _vmin(_svec_to_dense(a, len(b)), b)\n"
        "    if isinstance(a, list) and isinstance(b, dict):\n"
        "        return _vmin(a, _svec_to_dense(b, len(a)))\n"
        "    if isinstance(a, dict):\n"
        "        return {k: _vmin(v, b) for k, v in a.items()}\n"
        "    if isinstance(b, dict):\n"
        "        return {k: _vmin(a, v) for k, v in b.items()}\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [_vmin(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [_vmin(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [_vmin(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else min(a, b)"
    ),
    "_soft_if": (
        "def _soft_if(g, a, b):\n"
        "    gc = max(0.0, min(1.0, 0.0 if g is None else float(g)))\n"
        "    def _z(v):\n"
        "        if isinstance(v, list):\n"
        "            return [0.0 if x is None else x for x in v]\n"
        "        return 0.0 if v is None else v\n"
        "    return _vadd(_vmul(_z(a), gc), _vmul(_z(b), 1.0 - gc))"
    ),
    "_vadd_inplace": (
        "def _vadd_inplace(acc, term):\n"
        "    if isinstance(acc, dict) and isinstance(term, dict):\n"
        "        for k, v in term.items():\n"
        "            if k in acc:\n"
        "                a = acc[k]\n"
        "                acc[k] = (\n"
        "                    (None if (a is None or v is None) else a + v)\n"
        "                    if not isinstance(a, (list, dict)) and not isinstance(v, (list, dict))\n"
        "                    else _vadd(a, v)\n"
        "                )\n"
        "            else:\n"
        "                acc[k] = list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)\n"
        "        return acc\n"
        "    if isinstance(acc, list) and isinstance(term, list):\n"
        "        for i, y in enumerate(term):\n"
        "            x = acc[i]\n"
        "            acc[i] = (\n"
        "                (None if (x is None or y is None) else x + y)\n"
        "                if not isinstance(x, (list, dict)) and not isinstance(y, (list, dict))\n"
        "                else _vadd(x, y)\n"
        "            )\n"
        "        return acc\n"
        "    return _vadd(acc, term)"
    ),
    "_dot": (
        "def _dot(u, v, *, real: bool = False):\n"
        "    if isinstance(u, dict) and isinstance(v, dict):\n"
        "        if len(u) > len(v):\n"
        "            u, v = v, u\n"
        "        return float(sum(val * v[k] for k, val in u.items() if k in v))\n"
        "    if isinstance(u, dict):\n"
        "        return float(sum(val * (0.0 if v[k] is None else v[k]) for k, val in u.items() if isinstance(k, int) and 0 <= k < len(v)))\n"
        "    if isinstance(v, dict):\n"
        "        return float(sum(val * (0.0 if u[k] is None else u[k]) for k, val in v.items() if isinstance(k, int) and 0 <= k < len(u)))\n"
        "    if not u or not v:\n"
        "        return 0.0 if real else 0\n"
        "    if real or any(isinstance(x, float) for x in u) or any(isinstance(x, float) for x in v):\n"
        "        return float(sum((0.0 if a is None else a) * (0.0 if b is None else b) for a, b in zip(u, v)))\n"
        "    acc = 0\n"
        "    for a, b in zip(u, v):\n"
        "        if a is None or b is None:\n"
        "            return None\n"
        "        acc += a * b\n"
        "    return acc"
    ),
    "_cumsum": (
        "def _cumsum(v, *, real: bool = False):\n"
        "    out = []\n"
        "    if real:\n"
        "        acc = 0.0\n"
        "        for x in v:\n"
        "            acc += 0.0 if x is None else float(x)\n"
        "            out.append(acc)\n"
        "        return out\n"
        "    acc = 0\n"
        "    has_none = False\n"
        "    for x in v:\n"
        "        if has_none or x is None:\n"
        "            has_none = True\n"
        "            out.append(None)\n"
        "        else:\n"
        "            acc = acc + x\n"
        "            out.append(acc)\n"
        "    return out"
    ),
    "_svec_one_hot": (
        "def _svec_one_hot(tok, vocab_size=None):\n"
        "    if tok is None:\n"
        "        return {}\n"
        "    if isinstance(tok, float):\n"
        "        if not math.isfinite(tok) or not math.isclose(tok, round(tok), rel_tol=1e-6, abs_tol=1e-7):\n"
        "            return {}\n"
        "        tok = int(round(tok))\n"
        "    elif isinstance(tok, bool):\n"
        "        tok = int(tok)\n"
        "    if isinstance(tok, int):\n"
        "        if vocab_size is None:\n"
        "            vocab_size = globals().get('_VOCAB_SIZE')\n"
        "        if tok < 0 or (vocab_size is not None and tok >= vocab_size):\n"
        "            return {}\n"
        "    return {tok: 1.0}"
    ),
    "_svec_vote": (
        "def _svec_vote(cond, targets, w=1.0, vocab_size=None):\n"
        "    if not cond:\n"
        "        return {}\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    fw = 0.0 if w is None else float(w)\n"
        "    out = {}\n"
        "    for k in targets:\n"
        "        if k is None:\n"
        "            continue\n"
        "        if isinstance(k, float):\n"
        "            if not math.isfinite(k) or not math.isclose(k, round(k), rel_tol=1e-6, abs_tol=1e-7):\n"
        "                continue\n"
        "            k = int(round(k))\n"
        "        elif isinstance(k, bool):\n"
        "            k = int(k)\n"
        "        if isinstance(k, int):\n"
        "            if k < 0 or (vocab_size is not None and k >= vocab_size):\n"
        "                continue\n"
        "        out[k] = fw\n"
        "    return out"
    ),
    "_svec_lorentzian_entropy": (
        "def _svec_lorentzian_entropy(d, top_v, vocab_size=None) -> float:\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE', 0)\n"
        "    tv = 0.0 if top_v is None else float(top_v)\n"
        "    s = 0.0\n"
        "    for v in d.values():\n"
        "        dv = tv - (0.0 if v is None else float(v))\n"
        "        s += 1.0 / (1.0 + dv * dv)\n"
        "    rem = max(0, int(vocab_size) - len(d))\n"
        "    if rem > 0:\n"
        "        s += rem / (1.0 + tv * tv)\n"
        "    return s - 1.0"
    ),
    "_tok_id": (
        "def _tok_id(x):\n"
        "    if isinstance(x, str):\n"
        "        fn = globals().get('_ENCODE_TOKEN')\n"
        "        if fn is not None:\n"
        "            return fn(x)\n"
        "    return x"
    ),
    "_svec_argmax": (
        "def _svec_argmax(d, vocab_size=None, decode_token=None, int_mode: bool = False):\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if decode_token is None and not int_mode:\n"
        "        decode_token = globals().get('_DECODE_TOKEN')\n"
        "    enc = globals().get('_ENCODE_TOKEN')\n"
        "    def _kord(k):\n"
        "        return enc(k) if (enc is not None and isinstance(k, str)) else k\n"
        "    best_k = None\n"
        "    best_v = 0.0\n"
        "    all_ints = True\n"
        "    neg = set()\n"
        "    best_all_k = None\n"
        "    best_all_v = float('-inf')\n"
        "    for k, v in d.items():\n"
        "        fv = float(v)\n"
        "        if not isinstance(k, int) or isinstance(k, bool):\n"
        "            all_ints = False\n"
        "        if fv > best_v or (fv == best_v and fv > 0.0 and (best_k is None or (type(_kord(k)) is type(_kord(best_k)) and _kord(k) < _kord(best_k)))):\n"
        "            best_v = fv\n"
        "            best_k = k\n"
        "        if fv < 0.0:\n"
        "            neg.add(k)\n"
        "        if fv > best_all_v or (fv == best_all_v and (best_all_k is None or (type(_kord(k)) is type(_kord(best_all_k)) and _kord(k) < _kord(best_all_k)))):\n"
        "            best_all_v = fv\n"
        "            best_all_k = k\n"
        "    if best_k is not None:\n"
        "        return best_k\n"
        "    if decode_token is not None and (not d or not all_ints):\n"
        "        limit = vocab_size if vocab_size is not None else (len(neg) + 1)\n"
        "        for c in range(limit):\n"
        "            tok = decode_token(c)\n"
        "            if tok not in neg:\n"
        "                return tok\n"
        "        return best_all_k if best_all_k is not None else (decode_token(0) if limit > 0 else None)\n"
        "    if all_ints:\n"
        "        c = 0\n"
        "        while c in neg:\n"
        "            c += 1\n"
        "        if vocab_size is None or c < vocab_size:\n"
        "            return c\n"
        "        return best_all_k if best_all_k is not None else 0\n"
        "    return None"
    ),
    "_svec_argmin": (
        "def _svec_argmin(d, vocab_size=None, decode_token=None, int_mode: bool = False):\n"
        "    if vocab_size is None:\n"
        "        vocab_size = globals().get('_VOCAB_SIZE')\n"
        "    if decode_token is None and not int_mode:\n"
        "        decode_token = globals().get('_DECODE_TOKEN')\n"
        "    enc = globals().get('_ENCODE_TOKEN')\n"
        "    def _kord(k):\n"
        "        return enc(k) if (enc is not None and isinstance(k, str)) else k\n"
        "    best_k = None\n"
        "    best_v = 0.0\n"
        "    all_ints = True\n"
        "    pos = set()\n"
        "    best_all_k = None\n"
        "    best_all_v = float('inf')\n"
        "    for k, v in d.items():\n"
        "        fv = float(v)\n"
        "        if not isinstance(k, int) or isinstance(k, bool):\n"
        "            all_ints = False\n"
        "        if fv < best_v or (fv == best_v and fv < 0.0 and (best_k is None or (type(_kord(k)) is type(_kord(best_k)) and _kord(k) < _kord(best_k)))):\n"
        "            best_v = fv\n"
        "            best_k = k\n"
        "        if fv > 0.0:\n"
        "            pos.add(k)\n"
        "        if fv < best_all_v or (fv == best_all_v and (best_all_k is None or (type(_kord(k)) is type(_kord(best_all_k)) and _kord(k) < _kord(best_all_k)))):\n"
        "            best_all_v = fv\n"
        "            best_all_k = k\n"
        "    if best_k is not None:\n"
        "        return best_k\n"
        "    if decode_token is not None and (not d or not all_ints):\n"
        "        limit = vocab_size if vocab_size is not None else (len(pos) + 1)\n"
        "        for c in range(limit):\n"
        "            tok = decode_token(c)\n"
        "            if tok not in pos:\n"
        "                return tok\n"
        "        return best_all_k if best_all_k is not None else (decode_token(0) if limit > 0 else None)\n"
        "    if all_ints:\n"
        "        c = 0\n"
        "        while c in pos:\n"
        "            c += 1\n"
        "        if vocab_size is None or c < vocab_size:\n"
        "            return c\n"
        "        return best_all_k if best_all_k is not None else 0\n"
        "    return None"
    ),
    "_ngram_match": (
        "def _ngram_match(hist, t: int, pat, pad) -> bool:\n"
        "    k = len(pat)\n"
        "    for i in range(k):\n"
        "        idx = t - (k - 1 - i)\n"
        "        v = hist[idx] if idx >= 0 else pad\n"
        "        if not _eq(v, pat[i]):\n"
        "            return False\n"
        "    return True"
    ),
    "_attend_hard": (
        "def _attend_hard(scores, vals, default, *, discrete: bool):\n"
        "    best = float('-inf')\n"
        "    for s in scores:\n"
        "        if math.isfinite(s) and s > best:\n"
        "            best = s\n"
        "    if not math.isfinite(best):\n"
        "        return default\n"
        "    if discrete:\n"
        "        for s, v in zip(scores, vals):\n"
        "            if math.isfinite(s) and s >= best - 1e-9:\n"
        "                return v\n"
        "        return default\n"
        "    wins = [v for s, v in zip(scores, vals) if math.isfinite(s) and s >= best - 1e-9]\n"
        "    if not wins:\n"
        "        return default\n"
        "    k = float(len(wins))\n"
        "    first = wins[0]\n"
        "    if isinstance(first, dict):\n"
        "        acc = {}\n"
        "        for w in wins:\n"
        "            for kk, vv in w.items():\n"
        "                acc[kk] = acc.get(kk, 0.0) + (0.0 if vv is None else vv) / k\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum((0.0 if w[i] is None else w[i]) for w in wins) / k for i in range(len(first))]\n"
        "    return sum((0.0 if w is None else w) for w in wins) / k"
    ),
    "_attend_soft": (
        "def _attend_soft(scores, vals, default):\n"
        "    valid = [(s, v) for s, v in zip(scores, vals) if math.isfinite(s)]\n"
        "    if not valid:\n"
        "        return default\n"
        "    m = max(s for s, _ in valid)\n"
        "    ws = [math.exp(s - m) for s, _ in valid]\n"
        "    z = sum(ws)\n"
        "    first = valid[0][1]\n"
        "    if isinstance(first, dict):\n"
        "        acc = {}\n"
        "        for w, (_, v) in zip(ws, valid):\n"
        "            p = w / z\n"
        "            for kk, vv in v.items():\n"
        "                acc[kk] = acc.get(kk, 0.0) + p * (0.0 if vv is None else vv)\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum((w / z) * (0.0 if v[i] is None else v[i]) for w, (_, v) in zip(ws, valid)) for i in range(len(first))]\n"
        "    return sum((w / z) * (0.0 if v is None else v) for w, (_, v) in zip(ws, valid))"
    ),
    "mode": (
        "def mode(seq, domain: int, *, bidirectional: bool = False) -> list[int]:\n"
        "    cnt = {}\n"
        "    best_tok = 0\n"
        "    best_cnt = 0\n"
        "    if bidirectional:\n"
        "        for x in seq:\n"
        "            if x is not None and 0 <= x < domain:\n"
        "                nc = cnt.get(x, 0) + 1\n"
        "                cnt[x] = nc\n"
        "                if nc > best_cnt or (nc == best_cnt and x < best_tok):\n"
        "                    best_cnt = nc\n"
        "                    best_tok = int(x)\n"
        "        return [best_tok] * len(seq)\n"
        "    out = []\n"
        "    for x in seq:\n"
        "        if x is not None and 0 <= x < domain:\n"
        "            nc = cnt.get(x, 0) + 1\n"
        "            cnt[x] = nc\n"
        "            if nc > best_cnt or (nc == best_cnt and x < best_tok):\n"
        "                best_cnt = nc\n"
        "                best_tok = int(x)\n"
        "        out.append(best_tok)\n"
        "    return out"
    ),
    "_mean_vals": (
        "def _mean_vals(vals):\n"
        "    k = float(len(vals))\n"
        "    first = vals[0]\n"
        "    if isinstance(first, dict):\n"
        "        acc = {}\n"
        "        for v in vals:\n"
        "            for kk, vv in v.items():\n"
        "                acc[kk] = acc.get(kk, 0.0) + (0.0 if vv is None else vv) / k\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum((0.0 if v[i] is None else v[i]) for v in vals) / k for i in range(len(first))]\n"
        "    return sum((0.0 if v is None else v) for v in vals) / k"
    ),
    "_causal_argmax_of": (
        "def _causal_argmax_of(scores, vals, default, *, discrete: bool):\n"
        "    out = []\n"
        "    best = float('-inf')\n"
        "    ties = []\n"
        "    for sc, v in zip(scores, vals):\n"
        "        s = 0.0 if sc is None else float(sc)\n"
        "        if math.isfinite(s):\n"
        "            if s > best:\n"
        "                best = s\n"
        "                ties = [(ts, tv) for ts, tv in ties if ts >= best - 1e-9]\n"
        "                ties.append((s, v))\n"
        "            elif s >= best - 1e-9:\n"
        "                ties.append((s, v))\n"
        "        if not ties:\n"
        "            out.append(list(default) if isinstance(default, list) else (dict(default) if isinstance(default, dict) else default))\n"
        "        elif discrete:\n"
        "            out.append(ties[0][1])\n"
        "        else:\n"
        "            out.append(_mean_vals([tv for _, tv in ties]))\n"
        "    return out"
    ),
}


def _uses_int_token_mode(prog: shrdlu.Program) -> bool:
    """Return True if a tokenizer-backed program should run on integer token IDs rather than decoded strings.

    Returns True when:
      1. The program contains no string token literals, OR
      2. The program performs integer arithmetic, ordering, numeric casts, or integer-literal comparisons
         on `in` (or values derived from `in` / string literals).
    """
    if prog.tokenizer is None:
        return True
    str_lits: set[str] = set()
    _collect_str_lits(prog.body, str_lits)
    if not str_lits:
        return True

    int_only_ops = frozenset({
        "+", "-", "*", "/", "div", "%", "abs", "real", "int",
        "<", "<=", ">", ">=", "between?", "=~", "<~",
        "scan", "scan~", "prefix-sum", "ema", "latch~", "scan-group",
        "mean", "sum", "bin", "max", "min", "rank", "kth-largest",
        "hist", "mode", "cdf",
        "dot", "cumsum", "max-of", "window-argmax",
    })

    ti = _TypeInferer(prog, force_dense=False)
    env_ti = dict(ti.base_env)
    sints_ti = dict(ti.base_sints)
    defs_map: dict[str, Any] = {}

    def _is_tok_expr(
        e: Any,
        tvars: set[str],
        cur_e: dict[str, _VType],
        cur_s: dict[str, int],
    ) -> bool:
        stack_t: list[tuple[Any, set[str]]] = [(e, tvars)]
        while stack_t:
            cur, tv = stack_t.pop()
            if isinstance(cur, str):
                if (cur in tv) or asm.is_str_lit(cur):
                    return True
                continue
            if not isinstance(cur, list) or not cur:
                continue
            h = cur[0]
            if h in ("prev", "at", "window", "vec", "vec-of"):
                for a in cur[1:]:
                    stack_t.append((a, tv))
            elif h == "if" and len(cur) == 4:
                stack_t.append((cur[2], tv))
                stack_t.append((cur[3], tv))
            elif h == "cond":
                for cl in cur[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        stack_t.append((cl[1], tv))
            elif h == "case":
                for cl in cur[2:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        stack_t.append((cl[1], tv))
            elif h in ("latch", "gather", "lookup", "lookup-last", "prev-same", "dict-lookup"):
                for a in cur[1:]:
                    stack_t.append((a, tv))
            elif h in ("argmax", "argmin") and len(cur) == 2:
                if ti.infer(cur[1], cur_e, cur_s).sparse:
                    return True
            elif h == "argmax-of" and len(cur) == 3:
                stack_t.append((cur[2], tv))
            elif h == "ref" and len(cur) in (3, 4):
                ct_r = ti.infer(cur[1], cur_e, cur_s)
                if (ct_r.kind == "dict" or (ct_r.kind == "vec" and not ct_r.sparse)) and _is_tok_expr(cur[1], tv, cur_e, cur_s):
                    return True
            elif h in ("scan-dict", "scan-dict~") and len(cur) in (4, 5):
                stack_t.append((cur[3], tv))
            elif h in ("attend", "attend~") and len(cur) >= 4:
                stack_t.append((cur[3], tv))
                if len(cur) == 5:
                    stack_t.append((cur[4], tv))
            elif h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
                sub_tv = set(tv)
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        if _is_tok_expr(b[1], sub_tv if h == "let*" else tv, cur_e, cur_s):
                            sub_tv.add(b[0])
                        else:
                            sub_tv.discard(b[0])
                stack_t.append((cur[-1], sub_tv))
        return False

    def _has_non_tok_target(
        e: Any,
        tv: set[str],
        cur_e: dict[str, _VType],
        cur_s: dict[str, int],
        cur_defs: dict[str, Any],
        seen: frozenset[str] = frozenset(),
    ) -> bool:
        if e == "'none":
            return False
        if isinstance(e, list) and e[:1] == ["vec"]:
            return any(_has_non_tok_target(el, tv, cur_e, cur_s, cur_defs, seen) for el in e[1:])
        if isinstance(e, str):
            if e in tv or asm.is_str_lit(e):
                return False
            if e in cur_defs and e not in seen:
                return _has_non_tok_target(cur_defs[e], tv, cur_e, cur_s, cur_defs, seen | {e})
            return True
        if _is_int_lit(e):
            return True
        if isinstance(e, list) and e and e[0] == "vec-of":
            return True
        return not _is_tok_expr(e, tv, cur_e, cur_s)

    def _has_int_op(
        e: Any,
        tvars: set[str],
        root_e: dict[str, _VType],
        root_s: dict[str, int],
        root_defs: dict[str, Any],
    ) -> bool:
        stack: list[tuple[Any, set[str], dict[str, _VType], dict[str, int], dict[str, Any]]] = [
            (e, tvars, root_e, root_s, root_defs)
        ]
        while stack:
            cur, tv, cur_e, cur_s, cur_defs = stack.pop()
            if not isinstance(cur, list) or not cur:
                continue
            h = cur[0]
            if h == "?":
                continue
            if h == "define" and len(cur) == 3 and isinstance(cur[1], str):
                if _has_int_op(cur[2], tv, cur_e, cur_s, cur_defs):
                    return True
                vt = ti.infer(cur[2], cur_e, cur_s)
                cur_e[cur[1]] = vt
                ti.record_binding(cur[1], cur[2], vt, env=cur_e, sints=cur_s)
                si = ti.static_int(cur[2], cur_e, cur_s)
                if si is not None:
                    cur_s[cur[1]] = si
                else:
                    cur_s.pop(cur[1], None)
                cur_defs[cur[1]] = cur[2]
                if _is_tok_expr(cur[2], tv, cur_e, cur_s):
                    tv.add(cur[1])
                else:
                    tv.discard(cur[1])
                continue
            if h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
                sub_tv = set(tv)
                le = dict(cur_e)
                ls = dict(cur_s)
                ld = dict(cur_defs)
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        use_tv = sub_tv if h == "let*" else tv
                        use_e = le if h == "let*" else cur_e
                        use_s = ls if h == "let*" else cur_s
                        use_d = ld if h == "let*" else cur_defs
                        if _has_int_op(b[1], use_tv, use_e, use_s, use_d):
                            return True
                        le[b[0]] = ti.infer(b[1], use_e, use_s)
                        si = ti.static_int(b[1], use_e, use_s)
                        if si is not None:
                            ls[b[0]] = si
                        else:
                            ls.pop(b[0], None)
                        ld[b[0]] = b[1]
                        if _is_tok_expr(b[1], use_tv, use_e, use_s):
                            sub_tv.add(b[0])
                        else:
                            sub_tv.discard(b[0])
                for sub in cur[2:]:
                    stack.append((sub, sub_tv, le, ls, ld))
                continue
            if h == "vec-of" and len(cur) == 3 and isinstance(cur[1], list) and len(cur[1]) == 2:
                iv, bnd = cur[1]
                stack.append((bnd, tv, cur_e, cur_s, cur_defs))
                le = dict(cur_e)
                le[iv] = _vt_int()
                ls = dict(cur_s)
                ls.pop(iv, None)
                sub_tv = set(tv)
                sub_tv.discard(iv)
                ld = dict(cur_defs)
                ld.pop(iv, None)
                stack.append((cur[2], sub_tv, le, ls, ld))
                continue
            if h in int_only_ops:
                if any(_is_tok_expr(a, tv, cur_e, cur_s) for a in cur[1:]):
                    return True
            if h == "argmax-of" and len(cur) == 3:
                if _is_tok_expr(cur[1], tv, cur_e, cur_s):
                    return True
            if h in ("attend", "attend~") and len(cur) in (4, 5):
                if _is_tok_expr(cur[2], tv, cur_e, cur_s):
                    return True
                if h == "attend~" and (
                    _is_tok_expr(cur[3], tv, cur_e, cur_s)
                    or (len(cur) == 5 and _is_tok_expr(cur[4], tv, cur_e, cur_s))
                ):
                    return True
            if h in ("argmax", "argmin") and len(cur) == 2:
                vt_am = ti.infer(cur[1], cur_e, cur_s)
                if (not vt_am.sparse) and _is_tok_expr(cur[1], tv, cur_e, cur_s):
                    return True
            if h in ("scan-dict", "scan-dict~") and len(cur) in (4, 5):
                if _is_tok_expr(cur[1], tv, cur_e, cur_s):
                    return True
                if _is_tok_expr(cur[3], tv, cur_e, cur_s):
                    sd_mode = cur[4].lstrip("'") if len(cur) == 5 else "overwrite"
                    dt_sd = ti.infer(cur[1], cur_e, cur_s)
                    dec_cls_sd = _classify_scan_dict_decay(
                        cur[1],
                        dt_sd.kind,
                        lambda e_d: _eval_pure_const_int(e_d, ti.const_sints),
                        var_classes=ti.dec_classes,
                    )
                    if h == "scan-dict~" or sd_mode in ("add", "flip") or dec_cls_sd != "unit_nonneg":
                        return True
            if h == "ref" and len(cur) in (3, 4):
                ct_ref = ti.infer(cur[1], cur_e, cur_s)
                if ct_ref.kind == "vec" and not ct_ref.sparse and _is_tok_expr(cur[2], tv, cur_e, cur_s):
                    return True
            if h == "vote" and len(cur) in (3, 4):
                if _has_non_tok_target(cur[2], tv, cur_e, cur_s, cur_defs):
                    return True
            if h == "one-hot" and len(cur) in (2, 3) and (len(cur) == 2 or cur[2] == "out"):
                if _has_non_tok_target(cur[1], tv, cur_e, cur_s, cur_defs):
                    return True
            if h in ("=", "<>") and len(cur) == 3:
                if (_is_tok_expr(cur[1], tv, cur_e, cur_s) and _is_int_lit(cur[2])) or (
                    _is_tok_expr(cur[2], tv, cur_e, cur_s) and _is_int_lit(cur[1])
                ):
                    return True
            if h == "in?" and len(cur) == 3:
                if (
                    _is_tok_expr(cur[1], tv, cur_e, cur_s)
                    and isinstance(cur[2], list)
                    and cur[2][:1] == ["vec"]
                    and any(_is_int_lit(el) for el in cur[2][1:])
                ):
                    return True
            if h == "case" and len(cur) >= 3 and _is_tok_expr(cur[1], tv, cur_e, cur_s):
                for cl in cur[2:]:
                    if isinstance(cl, list) and len(cl) == 2 and cl[0] != "else":
                        pat = cl[0]
                        if _is_int_lit(pat) or (
                            isinstance(pat, list)
                            and pat[:1] == ["vec"]
                            and any(_is_int_lit(el) for el in pat[1:])
                        ):
                            return True
            if h == "gather" and len(cur) >= 3 and _is_tok_expr(cur[2], tv, cur_e, cur_s):
                return True
            if h == "ptr-hop" and len(cur) == 4 and (
                _is_tok_expr(cur[2], tv, cur_e, cur_s) or _is_tok_expr(cur[3], tv, cur_e, cur_s)
            ):
                return True
            if h == "cond":
                for cl in cur[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            stack.append((cl[0], tv, cur_e, cur_s, cur_defs))
                        stack.append((cl[1], tv, cur_e, cur_s, cur_defs))
                continue
            if h == "case":
                stack.append((cur[1], tv, cur_e, cur_s, cur_defs))
                for cl in cur[2:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            stack.append((cl[0], tv, cur_e, cur_s, cur_defs))
                        stack.append((cl[1], tv, cur_e, cur_s, cur_defs))
                continue
            for sub in cur[1:]:
                stack.append((sub, tv, cur_e, cur_s, cur_defs))
        return False

    cur_tv: set[str] = {"in"}
    for stmt in prog.body:
        if _has_int_op(stmt, cur_tv, env_ti, sints_ti, defs_map):
            return True
    return False


def _match_lorentzian_entropy(
    expr: Any, ti: _TypeInferer, env: dict[str, _VType], sints: dict[str, int]
) -> tuple[Any, Any] | None:
    """Match `(let ((d (- top_v draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0))` on sparse `vec` `draft`.

    Returns `(draft_expr, top_v_expr)` if matched, else `None`.
    """
    if not (isinstance(expr, list) and len(expr) == 3 and expr[0] in ("let", "let*")):
        return None
    binds, body = expr[1], expr[2]
    if not (isinstance(binds, list) and len(binds) == 1):
        return None
    b0 = binds[0]
    if not (isinstance(b0, list) and len(b0) == 2 and isinstance(b0[0], str)):
        return None
    d_var, d_rhs = b0
    if not (isinstance(d_rhs, list) and len(d_rhs) == 3 and d_rhs[0] == "-"):
        return None
    a_t = ti.infer(d_rhs[1], env, sints)
    b_t = ti.infer(d_rhs[2], env, sints)
    if b_t.sparse and a_t.kind != "vec":
        draft_e, top_v_e = d_rhs[2], d_rhs[1]
    elif a_t.sparse and b_t.kind != "vec":
        draft_e, top_v_e = d_rhs[1], d_rhs[2]
    else:
        return None
    # Match body: (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0)
    if not (isinstance(body, list) and len(body) == 3 and body[0] == "-" and _is_num(body[2]) and float(body[2]) == 1.0):
        return None
    sum_e = body[1]
    if not (isinstance(sum_e, list) and len(sum_e) == 2 and sum_e[0] == "+"):
        return None
    div_e = sum_e[1]
    if not (isinstance(div_e, list) and len(div_e) == 3 and div_e[0] == "/" and _is_num(div_e[1]) and float(div_e[1]) == 1.0):
        return None
    den_e = div_e[2]
    if not (isinstance(den_e, list) and len(den_e) == 3 and den_e[0] == "+"):
        return None
    sq_pat = ["*", d_var, d_var]
    if _is_num(den_e[1]) and float(den_e[1]) == 1.0 and den_e[2] == sq_pat:
        return draft_e, top_v_e
    if _is_num(den_e[2]) and float(den_e[2]) == 1.0 and den_e[1] == sq_pat:
        return draft_e, top_v_e
    return None


def _should_force_dense_out(prog: shrdlu.Program, vocab_size: int | None) -> bool:
    """Return True if a tokenizer-backed `out=None` program needs dense `list` output (scalar bcast or non-zero vec-of)."""
    if prog.tokenizer is None or prog.out is not None or vocab_size is None:
        return False
    ti = _TypeInferer(prog, vocab_size=vocab_size, force_dense=False)
    env = dict(ti.base_env)
    sints = dict(ti.base_sints)

    def _walk(root: Any, root_e: dict[str, _VType], root_s: dict[str, int]) -> bool:
        stack: list[tuple[Any, dict[str, _VType], dict[str, int]]] = [(root, root_e, root_s)]
        while stack:
            e, cur_e, cur_s = stack.pop()
            if not isinstance(e, list) or not e:
                continue
            h = e[0]
            if h == "?":
                continue
            if h == "define" and len(e) == 3:
                if _walk(e[2], cur_e, cur_s):
                    return True
                vt = ti.infer(e[2], cur_e, cur_s)
                cur_e[e[1]] = vt
                ti.record_binding(e[1], e[2], vt, env=cur_e, sints=cur_s)
                si = ti.static_int(e[2], cur_e, cur_s)
                if si is not None:
                    cur_s[e[1]] = si
                else:
                    cur_s.pop(e[1], None)
                continue
            if h in ("let", "let*") and len(e) >= 3 and isinstance(e[1], list):
                lor_m = _match_lorentzian_entropy(e, ti, cur_e, cur_s)
                if lor_m is not None:
                    draft_e, top_v_e = lor_m
                    if isinstance(draft_e, list):
                        stack.append((draft_e, cur_e, cur_s))
                    if isinstance(top_v_e, list):
                        stack.append((top_v_e, cur_e, cur_s))
                    continue
                le = dict(cur_e)
                ls = dict(cur_s)
                for b in e[1]:
                    ce = le if h == "let*" else cur_e
                    cs = ls if h == "let*" else cur_s
                    if _walk(b[1], ce, cs):
                        return True
                    le[b[0]] = ti.infer(b[1], ce, cs)
                    si = ti.static_int(b[1], ce, cs)
                    if si is not None:
                        ls[b[0]] = si
                    else:
                        ls.pop(b[0], None)
                for sub in e[2:]:
                    stack.append((sub, le, ls))
                continue
            if h == "vec-of" and len(e) == 3 and isinstance(e[1], list) and len(e[1]) == 2:
                iv, bnd = e[1]
                if bnd == "out":
                    b_in = e[2]
                    if not ((_is_num(b_in) and float(b_in) == 0.0) or b_in in (["real", 0], ["real", 0.0])):
                        return True
                stack.append((bnd, cur_e, cur_s))
                le = dict(cur_e)
                le[iv] = _vt_int()
                ls = dict(cur_s)
                ls.pop(iv, None)
                stack.append((e[2], le, ls))
                continue
            def _mixes_sparse_and_dense(vts: list[_VType]) -> bool:
                return any(t.sparse for t in vts) and any(t.kind == "vec" and not t.sparse for t in vts)

            if h in ("+", "-") and len(e) == 3:
                if h == "+" and (
                    (isinstance(e[1], list) and len(e[1]) == 3 and e[1][0] == "+")
                    or (isinstance(e[2], list) and len(e[2]) == 3 and e[2][0] == "+")
                ):
                    terms = _flatten_add_terms(e)
                    term_ts = [ti.infer(tm, cur_e, cur_s) for tm in terms]
                    has_sp = any(tt.sparse for tt in term_ts)
                    if has_sp:
                        if any(tt.kind == "vec" and not tt.sparse for tt in term_ts):
                            return True
                        if any(
                            tt.kind != "vec" and not (_is_num(tm) and float(tm) == 0.0)
                            for tm, tt in zip(terms, term_ts)
                        ):
                            return True
                    for tm in terms:
                        stack.append((tm, cur_e, cur_s))
                    continue
                at = ti.infer(e[1], cur_e, cur_s)
                bt = ti.infer(e[2], cur_e, cur_s)
                if _mixes_sparse_and_dense([at, bt]):
                    return True
                if at.sparse and bt.kind != "vec" and not (_is_num(e[2]) and float(e[2]) == 0.0):
                    return True
                if bt.sparse and at.kind != "vec" and not (_is_num(e[1]) and float(e[1]) == 0.0):
                    return True
            if h == "/" and len(e) == 3:
                at = ti.infer(e[1], cur_e, cur_s)
                bt = ti.infer(e[2], cur_e, cur_s)
                if bt.sparse or (at.sparse and bt.kind == "vec"):
                    return True
                if at.sparse and bt.kind != "vec" and not (
                    _is_num(e[2]) and math.isfinite(float(e[2])) and float(e[2]) != 0.0
                ):
                    return True
            if h in ("*", "=", "<>") and len(e) == 3:
                if _mixes_sparse_and_dense([ti.infer(e[1], cur_e, cur_s), ti.infer(e[2], cur_e, cur_s)]):
                    return True
            if h == "cumsum" and len(e) == 2:
                if ti.infer(e[1], cur_e, cur_s).sparse:
                    return True
            if h in ("bin", "in?") and len(e) == 3:
                if ti.infer(e[2], cur_e, cur_s).sparse:
                    return True
            if h == "paired?" and len(e) == 5:
                if ti.infer(e[1], cur_e, cur_s).sparse or ti.infer(e[2], cur_e, cur_s).sparse:
                    return True
            if h == "max" and len(e) == 3:
                at = ti.infer(e[1], cur_e, cur_s)
                bt = ti.infer(e[2], cur_e, cur_s)
                if _mixes_sparse_and_dense([at, bt]):
                    return True
                if at.sparse and bt.kind != "vec" and not (_is_num(e[2]) and float(e[2]) <= 0.0):
                    return True
                if bt.sparse and at.kind != "vec" and not (_is_num(e[1]) and float(e[1]) <= 0.0):
                    return True
            if h == "min" and len(e) == 3:
                at = ti.infer(e[1], cur_e, cur_s)
                bt = ti.infer(e[2], cur_e, cur_s)
                if _mixes_sparse_and_dense([at, bt]):
                    return True
                if at.sparse and bt.kind != "vec" and not (_is_num(e[2]) and float(e[2]) >= 0.0):
                    return True
                if bt.sparse and at.kind != "vec" and not (_is_num(e[1]) and float(e[1]) >= 0.0):
                    return True
            if h == "if" and len(e) == 4:
                br_ts_if: list[_VType] = []
                cur_if: Any = e
                while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                    if isinstance(cur_if[1], list):
                        stack.append((cur_if[1], cur_e, cur_s))
                    br_ts_if.append(ti.infer(cur_if[2], cur_e, cur_s))
                    if isinstance(cur_if[2], list):
                        stack.append((cur_if[2], cur_e, cur_s))
                    cur_if = cur_if[3]
                br_ts_if.append(ti.infer(cur_if, cur_e, cur_s))
                if isinstance(cur_if, list):
                    stack.append((cur_if, cur_e, cur_s))
                if _mixes_sparse_and_dense(br_ts_if):
                    return True
                continue
            if h == "if~" and len(e) == 4:
                if _mixes_sparse_and_dense([ti.infer(e[2], cur_e, cur_s), ti.infer(e[3], cur_e, cur_s)]):
                    return True
            if h == "cond":
                br_ts: list[_VType] = []
                for cl in e[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else" and isinstance(cl[0], list):
                            stack.append((cl[0], cur_e, cur_s))
                        br_ts.append(ti.infer(cl[1], cur_e, cur_s))
                        if isinstance(cl[1], list):
                            stack.append((cl[1], cur_e, cur_s))
                if _mixes_sparse_and_dense(br_ts):
                    return True
                continue
            if h == "case" and len(e) >= 3:
                if isinstance(e[1], list):
                    stack.append((e[1], cur_e, cur_s))
                br_ts = []
                for cl in e[2:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else" and isinstance(cl[0], list):
                            stack.append((cl[0], cur_e, cur_s))
                        br_ts.append(ti.infer(cl[1], cur_e, cur_s))
                        if isinstance(cl[1], list):
                            stack.append((cl[1], cur_e, cur_s))
                if _mixes_sparse_and_dense(br_ts):
                    return True
                continue
            if h in ("attend", "attend~") and len(e) in (4, 5):
                if len(e) == 5 and _mixes_sparse_and_dense([ti.infer(e[3], cur_e, cur_s), ti.infer(e[4], cur_e, cur_s)]):
                    return True
                for sub in e[2:]:
                    if isinstance(sub, list):
                        stack.append((sub, cur_e, cur_s))
                continue
            if h == "vote" and len(e) == 4:
                if ti.infer(e[3], cur_e, cur_s).nullable:
                    return True
            if h in ("latch", "scan", "scan~") and len(e) == 4:
                vt_ls = ti.infer(e[2], cur_e, cur_s)
                it_ls = ti.infer(e[3], cur_e, cur_s)
                if _mixes_sparse_and_dense([vt_ls, it_ls]):
                    return True
                if (
                    h in ("scan", "scan~")
                    and vt_ls.sparse
                    and it_ls.kind != "vec"
                    and not (_is_num(e[3]) and float(e[3]) == 0.0)
                ):
                    return True
            if h == "prev" and len(e) == 4:
                if _mixes_sparse_and_dense([ti.infer(e[1], cur_e, cur_s), ti.infer(e[3], cur_e, cur_s)]):
                    return True
            if h == "gather" and len(e) == 4:
                if _mixes_sparse_and_dense([ti.infer(e[1], cur_e, cur_s), ti.infer(e[3], cur_e, cur_s)]):
                    return True
            if h in ("lookup", "lookup-last", "dict-lookup") and len(e) == 5:
                if _mixes_sparse_and_dense([ti.infer(e[2], cur_e, cur_s), ti.infer(e[4], cur_e, cur_s)]):
                    return True
            if h == "prev-same" and len(e) == 4:
                if _mixes_sparse_and_dense([ti.infer(e[2], cur_e, cur_s), ti.infer(e[3], cur_e, cur_s)]):
                    return True
            for sub in e[1:]:
                if isinstance(sub, list):
                    stack.append((sub, cur_e, cur_s))
        return False

    return any(_walk(stmt, env, sints) for stmt in prog.body)


def _flatten_add_terms(expr: Any) -> list[Any]:
    """Iteratively flatten a binary `+` tree into a flat list of additive terms (no recursion)."""
    out: list[Any] = []
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list) and len(cur) == 3 and cur[0] == "+":
            stack.append(cur[2])
            stack.append(cur[1])
        else:
            out.append(cur)
    return out


# --- Core detranspiler ---------------------------------------------------------------------------

class _Detranspiler:
    def __init__(
        self,
        prog: shrdlu.Program,
        *,
        func_name: str = "run",
        include_decorator: bool = True,
        glosses: dict[str, str] | None = None,
        harden: bool = False,
        vocab_size: int | None = None,
    ) -> None:
        self.prog = prog
        self.func_name = func_name
        self.include_decorator = include_decorator
        self.glosses = glosses or {}
        self.harden = harden
        force_dense = _should_force_dense_out(prog, vocab_size)
        self.ti = _TypeInferer(prog, vocab_size=vocab_size, force_dense=force_dense)
        self.use_sparse_out = self.ti.use_sparse_out

        self.imports: set[str] = set()
        self.helpers: list[str] = []
        self._helper_seen: set[str] = set()
        self.constants: list[tuple[str, str]] = []
        self._const_by_key: dict[Any, str] = {}
        self.used_names: set[str] = set(_RESERVED_IDENTS)
        self._tmp_id = 0
        self._dict_scales: dict[str, str] = {}
        self._dict_modes: dict[str, str] = {}
        self._dict_defaults: dict[str, str] = {}
        self._dict_scale_streams: dict[str, str] = {}
        self._dict_mode_streams: dict[str, str] = {}
        self._dict_default_streams: dict[str, str] = {}
        str_lits: set[str] = set()
        _collect_str_lits(prog.body, str_lits)
        self._has_str_lits = bool(str_lits)
        self._int_token_mode = _uses_int_token_mode(prog)

        self.in_param = "tokens" if (prog.vocab is not None or prog.tokenizer is not None) else "xs"
        self.used_names.add(self.in_param)

        # Register declared output labels as clean uppercase constants
        self.label_consts: dict[str, str] = {}
        for sym, idx in prog.label_map.items():
            cname = self._alloc_const(sym.lstrip("'").upper())
            self.label_consts[sym] = cname
            self.constants.append((cname, f"{cname} = {idx}"))

    def _out_expr_py(self) -> str:
        if self.ti.eff_out is not None:
            return str(self.ti.eff_out)
        if self.ti.eff_vocab is not None:
            return f"globals().get('_VOCAB_SIZE', {self.ti.eff_vocab})"
        return "globals().get('_VOCAB_SIZE', 0)"

    def _dict_natural_default(self, dt: _VType) -> str:
        vt = dt.dict_val or _VT_REAL
        if dt.dict_mode == "add":
            if vt.kind == "int":
                return "0"
            if vt.kind == "vec" and vt.elem == "int":
                if vt.sparse:
                    return "{}"
                ln = str(vt.length) if vt.length is not None else (vt.length_py or "0")
                return f"[0] * {ln}"
            return self._default_py_expr(
                _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            )
        if dt.dict_mode == "flip":
            return self._default_py_expr(
                _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            )
        return self._default_py_expr(vt)

    def _use_helper(self, name: str) -> str:
        if name not in self._helper_seen:
            self._helper_seen.add(name)
            if name in ("_eq", "_svec_eq", "_svec_prod", "_soft_eq", "_soft_lt", "_attend_hard", "_attend_soft", "_causal_argmax_of"):
                self.imports.add("math")
            if name in ("_vadd", "_vsub", "_vmul", "_vdiv", "_vmax", "_vmin", "_eq", "_svec_eq"):
                self._use_helper("_svec_to_dense")
            if name == "_svec_eq":
                self._use_helper("_eq")
            if name == "_soft_if":
                self._use_helper("_vadd")
                self._use_helper("_vmul")
            if name == "_vadd_inplace":
                self._use_helper("_vadd")
            if name == "_vdiv":
                self._use_helper("_sdiv")
            if name == "_ngram_match":
                self._use_helper("_eq")
            if name == "_causal_argmax_of":
                self._use_helper("_mean_vals")
            self.helpers.append(_HELPER_DEFS[name])
        return name

    def _hoist_if_walrus(
        self, expr_py: str, out_lines: list[str], *, indent: str = "", prefix: str = "_it_"
    ) -> str:
        """Hoist any expression containing `:=` into a temp statement so it never enters a comprehension iterable."""
        if ":=" in expr_py:
            tv = self._fresh_tmp(prefix)
            out_lines.append(f"{indent}{tv} = {expr_py}")
            return tv
        return expr_py

    def _alloc_const(self, base: str) -> str:
        clean = re.sub(r"[^0-9A-Za-z_]", "_", base).strip("_") or "C"
        if clean[0].isdigit():
            clean = "_" + clean
        cand = clean
        i = 2
        while cand in self.used_names:
            cand = f"{clean}_{i}"
            i += 1
        self.used_names.add(cand)
        return cand

    def _alloc_local(self, raw: str) -> str:
        base = _raw_sanitize(raw)
        if base in _RESERVED_IDENTS:
            base = base + "_"
        cand = base
        i = 2
        while cand in self.used_names:
            cand = f"{base}_{i}"
            i += 1
        self.used_names.add(cand)
        return cand

    def _fresh_tmp(self, prefix: str = "_v") -> str:
        while True:
            self._tmp_id += 1
            cand = f"{prefix}{self._tmp_id}"
            if cand not in self.used_names:
                self.used_names.add(cand)
                return cand

    def _default_py_expr(self, vt: _VType) -> str:
        if vt.kind == "int":
            return "None"
        if vt.kind == "bool":
            return "False"
        if vt.kind == "vec":
            if vt.sparse:
                return "{}"
            ln = str(vt.length) if vt.length is not None else (vt.length_py or "0")
            if vt.elem == "bool":
                return f"[False] * {ln}"
            if vt.elem == "int":
                return f"[None] * {ln}"
            return f"[0.0] * {ln}"
        return "0.0"

    def _as_float_py(self, expr_py: str, vt: _VType) -> str:
        if vt.nullable:
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_]+\])?", expr_py):
                return f"(0.0 if {expr_py} is None else float({expr_py}))"
            self._use_helper("_f")
            return f"_f({expr_py})"
        return f"float({expr_py})"

    def _coalesce_num_py(self, expr_py: str, vt: _VType, *, zero: str = "0") -> str:
        if not vt.nullable:
            return expr_py
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_]+\])?", expr_py):
            return f"({zero} if {expr_py} is None else {expr_py})"
        if zero == "0.0":
            self._use_helper("_f")
            return f"_f({expr_py})"
        tv = self._fresh_tmp("_nv_")
        return f"({zero} if ({tv} := {expr_py}) is None else {tv})"

    def _coalesce_vec_py(self, expr_py: str, vt: _VType, *, zero: str = "0.0") -> str:
        if vt.kind == "vec" and not vt.sparse:
            if vt.nullable:
                if zero == "0.0" and vt.elem != "real":
                    return f"[0.0 if _x is None else float(_x) for _x in {expr_py}]"
                return f"[{zero} if _x is None else _x for _x in {expr_py}]"
            if zero == "0.0" and vt.elem != "real":
                return f"[float(_x) for _x in {expr_py}]"
        return expr_py

    def _coerce_default_py(self, def_py: str, dt: _VType, vt: _VType, *, force_real: bool = False) -> str:
        """Coerce default expression `def_py` (type `dt`) for `real`-valued ops (masking nullable int -> 0.0)."""
        want_real = force_real or vt.is_real_like()
        if not want_real:
            return def_py
        if vt.kind == "vec":
            if dt.kind == "vec" and not dt.sparse:
                return self._coalesce_vec_py(def_py, dt, zero="0.0")
            return def_py
        if dt.nullable:
            return self._as_float_py(def_py, dt)
        if dt.kind != "real":
            return f"float({def_py})"
        return def_py

    def _mask_real_val_py(self, expr_py: str, vt: _VType) -> str:
        """Mask `None -> 0.0` for nullable `real` / `vec of real` values (matching `attend` desugaring)."""
        if not (vt.is_real_like() and vt.nullable):
            return expr_py
        if vt.kind == "vec":
            return self._coalesce_vec_py(expr_py, vt, zero="0.0")
        return self._as_float_py(expr_py, vt)

    def _has_non_unrollable_stateful_vec_of(
        self, expr: Any, env: dict[str, _VType], sints: dict[str, int]
    ) -> bool:
        """Return True if `expr` contains a stateful `vec-of` that cannot be statically unrolled (iterative)."""
        stateful = _SCAN_FORMS | frozenset({"prev", "window", "ngram?"})
        stack: list[tuple[Any, dict[str, _VType], dict[str, int]]] = [(expr, env, sints)]
        while stack:
            cur, cur_e, cur_s = stack.pop()
            if not isinstance(cur, list) or not cur:
                continue
            h = cur[0]
            if h == "?":
                continue
            if h == "define" and len(cur) == 3:
                if self._has_non_unrollable_stateful_vec_of(cur[2], cur_e, cur_s):
                    return True
                cur_e[cur[1]] = self.ti.infer(cur[2], cur_e, cur_s)
                si = self.ti.static_int(cur[2], cur_e, cur_s)
                if si is not None:
                    cur_s[cur[1]] = si
                else:
                    cur_s.pop(cur[1], None)
                continue
            if h in ("let", "let*") and len(cur) >= 3:
                loc_e = dict(cur_e)
                loc_s = dict(cur_s)
                for b in cur[1]:
                    ce = loc_e if h == "let*" else cur_e
                    cs = loc_s if h == "let*" else cur_s
                    if self._has_non_unrollable_stateful_vec_of(b[1], ce, cs):
                        return True
                    loc_e[b[0]] = self.ti.infer(b[1], ce, cs)
                    si = self.ti.static_int(b[1], ce, cs)
                    if si is not None:
                        loc_s[b[0]] = si
                    else:
                        loc_s.pop(b[0], None)
                for e in cur[2:]:
                    stack.append((e, loc_e, loc_s))
                continue
            if h == "vec-of" and len(cur) == 3:
                iv, bnd = cur[1]
                stack.append((bnd, cur_e, cur_s))
                c_val = self.ti.static_int(bnd, cur_e, cur_s)
                unrollable = (
                    c_val is not None
                    and not _mentions_any(bnd, {"n"})
                    and c_val <= 64
                    and _mentions_any(cur[2], {iv})
                )
                if _has_any_form(cur[2], stateful) and not unrollable:
                    return True
                loc_e = dict(cur_e)
                loc_e[iv] = _vt_int(c_val)
                loc_s = dict(cur_s)
                loc_s.pop(iv, None)
                stack.append((cur[2], loc_e, loc_s))
                continue
            for a in cur[1:]:
                if isinstance(a, list):
                    stack.append((a, cur_e, cur_s))
        return False

    def _can_stream(self) -> bool:
        """Return True if the entire program fuses cleanly into one causal streaming loop."""
        if not self.prog.causal:
            return False
        chk_env = dict(self.ti.base_env)
        chk_sints = dict(self.ti.base_sints)
        for stmt in self.prog.body:
            if _has_any_form(stmt, _ATTEND_MACROS | frozenset({"attend", "attend~"})):
                return False
            if _has_stream_dependent_init(stmt):
                return False
            if _has_branch_local_stateful(stmt):
                return False
            if self._has_non_unrollable_stateful_vec_of(stmt, chk_env, chk_sints):
                return False
        return True

    # --- Top-level emit --------------------------------------------------------------------------

    def emit(self) -> str:
        if self._can_stream():
            fn_lines = self._emit_streaming()
        else:
            fn_lines = self._emit_array_ssa()

        parts: list[str] = []
        hdr_tags = [self.prog.arch, f"n={self.prog.n}"]
        if self.prog.tokenizer:
            hdr_tags.append(f"tokenizer={self.prog.tokenizer!r}")
        elif self.prog.vocab is not None:
            hdr_tags.append(f"in={self.prog.vocab}")
        else:
            hdr_tags.append("val")
        if self.prog.bidirectional:
            hdr_tags.append("bidirectional")
        if self.prog.ape:
            hdr_tags.append("ape")
        hdr_tags.append(f"readout={self.prog.readout}")
        parts.append(f"# Detranspiled from shrdlu v4 ({', '.join(hdr_tags)})")

        if self.imports:
            for mod in sorted(self.imports):
                parts.append(f"import {mod}")
            parts.append("")

        if self.include_decorator:
            parts.append("def shrdlu_program(**_kwargs):")
            parts.append("    return lambda fn: fn")
            parts.append("")

        if self.constants:
            for _, line in self.constants:
                parts.append(line)
            parts.append("")

        if self.helpers:
            for h_def in self.helpers:
                parts.append(h_def)
                parts.append("")

        if self.include_decorator:
            parts.append(self._format_decorator())

        parts.extend(fn_lines)
        return "\n".join(parts).rstrip() + "\n"

    def _format_decorator(self) -> str:
        p = self.prog
        args = [f"arch={p.arch!r}", f"n={p.n}"]
        if p.tokenizer is not None:
            args.append(f"tokenizer={p.tokenizer!r}")
        elif p.vocab is not None:
            args.append(f"vocab={p.vocab}")
        else:
            args.append("val=True")

        if p.out_kind == "real":
            args.append("out='real'")
        elif p.out_kind == "labels":
            lbls = tuple(s.lstrip("'") for s in p.out_labels)
            args.append(f"out={lbls!r}")
        elif p.out_kind == "int_none" and p.out is not None:
            args.append(f"out=({p.out - 1}, 'none')")
        elif p.out_kind == "int" and p.out is not None:
            args.append(f"out={p.out}")
        elif p.out_kind == "tokenizer":
            args.append("out=None")

        args.append(f"readout={p.readout!r}")
        if p.arch == "btga":
            if p.bidirectional:
                args.append("bidirectional=True")
            if p.ape:
                args.append("ape=True")
        if p.blocks is not None:
            args.append(f"blocks={p.blocks!r}")
        return f"@shrdlu_program({', '.join(args)})"

    # --- Mode A: Single-pass causal streaming loop -----------------------------------------------

    def _emit_streaming(self) -> list[str]:
        p = self.prog
        env_t = dict(self.ti.base_env)
        sints = dict(self.ti.base_sints)
        env_py: dict[str, str] = {"n": "n"}
        if self.ti.eff_out is not None or self.use_sparse_out:
            env_py["out"] = self._out_expr_py()
        tok_var = "tok" if self.in_param == "tokens" else "x_t"
        self.used_names.add(tok_var)
        if p.vocab is not None or p.tokenizer is not None:
            env_py["in"] = tok_var
        else:
            env_py["x"] = tok_var
        if p.ape:
            env_py["pos"] = "t"

        init_lines: list[str] = []
        step_lines: list[str] = []
        # Map (formatted_expr, bound_free_vars) -> history list var name (when `prev` reads a computed expression)
        hist_vars: dict[tuple[str, tuple[tuple[str, str], ...]], str] = {}
        # Map shrdlu dict name -> (py_dict_var, dict_vtype)
        dict_vars: dict[str, tuple[str, _VType]] = {}

        def _get_hist_for_expr(target_expr: Any, cur_py: dict[str, str], cur_t: dict[str, _VType], cur_s: dict[str, int]) -> tuple[str, _VType]:
            # Fast path: `in` or `x` directly uses the input sequence (when not shadowed)!
            if target_expr == "in" and self.in_param == "tokens" and cur_py.get("in") == tok_var:
                return "tokens", cur_t["in"]
            if target_expr == "x" and self.in_param == "xs" and cur_py.get("x") == tok_var:
                return "xs", cur_t["x"]
            refs = _free_vars(target_expr)
            key = (shrdlu.format_expr(target_expr), tuple(sorted((k, v) for k, v in cur_py.items() if k in refs)))
            vt = self.ti.infer(target_expr, cur_t, cur_s)
            if key not in hist_vars:
                hv = self._fresh_tmp("_hist_")
                init_lines.append(f"{hv} = []")
                val_py = emit_step_expr(target_expr, cur_py, cur_t, cur_s, step_lines)
                step_lines.append(f"{hv}.append({val_py})")
                hist_vars[key] = hv
            return hist_vars[key], vt

        def emit_step_expr(
            expr: Any,
            cur_py: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            out_lines: list[str] | None = None,
            *,
            prefer_name: str | None = None,
        ) -> str:
            buf = step_lines if out_lines is None else out_lines
            # Atoms
            if expr is True or expr == "#t":
                return "True"
            if expr is False or expr == "#f":
                return "False"
            if shrdlu._is_neg_inf(expr):
                return "float('-inf')"
            if _is_num(expr):
                return _fmt_num(expr)
            if asm.is_str_lit(expr):
                s_lit = repr(asm.unquote_str(expr))
                if p.tokenizer is not None and self._int_token_mode:
                    self._use_helper("_tok_id")
                    return f"_tok_id({s_lit})"
                return s_lit
            if shrdlu._is_sym(expr):
                if expr == "'none":
                    return "None"
                if expr in self.label_consts:
                    return self.label_consts[expr]
                return repr(expr)
            if isinstance(expr, str):
                return cur_py.get(expr, expr)
            if not isinstance(expr, list) or not expr:
                return "None"

            h = expr[0]

            # Bindings
            if h in ("let", "let*"):
                lor_m = _match_lorentzian_entropy(expr, self.ti, cur_t, cur_s)
                if lor_m is not None:
                    draft_e, top_v_e = lor_m
                    draft_py = emit_step_expr(draft_e, cur_py, cur_t, cur_s, buf)
                    top_py = emit_step_expr(top_v_e, cur_py, cur_t, cur_s, buf)
                    self._use_helper("_svec_lorentzian_entropy")
                    return f"_svec_lorentzian_entropy({draft_py}, {top_py}, {self._out_expr_py()})"
                loc_py = dict(cur_py)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                saved_dec = self.ti.save_decay_state()
                try:
                    if h == "let":
                        rhs_vals = [emit_step_expr(b[1], cur_py, cur_t, cur_s, buf, prefer_name=b[0]) for b in expr[1]]
                        rhs_ts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                        self.ti.record_let_bindings(expr[1], rhs_ts, env=cur_t, sints=cur_s)
                        for b, rv, rt in zip(expr[1], rhs_vals, rhs_ts):
                            if rt.kind == "dict" and rv in dict_vars:
                                loc_py[b[0]] = rv
                            else:
                                vn = self._alloc_local(b[0])
                                buf.append(f"{vn} = {rv}")
                                loc_py[b[0]] = vn
                                if rt.kind == "dict":
                                    if rv in self._dict_scales:
                                        sc_e = self._dict_scales[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc_e):
                                            self._dict_scales[vn] = sc_e
                                        else:
                                            sc_v = self._fresh_tmp("_dsc_")
                                            buf.append(f"{sc_v} = {sc_e}")
                                            self._dict_scales[vn] = sc_v
                                    if rv in self._dict_modes:
                                        dm_e = self._dict_modes[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dm_e):
                                            self._dict_modes[vn] = dm_e
                                        else:
                                            dm_v = self._fresh_tmp("_dm_")
                                            buf.append(f"{dm_v} = {dm_e}")
                                            self._dict_modes[vn] = dm_v
                                    if rv in self._dict_defaults:
                                        dd_e = self._dict_defaults[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dd_e):
                                            self._dict_defaults[vn] = dd_e
                                        else:
                                            dd_v = self._fresh_tmp("_dd_")
                                            buf.append(f"{dd_v} = {dd_e}")
                                            self._dict_defaults[vn] = dd_v
                            loc_t[b[0]] = rt
                            si = self.ti.static_int(b[1], cur_t, cur_s)
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    else:
                        for b in expr[1]:
                            rt = self.ti.infer(b[1], loc_t, loc_s)
                            rv = emit_step_expr(b[1], loc_py, loc_t, loc_s, buf, prefer_name=b[0])
                            if rt.kind == "dict" and rv in dict_vars:
                                loc_py[b[0]] = rv
                            else:
                                vn = self._alloc_local(b[0])
                                buf.append(f"{vn} = {rv}")
                                loc_py[b[0]] = vn
                                if rt.kind == "dict":
                                    if rv in self._dict_scales:
                                        sc_e = self._dict_scales[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc_e):
                                            self._dict_scales[vn] = sc_e
                                        else:
                                            sc_v = self._fresh_tmp("_dsc_")
                                            buf.append(f"{sc_v} = {sc_e}")
                                            self._dict_scales[vn] = sc_v
                                    if rv in self._dict_modes:
                                        dm_e = self._dict_modes[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dm_e):
                                            self._dict_modes[vn] = dm_e
                                        else:
                                            dm_v = self._fresh_tmp("_dm_")
                                            buf.append(f"{dm_v} = {dm_e}")
                                            self._dict_modes[vn] = dm_v
                                    if rv in self._dict_defaults:
                                        dd_e = self._dict_defaults[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dd_e):
                                            self._dict_defaults[vn] = dd_e
                                        else:
                                            dd_v = self._fresh_tmp("_dd_")
                                            buf.append(f"{dd_v} = {dd_e}")
                                            self._dict_defaults[vn] = dd_v
                            loc_t[b[0]] = rt
                            self.ti.record_binding(b[0], b[1], rt, env=loc_t, sints=loc_s)
                            si = self.ti.static_int(b[1], loc_t, loc_s)
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    res = "None"
                    for e in expr[2:]:
                        res = emit_step_expr(e, loc_py, loc_t, loc_s, buf)
                    return res
                finally:
                    self.ti.restore_decay_state(saved_dec)

            # Local history
            if h == "prev":
                k = self.ti.static_int(expr[2], cur_t, cur_s) if len(expr) >= 3 else 1
                if k == 0:
                    return emit_step_expr(expr[1], cur_py, cur_t, cur_s, buf)
                hlist, src_t = _get_hist_for_expr(expr[1], cur_py, cur_t, cur_s)
                pad_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s, buf) if len(expr) == 4 else self._default_py_expr(src_t)
                k_py = str(k) if k is not None else emit_step_expr(expr[2], cur_py, cur_t, cur_s, buf)
                return f"({hlist}[t - {k_py}] if t >= {k_py} else {pad_py})"

            if h == "window":
                k = self.ti.static_int(expr[1], cur_t, cur_s)
                k_py = str(k) if k is not None else emit_step_expr(expr[1], cur_py, cur_t, cur_s, buf)
                k_py = self._hoist_if_walrus(k_py, buf, indent="")
                hlist, src_t = _get_hist_for_expr(expr[2], cur_py, cur_t, cur_s)
                pad_py = self._default_py_expr(src_t)
                el_py = f"{hlist}[t - _i]"
                if src_t.kind == "real" and src_t.nullable:
                    self._use_helper("_f")
                    el_py = f"_f({el_py})"
                return f"[{el_py} if t >= _i else {pad_py} for _i in range({k_py})]"

            if h == "ngram?":
                pat_e = expr[1]
                hlist, src_t = _get_hist_for_expr(expr[2], cur_py, cur_t, cur_s)
                pat_py = emit_step_expr(pat_e, cur_py, cur_t, cur_s, buf)
                pat_t = self.ti.infer(pat_e, cur_t, cur_s)
                k = pat_t.length
                is_safe_int_lit = (
                    src_t.kind == "int"
                    and isinstance(pat_e, list)
                    and pat_e[:1] == ["vec"]
                    and k is not None
                    and k >= 1
                    and all(
                        (_is_int_lit(e) or asm.is_str_lit(e) or (shrdlu._is_sym(e) and e != "'none"))
                        for e in pat_e[1:]
                    )
                )
                if is_safe_int_lit:
                    return f"(t >= {k - 1} and {hlist}[t - {k - 1} : t + 1] == {pat_py})"
                pad_py = self._default_py_expr(src_t)
                if k is not None and k <= 16:
                    if k == 0:
                        return "True"
                    pv = pat_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", pat_py) else self._fresh_tmp("_pat_")
                    if pv != pat_py:
                        buf.append(f"{pv} = {pat_py}")
                    checks = []
                    for i in range(k):
                        lag = k - 1 - i
                        v_e = f"{hlist}[t]" if lag == 0 else f"({hlist}[t - {lag}] if t >= {lag} else {pad_py})"
                        checks.append(self._eq_expr(v_e, f"{pv}[{i}]", src_t, _VType(pat_t.elem or src_t.kind, nullable=pat_t.nullable)))
                    return "(" + " and ".join(checks) + ")"
                self._use_helper("_ngram_match")
                return f"_ngram_match({hlist}, t, {pat_py}, {pad_py})"

            # Causal scans (always step unconditionally in `step_lines`)
            if h in ("cur-pos", "step-index"):
                return "t"
            if h == "cur-len":
                return "(t + 1)"

            if h == "prefix-sum":
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                v_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "acc")
                if vt.kind == "vec":
                    is_int_vec = vt.elem in ("int", "bool")
                    zero_el = "0" if is_int_vec else "0.0"
                    v_eff = self._coalesce_vec_py(v_py, vt, zero=zero_el)
                    self._use_helper("_vadd")
                    if not vt.sparse and vt.length is None and vt.length_py is None:
                        init_lines.append(f"{sv} = None")
                        vv = self._fresh_tmp("_pv_")
                        step_lines.append(f"{vv} = {v_eff}")
                        step_lines.append(f"if {sv} is None:")
                        step_lines.append(f"    {sv} = [{zero_el}] * len({vv})")
                        step_lines.append(f"{sv} = _vadd({sv}, {vv})")
                    else:
                        if vt.sparse:
                            init_acc = "{}"
                        else:
                            ln_s = str(vt.length) if vt.length is not None else (vt.length_py or "0")
                            init_acc = f"[{zero_el}] * {ln_s}"
                        init_lines.append(f"{sv} = {init_acc}")
                        step_lines.append(f"{sv} = _vadd({sv}, {v_eff})")
                else:
                    is_int_acc = vt.kind in ("int", "bool")
                    init_lines.append(f"{sv} = 0" if is_int_acc else f"{sv} = 0.0")
                    v_eff = self._coalesce_num_py(v_py, vt, zero=("0" if is_int_acc else "0.0"))
                    step_lines.append(f"{sv} += {v_eff}")
                return sv

            if h == "prefix-count":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "cnt")
                init_lines.append(f"{sv} = 0")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} += 1")
                return sv

            if h == "prefix-any?":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "seen")
                init_lines.append(f"{sv} = False")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} = True")
                return sv

            if h == "prefix-parity":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "parity")
                init_lines.append(f"{sv} = False")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} = not {sv}")
                return sv

            if h == "since":
                rst_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "steps")
                init_lines.append(f"{sv} = 0")
                step_lines.append(f"{sv} = 0 if {rst_py} else {sv} + 1")
                return sv

            if h == "latch":
                w_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines)
                if len(expr) == 4:
                    init_t = self.ti.infer(expr[3], cur_t, cur_s)
                    raw_init = emit_step_expr(expr[3], cur_py, cur_t, cur_s, init_lines)
                    if vt.is_real_like() and init_t.nullable:
                        init_py = (
                            self._coalesce_vec_py(raw_init, init_t)
                            if init_t.kind == "vec"
                            else self._coalesce_num_py(raw_init, init_t, zero="0.0")
                        )
                    else:
                        init_py = raw_init
                else:
                    init_py = self._default_py_expr(vt)
                sv = self._alloc_local(prefer_name or "state")
                init_lines.append(f"{sv} = {init_py}")
                step_lines.append(f"if {w_py}:")
                if vt.is_real_like() and vt.nullable:
                    v_eff = (
                        self._coalesce_vec_py(v_py, vt)
                        if vt.kind == "vec"
                        else self._coalesce_num_py(v_py, vt, zero="0.0")
                    )
                    step_lines.append(f"    {sv} = {v_eff}")
                elif vt.kind == "int" and vt.nullable and init_py != "None":
                    lv = self._fresh_tmp("_lv_")
                    step_lines.append(f"    {lv} = {v_py}")
                    step_lines.append(f"    {sv} = {init_py} if {lv} is None else {lv}")
                else:
                    step_lines.append(f"    {sv} = {v_py}")
                return sv

            if h in ("latch~", "ema"):
                gt = self.ti.infer(expr[1], cur_t, cur_s)
                g_py = self._coalesce_num_py(emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines), gt, zero="0.0")
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or ("ema" if h == "ema" else "state"))
                if vt.kind == "vec":
                    v_eff = self._coalesce_vec_py(v_py, vt)
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    if not vt.sparse and vt.length is None and vt.length_py is None:
                        init_lines.append(f"{sv} = None")
                        vv = self._fresh_tmp("_ev_")
                        step_lines.append(f"{vv} = {v_eff}")
                        step_lines.append(f"if {sv} is None:")
                        step_lines.append(f"    {sv} = [0.0] * len({vv})")
                        if h == "ema":
                            step_lines.append(f"{sv} = _vadd(_vmul({sv}, {g_py}), _vmul({vv}, 1.0 - {g_py}))")
                        else:
                            step_lines.append(f"{sv} = _vadd(_vmul({sv}, 1.0 - {g_py}), _vmul({vv}, {g_py}))")
                    else:
                        init_lines.append(
                            f"{sv} = {self._default_py_expr(_vt_vec(vt.length, 'real', sparse=vt.sparse, length_py=vt.length_py))}"
                        )
                        if h == "ema":
                            step_lines.append(f"{sv} = _vadd(_vmul({sv}, {g_py}), _vmul({v_eff}, 1.0 - {g_py}))")
                        else:
                            step_lines.append(f"{sv} = _vadd(_vmul({sv}, 1.0 - {g_py}), _vmul({v_eff}, {g_py}))")
                else:
                    v_eff = self._coalesce_num_py(v_py, vt, zero="0.0")
                    init_lines.append(f"{sv} = 0.0")
                    if h == "ema":
                        step_lines.append(f"{sv} = {g_py} * {sv} + (1.0 - {g_py}) * {v_eff}")
                    else:
                        step_lines.append(f"{sv} = (1.0 - {g_py}) * {sv} + {g_py} * {v_eff}")
                return sv

            if h in ("scan", "scan~"):
                dt_s = self.ti.infer(expr[1], cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                res_t = self.ti.infer(expr, cur_t, cur_s)
                is_int_out = (res_t.kind == "int") or (res_t.kind == "vec" and res_t.elem == "int")
                raw_d_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                if is_int_out:
                    d_py = self._coalesce_num_py(raw_d_py, dt_s, zero="0")
                else:
                    d_py = self._as_float_py(raw_d_py, dt_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines)
                sv = self._alloc_local(prefer_name or "scan_s")
                dyn_lazy = (
                    len(expr) == 3
                    and vt.kind == "vec"
                    and not res_t.sparse
                    and res_t.length is None
                    and res_t.length_py is None
                )
                zero_el = "0" if is_int_out else "0.0"
                if len(expr) == 4:
                    init_t = self.ti.infer(expr[3], cur_t, cur_s)
                    raw_init = emit_step_expr(expr[3], cur_py, cur_t, cur_s, init_lines)
                    if init_t.kind == "vec":
                        init_py = self._coalesce_vec_py(raw_init, init_t, zero=zero_el)
                    elif is_int_out:
                        init_py = self._coalesce_num_py(raw_init, init_t, zero="0")
                    else:
                        init_py = self._as_float_py(raw_init, init_t)
                elif dyn_lazy:
                    init_py = "None"
                elif res_t.kind == "vec":
                    if res_t.sparse:
                        init_py = "{}"
                    else:
                        ln_s = str(res_t.length) if res_t.length is not None else (res_t.length_py or "0")
                        init_py = f"[{zero_el}] * {ln_s}"
                elif res_t.kind == "int":
                    init_py = "0"
                else:
                    init_py = "0.0"
                init_lines.append(f"{sv} = {init_py}")
                if vt.kind == "vec":
                    v_eff = self._coalesce_vec_py(v_py, vt, zero=zero_el)
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    if dyn_lazy:
                        vv = self._fresh_tmp("_sv_")
                        step_lines.append(f"{vv} = {v_eff}")
                        step_lines.append(f"if {sv} is None:")
                        step_lines.append(f"    {sv} = [{zero_el}] * len({vv})")
                        step_lines.append(f"{sv} = _vadd(_vmul({sv}, {d_py}), {vv})")
                    else:
                        step_lines.append(f"{sv} = _vadd(_vmul({sv}, {d_py}), {v_eff})")
                else:
                    v_eff = (
                        self._coalesce_num_py(v_py, vt, zero="0")
                        if is_int_out
                        else self._as_float_py(v_py, vt)
                    )
                    step_lines.append(f"{sv} = {d_py} * {sv} + {v_eff}")
                return sv

            if h == "scan-group":
                grp = expr[1]
                et = self.ti.infer(expr[2], cur_t, cur_s)
                e_py = self._coalesce_num_py(emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines), et, zero="0")
                if len(expr) == 4:
                    it_g = self.ti.infer(expr[3], cur_t, cur_s)
                    init_py = self._coalesce_num_py(emit_step_expr(expr[3], cur_py, cur_t, cur_s, init_lines), it_g, zero="0")
                else:
                    init_py = "0"
                sv = self._alloc_local(prefer_name or "g_state")
                if grp == "s3-mul":
                    self._use_helper("s3_mul")
                    init_lines.append(f"{sv} = {init_py}")
                    step_lines.append(f"{sv} = s3_mul({sv}, {e_py})")
                elif grp == "d4-mul":
                    self._use_helper("d4_mul")
                    init_lines.append(f"{sv} = {init_py}")
                    step_lines.append(f"{sv} = d4_mul({sv}, {e_py})")
                elif isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                    mod_p = self.ti.static_int(grp[1], cur_t, cur_s)
                    mod_py = (
                        str(mod_p)
                        if mod_p is not None
                        else (self.ti.static_int_py(grp[1], cur_t, cur_s) or emit_step_expr(grp[1], cur_py, cur_t, cur_s, step_lines))
                    )
                    init_lines.append(f"{sv} = ({init_py}) % {mod_py}")
                    step_lines.append(f"{sv} = ({sv} + {e_py}) % {mod_py}")
                return sv

            if h in ("scan-dict", "scan-dict~"):
                dt = self.ti.infer(expr, cur_t, cur_s)
                dec_t = self.ti.infer(expr[1], cur_t, cur_s)
                dec_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                kt = self.ti.infer(expr[2], cur_t, cur_s)
                k_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines)
                vt = self.ti.infer(expr[3], cur_t, cur_s)
                v_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s, step_lines)
                mode = dt.dict_mode
                use_real = dt.dict_val is not None and dt.dict_val.is_real_like()
                promote_bool = (
                    (not use_real)
                    and dt.dict_val is not None
                    and (
                        (vt.kind == "bool" and dt.dict_val.kind == "int")
                        or (vt.kind == "vec" and vt.elem == "bool" and dt.dict_val.elem == "int")
                    )
                )
                dv = self._alloc_local(prefer_name or "mem")
                init_lines.append(f"{dv} = {{}}")
                dict_vars[dv] = (dv, dt)
                scale_var: str | None = None
                if use_real and dec_py not in ("1", "1.0"):
                    scale_var = self._fresh_tmp("_sc_")
                    init_lines.append(f"{scale_var} = 1.0")
                    self._dict_scales[dv] = scale_var
                self._emit_dict_update_lines(
                    step_lines,
                    dv,
                    dec_py,
                    k_py,
                    kt,
                    v_py,
                    vt,
                    mode,
                    indent="",
                    use_real=use_real,
                    dec_nullable=dec_t.nullable,
                    scale_var=scale_var,
                    promote_bool=promote_bool,
                )
                return dv

            if h == "dict-lookup":
                kt = self.ti.infer(expr[1], cur_t, cur_s)
                k_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s, step_lines)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s, step_lines)
                qt = self.ti.infer(expr[3], cur_t, cur_s)
                q_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s, buf)
                use_real_dl = vt.is_real_like()
                if len(expr) == 5:
                    def_t = self.ti.infer(expr[4], cur_t, cur_s)
                    raw_def = emit_step_expr(expr[4], cur_py, cur_t, cur_s, buf)
                    if use_real_dl and def_t.nullable:
                        def_py = (
                            self._coalesce_vec_py(raw_def, def_t)
                            if def_t.kind == "vec"
                            else self._coalesce_num_py(raw_def, def_t, zero="0.0")
                        )
                    else:
                        def_py = raw_def
                else:
                    def_py = self._default_py_expr(vt)
                dv = self._alloc_local("mem")
                init_lines.append(f"{dv} = {{}}")
                self._emit_dict_update_lines(
                    step_lines, dv, "1", k_py, kt, v_py, vt, "overwrite", indent="", use_real=use_real_dl
                )
                return self._emit_dict_read_expr(
                    dv, q_py, qt, def_py, vt, "overwrite", out_lines=buf, indent=""
                )

            # Local scalar/vector/control ops
            def _step_rec(
                sub_e: Any,
                sub_py: dict[str, str],
                sub_t: dict[str, _VType],
                sub_s: dict[str, int],
                sub_buf: list[str] = buf,
            ) -> str:
                return emit_step_expr(sub_e, sub_py, sub_t, sub_s, sub_buf)

            return self._emit_local_expr(expr, cur_py, cur_t, cur_s, _step_rec, buf, indent="")

        # Lower body statements
        last_py = "None"
        for i, stmt in enumerate(p.body):
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
                name, rhs = stmt[1], stmt[2]
                rt = self.ti.infer(rhs, env_t, sints)
                val_py = emit_step_expr(rhs, env_py, env_t, sints, prefer_name=name)
                if rt.kind == "dict" and val_py in dict_vars:
                    env_py[name] = val_py
                elif val_py == _raw_sanitize(name) and val_py in self.used_names:
                    env_py[name] = val_py
                else:
                    vn = self._alloc_local(name)
                    gloss = f"  # {self.glosses[name]}" if name in self.glosses else ""
                    step_lines.append(f"{vn} = {val_py}{gloss}")
                    env_py[name] = vn
                    if rt.kind == "dict":
                        if val_py in self._dict_scales:
                            sc_e = self._dict_scales[val_py]
                            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc_e):
                                self._dict_scales[vn] = sc_e
                            else:
                                sc_v = self._fresh_tmp("_dsc_")
                                step_lines.append(f"{sc_v} = {sc_e}")
                                self._dict_scales[vn] = sc_v
                        if val_py in self._dict_modes:
                            dm_e = self._dict_modes[val_py]
                            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dm_e):
                                self._dict_modes[vn] = dm_e
                            else:
                                dm_v = self._fresh_tmp("_dm_")
                                step_lines.append(f"{dm_v} = {dm_e}")
                                self._dict_modes[vn] = dm_v
                        if val_py in self._dict_defaults:
                            dd_e = self._dict_defaults[val_py]
                            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dd_e):
                                self._dict_defaults[vn] = dd_e
                            else:
                                dd_v = self._fresh_tmp("_dd_")
                                step_lines.append(f"{dd_v} = {dd_e}")
                                self._dict_defaults[vn] = dd_v
                env_t[name] = rt
                self.ti.record_binding(name, rhs, rt, env=env_t, sints=sints)
                si = self.ti.static_int(rhs, env_t, sints)
                if si is not None:
                    sints[name] = si
                else:
                    sints.pop(name, None)
            else:
                last_py = emit_step_expr(stmt, env_py, env_t, sints)

        lines: list[str] = [f"def {self.func_name}({self.in_param}):"]
        lines.append(f"    n = len({self.in_param})")
        for il in init_lines:
            lines.append(f"    {il}")
        if p.readout == "all":
            lines.append("    outputs = []")
        else:
            lines.append("    result = None")
        lines.append(f"    for t, {tok_var} in enumerate({self.in_param}):")
        for sl in step_lines:
            lines.append(f"        {sl}")
        if p.readout == "all":
            lines.append(f"        outputs.append({last_py})")
            lines.append("    return outputs")
        else:
            lines.append(f"        result = {last_py}")
            lines.append("    return result")
        return lines

    # --- Mode B: Sequence-array SSA (supports attend, nested attend, hybrid, bidirectional) --------

    def _emit_array_ssa(self) -> list[str]:
        p = self.prog
        env_t = dict(self.ti.base_env)
        sints = dict(self.ti.base_sints)
        env_streams: dict[str, str] = {}
        if p.vocab is not None or p.tokenizer is not None:
            env_streams["in"] = "tokens"
        else:
            env_streams["x"] = "xs"

        body_lines: list[str] = [f"def {self.func_name}({self.in_param}):", f"    n = len({self.in_param})"]
        if p.ape:
            env_streams["pos"] = "_pos"
            body_lines.append("    _pos = list(range(n))")

        def emit_stream(
            expr: Any,
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
            """Emit statements producing a length-`n` list (stream) for `expr`, returning its var name."""
            # Already a bound stream identifier?
            if isinstance(expr, str) and expr in cur_streams:
                return cur_streams[expr]

            # Top-level bindings `let` / `let*`
            if isinstance(expr, list) and expr and expr[0] in ("let", "let*"):
                lor_m = _match_lorentzian_entropy(expr, self.ti, cur_t, cur_s)
                if lor_m is not None:
                    draft_e, top_v_e = lor_m
                    draft_s = emit_stream(draft_e, cur_streams, cur_t, cur_s)
                    top_s = emit_stream(top_v_e, cur_streams, cur_t, cur_s)
                    self._use_helper("_svec_lorentzian_entropy")
                    out_v = self._alloc_local(prefer_name or "draft_entropy")
                    body_lines.append(
                        f"    {out_v} = [_svec_lorentzian_entropy({draft_s}[t], {top_s}[t], {self._out_expr_py()}) for t in range(n)]"
                    )
                    return out_v
                loc_st = dict(cur_streams)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                saved_dec = self.ti.save_decay_state()
                try:
                    if expr[0] == "let":
                        snames = [emit_stream(b[1], cur_streams, cur_t, cur_s, prefer_name=b[0]) for b in expr[1]]
                        sts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                        self.ti.record_let_bindings(expr[1], sts, env=cur_t, sints=cur_s)
                        for b, sn, st in zip(expr[1], snames, sts):
                            loc_st[b[0]] = sn
                            loc_t[b[0]] = st
                            si = self.ti.static_int(b[1], cur_t, cur_s)
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    else:
                        for b in expr[1]:
                            st = self.ti.infer(b[1], loc_t, loc_s)
                            sn = emit_stream(b[1], loc_st, loc_t, loc_s, prefer_name=b[0])
                            loc_st[b[0]] = sn
                            loc_t[b[0]] = st
                            self.ti.record_binding(b[0], b[1], st, env=loc_t, sints=loc_s)
                            si = self.ti.static_int(b[1], loc_t, loc_s)
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    res = ""
                    for e in expr[2:]:
                        res = emit_stream(e, loc_st, loc_t, loc_s, prefer_name=prefer_name)
                    return res
                finally:
                    self.ti.restore_decay_state(saved_dec)

            # Dedicated clean stream lowerings for high-level sequence macros & core forms
            if isinstance(expr, list) and expr:
                h = expr[0]

                if h == "prev":
                    k = self.ti.static_int(expr[2], cur_t, cur_s) if len(expr) >= 3 else 1
                    src_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                    if k == 0:
                        return src_s
                    src_t = self.ti.infer(expr[1], cur_t, cur_s)
                    out_v = self._alloc_local(prefer_name or "prev_v")
                    k_lines: list[str] = []
                    k_py = str(k) if k is not None else emit_scalar_at(expr[2], "t", {}, cur_streams, cur_t, cur_s, k_lines)
                    pad_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                    pad_at = f"{pad_s}[t]" if pad_s is not None else self._default_py_expr(src_t)
                    if k_lines:
                        body_lines.append(f"    {out_v} = []")
                        body_lines.append("    for t in range(n):")
                        for kl in k_lines:
                            body_lines.append(f"        {kl}")
                        body_lines.append(f"        {out_v}.append({src_s}[t - {k_py}] if t >= {k_py} else {pad_at})")
                    else:
                        body_lines.append(f"    {out_v} = [{src_s}[t - {k_py}] if t >= {k_py} else {pad_at} for t in range(n)]")
                    return out_v

                if h == "window":
                    k = self.ti.static_int(expr[1], cur_t, cur_s)
                    k_lines = []
                    k_py = str(k) if k is not None else emit_scalar_at(expr[1], "t", {}, cur_streams, cur_t, cur_s, k_lines)
                    k_py = self._hoist_if_walrus(k_py, k_lines, indent="")
                    src_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    src_t = self.ti.infer(expr[2], cur_t, cur_s)
                    pad_py = self._default_py_expr(src_t)
                    el_py = f"{src_s}[t - _i]"
                    if src_t.kind == "real" and src_t.nullable:
                        self._use_helper("_f")
                        el_py = f"_f({el_py})"
                    out_v = self._alloc_local(prefer_name or "win")
                    if k_lines:
                        body_lines.append(f"    {out_v} = []")
                        body_lines.append("    for t in range(n):")
                        for kl in k_lines:
                            body_lines.append(f"        {kl}")
                        body_lines.append(
                            f"        {out_v}.append([{el_py} if t >= _i else {pad_py} for _i in range({k_py})])"
                        )
                    else:
                        body_lines.append(
                            f"    {out_v} = [[{el_py} if t >= _i else {pad_py} for _i in range({k_py})] for t in range(n)]"
                        )
                    return out_v

                if h == "ngram?":
                    pat_e = expr[1]
                    pat_t = self.ti.infer(pat_e, cur_t, cur_s)
                    src_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    src_t = self.ti.infer(expr[2], cur_t, cur_s)
                    pad_py = self._default_py_expr(src_t)
                    out_v = self._alloc_local(prefer_name or "ngram_q")
                    k = pat_t.length
                    is_safe_int_lit = (
                        src_t.kind == "int"
                        and isinstance(pat_e, list)
                        and pat_e[:1] == ["vec"]
                        and k is not None
                        and k >= 1
                        and all(
                            (_is_int_lit(e) or asm.is_str_lit(e) or (shrdlu._is_sym(e) and e != "'none"))
                            for e in pat_e[1:]
                        )
                    )
                    if is_safe_int_lit:
                        pat_lines: list[str] = []
                        pat_lit = emit_scalar_at(pat_e, "t", {}, cur_streams, cur_t, cur_s, pat_lines)
                        for pl in pat_lines:
                            body_lines.append(f"    {pl}")
                        body_lines.append(
                            f"    {out_v} = [(t >= {k - 1} and {src_s}[t - {k - 1} : t + 1] == {pat_lit}) for t in range(n)]"
                        )
                        return out_v
                    if k is not None and k <= 16:
                        if k == 0:
                            body_lines.append(f"    {out_v} = [True for t in range(n)]")
                            return out_v
                        pat_s = emit_stream(pat_e, cur_streams, cur_t, cur_s)
                        checks = []
                        el_t = _VType(pat_t.elem or src_t.kind, nullable=pat_t.nullable)
                        for i in range(k):
                            lag = k - 1 - i
                            v_e = f"{src_s}[t]" if lag == 0 else f"({src_s}[t - {lag}] if t >= {lag} else {pad_py})"
                            checks.append(self._eq_expr(v_e, f"{pat_s}[t][{i}]", src_t, el_t))
                        body_lines.append(f"    {out_v} = [(" + " and ".join(checks) + ") for t in range(n)]")
                        return out_v
                    pat_s = emit_stream(pat_e, cur_streams, cur_t, cur_s)
                    self._use_helper("_ngram_match")
                    body_lines.append(
                        f"    {out_v} = [_ngram_match({src_s}, t, {pat_s}[t], {pad_py}) for t in range(n)]"
                    )
                    return out_v

                if h in ("cur-pos", "step-index"):
                    out_v = self._alloc_local(prefer_name or "pos_s")
                    body_lines.append(f"    {out_v} = list(range(n))")
                    return out_v

                if h == "ptr-hop":
                    k = self.ti.static_int(expr[1], cur_t, cur_s)
                    ptr_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    nxt_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                    out_v = self._alloc_local(prefer_name or "hop")
                    body_lines.append(f"    {out_v} = list({ptr_s})")
                    if k is not None and k > 0:
                        if p.bidirectional:
                            body_lines.append(f"    for _ in range({k}):")
                            body_lines.append(
                                f"        {out_v} = [{nxt_s}[idx] if (idx is not None and 0 <= idx < n) else None for idx in {out_v}]"
                            )
                        else:
                            # Exact causal pointer-doubling unrolled at compile time (matches `check.py:_expand_ptr_hop`)
                            fn_v = nxt_s
                            rem = k
                            while rem > 0:
                                if rem & 1:
                                    body_lines.append(
                                        f"    {out_v} = [{fn_v}[idx] if (idx is not None and 0 <= idx <= t) else None for t, idx in enumerate({out_v})]"
                                    )
                                rem >>= 1
                                if rem > 0:
                                    nxt_fn = self._fresh_tmp("_fn_")
                                    body_lines.append(
                                        f"    {nxt_fn} = [{fn_v}[idx] if (idx is not None and 0 <= idx <= t) else None for t, idx in enumerate({fn_v})]"
                                    )
                                    fn_v = nxt_fn
                    elif k is None:
                        k_lines_ph: list[str] = []
                        k_py = emit_scalar_at(expr[1], "0", {}, cur_streams, cur_t, cur_s, k_lines_ph)
                        for kl in k_lines_ph:
                            body_lines.append(f"    {kl}")
                        fn_v = self._fresh_tmp("_fn_")
                        rem_v = self._fresh_tmp("_rem_")
                        if p.bidirectional:
                            body_lines.extend([
                                f"    {fn_v} = list({nxt_s})",
                                f"    {rem_v} = {k_py}",
                                f"    while {rem_v} > 0:",
                                f"        if {rem_v} & 1:",
                                f"            {out_v} = [{fn_v}[idx] if (idx is not None and 0 <= idx < n) else None for idx in {out_v}]",
                                f"        {rem_v} >>= 1",
                                f"        if {rem_v} > 0:",
                                f"            {fn_v} = [{fn_v}[idx] if (idx is not None and 0 <= idx < n) else None for idx in {fn_v}]",
                            ])
                        else:
                            body_lines.extend([
                                f"    {fn_v} = list({nxt_s})",
                                f"    {rem_v} = {k_py}",
                                f"    while {rem_v} > 0:",
                                f"        if {rem_v} & 1:",
                                f"            {out_v} = [{fn_v}[idx] if (idx is not None and 0 <= idx <= t) else None for t, idx in enumerate({out_v})]",
                                f"        {rem_v} >>= 1",
                                f"        if {rem_v} > 0:",
                                f"            {fn_v} = [{fn_v}[idx] if (idx is not None and 0 <= idx <= j) else None for j, idx in enumerate({fn_v})]",
                            ])
                    return out_v

                if h in ("scan", "scan~", "prefix-sum", "prefix-count", "prefix-any?", "prefix-parity", "since", "latch", "latch~", "ema", "scan-group"):
                    return emit_scan_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h in ("scan-dict", "scan-dict~"):
                    return emit_scan_dict_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h == "dict-lookup":
                    k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                    kt = self.ti.infer(expr[1], cur_t, cur_s)
                    v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    vt = self.ti.infer(expr[2], cur_t, cur_s)
                    q_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                    qt = self.ti.infer(expr[3], cur_t, cur_s)
                    def_s = emit_stream(expr[4], cur_streams, cur_t, cur_s) if len(expr) == 5 else None
                    def_t = self.ti.infer(expr[4], cur_t, cur_s) if len(expr) == 5 else None
                    out_v = self._alloc_local(prefer_name or "dlookup")
                    dv = self._fresh_tmp("_mem_")
                    use_real_dl = vt.is_real_like()
                    if def_s is not None:
                        if use_real_dl and def_t is not None and def_t.nullable:
                            def_at = (
                                self._coalesce_vec_py(f"{def_s}[t]", def_t)
                                if def_t.kind == "vec"
                                else self._coalesce_num_py(f"{def_s}[t]", def_t, zero="0.0")
                            )
                        else:
                            def_at = f"{def_s}[t]"
                    else:
                        def_at = self._default_py_expr(vt)
                    body_lines.append(f"    {out_v} = []")
                    body_lines.append(f"    {dv} = {{}}")
                    body_lines.append("    for t in range(n):")
                    self._emit_dict_update_lines(
                        body_lines, dv, "1", f"{k_s}[t]", kt, f"{v_s}[t]", vt, "overwrite",
                        indent="        ", use_real=use_real_dl,
                    )
                    read_e = self._emit_dict_read_expr(
                        dv, f"{q_s}[t]", qt, def_at, vt, "overwrite", out_lines=body_lines, indent="        "
                    )
                    body_lines.append(f"        {out_v}.append({read_e})")
                    return out_v

                # Fuse inline `(ref (scan-dict[~] ...) q [def])` into a single O(T) loop without `dict(_mem_)` snapshots!
                if h == "ref" and len(expr) in (3, 4) and isinstance(expr[1], list) and expr[1][:1] in (["scan-dict"], ["scan-dict~"]):
                    sd_e = expr[1]
                    dt = self.ti.infer(sd_e, cur_t, cur_s)
                    dec_t = self.ti.infer(sd_e[1], cur_t, cur_s)
                    d_s = emit_stream(sd_e[1], cur_streams, cur_t, cur_s)
                    k_s = emit_stream(sd_e[2], cur_streams, cur_t, cur_s)
                    kt = self.ti.infer(sd_e[2], cur_t, cur_s)
                    v_s = emit_stream(sd_e[3], cur_streams, cur_t, cur_s)
                    vt = self.ti.infer(sd_e[3], cur_t, cur_s)
                    q_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    qt = self.ti.infer(expr[2], cur_t, cur_s)
                    def_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                    out_v = self._alloc_local(prefer_name or "dref")
                    dv = self._fresh_tmp("_mem_")
                    use_real = dt.dict_val is not None and dt.dict_val.is_real_like()
                    out_vt = dt.dict_val or vt
                    promote_bool = (
                        (not use_real)
                        and dt.dict_val is not None
                        and (
                            (vt.kind == "bool" and dt.dict_val.kind == "int")
                            or (vt.kind == "vec" and vt.elem == "bool" and dt.dict_val.elem == "int")
                        )
                    )
                    def_t = self.ti.infer(expr[3], cur_t, cur_s) if len(expr) == 4 else None
                    def_at = (
                        self._coerce_default_py(f"{def_s}[t]", def_t, out_vt)
                        if (def_s is not None and def_t is not None)
                        else self._default_py_expr(out_vt)
                    )
                    dec_const_one = sd_e[1] in (1, 1.0)
                    scale_var: str | None = None
                    body_lines.append(f"    {out_v} = []")
                    body_lines.append(f"    {dv} = {{}}")
                    if use_real and not dec_const_one:
                        scale_var = self._fresh_tmp("_sc_")
                        body_lines.append(f"    {scale_var} = 1.0")
                    body_lines.append("    for t in range(n):")
                    self._emit_dict_update_lines(
                        body_lines,
                        dv,
                        "1" if dec_const_one else f"{d_s}[t]",
                        f"{k_s}[t]",
                        kt,
                        f"{v_s}[t]",
                        vt,
                        dt.dict_mode,
                        indent="        ",
                        use_real=use_real,
                        dec_nullable=dec_t.nullable,
                        scale_var=scale_var,
                        promote_bool=promote_bool,
                    )
                    read_e = self._emit_dict_read_expr(
                        dv,
                        f"{q_s}[t]",
                        qt,
                        def_at,
                        out_vt,
                        dt.dict_mode,
                        scale_var=scale_var,
                        out_lines=body_lines,
                        indent="        ",
                    )
                    body_lines.append(f"        {out_v}.append({read_e})")
                    return out_v

                if h in _ATTEND_MACROS:
                    return emit_attend_macro_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h in ("attend", "attend~"):
                    return emit_attend_core_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

            # General expression: hoist any non-local subexpressions into streams, then evaluate per `t`!
            pre_map: dict[int, str] = {}
            _hoist_nonlocal(expr, set(), cur_streams, cur_t, cur_s, pre_map)
            out_v = self._alloc_local(prefer_name or "s")
            sub_lines: list[str] = []
            val_e = emit_scalar_at(expr, "t", {}, cur_streams, cur_t, cur_s, sub_lines, pre_map=pre_map)
            sc_e = self._dict_scales.get(val_e)
            dm_e = self._dict_modes.get(val_e)
            dd_e = self._dict_defaults.get(val_e)
            if not sub_lines and sc_e is None and dm_e is None and dd_e is None:
                body_lines.append(f"    {out_v} = [{val_e} for t in range(n)]")
            else:
                body_lines.append(f"    {out_v} = []")
                sc_s: str | None = None
                dm_s: str | None = None
                dd_s: str | None = None
                if sc_e is not None:
                    sc_s = self._fresh_tmp("_sc_hist_")
                    body_lines.append(f"    {sc_s} = []")
                    self._dict_scale_streams[out_v] = sc_s
                if dm_e is not None:
                    dm_s = self._fresh_tmp("_dm_hist_")
                    body_lines.append(f"    {dm_s} = []")
                    self._dict_mode_streams[out_v] = dm_s
                if dd_e is not None:
                    dd_s = self._fresh_tmp("_dd_hist_")
                    body_lines.append(f"    {dd_s} = []")
                    self._dict_default_streams[out_v] = dd_s
                body_lines.append("    for t in range(n):")
                for sl in sub_lines:
                    body_lines.append(f"        {sl}")
                body_lines.append(f"        {out_v}.append({val_e})")
                if sc_s is not None and sc_e is not None:
                    body_lines.append(f"        {sc_s}.append({sc_e})")
                if dm_s is not None and dm_e is not None:
                    body_lines.append(f"        {dm_s}.append({dm_e})")
                if dd_s is not None and dd_e is not None:
                    body_lines.append(f"        {dd_s}.append({dd_e})")
            return out_v

        def emit_scan_stream(
            expr: list[Any],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
            h = expr[0]
            out_v = self._alloc_local(prefer_name or _raw_sanitize(h))
            st_v = self._fresh_tmp("_st_")
            if h == "prefix-sum":
                v_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                body_lines.append(f"    {out_v} = []")
                if vt.kind == "vec":
                    is_int_vec = vt.elem in ("int", "bool")
                    zero_el = "0" if is_int_vec else "0.0"
                    if vt.sparse:
                        init_acc = "{}"
                    elif vt.length is None and vt.length_py is None:
                        init_acc = f"([{zero_el}] * len({v_s}[0]) if n > 0 else [])"
                    else:
                        ln_s = str(vt.length) if vt.length is not None else (vt.length_py or "0")
                        init_acc = f"[{zero_el}] * {ln_s}"
                    v_at = self._coalesce_vec_py(f"{v_s}[t]", vt, zero=zero_el)
                    body_lines.append(f"    {st_v} = {init_acc}")
                    self._use_helper("_vadd")
                    body_lines.append("    for t in range(n):")
                    body_lines.append(f"        {st_v} = _vadd({st_v}, {v_at})")
                    body_lines.append(f"        {out_v}.append({st_v})")
                else:
                    is_int_acc = vt.kind in ("int", "bool")
                    v_at = self._coalesce_num_py(f"{v_s}[t]", vt, zero=("0" if is_int_acc else "0.0"))
                    body_lines.append(f"    {st_v} = 0" if is_int_acc else f"    {st_v} = 0.0")
                    body_lines.append("    for t in range(n):")
                    body_lines.append(f"        {st_v} += {v_at}")
                    body_lines.append(f"        {out_v}.append({st_v})")
                return out_v

            if h == "prefix-count":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.extend([
                    f"    {out_v} = []",
                    f"    {st_v} = 0",
                    "    for t in range(n):",
                    f"        if {p_s}[t]:",
                    f"            {st_v} += 1",
                    f"        {out_v}.append({st_v})",
                ])
                return out_v

            if h == "prefix-any?":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.extend([
                    f"    {out_v} = []",
                    f"    {st_v} = False",
                    "    for t in range(n):",
                    f"        if {p_s}[t]:",
                    f"            {st_v} = True",
                    f"        {out_v}.append({st_v})",
                ])
                return out_v

            if h == "prefix-parity":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.extend([
                    f"    {out_v} = []",
                    f"    {st_v} = False",
                    "    for t in range(n):",
                    f"        if {p_s}[t]:",
                    f"            {st_v} = not {st_v}",
                    f"        {out_v}.append({st_v})",
                ])
                return out_v

            if h == "since":
                r_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.extend([
                    f"    {out_v} = []",
                    f"    {st_v} = 0",
                    "    for t in range(n):",
                    f"        {st_v} = 0 if {r_s}[t] else {st_v} + 1",
                    f"        {out_v}.append({st_v})",
                ])
                return out_v

            if h == "latch":
                w_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                init_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                init_t = self.ti.infer(expr[3], cur_t, cur_s) if len(expr) == 4 else None
                def_py = self._default_py_expr(vt)
                v_at = f"{v_s}[t]"
                if vt.is_real_like() and vt.nullable:
                    v_at = (
                        self._coalesce_vec_py(v_at, vt)
                        if vt.kind == "vec"
                        else self._coalesce_num_py(v_at, vt, zero="0.0")
                    )
                if init_s is not None and not _is_const_init(expr[3]):
                    init_at = f"{init_s}[t]"
                    if vt.is_real_like() and init_t is not None and init_t.nullable:
                        init_at = (
                            self._coalesce_vec_py(init_at, init_t)
                            if init_t.kind == "vec"
                            else self._coalesce_num_py(init_at, init_t, zero="0.0")
                        )
                    has_v = self._fresh_tmp("_has_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {st_v} = {def_py}",
                        f"    {has_v} = False",
                        "    for t in range(n):",
                        f"        if {w_s}[t]:",
                    ])
                    if vt.kind == "int" and vt.nullable:
                        body_lines.extend([
                            f"            if {v_s}[t] is None:",
                            f"                {has_v} = False",
                            "            else:",
                            f"                {st_v} = {v_s}[t]",
                            f"                {has_v} = True",
                        ])
                    else:
                        body_lines.extend([
                            f"            {st_v} = {v_at}",
                            f"            {has_v} = True",
                        ])
                    body_lines.append(f"        {out_v}.append({st_v} if {has_v} else {init_at})")
                else:
                    if init_s is not None:
                        init_0 = f"{init_s}[0]"
                        if vt.is_real_like() and init_t is not None and init_t.nullable:
                            init_0 = (
                                self._coalesce_vec_py(init_0, init_t)
                                if init_t.kind == "vec"
                                else self._coalesce_num_py(init_0, init_t, zero="0.0")
                            )
                        init_py = f"({init_0} if n > 0 else {def_py})"
                    else:
                        init_py = def_py
                    if vt.kind == "int" and vt.nullable and init_s is not None:
                        init_v = self._fresh_tmp("_init_")
                        body_lines.extend([
                            f"    {out_v} = []",
                            f"    {init_v} = {init_py}",
                            f"    {st_v} = {init_v}",
                            "    for t in range(n):",
                            f"        if {w_s}[t]:",
                            f"            {st_v} = {init_v} if {v_s}[t] is None else {v_s}[t]",
                            f"        {out_v}.append({st_v})",
                        ])
                    else:
                        body_lines.extend([
                            f"    {out_v} = []",
                            f"    {st_v} = {init_py}",
                            "    for t in range(n):",
                            f"        if {w_s}[t]:",
                            f"            {st_v} = {v_at}",
                            f"        {out_v}.append({st_v})",
                        ])
                return out_v

            if h in ("latch~", "ema"):
                g_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                gt = self.ti.infer(expr[1], cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                g_at = self._coalesce_num_py(f"{g_s}[t]", gt, zero="0.0")
                body_lines.append(f"    {out_v} = []")
                if vt.kind == "vec":
                    if not vt.sparse and vt.length is None:
                        init_acc = f"([0.0] * len({v_s}[0]) if n > 0 else [])"
                    else:
                        init_acc = self._default_py_expr(
                            _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py)
                        )
                    v_at = self._coalesce_vec_py(f"{v_s}[t]", vt)
                    body_lines.append(f"    {st_v} = {init_acc}")
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    body_lines.append("    for t in range(n):")
                    if h == "ema":
                        body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, {g_at}), _vmul({v_at}, 1.0 - {g_at}))")
                    else:
                        body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, 1.0 - {g_at}), _vmul({v_at}, {g_at}))")
                    body_lines.append(f"        {out_v}.append({st_v})")
                else:
                    v_at = self._coalesce_num_py(f"{v_s}[t]", vt, zero="0.0")
                    body_lines.append(f"    {st_v} = 0.0")
                    body_lines.append("    for t in range(n):")
                    if h == "ema":
                        body_lines.append(f"        {st_v} = {g_at} * {st_v} + (1.0 - {g_at}) * {v_at}")
                    else:
                        body_lines.append(f"        {st_v} = (1.0 - {g_at}) * {st_v} + {g_at} * {v_at}")
                    body_lines.append(f"        {out_v}.append({st_v})")
                return out_v

            if h in ("scan", "scan~"):
                d_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                dt_s = self.ti.infer(expr[1], cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                res_t = self.ti.infer(expr, cur_t, cur_s)
                is_int_out = (res_t.kind == "int") or (res_t.kind == "vec" and res_t.elem == "int")
                zero_el = "0" if is_int_out else "0.0"
                init_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                init_t = self.ti.infer(expr[3], cur_t, cur_s) if len(expr) == 4 else None
                if res_t.kind == "vec":
                    if res_t.sparse:
                        fallback = "{}"
                    elif res_t.length is None and res_t.length_py is None:
                        fallback = f"([{zero_el}] * len({v_s}[0]) if n > 0 else [])"
                    else:
                        ln_s = str(res_t.length) if res_t.length is not None else (res_t.length_py or "0")
                        fallback = f"[{zero_el}] * {ln_s}"
                elif res_t.kind == "int":
                    fallback = "0"
                else:
                    fallback = "0.0"
                if init_s is not None:
                    assert init_t is not None
                    if init_t.kind == "vec":
                        init_0 = self._coalesce_vec_py(f"{init_s}[0]", init_t, zero=zero_el)
                    elif is_int_out:
                        init_0 = self._coalesce_num_py(f"{init_s}[0]", init_t, zero="0")
                    else:
                        init_0 = self._as_float_py(f"{init_s}[0]", init_t)
                    init_py = f"({init_0} if n > 0 else {fallback})"
                else:
                    init_py = fallback
                d_at = (
                    self._coalesce_num_py(f"{d_s}[t]", dt_s, zero="0")
                    if is_int_out
                    else self._as_float_py(f"{d_s}[t]", dt_s)
                )
                body_lines.append(f"    {out_v} = []")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                if vt.kind == "vec":
                    v_at = self._coalesce_vec_py(f"{v_s}[t]", vt, zero=zero_el)
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, {d_at}), {v_at})")
                else:
                    v_at = (
                        self._coalesce_num_py(f"{v_s}[t]", vt, zero="0")
                        if is_int_out
                        else self._as_float_py(f"{v_s}[t]", vt)
                    )
                    body_lines.append(f"        {st_v} = {d_at} * {st_v} + {v_at}")
                body_lines.append(f"        {out_v}.append({st_v})")
                return out_v

            # scan-group
            grp = expr[1]
            e_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
            et_g = self.ti.infer(expr[2], cur_t, cur_s)
            e_at = self._coalesce_num_py(f"{e_s}[t]", et_g, zero="0")
            init_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
            if init_s is not None:
                it_g = self.ti.infer(expr[3], cur_t, cur_s)
                init_0 = self._coalesce_num_py(f"{init_s}[0]", it_g, zero="0")
                init_py = f"({init_0} if n > 0 else 0)"
            else:
                init_py = "0"
            body_lines.append(f"    {out_v} = []")
            if grp == "s3-mul":
                self._use_helper("s3_mul")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = s3_mul({st_v}, {e_at})")
            elif grp == "d4-mul":
                self._use_helper("d4_mul")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = d4_mul({st_v}, {e_at})")
            else:
                mod_p = self.ti.static_int(grp[1], cur_t, cur_s)
                mod_py_s = None if mod_p is not None else self.ti.static_int_py(grp[1], cur_t, cur_s)
                mod_lines: list[str] = []
                mod_py = (
                    str(mod_p)
                    if mod_p is not None
                    else (mod_py_s if mod_py_s is not None else emit_scalar_at(grp[1], "0", {}, cur_streams, cur_t, cur_s, mod_lines))
                )
                for ml in mod_lines:
                    body_lines.append(f"    {ml}")
                body_lines.append(f"    {st_v} = ({init_py}) % {mod_py}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = ({st_v} + {e_at}) % {mod_py}")
            body_lines.append(f"        {out_v}.append({st_v})")
            return out_v

        def emit_scan_dict_stream(
            expr: list[Any],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
            dt = self.ti.infer(expr, cur_t, cur_s)
            dec_t = self.ti.infer(expr[1], cur_t, cur_s)
            d_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
            k_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
            kt = self.ti.infer(expr[2], cur_t, cur_s)
            v_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
            vt = self.ti.infer(expr[3], cur_t, cur_s)
            use_real = dt.dict_val is not None and dt.dict_val.is_real_like()
            promote_bool = (
                (not use_real)
                and dt.dict_val is not None
                and (
                    (vt.kind == "bool" and dt.dict_val.kind == "int")
                    or (vt.kind == "vec" and vt.elem == "bool" and dt.dict_val.elem == "int")
                )
            )
            out_v = self._alloc_local(prefer_name or "mem_hist")
            dv = self._fresh_tmp("_mem_")
            dec_const_one = expr[1] in (1, 1.0)
            scale_var: str | None = None
            sc_hist: str | None = None
            body_lines.append(f"    {out_v} = []")
            body_lines.append(f"    {dv} = {{}}")
            if use_real and not dec_const_one and self.prog.n > 32:
                scale_var = self._fresh_tmp("_sc_")
                sc_hist = self._fresh_tmp("_sc_hist_")
                body_lines.append(f"    {scale_var} = 1.0")
                body_lines.append(f"    {sc_hist} = []")
                self._dict_scale_streams[out_v] = sc_hist
            body_lines.append("    for t in range(n):")
            self._emit_dict_update_lines(
                body_lines,
                dv,
                "1" if dec_const_one else f"{d_s}[t]",
                f"{k_s}[t]",
                kt,
                f"{v_s}[t]",
                vt,
                dt.dict_mode,
                indent="        ",
                use_real=use_real,
                dec_nullable=dec_t.nullable,
                scale_var=scale_var,
                promote_bool=promote_bool,
            )
            body_lines.append(f"        {out_v}.append(dict({dv}))")
            if sc_hist is not None and scale_var is not None:
                body_lines.append(f"        {sc_hist}.append({scale_var})")
            return out_v

        def emit_attend_macro_stream(
            expr: list[Any],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
            h = expr[0]
            rng = "range(n)" if p.bidirectional else "range(t + 1)"
            ln_e = "n" if p.bidirectional else "(t + 1)"
            out_v = self._alloc_local(prefer_name or _raw_sanitize(h))

            can_scan = not p.bidirectional

            if h == "mean":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                if can_scan:
                    acc_v = self._fresh_tmp("_acc_")
                    body_lines.append(f"    {out_v} = []")
                    if xt.kind == "vec":
                        self._use_helper("_vadd")
                        self._use_helper("_vmul")
                        init_acc = (
                            f"([0.0] * len({x_s}[0]) if n > 0 else [])"
                            if (not xt.sparse and xt.length is None)
                            else self._default_py_expr(_vt_vec(xt.length, "real", sparse=xt.sparse, length_py=xt.length_py))
                        )
                        x_at = self._coalesce_vec_py(f"{x_s}[t]", xt)
                        body_lines.extend([
                            f"    {acc_v} = {init_acc}",
                            "    for t in range(n):",
                            f"        {acc_v} = _vadd({acc_v}, {x_at})",
                            f"        {out_v}.append(_vmul({acc_v}, 1.0 / (t + 1)))",
                        ])
                    else:
                        x_at = self._as_float_py(f"{x_s}[t]", xt)
                        body_lines.extend([
                            f"    {acc_v} = 0.0",
                            "    for t in range(n):",
                            f"        {acc_v} += {x_at}",
                            f"        {out_v}.append({acc_v} / (t + 1))",
                        ])
                    return out_v
                if xt.kind == "vec":
                    self._use_helper("_mean_vals")
                    body_lines.append(f"    {out_v} = [_mean_vals([{x_s}[j] for j in {rng}]) for t in range(n)]")
                else:
                    x_j = self._as_float_py(f"{x_s}[j]", xt)
                    body_lines.append(f"    {out_v} = [sum({x_j} for j in {rng}) / {ln_e} for t in range(n)]")
                return out_v

            if h == "sum":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                if can_scan:
                    acc_v = self._fresh_tmp("_acc_")
                    body_lines.append(f"    {out_v} = []")
                    if xt.kind == "vec":
                        self._use_helper("_vadd")
                        init_acc = (
                            f"([0.0] * len({x_s}[0]) if n > 0 else [])"
                            if (not xt.sparse and xt.length is None)
                            else self._default_py_expr(_vt_vec(xt.length, "real", sparse=xt.sparse, length_py=xt.length_py))
                        )
                        x_at = self._coalesce_vec_py(f"{x_s}[t]", xt)
                        body_lines.extend([
                            f"    {acc_v} = {init_acc}",
                            "    for t in range(n):",
                            f"        {acc_v} = _vadd({acc_v}, {x_at})",
                            f"        {out_v}.append({acc_v})",
                        ])
                    else:
                        x_at = self._as_float_py(f"{x_s}[t]", xt)
                        body_lines.extend([
                            f"    {acc_v} = 0.0",
                            "    for t in range(n):",
                            f"        {acc_v} += {x_at}",
                            f"        {out_v}.append({acc_v})",
                        ])
                    return out_v
                if xt.kind == "vec":
                    self._use_helper("_mean_vals")
                    self._use_helper("_vmul")
                    body_lines.append(f"    {out_v} = [_vmul(_mean_vals([{x_s}[j] for j in {rng}]), {ln_e}) for t in range(n)]")
                else:
                    x_j = self._as_float_py(f"{x_s}[j]", xt)
                    body_lines.append(f"    {out_v} = [sum({x_j} for j in {rng}) for t in range(n)]")
                return out_v

            if h == "frac":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                if can_scan:
                    acc_v = self._fresh_tmp("_acc_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {acc_v} = 0",
                        "    for t in range(n):",
                        f"        if {p_s}[t]:",
                        f"            {acc_v} += 1",
                        f"        {out_v}.append({acc_v} / (t + 1))",
                    ])
                    return out_v
                body_lines.append(f"    {out_v} = [sum(1.0 for j in {rng} if {p_s}[j]) / {ln_e} for t in range(n)]")
                return out_v

            if h == "count":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                if can_scan:
                    acc_v = self._fresh_tmp("_acc_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {acc_v} = 0",
                        "    for t in range(n):",
                        f"        if {p_s}[t]:",
                        f"            {acc_v} += 1",
                        f"        {out_v}.append({acc_v})",
                    ])
                    return out_v
                body_lines.append(f"    {out_v} = [sum(1 for j in {rng} if {p_s}[j]) for t in range(n)]")
                return out_v

            if h == "exists?":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                if can_scan:
                    seen_v = self._fresh_tmp("_seen_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {seen_v} = False",
                        "    for t in range(n):",
                        f"        if {p_s}[t]:",
                        f"            {seen_v} = True",
                        f"        {out_v}.append({seen_v})",
                    ])
                    return out_v
                body_lines.append(f"    {out_v} = [any({p_s}[j] for j in {rng}) for t in range(n)]")
                return out_v

            if h == "gather":
                if len(expr) == 3 and (
                    expr[2] == ["cur-pos"]
                    or (p.ape and expr[2] == "pos" and cur_streams.get("pos") == "_pos")
                    or ((not p.ape) and expr[2] == ["-", ["scan", 1, 1], 1])
                ):
                    return emit_stream(expr[1], cur_streams, cur_t, cur_s, prefer_name=prefer_name)
                arr_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                idx_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                idx_t = self.ti.infer(expr[2], cur_t, cur_s)
                def_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                def_t = self.ti.infer(expr[3], cur_t, cur_s) if len(expr) == 4 else None
                def_at = (
                    self._coerce_default_py(f"{def_s}[t]", def_t, vt)
                    if (def_s is not None and def_t is not None)
                    else self._default_py_expr(vt)
                )
                hi = "n" if p.bidirectional else "(t + 1)"
                if idx_t.kind == "real":
                    self.imports.add("math")
                    rx_v = self._fresh_tmp("_rx_")
                    gi_v = self._fresh_tmp("_gi_")
                    g_val = self._mask_real_val_py(f"{arr_s}[{gi_v}]", vt)
                    body_lines.extend([
                        f"    {out_v} = []",
                        "    for t in range(n):",
                        f"        {rx_v} = {idx_s}[t]",
                        f"        {gi_v} = int(round({rx_v})) if ({rx_v} is not None and math.isfinite({rx_v}) and math.isclose({rx_v}, round({rx_v}), rel_tol=1e-6, abs_tol=1e-7)) else None",
                        f"        {out_v}.append({g_val} if ({gi_v} is not None and 0 <= {gi_v} < {hi}) else {def_at})",
                    ])
                    return out_v
                g_val_i = self._mask_real_val_py(f"{arr_s}[{idx_s}[t]]", vt)
                body_lines.append(
                    f"    {out_v} = [{g_val_i} if ({idx_s}[t] is not None and 0 <= {idx_s}[t] < {hi}) else {def_at} for t in range(n)]"
                )
                return out_v

            if h == "lookup":
                k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                q_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                kt = self.ti.infer(expr[1], cur_t, cur_s)
                qt = self.ti.infer(expr[3], cur_t, cur_s)
                def_s = emit_stream(expr[4], cur_streams, cur_t, cur_s) if len(expr) == 5 else None
                def_t = self.ti.infer(expr[4], cur_t, cur_s) if len(expr) == 5 else None
                def_at = (
                    self._coerce_default_py(f"{def_s}[t]", def_t, vt)
                    if (def_s is not None and def_t is not None)
                    else self._default_py_expr(vt)
                )
                if can_scan and vt.is_discrete() and kt.is_discrete() and qt.is_discrete() and (
                    kt.kind == qt.kind or (kt.kind in ("int", "bool") and qt.kind in ("int", "bool"))
                ):
                    dv = self._fresh_tmp("_first_")
                    kv = self._fresh_tmp("_fk_")
                    k_key = f"tuple({k_s}[t])" if kt.kind == "vec" else f"{k_s}[t]"
                    q_key = f"tuple({q_s}[t])" if qt.kind == "vec" else f"{q_s}[t]"
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {dv} = {{}}",
                        "    for t in range(n):",
                        f"        {kv} = {k_key}",
                        f"        if {kv} not in {dv}:",
                        f"            {dv}[{kv}] = {v_s}[t]",
                        f"        {out_v}.append({dv}.get({q_key}, {def_at}))",
                    ])
                    return out_v
                eq_e = self._eq_expr(f"{q_s}[t]", f"{k_s}[j]", qt, kt)
                if vt.is_discrete():
                    body_lines.append(
                        f"    {out_v} = [next(({v_s}[j] for j in {rng} if {eq_e}), {def_at}) for t in range(n)]"
                    )
                else:
                    self._use_helper("_mean_vals")
                    body_lines.extend([
                        f"    {out_v} = []",
                        "    for t in range(n):",
                        f"        _m = [{v_s}[j] for j in {rng} if {eq_e}]",
                        f"        {out_v}.append(_mean_vals(_m) if _m else {def_at})",
                    ])
                return out_v

            if h == "lookup-last":
                k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                q_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                kt = self.ti.infer(expr[1], cur_t, cur_s)
                qt = self.ti.infer(expr[3], cur_t, cur_s)
                def_s = emit_stream(expr[4], cur_streams, cur_t, cur_s) if len(expr) == 5 else None
                def_t = self.ti.infer(expr[4], cur_t, cur_s) if len(expr) == 5 else None
                def_at = (
                    self._coerce_default_py(f"{def_s}[t]", def_t, vt)
                    if (def_s is not None and def_t is not None)
                    else self._default_py_expr(vt)
                )
                if can_scan and kt.is_discrete() and qt.is_discrete() and (kt.kind == qt.kind or (kt.kind in ("int", "bool") and qt.kind in ("int", "bool"))):
                    dv = self._fresh_tmp("_last_")
                    k_key = f"tuple({k_s}[t])" if kt.kind == "vec" else f"{k_s}[t]"
                    q_key = f"tuple({q_s}[t])" if qt.kind == "vec" else f"{q_s}[t]"
                    val_t = self._mask_real_val_py(f"{v_s}[t]", vt)
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {dv} = {{}}",
                        "    for t in range(n):",
                        f"        {dv}[{k_key}] = {val_t}",
                        f"        {out_v}.append({dv}.get({q_key}, {def_at}))",
                    ])
                    return out_v
                eq_e = self._eq_expr(f"{q_s}[t]", f"{k_s}[j]", qt, kt)
                val_j = self._mask_real_val_py(f"{v_s}[j]", vt)
                body_lines.append(
                    f"    {out_v} = [next(({val_j} for j in reversed({rng}) if {eq_e}), {def_at}) for t in range(n)]"
                )
                return out_v

            if h == "argmax-of":
                sc_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                sc_t = self.ti.infer(expr[1], cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                if can_scan and p.n > 32:
                    self._use_helper("_causal_argmax_of")
                    body_lines.append(
                        f"    {out_v} = _causal_argmax_of({sc_s}, {v_s}, {self._default_py_expr(vt)}, discrete={vt.is_discrete()})"
                    )
                    return out_v
                self._use_helper("_attend_hard")
                sc_j = self._as_float_py(f"{sc_s}[j]", sc_t)
                body_lines.append(
                    f"    {out_v} = [_attend_hard([{sc_j} for j in {rng}], [{v_s}[j] for j in {rng}], {self._default_py_expr(vt)}, discrete={vt.is_discrete()}) for t in range(n)]"
                )
                return out_v

            if h == "max-of":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                def_py = self._default_py_expr(xt)
                if can_scan and p.n > 32:
                    self._use_helper("_causal_argmax_of")
                    body_lines.append(
                        f"    {out_v} = _causal_argmax_of({x_s}, {x_s}, {def_py}, discrete={xt.is_discrete()})"
                    )
                    return out_v
                self._use_helper("_attend_hard")
                x_j = self._as_float_py(f"{x_s}[j]", xt)
                body_lines.append(
                    f"    {out_v} = [_attend_hard([{x_j} for j in {rng}], [{x_s}[j] for j in {rng}], {def_py}, discrete={xt.is_discrete()}) for t in range(n)]"
                )
                return out_v

            if h == "rank":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                lt_e = self._cmp_expr("<", f"{x_s}[j]", f"{x_s}[t]", xt, xt)
                body_lines.append(f"    {out_v} = [sum(1 for j in {rng} if {lt_e}) for t in range(n)]")
                return out_v

            if h == "kth-largest":
                k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                x_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[2], cur_t, cur_s)
                gt_e = self._cmp_expr(">", f"{x_s}[m]", f"{x_s}[j]", xt, xt)
                rk_v = self._fresh_tmp("_rk_desc_")
                body_lines.append(f"    {rk_v} = [sum(1 for m in range(n) if {gt_e}) for j in range(n)]")
                body_lines.append(
                    f"    {out_v} = [None if ({k_s}[t] is None or {k_s}[t] <= 0) else next((j for j in range(n) if {rk_v}[j] == {k_s}[t] - 1), None) for t in range(n)]"
                )
                return out_v

            if h == "prev-same":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                def_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                def_t = self.ti.infer(expr[3], cur_t, cur_s) if len(expr) == 4 else None
                def_at = (
                    self._coerce_default_py(f"{def_s}[t]", def_t, vt)
                    if (def_s is not None and def_t is not None)
                    else self._default_py_expr(vt)
                )
                if can_scan and st.is_discrete():
                    dv = self._fresh_tmp("_last_")
                    sk_v = self._fresh_tmp("_sk_")
                    s_key = f"tuple({s_s}[t])" if st.kind == "vec" else f"{s_s}[t]"
                    val_t = self._mask_real_val_py(f"{v_s}[t]", vt)
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {dv} = {{}}",
                        "    for t in range(n):",
                        f"        {sk_v} = {s_key}",
                        f"        {out_v}.append({dv}.get({sk_v}, {def_at}))",
                        f"        {dv}[{sk_v}] = {val_t}",
                    ])
                    return out_v
                eq_e = self._eq_expr(f"{s_s}[t]", f"{s_s}[j]", st, st)
                val_j = self._mask_real_val_py(f"{v_s}[j]", vt)
                body_lines.append(
                    f"    {out_v} = [next(({val_j} for j in reversed(range(t)) if {eq_e}), {def_at}) for t in range(n)]"
                )
                return out_v

            if h == "window-argmax":
                k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                x_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                kt = self.ti.infer(expr[1], cur_t, cur_s)
                xt = self.ti.infer(expr[2], cur_t, cur_s)
                self._use_helper("_attend_hard")
                sc_val = f"(0.0 if {x_s}[j] is None else float({x_s}[j]))" if xt.nullable else f"float({x_s}[j])"
                cond_e = f"({k_s}[t] is not None and t - ({k_s}[t] - 1) <= j <= t)"
                k_const = self.ti.static_int(expr[1], cur_t, cur_s)
                if k_const is not None:
                    w_rng = f"range(max(0, t - {k_const - 1}), t + 1)" if k_const > 0 else "range(0)"
                elif kt.kind == "real":
                    self.imports.add("math")
                    w_rng = (
                        f"(range(0 if math.isinf({k_s}[t]) else max(0, t - int(math.floor({k_s}[t])) + 1), t + 1) "
                        f"if ({k_s}[t] is not None and not math.isnan({k_s}[t]) and {k_s}[t] >= 1.0) else range(0))"
                    )
                else:
                    w_rng = f"(range(max(0, t - int({k_s}[t]) + 1), t + 1) if ({k_s}[t] is not None and {k_s}[t] > 0) else range(0))"
                body_lines.append(
                    f"    {out_v} = [_attend_hard([{sc_val} if {cond_e} else float('-inf') for j in {w_rng}], [j for j in {w_rng}], None, discrete=True) for t in range(n)]"
                )
                return out_v

            if h == "count-of":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                if can_scan and st.is_discrete():
                    cnt_v = self._fresh_tmp("_cnt_")
                    sk_v = self._fresh_tmp("_sk_")
                    s_key = f"tuple({s_s}[t])" if st.kind == "vec" else f"{s_s}[t]"
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {cnt_v} = {{}}",
                        "    for t in range(n):",
                        f"        {sk_v} = {s_key}",
                        f"        {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1",
                        f"        {out_v}.append({cnt_v}.get({sk_v}, 0))",
                    ])
                    return out_v
                eq_e = self._eq_expr(f"{s_s}[t]", f"{s_s}[j]", st, st)
                body_lines.append(f"    {out_v} = [sum(1 for j in {rng} if {eq_e}) for t in range(n)]")
                return out_v

            if h == "hist":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                ht = self.ti.infer(expr, cur_t, cur_s)
                if ht.sparse:
                    cnt_v = self._fresh_tmp("_cnt_")
                    sk_v = self._fresh_tmp("_sk_")
                    guards: list[str] = []
                    if st.nullable:
                        guards.append(f"{sk_v} is not None")
                    if self._int_token_mode and self.ti.eff_vocab is not None:
                        guards.append(f"0 <= {sk_v} < {self.ti.eff_vocab}")
                    if can_scan:
                        body_lines.extend([
                            f"    {out_v} = []",
                            f"    {cnt_v} = {{}}",
                            "    for t in range(n):",
                            f"        {sk_v} = {s_s}[t]",
                        ])
                        if guards:
                            body_lines.extend([
                                f"        if {' and '.join(guards)}:",
                                f"            {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1",
                            ])
                        else:
                            body_lines.append(f"        {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1")
                        body_lines.append(
                            f"        {out_v}.append({{_k: _v / (t + 1) for _k, _v in {cnt_v}.items()}})"
                        )
                        return out_v
                    hd_v = self._fresh_tmp("_hd_")
                    body_lines.extend([
                        f"    {cnt_v} = {{}}",
                        f"    for {sk_v} in {s_s}:",
                    ])
                    if guards:
                        body_lines.extend([
                            f"        if {' and '.join(guards)}:",
                            f"            {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1",
                        ])
                    else:
                        body_lines.append(f"        {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1")
                    body_lines.extend([
                        f"    {hd_v} = {{_k: _v / n for _k, _v in {cnt_v}.items()}} if n > 0 else {{}}",
                        f"    {out_v} = [dict({hd_v}) for _ in range(n)]",
                    ])
                    return out_v
                dom_py = str(st.domain) if st.domain is not None else st.domain_py
                assert dom_py is not None
                if can_scan:
                    cnt_v = self._fresh_tmp("_cnt_")
                    sk_v = self._fresh_tmp("_sk_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {cnt_v} = {{}}",
                        "    for t in range(n):",
                        f"        {sk_v} = {s_s}[t]",
                    ])
                    if st.nullable:
                        body_lines.extend([
                            f"        if {sk_v} is not None:",
                            f"            {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1",
                        ])
                    else:
                        body_lines.append(f"        {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1")
                    body_lines.append(
                        f"        {out_v}.append([{cnt_v}.get(_c, 0) / (t + 1) for _c in range({dom_py})])"
                    )
                    return out_v
                body_lines.append(
                    f"    {out_v} = [[sum(1.0 for j in {rng} if {s_s}[j] == c) / {ln_e} for c in range({dom_py})] for t in range(n)]"
                )
                return out_v

            if h == "mode":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                dom_py = str(st.domain) if st.domain is not None else st.domain_py
                assert dom_py is not None
                self._use_helper("mode")
                if can_scan:
                    body_lines.append(f"    {out_v} = mode({s_s}, {dom_py})")
                else:
                    body_lines.append(f"    {out_v} = mode({s_s}, {dom_py}, bidirectional=True)")
                return out_v

            if h == "cdf":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                dom_py = str(st.domain) if st.domain is not None else st.domain_py
                assert dom_py is not None
                self._use_helper("_cumsum")
                if can_scan:
                    cnt_v = self._fresh_tmp("_cnt_")
                    sk_v = self._fresh_tmp("_sk_")
                    body_lines.extend([
                        f"    {out_v} = []",
                        f"    {cnt_v} = {{}}",
                        "    for t in range(n):",
                        f"        {sk_v} = {s_s}[t]",
                    ])
                    if st.nullable:
                        body_lines.extend([
                            f"        if {sk_v} is not None:",
                            f"            {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1",
                        ])
                    else:
                        body_lines.append(f"        {cnt_v}[{sk_v}] = {cnt_v}.get({sk_v}, 0) + 1")
                    body_lines.append(
                        f"        {out_v}.append(_cumsum([{cnt_v}.get(_c, 0) / (t + 1) for _c in range({dom_py})], real=True))"
                    )
                    return out_v
                body_lines.append(
                    f"    {out_v} = [_cumsum([sum(1.0 for j in {rng} if {s_s}[j] == c) / {ln_e} for c in range({dom_py})], real=True) for t in range(n)]"
                )
                return out_v

            return emit_attend_core_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

        def emit_attend_core_stream(
            expr: list[Any],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
            h = expr[0]
            j_handle = expr[1][0]
            score_e, val_e = expr[2], expr[3]
            def_e = expr[4] if len(expr) == 5 else None
            vt = self.ti.infer(val_e, cur_t, cur_s)

            # Hoist any independent non-local subexpressions inside `score` and `val` before the loop!
            pre_map: dict[int, str] = {}
            _hoist_nonlocal(score_e, {j_handle}, cur_streams, cur_t, cur_s, pre_map)
            _hoist_nonlocal(val_e, {j_handle}, cur_streams, cur_t, cur_s, pre_map)
            def_s = emit_stream(def_e, cur_streams, cur_t, cur_s) if def_e is not None else None

            out_v = self._alloc_local(prefer_name or "attn")
            j_py = self._alloc_local(j_handle)
            rng = "range(n)" if p.bidirectional else "range(t + 1)"
            if h == "attend":
                self._use_helper("_attend_hard")
            else:
                self._use_helper("_attend_soft")

            j_lines: list[str] = []
            sc_t = self.ti.infer(score_e, cur_t, cur_s)
            sc_py = emit_scalar_at(score_e, "t", {j_handle: j_py}, cur_streams, cur_t, cur_s, j_lines, pre_map=pre_map)
            vl_py = emit_scalar_at(val_e, "t", {j_handle: j_py}, cur_streams, cur_t, cur_s, j_lines, pre_map=pre_map)
            body_lines.append(f"    {out_v} = []")
            body_lines.append("    for t in range(n):")
            body_lines.append("        _scores = []")
            body_lines.append("        _vals = []")
            body_lines.append(f"        for {j_py} in {rng}:")
            for jl in j_lines:
                body_lines.append(f"            {jl}")
            body_lines.append(f"            _scores.append({self._as_float_py(sc_py, sc_t)})")
            body_lines.append(f"            _vals.append({vl_py})")
            def_t_a = self.ti.infer(def_e, cur_t, cur_s) if def_e is not None else None
            if def_s is not None and def_t_a is not None:
                def_at = self._coerce_default_py(f"{def_s}[t]", def_t_a, vt, force_real=(h == "attend~"))
            elif h == "attend~":
                def_at = self._default_py_expr(
                    _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
                )
            else:
                def_at = self._default_py_expr(vt)
            if h == "attend":
                body_lines.append(
                    f"        {out_v}.append(_attend_hard(_scores, _vals, {def_at}, discrete={vt.is_discrete()}))"
                )
            else:
                body_lines.append(f"        {out_v}.append(_attend_soft(_scores, _vals, {def_at}))")
            return out_v

        def _hoist_nonlocal(
            root_expr: Any,
            root_j: set[str],
            root_streams: dict[str, str],
            root_t: dict[str, _VType],
            root_s: dict[str, int],
            pre_map: dict[int, str],
        ) -> None:
            stack_h: list[tuple[Any, set[str], dict[str, str], dict[str, _VType], dict[str, int]]] = [
                (root_expr, root_j, root_streams, root_t, root_s)
            ]
            while stack_h:
                expr, j_handles, cur_streams, cur_t, cur_s = stack_h.pop()
                if not isinstance(expr, list) or not expr:
                    continue
                h = expr[0]
                if h == "at" and len(expr) == 3:
                    inner = expr[2]
                    if isinstance(inner, list) and inner and inner[0] in _NONLOCAL_FORMS:
                        if not _mentions_any(inner, j_handles):
                            pre_map[id(inner)] = emit_stream(inner, cur_streams, cur_t, cur_s)
                            continue
                    stack_h.append((inner, j_handles, cur_streams, cur_t, cur_s))
                    continue
                if not isinstance(h, str):
                    continue
                if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
                    sub_j = set(j_handles)
                    streams_h = dict(cur_streams)
                    t_h = dict(cur_t)
                    s_h = dict(cur_s)
                    if h == "let":
                        let_body = expr[2:]
                        for b in expr[1]:
                            if isinstance(b, list) and len(b) == 2:
                                bn, brhs = b[0], b[1]
                                if (
                                    isinstance(bn, str)
                                    and id(brhs) not in pre_map
                                    and not (isinstance(brhs, str) and brhs not in j_handles and brhs in cur_streams)
                                    and not _mentions_any(brhs, j_handles)
                                    and any(_used_inside_at(be, bn) for be in let_body)
                                ):
                                    pre_map[id(brhs)] = emit_stream(brhs, cur_streams, cur_t, cur_s, prefer_name=bn)
                                else:
                                    _hoist_nonlocal(brhs, j_handles, cur_streams, cur_t, cur_s, pre_map)
                                if isinstance(bn, str):
                                    t_h[bn] = self.ti.infer(brhs, cur_t, cur_s)
                                    si_h = self.ti.static_int(brhs, cur_t, cur_s)
                                    if si_h is not None:
                                        s_h[bn] = si_h
                                    else:
                                        s_h.pop(bn, None)
                                    if id(brhs) in pre_map:
                                        streams_h[bn] = pre_map[id(brhs)]
                                        sub_j.discard(bn)
                                    elif isinstance(brhs, str) and brhs not in j_handles and brhs in cur_streams:
                                        streams_h[bn] = cur_streams[brhs]
                                        sub_j.discard(bn)
                                    else:
                                        streams_h.pop(bn, None)
                                        sub_j.add(bn)
                    else:
                        binds = expr[1]
                        need_stream = [False] * len(binds)
                        for idx in range(len(binds) - 1, -1, -1):
                            b_i = binds[idx]
                            if not (isinstance(b_i, list) and len(b_i) == 2 and isinstance(b_i[0], str)):
                                continue
                            bn = b_i[0]
                            shadowed_later = any(
                                isinstance(b2, list) and len(b2) == 2 and b2[0] == bn for b2 in binds[idx + 1 :]
                            )
                            if not shadowed_later and any(_used_inside_at(be, bn) for be in expr[2:]):
                                need_stream[idx] = True
                                continue
                            for j2 in range(idx + 1, len(binds)):
                                b2 = binds[j2]
                                if not (isinstance(b2, list) and len(b2) == 2):
                                    continue
                                if _used_inside_at(b2[1], bn) or (need_stream[j2] and _mentions_any(b2[1], {bn})):
                                    need_stream[idx] = True
                                    break
                                if b2[0] == bn:
                                    break
                        for idx, b in enumerate(binds):
                            if isinstance(b, list) and len(b) == 2:
                                bn, brhs = b[0], b[1]
                                if (
                                    need_stream[idx]
                                    and isinstance(bn, str)
                                    and id(brhs) not in pre_map
                                    and not (isinstance(brhs, str) and brhs not in sub_j and brhs in streams_h)
                                    and not _mentions_any(brhs, sub_j)
                                ):
                                    pre_map[id(brhs)] = emit_stream(brhs, streams_h, t_h, s_h, prefer_name=bn)
                                else:
                                    _hoist_nonlocal(brhs, sub_j, streams_h, t_h, s_h, pre_map)
                                if isinstance(bn, str):
                                    rt_h = self.ti.infer(brhs, t_h, s_h)
                                    si_h = self.ti.static_int(brhs, t_h, s_h)
                                    t_h[bn] = rt_h
                                    if si_h is not None:
                                        s_h[bn] = si_h
                                    else:
                                        s_h.pop(bn, None)
                                    if id(brhs) in pre_map:
                                        streams_h[bn] = pre_map[id(brhs)]
                                        sub_j.discard(bn)
                                    elif isinstance(brhs, str) and brhs not in sub_j and brhs in streams_h:
                                        streams_h[bn] = streams_h[brhs]
                                        sub_j.discard(bn)
                                    else:
                                        streams_h.pop(bn, None)
                                        sub_j.add(bn)
                    for body_e in reversed(expr[2:]):
                        stack_h.append((body_e, sub_j, streams_h, t_h, s_h))
                    continue
                if h == "cond":
                    for cl in reversed(expr[1:]):
                        if isinstance(cl, list) and len(cl) == 2:
                            stack_h.append((cl[1], j_handles, cur_streams, cur_t, cur_s))
                            if cl[0] != "else":
                                stack_h.append((cl[0], j_handles, cur_streams, cur_t, cur_s))
                    continue
                if h == "case":
                    for cl in reversed(expr[2:]):
                        if isinstance(cl, list) and len(cl) == 2:
                            stack_h.append((cl[1], j_handles, cur_streams, cur_t, cur_s))
                            if cl[0] != "else":
                                stack_h.append((cl[0], j_handles, cur_streams, cur_t, cur_s))
                    stack_h.append((expr[1], j_handles, cur_streams, cur_t, cur_s))
                    continue
                if h in ("attend", "attend~") and len(expr) in (4, 5):
                    if not _mentions_any(expr, j_handles):
                        pre_map[id(expr)] = emit_stream(expr, cur_streams, cur_t, cur_s)
                        continue
                    sub_j = j_handles | {expr[1][0]}
                    if len(expr) == 5:
                        stack_h.append((expr[4], j_handles, cur_streams, cur_t, cur_s))
                    stack_h.append((expr[3], sub_j, cur_streams, cur_t, cur_s))
                    stack_h.append((expr[2], sub_j, cur_streams, cur_t, cur_s))
                    continue
                if h == "gather" and len(expr) in (3, 4):
                    if not _mentions_any(expr, j_handles):
                        pre_map[id(expr)] = emit_stream(expr, cur_streams, cur_t, cur_s)
                        continue
                    arr_e = expr[1]
                    if len(expr) == 4:
                        stack_h.append((expr[3], j_handles, cur_streams, cur_t, cur_s))
                    stack_h.append((expr[2], j_handles, cur_streams, cur_t, cur_s))
                    if not (isinstance(arr_e, str) and arr_e in cur_streams) and not _mentions_any(arr_e, j_handles):
                        if id(arr_e) not in pre_map:
                            pre_map[id(arr_e)] = emit_stream(arr_e, cur_streams, cur_t, cur_s)
                    else:
                        stack_h.append((arr_e, j_handles, cur_streams, cur_t, cur_s))
                    continue
                if h in _NONLOCAL_FORMS and not _mentions_any(expr, j_handles):
                    pre_map[id(expr)] = emit_stream(expr, cur_streams, cur_t, cur_s)
                    continue
                if h == "vec-of" and len(expr) == 3:
                    iv_v = expr[1][0]
                    stack_h.append((expr[2], j_handles | {iv_v}, cur_streams, cur_t, cur_s))
                    stack_h.append((expr[1][1], j_handles, cur_streams, cur_t, cur_s))
                    continue
                if h == "?":
                    continue
                for a in reversed(expr[1:]):
                    if isinstance(a, list):
                        stack_h.append((a, j_handles, cur_streams, cur_t, cur_s))

        def emit_scalar_at(
            expr: Any,
            idx_var: str,
            j_map: dict[str, str],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            out_lines: list[str],
            *,
            pre_map: dict[int, str] | None = None,
            local_py: dict[str, str] | None = None,
            local_defs: dict[str, tuple[Any, str, str, dict[str, str], dict[str, str], dict[str, _VType], dict[str, int], dict[str, str], dict[str, Any]]] | None = None,
        ) -> str:
            loc = local_py or {}
            ldefs = local_defs or {}
            if pre_map is not None and id(expr) in pre_map:
                return f"{pre_map[id(expr)]}[{idx_var}]"

            # Atoms
            if expr is True or expr == "#t":
                return "True"
            if expr is False or expr == "#f":
                return "False"
            if shrdlu._is_neg_inf(expr):
                return "float('-inf')"
            if _is_num(expr):
                return _fmt_num(expr)
            if asm.is_str_lit(expr):
                s_lit = repr(asm.unquote_str(expr))
                if p.tokenizer is not None and self._int_token_mode:
                    self._use_helper("_tok_id")
                    return f"_tok_id({s_lit})"
                return s_lit
            if shrdlu._is_sym(expr):
                if expr == "'none":
                    return "None"
                if expr in self.label_consts:
                    return self.label_consts[expr]
                return repr(expr)
            if isinstance(expr, str):
                if expr in loc:
                    ld = ldefs.get(expr)
                    if ld is not None and loc[expr] == ld[1] and ld[2] != idx_var:
                        rhs_ast, _dvn, _didx, dj_map, dstreams, dt_m, ds_m, dloc, dldefs = ld
                        return emit_scalar_at(
                            rhs_ast,
                            idx_var,
                            dj_map,
                            dstreams,
                            dt_m,
                            ds_m,
                            out_lines,
                            pre_map=pre_map,
                            local_py=dloc,
                            local_defs=dldefs,
                        )
                    return loc[expr]
                if expr in cur_streams:
                    if p.ape and cur_streams[expr] == "_pos":
                        return idx_var
                    s_name = cur_streams[expr]
                    ref_py = f"{s_name}[{idx_var}]"
                    if s_name in self._dict_scale_streams:
                        self._dict_scales[ref_py] = f"{self._dict_scale_streams[s_name]}[{idx_var}]"
                    if s_name in self._dict_mode_streams:
                        self._dict_modes[ref_py] = f"{self._dict_mode_streams[s_name]}[{idx_var}]"
                    if s_name in self._dict_default_streams:
                        self._dict_defaults[ref_py] = f"{self._dict_default_streams[s_name]}[{idx_var}]"
                    return ref_py
                if expr == "n":
                    return "n"
                if expr == "out" and (self.ti.eff_out is not None or self.use_sparse_out):
                    return self._out_expr_py()
                if expr == "pos" and p.ape:
                    return idx_var
                return expr
            if not isinstance(expr, list) or not expr:
                return "None"

            h = expr[0]

            if h == "at":
                target_idx = j_map[expr[1]]
                return emit_scalar_at(
                    expr[2], target_idx, j_map, cur_streams, cur_t, cur_s, out_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )

            if h in ("cur-pos", "step-index"):
                return idx_var
            if h == "cur-len":
                return "n" if p.bidirectional else f"({idx_var} + 1)"

            # Nested attend inside an outer attend!
            if h in ("attend", "attend~"):
                j2_handle = expr[1][0]
                j2_py = self._alloc_local(j2_handle)
                sc_var = self._fresh_tmp("_sc_")
                vl_var = self._fresh_tmp("_vl_")
                rng2 = "range(n)" if p.bidirectional else f"range({idx_var} + 1)"
                vt2 = self.ti.infer(expr[3], cur_t, cur_s)
                out_lines.append(f"{sc_var} = []")
                out_lines.append(f"{vl_var} = []")
                out_lines.append(f"for {j2_py} in {rng2}:")
                inner_lines: list[str] = []
                sub_jmap = dict(j_map)
                sub_jmap[j2_handle] = j2_py
                s2_t = self.ti.infer(expr[2], cur_t, cur_s)
                s2_py = emit_scalar_at(
                    expr[2], idx_var, sub_jmap, cur_streams, cur_t, cur_s, inner_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )
                v2_py = emit_scalar_at(
                    expr[3], idx_var, sub_jmap, cur_streams, cur_t, cur_s, inner_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )
                for il in inner_lines:
                    out_lines.append(f"    {il}")
                out_lines.append(f"    {sc_var}.append({self._as_float_py(s2_py, s2_t)})")
                out_lines.append(f"    {vl_var}.append({v2_py})")
                if len(expr) == 5:
                    raw_def2 = emit_scalar_at(
                        expr[4], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    def2_t = self.ti.infer(expr[4], cur_t, cur_s)
                    def2_py = self._coerce_default_py(raw_def2, def2_t, vt2, force_real=(h == "attend~"))
                elif h == "attend~":
                    def2_py = self._default_py_expr(
                        _vt_vec(vt2.length, "real", sparse=vt2.sparse, length_py=vt2.length_py) if vt2.kind == "vec" else _VT_REAL
                    )
                else:
                    def2_py = self._default_py_expr(vt2)
                if h == "attend":
                    self._use_helper("_attend_hard")
                    return f"_attend_hard({sc_var}, {vl_var}, {def2_py}, discrete={vt2.is_discrete()})"
                self._use_helper("_attend_soft")
                return f"_attend_soft({sc_var}, {vl_var}, {def2_py})"

            if h == "gather" and len(expr) in (3, 4):
                if len(expr) == 3 and (
                    expr[2] == ["cur-pos"]
                    or (
                        p.ape
                        and expr[2] == "pos"
                        and "pos" not in loc
                        and "pos" not in j_map
                        and cur_streams.get("pos") == "_pos"
                    )
                    or ((not p.ape) and expr[2] == ["-", ["scan", 1, 1], 1])
                ):
                    return emit_scalar_at(
                        expr[1], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                arr_e = expr[1]
                arr_s = cur_streams.get(arr_e) if (isinstance(arr_e, str) and arr_e not in loc) else None
                if arr_s is None and pre_map is not None and id(arr_e) in pre_map:
                    arr_s = pre_map[id(arr_e)]
                idx_py = emit_scalar_at(
                    expr[2], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )
                vt_g = self.ti.infer(arr_e, cur_t, cur_s)
                idx_t_g = self.ti.infer(expr[2], cur_t, cur_s)
                if len(expr) == 4:
                    raw_def_g = emit_scalar_at(
                        expr[3], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    def_t_g = self.ti.infer(expr[3], cur_t, cur_s)
                    def_py = self._coerce_default_py(raw_def_g, def_t_g, vt_g)
                else:
                    def_py = self._default_py_expr(vt_g)
                hi_g = "n" if p.bidirectional else f"({idx_var} + 1)"
                if idx_t_g.kind == "real":
                    self.imports.add("math")
                    rx_v = self._fresh_tmp("_rx_")
                    idx_ref = self._fresh_tmp("_gi_")
                    out_lines.append(f"{rx_v} = {idx_py}")
                    out_lines.append(
                        f"{idx_ref} = int(round({rx_v})) if ({rx_v} is not None and math.isfinite({rx_v}) and math.isclose({rx_v}, round({rx_v}), rel_tol=1e-6, abs_tol=1e-7)) else None"
                    )
                    if arr_s is not None:
                        gv_r = self._mask_real_val_py(f"{arr_s}[{idx_ref}]", vt_g)
                        return f"({gv_r} if ({idx_ref} is not None and 0 <= {idx_ref} < {hi_g}) else {def_py})"
                elif arr_s is not None:
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|\d+", idx_py):
                        idx_ref = idx_py
                        gv_i = self._mask_real_val_py(f"{arr_s}[{idx_ref}]", vt_g)
                        if idx_ref.isdigit():
                            return f"({gv_i} if (0 <= {idx_ref} < {hi_g}) else {def_py})"
                        return f"({gv_i} if ({idx_ref} is not None and 0 <= {idx_ref} < {hi_g}) else {def_py})"
                    idx_ref = self._fresh_tmp("_gi_")
                    out_lines.append(f"{idx_ref} = {idx_py}")
                    gv_i = self._mask_real_val_py(f"{arr_s}[{idx_ref}]", vt_g)
                    return f"({gv_i} if ({idx_ref} is not None and 0 <= {idx_ref} < {hi_g}) else {def_py})"
                # Dependent `arr_e` (mentions loop-local vars): evaluate inline at `idx_ref`!
                if idx_t_g.kind != "real":
                    idx_ref = self._fresh_tmp("_gi_")
                    out_lines.append(f"{idx_ref} = {idx_py}")
                res_g = self._fresh_tmp("_gval_")
                out_lines.append(f"if {idx_ref} is not None and 0 <= {idx_ref} < {hi_g}:")
                arr_lines: list[str] = []
                arr_py = emit_scalar_at(
                    arr_e, idx_ref, j_map, cur_streams, cur_t, cur_s, arr_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )
                for al in arr_lines:
                    out_lines.append(f"    {al}")
                out_lines.append(f"    {res_g} = {self._mask_real_val_py(arr_py, vt_g)}")
                out_lines.append("else:")
                out_lines.append(f"    {res_g} = {def_py}")
                return res_g

            if h == "prev":
                k_val = self.ti.static_int(expr[2], cur_t, cur_s) if len(expr) >= 3 else 1
                if k_val == 0:
                    return emit_scalar_at(
                        expr[1], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                k_py = (
                    str(k_val)
                    if k_val is not None
                    else emit_scalar_at(
                        expr[2], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                )
                src_t = self.ti.infer(expr[1], cur_t, cur_s)
                prev_idx_var = self._fresh_tmp("_pt_")
                src_lines: list[str] = []
                src_py = emit_scalar_at(
                    expr[1], prev_idx_var, j_map, cur_streams, cur_t, cur_s, src_lines,
                    pre_map=pre_map, local_py=loc, local_defs=ldefs,
                )
                pad_lines: list[str] = []
                pad_py = (
                    emit_scalar_at(
                        expr[3], idx_var, j_map, cur_streams, cur_t, cur_s, pad_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    if len(expr) == 4
                    else self._default_py_expr(src_t)
                )
                if not src_lines and not pad_lines:
                    alt_lines: list[str] = []
                    src_inline = emit_scalar_at(
                        expr[1], f"({idx_var} - {k_py})", j_map, cur_streams, cur_t, cur_s, alt_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    if not alt_lines:
                        return f"({src_inline} if {idx_var} >= {k_py} else {pad_py})"
                res_v = self._fresh_tmp("_prev_")
                out_lines.append(f"if {idx_var} >= {k_py}:")
                out_lines.append(f"    {prev_idx_var} = {idx_var} - {k_py}")
                for sl in src_lines:
                    out_lines.append(f"    {sl}")
                out_lines.append(f"    {res_v} = {src_py}")
                out_lines.append("else:")
                for pl in pad_lines:
                    out_lines.append(f"    {pl}")
                out_lines.append(f"    {res_v} = {pad_py}")
                return res_v

            # Any other non-local form: hoist if independent of loop-local vars, else emit inline!
            if h in _NONLOCAL_FORMS:
                active_locals = set(j_map) | set(loc)
                if not _mentions_any(expr, active_locals):
                    sname = emit_stream(expr, cur_streams, cur_t, cur_s)
                    ref_py = f"{sname}[{idx_var}]"
                    if sname in self._dict_scale_streams:
                        self._dict_scales[ref_py] = f"{self._dict_scale_streams[sname]}[{idx_var}]"
                    if sname in self._dict_mode_streams:
                        self._dict_modes[ref_py] = f"{self._dict_mode_streams[sname]}[{idx_var}]"
                    if sname in self._dict_default_streams:
                        self._dict_defaults[ref_py] = f"{self._dict_default_streams[sname]}[{idx_var}]"
                    return ref_py

                if h in ("scan", "scan~"):
                    u_var = self._fresh_tmp("_u_")
                    st_v = self._fresh_tmp("_st_")
                    res_t = self.ti.infer(expr, cur_t, cur_s)
                    dt_s = self.ti.infer(expr[1], cur_t, cur_s)
                    vt = self.ti.infer(expr[2], cur_t, cur_s)
                    is_int_out = (res_t.kind == "int") or (res_t.kind == "vec" and res_t.elem == "int")
                    zero_el = "0" if is_int_out else "0.0"
                    dyn_lazy = (
                        len(expr) == 3
                        and vt.kind == "vec"
                        and not res_t.sparse
                        and res_t.length is None
                        and res_t.length_py is None
                    )
                    if len(expr) == 4:
                        init_t = self.ti.infer(expr[3], cur_t, cur_s)
                        raw_init = emit_scalar_at(
                            expr[3], "0", j_map, cur_streams, cur_t, cur_s, out_lines,
                            pre_map=pre_map, local_py=loc, local_defs=ldefs,
                        )
                        if init_t.kind == "vec":
                            init_py = self._coalesce_vec_py(raw_init, init_t, zero=zero_el)
                        elif is_int_out:
                            init_py = self._coalesce_num_py(raw_init, init_t, zero="0")
                        else:
                            init_py = self._as_float_py(raw_init, init_t)
                    elif dyn_lazy:
                        init_py = "None"
                    elif res_t.kind == "vec":
                        if res_t.sparse:
                            init_py = "{}"
                        else:
                            ln_s = str(res_t.length) if res_t.length is not None else (res_t.length_py or "0")
                            init_py = f"[{zero_el}] * {ln_s}"
                    elif res_t.kind == "int":
                        init_py = "0"
                    else:
                        init_py = "0.0"
                    out_lines.append(f"{st_v} = {init_py}")
                    out_lines.append(f"for {u_var} in range({idx_var} + 1):")
                    u_lines: list[str] = []
                    d_raw = emit_scalar_at(
                        expr[1], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    v_raw = emit_scalar_at(
                        expr[2], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    d_at = (
                        self._coalesce_num_py(d_raw, dt_s, zero="0")
                        if is_int_out
                        else self._as_float_py(d_raw, dt_s)
                    )
                    for ul in u_lines:
                        out_lines.append(f"    {ul}")
                    if vt.kind == "vec":
                        v_at = self._coalesce_vec_py(v_raw, vt, zero=zero_el)
                        self._use_helper("_vadd")
                        self._use_helper("_vmul")
                        if dyn_lazy:
                            vv_t = self._fresh_tmp("_sv_")
                            out_lines.append(f"    {vv_t} = {v_at}")
                            out_lines.append(f"    if {st_v} is None:")
                            out_lines.append(f"        {st_v} = [{zero_el}] * len({vv_t})")
                            out_lines.append(f"    {st_v} = _vadd(_vmul({st_v}, {d_at}), {vv_t})")
                        else:
                            out_lines.append(f"    {st_v} = _vadd(_vmul({st_v}, {d_at}), {v_at})")
                    else:
                        v_at = (
                            self._coalesce_num_py(v_raw, vt, zero="0")
                            if is_int_out
                            else self._as_float_py(v_raw, vt)
                        )
                        out_lines.append(f"    {st_v} = {d_at} * {st_v} + {v_at}")
                    return st_v

                if h == "scan-group":
                    u_var = self._fresh_tmp("_u_")
                    st_v = self._fresh_tmp("_st_")
                    grp = expr[1]
                    et_g = self.ti.infer(expr[2], cur_t, cur_s)
                    if len(expr) == 4:
                        it_g = self.ti.infer(expr[3], cur_t, cur_s)
                        raw_i = emit_scalar_at(
                            expr[3], "0", j_map, cur_streams, cur_t, cur_s, out_lines,
                            pre_map=pre_map, local_py=loc, local_defs=ldefs,
                        )
                        init_py = self._coalesce_num_py(raw_i, it_g, zero="0")
                    else:
                        init_py = "0"
                    if grp == "s3-mul":
                        self._use_helper("s3_mul")
                        out_lines.append(f"{st_v} = {init_py}")
                    elif grp == "d4-mul":
                        self._use_helper("d4_mul")
                        out_lines.append(f"{st_v} = {init_py}")
                    else:
                        mod_p = self.ti.static_int(grp[1], cur_t, cur_s)
                        mod_py = (
                            str(mod_p)
                            if mod_p is not None
                            else emit_scalar_at(
                                grp[1], "0", j_map, cur_streams, cur_t, cur_s, out_lines,
                                pre_map=pre_map, local_py=loc, local_defs=ldefs,
                            )
                        )
                        out_lines.append(f"{st_v} = ({init_py}) % {mod_py}")
                    out_lines.append(f"for {u_var} in range({idx_var} + 1):")
                    u_lines = []
                    e_raw = emit_scalar_at(
                        expr[2], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    e_at = self._coalesce_num_py(e_raw, et_g, zero="0")
                    for ul in u_lines:
                        out_lines.append(f"    {ul}")
                    if grp == "s3-mul":
                        out_lines.append(f"    {st_v} = s3_mul({st_v}, {e_at})")
                    elif grp == "d4-mul":
                        out_lines.append(f"    {st_v} = d4_mul({st_v}, {e_at})")
                    else:
                        out_lines.append(f"    {st_v} = ({st_v} + {e_at}) % {mod_py}")
                    return st_v

                if h in ("scan-dict", "scan-dict~"):
                    u_var = self._fresh_tmp("_u_")
                    dv = self._fresh_tmp("_mem_")
                    dt = self.ti.infer(expr, cur_t, cur_s)
                    dec_t = self.ti.infer(expr[1], cur_t, cur_s)
                    kt = self.ti.infer(expr[2], cur_t, cur_s)
                    vt = self.ti.infer(expr[3], cur_t, cur_s)
                    use_real = dt.dict_val is not None and dt.dict_val.is_real_like()
                    promote_bool = (
                        (not use_real)
                        and dt.dict_val is not None
                        and (
                            (vt.kind == "bool" and dt.dict_val.kind == "int")
                            or (vt.kind == "vec" and vt.elem == "bool" and dt.dict_val.elem == "int")
                        )
                    )
                    out_lines.append(f"{dv} = {{}}")
                    out_lines.append(f"for {u_var} in range({idx_var} + 1):")
                    u_lines = []
                    d_py = emit_scalar_at(
                        expr[1], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    k_py = emit_scalar_at(
                        expr[2], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    v_py = emit_scalar_at(
                        expr[3], u_var, j_map, cur_streams, cur_t, cur_s, u_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    for ul in u_lines:
                        out_lines.append(f"    {ul}")
                    self._emit_dict_update_lines(
                        out_lines,
                        dv,
                        d_py,
                        k_py,
                        kt,
                        v_py,
                        vt,
                        dt.dict_mode,
                        indent="    ",
                        use_real=use_real,
                        dec_nullable=dec_t.nullable,
                        promote_bool=promote_bool,
                    )
                    return dv

                if h == "window":
                    k_val = self.ti.static_int(expr[1], cur_t, cur_s)
                    k_py = (
                        str(k_val)
                        if k_val is not None
                        else emit_scalar_at(
                            expr[1], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                            pre_map=pre_map, local_py=loc, local_defs=ldefs,
                        )
                    )
                    src_t = self.ti.infer(expr[2], cur_t, cur_s)
                    pad_py = self._default_py_expr(src_t)
                    w_res = self._fresh_tmp("_win_")
                    wi = self._fresh_tmp("_wi_")
                    wp = self._fresh_tmp("_wp_")
                    out_lines.append(f"{w_res} = []")
                    out_lines.append(f"for {wi} in range({k_py}):")
                    out_lines.append(f"    if {idx_var} >= {wi}:")
                    out_lines.append(f"        {wp} = {idx_var} - {wi}")
                    w_lines: list[str] = []
                    w_val = emit_scalar_at(
                        expr[2], wp, j_map, cur_streams, cur_t, cur_s, w_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    if src_t.kind == "real" and src_t.nullable:
                        self._use_helper("_f")
                        w_val = f"_f({w_val})"
                    for wl in w_lines:
                        out_lines.append(f"        {wl}")
                    out_lines.append(f"        {w_res}.append({w_val})")
                    out_lines.append("    else:")
                    out_lines.append(f"        {w_res}.append({pad_py})")
                    return w_res

                # Any other dependent non-local macro (`count`, `lookup`, `mean`, `since`, `latch`, `mode`, etc.):
                # expand cleanly to core primitives (`attend`/`prev`/`scan`/`scan-dict`/`scan-group`) and emit inline!
                macro_expr = expr
                if h == "ptr-hop" and len(expr) == 4:
                    k_ph = self.ti.static_int(expr[1], cur_t, cur_s)
                    if k_ph is not None:
                        macro_expr = ["ptr-hop", k_ph, expr[2], expr[3]]
                exp_tool = _MacroExpander(p)
                exp_tool._counter = self._tmp_id + 100
                streams_m = cur_streams
                loc_m = loc
                t_m = cur_t
                s_m = cur_s
                pos_shadowed = p.ape and (
                    ("pos" in loc) or ("pos" in j_map) or (cur_streams.get("pos") != "_pos")
                )
                n_shadowed = ("n" in loc) or ("n" in j_map) or ("n" in cur_streams)
                out_shadowed = exp_tool._has_out_builtin and (
                    ("out" in loc) or ("out" in j_map) or ("out" in cur_streams)
                )
                if pos_shadowed or n_shadowed or out_shadowed:
                    streams_m = dict(cur_streams)
                    loc_m = dict(loc)
                    t_m = dict(cur_t)
                    s_m = dict(cur_s)
                    if pos_shadowed:
                        exp_tool._enter_bind("pos")
                        pos_alias = exp_tool._fresh("pos_orig")
                        exp_tool._pos_sym = pos_alias
                        streams_m[pos_alias] = "_pos"
                        t_m[pos_alias] = _vt_int(p.n)
                    if n_shadowed:
                        exp_tool._enter_bind("n")
                        n_alias = exp_tool._fresh("n_orig")
                        exp_tool._n_sym = n_alias
                        loc_m[n_alias] = "n"
                        t_m[n_alias] = _vt_int()
                        s_m[n_alias] = p.n
                    if out_shadowed:
                        exp_tool._enter_bind("out")
                        out_alias = exp_tool._fresh("out_orig")
                        exp_tool._out_sym = out_alias
                        loc_m[out_alias] = self._out_expr_py()
                        t_m[out_alias] = _vt_int()
                        if self.ti.eff_out is not None:
                            s_m[out_alias] = self.ti.eff_out
                expanded_macro = exp_tool.expand(macro_expr)
                self._tmp_id = exp_tool._counter
                return emit_scalar_at(
                    expanded_macro, idx_var, j_map, streams_m, t_m, s_m, out_lines,
                    pre_map=pre_map, local_py=loc_m, local_defs=ldefs,
                )

            if h in ("let", "let*"):
                lor_m = _match_lorentzian_entropy(expr, self.ti, cur_t, cur_s)
                if lor_m is not None:
                    draft_e, top_v_e = lor_m
                    draft_py = emit_scalar_at(
                        draft_e, idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    top_py = emit_scalar_at(
                        top_v_e, idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                    )
                    self._use_helper("_svec_lorentzian_entropy")
                    return f"_svec_lorentzian_entropy({draft_py}, {top_py}, {self._out_expr_py()})"
                streams2 = dict(cur_streams)
                loc2 = dict(loc)
                ldefs2 = dict(ldefs)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                saved_dec = self.ti.save_decay_state()
                try:
                    if h == "let":
                        rts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                        sis = [self.ti.static_int(b[1], cur_t, cur_s) for b in expr[1]]
                        bound_streams: list[str | None] = []
                        rvs: list[str | None] = []
                        for b in expr[1]:
                            if pre_map is not None and id(b[1]) in pre_map:
                                bound_streams.append(pre_map[id(b[1])])
                                rvs.append(None)
                            elif isinstance(b[1], str) and b[1] not in loc and b[1] in cur_streams:
                                bound_streams.append(cur_streams[b[1]])
                                rvs.append(None)
                            else:
                                bound_streams.append(None)
                                rvs.append(
                                    emit_scalar_at(
                                        b[1], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines,
                                        pre_map=pre_map, local_py=loc, local_defs=ldefs,
                                    )
                                )
                        self.ti.record_let_bindings(expr[1], rts, env=cur_t, sints=cur_s)
                        for b, bs, rv, rt, si in zip(expr[1], bound_streams, rvs, rts, sis):
                            if bs is not None:
                                streams2[b[0]] = bs
                                loc2.pop(b[0], None)
                                ldefs2.pop(b[0], None)
                            else:
                                assert rv is not None
                                vn = self._alloc_local(b[0])
                                out_lines.append(f"{vn} = {rv}")
                                if rt.kind == "dict":
                                    if rv in self._dict_scales:
                                        sc_e = self._dict_scales[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc_e):
                                            self._dict_scales[vn] = sc_e
                                        else:
                                            sc_v = self._fresh_tmp("_dsc_")
                                            out_lines.append(f"{sc_v} = {sc_e}")
                                            self._dict_scales[vn] = sc_v
                                    if rv in self._dict_modes:
                                        dm_e = self._dict_modes[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dm_e):
                                            self._dict_modes[vn] = dm_e
                                        else:
                                            dm_v = self._fresh_tmp("_dm_")
                                            out_lines.append(f"{dm_v} = {dm_e}")
                                            self._dict_modes[vn] = dm_v
                                    if rv in self._dict_defaults:
                                        dd_e = self._dict_defaults[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dd_e):
                                            self._dict_defaults[vn] = dd_e
                                        else:
                                            dd_v = self._fresh_tmp("_dd_")
                                            out_lines.append(f"{dd_v} = {dd_e}")
                                            self._dict_defaults[vn] = dd_v
                                loc2[b[0]] = vn
                                ldefs2[b[0]] = (
                                    b[1], vn, idx_var, dict(j_map), dict(cur_streams),
                                    dict(cur_t), dict(cur_s), dict(loc), dict(ldefs),
                                )
                                streams2.pop(b[0], None)
                            loc_t[b[0]] = rt
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    else:
                        for b in expr[1]:
                            rt = self.ti.infer(b[1], loc_t, loc_s)
                            si = self.ti.static_int(b[1], loc_t, loc_s)
                            if pre_map is not None and id(b[1]) in pre_map:
                                streams2[b[0]] = pre_map[id(b[1])]
                                loc2.pop(b[0], None)
                                ldefs2.pop(b[0], None)
                            elif isinstance(b[1], str) and b[1] not in loc2 and b[1] in streams2:
                                streams2[b[0]] = streams2[b[1]]
                                loc2.pop(b[0], None)
                                ldefs2.pop(b[0], None)
                            else:
                                snap_streams = dict(streams2)
                                snap_t = dict(loc_t)
                                snap_s = dict(loc_s)
                                snap_loc = dict(loc2)
                                snap_ldefs = dict(ldefs2)
                                rv = emit_scalar_at(
                                    b[1], idx_var, j_map, streams2, loc_t, loc_s, out_lines,
                                    pre_map=pre_map, local_py=loc2, local_defs=ldefs2,
                                )
                                vn = self._alloc_local(b[0])
                                out_lines.append(f"{vn} = {rv}")
                                if rt.kind == "dict":
                                    if rv in self._dict_scales:
                                        sc_e = self._dict_scales[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc_e):
                                            self._dict_scales[vn] = sc_e
                                        else:
                                            sc_v = self._fresh_tmp("_dsc_")
                                            out_lines.append(f"{sc_v} = {sc_e}")
                                            self._dict_scales[vn] = sc_v
                                    if rv in self._dict_modes:
                                        dm_e = self._dict_modes[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dm_e):
                                            self._dict_modes[vn] = dm_e
                                        else:
                                            dm_v = self._fresh_tmp("_dm_")
                                            out_lines.append(f"{dm_v} = {dm_e}")
                                            self._dict_modes[vn] = dm_v
                                    if rv in self._dict_defaults:
                                        dd_e = self._dict_defaults[rv]
                                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dd_e):
                                            self._dict_defaults[vn] = dd_e
                                        else:
                                            dd_v = self._fresh_tmp("_dd_")
                                            out_lines.append(f"{dd_v} = {dd_e}")
                                            self._dict_defaults[vn] = dd_v
                                loc2[b[0]] = vn
                                ldefs2[b[0]] = (
                                    b[1], vn, idx_var, dict(j_map), snap_streams,
                                    snap_t, snap_s, snap_loc, snap_ldefs,
                                )
                                streams2.pop(b[0], None)
                            loc_t[b[0]] = rt
                            self.ti.record_binding(b[0], b[1], rt, env=loc_t, sints=loc_s)
                            if si is not None:
                                loc_s[b[0]] = si
                            else:
                                loc_s.pop(b[0], None)
                    res = "None"
                    for e in expr[2:]:
                        res = emit_scalar_at(
                            e, idx_var, j_map, streams2, loc_t, loc_s, out_lines,
                            pre_map=pre_map, local_py=loc2, local_defs=ldefs2,
                        )
                    return res
                finally:
                    self.ti.restore_decay_state(saved_dec)

            def _rec(
                sub_e: Any,
                sub_py: dict[str, str],
                sub_t: dict[str, _VType],
                sub_s: dict[str, int],
                sub_buf: list[str] = out_lines,
            ) -> str:
                return emit_scalar_at(
                    sub_e, idx_var, j_map, cur_streams, sub_t, sub_s, sub_buf,
                    pre_map=pre_map, local_py=sub_py, local_defs=ldefs,
                )

            return self._emit_local_expr(expr, loc, cur_t, cur_s, _rec, out_lines, indent="")

        # Emit top-level body statements
        last_stream = ""
        for stmt in p.body:
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
                name, rhs = stmt[1], stmt[2]
                rt = self.ti.infer(rhs, env_t, sints)
                sname = emit_stream(rhs, env_streams, env_t, sints, prefer_name=name)
                if name in self.glosses and body_lines:
                    body_lines[-1] += f"  # {self.glosses[name]}"
                env_streams[name] = sname
                env_t[name] = rt
                self.ti.record_binding(name, rhs, rt, env=env_t, sints=sints)
                si = self.ti.static_int(rhs, env_t, sints)
                if si is not None:
                    sints[name] = si
                else:
                    sints.pop(name, None)
            else:
                last_stream = emit_stream(stmt, env_streams, env_t, sints, prefer_name="result")

        if p.readout == "last":
            body_lines.append(f"    return {last_stream}[-1]")
        else:
            body_lines.append(f"    return {last_stream}")
        return body_lines

    # --- Shared local expression lowerer ---------------------------------------------------------

    def _emit_dict_update_lines(
        self,
        lines: list[str],
        dv: str,
        dec_py: str,
        k_py: str,
        kt: _VType,
        v_py: str,
        vt: _VType,
        mode: str,
        *,
        indent: str,
        use_real: bool = False,
        dec_nullable: bool = False,
        scale_var: str | None = None,
        promote_bool: bool = False,
    ) -> None:
        # 1. Retention / reset BEFORE write
        if dec_py not in ("1", "1.0"):
            dvar = self._fresh_tmp("_dec_")
            lines.append(f"{indent}{dvar} = {dec_py}")
            if dec_nullable:
                lines.append(f"{indent}if {dvar} is None:")
                lines.append(f"{indent}    {dvar} = 0.0")
            if scale_var is not None:
                lines.append(f"{indent}if {dvar} == 0:")
                lines.append(f"{indent}    {dv}.clear()")
                lines.append(f"{indent}    {scale_var} = 1.0")
                lines.append(f"{indent}elif {dvar} != 1:")
                lines.append(f"{indent}    {scale_var} *= {dvar}")
                lines.append(f"{indent}    if abs({scale_var}) < 1e-100 or abs({scale_var}) > 1e100:")
                if vt.kind == "vec":
                    self._use_helper("_vmul")
                    lines.append(f"{indent}        {dv} = {{_k: _vmul(_v, {scale_var}) for _k, _v in {dv}.items()}}")
                else:
                    lines.append(f"{indent}        {dv} = {{_k: _v * {scale_var} for _k, _v in {dv}.items()}}")
                lines.append(f"{indent}        {scale_var} = 1.0")
            else:
                lines.append(f"{indent}if {dvar} == 0:")
                lines.append(f"{indent}    {dv}.clear()")
                lines.append(f"{indent}elif {dvar} != 1:")
                if vt.kind == "vec":
                    self._use_helper("_vmul")
                    lines.append(f"{indent}    {dv} = {{_k: _vmul(_v, {dvar}) for _k, _v in {dv}.items()}}")
                elif (not use_real) and vt.nullable:
                    lines.append(f"{indent}    {dv} = {{_k: (None if _v is None else _v * {dvar}) for _k, _v in {dv}.items()}}")
                else:
                    lines.append(f"{indent}    {dv} = {{_k: _v * {dvar} for _k, _v in {dv}.items()}}")

        # 2. Key validity (skip if None or composite vec containing None)
        kvar = self._fresh_tmp("_k_")
        if kt.kind == "vec":
            lines.append(f"{indent}{kvar} = tuple({k_py})")
            cond = f"all(_e is not None for _e in {kvar})"
        else:
            lines.append(f"{indent}{kvar} = {k_py}")
            cond = f"{kvar} is not None"

        lines.append(f"{indent}if {cond}:")
        vvar = self._fresh_tmp("_v_")
        if use_real and vt.nullable:
            if vt.kind == "vec" and not vt.sparse:
                v_src = self._hoist_if_walrus(v_py, lines, indent=f"{indent}    ")
                lines.append(f"{indent}    {vvar} = [0.0 if _e is None else float(_e) for _e in {v_src}]")
            elif vt.kind != "vec":
                lines.append(f"{indent}    {vvar} = {v_py}")
                lines.append(f"{indent}    if {vvar} is None:")
                lines.append(f"{indent}        {vvar} = 0.0")
                lines.append(f"{indent}    else:")
                lines.append(f"{indent}        {vvar} = float({vvar})")
            else:
                lines.append(f"{indent}    {vvar} = {v_py}")
        elif use_real and not vt.is_real_like():
            if vt.kind == "vec" and not vt.sparse:
                v_src = self._hoist_if_walrus(v_py, lines, indent=f"{indent}    ")
                lines.append(f"{indent}    {vvar} = [float(_e) for _e in {v_src}]")
            elif vt.kind != "vec":
                lines.append(f"{indent}    {vvar} = float({v_py})")
            else:
                lines.append(f"{indent}    {vvar} = {v_py}")
        elif promote_bool:
            if vt.kind == "vec" and not vt.sparse:
                v_src = self._hoist_if_walrus(v_py, lines, indent=f"{indent}    ")
                lines.append(f"{indent}    {vvar} = [int(_e) for _e in {v_src}]")
            elif vt.kind == "bool":
                lines.append(f"{indent}    {vvar} = int({v_py})")
            else:
                lines.append(f"{indent}    {vvar} = {v_py}")
        else:
            lines.append(f"{indent}    {vvar} = {v_py}")

        if scale_var is not None:
            if mode == "overwrite":
                if vt.kind == "vec":
                    self._use_helper("_vmul")
                    lines.append(f"{indent}    {dv}[{kvar}] = _vmul({vvar}, 1.0 / {scale_var})")
                else:
                    lines.append(f"{indent}    {dv}[{kvar}] = {vvar} / {scale_var}")
            elif mode == "add":
                sv_tmp = self._fresh_tmp("_sv_")
                if vt.kind == "vec":
                    self._use_helper("_vmul")
                    self._use_helper("_vadd")
                    lines.append(f"{indent}    {sv_tmp} = _vmul({vvar}, 1.0 / {scale_var})")
                    lines.append(f"{indent}    {dv}[{kvar}] = _vadd({dv}[{kvar}], {sv_tmp}) if {kvar} in {dv} else {sv_tmp}")
                else:
                    lines.append(f"{indent}    {sv_tmp} = {vvar} / {scale_var}")
                    lines.append(f"{indent}    {dv}[{kvar}] = {dv}[{kvar}] + {sv_tmp} if {kvar} in {dv} else {sv_tmp}")
            elif mode == "flip":
                sv_tmp = self._fresh_tmp("_sv_")
                if vt.kind == "vec":
                    self._use_helper("_vmul")
                    self._use_helper("_vsub")
                    lines.append(f"{indent}    {sv_tmp} = _vmul({vvar}, 2.0 / {scale_var})")
                    lines.append(f"{indent}    {dv}[{kvar}] = _vsub({sv_tmp}, {dv}[{kvar}]) if {kvar} in {dv} else {sv_tmp}")
                else:
                    lines.append(f"{indent}    {sv_tmp} = 2.0 * {vvar} / {scale_var}")
                    lines.append(f"{indent}    {dv}[{kvar}] = {sv_tmp} - {dv}[{kvar}] if {kvar} in {dv} else {sv_tmp}")
            return

        if mode == "overwrite":
            if (not use_real) and vt.kind == "int" and vt.nullable:
                lines.append(f"{indent}    if {vvar} is None:")
                lines.append(f"{indent}        {dv}.pop({kvar}, None)")
                lines.append(f"{indent}    else:")
                lines.append(f"{indent}        {dv}[{kvar}] = {vvar}")
            else:
                lines.append(f"{indent}    {dv}[{kvar}] = {vvar}")
        elif mode == "add":
            if vt.kind == "vec" or ((not use_real) and vt.nullable):
                self._use_helper("_vadd")
                lines.append(f"{indent}    {dv}[{kvar}] = _vadd({dv}[{kvar}], {vvar}) if {kvar} in {dv} else {vvar}")
            elif vt.kind == "bool":
                lines.append(f"{indent}    {dv}[{kvar}] = {dv}[{kvar}] + int({vvar}) if {kvar} in {dv} else int({vvar})")
            else:
                lines.append(f"{indent}    {dv}[{kvar}] = {dv}[{kvar}] + {vvar} if {kvar} in {dv} else {vvar}")
        elif mode == "flip":
            if vt.kind == "vec":
                self._use_helper("_vmul")
                self._use_helper("_vsub")
                lines.append(
                    f"{indent}    {dv}[{kvar}] = _vsub(_vmul({vvar}, 2.0), {dv}[{kvar}]) if {kvar} in {dv} else _vmul({vvar}, 2.0)"
                )
            else:
                lines.append(
                    f"{indent}    {dv}[{kvar}] = 2.0 * {vvar} - {dv}[{kvar}] if {kvar} in {dv} else 2.0 * {vvar}"
                )

    def _emit_dict_read_expr(
        self,
        dict_py: str,
        q_py: str,
        qt: _VType,
        def_py: str,
        vt: _VType,
        mode: str,
        *,
        scale_var: str | None = None,
        mode_var: str | None = None,
        default_var: str | None = None,
        has_explicit_def: bool = False,
        out_lines: list[str] | None = None,
        indent: str = "",
    ) -> str:
        def _zero_for_add() -> str:
            if vt.kind == "int":
                return "0"
            if vt.kind == "vec" and vt.elem == "int":
                if vt.sparse:
                    return "{}"
                ln = str(vt.length) if vt.length is not None else (vt.length_py or "0")
                return f"[0] * {ln}"
            return self._default_py_expr(
                _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            )

        def _zero_for_flip() -> str:
            return self._default_py_expr(
                _vt_vec(vt.length, "real", sparse=vt.sparse, length_py=vt.length_py) if vt.kind == "vec" else _VT_REAL
            )

        if (not has_explicit_def) and default_var is not None:
            eff_def = default_var
        elif mode_var is not None:
            m_ref = mode_var
            if out_lines is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", m_ref):
                m_ref = self._fresh_tmp("_dm_")
                out_lines.append(f"{indent}{m_ref} = {mode_var}")
            if default_var is not None:
                eff_def = f"({def_py} if {m_ref} == 'overwrite' else {default_var})"
            else:
                add_z = _zero_for_add()
                flip_z = _zero_for_flip()
                if add_z == flip_z:
                    eff_def = f"({def_py} if {m_ref} == 'overwrite' else {add_z})"
                else:
                    eff_def = f"({def_py} if {m_ref} == 'overwrite' else ({add_z} if {m_ref} == 'add' else {flip_z}))"
        elif mode == "add":
            eff_def = _zero_for_add()
        elif mode == "flip":
            eff_def = _zero_for_flip()
        else:
            eff_def = def_py
        if scale_var is not None:
            d_ref = dict_py
            if out_lines is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", d_ref):
                d_ref = self._fresh_tmp("_dv_")
                out_lines.append(f"{indent}{d_ref} = {dict_py}")
            sc_ref = scale_var
            if out_lines is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?", sc_ref):
                sc_ref = self._fresh_tmp("_sc_")
                out_lines.append(f"{indent}{sc_ref} = {scale_var}")
            if vt.kind == "vec":
                self._use_helper("_vmul")
                hit_fn = lambda k_e: f"_vmul({d_ref}[{k_e}], {sc_ref})"
            else:
                hit_fn = lambda k_e: f"({d_ref}[{k_e}] * {sc_ref})"
            if qt.kind == "vec":
                qk = self._fresh_tmp("_qk_")
                if out_lines is not None:
                    out_lines.append(f"{indent}{qk} = tuple({q_py})")
                    return f"({hit_fn(qk)} if (all(_e is not None for _e in {qk}) and {qk} in {d_ref}) else {eff_def})"
                return f"({hit_fn(f'tuple({q_py})')} if (all(_e is not None for _e in {q_py}) and tuple({q_py}) in {d_ref}) else {eff_def})"
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+", q_py):
                if qt.nullable:
                    return f"({hit_fn(q_py)} if ({q_py} is not None and {q_py} in {d_ref}) else {eff_def})"
                return f"({hit_fn(q_py)} if {q_py} in {d_ref} else {eff_def})"
            qk = self._fresh_tmp("_qk_")
            if out_lines is not None:
                out_lines.append(f"{indent}{qk} = {q_py}")
                if qt.nullable:
                    return f"({hit_fn(qk)} if ({qk} is not None and {qk} in {d_ref}) else {eff_def})"
                return f"({hit_fn(qk)} if {qk} in {d_ref} else {eff_def})"
            if qt.nullable:
                return f"({hit_fn(qk)} if (({qk} := {q_py}) is not None and {qk} in {d_ref}) else {eff_def})"
            return f"({hit_fn(qk)} if ({qk} := {q_py}) in {d_ref} else {eff_def})"
        if qt.kind == "vec":
            if out_lines is not None and (":=" in q_py or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", q_py)):
                qk = self._fresh_tmp("_qk_")
                out_lines.append(f"{indent}{qk} = tuple({q_py})")
                return f"({dict_py}.get({qk}, {eff_def}) if all(_e is not None for _e in {qk}) else {eff_def})"
            return f"({dict_py}.get(tuple({q_py}), {eff_def}) if all(_e is not None for _e in {q_py}) else {eff_def})"
        if qt.nullable:
            if out_lines is not None and ":=" in q_py:
                qk = self._fresh_tmp("_qk_")
                out_lines.append(f"{indent}{qk} = {q_py}")
                return f"({dict_py}.get({qk}, {eff_def}) if {qk} is not None else {eff_def})"
            return f"({dict_py}.get({q_py}, {eff_def}) if {q_py} is not None else {eff_def})"
        return f"{dict_py}.get({q_py}, {eff_def})"

    def _is_none_check_py(
        self,
        sub_expr: Any,
        rec: Callable[..., str],
        cur_py: dict[str, str],
        cur_t: dict[str, _VType],
        cur_s: dict[str, int],
        *,
        negated: bool,
    ) -> str:
        t_lit = "False" if negated else "True"
        f_lit = "True" if negated else "False"
        if sub_expr == "'none":
            return t_lit
        if (
            _is_num(sub_expr)
            or _is_bool_lit(sub_expr)
            or shrdlu._is_neg_inf(sub_expr)
            or asm.is_str_lit(sub_expr)
            or (shrdlu._is_sym(sub_expr) and sub_expr != "'none")
        ):
            return f_lit
        at = self.ti.infer(sub_expr, cur_t, cur_s)
        if at.kind not in ("int", "real"):
            return f_lit
        a_py = rec(sub_expr, cur_py, cur_t, cur_s)
        if a_py == "None":
            return t_lit
        if re.fullmatch(r"\(?-?\d+(?:\.\d+)?\)?|True|False|'[^']*'|\"[^\"]*\"", a_py):
            return f_lit
        op = "is not None" if negated else "is None"
        return f"({a_py} {op})"

    def _eq_expr(self, a_py: str, b_py: str, at: _VType, bt: _VType) -> str:
        if at.sparse or bt.sparse:
            self._use_helper("_svec_eq")
            return f"_svec_eq({a_py}, {b_py})"
        if at.kind == "real" or bt.kind == "real" or at.kind == "vec" or bt.kind == "vec":
            self._use_helper("_eq")
            return f"_eq({a_py}, {b_py})"
        return f"({a_py} == {b_py})"

    def _cmp_expr(self, op: str, a_py: str, b_py: str, at: _VType, bt: _VType) -> str:
        if at.nullable or bt.nullable:
            hmap = {"<": "_lt", "<=": "_le", ">": "_gt", ">=": "_ge"}
            self._use_helper(hmap[op])
            return f"{hmap[op]}({a_py}, {b_py})"
        return f"({a_py} {op} {b_py})"

    def _nullable_binop(self, a_py: str, b_py: str, at: _VType, bt: _VType, op_str: str) -> str:
        checks = []
        if at.nullable:
            checks.append(f"{a_py} is None")
        if bt.nullable:
            checks.append(f"{b_py} is None")
        cond = " or ".join(checks)
        return f"(None if ({cond}) else ({a_py} {op_str} {b_py}))"

    def _emit_local_expr(
        self,
        expr: list[Any],
        cur_py: dict[str, str],
        cur_t: dict[str, _VType],
        cur_s: dict[str, int],
        rec: Callable[..., str],
        out_lines: list[str],
        *,
        indent: str,
    ) -> str:
        h = expr[0]

        if h == "?":
            self._use_helper("opaque_hole")
            in_args = [rec(a, cur_py, cur_t, cur_s) for a in expr[1][1:]]
            tp = expr[2][1]
            if tp == "real":
                ot = "'real'"
            elif tp == "bool":
                ot = "'bool'"
            elif tp == "int" or (isinstance(tp, list) and tp[:1] == ["int"]):
                ot = "'int'"
            elif isinstance(tp, list) and tp[:1] == ["vec"]:
                if tp[1] == "out" and self.use_sparse_out:
                    ot = "'vec_out'"
                else:
                    ln = self.ti.static_int(tp[1], cur_t, cur_s)
                    ln_py = str(ln) if ln is not None else rec(tp[1], cur_py, cur_t, cur_s)
                    ot = f"('vec', {ln_py})"
            else:
                ot = "'real'"
            tup = "(" + ", ".join(in_args) + ("," if len(in_args) == 1 else "") + ")"
            return f"opaque_hole(inputs={tup}, out_type={ot})"

        if h == "len":
            vt = self.ti.infer(expr[1], cur_t, cur_s)
            if vt.kind != "vec":
                raise ValueError(f"(len ...) requires vec, got {vt.kind}")
            if vt.sparse:
                return self._out_expr_py()
            return f"len({rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "domain":
            st = self.ti.infer(expr[1], cur_t, cur_s)
            return str(st.domain) if st.domain is not None else (st.domain_py or "None")

        if h == "real":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            if at.kind == "vec":
                if at.sparse:
                    return a_py
                a_py = self._hoist_if_walrus(a_py, out_lines, indent=indent)
                if at.nullable:
                    return f"[None if _x is None else float(_x) for _x in {a_py}]"
                return f"[float(_x) for _x in {a_py}]"
            if at.nullable:
                return f"(None if {a_py} is None else float({a_py}))"
            return f"float({a_py})"

        if h == "int":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            if at.kind == "int":
                return a_py
            if at.kind == "bool":
                return f"int({a_py})"
            if at.nullable:
                return f"(None if {a_py} is None else int(round({a_py})))"
            return f"int(round({a_py}))"

        if h == "vec":
            ets = [self.ti.infer(e, cur_t, cur_s) for e in expr[1:]]
            is_real_vec = any(et.kind == "real" for et in ets)
            elems = []
            for e, et in zip(expr[1:], ets):
                e_py = rec(e, cur_py, cur_t, cur_s)
                if is_real_vec and et.nullable:
                    e_py = self._coalesce_num_py(e_py, et, zero="0.0")
                elems.append(e_py)
            return "[" + ", ".join(elems) + "]"

        if h == "vec-of":
            iv, bnd = expr[1]
            # Sparse zero-vector `(vec-of (c out) 0.0)` lowers to `{}` on tokenizer-backed models!
            if self.use_sparse_out and bnd == "out":
                b_in = expr[2]
                if (_is_num(b_in) and float(b_in) == 0.0) or b_in in (["real", 0], ["real", 0.0]):
                    return "{}"
            c_val = self.ti.static_int(bnd, cur_t, cur_s)
            lp = None if c_val is not None else self.ti.static_int_py(bnd, cur_t, cur_s)
            # If body contains non-local ops depending on static loop index `iv` (e.g. `ptr-hop`, `prev`), unroll!
            if (
                c_val is not None
                and not _mentions_any(bnd, {"n"})
                and c_val <= 64
                and _has_any_form(expr[2], _NONLOCAL_FORMS)
                and _mentions_any(expr[2], {iv})
            ):
                sub_exprs = [_subst_var_preserve(expr[2], iv, ci) for ci in range(c_val)]
                sub_ts = [self.ti.infer(se, cur_t, cur_s) for se in sub_exprs]
                is_real_vo = any(st.kind == "real" for st in sub_ts)
                elems = []
                for se, st in zip(sub_exprs, sub_ts):
                    e_py = rec(se, cur_py, cur_t, cur_s, out_lines)
                    if is_real_vo and st.nullable:
                        e_py = self._coalesce_num_py(e_py, st, zero="0.0")
                    elems.append(e_py)
                return "[" + ", ".join(elems) + "]"
            bnd_py = (
                str(c_val)
                if (c_val is not None and not _mentions_any(bnd, {"n"}))
                else rec(bnd, cur_py, cur_t, cur_s, out_lines)
            )
            bnd_py = self._hoist_if_walrus(bnd_py, out_lines, indent=indent)
            iv_py = self._alloc_local(iv)
            loc_py = dict(cur_py)
            loc_py[iv] = iv_py
            loc_t = dict(cur_t)
            loc_t[iv] = _vt_int(c_val, domain_py=lp)
            loc_s = dict(cur_s)
            loc_s.pop(iv, None)
            saved_dec = self.ti.save_decay_state()
            self.ti.dec_classes[iv] = "real"
            self.ti.const_sints.pop(iv, None)
            self.ti.sints_py.pop(iv, None)
            try:
                bt_vo = self.ti.infer(expr[2], loc_t, loc_s)
                vo_lines: list[str] = []
                b_py = rec(expr[2], loc_py, loc_t, loc_s, vo_lines)
            finally:
                self.ti.restore_decay_state(saved_dec)
            if bt_vo.kind == "real" and bt_vo.nullable:
                b_py = self._coalesce_num_py(b_py, bt_vo, zero="0.0")
            if vo_lines:
                acc_v = self._fresh_tmp("_vec_")
                out_lines.append(f"{indent}{acc_v} = []")
                out_lines.append(f"{indent}for {iv_py} in range({bnd_py}):")
                for vl in vo_lines:
                    out_lines.append(f"{indent}    {vl}")
                out_lines.append(f"{indent}    {acc_v}.append({b_py})")
                return acc_v
            return f"[{b_py} for {iv_py} in range({bnd_py})]"

        if h == "one-hot":
            tok_py = rec(expr[1], cur_py, cur_t, cur_s)
            tt = self.ti.infer(expr[1], cur_t, cur_s)
            if (len(expr) == 2 or expr[2] == "out") and self.use_sparse_out:
                if (not self._int_token_mode) and tt.kind == "int":
                    if tt.nullable:
                        tv = self._fresh_tmp("_tok_")
                        out_lines.append(f"{indent}{tv} = {tok_py}")
                        return f"({{{tv}: 1.0}} if {tv} is not None else {{}})"
                    return f"{{{tok_py}: 1.0}}"
                if tt.kind == "real" or self.ti.eff_vocab is None:
                    self._use_helper("_svec_one_hot")
                    if self.ti.eff_vocab is not None:
                        return f"_svec_one_hot({tok_py}, {self.ti.eff_vocab})"
                    return f"_svec_one_hot({tok_py})"
                tv = tok_py
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+", tv):
                    tv = self._fresh_tmp("_tok_")
                    out_lines.append(f"{indent}{tv} = {tok_py}")
                tv_k = f"int({tv})" if tt.kind == "bool" else tv
                if tt.nullable:
                    return f"({{{tv_k}: 1.0}} if ({tv} is not None and 0 <= {tv_k} < {self.ti.eff_vocab}) else {{}})"
                return f"({{{tv_k}: 1.0}} if 0 <= {tv_k} < {self.ti.eff_vocab} else {{}})"
            c_py = str(self.ti.eff_out) if len(expr) == 2 else rec(expr[2], cur_py, cur_t, cur_s)
            c_py = self._hoist_if_walrus(c_py, out_lines, indent=indent)
            if self.prog.tokenizer is not None and self._has_str_lits and not _is_int_lit(expr[1]):
                self._use_helper("_tok_id")
                tok_cmp = f"_tok_id({tok_py})"
            else:
                tok_cmp = tok_py
            if tt.kind == "real":
                self.imports.add("math")
                tv = tok_cmp
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", tv):
                    tv = self._fresh_tmp("_tok_")
                    out_lines.append(f"{indent}{tv} = {tok_cmp}")
                if tt.nullable:
                    return f"[1.0 if ({tv} is not None and math.isclose(_c, {tv}, rel_tol=1e-6, abs_tol=1e-7)) else 0.0 for _c in range({c_py})]"
                return f"[1.0 if math.isclose(_c, {tv}, rel_tol=1e-6, abs_tol=1e-7) else 0.0 for _c in range({c_py})]"
            return f"[1.0 if _c == {tok_cmp} else 0.0 for _c in range({c_py})]"

        if h == "vote":
            cond_py = rec(expr[1], cur_py, cur_t, cur_s)
            tgts_py = rec(expr[2], cur_py, cur_t, cur_s)
            tgts_t = self.ti.infer(expr[2], cur_t, cur_s)
            w_nullable = False
            wv = ""
            if len(expr) == 4:
                w_py = rec(expr[3], cur_py, cur_t, cur_s)
                wt = self.ti.infer(expr[3], cur_t, cur_s)
                if wt.nullable:
                    w_nullable = True
                    wv = self._fresh_tmp("_wv_")
                    out_lines.append(f"{indent}{wv} = {w_py}")
                    w_float = f"(0.0 if {wv} is None else float({wv}))"
                else:
                    w_float = f"float({w_py})"
            else:
                w_float = "1.0"
            if self.use_sparse_out:
                tgts_py = self._hoist_if_walrus(tgts_py, out_lines, indent=indent)
                if not self._int_token_mode:
                    return f"({{_k: {w_float} for _k in {tgts_py} if _k is not None}} if {cond_py} else {{}})"
                if tgts_t.elem == "real" or self.ti.eff_vocab is None:
                    self._use_helper("_svec_vote")
                    if self.ti.eff_vocab is not None:
                        return f"_svec_vote({cond_py}, {tgts_py}, {w_float}, {self.ti.eff_vocab})"
                    return f"_svec_vote({cond_py}, {tgts_py}, {w_float})"
                if tgts_t.elem == "bool":
                    return f"({{int(_k): {w_float} for _k in {tgts_py} if _k is not None and 0 <= int(_k) < {self.ti.eff_vocab}}} if {cond_py} else {{}})"
                return f"({{_k: {w_float} for _k in {tgts_py} if _k is not None and 0 <= _k < {self.ti.eff_vocab}}} if {cond_py} else {{}})"
            c_py = str(self.ti.eff_out)
            needs_tok_id = (
                self.prog.tokenizer is not None
                and self._has_str_lits
                and not (
                    isinstance(expr[2], list)
                    and expr[2][:1] == ["vec"]
                    and all(_is_int_lit(e) for e in expr[2][1:])
                )
            )
            if needs_tok_id:
                self._use_helper("_tok_id")
                tgts_py = self._hoist_if_walrus(tgts_py, out_lines, indent=indent)
                tset_v = self._fresh_tmp("_vt_")
                out_lines.append(f"{indent}{tset_v} = {{_tok_id(_k) for _k in {tgts_py} if _k is not None}}")
                tset_py = tset_v
            elif tgts_t.elem == "real":
                self.imports.add("math")
                tgts_py = self._hoist_if_walrus(tgts_py, out_lines, indent=indent)
                tset_v = self._fresh_tmp("_vt_")
                out_lines.append(
                    f"{indent}{tset_v} = {{int(round(_k)) for _k in {tgts_py} if _k is not None and math.isfinite(_k) and math.isclose(_k, round(_k), rel_tol=1e-6, abs_tol=1e-7)}}"
                )
                tset_py = tset_v
            elif isinstance(expr[2], list) and expr[2][:1] == ["vec"]:
                if len(expr[2]) == 1:
                    tset_py = "frozenset()"
                else:
                    set_elems = [rec(e, cur_py, cur_t, cur_s) for e in expr[2][1:]]
                    tset_py = "{" + ", ".join(set_elems) + "}"
            else:
                tgts_py = self._hoist_if_walrus(tgts_py, out_lines, indent=indent)
                tset_v = self._fresh_tmp("_vt_")
                out_lines.append(f"{indent}{tset_v} = frozenset({tgts_py})")
                tset_py = tset_v
            if w_nullable:
                cv_v = cond_py
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|True|False", cv_v):
                    cv_v = self._fresh_tmp("_vc_")
                    out_lines.append(f"{indent}{cv_v} = {cond_py}")
                return f"([None] * {c_py} if ({cv_v} and {wv} is None) else [(float({wv}) if (_c in {tset_py} and {cv_v}) else 0.0) for _c in range({c_py})])"
            return f"[({w_float} if (_c in {tset_py} and {cond_py}) else 0.0) for _c in range({c_py})]"

        if h == "cumsum":
            vt = self.ti.infer(expr[1], cur_t, cur_s)
            self._use_helper("_cumsum")
            if vt.elem == "real":
                return f"_cumsum({rec(expr[1], cur_py, cur_t, cur_s)}, real=True)"
            return f"_cumsum({rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "dot":
            ut = self.ti.infer(expr[1], cur_t, cur_s)
            vt = self.ti.infer(expr[2], cur_t, cur_s)
            u_py = rec(expr[1], cur_py, cur_t, cur_s)
            v_py = rec(expr[2], cur_py, cur_t, cur_s)
            is_real = ut.elem == "real" or vt.elem == "real" or ut.sparse or vt.sparse
            if ut.nullable or vt.nullable or ut.sparse or vt.sparse:
                self._use_helper("_dot")
                if is_real:
                    return f"_dot({u_py}, {v_py}, real=True)"
                return f"_dot({u_py}, {v_py})"
            u_py = self._hoist_if_walrus(u_py, out_lines, indent=indent)
            v_py = self._hoist_if_walrus(v_py, out_lines, indent=indent)
            return f"sum(_a * _b for _a, _b in zip({u_py}, {v_py}))"

        if h == "bin":
            x_py = rec(expr[1], cur_py, cur_t, cur_s)
            xt = self.ti.infer(expr[1], cur_t, cur_s)
            cuts_t = self.ti.infer(expr[2], cur_t, cur_s)
            cuts_py = rec(expr[2], cur_py, cur_t, cur_s)
            x_py = self._hoist_if_walrus(x_py, out_lines, indent=indent)
            cuts_py = self._hoist_if_walrus(cuts_py, out_lines, indent=indent)
            if xt.nullable or cuts_t.nullable:
                self._use_helper("_ge")
                return f"sum(1 for _c in {cuts_py} if _ge({x_py}, _c))"
            return f"sum(1 for _c in {cuts_py} if {x_py} >= _c)"

        if h == "ref":
            ct = self.ti.infer(expr[1], cur_t, cur_s)
            if ct.kind == "dict" and isinstance(expr[1], list) and len(expr[1]) == 4 and expr[1][0] == "if":
                t1 = self.ti.infer(expr[1][2], cur_t, cur_s)
                t2 = self.ti.infer(expr[1][3], cur_t, cur_s)
                if t1.kind == "dict" and t2.kind == "dict" and (
                    t1.dict_mode != t2.dict_mode
                    or self._dict_natural_default(t1) != self._dict_natural_default(t2)
                ):
                    cond_py = rec(expr[1][1], cur_py, cur_t, cur_s)
                    k_py = rec(expr[2], cur_py, cur_t, cur_s)
                    kt = self.ti.infer(expr[2], cur_t, cur_s)
                    k_ref = k_py
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+", k_ref):
                        k_ref = self._fresh_tmp("_qk_")
                        out_lines.append(f"{indent}{k_ref} = {k_py}")
                    d1_py = rec(expr[1][2], cur_py, cur_t, cur_s)
                    d2_py = rec(expr[1][3], cur_py, cur_t, cur_s)
                    vt1 = t1.dict_val or _VT_REAL
                    vt2 = t2.dict_val or _VT_REAL
                    if len(expr) == 4:
                        raw_def_r = rec(expr[3], cur_py, cur_t, cur_s)
                        def_t_r = self.ti.infer(expr[3], cur_t, cur_s)
                        def1 = self._coerce_default_py(raw_def_r, def_t_r, vt1)
                        def2 = self._coerce_default_py(raw_def_r, def_t_r, vt2)
                    else:
                        def1 = self._default_py_expr(vt1)
                        def2 = self._default_py_expr(vt2)
                    r1 = self._emit_dict_read_expr(
                        d1_py, k_ref, kt, def1, vt1, t1.dict_mode,
                        scale_var=self._dict_scales.get(d1_py),
                        mode_var=self._dict_modes.get(d1_py),
                        default_var=self._dict_defaults.get(d1_py),
                        has_explicit_def=(len(expr) == 4),
                        out_lines=out_lines, indent=indent,
                    )
                    r2 = self._emit_dict_read_expr(
                        d2_py, k_ref, kt, def2, vt2, t2.dict_mode,
                        scale_var=self._dict_scales.get(d2_py),
                        mode_var=self._dict_modes.get(d2_py),
                        default_var=self._dict_defaults.get(d2_py),
                        has_explicit_def=(len(expr) == 4),
                        out_lines=out_lines, indent=indent,
                    )
                    return f"({r1} if {cond_py} else {r2})"
            c_py = rec(expr[1], cur_py, cur_t, cur_s)
            kt = self.ti.infer(expr[2], cur_t, cur_s)
            k_py = rec(expr[2], cur_py, cur_t, cur_s)
            if ct.kind == "vec":
                if ct.sparse:
                    self._use_helper("_svec_ref")
                    return f"_svec_ref({c_py}, {k_py})"
                if (
                    _is_int_lit(expr[2])
                    and ct.length is not None
                    and 0 <= int(expr[2]) < ct.length
                ):
                    return f"{c_py}[{int(expr[2])}]"
                hi_e = str(ct.length - 1) if (ct.length is not None and ct.length > 0) else f"max(0, len({c_py}) - 1)"
                if kt.nullable:
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+", k_py):
                        return f"(None if {k_py} is None else {c_py}[max(0, min({hi_e}, {k_py}))])"
                    k_ref = self._fresh_tmp("_ki_")
                    out_lines.append(f"{indent}{k_ref} = {k_py}")
                    return f"(None if {k_ref} is None else {c_py}[max(0, min({hi_e}, {k_ref}))])"
                return f"{c_py}[max(0, min({hi_e}, {k_py}))]"
            if ct.kind == "dict":
                vt = ct.dict_val or _VT_REAL
                if len(expr) == 4:
                    raw_def_d = rec(expr[3], cur_py, cur_t, cur_s)
                    def_t_d = self.ti.infer(expr[3], cur_t, cur_s)
                    def_py = self._coerce_default_py(raw_def_d, def_t_d, vt)
                else:
                    def_py = self._default_py_expr(vt)
                return self._emit_dict_read_expr(
                    c_py, k_py, kt, def_py, vt, ct.dict_mode,
                    scale_var=self._dict_scales.get(c_py),
                    mode_var=self._dict_modes.get(c_py),
                    default_var=self._dict_defaults.get(c_py),
                    has_explicit_def=(len(expr) == 4),
                    out_lines=out_lines, indent=indent,
                )
            return f"{c_py}[{k_py}]"

        if h in ("argmax", "argmin"):
            vt = self.ti.infer(expr[1], cur_t, cur_s)
            v_py = rec(expr[1], cur_py, cur_t, cur_s)
            if vt.sparse:
                h_fn = "_svec_argmax" if h == "argmax" else "_svec_argmin"
                self._use_helper(h_fn)
                if self._int_token_mode:
                    return f"{h_fn}({v_py}, int_mode=True)"
                return f"{h_fn}({v_py})"
            fn_name = "max" if h == "argmax" else "min"
            if vt.nullable:
                vv = v_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v_py) else self._fresh_tmp("_av_")
                if vv != v_py:
                    out_lines.append(f"{indent}{vv} = {v_py}")
                return f"{fn_name}(range(len({vv})), key=lambda _i: 0.0 if {vv}[_i] is None else float({vv}[_i]))"
            return f"{fn_name}(range(len({v_py})), key={v_py}.__getitem__)"

        # Boolean ops & comparisons
        if h == "not":
            return f"(not {rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "none?":
            return self._is_none_check_py(expr[1], rec, cur_py, cur_t, cur_s, negated=False)

        if h in ("and", "or"):
            if len(expr) == 2:
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                if vt.sparse:
                    if h == "and":
                        self._use_helper("_svec_all")
                        return f"_svec_all({v_py}, {self._out_expr_py()})"
                    self._use_helper("_svec_any")
                    return f"_svec_any({v_py})"
                fn_name = "all" if h == "and" else "any"
                return f"{fn_name}({v_py})"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "bool" and bt.kind == "bool" and not at.nullable and not bt.nullable:
                return f"({a_py} {h} {b_py})"
            return f"bool(({a_py}) {h} ({b_py}))"

        if h == "=":
            if expr[2] == "'none":
                return self._is_none_check_py(expr[1], rec, cur_py, cur_t, cur_s, negated=False)
            if expr[1] == "'none":
                return self._is_none_check_py(expr[2], rec, cur_py, cur_t, cur_s, negated=False)
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            return self._eq_expr(rec(expr[1], cur_py, cur_t, cur_s), rec(expr[2], cur_py, cur_t, cur_s), at, bt)

        if h == "<>":
            if expr[2] == "'none":
                return self._is_none_check_py(expr[1], rec, cur_py, cur_t, cur_s, negated=True)
            if expr[1] == "'none":
                return self._is_none_check_py(expr[2], rec, cur_py, cur_t, cur_s, negated=True)
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            if at.sparse or bt.sparse:
                self._use_helper("_svec_eq")
                return f"(not _svec_eq({rec(expr[1], cur_py, cur_t, cur_s)}, {rec(expr[2], cur_py, cur_t, cur_s)}))"
            if at.kind == "real" or bt.kind == "real" or at.kind == "vec" or bt.kind == "vec":
                self._use_helper("_eq")
                return f"(not _eq({rec(expr[1], cur_py, cur_t, cur_s)}, {rec(expr[2], cur_py, cur_t, cur_s)}))"
            return f"({rec(expr[1], cur_py, cur_t, cur_s)} != {rec(expr[2], cur_py, cur_t, cur_s)})"

        if h in ("<", "<=", ">", ">="):
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            return self._cmp_expr(h, rec(expr[1], cur_py, cur_t, cur_s), rec(expr[2], cur_py, cur_t, cur_s), at, bt)

        if h == "between?":
            lt = self.ti.infer(expr[1], cur_t, cur_s)
            xt = self.ti.infer(expr[2], cur_t, cur_s)
            ht = self.ti.infer(expr[3], cur_t, cur_s)
            l_py = rec(expr[1], cur_py, cur_t, cur_s)
            x_py = rec(expr[2], cur_py, cur_t, cur_s)
            h_py = rec(expr[3], cur_py, cur_t, cur_s)
            if lt.nullable or xt.nullable or ht.nullable:
                self._use_helper("_le")
                return f"(_le({l_py}, {x_py}) and _le({x_py}, {h_py}))"
            return f"({l_py} <= {x_py} <= {h_py})"

        if h == "in?":
            xt = self.ti.infer(expr[1], cur_t, cur_s)
            vt = self.ti.infer(expr[2], cur_t, cur_s)
            if vt.kind != "vec":
                raise ValueError(f"(in? ...) requires vec, got {vt.kind}")
            x_py = rec(expr[1], cur_py, cur_t, cur_s)
            vs_py = rec(expr[2], cur_py, cur_t, cur_s)
            if xt.kind == "real" or vt.elem == "real" or xt.kind == "vec" or vt.elem == "vec":
                self._use_helper("_eq")
                xv = x_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", x_py) else self._fresh_tmp("_in_")
                if xv != x_py:
                    out_lines.append(f"{indent}{xv} = {x_py}")
                vs_py = self._hoist_if_walrus(vs_py, out_lines, indent=indent)
                return f"any(_eq({xv}, _e) for _e in {vs_py})"
            return f"({x_py} in {vs_py})"

        if h == "=~":
            self._use_helper("_soft_eq")
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if len(expr) == 4:
                return f"_soft_eq({a_py}, {b_py}, {rec(expr[3], cur_py, cur_t, cur_s)})"
            return f"_soft_eq({a_py}, {b_py})"

        if h == "<~":
            self._use_helper("_soft_lt")
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if len(expr) == 4:
                return f"_soft_lt({a_py}, {b_py}, {rec(expr[3], cur_py, cur_t, cur_s)})"
            return f"_soft_lt({a_py}, {b_py})"

        if h == "paired?":
            kt = self.ti.infer(expr[1], cur_t, cur_s)
            vt = self.ti.infer(expr[2], cur_t, cur_s)
            at = self.ti.infer(expr[3], cur_t, cur_s)
            bt = self.ti.infer(expr[4], cur_t, cur_s)
            ks_py = rec(expr[1], cur_py, cur_t, cur_s)
            vs_py = rec(expr[2], cur_py, cur_t, cur_s)
            a_py = rec(expr[3], cur_py, cur_t, cur_s)
            b_py = rec(expr[4], cur_py, cur_t, cur_s)
            if kt.elem == "real" or vt.elem == "real" or at.kind == "real" or bt.kind == "real":
                self._use_helper("_eq")
                av = a_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", a_py) else self._fresh_tmp("_pa_")
                if av != a_py:
                    out_lines.append(f"{indent}{av} = {a_py}")
                bv = b_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", b_py) else self._fresh_tmp("_pb_")
                if bv != b_py:
                    out_lines.append(f"{indent}{bv} = {b_py}")
                ks_py = self._hoist_if_walrus(ks_py, out_lines, indent=indent)
                vs_py = self._hoist_if_walrus(vs_py, out_lines, indent=indent)
                guards_r: list[str] = []
                if at.nullable:
                    guards_r.append(f"{av} is not None")
                if bt.nullable:
                    guards_r.append(f"{bv} is not None")
                core = f"any(_k is not None and _v is not None and _eq({av}, _k) and _eq({bv}, _v) for _k, _v in zip({ks_py}, {vs_py}))"
                return "(" + " and ".join([*guards_r, core]) + ")"
            guards: list[str] = []
            if at.nullable:
                guards.append(f"{a_py} is not None")
            if bt.nullable:
                guards.append(f"{b_py} is not None")
            core = f"({a_py}, {b_py}) in zip({ks_py}, {vs_py})"
            if guards:
                return "(" + " and ".join([*guards, core]) + ")"
            return f"({core})"

        # Arithmetic & folds
        if h == "+":
            if len(expr) == 2:
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.sparse:
                    self._use_helper("_svec_sum")
                    return f"_svec_sum({v_py})"
                if vt.nullable:
                    v_py = self._hoist_if_walrus(v_py, out_lines, indent=indent)
                    if vt.elem == "real":
                        return f"sum(0.0 if _e is None else _e for _e in {v_py})"
                    return f"(None if any(_e is None for _e in {v_py}) else sum({v_py}))"
                return f"sum({v_py})"
            terms = _flatten_add_terms(expr)
            res_t = self.ti.infer(expr, cur_t, cur_s)

            def _parse_dense_scatter(tm: Any) -> tuple[str, Any] | None:
                if not isinstance(tm, list) or not tm:
                    return None
                th = tm[0]
                if th == "vote" and len(tm) in (3, 4) and self.ti.eff_out is not None:
                    if len(tm) == 4 and self.ti.infer(tm[3], cur_t, cur_s).nullable:
                        return None
                    return ("vote", (tm[1], tm[2], tm[3] if len(tm) == 4 else None, None))
                if th == "one-hot" and len(tm) in (2, 3):
                    tt_o = self.ti.infer(tm[1], cur_t, cur_s)
                    if tt_o.kind in ("int", "bool"):
                        return ("one-hot", (tm[1], None))
                if th == "vec-of" and len(tm) == 3 and isinstance(tm[1], list) and len(tm[1]) == 2:
                    b_in = tm[2]
                    if (_is_num(b_in) and float(b_in) == 0.0) or b_in in (["real", 0], ["real", 0.0]):
                        return ("zero", None)
                if th == "*" and len(tm) == 3:
                    for lhs, rhs in ((tm[1], tm[2]), (tm[2], tm[1])):
                        if not isinstance(lhs, list) or not lhs:
                            continue
                        rt_w = self.ti.infer(rhs, cur_t, cur_s)
                        if rt_w.kind == "vec" or rt_w.nullable:
                            continue
                        if lhs[0] == "one-hot" and len(lhs) in (2, 3):
                            tt_o = self.ti.infer(lhs[1], cur_t, cur_s)
                            if tt_o.kind in ("int", "bool"):
                                return ("one-hot", (lhs[1], rhs))
                        if lhs[0] == "vote" and len(lhs) in (3, 4) and self.ti.eff_out is not None:
                            if len(lhs) == 4 and self.ti.infer(lhs[3], cur_t, cur_s).nullable:
                                continue
                            return ("vote", (lhs[1], lhs[2], lhs[3] if len(lhs) == 4 else None, rhs))
                return None

            use_dense_scatter = (
                res_t.kind == "vec"
                and not res_t.sparse
                and not res_t.nullable
                and res_t.elem == "real"
                and any(_parse_dense_scatter(tm) is not None for tm in terms)
            )
            if len(terms) >= 8 or use_dense_scatter:
                if res_t.kind == "vec":
                    acc_v = self._fresh_tmp("_acc_")
                    acc_is_list = False
                    if res_t.sparse:
                        out_lines.append(f"{indent}{acc_v} = {{}}")
                        start_idx = 0
                    else:
                        len_py = (
                            str(res_t.length)
                            if res_t.length is not None
                            else (res_t.length_py or (str(self.ti.eff_out) if self.ti.eff_out is not None else None))
                        )
                        p0 = _parse_dense_scatter(terms[0]) if use_dense_scatter else None
                        if p0 is not None and len_py is not None:
                            out_lines.append(f"{indent}{acc_v} = [0.0] * {len_py}")
                            acc_is_list = True
                            start_idx = 0
                        else:
                            t0_py = rec(terms[0], cur_py, cur_t, cur_s, out_lines)
                            t0_t = self.ti.infer(terms[0], cur_t, cur_s)
                            if t0_t.kind == "vec":
                                if res_t.elem == "real" and t0_t.nullable:
                                    out_lines.append(
                                        f"{indent}{acc_v} = [None if _x is None else float(_x) for _x in {t0_py}]"
                                    )
                                elif res_t.elem == "real" and t0_t.elem != "real":
                                    out_lines.append(f"{indent}{acc_v} = [float(_x) for _x in {t0_py}]")
                                else:
                                    out_lines.append(f"{indent}{acc_v} = list({t0_py})")
                                acc_is_list = True
                            else:
                                out_lines.append(f"{indent}{acc_v} = {t0_py}")
                            start_idx = 1
                    for term in terms[start_idx:]:
                        ps = _parse_dense_scatter(term) if (acc_is_list and not res_t.nullable) else None
                        if ps is not None:
                            pk, pdata = ps
                            if pk == "zero":
                                continue
                            if pk == "one-hot":
                                tok_e, w_e = pdata
                                tok_py = rec(tok_e, cur_py, cur_t, cur_s, out_lines)
                                tt_o = self.ti.infer(tok_e, cur_t, cur_s)
                                if self.prog.tokenizer is not None and self._has_str_lits and not _is_int_lit(tok_e):
                                    self._use_helper("_tok_id")
                                    tok_cmp = f"_tok_id({tok_py})"
                                else:
                                    tok_cmp = tok_py
                                if w_e is not None:
                                    wt_o = self.ti.infer(w_e, cur_t, cur_s)
                                    w_py = self._as_float_py(rec(w_e, cur_py, cur_t, cur_s, out_lines), wt_o)
                                else:
                                    w_py = "1.0"
                                kv = self._fresh_tmp("_k_")
                                out_lines.append(f"{indent}{kv} = {tok_cmp}")
                                if tt_o.nullable or tok_cmp.startswith("_tok_id("):
                                    out_lines.append(f"{indent}if {kv} is not None and 0 <= {kv} < len({acc_v}):")
                                else:
                                    out_lines.append(f"{indent}if 0 <= {kv} < len({acc_v}):")
                                out_lines.append(f"{indent}    {acc_v}[{kv}] += {w_py}")
                                continue
                            if pk == "vote":
                                cond_e, tgts_e, w1_e, w2_e = pdata
                                cond_py = rec(cond_e, cur_py, cur_t, cur_s, out_lines)
                                hoist_body = (
                                    _has_any_form(tgts_e, _NONLOCAL_FORMS)
                                    or (w1_e is not None and _has_any_form(w1_e, _NONLOCAL_FORMS))
                                    or (w2_e is not None and _has_any_form(w2_e, _NONLOCAL_FORMS))
                                )

                                def _emit_vote_weight(lines_dst: list[str], ind: str) -> str:
                                    parts_w: list[str] = []
                                    for we in (w1_e, w2_e):
                                        if we is None:
                                            continue
                                        wt_v = self.ti.infer(we, cur_t, cur_s)
                                        raw_w = rec(we, cur_py, cur_t, cur_s, lines_dst)
                                        if wt_v.nullable:
                                            wv_t = self._fresh_tmp("_wv_")
                                            lines_dst.append(f"{ind}{wv_t} = {raw_w}")
                                            parts_w.append(f"(0.0 if {wv_t} is None else float({wv_t}))")
                                        else:
                                            parts_w.append(f"float({raw_w})")
                                    if not parts_w:
                                        return "1.0"
                                    if len(parts_w) == 1:
                                        return parts_w[0]
                                    return f"({parts_w[0]} * {parts_w[1]})"

                                def _emit_vote_scatter(lines_dst: list[str], ind: str, w_expr: str) -> None:
                                    needs_tok_id = (
                                        self.prog.tokenizer is not None
                                        and self._has_str_lits
                                        and not (
                                            isinstance(tgts_e, list)
                                            and tgts_e[:1] == ["vec"]
                                            and all(_is_int_lit(e) for e in tgts_e[1:])
                                        )
                                    )
                                    if (
                                        isinstance(tgts_e, list)
                                        and tgts_e[:1] == ["vec"]
                                        and all(_is_int_lit(e) for e in tgts_e[1:])
                                        and self.ti.eff_out is not None
                                    ):
                                        uniq_ks = list(
                                            dict.fromkeys(
                                                int(e) for e in tgts_e[1:] if 0 <= int(e) < self.ti.eff_out
                                            )
                                        )
                                        if not uniq_ks:
                                            if ind:
                                                lines_dst.append(f"{ind}pass")
                                        elif len(uniq_ks) == 1:
                                            lines_dst.append(f"{ind}{acc_v}[{uniq_ks[0]}] += {w_expr}")
                                        else:
                                            wv_s = w_expr
                                            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", wv_s):
                                                wv_s = self._fresh_tmp("_vw_")
                                                lines_dst.append(f"{ind}{wv_s} = {w_expr}")
                                            tup_s = "(" + ", ".join(str(k) for k in uniq_ks) + ")"
                                            lines_dst.append(f"{ind}for _k in {tup_s}:")
                                            lines_dst.append(f"{ind}    {acc_v}[_k] += {wv_s}")
                                        return
                                    tgts_py_v = rec(tgts_e, cur_py, cur_t, cur_s, lines_dst)
                                    tgts_py_v = self._hoist_if_walrus(tgts_py_v, lines_dst, indent=ind)
                                    tgts_t_v = self.ti.infer(tgts_e, cur_t, cur_s)
                                    wv_s = w_expr
                                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", wv_s):
                                        wv_s = self._fresh_tmp("_vw_")
                                        lines_dst.append(f"{ind}{wv_s} = {w_expr}")
                                    if needs_tok_id:
                                        self._use_helper("_tok_id")
                                        lines_dst.append(
                                            f"{ind}for _k in {{_tok_id(_x) for _x in {tgts_py_v} if _x is not None}}:"
                                        )
                                    elif tgts_t_v.elem == "real":
                                        self.imports.add("math")
                                        lines_dst.append(
                                            f"{ind}for _k in {{int(round(_x)) for _x in {tgts_py_v} if _x is not None and math.isfinite(_x) and math.isclose(_x, round(_x), rel_tol=1e-6, abs_tol=1e-7)}}:"
                                        )
                                    else:
                                        lines_dst.append(f"{ind}for _k in set({tgts_py_v}):")
                                    lines_dst.append(f"{ind}    if _k is not None and 0 <= _k < len({acc_v}):")
                                    lines_dst.append(f"{ind}        {acc_v}[_k] += {wv_s}")

                                if hoist_body:
                                    w_expr_h = _emit_vote_weight(out_lines, indent)
                                    tgts_py_h = rec(tgts_e, cur_py, cur_t, cur_s, out_lines)
                                    tgts_py_h = self._hoist_if_walrus(tgts_py_h, out_lines, indent=indent)
                                    tgts_t_h = self.ti.infer(tgts_e, cur_t, cur_s)
                                    needs_tok_id_h = (
                                        self.prog.tokenizer is not None
                                        and self._has_str_lits
                                        and not (
                                            isinstance(tgts_e, list)
                                            and tgts_e[:1] == ["vec"]
                                            and all(_is_int_lit(e) for e in tgts_e[1:])
                                        )
                                    )
                                    out_lines.append(f"{indent}if {cond_py}:")
                                    wv_h = w_expr_h
                                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?", wv_h):
                                        wv_h = self._fresh_tmp("_vw_")
                                        out_lines.append(f"{indent}    {wv_h} = {w_expr_h}")
                                    if needs_tok_id_h:
                                        self._use_helper("_tok_id")
                                        out_lines.append(
                                            f"{indent}    for _k in {{_tok_id(_x) for _x in {tgts_py_h} if _x is not None}}:"
                                        )
                                    elif tgts_t_h.elem == "real":
                                        self.imports.add("math")
                                        out_lines.append(
                                            f"{indent}    for _k in {{int(round(_x)) for _x in {tgts_py_h} if _x is not None and math.isfinite(_x) and math.isclose(_x, round(_x), rel_tol=1e-6, abs_tol=1e-7)}}:"
                                        )
                                    else:
                                        out_lines.append(f"{indent}    for _k in set({tgts_py_h}):")
                                    out_lines.append(f"{indent}        if _k is not None and 0 <= _k < len({acc_v}):")
                                    out_lines.append(f"{indent}            {acc_v}[_k] += {wv_h}")
                                elif cond_py == "True":
                                    w_expr_i = _emit_vote_weight(out_lines, indent)
                                    _emit_vote_scatter(out_lines, indent, w_expr_i)
                                elif cond_py == "False":
                                    pass
                                else:
                                    sub_v_lines: list[str] = []
                                    w_expr_i = _emit_vote_weight(sub_v_lines, "")
                                    _emit_vote_scatter(sub_v_lines, "", w_expr_i)
                                    if sub_v_lines:
                                        out_lines.append(f"{indent}if {cond_py}:")
                                        for sl in sub_v_lines:
                                            out_lines.append(f"{indent}    {sl}")
                                continue
                        t_py = rec(term, cur_py, cur_t, cur_s, out_lines)
                        if t_py != "{}":
                            self._use_helper("_vadd_inplace")
                            out_lines.append(f"{indent}{acc_v} = _vadd_inplace({acc_v}, {t_py})")
                    return acc_v
                if len(terms) >= 32:
                    acc_v = self._fresh_tmp("_acc_")
                    t0_py = rec(terms[0], cur_py, cur_t, cur_s, out_lines)
                    acc_t = self.ti.infer(terms[0], cur_t, cur_s)
                    out_lines.append(f"{indent}{acc_v} = {t0_py}")
                    for term in terms[1:]:
                        t_py = rec(term, cur_py, cur_t, cur_s, out_lines)
                        t_t = self.ti.infer(term, cur_t, cur_s)
                        if acc_t.nullable or t_t.nullable:
                            out_lines.append(
                                f"{indent}{acc_v} = {self._nullable_binop(acc_v, t_py, acc_t, t_t, '+')}"
                            )
                        else:
                            out_lines.append(f"{indent}{acc_v} = {acc_v} + {t_py}")
                        acc_t = self.ti._bin_arith_type(acc_t, t_t)
                    return acc_v
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "vec" or bt.kind == "vec":
                self._use_helper("_vadd")
                return f"_vadd({a_py}, {b_py})"
            if at.nullable or bt.nullable:
                return self._nullable_binop(a_py, b_py, at, bt, "+")
            return f"({a_py} + {b_py})"

        if h == "-":
            if len(expr) == 2:
                at = self.ti.infer(expr[1], cur_t, cur_s)
                a_py = rec(expr[1], cur_py, cur_t, cur_s)
                if at.kind == "vec":
                    self._use_helper("_vneg")
                    return f"_vneg({a_py})"
                if at.nullable:
                    return f"(None if {a_py} is None else (-{a_py}))"
                return f"(-{a_py})"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "vec" or bt.kind == "vec":
                self._use_helper("_vsub")
                return f"_vsub({a_py}, {b_py})"
            if at.nullable or bt.nullable:
                return self._nullable_binop(a_py, b_py, at, bt, "-")
            return f"({a_py} - {b_py})"

        if h == "*":
            if len(expr) == 2:
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.sparse:
                    self._use_helper("_svec_prod")
                    return f"_svec_prod({v_py}, {self._out_expr_py()})"
                self.imports.add("math")
                if vt.nullable:
                    v_py = self._hoist_if_walrus(v_py, out_lines, indent=indent)
                    if vt.elem == "real":
                        return f"math.prod(0.0 if _e is None else _e for _e in {v_py})"
                    return f"(None if any(_e is None for _e in {v_py}) else math.prod({v_py}))"
                return f"math.prod({v_py})"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "vec" or bt.kind == "vec":
                self._use_helper("_vmul")
                return f"_vmul({a_py}, {b_py})"
            if at.nullable or bt.nullable:
                return self._nullable_binop(a_py, b_py, at, bt, "*")
            return f"({a_py} * {b_py})"

        if h == "/":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "vec" or bt.kind == "vec":
                self._use_helper("_vdiv")
                return f"_vdiv({a_py}, {b_py})"
            if shrdlu._is_num(expr[2]) and math.isfinite(float(expr[2])) and float(expr[2]) != 0.0:
                if at.nullable:
                    return self._nullable_binop(a_py, b_py, at, bt, "/")
                return f"({a_py} / {b_py})"
            self._use_helper("_sdiv")
            return f"_sdiv({a_py}, {b_py})"

        if h in ("div", "%"):
            op = "//" if h == "div" else "%"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_const = self.ti.static_int(expr[2], cur_t, cur_s)
            if b_const is not None:
                b_eff = str(b_const)
            elif isinstance(expr[2], float) and math.isfinite(expr[2]) and expr[2].is_integer():
                b_eff = str(int(expr[2]))
            else:
                b_py = rec(expr[2], cur_py, cur_t, cur_s)
                b_eff = f"int({b_py})" if bt.kind == "real" else b_py
            a_eff = f"int({a_py})" if at.kind == "real" else a_py
            if at.nullable:
                av = a_py if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a_py) else self._fresh_tmp("_dv_")
                if av != a_py:
                    out_lines.append(f"{indent}{av} = {a_py}")
                av_eff = f"int({av})" if at.kind == "real" else av
                return f"(None if {av} is None else {av_eff} {op} {b_eff})"
            return f"({a_eff} {op} {b_eff})"

        if h in ("max", "min"):
            if len(expr) == 2:
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.sparse:
                    h_fn = "_svec_max" if h == "max" else "_svec_min"
                    self._use_helper(h_fn)
                    return f"{h_fn}({v_py}, {self._out_expr_py()})"
                if vt.nullable:
                    v_py = self._hoist_if_walrus(v_py, out_lines, indent=indent)
                    if vt.elem == "real":
                        return f"{h}(0.0 if _e is None else _e for _e in {v_py})"
                    return f"(None if any(_e is None for _e in {v_py}) else {h}({v_py}))"
                return f"{h}({v_py})"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.kind == "vec" or bt.kind == "vec" or at.nullable or bt.nullable:
                h_fn = "_vmax" if h == "max" else "_vmin"
                self._use_helper(h_fn)
                return f"{h_fn}({a_py}, {b_py})"
            return f"{h}({a_py}, {b_py})"

        if h == "abs":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            if at.kind == "vec":
                a_py = self._hoist_if_walrus(a_py, out_lines, indent=indent)
                if at.sparse:
                    return f"{{_k: abs(_v) for _k, _v in {a_py}.items()}}"
                return f"[None if _x is None else abs(_x) for _x in {a_py}]"
            if at.nullable:
                return f"(None if {a_py} is None else abs({a_py}))"
            return f"abs({a_py})"

        # Control flow
        if h == "if":
            # Deep right-nested `if` chains -> lower iteratively via `cond` (avoids recursion & Python AST nesting limits)
            if isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
                depth_chk = 0
                cur_chk: Any = expr
                while depth_chk < 16 and isinstance(cur_chk, list) and len(cur_chk) == 4 and cur_chk[0] == "if":
                    depth_chk += 1
                    cur_chk = cur_chk[3]
                if depth_chk >= 16:
                    cond_clauses: list[Any] = []
                    cur_if: Any = expr
                    while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                        cond_clauses.append([cur_if[1], cur_if[2]])
                        cur_if = cur_if[3]
                    cond_clauses.append(["else", cur_if])
                    return self._emit_local_expr(
                        ["cond", *cond_clauses], cur_py, cur_t, cur_s, rec, out_lines, indent=indent
                    )
            c_py = rec(expr[1], cur_py, cur_t, cur_s)
            at_i = self.ti.infer(expr[2], cur_t, cur_s)
            bt_i = self.ti.infer(expr[3], cur_t, cur_s)
            a_py = rec(expr[2], cur_py, cur_t, cur_s)
            b_py = rec(expr[3], cur_py, cur_t, cur_s)
            sa = self._dict_scales.get(a_py)
            sb = self._dict_scales.get(b_py)
            ma = self._dict_modes.get(a_py, repr(at_i.dict_mode)) if at_i.kind == "dict" else None
            mb = self._dict_modes.get(b_py, repr(bt_i.dict_mode)) if bt_i.kind == "dict" else None
            da = self._dict_defaults.get(a_py, self._dict_natural_default(at_i)) if at_i.kind == "dict" else None
            db = self._dict_defaults.get(b_py, self._dict_natural_default(bt_i)) if bt_i.kind == "dict" else None
            has_mixed_mode = (at_i.kind == "dict" and bt_i.kind == "dict" and ma != mb)
            has_mixed_def = (at_i.kind == "dict" and bt_i.kind == "dict" and da != db)
            if sa is not None or sb is not None or has_mixed_mode or has_mixed_def:
                cv_d = c_py
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cv_d):
                    cv_d = self._fresh_tmp("_dc_")
                    out_lines.append(f"{indent}{cv_d} = {c_py}")
                res_py = f"({a_py} if {cv_d} else {b_py})"
                if sa is not None or sb is not None:
                    self._dict_scales[res_py] = f"({sa or '1.0'} if {cv_d} else {sb or '1.0'})"
                if has_mixed_mode:
                    self._dict_modes[res_py] = f"({ma} if {cv_d} else {mb})"
                if has_mixed_def:
                    self._dict_defaults[res_py] = f"({da} if {cv_d} else {db})"
                return res_py
            return f"({a_py} if {c_py} else {b_py})"

        if h == "if~":
            self._use_helper("_soft_if")
            g_py = rec(expr[1], cur_py, cur_t, cur_s)
            a_py = rec(expr[2], cur_py, cur_t, cur_s)
            b_py = rec(expr[3], cur_py, cur_t, cur_s)
            return f"_soft_if({g_py}, {a_py}, {b_py})"

        if h == "cond":
            res_v = self._fresh_tmp("_cond_")
            clauses_c = expr[1:]
            cond_lines: list[str] = []
            cur_indent = indent
            branch_info: list[tuple[int, str, str, _VType]] = []
            use_done_flag = False
            done_v = ""
            # Pre-check if deep `cond` would nest too many side-effect `else: if:` levels (CPython MAXINDENT=100)
            if len(clauses_c) > 20:
                use_done_flag = True
                done_v = self._fresh_tmp("_done_")
                cond_lines.append(f"{indent}{done_v} = False")
            for i, cl in enumerate(clauses_c):
                bt_cl = self.ti.infer(cl[1], cur_t, cur_s)
                if cl[0] == "else":
                    if use_done_flag:
                        cond_lines.append(f"{indent}if not {done_v}:")
                        b_lines: list[str] = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            cond_lines.append(f"{indent}    {bl}")
                        cond_lines.append(f"{indent}    {res_v} = {b_py}")
                        branch_info.append((len(cond_lines), f"{indent}    ", b_py, bt_cl))
                    else:
                        cond_lines.append(f"{cur_indent}else:")
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            cond_lines.append(f"{cur_indent}    {bl}")
                        cond_lines.append(f"{cur_indent}    {res_v} = {b_py}")
                        branch_info.append((len(cond_lines), f"{cur_indent}    ", b_py, bt_cl))
                else:
                    c_lines: list[str] = []
                    c_py = rec(cl[0], cur_py, cur_t, cur_s, c_lines)
                    if use_done_flag:
                        if i == 0:
                            for cl_l in c_lines:
                                cond_lines.append(f"{indent}{cl_l}")
                            cond_lines.append(f"{indent}if {c_py}:")
                            b_ind = f"{indent}    "
                        elif not c_lines:
                            cond_lines.append(f"{indent}if (not {done_v}) and ({c_py}):")
                            b_ind = f"{indent}    "
                        else:
                            cond_lines.append(f"{indent}if not {done_v}:")
                            for cl_l in c_lines:
                                cond_lines.append(f"{indent}    {cl_l}")
                            cond_lines.append(f"{indent}    if {c_py}:")
                            b_ind = f"{indent}        "
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            cond_lines.append(f"{b_ind}{bl}")
                        cond_lines.append(f"{b_ind}{res_v} = {b_py}")
                        cond_lines.append(f"{b_ind}{done_v} = True")
                        branch_info.append((len(cond_lines) - 1, b_ind, b_py, bt_cl))
                    else:
                        if i == 0:
                            for cl_l in c_lines:
                                cond_lines.append(f"{cur_indent}{cl_l}")
                            cond_lines.append(f"{cur_indent}if {c_py}:")
                        elif not c_lines:
                            cond_lines.append(f"{cur_indent}elif {c_py}:")
                        else:
                            cond_lines.append(f"{cur_indent}else:")
                            cur_indent = cur_indent + "    "
                            for cl_l in c_lines:
                                cond_lines.append(f"{cur_indent}{cl_l}")
                            cond_lines.append(f"{cur_indent}if {c_py}:")
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            cond_lines.append(f"{cur_indent}    {bl}")
                        cond_lines.append(f"{cur_indent}    {res_v} = {b_py}")
                        branch_info.append((len(cond_lines), f"{cur_indent}    ", b_py, bt_cl))
            need_scale = any(bp in self._dict_scales for _, _, bp, _ in branch_info)
            all_dicts = bool(branch_info) and all(bt.kind == "dict" for _, _, _, bt in branch_info)
            mode_exprs = [self._dict_modes.get(bp, repr(bt.dict_mode)) for _, _, bp, bt in branch_info] if all_dicts else []
            def_exprs = [self._dict_defaults.get(bp, self._dict_natural_default(bt)) for _, _, bp, bt in branch_info] if all_dicts else []
            need_mode = all_dicts and len(set(mode_exprs)) > 1
            need_def = all_dicts and len(set(def_exprs)) > 1
            sc_v = self._fresh_tmp("_dsc_") if need_scale else ""
            dm_v = self._fresh_tmp("_dm_") if need_mode else ""
            dd_v = self._fresh_tmp("_dd_") if need_def else ""
            if need_scale or need_mode or need_def:
                for idx_b in range(len(branch_info) - 1, -1, -1):
                    pos_i, br_ind, bp, _ = branch_info[idx_b]
                    if need_def:
                        cond_lines.insert(pos_i, f"{br_ind}{dd_v} = {def_exprs[idx_b]}")
                    if need_mode:
                        cond_lines.insert(pos_i, f"{br_ind}{dm_v} = {mode_exprs[idx_b]}")
                    if need_scale:
                        cond_lines.insert(pos_i, f"{br_ind}{sc_v} = {self._dict_scales.get(bp, '1.0')}")
                if need_scale:
                    self._dict_scales[res_v] = sc_v
                if need_mode:
                    self._dict_modes[res_v] = dm_v
                if need_def:
                    self._dict_defaults[res_v] = dd_v
            out_lines.extend(cond_lines)
            return res_v

        if h == "case":
            val_t = self.ti.infer(expr[1], cur_t, cur_s)
            val_py = rec(expr[1], cur_py, cur_t, cur_s, out_lines)
            cv = self._fresh_tmp("_case_")
            res_v = self._fresh_tmp("_res_")
            clauses_k = expr[2:]
            case_lines: list[str] = [f"{indent}{cv} = {val_py}"]
            cur_indent = indent
            branch_info_c: list[tuple[int, str, str, _VType]] = []
            use_done_flag = len(clauses_k) > 20
            done_v = ""
            if use_done_flag:
                done_v = self._fresh_tmp("_done_")
                case_lines.append(f"{indent}{done_v} = False")
            for i, cl in enumerate(clauses_k):
                bt_cl = self.ti.infer(cl[1], cur_t, cur_s)
                if cl[0] == "else":
                    if use_done_flag:
                        case_lines.append(f"{indent}if not {done_v}:")
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            case_lines.append(f"{indent}    {bl}")
                        case_lines.append(f"{indent}    {res_v} = {b_py}")
                        branch_info_c.append((len(case_lines), f"{indent}    ", b_py, bt_cl))
                    else:
                        case_lines.append(f"{cur_indent}else:")
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            case_lines.append(f"{cur_indent}    {bl}")
                        case_lines.append(f"{cur_indent}    {res_v} = {b_py}")
                        branch_info_c.append((len(case_lines), f"{cur_indent}    ", b_py, bt_cl))
                else:
                    pat = cl[0]
                    p_lines: list[str] = []
                    p_py = rec(pat, cur_py, cur_t, cur_s, p_lines)
                    pt = self.ti.infer(pat, cur_t, cur_s)
                    if isinstance(pat, list) and pat[:1] == ["vec"]:
                        p_py = self._hoist_if_walrus(p_py, p_lines, indent="")
                        if val_t.kind == "real" or pt.elem == "real" or val_t.kind == "vec" or pt.elem == "vec":
                            self._use_helper("_eq")
                            cond_s = f"any(_eq({cv}, _e) for _e in {p_py})"
                        else:
                            cond_s = f"{cv} in {p_py}"
                    else:
                        cond_s = self._eq_expr(cv, p_py, val_t, pt)
                    if use_done_flag:
                        if i == 0:
                            for pl in p_lines:
                                case_lines.append(f"{indent}{pl}")
                            case_lines.append(f"{indent}if {cond_s}:")
                            b_ind = f"{indent}    "
                        elif not p_lines:
                            case_lines.append(f"{indent}if (not {done_v}) and ({cond_s}):")
                            b_ind = f"{indent}    "
                        else:
                            case_lines.append(f"{indent}if not {done_v}:")
                            for pl in p_lines:
                                case_lines.append(f"{indent}    {pl}")
                            case_lines.append(f"{indent}    if {cond_s}:")
                            b_ind = f"{indent}        "
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            case_lines.append(f"{b_ind}{bl}")
                        case_lines.append(f"{b_ind}{res_v} = {b_py}")
                        case_lines.append(f"{b_ind}{done_v} = True")
                        branch_info_c.append((len(case_lines) - 1, b_ind, b_py, bt_cl))
                    else:
                        if i == 0:
                            for pl in p_lines:
                                case_lines.append(f"{cur_indent}{pl}")
                            case_lines.append(f"{cur_indent}if {cond_s}:")
                        elif not p_lines:
                            case_lines.append(f"{cur_indent}elif {cond_s}:")
                        else:
                            case_lines.append(f"{cur_indent}else:")
                            cur_indent = cur_indent + "    "
                            for pl in p_lines:
                                case_lines.append(f"{cur_indent}{pl}")
                            case_lines.append(f"{cur_indent}if {cond_s}:")
                        b_lines = []
                        b_py = rec(cl[1], cur_py, cur_t, cur_s, b_lines)
                        for bl in b_lines:
                            case_lines.append(f"{cur_indent}    {bl}")
                        case_lines.append(f"{cur_indent}    {res_v} = {b_py}")
                        branch_info_c.append((len(case_lines), f"{cur_indent}    ", b_py, bt_cl))
            need_scale_c = any(bp in self._dict_scales for _, _, bp, _ in branch_info_c)
            all_dicts_c = bool(branch_info_c) and all(bt.kind == "dict" for _, _, _, bt in branch_info_c)
            mode_exprs_c = [self._dict_modes.get(bp, repr(bt.dict_mode)) for _, _, bp, bt in branch_info_c] if all_dicts_c else []
            def_exprs_c = [self._dict_defaults.get(bp, self._dict_natural_default(bt)) for _, _, bp, bt in branch_info_c] if all_dicts_c else []
            need_mode_c = all_dicts_c and len(set(mode_exprs_c)) > 1
            need_def_c = all_dicts_c and len(set(def_exprs_c)) > 1
            sc_v_c = self._fresh_tmp("_dsc_") if need_scale_c else ""
            dm_v_c = self._fresh_tmp("_dm_") if need_mode_c else ""
            dd_v_c = self._fresh_tmp("_dd_") if need_def_c else ""
            if need_scale_c or need_mode_c or need_def_c:
                for idx_b in range(len(branch_info_c) - 1, -1, -1):
                    pos_i, br_ind, bp, _ = branch_info_c[idx_b]
                    if need_def_c:
                        case_lines.insert(pos_i, f"{br_ind}{dd_v_c} = {def_exprs_c[idx_b]}")
                    if need_mode_c:
                        case_lines.insert(pos_i, f"{br_ind}{dm_v_c} = {mode_exprs_c[idx_b]}")
                    if need_scale_c:
                        case_lines.insert(pos_i, f"{br_ind}{sc_v_c} = {self._dict_scales.get(bp, '1.0')}")
                if need_scale_c:
                    self._dict_scales[res_v] = sc_v_c
                if need_mode_c:
                    self._dict_modes[res_v] = dm_v_c
                if need_def_c:
                    self._dict_defaults[res_v] = dd_v_c
            out_lines.extend(case_lines)
            return res_v

        raise ValueError(f"unsupported shrdlu v4 form in detranspiler: {h!r}")


# --- Public API ----------------------------------------------------------------------------------

def detranspile(
    prog: shrdlu.Program | str,
    *,
    simplify: bool = True,
    func_name: str = "run",
    include_decorator: bool = True,
    glosses: dict[str, str] | None = None,
    harden: bool = False,
    vocab_size: int | None = None,
) -> str:
    """Detranspile a shrdlu v4 `Program` (or `.shrdlu` text) into standalone Python 3 source."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    issues = shrdlu.check_program(p, vocab_size=vocab_size)
    if issues:
        raise ValueError("invalid shrdlu program: " + "; ".join(issues))
    if simplify:
        p = shrdlu_opt.simplify_shrdlu(p)
    prep = replace(p, body=[_expand_pipes(s) for s in p.body])
    if harden:
        prep.body = [_harden_expr(s) for s in prep.body]
    return _Detranspiler(
        prep,
        func_name=func_name,
        include_decorator=include_decorator,
        glosses=glosses,
        harden=harden,
        vocab_size=vocab_size,
    ).emit()


def exec_detranspiled(code: str, func_name: str = "run") -> Callable[..., Any]:
    """Compile and execute detranspiled Python source in a clean namespace; return `func_name`."""
    ns: dict[str, Any] = {"__builtins__": __builtins__}
    exec(compile(code, "<detranspiled>", "exec"), ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise KeyError(f"detranspiled code did not define callable {func_name!r}")
    return fn


def _collect_str_lits(expr: Any, out: set[str]) -> None:
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if asm.is_str_lit(cur):
            out.add(asm.unquote_str(cur))
        elif isinstance(cur, list):
            stack.extend(cur)


def verify_detranspiled(
    prog: shrdlu.Program | str,
    x: torch.Tensor,
    *,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int] | None = None,
    atol: float = 1e-5,
    simplify: bool = True,
    harden: bool = False,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Verify detranspiled standalone Python matches `shrdlu.eval_program` on batch `x`."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    x_cpu = x.detach().cpu()

    dec_fn = decode_token
    enc_fn = encode_token
    hf_tok = None
    if p.tokenizer and (dec_fn is None or enc_fn is None):
        hf_tok = shrdlu._load_hf_tokenizer(p.tokenizer)
        if hf_tok is not None:
            if dec_fn is None:
                dec_fn = lambda tid, _t=hf_tok: _t.decode([int(tid)])
            if enc_fn is None:
                enc_fn = lambda s, _t=hf_tok: [int(i) for i in _t.encode(s, add_special_tokens=False)]

    prog_str_lits: set[str] = set()
    _collect_str_lits(p.body, prog_str_lits)
    has_str_lits = bool(prog_str_lits)

    eff_vocab = vocab_size
    if eff_vocab is None and p.out is None and p.out_kind == "tokenizer":
        max_id = int(x_cpu.max().item()) if x_cpu.numel() else 0
        if enc_fn is not None:
            for s in prog_str_lits:
                res = enc_fn(s)
                if isinstance(res, int) and res > max_id:
                    max_id = res
                elif isinstance(res, (list, tuple)) and len(res) == 1 and int(res[0]) > max_id:
                    max_id = int(res[0])
        eff_vocab = max(1, max_id + 1)

    code = detranspile(p, simplify=simplify, harden=harden, vocab_size=eff_vocab)
    fn = exec_detranspiled(code)
    prep_v = shrdlu_opt.simplify_shrdlu(p) if simplify else p
    prep_v = replace(prep_v, body=[_expand_pipes(s) for s in prep_v.body])
    if harden:
        prep_v = replace(prep_v, body=[_harden_expr(s) for s in prep_v.body])
    int_token_mode = _uses_int_token_mode(prep_v)

    B, T = x_cpu.shape
    S = 1 if p.readout == "last" else T
    total = B * S
    if total == 0:
        return {"exact": True, "agree": 1.0, "max_abs_err": 0.0, "n_seqs": B, "code": code}

    none_idx = p.none_class_index
    _enc_cache: dict[str, int] = {}
    _dec_cache: dict[int, str] = {}

    def _enc_id(k: Any) -> int:
        if isinstance(k, int):
            return k
        ks = str(k)
        cached = _enc_cache.get(ks)
        if cached is not None:
            return cached
        if enc_fn is None:
            raise ValueError(f"cannot encode string token key {k!r} without encode_token")
        enc = enc_fn(ks)
        ki = enc if isinstance(enc, int) else int(enc[0])
        _enc_cache[ks] = ki
        return ki

    def _dec_id(tid: int) -> str:
        cached = _dec_cache.get(tid)
        if cached is not None:
            return cached
        assert dec_fn is not None
        s = dec_fn(tid)
        _dec_cache[tid] = s
        return s

    if eff_vocab is not None:
        fn.__globals__["_VOCAB_SIZE"] = eff_vocab
    if dec_fn is not None and not int_token_mode:
        fn.__globals__["_DECODE_TOKEN"] = _dec_id
    if enc_fn is not None:
        fn.__globals__["_ENCODE_TOKEN"] = _enc_id

    v_out_est = 1 if p.out_kind == "real" else (int(p.out) if p.out is not None else int(eff_vocab or 1))
    b_chunk = max(1, 4_000_000 // max(1, T * v_out_est)) if (B * T * v_out_est > 4_000_000) else B

    matched = 0
    max_abs_err = 0.0

    p_expanded = shrdlu.expand_macros(p)
    for bs in range(0, B, b_chunk):
        be = min(B, bs + b_chunk)
        Bc = be - bs
        x_chunk = x_cpu[bs:be]
        ev = shrdlu.eval_program(
            p_expanded,
            x_chunk,
            encode_token=enc_fn,
            tokenizer=hf_tok,
            vocab_size=eff_vocab,
            already_expanded=True,
        )
        is_logits = ev.logits is not None
        is_real = (not is_logits) and (p.out_kind == "real" or ev.value.kind == "real")
        out_dim = int(ev.logits.shape[-1]) if is_logits else (int(p.out) if p.out is not None else (eff_vocab or 1))

        all_py_steps: list[list[Any]] = []
        for b in range(Bc):
            row = x_chunk[b].tolist()
            if p.tokenizer and dec_fn is not None and not int_token_mode:
                seq: list[Any] = [_dec_id(int(v)) for v in row]
            elif p.vocab is not None or p.tokenizer is not None:
                seq = [int(v) for v in row]
            else:
                seq = [float(v) for v in row]

            py_res = fn(seq)
            py_steps = [py_res] if p.readout == "last" else list(py_res)
            if p.readout == "all" and len(py_steps) != T:
                raise AssertionError(f"detranspiled output length {len(py_steps)} != T={T}")
            all_py_steps.append(py_steps)

        if is_logits:
            assert ev.logits is not None
            ref_raw = ev.logits.unsqueeze(1) if p.readout == "last" else ev.logits
            ref_preds_2d = (ev.preds.unsqueeze(1) if p.readout == "last" else ev.preds).to(torch.long)

            if isinstance(all_py_steps[0][0], dict):
                # Sparse O(Bc * S * K_nnz) verification (never clones full `ref_3d`!)
                bs_l: list[int] = []
                ss_l: list[int] = []
                ks_l: list[int] = []
                vs_l: list[float] = []
                py_preds = torch.zeros((Bc, S), dtype=torch.long)
                const_v_stride = out_dim > 1 and ref_raw.stride(-1) == 0
                if const_v_stride:
                    ref_const_2d = ref_raw[:, :, 0].to(torch.float64)
                    step_errs = torch.zeros((Bc, S), dtype=torch.float64)
                for b in range(Bc):
                    row_steps = all_py_steps[b]
                    for s_idx in range(S):
                        d_step = row_steps[s_idx]
                        best_pos_k = -1
                        best_pos_v = 0.0
                        neg_keys: set[int] = set()
                        best_all_k = -1
                        best_all_v = float("-inf")
                        seen_valid = 0
                        cur_err = 0.0
                        ref_c = float(ref_const_2d[b, s_idx].item()) if const_v_stride else 0.0
                        for k, v in d_step.items():
                            ki = _enc_id(k)
                            if 0 <= ki < out_dim:
                                fv = float(v)
                                seen_valid += 1
                                if const_v_stride:
                                    e_kv = abs(ref_c - fv)
                                    if e_kv > cur_err:
                                        cur_err = e_kv
                                else:
                                    bs_l.append(b)
                                    ss_l.append(s_idx)
                                    ks_l.append(ki)
                                    vs_l.append(fv)
                                if fv > best_pos_v or (fv == best_pos_v and fv > 0.0 and (best_pos_k < 0 or ki < best_pos_k)):
                                    best_pos_v = fv
                                    best_pos_k = ki
                                if fv < 0.0:
                                    neg_keys.add(ki)
                                if fv > best_all_v or (fv == best_all_v and (best_all_k < 0 or ki < best_all_k)):
                                    best_all_v = fv
                                    best_all_k = ki
                        if const_v_stride:
                            if seen_valid < out_dim and abs(ref_c) > cur_err:
                                cur_err = abs(ref_c)
                            step_errs[b, s_idx] = cur_err
                        if best_pos_k >= 0:
                            py_preds[b, s_idx] = best_pos_k
                        else:
                            c = 0
                            while c in neg_keys:
                                c += 1
                            py_preds[b, s_idx] = c if c < out_dim else (best_all_k if best_all_k >= 0 else 0)
                if not const_v_stride:
                    has_zero_stride = any(st == 0 and sz > 1 for st, sz in zip(ref_raw.stride(), ref_raw.shape))
                    ref_3d = ref_raw.to(torch.float64)
                    if has_zero_stride:
                        ref_3d = ref_3d.contiguous()
                    if bs_l:
                        b_t = torch.tensor(bs_l, dtype=torch.long)
                        s_t = torch.tensor(ss_l, dtype=torch.long)
                        k_t = torch.tensor(ks_l, dtype=torch.long)
                        v_t = torch.tensor(vs_l, dtype=torch.float64)
                        ref_3d[b_t, s_t, k_t] -= v_t
                    step_errs = ref_3d.abs_().amax(dim=-1) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.float64)
                chunk_err = float(step_errs.max().item())
                if chunk_err > max_abs_err:
                    max_abs_err = chunk_err
                matched += int(((py_preds == ref_preds_2d) & (step_errs <= atol)).sum().item())
            else:
                ref_3d = ref_raw.to(torch.float64)
                ref_none_3d = (
                    (ev.value.is_none[:, -1:, :] if p.readout == "last" else ev.value.is_none)
                    if (ev.value.is_none is not None and ev.value.is_none.ndim == 3)
                    else None
                )
                py_has_none = any(
                    any(e is None for e in step)
                    for row_steps in all_py_steps
                    for step in row_steps
                )
                if ref_none_3d is None and not py_has_none:
                    py_t = torch.tensor(all_py_steps, dtype=torch.float64)
                    same_exact = (py_t == ref_3d) | (torch.isnan(py_t) & torch.isnan(ref_3d))
                    elem_errs = torch.where(same_exact, torch.zeros_like(py_t), (py_t - ref_3d).abs())
                    step_errs = elem_errs.amax(dim=-1) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.float64)
                    py_preds = py_t.argmax(dim=-1).to(torch.long) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.long)
                    chunk_err = float(step_errs.max().item())
                    if chunk_err > max_abs_err:
                        max_abs_err = chunk_err
                    matched += int(((py_preds == ref_preds_2d) & (step_errs <= atol)).sum().item())
                else:
                    py_vals = torch.zeros((Bc, S, out_dim), dtype=torch.float64)
                    py_none = torch.zeros((Bc, S, out_dim), dtype=torch.bool)
                    for b in range(Bc):
                        for s_idx in range(S):
                            for k_idx, elem in enumerate(all_py_steps[b][s_idx]):
                                if elem is None:
                                    py_none[b, s_idx, k_idx] = True
                                else:
                                    py_vals[b, s_idx, k_idx] = float(elem)
                    ref_n_mask = (
                        ref_none_3d.to(torch.bool)
                        if ref_none_3d is not None
                        else torch.zeros((Bc, S, out_dim), dtype=torch.bool)
                    )
                    none_mismatch = py_none != ref_n_mask
                    both_valid = (~py_none) & (~ref_n_mask)
                    elem_diff = torch.where(
                        both_valid,
                        (py_vals - ref_3d).abs(),
                        torch.where(none_mismatch, torch.ones_like(py_vals), torch.zeros_like(py_vals)),
                    )
                    step_errs = elem_diff.amax(dim=-1) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.float64)
                    none_ok = ~none_mismatch.any(dim=-1) if out_dim > 0 else torch.ones((Bc, S), dtype=torch.bool)
                    py_preds = py_vals.argmax(dim=-1).to(torch.long) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.long)
                    has_any_none = ref_n_mask.any(dim=-1) if out_dim > 0 else torch.zeros((Bc, S), dtype=torch.bool)
                    preds_ok = has_any_none | (py_preds == ref_preds_2d)
                    chunk_err = float(step_errs.max().item())
                    if chunk_err > max_abs_err:
                        max_abs_err = chunk_err
                    matched += int((preds_ok & none_ok & (step_errs <= atol)).sum().item())
        elif is_real:
            ref_2d = (ev.preds.unsqueeze(1) if p.readout == "last" else ev.preds).to(torch.float64)
            ref_none_2d = (
                (ev.value.is_none[:, -1:] if p.readout == "last" else ev.value.is_none)
                if (ev.value.is_none is not None and ev.value.is_none.ndim == 2)
                else None
            )
            py_has_none = any(step is None for row_steps in all_py_steps for step in row_steps)
            if ref_none_2d is None and not py_has_none:
                py_t = torch.tensor(all_py_steps, dtype=torch.float64)
                same_exact = (py_t == ref_2d) | (torch.isnan(py_t) & torch.isnan(ref_2d))
                errs = torch.where(same_exact, torch.zeros_like(py_t), (py_t - ref_2d).abs())
                chunk_err = float(errs.max().item())
                if chunk_err > max_abs_err:
                    max_abs_err = chunk_err
                matched += int((same_exact | (errs <= atol)).sum().item())
            else:
                for b in range(Bc):
                    row_steps = all_py_steps[b]
                    for s_idx in range(S):
                        py_step = row_steps[s_idx]
                        ref_is_none = bool(ref_none_2d[b, s_idx].item()) if ref_none_2d is not None else False
                        if (py_step is None) != ref_is_none:
                            if max_abs_err < 1.0:
                                max_abs_err = 1.0
                            continue
                        if py_step is None and ref_is_none:
                            matched += 1
                            continue
                        rv = float(ref_2d[b, s_idx].item())
                        pv = float(py_step)
                        if (math.isnan(pv) and math.isnan(rv)) or (pv == rv):
                            step_err = 0.0
                        else:
                            step_err = abs(pv - rv)
                        if step_err > max_abs_err:
                            max_abs_err = step_err
                        if step_err <= atol:
                            matched += 1
        else:
            ref_preds_2d = (ev.preds.unsqueeze(1) if p.readout == "last" else ev.preds).to(torch.long)
            ref_none_2d = (
                ev.value.is_none
                if (ev.value.is_none is not None and ev.value.is_none.ndim == 2)
                else None
            )
            for b in range(Bc):
                row_steps = all_py_steps[b]
                for s_idx in range(S):
                    py_step = row_steps[s_idx]
                    t_idx = (T - 1) if p.readout == "last" else s_idx
                    ref_pred = int(ref_preds_2d[b, s_idx].item())
                    ref_is_none = bool(ref_none_2d[b, t_idx].item()) if ref_none_2d is not None else False
                    if none_idx is None:
                        if (py_step is None) != ref_is_none:
                            if max_abs_err < 1.0:
                                max_abs_err = 1.0
                            continue
                        if py_step is None and ref_is_none:
                            matched += 1
                            continue
                    if py_step is None:
                        py_int = none_idx if none_idx is not None else 0
                    elif isinstance(py_step, bool):
                        py_int = int(py_step)
                    elif isinstance(py_step, int):
                        py_int = py_step
                    elif isinstance(py_step, str) and enc_fn is not None:
                        py_int = _enc_id(py_step)
                    else:
                        py_int = int(round(float(py_step)))
                    step_err = float(abs(py_int - ref_pred))
                    if step_err > max_abs_err:
                        max_abs_err = step_err
                    if py_int == ref_pred:
                        matched += 1

    agree = matched / total if total > 0 else 1.0
    return {
        "exact": (agree == 1.0) and (max_abs_err <= atol),
        "agree": agree,
        "max_abs_err": max_abs_err,
        "n_seqs": B,
        "code": code,
    }
