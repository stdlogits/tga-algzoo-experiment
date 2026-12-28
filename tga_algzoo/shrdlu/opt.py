"""Exact `shrdlu` v4 simplifier, static linter, and prettifier.

All transformations in `simplify_shrdlu` are strictly semantics-preserving:
- Exact algebraic identities & constant folding (`+ 0`, `* 1`, `* 0`, `not not`, `if #t/#f`,
  `prev x 0`, `(gather arr (cur-pos))`, `(real (real x))`, `(int (int x))`).
- Common-subexpression / duplicate `define` merging and dead-binding pruning.
- Static linting (`lint_shrdlu`) checking FM1/FM2/FM3 hygiene, dead bindings, and hardware leaks.
- Canonical prettifier (`prettify_shrdlu`) with optional inline glosses and section headers.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any

from ..etaoin import asm
from . import ast as _shrdlu_ast, check as _shrdlu_check

_HW_LEAK_RE = re.compile(r"^(?:L\d+|OV|MLP|ALPHA|BETA)$")


def _canonical_key(expr: Any) -> Any:
    """Single-pass structural hashable key for exact expression equality."""
    if isinstance(expr, str):
        if expr == "#t":
            return (0, True)
        if expr == "#f":
            return (0, False)
        return (5, expr)
    if isinstance(expr, bool):
        return (0, expr)
    if isinstance(expr, int):
        return (1, expr)
    if isinstance(expr, float):
        if math.isnan(expr):
            return (2, "nan")
        if math.isinf(expr):
            return (2, "-inf" if expr < 0 else "inf")
        return (2, float(expr))
    if isinstance(expr, list):
        return (3, *(_canonical_key(e) for e in expr))
    return (4, str(expr))


def _collect_free_refs(
    expr: Any,
    out: set[str],
    *,
    bound: frozenset[str] = frozenset(),
    include_holes: bool = True,
) -> None:
    """Collect all free variable names referenced in `expr`."""
    if isinstance(expr, str):
        if (
            expr not in bound
            and not _shrdlu_ast._is_sym(expr)
            and not _shrdlu_ast._is_bool_lit(expr)
            and not asm.is_str_lit(expr)
            and expr != "-inf"
            and expr not in _shrdlu_ast._CORE_FORMS
            and expr not in _shrdlu_ast._MACRO_FORMS
        ):
            out.add(expr)
        return
    if not isinstance(expr, list) or not expr:
        return
    h = expr[0]
    if h == "?":
        if include_holes and len(expr) == 3 and isinstance(expr[1], list) and expr[1][:1] == ["from"]:
            for arg in expr[1][1:]:
                _collect_free_refs(arg, out, bound=bound, include_holes=include_holes)
        return
    if h == "define" and len(expr) == 3:
        _collect_free_refs(expr[2], out, bound=bound, include_holes=include_holes)
        return
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        cur = bound
        for b in expr[1]:
            if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                _collect_free_refs(b[1], out, bound=(cur if h == "let*" else bound), include_holes=include_holes)
                cur = cur | {b[0]}
        for e in expr[2:]:
            _collect_free_refs(e, out, bound=cur, include_holes=include_holes)
        return
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        _collect_free_refs(expr[1][1], out, bound=bound, include_holes=include_holes)
        _collect_free_refs(expr[2], out, bound=bound | {expr[1][0]}, include_holes=include_holes)
        return
    if h in ("attend", "attend~") and len(expr) in (4, 5) and isinstance(expr[1], list) and len(expr[1]) == 1:
        sub = bound | {expr[1][0]}
        _collect_free_refs(expr[2], out, bound=sub, include_holes=include_holes)
        _collect_free_refs(expr[3], out, bound=sub, include_holes=include_holes)
        if len(expr) == 5:
            _collect_free_refs(expr[4], out, bound=bound, include_holes=include_holes)
        return
    if h == "at" and len(expr) == 3:
        _collect_free_refs(expr[2], out, bound=bound, include_holes=include_holes)
        return
    if h == "cond":
        for cl in expr[1:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] != "else":
                    _collect_free_refs(cl[0], out, bound=bound, include_holes=include_holes)
                _collect_free_refs(cl[1], out, bound=bound, include_holes=include_holes)
        return
    if h == "->" and len(expr) >= 3:
        def _collect_pipe_step(step: Any) -> None:
            if not isinstance(step, list) or not step:
                return
            sh = step[0]
            if sh == "->":
                for sub in step[1:]:
                    _collect_pipe_step(sub)
                return
            if sh == "case":
                for cl in step[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            _collect_free_refs(cl[0], out, bound=bound, include_holes=include_holes)
                        _collect_free_refs(cl[1], out, bound=bound, include_holes=include_holes)
                return
            if sh == "?":
                _collect_free_refs(step, out, bound=bound, include_holes=include_holes)
                return
            for a in step[1:]:
                _collect_free_refs(a, out, bound=bound, include_holes=include_holes)

        _collect_free_refs(expr[1], out, bound=bound, include_holes=include_holes)
        for st in expr[2:]:
            _collect_pipe_step(st)
        return
    if h == "case" and len(expr) >= 3:
        _collect_free_refs(expr[1], out, bound=bound, include_holes=include_holes)
        for cl in expr[2:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] != "else":
                    _collect_free_refs(cl[0], out, bound=bound, include_holes=include_holes)
                _collect_free_refs(cl[1], out, bound=bound, include_holes=include_holes)
        return
    for e in expr[1:]:
        _collect_free_refs(e, out, bound=bound, include_holes=include_holes)


def _refs_under_bound(
    expr: Any,
    var_name: str,
    target_name: str,
    *,
    bound: frozenset[str] = frozenset(),
) -> bool:
    """True if `expr` has a free reference to `var_name` inside a scope where `target_name` is locally bound."""
    if isinstance(expr, str):
        return expr == var_name and var_name not in bound and target_name in bound
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h == "?":
        if len(expr) == 3 and isinstance(expr[1], list) and expr[1][:1] == ["from"]:
            return any(_refs_under_bound(a, var_name, target_name, bound=bound) for a in expr[1][1:])
        return False
    if h == "define" and len(expr) == 3:
        return _refs_under_bound(expr[2], var_name, target_name, bound=bound)
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        cur = bound
        for b in expr[1]:
            if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                if _refs_under_bound(b[1], var_name, target_name, bound=(cur if h == "let*" else bound)):
                    return True
                cur = cur | {b[0]}
        return any(_refs_under_bound(e, var_name, target_name, bound=cur) for e in expr[2:])
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        iv, bnd = expr[1]
        if _refs_under_bound(bnd, var_name, target_name, bound=bound):
            return True
        return _refs_under_bound(expr[2], var_name, target_name, bound=bound | {iv})
    if h in ("attend", "attend~") and len(expr) in (4, 5) and isinstance(expr[1], list) and len(expr[1]) == 1:
        sub = bound | {expr[1][0]}
        if _refs_under_bound(expr[2], var_name, target_name, bound=sub):
            return True
        if _refs_under_bound(expr[3], var_name, target_name, bound=sub):
            return True
        if len(expr) == 5 and _refs_under_bound(expr[4], var_name, target_name, bound=bound):
            return True
        return False
    if h == "at" and len(expr) == 3:
        return _refs_under_bound(expr[2], var_name, target_name, bound=bound)
    if h == "cond":
        for cl in expr[1:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] != "else" and _refs_under_bound(cl[0], var_name, target_name, bound=bound):
                    return True
                if _refs_under_bound(cl[1], var_name, target_name, bound=bound):
                    return True
            elif _refs_under_bound(cl, var_name, target_name, bound=bound):
                return True
        return False
    if h == "->" and len(expr) >= 3:
        def _refs_pipe_step(step: Any) -> bool:
            if not isinstance(step, list) or not step:
                return False
            sh = step[0]
            if sh == "->":
                return any(_refs_pipe_step(sub) for sub in step[1:])
            if sh == "case":
                for cl in step[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else" and _refs_under_bound(cl[0], var_name, target_name, bound=bound):
                            return True
                        if _refs_under_bound(cl[1], var_name, target_name, bound=bound):
                            return True
                    elif _refs_under_bound(cl, var_name, target_name, bound=bound):
                        return True
                return False
            if sh == "?":
                return _refs_under_bound(step, var_name, target_name, bound=bound)
            return any(_refs_under_bound(a, var_name, target_name, bound=bound) for a in step[1:])

        if _refs_under_bound(expr[1], var_name, target_name, bound=bound):
            return True
        return any(_refs_pipe_step(st) for st in expr[2:])
    if h == "case" and len(expr) >= 3:
        if _refs_under_bound(expr[1], var_name, target_name, bound=bound):
            return True
        for cl in expr[2:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] != "else" and _refs_under_bound(cl[0], var_name, target_name, bound=bound):
                    return True
                if _refs_under_bound(cl[1], var_name, target_name, bound=bound):
                    return True
            elif _refs_under_bound(cl, var_name, target_name, bound=bound):
                return True
        return False
    return any(_refs_under_bound(e, var_name, target_name, bound=bound) for e in expr[1:])


def _would_capture_in_tail(stmts: list[Any], var_name: str, target_name: str) -> bool:
    """True if aliasing `var_name -> target_name` would be captured by a local binder in `stmts`."""
    for s in stmts:
        if isinstance(s, list) and s[:1] == ["define"] and len(s) == 3:
            if _refs_under_bound(s[2], var_name, target_name):
                return True
            if s[1] == var_name:
                return False
        elif _refs_under_bound(s, var_name, target_name):
            return True
    return False


def _rename_expr(expr: Any, mapping: dict[str, str], *, bound: frozenset[str] = frozenset()) -> Any:
    """Capture-avoiding variable renaming over a shrdlu v4 expression."""
    if isinstance(expr, str):
        if expr not in bound and expr in mapping:
            target = mapping[expr]
            if target not in bound:
                return target
        return expr
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        if len(expr) == 3 and isinstance(expr[1], list) and expr[1][:1] == ["from"]:
            return ["?", ["from", *(_rename_expr(a, mapping, bound=bound) for a in expr[1][1:])], copy.deepcopy(expr[2])]
        return copy.deepcopy(expr)
    if h == "define" and len(expr) == 3:
        return ["define", expr[1], _rename_expr(expr[2], mapping, bound=bound)]
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        cur = bound
        binds = []
        for b in expr[1]:
            if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                binds.append([b[0], _rename_expr(b[1], mapping, bound=(cur if h == "let*" else bound))])
                cur = cur | {b[0]}
        return [h, binds, *(_rename_expr(e, mapping, bound=cur) for e in expr[2:])]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        iv, bnd = expr[1]
        return ["vec-of", [iv, _rename_expr(bnd, mapping, bound=bound)], _rename_expr(expr[2], mapping, bound=bound | {iv})]
    if h in ("attend", "attend~") and len(expr) in (4, 5) and isinstance(expr[1], list) and len(expr[1]) == 1:
        jv = expr[1][0]
        sub = bound | {jv}
        out = [h, [jv], _rename_expr(expr[2], mapping, bound=sub), _rename_expr(expr[3], mapping, bound=sub)]
        if len(expr) == 5:
            out.append(_rename_expr(expr[4], mapping, bound=bound))
        return out
    if h == "at" and len(expr) == 3:
        return ["at", expr[1], _rename_expr(expr[2], mapping, bound=bound)]
    if h == "cond":
        out_cl = []
        for cl in expr[1:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] == "else":
                    out_cl.append(["else", _rename_expr(cl[1], mapping, bound=bound)])
                else:
                    out_cl.append([
                        _rename_expr(cl[0], mapping, bound=bound),
                        _rename_expr(cl[1], mapping, bound=bound),
                    ])
            else:
                out_cl.append(_rename_expr(cl, mapping, bound=bound))
        return ["cond", *out_cl]
    if h == "->" and len(expr) >= 3:
        def _rename_pipe_step(step: Any) -> Any:
            if not isinstance(step, list) or not step:
                return step
            sh = step[0]
            if sh == "->":
                return ["->", *(_rename_pipe_step(sub) for sub in step[1:])]
            if sh == "case":
                out_cl = []
                for cl in step[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] == "else":
                            out_cl.append(["else", _rename_expr(cl[1], mapping, bound=bound)])
                        else:
                            out_cl.append([
                                _rename_expr(cl[0], mapping, bound=bound),
                                _rename_expr(cl[1], mapping, bound=bound),
                            ])
                    else:
                        out_cl.append(_rename_expr(cl, mapping, bound=bound))
                return ["case", *out_cl]
            if sh == "?":
                return _rename_expr(step, mapping, bound=bound)
            return [sh, *(_rename_expr(a, mapping, bound=bound) for a in step[1:])]

        return [
            "->",
            _rename_expr(expr[1], mapping, bound=bound),
            *(_rename_pipe_step(st) for st in expr[2:]),
        ]
    if h == "case" and len(expr) >= 3:
        val_r = _rename_expr(expr[1], mapping, bound=bound)
        out_cl = []
        for cl in expr[2:]:
            if isinstance(cl, list) and len(cl) == 2:
                if cl[0] == "else":
                    out_cl.append(["else", _rename_expr(cl[1], mapping, bound=bound)])
                else:
                    out_cl.append([
                        _rename_expr(cl[0], mapping, bound=bound),
                        _rename_expr(cl[1], mapping, bound=bound),
                    ])
            else:
                out_cl.append(_rename_expr(cl, mapping, bound=bound))
        return ["case", val_r, *out_cl]
    return [h, *(_rename_expr(e, mapping, bound=bound) for e in expr[1:])]


def _is_zero(x: Any) -> bool:
    return _shrdlu_ast._is_num(x) and float(x) == 0.0


def _is_one(x: Any) -> bool:
    return _shrdlu_ast._is_num(x) and float(x) == 1.0


def _is_int_zero(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x == 0


def _is_int_one(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x == 1


_NON_BOOL_HEADS = frozenset(
    {
        "+",
        "-",
        "*",
        "/",
        "div",
        "%",
        "max",
        "min",
        "abs",
        "int",
        "real",
        "len",
        "domain",
        "argmax",
        "argmin",
        "=~",
        "<~",
        "if~",
        "scan",
        "scan~",
        "scan-group",
        "attend~",
        "cur-pos",
        "cur-len",
        "step-index",
        "since",
        "prefix-sum",
        "prefix-count",
        "ema",
        "latch~",
        "mean",
        "sum",
        "frac",
        "count",
        "dot",
        "cumsum",
        "one-hot",
        "bin",
        "rank",
        "hist",
        "count-of",
        "mode",
        "cdf",
        "vote",
        "window-argmax",
    }
)


def _builtin_non_bool_vars(prog: _shrdlu_ast.Program) -> set[str]:
    nb = {"n"}
    if prog.out is not None or prog.vocab is not None or prog.tokenizer is not None:
        nb.add("out")
    if prog.vocab is not None or prog.tokenizer is not None:
        nb.add("in")
    else:
        nb.add("x")
    if prog.ape:
        nb.add("pos")
    return nb


_BOOL_HEADS = frozenset(
    {
        "=",
        "<",
        "<=",
        ">",
        ">=",
        "<>",
        "not",
        "and",
        "or",
        "in?",
        "none?",
        "paired?",
        "between?",
        "ngram?",
    }
)
_REAL_SCALAR_HEADS = frozenset({"=~", "<~", "frac"})
_INT_SCALAR_HEADS = frozenset(
    {
        "int",
        "len",
        "domain",
        "cur-pos",
        "argmax",
        "argmin",
        "div",
        "%",
        "scan-group",
        "prefix-count",
        "count",
        "rank",
        "mode",
        "bin",
        "window-argmax",
    }
)
_DOMAIN_OBSERVER_HEADS = frozenset({"domain", "hist", "mode", "cdf", "count-of", "one-hot"})
_SCAN_DICT_HEADS = frozenset({"scan-dict", "scan-dict~"})


def _contains_any_head(expr: Any, heads: frozenset[str], *, in_pipe_step: bool = False) -> bool:
    if in_pipe_step:
        if isinstance(expr, str):
            return expr in heads
        if isinstance(expr, list) and expr:
            if expr[0] == "->":
                return any(_contains_any_head(s, heads, in_pipe_step=True) for s in expr[1:])
            if isinstance(expr[0], str) and expr[0] in heads:
                return True
            return any(_contains_any_head(a, heads) for a in expr[1:])
        return False
    if isinstance(expr, list) and expr:
        if expr[0] == "->" and len(expr) >= 3:
            return _contains_any_head(expr[1], heads) or any(
                _contains_any_head(step, heads, in_pipe_step=True) for step in expr[2:]
            )
        if isinstance(expr[0], str) and expr[0] in heads:
            return True
        return any(_contains_any_head(x, heads) for x in expr)
    return False


def _is_scan_dict_pipe_step(step: Any) -> bool:
    if isinstance(step, str):
        return step in _SCAN_DICT_HEADS
    if isinstance(step, list) and step:
        if step[0] == "->":
            return any(_is_scan_dict_pipe_step(sub) for sub in step[1:])
        return isinstance(step[0], str) and step[0] in _SCAN_DICT_HEADS
    return False


def _scan_dict_decay_vars(body: list[Any]) -> set[str]:
    """Collect variable names referenced directly or transitively in any `scan-dict` decay expression."""
    decay_refs: set[str] = set()
    def_rhs: dict[str, list[Any]] = {}

    def _walk(e: Any) -> None:
        if isinstance(e, list) and e:
            h = e[0]
            if isinstance(h, str):
                if h in _SCAN_DICT_HEADS and len(e) >= 2:
                    _collect_free_refs(e[1], decay_refs, include_holes=False)
                elif h == "->" and len(e) >= 3:
                    # In `(-> x step1 ... (scan-dict key val))`, all piped steps before
                    # `(scan-dict ...)` (including nested `->` steps) feed its decay argument.
                    flat_steps: list[Any] = []
                    stack = list(reversed(e[2:]))
                    while stack:
                        st = stack.pop()
                        if isinstance(st, list) and st[:1] == ["->"]:
                            stack.extend(reversed(st[1:]))
                        else:
                            flat_steps.append(st)
                    last_sd = -1
                    for idx, st in enumerate(flat_steps):
                        if _is_scan_dict_pipe_step(st):
                            last_sd = idx
                    if last_sd >= 0:
                        _collect_free_refs(e[1], decay_refs, include_holes=False)
                        for prev_st in flat_steps[:last_sd]:
                            _collect_free_refs(["->", 0, prev_st], decay_refs, include_holes=False)
                elif h == "define" and len(e) == 3 and isinstance(e[1], str):
                    def_rhs.setdefault(e[1], []).append(e[2])
                elif h in ("let", "let*") and len(e) >= 3 and isinstance(e[1], list):
                    for b in e[1]:
                        if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                            def_rhs.setdefault(b[0], []).append(b[1])
            for x in e:
                _walk(x)

    for s in body:
        _walk(s)
    if not decay_refs:
        return decay_refs
    changed = True
    while changed:
        changed = False
        for nm in list(decay_refs):
            for rhs in def_rhs.get(nm, ()):
                before = len(decay_refs)
                _collect_free_refs(rhs, decay_refs, include_holes=False)
                if len(decay_refs) > before:
                    changed = True
    return decay_refs


def _builtin_scalar_kinds(prog: _shrdlu_ast.Program) -> dict[str, str]:
    kinds: dict[str, str] = {"n": "int"}
    if prog.out is not None or prog.vocab is not None or prog.tokenizer is not None:
        kinds["out"] = "int"
    if prog.vocab is not None or prog.tokenizer is not None:
        kinds["in"] = "int"
    else:
        kinds["x"] = "real"
    if prog.ape:
        kinds["pos"] = "int"
    return kinds


def _static_scalar_kind(expr: Any, var_kinds: dict[str, str]) -> str | None:
    """Return statically guaranteed scalar kind (`'bool'`, `'int'`, `'real'`), or `None` if unknown/non-scalar."""
    if isinstance(expr, bool) or expr in ("#t", "#f"):
        return "bool"
    if _shrdlu_ast._is_neg_inf(expr) or isinstance(expr, float):
        return "real"
    if _shrdlu_ast._is_int_val(expr):
        return "int"
    if isinstance(expr, str):
        if asm.is_str_lit(expr) or _shrdlu_ast._is_sym(expr):
            return "int"
        return var_kinds.get(expr)
    if isinstance(expr, list) and expr:
        h = expr[0]
        if h in _BOOL_HEADS:
            return "bool"
        if h in _REAL_SCALAR_HEADS:
            return "real"
        if h in _INT_SCALAR_HEADS:
            return "int"
        if h == "real" and len(expr) == 2:
            return "real" if _static_scalar_kind(expr[1], var_kinds) is not None else None
        if h == "mean" and len(expr) == 2:
            return "real" if _static_scalar_kind(expr[1], var_kinds) is not None else None
        if h in ("ema", "latch~") and len(expr) == 3:
            return "real" if _static_scalar_kind(expr[2], var_kinds) is not None else None
        if h == "argmax-of" and len(expr) == 3:
            return _static_scalar_kind(expr[2], var_kinds)
        if h == "prev-same" and len(expr) in (3, 4):
            return _static_scalar_kind(expr[2], var_kinds)
        if h == "/" and len(expr) == 3:
            if (
                _static_scalar_kind(expr[1], var_kinds) is not None
                and _static_scalar_kind(expr[2], var_kinds) is not None
            ):
                return "real"
            return None
        if h == "-" and len(expr) == 2:
            ka = _static_scalar_kind(expr[1], var_kinds)
            return None if ka is None else ("real" if ka == "real" else "int")
        if h in ("+", "-", "*", "max", "min") and len(expr) == 3:
            ka = _static_scalar_kind(expr[1], var_kinds)
            kb = _static_scalar_kind(expr[2], var_kinds)
            if ka is None or kb is None:
                return None
            return "real" if "real" in (ka, kb) else "int"
        if h == "if" and len(expr) == 4:
            ka = _static_scalar_kind(expr[2], var_kinds)
            kb = _static_scalar_kind(expr[3], var_kinds)
            if ka is None or kb is None:
                return None
            if "real" in (ka, kb):
                return "real"
            if "int" in (ka, kb):
                return "int"
            return "bool"
        if h == "if~" and len(expr) == 4:
            ka = _static_scalar_kind(expr[2], var_kinds)
            kb = _static_scalar_kind(expr[3], var_kinds)
            return "real" if (ka is not None and kb is not None) else None
        if h == "prev" and len(expr) >= 2:
            return _static_scalar_kind(expr[1], var_kinds)
        if h == "at" and len(expr) == 3:
            return _static_scalar_kind(expr[2], var_kinds)
        if (
            h == "?"
            and len(expr) == 3
            and isinstance(expr[2], list)
            and len(expr[2]) == 2
            and expr[2][0] == "type"
        ):
            t_spec = expr[2][1]
            if t_spec in ("bool", "int", "real"):
                return t_spec
            if isinstance(t_spec, list) and t_spec[:1] == ["int"]:
                return "int"
    return None


def _is_definitely_non_bool(expr: Any, non_bool_vars: frozenset[str]) -> bool:
    """True when `expr` is statically guaranteed NOT to have type `bool` or `(vec bool)`."""
    if isinstance(expr, bool) or expr in ("#t", "#f"):
        return False
    if _shrdlu_ast._is_num(expr) or _shrdlu_ast._is_neg_inf(expr):
        return True
    if isinstance(expr, str):
        if asm.is_str_lit(expr) or _shrdlu_ast._is_sym(expr):
            return True
        return expr in non_bool_vars
    if isinstance(expr, list) and expr:
        h = expr[0]
        if h in _NON_BOOL_HEADS:
            return True
        if h == "if" and len(expr) == 4:
            return _is_definitely_non_bool(expr[2], non_bool_vars) and _is_definitely_non_bool(expr[3], non_bool_vars)
        if h == "prev" and len(expr) >= 2:
            return _is_definitely_non_bool(expr[1], non_bool_vars)
        if h == "at" and len(expr) == 3:
            return _is_definitely_non_bool(expr[2], non_bool_vars)
        if h == "gather" and len(expr) >= 2:
            return _is_definitely_non_bool(expr[1], non_bool_vars)
        if h == "vec":
            return len(expr) == 1 or any(_is_definitely_non_bool(e, non_bool_vars) for e in expr[1:])
        if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
            return _is_definitely_non_bool(expr[2], non_bool_vars | {expr[1][0]})
        if (
            h == "?"
            and len(expr) == 3
            and isinstance(expr[2], list)
            and len(expr[2]) == 2
            and expr[2][0] == "type"
        ):
            t_spec = expr[2][1]
            if t_spec == "bool":
                return False
            if isinstance(t_spec, list) and t_spec[:1] == ["vec"]:
                if len(t_spec) == 2 and (
                    t_spec[1] == "bool" or (isinstance(t_spec[1], str) and t_spec[1].endswith(":bool"))
                ):
                    return False
                if len(t_spec) == 3 and t_spec[2] == "bool":
                    return False
            return True
    return False


def _fold_expr(
    expr: Any,
    prog: _shrdlu_ast.Program,
    non_bool_vars: frozenset[str] | None = None,
    var_kinds: dict[str, str] | None = None,
    *,
    allow_int_if_fold: bool = True,
    allow_decay_shape_fold: bool = True,
    decay_vars: frozenset[str] = frozenset(),
) -> Any:
    """Apply exact algebraic simplifications recursively."""
    if non_bool_vars is None:
        non_bool_vars = frozenset(_builtin_non_bool_vars(prog))
    if var_kinds is None:
        var_kinds = _builtin_scalar_kinds(prog)
    if not allow_decay_shape_fold:
        return copy.deepcopy(expr)
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        return copy.deepcopy(expr)
    kw = {
        "allow_int_if_fold": allow_int_if_fold,
        "allow_decay_shape_fold": allow_decay_shape_fold,
        "decay_vars": decay_vars,
    }
    if h == "define" and len(expr) == 3:
        rhs_kw = {**kw, "allow_decay_shape_fold": allow_decay_shape_fold and (expr[1] not in decay_vars)}
        return ["define", expr[1], _fold_expr(expr[2], prog, non_bool_vars, var_kinds, **rhs_kw)]
    if isinstance(h, str) and h in _SCAN_DICT_HEADS and len(expr) >= 2:
        dec_f = copy.deepcopy(expr[1])
        is_flip = len(expr) >= 5 and expr[4] == "'flip"
        rest_f = [
            copy.deepcopy(a) if (idx >= 2 or (is_flip and idx == 1)) else _fold_expr(a, prog, non_bool_vars, var_kinds, **kw)
            for idx, a in enumerate(expr[2:])
        ]
        return [h, dec_f, *rest_f]
    if h == "->" and len(expr) >= 3:
        def _fold_pipe_step(step: Any) -> Any:
            if not isinstance(step, list) or not step:
                return step
            sh = step[0]
            if sh == "?":
                return copy.deepcopy(step)
            if sh == "->":
                last_inner_sd = -1
                for idx in range(1, len(step)):
                    if _is_scan_dict_pipe_step(step[idx]):
                        last_inner_sd = idx
                if last_inner_sd >= 1:
                    inner_prefix = [copy.deepcopy(x) for x in step[1:last_inner_sd]]
                    return [
                        "->",
                        *inner_prefix,
                        _fold_pipe_step(step[last_inner_sd]),
                        *(_fold_pipe_step(a) for a in step[last_inner_sd + 1 :]),
                    ]
                return ["->", *(_fold_pipe_step(a) for a in step[1:])]
            if sh == "case":
                out_cl = []
                for cl in step[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] == "else":
                            out_cl.append(["else", _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw)])
                        else:
                            out_cl.append(
                                [
                                    _fold_expr(cl[0], prog, non_bool_vars, var_kinds, **kw),
                                    _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw),
                                ]
                            )
                    else:
                        out_cl.append(copy.deepcopy(cl))
                return ["case", *out_cl]
            if isinstance(sh, str) and sh in _SCAN_DICT_HEADS:
                is_flip = len(step) >= 4 and step[3] == "'flip"
                return [
                    sh,
                    *(
                        copy.deepcopy(a) if (idx >= 2 or (is_flip and idx == 1)) else _fold_expr(a, prog, non_bool_vars, var_kinds, **kw)
                        for idx, a in enumerate(step[1:])
                    ),
                ]
            return [sh, *(_fold_expr(a, prog, non_bool_vars, var_kinds, **kw) for a in step[1:])]

        last_sd = -1
        for idx in range(2, len(expr)):
            if _is_scan_dict_pipe_step(expr[idx]):
                last_sd = idx
        if last_sd >= 2:
            prefix = [copy.deepcopy(x) for x in expr[1:last_sd]]
            sd_f = _fold_pipe_step(expr[last_sd])
            suffix = [_fold_pipe_step(a) for a in expr[last_sd + 1 :]]
            return ["->", *prefix, sd_f, *suffix]
        return [
            "->",
            _fold_expr(expr[1], prog, non_bool_vars, var_kinds, **kw),
            *(_fold_pipe_step(a) for a in expr[2:]),
        ]
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        if h == "let":
            binds = [
                [
                    b[0],
                    _fold_expr(
                        b[1],
                        prog,
                        non_bool_vars,
                        var_kinds,
                        **{**kw, "allow_decay_shape_fold": allow_decay_shape_fold and (b[0] not in decay_vars)},
                    ),
                ]
                for b in expr[1]
            ]
            inner_nb = set(non_bool_vars)
            inner_vk = dict(var_kinds)
            for nm, rhs in binds:
                if _is_definitely_non_bool(rhs, non_bool_vars):
                    inner_nb.add(nm)
                else:
                    inner_nb.discard(nm)
                rk = _static_scalar_kind(rhs, var_kinds)
                if rk is not None:
                    inner_vk[nm] = rk
                else:
                    inner_vk.pop(nm, None)
            sub_nb = frozenset(inner_nb)
            sub_vk = inner_vk
        else:
            inner_nb = set(non_bool_vars)
            inner_vk = dict(var_kinds)
            binds = []
            for b in expr[1]:
                cur_nb = frozenset(inner_nb)
                b_kw = {**kw, "allow_decay_shape_fold": allow_decay_shape_fold and (b[0] not in decay_vars)}
                rhs = _fold_expr(b[1], prog, cur_nb, inner_vk, **b_kw)
                binds.append([b[0], rhs])
                if _is_definitely_non_bool(rhs, cur_nb):
                    inner_nb.add(b[0])
                else:
                    inner_nb.discard(b[0])
                rk = _static_scalar_kind(rhs, inner_vk)
                if rk is not None:
                    inner_vk[b[0]] = rk
                else:
                    inner_vk.pop(b[0], None)
            sub_nb = frozenset(inner_nb)
            sub_vk = inner_vk
        return [h, binds, *(_fold_expr(e, prog, sub_nb, sub_vk, **kw) for e in expr[2:])]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        ivar, bnd = expr[1]
        sub_vk = dict(var_kinds)
        sub_vk[ivar] = "int"
        return [
            "vec-of",
            [ivar, _fold_expr(bnd, prog, non_bool_vars, var_kinds, **kw)],
            _fold_expr(expr[2], prog, non_bool_vars | {ivar}, sub_vk, **kw),
        ]
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        jvar = expr[1][0]
        sub_nb = non_bool_vars - {jvar}
        sub_vk = {k: v for k, v in var_kinds.items() if k != jvar}
        out = [
            h,
            list(expr[1]),
            _fold_expr(expr[2], prog, sub_nb, sub_vk, **kw),
            _fold_expr(expr[3], prog, sub_nb, sub_vk, **kw),
        ]
        if len(expr) == 5:
            out.append(_fold_expr(expr[4], prog, non_bool_vars, var_kinds, **kw))
        return out
    if h == "at" and len(expr) == 3:
        return ["at", expr[1], _fold_expr(expr[2], prog, non_bool_vars, var_kinds, **kw)]
    if h == "cond":
        out_cl = []
        for cl in expr[1:]:
            if cl[0] == "else":
                out_cl.append(["else", _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw)])
            else:
                out_cl.append(
                    [
                        _fold_expr(cl[0], prog, non_bool_vars, var_kinds, **kw),
                        _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw),
                    ]
                )
        return ["cond", *out_cl]
    if h == "case":
        val = _fold_expr(expr[1], prog, non_bool_vars, var_kinds, **kw)
        out_cl = []
        for cl in expr[2:]:
            if cl[0] == "else":
                out_cl.append(["else", _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw)])
            else:
                out_cl.append(
                    [
                        _fold_expr(cl[0], prog, non_bool_vars, var_kinds, **kw),
                        _fold_expr(cl[1], prog, non_bool_vars, var_kinds, **kw),
                    ]
                )
        return ["case", val, *out_cl]

    args = [_fold_expr(a, prog, non_bool_vars, var_kinds, **kw) for a in expr[1:]]

    def _can_drop_decay_wrap(x: Any) -> bool:
        return allow_decay_shape_fold or _static_scalar_kind(x, var_kinds) == "real"

    # Exact local identities
    if h == "not" and len(args) == 1:
        a = args[0]
        if a == "#t":
            return "#f"
        if a == "#f":
            return "#t"
        if isinstance(a, list) and len(a) == 2 and a[0] == "not" and _static_scalar_kind(a[1], var_kinds) == "bool":
            return a[1]

    if h == "real" and len(args) == 1 and isinstance(args[0], list) and len(args[0]) == 2 and args[0][0] == "real":
        return args[0]

    if h == "int" and len(args) == 1 and isinstance(args[0], list) and len(args[0]) == 2 and args[0][0] == "int":
        return args[0]

    if h == "prev" and len(args) >= 2 and _is_zero(args[1]) and _can_drop_decay_wrap(args[0]):
        return args[0]

    if h == "gather" and len(args) == 2:
        if (args[1] == "pos" and prog.ape) or args[1] == ["cur-pos"]:
            return args[0]

    if h == "+" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            if isinstance(a, float) or isinstance(b, float):
                return float(a) + float(b)
            return int(a) + int(b)
        if _is_int_zero(a) and _is_definitely_non_bool(b, non_bool_vars) and _can_drop_decay_wrap(b):
            return b
        if _is_int_zero(b) and _is_definitely_non_bool(a, non_bool_vars) and _can_drop_decay_wrap(a):
            return a

    if h == "-" and len(args) == 1:
        a = args[0]
        if _shrdlu_ast._is_num(a):
            if isinstance(a, float):
                return -float(a)
            return -int(a)
        if (
            isinstance(a, list)
            and len(a) == 2
            and a[0] == "-"
            and _is_definitely_non_bool(a[1], non_bool_vars)
            and _can_drop_decay_wrap(a[1])
        ):
            return a[1]

    if h == "-" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            if isinstance(a, float) or isinstance(b, float):
                return float(a) - float(b)
            return int(a) - int(b)
        if _is_int_zero(b) and _is_definitely_non_bool(a, non_bool_vars) and _can_drop_decay_wrap(a):
            return a
        if _is_int_zero(a) and _can_drop_decay_wrap(b):
            return _fold_expr(["-", b], prog, non_bool_vars, var_kinds, **kw)

    if h == "*" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            if isinstance(a, float) or isinstance(b, float):
                return float(a) * float(b)
            return int(a) * int(b)
        if _is_int_one(a) and _is_definitely_non_bool(b, non_bool_vars) and _can_drop_decay_wrap(b):
            return b
        if _is_int_one(b) and _is_definitely_non_bool(a, non_bool_vars) and _can_drop_decay_wrap(a):
            return a

    if h == "/" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b) and float(b) != 0.0:
            return float(a) / float(b)
        if _is_one(b) and (isinstance(a, float) or (isinstance(a, list) and a[:1] == ["real"])):
            return a

    if h == "and" and len(args) == 2:
        a, b = args
        if a == "#t" and _static_scalar_kind(b, var_kinds) == "bool":
            return b
        if b == "#t" and _static_scalar_kind(a, var_kinds) == "bool":
            return a
        if a == "#f" or b == "#f":
            return "#f"

    if h == "or" and len(args) == 2:
        a, b = args
        if a == "#f" and _static_scalar_kind(b, var_kinds) == "bool":
            return b
        if b == "#f" and _static_scalar_kind(a, var_kinds) == "bool":
            return a
        if a == "#t" or b == "#t":
            return "#t"

    if h == "if" and len(args) == 3:
        c, a, b = args
        if _canonical_key(a) == _canonical_key(b):
            return a
        if c in ("#t", "#f"):
            kept, dropped = (a, b) if c == "#t" else (b, a)
            kk = _static_scalar_kind(kept, var_kinds)
            kd = _static_scalar_kind(dropped, var_kinds)
            if kk == "real" and kd is not None:
                return kept
            if kk == "int" and kd in ("int", "bool") and allow_int_if_fold:
                return kept
            if kk == "bool" and kd == "bool":
                return kept
            if kk == "int" and kd == "real" and _shrdlu_ast._is_int_val(kept):
                return float(kept)

    if h == "len" and len(args) == 1 and isinstance(args[0], list) and args[0][:1] == ["vec"]:
        return len(args[0]) - 1

    return [h, *args]


def simplify_shrdlu(
    prog: _shrdlu_ast.Program,
    *,
    prune_dead: bool = True,
    dedup_bindings: bool = True,
    fold_constants: bool = True,
) -> _shrdlu_ast.Program:
    """Exact semantics-preserving simplification of a shrdlu v4 `Program`."""
    out = _shrdlu_ast.Program(
        arch=prog.arch,
        n=prog.n,
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        body=[],
        bidirectional=prog.bidirectional,
        ape=prog.ape,
        out_kind=prog.out_kind,
        out_labels=prog.out_labels,
        blocks=prog.blocks,
        tokenizer=prog.tokenizer,
        macros=dict(prog.macros) if prog.macros else {},
    )
    if fold_constants:
        nb_vars = _builtin_non_bool_vars(out)
        var_kinds = _builtin_scalar_kinds(out)
        allow_int_if_fold = not any(_contains_any_head(s, _DOMAIN_OBSERVER_HEADS) for s in prog.body)
        decay_vars = frozenset(_scan_dict_decay_vars(prog.body))
        body = []
        for s in prog.body:
            fs = _fold_expr(
                s,
                out,
                frozenset(nb_vars),
                var_kinds,
                allow_int_if_fold=allow_int_if_fold,
                allow_decay_shape_fold=True,
                decay_vars=decay_vars,
            )
            body.append(fs)
            if isinstance(fs, list) and fs[:1] == ["define"] and len(fs) == 3:
                if _is_definitely_non_bool(fs[2], frozenset(nb_vars)):
                    nb_vars.add(fs[1])
                else:
                    nb_vars.discard(fs[1])
                rk = _static_scalar_kind(fs[2], var_kinds)
                if rk is not None:
                    var_kinds[fs[1]] = rk
                else:
                    var_kinds.pop(fs[1], None)
    else:
        body = copy.deepcopy(prog.body)

    if dedup_bindings:
        last_def_idx: dict[str, int] = {
            stmt[1]: i
            for i, stmt in enumerate(body)
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3
        }
        seen_expr: dict[Any, tuple[str, set[str]]] = {}
        rename: dict[str, str] = {}
        new_body: list[Any] = []
        for i, stmt in enumerate(body):
            stmt = _rename_expr(stmt, rename) if rename else stmt
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
                name, rhs = stmt[1], stmt[2]
                # Never deduplicate opaque holes
                is_hole = isinstance(rhs, list) and rhs[:1] == ["?"]
                ck = _canonical_key(rhs)
                hit = None if is_hole else seen_expr.get(ck)
                stale_keys = [k for k, (tnm, refs) in seen_expr.items() if tnm == name or name in refs]
                for sk in stale_keys:
                    del seen_expr[sk]
                if hit is not None and hit[0] != name and not _would_capture_in_tail(body[i + 1 :], name, hit[0]):
                    rename[name] = hit[0]
                    continue
                rename.pop(name, None)
                if not is_hole and i == last_def_idx.get(name) and ck not in seen_expr:
                    rhs_refs: set[str] = set()
                    _collect_free_refs(rhs, rhs_refs, include_holes=True)
                    if name not in rhs_refs:
                        seen_expr[ck] = (name, rhs_refs)
            new_body.append(stmt)
        body = new_body

    if prune_dead and len(body) >= 2:
        live: set[str] = set()
        kept: list[Any] = []
        _collect_free_refs(body[-1], live, include_holes=True)
        kept.append(body[-1])
        for stmt in reversed(body[:-1]):
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
                if stmt[1] in live:
                    kept.append(stmt)
                    live.discard(stmt[1])
                    _collect_free_refs(stmt[2], live, include_holes=True)
            else:
                kept.append(stmt)
                _collect_free_refs(stmt, live, include_holes=True)
        kept.reverse()
        body = kept

    out.body = body
    return out


def lint_shrdlu(prog: _shrdlu_ast.Program, *, vocab_size: int | None = None) -> list[str]:
    """Static linter checking type validity, FM1/FM2/FM3 hygiene, dead bindings, and hardware leaks."""
    issues = list(_shrdlu_check.check_program(prog, vocab_size=vocab_size))

    # Check dead top-level defines & hardware-index identifier leaks
    defined: list[str] = []
    used: set[str] = set()
    for i, stmt in enumerate(prog.body):
        if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
            name = stmt[1]
            if _HW_LEAK_RE.match(name):
                issues.append(f"FM3 hardware-index leak in binding name {name!r}")
            defined.append(name)
            _collect_free_refs(stmt[2], used, include_holes=True)
        else:
            _collect_free_refs(stmt, used, include_holes=True)
    for name in defined:
        if name not in used:
            issues.append(f"unused binding {name!r}")
    return issues


def prettify_shrdlu(
    prog: _shrdlu_ast.Program,
    *,
    width: int = 96,
    glosses: dict[str, str] | None = None,
    sections: dict[str, str] | None = None,
) -> str:
    """Format a shrdlu v4 `Program` with optional inline glosses and section comments."""
    if not glosses and not sections:
        return _shrdlu_ast.format_program(prog, width=width)
    raw = _shrdlu_ast.format_program(prog, width=width).splitlines()
    out_lines: list[str] = []
    for ln in raw:
        m = re.match(r"^\s+\(define\s+([^\s()]+)\b", ln)
        if m:
            nm = m.group(1)
            if sections and nm in sections:
                out_lines.append(f"  ;; {sections[nm]}")
            if glosses and nm in glosses:
                ln = f"{ln}  ; {glosses[nm]}"
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"
