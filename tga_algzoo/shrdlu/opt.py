"""Exact `shrdlu` v4 simplifier, static linter, and prettifier.

All transformations in `simplify_shrdlu` are strictly semantics-preserving:
- Exact algebraic identities & constant folding (`+ 0`, `* 1`, `* 0`, `not not`, `if #t/#f`,
  `prev x 0`, `(gather arr (cur-pos))`, `(real (real x))`, `(int (int x))`).
- Common-subexpression / duplicate `define` merging and dead-binding pruning.
- Static linting (`lint_shrdlu`) checking FM1/FM2/FM3 hygiene, dead bindings, and hardware leaks.
- Canonical prettifier (`prettify_shrdlu`) with optional inline glosses and section headers.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..etaoin import asm
from . import ast as _shrdlu_ast, check as _shrdlu_check

_HW_LEAK_RE = re.compile(r"^(?:L\d+|OV|MLP|ALPHA|BETA)$")
_deep_copy_expr = _shrdlu_ast._deep_copy_expr


def _canonical_key(expr: Any) -> Any:
    """Single-pass iterative structural hashable key for exact expression equality."""
    work: list[tuple[int, Any]] = [(0, expr)]
    res: list[Any] = []
    while work:
        tag, item = work.pop()
        if tag == 0:
            if isinstance(item, str):
                if item == "#t":
                    res.append((0, True))
                elif item == "#f":
                    res.append((0, False))
                else:
                    res.append((5, item))
            elif isinstance(item, bool):
                res.append((0, item))
            elif isinstance(item, int):
                res.append((1, item))
            elif isinstance(item, float):
                if math.isnan(item):
                    res.append((2, "nan"))
                elif math.isinf(item):
                    res.append((2, "-inf" if item < 0 else "inf"))
                else:
                    res.append((2, float(item)))
            elif isinstance(item, list):
                work.append((1, len(item)))
                for sub in reversed(item):
                    work.append((0, sub))
            else:
                res.append((4, str(item)))
        else:
            n_ch = item
            if n_ch:
                vals = res[-n_ch:]
                del res[-n_ch:]
                res.append((3, *vals))
            else:
                res.append((3,))
    return res[0]


def _collect_free_refs(
    expr: Any,
    out: set[str],
    *,
    bound: frozenset[str] = frozenset(),
    include_holes: bool = True,
) -> None:
    """Collect all free variable names referenced in `expr` (iterative)."""
    stack: list[tuple[Any, frozenset[str], bool]] = [(expr, bound, False)]
    while stack:
        cur, bnd, in_pipe = stack.pop()
        if in_pipe:
            if not isinstance(cur, list) or not cur:
                continue
            sh = cur[0]
            if sh == "->":
                for sub in cur[1:]:
                    stack.append((sub, bnd, True))
            elif sh == "case":
                for cl in cur[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            stack.append((cl[0], bnd, False))
                        stack.append((cl[1], bnd, False))
            elif sh == "?":
                stack.append((cur, bnd, False))
            else:
                for a in cur[1:]:
                    stack.append((a, bnd, False))
            continue

        if isinstance(cur, str):
            if (
                cur not in bnd
                and not _shrdlu_ast._is_sym(cur)
                and not _shrdlu_ast._is_bool_lit(cur)
                and not asm.is_str_lit(cur)
                and cur != "-inf"
            ):
                out.add(cur)
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            if include_holes and len(cur) == 3:
                if isinstance(cur[1], list) and cur[1][:1] == ["from"]:
                    for arg in cur[1][1:]:
                        stack.append((arg, bnd, False))
                if (
                    isinstance(cur[2], list)
                    and len(cur[2]) == 2
                    and cur[2][0] == "type"
                    and isinstance(cur[2][1], list)
                    and len(cur[2][1]) == 2
                    and cur[2][1][0] in ("vec", "int")
                ):
                    stack.append((cur[2][1][1], bnd, False))
            continue
        if h == "define" and len(cur) == 3:
            stack.append((cur[2], bnd, False))
            continue
        if h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
            c_bnd = bnd
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                    stack.append((b[1], c_bnd if h == "let*" else bnd, False))
                    c_bnd = c_bnd | {b[0]}
            for e in cur[2:]:
                stack.append((e, c_bnd, False))
            continue
        if h == "vec-of" and len(cur) == 3 and isinstance(cur[1], list) and len(cur[1]) == 2:
            stack.append((cur[1][1], bnd, False))
            stack.append((cur[2], bnd | {cur[1][0]}, False))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5) and isinstance(cur[1], list) and len(cur[1]) == 1:
            sub = bnd | {cur[1][0]}
            stack.append((cur[2], sub, False))
            stack.append((cur[3], sub, False))
            if len(cur) == 5:
                stack.append((cur[4], bnd, False))
            continue
        if h == "at" and len(cur) == 3:
            stack.append((cur[2], bnd, False))
            continue
        if h == "cond":
            for cl in cur[1:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], bnd, False))
                    stack.append((cl[1], bnd, False))
            continue
        if h == "->" and len(cur) >= 3:
            stack.append((cur[1], bnd, False))
            for st in cur[2:]:
                stack.append((st, bnd, True))
            continue
        if h == "case" and len(cur) >= 3:
            stack.append((cur[1], bnd, False))
            for cl in cur[2:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], bnd, False))
                    stack.append((cl[1], bnd, False))
            continue
        for e in cur[1:]:
            stack.append((e, bnd, False))


def _refs_under_bound(
    expr: Any,
    var_name: str,
    target_name: str,
    *,
    bound: frozenset[str] = frozenset(),
) -> bool:
    """True if `expr` has a free reference to `var_name` inside a scope where `target_name` is locally bound (iterative)."""
    stack: list[tuple[Any, frozenset[str], bool]] = [(expr, bound, False)]
    while stack:
        cur, bnd, in_pipe = stack.pop()
        if in_pipe:
            if not isinstance(cur, list) or not cur:
                continue
            sh = cur[0]
            if sh == "->":
                for sub in cur[1:]:
                    stack.append((sub, bnd, True))
            elif sh == "case":
                for cl in cur[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            stack.append((cl[0], bnd, False))
                        stack.append((cl[1], bnd, False))
                    else:
                        stack.append((cl, bnd, False))
            elif sh == "?":
                stack.append((cur, bnd, False))
            else:
                for a in cur[1:]:
                    stack.append((a, bnd, False))
            continue

        if isinstance(cur, str):
            if cur == var_name and var_name not in bnd and target_name in bnd:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            if len(cur) == 3:
                if isinstance(cur[1], list) and cur[1][:1] == ["from"]:
                    for a in cur[1][1:]:
                        stack.append((a, bnd, False))
                if (
                    isinstance(cur[2], list)
                    and len(cur[2]) == 2
                    and cur[2][0] == "type"
                    and isinstance(cur[2][1], list)
                    and len(cur[2][1]) == 2
                    and cur[2][1][0] in ("vec", "int")
                ):
                    stack.append((cur[2][1][1], bnd, False))
            continue
        if h == "define" and len(cur) == 3:
            stack.append((cur[2], bnd, False))
            continue
        if h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
            c_bnd = bnd
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                    stack.append((b[1], c_bnd if h == "let*" else bnd, False))
                    c_bnd = c_bnd | {b[0]}
            for e in cur[2:]:
                stack.append((e, c_bnd, False))
            continue
        if h == "vec-of" and len(cur) == 3 and isinstance(cur[1], list) and len(cur[1]) == 2:
            iv, bnd_e = cur[1]
            stack.append((bnd_e, bnd, False))
            stack.append((cur[2], bnd | {iv}, False))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5) and isinstance(cur[1], list) and len(cur[1]) == 1:
            sub = bnd | {cur[1][0]}
            stack.append((cur[2], sub, False))
            stack.append((cur[3], sub, False))
            if len(cur) == 5:
                stack.append((cur[4], bnd, False))
            continue
        if h == "at" and len(cur) == 3:
            stack.append((cur[2], bnd, False))
            continue
        if h == "cond":
            for cl in cur[1:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], bnd, False))
                    stack.append((cl[1], bnd, False))
                else:
                    stack.append((cl, bnd, False))
            continue
        if h == "->" and len(cur) >= 3:
            stack.append((cur[1], bnd, False))
            for st in cur[2:]:
                stack.append((st, bnd, True))
            continue
        if h == "case" and len(cur) >= 3:
            stack.append((cur[1], bnd, False))
            for cl in cur[2:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], bnd, False))
                    stack.append((cl[1], bnd, False))
                else:
                    stack.append((cl, bnd, False))
            continue
        for e in cur[1:]:
            stack.append((e, bnd, False))
    return False


def _collect_local_binders(stmts: list[Any]) -> set[str]:
    """Collect all locally bound variable names (`let`/`let*`/`vec-of`/`attend`/`attend~`) in `stmts` (iterative)."""
    binders: set[str] = set()
    stack: list[tuple[Any, bool]] = [(s, False) for s in stmts]
    while stack:
        cur, in_pipe = stack.pop()
        if in_pipe:
            if not isinstance(cur, list) or not cur:
                continue
            sh = cur[0]
            if sh == "->":
                for sub in cur[1:]:
                    stack.append((sub, True))
            elif sh == "case":
                for cl in cur[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            stack.append((cl[0], False))
                        stack.append((cl[1], False))
                    else:
                        stack.append((cl, False))
            elif sh == "?":
                stack.append((cur, False))
            else:
                for a in cur[1:]:
                    stack.append((a, False))
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            if len(cur) == 3:
                if isinstance(cur[1], list) and cur[1][:1] == ["from"]:
                    for a in cur[1][1:]:
                        stack.append((a, False))
                if (
                    isinstance(cur[2], list)
                    and len(cur[2]) == 2
                    and cur[2][0] == "type"
                    and isinstance(cur[2][1], list)
                    and len(cur[2][1]) == 2
                    and cur[2][1][0] in ("vec", "int")
                ):
                    stack.append((cur[2][1][1], False))
            continue
        if h == "define" and len(cur) == 3:
            stack.append((cur[2], False))
            continue
        if h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                    binders.add(b[0])
                    stack.append((b[1], False))
            for e in cur[2:]:
                stack.append((e, False))
            continue
        if h == "vec-of" and len(cur) == 3 and isinstance(cur[1], list) and len(cur[1]) == 2:
            if isinstance(cur[1][0], str):
                binders.add(cur[1][0])
            stack.append((cur[1][1], False))
            stack.append((cur[2], False))
            continue
        if h in ("attend", "attend~") and len(cur) in (4, 5) and isinstance(cur[1], list) and len(cur[1]) == 1:
            if isinstance(cur[1][0], str):
                binders.add(cur[1][0])
            for e in cur[2:]:
                stack.append((e, False))
            continue
        if h == "cond":
            for cl in cur[1:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], False))
                    stack.append((cl[1], False))
                else:
                    stack.append((cl, False))
            continue
        if h == "->" and len(cur) >= 3:
            stack.append((cur[1], False))
            for st in cur[2:]:
                stack.append((st, True))
            continue
        if h == "case" and len(cur) >= 3:
            stack.append((cur[1], False))
            for cl in cur[2:]:
                if isinstance(cl, list) and len(cl) == 2:
                    if cl[0] != "else":
                        stack.append((cl[0], False))
                    stack.append((cl[1], False))
                else:
                    stack.append((cl, False))
            continue
        for e in cur[1:]:
            if isinstance(e, list):
                stack.append((e, False))
    return binders


def _would_capture_in_tail(
    stmts: list[Any],
    var_name: str,
    target_name: str,
    *,
    local_binders: set[str] | None = None,
) -> bool:
    """True if aliasing `var_name -> target_name` would be captured by a local binder in `stmts`."""
    if local_binders is not None and target_name not in local_binders:
        return False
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
        if len(expr) == 3:
            fr = (
                ["from", *(_rename_expr(a, mapping, bound=bound) for a in expr[1][1:])]
                if isinstance(expr[1], list) and expr[1][:1] == ["from"]
                else _deep_copy_expr(expr[1])
            )
            tp = expr[2]
            if (
                isinstance(tp, list)
                and len(tp) == 2
                and tp[0] == "type"
                and isinstance(tp[1], list)
                and len(tp[1]) == 2
                and tp[1][0] in ("vec", "int")
            ):
                tp_out: Any = ["type", [tp[1][0], _rename_expr(tp[1][1], mapping, bound=bound)]]
            else:
                tp_out = _deep_copy_expr(tp)
            return ["?", fr, tp_out]
        return _deep_copy_expr(expr)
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
    if h == "if" and len(expr) == 4 and isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
        clauses_r: list[tuple[Any, Any]] = []
        cur_r: Any = expr
        while isinstance(cur_r, list) and len(cur_r) == 4 and cur_r[0] == "if":
            clauses_r.append((_rename_expr(cur_r[1], mapping, bound=bound), _rename_expr(cur_r[2], mapping, bound=bound)))
            cur_r = cur_r[3]
        res_r = _rename_expr(cur_r, mapping, bound=bound)
        for cr, tr in reversed(clauses_r):
            res_r = ["if", cr, tr, res_r]
        return res_r
    if h in ("+", "or", "and") and len(expr) == 3 and (
        (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == h)
        or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == h)
    ):
        work_r: list[tuple[int, Any]] = [(0, expr)]
        vals_r: list[Any] = []
        while work_r:
            tag_r, node_r = work_r.pop()
            if tag_r == 0:
                if isinstance(node_r, list) and len(node_r) == 3 and node_r[0] == h:
                    work_r.append((1, h))
                    work_r.append((0, node_r[2]))
                    work_r.append((0, node_r[1]))
                else:
                    vals_r.append(_rename_expr(node_r, mapping, bound=bound))
            else:
                b_r = vals_r.pop()
                a_r = vals_r.pop()
                vals_r.append([node_r, a_r, b_r])
        return vals_r[0]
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
_SCAN_DICT_HEADS = frozenset({"scan", "scan~", "scan-dict", "scan-dict~"})


def _contains_any_head(expr: Any, heads: frozenset[str], *, in_pipe_step: bool = False) -> bool:
    """Return True if `expr` contains any form head in `heads` (iterative)."""
    stack: list[tuple[Any, bool]] = [(expr, in_pipe_step)]
    while stack:
        cur, ips = stack.pop()
        if ips:
            if isinstance(cur, str):
                if cur in heads:
                    return True
            elif isinstance(cur, list) and cur:
                if cur[0] == "->":
                    for s in cur[1:]:
                        stack.append((s, True))
                elif isinstance(cur[0], str) and cur[0] in heads:
                    return True
                else:
                    for a in cur[1:]:
                        stack.append((a, False))
        elif isinstance(cur, list) and cur:
            if cur[0] == "->" and len(cur) >= 3:
                stack.append((cur[1], False))
                for step in cur[2:]:
                    stack.append((step, True))
            elif isinstance(cur[0], str) and cur[0] in heads:
                return True
            else:
                for x in cur:
                    stack.append((x, False))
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

    wstack: list[Any] = list(body)
    while wstack:
        e = wstack.pop()
        if isinstance(e, list) and e:
            h = e[0]
            if isinstance(h, str):
                if h in _SCAN_DICT_HEADS and len(e) >= 2:
                    _collect_free_refs(e[1], decay_refs, include_holes=False)
                elif h == "->" and len(e) >= 3:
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
                if isinstance(x, list):
                    wstack.append(x)
    if not decay_refs:
        return decay_refs
    work = list(decay_refs)
    while work:
        nm = work.pop()
        for rhs in def_rhs.get(nm, ()):
            found: set[str] = set()
            _collect_free_refs(rhs, found, include_holes=False)
            for ref in found:
                if ref not in decay_refs:
                    decay_refs.add(ref)
                    work.append(ref)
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
            if h == "+" and (
                (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "+")
                or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == "+")
            ):
                stack_k: list[Any] = [expr[2], expr[1]]
                saw_real = False
                while stack_k:
                    cur_k = stack_k.pop()
                    if isinstance(cur_k, list) and len(cur_k) == 3 and cur_k[0] == "+":
                        stack_k.append(cur_k[2])
                        stack_k.append(cur_k[1])
                    else:
                        kk = _static_scalar_kind(cur_k, var_kinds)
                        if kk is None:
                            return None
                        if kk == "real":
                            saw_real = True
                return "real" if saw_real else "int"
            ka = _static_scalar_kind(expr[1], var_kinds)
            kb = _static_scalar_kind(expr[2], var_kinds)
            if ka is None or kb is None:
                return None
            return "real" if "real" in (ka, kb) else "int"
        if h == "if" and len(expr) == 4:
            saw_real_i = False
            saw_int_i = False
            cur_i: Any = expr
            while isinstance(cur_i, list) and len(cur_i) == 4 and cur_i[0] == "if":
                ka = _static_scalar_kind(cur_i[2], var_kinds)
                if ka is None:
                    return None
                if ka == "real":
                    saw_real_i = True
                elif ka == "int":
                    saw_int_i = True
                cur_i = cur_i[3]
            kb = _static_scalar_kind(cur_i, var_kinds)
            if kb is None:
                return None
            if saw_real_i or kb == "real":
                return "real"
            if saw_int_i or kb == "int":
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
            cur_nb: Any = expr
            while isinstance(cur_nb, list) and len(cur_nb) == 4 and cur_nb[0] == "if":
                if not _is_definitely_non_bool(cur_nb[2], non_bool_vars):
                    return False
                cur_nb = cur_nb[3]
            return _is_definitely_non_bool(cur_nb, non_bool_vars)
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
    pos_shadowed: bool = False,
) -> Any:
    """Apply exact algebraic simplifications recursively (iterative on deep `if`/`+`/`or`/`and` chains)."""
    if non_bool_vars is None:
        non_bool_vars = frozenset(_builtin_non_bool_vars(prog))
    if var_kinds is None:
        var_kinds = _builtin_scalar_kinds(prog)
    if not allow_decay_shape_fold:
        return _deep_copy_expr(expr)
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        return _deep_copy_expr(expr)
    kw = {
        "allow_int_if_fold": allow_int_if_fold,
        "allow_decay_shape_fold": allow_decay_shape_fold,
        "decay_vars": decay_vars,
        "pos_shadowed": pos_shadowed,
    }
    if h == "define" and len(expr) == 3:
        rhs_kw = {**kw, "allow_decay_shape_fold": allow_decay_shape_fold and (expr[1] not in decay_vars)}
        return ["define", expr[1], _fold_expr(expr[2], prog, non_bool_vars, var_kinds, **rhs_kw)]
    if isinstance(h, str) and h in _SCAN_DICT_HEADS and len(expr) >= 2:
        dec_f = _deep_copy_expr(expr[1])
        is_flip = len(expr) >= 5 and expr[4] == "'flip"
        rest_f = [
            _deep_copy_expr(a) if (idx >= 2 or (is_flip and idx == 1)) else _fold_expr(a, prog, non_bool_vars, var_kinds, **kw)
            for idx, a in enumerate(expr[2:])
        ]
        return [h, dec_f, *rest_f]
    if h == "->" and len(expr) >= 3:
        def _fold_pipe_step(step: Any) -> Any:
            if not isinstance(step, list) or not step:
                return step
            sh = step[0]
            if sh == "?":
                return _deep_copy_expr(step)
            if sh == "->":
                last_inner_sd = -1
                for idx in range(1, len(step)):
                    if _is_scan_dict_pipe_step(step[idx]):
                        last_inner_sd = idx
                if last_inner_sd >= 1:
                    inner_prefix = [_deep_copy_expr(x) for x in step[1:last_inner_sd]]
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
                        out_cl.append(_deep_copy_expr(cl))
                return ["case", *out_cl]
            if isinstance(sh, str) and sh in _SCAN_DICT_HEADS:
                is_flip = len(step) >= 4 and step[3] == "'flip"
                return [
                    sh,
                    *(
                        _deep_copy_expr(a) if (idx >= 2 or (is_flip and idx == 1)) else _fold_expr(a, prog, non_bool_vars, var_kinds, **kw)
                        for idx, a in enumerate(step[1:])
                    ),
                ]
            return [sh, *(_fold_expr(a, prog, non_bool_vars, var_kinds, **kw) for a in step[1:])]

        last_sd = -1
        for idx in range(2, len(expr)):
            if _is_scan_dict_pipe_step(expr[idx]):
                last_sd = idx
        if last_sd >= 2:
            prefix = [_deep_copy_expr(x) for x in expr[1:last_sd]]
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
            cur_pos_sh = pos_shadowed
            for b in expr[1]:
                cur_nb = frozenset(inner_nb)
                b_kw = {
                    **kw,
                    "allow_decay_shape_fold": allow_decay_shape_fold and (b[0] not in decay_vars),
                    "pos_shadowed": cur_pos_sh,
                }
                rhs = _fold_expr(b[1], prog, cur_nb, inner_vk, **b_kw)
                binds.append([b[0], rhs])
                if b[0] == "pos":
                    cur_pos_sh = True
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
        body_kw = {**kw, "pos_shadowed": pos_shadowed or any(b[0] == "pos" for b in binds)}
        return [h, binds, *(_fold_expr(e, prog, sub_nb, sub_vk, **body_kw) for e in expr[2:])]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        ivar, bnd = expr[1]
        sub_vk = dict(var_kinds)
        sub_vk[ivar] = "int"
        body_kw = {**kw, "pos_shadowed": pos_shadowed or (ivar == "pos")}
        return [
            "vec-of",
            [ivar, _fold_expr(bnd, prog, non_bool_vars, var_kinds, **kw)],
            _fold_expr(expr[2], prog, non_bool_vars | {ivar}, sub_vk, **body_kw),
        ]
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        jvar = expr[1][0]
        sub_nb = non_bool_vars - {jvar}
        sub_vk = {k: v for k, v in var_kinds.items() if k != jvar}
        body_kw = {**kw, "pos_shadowed": pos_shadowed or (jvar == "pos")}
        out = [
            h,
            list(expr[1]),
            _fold_expr(expr[2], prog, sub_nb, sub_vk, **body_kw),
            _fold_expr(expr[3], prog, sub_nb, sub_vk, **body_kw),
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

    # Iterative peeling for deep right-nested `if` chains and deep binary `+`/`or`/`and` chains
    if h == "if" and len(expr) == 4 and isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
        clauses_f: list[tuple[Any, Any]] = []
        cur_f: Any = expr
        while isinstance(cur_f, list) and len(cur_f) == 4 and cur_f[0] == "if":
            c_f = _fold_expr(cur_f[1], prog, non_bool_vars, var_kinds, **kw)
            t_f = _fold_expr(cur_f[2], prog, non_bool_vars, var_kinds, **kw)
            clauses_f.append((c_f, t_f))
            cur_f = cur_f[3]
        acc_f = _fold_expr(cur_f, prog, non_bool_vars, var_kinds, **kw)
        acc_ck = _canonical_key(acc_f)
        if_head_ck = (5, "if")
        for c_f, t_f in reversed(clauses_f):
            t_ck = _canonical_key(t_f)
            if t_ck == acc_ck:
                acc_f = t_f
                acc_ck = t_ck
            elif c_f in ("#t", "#f"):
                kept, dropped = (t_f, acc_f) if c_f == "#t" else (acc_f, t_f)
                kk = _static_scalar_kind(kept, var_kinds)
                kd = _static_scalar_kind(dropped, var_kinds)
                if kk == "real" and kd is not None:
                    acc_f = kept
                    acc_ck = t_ck if c_f == "#t" else acc_ck
                elif kk == "int" and kd in ("int", "bool") and allow_int_if_fold:
                    acc_f = kept
                    acc_ck = t_ck if c_f == "#t" else acc_ck
                elif kk == "bool" and kd == "bool":
                    acc_f = kept
                    acc_ck = t_ck if c_f == "#t" else acc_ck
                elif kk == "int" and kd == "real" and _shrdlu_ast._is_int_val(kept):
                    acc_f = float(kept)
                    acc_ck = _canonical_key(acc_f)
                else:
                    acc_f = ["if", c_f, t_f, acc_f]
                    acc_ck = (3, if_head_ck, _canonical_key(c_f), t_ck, acc_ck)
            else:
                acc_f = ["if", c_f, t_f, acc_f]
                acc_ck = (3, if_head_ck, _canonical_key(c_f), t_ck, acc_ck)
        return acc_f

    if h in ("+", "or", "and") and len(expr) == 3 and (
        (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == h)
        or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == h)
    ):
        def _can_drop_dw(x: Any) -> bool:
            return allow_decay_shape_fold or _static_scalar_kind(x, var_kinds) == "real"

        work_f: list[tuple[int, Any]] = [(0, expr)]
        vals_f: list[Any] = []
        while work_f:
            tag_f, node_f = work_f.pop()
            if tag_f == 0:
                if isinstance(node_f, list) and len(node_f) == 3 and node_f[0] == h:
                    work_f.append((1, h))
                    work_f.append((0, node_f[2]))
                    work_f.append((0, node_f[1]))
                else:
                    vals_f.append(_fold_expr(node_f, prog, non_bool_vars, var_kinds, **kw))
            else:
                b_f = vals_f.pop()
                a_f = vals_f.pop()
                if h == "+":
                    if _shrdlu_ast._is_num(a_f) and _shrdlu_ast._is_num(b_f):
                        vals_f.append(float(a_f) + float(b_f) if (isinstance(a_f, float) or isinstance(b_f, float)) else int(a_f) + int(b_f))
                    elif _is_int_zero(a_f) and _is_definitely_non_bool(b_f, non_bool_vars) and _can_drop_dw(b_f):
                        vals_f.append(b_f)
                    elif _is_int_zero(b_f) and _is_definitely_non_bool(a_f, non_bool_vars) and _can_drop_dw(a_f):
                        vals_f.append(a_f)
                    else:
                        vals_f.append(["+", a_f, b_f])
                elif h == "or":
                    if a_f == "#f" and _static_scalar_kind(b_f, var_kinds) == "bool":
                        vals_f.append(b_f)
                    elif b_f == "#f" and _static_scalar_kind(a_f, var_kinds) == "bool":
                        vals_f.append(a_f)
                    elif a_f == "#t" or b_f == "#t":
                        vals_f.append("#t")
                    else:
                        vals_f.append(["or", a_f, b_f])
                else:  # and
                    if a_f == "#t" and _static_scalar_kind(b_f, var_kinds) == "bool":
                        vals_f.append(b_f)
                    elif b_f == "#t" and _static_scalar_kind(a_f, var_kinds) == "bool":
                        vals_f.append(a_f)
                    elif a_f == "#f" or b_f == "#f":
                        vals_f.append("#f")
                    else:
                        vals_f.append(["and", a_f, b_f])
        return vals_f[0]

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
        if (args[1] == "pos" and prog.ape and not pos_shadowed) or args[1] == ["cur-pos"]:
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
        pos_sh = False
        for s in prog.body:
            fs = _fold_expr(
                s,
                out,
                frozenset(nb_vars),
                var_kinds,
                allow_int_if_fold=allow_int_if_fold,
                allow_decay_shape_fold=True,
                decay_vars=decay_vars,
                pos_shadowed=pos_sh,
            )
            body.append(fs)
            if isinstance(fs, list) and fs[:1] == ["define"] and len(fs) == 3:
                if fs[1] == "pos":
                    pos_sh = True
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
        body = [_deep_copy_expr(s) for s in prog.body]

    if dedup_bindings:
        last_def_idx: dict[str, int] = {
            stmt[1]: i
            for i, stmt in enumerate(body)
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3
        }
        local_binders = _collect_local_binders(body)
        seen_expr: dict[Any, tuple[str, set[str]]] = {}
        dep_index: dict[str, set[Any]] = {}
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
                stale_keys = dep_index.pop(name, None)
                if stale_keys:
                    for sk in list(stale_keys):
                        entry = seen_expr.pop(sk, None)
                        if entry is not None:
                            tnm, refs = entry
                            if tnm != name:
                                s_t = dep_index.get(tnm)
                                if s_t is not None:
                                    s_t.discard(sk)
                                    if not s_t:
                                        del dep_index[tnm]
                            for r in refs:
                                if r != name:
                                    s_r = dep_index.get(r)
                                    if s_r is not None:
                                        s_r.discard(sk)
                                        if not s_r:
                                            del dep_index[r]
                if hit is not None and hit[0] != name and not _would_capture_in_tail(
                    body[i + 1 :], name, hit[0], local_binders=local_binders
                ):
                    rename[name] = hit[0]
                    continue
                rename.pop(name, None)
                if not is_hole and i == last_def_idx.get(name) and ck not in seen_expr:
                    rhs_refs: set[str] = set()
                    _collect_free_refs(rhs, rhs_refs, include_holes=True)
                    if name not in rhs_refs:
                        seen_expr[ck] = (name, rhs_refs)
                        dep_index.setdefault(name, set()).add(ck)
                        for r in rhs_refs:
                            dep_index.setdefault(r, set()).add(ck)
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
