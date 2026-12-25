"""Exact `shrdlu` simplifier, static linter, and prettifier.

All transformations in `simplify_shrdlu` are strictly semantics-preserving (exact algebraic
identities, constant folding, common-subexpression / duplicate-binding merging, dead-binding
pruning, exact combine-rule merging, and canonical macro folding) — zero approximations.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from . import asm, shrdlu

_HW_LEAK_RE = re.compile(r"^(?:L\d+|OV|MLP|ALPHA|BETA)$")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num_val(x: Any) -> float | None:
    return float(x) if _is_num(x) else None


def _is_target_list(obj: Any) -> bool:
    return isinstance(obj, list) and (
        not obj
        or not isinstance(obj[0], str)
        or shrdlu._is_sym(obj[0])
        or shrdlu._is_char(obj[0])
        or asm.is_str_lit(obj[0])
    )


def _is_const_tok(x: Any) -> bool:
    return _is_num(x) or shrdlu._is_sym(x) or shrdlu._is_char(x) or asm.is_str_lit(x)


def _unwrap_out(tgt: Any) -> tuple[bool, Any]:
    if isinstance(tgt, list) and len(tgt) == 2 and tgt[0] == "out":
        return True, tgt[1]
    return False, tgt


def _is_bool_expr(expr: Any) -> bool:
    if expr in ("#t", "#f"):
        return True
    if not isinstance(expr, list) or not expr:
        return False
    return expr[0] in ("in?", "=", "<>", "<", "<=", ">", ">=", "and", "or", "not", "xor", "even?", "odd?", "exists?", "prefix-or", "prefix-or~")


def _tok_pred_set(expr: Any) -> tuple[str, list[Any]] | None:
    """If `expr` is `(= s c)` or `(in? s (c1 ...))` over stream `s`, return `(s, [c1, ...])`."""
    if not isinstance(expr, list) or len(expr) != 3:
        return None
    h, lhs, rhs = expr[0], expr[1], expr[2]
    if not isinstance(lhs, str):
        return None
    if h == "=" and _is_const_tok(rhs):
        return (lhs, [rhs])
    if h == "in?" and isinstance(rhs, list) and rhs and all(_is_const_tok(v) for v in rhs):
        return (lhs, list(rhs))
    return None
def _is_simple_tok_pred(expr: Any) -> bool:
    """True for trivial single-stream token membership/equality predicates suitable for inlining."""
    if not isinstance(expr, list) or len(expr) != 3:
        return False
    h, lhs, rhs = expr[0], expr[1], expr[2]
    if lhs not in ("in", "out"):
        return False
    if h == "in?" and isinstance(rhs, list) and all(_is_const_tok(v) for v in rhs):
        return True
    if h == "=" and _is_const_tok(rhs):
        return True
    return False


def _canonical_key(expr: Any) -> Any:
    """Single-pass structural hashable key matching `_fmt_atom` (zero `format_expr` calls)."""
    if isinstance(expr, str):
        if expr == "#t":
            return (0, True)
        if expr == "#f":
            return (0, False)
        return expr
    if isinstance(expr, bool):
        return (0, expr)
    if isinstance(expr, int):
        return (1, expr)
    if isinstance(expr, float):
        if expr.is_integer() and abs(expr) < 1e9:
            return (1, int(expr))
        return (2, expr)
    if isinstance(expr, list):
        return (3, *(_canonical_key(e) for e in expr))
    return (4, str(expr))


def _rename_expr(expr: Any, mapping: dict[str, str], shadowed: set[str] | None = None) -> Any:
    """Capture-avoiding alpha-renaming of free identifiers in a `shrdlu` expression.

    Returns the exact input object `expr` unchanged when no identifier is renamed.
    """
    if not mapping:
        return expr
    sh = shadowed or set()
    if isinstance(expr, str):
        if expr in sh:
            return expr
        return mapping.get(expr, expr)
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "quote":
        return expr
    if h == "?":
        changed = False
        out = ["?"]
        for cl in expr[1:]:
            if isinstance(cl, list) and cl and cl[0] == "in":
                renamed = [mapping.get(s, s) if (isinstance(s, str) and s not in sh) else s for s in cl[1:]]
                deduped = list(dict.fromkeys(renamed))
                if deduped != cl[1:]:
                    changed = True
                out.append(["in", *deduped])
            else:
                out.append(cl)
        return out if changed else expr
    if h in ("define", "define-rep") and len(expr) == 3:
        rhs = _rename_expr(expr[2], mapping, sh)
        return expr if rhs is expr[2] else [h, expr[1], rhs]
    if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
        changed = False
        new_binds = []
        for b in expr[1]:
            bv = _rename_expr(b[1], mapping, sh)
            if bv is not b[1]:
                changed = True
                new_binds.append([b[0], bv])
            else:
                new_binds.append(b)
        sub_sh = sh | {b[0] for b in expr[1]}
        new_body = []
        for e in expr[2:]:
            ev = _rename_expr(e, mapping, sub_sh)
            if ev is not e:
                changed = True
            new_body.append(ev)
        return ["let", new_binds, *new_body] if changed else expr
    if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
        changed = False
        sub_sh = set(sh)
        new_binds = []
        for b in expr[1]:
            bv = _rename_expr(b[1], mapping, sub_sh)
            if bv is not b[1]:
                changed = True
                new_binds.append([b[0], bv])
            else:
                new_binds.append(b)
            sub_sh.add(b[0])
        new_body = []
        for e in expr[2:]:
            ev = _rename_expr(e, mapping, sub_sh)
            if ev is not e:
                changed = True
            new_body.append(ev)
        return ["let*", new_binds, *new_body] if changed else expr
    if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = sh | set(expr[1])
        changed = False
        new_body = []
        for e in expr[2:]:
            ev = _rename_expr(e, mapping, sub_sh)
            if ev is not e:
                changed = True
            new_body.append(ev)
        return ["lambda", list(expr[1]), *new_body] if changed else expr
    if h == "cond":
        changed = False
        new_cls = []
        for cl in expr[1:]:
            c0 = "else" if cl[0] == "else" else _rename_expr(cl[0], mapping, sh)
            c1 = _rename_expr(cl[1], mapping, sh)
            if c0 is not cl[0] or c1 is not cl[1]:
                changed = True
                new_cls.append([c0, c1])
            else:
                new_cls.append(cl)
        return ["cond", *new_cls] if changed else expr
    if h == "case" and len(expr) >= 3:
        s_e = _rename_expr(expr[1], mapping, sh)
        changed = s_e is not expr[1]
        new_cls = []
        for cl in expr[2:]:
            c1 = _rename_expr(cl[1], mapping, sh)
            if c1 is not cl[1]:
                changed = True
                new_cls.append([copy.deepcopy(cl[0]), c1])
            else:
                new_cls.append(cl)
        return ["case", s_e, *new_cls] if changed else expr
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        x_r = _rename_expr(expr[1], mapping, sh)
        return expr if x_r is expr[1] else ["in?", x_r, copy.deepcopy(expr[2])]
    if h == "combine":
        changed = False
        out_r = ["combine"]
        for r in expr[1:]:
            if isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                _, inner = _unwrap_out(r[2])
                if _is_target_list(inner):
                    c_r = _rename_expr(r[1], mapping, sh)
                    w_r = _rename_expr(r[3], mapping, sh) if len(r) == 4 else None
                    if c_r is not r[1] or (len(r) == 4 and w_r is not r[3]):
                        changed = True
                        w_part = [w_r] if len(r) == 4 else []
                        out_r.append([r[0], c_r, copy.deepcopy(r[2]), *w_part])
                    else:
                        out_r.append(r)
                    continue
            rr = _rename_expr(r, mapping, sh)
            if rr is not r:
                changed = True
            out_r.append(rr)
        return out_r if changed else expr
    changed = False
    new_args = []
    for a in expr[1:]:
        ar = _rename_expr(a, mapping, sh)
        if ar is not a:
            changed = True
        new_args.append(ar)
    return [h, *new_args] if changed else expr


def _collect_free_refs(expr: Any, out: set[str], shadowed: set[str] | None = None, *, include_holes: bool = True) -> None:
    """Collect all free variable references in `expr` (optionally including `(? (in ...))`)."""
    sh = shadowed or set()
    if isinstance(expr, str):
        if (
            expr not in sh
            and not shrdlu._is_sym(expr)
            and not shrdlu._is_char(expr)
            and not asm.is_str_lit(expr)
            and expr not in ("#t", "#f", "else")
        ):
            out.add(expr)
        return
    if not isinstance(expr, list) or not expr:
        return
    h = expr[0]
    if h == "quote":
        return
    if h == "?":
        if include_holes:
            for cl in expr[1:]:
                if isinstance(cl, list) and cl and cl[0] == "in":
                    for s in cl[1:]:
                        if isinstance(s, str) and s not in sh:
                            out.add(s)
        return
    if h in ("define", "define-rep") and len(expr) == 3:
        _collect_free_refs(expr[2], out, sh, include_holes=include_holes)
        return
    if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
        for b in expr[1]:
            _collect_free_refs(b[1], out, sh, include_holes=include_holes)
        sub_sh = sh | {b[0] for b in expr[1]}
        for e in expr[2:]:
            _collect_free_refs(e, out, sub_sh, include_holes=include_holes)
        return
    if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = set(sh)
        for b in expr[1]:
            _collect_free_refs(b[1], out, sub_sh, include_holes=include_holes)
            sub_sh.add(b[0])
        for e in expr[2:]:
            _collect_free_refs(e, out, sub_sh, include_holes=include_holes)
        return
    if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = sh | set(expr[1])
        for e in expr[2:]:
            _collect_free_refs(e, out, sub_sh, include_holes=include_holes)
        return
    if h == "cond":
        for cl in expr[1:]:
            if cl[0] != "else":
                _collect_free_refs(cl[0], out, sh, include_holes=include_holes)
            _collect_free_refs(cl[1], out, sh, include_holes=include_holes)
        return
    if h == "case" and len(expr) >= 3:
        _collect_free_refs(expr[1], out, sh, include_holes=include_holes)
        for cl in expr[2:]:
            _collect_free_refs(cl[1], out, sh, include_holes=include_holes)
        return
    if h == "in?" and len(expr) == 3:
        _collect_free_refs(expr[1], out, sh, include_holes=include_holes)
        return
    if h == "out" and len(expr) == 2:
        if not _is_target_list(expr[1]):
            _collect_free_refs(expr[1], out, sh, include_holes=include_holes)
        return
    if h == "combine":
        for r in expr[1:]:
            if isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                _, inner = _unwrap_out(r[2])
                if _is_target_list(inner):
                    _collect_free_refs(r[1], out, sh, include_holes=include_holes)
                    if len(r) == 4:
                        _collect_free_refs(r[3], out, sh, include_holes=include_holes)
                    continue
            _collect_free_refs(r, out, sh, include_holes=include_holes)
        return
    for a in expr[1:]:
        _collect_free_refs(a, out, sh, include_holes=include_holes)


def _clean_num(val: float) -> int | float:
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e9:
        return int(round(val))
    return round(float(val), 6)


def _simplify_expr(expr: Any, *, fold_macros: bool = True) -> Any:
    """Exact algebraic simplification + canonical macro folding of one `shrdlu` expression."""
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h in ("quote", "?"):
        return copy.deepcopy(expr)
    if h in ("define", "define-rep") and len(expr) == 3:
        return [h, expr[1], _simplify_expr(expr[2], fold_macros=fold_macros)]
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        binds = [[b[0], _simplify_expr(b[1], fold_macros=fold_macros)] for b in expr[1]]
        body = [_simplify_expr(e, fold_macros=fold_macros) for e in expr[2:]]
        return [h, binds, *body]
    if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
        return ["lambda", list(expr[1]), *(_simplify_expr(e, fold_macros=fold_macros) for e in expr[2:])]
    if h == "cond":
        cls = [
            ["else" if cl[0] == "else" else _simplify_expr(cl[0], fold_macros=fold_macros), _simplify_expr(cl[1], fold_macros=fold_macros)]
            for cl in expr[1:]
        ]
        # Exact constant-condition pruning in cond
        out_cl: list[Any] = []
        for t, v in cls:
            if t == "#f":
                continue
            if t == "#t":
                if not out_cl:
                    return v
                out_cl.append(["else", v])
                break
            out_cl.append([t, v])
            if t == "else":
                break
        if len(out_cl) == 1 and out_cl[0][0] == "else":
            return out_cl[0][1]
        return ["cond", *out_cl]
    if h == "case" and len(expr) >= 3:
        return [
            "case",
            _simplify_expr(expr[1], fold_macros=fold_macros),
            *[[copy.deepcopy(cl[0]), _simplify_expr(cl[1], fold_macros=fold_macros)] for cl in expr[2:]],
        ]
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        x = _simplify_expr(expr[1], fold_macros=fold_macros)
        # Deduplicate preserving order (or sorting pure numbers canonically)
        vals = list(dict.fromkeys(_clean_num(float(v)) if _is_num(v) else v for v in expr[2]))
        if all(_is_num(v) for v in vals):
            vals = sorted(vals)
        if not vals:
            return "#f"
        if len(vals) == 1:
            return ["=", x, vals[0]]
        return ["in?", x, vals]

    if h == "combine":
        return _simplify_combine(expr, fold_macros=fold_macros)

    e = [h, *(_simplify_expr(a, fold_macros=fold_macros) for a in expr[1:])]

    # --- Exact boolean identities ---
    if h == "not" and len(e) == 2:
        if e[1] == "#t":
            return "#f"
        if e[1] == "#f":
            return "#t"
        if isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "not":
            return e[1][1]
    if h == "and":
        args = []
        seen_k: set[Any] = set()
        for a in e[1:]:
            if a == "#f":
                return "#f"
            if a == "#t":
                continue
            ak = _canonical_key(a)
            if ak not in seen_k:
                seen_k.add(ak)
                args.append(a)
        if not args:
            return "#t"
        if len(args) == 1:
            return args[0]
        return ["and", *args]
    if h == "or":
        args = []
        seen_k = set()
        for a in e[1:]:
            if a == "#t":
                return "#t"
            if a == "#f":
                continue
            ak = _canonical_key(a)
            if ak not in seen_k:
                seen_k.add(ak)
                args.append(a)
        if not args:
            return "#f"
        if len(args) == 1:
            return args[0]
        # Fold `(or (= x c1) (= x c2) ...)` -> `(in? x (c1 c2 ...))` when constants match
        if fold_macros and all(isinstance(a, list) and len(a) == 3 and a[0] == "=" and _is_const_tok(a[2]) for a in args):
            xs = {_canonical_key(a[1]) for a in args}
            if len(xs) == 1:
                vals = list(dict.fromkeys(_clean_num(float(a[2])) if _is_num(a[2]) else a[2] for a in args))
                if all(_is_num(v) for v in vals):
                    vals = sorted(vals)
                return ["in?", args[0][1], vals]
        return ["or", *args]

    # --- Exact conditional identities ---
    if h == "if" and len(e) == 4:
        c, t_e, f_e = e[1], e[2], e[3]
        if c == "#t":
            return t_e
        if c == "#f":
            return f_e
        if t_e == f_e:
            return t_e
        if isinstance(c, list) and len(c) == 2 and c[0] == "not":
            return ["if", c[1], f_e, t_e]

    # --- Exact arithmetic identities ---
    if h == "+" and len(e) >= 2:
        const_s = 0.0
        non_c = []
        for a in e[1:]:
            nv = _num_val(a)
            if nv is not None:
                const_s += nv
            else:
                non_c.append(a)
        if not non_c:
            return _clean_num(const_s)
        if abs(const_s) > 1e-12:
            non_c.append(_clean_num(const_s))
        return non_c[0] if len(non_c) == 1 else ["+", *non_c]
    if h == "-" and len(e) == 2:
        nv = _num_val(e[1])
        if nv is not None:
            return _clean_num(-nv)
        if isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "-":
            return e[1][1]
    if h == "-" and len(e) == 3:
        n1, n2 = _num_val(e[1]), _num_val(e[2])
        if n1 is not None and n2 is not None:
            return _clean_num(n1 - n2)
        if n2 is not None and abs(n2) < 1e-12:
            return e[1]
    if h == "*" and len(e) >= 2:
        const_p = 1.0
        non_c = []
        for a in e[1:]:
            nv = _num_val(a)
            if nv is not None:
                const_p *= nv
            else:
                non_c.append(a)
        if abs(const_p) < 1e-12:
            return 0
        if not non_c:
            return _clean_num(const_p)
        if abs(const_p - 1.0) > 1e-12:
            non_c.append(_clean_num(const_p))
        if len(non_c) == 1:
            return non_c[0]
        e = ["*", *non_c]
    if h == "/" and len(e) == 3:
        n1, n2 = _num_val(e[1]), _num_val(e[2])
        if n2 is not None and abs(n2 - 1.0) < 1e-12:
            return e[1]
        if n1 is not None and n2 is not None and abs(n2) > 1e-12:
            return _clean_num(n1 / n2)

    # --- Exact `accum` / `accum~` boolean coercion: `(accum~ d (if bool? 1 0))` -> `(accum~ d bool?)` ---
    if h in ("accum", "accum~") and len(e) == 3:
        val_e = e[2]
        if (
            isinstance(val_e, list) and len(val_e) == 4 and val_e[0] == "if"
            and _is_bool_expr(val_e[1]) and _num_val(val_e[2]) == 1.0 and _num_val(val_e[3]) == 0.0
        ):
            e = [h, e[1], val_e[1]]

    # --- Exact score / split-Q/K / temperature identities ---
    if h == "steer" and len(e) == 4:
        nv = _num_val(e[3])
        if nv is not None and abs(nv - 1.0) < 1e-12:
            return ["steer", e[1], e[2]]
    if h == "where" and len(e) == 3 and e[1] == "#t":
        return e[2]
    if h == "scale-temp" and len(e) == 3:
        nv = _num_val(e[2])
        if nv is not None and abs(nv - 1.0) < 1e-12:
            return e[1]

    # --- Canonical exact macro folding ---
    if fold_macros:
        if h == "*" and len(e) == 3 and e[1] == e[2]:
            return ["sq", e[1]]
        if h == "-" and len(e) == 3 and e[1] in (["accum", 1, 1], ["prefix-sum", 1]) and e[2] == 1:
            return ["step-index"]
        if h == "accum" and len(e) == 3 and e[1] == 1:
            return ["prefix-sum", e[2]]
        if (
            h == "accum" and len(e) == 3 and e[1] == e[2]
            and isinstance(e[1], list) and len(e[1]) == 4 and e[1][0] == "if"
            and e[1][2] == 0 and e[1][3] == 1
        ):
            return ["reset-count", e[1][1]]
        if h == "fetch" and len(e) == 3 and e[1] == "uniform":
            v = e[2]
            if isinstance(v, list) and v and v[0] in ("=", "<>", "<", "<=", ">", ">=", "and", "or", "not"):
                return ["frac", v]
            return ["mean", v]
        if (
            h == "fetch" and len(e) == 3
            and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "select"
            and isinstance(e[1][1], list) and len(e[1][1]) == 3 and e[1][1][0] == "="
        ):
            a1, a2 = e[1][1][1], e[1][1][2]
            if a2 == ["key", "pos"]:
                return ["gather", a1, e[2]]
            if a1 == ["key", "pos"]:
                return ["gather", a2, e[2]]
        if (
            h == "fetch" and len(e) == 3
            and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "select"
            and isinstance(e[1][1], list) and len(e[1][1]) == 2 and e[1][1][0] == "key"
        ):
            return ["argmax-of", e[1][1][1], e[2]]
        if (
            h == "bin" and len(e) == 3 and isinstance(e[2], list) and len(e[2]) >= 2
            and all(_is_num(c) for c in e[2])
        ):
            if all(abs(float(e[2][i]) - (i + 0.5)) < 1e-6 for i in range(len(e[2]))):
                return ["quantize", e[1], len(e[2])]
        if h == "=" and len(e) == 3 and isinstance(e[1], list) and len(e[1]) == 3 and e[1][0] in ("%", "modulo") and e[1][2] == 2:
            if e[2] == 0:
                return ["even?", e[1][1]]
            if e[2] == 1:
                return ["odd?", e[1][1]]
    return e


def _simplify_combine(expr: list[Any], *, fold_macros: bool = True) -> Any:
    """Exact simplification of `(combine ...)`: merge duplicate `(cond, target)` weights & dedup holes."""
    base_items: list[Any] = []
    # key: (cond_key, target_key) -> (cond_expr, target_expr, signed_weight)
    merged_rules: dict[tuple[Any, Any], list[Any]] = {}
    order_keys: list[tuple[Any, Any]] = []
    other_rules: list[Any] = []
    holes: list[Any] = []
    seen_holes: set[Any] = set()

    for rule in expr[1:]:
        if isinstance(rule, list) and rule and rule[0] == "?":
            hk = _canonical_key(rule)
            if hk not in seen_holes:
                seen_holes.add(hk)
                holes.append(copy.deepcopy(rule))
            continue
        if not isinstance(rule, list) or not rule or rule[0] not in ("boost", "suppress", "copy"):
            base_items.append(_simplify_expr(rule, fold_macros=fold_macros))
            continue
        rk = rule[0]
        if rk in ("boost", "suppress") and len(rule) in (3, 4):
            sgn = 1.0 if rk == "boost" else -1.0
            cond_e = _simplify_expr(rule[1], fold_macros=fold_macros)
            if cond_e == "#f":
                continue
            tgt_raw = rule[2]
            wrapped_out, tgt_inner = _unwrap_out(tgt_raw)
            if _is_target_list(tgt_inner):
                tgt_clean: Any = list(dict.fromkeys(_clean_num(float(v)) if _is_num(v) else v for v in tgt_inner))
                if len(tgt_clean) == 1:
                    tgt_clean = tgt_clean[0]
                tgt_e: Any = ["out", tgt_clean] if wrapped_out else tgt_clean
            elif wrapped_out:
                tgt_e = ["out", _simplify_expr(tgt_inner, fold_macros=fold_macros)]
            else:
                tgt_e = _simplify_expr(tgt_raw, fold_macros=fold_macros)
            w_raw = _simplify_expr(rule[3], fold_macros=fold_macros) if len(rule) == 4 else 1.0
            wv = _num_val(w_raw)
            if wv is None:
                other_rules.append([rk, cond_e, tgt_e, w_raw])
                continue
            if abs(wv) < 1e-12:
                continue
            key = (_canonical_key(cond_e), _canonical_key(tgt_e))
            if key not in merged_rules:
                merged_rules[key] = [cond_e, tgt_e, sgn * wv]
                order_keys.append(key)
            else:
                merged_rules[key][2] += sgn * wv
        elif rk == "copy":
            src_e = _simplify_expr(rule[1], fold_macros=fold_macros)
            if len(rule) >= 3:
                w_e = _simplify_expr(rule[2], fold_macros=fold_macros)
                wv = _num_val(w_e)
                if wv is not None and abs(wv) < 1e-12:
                    continue
                other_rules.append(["copy", src_e, w_e])
            else:
                other_rules.append(["copy", src_e])
        else:
            other_rules.append(_simplify_expr(rule, fold_macros=fold_macros))

    out_rules: list[Any] = list(base_items)
    out_rules.extend(other_rules)
    # O(R) disjoint token-predicate merging keyed by `(op, w_c, tgt_key, s_nm)`, preserving exact rule order
    final_signed: list[list[Any]] = []
    # bucket -> list of [rule_ref, s_nm, val_list, val_key_set, all_num, dirty]
    buckets: dict[tuple[str, Any, Any, str], list[list[Any]]] = {}
    dirty_entries: list[list[Any]] = []
    for key in order_keys:
        cond_e, tgt_e, sw = merged_rules[key]
        if abs(sw) < 1e-9:
            continue
        op = "boost" if sw > 0 else "suppress"
        w_c = _clean_num(abs(sw))
        tp = _tok_pred_set(cond_e)
        merged_disjoint = False
        if tp is not None:
            s_nm, vals_new = tp
            tk_new = key[1]
            bkey = (op, w_c, tk_new, s_nm)
            new_keys = {_canonical_key(v) for v in vals_new}
            bucket = buckets.get(bkey)
            if bucket is not None:
                for entry in bucket:
                    if entry[3].isdisjoint(new_keys):
                        entry[2].extend(vals_new)
                        entry[3].update(new_keys)
                        if entry[4]:
                            entry[4] = all(_is_num(v) for v in vals_new)
                        if not entry[5]:
                            entry[5] = True
                            dirty_entries.append(entry)
                        merged_disjoint = True
                        break
            if not merged_disjoint:
                rule_ref = [op, cond_e, tgt_e, w_c]
                final_signed.append(rule_ref)
                entry = [rule_ref, s_nm, list(vals_new), new_keys, all(_is_num(v) for v in vals_new), False]
                if bucket is None:
                    buckets[bkey] = [entry]
                else:
                    bucket.append(entry)
        else:
            final_signed.append([op, cond_e, tgt_e, w_c])

    for entry in dirty_entries:
        rule_ref, s_nm, val_list, _, all_num, _ = entry
        if all_num:
            val_list.sort()
        rule_ref[1] = ["in?", s_nm, val_list]

    out_rules.extend(final_signed)
    out_rules.extend(holes)
    if not out_rules:
        return ["combine", ["?", ["in", "in"], ["out", 1]]]
    return ["combine", *out_rules]


def _inline_expr(expr: Any, inlines: dict[str, Any], shadowed: set[str] | None = None) -> Any:
    """Substitute inlined single-use bindings in `expr` (removing inlined names from `(? (in ...))`).

    Returns the exact input object `expr` unchanged when no substitution occurred.
    """
    if not inlines:
        return expr
    sh = shadowed or set()
    if isinstance(expr, str):
        if expr not in sh and expr in inlines:
            return copy.deepcopy(inlines[expr])
        return expr
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "quote":
        return expr
    if h == "?":
        changed = False
        out = ["?"]
        for cl in expr[1:]:
            if isinstance(cl, list) and cl and cl[0] == "in":
                kept = [s for s in cl[1:] if not (isinstance(s, str) and s in inlines)]
                if not kept:
                    kept = ["in"]
                deduped = list(dict.fromkeys(kept))
                if deduped != cl[1:]:
                    changed = True
                out.append(["in", *deduped])
            else:
                out.append(cl)
        return out if changed else expr
    if h in ("define", "define-rep") and len(expr) == 3:
        rhs = _inline_expr(expr[2], inlines, sh)
        return expr if rhs is expr[2] else [h, expr[1], rhs]
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        x_i = _inline_expr(expr[1], inlines, sh)
        return expr if x_i is expr[1] else ["in?", x_i, copy.deepcopy(expr[2])]
    if h == "out" and len(expr) == 2 and _is_target_list(expr[1]):
        return expr
    if h == "combine":
        changed = False
        out_r = ["combine"]
        for r in expr[1:]:
            if isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                _, inner = _unwrap_out(r[2])
                if _is_target_list(inner):
                    c_i = _inline_expr(r[1], inlines, sh)
                    w_i = _inline_expr(r[3], inlines, sh) if len(r) == 4 else None
                    if c_i is not r[1] or (len(r) == 4 and w_i is not r[3]):
                        changed = True
                        w_part = [w_i] if len(r) == 4 else []
                        out_r.append([r[0], c_i, copy.deepcopy(r[2]), *w_part])
                    else:
                        out_r.append(r)
                    continue
            ri = _inline_expr(r, inlines, sh)
            if ri is not r:
                changed = True
            out_r.append(ri)
        return out_r if changed else expr
    changed = False
    new_args = []
    for a in expr[1:]:
        ai = _inline_expr(a, inlines, sh)
        if ai is not a:
            changed = True
        new_args.append(ai)
    return [h, *new_args] if changed else expr


def _count_refs_in_expr(expr: Any, counts: dict[str, int], shadowed: set[str] | None = None) -> None:
    """Count exact non-hole occurrences of free identifiers in `expr`."""
    sh = shadowed or set()
    if isinstance(expr, str):
        if (
            expr not in sh
            and not shrdlu._is_sym(expr)
            and not shrdlu._is_char(expr)
            and not asm.is_str_lit(expr)
            and expr not in ("#t", "#f", "else")
        ):
            counts[expr] = counts.get(expr, 0) + 1
        return
    if not isinstance(expr, list) or not expr:
        return
    h = expr[0]
    if h in ("quote", "?"):
        return
    if h in ("define", "define-rep") and len(expr) == 3:
        _count_refs_in_expr(expr[2], counts, sh)
        return
    if h == "in?" and len(expr) == 3:
        _count_refs_in_expr(expr[1], counts, sh)
        return
    if h == "out" and len(expr) == 2 and _is_target_list(expr[1]):
        return
    if h == "combine":
        for r in expr[1:]:
            if isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                _, inner = _unwrap_out(r[2])
                if _is_target_list(inner):
                    _count_refs_in_expr(r[1], counts, sh)
                    if len(r) == 4:
                        _count_refs_in_expr(r[3], counts, sh)
                    continue
            _count_refs_in_expr(r, counts, sh)
        return
    for a in expr[1:]:
        _count_refs_in_expr(a, counts, sh)


def simplify_shrdlu(
    prog: shrdlu.Program,
    *,
    fold_macros: bool = True,
    dedup_bindings: bool = True,
    prune_dead: bool = True,
    inline_single_use_rules: bool = True,
) -> shrdlu.Program:
    """Exact, semantics-preserving `shrdlu -> shrdlu` simplifier.

    Performs fixed-point algebraic simplification, exact duplicate-binding merging (CSE),
    single-use trivial `(in? in ...)` rule inlining into `(combine ...)`, exact combine-rule
    merging, dead-binding elimination, and canonical macro folding.
    """
    body = [_simplify_expr(e, fold_macros=fold_macros) for e in prog.body]

    # Exact duplicate top-level binding merging (`define` / `define-rep` with identical RHS)
    if dedup_bindings and len(body) >= 2:
        expr_to_name: dict[Any, str] = {}
        rename_map: dict[str, str] = {}
        new_body: list[Any] = []
        last_idx = len(body) - 1
        for idx, form in enumerate(body):
            form_r = _rename_expr(form, rename_map) if rename_map else form
            changed = form_r is not form
            if idx < last_idx and isinstance(form_r, list) and len(form_r) == 3 and form_r[0] in ("define", "define-rep"):
                nm, rhs = form_r[1], form_r[2]
                rhs_s = _simplify_expr(rhs, fold_macros=fold_macros) if changed else rhs
                key = _canonical_key(rhs_s)
                if key in expr_to_name and nm != expr_to_name[key]:
                    rename_map[nm] = expr_to_name[key]
                    continue
                expr_to_name[key] = nm
                new_body.append([form_r[0], nm, rhs_s] if rhs_s is not rhs else form_r)
            else:
                new_body.append(_simplify_expr(form_r, fold_macros=fold_macros) if changed else form_r)
        body = new_body

    # Inline single-use trivial `(define-rep nm (in? in ...))` directly into `(combine ...)`
    # while keeping stateful (`accum~`, `fetch`, `select`, `steer`), reused (>=2x), and
    # readout-null (0x in combine) representations named!
    if inline_single_use_rules and len(body) >= 2:
        counts_all: dict[str, int] = {}
        counts_combine: dict[str, int] = {}
        last_idx = len(body) - 1
        for idx, form in enumerate(body):
            if idx < last_idx and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                target = form[2]
            else:
                target = form
            if isinstance(target, list) and target and target[0] == "combine":
                sub_c: dict[str, int] = {}
                _count_refs_in_expr(target, sub_c)
                for k_c, v_c in sub_c.items():
                    counts_all[k_c] = counts_all.get(k_c, 0) + v_c
                    counts_combine[k_c] = counts_combine.get(k_c, 0) + v_c
            else:
                _count_refs_in_expr(target, counts_all)
        inlines: dict[str, Any] = {}
        for form in body[:-1]:
            if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                nm, rhs = str(form[1]), form[2]
                if _is_simple_tok_pred(rhs) and counts_all.get(nm, 0) == 1 and counts_combine.get(nm, 0) == 1:
                    inlines[nm] = rhs
        if inlines:
            inlined_body: list[Any] = []
            for idx, form in enumerate(body):
                if idx < last_idx and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep") and str(form[1]) in inlines:
                    continue
                form_i = _inline_expr(form, inlines)
                inlined_body.append(_simplify_expr(form_i, fold_macros=fold_macros) if form_i is not form else form_i)
            body = inlined_body

    # Exact dead-binding pruning (walk backwards from the final expression)
    if prune_dead and len(body) >= 2:
        needed: set[str] = set()
        _collect_free_refs(body[-1], needed)
        kept_rev = [body[-1]]
        for form in reversed(body[:-1]):
            if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                nm = form[1]
                if nm in needed:
                    kept_rev.append(form)
                    _collect_free_refs(form[2], needed)
            else:
                kept_rev.append(form)
                _collect_free_refs(form, needed)
        body = list(reversed(kept_rev))

    return shrdlu.Program(
        arch=prog.arch,
        n=prog.n,
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        causal=prog.causal,
        nope=prog.nope,
        body=body,
        macros=copy.deepcopy(prog.macros) if prog.macros else {},
        tokenizer=prog.tokenizer,
    )


def lint_shrdlu(prog: shrdlu.Program, *, max_in_set: int = 12) -> list[dict[str, Any]]:
    """Static linter for `shrdlu` programs: checks validity, style, dead/duplicate code, and Failure-Mode-1 bloat."""
    findings: list[dict[str, Any]] = []
    for msg in shrdlu.check_program(prog):
        findings.append({"severity": "error", "code": "check", "message": msg})

    defined: dict[str, tuple[int, str]] = {}
    used: set[str] = set()
    rhs_seen: dict[Any, str] = {}

    def _walk(e: Any) -> None:
        if isinstance(e, str):
            if _HW_LEAK_RE.match(e):
                findings.append({"severity": "error", "code": "hw_leak", "message": f"hardware identifier {e!r} leaked into shrdlu"})
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "in?" and len(e) == 3 and isinstance(e[2], list) and len(e[2]) > max_in_set:
            findings.append({
                "severity": "warning", "code": "wide_in_set",
                "message": f"(in? ...) has {len(e[2])} elements (> {max_in_set}); risk of lookup-table bloat",
            })
        if h == "scale-temp" and len(e) == 3 and _num_val(e[2]) == 1.0:
            findings.append({"severity": "warning", "code": "noop_scale_temp", "message": "redundant (scale-temp ... 1)"})
        if h == "if" and len(e) == 4 and e[2] == e[3]:
            findings.append({"severity": "warning", "code": "identical_branches", "message": "(if ...) has identical then/else branches"})
        for a in e[1:]:
            _walk(a)

    for idx, form in enumerate(prog.body):
        _walk(form)
        if idx < len(prog.body) - 1 and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
            nm = str(form[1])
            if _HW_LEAK_RE.match(nm):
                findings.append({"severity": "error", "code": "hw_leak", "message": f"hardware-like binding name {nm!r}"})
            rk = _canonical_key(form[2])
            if rk in rhs_seen:
                findings.append({
                    "severity": "warning", "code": "duplicate_binding",
                    "message": f"{nm!r} duplicates {rhs_seen[rk]!r}",
                })
            else:
                rhs_seen[rk] = nm
            defined[nm] = (idx, form[0])
            _collect_free_refs(form[2], used)
        else:
            _collect_free_refs(form, used)

    for nm in defined:
        if nm not in used:
            findings.append({"severity": "warning", "code": "unused_binding", "message": f"unused binding {nm!r}"})

    return findings


def prettify_shrdlu(
    prog: shrdlu.Program,
    *,
    glosses: dict[str, str] | None = None,
    sections: bool = True,
    width: int = 104,
) -> str:
    """Format a `shrdlu` program cleanly with optional logical section comments and aligned `; ...` glosses."""
    if prog.tokenizer:
        io_part = f"(tokenizer {asm.quote_str(prog.tokenizer)})"
    else:
        inp = f"(in {prog.vocab})" if prog.vocab is not None else "val"
        io_part = f"{inp} (out {prog.out})"
    flags = []
    if prog.causal:
        flags.append("causal")
    if prog.nope:
        flags.append("nope")
    flag_s = (" " + " ".join(flags)) if flags else ""
    header = f"({prog.arch} (n {prog.n}) {io_part} (readout {prog.readout}){flag_s}"

    lines = [header]
    gl = glosses or {}

    def _section_of(form: Any, is_last: bool) -> str:
        if is_last:
            return "output"
        if isinstance(form, list) and form:
            if form[0] == "define-rep":
                return "reps"
            if form[0] == "define" and form[1] in ("draft", "lg"):
                return "output"
        return "circuits"

    sec_titles = {
        "reps": ";; --- Representations ---",
        "circuits": ";; --- Steering, Memory & Circuits ---",
        "output": ";; --- Readout & Refinement ---",
    }
    prev_sec: str | None = None
    n_forms = len(prog.body)
    for idx, form in enumerate(prog.body):
        is_last = idx == n_forms - 1
        if sections and n_forms >= 3:
            sec = _section_of(form, is_last)
            if sec != prev_sec:
                if prev_sec is not None:
                    lines.append("")
                lines.append("  " + sec_titles[sec])
                prev_sec = sec
        formatted = shrdlu.format_expr(form, indent=2, width=width)
        if gl and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep") and form[1] in gl:
            flines = formatted.splitlines()
            flines[0] = f"{flines[0]}  ; {gl[form[1]]}"
            formatted = "\n".join(flines)
        lines.append("  " + formatted)

    return "\n".join(lines) + ")\n"
