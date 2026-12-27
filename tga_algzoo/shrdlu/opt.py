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
        if math.isinf(expr):
            return (2, "-inf" if expr < 0 else "inf")
        if expr.is_integer() and abs(expr) < 1e9:
            return (1, int(expr))
        return (2, expr)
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


def _rename_expr(expr: Any, mapping: dict[str, str], *, bound: frozenset[str] = frozenset()) -> Any:
    """Capture-avoiding variable renaming over a shrdlu v4 expression."""
    if isinstance(expr, str):
        if expr not in bound and expr in mapping:
            return mapping[expr]
        return expr
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?" and len(expr) == 3 and isinstance(expr[1], list) and expr[1][:1] == ["from"]:
        return ["?", ["from", *(_rename_expr(a, mapping, bound=bound) for a in expr[1][1:])], copy.deepcopy(expr[2])]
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


def _fold_expr(expr: Any, prog: _shrdlu_ast.Program) -> Any:
    """Apply exact algebraic simplifications recursively."""
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        return copy.deepcopy(expr)
    if h == "define" and len(expr) == 3:
        return ["define", expr[1], _fold_expr(expr[2], prog)]
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        binds = [[b[0], _fold_expr(b[1], prog)] for b in expr[1]]
        return [h, binds, *(_fold_expr(e, prog) for e in expr[2:])]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
        return ["vec-of", [expr[1][0], _fold_expr(expr[1][1], prog)], _fold_expr(expr[2], prog)]
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        out = [h, list(expr[1]), _fold_expr(expr[2], prog), _fold_expr(expr[3], prog)]
        if len(expr) == 5:
            out.append(_fold_expr(expr[4], prog))
        return out
    if h == "at" and len(expr) == 3:
        return ["at", expr[1], _fold_expr(expr[2], prog)]
    if h == "cond":
        out_cl = []
        for cl in expr[1:]:
            if cl[0] == "else":
                out_cl.append(["else", _fold_expr(cl[1], prog)])
            else:
                out_cl.append([_fold_expr(cl[0], prog), _fold_expr(cl[1], prog)])
        return ["cond", *out_cl]
    if h == "case":
        val = _fold_expr(expr[1], prog)
        out_cl = []
        for cl in expr[2:]:
            if cl[0] == "else":
                out_cl.append(["else", _fold_expr(cl[1], prog)])
            else:
                out_cl.append([_fold_expr(cl[0], prog), _fold_expr(cl[1], prog)])
        return ["case", val, *out_cl]

    args = [_fold_expr(a, prog) for a in expr[1:]]

    # Exact local identities
    if h == "not" and len(args) == 1:
        a = args[0]
        if a == "#t":
            return "#f"
        if a == "#f":
            return "#t"
        if isinstance(a, list) and len(a) == 2 and a[0] == "not":
            return a[1]

    if h == "real" and len(args) == 1 and isinstance(args[0], list) and len(args[0]) == 2 and args[0][0] == "real":
        return args[0]

    if h == "int" and len(args) == 1 and isinstance(args[0], list) and len(args[0]) == 2 and args[0][0] == "int":
        return args[0]

    if h == "prev" and len(args) >= 2 and _is_zero(args[1]):
        return args[0]

    if h == "gather" and len(args) == 2:
        if (args[1] == "pos" and prog.ape) or args[1] == ["cur-pos"]:
            return args[0]

    if h == "+" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            r = float(a) + float(b)
            return int(r) if r.is_integer() else r
        if _is_zero(a):
            return b
        if _is_zero(b):
            return a

    if h == "-" and len(args) == 1:
        a = args[0]
        if _shrdlu_ast._is_num(a):
            r = -float(a)
            return int(r) if r.is_integer() else r
        if isinstance(a, list) and len(a) == 2 and a[0] == "-":
            return a[1]

    if h == "-" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            r = float(a) - float(b)
            return int(r) if r.is_integer() else r
        if _is_zero(b):
            return a
        if _is_zero(a):
            return _fold_expr(["-", b], prog)

    if h == "*" and len(args) == 2:
        a, b = args
        if _shrdlu_ast._is_num(a) and _shrdlu_ast._is_num(b):
            r = float(a) * float(b)
            return int(r) if r.is_integer() else r
        if _is_one(a):
            return b
        if _is_one(b):
            return a

    if h == "/" and len(args) == 2:
        a, b = args
        if _is_one(b):
            return a

    if h == "and" and len(args) == 2:
        a, b = args
        if a == "#t":
            return b
        if b == "#t":
            return a
        if a == "#f" or b == "#f":
            return "#f"

    if h == "or" and len(args) == 2:
        a, b = args
        if a == "#f":
            return b
        if b == "#f":
            return a
        if a == "#t" or b == "#t":
            return "#t"

    if h == "if" and len(args) == 3:
        c, a, b = args
        if c == "#t":
            return a
        if c == "#f":
            return b
        if _canonical_key(a) == _canonical_key(b):
            return a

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
    body = [_fold_expr(s, out) for s in prog.body] if fold_constants else copy.deepcopy(prog.body)

    if dedup_bindings:
        seen_expr: dict[Any, str] = {}
        rename: dict[str, str] = {}
        new_body: list[Any] = []
        for stmt in body:
            stmt = _rename_expr(stmt, rename) if rename else stmt
            if isinstance(stmt, list) and stmt[:1] == ["define"] and len(stmt) == 3:
                name, rhs = stmt[1], stmt[2]
                # Never deduplicate opaque holes
                is_hole = isinstance(rhs, list) and rhs[:1] == ["?"]
                ck = _canonical_key(rhs)
                if not is_hole and ck in seen_expr:
                    rename[name] = seen_expr[ck]
                    continue
                if not is_hole:
                    seen_expr[ck] = name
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
