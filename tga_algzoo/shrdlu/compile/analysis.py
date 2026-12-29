"""Stage 1: Algebraic AST normalization, hash-consed CSE keys, and general input/group analysis.

Replaces brittle benchmark-shaped AST sniffers with general, semantics-preserving analyses:
- Algebraic simplification (constant folding, dead/identical-branch elimination, arithmetic identities)
- Arbitrary-arity modular additive decomposition (`(% (+ e1 ... ek c) p)` and `(% (- a b) p)`)
- Alias-aware finite-group and domain-quotient detection (arbitrary class count `K >= 2`)
- Continuous-value usage analysis (order-only vs linear regression) for realistic `O(1)` embeddings
- Scope-safe structural CSE keys for zero-duplicate subexpression lowering
"""

from __future__ import annotations

import math
from typing import Any, Callable

from ... import shrdlu
from ...etaoin import asm
from .ir import _as_num, _mentions_var


# --- Algebraic AST Simplification ----------------------------------------------------------------

def simplify_ast_expr(expr: Any) -> Any:
    """Pure, semantics-preserving algebraic simplification of a macro-expanded `shrdlu` v4 expression."""
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if not isinstance(h, str):
        return [simplify_ast_expr(e) for e in expr]

    # Do not rewrite binder heads or honest holes
    if h == "?":
        return expr
    if h == "define" and len(expr) == 3:
        return ["define", expr[1], simplify_ast_expr(expr[2])]
    if h in ("let", "let*") and len(expr) >= 3:
        new_binds = [[b[0], simplify_ast_expr(b[1])] for b in expr[1]]
        new_body = [simplify_ast_expr(e) for e in expr[2:]]
        return [h, new_binds, *new_body]
    if h in ("vec-of", "attend", "attend~") and len(expr) >= 3:
        return [h, expr[1], *(simplify_ast_expr(e) for e in expr[2:])]
    if h == "at" and len(expr) == 3:
        return ["at", expr[1], simplify_ast_expr(expr[2])]

    subs = [simplify_ast_expr(e) for e in expr[1:]]

    # Dead / identical branch elimination: `(if cond a a) -> a`, `(if #t a b) -> a`, `(if #f a b) -> b`
    if h == "if" and len(subs) == 3:
        cond, t_e, f_e = subs
        if cond is True or cond == "#t":
            return t_e
        if cond is False or cond == "#f":
            return f_e
        if t_e == f_e:
            return t_e
        return ["if", cond, t_e, f_e]

    if h == "if~" and len(subs) == 3:
        g_e, t_e, f_e = subs
        cg = _as_num(g_e)
        if cg is not None:
            if cg >= 1.0 - 1e-12:
                return t_e
            if cg <= 1e-12:
                return f_e
        if t_e == f_e:
            return t_e
        return ["if~", g_e, t_e, f_e]

    # Boolean identities
    if h == "not" and len(subs) == 1:
        a = subs[0]
        if a is True or a == "#t":
            return "#f"
        if a is False or a == "#f":
            return "#t"
        if isinstance(a, list) and len(a) == 2 and a[0] == "not":
            return a[1]
        return ["not", a]

    # Arithmetic identities (sound for both scalar and vec streams; never fold across `n`/`out` symbols)
    if h == "+" and len(subs) == 2:
        a, b = subs
        ca, cb = _as_num(a), _as_num(b)
        if ca is not None and cb is not None:
            v = ca + cb
            return int(v) if (isinstance(a, int) and isinstance(b, int)) else v
        if cb == 0.0:
            return a
        if ca == 0.0:
            return b
        return ["+", a, b]

    if h == "-" and len(subs) == 1:
        a = subs[0]
        ca = _as_num(a)
        if ca is not None:
            return -a if isinstance(a, int) else -ca
        if isinstance(a, list) and len(a) == 2 and a[0] == "-":
            return a[1]
        return ["-", a]

    if h == "-" and len(subs) == 2:
        a, b = subs
        ca, cb = _as_num(a), _as_num(b)
        if ca is not None and cb is not None:
            v = ca - cb
            return int(v) if (isinstance(a, int) and isinstance(b, int)) else v
        if cb == 0.0:
            return a
        return ["-", a, b]

    if h == "*" and len(subs) == 2:
        a, b = subs
        ca, cb = _as_num(a), _as_num(b)
        if ca is not None and cb is not None:
            v = ca * cb
            return int(v) if (isinstance(a, int) and isinstance(b, int)) else v
        if cb == 1.0:
            return a
        if ca == 1.0:
            return b
        return ["*", a, b]

    return [h, *subs]


def simplify_program_body(body: list[Any]) -> list[Any]:
    """Simplify every statement in a `shrdlu` program body."""
    return [simplify_ast_expr(stmt) for stmt in body]


# --- Arbitrary-arity modular additive decomposition ----------------------------------------------

def extract_mod_additive_terms(expr: Any, p: int) -> tuple[list[tuple[int, Any]], int]:
    """Decompose an arbitrary additive expression inside `(% expr p)` into
    `(signed_terms, const_offset_mod_p)` where each term is `(+1 | -1, subexpr)`.

    Handles arbitrary arity (`+`, `-`, unary `-`, nested `% ... p`, constant offsets).
    """
    terms: list[tuple[int, Any]] = []
    const_acc = 0

    def _collect(e: Any, sign: int) -> None:
        nonlocal const_acc
        c = _as_num(e)
        if c is not None and float(c).is_integer():
            const_acc += sign * int(round(c))
            return
        if isinstance(e, list) and e:
            h = e[0]
            if h == "+" and len(e) == 3:
                _collect(e[1], sign)
                _collect(e[2], sign)
                return
            if h == "-" and len(e) == 2:
                _collect(e[1], -sign)
                return
            if h == "-" and len(e) == 3:
                _collect(e[1], sign)
                _collect(e[2], -sign)
                return
            if h == "%" and len(e) == 3:
                cp = _as_num(e[2])
                if cp is not None and int(round(cp)) == p:
                    _collect(e[1], sign)
                    return
        terms.append((sign, e))

    _collect(expr, +1)
    return terms, const_acc % p


# --- Alias-aware Domain Quotient Analysis --------------------------------------------------------

def compute_tok_quotient(body: list[Any], V: int) -> list[list[int]] | None:
    """Compute sound equivalence-class partition of `0..V-1` for `in` (alias-aware across `define`/`let`).

    Merges tokens `u, v` only when every occurrence of `in` (or an alias of `in`) in `body`
    produces the exact same value on `u` and `v`. Returns `None` if all `V` tokens may be distinguished.
    """
    sigs: list[list[Any]] = [[] for _ in range(V)]
    full_split = False
    in_aliases: set[str] = {"in"}

    def _is_in(e: Any) -> bool:
        return isinstance(e, str) and e in in_aliases

    def _split_pred(pred_fn: Callable[[int], bool]) -> None:
        for v in range(V):
            sigs[v].append(pred_fn(v))

    def _split_subset(allowed: Callable[[int], bool]) -> None:
        for v in range(V):
            sigs[v].append(v if allowed(v) else -1)

    def _eval_tok_pred(e: Any) -> Callable[[int], bool] | None:
        if not isinstance(e, list) or not e:
            return None
        h = e[0]
        if h == "=" and len(e) == 3:
            if _is_in(e[1]) and _as_num(e[2]) is not None:
                c = int(_as_num(e[2]))
                return lambda v, c=c: v == c
            if _is_in(e[2]) and _as_num(e[1]) is not None:
                c = int(_as_num(e[1]))
                return lambda v, c=c: v == c
        if h == "<" and len(e) == 3:
            if _is_in(e[1]) and _as_num(e[2]) is not None:
                c = float(_as_num(e[2]))
                return lambda v, c=c: v < c
            if _is_in(e[2]) and _as_num(e[1]) is not None:
                c = float(_as_num(e[1]))
                return lambda v, c=c: c < v
        if h == "not" and len(e) == 2:
            sub = _eval_tok_pred(e[1])
            return None if sub is None else (lambda v, sub=sub: not sub(v))
        if h == "and" and len(e) == 3:
            p1, p2 = _eval_tok_pred(e[1]), _eval_tok_pred(e[2])
            if p1 is not None and p2 is not None:
                return lambda v, p1=p1, p2=p2: p1(v) and p2(v)
        return None

    def _walk(e: Any) -> None:
        nonlocal full_split
        if full_split:
            return
        if _is_in(e):
            full_split = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "define" and len(e) == 3:
            if _is_in(e[2]) and isinstance(e[1], str):
                in_aliases.add(e[1])
                return
            _walk(e[2])
            return
        if h in ("let", "let*") and len(e) >= 3:
            added: list[str] = []
            for b in e[1]:
                if _is_in(b[1]) and isinstance(b[0], str):
                    in_aliases.add(b[0])
                    added.append(b[0])
                else:
                    _walk(b[1])
            for sub in e[2:]:
                _walk(sub)
            for name in added:
                in_aliases.discard(name)
            return
        p = _eval_tok_pred(e)
        if p is not None:
            _split_pred(p)
            return
        if h in ("scan-dict", "scan-dict~") and len(e) >= 4:
            _walk(e[1])
            k_e, v_e = e[2], e[3]
            if (
                _is_in(v_e)
                and isinstance(k_e, list)
                and len(k_e) == 4
                and k_e[0] == "if"
                and k_e[3] == "'none"
            ):
                kp = _eval_tok_pred(k_e[1])
                if kp is not None and not any(_mentions_var(k_e[2], a) for a in in_aliases):
                    _split_pred(kp)
                    _split_subset(kp)
                    return
            _walk(k_e)
            _walk(v_e)
            return
        if h == "if" and len(e) == 4 and _is_in(e[2]):
            kp = _eval_tok_pred(e[1])
            if kp is not None:
                _split_pred(kp)
                _split_subset(kp)
                _walk(e[3])
                return
        for sub in e[1:]:
            _walk(sub)

    for stmt in body:
        _walk(stmt)
    if full_split:
        return None
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for v in range(V):
        k = tuple(sigs[v])
        buckets.setdefault(k, []).append(v)
    groups = list(buckets.values())
    return groups if len(groups) < V else None


# --- General Program Input & Algebraic Usage Analysis --------------------------------------------

def analyze_program(prog: shrdlu.Program, vocab: int | None) -> dict[str, Any]:
    """Analyze a simplified v4 AST to choose optimal, general circuit representations:
    - Arbitrary-arity cyclic/Abelian Fourier circle (`tok_fourier_p`) for `(% (+ ... c) p)`
    - Alias-aware finite-group 2D embeddings (`s3-mul`, `d4-mul`)
    - General domain quotient + general `K`-class latch layout (`K >= 2` write classes + ignore class)
    - Binary hypercube / 2D circle / Welch ETF / simplex selection for `in` and `pos`
    - Order-only vs linear continuous-value usage (`val_order_only`) for `O(1)` `val_embed`
    """
    info: dict[str, Any] = {
        "pos_cat": False,
        "pos_scalar": False,
        "pos_needs_nonid_B": False,
        "pos_used_as_val": False,
        "pos_in_score": False,
        "pos_has_lt": False,
        "uses_prev_btga": False,
        "pos_causal_logit_only": False,
        "tok_exact_linear": False,
        "tok_scalar": False,
        "tok_fourier_p": None,
        "tok_group_2d": None,
        "tok_quotient": None,
        "tok_latch_k": None,       # general K >= 2 when quotient is {0},...,{K-1},{K..V-1} and used in latch
        "uses_mod": False,
    }
    body = prog.body

    # Track pure aliases of `in` (from `(define g in)` / `(let ((g in)) ...)`)
    in_aliases: set[str] = {"in"}
    for stmt in body:
        if isinstance(stmt, list) and len(stmt) == 3 and stmt[0] == "define":
            if isinstance(stmt[2], str) and stmt[2] in in_aliases and isinstance(stmt[1], str):
                in_aliases.add(stmt[1])

    # 1. General arbitrary-arity cyclic Fourier analysis:
    #    `in` ONLY flows into `(% <additive expr of in / gather(in) / prev(in) / consts> p)`!
    mod_ps: set[int] = set()
    non_fourier_in = False

    def _walk_fourier(e: Any, in_mod_add: bool = False) -> None:
        nonlocal non_fourier_in
        if isinstance(e, str) and e in in_aliases:
            if not in_mod_add:
                non_fourier_in = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "%" and len(e) == 3 and _as_num(e[2]) is not None:
            p = int(_as_num(e[2]))
            info["uses_mod"] = True
            mod_ps.add(p)
            terms, const_off = extract_mod_additive_terms(e[1], p)
            if len(terms) >= 2 or (len(terms) == 1 and (const_off != 0 or terms[0][0] < 0)):
                for _, term_e in terms:
                    _walk_fourier(term_e, in_mod_add=True)
                return
        if h in ("+", "-") and in_mod_add:
            for sub in e[1:]:
                _walk_fourier(sub, in_mod_add=True)
            return
        if h == "attend" and in_mod_add and len(e) >= 4:
            _walk_fourier(e[2], in_mod_add=False)
            _walk_fourier(e[3], in_mod_add=True)
            if len(e) == 5:
                _walk_fourier(e[4], in_mod_add=True)
            return
        if h == "prev" and in_mod_add and len(e) >= 2:
            _walk_fourier(e[1], in_mod_add=True)
            return
        if h == "at" and len(e) == 3:
            _walk_fourier(e[2], in_mod_add=in_mod_add)
            return
        if h == "define" and len(e) == 3:
            if isinstance(e[2], str) and e[2] in in_aliases:
                return
            _walk_fourier(e[2], in_mod_add=in_mod_add)
            return
        if h in ("let", "let*") and len(e) >= 3:
            for b in e[1]:
                _walk_fourier(b[1], in_mod_add=in_mod_add)
            for sub in e[2:]:
                _walk_fourier(sub, in_mod_add=in_mod_add)
            return
        for sub in e[1:]:
            _walk_fourier(sub, in_mod_add=False)

    for stmt in body:
        _walk_fourier(stmt)
    if (
        vocab is not None
        and not non_fourier_in
        and len(mod_ps) == 1
        and next(iter(mod_ps)) == vocab
        and vocab >= 5
    ):
        info["tok_fourier_p"] = vocab

    # 1b. Alias-aware `tok_group_2d`: is `in` ONLY used as the element of `(scan-group s3-mul/d4-mul ...)`?
    grp_kinds: set[str] = set()
    non_grp_in = False

    def _walk_grp(e: Any) -> None:
        nonlocal non_grp_in
        if isinstance(e, str) and e in in_aliases:
            non_grp_in = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "scan-group" and len(e) >= 3 and e[1] in ("s3-mul", "d4-mul") and isinstance(e[2], str) and e[2] in in_aliases:
            grp_kinds.add(e[1])
            for sub in e[3:]:
                _walk_grp(sub)
            return
        if h == "define" and len(e) == 3:
            if isinstance(e[2], str) and e[2] in in_aliases:
                return
            _walk_grp(e[2])
            return
        if h in ("let", "let*") and len(e) >= 3:
            added: list[str] = []
            for b in e[1]:
                if isinstance(b[1], str) and b[1] in in_aliases and isinstance(b[0], str):
                    in_aliases.add(b[0])
                    added.append(b[0])
                else:
                    _walk_grp(b[1])
            for sub in e[2:]:
                _walk_grp(sub)
            for name in added:
                in_aliases.discard(name)
            return
        for sub in e[1:]:
            _walk_grp(sub)

    for stmt in body:
        _walk_grp(stmt)
    if (
        vocab is not None
        and not non_grp_in
        and len(grp_kinds) == 1
        and ((next(iter(grp_kinds)) == "s3-mul" and vocab == 6) or (next(iter(grp_kinds)) == "d4-mul" and vocab == 8))
    ):
        info["tok_group_2d"] = next(iter(grp_kinds))

    # 1c. `pos_causal_logit_only`: on causal `btga ape`, is `pos` ONLY used in `(* (attend (j) 0 ...) (+ pos 1))`?
    if prog.arch == "btga" and prog.causal and prog.ape:
        saw_pos_len_mul = False
        non_len_pos = False

        def _is_pos_plus_1(x: Any) -> bool:
            return isinstance(x, list) and len(x) == 3 and x[0] == "+" and (
                (x[1] == "pos" and _as_num(x[2]) == 1.0) or (x[2] == "pos" and _as_num(x[1]) == 1.0)
            )

        def _is_uniform_attend(x: Any) -> bool:
            return isinstance(x, list) and len(x) == 4 and x[0] == "attend" and _as_num(x[2]) == 0.0

        def _walk_pos_logit(e: Any) -> None:
            nonlocal saw_pos_len_mul, non_len_pos
            if e == "pos":
                non_len_pos = True
                return
            if not isinstance(e, list) or not e:
                return
            h = e[0]
            if h == "*" and len(e) == 3:
                if _is_pos_plus_1(e[2]) and _is_uniform_attend(e[1]):
                    saw_pos_len_mul = True
                    _walk_pos_logit(e[1])
                    return
                if _is_pos_plus_1(e[1]) and _is_uniform_attend(e[2]):
                    saw_pos_len_mul = True
                    _walk_pos_logit(e[2])
                    return
            if h == "define" and len(e) == 3:
                _walk_pos_logit(e[2])
                return
            for sub in e[1:]:
                _walk_pos_logit(sub)

        for stmt in body:
            _walk_pos_logit(stmt)
        if saw_pos_len_mul and not non_len_pos:
            info["pos_causal_logit_only"] = True

    # 2. Scan `pos` and `in` usage patterns
    def _walk_usage(e: Any, in_score: bool = False) -> None:
        if e == "pos":
            info["pos_cat"] = True
            if in_score:
                info["pos_in_score"] = True
            else:
                info["pos_used_as_val"] = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if not isinstance(h, str):
            for sub in e:
                _walk_usage(sub, in_score)
            return
        if h == "prev":
            if prog.arch == "btga":
                info["pos_cat"] = True
                info["pos_in_score"] = True
                info["pos_needs_nonid_B"] = True
                info["uses_prev_btga"] = True
            for sub in e[1:]:
                _walk_usage(sub, in_score)
            return
        if h == "paired?":
            info["tok_exact_linear"] = True
        if h == "scan-group":
            info["tok_exact_linear"] = True
        if h == "vec-of":
            if _mentions_var(e[2], "in"):
                info["tok_exact_linear"] = True
            _walk_usage(e[2], in_score)
            return
        if h == "ref" and len(e) >= 3:
            # Dynamic indexing of a `vec` (not a `scan-dict`) needs exact linear basis on `in`
            is_dict_ref = isinstance(e[1], list) and e[1][:1] in (["scan-dict"], ["scan-dict~"])
            if (not is_dict_ref) and any(_mentions_var(e[2], a) for a in in_aliases):
                # Check if `e[1]` could be a `define`'d `scan-dict`
                is_named_dict = isinstance(e[1], str) and any(
                    isinstance(st, list) and len(st) == 3 and st[0] == "define" and st[1] == e[1]
                    and isinstance(st[2], list) and st[2][:1] in (["scan-dict"], ["scan-dict~"])
                    for st in body
                )
                if not is_named_dict:
                    info["tok_exact_linear"] = True
        if h in ("let", "let*") and len(e) >= 3:
            added_a: list[str] = []
            for b in e[1]:
                if isinstance(b[1], str) and b[1] in in_aliases and isinstance(b[0], str):
                    in_aliases.add(b[0])
                    added_a.append(b[0])
                else:
                    _walk_usage(b[1], in_score)
            for sub in e[2:]:
                _walk_usage(sub, in_score)
            for name in added_a:
                in_aliases.discard(name)
            return
        if h in ("attend", "attend~"):
            sc_e = e[2]
            if prog.arch == "btga" and prog.ape and prog.bidirectional and prog.n <= 20:
                val_e = e[3]
                if isinstance(val_e, list) and len(val_e) == 2 and val_e[0] == "real":
                    val_e = val_e[1]
                if (
                    h == "attend"
                    and _as_num(sc_e) is not None
                    and isinstance(val_e, list)
                    and len(val_e) == 4
                    and val_e[0] == "if"
                    and isinstance(val_e[1], list)
                    and len(val_e[1]) == 3
                    and val_e[1][0] == "<"
                ):
                    info["pos_cat"] = True
                    info["pos_needs_nonid_B"] = True
            _walk_usage(e[2], in_score=True)
            _walk_usage(e[3], in_score=False)
            if len(e) == 5:
                _walk_usage(e[4], in_score=False)
            return
        if h == "at" and len(e) == 3:
            if in_score and e[2] == "pos":
                info["pos_cat"] = True
                info["pos_in_score"] = True
            else:
                _walk_usage(e[2], in_score=in_score)
            return
        if h == "=" and len(e) == 3 and (e[1] == "'none" or e[2] == "'none"):
            other = e[2] if e[1] == "'none" else e[1]
            if other == "pos" or (isinstance(other, list) and len(other) == 3 and other[0] == "at" and other[2] == "pos"):
                return
        if h in ("=", "<") and in_score:
            if h == "<" and (_mentions_var(e[1], "pos") or _mentions_var(e[2], "pos")):
                info["pos_cat"] = True
                info["pos_needs_nonid_B"] = True
                info["pos_has_lt"] = True
            if h == "=":
                for side in (e[1], e[2]):
                    if isinstance(side, list) and side and side[0] in ("+", "-", "%", "div") and _mentions_var(side, "pos"):
                        info["pos_cat"] = True
                        info["pos_needs_nonid_B"] = True
            for sub in e[1:]:
                _walk_usage(sub, in_score=in_score)
            return
        if h in ("+", "-", "*", "/", "div", "%", "max", "<", "=~", "<~"):
            if h in ("div", "%") and _mentions_var(e[1], "in"):
                info["tok_exact_linear"] = True
            for sub in e[1:]:
                if sub == "pos":
                    if not in_score:
                        info["pos_scalar"] = True
                elif sub == "in":
                    info["tok_scalar"] = True
                    if h in ("div", "%"):
                        info["tok_exact_linear"] = True
                else:
                    _walk_usage(sub, in_score=in_score)
            return
        if h == "=" and not in_score:
            if _mentions_var(e[1], "in") or _mentions_var(e[2], "in"):
                info["tok_exact_linear"] = True
        for sub in e[1:]:
            _walk_usage(sub, in_score=in_score)

    for stmt in body:
        _walk_usage(stmt)

    # 3. General equivalence-class quotient for `in` when `vocab >= 3` and not Fourier
    if vocab is not None and vocab >= 3 and info["tok_fourier_p"] is None:
        quot = compute_tok_quotient(body, vocab)
        if quot is not None and len(quot) < vocab:
            info["tok_quotient"] = quot
            # General K-class latch layout: K singleton classes {0}, ..., {K-1} plus 1 ignore class {K..V-1}!
            # Enables K-1 simplex OV channels + dynamic Block AttnRes readout router for ANY K >= 2!
            if (
                len(quot) >= 3
                and len(quot) - 1 <= 8
                and all(quot[c] == [c] for c in range(len(quot) - 1))
                and quot[-1] == list(range(len(quot) - 1, vocab))
            ):
                info["tok_latch_k"] = len(quot) - 1

    return info


# --- Scope-safe Hash-Consed CSE Keys -------------------------------------------------------------

_NON_CSE_HEADS = frozenset({"define", "?", "scan-dict", "scan-dict~"})


def expr_cse_key(expr: Any, env: dict[str, Any], sints: dict[str, int]) -> Any | None:
    """Build a sound, scope-safe hashable key for a pure expression so identical subexpressions
    within the same variable scope share their compiled `LinearStream` (zero duplicate units/slots).

    Returns `None` for expressions containing binders, holes, or unhashable literals.
    """
    if not isinstance(expr, list) or not expr:
        return None
    h = expr[0]
    if not isinstance(h, str) or h in _NON_CSE_HEADS:
        return None
    # Do not CSE trivial wrappers or forms that introduce new bound names without canonicalization
    if h in ("let", "let*", "vec-of", "attend", "attend~", "at"):
        return None

    def _to_key(e: Any) -> Any | None:
        if isinstance(e, bool):
            return ("bool", e)
        if isinstance(e, int):
            return ("int", e)
        if isinstance(e, float):
            if math.isnan(e):
                return None
            return ("float", e)
        if isinstance(e, str):
            if asm.is_str_lit(e) or shrdlu._is_sym(e) or e in ("#t", "#f", "-inf"):
                return ("lit", e)
            if e in sints:
                return ("sint", e, sints[e])
            if e in env:
                # Key by monotonic `uid` on LinearStream/CompiledDict so memory-address reuse never collides!
                obj = env[e]
                uid = getattr(obj, "uid", None)
                if uid is None:
                    return None
                return ("var", e, uid)
            return ("sym", e)
        if isinstance(e, list) and e:
            eh = e[0]
            if not isinstance(eh, str) or eh in _NON_CSE_HEADS or eh in ("let", "let*", "vec-of", "attend", "attend~", "at"):
                return None
            sub_keys = []
            for sub in e[1:]:
                sk = _to_key(sub)
                if sk is None:
                    return None
                sub_keys.append(sk)
            return (eh, tuple(sub_keys))
        return None

    return _to_key(expr)
