"""shrdlu v4 hygienic macro expansion, static typechecking, and DOF counting."""

from __future__ import annotations

import copy
from typing import Any, Callable

from ..etaoin import asm
from .ast import (
    Program,
    T_BOOL,
    T_REAL,
    Type,
    _CORE_FORMS,
    _is_bool_lit,
    _is_int_val,
    _is_neg_inf,
    _is_num,
    _is_sym,
    t_dict,
    t_int,
    t_vec,
)

# --- Hygienic standard macro expansion -----------------------------------------------------------

def _subst_var(expr: Any, var: str, val: Any) -> Any:
    """Capture-avoiding substitution of `var -> val` for static compile-time `vec-of` unrolling & hygiene."""
    if expr == var:
        return val
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and expr[1][0] == var:
        return [h, [expr[1][0], _subst_var(expr[1][1], var, val)], expr[2]]
    if h in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [var]:
        if len(expr) == 5:
            return [h, expr[1], expr[2], expr[3], _subst_var(expr[4], var, val)]
        return expr
    if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
        new_binds = [
            [b[0], _subst_var(b[1], var, val)] if (isinstance(b, list) and len(b) == 2) else b
            for b in expr[1]
        ]
        if any(isinstance(b, list) and b[:1] == [var] for b in expr[1]):
            return [h, new_binds, *expr[2:]]
        return [h, new_binds, *(_subst_var(e, var, val) for e in expr[2:])]
    if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
        new_binds = []
        shadowed = False
        for b in expr[1]:
            if isinstance(b, list) and len(b) == 2:
                if shadowed:
                    new_binds.append(b)
                else:
                    new_binds.append([b[0], _subst_var(b[1], var, val)])
                    if b[0] == var:
                        shadowed = True
            else:
                new_binds.append(b)
        if shadowed:
            return [h, new_binds, *expr[2:]]
        return [h, new_binds, *(_subst_var(e, var, val) for e in expr[2:])]
    return [_subst_var(e, var, val) for e in expr]


_MISSING = object()


def _is_atomic(expr: Any) -> bool:
    """True when `expr` is a bare symbol or scalar literal (O(1) to re-evaluate)."""
    return not isinstance(expr, list)


def _is_lit_vec(expr: Any) -> bool:
    """True when `expr` is `(vec a0 a1 ...)` with atomic elements (required inline by `compile/`)."""
    return isinstance(expr, list) and len(expr) >= 1 and expr[0] == "vec" and all(not isinstance(e, list) for e in expr[1:])


def _is_cheap_ref(expr: Any) -> bool:
    """True when `expr` is atomic or `(ref sym atom)` (O(1) gather; preserves `compile/` `bin` matching)."""
    return _is_atomic(expr) or (
        isinstance(expr, list) and len(expr) == 3 and expr[0] == "ref" and isinstance(expr[1], str) and _is_atomic(expr[2])
    )


class _MacroExpander:
    """Hygienic v4 macro expander (zero `lambda`, fresh binders for nested `attend`/`vec-of`)."""

    def __init__(self, prog: Program) -> None:
        self.prog = prog
        self._counter = 0
        self._in_attend_score = 0
        self._shadowed: dict[str, int] = {}
        self._pos_sym: str = "pos"
        self._n_sym: str = "n"
        self._out_sym: str = "out"
        self._has_out_builtin: bool = (
            prog.out is not None or prog.vocab is not None or prog.tokenizer is not None
        )

    def _enter_bind(self, name: str) -> None:
        self._shadowed[name] = self._shadowed.get(name, 0) + 1

    def _exit_bind(self, name: str) -> None:
        c = self._shadowed.get(name, 0) - 1
        if c <= 0:
            self._shadowed.pop(name, None)
        else:
            self._shadowed[name] = c

    def _fresh(self, prefix: str) -> str:
        self._counter += 1
        return f"_{prefix}{self._counter}"

    def _wrap_let(self, binds: list[Any], body: Any) -> Any:
        return body if not binds else ["let", binds, body]

    def _expand_score(self, expr: Any) -> Any:
        self._in_attend_score += 1
        try:
            return self.expand(expr)
        finally:
            self._in_attend_score -= 1

    def _cur_pos(self) -> Any:
        if self.prog.ape:
            return self._pos_sym
        if self.prog.arch == "btga":
            raise SyntaxError("(cur-pos) is illegal on NoPE btga (requires `ape`)")
        return ["-", ["scan", 1, 1], 1]

    def _cur_len(self) -> Any:
        if self.prog.bidirectional:
            return self._n_sym
        return ["+", self._cur_pos(), 1]

    def _is_cur_pos_expr(self, expr: Any) -> bool:
        if self.prog.ape:
            if expr == "pos" and "pos" not in self._shadowed:
                return True
            if self._pos_sym != "pos" and expr == self._pos_sym:
                return True
        if isinstance(expr, list) and expr == ["cur-pos"]:
            return True
        if not self.prog.ape and expr == ["-", ["scan", 1, 1], 1]:
            return True
        return False

    def _as_static_int(self, expr: Any, what: str) -> int:
        if _is_int_val(expr):
            return int(expr)
        if expr == "n" and "n" not in self._shadowed:
            return int(self.prog.n)
        if self._n_sym != "n" and expr == self._n_sym:
            return int(self.prog.n)
        if expr == "out" and "out" not in self._shadowed and self.prog.out is not None:
            return int(self.prog.out)
        if self._out_sym != "out" and expr == self._out_sym and self.prog.out is not None:
            return int(self.prog.out)
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                return self._as_static_int(expr[1], what) + self._as_static_int(expr[2], what)
            if h == "-" and len(expr) == 3:
                return self._as_static_int(expr[1], what) - self._as_static_int(expr[2], what)
            if h == "div" and len(expr) == 3:
                return self._as_static_int(expr[1], what) // self._as_static_int(expr[2], what)
        raise SyntaxError(f"{what} must be a compile-time integer, got {expr!r}")

    def _needs_hygienic_rename(self, name: str) -> bool:
        return (
            (self.prog.ape and name == "pos")
            or name == "n"
            or (self._has_out_builtin and name == "out")
        )

    def expand_body(self, body: list[Any]) -> list[Any]:
        out: list[Any] = []
        if self.prog.ape and any(isinstance(s, list) and len(s) == 3 and s[0] == "define" and s[1] == "pos" for s in body):
            alias = self._fresh("pos_orig")
            out.append(["define", alias, "pos"])
            self._pos_sym = alias
        if any(isinstance(s, list) and len(s) == 3 and s[0] == "define" and s[1] == "n" for s in body):
            alias = self._fresh("n_orig")
            out.append(["define", alias, "n"])
            self._n_sym = alias
        if self._has_out_builtin and any(
            isinstance(s, list) and len(s) == 3 and s[0] == "define" and s[1] == "out" for s in body
        ):
            alias = self._fresh("out_orig")
            out.append(["define", alias, "out"])
            self._out_sym = alias
        for e in body:
            out.append(self.expand(e))
            if isinstance(e, list) and len(e) == 3 and e[0] == "define" and isinstance(e[1], str):
                self._enter_bind(e[1])
        return out

    def expand(self, expr: Any) -> Any:
        if not isinstance(expr, list) or not expr:
            return expr
        head = expr[0]
        if not isinstance(head, str):
            return [self.expand(e) for e in expr]

        # Special forms that introduce bindings or literal clauses
        if head == "define":
            if len(expr) != 3 or not isinstance(expr[1], str):
                raise SyntaxError(f"malformed define: {expr!r}")
            return ["define", expr[1], self.expand(expr[2])]

        if head in ("let", "let*"):
            if len(expr) < 3 or not isinstance(expr[1], list):
                raise SyntaxError(f"malformed {head}: {expr!r}")
            binds = []
            entered: list[str] = []
            body_exprs = list(expr[2:])
            try:
                if head == "let":
                    renames: list[tuple[str, str]] = []
                    for b in expr[1]:
                        if not isinstance(b, list) or len(b) != 2 or not isinstance(b[0], str):
                            raise SyntaxError(f"malformed {head} binding: {b!r}")
                        nm = b[0]
                        exp_rhs = self.expand(b[1])
                        if self._needs_hygienic_rename(nm):
                            fresh_p = self._fresh(nm)
                            binds.append([fresh_p, exp_rhs])
                            renames.append((nm, fresh_p))
                        else:
                            binds.append([nm, exp_rhs])
                    for old_nm, new_nm in renames:
                        body_exprs = [_subst_var(be, old_nm, new_nm) for be in body_exprs]
                    for b in binds:
                        self._enter_bind(b[0])
                        entered.append(b[0])
                else:
                    rem_binds = list(expr[1])
                    for idx_b, b in enumerate(rem_binds):
                        if not isinstance(b, list) or len(b) != 2 or not isinstance(b[0], str):
                            raise SyntaxError(f"malformed {head} binding: {b!r}")
                        nm = b[0]
                        exp_rhs = self.expand(b[1])
                        if self._needs_hygienic_rename(nm):
                            fresh_p = self._fresh(nm)
                            binds.append([fresh_p, exp_rhs])
                            for j_b in range(idx_b + 1, len(rem_binds)):
                                if isinstance(rem_binds[j_b], list) and len(rem_binds[j_b]) == 2:
                                    rem_binds[j_b] = [rem_binds[j_b][0], _subst_var(rem_binds[j_b][1], nm, fresh_p)]
                                    if rem_binds[j_b][0] == nm:
                                        break
                            else:
                                body_exprs = [_subst_var(be, nm, fresh_p) for be in body_exprs]
                            self._enter_bind(fresh_p)
                            entered.append(fresh_p)
                        else:
                            binds.append([nm, exp_rhs])
                            self._enter_bind(nm)
                            entered.append(nm)
                return [head, binds, *(self.expand(b) for b in body_exprs)]
            finally:
                for nm in reversed(entered):
                    self._exit_bind(nm)

        if head == "?":
            return copy.deepcopy(expr)

        if head == "vec-of":
            if len(expr) != 3 or not isinstance(expr[1], list) or len(expr[1]) != 2:
                raise SyntaxError(f"expected (vec-of (i C) body), got {expr!r}")
            var, bound = expr[1]
            exp_bound = self.expand(bound)
            body_e = expr[2]
            eff_var = var
            if self._needs_hygienic_rename(var):
                eff_var = self._fresh(var)
                body_e = _subst_var(body_e, var, eff_var)
            self._enter_bind(eff_var)
            try:
                return ["vec-of", [eff_var, exp_bound], self.expand(body_e)]
            except SyntaxError:
                # If `body` uses `var` as a compile-time integer parameter (e.g. `ptr-hop`), unroll small static `vec-of`!
                C = self._as_static_int(exp_bound, "vec-of bound")
                if C > 64:
                    raise
                return ["vec", *(self.expand(_subst_var(body_e, eff_var, ci)) for ci in range(C))]
            finally:
                self._exit_bind(eff_var)

        if head in ("attend", "attend~"):
            if len(expr) not in (4, 5) or not isinstance(expr[1], list) or len(expr[1]) != 1:
                raise SyntaxError(f"expected ({head} (j) score val [default]), got {expr!r}")
            jvar = expr[1][0]
            self._enter_bind(jvar)
            try:
                sc_e = self._expand_score(expr[2])
                vl_e = self.expand(expr[3])
            finally:
                self._exit_bind(jvar)
            out = [head, [jvar], sc_e, vl_e]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "at":
            if len(expr) != 3 or not isinstance(expr[1], str):
                raise SyntaxError(f"expected (at j expr), got {expr!r}")
            return ["at", expr[1], self.expand(expr[2])]

        # Iteratively peel right-nested `if` chains (e.g. depth-1200 `if` ladders)
        if head == "if" and len(expr) == 4 and isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
            clauses_if: list[tuple[Any, Any]] = []
            cur_if: Any = expr
            while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                clauses_if.append((self.expand(cur_if[1]), self.expand(cur_if[2])))
                cur_if = cur_if[3]
            res_if = self.expand(cur_if)
            for c_e, t_e in reversed(clauses_if):
                res_if = ["if", c_e, t_e, res_if]
            return res_if

        # Branching macros: cond & case
        if head == "cond":
            if len(expr) < 2:
                raise SyntaxError(f"malformed cond: {expr!r}")
            clauses = expr[1:]
            last = clauses[-1]
            if not (isinstance(last, list) and len(last) == 2 and last[0] == "else"):
                raise SyntaxError("cond requires a final (else expr) clause")
            res = self.expand(last[1])
            for cl in reversed(clauses[:-1]):
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed cond clause: {cl!r}")
                res = ["if", self.expand(cl[0]), self.expand(cl[1]), res]
            return res

        if head == "case":
            if len(expr) < 3:
                raise SyntaxError(f"malformed case: {expr!r}")
            val_e = self.expand(expr[1])
            clauses = expr[2:]
            last = clauses[-1]
            if not (isinstance(last, list) and len(last) == 2 and last[0] == "else"):
                raise SyntaxError("case requires a final (else expr) clause")
            vname = self._fresh("cv")
            res = self.expand(last[1])
            for cl in reversed(clauses[:-1]):
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed case clause: {cl!r}")
                pat, body = cl[0], self.expand(cl[1])
                if isinstance(pat, list) and pat[:1] == ["vec"]:
                    cond_e = self.expand(["in?", vname, pat])
                else:
                    cond_e = ["=", vname, self.expand(pat)]
                res = ["if", cond_e, body, res]
            return ["let", [[vname, val_e]], res]

        # Thread-first pipe
        if head == "->":
            if len(expr) < 2:
                raise SyntaxError(f"malformed ->: {expr!r}")
            acc = expr[1]
            steps = expr[2:]
            # Balance maximal contiguous `(+ term)` runs into O(log K)-depth trees so large LM
            # programs with trailing steps (e.g. `(-> t0 (+ t1) ... (+ t1200) (argmax))`) stay shallow.
            i = 0
            n_steps = len(steps)
            while i < n_steps:
                step = steps[i]
                if isinstance(step, list) and len(step) == 2 and step[0] == "+":
                    j = i
                    while j < n_steps and isinstance(steps[j], list) and len(steps[j]) == 2 and steps[j][0] == "+":
                        j += 1
                    if j - i > 32:
                        terms: list[Any] = [acc, *(steps[k][1] for k in range(i, j))]
                        while len(terms) > 1:
                            nxt: list[Any] = []
                            for m in range(0, len(terms), 2):
                                if m + 1 < len(terms):
                                    nxt.append(["+", terms[m], terms[m + 1]])
                                else:
                                    nxt.append(terms[m])
                            terms = nxt
                        acc = terms[0]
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
            return self.expand(acc)

        # Iteratively flatten & balance deep binary `+` chains (e.g. left-nested 1200-term sums)
        if head == "+" and len(expr) == 3:
            c1, c2 = expr[1], expr[2]
            if (isinstance(c1, list) and len(c1) == 3 and c1[0] == "+") or (
                isinstance(c2, list) and len(c2) == 3 and c2[0] == "+"
            ):
                add_terms: list[Any] = []
                stack: list[Any] = [c2, c1]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, list) and len(cur) == 3 and cur[0] == "+":
                        stack.append(cur[2])
                        stack.append(cur[1])
                    else:
                        add_terms.append(cur)
                exp_terms = [self.expand(t) for t in add_terms]
                if len(exp_terms) > 32:
                    while len(exp_terms) > 1:
                        nxt_t: list[Any] = []
                        for m in range(0, len(exp_terms), 2):
                            if m + 1 < len(exp_terms):
                                nxt_t.append(["+", exp_terms[m], exp_terms[m + 1]])
                            else:
                                nxt_t.append(exp_terms[m])
                        exp_terms = nxt_t
                    return exp_terms[0]
                acc_e = exp_terms[0]
                for t in exp_terms[1:]:
                    acc_e = ["+", acc_e, t]
                return acc_e

        # Derived comparisons, logic & extrema
        if head == "none?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (none? x), got {expr!r}")
            return ["=", self.expand(expr[1]), "'none"]

        if head == "<>":
            if len(expr) != 3:
                raise SyntaxError(f"expected (<> a b), got {expr!r}")
            return ["not", ["=", self.expand(expr[1]), self.expand(expr[2])]]

        if head == ">":
            if len(expr) != 3:
                raise SyntaxError(f"expected (> a b), got {expr!r}")
            return ["<", self.expand(expr[2]), self.expand(expr[1])]

        if head == "<=":
            if len(expr) != 3:
                raise SyntaxError(f"expected (<= a b), got {expr!r}")
            a, b = self.expand(expr[1]), self.expand(expr[2])
            binds: list[Any] = []
            if self._in_attend_score == 0:
                if not _is_cheap_ref(a):
                    av = self._fresh("a")
                    binds.append([av, a])
                    a = av
                if not _is_cheap_ref(b):
                    bv = self._fresh("b")
                    binds.append([bv, b])
                    b = bv
            core = ["and", ["vec", ["not", ["=", a, "'none"]], ["not", ["=", b, "'none"]], ["not", ["<", b, a]]]]
            return self._wrap_let(binds, core)

        if head == ">=":
            if len(expr) != 3:
                raise SyntaxError(f"expected (>= a b), got {expr!r}")
            a, b = self.expand(expr[1]), self.expand(expr[2])
            binds = []
            if self._in_attend_score == 0:
                if not _is_cheap_ref(a):
                    av = self._fresh("a")
                    binds.append([av, a])
                    a = av
                if not _is_cheap_ref(b):
                    bv = self._fresh("b")
                    binds.append([bv, b])
                    b = bv
            core = ["and", ["vec", ["not", ["=", a, "'none"]], ["not", ["=", b, "'none"]], ["not", ["<", a, b]]]]
            return self._wrap_let(binds, core)

        if head == "and" and len(expr) == 3:
            c1, c2 = expr[1], expr[2]
            if (isinstance(c1, list) and len(c1) == 3 and c1[0] == "and") or (
                isinstance(c2, list) and len(c2) == 3 and c2[0] == "and"
            ):
                and_terms: list[Any] = []
                stack_and: list[Any] = [c2, c1]
                while stack_and:
                    cur_a = stack_and.pop()
                    if isinstance(cur_a, list) and len(cur_a) == 3 and cur_a[0] == "and":
                        stack_and.append(cur_a[2])
                        stack_and.append(cur_a[1])
                    else:
                        and_terms.append(cur_a)
                exp_and = [self.expand(t) for t in and_terms]
                if len(exp_and) > 32:
                    while len(exp_and) > 1:
                        nxt_a: list[Any] = []
                        for m in range(0, len(exp_and), 2):
                            if m + 1 < len(exp_and):
                                nxt_a.append(["and", exp_and[m], exp_and[m + 1]])
                            else:
                                nxt_a.append(exp_and[m])
                        exp_and = nxt_a
                    return exp_and[0]
                acc_a = exp_and[0]
                for t in exp_and[1:]:
                    acc_a = ["and", acc_a, t]
                return acc_a
            return ["and", self.expand(c1), self.expand(c2)]

        if head == "or":
            if len(expr) == 3:
                c1, c2 = expr[1], expr[2]
                if (isinstance(c1, list) and len(c1) == 3 and c1[0] == "or") or (
                    isinstance(c2, list) and len(c2) == 3 and c2[0] == "or"
                ):
                    or_terms: list[Any] = []
                    stack_or: list[Any] = [c2, c1]
                    while stack_or:
                        cur_o = stack_or.pop()
                        if isinstance(cur_o, list) and len(cur_o) == 3 and cur_o[0] == "or":
                            stack_or.append(cur_o[2])
                            stack_or.append(cur_o[1])
                        else:
                            or_terms.append(cur_o)
                    exp_or = [self.expand(t) for t in or_terms]
                    if len(exp_or) > 32:
                        while len(exp_or) > 1:
                            nxt_o: list[Any] = []
                            for m in range(0, len(exp_or), 2):
                                if m + 1 < len(exp_or):
                                    nxt_o.append(["not", ["and", ["not", exp_or[m]], ["not", exp_or[m + 1]]]])
                                else:
                                    nxt_o.append(exp_or[m])
                            exp_or = nxt_o
                        return exp_or[0]
                    acc_o = exp_or[0]
                    for t in exp_or[1:]:
                        acc_o = ["not", ["and", ["not", acc_o], ["not", t]]]
                    return acc_o
                return ["not", ["and", ["not", self.expand(c1)], ["not", self.expand(c2)]]]
            if len(expr) == 2:
                v = self.expand(expr[1])
                iv = self._fresh("i")
                if isinstance(v, str) or self._in_attend_score > 0:
                    return ["not", ["and", ["vec-of", [iv, ["len", v]], ["not", ["ref", v, iv]]]]]
                vv = self._fresh("v")
                return ["let", [[vv, v]], ["not", ["and", ["vec-of", [iv, ["len", vv]], ["not", ["ref", vv, iv]]]]]]
            raise SyntaxError(f"expected (or a b) or (or v), got {expr!r}")

        if head == "min":
            if len(expr) == 3:
                return ["-", ["max", ["-", self.expand(expr[1])], ["-", self.expand(expr[2])]]]
            if len(expr) == 2:
                return ["-", ["max", ["-", self.expand(expr[1])]]]
            raise SyntaxError(f"expected (min a b) or (min v), got {expr!r}")

        if head == "abs":
            if len(expr) != 2:
                raise SyntaxError(f"expected (abs x), got {expr!r}")
            x = self.expand(expr[1])
            if self._in_attend_score == 0 and not _is_atomic(x):
                xv = self._fresh("x")
                return ["let", [[xv, x]], ["max", xv, ["-", xv]]]
            return ["max", x, ["-", x]]

        if head == "argmin":
            if len(expr) != 2:
                raise SyntaxError(f"expected (argmin v), got {expr!r}")
            return ["argmax", ["-", self.expand(expr[1])]]

        # Vector helpers
        if head == "cumsum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (cumsum v), got {expr!r}")
            v = self.expand(expr[1])
            iv = self._fresh("i")
            kv = self._fresh("k")
            if isinstance(v, str) or self._in_attend_score > 0:
                return ["vec-of", [iv, ["len", v]], ["+", ["vec-of", [kv, ["+", iv, 1]], ["ref", v, kv]]]]
            vv = self._fresh("v")
            return ["let", [[vv, v]], ["vec-of", [iv, ["len", vv]], ["+", ["vec-of", [kv, ["+", iv, 1]], ["ref", vv, kv]]]]]

        if head == "dot":
            if len(expr) != 3:
                raise SyntaxError(f"expected (dot u v), got {expr!r}")
            return ["+", ["*", self.expand(expr[1]), self.expand(expr[2])]]

        if head == "one-hot":
            if len(expr) not in (2, 3):
                raise SyntaxError(f"expected (one-hot tok [C]), got {expr!r}")
            tok = self.expand(expr[1])
            C = self.expand(expr[2]) if len(expr) == 3 else self._out_sym
            cv = self._fresh("c")
            return ["vec-of", [cv, C], ["real", ["if", ["=", cv, tok], 1, 0]]]

        if head == "bin":
            if len(expr) != 3:
                raise SyntaxError(f"expected (bin x cutpoints), got {expr!r}")
            x = self.expand(expr[1])
            cs = self.expand(expr[2])
            binds = []
            xr, csr = x, cs
            if self._in_attend_score == 0:
                if not _is_atomic(x):
                    xv = self._fresh("x")
                    binds.append([xv, x])
                    xr = xv
                if not _is_atomic(cs):
                    csv = self._fresh("cs")
                    binds.append([csv, cs])
                    csr = csv
            mv = self._fresh("m")
            ge = [
                "and",
                ["vec", ["not", ["=", xr, "'none"]], ["not", ["=", ["ref", csr, mv], "'none"]], ["not", ["<", xr, ["ref", csr, mv]]]],
            ]
            core = ["+", ["vec-of", [mv, ["len", csr]], ["if", ge, 1, 0]]]
            return self._wrap_let(binds, core)

        if head == "in?":
            if len(expr) != 3:
                raise SyntaxError(f"expected (in? x vals), got {expr!r}")
            x = self.expand(expr[1])
            vals = self.expand(expr[2])
            iv1 = self._fresh("i")
            iv2 = self._fresh("i")
            if _is_lit_vec(vals):
                # Keep literal `(vec ...)` inline in the exact shape matched by `compile/` (`vote`, `case`, `in?`),
                # while `let`-binding non-atomic `x` and letting `eval.py` execute in O(B*T*K) directly.
                binds = []
                xr = x
                if self._in_attend_score == 0 and not _is_atomic(x):
                    xv = self._fresh("x")
                    binds.append([xv, x])
                    xr = xv
                arr = ["vec-of", [iv1, ["len", vals]], ["=", xr, ["ref", vals, iv1]]]
                core = ["not", ["and", ["vec-of", [iv2, ["len", arr]], ["not", ["ref", arr, iv2]]]]]
                return self._wrap_let(binds, core)
            binds = []
            xr, vr = x, vals
            if self._in_attend_score == 0:
                if not _is_atomic(x):
                    xv = self._fresh("x")
                    binds.append([xv, x])
                    xr = xv
                if not _is_atomic(vals):
                    vv = self._fresh("vs")
                    binds.append([vv, vals])
                    vr = vv
            arr = ["vec-of", [iv1, ["len", vr]], ["=", xr, ["ref", vr, iv1]]]
            if self._in_attend_score == 0:
                mv = self._fresh("m")
                core = ["let", [[mv, arr]], ["not", ["and", ["vec-of", [iv2, ["len", mv]], ["not", ["ref", mv, iv2]]]]]]
            else:
                core = ["not", ["and", ["vec-of", [iv2, ["len", arr]], ["not", ["ref", arr, iv2]]]]]
            return self._wrap_let(binds, core)

        if head == "between?":
            if len(expr) != 4:
                raise SyntaxError(f"expected (between? lo x hi), got {expr!r}")
            lo, x, hi = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            binds = []
            xr = x
            if self._in_attend_score == 0 and not _is_atomic(x):
                xv = self._fresh("x")
                binds.append([xv, x])
                xr = xv

            def _le_exp(u: Any, v: Any) -> Any:
                b2: list[Any] = []
                ur, vr = u, v
                if self._in_attend_score == 0:
                    if not _is_cheap_ref(u):
                        uv = self._fresh("a")
                        b2.append([uv, u])
                        ur = uv
                    if not _is_cheap_ref(v):
                        vv = self._fresh("b")
                        b2.append([vv, v])
                        vr = vv
                c2 = ["and", ["vec", ["not", ["=", ur, "'none"]], ["not", ["=", vr, "'none"]], ["not", ["<", vr, ur]]]]
                return self._wrap_let(b2, c2)

            return self._wrap_let(binds, ["and", _le_exp(lo, xr), _le_exp(xr, hi)])

        # Position & local windows
        if head == "cur-pos":
            if len(expr) != 1:
                raise SyntaxError(f"expected (cur-pos), got {expr!r}")
            return self._cur_pos()

        if head == "cur-len":
            if len(expr) != 1:
                raise SyntaxError(f"expected (cur-len), got {expr!r}")
            return self._cur_len()

        if head == "window":
            if len(expr) != 3:
                raise SyntaxError(f"expected (window k x), got {expr!r}")
            k = self._as_static_int(expr[1], "window k")
            x = self.expand(expr[2])
            iv = self._fresh("i")
            return ["vec-of", [iv, k], ["prev", x, iv]]

        if head == "ngram?":
            if len(expr) != 3:
                raise SyntaxError(f"expected (ngram? pat x), got {expr!r}")
            pat = self.expand(expr[1])
            x = self.expand(expr[2])
            binds = []
            pr, xr = pat, x
            if self._in_attend_score == 0:
                if not _is_atomic(pat) and not _is_lit_vec(pat):
                    pv = self._fresh("pat")
                    binds.append([pv, pat])
                    pr = pv
                if not _is_atomic(x):
                    xv = self._fresh("x")
                    binds.append([xv, x])
                    xr = xv
            iv = self._fresh("i")
            core = [
                "and",
                ["vec-of", [iv, ["len", pr]], ["=", ["prev", xr, ["-", ["-", ["len", pr], 1], iv]], ["ref", pr, iv]]],
            ]
            return self._wrap_let(binds, core)

        # Running state & associative dict
        if head == "prefix-sum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-sum x), got {expr!r}")
            return ["scan", 1, self.expand(expr[1])]

        if head == "prefix-count":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-count pred), got {expr!r}")
            return ["scan", 1, ["if", self.expand(expr[1]), 1, 0]]

        if head == "prefix-any?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-any? pred), got {expr!r}")
            return ["<", 0, ["scan", 1, ["if", self.expand(expr[1]), 1, 0]]]

        if head == "prefix-parity":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-parity pred), got {expr!r}")
            return ["<", 0, ["scan", ["if", self.expand(expr[1]), -1, 1], 0, -1]]

        if head == "step-index":
            if len(expr) != 1:
                raise SyntaxError(f"expected (step-index), got {expr!r}")
            return ["-", ["scan", 1, 1], 1]

        if head == "since":
            if len(expr) != 2:
                raise SyntaxError(f"expected (since reset?), got {expr!r}")
            r = self.expand(expr[1])
            if not _is_atomic(r):
                rv = self._fresh("r")
                return ["let", [[rv, r]], ["scan", ["if", rv, 0, 1], ["if", rv, 0, 1]]]
            return ["scan", ["if", r, 0, 1], ["if", r, 0, 1]]

        if head == "latch":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (latch write? val [init]), got {expr!r}")
            w = self.expand(expr[1])
            v = self.expand(expr[2])
            d = ["scan-dict", 1, ["if", w, 0, "'none"], v]
            if len(expr) == 4:
                return ["ref", d, 0, self.expand(expr[3])]
            return ["ref", d, 0]

        if head == "latch~":
            if len(expr) != 3:
                raise SyntaxError(f"expected (latch~ gate val), got {expr!r}")
            g = self.expand(expr[1])
            v = self.expand(expr[2])
            if not _is_atomic(g):
                gv = self._fresh("g")
                return ["let", [[gv, g]], ["scan~", ["-", 1.0, gv], ["*", gv, v]]]
            return ["scan~", ["-", 1.0, g], ["*", g, v]]

        if head == "ema":
            if len(expr) != 3:
                raise SyntaxError(f"expected (ema decay val), got {expr!r}")
            d = self.expand(expr[1])
            v = self.expand(expr[2])
            if not _is_atomic(d):
                dv = self._fresh("d")
                return ["let", [[dv, d]], ["scan~", dv, ["*", ["-", 1.0, dv], v]]]
            return ["scan~", d, ["*", ["-", 1.0, d], v]]

        if head == "dict-lookup":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (dict-lookup k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            out = ["ref", ["scan-dict", 1, k, v], q]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        # Attention, search, pointers & histograms
        if head == "mean":
            if len(expr) != 2:
                raise SyntaxError(f"expected (mean x), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], 0, ["real", ["at", jv, self.expand(expr[1])]]]

        if head == "sum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (sum x), got {expr!r}")
            return ["*", self.expand(["mean", expr[1]]), self._cur_len()]

        if head == "frac":
            if len(expr) != 2:
                raise SyntaxError(f"expected (frac pred), got {expr!r}")
            return self.expand(["mean", ["if", expr[1], 1.0, 0.0]])

        if head == "count":
            if len(expr) != 2:
                raise SyntaxError(f"expected (count pred), got {expr!r}")
            return ["int", ["*", self.expand(["frac", expr[1]]), self._cur_len()]]

        if head == "exists?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (exists? pred), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], ["if", ["at", jv, self.expand(expr[1])], 0, float("-inf")], "#t", "#f"]

        if head == "gather":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (gather arr idx [def]), got {expr!r}")
            arr = self.expand(expr[1])
            idx = self.expand(expr[2])
            if len(expr) == 3 and self._is_cur_pos_expr(idx):
                return arr
            jv = self._fresh("j")
            out = ["attend", [jv], ["if", ["=", idx, ["at", jv, self._cur_pos()]], 0, float("-inf")], ["at", jv, arr]]
            if len(expr) == 4:
                out.append(self.expand(expr[3]))
            return out

        if head == "lookup":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (lookup k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            jv = self._fresh("j")
            out = ["attend", [jv], ["if", ["=", q, ["at", jv, k]], 0, float("-inf")], ["at", jv, v]]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "lookup-last":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (lookup-last k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            jv = self._fresh("j")
            out = [
                "attend",
                [jv],
                ["if", ["=", q, ["at", jv, k]], ["at", jv, self._cur_pos()], float("-inf")],
                ["at", jv, v],
            ]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "argmax-of":
            if len(expr) != 3:
                raise SyntaxError(f"expected (argmax-of score val), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], ["at", jv, self._expand_score(expr[1])], ["at", jv, self.expand(expr[2])]]

        if head == "max-of":
            if len(expr) != 2:
                raise SyntaxError(f"expected (max-of x), got {expr!r}")
            return self.expand(["argmax-of", expr[1], expr[1]])

        if head == "rank":
            if len(expr) != 2:
                raise SyntaxError(f"expected (rank x), got {expr!r}")
            x = self.expand(expr[1])
            jv = self._fresh("j")
            return ["int", ["*", ["attend", [jv], 0, ["real", ["if", ["<", ["at", jv, x], x], 1, 0]]], self._cur_len()]]

        if head == "kth-largest":
            if len(expr) != 3:
                raise SyntaxError(f"expected (kth-largest k x), got {expr!r}")
            if not self.prog.bidirectional:
                raise SyntaxError("(kth-largest k x) requires `bidirectional`")
            k = self.expand(expr[1])
            x = self.expand(expr[2])
            rk = self.expand(["rank", ["-", x]])
            jv = self._fresh("j")
            return [
                "attend",
                [jv],
                ["if", ["=", ["at", jv, rk], ["-", k, 1]], 0, float("-inf")],
                ["at", jv, self._cur_pos()],
            ]

        if head == "prev-same":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (prev-same s val [def]), got {expr!r}")
            s, val = self.expand(expr[1]), self.expand(expr[2])
            cp = self._cur_pos()
            jv = self._fresh("j")
            cond = ["and", ["<", ["at", jv, cp], cp], ["=", s, ["at", jv, s]]]
            out = ["attend", [jv], ["if", cond, ["at", jv, cp], float("-inf")], ["at", jv, val]]
            if len(expr) == 4:
                out.append(self.expand(expr[3]))
            return out

        if head == "window-argmax":
            if len(expr) != 3:
                raise SyntaxError(f"expected (window-argmax k x), got {expr!r}")
            k, x = self.expand(expr[1]), self.expand(expr[2])
            cp = self._cur_pos()
            jv = self._fresh("j")
            cond = self._expand_score(["between?", ["-", cp, ["-", k, 1]], ["at", jv, cp], cp])
            return ["attend", [jv], ["if", cond, ["at", jv, x], float("-inf")], ["at", jv, cp]]

        if head == "ptr-hop":
            if len(expr) != 4:
                raise SyntaxError(f"expected (ptr-hop k ptr next-ptr), got {expr!r}")
            k = self._as_static_int(expr[1], "ptr-hop k")
            if k < 0:
                raise SyntaxError(f"ptr-hop k must be >= 0, got {k}")
            ptr = self.expand(expr[2])
            nxt = self.expand(expr[3])
            return self._expand_ptr_hop(k, ptr, nxt)

        if head == "hist":
            if len(expr) != 2:
                raise SyntaxError(f"expected (hist s), got {expr!r}")
            s = self.expand(expr[1])
            return self.expand(["mean", ["one-hot", s, ["domain", s]]])

        if head == "count-of":
            if len(expr) != 2:
                raise SyntaxError(f"expected (count-of s), got {expr!r}")
            s = self.expand(expr[1])
            jv = self._fresh("j")
            return ["int", ["*", ["attend", [jv], 0, ["real", ["if", ["=", s, ["at", jv, s]], 1, 0]]], self._cur_len()]]

        if head == "mode":
            if len(expr) != 2:
                raise SyntaxError(f"expected (mode s), got {expr!r}")
            return ["argmax", self.expand(["hist", expr[1]])]

        if head == "cdf":
            if len(expr) != 2:
                raise SyntaxError(f"expected (cdf s), got {expr!r}")
            return self.expand(["cumsum", ["hist", expr[1]]])

        if head == "vote":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (vote cond targets [w]), got {expr!r}")
            cond = self.expand(expr[1])
            targets = self.expand(expr[2])
            w = self.expand(expr[3]) if len(expr) == 4 else 1.0
            cv = self._fresh("c")
            return ["*", ["vec-of", [cv, self._out_sym], ["real", ["if", self.expand(["in?", cv, targets]), 1, 0]]], ["real", ["if", cond, w, 0]]]

        return [head, *(self.expand(a) for a in expr[1:])]

    def _expand_ptr_hop(self, k: int, ptr: Any, nxt: Any) -> Any:
        if k == 0:
            return ptr
        if k == 1:
            return self.expand(["gather", nxt, ptr])
        if k % 2 == 0:
            fn = self._fresh("hop")
            step = self.expand(["gather", nxt, nxt])
            return ["let", [[fn, step]], self._expand_ptr_hop(k // 2, ptr, fn)]
        return self._expand_ptr_hop(k - 1, self.expand(["gather", nxt, ptr]), nxt)


def expand_macros(prog: Program) -> Program:
    """Return a copy of `prog` with all standard v4 macros expanded into core forms."""
    exp = _MacroExpander(prog)
    new_body = exp.expand_body(prog.body)
    return Program(
        arch=prog.arch,
        n=prog.n,
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        body=new_body,
        bidirectional=prog.bidirectional,
        ape=prog.ape,
        out_kind=prog.out_kind,
        out_labels=prog.out_labels,
        blocks=prog.blocks,
        tokenizer=prog.tokenizer,
        macros=dict(prog.macros) if prog.macros else {},
    )


# --- Static typechecker & architecture legality validator ----------------------------------------


def _eval_pure_const_int(expr: Any, const_sints: dict[str, int]) -> int | None:
    """Evaluate a pure compile-time integer constant without consulting `n`, `out`, loop vars, or type-peeking."""
    if _is_int_val(expr):
        return int(expr)
    if isinstance(expr, str):
        return const_sints.get(expr)
    if isinstance(expr, list) and expr:
        h = expr[0]
        if h == "+" and len(expr) == 3:
            total = 0
            stack_add: list[Any] = [expr[2], expr[1]]
            while stack_add:
                cur = stack_add.pop()
                if isinstance(cur, list) and len(cur) == 3 and cur[0] == "+":
                    stack_add.append(cur[2])
                    stack_add.append(cur[1])
                else:
                    v = _eval_pure_const_int(cur, const_sints)
                    if v is None:
                        return None
                    total += v
            return total
        if h == "-" and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None else a - b
        if h == "-" and len(expr) == 2:
            a = _eval_pure_const_int(expr[1], const_sints)
            return None if a is None else -a
        if h == "*" and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None else a * b
        if h in ("div", "//") and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None or b == 0 else a // b
        if h == "%" and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None or b == 0 else a % b
        if h == "min" and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None else min(a, b)
        if h == "max" and len(expr) == 3:
            a = _eval_pure_const_int(expr[1], const_sints)
            if a is None:
                return None
            b = _eval_pure_const_int(expr[2], const_sints)
            return None if b is None else max(a, b)
        if h == "abs" and len(expr) == 2:
            a = _eval_pure_const_int(expr[1], const_sints)
            return None if a is None else abs(a)
        if h == "if" and len(expr) == 4:
            cur_if: Any = expr
            while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                if cur_if[1] == "#t":
                    cur_if = cur_if[2]
                elif cur_if[1] == "#f":
                    cur_if = cur_if[3]
                else:
                    return None
            return _eval_pure_const_int(cur_if, const_sints)
        if h == "len" and len(expr) == 2:
            inner = expr[1]
            if isinstance(inner, list) and inner and inner[0] == "vec":
                return len(inner) - 1
    return None


def _classify_scan_dict_decay(
    expr: Any,
    dt_kind: str,
    static_int_fn: Callable[[Any], int | None],
    var_classes: dict[str, str] | None = None,
) -> str:
    """Classify a `scan-dict` decay expression identically for static checking and runtime eval.

    Returns:
      - ``"unit_nonneg"``: statically guaranteed in ``{0, 1}`` (exact, preserves ``bool``/``int``)
      - ``"unit_signed"``: statically guaranteed in ``{-1, 0, 1}`` and may be ``-1`` (exact, promotes ``bool`` -> ``int``)
      - ``"real"``: float or not statically bounded to ``{-1, 0, 1}`` (promotes to ``real``)
    """
    if dt_kind == "real":
        return "real"
    if dt_kind == "bool":
        return "unit_nonneg"

    def _combine(a: str, b: str) -> str:
        if a == "real" or b == "real":
            return "real"
        if a == "unit_signed" or b == "unit_signed":
            return "unit_signed"
        return "unit_nonneg"

    def _from_int(iv: int) -> str:
        if iv in (0, 1):
            return "unit_nonneg"
        if iv == -1:
            return "unit_signed"
        return "real"

    def _rec(e: Any, vc: dict[str, str], shadowed: bool) -> str:
        if _is_bool_lit(e):
            return "unit_nonneg"
        if _is_num(e):
            return _from_int(int(e)) if _is_int_val(e) else "real"
        if isinstance(e, str):
            if e in vc:
                return vc[e]
            if not shadowed:
                si = static_int_fn(e)
                if si is not None:
                    return _from_int(si)
            return "real"
        if not isinstance(e, list) or not e:
            return "real"
        h = e[0]
        if h == "if" and len(e) == 4:
            cur_if: Any = e
            acc_cls: str | None = None
            while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                if cur_if[1] == "#t":
                    cur_if = cur_if[2]
                    break
                if cur_if[1] == "#f":
                    cur_if = cur_if[3]
                    continue
                br_cls = _rec(cur_if[2], vc, shadowed)
                acc_cls = br_cls if acc_cls is None else _combine(acc_cls, br_cls)
                if acc_cls == "real":
                    return "real"
                cur_if = cur_if[3]
            tail_cls = _rec(cur_if, vc, shadowed)
            return tail_cls if acc_cls is None else _combine(acc_cls, tail_cls)
        if h == "cond" and len(e) >= 2:
            acc_cls = None
            for cl in e[1:]:
                if not (isinstance(cl, list) and len(cl) == 2):
                    return "real"
                if cl[0] == "#f":
                    continue
                br_cls = _rec(cl[1], vc, shadowed)
                acc_cls = br_cls if acc_cls is None else _combine(acc_cls, br_cls)
                if acc_cls == "real":
                    return "real"
                if cl[0] in ("#t", "else"):
                    break
            return acc_cls if acc_cls is not None else "real"
        if h == "case" and len(e) >= 3:
            acc_cls = None
            for cl in e[2:]:
                if not (isinstance(cl, list) and len(cl) == 2):
                    return "real"
                br_cls = _rec(cl[1], vc, shadowed)
                acc_cls = br_cls if acc_cls is None else _combine(acc_cls, br_cls)
                if acc_cls == "real":
                    return "real"
            return acc_cls if acc_cls is not None else "real"
        if h in ("let", "let*") and len(e) >= 3 and isinstance(e[1], list):
            sub_vc = dict(vc)
            if h == "let":
                new_cls = [
                    (b[0], _rec(b[1], vc, shadowed))
                    for b in e[1]
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str)
                ]
                for nm, cls in new_cls:
                    sub_vc[nm] = cls
            else:
                for b in e[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        sub_vc[b[0]] = _rec(b[1], sub_vc, True)
            return _rec(e[-1], sub_vc, True)
        if not shadowed:
            si = static_int_fn(e)
            if si is not None:
                return _from_int(si)
        if h == "-" and len(e) == 2:
            c = _rec(e[1], vc, shadowed)
            return "unit_signed" if c in ("unit_nonneg", "unit_signed") else "real"
        if h in ("=", "<", "<=", ">", ">=", "<>", "not", "and", "or", "in?", "none?", "paired?", "between?", "ngram?"):
            return "unit_nonneg"
        return "real"

    return _rec(expr, var_classes if var_classes is not None else {}, False)


class _TypeChecker:
    def __init__(self, prog: Program, vocab_size: int | None = None) -> None:
        self.prog = prog
        self.issues: list[str] = []
        self.vocab_size = vocab_size if vocab_size is not None else prog.vocab
        self.out_size = prog.out if prog.out is not None else self.vocab_size
        self.labels = prog.label_map
        self.env: dict[str, Type] = {"n": t_int(prog.n + 1)}
        if self.out_size is not None:
            self.env["out"] = t_int(self.out_size + 1)
        elif prog.tokenizer is not None:
            self.env["out"] = t_int()
        if prog.vocab is not None or prog.tokenizer is not None:
            self.env["in"] = t_int(self.vocab_size)
        else:
            self.env["x"] = T_REAL
        if prog.ape:
            self.env["pos"] = t_int(prog.n)
        self.static_ints: dict[str, int] = {"n": prog.n}
        if self.out_size is not None:
            self.static_ints["out"] = self.out_size
        self._sym_sints: set[str] = {"out"} if (self.out_size is None and prog.tokenizer is not None) else set()
        self._dec_classes: dict[str, str] = {"n": "real", "out": "real", "in": "real", "x": "real", "pos": "real"}
        self._const_sints: dict[str, int] = {}

    def _err(self, msg: str) -> None:
        self.issues.append(msg)

    def _static_int(self, expr: Any, env_s: dict[str, int], env: dict[str, Type] | None = None) -> int | None:
        if _is_int_val(expr):
            return int(expr)
        if isinstance(expr, str) and expr in env_s:
            return env_s[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                total_si = 0
                stack_si: list[Any] = [expr[2], expr[1]]
                while stack_si:
                    cur_si = stack_si.pop()
                    if isinstance(cur_si, list) and len(cur_si) == 3 and cur_si[0] == "+":
                        stack_si.append(cur_si[2])
                        stack_si.append(cur_si[1])
                    else:
                        v_si = self._static_int(cur_si, env_s, env)
                        if v_si is None:
                            return None
                        total_si += v_si
                return total_si
            if h == "-" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None else a - b
            if h == "-" and len(expr) == 2:
                a = self._static_int(expr[1], env_s, env)
                return None if a is None else -a
            if h == "*" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None else a * b
            if h == "div" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None or b == 0 else a // b
            if h == "%" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None or b == 0 else a % b
            if h == "max" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None else max(a, b)
            if h == "min" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s, env), self._static_int(expr[2], env_s, env)
                return None if a is None or b is None else min(a, b)
            if h == "len" and len(expr) == 2:
                inner = expr[1]
                if isinstance(inner, list) and inner:
                    if inner[0] == "vec":
                        return len(inner) - 1
                    if inner[0] == "vec-of" and len(inner) == 3 and isinstance(inner[1], list) and len(inner[1]) == 2:
                        return self._static_int(inner[1][1], env_s, env)
                if isinstance(inner, str) and env is not None and inner in env:
                    t = env[inner]
                    return t.length if t.kind == "vec" else None
                t = self._peek_type(inner, env, env_s)
                return t.length if t and t.kind == "vec" else None
            if h == "domain" and len(expr) == 2:
                inner = expr[1]
                if isinstance(inner, str) and env is not None and inner in env:
                    t = env[inner]
                    return t.domain if t.kind == "int" else None
                t = self._peek_type(inner, env, env_s)
                return t.domain if t and t.kind == "int" else None
        return None

    def _is_static_int_expr(self, expr: Any, env_s: dict[str, int]) -> bool:
        if _is_int_val(expr):
            return True
        if isinstance(expr, str):
            return expr in env_s or expr in self._sym_sints
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h in ("+", "*", "div", "%", "max", "min") and len(expr) == 3:
                return self._is_static_int_expr(expr[1], env_s) and self._is_static_int_expr(expr[2], env_s)
            if h == "-" and len(expr) in (2, 3):
                return all(self._is_static_int_expr(a, env_s) for a in expr[1:])
            if h in ("len", "domain") and len(expr) == 2:
                return True
        return False

    def _peek_type(
        self, expr: Any, env: dict[str, Type] | None = None, sints: dict[str, int] | None = None
    ) -> Type | None:
        saved = len(self.issues)
        use_env = env if env is not None else self.env
        use_sints = sints if sints is not None else self.static_ints
        t = self.infer(expr, use_env, use_sints, set(), False)
        del self.issues[saved:]
        return t

    def check_body(self, body: list[Any]) -> Type:
        env = dict(self.env)
        sints = dict(self.static_ints)
        self._sym_sints = {"out"} if (self.out_size is None and self.prog.tokenizer is not None) else set()
        self._dec_classes = {"n": "real", "out": "real", "in": "real", "x": "real", "pos": "real"}
        self._const_sints = {}
        last_t = T_REAL
        for i, form in enumerate(body):
            if isinstance(form, list) and form[:1] == ["define"]:
                if len(form) != 3 or not isinstance(form[1], str):
                    self._err(f"malformed define: {form!r}")
                    continue
                if i == len(body) - 1:
                    self._err("program body cannot end with a define")
                t = self.infer(form[2], env, sints, set(), False)
                env[form[1]] = t
                self._dec_classes[form[1]] = _classify_scan_dict_decay(
                    form[2],
                    t.kind,
                    lambda e: _eval_pure_const_int(e, self._const_sints),
                    var_classes=self._dec_classes,
                )
                ci = _eval_pure_const_int(form[2], self._const_sints) if t.kind == "int" else None
                if ci is not None:
                    self._const_sints[form[1]] = ci
                else:
                    self._const_sints.pop(form[1], None)
                si = self._static_int(form[2], sints, env)
                if si is not None:
                    sints[form[1]] = si
                    self._sym_sints.discard(form[1])
                else:
                    sints.pop(form[1], None)
                    if t.kind == "int" and self._is_static_int_expr(form[2], sints):
                        self._sym_sints.add(form[1])
                    else:
                        self._sym_sints.discard(form[1])
            else:
                last_t = self.infer(form, env, sints, set(), False)
        self._check_output_type(last_t)
        return last_t

    def _check_output_type(self, t: Type) -> None:
        if self.prog.out_kind == "real":
            if t.kind not in ("real", "int", "bool"):
                self._err(f"(out real) expects scalar output, got {t}")
        elif t.kind == "vec":
            if self.out_size is not None and t.length is not None and t.length != self.out_size:
                self._err(f"output vec length {t.length} does not match out={self.out_size}")
        elif t.kind == "dict":
            self._err("program output cannot be a dict")

    def _check_compat_default(self, form: str, target_t: Type, def_expr: Any, def_t: Type) -> None:
        is_none_def = def_expr == "'none"
        if def_t.kind == "dict":
            self._err(f"`{form}` default/pad cannot be a dict")
            return
        if target_t.kind == "vec":
            if is_none_def or def_t.kind != "vec":
                self._err(f"`{form}` for {target_t} requires a vec default/pad, got {def_expr!r} ({def_t})")
            elif target_t.length is not None and def_t.length is not None and target_t.length != def_t.length:
                self._err(f"`{form}` default/pad vec length mismatch: expected {target_t}, got {def_t}")
            elif target_t.elem == "bool" and def_t.elem != "bool":
                self._err(f"`{form}` for {target_t} requires a bool vec default/pad, got {def_expr!r} ({def_t})")
            elif target_t.elem == "int" and def_t.elem not in ("int", "bool"):
                self._err(f"`{form}` for {target_t} requires an int/bool vec default/pad, got {def_expr!r} ({def_t})")
            elif target_t.elem == "real" and def_t.elem not in ("real", "int", "bool"):
                self._err(f"`{form}` for {target_t} requires a numeric vec default/pad, got {def_expr!r} ({def_t})")
        elif target_t.kind == "bool":
            if is_none_def or def_t.kind != "bool":
                self._err(f"`{form}` for bool requires a bool default/pad, got {def_expr!r} ({def_t})")
        elif target_t.kind == "real":
            if is_none_def or not def_t.is_numeric_scalar():
                self._err(f"`{form}` for real requires a numeric scalar default/pad (not 'none), got {def_expr!r} ({def_t})")
        elif target_t.kind == "int":
            if not is_none_def and def_t.kind not in ("int", "bool"):
                self._err(f"`{form}` for int requires an int/'none default/pad, got {def_expr!r} ({def_t})")

    def _parse_type_expr(
        self, expr: Any, sints: dict[str, int], env: dict[str, Type] | None = None
    ) -> Type:
        if expr == "real":
            return T_REAL
        if expr == "bool":
            return T_BOOL
        if expr == "dict":
            return t_dict()
        if expr == "int":
            return t_int()
        if expr == "vec":
            return t_vec(None, "real")
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "int":
            c = self._static_int(expr[1], sints, env)
            return t_int(c)
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "vec":
            ln = self._static_int(expr[1], sints, env)
            return t_vec(ln, "real")
        self._err(f"invalid hole type {expr!r}")
        return T_REAL

    def infer(
        self,
        expr: Any,
        env: dict[str, Type],
        sints: dict[str, int],
        j_handles: set[str],
        in_score: bool,
    ) -> Type:
        # Atoms
        if _is_bool_lit(expr):
            return T_BOOL
        if _is_neg_inf(expr):
            return T_REAL
        if _is_num(expr):
            return t_int() if isinstance(expr, int) else T_REAL
        if asm.is_str_lit(expr):
            if self.prog.tokenizer is None:
                self._err(f"string token literal {expr} requires (tokenizer \"ID\")")
            return t_int(self.vocab_size)
        if _is_sym(expr):
            if expr == "'none":
                if in_score:
                    self._err("'none is forbidden in attend score (use -inf)")
                return t_int()
            if expr in self.labels:
                return t_int(self.prog.out)
            if expr in ("'overwrite", "'add", "'flip"):
                return t_int()
            self._err(f"unknown symbol literal {expr}")
            return t_int()
        if isinstance(expr, str):
            if expr in j_handles:
                self._err(f"position handle `{expr}` is opaque and only valid as the first argument to (at {expr} expr)")
                return t_int()
            if expr == "pos" and not self.prog.ape:
                self._err("`pos` is unbound without `ape`")
                return t_int(self.prog.n)
            if expr in env:
                return env[expr]
            self._err(f"unbound identifier {expr!r}")
            return T_REAL
        if not isinstance(expr, list) or not expr:
            self._err(f"unexpected expression {expr!r}")
            return T_REAL

        h = expr[0]
        if not isinstance(h, str):
            self._err(f"non-symbol head {h!r}")
            return T_REAL
        if h not in _CORE_FORMS:
            self._err(f"unknown shrdlu form {h!r}")
            return T_REAL

        # Bindings (in-place env mutation + restore avoids copying O(|env|) dicts per let)
        if h in ("let", "let*"):
            if len(expr) < 3 or not isinstance(expr[1], list):
                self._err(f"malformed {h}")
                return T_REAL
            saved_e: dict[str, Any] = {}
            saved_s: dict[str, Any] = {}
            saved_sym: dict[str, bool] = {}
            saved_d: dict[str, Any] = {}
            saved_c: dict[str, Any] = {}
            try:
                if h == "let":
                    vals = [self.infer(b[1], env, sints, j_handles, in_score) for b in expr[1]]
                    sis = [self._static_int(b[1], sints, env) for b in expr[1]]
                    sym_flags = [
                        (si is None and vt.kind == "int" and self._is_static_int_expr(b[1], sints))
                        for b, vt, si in zip(expr[1], vals, sis)
                    ]
                    cis = [
                        _eval_pure_const_int(b[1], self._const_sints) if vt.kind == "int" else None
                        for b, vt in zip(expr[1], vals)
                    ]
                    dcs = [
                        _classify_scan_dict_decay(
                            b[1],
                            vt.kind,
                            lambda e: _eval_pure_const_int(e, self._const_sints),
                            var_classes=self._dec_classes,
                        )
                        for b, vt in zip(expr[1], vals)
                    ]
                    for b, vt, si, is_sym, ci, dc in zip(expr[1], vals, sis, sym_flags, cis, dcs):
                        nm = b[0]
                        if nm not in saved_e:
                            saved_e[nm] = env.get(nm, _MISSING)
                            saved_s[nm] = sints.get(nm, _MISSING)
                            saved_sym[nm] = nm in self._sym_sints
                            saved_d[nm] = self._dec_classes.get(nm, _MISSING)
                            saved_c[nm] = self._const_sints.get(nm, _MISSING)
                        env[nm] = vt
                        self._dec_classes[nm] = dc
                        if ci is not None:
                            self._const_sints[nm] = ci
                        else:
                            self._const_sints.pop(nm, None)
                        if si is not None:
                            sints[nm] = si
                            self._sym_sints.discard(nm)
                        else:
                            sints.pop(nm, None)
                            if is_sym:
                                self._sym_sints.add(nm)
                            else:
                                self._sym_sints.discard(nm)
                else:
                    for b in expr[1]:
                        nm = b[0]
                        vt = self.infer(b[1], env, sints, j_handles, in_score)
                        si = self._static_int(b[1], sints, env)
                        is_sym = si is None and vt.kind == "int" and self._is_static_int_expr(b[1], sints)
                        ci = _eval_pure_const_int(b[1], self._const_sints) if vt.kind == "int" else None
                        dc = _classify_scan_dict_decay(
                            b[1],
                            vt.kind,
                            lambda e: _eval_pure_const_int(e, self._const_sints),
                            var_classes=self._dec_classes,
                        )
                        if nm not in saved_e:
                            saved_e[nm] = env.get(nm, _MISSING)
                            saved_s[nm] = sints.get(nm, _MISSING)
                            saved_sym[nm] = nm in self._sym_sints
                            saved_d[nm] = self._dec_classes.get(nm, _MISSING)
                            saved_c[nm] = self._const_sints.get(nm, _MISSING)
                        env[nm] = vt
                        self._dec_classes[nm] = dc
                        if ci is not None:
                            self._const_sints[nm] = ci
                        else:
                            self._const_sints.pop(nm, None)
                        if si is not None:
                            sints[nm] = si
                            self._sym_sints.discard(nm)
                        else:
                            sints.pop(nm, None)
                            if is_sym:
                                self._sym_sints.add(nm)
                            else:
                                self._sym_sints.discard(nm)
                res = T_REAL
                for b in expr[2:]:
                    res = self.infer(b, env, sints, j_handles, in_score)
                return res
            finally:
                for nm, old in saved_e.items():
                    if old is _MISSING:
                        env.pop(nm, None)
                    else:
                        env[nm] = old
                for nm, old in saved_s.items():
                    if old is _MISSING:
                        sints.pop(nm, None)
                    else:
                        sints[nm] = old
                for nm, was_sym in saved_sym.items():
                    if was_sym:
                        self._sym_sints.add(nm)
                    else:
                        self._sym_sints.discard(nm)
                for nm, old in saved_d.items():
                    if old is _MISSING:
                        self._dec_classes.pop(nm, None)
                    else:
                        self._dec_classes[nm] = old
                for nm, old in saved_c.items():
                    if old is _MISSING:
                        self._const_sints.pop(nm, None)
                    else:
                        self._const_sints[nm] = old

        # Honest hole
        if h == "?":
            if len(expr) != 3:
                self._err(f"expected (? (from ...) (type T)), got {expr!r}")
                return T_REAL
            fr, tp = expr[1], expr[2]
            if not (isinstance(fr, list) and fr[:1] == ["from"]):
                self._err(f"expected (from ...) in hole, got {fr!r}")
            else:
                for arg in fr[1:]:
                    self.infer(arg, env, sints, j_handles, False)
            if not (isinstance(tp, list) and len(tp) == 2 and tp[0] == "type"):
                self._err(f"expected (type T) in hole, got {tp!r}")
                return T_REAL
            return self._parse_type_expr(tp[1], sints, env)

        # Static intrinsics & casts
        if h == "len":
            if len(expr) != 2:
                self._err(f"expected (len v), got {expr!r}")
                return t_int()
            vt = self.infer(expr[1], env, sints, j_handles, in_score)
            if vt.kind != "vec":
                self._err(f"(len ...) requires vec, got {vt}")
            return t_int()

        if h == "domain":
            if len(expr) != 2:
                self._err(f"expected (domain s), got {expr!r}")
                return t_int()
            st = self.infer(expr[1], env, sints, j_handles, in_score)
            if st.kind != "int":
                self._err(f"(domain ...) requires int, got {st}")
            return t_int()

        if h == "real":
            if len(expr) != 2:
                self._err(f"expected (real x), got {expr!r}")
                return T_REAL
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind == "vec":
                return t_vec(xt.length, "real")
            if xt.kind == "dict":
                self._err("cannot cast dict to real")
            return T_REAL

        if h == "int":
            if len(expr) != 2:
                self._err(f"expected (int x), got {expr!r}")
                return t_int()
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind not in ("real", "int", "bool"):
                self._err(f"(int ...) requires scalar, got {xt}")
            return t_int(xt.domain)

        # Local history
        if h == "prev":
            if len(expr) not in (2, 3, 4):
                self._err(f"expected (prev expr [k] [pad]), got {expr!r}")
                return T_REAL
            if self.prog.arch == "btga" and not self.prog.ape:
                self._err("`prev` requires `ape` on btga")
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind == "dict":
                self._err("`prev` does not accept dict")
            if len(expr) >= 3:
                kv = self._static_int(expr[2], sints, env)
                if kv is None or kv < 0:
                    self._err(f"`prev` lag k must be a compile-time integer >= 0, got {expr[2]!r}")
            if len(expr) == 4:
                pt = self.infer(expr[3], env, sints, j_handles, in_score)
                if xt.kind != "dict":
                    self._check_compat_default("prev", xt, expr[3], pt)
            return xt

        # Causal scans
        if h in ("scan", "scan~"):
            if self.prog.arch == "btga":
                self._err(f"`{h}` is forbidden on btga")
            if len(expr) not in (3, 4):
                self._err(f"expected ({h} decay val [init]), got {expr!r}")
                return T_REAL
            dt = self.infer(expr[1], env, sints, j_handles, False)
            vt = self.infer(expr[2], env, sints, j_handles, False)
            if not dt.is_numeric_scalar():
                self._err(f"`{h}` decay must be numeric scalar, got {dt}")
            if h == "scan~" and not (vt.is_real_like() or vt.kind in ("int", "bool")):
                self._err(f"`scan~` requires real or vec of real, got {vt}")
            it = self.infer(expr[3], env, sints, j_handles, False) if len(expr) == 4 else None
            if h == "scan~":
                return t_vec(vt.length, "real") if vt.kind == "vec" else T_REAL
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dt.kind,
                lambda e: _eval_pure_const_int(e, self._const_sints),
                var_classes=self._dec_classes,
            )
            dec_is_unit_int = (dt.kind in ("int", "bool")) and (dec_cls != "real")
            if vt.kind == "vec":
                init_is_int = it is None or (
                    it.kind in ("int", "bool") or (it.kind == "vec" and it.elem in ("int", "bool"))
                )
                is_int_vec = dec_is_unit_int and (vt.elem in ("int", "bool")) and init_is_int
                return t_vec(vt.length, "int" if is_int_vec else "real")
            init_ok = it is None or it.kind in ("int", "bool")
            return t_int() if (dec_is_unit_int and vt.kind in ("int", "bool") and init_ok) else T_REAL

        if h in ("scan-dict", "scan-dict~"):
            if self.prog.arch == "btga":
                self._err(f"`{h}` is forbidden on btga")
            if len(expr) not in (4, 5):
                self._err(f"expected ({h} decay key val [mode]), got {expr!r}")
                return t_dict()
            dt = self.infer(expr[1], env, sints, j_handles, False)
            kt = self.infer(expr[2], env, sints, j_handles, False)
            vt = self.infer(expr[3], env, sints, j_handles, False)
            mode = "overwrite"
            if len(expr) == 5:
                if expr[4] not in ("'overwrite", "'add", "'flip"):
                    self._err(f"`{h}` mode must be 'overwrite, 'add, or 'flip, got {expr[4]!r}")
                else:
                    mode = expr[4].lstrip("'")
            if not dt.is_numeric_scalar():
                self._err(f"`{h}` decay must be numeric scalar, got {dt}")
            if not (kt.kind == "int" or (kt.kind == "vec" and kt.elem in ("int", "bool"))):
                self._err(f"`{h}` key must be int or vec of int/bool, got {kt}")
            if h == "scan-dict~" and not vt.is_real_like():
                self._err(f"`scan-dict~` values must be real or vec of real, got {vt}")
            if mode == "flip" and not (vt.is_real_like() or _is_num(expr[3])):
                self._err(f"`{h}` 'flip mode requires real or vec of real values, got {vt}")
            if mode == "add" and vt.kind == "dict":
                self._err(f"`{h}` 'add mode does not accept dict values")
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dt.kind,
                lambda e: _eval_pure_const_int(e, self._const_sints),
                var_classes=self._dec_classes,
            )
            use_real = (h == "scan-dict~") or (mode == "flip") or vt.is_real_like() or (dec_cls == "real")
            promote_bool_to_int = (not use_real) and (mode == "add" or dec_cls == "unit_signed")
            if use_real:
                out_vt = t_vec(vt.length, "real") if vt.kind == "vec" else T_REAL
            elif promote_bool_to_int:
                if vt.kind == "vec":
                    out_vt = t_vec(vt.length, "int" if vt.elem == "bool" else vt.elem)
                elif vt.kind == "bool":
                    out_vt = t_int()
                elif vt.kind == "int":
                    out_vt = t_int(None if mode == "add" else vt.domain)
                else:
                    out_vt = vt
            else:
                out_vt = vt
            return t_dict(kt, out_vt, mode)

        if h == "scan-group":
            if self.prog.arch == "btga":
                self._err("`scan-group` is forbidden on btga")
            if len(expr) not in (3, 4):
                self._err(f"expected (scan-group group elem [init]), got {expr!r}")
                return t_int()
            grp = expr[1]
            dom: int | None = None
            if grp == "s3-mul":
                dom = 6
            elif grp == "d4-mul":
                dom = 8
            elif isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                dom = self._static_int(grp[1], sints, env)
                if dom is None or dom < 1:
                    self._err(f"(mod+ p) requires positive integer p, got {grp!r}")
            else:
                self._err(f"unknown scan-group {grp!r}")
            self.infer(expr[2], env, sints, j_handles, False)
            if len(expr) == 4:
                self.infer(expr[3], env, sints, j_handles, False)
            return t_int(dom)

        # Global attention
        if h in ("attend", "attend~"):
            if self.prog.arch == "bgdn":
                self._err(f"`{h}` is forbidden on bgdn")
            if len(expr) not in (4, 5) or not isinstance(expr[1], list) or len(expr[1]) != 1:
                self._err(f"expected ({h} (j) score val [default]), got {expr!r}")
                return T_REAL
            jvar = expr[1][0]
            sub_j = j_handles | {jvar}
            st = self.infer(expr[2], env, sints, sub_j, True)
            if st.kind not in ("real", "int", "bool"):
                self._err(f"`{h}` score must be scalar, got {st}")
            vt = self.infer(expr[3], env, sints, sub_j, False)
            if h == "attend~" and not vt.is_real_like():
                self._err(f"`attend~` values must be real or vec of real, got {vt}")
            if len(expr) == 5:
                dt = self.infer(expr[4], env, sints, j_handles, False)
                if vt.kind != "dict":
                    self._check_compat_default(h, vt, expr[4], dt)
            return vt

        if h == "at":
            if self.prog.arch == "bgdn":
                self._err("`at` is forbidden on bgdn")
            if len(expr) != 3 or not isinstance(expr[1], str):
                self._err(f"expected (at j expr), got {expr!r}")
                return T_REAL
            if expr[1] not in j_handles:
                self._err(f"`at` handle {expr[1]!r} is not bound by an enclosing attend")
            return self.infer(expr[2], env, sints, j_handles, in_score)

        # Vectors & indexing
        if h == "vec":
            elems = expr[1:]
            if len(elems) > 64 and all(_is_num(e) and not _is_int_val(e) for e in elems):
                self._err("FM1 violation: large literal float array in (vec ...)")
            elem_kind: str | None = None
            for e in elems:
                et = self.infer(e, env, sints, j_handles, in_score)
                if et.kind in ("vec", "dict"):
                    self._err(f"vec elements must be scalars (no nested {et.kind})")
                elif elem_kind is None:
                    elem_kind = et.kind
                elif elem_kind != et.kind:
                    if "real" in (elem_kind, et.kind):
                        elem_kind = "real"
                    elif "int" in (elem_kind, et.kind):
                        elem_kind = "int"
            return t_vec(len(elems), elem_kind or "real")

        if h == "vec-of":
            if len(expr) != 3 or not isinstance(expr[1], list) or len(expr[1]) != 2:
                self._err(f"expected (vec-of (i C) body), got {expr!r}")
                return t_vec(None, "real")
            ivar, bound = expr[1]
            if not isinstance(ivar, str):
                self._err(f"`vec-of` index variable must be an identifier, got {ivar!r}")
                return t_vec(None, "real")
            n_before_b = len(self.issues)
            bt_bound = self.infer(bound, env, sints, j_handles, False)
            c_val = self._static_int(bound, sints, env)
            if len(self.issues) == n_before_b:
                if bt_bound.kind != "int":
                    self._err(f"`vec-of` bound must be a compile-time int, got {bt_bound}")
                elif c_val is None and not self._is_static_int_expr(bound, sints):
                    self._err(f"`vec-of` bound must be a compile-time int, got {bound!r}")
            if c_val is not None and c_val < 0:
                self._err(f"`vec-of` bound must be >= 0, got {c_val}")
            prev_e = env.get(ivar, _MISSING)
            prev_s = sints.get(ivar, _MISSING)
            prev_sym = ivar in self._sym_sints
            prev_d = self._dec_classes.get(ivar, _MISSING)
            prev_c = self._const_sints.get(ivar, _MISSING)
            env[ivar] = t_int(c_val)
            sints[ivar] = 0
            self._sym_sints.discard(ivar)
            self._dec_classes[ivar] = "real"
            self._const_sints.pop(ivar, None)
            try:
                bt = self.infer(expr[2], env, sints, j_handles, in_score)
                if c_val is not None and c_val > 1:
                    seen_issues = set(self.issues)
                    n_before = len(self.issues)
                    sints[ivar] = c_val - 1
                    self.infer(expr[2], env, sints, j_handles, in_score)
                    new_issues = [m for m in self.issues[n_before:] if m not in seen_issues]
                    self.issues[n_before:] = new_issues
            finally:
                if prev_e is _MISSING:
                    env.pop(ivar, None)
                else:
                    env[ivar] = prev_e
                if prev_s is _MISSING:
                    sints.pop(ivar, None)
                else:
                    sints[ivar] = prev_s
                if prev_sym:
                    self._sym_sints.add(ivar)
                else:
                    self._sym_sints.discard(ivar)
                if prev_d is _MISSING:
                    self._dec_classes.pop(ivar, None)
                else:
                    self._dec_classes[ivar] = prev_d
                if prev_c is _MISSING:
                    self._const_sints.pop(ivar, None)
                else:
                    self._const_sints[ivar] = prev_c
            if bt.kind in ("vec", "dict"):
                self._err(f"vec-of body must be scalar, got {bt}")
            return t_vec(c_val, bt.kind if bt.kind in ("real", "bool", "int") else "real")

        if h == "ref":
            if len(expr) not in (3, 4):
                self._err(f"expected (ref container key [default]), got {expr!r}")
                return T_REAL
            ct = self.infer(expr[1], env, sints, j_handles, in_score)
            kt = self.infer(expr[2], env, sints, j_handles, in_score)
            dt = self.infer(expr[3], env, sints, j_handles, in_score) if len(expr) == 4 else None
            if ct.kind == "vec":
                if len(expr) == 4:
                    self._err("(ref vec idx) does not take a default")
                if kt.kind not in ("int", "bool"):
                    self._err(f"vec index must be int, got {kt}")
                return Type(ct.elem or "real")
            if ct.kind == "dict":
                if ct.val_type is not None:
                    if dt is not None:
                        vt = ct.val_type
                        is_none_def = expr[3] == "'none"
                        if vt.kind == "vec":
                            if is_none_def or dt.kind != "vec":
                                self._err(
                                    f"(ref dict key default) for {vt} dict requires a vec default, got {expr[3]!r} ({dt})"
                                )
                            elif vt.length is not None and dt.length is not None and vt.length != dt.length:
                                self._err(
                                    f"(ref dict key default) vec length mismatch: dict expects {vt}, got {dt}"
                                )
                            elif vt.elem == "bool" and dt.elem != "bool":
                                self._err(
                                    f"(ref dict key default) for {vt} dict requires a bool vec default, got {expr[3]!r} ({dt})"
                                )
                            elif vt.elem == "int" and dt.elem not in ("int", "bool"):
                                self._err(
                                    f"(ref dict key default) for {vt} dict requires an int/bool vec default, got {expr[3]!r} ({dt})"
                                )
                            elif vt.elem == "real" and dt.elem not in ("real", "int", "bool"):
                                self._err(
                                    f"(ref dict key default) for {vt} dict requires a numeric vec default, got {expr[3]!r} ({dt})"
                                )
                        elif vt.kind == "bool":
                            if is_none_def or dt.kind != "bool":
                                self._err(
                                    f"(ref dict key default) for bool dict requires a bool default, got {expr[3]!r} ({dt})"
                                )
                        elif vt.kind == "real":
                            if is_none_def or not dt.is_numeric_scalar():
                                self._err(
                                    f"(ref dict key default) for real dict requires a numeric scalar default (not 'none), got {expr[3]!r} ({dt})"
                                )
                        elif vt.kind == "int":
                            if not is_none_def and dt.kind not in ("int", "bool"):
                                self._err(
                                    f"(ref dict key default) for int dict requires an int/'none default, got {expr[3]!r} ({dt})"
                                )
                    return ct.val_type
                return dt if dt is not None else T_REAL
            self._err(f"`ref` requires vec or dict, got {ct}")
            return T_REAL

        if h == "argmax":
            if len(expr) != 2:
                self._err(f"expected (argmax v), got {expr!r}")
                return t_int()
            vt = self.infer(expr[1], env, sints, j_handles, in_score)
            if vt.kind != "vec":
                self._err(f"`argmax` requires vec, got {vt}")
            elif vt.length == 0:
                self._err("`argmax` requires a non-empty vec (got length 0)")
            return t_int(vt.length)

        # Arithmetic, logic & comparisons
        if h == "not":
            if len(expr) != 2:
                self._err(f"expected (not b), got {expr!r}")
                return T_BOOL
            at = self.infer(expr[1], env, sints, j_handles, in_score)
            if not at.is_numeric_scalar():
                self._err(f"`not` requires scalar operand, got {at}")
            return T_BOOL

        if h == "and":
            if len(expr) == 2:
                vt = self.infer(expr[1], env, sints, j_handles, in_score)
                if vt.kind != "vec":
                    self._err(f"1-arg `and` requires vec, got {vt}")
                return T_BOOL
            if len(expr) == 3:
                at = self.infer(expr[1], env, sints, j_handles, in_score)
                bt = self.infer(expr[2], env, sints, j_handles, in_score)
                if not (at.is_numeric_scalar() and bt.is_numeric_scalar()):
                    self._err(f"2-arg `and` requires scalar operands, got {at} and {bt}")
                return T_BOOL
            self._err(f"`and` takes 1 vec or 2 operands (never variadic), got {len(expr) - 1}")
            return T_BOOL

        if h == "=":
            if len(expr) != 3:
                self._err(f"`=` is strictly binary, got {len(expr) - 1} args")
                return T_BOOL
            a = self.infer(expr[1], env, sints, j_handles, False)
            b = self.infer(expr[2], env, sints, j_handles, False)
            if a.kind == "vec" and b.kind == "vec":
                if a.length is not None and b.length is not None and a.length != b.length:
                    self._err(f"vec equality length mismatch: {a} vs {b}")
            elif (a.kind == "vec") != (b.kind == "vec"):
                if expr[2] != "'none" and expr[1] != "'none":
                    self._err(f"cannot compare {a} with {b}")
            return T_BOOL

        if h == "<":
            if len(expr) != 3:
                self._err(f"`<` is strictly binary, got {len(expr) - 1} args")
                return T_BOOL
            a = self.infer(expr[1], env, sints, j_handles, in_score)
            b = self.infer(expr[2], env, sints, j_handles, in_score)
            if not (a.is_numeric_scalar() and b.is_numeric_scalar()):
                self._err(f"`<` requires scalar operands, got {a} and {b}")
            return T_BOOL

        if h in ("=~", "<~"):
            if len(expr) not in (3, 4):
                self._err(f"`{h}` expects 2 or 3 arguments, got {len(expr) - 1}")
                return T_REAL
            for a in expr[1:]:
                self.infer(a, env, sints, j_handles, in_score)
            return T_REAL

        if h == "paired?":
            if len(expr) != 5:
                self._err(f"expected (paired? ks vs a b), got {expr!r}")
                return T_BOOL
            kt = self.infer(expr[1], env, sints, j_handles, in_score)
            vt = self.infer(expr[2], env, sints, j_handles, in_score)
            if kt.kind != "vec" or vt.kind != "vec":
                self._err(f"`paired?` ks and vs must be 1D vecs, got {kt} and {vt}")
            elif kt.length is not None and vt.length is not None and kt.length != vt.length:
                self._err(f"`paired?` ks/vs length mismatch: {kt.length} vs {vt.length}")
            self.infer(expr[3], env, sints, j_handles, in_score)
            self.infer(expr[4], env, sints, j_handles, in_score)
            return T_BOOL

        if h in ("+", "*", "max"):
            if len(expr) == 2:
                vt = self.infer(expr[1], env, sints, j_handles, in_score)
                if vt.kind != "vec":
                    self._err(f"1-arg `{h}` requires vec, got {vt}")
                    return T_REAL
                if h == "max" and vt.length == 0:
                    self._err("1-arg `max` requires a non-empty vec (got length 0)")
                return Type(vt.elem or "real") if vt.elem != "bool" else t_int()
            if len(expr) == 3:
                if h == "+" and (
                    (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "+")
                    or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == "+")
                ):
                    terms_t: list[Any] = []
                    stack_t: list[Any] = [expr[2], expr[1]]
                    while stack_t:
                        cur_t = stack_t.pop()
                        if isinstance(cur_t, list) and len(cur_t) == 3 and cur_t[0] == "+":
                            stack_t.append(cur_t[2])
                            stack_t.append(cur_t[1])
                        else:
                            terms_t.append(cur_t)
                    acc_t = self.infer(terms_t[0], env, sints, j_handles, in_score)
                    for tm in terms_t[1:]:
                        acc_t = self._bin_arith_type("+", acc_t, self.infer(tm, env, sints, j_handles, in_score))
                    return acc_t
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                b = self.infer(expr[2], env, sints, j_handles, in_score)
                return self._bin_arith_type(h, a, b)
            self._err(f"`{h}` takes 1 vec or 2 operands (never variadic), got {len(expr) - 1}")
            return T_REAL

        if h == "-":
            if len(expr) == 2:
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                if a.kind == "vec":
                    return t_vec(a.length, "real" if a.elem == "real" else "int")
                return T_REAL if a.kind == "real" else t_int()
            if len(expr) == 3:
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                b = self.infer(expr[2], env, sints, j_handles, in_score)
                return self._bin_arith_type("-", a, b)
            self._err(f"`-` takes 1 or 2 operands, got {len(expr) - 1}")
            return T_REAL

        if h == "/":
            if len(expr) != 3:
                self._err(f"`/` takes 2 operands, got {len(expr) - 1}")
                return T_REAL
            a = self.infer(expr[1], env, sints, j_handles, in_score)
            b = self.infer(expr[2], env, sints, j_handles, in_score)
            if a.kind == "vec" or b.kind == "vec":
                ln = a.length if a.kind == "vec" else b.length
                return t_vec(ln, "real")
            return T_REAL

        if h in ("div", "%"):
            if len(expr) != 3:
                self._err(f"`{h}` takes 2 operands, got {len(expr) - 1}")
                return t_int()
            self.infer(expr[1], env, sints, j_handles, in_score)
            p = self._static_int(expr[2], sints, env)
            if p is None or p < 1:
                self._err(f"`{h}` requires positive constant integer divisor, got {expr[2]!r}")
            return t_int(p if h == "%" else None)

        if h == "if":
            if len(expr) != 4:
                self._err(f"expected (if cond a b), got {expr!r}")
                return T_REAL
            # Iteratively peel right-nested `if` chains (e.g. 1200-clause expanded `cond`/`case`)
            branch_ts: list[Type] = []
            cur_if: Any = expr
            while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                self.infer(cur_if[1], env, sints, j_handles, False)
                branch_ts.append(self.infer(cur_if[2], env, sints, j_handles, in_score))
                cur_if = cur_if[3]
            acc_t = self.infer(cur_if, env, sints, j_handles, in_score)
            for at in reversed(branch_ts):
                acc_t = self._merge_if_types("if", at, acc_t)
            return acc_t

        if h == "if~":
            if len(expr) != 4:
                self._err(f"expected (if~ cond a b), got {expr!r}")
                return T_REAL
            self.infer(expr[1], env, sints, j_handles, False)
            at = self.infer(expr[2], env, sints, j_handles, in_score)
            bt = self.infer(expr[3], env, sints, j_handles, in_score)
            if not (at.is_real_like() and bt.is_real_like()):
                # Allow numeric literal coercion (e.g., 0, 1) to real
                a_ok = at.is_real_like() or _is_num(expr[2])
                b_ok = bt.is_real_like() or _is_num(expr[3])
                if not (a_ok and b_ok):
                    self._err(f"`if~` branches must be real or vec of real, got {at} and {bt}")
            return self._merge_if_types("if~", at, bt)

        return T_REAL

    def _merge_if_types(self, h: str, at: Type, bt: Type) -> Type:
        if at.kind == "dict" and bt.kind == "dict":
            if at.key_type is not None and bt.key_type is not None:
                kt = self._merge_if_types(h, at.key_type, bt.key_type)
            else:
                kt = at.key_type or bt.key_type
            if at.val_type is not None and bt.val_type is not None:
                vt = self._merge_if_types(h, at.val_type, bt.val_type)
            else:
                vt = at.val_type or bt.val_type
            mode = at.dict_mode if at.dict_mode == bt.dict_mode else (at.dict_mode or bt.dict_mode or "overwrite")
            return t_dict(kt, vt, mode=mode)
        if (at.kind == "dict") != (bt.kind == "dict"):
            self._err(f"`{h}` branch type mismatch: {at} vs {bt}")
            return at
        if at.kind == "vec" and bt.kind == "vec":
            if at.length is not None and bt.length is not None and at.length != bt.length:
                self._err(f"`{h}` branch vec length mismatch: {at} vs {bt}")
            elems = (at.elem, bt.elem)
            el = "real" if "real" in elems else ("int" if "int" in elems else (at.elem or bt.elem or "real"))
            return t_vec(at.length or bt.length, el)
        if (at.kind == "vec") != (bt.kind == "vec"):
            self._err(f"`{h}` branch type mismatch: {at} vs {bt}")
            return at
        if at.kind == "real" or bt.kind == "real" or h == "if~":
            return T_REAL
        if at.kind == "int" and bt.kind == "int":
            dom = max(at.domain, bt.domain) if (at.domain is not None and bt.domain is not None) else None
            return t_int(dom)
        if at.kind == bt.kind:
            return at
        if at.is_numeric_scalar() and bt.is_numeric_scalar():
            return T_REAL if "real" in (at.kind, bt.kind) else t_int()
        self._err(f"`{h}` branch type mismatch: {at} vs {bt}")
        return at

    def _bin_arith_type(self, op: str, a: Type, b: Type) -> Type:
        if a.kind == "vec" and b.kind == "vec":
            if a.length is not None and b.length is not None and a.length != b.length:
                self._err(f"`{op}` vec length mismatch: {a} vs {b}")
            el = "real" if "real" in (a.elem, b.elem) else "int"
            return t_vec(a.length or b.length, el)
        if a.kind == "vec" and b.is_numeric_scalar():
            el = "real" if (a.elem == "real" or b.kind == "real") else "int"
            return t_vec(a.length, el)
        if b.kind == "vec" and a.is_numeric_scalar():
            el = "real" if (b.elem == "real" or a.kind == "real") else "int"
            return t_vec(b.length, el)
        if a.kind == "real" or b.kind == "real":
            return T_REAL
        return t_int()


def check_program(prog: Program, *, vocab_size: int | None = None) -> list[str]:
    """Validate syntax, macro expansion, architecture legality, and static types."""
    try:
        expanded = expand_macros(prog)
    except SyntaxError as exc:
        return [str(exc)]
    tc = _TypeChecker(expanded, vocab_size=vocab_size)
    tc.check_body(expanded.body)
    return tc.issues


def infer_types(prog: Program, *, vocab_size: int | None = None) -> tuple[Type, list[str]]:
    """Return `(output_type, issues)` for `prog`."""
    try:
        expanded = expand_macros(prog)
    except SyntaxError as exc:
        return T_REAL, [str(exc)]
    tc = _TypeChecker(expanded, vocab_size=vocab_size)
    out_t = tc.check_body(expanded.body)
    return out_t, tc.issues


# --- Strict DOF counting (FM1 guard) -------------------------------------------------------------

def expr_dof(expr: Any) -> int:
    """Count free symbolic parameters (degrees of freedom) in a shrdlu expression (iterative)."""
    tot = 0
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if _is_num(cur):
            if not _is_neg_inf(cur) and not (_is_int_val(cur) and abs(int(cur)) <= 2):
                tot += 1
            continue
        if isinstance(cur, str):
            if asm.is_str_lit(cur):
                tot += 1
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            continue
        if h == "define":
            if len(cur) == 3:
                stack.append(cur[2])
            continue
        if h in ("let", "let*"):
            for b in cur[1]:
                if isinstance(b, list) and len(b) == 2:
                    stack.append(b[1])
            stack.extend(cur[2:])
            continue
        stack.extend(cur[1:])
    return tot


def program_dof(prog: Program) -> int:
    """Total symbolic degrees of freedom across a program body."""
    return sum(expr_dof(stmt) for stmt in prog.body)

