"""Idiomatic, standalone `shrdlu -> Python` detranspiler (docs/transpiler.md).

Turns a `shrdlu.Program` (or `.shrdlu` source string) into clean, self-contained,
executable Python 3 code with zero runtime dependency on `tga_algzoo`, `etaoin`, or
hidden tensor weights — using only the Python standard library.

Public API:
  - `detranspile(prog, *, simplify=True, func_name="run", include_decorator=True, glosses=None, harden=False) -> str`
  - `exec_detranspiled(code, func_name="run") -> Callable`
  - `verify_detranspiled(prog, x, *, decode_token=None, encode_token=None, atol=1e-5, ...) -> dict[str, Any]`
"""

from __future__ import annotations

import copy
import keyword
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import asm, shrdlu, shrdlu_opt

# --- Group tables & constants --------------------------------------------------------------------

_S3_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (2, 1, 0), (0, 2, 1))
_S3_TABLE_PY: tuple[tuple[int, ...], ...] = tuple(
    tuple(_S3_PERMS.index(tuple(a[b[i]] for i in range(3))) for b in _S3_PERMS)
    for a in _S3_PERMS
)


def _build_d4_table() -> tuple[tuple[int, ...], ...]:
    rows: list[tuple[int, ...]] = []
    for a in range(8):
        ra, fa = a % 4, a // 4
        row: list[int] = []
        for b in range(8):
            rb, fb = b % 4, b // 4
            if fb == 0:
                rc, fc = (ra + rb) % 4, fa
            else:
                rc, fc = (rb - ra) % 4, 1 - fa
            row.append(fc * 4 + rc)
        rows.append(tuple(row))
    return tuple(rows)


_D4_TABLE_PY: tuple[tuple[int, ...], ...] = _build_d4_table()

_DEFAULT_SYM_CONSTS: dict[str, tuple[str, int]] = {
    "'broken": ("BROKEN", 0),
    "'open": ("OPEN", 1),
    "'balanced": ("BALANCED", 2),
}

_RESERVED_IDENTS: frozenset[str] = frozenset(keyword.kwlist) | frozenset(
    {
        "None", "True", "False", "match", "case", "type",
        "int", "float", "str", "bool", "list", "dict", "set", "tuple", "frozenset",
        "min", "max", "abs", "sum", "len", "range", "round", "all", "any", "enumerate", "zip",
        "math", "bisect_right", "dataclass", "Any", "Callable",
        "shrdlu_program", "Rule", "opaque_hole",
        "tokens", "xs", "outputs", "t", "n",
    }
)

_BIN_ARITH = shrdlu._BIN_ARITH
_CMP_OPS = shrdlu._CMP_OPS
_SOFT_CMP_OPS = shrdlu._SOFT_CMP_OPS
_BOOL_OPS = shrdlu._BOOL_OPS
_KERNEL_HEADS = shrdlu._KERNEL_HEADS


# --- Targeted macro expansion (preserves idiomatic high-level macros) ----------------------------

class _SelectiveMacroExpander(shrdlu._MacroExpander):
    """Expand only macros that lack a cleaner direct Python lowering."""

    def __init__(self, n: int, causal: bool) -> None:
        super().__init__(n, keep_in_set=True, keep_combine_targets=True)
        self.causal = causal

    def expand(self, expr: Any, *, in_score: bool = False) -> Any:
        if not isinstance(expr, list) or not expr:
            return expr
        head = expr[0]
        if not isinstance(head, str):
            return [self.expand(e, in_score=in_score) for e in expr]

        # Keep idiomatic forms directly for clean Python emission
        if head in ("quote", "?"):
            return copy.deepcopy(expr)
        if head in ("even?", "odd?", "sq", "quantize", "prefix-sum", "step-index", "reset-count", "latch~", "mean", "hist-of"):
            if head == "quantize" and len(expr) == 3:
                return ["quantize", self.expand(expr[1], in_score=in_score), shrdlu._as_int(expr[2], "quantize kmax")]
            return [head, *(self.expand(a, in_score=in_score) for a in expr[1:])]
        if head == "latch" and self.causal and len(expr) in (3, 4):
            return [head, *(self.expand(a, in_score=in_score) for a in expr[1:])]
        if head in ("exists?", "prefix-or") and len(expr) == 2:
            return [head, self.expand(expr[1], in_score=in_score)]
        if head == "prefix-or~" and self.causal and len(expr) == 2:
            return [head, self.expand(expr[1], in_score=in_score)]
        if head == "gather" and len(expr) == 3:
            return [head, self.expand(expr[1], in_score=in_score), self.expand(expr[2], in_score=in_score)]
        if head == "max-of" and self.causal and len(expr) == 2:
            return [head, self.expand(expr[1], in_score=in_score)]
        if head == "frac" and len(expr) == 2:
            return ["mean", ["if", self.expand(expr[1], in_score=in_score), 1.0, 0.0]]
        if head == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            x = self.expand(expr[1], in_score=in_score)
            vals = [self.expand(v, in_score=in_score) for v in expr[2]]
            if not vals:
                return "#f"
            if len(vals) == 1:
                return ["=", x, vals[0]]
            return ["in?", x, vals]

        return super().expand(expr, in_score=in_score)


def _normalize_combine_arities(prog: shrdlu.Program) -> shrdlu.Program:
    """Canonicalize 1-arg `(boost/suppress tgt)` and 2-arg `(boost/suppress tgt w)` into 3-arg form.

    Prevents downstream simplifiers from misreading `(suppress 0 5.0)` as `(suppress cond=0 tgt=5.0 w=1)`.
    """
    base_env: dict[str, _TypeInfo] = {"n": _TypeInfo(kind="real", is_int=True)}
    if prog.vocab is not None or prog.tokenizer is not None:
        base_env["in"] = _TypeInfo(kind="enum", domain=prog.vocab, is_tok_str=prog.tokenizer is not None, is_int=prog.tokenizer is None)
    else:
        base_env["x"] = _TypeInfo(kind="real")
    if not prog.nope:
        base_env["pos"] = _TypeInfo(kind="pos", domain=prog.n, is_int=True)

    def _walk(expr: Any, env: dict[str, _TypeInfo]) -> Any:
        if not isinstance(expr, list) or not expr:
            return expr
        h = expr[0]
        if not isinstance(h, str):
            return [_walk(a, env) for a in expr]
        if h in ("quote", "?"):
            return expr
        if h in ("define", "define-rep") and len(expr) == 3:
            rhs = _walk(expr[2], env)
            env[str(expr[1])] = _infer_type(rhs, env, prog)
            return [h, expr[1], rhs]
        if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
            binds = [[b[0], _walk(b[1], env)] for b in expr[1]]
            sub = dict(env)
            for b in binds:
                sub[str(b[0])] = _infer_type(b[1], env, prog)
            return [h, binds, *(_walk(e, sub) for e in expr[2:])]
        if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
            sub = dict(env)
            binds = []
            for b in expr[1]:
                bv = _walk(b[1], sub)
                sub[str(b[0])] = _infer_type(bv, sub, prog)
                binds.append([b[0], bv])
            return [h, binds, *(_walk(e, sub) for e in expr[2:])]
        if h == "combine":
            sub = dict(env)
            sub["out"] = _TypeInfo(kind="enum", domain=prog.out or None, is_tok_str=prog.tokenizer is not None, is_int=prog.tokenizer is None)
            out_r: list[Any] = ["combine"]
            for rule in expr[1:]:
                if isinstance(rule, list) and rule and rule[0] in ("boost", "suppress"):
                    rk = rule[0]
                    if len(rule) == 2:
                        out_r.append([rk, "#t", _walk(rule[1], sub), 1.0])
                        continue
                    if len(rule) == 3:
                        _, inner2 = _unwrap_out(rule[2])
                        if not (isinstance(inner2, list) and shrdlu._is_target_list(inner2)):
                            r1_ti = _infer_type(rule[1], sub, prog)
                            if r1_ti.kind != "bool":
                                out_r.append([rk, "#t", _walk(rule[1], sub), _walk(rule[2], sub)])
                                continue
                    out_r.append([rk, *(_walk(a, sub) for a in rule[1:])])
                else:
                    out_r.append(_walk(rule, sub))
            return out_r
        if h == "cond":
            return [h, *[["else" if cl[0] == "else" else _walk(cl[0], env), _walk(cl[1], env)] for cl in expr[1:]]]
        if h == "case":
            return [h, _walk(expr[1], env), *[[cl[0], _walk(cl[1], env)] for cl in expr[2:]]]
        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            return [h, _walk(expr[1], env), [_walk(v, env) for v in expr[2]]]
        return [h, *(_walk(a, env) for a in expr[1:])]

    env = dict(base_env)
    return shrdlu.Program(
        arch=prog.arch,
        n=prog.n,
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        causal=prog.causal,
        nope=prog.nope,
        body=[_walk(e, env) for e in prog.body],
        macros=copy.deepcopy(prog.macros) if prog.macros else {},
        tokenizer=prog.tokenizer,
    )


def _prepare_program(prog: shrdlu.Program, *, simplify: bool) -> shrdlu.Program:
    """Optionally simplify and selectively expand macros while keeping idiomatic constructs."""
    p = _normalize_combine_arities(prog)
    if simplify:
        p = shrdlu_opt.simplify_shrdlu(
            p,
            fold_macros=True,
            dedup_bindings=True,
            prune_dead=True,
            inline_single_use_rules=True,
        )
    exp = _SelectiveMacroExpander(p.n, p.causal)
    return shrdlu.Program(
        arch=p.arch,
        n=p.n,
        vocab=p.vocab,
        out=p.out,
        readout=p.readout,
        causal=p.causal,
        nope=p.nope,
        body=[exp.expand(e) for e in p.body],
        macros=copy.deepcopy(p.macros) if p.macros else {},
        tokenizer=p.tokenizer,
    )


# --- Type, nullability, and copy-source analysis -------------------------------------------------

@dataclass
class _TypeInfo:
    kind: str = "real"        # real | bool | enum | pos | vec | logits | kernel | store
    domain: int | None = None
    nullable: bool = False
    is_tok_str: bool = False
    is_int: bool = False      # statically integer-valued (safe for exact == / < without 1e-9 tol)
    anti_kernel: bool = False
    val_info: _TypeInfo | None = None  # for store: type of stored values
    has_sparse_dist: bool = False


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int_lit(x: Any) -> bool:
    return _is_num(x) and float(x).is_integer() and abs(float(x)) < 1e9


def _fmt_num(x: int | float) -> str:
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    fx = float(x)
    if fx.is_integer() and abs(fx) < 1e9:
        return str(int(fx))
    return repr(fx)


def _unquote_tok(x: str) -> str:
    return asm.unquote_str(x)


def _is_const_atom(x: Any) -> bool:
    return (
        _is_num(x)
        or isinstance(x, bool)
        or x in ("#t", "#f")
        or shrdlu._is_sym(x)
        or shrdlu._is_char(x)
        or asm.is_str_lit(x)
        or (isinstance(x, list) and len(x) == 2 and x[0] == "quote")
    )


def _unwrap_out(tgt: Any) -> tuple[bool, Any]:
    if isinstance(tgt, list) and len(tgt) == 2 and tgt[0] == "out":
        return True, tgt[1]
    return False, tgt


def _find_copy_ident_sources(body: list[Any]) -> set[str]:
    """Find identifiers that flow into `(copy ...)` inside `(combine ...)`."""
    sources: set[str] = set()
    # Map binding name -> RHS for backward propagation through `if`/`at`/`let`
    defs: dict[str, Any] = {}
    for form in body:
        if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
            defs[str(form[1])] = form[2]

    def _mark(expr: Any) -> None:
        if isinstance(expr, str):
            if expr not in sources:
                sources.add(expr)
                if expr in defs:
                    _mark(defs[expr])
            return
        if not isinstance(expr, list) or not expr:
            return
        h = expr[0]
        if h == "if" and len(expr) == 4:
            _mark(expr[2])
            _mark(expr[3])
        elif h == "at" and len(expr) == 3:
            _mark(expr[2])
        elif h in ("let", "let*") and len(expr) >= 3:
            _mark(expr[-1])

    def _walk(expr: Any) -> None:
        if not isinstance(expr, list) or not expr:
            return
        h = expr[0]
        if h == "copy" and len(expr) >= 2:
            _mark(expr[1])
            return
        for a in expr[1:]:
            _walk(a)

    for form in body:
        _walk(form)
    return sources


def _infer_type(expr: Any, env: dict[str, _TypeInfo], prog: shrdlu.Program) -> _TypeInfo:
    """Infer static `_TypeInfo` matching `shrdlu.eval_program` semantics."""
    is_tok = prog.tokenizer is not None
    out_dim = prog.out if prog.out > 0 else None

    if expr in ("#t", "#f") or isinstance(expr, bool):
        return _TypeInfo(kind="bool", domain=2, is_int=True)
    if _is_num(expr):
        return _TypeInfo(kind="real", is_int=_is_int_lit(expr))
    if shrdlu._is_char(expr):
        return _TypeInfo(kind="enum", is_int=True)
    if asm.is_str_lit(expr):
        return _TypeInfo(kind="enum", domain=prog.vocab, is_tok_str=True, is_int=False)
    if shrdlu._is_sym(expr):
        if expr == "'none":
            return _TypeInfo(kind="enum", nullable=True, is_tok_str=is_tok, is_int=not is_tok)
        return _TypeInfo(kind="enum", is_int=True)
    if isinstance(expr, str):
        if expr in env:
            return env[expr]
        if expr == "uniform":
            return _TypeInfo(kind="kernel", anti_kernel=False)
        return _TypeInfo(kind="real")
    if not isinstance(expr, list) or not expr:
        return _TypeInfo(kind="real")

    h = expr[0]
    if h == "quote":
        sym = f"'{expr[1]}"
        return _infer_type(sym, env, prog)
    if h == "?":
        out_t = "real"
        for cl in expr[1:]:
            if isinstance(cl, list) and len(cl) >= 2 and cl[0] == "out":
                out_t = str(cl[1])
        if out_t == "logits":
            return _TypeInfo(kind="logits", domain=out_dim)
        if out_t == "bool":
            return _TypeInfo(kind="bool", domain=2, is_int=True)
        return _TypeInfo(kind="real")
    if h in ("define", "define-rep"):
        ti = _infer_type(expr[2], env, prog)
        env[str(expr[1])] = ti
        return ti
    if h == "let":
        sub = dict(env)
        for b in expr[1]:
            sub[str(b[0])] = _infer_type(b[1], env, prog)
        res = _TypeInfo()
        for e in expr[2:]:
            res = _infer_type(e, sub, prog)
        return res
    if h == "let*":
        sub = dict(env)
        for b in expr[1]:
            sub[str(b[0])] = _infer_type(b[1], sub, prog)
        res = _TypeInfo()
        for e in expr[2:]:
            res = _infer_type(e, sub, prog)
        return res
    if h in _KERNEL_HEADS:
        return _TypeInfo(kind="kernel", anti_kernel=h.startswith("-"))
    if h == "fetch":
        kt = _infer_type(expr[1], env, prog)
        vt = _infer_type(expr[2], env, prog)
        dt = _infer_type(expr[3], env, prog) if len(expr) >= 4 else None
        nullable = False
        if dt is not None and dt.nullable:
            nullable = True
        elif dt is None and vt.nullable:
            nullable = True
        has_sd = (
            not kt.anti_kernel
            and vt.kind == "enum"
            and (dt is None or dt.nullable)
        )
        is_int = vt.is_int if (vt.kind == "enum" or (kt.anti_kernel and vt.kind == "pos")) else False
        return _TypeInfo(
            kind=vt.kind,
            domain=vt.domain,
            nullable=nullable,
            is_tok_str=vt.is_tok_str,
            is_int=is_int,
            has_sparse_dist=has_sd,
        )
    if h == "gather":
        vt = _infer_type(expr[2], env, prog)
        return _TypeInfo(
            kind=vt.kind,
            domain=vt.domain,
            nullable=vt.nullable,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int,
        )
    if h == "gated-pool" or h == "hist-of" or h == "rank~":
        return _TypeInfo(kind="real")
    if h == "mean":
        vt = _infer_type(expr[1], env, prog)
        if vt.kind == "vec":
            return _TypeInfo(kind="vec", domain=vt.domain)
        return _TypeInfo(kind="real")
    if h == "max-of":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(kind=vt.kind, domain=vt.domain, is_int=vt.is_int)
    if h == "shift":
        vt = _infer_type(expr[2], env, prog)
        pt = _infer_type(expr[3], env, prog) if len(expr) >= 4 else None
        nullable = vt.nullable or (pt.nullable if pt is not None else (vt.kind in ("enum", "pos")))
        return _TypeInfo(
            kind=vt.kind,
            domain=vt.domain,
            nullable=nullable,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int,
        )
    if h in ("accum", "accum~"):
        dt = _infer_type(expr[1], env, prog)
        vt = _infer_type(expr[2], env, prog)
        out_kind = vt.kind if vt.kind != "bool" else "real"
        is_int = (h == "accum") and dt.is_int and vt.is_int and out_kind != "vec"
        return _TypeInfo(kind=out_kind, domain=vt.domain, is_int=is_int)
    if h == "prefix-sum":
        vt = _infer_type(expr[1], env, prog)
        out_kind = vt.kind if vt.kind != "bool" else "real"
        return _TypeInfo(kind=out_kind, domain=vt.domain, is_int=vt.is_int and out_kind != "vec")
    if h == "step-index":
        return _TypeInfo(kind="pos", is_int=True)
    if h == "reset-count":
        return _TypeInfo(kind="real", is_int=True)
    if h == "latch":
        vt = _infer_type(expr[2], env, prog)
        it = _infer_type(expr[3], env, prog) if len(expr) >= 4 else None
        nullable = vt.nullable or (it.nullable if it is not None else False)
        return _TypeInfo(
            kind=vt.kind if vt.kind != "bool" else "real",
            domain=vt.domain,
            nullable=nullable,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int and (it is None or it.is_int or it.nullable),
        )
    if h == "latch~":
        vt = _infer_type(expr[2], env, prog)
        return _TypeInfo(kind=vt.kind if vt.kind != "bool" else "real", domain=vt.domain)
    if h == "kv-store":
        vt = _infer_type(expr[2], env, prog)
        return _TypeInfo(kind="store", val_info=vt)
    if h == "kv-get":
        st = _infer_type(expr[1], env, prog)
        vt = st.val_info or _TypeInfo(kind="real")
        dt = _infer_type(expr[3], env, prog) if len(expr) >= 4 else None
        nullable = (dt is None) or dt.nullable
        return _TypeInfo(
            kind=vt.kind,
            domain=vt.domain,
            nullable=nullable,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int and (dt is None or dt.is_int or dt.nullable),
        )
    if h in ("toggle", "exists?", "prefix-or", "prefix-or~", "even?", "odd?", "in?"):
        return _TypeInfo(kind="bool", domain=2, is_int=True)
    if h == "scan-group":
        op = str(expr[1])
        g_dim = 6 if op == "s3-mul" else (8 if op == "d4-mul" else int(op[1:-4]))
        return _TypeInfo(kind="enum", domain=g_dim, is_int=True)
    if h == "one-hot":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(kind="vec", domain=vt.domain)
    if h == "cumsum-vec":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(kind="vec", domain=vt.domain)
    if h == "vec-ref":
        return _TypeInfo(kind="real")
    if h in ("argmax-vec", "argmin-vec"):
        vt = _infer_type(expr[1], env, prog)
        if vt.kind == "logits" and is_tok:
            return _TypeInfo(kind="enum", domain=vt.domain, nullable=True, is_tok_str=True, is_int=False)
        return _TypeInfo(kind="enum", domain=vt.domain, is_int=True)
    if h in _BIN_ARITH or h == "sq":
        args = [_infer_type(a, env, prog) for a in expr[1:]]
        for a in args:
            if a.kind == "vec":
                return _TypeInfo(kind="vec", domain=a.domain)
        if h == "-" and len(args) == 1:
            return _TypeInfo(kind=args[0].kind, domain=args[0].domain, is_int=args[0].is_int)
        all_int = h != "/" and all(a.is_int for a in args)
        return _TypeInfo(kind="real", is_int=all_int)
    if h == "abs":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(kind=vt.kind, domain=vt.domain, is_int=vt.is_int)
    if h in _CMP_OPS or h in _BOOL_OPS:
        return _TypeInfo(kind="bool", domain=2, is_int=True)
    if h in ("bin", "quantize"):
        n_bins = (len(expr[2]) + 1) if h == "bin" else (int(expr[2]) + 1)
        return _TypeInfo(kind="enum", domain=n_bins, is_int=True)
    if h == "if":
        tt = _infer_type(expr[2], env, prog)
        ft = _infer_type(expr[3], env, prog)
        dom = tt.domain if tt.domain is not None else ft.domain
        is_tok_str = tt.is_tok_str or ft.is_tok_str
        is_int = (tt.is_int or tt.nullable) and (ft.is_int or ft.nullable) and not is_tok_str
        has_sd = (tt.has_sparse_dist and ft.nullable) or (ft.has_sparse_dist and tt.nullable)
        kind = tt.kind if not tt.nullable else ft.kind
        return _TypeInfo(
            kind=kind,
            domain=dom,
            nullable=tt.nullable or ft.nullable,
            is_tok_str=is_tok_str,
            is_int=is_int,
            has_sparse_dist=has_sd,
        )
    if h == "cond":
        cts = [_infer_type(cl[1], env, prog) for cl in expr[1:]]
        first = cts[0]
        dom = next((c.domain for c in cts if c.domain is not None), None)
        nullable = any(c.nullable for c in cts)
        is_tok_str = any(c.is_tok_str for c in cts)
        is_int = all(c.is_int or c.nullable for c in cts) and not is_tok_str
        return _TypeInfo(kind=first.kind, domain=dom, nullable=nullable, is_tok_str=is_tok_str, is_int=is_int)
    if h == "case":
        cts = [_infer_type(cl[1], env, prog) for cl in expr[2:]]
        first = cts[0]
        dom = next((c.domain for c in cts if c.domain is not None), None)
        nullable = any(c.nullable for c in cts)
        is_tok_str = any(c.is_tok_str for c in cts)
        is_int = all(c.is_int or c.nullable for c in cts) and not is_tok_str
        return _TypeInfo(kind=first.kind, domain=dom, nullable=nullable, is_tok_str=is_tok_str, is_int=is_int)
    if h == "at":
        vt = _infer_type(expr[2], env, prog)
        return _TypeInfo(
            kind=vt.kind,
            domain=vt.domain,
            nullable=False,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int,
            has_sparse_dist=vt.has_sparse_dist,
        )
    if h == "out":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(
            kind=vt.kind,
            domain=out_dim,
            nullable=vt.nullable,
            is_tok_str=vt.is_tok_str,
            is_int=vt.is_int,
            has_sparse_dist=vt.has_sparse_dist,
        )
    if h == "combine":
        return _TypeInfo(kind="logits", domain=out_dim)
    if h == "scale-temp":
        vt = _infer_type(expr[1], env, prog)
        return _TypeInfo(kind=vt.kind, domain=vt.domain)
    return _TypeInfo(kind="real")


def _is_streamable_expr(expr: Any, prog: shrdlu.Program, available: set[str]) -> bool:
    """Return True if `expr` can execute in a single causal streaming loop with O(1) state."""
    if not prog.causal:
        return False
    if _is_const_atom(expr):
        return True
    if isinstance(expr, str):
        return expr in available or shrdlu._is_group_op(expr)
    if not isinstance(expr, list) or not expr:
        return True
    h = expr[0]
    if not isinstance(h, str):
        return False
    if h in ("quote", "?"):
        return True
    if h in _KERNEL_HEADS or h in ("fetch", "gated-pool", "rank~", "hist-of", "gather", "lambda"):
        return False
    if h in ("define", "define-rep"):
        return _is_streamable_expr(expr[2], prog, available)
    if h == "let":
        if not all(_is_streamable_expr(b[1], prog, available) for b in expr[1]):
            return False
        sub = available | {str(b[0]) for b in expr[1]}
        return all(_is_streamable_expr(e, prog, sub) for e in expr[2:])
    if h == "let*":
        sub = set(available)
        for b in expr[1]:
            if not _is_streamable_expr(b[1], prog, sub):
                return False
            sub.add(str(b[0]))
        return all(_is_streamable_expr(e, prog, sub) for e in expr[2:])
    if h == "cond":
        return all(
            (cl[0] == "else" or _is_streamable_expr(cl[0], prog, available))
            and _is_streamable_expr(cl[1], prog, available)
            for cl in expr[1:]
        )
    if h == "case":
        return _is_streamable_expr(expr[1], prog, available) and all(
            _is_streamable_expr(cl[1], prog, available) for cl in expr[2:]
        )
    if h == "shift":
        if not _is_int_lit(expr[1]):
            return False
        return all(_is_streamable_expr(a, prog, available) for a in expr[2:])
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        return _is_streamable_expr(expr[1], prog, available) and all(
            _is_streamable_expr(v, prog, available) for v in expr[2]
        )
    if h == "bin" and len(expr) == 3 and isinstance(expr[2], list):
        return _is_streamable_expr(expr[1], prog, available) and all(
            _is_streamable_expr(c, prog, available) for c in expr[2]
        )
    if h == "out" and len(expr) == 2:
        if shrdlu._is_target_list(expr[1]):
            return all(_is_streamable_expr(v, prog, available) for v in expr[1])
        return _is_streamable_expr(expr[1], prog, available)
    if h == "combine":
        sub = set(available) | {"out"}
        for r in expr[1:]:
            if isinstance(r, list) and r and r[0] == "?":
                continue
            if isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                if not _is_streamable_expr(r[1], prog, sub):
                    return False
                _, inner = _unwrap_out(r[2])
                if shrdlu._is_target_list(inner):
                    if not all(_is_streamable_expr(v, prog, sub) for v in inner):
                        return False
                elif not _is_streamable_expr(r[2], prog, sub):
                    return False
                if len(r) == 4 and not _is_streamable_expr(r[3], prog, sub):
                    return False
                continue
            if not _is_streamable_expr(r, prog, sub):
                return False
        return True
    if h == "scan-group":
        return all(_is_streamable_expr(a, prog, available) for a in expr[2:])
    return all(_is_streamable_expr(a, prog, available) for a in expr[1:])


# --- Name & constant hoisting registry -----------------------------------------------------------

def _strip_outer_parens(s: str) -> str:
    """Remove redundant balanced outer parentheses around a single expression."""
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def _fmt_signed_add(val: float) -> str:
    """Format `+ w` or `- |w|` cleanly without `+ -w`."""
    if val < 0:
        return f"- {repr(abs(float(val)))}"
    return f"+ {repr(float(val))}"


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


def _const_slug(vals: list[Any], prefix: str) -> str:
    parts: list[str] = []
    for v in vals[:3]:
        if isinstance(v, str):
            w = re.sub(r"[^0-9a-zA-Z]+", "_", v).strip("_").upper()
            if not w:
                w = f"U{ord(v[0])}" if len(v) == 1 else "SYM"
            parts.append(w[:12])
        elif v is None:
            parts.append("NONE")
        else:
            parts.append(str(v).replace("-", "M").replace(".", "P"))
    if len(vals) > 3:
        parts.append(f"N{len(vals)}")
    slug = "_".join(parts) if parts else "EMPTY"
    return f"{prefix}_{slug}"


class _CodeCtx:
    """Tracks hoisted constants, helper functions, imports, and identifier allocation."""

    def __init__(self, prog: shrdlu.Program) -> None:
        self.prog = prog
        self.imports: set[str] = set()
        self.constants: list[tuple[str, str]] = []          # (NAME, "NAME = ...")
        self._const_by_key: dict[tuple[Any, ...], str] = {}
        self.used_consts: set[str] = set()
        self.used_locals: set[str] = set(_RESERVED_IDENTS)
        self.helpers: list[str] = []
        self._helper_set: set[str] = set()
        self.rule_tables: list[str] = []
        self._tmp_id = 0
        self._rule_tbl_id = 0
        self.out_dim = prog.out if prog.out > 0 else 0
        self.is_tok = prog.tokenizer is not None

    def alloc_local(self, raw: str, *, prefer_exact: bool = False) -> str:
        base = raw if prefer_exact and raw.isidentifier() and raw not in _RESERVED_IDENTS else _raw_sanitize(raw)
        if base in _RESERVED_IDENTS:
            base = base + "_"
        cand = base
        idx = 2
        while cand in self.used_locals or cand in self.used_consts:
            cand = f"{base}_{idx}"
            idx += 1
        self.used_locals.add(cand)
        return cand

    def fresh_tmp(self, prefix: str = "_v") -> str:
        while True:
            self._tmp_id += 1
            cand = f"{prefix}{self._tmp_id}"
            if cand not in self.used_locals and cand not in self.used_consts:
                self.used_locals.add(cand)
                return cand

    def _alloc_const(self, preferred: str) -> str:
        cand = preferred
        idx = 2
        while cand in self.used_consts or cand in self.used_locals or cand in _RESERVED_IDENTS:
            cand = f"{preferred}_{idx}"
            idx += 1
        self.used_consts.add(cand)
        return cand

    def hoist_sym(self, sym: str) -> str:
        if sym == "'none":
            return "None"
        if sym in _DEFAULT_SYM_CONSTS:
            cname, val = _DEFAULT_SYM_CONSTS[sym]
            key = ("sym", sym)
            if key not in self._const_by_key:
                actual = self._alloc_const(cname)
                self._const_by_key[key] = actual
                self.constants.append((actual, f"{actual} = {val}"))
            return self._const_by_key[key]
        val = max(0, self.out_dim - 1) if self.out_dim > 0 else 0
        return str(val)

    def py_const_val(self, expr: Any) -> Any:
        if expr == "#t" or expr is True:
            return True
        if expr == "#f" or expr is False:
            return False
        if _is_num(expr):
            return int(expr) if _is_int_lit(expr) else float(expr)
        if shrdlu._is_char(expr):
            return shrdlu._char_code(expr)
        if asm.is_str_lit(expr):
            return _unquote_tok(expr)
        if shrdlu._is_sym(expr):
            if expr == "'none":
                return None
            if expr in _DEFAULT_SYM_CONSTS:
                return _DEFAULT_SYM_CONSTS[expr][1]
            return max(0, self.out_dim - 1) if self.out_dim > 0 else 0
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "quote":
            return self.py_const_val(f"'{expr[1]}")
        raise ValueError(f"not a constant atom: {expr!r}")

    def hoist_frozenset(self, vals: list[Any]) -> str:
        py_vals = list(dict.fromkeys(vals))
        key = ("frozenset", tuple((type(v).__name__, v) for v in py_vals))
        if key in self._const_by_key:
            return self._const_by_key[key]
        is_str = any(isinstance(v, str) for v in py_vals)
        cname = self._alloc_const(_const_slug(py_vals, "TOK" if is_str else "SET"))
        items = ", ".join(repr(v) for v in py_vals)
        self._const_by_key[key] = cname
        self.constants.append((cname, f"{cname} = frozenset({{{items}}})"))
        return cname

    def hoist_targets(self, vals: list[Any]) -> str:
        key = ("targets", tuple((type(v).__name__, v) for v in vals))
        if key in self._const_by_key:
            return self._const_by_key[key]
        cname = self._alloc_const(_const_slug(vals, "TGT"))
        if len(vals) == 1:
            lit = f"({repr(vals[0])},)"
        else:
            lit = "(" + ", ".join(repr(v) for v in vals) + ")"
        self._const_by_key[key] = cname
        self.constants.append((cname, f"{cname} = {lit}"))
        return cname

    def hoist_cuts(self, cuts: list[float]) -> str:
        key = ("cuts", tuple(cuts))
        if key in self._const_by_key:
            return self._const_by_key[key]
        cname = self._alloc_const("CUTS")
        if len(cuts) == 1:
            lit = f"({_fmt_num(cuts[0])},)"
        else:
            lit = "(" + ", ".join(_fmt_num(c) for c in cuts) + ")"
        self._const_by_key[key] = cname
        self.constants.append((cname, f"{cname} = {lit}"))
        return cname

    def hoist_group_table(self, op: str) -> str:
        key = ("group", op)
        if key in self._const_by_key:
            return self._const_by_key[key]
        if op == "s3-mul":
            cname = self._alloc_const("S3_MUL")
            rows = ",\n".join(f"    {row!r}" for row in _S3_TABLE_PY)
            self._const_by_key[key] = cname
            self.constants.append((cname, f"{cname}: tuple[tuple[int, ...], ...] = (\n{rows},\n)"))
            return cname
        if op == "d4-mul":
            cname = self._alloc_const("D4_MUL")
            rows = ",\n".join(f"    {row!r}" for row in _D4_TABLE_PY)
            self._const_by_key[key] = cname
            self.constants.append((cname, f"{cname}: tuple[tuple[int, ...], ...] = (\n{rows},\n)"))
            return cname
        raise ValueError(f"unsupported table group op: {op!r}")

    def need_helper(self, name: str) -> None:
        if name in self._helper_set:
            return
        self._helper_set.add(name)
        if name == "sigmoid":
            self.imports.add("import math")
            self.helpers.append(
                "def _sigmoid(x: float) -> float:\n"
                "    if x >= 0.0:\n"
                "        return 1.0 / (1.0 + math.exp(-x))\n"
                "    ex = math.exp(x)\n"
                "    return ex / (1.0 + ex)"
            )
        elif name == "soft_rank":
            self.need_helper("sigmoid")
            self.helpers.append(
                "def _soft_rank(vals: list[float], causal: bool, tau: float = 0.01) -> list[float]:\n"
                "    n = len(vals)\n"
                "    out: list[float] = []\n"
                "    for i, vi in enumerate(vals):\n"
                "        stop = i if causal else n\n"
                "        s = 0.0\n"
                "        for j in range(stop):\n"
                "            if j != i:\n"
                "                s += _sigmoid((vals[j] - vi) / tau)\n"
                "        out.append(s)\n"
                "    return out"
            )
        elif name == "hist_of":
            self.helpers.append(
                "def _hist_of(vals: list[Any], causal: bool) -> list[float]:\n"
                "    n = len(vals)\n"
                "    if causal:\n"
                "        counts: dict[Any, int] = {}\n"
                "        out: list[float] = []\n"
                "        for i, v in enumerate(vals):\n"
                "            c = counts.get(v, 0) + 1\n"
                "            counts[v] = c\n"
                "            out.append(c / (i + 1))\n"
                "        return out\n"
                "    counts = {}\n"
                "    for v in vals:\n"
                "        counts[v] = counts.get(v, 0) + 1\n"
                "    return [counts[v] / n for v in vals]"
            )
        elif name == "uniform_weights":
            self.helpers.append(
                "def _uniform_weights(n: int, causal: bool) -> tuple[list[list[float]], list[bool]]:\n"
                "    if causal:\n"
                "        w = [[1.0 / (i + 1) if j <= i else 0.0 for j in range(n)] for i in range(n)]\n"
                "    else:\n"
                "        inv = 1.0 / n if n > 0 else 0.0\n"
                "        w = [[inv] * n for _ in range(n)]\n"
                "    return w, [True] * n"
            )
        elif name == "ema_weights":
            self.imports.add("import math")
            self.helpers.append(
                "def _ema_weights(n: int, lam: float) -> tuple[list[list[float]], list[bool]]:\n"
                "    weights: list[list[float]] = []\n"
                "    for i in range(n):\n"
                "        scores = [-lam * (i - j) for j in range(i + 1)]\n"
                "        mx = max(scores)\n"
                "        exps = [math.exp(s - mx) for s in scores]\n"
                "        denom = sum(exps)\n"
                "        row = [e / denom for e in exps] + [0.0] * (n - i - 1)\n"
                "        weights.append(row)\n"
                "    return weights, [True] * n"
            )
        elif name == "hard_select":
            self.helpers.append(
                "def _hard_select(\n"
                "    n: int,\n"
                "    causal: bool,\n"
                "    score_fn: Callable[[int, int], float],\n"
                "    valid_fn: Callable[[int, int], bool] | None = None,\n"
                ") -> tuple[list[list[float]], list[bool]]:\n"
                "    weights: list[list[float]] = []\n"
                "    has_match: list[bool] = []\n"
                "    for i in range(n):\n"
                "        stop = i + 1 if causal else n\n"
                "        valid = [j for j in range(stop) if valid_fn is None or valid_fn(i, j)]\n"
                "        if not valid:\n"
                "            weights.append([0.0] * n)\n"
                "            has_match.append(False)\n"
                "            continue\n"
                "        scs = {j: score_fn(i, j) for j in valid}\n"
                "        mx = max(scs.values())\n"
                "        top = [j for j in valid if scs[j] >= mx - 1e-7]\n"
                "        w_val = 1.0 / len(top)\n"
                "        row = [0.0] * n\n"
                "        for j in top:\n"
                "            row[j] = w_val\n"
                "        weights.append(row)\n"
                "        has_match.append(True)\n"
                "    return weights, has_match"
            )
        elif name == "anti_select":
            self.helpers.append(
                "def _anti_select(\n"
                "    n: int,\n"
                "    causal: bool,\n"
                "    score_fn: Callable[[int, int], float],\n"
                "    valid_fn: Callable[[int, int], bool] | None = None,\n"
                ") -> tuple[list[list[float]], list[bool]]:\n"
                "    weights: list[list[float]] = []\n"
                "    has_match: list[bool] = []\n"
                "    for i in range(n):\n"
                "        stop = i + 1 if causal else n\n"
                "        valid = [j for j in range(stop) if valid_fn is None or valid_fn(i, j)]\n"
                "        if not valid:\n"
                "            weights.append([0.0] * n)\n"
                "            has_match.append(False)\n"
                "            continue\n"
                "        scs = {j: score_fn(i, j) for j in valid}\n"
                "        mx = max(scs.values())\n"
                "        top = {j for j in valid if scs[j] >= mx - 1e-7}\n"
                "        other = [j for j in valid if j not in top]\n"
                "        chosen = other if other else valid\n"
                "        w_val = 1.0 / len(chosen)\n"
                "        row = [0.0] * n\n"
                "        for j in chosen:\n"
                "            row[j] = w_val\n"
                "        weights.append(row)\n"
                "        has_match.append(True)\n"
                "    return weights, has_match"
            )
        elif name == "soft_select":
            self.imports.add("import math")
            self.helpers.append(
                "def _soft_select(\n"
                "    n: int,\n"
                "    causal: bool,\n"
                "    score_fn: Callable[[int, int], float],\n"
                "    valid_fn: Callable[[int, int], bool] | None = None,\n"
                "    temp: float = 1.0,\n"
                "    anti: bool = False,\n"
                ") -> tuple[list[list[float]], list[bool]]:\n"
                "    t_eff = max(1e-6, float(temp))\n"
                "    sign = -1.0 if anti else 1.0\n"
                "    weights: list[list[float]] = []\n"
                "    has_match: list[bool] = []\n"
                "    for i in range(n):\n"
                "        stop = i + 1 if causal else n\n"
                "        valid = [j for j in range(stop) if valid_fn is None or valid_fn(i, j)]\n"
                "        if not valid:\n"
                "            weights.append([0.0] * n)\n"
                "            has_match.append(False)\n"
                "            continue\n"
                "        scs = [sign * score_fn(i, j) / t_eff for j in valid]\n"
                "        mx = max(scs)\n"
                "        exps = [math.exp(s - mx) for s in scs]\n"
                "        denom = sum(exps)\n"
                "        row = [0.0] * n\n"
                "        for j, e in zip(valid, exps):\n"
                "            row[j] = e / denom\n"
                "        weights.append(row)\n"
                "        has_match.append(True)\n"
                "    return weights, has_match"
            )
        elif name == "lex_select":
            self.helpers.append(
                "def _lex_select(\n"
                "    n: int,\n"
                "    causal: bool,\n"
                "    stages: list[tuple[Callable[[int, int], float], Callable[[int, int], bool] | None]],\n"
                ") -> tuple[list[list[float]], list[bool]]:\n"
                "    weights: list[list[float]] = []\n"
                "    has_match: list[bool] = []\n"
                "    for i in range(n):\n"
                "        cur = list(range(i + 1 if causal else n))\n"
                "        for score_fn, valid_fn in stages:\n"
                "            if valid_fn is not None:\n"
                "                cur = [j for j in cur if valid_fn(i, j)]\n"
                "            if not cur:\n"
                "                break\n"
                "            scs = {j: score_fn(i, j) for j in cur}\n"
                "            mx = max(scs.values())\n"
                "            cur = [j for j in cur if scs[j] >= mx - 1e-7]\n"
                "        if not cur:\n"
                "            weights.append([0.0] * n)\n"
                "            has_match.append(False)\n"
                "        else:\n"
                "            w_val = 1.0 / len(cur)\n"
                "            row = [0.0] * n\n"
                "            for j in cur:\n"
                "                row[j] = w_val\n"
                "            weights.append(row)\n"
                "            has_match.append(True)\n"
                "    return weights, has_match"
            )
        elif name == "fetch_scalar":
            self.helpers.append(
                "def _fetch_scalar(\n"
                "    weights: list[list[float]],\n"
                "    has_match: list[bool],\n"
                "    vals: list[Any],\n"
                "    default: list[Any] | None = None,\n"
                "    anti: bool = False,\n"
                ") -> list[Any]:\n"
                "    sign = -1.0 if anti else 1.0\n"
                "    out: list[Any] = []\n"
                "    for i, row in enumerate(weights):\n"
                "        if not has_match[i] and default is not None:\n"
                "            out.append(default[i])\n"
                "            continue\n"
                "        none_mass = sum(w for w, v in zip(row, vals) if v is None)\n"
                "        if none_mass > 0.5 and (default is None or default[i] is not None):\n"
                "            out.append(None)\n"
                "            continue\n"
                "        acc = sum(w * (0.0 if v is None else float(v)) for w, v in zip(row, vals))\n"
                "        out.append(sign * acc)\n"
                "    return out"
            )
        elif name == "fetch_vec":
            self.helpers.append(
                "def _fetch_vec(\n"
                "    weights: list[list[float]],\n"
                "    has_match: list[bool],\n"
                "    vals: list[list[float]],\n"
                "    default: list[Any] | None = None,\n"
                "    anti: bool = False,\n"
                ") -> list[list[float]]:\n"
                "    sign = -1.0 if anti else 1.0\n"
                "    dim = len(vals[0]) if vals else 0\n"
                "    out: list[list[float]] = []\n"
                "    for i, row in enumerate(weights):\n"
                "        if not has_match[i] and default is not None:\n"
                "            dv = default[i]\n"
                "            out.append(list(dv) if isinstance(dv, list) else [float(dv)] * dim)\n"
                "            continue\n"
                "        acc = [0.0] * dim\n"
                "        for w, vj in zip(row, vals):\n"
                "            if w:\n"
                "                sw = sign * w\n"
                "                for k in range(dim):\n"
                "                    acc[k] += sw * vj[k]\n"
                "        out.append(acc)\n"
                "    return out"
            )
        elif name == "fetch_enum":
            self.helpers.append(
                "def _fetch_enum(\n"
                "    weights: list[list[float]],\n"
                "    has_match: list[bool],\n"
                "    vals: list[Any],\n"
                "    default: list[Any] | None = None,\n"
                ") -> list[Any]:\n"
                "    out: list[Any] = []\n"
                "    for i, row in enumerate(weights):\n"
                "        if not has_match[i] and default is not None:\n"
                "            out.append(default[i])\n"
                "            continue\n"
                "        best_j = 0\n"
                "        best_s = -1.0\n"
                "        for j, (w, v) in enumerate(zip(row, vals)):\n"
                "            s = (0.0 if v is None else w) + j * 1e-12\n"
                "            if s > best_s:\n"
                "                best_s = s\n"
                "                best_j = j\n"
                "        out.append(vals[best_j])\n"
                "    return out"
            )
        elif name == "fetch_enum_dist":
            self.helpers.append(
                "def _fetch_enum_dist(\n"
                "    weights: list[list[float]],\n"
                "    has_match: list[bool],\n"
                "    vals: list[Any],\n"
                "    default_is_none: bool = True,\n"
                ") -> list[dict[Any, float]]:\n"
                "    dists: list[dict[Any, float]] = []\n"
                "    for i, row in enumerate(weights):\n"
                "        d: dict[Any, float] = {}\n"
                "        if has_match[i] or not default_is_none:\n"
                "            for w, v in zip(row, vals):\n"
                "                if w and v is not None:\n"
                "                    d[v] = d.get(v, 0.0) + w\n"
                "        dists.append(d)\n"
                "    return dists"
            )
        elif name == "anti_fetch_enum":
            self.helpers.append(
                "def _anti_fetch_enum(\n"
                "    weights: list[list[float]],\n"
                "    has_match: list[bool],\n"
                "    vals: list[Any],\n"
                "    domain: int | None,\n"
                "    default: list[Any] | None = None,\n"
                ") -> list[Any]:\n"
                "    out: list[Any] = []\n"
                "    for i, row in enumerate(weights):\n"
                "        if not has_match[i] and default is not None:\n"
                "            out.append(default[i])\n"
                "            continue\n"
                "        if domain is not None and domain <= 1024:\n"
                "            scores = [0.0] * domain\n"
                "            for w, v in zip(row, vals):\n"
                "                idx = max(0, min(domain - 1, int(v)))\n"
                "                scores[idx] -= w\n"
                "            out.append(max(range(domain), key=scores.__getitem__))\n"
                "        else:\n"
                "            best_j = min(range(len(row)), key=lambda j: row[j] - j * 1e-12)\n"
                "            out.append(vals[best_j])\n"
                "    return out"
            )
        elif name == "cumsum_vec":
            self.helpers.append(
                "def _cumsum_vec(vec: list[float]) -> list[float]:\n"
                "    acc = 0.0\n"
                "    out: list[float] = []\n"
                "    for v in vec:\n"
                "        acc += v\n"
                "        out.append(acc)\n"
                "    return out"
            )
        elif name == "argmax_logits":
            self.helpers.append(
                "def _argmax_logits(logits: dict[Any, float]) -> Any:\n"
                "    best_k: Any = None\n"
                "    best_v = 0.0\n"
                "    for k, v in logits.items():\n"
                "        if v > best_v:\n"
                "            best_v = v\n"
                "            best_k = k\n"
                "    return best_k"
            )
        elif name == "rule_dict":
            self.imports.add("from dataclasses import dataclass")
            self.imports.add("from typing import Any, Callable")
            self.helpers.append(
                "@dataclass(frozen=True)\n"
                "class Rule:\n"
                "    when: Callable[..., bool | float]\n"
                "    targets: tuple[Any, ...]\n"
                "    weight: float\n\n"
                "def _apply_rules(logits: dict[Any, float], rules: tuple[Rule, ...], *args: Any) -> None:\n"
                "    for r in rules:\n"
                "        c = r.when(*args)\n"
                "        if not c:\n"
                "            continue\n"
                "        delta = r.weight if c is True else r.weight * float(c)\n"
                "        for tgt in r.targets:\n"
                "            logits[tgt] = logits.get(tgt, 0.0) + delta"
            )
        elif name == "rule_list":
            self.imports.add("from dataclasses import dataclass")
            self.imports.add("from typing import Any, Callable")
            self.helpers.append(
                "@dataclass(frozen=True)\n"
                "class Rule:\n"
                "    when: Callable[..., bool | float]\n"
                "    targets: tuple[int, ...]\n"
                "    weight: float\n\n"
                "def _apply_rules(logits: list[float], rules: tuple[Rule, ...], *args: Any) -> None:\n"
                "    for r in rules:\n"
                "        c = r.when(*args)\n"
                "        if not c:\n"
                "            continue\n"
                "        delta = r.weight if c is True else r.weight * float(c)\n"
                "        for tgt in r.targets:\n"
                "            logits[tgt] += delta"
            )
        elif name == "opaque_hole":
            self.imports.add("from typing import Any")
            self.helpers.append(
                "def opaque_hole(*, inputs: tuple[Any, ...], out_type: str = \"real\") -> Any:\n"
                "    \"\"\"Honest placeholder for unlifted shrdlu `(?)` capacity (zero hidden weights).\"\"\"\n"
                "    if out_type == \"logits\":\n"
                "        return {}\n"
                "    return 0.0"
            )


# --- Scalar / elementwise expression emitter (shared by streaming & sequence modes) --------------

def _format_type_annotation(ti: _TypeInfo, is_tok: bool) -> str:
    if ti.kind == "store":
        return "dict[Any, Any]"
    if ti.kind == "logits":
        return "dict[Any, float]" if is_tok else "list[float]"
    if ti.kind == "vec":
        return "list[float]"
    if ti.kind == "bool":
        return "bool | None" if ti.nullable else "bool"
    if ti.is_tok_str:
        return "str | None" if ti.nullable else "str"
    if ti.is_int or ti.kind in ("enum", "pos"):
        return "int | None" if ti.nullable else "int"
    return "float | None" if ti.nullable else "float"


def _tok_pred_info(expr: Any) -> tuple[str, list[Any]] | None:
    """If `expr` is `(= v c)` or `(in? v (c1 ...))` with constant atoms on identifier `v`, return `(v, vals)`."""
    if not isinstance(expr, list) or len(expr) != 3:
        return None
    h, lhs, rhs = expr[0], expr[1], expr[2]
    if not isinstance(lhs, str) or _is_const_atom(lhs):
        return None
    if h == "=" and _is_const_atom(rhs):
        return (lhs, [rhs])
    if h == "in?" and isinstance(rhs, list) and rhs and all(_is_const_atom(v) for v in rhs):
        return (lhs, list(rhs))
    return None


class _Detranspiler:
    """Lowers a prepared `shrdlu.Program` into clean, standalone Python 3 source."""

    def __init__(
        self,
        prog: shrdlu.Program,
        *,
        func_name: str = "run",
        include_decorator: bool = True,
        glosses: dict[str, str] | None = None,
        harden: bool = False,
    ) -> None:
        self.prog = prog
        self.func_name = func_name
        self.include_decorator = include_decorator
        self.glosses = glosses or {}
        self.harden = harden
        self.ctx = _CodeCtx(prog)
        self.copy_sources = _find_copy_ident_sources(prog.body)
        self.base_types: dict[str, _TypeInfo] = {
            "n": _TypeInfo(kind="real", is_int=True),
        }
        if prog.vocab is not None or prog.tokenizer is not None:
            self.base_types["in"] = _TypeInfo(
                kind="enum",
                domain=prog.vocab,
                is_tok_str=prog.tokenizer is not None,
                is_int=prog.tokenizer is None,
            )
        else:
            self.base_types["x"] = _TypeInfo(kind="real", is_int=False)
        if not prog.nope:
            self.base_types["pos"] = _TypeInfo(kind="pos", domain=prog.n, is_int=True)

    # --- Literal & scalar expression emission (evaluated at one timestep) ---

    def _emit_const(self, expr: Any) -> tuple[str, _TypeInfo]:
        if expr == "#t" or expr is True:
            return "True", _TypeInfo(kind="bool", domain=2, is_int=True)
        if expr == "#f" or expr is False:
            return "False", _TypeInfo(kind="bool", domain=2, is_int=True)
        if _is_num(expr):
            return _fmt_num(expr), _TypeInfo(kind="real", is_int=_is_int_lit(expr))
        if shrdlu._is_char(expr):
            return str(shrdlu._char_code(expr)), _TypeInfo(kind="enum", is_int=True)
        if asm.is_str_lit(expr):
            return repr(_unquote_tok(expr)), _TypeInfo(kind="enum", domain=self.prog.vocab, is_tok_str=True)
        if shrdlu._is_sym(expr):
            if expr == "'none":
                return "None", _TypeInfo(kind="enum", nullable=True, is_tok_str=self.ctx.is_tok, is_int=not self.ctx.is_tok)
            return self.ctx.hoist_sym(expr), _TypeInfo(kind="enum", is_int=True)
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "quote":
            return self._emit_const(f"'{expr[1]}")
        raise ValueError(f"expected constant, got {expr!r}")

    def _emit_cmp_pair(
        self,
        op: str,
        ae: str,
        at: _TypeInfo,
        be: str,
        bt: _TypeInfo,
    ) -> str:
        """Emit one comparison pair matching `shrdlu.eval_program` nullability & float tolerances."""
        exact_eq = (at.is_int and bt.is_int) or at.is_tok_str or bt.is_tok_str or at.kind == "bool" or bt.kind == "bool"
        a_none_lit = ae == "None"
        b_none_lit = be == "None"
        if op == "=":
            if a_none_lit and b_none_lit:
                return "True"
            if a_none_lit:
                return f"({be} is None)"
            if b_none_lit:
                return f"({ae} is None)"
            if exact_eq:
                return f"({ae} == {be})"
            if at.nullable or bt.nullable:
                return f"(({ae} is None and {be} is None) or ({ae} is not None and {be} is not None and abs({ae} - {be}) < 1e-6))"
            return f"(abs({ae} - {be}) < 1e-6)"
        if op == "<>":
            if a_none_lit and b_none_lit:
                return "False"
            if a_none_lit:
                return f"({be} is not None)"
            if b_none_lit:
                return f"({ae} is not None)"
            if exact_eq:
                return f"({ae} != {be})"
            if at.nullable or bt.nullable:
                return f"(({ae} is None) != ({be} is None) or ({ae} is not None and {be} is not None and abs({ae} - {be}) >= 1e-6))"
            return f"(abs({ae} - {be}) >= 1e-6)"
        # Ordering comparisons: None always returns False
        if a_none_lit or b_none_lit:
            return "False"
        exact_ord = at.is_int and bt.is_int
        if exact_ord:
            cmp_s = f"{ae} {op} {be}"
        elif op == "<":
            cmp_s = f"{ae} < {be} - 1e-9"
        elif op == "<=":
            cmp_s = f"{ae} <= {be} + 1e-9"
        elif op == ">":
            cmp_s = f"{ae} > {be} + 1e-9"
        else:
            cmp_s = f"{ae} >= {be} - 1e-9"
        guards: list[str] = []
        if at.nullable:
            guards.append(f"{ae} is not None")
        if bt.nullable:
            guards.append(f"{be} is not None")
        if guards:
            return "(" + " and ".join(guards + [cmp_s]) + ")"
        return f"({cmp_s})"

    def _safe_num(self, expr_s: str, ti: _TypeInfo) -> str:
        if ti.nullable:
            return f"(0 if {expr_s} is None else {expr_s})"
        return expr_s

    def _as_bool_expr(self, expr_s: str, ti: _TypeInfo) -> str:
        if ti.kind == "bool" and not ti.nullable:
            return expr_s
        if ti.nullable:
            return f"({expr_s} is not None and {expr_s} > 0.5)"
        return f"({expr_s} > 0.5)"

    def _emit_step_expr(
        self,
        expr: Any,
        vmap: dict[str, str],
        tmap: dict[str, _TypeInfo],
        stmts: list[str],
        state_inits: list[str] | None = None,
        post_updates: list[str] | None = None,
        store_map: dict[str, tuple[str, _TypeInfo]] | None = None,
        dist_map: dict[str, str] | None = None,
        *,
        in_loop: bool = True,
        target_var: str | None = None,
    ) -> tuple[str, _TypeInfo]:
        """Emit Python statements+expression for a single timestep (inside a loop)."""
        if _is_const_atom(expr):
            return self._emit_const(expr)
        if isinstance(expr, str):
            return vmap[expr], tmap[expr]
        if not isinstance(expr, list) or not expr:
            return "0.0", _TypeInfo(kind="real")

        h = expr[0]
        if h == "quote":
            return self._emit_const(expr)

        if h == "?":
            self.ctx.need_helper("opaque_hole")
            in_names: list[str] = []
            out_t = "real"
            for cl in expr[1:]:
                if isinstance(cl, list) and cl:
                    if cl[0] == "in":
                        in_names.extend(vmap[str(s)] for s in cl[1:] if str(s) in vmap)
                    elif cl[0] == "out" and len(cl) >= 2:
                        out_t = str(cl[1])
            inp_tup = f"({in_names[0]},)" if len(in_names) == 1 else f"({', '.join(in_names)})"
            ti = _infer_type(expr, tmap, self.prog)
            return f"opaque_hole(inputs={inp_tup}, out_type={out_t!r})", ti

        if h == "let":
            sub_v = dict(vmap)
            sub_t = dict(tmap)
            bound: list[tuple[str, str, _TypeInfo]] = []
            for b in expr[1]:
                b_raw = str(b[0])
                b_var = self.ctx.alloc_local(b_raw)
                rhs_s, rhs_t = self._emit_step_expr(
                    b[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                stmts.append(f"{b_var} = {rhs_s}")
                bound.append((b_raw, b_var, rhs_t))
            for b_raw, b_var, rhs_t in bound:
                sub_v[b_raw] = b_var
                sub_t[b_raw] = rhs_t
            res_s, res_t = "0.0", _TypeInfo()
            for e in expr[2:]:
                res_s, res_t = self._emit_step_expr(
                    e, sub_v, sub_t, stmts, state_inits, post_updates, store_map, dist_map,
                    in_loop=in_loop, target_var=target_var,
                )
            return res_s, res_t

        if h == "let*":
            sub_v = dict(vmap)
            sub_t = dict(tmap)
            for b in expr[1]:
                b_raw = str(b[0])
                b_var = self.ctx.alloc_local(b_raw)
                rhs_s, rhs_t = self._emit_step_expr(
                    b[1], sub_v, sub_t, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                stmts.append(f"{b_var} = {rhs_s}")
                sub_v[b_raw] = b_var
                sub_t[b_raw] = rhs_t
            res_s, res_t = "0.0", _TypeInfo()
            for e in expr[2:]:
                res_s, res_t = self._emit_step_expr(
                    e, sub_v, sub_t, stmts, state_inits, post_updates, store_map, dist_map,
                    in_loop=in_loop, target_var=target_var,
                )
            return res_s, res_t

        # --- Causal streaming recurrences ---
        if h == "step-index":
            return "t", _TypeInfo(kind="pos", is_int=True)

        if h == "shift":
            assert state_inits is not None and post_updates is not None
            k = int(float(expr[1]))
            if k <= 0:
                return self._emit_step_expr(
                    expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
            has_pad = len(expr) >= 4
            # Fast idiomatic direct indexing on input sequence (`tokens[t - k] if t >= k else ...`)
            if isinstance(expr[2], str) and expr[2] in ("in", "x") and expr[2] in vmap:
                seq_name = "tokens" if expr[2] == "in" else "xs"
                vt = tmap[expr[2]]
                if has_pad:
                    pad_s, pad_t = self._emit_step_expr(
                        expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                    )
                    res_t = _TypeInfo(
                        kind=vt.kind, domain=vt.domain, nullable=vt.nullable or pad_t.nullable,
                        is_tok_str=vt.is_tok_str, is_int=vt.is_int and (pad_t.is_int or pad_t.nullable),
                    )
                else:
                    pad_s = "None" if vt.kind in ("enum", "pos") else "0.0"
                    res_t = _TypeInfo(
                        kind=vt.kind, domain=vt.domain, nullable=vt.nullable or (vt.kind in ("enum", "pos")),
                        is_tok_str=vt.is_tok_str, is_int=vt.is_int,
                    )
                return f"({seq_name}[t - {k}] if t >= {k} else {pad_s})", res_t

            val_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            default_pad = "None" if vt.kind in ("enum", "pos") else ("False" if vt.kind == "bool" else "0.0")
            if has_pad:
                pad_s, pad_t = self._emit_step_expr(
                    expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                nullable = vt.nullable or pad_t.nullable
            else:
                pad_s = default_pad
                nullable = vt.nullable or (vt.kind in ("enum", "pos"))
            res_t = _TypeInfo(kind=vt.kind, domain=vt.domain, nullable=nullable, is_tok_str=vt.is_tok_str, is_int=vt.is_int)
            if k == 1:
                buf = self.ctx.alloc_local("prev")
                state_inits.append(f"{buf}: {_format_type_annotation(res_t, self.ctx.is_tok)} = {default_pad}")
                out_v = self.ctx.fresh_tmp("_sh")
                stmts.append(f"{out_v} = {pad_s} if t < 1 else {buf}")
                post_updates.append(f"{buf} = {val_s}")
                return out_v, res_t
            buf = self.ctx.alloc_local(f"hist_{k}")
            state_inits.append(f"{buf} = [{default_pad}] * {k}")
            out_v = self.ctx.fresh_tmp("_sh")
            stmts.append(f"{out_v} = {pad_s} if t < {k} else {buf}[0]")
            post_updates.append(f"{buf}.pop(0)")
            post_updates.append(f"{buf}.append({val_s})")
            return out_v, res_t

        if h == "prefix-sum":
            assert state_inits is not None
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            st = target_var or self.ctx.alloc_local("acc")
            if vt.kind == "vec":
                dom = vt.domain or self.ctx.out_dim or 1
                state_inits.append(f"{st} = [0.0] * {dom}")
                stmts.append(f"{st} = [_a + _b for _a, _b in zip({st}, {val_s})]")
                return st, _TypeInfo(kind="vec", domain=vt.domain)
            val_n = self._safe_num(val_s, vt)
            if vt.is_int:
                state_inits.append(f"{st} = 0")
                stmts.append(f"{st} += {val_n}")
                return st, _TypeInfo(kind="real", is_int=True)
            state_inits.append(f"{st} = 0.0")
            stmts.append(f"{st} += {val_n}")
            return st, _TypeInfo(kind="real")

        if h in ("accum", "accum~"):
            assert state_inits is not None
            dec_s, dt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            val_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            st = target_var or self.ctx.alloc_local("state")
            is_one = _is_num(expr[1]) and float(expr[1]) == 1.0
            is_zero = _is_num(expr[1]) and float(expr[1]) == 0.0
            if vt.kind == "vec":
                dom = vt.domain or self.ctx.out_dim or 1
                state_inits.append(f"{st} = [0.0] * {dom}")
                if is_one:
                    stmts.append(f"{st} = [_a + _b for _a, _b in zip({st}, {val_s})]")
                elif is_zero:
                    stmts.append(f"{st} = list({val_s})")
                else:
                    dec_n = self._safe_num(dec_s, dt)
                    stmts.append(f"{st} = [{dec_n} * _a + _b for _a, _b in zip({st}, {val_s})]")
                return st, _TypeInfo(kind="vec", domain=vt.domain)
            val_n = self._safe_num(val_s, vt)
            if vt.kind == "bool":
                val_n = f"(1.0 if {val_n} else 0.0)" if h == "accum~" or not dt.is_int else f"(1 if {val_n} else 0)"
            is_int = (h == "accum") and dt.is_int and vt.is_int
            init_lit = "0" if is_int else "0.0"
            state_inits.append(f"{st} = {init_lit}")
            if is_one:
                stmts.append(f"{st} += {val_n}")
            elif is_zero:
                stmts.append(f"{st} = {val_n}")
            else:
                dec_n = self._safe_num(dec_s, dt)
                stmts.append(f"{st} = {dec_n} * {st} + {val_n}")
            return st, _TypeInfo(kind=vt.kind if vt.kind != "bool" else "real", domain=vt.domain, is_int=is_int)

        if h == "reset-count":
            assert state_inits is not None
            rst_s, rt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            rst_b = self._as_bool_expr(rst_s, rt)
            st = target_var or self.ctx.alloc_local("count")
            state_inits.append(f"{st} = 0")
            stmts.append(f"{st} = 0 if {rst_b} else {st} + 1")
            return st, _TypeInfo(kind="real", is_int=True)

        if h == "latch":
            assert state_inits is not None
            w_s, wt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            w_b = self._as_bool_expr(w_s, wt)
            val_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            has_init = len(expr) >= 4
            st = target_var or self.ctx.alloc_local("latched")
            if not has_init:
                init_lit = "0" if vt.is_int else "0.0"
                res_t = _TypeInfo(kind=vt.kind if vt.kind != "bool" else "real", domain=vt.domain, is_int=vt.is_int)
                state_inits.append(f"{st} = {init_lit}")
                stmts.append(f"if {_strip_outer_parens(w_b)}:")
                stmts.append(f"    {st} = {val_s}")
                return st, res_t
            if _is_const_atom(expr[3]):
                init_s, it = self._emit_const(expr[3])
                res_t = _TypeInfo(
                    kind=vt.kind if vt.kind != "bool" else "real",
                    domain=vt.domain,
                    nullable=vt.nullable or it.nullable,
                    is_tok_str=vt.is_tok_str,
                    is_int=vt.is_int and (it.is_int or it.nullable),
                )
                state_inits.append(f"{st}: {_format_type_annotation(res_t, self.ctx.is_tok)} = {init_s}")
                stmts.append(f"if {_strip_outer_parens(w_b)}:")
                stmts.append(f"    {st} = {val_s}")
                return st, res_t
            init_s, it = self._emit_step_expr(
                expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            res_t = _TypeInfo(
                kind=vt.kind if vt.kind != "bool" else "real",
                domain=vt.domain,
                nullable=vt.nullable or it.nullable,
                is_tok_str=vt.is_tok_str,
                is_int=vt.is_int and (it.is_int or it.nullable),
            )
            flag = self.ctx.alloc_local("has_latch")
            raw_st = self.ctx.alloc_local("latch_val")
            state_inits.append(f"{flag} = False")
            state_inits.append(f"{raw_st}: Any = None")
            self.ctx.imports.add("from typing import Any")
            stmts.append(f"if {_strip_outer_parens(w_b)}:")
            stmts.append(f"    {raw_st} = {val_s}")
            stmts.append(f"    {flag} = True")
            return f"({raw_st} if {flag} else {init_s})", res_t

        if h == "latch~":
            assert state_inits is not None
            g_s, gt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            val_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            st = target_var or self.ctx.alloc_local("soft_latch")
            gn = self._safe_num(g_s, gt)
            vn = self._safe_num(val_s, vt)
            state_inits.append(f"{st} = 0.0")
            stmts.append(f"{st} = (1.0 - {gn}) * {st} + {gn} * {vn}")
            return st, _TypeInfo(kind="real")

        if h == "toggle":
            assert state_inits is not None
            fl_s, ft = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            fl_b = self._as_bool_expr(fl_s, ft)
            init_b = False
            if len(expr) >= 3:
                if _is_const_atom(expr[2]):
                    cv = self.ctx.py_const_val(expr[2])
                    init_b = bool(cv > 0.5) if isinstance(cv, (int, float)) else bool(cv)
            st = target_var or self.ctx.alloc_local("parity")
            state_inits.append(f"{st} = {init_b!r}")
            stmts.append(f"if {_strip_outer_parens(fl_b)}:")
            stmts.append(f"    {st} = not {st}")
            return st, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "scan-group":
            assert state_inits is not None
            op = str(expr[1])
            el_s, et = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            init_v = int(float(self.ctx.py_const_val(expr[3]))) if len(expr) >= 4 else 0
            st = target_var or self.ctx.alloc_local("state")
            state_inits.append(f"{st} = {init_v}")
            el_n = self._safe_num(el_s, et)
            if op in ("s3-mul", "d4-mul"):
                g_dim = 6 if op == "s3-mul" else 8
                tbl = self.ctx.hoist_group_table(op)
                stmts.append(f"{st} = {tbl}[{st}][max(0, min({g_dim - 1}, int({el_n})))]")
                return st, _TypeInfo(kind="enum", domain=g_dim, is_int=True)
            p = int(op[1:-4])
            stmts.append(f"{st} = ({st} + max(0, min({p - 1}, int({el_n})))) % {p}")
            return st, _TypeInfo(kind="enum", domain=p, is_int=True)

        if h == "kv-store":
            assert state_inits is not None and store_map is not None
            mem = target_var or self.ctx.alloc_local("kv_mem")
            k_s, kt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            v_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            k_ty = "str" if kt.is_tok_str else "int"
            v_ty = _format_type_annotation(
                _TypeInfo(kind=vt.kind, domain=vt.domain, is_tok_str=vt.is_tok_str, is_int=vt.is_int),
                self.ctx.is_tok,
            )
            state_inits.append(f"{mem}: dict[{k_ty}, {v_ty}] = {{}}")
            is_disc_val = vt.kind in ("enum", "pos")
            if len(expr) >= 4 and not (_is_num(expr[3]) and float(expr[3]) == 1.0):
                dec_s, dt = self._emit_step_expr(
                    expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                dec_n = self._safe_num(dec_s, dt)
                stmts.append(f"if {dec_n} <= 1e-12:")
                stmts.append(f"    {mem}.clear()")
                if not is_disc_val:
                    stmts.append(f"elif {dec_n} != 1.0:")
                    if vt.kind == "vec":
                        stmts.append(f"    for _mk in {mem}:")
                        stmts.append(f"        {mem}[_mk] = [_mv * {dec_n} for _mv in {mem}[_mk]]")
                    else:
                        stmts.append(f"    for _mk in {mem}:")
                        stmts.append(f"        {mem}[_mk] *= {dec_n}")
            k_var = k_s if k_s.isidentifier() else self.ctx.fresh_tmp("_k")
            if k_var != k_s:
                stmts.append(f"{k_var} = {k_s}")
            conds: list[str] = []
            if kt.nullable:
                conds.append(f"{k_var} is not None")
            if not kt.is_tok_str:
                conds.append(f"{k_var} >= 0")
            if vt.nullable:
                v_var = v_s if v_s.isidentifier() else self.ctx.fresh_tmp("_kv")
                if v_var != v_s:
                    stmts.append(f"{v_var} = {v_s}")
                conds.append(f"{v_var} is not None")
            else:
                v_var = v_s
            key_expr = k_var if (kt.is_tok_str or kt.is_int) else f"int({k_var})"
            write_rhs = f"list({v_var})" if vt.kind == "vec" else v_var
            if conds:
                stmts.append(f"if {' and '.join(conds)}:")
                stmts.append(f"    {mem}[{key_expr}] = {write_rhs}")
            else:
                stmts.append(f"{mem}[{key_expr}] = {write_rhs}")
            st_ti = _TypeInfo(kind="store", val_info=vt)
            store_map[mem] = (mem, vt)
            return mem, st_ti

        if h == "kv-get":
            assert store_map is not None
            st_s, st_t = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            vt = st_t.val_info or _TypeInfo(kind="real")
            q_s, qt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            has_def = len(expr) >= 4
            if has_def:
                def_s, dt = self._emit_step_expr(
                    expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
            else:
                def_s, dt = "None", _TypeInfo(kind=vt.kind, nullable=True)
            res_t = _TypeInfo(
                kind=vt.kind,
                domain=vt.domain,
                nullable=(not has_def) or dt.nullable,
                is_tok_str=vt.is_tok_str,
                is_int=vt.is_int and (not has_def or dt.is_int or dt.nullable),
            )
            q_key = q_s if (qt.is_tok_str or qt.is_int) else f"int({q_s})"
            if not qt.nullable and (qt.is_tok_str or qt.is_int):
                return f"{st_s}.get({q_key}, {def_s})", res_t
            q_var = q_s if q_s.isidentifier() else self.ctx.fresh_tmp("_q")
            if q_var != q_s:
                stmts.append(f"{q_var} = {q_s}")
            q_k2 = q_var if (qt.is_tok_str or qt.is_int) else f"int({q_var})"
            if qt.nullable:
                return f"({st_s}.get({q_k2}, {def_s}) if {q_var} is not None else {def_s})", res_t
            return f"{st_s}.get({q_k2}, {def_s})", res_t

        if h in ("exists?", "prefix-or", "prefix-or~"):
            assert state_inits is not None
            p_s, pt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            p_b = self._as_bool_expr(p_s, pt)
            st = target_var or self.ctx.alloc_local("seen")
            state_inits.append(f"{st} = False")
            stmts.append(f"{st} = {st} or {p_b}")
            return st, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "mean":
            assert state_inits is not None
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            acc = self.ctx.alloc_local("mean_sum")
            if vt.kind == "vec":
                dom = vt.domain or self.ctx.out_dim or 1
                state_inits.append(f"{acc} = [0.0] * {dom}")
                stmts.append(f"{acc} = [_a + _b for _a, _b in zip({acc}, {val_s})]")
                return f"[_a / (t + 1) for _a in {acc}]", _TypeInfo(kind="vec", domain=vt.domain)
            val_n = self._safe_num(val_s, vt)
            state_inits.append(f"{acc} = 0.0")
            stmts.append(f"{acc} += {val_n}")
            return f"({acc} / (t + 1))", _TypeInfo(kind="real")

        if h == "max-of":
            assert state_inits is not None
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            val_n = self._safe_num(val_s, vt)
            st = target_var or self.ctx.alloc_local("run_max")
            state_inits.append(f"{st} = float('-inf')")
            stmts.append(f"if {val_n} > {st}:")
            stmts.append(f"    {st} = {val_n}")
            return st, _TypeInfo(kind=vt.kind, domain=vt.domain, is_int=vt.is_int)

        # --- Vector ops ---
        if h == "one-hot":
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            dom = vt.domain or self.prog.vocab or self.ctx.out_dim or 1
            vn = self._safe_num(val_s, vt)
            return f"[1.0 if _k == max(0, min({dom - 1}, int({vn}))) else 0.0 for _k in range({dom})]", _TypeInfo(kind="vec", domain=dom)

        if h == "cumsum-vec":
            self.ctx.need_helper("cumsum_vec")
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            return f"_cumsum_vec({val_s})", _TypeInfo(kind="vec", domain=vt.domain)

        if h == "vec-ref":
            v_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            i_s, it = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            if vt.kind == "logits" and self.ctx.is_tok:
                return f"{v_s}.get({i_s}, 0.0)", _TypeInfo(kind="real")
            idx_e = i_s if it.is_int else f"int({i_s})"
            return f"{v_s}[{idx_e}]", _TypeInfo(kind="real")

        if h == "argmax-vec":
            v_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            if vt.kind == "logits" and self.ctx.is_tok:
                self.ctx.need_helper("argmax_logits")
                return f"_argmax_logits({v_s})", _TypeInfo(kind="enum", domain=vt.domain, nullable=True, is_tok_str=True)
            return f"max(range(len({v_s})), key={v_s}.__getitem__)", _TypeInfo(kind="enum", domain=vt.domain, is_int=True)

        if h == "argmin-vec":
            v_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            return f"min(range(len({v_s})), key={v_s}.__getitem__)", _TypeInfo(kind="enum", domain=vt.domain, is_int=True)

        # --- Arithmetic & helpers ---
        if h == "sq":
            a_s, at = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            if at.kind == "vec":
                return f"[_v * _v for _v in {a_s}]", at
            an = self._safe_num(a_s, at)
            if not an.isidentifier():
                tmp = self.ctx.fresh_tmp("_sq")
                stmts.append(f"{tmp} = {an}")
                an = tmp
            return f"({an} * {an})", _TypeInfo(kind="real", is_int=at.is_int)

        if h == "even?":
            a_s, at = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            an = self._safe_num(a_s, at)
            return f"({an} % 2 == 0)", _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "odd?":
            a_s, at = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            an = self._safe_num(a_s, at)
            return f"({an} % 2 == 1)", _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "abs":
            a_s, at = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            if at.kind == "vec":
                return f"[abs(_v) for _v in {a_s}]", at
            return f"abs({self._safe_num(a_s, at)})", _TypeInfo(kind=at.kind, domain=at.domain, is_int=at.is_int)

        if h in _BIN_ARITH:
            ev_args = [
                self._emit_step_expr(a, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop)
                for a in expr[1:]
            ]
            if h == "-" and len(ev_args) == 1:
                a_s, at = ev_args[0]
                if at.kind == "vec":
                    return f"[-_v for _v in {a_s}]", at
                return f"(-{self._safe_num(a_s, at)})", _TypeInfo(kind=at.kind, domain=at.domain, is_int=at.is_int)
            has_vec = any(t.kind == "vec" for _, t in ev_args)
            py_op = "%" if h == "modulo" else h
            if not has_vec:
                if h in ("min", "max"):
                    args_s = ", ".join(self._safe_num(s, t) for s, t in ev_args)
                    return f"{h}({args_s})", _TypeInfo(kind="real", is_int=all(t.is_int for _, t in ev_args))
                acc_s = self._safe_num(ev_args[0][0], ev_args[0][1])
                for s, t in ev_args[1:]:
                    acc_s = f"({acc_s} {py_op} {self._safe_num(s, t)})"
                all_int = h != "/" and all(t.is_int for _, t in ev_args)
                return acc_s, _TypeInfo(kind="real", is_int=all_int)
            # Vector broadcasting arithmetic
            cur_s, cur_t = ev_args[0]
            dom = next((t.domain for _, t in ev_args if t.kind == "vec"), None)
            for s, t in ev_args[1:]:
                if cur_t.kind == "vec" and t.kind == "vec":
                    if h in ("min", "max"):
                        cur_s = f"[{h}(_a, _b) for _a, _b in zip({cur_s}, {s})]"
                    else:
                        cur_s = f"[_a {py_op} _b for _a, _b in zip({cur_s}, {s})]"
                elif cur_t.kind == "vec":
                    sn = self._safe_num(s, t)
                    if h in ("min", "max"):
                        cur_s = f"[{h}(_a, {sn}) for _a in {cur_s}]"
                    else:
                        cur_s = f"[_a {py_op} {sn} for _a in {cur_s}]"
                else:
                    cn = self._safe_num(cur_s, cur_t)
                    if h in ("min", "max"):
                        cur_s = f"[{h}({cn}, _b) for _b in {s}]"
                    else:
                        cur_s = f"[{cn} {py_op} _b for _b in {s}]"
                cur_t = _TypeInfo(kind="vec", domain=dom)
            return cur_s, cur_t

        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            lhs_s, lt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            vals = expr[2]
            const_vals: list[Any] = []
            dyn_exprs: list[Any] = []
            for v in vals:
                if _is_const_atom(v):
                    const_vals.append(self.ctx.py_const_val(v))
                else:
                    dyn_exprs.append(v)
            parts: list[str] = []
            if const_vals:
                if lt.kind == "real" and not lt.is_int:
                    non_none = [c for c in const_vals if c is not None]
                    has_none = any(c is None for c in const_vals)
                    if non_none:
                        cname = self.ctx.hoist_frozenset(non_none)
                        guard = f"{lhs_s} is not None and " if lt.nullable else ""
                        parts.append(f"({guard}any(abs({lhs_s} - _c) < 1e-6 for _c in {cname}))")
                    if has_none:
                        parts.append(f"({lhs_s} is None)")
                else:
                    cname = self.ctx.hoist_frozenset(const_vals)
                    parts.append(f"({lhs_s} in {cname})")
            for de in dyn_exprs:
                ds, dt = self._emit_step_expr(
                    de, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                parts.append(self._emit_cmp_pair("=", lhs_s, lt, ds, dt))
            if not parts:
                return "False", _TypeInfo(kind="bool", domain=2, is_int=True)
            res = parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")"
            return res, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h in _CMP_OPS:
            ev_ops = [
                self._emit_step_expr(a, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop)
                for a in expr[1:]
            ]
            if len(ev_ops) < 2:
                return "True", _TypeInfo(kind="bool", domain=2, is_int=True)
            pairs = [
                self._emit_cmp_pair(h, a_s, a_t, b_s, b_t)
                for (a_s, a_t), (b_s, b_t) in zip(ev_ops, ev_ops[1:])
            ]
            res = pairs[0] if len(pairs) == 1 else "(" + " and ".join(pairs) + ")"
            return res, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h in _BOOL_OPS:
            ev_ops = [
                self._emit_step_expr(a, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop)
                for a in expr[1:]
            ]
            b_ops = [self._as_bool_expr(s, t) for s, t in ev_ops]
            if h == "not":
                return f"(not {b_ops[0]})", _TypeInfo(kind="bool", domain=2, is_int=True)
            if h == "and":
                return "(" + " and ".join(b_ops) + ")", _TypeInfo(kind="bool", domain=2, is_int=True)
            if h == "or":
                return "(" + " or ".join(b_ops) + ")", _TypeInfo(kind="bool", domain=2, is_int=True)
            # xor
            acc = f"bool({b_ops[0]})"
            for b in b_ops[1:]:
                acc = f"({acc} ^ bool({b}))"
            return acc, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "quantize":
            self.ctx.imports.add("from bisect import bisect_right")
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            kmax = int(expr[2])
            cuts = [i + 0.5 for i in range(kmax)]
            cname = self.ctx.hoist_cuts(cuts)
            return f"bisect_right({cname}, {self._safe_num(val_s, vt)})", _TypeInfo(kind="enum", domain=kmax + 1, is_int=True)

        if h == "bin":
            val_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            cuts_exprs = expr[2]
            vn = self._safe_num(val_s, vt)
            if all(_is_num(c) for c in cuts_exprs):
                c_vals = [float(c) for c in cuts_exprs]
                if all(c_vals[i] <= c_vals[i + 1] for i in range(len(c_vals) - 1)):
                    self.ctx.imports.add("from bisect import bisect_right")
                    cname = self.ctx.hoist_cuts(c_vals)
                    return f"bisect_right({cname}, {vn})", _TypeInfo(kind="enum", domain=len(c_vals) + 1, is_int=True)
            cut_strs = [
                self._safe_num(
                    *self._emit_step_expr(c, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop)
                )
                for c in cuts_exprs
            ]
            tup = f"({cut_strs[0]},)" if len(cut_strs) == 1 else f"({', '.join(cut_strs)})"
            return f"sum(1 for _c in {tup} if {vn} >= _c)", _TypeInfo(kind="enum", domain=len(cuts_exprs) + 1, is_int=True)

        if h == "if":
            c_s, ct = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            c_b = self._as_bool_expr(c_s, ct)
            t_s, tt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            f_s, ft = self._emit_step_expr(
                expr[3], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            dom = tt.domain if tt.domain is not None else ft.domain
            is_tok_str = tt.is_tok_str or ft.is_tok_str
            is_int = (tt.is_int or tt.nullable) and (ft.is_int or ft.nullable) and not is_tok_str
            kind = tt.kind if not tt.nullable else ft.kind
            res_t = _TypeInfo(kind=kind, domain=dom, nullable=tt.nullable or ft.nullable, is_tok_str=is_tok_str, is_int=is_int)
            return f"({t_s} if {c_b} else {f_s})", res_t

        if h == "cond":
            # Emit clean native if / elif / else into `dest`
            dest = target_var or self.ctx.fresh_tmp("_cond")
            clauses = expr[1:]
            # Pre-evaluate any stateful subexpressions unconditionally to match tensor semantics!
            cond_parts: list[tuple[str | None, str, _TypeInfo]] = []
            for cl in clauses:
                c_b: str | None = None
                if cl[0] != "else":
                    cs, ct = self._emit_step_expr(
                        cl[0], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                    )
                    c_b = self._as_bool_expr(cs, ct)
                vs, vt = self._emit_step_expr(
                    cl[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                cond_parts.append((c_b, vs, vt))
            has_else = any(c is None for c, _, _ in cond_parts)
            first_t = cond_parts[0][2]
            dom = next((vt.domain for _, _, vt in cond_parts if vt.domain is not None), None)
            nullable = any(vt.nullable for _, _, vt in cond_parts)
            is_tok_str = any(vt.is_tok_str for _, _, vt in cond_parts)
            is_int = all(vt.is_int or vt.nullable for _, _, vt in cond_parts) and not is_tok_str
            res_t = _TypeInfo(kind=first_t.kind, domain=dom, nullable=nullable, is_tok_str=is_tok_str, is_int=is_int)
            for idx, (c_b, vs, _) in enumerate(cond_parts):
                if c_b is None:
                    stmts.append("else:")
                elif idx == 0:
                    stmts.append(f"if {_strip_outer_parens(c_b)}:")
                else:
                    stmts.append(f"elif {_strip_outer_parens(c_b)}:")
                stmts.append(f"    {dest} = {vs}")
            if not has_else:
                zero = f"[0.0] * {dom or 1}" if res_t.kind == "vec" else ("0" if is_int else "0.0")
                stmts.append("else:")
                stmts.append(f"    {dest} = {zero}")
            return dest, res_t

        if h == "case":
            dest = target_var or self.ctx.fresh_tmp("_case")
            k_s, kt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            k_var = k_s if k_s.isidentifier() else self.ctx.fresh_tmp("_ck")
            if k_var != k_s:
                stmts.append(f"{k_var} = {k_s}")
            clauses = expr[2:]
            case_parts: list[tuple[str | None, str, _TypeInfo]] = []
            for cl in clauses:
                vs, vt = self._emit_step_expr(
                    cl[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                if cl[0] == "else":
                    case_parts.append((None, vs, vt))
                else:
                    pats = cl[0] if isinstance(cl[0], list) else [cl[0]]
                    if len(pats) > 1 and all(_is_const_atom(p) for p in pats) and (kt.is_int or kt.is_tok_str):
                        cname = self.ctx.hoist_frozenset([self.ctx.py_const_val(p) for p in pats])
                        cond_s = f"{k_var} in {cname}"
                    else:
                        ps = []
                        for p in pats:
                            p_s, pt = self._emit_step_expr(
                                p, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                            )
                            ps.append(self._emit_cmp_pair("=", k_var, kt, p_s, pt))
                        cond_s = ps[0] if len(ps) == 1 else "(" + " or ".join(ps) + ")"
                    case_parts.append((cond_s, vs, vt))
            has_else = any(c is None for c, _, _ in case_parts)
            first_t = case_parts[0][2]
            dom = next((vt.domain for _, _, vt in case_parts if vt.domain is not None), None)
            is_tok_str = any(vt.is_tok_str for _, _, vt in case_parts)
            is_int = all(vt.is_int or vt.nullable for _, _, vt in case_parts) and not is_tok_str
            res_t = _TypeInfo(kind=first_t.kind, domain=dom, is_tok_str=is_tok_str, is_int=is_int)
            for idx, (c_s, vs, _) in enumerate(case_parts):
                if c_s is None:
                    stmts.append("else:")
                elif idx == 0:
                    stmts.append(f"if {_strip_outer_parens(c_s)}:")
                else:
                    stmts.append(f"elif {_strip_outer_parens(c_s)}:")
                stmts.append(f"    {dest} = {vs}")
            if not has_else:
                zero = f"[0.0] * {dom or 1}" if res_t.kind == "vec" else ("0" if is_int else "0.0")
                stmts.append("else:")
                stmts.append(f"    {dest} = {zero}")
            return dest, res_t

        if h == "at":
            p_s, pt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            v_s, vt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            p_b = self._as_bool_expr(p_s, pt)
            zero = f"[0.0] * {vt.domain or 1}" if vt.kind == "vec" else ("0" if vt.is_int else "0.0")
            return f"({v_s} if {p_b} else {zero})", _TypeInfo(kind=vt.kind, domain=vt.domain, is_tok_str=vt.is_tok_str, is_int=vt.is_int)

        if h == "out" and len(expr) == 2:
            v_s, vt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            return v_s, _TypeInfo(kind=vt.kind, domain=self.ctx.out_dim or vt.domain, nullable=vt.nullable, is_tok_str=vt.is_tok_str, is_int=vt.is_int)

        if h == "combine":
            dest = target_var or self.ctx.alloc_local("logits")
            self._emit_combine_step(
                expr, dest, vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            return dest, _TypeInfo(kind="logits", domain=self.ctx.out_dim or None)

        if h == "scale-temp":
            lg_s, lt = self._emit_step_expr(
                expr[1], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            tp_s, tt = self._emit_step_expr(
                expr[2], vmap, tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            tp_n = self._safe_num(tp_s, tt)
            tp_v = self.ctx.fresh_tmp("_temp")
            stmts.append(f"{tp_v} = max(1e-6, float({tp_n}))")
            if lt.kind == "logits" and self.ctx.is_tok:
                return f"{{_k: _v / {tp_v} for _k, _v in {lg_s}.items()}}", lt
            if lt.kind in ("logits", "vec"):
                return f"[_v / {tp_v} for _v in {lg_s}]", lt
            return f"({self._safe_num(lg_s, lt)} / {tp_v})", lt

        raise ValueError(f"unsupported shrdlu form in step emitter: {h!r}")

    # --- Declarative `combine` emitter (with Stage-1 / Stage-2 + optional `harden=True`) ---

    def _emit_combine_step(
        self,
        expr: list[Any],
        dest: str,
        vmap: dict[str, str],
        tmap: dict[str, _TypeInfo],
        stmts: list[str],
        state_inits: list[str] | None,
        post_updates: list[str] | None,
        store_map: dict[str, tuple[str, _TypeInfo]] | None,
        dist_map: dict[str, str] | None,
        *,
        in_loop: bool,
    ) -> None:
        is_tok = self.ctx.is_tok
        out_dim = self.ctx.out_dim
        rules = expr[1:]
        n_rules = len(rules)

        # Precompute whether `out` appears free in any subsequent rule
        need_out_after = [False] * n_rules
        any_out_after = False
        for r_i in range(n_rules - 1, -1, -1):
            need_out_after[r_i] = any_out_after
            if not any_out_after and shrdlu._contains_free_ident(rules[r_i], "out"):
                any_out_after = True

        # Initialize logits container
        if is_tok:
            stmts.append(f"{dest}: dict[Any, float] = {{}}")
            self.ctx.imports.add("from typing import Any")
        else:
            stmts.append(f"{dest}: list[float] = [0.0] * {out_dim}")

        comb_vmap = dict(vmap)
        comb_tmap = dict(tmap)
        out_py_var: str | None = None

        # Accumulate consecutive static boost/suppress rules into a declarative RULES table
        # (or hardened if/elif groups when harden=True)
        pending_rules: list[dict[str, Any]] = []

        def _flush_pending(stage_label: str) -> None:
            nonlocal pending_rules
            if not pending_rules:
                return
            remaining = pending_rules
            pending_rules = []

            # Optional deterministic hardening: lower mutually exclusive disjoint token-set groups to if/elif
            if self.harden:
                remaining = self._emit_hardened_groups(dest, remaining, comb_vmap, comb_tmap, stmts)
            if not remaining:
                return

            self.ctx.need_helper("rule_dict" if is_tok else "rule_list")
            # Collect free Python expressions referenced by these rules (in stable order)
            arg_vars: list[str] = []
            seen_args: set[str] = set()
            for r in remaining:
                for av in r["arg_vars"]:
                    if av not in seen_args:
                        seen_args.add(av)
                        arg_vars.append(av)
            param_names: list[str] = []
            used_params: set[str] = set()
            param_map: dict[str, str] = {}
            for av in arg_vars:
                if av.isidentifier() and av not in used_params:
                    pname = av
                else:
                    base = _raw_sanitize(av.split("[", 1)[0]) or "arg"
                    pname = base
                    k_idx = 2
                    while pname in used_params:
                        pname = f"{base}_{k_idx}"
                        k_idx += 1
                used_params.add(pname)
                param_names.append(pname)
                param_map[av] = pname
            lam_params = ", ".join(param_names)
            replace_order = sorted(
                ((av, pn) for av, pn in param_map.items() if av != pn),
                key=lambda kv: -len(kv[0]),
            )
            rule_lines: list[str] = []
            for r in remaining:
                tgt_s = r["targets_expr"]
                w_s = repr(float(r["weight"]))
                cond_s = _strip_outer_parens(r["cond_expr"])
                for av, pn in replace_order:
                    cond_s = cond_s.replace(av, pn)
                rule_lines.append(f"    Rule(lambda {lam_params}: {cond_s}, {tgt_s}, {w_s}),")
            self.ctx._rule_tbl_id += 1
            base_tbl = "REFINE_RULES" if stage_label == "refine" else ("DRAFT_RULES" if stage_label == "draft" else "RULES")
            tbl_name = self.ctx._alloc_const(base_tbl)
            tbl_src = f"{tbl_name}: tuple[Rule, ...] = (\n" + "\n".join(rule_lines) + "\n)"
            self.ctx.rule_tables.append(tbl_src)
            call_args = (", " + ", ".join(arg_vars)) if arg_vars else ""
            stmts.append(f"_apply_rules({dest}, {tbl_name}{call_args})")

        stage_tag = "draft" if dest == "draft" else "main"

        for r_i, rule in enumerate(rules):
            # Hole inside combine
            if isinstance(rule, list) and rule and rule[0] == "?":
                _flush_pending(stage_tag)
                self.ctx.need_helper("opaque_hole")
                in_names: list[str] = []
                for cl in rule[1:]:
                    if isinstance(cl, list) and cl and cl[0] == "in":
                        in_names.extend(comb_vmap[str(s)] for s in cl[1:] if str(s) in comb_vmap)
                inp_tup = f"({in_names[0]},)" if len(in_names) == 1 else f"({', '.join(in_names)})"
                stmts.append(f"opaque_hole(inputs={inp_tup}, out_type='logits')")
                continue

            # Base logits stream (not boost/suppress/copy)
            is_rule_form = isinstance(rule, list) and rule and rule[0] in ("boost", "suppress", "copy")
            if not is_rule_form:
                _flush_pending(stage_tag)
                b_s, b_t = self._emit_step_expr(
                    rule, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                if b_t.kind in ("logits", "vec"):
                    if is_tok:
                        stmts.append(f"for _k, _v in {b_s}.items():")
                        stmts.append(f"    {dest}[_k] = {dest}.get(_k, 0.0) + _v")
                    else:
                        stmts.append(f"for _k, _v in enumerate({b_s}):")
                        stmts.append(f"    {dest}[_k] += _v")
                    if need_out_after[r_i]:
                        if out_py_var is None:
                            out_py_var = self.ctx.alloc_local("out")
                        if is_tok:
                            self.ctx.need_helper("argmax_logits")
                            stmts.append(f"{out_py_var} = _argmax_logits({dest})")
                            comb_tmap["out"] = _TypeInfo(kind="enum", domain=out_dim or None, nullable=True, is_tok_str=True)
                        else:
                            stmts.append(f"{out_py_var} = max(range(len({dest})), key={dest}.__getitem__)")
                            comb_tmap["out"] = _TypeInfo(kind="enum", domain=out_dim or None, is_int=True)
                        comb_vmap["out"] = out_py_var
                        stage_tag = "refine"
                continue

            rk = rule[0]
            if rk == "copy":
                _flush_pending(stage_tag)
                src_expr = rule[1]
                if len(rule) >= 3:
                    w_s, w_t = self._emit_step_expr(
                        rule[2], comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                    )
                    w_expr = self._safe_num(w_s, w_t)
                else:
                    w_expr = "1.0"
                # Check if src has a sparse_dist attached!
                sd_var: str | None = None
                if dist_map is not None and isinstance(src_expr, str) and src_expr in dist_map:
                    sd_var = dist_map[src_expr]
                if sd_var is not None:
                    stmts.append(f"for _k, _p in {sd_var}.items():")
                    if is_tok:
                        stmts.append(f"    {dest}[_k] = {dest}.get(_k, 0.0) + {w_expr} * _p")
                    else:
                        stmts.append(f"    if 0 <= _k < {out_dim}:")
                        stmts.append(f"        {dest}[_k] += {w_expr} * _p")
                else:
                    src_s, src_t = self._emit_step_expr(
                        src_expr, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                    )
                    if src_t.kind in ("logits", "vec"):
                        if is_tok and src_t.kind == "logits":
                            stmts.append(f"for _k, _v in {src_s}.items():")
                            stmts.append(f"    {dest}[_k] = {dest}.get(_k, 0.0) + {w_expr} * _v")
                        else:
                            stmts.append(f"for _k, _v in enumerate({src_s}):")
                            stmts.append(f"    {dest}[_k] += {w_expr} * _v")
                    else:
                        sv = src_s if src_s.isidentifier() else self.ctx.fresh_tmp("_cp")
                        if sv != src_s:
                            stmts.append(f"{sv} = {src_s}")
                        if is_tok:
                            stmts.append(f"if {sv} is not None:")
                            stmts.append(f"    {dest}[{sv}] = {dest}.get({sv}, 0.0) + {w_expr}")
                        else:
                            if src_t.nullable:
                                stmts.append(f"if {sv} is not None and 0 <= int({sv}) < {out_dim}:")
                                stmts.append(f"    {dest}[int({sv})] += {w_expr}")
                            else:
                                stmts.append(f"if 0 <= int({sv}) < {out_dim}:")
                                stmts.append(f"    {dest}[int({sv})] += {w_expr}")
                continue

            # --- boost / suppress ---
            sign = 1.0 if rk == "boost" else -1.0
            cond_expr: Any
            tgt_expr: Any
            w_expr_ast: Any

            # Determine arity matching shrdlu.py lines 2195-2260
            if len(rule) == 2:
                cond_expr = "#t"
                tgt_expr = rule[1]
                w_expr_ast = 1.0
            elif len(rule) == 3:
                _, inner2 = _unwrap_out(rule[2])
                if isinstance(inner2, list) and shrdlu._is_target_list(inner2):
                    cond_expr = rule[1]
                    tgt_expr = rule[2]
                    w_expr_ast = 1.0
                else:
                    r1_ti = _infer_type(rule[1], comb_tmap, self.prog)
                    if r1_ti.kind == "bool":
                        cond_expr = rule[1]
                        tgt_expr = rule[2]
                        w_expr_ast = 1.0
                    else:
                        cond_expr = "#t"
                        tgt_expr = rule[1]
                        w_expr_ast = rule[2]
            else:
                cond_expr = rule[1]
                tgt_expr = rule[2]
                w_expr_ast = rule[3]

            # Unwrap `(out ...)`
            _, tgt_inner = _unwrap_out(tgt_expr)
            is_const_w = _is_num(w_expr_ast)
            const_targets: list[Any] | None = None
            if isinstance(tgt_inner, list) and shrdlu._is_target_list(tgt_inner):
                if not tgt_inner:
                    continue
                if all(_is_const_atom(te) for te in tgt_inner):
                    const_targets = [self.ctx.py_const_val(te) for te in tgt_inner]
            elif _is_const_atom(tgt_inner):
                const_targets = [self.ctx.py_const_val(tgt_inner)]

            # Clamp constant integer targets to [0, out_dim - 1] when non-tokenizer
            if const_targets is not None and not is_tok:
                const_targets = [max(0, min(out_dim - 1, int(v))) for v in const_targets]

            # Check if condition can be evaluated as a pure single-expression lambda for RULES table
            if const_targets is not None and is_const_w:
                c_stmts: list[str] = []
                c_s, c_t = self._emit_step_expr(
                    cond_expr, comb_vmap, comb_tmap, c_stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                if c_stmts:
                    # Emit any prerequisite statements before flushing, bind condition to a temp var
                    stmts.extend(c_stmts)
                    c_tmp = self.ctx.fresh_tmp("_rc")
                    stmts.append(f"{c_tmp} = {c_s}")
                    c_s = c_tmp
                    arg_vars = [c_tmp]
                else:
                    # Collect free shrdlu vars mapped to Python local names
                    raw_refs: set[str] = set()
                    shrdlu_opt._collect_free_refs(cond_expr, raw_refs, include_holes=False)
                    arg_vars = []
                    for rn in sorted(raw_refs):
                        if rn in comb_vmap and comb_vmap[rn] not in arg_vars:
                            arg_vars.append(comb_vmap[rn])
                if len(const_targets) >= 2:
                    tgt_ref = self.ctx.hoist_targets(const_targets)
                else:
                    tgt_ref = f"({const_targets[0]!r},)"
                pending_rules.append(
                    {
                        "cond_ast": cond_expr,
                        "cond_expr": c_s,
                        "arg_vars": arg_vars,
                        "targets_vals": const_targets,
                        "targets_expr": tgt_ref,
                        "weight": sign * float(w_expr_ast),
                    }
                )
                continue

            # Dynamic target or dynamic weight -> emit directly
            _flush_pending(stage_tag)
            c_s, c_t = self._emit_step_expr(
                cond_expr, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            w_s, w_t = self._emit_step_expr(
                w_expr_ast, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
            )
            w_num = self._safe_num(w_s, w_t)
            sign_s = "" if sign > 0 else "-"
            delta_expr = (
                f"({sign_s}{w_num})"
                if cond_expr == "#t"
                else (f"({sign_s}{w_num} * (1.0 if {c_s} else 0.0))" if c_t.kind == "bool" else f"({sign_s}{w_num} * {self._safe_num(c_s, c_t)})")
            )
            if isinstance(tgt_inner, list) and shrdlu._is_target_list(tgt_inner):
                d_v = self.ctx.fresh_tmp("_d")
                stmts.append(f"{d_v} = {delta_expr}")
                for te in tgt_inner:
                    ts, tt = self._emit_step_expr(
                        te, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                    )
                    if is_tok:
                        stmts.append(f"{dest}[{ts}] = {dest}.get({ts}, 0.0) + {d_v}")
                    else:
                        stmts.append(f"{dest}[max(0, min({out_dim - 1}, int({self._safe_num(ts, tt)})))] += {d_v}")
            else:
                ts, tt = self._emit_step_expr(
                    tgt_inner, comb_vmap, comb_tmap, stmts, state_inits, post_updates, store_map, dist_map, in_loop=in_loop
                )
                d_v = self.ctx.fresh_tmp("_d")
                stmts.append(f"{d_v} = {delta_expr}")
                if tt.kind in ("vec", "logits"):
                    stmts.append(f"for _k, _v in enumerate({ts}):")
                    stmts.append(f"    {dest}[_k] += {d_v} * _v")
                elif is_tok:
                    stmts.append(f"{dest}[{ts}] = {dest}.get({ts}, 0.0) + {d_v}")
                else:
                    stmts.append(f"{dest}[max(0, min({out_dim - 1}, int({self._safe_num(ts, tt)})))] += {d_v}")

        _flush_pending(stage_tag)

    def _emit_hardened_groups(
        self,
        dest: str,
        rules: list[dict[str, Any]],
        comb_vmap: dict[str, str],
        comb_tmap: dict[str, _TypeInfo],
        stmts: list[str],
    ) -> list[dict[str, Any]]:
        """Lower provably mutually-exclusive token-predicate rule groups into explicit `if / elif`."""
        is_tok = self.ctx.is_tok
        # Group rules by predicate stream variable
        by_var: dict[str, list[tuple[int, frozenset[Any], dict[str, Any]]]] = {}
        for idx, r in enumerate(rules):
            info = _tok_pred_info(r["cond_ast"])
            if info is None:
                continue
            var_name, raw_vals = info
            if var_name not in comb_vmap:
                continue
            py_vals = frozenset(self.ctx.py_const_val(v) for v in raw_vals)
            by_var.setdefault(var_name, []).append((idx, py_vals, r))

        hardened_indices: set[int] = set()
        for var_name, entries in by_var.items():
            # Group entries with identical condition set first
            by_set: dict[frozenset[Any], list[tuple[int, dict[str, Any]]]] = {}
            for idx, pset, r in entries:
                by_set.setdefault(pset, []).append((idx, r))
            # Greedily select maximal pairwise-disjoint collection of condition sets
            # (preferring larger |weight| first)
            ordered_sets = sorted(
                by_set.items(),
                key=lambda kv: max(abs(r["weight"]) for _, r in kv[1]),
                reverse=True,
            )
            chosen: list[tuple[frozenset[Any], list[tuple[int, dict[str, Any]]]]] = []
            used_vals: set[Any] = set()
            for pset, grp in ordered_sets:
                if used_vals.isdisjoint(pset):
                    chosen.append((pset, grp))
                    used_vals.update(pset)
            # Emit an explicit if/elif chain when >= 2 rules are hardened together
            total_rules = sum(len(grp) for _, grp in chosen)
            if total_rules < 2:
                continue
            py_var = comb_vmap[var_name]
            for b_i, (pset, grp) in enumerate(chosen):
                kw = "if" if b_i == 0 else "elif"
                if len(pset) == 1:
                    val = next(iter(pset))
                    cond_s = f"{py_var} is None" if val is None else f"{py_var} == {val!r}"
                else:
                    # Reuse original hoisted set expression from first rule
                    cond_s = grp[0][1]["cond_expr"].strip("()")
                stmts.append(f"{kw} {cond_s}:")
                for idx, r in grp:
                    hardened_indices.add(idx)
                    signed_op = _fmt_signed_add(r["weight"])
                    t_vals = r["targets_vals"]
                    if len(t_vals) == 1:
                        t0 = repr(t_vals[0])
                        if is_tok:
                            stmts.append(f"    {dest}[{t0}] = {dest}.get({t0}, 0.0) {signed_op}")
                        else:
                            op_ch, mag = signed_op.split(" ", 1)
                            stmts.append(f"    {dest}[{t0}] {op_ch}= {mag}")
                    else:
                        stmts.append(f"    for _tgt in {r['targets_expr']}:")
                        if is_tok:
                            stmts.append(f"        {dest}[_tgt] = {dest}.get(_tgt, 0.0) {signed_op}")
                        else:
                            op_ch, mag = signed_op.split(" ", 1)
                            stmts.append(f"        {dest}[_tgt] {op_ch}= {mag}")

        return [r for idx, r in enumerate(rules) if idx not in hardened_indices]

    # --- Attention score & kernel emission (sequence mode) ---

    def _emit_score_val_expr(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        side: str,
        stmts: list[str],
    ) -> tuple[str, _TypeInfo]:
        """Emit a Python expression of `(i, j)` for a score operand."""
        idx_var = "i" if side == "query" else "j"
        if _is_const_atom(expr):
            return self._emit_const(expr)
        if isinstance(expr, str):
            if expr == "n":
                return "n", _TypeInfo(kind="real", is_int=True)
            if expr == "pos" and "pos" not in seq_vmap:
                return idx_var, _TypeInfo(kind="pos", is_int=True)
            sv = seq_vmap[expr]
            st = seq_tmap[expr]
            return f"{sv}[{idx_var}]", st
        if not isinstance(expr, list) or not expr:
            return "0.0", _TypeInfo(kind="real")
        h = expr[0]
        if h == "key":
            return self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "key", stmts)
        if h in ("+", "-", "*", "/", "%", "modulo"):
            ev = [self._emit_score_val_expr(a, seq_vmap, seq_tmap, side, stmts) for a in expr[1:]]
            if h == "-" and len(ev) == 1:
                return f"(-{self._safe_num(ev[0][0], ev[0][1])})", ev[0][1]
            py_op = "%" if h == "modulo" else h
            acc = self._safe_num(ev[0][0], ev[0][1])
            for s, t in ev[1:]:
                acc = f"({acc} {py_op} {self._safe_num(s, t)})"
            all_int = h != "/" and all(t.is_int for _, t in ev)
            return acc, _TypeInfo(kind="real", is_int=all_int)
        # Complex subexpression (e.g. `(shift 1 in)` inside score): materialize as a sequence!
        seq_name, st = self._emit_seq_expr(expr, seq_vmap, seq_tmap, stmts)
        return f"{seq_name}[{idx_var}]", st

    def _emit_score_pred_expr(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        stmts: list[str],
    ) -> str:
        """Emit a boolean Python expression of `(i, j)` for a score predicate."""
        if not isinstance(expr, list) or not expr:
            vs, vt = self._emit_score_val_expr(expr, seq_vmap, seq_tmap, "query", stmts)
            return self._as_bool_expr(vs, vt)
        h = expr[0]
        if h == "key":
            vs, vt = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "key", stmts)
            return self._as_bool_expr(vs, vt)
        if h == "not":
            return f"(not {self._emit_score_pred_expr(expr[1], seq_vmap, seq_tmap, stmts)})"
        if h == "and":
            return "(" + " and ".join(self._emit_score_pred_expr(a, seq_vmap, seq_tmap, stmts) for a in expr[1:]) + ")"
        if h == "or":
            return "(" + " or ".join(self._emit_score_pred_expr(a, seq_vmap, seq_tmap, stmts) for a in expr[1:]) + ")"
        if h == "xor":
            parts = [f"bool({self._emit_score_pred_expr(a, seq_vmap, seq_tmap, stmts)})" for a in expr[1:]]
            acc = parts[0]
            for p in parts[1:]:
                acc = f"({acc} ^ {p})"
            return acc
        if h == "when":
            a = self._emit_score_pred_expr(expr[1], seq_vmap, seq_tmap, stmts)
            b = self._emit_score_pred_expr(expr[2], seq_vmap, seq_tmap, stmts)
            return f"({a} and {b})"
        if h == "steer":
            qs, qt = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "query", stmts)
            ks, kt = self._emit_score_val_expr(expr[2], seq_vmap, seq_tmap, "key", stmts)
            return f"({self._as_bool_expr(qs, qt)} and {self._as_bool_expr(ks, kt)})"
        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            lhs_s, lt = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "query", stmts)
            const_vals: list[Any] = []
            dyn_exprs: list[Any] = []
            for v in expr[2]:
                if _is_const_atom(v):
                    const_vals.append(self.ctx.py_const_val(v))
                else:
                    dyn_exprs.append(v)
            parts: list[str] = []
            if const_vals:
                if lt.kind == "real" and not lt.is_int:
                    non_none = [c for c in const_vals if c is not None]
                    has_none = any(c is None for c in const_vals)
                    if non_none:
                        cname = self.ctx.hoist_frozenset(non_none)
                        guard = f"{lhs_s} is not None and " if lt.nullable else ""
                        parts.append(f"({guard}any(abs({lhs_s} - _c) < 1e-6 for _c in {cname}))")
                    if has_none:
                        parts.append(f"({lhs_s} is None)")
                else:
                    cname = self.ctx.hoist_frozenset(const_vals)
                    parts.append(f"({lhs_s} in {cname})")
            for de in dyn_exprs:
                ds, dt = self._emit_score_val_expr(de, seq_vmap, seq_tmap, "query", stmts)
                parts.append(self._emit_cmp_pair("=", lhs_s, lt, ds, dt))
            if not parts:
                return "False"
            return parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")"
        if h in _CMP_OPS:
            ev = [self._emit_score_val_expr(a, seq_vmap, seq_tmap, "query", stmts) for a in expr[1:]]
            pairs = [
                self._emit_cmp_pair(h, a_s, a_t, b_s, b_t)
                for (a_s, a_t), (b_s, b_t) in zip(ev, ev[1:])
            ]
            return pairs[0] if len(pairs) == 1 else "(" + " and ".join(pairs) + ")"
        vs, vt = self._emit_score_val_expr(expr, seq_vmap, seq_tmap, "query", stmts)
        return self._as_bool_expr(vs, vt)

    def _emit_score_expr(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        stmts: list[str],
    ) -> tuple[str, str | None]:
        """Return `(score_float_expr(i, j), valid_bool_expr(i, j) | None)`."""
        if _is_num(expr):
            return _fmt_num(float(expr)), None
        if not isinstance(expr, list) or not expr:
            vs, vt = self._emit_score_val_expr(expr, seq_vmap, seq_tmap, "query", stmts)
            return f"float({self._safe_num(vs, vt)})", None
        h = expr[0]
        if h == "where":
            pred_s = self._emit_score_pred_expr(expr[1], seq_vmap, seq_tmap, stmts)
            sc_s, sub_m = self._emit_score_expr(expr[2], seq_vmap, seq_tmap, stmts)
            mask = pred_s if sub_m is None else f"({pred_s} and {sub_m})"
            return sc_s, mask
        if h == "when":
            a = self._emit_score_pred_expr(expr[1], seq_vmap, seq_tmap, stmts)
            b = self._emit_score_pred_expr(expr[2], seq_vmap, seq_tmap, stmts)
            return f"(1.0 if ({a} and {b}) else 0.0)", None
        if h == "steer":
            qs, qt = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "query", stmts)
            ks, kt = self._emit_score_val_expr(expr[2], seq_vmap, seq_tmap, "key", stmts)
            w_s = float(expr[3]) if len(expr) >= 4 else 1.0
            qn = self._safe_num(qs, qt)
            kn = self._safe_num(ks, kt)
            if w_s == 1.0:
                return f"(float({qn}) * float({kn}))", None
            return f"({_fmt_num(w_s)} * float({qn}) * float({kn}))", None
        if h in _CMP_OPS or h in _BOOL_OPS or h == "in?":
            ps = self._emit_score_pred_expr(expr, seq_vmap, seq_tmap, stmts)
            return f"(1.0 if {ps} else 0.0)", None
        if h in _SOFT_CMP_OPS:
            as_, at = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "query", stmts)
            bs_, bt = self._emit_score_val_expr(expr[2], seq_vmap, seq_tmap, "query", stmts)
            w = float(expr[3]) if len(expr) >= 4 else 1.0
            an = self._safe_num(as_, at)
            bn = self._safe_num(bs_, bt)
            if h == "=~":
                return f"(-((({an} - {bn}) / {_fmt_num(w)}) ** 2))", None
            if h == "<>~":
                return f"(((({an} - {bn}) / {_fmt_num(w)}) ** 2))", None
            self.ctx.need_helper("sigmoid")
            if h == "<~":
                return f"_sigmoid(({bn} - {an}) / {_fmt_num(w)})", None
            return f"_sigmoid(({an} - {bn}) / {_fmt_num(w)})", None
        if h in ("+", "-", "*"):
            if h == "-" and len(expr) == 2:
                s, m = self._emit_score_expr(expr[1], seq_vmap, seq_tmap, stmts)
                return f"(-({s}))", m
            s0, m0 = self._emit_score_expr(expr[1], seq_vmap, seq_tmap, stmts)
            for sub in expr[2:]:
                si, mi = self._emit_score_expr(sub, seq_vmap, seq_tmap, stmts)
                s0 = f"({s0} {h} {si})"
                if mi is not None:
                    m0 = mi if m0 is None else f"({m0} and {mi})"
            return s0, m0
        if h == "key":
            vs, vt = self._emit_score_val_expr(expr[1], seq_vmap, seq_tmap, "key", stmts)
            return f"float({self._safe_num(vs, vt)})", None
        vs, vt = self._emit_score_val_expr(expr, seq_vmap, seq_tmap, "query", stmts)
        return f"float({self._safe_num(vs, vt)})", None

    def _emit_kernel(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        stmts: list[str],
    ) -> tuple[str, str, bool]:
        """Emit attention kernel, returning `(weights_var, has_match_var, anti)`."""
        if expr == "uniform":
            self.ctx.need_helper("uniform_weights")
            wv, hv = self.ctx.fresh_tmp("_uw"), self.ctx.fresh_tmp("_uh")
            stmts.append(f"{wv}, {hv} = _uniform_weights(n, {self.prog.causal!r})")
            return wv, hv, False
        if isinstance(expr, str) and expr in seq_vmap:
            # Kernel bound to a variable (stored as tuple `(w, hm)`)
            kv = seq_vmap[expr]
            anti = seq_tmap[expr].anti_kernel
            return f"{kv}[0]", f"{kv}[1]", anti
        assert isinstance(expr, list) and expr
        h = expr[0]
        if h == "ema~":
            self.ctx.need_helper("ema_weights")
            lam = float(expr[1])
            wv, hv = self.ctx.fresh_tmp("_ew"), self.ctx.fresh_tmp("_eh")
            stmts.append(f"{wv}, {hv} = _ema_weights(n, {_fmt_num(lam)})")
            return wv, hv, False

        anti = h.startswith("-")
        soft = h.endswith("~")
        self.ctx.imports.add("from typing import Callable")

        # Hard lex tie-narrowing
        if not soft and not anti and isinstance(expr[1], list) and expr[1] and expr[1][0] == "lex":
            self.ctx.need_helper("lex_select")
            stage_items: list[str] = []
            for sub in expr[1][1:]:
                sc_s, m_s = self._emit_score_expr(sub, seq_vmap, seq_tmap, stmts)
                m_lam = f"lambda i, j: {m_s}" if m_s is not None else "None"
                stage_items.append(f"(lambda i, j: {sc_s}, {m_lam})")
            wv, hv = self.ctx.fresh_tmp("_lw"), self.ctx.fresh_tmp("_lh")
            stmts.append(f"{wv}, {hv} = _lex_select(n, {self.prog.causal!r}, [{', '.join(stage_items)}])")
            return wv, hv, False

        sc_s, m_s = self._emit_score_expr(expr[1], seq_vmap, seq_tmap, stmts)
        m_lam = f"lambda i, j: {m_s}" if m_s is not None else "None"
        wv, hv = self.ctx.fresh_tmp("_kw"), self.ctx.fresh_tmp("_kh")
        if soft:
            self.ctx.need_helper("soft_select")
            if len(expr) >= 3:
                if _is_num(expr[2]):
                    t_arg = _fmt_num(float(expr[2]))
                else:
                    t_seq, _ = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts)
                    t_arg = f"{t_seq}[0]"
            else:
                t_arg = "1.0"
            stmts.append(
                f"{wv}, {hv} = _soft_select(n, {self.prog.causal!r}, lambda i, j: {sc_s}, {m_lam}, temp={t_arg}, anti={anti!r})"
            )
        elif anti:
            self.ctx.need_helper("anti_select")
            stmts.append(f"{wv}, {hv} = _anti_select(n, {self.prog.causal!r}, lambda i, j: {sc_s}, {m_lam})")
        else:
            self.ctx.need_helper("hard_select")
            stmts.append(f"{wv}, {hv} = _hard_select(n, {self.prog.causal!r}, lambda i, j: {sc_s}, {m_lam})")
        return wv, hv, anti

    # --- Sequence-level expression emitter (bidirectional / attention mode) ---

    def _emit_seq_expr(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        stmts: list[str],
        *,
        target_var: str | None = None,
        seq_dist_map: dict[str, str] | None = None,
        need_dist: bool = False,
    ) -> tuple[str, _TypeInfo]:
        """Emit statements producing a length-`n` sequence variable, returning `(seq_var, type_info)`."""
        if seq_dist_map is None:
            seq_dist_map = {}

        # Reference to an already-materialized sequence variable
        if isinstance(expr, str) and expr in seq_vmap:
            if target_var is not None and target_var != seq_vmap[expr]:
                stmts.append(f"{target_var} = {seq_vmap[expr]}")
                return target_var, seq_tmap[expr]
            return seq_vmap[expr], seq_tmap[expr]

        if _is_const_atom(expr):
            cs, ct = self._emit_const(expr)
            dest = target_var or self.ctx.fresh_tmp("_cseq")
            stmts.append(f"{dest} = [{cs}] * n")
            return dest, ct

        if not isinstance(expr, list) or not expr:
            dest = target_var or self.ctx.fresh_tmp("_z")
            stmts.append(f"{dest} = [0.0] * n")
            return dest, _TypeInfo(kind="real")

        h = expr[0]
        if h == "quote":
            return self._emit_seq_expr(f"'{expr[1]}", seq_vmap, seq_tmap, stmts, target_var=target_var, seq_dist_map=seq_dist_map)

        if h in _KERNEL_HEADS:
            wv, hv, anti = self._emit_kernel(expr, seq_vmap, seq_tmap, stmts)
            dest = target_var or self.ctx.fresh_tmp("_ker")
            stmts.append(f"{dest} = ({wv}, {hv})")
            return dest, _TypeInfo(kind="kernel", anti_kernel=anti)

        if h == "rank~":
            self.ctx.need_helper("soft_rank")
            vs, _ = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("rk")
            stmts.append(f"{dest} = _soft_rank({vs}, {self.prog.causal!r})")
            return dest, _TypeInfo(kind="real")

        if h == "hist-of":
            self.ctx.need_helper("hist_of")
            vs, _ = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("freq")
            stmts.append(f"{dest} = _hist_of({vs}, {self.prog.causal!r})")
            return dest, _TypeInfo(kind="real")

        if h == "mean" and not self.prog.causal:
            vs, vt = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("mu")
            if vt.kind == "vec":
                dom = vt.domain or self.ctx.out_dim or 1
                m_var = self.ctx.fresh_tmp("_mvec")
                stmts.append(f"{m_var} = [sum(_row[_k] for _row in {vs}) / n for _k in range({dom})]")
                stmts.append(f"{dest} = [list({m_var}) for _ in range(n)]")
                return dest, _TypeInfo(kind="vec", domain=dom)
            m_var = self.ctx.fresh_tmp("_m")
            stmts.append(f"{m_var} = sum({vs}) / n")
            stmts.append(f"{dest} = [{m_var}] * n")
            return dest, _TypeInfo(kind="real")

        if h == "exists?" and not self.prog.causal:
            ps, pt = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("has_match")
            if pt.kind == "bool" and not pt.nullable:
                stmts.append(f"{dest} = [any({ps})] * n")
            else:
                stmts.append(f"{dest} = [any(_v > 0.5 for _v in {ps})] * n")
            return dest, _TypeInfo(kind="bool", domain=2, is_int=True)

        if h == "gather":
            addr_s, at = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            val_s, vt = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("gathered")
            if not self.prog.causal:
                stmts.append(
                    f"{dest} = [{val_s}[int(_a)] if 0 <= int(_a) < n else 0 for _a in {addr_s}]"
                )
            else:
                stmts.append(
                    f"{dest} = [{val_s}[int(_a)] if 0 <= int(_a) <= _i else 0 for _i, _a in enumerate({addr_s})]"
                )
            return dest, _TypeInfo(kind=vt.kind, domain=vt.domain, nullable=vt.nullable, is_tok_str=vt.is_tok_str, is_int=vt.is_int)

        if h == "fetch":
            wv, hv, anti = self._emit_kernel(expr[1], seq_vmap, seq_tmap, stmts)
            val_s, vt = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            has_def = len(expr) >= 4
            def_s = "None"
            dt: _TypeInfo | None = None
            if has_def:
                def_s, dt = self._emit_seq_expr(expr[3], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            dest = target_var or self.ctx.alloc_local("fetched")
            nullable = (dt is not None and dt.nullable) or (not has_def and vt.nullable)

            if anti and vt.kind in ("enum", "pos"):
                self.ctx.need_helper("anti_fetch_enum")
                dom_s = "n" if vt.kind == "pos" else (repr(vt.domain) if vt.domain is not None else "None")
                stmts.append(f"{dest} = _anti_fetch_enum({wv}, {hv}, {val_s}, {dom_s}, {def_s})")
                return dest, _TypeInfo(
                    kind=vt.kind, domain=vt.domain, nullable=nullable, is_tok_str=vt.is_tok_str, is_int=not vt.is_tok_str
                )
            if not anti and vt.kind == "enum":
                self.ctx.need_helper("fetch_enum")
                stmts.append(f"{dest} = _fetch_enum({wv}, {hv}, {val_s}, {def_s})")
                has_sd = (not has_def) or (dt is not None and dt.nullable)
                if need_dist and has_sd:
                    self.ctx.need_helper("fetch_enum_dist")
                    sd_v = self.ctx.fresh_tmp("_dist")
                    def_is_none = dt is not None and dt.nullable
                    stmts.append(f"{sd_v} = _fetch_enum_dist({wv}, {hv}, {val_s}, {def_is_none!r})")
                    seq_dist_map[dest] = sd_v
                return dest, _TypeInfo(
                    kind=vt.kind, domain=vt.domain, nullable=nullable, is_tok_str=vt.is_tok_str,
                    is_int=vt.is_int, has_sparse_dist=has_sd,
                )
            if vt.kind == "vec":
                self.ctx.need_helper("fetch_vec")
                stmts.append(f"{dest} = _fetch_vec({wv}, {hv}, {val_s}, {def_s}, anti={anti!r})")
                return dest, _TypeInfo(kind="vec", domain=vt.domain)
            self.ctx.need_helper("fetch_scalar")
            stmts.append(f"{dest} = _fetch_scalar({wv}, {hv}, {val_s}, {def_s}, anti={anti!r})")
            return dest, _TypeInfo(kind=vt.kind, domain=vt.domain, nullable=nullable, is_int=False)

        if h == "gated-pool":
            wv, hv, anti = self._emit_kernel(expr[1], seq_vmap, seq_tmap, stmts)
            by_s, by_t = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            fn = expr[3]
            param, fn_body = str(fn[1][0]), fn[2]
            dest = target_var or self.ctx.alloc_local("pooled")
            c_var = self.ctx.alloc_local(param)
            dom_s = repr(by_t.domain) if by_t.domain is not None else f"(max({by_s}) + 1 if {by_s} else 0)"
            stmts.append(f"{dest} = [0.0] * n")
            stmts.append(f"for {c_var} in sorted(set({by_s})):")
            stmts.append(f"    if {c_var} < 0 or {c_var} >= {dom_s}:")
            stmts.append("        continue")
            sub_stmts: list[str] = []
            c_seq = self.ctx.fresh_tmp("_cseq")
            sub_stmts.append(f"{c_seq} = [{c_var}] * n")
            sub_vmap = dict(seq_vmap)
            sub_tmap = dict(seq_tmap)
            sub_vmap[param] = c_seq
            sub_tmap[param] = _TypeInfo(kind="enum", domain=by_t.domain, is_int=True)
            vc_s, _ = self._emit_seq_expr(fn_body, sub_vmap, sub_tmap, sub_stmts, seq_dist_map=seq_dist_map)
            sign_s = "-" if anti else ""
            sub_stmts.append(f"for _i in range(n):")
            sub_stmts.append(f"    if {by_s}[_i] == {c_var}:")
            sub_stmts.append(f"        {dest}[_i] = {sign_s}sum(_w * _v for _w, _v in zip({wv}[_i], {vc_s}))")
            for sl in sub_stmts:
                stmts.append("    " + sl)
            return dest, _TypeInfo(kind="real")

        if h in ("let", "let*"):
            sub_v = dict(seq_vmap)
            sub_t = dict(seq_tmap)
            if h == "let":
                bound = []
                for b in expr[1]:
                    b_raw = str(b[0])
                    b_var = self.ctx.alloc_local(b_raw)
                    bs, bt = self._emit_seq_expr(b[1], seq_vmap, seq_tmap, stmts, target_var=b_var, seq_dist_map=seq_dist_map)
                    bound.append((b_raw, bs, bt))
                for b_raw, bs, bt in bound:
                    sub_v[b_raw] = bs
                    sub_t[b_raw] = bt
            else:
                for b in expr[1]:
                    b_raw = str(b[0])
                    b_var = self.ctx.alloc_local(b_raw)
                    bs, bt = self._emit_seq_expr(b[1], sub_v, sub_t, stmts, target_var=b_var, seq_dist_map=seq_dist_map)
                    sub_v[b_raw] = bs
                    sub_t[b_raw] = bt
            res_s, res_t = "", _TypeInfo()
            for idx, e in enumerate(expr[2:]):
                tv = target_var if idx == len(expr[2:]) - 1 else None
                res_s, res_t = self._emit_seq_expr(
                    e, sub_v, sub_t, stmts, target_var=tv, seq_dist_map=seq_dist_map, need_dist=need_dist
                )
            return res_s, res_t

        # Propagate `sparse_dist` through `if` and `at` when needed by downstream `copy`!
        if need_dist and h == "if":
            c_seq, ct = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            t_seq, tt = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map, need_dist=True)
            f_seq, ft = self._emit_seq_expr(expr[3], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map, need_dist=True)
            dest = target_var or self.ctx.fresh_tmp("_if")
            stmts.append(f"{dest} = [{t_seq}[_i] if {c_seq}[_i] else {f_seq}[_i] for _i in range(n)]")
            if t_seq in seq_dist_map and expr[3] == "'none":
                sd_v = self.ctx.fresh_tmp("_dist")
                stmts.append(f"{sd_v} = [{seq_dist_map[t_seq]}[_i] if {c_seq}[_i] else {{}} for _i in range(n)]")
                seq_dist_map[dest] = sd_v
            elif f_seq in seq_dist_map and expr[2] == "'none":
                sd_v = self.ctx.fresh_tmp("_dist")
                stmts.append(f"{sd_v} = [{{}} if {c_seq}[_i] else {seq_dist_map[f_seq]}[_i] for _i in range(n)]")
                seq_dist_map[dest] = sd_v
            dom = tt.domain if tt.domain is not None else ft.domain
            return dest, _TypeInfo(
                kind=tt.kind if not tt.nullable else ft.kind,
                domain=dom,
                nullable=tt.nullable or ft.nullable,
                is_tok_str=tt.is_tok_str or ft.is_tok_str,
                is_int=(tt.is_int or tt.nullable) and (ft.is_int or ft.nullable),
                has_sparse_dist=dest in seq_dist_map,
            )

        if need_dist and h == "at":
            p_seq, _ = self._emit_seq_expr(expr[1], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map)
            v_seq, vt = self._emit_seq_expr(expr[2], seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map, need_dist=True)
            dest = target_var or self.ctx.fresh_tmp("_at")
            zero = f"[0.0] * {vt.domain or 1}" if vt.kind == "vec" else ("0" if vt.is_int else "0.0")
            stmts.append(f"{dest} = [{v_seq}[_i] if {p_seq}[_i] else {zero} for _i in range(n)]")
            if v_seq in seq_dist_map:
                sd_v = self.ctx.fresh_tmp("_dist")
                stmts.append(f"{sd_v} = [{seq_dist_map[v_seq]}[_i] if {p_seq}[_i] else {{}} for _i in range(n)]")
                seq_dist_map[dest] = sd_v
            return dest, _TypeInfo(kind=vt.kind, domain=vt.domain, is_tok_str=vt.is_tok_str, is_int=vt.is_int, has_sparse_dist=dest in seq_dist_map)

        # General elementwise / causal-subform / combine sequence pass!
        # First materialize any non-streamable subexpressions (e.g. `fetch` inside `(+ p1 (fetch ...))`)
        mat_expr, sub_vmap, sub_tmap = self._materialize_non_step_subexprs(expr, seq_vmap, seq_tmap, stmts, seq_dist_map)

        dest = target_var or self.ctx.fresh_tmp("_seq")
        step_vmap: dict[str, str] = {}
        step_dist_map: dict[str, str] = {}
        for k, sv in sub_vmap.items():
            if k == "n":
                step_vmap[k] = "n"
            elif k == "pos" and sv == "pos":
                step_vmap[k] = "t"
            else:
                step_vmap[k] = f"{sv}[t]"
                if sv in seq_dist_map:
                    step_dist_map[k] = f"{seq_dist_map[sv]}[t]"

        state_inits: list[str] = []
        post_updates: list[str] = []
        loop_stmts: list[str] = []
        store_map: dict[str, tuple[str, _TypeInfo]] = {}
        res_s, res_t = self._emit_step_expr(
            mat_expr,
            step_vmap,
            sub_tmap,
            loop_stmts,
            state_inits,
            post_updates,
            store_map,
            step_dist_map,
            in_loop=True,
        )
        stmts.extend(state_inits)
        if not loop_stmts and not post_updates and not state_inits:
            stmts.append(f"{dest} = [{res_s} for t in range(n)]")
        else:
            stmts.append(f"{dest} = []")
            stmts.append("for t in range(n):")
            for ls in loop_stmts:
                stmts.append("    " + ls)
            stmts.append(f"    {dest}.append({res_s})")
            for pu in post_updates:
                stmts.append("    " + pu)
        return dest, res_t

    def _materialize_non_step_subexprs(
        self,
        expr: Any,
        seq_vmap: dict[str, str],
        seq_tmap: dict[str, _TypeInfo],
        stmts: list[str],
        seq_dist_map: dict[str, str],
    ) -> tuple[Any, dict[str, str], dict[str, _TypeInfo]]:
        """Replace any attention/sequence-only subexpressions inside `expr` with materialized sequence vars."""
        sub_v = dict(seq_vmap)
        sub_t = dict(seq_tmap)
        non_step_heads = _KERNEL_HEADS | {"fetch", "gated-pool", "rank~", "hist-of", "gather"}

        def _walk(e: Any, *, under_copy: bool = False) -> Any:
            if not isinstance(e, list) or not e:
                return e
            h = e[0]
            if not isinstance(h, str):
                return [_walk(a, under_copy=under_copy) for a in e]
            if h in ("quote", "?"):
                return e
            if h == "bin" and len(e) == 3 and isinstance(e[2], list):
                return [h, _walk(e[1]), [_walk(c) for c in e[2]]]
            if h in non_step_heads or (h in ("mean", "exists?") and not self.prog.causal):
                tmp_key = self.ctx.fresh_tmp("_mat")
                sv, st = self._emit_seq_expr(
                    e, sub_v, sub_t, stmts, target_var=tmp_key, seq_dist_map=seq_dist_map, need_dist=under_copy
                )
                sub_v[tmp_key] = sv
                sub_t[tmp_key] = st
                return tmp_key
            if h == "copy" and len(e) >= 2:
                return [h, _walk(e[1], under_copy=True), *(_walk(a) for a in e[2:])]
            if h == "in?" and len(e) == 3 and isinstance(e[2], list):
                return [h, _walk(e[1]), [_walk(v) for v in e[2]]]
            if h == "cond":
                return [h, *[["else" if cl[0] == "else" else _walk(cl[0]), _walk(cl[1])] for cl in e[1:]]]
            if h == "case":
                return [h, _walk(e[1]), *[[cl[0], _walk(cl[1])] for cl in e[2:]]]
            if h in ("let", "let*"):
                binds = [[b[0], _walk(b[1])] for b in e[1]]
                return [h, binds, *(_walk(x) for x in e[2:])]
            if h == "combine":
                out_r = [h]
                for r in e[1:]:
                    if isinstance(r, list) and r and r[0] == "copy":
                        out_r.append(_walk(r))
                    elif isinstance(r, list) and len(r) in (3, 4) and r[0] in ("boost", "suppress"):
                        _, inner = _unwrap_out(r[2])
                        if shrdlu._is_target_list(inner):
                            w_part = [_walk(r[3])] if len(r) == 4 else []
                            out_r.append([r[0], _walk(r[1]), r[2], *w_part])
                        else:
                            out_r.append([r[0], *(_walk(a) for a in r[1:])])
                    else:
                        out_r.append(_walk(r))
                return out_r
            return [h, *(_walk(a) for a in e[1:])]

        return _walk(expr), sub_v, sub_t

    # --- Top-level assembly: pure streaming vs hybrid vs sequence ---

    def _emit_pure_streaming(self) -> tuple[list[str], _TypeInfo]:
        """Emit a single fused `for t, tok in enumerate(tokens):` streaming loop!"""
        is_disc = self.prog.vocab is not None or self.prog.tokenizer is not None
        seq_param = "tokens" if is_disc else "xs"
        elem_var = "tok" if is_disc else "x_val"

        vmap: dict[str, str] = {"n": "n"}
        tmap: dict[str, _TypeInfo] = dict(self.base_types)
        if is_disc:
            vmap["in"] = elem_var
        else:
            vmap["x"] = elem_var
        if not self.prog.nope:
            vmap["pos"] = "t"

        state_inits: list[str] = []
        loop_stmts: list[str] = []
        post_updates: list[str] = []
        store_map: dict[str, tuple[str, _TypeInfo]] = {}

        body = self.prog.body
        n_forms = len(body)
        final_s = "0"
        final_t = _TypeInfo()

        for idx, form in enumerate(body):
            is_last = idx == n_forms - 1
            if not is_last and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                raw_name = str(form[1])
                py_name = self.ctx.alloc_local(raw_name, prefer_exact=True)
                rhs = form[2]
                gloss = self.glosses.get(raw_name)
                before_len = len(loop_stmts)
                val_s, val_t = self._emit_step_expr(
                    rhs, vmap, tmap, loop_stmts, state_inits, post_updates, store_map,
                    in_loop=True, target_var=py_name,
                )
                if val_s != py_name:
                    comment = f"  # {gloss}" if gloss else ""
                    loop_stmts.append(f"{py_name} = {val_s}{comment}")
                elif gloss and len(loop_stmts) > before_len:
                    loop_stmts[before_len] = f"{loop_stmts[before_len]}  # {gloss}"
                vmap[raw_name] = py_name
                tmap[raw_name] = val_t
            else:
                final_s, final_t = self._emit_step_expr(
                    form, vmap, tmap, loop_stmts, state_inits, post_updates, store_map,
                    in_loop=True,
                )

        # Check if `t` or `n` is actually referenced in the generated code
        all_inner = "\n".join(state_inits + loop_stmts + post_updates + [final_s])
        uses_t = bool(re.search(r"\bt\b", all_inner))
        uses_n = bool(re.search(r"\bn\b", all_inner))

        fn_lines: list[str] = []
        if uses_n:
            fn_lines.append(f"n = len({seq_param})")
        fn_lines.extend(state_inits)

        elem_ty = _format_type_annotation(final_t, self.ctx.is_tok)
        if self.prog.readout == "all":
            fn_lines.append(f"outputs: list[{elem_ty}] = []")
        else:
            default_res = "{}" if (final_t.kind == "logits" and self.ctx.is_tok) else (
                f"[0.0] * {self.ctx.out_dim}" if final_t.kind == "logits" else "None"
            )
            res_var = self.ctx.alloc_local("result")
            fn_lines.append(f"{res_var}: Any = {default_res}")
            self.ctx.imports.add("from typing import Any")

        if uses_t:
            fn_lines.append(f"for t, {elem_var} in enumerate({seq_param}):")
        else:
            fn_lines.append(f"for {elem_var} in {seq_param}:")

        for ls in loop_stmts:
            fn_lines.append("    " + ls)
        if self.prog.readout == "all":
            fn_lines.append(f"    outputs.append({final_s})")
        else:
            fn_lines.append(f"    {res_var} = {final_s}")
        for pu in post_updates:
            fn_lines.append("    " + pu)

        if self.prog.readout == "all":
            fn_lines.append("return outputs")
        else:
            fn_lines.append(f"return {res_var}")
        return fn_lines, final_t

    def _emit_hybrid_or_sequence(self) -> tuple[list[str], _TypeInfo]:
        """Emit hybrid (causal streaming prefix + sequence passes) or full sequence-level code."""
        is_disc = self.prog.vocab is not None or self.prog.tokenizer is not None
        seq_param = "tokens" if is_disc else "xs"
        elem_var = "tok" if is_disc else "x_val"

        seq_vmap: dict[str, str] = {"n": "n"}
        seq_tmap: dict[str, _TypeInfo] = dict(self.base_types)
        seq_dist_map: dict[str, str] = {}
        if is_disc:
            seq_vmap["in"] = seq_param
        else:
            seq_vmap["x"] = seq_param

        stmts: list[str] = [f"n = len({seq_param})"]
        if not self.prog.nope:
            stmts.append("pos = list(range(n))")
            seq_vmap["pos"] = "pos"

        body = self.prog.body
        n_forms = len(body)

        # Identify maximal streamable causal prefix (at least 1 non-trivial binding before first attention form)
        prefix_end = 0
        if self.prog.causal:
            avail = set(seq_vmap.keys())
            for idx in range(n_forms - 1):
                form = body[idx]
                if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                    if _is_streamable_expr(form[2], self.prog, avail):
                        avail.add(str(form[1]))
                        prefix_end = idx + 1
                        continue
                break

        # Emit fused causal prefix if prefix_end > 0
        if prefix_end > 0:
            # Determine which prefix bindings are read by the remainder of the program
            needed_after: set[str] = set()
            for form in body[prefix_end:]:
                shrdlu_opt._collect_free_refs(form, needed_after, include_holes=True)

            step_vmap: dict[str, str] = {"n": "n"}
            step_tmap: dict[str, _TypeInfo] = dict(self.base_types)
            if is_disc:
                step_vmap["in"] = elem_var
            else:
                step_vmap["x"] = elem_var
            if not self.prog.nope:
                step_vmap["pos"] = "t"

            state_inits: list[str] = []
            loop_stmts: list[str] = []
            post_updates: list[str] = []
            store_map: dict[str, tuple[str, _TypeInfo]] = {}
            rec_lists: list[tuple[str, str, str, _TypeInfo]] = []  # (raw_name, list_var, step_var, ti)

            for idx in range(prefix_end):
                form = body[idx]
                raw_name = str(form[1])
                rhs = form[2]
                gloss = self.glosses.get(raw_name)
                if raw_name in needed_after:
                    list_var = self.ctx.alloc_local(raw_name, prefer_exact=True)
                    step_var = self.ctx.alloc_local(f"{raw_name}_t")
                else:
                    list_var = ""
                    step_var = self.ctx.alloc_local(raw_name, prefer_exact=True)
                before_len = len(loop_stmts)
                val_s, val_t = self._emit_step_expr(
                    rhs, step_vmap, step_tmap, loop_stmts, state_inits, post_updates, store_map,
                    in_loop=True, target_var=step_var,
                )
                if val_s != step_var:
                    comment = f"  # {gloss}" if gloss else ""
                    loop_stmts.append(f"{step_var} = {val_s}{comment}")
                elif gloss and len(loop_stmts) > before_len:
                    loop_stmts[before_len] = f"{loop_stmts[before_len]}  # {gloss}"
                step_vmap[raw_name] = step_var
                step_tmap[raw_name] = val_t
                if list_var:
                    rec_lists.append((raw_name, list_var, step_var, val_t))

            stmts.extend(state_inits)
            for raw_name, list_var, _, val_t in rec_lists:
                if val_t.kind == "store":
                    self.ctx.imports.add("from typing import Any")
                ty = _format_type_annotation(val_t, self.ctx.is_tok)
                stmts.append(f"{list_var}: list[{ty}] = []")
            all_inner = "\n".join(state_inits + loop_stmts + post_updates)
            uses_t = bool(re.search(r"\bt\b", all_inner))
            stmts.append(f"for t, {elem_var} in enumerate({seq_param}):" if uses_t else f"for {elem_var} in {seq_param}:")
            for ls in loop_stmts:
                stmts.append("    " + ls)
            for _, list_var, step_var, val_t in rec_lists:
                if val_t.kind == "store":
                    if val_t.val_info is not None and val_t.val_info.kind == "vec":
                        stmts.append(f"    {list_var}.append({{_k: list(_v) for _k, _v in {step_var}.items()}})")
                    else:
                        stmts.append(f"    {list_var}.append(dict({step_var}))")
                elif val_t.kind == "vec":
                    stmts.append(f"    {list_var}.append(list({step_var}))")
                else:
                    stmts.append(f"    {list_var}.append({step_var})")
            for pu in post_updates:
                stmts.append("    " + pu)
            for raw_name, list_var, _, val_t in rec_lists:
                seq_vmap[raw_name] = list_var
                seq_tmap[raw_name] = val_t

        # Emit remaining sequence-level bindings and final expression
        final_seq = ""
        final_t = _TypeInfo()
        for idx in range(prefix_end, n_forms):
            form = body[idx]
            is_last = idx == n_forms - 1
            if not is_last and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                raw_name = str(form[1])
                py_name = self.ctx.alloc_local(raw_name, prefer_exact=True)
                gloss = self.glosses.get(raw_name)
                before_len = len(stmts)
                need_d = raw_name in self.copy_sources
                sv, st = self._emit_seq_expr(
                    form[2], seq_vmap, seq_tmap, stmts,
                    target_var=py_name, seq_dist_map=seq_dist_map, need_dist=need_d,
                )
                if gloss and len(stmts) > before_len:
                    stmts[before_len] = f"{stmts[before_len]}  # {gloss}"
                seq_vmap[raw_name] = sv
                seq_tmap[raw_name] = st
            else:
                final_seq, final_t = self._emit_seq_expr(
                    form, seq_vmap, seq_tmap, stmts, seq_dist_map=seq_dist_map
                )

        # Round `pos` float outputs on classification readouts (`out > 1`)
        round_pos = final_t.kind == "pos" and not final_t.is_int and self.ctx.out_dim != 1
        if self.prog.readout == "last":
            if round_pos:
                stmts.append(f"return int(round({final_seq}[-1]))")
            else:
                stmts.append(f"return {final_seq}[-1]")
        else:
            if round_pos:
                stmts.append(f"return [int(round(_v)) for _v in {final_seq}]")
            else:
                stmts.append(f"return {final_seq}")
        return stmts, final_t

    def emit(self) -> str:
        # Decide pure streaming vs hybrid/sequence
        avail = set(self.base_types.keys())
        pure_stream = self.prog.causal
        if pure_stream:
            for idx, form in enumerate(self.prog.body):
                is_last = idx == len(self.prog.body) - 1
                if not is_last and isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                    if not _is_streamable_expr(form[2], self.prog, avail):
                        pure_stream = False
                        break
                    avail.add(str(form[1]))
                else:
                    if not _is_streamable_expr(form, self.prog, avail):
                        pure_stream = False
                        break

        if pure_stream:
            body_lines, final_t = self._emit_pure_streaming()
        else:
            body_lines, final_t = self._emit_hybrid_or_sequence()

        # Check if `Any` or `Callable` is needed in annotations/helpers
        body_blob = "\n".join(body_lines + self.ctx.helpers + self.ctx.rule_tables)
        if re.search(r"\bAny\b", body_blob):
            self.ctx.imports.add("from typing import Any")
        if re.search(r"\bCallable\b", body_blob):
            self.ctx.imports.add("from typing import Callable")
        # Consolidate typing imports cleanly
        typing_names = sorted(
            nm
            for imp in list(self.ctx.imports)
            if imp.startswith("from typing import ")
            for nm in [s.strip() for s in imp[len("from typing import "):].split(",")]
        )
        other_imports = sorted(imp for imp in self.ctx.imports if not imp.startswith("from typing import "))
        import_lines = ["from __future__ import annotations"]
        if other_imports:
            import_lines.append("")
            import_lines.extend(other_imports)
        if typing_names:
            if not other_imports:
                import_lines.append("")
            import_lines.append(f"from typing import {', '.join(dict.fromkeys(typing_names))}")

        # Header comment
        hdr_parts = [self.prog.arch, f"n={self.prog.n}"]
        if self.prog.tokenizer:
            hdr_parts.append(f"tokenizer={self.prog.tokenizer!r}")
        elif self.prog.vocab is not None:
            hdr_parts.append(f"vocab={self.prog.vocab}")
        else:
            hdr_parts.append("val")
        hdr_parts.append(f"out={self.prog.out}")
        hdr_parts.append(f"readout={self.prog.readout}")
        if self.prog.causal:
            hdr_parts.append("causal")
        if self.prog.nope:
            hdr_parts.append("nope")
        header_comment = f"# Detranspiled from shrdlu ({', '.join(hdr_parts)})"

        sections: list[str] = [header_comment + "\n" + "\n".join(import_lines)]

        if self.ctx.constants:
            sections.append("\n".join(defn for _, defn in self.ctx.constants))

        if self.ctx.helpers:
            sections.append("\n\n".join(self.ctx.helpers))

        if self.ctx.rule_tables:
            sections.append("\n\n".join(self.ctx.rule_tables))

        # Decorator fallback + function signature
        dec_block: list[str] = []
        if self.include_decorator:
            dec_block.append("def shrdlu_program(**_):")
            dec_block.append("    return lambda fn: fn")
            dec_block.append("")
            dec_args = [f"arch={self.prog.arch!r}", f"n={self.prog.n}"]
            if self.prog.tokenizer is not None:
                dec_args.append(f"tokenizer={self.prog.tokenizer!r}")
            elif self.prog.vocab is not None:
                dec_args.append(f"vocab={self.prog.vocab}")
            else:
                dec_args.append("val=True")
            dec_args.append(f"out={self.prog.out}")
            dec_args.append(f"readout={self.prog.readout!r}")
            dec_args.append(f"causal={self.prog.causal!r}")
            dec_args.append(f"nope={self.prog.nope!r}")
            dec_block.append(f"@shrdlu_program({', '.join(dec_args)})")

        if self.prog.tokenizer is not None:
            in_sig = "tokens: list[str]"
        elif self.prog.vocab is not None:
            in_sig = "tokens: list[int]"
        else:
            in_sig = "xs: list[float]"
        elem_ty = _format_type_annotation(final_t, self.ctx.is_tok)
        ret_ty = f"list[{elem_ty}]" if self.prog.readout == "all" else elem_ty

        fn_block = dec_block + [f"def {self.func_name}({in_sig}) -> {ret_ty}:"]
        fn_block.extend("    " + line for line in body_lines)
        sections.append("\n".join(fn_block))

        return "\n\n".join(sections) + "\n"


# --- Public API ----------------------------------------------------------------------------------

def detranspile(
    prog: shrdlu.Program | str,
    *,
    simplify: bool = True,
    func_name: str = "run",
    include_decorator: bool = True,
    glosses: dict[str, str] | None = None,
    harden: bool = False,
) -> str:
    """Detranspile a `shrdlu.Program` (or `.shrdlu` string) into standalone Python 3 source code.

    Args:
        prog: Parsed `shrdlu.Program` or `.shrdlu` source text.
        simplify: Run exact `shrdlu_opt.simplify_shrdlu` before lowering (preserves `(?)` holes).
        func_name: Name of the emitted Python entry-point function.
        include_decorator: Emit inline `@shrdlu_program(...)` metadata decorator + standalone fallback.
        glosses: Optional `{binding_name: comment}` inline glosses.
        harden: Lower provably mutually-exclusive token-set rules in `(combine ...)` into `if / elif`.
    """
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    issues = shrdlu.check_program(p)
    if issues:
        raise ValueError("invalid shrdlu program: " + "; ".join(issues))
    prepared = _prepare_program(p, simplify=simplify)
    return _Detranspiler(
        prepared,
        func_name=func_name,
        include_decorator=include_decorator,
        glosses=glosses,
        harden=harden,
    ).emit()


def exec_detranspiled(code: str, func_name: str = "run") -> Callable[..., Any]:
    """Compile and execute detranspiled Python source in a clean namespace; return `func_name`."""
    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "shrdlu_program": lambda **_: (lambda fn: fn),
    }
    exec(compile(code, "<detranspiled>", "exec"), ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise KeyError(f"detranspiled code did not define callable {func_name!r}")
    return fn


def _collect_str_lits(expr: Any, out: set[str]) -> None:
    if asm.is_str_lit(expr):
        out.add(_unquote_tok(expr))
        return
    if isinstance(expr, list):
        for a in expr:
            _collect_str_lits(a, out)


def verify_detranspiled(
    prog: shrdlu.Program | str,
    x: torch.Tensor,
    *,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    atol: float = 1e-5,
    simplify: bool = True,
    harden: bool = False,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Verify detranspiled Python matches `shrdlu.eval_program` on batch `x` (strictly on CPU)."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    x_cpu = x.detach().cpu()

    # Resolve tokenizer helpers when `p.tokenizer` is declared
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

    # Infer `vocab_size` cleanly for mock tokenizers where `p.out == 0`
    eff_vocab = vocab_size
    if eff_vocab is None and p.out <= 0:
        max_id = int(x_cpu.max().item()) if x_cpu.numel() else 0
        if enc_fn is not None:
            lits: set[str] = set()
            _collect_str_lits(p.body, lits)
            for s in lits:
                ids = enc_fn(s)
                if len(ids) == 1 and ids[0] > max_id:
                    max_id = int(ids[0])
        eff_vocab = max(1, max_id + 1)

    ev = shrdlu.eval_program(
        p,
        x_cpu,
        encode_token=enc_fn,
        tokenizer=hf_tok,
        vocab_size=eff_vocab,
    )
    code = detranspile(p, simplify=simplify, harden=harden)
    fn = exec_detranspiled(code)

    B, T = x_cpu.shape
    out_dim = int(ev.value.data.shape[-1]) if ev.value.data.ndim == 3 else (
        int(eff_vocab) if eff_vocab is not None else int(p.out)
    )
    if out_dim <= 0:
        out_dim = max(1, int(x_cpu.max().item()) + 1 if x_cpu.numel() else 1)

    is_logits = ev.value.kind == "logits" or ev.value.data.ndim == 3
    is_scalar_reg = (not is_logits) and out_dim == 1

    total = 0
    matched = 0
    max_abs_err = 0.0

    for b in range(B):
        row = x_cpu[b].tolist()
        if p.tokenizer and dec_fn is not None:
            seq: list[Any] = [dec_fn(int(v)) for v in row]
        elif p.vocab is not None or p.tokenizer is not None:
            seq = [int(v) for v in row]
        else:
            seq = [float(v) for v in row]

        py_res = fn(seq)
        py_steps = [py_res] if p.readout == "last" else list(py_res)
        if p.readout == "all" and len(py_steps) != T:
            raise AssertionError(f"detranspiled output length {len(py_steps)} != T={T}")

        for s_idx, py_step in enumerate(py_steps):
            total += 1
            t_idx = (T - 1) if p.readout == "last" else s_idx

            if is_logits:
                ref_vec = ev.value.data[b, -1] if p.readout == "last" else ev.value.data[b, t_idx]
                ref_list = ref_vec.tolist()
                if isinstance(py_step, dict):
                    py_vec = [0.0] * out_dim
                    for k, v in py_step.items():
                        if isinstance(k, int):
                            ki = k
                        else:
                            if enc_fn is None:
                                raise ValueError(f"cannot encode string logit key {k!r} without encode_token")
                            ids = enc_fn(str(k))
                            if len(ids) != 1:
                                raise ValueError(f"string logit key {k!r} encoded to {ids!r}")
                            ki = int(ids[0])
                        if 0 <= ki < out_dim:
                            py_vec[ki] = float(v)
                else:
                    py_vec = [float(v) for v in py_step]
                step_err = max((abs(a - b_) for a, b_ in zip(py_vec, ref_list)), default=0.0)
                if step_err > max_abs_err:
                    max_abs_err = step_err
                py_pred = max(range(out_dim), key=py_vec.__getitem__)
                ref_pred = int(ev.preds[b].item()) if p.readout == "last" else int(ev.preds[b, t_idx].item())
                if py_pred == ref_pred and step_err <= atol:
                    matched += 1
            elif is_scalar_reg:
                ref_raw = float(ev.value.data[b, t_idx].item())
                py_f = float(py_step)
                step_err = abs(py_f - ref_raw)
                if step_err > max_abs_err:
                    max_abs_err = step_err
                if step_err <= atol:
                    matched += 1
            else:
                ref_pred = int(ev.preds[b].item()) if p.readout == "last" else int(ev.preds[b, t_idx].item())
                if py_step is None:
                    py_int = out_dim - 1
                    step_err = float(abs(py_int - ref_pred))
                elif isinstance(py_step, bool):
                    py_int = int(py_step)
                    step_err = float(abs(py_int - ref_pred))
                elif isinstance(py_step, int):
                    py_int = py_step
                    step_err = float(abs(py_int - ref_pred))
                elif isinstance(py_step, str) and enc_fn is not None:
                    ids = enc_fn(py_step)
                    py_int = int(ids[0]) if len(ids) == 1 else -1
                    step_err = float(abs(py_int - ref_pred))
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
