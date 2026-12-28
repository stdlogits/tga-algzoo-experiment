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
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .. import shrdlu
from ..etaoin import asm
from ..shrdlu import opt as shrdlu_opt

# --- Constants & reserved identifiers ------------------------------------------------------------

_RESERVED_IDENTS: frozenset[str] = frozenset(keyword.kwlist) | frozenset(
    {
        "None", "True", "False", "match", "case", "type",
        "int", "float", "str", "bool", "list", "dict", "set", "tuple", "frozenset",
        "min", "max", "abs", "sum", "len", "range", "round", "all", "any", "enumerate", "zip",
        "math", "Any", "Callable", "shrdlu_program", "opaque_hole",
        "s3_mul", "d4_mul", "tokens", "xs", "outputs", "t", "n",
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

    def is_real_like(self) -> bool:
        return self.kind == "real" or (self.kind == "vec" and self.elem == "real")

    def is_discrete(self) -> bool:
        return self.kind in ("int", "bool") or (self.kind == "vec" and self.elem in ("int", "bool"))


_VT_REAL = _VType("real")
_VT_BOOL = _VType("bool", domain=2)


def _vt_int(domain: int | None = None, *, nullable: bool = False) -> _VType:
    return _VType("int", domain=domain, nullable=nullable)


def _vt_vec(
    length: int | None,
    elem: str = "real",
    *,
    nullable: bool = False,
    sparse: bool = False,
) -> _VType:
    return _VType("vec", length=length, elem=elem, nullable=nullable, sparse=sparse)


def _vt_dict(
    key_is_vec: bool,
    val_type: _VType,
    mode: str = "overwrite",
) -> _VType:
    return _VType("dict", dict_key_is_vec=key_is_vec, dict_val=val_type, dict_mode=mode)


# --- Pipe-only preprocessor (keeps all idiomatic v4 macros intact) -------------------------------

def _expand_pipes(expr: Any) -> Any:
    """Expand only `(-> x step ...)` pipes; keep all other v4 macros for idiomatic emission."""
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "?":
        return copy.deepcopy(expr)
    if h == "->":
        acc = expr[1]
        for step in expr[2:]:
            if isinstance(step, list) and step:
                acc = [step[0], acc, *step[1:]]
            else:
                acc = [step, acc]
        return _expand_pipes(acc)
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
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h == "?":
        return False
    if isinstance(h, str) and h in forms:
        return True
    return any(_has_any_form(e, forms) for e in expr[1:])


def _mentions_any(expr: Any, names: set[str], *, shadowed: frozenset[str] = frozenset()) -> bool:
    if isinstance(expr, str):
        return expr in names and expr not in shadowed
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h == "?":
        return any(_mentions_any(a, names, shadowed=shadowed) for a in expr[1][1:])
    if h == "at" and len(expr) == 3:
        if expr[1] in names and expr[1] not in shadowed:
            return True
        return _mentions_any(expr[2], names, shadowed=shadowed)
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        jv = expr[1][0]
        sub = shadowed | {jv}
        if _mentions_any(expr[2], names, shadowed=sub) or _mentions_any(expr[3], names, shadowed=sub):
            return True
        return len(expr) == 5 and _mentions_any(expr[4], names, shadowed=shadowed)
    if h == "vec-of" and len(expr) == 3:
        iv, bnd = expr[1]
        return _mentions_any(bnd, names, shadowed=shadowed) or _mentions_any(expr[2], names, shadowed=shadowed | {iv})
    if h in ("let", "let*") and len(expr) >= 3:
        cur = shadowed
        for b in expr[1]:
            if _mentions_any(b[1], names, shadowed=(cur if h == "let*" else shadowed)):
                return True
            cur = cur | {b[0]}
        return any(_mentions_any(e, names, shadowed=cur) for e in expr[2:])
    return any(_mentions_any(e, names, shadowed=shadowed) for e in expr[1:])


def _has_bare_stream_ref(expr: Any, env_streams: set[str], *, shadowed: frozenset[str] = frozenset()) -> bool:
    """Return True if `expr` accesses a stream value outside `(at ...)`."""
    if isinstance(expr, str):
        return expr in env_streams and expr not in shadowed
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h == "at":
        return False
    if h == "?":
        return any(_has_bare_stream_ref(a, env_streams, shadowed=shadowed) for a in expr[1][1:])
    if h in ("attend", "attend~") and len(expr) in (4, 5):
        if _has_bare_stream_ref(expr[2], env_streams, shadowed=shadowed):
            return True
        if _has_bare_stream_ref(expr[3], env_streams, shadowed=shadowed):
            return True
        return len(expr) == 5 and _has_bare_stream_ref(expr[4], env_streams, shadowed=shadowed)
    if h == "vec-of" and len(expr) == 3:
        iv, bnd = expr[1]
        return _has_bare_stream_ref(bnd, env_streams, shadowed=shadowed) or _has_bare_stream_ref(
            expr[2], env_streams, shadowed=shadowed | {iv}
        )
    if h in ("let", "let*") and len(expr) >= 3:
        cur = shadowed
        for b in expr[1]:
            if _has_bare_stream_ref(b[1], env_streams, shadowed=(cur if h == "let*" else shadowed)):
                return True
            cur = cur | {b[0]}
        return any(_has_bare_stream_ref(e, env_streams, shadowed=cur) for e in expr[2:])
    if h in ("cur-pos", "cur-len", "step-index"):
        return True
    return any(_has_bare_stream_ref(e, env_streams, shadowed=shadowed) for e in expr[1:])


class _TypeInferer:
    """Infer `_VType` (including nullability and sparse tokenizer-vec flag) over unexpanded v4 AST."""

    def __init__(self, prog: shrdlu.Program) -> None:
        self.prog = prog
        self.use_sparse_out = (prog.tokenizer is not None) and (prog.out is None)
        self.base_env: dict[str, _VType] = {"n": _vt_int(prog.n + 1)}
        self.base_sints: dict[str, int] = {"n": prog.n}
        if prog.out is not None:
            self.base_env["out"] = _vt_int(prog.out + 1)
            self.base_sints["out"] = prog.out
        if prog.vocab is not None or prog.tokenizer is not None:
            self.base_env["in"] = _vt_int(prog.vocab)
        else:
            self.base_env["x"] = _VT_REAL
        if prog.ape:
            self.base_env["pos"] = _vt_int(prog.n)

    def static_int(self, expr: Any, env: dict[str, _VType], sints: dict[str, int]) -> int | None:
        if _is_int_lit(expr):
            return int(expr)
        if isinstance(expr, str) and expr in sints:
            return sints[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else a + b
            if h == "-" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None else a - b
            if h == "-" and len(expr) == 2:
                a = self.static_int(expr[1], env, sints)
                return None if a is None else -a
            if h == "div" and len(expr) == 3:
                a, b = self.static_int(expr[1], env, sints), self.static_int(expr[2], env, sints)
                return None if a is None or b is None or b == 0 else a // b
            if h == "len" and len(expr) == 2:
                vt = self.infer(expr[1], env, sints)
                return vt.length if vt.kind == "vec" else None
            if h == "domain" and len(expr) == 2:
                st = self.infer(expr[1], env, sints)
                return st.domain if st.kind == "int" else None
        return None

    def default_type_for(self, t: _VType) -> _VType:
        if t.kind == "int":
            return _vt_int(t.domain, nullable=True)
        if t.kind == "bool":
            return _VT_BOOL
        if t.kind == "vec":
            if t.sparse:
                return _vt_vec(None, "real", sparse=True)
            return _vt_vec(t.length, t.elem or "real", nullable=(t.elem == "int"))
        return _VT_REAL

    def infer(self, expr: Any, env: dict[str, _VType], sints: dict[str, int]) -> _VType:
        if _is_bool_lit(expr):
            return _VT_BOOL
        if shrdlu._is_neg_inf(expr):
            return _VT_REAL
        if isinstance(expr, int) and not isinstance(expr, bool):
            return _vt_int()
        if isinstance(expr, float):
            return _VT_REAL
        if asm.is_str_lit(expr):
            return _vt_int(self.prog.vocab)
        if shrdlu._is_sym(expr):
            if expr == "'none":
                return _vt_int(nullable=True)
            return _vt_int(self.prog.out)
        if isinstance(expr, str):
            return env.get(expr, _VT_REAL)
        if not isinstance(expr, list) or not expr:
            return _VT_REAL

        h = expr[0]
        if h == "define" and len(expr) == 3:
            vt = self.infer(expr[2], env, sints)
            env[expr[1]] = vt
            si = self.static_int(expr[2], env, sints)
            if si is not None:
                sints[expr[1]] = si
            return vt

        if h in ("let", "let*") and len(expr) >= 3:
            loc_env = dict(env)
            loc_s = dict(sints)
            if h == "let":
                vals = [self.infer(b[1], env, sints) for b in expr[1]]
                for b, vt in zip(expr[1], vals):
                    loc_env[b[0]] = vt
                    si = self.static_int(b[1], env, sints)
                    if si is not None:
                        loc_s[b[0]] = si
            else:
                for b in expr[1]:
                    vt = self.infer(b[1], loc_env, loc_s)
                    loc_env[b[0]] = vt
                    si = self.static_int(b[1], loc_env, loc_s)
                    if si is not None:
                        loc_s[b[0]] = si
            res = _VT_REAL
            for e in expr[2:]:
                res = self.infer(e, loc_env, loc_s)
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
                return _vt_int(self.static_int(tp[1], env, sints), nullable=True)
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "vec":
                if tp[1] == "out" and self.use_sparse_out:
                    return _vt_vec(None, "real", sparse=True)
                return _vt_vec(self.static_int(tp[1], env, sints), "real")
            return _VT_REAL

        if h in ("len", "domain", "cur-pos", "cur-len", "step-index"):
            dom = self.prog.n if h in ("cur-pos", "step-index") else None
            return _vt_int(dom)

        if h == "real":
            xt = self.infer(expr[1], env, sints)
            if xt.kind == "vec":
                return _vt_vec(xt.length, "real", sparse=xt.sparse)
            return _VType("real", nullable=xt.nullable)

        if h == "int":
            xt = self.infer(expr[1], env, sints)
            return _vt_int(xt.domain, nullable=xt.nullable)

        if h == "at":
            return self.infer(expr[2], env, sints)

        if h == "prev":
            xt = self.infer(expr[1], env, sints)
            k = self.static_int(expr[2], env, sints) if len(expr) >= 3 else 1
            if k == 0:
                return xt
            if len(expr) == 4:
                pt = self.infer(expr[3], env, sints)
                return _VType(
                    xt.kind, domain=xt.domain, length=xt.length, elem=xt.elem,
                    nullable=xt.nullable or pt.nullable, sparse=xt.sparse,
                )
            dt = self.default_type_for(xt)
            return _VType(
                xt.kind, domain=xt.domain, length=xt.length, elem=xt.elem,
                nullable=xt.nullable or dt.nullable, sparse=xt.sparse,
            )

        if h == "window":
            k = self.static_int(expr[1], env, sints)
            xt = self.infer(expr[2], env, sints)
            return _vt_vec(k, xt.kind if xt.kind in ("real", "bool", "int") else "real", nullable=(xt.kind == "int"))

        if h in ("ngram?", "prefix-any?", "prefix-parity", "exists?", "in?", "between?", "none?", "paired?", "not", "and", "or", "=", "<>", "<", "<=", ">", ">="):
            return _VT_BOOL

        if h in ("=~", "<~", "frac", "dot"):
            return _VT_REAL

        if h in ("prefix-count", "since", "count", "count-of", "rank", "bin"):
            return _vt_int()

        if h == "prefix-sum":
            vt = self.infer(expr[1], env, sints)
            if vt.kind == "vec":
                return _vt_vec(vt.length, "real" if vt.elem == "real" else "int", sparse=vt.sparse)
            return _vt_int() if vt.kind in ("int", "bool") else _VT_REAL

        if h in ("scan", "scan~"):
            dt = self.infer(expr[1], env, sints)
            vt = self.infer(expr[2], env, sints)
            if h == "scan~":
                return _vt_vec(vt.length, "real", sparse=vt.sparse) if vt.kind == "vec" else _VT_REAL
            if vt.kind == "vec":
                return _vt_vec(vt.length, "real" if vt.elem == "real" else "int", sparse=vt.sparse)
            return _vt_int() if vt.kind in ("int", "bool") and dt.kind in ("int", "bool") else _VT_REAL

        if h in ("ema", "latch~"):
            vt = self.infer(expr[2], env, sints)
            return _vt_vec(vt.length, "real", sparse=vt.sparse) if vt.kind == "vec" else _VT_REAL

        if h == "latch":
            vt = self.infer(expr[2], env, sints)
            it = self.infer(expr[3], env, sints) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or it.nullable, sparse=vt.sparse,
            )

        if h in ("scan-dict", "scan-dict~"):
            kt = self.infer(expr[2], env, sints)
            vt = self.infer(expr[3], env, sints)
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            if h == "scan-dict~" or mode == "flip":
                out_vt = _vt_vec(vt.length, "real", sparse=vt.sparse) if vt.kind == "vec" else _VT_REAL
            else:
                out_vt = vt
            return _vt_dict(kt.kind == "vec", out_vt, mode)

        if h == "dict-lookup":
            vt = self.infer(expr[2], env, sints)
            dt = self.infer(expr[4], env, sints) if len(expr) == 5 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
            )

        if h == "scan-group":
            grp = expr[1]
            if grp == "s3-mul":
                return _vt_int(6)
            if grp == "d4-mul":
                return _vt_int(8)
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                return _vt_int(self.static_int(grp[1], env, sints))
            return _vt_int()

        if h in ("attend", "attend~"):
            vt = self.infer(expr[3], env, sints)
            dt = self.infer(expr[4], env, sints) if len(expr) == 5 else self.default_type_for(vt)
            if h == "attend~":
                return _vt_vec(vt.length, "real", sparse=vt.sparse) if vt.kind == "vec" else _VT_REAL
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
            )

        if h in ("mean", "sum"):
            vt = self.infer(expr[1], env, sints)
            if vt.kind == "vec":
                return _vt_vec(vt.length, "real", sparse=vt.sparse)
            return _VT_REAL

        if h == "gather":
            vt = self.infer(expr[1], env, sints)
            dt = self.infer(expr[3], env, sints) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
            )

        if h in ("lookup", "lookup-last"):
            vt = self.infer(expr[2], env, sints)
            dt = self.infer(expr[4], env, sints) if len(expr) == 5 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
            )

        if h == "argmax-of":
            return self.infer(expr[2], env, sints)

        if h == "max-of":
            return self.infer(expr[1], env, sints)

        if h in ("kth-largest", "window-argmax"):
            return _vt_int(self.prog.n, nullable=(h == "kth-largest"))

        if h == "prev-same":
            vt = self.infer(expr[2], env, sints)
            dt = self.infer(expr[3], env, sints) if len(expr) == 4 else self.default_type_for(vt)
            return _VType(
                vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
            )

        if h == "ptr-hop":
            return self.infer(expr[2], env, sints)

        if h in ("hist", "cdf"):
            st = self.infer(expr[1], env, sints)
            return _vt_vec(st.domain, "real")

        if h == "mode":
            st = self.infer(expr[1], env, sints)
            return _vt_int(st.domain)

        if h == "one-hot":
            if len(expr) == 2 or expr[2] == "out":
                if self.use_sparse_out:
                    return _vt_vec(None, "real", sparse=True)
                return _vt_vec(self.prog.out, "real")
            c_len = self.static_int(expr[2], env, sints)
            return _vt_vec(c_len, "real")

        if h == "vote":
            if self.use_sparse_out:
                return _vt_vec(None, "real", sparse=True)
            return _vt_vec(self.prog.out, "real")

        if h == "cumsum":
            vt = self.infer(expr[1], env, sints)
            return _vt_vec(vt.length, vt.elem or "real")

        if h == "vec":
            elems = expr[1:]
            if not elems:
                return _vt_vec(0, "real")
            ets = [self.infer(e, env, sints) for e in elems]
            kinds = {e.kind for e in ets}
            el = "real" if "real" in kinds else ("int" if "int" in kinds else "bool")
            return _vt_vec(len(elems), el, nullable=any(e.nullable for e in ets))

        if h == "vec-of":
            iv, bnd = expr[1]
            if bnd == "out" and self.use_sparse_out:
                return _vt_vec(None, "real", sparse=True)
            c_val = self.static_int(bnd, env, sints)
            loc_e = dict(env)
            loc_e[iv] = _vt_int(c_val)
            loc_s = dict(sints)
            loc_s[iv] = 0
            bt = self.infer(expr[2], loc_e, loc_s)
            return _vt_vec(c_val, bt.kind if bt.kind in ("real", "bool", "int") else "real", nullable=bt.nullable)

        if h == "ref":
            ct = self.infer(expr[1], env, sints)
            kt = self.infer(expr[2], env, sints)
            if ct.kind == "vec":
                return _VType(ct.elem or "real", nullable=ct.nullable or kt.nullable)
            if ct.kind == "dict":
                vt = ct.dict_val or _VT_REAL
                if ct.dict_mode in ("add", "flip"):
                    if vt.kind == "vec":
                        return _vt_vec(vt.length, "real", sparse=vt.sparse)
                    return _VT_REAL
                dt = self.infer(expr[3], env, sints) if len(expr) == 4 else self.default_type_for(vt)
                return _VType(
                    vt.kind, domain=vt.domain, length=vt.length, elem=vt.elem,
                    nullable=vt.nullable or dt.nullable, sparse=vt.sparse,
                )
            return _VT_REAL

        if h in ("argmax", "argmin"):
            vt = self.infer(expr[1], env, sints)
            return _vt_int(vt.length, nullable=vt.sparse)

        if h in ("+", "*", "max", "min"):
            if len(expr) == 2:
                vt = self.infer(expr[1], env, sints)
                if vt.elem == "real":
                    return _VT_REAL
                return _vt_int(nullable=vt.nullable)
            a = self.infer(expr[1], env, sints)
            b = self.infer(expr[2], env, sints)
            return self._bin_arith_type(a, b)

        if h == "-":
            if len(expr) == 2:
                a = self.infer(expr[1], env, sints)
                if a.kind == "vec":
                    return _vt_vec(a.length, "real" if a.elem == "real" else "int", nullable=a.nullable, sparse=a.sparse)
                return _VType("real" if a.kind == "real" else "int", nullable=a.nullable)
            return self._bin_arith_type(self.infer(expr[1], env, sints), self.infer(expr[2], env, sints))

        if h == "/":
            a = self.infer(expr[1], env, sints)
            b = self.infer(expr[2], env, sints)
            if a.kind == "vec":
                return _vt_vec(a.length, "real", sparse=a.sparse)
            if b.kind == "vec":
                return _vt_vec(b.length, "real", sparse=b.sparse)
            return _VType("real", nullable=a.nullable or b.nullable)

        if h in ("div", "%"):
            a = self.infer(expr[1], env, sints)
            p = self.static_int(expr[2], env, sints)
            return _vt_int(p if h == "%" else None, nullable=a.nullable)

        if h == "abs":
            a = self.infer(expr[1], env, sints)
            return _VType(a.kind, domain=a.domain, length=a.length, elem=a.elem, nullable=a.nullable, sparse=a.sparse)

        if h in ("if", "if~"):
            at = self.infer(expr[2], env, sints)
            bt = self.infer(expr[3], env, sints)
            if h == "if~":
                if at.kind == "vec":
                    return _vt_vec(at.length, "real", sparse=at.sparse or bt.sparse)
                return _VT_REAL
            return self._merge_branch_types([at, bt])

        if h == "cond":
            return self._merge_branch_types([self.infer(cl[1], env, sints) for cl in expr[1:]])

        if h == "case":
            return self._merge_branch_types([self.infer(cl[1], env, sints) for cl in expr[2:]])

        return _VT_REAL

    def _bin_arith_type(self, a: _VType, b: _VType) -> _VType:
        if a.kind == "vec" and b.kind == "vec":
            el = "real" if "real" in (a.elem, b.elem) else "int"
            return _vt_vec(a.length or b.length, el, nullable=a.nullable or b.nullable, sparse=a.sparse or b.sparse)
        if a.kind == "vec":
            el = "real" if (a.elem == "real" or b.kind == "real") else "int"
            return _vt_vec(a.length, el, nullable=a.nullable or b.nullable, sparse=a.sparse)
        if b.kind == "vec":
            el = "real" if (b.elem == "real" or a.kind == "real") else "int"
            return _vt_vec(b.length, el, nullable=a.nullable or b.nullable, sparse=b.sparse)
        if a.kind == "real" or b.kind == "real":
            return _VType("real", nullable=a.nullable or b.nullable)
        return _vt_int(nullable=a.nullable or b.nullable)

    def _merge_branch_types(self, ts: list[_VType]) -> _VType:
        if any(t.kind == "vec" for t in ts):
            ln = next((t.length for t in ts if t.length is not None), None)
            el = "real" if any(t.elem == "real" for t in ts) else next((t.elem for t in ts if t.elem), "real")
            return _vt_vec(ln, el, nullable=any(t.nullable for t in ts), sparse=any(t.sparse for t in ts))
        if all(t.kind == "bool" for t in ts):
            return _VT_BOOL
        if any(t.kind == "real" for t in ts):
            return _VType("real", nullable=any(t.nullable for t in ts))
        doms = [t.domain for t in ts if t.domain is not None]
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
    "_eq": (
        "def _eq(a, b) -> bool:\n"
        "    if a is None or b is None:\n"
        "        return a is None and b is None\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, float) or isinstance(b, float):\n"
        "        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7)\n"
        "    return a == b"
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
    "_soft_eq": (
        "def _soft_eq(a, b, w: float = 1.0) -> float:\n"
        "    d = (float(a) - float(b)) / float(w)\n"
        "    return math.exp(-(d * d))"
    ),
    "_soft_lt": (
        "def _soft_lt(a, b, w: float = 1.0) -> float:\n"
        "    z = (float(b) - float(a)) / float(w)\n"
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
        "        return {k: _vdiv(a[k], b[k]) for k in a if k in b}\n"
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
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [None if (x is None or y is None) else max(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [None if (x is None or b is None) else max(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [None if (a is None or y is None) else max(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else max(a, b)"
    ),
    "_vmin": (
        "def _vmin(a, b):\n"
        "    if isinstance(a, list) and isinstance(b, list):\n"
        "        return [None if (x is None or y is None) else min(x, y) for x, y in zip(a, b)]\n"
        "    if isinstance(a, list):\n"
        "        return [None if (x is None or b is None) else min(x, b) for x in a]\n"
        "    if isinstance(b, list):\n"
        "        return [None if (a is None or y is None) else min(a, y) for y in b]\n"
        "    return None if (a is None or b is None) else min(a, b)"
    ),
    "_soft_if": (
        "def _soft_if(g, a, b):\n"
        "    gc = max(0.0, min(1.0, float(g)))\n"
        "    return _vadd(_vmul(a, gc), _vmul(b, 1.0 - gc))"
    ),
    "_cumsum": (
        "def _cumsum(v):\n"
        "    out = []\n"
        "    acc = 0.0\n"
        "    for x in v:\n"
        "        acc += x\n"
        "        out.append(acc)\n"
        "    return out"
    ),
    "_svec_argmax": (
        "def _svec_argmax(d):\n"
        "    if not d:\n"
        "        return None\n"
        "    best_k = max(d, key=d.__getitem__)\n"
        "    return best_k if d[best_k] > 0.0 else None"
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
        "                acc[kk] = acc.get(kk, 0.0) + vv / k\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum(w[i] for w in wins) / k for i in range(len(first))]\n"
        "    return sum(wins) / k"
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
        "                acc[kk] = acc.get(kk, 0.0) + p * vv\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum((w / z) * v[i] for w, (_, v) in zip(ws, valid)) for i in range(len(first))]\n"
        "    return sum((w / z) * v for w, (_, v) in zip(ws, valid))"
    ),
    "_mean_vals": (
        "def _mean_vals(vals):\n"
        "    k = float(len(vals))\n"
        "    first = vals[0]\n"
        "    if isinstance(first, dict):\n"
        "        acc = {}\n"
        "        for v in vals:\n"
        "            for kk, vv in v.items():\n"
        "                acc[kk] = acc.get(kk, 0.0) + vv / k\n"
        "        return acc\n"
        "    if isinstance(first, list):\n"
        "        return [sum(v[i] for v in vals) / k for i in range(len(first))]\n"
        "    return sum(vals) / k"
    ),
}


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
    ) -> None:
        self.prog = prog
        self.func_name = func_name
        self.include_decorator = include_decorator
        self.glosses = glosses or {}
        self.harden = harden
        self.ti = _TypeInferer(prog)
        self.use_sparse_out = self.ti.use_sparse_out

        self.imports: set[str] = set()
        self.helpers: list[str] = []
        self._helper_seen: set[str] = set()
        self.constants: list[tuple[str, str]] = []
        self._const_by_key: dict[Any, str] = {}
        self.used_names: set[str] = set(_RESERVED_IDENTS)
        self._tmp_id = 0

        self.in_param = "tokens" if (prog.vocab is not None or prog.tokenizer is not None) else "xs"
        self.used_names.add(self.in_param)

        # Register declared output labels as clean uppercase constants
        self.label_consts: dict[str, str] = {}
        for sym, idx in prog.label_map.items():
            cname = self._alloc_const(sym.lstrip("'").upper())
            self.label_consts[sym] = cname
            self.constants.append((cname, f"{cname} = {idx}"))

    def _use_helper(self, name: str) -> str:
        if name not in self._helper_seen:
            self._helper_seen.add(name)
            if name in ("_eq", "_soft_eq", "_soft_lt", "_attend_hard", "_attend_soft"):
                self.imports.add("math")
            if name == "_soft_if":
                self._use_helper("_vadd")
                self._use_helper("_vmul")
            if name == "_vdiv":
                self._use_helper("_sdiv")
            self.helpers.append(_HELPER_DEFS[name])
        return name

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
            ln = vt.length or 0
            if vt.elem == "bool":
                return f"[False] * {ln}"
            if vt.elem == "int":
                return f"[None] * {ln}"
            return f"[0.0] * {ln}"
        return "0.0"

    def _can_stream(self) -> bool:
        """Return True if the entire program fuses cleanly into one causal streaming loop."""
        if not self.prog.causal:
            return False
        for stmt in self.prog.body:
            if _has_any_form(stmt, _ATTEND_MACROS | frozenset({"attend", "attend~"})):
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
        if p.out is not None:
            env_py["out"] = str(p.out)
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
        # Map stream-id -> history list var name (when `prev` reads a computed expression)
        hist_vars: dict[str, str] = {}
        # Map shrdlu dict name -> (py_dict_var, dict_vtype)
        dict_vars: dict[str, tuple[str, _VType]] = {}

        def _get_hist_for_expr(target_expr: Any, cur_py: dict[str, str], cur_t: dict[str, _VType], cur_s: dict[str, int]) -> tuple[str, _VType]:
            # Fast path: `in` or `x` directly uses the input sequence!
            if target_expr == "in" and self.in_param == "tokens":
                return "tokens", cur_t["in"]
            if target_expr == "x" and self.in_param == "xs":
                return "xs", cur_t["x"]
            key = shrdlu.format_expr(target_expr)
            vt = self.ti.infer(target_expr, cur_t, cur_s)
            if key not in hist_vars:
                hv = self._fresh_tmp("_hist_")
                init_lines.append(f"{hv} = []")
                val_py = emit_step_expr(target_expr, cur_py, cur_t, cur_s)
                step_lines.append(f"{hv}.append({val_py})")
                hist_vars[key] = hv
            return hist_vars[key], vt

        def emit_step_expr(
            expr: Any,
            cur_py: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            *,
            prefer_name: str | None = None,
        ) -> str:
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
                return repr(asm.unquote_str(expr))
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
                loc_py = dict(cur_py)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                if h == "let":
                    rhs_vals = [emit_step_expr(b[1], cur_py, cur_t, cur_s, prefer_name=b[0]) for b in expr[1]]
                    rhs_ts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                    for b, rv, rt in zip(expr[1], rhs_vals, rhs_ts):
                        if rt.kind == "dict" and rv in dict_vars:
                            loc_py[b[0]] = rv
                        else:
                            vn = self._alloc_local(b[0])
                            step_lines.append(f"{vn} = {rv}")
                            loc_py[b[0]] = vn
                        loc_t[b[0]] = rt
                        si = self.ti.static_int(b[1], cur_t, cur_s)
                        if si is not None:
                            loc_s[b[0]] = si
                else:
                    for b in expr[1]:
                        rt = self.ti.infer(b[1], loc_t, loc_s)
                        rv = emit_step_expr(b[1], loc_py, loc_t, loc_s, prefer_name=b[0])
                        if rt.kind == "dict" and rv in dict_vars:
                            loc_py[b[0]] = rv
                        else:
                            vn = self._alloc_local(b[0])
                            step_lines.append(f"{vn} = {rv}")
                            loc_py[b[0]] = vn
                        loc_t[b[0]] = rt
                        si = self.ti.static_int(b[1], loc_t, loc_s)
                        if si is not None:
                            loc_s[b[0]] = si
                res = "None"
                for e in expr[2:]:
                    res = emit_step_expr(e, loc_py, loc_t, loc_s)
                return res

            # Local history
            if h == "prev":
                k = self.ti.static_int(expr[2], cur_t, cur_s) if len(expr) >= 3 else 1
                assert k is not None
                if k == 0:
                    return emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                hlist, src_t = _get_hist_for_expr(expr[1], cur_py, cur_t, cur_s)
                pad_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s) if len(expr) == 4 else self._default_py_expr(src_t)
                return f"({hlist}[t - {k}] if t >= {k} else {pad_py})"

            if h == "window":
                k = self.ti.static_int(expr[1], cur_t, cur_s)
                assert k is not None
                hlist, src_t = _get_hist_for_expr(expr[2], cur_py, cur_t, cur_s)
                pad_py = self._default_py_expr(src_t)
                return f"[{hlist}[t - _i] if t >= _i else {pad_py} for _i in range({k})]"

            if h == "ngram?":
                pat_e = expr[1]
                hlist, _ = _get_hist_for_expr(expr[2], cur_py, cur_t, cur_s)
                pat_py = emit_step_expr(pat_e, cur_py, cur_t, cur_s)
                pat_t = self.ti.infer(pat_e, cur_t, cur_s)
                k = pat_t.length
                if k is not None:
                    return f"(t >= {k - 1} and {hlist}[t - {k - 1} : t + 1] == {pat_py})"
                pv = self._fresh_tmp("_pat_")
                step_lines.append(f"{pv} = {pat_py}")
                return f"(t >= len({pv}) - 1 and {hlist}[t - len({pv}) + 1 : t + 1] == {pv})"

            # Causal scans
            if h in ("cur-pos", "step-index"):
                return "t"
            if h == "cur-len":
                return "(t + 1)"

            if h == "prefix-sum":
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                v_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "acc")
                if vt.kind == "vec":
                    init_lines.append(f"{sv} = {self._default_py_expr(_vt_vec(vt.length, 'real', sparse=vt.sparse))}")
                    self._use_helper("_vadd")
                    step_lines.append(f"{sv} = _vadd({sv}, {v_py})")
                else:
                    init_lines.append(f"{sv} = 0" if vt.kind in ("int", "bool") else f"{sv} = 0.0")
                    step_lines.append(f"{sv} += {v_py}")
                return sv

            if h == "prefix-count":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "cnt")
                init_lines.append(f"{sv} = 0")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} += 1")
                return sv

            if h == "prefix-any?":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "seen")
                init_lines.append(f"{sv} = False")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} = True")
                return sv

            if h == "prefix-parity":
                pred_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "parity")
                init_lines.append(f"{sv} = False")
                step_lines.append(f"if {pred_py}:")
                step_lines.append(f"    {sv} = not {sv}")
                return sv

            if h == "since":
                rst_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "steps")
                init_lines.append(f"{sv} = 0")
                step_lines.append(f"{sv} = 0 if {rst_py} else {sv} + 1")
                return sv

            if h == "latch":
                w_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                init_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s) if len(expr) == 4 else self._default_py_expr(vt)
                sv = self._alloc_local(prefer_name or "state")
                init_lines.append(f"{sv} = {init_py}")
                step_lines.append(f"if {w_py}:")
                step_lines.append(f"    {sv} = {v_py}")
                return sv

            if h in ("latch~", "ema"):
                g_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or ("ema" if h == "ema" else "state"))
                if vt.kind == "vec":
                    init_lines.append(f"{sv} = {self._default_py_expr(_vt_vec(vt.length, 'real', sparse=vt.sparse))}")
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    if h == "ema":
                        step_lines.append(f"{sv} = _vadd(_vmul({sv}, {g_py}), _vmul({v_py}, 1.0 - {g_py}))")
                    else:
                        step_lines.append(f"{sv} = _vadd(_vmul({sv}, 1.0 - {g_py}), _vmul({v_py}, {g_py}))")
                else:
                    init_lines.append(f"{sv} = 0.0")
                    if h == "ema":
                        step_lines.append(f"{sv} = {g_py} * {sv} + (1.0 - {g_py}) * {v_py}")
                    else:
                        step_lines.append(f"{sv} = (1.0 - {g_py}) * {sv} + {g_py} * {v_py}")
                return sv

            if h in ("scan", "scan~"):
                d_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                res_t = self.ti.infer(expr, cur_t, cur_s)
                sv = self._alloc_local(prefer_name or "scan_s")
                if len(expr) == 4:
                    init_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s)
                elif res_t.kind == "vec":
                    init_py = self._default_py_expr(_vt_vec(res_t.length, "real", sparse=res_t.sparse))
                elif res_t.kind == "int":
                    init_py = "0"
                else:
                    init_py = "0.0"
                init_lines.append(f"{sv} = {init_py}")
                if vt.kind == "vec":
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    step_lines.append(f"{sv} = _vadd(_vmul({sv}, {d_py}), {v_py})")
                else:
                    step_lines.append(f"{sv} = {d_py} * {sv} + {v_py}")
                return sv

            if h == "scan-group":
                grp = expr[1]
                e_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                init_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s) if len(expr) == 4 else "0"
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
                    init_lines.append(f"{sv} = ({init_py}) % {mod_p}")
                    step_lines.append(f"{sv} = ({sv} + {e_py}) % {mod_p}")
                return sv

            if h in ("scan-dict", "scan-dict~"):
                dt = self.ti.infer(expr, cur_t, cur_s)
                dec_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                kt = self.ti.infer(expr[2], cur_t, cur_s)
                k_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[3], cur_t, cur_s)
                v_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s)
                mode = dt.dict_mode
                dv = self._alloc_local(prefer_name or "mem")
                init_lines.append(f"{dv} = {{}}")
                dict_vars[dv] = (dv, dt)
                self._emit_dict_update_lines(
                    step_lines, dv, dec_py, k_py, kt, v_py, vt, mode, indent=""
                )
                return dv

            if h == "dict-lookup":
                kt = self.ti.infer(expr[1], cur_t, cur_s)
                k_py = emit_step_expr(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                v_py = emit_step_expr(expr[2], cur_py, cur_t, cur_s)
                qt = self.ti.infer(expr[3], cur_t, cur_s)
                q_py = emit_step_expr(expr[3], cur_py, cur_t, cur_s)
                def_py = emit_step_expr(expr[4], cur_py, cur_t, cur_s) if len(expr) == 5 else self._default_py_expr(vt)
                dv = self._alloc_local("mem")
                init_lines.append(f"{dv} = {{}}")
                self._emit_dict_update_lines(step_lines, dv, "1", k_py, kt, v_py, vt, "overwrite", indent="")
                return self._emit_dict_read_expr(dv, q_py, qt, def_py, vt, "overwrite")

            # Local scalar/vector/control ops
            return self._emit_local_expr(expr, cur_py, cur_t, cur_s, emit_step_expr, step_lines, indent="")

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
                env_t[name] = rt
                si = self.ti.static_int(rhs, env_t, sints)
                if si is not None:
                    sints[name] = si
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
                loc_st = dict(cur_streams)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                if expr[0] == "let":
                    snames = [emit_stream(b[1], cur_streams, cur_t, cur_s, prefer_name=b[0]) for b in expr[1]]
                    sts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                    for b, sn, st in zip(expr[1], snames, sts):
                        loc_st[b[0]] = sn
                        loc_t[b[0]] = st
                        si = self.ti.static_int(b[1], cur_t, cur_s)
                        if si is not None:
                            loc_s[b[0]] = si
                else:
                    for b in expr[1]:
                        st = self.ti.infer(b[1], loc_t, loc_s)
                        sn = emit_stream(b[1], loc_st, loc_t, loc_s, prefer_name=b[0])
                        loc_st[b[0]] = sn
                        loc_t[b[0]] = st
                        si = self.ti.static_int(b[1], loc_t, loc_s)
                        if si is not None:
                            loc_s[b[0]] = si
                res = ""
                for e in expr[2:]:
                    res = emit_stream(e, loc_st, loc_t, loc_s, prefer_name=prefer_name)
                return res

            # Dedicated clean stream lowerings for high-level sequence macros & core forms
            if isinstance(expr, list) and expr:
                h = expr[0]

                if h == "prev":
                    k = self.ti.static_int(expr[2], cur_t, cur_s) if len(expr) >= 3 else 1
                    assert k is not None
                    src_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                    if k == 0:
                        return src_s
                    src_t = self.ti.infer(expr[1], cur_t, cur_s)
                    out_v = self._alloc_local(prefer_name or "prev_v")
                    if len(expr) == 4:
                        pad_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                        body_lines.append(f"    {out_v} = [{src_s}[t - {k}] if t >= {k} else {pad_s}[t] for t in range(n)]")
                    else:
                        pad_py = self._default_py_expr(src_t)
                        body_lines.append(f"    {out_v} = [{src_s}[t - {k}] if t >= {k} else {pad_py} for t in range(n)]")
                    return out_v

                if h == "window":
                    k = self.ti.static_int(expr[1], cur_t, cur_s)
                    assert k is not None
                    src_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    src_t = self.ti.infer(expr[2], cur_t, cur_s)
                    pad_py = self._default_py_expr(src_t)
                    out_v = self._alloc_local(prefer_name or "win")
                    body_lines.append(
                        f"    {out_v} = [[{src_s}[t - _i] if t >= _i else {pad_py} for _i in range({k})] for t in range(n)]"
                    )
                    return out_v

                if h == "ngram?":
                    pat_t = self.ti.infer(expr[1], cur_t, cur_s)
                    src_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    out_v = self._alloc_local(prefer_name or "ngram_q")
                    k = pat_t.length
                    if isinstance(expr[1], list) and expr[1][:1] == ["vec"] and all(
                        _is_num(e) or _is_bool_lit(e) or asm.is_str_lit(e) for e in expr[1][1:]
                    ):
                        pat_lit = emit_scalar_at(expr[1], "t", {}, cur_streams, cur_t, cur_s, [])
                        body_lines.append(
                            f"    {out_v} = [(t >= {len(expr[1]) - 2} and {src_s}[t - {len(expr[1]) - 2} : t + 1] == {pat_lit}) for t in range(n)]"
                        )
                        return out_v
                    pat_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                    if k is not None:
                        body_lines.append(
                            f"    {out_v} = [(t >= {k - 1} and {src_s}[t - {k - 1} : t + 1] == {pat_s}[t]) for t in range(n)]"
                        )
                    else:
                        body_lines.append(
                            f"    {out_v} = [(t >= len({pat_s}[t]) - 1 and {src_s}[t - len({pat_s}[t]) + 1 : t + 1] == {pat_s}[t]) for t in range(n)]"
                        )
                    return out_v

                if h in ("cur-pos", "step-index"):
                    out_v = self._alloc_local(prefer_name or "pos_s")
                    body_lines.append(f"    {out_v} = list(range(n))")
                    return out_v

                if h == "ptr-hop":
                    k = self.ti.static_int(expr[1], cur_t, cur_s)
                    assert k is not None
                    ptr_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                    nxt_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                    out_v = self._alloc_local(prefer_name or "hop")
                    body_lines.append(f"    {out_v} = list({ptr_s})")
                    if k > 0:
                        body_lines.append(f"    for _ in range({k}):")
                        if p.bidirectional:
                            body_lines.append(
                                f"        {out_v} = [{nxt_s}[idx] if (idx is not None and 0 <= idx < n) else None for idx in {out_v}]"
                            )
                        else:
                            body_lines.append(
                                f"        {out_v} = [{nxt_s}[idx] if (idx is not None and 0 <= idx <= t) else None for t, idx in enumerate({out_v})]"
                            )
                    return out_v

                if h in ("scan", "scan~", "prefix-sum", "prefix-count", "prefix-any?", "prefix-parity", "since", "latch", "latch~", "ema", "scan-group"):
                    return emit_scan_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h in ("scan-dict", "scan-dict~"):
                    return emit_scan_dict_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h == "dict-lookup":
                    d_s = emit_scan_dict_stream(["scan-dict", 1, expr[1], expr[2]], cur_streams, cur_t, cur_s)
                    dt = self.ti.infer(["scan-dict", 1, expr[1], expr[2]], cur_t, cur_s)
                    q_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
                    qt = self.ti.infer(expr[3], cur_t, cur_s)
                    vt = dt.dict_val or _VT_REAL
                    def_s = emit_stream(expr[4], cur_streams, cur_t, cur_s) if len(expr) == 5 else None
                    out_v = self._alloc_local(prefer_name or "dlookup")
                    def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
                    read_e = self._emit_dict_read_expr(f"{d_s}[t]", f"{q_s}[t]", qt, def_at, vt, "overwrite")
                    body_lines.append(f"    {out_v} = [{read_e} for t in range(n)]")
                    return out_v

                if h in _ATTEND_MACROS:
                    return emit_attend_macro_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

                if h in ("attend", "attend~"):
                    return emit_attend_core_stream(expr, cur_streams, cur_t, cur_s, prefer_name=prefer_name)

            # General expression: hoist any non-local subexpressions into streams, then evaluate per `t`!
            out_v = self._alloc_local(prefer_name or "s")
            sub_lines: list[str] = []
            val_e = emit_scalar_at(expr, "t", {}, cur_streams, cur_t, cur_s, sub_lines)
            if not sub_lines:
                body_lines.append(f"    {out_v} = [{val_e} for t in range(n)]")
            else:
                body_lines.append(f"    {out_v} = []")
                body_lines.append("    for t in range(n):")
                for sl in sub_lines:
                    body_lines.append(f"        {sl}")
                body_lines.append(f"        {out_v}.append({val_e})")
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
                    body_lines.append(f"    {st_v} = {self._default_py_expr(_vt_vec(vt.length, 'real', sparse=vt.sparse))}")
                    self._use_helper("_vadd")
                    body_lines.append("    for t in range(n):")
                    body_lines.append(f"        {st_v} = _vadd({st_v}, {v_s}[t])")
                    body_lines.append(f"        {out_v}.append({st_v})")
                else:
                    body_lines.append(f"    {st_v} = 0" if vt.kind in ("int", "bool") else f"    {st_v} = 0.0")
                    body_lines.append("    for t in range(n):")
                    body_lines.append(f"        {st_v} += {v_s}[t]")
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
                init_py = f"{init_s}[0]" if init_s is not None else self._default_py_expr(vt)
                body_lines.extend([
                    f"    {out_v} = []",
                    f"    {st_v} = {init_py}",
                    "    for t in range(n):",
                    f"        if {w_s}[t]:",
                    f"            {st_v} = {v_s}[t]",
                    f"        {out_v}.append({st_v})",
                ])
                return out_v

            if h in ("latch~", "ema"):
                g_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                body_lines.append(f"    {out_v} = []")
                if vt.kind == "vec":
                    body_lines.append(f"    {st_v} = {self._default_py_expr(_vt_vec(vt.length, 'real', sparse=vt.sparse))}")
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    body_lines.append("    for t in range(n):")
                    if h == "ema":
                        body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, {g_s}[t]), _vmul({v_s}[t], 1.0 - {g_s}[t]))")
                    else:
                        body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, 1.0 - {g_s}[t]), _vmul({v_s}[t], {g_s}[t]))")
                    body_lines.append(f"        {out_v}.append({st_v})")
                else:
                    body_lines.append(f"    {st_v} = 0.0")
                    body_lines.append("    for t in range(n):")
                    if h == "ema":
                        body_lines.append(f"        {st_v} = {g_s}[t] * {st_v} + (1.0 - {g_s}[t]) * {v_s}[t]")
                    else:
                        body_lines.append(f"        {st_v} = (1.0 - {g_s}[t]) * {st_v} + {g_s}[t] * {v_s}[t]")
                    body_lines.append(f"        {out_v}.append({st_v})")
                return out_v

            if h in ("scan", "scan~"):
                d_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                res_t = self.ti.infer(expr, cur_t, cur_s)
                init_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                if init_s is not None:
                    init_py = f"{init_s}[0]"
                elif res_t.kind == "vec":
                    init_py = self._default_py_expr(_vt_vec(res_t.length, "real", sparse=res_t.sparse))
                elif res_t.kind == "int":
                    init_py = "0"
                else:
                    init_py = "0.0"
                body_lines.append(f"    {out_v} = []")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                if vt.kind == "vec":
                    self._use_helper("_vadd")
                    self._use_helper("_vmul")
                    body_lines.append(f"        {st_v} = _vadd(_vmul({st_v}, {d_s}[t]), {v_s}[t])")
                else:
                    body_lines.append(f"        {st_v} = {d_s}[t] * {st_v} + {v_s}[t]")
                body_lines.append(f"        {out_v}.append({st_v})")
                return out_v

            # scan-group
            grp = expr[1]
            e_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
            init_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
            init_py = f"{init_s}[0]" if init_s is not None else "0"
            body_lines.append(f"    {out_v} = []")
            if grp == "s3-mul":
                self._use_helper("s3_mul")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = s3_mul({st_v}, {e_s}[t])")
            elif grp == "d4-mul":
                self._use_helper("d4_mul")
                body_lines.append(f"    {st_v} = {init_py}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = d4_mul({st_v}, {e_s}[t])")
            else:
                mod_p = self.ti.static_int(grp[1], cur_t, cur_s)
                body_lines.append(f"    {st_v} = ({init_py}) % {mod_p}")
                body_lines.append("    for t in range(n):")
                body_lines.append(f"        {st_v} = ({st_v} + {e_s}[t]) % {mod_p}")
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
            d_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
            k_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
            kt = self.ti.infer(expr[2], cur_t, cur_s)
            v_s = emit_stream(expr[3], cur_streams, cur_t, cur_s)
            vt = self.ti.infer(expr[3], cur_t, cur_s)
            out_v = self._alloc_local(prefer_name or "mem_hist")
            dv = self._fresh_tmp("_mem_")
            body_lines.append(f"    {out_v} = []")
            body_lines.append(f"    {dv} = {{}}")
            body_lines.append("    for t in range(n):")
            self._emit_dict_update_lines(
                body_lines, dv, f"{d_s}[t]", f"{k_s}[t]", kt, f"{v_s}[t]", vt, dt.dict_mode, indent="        "
            )
            body_lines.append(f"        {out_v}.append(dict({dv}))")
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

            if h == "mean":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                if xt.kind == "vec":
                    self._use_helper("_mean_vals")
                    body_lines.append(f"    {out_v} = [_mean_vals([{x_s}[j] for j in {rng}]) for t in range(n)]")
                else:
                    body_lines.append(f"    {out_v} = [sum(float({x_s}[j]) for j in {rng}) / {ln_e} for t in range(n)]")
                return out_v

            if h == "sum":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                xt = self.ti.infer(expr[1], cur_t, cur_s)
                if xt.kind == "vec":
                    self._use_helper("_mean_vals")
                    self._use_helper("_vmul")
                    body_lines.append(f"    {out_v} = [_vmul(_mean_vals([{x_s}[j] for j in {rng}]), {ln_e}) for t in range(n)]")
                else:
                    body_lines.append(f"    {out_v} = [sum(float({x_s}[j]) for j in {rng}) for t in range(n)]")
                return out_v

            if h == "frac":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.append(f"    {out_v} = [sum(1.0 for j in {rng} if {p_s}[j]) / {ln_e} for t in range(n)]")
                return out_v

            if h == "count":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.append(f"    {out_v} = [sum(1 for j in {rng} if {p_s}[j]) for t in range(n)]")
                return out_v

            if h == "exists?":
                p_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.append(f"    {out_v} = [any({p_s}[j] for j in {rng}) for t in range(n)]")
                return out_v

            if h == "gather":
                arr_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                idx_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                def_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
                hi = "n" if p.bidirectional else "(t + 1)"
                body_lines.append(
                    f"    {out_v} = [{arr_s}[{idx_s}[t]] if ({idx_s}[t] is not None and 0 <= {idx_s}[t] < {hi}) else {def_at} for t in range(n)]"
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
                def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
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
                def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
                eq_e = self._eq_expr(f"{q_s}[t]", f"{k_s}[j]", qt, kt)
                body_lines.append(
                    f"    {out_v} = [next(({v_s}[j] for j in reversed({rng}) if {eq_e}), {def_at}) for t in range(n)]"
                )
                return out_v

            if h == "argmax-of":
                sc_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                if vt.is_discrete():
                    body_lines.append(
                        f"    {out_v} = [{v_s}[max({rng}, key=lambda j: {sc_s}[j])] for t in range(n)]"
                    )
                else:
                    self._use_helper("_attend_hard")
                    body_lines.append(
                        f"    {out_v} = [_attend_hard([{sc_s}[j] for j in {rng}], [{v_s}[j] for j in {rng}], {self._default_py_expr(vt)}, discrete=False) for t in range(n)]"
                    )
                return out_v

            if h == "max-of":
                x_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                body_lines.append(f"    {out_v} = [max({x_s}[j] for j in {rng}) for t in range(n)]")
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
                rk_v = self._fresh_tmp("_rk_desc_")
                body_lines.append(f"    {rk_v} = [sum(1 for m in range(n) if {x_s}[m] > {x_s}[j]) for j in range(n)]")
                body_lines.append(f"    {out_v} = [next((j for j in range(n) if {rk_v}[j] == {k_s}[t] - 1), None) for t in range(n)]")
                return out_v

            if h == "prev-same":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                v_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                vt = self.ti.infer(expr[2], cur_t, cur_s)
                def_s = emit_stream(expr[3], cur_streams, cur_t, cur_s) if len(expr) == 4 else None
                def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
                eq_e = self._eq_expr(f"{s_s}[t]", f"{s_s}[j]", st, st)
                body_lines.append(
                    f"    {out_v} = [next(({v_s}[j] for j in reversed(range(t)) if {eq_e}), {def_at}) for t in range(n)]"
                )
                return out_v

            if h == "window-argmax":
                k_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                x_s = emit_stream(expr[2], cur_streams, cur_t, cur_s)
                body_lines.append(
                    f"    {out_v} = [max(range(max(0, t - ({k_s}[t] - 1)), t + 1), key=lambda j: {x_s}[j]) for t in range(n)]"
                )
                return out_v

            if h == "count-of":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                eq_e = self._eq_expr(f"{s_s}[t]", f"{s_s}[j]", st, st)
                body_lines.append(f"    {out_v} = [sum(1 for j in {rng} if {eq_e}) for t in range(n)]")
                return out_v

            if h == "hist":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                dom = st.domain
                assert dom is not None
                body_lines.append(
                    f"    {out_v} = [[sum(1.0 for j in {rng} if {s_s}[j] == c) / {ln_e} for c in range({dom})] for t in range(n)]"
                )
                return out_v

            if h == "mode":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                dom = st.domain
                assert dom is not None
                body_lines.append(
                    f"    {out_v} = [max(range({dom}), key=lambda c: sum(1 for j in {rng} if {s_s}[j] == c)) for t in range(n)]"
                )
                return out_v

            if h == "cdf":
                s_s = emit_stream(expr[1], cur_streams, cur_t, cur_s)
                st = self.ti.infer(expr[1], cur_t, cur_s)
                dom = st.domain
                assert dom is not None
                self._use_helper("_cumsum")
                body_lines.append(
                    f"    {out_v} = [_cumsum([sum(1.0 for j in {rng} if {s_s}[j] == c) / {ln_e} for c in range({dom})]) for t in range(n)]"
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

            body_lines.append(f"    {out_v} = []")
            body_lines.append("    for t in range(n):")
            body_lines.append("        _scores = []")
            body_lines.append("        _vals = []")
            body_lines.append(f"        for {j_py} in {rng}:")
            j_lines: list[str] = []
            sc_py = emit_scalar_at(score_e, "t", {j_handle: j_py}, cur_streams, cur_t, cur_s, j_lines, pre_map=pre_map)
            vl_py = emit_scalar_at(val_e, "t", {j_handle: j_py}, cur_streams, cur_t, cur_s, j_lines, pre_map=pre_map)
            for jl in j_lines:
                body_lines.append(f"            {jl}")
            body_lines.append(f"            _scores.append(float({sc_py}))")
            body_lines.append(f"            _vals.append({vl_py})")
            def_at = f"{def_s}[t]" if def_s is not None else self._default_py_expr(vt)
            if h == "attend":
                body_lines.append(
                    f"        {out_v}.append(_attend_hard(_scores, _vals, {def_at}, discrete={vt.is_discrete()}))"
                )
            else:
                body_lines.append(f"        {out_v}.append(_attend_soft(_scores, _vals, {def_at}))")
            return out_v

        def _hoist_nonlocal(
            expr: Any,
            j_handles: set[str],
            cur_streams: dict[str, str],
            cur_t: dict[str, _VType],
            cur_s: dict[str, int],
            pre_map: dict[int, str],
        ) -> None:
            if not isinstance(expr, list) or not expr:
                return
            h = expr[0]
            if h == "at" and len(expr) == 3:
                inner = expr[2]
                # If `inner` is a non-local stream expression not referencing outer handles, hoist it once!
                if isinstance(inner, list) and inner and inner[0] in _NONLOCAL_FORMS:
                    if not _mentions_any(inner, j_handles):
                        pre_map[id(inner)] = emit_stream(inner, cur_streams, cur_t, cur_s)
                        return
                _hoist_nonlocal(inner, j_handles, cur_streams, cur_t, cur_s, pre_map)
                return
            if not isinstance(h, str):
                return
            if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
                sub_j = set(j_handles)
                if h == "let":
                    for b in expr[1]:
                        if isinstance(b, list) and len(b) == 2:
                            _hoist_nonlocal(b[1], j_handles, cur_streams, cur_t, cur_s, pre_map)
                            if isinstance(b[0], str):
                                sub_j.add(b[0])
                else:
                    for b in expr[1]:
                        if isinstance(b, list) and len(b) == 2:
                            _hoist_nonlocal(b[1], sub_j, cur_streams, cur_t, cur_s, pre_map)
                            if isinstance(b[0], str):
                                sub_j.add(b[0])
                for body_e in expr[2:]:
                    _hoist_nonlocal(body_e, sub_j, cur_streams, cur_t, cur_s, pre_map)
                return
            if h == "cond":
                for cl in expr[1:]:
                    if isinstance(cl, list) and len(cl) == 2:
                        if cl[0] != "else":
                            _hoist_nonlocal(cl[0], j_handles, cur_streams, cur_t, cur_s, pre_map)
                        _hoist_nonlocal(cl[1], j_handles, cur_streams, cur_t, cur_s, pre_map)
                return
            if h in ("attend", "attend~") and len(expr) in (4, 5):
                # Nested attend: if it doesn't mention outer j_handles/locals, hoist!
                if not _mentions_any(expr, j_handles):
                    pre_map[id(expr)] = emit_stream(expr, cur_streams, cur_t, cur_s)
                    return
                sub_j = j_handles | {expr[1][0]}
                _hoist_nonlocal(expr[2], sub_j, cur_streams, cur_t, cur_s, pre_map)
                _hoist_nonlocal(expr[3], sub_j, cur_streams, cur_t, cur_s, pre_map)
                if len(expr) == 5:
                    _hoist_nonlocal(expr[4], j_handles, cur_streams, cur_t, cur_s, pre_map)
                return
            if h in _NONLOCAL_FORMS and not _mentions_any(expr, j_handles):
                pre_map[id(expr)] = emit_stream(expr, cur_streams, cur_t, cur_s)
                return
            if h == "vec-of" and len(expr) == 3:
                return
            if h == "?":
                return
            for a in expr[1:]:
                _hoist_nonlocal(a, j_handles, cur_streams, cur_t, cur_s, pre_map)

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
        ) -> str:
            loc = local_py or {}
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
                return repr(asm.unquote_str(expr))
            if shrdlu._is_sym(expr):
                if expr == "'none":
                    return "None"
                if expr in self.label_consts:
                    return self.label_consts[expr]
                return repr(expr)
            if isinstance(expr, str):
                if expr in loc:
                    return loc[expr]
                if expr == "n":
                    return "n"
                if expr == "out" and p.out is not None:
                    return str(p.out)
                if expr == "pos" and p.ape:
                    return idx_var
                if expr in cur_streams:
                    return f"{cur_streams[expr]}[{idx_var}]"
                return expr
            if not isinstance(expr, list) or not expr:
                return "None"

            h = expr[0]

            if h == "at":
                target_idx = j_map[expr[1]]
                return emit_scalar_at(expr[2], target_idx, j_map, cur_streams, cur_t, cur_s, out_lines, pre_map=pre_map, local_py=loc)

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
                s2_py = emit_scalar_at(expr[2], idx_var, sub_jmap, cur_streams, cur_t, cur_s, inner_lines, pre_map=pre_map, local_py=loc)
                v2_py = emit_scalar_at(expr[3], idx_var, sub_jmap, cur_streams, cur_t, cur_s, inner_lines, pre_map=pre_map, local_py=loc)
                for il in inner_lines:
                    out_lines.append(f"    {il}")
                out_lines.append(f"    {sc_var}.append(float({s2_py}))")
                out_lines.append(f"    {vl_var}.append({v2_py})")
                def2_py = (
                    emit_scalar_at(expr[4], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines, pre_map=pre_map, local_py=loc)
                    if len(expr) == 5
                    else self._default_py_expr(vt2)
                )
                if h == "attend":
                    self._use_helper("_attend_hard")
                    return f"_attend_hard({sc_var}, {vl_var}, {def2_py}, discrete={vt2.is_discrete()})"
                self._use_helper("_attend_soft")
                return f"_attend_soft({sc_var}, {vl_var}, {def2_py})"

            # Any other non-local form not yet hoisted: hoist it cleanly to a top-level stream!
            if h in _NONLOCAL_FORMS:
                sname = emit_stream(expr, cur_streams, cur_t, cur_s)
                return f"{sname}[{idx_var}]"

            if h in ("let", "let*"):
                loc2 = dict(loc)
                loc_t = dict(cur_t)
                loc_s = dict(cur_s)
                if h == "let":
                    rvs = [emit_scalar_at(b[1], idx_var, j_map, cur_streams, cur_t, cur_s, out_lines, pre_map=pre_map, local_py=loc) for b in expr[1]]
                    rts = [self.ti.infer(b[1], cur_t, cur_s) for b in expr[1]]
                    for b, rv, rt in zip(expr[1], rvs, rts):
                        vn = self._alloc_local(b[0])
                        out_lines.append(f"{vn} = {rv}")
                        loc2[b[0]] = vn
                        loc_t[b[0]] = rt
                else:
                    for b in expr[1]:
                        rt = self.ti.infer(b[1], loc_t, loc_s)
                        rv = emit_scalar_at(b[1], idx_var, j_map, cur_streams, loc_t, loc_s, out_lines, pre_map=pre_map, local_py=loc2)
                        vn = self._alloc_local(b[0])
                        out_lines.append(f"{vn} = {rv}")
                        loc2[b[0]] = vn
                        loc_t[b[0]] = rt
                res = "None"
                for e in expr[2:]:
                    res = emit_scalar_at(e, idx_var, j_map, cur_streams, loc_t, loc_s, out_lines, pre_map=pre_map, local_py=loc2)
                return res

            def _rec(sub_e: Any, sub_py: dict[str, str], sub_t: dict[str, _VType], sub_s: dict[str, int]) -> str:
                return emit_scalar_at(sub_e, idx_var, j_map, cur_streams, sub_t, sub_s, out_lines, pre_map=pre_map, local_py=sub_py)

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
                si = self.ti.static_int(rhs, env_t, sints)
                if si is not None:
                    sints[name] = si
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
    ) -> None:
        # 1. Retention / reset BEFORE write
        if dec_py not in ("1", "1.0"):
            dvar = self._fresh_tmp("_dec_")
            lines.append(f"{indent}{dvar} = {dec_py}")
            lines.append(f"{indent}if {dvar} == 0:")
            lines.append(f"{indent}    {dv}.clear()")
            lines.append(f"{indent}elif {dvar} != 1:")
            if vt.kind == "vec":
                self._use_helper("_vmul")
                lines.append(f"{indent}    {dv} = {{_k: _vmul(_v, {dvar}) for _k, _v in {dv}.items()}}")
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
        lines.append(f"{indent}    {vvar} = {v_py}")
        if mode == "overwrite":
            if vt.kind == "int" and vt.nullable:
                lines.append(f"{indent}    if {vvar} is None:")
                lines.append(f"{indent}        {dv}.pop({kvar}, None)")
                lines.append(f"{indent}    else:")
                lines.append(f"{indent}        {dv}[{kvar}] = {vvar}")
            else:
                lines.append(f"{indent}    {dv}[{kvar}] = {vvar}")
        elif mode == "add":
            if vt.kind == "vec":
                self._use_helper("_vadd")
                lines.append(f"{indent}    {dv}[{kvar}] = _vadd({dv}[{kvar}], {vvar}) if {kvar} in {dv} else {vvar}")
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
    ) -> str:
        eff_def = self._default_py_expr(_vt_vec(vt.length, "real", sparse=vt.sparse) if vt.kind == "vec" else _VT_REAL) if mode in ("add", "flip") else def_py
        if qt.kind == "vec":
            return f"({dict_py}.get(tuple({q_py}), {eff_def}) if all(_e is not None for _e in {q_py}) else {eff_def})"
        if qt.nullable:
            return f"({dict_py}.get({q_py}, {eff_def}) if {q_py} is not None else {eff_def})"
        return f"{dict_py}.get({q_py}, {eff_def})"

    def _eq_expr(self, a_py: str, b_py: str, at: _VType, bt: _VType) -> str:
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
        rec: Callable[[Any, dict[str, str], dict[str, _VType], dict[str, int]], str],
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
                    ot = f"('vec', {ln})"
            else:
                ot = "'real'"
            tup = "(" + ", ".join(in_args) + ("," if len(in_args) == 1 else "") + ")"
            return f"opaque_hole(inputs={tup}, out_type={ot})"

        if h == "len":
            return f"len({rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "domain":
            st = self.ti.infer(expr[1], cur_t, cur_s)
            return str(st.domain)

        if h == "real":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            if at.kind == "vec":
                if at.sparse:
                    return a_py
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
            elems = [rec(e, cur_py, cur_t, cur_s) for e in expr[1:]]
            return "[" + ", ".join(elems) + "]"

        if h == "vec-of":
            iv, bnd = expr[1]
            c_val = self.ti.static_int(bnd, cur_t, cur_s)
            # If body contains non-local ops depending on static loop index `iv` (e.g. `ptr-hop`, `prev`), unroll!
            if c_val is not None and c_val <= 64 and _has_any_form(expr[2], _NONLOCAL_FORMS) and _mentions_any(expr[2], {iv}):
                elems = [
                    rec(shrdlu._subst_var(expr[2], iv, ci), cur_py, cur_t, cur_s)
                    for ci in range(c_val)
                ]
                return "[" + ", ".join(elems) + "]"
            iv_py = self._alloc_local(iv)
            loc_py = dict(cur_py)
            loc_py[iv] = iv_py
            loc_t = dict(cur_t)
            loc_t[iv] = _vt_int(c_val)
            loc_s = dict(cur_s)
            loc_s[iv] = 0
            b_py = rec(expr[2], loc_py, loc_t, loc_s)
            bnd_py = str(c_val) if c_val is not None else rec(bnd, cur_py, cur_t, cur_s)
            return f"[{b_py} for {iv_py} in range({bnd_py})]"

        if h == "one-hot":
            tok_py = rec(expr[1], cur_py, cur_t, cur_s)
            tt = self.ti.infer(expr[1], cur_t, cur_s)
            if (len(expr) == 2 or expr[2] == "out") and self.use_sparse_out:
                if tt.nullable:
                    tv = self._fresh_tmp("_tok_")
                    out_lines.append(f"{indent}{tv} = {tok_py}")
                    return f"({{{tv}: 1.0}} if {tv} is not None else {{}})"
                return f"{{{tok_py}: 1.0}}"
            c_py = str(self.prog.out) if len(expr) == 2 else rec(expr[2], cur_py, cur_t, cur_s)
            return f"[1.0 if _c == {tok_py} else 0.0 for _c in range({c_py})]"

        if h == "vote":
            cond_py = rec(expr[1], cur_py, cur_t, cur_s)
            tgts_py = rec(expr[2], cur_py, cur_t, cur_s)
            if len(expr) == 4:
                w_py = rec(expr[3], cur_py, cur_t, cur_s)
                wt = self.ti.infer(expr[3], cur_t, cur_s)
                if wt.nullable:
                    wv = self._fresh_tmp("_wv_")
                    out_lines.append(f"{indent}{wv} = {w_py}")
                    w_float = f"(0.0 if {wv} is None else float({wv}))"
                else:
                    w_float = f"float({w_py})"
            else:
                w_float = "1.0"
            if self.use_sparse_out:
                return f"({{_k: {w_float} for _k in {tgts_py}}} if {cond_py} else {{}})"
            c_py = str(self.prog.out)
            return f"[({w_float} if (_c in {tgts_py} and {cond_py}) else 0.0) for _c in range({c_py})]"

        if h == "cumsum":
            self._use_helper("_cumsum")
            return f"_cumsum({rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "dot":
            u_py = rec(expr[1], cur_py, cur_t, cur_s)
            v_py = rec(expr[2], cur_py, cur_t, cur_s)
            return f"sum(_a * _b for _a, _b in zip({u_py}, {v_py}))"

        if h == "bin":
            x_py = rec(expr[1], cur_py, cur_t, cur_s)
            xt = self.ti.infer(expr[1], cur_t, cur_s)
            cuts_py = rec(expr[2], cur_py, cur_t, cur_s)
            if xt.nullable:
                self._use_helper("_ge")
                return f"sum(1 for _c in {cuts_py} if _ge({x_py}, _c))"
            return f"sum(1 for _c in {cuts_py} if {x_py} >= _c)"

        if h == "ref":
            ct = self.ti.infer(expr[1], cur_t, cur_s)
            c_py = rec(expr[1], cur_py, cur_t, cur_s)
            kt = self.ti.infer(expr[2], cur_t, cur_s)
            k_py = rec(expr[2], cur_py, cur_t, cur_s)
            if ct.kind == "vec":
                if kt.nullable:
                    return f"(None if {k_py} is None else {c_py}[{k_py}])"
                return f"{c_py}[{k_py}]"
            if ct.kind == "dict":
                vt = ct.dict_val or _VT_REAL
                def_py = rec(expr[3], cur_py, cur_t, cur_s) if len(expr) == 4 else self._default_py_expr(vt)
                return self._emit_dict_read_expr(c_py, k_py, kt, def_py, vt, ct.dict_mode)
            return f"{c_py}[{k_py}]"

        if h in ("argmax", "argmin"):
            vt = self.ti.infer(expr[1], cur_t, cur_s)
            v_py = rec(expr[1], cur_py, cur_t, cur_s)
            if vt.sparse:
                self._use_helper("_svec_argmax")
                return f"_svec_argmax({v_py})"
            fn_name = "max" if h == "argmax" else "min"
            return f"{fn_name}(range(len({v_py})), key={v_py}.__getitem__)"

        # Boolean ops & comparisons
        if h == "not":
            return f"(not {rec(expr[1], cur_py, cur_t, cur_s)})"

        if h == "none?":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            if at.kind != "int":
                return "False"
            return f"({rec(expr[1], cur_py, cur_t, cur_s)} is None)"

        if h in ("and", "or"):
            if len(expr) == 2:
                fn_name = "all" if h == "and" else "any"
                return f"{fn_name}({rec(expr[1], cur_py, cur_t, cur_s)})"
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            return f"({a_py} {h} {b_py})"

        if h == "=":
            if expr[2] == "'none":
                at = self.ti.infer(expr[1], cur_t, cur_s)
                return "False" if at.kind != "int" else f"({rec(expr[1], cur_py, cur_t, cur_s)} is None)"
            if expr[1] == "'none":
                bt = self.ti.infer(expr[2], cur_t, cur_s)
                return "False" if bt.kind != "int" else f"({rec(expr[2], cur_py, cur_t, cur_s)} is None)"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
            return self._eq_expr(rec(expr[1], cur_py, cur_t, cur_s), rec(expr[2], cur_py, cur_t, cur_s), at, bt)

        if h == "<>":
            if expr[2] == "'none":
                at = self.ti.infer(expr[1], cur_t, cur_s)
                return "True" if at.kind != "int" else f"({rec(expr[1], cur_py, cur_t, cur_s)} is not None)"
            if expr[1] == "'none":
                bt = self.ti.infer(expr[2], cur_t, cur_s)
                return "True" if bt.kind != "int" else f"({rec(expr[2], cur_py, cur_t, cur_s)} is not None)"
            at = self.ti.infer(expr[1], cur_t, cur_s)
            bt = self.ti.infer(expr[2], cur_t, cur_s)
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
            x_py = rec(expr[1], cur_py, cur_t, cur_s)
            vs_py = rec(expr[2], cur_py, cur_t, cur_s)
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
            ks_py = rec(expr[1], cur_py, cur_t, cur_s)
            vs_py = rec(expr[2], cur_py, cur_t, cur_s)
            a_py = rec(expr[3], cur_py, cur_t, cur_s)
            b_py = rec(expr[4], cur_py, cur_t, cur_s)
            return f"({a_py} is not None and {b_py} is not None and ({a_py}, {b_py}) in zip({ks_py}, {vs_py}))"

        # Arithmetic & folds
        if h == "+":
            if len(expr) == 2:
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.nullable:
                    return f"(None if any(_e is None for _e in {v_py}) else sum({v_py}))"
                return f"sum({v_py})"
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
                self.imports.add("math")
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.nullable:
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

        if h == "div":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.nullable:
                return f"(None if {a_py} is None else {a_py} // {b_py})"
            return f"({a_py} // {b_py})"

        if h == "%":
            at = self.ti.infer(expr[1], cur_t, cur_s)
            a_py = rec(expr[1], cur_py, cur_t, cur_s)
            b_py = rec(expr[2], cur_py, cur_t, cur_s)
            if at.nullable:
                return f"(None if {a_py} is None else {a_py} % {b_py})"
            return f"({a_py} % {b_py})"

        if h in ("max", "min"):
            if len(expr) == 2:
                v_py = rec(expr[1], cur_py, cur_t, cur_s)
                vt = self.ti.infer(expr[1], cur_t, cur_s)
                if vt.nullable:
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
                return f"[None if _x is None else abs(_x) for _x in {a_py}]"
            if at.nullable:
                return f"(None if {a_py} is None else abs({a_py}))"
            return f"abs({a_py})"

        # Control flow
        if h == "if":
            c_py = rec(expr[1], cur_py, cur_t, cur_s)
            a_py = rec(expr[2], cur_py, cur_t, cur_s)
            b_py = rec(expr[3], cur_py, cur_t, cur_s)
            return f"({a_py} if {c_py} else {b_py})"

        if h == "if~":
            self._use_helper("_soft_if")
            g_py = rec(expr[1], cur_py, cur_t, cur_s)
            a_py = rec(expr[2], cur_py, cur_t, cur_s)
            b_py = rec(expr[3], cur_py, cur_t, cur_s)
            return f"_soft_if({g_py}, {a_py}, {b_py})"

        if h == "cond":
            res_v = self._fresh_tmp("_cond_")
            for i, cl in enumerate(expr[1:]):
                if cl[0] == "else":
                    out_lines.append(f"{indent}else:")
                    b_py = rec(cl[1], cur_py, cur_t, cur_s)
                    out_lines.append(f"{indent}    {res_v} = {b_py}")
                else:
                    kw = "if" if i == 0 else "elif"
                    c_py = rec(cl[0], cur_py, cur_t, cur_s)
                    out_lines.append(f"{indent}{kw} {c_py}:")
                    b_py = rec(cl[1], cur_py, cur_t, cur_s)
                    out_lines.append(f"{indent}    {res_v} = {b_py}")
            return res_v

        if h == "case":
            val_py = rec(expr[1], cur_py, cur_t, cur_s)
            cv = self._fresh_tmp("_case_")
            res_v = self._fresh_tmp("_res_")
            out_lines.append(f"{indent}{cv} = {val_py}")
            for i, cl in enumerate(expr[2:]):
                if cl[0] == "else":
                    out_lines.append(f"{indent}else:")
                    b_py = rec(cl[1], cur_py, cur_t, cur_s)
                    out_lines.append(f"{indent}    {res_v} = {b_py}")
                else:
                    kw = "if" if i == 0 else "elif"
                    pat = cl[0]
                    if isinstance(pat, list) and pat[:1] == ["vec"]:
                        p_py = rec(pat, cur_py, cur_t, cur_s)
                        out_lines.append(f"{indent}{kw} {cv} in {p_py}:")
                    else:
                        p_py = rec(pat, cur_py, cur_t, cur_s)
                        out_lines.append(f"{indent}{kw} {cv} == {p_py}:")
                    b_py = rec(cl[1], cur_py, cur_t, cur_s)
                    out_lines.append(f"{indent}    {res_v} = {b_py}")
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
    prep = p.copy()
    prep.body = [_expand_pipes(s) for s in prep.body]
    return _Detranspiler(
        prep,
        func_name=func_name,
        include_decorator=include_decorator,
        glosses=glosses,
        harden=harden,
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
    if asm.is_str_lit(expr):
        out.add(asm.unquote_str(expr))
        return
    if isinstance(expr, list):
        for a in expr:
            _collect_str_lits(a, out)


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

    eff_vocab = vocab_size
    if eff_vocab is None and p.out is None and p.out_kind == "tokenizer":
        max_id = int(x_cpu.max().item()) if x_cpu.numel() else 0
        if enc_fn is not None:
            lits: set[str] = set()
            _collect_str_lits(p.body, lits)
            for s in lits:
                res = enc_fn(s)
                if isinstance(res, int) and res > max_id:
                    max_id = res
                elif isinstance(res, (list, tuple)) and len(res) == 1 and int(res[0]) > max_id:
                    max_id = int(res[0])
        eff_vocab = max(1, max_id + 1)

    ev = shrdlu.eval_program(
        p,
        x_cpu,
        encode_token=enc_fn,
        tokenizer=hf_tok,
        vocab_size=eff_vocab,
    )
    code = detranspile(p, simplify=simplify, harden=harden, vocab_size=eff_vocab)
    fn = exec_detranspiled(code)

    B, T = x_cpu.shape
    is_logits = ev.logits is not None
    is_real = (not is_logits) and (p.out_kind == "real" or ev.value.kind == "real")
    out_dim = int(ev.logits.shape[-1]) if is_logits else (int(p.out) if p.out is not None else (eff_vocab or 1))
    none_idx = p.none_class_index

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
                assert ev.logits is not None
                ref_vec = ev.logits[b] if p.readout == "last" else ev.logits[b, t_idx]
                ref_list = ref_vec.tolist()
                if isinstance(py_step, dict):
                    py_vec = [0.0] * out_dim
                    for k, v in py_step.items():
                        if isinstance(k, int):
                            ki = k
                        else:
                            if enc_fn is None:
                                raise ValueError(f"cannot encode string logit key {k!r} without encode_token")
                            enc = enc_fn(str(k))
                            ki = enc if isinstance(enc, int) else int(enc[0])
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
            elif is_real:
                ref_f = float(ev.preds[b].item()) if p.readout == "last" else float(ev.preds[b, t_idx].item())
                py_f = float(py_step)
                step_err = abs(py_f - ref_f)
                if step_err > max_abs_err:
                    max_abs_err = step_err
                if step_err <= atol:
                    matched += 1
            else:
                ref_pred = int(ev.preds[b].item()) if p.readout == "last" else int(ev.preds[b, t_idx].item())
                ref_is_none = (
                    ev.value.is_none is not None
                    and ev.value.is_none.ndim == 2
                    and bool(ev.value.is_none[b, t_idx].item())
                )
                if py_step is None and ref_is_none and none_idx is None:
                    matched += 1
                    continue
                if py_step is None:
                    py_int = none_idx if none_idx is not None else 0
                elif isinstance(py_step, bool):
                    py_int = int(py_step)
                elif isinstance(py_step, int):
                    py_int = py_step
                elif isinstance(py_step, str) and enc_fn is not None:
                    enc = enc_fn(py_step)
                    py_int = enc if isinstance(enc, int) else int(enc[0])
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
