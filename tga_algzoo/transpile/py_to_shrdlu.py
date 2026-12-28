"""Python -> `shrdlu` v4 AST transpiler (`docs/transpiler.md`).

Lowers a bounded, statically analyzable subset of Python (via `ast`) into a validated
shrdlu v4 `shrdlu.Program` (zero legacy v3 forms), which `compile.compile_program` and
`asm.assemble` turn directly into working `btga`, `hybrid`, or `bgdn` weights.

Unsupported unbounded constructs (`while`, recursion, dynamic list mutation, nested dicts,
non-constant `//`/`%` divisors, `try`/`class`/`yield`/etc.) fail fast with `TranspileError`
carrying `.lineno` and `.reason`.
"""

from __future__ import annotations

import ast
import copy
import inspect
import math
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .. import shrdlu
from ..etaoin import asm
from ..models.tasks import _S3_TABLE
from ..shrdlu import compile as compile_mod, opt as shrdlu_opt

# --- Public exception, decorator, and runnable Python helpers ------------------------------------


class TranspileError(ValueError):
    """Raised when a Python construct cannot lower to a bounded-depth bTGA/bGDN circuit."""

    def __init__(self, message: str, *, lineno: int | None = None) -> None:
        self.lineno = lineno
        self.reason = message
        full = f"line {lineno}: {message}" if lineno is not None else message
        super().__init__(full)


def _normalize_out_spec(
    out: int | str | tuple[Any, ...] | list[Any] | None,
    out_none: bool,
    tokenizer: str | None,
) -> tuple[int | None, str, tuple[str, ...]]:
    """Normalize `@shrdlu_program` output specification to `(out, out_kind, out_labels)`."""
    if out is None:
        if tokenizer is None:
            raise ValueError("`out=None` requires `tokenizer='...'`")
        return None, "tokenizer", ()
    if isinstance(out, str):
        if out == "real":
            return None, "real", ()
        raise ValueError(f"unsupported string out={out!r}; expected 'real'")
    if isinstance(out, (tuple, list)):
        if len(out) == 2 and isinstance(out[0], int) and not isinstance(out[0], bool) and out[1] == "none":
            c = int(out[0])
            if c < 1:
                raise ValueError(f"out class count must be >= 1, got {c}")
            return c + 1, "int_none", ()
        if out and all(isinstance(s, str) for s in out):
            lbls = tuple(s if s.startswith("'") else f"'{s}" for s in out)
            return len(lbls), "labels", lbls
        raise ValueError(f"malformed tuple out={out!r}; expected (C, 'none') or (lbl0, lbl1, ...)")
    if isinstance(out, int) and not isinstance(out, bool):
        if out < 1:
            raise ValueError(f"out must be >= 1, got {out}")
        if out_none:
            return out + 1, "int_none", ()
        return out, "int", ()
    raise ValueError(f"unsupported out={out!r}")


def shrdlu_program(
    *,
    arch: str = "hybrid",
    n: int = 8,
    vocab: int | None = None,
    out: int | str | tuple[Any, ...] | list[Any] | None = 2,
    out_none: bool = False,
    readout: str = "all",
    bidirectional: bool = False,
    ape: bool = False,
    blocks: tuple[int, int] | None = None,
    tokenizer: str | None = None,
    val: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator attaching shrdlu v4 compilation metadata to a runnable Python function."""
    if arch not in shrdlu.ARCHES:
        raise ValueError(f"arch must be one of {shrdlu.ARCHES}, got {arch!r}")
    if readout not in ("all", "last"):
        raise ValueError(f"readout must be 'all' or 'last', got {readout!r}")
    if arch != "btga" and (bidirectional or ape):
        raise ValueError(f"`bidirectional` and `ape` are only allowed on btga, not {arch!r}")
    if blocks is not None:
        if not (isinstance(blocks, (tuple, list)) and len(blocks) == 2):
            raise ValueError(f"blocks must be a (B, K) pair, got {blocks!r}")
        B, K = int(blocks[0]), int(blocks[1])
        if B < 1 or K < 1 or (arch == "hybrid" and K < 2):
            raise ValueError(f"invalid blocks={(B, K)} for arch={arch!r}")
        blocks = (B, K)

    eff_out = None if (tokenizer is not None and out == 2 and not out_none) else out
    out_dim, out_kind, out_labels = _normalize_out_spec(eff_out, out_none, tokenizer)

    spec = {
        "arch": arch,
        "n": int(n),
        "vocab": None if (val or tokenizer is not None) else vocab,
        "out": out_dim,
        "out_kind": out_kind,
        "out_labels": out_labels,
        "readout": readout,
        "bidirectional": bool(bidirectional),
        "ape": bool(ape),
        "blocks": blocks,
        "tokenizer": tokenizer,
        "val": bool(val),
    }

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, "_shrdlu_spec", dict(spec))
        return fn

    return _decorator


# --- Directly runnable Python helpers matching shrdlu v4 primitives & macros ---------------------

_S3_LIST = _S3_TABLE.tolist()


def s3_mul(a: int, b: int) -> int:
    """Composition in S_3 ($A_3$-first convention, indices 0..5)."""
    return int(_S3_LIST[int(a) % 6][int(b) % 6])


def d4_mul(a: int, b: int) -> int:
    """Composition in D_4 (0..3 = r^k, 4..7 = s*r^k)."""
    ra, fa = (int(a) % 8) % 4, (int(a) % 8) // 4
    rb, fb = (int(b) % 8) % 4, (int(b) % 8) // 4
    if fb == 0:
        return fa * 4 + (ra + rb) % 4
    return (1 - fa) * 4 + (rb - ra) % 4


def opaque_hole(*args: Any, inputs: tuple[Any, ...] = (), out_type: Any = "real", **kwargs: Any) -> Any:
    """Honest placeholder for an unlifted shrdlu v4 hole `(? (from ...) (type T))`."""
    if out_type == "bool":
        return False
    if out_type == "int":
        return None
    if out_type == "vec_out":
        return {}
    if isinstance(out_type, tuple) and len(out_type) == 2 and out_type[0] == "vec":
        return [0.0] * int(out_type[1])
    return 0.0


def one_hot(tok: Any, domain: int | None = None) -> Any:
    """One-hot real vector (dense list when `domain` given, sparse dict otherwise)."""
    if domain is None:
        return {} if tok is None else {tok: 1.0}
    return [1.0 if (tok is not None and c == tok) else 0.0 for c in range(int(domain))]


def vote(cond: bool, targets: Sequence[Any], weight: float = 1.0, domain: int | None = None) -> Any:
    """Sparse/dense output score contribution on `targets` when `cond` holds."""
    if domain is None:
        return {k: float(weight) for k in targets} if cond else {}
    tset = set(targets)
    return [(float(weight) if (cond and c in tset) else 0.0) for c in range(int(domain))]


def cumsum(v: Sequence[float]) -> list[float]:
    out: list[float] = []
    acc = 0.0
    for x in v:
        acc += float(x)
        out.append(acc)
    return out


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(u, v))


def argmax(v: Sequence[float] | dict[Any, float]) -> Any:
    if isinstance(v, dict):
        if not v:
            return None
        best_k = max(v, key=v.__getitem__)
        return best_k if v[best_k] > 0.0 else None
    return max(range(len(v)), key=v.__getitem__)


def argmin(v: Sequence[float]) -> int:
    return min(range(len(v)), key=v.__getitem__)


def bin_of(x: float, cutpoints: Sequence[float]) -> int:
    return sum(1 for c in cutpoints if x >= c)


def paired(ks: Sequence[Any], vs: Sequence[Any], a: Any, b: Any) -> bool:
    return a is not None and b is not None and (a, b) in zip(ks, vs)


def soft_eq(a: float, b: float, w: float = 1.0) -> float:
    d = (float(a) - float(b)) / float(w)
    return math.exp(-(d * d))


def soft_lt(a: float, b: float, w: float = 1.0) -> float:
    z = (float(b) - float(a)) / float(w)
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))


def soft_if(g: float, a: Any, b: Any) -> Any:
    gc = max(0.0, min(1.0, float(g)))
    if isinstance(a, list) and isinstance(b, list):
        return [gc * float(x) + (1.0 - gc) * float(y) for x, y in zip(a, b)]
    return gc * float(a) + (1.0 - gc) * float(b)


def mean(seq: Sequence[Any], *, bidirectional: bool = True) -> list[Any]:
    n = len(seq)
    if n == 0:
        return []
    is_vec = isinstance(seq[0], (list, tuple))
    out: list[Any] = []
    for t in range(n):
        hi = n if bidirectional else t + 1
        if is_vec:
            L = len(seq[0])
            out.append([sum(float(seq[j][c]) for j in range(hi)) / hi for c in range(L)])
        else:
            out.append(sum(float(seq[j]) for j in range(hi)) / hi)
    return out


def hist(seq: Sequence[int], domain: int, *, bidirectional: bool = True) -> list[list[float]]:
    n = len(seq)
    return [
        [sum(1.0 for j in range(n if bidirectional else t + 1) if seq[j] == c) / (n if bidirectional else t + 1) for c in range(domain)]
        for t in range(n)
    ]


def count_of(seq: Sequence[Any], *, bidirectional: bool = True) -> list[int]:
    n = len(seq)
    return [sum(1 for j in range(n if bidirectional else t + 1) if seq[j] == seq[t]) for t in range(n)]


def mode(seq: Sequence[int], domain: int, *, bidirectional: bool = False) -> list[int]:
    n = len(seq)
    return [
        max(range(domain), key=lambda c: sum(1 for j in range(n if bidirectional else t + 1) if seq[j] == c))
        for t in range(n)
    ]


def cdf(seq: Sequence[int], domain: int, *, bidirectional: bool = True) -> list[list[float]]:
    return [cumsum(row) for row in hist(seq, domain, bidirectional=bidirectional)]


def rank(xs: Sequence[float], *, bidirectional: bool = True) -> list[int]:
    n = len(xs)
    return [sum(1 for j in range(n if bidirectional else t + 1) if xs[j] < xs[t]) for t in range(n)]


def kth_largest(k: int, xs: Sequence[float]) -> list[int | None]:
    n = len(xs)
    rk = [sum(1 for m in range(n) if xs[m] > xs[j]) for j in range(n)]
    pos = next((j for j in range(n) if rk[j] == k - 1), None)
    return [pos for _ in range(n)]


def gather(arr: Sequence[Any], idxs: Sequence[int | None], default: Any = None, *, bidirectional: bool = True) -> list[Any]:
    n = len(arr)
    return [
        arr[idx] if (idx is not None and 0 <= idx < (n if bidirectional else t + 1)) else default
        for t, idx in enumerate(idxs)
    ]


def ptr_hop(k: int, ptr: Sequence[int], next_ptr: Sequence[int]) -> list[int]:
    cur = list(ptr)
    for _ in range(int(k)):
        cur = [next_ptr[p] for p in cur]
    return cur


# --- Internal AST & symbolic helpers -------------------------------------------------------------

_FORBIDDEN_LIST_METHODS = frozenset({"extend", "pop", "insert", "remove", "sort", "reverse", "clear"})
_RESERVED_SHRDLU = frozenset(shrdlu._CORE_FORMS) | frozenset(shrdlu._MACRO_FORMS) | {
    "in", "x", "n", "pos", "out", "else", "from", "type", "mod+", "s3-mul", "d4-mul",
}


class _NotConst(Exception):
    pass


@dataclass(frozen=True)
class _Prev:
    """Symbolic placeholder for the pre-iteration value `s_{t-1}` of a loop-carried variable."""
    name: str


@dataclass
class _DictWrite:
    cond: Any
    key: Any
    val: Any
    mode: str = "overwrite"  # "overwrite" | "add" | "flip"
    lineno: int | None = None


@dataclass
class _DictRead:
    placeholder: str
    query: Any
    default: Any  # None -> omitted default; other -> shrdlu expr
    read_before_write: bool
    lineno: int | None = None


@dataclass
class _DictState:
    name: str
    decay: Any = 1
    writes: list[_DictWrite] = field(default_factory=list)
    reads: list[_DictRead] = field(default_factory=list)
    has_written_so_far: bool = False


@dataclass
class _ScoreAcc:
    """Symbolic accumulator for LM `dict[Tok, float]` score vectors lowered to v4 `vec` algebra."""
    terms: list[Any] = field(default_factory=list)
    scale: Any | None = None

    def copy(self) -> _ScoreAcc:
        return _ScoreAcc(terms=copy.deepcopy(self.terms), scale=copy.deepcopy(self.scale))

    def to_expr(self) -> Any:
        if not self.terms:
            base: Any = ["vec-of", ["_c", "out"], 0.0]
        else:
            base = self.terms[0]
            for term in self.terms[1:]:
                if isinstance(term, list) and len(term) == 2 and term[0] == "-":
                    base = ["-", base, term[1]]
                else:
                    base = ["+", base, term]
        if self.scale is not None:
            base = ["*", base, self.scale]
        return base


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _call_name(func.value)
        return f"{base}.{func.attr}" if base is not None else func.attr
    return None


def _is_const_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _clean_num(val: float | int) -> int | float:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    f = float(val)
    if math.isinf(f):
        return f
    if f.is_integer() and abs(f) < 1e9:
        return int(f)
    return f


def _eval_const(node: ast.AST, consts: dict[str, Any]) -> Any:
    """Safely evaluate compile-time constant Python AST expressions without `eval()`."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in consts:
            return consts[node.id]
        if node.id == "True":
            return True
        if node.id == "False":
            return False
        if node.id == "None":
            return None
        raise _NotConst(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval_const(node.operand, consts)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
        raise _NotConst("unary")
    if isinstance(node, ast.BinOp):
        a = _eval_const(node.left, consts)
        b = _eval_const(node.right, consts)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.FloorDiv):
            return a // b
        if isinstance(node.op, ast.Mod):
            return a % b
        if isinstance(node.op, ast.Pow):
            return a ** b
        raise _NotConst("binop")
    if isinstance(node, ast.Tuple):
        return tuple(_eval_const(e, consts) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_const(e, consts) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_const(e, consts) for e in node.elts}
    if isinstance(node, ast.Dict):
        out_d: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise _NotConst("dict unpack")
            out_d[_eval_const(k, consts)] = _eval_const(v, consts)
        return out_d
    if isinstance(node, ast.Subscript):
        return _eval_const(node.value, consts)[_eval_const(node.slice, consts)]
    if isinstance(node, ast.Call):
        fn = _call_name(node.func)
        if fn in ("frozenset", "set", "tuple", "list") and not node.keywords:
            ctor = {"frozenset": frozenset, "set": set, "tuple": tuple, "list": list}[fn]
            if not node.args:
                return ctor()
            if len(node.args) == 1:
                return ctor(_eval_const(node.args[0], consts))
        if fn == "float" and len(node.args) == 1 and not node.keywords:
            return float(_eval_const(node.args[0], consts))
        if fn in ("int", "abs", "min", "max", "len", "bool") and not node.keywords:
            bmap = {"int": int, "abs": abs, "min": min, "max": max, "len": len, "bool": bool}
            return bmap[fn](*(_eval_const(a, consts) for a in node.args))
        if fn == "range" and not node.keywords:
            return tuple(range(*(int(_eval_const(a, consts)) for a in node.args)))
    raise _NotConst(type(node).__name__)


def _bin_fold(op: str, items: list[Any], *, empty: Any = None) -> Any:
    """Fold associative binary operator left-to-right (NEVER variadic)."""
    if not items:
        return empty
    acc = items[0]
    for it in items[1:]:
        acc = [op, acc, it]
    return acc


def _contains_prev(expr: Any, name: str | None = None) -> bool:
    if isinstance(expr, _Prev):
        return name is None or expr.name == name
    if isinstance(expr, list):
        return any(_contains_prev(e, name) for e in expr)
    return False


def _prev_names(expr: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(expr, _Prev):
        out.add(expr.name)
    elif isinstance(expr, list):
        for e in expr:
            out.update(_prev_names(e))
    return out


def _replace_prev(expr: Any, mapping: dict[str, Any]) -> Any:
    if isinstance(expr, _Prev):
        return copy.deepcopy(mapping[expr.name]) if expr.name in mapping else expr
    if isinstance(expr, list):
        return [_replace_prev(e, mapping) for e in expr]
    return expr


def _replace_ident(expr: Any, mapping: dict[str, Any]) -> Any:
    if isinstance(expr, str):
        return copy.deepcopy(mapping[expr]) if expr in mapping else expr
    if isinstance(expr, list) and expr:
        h = expr[0]
        if h == "?":
            return ["?", ["from", *(_replace_ident(a, mapping) for a in expr[1][1:])], copy.deepcopy(expr[2])]
        if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list):
            iv, bnd = expr[1]
            sub = {k: v for k, v in mapping.items() if k != iv}
            return ["vec-of", [iv, _replace_ident(bnd, mapping)], _replace_ident(expr[2], sub)]
        if h in ("attend", "attend~") and len(expr) in (4, 5) and isinstance(expr[1], list):
            jv = expr[1][0]
            sub = {k: v for k, v in mapping.items() if k != jv}
            out = [h, [jv], _replace_ident(expr[2], sub), _replace_ident(expr[3], sub)]
            if len(expr) == 5:
                out.append(_replace_ident(expr[4], mapping))
            return out
        if h == "at" and len(expr) == 3:
            return ["at", expr[1], _replace_ident(expr[2], mapping)]
        if h in ("let", "let*") and len(expr) >= 3:
            sub = dict(mapping)
            binds = []
            for b in expr[1]:
                binds.append([b[0], _replace_ident(b[1], sub if h == "let*" else mapping)])
                sub.pop(b[0], None)
            return [h, binds, *(_replace_ident(e, sub) for e in expr[2:])]
        return [h, *(_replace_ident(e, mapping) for e in expr[1:])]
    return expr


def _make_prev(expr: Any, k: int, pad: Any = None) -> Any:
    if k <= 0:
        return expr
    if pad is None and isinstance(expr, list) and expr[:1] == ["prev"] and len(expr) in (2, 3):
        prev_k = int(expr[2]) if len(expr) == 3 and _is_const_num(expr[2]) else 1
        return ["prev", expr[1], prev_k + k]
    if pad is None or pad == "'none":
        return ["prev", expr] if k == 1 else ["prev", expr, k]
    return ["prev", expr, k, pad]


def _negate_bool(expr: Any) -> Any:
    if expr == "#t":
        return "#f"
    if expr == "#f":
        return "#t"
    if isinstance(expr, list) and len(expr) == 2 and expr[0] == "not":
        return expr[1]
    if isinstance(expr, list) and len(expr) == 3:
        if expr[0] == "=":
            return ["<>", expr[1], expr[2]]
        if expr[0] == "<>":
            return ["=", expr[1], expr[2]]
    return ["not", expr]


def _conjoin(conds: list[Any]) -> Any:
    flat: list[Any] = []
    for c in conds:
        if c == "#t":
            continue
        if c == "#f":
            return "#f"
        flat.append(c)
    if not flat:
        return "#t"
    return _bin_fold("and", flat)


def _simp_add(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a + b)
    if a == 0 or a == 0.0:
        return b
    if b == 0 or b == 0.0:
        return a
    return ["+", a, b]


def _simp_sub(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a - b)
    if b == 0 or b == 0.0:
        return a
    if a == 0 or a == 0.0:
        return ["-", b]
    return ["-", a, b]


def _simp_mul(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a * b)
    if a == 0 or a == 0.0 or b == 0 or b == 0.0:
        return 0
    if a == 1 or a == 1.0:
        return b
    if b == 1 or b == 1.0:
        return a
    return ["*", a, b]


def _extract_affine(expr: Any, var_name: str) -> tuple[Any, Any] | None:
    """Decompose `expr` as `decay * _Prev(var_name) + addend`, or None if nonlinear."""
    if isinstance(expr, _Prev):
        return (1, 0) if expr.name == var_name else (0, expr)
    if not _contains_prev(expr, var_name):
        return (0, expr)
    if not isinstance(expr, list) or not expr:
        return None
    h = expr[0]
    if h == "+" and len(expr) == 3:
        s1, s2 = _extract_affine(expr[1], var_name), _extract_affine(expr[2], var_name)
        if s1 is None or s2 is None:
            return None
        return (_simp_add(s1[0], s2[0]), _simp_add(s1[1], s2[1]))
    if h == "-":
        if len(expr) == 2:
            s = _extract_affine(expr[1], var_name)
            return None if s is None else (_simp_sub(0, s[0]), _simp_sub(0, s[1]))
        if len(expr) == 3:
            s1, s2 = _extract_affine(expr[1], var_name), _extract_affine(expr[2], var_name)
            if s1 is None or s2 is None:
                return None
            return (_simp_sub(s1[0], s2[0]), _simp_sub(s1[1], s2[1]))
        return None
    if h == "*" and len(expr) == 3:
        h1, h2 = _contains_prev(expr[1], var_name), _contains_prev(expr[2], var_name)
        if h1 and h2:
            return None
        if h1:
            s = _extract_affine(expr[1], var_name)
            return None if s is None else (_simp_mul(s[0], expr[2]), _simp_mul(s[1], expr[2]))
        s = _extract_affine(expr[2], var_name)
        return None if s is None else (_simp_mul(expr[1], s[0]), _simp_mul(expr[1], s[1]))
    if h == "/" and len(expr) == 3 and not _contains_prev(expr[2], var_name):
        s = _extract_affine(expr[1], var_name)
        if s is None:
            return None
        d_out = 0 if s[0] == 0 else ["/", s[0], expr[2]]
        b_out = 0 if s[1] == 0 else ["/", s[1], expr[2]]
        return (d_out, b_out)
    if h == "if" and len(expr) == 4 and not _contains_prev(expr[1], var_name):
        st, sf = _extract_affine(expr[2], var_name), _extract_affine(expr[3], var_name)
        if st is None or sf is None:
            return None
        c = expr[1]
        d_out = st[0] if st[0] == sf[0] else ["if", c, st[0], sf[0]]
        b_out = st[1] if st[1] == sf[1] else ["if", c, st[1], sf[1]]
        return (d_out, b_out)
    if h == "cond" and len(expr) >= 2:
        d_cls, b_cls = [], []
        for cl in expr[1:]:
            if cl[0] != "else" and _contains_prev(cl[0], var_name):
                return None
            sub = _extract_affine(cl[1], var_name)
            if sub is None:
                return None
            d_cls.append([cl[0], sub[0]])
            b_cls.append([cl[0], sub[1]])
        d_vals = [c[1] for c in d_cls]
        b_vals = [c[1] for c in b_cls]
        d_out = d_vals[0] if all(v == d_vals[0] for v in d_vals) else ["cond", *d_cls]
        b_out = b_vals[0] if all(v == b_vals[0] for v in b_vals) else ["cond", *b_cls]
        return (d_out, b_out)
    return None


def _is_soft_decay(expr: Any) -> bool:
    if _is_const_num(expr):
        f = float(expr)
        return f not in (-1.0, 0.0, 1.0)
    if isinstance(expr, list) and expr:
        if expr[0] == "if" and len(expr) == 4:
            return _is_soft_decay(expr[2]) or _is_soft_decay(expr[3])
        if expr[0] == "cond":
            return any(_is_soft_decay(cl[1]) for cl in expr[1:])
        return True
    return True


def _is_zero_literal(expr: Any) -> bool:
    if _is_const_num(expr) and float(expr) == 0.0:
        return True
    if isinstance(expr, list) and expr[:1] == ["vec"] and all(_is_const_num(e) and float(e) == 0.0 for e in expr[1:]):
        return True
    if isinstance(expr, list) and expr[:1] == ["vec-of"] and len(expr) == 3 and _is_const_num(expr[2]) and float(expr[2]) == 0.0:
        return True
    return False


# --- Core Python -> shrdlu v4 AST Transpiler -----------------------------------------------------

class _Transpiler:
    def __init__(
        self,
        fn_node: ast.FunctionDef,
        *,
        consts: dict[str, Any],
        arch: str,
        n: int,
        vocab: int | None,
        out: int | None,
        out_kind: str,
        out_labels: tuple[str, ...],
        readout: str,
        bidirectional: bool,
        ape: bool,
        blocks: tuple[int, int] | None,
        tokenizer: str | None,
    ) -> None:
        self.fn = fn_node
        self.consts = dict(consts)
        self.arch = arch
        self.n = n
        self.vocab = vocab
        self.out = out
        self.out_kind = out_kind
        self.out_labels = out_labels
        self.readout = readout
        self.bidirectional = bidirectional
        self.ape = ape
        self.blocks = blocks
        self.tokenizer = tokenizer

        args = fn_node.args.args
        if len(args) != 1:
            raise TranspileError(
                f"shrdlu function must take exactly 1 sequence parameter, got {len(args)}",
                lineno=fn_node.lineno,
            )
        self.seq_param = args[0].arg
        self.in_sym = "in" if (vocab is not None or tokenizer is not None) else "x"

        # Label name lookup: BROKEN -> "'broken" when out_kind == "labels"
        self.label_var_map: dict[str, str] = {}
        for lbl in out_labels:
            bare = lbl.lstrip("'")
            self.label_var_map[bare.upper()] = lbl

        self.defines: list[list[Any]] = []
        self.used_shrdlu_names: set[str] = set(_RESERVED_SHRDLU)
        self._tmp_id = 0

        # Top-level stream bindings: py_name -> shrdlu expr (usually a defined name or "in"/"x")
        self.streams: dict[str, Any] = {self.seq_param: self.in_sym}
        self.scalar_inits: dict[str, Any] = {}
        self.list_inits: set[str] = set()
        self.dict_inits: set[str] = set()
        # Local `n = len(tokens)` aliases
        self.len_aliases: set[str] = {"n"}
        self.pos_aliases: set[str] = set()

    def _cur_pos(self) -> Any:
        return "pos" if self.ape else ["step-index"]

    def _cur_len(self) -> Any:
        return "n" if self.bidirectional else ["cur-len"]

    def _fresh_name(self, base: str) -> str:
        s = re.sub(r"[^0-9a-zA-Z_]", "-", base.strip("_")).replace("_", "-").strip("-") or "v"
        if s[0].isdigit():
            s = "v-" + s
        cand = s
        i = 2
        while cand in self.used_shrdlu_names:
            cand = f"{s}-{i}"
            i += 1
        self.used_shrdlu_names.add(cand)
        return cand

    def _emit_define(self, py_name: str, expr: Any) -> str:
        # Avoid trivial re-defines of bare atoms
        if isinstance(expr, str) and expr in ("in", "x", "pos", "n"):
            return expr
        nm = self._fresh_name(py_name)
        self.defines.append(["define", nm, expr])
        return nm

    def _py_const_to_shrdlu(self, val: Any, lineno: int | None = None) -> Any:
        if val is None:
            return "'none"
        if isinstance(val, bool):
            return "#t" if val else "#f"
        if isinstance(val, int):
            return int(val)
        if isinstance(val, float):
            if math.isinf(val) and val < 0:
                return float("-inf")
            return float(val)
        if isinstance(val, str):
            if self.tokenizer is not None:
                return asm.quote_str(val)
            sym = f"'{val}"
            if sym in self.out_labels:
                return sym
            raise TranspileError(
                f"string literal {val!r} requires tokenizer='...' (or declared output label)",
                lineno=lineno,
            )
        if isinstance(val, (list, tuple)):
            return ["vec", *(self._py_const_to_shrdlu(e, lineno) for e in val)]
        if isinstance(val, (set, frozenset)):
            ordered = sorted(val, key=lambda z: (str(type(z)), str(z)))
            return ["vec", *(self._py_const_to_shrdlu(e, lineno) for e in ordered)]
        raise TranspileError(f"unsupported constant value {val!r}", lineno=lineno)

    # --- Top-level function body lowering --------------------------------------------------------

    def transpile(self) -> shrdlu.Program:
        self._check_forbidden_nodes(self.fn)
        body = list(self.fn.body)
        # Skip docstring
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]

        ret_expr: Any | None = None
        i = 0
        while i < len(body):
            stmt = body[i]

            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise TranspileError("function must return a value", lineno=stmt.lineno)
                ret_expr = self._lower_return(stmt.value)
                i += 1
                break

            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise TranspileError("top-level assignment target must be a simple variable name", lineno=stmt.lineno)
                self._lower_top_assign(stmt.targets[0].id, stmt.value, stmt.lineno)
                i += 1
                continue

            if isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name):
                    raise TranspileError("top-level annotated assignment must target a simple name", lineno=stmt.lineno)
                if stmt.value is not None:
                    self._lower_top_assign(stmt.target.id, stmt.value, stmt.lineno)
                i += 1
                continue

            if isinstance(stmt, ast.For):
                self._lower_top_for(stmt)
                i += 1
                continue

            if isinstance(stmt, ast.Expr):
                # Allow standalone opaque_hole(...) call (ignored unless assigned)
                if isinstance(stmt.value, ast.Call) and _call_name(stmt.value.func) == "opaque_hole":
                    i += 1
                    continue
                raise TranspileError(f"unsupported standalone expression statement", lineno=stmt.lineno)

            raise TranspileError(
                f"unsupported statement `{type(stmt).__name__}` in shrdlu function body",
                lineno=stmt.lineno,
            )

        if ret_expr is None:
            raise TranspileError("function is missing a `return` statement", lineno=self.fn.lineno)

        prog_body: list[Any] = [*self.defines, ret_expr]
        return shrdlu.Program(
            arch=self.arch,
            n=self.n,
            vocab=self.vocab,
            out=self.out,
            readout=self.readout,
            body=prog_body,
            bidirectional=self.bidirectional,
            ape=self.ape,
            out_kind=self.out_kind,
            out_labels=self.out_labels,
            blocks=self.blocks,
            tokenizer=self.tokenizer,
        )

    def _check_forbidden_nodes(self, fn: ast.FunctionDef) -> None:
        """Fail fast with exact line numbers on unbounded or unsupported Python constructs."""
        fn_name = fn.name
        for node in ast.walk(fn):
            if isinstance(node, ast.While):
                raise TranspileError("`while` loops are unbounded and cannot lower to a fixed-depth circuit", lineno=node.lineno)
            if isinstance(node, ast.Try):
                raise TranspileError("`try`/`except` blocks are unsupported in shrdlu circuits", lineno=node.lineno)
            if isinstance(node, ast.ClassDef):
                raise TranspileError("`class` definitions are unsupported inside shrdlu functions", lineno=node.lineno)
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                raise TranspileError("generators (`yield`) are unsupported in shrdlu circuits", lineno=node.lineno)
            if isinstance(node, (ast.AsyncFor, ast.AsyncWith, ast.AsyncFunctionDef, ast.Await)):
                raise TranspileError("async constructs are unsupported in shrdlu circuits", lineno=node.lineno)
            if isinstance(node, ast.With):
                raise TranspileError("`with` statements are unsupported in shrdlu circuits", lineno=node.lineno)
            if isinstance(node, (ast.Global, ast.Nonlocal, ast.Raise, ast.Delete, ast.Import, ast.ImportFrom)):
                raise TranspileError(f"`{type(node).__name__}` is unsupported inside shrdlu functions", lineno=node.lineno)
            if isinstance(node, ast.FunctionDef) and node is not fn:
                raise TranspileError("nested `def` functions are unsupported in shrdlu circuits", lineno=node.lineno)
            if isinstance(node, ast.Call):
                cname = _call_name(node.func)
                if cname == fn_name:
                    raise TranspileError(f"recursive call to `{fn_name}` is unbounded and unsupported", lineno=node.lineno)
                if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_LIST_METHODS:
                    # `.clear()` and `.pop(k, None)` on dicts are validated in loop lowering;
                    # reject all other mutating list methods immediately.
                    if node.func.attr not in ("clear", "pop"):
                        raise TranspileError(
                            f"dynamic list method `.{node.func.attr}()` is unsupported in bounded circuits",
                            lineno=node.lineno,
                        )

    def _lower_top_assign(self, name: str, value: ast.AST, lineno: int) -> None:
        # 1. `n = len(tokens)`
        if (
            isinstance(value, ast.Call)
            and _call_name(value.func) == "len"
            and len(value.args) == 1
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id == self.seq_param
        ):
            self.len_aliases.add(name)
            return

        # 2. `_pos = list(range(n))`
        if (
            isinstance(value, ast.Call)
            and _call_name(value.func) == "list"
            and len(value.args) == 1
            and isinstance(value.args[0], ast.Call)
            and _call_name(value.args[0].func) == "range"
            and len(value.args[0].args) == 1
            and self._is_len_expr(value.args[0].args[0])
        ):
            self.pos_aliases.add(name)
            self.streams[name] = self._cur_pos()
            return

        # 3. `var = list(other_stream)` (e.g. before ptr-hop loop)
        if (
            isinstance(value, ast.Call)
            and _call_name(value.func) == "list"
            and len(value.args) == 1
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id in self.streams
        ):
            self.streams[name] = self.streams[value.args[0].id]
            return

        # 4. Empty list / empty dict init before a loop
        if isinstance(value, ast.List) and not value.elts:
            self.list_inits.add(name)
            return
        if isinstance(value, ast.Dict) and not value.keys:
            self.dict_inits.add(name)
            return

        # 5. List comprehension over sequence positions: `[expr for t in range(n)]` or `[expr for tok in tokens]`
        if isinstance(value, ast.ListComp) and len(value.generators) == 1:
            gen = value.generators[0]
            if not gen.ifs:
                t_var, tok_var = self._match_seq_iter(gen.target, gen.iter)
                if t_var is not None or tok_var is not None:
                    e = self._lower_pos_expr(value.elt, t_var=t_var, tok_var=tok_var, local_env={})
                    self.streams[name] = self._emit_define(name, e)
                    return

        # 6. Helper function call returning a stream (e.g. `hist(tokens, 4)`, `rank(xs)`, `ptr_hop(8, ...)`)
        if isinstance(value, ast.Call):
            sh = self._try_lower_stream_call(value)
            if sh is not None:
                self.streams[name] = self._emit_define(name, sh)
                return

        # 7. Compile-time constant / loop-state initialization (e.g. `parity = False`, `state = None`, `d = 0`, `v = [0.0] * 4`)
        try:
            cv = _eval_const(value, self.consts)
            self.scalar_inits[name] = self._py_const_to_shrdlu(cv, lineno)
            return
        except _NotConst:
            pass

        # 8. `[0.0] * C` or `st = s[0]` initialization before a scan loop
        if (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Mult)
            and isinstance(value.left, ast.List)
            and len(value.left.elts) == 1
        ):
            try:
                elem_c = _eval_const(value.left.elts[0], self.consts)
                cnt = int(_eval_const(value.right, self.consts))
                self.scalar_inits[name] = ["vec-of", ["_c", cnt], self._py_const_to_shrdlu(elem_c, lineno)]
                return
            except _NotConst:
                pass

        if (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id in self.streams
            and isinstance(value.slice, ast.Constant)
            and value.slice.value == 0
        ):
            self.scalar_inits[name] = ["gather", self.streams[value.value.id], 0]
            return

        # 9. General scalar expression (could be `s = ...`)
        e = self._lower_pos_expr(value, t_var=None, tok_var=None, local_env={})
        self.streams[name] = self._emit_define(name, e)

    def _lower_return(self, value: ast.AST) -> Any:
        # `return arr[-1]`
        if isinstance(value, ast.Subscript):
            is_last = (
                (isinstance(value.slice, ast.UnaryOp) and isinstance(value.slice.op, ast.USub)
                 and isinstance(value.slice.operand, ast.Constant) and value.slice.operand.value == 1)
                or (isinstance(value.slice, ast.Constant) and value.slice.value == -1)
            )
            if is_last:
                return self._lower_return(value.value)
        if isinstance(value, ast.Name) and value.id in self.streams:
            return self.streams[value.id]
        if isinstance(value, ast.ListComp) and len(value.generators) == 1 and not value.generators[0].ifs:
            gen = value.generators[0]
            t_var, tok_var = self._match_seq_iter(gen.target, gen.iter)
            if t_var is not None or tok_var is not None:
                return self._lower_pos_expr(value.elt, t_var=t_var, tok_var=tok_var, local_env={})
        if isinstance(value, ast.Call):
            sh = self._try_lower_stream_call(value)
            if sh is not None:
                return sh
        return self._lower_pos_expr(value, t_var=None, tok_var=None, local_env={})

    def _is_len_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in self.len_aliases:
            return True
        if isinstance(node, ast.Constant) and node.value == self.n:
            return True
        if (
            isinstance(node, ast.Call)
            and _call_name(node.func) == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == self.seq_param
        ):
            return True
        return False

    def _match_seq_iter(self, target: ast.AST, iter_node: ast.AST) -> tuple[str | None, str | None]:
        """Match `t in range(n)`, `tok in tokens`, `t, tok in enumerate(tokens)` -> `(t_var, tok_var)`."""
        if isinstance(target, ast.Name):
            if isinstance(iter_node, ast.Name) and iter_node.id == self.seq_param:
                return None, target.id
            if (
                isinstance(iter_node, ast.Call)
                and _call_name(iter_node.func) == "range"
                and len(iter_node.args) == 1
                and self._is_len_expr(iter_node.args[0])
            ):
                return target.id, None
        if (
            isinstance(target, ast.Tuple)
            and len(target.elts) == 2
            and isinstance(target.elts[0], ast.Name)
            and isinstance(target.elts[1], ast.Name)
            and isinstance(iter_node, ast.Call)
            and _call_name(iter_node.func) == "enumerate"
            and len(iter_node.args) == 1
            and isinstance(iter_node.args[0], ast.Name)
            and iter_node.args[0].id == self.seq_param
        ):
            return target.elts[0].id, target.elts[1].id
        return None, None

    # --- Top-level `for` loops: ptr-hop, attention loops, or causal streaming loops --------------

    def _lower_top_for(self, loop: ast.For) -> None:
        # Pattern 1: Fixed-count pointer-hop loop `for _ in range(K): cur = [nxt[idx] ... for idx in cur]`
        if self._try_lower_ptr_hop_loop(loop):
            return

        t_var, tok_var = self._match_seq_iter(loop.target, loop.iter)
        if t_var is None and tok_var is None:
            raise TranspileError(
                "top-level `for` loop must iterate over `tokens`, `enumerate(tokens)`, `range(n)`, or fixed `range(K)` pointer hops",
                lineno=loop.lineno,
            )

        # Pattern 2: Attention loop (`for t in range(n): ... for j in range(...): ... out.append(...)`)
        if t_var is not None and self._try_lower_attention_loop(loop, t_var, tok_var):
            return

        # Pattern 3: Causal streaming / scan / dict / LM-score loop!
        self._lower_streaming_loop(loop, t_var=t_var, tok_var=tok_var)

    def _try_lower_ptr_hop_loop(self, loop: ast.For) -> bool:
        if not (
            isinstance(loop.iter, ast.Call)
            and _call_name(loop.iter.func) == "range"
            and len(loop.iter.args) == 1
            and len(loop.body) == 1
            and isinstance(loop.body[0], ast.Assign)
            and len(loop.body[0].targets) == 1
            and isinstance(loop.body[0].targets[0], ast.Name)
            and isinstance(loop.body[0].value, ast.ListComp)
        ):
            return False
        try:
            k = int(_eval_const(loop.iter.args[0], self.consts))
        except _NotConst:
            return False
        cur_name = loop.body[0].targets[0].id
        if cur_name not in self.streams:
            return False
        lc = loop.body[0].value
        if len(lc.generators) != 1 or lc.generators[0].ifs:
            return False
        gen = lc.generators[0]
        idx_var = None
        if isinstance(gen.target, ast.Name) and isinstance(gen.iter, ast.Name) and gen.iter.id == cur_name:
            idx_var = gen.target.id
        elif (
            isinstance(gen.target, ast.Tuple)
            and len(gen.target.elts) == 2
            and isinstance(gen.target.elts[1], ast.Name)
            and isinstance(gen.iter, ast.Call)
            and _call_name(gen.iter.func) == "enumerate"
            and len(gen.iter.args) == 1
            and isinstance(gen.iter.args[0], ast.Name)
            and gen.iter.args[0].id == cur_name
        ):
            idx_var = gen.target.elts[1].id
        if idx_var is None:
            return False
        elt = lc.elt
        # Unwrap `nxt[idx] if (...) else None`
        if isinstance(elt, ast.IfExp):
            elt = elt.body
        if (
            isinstance(elt, ast.Subscript)
            and isinstance(elt.value, ast.Name)
            and elt.value.id in self.streams
            and isinstance(elt.slice, ast.Name)
            and elt.slice.id == idx_var
        ):
            nxt_expr = self.streams[elt.value.id]
            ptr_expr = self.streams[cur_name]
            self.streams[cur_name] = self._emit_define(cur_name, ["ptr-hop", k, ptr_expr, nxt_expr])
            return True
        return False

    def _try_lower_attention_loop(self, loop: ast.For, t_var: str, tok_var: str | None) -> bool:
        """Recognize `for t in range(n):` loops containing explicit `for j in ...` attention or list-comp pooling."""
        has_inner_for = any(isinstance(s, ast.For) for s in loop.body)
        has_attend_call = any(
            isinstance(n, ast.Call) and _call_name(n.func) in ("_attend_hard", "_attend_soft")
            for n in ast.walk(loop)
        )
        if not (has_inner_for or has_attend_call):
            return False

        # Walk the per-`t` body sequentially, binding inner attend loops into local_env!
        local_env: dict[str, Any] = {}
        score_lists: dict[str, str] = {}   # py_list_name -> kind ("scores" | "vals")
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] = {}  # (sc_list, vl_list) -> (j_var, sc_expr, vl_expr)
        appended: dict[str, Any] = {}

        def _walk_t_stmts(stmts: list[ast.stmt], cur_j_map: dict[str, str], cur_loc: dict[str, Any]) -> None:
            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    nm = st.targets[0].id
                    if isinstance(st.value, ast.List) and not st.value.elts:
                        score_lists[nm] = "list"
                        continue
                    cur_loc[nm] = self._lower_pos_expr(
                        st.value, t_var=t_var, tok_var=tok_var, local_env=cur_loc,
                        j_map=cur_j_map, attend_pairs=attend_pairs,
                    )
                elif isinstance(st, ast.For):
                    # Inner attention loop `for j in range(n)` or `for j in range(t + 1)`
                    if not isinstance(st.target, ast.Name):
                        raise TranspileError("inner attention loop target must be a simple variable", lineno=st.lineno)
                    j_py = st.target.id
                    self._validate_j_range(st.iter, t_var, st.lineno)
                    j_handle = self._fresh_name(j_py)
                    sub_jmap = dict(cur_j_map)
                    sub_jmap[j_py] = j_handle
                    sub_loc = dict(cur_loc)
                    j_appends: list[tuple[str, Any]] = []
                    # Support nested inner loops inside `st.body`!
                    for ist in st.body:
                        if isinstance(ist, ast.For):
                            _walk_t_stmts([ist], sub_jmap, sub_loc)
                        elif isinstance(ist, ast.Assign) and len(ist.targets) == 1 and isinstance(ist.targets[0], ast.Name):
                            nm2 = ist.targets[0].id
                            if isinstance(ist.value, ast.List) and not ist.value.elts:
                                score_lists[nm2] = "list"
                            else:
                                sub_loc[nm2] = self._lower_pos_expr(
                                    ist.value, t_var=t_var, tok_var=tok_var, local_env=sub_loc,
                                    j_map=sub_jmap, attend_pairs=attend_pairs,
                                )
                        elif (
                            isinstance(ist, ast.Expr)
                            and isinstance(ist.value, ast.Call)
                            and isinstance(ist.value.func, ast.Attribute)
                            and ist.value.func.attr == "append"
                            and isinstance(ist.value.func.value, ast.Name)
                            and len(ist.value.args) == 1
                        ):
                            lname = ist.value.func.value.id
                            val_e = self._lower_pos_expr(
                                ist.value.args[0], t_var=t_var, tok_var=tok_var, local_env=sub_loc,
                                j_map=sub_jmap, attend_pairs=attend_pairs,
                            )
                            j_appends.append((lname, val_e))
                        else:
                            raise TranspileError("unsupported statement inside inner attention loop", lineno=ist.lineno)
                    if len(j_appends) == 2:
                        (sc_name, sc_e), (vl_name, vl_e) = j_appends
                        # Unwrap `float(score)` emitted by detranspiler
                        if isinstance(sc_e, list) and len(sc_e) == 2 and sc_e[0] == "real":
                            sc_e = sc_e[1]
                        attend_pairs[(sc_name, vl_name)] = (j_handle, sc_e, vl_e)
                    else:
                        raise TranspileError("inner attention loop must append (scores, vals)", lineno=st.lineno)
                elif (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                    and st.value.func.attr == "append"
                    and isinstance(st.value.func.value, ast.Name)
                    and len(st.value.args) == 1
                ):
                    out_nm = st.value.func.value.id
                    if out_nm in appended:
                        raise TranspileError(f"multiple `.append()` calls to `{out_nm}` in one iteration", lineno=st.lineno)
                    appended[out_nm] = self._lower_pos_expr(
                        st.value.args[0], t_var=t_var, tok_var=tok_var, local_env=cur_loc,
                        j_map=cur_j_map, attend_pairs=attend_pairs,
                    )
                else:
                    raise TranspileError(f"unsupported statement `{type(st).__name__}` in attention loop", lineno=st.lineno)

        _walk_t_stmts(loop.body, {}, local_env)
        for out_nm, expr in appended.items():
            self.streams[out_nm] = self._emit_define(out_nm, expr)
        return True

    def _validate_j_range(self, iter_node: ast.AST, t_var: str, lineno: int) -> None:
        if isinstance(iter_node, ast.Call) and _call_name(iter_node.func) == "range" and len(iter_node.args) == 1:
            arg = iter_node.args[0]
            if self._is_len_expr(arg):
                return
            if (
                isinstance(arg, ast.BinOp)
                and isinstance(arg.op, ast.Add)
                and isinstance(arg.left, ast.Name)
                and arg.left.id == t_var
                and isinstance(arg.right, ast.Constant)
                and arg.right.value == 1
            ):
                return
        raise TranspileError("attention loop must iterate over `range(n)` or `range(t + 1)`", lineno=lineno)

    # --- Causal streaming loop lowering (`for tok in tokens:` / `for t, tok in enumerate(tokens):`) ---

    def _lower_streaming_loop(self, loop: ast.For, *, t_var: str | None, tok_var: str | None) -> None:
        # Loop-carried state variables initialized prior to this loop.
        # Empty `{}` inits that are updated via reassignment (e.g. sparse vector `ema`/`scan~`)
        # rather than subscript/get/clear are carried vector states initialized to zero vec!
        dict_ops_used: set[str] = set()
        for sub in ast.walk(loop):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                dict_ops_used.add(sub.value.id)
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in ("get", "clear", "pop", "items")
                and isinstance(sub.func.value, ast.Name)
            ):
                dict_ops_used.add(sub.func.value.id)

        # Only carry pre-initialized scalars/dicts that are actually referenced inside THIS loop!
        loop_names = {sub.id for sub in ast.walk(loop) if isinstance(sub, ast.Name)}
        carried_scalars = {nm for nm in self.scalar_inits if nm in loop_names}
        carried_dicts: set[str] = set()
        for nm in list(self.dict_inits):
            if nm not in loop_names:
                continue
            if nm in dict_ops_used:
                carried_dicts.add(nm)
            else:
                carried_scalars.add(nm)
                self.scalar_inits[nm] = ["vec-of", ["_c", "out"], 0.0]

        # Initialize symbolic env: carried scalars map to `_Prev(name)`
        env: dict[str, Any] = {nm: _Prev(nm) for nm in carried_scalars}
        if tok_var is not None:
            env[tok_var] = self.in_sym
        if t_var is not None:
            env[t_var] = self._cur_pos()
        # Any already-defined streams can be indexed by `[t]` or `[t - k]`
        dict_states: dict[str, _DictState] = {nm: _DictState(name=nm) for nm in carried_dicts}
        score_accs: dict[str, _ScoreAcc] = {}
        appended_lists: dict[str, Any] = {}
        hist_lists: dict[str, Any] = {}  # history lists appended before read
        # Track dict snapshot lists (e.g. `past_mem.append(dict(_mem_1))` in array-SSA detranspiled code)
        dict_snapshot_lists: dict[str, str] = {}  # list_name -> dict_name

        # Detect which pre-initialized lists are `outputs` vs `hist` vs `dict_snapshot`
        def _exec_block(
            stmts: list[ast.stmt],
            cur_env: dict[str, Any],
            cur_scores: dict[str, _ScoreAcc],
            path_cond: Any,
            in_branch: bool,
        ) -> tuple[dict[str, Any], dict[str, _ScoreAcc]]:
            env_c = dict(cur_env)
            sc_c = {k: v.copy() for k, v in cur_scores.items()}

            for st in stmts:
                # 1. `if` / `elif` / `else`
                if isinstance(st, ast.If):
                    # Special-case: detranspiled dict decay guard `if _dec == 0: d.clear() elif _dec != 1: d = {...}`
                    if self._try_handle_dict_decay_if(st, env_c, dict_states, t_var, tok_var):
                        continue
                    # Special-case: `if _v is None: d.pop(k, None) else: d[k] = _v`
                    if self._try_handle_dict_pop_or_set_if(st, env_c, dict_states, path_cond, t_var, tok_var):
                        continue
                    # Special-case: `if cond: for tgt in targets: logits[tgt] = ...`
                    cond_e = self._lower_stream_expr(st.test, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                    # Check if guard is `x is not None` or `all(_e is not None for _e in k)` (redundant for scan-dict!)
                    t_cond = _conjoin([path_cond, cond_e])
                    f_cond = _conjoin([path_cond, _negate_bool(cond_e)])

                    env_t, sc_t = _exec_block(st.body, env_c, sc_c, t_cond, True)
                    env_f, sc_f = _exec_block(st.orelse, env_c, sc_c, f_cond, True)

                    # Merge SSA scalars
                    all_keys = set(env_t.keys()) | set(env_f.keys())
                    merged: dict[str, Any] = {}
                    for k in all_keys:
                        vt = env_t.get(k, env_c.get(k, "'none"))
                        vf = env_f.get(k, env_c.get(k, "'none"))
                        if vt == vf:
                            merged[k] = vt
                        else:
                            merged[k] = ["if", cond_e, vt, vf]
                    env_c = merged

                    # Merge score accumulators
                    for sk in set(sc_t.keys()) | set(sc_f.keys()):
                        base_s = sc_c.get(sk)
                        at, af = sc_t.get(sk), sc_f.get(sk)
                        if base_s is not None and at is not None and af is not None:
                            n0 = len(base_s.terms)
                            new_t = at.terms[n0:]
                            new_f = af.terms[n0:]
                            out_acc = base_s.copy()
                            for nt in new_t:
                                out_acc.terms.append(self._guard_score_term(cond_e, nt))
                            for nf in new_f:
                                out_acc.terms.append(self._guard_score_term(_negate_bool(cond_e), nf))
                            if at.scale != af.scale:
                                out_acc.scale = ["if", cond_e, at.scale or 1, af.scale or 1]
                            sc_c[sk] = out_acc
                        elif at is not None:
                            sc_c[sk] = at
                        elif af is not None:
                            sc_c[sk] = af
                    continue

                # 2. `match` / `case` (Python 3.10+)
                if isinstance(st, ast.Match):
                    subj_e = self._lower_stream_expr(st.subject, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                    branch_envs: list[tuple[Any, dict[str, Any]]] = []
                    has_else = False
                    for mc in st.cases:
                        pat = mc.pattern
                        if isinstance(pat, ast.MatchAs) and pat.name is None and pat.pattern is None:
                            pat_sh: Any = "else"
                            has_else = True
                        else:
                            pat_sh = self._lower_match_pattern(pat, mc.body[0].lineno if mc.body else st.lineno)
                        b_env, _ = _exec_block(mc.body, env_c, sc_c, path_cond, True)
                        branch_envs.append((pat_sh, b_env))
                    if not has_else:
                        branch_envs.append(("else", env_c))
                    all_keys = set(env_c.keys())
                    for _, be in branch_envs:
                        all_keys.update(be.keys())
                    for k in all_keys:
                        vals = [be.get(k, env_c.get(k, "'none")) for _, be in branch_envs]
                        if all(v == vals[0] for v in vals):
                            env_c[k] = vals[0]
                        else:
                            env_c[k] = ["case", subj_e, *([p, v] for (p, _), v in zip(branch_envs, vals))]
                    continue

                # 3. Inner `for tgt in CONST_TARGETS:` updating a score dict (`logits[tgt] = ...`)
                if isinstance(st, ast.For):
                    if self._try_handle_score_for(st, env_c, dict_states, sc_c, hist_lists, t_var, tok_var):
                        continue
                    raise TranspileError("unsupported nested `for` loop inside streaming loop", lineno=st.lineno)

                # 4. Assignment (`x = ...`, `mem[k] = v`, `logits = {}`)
                if isinstance(st, ast.Assign):
                    if len(st.targets) != 1:
                        raise TranspileError("chained assignment targets are unsupported", lineno=st.lineno)
                    tgt = st.targets[0]
                    if isinstance(tgt, ast.Name):
                        nm = tgt.id
                        # Local score dict `logits = {}`
                        if isinstance(st.value, ast.Dict) and not st.value.keys:
                            if nm not in dict_states:
                                sc_c[nm] = _ScoreAcc()
                                continue
                        # Dict comprehension scaling a score dict: `logits = {k: v * s for k, v in logits.items()}`
                        if self._try_handle_score_dictcomp(nm, st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var):
                            continue
                        val_e = self._lower_stream_expr(st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                        env_c[nm] = val_e
                        continue
                    if isinstance(tgt, ast.Subscript):
                        self._handle_subscript_assign(tgt, st.value, env_c, dict_states, sc_c, hist_lists, path_cond, t_var, tok_var, st.lineno)
                        continue
                    raise TranspileError("unsupported assignment target in streaming loop", lineno=st.lineno)

                # 5. Annotated assignment
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    nm = st.target.id
                    if isinstance(st.value, ast.Dict) and not st.value.keys and nm not in dict_states:
                        sc_c[nm] = _ScoreAcc()
                        continue
                    env_c[nm] = self._lower_stream_expr(st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                    continue

                # 6. Augmented assignment (`s += v`, `p ^= cond`, `mem[k] += v`)
                if isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        nm = st.target.id
                        cur_v = env_c.get(nm)
                        if cur_v is None:
                            raise TranspileError(f"augmented assignment to unbound `{nm}`", lineno=st.lineno)
                        rhs = self._lower_stream_expr(st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                        env_c[nm] = self._apply_binop(st.op, cur_v, rhs, st.lineno)
                        continue
                    if isinstance(st.target, ast.Subscript):
                        if isinstance(st.target.value, ast.Name) and st.target.value.id in dict_states:
                            if not isinstance(st.op, ast.Add):
                                raise TranspileError("only `+=` augmented assignment is supported on associative dicts", lineno=st.lineno)
                            ds = dict_states[st.target.value.id]
                            k_e = self._lower_stream_expr(st.target.slice, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                            v_e = self._lower_stream_expr(st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                            ds.writes.append(_DictWrite(cond=path_cond, key=k_e, val=v_e, mode="add", lineno=st.lineno))
                            ds.has_written_so_far = True
                            continue
                        if isinstance(st.target.value, ast.Name) and st.target.value.id in sc_c:
                            if not isinstance(st.op, (ast.Add, ast.Sub)):
                                raise TranspileError("only `+=`/`-=` supported on score dicts", lineno=st.lineno)
                            k_e = self._lower_stream_expr(st.target.slice, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                            v_e = self._lower_stream_expr(st.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                            if isinstance(st.op, ast.Sub):
                                v_e = ["-", v_e]
                            sc_c[st.target.value.id].terms.append(self._make_score_term(k_e, v_e))
                            continue
                        raise TranspileError("nested dict or unsupported subscript augmented assignment", lineno=st.lineno)
                    raise TranspileError("unsupported augmented assignment target", lineno=st.lineno)

                # 7. Expression statement (`outputs.append(...)`, `mem.clear()`, `opaque_hole(...)`)
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    call = st.value
                    # `list.append(x)`
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "append" and isinstance(call.func.value, ast.Name):
                        lname = call.func.value.id
                        if in_branch:
                            raise TranspileError(
                                f"conditional `.append()` to `{lname}` is dynamic list growth and unsupported",
                                lineno=st.lineno,
                            )
                        if len(call.args) != 1:
                            raise TranspileError("`.append()` expects 1 argument", lineno=st.lineno)
                        if lname in appended_lists or lname in dict_snapshot_lists:
                            raise TranspileError(
                                f"multiple `.append()` calls to `{lname}` per step are unsupported",
                                lineno=st.lineno,
                            )
                        # Check for `mem_hist.append(dict(_mem))` snapshot!
                        a0 = call.args[0]
                        if (
                            isinstance(a0, ast.Call)
                            and _call_name(a0.func) == "dict"
                            and len(a0.args) == 1
                            and isinstance(a0.args[0], ast.Name)
                            and a0.args[0].id in dict_states
                        ):
                            dict_snapshot_lists[lname] = a0.args[0].id
                            continue
                        val_e = self._lower_stream_expr(a0, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                        appended_lists[lname] = val_e
                        hist_lists[lname] = val_e
                        continue
                    # `mem.clear()` inside a branch or top-level
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "clear" and isinstance(call.func.value, ast.Name):
                        cname = call.func.value.id
                        if cname in dict_states:
                            ds = dict_states[cname]
                            ds.decay = 0 if path_cond == "#t" else ["if", path_cond, 0, ds.decay]
                            continue
                        raise TranspileError(f"dynamic list `.clear()` on `{cname}` is unsupported", lineno=st.lineno)
                    # Reject `.pop()` on lists (dict `.pop(k, None)` is handled in `_try_handle_dict_pop_or_set_if`)
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "pop":
                        raise TranspileError("dynamic list method `.pop()` is unsupported in bounded circuits", lineno=st.lineno)
                    # Standalone `opaque_hole(...)`
                    if _call_name(call.func) == "opaque_hole":
                        continue
                    raise TranspileError(f"unsupported call statement `{_call_name(call.func)}`", lineno=st.lineno)

                raise TranspileError(f"unsupported statement `{type(st).__name__}` in streaming loop", lineno=st.lineno)

            return env_c, sc_c

        end_env, end_scores = _exec_block(loop.body, env, score_accs, "#t", False)

        # Solve loop-carried scalar/vector recurrences!
        resolved: dict[str, Any] = {}

        # Pass 1: Shift registers (`prev2 = prev1; prev1 = tok`)
        changed = True
        while changed:
            changed = False
            for nm in list(carried_scalars):
                if nm in resolved:
                    continue
                rhs = _replace_prev(end_env.get(nm, _Prev(nm)), resolved)
                if not _contains_prev(rhs):
                    init_v = self.scalar_inits.get(nm)
                    resolved[nm] = _make_prev(rhs, 1, None if init_v == "'none" else init_v)
                    changed = True

        # Pass 2: Solve remaining loop-carried scalar/vec recurrences in topological order
        remaining = [nm for nm in carried_scalars if nm not in resolved]
        # Track resolved post-iteration values (s_t) vs pre-iteration values (s_{t-1}),
        # and raw pre-substitution RHS -> def_name so downstream reads of updated `s` reuse `def_nm` directly!
        post_vals: dict[str, Any] = {}
        post_expr_subs: list[tuple[Any, Any]] = []
        for nm, pre_e in resolved.items():
            post_vals[nm] = _replace_prev(end_env.get(nm, pre_e), resolved)

        progress = True
        while remaining and progress:
            progress = False
            for nm in list(remaining):
                raw_rhs = end_env.get(nm, _Prev(nm))
                rhs = self._sub_post_and_prev(raw_rhs, post_expr_subs, resolved)
                other_prevs = _prev_names(rhs) - {nm}
                if other_prevs:
                    continue
                init_v = self.scalar_inits.get(nm, 0)
                if not _contains_prev(rhs, nm):
                    # Pure per-step assignment (e.g. `result = ...`)
                    post_vals[nm] = rhs
                    resolved[nm] = _make_prev(rhs, 1, None if init_v == "'none" else init_v)
                else:
                    scan_expr = self._solve_recurrence(nm, rhs, init_v, loop.lineno)
                    def_nm = self._emit_define(nm, scan_expr)
                    post_vals[nm] = def_nm
                    post_expr_subs.append((raw_rhs, def_nm))
                    resolved[nm] = _make_prev(def_nm, 1, None if init_v == "'none" else init_v)
                remaining.remove(nm)
                progress = True

        if remaining:
            raise TranspileError(
                f"mutually recursive or non-affine loop state {remaining} cannot lower to scalar scans",
                lineno=loop.lineno,
            )

        # Pass 3: Emit `scan-dict` / `scan-dict~` for each dict state and substitute read placeholders!
        dict_def_map: dict[str, str] = {}
        placeholder_subs: dict[str, Any] = {}
        for dname, ds in dict_states.items():
            if not ds.writes:
                continue
            if len(ds.writes) > 1:
                modes = {w.mode for w in ds.writes}
                if len(modes) > 1:
                    raise TranspileError(f"mixed write modes {modes} on dict `{dname}`", lineno=loop.lineno)
                mode = next(iter(modes))
                w_key: Any = "'none"
                w_val: Any = self._replace_all(ds.writes[-1].val, post_expr_subs, resolved, placeholder_subs)
                for w in reversed(ds.writes):
                    wc = self._replace_all(w.cond, post_expr_subs, resolved, placeholder_subs)
                    wk = self._replace_all(w.key, post_expr_subs, resolved, placeholder_subs)
                    wv = self._replace_all(w.val, post_expr_subs, resolved, placeholder_subs)
                    w_key = wk if wc == "#t" else ["if", wc, wk, w_key]
                    w_val = wv if wc == "#t" else ["if", wc, wv, w_val]
            else:
                w = ds.writes[0]
                mode = w.mode
                wc = self._replace_all(w.cond, post_expr_subs, resolved, placeholder_subs)
                wk = self._replace_all(w.key, post_expr_subs, resolved, placeholder_subs)
                wv = self._replace_all(w.val, post_expr_subs, resolved, placeholder_subs)
                w_key = self._guard_dict_key(wc, wk)
                w_val = wv

            dec_e = self._replace_all(ds.decay, post_expr_subs, resolved, placeholder_subs)
            is_soft = _is_soft_decay(dec_e)
            head = "scan-dict~" if is_soft else "scan-dict"

            has_raw = any(not r.read_before_write for r in ds.reads) or (dname in dict_snapshot_lists.values())
            has_rbw = any(r.read_before_write for r in ds.reads)

            raw_def: str | None = None
            rbw_def: str | None = None
            if has_raw:
                form: list[Any] = [head, dec_e, w_key, w_val]
                if mode != "overwrite":
                    form.append(f"'{mode}")
                raw_def = self._emit_define(dname, form)
                dict_def_map[dname] = raw_def
            if has_rbw:
                form_b: list[Any] = [head, dec_e, _make_prev(w_key, 1), _make_prev(w_val, 1)]
                if mode != "overwrite":
                    form_b.append(f"'{mode}")
                rbw_def = self._emit_define(f"{dname}_prev", form_b)
                if raw_def is None:
                    dict_def_map[dname] = rbw_def

            for rd in ds.reads:
                q_e = self._replace_all(rd.query, post_expr_subs, resolved, placeholder_subs)
                target_d = rbw_def if rd.read_before_write else raw_def
                assert target_d is not None
                if rd.default is not None and mode == "overwrite":
                    d_e = self._replace_all(rd.default, post_expr_subs, resolved, placeholder_subs)
                    placeholder_subs[rd.placeholder] = ["ref", target_d, q_e, d_e]
                else:
                    placeholder_subs[rd.placeholder] = ["ref", target_d, q_e]

        # Transitively resolve cross-dict placeholders (e.g. `d1.get(d2.get(c, 0), 0.0)`) before applying.
        if placeholder_subs:
            for _ in range(len(placeholder_subs)):
                changed = False
                for ph_k, ph_v in list(placeholder_subs.items()):
                    nv = _replace_ident(ph_v, placeholder_subs)
                    if nv != ph_v:
                        placeholder_subs[ph_k] = nv
                        changed = True
                if not changed:
                    break
            for d in self.defines:
                d[2] = _replace_ident(d[2], placeholder_subs)
        self._toposort_defines()

        # Clear consumed loop-local state inits so subsequent loops in the same function start clean
        for nm in carried_scalars:
            self.scalar_inits.pop(nm, None)
        for nm in carried_dicts:
            self.dict_inits.discard(nm)
        for nm in list(self.dict_inits):
            if nm in carried_scalars:
                self.dict_inits.discard(nm)

        # Register dict snapshot lists (`mem_hist`) in `self.streams`
        for lname, dname in dict_snapshot_lists.items():
            if dname in dict_def_map:
                self.streams[lname] = dict_def_map[dname]

        # Register appended output streams & carried scalar post-values in `self.streams`
        for lname, expr in appended_lists.items():
            final_e = self._replace_all(expr, post_expr_subs, resolved, placeholder_subs)
            self.streams[lname] = self._emit_define(lname, final_e)
        for nm, pval in post_vals.items():
            final_e = self._replace_all(pval, post_expr_subs, resolved, placeholder_subs)
            self.streams[nm] = final_e

    def _sub_post_and_prev(
        self,
        expr: Any,
        post_expr_subs: list[tuple[Any, Any]],
        resolved: dict[str, Any],
    ) -> Any:
        def _walk(e: Any) -> Any:
            for pat, rep in post_expr_subs:
                if e == pat:
                    return rep
            if isinstance(e, list):
                return [_walk(x) for x in e]
            return e

        return _replace_prev(_walk(expr), resolved)

    def _replace_all(
        self,
        expr: Any,
        post_expr_subs: list[tuple[Any, Any]],
        resolved: dict[str, Any],
        placeholder_subs: dict[str, Any],
    ) -> Any:
        out = self._sub_post_and_prev(expr, post_expr_subs, resolved)
        if placeholder_subs:
            out = _replace_ident(out, placeholder_subs)
        return out

    def _toposort_defines(self) -> None:
        """Order `self.defines` so every binding appears after all bindings it references."""
        by_name = {d[1]: d for d in self.defines}
        order: list[list[Any]] = []
        visited: set[str] = set()
        visiting: set[str] = set()

        def _visit(nm: str) -> None:
            if nm in visited or nm in visiting:
                return
            visiting.add(nm)
            d = by_name[nm]
            refs: set[str] = set()
            shrdlu_opt._collect_free_refs(d[2], refs, include_holes=True)
            for r in sorted(refs):
                if r in by_name and r != nm:
                    _visit(r)
            visiting.remove(nm)
            visited.add(nm)
            order.append(d)

        for d in self.defines:
            _visit(d[1])
        self.defines = order

    def _solve_recurrence(self, name: str, rhs: Any, init_v: Any, lineno: int) -> Any:
        """Lower a loop-carried recurrence `s_t = F(s_{t-1})` into a shrdlu v4 `scan*` / macro."""
        prev_tok = _Prev(name)

        # 1. Group scan: s3_mul / d4_mul / (s + e) % p
        if isinstance(rhs, list) and len(rhs) == 3:
            if rhs[0] == "_s3_mul" and rhs[1] == prev_tok and not _contains_prev(rhs[2], name):
                return ["scan-group", "s3-mul", rhs[2]] if init_v == 0 else ["scan-group", "s3-mul", rhs[2], init_v]
            if rhs[0] == "_d4_mul" and rhs[1] == prev_tok and not _contains_prev(rhs[2], name):
                return ["scan-group", "d4-mul", rhs[2]] if init_v == 0 else ["scan-group", "d4-mul", rhs[2], init_v]
            if rhs[0] == "%" and isinstance(rhs[1], list) and len(rhs[1]) == 3 and rhs[1][0] == "+":
                a, b = rhs[1][1], rhs[1][2]
                if a == prev_tok and not _contains_prev(b, name):
                    return ["scan-group", ["mod+", rhs[2]], b] if init_v == 0 else ["scan-group", ["mod+", rhs[2]], b, init_v]
                if b == prev_tok and not _contains_prev(a, name):
                    return ["scan-group", ["mod+", rhs[2]], a] if init_v == 0 else ["scan-group", ["mod+", rhs[2]], a, init_v]

        # 2. Parity toggle: `(if cond (not _Prev(s)) _Prev(s))` or `(<> _Prev(s) cond)`
        if isinstance(rhs, list) and len(rhs) == 4 and rhs[0] == "if" and not _contains_prev(rhs[1], name):
            cond, t_br, f_br = rhs[1], rhs[2], rhs[3]
            if t_br == ["not", prev_tok] and f_br == prev_tok:
                res: Any = ["prefix-parity", cond]
                return ["not", res] if init_v == "#t" else res
            if f_br == ["not", prev_tok] and t_br == prev_tok:
                res = ["prefix-parity", _negate_bool(cond)]
                return ["not", res] if init_v == "#t" else res
            # 3. Prefix-any: `(if cond #t _Prev(s))`
            if t_br == "#t" and f_br == prev_tok and init_v == "#f":
                return ["prefix-any?", cond]
            if f_br == "#t" and t_br == prev_tok and init_v == "#f":
                return ["prefix-any?", _negate_bool(cond)]
            # 4. Conditional latch: `(if write val _Prev(s))`
            if f_br == prev_tok and not _contains_prev(t_br, name):
                return ["latch", cond, t_br] if init_v == "'none" else ["latch", cond, t_br, init_v]
            if t_br == prev_tok and not _contains_prev(f_br, name):
                return ["latch", _negate_bool(cond), f_br] if init_v == "'none" else ["latch", _negate_bool(cond), f_br, init_v]
            # 5. Resetting counter `since`: `(if rst 0 (+ _Prev(s) 1))`
            if init_v == 0:
                if t_br == 0 and (f_br == ["+", prev_tok, 1] or f_br == ["+", 1, prev_tok]):
                    return ["since", cond]
                if f_br == 0 and (t_br == ["+", prev_tok, 1] or t_br == ["+", 1, prev_tok]):
                    return ["since", _negate_bool(cond)]

        # Also handle `s = s or cond` and `s = s ^ cond`
        if isinstance(rhs, list) and len(rhs) == 3:
            if rhs[0] == "or" and init_v == "#f":
                if rhs[1] == prev_tok and not _contains_prev(rhs[2], name):
                    return ["prefix-any?", rhs[2]]
                if rhs[2] == prev_tok and not _contains_prev(rhs[1], name):
                    return ["prefix-any?", rhs[1]]
            if rhs[0] == "<>":
                if rhs[1] == prev_tok and not _contains_prev(rhs[2], name):
                    res = ["prefix-parity", rhs[2]]
                    return ["not", res] if init_v == "#t" else res
                if rhs[2] == prev_tok and not _contains_prev(rhs[1], name):
                    res = ["prefix-parity", rhs[1]]
                    return ["not", res] if init_v == "#t" else res

        # 6. Linear affine recurrence `s = decay * _Prev(s) + addend`
        aff = _extract_affine(rhs, name)
        if aff is not None:
            decay, addend = aff
            is_zero_init = _is_zero_literal(init_v)
            if decay == 1 and is_zero_init:
                # Recognize `prefix-count` vs `prefix-sum`
                if isinstance(addend, list) and len(addend) == 4 and addend[0] == "if" and addend[2] == 1 and addend[3] == 0:
                    return ["prefix-count", addend[1]]
                return ["prefix-sum", addend]
            if _is_soft_decay(decay):
                return ["scan~", decay, addend] if is_zero_init else ["scan~", decay, addend, init_v]
            return ["scan", decay, addend] if is_zero_init else ["scan", decay, addend, init_v]

        raise TranspileError(
            f"loop recurrence on `{name}` is nonlinear and cannot lower to `scan`/`scan~`/`latch`/`scan-group`",
            lineno=lineno,
        )

    # --- Helpers for streaming dict & score patterns ---------------------------------------------

    def _try_handle_dict_decay_if(
        self,
        st: ast.If,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        t_var: str | None,
        tok_var: str | None,
    ) -> bool:
        """Recognize `if dec == 0: d.clear() elif dec != 1: d = {k: v * dec for ...}` emitted by detranspiler."""
        if not (
            len(st.body) == 1
            and isinstance(st.body[0], ast.Expr)
            and isinstance(st.body[0].value, ast.Call)
            and isinstance(st.body[0].value.func, ast.Attribute)
            and st.body[0].value.func.attr == "clear"
            and isinstance(st.body[0].value.func.value, ast.Name)
            and st.body[0].value.func.value.id in dict_states
        ):
            return False
        dname = st.body[0].value.func.value.id
        if (
            isinstance(st.test, ast.Compare)
            and len(st.test.ops) == 1
            and isinstance(st.test.ops[0], ast.Eq)
            and isinstance(st.test.comparators[0], ast.Constant)
            and st.test.comparators[0].value == 0
        ):
            dec_e = self._lower_stream_expr(st.test.left, env_c, dict_states, {}, {}, t_var, tok_var)
            dict_states[dname].decay = dec_e
            return True
        return False

    def _try_handle_dict_pop_or_set_if(
        self,
        st: ast.If,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        path_cond: Any,
        t_var: str | None,
        tok_var: str | None,
    ) -> bool:
        """Recognize `if _v is None: mem.pop(_k, None) else: mem[_k] = _v` emitted by detranspiler."""
        if (
            len(st.body) == 1
            and len(st.orelse) == 1
            and isinstance(st.body[0], ast.Expr)
            and isinstance(st.body[0].value, ast.Call)
            and isinstance(st.body[0].value.func, ast.Attribute)
            and st.body[0].value.func.attr == "pop"
            and isinstance(st.body[0].value.func.value, ast.Name)
            and st.body[0].value.func.value.id in dict_states
            and isinstance(st.orelse[0], ast.Assign)
            and len(st.orelse[0].targets) == 1
            and isinstance(st.orelse[0].targets[0], ast.Subscript)
            and isinstance(st.orelse[0].targets[0].value, ast.Name)
            and st.orelse[0].targets[0].value.id == st.body[0].value.func.value.id
        ):
            dname = st.body[0].value.func.value.id
            ds = dict_states[dname]
            k_e = self._lower_stream_expr(st.orelse[0].targets[0].slice, env_c, dict_states, {}, {}, t_var, tok_var)
            v_e = self._lower_stream_expr(st.orelse[0].value, env_c, dict_states, {}, {}, t_var, tok_var)
            ds.writes.append(_DictWrite(cond=self._strip_none_guard(path_cond, k_e), key=k_e, val=v_e, mode="overwrite", lineno=st.lineno))
            ds.has_written_so_far = True
            return True
        return False

    def _guard_dict_key(self, cond: Any, key_e: Any) -> Any:
        """Guard a `scan-dict` key with `cond`, preserving `vec` type when `key_e` is a composite `vec`."""
        cond = self._strip_none_guard(cond, key_e)
        if cond == "#t":
            return key_e
        if isinstance(key_e, list) and key_e[:1] == ["vec"] and len(key_e) >= 2:
            # Strip conjuncts already implied by `vec` element `'none`-skipping!
            for elem in key_e[1:]:
                cond = self._strip_none_guard(cond, elem)
            if cond == "#t":
                return key_e
            return ["vec", ["if", cond, key_e[1], "'none"], *key_e[2:]]
        return ["if", cond, key_e, "'none"]

    def _strip_none_guard(self, cond: Any, key_e: Any) -> Any:
        """Strip redundant `(<> key 'none)` / `(and (vec ...))` non-None guard already enforced by `scan-dict`."""
        if cond == ["<>", key_e, "'none"] or cond == ["<>", "'none", key_e]:
            return "#t"
        if cond == ["not", ["=", key_e, "'none"]] or cond == ["not", ["=", "'none", key_e]]:
            return "#t"
        if isinstance(cond, list) and len(cond) == 2 and cond[0] == "and" and isinstance(cond[1], list) and cond[1][:1] == ["vec-of"]:
            return "#t"
        if isinstance(cond, list) and len(cond) == 3 and cond[0] == "and":
            a = self._strip_none_guard(cond[1], key_e)
            b = self._strip_none_guard(cond[2], key_e)
            if a == "#t":
                return b
            if b == "#t":
                return a
            return ["and", a, b]
        return cond

    def _handle_subscript_assign(
        self,
        tgt: ast.Subscript,
        value: ast.AST,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        path_cond: Any,
        t_var: str | None,
        tok_var: str | None,
        lineno: int,
    ) -> None:
        # Reject nested dict writes `mem[k][j] = v` or `mem[k] = {}`
        if isinstance(tgt.value, ast.Subscript):
            raise TranspileError("nested dicts (`d[k1][k2] = v`) are unsupported in bounded circuits", lineno=lineno)
        if not isinstance(tgt.value, ast.Name):
            raise TranspileError("unsupported subscript assignment target", lineno=lineno)
        dname = tgt.value.id
        if isinstance(value, ast.Dict):
            raise TranspileError("nested dicts (`d[k] = {}`) are unsupported in bounded circuits", lineno=lineno)

        # Case 1: Associative dict (`scan-dict`)
        if dname in dict_states:
            ds = dict_states[dname]
            k_e = self._lower_stream_expr(tgt.slice, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            # Detect `'add` or `'flip` update patterns on `value`!
            mode, v_e = self._classify_dict_write_rhs(dname, tgt.slice, value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            clean_c = self._strip_none_guard(path_cond, k_e)
            ds.writes.append(_DictWrite(cond=clean_c, key=k_e, val=v_e, mode=mode, lineno=lineno))
            ds.has_written_so_far = True
            return

        # Case 2: Score vector dict (`logits[tgt] = logits.get(tgt, 0.0) + w`)
        if dname in sc_c:
            k_e = self._lower_stream_expr(tgt.slice, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            delta = self._extract_score_delta(dname, value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            if delta is None:
                raise TranspileError(f"unsupported score-dict update on `{dname}`", lineno=lineno)
            sc_c[dname].terms.append(self._make_score_term(k_e, delta))
            return

        raise TranspileError(f"subscript assignment to unknown container `{dname}`", lineno=lineno)

    def _classify_dict_write_rhs(
        self,
        dname: str,
        key_node: ast.AST,
        val_node: ast.AST,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        t_var: str | None,
        tok_var: str | None,
    ) -> tuple[str, Any]:
        """Detect `'add` (`d[k] + v if k in d else v`) and `'flip` (`2*v - d[k] if k in d else 2*v`) patterns."""
        # Pattern A: detranspiled `IfExp`: `... if k in d else ...`
        if (
            isinstance(val_node, ast.IfExp)
            and isinstance(val_node.test, ast.Compare)
            and len(val_node.test.ops) == 1
            and isinstance(val_node.test.ops[0], ast.In)
            and isinstance(val_node.test.comparators[0], ast.Name)
            and val_node.test.comparators[0].id == dname
        ):
            # Flip: `2.0 * v - d[k] if k in d else 2.0 * v` or `_vsub(_vmul(v, 2.0), d[k])`
            if self._is_dict_sub_flip(val_node.body, dname):
                v_node = self._extract_flip_val_node(val_node.orelse)
                if v_node is not None:
                    return "flip", self._lower_stream_expr(v_node, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            # Add: `d[k] + v if k in d else v` or `_vadd(d[k], v) if k in d else v`
            return "add", self._lower_stream_expr(val_node.orelse, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)

        # Pattern B: `d.get(k, 0) + v` -> `'add`
        if isinstance(val_node, ast.BinOp) and isinstance(val_node.op, ast.Add):
            if self._is_dict_get_call(val_node.left, dname):
                return "add", self._lower_stream_expr(val_node.right, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            if self._is_dict_get_call(val_node.right, dname):
                return "add", self._lower_stream_expr(val_node.left, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)

        # Pattern C: `2 * v - d.get(k, 0.0)` -> `'flip`
        if isinstance(val_node, ast.BinOp) and isinstance(val_node.op, ast.Sub) and self._is_dict_get_call(val_node.right, dname):
            v_node = self._extract_flip_val_node(val_node.left)
            if v_node is not None:
                return "flip", self._lower_stream_expr(v_node, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)

        return "overwrite", self._lower_stream_expr(val_node, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)

    def _is_dict_get_call(self, node: ast.AST, dname: str) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == dname
        )

    def _is_dict_sub_flip(self, node: ast.AST, dname: str) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            return isinstance(node.right, ast.Subscript) and isinstance(node.right.value, ast.Name) and node.right.value.id == dname
        if isinstance(node, ast.Call) and _call_name(node.func) == "_vsub" and len(node.args) == 2:
            r = node.args[1]
            return isinstance(r, ast.Subscript) and isinstance(r.value, ast.Name) and r.value.id == dname
        return False

    def _extract_flip_val_node(self, node: ast.AST) -> ast.AST | None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.Constant) and node.left.value in (2, 2.0):
                return node.right
            if isinstance(node.right, ast.Constant) and node.right.value in (2, 2.0):
                return node.left
        if isinstance(node, ast.Call) and _call_name(node.func) == "_vmul" and len(node.args) == 2:
            if isinstance(node.args[1], ast.Constant) and node.args[1].value in (2, 2.0):
                return node.args[0]
            if isinstance(node.args[0], ast.Constant) and node.args[0].value in (2, 2.0):
                return node.args[1]
        return None

    def _extract_score_delta(
        self,
        dname: str,
        value: ast.AST,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        t_var: str | None,
        tok_var: str | None,
    ) -> Any | None:
        if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub)):
            if self._is_dict_get_call(value.left, dname):
                rhs = self._lower_stream_expr(value.right, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                return ["-", rhs] if isinstance(value.op, ast.Sub) else rhs
            if isinstance(value.op, ast.Add) and self._is_dict_get_call(value.right, dname):
                return self._lower_stream_expr(value.left, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
        return None

    def _make_score_term(self, key_e: Any, delta_e: Any) -> Any:
        # Constant key -> `(vote #t (vec key) delta)`; dynamic stream key -> `(* (one-hot key) delta)`
        if _is_const_num(key_e) or asm.is_str_lit(key_e):
            return ["vote", "#t", ["vec", key_e], delta_e]
        if delta_e == 1 or delta_e == 1.0:
            return ["one-hot", key_e]
        return ["*", ["one-hot", key_e], delta_e]

    def _guard_score_term(self, cond_e: Any, term: Any) -> Any:
        if cond_e == "#t":
            return term
        if isinstance(term, list) and term[:1] == ["vote"] and len(term) in (3, 4):
            w = term[3] if len(term) == 4 else 1.0
            c_new = cond_e if term[1] == "#t" else ["and", cond_e, term[1]]
            return ["vote", c_new, term[2], w]
        # Dynamic `(one-hot k)` term: `(* (one-hot k) (if cond w 0.0))`
        if isinstance(term, list) and term[:1] == ["one-hot"]:
            return ["*", term, ["if", cond_e, 1.0, 0.0]]
        if isinstance(term, list) and len(term) == 3 and term[0] == "*" and isinstance(term[1], list) and term[1][:1] == ["one-hot"]:
            return ["*", term[1], ["if", cond_e, term[2], 0.0]]
        return ["*", term, ["if", cond_e, 1.0, 0.0]]

    def _try_handle_score_for(
        self,
        st: ast.For,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        t_var: str | None,
        tok_var: str | None,
    ) -> bool:
        """Recognize `for tgt in TARGETS: logits[tgt] = logits.get(tgt, 0.0) + w`."""
        if not (isinstance(st.target, ast.Name) and len(st.body) == 1):
            return False
        tgt_var = st.target.id
        try:
            targets_c = _eval_const(st.iter, self.consts)
        except _NotConst:
            return False
        if not isinstance(targets_c, (list, tuple, set, frozenset)):
            return False
        tvec = self._py_const_to_shrdlu(list(targets_c), st.lineno)
        b0 = st.body[0]
        if (
            isinstance(b0, ast.Assign)
            and len(b0.targets) == 1
            and isinstance(b0.targets[0], ast.Subscript)
            and isinstance(b0.targets[0].value, ast.Name)
            and b0.targets[0].value.id in sc_c
            and isinstance(b0.targets[0].slice, ast.Name)
            and b0.targets[0].slice.id == tgt_var
        ):
            dname = b0.targets[0].value.id
            delta = self._extract_score_delta(dname, b0.value, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
            if delta is not None:
                sc_c[dname].terms.append(["vote", "#t", tvec, delta])
                return True
        return False

    def _try_handle_score_dictcomp(
        self,
        nm: str,
        value: ast.AST,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        t_var: str | None,
        tok_var: str | None,
    ) -> bool:
        """Recognize `logits = {k: v * scale for k, v in logits.items()}` or `v / temp`."""
        if not (isinstance(value, ast.DictComp) and len(value.generators) == 1):
            return False
        gen = value.generators[0]
        if not (
            isinstance(gen.target, ast.Tuple)
            and len(gen.target.elts) == 2
            and isinstance(gen.target.elts[1], ast.Name)
            and isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
            and isinstance(gen.iter.func.value, ast.Name)
            and gen.iter.func.value.id in sc_c
        ):
            return False
        src_d = gen.iter.func.value.id
        v_var = gen.target.elts[1].id
        if isinstance(value.value, ast.BinOp) and isinstance(value.value.op, (ast.Mult, ast.Div)):
            if isinstance(value.value.left, ast.Name) and value.value.left.id == v_var:
                fac = self._lower_stream_expr(value.value.right, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)
                acc = sc_c[src_d].copy()
                if isinstance(value.value.op, ast.Div):
                    fac = ["/", 1.0, fac]
                acc.scale = fac if acc.scale is None else ["*", acc.scale, fac]
                sc_c[nm] = acc
                return True
        return False

    def _lower_match_pattern(self, pat: ast.pattern, lineno: int) -> Any:
        if isinstance(pat, ast.MatchValue):
            try:
                return self._py_const_to_shrdlu(_eval_const(pat.value, self.consts), lineno)
            except _NotConst:
                raise TranspileError("`case` pattern must be a compile-time constant literal", lineno=lineno)
        if isinstance(pat, ast.MatchSingleton):
            return self._py_const_to_shrdlu(pat.value, lineno)
        if isinstance(pat, ast.MatchOr):
            lits = [self._lower_match_pattern(p, lineno) for p in pat.patterns]
            return ["vec", *lits]
        raise TranspileError(f"unsupported `match`/`case` pattern `{type(pat).__name__}`", lineno=lineno)

    # --- Expression lowerers (streaming mode & position-indexed array mode) ----------------------

    def _lower_stream_expr(
        self,
        node: ast.AST,
        env_c: dict[str, Any],
        dict_states: dict[str, _DictState],
        sc_c: dict[str, _ScoreAcc],
        hist_lists: dict[str, Any],
        t_var: str | None,
        tok_var: str | None,
    ) -> Any:
        def _rec(sub: ast.AST) -> Any:
            return self._lower_stream_expr(sub, env_c, dict_states, sc_c, hist_lists, t_var, tok_var)

        # Constants & names
        if isinstance(node, ast.Constant):
            return self._py_const_to_shrdlu(node.value, node.lineno)
        if isinstance(node, ast.Name):
            if node.id in sc_c:
                return sc_c[node.id].to_expr()
            if node.id in env_c:
                return copy.deepcopy(env_c[node.id])
            if t_var is not None and node.id == t_var:
                return self._cur_pos()
            if tok_var is not None and node.id == tok_var:
                return self.in_sym
            if node.id in self.len_aliases:
                return "n"
            if node.id == "out":
                return "out"
            if node.id in self.label_var_map:
                return self.label_var_map[node.id]
            if node.id in self.consts:
                return self._py_const_to_shrdlu(self.consts[node.id], node.lineno)
            if node.id in self.streams:
                return self.streams[node.id]
            raise TranspileError(f"unbound variable `{node.id}`", lineno=node.lineno)

        # `mem.get(q, default)` on an associative dict!
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in dict_states
        ):
            ds = dict_states[node.func.value.id]
            if len(node.args) not in (1, 2):
                raise TranspileError("`dict.get` expects 1 or 2 arguments", lineno=node.lineno)
            q_e = _rec(node.args[0])
            def_e = _rec(node.args[1]) if len(node.args) == 2 else None
            ph = self._fresh_name(f"_dread_{ds.name}")
            ds.reads.append(_DictRead(
                placeholder=ph,
                query=q_e,
                default=def_e,
                read_before_write=not ds.has_written_so_far,
                lineno=node.lineno,
            ))
            return ph

        # `mem_hist[t].get(q, default)` on an already-defined dict stream from an earlier loop!
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in self.streams
        ):
            d_stream = self.streams[node.func.value.value.id]
            q_e = _rec(node.args[0])
            if len(node.args) == 2 and not (isinstance(node.args[1], ast.Dict) and not node.args[1].keys):
                return ["ref", d_stream, q_e, _rec(node.args[1])]
            return ["ref", d_stream, q_e]

        # `stream[t]` or `stream[t - k]` reading an already-defined stream inside a streaming loop!
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.streams
        ):
            src = self.streams[node.value.id]
            if t_var is not None and isinstance(node.slice, ast.Name) and node.slice.id == t_var:
                return src
            lag = self._match_t_minus_k(node.slice, t_var)
            if lag is not None:
                return _make_prev(src, lag)

        # Guarded dict read emitted by detranspiler: `mem.get(q, d) if q is not None else d` or `mem.get(tuple(q), d) if all(...) else d`
        if isinstance(node, ast.IfExp):
            # Guarded `prev`: `tokens[t - k] if t >= k else pad` or `hist[t - k] if t >= k else pad`
            prev_e = self._try_lower_lag_ifexp(node, t_var, _rec, hist_lists=hist_lists)
            if prev_e is not None:
                return prev_e
            # Guarded nullable arithmetic `(None if (a is None or b is None) else (a op b))` -> just `a op b` (shrdlu propagates `'none`!)
            unwrapped = self._try_unwrap_none_guard_ifexp(node, _rec)
            if unwrapped is not None:
                return unwrapped
            # Guarded `one-hot`: `{tok: 1.0} if tok is not None else {}`
            if isinstance(node.body, ast.Dict) and len(node.body.keys) == 1 and isinstance(node.orelse, ast.Dict) and not node.orelse.keys:
                k0 = node.body.keys[0]
                v0 = node.body.values[0]
                if k0 is not None and isinstance(v0, ast.Constant) and v0.value in (1, 1.0):
                    return ["one-hot", _rec(k0)]
            # Guarded `vote`: `{k: float(w) for k in targets} if cond else {}`
            vote_e = self._try_lower_vote_ifexp(node, _rec)
            if vote_e is not None:
                return vote_e

        # `tokens[t - k : t + 1] == pat` inside `t >= k - 1 and ...` -> `(ngram? pat in)`
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            ng = self._try_lower_ngram_and(node, t_var, _rec, hist_lists=hist_lists)
            if ng is not None:
                return ng

        # `tuple(vec_expr)` -> `vec_expr` (shrdlu `scan-dict` accepts `vec` keys directly)
        if isinstance(node, ast.Call) and _call_name(node.func) == "tuple" and len(node.args) == 1:
            return _rec(node.args[0])

        # `{tok: 1.0}` dict literal -> `(one-hot tok)`
        if isinstance(node, ast.Dict) and len(node.keys) == 1 and node.keys[0] is not None:
            v0 = node.values[0]
            if isinstance(v0, ast.Constant) and v0.value in (1, 1.0):
                return ["one-hot", _rec(node.keys[0])]

        # `s3_mul` / `d4_mul` inside streaming loop -> preserve marker for `_solve_recurrence`
        if isinstance(node, ast.Call) and _call_name(node.func) == "s3_mul" and len(node.args) == 2:
            return ["_s3_mul", _rec(node.args[0]), _rec(node.args[1])]
        if isinstance(node, ast.Call) and _call_name(node.func) == "d4_mul" and len(node.args) == 2:
            return ["_d4_mul", _rec(node.args[0]), _rec(node.args[1])]

        def _rec_with_env(sub: ast.AST, extra_env: dict[str, Any]) -> Any:
            shadowed = set(extra_env)
            return self._lower_stream_expr(
                sub,
                {**env_c, **extra_env},
                {k: v for k, v in dict_states.items() if k not in shadowed},
                {k: v for k, v in sc_c.items() if k not in shadowed},
                {k: v for k, v in hist_lists.items() if k not in shadowed},
                None if t_var in shadowed else t_var,
                None if tok_var in shadowed else tok_var,
            )

        return self._lower_common_expr(
            node,
            _rec,
            t_var=t_var,
            tok_var=tok_var,
            local_env=env_c,
            hist_lists=hist_lists,
            lower_with_env=_rec_with_env,
        )

    def _lower_pos_expr(
        self,
        node: ast.AST,
        *,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str] | None = None,
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] | None = None,
    ) -> Any:
        jmap = j_map or {}
        apairs = attend_pairs or {}

        def _rec(sub: ast.AST) -> Any:
            return self._lower_pos_expr(
                sub, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs,
            )

        if isinstance(node, ast.Constant):
            return self._py_const_to_shrdlu(node.value, node.lineno)

        if isinstance(node, ast.Name):
            if node.id in local_env:
                return copy.deepcopy(local_env[node.id])
            if t_var is not None and node.id == t_var:
                return self._cur_pos()
            if tok_var is not None and node.id == tok_var:
                return self.in_sym
            if node.id in jmap:
                return ["at", jmap[node.id], self._cur_pos()]
            if node.id in self.len_aliases:
                return "n"
            if node.id == "out":
                return "out"
            if node.id in self.label_var_map:
                return self.label_var_map[node.id]
            if node.id in self.consts:
                return self._py_const_to_shrdlu(self.consts[node.id], node.lineno)
            if node.id in self.streams:
                return self.streams[node.id]
            raise TranspileError(f"unbound variable `{node.id}`", lineno=node.lineno)

        # Subscripts: `stream[t]`, `stream[j]`, `stream[t - k]`, `stream[idx]` -> stream / `(at j stream)` / `(prev ...)` / `(gather ...)`
        if isinstance(node, ast.Subscript):
            # Case 1: `stream[idx]` where `node.value` is a known stream!
            if isinstance(node.value, ast.Name) and node.value.id in self.streams:
                src = self.streams[node.value.id]
                sl = node.slice
                if t_var is not None and isinstance(sl, ast.Name) and sl.id == t_var:
                    return src
                if isinstance(sl, ast.Name) and sl.id in jmap:
                    return ["at", jmap[sl.id], src]
                # `stream[t - k]` without guard
                lag = self._match_t_minus_k(sl, t_var)
                if lag is not None:
                    return _make_prev(src, lag)
                # General dynamic or constant index `stream[idx]` -> `(gather stream idx)`
                idx_e = _rec(sl)
                return ["gather", src, idx_e]
            # Case 2: `vec_expr[i]` -> `(ref vec_expr i)`
            return ["ref", _rec(node.value), _rec(node.slice)]

        # `IfExp` special forms: lag `prev`, nullable arithmetic unwrap, `gather` bounds guard, `vote`, `one-hot`
        if isinstance(node, ast.IfExp):
            prev_e = self._try_lower_lag_ifexp(node, t_var, _rec)
            if prev_e is not None:
                return prev_e
            unwrapped = self._try_unwrap_none_guard_ifexp(node, _rec)
            if unwrapped is not None:
                return unwrapped
            # Guarded `gather`: `arr[idx] if (idx is not None and 0 <= idx < n) else default`
            gath_e = self._try_lower_guarded_gather(node, _rec)
            if gath_e is not None:
                return gath_e
            # Guarded `one-hot`: `{tok: 1.0} if tok is not None else {}`
            if isinstance(node.body, ast.Dict) and len(node.body.keys) == 1 and isinstance(node.orelse, ast.Dict) and not node.orelse.keys:
                k0, v0 = node.body.keys[0], node.body.values[0]
                if k0 is not None and isinstance(v0, ast.Constant) and v0.value in (1, 1.0):
                    return ["one-hot", _rec(k0)]
            vote_e = self._try_lower_vote_ifexp(node, _rec)
            if vote_e is not None:
                return vote_e

        # `t >= k - 1 and arr[t - (k-1) : t + 1] == pat` -> `(ngram? pat arr)`
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            ng = self._try_lower_ngram_and(node, t_var, _rec)
            if ng is not None:
                return ng

        # `_attend_hard(_scores, _vals, default, discrete=...)` / `_attend_soft(...)`
        if isinstance(node, ast.Call) and _call_name(node.func) in ("_attend_hard", "_attend_soft"):
            fn_nm = _call_name(node.func)
            if len(node.args) >= 3 and isinstance(node.args[0], ast.Name) and isinstance(node.args[1], ast.Name):
                key = (node.args[0].id, node.args[1].id)
                if key in apairs:
                    jh, sc_e, vl_e = apairs[key]
                    def_e = _rec(node.args[2])
                    head = "attend" if fn_nm == "_attend_hard" else "attend~"
                    return [head, [jh], sc_e, vl_e, def_e]
            # Inline list-comp args `_attend_hard([sc for j in rng], [val for j in rng], def)`
            if len(node.args) >= 3 and isinstance(node.args[0], ast.ListComp) and isinstance(node.args[1], ast.ListComp):
                g1, g2 = node.args[0].generators[0], node.args[1].generators[0]
                if isinstance(g1.target, ast.Name) and isinstance(g2.target, ast.Name):
                    jh = self._fresh_name(g1.target.id)
                    sc_e = self._lower_with_j(
                        node.args[0].elt, g1.target.id, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs,
                    )
                    vl_e = self._lower_with_j(
                        node.args[1].elt, g2.target.id, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs,
                    )
                    def_e = _rec(node.args[2])
                    head = "attend" if fn_nm == "_attend_hard" else "attend~"
                    return [head, [jh], sc_e, vl_e, def_e]

        # `mem_hist[t].get(q, def)` on a dict-history stream -> `(ref mem_hist q [def])`
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in self.streams
        ):
            d_stream = self.streams[node.func.value.value.id]
            q_e = _rec(node.args[0])
            if len(node.args) == 2:
                return ["ref", d_stream, q_e, _rec(node.args[1])]
            return ["ref", d_stream, q_e]

        # Sequence comprehensions over `j` (`sum(...)`, `any(...)`, `max(...)`, `next(...)`, `_mean_vals(...)`)
        comp_e = self._try_lower_j_comprehension(node, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs)
        if comp_e is not None:
            return comp_e

        # `sum(x[j] for j in rng) / n` or `/ (t + 1)` -> `(mean ...)`
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            mean_e = self._try_lower_mean_div(node, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs)
            if mean_e is not None:
                return mean_e

        # `{tok: 1.0}` -> `(one-hot tok)`
        if isinstance(node, ast.Dict) and len(node.keys) == 1 and node.keys[0] is not None:
            v0 = node.values[0]
            if isinstance(v0, ast.Constant) and v0.value in (1, 1.0):
                return ["one-hot", _rec(node.keys[0])]

        return self._lower_common_expr(node, _rec, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=jmap, attend_pairs=apairs)

    def _lower_common_expr(
        self,
        node: ast.AST,
        _rec: Callable[[ast.AST], Any],
        *,
        t_var: str | None = None,
        tok_var: str | None = None,
        local_env: dict[str, Any] | None = None,
        j_map: dict[str, str] | None = None,
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] | None = None,
        hist_lists: dict[str, Any] | None = None,
        lower_with_env: Callable[[ast.AST, dict[str, Any]], Any] | None = None,
    ) -> Any:
        # Unary ops
        if isinstance(node, ast.UnaryOp):
            v = _rec(node.operand)
            if isinstance(node.op, ast.USub):
                return -v if _is_const_num(v) else ["-", v]
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Not):
                return _negate_bool(v)
            raise TranspileError(f"unsupported unary operator `{type(node.op).__name__}`", lineno=node.lineno)

        # Binary ops
        if isinstance(node, ast.BinOp):
            a = _rec(node.left)
            b = _rec(node.right)
            return self._apply_binop(node.op, a, b, node.lineno)

        # Boolean ops (`and`, `or`) -> strictly binary fold!
        if isinstance(node, ast.BoolOp):
            op = "and" if isinstance(node.op, ast.And) else "or"
            return _bin_fold(op, [_rec(v) for v in node.values])

        # Comparisons (strictly binary + `between?` + `in?` + `paired?`!)
        if isinstance(node, ast.Compare):
            return self._lower_compare(node, _rec)

        # Ternary `a if cond else b`
        if isinstance(node, ast.IfExp):
            return ["if", _rec(node.test), _rec(node.body), _rec(node.orelse)]

        # List / Tuple literals -> `(vec ...)`
        if isinstance(node, (ast.List, ast.Tuple)):
            return ["vec", *(_rec(e) for e in node.elts)]

        # Static `vec-of`: `[body for i in range(C)]` OR elementwise map `[body(v) for v in vec_expr]`
        if isinstance(node, ast.ListComp) and len(node.generators) == 1 and not node.generators[0].ifs:
            gen = node.generators[0]
            if isinstance(gen.target, ast.Name):
                iv = gen.target.id
                if (
                    isinstance(gen.iter, ast.Call)
                    and _call_name(gen.iter.func) == "range"
                    and len(gen.iter.args) == 1
                ):
                    bnd_e = _rec(gen.iter.args[0])
                    # Check for `(window k x)`: `[arr[t - i] if t >= i else pad for i in range(k)]`
                    if (
                        isinstance(node.elt, ast.IfExp)
                        and isinstance(node.elt.body, ast.Subscript)
                        and isinstance(node.elt.body.value, ast.Name)
                        and isinstance(node.elt.body.slice, ast.BinOp)
                        and isinstance(node.elt.body.slice.op, ast.Sub)
                        and isinstance(node.elt.body.slice.right, ast.Name)
                        and node.elt.body.slice.right.id == iv
                    ):
                        src_name = node.elt.body.value.id
                        if src_name in self.streams:
                            return ["window", bnd_e, self.streams[src_name]]
                        if hist_lists and src_name in hist_lists:
                            return ["window", bnd_e, hist_lists[src_name]]
                    # General `(vec-of (i C) body)`
                    iv_sh = self._fresh_name(iv)
                    if lower_with_env is not None:
                        body_e = lower_with_env(node.elt, {iv: iv_sh})
                    else:
                        body_e = self._lower_with_local(
                            node.elt, iv, iv_sh,
                            t_var=t_var, tok_var=tok_var, local_env=local_env or {}, j_map=j_map, attend_pairs=attend_pairs,
                        )
                    return ["vec-of", [iv_sh, bnd_e], body_e]
                # Elementwise vector map: `[expr(v) for v in vec_expr]` -> `(vec-of (_i (len vec)) expr((ref vec _i)))`
                vec_e = _rec(gen.iter)
                iv_sh = self._fresh_name("i")
                if lower_with_env is not None:
                    body_e = lower_with_env(node.elt, {iv: ["ref", vec_e, iv_sh]})
                else:
                    body_e = self._lower_with_local(
                        node.elt, iv, ["ref", vec_e, iv_sh],
                        t_var=t_var, tok_var=tok_var, local_env=local_env or {}, j_map=j_map, attend_pairs=attend_pairs,
                    )
                return ["vec-of", [iv_sh, ["len", vec_e]], body_e]

        # Calls (builtins, math, detranspiler helpers, user shrdlu helpers)
        if isinstance(node, ast.Call):
            return self._lower_call(node, _rec, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs)

        # Subscript fallback -> `(ref container key)`
        if isinstance(node, ast.Subscript):
            return ["ref", _rec(node.value), _rec(node.slice)]

        raise TranspileError(f"unsupported Python expression `{type(node).__name__}`", lineno=node.lineno)

    def _apply_binop(self, op: ast.operator, a: Any, b: Any, lineno: int) -> Any:
        if isinstance(op, ast.Add):
            return ["+", a, b]
        if isinstance(op, ast.Sub):
            return ["-", a, b]
        if isinstance(op, ast.Mult):
            return ["*", a, b]
        if isinstance(op, ast.Div):
            return ["/", a, b]
        if isinstance(op, ast.FloorDiv):
            if not (_is_const_num(b) and int(b) > 0 and float(b).is_integer()) and b not in ("n", "out"):
                raise TranspileError("`//` (`div`) requires a positive compile-time integer divisor", lineno=lineno)
            return ["div", a, int(b) if _is_const_num(b) else b]
        if isinstance(op, ast.Mod):
            if not (_is_const_num(b) and int(b) > 0 and float(b).is_integer()) and b not in ("n", "out"):
                raise TranspileError("`%` requires a positive compile-time integer modulus", lineno=lineno)
            return ["%", a, int(b) if _is_const_num(b) else b]
        if isinstance(op, ast.BitXor):
            return ["<>", a, b]
        if isinstance(op, ast.Pow):
            if _is_const_num(b) and float(b).is_integer() and int(b) >= 0:
                k = int(b)
                if k == 0:
                    return 1
                acc = a
                for _ in range(k - 1):
                    acc = ["*", acc, a]
                return acc
            raise TranspileError("`**` exponent must be a non-negative integer constant", lineno=lineno)
        raise TranspileError(f"unsupported binary operator `{type(op).__name__}`", lineno=lineno)

    def _lower_compare(self, node: ast.Compare, _rec: Callable[[ast.AST], Any]) -> Any:
        # Special case: `(a, b) in zip(ks, vs)` -> `(paired? ks vs a b)`
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and isinstance(node.left, ast.Tuple)
            and len(node.left.elts) == 2
            and isinstance(node.comparators[0], ast.Call)
            and _call_name(node.comparators[0].func) == "zip"
            and len(node.comparators[0].args) == 2
        ):
            ks = _rec(node.comparators[0].args[0])
            vs = _rec(node.comparators[0].args[1])
            a = _rec(node.left.elts[0])
            b = _rec(node.left.elts[1])
            expr: Any = ["paired?", ks, vs, a, b]
            return ["not", expr] if isinstance(node.ops[0], ast.NotIn) else expr

        # Special case: `lo <= x <= hi` -> `(between? lo x hi)`
        if (
            len(node.ops) == 2
            and isinstance(node.ops[0], ast.LtE)
            and isinstance(node.ops[1], ast.LtE)
        ):
            return ["between?", _rec(node.left), _rec(node.comparators[0]), _rec(node.comparators[1])]

        parts: list[Any] = []
        lhs_node = node.left
        for op, rhs_node in zip(node.ops, node.comparators):
            lhs = _rec(lhs_node)
            if isinstance(op, ast.Is):
                rhs = _rec(rhs_node)
                parts.append(["=", lhs, rhs])
            elif isinstance(op, ast.IsNot):
                rhs = _rec(rhs_node)
                parts.append(["<>", lhs, rhs])
            elif isinstance(op, (ast.In, ast.NotIn)):
                rhs_v = self._lower_in_collection(rhs_node, _rec)
                in_e: Any = ["in?", lhs, rhs_v]
                parts.append(["not", in_e] if isinstance(op, ast.NotIn) else in_e)
            else:
                op_map = {
                    ast.Eq: "=", ast.NotEq: "<>", ast.Lt: "<",
                    ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
                }
                sh_op = op_map.get(type(op))
                if sh_op is None:
                    raise TranspileError(f"unsupported comparison `{type(op).__name__}`", lineno=node.lineno)
                parts.append([sh_op, lhs, _rec(rhs_node)])
            lhs_node = rhs_node
        return _bin_fold("and", parts)

    def _lower_in_collection(self, node: ast.AST, _rec: Callable[[ast.AST], Any]) -> Any:
        if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            return ["vec", *(_rec(e) for e in node.elts)]
        return _rec(node)

    def _lower_call(
        self,
        node: ast.Call,
        _rec: Callable[[ast.AST], Any],
        *,
        t_var: str | None = None,
        tok_var: str | None = None,
        local_env: dict[str, Any] | None = None,
        j_map: dict[str, str] | None = None,
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] | None = None,
    ) -> Any:
        fn = _call_name(node.func)
        if fn is None:
            raise TranspileError("dynamic callable expressions are unsupported", lineno=node.lineno)
        # Strip optional `transpile.` or `math.` prefix
        short = fn.split(".")[-1]

        # 1. `float('-inf')` / `float(x)` / `int(round(x))` / `int(x)` / `bool(x)`
        if fn == "float" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Constant) and node.args[0].value == "-inf":
                return float("-inf")
            return ["real", _rec(node.args[0])]
        if fn == "int" and len(node.args) == 1:
            inner = node.args[0]
            if isinstance(inner, ast.Call) and _call_name(inner.func) == "round" and len(inner.args) == 1:
                return ["int", _rec(inner.args[0])]
            return ["int", _rec(inner)]
        if fn == "round" and len(node.args) == 1:
            return ["int", _rec(node.args[0])]
        if fn == "abs" and len(node.args) == 1:
            return ["abs", _rec(node.args[0])]
        if fn == "len" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Name) and node.args[0].id == self.seq_param:
                return "n"
            return ["len", _rec(node.args[0])]

        # 2. `max` / `min`: argmax/argmin on vec, 1-arg vec fold, or multi-arg binary fold!
        if fn in ("max", "min"):
            # `max(range(len(v)), key=v.__getitem__)` or `key=lambda i: v[i]` -> `(argmax v)` / `(argmin v)`
            kw_key = next((kw.value for kw in node.keywords if kw.arg == "key"), None)
            if kw_key is not None and len(node.args) == 1:
                if isinstance(kw_key, ast.Attribute) and kw_key.attr == "__getitem__":
                    return ["argmax" if fn == "max" else "argmin", _rec(kw_key.value)]
                if isinstance(kw_key, ast.Lambda) and len(kw_key.args.args) == 1:
                    lv = kw_key.args.args[0].arg
                    if (
                        isinstance(kw_key.body, ast.Subscript)
                        and isinstance(kw_key.body.slice, ast.Name)
                        and kw_key.body.slice.id == lv
                    ):
                        # Distinguish vec argmax `max(range(len(v)), key=lambda i: v[i])` vs sequence argmax!
                        if (
                            isinstance(node.args[0], ast.Call)
                            and _call_name(node.args[0].func) == "range"
                            and len(node.args[0].args) == 1
                            and isinstance(node.args[0].args[0], ast.Call)
                            and _call_name(node.args[0].args[0].func) == "len"
                        ):
                            return ["argmax" if fn == "max" else "argmin", _rec(kw_key.body.value)]
                # `max(d, key=d.get)` on a sparse score dict -> `(argmax d)`
                if isinstance(node.args[0], ast.Name):
                    return ["argmax" if fn == "max" else "argmin", _rec(node.args[0])]
            if len(node.args) == 1:
                return [fn, _rec(node.args[0])]
            return _bin_fold(fn, [_rec(a) for a in node.args])

        # 3. `sum` / `prod` / `all` / `any` on a `vec` or generator!
        if fn == "sum" and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, ast.GeneratorExp) and len(a0.generators) == 1:
                gen = a0.generators[0]
                # `sum(1 for _c in cuts if x >= _c)` -> `(bin x cuts)`!
                if (
                    isinstance(a0.elt, ast.Constant)
                    and a0.elt.value == 1
                    and len(gen.ifs) == 1
                    and isinstance(gen.target, ast.Name)
                ):
                    cv = gen.target.id
                    cuts_e = _rec(gen.iter)
                    cond0 = gen.ifs[0]
                    # `x >= _c` or `_ge(x, _c)`
                    if (
                        isinstance(cond0, ast.Compare)
                        and len(cond0.ops) == 1
                        and isinstance(cond0.ops[0], ast.GtE)
                        and isinstance(cond0.comparators[0], ast.Name)
                        and cond0.comparators[0].id == cv
                    ):
                        return ["bin", _rec(cond0.left), cuts_e]
                    if (
                        isinstance(cond0, ast.Call)
                        and _call_name(cond0.func) == "_ge"
                        and len(cond0.args) == 2
                        and isinstance(cond0.args[1], ast.Name)
                        and cond0.args[1].id == cv
                    ):
                        return ["bin", _rec(cond0.args[0]), cuts_e]
                # `sum(a * b for a, b in zip(u, v))` -> `(dot u v)`!
                if (
                    not gen.ifs
                    and isinstance(gen.target, ast.Tuple)
                    and len(gen.target.elts) == 2
                    and isinstance(gen.iter, ast.Call)
                    and _call_name(gen.iter.func) == "zip"
                    and len(gen.iter.args) == 2
                ):
                    return ["dot", _rec(gen.iter.args[0]), _rec(gen.iter.args[1])]
            return ["+", _rec(a0)]

        if short == "prod" and len(node.args) == 1:
            return ["*", _rec(node.args[0])]
        if fn == "all" and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, ast.GeneratorExp) and len(a0.generators) == 1:
                # `all(_e is not None for _e in k)` -> handled as non-None guard; emit `#t` if called standalone
                return "#t"
            return ["and", _rec(a0)]
        if fn == "any" and len(node.args) == 1:
            return ["or", _rec(node.args[0])]

        # 4. Detranspiler & user helper functions (exact 1-to-1 v4 lowering!)
        if short == "_eq" and len(node.args) == 2:
            return ["=", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_lt" and len(node.args) == 2:
            return ["<", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_le" and len(node.args) == 2:
            return ["<=", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_gt" and len(node.args) == 2:
            return [">", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_ge" and len(node.args) == 2:
            return [">=", _rec(node.args[0]), _rec(node.args[1])]
        if short in ("_soft_eq", "soft_eq") and len(node.args) in (2, 3):
            return ["=~", *(_rec(a) for a in node.args)]
        if short in ("_soft_lt", "soft_lt") and len(node.args) in (2, 3):
            return ["<~", *(_rec(a) for a in node.args)]
        if short in ("_soft_if", "soft_if") and len(node.args) == 3:
            return ["if~", _rec(node.args[0]), _rec(node.args[1]), _rec(node.args[2])]
        if short == "_vadd" and len(node.args) == 2:
            return ["+", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_vsub" and len(node.args) == 2:
            return ["-", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_vmul" and len(node.args) == 2:
            return ["*", _rec(node.args[0]), _rec(node.args[1])]
        if short in ("_vdiv", "_sdiv") and len(node.args) == 2:
            return ["/", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_vneg" and len(node.args) == 1:
            return ["-", _rec(node.args[0])]
        if short == "_vmax" and len(node.args) == 2:
            return ["max", _rec(node.args[0]), _rec(node.args[1])]
        if short == "_vmin" and len(node.args) == 2:
            return ["min", _rec(node.args[0]), _rec(node.args[1])]
        if short in ("_cumsum", "cumsum") and len(node.args) == 1:
            return ["cumsum", _rec(node.args[0])]
        if short in ("_svec_argmax", "argmax") and len(node.args) == 1:
            return ["argmax", _rec(node.args[0])]
        if short == "argmin" and len(node.args) == 1:
            return ["argmin", _rec(node.args[0])]
        if short == "dot" and len(node.args) == 2:
            return ["dot", _rec(node.args[0]), _rec(node.args[1])]
        if short == "bin_of" and len(node.args) == 2:
            return ["bin", _rec(node.args[0]), _rec(node.args[1])]
        if short == "one_hot" and len(node.args) in (1, 2):
            return ["one-hot", *(_rec(a) for a in node.args)]
        if short == "vote" and len(node.args) in (2, 3):
            return ["vote", *(_rec(a) for a in node.args)]
        if short == "paired" and len(node.args) == 4:
            return ["paired?", *(_rec(a) for a in node.args)]
        if short == "opaque_hole":
            in_arg = next((kw.value for kw in node.keywords if kw.arg == "inputs"), None)
            ot_arg = next((kw.value for kw in node.keywords if kw.arg == "out_type"), None)
            if in_arg is not None and isinstance(in_arg, (ast.Tuple, ast.List)):
                in_sh = [_rec(e) for e in in_arg.elts]
            else:
                in_sh = [_rec(a) for a in node.args]
            ot_val = _eval_const(ot_arg, self.consts) if ot_arg is not None else "real"
            if ot_val == "vec_out":
                tp_sh: Any = ["vec", "out"]
            elif isinstance(ot_val, tuple) and len(ot_val) == 2 and ot_val[0] == "vec":
                tp_sh = ["vec", int(ot_val[1])]
            elif ot_val in ("real", "bool", "int", "dict"):
                tp_sh = ot_val
            else:
                tp_sh = "real"
            return ["?", ["from", *in_sh], ["type", tp_sh]]

        raise TranspileError(f"unsupported function call `{fn}(...)`", lineno=node.lineno)

    def _try_lower_stream_call(self, node: ast.Call) -> Any | None:
        """Lower top-level stream helper calls (`hist(tokens, 4)`, `count_of(tokens)`, `rank(xs)`, etc.)."""
        fn = _call_name(node.func)
        if fn is None:
            return None
        short = fn.split(".")[-1]
        def _arg(i: int) -> Any:
            return self._lower_pos_expr(node.args[i], t_var=None, tok_var=None, local_env={})

        if short == "mean" and len(node.args) == 1:
            return ["mean", _arg(0)]
        if short == "count_of" and len(node.args) == 1:
            return ["count-of", _arg(0)]
        if short == "hist" and len(node.args) in (1, 2):
            return ["hist", _arg(0)]
        if short == "mode" and len(node.args) in (1, 2):
            return ["mode", _arg(0)]
        if short == "cdf" and len(node.args) in (1, 2):
            return ["cdf", _arg(0)]
        if short == "rank" and len(node.args) == 1:
            return ["rank", _arg(0)]
        if short == "kth_largest" and len(node.args) == 2:
            return ["kth-largest", _arg(0), _arg(1)]
        if short == "gather" and len(node.args) in (2, 3):
            return ["gather", *(_arg(i) for i in range(len(node.args)))]
        if short == "ptr_hop" and len(node.args) == 3:
            return ["ptr-hop", _arg(0), _arg(1), _arg(2)]
        return None

    # --- Pattern recognizers for comprehensions & detranspiled idioms ----------------------------

    def _match_t_minus_k(self, node: ast.AST, t_var: str | None) -> int | None:
        if t_var is None:
            return None
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.left, ast.Name)
            and node.left.id == t_var
        ):
            try:
                k = int(_eval_const(node.right, self.consts))
                if k >= 0:
                    return k
            except _NotConst:
                pass
        return None

    def _try_lower_lag_ifexp(
        self,
        node: ast.IfExp,
        t_var: str | None,
        _rec: Callable[[ast.AST], Any],
        *,
        hist_lists: dict[str, Any] | None = None,
    ) -> Any | None:
        """Recognize `arr[t - k] if t >= k else pad` -> `(prev arr k [pad])`."""
        if t_var is None:
            return None
        if not (
            isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.GtE)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == t_var
            and isinstance(node.body, ast.Subscript)
            and isinstance(node.body.value, ast.Name)
        ):
            return None
        lag = self._match_t_minus_k(node.body.slice, t_var)
        if lag is None:
            return None
        try:
            k_cmp = int(_eval_const(node.test.comparators[0], self.consts))
        except _NotConst:
            return None
        if k_cmp != lag:
            return None
        arr_name = node.body.value.id
        if arr_name in self.streams:
            src = self.streams[arr_name]
        elif hist_lists and arr_name in hist_lists:
            src = hist_lists[arr_name]
        else:
            return None
        pad_e = _rec(node.orelse)
        return _make_prev(src, lag, None if pad_e == "'none" else pad_e)

    def _try_unwrap_none_guard_ifexp(self, node: ast.IfExp, _rec: Callable[[ast.AST], Any]) -> Any | None:
        """Unwrap `(None if (a is None or b is None) else expr)` emitted for nullable scalar arithmetic."""
        if isinstance(node.body, ast.Constant) and node.body.value is None:
            if self._is_none_check(node.test):
                return _rec(node.orelse)
        # Also unwrap `dict.get(q, d) if q is not None else d` / `dict.get(tuple(q), d) if all(...) else d`
        if isinstance(node.body, ast.Call) and isinstance(node.body.func, ast.Attribute) and node.body.func.attr == "get":
            if self._is_not_none_check(node.test):
                return _rec(node.body)
        return None

    def _is_none_check(self, test: ast.AST) -> bool:
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is):
            return isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
            return all(self._is_none_check(v) for v in test.values)
        if isinstance(test, ast.Call) and _call_name(test.func) == "any":
            return True
        return False

    def _is_not_none_check(self, test: ast.AST) -> bool:
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.IsNot):
            return isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None
        if isinstance(test, ast.Call) and _call_name(test.func) == "all":
            return True
        return False

    def _try_lower_guarded_gather(self, node: ast.IfExp, _rec: Callable[[ast.AST], Any]) -> Any | None:
        """Recognize `arr[idx] if (idx is not None and 0 <= idx < hi) else default` -> `(gather arr idx [default])`."""
        if not (
            isinstance(node.body, ast.Subscript)
            and isinstance(node.body.value, ast.Name)
            and node.body.value.id in self.streams
            and isinstance(node.test, ast.BoolOp)
            and isinstance(node.test.op, ast.And)
            and len(node.test.values) == 2
            and self._is_not_none_check(node.test.values[0])
        ):
            return None
        arr = self.streams[node.body.value.id]
        idx = _rec(node.body.slice)
        def_e = _rec(node.orelse)
        return ["gather", arr, idx] if def_e == "'none" else ["gather", arr, idx, def_e]

    def _try_lower_vote_ifexp(self, node: ast.IfExp, _rec: Callable[[ast.AST], Any]) -> Any | None:
        """Recognize `{_k: float(w) for _k in targets} if cond else {}` -> `(vote cond targets w)`."""
        if not (
            isinstance(node.body, ast.DictComp)
            and len(node.body.generators) == 1
            and isinstance(node.orelse, ast.Dict)
            and not node.orelse.keys
        ):
            return None
        gen = node.body.generators[0]
        cond_e = _rec(node.test)
        tgts_e = _rec(gen.iter)
        w_e = _rec(node.body.value)
        if isinstance(w_e, list) and len(w_e) == 2 and w_e[0] == "real":
            w_e = w_e[1]
        return ["vote", cond_e, tgts_e, w_e]

    def _try_lower_ngram_and(
        self,
        node: ast.BoolOp,
        t_var: str | None,
        _rec: Callable[[ast.AST], Any],
        *,
        hist_lists: dict[str, Any] | None = None,
    ) -> Any | None:
        """Recognize `t >= k - 1 and arr[t - (k-1) : t + 1] == pat` -> `(ngram? pat arr)`."""
        if t_var is None or len(node.values) != 2:
            return None
        c1, c2 = node.values
        if not (
            isinstance(c1, ast.Compare)
            and len(c1.ops) == 1
            and isinstance(c1.ops[0], ast.GtE)
            and isinstance(c1.left, ast.Name)
            and c1.left.id == t_var
            and isinstance(c2, ast.Compare)
            and len(c2.ops) == 1
            and isinstance(c2.ops[0], ast.Eq)
            and isinstance(c2.left, ast.Subscript)
            and isinstance(c2.left.slice, ast.Slice)
            and isinstance(c2.left.value, ast.Name)
        ):
            return None
        arr_name = c2.left.value.id
        if arr_name in self.streams:
            src = self.streams[arr_name]
        elif hist_lists and arr_name in hist_lists:
            src = hist_lists[arr_name]
        else:
            return None
        pat_e = _rec(c2.comparators[0])
        # Inline constant `(vec ...)` define so `shrdlu.py` resolves `(len pat)` statically!
        if isinstance(pat_e, str):
            for d in self.defines:
                if d[1] == pat_e and isinstance(d[2], list) and d[2][:1] == ["vec"]:
                    pat_e = copy.deepcopy(d[2])
                    break
        return ["ngram?", pat_e, src]

    def _match_j_iter(self, iter_node: ast.AST, t_var: str | None) -> tuple[str, Any | None]:
        """Match `range(n)`, `range(t + 1)`, `range(t)`, `range(max(0, t - k + 1), t + 1)`, `reversed(...)`.

        Returns `(kind, extra)`:
          - `("full", None)`: standard valid range (`range(n)` if bidir, `range(t + 1)` if causal)
          - `("strict_past", None)`: `range(t)` (`j < t`)
          - `("full_rev", None)`: `reversed(range(n))` or `reversed(range(t + 1))`
          - `("strict_past_rev", None)`: `reversed(range(t))`
          - `("window", lo_ast)`: `range(max(0, lo), t + 1)`
          - `("none", None)`: not a sequence-position range
        """
        rev = False
        inner = iter_node
        if isinstance(inner, ast.Call) and _call_name(inner.func) == "reversed" and len(inner.args) == 1:
            rev = True
            inner = inner.args[0]
        if not (isinstance(inner, ast.Call) and _call_name(inner.func) == "range"):
            return "none", None
        if len(inner.args) == 1:
            a0 = inner.args[0]
            if self._is_len_expr(a0):
                return ("full_rev" if rev else "full"), None
            if (
                t_var is not None
                and isinstance(a0, ast.BinOp)
                and isinstance(a0.op, ast.Add)
                and isinstance(a0.left, ast.Name)
                and a0.left.id == t_var
                and isinstance(a0.right, ast.Constant)
                and a0.right.value == 1
            ):
                return ("full_rev" if rev else "full"), None
            if t_var is not None and isinstance(a0, ast.Name) and a0.id == t_var:
                return ("strict_past_rev" if rev else "strict_past"), None
        if len(inner.args) == 2 and not rev and t_var is not None:
            lo_arg, hi_arg = inner.args
            if (
                isinstance(hi_arg, ast.BinOp)
                and isinstance(hi_arg.op, ast.Add)
                and isinstance(hi_arg.left, ast.Name)
                and hi_arg.left.id == t_var
                and isinstance(hi_arg.right, ast.Constant)
                and hi_arg.right.value == 1
            ):
                # Unwrap `max(0, lo)`
                if (
                    isinstance(lo_arg, ast.Call)
                    and _call_name(lo_arg.func) == "max"
                    and len(lo_arg.args) == 2
                    and isinstance(lo_arg.args[0], ast.Constant)
                    and lo_arg.args[0].value == 0
                ):
                    return "window", lo_arg.args[1]
                return "window", lo_arg
        return "none", None

    def _lower_with_j(
        self,
        sub: ast.AST,
        j_py: str,
        jh: str,
        *,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str],
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] | None,
    ) -> Any:
        return self._lower_pos_expr(
            sub,
            t_var=None if t_var == j_py else t_var,
            tok_var=None if tok_var == j_py else tok_var,
            local_env={k: v for k, v in local_env.items() if k != j_py},
            j_map={**j_map, j_py: jh},
            attend_pairs=attend_pairs,
        )

    def _lower_with_local(
        self,
        sub: ast.AST,
        var_py: str,
        expr_sh: Any,
        *,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str] | None,
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]] | None,
    ) -> Any:
        return self._lower_pos_expr(
            sub,
            t_var=None if t_var == var_py else t_var,
            tok_var=None if tok_var == var_py else tok_var,
            local_env={**local_env, var_py: expr_sh},
            j_map=None if j_map is None else {k: v for k, v in j_map.items() if k != var_py},
            attend_pairs=attend_pairs,
        )

    def _try_lower_mean_div(
        self,
        node: ast.BinOp,
        *,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str],
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]],
    ) -> Any | None:
        """Recognize `sum(f(j) for j in rng [if pred]) / (n or t+1)` -> `(mean ...)` / `(frac ...)`."""
        if not (
            isinstance(node.left, ast.Call)
            and _call_name(node.left.func) == "sum"
            and len(node.left.args) == 1
            and isinstance(node.left.args[0], ast.GeneratorExp)
            and len(node.left.args[0].generators) == 1
        ):
            return None
        gen = node.left.args[0].generators[0]
        if not isinstance(gen.target, ast.Name):
            return None
        kind, _ = self._match_j_iter(gen.iter, t_var)
        if kind != "full":
            return None
        # Check denominator is `n` or `t + 1`
        den = node.right
        den_ok = self._is_len_expr(den) or (
            t_var is not None
            and isinstance(den, ast.BinOp)
            and isinstance(den.op, ast.Add)
            and isinstance(den.left, ast.Name)
            and den.left.id == t_var
            and isinstance(den.right, ast.Constant)
            and den.right.value == 1
        )
        if not den_ok:
            return None
        j_py = gen.target.id
        jh = self._fresh_name(j_py)
        elt_e = self._lower_with_j(
            node.left.args[0].elt, j_py, jh,
            t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
        )
        if gen.ifs:
            pred_e = _bin_fold(
                "and",
                [
                    self._lower_with_j(
                        c, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    for c in gen.ifs
                ],
            )
            return ["attend", [jh], 0, ["if", pred_e, ["real", elt_e], 0.0]]
        return ["attend", [jh], 0, ["real", elt_e]]

    def _try_lower_j_comprehension(
        self,
        node: ast.AST,
        *,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str],
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]],
    ) -> Any | None:
        """Lower sequence-range comprehensions (`sum`, `any`, `max`, `next`, `_mean_vals`, `arr[max(...)]`)."""
        # Pattern 1: `arr[max(rng, key=lambda j: score(j))]` -> `(attend (j) score (at j arr))`
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.streams
            and isinstance(node.slice, ast.Call)
            and _call_name(node.slice.func) == "max"
            and len(node.slice.args) == 1
        ):
            kw_key = next((kw.value for kw in node.slice.keywords if kw.arg == "key"), None)
            if isinstance(kw_key, ast.Lambda) and len(kw_key.args.args) == 1:
                kind, lo_ast = self._match_j_iter(node.slice.args[0], t_var)
                if kind in ("full", "strict_past", "window"):
                    j_py = kw_key.args.args[0].arg
                    jh = self._fresh_name(j_py)
                    sc_e = self._lower_with_j(
                        kw_key.body, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    val_e = ["at", jh, self.streams[node.value.id]]
                    return self._build_ranged_attend(kind, lo_ast, jh, sc_e, val_e, None, t_var, tok_var, local_env, j_map, attend_pairs)

        # Pattern 2: `max((score(j), val(j)) for j in rng [if pred])[1]`
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == 1
            and isinstance(node.value, ast.Call)
            and _call_name(node.value.func) == "max"
            and len(node.value.args) == 1
            and isinstance(node.value.args[0], ast.GeneratorExp)
            and len(node.value.args[0].generators) == 1
            and isinstance(node.value.args[0].elt, ast.Tuple)
            and len(node.value.args[0].elt.elts) == 2
        ):
            ge = node.value.args[0]
            gen = ge.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, lo_ast = self._match_j_iter(gen.iter, t_var)
                if kind != "none":
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    sc_e = self._lower_with_j(
                        ge.elt.elts[0], j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    vl_e = self._lower_with_j(
                        ge.elt.elts[1], j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    if gen.ifs:
                        pred_e = _bin_fold(
                            "and",
                            [
                                self._lower_with_j(
                                    c, j_py, jh,
                                    t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                                )
                                for c in gen.ifs
                            ],
                        )
                        sc_e = ["if", pred_e, sc_e, float("-inf")]
                    return self._build_ranged_attend(kind, lo_ast, jh, sc_e, vl_e, None, t_var, tok_var, local_env, j_map, attend_pairs)

        if not isinstance(node, ast.Call):
            return None
        fn = _call_name(node.func)

        # Pattern 3: `max(rng, key=lambda j: score(j))` -> `(attend (j) score (at j (cur-pos)))`
        if fn == "max" and len(node.args) == 1:
            kw_key = next((kw.value for kw in node.keywords if kw.arg == "key"), None)
            if isinstance(kw_key, ast.Lambda) and len(kw_key.args.args) == 1:
                kind, lo_ast = self._match_j_iter(node.args[0], t_var)
                if kind in ("full", "strict_past", "window"):
                    j_py = kw_key.args.args[0].arg
                    jh = self._fresh_name(j_py)
                    sc_e = self._lower_with_j(
                        kw_key.body, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    vl_e = ["at", jh, self._cur_pos()]
                    return self._build_ranged_attend(kind, lo_ast, jh, sc_e, vl_e, None, t_var, tok_var, local_env, j_map, attend_pairs)

        # Pattern 4: `max(x[j] for j in rng [if pred])` -> `(attend (j) sc val)`
        if fn == "max" and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp) and len(node.args[0].generators) == 1:
            ge = node.args[0]
            gen = ge.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, lo_ast = self._match_j_iter(gen.iter, t_var)
                if kind != "none":
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    vl_e = self._lower_with_j(
                        ge.elt, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    sc_e: Any = vl_e
                    if gen.ifs:
                        pred_e = _bin_fold(
                            "and",
                            [
                                self._lower_with_j(
                                    c, j_py, jh,
                                    t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                                )
                                for c in gen.ifs
                            ],
                        )
                        sc_e = ["if", pred_e, sc_e, float("-inf")]
                    return self._build_ranged_attend(kind, lo_ast, jh, sc_e, vl_e, None, t_var, tok_var, local_env, j_map, attend_pairs)

        # Pattern 5: `next((val(j) for j in [reversed(]rng[)] if pred(j)), default)` -> `(attend (j) (if pred 0/-pos -inf) val default)`
        if fn == "next" and len(node.args) in (1, 2) and isinstance(node.args[0], ast.GeneratorExp) and len(node.args[0].generators) == 1:
            ge = node.args[0]
            gen = ge.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, lo_ast = self._match_j_iter(gen.iter, t_var)
                if kind != "none":
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    vl_e = self._lower_with_j(
                        ge.elt, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    def_e = (
                        self._lower_pos_expr(node.args[1], t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs)
                        if len(node.args) == 2
                        else None
                    )
                    base_sc: Any = ["at", jh, self._cur_pos()] if kind in ("full_rev", "strict_past_rev") else 0
                    if gen.ifs:
                        pred_e = _bin_fold(
                            "and",
                            [
                                self._lower_with_j(
                                    c, j_py, jh,
                                    t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                                )
                                for c in gen.ifs
                            ],
                        )
                        sc_e: Any = ["if", pred_e, base_sc, float("-inf")]
                    else:
                        sc_e = base_sc
                    eff_kind = "strict_past" if kind == "strict_past_rev" else ("full" if kind == "full_rev" else kind)
                    return self._build_ranged_attend(eff_kind, lo_ast, jh, sc_e, vl_e, def_e, t_var, tok_var, local_env, j_map, attend_pairs)

        # Pattern 6: `any(pred(j) for j in rng)` -> `(attend (j) (if pred 0 -inf) #t #f)`
        if fn == "any" and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp) and len(node.args[0].generators) == 1:
            ge = node.args[0]
            gen = ge.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, lo_ast = self._match_j_iter(gen.iter, t_var)
                if kind in ("full", "strict_past", "window"):
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    pred_e = self._lower_with_j(
                        ge.elt, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    sc_e = ["if", pred_e, 0, float("-inf")]
                    return self._build_ranged_attend(kind, lo_ast, jh, sc_e, "#t", "#f", t_var, tok_var, local_env, j_map, attend_pairs)

        # Pattern 7: `sum(1 for j in rng if pred)` / `sum(f(j) for j in rng)`
        if fn == "sum" and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp) and len(node.args[0].generators) == 1:
            ge = node.args[0]
            gen = ge.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, lo_ast = self._match_j_iter(gen.iter, t_var)
                if kind == "full":
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    elt_e = self._lower_with_j(
                        ge.elt, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    is_int_count = isinstance(ge.elt, ast.Constant) and isinstance(ge.elt.value, int) and not isinstance(ge.elt.value, bool)
                    if gen.ifs:
                        pred_e = _bin_fold(
                            "and",
                            [
                                self._lower_with_j(
                                    c, j_py, jh,
                                    t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                                )
                                for c in gen.ifs
                            ],
                        )
                        avg = ["attend", [jh], 0, ["if", pred_e, ["real", elt_e], 0.0]]
                    else:
                        avg = ["attend", [jh], 0, ["real", elt_e]]
                    tot = ["*", avg, self._cur_len()]
                    return ["int", tot] if is_int_count else tot

        # Pattern 8: `_mean_vals([v[j] for j in rng])` -> `(attend (j) 0 (real (at j v)))`
        if fn == "_mean_vals" and len(node.args) == 1 and isinstance(node.args[0], ast.ListComp) and len(node.args[0].generators) == 1:
            lc = node.args[0]
            gen = lc.generators[0]
            if isinstance(gen.target, ast.Name):
                kind, _ = self._match_j_iter(gen.iter, t_var)
                if kind == "full":
                    j_py = gen.target.id
                    jh = self._fresh_name(j_py)
                    elt_e = self._lower_with_j(
                        lc.elt, j_py, jh,
                        t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                    )
                    return ["attend", [jh], 0, ["real", elt_e]]

        # Pattern 9: `max(range(C), key=lambda c: sum(1 for j in rng if s[j] == c))` -> `(mode s)`
        if fn == "max" and len(node.args) == 1:
            kw_key = next((kw.value for kw in node.keywords if kw.arg == "key"), None)
            if (
                isinstance(node.args[0], ast.Call)
                and _call_name(node.args[0].func) == "range"
                and len(node.args[0].args) == 1
                and isinstance(kw_key, ast.Lambda)
                and len(kw_key.args.args) == 1
            ):
                cv = kw_key.args.args[0].arg
                c_bound = self._lower_pos_expr(node.args[0].args[0], t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs)
                cv_sh = self._fresh_name(cv)
                body_e = self._lower_with_local(
                    kw_key.body, cv, cv_sh,
                    t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs,
                )
                return ["argmax", ["vec-of", [cv_sh, c_bound], body_e]]

        return None

    def _build_ranged_attend(
        self,
        kind: str,
        lo_ast: ast.AST | None,
        jh: str,
        sc_e: Any,
        vl_e: Any,
        def_e: Any | None,
        t_var: str | None,
        tok_var: str | None,
        local_env: dict[str, Any],
        j_map: dict[str, str],
        attend_pairs: dict[tuple[str, str], tuple[str, Any, Any]],
    ) -> Any:
        cp = self._cur_pos()
        if kind == "strict_past":
            sc_e = ["if", ["<", ["at", jh, cp], cp], sc_e, float("-inf")]
        elif kind == "window":
            assert lo_ast is not None
            lo_e = self._lower_pos_expr(lo_ast, t_var=t_var, tok_var=tok_var, local_env=local_env, j_map=j_map, attend_pairs=attend_pairs)
            sc_e = ["if", ["between?", lo_e, ["at", jh, cp], cp], sc_e, float("-inf")]
        out: list[Any] = ["attend", [jh], sc_e, vl_e]
        if def_e is not None:
            out.append(def_e)
        return out


# --- Source / Decorator extraction & Public entry points -----------------------------------------


def _extract_decorator_spec(fn_node: ast.FunctionDef, consts: dict[str, Any]) -> dict[str, Any]:
    for dec in fn_node.decorator_list:
        if isinstance(dec, ast.Call) and _call_name(dec.func) in ("shrdlu_program", "transpile.shrdlu_program"):
            spec: dict[str, Any] = {}
            for kw in dec.keywords:
                if kw.arg is not None:
                    try:
                        spec[kw.arg] = _eval_const(kw.value, consts)
                    except _NotConst:
                        raise TranspileError(
                            f"@shrdlu_program argument `{kw.arg}` must be a compile-time constant",
                            lineno=kw.value.lineno,
                        )
            return spec
    return {}


def _select_target_function(mod: ast.Module) -> ast.FunctionDef:
    funcs = [node for node in mod.body if isinstance(node, ast.FunctionDef)]
    if not funcs:
        raise TranspileError("no top-level `def` function found to transpile")
    for fn in funcs:
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Call) and _call_name(dec.func) in ("shrdlu_program", "transpile.shrdlu_program"):
                return fn
    for preferred in ("run", "step_stream"):
        for fn in funcs:
            if fn.name == preferred:
                return fn
    return funcs[-1]


def transpile(
    source: str | Callable[..., Any],
    *,
    arch: str | None = None,
    n: int | None = None,
    vocab: int | None = None,
    out: int | str | tuple[Any, ...] | list[Any] | None = None,
    out_none: bool | None = None,
    readout: str | None = None,
    bidirectional: bool | None = None,
    ape: bool | None = None,
    blocks: tuple[int, int] | None = None,
    tokenizer: str | None = None,
    val: bool | None = None,
    simplify: bool = True,
    vocab_size: int | None = None,
) -> shrdlu.Program:
    """Lower a Python function or source string into a validated shrdlu v4 `shrdlu.Program`."""
    runtime_spec: dict[str, Any] = {}
    consts: dict[str, Any] = {}

    if callable(source):
        runtime_spec = dict(getattr(source, "_shrdlu_spec", {}) or {})
        try:
            cv = inspect.getclosurevars(source)
            for k, v in {**cv.globals, **cv.nonlocals}.items():
                if isinstance(v, (int, float, bool, str, type(None), tuple, list, set, frozenset, dict)):
                    consts[k] = v
        except Exception:
            pass
        cached_src = getattr(source, "_shrdlu_source", None)
        if isinstance(cached_src, str):
            src_text = textwrap.dedent(cached_src)
        else:
            try:
                src_text = textwrap.dedent(inspect.getsource(source))
            except (OSError, TypeError) as exc:
                raise TranspileError(f"could not inspect source of callable {source!r}: {exc}") from exc
    elif isinstance(source, str):
        src_text = textwrap.dedent(source)
    else:
        raise TranspileError(f"expected Python source string or callable, got {type(source).__name__}")

    try:
        mod = ast.parse(src_text)
    except SyntaxError as exc:
        raise TranspileError(f"Python syntax error: {exc.msg}", lineno=exc.lineno) from exc

    # Evaluate module-level constant bindings
    for stmt in mod.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                consts[stmt.targets[0].id] = _eval_const(stmt.value, consts)
            except _NotConst:
                pass
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            try:
                consts[stmt.target.id] = _eval_const(stmt.value, consts)
            except _NotConst:
                pass

    fn_node = _select_target_function(mod)
    ast_spec = _extract_decorator_spec(fn_node, consts)

    # Merge metadata: defaults < AST decorator < runtime decorator < explicit kwargs
    spec: dict[str, Any] = {
        "arch": "hybrid",
        "n": 8,
        "vocab": None,
        "out": 2,
        "out_none": False,
        "readout": "all",
        "bidirectional": False,
        "ape": False,
        "blocks": None,
        "tokenizer": None,
        "val": False,
    }
    spec.update(ast_spec)
    spec.update(runtime_spec)
    for k, v in (
        ("arch", arch),
        ("n", n),
        ("vocab", vocab),
        ("out_none", out_none),
        ("readout", readout),
        ("bidirectional", bidirectional),
        ("ape", ape),
        ("blocks", blocks),
        ("tokenizer", tokenizer),
        ("val", val),
    ):
        if v is not None:
            spec[k] = v
    if out is not None:
        spec["out"] = out
        spec.pop("out_kind", None)
        spec.pop("out_labels", None)

    # Reject removed v3 flags cleanly
    for legacy_flag in ("causal", "nope"):
        if legacy_flag in spec:
            raise TranspileError(
                f"flag `{legacy_flag}` was removed in shrdlu v4 (all arches default to causal NoPE; use `bidirectional`/`ape` on btga)",
                lineno=fn_node.lineno,
            )

    eff_arch = str(spec["arch"])
    if eff_arch not in shrdlu.ARCHES:
        raise TranspileError(f"unsupported arch {eff_arch!r}; expected one of {shrdlu.ARCHES}", lineno=fn_node.lineno)
    eff_bidir = bool(spec.get("bidirectional", False))
    eff_ape = bool(spec.get("ape", False))
    if eff_arch != "btga" and (eff_bidir or eff_ape):
        raise TranspileError(
            f"`bidirectional` and `ape` are only allowed on btga, not {eff_arch!r}",
            lineno=fn_node.lineno,
        )
    eff_readout = str(spec["readout"])
    if eff_readout not in ("all", "last"):
        raise TranspileError(f"readout must be 'all' or 'last', got {eff_readout!r}", lineno=fn_node.lineno)

    eff_tok = spec.get("tokenizer")
    eff_vocab = None if (spec.get("val") or eff_tok is not None or spec.get("vocab") is None) else int(spec["vocab"])
    eff_blocks = tuple(int(z) for z in spec["blocks"]) if spec.get("blocks") is not None else None

    if "out_kind" in spec and "out_labels" in spec and out is None:
        out_dim = spec["out"]
        out_kind = spec["out_kind"]
        out_labels = tuple(spec["out_labels"])
    else:
        raw_out = None if (eff_tok is not None and "out" not in ast_spec and "out" not in runtime_spec and out is None) else spec["out"]
        try:
            out_dim, out_kind, out_labels = _normalize_out_spec(raw_out, bool(spec.get("out_none", False)), eff_tok)
        except ValueError as exc:
            raise TranspileError(str(exc), lineno=fn_node.lineno) from exc

    tp = _Transpiler(
        fn_node,
        consts=consts,
        arch=eff_arch,
        n=int(spec["n"]),
        vocab=eff_vocab,
        out=out_dim,
        out_kind=out_kind,
        out_labels=out_labels,
        readout=eff_readout,
        bidirectional=eff_bidir,
        ape=eff_ape,
        blocks=eff_blocks,
        tokenizer=eff_tok,
    )
    prog = tp.transpile()
    check_v = vocab_size if vocab_size is not None else (1024 if eff_tok else None)
    issues = shrdlu.check_program(prog, vocab_size=check_v)
    if issues:
        raise TranspileError("transpiled shrdlu v4 failed validation: " + "; ".join(issues), lineno=fn_node.lineno)

    if simplify:
        prog = shrdlu_opt.simplify_shrdlu(prog)
        issues2 = shrdlu.check_program(prog, vocab_size=check_v)
        if issues2:
            raise TranspileError("simplified shrdlu v4 failed validation: " + "; ".join(issues2), lineno=fn_node.lineno)
    return prog


def transpile_to_text(source: str | Callable[..., Any], **kwargs: Any) -> str:
    """Transpile Python to a prettified shrdlu v4 `.shrdlu` source string."""
    prog = transpile(source, **kwargs)
    return shrdlu_opt.prettify_shrdlu(prog)


def compile_python(source: str | Callable[..., Any], **kwargs: Any) -> tuple[shrdlu.Program, asm.Listing]:
    """Transpile Python to `shrdlu.Program` and compile it directly to an `etaoin` `asm.Listing`."""
    prog = transpile(source, **kwargs)
    lst = compile_mod.compile_program(prog)
    return prog, lst
