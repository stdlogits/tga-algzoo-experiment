"""Python -> shrdlu AST transpiler (`docs/transpiler.md`).

Lowers a bounded, statically analyzable subset of Python (via `ast`) into a validated
`shrdlu.Program`, which `compile.compile_program` and `asm.assemble` turn directly into
working `btga`, `hybrid`, or `bgdn` weights.

Unsupported unbounded constructs (`while`, recursion, dynamic list mutation, nested dicts,
dynamic runtime division, `try`/`class`/`yield`/etc.) fail fast with `TranspileError`
carrying `.lineno` and a crisp explanation.
"""

from __future__ import annotations

import ast
import copy
import inspect
import math
import re
import textwrap
from bisect import bisect_right as _bisect_right
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import asm, compile as compile_mod, shrdlu, shrdlu_opt
from .tasks import _S3_TABLE

# --- Public exception, decorator, and runtime helpers --------------------------------------------


class TranspileError(ValueError):
    """Raised when a Python construct cannot lower to a bounded-depth bTGA/bGDN circuit."""

    def __init__(self, message: str, *, lineno: int | None = None) -> None:
        self.lineno = lineno
        self.reason = message
        full = f"line {lineno}: {message}" if lineno is not None else message
        super().__init__(full)


@dataclass(frozen=True)
class Rule:
    """Declarative soft-evidence scoring rule for `(combine ...)`."""

    pred: Any
    targets: Any
    weight: float = 1.0


def shrdlu_program(
    *,
    arch: str = "hybrid",
    n: int = 8,
    vocab: int | None = None,
    out: int = 2,
    readout: str = "all",
    causal: bool | None = None,
    nope: bool | None = None,
    tokenizer: str | None = None,
    val: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator attaching shrdlu compilation metadata to a runnable Python function."""
    if arch not in shrdlu.ARCHES:
        raise ValueError(f"arch must be one of {shrdlu.ARCHES}, got {arch!r}")
    if readout not in ("all", "last"):
        raise ValueError(f"readout must be 'all' or 'last', got {readout!r}")
    eff_causal = (arch in ("hybrid", "bgdn")) if causal is None else bool(causal)
    eff_nope = (arch in ("hybrid", "bgdn")) if nope is None else bool(nope)
    if arch in ("hybrid", "bgdn"):
        eff_causal = True
        eff_nope = True

    spec = {
        "arch": arch,
        "n": int(n),
        "vocab": None if val else vocab,
        "out": int(out),
        "readout": readout,
        "causal": eff_causal,
        "nope": eff_nope,
        "tokenizer": tokenizer,
    }

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, "_shrdlu_spec", dict(spec))
        return fn

    return _decorator


# --- Directly runnable Python helpers matching shrdlu primitives ---------------------------------

_S3_LIST = _S3_TABLE.tolist()


def s3_mul(a: int, b: int) -> int:
    """Composition in the symmetric group S_3 (indices 0..5)."""
    return int(_S3_LIST[int(a)][int(b)])


def d4_mul(a: int, b: int) -> int:
    """Composition in the dihedral group D_4 (indices 0..7)."""
    ra, fa = int(a) % 4, int(a) // 4
    rb, fb = int(b) % 4, int(b) // 4
    if fb == 0:
        return fa * 4 + (ra + rb) % 4
    return (1 - fa) * 4 + (rb - ra) % 4


def z2_add(a: int, b: int) -> int:
    """Addition modulo 2."""
    return (int(a) + int(b)) % 2


def opaque_hole(*args: Any, **kwargs: Any) -> float:
    """Honest placeholder for an unlifted sub-circuit `(?)`."""
    return 0.0


def apply_rules(
    logits: dict[Any, float],
    rules: Sequence[Rule],
    tok: Any = None,
) -> dict[Any, float]:
    """Apply declarative `Rule(pred, targets, weight)` entries to a `logits` dict."""
    for rule in rules:
        pred = rule.pred
        if callable(pred):
            active = bool(pred(tok))
        elif isinstance(pred, (set, frozenset, list, tuple)):
            active = tok in pred
        elif isinstance(pred, bool):
            active = pred
        else:
            active = tok == pred
        if not active:
            continue
        tgts = rule.targets if isinstance(rule.targets, (list, tuple, set, frozenset)) else (rule.targets,)
        for tgt in tgts:
            logits[tgt] = logits.get(tgt, 0.0) + float(rule.weight)
    return logits


def scale_temp(logits: dict[Any, float], temp: float) -> dict[Any, float]:
    """Divide all entries of a `logits` dict by positive temperature `temp`."""
    t = max(float(temp), 1e-6)
    return {k: v / t for k, v in logits.items()}


def hist_of(seq: Sequence[Any], *, causal: bool = False) -> list[float]:
    """Per-position fraction of positions matching `seq[t]`."""
    n = len(seq)
    if causal:
        return [sum(1 for j in range(t + 1) if seq[j] == seq[t]) / (t + 1) for t in range(n)]
    return [sum(1 for j in range(n) if seq[j] == seq[t]) / n for t in range(n)]


def one_hot(seq: Sequence[int], domain: int | None = None) -> list[list[float]]:
    """One-hot lift of a discrete integer sequence."""
    k = int(domain) if domain is not None else (max((int(v) for v in seq), default=0) + 1)
    return [[1.0 if i == int(v) else 0.0 for i in range(k)] for v in seq]


def mean(seq: Sequence[Any], *, causal: bool = False) -> list[Any]:
    """Uniform mean over the sequence (or causal prefix when `causal=True`)."""
    n = len(seq)
    if n == 0:
        return []
    is_vec = isinstance(seq[0], (list, tuple))
    if causal:
        out: list[Any] = []
        if is_vec:
            k = len(seq[0])
            acc = [0.0] * k
            for t, v in enumerate(seq):
                for c in range(k):
                    acc[c] += float(v[c])
                out.append([a / (t + 1) for a in acc])
        else:
            acc_s = 0.0
            for t, v in enumerate(seq):
                acc_s += float(v)
                out.append(acc_s / (t + 1))
        return out
    if is_vec:
        k = len(seq[0])
        avg = [sum(float(v[c]) for v in seq) / n for c in range(k)]
        return [list(avg) for _ in range(n)]
    avg_s = sum(float(v) for v in seq) / n
    return [avg_s for _ in range(n)]


def cumsum_vec(vecs: Sequence[Sequence[float]]) -> list[list[float]]:
    """Cumulative sum along vector coordinates at each position."""
    out: list[list[float]] = []
    for v in vecs:
        acc = 0.0
        row = []
        for x in v:
            acc += float(x)
            row.append(acc)
        out.append(row)
    return out


def argmax_vec(vecs: Sequence[Sequence[float]]) -> list[int]:
    """Index of the largest coordinate at each position."""
    return [max(range(len(v)), key=lambda i: v[i]) for v in vecs]


def argmin_vec(vecs: Sequence[Sequence[float]]) -> list[int]:
    """Index of the smallest coordinate at each position."""
    return [min(range(len(v)), key=lambda i: v[i]) for v in vecs]


def quantize(val: float, kmax: int) -> int:
    """Discretize `val` into `0..kmax` at half-integer cutpoints `0.5, 1.5, ..., kmax - 0.5`."""
    return _bisect_right([i + 0.5 for i in range(int(kmax))], float(val))


def prefix_or(flags: Sequence[Any]) -> list[bool]:
    """Causal prefix OR over boolean flags."""
    seen = False
    out: list[bool] = []
    for f in flags:
        seen = seen or bool(f)
        out.append(seen)
    return out


def gather(addrs: Sequence[int], seq: Sequence[Any]) -> list[Any]:
    """Gather `seq[addrs[t]]` at each position `t`."""
    return [seq[int(a)] for a in addrs]


def rank_soft(xs: Sequence[float], *, causal: bool = False, tau: float = 0.01) -> list[float]:
    """Soft rank estimate (0 = largest, 1 = 2nd largest, ...)."""
    n = len(xs)
    out: list[float] = []
    for i in range(n):
        hi = i + 1 if causal else n
        s = 0.0
        for j in range(hi):
            if j == i:
                continue
            d = (float(xs[j]) - float(xs[i])) / tau
            if d >= 0:
                s += 1.0 / (1.0 + math.exp(-min(d, 500.0)))
            else:
                e = math.exp(max(d, -500.0))
                s += e / (1.0 + e)
        out.append(s)
    return out


def last_where(
    preds: Sequence[Any], vals: Sequence[Any], default: Any = None, *, causal: bool = True
) -> list[Any]:
    """Fetch `vals[j]` at the largest `j` (with `j <= t` if causal) where `preds[j]` holds."""
    n = len(preds)
    out: list[Any] = []
    for t in range(n):
        hi = t + 1 if causal else n
        found = default
        for j in range(hi):
            if preds[j]:
                found = vals[j]
        out.append(found)
    return out


def first_where(
    preds: Sequence[Any], vals: Sequence[Any], default: Any = None, *, causal: bool = True
) -> list[Any]:
    """Fetch `vals[j]` at the smallest `j` (with `j <= t` if causal) where `preds[j]` holds."""
    n = len(preds)
    out: list[Any] = []
    for t in range(n):
        hi = t + 1 if causal else n
        found = default
        for j in range(hi):
            if preds[j]:
                found = vals[j]
                break
        out.append(found)
    return out


# --- Internal symbolic representations -----------------------------------------------------------

_FORBIDDEN_LIST_METHODS = frozenset({"extend", "pop", "insert", "remove", "sort", "reverse"})
_GROUP_OP_RE = re.compile(r"^(s3|d4)_mul$|^z(\d+)_add$")
_GROUP_TBL_RE = re.compile(r"^(S3|D4)_MUL$|^Z(\d+)_ADD$")
_HW_NAME_RE = re.compile(r"^(?:L\d+|OV|MLP|ALPHA|BETA)$")
_SYM_NAMES = frozenset({"broken", "open", "balanced", "none"})
_RESERVED_SHRDLU = frozenset(shrdlu._CORE_HEADS) | {
    "in", "x", "n", "pos", "uniform", "else", "out",
    "even?", "odd?", "sq", "diff", "quantize", "prefix-sum", "step-index",
    "reset-count", "latch", "latch~", "mean", "frac", "hist-of", "causal-count",
    "high-pass~", "cov~", "exclude-self", "<>~", "exists?", "prefix-or",
    "prefix-or~", "in?", "attend", "attend~", "-attend", "-attend~",
    "gather", "argmax-of", "argmin-of", "max-of", "max~", "first-where",
    "last-where", "scan",
}


class _NotConst(Exception):
    pass


@dataclass(frozen=True)
class _Prev:
    """Symbolic placeholder for the pre-iteration value `s_{t-1}` of a loop-carried variable."""

    name: str


@dataclass(frozen=True)
class _StreamVar:
    """Wrapper noting that a shrdlu expression represents a stream with optional metadata."""

    expr: Any
    is_vec: bool = False
    is_logits: bool = False
    is_bool: bool = False


@dataclass
class _KvWrite:
    cond: Any  # shrdlu bool expr (or "#t")
    key: Any
    val: Any
    lineno: int | None = None


@dataclass
class _KvRead:
    placeholder: str
    query: Any
    default: Any  # None -> no 4th arg; "'none" -> explicit 'none; other -> expr
    read_before_write: bool
    lineno: int | None = None


@dataclass
class _KvState:
    name: str
    decay: float = 1.0
    writes: list[_KvWrite] = field(default_factory=list)
    reads: list[_KvRead] = field(default_factory=list)
    has_written_so_far: bool = False


@dataclass
class _LogitsState:
    base: Any | None = None
    rules: list[Any] = field(default_factory=list)
    temp: Any | None = None
    out_var: str | None = None

    def copy(self) -> _LogitsState:
        return _LogitsState(
            base=copy.deepcopy(self.base),
            rules=copy.deepcopy(self.rules),
            temp=copy.deepcopy(self.temp),
            out_var=self.out_var,
        )

    def to_expr(self) -> Any:
        items: list[Any] = []
        if self.base is not None:
            items.append(self.base)
        items.extend(self.rules)
        if not items:
            items.append(["?", ["in", "in"], ["out", "logits"]])
        expr: Any = ["combine", *items]
        if self.temp is not None:
            expr = ["scale-temp", expr, self.temp]
        return expr


# --- Constant evaluator --------------------------------------------------------------------------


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
        if isinstance(node.op, ast.Invert):
            return ~v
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
        base = _eval_const(node.value, consts)
        idx = _eval_const(node.slice, consts)
        return base[idx]
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        gen = node.generators[0]
        if gen.is_async or not isinstance(gen.target, ast.Name):
            raise _NotConst("comp")
        it = _eval_const(gen.iter, consts)
        res = []
        for item in it:
            sub = dict(consts)
            sub[gen.target.id] = item
            if all(_eval_const(cond, sub) for cond in gen.ifs):
                res.append(_eval_const(node.elt, sub))
        return res
    if isinstance(node, ast.Call):
        fn_name = _call_name(node.func)
        if fn_name in ("frozenset", "set", "tuple", "list"):
            if not node.args and not node.keywords:
                return {"frozenset": frozenset, "set": set, "tuple": tuple, "list": list}[fn_name]()
            if len(node.args) == 1 and not node.keywords:
                arg = _eval_const(node.args[0], consts)
                return {"frozenset": frozenset, "set": set, "tuple": tuple, "list": list}[fn_name](arg)
            raise _NotConst(fn_name)
        if fn_name == "range" and not node.keywords:
            r_args = [int(_eval_const(a, consts)) for a in node.args]
            return tuple(range(*r_args))
        if fn_name == "Rule":
            args = [_eval_const(a, consts) for a in node.args]
            kw = {k.arg: _eval_const(k.value, consts) for k in node.keywords if k.arg is not None}
            return Rule(*args, **kw)
        if fn_name in ("abs", "min", "max", "len", "int", "float", "bool") and not node.keywords:
            c_args = [_eval_const(a, consts) for a in node.args]
            builtins_map = {
                "abs": abs, "min": min, "max": max, "len": len,
                "int": int, "float": float, "bool": bool,
            }
            return builtins_map[fn_name](*c_args)
    raise _NotConst(type(node).__name__)


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _call_name(func.value)
        if base is not None:
            return f"{base}.{func.attr}"
        return func.attr
    return None


def _is_const_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _clean_num(val: float | int) -> int | float:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    f = float(val)
    if abs(f - round(f)) < 1e-9 and abs(f) < 1e9:
        return int(round(f))
    return round(f, 6)


# --- AST & shrdlu expression helpers -------------------------------------------------------------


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
        if expr.name in mapping:
            return copy.deepcopy(mapping[expr.name])
        return expr
    if isinstance(expr, list):
        return [_replace_prev(e, mapping) for e in expr]
    return expr


def _replace_ident(expr: Any, mapping: dict[str, Any]) -> Any:
    if isinstance(expr, str):
        if expr in mapping:
            return copy.deepcopy(mapping[expr])
        return expr
    if isinstance(expr, list):
        if not expr:
            return expr
        h = expr[0]
        if h == "quote":
            return expr
        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            return ["in?", _replace_ident(expr[1], mapping), copy.deepcopy(expr[2])]
        if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
            sub = {k: v for k, v in mapping.items() if k not in expr[1]}
            return ["lambda", list(expr[1]), *(_replace_ident(b, sub) for b in expr[2:])]
        return [h, *(_replace_ident(e, mapping) for e in expr[1:])]
    return expr


def _uses_ident(expr: Any, target: str) -> bool:
    if isinstance(expr, str):
        return expr == target
    if isinstance(expr, list):
        if not expr:
            return False
        h = expr[0]
        if h == "quote":
            return False
        if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list) and target in expr[1]:
            return False
        return any(_uses_ident(e, target) for e in expr[1:])
    return False


def _make_shift(k: int, expr: Any, pad: Any = None) -> Any:
    """Build `(shift k expr [pad])`, folding nested shifts when pads are default."""
    if k <= 0:
        return expr
    if (
        pad is None
        and isinstance(expr, list)
        and len(expr) == 3
        and expr[0] == "shift"
        and _is_const_num(expr[1])
    ):
        return ["shift", int(expr[1]) + k, expr[2]]
    if pad is None or pad == "'none":
        return ["shift", k, expr]
    if pad == 0 or pad == 0.0:
        return ["shift", k, expr]
    return ["shift", k, expr, pad]


def _negate_bool(expr: Any) -> Any:
    if expr == "#t":
        return "#f"
    if expr == "#f":
        return "#t"
    if isinstance(expr, list) and len(expr) == 2 and expr[0] == "not":
        return expr[1]
    if isinstance(expr, list) and len(expr) == 3:
        flip = {"=": "<>", "<>": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}
        if expr[0] in flip:
            return [flip[expr[0]], expr[1], expr[2]]
    return ["not", expr]


def _conjoin(conds: list[Any]) -> Any:
    flat: list[Any] = []
    for c in conds:
        if c == "#t":
            continue
        if c == "#f":
            return "#f"
        if isinstance(c, list) and c and c[0] == "and":
            flat.extend(c[1:])
        else:
            flat.append(c)
    if not flat:
        return "#t"
    if len(flat) == 1:
        return flat[0]
    return ["and", *flat]


def _simplify_add(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a + b)
    if a == 0 or a == 0.0:
        return b
    if b == 0 or b == 0.0:
        return a
    return ["+", a, b]


def _simplify_sub(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a - b)
    if b == 0 or b == 0.0:
        return a
    if a == 0 or a == 0.0:
        return ["-", b]
    return ["-", a, b]


def _simplify_mul(a: Any, b: Any) -> Any:
    if _is_const_num(a) and _is_const_num(b):
        return _clean_num(a * b)
    if a == 0 or a == 0.0 or b == 0 or b == 0.0:
        return 0
    if a == 1 or a == 1.0:
        return b
    if b == 1 or b == 1.0:
        return a
    if _is_const_num(a) and not _is_const_num(b):
        return ["*", b, _clean_num(a)]
    return ["*", a, b]


def _extract_affine(expr: Any, var_name: str) -> tuple[Any, Any] | None:
    """Decompose `expr` as `decay * _Prev(var_name) + addend`, or return None if nonlinear."""
    if isinstance(expr, _Prev):
        if expr.name == var_name:
            return (1, 0)
        return (0, expr)
    if not _contains_prev(expr, var_name):
        return (0, expr)
    if not isinstance(expr, list) or not expr:
        return None
    h = expr[0]
    if h == "+":
        d_acc: Any = 0
        b_acc: Any = 0
        for arg in expr[1:]:
            sub = _extract_affine(arg, var_name)
            if sub is None:
                return None
            d_acc = _simplify_add(d_acc, sub[0])
            b_acc = _simplify_add(b_acc, sub[1])
        return (d_acc, b_acc)
    if h == "-":
        if len(expr) == 2:
            sub = _extract_affine(expr[1], var_name)
            if sub is None:
                return None
            return (_simplify_sub(0, sub[0]), _simplify_sub(0, sub[1]))
        if len(expr) == 3:
            s1 = _extract_affine(expr[1], var_name)
            s2 = _extract_affine(expr[2], var_name)
            if s1 is None or s2 is None:
                return None
            return (_simplify_sub(s1[0], s2[0]), _simplify_sub(s1[1], s2[1]))
        return None
    if h == "*" and len(expr) >= 3:
        # Fold left-to-right; at most one factor may contain _Prev(var_name).
        d_cur: Any = 0
        b_cur: Any = 1
        for arg in expr[1:]:
            has_arg = _contains_prev(arg, var_name)
            has_cur = d_cur != 0
            if has_arg and has_cur:
                return None
            if has_arg:
                sub = _extract_affine(arg, var_name)
                if sub is None:
                    return None
                d_cur = _simplify_mul(b_cur, sub[0])
                b_cur = _simplify_mul(b_cur, sub[1])
            else:
                d_cur = _simplify_mul(d_cur, arg)
                b_cur = _simplify_mul(b_cur, arg)
        return (d_cur, b_cur)
    if h == "/" and len(expr) == 3 and not _contains_prev(expr[2], var_name):
        sub = _extract_affine(expr[1], var_name)
        if sub is None:
            return None
        d_out = 0 if sub[0] == 0 else ["/", sub[0], expr[2]]
        b_out = 0 if sub[1] == 0 else ["/", sub[1], expr[2]]
        return (d_out, b_out)
    if h == "if" and len(expr) == 4 and not _contains_prev(expr[1], var_name):
        st = _extract_affine(expr[2], var_name)
        sf = _extract_affine(expr[3], var_name)
        if st is None or sf is None:
            return None
        c = expr[1]
        d_out = st[0] if st[0] == sf[0] else ["if", c, st[0], sf[0]]
        b_out = st[1] if st[1] == sf[1] else ["if", c, st[1], sf[1]]
        return (d_out, b_out)
    if h == "cond" and len(expr) >= 2:
        d_cls: list[Any] = []
        b_cls: list[Any] = []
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


def _strip_not_none_guard(cond: Any, target_expr: Any) -> Any:
    """Strip redundant `(<> target 'none)` and `(>= target 0)` conjuncts when target is none-safe discrete."""
    def _is_redundant(c: Any) -> bool:
        if c == ["<>", target_expr, "'none"] or c == ["<>", "'none", target_expr]:
            return True
        if c == [">=", target_expr, 0] or c == ["<=", 0, target_expr]:
            return True
        return False

    if _is_redundant(cond):
        return "#t"
    if isinstance(cond, list) and cond and cond[0] == "and":
        kept = [c for c in cond[1:] if not _is_redundant(c)]
        if not kept:
            return "#t"
        if len(kept) == 1:
            return kept[0]
        return ["and", *kept]
    return cond


def _unwrap_clamp_expr(expr: Any) -> Any:
    """Unwrap `max(0, min(K, e))` or `min(K, max(0, e))` clamps emitted on bounded discrete tokens."""
    if isinstance(expr, list) and len(expr) == 3 and expr[0] == "max":
        other = expr[2] if expr[1] == 0 else (expr[1] if expr[2] == 0 else None)
        if isinstance(other, list) and len(other) == 3 and other[0] == "min":
            if _is_const_num(other[1]):
                return other[2]
            if _is_const_num(other[2]):
                return other[1]
    if isinstance(expr, list) and len(expr) == 3 and expr[0] == "min":
        other = expr[2] if _is_const_num(expr[1]) else (expr[1] if _is_const_num(expr[2]) else None)
        if isinstance(other, list) and len(other) == 3 and other[0] == "max":
            if other[1] == 0:
                return other[2]
            if other[2] == 0:
                return other[1]
    return expr


def _is_zero_vec_literal(val: Any) -> bool:
    return (
        isinstance(val, list)
        and len(val) >= 2
        and all(_is_const_num(v) and float(v) == 0.0 for v in val)
    )


def _is_soft_decay(decay_expr: Any) -> bool:
    if _is_const_num(decay_expr):
        f = float(decay_expr)
        return 0.0 < f < 1.0
    if isinstance(decay_expr, list) and decay_expr:
        h = decay_expr[0]
        if h == "if" and len(decay_expr) == 4:
            return _is_soft_decay(decay_expr[2]) or _is_soft_decay(decay_expr[3])
        if h == "-" and len(decay_expr) == 3 and decay_expr[1] == 1:
            return True
    return False


# --- Core AST Transpiler -------------------------------------------------------------------------


class _Transpiler:
    """Lowers a single Python `ast.FunctionDef` into a `shrdlu.Program`."""

    def __init__(
        self,
        fn_node: ast.FunctionDef,
        *,
        consts: dict[str, Any],
        ast_consts: dict[str, ast.AST] | None = None,
        arch: str,
        n: int,
        vocab: int | None,
        out: int,
        readout: str,
        causal: bool,
        nope: bool,
        tokenizer: str | None,
    ) -> None:
        self.fn_node = fn_node
        self.fn_name = fn_node.name
        self.consts = dict(consts)
        self.ast_consts = dict(ast_consts or {})
        self.arch = arch
        self.n = n
        self.vocab = vocab
        self.out = out
        self.readout = readout
        self.causal = causal
        self.nope = nope
        self.tokenizer = tokenizer
        self.input_stream = "in" if (vocab is not None or tokenizer is not None) else "x"

        # Sequence input parameter name (e.g. `tokens`, `x`, `seq`)
        args = fn_node.args.args
        if len(args) != 1:
            raise TranspileError(
                f"shrdlu function must take exactly 1 sequence argument, got {len(args)}",
                lineno=fn_node.lineno,
            )
        self.seq_param = args[0].arg

        # Top-level emitted shrdlu `define` bindings
        self.defines: list[list[Any]] = []
        self._defined_names: set[str] = set()
        self._gen_id = 0

        # Active environments:
        self.streams: dict[str, Any] = {self.seq_param: self.input_stream}
        self.vec_vars: set[str] = set()
        self.kernels: dict[str, Any] = {}
        self.store_vars: dict[str, str] = {}
        self.logits_stream_vars: set[str] = set()
        self.logits_vars: dict[str, _LogitsState] = {}
        self.init_scalars: dict[str, Any] = {}
        self.empty_lists: set[str] = set()
        self.empty_dicts: set[str] = set()
        self.len_vars: set[str] = set()

        # Loop context (set while lowering a streaming `for` loop)
        self._in_loop = False
        self._loop_idx_var: str | None = None
        self._loop_tok_var: str | None = None
        self._loop_collectors: dict[str, Any] = {}
        self._loop_kv_snapshots: dict[str, str] = {}
        self._loop_kv_states: dict[str, _KvState] = {}
        self._loop_logits_states: dict[str, _LogitsState] = {}
        self._loop_carried_inits: dict[str, Any] = {}
        self._loop_branch_depth: int = 0

    def _fresh_name(self, base: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]", "_", base).lstrip("_-").replace("_", "-")
        if not clean or clean[0].isdigit():
            clean = f"s-{clean}"
        if _HW_NAME_RE.match(clean):
            clean = f"v-{clean.lower()}"
        cand = clean
        while cand in self._defined_names or cand in _RESERVED_SHRDLU:
            self._gen_id += 1
            cand = f"{clean}-{self._gen_id}"
        self._defined_names.add(cand)
        return cand

    def _emit_define(self, py_name: str, expr: Any, *, rep: bool = False) -> str:
        if isinstance(expr, str) and expr in (self.input_stream, "pos", "n"):
            return expr
        sh_name = self._fresh_name(py_name)
        head = "define-rep" if rep else "define"
        self.defines.append([head, sh_name, expr])
        return sh_name

    # --- Static forbidden-construct scan ---

    def _precheck_ast(self, node: ast.AST) -> None:
        """Fail fast on inherently unbounded / unsupported Python syntax."""
        for child in ast.walk(node):
            if isinstance(child, ast.While):
                raise TranspileError(
                    "unbounded `while` loops cannot be lowered to a bounded-depth bTGA/bGDN circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                raise TranspileError(
                    "`try`/`except` blocks cannot be lowered to a bTGA/bGDN circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, ast.ClassDef):
                raise TranspileError(
                    "`class` definitions inside a shrdlu function are not supported",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.Yield, ast.YieldFrom)):
                raise TranspileError(
                    "generator `yield` cannot be lowered to a bTGA/bGDN circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.AsyncFor, ast.AsyncWith, ast.AsyncFunctionDef, ast.Await)):
                raise TranspileError(
                    "`async`/`await` constructs cannot be lowered to a bTGA/bGDN circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                raise TranspileError(
                    "`import` statements inside a shrdlu function are not supported",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.With, ast.Global, ast.Nonlocal, ast.Delete, ast.Raise)):
                raise TranspileError(
                    f"`{type(child).__name__}` statements cannot be lowered to a bTGA/bGDN circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, (ast.Break, ast.Continue)):
                raise TranspileError(
                    f"`{type(child).__name__.lower()}` inside loops breaks fixed-depth sequence execution",
                    lineno=child.lineno,
                )
            if isinstance(child, ast.FunctionDef) and child is not self.fn_node:
                raise TranspileError(
                    "nested `def` functions are not supported inside a shrdlu circuit",
                    lineno=child.lineno,
                )
            if isinstance(child, ast.Call):
                cname = _call_name(child.func)
                if cname == self.fn_name:
                    raise TranspileError(
                        f"recursive call to `{self.fn_name}` cannot be lowered to a bounded-depth circuit",
                        lineno=child.lineno,
                    )
                if isinstance(child.func, ast.Attribute) and child.func.attr in _FORBIDDEN_LIST_METHODS:
                    raise TranspileError(
                        f"dynamic list mutation `.{child.func.attr}()` cannot be lowered to a fixed-length stream",
                        lineno=child.lineno,
                    )

    # --- Literal / constant conversion ---

    def _const_to_shrdlu(self, val: Any, *, lineno: int | None = None) -> Any:
        if val is None:
            return "'none"
        if isinstance(val, bool):
            return "#t" if val else "#f"
        if _is_const_num(val):
            return _clean_num(val)
        if isinstance(val, str):
            if val.startswith("'") and len(val) > 1:
                return val
            if self.tokenizer is None and val in _SYM_NAMES:
                return f"'{val}"
            return asm.quote_str(val)
        raise TranspileError(f"unsupported constant literal {val!r}", lineno=lineno)

    def _const_collection_to_shrdlu(self, val: Any, *, lineno: int | None = None) -> list[Any]:
        if isinstance(val, (set, frozenset)):
            items = list(val)
            if all(_is_const_num(x) for x in items):
                items.sort()
            elif all(isinstance(x, str) for x in items):
                items.sort()
            return [self._const_to_shrdlu(x, lineno=lineno) for x in items]
        if isinstance(val, (list, tuple)):
            return [self._const_to_shrdlu(x, lineno=lineno) for x in val]
        raise TranspileError(f"expected constant collection, got {type(val).__name__}", lineno=lineno)

    # --- Top-level function lowering ---

    def transpile(self) -> shrdlu.Program:
        self._precheck_ast(self.fn_node)
        ret_expr: Any = None
        body_stmts = list(self.fn_node.body)
        # Skip docstring
        if (
            body_stmts
            and isinstance(body_stmts[0], ast.Expr)
            and isinstance(body_stmts[0].value, ast.Constant)
            and isinstance(body_stmts[0].value.value, str)
        ):
            body_stmts = body_stmts[1:]

        for stmt in body_stmts:
            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise TranspileError("shrdlu function must return a stream expression", lineno=stmt.lineno)
                ret_expr = self._lower_return(stmt.value)
                break
            self._lower_top_stmt(stmt)

        if ret_expr is None:
            raise TranspileError("shrdlu function must end with a `return` statement", lineno=self.fn_node.lineno)

        body: list[Any] = list(self.defines) + [ret_expr]
        # Collapse trivial tail `(define tmp expr) tmp` when `tmp` is only used as the return value.
        if (
            len(body) >= 2
            and isinstance(body[-1], str)
            and isinstance(body[-2], list)
            and len(body[-2]) == 3
            and body[-2][0] == "define"
            and body[-2][1] == body[-1]
        ):
            body = [*body[:-2], body[-2][2]]
        # Auto-synthesize `(define pos (step-index))` if `nope=True` and `pos` is used unbound!
        uses_pos = any(_uses_ident(form, "pos") for form in body)
        defines_pos = any(
            isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep") and form[1] == "pos"
            for form in self.defines
        )
        if uses_pos and self.nope and not defines_pos:
            if self.arch == "btga":
                raise TranspileError(
                    "position index `pos` cannot be synthesized on NoPE `btga` (set nope=False or arch='hybrid')",
                    lineno=self.fn_node.lineno,
                )
            body = [["define", "pos", ["step-index"]], *body]

        return shrdlu.Program(
            arch=self.arch,
            n=self.n,
            vocab=self.vocab,
            out=self.out,
            readout=self.readout,
            causal=self.causal,
            nope=self.nope,
            body=body,
            tokenizer=self.tokenizer,
        )

    def _lower_top_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Expr):
            # Allow standalone `opaque_hole(...)` or `apply_rules(logits, ...)`
            if isinstance(stmt.value, ast.Call):
                cname = _call_name(stmt.value.func)
                if cname == "apply_rules":
                    self._handle_apply_rules_call(stmt.value, self.streams, self.logits_vars, ["#t"])
                    return
                if cname == "opaque_hole":
                    return
                if isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr in ("append", "clear"):
                    raise TranspileError(
                        f"`.{stmt.value.func.attr}()` outside a sequence loop cannot be lowered to a fixed-length stream",
                        lineno=stmt.lineno,
                    )
            return

        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1:
                    raise TranspileError("chained multi-target assignments are not supported", lineno=stmt.lineno)
                target = stmt.targets[0]
                value = stmt.value
            else:
                target = stmt.target
                value = stmt.value
                if value is None:
                    return

            # Kernel tuple unpacking: `_kw, _kh = _hard_select(...)` / `_anti_select(...)` / `_soft_select(...)` / `_lex_select(...)` / `_ema_weights(...)`
            if isinstance(target, ast.Tuple) and len(target.elts) == 2 and all(isinstance(e, ast.Name) for e in target.elts):
                ker = self._try_lower_kernel_call(value)
                if ker is not None:
                    self.kernels[target.elts[0].id] = ker
                    return
                raise TranspileError(
                    "tuple unpacking at function top level is only supported for attention kernel helpers",
                    lineno=stmt.lineno,
                )

            # Nested dict or top-level subscript mutation check
            if isinstance(target, ast.Subscript):
                self._lower_top_subscript_assign(target, value, stmt.lineno)
                return

            if not isinstance(target, ast.Name):
                raise TranspileError(
                    "only simple variable assignments are supported at function top level",
                    lineno=stmt.lineno,
                )
            var = target.id

            # `n = len(tokens)`
            if self._is_len_seq(value):
                self.len_vars.add(var)
                self.consts[var] = self.n
                self.streams[var] = "n"
                return

            # `pos = list(range(n))`
            if (
                isinstance(value, ast.Call)
                and _call_name(value.func) == "list"
                and len(value.args) == 1
                and isinstance(value.args[0], ast.Call)
                and _call_name(value.args[0].func) == "range"
                and len(value.args[0].args) == 1
                and self._is_denom_n(value.args[0].args[0])
            ):
                self.streams[var] = "pos"
                return

            # Broadcast `[expr] * n` (e.g. `mu = [_m1] * n`, `_mat = [any(_seq)] * n`, `_cseq = [None] * n`)
            if (
                isinstance(value, ast.BinOp)
                and isinstance(value.op, ast.Mult)
                and isinstance(value.left, ast.List)
                and len(value.left.elts) == 1
                and self._is_denom_n(value.right)
            ):
                elem_e = self._lower_expr(value.left.elts[0], self.streams, in_score=False)
                sh_nm = self._emit_define(var, elem_e) if isinstance(elem_e, list) else elem_e
                self.streams[var] = sh_nm
                return

            # Empty list `outputs = []`
            if isinstance(value, ast.List) and not value.elts:
                self.empty_lists.add(var)
                self.streams.pop(var, None)
                return

            # Empty dict `mem = {}` or `logits = {}`
            if isinstance(value, ast.Dict) and not value.keys:
                self.empty_dicts.add(var)
                self.logits_vars[var] = _LogitsState()
                self.streams.pop(var, None)
                return

            # `defaultdict(float)`
            if isinstance(value, ast.Call) and _call_name(value.func) in ("defaultdict", "collections.defaultdict"):
                self.empty_dicts.add(var)
                self.logits_vars[var] = _LogitsState()
                self.streams.pop(var, None)
                return

            # `logits = dict(draft)` / `draft.copy()`
            if isinstance(value, ast.Call) and _call_name(value.func) == "dict" and len(value.args) == 1:
                arg = value.args[0]
                if isinstance(arg, ast.Name) and (arg.id in self.logits_vars or arg.id in self.streams):
                    base_e = self.logits_vars[arg.id].to_expr() if arg.id in self.logits_vars else self.streams[arg.id]
                    base_name = self._emit_define(arg.id, base_e) if isinstance(base_e, list) else base_e
                    self.logits_vars[var] = _LogitsState(base=base_name)
                    return

            # Dict comprehension for temperature scaling `{k: v / T for k, v in logits.items()}`
            if isinstance(value, ast.DictComp):
                st = self._try_lower_dictcomp_temp(value, self.streams, self.logits_vars)
                if st is not None:
                    self.logits_vars[var] = st
                    self.streams[var] = st.to_expr()
                    return
                raise TranspileError("unsupported dict comprehension", lineno=stmt.lineno)

            # Check for compile-time constant literal (skip ListComp so `[t for t in range(n)]` stays a stream!)
            if not isinstance(value, ast.ListComp):
                try:
                    cval = _eval_const(value, self.consts)
                    if _is_zero_vec_literal(cval):
                        self.init_scalars[var] = 0.0
                        self.vec_vars.add(var)
                        self.streams[var] = 0
                        return
                    if isinstance(cval, (set, frozenset, tuple, list, Rule, dict)):
                        self.consts[var] = cval
                        return
                    self.init_scalars[var] = cval
                    self.consts[var] = cval
                    self.streams[var] = self._const_to_shrdlu(cval, lineno=stmt.lineno)
                    return
                except _NotConst:
                    pass

            # Otherwise it is a whole-sequence stream expression!
            expr, is_vec = self._lower_whole_seq_expr(value)
            if isinstance(expr, _LogitsState):
                self.logits_vars[var] = expr
                sh_nm = self._emit_define(var, expr.to_expr())
                self.streams[var] = sh_nm
                return
            sh_nm = self._emit_define(var, expr) if isinstance(expr, list) else expr
            self.streams[var] = sh_nm
            if is_vec:
                self.vec_vars.add(var)
            else:
                self.vec_vars.discard(var)
            self.empty_lists.discard(var)
            self.empty_dicts.discard(var)
            self.init_scalars.pop(var, None)
            self.consts.pop(var, None)
            return

        if isinstance(stmt, ast.For):
            self._lower_sequence_for(stmt)
            return

        if isinstance(stmt, ast.If):
            # Top-level `if` operating on `logits` or streams (e.g., non-loop rule scoring or SSA branch)
            self._lower_top_if(stmt, ["#t"])
            return

        raise TranspileError(
            f"unsupported top-level statement `{type(stmt).__name__}` in shrdlu function",
            lineno=stmt.lineno,
        )

    def _lower_top_subscript_assign(self, target: ast.Subscript, value: ast.AST, lineno: int | None) -> None:
        if isinstance(target.value, ast.Subscript):
            raise TranspileError(
                "nested dicts of unbounded depth cannot be lowered to a bGDN kv-store",
                lineno=lineno,
            )
        if isinstance(value, ast.Dict):
            raise TranspileError(
                "nested dicts of unbounded depth cannot be lowered to a bGDN kv-store",
                lineno=lineno,
            )
        if isinstance(target.value, ast.Name) and target.value.id in self.logits_vars:
            self._lower_logits_assign(
                target.value.id, target.slice, value, None, self.streams, self.logits_vars, ["#t"], lineno
            )
            return
        raise TranspileError(
            "arbitrary subscript assignment outside a causal loop cannot be lowered",
            lineno=lineno,
        )

    def _lower_top_if(self, stmt: ast.If, path_cond: list[Any]) -> None:
        cond = self._lower_expr(stmt.test, self.streams, in_score=False)
        true_path = [*path_cond, cond]
        false_path = [*path_cond, _negate_bool(cond)]

        # Check if this `if` updates a logits dict
        if self._stmt_touches_logits(stmt, self.logits_vars):
            for s in stmt.body:
                self._lower_logits_stmt(s, self.streams, self.logits_vars, true_path)
            for s in stmt.orelse:
                self._lower_logits_stmt(s, self.streams, self.logits_vars, false_path)
            return

        # Otherwise SSA phi-merge assigned stream variables
        env_before = dict(self.streams)
        env_t = dict(env_before)
        for s in stmt.body:
            self._lower_ssa_stmt(s, env_t)
        env_f = dict(env_before)
        for s in stmt.orelse:
            self._lower_ssa_stmt(s, env_f)
        changed = {k for k in (set(env_t) | set(env_f)) if env_t.get(k) != env_before.get(k) or env_f.get(k) != env_before.get(k)}
        for k in changed:
            vt = env_t.get(k)
            vf = env_f.get(k)
            if vt is None or vf is None:
                raise TranspileError(
                    f"variable `{k}` must be defined on both branches of `if`/`else`",
                    lineno=stmt.lineno,
                )
            self.streams[k] = self._merge_if_expr(cond, vt, vf)

    def _lower_ssa_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
            val_node = stmt.value
            if val_node is None or not isinstance(target, ast.Name):
                raise TranspileError("unsupported assignment inside branch", lineno=stmt.lineno)
            env[target.id] = self._lower_expr(val_node, env, in_score=False)
            return
        if isinstance(stmt, ast.If):
            c = self._lower_expr(stmt.test, env, in_score=False)
            et = dict(env)
            for s in stmt.body:
                self._lower_ssa_stmt(s, et)
            ef = dict(env)
            for s in stmt.orelse:
                self._lower_ssa_stmt(s, ef)
            for k in (set(et) | set(ef)):
                if et.get(k) != env.get(k) or ef.get(k) != env.get(k):
                    if k not in et or k not in ef:
                        raise TranspileError(f"variable `{k}` must be assigned on all branches", lineno=stmt.lineno)
                    env[k] = self._merge_if_expr(c, et[k], ef[k])
            return
        raise TranspileError(f"unsupported statement `{type(stmt).__name__}` in branch", lineno=stmt.lineno)

    @staticmethod
    def _merge_if_expr(cond: Any, t_val: Any, f_val: Any) -> Any:
        if t_val == f_val:
            return t_val
        if isinstance(f_val, list) and f_val and f_val[0] == "cond":
            return ["cond", [cond, t_val], *f_val[1:]]
        if isinstance(f_val, list) and len(f_val) == 4 and f_val[0] == "if":
            return ["cond", [cond, t_val], [f_val[1], f_val[2]], ["else", f_val[3]]]
        return ["if", cond, t_val, f_val]

    # --- Return lowering ---

    def _lower_return(self, node: ast.AST) -> Any:
        # Unwrap `int(round(expr))` / `int(expr)` / `float(expr)` on return
        while (
            isinstance(node, ast.Call)
            and _call_name(node.func) in ("int", "float", "round")
            and len(node.args) == 1
            and not node.keywords
        ):
            node = node.args[0]
        # `return outputs[-1]`
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.streams
        ):
            try:
                idx = _eval_const(node.slice, self.consts)
                if idx == -1 or idx == self.n - 1:
                    return self.streams[node.value.id]
            except _NotConst:
                pass
        # `return [expr for ...][-1]`
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.ListComp):
            try:
                idx = _eval_const(node.slice, self.consts)
                if idx == -1 or idx == self.n - 1:
                    expr, _ = self._lower_whole_seq_expr(node.value)
                    return expr.to_expr() if isinstance(expr, _LogitsState) else expr
            except _NotConst:
                pass
        if isinstance(node, ast.Name):
            if node.id in self.logits_vars and node.id not in self.streams:
                return self.logits_vars[node.id].to_expr()
            if node.id in self.streams:
                return self.streams[node.id]
        expr, _ = self._lower_whole_seq_expr(node)
        if isinstance(expr, _LogitsState):
            return expr.to_expr()
        return expr

    # --- Sequence `for` loop lowering (causal streaming + SSA + recurrence lifting) ---

    def _parse_seq_for_header(self, stmt: ast.For) -> tuple[str | None, str | None]:
        """Match `for t, tok in enumerate(tokens):`, `for tok in tokens:`, or `for t in range(len(tokens)):`."""
        it = stmt.iter
        tgt = stmt.target
        # `for t, tok in enumerate(tokens):`
        if isinstance(it, ast.Call) and _call_name(it.func) == "enumerate" and len(it.args) == 1:
            if isinstance(it.args[0], ast.Name) and it.args[0].id == self.seq_param:
                if isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2 and all(isinstance(e, ast.Name) for e in tgt.elts):
                    return (tgt.elts[0].id, tgt.elts[1].id)
                raise TranspileError("`enumerate(tokens)` target must unpack `(t, tok)`", lineno=stmt.lineno)
        # `for tok in tokens:`
        if isinstance(it, ast.Name) and it.id == self.seq_param:
            if isinstance(tgt, ast.Name):
                return (None, tgt.id)
        # `for t in range(len(tokens)):` or `for t in range(n):`
        if isinstance(it, ast.Call) and _call_name(it.func) == "range" and len(it.args) == 1:
            arg = it.args[0]
            if self._is_len_seq(arg) or (isinstance(arg, ast.Name) and arg.id in self.len_vars):
                if isinstance(tgt, ast.Name):
                    return (tgt.id, None)
            try:
                r_end = _eval_const(arg, self.consts)
                if r_end == self.n and isinstance(tgt, ast.Name):
                    return (tgt.id, None)
            except _NotConst:
                pass
        raise TranspileError(
            "sequence `for` loop must iterate over `tokens`, `enumerate(tokens)`, or `range(len(tokens))`",
            lineno=stmt.lineno,
        )

    def _lower_sequence_for(self, stmt: ast.For) -> None:
        if stmt.orelse:
            raise TranspileError("`for ... else` is not supported", lineno=stmt.lineno)
        idx_var, tok_var = self._parse_seq_for_header(stmt)

        # Detect which outer variables are written (mutated) inside the loop body -> loop-carried state!
        assigned_vars = self._collect_assigned_names(stmt.body)
        sub_written_dicts = self._collect_subscript_assigned_names(stmt.body)

        # Loop-carried scalar variables: initialized BEFORE the loop and assigned INSIDE the loop
        carried_inits: dict[str, Any] = {}
        for v in assigned_vars:
            if v in self.init_scalars:
                carried_inits[v] = self.init_scalars[v]

        # Loop-carried KV dicts: initialized to `{}` BEFORE the loop and subscript-assigned INSIDE the loop
        kv_states: dict[str, _KvState] = {}
        for d in sub_written_dicts:
            if d in self.empty_dicts:
                kv_states[d] = _KvState(name=d)

        # Prepare loop symbolic environment
        loop_env: dict[str, Any] = dict(self.streams)
        if idx_var is not None:
            loop_env[idx_var] = "pos"
        if tok_var is not None:
            loop_env[tok_var] = self.input_stream
        for v in carried_inits:
            loop_env[v] = _Prev(v)

        # Enter loop context
        self._in_loop = True
        self._loop_idx_var = idx_var
        self._loop_tok_var = tok_var
        self._loop_collectors = {}
        self._loop_kv_snapshots = {}
        self._loop_kv_states = kv_states
        self._loop_logits_states = {}
        self._loop_carried_inits = carried_inits
        self._loop_branch_depth = 0

        try:
            self._exec_loop_stmts(stmt.body, loop_env, ["#t"])
        finally:
            self._in_loop = False

        # --- Phase 1: Solve loop-carried scalar recurrences in topological order ---
        resolved_before: dict[str, Any] = {}
        resolved_after: dict[str, Any] = {}
        raw_recurrence_eqs: list[tuple[Any, Any]] = []
        prefix_sum_sources: dict[str, Any] = {}
        pending = {v: loop_env[v] for v in carried_inits}

        def _apply_raw_recs(e: Any) -> Any:
            for req, snm in raw_recurrence_eqs:
                if e == req:
                    return snm
            if isinstance(e, list):
                return [_apply_raw_recs(sub) for sub in e]
            return e

        progressed = True
        while pending and progressed:
            progressed = False
            for v in list(pending):
                raw_eq = pending[v]
                eq = _replace_prev(_apply_raw_recs(raw_eq), resolved_before)
                other_deps = _prev_names(eq) - {v}
                if other_deps:
                    continue
                after_e, before_e = self._solve_recurrence(v, eq, carried_inits[v], stmt.lineno)
                # Bind recurrent state if nontrivial and reused
                if isinstance(after_e, list) and after_e[0] in (
                    "accum", "accum~", "prefix-sum", "prefix-or", "reset-count", "latch", "latch~", "toggle", "scan-group"
                ):
                    sh_nm = self._emit_define(v, after_e)
                    resolved_after[v] = sh_nm
                    resolved_before[v] = _make_shift(1, sh_nm, pad=self._const_to_shrdlu(carried_inits[v]))
                    if after_e[0] == "prefix-sum" and len(after_e) == 2:
                        prefix_sum_sources[sh_nm] = after_e[1]
                    if _contains_prev(raw_eq, v):
                        raw_recurrence_eqs.append((raw_eq, sh_nm))
                else:
                    resolved_after[v] = after_e
                    resolved_before[v] = before_e
                del pending[v]
                progressed = True

        if pending:
            stuck = ", ".join(sorted(pending))
            raise TranspileError(
                f"coupled or cyclic recurrence on ({stuck}) cannot be lowered to a bounded-depth bGDN circuit",
                lineno=stmt.lineno,
            )

        def _replace_raw_rec(e: Any) -> Any:
            for raw_eq, sh_nm in raw_recurrence_eqs:
                if e == raw_eq:
                    return sh_nm
            if isinstance(e, list):
                return [_replace_raw_rec(sub) for sub in e]
            return e

        # --- Phase 2: Resolve loop-carried KV stores (`kv-store` + `kv-get`) ---
        kv_repl: dict[str, Any] = {}
        for dname, kvs in kv_states.items():
            if not kvs.writes:
                # Never written -> every lookup returns its default!
                for rd in kvs.reads:
                    kv_repl[rd.placeholder] = rd.default if rd.default is not None else "'none"
                continue

            # Build merged (k_expr, v_expr) from all conditional writes
            k_e: Any = "'none"
            v_e: Any = 0
            for w in reversed(kvs.writes):
                w_cond = _replace_prev(_replace_raw_rec(w.cond), resolved_before)
                w_key = _replace_prev(_replace_raw_rec(w.key), resolved_before)
                w_val = _replace_prev(_replace_raw_rec(w.val), resolved_before)
                eff_cond = _strip_not_none_guard(w_cond, w_key)
                if eff_cond == "#t":
                    k_e = w_key
                    v_e = w_val
                else:
                    k_e = w_key if k_e == "'none" and eff_cond == "#t" else ["if", eff_cond, w_key, k_e]
                    v_e = w_val if v_e == 0 else ["if", eff_cond, w_val, v_e]

            # Emit current-step store (for write-before-read), snapshotted store, and/or past-step store
            cur_store_name: str | None = None
            past_store_name: str | None = None
            is_snapshotted = dname in self._loop_kv_snapshots.values()
            if is_snapshotted:
                st_form = ["kv-store", k_e, v_e]
                if abs(kvs.decay - 1.0) > 1e-9:
                    st_form.append(_clean_num(kvs.decay))
                cur_store_name = self._emit_define(dname, st_form)
            for rd in kvs.reads:
                q_e = _replace_prev(_replace_raw_rec(rd.query), resolved_before)
                d_e = _replace_prev(_replace_raw_rec(rd.default), resolved_before) if rd.default is not None else None
                if rd.read_before_write:
                    if past_store_name is None:
                        st_form = ["kv-store", _make_shift(1, k_e), _make_shift(1, v_e)]
                        if abs(kvs.decay - 1.0) > 1e-9:
                            st_form.append(_clean_num(kvs.decay))
                        past_store_name = self._emit_define(dname, st_form)
                    st_ref = past_store_name
                else:
                    if cur_store_name is None:
                        st_form = ["kv-store", k_e, v_e]
                        if abs(kvs.decay - 1.0) > 1e-9:
                            st_form.append(_clean_num(kvs.decay))
                        cur_store_name = self._emit_define(dname, st_form)
                    st_ref = cur_store_name
                get_form = ["kv-get", st_ref, q_e] if d_e is None else ["kv-get", st_ref, q_e, d_e]
                kv_repl[rd.placeholder] = get_form

            for snap_col, snap_kv in self._loop_kv_snapshots.items():
                if snap_kv == dname and cur_store_name is not None:
                    self.store_vars[snap_col] = cur_store_name
                    self.streams[snap_col] = cur_store_name
                    self.empty_lists.discard(snap_col)

        def _fold_prefix_mean(e: Any) -> Any:
            if not isinstance(e, list) or not e:
                return e
            if e[0] == "__div_t1__" and len(e) == 2:
                inner = _fold_prefix_mean(e[1])
                if isinstance(inner, str) and inner in prefix_sum_sources:
                    return ["mean", copy.deepcopy(prefix_sum_sources[inner])]
                if isinstance(inner, list) and len(inner) == 2 and inner[0] == "prefix-sum":
                    return ["mean", inner[1]]
                raise TranspileError("division by `(t + 1)` is only supported on a causal prefix sum", lineno=stmt.lineno)
            return [e[0], *(_fold_prefix_mean(sub) for sub in e[1:])]

        # --- Phase 3: Finalize collected output stream & post-loop state bindings ---
        def _finalize(e: Any) -> Any:
            e = _replace_raw_rec(e)
            e = _replace_prev(e, resolved_before)
            if kv_repl:
                e = _replace_ident(e, kv_repl)
            return _fold_prefix_mean(e)

        for v, after_e in resolved_after.items():
            self.streams[v] = _finalize(after_e)
            self.init_scalars.pop(v, None)
            self.consts.pop(v, None)

        # Also export non-carried loop-local variables (e.g. `ans` assigned each step and returned after loop)
        for v in assigned_vars:
            if v in resolved_after or v == idx_var or v == tok_var:
                continue
            if v in self._loop_logits_states:
                lg_e = _finalize(self._loop_logits_states[v].to_expr())
                self.streams[v] = lg_e
                self.logits_vars[v] = self._loop_logits_states[v]
            elif v in loop_env:
                self.streams[v] = _finalize(loop_env[v])

        for col_name, raw_col_expr in self._loop_collectors.items():
            col_expr = _finalize(raw_col_expr)
            is_lg_col = isinstance(col_expr, list) and bool(col_expr) and col_expr[0] in ("combine", "scale-temp")
            sh_nm = self._emit_define(col_name, col_expr) if isinstance(col_expr, list) else col_expr
            self.streams[col_name] = sh_nm
            if is_lg_col:
                self.logits_stream_vars.add(col_name)
            self.empty_lists.discard(col_name)

        for dname in kv_states:
            self.empty_dicts.discard(dname)
            self.logits_vars.pop(dname, None)

    def _solve_recurrence(
        self, name: str, eq: Any, init_val: Any, lineno: int | None
    ) -> tuple[Any, Any]:
        """Lower `s_t = eq(_Prev(s))` into `(s_after_expr, s_before_expr)`."""
        init_sh = self._const_to_shrdlu(init_val, lineno=lineno)

        # 1. Pure shift register (no dependency on _Prev(name))
        if not _contains_prev(eq, name):
            pad = None if init_val in (None, 0, 0.0, False) else init_sh
            return (eq, _make_shift(1, eq, pad=pad))

        # 2. Group scan: `s = s3_mul(s, elem)` / `d4_mul` / `z<P>_add`
        if isinstance(eq, list) and len(eq) == 4 and eq[0] == "__group_op__":
            op_name, lhs, rhs = eq[1], eq[2], eq[3]
            if lhs == _Prev(name) and not _contains_prev(rhs, name):
                rhs_c = _unwrap_clamp_expr(rhs)
                res = ["scan-group", op_name, rhs_c] if init_val in (0, None) else ["scan-group", op_name, rhs_c, init_sh]
                return (res, _make_shift(1, res, pad=init_sh))

        # 2b. Causal prefix-OR: `brk = brk or cond` / `cond or brk`
        if isinstance(eq, list) and len(eq) == 3 and eq[0] == "or" and init_val in (False, 0):
            if eq[1] == _Prev(name) and not _contains_prev(eq[2], name):
                res = ["prefix-or", eq[2]]
                return (res, _make_shift(1, res, pad="#f"))
            if eq[2] == _Prev(name) and not _contains_prev(eq[1], name):
                res = ["prefix-or", eq[1]]
                return (res, _make_shift(1, res, pad="#f"))

        # 3. Boolean toggle: xor / conditional not / `(s + flip) % 2`
        toggle_flip = self._match_toggle(eq, name)
        if toggle_flip is not None:
            init_b = "#t" if bool(init_val) else "#f"
            res = ["toggle", toggle_flip, init_b]
            return (res, _make_shift(1, res, pad=init_b))

        # 4. Conditional latch: `if w: s = val` / `cond ... else s`
        latch_parts = self._match_latch(eq, name)
        if latch_parts is not None:
            w_cond, val_e = latch_parts
            if init_val is None:
                res = ["latch", w_cond, val_e, "'none"]
            elif init_val in (0, 0.0, False):
                res = ["latch", w_cond, val_e]
            else:
                res = ["latch", w_cond, val_e, init_sh]
            return (res, _make_shift(1, res, pad=init_sh))

        # 5. Affine / gated linear recurrence: `s_t = decay * s_{t-1} + addend`
        aff = _extract_affine(eq, name)
        if aff is not None:
            decay, addend = aff
            # Special case: `reset-count`: `decay = (if rst 0 1)` and `addend = (if rst 0 1)` with init 0
            if (
                init_val in (0, 0.0)
                and isinstance(decay, list) and len(decay) == 4 and decay[0] == "if"
                and decay[2] == 0 and decay[3] == 1
                and addend == decay
            ):
                res = ["reset-count", decay[1]]
                return (res, _make_shift(1, res))
            # Special case: `reset-count` with inverted cond `(if (not rst) 1 0)`
            if (
                init_val in (0, 0.0)
                and isinstance(decay, list) and len(decay) == 4 and decay[0] == "if"
                and decay[2] == 1 and decay[3] == 0
                and addend == decay
            ):
                res = ["reset-count", _negate_bool(decay[1])]
                return (res, _make_shift(1, res))
            # Special case: `prefix-sum` (`decay == 1`)
            if decay == 1 or decay == 1.0:
                ps = ["prefix-sum", addend]
                res = ps if init_val in (0, 0.0) else ["+", init_sh, ps]
                return (res, _make_shift(1, res, pad=init_sh))
            # Soft vs hard `accum`
            head = "accum~" if _is_soft_decay(decay) else "accum"
            res = [head, decay, addend]
            if init_val not in (0, 0.0, None):
                raise TranspileError(
                    f"non-zero initial value {init_val!r} on decaying accumulator `{name}` is not supported",
                    lineno=lineno,
                )
            return (res, _make_shift(1, res))

        raise TranspileError(
            f"nonlinear or unsupported recurrence on loop variable `{name}` cannot lower to a bGDN primitive",
            lineno=lineno,
        )

    @staticmethod
    def _match_toggle(eq: Any, name: str) -> Any | None:
        p = _Prev(name)
        if not isinstance(eq, list) or not eq:
            return None
        h = eq[0]
        if h == "xor" and len(eq) == 3:
            if eq[1] == p and not _contains_prev(eq[2], name):
                return eq[2]
            if eq[2] == p and not _contains_prev(eq[1], name):
                return eq[1]
        if h == "if" and len(eq) == 4 and not _contains_prev(eq[1], name):
            c, t_e, f_e = eq[1], eq[2], eq[3]
            if f_e == p and (t_e == ["not", p] or t_e == ["-", 1, p]):
                return c
            if t_e == p and (f_e == ["not", p] or f_e == ["-", 1, p]):
                return _negate_bool(c)
        if h == "%" and len(eq) == 3 and eq[2] == 2:
            inner = eq[1]
            if isinstance(inner, list) and len(inner) == 3 and inner[0] == "+":
                other = None
                if inner[1] == p and not _contains_prev(inner[2], name):
                    other = inner[2]
                elif inner[2] == p and not _contains_prev(inner[1], name):
                    other = inner[1]
                if other is not None:
                    if isinstance(other, list) and len(other) == 4 and other[0] == "if" and other[2] == 1 and other[3] == 0:
                        return other[1]
                    return other
        return None

    @staticmethod
    def _match_latch(eq: Any, name: str) -> tuple[Any, Any] | None:
        p = _Prev(name)
        if not isinstance(eq, list) or not eq:
            return None
        if eq[0] == "if" and len(eq) == 4 and not _contains_prev(eq[1], name):
            c, t_e, f_e = eq[1], eq[2], eq[3]
            if f_e == p and not _contains_prev(t_e, name):
                return (c, t_e)
            if t_e == p and not _contains_prev(f_e, name):
                return (_negate_bool(c), f_e)
        if eq[0] == "cond" and len(eq) >= 3:
            last = eq[-1]
            if last[0] == "else" and last[1] == p:
                clauses = eq[1:-1]
                if all(not _contains_prev(cl[0], name) and not _contains_prev(cl[1], name) for cl in clauses):
                    w_cond = ["or", *(cl[0] for cl in clauses)] if len(clauses) > 1 else clauses[0][0]
                    if len(clauses) == 1:
                        val_e = clauses[0][1]
                    else:
                        val_e = ["cond", *clauses[:-1], ["else", clauses[-1][1]]]
                    return (w_cond, val_e)
        return None

    # --- Loop body symbolic execution ---

    def _exec_loop_stmts(
        self, stmts: list[ast.stmt], env: dict[str, Any], path_cond: list[Any]
    ) -> None:
        for stmt in stmts:
            self._exec_loop_stmt(stmt, env, path_cond)

    def _exec_loop_stmt(
        self, stmt: ast.stmt, env: dict[str, Any], path_cond: list[Any]
    ) -> None:
        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call):
                call = stmt.value
                # Reject arbitrary `.clear()` inside loop (allowed only via kv-store decay guard in `If`)
                if isinstance(call.func, ast.Attribute) and call.func.attr == "clear":
                    raise TranspileError(
                        "dynamic `.clear()` mutation cannot be lowered to a fixed-length stream",
                        lineno=stmt.lineno,
                    )

                # `outputs.append(expr)` (each distinct collector may append at most once unconditionally per step)
                if isinstance(call.func, ast.Attribute) and call.func.attr == "append":
                    if not isinstance(call.func.value, ast.Name):
                        raise TranspileError("dynamic list.append target is not supported", lineno=stmt.lineno)
                    col_name = call.func.value.id
                    if col_name not in self.empty_lists:
                        raise TranspileError(
                            f"dynamic list mutation `{col_name}.append(...)` cannot be lowered to a fixed-length stream",
                            lineno=stmt.lineno,
                        )
                    if self._loop_branch_depth > 0:
                        raise TranspileError(
                            f"conditional `{col_name}.append(...)` inside an `if` branch produces variable-length output",
                            lineno=stmt.lineno,
                        )
                    if col_name in self._loop_collectors or col_name in self._loop_kv_snapshots:
                        raise TranspileError(
                            f"multiple `{col_name}.append(...)` calls per iteration produce variable-length output",
                            lineno=stmt.lineno,
                        )
                    if len(call.args) != 1 or call.keywords:
                        raise TranspileError("`.append()` expects exactly 1 argument", lineno=stmt.lineno)
                    arg = call.args[0]
                    # Snapshot of loop-carried KV map: `past_mem.append(dict(past_mem_t))`
                    if (
                        isinstance(arg, ast.Call)
                        and _call_name(arg.func) == "dict"
                        and len(arg.args) == 1
                        and isinstance(arg.args[0], ast.Name)
                        and arg.args[0].id in self._loop_kv_states
                    ):
                        self._loop_kv_snapshots[col_name] = arg.args[0].id
                        return
                    # Inline dict comprehension temperature scaling: `_seq.append({_k: _v / _temp for _k, _v in logits[t].items()})`
                    if isinstance(arg, ast.DictComp):
                        dc_e = self._try_lower_loop_dictcomp_temp(arg, env)
                        if dc_e is not None:
                            self._loop_collectors[col_name] = dc_e
                            return
                        raise TranspileError("unsupported dict comprehension in `.append()`", lineno=stmt.lineno)
                    if isinstance(arg, ast.Name) and arg.id in self._loop_logits_states:
                        self._loop_collectors[col_name] = self._loop_logits_states[arg.id].to_expr()
                    else:
                        self._loop_collectors[col_name] = self._lower_expr(arg, env, in_score=False)
                    return

                cname = _call_name(call.func)
                if cname in ("apply_rules", "_apply_rules"):
                    self._handle_apply_rules_call(call, env, self._loop_logits_states, path_cond)
                    return
                if cname == "opaque_hole":
                    hole = self._lower_opaque_hole(call, env)
                    if len(self._loop_logits_states) == 1:
                        only_lg = next(iter(self._loop_logits_states.values()))
                        only_lg.rules.append(hole)
                    return
            return

        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1:
                    raise TranspileError("chained multi-target assignments are not supported", lineno=stmt.lineno)
                target = stmt.targets[0]
                value = stmt.value
            else:
                target = stmt.target
                value = stmt.value
                if value is None:
                    return

            if isinstance(target, ast.Subscript):
                self._exec_loop_subscript_assign(target, value, None, env, path_cond, stmt.lineno)
                return

            if not isinstance(target, ast.Name):
                raise TranspileError("only simple variable assignments are supported in loop body", lineno=stmt.lineno)
            var = target.id

            # Fresh per-step `logits = {}` / `defaultdict(float)`
            if (isinstance(value, ast.Dict) and not value.keys) or (
                isinstance(value, ast.Call) and _call_name(value.func) in ("defaultdict", "collections.defaultdict")
            ):
                if var in self._loop_kv_states:
                    raise TranspileError(
                        f"cannot overwrite KV map `{var}` with a new dict inside loop", lineno=stmt.lineno
                    )
                self._loop_logits_states[var] = _LogitsState()
                return

            # `logits = dict(draft)` / `draft.copy()`
            if isinstance(value, ast.Call) and _call_name(value.func) == "dict" and len(value.args) == 1:
                a0 = value.args[0]
                if isinstance(a0, ast.Name) and a0.id in self._loop_logits_states:
                    base_e = self._loop_logits_states[a0.id].to_expr()
                    base_nm = self._emit_define(a0.id, base_e)
                    self._loop_logits_states[var] = _LogitsState(base=base_nm)
                    return

            # Dict comprehension temperature scaling `{k: v / T for k, v in logits.items()}`
            if isinstance(value, ast.DictComp):
                st = self._try_lower_dictcomp_temp(value, env, self._loop_logits_states)
                if st is not None:
                    self._loop_logits_states[var] = st
                    return
                raise TranspileError("unsupported dict comprehension inside loop", lineno=stmt.lineno)

            # `logits = scale_temp(logits, T)`
            if isinstance(value, ast.Call) and _call_name(value.func) == "scale_temp" and len(value.args) == 2:
                a0 = value.args[0]
                if isinstance(a0, ast.Name) and a0.id in self._loop_logits_states:
                    st = self._loop_logits_states[a0.id].copy()
                    st.temp = self._lower_expr(value.args[1], env, in_score=False)
                    self._loop_logits_states[var] = st
                    return

            if isinstance(value, ast.Dict):
                raise TranspileError("non-empty dict literals inside loop are not supported", lineno=stmt.lineno)

            val_e = self._lower_expr(value, env, in_score=False)
            env[var] = val_e
            return

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript):
                self._exec_loop_subscript_assign(stmt.target, stmt.value, stmt.op, env, path_cond, stmt.lineno)
                return
            if not isinstance(stmt.target, ast.Name):
                raise TranspileError("unsupported augmented assignment target", lineno=stmt.lineno)
            var = stmt.target.id
            if var not in env:
                raise TranspileError(f"augmented assignment to undefined variable `{var}`", lineno=stmt.lineno)
            rhs = self._lower_expr(stmt.value, env, in_score=False)
            env[var] = self._lower_binop_op(stmt.op, env[var], rhs, stmt.lineno)
            return

        if isinstance(stmt, ast.For):
            # Inside a token loop, allow `for tgt in CONST_TARGETS: logits[tgt] ...` or `for k in logits: logits[k] /= T`
            self._exec_inner_logits_for(stmt, env, self._loop_logits_states, path_cond)
            return

        if isinstance(stmt, ast.If):
            # Special case: detranspiled kv-store decay guard `if <decay_const> <= 1e-12: kv_mem.clear()`
            if (
                not stmt.orelse
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Expr)
                and isinstance(stmt.body[0].value, ast.Call)
                and isinstance(stmt.body[0].value.func, ast.Attribute)
                and stmt.body[0].value.func.attr == "clear"
                and isinstance(stmt.body[0].value.func.value, ast.Name)
                and stmt.body[0].value.func.value.id in self._loop_kv_states
                and isinstance(stmt.test, ast.Compare)
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.LtE)
            ):
                try:
                    dec_v = float(_eval_const(stmt.test.left, self.consts))
                    eps_v = float(_eval_const(stmt.test.comparators[0], self.consts))
                    if eps_v <= 1e-9 and dec_v > eps_v:
                        self._loop_kv_states[stmt.body[0].value.func.value.id].decay = dec_v
                        return
                except _NotConst:
                    pass

            cond = self._lower_expr(stmt.test, env, in_score=False)
            true_path = [*path_cond, cond]
            false_path = [*path_cond, _negate_bool(cond)]

            # Snapshot env for both branches; KV writes and logits rules use `path_cond` directly!
            env_before = dict(env)
            env_t = dict(env_before)
            self._loop_branch_depth += 1
            try:
                self._exec_loop_stmts(stmt.body, env_t, true_path)
                env_f = dict(env_before)
                self._exec_loop_stmts(stmt.orelse, env_f, false_path)
            finally:
                self._loop_branch_depth -= 1

            # Phi-merge any scalar variables modified in either branch
            all_keys = set(env_t) | set(env_f)
            for k in all_keys:
                vt = env_t.get(k)
                vf = env_f.get(k)
                vb = env_before.get(k)
                if vt != vb or vf != vb:
                    if k not in env_t or k not in env_f:
                        raise TranspileError(
                            f"variable `{k}` is assigned in one branch of `if` without an initial value or `else` branch",
                            lineno=stmt.lineno,
                        )
                    env[k] = self._merge_if_expr(cond, vt, vf)
            return

        raise TranspileError(
            f"unsupported statement `{type(stmt).__name__}` inside sequence loop",
            lineno=stmt.lineno,
        )

    def _exec_loop_subscript_assign(
        self,
        target: ast.Subscript,
        value: ast.AST,
        aug_op: ast.operator | None,
        env: dict[str, Any],
        path_cond: list[Any],
        lineno: int | None,
    ) -> None:
        if isinstance(target.value, ast.Subscript):
            raise TranspileError(
                "nested dicts of unbounded depth cannot be lowered to a bGDN kv-store",
                lineno=lineno,
            )
        if isinstance(value, ast.Dict):
            raise TranspileError(
                "nested dicts of unbounded depth cannot be lowered to a bGDN kv-store",
                lineno=lineno,
            )
        if not isinstance(target.value, ast.Name):
            raise TranspileError("unsupported subscript assignment target", lineno=lineno)
        dname = target.value.id

        # Case 1: Associative KV map write `mem[k] = v`
        if dname in self._loop_kv_states:
            if aug_op is not None:
                raise TranspileError(
                    f"augmented assignment on KV store `{dname}` is not supported; use overwrite `mem[k] = v`",
                    lineno=lineno,
                )
            if isinstance(value, ast.Name) and (value.id in self._loop_kv_states or value.id in self._loop_logits_states):
                raise TranspileError(
                    "nested dicts cannot be stored as values inside a bGDN kv-store",
                    lineno=lineno,
                )
            k_e = self._lower_expr(target.slice, env, in_score=False)
            v_e = self._lower_expr(value, env, in_score=False)
            kvs = self._loop_kv_states[dname]
            kvs.writes.append(_KvWrite(cond=_conjoin(path_cond), key=k_e, val=v_e, lineno=lineno))
            kvs.has_written_so_far = True
            return

        # Case 2: Logits scoring dict `logits[tgt] = logits.get(tgt, 0.0) + w` / `logits[tgt] += w`
        if dname in self._loop_logits_states:
            self._lower_logits_assign(
                dname, target.slice, value, aug_op, env, self._loop_logits_states, path_cond, lineno
            )
            return

        raise TranspileError(
            f"subscript assignment to `{dname}` is only supported on KV maps or logits dicts",
            lineno=lineno,
        )

    # --- Logits / `combine` / `scale-temp` helpers ---

    def _stmt_touches_logits(self, node: ast.AST, logits_map: dict[str, _LogitsState]) -> bool:
        if not logits_map:
            return False
        for child in ast.walk(node):
            if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name) and child.value.id in logits_map:
                return True
            if isinstance(child, ast.Call) and _call_name(child.func) == "apply_rules":
                return True
        return False

    def _lower_logits_stmt(
        self,
        stmt: ast.stmt,
        env: dict[str, Any],
        logits_map: dict[str, _LogitsState],
        path_cond: list[Any],
    ) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.If):
            c = self._lower_expr(stmt.test, env, in_score=False)
            for s in stmt.body:
                self._lower_logits_stmt(s, env, logits_map, [*path_cond, c])
            for s in stmt.orelse:
                self._lower_logits_stmt(s, env, logits_map, [*path_cond, _negate_bool(c)])
            return
        if isinstance(stmt, ast.For):
            self._exec_inner_logits_for(stmt, env, logits_map, path_cond)
            return
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
            t = stmt.targets[0]
            if isinstance(t.value, ast.Name) and t.value.id in logits_map:
                self._lower_logits_assign(t.value.id, t.slice, stmt.value, None, env, logits_map, path_cond, stmt.lineno)
                return
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Subscript):
            t = stmt.target
            if isinstance(t.value, ast.Name) and t.value.id in logits_map:
                self._lower_logits_assign(t.value.id, t.slice, stmt.value, stmt.op, env, logits_map, path_cond, stmt.lineno)
                return
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if _call_name(stmt.value.func) == "apply_rules":
                self._handle_apply_rules_call(stmt.value, env, logits_map, path_cond)
                return
        raise TranspileError(
            f"unsupported statement `{type(stmt).__name__}` inside logits scoring block",
            lineno=stmt.lineno,
        )

    def _exec_inner_logits_for(
        self,
        stmt: ast.For,
        env: dict[str, Any],
        logits_map: dict[str, _LogitsState],
        path_cond: list[Any],
    ) -> None:
        # Pattern A2: `for _k, _p in _dist[t].items(): logits[_k] = logits.get(_k, 0.0) + w * _p`
        if (
            isinstance(stmt.target, ast.Tuple)
            and len(stmt.target.elts) == 2
            and all(isinstance(e, ast.Name) for e in stmt.target.elts)
            and isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Attribute)
            and stmt.iter.func.attr == "items"
            and isinstance(stmt.iter.func.value, ast.Subscript)
            and isinstance(stmt.iter.func.value.value, ast.Name)
            and stmt.iter.func.value.value.id in env
            and self._is_loop_idx(stmt.iter.func.value.slice)
            and len(stmt.body) == 1
        ):
            k_nm, p_nm = stmt.target.elts[0].id, stmt.target.elts[1].id
            b0 = stmt.body[0]
            if (
                isinstance(b0, ast.Assign)
                and len(b0.targets) == 1
                and isinstance(b0.targets[0], ast.Subscript)
                and isinstance(b0.targets[0].value, ast.Name)
                and b0.targets[0].value.id in logits_map
                and isinstance(b0.targets[0].slice, ast.Name)
                and b0.targets[0].slice.id == k_nm
                and isinstance(b0.value, ast.BinOp)
                and isinstance(b0.value.op, (ast.Add, ast.Sub))
            ):
                rhs = b0.value.right
                w_val: float | None = None
                if isinstance(rhs, ast.Name) and rhs.id == p_nm:
                    w_val = 1.0
                elif isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mult):
                    if isinstance(rhs.right, ast.Name) and rhs.right.id == p_nm:
                        try:
                            w_val = float(_eval_const(rhs.left, self.consts))
                        except _NotConst:
                            pass
                    elif isinstance(rhs.left, ast.Name) and rhs.left.id == p_nm:
                        try:
                            w_val = float(_eval_const(rhs.right, self.consts))
                        except _NotConst:
                            pass
                if w_val is not None:
                    if isinstance(b0.value.op, ast.Sub):
                        w_val = -w_val
                    src_e = copy.deepcopy(env[stmt.iter.func.value.value.id])
                    eff_cond = _conjoin(path_cond)
                    if eff_cond != "#t":
                        src_e = ["if", eff_cond, src_e, "'none"]
                    logits_map[b0.targets[0].value.id].rules.append(["copy", src_e, _clean_num(w_val)])
                    return

        if stmt.orelse or not isinstance(stmt.target, ast.Name):
            raise TranspileError("unsupported nested `for` loop", lineno=stmt.lineno)
        loop_var = stmt.target.id

        # Pattern A: `for k in logits: logits[k] /= T` (temperature scaling!)
        if (
            isinstance(stmt.iter, ast.Name)
            and stmt.iter.id in logits_map
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.AugAssign)
            and isinstance(stmt.body[0].op, ast.Div)
            and isinstance(stmt.body[0].target, ast.Subscript)
            and isinstance(stmt.body[0].target.value, ast.Name)
            and stmt.body[0].target.value.id == stmt.iter.id
            and isinstance(stmt.body[0].target.slice, ast.Name)
            and stmt.body[0].target.slice.id == loop_var
        ):
            t_expr = self._lower_expr(stmt.body[0].value, env, in_score=False)
            logits_map[stmt.iter.id].temp = t_expr
            return

        # Pattern B: `for tgt in CONST_TARGETS: logits[tgt] = logits.get(tgt, 0.0) + w`
        try:
            items = _eval_const(stmt.iter, self.consts)
        except _NotConst:
            raise TranspileError(
                "nested `for` loop must iterate over a constant target collection or `logits` keys",
                lineno=stmt.lineno,
            )
        if not isinstance(items, (list, tuple, set, frozenset)):
            raise TranspileError("nested `for` loop iterator must be a constant collection", lineno=stmt.lineno)
        targets = self._const_collection_to_shrdlu(items, lineno=stmt.lineno)

        for body_stmt in stmt.body:
            if isinstance(body_stmt, ast.Assign) and len(body_stmt.targets) == 1 and isinstance(body_stmt.targets[0], ast.Subscript):
                sub = body_stmt.targets[0]
                if isinstance(sub.value, ast.Name) and sub.value.id in logits_map and isinstance(sub.slice, ast.Name) and sub.slice.id == loop_var:
                    w_val = self._extract_logits_delta(sub.value.id, sub.slice, body_stmt.value, None, body_stmt.lineno, env)
                    self._add_const_target_rule(logits_map[sub.value.id], path_cond, targets, w_val)
                    continue
            if isinstance(body_stmt, ast.AugAssign) and isinstance(body_stmt.target, ast.Subscript):
                sub = body_stmt.target
                if isinstance(sub.value, ast.Name) and sub.value.id in logits_map and isinstance(sub.slice, ast.Name) and sub.slice.id == loop_var:
                    w_val = self._extract_logits_delta(sub.value.id, sub.slice, body_stmt.value, body_stmt.op, body_stmt.lineno, env)
                    self._add_const_target_rule(logits_map[sub.value.id], path_cond, targets, w_val)
                    continue
            raise TranspileError(
                "nested `for` loop body must update `logits[tgt]` additively with a constant weight",
                lineno=body_stmt.lineno,
            )

    def _extract_logits_delta(
        self,
        dname: str,
        key_node: ast.AST,
        value_node: ast.AST,
        aug_op: ast.operator | None,
        lineno: int | None,
        env: dict[str, Any] | None = None,
    ) -> float:
        def _eval_weight(nd: ast.AST) -> float:
            if isinstance(nd, ast.Name) and env is not None and nd.id in env and _is_const_num(env[nd.id]):
                return float(env[nd.id])
            return float(_eval_const(nd, self.consts))

        if aug_op is not None:
            try:
                w = _eval_weight(value_node)
            except _NotConst:
                raise TranspileError("logits rule weight must be a compile-time constant", lineno=lineno)
            if isinstance(aug_op, ast.Add):
                return w
            if isinstance(aug_op, ast.Sub):
                return -w
            raise TranspileError("logits dict only supports additive `+=` / `-=` updates", lineno=lineno)

        # Match `logits.get(key, 0.0) + w` or `logits.get(key, 0.0) - w` or `logits[key] + w`
        if isinstance(value_node, ast.BinOp) and isinstance(value_node.op, (ast.Add, ast.Sub)):
            lhs, rhs = value_node.left, value_node.right
            is_get = (
                isinstance(lhs, ast.Call)
                and isinstance(lhs.func, ast.Attribute)
                and lhs.func.attr == "get"
                and isinstance(lhs.func.value, ast.Name)
                and lhs.func.value.id == dname
            )
            is_sub = (
                isinstance(lhs, ast.Subscript)
                and isinstance(lhs.value, ast.Name)
                and lhs.value.id == dname
            )
            if is_get or is_sub:
                try:
                    w = _eval_weight(rhs)
                except _NotConst:
                    raise TranspileError("logits rule weight must be a compile-time constant", lineno=lineno)
                return w if isinstance(value_node.op, ast.Add) else -w
        raise TranspileError(
            f"logits update must have form `{dname}[k] = {dname}.get(k, 0.0) +/- w` or `+= w`",
            lineno=lineno,
        )

    def _add_const_target_rule(
        self, st: _LogitsState, path_cond: list[Any], targets: list[Any], weight: float
    ) -> None:
        if abs(weight) < 1e-12 or not targets:
            return
        cond = _conjoin(path_cond)
        rk = "boost" if weight > 0 else "suppress"
        w_abs = _clean_num(abs(weight))
        tgt_arg: Any = ["out", targets[0]] if len(targets) == 1 else ["out", targets]
        st.rules.append([rk, cond, tgt_arg, w_abs])

    def _lower_logits_assign(
        self,
        dname: str,
        key_node: ast.AST,
        value_node: ast.AST,
        aug_op: ast.operator | None,
        env: dict[str, Any],
        logits_map: dict[str, _LogitsState],
        path_cond: list[Any],
        lineno: int | None,
    ) -> None:
        w = self._extract_logits_delta(dname, key_node, value_node, aug_op, lineno, env)
        if abs(w) < 1e-12:
            return
        st = logits_map[dname]

        # Constant target -> `boost` / `suppress`
        try:
            c_tgt = _eval_const(key_node, self.consts)
            if not (isinstance(key_node, ast.Name) and key_node.id in env and key_node.id not in self.consts):
                self._add_const_target_rule(st, path_cond, [self._const_to_shrdlu(c_tgt, lineno=lineno)], w)
                return
        except _NotConst:
            pass

        # Dynamic stream target -> `copy` (or `suppress` when weight < 0!)
        src_e = self._lower_expr(key_node, env, in_score=False)
        eff_cond = _strip_not_none_guard(_conjoin(path_cond), src_e)
        if w < 0:
            w_abs = _clean_num(abs(w))
            if eff_cond == "#t":
                st.rules.append(["suppress", src_e] if w_abs == 1 else ["suppress", "#t", src_e, w_abs])
            else:
                st.rules.append(["suppress", eff_cond, src_e, w_abs])
            return
        if eff_cond != "#t":
            src_e = ["if", eff_cond, src_e, "'none"]
        st.rules.append(["copy", src_e, _clean_num(w)])

    def _try_lower_loop_dictcomp_temp(self, node: ast.DictComp, env: dict[str, Any]) -> Any | None:
        """Match `{_k: _v / _temp for _k, _v in logits[t].items()}` -> `(scale-temp logits _temp)`."""
        if len(node.generators) != 1:
            return None
        gen = node.generators[0]
        if gen.ifs or gen.is_async:
            return None
        if not (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
            and isinstance(gen.iter.func.value, ast.Subscript)
            and isinstance(gen.iter.func.value.value, ast.Name)
            and gen.iter.func.value.value.id in env
            and self._is_loop_idx(gen.iter.func.value.slice)
            and isinstance(gen.target, ast.Tuple)
            and len(gen.target.elts) == 2
            and all(isinstance(e, ast.Name) for e in gen.target.elts)
        ):
            return None
        k_nm, v_nm = gen.target.elts[0].id, gen.target.elts[1].id
        if not (isinstance(node.key, ast.Name) and node.key.id == k_nm):
            return None
        if not (
            isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Div)
            and isinstance(node.value.left, ast.Name)
            and node.value.left.id == v_nm
        ):
            return None
        lg_e = copy.deepcopy(env[gen.iter.func.value.value.id])
        t_e = self._lower_expr(node.value.right, env, in_score=False)
        # Unwrap `max(1e-6, T)` safety clamp emitted by detranspile.py
        if isinstance(t_e, list) and len(t_e) == 3 and t_e[0] == "max":
            if _is_const_num(t_e[1]) and float(t_e[1]) <= 1e-5:
                t_e = t_e[2]
            elif _is_const_num(t_e[2]) and float(t_e[2]) <= 1e-5:
                t_e = t_e[1]
        return ["scale-temp", lg_e, t_e]

    def _try_lower_dictcomp_temp(
        self,
        node: ast.DictComp,
        env: dict[str, Any],
        logits_map: dict[str, _LogitsState],
    ) -> _LogitsState | None:
        if len(node.generators) != 1:
            return None
        gen = node.generators[0]
        if gen.ifs or gen.is_async:
            return None
        if not (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
            and isinstance(gen.iter.func.value, ast.Name)
            and gen.iter.func.value.id in logits_map
            and isinstance(gen.target, ast.Tuple)
            and len(gen.target.elts) == 2
            and all(isinstance(e, ast.Name) for e in gen.target.elts)
        ):
            return None
        k_nm, v_nm = gen.target.elts[0].id, gen.target.elts[1].id
        if not (isinstance(node.key, ast.Name) and node.key.id == k_nm):
            return None
        if not (
            isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Div)
            and isinstance(node.value.left, ast.Name)
            and node.value.left.id == v_nm
        ):
            return None
        st = logits_map[gen.iter.func.value.id].copy()
        st.temp = self._lower_expr(node.value.right, env, in_score=False)
        return st

    def _handle_apply_rules_call(
        self,
        call: ast.Call,
        env: dict[str, Any],
        logits_map: dict[str, _LogitsState],
        path_cond: list[Any],
    ) -> None:
        if len(call.args) < 2:
            raise TranspileError("`apply_rules` requires `(logits, rules[, stream, ...])`", lineno=call.lineno)
        lg_arg = call.args[0]
        if not isinstance(lg_arg, ast.Name) or lg_arg.id not in logits_map:
            raise TranspileError("first argument of `apply_rules` must be a `logits` dict", lineno=call.lineno)
        st = logits_map[lg_arg.id]
        extra_args = [self._lower_expr(a, env, in_score=False) for a in call.args[2:]]
        stream_e = extra_args[0] if extra_args else self.input_stream

        # Rules may be a constant list of `Rule(...)`, an inline AST list/tuple, or an AST constant `RULES = (Rule(lambda ...), ...)`
        rules_node = call.args[1]
        ast_rules_seq: list[ast.AST] | None = None
        if isinstance(rules_node, (ast.List, ast.Tuple)):
            ast_rules_seq = list(rules_node.elts)
        elif isinstance(rules_node, ast.Name) and rules_node.id in self.ast_consts:
            raw_ast = self.ast_consts[rules_node.id]
            if isinstance(raw_ast, (ast.List, ast.Tuple)):
                ast_rules_seq = list(raw_ast.elts)

        if ast_rules_seq is not None:
            for elt in ast_rules_seq:
                if not (isinstance(elt, ast.Call) and _call_name(elt.func) == "Rule" and len(elt.args) >= 2):
                    raise TranspileError("entries in `apply_rules` must be `Rule(pred, targets, weight)`", lineno=elt.lineno)
                pred_node = elt.args[0]
                if isinstance(pred_node, ast.Lambda):
                    sub_env = dict(env)
                    for idx_p, p_arg in enumerate(pred_node.args.args):
                        if idx_p < len(extra_args):
                            sub_env[p_arg.arg] = extra_args[idx_p]
                        else:
                            sub_env[p_arg.arg] = self.input_stream
                    pred_e = self._lower_expr(pred_node.body, sub_env, in_score=False)
                else:
                    pred_e = self._lower_rule_pred_node(pred_node, stream_e, env)
                tgts_val = _eval_const(elt.args[1], self.consts)
                tgts = (
                    self._const_collection_to_shrdlu(tgts_val, lineno=elt.lineno)
                    if isinstance(tgts_val, (list, tuple, set, frozenset))
                    else [self._const_to_shrdlu(tgts_val, lineno=elt.lineno)]
                )
                w = float(_eval_const(elt.args[2], self.consts)) if len(elt.args) >= 3 else 1.0
                self._add_const_target_rule(st, [*path_cond, pred_e], tgts, w)
            return

        try:
            rules_val = _eval_const(rules_node, self.consts)
        except _NotConst:
            raise TranspileError("`apply_rules` rules argument must be a constant `RULES` list", lineno=call.lineno)
        if not isinstance(rules_val, (list, tuple)):
            raise TranspileError("`RULES` must be a list or tuple of `Rule` objects", lineno=call.lineno)
        for rule in rules_val:
            if not isinstance(rule, Rule):
                raise TranspileError(f"expected `Rule` in `RULES`, got {type(rule).__name__}", lineno=call.lineno)
            pred_e = self._lower_const_rule_pred(rule.pred, stream_e, call.lineno)
            tgts = (
                self._const_collection_to_shrdlu(rule.targets, lineno=call.lineno)
                if isinstance(rule.targets, (list, tuple, set, frozenset))
                else [self._const_to_shrdlu(rule.targets, lineno=call.lineno)]
            )
            self._add_const_target_rule(st, [*path_cond, pred_e], tgts, float(rule.weight))

    def _lower_rule_pred_node(self, node: ast.AST, stream_e: Any, env: dict[str, Any]) -> Any:
        try:
            cval = _eval_const(node, self.consts)
            if not (isinstance(node, ast.Name) and node.id in env and node.id not in self.consts):
                return self._lower_const_rule_pred(cval, stream_e, getattr(node, "lineno", None))
        except _NotConst:
            pass
        return self._lower_expr(node, env, in_score=False)

    def _lower_const_rule_pred(self, pred: Any, stream_e: Any, lineno: int | None) -> Any:
        if isinstance(pred, bool):
            return "#t" if pred else "#f"
        if isinstance(pred, (set, frozenset, list, tuple)):
            vals = self._const_collection_to_shrdlu(pred, lineno=lineno)
            if not vals:
                return "#f"
            if len(vals) == 1:
                return ["=", stream_e, vals[0]]
            return ["in?", stream_e, vals]
        return ["=", stream_e, self._const_to_shrdlu(pred, lineno=lineno)]

    def _lower_opaque_hole(self, call: ast.Call, env: dict[str, Any]) -> list[Any]:
        inputs: list[str] = []
        out_type: Any = "real"
        for a in call.args:
            e = self._lower_expr(a, env, in_score=False)
            if isinstance(e, str):
                inputs.append(e)
        for kw in call.keywords:
            if kw.arg == "inputs":
                if isinstance(kw.value, (ast.Tuple, ast.List)):
                    for elt in kw.value.elts:
                        e = self._lower_expr(elt, env, in_score=False)
                        if isinstance(e, str):
                            inputs.append(e)
                else:
                    e = self._lower_expr(kw.value, env, in_score=False)
                    if isinstance(e, str):
                        inputs.append(e)
            elif kw.arg == "out_type":
                try:
                    ot = _eval_const(kw.value, self.consts)
                    out_type = "logits" if ot == "vocab" else ot
                except _NotConst:
                    out_type = "real"
        if not inputs:
            inputs = [self.input_stream]
        return ["?", ["in", *inputs], ["out", out_type]]

    # --- Kernel & fetch helper lowerings (matching detranspile.py) ---

    def _lower_score_lambda(self, lam: ast.Lambda) -> Any:
        if len(lam.args.args) != 2:
            raise TranspileError("attention score/valid lambda must take 2 args `(i, j)`", lineno=lam.lineno)
        i_var, j_var = lam.args.args[0].arg, lam.args.args[1].arg

        def _walk(nd: ast.AST) -> Any:
            if isinstance(nd, ast.Constant):
                return self._const_to_shrdlu(nd.value, lineno=nd.lineno)
            if isinstance(nd, ast.Name):
                if nd.id == i_var:
                    return "pos"
                if nd.id == j_var:
                    return ["key", "pos"]
                if nd.id in self.streams:
                    return copy.deepcopy(self.streams[nd.id])
                if nd.id in self.consts:
                    v = self.consts[nd.id]
                    if isinstance(v, (set, frozenset, list, tuple)):
                        return self._const_collection_to_shrdlu(v, lineno=nd.lineno)
                    return self._const_to_shrdlu(v, lineno=nd.lineno)
                raise TranspileError(f"unbound variable `{nd.id}` in attention score lambda", lineno=nd.lineno)
            if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id in self.streams:
                se = copy.deepcopy(self.streams[nd.value.id])
                if isinstance(nd.slice, ast.Name) and nd.slice.id == i_var:
                    return se
                if isinstance(nd.slice, ast.Name) and nd.slice.id == j_var:
                    return ["key", se]
            if isinstance(nd, ast.UnaryOp):
                v = _walk(nd.operand)
                if isinstance(nd.op, ast.USub):
                    return _clean_num(-v) if _is_const_num(v) else ["-", v]
                if isinstance(nd.op, ast.UAdd):
                    return v
                if isinstance(nd.op, ast.Not):
                    return _negate_bool(v)
            if isinstance(nd, ast.BinOp):
                return self._lower_binop_op(nd.op, _walk(nd.left), _walk(nd.right), nd.lineno)
            if isinstance(nd, ast.BoolOp):
                op = "and" if isinstance(nd.op, ast.And) else "or"
                vals = [_walk(v) for v in nd.values]
                # Fold `(and (<= a b) (<= b c))` -> `(<= a b c)` cleanly
                if op == "and" and len(vals) == 2 and all(isinstance(v, list) and len(v) == 3 for v in vals):
                    if vals[0][0] == vals[1][0] and vals[0][0] in ("<", "<=", ">", ">=") and vals[0][2] == vals[1][1]:
                        return [vals[0][0], vals[0][1], vals[0][2], vals[1][2]]
                return [op, *vals]
            if isinstance(nd, ast.Compare):
                if len(nd.ops) == 1 and isinstance(nd.ops[0], (ast.In, ast.NotIn)):
                    lhs = _walk(nd.left)
                    cset = _eval_const(nd.comparators[0], self.consts)
                    vals = self._const_collection_to_shrdlu(cset, lineno=nd.lineno)
                    res: Any = "#f" if not vals else (["=", lhs, vals[0]] if len(vals) == 1 else ["in?", lhs, vals])
                    return _negate_bool(res) if isinstance(nd.ops[0], ast.NotIn) else res
                op_map = {ast.Eq: "=", ast.NotEq: "<>", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
                ops = [op_map[type(o)] for o in nd.ops]
                vals = [_walk(nd.left), *(_walk(c) for c in nd.comparators)]
                if len(set(ops)) == 1:
                    return [ops[0], *vals]
                return ["and", *([ops[k], vals[k], vals[k + 1]] for k in range(len(ops)))]
            if isinstance(nd, ast.IfExp):
                # `1.0 if pred else 0.0` indicator inside score -> `pred`
                if (
                    isinstance(nd.body, ast.Constant) and nd.body.value in (1, 1.0)
                    and isinstance(nd.orelse, ast.Constant) and nd.orelse.value in (0, 0.0)
                ):
                    return _walk(nd.test)
                return ["if", _walk(nd.test), _walk(nd.body), _walk(nd.orelse)]
            if isinstance(nd, ast.Call):
                cn = _call_name(nd.func)
                if cn in ("float", "int", "bool") and len(nd.args) == 1:
                    return _walk(nd.args[0])
                if cn == "abs" and len(nd.args) == 1:
                    return ["abs", _walk(nd.args[0])]
                if cn in ("min", "max") and len(nd.args) == 2:
                    return [cn, _walk(nd.args[0]), _walk(nd.args[1])]
                if cn == "math.exp":
                    raise TranspileError("raw math.exp in score lambda is not supported", lineno=nd.lineno)
            raise TranspileError(f"unsupported expression `{type(nd).__name__}` in attention score lambda", lineno=getattr(nd, "lineno", None))

        return _walk(lam.body)

    def _try_lower_kernel_call(self, node: ast.AST) -> Any | None:
        if not isinstance(node, ast.Call):
            return None
        cname = _call_name(node.func)
        if cname == "_ema_weights" and len(node.args) == 2:
            lam = _eval_const(node.args[1], self.consts)
            return ["ema~", _clean_num(float(lam))]
        if cname in ("_hard_select", "_anti_select", "_soft_select") and len(node.args) >= 3:
            score_arg = node.args[2]
            if not isinstance(score_arg, ast.Lambda):
                raise TranspileError(f"`{cname}` score_fn must be a lambda", lineno=node.lineno)
            score_e = self._lower_score_lambda(score_arg)
            valid_arg = node.args[3] if len(node.args) >= 4 else None
            if isinstance(valid_arg, ast.Lambda):
                valid_e = self._lower_score_lambda(valid_arg)
                score_e = ["where", valid_e, score_e]
            if cname == "_hard_select":
                return ["select", score_e]
            if cname == "_anti_select":
                return ["-select", score_e]
            # `_soft_select(..., temp=1.0, anti=False)`
            temp = 1.0
            anti = False
            if len(node.args) >= 5:
                temp = float(_eval_const(node.args[4], self.consts))
            if len(node.args) >= 6:
                anti = bool(_eval_const(node.args[5], self.consts))
            for kw in node.keywords:
                if kw.arg == "temp":
                    temp = float(_eval_const(kw.value, self.consts))
                elif kw.arg == "anti":
                    anti = bool(_eval_const(kw.value, self.consts))
            hd = "-select~" if anti else "select~"
            return [hd, score_e] if abs(temp - 1.0) < 1e-9 else [hd, score_e, _clean_num(temp)]
        if cname == "_lex_select" and len(node.args) == 3 and isinstance(node.args[2], (ast.List, ast.Tuple)):
            stages: list[Any] = []
            for st in node.args[2].elts:
                if not isinstance(st, ast.Tuple) or len(st.elts) != 2 or not isinstance(st.elts[0], ast.Lambda):
                    raise TranspileError("`_lex_select` stages must be `(score_lambda, valid_lambda_or_None)`", lineno=node.lineno)
                sc = self._lower_score_lambda(st.elts[0])
                if isinstance(st.elts[1], ast.Lambda):
                    sc = ["where", self._lower_score_lambda(st.elts[1]), sc]
                stages.append(sc)
            return ["select", ["lex", *stages]]
        return None

    # --- Whole-sequence expression & comprehension lowering ---

    def _lower_whole_seq_expr(self, node: ast.AST) -> tuple[Any, bool]:
        """Lower a top-level expression evaluating to a per-position stream. Returns `(expr, is_vec)`."""
        # List comprehension: `[body_expr for t in range(n)]` / `[body_expr for tok in tokens]` / `[body for t, tok in enumerate(tokens)]`
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            gen = node.generators[0]
            if gen.ifs:
                raise TranspileError(
                    "filtered list comprehension produces variable-length output and cannot lower to a stream",
                    lineno=node.lineno,
                )
            # Special case: vector mean `[sum(_row[_k] for _row in _seq) / n for _k in range(K)]` -> `(mean _seq)`
            if (
                isinstance(gen.target, ast.Name)
                and isinstance(gen.iter, ast.Call)
                and _call_name(gen.iter.func) == "range"
                and isinstance(node.elt, ast.BinOp)
                and isinstance(node.elt.op, ast.Div)
                and self._is_denom_n(node.elt.right)
                and isinstance(node.elt.left, ast.Call)
                and _call_name(node.elt.left.func) == "sum"
                and len(node.elt.left.args) == 1
                and isinstance(node.elt.left.args[0], ast.GeneratorExp)
                and len(node.elt.left.args[0].generators) == 1
            ):
                inner_g = node.elt.left.args[0].generators[0]
                if (
                    isinstance(inner_g.iter, ast.Name)
                    and inner_g.iter.id in self.streams
                    and isinstance(inner_g.target, ast.Name)
                    and isinstance(node.elt.left.args[0].elt, ast.Subscript)
                    and isinstance(node.elt.left.args[0].elt.value, ast.Name)
                    and node.elt.left.args[0].elt.value.id == inner_g.target.id
                    and isinstance(node.elt.left.args[0].elt.slice, ast.Name)
                    and node.elt.left.args[0].elt.slice.id == gen.target.id
                ):
                    return (["mean", copy.deepcopy(self.streams[inner_g.iter.id])], True)

            # Special case: `[list(_mvec) for _ in range(n)]` -> broadcast vec stream `_mvec`!
            if (
                isinstance(node.elt, ast.Call)
                and _call_name(node.elt.func) == "list"
                and len(node.elt.args) == 1
                and isinstance(node.elt.args[0], ast.Name)
                and node.elt.args[0].id in self.streams
            ):
                src_nm = node.elt.args[0].id
                return (copy.deepcopy(self.streams[src_nm]), src_nm in self.vec_vars)

            # Special case: `[tokens[int(a)] if 0 <= int(a) < n else 0 for a in addr_seq]` -> `(gather addr_seq in)`
            if (
                isinstance(gen.target, ast.Name)
                and isinstance(gen.iter, ast.Name)
                and gen.iter.id in self.streams
                and isinstance(node.elt, ast.IfExp)
                and isinstance(node.elt.body, ast.Subscript)
                and isinstance(node.elt.body.value, ast.Name)
                and node.elt.body.value.id in self.streams
            ):
                addr_e = self.streams[gen.iter.id]
                seq_e = self.streams[node.elt.body.value.id]
                return (["gather", addr_e, seq_e], False)
            # Special case: `[int(round(_v)) for _v in seq]` -> `seq`
            if (
                isinstance(gen.target, ast.Name)
                and isinstance(gen.iter, ast.Name)
                and gen.iter.id in self.streams
                and isinstance(node.elt, ast.Call)
                and _call_name(node.elt.func) == "int"
                and len(node.elt.args) == 1
                and isinstance(node.elt.args[0], ast.Call)
                and _call_name(node.elt.args[0].func) == "round"
                and len(node.elt.args[0].args) == 1
                and isinstance(node.elt.args[0].args[0], ast.Name)
                and node.elt.args[0].args[0].id == gen.target.id
            ):
                return (self.streams[gen.iter.id], False)

            idx_var, tok_var, src_stream = self._parse_seq_comp_gen(gen, node.lineno)
            sub_env = dict(self.streams)
            if idx_var is not None:
                sub_env[idx_var] = "pos"
            if tok_var is not None:
                sub_env[tok_var] = src_stream
            old_idx, old_tok = self._loop_idx_var, self._loop_tok_var
            self._loop_idx_var, self._loop_tok_var = idx_var, tok_var
            try:
                expr = self._lower_expr(node.elt, sub_env, in_score=False)
            finally:
                self._loop_idx_var, self._loop_tok_var = old_idx, old_tok
            is_vec = isinstance(expr, list) and bool(expr) and expr[0] in ("one-hot", "cumsum-vec")
            return (expr, is_vec)

        # Whole-sequence helper calls: `one_hot`, `cumsum_vec`, `mean`, `hist_of`, `argmax_vec`, `_fetch_*`, etc.
        if isinstance(node, ast.Call):
            cname = _call_name(node.func)
            if cname in ("one_hot", "cumsum_vec", "_fetch_vec"):
                return (self._lower_expr(node, self.streams, in_score=False), True)
            if cname == "mean" and len(node.args) >= 1:
                inner, is_vec = self._lower_whole_seq_expr(node.args[0])
                return (["mean", inner], is_vec)

        expr = self._lower_expr(node, self.streams, in_score=False)
        is_vec = isinstance(node, ast.Name) and node.id in self.vec_vars
        return (expr, is_vec)

    def _parse_seq_comp_gen(
        self, gen: ast.comprehension, lineno: int | None
    ) -> tuple[str | None, str | None, Any]:
        it = gen.iter
        tgt = gen.target
        if isinstance(it, ast.Call) and _call_name(it.func) == "enumerate" and len(it.args) == 1:
            src = self._lower_expr(it.args[0], self.streams, in_score=False)
            if isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2 and all(isinstance(e, ast.Name) for e in tgt.elts):
                return (tgt.elts[0].id, tgt.elts[1].id, src)
        if isinstance(it, ast.Name) and it.id in self.streams:
            if isinstance(tgt, ast.Name):
                return (None, tgt.id, self.streams[it.id])
        if isinstance(it, ast.Call) and _call_name(it.func) == "range" and len(it.args) == 1:
            arg = it.args[0]
            if self._is_len_seq(arg) or (isinstance(arg, ast.Name) and arg.id in self.len_vars):
                if isinstance(tgt, ast.Name):
                    return (tgt.id, None, self.input_stream)
            try:
                if _eval_const(arg, self.consts) == self.n and isinstance(tgt, ast.Name):
                    return (tgt.id, None, self.input_stream)
            except _NotConst:
                pass
        raise TranspileError("unsupported sequence comprehension iterator", lineno=lineno)

    # --- General expression lowering ---

    def _lower_expr(self, node: ast.AST, env: dict[str, Any], *, in_score: bool) -> Any:
        # 1. Constants
        if isinstance(node, ast.Constant):
            return self._const_to_shrdlu(node.value, lineno=node.lineno)

        # 2. Names
        if isinstance(node, ast.Name):
            nm = node.id
            if nm in env:
                return copy.deepcopy(env[nm])
            if nm in self.consts:
                val = self.consts[nm]
                if isinstance(val, (set, frozenset, list, tuple)):
                    return self._const_collection_to_shrdlu(val, lineno=node.lineno)
                return self._const_to_shrdlu(val, lineno=node.lineno)
            if nm == "uniform":
                return "uniform"
            if nm == "pos":
                return "pos"
            if nm == "n":
                return "n"
            if nm == "out":
                return "out"
            raise TranspileError(f"unbound variable `{nm}`", lineno=node.lineno)

        # 3. Unary ops
        if isinstance(node, ast.UnaryOp):
            v = self._lower_expr(node.operand, env, in_score=in_score)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                if _is_const_num(v):
                    return _clean_num(-v)
                return ["-", v]
            if isinstance(node.op, ast.Not):
                return _negate_bool(v)
            raise TranspileError(f"unsupported unary operator `{type(node.op).__name__}`", lineno=node.lineno)

        # 4. Binary ops
        if isinstance(node, ast.BinOp):
            # Special case: `sum(expr for j in range(...)) / denom` -> `(mean expr)` / `(frac pred)` / `(hist-of in)`
            if isinstance(node.op, ast.Div):
                mean_e = self._try_lower_sum_div(node.left, node.right, env, node.lineno)
                if mean_e is not None:
                    return mean_e
            left = self._lower_expr(node.left, env, in_score=in_score)
            right = self._lower_expr(node.right, env, in_score=in_score)
            return self._lower_binop_op(node.op, left, right, node.lineno, right_node=node.right, env=env)

        # 5. Boolean ops (`and`, `or`)
        if isinstance(node, ast.BoolOp):
            op = "and" if isinstance(node.op, ast.And) else "or"
            vals = [self._lower_expr(v, env, in_score=in_score) for v in node.values]
            return [op, *vals]

        # 6. Comparisons (including chained `lo < x < hi`, `in`, `not in`, `is None`, `is not None`)
        if isinstance(node, ast.Compare):
            return self._lower_compare(node, env, in_score=in_score)

        # 7. Ternary `a if cond else b`
        if isinstance(node, ast.IfExp):
            # Special case: bounded lookback `tokens[t - k] if t >= k else pad` (or `t - k >= 0`)!
            shift_e = self._try_lower_shift_ifexp(node, env)
            if shift_e is not None:
                return shift_e
            c = self._lower_expr(node.test, env, in_score=in_score)
            t_e = self._lower_expr(node.body, env, in_score=in_score)
            f_e = self._lower_expr(node.orelse, env, in_score=in_score)
            # Clean detranspiled `None if t < 1 else prev_2` on a shift register -> `_Prev("prev_2")`
            if t_e == "'none" and isinstance(f_e, _Prev) and c == ["<", "pos", 1]:
                return f_e
            # Clean detranspiled `0 if v is None else v` on a shift stream -> `v`
            if t_e == 0 and (c == ["=", f_e, "'none"] or c == ["=", "'none", f_e]):
                return f_e
            # Clean `k if (k is not None and pred) else None` -> `(if pred k 'none)`
            if f_e == "'none":
                c_clean = _strip_not_none_guard(c, t_e)
                if c_clean == "#t":
                    return t_e
                return ["if", c_clean, t_e, "'none"]
            return ["if", c, t_e, f_e]

        # 7b. Vector comprehensions (`one-hot`, elementwise vec `+`, causal vec `/ (t + 1)`)
        if isinstance(node, ast.ListComp):
            vec_e = self._try_lower_vec_listcomp(node, env)
            if vec_e is not None:
                return vec_e
            raise TranspileError("unsupported list comprehension inside expression", lineno=node.lineno)

        # 8. Subscript (`tokens[t]`, `tokens[t - k]`, `tokens[addr]`, `cdf[t][0]`, `max((sc, val) ...)[1]`, `mem[q]`)
        if isinstance(node, ast.Subscript):
            return self._lower_subscript(node, env, in_score=in_score)

        # 9. Calls (builtins, reductions, attention comprehensions, helpers, `mem.get(...)`)
        if isinstance(node, ast.Call):
            return self._lower_call(node, env, in_score=in_score)

        raise TranspileError(
            f"unsupported Python expression `{type(node).__name__}`",
            lineno=getattr(node, "lineno", None),
        )

    def _lower_binop_op(
        self,
        op: ast.operator,
        left: Any,
        right: Any,
        lineno: int | None,
        *,
        right_node: ast.AST | None = None,
        env: dict[str, Any] | None = None,
    ) -> Any:
        if isinstance(op, ast.Add):
            return _simplify_add(left, right)
        if isinstance(op, ast.Sub):
            return _simplify_sub(left, right)
        if isinstance(op, ast.Mult):
            if left == right and not _is_const_num(left) and not _contains_prev(left):
                return ["sq", left]
            return _simplify_mul(left, right)
        if isinstance(op, ast.BitXor):
            return ["xor", left, right]
        if isinstance(op, ast.Mod):
            if not _is_const_num(right):
                raise TranspileError("modulo `%` requires a constant integer modulus", lineno=lineno)
            return ["%", left, int(right)]
        if isinstance(op, ast.Pow):
            if not _is_const_num(right) or not float(right).is_integer() or int(right) < 0:
                raise TranspileError(
                    "exponentiation `**` only supports small non-negative integer constant powers",
                    lineno=lineno,
                )
            p = int(right)
            if p == 0:
                return 1
            if p == 1:
                return left
            if p == 2:
                return ["sq", left]
            acc = left
            for _ in range(p - 1):
                acc = ["*", acc, copy.deepcopy(left)]
            return acc
        if isinstance(op, ast.Div):
            # Constant denominator or sequence length `n` is allowed; runtime continuous division is rejected!
            if _is_const_num(right):
                if float(right) == 0.0:
                    raise TranspileError("division by zero", lineno=lineno)
                return ["/", left, _clean_num(right)]
            if right == "n":
                return ["/", left, "n"]
            raise TranspileError(
                "dynamic float-by-float division by a runtime stream is not a bTGA/bGDN primitive",
                lineno=lineno,
            )
        if isinstance(op, ast.FloorDiv):
            if _is_const_num(left) and _is_const_num(right) and float(right) != 0.0:
                return int(left // right)
            raise TranspileError(
                "dynamic floor division `//` is not a bTGA/bGDN primitive",
                lineno=lineno,
            )
        raise TranspileError(f"unsupported binary operator `{type(op).__name__}`", lineno=lineno)

    def _lower_compare(self, node: ast.Compare, env: dict[str, Any], *, in_score: bool) -> Any:
        # Membership `x in S` / `x not in S`
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            lhs = self._lower_expr(node.left, env, in_score=in_score)
            rhs_node = node.comparators[0]
            try:
                cset = _eval_const(rhs_node, self.consts)
            except _NotConst:
                raise TranspileError("membership `in` requires a compile-time constant set/tuple/list", lineno=node.lineno)
            vals = self._const_collection_to_shrdlu(cset, lineno=node.lineno)
            if not vals:
                res: Any = "#f"
            elif len(vals) == 1:
                res = ["=", lhs, vals[0]]
            else:
                res = ["in?", lhs, vals]
            return _negate_bool(res) if isinstance(node.ops[0], ast.NotIn) else res

        # `x is None` / `x is not None`
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            lhs = self._lower_expr(node.left, env, in_score=in_score)
            rhs = self._lower_expr(node.comparators[0], env, in_score=in_score)
            if rhs != "'none" and lhs != "'none":
                raise TranspileError("`is` / `is not` is only supported for `None` checks", lineno=node.lineno)
            op_s = "=" if isinstance(node.ops[0], ast.Is) else "<>"
            return [op_s, lhs, rhs]

        op_map = {
            ast.Eq: "=",
            ast.NotEq: "<>",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        ops_str: list[str] = []
        for op in node.ops:
            if type(op) not in op_map:
                raise TranspileError(f"unsupported comparison operator `{type(op).__name__}`", lineno=node.lineno)
            ops_str.append(op_map[type(op)])

        operands = [self._lower_expr(node.left, env, in_score=in_score)] + [
            self._lower_expr(c, env, in_score=in_score) for c in node.comparators
        ]

        # Strip detranspiled `1e-9` float comparison guard (`a < b - 1e-9` -> `(< a b)`)
        if len(ops_str) == 1 and len(operands) == 2:
            op0 = ops_str[0]
            rhs = operands[1]
            if op0 in ("<", ">=") and isinstance(rhs, list) and len(rhs) == 3 and rhs[0] == "-" and _is_const_num(rhs[2]) and abs(float(rhs[2]) - 1e-9) < 1e-12:
                operands[1] = rhs[1]
            elif op0 in ("<=", ">") and isinstance(rhs, list) and len(rhs) == 3 and rhs[0] == "+" and _is_const_num(rhs[2]) and abs(float(rhs[2]) - 1e-9) < 1e-12:
                operands[1] = rhs[1]

        # Chained uniform comparison `lo < x < hi` -> `(< lo x hi)`
        if len(ops_str) == 1 or len(set(ops_str)) == 1:
            return [ops_str[0], *operands]

        # Mixed chained comparison `lo <= x < hi` -> `(and (<= lo x) (< x hi))`
        parts = [[op_s, operands[i], operands[i + 1]] for i, op_s in enumerate(ops_str)]
        return ["and", *parts]

    # --- Bounded lookback shift detection ---

    def _try_lower_shift_ifexp(self, node: ast.IfExp, env: dict[str, Any]) -> Any | None:
        """Recognize `seq[t - k] if t >= k else pad` (or `t - k >= 0`, `t > k - 1`, or flipped `if t < k`)."""
        cond = node.test
        body = node.body
        orelse = node.orelse
        # Check if condition is `t < k` -> swap body/orelse
        flipped = False
        k_cond = self._extract_ge_k(cond)
        if k_cond is None:
            k_lt = self._extract_lt_k(cond)
            if k_lt is not None:
                k_cond = k_lt
                flipped = True
        if k_cond is None:
            return None

        sub_node = orelse if flipped else body
        pad_node = body if flipped else orelse
        shift_match = self._match_seq_t_minus_k(sub_node, env)
        if shift_match is None:
            return None
        stream_e, k_sub = shift_match
        if k_sub != k_cond:
            return None
        pad_e = self._lower_expr(pad_node, env, in_score=False)
        return _make_shift(k_sub, stream_e, pad=pad_e)

    def _extract_ge_k(self, node: ast.AST) -> int | None:
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return None
        op = node.ops[0]
        lhs, rhs = node.left, node.comparators[0]
        # `t >= k`
        if isinstance(op, ast.GtE) and self._is_loop_idx(lhs):
            try:
                k = _eval_const(rhs, self.consts)
                if _is_const_num(k) and int(k) >= 1:
                    return int(k)
            except _NotConst:
                pass
        # `t > k - 1`
        if isinstance(op, ast.Gt) and self._is_loop_idx(lhs):
            try:
                k = _eval_const(rhs, self.consts)
                if _is_const_num(k) and int(k) >= 0:
                    return int(k) + 1
            except _NotConst:
                pass
        # `t - k >= 0`
        if isinstance(op, ast.GtE) and isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Sub) and self._is_loop_idx(lhs.left):
            try:
                k = _eval_const(lhs.right, self.consts)
                r = _eval_const(rhs, self.consts)
                if _is_const_num(k) and int(k) >= 1 and _is_const_num(r) and int(r) == 0:
                    return int(k)
            except _NotConst:
                pass
        return None

    def _extract_lt_k(self, node: ast.AST) -> int | None:
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return None
        op = node.ops[0]
        lhs, rhs = node.left, node.comparators[0]
        if isinstance(op, ast.Lt) and self._is_loop_idx(lhs):
            try:
                k = _eval_const(rhs, self.consts)
                if _is_const_num(k) and int(k) >= 1:
                    return int(k)
            except _NotConst:
                pass
        if isinstance(op, ast.LtE) and self._is_loop_idx(lhs):
            try:
                k = _eval_const(rhs, self.consts)
                if _is_const_num(k) and int(k) >= 0:
                    return int(k) + 1
            except _NotConst:
                pass
        return None

    def _is_loop_idx(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and (
            (self._loop_idx_var is not None and node.id == self._loop_idx_var) or node.id == "pos"
        )

    def _match_seq_t_minus_k(self, node: ast.AST, env: dict[str, Any]) -> tuple[Any, int] | None:
        if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
            return None
        if node.value.id not in env:
            return None
        sl = node.slice
        if isinstance(sl, ast.BinOp) and isinstance(sl.op, ast.Sub) and self._is_loop_idx(sl.left):
            try:
                k = _eval_const(sl.right, self.consts)
                if _is_const_num(k) and float(k).is_integer() and int(k) >= 1:
                    return (env[node.value.id], int(k))
            except _NotConst:
                pass
        return None

    def _try_lower_vec_listcomp(self, node: ast.ListComp, env: dict[str, Any]) -> Any | None:
        """Recognize vector comprehensions for `one-hot`, vec `+`, and causal vec `/ (t + 1)`."""
        if len(node.generators) != 1 or node.generators[0].ifs:
            return None
        gen = node.generators[0]

        # 1. One-hot: `[1.0 if k == expr else 0.0 for k in range(K)]`
        if (
            isinstance(gen.target, ast.Name)
            and isinstance(gen.iter, ast.Call)
            and _call_name(gen.iter.func) == "range"
            and len(gen.iter.args) == 1
            and isinstance(node.elt, ast.IfExp)
            and isinstance(node.elt.test, ast.Compare)
            and len(node.elt.test.ops) == 1
            and isinstance(node.elt.test.ops[0], ast.Eq)
        ):
            k_nm = gen.target.id
            t_lit = isinstance(node.elt.body, ast.Constant) and node.elt.body.value in (1, 1.0)
            f_lit = isinstance(node.elt.orelse, ast.Constant) and node.elt.orelse.value in (0, 0.0)
            if t_lit and f_lit:
                lhs, rhs = node.elt.test.left, node.elt.test.comparators[0]
                if isinstance(lhs, ast.Name) and lhs.id == k_nm:
                    val_e = _unwrap_clamp_expr(self._lower_expr(rhs, env, in_score=False))
                    return ["one-hot", val_e]
                if isinstance(rhs, ast.Name) and rhs.id == k_nm:
                    val_e = _unwrap_clamp_expr(self._lower_expr(lhs, env, in_score=False))
                    return ["one-hot", val_e]

        # 2. Vector elementwise add/sub: `[a + b for a, b in zip(va, vb)]`
        if (
            isinstance(gen.target, ast.Tuple)
            and len(gen.target.elts) == 2
            and all(isinstance(e, ast.Name) for e in gen.target.elts)
            and isinstance(gen.iter, ast.Call)
            and _call_name(gen.iter.func) == "zip"
            and len(gen.iter.args) == 2
            and isinstance(node.elt, ast.BinOp)
            and isinstance(node.elt.op, (ast.Add, ast.Sub))
        ):
            an, bn = gen.target.elts[0].id, gen.target.elts[1].id
            if (
                isinstance(node.elt.left, ast.Name) and node.elt.left.id == an
                and isinstance(node.elt.right, ast.Name) and node.elt.right.id == bn
            ):
                va = self._lower_expr(gen.iter.args[0], env, in_score=False)
                vb = self._lower_expr(gen.iter.args[1], env, in_score=False)
                op_s = "+" if isinstance(node.elt.op, ast.Add) else "-"
                return [op_s, va, vb]

        # 3. Causal prefix-sum / (t + 1) mean: `[a / (t + 1) for a in vec_sum]`
        if (
            isinstance(gen.target, ast.Name)
            and isinstance(node.elt, ast.BinOp)
            and isinstance(node.elt.op, ast.Div)
            and isinstance(node.elt.left, ast.Name)
            and node.elt.left.id == gen.target.id
            and self._is_denom_t_plus_1(node.elt.right)
        ):
            vec_e = self._lower_expr(gen.iter, env, in_score=False)
            return ["__div_t1__", vec_e]

        return None

    # --- Subscript lowering ---

    def _lower_subscript(self, node: ast.Subscript, env: dict[str, Any], *, in_score: bool) -> Any:
        # 0. Finite group table lookup `S3_MUL[state][elem]` / `D4_MUL[...][...]` / `Z<P>_ADD[...][...]`
        if (
            isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and _GROUP_TBL_RE.match(node.value.value.id)
        ):
            op_sh = node.value.value.id.lower().replace("_", "-")
            a_e = self._lower_expr(node.value.slice, env, in_score=False)
            b_e = _unwrap_clamp_expr(self._lower_expr(node.slice, env, in_score=False))
            return ["__group_op__", op_sh, a_e, b_e]

        # 1. `max((score, val) for j in ... [if pred])[1]` or `min(...)[1]`
        if isinstance(node.value, ast.Call) and _call_name(node.value.func) in ("max", "min"):
            try:
                idx = _eval_const(node.slice, self.consts)
            except _NotConst:
                idx = None
            if idx == 1:
                fetch_e = self._try_lower_max_tuple_gen(node.value, env)
                if fetch_e is not None:
                    return fetch_e

        # 2. Vector coordinate lookup `cdf[t][c]` -> `(vec-ref cdf c)`
        if (
            isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in self.vec_vars
            and self._is_loop_idx(node.value.slice)
        ):
            idx_e = self._lower_expr(node.slice, env, in_score=in_score)
            return ["vec-ref", env[node.value.value.id], idx_e]

        # 3. Direct vec indexing `v[c]` when `v` is a vec stream
        if isinstance(node.value, ast.Name) and node.value.id in self.vec_vars:
            if self._is_loop_idx(node.slice):
                return env[node.value.id]
            idx_e = self._lower_expr(node.slice, env, in_score=in_score)
            return ["vec-ref", env[node.value.id], idx_e]

        # 4. Dynamic list read inside loop (forbidden!)
        if isinstance(node.value, ast.Name) and node.value.id in self.empty_lists:
            raise TranspileError(
                f"dynamic list indexing `{node.value.id}[...]` inside loop cannot be lowered",
                lineno=node.lineno,
            )

        # 5. Associative KV lookup `mem[q]`
        if isinstance(node.value, ast.Name) and node.value.id in self._loop_kv_states:
            q_e = self._lower_expr(node.slice, env, in_score=False)
            return self._record_kv_read(node.value.id, q_e, default=None, lineno=node.lineno)

        # 6. Sequence stream indexing: `seq[t]`, `seq[t - k]`, `seq[j]` (in score), or `seq[addr]` -> `gather`!
        if isinstance(node.value, ast.Name) and node.value.id in env:
            stream_e = env[node.value.id]
            # `seq[t]` -> current position stream
            if self._is_loop_idx(node.slice):
                return copy.deepcopy(stream_e)
            # `seq[t - k]` -> `(shift k stream_e)`
            sh = self._match_seq_t_minus_k(node, env)
            if sh is not None:
                return _make_shift(sh[1], sh[0])
            # `seq[addr]` -> `(gather addr stream_e)`
            addr_e = self._lower_expr(node.slice, env, in_score=in_score)
            return ["gather", addr_e, copy.deepcopy(stream_e)]

        raise TranspileError("unsupported subscript expression", lineno=node.lineno)

    def _record_kv_read(
        self, dname: str, q_expr: Any, *, default: Any, lineno: int | None
    ) -> str:
        kvs = self._loop_kv_states[dname]
        self._gen_id += 1
        ph = f"__kv_read_{self._gen_id}__"
        kvs.reads.append(
            _KvRead(
                placeholder=ph,
                query=q_expr,
                default=default,
                read_before_write=not kvs.has_written_so_far,
                lineno=lineno,
            )
        )
        return ph

    # --- Call & reduction lowering ---

    def _lower_call(self, call: ast.Call, env: dict[str, Any], *, in_score: bool) -> Any:
        # 1. `mem.get(q[, default])` (loop-carried KV map) OR `past_mem[t].get(q[, default])` (exported kv-store stream!)
        if isinstance(call.func, ast.Attribute) and call.func.attr == "get":
            if isinstance(call.func.value, ast.Name) and call.func.value.id in self._loop_kv_states:
                if not (1 <= len(call.args) <= 2):
                    raise TranspileError("`mem.get` expects 1 or 2 arguments", lineno=call.lineno)
                q_e = self._lower_expr(call.args[0], env, in_score=False)
                def_e = self._lower_expr(call.args[1], env, in_score=False) if len(call.args) == 2 else "'none"
                return self._record_kv_read(call.func.value.id, q_e, default=def_e, lineno=call.lineno)
            if (
                isinstance(call.func.value, ast.Subscript)
                and isinstance(call.func.value.value, ast.Name)
                and call.func.value.value.id in self.store_vars
                and self._is_loop_idx(call.func.value.slice)
            ):
                if not (1 <= len(call.args) <= 2):
                    raise TranspileError("`store[t].get` expects 1 or 2 arguments", lineno=call.lineno)
                st_nm = self.store_vars[call.func.value.value.id]
                q_e = self._lower_expr(call.args[0], env, in_score=False)
                def_e = self._lower_expr(call.args[1], env, in_score=False) if len(call.args) == 2 else "'none"
                return ["kv-get", st_nm, q_e, def_e]

        # 1b. Detranspiled fetch helpers: `_fetch_scalar`, `_fetch_vec`, `_fetch_enum`, `_anti_fetch_enum`, `_fetch_enum_dist`
        cname = _call_name(call.func)
        if cname in ("_fetch_scalar", "_fetch_vec", "_fetch_enum", "_anti_fetch_enum", "_fetch_enum_dist"):
            if len(call.args) < 3 or not isinstance(call.args[0], ast.Name) or call.args[0].id not in self.kernels:
                raise TranspileError(f"`{cname}` requires a kernel variable from `_hard_select`/`_soft_select`/`_anti_select`/`_ema_weights`", lineno=call.lineno)
            ker_e = copy.deepcopy(self.kernels[call.args[0].id])
            val_e = self._lower_expr(call.args[2], env, in_score=False)
            if cname == "_fetch_enum_dist":
                drop_none = True
                if len(call.args) >= 4:
                    drop_none = bool(_eval_const(call.args[3], self.consts))
                return ["fetch", ker_e, val_e, "'none"] if drop_none else ["fetch", ker_e, val_e]
            def_idx = 4 if cname == "_anti_fetch_enum" else 3
            def_node = call.args[def_idx] if len(call.args) > def_idx else None
            if def_node is None or (isinstance(def_node, ast.Constant) and def_node.value is None):
                return ["fetch", ker_e, val_e]
            return ["fetch", ker_e, val_e, self._lower_expr(def_node, env, in_score=False)]

        if cname is None:
            raise TranspileError("dynamic callable invocation is not supported", lineno=call.lineno)

        # 2. `len(tokens)` -> `n`; `len(buf)` on growing list -> error!
        if cname == "len" and len(call.args) == 1:
            if self._is_len_seq(call):
                return "n"
            if isinstance(call.args[0], ast.Name) and call.args[0].id in self.empty_lists:
                raise TranspileError(
                    f"dynamic `len({call.args[0].id})` inside loop cannot be lowered to a bounded-depth circuit",
                    lineno=call.lineno,
                )
            try:
                return int(_eval_const(call, self.consts))
            except _NotConst:
                raise TranspileError("`len(...)` is only supported on the input sequence or constants", lineno=call.lineno)

        # 3. Transparent numeric/bool casts `int(x)`, `float(x)`, `bool(x)`
        if cname in ("int", "float", "bool") and len(call.args) == 1 and not call.keywords:
            return self._lower_expr(call.args[0], env, in_score=in_score)

        # 4. Elementwise math builtins
        if cname == "abs" and len(call.args) == 1:
            return ["abs", self._lower_expr(call.args[0], env, in_score=in_score)]
        if cname in ("min", "max"):
            # Generator expression `max(expr for j in ...)` / `max(range(...), key=...)`
            if len(call.args) == 1 and isinstance(call.args[0], ast.GeneratorExp):
                return self._lower_extrema_gen(cname, call.args[0], env, call.lineno)
            if len(call.args) == 1 and any(k.arg == "key" for k in call.keywords):
                return self._lower_argmax_key_call(cname, call, env)
            if len(call.args) == 2 and not call.keywords:
                return [
                    cname,
                    self._lower_expr(call.args[0], env, in_score=in_score),
                    self._lower_expr(call.args[1], env, in_score=in_score),
                ]
            if len(call.args) > 2 and not call.keywords:
                acc = self._lower_expr(call.args[0], env, in_score=in_score)
                for a in call.args[1:]:
                    acc = [cname, acc, self._lower_expr(a, env, in_score=in_score)]
                return acc

        # 5. Sequence reductions `sum(...)`, `any(...)`, `all(...)`
        if cname == "sum" and len(call.args) == 1:
            return self._lower_sum_call(call.args[0], env, call.lineno)
        if cname == "any" and len(call.args) == 1:
            return self._lower_any_all_call(call.args[0], env, is_all=False, lineno=call.lineno)
        if cname == "all" and len(call.args) == 1:
            return self._lower_any_all_call(call.args[0], env, is_all=True, lineno=call.lineno)

        # 6. `bisect_right(cuts, x)` -> `(bin x cuts)`
        if cname in ("bisect_right", "bisect.bisect_right") and len(call.args) == 2:
            try:
                cuts_raw = _eval_const(call.args[0], self.consts)
            except _NotConst:
                raise TranspileError("`bisect_right` cutpoints must be compile-time constants", lineno=call.lineno)
            cuts = self._const_collection_to_shrdlu(cuts_raw, lineno=call.lineno)
            x_e = self._lower_expr(call.args[1], env, in_score=in_score)
            return ["bin", x_e, cuts]

        # 7. Finite group ops (`s3_mul`, `d4_mul`, `z2_add`, `z<P>_add`)
        gm = _GROUP_OP_RE.match(cname)
        if gm and len(call.args) == 2:
            op_sh = cname.replace("_", "-")
            return [
                "__group_op__",
                op_sh,
                self._lower_expr(call.args[0], env, in_score=False),
                self._lower_expr(call.args[1], env, in_score=False),
            ]

        # 8. `opaque_hole(...)`
        if cname == "opaque_hole":
            return self._lower_opaque_hole(call, env)

        # 9. Direct shrdlu primitive / macro helper calls (for both user Python & detranspiler round-trips!)
        return self._lower_helper_call(cname, call, env, in_score=in_score)

    def _lower_helper_call(
        self, cname: str, call: ast.Call, env: dict[str, Any], *, in_score: bool
    ) -> Any:
        # Strip optional `shrdlu.` / `transpile.` module prefix and leading `_` from detranspiler helpers
        short = cname.split(".")[-1].lstrip("_")
        a_lower = lambda node, sc=in_score: self._lower_expr(node, env, in_score=sc)

        # Direct 1-to-1 helper map
        simple_1 = {
            "mean": "mean",
            "frac": "frac",
            "hist_of": "hist-of",
            "one_hot": "one-hot",
            "cumsum_vec": "cumsum-vec",
            "argmax_vec": "argmax-vec",
            "argmin_vec": "argmin-vec",
            "prefix_or": "prefix-or",
            "prefix_or_soft": "prefix-or~",
            "exists": "exists?",
            "exists_": "exists?",
            "prefix_sum": "prefix-sum",
            "reset_count": "reset-count",
            "rank_soft": "rank~",
            "rank_tilde": "rank~",
            "soft_rank": "rank~",
            "max_of": "max-of",
            "max_soft": "max~",
            "sq": "sq",
            "even": "even?",
            "odd": "odd?",
            "exclude_self": "exclude-self",
        }
        if short in simple_1 and len(call.args) >= 1:
            return [simple_1[short], a_lower(call.args[0])]

        if short == "step_index" and not call.args:
            return ["step-index"]

        if short == "quantize" and len(call.args) == 2:
            kmax = int(_eval_const(call.args[1], self.consts))
            return ["quantize", a_lower(call.args[0]), kmax]

        if short == "gather" and len(call.args) == 2:
            return ["gather", a_lower(call.args[0]), a_lower(call.args[1])]

        if short == "vec_ref" and len(call.args) == 2:
            return ["vec-ref", a_lower(call.args[0]), a_lower(call.args[1])]

        if short == "shift" and len(call.args) in (2, 3):
            k = int(_eval_const(call.args[0], self.consts))
            src = a_lower(call.args[1])
            pad = a_lower(call.args[2]) if len(call.args) == 3 else None
            return _make_shift(k, src, pad=pad)

        if short == "diff" and len(call.args) in (1, 2):
            return ["diff", *(a_lower(a) for a in call.args)]

        if short in ("accum", "accum_soft", "latch_soft", "high_pass_soft", "cov_soft", "scale_temp", "at") and len(call.args) == 2:
            mp = {
                "accum": "accum",
                "accum_soft": "accum~",
                "latch_soft": "latch~",
                "high_pass_soft": "high-pass~",
                "cov_soft": "cov~",
                "scale_temp": "scale-temp",
                "at": "at",
            }
            return [mp[short], a_lower(call.args[0]), a_lower(call.args[1])]

        if short == "latch" and len(call.args) in (2, 3):
            return ["latch", *(a_lower(a) for a in call.args)]

        if short == "toggle" and len(call.args) in (1, 2):
            return ["toggle", *(a_lower(a) for a in call.args)]

        if short == "scan_group" and len(call.args) in (2, 3):
            op_v = _eval_const(call.args[0], self.consts) if isinstance(call.args[0], ast.Constant) else _call_name(call.args[0])
            if not isinstance(op_v, str):
                raise TranspileError("`scan_group` first argument must be a group op name", lineno=call.lineno)
            op_sh = op_v.replace("_", "-")
            rest = [a_lower(a) for a in call.args[1:]]
            return ["scan-group", op_sh, *rest]

        if short == "kv_store" and len(call.args) in (2, 3):
            return ["kv-store", *(a_lower(a) for a in call.args)]

        if short == "kv_get" and len(call.args) in (2, 3):
            return ["kv-get", *(a_lower(a) for a in call.args)]

        if short in ("last_where", "first_where") and len(call.args) in (2, 3):
            hd = "last-where" if short == "last_where" else "first-where"
            pred = a_lower(call.args[0])
            val = a_lower(call.args[1])
            default = a_lower(call.args[2]) if len(call.args) == 3 else "'none"
            return [hd, pred, val, default]

        # Attention kernel & score helpers
        if short == "fetch" and len(call.args) in (2, 3):
            return ["fetch", a_lower(call.args[0]), a_lower(call.args[1]), *(a_lower(a) for a in call.args[2:])]
        if short in ("select", "select_soft", "anti_select", "neg_select", "anti_select_soft"):
            kmap = {
                "select": "select",
                "select_soft": "select~",
                "anti_select": "-select",
                "neg_select": "-select",
                "anti_select_soft": "-select~",
            }
            return [kmap[short], *(a_lower(a, True) for a in call.args)]
        if short == "ema_soft" and len(call.args) == 1:
            return ["ema~", a_lower(call.args[0])]
        if short == "where" and len(call.args) == 2:
            return ["where", a_lower(call.args[0], True), a_lower(call.args[1], True)]
        if short == "lex" and len(call.args) >= 1:
            return ["lex", *(a_lower(a, True) for a in call.args)]
        if short == "key" and len(call.args) == 1:
            return ["key", a_lower(call.args[0], True)]
        if short == "when" and len(call.args) == 2:
            return ["when", a_lower(call.args[0], True), a_lower(call.args[1], True)]
        if short == "steer" and len(call.args) in (2, 3):
            return ["steer", *(a_lower(a, True) for a in call.args)]
        if short in ("argmax_of", "argmin_of") and len(call.args) == 2:
            return [short.replace("_", "-"), a_lower(call.args[0]), a_lower(call.args[1])]

        if short == "gated_pool" and len(call.args) == 3:
            ker = a_lower(call.args[0])
            by = a_lower(call.args[1])
            lam = call.args[2]
            if not isinstance(lam, ast.Lambda) or len(lam.args.args) != 1:
                raise TranspileError("`gated_pool` 3rd argument must be a 1-arg `lambda c: ...`", lineno=call.lineno)
            pname = lam.args.args[0].arg
            sub_env = dict(env)
            sub_env[pname] = pname
            body_e = self._lower_expr(lam.body, sub_env, in_score=False)
            return ["gated-pool", ker, by, ["lambda", [pname], body_e]]

        raise TranspileError(
            f"unsupported function call `{cname}(...)` cannot be lowered to a shrdlu primitive",
            lineno=call.lineno,
        )

    # --- Reduction & attention comprehension lowerings ---

    def _parse_range_scope(self, iter_node: ast.AST, lineno: int | None) -> tuple[str, Any | None]:
        """Parse `range(...)` inside a generator comprehension.

        Returns `(scope_kind, extra_where_pred)` where `scope_kind` is `"all"` or `"causal"`
        and `extra_where_pred` is an optional score predicate over `(key pos)` and `pos`.
        """
        if not isinstance(iter_node, ast.Call) or _call_name(iter_node.func) != "range":
            raise TranspileError("reduction comprehension must iterate over `range(...)`", lineno=lineno)
        rargs = iter_node.args
        if len(rargs) == 1:
            hi = rargs[0]
            # `range(n)` or `range(len(tokens))`
            if self._is_len_seq(hi) or (isinstance(hi, ast.Name) and hi.id in self.len_vars):
                return ("all", None)
            try:
                if _eval_const(hi, self.consts) == self.n:
                    return ("all", None)
            except _NotConst:
                pass
            # `range(t + 1)`
            if (
                isinstance(hi, ast.BinOp)
                and isinstance(hi.op, ast.Add)
                and self._is_loop_idx(hi.left)
                and isinstance(hi.right, ast.Constant)
                and hi.right.value == 1
            ):
                if self.causal:
                    return ("causal", None)
                return ("causal", ["<=", ["key", "pos"], "pos"])
            # `range(t)` (strictly earlier)
            if self._is_loop_idx(hi):
                return ("causal", ["<", ["key", "pos"], "pos"])
        elif len(rargs) == 2:
            lo_node, hi_node = rargs[0], rargs[1]
            # Handle `range(max(0, t - w), t + 1)` -> `(<= (- pos w) (key pos) pos)`
            lo_e = self._lower_range_bound(lo_node)
            hi_inc = self._lower_range_hi_inclusive(hi_node)
            if lo_e is not None and hi_inc is not None:
                return ("window", ["<=", lo_e, ["key", "pos"], hi_inc])
        raise TranspileError("unsupported `range(...)` bounds in sequence comprehension", lineno=lineno)

    def _lower_range_bound(self, node: ast.AST) -> Any | None:
        if isinstance(node, ast.Call) and _call_name(node.func) == "max" and len(node.args) == 2:
            if isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                return self._lower_expr(node.args[1], {self._loop_idx_var or "pos": "pos", **self.streams}, in_score=False)
            if isinstance(node.args[1], ast.Constant) and node.args[1].value == 0:
                return self._lower_expr(node.args[0], {self._loop_idx_var or "pos": "pos", **self.streams}, in_score=False)
        return self._lower_expr(node, {self._loop_idx_var or "pos": "pos", **self.streams}, in_score=False)

    def _lower_range_hi_inclusive(self, node: ast.AST) -> Any | None:
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and isinstance(node.right, ast.Constant)
            and node.right.value == 1
        ):
            return self._lower_expr(node.left, {self._loop_idx_var or "pos": "pos", **self.streams}, in_score=False)
        hi_e = self._lower_expr(node, {self._loop_idx_var or "pos": "pos", **self.streams}, in_score=False)
        return _simplify_sub(hi_e, 1)

    def _lower_key_side_expr(self, node: ast.AST, j_var: str, env: dict[str, Any], *, wrap_key: bool) -> Any:
        """Lower an expression inside a `for j in range(...)` comprehension.

        When `wrap_key=True` (inside an attention score), references to `j` or `seq[j]` are wrapped
        in `(key ...)`, while references to `t` / `seq[t]` stay on the query side!
        When `wrap_key=False` (e.g. value expression of `fetch` / `mean`), `j` -> `pos` and `seq[j]` -> `seq`.
        """
        def _walk(nd: ast.AST) -> Any:
            if isinstance(nd, ast.Name):
                if nd.id == j_var:
                    return ["key", "pos"] if wrap_key else "pos"
                if self._loop_idx_var is not None and nd.id == self._loop_idx_var:
                    return "pos"
                if nd.id in env:
                    return copy.deepcopy(env[nd.id])
                if nd.id in self.consts:
                    v = self.consts[nd.id]
                    if isinstance(v, (set, frozenset, list, tuple)):
                        return self._const_collection_to_shrdlu(v, lineno=nd.lineno)
                    return self._const_to_shrdlu(v, lineno=nd.lineno)
                raise TranspileError(f"unbound variable `{nd.id}` in comprehension", lineno=nd.lineno)
            if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id in env:
                if isinstance(nd.slice, ast.Name) and nd.slice.id == j_var:
                    se = copy.deepcopy(env[nd.value.id])
                    return ["key", se] if wrap_key else se
                if self._is_loop_idx(nd.slice):
                    return copy.deepcopy(env[nd.value.id])
            if isinstance(nd, ast.Constant):
                return self._const_to_shrdlu(nd.value, lineno=nd.lineno)
            if isinstance(nd, ast.UnaryOp):
                v = _walk(nd.operand)
                if isinstance(nd.op, ast.USub):
                    return _clean_num(-v) if _is_const_num(v) else ["-", v]
                if isinstance(nd.op, ast.UAdd):
                    return v
                if isinstance(nd.op, ast.Not):
                    return _negate_bool(v)
            if isinstance(nd, ast.BinOp):
                l_v, r_v = _walk(nd.left), _walk(nd.right)
                return self._lower_binop_op(nd.op, l_v, r_v, nd.lineno)
            if isinstance(nd, ast.BoolOp):
                op = "and" if isinstance(nd.op, ast.And) else "or"
                return [op, *(_walk(v) for v in nd.values)]
            if isinstance(nd, ast.Compare):
                # Re-use _lower_compare logic with `_walk`
                if len(nd.ops) == 1 and isinstance(nd.ops[0], (ast.In, ast.NotIn)):
                    lhs = _walk(nd.left)
                    cset = _eval_const(nd.comparators[0], self.consts)
                    vals = self._const_collection_to_shrdlu(cset, lineno=nd.lineno)
                    res: Any = "#f" if not vals else (["=", lhs, vals[0]] if len(vals) == 1 else ["in?", lhs, vals])
                    return _negate_bool(res) if isinstance(nd.ops[0], ast.NotIn) else res
                op_map = {ast.Eq: "=", ast.NotEq: "<>", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
                ops = [op_map[type(o)] for o in nd.ops]
                vals = [_walk(nd.left), *(_walk(c) for c in nd.comparators)]
                if len(set(ops)) == 1:
                    return [ops[0], *vals]
                return ["and", *([ops[i], vals[i], vals[i + 1]] for i in range(len(ops)))]
            if isinstance(nd, ast.IfExp):
                return ["if", _walk(nd.test), _walk(nd.body), _walk(nd.orelse)]
            if isinstance(nd, ast.Call):
                cn = _call_name(nd.func)
                if cn == "abs" and len(nd.args) == 1:
                    return ["abs", _walk(nd.args[0])]
                if cn in ("min", "max") and len(nd.args) == 2:
                    return [cn, _walk(nd.args[0]), _walk(nd.args[1])]
                if cn in ("int", "float", "bool") and len(nd.args) == 1:
                    return _walk(nd.args[0])
            return self._lower_expr(nd, env, in_score=wrap_key)

        return _walk(node)

    def _try_lower_sum_div(
        self, left: ast.AST, right: ast.AST, env: dict[str, Any], lineno: int | None
    ) -> Any | None:
        """Match `sum(expr for j in range(n)) / n`, `sum(expr for j in range(t+1)) / (t+1)`, `sum(x) / len(x)`."""
        if not (isinstance(left, ast.Call) and _call_name(left.func) == "sum" and len(left.args) == 1):
            return None
        arg = left.args[0]

        # `sum(tokens) / len(tokens)` or `sum(x) / n`
        if isinstance(arg, ast.Name) and arg.id in env:
            if self._is_denom_n(right):
                return ["mean", copy.deepcopy(env[arg.id])]
            return None

        if not isinstance(arg, ast.GeneratorExp) or len(arg.generators) != 1:
            return None
        gen = arg.generators[0]
        if not isinstance(gen.target, ast.Name):
            return None
        j_var = gen.target.id
        scope, extra_w = self._parse_range_scope(gen.iter, lineno)
        if extra_w is not None:
            return None

        # Validate denominator matches range scope
        if scope == "all" and not self._is_denom_n(right):
            return None
        if scope == "causal" and not self._is_denom_t_plus_1(right):
            return None

        # Filtered `sum(1 for j in range(...) if pred) / denom`
        if gen.ifs:
            if isinstance(arg.elt, ast.Constant) and arg.elt.value in (1, 1.0, True):
                # Special case: `tokens[j] == tokens[t]` -> `(hist-of in)`!
                hist_e = self._try_match_hist_pred(gen.ifs, j_var, env)
                if hist_e is not None:
                    return hist_e
                pred_e = _conjoin([self._lower_key_side_expr(c, j_var, env, wrap_key=False) for c in gen.ifs])
                return ["frac", pred_e]
            val_e = self._lower_key_side_expr(arg.elt, j_var, env, wrap_key=False)
            pred_e = _conjoin([self._lower_key_side_expr(c, j_var, env, wrap_key=False) for c in gen.ifs])
            return ["mean", ["if", pred_e, val_e, 0]]

        val_e = self._lower_key_side_expr(arg.elt, j_var, env, wrap_key=False)
        return ["mean", val_e]

    def _try_match_hist_pred(self, ifs: list[ast.expr], j_var: str, env: dict[str, Any]) -> Any | None:
        if len(ifs) != 1:
            return None
        cmp = ifs[0]
        if not (isinstance(cmp, ast.Compare) and len(cmp.ops) == 1 and isinstance(cmp.ops[0], ast.Eq)):
            return None
        a, b = cmp.left, cmp.comparators[0]

        def _is_seq_j(nd: ast.AST) -> str | None:
            if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id in env:
                if isinstance(nd.slice, ast.Name) and nd.slice.id == j_var:
                    return nd.value.id
            return None

        def _is_seq_t(nd: ast.AST, seq_nm: str) -> bool:
            if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id == seq_nm:
                return self._is_loop_idx(nd.slice)
            if isinstance(nd, ast.Name) and self._loop_tok_var is not None and nd.id == self._loop_tok_var and seq_nm == self.seq_param:
                return True
            return False

        sj = _is_seq_j(a)
        if sj is not None and _is_seq_t(b, sj):
            return ["hist-of", copy.deepcopy(env[sj])]
        sj = _is_seq_j(b)
        if sj is not None and _is_seq_t(a, sj):
            return ["hist-of", copy.deepcopy(env[sj])]
        return None

    def _lower_sum_call(self, arg: ast.AST, env: dict[str, Any], lineno: int | None) -> Any:
        if isinstance(arg, ast.Name) and arg.id in env:
            return ["*", ["mean", copy.deepcopy(env[arg.id])], "n"]
        if not isinstance(arg, ast.GeneratorExp) or len(arg.generators) != 1:
            raise TranspileError("`sum(...)` expects a generator over `range(...)` or a sequence stream", lineno=lineno)
        gen = arg.generators[0]
        if not isinstance(gen.target, ast.Name):
            raise TranspileError("`sum(...)` comprehension target must be a variable name", lineno=lineno)
        j_var = gen.target.id
        scope, extra_w = self._parse_range_scope(gen.iter, lineno)
        if extra_w is not None:
            raise TranspileError("windowed `sum(...)` is not directly supported", lineno=lineno)

        if gen.ifs and isinstance(arg.elt, ast.Constant) and arg.elt.value in (1, 1.0, True):
            hist_e = self._try_match_hist_pred(gen.ifs, j_var, env)
            if hist_e is not None:
                return ["*", hist_e, "n"] if scope == "all" else ["*", hist_e, ["+", "pos", 1]]
            pred_e = _conjoin([self._lower_key_side_expr(c, j_var, env, wrap_key=False) for c in gen.ifs])
            if scope == "causal" and self.arch in ("hybrid", "bgdn"):
                return ["prefix-sum", ["if", pred_e, 1, 0]]
            return ["*", ["frac", pred_e], "n" if scope == "all" else ["+", "pos", 1]]

        val_e = self._lower_key_side_expr(arg.elt, j_var, env, wrap_key=False)
        if gen.ifs:
            pred_e = _conjoin([self._lower_key_side_expr(c, j_var, env, wrap_key=False) for c in gen.ifs])
            val_e = ["if", pred_e, val_e, 0]
        if scope == "causal" and self.arch in ("hybrid", "bgdn"):
            return ["prefix-sum", val_e]
        return ["*", ["mean", val_e], "n" if scope == "all" else ["+", "pos", 1]]

    def _lower_any_all_call(
        self, arg: ast.AST, env: dict[str, Any], *, is_all: bool, lineno: int | None
    ) -> Any:
        if isinstance(arg, ast.GeneratorExp) and len(arg.generators) == 1:
            gen = arg.generators[0]
            if not isinstance(gen.target, ast.Name) or gen.ifs:
                raise TranspileError("unsupported `any`/`all` comprehension", lineno=lineno)
            j_var = gen.target.id
            scope, extra_w = self._parse_range_scope(gen.iter, lineno)
            if extra_w is not None:
                raise TranspileError("unsupported range in `any`/`all` comprehension", lineno=lineno)
            pred_e = self._lower_key_side_expr(arg.elt, j_var, env, wrap_key=False)
            if is_all:
                pred_e = _negate_bool(pred_e)
            head = "prefix-or" if scope == "causal" else "exists?"
            res: Any = [head, pred_e]
            return _negate_bool(res) if is_all else res
        if isinstance(arg, ast.Name) and arg.id in env:
            pred_e = copy.deepcopy(env[arg.id])
            if is_all:
                return _negate_bool(["exists?", _negate_bool(pred_e)])
            return ["exists?", pred_e]
        raise TranspileError("`any`/`all` expects a generator over `range(...)` or a stream", lineno=lineno)

    def _try_lower_max_tuple_gen(self, call: ast.Call, env: dict[str, Any]) -> Any | None:
        """Lower `max((score_expr, val_expr) for j in range(...) [if pred])[1]` -> `(fetch (select ...) val [default])`."""
        if len(call.args) != 1 or not isinstance(call.args[0], ast.GeneratorExp):
            return None
        gen_exp = call.args[0]
        if len(gen_exp.generators) != 1 or not isinstance(gen_exp.elt, ast.Tuple) or len(gen_exp.elt.elts) != 2:
            return None
        gen = gen_exp.generators[0]
        if not isinstance(gen.target, ast.Name):
            return None
        j_var = gen.target.id
        _, extra_w = self._parse_range_scope(gen.iter, call.lineno)
        score_e = self._lower_key_side_expr(gen_exp.elt.elts[0], j_var, env, wrap_key=True)
        if _call_name(call.func) == "min":
            score_e = ["-", score_e]
        val_e = self._lower_key_side_expr(gen_exp.elt.elts[1], j_var, env, wrap_key=False)

        preds: list[Any] = []
        if extra_w is not None:
            preds.append(extra_w)
        for cond_node in gen.ifs:
            preds.append(self._lower_key_side_expr(cond_node, j_var, env, wrap_key=True))
        if preds:
            score_e = ["where", _conjoin(preds), score_e]

        default_e = None
        for kw in call.keywords:
            if kw.arg == "default":
                if isinstance(kw.value, ast.Tuple) and len(kw.value.elts) == 2:
                    default_e = self._lower_expr(kw.value.elts[1], env, in_score=False)
                else:
                    default_e = self._lower_expr(kw.value, env, in_score=False)

        if default_e is not None:
            return ["fetch", ["select", score_e], val_e, default_e]
        return ["fetch", ["select", score_e], val_e]

    def _lower_extrema_gen(
        self, kind: str, gen_exp: ast.GeneratorExp, env: dict[str, Any], lineno: int | None
    ) -> Any:
        if len(gen_exp.generators) != 1 or not isinstance(gen_exp.generators[0].target, ast.Name):
            raise TranspileError(f"unsupported `{kind}` generator expression", lineno=lineno)
        gen = gen_exp.generators[0]
        j_var = gen.target.id
        _, extra_w = self._parse_range_scope(gen.iter, lineno)
        val_e = self._lower_key_side_expr(gen_exp.elt, j_var, env, wrap_key=False)
        score_e: Any = ["key", copy.deepcopy(val_e)]
        if kind == "min":
            score_e = ["-", score_e]
        preds = [extra_w] if extra_w is not None else []
        for c in gen.ifs:
            preds.append(self._lower_key_side_expr(c, j_var, env, wrap_key=True))
        if preds:
            score_e = ["where", _conjoin(preds), score_e]
        return ["fetch", ["select", score_e], val_e]

    def _lower_argmax_key_call(self, kind: str, call: ast.Call, env: dict[str, Any]) -> Any:
        key_kw = next((k.value for k in call.keywords if k.arg == "key"), None)
        # Pattern: `max(range(len(vec_e)), key=vec_e.__getitem__)` -> `(argmax-vec vec_e)`
        if (
            isinstance(key_kw, ast.Attribute)
            and key_kw.attr == "__getitem__"
            and isinstance(call.args[0], ast.Call)
            and _call_name(call.args[0].func) == "range"
            and len(call.args[0].args) == 1
            and isinstance(call.args[0].args[0], ast.Call)
            and _call_name(call.args[0].args[0].func) == "len"
        ):
            vec_e = self._lower_expr(key_kw.value, env, in_score=False)
            return ["argmax-vec" if kind == "max" else "argmin-vec", vec_e]

        _, extra_w = self._parse_range_scope(call.args[0], call.lineno)
        if not isinstance(key_kw, ast.Lambda) or len(key_kw.args.args) != 1:
            raise TranspileError(f"`{kind}(..., key=...)` requires a 1-arg lambda", lineno=call.lineno)
        j_var = key_kw.args.args[0].arg
        score_e = self._lower_key_side_expr(key_kw.body, j_var, env, wrap_key=True)
        if kind == "min":
            score_e = ["-", score_e]
        if extra_w is not None:
            score_e = ["where", extra_w, score_e]
        return ["fetch", ["select", score_e], "pos"]

    # --- Small AST utility checks ---

    def _is_len_seq(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and _call_name(node.func) == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == self.seq_param
        )

    def _is_denom_n(self, node: ast.AST) -> bool:
        if self._is_len_seq(node):
            return True
        if isinstance(node, ast.Name) and node.id in self.len_vars:
            return True
        try:
            return _eval_const(node, self.consts) == self.n
        except _NotConst:
            return False

    def _is_denom_t_plus_1(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and self._is_loop_idx(node.left)
            and isinstance(node.right, ast.Constant)
            and node.right.value == 1
        )

    @staticmethod
    def _collect_assigned_names(stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for s in stmts:
            for child in ast.walk(s):
                if isinstance(child, ast.Assign):
                    for t in child.targets:
                        if isinstance(t, ast.Name):
                            names.add(t.id)
                elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
                    names.add(child.target.id)
                elif isinstance(child, ast.AugAssign) and isinstance(child.target, ast.Name):
                    names.add(child.target.id)
        return names

    @staticmethod
    def _collect_subscript_assigned_names(stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for s in stmts:
            for child in ast.walk(s):
                if isinstance(child, ast.Assign):
                    for t in child.targets:
                        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                            names.add(t.value.id)
                elif isinstance(child, ast.AugAssign) and isinstance(child.target, ast.Subscript):
                    if isinstance(child.target.value, ast.Name):
                        names.add(child.target.value.id)
        return names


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
    # Prefer a function decorated with `@shrdlu_program`
    for fn in funcs:
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Call) and _call_name(dec.func) in ("shrdlu_program", "transpile.shrdlu_program"):
                return fn
    # Next prefer canonical detranspiler entry names (`run`, `step_stream`)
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
    out: int | None = None,
    readout: str | None = None,
    causal: bool | None = None,
    nope: bool | None = None,
    tokenizer: str | None = None,
    simplify: bool = True,
) -> shrdlu.Program:
    """Lower a Python function or source string into a checked `shrdlu.Program`."""
    runtime_spec: dict[str, Any] = {}
    consts: dict[str, Any] = {}

    if callable(source):
        runtime_spec = dict(getattr(source, "_shrdlu_spec", {}) or {})
        try:
            cv = inspect.getclosurevars(source)
            for k, v in {**cv.globals, **cv.nonlocals}.items():
                if isinstance(v, (int, float, bool, str, type(None), tuple, list, set, frozenset, dict, Rule)):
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

    # Evaluate module-level constant bindings (keeping AST fallback for lambda-based `RULES`)
    ast_consts: dict[str, ast.AST] = {}
    for stmt in mod.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            nm = stmt.targets[0].id
            try:
                consts[nm] = _eval_const(stmt.value, consts)
            except _NotConst:
                ast_consts[nm] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            nm = stmt.target.id
            try:
                consts[nm] = _eval_const(stmt.value, consts)
            except _NotConst:
                ast_consts[nm] = stmt.value

    fn_node = _select_target_function(mod)
    ast_spec = _extract_decorator_spec(fn_node, consts)

    # Merge metadata: defaults < AST decorator < runtime decorator < explicit kwargs
    spec: dict[str, Any] = {
        "arch": "hybrid",
        "n": 8,
        "vocab": None,
        "out": 2,
        "readout": "all",
        "causal": None,
        "nope": None,
        "tokenizer": None,
    }
    spec.update(ast_spec)
    spec.update(runtime_spec)
    for key, val in (
        ("arch", arch),
        ("n", n),
        ("vocab", vocab),
        ("out", out),
        ("readout", readout),
        ("causal", causal),
        ("nope", nope),
        ("tokenizer", tokenizer),
    ):
        if val is not None:
            spec[key] = val

    eff_arch = str(spec["arch"])
    if eff_arch not in shrdlu.ARCHES:
        raise TranspileError(f"unsupported arch {eff_arch!r}; expected one of {shrdlu.ARCHES}", lineno=fn_node.lineno)
    eff_causal = (eff_arch in ("hybrid", "bgdn")) if spec["causal"] is None else bool(spec["causal"])
    eff_nope = (eff_arch in ("hybrid", "bgdn")) if spec["nope"] is None else bool(spec["nope"])
    if eff_arch in ("hybrid", "bgdn"):
        eff_causal = True
        eff_nope = True

    eff_readout = str(spec["readout"])
    if eff_readout not in ("all", "last"):
        raise TranspileError(f"readout must be 'all' or 'last', got {eff_readout!r}", lineno=fn_node.lineno)

    tp = _Transpiler(
        fn_node,
        consts=consts,
        ast_consts=ast_consts,
        arch=eff_arch,
        n=int(spec["n"]),
        vocab=None if spec["vocab"] is None else int(spec["vocab"]),
        out=int(spec["out"]),
        readout=eff_readout,
        causal=eff_causal,
        nope=eff_nope,
        tokenizer=spec["tokenizer"],
    )
    prog = tp.transpile()
    issues = shrdlu.check_program(prog)
    if issues:
        raise TranspileError("transpiled shrdlu failed validation: " + "; ".join(issues), lineno=fn_node.lineno)

    if simplify:
        prog = shrdlu_opt.simplify_shrdlu(prog)
        issues2 = shrdlu.check_program(prog)
        if issues2:
            raise TranspileError("simplified shrdlu failed validation: " + "; ".join(issues2), lineno=fn_node.lineno)
    return prog


def transpile_to_text(source: str | Callable[..., Any], **kwargs: Any) -> str:
    """Transpile Python to a prettified `.shrdlu` source string."""
    prog = transpile(source, **kwargs)
    return shrdlu_opt.prettify_shrdlu(prog)


def compile_python(source: str | Callable[..., Any], **kwargs: Any) -> tuple[shrdlu.Program, asm.Listing]:
    """Transpile Python to `shrdlu.Program` and compile it directly to an `etaoin` `asm.Listing`."""
    prog = transpile(source, **kwargs)
    lst = compile_mod.compile_program(prog)
    return prog, lst
