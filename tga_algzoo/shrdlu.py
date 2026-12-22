"""shrdlu, a small Scheme for TGA programs (docs/shrdlu.md): the reader, the size of a program, and
the reference interpreter, which runs a program on a whole batch of inputs at once.

A program file holds one `(define (name x) body)`, after `;` comments. Its text shares etaoin's
reader (`asm.read`). The interpreter works in numpy and knows nothing about TGA: it says what a
program means, and the compiler (`compile.py`) is checked against it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .asm import num, read

NONE = -1000.0   # `none` while a program runs; `run` replaces it with the class asked for
REDUCTIONS = ("count", "sum", "prod", "any", "all", "maximum", "minimum", "average", "average-by",
              "the", "find", "first", "last")


def _near(a, b):
    return np.exp(-((a - b) ** 2) / 2)


def _below(a, b):
    return 1 / (1 + np.exp(a - b))


def _fold(f):
    def fold(a, *rest):
        for b in rest:
            a = f(a, b)
        return a
    return fold


OPS = {
    "+": lambda a, *b: _fold(np.add)(np.multiply(a, 1.0), *b), "*": _fold(np.multiply), "/": np.divide, "%": np.mod, "abs": np.abs,
    "-": lambda a, *b: _fold(np.subtract)(np.multiply(a, 1.0), *b) if b else -np.multiply(a, 1.0),   # true is 1
    "=": np.equal, "!=": np.not_equal, "<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal,
    "&": _fold(np.logical_and), "|": _fold(np.logical_or), "!": np.logical_not,
    "max": _fold(np.maximum), "min": _fold(np.minimum), "avg": lambda *a: sum(a) / len(a),
    "sq": np.square, "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
    "near": _near, "below": _below, "above": lambda a, b: _below(b, a),
}


# --- programs ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Program:
    name: str
    x: str        # the input stream's name
    body: object  # nested lists of numbers and names


def parse(text: str) -> Program:
    """The one `(define (name x) body)` in `text`."""
    forms = read(text)
    if len(forms) != 1 or forms[0][0] != "define" or len(forms[0]) != 3 or len(forms[0][1]) != 2:
        raise SyntaxError("a program is one (define (name x) body)")
    _, (name, x), body = forms[0]
    return Program(name, x, body)


def load(path: str | Path) -> Program:
    return parse(Path(path).read_text())


def size(t) -> int:
    """1 a name, and for a number 1 more than its binary digits (docs/shrdlu.md, "Size")."""
    if isinstance(t, Program):
        t = t.body
    if isinstance(t, list):
        return sum(map(size, t))
    if t == "else":
        return 0
    if isinstance(t, str):
        return 1
    f = Fraction(t).limit_denominator(10**9)
    bits = lambda m: max(1, abs(m).bit_length())
    return 1 + (f < 0) + bits(f.numerator) + (bits(f.denominator) if f.denominator != 1 else 0)


def show(t) -> str:
    """One line of text for an expression or a program."""
    if isinstance(t, Program):
        return f"(define ({t.name} {t.x}) {show(t.body)})"
    if isinstance(t, list):
        return "(" + " ".join(map(show, t)) + ")"
    return t if isinstance(t, str) else num(t)


def holes(t) -> list[str]:
    """The holes in a program, `(? L1 H0)`: each names units the decompiler could not read."""
    t = t.body if isinstance(t, Program) else t
    if not isinstance(t, list):
        return []
    return [show(t)] if t and t[0] == "?" else [h for u in t for h in holes(u)]


def binder(b) -> tuple[str, bool, object]:
    """(variable, whether it ranges over values, condition or None)."""
    if isinstance(b, str):
        return b, False, None
    if len(b) > 1 and b[1] == "values":
        return b[0], True, b[2] if len(b) > 2 else None
    return b[0], False, b[1]


def rounds(t) -> tuple[object, list, object]:
    """A repeat's parts: (how many times, [(name, start, step)], result). `(repeat k (s start) step)` is
    short for `(repeat k ((s start step)) s)`."""
    _, times, streams, last = t
    return (times, streams, last) if isinstance(streams[0], list) else (times, [[*streams, last]], streams[0])


# --- the interpreter -----------------------------------------------------------------------------


@dataclass
class _Stream:
    data: np.ndarray   # [B, one axis per variable bound where it was defined, n]
    values: bool = False   # one entry per value instead, V of them


class _Run:
    """Every value is an array [B, one axis per bound variable, outermost first], broadcastable."""

    def __init__(self, x: np.ndarray, vocab: int | None, watch: bool = False) -> None:
        self.B, self.n, self.V = *x.shape, vocab
        self.over: dict[int, bool] = {}                     # axis -> whether its variable ranges over values
        self.looks: dict[str, np.ndarray] | None = {} if watch else None

    def saw(self, t, w: np.ndarray) -> None:
        """Note where a read looks: its weights on the keys, [B, queries, n]. A read that hangs on a value,
        or on two positions, isn't one head's attention, and is left out."""
        if self.looks is None:
            return
        vary = [a for a in range(1, w.ndim - 1) if w.shape[a] > 1 and (w != w.take([0], a)).any()]
        if len(vary) > 1 or vary and self.over[vary[0]]:
            return
        w = w[tuple(slice(None) if a in (0, *vary, w.ndim - 1) else 0 for a in range(w.ndim))]
        w = w if vary else w[:, None]
        w = np.broadcast_to(w, (self.B, self.n, self.n)).astype(float)
        name = show(t)
        for r in itertools.count(2):                                  # a repeat reads anew in each round
            if name not in self.looks or np.array_equal(self.looks[name], w):
                break
            name = f"{show(t)}, round {r}"
        self.looks[name] = w

    def at(self, a: np.ndarray, k: int) -> np.ndarray:
        """Pad an array made with fewer bound variables to k of them."""
        return a.reshape(a.shape + (1,) * (k + 1 - a.ndim))

    def ev(self, t, env: dict, k: int):
        if isinstance(t, (int, float)):
            return np.full((1,) * (k + 1), float(t))
        if isinstance(t, str):
            if t == "n":
                return np.full((1,) * (k + 1), float(self.n))
            if t == "none":
                return np.full((1,) * (k + 1), NONE)
            v = env[t]
            return v if isinstance(v, _Stream) else self.at(v, k)
        h, *a = t
        if not isinstance(h, str) or h in env:                        # (s e): a gather
            i = self.ev(a[0], env, k)
            s = self.ev(h, env, k)
            if self.looks is not None and not isinstance(a[0], str) and not s.values:
                self.saw(t, np.eye(self.n)[self.place(i, self.n)])
            return self.gather(s, i)
        if h == "?":
            raise ValueError(f"a program with a hole can't run: {show(t)}")
        if h == "let*":
            env = dict(env)
            for name, e in a[0]:
                env[name] = self.ev(e, env, k)
            return self.ev(a[1], env, k)
        if h == "if":
            p, u, v = (self.ev(e, env, k) for e in a)
            if isinstance(u, _Stream):
                return _Stream(np.where(p[..., None], u.data, v.data), u.values)
            return np.where(p, u, v)
        if h == "cond":
            out = self.ev(a[-1][1], env, k)
            for p, e in reversed(a[:-1]):
                out = np.where(self.ev(p, env, k), self.ev(e, env, k), out)
            return out
        if h == "repeat":
            times, streams, last = rounds(t)
            now = {name: self.ev(start, env, k) for name, start, _ in streams}
            for _ in range(int(self.ev(times, env, k).flat[0])):
                now = {name: self.ev(step, {**env, **now}, k) for name, _, step in streams}
            return self.ev(last, {**env, **now}, k)
        if h == "each":
            name, values, p = binder(a[0])
            if p is not None:
                raise SyntaxError(f"each takes no condition: {show(t)}")
            data = self.ev(a[1], self.bind(name, values, env, k), k + 1)
            return _Stream(np.broadcast_to(data, data.shape[:-1] + (self.V if values else self.n,)), values)
        if h in REDUCTIONS:
            return self.reduce(h, a, env, k)
        with np.errstate(all="ignore"):
            return OPS[h](*(self.ev(e, env, k) for e in a))

    def bind(self, name: str, values: bool, env: dict, k: int) -> dict:
        m = self.V if values else self.n
        self.over[k + 1] = values
        return {**env, name: np.arange(m, dtype=float).reshape((1,) * (k + 1) + (m,))}

    def place(self, i: np.ndarray, m: int) -> np.ndarray:
        return np.clip(np.nan_to_num(i), 0, m - 1).astype(np.int64)

    def gather(self, s: _Stream, i: np.ndarray) -> np.ndarray:
        d = s.data
        d = d.reshape(d.shape[:-1] + (1,) * (i.ndim + 1 - d.ndim) + d.shape[-1:])
        lead = np.broadcast_shapes(d.shape[:-1], i.shape)
        d, i = np.broadcast_to(d, lead + d.shape[-1:]), np.broadcast_to(i, lead)
        return np.take_along_axis(d, self.place(i, d.shape[-1])[..., None], -1)[..., 0]

    def reduce(self, h: str, a: list, env: dict, k: int) -> np.ndarray:
        t = [h, *a]
        name, values, p = binder(a[0])
        if h in ("count", "any", "all") and p is not None and len(a) == 1:
            p, a = None, [a[0], p]                                    # (count (j p)) is (count j p)
        m = self.V if values else self.n
        env = self.bind(name, values, env, k)
        full = lambda t: np.broadcast_to(t, t.shape[:-1] + (m,))
        on = np.ones((1,) * (k + 1) + (m,), bool) if p is None else full(self.ev(p, env, k + 1)).astype(bool)
        if h == "find":
            a = [a[0], name]
        e = [self.ev(u, env, k + 1) for u in a[1:]]
        saw = (lambda w: None) if values else (lambda w: self.saw(t, w))
        if h in ("the", "find"):
            on = self.best(p, on, env, k)
            if h == "find":                                           # any one of the best: take the first
                on = on & (np.cumsum(on, -1) == 1)
            saw(on)
            return (on * e[0]).sum(-1) / on.sum(-1)
        if h in ("first", "last"):
            pick = on.argmax(-1) if h == "first" else m - 1 - on[..., ::-1].argmax(-1)
            saw(on & (np.arange(m) == pick[..., None]))
            v = np.broadcast_to(e[0], np.broadcast_shapes(e[0].shape, on.shape))
            pick = np.broadcast_to(pick, v.shape[:-1])
            return np.where(on.any(-1), np.take_along_axis(v, pick[..., None], -1)[..., 0], e[1][..., 0])
        if h == "average-by":
            w = np.where(on, np.exp(e[0] - full(e[0]).max(-1, keepdims=True)), 0.0)
            saw(full(w))
            return (w * e[1]).sum(-1) / full(w).sum(-1)
        if h in ("maximum", "minimum"):                               # of nothing: the end of e's range
            worst = e[0].min() if h == "maximum" else e[0].max()
            v = np.where(on, e[0], worst)
            best = v.max(-1) if h == "maximum" else v.min(-1)
            saw(on & (v == best[..., None]))
            return best
        v = full(e[0].astype(float))
        saw(on & (v != 0) if h in ("count", "any", "all") else on)
        if h == "any":
            return (on & (v != 0)).any(-1)
        if h == "all":
            return (~on | (v != 0)).all(-1)
        if h == "prod":
            return np.where(on, v, 1.0).prod(-1)
        total = np.where(on, v, 0.0).sum(-1)
        with np.errstate(all="ignore"):
            return total / np.broadcast_to(on, np.broadcast_shapes(on.shape, v.shape)).sum(-1) if h == "average" else total

    def best(self, p, on: np.ndarray, env: dict, k: int) -> np.ndarray:
        """The best matches: every match, or with none the closest misses of an `=`, or else all."""
        hit = on.any(-1, keepdims=True)
        if hit.all():
            return on
        miss = np.ones_like(on)
        if isinstance(p, list) and p[0] == "=":
            gap = np.abs(self.ev(p[1], env, k + 1) - self.ev(p[2], env, k + 1))
            miss = gap == gap.min(-1, keepdims=True)
        return np.where(hit, on, miss)


def run(p: Program, x, vocab: int | None = None, none: float = NONE) -> np.ndarray:
    """The program's answers: [B, n] for a stream, [B] for one value. `none` is what `none` becomes."""
    x = np.asarray(x, dtype=float)
    r = _Run(x, vocab)
    out = r.ev(p.body, {p.x: _Stream(x)}, 0)
    if isinstance(out, _Stream) and out.values:
        raise ValueError("a program answers at positions, not at values")
    out = np.broadcast_to(out.data, x.shape) if isinstance(out, _Stream) else np.broadcast_to(out, x.shape[:1])
    return np.where(out == NONE, none, out).astype(float)
