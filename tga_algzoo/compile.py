"""The compiler: a shrdlu program to the etaoin listing with the fewest units (docs/compiler.md).

The program says what each head is for. Each of its reductions over positions becomes one attention
head, by one of the catalog's patterns, and everything else happens at one position, in MLP units
and the readout. How is decided by search, on the program's own values over its inputs:

- A reduction that adds up (`count`, `sum`, `average`, `any`, `all`) is a uniform head. Its OV units
  are a basis of what the queries ask of the keys, so `(count j (= (x j) (x i)))` takes V - 1.
- A reduction that selects (`the`, `find`, `first`, `last`, `maximum`, `minimum`) is a hard head. Small
  sets of QK channels are tried in order of size, and a linear program finds the gains that put
  every query's right key on top, or shows that no gains do.
- The answer needs only the right class on top, so a second linear program looks for a readout
  with no MLP units, then for one with as few as it can find.

Only discrete inputs compile, since the values are tabulated. Nothing here depends on a task.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from . import shrdlu
from .asm import Listing, interpret
from .shrdlu import NONE, OPS, Program, binder

GAIN = 1e5       # the largest QK gain a head may use
GAP = 22.0       # logits by which a hard head's right key must win
RHO = 1000.0     # what every read is divided by: the residual's RMS, held there by (d 0)
ADDS = ("count", "sum", "average", "any", "all")
PICKS = ("the", "find", "first", "last", "maximum", "minimum")
MIRROR = {"=": "=", "!=": "!=", "<": ">", ">": "<", "<=": ">=", ">=": "<="}


class CannotCompile(ValueError):
    """The program is outside what the patterns cover."""


# --- resolving names -----------------------------------------------------------------------------
# An expression becomes a tree of tuples whose variables are positions: ("tok", i), ("pos", i),
# ("num", c), ("op", name, ...), ("pick", ((p, e), ...), default) for a choice among cases, and
# ("red", kind, p, e, d, i), a reduction seen from position i. Inside a "red" the query is "i" and
# the key "j". Value binders unroll and `let*` and `repeat` disappear.


def _rename(t, m: dict):
    if not isinstance(t, tuple):
        return t
    if t[0] in ("tok", "pos"):
        return (t[0], m.get(t[1], t[1]))
    if t[0] == "red":
        return (*t[:5], m.get(t[5], t[5]))
    return tuple(_rename(u, m) for u in t)


def _free(t) -> set:
    if not isinstance(t, tuple):
        return set()
    if t[0] in ("tok", "pos"):
        return {t[1]}
    if t[0] == "red":
        return {t[5]} - {None}
    return set().union(*(_free(u) for u in t))


def _num(c) -> tuple:
    return ("num", float(c))


def _op(h: str, *a) -> tuple:
    if h == "if" and a[0][0] == "num":
        return a[1] if a[0][1] else a[2]
    if all(u[0] == "num" for u in a):
        if h == "if":
            return a[1] if a[0][1] else a[2]
        return _num(OPS[h](*(np.float64(u[1]) for u in a)))
    if h in ("&", "*"):
        a = tuple(u for u in a if u != _num(1))
        if any(u == _num(0) for u in a):
            return _num(0)
        if len(a) == 1:
            return a[0]
    return ("op", h, *a)


class _List:
    """A list with one entry per value, `(each (v values) e)`: from a value's tree to the entry's."""

    def __init__(self, entry) -> None:
        self.entry = entry

    def __call__(self, v) -> tuple:
        return self.entry(v)


class _Resolver:
    def __init__(self, p: Program, n: int, vocab: int) -> None:
        self.n, self.V, self.fresh = n, vocab, itertools.count()
        self.env = {p.x: lambda v: ("tok", v)}

    def stream(self, t, env):
        """A stream, as a function from a variable to a tree."""
        if isinstance(t, str):
            return env[t]
        if t[0] == "each" and binder(t[1])[1]:
            return _List(lambda u: self.go(t[2], {**env, binder(t[1])[0]: u}))
        if t[0] == "each":
            v = next(self.fresh)
            body = self.go(t[2], {**env, t[1]: ("pos", v)})
            return lambda u: _rename(body, {v: u})
        if t[0] == "let*":
            env = self.let(t[1], env)
            return self.stream(t[2], env)
        if t[0] == "repeat":
            return self.stream(shrdlu.rounds(t)[2], self.loop(t, env))
        raise CannotCompile(f"not a stream: {shrdlu.show(t)}")

    def loop(self, t, env):
        """The names a repeat leaves behind, each bound to its stream after the last round."""
        times, streams, _ = shrdlu.rounds(t)
        now = {name: self.stream(start, env) for name, start, _ in streams}
        for _ in range(int(self.go(times, env)[1])):
            now = {name: self.stream(step, {**env, **now}) for name, _, step in streams}
        return {**env, **now}

    def let(self, pairs, env):
        env = dict(env)
        for name, e in pairs:
            env[name] = self.stream(e, env) if self.is_stream(e, env) else self.go(e, env)
        return env

    def is_stream(self, t, env) -> bool:
        if isinstance(t, str):
            return callable(env.get(t))
        if not isinstance(t, list):
            return False
        if t[0] == "repeat":
            return self.is_stream(shrdlu.rounds(t)[2], self.loop(t, env))
        return t[0] == "each" or (t[0] == "let*" and self.is_stream(t[2], self.let(t[1], env)))

    def go(self, t, env):
        if isinstance(t, (int, float)):
            return _num(t)
        if isinstance(t, str):
            return _num(self.n) if t == "n" else _num(NONE) if t == "none" else env[t]
        h, *a = t
        if h == "?":
            raise CannotCompile(f"a hole: {shrdlu.show(t)}")
        if not isinstance(h, str) or h in env:                             # a gather
            s, i = self.stream(h, env), self.go(a[0], env)
            if isinstance(s, _List):
                return s(i)
            if i[0] == "pos":
                return s(i[1])
            v = next(self.fresh)
            return self.reduction("the", v, _op("=", ("pos", v), i), s(v), None)
        if h == "let*":
            return self.go(a[1], self.let(a[0], env))
        if h == "repeat":
            return self.go(shrdlu.rounds(t)[2], self.loop(t, env))
        if h == "cond":
            out = self.go(a[-1][1], env)
            for p, e in reversed(a[:-1]):
                out = _op("if", self.go(p, env), out if e is None else self.go(e, env), out)
            return out
        if h in shrdlu.REDUCTIONS:
            name, values, p = binder(a[0])
            if h in ("count", "any", "all") and len(a) == 1:
                p, a = None, [a[0], p]
            if h == "find":
                a = [a[0], name]
            if values:
                cases = []
                for c in range(self.V):
                    e2 = {**env, name: _num(c)}
                    cases.append((_num(1) if p is None else self.go(p, e2), *(self.go(u, e2) for u in a[1:])))
                return ("pick", h, tuple(cases))
            v = next(self.fresh)
            e2 = {**env, name: ("pos", v)}
            p, e = _num(1) if p is None else self.go(p, e2), self.go(a[1], e2)
            if h in ("count", "any"):                                      # the same thing, said in p
                p, e = _op("&", p, e), _num(1)
            d = self.go(a[2], env) if h in ("first", "last") else None
            return self.reduction(h, v, p, e, d)
        return _op(h, *(self.go(e, env) for e in a))

    def reduction(self, h, v, p, e, d):
        q = _free((p, e, d)) - {v}
        if len(q) > 1:
            raise CannotCompile("a reduction that reads two outer positions")
        q = next(iter(q), None)
        m = {v: "j", q: "i"}
        return ("red", h, _rename(p, m), _rename(e, m), _rename(d, m), q)


def resolve(p: Program, n: int, vocab: int):
    """(tree seen from "i", whether it is a stream)."""
    r = _Resolver(p, n, vocab)
    if r.is_stream(p.body, r.env):
        s = r.stream(p.body, r.env)
        if isinstance(s, _List):
            raise CannotCompile("a program answers at positions, not at values")
        return s("i"), True
    return r.go(p.body, r.env), False


# --- values --------------------------------------------------------------------------------------


class _Values:
    """Trees evaluated on a batch: [B, i, j], with 1 where a tree doesn't mention the variable."""

    def __init__(self, x: np.ndarray, vocab: int) -> None:
        self.x, (self.B, self.n), self.V = x.astype(float), x.shape, vocab
        self.memo: dict = {}

    def __call__(self, t) -> np.ndarray:
        """A tree seen from one position: [B, n]."""
        v = next(iter(_free(t)), "i")
        a = self.ev(_rename(t, {v: "i"}))[:, :, 0]
        return np.broadcast_to(a, (self.B, self.n))

    def ev(self, t) -> np.ndarray:
        if t not in self.memo:
            self.memo[t] = self._ev(t)
        return self.memo[t]

    def _ev(self, t) -> np.ndarray:
        h = t[0]
        side = lambda a, v: a[:, None, :] if v == "j" else a[:, :, None]
        if h == "num":
            return np.full((1, 1, 1), t[1])
        if h == "tok":
            return side(self.x, t[1])
        if h == "pos":
            return side(np.arange(self.n, dtype=float)[None], t[1])
        if h == "op":
            if t[1] == "if":
                return np.where(*(self.ev(u) for u in t[2:]))
            with np.errstate(all="ignore"):
                return np.asarray(OPS[t[1]](*(self.ev(u) for u in t[2:])), dtype=float)
        if h == "pick":
            cases = [np.broadcast_arrays(*(self.ev(u) for u in c)) for c in t[2]]
            shape = np.broadcast_shapes(*(c[0].shape for c in cases))
            p, e = (np.stack([np.broadcast_to(c[m], shape) for c in cases], -1) for m in (0, 1))
            d = np.broadcast_to(cases[0][2], shape) if len(cases[0]) > 2 else None
            return reduce(t[1], p != 0, e, d)
        if h == "red":
            return side(self.head(t[:5]), t[5])
        raise CannotCompile(f"unknown form {h}")

    def head(self, t) -> np.ndarray:
        """A reduction at every query: [B, n]."""
        if ("head", t) not in self.memo:
            _, kind, p, e, d = t
            full = lambda u: np.broadcast_to(self.ev(u), (self.B, self.n, self.n))
            on = self.matches(p) if kind in ("the", "find") else full(p) != 0
            self.memo["head", t] = reduce(kind, on, full(e), None if d is None else full(d)[..., 0])
        return self.memo["head", t]

    def matches(self, p) -> np.ndarray:
        """Every key that matches; with none, the closest misses of an `=`, or else every key."""
        full = lambda u: np.broadcast_to(self.ev(u), (self.B, self.n, self.n))
        on = full(p) != 0
        gap = np.abs(full(p[2]) - full(p[3])) if p[:2] == ("op", "=") else np.zeros_like(on, float)
        return np.where(on.any(-1, keepdims=True), on, gap == gap.min(-1, keepdims=True))


def reduce(kind: str, p: np.ndarray, e: np.ndarray, d) -> np.ndarray:
    """A reduction over the last axis, where `p` holds."""
    if kind in ("first", "last"):
        m = p.shape[-1]
        i = p.argmax(-1) if kind == "first" else m - 1 - p[..., ::-1].argmax(-1)
        return np.where(p.any(-1), np.take_along_axis(e, i[..., None], -1)[..., 0], d)
    if kind in ("maximum", "minimum"):
        up = kind == "maximum"
        v = np.where(p, e, e.min() if up else e.max())
        return v.max(-1) if up else v.min(-1)
    if kind == "any":
        return (p & (e != 0)).any(-1).astype(float)
    if kind == "all":
        return (~p | (e != 0)).all(-1).astype(float)
    if kind == "prod":
        return np.where(p, e, 1.0).prod(-1)
    if kind == "find":
        p = p & (np.cumsum(p, -1) == 1)
    if kind in ("the", "find", "average"):
        with np.errstate(all="ignore"):
            return np.where(p, e, 0.0).sum(-1) / p.sum(-1)
    return np.where(p, e, 0.0).sum(-1)


# --- linear programs -----------------------------------------------------------------------------


def _distinct(rows: np.ndarray) -> np.ndarray:
    """Indices of one row of each kind."""
    w = np.random.default_rng(0).normal(size=rows.shape[1])
    return np.unique(np.round(rows @ w, 7), return_index=True)[1]


def _cuts(rows: np.ndarray, solve, slack, start: int = 400, rounds: int = 14):
    """Solve on a few rows, add the worst broken ones, and repeat. None when infeasible."""
    if len(rows) == 0:
        return solve(rows)
    rng = np.random.default_rng(0)
    use = np.unique(rng.permutation(len(rows))[:start])
    for _ in range(rounds):
        sol = solve(rows[use])
        if sol is None:
            return None
        s = slack(rows, sol)
        bad = np.flatnonzero(s < -1e-6)
        if not len(bad):
            return sol
        worst = bad[np.argsort(s[bad])]
        use = np.union1d(use, np.concatenate([worst[:start], rng.permutation(bad)[:start]]))
    return None


def _gains(Z: np.ndarray) -> np.ndarray | None:
    """γ with Z γ >= GAP on every row, the largest of them as small as possible."""
    def solve(z):
        c = z.shape[1]
        A = np.block([[-z, np.zeros((len(z), 1))], [np.eye(c), -np.ones((c, 1))], [-np.eye(c), -np.ones((c, 1))]])
        b = np.r_[-GAP * np.ones(len(z)), np.zeros(2 * c)]
        r = linprog(np.r_[np.zeros(c), 1], A_ub=A, b_ub=b, bounds=[(None, None)] * c + [(0, GAIN)], method="highs")
        return r.x[:c] if r.status == 0 else None
    return _cuts(Z, solve, lambda z, g: z @ g - GAP * (1 - 1e-6))


def _remaining(base: np.ndarray, ramps: np.ndarray, have: np.ndarray, t: np.ndarray, sets: list) -> np.ndarray:
    """How much of `t` is left (its squared error) once each set of ramps, each times any read of
    `base`, joins the columns it already `have`. All the sets at once, from their Gram matrices."""
    if not sets:
        return np.zeros(0)
    u, sv, _ = np.linalg.svd(have, full_matrices=False)
    q = u[:, sv > 1e-9 * max(sv[0], 1e-300)]
    r = t - q @ (q.T @ t)
    B = base[:, None, :] * ramps[:, :, None]                       # [rows, ramps, reads]
    B = B / (np.sqrt((B**2).mean(0, keepdims=True)) + 1e-12)
    m, f = B.shape[1:]
    B = B.reshape(len(B), m * f)
    B = (B - q @ (q.T @ B)).reshape(len(B), m, f)
    if len(sets[0]) == 1:
        B = B[:, [k for k, in sets]].transpose(1, 0, 2)
        g, c = B.transpose(0, 2, 1) @ B + 1e-7 * B.shape[1] * np.eye(f), np.einsum("mrf,r->mf", B, r)
        return (r**2).sum() - (c * np.linalg.solve(g, c[..., None])[..., 0]).sum(1)
    flat = B.reshape(len(B), m * f)
    gram, against = flat.T @ flat, flat.T @ r
    pick = np.array([[k * f + j for k in ks for j in range(f)] for ks in sets])
    out = []
    for part in np.array_split(pick, len(pick) // 2000 + 1):
        g = gram[part[:, :, None], part[:, None, :]] + 1e-7 * len(B) * np.eye(part.shape[1])
        c = against[part]
        out.append((c * np.linalg.solve(g, c[..., None])[..., 0]).sum(1))
    return (r**2).sum() - np.concatenate(out)


@cache
def _dip(n: int) -> tuple[float, ...]:
    """The fewest frequencies whose cosines of i - j can hold i itself below every earlier key while
    leaving room to prefer later keys: with some slope R, Σ a_w cos(w d) - R d is at its lowest at
    d = 0 and falls from d = 1 on."""
    grid = [math.pi * k / (2 * n) for k in range(1, 2 * n + 1)]
    d = np.arange(n)
    for m in range(1, n + 1):
        best = (math.inf, ())
        for ws in itertools.combinations(grid, m):
            K = np.c_[np.cos(np.outer(d, ws)), -d]
            A = np.concatenate([K[:1] - K[1:], K[2:] - K[1:-1]])
            A = np.block([[A, np.zeros((len(A), 1))], [np.eye(m, m + 1), -np.ones((m, 1))], [-np.eye(m, m + 1), -np.ones((m, 1))]])
            r = linprog(np.r_[np.zeros(m + 1), 1], A_ub=A, b_ub=np.r_[-np.ones(len(d) * 2 - 3), np.zeros(2 * m)],
                        bounds=[(None, None)] * (m + 1) + [(0, 1e3)], method="highs")
            if r.status == 0 and r.fun < best[0]:
                best = (r.fun, ws)
        if best[1]:
            return best[1]
    raise CannotCompile("no kernel sets a token apart from the ones before it")


def _classifier(F: np.ndarray, y: np.ndarray, C: int, units: int = 0, seen: _Seen | None = None,
                cost: np.ndarray | None = None) -> np.ndarray | None:
    """W [C, f] whose right class wins every row of F by 1. The last `units` columns cost extra, so
    few of them are used. `seen` carries what earlier tries on the same rows learned."""
    f = F.shape[1]
    scale = np.abs(F).max(0) + 1e-12
    F = np.round(F / scale, 7)                                    # the solver fails on 1e-10s
    seen = _Seen() if seen is None else seen
    cost = np.ones(units) if cost is None else cost
    ruled = []                                                    # whether the last None was a proof

    def solve(idx, core=False):
        k = len(idx)
        rows, cols, vals = [], [], []
        others = np.array([[c for c in range(C) if c != v] for v in range(C)])[y[idx]].reshape(-1)   # [k (C-1)]
        r = np.arange(k * (C - 1))
        at = np.repeat(idx, C - 1)
        for sign, cls in ((-1, y[at]), (1, others)):
            rows.append(np.repeat(r, f))
            cols.append((cls[:, None] * f + np.arange(f)).reshape(-1))
            vals.append((sign * F[at]).reshape(-1))
        N = C * f
        m = k * (C - 1)
        big = np.arange(units)                                    # |W[c, unit]| <= t_unit
        for s in (1, -1):
            for c in range(C):
                rows.append(m + big), cols.append(c * f + f - units + big), vals.append(np.full(units, s))
                rows.append(m + big), cols.append(N + big), vals.append(-np.ones(units))
                m += units
        M = k * (C - 1)
        if core:                                                   # the least total violation, and the rows that set it
            A = coo_matrix((np.r_[np.concatenate(vals[:2]), -np.ones(M)],
                            (np.r_[np.concatenate(rows[:2]), np.arange(M)],
                             np.r_[np.concatenate(cols[:2]), N + np.arange(M)])), (M, N + M)).tocsr()
            res = linprog(np.r_[np.zeros(N), np.ones(M)], A_ub=A, b_ub=-np.ones(M), options={"time_limit": 5.0},
                          bounds=[(-1e5, 1e5)] * N + [(0, None)] * M, method="highs")
            return np.unique(at[np.abs(res.ineqlin.marginals) > 1e-9]) if res.status == 0 else None
        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (m, N + units)).tocsr()
        b = np.r_[-np.ones(M), np.zeros(m - M)]
        res = linprog(np.r_[np.zeros(N), cost], A_ub=A, b_ub=b, options={"time_limit": 5.0},
                      bounds=[(-1e5, 1e5)] * N + [(0, None)] * units, method="highs")
        ruled[:] = [res.status == 2]
        return res.x[:N].reshape(C, f) if res.status == 0 else None

    def slack(idx, W):
        s = F[idx] @ W.T
        right = np.take_along_axis(s, y[idx][:, None], 1)[:, 0].copy()
        np.put_along_axis(s, y[idx][:, None], -np.inf, 1)
        return right - s.max(1) - 1 + 1e-5

    for rows in seen.cores[-4:][::-1]:                             # what ruled out the last ones often rules this out
        if solve(rows) is None and ruled[0]:
            return None
    use = np.union1d(np.random.default_rng(0).permutation(len(F))[:60], np.array(sorted(seen.hard), int))
    for _ in range(40):
        W = solve(use)
        if W is None:
            core = solve(use, core=True) if ruled[0] else None
            if core is not None and len(core):
                seen.cores.append(core)
            return None
        gap = slack(np.arange(len(F)), W)
        bad = np.flatnonzero(gap < -1e-6)
        if not len(bad):
            return W / scale
        new = bad[np.argsort(gap[bad])][:: max(1, len(bad) // 60)][:60]
        seen.hard.update(new.tolist())
        use = np.union1d(use, new)
    return None


@dataclass
class _Seen:
    """What tries at a readout on the same rows have in common: the rows that broke some of them, and
    small sets of rows that no readout of an earlier try could get right."""

    hard: set = field(default_factory=set)
    cores: list = field(default_factory=list)


# --- the machine being built ---------------------------------------------------------------------


@dataclass
class Unit:
    kind: str            # "ov" or "mlp"
    layer: int
    gate: dict           # a read: {feature name: coefficient}
    up: dict
    head: int = -1
    out: str = ""        # the feature it writes


@dataclass
class Head:
    layer: int
    channels: list       # (q read, k read, γ)
    units: list = field(default_factory=list)


@dataclass
class _State:
    """Features by name, each with its values [B, n] and the half step it is ready at: 0 for the
    embedding, 2l + 1 after layer l's attention, 2l + 2 after its MLP."""

    data: dict
    ready: dict
    heads: list
    mlps: list
    made: dict           # reductions already compiled: tree -> (features, ready)

    def copy(self) -> _State:
        return _State(dict(self.data), dict(self.ready), list(self.heads), list(self.mlps), dict(self.made))

    @property
    def units(self) -> int:
        return sum(len(h.channels) + len(h.units) for h in self.heads) + len(self.mlps)

    @property
    def layers(self) -> int:
        return 1 + max([h.layer for h in self.heads] + [u.layer for u in self.mlps] + [0])


def _inverse_silu(y: np.ndarray) -> np.ndarray:
    """x with silu(x) = y, for y above -0.278."""
    x = np.where(y < 0, y, np.maximum(y, 0.0))
    for _ in range(60):
        s = 1 / (1 + np.exp(-x))
        x = x - (x * s - y) / np.maximum(s * (1 + x * (1 - s)), 0.05)
    return x


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-np.clip(x, -500, 500)))


class Compiler:
    def __init__(self, p: Program, n: int, vocab: int, classes: int, none: int | None = None, *,
                 causal: bool = False, x: np.ndarray | None = None) -> None:
        self.p, self.n, self.V, self.C, self.causal = p, n, vocab, classes, causal
        self.none = NONE if none is None else none
        self.x = inputs(n, vocab) if x is None else np.asarray(x)
        self.hints: list[dict] = []
        self.val = _Values(self.x, vocab)
        self.tree, self.every = resolve(p, n, vocab)
        self.choice, self.deep, self.beat = {}, False, math.inf

    # ---- reads
    def embedding(self) -> _State:
        s = _State({}, {}, [], [], {})
        for v in range(self.V):
            s.data[f"x={v}"], s.ready[f"x={v}"] = (self.x == v).astype(float), 0
        for t in range(self.n):
            s.data[f"i={t}"], s.ready[f"i={t}"] = np.broadcast_to(np.arange(self.n) == t, self.x.shape).astype(float), 0
        return s

    def matrix(self, s: _State, names: list[str], at=None) -> np.ndarray:
        at = slice(None) if at is None else at
        cols = [np.ones(self.x.shape)[:, at].reshape(-1) if m == "one" else s.data[m][:, at].reshape(-1) for m in names]
        return np.stack(cols, 1)

    def linear(self, s: _State, target: np.ndarray, ready: int) -> dict | None:
        """`target` [B, n] as a read of the features ready by then, or None. Prefers few of them."""
        tok, pos = [f"x={v}" for v in range(self.V)], [f"i={t}" for t in range(self.n)]
        made = [m for m, r in s.ready.items() if 0 < r <= ready]
        near = lambda a: np.abs(a - target).max() <= 1e-9 * (1 + np.abs(target).max())
        if near(target[0, 0]):
            return {"one": float(target[0, 0])} if abs(target[0, 0]) > 1e-12 else {}
        if near(target[0]):
            return {m: float(c) for m, c in zip(pos, target[0]) if abs(c) > 1e-12}
        table = np.bincount(self.x.reshape(-1), target.reshape(-1), self.V) / np.maximum(np.bincount(self.x.reshape(-1), minlength=self.V), 1)
        if near(table[self.x]):
            return {m: float(c) for m, c in zip(tok, table) if abs(c) > 1e-12}
        for names in (tok[1:] + pos, *([m, "one"] for m in made), made + ["one"], made + tok, made + pos,
                      made + tok[1:] + pos):
            if not names:
                continue
            c = self.solve(self.matrix(s, names), target.reshape(-1))
            if c is not None:
                return {m: v for m, v in zip(names, c) if abs(v) > 1e-9}
        return None

    @staticmethod
    def solve(F: np.ndarray, t: np.ndarray, tol: float = 1e-7) -> np.ndarray | None:
        """Exact least squares, on a sample first."""
        step = max(1, len(F) // 3000)
        c = np.linalg.lstsq(F[::step], t[::step], rcond=1e-10)[0]
        if np.abs(F[::step] @ c - t[::step]).max() > tol * (1 + np.abs(t).max()):
            return None
        i = _distinct(np.c_[F, t])
        c = np.linalg.lstsq(F[i], t[i], rcond=1e-10)[0]
        c = np.where(np.abs(c - np.round(c, 6)) < 1e-8, np.round(c, 6), c)
        return c if np.abs(F[i] @ c - t[i]).max() <= tol * (1 + np.abs(t).max()) else None

    def add(self, s: _State, name: str, data: np.ndarray, ready: int) -> str:
        s.data[name], s.ready[name] = data, ready
        return name

    # ---- one position: MLP units
    def gates(self, s: _State, tree, ready: int, signs=(1, -1)) -> list[dict]:
        """Reads worth opening a unit on, from the numbers and comparisons in the tree: each at every
        threshold it can cross, and the features that heads wrote."""
        seen, out = set(), []

        def walk(t):
            if not isinstance(t, tuple) or t in seen:
                return
            seen.add(t)
            if t[0] in ("op", "red", "tok", "pos") and _free(t) <= {"i"}:
                v = self.val(t)
                if t[0] == "op" and t[1] in MIRROR:
                    v = self.val(("op", "-", *t[2:]))
                if np.isfinite(v).all() and len(np.unique(np.round(v, 6))) <= 80:
                    out.append(v)
            if t[0] != "red":
                for u in t:
                    walk(u)

        walk(tree)
        reads = [self.linear(s, v, ready) for v in out]
        reads += [{m: 1.0} for m, r in s.ready.items() if 0 < r <= ready]
        reads += [r for r in self.hints if all(m == "one" or s.ready.get(m, 99) <= ready for m in r)]
        got, keys = [], set()
        for r in reads:
            if r is None or set(r) <= {"one"}:
                continue
            levels = np.unique(np.round(self.read(s, r), 6))
            for sign in signs:
                for lv in levels[:-1] if sign == 1 else levels[1:]:
                    g = {m: sign * c for m, c in r.items()}
                    g["one"] = g.get("one", 0.0) - sign * lv
                    key = tuple(sorted((m, round(c, 6)) for m, c in g.items() if abs(c) > 1e-9))
                    if key not in keys and len(levels) <= 40:
                        keys.add(key), got.append(dict(key))
        for m in [f"x={v}" for v in range(self.V)] + [f"i={t}" for t in range(self.n)]:
            got.append({m: 1.0})
        return got

    def read(self, s: _State, r: dict) -> np.ndarray:
        return sum((c * (1.0 if m == "one" else s.data[m]) for m, c in r.items()), np.zeros(self.x.shape))

    def fit(self, s: _State, tree, target: np.ndarray, ready: int, at=None, most: int = 24) -> list | None:
        """MLP units (gate, up) that, with a read, make `target` exactly: each gate g adds
        relu(g) times any read. Greedy, then pruned."""
        names = [m for m, r in s.ready.items() if r <= ready] + ["one"]
        names = [m for m in names if m not in ("x=0", "i=0")]
        at_ = slice(None) if at is None else at
        base = self.matrix(s, names, at)
        t = target[:, at_].reshape(-1)
        G = [(g, np.maximum(self.read(s, g)[:, at_].reshape(-1), 0)) for g in self.gates(s, tree, ready)]
        keep = _distinct(np.c_[base, t])
        base, t = base[keep], t[keep]
        G = [(g, v[keep]) for g, v in G if v[keep].any()]
        cols = lambda ms: np.concatenate([base] + [base * G[m][1][:, None] for m in ms], 1)
        err = lambda ms: self.residual(cols(ms), t)
        rows, few = np.random.default_rng(0).permutation(len(t)), 300
        ramps = np.stack([v for _, v in G], 1) if G else np.zeros((len(t), 0))
        for _ in range(4):                                         # greedy on a few rows, more if they mislead
            at_, chosen = rows[:few], []
            scan = lambda ms, at_=at_: self.residual(cols(ms)[at_], t[at_])
            now = scan(chosen)
            while now > 1e-7 and len(chosen) < most:
                left = _remaining(base[at_], ramps[at_], cols(chosen)[at_], t[at_], [(m,) for m in range(len(G))])
                tries = [(scan([*chosen, m]), m) for m in np.argsort(left)[:4].tolist() if m not in chosen]
                if not tries or min(tries)[0] > now * (1 - 1e-6):
                    return None
                now, m = min(tries)
                chosen.append(m)
            if err(chosen) <= 1e-7 or few >= len(t):
                break
            few *= 3
        if err(chosen) > 1e-7:
            return None
        for m in list(chosen):
            if err([c for c in chosen if c != m]) <= 1e-7:
                chosen.remove(m)
        if len(chosen) > 2:                                        # greedy misses pairs that only work together
            near = np.argsort(_remaining(base[at_], ramps[at_], base[at_], t[at_], [(m,) for m in range(len(G))]))[:60]
            pairs = list(itertools.combinations(near.tolist(), 2))
            for k in np.argsort(_remaining(base[at_], ramps[at_], base[at_], t[at_], pairs))[:4]:
                if err(list(pairs[k])) <= 1e-7:
                    chosen = list(pairs[k])
                    break
        made = [m for m in names if m[:2] not in ("x=", "i=")]     # the plainest reads that do
        for ups in (["one"], made, [m for m in names if m[:2] != "x="], [m for m in names if m[:2] != "i="], names):
            k = [names.index(m) for m in ups]
            A = np.concatenate([base] + [base[:, k] * G[m][1][:, None] for m in chosen], 1)
            if self.residual(A, t) <= 1e-7:
                break
        c = np.linalg.lstsq(A, t, rcond=1e-10)[0][len(names):].reshape(len(chosen), len(ups))
        up = [{m: float(v) for m, v in zip(ups, row) if abs(v) > 1e-7} for row in c]
        return [(G[m][0], u) for m, u in zip(chosen, up)]

    @staticmethod
    def residual(F: np.ndarray, t: np.ndarray) -> float:
        c = np.linalg.lstsq(F, t, rcond=1e-10)[0]
        return float(np.sqrt(((F @ c - t) ** 2).mean()))

    def unit(self, s: _State, layer: int, gate: dict, up: dict) -> str:
        g = np.maximum(self.read(s, gate), 0)
        name = f"mlp {layer}.{len(s.mlps)}"
        s.mlps.append(Unit("mlp", layer, gate, up, out=name))
        return self.add(s, name, g * self.read(s, up), 2 * layer + 2)

    def settle(self, s: _State, tree, *, sign_only: bool = False) -> int:
        """Make a one-position tree a linear read, building the heads and MLP units it needs.
        Returns the half step it is ready at."""
        target = self.val(tree)
        for r in sorted({0, *s.ready.values()}):
            if self.linear(s, target, r) is not None:
                return r
        ready = self.heads(s, tree)
        if self.linear(s, target, ready) is not None:
            return ready
        layer = ready // 2
        got = self.fit(s, tree, target, 2 * layer + 1)
        if got is None:
            raise CannotCompile("no small MLP makes an intermediate stream")
        for g, u in got:
            self.unit(s, layer, g, u)
        return 2 * layer + 2

    def heads(self, s: _State, tree) -> int:
        """Build every head a one-position tree reads. Returns when the last is ready."""
        ready = 0

        def walk(t):
            nonlocal ready
            if not isinstance(t, tuple):
                return
            if t[0] == "red":
                ready = max(ready, self.head(s, t[:5]))
                return
            for u in t:
                walk(u)

        walk(tree)
        return ready

    # ---- heads
    def head(self, s: _State, t) -> int:
        if t in s.made:
            return s.made[t]
        plan = self.choice.get(t, 0)
        kind = t[1]
        if kind in ADDS:
            ready = self.gated(s, t) if plan == "gated" else self.uniform(s, t)
        elif kind in PICKS:
            ready = self.weighed(s, t) if plan == "weighed" else self.select(s, t, plan)
        else:
            raise CannotCompile(f"no pattern for {kind}")
        s.made[t] = ready
        if s.units >= self.beat:
            raise CannotCompile("no smaller than what is already found")
        return ready

    def atoms(self, p) -> list:
        return [a for u in p[2:] for a in self.atoms(u)] if p[:2] == ("op", "&") else [] if p == _num(1) else [p]

    def sides(self, a):
        """A comparison between a query tree and a key tree, as (op, query, key), or None."""
        if a[0] == "op" and a[1] in MIRROR:
            l, r = a[2], a[3]
            if _free(l) <= {"i"} and _free(r) == {"j"}:
                return a[1], l, r
            if _free(r) <= {"i"} and _free(l) == {"j"}:
                return MIRROR[a[1]], r, l
        return None

    def masked(self, a) -> str | None:
        """What the causal mask does for `j <= i` ("all of it") and `j < i` ("all but i itself")."""
        s = self.sides(a)
        if not self.causal or s is None or s[1:] != (("pos", "i"), ("pos", "j")):
            return None
        return {">=": "all", ">": "but self"}.get(s[0])

    def attend(self, s: _State, layer: int, channels: list, reads: list[tuple[str, dict]]) -> int:
        """Add a head with these QK channels and one OV unit per read."""
        A = self.attention(s, channels)
        s.heads.append(Head(layer, channels))
        for name, r in reads:
            self.carry(s, s.heads[-1], name, r, A)
        return 2 * layer + 1

    def carry(self, s: _State, head: Head, name: str, r: dict, A: np.ndarray, gate: dict | None = None) -> None:
        """One more OV unit on a head, open to every query or to those where `gate` is above 1/2. Units of
        the same name write the same feature."""
        h = next(k for k, u in enumerate(s.heads) if u is head)
        out = np.einsum("bij,bj->bi", A, self.read(s, r))
        if gate is not None:
            out = out * (self.read(s, gate) > 0)
        name = f"{name} @{h}"
        if name in s.data:
            out = out + s.data[name]
        self.add(s, name, out, 2 * head.layer + 1)
        head.units.append(Unit("ov", head.layer, gate or {"one": 1.0}, r, h, name))

    def attention(self, s: _State, channels: list) -> np.ndarray:
        L = np.zeros((len(self.x), self.n, self.n))
        if channels:
            q, k = (np.stack([_silu(self.read(s, c[m])) for c in channels], -1) for m in (0, 1))
            q, k = (v / np.sqrt((v**2).mean(-1, keepdims=True) + 1e-12) for v in (q, k))
            L = np.einsum("bic,bjc->bij", q * np.array([c[2] for c in channels]), k) / math.sqrt(len(channels))
        if self.causal:
            L = np.where(np.tril(np.ones((self.n, self.n), bool)), L, -np.inf)
        L = np.exp(L - L.max(-1, keepdims=True))
        return L / L.sum(-1, keepdims=True)

    def asks(self, s: _State, t) -> tuple[list, int]:
        """What each query state sums over the keys, as [(state, function of the key)], made linear."""
        _, kind, p, e, _ = t
        atoms = [a for a in self.atoms(p) if self.masked(a) is None]
        whole = _op("&", *atoms, _num(1)) if atoms else _num(1)
        if kind == "all":                                         # no key fails
            whole, e = _op("&", whole, _op("!", e)), _num(1)
        out, ready = [], 0
        for q in self.query_states((whole, e)):
            f = _rename(_op("*", self.at_query(whole, q), self.at_query(e, q)), {"j": "i"})
            if kind == "any" and e == _num(1) and f[0] == "op" and f[1] in ("<", ">", "<=", ">="):
                f = self.ramp(s, f)
            if f[0] != "num":
                ready = max(ready, self.settle(s, f))
            out.append((q, self.val(f)))
        return out, ready

    def gated(self, s: _State, t) -> int:
        """Σ_j [p] e with one OV unit per kind of query: its gate opens for that kind alone, so the
        units can all write the one number."""
        asks, ready = self.asks(s, t)
        layer = (ready + 1) // 2
        kinds: dict = {}
        for q, f in asks:
            kinds.setdefault(np.round(f, 9).tobytes(), (f, []))[1].append(q)
        if len(kinds) < 2:
            raise CannotCompile("every query asks the same")
        head = Head(layer, [])
        s.heads.append(head)
        A = self.attention(s, [])
        for f, qs in kinds.values():
            if np.abs(f).max() < 1e-12:
                continue
            on = np.zeros(self.x.shape, bool)
            for q in qs:
                on |= np.logical_and.reduce([self.val(u) == v for u, v in q.items()])
            self.carry(s, head, "sum", self.linear(s, f, 2 * layer), A, self.switch(s, on, 2 * layer))
        return 2 * layer + 1

    def switch(self, s: _State, on: np.ndarray, ready: int) -> dict:
        """A read above 1/2 where `on` holds and below -1/2 where it doesn't."""
        r = self.linear(s, 2.0 * on - 1, ready)
        if r is not None:
            return r
        names = [m for m, k in s.ready.items() if k <= ready and m not in ("x=0", "i=0")] + ["one"]
        F, y = self.matrix(s, names), on.reshape(-1).astype(int)
        keep = _distinct(np.c_[F, y])
        W = _classifier(F[keep], y[keep], 2)
        if W is None:
            raise CannotCompile("no gate opens for this query alone")
        return {m: float(v) for m, v in zip(names, W[1] - W[0]) if abs(v) > 1e-9}

    def weighed(self, s: _State, t) -> int:
        """The first or last match without attending to it: each position counts for twice the one
        before (or after), so the match that is asked for outweighs all the others together. The weight
        times the condition is a product, so it takes MLP units first, then one OV unit. Its sign can
        also say which of two values was found, and 0 is no match."""
        _, kind, p, e, _ = t
        atoms = [a for a in self.atoms(p) if self.masked(a) != "all"]
        if not atoms or any(_free(a) != {"j"} for a in atoms) or (kind == "first" and self.causal):
            raise CannotCompile("a weighted sum needs a condition on the key alone")
        on, value = (_rename(u, {"j": "i"}) for u in (_op("&", *atoms, _num(1)), e))
        i, ln2 = ("pos", "i"), _num(math.log(2))
        weight = _op("exp", _op("*", ln2, i if kind == "last" else _op("-", _num(self.n - 1), i)))
        if value != i:
            kinds = np.unique(self.val(value)[self.val(on) != 0])
            if len(kinds) != 2:
                raise CannotCompile("a weighted sum can tell apart only two values")
            weight = _op("*", weight, _op("if", _op("=", value, _num(kinds[1])), _num(1), _num(-1)))
        f = _op("if", on, weight, _num(0))
        ready = self.settle(s, f)
        layer = (ready + 1) // 2
        return self.attend(s, layer, [], [("weigh", self.linear(s, self.val(f), 2 * layer))])

    def uniform(self, s: _State, t) -> int:
        """Σ_j [p] e with p and e read off the keys once per query state: a basis of those reads."""
        asks, ready = self.asks(s, t)
        reads = [f for _, f in asks if np.ptp(f) > 0]
        layer = (ready + 1) // 2
        head = next((h for h in s.heads if h.layer == layer and not h.channels and all(u.gate == {"one": 1.0} for u in h.units)), None)
        basis = [np.ones(self.x.size)] + [self.read(s, u.up).reshape(-1) for u in (head.units if head else [])]
        for f in reads:                                           # keep what the ones before don't give
            if self.solve(np.stack(basis, 1), f.reshape(-1)) is None:
                basis.append(f.reshape(-1))
                r = self.linear(s, f, 2 * layer)
                if r is None:
                    raise CannotCompile("a value a head can't carry")
                if head is None:
                    self.attend(s, layer, [], [("sum 0", r)])
                    head = s.heads[-1]
                else:
                    self.carry(s, head, f"sum {len(head.units)}", r, self.attention(s, []))
        for f in reads if head else []:
            c = self.solve(np.stack(basis, 1), f.reshape(-1))
            self.hints.append({m: float(v) for m, v in zip(["one"] + [u.out for u in head.units], c) if abs(v) > 1e-9})
        return 2 * layer + 1

    def ramp(self, s: _State, f):
        """For `any`, a comparison can be a ramp: 0 where it fails and more than 0 where it holds."""
        if any(self.linear(s, self.val(f), r) is not None for r in {0, *s.ready.values()}):
            return f
        a, b = (f[2], f[3]) if f[1] in (">", ">=") else (f[3], f[2])
        d = self.val(("op", "-", a, b))
        off = 0.0 if f[1] in (">", "<") else float(np.diff(np.unique(d)).min())
        return _op("max", _num(0), _op("+", _op("-", a, b), _num(off)))

    def query_states(self, trees) -> list[dict]:
        """The combinations of values the query's own leaves take in these trees."""
        leaves: list = []

        def walk(t):
            if not isinstance(t, tuple):
                return
            if t and t[0] in ("tok", "pos", "red") and _free(t) == {"i"}:
                leaves.append(t) if t not in leaves else None
            elif t and t[0] == "red":
                return
            else:
                for u in t:
                    walk(u)

        walk(trees)
        if not leaves:
            return [{}]
        rows = np.unique(np.stack([self.val(u).reshape(-1) for u in leaves], 1), axis=0)
        if len(rows) > 64:
            raise CannotCompile("a condition with too many query states")
        return [dict(zip(leaves, r)) for r in rows]

    def at_query(self, t, q: dict):
        if not isinstance(t, tuple):
            return t
        if t in q:
            return _num(q[t])
        if t[0] == "op":
            return _op(t[1], *(self.at_query(u, q) for u in t[2:]))
        return t

    def blocks(self, s: _State, t) -> tuple[int, list]:
        """QK channels a selection may use, in blocks: (cost, [(q values, k values, q free, k free)]).
        Values are what silu should give; "free" says they are a function of the token alone or
        the position alone, so any value is a read."""
        _, kind, p, e, _ = t
        one, ready, out = np.ones(self.x.shape), 0, []
        pos = self.val(("pos", "i"))
        flags, extra = [], []

        def values(u):
            nonlocal ready
            u = _rename(u, {"j": "i"})
            v = self.val(u)
            if (v == NONE).any():                                  # none, as the number after the last
                u = _op("if", _op("=", u, _num(NONE)), _num(v.max() + 1), u)
            r = self.settle(s, u)
            ready = max(ready, r)
            v, first = self.val(u), self.linear(s, self.val(u), r)
            free = all(m.startswith("x=") for m in first) or all(m.startswith("i=") for m in first)
            return v, free

        for a in self.atoms(p):
            m = self.masked(a)
            if m == "all":
                continue
            if m == "but self":                                    # near half a turn a step: i itself stands out
                waves = [f(w * pos) for w in _dip(self.n) for f in (np.cos, np.sin)]
                extra.append(("self", [(v, v, True, True) for v in waves]))
                continue
            if _free(a) == {"j"}:
                v, free = values(a)
                flags.append(v)
                out.append(("flag", [(one, 2 * v - 1, True, free)]))
                continue
            sd = self.sides(a)
            if sd is None:
                raise CannotCompile(f"no pattern for the condition {a}")
            op, q, k = sd
            (qv, qf), (kv, kf) = values(q), values(k)
            lo, hi = min(qv.min(), kv.min()), max(qv.max(), kv.max())
            if op == "=":
                turn = 2 * math.pi / (hi - lo + 1)
                if hi - lo == 1:
                    out.append(("equal", [(2 * (qv - lo) - 1, 2 * (kv - lo) - 1, qf, kf)]))
                if qf and kf:
                    out.append(("equal", [(f(turn * qv), f(turn * kv), True, True) for f in (np.cos, np.sin)]))
                h = max(hi - lo, 1)
                out.append(("equal", [((hi - qv) / h, (hi - kv) / h, qf, kf), ((qv - lo) / h, (kv - lo) / h, qf, kf)]))
            elif op in "<><=>=":                                   # one channel per threshold, and one for the norm
                cuts = np.unique(kv) if op in ("<", ">=") else np.unique(qv)
                f = OPS[op]
                qs = [v for v in np.unique(qv) if 0 < f(v, np.unique(kv)).sum()]
                h = hi - lo + 2
                for shift in (0, 1, -1):                           # the first or last to pass is often the nearest
                    out.append(("order", [((hi + 1 - qv - shift) / h, (hi + 1 - kv) / h, qf, kf),
                                          ((qv + shift - lo + 1) / h, (kv - lo + 1) / h, qf, kf)]))
                if len(qs) > 12 or not (qf and kf) or len(cuts) > 12:
                    continue
                ch = [((qv == v).astype(float), f(v, kv).astype(float), True, True) for v in qs]
                top = sum(c[1] for c in ch)
                ch.append((0 * one, np.sqrt(top.max() + 0.25 - top), True, True))
                out.append(("order", ch))
            else:
                raise CannotCompile(f"no pattern for {op} between two streams")
        # a score of the key alone: which match to take, with the flags folded in
        score = {"last": pos, "first": -pos}.get(kind)
        if kind in ("maximum", "minimum"):
            score = values(e)[0] * (1 if kind == "maximum" else -1)
        if kind == "find":
            score = -pos
        for f in [None, *([flags] if flags else [])]:
            v = (0 if score is None else score) + (0 if f is None else (2 * self.n + self.V) * sum(f))
            if np.ndim(v) and np.ptp(v) > 0:
                r = self.linear(s, v, ready)
                if r is not None:
                    free = all(m.startswith("x=") for m in r) or all(m.startswith("i=") for m in r)
                    u = (v - v.min()) / np.ptp(v)
                    out += [("score", [(one, u * w, True, free)]) for w in (0.05, 1.0)]   # small beside other channels, or alone
        out.append(("one", [(one, one, True, True)]))
        return ready, out + extra

    def select(self, s: _State, t, plan: int) -> int:
        """A hard head: the smallest set of channels for which some gains put the right key on top."""
        _, kind, p, e, _ = t
        ready, blocks = self.blocks(s, t)
        carry, against = [_rename(e, {"j": "i"})], []
        full = lambda u: np.broadcast_to(self.val.ev(u), (len(self.x), self.n, self.n))
        P, E = self.val.matches(p) if kind in ("the", "find") else full(p) != 0, full(e)
        if _free(e) - {"j"}:
            raise CannotCompile("a selection whose value reads the query")
        ready = max(ready, self.settle(s, carry[0]))
        if plan % 2:                                               # also carry what tells a match from a miss
            for a in self.atoms(p):
                if self.masked(a) is None:
                    q, k = (None, a) if _free(a) == {"j"} else self.sides(a)[1:]
                    carry.append(_rename(k, {"j": "i"}))
                    against.append(q)
        layer = (ready + 1) // 2
        seen = np.tril(np.ones((self.n, self.n), bool)) if self.causal else np.ones((self.n, self.n), bool)
        right = P & seen
        if kind in ("first", "last", "find"):
            order = np.arange(self.n) * (1 if kind == "last" else -1) + self.n
            best = np.where(right, order, -1)
            right = right & (best == best.max(-1, keepdims=True))
        if kind in ("maximum", "minimum"):
            v = np.where(right, E * (1 if kind == "maximum" else -1), -np.inf)
            right = right & (v == v.max(-1, keepdims=True))
        some = right.any(-1)
        if plan >= 2:                                              # with no match, look at yourself
            if not self.causal:
                raise CannotCompile("looking at yourself needs the mask")
            right = np.where(some[..., None], right, np.eye(self.n, dtype=bool))
            some = np.ones_like(some)
        q, best = np.nonzero(some), right.argmax(-1)
        wrong = (seen & ~right)[q]
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(q[0]))[:6000] if len(q[0]) > 6000 else np.arange(len(q[0]))
        tests = np.argwhere(wrong[pick])
        b, i = q[0][pick][tests[:, 0]], q[1][pick][tests[:, 0]]
        good, j = best[b, i], tests[:, 1]
        for size in range(1, 13):
            for combo in self.combos(blocks, size):
                chans = [c for bl in combo for c in bl[1]]
                reads = self.channels(s, chans, ready)
                if reads is None:
                    continue
                Q, K = (np.stack([_silu(self.read(s, r[m])) for r in reads], -1) for m in (0, 1))
                Q, K = (v / np.sqrt((v**2).mean(-1, keepdims=True) + 1e-12) for v in (Q, K))
                Z = Q[b, i] * (K[b, good] - K[b, j]) / math.sqrt(len(reads))
                Z = Z[_distinct(Z)] if len(Z) else Z
                g = _gains(Z)
                if g is None:
                    continue
                g = np.round(g * 1.02, 2)
                names = ["take", "also", "and"]
                rs = [(names[min(m, 2)], self.linear(s, self.val(c), 2 * layer)) for m, c in enumerate(carry)]
                if any(r is None for _, r in rs):
                    raise CannotCompile("a value a head can't carry")
                done = self.attend(s, layer, [(*r, float(v)) for r, v in zip(reads, g)], rs)
                for m, asked in enumerate(against, 1):              # a miss: what was found isn't what was asked for
                    r = None if asked is None else self.linear(s, self.val(asked), 2 * layer)
                    if r is not None:
                        self.hints.append({**{k: -c for k, c in r.items()}, s.heads[-1].units[m].out: 1.0})
                return done
        raise CannotCompile("no small head selects this")

    @staticmethod
    def combos(blocks: list, size: int):
        """Sets of blocks with `size` channels in all, at most one block of each kind but flags."""
        for k in range(1, len(blocks) + 1):
            for c in itertools.combinations(blocks, k):
                kinds = [b[0] for b in c if b[0] != "flag"]
                if sum(len(b[1]) for b in c) == size and len(kinds) == len(set(kinds)):
                    yield c

    def channels(self, s: _State, chans: list, ready: int) -> list | None:
        """(q read, k read) per channel. A side whose values are all free is made small, where silu
        can go negative; otherwise it is made large and positive, where silu is the identity."""
        sides = []
        for m in (0, 1):
            free = all(c[2 + m] for c in chans)
            col = []
            for c in chans:
                v = c[m]
                if free:
                    v = _inverse_silu(0.25 * v / max(1.0, np.abs(v).max()))
                elif v.min() < 0:
                    return None
                else:
                    v = 25 + 1000 * v
                r = self.linear(s, v, ready)
                if r is None:
                    return None
                col.append(r)
            sides.append(col)
        return list(zip(*sides))

    # ---- the answer
    def compile(self) -> tuple[_State, dict]:
        """The machine with the fewest units over the choices heads have, and its readout."""
        picks = self.patterns()
        best = None
        for deep in (False, True):
            for plans in itertools.islice(itertools.product(*picks.values()), 64):
                self.choice, self.deep, self.hints = dict(zip(picks, plans)), deep, []
                self.beat = math.inf if best is None else best[0][0]
                s = self.embedding()
                try:
                    got = self.finish(s)
                except CannotCompile as err:
                    last = err
                    continue
                if best is None or (s.units, s.layers) < best[0]:
                    best = ((s.units, s.layers), s, got)
        if best is None:
            raise last
        return best[1], best[2]

    def patterns(self) -> dict:
        """Each reduction that has more than one pattern, with the ones to try."""
        out: dict = {}

        def walk(t):
            if isinstance(t, tuple):
                if t and t[0] == "red":
                    if t[1] in ("first", "last"):                  # its head can carry a sign of a miss, or fall back on the query
                        out[t[:5]] = ["weighed", 0, 1, *([2, 3] if self.causal else [])]
                    elif t[1] in ADDS and "i" in _free(t[2]) | _free(t[3]):
                        out[t[:5]] = ["gated", 0]
                for u in t:
                    walk(u)

        walk(self.tree)
        return out

    def finish(self, s: _State) -> dict:
        """The heads, then the readout, with as few MLP units before it as can be found."""
        ready = self.heads(s, self.tree)
        if self.deep:                                              # first every reduction as a number of its own
            for t in list(s.made):
                if ("red", *t[1:], "i") in self.leaves(self.tree):
                    ready = max(ready, self.settle(s, (*t, "i")))
        layer = ready // 2
        at = None if self.every else [self.n - 1]
        y = self.val(self.tree)
        y = np.where(y == NONE, self.none, y)[:, slice(None) if at is None else at].reshape(-1)
        if (y != np.round(y)).any() or y.min() < 0 or y.max() >= self.C:
            raise CannotCompile("the answer isn't one of the classes")
        y = y.astype(int)
        names = [m for m, r in s.ready.items() if r <= ready and m not in ("x=0", "i=0")] + ["one"]
        if at is not None:
            names = [m for m in names if not m.startswith("i=")]
        F = self.matrix(s, names, at)
        keep = _distinct(np.c_[F, y])
        F, y, seen = F[keep], y[keep], _Seen()
        W = _classifier(F, y, self.C, seen=seen)
        if W is None:
            room = self.beat - s.units                             # only fewer units than this are of use
            if room <= 1:
                raise CannotCompile("no smaller than what is already found")
            exact, pool = self.pool(s, 2 * layer + 1, at)
            col = lambda u: u[:, slice(None) if at is None else at].reshape(-1)[keep]
            U = np.stack([col(np.maximum(self.read(s, g), 0) * self.read(s, u)) for g, u in pool], 1)
            fit = lambda ms, cost=None: _classifier(np.c_[F, U[:, ms]], y, self.C, len(ms), seen, cost)
            used, W = self.fewest(fit, len(pool), exact, room - 1)
            if W is None:
                raise CannotCompile("no small MLP gives the answer")
            names += [self.unit(s, layer, *pool[m]) for m in used]
            F = np.c_[F, U[:, used]]
        plain = _classifier(F, y, self.C, len(names), _Seen())     # the same answers from as few features as will do
        W = W if plain is None else np.where(np.abs(plain) > 1e-7 * np.abs(plain).max(), plain, 0)
        return {"names": names, "W": W * 20 / max(np.abs(W).max(), 1e-9)}

    def leaves(self, t) -> list:
        """The reductions a one-position tree reads."""
        if not isinstance(t, tuple):
            return []
        if t and t[0] == "red":
            return [(*t[:5], "i")]
        return [r for u in t for r in self.leaves(u)]

    def pool(self, s: _State, ready: int, at) -> tuple[list, list]:
        """Units that might help the answer: those that make the program's own number exactly (or that
        number times or over i + 1, since a causal mean is a sum over i + 1), and a ramp at every
        threshold. Also returns the sets that make a number exactly, by index."""
        pool, exact = [], []
        y = self.val(self.tree)
        y = np.where(y == NONE, self.none, y)
        step = np.arange(self.n) + 1.0
        for t in (y, y / step, y * step) if self.causal else (y,):
            got = self.fit(s, self.tree, t, ready, at, most=12)
            if got:
                exact.append(list(range(len(pool), len(pool) + len(got))))
                pool += got
        return exact, pool + [(g, {"one": 1.0}) for g in self.gates(s, self.tree, ready, (1,))]

    @staticmethod
    def fewest(fit, m: int, exact: list, room: float) -> tuple[list, np.ndarray | None]:
        """A small set of units that lets the readout answer: one if one is enough, else the least of
        what the sparse program uses and the exact sets, each less whatever can go. Gives up when
        only one more would fit in `room`."""
        for k in range(m):
            one = fit([k])
            if one is not None:
                return [k], one
        best: tuple[list, np.ndarray | None] = ([], None)
        if room < 2:
            return best
        for start in [*exact, list(range(m))]:
            if len(best[0]) == 2:
                break
            W = fit(start)
            if W is None:
                continue
            weight = np.abs(W[:, -len(start):]).max(0)
            used = [start[k] for k in np.argsort(weight) if weight[k] > 1e-7]
            for _ in range(3):                                     # small weights cost more each time
                w = np.sort(weight[weight > 1e-7])
                W = fit(used, w.max() / (w + 0.01 * w.max())) if used else fit(used)
                if W is None or not used:
                    break
                weight = np.abs(W[:, -len(used):]).max(0)
                used = [used[k] for k in np.argsort(weight) if weight[k] > 1e-7]
            W = fit(used)
            for k in list(used):
                less = None if W is None else fit([u for u in used if u != k])
                if less is not None:
                    used.remove(k)
                    W = less
            if W is not None and (best[1] is None or len(used) < len(best[0])):
                best = used, W
        return best


# --- writing the listing -------------------------------------------------------------------------


def inputs(n: int, vocab: int, most: int = 70_000) -> np.ndarray:
    """Every input when there are at most `most`, else that many drawn at random."""
    if vocab**n <= most:
        return np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(vocab)] * n, indexing="ij")], 1)
    return np.random.default_rng(0).integers(0, vocab, (most, n))


def _start(x: np.ndarray, vocab: int, most: int = 3000) -> np.ndarray:
    """A few inputs to search on: some of `x`, and as many again that use only a few values, where
    ties and absences are."""
    if len(x) <= most:
        return x
    rng = np.random.default_rng(1)
    values = lambda: rng.permutation(vocab)[: rng.integers(1, min(vocab, 4) + 1)]
    few = np.stack([rng.choice(values(), x.shape[1]) for _ in range(most // 2)])
    return np.unique(np.concatenate([x[rng.permutation(len(x))[: most // 2]], few]), axis=0)


def compile_program(p: Program, n: int, vocab: int, classes: int, none: int | None = None, *,
                    causal: bool = False, x: np.ndarray | None = None) -> Listing:
    """The listing for a program over n tokens with `vocab` values, answering with `classes`
    classes; `none` is the class that stands for no answer. The search runs on a few inputs, the
    result on all of `x` (by default every input, or 70,000), and any it gets wrong join the search."""
    if x is None:
        x = inputs(n, vocab)
        some = _start(x, vocab)
    else:                                                          # the program may only make sense on these
        x = np.asarray(x)
        some = np.random.default_rng(1).permutation(x)[:3000]
    for _ in range(6):
        c = Compiler(p, n, vocab, classes, none, causal=causal, x=some)
        lst = emit(c, *c.compile())
        bad = np.flatnonzero(~right(lst, p, x, none))
        if not len(bad):
            return lst
        some = np.unique(np.concatenate([some, x[bad[:: max(1, len(bad) // 500)]]]), axis=0)
    raise CannotCompile("the listing misses inputs the search didn't see")


def emit(c: Compiler, s: _State, out: dict) -> Listing:
    used = {m for r in _reads(s) for m in r} | {m for m, w in zip(out["names"], out["W"].T) if np.abs(w).max() > 0}
    slots = {m: k for k, m in enumerate([m for m in s.data if m in used and m != "one"], 1)}
    size = {m: max(np.abs(s.data[m]).max(), 1e-9) for m in slots}  # each slot holds at most 1 in size
    L = s.layers
    H = max([sum(h.layer == l for h in s.heads) for l in range(L)] + [1])
    D = max([max(len(h.channels), len(h.units)) for h in s.heads] + [1])
    M = max([sum(u.layer == l for u in s.mlps) for l in range(L)] + [0])
    D = max(D, -(-(1 + len(slots)) // H))                          # the model's heads share the slots out evenly
    d = H * D

    def vec(r: dict) -> np.ndarray:
        v = np.zeros(d)
        for m, w in r.items():
            if m == "one":
                v[0] += w / math.sqrt(d)
            elif m in slots:
                v[slots[m]] += w * RHO * size[m]
        return v

    def write(m: str, scale: float) -> np.ndarray:
        v = np.zeros(d)
        if m in slots:
            v[slots[m]] = scale / size[m]
        return v

    z = lambda *a: np.zeros(a)
    embed, pos = z(c.V, d), z(c.n, d)
    embed[:, 0] = RHO * math.sqrt(d)
    for m, k in slots.items():
        if m.startswith("x="):
            embed[int(m[2:]), k] = 1
        if m.startswith("i="):
            pos[int(m[2:]), k] = 1
    qk, gamma, ov, mlp = z(L, H, D, 2, d), np.ones((L, H, D)), z(L, H, D, 3, d), z(L, M, 3, d)
    seat = [0] * L
    for h in s.heads:
        l, a = h.layer, seat[h.layer]
        seat[l] += 1
        for k, (q, key, g) in enumerate(h.channels):
            qk[l, a, k] = vec(q), vec(key)
            gamma[l, a, k] = g * math.sqrt(len(h.channels) / D)      # the norm is over all D channels
        for k, u in enumerate(h.units):
            ov[l, a, k] = vec({m: 60 * w for m, w in u.gate.items()}), vec(u.up), write(u.out, 1.0)
    seat = [0] * L
    for u in s.mlps:
        g = np.maximum(c.read(s, u.gate), 0)
        A = 40 / g[g > 1e-9].min()                                    # silu is the ramp at every value it meets
        k = seat[u.layer]
        seat[u.layer] += 1
        mlp[u.layer, k] = vec({m: w * A for m, w in u.gate.items()}), vec(u.up), write(u.out, 1 / A)
    reads = np.stack([vec(dict(zip(out["names"], w))) for w in out["W"]])
    f = lambda a: a.astype(np.float32)
    return Listing(c.n, "all" if c.every else "last", c.causal, H, D, d, c.V, c.C, f(embed), f(pos), f(qk), f(gamma),
                   f(ov), f(mlp), f(reads))


def _reads(s: _State):
    for h in s.heads:
        for q, k, _ in h.channels:
            yield q
            yield k
        for u in h.units:
            yield u.gate
            yield u.up
    for u in s.mlps:
        yield u.gate
        yield u.up


def units(lst: Listing) -> dict[str, int]:
    """How many QK channels, OV units and MLP units a listing uses, by kind."""
    on = lambda a: int(np.abs(a).reshape(a.shape[0], -1).max(1).astype(bool).sum()) if a.size else 0
    qk = lst.qk.reshape(-1, 2, lst.d)
    qk = int(((np.abs(qk[:, 1]).max(-1) > 0) & (lst.gamma.reshape(-1) != 0)).sum())
    return {"qk": qk, "ov": on(lst.ov[..., 2, :].reshape(-1, lst.d)), "mlp": on(lst.mlp[..., 2, :].reshape(-1, lst.d))}


def right(lst: Listing, p: Program, x: np.ndarray, none: int | None = None) -> np.ndarray:
    """For each input, whether a listing gives all of a program's answers."""
    import torch

    want = shrdlu.run(p, x, lst.vocab, NONE if none is None else none)
    got = np.concatenate([interpret(lst, torch.as_tensor(b)).logits.argmax(-1).numpy() for b in np.array_split(x, len(x) // 20_000 + 1)])
    return (got == want).reshape(len(x), -1).all(1)
