"""Short expressions over what a token holds, and the shortest of them that give a set of answers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from . import shrdlu
from .shrdlu import NONE, OPS

CMP = ("=", "<", "<=", ">", ">=")


@dataclass
class Term:
    """An expression in the position "i" (and maybe the value "v"), with its values: [B, q], or
    [B, q, V] with "v", at the positions asked about."""

    expr: object
    data: np.ndarray
    uses: frozenset = frozenset()     # the reductions inside, as shown text
    size: int = field(init=False)

    def __post_init__(self) -> None:
        self.size = shrdlu.size(self.expr)


def sub(t, name: str, by):
    if isinstance(t, list):
        return [sub(u, name, by) for u in t]
    return by if t == name else t


def has(t, name: str) -> bool:
    return any(has(u, name) for u in t) if isinstance(t, list) else t == name


def rename(t, depth: int = 0):
    """Binders named by how deep they are: j, then k, l, m."""
    if not isinstance(t, list):
        return t
    if t[0] in shrdlu.REDUCTIONS:
        b = t[1]
        old = b[0] if isinstance(b, list) else b
        if isinstance(old, str) and old.startswith("_"):
            new = "jklm"[min(depth, 3)]
            t = sub(t, old, new)
            return [t[0], *(rename(u, depth + 1) for u in t[1:])]
        return [t[0], *(rename(u, depth) for u in t[1:])]
    return [rename(u, depth) for u in t]


def distinct(terms: Iterable[Term]) -> list[Term]:
    """The shortest term for each set of values, shortest first."""
    best: dict[tuple, Term] = {}
    for t in terms:
        key = (t.data.shape, hashlib.sha256(np.round(t.data, 6).tobytes()).digest())
        if key not in best or t.size < best[key].size:
            best.pop(key, None)                                               # so that ties keep their order
            best[key] = t
    return sorted(best.values(), key=lambda t: t.size)


def number(c, like: np.ndarray) -> Term:
    return Term(c, np.full(like.shape, NONE if c == "none" else float(c)))


class Answers:
    """The shortest expressions over what a token holds that give the answers."""

    def __init__(self, terms: list[Term], known: list[Term], y: np.ndarray, V: int, n: int, none: int | None, last: bool) -> None:
        self.y, self.V, self.none = y, V, none                                # y: [B, q]
        q = y.shape[1]
        crop = lambda t: Term(t.expr, t.data[:, -q:], t.uses)
        leaves = [crop(t) for t in ([] if last else known) + terms if not (last and has(t.expr, "i"))]
        self.flat = distinct([t for t in leaves if t.data.ndim == 2][:120])
        self.byval = distinct([t for t in leaves if t.data.ndim == 3][:16])
        like = np.zeros(y.shape)
        self.numbers = [number(c, like) for c in dict.fromkeys([0, 1, 2, "none", *([V] if V > 2 else [])])] + [Term("n", like + n)]
        if last:
            self.numbers += [number(c, like) for c in range(3, n)]

    def values(self) -> list[Term]:
        """Reductions over the values, of what the heads say of each value."""
        out = []
        if not self.byval:
            return out
        V = self.V
        up = lambda a: a if a.ndim == 3 else a[..., None]
        vs = Term("v", np.broadcast_to(np.arange(V, dtype=float), (*self.y.shape, V)))
        sides = [vs, *self.byval, *self.flat[:12], *self.numbers]
        for a in self.byval:
            for kind, best in (("maximum", a.data.max(-1)), ("minimum", a.data.min(-1))):
                pick = (a.data == best[..., None]).argmax(-1).astype(float)
                other = sub(a.expr, "v", "u")
                out.append(Term(["find", ["v", "values", ["=", a.expr, [kind, ["u", "values"], other]]], "v"], pick, a.uses))
                out.append(Term([kind, ["v", "values"], a.expr], best, a.uses))
            for b in sides:
                if b is a:
                    continue
                for op in CMP:
                    p = np.broadcast_to(OPS[op](a.data, up(b.data)), (*self.y.shape, V))
                    pe, uses = [op, a.expr, b.expr], a.uses | b.uses
                    if op == ">":
                        pe = ["<", b.expr, a.expr]
                    out.append(Term(["count", ["v", "values"], pe], p.sum(-1).astype(float), uses))
                    v = np.broadcast_to(vs.data, p.shape)
                    if p.any(-1).all():
                        out.append(Term(["minimum", ["v", "values", pe], "v"], np.where(p, v, np.inf).min(-1), uses))
                        out.append(Term(["maximum", ["v", "values", pe], "v"], np.where(p, v, -np.inf).max(-1), uses))
            if set(np.unique(a.data)) <= {0.0, 1.0}:
                out.append(Term(["count", ["v", "values"], a.expr], a.data.sum(-1), a.uses))
        return distinct(out)

    def search(self, most: int = 24) -> list[Term]:
        """The expressions that give every answer, shortest first, or the closest one alone."""
        y = self.y
        rows = np.random.default_rng(0).permutation(y.size)
        byval = self.values()
        T0 = distinct(self.numbers + self.flat + byval)
        none = self.none
        given = lambda t: np.where(t.data == NONE, NONE if none is None else none, t.data)
        hits = [t for t in T0 if (given(t) == y).all()]
        T0 = distinct(self.numbers + self.flat + byval[:60])
        for t in T0:
            t.data = t.data.astype(float)
        X = np.stack([t.data.reshape(-1) for t in T0])
        probe = rows[:600]
        want, near, pairs = y.reshape(-1)[probe], [], []
        ops = ("+", "-", "*", "%", "max", "min", *CMP)
        mix, sizes = np.random.default_rng(1).normal(size=len(probe)), np.array([t.size for t in T0])
        up = np.triu(np.ones((len(T0), len(T0)), bool), 1)
        for o, op in enumerate(ops):
            with np.errstate(all="ignore"):
                Z = OPS[op](X[:, None, probe], X[None, :, probe]).astype(float)
            near += [(T0[a].size + T0[b].size + 1, op, a, b) for a, b in np.argwhere((Z == want).all(-1))]
            a, b = np.nonzero(np.isfinite(Z).all(-1) & (up if op in ("+", "*", "max", "min", "=") else up | up.T))
            pairs.append(np.stack([sizes[a] + sizes[b] + 1, np.full(len(a), o), a, b, (Z[a, b] @ mix)], 1))
        pairs = np.concatenate(pairs)
        pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
        pairs = pairs[np.sort(np.unique(np.round(pairs[:, 4], 6), return_index=True)[1])[:6000]]
        made = [([ops[int(o)], T0[int(a)].expr, T0[int(b)].expr], T0[int(a)].uses | T0[int(b)].uses, ops[int(o)], int(a), int(b))
                for _, o, a, b, _ in pairs]
        full = lambda op, a, b: OPS[op](T0[a].data, T0[b].data).astype(float)
        T1 = [Term(e, full(op, a, b), u) for e, u, op, a, b in made]
        near = [Term([op, T0[a].expr, T0[b].expr], full(op, a, b), T0[a].uses | T0[b].uses) for _, op, a, b in sorted(near)[:200]]
        hits += [t for t in near if (t.data == y).all()]
        if hits:
            return sorted(hits, key=lambda t: t.size)[:most]
        # one more operation, tested on a few places first
        P = np.stack([t.data.reshape(-1)[probe] for t in T1])
        best = None
        for op in ("+", "-", "*", "%", *CMP):
            for k, t in enumerate(T0):
                for flip in (False, True):
                    if flip and op in ("+", "*", "="):
                        continue
                    u = X[k, probe][None]
                    with np.errstate(all="ignore"):
                        Z = OPS[op](u, P) if flip else OPS[op](P, u)
                    for m in np.flatnonzero((Z == want).all(1)):
                        e = [op, t.expr, T1[m].expr] if flip else [op, T1[m].expr, t.expr]
                        d = (OPS[op](t.data, T1[m].data) if flip else OPS[op](T1[m].data, t.data)).astype(float)
                        c = Term(e, d, t.uses | T1[m].uses)
                        if (d == y).all() and (best is None or c.size < best.size):
                            best = c
        cases = self.cases(T0, T1, given)
        found = [t for t in (best, cases[0] if cases and cases[1] == 1 else None) if t is not None]
        if found:
            return sorted(found, key=lambda t: t.size)
        close = max([*T0, *T1], key=lambda t: ((given(t) == y).mean(), -t.size))
        score = float((given(close) == y).mean())
        return [cases[0] if cases and cases[1] > score else close]

    def cases(self, T0, T1, given, depth: int = 3):
        """`(cond (p a) (q b) (else c))`: each test should leave a term that is right wherever it holds."""
        y = self.y.reshape(-1)
        plus = [Term(["+", 1, t.expr], t.data + 1, t.uses) for t in T1 if t.expr[0] in CMP][:1500]
        results = sorted([*T0, *plus, *(t for t in T1 if t.size <= 40)], key=lambda t: t.size)[:3000]
        ok = np.stack([given(t).reshape(-1) == y for t in results])
        tests = [t for t in [*T0, *T1] if set(np.unique(t.data[:50])) <= {0.0, 1.0} and np.ptp(t.data) > 0][:3000]
        if not tests:
            return None
        P = np.stack([t.data.reshape(-1) != 0 for t in tests])
        rest, arms = np.ones(len(y), bool), []
        for _ in range(depth):
            done = [k for k in range(len(results)) if ok[k][rest].all()]
            if done:
                break
            left = (P & rest).sum(1)
            bad = (~ok[:, rest]).astype(np.float32) @ P[:, rest].T.astype(np.float32)      # wrong answers where the test holds
            best = None
            for m in np.argsort(-left)[:1500]:
                if left[m] == 0 or left[m] == rest.sum():
                    continue
                k = np.flatnonzero(bad[:, m] == 0)
                if len(k):
                    gain = left[m] / (tests[m].size + results[k[0]].size) ** 0.5
                    after = rest & ~P[m]
                    if any(ok[r][after].all() for r in range(min(len(results), 400))):
                        gain = 1e12 / (tests[m].size + results[k[0]].size)
                    if best is None or gain > best[0]:
                        best = (gain, m, k[0])
            if best is None:
                break
            _, m, k = best
            arms.append((tests[m], results[k]))
            rest = rest & ~P[m]
        done = [k for k in range(len(results)) if ok[k][rest].all()]
        last = results[done[0]] if done else results[int(ok[:, rest].mean(1).argmax())]
        if not arms:
            return None
        data, expr = last.data, last.expr
        uses = last.uses
        for p, a in reversed(arms):
            data = np.where(p.data != 0, a.data, data)
            expr = ["if", p.expr, a.expr, expr]
            uses = uses | p.uses | a.uses
        t = Term(expr, data, uses)
        return t, float((given(t) == self.y).mean())
