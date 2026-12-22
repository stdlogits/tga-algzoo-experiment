"""The decompiler: an etaoin listing to a short shrdlu program that explains it (docs/compiler.md).

It searches twice. First from the answers alone: it lists short reductions over positions, keeps those
that say the most about the listing's answers, lets later rounds build on earlier ones (one round per
layer), and looks for the shortest expressions over them that give every answer. That says little
about the listing, so each program found then takes the swap test (`swap.py`): with the attention it
implies in every head, the listing must keep its answers.

If none passes, it searches again from the heads. For each head it keeps the reductions the head could
be computing: the keys the reduction picks are where the head attends (or, for one that adds up, the
head attends evenly), and the reduction's value can be read off the head's OV units.

The search is bounded: conditions of up to two comparisons beside the mask, and answers of a few
operations over the reductions. When nothing in reach explains the listing, the closest is returned,
with what it gets wrong.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import torch

from . import shrdlu
from .asm import Listing, Run, interpret
from .compile import _start, inputs
from .shrdlu import NONE, OPS, Program
from .swap import BAR, Swap, swap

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


@dataclass
class Reading:
    """What `decompile` found."""

    program: Program
    swap: Swap                        # the swap test: answers given and kept, and what each head was taken to do
    source: str                       # "answers" or "heads": the search that found it
    size: int = field(init=False)

    def __post_init__(self) -> None:
        self.size = shrdlu.size(self.program)

    @property
    def agree(self) -> float:
        """The share of the listing's answers the program gives."""
        return self.swap.agree

    @property
    def explains(self) -> bool:
        return self.swap.explains

    def report(self) -> str:
        """The program, with what each head was allowed on the side, and a warning when it isn't the whole story."""
        s, out = self.swap, []
        if s.agree < 1:
            out.append(f"; the closest program found: it gives {s.agree:.1%} of the listing's answers")
        elif not s.explains:
            out.append("; it gives every answer but doesn't explain the listing: with each head looking where the")
            out.append(f"; program does, {s.kept:.1%} of the answers stay ({s.bare:.1%} with even looks alone)")
            if s.alone:
                out.append("; heads that do something else, and what is kept when each is swapped alone: "
                           + ", ".join(f"{h} {v:.1%}" for h, v in s.alone.items()))
        elif s.bare >= BAR:
            out.append("; the listing's heads only add evenly, so any program that gives its answers explains it as well")
        if s.agree == 1:
            out += [f"; {h} leans, with weights " + ", ".join(f"{k} ×{v:.2g}" for k, v in look.lean.items())
                    for h, look in s.heads.items() if look.lean]
        p = self.program
        return "\n".join([*out, f"(define ({p.name} {p.x}) {shrdlu.show(p.body)})"]) + "\n"


# --- expressions ---------------------------------------------------------------------------------


def _sub(t, name: str, by):
    if isinstance(t, list):
        return [_sub(u, name, by) for u in t]
    return by if t == name else t


def _has(t, name: str) -> bool:
    return any(_has(u, name) for u in t) if isinstance(t, list) else t == name


def _rename(t, depth: int = 0):
    """Binders named by how deep they are: j, then k, l, m."""
    if not isinstance(t, list):
        return t
    if t[0] in shrdlu.REDUCTIONS:
        b = t[1]
        old = b[0] if isinstance(b, list) else b
        if isinstance(old, str) and old.startswith("_"):
            new = "jklm"[min(depth, 3)]
            t = _sub(t, old, new)
            return [t[0], *(_rename(u, depth + 1) for u in t[1:])]
        return [t[0], *(_rename(u, depth) for u in t[1:])]
    return [_rename(u, depth) for u in t]


# --- the reductions worth considering ------------------------------------------------------------


class _Search:
    def __init__(self, lst: Listing, x: np.ndarray, none: int | None, run: Run | None = None) -> None:
        self.lst, self.x, self.none = lst, x.astype(float), none
        self.B, self.n = x.shape
        self.V = lst.vocab
        self.run = interpret(lst, torch.as_tensor(x)) if run is None else run
        self.fresh = itertools.count()
        i = np.broadcast_to(np.arange(self.n, dtype=float), x.shape)
        self.known = [Term("i", i), Term(["x", "i"], self.x)]
        self.found: dict[str, list[Term]] = {}
        self.adders: list[tuple[int, int]] = []
        self.pickers: list[tuple[int, int]] = []

    # ---- terms a condition may compare
    def terms(self) -> list[Term]:
        """The known streams and a little arithmetic on them."""
        n, out = self.n, list(self.known)
        small = sorted(self.known, key=lambda t: t.size)[:8]
        for t in small:
            out += [Term(["-", "n", 1, t.expr], n - 1 - t.data, t.uses), Term(["+", t.expr, 1], t.data + 1, t.uses),
                    Term(["-", t.expr, 1], t.data - 1, t.uses), Term(["-", 1, ["*", 2, t.expr]], 1 - 2 * t.data, t.uses)]
        for a, b in itertools.combinations(small, 2):
            both = a.uses | b.uses
            out += [Term(["+", a.expr, b.expr], a.data + b.data, both), Term(["-", a.expr, b.expr], a.data - b.data, both),
                    Term(["-", b.expr, a.expr], b.data - a.data, both),
                    Term(["%", ["+", a.expr, b.expr], "n"], (a.data + b.data) % n, both)]
        return _distinct(out)

    # ---- the test on values
    def reader(self, out: np.ndarray, qs: list[int]):
        """A test of whether some `r` [B, q] can be read off a head's outputs [B, q, units], given the
        token and the position there: linearly, or from the nearest other input."""
        groups = []                                                           # (query, rows, outputs, how to fit them)
        for q in range(len(qs)):
            tok = self.x[:, qs[q]]
            rows = [np.flatnonzero(tok == v) for v in np.unique(tok)]
            if min(len(g) for g in rows) < 8 * (out.shape[2] + 1):
                rows = [np.arange(self.B)]
            for g in rows:
                F = out[g, q]
                if np.ptp(F, axis=0).max() < 1e-9:
                    groups.append((q, g, None, None))
                    continue
                F = (F - F.mean(0)) / (F.std(0) + 1e-9)
                U, s, _ = np.linalg.svd(np.c_[F, np.ones(len(F))], full_matrices=False)
                groups.append((q, g, F, U[:, s > s[0] * len(F) * np.finfo(float).eps]))
        near: dict[int, np.ndarray] = {}

        def nearest(m: int) -> np.ndarray:
            if m not in near:
                F = groups[m][2]
                d = ((F[:, None] - F[None]) ** 2).sum(-1)
                np.fill_diagonal(d, np.inf)
                near[m] = d.argmin(1)
            return near[m]

        def readable(r: np.ndarray) -> bool:
            good, total = 0.0, r.size
            for m, (q, g, F, U) in enumerate(groups):
                y = r[g, q]
                if np.ptp(y) < 1e-9:
                    good += len(y)
                elif F is None:
                    good += (y == np.round(np.median(y))).sum()
                else:
                    hit = (np.abs(U @ (U.T @ y) - y) < 0.45 * np.diff(np.unique(y)).min()).mean()
                    good += len(y) * (hit if hit >= 0.99 else max(hit, (y[nearest(m)] == y).mean()))
            return good >= 0.97 * total

        return readable

    def odd(self, e) -> int:
        """How many comparisons in an expression set a token against a position. Pointers do, but a head
        that adds up seldom does, so such readings wait their turn."""
        if not isinstance(e, list):
            return 0
        tok = lambda u: isinstance(u, list) and u[0] == "x"
        pos = lambda u: u == "i" or isinstance(u, str) and u.startswith("_")
        here = e[0] in CMP and len(e) == 3 and (tok(e[1]) and pos(e[2]) or pos(e[1]) and tok(e[2]))
        return here + sum(self.odd(u) for u in e)

    def says(self, r: np.ndarray, qs: list[int]) -> bytes:
        """What is left of `r` once the token and position there are known, up to sign and scale: equal
        for two reductions that tell the program the same thing."""
        g = (self.x[:, qs] * self.n + np.arange(len(qs))).astype(int).reshape(-1)
        n = np.maximum(np.bincount(g), 1)
        flat = r.reshape(len(g), -1)
        left = np.stack([c - (np.bincount(g, c) / n)[g] for c in flat.T], 1)
        left = left / (np.abs(left).max() + 1e-12)
        k = np.argmax(np.abs(left.reshape(-1)) > 1e-3)
        return np.round(left * np.sign(left.reshape(-1)[k] or 1), 4).tobytes()

    def tells(self, terms: list[Term], out: np.ndarray, qs: list[int]) -> dict[int, float]:
        """By a term's id, how much of `out` [B, q, columns] it accounts for, once the token and the
        position there are known: a head may hold much that a short reduction doesn't mention."""
        g = (self.x[:, qs] * self.n + np.arange(len(qs))).astype(int).reshape(-1)
        order = np.argsort(g, kind="stable")                                  # rows of one group together
        starts = np.flatnonzero(np.r_[True, np.diff(g[order]) > 0])
        n = np.diff(np.r_[starts, len(g)])
        inside = lambda c: c - np.repeat(np.add.reduceat(c, starts, axis=-1) / n, n, axis=-1)   # [.., rows]
        o = inside(out.reshape(len(g), -1)[order].T.astype(float))
        sd = o.std(-1, keepdims=True)
        o = o / (sd + 1e-12) * (sd > 1e-9)
        total = (o**2).sum()
        if total == 0:
            return {id(t): 0.0 for t in terms}
        got = {}
        flat = [t for t in terms if t.data.ndim == 2]
        for at in range(0, len(flat), 128):
            some = flat[at:at + 128]
            c = inside(np.stack([np.where(t.data == NONE, -1, t.data).reshape(-1)[order] for t in some]))
            top = sum(np.add.reduceat(c * u, starts, axis=-1) ** 2 for u in o)
            r = (top / (np.add.reduceat(c * c, starts, axis=-1) + 1e-9)).sum(-1) / total
            got |= {id(t): round(float(v), 9) for t, v in zip(some, r)}
        for t in terms:
            if t.data.ndim == 3:
                R = inside(t.data.reshape(len(g), -1)[order].T).T
                got[id(t)] = float(1 - ((o.T - R @ np.linalg.lstsq(R, o.T, rcond=None)[0]) ** 2).sum() / total)
        return got

    def plain(self, r: np.ndarray, qs: list[int]) -> bool:
        """Whether `r` [B, q] is a function of the token and the position alone."""
        g = (self.x[:, qs] * self.n + np.arange(len(qs))).astype(int).reshape(-1)
        hi, lo = np.full(g.max() + 1, -np.inf), np.full(g.max() + 1, np.inf)
        np.maximum.at(hi, g, r.reshape(-1)), np.minimum.at(lo, g, r.reshape(-1))
        return bool((hi - lo)[np.isfinite(hi)].max() < 1e-9)

    def outputs(self, l: int, h: int) -> np.ndarray | None:
        """What a head's OV units put out [B, q, units], or None if it writes nothing that varies."""
        D = self.lst.head_dim
        out = self.run.layers[l]["ov"][..., h * D:(h + 1) * D].numpy()
        write = np.abs(self.lst.ov[l, h, :, 2]).max(-1)
        live = [c for c in range(D) if write[c] > 0 and np.ptp(out[..., c]) > 1e-9]
        return out[..., live] if live else None

    def head(self, l: int, h: int) -> list[Term]:
        """Reductions a head could be computing, the likeliest first."""
        out = self.outputs(l, h)
        if out is None:
            return []
        A = self.run.layers[l]["A"][:, h].numpy()                             # [B, q, n]
        qs, seen = self.queries(A.shape[1])
        uneven = np.abs(A - seen / seen.sum(-1, keepdims=True)).sum(-1).mean()   # 0 for an even head, near 2 for a sharp one
        picks = adds = []
        if uneven > 0.1:
            self.pickers.append((l, h))
            layer = [o for o in (self.outputs(l, k) for k in range(self.lst.heads)) if o is not None]
            picks = self.likely(self.picking(A[None], qs, seen), out, qs, np.concatenate(layer, -1))
        if uneven < 1.2:                                                      # weights that lean still add up
            adds = self.likely(self.adding(qs, seen), out, qs)
            self.adders.append((l, h))
        return [t for pair in itertools.zip_longest(picks, adds) for t in pair if t is not None]

    def together(self, l: int) -> list[Term]:
        """What the adding heads up to a layer hold between them, when one is too narrow for it."""
        if len(self.adders) < 2 or self.adders[-1][0] != l:
            return []
        outs = [self.outputs(*a) for a in self.adders]
        q = min(o.shape[1] for o in outs)
        qs, seen = self.queries(q)
        return self.likely(self.adding(qs, seen), np.concatenate([o[:, -q:] for o in outs], -1), qs)

    def shared(self, l: int) -> list[Term]:
        """What a layer's picking heads select between them."""
        hs = [h for m, h in self.pickers if m == l]
        if len(hs) < 2:
            return []
        A = self.run.layers[l]["A"][:, hs].numpy().swapaxes(0, 1)
        qs, seen = self.queries(A.shape[2])
        out = np.concatenate([self.outputs(l, h) for h in hs], -1)
        return self.likely(self.picking(A, qs, seen), out, qs)

    def queries(self, q: int) -> tuple[list[int], np.ndarray]:
        """The positions a layer runs at, and the keys each may see."""
        qs = list(range(self.n)) if q == self.n else [self.n - 1]
        return qs, np.tril(np.ones((self.n, self.n), bool))[qs] if self.lst.causal else np.ones((len(qs), self.n), bool)

    def likely(self, got: Iterable[Term], out: np.ndarray, qs: list[int], layer: np.ndarray | None = None) -> list[Term]:
        """The candidates whose values can be read off these outputs, those that account for the most
        of them first. What a head picks may be read off its whole `layer`: a narrow head can attend
        to the right key while others carry part of the value."""
        readable = self.reader(out if layer is None else layer, qs)
        keep, same = [], {}
        got = _distinct(got)
        tells = self.tells(got, out, qs)
        rank = {id(t): t.size + 6 * self.odd(t.expr) - 40 * tells[id(t)] for t in got}
        for t in sorted(got, key=lambda t: (rank[id(t)], t.size)):
            if tells[id(t)] < 0.05:                                           # nothing the head puts out
                continue
            says = self.says(t.data, qs) + (b"signed" if "(* 2" in shrdlu.show(t.expr) else b"")
            if same.get(says, 0) >= 3:
                continue
            r = t.data if t.data.ndim == 2 else None
            if r is not None and self.plain(r, qs):
                continue
            if r is not None and readable(np.where(r == NONE, -1, r)) or \
                    r is None and all(readable(t.data[..., v]) for v in range(self.V)):
                keep.append(t)
                same[says] = same.get(says, 0) + 1
            if len(keep) >= 50:
                break
        return keep

    def conditions(self, qs: list[int], some=slice(None), most: int | None = None) -> list[tuple]:
        """Comparisons between a key's term and a query's, or a key's and a number, shortest first: (with
        "_j" the key, where it holds [B, q, n], its two sides)."""
        T = [t for t in self.terms() if t.data.ndim == 2]
        numbers = range(max(self.V or 0, 2))
        out, last = [], len(qs) == 1
        for k in self.known:
            if not _has(k.expr, "i"):
                continue
            e = _sub(k.expr, "i", "_j")
            for op in CMP:
                out += [([op, e, q.expr], (k, q)) for q in T if not (last and _has(q.expr, "i"))]
                if op in ("=", "<", ">") and (k.size <= 3 or k.uses):
                    out += [([op, e, c], (k, c)) for c in numbers]
        gather = lambda e: e[0] == "=" and e[1] == "_j"                       # it will read `(x e)`, 2 shorter
        out.sort(key=lambda c: shrdlu.size(c[0]) - 2 * gather(c[0]) - 10 * (not isinstance(c[1][1], Term)))
        shape = lambda p: np.broadcast_to(p, (p.shape[0], len(qs), self.n))
        return [(e, shape(self.on(c, qs, e[0], some)), c) for e, c in out[:most]]

    def on(self, c, qs, op, some=slice(None)) -> np.ndarray:
        """Where a condition holds."""
        k, q = c
        return OPS[op](k.data[some][:, None, :], q.data[some][:, qs, None] if isinstance(q, Term) else q)

    def picking(self, heads: np.ndarray, qs: list[int], seen: np.ndarray) -> list[Term]:
        """Reductions whose picked keys hold the attention of `heads` [H, B, q, n]. Several heads may
        share the work, each taking the queries that hold some of the tokens."""
        some = slice(0, 160)                                                  # attention is tested on a few inputs
        heads = heads[:, some]
        A, B = heads.mean(0), heads.shape[1]
        tok = self.x[some][:, qs].astype(int).reshape(-1)
        each = np.eye(tok.max() + 1)[tok]

        def held(w: np.ndarray) -> np.ndarray:
            on = (heads * w).sum(-1).reshape(len(heads), -1)                  # [H, B q]
            return on[(on @ each).argmax(0)[tok], np.arange(len(tok))].reshape(B, len(qs))

        masks = [([], seen[None])]
        i, j = np.array(qs)[:, None], np.arange(self.n)[None]
        if len(qs) > 1:
            masks = masks * (not self.lst.causal) + [([["<=", "_j", "i"]], (j <= i)[None]), ([["<", "_j", "i"]], (j < i)[None])]
        order = np.arange(self.n)
        got = []
        conds = self.conditions(qs, some)
        for mask, m in masks:
            for e, p, c in conds:
                p = np.broadcast_to(p & m, (B, len(qs), self.n))
                has = p.any(-1)
                if has.mean() < 0.02:
                    continue
                for kind in ("the", "last", "first"):
                    w = p if kind == "the" else p & (np.where(p, order, -1).max(-1, keepdims=True) == order) if kind == "last" \
                        else p & (np.where(p, order, self.n).min(-1, keepdims=True) == order)
                    if kind == "the" and (p.sum(-1)[has] > 1).any() and np.ptp(A[p]) > 0.5:
                        continue
                    if kind == "the" and not has.all():
                        continue
                    on = held(w)
                    if on[has].mean() > 0.85:
                        size = shrdlu.size(e) + 3 * len(mask) - 50 * on.mean()
                        got.append((size, kind, mask, e, c))
                        break
        out = []
        got = sorted(got, key=lambda g: g[0])[:24]
        for _, kind, mask, e, c in got:
            m = next(m for a, m in masks if a == mask)
            full = np.broadcast_to(self.on(c, qs, e[0]) & m, (self.B, len(qs), self.n))
            if kind == "the" and not full.any(-1).all():
                continue
            for body in self.known:
                K = np.broadcast_to(body.data[:, None, :], full.shape)
                uses = body.uses | c[0].uses | (c[1].uses if isinstance(c[1], Term) else frozenset())
                be = _sub(body.expr, "i", "_j")
                if kind == "the":
                    v = np.where(full, K, 0).sum(-1) / full.sum(-1)
                    expr = _sub(body.expr, "i", e[2]) if e[0] == "=" and e[1] == "_j" else ["the", ["_j", e], be]
                    out.append(self.reduction(expr, v, uses))
                    continue
                for d in ("none", -1, "n", 0):
                    dv = {"none": NONE, "n": float(self.n)}.get(d, d)
                    v = shrdlu_reduce(kind, full, K, dv)
                    out.append(self.reduction([kind, ["_j", ["&", *mask, e] if mask else e], be, d], v, uses))
                    if full.any(-1).all():
                        break
        for body in self.known:                                               # the largest or smallest
            K = np.broadcast_to(body.data[:, None, :], (self.B, len(qs), self.n))
            for kind, sign in (("maximum", 1), ("minimum", -1)):
                v = np.where(seen[None], sign * K, -np.inf)
                top = v == v.max(-1, keepdims=True)
                if held(top[some]).mean() > 0.95:
                    b = ["_j", ["<=", "_j", "i"]] if self.lst.causal else "_j"
                    out.append(self.reduction([kind, b, _sub(body.expr, "i", "_j")], sign * v.max(-1), body.uses))
        return out

    def adding(self, qs: list[int], seen: np.ndarray) -> Iterator[Term]:
        """Reductions that add up over the keys, for a head that attends evenly."""
        i, j = np.array(qs)[:, None], np.arange(self.n)[None]
        masks = [([], np.ones_like(seen)[None])] * (not self.lst.causal or len(qs) == 1)
        if len(qs) > 1:
            masks += [([["<=", "_j", "i"]], (j <= i)[None]), ([["<", "_j", "i"]], (j < i)[None])]
        conds = self.conditions(qs, most=900)
        binder = lambda mask: ["_j", mask[0]] if mask else "_j"
        for mask, m in masks:
            for e, p, c in conds:
                p = np.broadcast_to(p & m, (self.B, len(qs), self.n))
                uses = c[0].uses | (c[1].uses if isinstance(c[1], Term) else frozenset())
                pe = ["&", *mask, e] if mask else e
                r = p.sum(-1).astype(float)
                if 0 < r.max() and np.ptp(r) > 0:
                    yield self.reduction(["count", "_j", pe], r, uses)
                    if r.max() > 1:
                        yield self.reduction(["any", "_j", pe], (r > 0).astype(float), uses)
                    if c[1] is not None and not isinstance(c[1], Term):       # which match came last, or first
                        order = np.arange(self.n, dtype=float)
                        for kind in ("last", "first"):
                            for d in ("none", -1):
                                v = shrdlu_reduce(kind, p, np.broadcast_to(order, p.shape), NONE if d == "none" else d)
                                yield self.reduction([kind, ["_j", pe], "_j", d], v, uses)
                            v = shrdlu_reduce(kind, p, np.broadcast_to(self.x[:, None], p.shape), NONE)
                            yield self.reduction([kind, ["_j", pe], ["x", "_j"], "none"], v, uses)
            signed = [Term(["-", 1, ["*", 2, t.expr]], 1 - 2 * t.data, t.uses) for t in self.known
                      if t.expr != "i" and set(np.unique(t.data)) == {0.0, 1.0}]
            for t in [*self.known, *signed]:
                if t.expr != "i" and _has(t.expr, "i"):
                    v = (t.data[:, None, :] * m).sum(-1)
                    yield self.reduction(["sum", binder(mask), _sub(t.expr, "i", "_j")], np.broadcast_to(v, (self.B, len(qs))), t.uses)
            if self.V:
                vs = np.arange(self.V)
                for t in self.known:
                    if t.expr == "i":
                        continue
                    for op in ("=", "<", "<=", ">"):
                        p = OPS[op](t.data[:, None, :, None], vs) & m[..., None]
                        e = [op, _sub(t.expr, "i", "_j"), "v"]
                        pe = ["&", *mask, e] if mask else e
                        r = np.broadcast_to(p.sum(2).astype(float), (self.B, len(qs), self.V))
                        yield self.reduction(["count", "_j", pe], r, t.uses)
                        if op == "=":
                            yield self.reduction(["any", "_j", pe], (r > 0).astype(float), t.uses)

    def reduction(self, expr, data, uses) -> Term:
        fresh = f"_{next(self.fresh)}"
        e = _sub(expr, "_j", fresh)
        return Term(e, np.asarray(data, float), uses | {shrdlu.show(_rename(e))})

    def everything(self, qs: list[int], seen: np.ndarray) -> Iterator[Term]:
        """Every selection within reach, wherever the heads look."""
        i, j = np.array(qs)[:, None], np.arange(self.n)[None]
        masks = [([], seen[None])]
        if len(qs) > 1:
            masks = masks * (not self.lst.causal) + [([["<=", "_j", "i"]], (j <= i)[None]), ([["<", "_j", "i"]], (j < i)[None])]
        conds = self.conditions(qs, most=500)
        for mask, m in masks:
            for e, p, c in conds:
                full = np.broadcast_to(p & m, (self.B, len(qs), self.n))
                hits = full.sum(-1)
                if (hits > 0).mean() < 0.02:
                    continue
                pe = ["_j", ["&", *mask, e] if mask else e]
                uses = c[0].uses | (c[1].uses if isinstance(c[1], Term) else frozenset())
                for body in self.known[:6]:
                    K, be = np.broadcast_to(body.data[:, None, :], full.shape), _sub(body.expr, "i", "_j")
                    if (hits == 1).all():
                        expr = _sub(body.expr, "i", e[2]) if e[0] == "=" and e[1] == "_j" else ["the", pe, be]
                        yield self.reduction(expr, np.where(full, K, 0).sum(-1), uses | body.uses)
                        continue
                    for kind in ("last", "first"):
                        yield self.reduction([kind, pe, be, "none"], shrdlu_reduce(kind, full, K, NONE), uses | body.uses)
        b = ["_j", ["<=", "_j", "i"]] if self.lst.causal else "_j"
        for body in self.known:
            K = np.broadcast_to(body.data[:, None, :], (self.B, len(qs), self.n))
            for kind, sign in (("maximum", 1), ("minimum", -1)):
                v = sign * np.where(seen[None], sign * K, -np.inf).max(-1)
                yield self.reduction([kind, b, _sub(body.expr, "i", "_j")], v, body.uses)

    def telling(self, l: int, y: np.ndarray, most: int = 100) -> list[Term]:
        """The reductions that say the most about the answers, at the positions layer `l` runs at."""
        qs, seen = self.queries(self.run.layers[l]["A"].shape[2])
        hot = np.eye(int(y.max()) + 1)[y.astype(int)]
        hot = hot if hot.shape[1] == len(qs) else np.repeat(hot[:, -1:], len(qs), 1)
        got = _distinct(itertools.chain(self.everything(qs, seen), self.adding(qs, seen)))
        tells = self.tells(got, hot, qs)
        rank = {id(t): t.size + 6 * self.odd(t.expr) - 40 * tells[id(t)] for t in got}
        keep, same = [], {}
        for t in sorted(got, key=lambda t: (rank[id(t)], t.size)):
            if t.data.ndim == 2 and self.plain(t.data, qs):
                continue
            says = self.says(t.data, qs) + (b"signed" if "(* 2" in shrdlu.show(t.expr) else b"")
            if same.get(says, 0) >= 3:
                continue
            keep.append(t)
            same[says] = same.get(says, 0) + 1
            if len(keep) >= most:
                break
        return keep

    def build(self, found: dict[str, list[Term]]) -> None:
        """Keep what a layer found, and let later layers build on the best of it."""
        full = []
        for name, terms in found.items():
            if terms:
                self.found[name] = terms
                flat = [t for t in terms if t.data.ndim == 2 and t.data.shape[1] == self.n]
                full += flat[:8] + [t for t in flat[8:] if "(* 2" in shrdlu.show(t.expr)][:1]
        self.known += _distinct(full)

    def from_answers(self, y: np.ndarray) -> None:
        """One round per layer, each building on the ones before, with no look at the heads."""
        for l in range(self.lst.n_layers):
            self.build({f"round {l}": self.telling(l, y)})

    def from_heads(self) -> None:
        """Every head in turn, each layer building on the ones before."""
        for l in range(self.lst.n_layers):
            heads = {f"L{l} H{h}": self.head(l, h) for h in range(self.lst.heads)}
            self.build({**heads, f"L{l} added": self.together(l), f"L{l} shared": self.shared(l)})


def shrdlu_reduce(kind: str, p: np.ndarray, e: np.ndarray, d: float) -> np.ndarray:
    m = p.shape[-1]
    i = p.argmax(-1) if kind == "first" else m - 1 - p[..., ::-1].argmax(-1)
    return np.where(p.any(-1), np.take_along_axis(e, i[..., None], -1)[..., 0], d)


def _distinct(terms: Iterable[Term]) -> list[Term]:
    """The shortest term for each set of values, shortest first."""
    best: dict[tuple, Term] = {}
    for t in terms:
        key = (t.data.shape, hashlib.sha256(np.round(t.data, 6).tobytes()).digest())
        if key not in best or t.size < best[key].size:
            best.pop(key, None)                                               # so that ties keep their order
            best[key] = t
    return sorted(best.values(), key=lambda t: t.size)


# --- the answer ----------------------------------------------------------------------------------


def _number(c, like: np.ndarray) -> Term:
    return Term(c, np.full(like.shape, NONE if c == "none" else float(c)))


class _Answer:
    """The shortest expressions over the streams a search found that give the listing's answers."""

    def __init__(self, s: _Search, y: np.ndarray) -> None:
        self.s, self.y = s, y                                                 # y: [B, q]
        q = y.shape[1]
        last = q == 1 and s.lst.readout == "last"
        ranked = [t for row in itertools.zip_longest(*s.found.values()) for t in row if t is not None]   # each head's best first
        leaves = ([] if last else s.known[:2]) + ranked
        crop = lambda t: Term(t.expr, t.data[:, -q:], t.uses)
        leaves = [crop(t) for t in leaves if not (last and _has(t.expr, "i"))]
        self.flat = _distinct([t for t in leaves if t.data.ndim == 2][:120])
        self.byval = _distinct([t for t in leaves if t.data.ndim == 3][:16])
        like = np.zeros(y.shape)
        V = [s.V] if s.V and s.V > 2 else []
        self.numbers = [_number(c, like) for c in dict.fromkeys([0, 1, 2, "none", *V])] + [Term("n", like + s.n)]
        if last:
            self.numbers += [_number(c, like) for c in range(3, s.n)]

    def values(self) -> list[Term]:
        """Reductions over the values, of what the heads say of each value."""
        s, out = self.s, []
        if not self.byval:
            return out
        V = s.V
        up = lambda a: a if a.ndim == 3 else a[..., None]
        vs = Term("v", np.broadcast_to(np.arange(V, dtype=float), (*self.y.shape, V)))
        sides = [vs, *self.byval, *self.flat[:12], *self.numbers]
        for a in self.byval:
            for kind, best in (("maximum", a.data.max(-1)), ("minimum", a.data.min(-1))):
                pick = (a.data == best[..., None]).argmax(-1).astype(float)
                other = _sub(a.expr, "v", "u")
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
        return _distinct(out)

    def search(self, most: int = 24) -> list[Term]:
        """The expressions that give every answer, shortest first, or the closest one alone."""
        y = self.y
        rows = np.random.default_rng(0).permutation(y.size)
        byval = self.values()
        T0 = _distinct(self.numbers + self.flat + byval)
        none = self.s.none
        given = lambda t: np.where(t.data == NONE, NONE if none is None else none, t.data)
        hits = [t for t in T0 if (given(t) == y).all()]
        T0 = _distinct(self.numbers + self.flat + byval[:60])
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


# --- the whole thing -----------------------------------------------------------------------------


def decompile(lst: Listing, x: np.ndarray | None = None, *, none: int | None = None, name: str = "f") -> Reading:
    """The shortest program found that explains a listing. It is read on the inputs `x` [B, n] (by default
    1600 or so, chosen to be telling) and tested on them, or by default on plain ones; `none` is the
    class that stands for no answer. When none explains it: the closest, and the shortest of those."""
    if x is None:
        every = inputs(lst.n, lst.vocab)
        x, plain = _start(every, lst.vocab, 1600), np.random.default_rng(0).permutation(every)[:1500]
    else:
        x = plain = np.asarray(x)
    s = _Search(lst, x, none)
    y = s.run.logits.argmax(-1).numpy().astype(float).reshape(len(x), -1)
    test = s.run if plain is x else interpret(lst, torch.as_tensor(plain))
    best, tried = None, set()
    for source in ("answers", "heads"):
        s = _Search(lst, x, none, s.run)
        s.from_answers(y) if source == "answers" else s.from_heads()
        for t in _Answer(s, y).search():
            body = _rename(t.expr)
            body = ["each", "i", body] if lst.readout == "all" else body
            if shrdlu.show(body) in tried:
                continue
            tried.add(shrdlu.show(body))
            p = Program(name, "x", body)
            read = Reading(p, swap(lst, p, plain, none=none, run=test), source)
            if read.explains:
                return read
            rank = lambda r: (r.agree, -r.size, r.swap.kept)
            if best is None or rank(read) > rank(best):
                best = read
    return best
