"""What each head of a listing does, one by one, next to a program that gives its answers (docs/compiler.md).

The swap test asks every head to look where the program does. Trained heads often do less than that or do it
unevenly, so when it fails, each head gets the simplest description here that keeps the answers:

- it says nothing: one constant for each place;
- it looks where one of the program's reads does, or evenly at every key;
- it does so with one fixed weight per key token and one per key place;
- when only the last token answers, that token may have fixed weights of its own;
- it takes turns: for some places, and places the read picks there, it looks where the program does, and
  for the others it says nothing;
- it weighs its keys by a short score of one to three terms.

A term is one number times something short: a product of something the query holds and something the key
holds, a comparison between them, or a look of the program's. A QK channel multiplies two ramps, so ramps
such as `(max 0 (- _j i))` are among the short things. A token holds what the decompiler named, and what the
program works out from no more reads than the layers below could make.

With enough terms anything fits, so there is a control. It fits as many terms with wrong names, where each
variable's values are shuffled among themselves, say 3 for 0 and 0 for 5. A table is as easy to fit with
those, and what `<`, `-` and `=` between two variables mean is gone. The names count when the wrong ones
don't keep the answers, and lose at least three times as many of them. A second control silences every head.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import shrdlu
from .asm import Listing, Run, interpret
from .swap import BAR, _depth, _lean, depths, looks, picking, silence, turns
from .terms import Term, has, rename, sub

TERMS = 3         # the most terms a head may have
DRAWS = 6         # sets of wrong names
FEW = 300         # inputs the numbers are fitted on
SHARP = 20        # how far above the others a value's weight has to be to say the head looks for it
FIRM = 0.998      # answers one head's description has to keep by itself, if it can


@dataclass
class Does:
    """What one head is taken to do."""

    kind: str                                         # "silent", "look", "lean", "own", "turns" or "terms"
    read: str = "even"                                # the program's read it follows, or "even"
    weights: np.ndarray | None = None                 # fixed ones, as logits: one per value, then one per place
    last: np.ndarray | None = None                    # and those of the token that answers
    terms: tuple = ()                                 # (number, expression) for each
    duty: float = 1.0                                 # the share of tokens it is on duty for
    values: int = 0                                   # how many of the fixed weights are for values

    @property
    def text(self) -> str:
        look = "evenly" if self.read == "even" else "at its own token" if self.read == "own token" else f"where {self.read} does"
        if self.kind == "silent":
            return "says nothing"
        if self.kind == "turns":
            return f"looks {look} for {self.duty:.0%} of the tokens, and says nothing for the rest"
        if self.kind == "terms":
            parts = [f"(* {c:.2g} {shrdlu.show(rename(['count', '_j', e])[2])})" if not isinstance(e, str) else f"(* {c:.2g} [where {e} looks])" for c, e in self.terms]
            return f"weighs its keys by {parts[0] if len(parts) == 1 else '(+ ' + ' '.join(parts) + ')'}{self.fixed(self.weights, ', and ')}"
        if self.last is None:
            return self.leaning(look, self.weights)
        return f"{self.leaning(look, self.weights)}; the last token {self.leaning(look, self.last)}"

    def leaning(self, look: str, t: np.ndarray | None) -> str:
        """Where a head with these fixed weights looks. One that weighs a single value or place far above the
        others looks for it."""
        if t is not None and self.read == "even":
            for w, name in zip(np.split(t, [self.values]), ("(= (x j) {})", "(= j {})"), strict=True):
                rest, top = np.sort(w)[-2:]
                if top - rest > np.log(SHARP):
                    return f"looks for {name.format(w.argmax())}, and evenly where there is none"
        return f"looks {look}{self.fixed(t, ', with ')}"

    def fixed(self, t: np.ndarray | None, lead: str) -> str:
        """The fixed weights in words, each as a share of the largest one, if any of them are far from it."""
        if t is None:
            return ""
        out = []
        for what, w in zip(("values", "places"), np.split(t, [self.values]), strict=True):
            w = np.exp(w - w.max())
            if w.min() < 0.8:
                out.append(f"{what} weighed {' '.join(f'{v:.2g}'.replace('0.', '.', 1) if v < 0.995 else '1' for v in w)}")
        return lead + " and ".join(out) if out else ""


@dataclass
class Heads:
    """How the heads do it, and what that keeps."""

    kept: float                       # the share of answers kept with every head doing what it is taken to do
    does: dict[str, Does]             # by head, "L0 H1"
    wrong: float | None = None        # the most that any set of wrong names keeps, if some heads need terms
    silent: float | None = None       # the share kept with every head saying nothing

    @property
    def holds(self) -> bool:
        """The answers stay, and neither control explains why."""
        named = self.wrong is None or self.wrong < BAR and 1 - self.wrong >= 3 * (1 - self.kept)
        return self.kept >= BAR and named and (self.silent is None or self.silent < self.kept - 0.1)


class _Head:
    """One head's attention `A` [B, q, n], as a softmax of fixed key weights, `F` [B, n, c], and terms."""

    def __init__(self, A: np.ndarray, seen: np.ndarray, F: np.ndarray, t: np.ndarray | None = None) -> None:
        self.A, self.F, self.seen, self.t = A[:FEW], F, np.where(seen, 0.0, -1e9), np.zeros(F.shape[-1]) if t is None else t
        self.fit([])

    def attention(self, terms: list[np.ndarray], few: slice) -> np.ndarray:
        s = self.seen + (self.F[few] @ self.t[: self.F.shape[-1]])[:, None]
        for c, p in zip(self.t[self.F.shape[-1]:], terms, strict=True):
            s = s + c * p[few]
        P = np.exp(s - s.max(-1, keepdims=True))
        return P / P.sum(-1, keepdims=True)

    def fit(self, terms: list[np.ndarray], steps: int = 15) -> None:
        """The numbers that bring the softmax closest to the attention in cross-entropy, by Newton's method."""
        few, F = slice(0, FEW), self.F[:FEW]
        (B, q, n), c, m = self.A.shape, F.shape[-1], len(terms)
        X = np.stack([p[few] for p in terms], -1) if m else np.zeros((B, q, n, 0))
        self.t = np.concatenate([self.t[:c], np.zeros(m)])
        ridge = 1e-3 * B * q * np.concatenate([np.ones(c), [0.1 * max(X[..., i].var(), 1e-6) for i in range(m)]])
        for _ in range(steps):
            P = self.attention(terms, few)
            D, PX = P - self.A, P[..., None] * X
            g = np.concatenate([np.einsum("bqj,bjc->c", D, F), np.einsum("bqj,bqjm->m", D, X)]) + ridge * self.t
            mean = np.concatenate([np.einsum("bqj,bjc->bqc", P, F), PX.sum(2)], -1)
            FX = np.einsum("bjc,bqjm->cm", F, PX)
            H = np.block([[np.einsum("bj,bjc,bjd->cd", P.sum(1), F, F, optimize=True), FX], [FX.T, np.einsum("bqjm,bqjl->ml", PX, X)]])
            d = np.linalg.solve(H - np.einsum("bqc,bqd->cd", mean, mean) + np.diag(ridge), g)
            self.t = self.t - d / max(1.0, np.abs(d).max() / 3)
            if np.abs(d).max() < 1e-3:
                break
        self.P = self.attention(terms, few)
        self.loss = -float((self.A * np.log(np.maximum(self.P, 1e-30))).sum())

    def add(self, terms: list, *names) -> list:
        """One more term, and then each earlier one picked again with the others in place, where that helps:
        the sharpest term alone, say `(= _j i)`, is often not the one to have beside others."""
        found = self.best(*names)
        if found is None:
            return terms
        terms = [*terms, found]
        self.fit([p for _, p in terms])
        for i in range(len(terms) - 1):
            loss, rest = self.loss, terms[:i] + terms[i + 1:]
            self.fit([p for _, p in rest])
            found = self.best(*names)
            if found is not None:
                self.fit([p for _, p in [*rest, found]])
                if self.loss < loss * (1 - 1e-4):
                    terms = [*rest, found]
                    continue
            self.fit([p for _, p in terms])
        return terms

    def best(self, asks: list, keys: list, pairs: list) -> tuple[object, np.ndarray] | None:
        """The term that would help the fit the most from where it stands, by a score test."""
        P, D, least = self.P, self.A - self.P, 1e-4 * FEW
        f, g = (np.stack([d[:FEW] for _, d, _ in side], -1) for side in (asks, keys))
        fitted = np.array([[a[2] + k[2] for k in keys] for a in asks])
        slope = np.einsum("bqa,bqj,bjk->ak", f, D, g, optimize=True)
        curve = np.einsum("bqa,bqk->ak", f**2, np.einsum("bqj,bjk->bqk", P, g**2) - np.einsum("bqj,bjk->bqk", P, g) ** 2, optimize=True)
        gain = np.where((curve > least) & (fitted <= 1), slope**2 / np.maximum(curve, 1e-9), 0) * (1 - 0.03 * fitted)
        a, k = np.unravel_index(gain.argmax(), gain.shape)
        top, found = gain[a, k], (["*", asks[a][0], keys[k][0]], asks[a][1][:, :, None] * keys[k][1][:, None])
        for e, p in pairs:
            few = p[:FEW]
            curve = (P * (few - (P * few).sum(-1, keepdims=True)) ** 2).sum()
            if curve > least and 1.05 * (D * few).sum() ** 2 / curve > top:
                top, found = 1.05 * (D * few).sum() ** 2 / curve, (e, p)
        return found if top > 0 else None


def _shapes(e, d: np.ndarray) -> list[tuple[object, np.ndarray, int]]:
    """What one side of a channel can say of a variable: itself, one of its values, or a ramp. The last
    entry is how many numbers were picked."""
    out, levels = [(e, d, 0)], np.unique(d)
    if 2 < len(levels) <= 12:
        out += [(["=", e, float(c)], (d == c) * 1.0, 1) for c in levels] + [(["<", e, float(c)], (d < c) * 1.0, 1) for c in levels[2:-1]]
        for c in levels[1:-1]:
            out += [(["max", 0, ["-", e, float(c)]], np.maximum(0, d - c), 1), (["max", 0, ["-", float(c), e]], np.maximum(0, c - d), 1)]
    return out


def _between(k, q, kd: np.ndarray, qd: np.ndarray) -> list[tuple[object, np.ndarray]]:
    """Comparisons between something the key holds and something the query holds, with no number picked."""
    kd, qd = kd[:, None], qd[:, :, None]
    near = [(["=", k, q if o == 0 else ["+", q, o]], (kd == qd + o) * 1.0) for o in (-1, 0, 1)]
    return [*near, (["<", k, q], (kd < qd) * 1.0), (["<=", k, q], (kd <= qd) * 1.0),
            (["max", 0, ["-", k, q]], np.maximum(0, kd - qd)), (["max", 0, ["-", q, k]], np.maximum(0, qd - kd)), (["abs", ["-", q, k]], np.abs(qd - kd))]


def _parts(p: shrdlu.Program) -> list:
    """What the program works out on the way for the position "i": its parts that need at least one read."""
    out = []

    def walk(e, bound):
        if not isinstance(e, list) or not e:
            return
        if e[0] == "each":
            return walk(_as_i(e), bound)
        inner = bound
        if e[0] in shrdlu.REDUCTIONS:
            name, *_ = shrdlu.binder(e[1])
            inner = bound | {name}
        if not any(has(e, b) for b in bound) and _depth(e) and not (isinstance(e[0], str) and e[0] not in shrdlu.REDUCTIONS and e[0] not in shrdlu.OPS and len(e) > 2):
            out.append(e)
        for u in e[1:]:
            walk(u, inner)

    walk(p.body, frozenset())
    return out


def _as_i(e: list):
    """The body of an `each`, with its position called "i"."""
    name = e[1] if isinstance(e[1], str) else e[1][0]
    return e[2] if name == "i" else sub(e[2], name, "i")


class _Describer:
    def __init__(self, lst: Listing, p: shrdlu.Program, x: np.ndarray, run: Run, held: list[list[Term]], layers) -> None:
        self.lst, self.x, self.run, self.key = lst, x, run, layers.key
        self.B, self.n = x.shape
        self.y = run.logits.argmax(-1).numpy()
        self.reads = looks(p, x, lst.vocab, lst.causal)
        self.depth = depths(self.reads)
        parts = [(t, _depth(t.expr)) for t in map(layers.term, _parts(p)) if t is not None and t.data.ndim == 2]
        self.holds = [[*(t for t in ts if t.data.ndim == 2), *(t for t, d in parts if d < 2**l)] for l, ts in enumerate(held)]
        self.F = np.concatenate([np.eye(lst.vocab)[x], np.broadcast_to(np.eye(self.n), (self.B, self.n, self.n))], -1)
        self.seen = np.tril(np.ones((self.n, self.n), bool)) if lst.causal else np.ones((self.n, self.n), bool)
        self.names: dict[tuple, tuple] = {}
        self.made: dict[tuple, tuple] = {}
        self.grown: dict[tuple, tuple] = {}

    def able(self, l: int) -> dict[str, np.ndarray]:
        """The program's reads that a head of layer l could follow."""
        return {r: w for r, w in self.reads.items() if self.depth[r] <= 2**l}

    def sides(self, l: int, draw: int | None) -> tuple:
        """What the terms of layer l's heads are made of, with wrong names under a `draw`."""
        if (l, draw) not in self.names:
            rng = np.random.default_rng(draw)

            def shuffled(d):
                levels, c = np.unique(d, return_inverse=True)
                return d if draw is None else rng.permutation(levels)[c.reshape(d.shape)]

            ts, q = self.holds[l], self.run.layers[l]["A"].shape[2]
            asked, there = [(t.expr, shuffled(t.data)[:, -q:]) for t in ts], [(self.key(t.expr), shuffled(t.data)) for t in ts]
            pairs = [p for k, kd in there for e, d in asked for p in _between(k, e, kd, d)]
            for r, w in self.able(l).items():
                if r not in ("even", "own token") and ", else own" not in r and (w == 0).any():
                    w = w if draw is None else w[rng.permutation(self.B)][:, rng.permutation(self.n)]     # other tokens' looks
                    pairs.append((r, (w > 0)[:, -q:] * 1.0))
            self.names[l, draw] = [s for e, d in asked for s in _shapes(e, d)], [s for e, d in there for s in _shapes(e, d)], pairs
        return self.names[l, draw]

    def terms(self, l: int, h: int, most: int, draw: int | None) -> tuple[_Head, list]:
        """A head's score with this many terms, grown one at a time."""
        k = l, h, draw
        if k not in self.grown:
            self.grown[k] = [(self.head(l, h), [])]
        while len(self.grown[k]) <= most:
            head, terms = self.grown[k][-1]
            new = self.head(l, h, head.t[: self.F.shape[-1]])
            new.fit([p for _, p in terms])
            self.grown[k].append((new, new.add(terms, *self.sides(l, draw))))
        return self.grown[k][most]

    def head(self, l: int, h: int, t: np.ndarray | None = None) -> _Head:
        A = self.run.layers[l]["A"][:, h].numpy()
        return _Head(A, self.seen[-A.shape[1]:], self.F, t)

    def option(self, l: int, h: int, kind: str, draw: int | None = None) -> tuple[Does, np.ndarray, np.ndarray | None] | None:
        """One kind of description for a head: (what it says, its attention [B, n, n], the tokens it is on duty for)."""
        k = l, h, kind, draw
        if k not in self.made:
            self.made[k] = self._option(l, h, kind, draw)
        return self.made[k]

    def _option(self, l: int, h: int, kind: str, draw: int | None):
        A, V = self.run.layers[l]["A"][:, h].numpy(), self.lst.vocab
        q = A.shape[1]
        full = lambda P: np.concatenate([np.zeros((self.B, self.n - q, self.n)), P], 1)
        off = lambda w: float(np.abs(A - w[:, -q:]).sum(-1).mean())
        if kind == "silent":
            return Does(kind, duty=0.0), self.reads["even"], np.zeros((self.B, q), bool)
        if kind == "look":
            r = min(self.able(l), key=lambda r: off(self.reads[r]))
            return Does(kind, r), self.reads[r], None
        if kind == "lean":
            best = None
            for r, w in self.able(l).items():
                t = _lean(A[:FEW], w[:FEW, -q:], self.x[:FEW], V)
                a = w * np.exp(self.F @ (t - t.max()))[:, None]
                a = a / np.maximum(a.sum(-1, keepdims=True), 1e-300)
                if best is None or off(a) < best[0]:
                    best = off(a), Does(kind, r, t, values=V), a
            return *best[1:], None
        if kind == "own":
            if self.lst.readout == "all" or q == 1:
                return None
            rest, last = self.head(l, h), self.head(l, h)
            for head, on in ((rest, slice(None, -1)), (last, slice(-1, None))):
                head.A, head.seen = head.A[:, on], head.seen[on]
                head.fit([])
            return Does(kind, "even", rest.t, last.t, values=V), full(np.concatenate([rest.attention([], slice(None)), last.attention([], slice(None))], 1)), None
        if kind == "turns":
            took = turns(A, picking(self.able(l)))
            if took is None or took[1].all() or not took[1].any():
                return None
            r, duty = took
            return Does(kind, r, duty=float(duty.mean())), self.reads[r], duty
        head, terms = self.terms(l, h, int(kind), draw)
        c = self.F.shape[-1]
        said = tuple((float(u), e) for u, (e, _) in zip(head.t[c:], terms, strict=True))
        return Does("terms", "even", head.t[:c], terms=said, values=V), full(head.attention([p for _, p in terms], slice(None))), None

    def play(self, choice: dict[tuple, str], draw: int | None = None) -> float:
        """The share of answers kept with the chosen heads doing what they are taken to do. `draw` gives
        those with terms wrong names."""
        attend, says, now = {}, {}, self.run
        for l in range(self.lst.n_layers):
            here = {h: self.option(l, h, kind, draw if kind.isdigit() else None) for (m, h), kind in choice.items() if m == l}
            attend |= {(l, h): torch.as_tensor(np.array(a), dtype=torch.float64) for h, (_, a, _) in here.items()}
            taking = {h: d for h, (_, _, d) in here.items() if d is not None}
            if taking:
                now = interpret(self.lst, self.run.setup[1], attend=attend, ablate=says, base=now)
            for h, duty in taking.items():
                for c in range(self.lst.head_dim):
                    u = f"L{l} OV {h}.{c}"
                    says[u] = silence(now.units[u].numpy(), self.run.units[u].numpy(), duty)
        return float((interpret(self.lst, self.run.setup[1], attend=attend, ablate=says, base=now).logits.argmax(-1).numpy() == self.y).mean())


def describe(lst: Listing, p: shrdlu.Program, x: np.ndarray, run: Run, held: list[list[Term]], layers) -> Heads:
    """The simplest description of each head that keeps the answers. `held` is what a token holds before each
    layer. Each head is first described by itself, and then changed while that helps them all together."""
    d = _Describer(lst, p, x, run, held, layers)
    slots = [(l, h) for l in range(lst.n_layers) for h in range(lst.heads)]
    silent, out = d.play(dict.fromkeys(slots, "silent")), None
    plain = ["silent", "look", "lean", "own", "turns"]
    for kinds in (plain, [*plain, *map(str, range(1, TERMS + 1))]):    # terms only where nothing else does
        choice = {}
        for k in slots:
            alone = {}
            for kind in kinds:
                if d.option(*k, kind) is not None:
                    alone[kind] = d.play({k: kind})
                    if alone[kind] >= FIRM:
                        break
            choice[k] = kind if alone.get(kind, 0) >= FIRM else max(alone, key=alone.get)
        kept = d.play(choice)
        while kept < BAR:                                             # change the one head that helps the most
            tried = [(d.play({**choice, k: kind}), -i, k, kind) for k in slots for i, kind in enumerate(kinds) if kind != choice[k] and d.option(*k, kind) is not None]
            top = max(tried, key=lambda t: t[:2])
            if top[0] < kept + 0.0005:
                break
            kept, _, k, kind = top
            choice[k] = kind
        wrong = max(d.play(choice, draw=r) for r in range(DRAWS)) if kept >= BAR and any(kind.isdigit() for kind in choice.values()) else None
        found = Heads(kept, {f"L{l} H{h}": d.option(l, h, kind)[0] for (l, h), kind in choice.items()}, wrong, silent)
        if out is None or (found.holds, found.kept) > (out.holds, out.kept):
            out = found
        if out.holds:
            break
    return out
