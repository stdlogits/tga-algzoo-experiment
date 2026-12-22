"""Short weights: how a head weighs its keys, in a few short terms (docs/compiler.md).

A head's attention is a softmax of a score. As in the swap test, each key may have a fixed weight for its
token and one for its place. Here the score may also have up to three terms. A term is one number times
something short: a product of something the query holds and something the key holds, a comparison between
them, or a look of the program's. A QK channel multiplies two ramps, so ramps such as `(max 0 (- _j i))`
are among the short things.

With enough terms anything fits, so there is a control. It fits as many terms with wrong names, where each
variable's values are shuffled among themselves, say 3 for 0 and 0 for 5. A table is as easy to fit with
those, and what `<`, `-` and `=` between two variables mean is gone. The names count when they keep the
answers, none of the wrong ones do, and the best of those lose at least twice as many.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import shrdlu
from .asm import Listing, Run, interpret
from .decompile import Term, _rename

BAR = 0.99        # the share of answers the terms have to keep
TERMS = 3         # the most terms a head may have
DRAWS = 6         # sets of wrong names
FEW = 300         # inputs the numbers are fitted on


@dataclass
class Weights:
    """How the heads weigh their keys, and what that keeps."""

    kept: float                                         # the share of answers kept with every head weighed so
    wrong: float                                        # the most that any set of wrong names keeps, with as many terms or fewer
    lean: float                                         # the share kept with the fixed weights alone
    heads: dict[str, list[tuple[float, object]]]        # by head, "L0 H1": each term's number and expression

    @property
    def holds(self) -> bool:
        """The answers stay, and the wrong names lose at least twice as many of them."""
        return self.kept >= BAR and self.wrong < BAR and 1 - self.wrong >= 2 * (1 - self.kept)

    def text(self, head: str) -> str:
        """A head's terms as one shrdlu score."""
        parts = [f"(* {c:.2g} {shrdlu.show(_rename(['count', '_j', e])[2])})" if not isinstance(e, str) else f"(* {c:.2g} [{e}])" for c, e in self.heads[head]]
        return parts[0] if len(parts) == 1 else f"(+ {' '.join(parts)})"


class _Head:
    """One head's attention `A` [B, q, n], as a softmax of fixed key weights, `F` [B, n, c], and terms."""

    def __init__(self, A: np.ndarray, seen: np.ndarray, F: np.ndarray) -> None:
        self.A, self.F, self.seen, self.t = A[:FEW], F, np.where(seen, 0.0, -1e9), np.zeros(F.shape[-1])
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


def weigh(lst: Listing, x: np.ndarray, run: Run, held: list[list[Term]], key, reads: dict[str, np.ndarray], depth: dict[str, int]) -> Weights:
    """Name every head's weights with the fewest terms that keep the answers, all heads at once. `held` is
    what a token holds before each layer, `key` puts such an expression at the key `_j`, and `reads` are
    the program's looks, with how many reads deep each one is."""
    (B, n), y = x.shape, run.logits.argmax(-1).numpy()
    F = np.concatenate([np.eye(lst.vocab)[x], np.broadcast_to(np.eye(n), (B, n, n))], -1)
    every = np.tril(np.ones((n, n), bool)) if lst.causal else np.ones((n, n), bool)
    looks = {r: (w > 0) * 1.0 for r, w in reads.items() if r not in ("even", "own token") and ", else own" not in r and (w == 0).any()}

    def kept(attend: dict) -> float:
        return float((interpret(lst, run.setup[1], attend=attend, base=run).logits.argmax(-1).numpy() == y).mean())

    def grow(most: int, rng: np.random.Generator | None = None) -> list[tuple[float, dict]]:
        """What 0 terms keep, then 1, and so on up to `most`, or until the answers stay. With `rng`, under wrong names."""

        def shuffled(d):
            levels, c = np.unique(d, return_inverse=True)
            return d if rng is None else rng.permutation(levels)[c.reshape(d.shape)]

        heads = {}
        for l in range(lst.n_layers):
            names = [t for t in held[l] if t.data.ndim == 2]
            asked, there = ([(e, shuffled(t.data)) for e, t in side] for side in ([(t.expr, t) for t in names], [(key(t.expr), t) for t in names]))
            q = run.layers[l]["A"].shape[2]
            asks = [s for e, d in asked for s in _shapes(e, d[:, -q:])]
            keys = [s for e, d in there for s in _shapes(e, d)]
            pairs = [p for k, kd in there for e, d in asked for p in _between(k, e, kd, d[:, -q:])]
            pairs += [(r, (w if rng is None else w[rng.permutation(B)])[:, -q:]) for r, w in looks.items() if depth[r] <= 2**l]
            for h in range(lst.heads):
                heads[l, h] = _Head(run.layers[l]["A"][:, h].numpy(), every[-q:], F), asks, keys, pairs, []

        def attend() -> dict:
            out = {}
            for k, (head, *_, terms) in heads.items():
                P = head.attention([p for _, p in terms], slice(None))
                out[k] = torch.as_tensor(np.concatenate([np.zeros((B, n - P.shape[1], n)), P], 1))
            return out

        out = [(kept(attend()), {})]
        while len(out) <= most and out[-1][0] < BAR:
            heads = {k: (head, *names, head.add(terms, *names)) for k, (head, *names, terms) in heads.items()}
            said = {f"L{l} H{h}": [(float(c), e) for c, (e, _) in zip(head.t[F.shape[-1]:], terms, strict=True)] for (l, h), (head, *_, terms) in heads.items()}
            out.append((kept(attend()), said))
        return out

    found = grow(TERMS)
    best = max(range(len(found)), key=lambda i: (found[i][0] >= BAR, found[i][0]))
    wrong = max(k for d in range(DRAWS) for k, _ in grow(best, np.random.default_rng(d))) if best else 0.0
    return Weights(found[best][0], wrong, found[0][0], found[best][1])
