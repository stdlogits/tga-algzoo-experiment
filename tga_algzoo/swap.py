"""The swap test: does a shrdlu program explain an etaoin listing (docs/compiler.md)?

A program says where each of its reads looks. Give every head of the listing the attention that one
of the program's reads would have, all heads at once, and count the answers that stay the same. The
program explains the listing when nearly all of them do.

A head gets the read its own attention is closest to, among those its layer could know: the look
`(x (x (x i)))` needs what `(x (x i))` fetched, so no head of layer 0 can be given it. Each layer can
double how many reads deep a look goes, since a token can fetch what another one has fetched. Two more are always on offer, because every
program has them: an even look at every key, and a look at the head's own token. Where a read picks
nothing, the program doesn't say where to look, and one of those two fills in.

A trained head often leans toward some tokens or places whatever the program says. So when the plain
swap fails, each read may also carry one fixed weight per key token and one per key place, fitted to
the head. Those are printed as a note.

Heads also share a look. For some places and tokens one head looks where the program does, and for the
rest another one. So when leaning fails too, a head is either on duty or silent. A case is a query's
place and the place its read picks. In each case a head has to look exactly where the program does, or
say one constant for the place. `silent` is the control: the answers kept with every head silent in every
case. When it is as high as `kept`, the heads don't matter.

The test is about where heads look, so it says little when they only add things up. `bare` measures
that: the answers kept with the two looks every program has and no others. When it is as high as
`kept`, any program that gives the same answers would do as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import shrdlu
from .asm import Listing, Run, interpret, read
from .shrdlu import NONE, Program

BAR = 0.99        # the share of answers a program must keep to explain a listing


@dataclass
class Look:
    """What one head is taken to be doing."""

    read: str                         # the program's read, "even" or "own token"
    off: float                        # how much of the head's attention lies elsewhere, 0 to 1
    lean: dict = field(default_factory=dict)      # "token 3" or "place 5" -> its weight, when fitted
    duty: float | None = None         # the share of tokens it is on duty for, when heads share the looks


@dataclass
class Swap:
    """What the swap test found."""

    kept: float                       # the share of the listing's answers that stay
    bare: float                       # the share that stay with only the looks every program has
    agree: float                      # the share the program itself gives
    heads: dict[str, Look]            # by head, "L0 H1"
    silent: float | None = None       # the share that stay with every head silent, when heads share the looks

    @property
    def holds(self) -> bool:
        """The answers stay with each head looking where the program does, and not just because of the cases."""
        return self.kept >= BAR and (self.silent is None or self.silent < self.kept - 0.1)

    @property
    def explains(self) -> bool:
        return self.agree == 1 and self.holds


def _even(w: np.ndarray) -> np.ndarray:
    return w / np.maximum(w.sum(-1, keepdims=True), 1e-12)


def looks(p: Program, x: np.ndarray, vocab: int | None, causal: bool) -> dict[str, np.ndarray]:
    """Where each of a program's reads looks: attention [B, n, n], by the read's text."""
    B, n = x.shape
    run = shrdlu._Run(x.astype(float), vocab, watch=True)
    run.ev(p.body, {p.x: shrdlu._Stream(x.astype(float))}, 0)
    seen = np.tril(np.ones((n, n))) if causal else np.ones((n, n))
    rest = {"even": np.broadcast_to(_even(seen), (B, n, n)), "own token": np.broadcast_to(np.eye(n), (B, n, n))}
    out, had = dict(rest), {a.tobytes() for a in rest.values()}
    for name, w in run.looks.items():
        w = _even(w * seen)
        none = w.sum(-1, keepdims=True) == 0
        for other, fill in rest.items() if none.any() else [("", w)]:
            a = np.where(none, fill, w)
            if a.tobytes() not in had:
                had.add(a.tobytes())
                out[f"{name}, else {other}" if none.any() else name] = a
    return out


def _depth(e) -> int:
    """How many reads deep an expression is: 0 for a token's own place and value, 1 for `(x (x i))`."""
    if not isinstance(e, list) or not e:
        return 0
    if isinstance(e[0], str) and e[0] in shrdlu.REDUCTIONS and len(e) > 1:
        _, values, cond = shrdlu.binder(e[1])
        return max(map(_depth, [cond, *e[2:]]), default=0) + (not values)
    inside = max(map(_depth, e), default=0)
    stream = len(e) == 2 and isinstance(e[0], str) and e[0] not in shrdlu.OPS
    return inside + 1 if stream and not isinstance(e[1], str) else inside     # its own token's value needs no read


def _lean(A: np.ndarray, w: np.ndarray, x: np.ndarray, V: int, steps: int = 12) -> np.ndarray:
    """Weights exp(a[token] + b[place]) that bring the read `w` closest to the attention `A` in
    cross-entropy, by Newton's method: [V + n]."""
    B, q, n = A.shape
    on = w > 0
    A = _even(A * on)
    F = np.concatenate([np.eye(V)[x], np.broadcast_to(np.eye(n), (B, n, n))], -1)             # [B, key, V + n]
    t, ridge = np.zeros(V + n), 1e-3 * B * q
    logw = np.log(np.maximum(w, 1e-30))
    for _ in range(steps):
        s = logw + (F @ t)[:, None]
        P = np.exp(s - s.max(-1, keepdims=True)) * on
        P = _even(P)
        g = np.einsum("bqj,bjc->c", P - A, F) + ridge * t
        m = np.einsum("bqj,bjc->bqc", P, F)
        H = np.einsum("bj,bjc,bjd->cd", P.sum(1), F, F, optimize=True) - np.einsum("bqc,bqd->cd", m, m) + ridge * np.eye(V + n)
        d = np.linalg.solve(H, g)
        t = t - d / max(1.0, np.abs(d).max() / 3)
        if np.abs(d).max() < 1e-4:
            break
    return t


def picking(reads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The reads that pick one key for every token."""
    return {r: w for r, w in reads.items() if r != "own token" and np.isin(w, (0.0, 1.0)).all()}


def turns(A: np.ndarray, picks: dict[str, np.ndarray]) -> tuple[str, np.ndarray] | None:
    """The read a head with attention `A` [B, q, n] is most often on duty for: (the read, whether each token has
    it on duty). That is decided once for each place and place the read picks there."""
    best, (_, q, n) = None, A.shape
    for r, w in picks.items():
        at = w[:, -q:].argmax(-1)
        case = at + n * np.arange(q)
        on = np.bincount(case.reshape(-1), np.take_along_axis(A, at[..., None], -1).reshape(-1), n * q) / np.maximum(np.bincount(case.reshape(-1), minlength=n * q), 1)
        duty = on[case] > 0.6
        if best is None or duty.mean() > best[1].mean():
            best = r, duty
    return best


def silence(new: np.ndarray, old: np.ndarray, duty: np.ndarray) -> torch.Tensor:
    """What a head's unit writes when it takes turns: `new` on duty, and off duty one constant for each place,
    the mean of `old` there."""
    mean = np.where(duty, 0.0, old).sum(0) / np.maximum((~duty).sum(0), 1)
    return torch.as_tensor(np.where(duty, new, mean))


def _share(lst: Listing, run: Run, reads: dict[str, np.ndarray], depth: dict[str, int], use: dict, found: dict[str, Look]) -> tuple[dict, dict, dict, dict]:
    """Let heads share looks: (the attention, the OV units' outputs, those with every head silent, what each
    head does). Heads that look evenly keep `use`, and so does a listing's read that picks no single place."""
    x = run.setup[1]
    attend, says, mute, does, now = {}, {}, {}, {}, run
    picks = picking(reads)
    for l in range(lst.n_layers):
        taking = {}
        for h in range(lst.heads):
            attend[l, h], does[l, h] = use[l, h], found[l, h]
            if found[l, h].read == "even" and found[l, h].off < 0.1:
                continue
            took = turns(run.layers[l]["A"][:, h].numpy(), {r: w for r, w in picks.items() if depth[r] <= 2**l})
            if took is None:
                continue
            r, duty = took
            taking[h] = duty
            if duty.any():
                attend[l, h] = torch.as_tensor(reads[r])
            does[l, h] = Look(r if duty.any() else "silent", found[l, h].off, {}, float(duty.mean()))
        now = interpret(lst, x, attend=attend, ablate=says, base=now)
        for h, duty in taking.items():
            for c in range(lst.head_dim):
                name = f"L{l} OV {h}.{c}"
                old = run.units[name].numpy()
                says[name] = silence(now.units[name].numpy(), old, duty)
                mute[name] = silence(old, old, np.zeros_like(duty))
    return attend, says, mute, does


def depths(reads: dict[str, np.ndarray]) -> dict[str, int]:
    """How many reads deep each look goes. A repeat's later rounds need the earlier ones."""
    out = {}
    for r in reads:
        text, _, more = r.partition(", round ")
        out[r] = 0 if r in ("even", "own token") else _depth(read(text.split(", else ")[0])[0]) + int(more.split(",")[0] or 1 if more else 1) - 1
    return out


def swap(lst: Listing, p: Program, x: np.ndarray, *, none: int | None = None, run: Run | None = None) -> Swap:
    """Swap a program's attention into every head of a listing, on the inputs `x` [B, n]. `none` is the
    class that stands for no answer; `run` is an interpreted run of the listing on `x`, if there is one."""
    x = np.asarray(x)
    B = len(x)
    run = interpret(lst, torch.as_tensor(x)) if run is None else run
    y = run.logits.argmax(-1).numpy().reshape(B, -1)
    agree = float((shrdlu.run(p, x, lst.vocab, none=NONE if none is None else none).reshape(B, -1) == y).mean())
    reads = looks(p, x, lst.vocab, lst.causal)
    depth = depths(reads)
    heads = {(l, h): run.layers[l]["A"][:, h].numpy() for l in range(lst.n_layers) for h in range(lst.heads)}
    off = lambda A, w: float(np.abs(A - w[:, -A.shape[1]:]).sum(-1).mean() / 2)
    same = lambda attend: float((interpret(lst, run.setup[1], attend=attend, base=run).logits.argmax(-1).numpy().reshape(B, -1) == y).mean())
    tensor = lambda w: torch.as_tensor(np.array(w), dtype=torch.float64)

    few = slice(0, 300)                                                       # the leaning is fitted on a few inputs

    def fit(names: list[str], lean: bool = True) -> tuple[float, dict, dict[str, Look]]:
        """The best the test does with these reads: (kept, the attention used, what each head was taken to do)."""
        use, found = {}, {}
        for k, A in heads.items():
            name = min((r for r in names if depth[r] <= 2 ** k[0]), key=lambda r: off(A, reads[r]))
            use[k], found[k] = tensor(reads[name]), Look(name, off(A, reads[name]))
        kept = same(use)
        if kept >= BAR or not lst.vocab or not lean:
            return kept, use, found
        use2, found2 = {}, {}
        for k, A in heads.items():                                            # let the reads lean
            best = None
            for name in names:
                if depth[name] > 2 ** k[0]:
                    continue
                w = reads[name]
                t = _lean(A[few], w[few, -A.shape[1]:], x[few], lst.vocab)
                a = _even(w * np.exp(t[x] + t[lst.vocab:] - t[:lst.vocab].max() - t[lst.vocab:].max())[:, None])
                if best is None or off(A, a) < best[0]:
                    best = off(A, a), name, a, t
            o, name, a, t = best
            lead = {f"token {v}": c for v, c in enumerate(np.exp(t[:lst.vocab] - t[:lst.vocab].max()))}
            lead |= {f"place {j}": c for j, c in enumerate(np.exp(t[lst.vocab:] - t[lst.vocab:].max()))}
            use2[k] = tensor(a)
            found2[k] = Look(name, o, {u: float(c) for u, c in lead.items() if c < 0.8} if off(reads[name], a) > 0.05 else {})
        kept2 = same(use2)
        return (kept2, use2, found2) if kept2 > kept else (kept, use, found)

    bare = fit(["even", "own token"])[0]
    kept, _, found = fit(list(reads))
    silent = None
    if kept < BAR and agree == 1:
        attend, says, mute, does = _share(lst, run, reads, depth, *fit(list(reads), lean=False)[1:])
        told = lambda **k: float((interpret(lst, run.setup[1], base=run, **k).logits.argmax(-1).numpy().reshape(B, -1) == y).mean())
        shared = told(attend=attend, ablate=says) if says else 0.0
        if shared > kept:
            silent = told(attend={k: a for k, a in attend.items() if does[k].duty is None}, ablate=mute)
            kept, found = shared, does
    return Swap(kept, bare, agree, {f"L{l} H{h}": v for (l, h), v in found.items()}, silent)
