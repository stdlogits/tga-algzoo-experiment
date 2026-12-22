"""The decompiler: an etaoin listing to a shrdlu program, one layer at a time (docs/compiler.md).

Before layer 0 a token holds its place and its value. In each layer the decompiler looks at every head's
units, which are functions of what the query and the key hold, and names two things from them: where
the head looks, as a relation between something the query holds and something the key holds, and what
it brings from there. Together they make a variable, such as `(x (x i))`. The few variables that
settle what the later layers read are what a token holds next.

Each step is checked by holding the model to the names: the residual after the layer is replaced by
its average over the tokens that hold the same, and the answers have to stay. The answer is then the
shortest expression over the variables left at the end. Inputs only say which states occur and serve
for the checks; the program is never guessed from its answers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

from . import shrdlu
from .asm import EPS, Listing, interpret
from .compile import inputs
from .heads import Heads, describe
from .shrdlu import OPS, Program
from .swap import BAR, Swap, swap
from .terms import CMP, Answers, Term, distinct, has, rename, sub

FEW = 400           # inputs the looks are scored on
ENOUGH = 0.995      # answers a layer's names have to keep if they can, since what one layer loses the next can't find
FIRM = 0.998        # answers a program has to give, since a model can slip on a rare input
LEAST = 0.95        # and has to keep for the layers after it to be read at all
SOME = 800          # inputs the last expression is searched on
FLAT = 0.1          # a head whose attention is this close to even adds up


@dataclass
class Look:
    """Where a head looks: keys `_j` for which `cond` holds (every key, if None)."""

    cond: object
    share: float                      # how much of the way the attention departs from even it gives, 0 to 1
    kind: str = "the"                 # "the", "last", "first", or "all" for a head that adds up
    at: object = None                 # the place itself, when the condition is (= _j at)
    own: bool = False                 # whether a token always matches itself

    @property
    def text(self) -> str:
        return "every key" if self.cond is None else shrdlu.show(rename(["count", "_j", self.cond])[2])


@dataclass
class Layer:
    """What a token holds after a layer, and how well that settles the rest."""

    held: list[Term]
    looks: dict[str, list[Look]]      # by head, the best first
    settled: float                    # the share of what later units read that `held` settles, on new inputs
    kept: float                       # the share of answers kept when the residual is held to `held`
    states: int = 0                   # how many different states occur
    wrong: float = 0.0                # the most kept with wrong names for them
    others: list[list[Term]] = field(default_factory=list)      # other variables that would do as well
    tested: float = 1.0               # the share of inputs `kept` is judged on: those with no state of their own


@dataclass
class Reading:
    """What `decompile` found."""

    program: Program | None
    layers: list[Layer] = field(default_factory=list)
    swap: Swap | None = None
    heads: Heads | None = None        # what each head does, when they don't all look where the program does
    alone: float | None = None        # with a hole: the share of answers the named part gives by itself

    @property
    def right(self) -> bool:
        """Whether the program has no holes. One is only printed whole when it gives the answers, 99.8% of them
        or more, since a model can slip on a rare input."""
        return self.program is not None and not shrdlu.holes(self.program.body)

    @property
    def explains(self) -> bool:
        """The program is right, a token holds what it says after every layer, and each head looks where the
        program does or has a short description of its own."""
        return self.right and (self.swap.holds or self.heads is not None and self.heads.holds) and all(l.kept >= BAR and l.tested for l in self.layers)

    def report(self) -> str:
        """What was read, layer by layer, as comments, and then the program."""
        out, p = [], self.program
        for l, layer in enumerate(self.layers):
            missed = "" if layer.kept >= BAR else " at best"
            out.append(f"; after layer {l} a token holds{missed} {', '.join(shrdlu.show(rename(t.expr)) for t in layer.held) or 'nothing'}")
            out.append(f";   {layer.kept:.1%} of the answers stay ({layer.wrong:.1%} with wrong names), {layer.states} states"
                       + ("" if layer.tested == 1 else f", {1 - layer.tested:.0%} of inputs with one of their own" if layer.tested else ", each seen only once, so this says nothing"))
            for h, ls in layer.looks.items():
                out.append(f";   {h} looks where {ls[0].text}" + (f", {ls[0].kind}" if ls[0].kind not in ("the", "all") else "") + f" ({ls[0].share:.2f})")
        if self.swap:
            s = self.swap
            if s.agree < 1:
                out.append(f"; the program gives {s.agree:.2%} of the listing's answers")
            out.append(f"; with each head looking where the program does, {s.kept:.1%} of the answers stay "
                       + (f"({s.silent:.1%} with every head silent)" if s.silent is not None else f"({s.bare:.1%} with even looks alone)"))
        if w := self.heads:
            controls = [f"{c:.1%} with {name}" for c, name in ((w.wrong, "wrong names"), (w.silent, "every head silent")) if c is not None]
            how = f"{w.kept:.1%} stay" + (f" ({', '.join(controls)})" if controls else "")
            out.append(f"; with each head as below, {how}" if w.holds else f"; no short description is found for every head: at best {how}")
            out += [f";   {h} {does.text}" for h, does in w.does.items() if w.holds]
        if not self.right:
            out.append(f"; not read: {', '.join(shrdlu.holes(p))}. " + (
                "Every layer is named, but no short program over what the token holds gives the answers" if self.alone is None
                else f"What is named gives {self.alone:.1%} of the answers by itself"))
        return "\n".join([*out, shrdlu.show(["define", [p.name, p.x], p.body])]) + "\n"


# --- states --------------------------------------------------------------------------------------


def _code(t: Term, like: np.ndarray) -> np.ndarray:
    """A number for each value of a term, [B, q]."""
    d = t.data[:, -like.shape[1]:]
    if d.ndim == 2:
        return np.unique(np.round(d, 6), return_inverse=True)[1].reshape(like.shape)
    c = np.zeros(like.shape, dtype=np.int64)
    for u in np.moveaxis(d, -1, 0):
        c = _join(c, np.unique(np.round(u, 6), return_inverse=True)[1].reshape(like.shape))
    return c


def _join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A number for each pair of two states."""
    m = int(b.max()) + 1
    c = a * m + b
    top = (int(a.max()) + 1) * m
    if top < 4 * c.size:                                                      # few enough to count without sorting
        there = np.zeros(top, dtype=np.int64)
        there[c.reshape(-1)] = 1
        return (np.cumsum(there) - 1)[c]
    return np.unique(c, return_inverse=True)[1].reshape(a.shape)


def codes(terms: list[Term], like: np.ndarray) -> np.ndarray:
    """A number for each combination of the terms' values: the state of every token, [B, q]."""
    c = np.zeros(like.shape, dtype=np.int64)
    for t in terms:
        c = _join(c, _code(t, like))
    return c


def average(c: np.ndarray, z: torch.Tensor) -> torch.Tensor:
    """`z` [B, q, d] with every token's row replaced by the average over its state."""
    g, flat = torch.as_tensor(c.reshape(-1)), z.reshape(-1, z.shape[-1])
    s = torch.zeros(int(g.max()) + 1, z.shape[-1], dtype=z.dtype).index_add_(0, g, flat)
    return (s / torch.bincount(g)[:, None])[g].reshape(z.shape)


def _others(g: np.ndarray, z: torch.Tensor, back: torch.Tensor, off) -> torch.Tensor:
    """For each row of `z` [N, d], the average over the other rows of its group, with `back` counted as one more
    if that is closer over all by `off`, and in place of it where there are none."""
    s = torch.zeros(int(g.max()) + 1, z.shape[-1], dtype=z.dtype).index_add_(0, (g := torch.as_tensor(g)), z)
    n, rest = torch.bincount(g)[g][:, None], s[g] - z
    plain, mixed = torch.where(n > 1, rest / (n - 1).clamp_min(1), back), (rest + back) / n
    return min((mixed, plain), key=off)


def _added(g: np.ndarray, X: np.ndarray, z: torch.Tensor) -> torch.Tensor:
    """For each row of `z` [N, d], what the others of its group say by least squares on the features `X` [N, f]."""
    out, X = torch.zeros_like(z), torch.as_tensor(X)
    for rows in np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1]):
        a = torch.cat([X[rows], torch.ones(len(rows), 1, dtype=z.dtype)], 1)
        a = a[:, a.abs().amax(0) > 0]
        fit = torch.linalg.solve(a.T @ a + 1e-2 * torch.eye(a.shape[1], dtype=z.dtype), a.T)
        own = (a * fit.T).sum(1, keepdim=True).clamp(max=0.99)                # how much of a row's guess is the row itself
        out[rows] = z[rows] - (z[rows] - a @ (fit @ z[rows])) / (1 - own)
    return out


def guess(terms: list[Term], z: torch.Tensor, see: torch.Tensor) -> torch.Tensor:
    """`z` [B, q, d] with every token's row replaced by what the other tokens say of it, given the terms. That is
    the average over those in the same state, and where there are few, more of what they say with less: for
    tokens of the same place and value, one amount for each value of each term, added up. A list of counts
    has one for each count of each value, or one for each value, times its count. `see` [d, r] is what the
    later units read of a residual, and the closest of these guesses is the one that is closest there."""
    like, flat = np.zeros(z.shape[:2]), z.reshape(-1, z.shape[-1])
    own = [t for t in terms if t.expr in ("i", ["x", "i"])]
    rest = [t.data[:, -like.shape[1]:].reshape(len(flat), -1) for t in terms if not any(t is u for u in own)]
    g = codes(own, like).reshape(-1)
    off = lambda new: float((((new - flat) @ see) ** 2).sum())
    back = _others(g, flat, flat.mean(0).expand_as(flat), off)
    levels = [(d[:, k], np.unique(d[:, k])) for d in rest for k in range(d.shape[1])]
    kinds = [[d - d.mean(0) for d in rest if d.shape[1] > 1], [(d[:, None] == u[None, 1:]) * 1.0 for d, u in levels if 1 < len(u) <= 24]]
    for X in kinds:
        if X:
            back = min((back, _added(g, np.concatenate(X, 1), flat)), key=off)
    return _others(codes(terms, like).reshape(-1), flat, back, off).reshape(z.shape)


def settles(c: np.ndarray, z: torch.Tensor) -> float:
    """How much of `z` the state settles, on inputs whose states' averages come from the other half. States
    the other half never shows count against it once they are over a third."""
    h, m = len(z) // 2, int(c.max()) + 1
    g = torch.as_tensor(c)
    a, b, ga, gb = z[:h].reshape(-1, z.shape[-1]), z[h:].reshape(-1, z.shape[-1]), g[:h].reshape(-1), g[h:].reshape(-1)
    n = torch.bincount(ga, minlength=m)
    s = torch.zeros(m, z.shape[-1], dtype=z.dtype).index_add_(0, ga, a) / n.clamp_min(1)[:, None]
    on = (n > 0)[gb]
    if float(((b - a.mean(0)) ** 2).sum()) < 1e-12:
        return 1.0
    lost = max(0.0, 1 - float(on.double().mean()) - 0.33)
    return float(1 - ((b - s[gb])[on] ** 2).sum() / ((b - a.mean(0))[on] ** 2).sum().clamp_min(1e-12)) - lost


# --- keeping tables out --------------------------------------------------------------------------


def _fitted(e) -> int:
    """How many numbers in an expression were picked to fit. Offsets by one are not; they are ints here."""
    return sum(map(_fitted, e)) if isinstance(e, list) else isinstance(e, float)


def _shorter_than_table(e, leaves: list[Term], like: np.ndarray) -> bool:
    """Whether an expression over `leaves` costs at most half of the `cond` that lists its value for each of
    their states (about 10 for each state after the first). Up to three states nothing is much shorter."""
    names = [t.expr for t in leaves]
    bare = lambda u: "a" if u in names else [bare(w) for w in u] if isinstance(u, list) else u
    states = int(codes(leaves, like).max()) + 1
    return states <= 3 or shrdlu.size(bare(e)) <= 5 * (states - 1)


# --- one layer at a time -------------------------------------------------------------------------


class _Layers:
    def __init__(self, lst: Listing, x: np.ndarray, none: int | None) -> None:
        self.lst, self.x, self.none = lst, x, none
        self.B, self.n = x.shape
        self.V = lst.vocab
        self.t = torch.as_tensor(x)
        self.run = interpret(lst, self.t)
        self.y = self.run.logits.argmax(-1).numpy().reshape(self.B, -1)
        self.fresh = itertools.count()
        self.holds: dict = {}
        self.memo: dict[str, np.ndarray] = {}
        self.seen = np.tril(np.ones((self.n, self.n), bool)) if lst.causal else np.ones((self.n, self.n), bool)

    def term(self, e) -> Term | None:
        """An expression in the position "i" (and the value "v"), worked out by shrdlu itself."""
        key = shrdlu.show(rename(e))
        if key not in self.memo:
            self.memo[key] = self.work_out(e, {"x": self.x})
        d = self.memo[key]
        return Term(e, d, frozenset([key])) if np.isfinite(d).all() else None

    def work_out(self, e, streams: dict[str, np.ndarray]) -> np.ndarray:
        r = shrdlu._Run(self.x.astype(float), self.V)
        env, shape, k = r.bind("i", False, {s: shrdlu._Stream(d.astype(float)) for s, d in streams.items()}, 0), (self.B, self.n), 1
        if has(e, "v"):
            env, shape, k = r.bind("v", True, env, 1), (self.B, self.n, self.V), 2
        with np.errstate(all="ignore"):
            return np.array(np.broadcast_to(r.at(r.ev(e, env, k), k), shape), dtype=float)

    def wrong(self, t: Term, rng: np.random.Generator) -> Term:
        """A term with a wrong name: the same expression, but the token's own place and value go through a
        shuffle that moves all of them, so (x (x i)) becomes (x p(x i)). One that says nothing of the
        token itself is dealt to other inputs."""
        if not has(t.expr, "i"):
            return Term(t.expr, t.data[rng.permutation(self.B)])

        def moved(m: int) -> np.ndarray:
            p = rng.permutation(m)
            return np.roll(p, 1)[np.argsort(p)]                               # one cycle through all of them

        def walk(u):
            if u == "i" or u == ["x", "i"]:
                return ["own-i" if u == "i" else "own-x", "i"]
            return [walk(w) for w in u] if isinstance(u, list) else u

        d = self.work_out(walk(t.expr), {"x": self.x, "own-x": moved(self.V)[self.x], "own-i": np.broadcast_to(moved(self.n), self.x.shape)})
        return Term(t.expr, np.nan_to_num(d, nan=-1.0, posinf=-1.0, neginf=-1.0))

    def key(self, e):
        """What the query holds as `e`, held by the key `_j` instead. Binders inside `e` get new names."""
        names = set()

        def walk(u):
            if isinstance(u, list):
                for w in u:
                    walk(w)
            elif isinstance(u, str) and u.startswith("_"):
                names.add(u)

        walk(e)
        for old in names:
            e = sub(e, old, f"_{next(self.fresh)}")
        return sub(e, "i", "_j")

    # ---- naming the two sides
    def sides(self, held: list[Term], z: np.ndarray, most: int = 3) -> list[Term]:
        """The fewest held variables that together settle one side of a head's units, `z` [B, q, channels].
        They are tried together, since a sum such as (i + x_0) % n shows in neither part alone."""
        z = torch.as_tensor(z)
        if float(((z - z.mean((0, 1))) ** 2).mean()) <= 1e-9 * float((z**2).mean()):
            return []
        flat, best = [t for t in held if t.data.ndim == 2][:6], ([], 0.0)
        for m in range(1, most + 1):
            r, _, got = max(((settles(codes(list(ts), z[..., 0]), z), -k, list(ts)) for k, ts in enumerate(itertools.combinations(flat, m))),
                            key=lambda u: u[:2], default=(0.0, 0, []))
            if r > best[1] + 0.003:
                best = got, r
            if best[1] > 0.998:
                break
        return best[0]

    def things(self, side: list[Term]) -> list[Term]:
        """What a token can compare with: what it holds, a little arithmetic on it, and constants."""
        n, out = self.n, [Term(float(c), np.full(self.x.shape, float(c))) for c in range(max(self.n, self.V))]
        for t in side:
            out += [t, Term(["-", t.expr, 1], t.data - 1), Term(["+", t.expr, 1], t.data + 1), Term(["-", "n", 1, t.expr], n - 1 - t.data)]
        for a, b in itertools.permutations(side, 2):
            out += [Term(["-", a.expr, b.expr], a.data - b.data), Term(["%", ["-", a.expr, b.expr], "n"], (a.data - b.data) % n)]
            if a.size <= b.size:
                out += [Term(["+", a.expr, b.expr], a.data + b.data), Term(["%", ["+", a.expr, b.expr], "n"], (a.data + b.data) % n)]
        return distinct(out)

    def relations(self, asks: list[Term], keys: list[Term], Tq: int, score) -> list[tuple]:
        """Conditions on a query and a key, as (condition, the matches [B, q, n]): one comparison, or two on
        different things of the key. `score` rates the matches, and the pairs are made from the best."""
        seen, out = self.seen[-Tq:], []
        for key in keys:
            kd, ke = key.data[:FEW, None, :], self.key(key.expr)
            own = [Term(self.key(a.expr), a.data) for a in self.things([k for k in keys if k is not key])] if len(keys) > 1 else []
            own += [Term(["-", ["*", 2, a.expr], 1], 2 * a.data - 1) for a in own if has(a.expr, "_j")]
            for ask, inside in [(a, False) for a in asks] + [(a, True) for a in own if has(a.expr, "_j")]:
                d = ask.data[:FEW, None, :] if inside else ask.data[:FEW, -Tq:, None]
                for op in CMP:
                    m = np.broadcast_to(OPS[op](kd, d), (len(kd), Tq, self.n)) & seen
                    if m.any(-1).mean() >= 0.3 and (m.sum(-1) == seen.sum(-1)).mean() <= 0.9:
                        out.append((score(m) - 0.004 * ask.size, [op, ke, ask.expr], shrdlu.show(ke), m))
        out.sort(key=lambda s: -s[0])
        by = [[s for s in out if s[2] == k][:6] for k in dict.fromkeys(s[2] for s in out)][:3]
        both = [(["&", a[1], b[1]], a[3] & b[3]) for one, two in itertools.combinations(by, 2) for a in one for b in two
                if _fitted(a[1]) + _fitted(b[1]) < 2]
        return [(c, m) for _, c, _, m in out[:40]], [(c, m) for c, m in both if m.any(-1).mean() >= 0.3]

    # ---- where a head looks
    def looks(self, asks: list[Term], keys: list[Term], A: np.ndarray) -> list[Look]:
        """Relations between the query and the key, by how much of the way `A` [B, q, n] departs from an even
        look they give. A head that only half looks somewhere, or only for some queries, still shows where."""
        A, Tq = A[:FEW], A.shape[1]
        seen, idx = self.seen[-Tq:], np.arange(self.n)
        even = seen / seen.sum(-1, keepdims=True)
        level = Look(["<=", "_j", "i"] if self.lst.causal else None, float(1 - np.abs(A - even).sum(-1).mean() / 2), "all")
        if level.share > 1 - FLAT or not keys:
            return [level]
        D = A - even
        total = float((D**2).sum())

        def fit(u):
            u = np.where(u.any(-1, keepdims=True), u - even, 0.0)
            c = float((u * D).sum())
            return c * c / total / max(float((u**2).sum()), 1e-12) if c > 0 else 0.0

        level_out = lambda m: m / np.maximum(m.sum(-1, keepdims=True), 1)
        one, two = self.relations(asks, keys, Tq, lambda m: fit(level_out(m)))
        found = []
        for cond, m in one + two:
            kinds = {"the" if "=" in (cond[0], *(c[0] for c in cond[1:] if isinstance(c, list))) else "all": level_out(m)}
            if (m.sum(-1) > 1)[m.any(-1)].mean() > 0.1:
                kinds["last"] = (idx == (m * (idx + 1)).argmax(-1)[..., None]) & m
                kinds["first"] = (idx == np.where(m, idx, self.n).argmin(-1)[..., None]) & m
            for kind, u in kinds.items():
                share = fit(u.astype(float))
                at = cond[2] if cond[0] == "=" and cond[1] == "_j" and not has(cond[2], "_j") else None
                own = bool(m[:, np.arange(Tq), np.arange(self.n - Tq, self.n)].all())
                found.append((share - 0.006 * shrdlu.size(cond) - 0.001 * (kind in ("last", "first")), cond[0] == "&", Look(cond, share, kind, at, own)))
        found.sort(key=lambda f: -f[0])
        found = [f for f in found if f[2].share > 0.1]
        picked = [f for f in found if not f[1]][:5] + [f for f in found if f[1]][:3]
        return [*(f[2] for f in sorted(picked, key=lambda f: -f[0])), level]

    def counts(self, asks: list[Term], keys: list[Term], M: np.ndarray) -> list[tuple[float, object]]:
        """For a head that adds up: conditions whose matches are what each key contributes, `M` [B, q, n],
        by how much of it they settle once each query's own average is taken out."""
        seen = self.seen[-M.shape[1]:]
        mean = lambda a: (a * seen).sum(-1, keepdims=True) / seen.sum(-1, keepdims=True)
        M = (M - mean(M)) * seen
        total = (M**2).sum()
        if total < 1e-12 or not keys:
            return []

        def r2(m):
            c = (m - mean(m)) * seen
            return float((c * M).sum() ** 2 / max((c**2).sum(), 1e-9) / total)

        one, two = self.relations(asks, keys, M.shape[1], r2)
        found = sorted(((r2(m) - 0.004 * shrdlu.size(c), c) for c, m in one + two), key=lambda f: -f[0])
        return [f for f in found[:6] if f[0] > 0.2]

    # ---- what it brings
    def spots(self, held: list[Term], v: np.ndarray) -> list[tuple[Term, int]]:
        """Places that alone say something of a held variable: at every other place the value units are still."""
        loud = v.std(0).sum(-1)                                               # over inputs, by place
        p = int(loud.argmax())
        if np.delete(loud, p).max(initial=0) > 0.1 * loud[p]:
            return []
        return [(t, p) for t in held[1:] if t.data.ndim == 2]

    def binder(self, cond):
        """`_j`, or `(_j cond)`, with the causal mask said out loud."""
        if self.lst.causal and cond is not None and not any(has(cond, "i") and c == ["<=", "_j", "i"] for c in (cond, *cond[1:])):
            cond = ["&", ["<=", "_j", "i"], *(cond[1:] if cond[0] == "&" else [cond])]
        return "_j" if cond is None else ["_j", cond]

    def brings(self, look: Look, held: list[Term], read: list[Term]) -> list:
        """The variables a look can make of what its value units read at the keys."""
        on = self.binder(look.cond)
        out = [] if look.cond is None or look.at is not None else [["count", *on]]
        for u in read:
            at = self.key(u.expr)
            if look.at is not None:
                out.append(sub(u.expr, "i", look.at) if u.expr != "i" else look.at)
                continue
            if not has(at, "_j"):                                            # the same at every key, so nothing to bring
                continue
            if look.kind in ("last", "first", "the") and u.data.ndim == 2:
                out += [[k, on, at, "none"] for k in ("last", "first") if look.kind in (k, "the")]
                if look.own:                                                  # a token's own match says nothing: the one before it, or after
                    out += [["last", ["_j", ["&", ["<", "_j", "i"], look.cond]], at, "none"]]
                    out += [] if self.lst.causal else [["first", ["_j", ["&", [">", "_j", "i"], look.cond]], at, "none"]]
            if look.kind in ("last", "first"):
                continue
            if look.kind == "the" and u.data.ndim == 2:
                out.append(["the", on, at])
            if look.cond and look.cond[0] == "=" and not has(look.cond[2], "i"):   # the nearest to one end: the largest, or the smallest
                out += [["maximum", on[0], at], ["minimum", on[0], at]]
            out.append(["sum", on, at])
            levels = np.unique(u.data)
            if len(levels) <= 10 and u.expr != "i" and u.data.ndim == 2:
                out += [["count", on, ["=", at, float(c)]] for c in levels]
                if self.V and levels.min() >= 0 and levels.max() < self.V:
                    out.append(["count", on, ["=", at, "v"]])
        return out

    # ---- a layer
    def layer(self, l: int, held: list[Term]) -> Layer:
        lst, last = self.lst, l == self.lst.n_layers - 1
        site, after = f"L{l} attn", "output" if last else f"L{l + 1} attn"
        run = interpret(lst, self.t, hold=self.holds, base=self.run)
        r = run.resid[site]
        r = self.holds[site](r) if site in self.holds else r
        nr = r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
        later = [lst.qk[l + 1:].reshape(-1, lst.d), lst.ov[l + 1:, :, :, :2].reshape(-1, lst.d), lst.mlp[l + 1:, :, :2].reshape(-1, lst.d),
                 lst.reads - lst.reads.mean(0)]                               # what all classes share changes no answer
        reads = np.concatenate([a for a in later if a.size])
        _, s, W = np.linalg.svd(reads, full_matrices=False)
        see = self.see = T((W * s[:, None]).T)                                # the residual as later units see it
        looks, pool = {}, []
        q, k, A = (run.layers[l][u].numpy() for u in "qkA")
        Tq = q.shape[1]
        crop = [Term(t.expr, t.data[:, -Tq:]) for t in held if t.data.ndim == 2]
        whole = lambda side: [t for s in side for t in held if t.expr is s.expr]
        lists = [t for t in held if t.data.ndim == 3]
        for h in range(lst.heads):
            write = T(lst.ov[l, h, :, 2]) @ see                                # each unit's write, as later units see it
            size = write.norm(dim=-1)
            v = (nr @ T(lst.ov[l, h, :, 1]).T).numpy()
            g = torch.sigmoid(nr[:, -Tq:] @ T(lst.ov[l, h, :, 0]).T).numpy()
            kq, kk = k[:, :, h].reshape(-1, lst.head_dim).std(0), np.sqrt((q[:, :, h] ** 2).mean((0, 1)))   # a term without a key is lost in the softmax
            asks, keys = self.things(whole(self.sides(crop, q[:, :, h] * kq))), self.sides(held, k[:, :, h] * kk)
            found = self.looks(asks, keys, A[:, h])
            loud = (size.numpy() * np.sqrt((g**2).mean((0, 1))))
            read = self.sides(held, v * loud)
            made = [e for look in found for e in self.brings(look, held, read + lists)]
            made += [sub(t.expr, "i", float(p)) for t, p in self.spots(held, v * loud)]
            if found[0].kind == "all" or found[-1].share > 0.6:               # a head that adds up says its condition in its gates and values
                M = np.einsum("bic,bjc,bij->bijc", g[:FEW], v[:FEW] - np.median(v, (0, 1)), A[:FEW, h])
                X = torch.as_tensor(M.reshape(-1, lst.head_dim)) @ write
                _, _, top = torch.linalg.svd(X.T @ X)
                M = (X @ top[0]).reshape(M.shape[:3]).numpy()
                gates = self.things(whole(self.sides(crop, g * size.numpy() * v.std((0, 1)))))
                for r, cond in self.counts(gates, read, M):
                    on = self.binder(cond)
                    made += [["count", on[0], on[1]], ["any", on[0], on[1]]]
                    found.append(Look(cond, r, "counts"))
                W = np.abs(M) + 1e-12
                weigh = self.looks(gates, read, W / W.sum(-1, keepdims=True))
                made += [e for look in weigh[:3] if look.kind in ("last", "first") for e in self.brings(look, held, read)]
                found += [Look(w.cond, w.share, w.kind + " by weight") for w in weigh[:1] if w.kind in ("last", "first")]
            looks[f"L{l} H{h}"] = found
            pool += [t for t in map(self.term, made) if t is not None]
        pool = distinct(pool)
        z = run.resid[after]
        z = z / torch.sqrt(z.pow(2).mean(-1, keepdim=True) + EPS) @ see
        like = np.zeros((self.B, z.shape[1]))
        found = self.choose(held, pool, z, like, after)
        held, r2, _ = found[0]
        c, (kept, tested) = codes(held, like), self.stays(held, after, like)
        own = lambda t: t.expr in ("i", ["x", "i"])
        wrong = max(self.stays([t if own(t) else self.wrong(t, np.random.default_rng(d)) for t in held], after, like)[0] for d in range(3))
        self.holds = {**self.holds, after: lambda r, c=c: average(c, r)}
        return Layer(held, looks, r2, kept, int(c.max()) + 1, wrong, [f[0] for f in found[1:]], tested)

    def kept(self, holds: dict) -> float:
        return float((interpret(self.lst, self.t, hold=holds, base=self.run).logits.argmax(-1).numpy().reshape(self.B, -1) == self.y).mean())

    def stays(self, ts: list[Term], after: str, like: np.ndarray) -> tuple[float, float]:
        """The state test: (the share of answers kept when each token's residual is what the other tokens say
        of its state, the share of inputs this is judged on). Inputs with a state that comes up only once are
        set aside, and count against it once they are over a third."""
        c = codes(ts, like)
        there = np.ones(self.B, bool) if any(t.data.ndim == 3 for t in ts) else (np.bincount(c.reshape(-1))[c] > 1).all(1)
        if not there.any():
            return self.kept({**self.holds, after: lambda r: average(c, r)}) if len(ts) <= 3 else 0.0, 0.0
        same = interpret(self.lst, self.t, hold={**self.holds, after: lambda r: guess(ts, r, self.see)}, base=self.run).logits.argmax(-1).numpy().reshape(self.B, -1) == self.y
        return max(0.0, float(same[there].mean()) - max(0.0, 0.67 - float(there.mean()))), float(there.mean())

    def choose(self, held: list[Term], pool: list[Term], z: torch.Tensor, like: np.ndarray, after: str):
        """The fewest variables, old and new, that settle what the later units read, `z` [B, q, reads]."""
        pool = distinct([*held, *pool])

        tests: dict[frozenset, float] = {}

        def test(ts: list[Term]) -> float:
            k = frozenset(id(t) for t in ts)
            if k not in tests:
                tests[k] = self.stays(ts, after, like)[0]
            return tests[k]

        base = codes([t for t in pool if t.expr in ("i", ["x", "i"])], like) if any(t.expr == "i" for t in held) and after != "output" else np.zeros(like.shape, int)
        z = z - average(base, z)
        if float((z**2).mean()) < 1e-10:
            z = z * 0
        own = [t for t in pool if t.expr in ("i", ["x", "i"])]
        each = {id(t): _code(t, like) for t in pool}

        def state(ts: list[Term]) -> np.ndarray:
            c = np.zeros(like.shape, dtype=np.int64)
            for t in ts:
                c = _join(c, each[id(t)] if id(t) in each else _code(t, like))
            return c

        simple = lambda ts: sum(t.size for t in ts) + np.log2(state(ts).max() + 1)
        price = lambda ts: simple(ts) + 1000 * (1 - test(ts))                 # one answer in a thousand is worth one symbol
        cost = {id(t): simple([t]) for t in pool}

        def grow(start: list[Term], slack: float) -> tuple[float, list[Term], float]:
            """Add what settles the most, and among nearly equal ones the simplest."""
            got, r2 = start, settles(state(start), z)
            for _ in range(5):
                if r2 > 0.9995 or r2 > 0.9 and test(got) >= ENOUGH:
                    break
                c = state(got)
                tried = [(settles(_join(c, each[id(t)]), z), cost[id(t)], t) for t in pool]
                top = max((r for r, _, _ in tried), default=0.0)
                if top < r2 + 0.001:
                    break
                r2, _, t = min((u for u in tried if u[0] >= top - slack * (top - r2) - 1e-9), key=lambda u: u[1])
                got = [*got, t]
            return test(got), got, r2

        starts = [list(held), own] if after != "output" else [[], own]
        options = [grow(s, slack) for s in starts for slack in (0.3, 0.1, 0.01, 0.0)]
        if after == "output":                                                 # one variable may be the answer
            options += [(test([t]), [t], settles(state([t]), z)) for t in pool]
        if max(o[0] for o in options) < ENOUGH:                                  # try other first picks
            first = sorted(pool, key=lambda t: -settles(state([*own, t]), z))[:10]
            options += [grow([*(held if after != "output" else own), t], 0.01) for t in first]
        best = max(o[0] for o in options)
        out, had = [], set()
        for _, got, r2 in sorted((o for o in options if o[0] >= min(best, ENOUGH)), key=lambda o: price(o[1])):
            for t in sorted(got, key=lambda t: -t.size):                      # keep only what is read
                rest = [u for u in got if u is not t]
                if (after == "output" or t.expr not in ("i", ["x", "i"])) and test(rest) >= min(best, ENOUGH) and settles(state(rest), z) > min(r2 - 0.003, 0.9):
                    got, r2 = rest, settles(state(rest), z)
            names = frozenset(shrdlu.show(rename(t.expr)) for t in got)
            if names not in had:
                had.add(names)
                out.append((got, r2, test(got)))
            if len(out) == (6 if after == "output" else 1):
                break
        return out


def _inputs(n: int, vocab: int, most: int = 4000) -> np.ndarray:
    """Every input if there are few, or some in groups of four shufflings, so that a state that counts values comes up again."""
    rng = np.random.default_rng(0)
    x = rng.permutation(inputs(n, vocab))
    if len(x) > most:
        x = np.concatenate([rng.permuted(x[:most // 4], axis=1) for _ in range(4)])
    return rng.permutation(x)


def _equals(t: Term, V: int) -> list[Term]:
    """Other ways to say what a term says: a list of counts can also run up the values."""
    e = t.expr
    if t.data.ndim < 3 or not (isinstance(e[2], list) and e[2][0] == "=" and e[2][2] == "v"):
        return [t]
    up = np.cumsum(t.data, -1)
    return [t, Term([e[0], e[1], ["<=", e[2][1], "v"]], up, t.uses), Term([e[0], e[1], ["<", e[2][1], "v"]], up - t.data, t.uses)]


def decompile(lst: Listing, x: np.ndarray | None = None, *, none: int | None = None, name: str = "f") -> Reading:
    """Read a listing's program out of its weights, layer by layer, for discrete inputs. `x` [B, n] are the
    inputs that say which states occur, by default 4000 of them."""
    if lst.vocab is None:
        raise ValueError("the decompiler needs discrete inputs")
    if x is None:
        x = _inputs(lst.n, lst.vocab)
    r = _Layers(lst, np.asarray(x), none)
    held, out = [r.term("i"), r.term(["x", "i"])], Reading(None)
    had = [held]                                                              # what a token holds before each layer, and at the end
    for l in range(lst.n_layers):
        out.layers.append(r.layer(l, had[-1]))
        if out.layers[-1].kept < LEAST:
            break
        had.append(out.layers[-1].held)
    else:
        rng = np.random.default_rng(2)
        new = rng.integers(0, lst.vocab, (2000, lst.n))                        # a program has to hold on inputs it wasn't found on
        fresh = interpret(lst, torch.as_tensor(new)).logits.argmax(-1).numpy().reshape(len(new), -1)
        before, done = [t for h in had[-2::-1] for t in h], set()
        for held in [out.layers[-1].held, *out.layers[-1].others]:
            some = lambda t: Term(t.expr, t.data[:SOME], t.uses)
            terms = [some(u) for t in distinct([*held, *before]) for u in _equals(t, lst.vocab)]
            known = [some(r.term(e)) for e in ("i", ["x", "i"])]
            for t in Answers(terms, known, r.y[:SOME].astype(float), lst.vocab, lst.n, none, lst.readout == "last").search(4):
                if not _shorter_than_table(t.expr, [u for u in [*known, *terms] if u.uses <= t.uses], r.y[:SOME]):
                    continue
                body = rename(t.expr)
                p = Program(name, "x", ["each", "i", body] if lst.readout == "all" else body)
                if shrdlu.show(p.body) in done:
                    continue
                done.add(shrdlu.show(p.body))
                gives = lambda x, y: float((shrdlu.run(p, x, lst.vocab, none=shrdlu.NONE if none is None else none).reshape(y.shape) == y).mean())  # noqa: B023
                if min(gives(r.x, r.y), gives(new, fresh)) < FIRM:
                    continue
                w = swap(lst, p, r.x, none=none, run=r.run)
                better = out.swap is None or w.kept > out.swap.kept + 0.002
                if better or w.kept > out.swap.kept - 0.002 and shrdlu.size(p.body) < shrdlu.size(out.program.body):
                    out.program, out.swap = p, w
                if w.holds:
                    return out
        if out.program is not None:
            out.heads = describe(lst, out.program, r.x, r.run, had, r)
            return out
    poor = next((l for l, layer in enumerate(out.layers) if layer.kept < BAR), None)
    if poor is not None:                                                      # what was held before is all that has a name
        site = "output" if poor == lst.n_layers - 1 else f"L{poor + 1} attn"
        c = codes(had[poor], np.zeros((r.B, r.y.shape[1]) if site == "output" else r.x.shape))
        out.layers, had = out.layers[:poor + 1], had[:poor + 1]
        out.alone = r.kept({**{s: h for s, h in r.holds.items() if s in [f"L{l} attn" for l in range(poor + 1)]}, site: lambda z: average(c, z)})
    out.program = _hole(out, had[-1], name, lst)
    return out


def _hole(out: Reading, held: list[Term], name: str, lst: Listing) -> Program:
    """The program as far as it was read: a line for each variable a token holds before the first layer that
    couldn't be named, and a hole for that layer's heads, or for the readout if every layer was named."""
    layer = out.layers[-1]
    lost = [h.split() for h, ls in layer.looks.items() if ls[0].share < 0.5] or [h.split() for h in layer.looks]
    hole = ["?", "readout"] if layer.kept >= BAR else ["?", *lost[0], *(h for _, h in lost[1:])]
    lines = []
    for t in held:
        if shrdlu.size(t.expr) > 3:                                           # more than the token's own place and value
            e = rename(t.expr)
            e = ["each", ["v", "values"], e] if has(e, "v") else e
            lines.append([f"held-{len(lines) + 1}", ["each", "i", e] if has(e, "i") else e])
    body = ["each", "i", hole] if lst.readout == "all" else hole
    return Program(name, "x", ["let*", lines, body] if lines else body)
