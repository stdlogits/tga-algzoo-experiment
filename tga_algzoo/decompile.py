"""Decompile a TGA model into a program, layer by layer, with no hypothesis about its task.

The decompiler assumes only the architecture. It reads the model once (every input of a small
discrete task, else a sample) and keeps a pool of per-token *variables*, starting with the token
(or, for continuous inputs, its rank) and its position. Each sublayer is read as a function of them:

- A head's logits are fit as a table `T(qa(i), kb(k))` over a few query-side and key-side
  variables, plus a per-query offset that softmax ignores. Quantized into levels, the table says
  which keys each query attends to: those at the highest level present (hard attention). When the
  top level is a function of the pair's values it is printed as a predicate (atoms such as
  `a == b + c` or `a < 3`, joined by `and`/`or`); otherwise the head takes the keys that maximize a
  score. The head's values are fit as functions of key-side variables. When the top level holds
  one key the head is a pointer and gathers them; when it holds several, it yields its width,
  counts of keys whose value equals or is below a query-side variable, means and counts of each
  value. Only what the head's output units carry stays in the pool.
- An MLP's output is fit as a function of a few variables and becomes a class variable, one value
  per distinct output.
- The readout's logits become a function of a few variables.

Continuous inputs are also kept as values, in a separate pool of numerical variables that are
never grouped into classes: a head whose values carry one gathers it through its pointer or
averages it over its selection, and a continuous answer can be an affine function of one.

Variables are chosen greedily by how much of a target's variance their joint value explains, with
pairs tried when no single variable helps (`x[i] == x[k]` needs both sides at once). In the last
layer of a model read out at its last token, only that token is fit. Tables are offered to a
small expression search (unary, binary and affine forms, decision lists), unused statements are
dropped, and the program is run against the model.

The method is exact when a model's heads are hard and its inputs discrete or used only through
their order or as values passed along (compiled models, and many trained ones); soft heads make it
approximate, and each step reports how much of its units' variance its variables explain.
`docs/decompile.md` reads results.
"""

from __future__ import annotations

import functools
import itertools
import re
from dataclasses import dataclass, field

import torch

from .program import Count, Gather, Let, Program, Reduce, Seq, Value
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    sample_batch,
    step_generator,
)

R2_STOP = 0.999      # a fit this good is done
MAX_VARS = 4         # the most variables one table reads
LEVEL_GAP = 2.0      # logits closer than this are one level
FIT_ROWS = 8192      # inputs used to fit a head
SEL_ROWS = 1024      # inputs used to choose a head's variables
SEL_TOKENS = 16384   # tokens used to choose an MLP's or the readout's variables
PAIR_GAIN = 0.02     # when no single variable gains this much, try two at once
MERGE = 0.02         # MLP outputs closer than this (relative to their spread) are one class
SEARCH_MAX = 20_000  # tables with more rows than this are not searched for expressions


# ------------------------------------------------------------------------------------------ variables
@dataclass
class Var:
    """A per-token variable: its values on every input [B, n], as codes into `values`."""

    name: str
    codes: torch.Tensor        # [B, n] long
    values: list               # code -> value
    src: str = ""              # how it was made, for the report

    @property
    def card(self) -> int:
        return len(self.values)

    def value_tensor(self) -> torch.Tensor:
        return torch.tensor(self.values, dtype=torch.float64)[self.codes]


def _var(name: str, t: torch.Tensor, src: str = "", decimals: int = 6) -> Var:
    """Codes by value rounded to `decimals`; each code keeps an exact representative, so values
    derived from it (means of means) do not drift across the rounding."""
    if not t.is_floating_point():
        vals, codes = torch.unique(t.long(), return_inverse=True)
        return Var(name, codes.reshape(t.shape), [int(v) for v in vals.tolist()], src)
    t = t.double()
    vals, codes = torch.unique(torch.round(t * 10 ** decimals) / 10 ** decimals, return_inverse=True)
    flat = codes.reshape(-1)
    first = torch.full((len(vals),), flat.numel(), dtype=torch.long)
    first.scatter_reduce_(0, flat, torch.arange(flat.numel()), reduce="amin", include_self=True)
    rep = t.reshape(-1)[first]
    values = [round(r) if abs(r - round(r)) < 1e-9 else r for r in rep.tolist()]
    return Var(name, codes.reshape(t.shape), values, src)


def _codes(v: torch.Tensor) -> torch.Tensor:
    return torch.unique(v, return_inverse=True)[1]


def _joint(codes: list[torch.Tensor]) -> torch.Tensor:
    """One group index per row from several code columns (each [N])."""
    j = torch.zeros_like(codes[0])
    for c in codes:
        j = torch.unique(j * (int(c.max()) + 1) + c, return_inverse=True)[1]
    return j


def _r2(Y: torch.Tensor, g: torch.Tensor | None) -> float:
    """Variance of Y [N, d] explained by the group means of g [N]."""
    tot = float(((Y - Y.mean(0)) ** 2).sum())
    if tot <= 1e-12:
        return 1.0
    if g is None:
        return 0.0
    G = int(g.max()) + 1
    cnt = torch.bincount(g, minlength=G).double().clamp_min(1)
    mean = torch.zeros(G, Y.shape[1], dtype=torch.float64).index_add_(0, g, Y) / cnt[:, None]
    return 1.0 - float(((Y - mean[g]) ** 2).sum()) / tot


def _lin_gain(Y: torch.Tensor, g: torch.Tensor | None, z: torch.Tensor) -> float:
    """Share of Y's [N, d] variance that a linear term in z [N] explains beyond the group means of g."""
    def res(t):
        if g is None:
            return t - t.mean(0)
        G = int(g.max()) + 1
        cnt = torch.bincount(g, minlength=G).double().clamp_min(1)
        return t - (torch.zeros(G, t.shape[1], dtype=torch.float64).index_add_(0, g, t) / cnt[:, None])[g]
    tot = float(((Y - Y.mean(0)) ** 2).sum())
    R, zr = res(Y.double()), res(z.double()[:, None])[:, 0]
    zz = float(zr @ zr)
    if tot <= 1e-12 or zz <= 1e-12:
        return 0.0
    beta = (zr @ R) / zz
    return float((beta ** 2).sum()) * zz / tot


def _compress(Y: torch.Tensor, k: int = 16) -> torch.Tensor:
    """Y [N, d] on its top principal directions (those that carry all but 1e-7 of its variance)."""
    Y = Y.double()
    Y = Y - Y.mean(0)
    if Y.shape[1] <= k:
        return Y
    _, S, Vh = torch.linalg.svd(Y[:8192], full_matrices=False)
    var = S ** 2
    keep = int((torch.cumsum(var, 0) < (1 - 1e-7) * var.sum()).sum()) + 1
    return Y @ Vh[: min(k, keep)].T


def greedy(score, cands: list, pairs, max_vars: int = MAX_VARS, stop: float = R2_STOP) -> tuple[list, float]:
    """Choose candidates one at a time by `score(chosen, extra) -> R2`; when no single one gains
    PAIR_GAIN while much is unexplained, try the pairs `pairs(chosen)` yields. Ties go to the
    earlier candidate."""
    chosen, best = [], score([], [])
    while len(chosen) < max_vars and best < stop:
        sc = {c: score(chosen, [c]) for c in cands if c not in chosen}
        if not sc:
            break
        c, r = max(sc.items(), key=lambda kv: round(kv[1], 6))
        if r - best < PAIR_GAIN and best < 0.95 and len(chosen) + 2 <= max_vars:
            ps = {p: score(chosen, list(p)) for p in pairs(chosen)}
            if ps:
                p, rp = max(ps.items(), key=lambda kv: round(kv[1], 6))
                if rp > max(r, best) + PAIR_GAIN:
                    chosen += list(p)
                    best = rp
                    continue
        if r <= best + 1e-4:
            break
        chosen.append(c)
        best = r
    return chosen, best


class _Joints:
    """Joint group indices of candidate columns, caching the chosen prefix."""

    def __init__(self, cols: dict):
        self.cols, self.cache = cols, {}

    def __call__(self, chosen: list, extra: list) -> torch.Tensor | None:
        key = tuple(chosen)
        if key not in self.cache:
            self.cache = {key: _joint([self.cols[c] for c in chosen]) if chosen else None}
        base = self.cache[key]
        parts = ([base] if base is not None else []) + [self.cols[c] for c in extra]
        return _joint(parts) if parts else None


def explain(Y: torch.Tensor, cands: dict, max_vars: int = MAX_VARS, stop: float = R2_STOP,
            pair_cap: int = 48) -> tuple[list, float]:
    """The few candidates (name -> codes [N]) whose joint value explains Y [N, d]. Pairs are
    tried among the first `pair_cap` candidates."""
    Y = _compress(Y.reshape(Y.shape[0], -1))
    names = list(cands)
    J = _Joints(cands)

    def pairs(ch):
        return itertools.combinations([c for c in names[:pair_cap] if c not in ch], 2)
    return greedy(lambda ch, ex: _r2(Y, J(ch, ex)), names, pairs, max_vars, stop)


# ------------------------------------------------------------------------------------------ tables as text
def _and(where: str, cond: str) -> str:
    return cond if where == "True" else f"({where}) and {cond}"


def _fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 6)


def _leaf(nm: str, ax: str) -> str:
    return ax if nm == "__pos" else f"{nm}[{ax}]"


def _table_expr(names: list, axes: list, table: dict) -> str:
    """A lookup table as an expression of the language: {key: value}.get((a[i], b[k], ...), 0). Keys
    that are not integers are read rounded, as the table stores them; a key the table does not hold
    (a combination never seen where it matters) reads 0."""
    def ref(j, nm, ax):
        r = _leaf(nm, ax)
        return f"round({r}, 6)" if any(not float(k[j]).is_integer() for k in table) else r
    refs = [ref(j, nm, ax) for j, (nm, ax) in enumerate(zip(names, axes))]
    tab = {k[0]: _fmt(v) for k, v in table.items()} if len(names) == 1 else {k: _fmt(v) for k, v in table.items()}
    return f"{tab}.get({refs[0] if len(names) == 1 else '(' + ', '.join(refs) + ')'}, 0)"


# ------------------------------------------------------------------------------------------ symbolic search
_CONSTS = range(-2, 7)


def _unary(a: str):
    yield a, lambda v, n: v
    yield f"-{a}", lambda v, n: -v
    yield f"n - 1 - {a}", lambda v, n: n - 1 - v
    for c in _CONSTS:
        if c:
            yield (f"{a} + {c}" if c > 0 else f"{a} - {-c}"), lambda v, n, c=c: v + c
        yield f"({a} == {c})", lambda v, n, c=c: (v == c).double()
        yield f"({a} > {c})", lambda v, n, c=c: (v > c).double()
    for m in range(2, 9):
        yield f"{a} % {m}", lambda v, n, m=m: torch.remainder(v, m)
        yield f"(-{a}) % {m}", lambda v, n, m=m: torch.remainder(-v, m)
        yield f"{a} // {m}", lambda v, n, m=m: torch.div(v, m, rounding_mode="floor")


def _binary(a: str, b: str):
    yield f"{a} + {b}", lambda u, v: u + v
    yield f"{a} - {b}", lambda u, v: u - v
    for op, f in (("==", torch.eq), ("!=", torch.ne), ("<", torch.lt), (">", torch.gt), ("<=", torch.le), (">=", torch.ge)):
        yield f"({a} {op} {b})", lambda u, v, f=f: f(u, v).double()
    yield f"min({a}, {b})", torch.minimum
    yield f"max({a}, {b})", torch.maximum
    for c in _CONSTS:
        if c:
            yield f"({a} == {b} + {c})", lambda u, v, c=c: (u == v + c).double()


def _rounded(leaves: list, cols: torch.Tensor) -> list:
    """Each leaf's text, read rounded to 6 places when it takes values that are not integers: the
    search sees values rounded so, and a program's float mean (0.6666667) must test equal to the
    constant it is compared with (0.666667), as table keys are read."""
    return [a if a.startswith("round(") or bool((cols[:, c] == cols[:, c].round()).all()) else f"round({a}, 6)"
            for c, a in enumerate(leaves)]


def simplify(leaves: list, cols: torch.Tensor, out: torch.Tensor, n: int, relabel: bool = False):
    """A short expression over `leaves` (text of each column of cols [R, m], their observed joint
    values) equal to `out` [R] on every row, or with `relabel` a one-to-one relabeling of it.
    Returns (text, its values [R]) or None."""
    out = out.double()
    leaves = _rounded(leaves, cols)
    if len(out) > SEARCH_MAX:
        return None

    def ok(vals: torch.Tensor) -> bool:
        vals = vals.double().expand_as(out)
        if not relabel:
            return bool(torch.allclose(vals, out, atol=1e-6))
        pairs = torch.unique(torch.stack([out, vals], 1), dim=0)
        return len(pairs) == len(torch.unique(out)) == len(torch.unique(vals))

    if bool((out == out[0]).all()):
        return str(_fmt(out[0])), out
    for c, a in enumerate(leaves):
        v = cols[:, c].double()
        for txt, f in _unary(a):
            vals = f(v, n)
            if ok(vals):
                return txt, vals.double()
    for a_, b_ in itertools.permutations(range(len(leaves)), 2):
        u, v = cols[:, a_].double(), cols[:, b_].double()
        for txt, f in _binary(leaves[a_], leaves[b_]):
            vals = f(u, v)
            if ok(vals):
                return txt, vals.double()
    for a_, b_ in itertools.combinations(range(len(leaves)), 2):  # c1 a + c2 b + c0
        u, v = cols[:, a_].double(), cols[:, b_].double()
        for c1, c2 in itertools.product((1, 2, 3), (-3, -2, -1, 1, 2, 3)):
            vals = c1 * u + c2 * v
            c0 = 0.0 if relabel else float((out - vals)[0])
            if ok(vals + c0) and float(c0).is_integer():
                return _affine(c1, leaves[a_], c2, leaves[b_], int(c0)), vals + c0
    return None


def _affine(c1: int, a: str, c2: int, b: str, c0: int) -> str:
    t = f"{'' if c1 == 1 else f'{c1} * '}{a} {'+' if c2 > 0 else '-'} {'' if abs(c2) == 1 else f'{abs(c2)} * '}{b}"
    return t + (f" {'+' if c0 > 0 else '-'} {abs(c0)}" if c0 else "")


def decide(leaves: list, cols: torch.Tensor, out: torch.Tensor, n: int, depth: int = 3) -> str | None:
    """A decision list `c1 if A1 else (c2 if A2 else ...)` over boolean atoms of the leaves, ending
    in a constant or a short expression, equal to `out` [R] on every row."""
    if len(out) > SEARCH_MAX or len(torch.unique(out)) > 6:
        return None
    atoms = _atoms(leaves, cols, n)
    if not atoms:
        return None
    A = torch.stack([v.bool() for _, v in atoms])
    texts = [t for t, _ in atoms]

    def go(mask, d):
        o = out[mask]
        found = simplify(leaves, cols[mask], o, n)
        if found is not None and (" if " not in found[0]):
            return found[0]
        if d == 0:
            return None
        Am = A[:, mask]
        best = None
        for c in torch.unique(o).tolist():
            pure = ~(Am & (o != c)[None]).any(1) & Am.any(1) & (~Am).any(1)   # true only where out == c
            if not bool(pure.any()):
                continue
            a = int(torch.argmax(Am.sum(1) * pure))
            rest = go(mask & ~A[a], d - 1)
            if rest is not None:
                t = f"{_fmt(c)} if {texts[a]} else {('(' + rest + ')') if ' if ' in rest else rest}"
                if best is None or len(t) < len(best):
                    best = t
        return best
    return go(torch.ones(len(out), dtype=torch.bool), depth)


def _atoms(leaves: list, cols: torch.Tensor, n: int) -> list:
    """Boolean atoms over the leaves (text, values [R]): relations between two leaves, then
    comparisons of one leaf with a constant. Key-side leaves come first in each relation."""
    out, m = [], len(leaves)
    leaves = _rounded(leaves, cols)
    for a_, b_ in itertools.combinations(reversed(range(m)), 2):
        a, b, u, v = leaves[a_], leaves[b_], cols[:, a_], cols[:, b_]
        out += [(f"{a} == {b}", u == v), (f"{a} != {b}", u != v), (f"{a} < {b}", u < v),
                (f"{a} > {b}", u > v), (f"{a} <= {b}", u <= v), (f"{a} >= {b}", u >= v)]
        for c in (1, 2, 3):
            out += [(f"{a} == {b} + {c}", u == v + c), (f"{a} == {b} - {c}", u == v - c)]
        out.append((f"{a} == n - 1 - {b}", u + v == n - 1))
        for c in range(2 * n):
            if c != n - 1:
                out.append((f"{a} + {b} == {c}", u + v == c))
    for c in range(m):
        a, v = leaves[c], cols[:, c]
        vals = sorted(set(v.tolist()))
        if len(vals) > 32:
            continue
        out += [(f"{a} == {_fmt(t)}", v == t) for t in vals]
        out += [(f"{a} != {_fmt(t)}", v != t) for t in vals]
        for t in vals[1:]:
            out += [(f"{a} < {_fmt(t)}", v < t), (f"{a} >= {_fmt(t)}", v >= t)]
    return out


def synth(atoms: list, P: torch.Tensor, depth: int = 2, width: int = 6) -> str | None:
    """The shortest predicate of the form `atom`, `atom or Q` or `atom and Q` (Q again of that form,
    up to `depth` connectives) that equals the boolean P [R] on every row."""
    if not atoms or len(P) > SEARCH_MAX:
        return None
    A = torch.stack([v.bool() for _, v in atoms])
    texts = [t for t, _ in atoms]
    P = P.bool()

    def par(q):
        return f"({q})" if " or " in q or " and " in q else q

    def go(mask, d):
        Pm, Am = P[mask], A[:, mask]
        exact = (Am == Pm).all(1)
        if bool(exact.any()):  # the atom reading the fewest variables, then the shortest
            return min((texts[a] for a in exact.nonzero().squeeze(1).tolist()), key=lambda t: (t.count("["), len(t)))
        if d == 0:
            return None
        found = []
        imp = ~(Am & ~Pm).any(1) & (Am & Pm).any(1)            # atom implies P: P = atom or Q
        for a in torch.argsort((Am & Pm).sum(1) * imp, descending=True)[:width].tolist():
            if not bool(imp[a]):
                break
            q = go(mask & ~A[a], d - 1)
            if q is not None:
                found.append(f"{texts[a]} or {par(q)}")
                break
        nec = ~(Pm & ~Am).any(1) & (~Am).any(1)                # P implies atom: P = atom and Q
        for a in torch.argsort(Am.sum(1) + (~nec) * 10 ** 9)[:width].tolist():
            if not bool(nec[a]):
                break
            q = go(mask & A[a], d - 1)
            if q is not None:
                found.append(f"{texts[a]} and {par(q)}")
                break
        return min(found, key=len) if found else None

    for d in range(depth + 1):
        r = go(torch.ones_like(P), d)
        if r is not None:
            return r
    return None


def monotone(leaves: list, cols: torch.Tensor, lv: torch.Tensor, nq: int, mask: torch.Tensor | None = None):
    """An expression whose order, among the keys of one query value, is the order of the levels
    lv [R] (on the rows in `mask`): (text, values [R]) or None. Tries each key-side leaf and
    lexicographic pairs."""
    if len(lv) > SEARCH_MAX:
        return None
    if mask is None:
        mask = torch.ones(len(lv), dtype=torch.bool)
    qg = _joint([_codes(cols[mask, j]) for j in range(nq)]) if nq else torch.zeros(int(mask.sum()), dtype=torch.long)
    lv_m = lv[mask]

    def ok(vals):
        vals = vals[mask]
        lv = lv_m
        # sorted by query group, then value: neighbours in a group must rise together
        o = torch.argsort(vals.double(), stable=True)
        o = o[torch.argsort(qg[o], stable=True)]
        same = qg[o][1:] == qg[o][:-1]
        dv, dl = vals[o][1:] - vals[o][:-1], lv[o][1:] - lv[o][:-1]
        return bool((((dl >= 0) & ((dv == 0) == (dl == 0))) | ~same).all())
    ks = list(range(nq, len(leaves)))
    for c in ks:
        for sgn, txt in ((1, leaves[c]), (-1, f"-{leaves[c]}")):
            if ok(sgn * cols[:, c]):
                return txt, sgn * cols[:, c]
    for a_, b_ in itertools.permutations(ks, 2):
        u, v = cols[:, a_], cols[:, b_]
        M = int(v.max() - v.min()) + 1
        for su, sv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            vals = su * u * M + sv * v
            if ok(vals):
                t = f"{'-' if su < 0 else ''}{leaves[a_]} * {M} {'+' if sv > 0 else '-'} {leaves[b_]}"
                return t, vals
    return None


# ------------------------------------------------------------------------------------- the decompiler
@dataclass
class Step:
    """What the decompiler read from one sublayer."""

    where: str
    reads: list
    r2: float
    note: str = ""


@dataclass
class Decompiled:
    program: Program
    steps: list = field(default_factory=list)
    agreement: float = 0.0
    fidelity: str = ""

    def report(self) -> str:
        L = [f"{self.program.name}: agreement with the model {self.agreement:.4f} ({self.fidelity})"]
        for s in self.steps:
            L.append(f"  {s.where}: reads {', '.join(s.reads) or '-'} (R2 {s.r2:.4f}) {s.note}")
        return "\n".join(L)

    def source(self) -> str:
        """The program as Python, with the report as comments after it."""
        return self.program.source().rstrip() + "\n\n" + "\n".join("# " + ln for ln in self.report().splitlines()) + "\n"

    def to_dict(self) -> dict:
        return {"task": self.program.task, "n": self.program.n, "fidelity": self.fidelity, "agreement": self.agreement,
                "report": self.report(), "program": self.program.to_dict()}


class Decompiler:
    def __init__(self, model, task: str, n: int, x: torch.Tensor | None = None, max_inputs: int = 65_536,
                 seed: int = 0):
        self.model, self.task, self.n = model.eval(), task, n
        self.spec = get_task(task)
        self.discrete = self.spec.input_type == "discrete"
        if x is None:
            self.whole = self.discrete and can_enumerate_discrete(task, n, max_total=max_inputs)
            if self.whole:
                x = enumerate_discrete(task, n, max_total=max_inputs)[0]
            else:
                x = sample_batch(task, n, min(max_inputs, 32_768), generator=step_generator(80_000 + seed, 0))[0]
        else:
            self.whole = False
        self.x = x                          # every input of the task when self.whole, else a sample
        self.B = x.shape[0]
        g = torch.Generator().manual_seed(seed)
        self.rows = torch.randperm(self.B, generator=g)[:FIT_ROWS]
        self.tok = torch.randperm(self.B * n, generator=g)[:SEL_TOKENS]   # tokens for choosing variables
        self.logits, self.layers = self.read(model, x)
        self.vars: dict[str, Var] = {}
        self.nums: dict[str, torch.Tensor] = {}  # numerical variables [B, n]: values, not classes
        self.stmts: list = []
        self.steps: list[Step] = []
        self.vars["__pos"] = _var("__pos", torch.arange(n).expand(self.B, n), "position")
        self.base = ["x" if self.discrete else "rank", "__pos"]
        if self.discrete:
            self.vars["x"] = _var("x", x, "token")
        else:  # continuous inputs enter through their ranks, and as values
            self.vars["rank"] = _var("rank", (x[:, None, :] < x[:, :, None]).sum(-1), "rank of x")
            self.stmts.append(Count("rank", "x[k] < x[i]"))
            self.nums["x"] = x.double()

    def read(self, model, x, chunk: int = 4096):
        """Run the model in chunks, keeping what the decompiler reads: per layer, the queries, keys,
        values, attention and head outputs at the fit rows, and at every token each MLP's write and
        the residual after it in the directions the MLP writes (which is what the MLP leaves there
        when it overwrites a value, rather than adds to it)."""
        R, keep, logits = len(self.rows), [], []
        basis = []
        for blk in model.blocks:
            mlp = getattr(blk, "mlp", None)
            if mlp is None:
                basis.append(None)
                continue
            U, sv, _ = torch.linalg.svd(mlp.down_proj.weight.detach().double().cpu(), full_matrices=False)
            r = int((sv > 1e-6 * sv.max()).sum()) if len(sv) and float(sv.max()) > 0 else 0
            # only an MLP that writes a proper subspace can leave something there other than the residual
            basis.append(U[:, :r].float() if 0 < r <= 0.75 * U.shape[0] else None)
        where = torch.full((self.B,), -1, dtype=torch.long)
        where[self.rows] = torch.arange(R)
        with torch.no_grad():
            for s in range(0, self.B, chunk):
                lg, cache = model.forward_with_cache(x[s:s + chunk])
                logits.append(lg)
                j = where[s:s + chunk]
                hit = torch.nonzero(j >= 0).squeeze(1)
                for l, lc in enumerate(cache.layers):
                    if lc.attn_weights is None:
                        raise ValueError("the decompiler reads TGA layers only")
                    if not s:
                        H = lc.attn_weights.shape[1]
                        keep.append({"heads": H, "S": torch.zeros(self.B, *lc.attn_weights.shape[1:]),
                                         "q": torch.zeros(R, *lc.q.shape[1:]), "k": torch.zeros(R, *lc.k.shape[1:]),
                                         "v": torch.zeros(R, *lc.v.shape[1:]), "attn": torch.zeros(R, *lc.attn_weights.shape[1:]),
                                         "ov": torch.zeros(R, *lc.ov_units.shape[1:]),
                                         "mlp": [] if lc.mlp_units is not None else None,
                                         "post": [] if lc.mlp_units is not None and basis[l] is not None else None})
                    L = keep[l]
                    kx = lc.k.repeat_interleave(lc.q.shape[2] // lc.k.shape[2], dim=2)
                    L["S"][s:s + chunk] = torch.einsum("bihd,bkhd->bhik", lc.q.float(), kx.float()) / lc.q.shape[-1] ** 0.5
                    for key, t in (("q", lc.q), ("k", lc.k), ("v", lc.v), ("attn", lc.attn_weights), ("ov", lc.ov_units)):
                        L[key][j[hit]] = t[hit].float()
                    if L["mlp"] is not None:
                        L["mlp"].append((lc.resid_out - lc.resid_mid).float())
                    if L["post"] is not None:
                        L["post"].append(lc.resid_out.float() @ basis[l].to(lc.resid_out.device))
                del cache
        for L in keep:
            for key in ("mlp", "post"):
                if L.get(key) is not None:
                    L[key] = torch.cat(L[key]).cpu()
        return torch.cat(logits), keep

    # ------------------------------------------------------------------------- helpers
    def set_live(self, last: bool) -> None:
        """Query positions whose outputs can reach the answer: in the last layer of a model read
        out at its last token, only that token."""
        self.live = torch.zeros(self.n, dtype=torch.bool)
        self.live[self.n - 1 if last else slice(None)] = True
        self.tok_live = self.tok[self.live[self.tok % self.n]]

    def flat(self, nm: str, rows=None) -> torch.Tensor:
        c = self.vars[nm].codes
        return (c if rows is None else c[rows]).reshape(-1)

    def add(self, name: str, t: torch.Tensor, src: str) -> bool:
        """Keep a new variable, unless it is constant or a relabeling of one we have."""
        v = _var(name, t, src)
        if v.card <= 1:
            return False
        vc = v.codes.reshape(-1)
        for u in self.vars.values():
            if u.card != v.card:
                continue
            uc = u.codes.reshape(-1)
            if len(torch.unique(uc[self.tok] * v.card + vc[self.tok])) > v.card:
                continue
            if len(torch.unique(uc * v.card + vc)) == v.card:
                return False
        self.vars[name] = v
        return True

    def groups(self, names: list):
        """Group index per token by the joint value of the named variables, each group's first
        token, and each group's key (a tuple of values)."""
        g = _joint([self.flat(nm) for nm in names])
        G = int(g.max()) + 1
        first = torch.full((G,), len(g), dtype=torch.long)
        first.scatter_reduce_(0, g, torch.arange(len(g)), reduce="amin", include_self=True)
        cols = [torch.tensor(self.vars[nm].values, dtype=torch.float64)[self.flat(nm)[first]] for nm in names]
        keys = [tuple(_fmt(c[gi]) for c in cols) for gi in range(G)]
        return g, keys, torch.stack(cols, 1)

    def means(self, g: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        G = int(g.max()) + 1
        Y = Y.reshape(len(g), -1).double()
        if mask is not None:
            g, Y = g[mask], Y[mask]
        return torch.zeros(G, Y.shape[1], dtype=torch.float64).index_add_(0, g, Y) / \
            torch.bincount(g, minlength=G).double().clamp_min(1)[:, None]

    def define(self, name: str, names: list, g: torch.Tensor, keys: list, cols: torch.Tensor,
               out: torch.Tensor, where: str, r2: float, relabel: bool, gmask: torch.Tensor | None = None) -> bool:
        """A Let over the named variables, from one output per group (only the groups in `gmask`
        matter): simplified to an expression where one matches, else a table."""
        leaves = [_leaf(nm, "i") for nm in names]
        if gmask is None:
            gmask = torch.ones(len(out), dtype=torch.bool)
        vals = torch.zeros(len(out), dtype=torch.float64)
        found = simplify(leaves, cols[gmask], out[gmask], self.n, relabel=relabel)
        if found is not None:
            expr, vals[gmask] = found[0], found[1].double()
        else:
            dl = decide(leaves, cols[gmask], out[gmask], self.n)
            idx = torch.nonzero(gmask).squeeze(1).tolist()
            expr = dl if dl is not None else _table_expr(names, ["i"] * len(names), {keys[gi]: float(out[gi]) for gi in idx})
            vals[gmask] = out[gmask].double()
        ok = self.add(name, vals[g].reshape(self.B, self.n), where)
        self.steps.append(Step(where, [_leaf(nm, "i") for nm in names], r2,
                               "" if ok else "(a relabeling of a variable we have)"))
        if ok:
            self.stmts.append(Let(name, expr))
        return ok

    # ------------------------------------------------------------------------- attention
    def head(self, l: int, h: int) -> None:
        lc = self.layers[l]
        n, rows = self.n, self.rows
        Dh = lc["q"].shape[-1]
        hk = h * lc["k"].shape[2] // lc["q"].shape[2]
        S_all = lc["S"][:, h].double()                                   # [B, n, n] attention logits
        A = lc["attn"][:, h].double()
        R = len(rows)
        names = list(self.vars)
        qpos = torch.nonzero(self.live).squeeze(1)  # the query positions that matter
        nq = len(qpos)

        def fitter(idx, use):
            """Fit the logits on the inputs idx as a table over candidate columns plus a per-query offset."""
            R_ = len(idx)
            cands = {f"q:{nm}": self.flat(nm, idx).reshape(R_, n)[:, qpos].reshape(R_, nq, 1).expand(R_, nq, n).reshape(-1)
                     for nm in use}
            cands.update({f"k:{nm}": self.flat(nm, idx).reshape(R_, 1, n).expand(R_, nq, n).reshape(-1) for nm in use})
            Sf = S_all[idx][:, qpos].reshape(-1)
            rowid = torch.arange(R_ * nq).repeat_interleave(n)
            cen = Sf - (torch.zeros(R_ * nq, dtype=torch.float64).index_add_(0, rowid, Sf) / n)[rowid]
            tot = float((cen ** 2).sum())

            def fit(chosen):
                if tot <= 1e-9:
                    return 1.0, torch.zeros_like(Sf, dtype=torch.long), torch.zeros(1, dtype=torch.float64)
                g = _joint([cands[c] for c in chosen]) if chosen else torch.zeros_like(Sf, dtype=torch.long)
                G = int(g.max()) + 1
                cnt = torch.bincount(g, minlength=G).double()
                off = torch.zeros(R_ * nq, dtype=torch.float64)
                for _ in range(4):
                    T = torch.zeros(G, dtype=torch.float64).index_add_(0, g, Sf - off[rowid]) / cnt
                    off = torch.zeros(R_ * nq, dtype=torch.float64).index_add_(0, rowid, Sf - T[g]) / n
                res = Sf - T[g] - off[rowid]
                return 1.0 - float((res ** 2).sum()) / tot, g, T
            return fit, list(cands)

        fit_s, cand_names = fitter(rows[:SEL_ROWS], names)
        qs = [c for c in cand_names if c.startswith("q:")]
        ks = [c for c in cand_names if c.startswith("k:")]
        chosen, _ = greedy(lambda ch, ex: fit_s(ch + ex)[0], cand_names,
                           lambda ch: ((a, b) for a in qs for b in ks if a not in ch and b not in ch))
        # the table over every (qa, kb) value seen on any input
        fit, _ = fitter(torch.arange(self.B), list(dict.fromkeys(c[2:] for c in chosen)))
        r2_qk, g, T = fit(chosen)
        qa = [c[2:] for c in chosen if c.startswith("q:")]
        kb = [c[2:] for c in chosen if c.startswith("k:")]
        G = int(g.max()) + 1
        first = torch.full((G,), len(g), dtype=torch.long)
        first.scatter_reduce_(0, g, torch.arange(len(g)), reduce="amin", include_self=True)
        bb, ii, kk = first // (nq * n), qpos[(first // n) % nq], first % n
        vt = {nm: self.vars[nm].value_tensor() for nm in qa + kb}
        qcol = [vt[nm][bb, ii].tolist() for nm in qa]
        kcol = [vt[nm][bb, kk].tolist() for nm in kb]
        table = {tuple(_fmt(c[gi]) for c in qcol) + tuple(_fmt(c[gi]) for c in kcol): float(T[gi]) for gi in range(G)}
        levels = self.levels(table, len(qa))
        inv, uq = self.pair_index(qa, kb)
        lv = torch.tensor([levels.get(tuple(_fmt(v) for v in row.tolist()), -1) for row in uq], dtype=torch.float64)
        lev_all = lv[inv]                                                # [B, n, n]
        top_full = lev_all == lev_all.amax(-1, keepdim=True)
        top = top_full[rows][:, qpos]
        mass = float((A[:, qpos] * top).sum(-1).mean())
        single = float((top.sum(-1) == 1).double().mean())
        # values: the key-side variables the value channels carry
        v = lc["v"][:, :, hk].double().reshape(R * n, -1)
        kv, r2_v = explain(v, {nm: self.flat(nm, rows) for nm in names})
        gv = _joint([self.flat(nm, rows) for nm in kv]) if kv else None
        kn = [nm for nm, t in self.nums.items() if _lin_gain(v, gv, t[rows].reshape(-1)) > PAIR_GAIN]
        reads = [f"{nm}[i]" for nm in qa] + [f"{nm}[k]" for nm in kb]
        note = f"the top level holds {mass:.3f} of the attention, one key in {single:.2f} of rows"
        if mass < 0.5 or not (kv or kn):
            self.steps.append(Step(f"layer {l} head {h}", reads, r2_qk, note + "; nothing read"))
            return
        stmts, where = self.selection(f"_t{l}{h}", qa, kb, inv, uq, lv, top_full)
        matched = {}  # matched counts and the query-side variable each compares with
        nums = {}     # numerical variables this head makes
        lookup = set()  # its lookups (pointers by value, and what they gather) that are classes
        if single > 0.99:
            pname = f"p{l}{h}"
            ptr = top_full.float().argmax(-1)
            stmts.append(Reduce(pname, "argmax", "k", where))
            self.add(pname, ptr, f"layer {l} head {h} pointer")
            for nm in kv:
                gn = f"g{l}{h}_{nm.strip('_')}"
                if self.add(gn, self.vars[nm].value_tensor().gather(1, ptr), f"{nm} at p{l}{h}"):
                    stmts.append(Gather(gn, nm, f"{pname}[i]"))
            for nm in kn:
                gn = f"g{l}{h}_{nm.strip('_')}"
                nums[gn] = self.nums[nm].gather(1, ptr)
                stmts.append(Gather(gn, nm, f"{pname}[i]"))
        else:
            if self.add(f"w{l}{h}", top_full.sum(-1), f"layer {l} head {h} width"):
                stmts.append(Count(f"w{l}{h}", where))
            for nm in kv:
                kvv = self.vars[nm].value_tensor()
                lhs = _leaf(nm, "k")
                for un in dict.fromkeys([nm, *qa, *self.base]):  # keys whose kv matches a query-side variable
                    u = self.vars[un]
                    if not set(u.values) & set(self.vars[nm].values):
                        continue
                    uv = u.value_tensor()[:, :, None]
                    rels = [("eq", "==", kvv[:, None, :] == uv)]
                    if self.vars[nm].card > 2:  # and, for ordered values, keys below the query's
                        rels.append(("lt", "<", kvv[:, None, :] < uv))
                    for tag, op, rel in rels:
                        cn = f"c{l}{h}_{nm.strip('_')}_{tag}_{un.strip('_')}"
                        if self.add(cn, (top_full & rel).sum(-1), f"count of {nm} {op} {un}"):
                            stmts.append(Count(cn, _and(where, f"{lhs} {op} {_leaf(un, 'i')}")))
                            matched[cn] = un
                if self.vars[nm].card > 2:  # the mean of a numerical variable over the selection
                    w = top_full.double()
                    mn = f"a{l}{h}_{nm.strip('_')}"
                    if self.add(mn, (w * kvv[:, None, :]).sum(-1) / w.sum(-1).clamp_min(1), f"mean of {nm}"):
                        stmts.append(Reduce(mn, "mean", lhs, where))
                for code, val in enumerate(self.vars[nm].values if self.vars[nm].card <= 8 else []):
                    cn = f"c{l}{h}_{nm.strip('_')}{_fmt(val)}".replace("-", "m").replace(".", "_")
                    cnt = (top_full & (self.vars[nm].codes[:, None, :] == code)).sum(-1)
                    if self.add(cn, cnt, f"count of {nm} == {val}"):
                        stmts.append(Count(cn, _and(where, f"{lhs} == {_fmt(val)}")))
        if single <= 0.99:
            w = top_full.double()
            for nm in kn:  # the mean of a value over the selection
                mn = f"a{l}{h}_{nm.strip('_')}"
                nums[mn] = (w * self.nums[nm][:, None, :]).sum(-1) / w.sum(-1).clamp_min(1)
                stmts.append(Reduce(mn, "mean", _leaf(nm, "k"), where))
            lk_stmts = self.lookups(l, h, kv, kn, top_full, where, nums)
            stmts += lk_stmts
            lookup = {st.name for st in lk_stmts} - set(nums)
        # what the head writes: the few variables its output is a function of. Candidates it
        # does not carry are dropped, so later sublayers read only what is in the residual.
        ov = lc["ov"][:, :, h * Dh:(h + 1) * Dh].double()[:, qpos].reshape(R * nq, -1)
        ov_cands = {nm: self.flat(nm, rows).reshape(R, n)[:, qpos].reshape(-1) for nm in self.vars}
        used, r2_o = explain(ov, ov_cands)
        if lookup:  # lookups stay only where they explain what the head writes (by 0.1 or more)
            used0, r2_0 = explain(ov, {nm: c for nm, c in ov_cands.items() if nm not in lookup})
            if r2_o - r2_0 < 0.1:
                used, r2_o = used0, r2_0
            else:
                lookup = set()
        made = {st.name for st in stmts}
        gu = _joint([self.flat(nm, rows).reshape(R, n)[:, qpos].reshape(-1) for nm in used]) if used else None
        num_used = {nm for nm, t in nums.items() if _lin_gain(ov, gu, t[rows][:, qpos].reshape(-1)) > PAIR_GAIN}
        if r2_o < R2_STOP:  # a few variables do not hold what the head writes: keep every candidate
            keep = set(made) - lookup
        else:
            keep = (set(used) | num_used) & made
            sub = self.tok_live
            for cn, un in matched.items():  # computable from what the head writes and the query's own variable
                if cn in made and _r2(self.flat(cn)[sub].double()[:, None],
                                      _joint([self.flat(nm)[sub] for nm in [*used, un]])) > 1 - 1e-9:
                    keep.add(cn)
        for st in reversed(stmts):
            if st.name in keep:
                keep |= {nm for nm in made if nm in _names(st)}
        for nm in made - keep:
            self.vars.pop(nm, None)
        self.nums.update({nm: t for nm, t in nums.items() if nm in keep})
        stmts = [st for st in stmts if st.name in keep]
        self.stmts += stmts
        self.steps.append(Step(f"layer {l} head {h}", reads, min(r2_qk, r2_v),
                               note + f"; values carry {', '.join(_leaf(nm, 'k') for nm in kv + kn)}"
                               f"; output = f({', '.join(used)}) R2 {r2_o:.4f}"))

    def lookups(self, l: int, h: int, kv: list, kn: list, top_full: torch.Tensor, where: str, nums: dict) -> list:
        """A wide head whose values carry two variables a and b together lets what reads it look
        one up by the other: for each value r of a held by one selected key, the b of that key.
        Each lookup is a pointer to the key with a == r, and gathers of what else the values carry."""
        stmts = []
        ar = torch.arange(self.n)
        live = self.live
        for a in kv:
            A = self.vars[a]
            if A.card > 16 or len(kv) + len(kn) < 2:
                continue
            for code, r in enumerate(A.values):
                hit = top_full & (A.codes[:, None, :] == code)
                if float((hit[:, live].sum(-1) == 1).double().mean()) < 0.9:  # not a lookup: r is not held by one key
                    continue
                tag = f"{a.strip('_')}{_fmt(r)}".replace("-", "m").replace(".", "_")
                pn = f"p{l}{h}_{tag}"
                ptr = torch.where(hit, ar, -1).amax(-1).clamp_min(0)
                cond = _and(where, f"{_leaf(a, 'k')} == {_fmt(r)}")
                if self.add(pn, ptr, f"the key with {a} == {r}"):
                    stmts.append(Reduce(pn, "argmax", "k", cond))
                else:
                    continue
                for b in kv:
                    if b in (a, "__pos"):
                        continue
                    gn = f"g{l}{h}_{b.strip('_')}_{tag}"
                    if self.add(gn, self.vars[b].value_tensor().gather(1, ptr), f"{b} at {pn}"):
                        stmts.append(Gather(gn, b, f"{pn}[i]"))
                for b in kn:
                    gn = f"g{l}{h}_{b}_{tag}"
                    nums[gn] = self.nums[b].gather(1, ptr)
                    stmts.append(Gather(gn, b, f"{pn}[i]"))
        return stmts

    def levels(self, table: dict, nq: int) -> dict:
        """Integer levels per query value: logits within LEVEL_GAP of each other share a level."""
        byq: dict = {}
        for key, t in table.items():
            byq.setdefault(key[:nq], []).append((t, key))
        out = {}
        for items in byq.values():
            items.sort()
            lv, prev = 0, None
            for t, key in items:
                if prev is not None and t - prev > LEVEL_GAP:
                    lv += 1
                out[key] = lv
                prev = t
        return out

    def pair_index(self, qa, kb):
        """Index per (b, i, k) into the distinct (qa(i), kb(k)) values [U, m] seen on any input."""
        n, B = self.n, self.B
        cols = [self.vars[nm].value_tensor()[:, :, None].expand(B, n, n) for nm in qa] + \
            [self.vars[nm].value_tensor()[:, None, :].expand(B, n, n) for nm in kb]
        if not cols:
            return torch.zeros(B, n, n, dtype=torch.long), torch.zeros(1, 0, dtype=torch.float64)
        uq, inv = torch.unique(torch.stack(cols, -1).reshape(-1, len(cols)), dim=0, return_inverse=True)
        return inv.reshape(B, n, n), uq

    def selection(self, tname, qa, kb, inv, uq, lv, top_full):
        """Statements and a predicate for the keys a head attends to. When the selected keys are a
        function of the (query, key) values, the predicate is that function; otherwise the head
        takes the keys that maximize a score, and `tname` holds each query's maximum."""
        names, axes = qa + kb, ["i"] * len(qa) + ["k"] * len(kb)
        s_leaves, s_cols, s_nq = self.leaves(qa, kb, uq)
        U = len(uq)
        hi, lo, seen = self.top_by_pair(inv, U, top_full)
        if bool(((hi == lo) | ~seen).all()):
            P = hi.bool()
            if bool(P[seen].all()):
                return [], "True"
            oq, ok_ = self.opened(qa), self.opened(kb)  # read through table-defined classes first
            if (oq, ok_) != (qa, kb) and len(oq) + len(ok_) <= MAX_VARS + 2:
                inv2, uq2 = self.pair_index(oq, ok_)
                hi2, lo2, seen2 = self.top_by_pair(inv2, len(uq2), top_full)
                if bool(((hi2 == lo2) | ~seen2).all()):
                    l2, c2, _ = self.leaves(oq, ok_, uq2, exclude=qa + kb)
                    e = synth(_atoms(l2, c2[seen2], self.n), hi2.bool()[seen2])
                    if e is not None:
                        return [], e
            e = synth(_atoms(s_leaves, s_cols[seen], self.n), P[seen])
            if e is None:
                tab = {tuple(_fmt(v) for v in uq[u].tolist()): int(P[u]) for u in torch.nonzero(seen).squeeze(1).tolist()}
                e = f"{_table_expr(names, axes, tab)} == 1"
            return [], e
        found = monotone(s_leaves, s_cols, lv, s_nq, mask=seen)
        if found is not None:
            expr, vals = found
        else:
            tab = {tuple(_fmt(v) for v in uq[u].tolist()): float(lv[u]) for u in torch.nonzero(seen).squeeze(1).tolist()}
            expr, vals = _table_expr(names, axes, tab), lv
        self.add(tname, vals[inv].amax(-1), "the top score")
        return [Reduce(tname, "max", expr, "True")], f"{expr} == {tname}[i]"

    def leaves(self, qa: list, kb: list, uq: torch.Tensor, exclude: tuple = ()):
        """Leaves for a head's search, with their values on the pair rows uq and how many are on the
        query side: the head's variables and the pool variables that are functions of one side's
        (derived leaves)."""
        names, axes = qa + kb, ["i"] * len(qa) + ["k"] * len(kb)
        leaves = [_leaf(nm, ax) for nm, ax in zip(names, axes)]
        dq, cq = self.derived(qa, uq[:, :len(qa)], "i", names + list(exclude))
        dk, ck = self.derived(kb, uq[:, len(qa):], "k", names + list(exclude))
        return (leaves[:len(qa)] + dq + leaves[len(qa):] + dk, torch.cat([uq[:, :len(qa)], cq, uq[:, len(qa):], ck], 1),
                len(qa) + len(dq))

    def top_by_pair(self, inv: torch.Tensor, U: int, top_full: torch.Tensor):
        """Per pair value: whether its keys are ever (hi) and always (lo) at the top level, at the
        live query positions, and whether it occurs there (seen)."""
        iv, tf = inv[:, self.live].reshape(-1), top_full[:, self.live].reshape(-1).long()
        hi = torch.zeros(U, dtype=torch.long).scatter_reduce_(0, iv, tf, "amax", include_self=False)
        lo = torch.ones(U, dtype=torch.long).scatter_reduce_(0, iv, tf, "amin", include_self=False)
        return hi, lo, torch.bincount(iv, minlength=U) > 0

    def opened(self, names: list) -> list:
        """`names`, with each variable that is defined by a table replaced by the variables it reads."""
        defs = {st.name: st for st in self.stmts if isinstance(st, Let)}
        out = []
        for nm in names:
            st = defs.get(nm)
            if st is not None and "}.get(" in st.expr:
                out += ["__pos" if r == "i" else r for r in sorted(_names(st)) if r in self.vars or r == "i"]
            else:
                out.append(nm)
        return list(dict.fromkeys(out))

    def derived(self, side: list, ucols: torch.Tensor, ax: str, exclude: list):
        """Pool variables (not in `exclude`) that are functions of the variables `side`, as leaves
        at axis `ax`, with their values on the rows ucols [U, len(side)] of side values."""
        if not side or len(ucols) > SEARCH_MAX:
            return [], torch.zeros(len(ucols), 0, dtype=torch.float64)
        gs = _joint([self.flat(nm)[self.tok] for nm in side])
        gfull, keys, _ = self.groups(side)
        rowkey = [tuple(_fmt(v) for v in r) for r in ucols.tolist()]
        out, cols = [], []
        for nm, v in self.vars.items():
            if nm in exclude or nm.startswith("_t") or nm == "__pos" and ax == "k" and "__pos" in side:
                continue
            if _r2(self.flat(nm)[self.tok].double()[:, None], gs) < 1 - 1e-9:
                continue
            if _r2(self.flat(nm).double()[:, None], gfull) < 1 - 1e-9:
                continue
            first = torch.full((len(keys),), len(gfull), dtype=torch.long)
            first.scatter_reduce_(0, gfull, torch.arange(len(gfull)), reduce="amin", include_self=True)
            val = torch.tensor(v.values, dtype=torch.float64)[self.flat(nm)[first]]
            lut = dict(zip(keys, val.tolist()))
            out.append(_leaf(nm, ax))
            cols.append(torch.tensor([lut[k_] for k_ in rowkey], dtype=torch.float64))
            if len(out) >= 6:
                break
        return out, (torch.stack(cols, 1) if cols else torch.zeros(len(ucols), 0, dtype=torch.float64))

    # ------------------------------------------------------------------------- MLP and readout
    def mlp(self, l: int) -> None:
        tl = self.tok_live
        cands = {nm: self.flat(nm)[tl] for nm in self.vars}
        Y = self.layers[l]["mlp"].reshape(self.B * self.n, -1)
        chosen, r2 = explain(Y[tl], cands)
        if self.layers[l].get("post") is not None:
            # what it leaves where it writes, when it overwrites a value: preferred only when that is
            # explained in full where the write is not, or by fewer variables
            Yp = self.layers[l]["post"].reshape(self.B * self.n, -1)
            ch, r2p = explain(Yp[tl], cands)
            if r2p >= R2_STOP and (r2 < R2_STOP or len(ch) < len(chosen)):
                Y, chosen, r2 = Yp, ch, r2p
        where = f"layer {l} MLP"
        if not chosen:
            self.steps.append(Step(where, [], r2, "(constant)"))
            return
        g, keys, cols = self.groups(chosen)
        lmask = self.live.repeat(self.B)
        gm = torch.bincount(g[lmask], minlength=len(keys)) > 0     # groups seen where they matter
        means = self.means(g, _compress(Y, 64), lmask)[gm]
        # one class per distinct output, ordered along the outputs' main direction
        scale = float(means.std(0).norm()) + 1e-12
        labels, reps = [], torch.zeros(len(means), means.shape[1], dtype=torch.float64)
        nrep = 0
        for m_ in means:  # leader clustering: join the first class within MERGE, else start one
            if nrep:
                near = torch.nonzero(torch.linalg.vector_norm(reps[:nrep] - m_, dim=1) < MERGE * scale)
                if len(near):
                    labels.append(int(near[0]))
                    continue
            reps[nrep] = m_
            labels.append(nrep)
            nrep += 1
        reps = list(reps[:nrep])
        if len(reps) <= 1:
            self.steps.append(Step(where, [_leaf(nm, "i") for nm in chosen], r2, "(constant)"))
            return
        if len(chosen) > 1 and len(reps) == len(means):  # one class per input combination: a re-encoding
            self.steps.append(Step(where, [_leaf(nm, "i") for nm in chosen], r2, "(re-encodes its inputs)"))
            return
        R_ = torch.stack(reps)
        u = torch.linalg.svd(R_ - R_.mean(0), full_matrices=False)[2][0]
        rank = torch.argsort(torch.argsort(R_ @ u))
        out = torch.zeros(len(keys), dtype=torch.float64)
        out[gm] = rank[torch.tensor(labels)].double()
        self.define(f"m{l}", chosen, g, keys, cols, out, where, r2, relabel=True, gmask=gm)

    def answer_vars(self, Yf: torch.Tensor, at: torch.Tensor, chosen: list) -> list | None:
        """At most MAX_VARS variables whose joint value gives the network's answer most often on every
        input of the task: every pair and triple when the pool is small, else a beam search. None
        unless they beat `chosen` by 0.001 or more. Among sets within 0.001 of the best, the one with
        the fewest joint values. (On sampled inputs a larger table always scores better in sample and
        worse out of it, so there the logits' fit stands.)"""
        both, nf = torch.cat([at, at]), len(at)
        tgt = Yf[both[nf:]].argmax(-1)
        fallback = int(Yf[both[:nf]].mean(0).argmax())
        cols = {nm: self.flat(nm)[both] for nm in self.vars}

        def score(names: tuple) -> tuple[float, int]:
            if not names:
                return float((tgt == fallback).double().mean()), 1
            g = _joint([cols[nm] for nm in names])
            gf, gt = g[:nf], g[nf:]
            G = int(g.max()) + 1
            ans = torch.zeros(G, Yf.shape[1], dtype=torch.float64).index_add_(0, gf, Yf[both[:nf]]).argmax(-1)
            seen = torch.bincount(gf, minlength=G) > 0
            pred = torch.where(seen[gt], ans[gt], torch.full_like(gt, fallback))
            return float((pred == tgt).double().mean()), G

        base = score(tuple(chosen))[0]
        if base >= 0.9999:
            return None
        names = sorted(cols)
        found = {(nm,): score((nm,)) for nm in names}
        k = len(names)
        upto = 3 if k * (k - 1) * (k - 2) / 6 <= 4000 else 2 if k * (k - 1) / 2 <= 4000 else 1
        for r in range(2, upto + 1):
            found.update({c: score(c) for c in itertools.combinations(names, r)})
        beam = sorted((c for c in found if len(c) == upto), key=lambda c: -found[c][0])[:16]
        for _ in range(upto, MAX_VARS):  # beyond what was searched in full: grow the best sets
            if not beam or found[beam[0]][0] >= 0.9999:
                break
            cand = {tuple(sorted(b + (nm,))) for b in beam for nm in names if nm not in b} - set(found)
            scored = {c: score(c) for c in cand}
            found.update(scored)
            beam = sorted(scored, key=lambda c: -scored[c][0])[:16]
        top = max(a for a, _ in found.values())
        if top < base + 1e-3:
            return None
        return list(min((c for c, (a, _) in found.items() if a >= top - 1e-3), key=lambda c: (found[c][1], len(c))))

    def readout(self) -> Program:
        allpos = self.spec.readout == "all"
        n, B = self.n, self.B
        Y = self.logits.double()
        if not allpos:  # the answer is read at the last token
            Y = Y[:, None, :].expand(B, n, Y.shape[-1])
        at = torch.arange(B * n) if allpos else torch.arange(B) * n + n - 1
        Yf = Y.reshape(B * n, -1)
        sel = at[torch.randperm(len(at), generator=torch.Generator().manual_seed(1))[:SEL_TOKENS]]
        chosen, r2 = explain(Yf[sel], {nm: self.flat(nm)[sel] for nm in self.vars})
        reg = self.spec.task_type != "dist"
        if not reg and self.whole:  # over every input: the variables that give the network's answer most often
            better = self.answer_vars(Yf, at, chosen)
            if better is not None:
                chosen = better
                r2 = _r2(Yf[sel], _joint([self.flat(nm)[sel] for nm in chosen]))
        if chosen and not reg:  # one variable that answers as faithfully is the simpler reading
            tgt = Yf[at].argmax(-1)

            def agree(names):
                g = _joint([self.flat(nm)[at] for nm in names])
                mean = torch.zeros(int(g.max()) + 1, Yf.shape[1], dtype=torch.float64).index_add_(0, g, Yf[at])
                return float((mean.argmax(-1)[g] == tgt).double().mean())
            base = agree(chosen)
            tol = min(1e-3, (1.0 - base) / 2)  # an exact readout stays exact
            one = [(self.vars[nm].card, nm) for nm in self.vars if agree([nm]) >= base - tol - 1e-12]
            if one and len(chosen) > 1:
                chosen = [min(one)[1]]
                r2 = _r2(Yf[sel], self.flat(chosen[0])[sel])
        lin = self.affine(Yf[at, 0], at, r2) if reg and self.nums else None
        if lin is not None:
            expr, r2, chosen = lin
            self.stmts.append(Let("out", expr))
        elif not chosen:
            m = Yf[at].mean(0)
            self.stmts.append(Let("out", str(_fmt(m[0]) if reg else int(m.argmax()))))
        else:
            g, keys, cols = self.groups(chosen)
            G = int(g.max()) + 1
            mask = torch.zeros(B * n, dtype=torch.bool)
            mask[at] = True
            mean = torch.zeros(G, Yf.shape[1], dtype=torch.float64).index_add_(0, g[mask], Yf[mask]) / \
                torch.bincount(g[mask], minlength=G).double().clamp_min(1)[:, None]
            out = mean[:, 0] if reg else mean.argmax(-1).double()
            seen = torch.bincount(g[mask], minlength=G) > 0
            idx = torch.nonzero(seen).squeeze(1)
            leaves = [_leaf(nm, "i") for nm in chosen]
            found = simplify(leaves, cols[idx], out[idx], n)
            expr = found[0] if found else None
            if expr is None and not reg:
                expr = self.inline(chosen, Yf, mask)  # read through opaque class variables
            if expr is None and not reg:
                expr = decide(leaves, cols[idx], out[idx], n)
            if expr is None:
                expr = _table_expr(chosen, ["i"] * len(chosen), {keys[gi]: float(out[gi]) for gi in idx.tolist()})
            self.stmts.append(Let("out", expr))
        self.steps.append(Step("readout", [_leaf(nm, "i") for nm in chosen], r2))
        return Program(self.task, n, self.stmts, (Seq if allpos else Value)("out[j]"), _fn_name(self.task, n))

    def affine(self, y: torch.Tensor, at: torch.Tensor, r2_cat: float):
        """A continuous answer as a linear combination of a few numerical variables (and a constant),
        when that explains more than the classes do. Variables are added greedily; coefficients
        are rounded to the coarsest of 1/2, 1/4, ..., 1/1024 that costs no fit, then to 4 places."""
        yc = y - y.mean()
        tot = max(float(yc @ yc), 1e-12)
        Z = {nm: t.reshape(-1)[at] for nm, t in self.nums.items()}

        def fit(names):
            A_ = torch.stack([Z[nm] for nm in names] + [torch.ones_like(y)], 1)
            coef = torch.linalg.lstsq(A_, y[:, None]).solution[:, 0]
            return 1.0 - float(((y - A_ @ coef) ** 2).sum()) / tot, coef

        chosen, r2 = [], 0.0
        while len(chosen) < MAX_VARS:
            best = max(((fit(chosen + [nm])[0], nm) for nm in Z if nm not in chosen), default=None)
            if best is None or best[0] < r2 + 1e-3:
                break
            r2, chosen = best[0], chosen + [best[1]]
            if r2 >= R2_STOP:
                break
        if not chosen or r2 < max(r2_cat + PAIR_GAIN, 0.5):
            return None
        _, coef = fit(chosen)
        A_ = torch.stack([Z[nm] for nm in chosen] + [torch.ones_like(y)], 1)
        sd = float(y.std())
        for step in [0.5 ** e for e in range(1, 11)]:  # the coarsest grid that keeps the fit
            c = torch.round(coef / step) * step
            if 1.0 - float(((y - A_ @ c) ** 2).sum()) / tot >= r2 - 1e-4:
                coef = c
                break
        else:
            coef = torch.round(coef * 1e4) / 1e4
        terms = []
        for nm, c in zip(chosen, coef[:-1].tolist()):
            if c == 0:
                continue
            t = _leaf(nm, "i") if c == 1 else f"{_fmt(abs(c))} * {_leaf(nm, 'i')}" if abs(c) != 1 else _leaf(nm, "i")
            terms.append(("- " if c < 0 else "+ ") + t)
        c0 = float(coef[-1])
        if abs(c0) >= 0.01 * sd:
            terms.append(("- " if c0 < 0 else "+ ") + str(_fmt(abs(round(c0, 4)))))
        expr = " ".join(terms).lstrip("+ ")
        expr = expr[2:] if expr.startswith("- ") is False and expr.startswith("+ ") else expr
        if expr.startswith("- "):
            expr = "-" + expr[2:]
        return expr, r2, chosen

    def inline(self, chosen: list, Yf: torch.Tensor, mask: torch.Tensor) -> str | None:
        """The answer as an expression or decision list over the inputs of any chosen class
        variable that is defined by a table, when those inputs determine it."""
        names = self.opened(chosen)
        if names == chosen or len(names) > MAX_VARS + 1:
            return None
        g, _keys, cols = self.groups(names)
        G = int(g.max()) + 1
        mean = torch.zeros(G, Yf.shape[1], dtype=torch.float64).index_add_(0, g[mask], Yf[mask])
        seen = torch.bincount(g[mask], minlength=G) > 0
        idx = torch.nonzero(seen).squeeze(1)
        out = mean.argmax(-1).double()
        if _r2(torch.nn.functional.one_hot(out[g[mask]].long()).double(), g[mask]) < 1 - 1e-9:
            return None
        leaves = [_leaf(nm, "i") for nm in names]
        found = simplify(leaves, cols[idx], out[idx], self.n)
        return found[0] if found else decide(leaves, cols[idx], out[idx], self.n)

    # ------------------------------------------------------------------------- the whole model
    def run(self) -> Decompiled:
        for l, lc in enumerate(self.layers):
            self.set_live(l == len(self.layers) - 1 and self.spec.readout != "all")
            for h in range(lc["heads"]):
                self.head(l, h)
            if lc["mlp"] is not None:
                self.mlp(l)
        prog = prune(self.readout())
        got = prog.run(self.x)
        if self.spec.task_type == "dist":
            agree = float((got == self.logits.argmax(-1)).double().mean())
        else:
            y = self.logits.squeeze(-1).double()
            agree = 1.0 - float(((got.double() - y) ** 2).mean().sqrt() / y.std())
        fid = "exact" if agree >= 0.9999 else ("behavioral" if agree >= 0.99 else "approximate")
        return Decompiled(prog, self.steps, agree, fid)


def _fn_name(task: str, n: int) -> str:
    nm = f"{task.replace('2nd_', 'second_')}_n{n}"
    return nm if nm.isidentifier() else "p_" + re.sub(r"\W", "_", nm)


_TABLE = re.compile(r"\{[^{}]*\}")


@functools.lru_cache(maxsize=4096)
def _reads(text: str) -> frozenset:
    """Names an expression reads. Table literals hold only numbers, so they are cut out first."""
    import ast
    return frozenset(nd.id for nd in ast.walk(ast.parse(_TABLE.sub("{}", text), mode="eval")) if isinstance(nd, ast.Name))


def _names(st) -> set:
    out = set()
    for attr in ("expr", "where", "of", "at"):
        if isinstance(getattr(st, attr, None), str):
            out |= _reads(getattr(st, attr))
    return out


def prune(prog: Program) -> Program:
    """Drop statements nothing downstream reads."""
    need = set(_reads(prog.ret.of))
    keep = []
    for st in reversed(prog.stmts):
        if st.name in need:
            keep.append(st)
            need |= _names(st)
    keep.reverse()
    return Program(prog.task, prog.n, keep, prog.ret, prog.name)


def decompile(model, task: str, n: int, **kw) -> Decompiled:
    return Decompiler(model, task, n, **kw).run()
