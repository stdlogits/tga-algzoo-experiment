"""Automatic decompilation of two-layer TGA models into programs (`program.py`).

The search follows the network's own shape. In a two-layer model, layer 0 gives every token some
context and layer 1 reads out at the last token, so the program is a few per-token variables, each
one select-and-aggregate away from the input, and then a return that picks tokens by those
variables.

1. Variables. A grammar of candidate statements (counts, extremes, means and positional gathers
   under comparisons between a key and the query, and their comparisons with the token's own
   value) is evaluated on the inputs. A candidate is judged by what layer 0 passes on: layer 0's
   whole write at each token is replaced by its mean over the tokens that share the token's
   position, a fine bin of its own value, and the candidate's value, and the rest of the network
   runs on. If the answers survive, layer 0's output depends on its context only through that
   variable. The simplest candidate within `TOL` of the best is kept.
2. Return. With the variable as a token type, the network's answers are read as a preference
   over types (dist tasks), or as an average of the value over a set of types (scalar tasks).
   Candidate returns are scored by agreement with the network, and the simplest within `TOL` of
   the best is kept.
3. Notes. Each statement is annotated with the units that carry it: layer 0's OV and MLP units
   whose activation the variable explains beyond position and value, how soft layer 0's attention
   is, and how much of the readout's attention lands on the token the program points to.

The program is then checked end to end against the network and against the task. Discrete inputs
(`longest_cycle`) use `decompile_discrete`, which reads layer 0 as pointer following over the
token's own value and reads the answer as a table over a bag of node types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .models import TGATransformer
from .program import Average, Count, Decide, Gather, Let, Point, Program, Reduce, Sum
from .tasks import enumerate_discrete, get_task, sample_batch, step_generator

TOL = 0.005          # simplest candidate within this of the best
X_BINS = 64          # bins of a token's own value when conditioning layer 0's write
NUM_BINS = 16        # bins of a numeric candidate variable
MATCH = 0.97         # program-network agreement for a matching program
SUFFICIENT = 0.97    # layer-0 sufficiency of the program's variable
RULE_SAMPLES = 16_384  # inputs for fitting, pruning and choosing returns
BROADCAST = 2.5      # layer 0 broadcasts an extreme: weight on it from the far half of queries, × uniform
SUFF_BAND = 0.01     # among matching programs, those whose variable is this close to the most sufficient
FIT_BAND = 0.02      # ... then those whose variable explains layer 0's units about as well as the best
TOKENS = {"all": slice(None), "values": slice(0, -1), "readout": slice(-1, None)}


# ------------------------------------------------------------------------------------------ the network
@torch.no_grad()
def layer0(model: TGATransformer, x: torch.Tensor):
    """Embedding and layer 0's whole write (attention and MLP) at every token."""
    emb = model._embed_inputs(x)
    h1 = model.blocks[0](emb)
    return emb, h1 - emb


@torch.no_grad()
def tail(model: TGATransformer, h: torch.Tensor) -> torch.Tensor:
    """Layer 1 and the readout from the residual after layer 0."""
    return model.unembed(model.final_norm(model.blocks[1](h, last_only=True)[:, 0]))


@torch.no_grad()
def readout_attention(model: TGATransformer, h: torch.Tensor) -> torch.Tensor:
    """Layer 1's attention from the readout (last) token, [B, n], first head."""
    a = model.blocks[-1].attn
    z = model.blocks[-1].pre_attn_norm(h)
    B, T, _ = z.shape
    dh = a.head_dim
    q = a.q_proj(z[:, -1:]).view(B, 1, a.n_heads, dh)[:, :, 0]
    k = a.k_proj(z).view(B, T, a.n_kv_heads, dh)[:, :, 0]
    q = torch.nn.functional.rms_norm(torch.nn.functional.silu(q), (dh,), None, a.eps) * a.q_norm[0]
    k = torch.nn.functional.rms_norm(torch.nn.functional.silu(k), (dh,), None, a.eps)
    return ((q @ k.transpose(1, 2))[:, 0] / math.sqrt(dh)).softmax(-1)


def _qbin(v: torch.Tensor, nb: int) -> torch.Tensor:
    v = v.float()
    flat = v.flatten()
    sample = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:200_000]]
    qs = torch.quantile(sample, torch.linspace(0, 1, nb + 1)[1:-1]).contiguous()
    return torch.bucketize(v.contiguous(), qs)


def _codes(v: torch.Tensor) -> torch.Tensor:
    """Small integer codes for a variable: its values if discrete, else quantile bins."""
    if v.dtype in (torch.bool, torch.long, torch.int32, torch.int64):
        _, inv = torch.unique(v.long(), return_inverse=True)
        return inv
    finite = torch.where(torch.isfinite(v), v, torch.sign(v) * 1e3)
    return _qbin(finite, NUM_BINS)


def _loo_means(w: torch.Tensor, groups: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's mean of w over the other tokens in its group (leave one out), and whether there
    were any. Leaving the token out keeps a fine group from handing back the token's own write."""
    B, n, d = w.shape
    flat = w.reshape(B * n, d)
    _, inv = torch.unique(groups.flatten(), return_inverse=True)
    sums = torch.zeros(int(inv.max()) + 1, d).index_add_(0, inv, flat)
    cnt = torch.bincount(inv)[inv]
    loo = (sums[inv] - flat) / (cnt - 1).clamp_min(1)[:, None].float()
    return loo.reshape(B, n, d), (cnt >= 2).reshape(B, n)


def _levels(c: "Candidate | None") -> float:
    """How many values a candidate's view keeps (coarser views claim more: layer 1 needs only them)."""
    if c is None or c.coarse is None or c.coarse[0] == "self":
        return math.inf
    return 2 if c.coarse[0] == "is" else c.coarse[1] + 1


def _own(c: "Candidate", v: torch.Tensor) -> torch.Tensor:
    """The values a candidate conditions on: its view, or a position variable's raw position."""
    return c.view(v) if c.coarse is not None and c.coarse[0] != "self" else v


def _combine(*codes: torch.Tensor) -> torch.Tensor:
    g = torch.zeros_like(codes[0])
    for c in codes:
        g = g * (int(c.max()) + 1) + c
    return g


@dataclass
class Probe:
    """A network, a sample, and its answers, for scoring candidate programs and variables."""

    model: TGATransformer
    x: torch.Tensor
    y: torch.Tensor
    scalar: bool
    emb: torch.Tensor = field(init=False)
    w0: torch.Tensor = field(init=False)
    out: torch.Tensor = field(init=False)
    answer: torch.Tensor = field(init=False)
    base_codes: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.emb, self.w0 = layer0(self.model, self.x)
        self.out = tail(self.model, self.emb + self.w0)
        self.attn = readout_attention(self.model, self.emb + self.w0)
        self.answer = self.out[:, 0] if self.scalar else self.out.argmax(-1)
        B, n = self.x.shape
        pos = torch.arange(n).expand(B, n)
        self.base_codes = _combine(pos, _qbin(self.x, X_BINS)) if self.x.is_floating_point() else _combine(pos, self.x)
        pm, _ = _loo_means(self.w0, pos)
        bm, ok = _loo_means(self.w0, self.base_codes)
        self.base_mean = torch.where(ok[..., None], bm, pm)  # a token alone in its cell falls back to its position

    def agree(self, other: torch.Tensor) -> float:
        """Agreement of answers (or of raw outputs) with the network's: share of equal answers, or
        1 - RMSE / sd for a scalar task."""
        if self.scalar:
            o = other[:, 0] if other.dim() == 2 else other
            return float(1 - ((o.float() - self.answer) ** 2).mean().sqrt() / self.answer.std())
        o = other.argmax(-1) if other.dim() == 2 else other
        return float((o == self.answer).float().mean())

    def sufficiency(self, *variables: torch.Tensor, at: str = "all") -> float:
        """How much survives when layer 0's write is replaced by its mean given (position, own value,
        variables), in the units of `agree`: at every token, at the value tokens (all but the last), or
        at the readout token alone. Means leave the token out; a token alone in its cell gets its
        (position, value) mean."""
        if variables:
            m, ok = _loo_means(self.w0, _combine(self.base_codes, *[_codes(v) for v in variables]))
            m = torch.where(ok[..., None], m, self.base_mean)
        else:
            m = self.base_mean
        w = self.w0.clone()
        w[:, TOKENS[at]] = m[:, TOKENS[at]]
        return self.agree(tail(self.model, self.emb + w))


# ------------------------------------------------------------------------------------------ candidate grammar
@dataclass
class Candidate:
    stmts: list
    var: str
    cost: float
    family: str = ""
    coarse: tuple | None = None  # ("is", t) or ("cap", t): a coarser view of `var`; ("self",) for a position

    @property
    def label(self) -> str:
        if self.coarse is None or self.coarse[0] == "self":
            return self.var
        kind, t = self.coarse
        return f"{self.var} == {t}" if kind == "is" else f"min({self.var}, {t})"

    def view(self, v: torch.Tensor) -> torch.Tensor:
        """The token types the return reads (a position variable: whether it points at the token itself)."""
        if self.coarse is None:
            return v
        if self.coarse[0] == "self":
            return (v == torch.arange(v.shape[-1], device=v.device)).long()
        kind, t = self.coarse
        return (v == t).long() if kind == "is" else v.clamp(max=t)

    def cond(self, t: int, j: str = "j") -> str:
        """The condition 'this token's type is t', written over the parent variable."""
        v = f"{self.var}[{j}]"
        if self.coarse is None:
            return f"{v} == {t}"
        if self.coarse[0] == "self":
            return f"{v} == {j}" if t == 1 else f"{v} != {j}"
        kind, c = self.coarse
        if kind == "is":
            return f"{v} == {c}" if t == 1 else f"{v} != {c}"
        return f"{v} == {t}" if t < c else f"{v} >= {c}"

    def expr(self, j: str = "j") -> str:
        v = f"{self.var}[{j}]"
        if self.coarse is None:
            return v
        if self.coarse[0] == "self":
            return f"int({v} == {j})"
        kind, c = self.coarse
        return f"int({v} == {c})" if kind == "is" else f"min({v}, {c})"


def continuous_library(n: int) -> list[Candidate]:
    """Per-token variables one select-and-aggregate away from real-valued inputs."""
    C = []
    for name, where, fam in (
        ("above", "x[k] > x[i]", "count"),
        ("above_before", "k < i and x[k] > x[i]", "count"),
        ("above_after", "k > i and x[k] > x[i]", "count"),
    ):
        C.append(Candidate([Count(name, where)], name, n, fam))
    reds = (
        ("top", "max", "x[k]", "True", 0.0),
        ("bottom", "min", "x[k]", "True", 0.0),
        ("avg", "mean", "x[k]", "True", 0.0),
        ("top_other", "max", "x[k]", "k != i", 0.0),
        ("next_up", "min", "x[k]", "x[k] > x[i]", 9.0),
        ("next_down", "max", "x[k]", "x[k] < x[i]", -9.0),
        ("avg_above", "mean", "x[k]", "x[k] > x[i]", 0.0),
        ("avg_below", "mean", "x[k]", "x[k] < x[i]", 0.0),
    )
    for name, how, of, where, default in reds:
        r = Reduce(name, how, of, where, default)
        C.append(Candidate([r], name, NUM_BINS + 2, "reduce"))
    cmp = {"top": "x[i] >= top[i]", "bottom": "x[i] <= bottom[i]", "avg": "x[i] > avg[i]",
           "top_other": "x[i] > top_other[i]", "next_up": "next_up[i] - x[i] < 0.5", "next_down": "x[i] - next_down[i] < 0.5"}
    for name, how, of, where, default in reds:
        if name in cmp:
            C.append(Candidate([Reduce(name, how, of, where, default), Let(f"{name}_cmp", cmp[name])],
                               f"{name}_cmp", 2 + 2, "compare"))
    for name, how in (("top_at", "argmax"), ("bottom_at", "argmin")):  # where the extreme sits
        C.append(Candidate([Reduce(name, how, "x[k]")], name, n + 2, "position", ("self",)))
    for s in range(1, n):
        g = Gather(f"x_plus{s}", "x", f"(i + {s}) % n")
        C.append(Candidate([g], g.name, NUM_BINS + 4, "gather"))
        C.append(Candidate([g, Let(f"up_plus{s}", f"x_plus{s}[i] > x[i]")], f"up_plus{s}", 2 + 4, "gather"))
    return C


@torch.no_grad()
def pointer_candidates(model: TGATransformer, x: torch.Tensor, min_weight: float = 0.8,
                       set_weight: float = 0.12, cover: float = 0.9) -> list[Candidate]:
    """Positional selections read off layer 0's attention. If every query position puts most of
    its weight on one fixed key position, the token reads x there (a pointer). If every query
    position puts nearly all its weight on a fixed set of key positions, smaller than the whole
    sequence, the token reduces x over that set (max, min or mean)."""
    _, cache = model.forward_with_cache(x[:4096])
    A = cache.layers[0].attn_weights[:, 0].mean(0)  # [query, key]
    n = A.shape[0]
    out = []
    w, at = A.max(-1)
    if float(w.min()) >= min_weight:
        table = "{" + ", ".join(f"{i}: {int(a)}" for i, a in enumerate(at)) + "}"
        g = Gather("pointed", "x", f"{table}[i]")
        out += [Candidate([g], "pointed", NUM_BINS + 2, "pointer"),
                Candidate([g, Let("pointed_up", "pointed[i] > x[i]")], "pointed_up", 2 + 2, "pointer")]
    sets = [tuple(int(k) for k in torch.nonzero(A[i] >= set_weight)[:, 0]) for i in range(n)]
    covered = all(float(A[i, list(S)].sum()) >= cover for i, S in enumerate(sets) if S)
    if covered and all(0 < len(S) < n for S in sets) and any(len(S) > 1 for S in sets):
        groups: dict = {}
        for i, S in enumerate(sets):
            groups.setdefault(S, []).append(i)
        where = " or ".join(f"(i in {tuple(Q)} and k in {S})" if len(groups) > 1 else f"k in {S}" for S, Q in groups.items())
        for how in ("max", "min", "mean"):
            r = Reduce(f"partner_{how}", how, "x[k]", where)
            out += [Candidate([r], r.name, NUM_BINS + 3, "partners"),
                    Candidate([r, Let(f"partner_{how}_up", f"partner_{how}[i] > x[i]")], f"partner_{how}_up", 2 + 3, "partners")]
    return out


def coarsenings(cand: Candidate, values: torch.Tensor) -> list[Candidate]:
    """Coarser views of a discrete variable: one value against the rest, or capped."""
    vals = sorted(int(v) for v in torch.unique(values))
    out = [Candidate(cand.stmts, cand.var, 2 + 0.5, "coarse", ("is", t)) for t in vals]
    out += [Candidate(cand.stmts, cand.var, t + 1.5, "coarse", ("cap", t)) for t in vals[1:-1]]
    return out


# ------------------------------------------------------------------------------------------ returns
@dataclass
class Family:
    """One group of terms in a scoring rule: a one-hot over labels (printed as a lookup table) or
    a single numeric term (printed as a coefficient times its code)."""

    name: str
    cols: torch.Tensor           # [B, n, m]
    code: str                    # e.g. "{}[above[j]]", "{}[j] * x[j]", "x[j]"
    labels: list | None = None   # dict keys for one-hot families


def _families(cand: Candidate | None, parent: torch.Tensor | None, x: torch.Tensor) -> list[Family]:
    B, n = x.shape
    pos = torch.arange(n).expand(B, n)
    pos_oh = torch.nn.functional.one_hot(pos, n).float()
    xl = x[:, -1:].expand(B, n)
    fams = [Family("x", x[..., None], "x[j]"), Family("x²", x[..., None] ** 2, "x[j] ** 2"),
            Family("x > x[n-1]", (x > xl).float()[..., None], "(x[j] > x[n - 1])"),
            Family("position", pos_oh, "{}[j]", list(range(n))),
            Family("position·x", pos_oh * x[..., None], "{}[j] * x[j]", list(range(n)))]
    if cand is None:
        return fams
    if parent.is_floating_point():
        v = parent.clamp(-9, 9)
        vl = v[:, -1:].expand(B, n)
        e = f"{cand.var}[j]"
        fams += [Family(cand.var, v[..., None], e), Family(f"x > {cand.var}", (x > v).float()[..., None], f"(x[j] > {e})"),
                 Family(f"x·{cand.var}", (x * v)[..., None], f"x[j] * {e}"),
                 Family(f"{cand.var} > x[n-1]", (v > xl).float()[..., None], f"({e} > x[n - 1])"),
                 Family(f"x > {cand.var}[n-1]", (x > vl).float()[..., None], f"(x[j] > {cand.var}[n - 1])")]
        return fams
    types = cand.view(parent).long()
    labels = sorted(int(t) for t in torch.unique(types))
    oh = (types[..., None] == torch.tensor(labels)).float()
    e = cand.expr()
    fams += [Family(cand.label, oh, "{}[" + e + "]", labels), Family(f"{cand.label}·x", oh * x[..., None], "{}[" + e + "] * x[j]", labels)]
    if len(labels) <= 6:
        pairs = [(a, b) for a in labels for b in labels]
        tl = types[:, -1:].expand(B, n)
        pair_oh = torch.stack([((types == a) & (tl == b)).float() for a, b in pairs], -1)
        fams.append(Family(f"({cand.label}, at n-1)", pair_oh, "{}[(" + e + ", " + cand.expr("n - 1") + ")]", pairs))
    return fams


def _design(fams: list[Family]) -> torch.Tensor:
    return torch.cat([f.cols for f in fams], -1)


def _fit_choice(F: torch.Tensor, answer: torch.Tensor, l2: float = 1e-4) -> torch.Tensor:
    """Conditional logit: P(answer = j) ∝ exp(F_j · w), fit to the network's answers."""
    mu, sd = F.mean((0, 1)), F.std((0, 1)).clamp_min(1e-6)
    Z = (F - mu) / sd
    w = torch.zeros(F.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z @ w, answer) + l2 * w.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return (w.detach() / sd)


def _fit_sum(F: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
    """Least squares: answer ≈ Σ_j F_j · w."""
    G = F.sum(1)
    return torch.linalg.lstsq(G, answer[:, None]).solution[:, 0]


def _num(w: float) -> str:
    return f"{w:.2g}" if abs(w) >= 0.01 else "0"


def _rule_code(fams: list[Family], w: torch.Tensor) -> str:
    parts, o = [], 0
    for f in fams:
        m = f.cols.shape[-1]
        ww = w[o:o + m].tolist()
        o += m
        if f.labels is not None:
            table = "{" + ", ".join(f"{lab}: {_num(v)}" for lab, v in zip(f.labels, ww)) + "}"
            parts.append(f.code.format(table))
        else:
            parts.append(f"{_num(ww[0])} * {f.code}")
    return " + ".join(parts) if parts else "0"


def _rounded(w: torch.Tensor) -> torch.Tensor:
    return torch.tensor([float(_num(v)) for v in w.tolist()])


def _rule_returns(cand, parent, x, answer, scalar: bool, judge) -> list[tuple[object, float]]:
    """Scoring rules over families of token features, pruned family by family while the
    network's answers hold (`judge` scores a return on held-out inputs)."""
    fams = _families(cand, parent, x)
    make = (lambda code: Sum(code)) if scalar else (lambda code: Point(code))
    fit = _fit_sum if scalar else _fit_choice

    def build(fs):
        w = _rounded(fit(_design(fs), answer))
        r = make(_rule_code(fs, w))
        return r, judge(r)

    cur = list(fams)
    r, a = build(cur)
    out = [(r, sum(f.cols.shape[-1] for f in cur))]
    full = a
    while len(cur) > 1:
        trials = [(build([f for f in cur if f is not g]), g) for g in cur]
        (r2, a2), g = max(trials, key=lambda t: t[0][1])
        if a2 < full - TOL:
            break
        cur = [f for f in cur if f is not g]
        out.append((r2, sum(f.cols.shape[-1] for f in cur)))
    return out


def _simple_returns(cand: Candidate, types: torch.Tensor, x: torch.Tensor, answer: torch.Tensor, scalar: bool):
    """The cheapest returns: the one token of the winning type, or the mean value over a few types."""
    vals = sorted(int(v) for v in torch.unique(types))
    if not scalar:
        ans_t = types.gather(1, answer[:, None])[:, 0]
        win = max(vals, key=lambda t: (ans_t == t).float().mean().item())
        out = [(Point(cand.cond(win)), 1.0)]
        if (types == win).sum(-1).float().mean() > 1.01:  # often several tokens of that type: break the tie by value
            out += [(Point(f"({cand.cond(win)}, x[j])"), 2.0), (Point(f"({cand.cond(win)}, -x[j])"), 2.0)]
        return out
    feats = []
    for t in vals:
        m = (types == t).float()
        feats.append((m * x).sum(-1) / m.sum(-1).clamp_min(1))
    coef = torch.linalg.lstsq(torch.stack(feats, -1), answer[:, None]).solution[:, 0]
    order = sorted(range(len(vals)), key=lambda i: -coef[i].item())
    out = []
    for size in (1, 2, 3):
        S = tuple(sorted(vals[i] for i in order[:size]))
        where = f"{cand.var}[j] in {S}" if (cand.coarse is None and size > 1) else " or ".join(cand.cond(t) for t in S)
        out.append((Average("x[j]", where), float(size)))
    return out


# ------------------------------------------------------------------------------------------ decompile
@dataclass
class Decompilation:
    program: Program
    report: dict


def _r2(target: torch.Tensor, codes: torch.Tensor) -> float:
    t = target.flatten().float()
    _, inv = torch.unique(codes.flatten(), return_inverse=True)
    sums = torch.zeros(int(inv.max()) + 1).index_add_(0, inv, t)
    cnt = torch.bincount(inv).clamp_min(1).float()
    resid = t - (sums / cnt)[inv]
    return float(1 - resid.pow(2).mean() / t.var().clamp_min(1e-12))


@torch.no_grad()
def layer0_units(model: TGATransformer, x: torch.Tensor) -> torch.Tensor:
    """Layer 0's OV and MLP unit activations, [B, n, units]."""
    _, cache = model.forward_with_cache(x)
    l0 = cache.layers[0]
    return torch.cat([l0.ov_units] + ([l0.mlp_units] if l0.mlp_units is not None else []), -1)


def unit_fit(U: torch.Tensor, base_codes: torch.Tensor, var: torch.Tensor | None = None) -> float:
    """How much of layer 0's unit activity (all units, variance-weighted) position, value and the
    variable explain: 1 - residual / total, with leave-one-out cell means. Sufficiency asks whether
    layer 1 needs no more than the variable; this asks whether layer 0's units compute it."""
    B, n, _ = U.shape
    pm, _ = _loo_means(U, torch.arange(n).expand(B, n))
    m, ok = _loo_means(U, base_codes)
    m = torch.where(ok[..., None], m, pm)
    if var is not None:
        vm, ok = _loo_means(U, _combine(base_codes, _codes(var)))
        m = torch.where(ok[..., None], vm, m)
    return float(1 - (U - m).pow(2).sum() / (U - U.mean((0, 1))).pow(2).sum().clamp_min(1e-12))


@torch.no_grad()
def unit_notes(model: TGATransformer, x: torch.Tensor, base_codes: torch.Tensor, var: torch.Tensor | None) -> dict:
    """Which of layer 0's units carry the variable, and how layer 0 and the readout attend."""
    _, cache = model.forward_with_cache(x)
    n = x.shape[1]
    vc = _combine(base_codes, _codes(var)) if var is not None else base_codes
    l0 = cache.layers[0]
    units = {}
    sources = [("OV", l0.ov_units)] + ([("MLP", l0.mlp_units)] if l0.mlp_units is not None else [])
    for kind, U in sources:
        for i in range(U.shape[-1]):
            u = U[..., i]
            units[f"{kind} {i}"] = (_r2(u, base_codes), _r2(u, vc), float(u.std()))
    A0 = l0.attn_weights[:, 0]
    ent0 = float(-(A0.clamp_min(1e-12).log() * A0).sum(-1).mean() / math.log(n))
    L1 = cache.layers[-1]
    A1 = L1.attn_weights[:, 0, -1]
    # each key token's vote: its share of the readout's attention output, through W_o, the final norm
    # (at its actual scale) and the unembedding
    blk = model.blocks[-1]
    h_last = L1.resid_out[:, -1]
    scale = model.final_norm.weight / h_last.pow(2).mean(-1, keepdim=True).add(model.cfg.eps).sqrt()
    H, D = L1.v.shape[2], L1.v.shape[3]
    Aall = L1.attn_weights[:, :, -1]                                     # [B, H, T]
    per = torch.cat([L1.attn_gate[:, -1, None, h * D:(h + 1) * D] * Aall[:, h, :, None] * L1.v[:, :, h]
                     for h in range(H)], -1)                             # [B, T, d]: each key's gated share
    votes = (per @ blk.attn.o_proj.weight.T * scale[:, None, :]) @ model.unembed.weight.T  # [B, T, out]
    h_in = cache.layers[-2].resid_out[:, -1]
    parts = {"attention": L1.resid_mid[:, -1] - h_in, "MLP": L1.resid_out[:, -1] - L1.resid_mid[:, -1], "residual": h_in}
    logits = {k: (v * scale) @ model.unembed.weight.T for k, v in parts.items()}  # [B, out] each; they sum to the logits
    return {"units": units, "l0_entropy": ent0,
            "readout_attn": A1, "votes": votes, "logits": logits}


@torch.no_grad()
def broadcast(model: TGATransformer, x: torch.Tensor) -> dict[str, float]:
    """Whether layer 0 sends every token the largest (or smallest) value: the weight on it from the
    queries in the far half of the ranks, in multiples of uniform. A counting layer 0 attends by
    similarity of value, so its weight on the max falls with the query's rank; a broadcasting one
    gives the max the same large weight from every query."""
    _, cache = model.forward_with_cache(x)
    A0 = cache.layers[0].attn_weights[:, 0]
    n = x.shape[1]
    rank = (x[:, None, :] > x[:, :, None]).sum(-1)
    wmax = A0.gather(2, x.argmax(-1)[:, None, None].expand(-1, n, 1))[..., 0]
    wmin = A0.gather(2, x.argmin(-1)[:, None, None].expand(-1, n, 1))[..., 0]
    return {"max": float(wmax[rank >= n / 2].mean()) * n, "min": float(wmin[rank < n / 2].mean()) * n}


def _readout_note(notes: dict, pick: torch.Tensor, n: int) -> str:
    """Where the readout's answer comes from: the chosen token's own vote (selection by attention),
    or the other tokens' votes (selection in the values)."""
    A1, V = notes["readout_attn"], notes["votes"]
    if V.shape[-1] != n:
        return ""
    B = len(pick)
    sel = V.gather(2, pick[:, None, None].expand(-1, n, 1))[..., 0]           # [B, T] each key's vote for the answer
    margin = sel - (V.sum(-1) - sel) / (n - 1)
    own_tok = torch.zeros(B, n, dtype=torch.bool)
    own_tok[torch.arange(B), pick] = True
    m_self, m_other = float(margin[own_tok].mean()), float(margin[~own_tok].view(B, n - 1).sum(-1).mean())
    tot = m_self + m_other
    if tot <= 0:
        return ""
    share = m_self / tot
    if share > 1.0:
        return "; its value votes for its own position (the other tokens' votes net slightly against it)"
    if share >= 0.6:
        return f"; its value votes for its own position ({share:.0%} of attention's margin)"
    own = V.gather(2, torch.arange(n)[None, :, None].expand(B, n, 1))[..., 0]
    own_m = own - (V.sum(-1) - own) / (n - 1)
    against = float(own_m[~own_tok].mean()) < 0
    how = "each votes against its own position" if against else "they vote against other positions"
    return f"; the other tokens decide it: {how} (the chosen token's own vote is {max(share, 0):.0%} of attention's margin)"


def _margin_note(notes: dict, pick: torch.Tensor) -> str:
    """The answer's logit margin over the other answers, split into layer 1's attention, layer 1's MLP,
    and the readout token's residual from layer 0 (embedding and layer 0's write)."""
    def margin(L):
        sel = L.gather(1, pick[:, None])[:, 0]
        return float((sel - (L.sum(-1) - sel) / (L.shape[-1] - 1)).mean())
    m = {k: margin(L) for k, L in notes["logits"].items()}
    if abs(m["MLP"]) < 1e-6 and abs(m["residual"]) < 0.05 * abs(m["attention"]):
        return ""
    mlp = f", {m['MLP']:+.1f} from its MLP" if abs(m["MLP"]) > 1e-6 else ""
    return (f"\nthe answer's logit margin, {sum(m.values()):.1f}: {m['attention']:+.1f} from layer 1's attention{mlp}, "
            f"{m['residual']:+.1f} from the readout token's own residual")


@torch.no_grad()
def decompile(model: TGATransformer, cfg, *, n_samples: int = 65_536, seed: int = 0) -> Decompilation:
    """Decompile a two-layer TGA model on a continuous-input task into a program."""
    spec = get_task(cfg.task)
    if cfg.n_layers != 2:
        raise ValueError(f"decompile reads two-layer models (this one has {cfg.n_layers})")
    if spec.input_type != "continuous":
        return decompile_discrete(model, cfg, seed=seed)
    n = cfg.seq_len
    scalar = spec.task_type == "scalar"
    x, y = sample_batch(cfg.task, n, n_samples, generator=step_generator(10_000 + seed, 0))
    pr = Probe(model, x, y, scalar)
    hold_x, hold_y = sample_batch(cfg.task, n, n_samples, generator=step_generator(20_000 + seed, 0))
    hold = Probe(model, hold_x, hold_y, scalar)

    # 1. what layer 0 passes on to the other tokens' keys and values (the readout token's own state
    #    is checked separately below)
    floor = pr.sufficiency()
    floor_v = pr.sufficiency(at="values")
    bc = broadcast(model, x[:16384])
    sends = [e for e in ("max", "min") if bc[e] >= BROADCAST]
    scored = []
    for c in continuous_library(n) + pointer_candidates(model, x):
        v = Program(cfg.task, n, c.stmts).trace(x)[c.var]
        scored.append((pr.sufficiency(v, at="values"), c, v))
    scored.sort(key=lambda t: -t[0])
    extra = []
    for _, c, v in [t for t in scored if not t[2].is_floating_point() and t[1].coarse is None][:3]:
        if int(v.max()) <= 16:
            for cc in coarsenings(c, v):
                extra.append((pr.sufficiency(cc.view(v), at="values"), cc, v))
    scored = sorted(scored + extra, key=lambda t: -t[0])

    # 2. programs: a few of the most sufficient variables (and none), each with its returns
    picks, seen = [], set()
    for sv, c, v in scored:  # the most sufficient variable of each parent, then the next few parents
        if c.var in seen or len(picks) >= 6:
            continue
        seen.add(c.var)
        for sv2, c2, v2 in scored:  # its best view (coarse or not) within TOL comes along too
            if c2.var == c.var and sv2 >= sv - TOL:
                picks.append((sv2, c2, v2))
    progs = []

    sub = slice(0, RULE_SAMPLES)
    hold_sub = Probe(model, hold_x[sub], hold_y[sub], scalar)

    def judge_for(stmts, probe):
        def judge(r):
            return probe.agree(Program(cfg.task, n, [*stmts], r).run(probe.x))
        return judge

    # the cheap returns of every discrete variable: a variable layer 0 passes in a form the
    # sufficiency test can't see (a soft code spread over tokens) can still give the right program
    simple_best = {}
    for sv, c, v in scored:
        if v.is_floating_point():
            continue
        for r, cost in _simple_returns(c, c.view(v).long(), x, pr.answer, scalar):
            a = judge_for(c.stmts, hold_sub)(r)
            progs.append((a, sv, cost + len(c.stmts), Program(cfg.task, n, [*c.stmts], r), c, v))
            simple_best[c.label] = max(simple_best.get(c.label, 0.0), a)
    for sv, c, v in picks + [(floor_v, None, None)]:
        stmts = c.stmts if c is not None else []
        if c is not None and simple_best.get(c.label, 0.0) >= MATCH:
            continue
        rules = _rule_returns(c, v[sub] if v is not None else None, x[sub], pr.answer[sub], scalar, judge_for(stmts, hold_sub))
        for r, cost in rules:
            progs.append((judge_for(stmts, hold_sub)(r), sv, cost + len(stmts), Program(cfg.task, n, [*stmts], r), c, v))
    top = max(p[0] for p in progs)
    # among the programs that match the network about as well as the best: those whose variable is
    # about as sufficient as the best one's (layer 1 needs no more), then those whose variable best
    # explains layer 0's units (layer 0 computes it; a view shares its parent's fit), then the
    # cheapest, then the coarsest view (the sharpest claim about what layer 1 needs)
    close = [p for p in progs if p[0] >= top - TOL]
    best_s = max(p[1] for p in close)
    close = [p for p in close if p[1] >= best_s - SUFF_BAND]
    sub = slice(0, 16384)
    U0 = layer0_units(model, x[sub])
    fits = {}
    for p in close:
        var = p[4].var if p[4] is not None else None
        if var not in fits:
            fits[var] = unit_fit(U0, pr.base_codes[sub], p[5][sub] if p[4] is not None else None)
    best_f = max(fits.values())
    agree, suff, _, prog, cand, parent = min(close, key=lambda p: (fits[p[4].var if p[4] is not None else None] < best_f - FIT_BAND,
                                                                   p[2], _levels(p[4]), -p[1]))
    fit = {"chosen": fits[cand.var if cand is not None else None], "base": unit_fit(U0, pr.base_codes[sub])}
    agree = hold.agree(prog.run(hold_x))  # judged on a subset; reported on every held-out input

    # 3. checks on held-out inputs
    p_out = prog.run(hold_x)
    if scalar:
        prog_task = float(((p_out - hold_y) ** 2).mean().sqrt())
        net_task = float(((hold.answer - hold_y) ** 2).mean().sqrt())
        prog_net = float(((p_out - hold.answer) ** 2).mean().sqrt())
    else:
        prog_task = float((p_out == hold_y).float().mean())
        net_task = float((hold.answer == hold_y).float().mean())
        prog_net = agree
        # where the program and the network disagree: how often their picks are neighbours in rank
        diff = p_out != hold.answer
        rank = (hold_x[:, None, :] > hold_x[:, :, None]).sum(-1)
        rp, rn = rank.gather(1, p_out[:, None])[:, 0], rank.gather(1, hold.answer[:, None])[:, 0]
        near_miss = float(((rp - rn).abs() == 1)[diff].float().mean()) if diff.any() else None
    second = None
    if cand is not None:
        v_hold = Program(cfg.task, n, cand.stmts).trace(hold_x)[cand.var]
        own = cand.view(v_hold) if not v_hold.is_floating_point() and cand.coarse != ("self",) else v_hold
        suff_hold = hold.sufficiency(own)
        by_tokens = {at: hold.sufficiency(own, at=at) for at in ("values", "readout")}
        # what else layer 0 passes on: the best second variable from a different parent
        others, seen2 = [], {cand.var}
        for _, c2, _ in scored:
            if c2.var not in seen2 and c2.coarse is None:
                seen2.add(c2.var)
                others.append(c2)
            if len(others) >= 8:
                break
        pair = []
        for c2 in others:
            v2 = Program(cfg.task, n, c2.stmts).trace(hold_x)[c2.var]
            pair.append((hold.sufficiency(own, v2), c2.label))
        if pair:
            second = max(pair)
    else:
        suff_hold = hold.sufficiency()
        by_tokens = {at: hold.sufficiency(at=at) for at in ("values", "readout")}
    floor_tokens = {at: hold.sufficiency(at=at) for at in ("values", "readout")}

    # 4. notes: the units that carry the variable, and where the readout looks
    sub = slice(0, 16384)
    notes = unit_notes(model, x[sub], pr.base_codes[sub], parent[sub] if parent is not None else None)
    if sends:
        e = sends[0]
        soft = (f"every token puts {bc[e] / n:.2f} of its weight on the {'largest' if e == 'max' else 'smallest'} value, "
                f"{bc[e]:.1f}× uniform, whatever its own rank")
    else:
        soft = "a soft kernel over values" if notes["l0_entropy"] > 0.35 else "near-hard selection"
    if cand is not None:
        carriers = sorted(((k, b, a) for k, (b, a, sd) in notes["units"].items() if a - b >= 0.1 and sd > 1e-3),
                          key=lambda t: -(t[2] - t[1]))
        carry = ", ".join(f"{k} {b:.2f}→{a:.2f}" for k, b, a in carriers[:5]) or "no single unit"
        what = f"only {cand.label}" if cand.coarse and cand.coarse != ("self",) else cand.var
        also = f"; with {second[1]} too, {second[0]:.3f}" if second and second[0] > suff_hold + 0.01 else ""
        split = ""
        if any(abs(by_tokens[a] - suff_hold) > 0.05 for a in by_tokens):
            split = (f"\nat the other tokens alone {by_tokens['values']:.3f} (floor {floor_tokens['values']:.3f}); "
                     f"at the readout token alone {by_tokens['readout']:.3f} (floor {floor_tokens['readout']:.3f})")
            if by_tokens["values"] >= SUFFICIENT > by_tokens["readout"]:
                split += f": the readout token's own state carries more than {cand.label}"
        prog.stmts[0].note = (f"layer 0 · attention ({soft}, entropy {notes['l0_entropy']:.2f} of max)\n"
                              f"layer 0 passes on {what}: sufficiency {suff_hold:.3f} (position and value alone {floor:.3f}{also}){split}\n"
                              f"units that carry it (R² from position and value → with {cand.var}; all of layer 0's units "
                              f"{fit['base']:.2f}→{fit['chosen']:.2f}): {carry}")
    A1 = notes["readout_attn"]
    if isinstance(prog.ret, Point):
        pick = prog.run(x[sub])
        on_pick = float(A1.gather(1, pick[:, None]).mean())
        last = pick == n - 1
        extra_note = ""
        if last.any() and (~last).any():
            on_self = float(A1[last, -1].mean())
            on_other = float(A1[~last].gather(1, pick[~last, None]).mean())
            if on_self < 0.5 <= on_other:
                extra_note = (f"\nwhen that token is the readout token itself, it answers from its own state "
                              f"({on_self:.2f} attention on itself)")
        prog.ret.note = (f"layer 1 · readout attention: {on_pick:.2f} of its weight on the chosen token"
                         f"{_readout_note(notes, pick, n)}{extra_note}{_margin_note(notes, pick)}")
    elif isinstance(prog.ret, Average):
        tr = Program(cfg.task, n, prog.stmts, Average("1.0", prog.ret.where))
        tr.run(x[sub])
        mask = tr._env.eval(prog.ret.where, "j").bool()
        prog.ret.note = f"layer 1 · readout attention: {float((A1 * mask).sum(-1).mean()):.2f} of its weight on these tokens"
    else:
        prog.ret.note = "layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)"
    prog.name = f"{cfg.task.replace('2nd_', 'second_')}_n{n}"

    norm_agree = agree if not scalar else 1 - prog_net / float(hold.answer.std())
    if norm_agree >= MATCH:
        fidelity = "exact" if (cand is not None and suff_hold >= SUFFICIENT) else "behavioral"
    else:
        fidelity = "approximate"
    report = {
        "task": cfg.task, "n": n, "fidelity": fidelity, "agreement": norm_agree,
        "net_vs_task": net_task, "program_vs_task": prog_task, "program_vs_net": prog_net,
        "sufficiency": suff_hold, "sufficiency_floor": floor, "variable": cand.label if cand else None,
        "sufficiency_by_tokens": by_tokens, "floor_by_tokens": floor_tokens,
        "layer0_fit": fit, "near_miss": near_miss if not scalar else None,
        "second_variable": {"var": second[1], "sufficiency": second[0]} if second else None,
        "candidates": [{"var": c.label, "family": c.family, "sufficiency_values": round(sv, 4)} for sv, c, _ in scored[:12]],
        "l0_entropy": notes["l0_entropy"], "l0_broadcast": bc,
        "units": {k: [round(b, 3), round(a, 3)] for k, (b, a, _) in notes["units"].items()},
    }
    return Decompilation(prog, report)


# ------------------------------------------------------------------------------------------ discrete inputs
# longest_cycle: x is a function on n nodes (node i points at x[i]). Layer 0 can follow one pointer and
# count the pointers into a node; these are the kinds of node that two such steps tell apart.
GRAPH_STMTS = [Gather("x2", "x", "x[i]"), Count("indeg", "x[k] == i")]
NODE_KINDS = {
    "fixed": "x[i] == i",                           # points at itself
    "cycle2": "x2[i] == i and x[i] != i",           # on a cycle of length 2
    "to_fixed": "x2[i] == x[i] and x[i] != i",      # points at a fixed point
    "leaf": "indeg[i] == 0",                        # nothing points at it
    "hub": "indeg[i] >= 2",                         # two or more point at it
    "far": "x2[i] != i and x2[i] != x[i]",          # two steps lead somewhere new
    # relative to the readout node, the last one, which asks the question
    "to_last": "x[i] == n - 1",                     # points at the readout node
    "to_last2": "x2[i] == n - 1",                   # reaches it in two steps
    "meets_last": "x2[i] == x2[n - 1]",             # two steps from it and from the readout node meet
}


def _majority(keys: torch.Tensor, ans: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Agreement count of the best lookup table key -> answer, and the table's answer per row."""
    _, inv = torch.unique(keys, dim=0, return_inverse=True)
    tab = torch.zeros(int(inv.max()) + 1, int(ans.max()) + 1).index_put_((inv, ans), torch.ones(len(ans)), accumulate=True)
    return int(tab.max(-1).values.sum()), tab.argmax(-1)[inv]


def _grow(F: torch.Tensor, ans: torch.Tensor, names: list[str], depth: int) -> dict:
    """A greedy decision tree on integer features F [B, m]: splits F[:, f] >= t."""
    vals, cnt = torch.unique(ans, return_counts=True)
    leaf = {"return": int(vals[cnt.argmax()]), "_n": len(ans), "_hit": int(cnt.max())}
    if depth == 0 or len(vals) == 1:
        return leaf
    def gini(a):
        c = torch.unique(a, return_counts=True)[1].float()
        return float(len(a) - (c ** 2).sum() / len(a))  # count-weighted Gini impurity

    best = None
    for f in range(F.shape[1]):
        for t in torch.unique(F[:, f])[1:].tolist():
            m = F[:, f] >= t
            imp = gini(ans[m]) + gini(ans[~m])
            if best is None or imp < best[0]:
                best = (imp, f, t, m)
    if best is None or best[0] >= gini(ans) - 1e-9:
        return leaf
    _, f, t, m = best
    return {"if": [names[f], int(t)], "then": _grow(F[m], ans[m], names, depth - 1),
            "else": _grow(F[~m], ans[~m], names, depth - 1), "_n": len(ans), "_hit": leaf["_hit"], "_return": leaf["return"]}


def _tree_hits(tree: dict) -> int:
    return tree["_hit"] if "return" in tree else _tree_hits(tree["then"]) + _tree_hits(tree["else"])


def _prune(tree: dict, budget: int) -> dict:
    """Collapse the splits that buy the fewest agreements, while the total lost stays within budget."""
    while True:
        cands = []

        def walk(t, path):
            if "return" in t:
                return
            if "return" in t["then"] and "return" in t["else"]:
                cands.append((_tree_hits(t) - t["_hit"], path))
            walk(t["then"], path + ["then"])
            walk(t["else"], path + ["else"])
        walk(tree, [])
        if not cands:
            return tree
        cost, path = min(cands, key=lambda c: c[0])
        if cost > budget:
            return tree
        budget -= cost
        if not path:
            return {"return": tree["_return"], "_hit": tree["_hit"], "_n": tree["_n"]}
        node = tree
        for step in path[:-1]:
            node = node[step]
        t = node[path[-1]]
        node[path[-1]] = {"return": t["_return"], "_hit": t["_hit"], "_n": t["_n"]}


def _clean(tree: dict) -> dict:
    if "return" in tree:
        return {"return": tree["return"]}
    return {"if": tree["if"], "then": _clean(tree["then"]), "else": _clean(tree["else"])}


def _tree_size(tree: dict) -> int:
    return 0 if "return" in tree else 1 + _tree_size(tree["then"]) + _tree_size(tree["else"])


@torch.no_grad()
def decompile_discrete(model: TGATransformer, cfg, *, seed: int = 0) -> Decompilation:
    """Decompile a two-layer model on longest_cycle, over every input: what layer 0 tells each node
    about its neighborhood, then a decision tree over how many nodes of each kind there are."""
    if cfg.task != "longest_cycle":
        raise NotImplementedError(f"no discrete decompiler for {cfg.task}")
    n = cfg.seq_len
    x, y = enumerate_discrete(cfg.task, n)[:2]
    pr = Probe(model, x, y, False)
    B = len(x)

    # 1. what layer 0 passes on
    tr = Program(cfg.task, n, [*GRAPH_STMTS]).trace(x)
    floor = pr.sufficiency()
    suff = {"x2": pr.sufficiency(tr["x2"]), "indeg": pr.sufficiency(tr["indeg"]),
            "x2 and indeg": pr.sufficiency(tr["x2"], tr["indeg"])}
    _, cache = model.forward_with_cache(x)
    A0 = cache.layers[0].attn_weights[:, 0]
    I = torch.arange(n)
    on_succ = float(A0.gather(2, x[:, :, None]).mean())
    on_pred = float((A0 * (x[:, None, :] == I[None, :, None])).sum(-1).mean())
    A1 = cache.layers[-1].attn_weights[:, 0, -1]
    ent1 = float(-(A1.clamp_min(1e-12).log() * A1).sum(-1).mean())

    # 2. which kinds of node the answer depends on: greedy forward choice by lookup-table agreement
    kinds = {k: Program(cfg.task, n, [*GRAPH_STMTS, Let(k, e)]).trace(x)[k].long().sum(-1) for k, e in NODE_KINDS.items()}
    chosen, best = [], _majority(torch.zeros(B, 1, dtype=torch.long), pr.answer)[0]
    while len(chosen) < len(kinds):
        scores = {k: _majority(torch.stack([kinds[c] for c in chosen + [k]], -1), pr.answer)[0]
                  for k in kinds if k not in chosen}
        k, sc = max(scores.items(), key=lambda kv: kv[1])
        if sc - best <= TOL * B:
            break
        chosen.append(k)
        best = sc
    table_agree = best / B

    # 3. the smallest decision tree within TOL of the full lookup table
    F = torch.stack([kinds[c] for c in chosen], -1) if chosen else torch.zeros(B, 1, dtype=torch.long)
    names = chosen or ["fixed"]
    tree = _grow(F, pr.answer, names, depth=8)
    tree = _clean(_prune(tree, max(0, _tree_hits(tree) - int((table_agree - TOL) * B))))
    used = sorted({name for name in names if f"'{name}'" in repr(tree)}, key=names.index)
    stmts = [*GRAPH_STMTS] + [Let(k, NODE_KINDS[k]) for k in used]
    prog = Program(cfg.task, n, stmts, Decide(used, tree))
    agree = pr.agree(prog.run(x))
    prog_task = float((prog.run(x) == y).float().mean())
    net_task = float((pr.answer == y).float().mean())

    # 4. notes
    key = max(suff, key=suff.get)
    prog.stmts[0].note = (f"layer 0 · attention: {on_succ:.2f} of each node's weight on its successor x[i], "
                          f"{on_pred:.2f} on its predecessors\n"
                          f"layer 0 passes on {key}: sufficiency {suff[key]:.3f} (position and node alone {floor:.3f})")
    prog.ret.note = (f"layer 1 · readout: a bag over the nodes (attention entropy {ent1:.2f} of {math.log(n):.2f}); "
                     f"the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are\n"
                     f"a lookup on these counts matches the network on {table_agree:.3f} of inputs, this tree on {agree:.3f}")
    prog.name = f"longest_cycle_n{n}"
    fidelity = "approximate" if agree < MATCH else ("exact" if suff[key] >= SUFFICIENT else "behavioral")
    report = {
        "task": cfg.task, "n": n, "fidelity": fidelity, "agreement": agree, "net_vs_task": net_task,
        "program_vs_task": prog_task, "program_vs_net": agree, "sufficiency": suff[key], "sufficiency_floor": floor,
        "variable": key, "sufficiency_by_variable": suff, "kinds": used, "table_agreement": table_agree,
        "tree_splits": _tree_size(tree), "l0_on_successor": on_succ, "l0_on_predecessors": on_pred, "readout_entropy": ent1,
    }
    return Decompilation(prog, report)
