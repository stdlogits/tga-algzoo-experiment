"""Compile programs (`program.py`) into TGA weights, with no training.

`compile_program` turns any program of the language into a `TGATransformer` that runs it. It
first runs the program on sample inputs (every input, when a discrete task has few) to learn each
sequence's values: a sequence with few integer values is *categorical* and can be held one-hot,
any other is *numerical* and is held as one number. Then each statement is placed at the first
sublayer whose residual holds its inputs, and becomes heads or MLP units.

Five facts about TGA make the weights writable by construction:

- A dominant constant. Every position embedding carries `C` = 1e5 in one residual slot and every
  other slot stays small, so each RMSNorm is a fixed scale `sqrt(d) / C`: every read is linear
  in the slots.
- SiLU's two regimes. A pre-activation of `M` or more is linear and one of 0 is exactly 0, so a
  q or k channel can be an indicator: `SiLU(M (a + b + ...) - M (m - 1))` is `M` when m
  indicators all hold and 0 otherwise, an AND computed inside the attention. In the MLP,
  `SiLU(z + 1/2) - SiLU(z - 1/2)` is a step and `SiLU(G z) / G` a ramp.
- SwiGLU multiplies. A unit `SiLU(gate) * up` with an indicator gate is an exact product, so a
  table over several categorical inputs is one unit per row of all but one input.
- Normalized keys. A key whose channels are indicators with exactly R of them on has a fixed norm,
  so the query's channel gains set exact scores: a head selects the keys where a predicate holds,
  uniformly, and adds a numerical tilt when it should take the largest.
- Output gates. The sigmoid gate is per channel and per query, so a query can keep only the value
  channel that matches its own position: how much attention it pays itself, which is 1 / width.

Statements and their blocks:

- `Let`: a table over categorical inputs (MLP units, or free when there is one input), and for
  numerical inputs: linear combinations (free), comparisons (steps), `max`/`min`/`abs` (ramps),
  `if`/`else` and products with a categorical (gated units).
- `Gather` and `Reduce` with a categorical predicate: one head. Query channels are product pieces
  of each key's column of the predicate, key channels the key's joint value; means, maxima and
  arg-maxima, with a numerical tilt. A key-only predicate on a count reads the count through ramp
  features instead, with no one-hot.
- `Count`: a uniform head that averages the key's one-hot (a histogram) and an MLP that adds the
  counts the predicate selects; or, for keys with several inputs, the head that selects them plus
  the query itself, whose weight on itself is 1 / width.
- Predicates over numerical values (`x[k] > x[i]`): one positional head per position gathers the
  values to every token, MLP steps compute a flag per position, a count adds them, and a head
  keyed by position selects the flagged tokens.
- Selections that can come up empty are fixed in the next MLP: the default where the count is 0.
- Returns: `Point` is an argmax head over an additive score (lexicographic tuples weighted),
  `Value` and `Seq` read a sequence at the last token or every token; `Average`, `Sum` and
  `Decide` become a reduction or counts and a table.

The `Builder` holds the residual slots, heads and units; `hand_argmax` writes a whole model by
hand, matrix by matrix.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field

import torch

from .models import ModelConfig, TGATransformer
from .program import (Average, Count, Decide, Gather, Let, Point, Program, Reduce, Seq, Sum, Value, _Env,
                      _tuple_parts, _Vectorize)
from .tasks import can_enumerate_discrete, enumerate_discrete, get_task, input_vocab, sample_batch, step_generator

C = 1e5          # the constant slot
M = 20.0         # an "on" SiLU pre-activation (linear regime)
G = 40.0         # sharpness of indicator gates: SiLU(G / 2) = G / 2 to 2e-9
HARD = 40.0      # logit margin of a hard selection
STEP_G = 2e4     # value comparisons: values closer than ~1e-4 can compare wrongly
Z_MAX = 2e5      # the largest step pre-activation that float32 still resolves
RAMP_G = 30.0    # integer ramps (plateau 0.25)
MAX_G = 1e3      # ramps of continuous values (max, min, abs)
B_KEY = 20.0     # constant part of a tilt channel
TILT_CONT = 2e4  # logits per unit of a continuous score
CAT_MAX = 64     # a sequence with more distinct values is numerical
SAMPLES = 32_768
PWL_KNOTS = 48   # knots of a piecewise-linear fit of a smooth function of a number


class CompileError(ValueError):
    pass


# ------------------------------------------------------------------------------------------ linear forms
# A linear form is {slot: coefficient}; slot "1" is the constant 1.
def lsum(*terms) -> dict:
    """lsum((form, coef), ...)."""
    out: dict = {}
    for f, c in terms:
        for s, v in f.items():
            out[s] = out.get(s, 0.0) + c * v
    return {s: v for s, v in out.items() if v != 0.0}


def one(c: float = 1.0) -> dict:
    return {"1": float(c)} if c else {}


def next_attn(t: int) -> int:
    """The first attention sublayer after time t (attention of layer l is time 2l, its MLP 2l + 1;
    the embedding is time -1)."""
    return (t // 2 + 1) * 2


def next_mlp(t: int) -> int:
    return ((t + 1) // 2) * 2 + 1


# ------------------------------------------------------------------------------------------ blocks
@dataclass
class Chan:
    """One query-key channel: the score gains `w * k_raw / kappa` when the query feature is on.
    Features are SiLU pre-activations, linear in the slots; `q` None is always on."""

    k: dict
    q: dict | None = None
    w: float = 0.0
    kappa: float = M
    kmax: float = M      # the largest key pre-activation (a bound)


@dataclass
class Head:
    chans: list = field(default_factory=list)
    kn: float = 1.0              # the key's nominal norm |SiLU(k_pre)|
    qn: float = 1.0              # the largest query norm
    v: list = field(default_factory=list)      # value channel -> linear form
    g: list = field(default_factory=list)      # value channel -> gate pre-activation (None: open)
    out: list = field(default_factory=list)    # (dst slot, value channel, coef)
    note: str = ""


@dataclass
class Unit:
    """One SwiGLU unit: down += SiLU(gate) * up."""

    gate: dict
    up: dict
    down: list


@dataclass
class Layer:
    heads: list = field(default_factory=list)
    units: list = field(default_factory=list)


class Builder:
    """A TGA model under construction: named residual slots, and heads and units per layer."""

    def __init__(self, task: str, n: int, discrete: bool = False, vocab: int | None = None, readout: str = "last"):
        self.task, self.n, self.discrete, self.readout = task, n, discrete, readout
        self.vocab = vocab if vocab is not None else n
        self.slots: dict[str, int] = {}
        self.layers: list[Layer] = []
        self.slot("1")
        for i in range(n):
            self.slot(f"pos{i}")
        if discrete:
            for t in range(self.vocab):
                self.slot(f"tok{t}")
        else:
            self.slot("x")
        self.answer: list = []          # per class (or the scalar): a linear form read by the unembedding
        self.written: dict[str, int] = {}

    def slot(self, name: str) -> str:
        if name not in self.slots:
            self.slots[name] = len(self.slots)
        return name

    def layer(self, i: int) -> Layer:
        while len(self.layers) <= i:
            self.layers.append(Layer())
        return self.layers[i]

    def unit(self, t: int, gate: dict, up: dict, down: list) -> None:
        assert t % 2 == 1, t
        for s, _ in down:
            self.slot(s)
            self.written[s] = max(self.written.get(s, -1), t)
        self.layer(t // 2).units.append(Unit(gate, up, down))

    def head(self, t: int, h: Head) -> None:
        assert t % 2 == 0, t
        for s, _, _ in h.out:
            self.slot(s)
            self.written[s] = max(self.written.get(s, -1), t)
        self.layer(t // 2).heads.append(h)

    def ready(self, form: dict) -> int:
        """When every slot of a linear form has been written (-1: the embedding)."""
        return max([-1] + [self.written.get(s, -1) for s in form])

    # ------------------------------------------------------------------------------- MLP pieces
    def step(self, t: int, d: dict, dst: str, weight: float = 1.0, at: float = 0.0, up: dict | None = None,
             sharp: float = STEP_G) -> None:
        """dst += weight * [d > at] (times `up`)."""
        up = up or one()
        for off, sgn in ((0.5, 1.0), (-0.5, -1.0)):
            gate = lsum((d, sharp), (one(-sharp * at + off), 1.0))
            self.unit(t, gate, up, [(dst, sgn * weight)])

    def ramp(self, t: int, d: dict, dst: str, weight: float, sharp: float = RAMP_G, gate_extra: dict | None = None,
             up: dict | None = None) -> None:
        """dst += weight * max(d, 0) (times `up`); `gate_extra` adds to the gate (a large negative
        offset switches the ramp off)."""
        gate = lsum((d, sharp), (gate_extra or {}, 1.0))
        self.unit(t, gate, lsum((up or one(), weight / sharp)), [(dst, 1.0)])

    def grid_fn(self, t: int, u: dict, vals: list, f: dict, dst: str, gate_extra: dict | None = None) -> None:
        """dst += f(u) for u on the grid `vals` (f is 0 where missing), as ramps: piecewise linear
        and flat for a quarter of the smallest gap around each grid value."""
        knots, sharp = _grid_knots(vals, f)
        for c, w in knots:
            self.ramp(t, lsum((u, 1.0), (one(-c), 1.0)), dst, w, sharp=sharp, gate_extra=gate_extra)

    # ------------------------------------------------------------------------------- build
    def build(self) -> TGATransformer:
        while self.layers and not (self.layers[-1].heads or self.layers[-1].units):
            self.layers.pop()
        n_layers = max(len(self.layers), 1)
        H = max(max((len(L.heads) for L in self.layers), default=1), 1)
        need_D = max([2] + [max(len(h.chans), len(h.v)) for L in self.layers for h in L.heads])
        D = max(need_D, math.ceil(len(self.slots) / H))
        d = H * D
        mlp = max(max((len(L.units) for L in self.layers), default=0), 1)
        cfg = ModelConfig(task=self.task, seq_len=self.n, d_model=d, n_layers=n_layers, n_heads=H, n_kv_heads=H,
                          mlp_dim=mlp, input_range=self.vocab if self.discrete else None, readout=self.readout)
        model = TGATransformer(cfg)
        sd = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        s = math.sqrt(d) / C  # RMSNorm scale: z = s * h
        idx = self.slots

        def row(entries: dict) -> torch.Tensor:
            r = torch.zeros(d, dtype=torch.float64)
            for slot, coef in entries.items():
                r[idx[slot]] += coef / (s * C) if slot == "1" else coef / s
            return r.float()

        if self.discrete:
            for t in range(self.vocab):
                sd["embed.weight"][t, idx[f"tok{t}"]] = 1.0
        else:
            sd["val_embed.weight"][idx["x"], 0] = 1.0
        for i in range(self.n):
            sd["pos_embed.weight"][i, idx["1"]] = C
            sd["pos_embed.weight"][i, idx[f"pos{i}"]] = 1.0
        for k in sd:
            if k.endswith("norm.weight"):
                sd[k].fill_(1.0)
        for li in range(n_layers):
            L = self.layers[li] if li < len(self.layers) else Layer()
            p = f"blocks.{li}."
            sd[p + "attn.q_norm"].zero_()
            for hi, h in enumerate(L.heads):
                base = hi * D
                for c, ch in enumerate(h.chans):
                    sd[p + "attn.q_proj.weight"][base + c] = row(ch.q if ch.q is not None else one(M))
                    sd[p + "attn.k_proj.weight"][base + c] = row(ch.k)
                    sd[p + "attn.q_norm"][hi, c] = ch.w * h.qn * h.kn / (math.sqrt(D) * M * ch.kappa)
                for c, form in enumerate(h.v):
                    sd[p + "attn.v_proj.weight"][base + c] = row(form)
                    sd[p + "attn.gate_proj.weight"][base + c] = row(h.g[c] if h.g[c] is not None else one(M))
                for dst, c, coef in h.out:
                    sd[p + "attn.o_proj.weight"][idx[dst], base + c] += coef
            for ui, u in enumerate(L.units):
                sd[p + "mlp.gate_proj.weight"][ui] = row(u.gate)
                sd[p + "mlp.up_proj.weight"][ui] = row(u.up)
                for dst, coef in u.down:
                    sd[p + "mlp.down_proj.weight"][idx[dst], ui] += coef
        scale = HARD if get_task(self.task).task_type == "dist" else 1.0
        for c, form in enumerate(self.answer):
            if form:
                sd["unembed.weight"][c] = scale * row(form)
        model.load_state_dict(sd)
        model.eval()
        return model


def _pwl_knots(xs: torch.Tensor, f, tol: float = 5e-4, cap: int = 256) -> torch.Tensor:
    """Knots for a piecewise-linear fit of f over sample values xs: quantiles (dense where the data
    are) and a uniform grid over the range (the tails), then halving every segment whose midpoint
    misses f by more than `tol` of f's range."""
    xs = xs.reshape(-1).double()
    xs = xs[torch.randperm(len(xs), generator=torch.Generator().manual_seed(0))[:200_000]]
    lo, hi = float(xs.min()), float(xs.max())
    if hi - lo < 1e-9:
        return torch.tensor([lo - 0.5, lo + 0.5], dtype=torch.float64)
    k = torch.cat([torch.quantile(xs, torch.linspace(0, 1, PWL_KNOTS // 2, dtype=torch.float64)),
                   torch.linspace(lo, hi, PWL_KNOTS // 2, dtype=torch.float64)])
    k = torch.unique(torch.round(k * 1e9) / 1e9)
    k = k[torch.cat([torch.tensor([True]), (k[1:] - k[:-1]) > (hi - lo) * 1e-4])]
    for _ in range(8):
        y = f(k).double().expand(len(k))
        span = float(f(xs[:20_000]).double().std()) + 1e-9
        mid = (k[1:] + k[:-1]) / 2
        err = (f(mid).double().expand(len(mid)) - (y[1:] + y[:-1]) / 2).abs()
        split = err > tol * span
        if not bool(split.any()) or len(k) + int(split.sum()) > cap:
            break
        k = torch.sort(torch.cat([k, mid[split]])).values
    return k


def _grid_knots(vals: list, f: dict, frac: float = 0.25) -> tuple[list, float]:
    """Knots (c, w) of g(u) = sum w relu(u - c) with g = f(v) on [v - h, v + h] around each grid value
    v (h a quarter of the smallest gap), and the ramp sharpness that keeps them sharp."""
    vals = sorted(set(float(v) for v in vals))
    gap = min([b - a for a, b in zip(vals, vals[1:])] + [1.0])
    h = frac * gap
    pts = [(vals[0] - 2 * h, 0.0)] if f.get(vals[0], 0.0) == 0.0 else [(vals[0] - 3 * h, 0.0)]
    for v in vals:
        y = float(f.get(v, f.get(int(v), 0.0)) if float(v).is_integer() else f.get(v, 0.0))
        pts += [(v - h, y), (v + h, y)]
    knots, prev = [], 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        sl = (y1 - y0) / (x1 - x0)
        if abs(sl - prev) > 1e-12:
            knots.append((x0, sl - prev))
        prev = sl
    if abs(prev) > 1e-12:
        knots.append((pts[-1][0], -prev))
    return knots, 20.0 / h


# ------------------------------------------------------------------------------------------ expressions
def _parse(expr: str):
    return ast.parse(expr.strip(), mode="eval").body


def _rename(node, mapping: dict):
    """The expression with index names renamed (e.g. {"j": "k"})."""
    class R(ast.NodeTransformer):
        def visit_Name(self, nd):
            return ast.Name(mapping.get(nd.id, nd.id), nd.ctx)
    import copy
    return R().visit(copy.deepcopy(node))


def _src(node) -> str:
    return ast.unparse(node)


AXES = ("i", "k", "j")


def _leaves(node, seqs: set) -> set:
    """(sequence, axis) pairs read by an expression; a bare axis name is ("__pos", axis)."""
    out = set()

    def walk(nd, in_index=False):
        if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id in seqs \
                and isinstance(nd.slice, ast.Name) and nd.slice.id in AXES:
            out.add((nd.value.id, nd.slice.id))
            return
        if isinstance(nd, ast.Name) and nd.id in AXES:
            out.add(("__pos", nd.id))
            return
        for ch in ast.iter_child_nodes(nd):
            walk(ch)
    walk(node)
    return out


def _leaf_name(s: str, ax: str) -> str:
    return f"L_{s}__{ax}"


def _bind(node, seqs: set):
    """Replace every leaf by a plain name, for evaluation on tensors of leaf values."""
    class R(ast.NodeTransformer):
        def visit_Subscript(self, nd):
            if isinstance(nd.value, ast.Name) and nd.value.id in seqs and isinstance(nd.slice, ast.Name) \
                    and nd.slice.id in AXES:
                return ast.Name(_leaf_name(nd.value.id, nd.slice.id), ast.Load())
            self.generic_visit(nd)
            return nd

        def visit_Name(self, nd):
            if nd.id in AXES:
                return ast.Name(_leaf_name("__pos", nd.id), ast.Load())
            return nd
    import copy
    return R().visit(copy.deepcopy(node))


def _evaluate(node, seqs: set, values: dict, n: int) -> torch.Tensor:
    """An expression on broadcastable tensors of leaf values {(seq, axis): tensor}."""
    tree = ast.fix_missing_locations(ast.Expression(_Vectorize().visit(_bind(node, seqs))))
    code = compile(tree, "<expr>", "eval")
    like = next(iter(values.values())) if values else torch.zeros(1)
    ns = _Env(torch.zeros(1, n, device=like.device)).ns("")
    ns.update({_leaf_name(s, ax): v for (s, ax), v in values.items()})
    out = eval(code, {"__builtins__": {}}, ns)
    return out if isinstance(out, torch.Tensor) else torch.tensor(out)


# ------------------------------------------------------------------------------------------ normalization
class _Normalizer:
    """Rewrites a program so every subscript is `s[i]`, `s[k]` or `s[j]`: other indices become
    `Gather`s, and composite values reduced or returned become `Let`s."""

    def __init__(self, prog: Program):
        self.prog = prog
        self.stmts: list = []
        self.names = {"x"}
        self.k = 0

    def tmp(self, base: str) -> str:
        self.k += 1
        name = f"_{base}{self.k}"
        self.names.add(name)
        return name

    def lift(self, node, axes: str):
        """Lift non-trivial subscripts of sequences out of an expression over `axes`."""
        me = self

        class R(ast.NodeTransformer):
            def visit_Subscript(self, nd):
                self.generic_visit(nd)
                if not (isinstance(nd.value, ast.Name) and nd.value.id in me.names):
                    return nd
                idx = nd.slice
                if isinstance(idx, ast.Name) and idx.id in axes:
                    return nd
                used = {ax for s, ax in _leaves(idx, me.names)} & set(axes)
                if len(used) > 1:
                    raise CompileError(f"an index reads both tokens: {_src(nd)}")
                ax = used.pop() if used else axes[0]
                at = _rename(idx, {ax: "i"})
                at_leaves = _leaves(at, me.names)
                if any(s != "__pos" for s, _ in at_leaves) and not (
                        isinstance(at, ast.Subscript) and len(at_leaves) == 1):
                    t = me.tmp("at")
                    me.stmts.append(Let(t, _src(at)))
                    at = _parse(f"{t}[i]")
                g = me.tmp("g")
                me.stmts.append(Gather(g, nd.value.id, _src(at)))
                return ast.Subscript(ast.Name(g, ast.Load()), ast.Name(ax, ast.Load()), ast.Load())
        return R().visit(_rename(node, {}))

    def single(self, node, ax: str) -> bool:
        """Whether an expression reads one sequence (or the position) at one token."""
        lv = _leaves(node, self.names)
        return len(lv) <= 1 and all(a == ax for _, a in lv)

    def own(self, expr: str, ax: str, base: str) -> str:
        """`expr` over axis ax as a function of one leaf, lifting it into a Let if it reads more."""
        node = self.lift(_parse(expr), ax)
        if self.single(node, ax):
            return _src(node)
        t = self.tmp(base)
        self.stmts.append(Let(t, _src(_rename(node, {ax: "i"}))))
        return f"{t}[{ax}]"

    def plain(self, expr: str, ax: str, base: str) -> str:
        """`expr` over axis ax as one sequence read at ax, lifting it into a Let unless it is one."""
        node = self.lift(_parse(expr), ax)
        lv = _leaves(node, self.names)
        if isinstance(node, ast.Subscript) and len(lv) == 1:
            return _src(node)
        if isinstance(node, ast.Name) and node.id == ax:
            return ax
        t = self.tmp(base)
        self.stmts.append(Let(t, _src(_rename(node, {ax: "i"}))))
        return f"{t}[{ax}]"

    def run(self) -> Program:
        p = self.prog
        for st in p.stmts:
            if isinstance(st, Let):
                self.stmts.append(Let(st.name, _src(self.lift(_parse(st.expr), "i"))))
            elif isinstance(st, Count):
                self.stmts.append(Count(st.name, _src(self.lift(_parse(st.where), "ik"))))
            elif isinstance(st, Reduce):
                where = _src(self.lift(_parse(st.where), "ik"))
                of = _parse(st.of)
                if any(ax == "i" for _, ax in _leaves(of, self.names)):
                    raise CompileError(f"a reduced value reads the query: {st.of!r}")
                of = self.plain(_src(of), "k", "of")
                self.stmts.append(Reduce(st.name, st.how, of, where, st.default))
            elif isinstance(st, Gather):
                at = self.lift(_parse(st.at), "i")
                lv = _leaves(at, self.names)
                if any(s != "__pos" for s, _ in lv) and not (isinstance(at, ast.Subscript) and len(lv) == 1):
                    t = self.tmp("at")
                    self.stmts.append(Let(t, _src(at)))
                    at = _parse(f"{t}[i]")
                self.stmts.append(Gather(st.name, st.of, _src(at)))
            else:
                raise CompileError(f"cannot compile statement {st}")
            self.names.add(st.name)
        r = p.ret
        if isinstance(r, Point):
            parts = [self.own(e, "j", "key") for e in _tuple_parts(r.key)]
            ret = Point(parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")")
        elif isinstance(r, Average):
            of = _src(_rename(_parse(r.of), {"j": "k"}))
            where = _src(_rename(_parse(r.where), {"j": "k"}))
            self.stmts.append(Reduce("_ret", "mean", self.plain(of, "k", "of"), _src(self.lift(_parse(where), "ik")), 0.0))
            self.names.add("_ret")
            ret = Value("_ret[j]")
        elif isinstance(r, Sum):
            of = _src(_rename(_parse(r.of), {"j": "k"}))
            self.stmts.append(Reduce("_ret", "sum", self.plain(of, "k", "of"), "True", 0.0))
            self.names.add("_ret")
            ret = Value("_ret[j]")
        elif isinstance(r, Decide):
            for name in r.counts:
                self.stmts.append(Count(f"_n_{name}", f"{name}[k] == 1"))
                self.names.add(f"_n_{name}")

            def tree(t):
                if "return" in t:
                    return str(int(t["return"]))
                nm, th = t["if"]
                return f"({tree(t['then'])} if _n_{nm}[i] >= {th} else {tree(t['else'])})"
            self.stmts.append(Let("_ret", tree(r.tree)))
            self.names.add("_ret")
            ret = Value("_ret[j]")
        elif isinstance(r, (Value, Seq)):
            node = self.lift(_parse(r.of), "j")
            lv = _leaves(node, self.names)
            if not (isinstance(node, ast.Subscript) and len(lv) == 1 and next(iter(lv))[0] != "__pos"):
                t = self.tmp("out")
                self.stmts.append(Let(t, _src(_rename(node, {"j": "i"}))))
                node = _parse(f"{t}[j]")
            ret = type(r)(_src(node))
        else:
            raise CompileError(f"cannot compile return {r}")
        return Program(p.task, p.n, self.stmts, ret, p.name)


def normalize(prog: Program) -> Program:
    return _Normalizer(prog).run()


# ------------------------------------------------------------------------------------------ compiler
@dataclass
class SeqInfo:
    name: str
    cat: bool
    values: list            # sorted values (categorical), or [lo, hi]
    num: dict | None = None
    num_t: int = 0
    oh: dict | None = None  # value -> linear form of the indicator
    oh_t: int = 0

    @property
    def lo(self):
        return self.values[0]

    @property
    def hi(self):
        return self.values[-1]


def _cv(v) -> int | float:
    """A value as a key: an int when it is one, else rounded to 1e-6."""
    v = float(v)
    r = round(v)
    return int(r) if abs(v - r) < 1e-6 else round(v, 6)


def _kind(t: torch.Tensor) -> tuple[bool, list]:
    """Whether a sequence is categorical (at most CAT_MAX distinct values, at least 1e-4 apart),
    and its values (or its range)."""
    if t.dtype == torch.bool:
        t = t.long()
    t = t.reshape(-1)
    u = torch.unique(t)
    if len(u) <= CAT_MAX:
        vals = sorted({_cv(v) for v in u.tolist()})
        if len(vals) == 1 or min(b - a for a, b in zip(vals, vals[1:])) >= 1e-4:
            return True, vals
    return False, [float(t.min()), float(t.max())]


def analysis_inputs(task: str, n: int, samples: int = SAMPLES, seed: int = 0) -> torch.Tensor:
    if can_enumerate_discrete(task, n, max_total=65_536):
        return enumerate_discrete(task, n, max_total=65_536)[0]
    return sample_batch(task, n, samples, generator=step_generator(50_000 + seed, 0))[0]


@dataclass
class Val:
    """A lowered value: a linear form ready at time t, and the sequence it is if categorical."""

    lin: dict
    t: int
    seq: str | None = None


class _Compiler:
    def __init__(self, prog: Program, x: torch.Tensor | None = None):
        self.src = prog
        self.spec = get_task(prog.task)
        self.n = n = prog.n
        self.discrete = self.spec.input_type == "discrete"
        self.vocab = input_vocab(prog.task, n) if self.discrete else None
        self.prog = normalize(prog)
        self.x = analysis_inputs(prog.task, n) if x is None else x
        self.trace = {k: (v.long() if v.dtype == torch.bool else v) for k, v in self.prog.trace(self.x).items()}
        self.trace["__pos"] = torch.arange(n).expand(self.x.shape[0], n)
        readout = "all" if isinstance(self.prog.ret, Seq) else "last"
        self.b = Builder(prog.task, n, self.discrete, self.vocab, readout)
        self.info: dict[str, SeqInfo] = {}
        self.cache: dict = {}
        self.k = 0
        self.info["__pos"] = SeqInfo("__pos", True, list(range(n)), oh={p: {f"pos{p}": 1.0} for p in range(n)}, oh_t=-1)
        if self.discrete:
            self.info["x"] = SeqInfo("x", True, list(range(self.vocab)),
                                     oh={t: {f"tok{t}": 1.0} for t in range(self.vocab)}, oh_t=-1)
        else:
            self.info["x"] = SeqInfo("x", False, [float(self.x.min()), float(self.x.max())], num={"x": 1.0}, num_t=-1)
        self.names = {"x"}

    # ----------------------------------------------------------------------------- sequences
    def tmp(self, base: str) -> str:
        self.k += 1
        return f"_{re.sub(r'[^0-9A-Za-z_]', '_', base)}__{self.k}"

    def declare(self, name: str, values: torch.Tensor | None = None) -> SeqInfo:
        t = self.trace[name] if values is None else values
        cat, vals = _kind(t)
        info = SeqInfo(name, cat, vals)
        self.info[name] = info
        self.names.add(name)
        return info

    def num(self, name: str) -> tuple[dict, int]:
        s = self.info[name]
        if s.num is None:
            if s.oh is None:
                raise CompileError(f"{name} has no representation")
            s.num = lsum(*[(f, float(v)) for v, f in s.oh.items()])
            s.num_t = s.oh_t
        return s.num, s.num_t

    def oh(self, name: str) -> tuple[dict, int]:
        s = self.info[name]
        if s.oh is None:
            if not s.cat:
                raise CompileError(f"{name} is numerical; it cannot be held one-hot")
            u, t = self.num(name)
            if len(s.values) == 1:
                s.oh, s.oh_t = {s.values[0]: one()}, t
            elif set(s.values) <= {0, 1}:
                s.oh = {v: (u if v == 1 else lsum((one(), 1.0), (u, -1.0))) for v in s.values}
                s.oh_t = t
            else:
                tt = next_mlp(t)
                s.oh = {}
                for v in s.values:
                    dst = self.b.slot(self.tmp(f"{name}={v}"))
                    self.b.grid_fn(tt, u, s.values, {v: 1.0}, dst)
                    s.oh[v] = {dst: 1.0}
                s.oh_t = tt
        return s.oh, s.oh_t

    def has_oh(self, name: str) -> bool:
        s = self.info[name]
        return s.oh is not None or (s.cat and (len(s.values) == 1 or set(s.values) <= {0, 1}))

    def leaf_values(self, leaves: list) -> torch.Tensor:
        """Observed joint values of sequences at the same token: [rows, len(leaves)]."""
        if not leaves:
            return torch.zeros(1, 0, dtype=torch.float64)
        cols = [self.trace[s].reshape(-1).double() for s in leaves]
        return torch.unique(torch.stack(cols, -1), dim=0)

    def ind(self, name: str, vals) -> dict:
        """The indicator [name in vals], linear in its one-hot."""
        oh, _ = self.oh(name)
        return lsum(*[(oh[v], 1.0) for v in vals if v in oh])

    def and_gate(self, conds: list, g: float = G) -> dict:
        """A gate pre-activation that is g/2 when every indicator in conds is 1, and at most -g/2
        otherwise."""
        m = len(conds)
        return lsum(*[(c, g) for c in conds], (one(-g * (m - 0.5)), 1.0))

    def _ready(self, form: dict) -> int:
        return self.b.ready(form)

    # ----------------------------------------------------------------------------- tables
    def table(self, name: str, leaves: list, fn, want_oh: bool = False) -> SeqInfo:
        """Define `name` as a function of categorical sequences at the same token: fn maps a
        [rows, m] tensor of their values to [rows] outputs. One input with a one-hot is free; else
        one unit per row of all inputs but a free one (read one-hot, or through ramps if it has no
        one-hot), gated by the others' indicators."""
        rows = self.leaf_values(leaves)
        outs = fn(rows).double().reshape(-1)
        if outs.numel() == 1 and len(rows) > 1:
            outs = outs.expand(len(rows))
        info = self.info.get(name) or self.declare(name, outs)
        cat_out = info.cat
        m = len(leaves)
        if m == 0:
            v = float(outs[0])
            info.num, info.num_t = one(v), -1
            if cat_out:
                info.oh, info.oh_t = {_cv(v): one()}, -1
            return info
        table = {tuple(_cv(a) for a in r.tolist()): float(o) for r, o in zip(rows, outs)}
        out_set = sorted({_cv(w) for w in table.values()})
        want_oh = want_oh and cat_out and len(out_set) > 2
        if m == 1 and self.has_oh(leaves[0]):
            oh, t = self.oh(leaves[0])
            info.num = lsum(*[(oh[v], table[(v,)]) for v in oh if (v,) in table])
            info.num_t = t
            if cat_out:
                info.oh = {w: lsum(*[(oh[v], 1.0) for v in oh if (v,) in table and _cv(table[(v,)]) == w])
                           for w in out_set}
                info.oh_t = t
            return info
        no_oh = [i for i, s in enumerate(leaves) if not self.has_oh(s)]
        if len(no_oh) > 1:
            no_oh.sort(key=lambda i: -len(self.info[leaves[i]].values))
            for i in no_oh[1:]:
                self.oh(leaves[i])
            no_oh = no_oh[:1]
        r = no_oh[0] if no_oh else max(range(m), key=lambda i: len(self.info[leaves[i]].values))
        pwl = bool(no_oh)
        others = [i for i in range(m) if i != r]
        free = leaves[r]
        times = [self.oh(leaves[i])[1] for i in others] + [self.num(free)[1] if pwl else self.oh(free)[1]]
        t = next_mlp(max(times))
        groups: dict = {}
        for key, val in table.items():
            groups.setdefault(tuple(key[i] for i in others), {})[key[r]] = val
        dst_num = self.b.slot(self.tmp(name))
        targets = [("oh", w) for w in out_set] if want_oh else [("num", None)]
        free_vals = self.info[free].values
        for a, sub in groups.items():
            conds = [self.ind(leaves[i], [v]) for i, v in zip(others, a)]
            for kind, w in targets:
                f = {v: (val if kind == "num" else float(_cv(val) == w)) for v, val in sub.items()}
                dst = dst_num if kind == "num" else self.b.slot(self.tmp(f"{name}={w}"))
                if not pwl:
                    oh, _ = self.oh(free)
                    up = lsum(*[(oh[v], fv * 2 / G) for v, fv in f.items() if fv and v in oh])
                    if up:
                        self.b.unit(t, self.and_gate(conds) if conds else one(G / 2), up, [(dst, 1.0)])
                else:
                    u, _ = self.num(free)
                    knots, sharp = _grid_knots(free_vals, f)
                    big = sharp * (free_vals[-1] - free_vals[0] + 2) + 4 * HARD
                    extra = lsum(*[(c, big) for c in conds], (one(-big * len(conds)), 1.0)) if conds else None
                    for c, wk in knots:
                        self.b.ramp(t, lsum((u, 1.0), (one(-c), 1.0)), dst, wk, sharp=sharp, gate_extra=extra)
                if kind == "oh":
                    self._oh_slots.setdefault(name, {}).setdefault(w, []).append(dst)
        if want_oh:
            info.oh = {w: lsum(*[({d: 1.0}, 1.0) for d in ds]) for w, ds in self._oh_slots.pop(name).items()}
            info.oh_t = t
        else:
            info.num, info.num_t = {dst_num: 1.0}, t
        return info

    # ----------------------------------------------------------------------------- Let
    def linear(self, node) -> tuple[dict, int] | None:
        """An affine expression of its inputs' numbers, as a free linear form; None if it is not."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return one(float(node.value)), -1
        if isinstance(node, ast.Name) and node.id == "n":
            return one(float(self.n)), -1
        if isinstance(node, ast.Name) and node.id in AXES:
            return self.num("__pos")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.names \
                and isinstance(node.slice, ast.Name) and node.slice.id in AXES:
            return self.num(node.value.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            a = self.linear(node.operand)
            return None if a is None else (lsum((a[0], -1.0 if isinstance(node.op, ast.USub) else 1.0)), a[1])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = self.linear(node.left), self.linear(node.right)
            if a is None or b is None:
                return None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return lsum((a[0], 1.0), (b[0], 1.0 if isinstance(node.op, ast.Add) else -1.0)), max(a[1], b[1])
            if set(b[0]) <= {"1"}:
                c = b[0].get("1", 0.0)
                if isinstance(node.op, ast.Mult):
                    return lsum((a[0], c)), a[1]
                return (lsum((a[0], 1.0 / c)), a[1]) if c else None
            if isinstance(node.op, ast.Mult) and set(a[0]) <= {"1"}:
                return lsum((b[0], a[0].get("1", 0.0))), b[1]
        return None

    def let(self, name: str, node, want_oh: bool = False) -> SeqInfo:
        leaves = sorted(_leaves(node, self.names))
        if any(ax != "i" for _, ax in leaves):
            raise CompileError(f"{name}: a per-token value reads another token")
        lin_ = self.linear(node)
        if lin_ is not None and leaves:
            info = self.info.get(name) or self.declare(name)
            info.num, info.num_t = lin_
            return info
        seqs = [s for s, _ in leaves]
        if all(self.info[s].cat for s in seqs):
            return self.table(name, seqs, lambda rows: _evaluate(node, self.names, {
                (s, "i"): rows[:, c] for c, s in enumerate(seqs)}, self.n), want_oh=want_oh)
        v = self.lower(node)
        info = self.info.get(name) or self.declare(name)
        if v.seq is not None and v.seq != name:
            src = self.info[v.seq]
            info.num, info.num_t, info.oh, info.oh_t = src.num, src.num_t, src.oh, src.oh_t
        else:
            info.num, info.num_t = v.lin, v.t
        return info

    def cat_val(self, node) -> Val:
        """A categorical subexpression, as a sequence (new unless it is one)."""
        leaves = sorted(_leaves(node, self.names))
        seqs = [s for s, _ in leaves]
        if len(seqs) == 1 and _is_leaf(node, self.names):
            u, t = self.num(seqs[0])
            return Val(u, t, seqs[0])
        name = self.tmp("t")
        vals = _evaluate(node, self.names, {(s, ax): self.trace[s] for s, ax in leaves}, self.n)
        vals = vals.long() if vals.dtype == torch.bool else vals
        self.trace[name] = vals.expand(self.x.shape[0], self.n) if vals.dim() < 2 else vals
        self.declare(name)
        lin_ = self.linear(node)
        if lin_ is not None:
            self.info[name].num, self.info[name].num_t = lin_
        else:
            self.table(name, seqs, lambda rows: _evaluate(_rename(node, {"k": "i", "j": "i"}), self.names, {
                (s, "i"): rows[:, c] for c, s in enumerate(seqs)}, self.n))
        u, t = self.num(name)
        return Val(u, t, name)

    def as_seq(self, node) -> str:
        """A per-token expression (over axis i) as a sequence of its own."""
        if _is_leaf(node, self.names):
            return next(iter(_leaves(node, self.names)))[0]
        name = self.tmp("e")
        tr = self.sub_trace(node)
        self.trace[name] = tr.expand(self.x.shape[0], self.n) if tr.dim() < 2 else tr
        self.let(name, node)
        return name

    def materialize(self, lin: dict, t: int, trace: torch.Tensor, base: str = "t") -> Val:
        name = self.tmp(base)
        trace = trace.long() if trace.dtype == torch.bool else trace
        self.trace[name] = trace
        info = self.declare(name)
        info.num, info.num_t = lin, t
        return Val(lin, t, name if info.cat else None)

    def lower(self, node) -> Val:
        """A per-token expression with numerical inputs: linear parts are free, comparisons are
        steps, max/min/abs ramps, and products with a categorical gated units."""
        leaves = sorted(_leaves(node, self.names))
        trace = lambda: _evaluate(node, self.names, {(s, ax): self.trace[s] for s, ax in leaves}, self.n)  # noqa: E731
        if not leaves:
            return Val(one(float(trace())), -1)
        if all(self.info[s].cat for s, _ in leaves):
            return self.cat_val(node)
        lin_ = self.linear(node)
        if lin_ is not None:
            return Val(*lin_)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            a = self.lower(node.operand)
            return Val(lsum((a.lin, -1.0 if isinstance(node.op, ast.USub) else 1.0)), a.t)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            a, b = self.lower(node.left), self.lower(node.right)
            return Val(lsum((a.lin, 1.0), (b.lin, 1.0 if isinstance(node.op, ast.Add) else -1.0)), max(a.t, b.t))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            for fac, other in ((node.left, node.right), (node.right, node.left)):
                if not _leaves(fac, self.names) and (isinstance(node.op, ast.Mult) or fac is node.right):
                    c = float(_evaluate(fac, self.names, {}, self.n))
                    a = self.lower(other)
                    return Val(lsum((a.lin, c if isinstance(node.op, ast.Mult) else 1.0 / c)), a.t)
            sides = [node.left, node.right] if isinstance(node.op, ast.Mult) else [node.left]
            for fac in sides:  # a function of categoricals times a number: one gated unit per joint value
                other = node.right if fac is node.left else node.left
                fl = sorted({s for s, _ in _leaves(fac, self.names)})
                if fl and all(self.info[s].cat for s in fl) and (isinstance(node.op, ast.Mult) or fac is node.right):
                    return self.gated_product(fac, fl, self.lower(other), trace)
            if isinstance(node.op, ast.Mult):  # a b = ((a + b)^2 - (a - b)^2) / 4
                a, b = self.lower(node.left), self.lower(node.right)
                ta, tb = self.sub_trace(node.left), self.sub_trace(node.right)
                sq = lambda v: v * v  # noqa: E731
                if ast.dump(node.left) == ast.dump(node.right):
                    return self.smooth(a.lin, a.t, ta, sq)
                p_ = self.smooth(lsum((a.lin, 1.0), (b.lin, 1.0)), max(a.t, b.t), ta + tb, sq)
                m_ = self.smooth(lsum((a.lin, 1.0), (b.lin, -1.0)), max(a.t, b.t), ta - tb, sq)
                return Val(lsum((p_.lin, 0.25), (m_.lin, -0.25)), max(p_.t, m_.t))
            raise CompileError(f"cannot divide by a sequence: {_src(node)}")
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            inner = [self.box_comparisons(o) for o in (node.left, node.comparators[0])]
            if any(o is not None for o in inner):
                return self.lower(ast.Compare(inner[0] or node.left, node.ops, [inner[1] or node.comparators[0]]))
            return self.compare(node, None, -1, trace)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.FloorDiv)) \
                and not _leaves(node.right, self.names):
            return self.floor_op(node, trace)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and not _leaves(node.right, self.names):
            e = float(_evaluate(node.right, self.names, {}, self.n))
            a = self.lower(node.left)
            return self.smooth(a.lin, a.t, self.sub_trace(node.left), lambda v: v.abs() ** e if e != int(e) else v ** int(e))
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return self.gated_and(node, trace)
        if isinstance(node, (ast.BoolOp, ast.UnaryOp)):  # or / not over comparisons: each part, then a table
            parts = node.values if isinstance(node, ast.BoolOp) else [node.operand]
            names = [self.lower(p_).seq for p_ in parts]
            if any(nm is None for nm in names):
                raise CompileError(f"cannot compile {_src(node)}")
            sub = ast.BoolOp(node.op, [_parse(f"{nm}[i]") for nm in names]) if isinstance(node, ast.BoolOp) \
                else ast.UnaryOp(node.op, _parse(f"{names[0]}[i]"))
            return self.cat_val(sub)
        if isinstance(node, ast.IfExp) and not _leaves(node.test, self.names):
            return self.lower(node.body if bool(_evaluate(node.test, self.names, {}, self.n)) else node.orelse)
        if isinstance(node, ast.IfExp):
            c = self.lower(node.test)
            if c.seq is None:
                raise CompileError(f"cannot branch on {_src(node.test)}")
            a, b = self.lower(node.body), self.lower(node.orelse)
            diff = lsum((a.lin, 1.0), (b.lin, -1.0))
            ind = self.ind(c.seq, [1])
            ct = self.oh(c.seq)[1]
            if set(diff) <= {"1"}:
                return Val(lsum((b.lin, 1.0), (ind, diff.get("1", 0.0))), max(ct, b.t))
            t = next_mlp(max(a.t, b.t, ct))
            dst = self.b.slot(self.tmp("if"))
            self.b.unit(t, self.and_gate([ind]), lsum((diff, 2 / G)), [(dst, 1.0)])
            return Val(lsum((b.lin, 1.0), ({dst: 1.0}, 1.0)), t)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min", "abs"):
            args = [self.lower(a_) for a_ in node.args]
            t = next_mlp(max(a_.t for a_ in args))
            dst = self.b.slot(self.tmp(node.func.id))
            if node.func.id == "abs":
                (a,) = args
                self.b.ramp(t, a.lin, dst, 1.0, sharp=MAX_G)
                self.b.ramp(t, lsum((a.lin, -1.0)), dst, 1.0, sharp=MAX_G)
                return Val({dst: 1.0}, t)
            a, b = args
            sgn = 1.0 if node.func.id == "max" else -1.0  # max(a, b) = b + relu(a - b); min = b - relu(b - a)
            self.b.ramp(t, lsum((a.lin, sgn), (b.lin, -sgn)), dst, sgn, sharp=MAX_G)
            return Val(lsum((b.lin, 1.0), ({dst: 1.0}, 1.0)), t)
        # comparisons of numbers inside other arithmetic: each comparison is a sequence of its own
        boxed = self.box_comparisons(node)
        if boxed is not None:
            return self.lower(boxed)
        # any other function of one number (and categoricals): a piecewise-linear fit per joint value
        nums = sorted({s_ for s_, _ in leaves if not self.info[s_].cat})
        if len(nums) == 1:
            return self.smooth_expr(node, nums[0], sorted({s_ for s_, _ in leaves if self.info[s_].cat}))
        raise CompileError(f"cannot compile {_src(node)}")

    def floor_op(self, node, trace) -> Val:
        """a // m and a % m = a - m (a // m) for a number a: floor(a / m) as a sum of steps at the
        multiples of m in a's range."""
        m_ = float(_evaluate(node.right, self.names, {}, self.n))
        a = self.lower(node.left)
        ta = self.sub_trace(node.left).reshape(-1) / m_
        lo, hi = math.floor(float(ta.min())), math.floor(float(ta.max()))
        if hi - lo > 256:
            raise CompileError(f"too many steps for {_src(node)}")
        t = next_mlp(a.t)
        dst = self.b.slot(self.tmp("floor"))
        u = lsum((a.lin, 1.0 / m_))
        frac = (ta - ta.floor())
        ties = bool((frac == 0).any())
        nz = frac[frac > 0]
        delta = float(min(nz.min(), (1 - nz).min())) if len(nz) else 0.5
        span = max(abs(float(ta.min())), abs(float(ta.max()))) + 1
        sharp = min(Z_MAX / span, max(STEP_G, 40.0 / max(delta, 1e-6)))
        off = min(max(min(delta, 0.5) / 2, 20.0 / sharp), 0.25) if ties else 0.0  # exact integers sit 20 above a step
        for kk in range(lo + 1, hi + 1):  # floor(u) = lo + sum_k [u >= k]
            self.b.step(t, u, dst, 1.0, at=kk - off, sharp=sharp)
        fl = lsum(({dst: 1.0}, 1.0), (one(float(lo)), 1.0))
        if isinstance(node.op, ast.FloorDiv):
            return self.materialize(fl, t, trace())
        return self.materialize(lsum((a.lin, 1.0), (fl, -m_)), t, trace())

    def box_comparisons(self, node):
        """The expression with each comparison (or and/or/not) that reads a number replaced by a
        sequence of its own; None if there is none."""
        me, hit = self, []

        class R(ast.NodeTransformer):
            def generic_visit(self_, nd):
                if isinstance(nd, (ast.Compare, ast.BoolOp)) or (isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.Not)):
                    if any(not me.info[s_].cat for s_, _ in _leaves(nd, me.names)):
                        hit.append(nd)
                        return _parse(f"{me.as_seq(nd)}[i]")
                    return nd
                return super().generic_visit(nd)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return None
        out = R().visit(_rename(node, {}))
        return out if hit else None

    def sub_trace(self, node) -> torch.Tensor:
        lv = _leaves(node, self.names)
        return _evaluate(node, self.names, {(s_, ax): self.trace[s_] for s_, ax in lv}, self.n).double()

    def smooth(self, u: dict, ut: int, xs: torch.Tensor, f, conds: list | None = None, t: int | None = None,
               dst: str | None = None) -> Val:
        """f(u) for a number u with sample values xs: piecewise linear through PWL_KNOTS quantiles of
        xs, linear beyond them, as ramps (gated by the indicators `conds` if any)."""
        if float(xs.max() - xs.min()) < 1e-9:  # a constant
            return Val(one(float(f(xs.reshape(-1)[:1].double()).reshape(-1)[0])), -1)
        kx = _pwl_knots(xs, f)
        knots = kx.tolist()
        ky = f(kx).double().expand(len(kx))
        slopes = ((ky[1:] - ky[:-1]) / (kx[1:] - kx[:-1])).tolist()
        h = min(b_ - a_ for a_, b_ in zip(knots, knots[1:]))
        sharp = 8.0 / h
        t = next_mlp(ut) if t is None else t
        dst = dst or self.b.slot(self.tmp("fn"))
        conds = conds or []
        y0, s0 = float(ky[0]), slopes[0]
        base = lsum((u, s0), (one(y0 - s0 * knots[0]), 1.0))  # the line through the first segment
        if conds:
            span = (max(abs(v) for v in knots) + 1) * sharp * 4 + 4 * HARD
            extra = lsum(*[(c_, span) for c_ in conds], (one(-span * len(conds)), 1.0))
            self.b.unit(t, self.and_gate(conds), lsum((base, 2 / G)), [(dst, 1.0)])
        else:
            extra = None
        prev = s0
        for c_, sl in zip(knots[1:-1], slopes[1:]):
            if abs(sl - prev) > 1e-12:
                self.b.ramp(t, lsum((u, 1.0), (one(-c_), 1.0)), dst, sl - prev, sharp=sharp, gate_extra=extra)
            prev = sl
        return Val(lsum(({dst: 1.0}, 1.0), (base if not conds else {}, 1.0)), t)

    def smooth_expr(self, node, s_num: str, cats: list) -> Val:
        """A function of one numerical sequence and categoricals: one fit per joint categorical value."""
        u, ut = self.num(s_num)
        xs = self.trace[s_num]
        ax = {a for s_, a in _leaves(node, self.names) if s_ == s_num}.pop()
        if not cats:
            return self.smooth(u, ut, xs, lambda v: _evaluate(node, self.names, {(s_num, ax): v}, self.n))
        rows = self.leaf_values(cats)
        t = next_mlp(max([ut] + [self.oh(c_)[1] for c_ in cats]))
        dst = self.b.slot(self.tmp("fn"))
        for r_ in rows.tolist():
            vals = {(c_, a): torch.tensor(float(v), dtype=torch.float64) for c_, v in zip(cats, r_)
                    for s2, a in _leaves(node, self.names) if s2 == c_}
            conds = [self.ind(c_, [_cv(v)]) for c_, v in zip(cats, r_)]
            self.smooth(u, ut, xs, lambda v, vals=vals: _evaluate(node, self.names, {**vals, (s_num, ax): v}, self.n),
                        conds=conds, t=t, dst=dst)
        return Val({dst: 1.0}, t)

    def gated_product(self, fac, leaves: list, q: Val, trace) -> Val:
        """fac(categoricals) * q: one unit per joint value of the categoricals, gated by its
        indicator, with up = fac(value) * q."""
        rows = self.leaf_values(leaves)
        f = _evaluate(_rename(fac, {"k": "i", "j": "i"}), self.names,
                      {(s, "i"): rows[:, c] for c, s in enumerate(leaves)}, self.n).double().reshape(-1)
        f = f.expand(len(rows)) if f.numel() == 1 else f
        conds_t = max(self.oh(s)[1] for s in leaves)
        t = next_mlp(max(conds_t, q.t))
        dst = self.b.slot(self.tmp("prod"))
        for r_, fv in zip(rows.tolist(), f.tolist()):
            if fv:
                conds = [self.ind(s, [_cv(v)]) for s, v in zip(leaves, r_)]
                self.b.unit(t, self.and_gate(conds), lsum((q.lin, 2 * fv / G)), [(dst, 1.0)])
        return self.materialize({dst: 1.0}, t, trace())

    def compare(self, cmp, up: dict | None, ut: int, trace) -> Val:
        """A comparison of numbers as a step (times `up`, an indicator); == and != as two steps."""
        a, b = self.lower(cmp.left), self.lower(cmp.comparators[0])
        op = type(cmp.ops[0])
        left, right = cmp.left, cmp.comparators[0]
        if op in (ast.Lt, ast.LtE):
            a, b, left, right = b, a, right, left
            op = ast.Gt if op is ast.Lt else ast.GtE
        if op not in (ast.Gt, ast.GtE, ast.Eq, ast.NotEq):
            raise CompileError(f"cannot compare numerical values with {_src(cmp)}")
        d = (self.sub_trace(left) - self.sub_trace(right)).reshape(-1)
        span = float(d.abs().max()) + 1e-9
        nz = d.abs()[d.abs() > 0]
        ties = bool((d == 0).any())
        delta = float(torch.quantile(nz[:1_000_000], 1e-3)) if len(nz) else 1.0
        sharp = min(STEP_G, Z_MAX / span)
        ties = ties and len(torch.unique(d[:1_000_000])) <= 4 * CAT_MAX  # differences on a grid
        if ties:  # exact ties and wide gaps (values on a grid): switch halfway to the smallest gap, 20 off it
            sharp = min(Z_MAX / span, max(sharp, 40.0 / delta))
            half = delta / 2
        else:  # values closer than ~6 / sharp are at risk (and a tie reads ~0.01 off 0)
            half = 0.0
        t = next_mlp(max(a.t, b.t, ut))
        dst = self.b.slot(self.tmp("cmp"))
        diff = lsum((a.lin, 1.0), (b.lin, -1.0))
        if op is ast.Gt:
            self.b.step(t, diff, dst, 1.0, at=half if ties else 6.0 / sharp, up=up, sharp=sharp)
        elif op is ast.GtE:
            self.b.step(t, diff, dst, 1.0, at=-half if ties else -6.0 / sharp, up=up, sharp=sharp)
        else:  # [|d| < half]: a step up at -half and down at +half
            if not ties:
                half = 6.0 / sharp
            sgn = 1.0 if op is ast.Eq else -1.0
            self.b.step(t, diff, dst, sgn, at=-half, up=up, sharp=sharp)
            self.b.step(t, diff, dst, -sgn, at=half, up=up, sharp=sharp)
            if op is ast.NotEq:
                return self.materialize(lsum(({dst: 1.0}, 1.0), (up or one(), 1.0)), t, trace())
        return self.materialize({dst: 1.0}, t, trace())

    def gated_and(self, node, trace) -> Val:
        """`compare and cond and ...`: one numerical comparison (a step) times the categorical
        conditions (the step's `up`), else each part, then a table."""
        cmps = [p_ for p_ in node.values if not all(self.info[s].cat for s, _ in _leaves(p_, self.names))]
        cats = [p_ for p_ in node.values if p_ not in cmps]
        if len(cmps) == 1 and isinstance(cmps[0], ast.Compare) and len(cmps[0].ops) == 1:
            up, ut = None, -1
            if cats:
                cv = self.cat_val(cats[0] if len(cats) == 1 else ast.BoolOp(ast.And(), cats))
                up, ut = self.ind(cv.seq, [1]), self.oh(cv.seq)[1]
            return self.compare(cmps[0], up, ut, trace)
        names = [self.lower(p_).seq for p_ in node.values]
        if any(nm is None for nm in names):
            raise CompileError(f"cannot compile {_src(node)}")
        return self.cat_val(ast.BoolOp(ast.And(), [_parse(f"{nm}[i]") for nm in names]))

    # ----------------------------------------------------------------------------- heads
    def split(self, where):
        """The leaves of a predicate: query side, key side, and whether all are categorical."""
        lv = sorted(_leaves(where, self.names))
        q = [s for s, ax in lv if ax == "i"]
        k = [s for s, ax in lv if ax == "k"]
        return q, k, all(self.info[s].cat for s, _ in lv)

    def pred_table(self, where, q: list, k: list):
        A, B = self.leaf_values(q), self.leaf_values(k)
        vals = {(s, "i"): A[:, c:c + 1] for c, s in enumerate(q)}
        vals.update({(s, "k"): B[:, c][None] for c, s in enumerate(k)})
        P = _evaluate(where, self.names, vals, self.n)
        P = P.bool().expand(len(A), len(B)) if P.dim() > 0 else torch.full((len(A), len(B)), bool(P))
        return A, B, P

    def key_feats(self, k: list, B: torch.Tensor) -> tuple[list, int]:
        """Indicator features of each key's joint value: SiLU(M sum oh - M (m - 1))."""
        feats = []
        for b in B.tolist():
            conds = [self.ind(s, [_cv(v)]) for s, v in zip(k, b)]
            feats.append(lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0)) if conds else one(M))
        return feats, max([-1] + [self.oh(s)[1] for s in k])

    def predicate(self, where, q: list, k: list, weight: float) -> tuple[list, int, int, int | None]:
        """Channels scoring `weight` on the keys where a categorical predicate holds. Returns the
        channels, the most query channels on at once, the time the inputs are ready, and how many
        indicator channels each key has on (None: not indicators)."""
        A, B, P = self.pred_table(where, q, k)
        if not k:
            return [], 0, max([-1] + [self.oh(s)[1] for s in q]), 0
        if not q and len(k) == 1 and not self.has_oh(k[0]) and self.info[k[0]].cat:
            # a key-only predicate on a count: ramp features of the count, no one-hot
            u, t = self.num(k[0])
            vals = [_cv(v) for v in B[:, 0].tolist()]
            f = {v: float(p_) * weight for v, p_ in zip(vals, P[0].tolist())}
            knots, sharp = _grid_knots(self.info[k[0]].values, f)
            top = self.info[k[0]].hi
            return [Chan(k=lsum((u, sharp), (one(-sharp * c), 1.0)), w=w, kappa=sharp, kmax=sharp * (top - c) + 1)
                    for c, w in knots], 0, t, None
        feats, t = self.key_feats(k, B)
        if not q:
            return [Chan(k=f, w=weight * float(P[0, b])) for b, f in enumerate(feats)], 0, t, 1
        doms = [sorted({_cv(v) for v in A[:, c].tolist()}) for c in range(len(q))]
        pieces = []
        for b in range(len(B)):
            rows = {tuple(_cv(v) for v in r_) for r_, c_ in zip(A.tolist(), P[:, b].tolist()) if c_}
            pieces.append(_pieces(rows, doms))
        R = max(1, max(len(p_) for p_ in pieces))
        chans = []
        for b, f in enumerate(feats):
            for r in range(R):
                if r < len(pieces[b]):
                    conds = [self.ind(s, S) for s, S in zip(q, pieces[b][r]) if S is not None]
                    qf = lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0)) if conds else one(M)
                    chans.append(Chan(k=f, q=qf, w=weight))
                else:
                    chans.append(Chan(k=f, q={}, w=0.0))
        t = max([t] + [self.oh(s)[1] for s in q])
        return chans, int(P.sum(1).max()), t, R

    def finish(self, h: Head, q_act: int, per_key: int | None = None) -> Head:
        """Set the head's query and key norms. Keys of indicator channels, `per_key` of them on for
        every key, have an exact norm; other features ride on a large constant channel that fixes it."""
        n_on = sum(1 for c in h.chans if c.q is None)
        h.qn = M * math.sqrt(max(q_act + n_on, 1))
        if per_key is not None:
            h.kn = M * math.sqrt(max(per_key, 1))
        else:  # the constant must outweigh every channel by 1e4, or keys' norms differ by more than 1e-6
            big = 1e4 * max([M] + [c.kmax for c in h.chans])
            h.chans.append(Chan(k=one(big), q={}, w=0.0, kmax=big))
            h.kn = big
        return h

    def row_gap(self, s: str) -> float | None:
        """Whether two keys of one input ever hold equal values of s, and if so the smallest gap
        between unequal ones (its 0.1% quantile); None if they never tie."""
        T = self.trace[s].double()[:4096]
        d = (T[:, :, None] - T[:, None, :]).abs()
        off = ~torch.eye(self.n, dtype=torch.bool)[None].expand_as(d)
        d = d[off]
        if not bool((d == 0).any()):
            return None
        nz = d[d > 0]
        return float(torch.quantile(nz[:1_000_000], 1e-3)) if len(nz) else 1.0

    def tilt(self, score: dict, lo: float, hi: float, tau: float) -> list:
        """Two channels adding tau * score: keys (B + a s, B - a s) with s centered on the range."""
        mid, half = (lo + hi) / 2, max((hi - lo) / 2, 1e-6)
        a = 0.1 * B_KEY / half
        s_c = lsum((score, 1.0), (one(-mid), 1.0))
        return [Chan(k=lsum((one(B_KEY), 1.0), (s_c, a)), w=tau / 2, kappa=a, kmax=1.1 * B_KEY),
                Chan(k=lsum((one(B_KEY), 1.0), (s_c, -a)), w=-tau / 2, kappa=a, kmax=1.1 * B_KEY)]

    def scores(self, parts: list, tiebreak: bool = True):
        """Key channels adding a score: parts [(sequence, f, coef)] contribute coef * f(value) (f None:
        the value itself). Categorical parts are indicator channels (or ramps of a count with no
        one-hot), numerical ones a tilt; ties go to the earliest key. Returns the channels, the
        indicator channels each key has on, whether a constant channel must fix the key norm, the
        score's span in logits and the time its inputs are ready."""
        contrib, gaps, cont = [], [], False
        for s, f, coef in parts:
            info = self.info[s]
            if info.cat:
                vals = {v: coef * (f[v] if f is not None else v) for v in info.values}
                cv = sorted(set(vals.values()))
                gaps.append(min([b - a for a, b in zip(cv, cv[1:])] + [1.0]) if len(cv) > 1 else 1.0)
                contrib.append((s, vals, min(cv), max(cv), coef))
            else:
                if f is not None:
                    raise CompileError(f"cannot score a function of the numerical {s}")
                g_ = self.row_gap(s)
                if g_ is None:  # no two keys ever tie: nothing to break
                    cont = True
                else:  # ties are real, and break to the earliest key
                    gaps.append(g_ * abs(coef))
                lo_, hi_ = sorted((coef * info.lo, coef * info.hi))
                contrib.append((s, None, lo_, hi_, coef))
        gap = 0.0 if cont else 0.5 * min(gaps + [2.0])
        tau = TILT_CONT if gap == 0 else 2 * HARD * self.n / gap
        chans, per_key, big, t = [], 0, False, -1
        lo = sum(c[2] for c in contrib)
        hi = sum(c[3] for c in contrib)
        for s, vals, lo_, hi_, coef in contrib:
            if vals is None:
                u, ut = self.num(s)
                chans += self.tilt(lsum((u, coef)), lo_, hi_, tau)
                big, t = True, max(t, ut)
            elif self.has_oh(s):
                oh, ot = self.oh(s)
                chans += [Chan(k=lsum((oh[v], M)), w=tau * val) for v, val in vals.items() if v in oh]
                per_key, t = per_key + 1, max(t, ot)
            else:
                u, ut = self.num(s)
                knots, sharp = _grid_knots(self.info[s].values, vals)
                top = self.info[s].hi
                chans += [Chan(k=lsum((u, sharp), (one(-sharp * kc), 1.0)), w=tau * w, kappa=sharp,
                               kmax=sharp * (top - kc) + 1) for kc, w in knots]
                big, t = True, max(t, ut)
        if tiebreak and gap > 0:
            eps = gap / (2 * self.n)
            chans += [Chan(k={f"pos{p}": M}, w=-tau * eps * p) for p in range(self.n)]
            per_key += 1
            lo -= eps * (self.n - 1)
        return chans, per_key, big, tau * (hi - lo), t

    def select(self, where, values: list, score_parts: list | None = None, tiebreak: bool = True,
               note: str = "") -> int:
        """One head: the keys where `where` holds, uniformly, or the one of them with the largest
        score, ties to the earliest; copies `values` [(src form, dst slot)]. A predicate over
        numerical values selects through per-position flags. Returns the head's time."""
        q, k, cat = self.split(where)
        chans, sch, s_on, big, span, t_in = [], [], 0, False, 0.0, -1
        if score_parts:
            sch, s_on, big, span, t_in = self.scores(score_parts, tiebreak)
        weight = HARD + 1.2 * span
        if not cat:
            flags, ft = self.flags(where)
            for h_, fl in enumerate(flags):
                chans.append(Chan(k={f"pos{h_}": M}, q=lsum((fl, M)), w=weight))
            q_act, per_key, t_in = self.n, 1, max(t_in, ft)
        else:
            pc, q_act, pt, per_key = self.predicate(where, q, k, weight)
            chans += pc
            t_in = max(t_in, pt)
        h = Head(chans=chans + sch, note=note)
        for src, dst in values:
            h.v.append(src)
            h.g.append(None)
            h.out.append((dst, len(h.v) - 1, 1.0))
            t_in = max(t_in, self._ready(src))
        exact = per_key is not None and not big
        self.finish(h, q_act, (per_key + s_on) if exact else None)
        t = next_attn(t_in)
        self.b.head(t, h)
        return t

    # ----------------------------------------------------------------------------- numerical predicates
    def gathered(self, s: str) -> tuple[list, int]:
        """s at every position, at every token: one positional head per position."""
        key = ("gather", s)
        if key not in self.cache:
            u, ut = self.num(s)
            t = next_attn(ut)
            dsts = []
            for h_ in range(self.n):
                dst = self.b.slot(self.tmp(f"{s}@{h_}"))
                head = Head(chans=[Chan(k={f"pos{p}": M}, q=one(M) if p == h_ else {}, w=HARD) for p in range(self.n)],
                            note=f"gather {s}[{h_}]")
                head.v, head.g, head.out = [u], [None], [(dst, 0, 1.0)]
                self.finish(head, 1, per_key=1)
                self.b.head(t, head)
                dsts.append({dst: 1.0})
            self.cache[key] = (dsts, t)
        return self.cache[key]

    def flags(self, where) -> tuple[list, int]:
        """flag_h = where(query, key h) for each position h, as 0/1 forms at the query."""
        key = ("flags", _src(where))
        if key in self.cache:
            return self.cache[key]
        q, k, _ = self.split(where)
        out, tmax = [], -1
        for h_ in range(self.n):
            sub = {}
            for s in sorted(set(k) - {"__pos"}):
                g_, _ = self.gathered(s)
                gname = f"{s}@@{h_}"
                if gname not in self.info:
                    src = self.info[s]
                    self.info[gname] = SeqInfo(gname, src.cat, src.values, num=g_[h_], num_t=self._ready(g_[h_]))
                    self.names.add(gname)
                    self.trace[gname] = self.trace[s][:, h_:h_ + 1].expand_as(self.trace[s])
                sub[s] = gname

            class R(ast.NodeTransformer):
                def visit_Subscript(self_, nd):
                    if isinstance(nd.slice, ast.Name) and nd.slice.id == "k" and isinstance(nd.value, ast.Name):
                        return ast.Subscript(ast.Name(sub[nd.value.id], ast.Load()), ast.Name("i", ast.Load()), ast.Load())
                    self_.generic_visit(nd)
                    return nd

                def visit_Name(self_, nd):
                    return ast.Constant(h_) if nd.id == "k" else nd
            node = ast.fix_missing_locations(R().visit(_rename(where, {})))
            v = self.lower(node)
            if v.seq is not None:
                form, t = self.ind(v.seq, [1]), self.oh(v.seq)[1]
            else:
                form, t = v.lin, v.t
            out.append(form)
            tmax = max(tmax, t)
        self.cache[key] = (out, tmax)
        return out, tmax

    # ----------------------------------------------------------------------------- counts
    def count(self, name: str, where, nonempty: bool = False) -> tuple[dict, int, tuple | None]:
        """The number of keys where `where` holds, as a form ready at time t; with `nonempty`, also
        the indicator [count >= 1] and its time."""
        q, k, cat = self.split(where)
        n = self.n
        at_least_one = {c: 1.0 for c in range(1, n + 1)}
        if not cat:
            flags, t = self.flags(where)
            cnt = lsum(*[(f, 1.0) for f in flags])
            ne = None
            if nonempty:
                tt = next_mlp(t)
                dst = self.b.slot(self.tmp(f"{name}>0"))
                self.b.grid_fn(tt, cnt, list(range(n + 1)), at_least_one, dst)
                ne = ({dst: 1.0}, tt)
            return cnt, t, ne
        A, B, P = self.pred_table(where, q, k)
        if not k:  # every key or none, by the query
            if not q:
                c = float(n if bool(P.all()) else 0)
                return one(c), -1, ((one(1.0) if c else {}), -1) if nonempty else None
            vname = self.tmp("all")
            self.trace[vname] = _evaluate(where, self.names, {(s, "i"): self.trace[s] for s in q}, n).long() \
                .expand(self.x.shape[0], n)
            self.declare(vname)
            self.table(vname, q, lambda rows: _evaluate(where, self.names, {
                (s, "i"): rows[:, c_] for c_, s in enumerate(q)}, n))
            u, t = self.num(vname)
            return lsum((u, float(n))), t, (u, t) if nonempty else None
        if len(k) == 1:
            # a uniform head averages the key's one-hot (a histogram); the MLP adds what the predicate selects
            oh, ot = self.oh(k[0])
            h = Head(note=f"histogram of {k[0]}")
            hist = {}
            for c_, bv in enumerate(B[:, 0].tolist()):
                dst = self.b.slot(self.tmp(f"hist_{k[0]}={_cv(bv)}"))
                h.v.append(oh[_cv(bv)])
                h.g.append(None)
                h.out.append((dst, c_, 1.0))
                hist[c_] = dst
            th = next_attn(ot)
            self.b.head(th, h)
            if not q:
                cnt = lsum(*[({hist[b_]: 1.0}, float(n) * float(P[0, b_])) for b_ in range(len(B))])
                ne = None
                if nonempty:
                    tt = next_mlp(th)
                    dst = self.b.slot(self.tmp(f"{name}>0"))
                    self.b.grid_fn(tt, cnt, list(range(n + 1)), at_least_one, dst)
                    ne = ({dst: 1.0}, tt)
                return cnt, th, ne
            t = next_mlp(max([th] + [self.oh(s)[1] for s in q]))
            dst = self.b.slot(self.tmp(name))
            ne_dst = self.b.slot(self.tmp(f"{name}>0")) if nonempty else None
            for a, row in zip(A.tolist(), P.tolist()):
                conds = [self.ind(s, [_cv(v)]) for s, v in zip(q, a)]
                cnt_a = lsum(*[({hist[b_]: 1.0}, float(n)) for b_, p_ in enumerate(row) if p_])
                if cnt_a:
                    self.b.unit(t, self.and_gate(conds), lsum((cnt_a, 2 / G)), [(dst, 1.0)])
                    if nonempty:
                        knots, sharp = _grid_knots(list(range(n + 1)), at_least_one)
                        big = sharp * (n + 2) + 4 * HARD
                        extra = lsum(*[(c_, big) for c_ in conds], (one(-big * len(conds)), 1.0))
                        for kc, w in knots:
                            self.b.ramp(t, lsum((cnt_a, 1.0), (one(-kc), 1.0)), ne_dst, w, sharp=sharp, gate_extra=extra)
            return {dst: 1.0}, t, ({ne_dst: 1.0}, t) if nonempty else None
        # several key inputs: a head selects them and the query itself, whose weight on itself is
        # 1 / (count + 1 - P(i, i)), read by gating each position's value channel by the query's own position
        self_name = self.tmp("self")
        pairs = [(s_, "i") for s_ in q] + [(s_, "k") for s_ in k]
        self.trace[self_name] = _evaluate(where, self.names, {(s, ax): self.trace[s] for s, ax in pairs}, n).long() \
            .expand(self.x.shape[0], n)
        ps = self.declare(self_name)
        if len(ps.values) > 1:
            both = sorted(set(q) | set(k))
            self.table(self_name, both, lambda rows: _evaluate(where, self.names, {
                (s, ax): rows[:, both.index(s)] for s, ax in pairs}, n))
        else:
            ps.num, ps.num_t = one(float(ps.values[0])), -1
        chans, q_act, t_in, R = self.predicate(where, q, k, HARD)
        if ps.values != [1]:
            for p in range(n):
                conds = [{f"pos{p}": 1.0}] + ([self.ind(self_name, [0])] if len(ps.values) > 1 else [])
                qf = lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0))
                chans.append(Chan(k={f"pos{p}": M}, q=qf, w=HARD))
            if len(ps.values) > 1:
                t_in = max(t_in, self.oh(self_name)[1])
        h = Head(chans=chans, note=f"{name}: 1 / width")
        inv = self.b.slot(self.tmp(f"inv_{name}"))
        for p in range(n):
            h.v.append({f"pos{p}": 1.0})
            h.g.append(lsum(({f"pos{p}": 1.0}, 2 * M), (one(-M), 1.0)))
            h.out.append((inv, p, 1.0))
        self.finish(h, q_act + 1, per_key=R + (0 if ps.values == [1] else 1))
        th = next_attn(t_in)
        self.b.head(th, h)
        t = next_mlp(th)
        grid = [1.0 / w for w in range(1, n + 1)]
        dst = self.b.slot(self.tmp(name))
        ne_dst = self.b.slot(self.tmp(f"{name}>0")) if nonempty else None
        for c in ps.values:
            conds = [self.ind(self_name, [c])] if len(ps.values) > 1 else []
            targets = [(dst, {g_: float(round(1 / g_) - (1 - c)) for g_ in grid})]
            if nonempty:
                targets.append((ne_dst, {g_: float(round(1 / g_) - (1 - c) >= 1) for g_ in grid}))
            for d_, f in targets:
                knots, sharp = _grid_knots(grid, f)
                big = sharp * 2 + 4 * HARD
                extra = lsum(*[(c_, big) for c_ in conds], (one(-big * len(conds)), 1.0)) if conds else None
                for kc, w in knots:
                    self.b.ramp(t, lsum(({inv: 1.0}, 1.0), (one(-kc), 1.0)), d_, w, sharp=sharp, gate_extra=extra)
        return {dst: 1.0}, t, ({ne_dst: 1.0}, t) if nonempty else None

    # ----------------------------------------------------------------------------- statements
    def set_seq(self, name: str, num: dict | None = None, num_t: int = 0, oh: dict | None = None, oh_t: int = 0):
        info = self.info.get(name) or self.declare(name)
        if num is not None:
            info.num, info.num_t = num, num_t
        if oh is not None:
            info.oh, info.oh_t = oh, oh_t
        return info

    def empties(self, where: str) -> bool:
        env = _Env(self.x)
        env.seqs.update(self.trace)
        return not bool(env.eval(where, "ik").bool().any(-1).all())

    def fix_default(self, name: str, info: SeqInfo, ne: tuple, default: float) -> None:
        """Where nothing was selected, the default: out = default + [nonempty] (raw - default)."""
        ne_form, ne_t = ne
        if info.oh is not None:
            t = next_mlp(max(info.oh_t, ne_t))
            new = {}
            for v, f in info.oh.items():
                dst = self.b.slot(self.tmp(f"{name}={v}"))
                self.b.unit(t, self.and_gate([ne_form]), lsum((f, 2 / G)), [(dst, 1.0)])
                new[v] = {dst: 1.0}
            d = _cv(default)
            new[d] = lsum((new.get(d, {}), 1.0), (one(), 1.0), (ne_form, -1.0))
            info.oh, info.oh_t, info.num = new, t, None
        else:
            raw, rt = self.num(name)
            t = next_mlp(max(rt, ne_t))
            dst = self.b.slot(self.tmp(f"{name}~fix"))
            self.b.unit(t, self.and_gate([ne_form]), lsum((raw, 2 / G), (one(-default), 2 / G)), [(dst, 1.0)])
            info.num, info.num_t, info.oh = lsum(({dst: 1.0}, 1.0), (one(default), 1.0)), t, None

    def reduce(self, st: Reduce) -> None:
        where = _parse(st.where)
        of = _parse(st.of)
        of_leaves = sorted(_leaves(of, self.names))
        name = st.name
        info = self.declare(name)
        if st.how == "sum":
            if of_leaves and where_is_true(where):
                (s, _), = of_leaves
                u, ut = self.num(s)
                h = Head(note=f"{name}: n times the mean of {s}")
                dst = self.b.slot(self.tmp(name))
                h.v, h.g, h.out = [u], [None], [(dst, 0, float(self.n))]
                t = next_attn(ut)
                self.b.head(t, h)
                self.set_seq(name, num={dst: 1.0}, num_t=t)
                return
            if of_leaves:
                raise CompileError(f"cannot compile a sum over a selection: {st}")
            cnt, t, _ = self.count(name, where)
            self.set_seq(name, num=lsum((cnt, float(_evaluate(of, self.names, {}, self.n)))), num_t=t)
            return
        if not of_leaves:
            raise CompileError(f"cannot compile a reduction of a constant: {st}")
        (s, _), = of_leaves
        src = self.info[s]
        values, new_oh = [], {}
        if st.how in ("argmax", "argmin"):
            for p in range(self.n):
                dst = self.b.slot(self.tmp(f"{name}={p}"))
                values.append(({f"pos{p}": 1.0}, dst))
                new_oh[p] = {dst: 1.0}
        elif st.how in ("max", "min") and src.cat and self.has_oh(s):
            oh, _ = self.oh(s)  # the selected key's value, one-hot
            for v, f in oh.items():
                dst = self.b.slot(self.tmp(f"{name}={v}"))
                values.append((f, dst))
                new_oh[v] = {dst: 1.0}
        elif st.how in ("max", "min", "mean"):
            u, _ = self.num(s)
            dst = self.b.slot(self.tmp(name))
            values.append((u, dst))
        else:
            raise CompileError(f"cannot compile reduction {st.how!r}")
        sign = 1.0 if st.how in ("max", "argmax") else -1.0
        parts = [(s, None, sign)] if st.how != "mean" else None
        t = self.select(where, values, parts, note=f"{name} = {st.how} {st.of} where {st.where}")
        if new_oh:
            self.set_seq(name, oh=new_oh, oh_t=t)
        else:
            self.set_seq(name, num={values[0][1]: 1.0}, num_t=t)
        if self.empties(st.where):
            _, _, ne = self.count(self.tmp(f"{name}_n"), where, nonempty=True)
            self.fix_default(name, info, ne, st.default)
            if info.cat and _cv(st.default) not in info.values:
                info.values = sorted(info.values + [_cv(st.default)])

    def gather(self, st: Gather) -> None:
        at = _parse(st.at)
        n = self.n
        lv = sorted(_leaves(at, self.names))
        src = self.info[st.of]
        if lv and lv[0][0] != "__pos":
            (s, _), = lv
            where = _parse(f"k == min(max({s}[i], 0), {n - 1})")
        else:
            where = _parse(f"k == min(max({st.at}, 0), {n - 1})")
        values, new_oh = [], {}
        if src.cat and self.has_oh(st.of):
            oh, _ = self.oh(st.of)
            for v, f in oh.items():
                dst = self.b.slot(self.tmp(f"{st.name}={v}"))
                values.append((f, dst))
                new_oh[v] = {dst: 1.0}
        else:
            u, _ = self.num(st.of)
            dst = self.b.slot(self.tmp(st.name))
            values.append((u, dst))
        t = self.select(where, values, note=f"{st.name} = {st.of}[{st.at}]")
        self.declare(st.name)
        if new_oh:
            self.set_seq(st.name, oh=new_oh, oh_t=t)
        else:
            self.set_seq(st.name, num={values[0][1]: 1.0}, num_t=t)

    # ----------------------------------------------------------------------------- program
    def compile(self) -> TGATransformer:
        self._oh_slots: dict = {}
        p = self.prog
        oh_demand = self.oh_demand()
        for st in p.stmts:
            if isinstance(st, Let):
                self.declare(st.name)
                self.let(st.name, _parse(st.expr), want_oh=st.name in oh_demand)
            elif isinstance(st, Count):
                self.declare(st.name)
                cnt, t, _ = self.count(st.name, _parse(st.where))
                self.set_seq(st.name, num=cnt, num_t=t)
            elif isinstance(st, Reduce):
                self.reduce(st)
            elif isinstance(st, Gather):
                self.gather(st)
        self.ret(p.ret)
        return self.b.build()

    def oh_demand(self) -> set:
        """Sequences some consumer reads one-hot: predicate inputs, pointers, value answers, inputs of
        tables with several inputs."""
        names = {"x"} | {st.name for st in self.prog.stmts}
        out = set()
        for st in self.prog.stmts:
            if isinstance(st, (Count, Reduce)):
                out |= {s for s, _ in _leaves(_parse(st.where), names)}
            if isinstance(st, Gather):
                out |= {s for s, _ in _leaves(_parse(st.at), names)}
            if isinstance(st, Let):
                lv = _leaves(_parse(st.expr), names)
                if len(lv) > 1:
                    out |= {s for s, _ in lv}
        r = self.prog.ret
        if isinstance(r, (Value, Seq)) and self.spec.task_type == "dist":
            out |= {s for s, _ in _leaves(_parse(r.of), names)}
        return out

    def ret(self, r) -> None:
        n, b = self.n, self.b
        classes = self.spec.n_classes(n, self.vocab)
        if isinstance(r, Point):
            specs = []  # (sequence, f or None, sign)
            for e in _tuple_parts(r.key):
                node = _parse(e)
                sgn = 1.0
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                    sgn, node = -1.0, node.operand
                node = _rename(node, {"j": "i"})
                lv = sorted(_leaves(node, self.names))
                if not lv:
                    continue  # a constant does not move the argmax
                if _is_leaf(node, self.names):
                    specs.append((lv[0][0], None, sgn))
                elif len(lv) == 1 and self.info[lv[0][0]].cat:
                    s, info = lv[0][0], self.info[lv[0][0]]
                    vals = torch.tensor(info.values, dtype=torch.float64)
                    fv = _evaluate(node, self.names, {(s, "i"): vals}, n).double().expand(len(vals))
                    specs.append((s, {v: float(f) for v, f in zip(info.values, fv.tolist())}, sgn))
                else:
                    specs.append((self.as_seq(node), None, sgn))
            if not specs:
                specs = [("__pos", {p_: 0.0 for p_ in range(n)}, 1.0)]
            # a part with continuous values has no ties, so the parts after it never decide
            for c_, (s, f, sgn) in enumerate(specs):
                if not self.info[s].cat and len(torch.unique(self.trace[s])) > 4 * CAT_MAX:
                    specs = specs[:c_ + 1]
                    break
            # lexicographic: each part outweighs the whole range of the parts after it
            parts, acc = [], 0.0
            for s, f, sgn in reversed(specs):
                info = self.info[s]
                if info.cat:
                    vals = sorted({sgn * (f[v] if f else v) for v in info.values})
                else:
                    vals = sorted({sgn * v for v in torch.unique(self.trace[s].double()).tolist()})
                gap = min([bb - aa for aa, bb in zip(vals, vals[1:])] + [1.0])
                w = 1.5 * acc / gap + 1.0 if parts else 1.0
                parts.insert(0, (s, f, sgn * w))
                acc += w * (vals[-1] - vals[0])
            ans = [b.slot(f"ans{p}") for p in range(n)]
            self.select(_parse("True"), [({f"pos{p}": 1.0}, ans[p]) for p in range(n)], parts, note="readout: " + r.key)
            b.answer = [{a: 1.0} for a in ans]
            return
        (s, _), = sorted(_leaves(_parse(r.of), self.names))
        if self.spec.task_type == "dist":  # the logits read the one-hot, which may be any linear form
            oh, _ = self.oh(s)
            b.answer = [oh.get(v, {}) for v in range(classes)]
        else:
            b.answer = [self.num(s)[0]]


def _is_leaf(node, seqs: set) -> bool:
    """`s[ax]` for a sequence s and an axis, or a bare axis."""
    if isinstance(node, ast.Name):
        return node.id in AXES
    return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in seqs \
        and isinstance(node.slice, ast.Name) and node.slice.id in AXES


def where_is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _pieces(rows: set, doms: list) -> list:
    """Disjoint product sets covering `rows` (tuples over len(doms) leaves): each piece a list of
    per-leaf value sets, None where it is the whole domain."""
    if not rows:
        return []
    if not doms:
        return [[]]
    groups: dict = {}
    for v in doms[0]:
        sub = frozenset(r[1:] for r in rows if r[0] == v)
        if sub:
            groups.setdefault(sub, set()).add(v)
    out = []
    for sub, vs in groups.items():
        S0 = None if vs == set(doms[0]) else sorted(vs)
        for rest in _pieces(set(sub), doms[1:]):
            out.append([S0] + rest)
    return out


def compile_program(prog: Program, x: torch.Tensor | None = None) -> TGATransformer:
    """A TGA model that runs the program, built block by block with no training. `x`: inputs to
    learn the sequences' values from (default: every input of a small discrete task, else 32k
    samples)."""
    return _Compiler(prog, x).compile()


# ------------------------------------------------------------------------------------------ checks
@torch.no_grad()
def trace_errors(prog: Program, x: torch.Tensor | None = None, n_samples: int = 4096, seed: int = 1) -> dict:
    """Compile `prog` and read every sequence it computes off the model's final residual stream,
    against the program's own trace: {name: (largest error, time ready, representation)}. A
    debugging view: the first sequence with a large error is where a block went wrong."""
    c = _Compiler(prog)
    model = c.compile()
    if x is None:
        x = sample_batch(prog.task, prog.n, n_samples, generator=step_generator(60_000 + seed, 0))[0]
    h = model._embed_inputs(x)
    for block in model.blocks:
        h = block(h)
    h = h.double()
    idx = c.b.slots

    def read(form):
        out = torch.zeros(h.shape[:2], dtype=torch.float64)
        for s_, coef in form.items():
            out += coef * (h[..., idx[s_]] / C if s_ == "1" else h[..., idx[s_]])
        return out

    trace = {k: v.double() if not v.dtype == torch.bool else v.double()
             for k, v in c.prog.trace(x).items()}
    out = {}
    for name, info in c.info.items():
        if name not in trace:
            continue
        want = trace[name].expand(h.shape[:2])
        errs = []
        if info.num is not None:
            errs.append(("num", (read(info.num) - want).abs(), info.num_t))
        if info.oh is not None:
            e = torch.stack([(read(f) - ((want - v).abs() < 1e-5).double()).abs() for v, f in info.oh.items()]).amax(0)
            errs.append(("oh", e, info.oh_t))
        tol = 0.05 + 0.05 * float(want.std()) if want.numel() > 1 else 0.05
        for kind, e, t in errs:
            out[f"{name}:{kind}"] = {"max": round(float(e.max()), 5), "bad": round(float((e > tol).double().mean()), 5),
                                     "t": t}
    return out


@torch.no_grad()
def check(prog: Program, model: TGATransformer, n_samples: int = 65_536, seed: int = 0) -> dict:
    """Agreement between a compiled model and its program (and the task): for answers at every
    token, the share of tokens."""
    x, y = sample_batch(prog.task, prog.n, n_samples, generator=step_generator(30_000 + seed, 0))
    out = model(x)
    p = prog.run(x)
    if get_task(prog.task).task_type == "dist":
        a = out.argmax(-1)
        return {"model_vs_program": float((a == p).float().mean()), "model_vs_task": float((a == y).float().mean()),
                "program_vs_task": float((p == y).float().mean())}
    o = out[..., 0]
    rm = lambda u, v: float(((u - v) ** 2).mean().sqrt())  # noqa: E731
    return {"model_vs_program": rm(o, p), "model_vs_task": rm(o, y), "program_vs_task": rm(p, y)}


@torch.no_grad()
def agreement(a: torch.nn.Module, b: torch.nn.Module, task: str, n: int, n_samples: int = 65_536, seed: int = 0) -> float:
    """How often two models give the same answer (a position task), or 1 - RMSE / sd(b) (a scalar one)."""
    x, _ = sample_batch(task, n, n_samples, generator=step_generator(40_000 + seed, 0))
    oa, ob = a(x), b(x)
    if get_task(task).task_type == "dist":
        return float((oa.argmax(-1) == ob.argmax(-1)).float().mean())
    return 1.0 - float(((oa - ob) ** 2).mean().sqrt() / ob.std())


# ------------------------------------------------------------------------------------------ by hand
def hand_argmax(n: int) -> TGATransformer:
    """argmax over n values, written matrix by matrix: one layer, one head, no MLP.

    Residual slots: 0 the constant 1000, 1 the value x, 2..n+1 the token's position (one-hot),
    n+2..2n+1 the answer. Every RMSNorm sees a norm of about 1000, so it scales the residual by
    sqrt(d) / 1000. The key is (B + a x, B - a x); the query is (M, M) with gains (g, -g), so the
    logit is about g sqrt(d) a x / B, increasing in x. The value is the position one-hot, written to
    the answer slots and read out by the unembedding."""
    d = 2 * n + 2
    c0 = 1000.0
    cfg = ModelConfig(task="argmax", seq_len=n, d_model=d, n_layers=1, n_heads=1, n_kv_heads=1, mlp_dim=1)
    model = TGATransformer(cfg)
    r = math.sqrt(d) / c0                     # what RMSNorm multiplies the residual by
    a, g = 0.5, 4e4
    W = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    W["val_embed.weight"][1, 0] = 1.0                         # x into slot 1
    for i in range(n):
        W["pos_embed.weight"][i, 0] = c0                      # the constant
        W["pos_embed.weight"][i, 2 + i] = 1.0                 # the position
    for k in ("blocks.0.pre_attn_norm.weight", "blocks.0.pre_mlp_norm.weight", "final_norm.weight"):
        W[k].fill_(1.0)
    att = "blocks.0.attn."
    W[att + "k_proj.weight"][0, 0] = B_KEY / (r * c0)         # k0 = B + a x
    W[att + "k_proj.weight"][0, 1] = a / r
    W[att + "k_proj.weight"][1, 0] = B_KEY / (r * c0)         # k1 = B - a x
    W[att + "k_proj.weight"][1, 1] = -a / r
    W[att + "q_proj.weight"][0, 0] = M / (r * c0)             # q = (M, M)
    W[att + "q_proj.weight"][1, 0] = M / (r * c0)
    W[att + "q_norm"][0, 0], W[att + "q_norm"][0, 1] = g / math.sqrt(d), -g / math.sqrt(d)
    for p in range(n):
        W[att + "v_proj.weight"][2 + p, 2 + p] = 1.0 / r      # v = the key token's position one-hot
        W[att + "o_proj.weight"][n + 2 + p, 2 + p] = 1.0      # into the answer slots
    W[att + "gate_proj.weight"][:, 0] = M / (r * c0)          # output gate open
    for p in range(n):
        W["unembed.weight"][p, n + 2 + p] = HARD / r          # logit p = HARD * answer slot p
    model.load_state_dict(W)
    return model.eval()
