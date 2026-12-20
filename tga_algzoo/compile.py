"""Compile programs (`program.py`) into TGA weights.

A program's statements become heads and MLP units of a `TGATransformer`, with no training. Three
ideas make TGA's nonlinearities tame enough to write weights by construction:

- A constant direction. Every position embedding carries a large constant `C` in one residual
  slot, and every other slot stays small (values, counts and flags of size ~10). The residual's
  norm then varies by a factor of about 1e-4 across inputs, so each RMSNorm is a fixed scale
  `sqrt(d) / C`: reads are linear in the slots, and all of a token's reads share the same small
  error factor, which leaves signs and comparisons exact.
- SiLU in its two regimes. A pre-activation of `M` or more is in SiLU's linear regime, and one of
  0 is exactly 0, so q and k vectors can be one-hot (positions) or near-constant (a large constant
  channel plus a small linear term, for comparing values). Inside the MLP, SiLU differences make
  sharp steps (`SiLU(z + 0.5) - SiLU(z - 0.5)`) and `SiLU(G z) / G` makes ramps, so counts,
  comparisons and integer lookups are sums of steps and ramps.
- Gains for hardness. The query gain is free, so a head's softmax can be made as hard as needed.

Statements and their blocks:

- `Count(name, "x[k] > x[i]" [and a position condition])`: one positional head per position
  gathers every value to every token (once per program), then a pair of step units per position
  adds up the comparisons; a position condition masks the units through their `up` input.
- `Reduce(name, "max" | "min", "x[k]")`: one head whose key is a near-constant vector tilted by
  the value, with a large query gain: attention to the largest (or smallest) value.
- `Gather(name, "x", "{...}[i]")` or `"(i + s) % n"`: a positional head.
- `Let(name, ...)`: MLP units: a comparison of two values (`a[i] >= b[i]`), an integer test
  (`v[i] == t`, `v[i] in (...)`, `v[i] >= t`, `min(v[i], t)`).
- `Point(cond)`: an MLP flag for the condition, then the readout head selects the flagged token
  and reads its position. `Point("(not b[j], x[j])")`: the readout head maximizes x[j] - 100 b[j].
- `Average("x[j]", cond)`: the readout head averages the value over the flagged tokens.

`compile_program` schedules each statement at the first layer whose residual holds its inputs, then
allocates slots, heads and units. The `Builder` below is the block library; `hand_argmax` writes a
whole model by hand, matrix by matrix.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field

import torch

from .models import ModelConfig, TGATransformer
from .program import Average, Count, Gather, Let, Point, Program, Reduce

C = 1000.0       # the constant slot's size
M = 20.0         # an "on" SiLU pre-activation (linear regime)
B_KEY = 20.0     # constant channel of a value-comparing key
STEP_G = 2e4     # sharpness of value comparisons: values closer than ~1e-3 can compare wrongly
RAMP_G = 30.0    # sharpness of integer ramps
HARD = 40.0      # logit margin of a hard selection
SELF_G = 40.0    # gate sharpness of a one-hot product


@dataclass
class Head:
    """One attention head, in channel coordinates. Every entry is (slot, coefficient): the
    pre-activation is the sum of coefficient times the slot's value ("1" is the constant 1)."""

    q: dict = field(default_factory=dict)      # channel -> [(slot, coef)]
    k: dict = field(default_factory=dict)
    v: dict = field(default_factory=dict)
    g: dict = field(default_factory=dict)      # output-gate pre-activations
    gain: object = None                        # head_dim -> {channel: q gain}
    out: list = field(default_factory=list)    # [(dst slot, channel, coef)]
    note: str = ""


@dataclass
class Unit:
    """One SwiGLU unit: down += SiLU(gate) * up."""

    gate: list
    up: list
    down: list   # [(dst slot, coef)]


@dataclass
class Layer:
    heads: list = field(default_factory=list)
    units: list = field(default_factory=list)


class Builder:
    """A TGA model under construction: named residual slots, and heads and units per layer."""

    def __init__(self, task: str, n: int, discrete: bool = False, input_range: int | None = None):
        self.task, self.n, self.discrete = task, n, discrete
        self.input_range = input_range or n
        self.slots: dict[str, int] = {}
        self.layers: list[Layer] = []
        self.const = self.slot("1")
        for i in range(n):
            self.slot(f"pos{i}")
        if discrete:
            for t in range(self.input_range):
                self.slot(f"tok{t}")
        else:
            self.slot("x")
        self.answer: list[str] = []

    def slot(self, name: str) -> str:
        if name not in self.slots:
            self.slots[name] = len(self.slots)
        return name

    def layer(self, i: int) -> Layer:
        while len(self.layers) <= i:
            self.layers.append(Layer())
        return self.layers[i]

    # ------------------------------------------------------------------------------- heads
    def positional_head(self, li: int, target: dict[int, int], values: list[tuple[str, str]], note: str = "") -> None:
        """Each query position i attends to key position target[i] and copies value slots
        [(src, dst)]."""
        n = self.n
        h = Head(note=note)
        for c in range(n):
            q = [(f"pos{i}", M) for i in range(n) if target[i] == c]
            if q:
                h.q[c] = q
            h.k[c] = [(f"pos{c}", M)]
        # one-hot q and k of norm sqrt(D) each: the matching key scores gain * sqrt(D)
        h.gain = lambda D: {c: HARD / math.sqrt(D) for c in range(n)}
        self._values(h, values)
        for src, dst in values:
            self.slot(dst)
        self.layer(li).heads.append(h)

    def uniform_head(self, li: int, values: list[tuple[str, str]], note: str = "") -> None:
        """Attention spread evenly over every token (no query or key)."""
        h = Head(note=note)
        self._values(h, values)
        for src, dst in values:
            self.slot(dst)
        self.layer(li).heads.append(h)

    @staticmethod
    def _values(h: Head, values: list[tuple[str, str]]) -> None:
        for ch, (src, dst) in enumerate(values):
            h.v[ch] = [(src, 1.0)]
            h.g[ch] = [("1", M)]  # output gate open
            h.out.append((dst, ch, 1.0))

    def argmax_head(self, li: int, score: list[tuple[str, float]], values: list[tuple[str, str]],
                    sharpness: float = 5e3, span: float = 10.0, note: str = "") -> None:
        """Attention to the token with the largest linear score (sum of coef * slot), copying value
        slots [(src, dst)]. `sharpness` is logits per unit of score; |score| should stay under `span`."""
        a = 0.1 * B_KEY / span
        h = Head(note=note)
        h.k[0] = [("1", B_KEY)] + [(s, a * c) for s, c in score]
        h.k[1] = [("1", B_KEY)] + [(s, -a * c) for s, c in score]
        h.q[0] = [("1", M)]
        h.q[1] = [("1", M)]
        # q = sqrt(D/2) (g, -g); the logit is g sqrt(D) a score / B (to first order in a score / B)
        g = sharpness * B_KEY / a
        h.gain = lambda D: {0: g / math.sqrt(D), 1: -g / math.sqrt(D)}
        self._values(h, values)
        for src, dst in values:
            self.slot(dst)
        self.layer(li).heads.append(h)

    def select_head(self, li: int, u: str, f: dict[int, float], values: list[tuple[str, str]], lo: int, hi: int,
                    note: str = "") -> None:
        """Attention by an integer function of slot u: token j scores HARD * f(u_j) (f in [0, 1]), so the
        head selects (or averages over) the tokens with the largest f. The key is a large constant
        channel plus one ramp SiLU(G (u - c)) per knot of f's piecewise-linear interpolation; the query
        gains are the knot weights."""
        knots = _knots(f, lo, hi)
        h = Head(note=note)
        big = 1e4
        h.k[0] = [("1", big)]
        h.q[0] = [("1", M)]
        for ch, (c, w) in enumerate(knots, start=1):
            h.k[ch] = [(u, RAMP_G), ("1", -RAMP_G * c)]
            h.q[ch] = [("1", M)]
        m = len(knots) + 1
        # q = sqrt(D / m) on m channels; k ~ sqrt(D) (big, G relu(u - c), ...) / big
        h.gain = lambda D: {ch: HARD * w * big / (RAMP_G * math.sqrt(D / m)) for ch, (c, w) in enumerate(knots, start=1)}
        self._values(h, values)
        for src, dst in values:
            self.slot(dst)
        self.layer(li).heads.append(h)

    # ------------------------------------------------------------------------------- MLP units
    def step(self, li: int, d: list[tuple[str, float]], dst: str, weight: float = 1.0, at: float = 0.0,
             up: list[tuple[str, float]] | None = None, sharp: float = STEP_G) -> None:
        """dst += weight * [d > at] (a sharp step of the linear expression d), times `up` (default 1)."""
        up = up or [("1", 1.0)]
        for off, sgn in ((0.5, 1.0), (-0.5, -1.0)):
            gate = [(s, sharp * c) for s, c in d] + [("1", -sharp * at + off)]
            self.layer(li).units.append(Unit(gate, up, [(self.slot(dst), sgn * weight)]))

    def ramp(self, li: int, d: list[tuple[str, float]], dst: str, weight: float, up: list | None = None) -> None:
        """dst += weight * max(d, 0) (times `up`), for integer-valued d."""
        up = [(s, c / RAMP_G) for s, c in (up or [("1", 1.0)])]
        self.layer(li).units.append(Unit([(s, RAMP_G * c) for s, c in d], up, [(self.slot(dst), weight)]))

    def integer_fn(self, li: int, u: str, f: dict[int, float], dst: str, lo: int, hi: int, up: list | None = None) -> None:
        """dst += f(u) (times `up`) for integer u in [lo, hi], as a sum of ramps (piecewise linear,
        flat around each integer; f is 0 where missing)."""
        for c, w in _knots(f, lo, hi):
            self.ramp(li, [(u, 1.0), ("1", -float(c))], dst, w, up)

    # ------------------------------------------------------------------------------- build
    def build(self) -> TGATransformer:
        n_layers = max(len(self.layers), 1)
        H = max(max((len(L.heads) for L in self.layers), default=1), 1)
        need_D = max([1] + [max([*h.q, *h.k, *h.v, 0]) + 1 for L in self.layers for h in L.heads])
        D = max(need_D, math.ceil(len(self.slots) / H), 2)
        d = H * D
        mlp = max(max((len(L.units) for L in self.layers), default=0), 1)
        cfg = ModelConfig(task=self.task, seq_len=self.n, d_model=d, n_layers=n_layers, n_heads=H, n_kv_heads=H,
                          mlp_dim=mlp, input_range=self.input_range if self.discrete else None)
        model = TGATransformer(cfg)
        sd = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        s = math.sqrt(d) / C  # RMSNorm scale: z = s * h
        idx = self.slots

        def row(entries):
            r = torch.zeros(d)
            for slot, coef in entries:
                r[idx[slot]] += coef / (s * C) if slot == "1" else coef / s
            return r

        # embeddings
        if self.discrete:
            for t in range(self.input_range):
                sd["embed.weight"][t, idx[f"tok{t}"]] = 1.0
        else:
            sd["val_embed.weight"][idx["x"], 0] = 1.0
        for i in range(self.n):
            sd["pos_embed.weight"][i, idx["1"]] = C
            sd["pos_embed.weight"][i, idx[f"pos{i}"]] = 1.0
        for k in sd:
            if k.endswith(("norm.weight",)):
                sd[k].fill_(1.0)
        for li in range(n_layers):
            L = self.layers[li] if li < len(self.layers) else Layer()
            p = f"blocks.{li}."
            sd[p + "attn.q_norm"].zero_()
            for hi, h in enumerate(L.heads):
                base = hi * D
                for ch, e in h.q.items():
                    sd[p + "attn.q_proj.weight"][base + ch] = row(e)
                for ch, e in h.k.items():
                    sd[p + "attn.k_proj.weight"][base + ch] = row(e)
                for ch, e in h.v.items():
                    sd[p + "attn.v_proj.weight"][base + ch] = row(e)
                for ch, e in h.g.items():
                    sd[p + "attn.gate_proj.weight"][base + ch] = row(e)
                for ch, g in (h.gain(D) if h.gain else {}).items():
                    sd[p + "attn.q_norm"][hi, ch] = g
                for dst, ch, coef in h.out:
                    sd[p + "attn.o_proj.weight"][idx[dst], base + ch] += coef
            for ui, u in enumerate(L.units):
                sd[p + "mlp.gate_proj.weight"][ui] = row(u.gate)
                sd[p + "mlp.up_proj.weight"][ui] = row(u.up)
                for dst, coef in u.down:
                    sd[p + "mlp.down_proj.weight"][idx[dst], ui] += coef
        # readout: answer slots, read through the final norm
        if self.task_type == "dist":
            for p_, name in enumerate(self.answer):
                sd["unembed.weight"][p_, idx[name]] = HARD / s
        else:
            sd["unembed.weight"][0, idx[self.answer[0]]] = 1.0 / s
        model.load_state_dict(sd)
        model.eval()
        return model

    @property
    def task_type(self) -> str:
        from .tasks import get_task

        return get_task(self.task).task_type


# ------------------------------------------------------------------------------------------ expressions
def _knots(f: dict[int, float], lo: int, hi: int, flat: float = 0.25) -> list[tuple[float, float]]:
    """Knots (c, w) of g(u) = sum w relu(u - c), piecewise linear with g = f(t) on [t - flat, t + flat]
    around each integer t in [lo - 1, hi + 1] (f is 0 where missing). The plateaus keep an integer read
    a little off (the norm's shared shrink of every small slot) on its value."""
    pts = []
    for t in range(lo - 1, hi + 2):
        y = f.get(t, 0.0)
        pts += [(t - flat, y), (t + flat, y)]
    knots, prev = [], 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        sl = (y1 - y0) / (x1 - x0)
        if abs(sl - prev) > 1e-9:
            knots.append((x0, sl - prev))
        prev = sl
    return knots


def _seq_index(node) -> tuple[str, str] | None:
    """`name[idx]` with idx a bare index name: (name, idx)."""
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Name):
        return node.value.id, node.slice.id
    return None


def _parse(expr: str):
    return ast.parse(expr.strip(), mode="eval").body


def _rename(node, old: str, new: str):
    """The expression with index name `old` written as `new`."""
    class R(ast.NodeTransformer):
        def visit_Name(self, nd):
            return ast.Name(new, nd.ctx) if nd.id == old else nd
    return R().visit(node)


def _int_set(node) -> tuple[str, str, set] | None:
    """Integer tests of one sequence: v[j] == t / != t / >= t / > t / <= t / < t / in (...);
    returns (name, kind, values) where kind is 'set' or 'notset'."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        parts = [_int_set(v) for v in node.values]
        if all(parts) and len({p[0] for p in parts}) == 1 and all(p[1] == "set" for p in parts):
            return parts[0][0], "set", set().union(*[p[2] for p in parts])
        return None
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return None
    si = _seq_index(node.left)
    if si is None:
        return None
    op, rhs = node.ops[0], node.comparators[0]
    if isinstance(op, ast.In) and isinstance(rhs, (ast.Tuple, ast.List)):
        return si[0], "set", {int(e.value) for e in rhs.elts}
    if not isinstance(rhs, ast.Constant):
        return None
    t = int(rhs.value)
    kinds = {ast.Eq: ("set", {t}), ast.NotEq: ("notset", {t}), ast.GtE: ("ge", t), ast.Gt: ("ge", t + 1),
             ast.LtE: ("le", t), ast.Lt: ("le", t - 1)}
    k = kinds.get(type(op))
    return (si[0], *k) if k else None


# ------------------------------------------------------------------------------------------ compile
class CompileError(ValueError):
    pass


def compile_program(prog: Program) -> TGATransformer:
    """A TGA model that runs the program, built block by block with no training."""
    from .tasks import get_task

    spec = get_task(prog.task)
    n = prog.n
    b = Builder(prog.task, n, discrete=spec.input_type == "discrete")
    attn_ready: dict[str, int] = {"x": 0}   # earliest layer whose attention can read the slot
    mlp_ready: dict[str, int] = {"x": 0}    # earliest layer whose MLP can read the slot
    bounds: dict[str, tuple[int, int]] = {}  # integer-valued sequences: (lo, hi)
    gathered: dict[str, int] = {}           # value -> layer at which every token holds all of them
    positions: set[str] = set()             # position-valued sequences, held as one-hot slots name@p

    def wrote_attn(name, li):
        attn_ready[name], mlp_ready[name] = li + 1, li

    def wrote_mlp(name, li):
        attn_ready[name], mlp_ready[name] = li + 1, li + 1

    def gather_all(src: str) -> int:
        """Every token gets slots all_{src}_{h} = src at position h. Returns the layer."""
        if src in gathered:
            return gathered[src]
        li = attn_ready[src]
        for h in range(n):
            b.positional_head(li, {i: h for i in range(n)}, [(src, f"all_{src}_{h}")], note=f"gather {src}[{h}]")
        for h in range(n):
            wrote_attn(f"all_{src}_{h}", li)
        gathered[src] = li
        return li

    def self_flag(v: str) -> str:
        """dst = [v[i] == i] for a position-valued v: one MLP unit per position, the product of the
        token's own position one-hot (through the gate) and v's one-hot (through up)."""
        dst = f"{v}_is_self"
        if dst in mlp_ready:
            return dst
        li = mlp_ready[v]
        for q in range(n):
            b.layer(li).units.append(Unit([(f"pos{q}", SELF_G), ("1", -SELF_G / 2)], [(f"{v}@{q}", 2 / SELF_G)],
                                          [(b.slot(dst), 1.0)]))
        wrote_mlp(dst, li)
        bounds[dst] = (0, 1)
        return dst

    def cond_fn(cond: str, var: str = "j") -> tuple[str, dict, int, int]:
        """An integer test of one sequence, as (name, f over its range, lo, hi)."""
        node = _rename(_parse(cond), var, "i")
        if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
                and _seq_index(node.left) and isinstance(node.comparators[0], ast.Name) and node.comparators[0].id == "i"
                and _seq_index(node.left)[0] in positions):
            dst = self_flag(_seq_index(node.left)[0])
            on = isinstance(node.ops[0], ast.Eq)
            return dst, {0: float(not on), 1: float(on)}, 0, 1
        neg = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        parsed = _int_set(node.operand if neg else node)
        if parsed is None:
            si = _seq_index(node.operand if neg else node)
            if si is None or bounds.get(si[0]) != (0, 1):
                raise CompileError(f"cannot compile condition {cond!r}")
            parsed = (si[0], "set", {1})
        name, kind, vals = parsed
        lo, hi = bounds.get(name, (0, 1))
        test = {"set": lambda t: t in vals, "notset": lambda t: t not in vals,
                "ge": lambda t: t >= vals, "le": lambda t: t <= vals}[kind]
        return name, {t: float(test(t) != neg) for t in range(lo, hi + 1)}, lo, hi

    def flag(cond: str, dst: str, var: str = "j") -> int:
        """An MLP flag dst = [cond]. Returns its layer."""
        name, f, lo, hi = cond_fn(cond, var)
        li = mlp_ready[name]
        b.integer_fn(li, name, f, dst, lo, hi)
        wrote_mlp(dst, li)
        return li

    for st in prog.stmts:
        if isinstance(st, Count):
            node = _parse(st.where)
            conds = node.values if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And) else [node]
            value_cmp, pos_conds = None, []
            for c in conds:
                if isinstance(c, ast.Compare) and len(c.ops) == 1:
                    l, r = _seq_index(c.left), _seq_index(c.comparators[0])
                    if l and r and l[0] == r[0]:
                        value_cmp = (l, type(c.ops[0]), r)
                        continue
                    if isinstance(c.left, ast.Name) and isinstance(c.comparators[0], ast.Name):
                        pos_conds.append(ast.unparse(c))
                        continue
                raise CompileError(f"cannot compile count condition {ast.unparse(c)!r}")
            if value_cmp is None:
                raise CompileError(f"count needs a value comparison: {st.where!r}")
            (src, ia), op, (_, ib) = value_cmp
            if {ia, ib} != {"k", "i"}:
                raise CompileError(f"cannot compile {st.where!r}")
            sign = 1.0 if (ia == "k") == (op in (ast.Gt, ast.GtE)) else -1.0  # count of [sign*(x_k - x_i) > 0]
            li = max(gather_all(src), mlp_ready[src])
            if op in (ast.GtE, ast.LtE):  # x[i] >= x[i]: the token counts itself (ties elsewhere have measure 0)
                own = [i for i in range(n) if all(eval(pc, {}, {"k": i, "i": i}) for pc in pos_conds)]
                if own:
                    b.step(li, [("1", 1.0)], st.name, 1.0, at=0.5, up=[(f"pos{i}", 1.0) for i in own])
            for h in range(n):
                ok = [i for i in range(n) if i != h and all(eval(pc, {}, {"k": h, "i": i}) for pc in pos_conds)]
                if not ok:
                    continue
                up = [(f"pos{i}", 1.0) for i in ok]
                b.step(li, [(f"all_{src}_{h}", sign), (src, -sign)], st.name, 1.0, at=6.0 / STEP_G, up=up)
            wrote_mlp(st.name, li)
            bounds[st.name] = (0, n - 1)
        elif isinstance(st, Reduce):
            if st.how not in ("max", "min", "argmax", "argmin") or st.of.strip() != "x[k]" or st.where.strip() != "True":
                raise CompileError(f"cannot compile reduction {st}")
            li = attn_ready["x"]
            sgn = 1.0 if st.how in ("max", "argmax") else -1.0
            if st.how.startswith("arg"):  # copy the extreme token's position one-hot
                b.argmax_head(li, [("x", sgn)], [(f"pos{q}", f"{st.name}@{q}") for q in range(n)], note=f"{st.name} = {st.how}(x)")
                positions.add(st.name)
                for q in range(n):
                    wrote_attn(f"{st.name}@{q}", li)
            else:
                b.argmax_head(li, [("x", sgn)], [("x", st.name)], note=f"{st.name} = {st.how}(x)")
            wrote_attn(st.name, li)
        elif isinstance(st, Gather):
            at = st.at.strip()
            try:
                table = {i: int(eval(at, {}, {"i": i, "n": n})) for i in range(n)}
            except Exception as e:  # noqa: BLE001
                raise CompileError(f"cannot compile pointer {at!r}") from e
            li = attn_ready[st.of]
            b.positional_head(li, table, [(st.of, st.name)], note=f"{st.name} = {st.of}[{at}]")
            wrote_attn(st.name, li)
        elif isinstance(st, Let):
            node = _parse(st.expr)
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and _seq_index(node.left) and _seq_index(node.comparators[0]):
                a, c = _seq_index(node.left)[0], _seq_index(node.comparators[0])[0]
                op = type(node.ops[0])
                li = max(mlp_ready[a], mlp_ready[c])
                if op in (ast.Gt, ast.GtE):
                    d, at = [(a, 1.0), (c, -1.0)], (-5e-4 if op is ast.GtE else 5e-4)
                elif op in (ast.Lt, ast.LtE):
                    d, at = [(c, 1.0), (a, -1.0)], (-5e-4 if op is ast.LtE else 5e-4)
                else:
                    raise CompileError(f"cannot compile {st.expr!r}")
                b.step(li, d, st.name, 1.0, at=at)
                wrote_mlp(st.name, li)
                bounds[st.name] = (0, 1)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "min" and _seq_index(node.args[0]):
                v = _seq_index(node.args[0])[0]
                t = int(node.args[1].value)
                lo, hi = bounds[v]
                b.integer_fn(mlp_ready[v], v, {u: float(min(u, t)) for u in range(lo, hi + 1)}, st.name, lo, hi)
                wrote_mlp(st.name, mlp_ready[v])
                bounds[st.name] = (lo, min(hi, t))
            else:
                li = flag(st.expr, st.name, "i")
                bounds[st.name] = (0, 1)
        else:
            raise CompileError(f"cannot compile statement {st}")

    def select(cond: str, values: list, note: str) -> None:
        """Readout attention to the tokens where cond holds: directly by its integer test when that
        reads one sequence, else through an MLP flag."""
        name, f, lo, hi = cond_fn(cond)
        b.select_head(attn_ready[name], name, f, values, lo, hi, note=note)

    r = prog.ret
    answer_pos = [b.slot(f"ans{p}") for p in range(n)]
    if isinstance(r, Point):
        node = _parse(r.key)
        if isinstance(node, ast.Tuple):
            # lexicographic (condition, value): maximize value + 100 [condition], one argmax head
            if len(node.elts) != 2:
                raise CompileError(f"cannot compile return key {r.key!r}")
            first, second = node.elts
            s2 = _seq_index(second) or (_seq_index(second.operand) if isinstance(second, ast.UnaryOp) else None)
            if s2 is None:
                raise CompileError(f"cannot compile return key {r.key!r}")
            sgn2 = -1.0 if isinstance(second, ast.UnaryOp) and isinstance(second.op, ast.USub) else 1.0
            name, f, lo, hi = cond_fn(ast.unparse(first))
            if (lo, hi) != (0, 1):  # a non-binary test needs its own flag first
                li_f = mlp_ready[name]
                b.integer_fn(li_f, name, f, "_ret_flag", lo, hi)
                wrote_mlp("_ret_flag", li_f)
                name, f = "_ret_flag", {0: 0.0, 1: 1.0}
            score = [(s2[0], sgn2), (name, 100.0 * (f[1] - f[0]))]
            li = max(attn_ready[name], attn_ready[s2[0]])
            b.argmax_head(li, score, [(f"pos{p}", f"ans{p}") for p in range(n)], span=110.0, note="readout: " + r.key)
        else:
            sv = _seq_index(node) or (_seq_index(node.operand) if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) else None)
            if sv is not None and sv[0] not in bounds:  # a value: the token where it is largest
                sgn = -1.0 if isinstance(node, ast.UnaryOp) else 1.0
                b.argmax_head(attn_ready[sv[0]], [(sv[0], sgn)], [(f"pos{p}", f"ans{p}") for p in range(n)], note="readout: " + r.key)
            else:
                select(r.key, [(f"pos{p}", f"ans{p}") for p in range(n)], "readout: the token where " + r.key)
        b.answer = answer_pos
    elif isinstance(r, Average):
        if r.of.strip() != "x[j]":
            raise CompileError(f"cannot compile average of {r.of!r}")
        if r.where.strip() == "True":
            b.uniform_head(attn_ready["x"], [("x", "ans")], note="readout: mean of x")
        else:
            select(r.where, [("x", "ans")], "readout: mean of x where " + r.where)
        b.answer = [b.slot("ans")]
    else:
        raise CompileError(f"cannot compile return {r}")
    # the readout must be the last layer
    last = max(i for i, L in enumerate(b.layers) if L.heads or L.units)
    del b.layers[last + 1:]
    return b.build()


@torch.no_grad()
def check(prog: Program, model: TGATransformer, n_samples: int = 65_536, seed: int = 0) -> dict:
    """Agreement between a compiled model and its program (and the task)."""
    from .tasks import get_task, sample_batch, step_generator

    x, y = sample_batch(prog.task, prog.n, n_samples, generator=step_generator(30_000 + seed, 0))
    out = model(x)
    p = prog.run(x)
    if get_task(prog.task).task_type == "dist":
        a = out.argmax(-1)
        return {"model_vs_program": float((a == p).float().mean()), "model_vs_task": float((a == y).float().mean()),
                "program_vs_task": float((p == y).float().mean())}
    o = out[:, 0]
    rm = lambda u, v: float(((u - v) ** 2).mean().sqrt())  # noqa: E731
    return {"model_vs_program": rm(o, p), "model_vs_task": rm(o, y), "program_vs_task": rm(p, y)}


# ------------------------------------------------------------------------------------------ by hand
def hand_argmax(n: int) -> TGATransformer:
    """argmax over n values, written matrix by matrix: one layer, one head, no MLP.

    Residual slots: 0 the constant C, 1 the value x, 2..n+1 the token's position (one-hot), n+2..2n+1
    the answer. Every RMSNorm sees a norm of about C, so it scales the residual by sqrt(d) / C.
    The key is (B + a x, B - a x); the query is (M, M) with gains (g, -g), so the logit is about
    g sqrt(d) a x / B, increasing in x. The value is the position one-hot, written to the answer
    slots and read out by the unembedding."""
    d = 2 * n + 2
    cfg = ModelConfig(task="argmax", seq_len=n, d_model=d, n_layers=1, n_heads=1, n_kv_heads=1, mlp_dim=1)
    model = TGATransformer(cfg)
    r = math.sqrt(d) / C                      # what RMSNorm multiplies the residual by
    a, g = 0.5, 4e4
    W = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    W["val_embed.weight"][1, 0] = 1.0                         # x into slot 1
    for i in range(n):
        W["pos_embed.weight"][i, 0] = C                       # the constant
        W["pos_embed.weight"][i, 2 + i] = 1.0                 # the position
    for k in ("blocks.0.pre_attn_norm.weight", "blocks.0.pre_mlp_norm.weight", "final_norm.weight"):
        W[k].fill_(1.0)
    att = "blocks.0.attn."
    W[att + "k_proj.weight"][0, 0] = B_KEY / (r * C)          # k0 = B + a x
    W[att + "k_proj.weight"][0, 1] = a / r
    W[att + "k_proj.weight"][1, 0] = B_KEY / (r * C)          # k1 = B - a x
    W[att + "k_proj.weight"][1, 1] = -a / r
    W[att + "q_proj.weight"][0, 0] = M / (r * C)              # q = (M, M)
    W[att + "q_proj.weight"][1, 0] = M / (r * C)
    W[att + "q_norm"][0, 0], W[att + "q_norm"][0, 1] = g / math.sqrt(d), -g / math.sqrt(d)
    for p in range(n):
        W[att + "v_proj.weight"][2 + p, 2 + p] = 1.0 / r      # v = the key token's position one-hot
        W[att + "o_proj.weight"][n + 2 + p, 2 + p] = 1.0      # into the answer slots
    W[att + "gate_proj.weight"][:, 0] = M / (r * C)           # output gate open
    for p in range(n):
        W["unembed.weight"][p, n + 2 + p] = HARD / r          # logit p = HARD * answer slot p
    model.load_state_dict(W)
    return model.eval()


@torch.no_grad()
def agreement(a: torch.nn.Module, b: torch.nn.Module, task: str, n: int, n_samples: int = 65_536, seed: int = 0) -> float:
    """How often two models give the same answer (a position task), or 1 - RMSE / sd(b) (a scalar one)."""
    from .tasks import get_task, sample_batch, step_generator

    x, _ = sample_batch(task, n, n_samples, generator=step_generator(40_000 + seed, 0))
    oa, ob = a(x), b(x)
    if get_task(task).task_type == "dist":
        return float((oa.argmax(-1) == ob.argmax(-1)).float().mean())
    return 1.0 - float(((oa - ob) ** 2).mean().sqrt() / ob.std())
