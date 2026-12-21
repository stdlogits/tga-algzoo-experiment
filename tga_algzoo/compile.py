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
import itertools
import math
import re
from dataclasses import dataclass, field

import torch

from .models import ModelConfig, TGATransformer
from .program import (
    Average,
    Count,
    Decide,
    Gather,
    Let,
    Point,
    Program,
    Reduce,
    Seq,
    Sum,
    Value,
    _Env,
    _tuple_parts,
    _Vectorize,
)
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    input_vocab,
    sample_batch,
    step_generator,
)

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
             sharp: float = STEP_G, half_w: float = 0.5) -> None:
        """dst += weight * [d > at] (times `up`); `half_w` is the gate half-width (2*half_w in
        pre-activation units, scaled by 1/(2*half_w) in `up` to limit float32 cancellation)."""
        up = up or one()
        up_s = up if half_w == 0.5 else lsum((up, 0.5 / half_w))
        for off, sgn in ((half_w, 1.0), (-half_w, -1.0)):
            gate = lsum((d, sharp), (one(-sharp * at + off), 1.0))
            self.unit(t, gate, up_s, [(dst, sgn * weight)])

    def ramp(self, t: int, d: dict, dst: str, weight: float, sharp: float = RAMP_G, gate_extra: dict | None = None,
             up: dict | None = None) -> None:
        """dst += weight * max(d, 0) (times `up`); `gate_extra` adds to the gate (a large negative
        offset switches the ramp off)."""
        gate = lsum((d, sharp), (gate_extra or {}, 1.0))
        self.unit(t, gate, lsum((up or one(), 1.0 / sharp)), [(dst, weight)])

    def grid_fn(self, t: int, u: dict, vals: list, f: dict, dst: str, gate_extra: dict | None = None) -> None:
        """dst += f(u) for u on the grid `vals` (f is 0 where missing), as ramps: piecewise linear
        and flat for a quarter of the smallest gap around each grid value."""
        knots, sharp = _grid_knots(vals, f)
        for c, w in knots:
            self.ramp(t, lsum((u, 1.0), (one(-c), 1.0)), dst, w, sharp=sharp, gate_extra=gate_extra)

    def _merge_units(self) -> None:
        """Deduplicate MLP units per layer that share identical gate and proportional up."""
        for L in self.layers:
            if not L.units:
                continue
            groups: dict[tuple, tuple[dict, dict, dict[str, float]]] = {}
            order: list[tuple] = []
            for u in L.units:
                if not u.gate or not u.up:
                    continue
                down_acc: dict[str, float] = {}
                for s_, c_ in u.down:
                    down_acc[s_] = down_acc.get(s_, 0.0) + c_
                down_acc = {s_: c_ for s_, c_ in down_acc.items() if abs(c_) > 1e-12}
                if not down_acc:
                    continue
                up_items = sorted((k_, v_) for k_, v_ in u.up.items() if abs(v_) > 1e-12)
                if not up_items:
                    continue
                # Canonical scale: max abs value, sign from first sorted key
                max_v = max(abs(v_) for _, v_ in up_items)
                sc = max_v if up_items[0][1] > 0 else -max_v
                up_norm = {k_: v_ / sc for k_, v_ in up_items}
                g_key = tuple((k_, f"{v_:.7g}") for k_, v_ in sorted(u.gate.items()) if abs(v_) > 1e-12)
                u_key = tuple((k_, round(v_, 7)) for k_, v_ in sorted(up_norm.items()))
                if not g_key:
                    continue
                key = (g_key, u_key)
                if key not in groups:
                    groups[key] = (u.gate, up_norm, {})
                    order.append(key)
                acc = groups[key][2]
                for s_, c_ in down_acc.items():
                    acc[s_] = acc.get(s_, 0.0) + c_ * sc
            merged = []
            for key in order:
                g_, up_, acc = groups[key]
                down = [(s_, c_) for s_, c_ in acc.items() if abs(c_) > 1e-12]
                if down:
                    merged.append(Unit(g_, up_, down))
            L.units = merged

    def _form_key(self, f: dict | None) -> tuple:
        if f is None:
            return (0, ())
        return (1, tuple((k_, f"{v_:.7g}") for k_, v_ in sorted(f.items()) if abs(v_) > 1e-12))

    def _merge_heads(self) -> None:
        """Merge heads in the same layer with identical QK attention patterns when it does not
        increase d_model, and deduplicate identical (v, g) channels within every head."""
        # First drop empty heads and deduplicate (v, g) channels inside each head
        for L in self.layers:
            new_heads = []
            for h in L.heads:
                if not h.out:
                    continue
                vg_map: dict[tuple, int] = {}
                new_v, new_g = [], []
                c_remap: dict[int, int] = {}
                used_c = {c_ for _, c_, coef in h.out if abs(coef) > 1e-12}
                for c_ in range(len(h.v)):
                    if c_ not in used_c:
                        continue
                    key = (self._form_key(h.v[c_]), self._form_key(h.g[c_]))
                    if key not in vg_map:
                        vg_map[key] = len(new_v)
                        new_v.append(h.v[c_])
                        new_g.append(h.g[c_])
                    c_remap[c_] = vg_map[key]
                out_acc: dict[tuple[str, int], float] = {}
                for dst, c_, coef in h.out:
                    if c_ in c_remap and abs(coef) > 1e-12:
                        k_ = (dst, c_remap[c_])
                        out_acc[k_] = out_acc.get(k_, 0.0) + coef
                new_out = [(dst, nc, coef) for (dst, nc), coef in out_acc.items() if abs(coef) > 1e-12]
                if not new_out:
                    continue
                h.v, h.g, h.out = new_v, new_g, new_out
                new_heads.append(h)
            L.heads = new_heads

        def qk_key(h: Head) -> tuple:
            ck = tuple(sorted((self._form_key(ch.q), self._form_key(ch.k), f"{ch.w:.7g}", f"{ch.kappa:.7g}")
                              for ch in h.chans))
            return (round(h.qn, 6), round(h.kn, 6), ck)

        def est_d(layers: list[Layer]) -> tuple[int, int]:
            H_ = max(max((len(L_.heads) for L_ in layers), default=1), 1)
            D_ = max([2] + [max(len(h_.chans), len(h_.v)) for L_ in layers for h_ in L_.heads])
            return H_ * D_, H_

        # Merge compatible heads within each layer when it shrinks or preserves (H * need_D, H)
        for L in self.layers:
            if len(L.heads) < 2:
                continue
            changed = True
            while changed:
                changed = False
                by_k: dict[tuple, list[int]] = {}
                for idx_h, h in enumerate(L.heads):
                    by_k.setdefault(qk_key(h), []).append(idx_h)
                for idxs in by_k.values():
                    if len(idxs) < 2:
                        continue
                    i1, i2 = idxs[0], idxs[1]
                    h1, h2 = L.heads[i1], L.heads[i2]
                    # Build merged candidate
                    vg_map = {(self._form_key(v_), self._form_key(g_)): ci
                              for ci, (v_, g_) in enumerate(zip(h1.v, h1.g))}
                    mv, mg = list(h1.v), list(h1.g)
                    c_remap = {}
                    for ci, (v_, g_) in enumerate(zip(h2.v, h2.g)):
                        k_ = (self._form_key(v_), self._form_key(g_))
                        if k_ not in vg_map:
                            vg_map[k_] = len(mv)
                            mv.append(v_)
                            mg.append(g_)
                        c_remap[ci] = vg_map[k_]
                    out_acc: dict[tuple[str, int], float] = {}
                    for dst, ci, coef in h1.out:
                        out_acc[(dst, ci)] = out_acc.get((dst, ci), 0.0) + coef
                    for dst, ci, coef in h2.out:
                        nc = c_remap[ci]
                        out_acc[(dst, nc)] = out_acc.get((dst, nc), 0.0) + coef
                    mout = [(dst, ci, coef) for (dst, ci), coef in out_acc.items() if abs(coef) > 1e-12]
                    merged_h = Head(chans=h1.chans, kn=h1.kn, qn=h1.qn, v=mv, g=mg, out=mout,
                                    note=f"{h1.note} + {h2.note}")
                    before = est_d(self.layers)
                    old_heads = list(L.heads)
                    L.heads = [merged_h if j == i1 else h for j, h in enumerate(old_heads) if j != i2]
                    after = est_d(self.layers)
                    if after <= before:
                        changed = True
                        break
                    L.heads = old_heads

    def _balance_heads(self) -> None:
        """Move independent heads out of peak-H layers into later layers with fewer heads when it
        strictly reduces peak H without adding layers."""
        if len(self.layers) < 2:
            return
        INF = 2 * len(self.layers)
        while True:
            H = max((len(L.heads) for L in self.layers), default=0)
            if H <= 1:
                break
            peak_layers = [li for li, L in enumerate(self.layers) if len(L.heads) == H]
            # Compute earliest read time of every slot
            earliest_read: dict[str, int] = {}
            for form in self.answer:
                for s_ in form:
                    earliest_read[s_] = min(earliest_read.get(s_, INF), INF)
            for li, L in enumerate(self.layers):
                ta, tm = 2 * li, 2 * li + 1
                for h in L.heads:
                    for ch in h.chans:
                        for f_ in (ch.q, ch.k):
                            if f_:
                                for s_ in f_:
                                    earliest_read[s_] = min(earliest_read.get(s_, INF), ta)
                    for f_ in h.v + h.g:
                        if f_:
                            for s_ in f_:
                                earliest_read[s_] = min(earliest_read.get(s_, INF), ta)
                for u in L.units:
                    for f_ in (u.gate, u.up):
                        for s_ in f_:
                            earliest_read[s_] = min(earliest_read.get(s_, INF), tm)
            # Check if every peak layer can offload at least 1 head to a later layer with len < H - 1
            moves = []
            extra_counts = [len(L.heads) for L in self.layers]
            ok_all = True
            for li in peak_layers:
                moved = False
                for hi, h in enumerate(self.layers[li].heads):
                    dsts = {dst for dst, _, _ in h.out}
                    # Only move if no other writer writes to the same dst
                    limit = min((earliest_read.get(d_, INF) for d_ in dsts), default=INF)
                    for l2 in range(li + 1, len(self.layers)):
                        if extra_counts[l2] < H - 1 and 2 * l2 < limit:
                            moves.append((li, hi, l2))
                            extra_counts[li] -= 1
                            extra_counts[l2] += 1
                            moved = True
                            break
                    if moved:
                        break
                if not moved:
                    ok_all = False
                    break
            if not ok_all:
                break
            for li, hi, l2 in sorted(moves, key=lambda m: (m[0], -m[1])):
                h = self.layers[li].heads.pop(hi)
                self.layers[l2].heads.append(h)
                for dst, _, _ in h.out:
                    self.written[dst] = max(self.written.get(dst, -1), 2 * l2)

    def _pack_slots(self, protected: list[tuple[dict, int]] | None = None) -> int:
        """Drop unused base slots (unread pos_i) and reuse dead residual slots via exact MLP
        erase units when doing so reduces d_model and total parameter count. Returns physical slot count."""
        n_layers = max(len(self.layers), 1)
        INF = 2 * n_layers + 1
        # Collect write times and real read times for every logical slot
        write_times: dict[str, set[int]] = {}
        real_reads: dict[str, int] = {}
        prot_until: dict[str, int] = {}

        base_slots = {"1"} | {f"pos{i}" for i in range(self.n)} | (
            {f"tok{t}" for t in range(self.vocab)} if self.discrete else {"x"}
        )
        for s_ in base_slots:
            if s_ in self.slots:
                write_times[s_] = {-1}
        real_reads["1"] = INF
        for form in self.answer:
            for s_ in form:
                real_reads[s_] = INF
        for li, L in enumerate(self.layers):
            ta, tm = 2 * li, 2 * li + 1
            for h in L.heads:
                for ch in h.chans:
                    for f_ in (ch.q, ch.k):
                        if f_:
                            for s_ in f_:
                                real_reads[s_] = max(real_reads.get(s_, -2), ta)
                for f_ in h.v + h.g:
                    if f_:
                        for s_ in f_:
                            real_reads[s_] = max(real_reads.get(s_, -2), ta)
                for dst, _, _ in h.out:
                    write_times.setdefault(dst, set()).add(ta)
            for u in L.units:
                for f_ in (u.gate, u.up):
                    for s_ in f_:
                        real_reads[s_] = max(real_reads.get(s_, -2), tm)
                for dst, _ in u.down:
                    write_times.setdefault(dst, set()).add(tm)
        if protected:
            for form, rt in protected:
                # Recompute ready time in case _balance_heads shifted a writer
                actual_t = max([rt] + [max(write_times.get(s_, {-1})) for s_ in form])
                for s_ in form:
                    prot_until[s_] = max(prot_until.get(s_, -2), actual_t)

        # Drop unread pos{i} slots and unwritten/unread dead temp slots
        pos_names = {f"pos{i}" for i in range(self.n)}
        keep_slots = []
        for s_ in self.slots:
            if s_ == "1":
                keep_slots.append(s_)
            elif s_ in pos_names or s_ in base_slots:
                if s_ in real_reads or s_ in prot_until:
                    keep_slots.append(s_)
            elif s_ in write_times:
                keep_slots.append(s_)

        # Initial compact 1-to-1 physical mapping
        new_slots = {s_: i for i, s_ in enumerate(keep_slots)}
        n_phys = len(keep_slots)

        H = max(max((len(L.heads) for L in self.layers), default=1), 1)
        need_D = max([2] + [max(len(h.chans), len(h.v)) for L in self.layers for h in L.heads])
        cur_mlp = max((len(L.units) for L in self.layers), default=0)

        # Only attempt liveness slot reuse if slots actually constrain d_model and MLP exists
        if n_phys <= H * need_D or cur_mlp == 0:
            self.slots = new_slots
            return n_phys

        def try_pack(cap_saves: int):
            saved_ = 0
            p_owner: list[str] = []
            p_info: list[tuple[int, int, int]] = []
            asgn: dict[str, int] = {}
            ers: list[tuple[int, str]] = []
            m_cnts = [len(L.units) for L in self.layers]
            for s_ in base_keep:
                asgn[s_] = len(p_owner)
                p_owner.append(s_)
                p_info.append((real_reads.get(s_, -2), prot_until.get(s_, -2), -1))
            for s_ in dyn_keep:
                wts = write_times[s_]
                w_first, w_last = min(wts), max(wts)
                rr = real_reads.get(s_, -2)
                pu = prot_until.get(s_, -2)
                best_p, best_score = None, None
                if saved_ < cap_saves and len(wts) == 1:
                    t_erase = w_first if (w_first % 2 == 1) else (w_first - 1)
                    if t_erase >= 1 and (t_erase // 2) < len(self.layers):
                        li_e = t_erase // 2
                        for pi, (old_rr, old_pu, old_lw) in enumerate(p_info):
                            if old_rr <= t_erase and old_pu < t_erase and old_lw < t_erase:
                                bumps = 1 if m_cnts[li_e] >= cur_mlp else 0
                                sc = (bumps, m_cnts[li_e], old_rr)
                                if best_score is None or sc < best_score:
                                    best_score = sc
                                    best_p = pi
                if best_p is not None:
                    t_erase = w_first if (w_first % 2 == 1) else (w_first - 1)
                    ers.append((t_erase, p_owner[best_p]))
                    m_cnts[t_erase // 2] += 1
                    saved_ += 1
                    asgn[s_] = best_p
                    p_owner[best_p] = s_
                    p_info[best_p] = (rr, pu, w_last)
                else:
                    asgn[s_] = len(p_owner)
                    p_owner.append(s_)
                    p_info.append((rr, pu, w_last))
            return asgn, ers, len(p_owner), m_cnts

        base_keep = [s_ for s_ in keep_slots if s_ in base_slots]
        dyn_keep = [s_ for s_ in keep_slots if s_ not in base_slots]
        dyn_keep.sort(key=lambda s_: (min(write_times[s_]), max(write_times[s_])))

        floor_phys = H * need_D
        assigned, erases, n_phys_new, mlp_counts = try_pack(n_phys - floor_phys)
        d_old = H * max(need_D, math.ceil(n_phys / H))
        d_new = H * max(need_D, math.ceil(n_phys_new / H))
        if d_new < d_old and n_phys_new < d_new:
            # Re-pack capping at the exact saves needed to achieve d_new (avoids excess erase units)
            assigned, erases, n_phys_new, mlp_counts = try_pack(n_phys - d_new)
        mlp_new = max(mlp_counts, default=0)
        cost_old = 5 * d_old * d_old + 3 * d_old * cur_mlp
        cost_new = 5 * d_new * d_new + 3 * d_new * mlp_new
        if d_new < d_old and cost_new < cost_old:
            self.slots = assigned
            for t_erase, old_s in erases:
                self.layers[t_erase // 2].units.append(
                    Unit(gate=one(M), up={old_s: -1.0 / M}, down=[(old_s, 1.0)])
                )
            return n_phys_new
        self.slots = new_slots
        return n_phys

    # ------------------------------------------------------------------------------- build
    def build(self, protected: list[tuple[dict, int]] | None = None) -> TGATransformer:
        self._merge_units()
        self._merge_heads()
        while self.layers and not (self.layers[-1].heads or self.layers[-1].units):
            self.layers.pop()
        self._balance_heads()
        while self.layers and not (self.layers[-1].heads or self.layers[-1].units):
            self.layers.pop()
        n_phys = self._pack_slots(protected)
        n_layers = max(len(self.layers), 1)
        H = max(max((len(L.heads) for L in self.layers), default=1), 1)
        need_D = max([2] + [max(len(h.chans), len(h.v)) for L in self.layers for h in L.heads])
        D = max(need_D, math.ceil(n_phys / H))
        d = H * D
        mlp = max((len(L.units) for L in self.layers), default=0)
        cfg = ModelConfig(task=self.task, seq_len=self.n, d_model=d, n_layers=n_layers, n_heads=H, n_kv_heads=H,
                          mlp_dim=mlp, input_range=self.vocab if self.discrete else None, readout=self.readout)
        model = TGATransformer(cfg)
        sd = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        s = math.sqrt(d) / C  # RMSNorm scale: z = s * h
        idx = self.slots

        def row(entries: dict) -> torch.Tensor:
            r = torch.zeros(d, dtype=torch.float64)
            for slot, coef in entries.items():
                if slot in idx:
                    r[idx[slot]] += coef / (s * C) if slot == "1" else coef / s
            return r.float()

        if self.discrete:
            for t in range(self.vocab):
                if f"tok{t}" in idx:
                    sd["embed.weight"][t, idx[f"tok{t}"]] = 1.0
        else:
            if "x" in idx:
                sd["val_embed.weight"][idx["x"], 0] = 1.0
        for i in range(self.n):
            sd["pos_embed.weight"][i, idx["1"]] = C
            if f"pos{i}" in idx:
                sd["pos_embed.weight"][i, idx[f"pos{i}"]] = 1.0
        for k, w in sd.items():
            if k.endswith("norm.weight"):
                w.fill_(1.0)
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
    vals = sorted({float(v) for v in vals})
    gap = min([b - a for a, b in itertools.pairwise(vals)] + [1.0])
    h = frac * gap
    pts = [(vals[0] - 2 * h, 0.0)] if f.get(vals[0], 0.0) == 0.0 else [(vals[0] - 3 * h, 0.0)]
    for v in vals:
        y = float(f.get(v, f.get(int(v), 0.0)) if float(v).is_integer() else f.get(v, 0.0))
        pts += [(v - h, y), (v + h, y)]
    knots, prev = [], 0.0
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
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

    def by_levels(self, st: Reduce, where: str, of) -> None:
        """A reduction whose value reads the query, when that value is a table with few values: one
        count per value (`where` and the value equal to it), then the max, min, sum or mean from
        those counts. A head cannot carry a value that depends on the query, but it can count keys."""
        levels = _table_levels(of)
        if levels is None or st.how not in ("max", "min", "sum", "mean") or len(levels) > 8:
            raise CompileError(f"a reduced value reads the query: {st.of!r}")
        of_src = _src(of)
        counts = []
        for v in levels:
            c = self.tmp(f"{st.name}_n")
            self.stmts.append(Count(c, _src(self.lift(_parse(f"({where}) and ({of_src}) == {v!r}"), "ik"))))
            self.names.add(c)
            counts.append((v, f"{c}[i]"))
        if st.how in ("max", "min"):
            expr = repr(float(st.default))
            for v, c in sorted(counts, reverse=st.how == "min"):  # the last test made is the first that wins
                expr = f"({v!r} if {c} > 0 else {expr})"
        else:
            tot = " + ".join(f"{v!r} * {c}" for v, c in counts)
            if st.how == "sum":
                expr = tot
            else:
                n_sel = " + ".join(c for _, c in counts)
                expr = f"(({tot}) / ({n_sel}) if {n_sel} > 0 else {float(st.default)!r})"
        self.stmts.append(Let(st.name, _src(self.lift(_parse(expr), "i"))))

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
                    self.by_levels(st, where, of)
                    self.names.add(st.name)
                    continue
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


def _is_table(node) -> bool:
    """Whether an expression is a `{...}.get(key, default)` lookup."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and isinstance(node.func.value, ast.Dict))


def _table_levels(node) -> list | None:
    """The values a `{...}.get(key, default)` expression can take, sorted, or None for any other."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and isinstance(node.func.value, ast.Dict) and len(node.args) in (1, 2)):
        try:
            vals = set(ast.literal_eval(node.func.value).values())
            vals.add(ast.literal_eval(node.args[1]) if len(node.args) == 2 else None)
        except ValueError:
            return None
        if None in vals or not all(isinstance(v, (int, float)) for v in vals):
            return None
        return sorted(vals)
    return None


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


def _snap(t: torch.Tensor) -> torch.Tensor:
    """A float sequence with each run of values within 1e-5 of each other replaced by its mean: float
    noise on one value (a mean computed two ways), which the program's table lookups treat as one."""
    if not t.is_floating_point():
        return t
    u = torch.unique(t)
    if len(u) < 2 or len(u) > 64 * CAT_MAX:
        return t
    gap = u[1:] - u[:-1]
    if bool((gap >= 1e-5).all()):
        return t
    group = torch.cat([torch.zeros(1, dtype=torch.long), (gap >= 1e-5).long().cumsum(0)])
    rep = torch.zeros(int(group[-1]) + 1, dtype=torch.float64).index_add_(0, group, u.double())
    rep = rep / torch.bincount(group).double()
    return rep.to(t.dtype)[group[torch.searchsorted(u, t)]]


def _kind(t: torch.Tensor) -> tuple[bool, list]:
    """Whether a sequence is categorical (at most CAT_MAX distinct values, at least 1e-4 apart),
    and its values (or its range). Values within 1e-5 of each other are float noise on one value
    (a mean computed two ways) and count as one, as the program's own table lookups do."""
    if t.dtype == torch.bool:
        t = t.long()
    t = t.reshape(-1)
    u = torch.unique(t)
    if len(u) <= CAT_MAX:
        vals = []
        for v in sorted({_cv(v) for v in u.tolist()}):
            if not vals or v - vals[-1] >= 1e-5:
                vals.append(v)
        if len(vals) == 1 or min(b - a for a, b in itertools.pairwise(vals)) >= 1e-4:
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
        self.trace = {k: _snap(v.long() if v.dtype == torch.bool else v) for k, v in self.prog.trace(self.x).items()}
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
            elif len(s.values) == 2:
                a, b = s.values[0], s.values[1]
                inv = 1.0 / (b - a)
                ind_b = lsum((u, inv), (one(-a * inv), 1.0))
                ind_a = lsum((one(), 1.0), (ind_b, -1.0))
                s.oh, s.oh_t = {a: ind_a, b: ind_b}, t
            else:
                tt = next_mlp(t)
                vals = s.values
                steps = []
                for a, b in itertools.pairwise(vals):
                    gap = float(b - a)
                    h = 0.25 * gap
                    sharp = 20.0 / h
                    slope = 1.0 / (gap - 2.0 * h)
                    dst = self.b.slot(self.tmp(f"{name}>={b}"))
                    self.b.ramp(tt, lsum((u, 1.0), (one(-(a + h)), 1.0)), dst, slope, sharp=sharp)
                    self.b.ramp(tt, lsum((u, 1.0), (one(-(b - h)), 1.0)), dst, -slope, sharp=sharp)
                    steps.append({dst: 1.0})
                s.oh = {}
                for i, v in enumerate(vals):
                    if i == 0:
                        s.oh[v] = lsum((one(), 1.0), (steps[0], -1.0))
                    elif i == len(vals) - 1:
                        s.oh[v] = steps[-1]
                    else:
                        s.oh[v] = lsum((steps[i - 1], 1.0), (steps[i], -1.0))
                s.oh_t = tt
        return s.oh, s.oh_t

    def has_oh(self, name: str) -> bool:
        s = self.info[name]
        return s.oh is not None or (s.cat and len(s.values) <= 2)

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
        if len(out_set) == 1:
            v = float(out_set[0])
            info.num, info.num_t = one(v), -1
            if cat_out:
                info.oh, info.oh_t = {out_set[0]: one()}, -1
            return info
        # Prune irrelevant inputs that do not affect the output.
        keep = list(range(m))
        for j in range(m):
            cand = [c for c in keep if c != j]
            seen: dict = {}
            ok = True
            for key, val in table.items():
                sk = tuple(key[c] for c in cand)
                prev = seen.get(sk)
                if prev is not None and abs(prev - val) > 1e-9:
                    ok = False
                    break
                seen[sk] = val
            if ok:
                keep = cand
        if len(keep) < m:
            leaves = [leaves[c] for c in keep]
            table = {tuple(key[c] for c in keep): val for key, val in table.items()}
            m = len(leaves)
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
            # Keep the latest-ready (and largest-domain) non-OH input as `free` (pwl); compress earlier ones
            no_oh.sort(key=lambda i: (self.info[leaves[i]].cat, -self.num(leaves[i])[1], -len(self.info[leaves[i]].values)))
            enum_ok = can_enumerate_discrete(self.src.task, self.n, max_total=65_536)
            for i in no_oh[1:]:
                s_i = leaves[i]
                vals_i = self.info[s_i].values
                sigs: dict = {}
                for key, val in table.items():
                    sigs.setdefault(key[i], {})[key[:i] + key[i + 1:]] = val
                classes: list[list] = []
                class_sigs: list[dict] = []
                for v_i in vals_i:
                    sv = sigs.get(v_i, {})
                    placed = False
                    for ci, cs in enumerate(class_sigs):
                        if enum_ok:
                            ok = all(abs(cs[rk] - val) <= 1e-9 for rk, val in sv.items() if rk in cs)
                        else:
                            ok = (sv == cs)
                        if ok:
                            classes[ci].append(v_i)
                            if enum_ok:
                                cs.update(sv)
                            placed = True
                            break
                    if not placed:
                        classes.append([v_i])
                        class_sigs.append(dict(sv))
                if len(classes) < len(vals_i) and len(vals_i) > 2:
                    # Build a compact equivalence-class sequence instead of full oh(s_i)
                    v_to_c = {v_i: ci for ci, cl in enumerate(classes) for v_i in cl}
                    cname = self.tmp(f"{s_i}_cls")
                    u_i, ut_i = self.num(s_i)
                    tt = next_mlp(ut_i)
                    cls_oh = {}
                    c_rest = max(range(len(classes)), key=lambda ci: len(classes[ci]))
                    for ci in range(len(classes)):
                        if ci == c_rest:
                            continue
                        dst_c = self.b.slot(self.tmp(f"{cname}={ci}"))
                        self.b.grid_fn(tt, u_i, vals_i, {v_i: 1.0 for v_i in classes[ci]}, dst_c)
                        cls_oh[ci] = {dst_c: 1.0}
                    cls_oh[c_rest] = lsum((one(), 1.0), *[(cls_oh[ci], -1.0) for ci in cls_oh])
                    cinfo = SeqInfo(cname, True, list(range(len(classes))), oh=cls_oh, oh_t=tt)
                    self.info[cname] = cinfo
                    leaves[i] = cname
                    new_table = {}
                    for key, val in table.items():
                        nk = key[:i] + (v_to_c[key[i]],) + key[i + 1:]
                        new_table[nk] = val
                    table = new_table
                else:
                    self.oh(s_i)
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
        other_doms = [self.info[leaves[i]].values for i in others]
        # the values the free input takes (a numerical sequence's info holds only its range)
        free_vals = self.info[free].values if self.info[free].cat else sorted({key[r] for key in table})
        if want_oh:
            w_rest = max(out_set, key=lambda w: sum(1 for val in table.values() if _cv(val) == w))
            targets = [("oh", w) for w in out_set if w != w_rest]
            dst_oh = {w: self.b.slot(self.tmp(f"{name}={w}")) for w in out_set if w != w_rest}
            dst_num = None
        else:
            w_rest = None
            targets = [("num", None)]
            dst_oh = {}
            dst_num = self.b.slot(self.tmp(name))
        for kind, w in targets:
            dst = dst_num if kind == "num" else dst_oh[w]
            by_f: dict[tuple, set] = {}
            for a, sub in groups.items():
                f = {v: (val if kind == "num" else float(_cv(val) == w)) for v, val in sub.items()}
                fkey = tuple(sorted((v, fv) for v, fv in f.items() if fv != 0.0))
                if fkey:
                    by_f.setdefault(fkey, set()).add(a)
            for fkey, a_set in by_f.items():
                f = dict(fkey)
                pcs = _pieces(a_set, other_doms) if others else [[]]
                for pc in pcs:
                    conds = [self.ind(leaves[i], S) for i, S in zip(others, pc) if S is not None]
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
        if want_oh:
            info.oh = {w: {dst_oh[w]: 1.0} for w in out_set if w != w_rest}
            info.oh[w_rest] = lsum((one(), 1.0), *[(info.oh[w], -1.0) for w in out_set if w != w_rest])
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

    def _fast_cat_cmp(self, node, seqs: list) -> bool:
        """Whether a comparison over categoricals is cheaper as a scalar step than building one-hots."""
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq))):
            return False
        if len(seqs) == 1 and self.has_oh(seqs[0]):
            return False
        if not any(not self.has_oh(s) for s in seqs):
            return False
        return self.linear(node.left) is not None and self.linear(node.comparators[0]) is not None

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
        nums = [s for s in seqs if not self.info[s].cat]
        if (not nums or (len(nums) == 1 and _is_table(node) and len(torch.unique(self.trace[nums[0]])) <= 4096)) \
                and not self._fast_cat_cmp(node, seqs):
            # a table, or a table over one number that takes few values: steps on those values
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
        if self._fast_cat_cmp(node, seqs):
            trace = lambda: _evaluate(node, self.names, {(s, ax): self.trace[s] for s, ax in leaves}, self.n)
            return self.compare(node, None, -1, trace)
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
        trace = lambda: _evaluate(node, self.names, {(s, ax): self.trace[s] for s, ax in leaves}, self.n)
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
            boxed = self.box_comparisons(node)
            if boxed is not None:
                return self.lower(boxed)
            sides = [node.left, node.right] if isinstance(node.op, ast.Mult) else [node.left]
            for fac in sides:  # a function of categoricals times a number: one gated unit per joint value
                other = node.right if fac is node.left else node.left
                fl = sorted({s for s, _ in _leaves(fac, self.names)})
                if fl and all(self.info[s].cat for s in fl) and (isinstance(node.op, ast.Mult) or fac is node.right):
                    return self.gated_product(fac, fl, self.lower(other), trace)
            if isinstance(node.op, ast.Mult):  # a b = ((a + b)^2 - (a - b)^2) / 4
                nums = sorted({s_ for s_, _ in leaves if not self.info[s_].cat})
                cats = sorted({s_ for s_, _ in leaves if self.info[s_].cat})
                if len(nums) == 1 and not cats and ast.dump(node.left) != ast.dump(node.right):
                    return self.smooth_expr(node, nums[0], [])
                a, b = self.lower(node.left), self.lower(node.right)
                ta, tb = self.sub_trace(node.left), self.sub_trace(node.right)
                sq = lambda v: v * v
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
        h = min(b_ - a_ for a_, b_ in itertools.pairwise(knots))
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
        u = torch.unique(d[:1_000_000])
        on_grid = len(u) <= 4 * CAT_MAX
        delta = (min(float(nz.min()), float((u[1:] - u[:-1]).min())) if len(u) > 1 else float(nz.min())) \
            if (on_grid and len(nz)) else 1.0
        t = next_mlp(max(a.t, b.t, ut))
        dst = self.b.slot(self.tmp("cmp"))
        diff = lsum((a.lin, 1.0), (b.lin, -1.0))
        if on_grid and (ties or delta >= 1e-4):
            # Grid differences (categoricals / counts): smallest sharpness placing every grid
            # value >=20 off the ramp, with a wide half-width (up to 20) to prevent float32
            # cancellation in SiLU(z + half_w) - SiLU(z - half_w).
            half = delta / 2
            sharp = min(Z_MAX / span, 80.0 / delta)
            half_w = max(0.5, min(20.0, sharp * half - 20.0))
            at_off = half
        else:  # values closer than ~6 / sharp are at risk (and a tie reads ~0.01 off 0)
            sharp = min(STEP_G, Z_MAX / span)
            half_w = 0.5
            at_off = 6.0 / sharp
        if op is ast.Gt:
            self.b.step(t, diff, dst, 1.0, at=at_off, up=up, sharp=sharp, half_w=half_w)
        elif op is ast.GtE:
            self.b.step(t, diff, dst, 1.0, at=-at_off, up=up, sharp=sharp, half_w=half_w)
        else:  # [|d| < at_off]: a step up at -at_off and down at +at_off
            sgn = 1.0 if op is ast.Eq else -1.0
            self.b.step(t, diff, dst, sgn, at=-at_off, up=up, sharp=sharp, half_w=half_w)
            self.b.step(t, diff, dst, -sgn, at=at_off, up=up, sharp=sharp, half_w=half_w)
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

    def _flatten_and(self, node) -> list:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            out = []
            for v in node.values:
                out.extend(self._flatten_and(v))
            return out
        return [node]

    def _prune_pred(self, where, q: list, k: list):
        """Evaluate predicate table and drop query/key variables that do not affect P."""
        A, B, P = self.pred_table(where, q, k)
        if bool(P.all()) or not bool(P.any()):
            return [], [], A[:1, :0], B[:1, :0], P[:1, :1]
        # Prune irrelevant query variables
        keep_q = list(range(len(q)))
        for j in range(len(q)):
            cand = [c for c in keep_q if c != j]
            seen: dict = {}
            ok = True
            for a in range(len(A)):
                sk = tuple(_cv(A[a, c].item()) for c in cand)
                row = tuple(P[a].tolist())
                prev = seen.get(sk)
                if prev is not None and prev != row:
                    ok = False
                    break
                seen[sk] = row
            if ok:
                keep_q = cand
        if len(keep_q) < len(q):
            q = [q[c] for c in keep_q]
            # Deduplicate rows of A on keep_q
            idx_a, seen_a = [], set()
            for a in range(len(A)):
                sk = tuple(_cv(A[a, c].item()) for c in keep_q)
                if sk not in seen_a:
                    seen_a.add(sk)
                    idx_a.append(a)
            A = A[idx_a][:, keep_q] if keep_q else A[:1, :0]
            P = P[idx_a]
        # Prune irrelevant key variables
        keep_k = list(range(len(k)))
        for j in range(len(k)):
            cand = [c for c in keep_k if c != j]
            seen = {}
            ok = True
            for b in range(len(B)):
                sk = tuple(_cv(B[b, c].item()) for c in cand)
                col = tuple(P[:, b].tolist())
                prev = seen.get(sk)
                if prev is not None and prev != col:
                    ok = False
                    break
                seen[sk] = col
            if ok:
                keep_k = cand
        if len(keep_k) < len(k):
            k = [k[c] for c in keep_k]
            idx_b, seen_b = [], set()
            for b in range(len(B)):
                sk = tuple(_cv(B[b, c].item()) for c in keep_k)
                if sk not in seen_b:
                    seen_b.add(sk)
                    idx_b.append(b)
            B = B[idx_b][:, keep_k] if keep_k else B[:1, :0]
            P = P[:, idx_b]
        return q, k, A, B, P

    def _biclique_plan(self, A: torch.Tensor, B: torch.Tensor, P: torch.Tensor, q: list, k: list, by_row: bool):
        """Cover P with disjoint product bicliques (q_piece, k_piece), grouping by columns or rows."""
        q_doms = [sorted({_cv(v) for v in A[:, c].tolist()}) for c in range(len(q))]
        k_doms = [sorted({_cv(v) for v in B[:, c].tolist()}) for c in range(len(k))]
        A_rows = [tuple(_cv(v) for v in r) for r in A.tolist()]
        B_rows = [tuple(_cv(v) for v in r) for r in B.tolist()]
        pairs = []
        if not by_row:
            cols: dict[tuple, list[int]] = {}
            for b in range(len(B)):
                sig = tuple(bool(x) for x in P[:, b].tolist())
                if any(sig):
                    cols.setdefault(sig, []).append(b)
            for sig, bs in cols.items():
                k_pcs = _pieces({B_rows[b] for b in bs}, k_doms)
                q_pcs = _pieces({A_rows[a] for a, fl in enumerate(sig) if fl}, q_doms)
                for kp in k_pcs:
                    for qp in q_pcs:
                        pairs.append((qp, kp))
        else:
            rows_map: dict[tuple, list[int]] = {}
            for a in range(len(A)):
                sig = tuple(bool(x) for x in P[a].tolist())
                if any(sig):
                    rows_map.setdefault(sig, []).append(a)
            for sig, as_ in rows_map.items():
                q_pcs = _pieces({A_rows[a] for a in as_}, q_doms)
                k_pcs = _pieces({B_rows[b] for b, fl in enumerate(sig) if fl}, k_doms)
                for qp in q_pcs:
                    for kp in k_pcs:
                        pairs.append((qp, kp))
        # Check if every key b hits the same number of pairs (exact key norm), and compute q_act
        k_counts = []
        for b_row in B_rows:
            cnt = sum(1 for _, kp in pairs if all(S is None or v in S for v, S in zip(b_row, kp)))
            k_counts.append(cnt)
        per_key = k_counts[0] if k_counts and k_counts[0] >= 1 and all(c == k_counts[0] for c in k_counts) else None
        q_act = max([0] + [sum(1 for qp, _ in pairs if all(S is None or v in S for v, S in zip(a_row, qp)))
                           for a_row in A_rows])
        return pairs, q_act, per_key

    def _emit_piece_feat(self, seqs: list, piece: list) -> dict:
        conds = [self.ind(s, S) for s, S in zip(seqs, piece) if S is not None]
        if not conds:
            return one(M)
        return lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0))

    def _conj_clauses(self, where) -> list | None:
        """Split a top-level And into >=2 non-trivial clauses that all read at least one key leaf."""
        raw = self._flatten_and(where)
        if len(raw) < 2:
            return None
        clauses = []
        for cl in raw:
            cq, ck, ccat = self.split(cl)
            if not ccat:
                return None
            _cq2, ck2, _, _, cP = self._prune_pred(cl, cq, ck)
            if bool(cP.all()):
                continue
            if not ck2:
                return None  # query-only clause cannot be split additively in softmax
            clauses.append((cl, cq, ck))
        return clauses if len(clauses) >= 2 else None

    def _self_conj_offset(self, clauses: list) -> int | None:
        """If every token with self==0 satisfies the same number c0 of clauses at k=i, return c0."""
        all_s = sorted({s for _, cq, ck in clauses for s in cq + ck})
        rows = self.leaf_values(all_s)
        idx = {s: c for c, s in enumerate(all_s)}
        cl_vals = []
        for cl, cq, ck in clauses:
            vals = {(s, "i"): rows[:, idx[s]] for s in cq}
            vals.update({(s, "k"): rows[:, idx[s]] for s in ck})
            v = _evaluate(cl, self.names, vals, self.n).bool()
            v = v.expand(len(rows)) if v.dim() > 0 else torch.full((len(rows),), bool(v))
            cl_vals.append(v.long())
        tot = torch.stack(cl_vals, 0).sum(0)
        m = len(clauses)
        mask = tot < m  # rows where self == 0
        if not bool(mask.any()):
            return 0
        u = torch.unique(tot[mask])
        return int(u[0].item()) if len(u) == 1 else None

    def _or_disjoint_plan(self, where, q2: list, k2: list, A: torch.Tensor, B: torch.Tensor, P: torch.Tensor):
        """If where is `A or B`, try disjoint partition `A` + `(~A and B)` (and swapped) and return
        the best plan ((q1, k1, pairs1, qa1), (q2_, k2_, pairs2, qa2)) if cheaper."""
        if not (isinstance(where, ast.BoolOp) and isinstance(where.op, ast.Or) and len(where.values) == 2):
            return None
        w0, w1 = where.values
        _q_orig, _k_orig, _ = self.split(where)
        # Evaluate w0 and w1 on the full joint (q_orig, k_orig) table, then project via _prune_pred
        best = None
        for first, second in ((w0, w1), (w1, w0)):
            fq, fk, fcat = self.split(first)
            if not fcat:
                continue
            fq2, fk2, fA, fB, fP = self._prune_pred(first, fq, fk)
            if not fk2 or bool(fP.all()) or not bool(fP.any()):
                continue
            # Second part: (~first) and second
            rem = ast.BoolOp(ast.And(), [ast.UnaryOp(ast.Not(), first), second])
            rq, rk, rcat = self.split(rem)
            if not rcat:
                continue
            rq2, rk2, rA, rB, rP = self._prune_pred(rem, rq, rk)
            if not rk2 or not bool(rP.any()):
                continue
            # Plan first
            if not fq2:
                f_cost, f_info = (2 if len(fk2) == 1 else len(fB)), ("keyonly", first, fq2, fk2)
            else:
                p1, qa1, _ = self._biclique_plan(fA, fB, fP, fq2, fk2, by_row=False)
                p2, qa2, _ = self._biclique_plan(fA, fB, fP, fq2, fk2, by_row=True)
                fp, fqa = (p2, qa2) if len(p2) < len(p1) else (p1, qa1)
                f_cost, f_info = len(fp), ("biclique", fq2, fk2, fp, fqa)
            # Plan second
            if not rq2:
                r_cost, r_info = (2 if len(rk2) == 1 else len(rB)), ("keyonly", rem, rq2, rk2)
            else:
                p1, qa1, _ = self._biclique_plan(rA, rB, rP, rq2, rk2, by_row=False)
                p2, qa2, _ = self._biclique_plan(rA, rB, rP, rq2, rk2, by_row=True)
                rp, rqa = (p2, qa2) if len(p2) < len(p1) else (p1, qa1)
                r_cost, r_info = len(rp), ("biclique", rq2, rk2, rp, rqa)
            tot = f_cost + r_cost + 1  # +1 for big constant channel
            if best is None or tot < best[0]:
                best = (tot, f_info, r_info)
        return best

    def predicate(self, where, q: list, k: list, weight: float,
                  allow_conj: bool = True) -> tuple[list, int, int, int | None, int]:
        """Channels scoring `mult * weight` on the keys where a categorical predicate holds (and
        at most `(mult - 1) * weight` otherwise). Returns (chans, q_act, ready_t, per_key, mult)."""
        q, k, _ = self.split(where)
        q2, k2, A, B, P = self._prune_pred(where, q, k)
        if not k2:
            return [], 0, max([-1] + [self.oh(s)[1] for s in q2]), 0, 1
        if not q2:
            if len(k2) == 1 and not self.has_oh(k2[0]) and self.info[k2[0]].cat:
                u, t = self.num(k2[0])
                vals = [_cv(v) for v in B[:, 0].tolist()]
                f = {v: float(p_) * weight for v, p_ in zip(vals, P[0].tolist())}
                knots, sharp = _grid_knots(self.info[k2[0]].values, f)
                top = self.info[k2[0]].hi
                return [Chan(k=lsum((u, sharp), (one(-sharp * c), 1.0)), w=w, kappa=sharp, kmax=sharp * (top - c) + 1)
                        for c, w in knots], 0, t, None, 1
            if len(k2) == 1:
                t_vals = [_cv(B[b, 0].item()) for b in range(len(B)) if bool(P[0, b])]
                f_vals = [_cv(B[b, 0].item()) for b in range(len(B)) if not bool(P[0, b])]
                _, t = self.oh(k2[0])
                chans = [Chan(k=lsum((self.ind(k2[0], t_vals), M)), w=weight),
                         Chan(k=lsum((self.ind(k2[0], f_vals), M)), w=0.0)]
                return chans, 0, t, 1, 1
            k_doms = [sorted({_cv(v) for v in B[:, c].tolist()}) for c in range(len(k2))]
            true_B = {tuple(_cv(v) for v in B[b].tolist()) for b in range(len(B)) if bool(P[0, b])}
            pcs = _pieces(true_B, k_doms)
            if len(pcs) + 1 < len(B):
                t = max(self.oh(s)[1] for s in k2)
                return [Chan(k=self._emit_piece_feat(k2, pc), w=weight) for pc in pcs], 0, t, None, 1
            feats, t = self.key_feats(k2, B)
            return [Chan(k=f, w=weight * float(P[0, b])) for b, f in enumerate(feats)], 0, t, 1, 1
        # Compare column-grouped vs row-grouped bicliques (purely combinatorial, no oh() yet)
        c_pairs, c_qact, c_pk = self._biclique_plan(A, B, P, q2, k2, by_row=False)
        r_pairs, r_qact, r_pk = self._biclique_plan(A, B, P, q2, k2, by_row=True)
        if len(r_pairs) + (1 if r_pk is None else 0) < len(c_pairs) + (1 if c_pk is None else 0):
            best_pairs, best_qact, best_pk = r_pairs, r_qact, r_pk
        else:
            best_pairs, best_qact, best_pk = c_pairs, c_qact, c_pk
        best_cost = len(best_pairs) + (1 if best_pk is None else 0)
        # Try disjoint Or partition (mult == 1, exact)
        or_plan = self._or_disjoint_plan(where, q2, k2, A, B, P)
        if or_plan is not None and or_plan[0] < best_cost:
            chans, q_act, t = [], 0, -1
            for part in (or_plan[1], or_plan[2]):
                if part[0] == "keyonly":
                    _, pw, pq, pk = part
                    cc, cqa, ct, _, _ = self.predicate(pw, pq, pk, weight, allow_conj=False)
                    chans.extend(cc)
                    q_act += cqa
                    t = max(t, ct)
                else:
                    _, pq, pk, pp, pqa = part
                    chans.extend(Chan(k=self._emit_piece_feat(pk, kp), q=self._emit_piece_feat(pq, qp), w=weight)
                                 for qp, kp in pp)
                    q_act += pqa
                    t = max(t, max([self.oh(s)[1] for s in pk] + [self.oh(s)[1] for s in pq]))
            return chans, q_act, t, None, 1
        # Try conjunction decomposition when where is an And of >=2 key-reading clauses
        if allow_conj:
            clauses = self._conj_clauses(where)
            if clauses is not None:
                cl_est = 0
                cl_has_pk = True
                for cl, cq, ck in clauses:
                    cq2, ck2, cA, cB, cP = self._prune_pred(cl, cq, ck)
                    if not cq2:
                        cl_est += 2
                    else:
                        p1, _, pk1 = self._biclique_plan(cA, cB, cP, cq2, ck2, by_row=False)
                        p2, _, pk2 = self._biclique_plan(cA, cB, cP, cq2, ck2, by_row=True)
                        cl_est += min(len(p1), len(p2))
                        if pk1 is None and pk2 is None:
                            cl_has_pk = False
                if cl_est + (1 if not cl_has_pk else 0) < best_cost:
                    chans, q_act, t, mult = [], 0, -1, 0
                    pk_sum: int | None = 0
                    for cl, cq, ck in clauses:
                        cc, cqa, ct, cpk, cm = self.predicate(cl, cq, ck, weight, allow_conj=False)
                        chans.extend(cc)
                        q_act += cqa
                        t = max(t, ct)
                        mult += cm
                        pk_sum = None if (pk_sum is None or cpk is None) else (pk_sum + cpk)
                    return chans, q_act, t, pk_sum, mult
        chans = [Chan(k=self._emit_piece_feat(k2, kp), q=self._emit_piece_feat(q2, qp), w=weight)
                 for qp, kp in best_pairs]
        t = max([self.oh(s)[1] for s in k2] + [self.oh(s)[1] for s in q2])
        return chans, best_qact, t, best_pk, 1

    def finish(self, h: Head, q_act: int, per_key: int | None = None) -> Head:
        """Set the head's query and key norms. Keys of indicator channels, `per_key` of them on for
        every key, have an exact norm; other features ride on a large constant channel that fixes it."""
        n_on = sum(1 for c in h.chans if c.q is None)
        h.qn = M * math.sqrt(max(q_act + n_on, 1))
        if per_key is not None:
            h.kn = M * math.sqrt(max(per_key, 1))
        else:  # the constant must outweigh the L2 norm of all other channels by 1e4
            rms_bound = math.sqrt(sum(c.kmax ** 2 for c in h.chans) + M ** 2)
            big = 1e4 * rms_bound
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
        the value itself). Linear parts (and tiebreak) combine into one 2-channel tilt when cheaper
        and numerically safe; nonlinear categorical parts use indicator channels or ramps."""
        if tiebreak and len(parts) == 1:
            s0, f0, _ = parts[0]
            if s0 == "__pos" and (f0 is None or len(set(f0.values())) == self.n):
                tiebreak = False
        contrib, gaps, cont = [], [], False
        for s, f, coef in parts:
            info = self.info[s]
            if info.cat:
                vals = {v: coef * (f[v] if f is not None else v) for v in info.values}
                cv = sorted(set(vals.values()))
                gaps.append(min([b - a for a, b in itertools.pairwise(cv)] + [1.0]) if len(cv) > 1 else 1.0)
                contrib.append((s, f, vals, min(cv), max(cv), coef))
            else:
                if f is not None:
                    raise CompileError(f"cannot score a function of the numerical {s}")
                g_ = self.row_gap(s)
                if g_ is None:  # no two keys ever tie: nothing to break
                    cont = True
                else:  # ties are real, and break to the earliest key
                    gaps.append(g_ * abs(coef))
                lo_, hi_ = sorted((coef * info.lo, coef * info.hi))
                contrib.append((s, None, None, lo_, hi_, coef))
        gap = 0.0 if cont else 0.5 * min(gaps + [2.0])
        need_tb = tiebreak and gap > 0
        tau = TILT_CONT if gap == 0 else ((2 * HARD * self.n / gap) if need_tb else (HARD / gap))
        eps = gap / (2 * self.n) if need_tb else 0.0
        lo = sum(c[3] for c in contrib) - eps * (self.n - 1)
        hi = sum(c[4] for c in contrib)
        total_span = tau * (hi - lo)
        # Linear parts (f is None) can be folded into one 2-channel tilt if safe and smaller.
        lin_parts = [c for c in contrib if c[1] is None]
        nonlin_parts = [c for c in contrib if c[1] is not None]
        already_big = any(c[2] is None or not self.has_oh(c[0]) for c in contrib)
        ind_chans = sum((len(self.info[c[0]].values) if c[2] is not None and self.has_oh(c[0]) else 100)
                        for c in lin_parts) + (self.n if need_tb else 0)
        use_combined_tilt = (
            bool(lin_parts or need_tb)
            and total_span <= 2e6
            and (already_big or ind_chans > 3)
        )
        chans, per_key, big, t = [], 0, False, -1
        if use_combined_tilt:
            lin_terms = []
            lin_lo, lin_hi = 0.0, 0.0
            for s, _, _, lo_, hi_, coef in lin_parts:
                u, ut = self.num(s)
                lin_terms.append((u, coef))
                lin_lo += lo_
                lin_hi += hi_
                t = max(t, ut)
            if need_tb:
                u_pos, ut_pos = self.num("__pos")
                lin_terms.append((u_pos, -eps))
                lin_lo -= eps * (self.n - 1)
                t = max(t, ut_pos)
            chans += self.tilt(lsum(*lin_terms), lin_lo, lin_hi, tau)
            big = True
            rest = nonlin_parts
            tb_done = True
        else:
            rest = contrib
            tb_done = False
        for s, f, vals, lo_, hi_, coef in rest:
            if vals is None or f is None and not self.has_oh(s):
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
        if need_tb and not tb_done:
            chans += [Chan(k={f"pos{p}": M}, w=-tau * eps * p) for p in range(self.n)]
            per_key += 1
        return chans, per_key, big, total_span, t

    def select(self, where, values: list, score_parts: list | None = None, tiebreak: bool = True,
               note: str = "", self_empty: tuple | None = None) -> int:
        """One head: the keys where `where` holds, uniformly, or the one of them with the largest
        score, ties to the earliest; copies `values` [(src form, dst slot)]. If `self_empty` is
        (self_name, empty_dst), also detects empty selections in the same head."""
        q, k, cat = self.split(where)
        chans, sch, s_on, big, span, t_in = [], [], 0, False, 0.0, -1
        if score_parts:
            sch, s_on, big, span, t_in = self.scores(score_parts, tiebreak)
        weight = (2 * HARD + 2 * span) if self_empty is not None else (HARD + 1.2 * span)
        mult, c0 = 1, 0
        if not cat:
            flags, ft = self.flags(where)
            for h_, fl in enumerate(flags):
                chans.append(Chan(k={f"pos{h_}": M}, q=lsum((fl, M)), w=weight))
            q_act, per_key, t_in = self.n, 1, max(t_in, ft)
        else:
            allow_conj = True
            if self_empty is not None:
                clauses = self._conj_clauses(where)
                if clauses is not None:
                    off = self._self_conj_offset(clauses)
                    if off is None:
                        allow_conj = False
                    else:
                        c0 = off
            pc, q_act, pt, per_key, mult = self.predicate(where, q, k, weight, allow_conj=allow_conj)
            chans += pc
            t_in = max(t_in, pt)
            if mult == 1:
                c0 = 0
        h = Head(chans=chans + sch, note=note)
        for src, dst in values:
            h.v.append(src)
            h.g.append(None)
            h.out.append((dst, len(h.v) - 1, 1.0))
            t_in = max(t_in, self._ready(src))
        if self_empty is not None:
            self_name, empty_dst = self_empty
            ps = self.info[self_name]
            self_bonus = (mult - 1 - c0) * weight + HARD + span
            for p in range(self.n):
                conds = [{f"pos{p}": 1.0}] + ([self.ind(self_name, [0])] if len(ps.values) > 1 else [])
                qf = lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0))
                h.chans.append(Chan(k={f"pos{p}": M}, q=qf, w=self_bonus))
                v_idx = len(h.v)
                h.v.append({f"pos{p}": 1.0})
                if len(ps.values) > 1:
                    h.g.append(lsum(({f"pos{p}": 1.0}, 2 * M), (self.ind(self_name, [0]), 2 * M), (one(-3 * M), 1.0)))
                else:
                    h.g.append(lsum(({f"pos{p}": 1.0}, 2 * M), (one(-M), 1.0)))
                h.out.append((empty_dst, v_idx, 1.0))
            if len(ps.values) > 1:
                t_in = max(t_in, self.oh(self_name)[1])
            q_act += 1
            if per_key is not None:
                per_key += 1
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
        _q, k, _ = self.split(where)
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
                sub_, key = sub, h_  # this key position's renames, bound now

                def visit_Subscript(self_, nd):
                    if isinstance(nd.slice, ast.Name) and nd.slice.id == "k" and isinstance(nd.value, ast.Name):
                        return ast.Subscript(ast.Name(self_.sub_[nd.value.id], ast.Load()), ast.Name("i", ast.Load()), ast.Load())
                    self_.generic_visit(nd)
                    return nd

                def visit_Name(self_, nd):
                    return ast.Constant(self_.key) if nd.id == "k" else nd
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

    def _histogram(self, s: str) -> tuple[dict, int]:
        """Cached uniform histogram of categorical sequence s: {val: dst_slot}, ready time."""
        key = ("hist", s)
        if key not in self.cache:
            oh, ot = self.oh(s)
            vals = sorted(oh.keys())
            h = Head(note=f"histogram of {s}")
            hist = {}
            for c_, v in enumerate(vals):
                dst = self.b.slot(self.tmp(f"hist_{s}={v}"))
                h.v.append(oh[v])
                h.g.append(None)
                h.out.append((dst, c_, 1.0))
                hist[v] = dst
            th = next_attn(ot)
            self.b.head(th, h)
            self.cache[key] = (hist, th)
        return self.cache[key]

    def _is_fast_count(self, where) -> bool:
        """Whether `where` can be counted without falling back to 1/width."""
        q, k, cat = self.split(where)
        if not cat:
            return False
        _q2, k2, _, _, _ = self._prune_pred(where, q, k)
        if len(k2) <= 1:
            return True
        raw = self._flatten_and(where)
        if len(raw) < 2:
            return False
        pos_cls = [cl for cl in raw if _leaves(cl, self.names)
                   and all(s == "__pos" for s, _ in _leaves(cl, self.names))
                   and any(ax == "k" for _, ax in _leaves(cl, self.names))]
        rest_cls = [cl for cl in raw if cl not in pos_cls]
        if not pos_cls or not rest_cls:
            return False
        rest_where = rest_cls[0] if len(rest_cls) == 1 else ast.BoolOp(ast.And(), rest_cls)
        rq, rk, rcat = self.split(rest_where)
        if not rcat:
            return False
        rq, rk, rA, rB, rP = self._prune_pred(rest_where, rq, rk)
        if len(rk) != 1 or rk[0] == "__pos" or len(rq) > 1:
            return False
        if not rq:
            return True
        if not (self.has_oh(rq[0]) and self.has_oh(rk[0])):
            return False
        pats = {tuple(bool(x) for x in rP[a].tolist()) for a in range(len(rA)) if bool(rP[a].any())}
        return len(pats) <= len(rB) + 2

    def _or_count_split(self, name: str, where, nonempty: bool) -> tuple[dict, int, tuple | None] | None:
        """Split `Count(A or B)` into two fast counts (no 1/width) when A and B are disjoint or
        A is pure positional (`k == ["__pos"]`)."""
        if not (isinstance(where, ast.BoolOp) and isinstance(where.op, ast.Or) and len(where.values) == 2):
            return None
        w0, w1 = where.values
        q0, k0, c0 = self.split(w0)
        q1, k1, c1 = self.split(w1)
        if not (c0 and c1):
            return None
        # Check disjointness on the joint categorical table
        q_all = sorted(set(q0) | set(q1))
        k_all = sorted(set(k0) | set(k1))
        _, _, P0 = self.pred_table(w0, q_all, k_all)
        _, _, P1 = self.pred_table(w1, q_all, k_all)
        part_a, part_b = None, None
        if not bool((P0 & P1).any()):
            if self._is_fast_count(w0) and self._is_fast_count(w1):
                part_a, part_b = w0, w1
        else:
            for first, second in ((w0, w1), (w1, w0)):
                fq, fk, _ = self.split(first)
                _, fk2, _, _, _ = self._prune_pred(first, fq, fk)
                rem = ast.BoolOp(ast.And(), [ast.UnaryOp(ast.Not(), first), second])
                if fk2 == ["__pos"] and self._is_fast_count(rem):
                    part_a, part_b = first, rem
                    break
        if part_a is None:
            return None
        cA, tA, _ = self.count(self.tmp(f"{name}_a"), part_a)
        cB, tB, _ = self.count(self.tmp(f"{name}_b"), part_b)
        cnt = lsum((cA, 1.0), (cB, 1.0))
        t = max(tA, tB)
        ne = None
        if nonempty:
            tt = next_mlp(t)
            ne_dst = self.b.slot(self.tmp(f"{name}>0"))
            self.b.step(tt, cnt, ne_dst, 1.0, at=0.5, sharp=80.0)
            ne = ({ne_dst: 1.0}, tt)
        return cnt, t, ne

    def _pos_window_count(self, name: str, where, nonempty: bool) -> tuple[dict, int, tuple | None] | None:
        """Fast path for `pos_pred(i, k) and rest(i, k)` where `pos_pred` depends only on i, k
        and `rest` reads one non-pos key variable (and at most one non-pos query variable)."""
        raw = self._flatten_and(where)
        if len(raw) < 2:
            return None
        pos_cls, rest_cls = [], []
        for cl in raw:
            lv = _leaves(cl, self.names)
            if lv and all(s == "__pos" for s, _ in lv) and any(ax == "k" for _, ax in lv):
                pos_cls.append(cl)
            else:
                rest_cls.append(cl)
        if not pos_cls or not rest_cls:
            return None
        pos_where = pos_cls[0] if len(pos_cls) == 1 else ast.BoolOp(ast.And(), pos_cls)
        rest_where = rest_cls[0] if len(rest_cls) == 1 else ast.BoolOp(ast.And(), rest_cls)
        rq, rk, rcat = self.split(rest_where)
        if not rcat:
            return None
        rq, rk, rA, rB, rP = self._prune_pred(rest_where, rq, rk)
        if len(rk) != 1 or rk[0] == "__pos" or len(rq) > 1:
            return None
        if rq and not self.has_oh(rq[0]):
            return None
        n = self.n
        # Evaluate n x n positional window matrix
        pos_idx = torch.arange(n)
        M_pos = _evaluate(pos_where, self.names, {("__pos", "i"): pos_idx[:, None], ("__pos", "k"): pos_idx[None, :]}, n)
        M_pos = M_pos.bool().expand(n, n) if M_pos.dim() > 0 else torch.full((n, n), bool(M_pos))
        win_sizes = [int(M_pos[i].sum().item()) for i in range(n)]
        if all(w == 0 for w in win_sizes):
            return one(0.0), -1, ({}, -1) if nonempty else None
        # Subcase A: rest depends only on key (no query var)
        if not rq:
            if self.has_oh(rk[0]):
                t_vals = [_cv(rB[b, 0].item()) for b in range(len(rB)) if bool(rP[0, b])]
                _, tk = self.oh(rk[0])
                ind_k = self.ind(rk[0], t_vals)
            elif not any(ax == "i" for _, ax in _leaves(rest_where, self.names)):
                v_ind = self.cat_val(_rename(rest_where, {"k": "i"}))
                ind_k, tk = self.ind(v_ind.seq, [1]), self.oh(v_ind.seq)[1]
            else:
                k_map = {_cv(rB[b, 0].item()): float(rP[0, b].item()) for b in range(len(rB))}
                iname = self.tmp("ind")
                self.table(iname, [rk[0]], lambda rows: torch.tensor([k_map[_cv(r[0])] for r in rows.tolist()],
                                                                     dtype=torch.float64))
                ind_k, tk = self.ind(iname, [1]), self.oh(iname)[1]
            chans, q_act, _, per_key, _ = self.predicate(pos_where, ["__pos"], ["__pos"], HARD, allow_conj=False)
            h = Head(chans=chans, note=f"{name}: pos-window count")
            dst = self.b.slot(self.tmp(name))
            by_w: dict[int, list[int]] = {}
            for p_, w_ in enumerate(win_sizes):
                if w_ > 0:
                    by_w.setdefault(w_, []).append(p_)
            for w_, ps_ in by_w.items():
                ci = len(h.v)
                h.v.append(ind_k)
                g_ = None if len(ps_) == n else lsum((self.ind("__pos", ps_), 2 * M), (one(-M), 1.0))
                h.g.append(g_)
                h.out.append((dst, ci, float(w_)))
            self.finish(h, q_act, per_key)
            th = next_attn(tk)
            self.b.head(th, h)
            ne = None
            if nonempty:
                tt = next_mlp(th)
                ne_dst = self.b.slot(self.tmp(f"{name}>0"))
                self.b.step(tt, {dst: 1.0}, ne_dst, 1.0, at=0.5, sharp=80.0)
                ne = ({ne_dst: 1.0}, tt)
            return {dst: 1.0}, th, ne
        # Subcase B: rest depends on 1 query var (with oh) and 1 key var (with oh)
        if not self.has_oh(rk[0]):
            return None
        pats: dict[tuple, list[int]] = {}
        for a in range(len(rA)):
            pat = tuple(bool(x) for x in rP[a].tolist())
            if any(pat):
                pats.setdefault(pat, []).append(a)
        if len(pats) > len(rB) + 2:
            return None
        oh_k, tk = self.oh(rk[0])
        _, tq = self.oh(rq[0])
        chans, q_act, _, per_key, _ = self.predicate(pos_where, ["__pos"], ["__pos"], HARD, allow_conj=False)
        h = Head(chans=chans, note=f"{name}: pos-window count")
        nz_ws = sorted({w_ for w_ in win_sizes if w_ > 0})
        const_w = nz_ws[0] if len(nz_ws) == 1 and all(w_ == nz_ws[0] for w_ in win_sizes) else None
        out_slot = self.b.slot(self.tmp(name if const_w is not None else f"frac_{name}"))
        scale = float(const_w) if const_w is not None else 1.0
        for pat, a_rows in pats.items():
            v_form = lsum(*[(oh_k[_cv(rB[b, 0].item())], scale) for b, fl in enumerate(pat) if fl])
            q_vals = [_cv(rA[a, 0].item()) for a in a_rows]
            g_ = None if len(q_vals) == len(rA) else lsum((self.ind(rq[0], q_vals), 2 * M), (one(-M), 1.0))
            ci = len(h.v)
            h.v.append(v_form)
            h.g.append(g_)
            h.out.append((out_slot, ci, 1.0))
        self.finish(h, q_act, per_key)
        th = next_attn(max(tk, tq))
        self.b.head(th, h)
        if const_w is not None:
            ne = None
            if nonempty:
                tt = next_mlp(th)
                ne_dst = self.b.slot(self.tmp(f"{name}>0"))
                self.b.step(tt, {out_slot: 1.0}, ne_dst, 1.0, at=0.5, sharp=80.0)
                ne = ({ne_dst: 1.0}, tt)
            return {out_slot: 1.0}, th, ne
        # Multiply frac by win_size[i] in the next MLP
        t = next_mlp(th)
        dst = self.b.slot(self.tmp(name))
        by_w = {}
        for p_, w_ in enumerate(win_sizes):
            if w_ > 0:
                by_w.setdefault(w_, []).append(p_)
        for w_, ps_ in by_w.items():
            cond = self.ind("__pos", ps_)
            self.b.unit(t, self.and_gate([cond]), lsum(({out_slot: 1.0}, 2.0 * w_ / G)), [(dst, 1.0)])
        ne = None
        if nonempty:
            ne_dst = self.b.slot(self.tmp(f"{name}>0"))
            nz_pos = [p_ for p_, w_ in enumerate(win_sizes) if w_ > 0]
            up_pos = None if len(nz_pos) == n else self.ind("__pos", nz_pos)
            self.b.step(t, {out_slot: 1.0}, ne_dst, 1.0, at=0.5 / n, up=up_pos, sharp=80.0 * n)
            ne = ({ne_dst: 1.0}, t)
        return {dst: 1.0}, t, ne

    def _self_seq(self, where) -> str:
        """Per-token boolean sequence for where(i, i)."""
        q, k, _ = self.split(where)
        self_name = self.tmp("self")
        pairs = [(s_, "i") for s_ in q] + [(s_, "k") for s_ in k]
        self.trace[self_name] = _evaluate(where, self.names, {(s, ax): self.trace[s] for s, ax in pairs}, self.n).long() \
            .expand(self.x.shape[0], self.n)
        ps = self.declare(self_name)
        if len(ps.values) > 1:
            both = sorted(set(q) | set(k))
            self.table(self_name, both, lambda rows: _evaluate(where, self.names, {
                (s, ax): rows[:, both.index(s)] for s, ax in pairs}, self.n))
        else:
            ps.num, ps.num_t = one(float(ps.values[0])), -1
        return self_name

    # ----------------------------------------------------------------------------- counts
    def count(self, name: str, where, nonempty: bool = False, need_cnt: bool = True) -> tuple[dict, int, tuple | None]:
        """The number of keys where `where` holds, as a form ready at time t; with `nonempty`, also
        the indicator [count >= 1] and its time."""
        q, k, cat = self.split(where)
        n = self.n
        if not cat:
            flags, t = self.flags(where)
            cnt = lsum(*[(f, 1.0) for f in flags])
            ne = None
            if nonempty:
                tt = next_mlp(t)
                dst = self.b.slot(self.tmp(f"{name}>0"))
                self.b.step(tt, cnt, dst, 1.0, at=0.5, sharp=80.0)
                ne = ({dst: 1.0}, tt)
            return cnt, t, ne
        q_orig, k_orig = q, k
        q, k, A, B, P = self._prune_pred(where, q, k)
        if not k:  # every key or none, by the query
            if not q:
                c = float(n if bool(P.all()) else 0)
                return one(c), -1, ((one(1.0) if c else {}), -1) if nonempty else None
            vname = self.tmp("all")
            row_map = {tuple(_cv(v) for v in A[a].tolist()): float(P[a, 0].item()) for a in range(len(A))}
            self.trace[vname] = _evaluate(where, self.names, {**{(s, "i"): self.trace[s] for s in q_orig},
                                                              **{(s, "k"): self.trace[s] for s in k_orig}}, n).long() \
                .expand(self.x.shape[0], n)
            self.declare(vname)
            self.table(vname, q, lambda rows: torch.tensor([row_map[tuple(_cv(v) for v in r)] for r in rows.tolist()],
                                                           dtype=torch.float64))
            u, t = self.num(vname)
            return lsum((u, float(n))), t, (u, t) if nonempty else None
        if k == ["__pos"]:  # every position 0..n-1 occurs once: deterministic function of q, zero heads
            if not q:
                c = float(P[0].sum().item())
                return one(c), -1, ((one(1.0) if c >= 1 else {}), -1) if nonempty else None
            if len(q) == 1 and self.has_oh(q[0]):
                oh, ot = self.oh(q[0])
                cnt = lsum(*[(oh[_cv(A[a, 0].item())], float(P[a].sum().item())) for a in range(len(A))])
                ne = (lsum(*[(oh[_cv(A[a, 0].item())], 1.0) for a in range(len(A))
                             if int(P[a].sum().item()) >= 1]), ot) if nonempty else None
                return cnt, ot, ne
            cnt_map = {tuple(_cv(v) for v in A[a].tolist()): float(P[a].sum().item()) for a in range(len(A))}
            ne_map = {k_: float(v_ >= 1) for k_, v_ in cnt_map.items()}
            cnt_out, ct = one(0.0), -1
            if need_cnt:
                cname = self.tmp(name)
                self.table(cname, q, lambda rows: torch.tensor([cnt_map[tuple(_cv(v) for v in r)] for r in rows.tolist()],
                                                               dtype=torch.float64))
                cnt_out, ct = self.num(cname)
            ne = None
            if nonempty:
                nname = self.tmp(f"{name}>0")
                self.table(nname, q, lambda rows: torch.tensor([ne_map[tuple(_cv(v) for v in r)] for r in rows.tolist()],
                                                               dtype=torch.float64))
                ne = self.num(nname)
            return cnt_out, ct, ne
        if len(k) == 1:
            if not q:
                if self.has_oh(k[0]):
                    oh, ot = self.oh(k[0])
                    v_form = lsum(*[(oh[_cv(B[b, 0].item())], float(n)) for b in range(len(B)) if bool(P[0, b])])
                else:
                    k_map = {_cv(B[b, 0].item()): float(P[0, b].item()) for b in range(len(B))}
                    iname = self.tmp("ind")
                    self.table(iname, [k[0]], lambda rows: torch.tensor([k_map[_cv(r[0])] for r in rows.tolist()],
                                                                        dtype=torch.float64))
                    v_form, ot = lsum((self.ind(iname, [1]), float(n))), self.oh(iname)[1]
                if not v_form:
                    return one(0.0), -1, ({}, -1) if nonempty else None
                dst = self.b.slot(self.tmp(name))
                h = Head(v=[v_form], g=[None], out=[(dst, 0, 1.0)], note=f"{name}: uniform count")
                th = next_attn(ot)
                self.b.head(th, h)
                ne = None
                if nonempty:
                    tt = next_mlp(th)
                    ne_dst = self.b.slot(self.tmp(f"{name}>0"))
                    self.b.step(tt, {dst: 1.0}, ne_dst, 1.0, at=0.5, sharp=80.0)
                    ne = ({ne_dst: 1.0}, tt)
                return {dst: 1.0}, th, ne
            # Single query variable with one-hot: output-gate directly in the uniform head (no hist slots, no MLP)
            if len(q) == 1 and self.has_oh(q[0]):
                pats: dict[tuple, list[int]] = {}
                for a in range(len(A)):
                    pat = tuple(bool(x) for x in P[a].tolist())
                    if any(pat):
                        pats.setdefault(pat, []).append(a)
                if len(pats) <= len(B) + 2:
                    oh_k, ok_t = self.oh(k[0])
                    _, oq_t = self.oh(q[0])
                    dst = self.b.slot(self.tmp(name))
                    h = Head(note=f"{name}: gated count")
                    for pat, a_rows in pats.items():
                        v_form = lsum(*[(oh_k[_cv(B[b, 0].item())], float(n)) for b, fl in enumerate(pat) if fl])
                        q_vals = [_cv(A[a, 0].item()) for a in a_rows]
                        g_ = None if len(q_vals) == len(A) else lsum((self.ind(q[0], q_vals), 2 * M), (one(-M), 1.0))
                        ci = len(h.v)
                        h.v.append(v_form)
                        h.g.append(g_)
                        h.out.append((dst, ci, 1.0))
                    th = next_attn(max(ok_t, oq_t))
                    self.b.head(th, h)
                    ne = None
                    if nonempty:
                        tt = next_mlp(th)
                        ne_dst = self.b.slot(self.tmp(f"{name}>0"))
                        self.b.step(tt, {dst: 1.0}, ne_dst, 1.0, at=0.5, sharp=80.0)
                        ne = ({ne_dst: 1.0}, tt)
                    return {dst: 1.0}, th, ne
            # General len(k) == 1: cached histogram + grouped MLP
            hist, th = self._histogram(k[0])
            t = next_mlp(max([th] + [self.oh(s)[1] for s in q]))
            dst = self.b.slot(self.tmp(name)) if need_cnt else None
            ne_dst = self.b.slot(self.tmp(f"{name}>0")) if nonempty else None
            q_doms = [sorted({_cv(v) for v in A[:, c].tolist()}) for c in range(len(q))]
            by_pat: dict[tuple, set] = {}
            for a_i, (a, row) in enumerate(zip(A.tolist(), P.tolist())):
                pat = tuple(bool(x) for x in row)
                if any(pat):
                    by_pat.setdefault(pat, set()).add(tuple(_cv(v) for v in a))
            for pat, a_set in by_pat.items():
                cnt_a = lsum(*[({hist[_cv(B[b_, 0].item())]: 1.0}, float(n)) for b_, p_ in enumerate(pat) if p_])
                for pc in _pieces(a_set, q_doms):
                    conds = [self.ind(s, S) for s, S in zip(q, pc) if S is not None]
                    if need_cnt:
                        self.b.unit(t, self.and_gate(conds) if conds else one(G / 2), lsum((cnt_a, 2 / G)), [(dst, 1.0)])
                    if nonempty:
                        sharp = 80.0
                        big = sharp * (n + 2) + 4 * HARD
                        extra = lsum(*[(c_, big) for c_ in conds], (one(-big * len(conds)), 1.0)) if conds else None
                        # [cnt_a >= 1] via 2-ramp flat step on [0, 1] (at 0.25 and 0.75)
                        self.b.ramp(t, lsum((cnt_a, 1.0), (one(-0.25), 1.0)), ne_dst, 2.0, sharp=sharp, gate_extra=extra)
                        self.b.ramp(t, lsum((cnt_a, 1.0), (one(-0.75), 1.0)), ne_dst, -2.0, sharp=sharp, gate_extra=extra)
            return ({dst: 1.0} if need_cnt else one(0.0)), t, ({ne_dst: 1.0}, t) if nonempty else None
        # Positional-window count fast path (avoids 1/width completely)
        pw = self._pos_window_count(name, where, nonempty)
        if pw is not None:
            return pw
        # Disjoint / positional Or count split (avoids 1/width completely)
        ors = self._or_count_split(name, where, nonempty)
        if ors is not None:
            return ors
        # several key inputs: a head selects them and the query itself, whose weight on itself is
        # 1 / (count + 1 - P(i, i)), read by gating each position's value channel by the query's own position
        self_name = self._self_seq(where)
        ps = self.info[self_name]
        allow_conj, c0 = True, 0
        clauses = self._conj_clauses(where)
        if clauses is not None:
            off = self._self_conj_offset(clauses)
            if off is None:
                allow_conj = False
            else:
                c0 = off
        chans, q_act, t_in, R, mult = self.predicate(where, q, k, HARD, allow_conj=allow_conj)
        if mult == 1:
            c0 = 0
        if ps.values != [1]:
            self_w = (mult - c0) * HARD
            for p in range(n):
                conds = [{f"pos{p}": 1.0}] + ([self.ind(self_name, [0])] if len(ps.values) > 1 else [])
                qf = lsum(*[(c_, M) for c_ in conds], (one(-M * (len(conds) - 1)), 1.0))
                chans.append(Chan(k={f"pos{p}": M}, q=qf, w=self_w))
            if len(ps.values) > 1:
                t_in = max(t_in, self.oh(self_name)[1])
        h = Head(chans=chans, note=f"{name}: 1 / width")
        inv = self.b.slot(self.tmp(f"inv_{name}"))
        for p in range(n):
            h.v.append({f"pos{p}": 1.0})
            h.g.append(lsum(({f"pos{p}": 1.0}, 2 * M), (one(-M), 1.0)))
            h.out.append((inv, p, 1.0))
        per_key = None if R is None else (R + (0 if ps.values == [1] else 1))
        self.finish(h, q_act + 1, per_key=per_key)
        th = next_attn(t_in)
        self.b.head(th, h)
        t = next_mlp(th)
        grid = [1.0 / w for w in range(1, n + 1)]
        dst = self.b.slot(self.tmp(name)) if need_cnt else None
        if need_cnt:
            for c in ps.values:
                conds = [self.ind(self_name, [c])] if len(ps.values) > 1 else []
                f = {g_: float(round(1 / g_) - (1 - c)) for g_ in grid}
                knots, sharp = _grid_knots(grid, f)
                big = sharp * 2 + 4 * HARD
                extra = lsum(*[(c_, big) for c_ in conds], (one(-big * len(conds)), 1.0)) if conds else None
                for kc, w in knots:
                    self.b.ramp(t, lsum(({inv: 1.0}, 1.0), (one(-kc), 1.0)), dst, w, sharp=sharp, gate_extra=extra)
        ne = None
        if nonempty:
            if ps.values == [1]:
                ne = (one(1.0), -1)
            else:
                ne_dst = self.b.slot(self.tmp(f"{name}>0"))
                up_zero = self.ind(self_name, [0]) if len(ps.values) > 1 else None
                # When self == 0: empty iff inv == 1.0, nonempty iff inv <= 0.5 -> [0.75 - inv > 0]
                self.b.step(t, lsum(({inv: 1.0}, -1.0)), ne_dst, 1.0, at=-0.75, up=up_zero, sharp=160.0)
                if len(ps.values) > 1:
                    ne = (lsum((self.ind(self_name, [1]), 1.0), ({ne_dst: 1.0}, 1.0)), t)
                else:
                    ne = ({ne_dst: 1.0}, t)
        return ({dst: 1.0} if need_cnt else one(0.0)), t, ne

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
            d = _cv(default)
            vals = list(info.oh.keys())
            new = {}
            if d in info.oh:
                for v in vals:
                    if v == d:
                        continue
                    dst = self.b.slot(self.tmp(f"{name}={v}"))
                    self.b.unit(t, self.and_gate([ne_form]), lsum((info.oh[v], 2 / G)), [(dst, 1.0)])
                    new[v] = {dst: 1.0}
                new[d] = lsum((one(), 1.0), *[(new[v], -1.0) for v in new])
            else:
                skip = vals[0]
                for v in vals[1:]:
                    dst = self.b.slot(self.tmp(f"{name}={v}"))
                    self.b.unit(t, self.and_gate([ne_form]), lsum((info.oh[v], 2 / G)), [(dst, 1.0)])
                    new[v] = {dst: 1.0}
                new[skip] = lsum((ne_form, 1.0), *[(new[v], -1.0) for v in vals[1:]])
                new[d] = lsum((one(), 1.0), (ne_form, -1.0))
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
        want_oh = name in self._oh_demand
        values, new_oh = [], {}
        if st.how in ("argmax", "argmin") and want_oh:
            for p in range(1, self.n):
                dst = self.b.slot(self.tmp(f"{name}={p}"))
                values.append(({f"pos{p}": 1.0}, dst))
                new_oh[p] = {dst: 1.0}
            new_oh[0] = lsum((one(), 1.0), *[(new_oh[p], -1.0) for p in range(1, self.n)])
        elif st.how in ("argmax", "argmin"):
            u_pos, _ = self.num("__pos")
            dst = self.b.slot(self.tmp(name))
            values.append((u_pos, dst))
        elif st.how in ("max", "min") and src.cat and self.has_oh(s) and want_oh:
            oh, _ = self.oh(s)  # the selected key's value, one-hot (n-1 channels; first is 1 - sum)
            vals = sorted(oh.keys())
            if len(vals) == 1:
                new_oh[vals[0]] = one()
            else:
                for v in vals[1:]:
                    dst = self.b.slot(self.tmp(f"{name}={v}"))
                    values.append((oh[v], dst))
                    new_oh[v] = {dst: 1.0}
                new_oh[vals[0]] = lsum((one(), 1.0), *[(new_oh[v], -1.0) for v in vals[1:]])
        elif st.how in ("max", "min", "mean"):
            u, _ = self.num(s)
            dst = self.b.slot(self.tmp(name))
            values.append((u, dst))
        else:
            raise CompileError(f"cannot compile reduction {st.how!r}")
        sign = 1.0 if st.how in ("max", "argmax") else -1.0
        parts = [(s, None, sign)] if st.how != "mean" else None
        tiebreak = st.how in ("argmax", "argmin")
        has_empty = self.empties(st.where)
        self_empty = None
        if has_empty:
            q_w, k_w, cat_w = self.split(where)
            if cat_w:
                _q_p, k_p, _, _, _ = self._prune_pred(where, q_w, k_w)
                if k_p and k_p != ["__pos"]:
                    self_name = self._self_seq(where)
                    if self.info[self_name].values != [1]:
                        empty_dst = self.b.slot(self.tmp(f"{name}_empty"))
                        self_empty = (self_name, empty_dst)
        if not values and self_empty is None:
            t = -1
            self.set_seq(name, oh=new_oh, oh_t=t)
        else:
            t = self.select(where, values, parts, tiebreak=tiebreak,
                            note=f"{name} = {st.how} {st.of} where {st.where}", self_empty=self_empty)
            if new_oh:
                self.set_seq(name, oh=new_oh, oh_t=t)
            else:
                self.set_seq(name, num={values[0][1]: 1.0}, num_t=t)
        if has_empty:
            if self_empty is not None:
                ne = (lsum((one(1.0), 1.0), ({self_empty[1]: 1.0}, -1.0)), t)
            else:
                _, _, ne = self.count(self.tmp(f"{name}_n"), where, nonempty=True, need_cnt=False)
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
        want_oh = st.name in self._oh_demand
        values, new_oh = [], {}
        if src.cat and self.has_oh(st.of) and want_oh:
            oh, _ = self.oh(st.of)
            vals = sorted(oh.keys())
            if len(vals) == 1:
                new_oh[vals[0]] = one()
            else:
                for v in vals[1:]:
                    dst = self.b.slot(self.tmp(f"{st.name}={v}"))
                    values.append((oh[v], dst))
                    new_oh[v] = {dst: 1.0}
                new_oh[vals[0]] = lsum((one(), 1.0), *[(new_oh[v], -1.0) for v in vals[1:]])
        else:
            u, _ = self.num(st.of)
            dst = self.b.slot(self.tmp(st.name))
            values.append((u, dst))
        self.declare(st.name)
        if not values:
            self.set_seq(st.name, oh=new_oh, oh_t=-1)
            return
        t = self.select(where, values, note=f"{st.name} = {st.of}[{st.at}]")
        if new_oh:
            self.set_seq(st.name, oh=new_oh, oh_t=t)
        else:
            self.set_seq(st.name, num={values[0][1]: 1.0}, num_t=t)

    # ----------------------------------------------------------------------------- program
    def compile(self) -> TGATransformer:
        self._oh_slots: dict = {}
        p = self.prog
        self._oh_demand = self.oh_demand()
        for st in p.stmts:
            if isinstance(st, Let):
                self.declare(st.name)
                self.let(st.name, _parse(st.expr), want_oh=st.name in self._oh_demand)
            elif isinstance(st, Count):
                self.declare(st.name)
                cnt, t, _ = self.count(st.name, _parse(st.where))
                self.set_seq(st.name, num=cnt, num_t=t)
            elif isinstance(st, Reduce):
                self.reduce(st)
            elif isinstance(st, Gather):
                self.gather(st)
        self.ret(p.ret)
        prog_names = {"x"} | {st.name for st in p.stmts}
        protected: list[tuple[dict, int]] = []
        for nm in prog_names:
            info = self.info.get(nm)
            if info is None:
                continue
            if info.num is not None:
                protected.append((info.num, info.num_t))
            if info.oh is not None:
                for f_ in info.oh.values():
                    protected.append((f_, info.oh_t))
        return self.b.build(protected=protected)

    def oh_demand(self) -> set:
        """Sequences some consumer reads one-hot: predicate inputs, pointers, value answers, inputs of
        non-linear tables."""
        names = {"x"} | {st.name for st in self.prog.stmts}
        out = set()
        for st in self.prog.stmts:
            if isinstance(st, (Count, Reduce)):
                out |= {s for s, _ in _leaves(_parse(st.where), names)}
            if isinstance(st, Gather):
                out |= {s for s, _ in _leaves(_parse(st.at), names)}
            if isinstance(st, Let):
                node = _parse(st.expr)
                lv = _leaves(node, names)
                if len(lv) > 1 or not _is_affine_ast(node):
                    out |= {s for s, _ in lv}
        r = self.prog.ret
        if isinstance(r, (Value, Seq)) and self.spec.task_type == "dist":
            out |= {s for s, _ in _leaves(_parse(r.of), names)}
        # Propagate through Gather/Reduce.of if the output itself needs one-hot
        changed = True
        while changed:
            changed = False
            for st in self.prog.stmts:
                if st.name in out:
                    if isinstance(st, Gather) and st.of not in out:
                        out.add(st.of)
                        changed = True
                    elif isinstance(st, Reduce) and st.how in ("max", "min"):
                        for s, _ in _leaves(_parse(st.of), names):
                            if s not in out:
                                out.add(s)
                                changed = True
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
                gap = min([bb - aa for aa, bb in itertools.pairwise(vals)] + [1.0])
                w = 1.5 * acc / gap + 1.0 if parts else 1.0
                parts.insert(0, (s, f, sgn * w))
                acc += w * (vals[-1] - vals[0])
            ans = [b.slot(f"ans{p}") for p in range(1, n)]
            self.select(_parse("True"), [({f"pos{p}": 1.0}, ans[p - 1]) for p in range(1, n)], parts, note="readout: " + r.key)
            ans0 = lsum((one(), 1.0), *[({a: 1.0}, -1.0) for a in ans])
            b.answer = [ans0] + [{a: 1.0} for a in ans]
            return
        (s, _), = sorted(_leaves(_parse(r.of), self.names))
        if self.spec.task_type == "dist":  # the logits read the one-hot, which may be any linear form
            oh, _ = self.oh(s)
            b.answer = [oh.get(v, {}) for v in range(classes)]
        else:
            b.answer = [self.num(s)[0]]


def _is_affine_ast(node) -> bool:
    """Syntactic check whether an expression is affine in its leaves."""
    if isinstance(node, (ast.Constant, ast.Name, ast.Subscript)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_affine_ast(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _is_affine_ast(node.left) and _is_affine_ast(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        l_const = isinstance(node.left, ast.Constant) or (isinstance(node.left, ast.UnaryOp) and isinstance(node.left.operand, ast.Constant))
        r_const = isinstance(node.right, ast.Constant) or (isinstance(node.right, ast.UnaryOp) and isinstance(node.right.operand, ast.Constant))
        if r_const:
            return _is_affine_ast(node.left)
        if l_const and isinstance(node.op, ast.Mult):
            return _is_affine_ast(node.right)
    return False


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
    """Compile `prog` and read every sequence it computes off the model's residual stream at its
    ready time, against the program's own trace: {name: (largest error, time ready, representation)}.
    A debugging view: the first sequence with a large error is where a block went wrong."""
    c = _Compiler(prog)
    model = c.compile()
    if x is None:
        x = sample_batch(prog.task, prog.n, n_samples, generator=step_generator(60_000 + seed, 0))[0]
    h_at: dict[int, torch.Tensor] = {}
    h = model._embed_inputs(x)
    h_at[-1] = h.double()
    for li, block in enumerate(model.blocks):
        h = h + block.attn(block.pre_attn_norm(h))
        h_at[2 * li] = h.double()
        if block.mlp is not None:
            h = h + block.mlp(block.pre_mlp_norm(h))
        h_at[2 * li + 1] = h.double()
    max_t = 2 * len(model.blocks) - 1
    idx = c.b.slots
    written = c.b.written

    def read(form, t_hint: int):
        t_use = max([t_hint] + [written.get(s_, -1) for s_ in form])
        t_use = min(max(t_use, -1), max_t)
        ht = h_at[t_use]
        out = torch.zeros(ht.shape[:2], dtype=torch.float64)
        for s_, coef in form.items():
            if s_ in idx:
                out += coef * (ht[..., idx[s_]] / C if s_ == "1" else ht[..., idx[s_]])
        return out

    trace = {k: v.double() for k, v in c.prog.trace(x).items()}
    out = {}
    for name, info in c.info.items():
        if name not in trace:
            continue
        want = trace[name].expand(h.shape[:2])
        errs = []
        if info.num is not None:
            t_num = max([info.num_t] + [written.get(s_, -1) for s_ in info.num])
            errs.append(("num", (read(info.num, t_num) - want).abs(), t_num))
        if info.oh is not None:
            t_oh = max([info.oh_t] + [written.get(s_, -1) for f in info.oh.values() for s_ in f])
            e = torch.stack([(read(f, t_oh) - ((want - v).abs() < 1e-5).double()).abs() for v, f in info.oh.items()]).amax(0)
            errs.append(("oh", e, t_oh))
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
    rm = lambda u, v: float(((u - v) ** 2).mean().sqrt())
    return {"model_vs_program": rm(o, p), "model_vs_task": rm(o, y), "program_vs_task": rm(p, y)}


@torch.no_grad()
@torch.no_grad()
def run_chunked(model: torch.nn.Module, x: torch.Tensor, budget: float = 2e8) -> torch.Tensor:
    """model(x) in chunks small enough that one chunk's widest activation (the residual, or an MLP
    as wide as a compiled table) holds about `budget` numbers."""
    cfg = getattr(model, "cfg", None)
    width = max(getattr(cfg, "d_model", 1), 2 * getattr(cfg, "mlp_dim", 1), 1) * x.shape[1]
    step = max(1, int(budget // width))
    return torch.cat([model(x[i:i + step]) for i in range(0, len(x), step)])


def agreement(a: torch.nn.Module, b: torch.nn.Module, task: str, n: int, n_samples: int = 65_536, seed: int = 0) -> float:
    """How often two models give the same answer (a position task), or 1 - RMSE / sd(b) (a scalar one)."""
    x, _ = sample_batch(task, n, n_samples, generator=step_generator(40_000 + seed, 0))
    oa, ob = run_chunked(a, x), run_chunked(b, x)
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
