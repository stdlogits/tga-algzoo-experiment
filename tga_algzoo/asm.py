"""etaoin, a unit-by-unit assembly language for TGA (docs/etaoin.md).

The reader (s-expressions, shared with shrdlu), the listing (parsed and printed), the assembler
(listing to model), the disassembler (model to listing, in the canonical frame of `frame.py` or a
given rotation) and the interpreter (a listing run unit by unit, with mean ablation and read
patching for `unit_graph.py`).

A listing is held as dense float32 arrays in slot coordinates; omitted forms are their defaults
(zero vectors, and γ = 1). The assembler places slot j at model coordinate j, so disassembling an
assembled listing in the model's own coordinates (Q = I) gives it back exactly.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, reduce

import numpy as np
import torch
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer

EPS = 1e-6
WIDTH = 100


# --- s-expressions -------------------------------------------------------------------------------

_TOKEN = re.compile(r"[()]|[^\s()]+")


def read(text: str) -> list:
    """Every form in `text`. Numbers become floats, other atoms stay strings; `;` starts a comment."""
    if ";" in text:
        text = re.sub(r";[^\n]*", "", text)
    atoms: dict[str, float | str] = {}
    stack: list[list] = [[]]
    for tok in _TOKEN.findall(text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise SyntaxError("unexpected )")
            done = stack.pop()
            stack[-1].append(done)
        else:
            atom = atoms.get(tok)
            if atom is None:
                try:
                    atom = float(tok)
                except ValueError:
                    atom = tok
                atoms[tok] = atom
            stack[-1].append(atom)
    if len(stack) != 1:
        raise SyntaxError("unbalanced parentheses")
    return stack[0]


def num(x) -> str:
    """The shortest decimal that reads back as the same float32."""
    x = np.float32(x)
    if x == 0:
        return "0"
    if 1e-4 <= abs(x) < 1e7:
        return np.format_float_positional(x, unique=True, trim="-")
    return np.format_float_scientific(x, unique=True, trim="-")


# --- the listing ---------------------------------------------------------------------------------

@dataclass
class Listing:
    """A TGA model in slot coordinates. Reads are taken of r/ρ with the RMSNorm gains folded in."""

    n: int
    readout: str                # "last" or "all"
    causal: bool
    heads: int
    head_dim: int
    d: int                      # the residual's width: slots (d 0) to (d d-1)
    vocab: int | None           # token values, or None for a continuous input (`val`)
    out: int
    embed: np.ndarray           # [vocab, d] token rows, or [1, d] the val vector
    pos: np.ndarray             # [n, d]
    qk: np.ndarray              # [L, H, D, 2, d]: q read, k read
    gamma: np.ndarray           # [L, H, D]
    ov: np.ndarray              # [L, H, D, 3, d]: gate read, v read, write
    mlp: np.ndarray             # [L, M, 3, d]: gate read, up read, write
    reads: np.ndarray           # [out, d]: the readout

    @property
    def n_layers(self) -> int:
        return self.qk.shape[0]

    @property
    def mlp_dim(self) -> int:
        return self.mlp.shape[1]

    def slot_names(self) -> list[str]:
        return [f"(d {i})" for i in range(self.d)]


def _int(x, what: str) -> int:
    if not isinstance(x, float) or x != int(x) or x < 0:
        raise SyntaxError(f"{what} must be a whole number, got {x!r}")
    return int(x)


class _Vectors:
    """Evaluates etaoin's vector expressions: (d i), numbers, + - *, as in Scheme."""

    def __init__(self, d: int) -> None:
        self.d = d

    def _terms(self, e) -> np.ndarray | None:
        """A vector in the shape the disassembler prints, (+ t ...) or one t, each t a slot (d i)
        or (* c (d i)): the same numbers eval gives, without building a vector per term. None for
        anything else, which eval then reads (and reports)."""
        v = np.zeros(self.d)
        for t in (e[1:] if isinstance(e, list) and e[:1] == ["+"] else [e]):
            if not isinstance(t, list):
                return None
            if len(t) == 3 and t[0] == "*" and isinstance(t[1], float) and isinstance(t[2], list):
                c, t = t[1], t[2]
            else:
                c = 1.0
            if len(t) != 2 or t[0] != "d" or not isinstance(t[1], float) or not t[1].is_integer() or not 0 <= t[1] < self.d:
                return None
            v[int(t[1])] += c
        return v

    def eval(self, e):
        if isinstance(e, float):
            return e
        if isinstance(e, str):
            raise SyntaxError(f"unknown symbol {e!r}")  # noqa: TRY004 (a listing error, not a type error)
        if not e:
            raise SyntaxError("empty form")
        op, *args = e
        if op == "d":
            if len(args) != 1:
                raise SyntaxError(f"a slot is (d index), got {e!r}")
            i = _int(args[0], "slot")
            if i >= self.d:
                raise SyntaxError(f"no slot {e!r} in d = {self.d}")
            v = np.zeros(self.d)
            v[i] = 1.0
            return v
        vals = [self.eval(a) for a in args]
        if op in ("+", "-"):
            if any(isinstance(v, np.ndarray) for v in vals) and any(isinstance(v, float) and v for v in vals):
                raise SyntaxError(f"a number added to a vector: {e!r}")
            if op == "+":
                return sum(vals, 0.0)
            return -vals[0] if len(vals) == 1 else vals[0] - sum(vals[1:], 0.0)
        if op == "*":
            if sum(isinstance(v, np.ndarray) for v in vals) > 1:
                raise SyntaxError(f"a product of vectors: {e!r}")
            return reduce(lambda a, b: a * b, vals, 1.0)
        raise SyntaxError(f"unknown operator {op!r}")

    def vector(self, e) -> np.ndarray:
        v = self._terms(e)                 # the printed shape, filled in directly
        if v is not None:
            return v
        v = self.eval(e)
        if isinstance(v, float):
            if v != 0:
                raise SyntaxError(f"expected a vector, got the number {v}")
            return np.zeros(self.d)
        return v


def parse(text: str) -> Listing:
    """A listing from L source."""
    forms = read(text)
    if not forms or not isinstance(forms[0], list) or forms[0][:1] != ["tga"]:
        raise SyntaxError("a listing starts with a (tga ...) form")
    head = {}
    for f in forms[0][1:]:
        key = f if isinstance(f, str) else f[0]
        head[key] = f
    for key in ("n", "readout", "h", "mlp", "out", "d"):
        if key not in head:
            raise SyntaxError(f"the tga form needs ({key} ...)")
    if ("tok" in head) == ("val" in head):
        raise SyntaxError("the tga form needs one of (tok V) or val")
    n = _int(head["n"][1], "n")
    readout = head["readout"][1]
    if readout not in ("last", "all"):
        raise SyntaxError(f"readout is last or all, got {readout!r}")
    H, D = _int(head["h"][1], "heads"), _int(head["h"][2], "head width")
    M = _int(head["mlp"][1], "mlp")
    vocab = _int(head["tok"][1], "tok") if "tok" in head else None
    C = _int(head["out"][1], "out")
    if len(head["d"]) != 2:
        raise SyntaxError(f"the residual is declared as (d width), got {head['d']!r}")
    d = _int(head["d"][1], "d")
    vec = _Vectors(d)
    if H * D != d:
        raise SyntaxError(f"heads × width ({H} × {D}) must equal d ({d})")

    layer_forms = [f for f in forms[1:] if isinstance(f, list) and f[:1] == ["L"]]
    L = 1 + max((_int(f[1], "layer") for f in layer_forms), default=-1)
    embed = np.zeros((vocab or 1, d))
    pos = np.zeros((n, d))
    qk = np.zeros((L, H, D, 2, d))
    gamma = np.ones((L, H, D))
    ov = np.zeros((L, H, D, 3, d))
    mlp = np.zeros((L, M, 3, d))
    reads = np.zeros((C, d))

    def unit(f, name: str, size: int, arity: int):
        if not isinstance(f, list) or f[:1] != [name] or len(f) != 2 + arity:
            raise SyntaxError(f"expected ({name} index {arity} operands), got {f!r}")
        c = _int(f[1], name)
        if c >= size:
            raise SyntaxError(f"{name} {c} is out of range (size {size})")
        return c, f[2:]

    for f in forms[1:]:
        if not isinstance(f, list) or not f:
            raise SyntaxError(f"unexpected top-level {f!r}")
        if f[0] == "embed":
            for g in f[1:]:
                if g[:1] == ["tok"] and vocab is not None:
                    v, (e,) = unit(g, "tok", vocab, 1)
                    embed[v] = vec.vector(e)
                elif g[:1] == ["val"] and vocab is None:
                    if len(g) != 2:
                        raise SyntaxError(f"expected (val vector), got {g!r}")
                    embed[0] = vec.vector(g[1])
                elif g[:1] == ["pos"]:
                    t, (e,) = unit(g, "pos", n, 1)
                    pos[t] = vec.vector(e)
                else:
                    raise SyntaxError(f"unexpected {g!r} in embed")
        elif f[0] == "L":
            if len(f) < 3 or f[2] not in ("attn", "mlp"):
                raise SyntaxError(f"a layer form is (L l attn ...) or (L l mlp ...), got {f[:3]!r}")
            l = _int(f[1], "layer")
            if f[2] == "attn":
                for hf in f[3:]:
                    if not isinstance(hf, list) or hf[:1] != ["h"] or len(hf) < 2:
                        raise SyntaxError(f"expected (h k ...), got {hf!r}")
                    h = _int(hf[1], "head")
                    if h >= H:
                        raise SyntaxError(f"head {h} is out of range ({H} heads)")
                    for g in hf[2:]:
                        if g[:1] == ["qk"]:
                            c, (q, k, gm) = unit(g, "qk", D, 3)
                            qk[l, h, c] = vec.vector(q), vec.vector(k)
                            if not isinstance(gm, float):
                                raise SyntaxError(f"γ is a number, got {gm!r}")
                            gamma[l, h, c] = gm
                        else:
                            c, ops = unit(g, "ov", D, 3)
                            ov[l, h, c] = [vec.vector(e) for e in ops]
            else:
                for g in f[3:]:
                    c, ops = unit(g, "mlp", M, 3)
                    mlp[l, c] = [vec.vector(e) for e in ops]
        elif f[0] == "readout":
            for g in f[1:]:
                c, (e,) = unit(g, "out", C, 1)
                reads[c] = vec.vector(e)
        elif f[0] != "tga":
            raise SyntaxError(f"unexpected top-level form ({f[0]} ...)")

    f32 = lambda a: a.astype(np.float32)
    return Listing(n=n, readout=readout, causal="causal" in head, heads=H, head_dim=D, d=d,
                   vocab=vocab, out=C, embed=f32(embed), pos=f32(pos), qk=f32(qk), gamma=f32(gamma),
                   ov=f32(ov), mlp=f32(mlp), reads=f32(reads))


def _vec_str(v: np.ndarray, slots: list[str]) -> str:
    nz = np.flatnonzero(v)
    terms = [slots[i] if c == 1 else f"(* {num(c)} {slots[i]})" for i, c in zip(nz.tolist(), v[nz].tolist())]
    if not terms:
        return "0"
    return terms[0] if len(terms) == 1 else "(+ " + " ".join(terms) + ")"


def _form(head: str, ops: list[str], indent: int) -> str:
    """One line if it fits, else one operand per line, aligned under the first."""
    line = " " * indent + "(" + " ".join([head, *ops]) + ")"
    if len(line) <= WIDTH or len(ops) < 2:
        return line
    pad = "\n" + " " * (indent + len(head) + 2)
    return " " * indent + "(" + head + " " + pad.join(ops) + ")"


def _nest(opening: str, children: list[str]) -> list[str]:
    if not children:
        return [opening + ")"]
    return [opening, *children[:-1], children[-1] + ")"]


def format_listing(lst: Listing) -> str:
    """L source for a listing: defaults left out, numbers as the shortest float32 decimals."""
    slots = lst.slot_names()
    V = lambda v: _vec_str(v, slots)
    H, D = lst.heads, lst.head_dim
    flags = f"(tga (n {lst.n}) (readout {lst.readout})" + (" causal" if lst.causal else "")
    inp = f"(tok {lst.vocab})" if lst.vocab is not None else "val"
    lines = [flags, f"     (h {H} {D}) (mlp {lst.mlp_dim}) {inp} (out {lst.out})",
             f"     (d {lst.d}))", ""]

    rows = []
    if lst.vocab is not None:
        rows += [_form(f"tok {v}", [V(e)], 2) for v, e in enumerate(lst.embed) if e.any()]
    elif lst.embed[0].any():
        rows.append(_form("val", [V(lst.embed[0])], 2))
    rows += [_form(f"pos {t}", [V(e)], 2) for t, e in enumerate(lst.pos) if e.any()]
    lines += _nest("(embed", rows) + [""]

    for l in range(lst.n_layers):
        heads = []
        for h in range(H):
            units = []
            for c in range(D):
                q, k = lst.qk[l, h, c]
                if q.any() or k.any() or lst.gamma[l, h, c] != 1:
                    units.append(_form(f"qk {c}", [V(q), V(k), num(lst.gamma[l, h, c])], 4))
            for c in range(D):
                if lst.ov[l, h, c].any():
                    units.append(_form(f"ov {c}", [V(e) for e in lst.ov[l, h, c]], 4))
            heads += _nest(f"  (h {h}", units)
        lines += _nest(f"(L {l} attn", heads) + [""]
        if lst.mlp_dim:
            units = [_form(f"mlp {c}", [V(e) for e in lst.mlp[l, c]], 2)
                     for c in range(lst.mlp_dim) if lst.mlp[l, c].any()]
            lines += _nest(f"(L {l} mlp", units) + [""]

    rows = [_form(f"out {c}", [V(e)], 2) for c, e in enumerate(lst.reads) if e.any()]
    lines += _nest("(readout", rows)
    return "\n".join(lines) + "\n"


# --- assembler and disassembler ------------------------------------------------------------------

def config(lst: Listing, task: str) -> ModelConfig:
    """The model config a listing describes. The task supplies what the listing doesn't say; its
    input type and class count are checked against the header."""
    cfg = ModelConfig(task=task, seq_len=lst.n, arch="tga", d_model=lst.d, n_layers=lst.n_layers,
                      n_heads=lst.heads, mlp_dim=lst.mlp_dim, causal=lst.causal, readout=lst.readout,
                      input_range=lst.vocab, eps=EPS)
    if (cfg.input_type == "discrete") != (lst.vocab is not None):
        raise ValueError(f"task {task} has {cfg.input_type} input")
    if cfg.output_size != lst.out:
        raise ValueError(f"task {task} has {cfg.output_size} classes, the listing {lst.out}")
    return cfg


def assemble(lst: Listing, task: str) -> TGATransformer:
    """The TGA model a listing describes, slot j at model coordinate j and every norm gain 1."""
    model = TGATransformer(config(lst, task))
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    H, D, d = lst.heads, lst.head_dim, lst.d
    with torch.no_grad():
        if model.embed is not None:
            model.embed.weight.copy_(T(lst.embed))
        else:
            model.val_embed.weight.copy_(T(lst.embed[0])[:, None])
        model.pos_embed.weight.copy_(T(lst.pos))
        for l, blk in enumerate(model.blocks):
            a = blk.attn
            blk.pre_attn_norm.weight.fill_(1.0)
            a.q_proj.weight.copy_(T(lst.qk[l, :, :, 0].reshape(H * D, d)))
            a.k_proj.weight.copy_(T(lst.qk[l, :, :, 1].reshape(H * D, d)))
            a.q_norm.copy_(T(lst.gamma[l]))
            a.gate_proj.weight.copy_(T(lst.ov[l, :, :, 0].reshape(H * D, d)))
            a.v_proj.weight.copy_(T(lst.ov[l, :, :, 1].reshape(H * D, d)))
            a.o_proj.weight.copy_(T(lst.ov[l, :, :, 2].reshape(H * D, d)).T)
            if blk.mlp is not None:
                blk.pre_mlp_norm.weight.fill_(1.0)
                blk.mlp.gate_proj.weight.copy_(T(lst.mlp[l, :, 0]))
                blk.mlp.up_proj.weight.copy_(T(lst.mlp[l, :, 1]))
                blk.mlp.down_proj.weight.copy_(T(lst.mlp[l, :, 2]).T)
        model.final_norm.weight.fill_(1.0)
        model.unembed.weight.copy_(T(lst.reads))
    return model.eval()


def _rotate(a: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rows of vectors into a frame, in float64. Outside the identity frame, a term below float32's
    resolution of its vector (2⁻²⁴ of its largest term) is rotation noise and becomes an exact 0."""
    out = a.astype(np.float64) @ Q
    if not np.array_equal(Q, np.eye(len(Q))):
        out[np.abs(out) < 2.0**-24 * np.abs(out).max(-1, keepdims=True)] = 0.0
    return out


def disassemble(model: TGATransformer, Q: np.ndarray | None = None, *, x: torch.Tensor | None = None) -> Listing:
    """A TGA model as a listing. By default in the canonical frame (`frame.canonical_frame`, measured
    on inputs x, or on `frame.inputs` of the model's task); Q (orthonormal, its columns the slots in
    model coordinates) writes it in that frame instead, and Q = I in the model's own coordinates."""
    if Q is not None:
        return _listing(model, np.asarray(Q, dtype=np.float64))
    from .frame import canonical_frame, inputs

    own = _listing(model, np.eye(model.cfg.d_model))
    return _listing(model, canonical_frame(own, inputs(model.cfg) if x is None else x))


def _listing(model: TGATransformer, Q: np.ndarray) -> Listing:
    cfg = model.cfg
    if cfg.arch != "tga":
        raise ValueError(f"L covers the tga architecture only, not {cfg.arch}")
    if cfg.n_kv_heads != cfg.n_heads:
        raise ValueError("L has no grouped-query heads")
    if cfg.eps != EPS:
        raise ValueError(f"L assumes eps = {EPS}, the model has {cfg.eps}")
    d, H, D, L, M = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.n_layers, cfg.mlp_dim
    if Q.shape != (d, d) or not np.allclose(Q.T @ Q, np.eye(d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    def W(t) -> np.ndarray:
        return t.detach().double().cpu().numpy()

    def rot(rows: np.ndarray) -> np.ndarray:   # rows of model-space vectors, into slot coordinates
        return _rotate(rows, Q)

    embed = W(model.embed.weight) if model.embed is not None else W(model.val_embed.weight).T
    pos = W(model.pos_embed.weight) if model.pos_embed is not None else np.zeros((cfg.seq_len, d))
    qk = np.zeros((L, H, D, 2, d))
    gamma = np.ones((L, H, D))
    ov = np.zeros((L, H, D, 3, d))
    mlp = np.zeros((L, M, 3, d))
    for l, blk in enumerate(model.blocks):
        a, g = blk.attn, W(blk.pre_attn_norm.weight)
        qk[l, :, :, 0] = rot(W(a.q_proj.weight) * g).reshape(H, D, d)
        qk[l, :, :, 1] = rot(W(a.k_proj.weight) * g).reshape(H, D, d)
        gamma[l] = W(a.q_norm)
        ov[l, :, :, 0] = rot(W(a.gate_proj.weight) * g).reshape(H, D, d)
        ov[l, :, :, 1] = rot(W(a.v_proj.weight) * g).reshape(H, D, d)
        ov[l, :, :, 2] = rot(W(a.o_proj.weight).T).reshape(H, D, d)
        if blk.mlp is not None:
            gm = W(blk.pre_mlp_norm.weight)
            mlp[l, :, 0] = rot(W(blk.mlp.gate_proj.weight) * gm)
            mlp[l, :, 1] = rot(W(blk.mlp.up_proj.weight) * gm)
            mlp[l, :, 2] = rot(W(blk.mlp.down_proj.weight).T)
    reads = rot(W(model.unembed.weight) * W(model.final_norm.weight))
    f32 = lambda a: a.astype(np.float32)
    return Listing(n=cfg.seq_len, readout=cfg.readout, causal=cfg.causal, heads=H, head_dim=D,
                   d=d, vocab=cfg.input_range if model.embed is not None else None,
                   out=cfg.output_size, embed=f32(rot(embed)), pos=f32(rot(pos)), qk=f32(qk),
                   gamma=f32(gamma), ov=f32(ov), mlp=f32(mlp), reads=f32(reads))


# --- interpreter ---------------------------------------------------------------------------------

@cache
def _layer_names(l: int, H: int, D: int, M: int) -> tuple[list[str], list[str], list[str]]:
    return ([f"L{l} QK {h}.{c}" for h in range(H) for c in range(D)],
            [f"L{l} OV {h}.{c}" for h in range(H) for c in range(D)],
            [f"L{l} MLP {c}" for c in range(M)])


def unit_names(lst: Listing) -> list[str]:
    """Every unit, named as in `unit_graph.py`: "L0 QK 0.3", "L0 OV 0.3", "L0 MLP 5"."""
    return [u for l in range(lst.n_layers) for names in _layer_names(l, lst.heads, lst.head_dim, lst.mlp_dim)
            for u in names]


@cache
def _site_order(L: int, M: int) -> dict[str, int]:
    """The read sites in order: "L0 attn", "L0 mlp" (with MLP units), ..., "output"."""
    sites = [s for l in range(L) for s in ((f"L{l} attn", f"L{l} mlp") if M else (f"L{l} attn",))]
    return {s: i for i, s in enumerate([*sites, "output"])}


def _site(name: str) -> str:
    """The site of a unit, or of a read patched on it."""
    if name == "output":
        return "output"
    layer, kind = name.split()[:2]
    return f"{layer} {'mlp' if kind == 'MLP' else 'attn'}"


class Lazy(Mapping):
    """A mapping whose values are made on first use: the interpreter names every unit's activation
    and write, and computes one only when it is read."""

    def __init__(self) -> None:
        self._make: dict = {}
        self._made: dict = {}

    def put(self, key, value) -> None:
        self._make[key] = None
        self._made[key] = value

    def defer(self, key, make, *args) -> None:
        self._make[key] = (make, args)

    def take(self, other: Lazy, keys) -> None:
        """Share other's entries for keys, made or not."""
        for key in keys:
            self._make[key] = other._make[key]
            if key in other._made:
                self._made[key] = other._made[key]

    def __getitem__(self, key):
        if key not in self._made:
            make, args = self._make[key]
            self._made[key] = make(*args)
        return self._made[key]

    def __contains__(self, key) -> bool:
        return key in self._make

    def __iter__(self):
        return iter(self._make)

    def __len__(self) -> int:
        return len(self._make)


@dataclass
class Run:
    """An interpreted run. With (readout last) the last layer runs at the last position only, as in
    the model, so its units, writes and residuals have one position."""

    logits: torch.Tensor | None = None                    # [B, T, out] (readout all) or [B, out]
    units: Lazy = field(default_factory=Lazy)
    writes: Lazy = field(default_factory=Lazy)
    layers: list[dict] = field(default_factory=list)      # per layer: attention A [B, H, Tq, T]; q [B, Tq, H, D]
    #   and k [B, T, H, D] (a QK channel's term is q_c k_c); the OV and MLP units' activations "ov" [B, Tq, H·D]
    #   and "mlp" [B, Tq, M]; and the attention's and MLP's total writes "attn write", "mlp write" [B, Tq, d]
    resid: dict[str, torch.Tensor] = field(default_factory=dict)  # the residual each site reads [B, T, d]
    setup: tuple = ()                                     # (listing, x, dtype, ablate, patch, block, attend, hold), for `base`


def _same(a, b) -> bool:
    """The same ablation value, block or patch: the same objects."""
    if a is b:
        return True
    return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(a[k] is b[k] for k in a)


def _resume(lst: Listing, x: torch.Tensor, dtype, ablate: dict, patch: dict, block: dict, attend: dict, hold: dict, base: Run) -> int:
    """The first site whose ablations, patches, blocks, attention or held residual differ from base's run."""
    blst, bx, bdtype, bablate, bpatch, bblock, battend, bhold = base.setup
    if blst is not lst or bx is not x or bdtype != dtype:
        raise ValueError("base must be a run of the same listing on the same inputs")
    order = _site_order(lst.n_layers, lst.mlp_dim)
    first = order["output"]
    for new, old in ((ablate, bablate), (patch, bpatch)):
        for key in new.keys() | old.keys():
            if not _same(new.get(key), old.get(key)):
                first = min(first, order[_site(key[0] if isinstance(key, tuple) else key)])
    for l in block.keys() | bblock.keys():
        if not _same(block.get(l), bblock.get(l)):
            first = min(first, order[f"L{l} attn"])
    for l, h in attend.keys() | battend.keys():
        if not _same(attend.get((l, h)), battend.get((l, h))):
            first = min(first, order[f"L{l} attn"])
    for site in hold.keys() | bhold.keys():
        if hold.get(site) is not bhold.get(site):
            first = min(first, order[site])
    return first


def _term(q: torch.Tensor, k: torch.Tensor, h: int, c: int) -> torch.Tensor:
    return q[:, :, None, h, c] * k[:, None, :, h, c]


def _column(t: torch.Tensor, u: int) -> torch.Tensor:
    return t[..., u]


def _write(act: torch.Tensor, W: torch.Tensor, u: int) -> torch.Tensor:
    return act[..., u, None] * W[u]


@torch.no_grad()
def interpret(lst: Listing, x: torch.Tensor, *, ablate: dict | None = None, patch: dict | None = None,
              block: dict | None = None, attend: dict | None = None, hold: dict | None = None,
              base: Run | None = None, dtype: torch.dtype = torch.float64) -> Run:
    """Run a listing on inputs x [B, n], unit by unit.

    units: a QK channel's score term q_c k_c / √D [B, Tq, T] (query, key); an OV or MLP unit's
    activation [B, Tq]. writes: the residual write of each source ("token" or "x", "pos") [B, T, d]
    and of each OV and MLP unit [B, Tq, d]. Tq is T, or 1 in the last layer with (readout last).
    Units and writes are computed when first read. resid: the residual each site reads ("L0 attn",
    "L0 mlp", ..., "output"), before its norm.
    ablate: {unit name: value}; the unit's activation is replaced by the value (broadcast over
    the batch, e.g. its mean from `unit_means`).
    patch: {(unit name, side): {writer name: write}}; that one read sees those writers' writes
    replaced (a write broadcasts against [B, T, d]). Sides are q, k (QK), gate, v (OV), gate, up
    (MLP), and ("output", "read").
    block: {layer: bool [T, T]}; those (query, key) pairs get no attention (softmax over the rest).
    attend: {(layer, head): attention [B, T, T]}, used in place of the head's own.
    hold: {site: f}, for a site of `resid`: the residual there is replaced by f(residual), for that
    site and all after it. `resid` keeps what it was before. Not with `patch`.
    base: a run of the same listing on the same x (the same objects). Every site before the first
    whose ablations, patches, blocks, attention or holds differ from base's is taken from it, not
    recomputed; the run is the same."""
    ablate, patch, block, attend, hold = ablate or {}, patch or {}, block or {}, attend or {}, hold or {}
    if patch and hold:
        raise ValueError("a held residual has no writers to patch")
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)
    B, T = x.shape
    H, D, d, M, L = lst.heads, lst.head_dim, lst.d, lst.mlp_dim, lst.n_layers
    HD, last = H * D, lst.readout == "last"
    order = _site_order(L, M)
    start = 0 if base is None else _resume(lst, x, dtype, ablate, patch, block, attend, hold, base)
    run = Run(setup=(lst, x, dtype, ablate, patch, block, attend, hold))
    inp = "token" if lst.vocab is not None else "x"
    if start:
        run.writes.take(base.writes, [inp, "pos"])
        r = base.resid[list(order)[start]]
    else:
        run.writes.put(inp, T_(lst.embed)[x] if lst.vocab is not None else x.to(dtype)[..., None] * T_(lst.embed[0]))
        run.writes.put("pos", T_(lst.pos)[:T].expand(B, T, d))
        r = run.writes[inp] + run.writes["pos"]

    def norm(r_: torch.Tensor) -> torch.Tensor:
        return r_ / torch.sqrt(r_.pow(2).mean(-1, keepdim=True) + EPS)

    def reads(r_: torch.Tensor, nr: torch.Tensor, W: torch.Tensor, sides: list[tuple[list[str], str]],
              at: slice) -> torch.Tensor:
        """The reads W [U, d] of norm(r_) = nr at positions `at`, W's rows the units of each
        (names, side) in turn, with any patched read recomputed on its patched residual."""
        out = nr[:, at] @ W.T
        if patch:
            col = 0
            for names, side in sides:
                for u, name in enumerate(names):
                    swap = patch.get((name, side))
                    if swap:
                        rp = r_[:, at] - sum(run.writes[s][:, at] - _at(w, at) for s, w in swap.items())
                        out[..., col + u] = norm(rp) @ W[col + u]
                col += len(names)
        return out

    def _at(w, at: slice) -> torch.Tensor:
        """A patched write at positions `at`: [.., T, d] is sliced, a [d] vector broadcasts."""
        w = torch.as_tensor(w, dtype=dtype)
        return w[..., at, :] if w.dim() > 1 else w

    def ablated(name: str, shape: tuple) -> torch.Tensor:
        return torch.as_tensor(ablate[name], dtype=dtype).expand(shape).clone()

    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    every = slice(None)
    for l in range(L):
        qk_names, ov_names, mlp_names = _layer_names(l, H, D, M)
        at = slice(-1, None) if last and l == L - 1 else every   # the query positions this layer runs at
        Tq = 1 if at != every else T
        if order[f"L{l} attn"] < start:
            run.resid[f"L{l} attn"] = base.resid[f"L{l} attn"]
            run.units.take(base.units, qk_names + ov_names)
            run.writes.take(base.writes, ov_names)
            run.layers.append({k: v for k, v in base.layers[l].items() if not k.startswith("mlp")})
        else:
            run.resid[f"L{l} attn"] = r
            r = hold[f"L{l} attn"](r) if f"L{l} attn" in hold else r
            nr = norm(r)
            stack = lambda *ws: T_(np.stack(ws).reshape(len(ws) * HD, d))
            q_pre, g_pre = reads(r, nr, stack(lst.qk[l, :, :, 0], lst.ov[l, :, :, 0]),
                                 [(qk_names, "q"), (ov_names, "gate")], at).split(HD, -1)
            k_pre, v = reads(r, nr, stack(lst.qk[l, :, :, 1], lst.ov[l, :, :, 1]),
                             [(qk_names, "k"), (ov_names, "v")], every).split(HD, -1)
            q = F.rms_norm(F.silu(q_pre.reshape(B, Tq, H, D)), (D,), None, EPS) * (T_(lst.gamma[l]) / math.sqrt(D))
            k = F.rms_norm(F.silu(k_pre.reshape(B, T, H, D)), (D,), None, EPS)
            scores = torch.einsum("bihc,bjhc->bhij", q, k)    # the sum of every channel's term
            for u, name in enumerate(qk_names):
                h, c = divmod(u, D)
                if name in ablate:
                    a = ablated(name, (B, Tq, T))
                    scores[:, h] += a - _term(q, k, h, c)
                    run.units.put(name, a)
                else:
                    run.units.defer(name, _term, q, k, h, c)
            if lst.causal:
                scores = scores.masked_fill(causal[at], float("-inf"))
            if l in block:
                scores = scores.masked_fill(block[l][at], float("-inf"))
            A = scores.softmax(-1)
            for h in range(H):
                if (l, h) in attend:
                    A[:, h] = attend[l, h][:, at]
            o = torch.einsum("bhij,bjhc->bihc", A, v.reshape(B, T, H, D)).reshape(B, Tq, HD)
            act = torch.sigmoid(g_pre) * o
            for u, name in enumerate(ov_names):
                if name in ablate:
                    act[..., u] = ablated(name, (B, Tq))
            Wo = T_(lst.ov[l, :, :, 2].reshape(HD, d))
            for u, name in enumerate(ov_names):
                run.units.defer(name, _column, act, u)
                run.writes.defer(name, _write, act, Wo, u)
            write = act @ Wo
            run.layers.append({"A": A, "q": q, "k": k, "ov": act, "attn write": write})
            r = r[:, at] + write
        if not M:
            continue
        if order[f"L{l} mlp"] < start:
            run.resid[f"L{l} mlp"] = base.resid[f"L{l} mlp"]
            run.units.take(base.units, mlp_names)
            run.writes.take(base.writes, mlp_names)
            run.layers[l].update({k: v for k, v in base.layers[l].items() if k.startswith("mlp")})
        else:
            run.resid[f"L{l} mlp"] = r
            r = hold[f"L{l} mlp"](r) if f"L{l} mlp" in hold else r
            W = T_(lst.mlp[l, :, :2].transpose(1, 0, 2).reshape(2 * M, d))
            gate, up = reads(r, norm(r), W, [(mlp_names, "gate"), (mlp_names, "up")], at).split(M, -1)
            act = F.silu(gate) * up
            for u, name in enumerate(mlp_names):
                if name in ablate:
                    act[..., u] = ablated(name, (B, Tq))
            Wd = T_(lst.mlp[l, :, 2])
            for u, name in enumerate(mlp_names):
                run.units.defer(name, _column, act, u)
                run.writes.defer(name, _write, act, Wd, u)
            write = act @ Wd
            run.layers[l].update({"mlp": act, "mlp write": write})
            r = r + write
    run.resid["output"] = r
    r = hold["output"](r) if "output" in hold else r
    swap = patch.get(("output", "read"))
    if swap:
        at = slice(-1, None) if last else every
        r = r - sum(run.writes[s][:, at] - _at(w, at) for s, w in swap.items())
    logits = norm(r) @ T_(lst.reads).T
    run.logits = logits if lst.readout == "all" else logits[:, -1]
    return run


def unit_means(run: Run) -> dict[str, torch.Tensor]:
    """Each unit's mean activation over the batch, per position (for mean ablation)."""
    return {name: a.mean(0) for name, a in run.units.items()}


def reframe(lst: Listing, Q: np.ndarray) -> Listing:
    """The same listing in another frame: Q's columns are the new slots, in lst's slots."""
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape != (lst.d, lst.d) or not np.allclose(Q.T @ Q, np.eye(lst.d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    def rot(a: np.ndarray) -> np.ndarray:
        return _rotate(a, Q).astype(np.float32)

    return Listing(n=lst.n, readout=lst.readout, causal=lst.causal, heads=lst.heads, head_dim=lst.head_dim,
                   d=lst.d, vocab=lst.vocab, out=lst.out, embed=rot(lst.embed), pos=rot(lst.pos),
                   qk=rot(lst.qk), gamma=lst.gamma.copy(), ov=rot(lst.ov), mlp=rot(lst.mlp), reads=rot(lst.reads))
