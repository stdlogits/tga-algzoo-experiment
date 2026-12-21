"""L, a unit-by-unit assembly language for TGA (docs/L.md).

The reader (s-expressions, shared with H), the listing (parsed and printed), the assembler
(listing to model), the disassembler (model to listing, in a chosen frame), the interpreter (a
listing run unit by unit, with mean ablation and read patching for `unit_graph.py`), and the
writer frame (a block per writer, quartimax axes inside each).

A listing is held as dense float32 arrays in slot coordinates; omitted forms are their defaults
(zero vectors, and γ = 1). The assembler places slot j of the frame at model coordinate j, so
disassembling an assembled listing in the identity frame gives it back exactly.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
import torch
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer

EPS = 1e-6
WIDTH = 100


# --- s-expressions -------------------------------------------------------------------------------

def read(text: str) -> list:
    """Every form in `text`. Numbers become floats, other atoms stay strings; `;` starts a comment."""
    toks = re.findall(r"[()]|[^\s()]+", re.sub(r";[^\n]*", "", text))

    def form(i: int):
        if toks[i] == ")":
            raise SyntaxError("unexpected )")
        if toks[i] == "(":
            out, i = [], i + 1
            while toks[i] != ")":
                x, i = form(i)
                out.append(x)
            return out, i + 1
        try:
            return float(toks[i]), i + 1
        except ValueError:
            return toks[i], i + 1

    forms, i = [], 0
    try:
        while i < len(toks):
            x, i = form(i)
            forms.append(x)
    except IndexError:
        raise SyntaxError("unbalanced parentheses") from None
    return forms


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
    blocks: list[int]           # the frame's block sizes; d is their sum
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
    def d(self) -> int:
        return sum(self.blocks)

    @property
    def n_layers(self) -> int:
        return self.qk.shape[0]

    @property
    def mlp_dim(self) -> int:
        return self.mlp.shape[1]

    def slot_names(self) -> list[str]:
        return [f"(d {b} {i})" for b, size in enumerate(self.blocks) for i in range(size)]


def _int(x, what: str) -> int:
    if not isinstance(x, float) or x != int(x) or x < 0:
        raise SyntaxError(f"{what} must be a whole number, got {x!r}")
    return int(x)


class _Vectors:
    """Evaluates L's vector expressions: (d b i), numbers, + - *, as in Scheme."""

    def __init__(self, blocks: list[int]) -> None:
        self.blocks, self.d = blocks, sum(blocks)
        self.offset = np.concatenate([[0], np.cumsum(blocks)]).astype(int)

    def eval(self, e):
        if isinstance(e, float):
            return e
        if isinstance(e, str):
            raise SyntaxError(f"unknown symbol {e!r}")  # noqa: TRY004 (a listing error, not a type error)
        if not e:
            raise SyntaxError("empty form")
        op, *args = e
        if op == "d":
            if len(args) != 2:
                raise SyntaxError(f"a slot is (d block index), got {e!r}")
            b, i = _int(args[0], "block"), _int(args[1], "index")
            if b >= len(self.blocks) or i >= self.blocks[b]:
                raise SyntaxError(f"no slot {e!r} in blocks {self.blocks}")
            v = np.zeros(self.d)
            v[self.offset[b] + i] = 1.0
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
    blocks = [_int(s, "block size") for s in head["d"][1:]]
    vec = _Vectors(blocks)
    d = vec.d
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
    return Listing(n=n, readout=readout, causal="causal" in head, heads=H, head_dim=D, blocks=blocks,
                   vocab=vocab, out=C, embed=f32(embed), pos=f32(pos), qk=f32(qk), gamma=f32(gamma),
                   ov=f32(ov), mlp=f32(mlp), reads=f32(reads))


def _vec_str(v: np.ndarray, slots: list[str]) -> str:
    terms = [s if c == 1 else f"(* {num(c)} {s})" for c, s in zip(v, slots) if c != 0]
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
             "     (d " + " ".join(map(str, lst.blocks)) + "))", ""]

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


@dataclass
class Frame:
    """An orthonormal frame for the residual: Q's columns are the slots, in model coordinates,
    grouped into blocks of the given sizes."""

    Q: np.ndarray
    blocks: list[int]

    @classmethod
    def identity(cls, d: int) -> Frame:
        return cls(np.eye(d), [d])


def disassemble(model: TGATransformer, frame: Frame | None = None) -> Listing:
    """A TGA model as a listing in `frame` (default: the model's own coordinates, one block)."""
    cfg = model.cfg
    if cfg.arch != "tga":
        raise ValueError(f"L covers the tga architecture only, not {cfg.arch}")
    if cfg.n_kv_heads != cfg.n_heads:
        raise ValueError("L has no grouped-query heads")
    if cfg.eps != EPS:
        raise ValueError(f"L assumes eps = {EPS}, the model has {cfg.eps}")
    d, H, D, L, M = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.n_layers, cfg.mlp_dim
    frame = frame or Frame.identity(d)
    Q = np.asarray(frame.Q, dtype=np.float64)
    if Q.shape != (d, d) or not np.allclose(Q.T @ Q, np.eye(d), atol=1e-9) or sum(frame.blocks) != d:
        raise ValueError("the frame must be an orthonormal d × d matrix with blocks summing to d")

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
                   blocks=list(frame.blocks), vocab=cfg.input_range if model.embed is not None else None,
                   out=cfg.output_size, embed=f32(rot(embed)), pos=f32(rot(pos)), qk=f32(qk),
                   gamma=f32(gamma), ov=f32(ov), mlp=f32(mlp), reads=f32(reads))


# --- interpreter ---------------------------------------------------------------------------------

def unit_names(lst: Listing) -> list[str]:
    """Every unit, named as in `unit_graph.py`: "L0 QK 0.3", "L0 OV 0.3", "L0 MLP 5"."""
    H, D = lst.heads, lst.head_dim
    out = []
    for l in range(lst.n_layers):
        out += [f"L{l} QK {h}.{c}" for h in range(H) for c in range(D)]
        out += [f"L{l} OV {h}.{c}" for h in range(H) for c in range(D)]
        out += [f"L{l} MLP {c}" for c in range(lst.mlp_dim)]
    return out


@dataclass
class Run:
    logits: torch.Tensor | None = None                    # [B, T, out] (readout all) or [B, out]
    units: dict[str, torch.Tensor] = field(default_factory=dict)
    writes: dict[str, torch.Tensor] = field(default_factory=dict)
    layers: list[dict] = field(default_factory=list)      # per layer: attention A [B, H, T, T], keys k [B, T, H, D]
    resid: dict[str, torch.Tensor] = field(default_factory=dict)  # the residual each site reads [B, T, d]


def interpret(lst: Listing, x: torch.Tensor, *, ablate: dict | None = None, patch: dict | None = None,
              block: dict | None = None, dtype: torch.dtype = torch.float64) -> Run:
    """Run a listing on inputs x [B, n], unit by unit.

    units: a QK channel's score term q_c k_c / √D [B, T, T] (query, key); an OV or MLP unit's
    activation [B, T]. writes: the residual write [B, T, d] of each source ("token" or "x", "pos")
    and of each OV and MLP unit. resid: the residual [B, T, d] each site reads ("L0 attn", "L0 mlp",
    ..., "output"), before its norm.
    ablate: {unit name: value}; the unit's activation is replaced by the value (broadcast over
    the batch, e.g. its mean from `unit_means`).
    patch: {(unit name, side): {writer name: write}}; that one read sees those writers' writes
    replaced. Sides are q, k (QK), gate, v (OV), gate, up (MLP), and ("output", "read").
    block: {layer: bool [T, T]}; those (query, key) pairs get no attention (softmax over the rest)."""
    ablate, patch = ablate or {}, patch or {}
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)
    B, T = x.shape
    H, D, d, M = lst.heads, lst.head_dim, lst.d, lst.mlp_dim
    run = Run()
    if lst.vocab is not None:
        run.writes["token"] = T_(lst.embed)[x]
    else:
        run.writes["x"] = x.to(dtype)[..., None] * T_(lst.embed[0])
    run.writes["pos"] = T_(lst.pos)[:T].expand(B, T, d)
    r = run.writes["token" if lst.vocab is not None else "x"] + run.writes["pos"]

    def norm(r_: torch.Tensor) -> torch.Tensor:
        return r_ / torch.sqrt(r_.pow(2).mean(-1, keepdim=True) + EPS)

    def reads(r_: torch.Tensor, W: torch.Tensor, names: list[str], side: str) -> torch.Tensor:
        """norm(r) @ W.T [B, T, U], with any patched read recomputed on its patched residual."""
        out = norm(r_) @ W.T
        for u, name in enumerate(names):
            swap = patch.get((name, side))
            if swap:
                rp = r_ - sum(run.writes[s] - torch.as_tensor(w, dtype=dtype) for s, w in swap.items())
                out[..., u] = norm(rp) @ W[u]
        return out

    def ablated(name: str, act: torch.Tensor) -> torch.Tensor:
        if name in ablate:
            return torch.as_tensor(ablate[name], dtype=dtype).expand_as(act).clone()
        return act

    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    for l in range(lst.n_layers):
        run.resid[f"L{l} attn"] = r
        qk_names = [f"L{l} QK {h}.{c}" for h in range(H) for c in range(D)]
        ov_names = [f"L{l} OV {h}.{c}" for h in range(H) for c in range(D)]
        q_pre = reads(r, T_(lst.qk[l, :, :, 0].reshape(H * D, d)), qk_names, "q").view(B, T, H, D)
        k_pre = reads(r, T_(lst.qk[l, :, :, 1].reshape(H * D, d)), qk_names, "k").view(B, T, H, D)
        g_pre = reads(r, T_(lst.ov[l, :, :, 0].reshape(H * D, d)), ov_names, "gate")
        v = reads(r, T_(lst.ov[l, :, :, 1].reshape(H * D, d)), ov_names, "v").view(B, T, H, D)
        q = F.rms_norm(F.silu(q_pre), (D,), None, EPS) * T_(lst.gamma[l])
        k = F.rms_norm(F.silu(k_pre), (D,), None, EPS)
        term = torch.einsum("bihc,bjhc->bhcij", q, k) / math.sqrt(D)       # [B, H, D, T, T]
        for h in range(H):
            for c in range(D):
                name = f"L{l} QK {h}.{c}"
                term[:, h, c] = ablated(name, term[:, h, c])
                run.units[name] = term[:, h, c]
        scores = term.sum(2)
        if lst.causal:
            scores = scores.masked_fill(causal, float("-inf"))
        if block and l in block:
            scores = scores.masked_fill(block[l], float("-inf"))
        A = scores.softmax(-1)
        run.layers.append({"A": A, "k": k})
        o = torch.einsum("bhij,bjhc->bihc", A, v).reshape(B, T, H * D)
        act = torch.sigmoid(g_pre) * o
        Wo = T_(lst.ov[l, :, :, 2].reshape(H * D, d))
        for u, name in enumerate(ov_names):
            act[..., u] = ablated(name, act[..., u])
            run.units[name] = act[..., u]
            run.writes[name] = act[..., u, None] * Wo[u]
        r = r + act @ Wo
        if M:
            run.resid[f"L{l} mlp"] = r
            names = [f"L{l} MLP {c}" for c in range(M)]
            gate = reads(r, T_(lst.mlp[l, :, 0]), names, "gate")
            up = reads(r, T_(lst.mlp[l, :, 1]), names, "up")
            act = F.silu(gate) * up
            Wd = T_(lst.mlp[l, :, 2])
            for u, name in enumerate(names):
                act[..., u] = ablated(name, act[..., u])
                run.units[name] = act[..., u]
                run.writes[name] = act[..., u, None] * Wd[u]
            r = r + act @ Wd
    run.resid["output"] = r
    swap = patch.get(("output", "read"))
    if swap:
        r = r - sum(run.writes[s] - torch.as_tensor(w, dtype=dtype) for s, w in swap.items())
    logits = norm(r) @ T_(lst.reads).T
    run.logits = logits if lst.readout == "all" else logits[:, -1]
    return run


def unit_means(run: Run) -> dict[str, torch.Tensor]:
    """Each unit's mean activation over the batch, per position (for mean ablation)."""
    return {name: a.mean(0) for name, a in run.units.items()}


def reframe(lst: Listing, frame: Frame) -> Listing:
    """The same listing in another frame: frame.Q's columns are the new slots, in lst's slots."""
    Q = np.asarray(frame.Q, dtype=np.float64)
    if Q.shape != (lst.d, lst.d) or not np.allclose(Q.T @ Q, np.eye(lst.d), atol=1e-9) or sum(frame.blocks) != lst.d:
        raise ValueError("the frame must be an orthonormal d × d matrix with blocks summing to d")

    def rot(a: np.ndarray) -> np.ndarray:
        return _rotate(a, Q).astype(np.float32)

    return Listing(n=lst.n, readout=lst.readout, causal=lst.causal, heads=lst.heads, head_dim=lst.head_dim,
                   blocks=list(frame.blocks), vocab=lst.vocab, out=lst.out, embed=rot(lst.embed), pos=rot(lst.pos),
                   qk=rot(lst.qk), gamma=lst.gamma.copy(), ov=rot(lst.ov), mlp=rot(lst.mlp), reads=rot(lst.reads))


def _vectors(lst: Listing) -> np.ndarray:
    """Every read and write vector of a listing, as rows of length d (zero rows left out)."""
    d = lst.d
    V = np.concatenate([a.reshape(-1, d) for a in (lst.embed, lst.pos, lst.qk, lst.ov, lst.mlp, lst.reads)])
    V = V.astype(np.float64)
    return V[np.linalg.norm(V, axis=1) > 0]


def _quartimax(V: np.ndarray, w: np.ndarray, iters: int = 1000) -> np.ndarray:
    """The rotation R that concentrates the unit rows of V in few columns: R maximizes
    Σ_i w_i Σ_j (V R)_ij⁴, by the orthomax SVD iteration from the identity."""
    R, last = np.eye(V.shape[1]), 0.0
    for _ in range(iters):
        U, s, Wt = np.linalg.svd(V.T @ (w[:, None] * (V @ R) ** 3))
        R = U @ Wt
        if s.sum() - last <= 1e-12 * s.sum():
            break
        last = s.sum()
    return R


def _writer_groups(lst: Listing, run: Run) -> list[tuple[str, np.ndarray]]:
    """What each writer adds to the residual, in the order the residual meets it, as samples
    [N, d]: the constant (the embedding's mean), the token or value, position, then each layer's
    attention and MLP writes, each centered."""
    d = lst.d
    emb = sum(run.writes[s] for s in ("token", "x", "pos") if s in run.writes).reshape(-1, d).numpy()
    groups = [("one", emb.mean(0, keepdims=True))]
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)   # position: the same in every input
            groups.append((s, (w - w.mean(0)).numpy()))
    for layer in range(lst.n_layers):
        for kind, name in (("OV", "attn"), ("MLP", "mlp")):
            ws = [w for n, w in run.writes.items() if n.startswith(f"L{layer} {kind} ")]
            if ws:
                w = sum(ws).reshape(-1, d).numpy()
                groups.append((f"L{layer} {name}", w - w.mean(0)))
    return groups


def writer_frame(lst: Listing, x: torch.Tensor, *, rel: float = 1e-3) -> tuple[Frame, list[str]]:
    """A frame with a block per writer, in the order the residual meets them: the constant, the
    token or value, position, then each layer's attention and MLP. A writer's block is the part of
    its write the earlier blocks don't hold (directions carrying more than `rel` of its energy);
    what no writer claims is a last block. Inside each block the axes concentrate every read and
    write vector in few slots (quartimax, each vector weighted by its share in the block), ordered
    by the writer's energy and signed so the residual's mean (or skew) along each is positive.

    Energies come from running the listing on x, which makes them unit-scale invariant. Frame.Q is
    in lst's slot coordinates (for `reframe`, or `disassemble` of the model lst came from in its
    own coordinates); the names say which writer opened each block."""
    d = lst.d
    run = interpret(lst, x)
    Z = torch.cat([(r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)).reshape(-1, d) for r in run.resid.values()]).numpy()
    V = _vectors(lst)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    P = np.eye(d)                                   # projector onto what no block holds yet
    cols, blocks, names = [], [], []

    def add(B: np.ndarray, samples: np.ndarray, name: str) -> None:
        nonlocal P
        Vb = V @ B
        share = (Vb**2).sum(1)
        keep = share > 1e-6
        if B.shape[1] > 1 and keep.any():
            B = B @ _quartimax(Vb[keep] / np.sqrt(share[keep, None]), share[keep])
        B = B[:, np.argsort(-((samples @ B) ** 2).mean(0), kind="stable")]
        Y = Z @ B
        m, sk = Y.mean(0), ((Y - Y.mean(0)) ** 3).mean(0)
        sign = np.where(np.abs(m) > 1e-3, np.sign(m), np.sign(sk))
        cols.append(B * np.where(sign == 0, 1.0, sign))
        blocks.append(B.shape[1])
        names.append(name)
        P = P - B @ B.T

    for name, g in _writer_groups(lst, run):
        energy = float((g**2).sum(1).mean())
        if sum(blocks) == d or energy == 0:
            continue
        lam, U = np.linalg.eigh((g @ P).T @ (g @ P) / len(g))
        k = min(int((lam > rel * energy).sum()), d - sum(blocks))
        if k:
            add(U[:, np.argsort(-lam)[:k]], g, name)
    if sum(blocks) < d:
        lam, U = np.linalg.eigh(P)
        add(U[:, lam > 0.5], Z, "rest")
    return Frame(np.concatenate(cols, 1), blocks), names


def block_comment(names: list[str]) -> str:
    """A comment line naming the writer that opened each block, for the top of a listing."""
    say = {"one": "the constant", "token": "token", "x": "value", "pos": "position", "rest": "no writer"}
    return "; blocks by first writer: " + ", ".join(f"(d {b}) {say.get(n, n)}" for b, n in enumerate(names)) + "\n"
