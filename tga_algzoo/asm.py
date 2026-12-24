"""etaoin, a unit-by-unit assembly language for bTGA, Hybrid (bGDN + bTGA), and bGDN (docs/etaoin.md).

The reader (s-expressions, shared with shrdlu), the listing (parsed and printed), the assembler
(listing to model), the disassembler (model to listing, in the canonical frame of `frame.py` or a
given rotation) and the interpreter (a listing run unit by unit, with mean ablation, residual read
patching, bilinear B_h edge cutting, and per-OV routing patching for `unit_graph.py`).

A listing is held as dense float32 arrays in slot coordinates; omitted forms take their defaults
(zero vectors, γ = 1, B_h = I). The assembler places slot j at model coordinate j and every folded
RMSNorm gain at 1, so disassembling an assembled listing in the model's own coordinates (Q = I)
gives it back identically.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, lru_cache, reduce

import numpy as np
import torch
import torch.nn.functional as F

from .models import (
    BGDNTransformer,
    BTGATransformer,
    HybridTransformer,
    MixerType,
    ModelConfig,
    build_model,
)

EPS = 1e-6
WIDTH = 100
ARCHES = ("btga", "hybrid", "bgdn")


# --- s-expressions -------------------------------------------------------------------------------

_TOKEN = re.compile(r"[()]|[^\s()]+")
_NUM_CHARS = frozenset("0123456789+-.")


def read(text: str) -> list:
    """Every form in `text`. Numbers become floats, other atoms stay strings; `;` starts a comment."""
    if ";" in text:
        text = re.sub(r";[^\n]*", "", text)
    atoms: dict[str, float | str] = {}
    atoms_get = atoms.get
    num_chars = _NUM_CHARS
    float_ = float
    stack: list[list] = [[]]
    cur = stack[0]
    for tok in _TOKEN.findall(text):
        if tok == "(":
            nxt: list = []
            stack.append(nxt)
            cur = nxt
        elif tok == ")":
            if len(stack) == 1:
                raise SyntaxError("unexpected )")
            done = stack.pop()
            cur = stack[-1]
            cur.append(done)
        else:
            atom = atoms_get(tok)
            if atom is None:
                if tok[0] in num_chars:
                    try:
                        atom = float_(tok)
                    except ValueError:
                        atom = tok
                else:
                    atom = tok
                atoms[tok] = atom
            cur.append(atom)
    if len(stack) != 1:
        raise SyntaxError("unbalanced parentheses")
    return stack[0]


def num(x) -> str:
    """The shortest decimal that reads back as the same float32."""
    x = np.float32(x)
    if x == 0:
        return "0"
    ax = abs(float(x))
    if 1e-4 <= ax < 1e7:
        return np.format_float_positional(x, unique=True, trim="-")
    return np.format_float_scientific(x, unique=True, trim="-")


# --- the listing ---------------------------------------------------------------------------------

@dataclass
class Layer:
    """One layer's exact parameters in slot coordinates (mixer + optional SwiGLU MLP).

    Shared fields (both `btga` and `bgdn`):
      q:   [H, D, d]     Q neuron reads (r/ρ -> q_pre)
      k:   [H, D, d]     K neuron reads (r/ρ -> k_pre)
      B:   [H, D, D]     per-head bilinear routing matrices (q_h @ B_h), identity default
      ov:  [H, D, 3, d]  OV units: gate read, v read, residual write (with output_norm folded in for bGDN)
      mlp: [M, 3, d]     SwiGLU MLP units: gate read, up read, residual write

    `btga`-only:
      gamma: [H, D]      per-channel query norm gain (default 1)

    `bgdn`-only:
      q_conv, k_conv, v_conv: [H, D, K]  depthwise causal conv weights (oldest tap to lag 0)
      a_read, b_read:         [H, d]     decay and write-rate control reads
      A_log, dt_bias:         [H]        scalar decay parameters
    """

    mixer: MixerType
    q: np.ndarray
    k: np.ndarray
    B: np.ndarray
    ov: np.ndarray
    mlp: np.ndarray
    gamma: np.ndarray | None = None
    q_conv: np.ndarray | None = None
    k_conv: np.ndarray | None = None
    v_conv: np.ndarray | None = None
    a_read: np.ndarray | None = None
    b_read: np.ndarray | None = None
    A_log: np.ndarray | None = None
    dt_bias: np.ndarray | None = None

    def copy(self) -> Layer:
        return Layer(
            mixer=self.mixer,
            q=self.q.copy(),
            k=self.k.copy(),
            B=self.B.copy(),
            ov=self.ov.copy(),
            mlp=self.mlp.copy(),
            gamma=None if self.gamma is None else self.gamma.copy(),
            q_conv=None if self.q_conv is None else self.q_conv.copy(),
            k_conv=None if self.k_conv is None else self.k_conv.copy(),
            v_conv=None if self.v_conv is None else self.v_conv.copy(),
            a_read=None if self.a_read is None else self.a_read.copy(),
            b_read=None if self.b_read is None else self.b_read.copy(),
            A_log=None if self.A_log is None else self.A_log.copy(),
            dt_bias=None if self.dt_bias is None else self.dt_bias.copy(),
        )


@dataclass
class Listing:
    """A bTGA, Hybrid (bGDN + bTGA), or bGDN model in slot coordinates.

    Reads are taken of r/ρ with pre-sublayer RMSNorm gains folded in; for bGDN layers, output_norm
    is folded into OV writes.
    """

    arch: str                   # "btga", "hybrid", or "bgdn"
    n: int
    readout: str                # "last" or "all"
    causal: bool
    pos_embed: bool
    heads: int
    head_dim: int
    mlp_dim: int
    d: int                      # residual width: slots (d 0) to (d d-1)
    vocab: int | None           # token values, or None for a continuous input (`val`)
    out: int
    embed: np.ndarray           # [vocab, d] token rows, or [1, d] the val vector
    pos: np.ndarray             # [n, d] (zeros when pos_embed is False)
    layers: list[Layer]
    reads: np.ndarray           # [out, d]: the readout
    conv_size: int = 0          # bGDN conv width (> 0 for hybrid/bgdn, 0 for btga)
    val_bias: np.ndarray | None = None  # [d] learned constant token vector for continuous NoPE models

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def slot_names(self) -> list[str]:
        return [f"(d {i})" for i in range(self.d)]

    def copy(self, *, layers: set[int] | tuple[int, ...] | None = None, copy_io: bool = True) -> Listing:
        """Fast copy of a Listing. When `layers` is given, only those layer indices are cloned
        (untouched layers are shared read-only), avoiding full `copy.deepcopy` overhead."""
        if layers is None:
            new_layers = [ly.copy() for ly in self.layers]
        else:
            lset = set(layers)
            new_layers = [ly.copy() if i in lset else ly for i, ly in enumerate(self.layers)]
        return Listing(
            arch=self.arch,
            n=self.n,
            readout=self.readout,
            causal=self.causal,
            pos_embed=self.pos_embed,
            heads=self.heads,
            head_dim=self.head_dim,
            mlp_dim=self.mlp_dim,
            d=self.d,
            vocab=self.vocab,
            out=self.out,
            embed=self.embed.copy() if copy_io else self.embed,
            pos=self.pos.copy() if copy_io else self.pos,
            layers=new_layers,
            reads=self.reads.copy() if copy_io else self.reads,
            conv_size=self.conv_size,
            val_bias=(
                None if self.val_bias is None
                else (self.val_bias.copy() if copy_io else self.val_bias)
            ),
        )


def _int(x, what: str) -> int:
    if not isinstance(x, float) or x != int(x) or x < 0:
        raise SyntaxError(f"{what} must be a whole number, got {x!r}")
    return int(x)


def _float(x, what: str) -> float:
    if not isinstance(x, float):
        raise SyntaxError(f"{what} must be a number, got {x!r}")
    return x


class _Vectors:
    """Evaluates etaoin's vector expressions over named basis symbols `(sym i)`: e.g. `(d i)` or `(k i)`."""

    def __init__(self, dim: int, sym: str = "d") -> None:
        self.dim = dim
        self.sym = sym

    def _terms(self, e) -> np.ndarray | None:
        v = np.zeros(self.dim)
        sym = self.sym
        dim = self.dim
        terms = e[1:] if (type(e) is list and e and e[0] == "+") else (e,)
        for t in terms:
            if type(t) is not list:
                return None
            if len(t) == 3 and t[0] == "*" and type(t[1]) is float and type(t[2]) is list:
                c, t = t[1], t[2]
            else:
                c = 1.0
            if (
                len(t) != 2
                or t[0] != sym
                or type(t[1]) is not float
                or not t[1].is_integer()
                or not 0 <= t[1] < dim
            ):
                return None
            v[int(t[1])] += c
        return v

    def eval(self, e):
        if isinstance(e, float):
            return e
        if isinstance(e, str):
            raise SyntaxError(f"unknown symbol {e!r}")
        if not e:
            raise SyntaxError("empty form")
        op, *args = e
        if op == self.sym:
            if len(args) != 1:
                raise SyntaxError(f"expected ({self.sym} index), got {e!r}")
            i = _int(args[0], self.sym)
            if i >= self.dim:
                raise SyntaxError(f"no {e!r} in dim = {self.dim}")
            v = np.zeros(self.dim)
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
        v = self._terms(e)
        if v is not None:
            return v
        v = self.eval(e)
        if isinstance(v, float):
            if v != 0:
                raise SyntaxError(f"expected a vector, got the number {v}")
            return np.zeros(self.dim)
        return v


def _parse_conv(form, K: int) -> np.ndarray:
    if not isinstance(form, list) or form[:1] != ["conv"] or len(form) != 1 + K:
        raise SyntaxError(f"expected (conv w0 ... w{K - 1}), got {form!r}")
    return np.array([_float(v, "conv weight") for v in form[1:]], dtype=np.float64)


def _expected_mixers(arch: str, L: int) -> list[MixerType]:
    if L < 1:
        raise SyntaxError(f"{arch} listing needs at least 1 layer")
    if arch == "btga":
        return ["btga"] * L
    if arch == "bgdn":
        return ["bgdn"] * L
    if arch == "hybrid":
        if L < 2:
            raise SyntaxError(f"hybrid requires at least 2 layers, got {L}")
        return ["bgdn"] * (L - 1) + ["btga"]
    raise SyntaxError(f"unknown architecture {arch!r}")


def _empty_layer(mixer: MixerType, H: int, D: int, M: int, d: int, K: int) -> Layer:
    eye_B = np.broadcast_to(np.eye(D, dtype=np.float64), (H, D, D)).copy()
    if mixer == "btga":
        return Layer(
            mixer="btga",
            q=np.zeros((H, D, d)),
            k=np.zeros((H, D, d)),
            B=eye_B,
            ov=np.zeros((H, D, 3, d)),
            mlp=np.zeros((M, 3, d)),
            gamma=np.ones((H, D)),
        )
    return Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d)),
        k=np.zeros((H, D, d)),
        B=eye_B,
        ov=np.zeros((H, D, 3, d)),
        mlp=np.zeros((M, 3, d)),
        q_conv=np.zeros((H, D, K)),
        k_conv=np.zeros((H, D, K)),
        v_conv=np.zeros((H, D, K)),
        a_read=np.zeros((H, d)),
        b_read=np.zeros((H, d)),
        A_log=np.zeros((H,)),
        dt_bias=np.zeros((H,)),
    )


def parse(text: str) -> Listing:
    """Parse etaoin source into a Listing (supports btga, hybrid, and bgdn)."""
    forms = read(text)
    if not forms or not isinstance(forms[0], list) or not forms[0] or forms[0][0] not in ARCHES:
        raise SyntaxError(f"a listing starts with one of {ARCHES}, got {forms[0][:1] if forms else None!r}")
    arch = forms[0][0]
    head = {}
    for f in forms[0][1:]:
        key = f if isinstance(f, str) else f[0]
        head[key] = f
    for key in ("n", "readout", "h", "mlp", "out", "d"):
        if key not in head:
            raise SyntaxError(f"the {arch} form needs ({key} ...)")
    if ("tok" in head) == ("val" in head):
        raise SyntaxError(f"the {arch} form needs one of (tok V) or val")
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
    if H * D != d:
        raise SyntaxError(f"heads × width ({H} × {D}) must equal d ({d})")

    has_bgdn = arch in ("hybrid", "bgdn")
    if has_bgdn:
        if "conv" not in head or len(head["conv"]) != 2:
            raise SyntaxError(f"the {arch} form needs (conv K)")
        K = _int(head["conv"][1], "conv")
        if K < 1:
            raise SyntaxError(f"conv width must be >= 1, got {K}")
        causal = True
        pos_embed = False
    else:
        K = 0
        causal = "causal" in head
        pos_embed = "nope" not in head

    vec = _Vectors(d, "d")
    kvec = _Vectors(D, "k")

    layer_forms = [f for f in forms[1:] if isinstance(f, list) and f[:1] == ["L"]]
    L = 1 + max((_int(f[1], "layer") for f in layer_forms), default=-1)
    mixers = _expected_mixers(arch, L)
    layers = [_empty_layer(mx, H, D, M, d, K) for mx in mixers]

    embed = np.zeros((vocab or 1, d))
    pos = np.zeros((n, d))
    val_bias = np.zeros((d,)) if (has_bgdn and vocab is None) else None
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
                elif g[:1] == ["bias"] and vocab is None and val_bias is not None:
                    if len(g) != 2:
                        raise SyntaxError(f"expected (bias vector), got {g!r}")
                    val_bias = vec.vector(g[1])
                elif g[:1] == ["pos"] and pos_embed:
                    t, (e,) = unit(g, "pos", n, 1)
                    pos[t] = vec.vector(e)
                else:
                    raise SyntaxError(f"unexpected {g!r} in embed")
        elif f[0] == "L":
            if len(f) < 3 or f[2] not in ("btga", "bgdn", "mlp"):
                raise SyntaxError(f"a layer form is (L l btga|bgdn|mlp ...), got {f[:3]!r}")
            l = _int(f[1], "layer")
            ly = layers[l]
            if f[2] == "mlp":
                for g in f[3:]:
                    c, ops = unit(g, "mlp", M, 3)
                    ly.mlp[c] = [vec.vector(e) for e in ops]
            else:
                if f[2] != ly.mixer:
                    raise SyntaxError(f"layer {l} of {arch} expects {ly.mixer}, got {f[2]}")
                for hf in f[3:]:
                    if not isinstance(hf, list) or hf[:1] != ["h"] or len(hf) < 2:
                        raise SyntaxError(f"expected (h k ...), got {hf!r}")
                    h = _int(hf[1], "head")
                    if h >= H:
                        raise SyntaxError(f"head {h} is out of range ({H} heads)")
                    for g in hf[2:]:
                        if not isinstance(g, list) or not g:
                            raise SyntaxError(f"unexpected {g!r} in head {h}")
                        tag = g[0]
                        if ly.mixer == "btga":
                            if tag == "k":
                                c, (kr,) = unit(g, "k", D, 1)
                                ly.k[h, c] = vec.vector(kr)
                            elif tag == "q":
                                if len(g) not in (3, 4, 5):
                                    raise SyntaxError(f"expected (q c read [γ] [route]), got {g!r}")
                                c = _int(g[1], "q")
                                if c >= D:
                                    raise SyntaxError(f"q {c} is out of range (size {D})")
                                ly.q[h, c] = vec.vector(g[2])
                                if len(g) >= 4:
                                    ly.gamma[h, c] = _float(g[3], "γ")
                                if len(g) == 5:
                                    ly.B[h, c] = kvec.vector(g[4])
                            elif tag == "ov":
                                c, ops = unit(g, "ov", D, 3)
                                ly.ov[h, c] = [vec.vector(e) for e in ops]
                            else:
                                raise SyntaxError(f"unexpected {g!r} in btga head {h}")
                        else:  # bgdn
                            if tag == "alpha":
                                if len(g) != 4:
                                    raise SyntaxError(f"expected (alpha read A_log dt_bias), got {g!r}")
                                ly.a_read[h] = vec.vector(g[1])
                                ly.A_log[h] = _float(g[2], "A_log")
                                ly.dt_bias[h] = _float(g[3], "dt_bias")
                            elif tag == "beta":
                                if len(g) != 2:
                                    raise SyntaxError(f"expected (beta read), got {g!r}")
                                ly.b_read[h] = vec.vector(g[1])
                            elif tag == "k":
                                c, (kr, cv) = unit(g, "k", D, 2)
                                ly.k[h, c] = vec.vector(kr)
                                ly.k_conv[h, c] = _parse_conv(cv, K)
                            elif tag == "q":
                                if len(g) not in (4, 5):
                                    raise SyntaxError(f"expected (q c read (conv ...) [route]), got {g!r}")
                                c = _int(g[1], "q")
                                if c >= D:
                                    raise SyntaxError(f"q {c} is out of range (size {D})")
                                ly.q[h, c] = vec.vector(g[2])
                                ly.q_conv[h, c] = _parse_conv(g[3], K)
                                if len(g) == 5:
                                    ly.B[h, c] = kvec.vector(g[4])
                            elif tag == "ov":
                                c, (gr, vr, cv, wr) = unit(g, "ov", D, 4)
                                ly.ov[h, c] = [vec.vector(gr), vec.vector(vr), vec.vector(wr)]
                                ly.v_conv[h, c] = _parse_conv(cv, K)
                            else:
                                raise SyntaxError(f"unexpected {g!r} in bgdn head {h}")
        elif f[0] == "readout":
            for g in f[1:]:
                c, (e,) = unit(g, "out", C, 1)
                reads[c] = vec.vector(e)
        elif f[0] not in ARCHES:
            raise SyntaxError(f"unexpected top-level form ({f[0]} ...)")

    def f32(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else a.astype(np.float32)

    f32_layers = [
        Layer(
            mixer=ly.mixer,
            q=f32(ly.q),
            k=f32(ly.k),
            B=f32(ly.B),
            ov=f32(ly.ov),
            mlp=f32(ly.mlp),
            gamma=f32(ly.gamma),
            q_conv=f32(ly.q_conv),
            k_conv=f32(ly.k_conv),
            v_conv=f32(ly.v_conv),
            a_read=f32(ly.a_read),
            b_read=f32(ly.b_read),
            A_log=f32(ly.A_log),
            dt_bias=f32(ly.dt_bias),
        )
        for ly in layers
    ]
    return Listing(
        arch=arch,
        n=n,
        readout=readout,
        causal=causal,
        pos_embed=pos_embed,
        heads=H,
        head_dim=D,
        mlp_dim=M,
        d=d,
        vocab=vocab,
        out=C,
        embed=f32(embed),
        pos=f32(pos),
        layers=f32_layers,
        reads=f32(reads),
        conv_size=K,
        val_bias=f32(val_bias),
    )


def _vec_str(v: np.ndarray, names: list[str]) -> str:
    nz = np.flatnonzero(v)
    terms = [names[i] if c == 1 else f"(* {num(c)} {names[i]})" for i, c in zip(nz.tolist(), v[nz].tolist())]
    if not terms:
        return "0"
    return terms[0] if len(terms) == 1 else "(+ " + " ".join(terms) + ")"


def _conv_str(w: np.ndarray) -> str:
    return "(conv " + " ".join(num(c) for c in w.tolist()) + ")"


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


def _is_eye_row(row: np.ndarray, c: int) -> bool:
    e = np.zeros_like(row)
    e[c] = 1.0
    return bool(np.array_equal(row, e))


def format_listing(lst: Listing) -> str:
    """etaoin source for a listing: defaults left out, numbers as shortest float32 decimals."""
    slots = lst.slot_names()
    knames = [f"(k {c})" for c in range(lst.head_dim)]
    V = lambda v: _vec_str(v, slots)
    K_ = lambda v: _vec_str(v, knames)
    H, D = lst.heads, lst.head_dim

    flags = f"({lst.arch} (n {lst.n}) (readout {lst.readout})"
    if lst.causal:
        flags += " causal"
    if not lst.pos_embed:
        flags += " nope"
    inp = f"(tok {lst.vocab})" if lst.vocab is not None else "val"
    conv_part = f" (conv {lst.conv_size})" if lst.conv_size else ""
    indent_hdr = " " * (len(lst.arch) + 2)
    lines = [
        flags,
        f"{indent_hdr}(h {H} {D}) (mlp {lst.mlp_dim}){conv_part} {inp} (out {lst.out})",
        f"{indent_hdr}(d {lst.d}))",
        "",
    ]

    rows = []
    if lst.vocab is not None:
        rows += [_form(f"tok {v}", [V(e)], 2) for v, e in enumerate(lst.embed) if e.any()]
    else:
        if lst.embed[0].any():
            rows.append(_form("val", [V(lst.embed[0])], 2))
        if lst.val_bias is not None and lst.val_bias.any():
            rows.append(_form("bias", [V(lst.val_bias)], 2))
    if lst.pos_embed:
        rows += [_form(f"pos {t}", [V(e)], 2) for t, e in enumerate(lst.pos) if e.any()]
    lines += _nest("(embed", rows) + [""]

    for l, ly in enumerate(lst.layers):
        heads = []
        for h in range(H):
            units = []
            if ly.mixer == "btga":
                for c in range(D):
                    if ly.k[h, c].any():
                        units.append(_form(f"k {c}", [V(ly.k[h, c])], 4))
                for c in range(D):
                    row_is_eye = _is_eye_row(ly.B[h, c], c)
                    g_is_one = float(ly.gamma[h, c]) == 1.0
                    if ly.q[h, c].any() or not g_is_one or not row_is_eye:
                        ops = [V(ly.q[h, c])]
                        if not g_is_one or not row_is_eye:
                            ops.append(num(ly.gamma[h, c]))
                        if not row_is_eye:
                            ops.append(K_(ly.B[h, c]))
                        units.append(_form(f"q {c}", ops, 4))
                for c in range(D):
                    if ly.ov[h, c].any():
                        units.append(_form(f"ov {c}", [V(e) for e in ly.ov[h, c]], 4))
            else:  # bgdn
                if ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0:
                    units.append(_form("alpha", [V(ly.a_read[h]), num(ly.A_log[h]), num(ly.dt_bias[h])], 4))
                if ly.b_read[h].any():
                    units.append(_form("beta", [V(ly.b_read[h])], 4))
                for c in range(D):
                    if ly.k[h, c].any() or ly.k_conv[h, c].any():
                        units.append(_form(f"k {c}", [V(ly.k[h, c]), _conv_str(ly.k_conv[h, c])], 4))
                for c in range(D):
                    row_is_eye = _is_eye_row(ly.B[h, c], c)
                    if ly.q[h, c].any() or ly.q_conv[h, c].any() or not row_is_eye:
                        ops = [V(ly.q[h, c]), _conv_str(ly.q_conv[h, c])]
                        if not row_is_eye:
                            ops.append(K_(ly.B[h, c]))
                        units.append(_form(f"q {c}", ops, 4))
                for c in range(D):
                    if ly.ov[h, c].any() or ly.v_conv[h, c].any():
                        units.append(
                            _form(
                                f"ov {c}",
                                [V(ly.ov[h, c, 0]), V(ly.ov[h, c, 1]), _conv_str(ly.v_conv[h, c]), V(ly.ov[h, c, 2])],
                                4,
                            )
                        )
            heads += _nest(f"  (h {h}", units)
        lines += _nest(f"(L {l} {ly.mixer}", heads) + [""]
        if lst.mlp_dim:
            units = [_form(f"mlp {c}", [V(e) for e in ly.mlp[c]], 2)
                     for c in range(lst.mlp_dim) if ly.mlp[c].any()]
            lines += _nest(f"(L {l} mlp", units) + [""]

    rows = [_form(f"out {c}", [V(e)], 2) for c, e in enumerate(lst.reads) if e.any()]
    lines += _nest("(readout", rows)
    return "\n".join(lines) + "\n"


# --- assembler and disassembler ------------------------------------------------------------------

def config(lst: Listing, task: str) -> ModelConfig:
    """The ModelConfig a listing describes, checked against `task`."""
    cfg = ModelConfig(
        task=task,
        seq_len=lst.n,
        arch=lst.arch,
        d_model=lst.d,
        n_layers=lst.n_layers,
        n_heads=lst.heads,
        mlp_dim=lst.mlp_dim,
        gdn_conv_size=lst.conv_size if lst.conv_size else 4,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        readout=lst.readout,
        input_range=lst.vocab,
        eps=EPS,
    )
    if (cfg.input_type == "discrete") != (lst.vocab is not None):
        raise ValueError(f"task {task} has {cfg.input_type} input")
    if cfg.output_size != lst.out:
        raise ValueError(f"task {task} has {cfg.output_size} classes, the listing {lst.out}")
    return cfg


def assemble(lst: Listing, task: str) -> BTGATransformer | HybridTransformer | BGDNTransformer:
    """Build the exact model a listing describes, slot j at coordinate j and folded norm gains = 1."""
    model = build_model(config(lst, task))
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    H, D, d = lst.heads, lst.head_dim, lst.d
    with torch.no_grad():
        if model.embed is not None:
            model.embed.weight.copy_(T(lst.embed))
        else:
            model.val_embed.weight.copy_(T(lst.embed[0])[:, None])
            if model.val_embed.bias is not None:
                bias = lst.val_bias if lst.val_bias is not None else np.zeros(d, dtype=np.float32)
                model.val_embed.bias.copy_(T(bias))
        if model.pos_embed is not None:
            model.pos_embed.weight.copy_(T(lst.pos))
        for ly, blk in zip(lst.layers, model.blocks):
            a = blk.attn
            blk.pre_attn_norm.weight.fill_(1.0)
            a.q_proj.weight.copy_(T(ly.q.reshape(H * D, d)))
            a.k_proj.weight.copy_(T(ly.k.reshape(H * D, d)))
            a.v_proj.weight.copy_(T(ly.ov[:, :, 1].reshape(H * D, d)))
            a.o_proj.weight.copy_(T(ly.ov[:, :, 2].reshape(H * D, d)).T)
            for h in range(H):
                a.qk_bilinear[h].copy_(T(ly.B[h]))
            if ly.mixer == "btga":
                a.q_norm.copy_(T(ly.gamma))
                a.gate_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(H * D, d)))
            else:
                a.g_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(H * D, d)))
                a.q_conv.weight.copy_(T(ly.q_conv.reshape(H * D, 1, lst.conv_size)))
                a.k_conv.weight.copy_(T(ly.k_conv.reshape(H * D, 1, lst.conv_size)))
                a.v_conv.weight.copy_(T(ly.v_conv.reshape(H * D, 1, lst.conv_size)))
                a.a_proj.weight.copy_(T(ly.a_read))
                a.b_proj.weight.copy_(T(ly.b_read))
                a.A_log.copy_(T(ly.A_log))
                a.dt_bias.copy_(T(ly.dt_bias))
                a.output_norm.fill_(1.0)
            if blk.mlp is not None:
                blk.pre_mlp_norm.weight.fill_(1.0)
                blk.mlp.gate_proj.weight.copy_(T(ly.mlp[:, 0]))
                blk.mlp.up_proj.weight.copy_(T(ly.mlp[:, 1]))
                blk.mlp.down_proj.weight.copy_(T(ly.mlp[:, 2]).T)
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


def disassemble(
    model: BTGATransformer | HybridTransformer | BGDNTransformer,
    Q: np.ndarray | None = None,
    *,
    x: torch.Tensor | None = None,
) -> Listing:
    """Disassemble a bTGA, Hybrid, or bGDN model into a Listing.

    By default uses the canonical frame (`frame.canonical_frame`, measured on x or `frame.inputs`);
    Q (orthonormal d × d) writes in that frame instead, and Q = I uses the model's own coordinates.
    """
    if Q is not None:
        return _listing(model, np.asarray(Q, dtype=np.float64))
    from .frame import canonical_frame, inputs

    own = _listing(model, np.eye(model.cfg.d_model))
    return _listing(model, canonical_frame(own, inputs(model.cfg) if x is None else x))


def _listing(model, Q: np.ndarray) -> Listing:
    cfg = model.cfg
    if cfg.arch not in ARCHES:
        raise ValueError(f"etaoin covers {ARCHES} only, not {cfg.arch!r}")
    if cfg.n_kv_heads != cfg.n_heads:
        raise ValueError("etaoin does not yet support grouped-query heads (n_kv_heads < n_heads)")
    if cfg.eps != EPS:
        raise ValueError(f"etaoin assumes eps = {EPS}, the model has {cfg.eps}")
    d, H, D, M = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.mlp_dim
    if Q.shape != (d, d) or not np.allclose(Q.T @ Q, np.eye(d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    def W(t) -> np.ndarray:
        return t.detach().cpu().double().numpy()

    def rot(rows: np.ndarray) -> np.ndarray:
        return _rotate(rows, Q)

    f32 = lambda a: a.astype(np.float32)
    embed = W(model.embed.weight) if model.embed is not None else W(model.val_embed.weight).T
    val_bias = None
    if model.embed is None and model.val_embed.bias is not None:
        val_bias = f32(rot(W(model.val_embed.bias)[None, :])[0])
    pos = W(model.pos_embed.weight) if model.pos_embed is not None else np.zeros((cfg.seq_len, d))
    has_bgdn = cfg.arch in ("hybrid", "bgdn")
    K = cfg.gdn_conv_size if has_bgdn else 0

    layers: list[Layer] = []
    for blk in model.blocks:
        a, g = blk.attn, W(blk.pre_attn_norm.weight)
        q_w = rot(W(a.q_proj.weight) * g).reshape(H, D, d)
        k_w = rot(W(a.k_proj.weight) * g).reshape(H, D, d)
        B_w = np.stack([W(p) for p in a.qk_bilinear], axis=0)
        ov = np.zeros((H, D, 3, d))
        if blk.mixer == "btga":
            ov[:, :, 0] = rot(W(a.gate_proj.weight) * g).reshape(H, D, d)
            ov[:, :, 1] = rot(W(a.v_proj.weight) * g).reshape(H, D, d)
            ov[:, :, 2] = rot(W(a.o_proj.weight).T).reshape(H, D, d)
        else:
            ov[:, :, 0] = rot(W(a.g_proj.weight) * g).reshape(H, D, d)
            ov[:, :, 1] = rot(W(a.v_proj.weight) * g).reshape(H, D, d)
            # Fold bGDN's per-channel output_norm [D] directly into OV writes.
            o_rows = W(a.o_proj.weight).T.reshape(H, D, d) * W(a.output_norm)[None, :, None]
            ov[:, :, 2] = rot(o_rows.reshape(H * D, d)).reshape(H, D, d)

        mlp = np.zeros((M, 3, d))
        if blk.mlp is not None:
            gm = W(blk.pre_mlp_norm.weight)
            mlp[:, 0] = rot(W(blk.mlp.gate_proj.weight) * gm)
            mlp[:, 1] = rot(W(blk.mlp.up_proj.weight) * gm)
            mlp[:, 2] = rot(W(blk.mlp.down_proj.weight).T)

        if blk.mixer == "btga":
            layers.append(
                Layer(
                    mixer="btga",
                    q=f32(q_w),
                    k=f32(k_w),
                    B=f32(B_w),
                    ov=f32(ov),
                    mlp=f32(mlp),
                    gamma=f32(W(a.q_norm)),
                )
            )
        else:
            layers.append(
                Layer(
                    mixer="bgdn",
                    q=f32(q_w),
                    k=f32(k_w),
                    B=f32(B_w),
                    ov=f32(ov),
                    mlp=f32(mlp),
                    q_conv=f32(W(a.q_conv.weight).reshape(H, D, K)),
                    k_conv=f32(W(a.k_conv.weight).reshape(H, D, K)),
                    v_conv=f32(W(a.v_conv.weight).reshape(H, D, K)),
                    a_read=f32(rot(W(a.a_proj.weight) * g)),
                    b_read=f32(rot(W(a.b_proj.weight) * g)),
                    A_log=f32(W(a.A_log)),
                    dt_bias=f32(W(a.dt_bias)),
                )
            )

    reads = rot(W(model.unembed.weight) * W(model.final_norm.weight))
    return Listing(
        arch=cfg.arch,
        n=cfg.seq_len,
        readout=cfg.readout,
        causal=cfg.causal,
        pos_embed=model.pos_embed is not None,
        heads=H,
        head_dim=D,
        mlp_dim=M,
        d=d,
        vocab=cfg.input_range if model.embed is not None else None,
        out=cfg.output_size,
        embed=f32(rot(embed)),
        pos=f32(rot(pos)),
        layers=layers,
        reads=f32(reads),
        conv_size=K,
        val_bias=val_bias,
    )


# --- interpreter ---------------------------------------------------------------------------------

@cache
def _layer_names(
    l: int, mixer: MixerType, H: int, D: int, M: int
) -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    """Unit names for layer l: (k_names, q_names, alpha_names, beta_names, ov_names, mlp_names)."""
    k_names = [f"L{l} K {h}.{c}" for h in range(H) for c in range(D)]
    q_names = [f"L{l} Q {h}.{c}" for h in range(H) for c in range(D)]
    a_names = [f"L{l} ALPHA {h}" for h in range(H)] if mixer == "bgdn" else []
    b_names = [f"L{l} BETA {h}" for h in range(H)] if mixer == "bgdn" else []
    ov_names = [f"L{l} OV {h}.{c}" for h in range(H) for c in range(D)]
    mlp_names = [f"L{l} MLP {c}" for c in range(M)]
    return k_names, q_names, a_names, b_names, ov_names, mlp_names


def unit_names(lst: Listing) -> list[str]:
    """Every privileged unit in layer order: K, ALPHA/BETA (bGDN), Q, OV, MLP."""
    out: list[str] = []
    for l, ly in enumerate(lst.layers):
        k_n, q_n, a_n, b_n, ov_n, m_n = _layer_names(l, ly.mixer, lst.heads, lst.head_dim, lst.mlp_dim)
        out.extend(k_n)
        out.extend(a_n)
        out.extend(b_n)
        out.extend(q_n)
        out.extend(ov_n)
        out.extend(m_n)
    return out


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
    """A mapping whose values are made on first use."""

    def __init__(self) -> None:
        self._make: dict = {}
        self._made: dict = {}

    def put(self, key, value) -> None:
        self._make[key] = None
        self._made[key] = value

    def defer(self, key, make, *args) -> None:
        self._make[key] = (make, args)

    def take(self, other: Lazy, keys) -> None:
        for key in keys:
            self._make[key] = other._make[key]
            if key in other._made:
                self._made[key] = other._made[key]

    def __getitem__(self, key):
        if key not in self._made:
            make, args = self._make[key]
            self._made[key] = make(*args)
        return self._made[key]

    def peek(self, key):
        """Return value for `key` without populating `_made` when not already cached."""
        if key in self._made:
            return self._made[key]
        make, args = self._make[key]
        return make(*args)

    def __contains__(self, key) -> bool:
        return key in self._make

    def __iter__(self):
        return iter(self._make)

    def __len__(self) -> int:
        return len(self._make)


@dataclass
class Run:
    """An interpreted run. With (readout last) the last layer's query/OV/MLP run at the last
    position only, as in the model."""

    logits: torch.Tensor | None = None
    units: Lazy = field(default_factory=Lazy)
    writes: Lazy = field(default_factory=Lazy)
    layers: list[dict] = field(default_factory=list)
    resid: dict[str, torch.Tensor] = field(default_factory=dict)
    setup: tuple = ()


def _same(a, b) -> bool:
    if a is b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b if isinstance(a, (int, float, str, bool)) and type(a) is type(b) else False


def _resume(
    lst: Listing,
    x: torch.Tensor,
    dtype,
    device,
    ablate: dict,
    patch: dict,
    block: dict,
    patch_B: dict,
    patch_route: dict,
    base: Run,
) -> int:
    """The first site whose interventions differ from base's run."""
    blst, bx, bdtype, bdev, bablate, bpatch, bblock, bpatch_B, bpatch_route = base.setup
    if blst is not lst or bx is not x or bdtype != dtype or bdev != device:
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
    for new, old in ((patch_B, bpatch_B), (patch_route, bpatch_route)):
        for key in new.keys() | old.keys():
            if not _same(new.get(key), old.get(key)):
                first = min(first, order[f"L{key[0]} attn"])
    return first


def _head_ch(t: torch.Tensor, h: int, c: int) -> torch.Tensor:
    return t[:, :, h, c]


def _head_scalar(t: torch.Tensor, h: int) -> torch.Tensor:
    return t[:, :, h]


def _column(t: torch.Tensor, u: int) -> torch.Tensor:
    return t[..., u]


def _write(act: torch.Tensor, W: torch.Tensor, u: int) -> torch.Tensor:
    return act[..., u, None] * W[u]


def _causal_depthwise_conv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact causal depthwise conv1d on x [B, T, C] with weights w [C, K] (oldest tap to lag 0)."""
    T = x.shape[1]
    K = w.shape[1]
    if K == 1:
        return x * w[:, 0]
    if x.device.type in ("mps", "cuda"):
        return F.conv1d(
            x.transpose(1, 2), w.unsqueeze(1), padding=K - 1, groups=x.shape[-1]
        )[:, :, :T].transpose(1, 2)
    if not x.requires_grad:
        out = x * w[:, K - 1]
        for lag in range(1, K):
            wl = w[:, K - 1 - lag]
            if lag < T and bool(wl.any()):
                out[:, lag:] += x[:, : T - lag] * wl
        return out
    xp = F.pad(x, (0, 0, K - 1, 0))
    out = xp[:, K - 1 :] * w[:, K - 1]
    for lag in range(1, K):
        wl = w[:, K - 1 - lag]
        if bool(wl.any()):
            out = out + xp[:, K - 1 - lag : T + K - 1 - lag] * wl
    return out


_GDN_TRIL_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
_CAUSAL_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_GDN_WY_CHUNK = 64


def _gdn_tril_mask(C: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (C, device, dtype)
    m = _GDN_TRIL_CACHE.get(key)
    if m is None:
        m = torch.tril(torch.ones(C, C, device=device, dtype=dtype))
        _GDN_TRIL_CACHE[key] = m
    return m


def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
    key = (T, device)
    m = _CAUSAL_MASK_CACHE.get(key)
    if m is None:
        m = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), 1)
        _CAUSAL_MASK_CACHE[key] = m
    return m


def _gdn_recurrence_exact(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Exact sequential delta-rule recurrence in the active dtype (float64 by default).

    q_h:     [B, H, Tq, D] (already routed by B_h and scaled by 1/sqrt(D))
    k_h:     [B, H, T, D]
    v_h:     [B, H, T, D]
    alpha_h: [B, H, T]
    beta_h:  [B, H, T]
    Returns: [B, Tq, H, D]
    """
    B, H, T, D = k_h.shape
    BH = B * H
    ks = k_h.reshape(BH, T, D).unbind(1)
    bks = (beta_h.unsqueeze(-1) * k_h).reshape(BH, T, D).unbind(1)
    vs = v_h.reshape(BH, T, D).unbind(1)
    alphas = alpha_h.reshape(BH, T, 1, 1).unbind(1)

    state = k_h.new_zeros(BH, D, D)
    if last_only:
        for t in range(T):
            state = state * alphas[t]
            res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
            state = state + torch.bmm(bks[t].unsqueeze(2), res)
        q_last = q_h[:, :, -1:].reshape(BH, 1, D)
        return torch.bmm(q_last, state).view(B, H, 1, D).transpose(1, 2)

    qs = q_h.reshape(BH, T, D).unbind(1)
    outputs = []
    for t in range(T):
        state = state * alphas[t]
        res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
        state = state + torch.bmm(bks[t].unsqueeze(2), res)
        outputs.append(torch.bmm(qs[t].unsqueeze(1), state).squeeze(1))
    return torch.stack(outputs, dim=1).view(B, H, T, D).transpose(1, 2)


def _gdn_recurrence_wy(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Exact parallel chunked WY delta-rule recurrence (differentiable, GPU & CPU fast path)."""
    _B, _H, T, _D = k_h.shape
    state: torch.Tensor | None = None
    chunks_out: list[torch.Tensor] = []

    for start in range(0, T, _GDN_WY_CHUNK):
        end = min(start + _GDN_WY_CHUNK, T)
        C = end - start
        is_last = end == T
        tril = _gdn_tril_mask(C, k_h.device, k_h.dtype)

        kc = k_h[:, :, start:end]
        vc = v_h[:, :, start:end]
        gc = decay_h[:, :, start:end]
        bc = beta_h[:, :, start:end]

        G = gc.cumsum(dim=-1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        decay_causal = (diff * tril).exp() * tril

        kk = torch.matmul(kc, kc.transpose(-2, -1))
        M = (bc.unsqueeze(-1) * decay_causal) * kk
        if state is None:
            rhs = bc.unsqueeze(-1) * vc
        else:
            e_c = G.exp().unsqueeze(-1)
            rhs = bc.unsqueeze(-1) * (vc - torch.matmul(e_c * kc, state))

        U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

        if not last_only or is_last:
            if last_only:
                qc_last = q_h[:, :, -1:]
                a_last = decay_causal[:, :, -1:, :] * torch.matmul(qc_last, kc.transpose(-2, -1))
                oc = torch.matmul(a_last, U)
                if state is not None:
                    e_last = G[:, :, -1:].exp().unsqueeze(-1)
                    oc = oc + torch.matmul(e_last * qc_last, state)
                chunks_out.append(oc)
            else:
                qc = q_h[:, :, start:end]
                a = decay_causal * torch.matmul(qc, kc.transpose(-2, -1))
                oc = torch.matmul(a, U)
                if state is not None:
                    e_c = G.exp().unsqueeze(-1)
                    oc = oc + torch.matmul(e_c * qc, state)
                chunks_out.append(oc)

        if not is_last:
            G_end = G[:, :, -1:]
            end_decay = (G_end - G).exp().unsqueeze(-1)
            new_state = torch.matmul((end_decay * kc).transpose(-2, -1), U)
            state = new_state if state is None else state * G_end.exp().unsqueeze(-1) + new_state

    return torch.cat(chunks_out, dim=2).transpose(1, 2)


def _gdn_recurrence(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    decay_h: torch.Tensor | None = None,
    last_only: bool = False,
) -> torch.Tensor:
    """Dispatch exact bGDN recurrence: WY on GPU or larger CPU heads, sequential fallback otherwise."""
    if decay_h is not None and (q_h.device.type != "cpu" or k_h.shape[-1] > 8 or k_h.shape[2] >= 16):
        return _gdn_recurrence_wy(q_h, k_h, v_h, decay_h, beta_h, last_only=last_only)
    return _gdn_recurrence_exact(q_h, k_h, v_h, alpha_h, beta_h, last_only=last_only)


# --- prepared device-resident listing cache ------------------------------------------------------

@dataclass
class PreparedLayer:
    """Pre-uploaded `(device, dtype)` weights and structural liveness masks for one layer."""

    mixer: MixerType
    mixer_alive: bool
    live_heads: tuple[int, ...]
    # Full-shape tensors (used by full interpret / interventions)
    B: torch.Tensor
    W_qg: torch.Tensor | None = None     # btga: [2*HD, d]
    W_kv: torch.Tensor | None = None     # btga: [2*HD, d]
    gamma: torch.Tensor | None = None    # btga: [H, D]
    W_all: torch.Tensor | None = None    # bgdn: [3*HD + 2*H, d]
    W_g: torch.Tensor | None = None      # bgdn: [HD, d]
    q_conv: torch.Tensor | None = None   # bgdn: [HD, K]
    k_conv: torch.Tensor | None = None   # bgdn: [HD, K]
    v_conv: torch.Tensor | None = None   # bgdn: [HD, K]
    qkv_conv: torch.Tensor | None = None  # bgdn: [3*HD, K] fused
    exp_A_log: torch.Tensor | None = None  # bgdn: [1, 1, H]
    dt_bias: torch.Tensor | None = None    # bgdn: [1, 1, H]
    Wo: torch.Tensor | None = None       # [HD, d]
    # Compacted live-only tensors (used by logits_only fast path)
    all_uniform: bool = False            # btga: all live heads have zero Q or zero K
    live_k_cols: tuple[int, ...] = ()
    live_q_cols: tuple[int, ...] = ()
    live_ov_cols: tuple[int, ...] = ()
    B_sub: torch.Tensor | None = None    # btga: [Hl, Ql, Kl] or bgdn: [Hl, D, D]
    gamma_sub: torch.Tensor | None = None  # btga: [Hl, Ql]
    W_q_sub: torch.Tensor | None = None  # btga: [Hl*Ql, d]
    W_k_sub: torch.Tensor | None = None  # btga: [Hl*Kl, d]
    W_g_sub: torch.Tensor | None = None  # btga: [Hl*Ol, d] or bgdn: [Hl*D, d]
    W_v_sub: torch.Tensor | None = None  # btga: [Hl*Ol, d]
    Wo_sub: torch.Tensor | None = None   # btga: [Hl*Ol, d] or bgdn: [Hl*D, d]
    W_all_sub: torch.Tensor | None = None  # bgdn: [3*Hl*D + 2*Hl, d]
    q_conv_sub: torch.Tensor | None = None
    k_conv_sub: torch.Tensor | None = None
    v_conv_sub: torch.Tensor | None = None
    qkv_conv_sub: torch.Tensor | None = None
    exp_A_sub: torch.Tensor | None = None
    dt_bias_sub: torch.Tensor | None = None
    # MLP
    mlp_alive: bool = False
    live_mlp: tuple[int, ...] = ()
    W_mlp_gu: torch.Tensor | None = None     # [2*M, d]
    W_mlp_d: torch.Tensor | None = None      # [M, d]
    W_mlp_gu_sub: torch.Tensor | None = None  # [2*Ml, d]
    W_mlp_d_sub: torch.Tensor | None = None   # [Ml, d]


@dataclass
class PreparedListing:
    """Pre-uploaded `(device, dtype)` weights for a Listing, avoiding repeated host->device copies."""

    device: torch.device
    dtype: torch.dtype
    embed: torch.Tensor
    val_bias: torch.Tensor | None
    pos: torch.Tensor | None
    reads: torch.Tensor
    layers: list[PreparedLayer]

    def with_layer(self, l: int, ly: Layer, lst: Listing) -> PreparedListing:
        """Return a shallow copy with only layer `l` re-prepared."""
        new_layers = list(self.layers)
        new_layers[l] = prepare_layer(ly, lst.d, lst.conv_size, self.device, self.dtype)
        return PreparedListing(
            device=self.device,
            dtype=self.dtype,
            embed=self.embed,
            val_bias=self.val_bias,
            pos=self.pos,
            reads=self.reads,
            layers=new_layers,
        )


def _to_tensor(a: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)


def prepare_layer(ly: Layer, d: int, conv_size: int, device: torch.device, dtype: torch.dtype) -> PreparedLayer:
    H, D = ly.q.shape[:2]
    M = ly.mlp.shape[0]
    HD = H * D
    T_ = lambda a: _to_tensor(a, device, dtype)

    live_heads = tuple(h for h in range(H) if ly.ov[h, :, 2].any())
    mixer_alive = len(live_heads) > 0
    B_t = T_(ly.B)

    pl = PreparedLayer(mixer=ly.mixer, mixer_alive=mixer_alive, live_heads=live_heads, B=B_t)
    if mixer_alive:
        lh = list(live_heads)
        Hl = len(lh)
        pl.Wo = T_(ly.ov[:, :, 2].reshape(HD, d))
        if ly.mixer == "btga":
            pl.W_qg = T_(np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0))
            pl.W_kv = T_(np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0))
            pl.gamma = T_(ly.gamma)

            live_ov = tuple(c for c in range(D) if ly.ov[lh, c, 2].any())
            pl.live_ov_cols = live_ov
            all_uniform = all((not ly.q[h].any()) or (not ly.k[h].any()) for h in lh)
            pl.all_uniform = all_uniform

            ov_l = ly.ov[lh][:, list(live_ov)]  # [Hl, Ol, 3, d]
            Ol = len(live_ov)
            pl.W_g_sub = T_(ov_l[:, :, 0].reshape(Hl * Ol, d))
            pl.W_v_sub = T_(ov_l[:, :, 1].reshape(Hl * Ol, d))
            pl.Wo_sub = T_(ov_l[:, :, 2].reshape(Hl * Ol, d))
            if not all_uniform:
                live_q = tuple(c for c in range(D) if ly.q[lh, c].any())
                live_k = tuple(c for c in range(D) if ly.k[lh, c].any())
                pl.live_q_cols = live_q
                pl.live_k_cols = live_k
                if live_q and live_k:
                    Ql, Kl = len(live_q), len(live_k)
                    pl.W_q_sub = T_(ly.q[lh][:, list(live_q)].reshape(Hl * Ql, d))
                    pl.W_k_sub = T_(ly.k[lh][:, list(live_k)].reshape(Hl * Kl, d))
                    pl.gamma_sub = T_(ly.gamma[lh][:, list(live_q)])
                    pl.B_sub = T_(ly.B[lh][:, list(live_q)][:, :, list(live_k)])
                else:
                    pl.all_uniform = True
        else:  # bgdn
            pl.W_all = T_(
                np.concatenate(
                    [
                        ly.q.reshape(HD, d),
                        ly.k.reshape(HD, d),
                        ly.ov[:, :, 1].reshape(HD, d),
                        ly.a_read,
                        ly.b_read,
                    ],
                    axis=0,
                )
            )
            pl.W_g = T_(ly.ov[:, :, 0].reshape(HD, d))
            pl.q_conv = T_(ly.q_conv.reshape(HD, conv_size))
            pl.k_conv = T_(ly.k_conv.reshape(HD, conv_size))
            pl.v_conv = T_(ly.v_conv.reshape(HD, conv_size))
            pl.qkv_conv = torch.cat((pl.q_conv, pl.k_conv, pl.v_conv), dim=0)
            pl.exp_A_log = torch.exp(T_(ly.A_log))[None, None, :]
            pl.dt_bias = T_(ly.dt_bias)[None, None, :]

            if Hl < H:
                HlD = Hl * D
                pl.W_all_sub = T_(
                    np.concatenate(
                        [
                            ly.q[lh].reshape(HlD, d),
                            ly.k[lh].reshape(HlD, d),
                            ly.ov[lh, :, 1].reshape(HlD, d),
                            ly.a_read[lh],
                            ly.b_read[lh],
                        ],
                        axis=0,
                    )
                )
                pl.W_g_sub = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                pl.Wo_sub = T_(ly.ov[lh, :, 2].reshape(HlD, d))
                pl.B_sub = T_(ly.B[lh])
                pl.q_conv_sub = T_(ly.q_conv[lh].reshape(HlD, conv_size))
                pl.k_conv_sub = T_(ly.k_conv[lh].reshape(HlD, conv_size))
                pl.v_conv_sub = T_(ly.v_conv[lh].reshape(HlD, conv_size))
                pl.qkv_conv_sub = torch.cat((pl.q_conv_sub, pl.k_conv_sub, pl.v_conv_sub), dim=0)
                pl.exp_A_sub = torch.exp(T_(ly.A_log[lh]))[None, None, :]
                pl.dt_bias_sub = T_(ly.dt_bias[lh])[None, None, :]
            else:
                pl.W_all_sub = pl.W_all
                pl.W_g_sub = pl.W_g
                pl.Wo_sub = pl.Wo
                pl.B_sub = pl.B
                pl.q_conv_sub = pl.q_conv
                pl.k_conv_sub = pl.k_conv
                pl.v_conv_sub = pl.v_conv
                pl.qkv_conv_sub = pl.qkv_conv
                pl.exp_A_sub = pl.exp_A_log
                pl.dt_bias_sub = pl.dt_bias

    if M > 0:
        live_mlp = tuple(u for u in range(M) if ly.mlp[u, 2].any())
        pl.live_mlp = live_mlp
        pl.mlp_alive = len(live_mlp) > 0
        if pl.mlp_alive:
            pl.W_mlp_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
            pl.W_mlp_d = T_(ly.mlp[:, 2])
            if len(live_mlp) < M:
                lm = list(live_mlp)
                pl.W_mlp_gu_sub = T_(ly.mlp[lm, :2].transpose(1, 0, 2).reshape(2 * len(lm), d))
                pl.W_mlp_d_sub = T_(ly.mlp[lm, 2])
            else:
                pl.W_mlp_gu_sub = pl.W_mlp_gu
                pl.W_mlp_d_sub = pl.W_mlp_d
    return pl


def prepare_listing(
    lst: Listing,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> PreparedListing:
    """Pre-upload all listing arrays to `(device, dtype)` once for fast repeated `interpret` calls."""
    dev = torch.device(device)
    if dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    T_ = lambda a: _to_tensor(a, dev, dtype)
    return PreparedListing(
        device=dev,
        dtype=dtype,
        embed=T_(lst.embed),
        val_bias=None if lst.val_bias is None else T_(lst.val_bias),
        pos=T_(lst.pos) if lst.pos_embed else None,
        reads=T_(lst.reads),
        layers=[prepare_layer(ly, lst.d, lst.conv_size, dev, dtype) for ly in lst.layers],
    )


@torch.no_grad()
def interpret(
    lst: Listing,
    x: torch.Tensor,
    *,
    ablate: dict | None = None,
    patch: dict | None = None,
    block: dict | None = None,
    patch_B: dict | None = None,
    patch_route: dict | None = None,
    base: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    logits_only: bool = False,
    start_site: str | None = None,
    prepared: PreparedListing | None = None,
    r_init: torch.Tensor | None = None,
) -> Run:
    """Run a listing on inputs x [B, n], unit by unit.

    units:
      - `L{l} K {h}.{c}`:     [B, T]  key activation (post-SiLU, post-RMSNorm/L2Norm)
      - `L{l} Q {h}.{c}`:     [B, Tq] query activation (post-SiLU, post-norm, post-γ for bTGA; pre-B_h)
      - `L{l} ALPHA {h}`:     [B, T]  bGDN decay α ∈ (0, 1)
      - `L{l} BETA {h}`:      [B, T]  bGDN write rate β ∈ (0, 2)
      - `L{l} OV {h}.{c}`:    [B, Tq] post-gate OV unit activation
      - `L{l} MLP {c}`:       [B, Tq] SwiGLU MLP activation
    writes:
      - source writes: `"token"` (or `"x"`), optional `"bias"`, optional `"pos"` ([B, T, d])
      - unit writes:   every OV and MLP unit ([B, Tq, d])
    Interventions:
      - `ablate={unit: value}`: replace that unit's activation (broadcast over batch).
      - `patch={(unit, side): {writer: write}}`: patch residual writers seen by one read side
        (`k`, `q`, `a`, `b`, `gate`, `v`, `up`, or `("output", "read")`).
      - `block={layer: bool [T, T]}`: mask chosen (query, key) attention pairs on bTGA layers.
      - `patch_B={(l, h, i, j): value}`: override entry `B_h[i, j]` of layer `l`, head `h`.
      - `patch_route={(l, h, c): tensor [B, Tq]}`: override pre-gate routed value `o` for one OV unit.
      - `base=prev_run`: reuse all sites before the first site whose interventions differ (or
        `start_site` when explicitly provided for suffix evaluation after editing a layer).
      - `logits_only=True`: fast path skipping Lazy unit/write deferral and dead sublayers/heads.
      - `prepared`: optional `PreparedListing` with tensors already resident on `(device, dtype)`.
    """
    ablate = ablate or {}
    patch = patch or {}
    block = block or {}
    patch_B = patch_B or {}
    patch_route = patch_route or {}

    if prepared is not None:
        dev = prepared.device
        dtype = prepared.dtype
    else:
        dev = x.device if device is None else torch.device(device)
        if dtype is None:
            dtype = torch.float32 if dev.type == "mps" else torch.float64
        elif dev.type == "mps" and dtype == torch.float64:
            dtype = torch.float32

    if x.device != dev:
        x = x.to(dev)

    T_ = lambda a: _to_tensor(a, dev, dtype)
    B, T = x.shape
    H, D, d, M, L = lst.heads, lst.head_dim, lst.d, lst.mlp_dim, lst.n_layers
    HD, last = H * D, lst.readout == "last"
    order = _site_order(L, M)
    if r_init is not None:
        if start_site is None:
            raise ValueError("r_init requires start_site")
        start = order[start_site]
    elif base is None:
        start = 0
    elif start_site is not None:
        start = order[start_site]
    else:
        start = _resume(lst, x, dtype, dev, ablate, patch, block, patch_B, patch_route, base)

    run = Run(setup=(lst, x, dtype, dev, ablate, patch, block, patch_B, patch_route))

    inp = "token" if lst.vocab is not None else "x"
    src_keys = [inp]
    if lst.val_bias is not None:
        src_keys.append("bias")
    if lst.pos_embed:
        src_keys.append("pos")

    if r_init is not None:
        r = r_init if (r_init.device == dev and r_init.dtype == dtype) else r_init.to(device=dev, dtype=dtype)
        if not logits_only and base is not None:
            run.writes.take(base.writes, src_keys)
    elif start:
        if not logits_only:
            run.writes.take(base.writes, src_keys)
        r = base.resid[list(order)[start]]
        if r.device != dev or r.dtype != dtype:
            r = r.to(device=dev, dtype=dtype)
    else:
        emb_t = prepared.embed if prepared is not None else T_(lst.embed)
        w_inp = emb_t[x] if lst.vocab is not None else x.to(dtype)[..., None] * emb_t[0]
        if not logits_only:
            run.writes.put(inp, w_inp)
        r = w_inp
        if lst.val_bias is not None:
            vb_t = prepared.val_bias if prepared is not None else T_(lst.val_bias)
            w_bias = vb_t.expand(B, T, d)
            if not logits_only:
                run.writes.put("bias", w_bias)
            r = r + w_bias
        if lst.pos_embed:
            pos_t = prepared.pos if prepared is not None else T_(lst.pos)
            w_pos = pos_t[:T].expand(B, T, d)
            if not logits_only:
                run.writes.put("pos", w_pos)
            r = r + w_pos

    def norm(r_: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(r_, (r_.shape[-1],), None, EPS)

    def _at(w, at: slice) -> torch.Tensor:
        wt = w if isinstance(w, torch.Tensor) else torch.as_tensor(w, dtype=dtype, device=dev)
        if wt.device != dev or wt.dtype != dtype:
            wt = wt.to(device=dev, dtype=dtype)
        return wt[..., at, :] if wt.dim() > 1 else wt

    def _get_write(s: str, at: slice) -> torch.Tensor:
        src = base.writes if (logits_only and base is not None and s in base.writes) else run.writes
        return src.peek(s)[:, at] if logits_only else src[s][:, at]

    def reads(
        r_: torch.Tensor,
        nr: torch.Tensor,
        W: torch.Tensor,
        sides: list[tuple[list[str], str]],
        at: slice,
    ) -> torch.Tensor:
        out = nr[:, at] @ W.T
        if patch:
            col = 0
            for names, side in sides:
                for u, name in enumerate(names):
                    swap = patch.get((name, side))
                    if swap:
                        rp = r_[:, at] - sum(_get_write(s, at) - _at(w, at) for s, w in swap.items())
                        out[..., col + u] = norm(rp) @ W[col + u]
                col += len(names)
        return out

    def ablated(name: str, shape: tuple) -> torch.Tensor:
        v = ablate[name]
        vt = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=dtype, device=dev)
        if vt.device != dev or vt.dtype != dtype:
            vt = vt.to(device=dev, dtype=dtype)
        return vt.expand(shape).clone()

    causal_mask = _causal_mask(T, dev) if lst.causal else None
    every = slice(None)
    iv_attn_layers: set[int] = set()
    iv_mlp_layers: set[int] = set()
    if ablate or patch or block or patch_B or patch_route:
        for name in ablate:
            s = _site(name)
            if s != "output":
                li = int(s.split()[0][1:])
                (iv_mlp_layers if s.endswith("mlp") else iv_attn_layers).add(li)
        for key in patch:
            s = _site(key[0])
            if s != "output":
                li = int(s.split()[0][1:])
                (iv_mlp_layers if s.endswith("mlp") else iv_attn_layers).add(li)
        iv_attn_layers.update(block.keys())
        for key in patch_B:
            iv_attn_layers.add(key[0])
        for key in patch_route:
            iv_attn_layers.add(key[0])

    for l, ly in enumerate(lst.layers):
        pl = prepared.layers[l] if prepared is not None else None
        k_names, q_names, a_names, b_names, ov_names, mlp_names = _layer_names(l, ly.mixer, H, D, M)
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        if order[f"L{l} attn"] < start:
            if not logits_only:
                run.resid[f"L{l} attn"] = base.resid[f"L{l} attn"]
                run.units.take(base.units, k_names + a_names + b_names + q_names + ov_names)
                run.writes.take(base.writes, ov_names)
                run.layers.append({k: v for k, v in base.layers[l].items() if not k.startswith("mlp")})
        else:
            if not logits_only:
                run.resid[f"L{l} attn"] = r
            mixer_alive = pl.mixer_alive if pl is not None else bool(ly.ov[:, :, 2].any())

            if logits_only and not mixer_alive:
                r = r[:, at]
            elif logits_only and l not in iv_attn_layers:
                # Compact active-only fast path (zero dead heads, zero dead OV/Q/K channels, uniform fast path)
                pl_eff = pl if pl is not None else prepare_layer(ly, d, lst.conv_size, dev, dtype)
                nr = norm(r)
                Hl = len(pl_eff.live_heads)
                if ly.mixer == "btga":
                    Ol = len(pl_eff.live_ov_cols)
                    g_pre = nr[:, at] @ pl_eff.W_g_sub.T
                    v = (nr @ pl_eff.W_v_sub.T).reshape(B, T, Hl, Ol)
                    if pl_eff.all_uniform:
                        if not lst.causal or is_last_only:
                            o = v.mean(dim=1, keepdim=True).expand(B, Tq, Hl, Ol)
                        else:
                            denom = torch.arange(1, T + 1, device=dev, dtype=dtype).view(1, T, 1, 1)
                            o = v.cumsum(dim=1) / denom
                    else:
                        Ql, Kl = len(pl_eff.live_q_cols), len(pl_eff.live_k_cols)
                        q_act = F.silu((nr[:, at] @ pl_eff.W_q_sub.T).reshape(B, Tq, Hl, Ql))
                        # Exact full-D RMSNorm: zeroed channels contribute 0 to sum of squares
                        if Ql == D:
                            q = F.rms_norm(q_act, (D,), None, EPS) * pl_eff.gamma_sub
                        else:
                            q = q_act * torch.rsqrt(q_act.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS) * pl_eff.gamma_sub
                        k_act = F.silu((nr @ pl_eff.W_k_sub.T).reshape(B, T, Hl, Kl))
                        if Kl == D:
                            k = F.rms_norm(k_act, (D,), None, EPS)
                        else:
                            k = k_act * torch.rsqrt(k_act.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)
                        q_h = torch.matmul(q.transpose(1, 2), pl_eff.B_sub)
                        scores = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                        if lst.causal:
                            scores = scores.masked_fill(causal_mask[at], float("-inf"))
                        A = scores.softmax(-1)
                        o = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2)
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, Hl * Ol)
                    r = r[:, at] + act @ pl_eff.Wo_sub
                else:  # bgdn
                    HlD = Hl * D
                    all_lin = nr @ pl_eff.W_all_sub.T
                    qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    g_pre = nr[:, at] @ pl_eff.W_g_sub.T
                    qkv_pre = _causal_depthwise_conv(qkv_lin, pl_eff.qkv_conv_sub)
                    q_act, k_act, v_act = F.silu(qkv_pre).split(HlD, dim=-1)
                    q_act = q_act.reshape(B, T, Hl, D)
                    k_act = k_act.reshape(B, T, Hl, D)
                    v_act = v_act.reshape(B, T, Hl, D)
                    q_full = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)
                    k = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)
                    q = q_full[:, at]
                    decay = -pl_eff.exp_A_sub * F.softplus(raw_a + pl_eff.dt_bias_sub)
                    alpha = decay.exp()
                    beta = 2.0 * torch.sigmoid(raw_b)
                    q_h = torch.matmul(q.transpose(1, 2), pl_eff.B_sub) * (D**-0.5)
                    out_raw = _gdn_recurrence(
                        q_h,
                        k.transpose(1, 2),
                        v_act.transpose(1, 2),
                        alpha.transpose(1, 2),
                        beta.transpose(1, 2),
                        decay_h=decay.transpose(1, 2),
                        last_only=is_last_only,
                    )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HlD)
                    r = r[:, at] + act @ pl_eff.Wo_sub
            else:
                nr = norm(r)
                B_mat = pl.B.clone() if (pl is not None and patch_B) else (pl.B if pl is not None else T_(ly.B))
                if patch_B:
                    if pl is None:
                        B_mat = B_mat.clone()
                    for (pl_i, ph, pi, pj), val in patch_B.items():
                        if pl_i == l:
                            B_mat[ph, pi, pj] = float(val)

                if ly.mixer == "btga":
                    W_qg = pl.W_qg if (pl is not None and pl.W_qg is not None) else T_(
                        np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0)
                    )
                    W_kv = pl.W_kv if (pl is not None and pl.W_kv is not None) else T_(
                        np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0)
                    )
                    gamma_t = pl.gamma if (pl is not None and pl.gamma is not None) else T_(ly.gamma)
                    Wo = pl.Wo if (pl is not None and pl.Wo is not None) else T_(ly.ov[:, :, 2].reshape(HD, d))

                    q_pre, g_pre = reads(r, nr, W_qg, [(q_names, "q"), (ov_names, "gate")], at).split(HD, -1)
                    k_pre, v = reads(r, nr, W_kv, [(k_names, "k"), (ov_names, "v")], every).split(HD, -1)

                    q_act = F.silu(q_pre.reshape(B, Tq, H, D))
                    q = F.rms_norm(q_act, (D,), None, EPS) * gamma_t
                    k_act = F.silu(k_pre.reshape(B, T, H, D))
                    k = F.rms_norm(k_act, (D,), None, EPS)

                    if ablate:
                        for u, name in enumerate(k_names):
                            if name in ablate:
                                h, c = divmod(u, D)
                                k[:, :, h, c] = ablated(name, (B, T))
                        for u, name in enumerate(q_names):
                            if name in ablate:
                                h, c = divmod(u, D)
                                q[:, :, h, c] = ablated(name, (B, Tq))

                    q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                    q_routed = q_routed_h.transpose(1, 2)
                    scores = torch.matmul(q_routed_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                    if lst.causal:
                        scores = scores.masked_fill(causal_mask[at], float("-inf"))
                    if l in block:
                        blk_m = block[l]
                        if blk_m.device != dev:
                            blk_m = blk_m.to(dev)
                        scores = scores.masked_fill(blk_m[at], float("-inf"))
                    A = scores.softmax(-1)
                    o = torch.matmul(A, v.reshape(B, T, H, D).transpose(1, 2)).transpose(1, 2)
                    if patch_route:
                        o = o.clone()
                        for (pl_i, ph, pc), val in patch_route.items():
                            if pl_i == l:
                                vt = val if isinstance(val, torch.Tensor) else torch.as_tensor(val, dtype=dtype, device=dev)
                                if vt.device != dev or vt.dtype != dtype:
                                    vt = vt.to(device=dev, dtype=dtype)
                                o[:, :, ph, pc] = vt
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HD)
                    if ablate:
                        for u, name in enumerate(ov_names):
                            if name in ablate:
                                act[..., u] = ablated(name, (B, Tq))

                    write = act @ Wo
                    if not logits_only:
                        for u, name in enumerate(k_names):
                            h, c = divmod(u, D)
                            run.units.defer(name, _head_ch, k, h, c)
                        for u, name in enumerate(q_names):
                            h, c = divmod(u, D)
                            run.units.defer(name, _head_ch, q, h, c)
                        for u, name in enumerate(ov_names):
                            run.units.defer(name, _column, act, u)
                            run.writes.defer(name, _write, act, Wo, u)
                        run.layers.append({
                            "mixer": "btga",
                            "A": A,
                            "q": q,
                            "q_routed": q_routed,
                            "k": k,
                            "o": o,
                            "ov": act,
                            "attn write": write,
                        })
                    r = r[:, at] + write
                else:  # bgdn
                    W_all = pl.W_all if (pl is not None and pl.W_all is not None) else T_(
                        np.concatenate(
                            [
                                ly.q.reshape(HD, d),
                                ly.k.reshape(HD, d),
                                ly.ov[:, :, 1].reshape(HD, d),
                                ly.a_read,
                                ly.b_read,
                            ],
                            axis=0,
                        )
                    )
                    W_g = pl.W_g if (pl is not None and pl.W_g is not None) else T_(ly.ov[:, :, 0].reshape(HD, d))
                    qkv_conv_t = (
                        pl.qkv_conv
                        if (pl is not None and pl.qkv_conv is not None)
                        else torch.cat(
                            (
                                T_(ly.q_conv.reshape(HD, lst.conv_size)),
                                T_(ly.k_conv.reshape(HD, lst.conv_size)),
                                T_(ly.v_conv.reshape(HD, lst.conv_size)),
                            ),
                            dim=0,
                        )
                    )
                    exp_A = pl.exp_A_log if (pl is not None and pl.exp_A_log is not None) else torch.exp(T_(ly.A_log))[None, None, :]
                    dt_b = pl.dt_bias if (pl is not None and pl.dt_bias is not None) else T_(ly.dt_bias)[None, None, :]
                    Wo = pl.Wo if (pl is not None and pl.Wo is not None) else T_(ly.ov[:, :, 2].reshape(HD, d))

                    all_lin = reads(
                        r,
                        nr,
                        W_all,
                        [(q_names, "q"), (k_names, "k"), (ov_names, "v"), (a_names, "a"), (b_names, "b")],
                        every,
                    )
                    qkv_lin, raw_a, raw_b = all_lin.split((3 * HD, H, H), dim=-1)
                    g_pre = reads(r, nr, W_g, [(ov_names, "gate")], at)

                    qkv_pre = _causal_depthwise_conv(qkv_lin, qkv_conv_t)
                    q_act, k_act, v_act = F.silu(qkv_pre).split(HD, dim=-1)
                    q_act = q_act.reshape(B, T, H, D)
                    k_act = k_act.reshape(B, T, H, D)
                    v_act = v_act.reshape(B, T, H, D)

                    q_full = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)
                    k = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)
                    q = q_full[:, at].clone() if ablate else q_full[:, at]

                    decay = -exp_A * F.softplus(raw_a + dt_b)
                    alpha = decay.exp()
                    beta = 2.0 * torch.sigmoid(raw_b)

                    alpha_ablated = False
                    if ablate:
                        for u, name in enumerate(k_names):
                            if name in ablate:
                                h, c = divmod(u, D)
                                k[:, :, h, c] = ablated(name, (B, T))
                        for u, name in enumerate(q_names):
                            if name in ablate:
                                h, c = divmod(u, D)
                                q[:, :, h, c] = ablated(name, (B, Tq))
                        for h, name in enumerate(a_names):
                            if name in ablate:
                                alpha[:, :, h] = ablated(name, (B, T))
                                alpha_ablated = True
                        for h, name in enumerate(b_names):
                            if name in ablate:
                                beta[:, :, h] = ablated(name, (B, T))

                    q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                    q_routed = q_routed_h.transpose(1, 2)
                    q_h = q_routed_h * (D**-0.5)
                    k_h = k.transpose(1, 2)
                    v_h = v_act.transpose(1, 2)
                    out_raw = _gdn_recurrence(
                        q_h,
                        k_h,
                        v_h,
                        alpha.transpose(1, 2),
                        beta.transpose(1, 2),
                        decay_h=None if alpha_ablated else decay.transpose(1, 2),
                        last_only=is_last_only,
                    )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    if patch_route:
                        o = o.clone()
                        for (pl_i, ph, pc), val in patch_route.items():
                            if pl_i == l:
                                vt = val if isinstance(val, torch.Tensor) else torch.as_tensor(val, dtype=dtype, device=dev)
                                if vt.device != dev or vt.dtype != dtype:
                                    vt = vt.to(device=dev, dtype=dtype)
                                o[:, :, ph, pc] = vt
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HD)
                    if ablate:
                        for u, name in enumerate(ov_names):
                            if name in ablate:
                                act[..., u] = ablated(name, (B, Tq))

                    write = act @ Wo
                    if not logits_only:
                        for u, name in enumerate(k_names):
                            h, c = divmod(u, D)
                            run.units.defer(name, _head_ch, k, h, c)
                        for u, name in enumerate(q_names):
                            h, c = divmod(u, D)
                            run.units.defer(name, _head_ch, q, h, c)
                        for h, name in enumerate(a_names):
                            run.units.defer(name, _head_scalar, alpha, h)
                        for h, name in enumerate(b_names):
                            run.units.defer(name, _head_scalar, beta, h)
                        for u, name in enumerate(ov_names):
                            run.units.defer(name, _column, act, u)
                            run.writes.defer(name, _write, act, Wo, u)
                        run.layers.append({
                            "mixer": "bgdn",
                            "A": None,
                            "q": q,
                            "q_routed": q_routed,
                            "k": k,
                            "alpha": alpha,
                            "beta": beta,
                            "o": o,
                            "ov": act,
                            "attn write": write,
                        })
                    r = r[:, at] + write

        if not M:
            continue
        if order[f"L{l} mlp"] < start:
            if not logits_only:
                run.resid[f"L{l} mlp"] = base.resid[f"L{l} mlp"]
                run.units.take(base.units, mlp_names)
                run.writes.take(base.writes, mlp_names)
                run.layers[l].update({k: v for k, v in base.layers[l].items() if k.startswith("mlp")})
        else:
            if not logits_only:
                run.resid[f"L{l} mlp"] = r
            mlp_alive = pl.mlp_alive if pl is not None else bool(ly.mlp[:, 2].any())
            if logits_only and not mlp_alive:
                continue
            if logits_only and l not in iv_mlp_layers:
                pl_eff = pl if pl is not None else prepare_layer(ly, d, lst.conv_size, dev, dtype)
                Ml = len(pl_eff.live_mlp)
                gate, up = (norm(r) @ pl_eff.W_mlp_gu_sub.T).split(Ml, -1)
                r = r + (F.silu(gate) * up) @ pl_eff.W_mlp_d_sub
            else:
                W = pl.W_mlp_gu if (pl is not None and pl.W_mlp_gu is not None) else T_(
                    ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d)
                )
                Wd = pl.W_mlp_d if (pl is not None and pl.W_mlp_d is not None) else T_(ly.mlp[:, 2])
                gate, up = reads(r, norm(r), W, [(mlp_names, "gate"), (mlp_names, "up")], at).split(M, -1)
                act = F.silu(gate) * up
                if ablate:
                    for u, name in enumerate(mlp_names):
                        if name in ablate:
                            act[..., u] = ablated(name, (B, Tq))
                write = act @ Wd
                if not logits_only:
                    for u, name in enumerate(mlp_names):
                        run.units.defer(name, _column, act, u)
                        run.writes.defer(name, _write, act, Wd, u)
                    run.layers[l].update({"mlp": act, "mlp write": write})
                r = r + write

    if not logits_only:
        run.resid["output"] = r
    swap = patch.get(("output", "read"))
    if swap:
        at = slice(-1, None) if last else every
        r = r - sum(_get_write(s, at) - _at(w, at) for s, w in swap.items())
    reads_t = prepared.reads if prepared is not None else T_(lst.reads)
    logits = norm(r) @ reads_t.T
    run.logits = logits if lst.readout == "all" else logits[:, -1]
    return run


def unit_means(run: Run) -> dict[str, torch.Tensor]:
    """Each unit's mean activation over the batch, per position (for mean ablation)."""
    return {name: a.mean(0) for name, a in run.units.items()}


def write_means(lst: Listing, run: Run, *, units: list[str] | set[str] | None = None) -> dict[str, torch.Tensor]:
    """Mean write `[T, d]` for source writes and (selected) OV/MLP units without materializing
    `[B, T, d]` unit write tensors in `run.writes`."""
    out: dict[str, torch.Tensor] = {}
    for s in ("token", "x", "bias", "pos"):
        if s in run.writes:
            out[s] = run.writes[s].mean(0)
    H, D, M = lst.heads, lst.head_dim, lst.mlp_dim
    unit_set = set(units) if units is not None else None
    dev = run.logits.device if run.logits is not None else torch.device("cpu")
    dtype = run.logits.dtype if run.logits is not None else torch.float64
    for l, ly in enumerate(lst.layers):
        ov_act = run.layers[l]["ov"]  # [B, Tq, H*D]
        ov_mu = ov_act.mean(0)        # [Tq, H*D]
        Wo = None
        for h in range(H):
            for c in range(D):
                name = f"L{l} OV {h}.{c}"
                if unit_set is not None and name not in unit_set:
                    continue
                if Wo is None:
                    Wo = _to_tensor(ly.ov[:, :, 2].reshape(H * D, lst.d), dev, dtype)
                u = h * D + c
                out[name] = ov_mu[:, u, None] * Wo[u]
        if M > 0 and "mlp" in run.layers[l]:
            m_act = run.layers[l]["mlp"]  # [B, Tq, M]
            m_mu = m_act.mean(0)
            Wd = None
            for u in range(M):
                name = f"L{l} MLP {u}"
                if unit_set is not None and name not in unit_set:
                    continue
                if Wd is None:
                    Wd = _to_tensor(ly.mlp[:, 2], dev, dtype)
                out[name] = m_mu[:, u, None] * Wd[u]
    return out


def reframe(lst: Listing, Q: np.ndarray) -> Listing:
    """The same listing in another orthonormal frame: Q's columns are the new slots in lst's slots."""
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape != (lst.d, lst.d) or not np.allclose(Q.T @ Q, np.eye(lst.d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    def rot(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else _rotate(a, Q).astype(np.float32)

    new_layers = [
        Layer(
            mixer=ly.mixer,
            q=rot(ly.q),
            k=rot(ly.k),
            B=ly.B.copy(),
            ov=rot(ly.ov),
            mlp=rot(ly.mlp),
            gamma=None if ly.gamma is None else ly.gamma.copy(),
            q_conv=None if ly.q_conv is None else ly.q_conv.copy(),
            k_conv=None if ly.k_conv is None else ly.k_conv.copy(),
            v_conv=None if ly.v_conv is None else ly.v_conv.copy(),
            a_read=rot(ly.a_read),
            b_read=rot(ly.b_read),
            A_log=None if ly.A_log is None else ly.A_log.copy(),
            dt_bias=None if ly.dt_bias is None else ly.dt_bias.copy(),
        )
        for ly in lst.layers
    ]
    return Listing(
        arch=lst.arch,
        n=lst.n,
        readout=lst.readout,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        heads=lst.heads,
        head_dim=lst.head_dim,
        mlp_dim=lst.mlp_dim,
        d=lst.d,
        vocab=lst.vocab,
        out=lst.out,
        embed=rot(lst.embed),
        pos=rot(lst.pos),
        layers=new_layers,
        reads=rot(lst.reads),
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else rot(lst.val_bias[None, :])[0],
    )
