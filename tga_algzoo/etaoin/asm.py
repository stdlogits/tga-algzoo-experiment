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

import json
import re
from dataclasses import dataclass
from functools import reduce

import numpy as np
import torch

from tga_algzoo.models.arch import (
    BGDNTransformer,
    BKDATransformer,
    BTGATransformer,
    HybridTransformer,
    MixerType,
    ModelConfig,
    build_model,
)

EPS = 1e-6
WIDTH = 100
ARCHES = ("btga", "hybrid", "bgdn", "bkda", "khybrid")


# --- s-expressions -------------------------------------------------------------------------------

_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|;[^\n]*|[()]|[^\s()";]+')
_NUM_CHARS = frozenset("0123456789+-.")


def is_str_lit(x: object) -> bool:
    """True when `x` is a double-quoted string literal atom (e.g. `'" of"'`)."""
    return isinstance(x, str) and len(x) >= 2 and x[0] == '"' and x[-1] == '"'


def quote_str(s: str) -> str:
    """Encode Python string `s` as an s-expression double-quoted string literal."""
    return json.dumps(s, ensure_ascii=False)


def unquote_str(lit: str) -> str:
    """Decode an s-expression double-quoted string literal back to a Python string."""
    if not is_str_lit(lit):
        raise ValueError(f"expected double-quoted string literal, got {lit!r}")
    return str(json.loads(lit))


def read(text: str) -> list:
    """Every form in `text`. Numbers become floats, quoted strings stay quoted, `;` starts a comment."""
    atoms: dict[str, float | str] = {}
    atoms_get = atoms.get
    num_chars = _NUM_CHARS
    float_ = float
    stack: list[list] = [[]]
    cur = stack[0]
    for tok in _TOKEN.findall(text):
        if tok[0] == ";":
            continue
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
        elif tok[0] == '"':
            cur.append(tok)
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

    `bgdn` / `bkda`-only:
      q_conv, k_conv, v_conv: [H, D, K]  depthwise causal conv weights (oldest tap to lag 0)
      a_read:                 [H, d] (`bgdn`) or [H, D, d] (`bkda`) decay control reads
      b_read:                 [H, d]     write-rate control reads
      A_log:                  [H]        head decay scale
      dt_bias:                [H] (`bgdn`) or [H, D] (`bkda`) decay bias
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
    # Optional banked depth routers `(query [d], bias [N_src])` for block-routed residuals
    attn_router: tuple[np.ndarray, np.ndarray] | None = None
    mlp_router: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def heads(self) -> int:
        return int(self.q.shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.q.shape[1])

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
            attn_router=None if self.attn_router is None else (self.attn_router[0].copy(), self.attn_router[1].copy()),
            mlp_router=None if self.mlp_router is None else (self.mlp_router[0].copy(), self.mlp_router[1].copy()),
        )


@dataclass
class Listing:
    """A bTGA, Hybrid (bGDN + bTGA), or bGDN model in slot coordinates.

    Reads are taken of r/ρ with pre-sublayer RMSNorm gains folded in; for bGDN layers, output_norm
    is folded into OV writes.
    """

    arch: str                   # "btga", "hybrid", "bgdn", "bkda", or "khybrid"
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
    conv_size: int = 0          # bGDN/bKDA conv width (> 0 for linear-mixer models, 0 for btga)
    val_bias: np.ndarray | None = None  # [d] learned constant token vector for continuous NoPE models
    routing_block_size: int = 0         # block period K (defaults to n_layers = 1 block)
    readout_router: tuple[np.ndarray, np.ndarray] | None = None  # (query [d], bias [N_banks])
    kda_decay_lower_bound: float | None = None
    kda_safe_gate: bool = False

    def __post_init__(self) -> None:
        L = len(self.layers)
        if L > 0 and self.routing_block_size <= 0:
            self.routing_block_size = L
        K = self.routing_block_size
        if L > 0 and K > 0:
            d = self.d
            for l, ly in enumerate(self.layers):
                n_banks = 1 + (l // K)
                n_src_a = n_banks if (l % K == 0) else (n_banks + 1)
                if n_src_a >= 2 and ly.attn_router is None:
                    ly.attn_router = (np.zeros(d, dtype=np.float32), np.zeros(n_src_a, dtype=np.float32))
                if self.mlp_dim > 0 and ly.mlp_router is None:
                    ly.mlp_router = (np.zeros(d, dtype=np.float32), np.zeros(n_banks + 1, dtype=np.float32))
            if self.readout_router is None:
                n_ro = 1 + (L + K - 1) // K
                self.readout_router = (np.zeros(d, dtype=np.float32), np.zeros(n_ro, dtype=np.float32))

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
            pos=None if self.pos is None else (self.pos.copy() if copy_io else self.pos),
            layers=new_layers,
            reads=self.reads.copy() if copy_io else self.reads,
            conv_size=self.conv_size,
            val_bias=(
                None if self.val_bias is None
                else (self.val_bias.copy() if copy_io else self.val_bias)
            ),
            routing_block_size=self.routing_block_size,
            readout_router=(
                None if self.readout_router is None
                else (self.readout_router[0].copy(), self.readout_router[1].copy())
            ),
            kda_decay_lower_bound=self.kda_decay_lower_bound,
            kda_safe_gate=self.kda_safe_gate,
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


def _expected_mixers(
    arch: str, L: int, routing_block_size: int = 0, block_size: int = 0
) -> list[MixerType]:
    if L < 1:
        raise SyntaxError(f"{arch} listing needs at least 1 layer")
    if arch == "btga":
        return ["btga"] * L
    if arch == "bgdn":
        return ["bgdn"] * L
    if arch == "bkda":
        return ["bkda"] * L
    if arch in ("hybrid", "khybrid"):
        lin: MixerType = "bkda" if arch == "khybrid" else "bgdn"
        if L < 2:
            raise SyntaxError(f"{arch} requires at least 2 layers, got {L}")
        period = block_size if block_size > 0 else routing_block_size
        if period > 0:
            if period < 2:
                raise SyntaxError(f"{arch} block size must be >= 2, got {period}")
            return ["btga" if (l + 1) % period == 0 else lin for l in range(L)]
        return [lin] * (L - 1) + ["btga"]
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
    if mixer == "bkda":
        return Layer(
            mixer="bkda",
            q=np.zeros((H, D, d)),
            k=np.zeros((H, D, d)),
            B=eye_B,
            ov=np.zeros((H, D, 3, d)),
            mlp=np.zeros((M, 3, d)),
            q_conv=np.zeros((H, D, K)),
            k_conv=np.zeros((H, D, K)),
            v_conv=np.zeros((H, D, K)),
            a_read=np.zeros((H, D, d)),
            b_read=np.zeros((H, d)),
            A_log=np.zeros((H,)),
            dt_bias=np.zeros((H, D)),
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
    """Parse etaoin source into a Listing (supports btga, hybrid, bgdn, khybrid, and bkda)."""
    from sprout.kda_ops import _validate_lower_bound

    forms = read(text)
    if not forms or not isinstance(forms[0], list) or not forms[0] or forms[0][0] not in ARCHES:
        raise SyntaxError(f"a listing starts with one of {ARCHES}, got {forms[0][:1] if forms else None!r}")
    arch = forms[0][0]
    _HEADER_ARITY = {
        "n": 2, "readout": 2, "h": 3, "bgdn": 3, "bkda": 3, "btga": 3,
        "mlp": 2, "out": 2, "d": 2, "in": 2, "conv": 2,
        "blocks": 3,
    }
    if arch in ("bkda", "khybrid"):
        _HEADER_ARITY["decay_lb"] = 2
    if arch == "btga":
        _HEADER_FLAGS = {"val", "bidirectional", "ape"}
    elif arch in ("bkda", "khybrid"):
        _HEADER_FLAGS = {"val", "safe_gate"}
    else:
        _HEADER_FLAGS = {"val"}
    head = {}
    for f in forms[0][1:]:
        if isinstance(f, str):
            if f not in _HEADER_FLAGS:
                raise SyntaxError(f"unknown {arch} header flag {f!r}")
            head[f] = f
        elif isinstance(f, list) and f and isinstance(f[0], str):
            key = f[0]
            if key not in _HEADER_ARITY:
                raise SyntaxError(f"unexpected {arch} header form {f!r}")
            if len(f) != _HEADER_ARITY[key]:
                raise SyntaxError(f"malformed {arch} header form {f!r}")
            head[key] = f
        else:
            raise SyntaxError(f"unexpected {arch} header item {f!r}")
    for key in ("n", "readout", "blocks", "mlp", "out", "d"):
        if key not in head:
            raise SyntaxError(f"the {arch} form needs ({key} ...)")
    if not any(k in head for k in ("h", "bgdn", "bkda", "btga")):
        raise SyntaxError(f"the {arch} form needs (h H D) or per-mixer (bgdn|bkda H D) / (btga H D)")
    if ("in" in head) == ("val" in head):
        raise SyntaxError(f"the {arch} form needs one of (in V) or val")
    n = _int(head["n"][1], "n")
    if n < 1:
        raise SyntaxError(f"n must be >= 1, got {n}")
    readout = head["readout"][1]
    if readout not in ("last", "all"):
        raise SyntaxError(f"readout is last or all, got {readout!r}")

    def _parse_hd(form, label: str) -> tuple[int, int]:
        hh, dd = _int(form[1], f"{label} heads"), _int(form[2], f"{label} head width")
        if hh < 1 or dd < 1:
            raise SyntaxError(f"{label} heads and head width must be >= 1, got {hh} and {dd}")
        return hh, dd

    default_hd = _parse_hd(head["h"], "h") if "h" in head else None
    mixer_hd: dict[str, tuple[int, int]] = {}
    for mk in ("bgdn", "bkda", "btga"):
        if mk in head:
            mixer_hd[mk] = _parse_hd(head[mk], mk)
        elif default_hd is not None:
            mixer_hd[mk] = default_hd
    H, D = (
        default_hd
        if default_hd is not None
        else mixer_hd.get("btga", next(iter(mixer_hd.values())))
    )
    M = _int(head["mlp"][1], "mlp")
    vocab = _int(head["in"][1], "in") if "in" in head else None
    if vocab is not None and vocab < 1:
        raise SyntaxError(f"in vocab must be >= 1, got {vocab}")
    C = _int(head["out"][1], "out")
    if C < 1:
        raise SyntaxError(f"out must be >= 1, got {C}")
    d = _int(head["d"][1], "d")
    if d < 1:
        raise SyntaxError(f"d must be >= 1, got {d}")

    blocks_b = _int(head["blocks"][1], "blocks count")
    blocks_k = _int(head["blocks"][2], "layers per block")
    if blocks_b < 1 or blocks_k < 1:
        raise SyntaxError(f"(blocks B K) needs B >= 1 and K >= 1, got {blocks_b} {blocks_k}")
    if arch in ("hybrid", "khybrid") and blocks_k < 2:
        raise SyntaxError(f"{arch} (blocks B K) requires K >= 2, got {blocks_k}")
    routing_block_size = blocks_k

    has_linear = arch in ("hybrid", "bgdn", "khybrid", "bkda")
    kda_decay_lower_bound = _float(head["decay_lb"][1], "decay_lb") if "decay_lb" in head else None
    if "safe_gate" in head and kda_decay_lower_bound is None:
        raise SyntaxError("safe_gate requires (decay_lb <val>)")
    kda_safe_gate = "safe_gate" in head
    try:
        _validate_lower_bound(kda_decay_lower_bound, safe_gate=kda_safe_gate, name="decay_lb")
    except ValueError as e:
        raise SyntaxError(str(e)) from e
    if has_linear:
        if "conv" not in head or len(head["conv"]) != 2:
            raise SyntaxError(f"the {arch} form needs (conv K)")
        K = _int(head["conv"][1], "conv")
        if K < 1:
            raise SyntaxError(f"conv width must be >= 1, got {K}")
        causal = True
        pos_embed = False
    else:
        K = 0
        causal = "bidirectional" not in head
        pos_embed = "ape" in head

    vec = _Vectors(d, "d")

    layer_forms = [f for f in forms[1:] if isinstance(f, list) and f[:1] == ["L"]]
    max_layer_l = 1 + max((_int(f[1], "layer") for f in layer_forms), default=-1)
    L = blocks_b * blocks_k
    if max_layer_l > L:
        raise SyntaxError(f"layer index {max_layer_l - 1} out of range for (blocks {blocks_b} {blocks_k})")
    mixers = _expected_mixers(arch, L, routing_block_size, blocks_k)
    # First resolve any explicit per-layer mixer tags (for custom non-periodic hybrid schedules)
    for f in layer_forms:
        if len(f) >= 3 and f[2] in ("btga", "bgdn", "bkda"):
            li = _int(f[1], "layer")
            if arch in ("hybrid", "khybrid"):
                mixers[li] = f[2]
    layer_hd: list[tuple[int, int]] = []
    for mx in mixers:
        if mx not in mixer_hd:
            raise SyntaxError(f"missing header geometry ({mx} H D) or (h H D) for {mx} layer")
        layer_hd.append(mixer_hd[mx])
    # Allow optional per-layer `(geom H_l D_l)` override if a bespoke listing varies within one mixer kind
    for f in layer_forms:
        if len(f) >= 3 and f[2] in ("btga", "bgdn", "bkda", "attn"):
            li = _int(f[1], "layer")
            for item in f[3:]:
                if isinstance(item, list) and item[:1] == ["geom"]:
                    if len(item) != 3:
                        raise SyntaxError(f"expected (geom H D), got {item!r}")
                    gH, gD = _int(item[1], "layer heads"), _int(item[2], "layer head width")
                    if gH < 1 or gD < 1:
                        raise SyntaxError(f"(geom H D) needs positive counts, got {gH} {gD}")
                    layer_hd[li] = (gH, gD)
    layers = [_empty_layer(mx, lH, lD, M, d, K) for mx, (lH, lD) in zip(mixers, layer_hd)]
    readout_router: tuple[np.ndarray, np.ndarray] | None = None

    def _expected_router_sources(l: int, sub: str) -> int | None:
        if routing_block_size <= 0:
            return None
        n_banks = 1 + (l // routing_block_size)
        if sub == "attn":
            return n_banks if (l % routing_block_size == 0) else (n_banks + 1)
        if sub == "mlp":
            return n_banks + 1
        return 1 + (L + routing_block_size - 1) // routing_block_size if L > 0 else 1

    if routing_block_size > 0:
        for l, ly in enumerate(layers):
            n_src_a = _expected_router_sources(l, "attn")
            if n_src_a is not None and n_src_a >= 2:
                ly.attn_router = (np.zeros(d, dtype=np.float64), np.zeros(n_src_a, dtype=np.float64))
            if M > 0:
                n_src_m = _expected_router_sources(l, "mlp")
                if n_src_m is not None and n_src_m >= 2:
                    ly.mlp_router = (np.zeros(d, dtype=np.float64), np.zeros(n_src_m, dtype=np.float64))
        n_src_ro = _expected_router_sources(L, "readout")
        if n_src_ro is not None and n_src_ro >= 2:
            readout_router = (np.zeros(d, dtype=np.float64), np.zeros(n_src_ro, dtype=np.float64))

    def _parse_router(form, expected_sources: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(form, list) or len(form) != 3 or form[0] != "router":
            raise SyntaxError(f"expected (router query (bias ...)), got {form!r}")
        q_r = vec.vector(form[1])
        bf = form[2]
        if not isinstance(bf, list) or bf[:1] != ["bias"] or len(bf) < 2:
            raise SyntaxError(f"expected non-empty (bias b0 ...), got {bf!r}")
        b_r = np.array([_float(v, "router bias") for v in bf[1:]], dtype=np.float64)
        if expected_sources is not None and len(b_r) != expected_sources:
            raise SyntaxError(f"router bias expects {expected_sources} sources, got {len(b_r)}")
        return q_r, b_r

    embed = np.zeros((vocab or 1, d))
    pos = np.zeros((n, d))
    val_bias = np.zeros((d,)) if (not pos_embed and vocab is None) else None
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
                if g[:1] == ["in"] and vocab is not None:
                    v, (e,) = unit(g, "in", vocab, 1)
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
            if len(f) < 3 or f[2] not in ("btga", "bgdn", "bkda", "attn", "mlp"):
                raise SyntaxError(f"a layer form is (L l btga|bgdn|bkda|attn|mlp ...), got {f[:3]!r}")
            l = _int(f[1], "layer")
            ly = layers[l]
            if f[2] == "mlp":
                for g in f[3:]:
                    if isinstance(g, list) and g[:1] == ["router"]:
                        ly.mlp_router = _parse_router(g, _expected_router_sources(l, "mlp"))
                    else:
                        c, ops = unit(g, "mlp", M, 3)
                        ly.mlp[c] = [vec.vector(e) for e in ops]
            else:
                if f[2] != "attn" and f[2] != ly.mixer:
                    raise SyntaxError(f"layer {l} of {arch} expects {ly.mixer}, got {f[2]}")
                lH, lD = ly.heads, ly.head_dim
                kvec = _Vectors(lD, "k")
                for hf in f[3:]:
                    if isinstance(hf, list) and hf[:1] == ["geom"]:
                        continue
                    if isinstance(hf, list) and hf[:1] == ["router"]:
                        ly.attn_router = _parse_router(hf, _expected_router_sources(l, "attn"))
                        continue
                    if not isinstance(hf, list) or hf[:1] != ["h"] or len(hf) < 2:
                        raise SyntaxError(f"expected (h k ...), got {hf!r}")
                    h = _int(hf[1], "head")
                    if h >= lH:
                        raise SyntaxError(f"head {h} is out of range ({lH} heads)")
                    for g in hf[2:]:
                        if not isinstance(g, list) or not g:
                            raise SyntaxError(f"unexpected {g!r} in head {h}")
                        tag = g[0]
                        if ly.mixer == "btga":
                            if tag == "k":
                                c, (kr,) = unit(g, "k", lD, 1)
                                ly.k[h, c] = vec.vector(kr)
                            elif tag == "q":
                                if len(g) not in (3, 4, 5):
                                    raise SyntaxError(f"expected (q c read [γ] [route]), got {g!r}")
                                c = _int(g[1], "q")
                                if c >= lD:
                                    raise SyntaxError(f"q {c} is out of range (size {lD})")
                                ly.q[h, c] = vec.vector(g[2])
                                if len(g) >= 4:
                                    ly.gamma[h, c] = _float(g[3], "γ")
                                if len(g) == 5:
                                    ly.B[h, c] = kvec.vector(g[4])
                            elif tag == "ov":
                                c, ops = unit(g, "ov", lD, 3)
                                ly.ov[h, c] = [vec.vector(e) for e in ops]
                            else:
                                raise SyntaxError(f"unexpected {g!r} in btga head {h}")
                        elif ly.mixer == "bgdn":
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
                                c, (kr, cv) = unit(g, "k", lD, 2)
                                ly.k[h, c] = vec.vector(kr)
                                ly.k_conv[h, c] = _parse_conv(cv, K)
                            elif tag == "q":
                                if len(g) not in (4, 5):
                                    raise SyntaxError(f"expected (q c read (conv ...) [route]), got {g!r}")
                                c = _int(g[1], "q")
                                if c >= lD:
                                    raise SyntaxError(f"q {c} is out of range (size {lD})")
                                ly.q[h, c] = vec.vector(g[2])
                                ly.q_conv[h, c] = _parse_conv(g[3], K)
                                if len(g) == 5:
                                    ly.B[h, c] = kvec.vector(g[4])
                            elif tag == "ov":
                                c, (gr, vr, cv, wr) = unit(g, "ov", lD, 4)
                                ly.ov[h, c] = [vec.vector(gr), vec.vector(vr), vec.vector(wr)]
                                ly.v_conv[h, c] = _parse_conv(cv, K)
                            else:
                                raise SyntaxError(f"unexpected {g!r} in bgdn head {h}")
                        else:  # bkda
                            if tag == "A_log":
                                if len(g) != 2:
                                    raise SyntaxError(f"expected (A_log val), got {g!r}")
                                ly.A_log[h] = _float(g[1], "A_log")
                            elif tag == "alpha":
                                c, (ar, dtb) = unit(g, "alpha", lD, 2)
                                ly.a_read[h, c] = vec.vector(ar)
                                ly.dt_bias[h, c] = _float(dtb, "dt_bias")
                            elif tag == "beta":
                                if len(g) != 2:
                                    raise SyntaxError(f"expected (beta read), got {g!r}")
                                ly.b_read[h] = vec.vector(g[1])
                            elif tag == "k":
                                c, (kr, cv) = unit(g, "k", lD, 2)
                                ly.k[h, c] = vec.vector(kr)
                                ly.k_conv[h, c] = _parse_conv(cv, K)
                            elif tag == "q":
                                if len(g) not in (4, 5):
                                    raise SyntaxError(f"expected (q c read (conv ...) [route]), got {g!r}")
                                c = _int(g[1], "q")
                                if c >= lD:
                                    raise SyntaxError(f"q {c} is out of range (size {lD})")
                                ly.q[h, c] = vec.vector(g[2])
                                ly.q_conv[h, c] = _parse_conv(g[3], K)
                                if len(g) == 5:
                                    ly.B[h, c] = kvec.vector(g[4])
                            elif tag == "ov":
                                c, (gr, vr, cv, wr) = unit(g, "ov", lD, 4)
                                ly.ov[h, c] = [vec.vector(gr), vec.vector(vr), vec.vector(wr)]
                                ly.v_conv[h, c] = _parse_conv(cv, K)
                            else:
                                raise SyntaxError(f"unexpected {g!r} in bkda head {h}")
        elif f[0] == "readout":
            for g in f[1:]:
                if isinstance(g, list) and g[:1] == ["router"]:
                    readout_router = _parse_router(g, _expected_router_sources(L, "readout"))
                else:
                    c, (e,) = unit(g, "out", C, 1)
                    reads[c] = vec.vector(e)
        else:
            raise SyntaxError(f"unexpected top-level form ({f[0]} ...)")

    def f32(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else a.astype(np.float32)

    def f32_r(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        return None if rt is None else (rt[0].astype(np.float32), rt[1].astype(np.float32))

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
            attn_router=f32_r(ly.attn_router),
            mlp_router=f32_r(ly.mlp_router),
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
        routing_block_size=routing_block_size,
        readout_router=f32_r(readout_router),
        kda_decay_lower_bound=kda_decay_lower_bound,
        kda_safe_gate=kda_safe_gate,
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
    V = lambda v: _vec_str(v, slots)
    H, D = lst.heads, lst.head_dim

    flags = f"({lst.arch} (n {lst.n}) (readout {lst.readout})"
    if lst.arch == "btga":
        if not lst.causal:
            flags += " bidirectional"
        if lst.pos_embed:
            flags += " ape"
    if lst.arch in ("bkda", "khybrid") and lst.kda_decay_lower_bound is not None:
        flags += f" (decay_lb {num(lst.kda_decay_lower_bound)})"
        if lst.kda_safe_gate:
            flags += " safe_gate"
    inp = f"(in {lst.vocab})" if lst.vocab is not None else "val"
    conv_part = f" (conv {lst.conv_size})" if lst.conv_size else ""
    indent_hdr = " " * (len(lst.arch) + 2)
    def _router_str(rt: tuple[np.ndarray, np.ndarray]) -> str:
        q_r, b_r = rt
        bs = "(bias " + " ".join(num(c) for c in b_r.tolist()) + ")"
        return _form("router", [V(q_r), bs], 2)

    def _router_nondefault(rt: tuple[np.ndarray, np.ndarray] | None) -> bool:
        return rt is not None and (bool(rt[0].any()) or bool(rt[1].any()))

    K_u = lst.routing_block_size or lst.n_layers
    if K_u < 1 or lst.n_layers % K_u != 0:
        raise ValueError(f"routing_block_size ({K_u}) must divide n_layers ({lst.n_layers})")
    B_u = lst.n_layers // K_u
    blocks_part = f" (blocks {B_u} {K_u})"
    periodic_attn = (
        lst.arch in ("hybrid", "khybrid")
        and K_u >= 2
        and [ly.mixer for ly in lst.layers] == (["bkda" if lst.arch == "khybrid" else "bgdn"] * (K_u - 1) + ["btga"]) * B_u
    )

    # Declare per-mixer-kind geometry once in the header when mixers differ (e.g. `(bgdn 4 4) (btga 2 8)`),
    # otherwise keep compact `(h H D)` for uniform listings!
    all_hds = {(ly.heads, ly.head_dim) for ly in lst.layers}
    mixer_hd_hdr: dict[str, tuple[int, int]] = {}
    if len(all_hds) <= 1:
        if all_hds:
            H0, D0 = next(iter(all_hds))
        else:
            H0, D0 = H, D
        hd_part = f"(h {H0} {D0})"
        for mx in ("bgdn", "bkda", "btga"):
            mixer_hd_hdr[mx] = (H0, D0)
    else:
        parts = []
        for mx in ("bgdn", "bkda", "btga"):
            mx_hds = [(ly.heads, ly.head_dim) for ly in lst.layers if ly.mixer == mx]
            if mx_hds:
                # Pick most common (H, D) for this mixer kind as the header declaration
                dom_hd = max(set(mx_hds), key=mx_hds.count)
                mixer_hd_hdr[mx] = dom_hd
                parts.append(f"({mx} {dom_hd[0]} {dom_hd[1]})")
        hd_part = " ".join(parts) if parts else f"(h {H} {D})"

    lines = [
        flags + blocks_part,
        f"{indent_hdr}{hd_part} (mlp {lst.mlp_dim}){conv_part} {inp} (out {lst.out})",
        f"{indent_hdr}(d {lst.d}))",
        "",
    ]

    rows = []
    if lst.vocab is not None:
        rows += [_form(f"in {v}", [V(e)], 2) for v, e in enumerate(lst.embed) if e.any()]
    else:
        if lst.embed[0].any():
            rows.append(_form("val", [V(lst.embed[0])], 2))
        if lst.val_bias is not None and lst.val_bias.any():
            rows.append(_form("bias", [V(lst.val_bias)], 2))
    if lst.pos_embed:
        rows += [_form(f"pos {t}", [V(e)], 2) for t, e in enumerate(lst.pos) if e.any()]
    lines += _nest("(embed", rows) + [""]

    for l, ly in enumerate(lst.layers):
        lH, lD = ly.heads, ly.head_dim
        knames = [f"(k {c})" for c in range(lD)]
        K_ = lambda v: _vec_str(v, knames)
        heads = []
        if (lH, lD) != mixer_hd_hdr.get(ly.mixer, (H, D)):
            heads.append(f"  (geom {lH} {lD})")
        if _router_nondefault(ly.attn_router):
            heads.append(_router_str(ly.attn_router))
        for h in range(lH):
            units = []
            if ly.mixer == "btga":
                for c in range(lD):
                    if ly.k[h, c].any():
                        units.append(_form(f"k {c}", [V(ly.k[h, c])], 4))
                for c in range(lD):
                    row_is_eye = _is_eye_row(ly.B[h, c], c)
                    g_is_one = float(ly.gamma[h, c]) == 1.0
                    if ly.q[h, c].any() or not g_is_one or not row_is_eye:
                        ops = [V(ly.q[h, c])]
                        if not g_is_one or not row_is_eye:
                            ops.append(num(ly.gamma[h, c]))
                        if not row_is_eye:
                            ops.append(K_(ly.B[h, c]))
                        units.append(_form(f"q {c}", ops, 4))
                for c in range(lD):
                    if ly.ov[h, c].any():
                        units.append(_form(f"ov {c}", [V(e) for e in ly.ov[h, c]], 4))
            else:  # bgdn or bkda
                if ly.mixer == "bgdn":
                    if ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0:
                        units.append(_form("alpha", [V(ly.a_read[h]), num(ly.A_log[h]), num(ly.dt_bias[h])], 4))
                else:  # bkda
                    if float(ly.A_log[h]) != 0.0:
                        units.append(_form("A_log", [num(ly.A_log[h])], 4))
                    for c in range(lD):
                        if ly.a_read[h, c].any() or float(ly.dt_bias[h, c]) != 0.0:
                            units.append(_form(f"alpha {c}", [V(ly.a_read[h, c]), num(ly.dt_bias[h, c])], 4))
                if ly.b_read[h].any():
                    units.append(_form("beta", [V(ly.b_read[h])], 4))
                for c in range(lD):
                    if ly.k[h, c].any() or ly.k_conv[h, c].any():
                        units.append(_form(f"k {c}", [V(ly.k[h, c]), _conv_str(ly.k_conv[h, c])], 4))
                for c in range(lD):
                    row_is_eye = _is_eye_row(ly.B[h, c], c)
                    if ly.q[h, c].any() or ly.q_conv[h, c].any() or not row_is_eye:
                        ops = [V(ly.q[h, c]), _conv_str(ly.q_conv[h, c])]
                        if not row_is_eye:
                            ops.append(K_(ly.B[h, c]))
                        units.append(_form(f"q {c}", ops, 4))
                for c in range(lD):
                    if ly.ov[h, c].any() or ly.v_conv[h, c].any():
                        units.append(
                            _form(
                                f"ov {c}",
                                [V(ly.ov[h, c, 0]), V(ly.ov[h, c, 1]), _conv_str(ly.v_conv[h, c]), V(ly.ov[h, c, 2])],
                                4,
                            )
                        )
            heads += _nest(f"  (h {h}", units)
        layer_tag = "attn" if periodic_attn else ly.mixer
        lines += _nest(f"(L {l} {layer_tag}", heads) + [""]
        if lst.mlp_dim:
            units = []
            if _router_nondefault(ly.mlp_router):
                units.append(_router_str(ly.mlp_router))
            units += [_form(f"mlp {c}", [V(e) for e in ly.mlp[c]], 2)
                      for c in range(lst.mlp_dim) if ly.mlp[c].any()]
            lines += _nest(f"(L {l} mlp", units) + [""]

    rows = []
    if _router_nondefault(lst.readout_router):
        rows.append(_router_str(lst.readout_router))
    rows += [_form(f"out {c}", [V(e)], 2) for c, e in enumerate(lst.reads) if e.any()]
    lines += _nest("(readout", rows)
    return "\n".join(lines) + "\n"


# --- assembler and disassembler ------------------------------------------------------------------

def config(lst: Listing, task: str) -> ModelConfig:
    """The ModelConfig a listing describes, checked against `task`."""
    L = lst.n_layers
    if lst.routing_block_size < 1 or L % lst.routing_block_size != 0:
        raise ValueError(
            f"block size {lst.routing_block_size} must be >= 1 and divide n_layers ({L})"
        )
    layers_per_block = lst.routing_block_size
    n_blocks = L // layers_per_block

    btga_hds = {(ly.heads, ly.head_dim) for ly in lst.layers if ly.mixer == "btga"}
    lin_hds = {(ly.heads, ly.head_dim) for ly in lst.layers if ly.mixer in ("bgdn", "bkda")}
    if len(btga_hds) > 1:
        raise ValueError(f"ModelConfig requires uniform btga head geometry, got {sorted(btga_hds)}")
    if len(lin_hds) > 1:
        raise ValueError(f"ModelConfig requires uniform linear-mixer head geometry, got {sorted(lin_hds)}")

    btga_head_dim: int | None = None
    if btga_hds:
        n_heads, d_btga = next(iter(btga_hds))
        if n_heads * d_btga != lst.d:
            btga_head_dim = d_btga
    else:
        n_heads, d_btga = next(iter(lin_hds)) if lin_hds else (lst.heads, lst.head_dim)
        if n_heads * d_btga != lst.d:
            btga_head_dim = d_btga

    gdn_heads: int | None = None
    gdn_head_dim: int | None = None
    if lin_hds:
        gdn_heads, gdn_head_dim = next(iter(lin_hds))

    exp_mix = _expected_mixers(lst.arch, L, lst.routing_block_size, layers_per_block)
    got_mix = [ly.mixer for ly in lst.layers]
    if got_mix != exp_mix:
        raise ValueError(f"standard {lst.arch} ModelConfig expects mixers {exp_mix}, got {got_mix}")
    cfg = ModelConfig(
        task=task,
        seq_len=lst.n,
        arch=lst.arch,
        d_model=lst.d,
        n_layers=L,
        n_heads=n_heads,
        btga_head_dim=btga_head_dim,
        mlp_dim=lst.mlp_dim,
        gdn_heads=gdn_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_conv_size=lst.conv_size if lst.conv_size else 4,
        kda_decay_lower_bound=lst.kda_decay_lower_bound,
        kda_safe_gate=lst.kda_safe_gate,
        n_blocks=n_blocks,
        layers_per_block=layers_per_block,
        branch_scale=1.0,
        mup_base_dim=lst.d,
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


def assemble(lst: Listing, task: str) -> BTGATransformer | HybridTransformer | BGDNTransformer | BKDATransformer:
    """Build the exact model a listing describes, slot j at coordinate j and folded norm gains = 1."""
    model = build_model(config(lst, task))
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    d = lst.d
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
            lH, lD = ly.heads, ly.head_dim
            lHD = lH * lD
            a = blk.attn
            blk.pre_attn_norm.weight.fill_(1.0)
            blk.attn_scale.fill_(1.0)
            a.q_proj.weight.copy_(T(ly.q.reshape(lHD, d)))
            a.k_proj.weight.copy_(T(ly.k.reshape(lHD, d)))
            a.v_proj.weight.copy_(T(ly.ov[:, :, 1].reshape(lHD, d)))
            a.o_proj.weight.copy_(T(ly.ov[:, :, 2].reshape(lHD, d)).T)
            a.qk_bilinear.copy_(T(ly.B))
            if ly.mixer == "btga":
                a.q_norm.weight.copy_(T(ly.gamma))
                a.gate_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(lHD, d)))
            else:
                a.g_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(lHD, d)))
                a.q_conv.weight.copy_(T(ly.q_conv.reshape(lHD, 1, lst.conv_size)))
                a.k_conv.weight.copy_(T(ly.k_conv.reshape(lHD, 1, lst.conv_size)))
                a.v_conv.weight.copy_(T(ly.v_conv.reshape(lHD, 1, lst.conv_size)))
                if ly.mixer == "bgdn":
                    a.a_proj.weight.copy_(T(ly.a_read))
                    a.dt_bias.copy_(T(ly.dt_bias))
                else:
                    a.f_proj.weight.copy_(T(ly.a_read.reshape(lHD, d)))
                    a.dt_bias.copy_(T(ly.dt_bias.reshape(lHD)))
                a.b_proj.weight.copy_(T(ly.b_read))
                a.A_log.copy_(T(ly.A_log))
                a.output_norm.weight.fill_(1.0)
            if blk.attn_router is not None and ly.attn_router is not None:
                blk.attn_router.query.copy_(T(ly.attn_router[0]))
                blk.attn_router.bias.copy_(T(ly.attn_router[1]))
            if blk.mlp is not None:
                blk.pre_mlp_norm.weight.fill_(1.0)
                blk.mlp_scale.fill_(1.0)
                blk.mlp.gate_proj.weight.copy_(T(ly.mlp[:, 0]))
                blk.mlp.up_proj.weight.copy_(T(ly.mlp[:, 1]))
                blk.mlp.down_proj.weight.copy_(T(ly.mlp[:, 2]).T)
                if blk.mlp_router is not None and ly.mlp_router is not None:
                    blk.mlp_router.query.copy_(T(ly.mlp_router[0]))
                    blk.mlp_router.bias.copy_(T(ly.mlp_router[1]))
        if model.readout_router is not None and lst.readout_router is not None:
            model.readout_router.query.copy_(T(lst.readout_router[0]))
            model.readout_router.bias.copy_(T(lst.readout_router[1]))
        model.final_norm.weight.fill_(1.0)
        model.unembed.weight.copy_(T(lst.reads))
    return model.eval()


def _rotate(a: np.ndarray, Q: np.ndarray, *, is_eye: bool | None = None) -> np.ndarray:
    """Rows of vectors into a frame, in float64. Outside the identity frame, a term below float32's
    resolution of its vector (2⁻²⁴ of its largest term) is rotation noise and becomes an exact 0."""
    out = a.astype(np.float64) @ Q
    eye = np.array_equal(Q, np.eye(len(Q))) if is_eye is None else is_eye
    if not eye:
        out[np.abs(out) < 2.0**-24 * np.abs(out).max(-1, keepdims=True)] = 0.0
    return out


def disassemble(
    model: BTGATransformer | HybridTransformer | BGDNTransformer | BKDATransformer,
    Q: np.ndarray | None = None,
    *,
    x: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Listing:
    """Disassemble a bTGA, Hybrid, or bGDN model into a Listing.

    By default uses the canonical frame (`frame.canonical_frame`, measured on x or `frame.inputs`);
    Q (orthonormal d × d) writes in that frame instead, and Q = I uses the model's own coordinates.
    """
    if Q is not None:
        return _listing(model, np.asarray(Q, dtype=np.float64))
    from .frame import canonical_frame, inputs

    own = _listing(model, np.eye(model.cfg.d_model))
    return _listing(
        model,
        canonical_frame(own, inputs(model.cfg) if x is None else x, dtype=dtype, device=device),
    )


def _listing(model, Q: np.ndarray) -> Listing:
    cfg = model.cfg
    if cfg.arch not in ARCHES:
        raise ValueError(f"etaoin covers {ARCHES} only, not {cfg.arch!r}")
    if not getattr(cfg, "use_bar", True):
        raise ValueError("etaoin requires Block Attention Residuals (use_bar=True)")
    if not getattr(cfg, "qk_silu", True):
        raise ValueError("etaoin requires qk_silu=True")
    if cfg.n_kv_heads != cfg.n_heads:
        raise ValueError("etaoin does not yet support grouped-query heads (n_kv_heads < n_heads)")
    if cfg.arch in ("hybrid", "bgdn", "khybrid", "bkda") and (
        (cfg.gdn_v_heads is not None and cfg.gdn_v_heads != cfg.gdn_heads)
        or (cfg.gdn_v_head_dim is not None and cfg.gdn_v_head_dim != cfg.gdn_head_dim)
    ):
        raise ValueError(
            "etaoin does not yet support grouped-value bGDN/bKDA heads "
            "(gdn_v_heads != gdn_heads or gdn_v_head_dim != gdn_head_dim)"
        )
    if cfg.eps != EPS:
        raise ValueError(f"etaoin assumes eps = {EPS}, the model has {cfg.eps}")
    d, H, D, M = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.mlp_dim
    if Q.shape != (d, d) or not np.allclose(Q.T @ Q, np.eye(d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    def W(t) -> np.ndarray:
        return t.detach().cpu().double().numpy()

    is_eye = bool(np.array_equal(Q, np.eye(d)))

    def rot(rows: np.ndarray) -> np.ndarray:
        return _rotate(rows, Q, is_eye=is_eye)

    f32 = lambda a: a.astype(np.float32)
    embed = W(model.embed.weight) if model.embed is not None else W(model.val_embed.weight).T
    val_bias = None
    if model.embed is None and model.val_embed.bias is not None:
        val_bias = f32(rot(W(model.val_embed.bias)[None, :])[0])
    pos = W(model.pos_embed.weight) if model.pos_embed is not None else np.zeros((cfg.seq_len, d))
    has_linear = cfg.arch in ("hybrid", "bgdn", "khybrid", "bkda")
    K = cfg.gdn_conv_size if has_linear else 0

    def rot_router(rt) -> tuple[np.ndarray, np.ndarray] | None:
        if rt is None:
            return None
        return (f32(rot(W(rt.query)[None, :])[0]), f32(W(rt.bias)))

    layers: list[Layer] = []
    for blk in model.blocks:
        a, g = blk.attn, W(blk.pre_attn_norm.weight)
        lH, lD = a.n_heads, a.head_dim
        lHD = lH * lD
        a_scale = float(getattr(blk, "branch_scale", 1.0)) * float(
            blk.attn_scale.detach().cpu().double().item() if hasattr(blk, "attn_scale") else 1.0
        )
        q_w = rot(W(a.q_proj.weight) * g).reshape(lH, lD, d)
        k_w = rot(W(a.k_proj.weight) * g).reshape(lH, lD, d)
        B_w = (
            W(a.qk_bilinear)
            if a.qk_bilinear is not None
            else np.broadcast_to(np.eye(lD, dtype=np.float64), (lH, lD, lD)).copy()
        )
        ov = np.zeros((lH, lD, 3, d))
        if blk.mixer == "btga":
            ov[:, :, 0] = rot(W(a.gate_proj.weight) * g).reshape(lH, lD, d)
            ov[:, :, 1] = rot(W(a.v_proj.weight) * g).reshape(lH, lD, d)
            ov[:, :, 2] = rot(W(a.o_proj.weight).T * a_scale).reshape(lH, lD, d)
        else:
            ov[:, :, 0] = rot(W(a.g_proj.weight) * g).reshape(lH, lD, d)
            ov[:, :, 1] = rot(W(a.v_proj.weight) * g).reshape(lH, lD, d)
            # Fold bGDN's per-channel output_norm [D] and branch_scale * attn_scale into OV writes.
            o_rows = (
                W(a.o_proj.weight).T.reshape(lH, lD, d)
                * W(a.output_norm.weight)[None, :, None]
                * a_scale
            )
            ov[:, :, 2] = rot(o_rows.reshape(lHD, d)).reshape(lH, lD, d)

        mlp = np.zeros((M, 3, d))
        if blk.mlp is not None:
            gm = W(blk.pre_mlp_norm.weight)
            m_scale = float(getattr(blk, "branch_scale", 1.0)) * float(
                blk.mlp_scale.detach().cpu().double().item() if getattr(blk, "mlp_scale", None) is not None else 1.0
            )
            mlp[:, 0] = rot(W(blk.mlp.gate_proj.weight) * gm)
            mlp[:, 1] = rot(W(blk.mlp.up_proj.weight) * gm)
            mlp[:, 2] = rot(W(blk.mlp.down_proj.weight).T * m_scale)

        attn_rt = rot_router(getattr(blk, "attn_router", None))
        mlp_rt = rot_router(getattr(blk, "mlp_router", None))

        if blk.mixer == "btga":
            layers.append(
                Layer(
                    mixer="btga",
                    q=f32(q_w),
                    k=f32(k_w),
                    B=f32(B_w),
                    ov=f32(ov),
                    mlp=f32(mlp),
                    gamma=f32(W(a.q_norm.weight)),
                    attn_router=attn_rt,
                    mlp_router=mlp_rt,
                )
            )
        elif blk.mixer == "bgdn":
            layers.append(
                Layer(
                    mixer="bgdn",
                    q=f32(q_w),
                    k=f32(k_w),
                    B=f32(B_w),
                    ov=f32(ov),
                    mlp=f32(mlp),
                    q_conv=f32(W(a.q_conv.weight).reshape(lH, lD, K)),
                    k_conv=f32(W(a.k_conv.weight).reshape(lH, lD, K)),
                    v_conv=f32(W(a.v_conv.weight).reshape(lH, lD, K)),
                    a_read=f32(rot(W(a.a_proj.weight) * g)),
                    b_read=f32(rot(W(a.b_proj.weight) * g)),
                    A_log=f32(W(a.A_log)),
                    dt_bias=f32(W(a.dt_bias)),
                    attn_router=attn_rt,
                    mlp_router=mlp_rt,
                )
            )
        else:  # bkda
            layers.append(
                Layer(
                    mixer="bkda",
                    q=f32(q_w),
                    k=f32(k_w),
                    B=f32(B_w),
                    ov=f32(ov),
                    mlp=f32(mlp),
                    q_conv=f32(W(a.q_conv.weight).reshape(lH, lD, K)),
                    k_conv=f32(W(a.k_conv.weight).reshape(lH, lD, K)),
                    v_conv=f32(W(a.v_conv.weight).reshape(lH, lD, K)),
                    a_read=f32(rot(W(a.f_proj.weight) * g).reshape(lH, lD, d)),
                    b_read=f32(rot(W(a.b_proj.weight) * g)),
                    A_log=f32(W(a.A_log)),
                    dt_bias=f32(W(a.dt_bias).reshape(lH, lD)),
                    attn_router=attn_rt,
                    mlp_router=mlp_rt,
                )
            )

    mup_r = float(getattr(cfg, "mup_ratio", 1.0))
    reads = rot(W(model.unembed.weight) * W(model.final_norm.weight) * mup_r)
    if model.embed is not None:
        raw_vocab = getattr(cfg, "input_range", None)
        if raw_vocab is None:
            raw_vocab = getattr(cfg, "vocab_size", None)
        vocab = int(raw_vocab) if raw_vocab is not None else int(model.embed.num_embeddings)
    else:
        vocab = None
    arch = (
        "khybrid"
        if cfg.arch == "hybrid" and getattr(cfg, "linear_mixer", "bgdn") == "bkda"
        else cfg.arch
    )
    btga_ly = next((ly for ly in layers if ly.mixer == "btga"), None)
    if btga_ly is not None:
        lst_H, lst_D = btga_ly.heads, btga_ly.head_dim
    elif layers:
        lst_H, lst_D = layers[0].heads, layers[0].head_dim
    else:
        lst_H, lst_D = H, D
    has_bkda = arch in ("bkda", "khybrid")
    kda_lb = getattr(cfg, "kda_decay_lower_bound", None) if has_bkda else None
    kda_sg = bool(getattr(cfg, "kda_safe_gate", False)) if (has_bkda and kda_lb is not None) else False
    return Listing(
        arch=arch,
        n=cfg.seq_len,
        readout=cfg.readout,
        causal=cfg.causal,
        pos_embed=model.pos_embed is not None,
        heads=lst_H,
        head_dim=lst_D,
        mlp_dim=M,
        d=d,
        vocab=vocab,
        out=cfg.output_size,
        embed=f32(rot(embed)),
        pos=f32(rot(pos)),
        layers=layers,
        reads=f32(reads),
        conv_size=K,
        val_bias=val_bias,
        routing_block_size=cfg.routing_block_size,
        readout_router=rot_router(getattr(model, "readout_router", None)),
        kda_decay_lower_bound=kda_lb,
        kda_safe_gate=kda_sg,
    )


# --- interpreter ---------------------------------------------------------------------------------


# --- interpreter re-exports (authoritative implementation lives in interp.py & sprout.gdn_ops) ---

from sprout.gdn_ops import (  # noqa: E402, F401
    causal_depthwise_conv as _causal_depthwise_conv,
    causal_mask as _causal_mask,
    gdn_recurrence as _gdn_recurrence,
    gdn_recurrence_sequential as _gdn_recurrence_exact,
    gdn_recurrence_wy as _gdn_recurrence_wy,
    gdn_tril_mask as _gdn_tril_mask,
)
from .interp import (  # noqa: E402, F401
    Lazy,
    PreparedLayer,
    PreparedListing,
    Run,
    _layer_names,
    _site,
    _site_order,
    br_state_with_delta,
    interpret,
    prepare_layer,
    prepare_listing,
    unit_means,
    unit_names,
    write_means,
)


def reframe(lst: Listing, Q: np.ndarray, *, device: torch.device | str | None = None) -> Listing:
    """The same listing in another orthonormal frame: Q's columns are the new slots in lst's slots."""
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape != (lst.d, lst.d) or not np.allclose(Q.T @ Q, np.eye(lst.d), atol=1e-9):
        raise ValueError("the frame must be an orthonormal d × d matrix")

    is_eye = bool(np.array_equal(Q, np.eye(lst.d)))
    if is_eye:
        return lst.copy()

    accel_dev: torch.device | None = None
    if device is not None:
        req = torch.device(device)
        if req.type == "cuda" and torch.cuda.is_available():
            accel_dev = req
        elif req.type == "mps" and torch.backends.mps.is_available():
            accel_dev = req
    elif lst.d >= 128:
        if torch.cuda.is_available():
            accel_dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            accel_dev = torch.device("mps")

    chunk_rows = 4096
    Q_f32 = (
        torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float32, device=accel_dev)
        if accel_dev is not None
        else None
    )
    Q_f64 = (
        torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float64, device=accel_dev)
        if accel_dev is not None and accel_dev.type == "cuda"
        else None
    )

    @torch.no_grad()
    def rot(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        orig_shape = a.shape
        flat = a.reshape(-1, lst.d)
        rows = flat.shape[0]
        if accel_dev is not None and a.size >= 4096:
            use_f32 = accel_dev.type == "mps" or rows >= chunk_rows
            dt_t = torch.float32 if use_f32 else torch.float64
            q_dev = Q_f32 if use_f32 else Q_f64
            if rows <= chunk_rows:
                a_t = torch.as_tensor(np.ascontiguousarray(flat), dtype=dt_t, device=accel_dev)
                out_t = a_t @ q_dev
                abs_t = out_t.abs()
                out_t = torch.where(
                    abs_t < (2.0**-24) * abs_t.amax(dim=-1, keepdim=True),
                    torch.zeros_like(out_t),
                    out_t,
                )
                return out_t.to(torch.float32).cpu().numpy().reshape(orig_shape)
            out = np.empty((rows, lst.d), dtype=np.float32)
            for i in range(0, rows, chunk_rows):
                j = min(i + chunk_rows, rows)
                a_t = torch.as_tensor(np.ascontiguousarray(flat[i:j]), dtype=dt_t, device=accel_dev)
                out_t = a_t @ q_dev
                abs_t = out_t.abs()
                out_t = torch.where(
                    abs_t < (2.0**-24) * abs_t.amax(dim=-1, keepdim=True),
                    torch.zeros_like(out_t),
                    out_t,
                )
                out[i:j] = out_t.to(torch.float32).cpu().numpy()
            return out.reshape(orig_shape)
        if rows <= chunk_rows:
            return _rotate(a, Q, is_eye=False).astype(np.float32)
        out = np.empty((rows, lst.d), dtype=np.float32)
        for i in range(0, rows, chunk_rows):
            j = min(i + chunk_rows, rows)
            out[i:j] = _rotate(flat[i:j], Q, is_eye=False).astype(np.float32)
        return out.reshape(orig_shape)

    def rot_r(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        return None if rt is None else (_rotate(rt[0][None, :], Q, is_eye=False)[0].astype(np.float32), rt[1].copy())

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
            attn_router=rot_r(ly.attn_router),
            mlp_router=rot_r(ly.mlp_router),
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
        pos=None if lst.pos is None else rot(lst.pos),
        layers=new_layers,
        reads=rot(lst.reads),
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else rot(lst.val_bias[None, :])[0],
        routing_block_size=lst.routing_block_size,
        readout_router=rot_r(lst.readout_router),
        kda_decay_lower_bound=lst.kda_decay_lower_bound,
        kda_safe_gate=lst.kda_safe_gate,
    )
