"""Unit-by-unit etaoin interpreter, intervention resumption, and device-resident weight caching.

Re-exported from `tga_algzoo.asm` for backwards compatibility. Uses shared bGDN kernels from
`tga_algzoo.gdn_ops` (automatically dispatching to FLA / WY / sequential recurrence and fused
causal conv on CUDA, MPS, and CPU) and Flash SDPA on CUDA when running in BF16/FP16.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from .gdn_ops import (
    causal_depthwise_conv,
    causal_mask,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    l2norm,
)
from .models import MixerType
from .runtime import configure_cuda_backend

if TYPE_CHECKING:
    from .asm import Layer, Listing

EPS = 1e-6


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
        k_n, q_n, a_n, b_n, ov_n, m_n = _layer_names(l, ly.mixer, ly.heads, ly.head_dim, ly.mlp.shape[0])
        out.extend(k_n)
        out.extend(a_n)
        out.extend(b_n)
        out.extend(q_n)
        out.extend(ov_n)
        out.extend(m_n)
    return out


def _route_bank(sources: list[torch.Tensor], query: torch.Tensor, bias: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Single-head softmax routing over a banked list of `[B, T, d]` residual sources."""
    values = torch.stack(sources, dim=0)  # [N, B, T, d]
    acc_dt = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    v_acc = values.to(acc_dt)
    dots = (v_acc * query.to(acc_dt)).sum(dim=-1)  # [N, B, T]
    inv_rms = torch.rsqrt(v_acc.square().mean(dim=-1) + eps)
    weights = (dots * inv_rms + bias.to(acc_dt)[:, None, None]).softmax(dim=0)
    return (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=0)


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


# --- prepared device-resident listing cache ------------------------------------------------------

@dataclass
class PreparedLayer:
    """Pre-uploaded `(device, dtype)` weights and structural liveness masks for one layer."""

    mixer: MixerType
    mixer_alive: bool
    live_heads: tuple[int, ...]
    # Full-shape tensors (used by full interpret / interventions; None when prepared with logits_only=True)
    B: torch.Tensor | None = None
    W_qg: torch.Tensor | None = None       # btga: [2*HD, d]
    W_kv: torch.Tensor | None = None       # btga: [2*HD, d]
    gamma: torch.Tensor | None = None      # btga: [H, D]
    W_all: torch.Tensor | None = None      # bgdn: [3*HD + 2*H, d]
    W_g: torch.Tensor | None = None        # bgdn: [HD, d]
    q_conv: torch.Tensor | None = None     # bgdn: [HD, K]
    k_conv: torch.Tensor | None = None     # bgdn: [HD, K]
    v_conv: torch.Tensor | None = None     # bgdn: [HD, K]
    qkv_conv: torch.Tensor | None = None   # bgdn: [3*HD, K] fused
    A_log: torch.Tensor | None = None      # bgdn: [H]
    dt_bias_1d: torch.Tensor | None = None  # bgdn: [H]
    Wo: torch.Tensor | None = None         # [HD, d]
    # Compacted live-only tensors (used by logits_only fast path)
    all_uniform: bool = False              # btga: all live heads have zero Q or zero K
    live_k_cols: tuple[int, ...] = ()
    live_q_cols: tuple[int, ...] = ()
    live_ov_cols: tuple[int, ...] = ()
    B_sub: torch.Tensor | None = None      # btga: [Hl, Ql, Kl] or bgdn: [Hl, D, D]
    gamma_sub: torch.Tensor | None = None  # btga: [Hl, Ql]
    W_q_sub: torch.Tensor | None = None    # btga: [Hl*Ql, d]
    W_k_sub: torch.Tensor | None = None    # btga: [Hl*Kl, d]
    W_g_sub: torch.Tensor | None = None    # btga: [Hl*Ol, d] or bgdn: [Hl*D, d]
    W_v_sub: torch.Tensor | None = None    # btga: [Hl*Ol, d]
    Wo_sub: torch.Tensor | None = None     # btga: [Hl*Ol, d] or bgdn: [Hl*D, d]
    W_all_sub: torch.Tensor | None = None  # bgdn: [3*Hl*D + 2*Hl, d]
    qkv_conv_sub: torch.Tensor | None = None
    A_log_sub: torch.Tensor | None = None  # bgdn: [Hl]
    dt_bias_sub: torch.Tensor | None = None  # bgdn: [Hl]
    # MLP
    mlp_alive: bool = False
    live_mlp: tuple[int, ...] = ()
    W_mlp_gu: torch.Tensor | None = None      # [2*M, d]
    W_mlp_d: torch.Tensor | None = None       # [M, d]
    W_mlp_gu_sub: torch.Tensor | None = None  # [2*Ml, d]
    W_mlp_d_sub: torch.Tensor | None = None   # [Ml, d]
    attn_router_q: torch.Tensor | None = None
    attn_router_b: torch.Tensor | None = None
    mlp_router_q: torch.Tensor | None = None
    mlp_router_b: torch.Tensor | None = None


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
    readout_router_q: torch.Tensor | None = None
    readout_router_b: torch.Tensor | None = None

    def with_layer(
        self,
        l: int,
        ly: Layer,
        lst: Listing,
        *,
        part: str = "both",
        logits_only: bool = False,
    ) -> PreparedListing:
        """Return a shallow copy with only layer `l` (or its `attn`/`mlp` half) re-prepared."""
        new_layers = list(self.layers)
        old_pl = self.layers[l]
        new_layers[l] = prepare_layer(
            ly,
            lst.d,
            lst.conv_size,
            self.device,
            self.dtype,
            logits_only=logits_only,
            reuse_attn=old_pl if part == "mlp" else None,
            reuse_mlp=old_pl if part == "attn" else None,
        )
        return PreparedListing(
            device=self.device,
            dtype=self.dtype,
            embed=self.embed,
            val_bias=self.val_bias,
            pos=self.pos,
            reads=self.reads,
            layers=new_layers,
            readout_router_q=self.readout_router_q,
            readout_router_b=self.readout_router_b,
        )


def _to_tensor(a: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.ascontiguousarray(a)
    if device.type != "cpu" and arr.dtype == np.float32 and dtype in (torch.bfloat16, torch.float16):
        return torch.from_numpy(arr).to(device=device, dtype=dtype)
    return torch.as_tensor(arr, dtype=dtype, device=device)


def prepare_layer(
    ly: Layer,
    d: int,
    conv_size: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    logits_only: bool = False,
    reuse_attn: PreparedLayer | None = None,
    reuse_mlp: PreparedLayer | None = None,
) -> PreparedLayer:
    H, D = ly.q.shape[:2]
    M = ly.mlp.shape[0]
    HD = H * D
    T_ = lambda a: _to_tensor(a, device, dtype)

    if reuse_attn is not None:
        pl = PreparedLayer(
            mixer=reuse_attn.mixer,
            mixer_alive=reuse_attn.mixer_alive,
            live_heads=reuse_attn.live_heads,
            B=reuse_attn.B,
            W_qg=reuse_attn.W_qg,
            W_kv=reuse_attn.W_kv,
            gamma=reuse_attn.gamma,
            W_all=reuse_attn.W_all,
            W_g=reuse_attn.W_g,
            q_conv=reuse_attn.q_conv,
            k_conv=reuse_attn.k_conv,
            v_conv=reuse_attn.v_conv,
            qkv_conv=reuse_attn.qkv_conv,
            A_log=reuse_attn.A_log,
            dt_bias_1d=reuse_attn.dt_bias_1d,
            Wo=reuse_attn.Wo,
            all_uniform=reuse_attn.all_uniform,
            live_k_cols=reuse_attn.live_k_cols,
            live_q_cols=reuse_attn.live_q_cols,
            live_ov_cols=reuse_attn.live_ov_cols,
            B_sub=reuse_attn.B_sub,
            gamma_sub=reuse_attn.gamma_sub,
            W_q_sub=reuse_attn.W_q_sub,
            W_k_sub=reuse_attn.W_k_sub,
            W_g_sub=reuse_attn.W_g_sub,
            W_v_sub=reuse_attn.W_v_sub,
            Wo_sub=reuse_attn.Wo_sub,
            W_all_sub=reuse_attn.W_all_sub,
            qkv_conv_sub=reuse_attn.qkv_conv_sub,
            A_log_sub=reuse_attn.A_log_sub,
            dt_bias_sub=reuse_attn.dt_bias_sub,
        )
    else:
        ov_w_any = ly.ov[:, :, 2].any(axis=-1)  # [H, D]
        live_heads = tuple(int(h) for h in np.flatnonzero(ov_w_any.any(axis=-1)).tolist())
        mixer_alive = len(live_heads) > 0
        B_t = None if logits_only else T_(ly.B)

        pl = PreparedLayer(mixer=ly.mixer, mixer_alive=mixer_alive, live_heads=live_heads, B=B_t)
        if mixer_alive:
            lh = list(live_heads)
            Hl = len(lh)
            if not logits_only:
                pl.Wo = T_(ly.ov[:, :, 2].reshape(HD, d))
            if ly.mixer == "btga":
                if not logits_only:
                    pl.W_qg = T_(np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0))
                    pl.W_kv = T_(np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0))
                    pl.gamma = T_(ly.gamma)

                live_ov = tuple(int(c) for c in np.flatnonzero(ov_w_any[lh].any(axis=0)).tolist())
                pl.live_ov_cols = live_ov
                q_lh_any = ly.q[lh].any(axis=-1)  # [Hl, D]
                k_lh_any = ly.k[lh].any(axis=-1)  # [Hl, D]
                all_uniform = bool(np.all((~q_lh_any.any(axis=-1)) | (~k_lh_any.any(axis=-1))))
                pl.all_uniform = all_uniform

                ov_l = ly.ov[lh][:, list(live_ov)]  # [Hl, Ol, 3, d]
                Ol = len(live_ov)
                pl.W_g_sub = T_(ov_l[:, :, 0].reshape(Hl * Ol, d))
                pl.W_v_sub = T_(ov_l[:, :, 1].reshape(Hl * Ol, d))
                pl.Wo_sub = T_(ov_l[:, :, 2].reshape(Hl * Ol, d))
                if not all_uniform:
                    live_q = tuple(int(c) for c in np.flatnonzero(q_lh_any.any(axis=0)).tolist())
                    live_k = tuple(int(c) for c in np.flatnonzero(k_lh_any.any(axis=0)).tolist())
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
                gate_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                if not logits_only:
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
                    pl.A_log = _to_tensor(ly.A_log, device, gate_dt)
                    pl.dt_bias_1d = _to_tensor(ly.dt_bias, device, gate_dt)

                if Hl < H or logits_only:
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
                    pl.qkv_conv_sub = T_(
                        np.concatenate(
                            [
                                ly.q_conv[lh].reshape(HlD, conv_size),
                                ly.k_conv[lh].reshape(HlD, conv_size),
                                ly.v_conv[lh].reshape(HlD, conv_size),
                            ],
                            axis=0,
                        )
                    )
                    pl.A_log_sub = _to_tensor(ly.A_log[lh], device, gate_dt)
                    pl.dt_bias_sub = _to_tensor(ly.dt_bias[lh], device, gate_dt)
                else:
                    pl.W_all_sub = pl.W_all
                    pl.W_g_sub = pl.W_g
                    pl.Wo_sub = pl.Wo
                    pl.B_sub = pl.B
                    pl.qkv_conv_sub = pl.qkv_conv
                    pl.A_log_sub = pl.A_log
                    pl.dt_bias_sub = pl.dt_bias_1d

    if reuse_mlp is not None:
        pl.mlp_alive = reuse_mlp.mlp_alive
        pl.live_mlp = reuse_mlp.live_mlp
        pl.W_mlp_gu = reuse_mlp.W_mlp_gu
        pl.W_mlp_d = reuse_mlp.W_mlp_d
        pl.W_mlp_gu_sub = reuse_mlp.W_mlp_gu_sub
        pl.W_mlp_d_sub = reuse_mlp.W_mlp_d_sub
    elif M > 0:
        live_mlp = tuple(int(u) for u in np.flatnonzero(ly.mlp[:, 2].any(axis=-1)).tolist())
        pl.live_mlp = live_mlp
        pl.mlp_alive = len(live_mlp) > 0
        if pl.mlp_alive:
            if not logits_only:
                pl.W_mlp_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
                pl.W_mlp_d = T_(ly.mlp[:, 2])
            if len(live_mlp) < M or logits_only:
                lm = list(live_mlp)
                pl.W_mlp_gu_sub = T_(ly.mlp[lm, :2].transpose(1, 0, 2).reshape(2 * len(lm), d))
                pl.W_mlp_d_sub = T_(ly.mlp[lm, 2])
            else:
                pl.W_mlp_gu_sub = pl.W_mlp_gu
                pl.W_mlp_d_sub = pl.W_mlp_d
    rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    if ly.attn_router is not None:
        pl.attn_router_q = _to_tensor(ly.attn_router[0], device, dtype)
        pl.attn_router_b = _to_tensor(ly.attn_router[1], device, rt_b_dt)
    if ly.mlp_router is not None:
        pl.mlp_router_q = _to_tensor(ly.mlp_router[0], device, dtype)
        pl.mlp_router_b = _to_tensor(ly.mlp_router[1], device, rt_b_dt)
    return pl


def prepare_listing(
    lst: Listing,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    *,
    logits_only: bool = False,
) -> PreparedListing:
    """Pre-upload all listing arrays to `(device, dtype)` once for fast repeated `interpret` calls."""
    dev = torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    if dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    T_ = lambda a: _to_tensor(a, dev, dtype)
    rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    return PreparedListing(
        device=dev,
        dtype=dtype,
        embed=T_(lst.embed),
        val_bias=None if lst.val_bias is None else T_(lst.val_bias),
        pos=T_(lst.pos) if lst.pos_embed else None,
        reads=T_(lst.reads),
        layers=[prepare_layer(ly, lst.d, lst.conv_size, dev, dtype, logits_only=logits_only) for ly in lst.layers],
        readout_router_q=None if lst.readout_router is None else T_(lst.readout_router[0]),
        readout_router_b=None if lst.readout_router is None else _to_tensor(lst.readout_router[1], dev, rt_b_dt),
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
    slot_mask: torch.Tensor | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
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
      - `r_init`: explicit starting residual at `start_site` (used by `unit_graph` rank-1 deltas).
      - `logits_only=True`: fast path skipping Lazy unit/write deferral and dead sublayers/heads.
      - `prepared`: optional `PreparedListing` with tensors already resident on `(device, dtype)`.
    """
    ablate = ablate or {}
    patch = patch or {}
    block = block or {}
    patch_B = patch_B or {}
    patch_route = patch_route or {}
    if inject_resid:
        base = None

    if prepared is not None:
        dev = prepared.device
        dtype = prepared.dtype
    else:
        dev = x.device if device is None else torch.device(device)
        if dev.type == "cuda":
            configure_cuda_backend(dev)
        if dtype is None:
            dtype = torch.float32 if dev.type == "mps" else torch.float64
        elif dev.type == "mps" and dtype == torch.float64:
            dtype = torch.float32

    if x.device != dev:
        x = x.to(dev)

    T_ = lambda a: _to_tensor(a, dev, dtype)
    B, T = x.shape
    d, M, L = lst.d, lst.mlp_dim, lst.n_layers
    last = lst.readout == "last"
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    start = 0
    if use_br:
        if r_init is not None:
            raise ValueError("r_init is unsupported for listings with block-routing")
        base = None
    order = _site_order(L, M)
    if not use_br:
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
        if slot_mask is not None:
            r = r * slot_mask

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

    def ablated(name: str, shape: tuple, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        tdt = dtype if target_dtype is None else target_dtype
        v = ablate[name]
        vt = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=tdt, device=dev)
        if vt.device != dev or vt.dtype != tdt:
            vt = vt.to(device=dev, dtype=tdt)
        return vt.expand(shape).clone()

    cmask = causal_mask(T, dev) if lst.causal else None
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

    bank_sources: list[torch.Tensor] = [r] if use_br else []
    cell_partial: torch.Tensor | None = None

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        HD = H * D
        M_l = ly.mlp.shape[0]
        pl = prepared.layers[l] if prepared is not None else None
        k_names, q_names, a_names, b_names, ov_names, mlp_names = _layer_names(l, ly.mixer, H, D, M_l)
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        opens = use_br and (l % K_br == 0)
        rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        if use_br:
            attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
            if ly.attn_router is not None:
                rq = pl.attn_router_q if (pl is not None and pl.attn_router_q is not None) else T_(ly.attn_router[0])
                rb = pl.attn_router_b if (pl is not None and pl.attn_router_b is not None) else _to_tensor(ly.attn_router[1], dev, rt_b_dt)
                r = _route_bank(attn_srcs, rq, rb)
            else:
                r = sum(attn_srcs[1:], attn_srcs[0])

        r_attn_in = r
        attn_write_br: torch.Tensor | None = None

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
                pl_eff = pl if pl is not None else prepare_layer(ly, d, lst.conv_size, dev, dtype, logits_only=True)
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
                        if (
                            dev.type == "cuda"
                            and dtype in (torch.bfloat16, torch.float16)
                            and not is_last_only
                            and Kl == Ol
                            and T >= 32
                        ):
                            o = F.scaled_dot_product_attention(
                                q_h,
                                k.transpose(1, 2),
                                v.transpose(1, 2),
                                is_causal=lst.causal,
                                scale=1.0 / math.sqrt(D),
                            ).transpose(1, 2)
                        else:
                            scores = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                            if lst.causal:
                                scores = scores.masked_fill(cmask[at], float("-inf"))
                            A = scores.softmax(-1)
                            o = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2)
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, Hl * Ol)
                    attn_write_br = act @ pl_eff.Wo_sub
                    if slot_mask is not None:
                        attn_write_br = attn_write_br * slot_mask
                    r = r[:, at] + attn_write_br
                    if slot_mask is not None:
                        r = r * slot_mask
                else:  # bgdn
                    HlD = Hl * D
                    all_lin = nr @ pl_eff.W_all_sub.T
                    qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    g_pre = nr[:, at] @ pl_eff.W_g_sub.T
                    q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                        qkv_lin, pl_eff.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS
                    )
                    q = q_full[:, at]
                    decay = gdn_decay(raw_a, pl_eff.A_log_sub, pl_eff.dt_bias_sub)
                    beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
                    q_h = torch.matmul(q.transpose(1, 2), pl_eff.B_sub.to(q.dtype)) * (D**-0.5)
                    out_raw, _ = gdn_recurrence(
                        q_h,
                        k.transpose(1, 2),
                        v_act.transpose(1, 2),
                        None,
                        beta.transpose(1, 2),
                        decay_h=decay.transpose(1, 2),
                        b_logits=raw_b,
                        raw_decay=raw_a,
                        A_log=pl_eff.A_log_sub,
                        dt_bias=pl_eff.dt_bias_sub,
                        last_only=is_last_only,
                    )
                    o = F.rms_norm(out_raw, (D,), None, EPS).to(dtype)
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HlD)
                    attn_write_br = act @ pl_eff.Wo_sub
                    if slot_mask is not None:
                        attn_write_br = attn_write_br * slot_mask
                    r = r[:, at] + attn_write_br
                    if slot_mask is not None:
                        r = r * slot_mask
            else:
                nr = norm(r)
                B_mat = (
                    pl.B.clone()
                    if (pl is not None and pl.B is not None and patch_B)
                    else (pl.B if (pl is not None and pl.B is not None) else T_(ly.B))
                )
                if patch_B:
                    if pl is None or pl.B is None:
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
                        scores = scores.masked_fill(cmask[at], float("-inf"))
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
                    attn_write_br = write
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
                    gate_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                    A_log_t = pl.A_log if (pl is not None and pl.A_log is not None) else _to_tensor(ly.A_log, dev, gate_dt)
                    dt_b_t = pl.dt_bias_1d if (pl is not None and pl.dt_bias_1d is not None) else _to_tensor(ly.dt_bias, dev, gate_dt)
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

                    q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                        qkv_lin, qkv_conv_t, n_heads=H, head_dim=D, eps=EPS
                    )
                    q = q_full[:, at].clone() if ablate else q_full[:, at]
                    if ablate:
                        k = k.clone()

                    decay = gdn_decay(raw_a, A_log_t, dt_b_t)
                    alpha = decay.exp()
                    beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)

                    alpha_ablated = False
                    beta_ablated = False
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
                                alpha[:, :, h] = ablated(name, (B, T), target_dtype=alpha.dtype)
                                alpha_ablated = True
                        for h, name in enumerate(b_names):
                            if name in ablate:
                                beta[:, :, h] = ablated(name, (B, T), target_dtype=beta.dtype)
                                beta_ablated = True

                    q_routed_h = torch.matmul(q.transpose(1, 2), B_mat.to(q.dtype))
                    q_routed = q_routed_h.transpose(1, 2)
                    q_h = q_routed_h * (D**-0.5)
                    out_raw, _ = gdn_recurrence(
                        q_h,
                        k.transpose(1, 2),
                        v_act.transpose(1, 2),
                        alpha.transpose(1, 2),
                        beta.transpose(1, 2),
                        decay_h=None if alpha_ablated else decay.transpose(1, 2),
                        b_logits=None if beta_ablated else raw_b,
                        raw_decay=None if alpha_ablated else raw_a,
                        A_log=None if alpha_ablated else A_log_t,
                        dt_bias=None if alpha_ablated else dt_b_t,
                        last_only=is_last_only,
                    )
                    o = F.rms_norm(out_raw, (D,), None, EPS).to(dtype)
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
                    attn_write_br = write
                    r = r[:, at] + write

        if inject_resid and (l, "attn") in inject_resid:
            inj_a = inject_resid[(l, "attn")]
            if inj_a.device != dev or inj_a.dtype != dtype:
                inj_a = inj_a.to(device=dev, dtype=dtype)
            if inj_a.shape[1] != Tq and Tq == 1:
                inj_a = inj_a[:, -1:]
            attn_write_br = inj_a if attn_write_br is None else (attn_write_br + inj_a)
            if not use_br:
                r = r + inj_a

        if use_br:
            aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r_attn_in[:, at])
            cell_partial = aw if opens else cell_partial[:, at] + aw
            mlp_srcs = [*[s[:, at] for s in bank_sources], cell_partial]
            if ly.mlp_router is not None:
                rq = pl.mlp_router_q if (pl is not None and pl.mlp_router_q is not None) else T_(ly.mlp_router[0])
                rb = pl.mlp_router_b if (pl is not None and pl.mlp_router_b is not None) else _to_tensor(ly.mlp_router[1], dev, rt_b_dt)
                r = _route_bank(mlp_srcs, rq, rb)
            else:
                r = sum(mlp_srcs[1:], mlp_srcs[0])

        mlp_write_br: torch.Tensor | None = None
        if M_l:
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
                if not (logits_only and not mlp_alive):
                    if logits_only and l not in iv_mlp_layers:
                        pl_eff = pl if pl is not None else prepare_layer(ly, d, lst.conv_size, dev, dtype, logits_only=True)
                        Ml = len(pl_eff.live_mlp)
                        gate, up = (norm(r) @ pl_eff.W_mlp_gu_sub.T).split(Ml, -1)
                        mlp_write_br = (F.silu(gate) * up) @ pl_eff.W_mlp_d_sub
                        if slot_mask is not None:
                            mlp_write_br = mlp_write_br * slot_mask
                        r = r + mlp_write_br
                        if slot_mask is not None:
                            r = r * slot_mask
                    else:
                        W = pl.W_mlp_gu if (pl is not None and pl.W_mlp_gu is not None) else T_(
                            ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M_l, d)
                        )
                        Wd = pl.W_mlp_d if (pl is not None and pl.W_mlp_d is not None) else T_(ly.mlp[:, 2])
                        gate, up = reads(r, norm(r), W, [(mlp_names, "gate"), (mlp_names, "up")], at).split(M_l, -1)
                        act = F.silu(gate) * up
                        if ablate:
                            for u, name in enumerate(mlp_names):
                                if name in ablate:
                                    act[..., u] = ablated(name, (B, Tq))
                        write = act @ Wd
                        mlp_write_br = write
                        if not logits_only:
                            for u, name in enumerate(mlp_names):
                                run.units.defer(name, _column, act, u)
                                run.writes.defer(name, _write, act, Wd, u)
                            run.layers[l].update({"mlp": act, "mlp write": write})
                        r = r + write

        if inject_resid and (l, "mlp") in inject_resid:
            inj_m = inject_resid[(l, "mlp")]
            if inj_m.device != dev or inj_m.dtype != dtype:
                inj_m = inj_m.to(device=dev, dtype=dtype)
            if inj_m.shape[1] != Tq and Tq == 1:
                inj_m = inj_m[:, -1:]
            mlp_write_br = inj_m if mlp_write_br is None else (mlp_write_br + inj_m)
            r = r + inj_m

        if use_br:
            if mlp_write_br is not None:
                cell_partial = cell_partial + mlp_write_br
            if (l + 1) % K_br == 0 or l == L - 1:
                bank_sources.append(cell_partial)
                cell_partial = None

    if use_br:
        at_f = slice(-1, None) if last else every
        final_srcs = [s[:, at_f] if s.shape[1] > 1 and at_f != every else s for s in bank_sources]
        if lst.readout_router is not None:
            rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            rq = prepared.readout_router_q if (prepared is not None and prepared.readout_router_q is not None) else T_(lst.readout_router[0])
            rb = prepared.readout_router_b if (prepared is not None and prepared.readout_router_b is not None) else _to_tensor(lst.readout_router[1], dev, rt_b_dt)
            r = _route_bank(final_srcs, rq, rb)
        else:
            r = sum(final_srcs[1:], final_srcs[0])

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
    unit_set = set(units) if units is not None else None
    dev = run.logits.device if run.logits is not None else torch.device("cpu")
    dtype = run.logits.dtype if run.logits is not None else torch.float64
    for l, ly in enumerate(lst.layers):
        H, D, M = ly.heads, ly.head_dim, ly.mlp.shape[0]
        ov_act = run.layers[l]["ov"]
        ov_mu = ov_act.mean(0)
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
            m_act = run.layers[l]["mlp"]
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
