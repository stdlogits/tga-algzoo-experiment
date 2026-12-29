"""Unit-by-unit etaoin interpreter, intervention resumption, and device-resident weight caching.

Re-exported from `tga_algzoo.asm` for backwards compatibility. Uses shared bGDN kernels from
`tga_algzoo.gdn_ops` (automatically dispatching to FLA / WY / sequential recurrence and fused
causal conv on CUDA, MPS, and CPU) and Flash SDPA on CUDA when running in BF16/FP16.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from sprout.gdn_ops import (
    causal_depthwise_conv,
    causal_mask,
    fla_gdn_recurrence,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    l2norm,
    should_use_fla_gdn,
)
from sprout.kda_ops import (
    fla_kda_recurrence,
    kda_decay,
    kda_recurrence,
    should_use_fla_kda,
)
from tga_algzoo.models.arch import MixerType
from tga_algzoo.runtime import configure_cuda_backend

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
    if mixer == "bgdn":
        a_names = [f"L{l} ALPHA {h}" for h in range(H)]
    elif mixer == "bkda":
        a_names = [f"L{l} ALPHA {h}.{c}" for h in range(H) for c in range(D)]
    else:
        a_names = []
    b_names = [f"L{l} BETA {h}" for h in range(H)] if mixer in ("bgdn", "bkda") else []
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


def _route_bank(
    sources: list[torch.Tensor],
    query: torch.Tensor,
    bias: torch.Tensor,
    eps: float = EPS,
    *,
    cached: (
        tuple[list[torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, int, int]
        | None
    ) = None,
    extra: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-head softmax routing over a banked list of `[B, T, d]` residual sources.

    Fast path: `cached=(inv_list,)` caches only `[B, T]` FP32 `inv_rms` per bank (~1 MiB at 300M)
    and computes `(s_k @ q) * inv_k` + in-place `addcmul_` without stacking `[B, T, N_b, d]` banks.
    """
    if cached is not None:
        if len(cached) == 1:
            (inv_list,) = cached
            out_dt = sources[0].dtype
            acc_dt = inv_list[0].dtype
            q_acc = query if query.dtype == acc_dt else query.to(acc_dt)
            b_acc = bias if bias.dtype == acc_dt else bias.to(acc_dt)
            n_src = len(sources) + (1 if extra is not None else 0)
            B_c, T_c, _ = sources[0].shape
            logits = torch.empty((B_c, T_c, n_src), dtype=acc_dt, device=sources[0].device)
            for k_i, (s_k, inv_k) in enumerate(zip(sources, inv_list)):
                s_acc = s_k if s_k.dtype == acc_dt else s_k.to(acc_dt)
                logits[..., k_i] = torch.matmul(s_acc, q_acc) * inv_k
            if extra is not None:
                e_acc = extra if extra.dtype == acc_dt else extra.to(acc_dt)
                e_inv = torch.rsqrt(e_acc.square().mean(dim=-1) + eps)
                logits[..., -1] = torch.matmul(e_acc, q_acc) * e_inv
            w = (logits + b_acc).softmax(dim=-1)
            if w.dtype != out_dt:
                w = w.to(out_dt)
            out = sources[0] * w[..., 0:1]
            for k_i in range(1, len(sources)):
                out.addcmul_(sources[k_i], w[..., k_i : k_i + 1])
            if extra is not None:
                out.addcmul_(extra, w[..., -1:])
            return out

        if len(cached) == 4:
            vals_btnd, normed_btnd, B_c, T_c = cached
            d_c = vals_btnd.shape[-1]
            acc_dt = normed_btnd.dtype
            q_acc = query if query.dtype == acc_dt else query.to(acc_dt)
            b_acc = bias if bias.dtype == acc_dt else bias.to(acc_dt)
            logits_bank = torch.matmul(normed_btnd, q_acc)  # [B*T, N_bank]
            if extra is not None:
                e_flat = extra.reshape(B_c * T_c, d_c)
                e_acc = e_flat if e_flat.dtype == acc_dt else e_flat.to(acc_dt)
                e_inv = torch.rsqrt(e_acc.square().mean(dim=-1) + eps)
                e_logit = torch.matmul(e_acc, q_acc) * e_inv  # [B*T]
                logits = torch.cat((logits_bank, e_logit.unsqueeze(-1)), dim=-1)
                w = (logits + b_acc).softmax(dim=-1)
                if w.dtype != vals_btnd.dtype:
                    w = w.to(vals_btnd.dtype)
                out = torch.bmm(w[:, :-1].unsqueeze(1), vals_btnd).squeeze(1)
                out.addcmul_(w[:, -1:], e_flat)
                return out.view(B_c, T_c, d_c)
            w = (logits_bank + b_acc).softmax(dim=-1)
            if w.dtype != vals_btnd.dtype:
                w = w.to(vals_btnd.dtype)
            return torch.bmm(w.unsqueeze(1), vals_btnd).squeeze(1).view(B_c, T_c, d_c)

        if len(cached) == 2:
            vals_st, normed_st = cached
            acc_dt = normed_st.dtype
            q_acc = query if query.dtype == acc_dt else query.to(acc_dt)
            logits_bank = torch.matmul(normed_st, q_acc)  # [N_bank, B, T]
        else:
            vals_st, acc_st, inv_st = cached
            acc_dt = acc_st.dtype
            q_acc = query if query.dtype == acc_dt else query.to(acc_dt)
            logits_bank = torch.matmul(acc_st, q_acc) * inv_st  # [N_bank, B, T]
        b_acc = bias if bias.dtype == acc_dt else bias.to(acc_dt)
        N_b, B_c, T_c, d_c = vals_st.shape
        vals_btnd = vals_st.permute(1, 2, 0, 3).contiguous().view(B_c * T_c, N_b, d_c)
        if extra is not None:
            e_acc = extra if extra.dtype == acc_dt else extra.to(acc_dt)
            e_inv = torch.rsqrt(e_acc.square().mean(dim=-1) + eps)
            e_logit = torch.matmul(e_acc, q_acc) * e_inv
            logits = torch.cat((logits_bank, e_logit.unsqueeze(0)), dim=0)
            w_nbt = (logits + b_acc[:, None, None]).softmax(dim=0)
            if w_nbt.dtype != vals_st.dtype:
                w_nbt = w_nbt.to(vals_st.dtype)
            w_bt = w_nbt[:-1].permute(1, 2, 0).reshape(B_c * T_c, 1, N_b)
            out = torch.bmm(w_bt, vals_btnd).squeeze(1).view(B_c, T_c, d_c)
            out.addcmul_(w_nbt[-1].unsqueeze(-1), extra)
            return out
        w_nbt = (logits_bank + b_acc[:, None, None]).softmax(dim=0)
        if w_nbt.dtype != vals_st.dtype:
            w_nbt = w_nbt.to(vals_st.dtype)
        w_bt = w_nbt.permute(1, 2, 0).reshape(B_c * T_c, 1, N_b)
        return torch.bmm(w_bt, vals_btnd).squeeze(1).view(B_c, T_c, d_c)

    values = torch.stack(sources, dim=-2)  # [B, T, N, d]
    B_s, T_s, N_s, d_s = values.shape
    vals_btnd = values.reshape(B_s * T_s, N_s, d_s)
    acc_dt = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    v_acc = vals_btnd if vals_btnd.dtype == acc_dt else vals_btnd.to(acc_dt)
    q_acc = query if query.dtype == acc_dt else query.to(acc_dt)
    b_acc = bias if bias.dtype == acc_dt else bias.to(acc_dt)
    dots = torch.matmul(v_acc, q_acc)  # [B*T, N]
    inv_rms = torch.rsqrt(v_acc.square().mean(dim=-1) + eps)
    w = (dots * inv_rms + b_acc).softmax(dim=-1)
    if w.dtype != vals_btnd.dtype:
        w = w.to(vals_btnd.dtype)
    return torch.bmm(w.unsqueeze(1), vals_btnd).squeeze(1).view(B_s, T_s, d_s)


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
    br_banks: dict[int, torch.Tensor] = field(default_factory=dict)
    br_state: dict[str, tuple[int, torch.Tensor | None]] = field(default_factory=dict)


def _same(a, b) -> bool:
    if a is b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b if isinstance(a, (int, float, str, bool)) and type(a) is type(b) else False


def _same_slot_mask(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is b
    if a is b:
        return True
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return bool(torch.equal(a, b))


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
    inject_resid: dict,
    base: Run,
    slot_mask: torch.Tensor | None = None,
) -> int | None:
    """The first site whose interventions differ from base's run, or None if resume is disabled."""
    blst, bx, bdtype, bdev, bablate, bpatch, bblock, bpatch_B, bpatch_route, binject = base.setup[:10]
    bslot = base.setup[10] if len(base.setup) >= 11 else None
    if blst is not lst or bx is not x or bdtype != dtype or bdev != device:
        raise ValueError("base must be a run of the same listing on the same inputs")
    if not _same_slot_mask(slot_mask, bslot):
        return None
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
    for key in inject_resid.keys() | binject.keys():
        if not _same(inject_resid.get(key), binject.get(key)):
            l_i, kind_i = key
            site_i = "output" if kind_i == "output" else (f"L{l_i} mlp" if (kind_i == "mlp" and lst.mlp_dim > 0) else f"L{l_i} attn")
            first = min(first, order[site_i])
    return first


def _head_ch(t: torch.Tensor, h: int, c: int) -> torch.Tensor:
    return t[:, :, h, c]


def _head_scalar(t: torch.Tensor, h: int) -> torch.Tensor:
    return t[:, :, h]


def _column(t: torch.Tensor, u: int) -> torch.Tensor:
    return t[..., u]


def _write(act: torch.Tensor, W: torch.Tensor, u: int) -> torch.Tensor:
    return act[..., u, None] * W[u]


def _write_masked(act: torch.Tensor, W: torch.Tensor, u: int, sm: torch.Tensor) -> torch.Tensor:
    return (act[..., u, None] * W[u]) * sm


def _zero_tensor(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype, device=device)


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
    B_is_eye: bool = False                 # True when B_sub equals per-head identity [Hl, D, D]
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
    attn_router_q_acc: torch.Tensor | None = None
    attn_router_b: torch.Tensor | None = None
    mlp_router_q: torch.Tensor | None = None
    mlp_router_q_acc: torch.Tensor | None = None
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
    readout_router_q_acc: torch.Tensor | None = None
    readout_router_b: torch.Tensor | None = None
    _relp_C_U_cache: dict[tuple[int, int, str, str], torch.Tensor] = field(default_factory=dict, repr=False)

    def with_layer(
        self,
        l: int,
        ly: Layer,
        lst: Listing,
        *,
        part: str = "both",
        logits_only: bool = False,
        slim_prep: bool = False,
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
            slim_prep=slim_prep,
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
            readout_router_q_acc=self.readout_router_q_acc,
            readout_router_b=self.readout_router_b,
            _relp_C_U_cache=self._relp_C_U_cache,
        )

    def with_layers(
        self,
        edit_layers: Mapping[int, str] | Iterable[int],
        lst: Listing,
        *,
        logits_only: bool = False,
        slim_prep: bool = False,
    ) -> PreparedListing:
        """Return a shallow copy with multiple layers re-prepared (preserving IO and untouched layers).

        `edit_layers` may be a mapping `{layer_idx: part}` (`"attn"`, `"mlp"`, or `"both"`) or an
        iterable of layer indices (re-preparing `"both"` halves of each).
        """
        new_layers = list(self.layers)
        items = edit_layers.items() if isinstance(edit_layers, Mapping) else ((l, "both") for l in edit_layers)
        for l, part in items:
            old_pl = self.layers[l]
            new_layers[l] = prepare_layer(
                lst.layers[l],
                lst.d,
                lst.conv_size,
                self.device,
                self.dtype,
                logits_only=logits_only,
                slim_prep=slim_prep,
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
            readout_router_q_acc=self.readout_router_q_acc,
            readout_router_b=self.readout_router_b,
            _relp_C_U_cache=self._relp_C_U_cache,
        )

    def with_router(
        self,
        layer_idx: int,
        kind: str,
        router: tuple[np.ndarray, np.ndarray] | None,
    ) -> PreparedListing:
        """Return a shallow copy replacing ONLY layer `layer_idx`'s `attn` or `mlp` router tensors
        (4 KB upload, zero layer weight copies)."""
        if kind not in ("attn", "mlp"):
            raise ValueError(f"kind must be 'attn' or 'mlp', got {kind!r}")
        if router is None:
            rt_q, rt_q_acc, rt_b = None, None, None
        else:
            rt_b_dt = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
            rt_q = _to_tensor(router[0], self.device, self.dtype)
            rt_q_acc = rt_q if self.dtype == rt_b_dt else _to_tensor(router[0], self.device, rt_b_dt)
            rt_b = _to_tensor(router[1], self.device, rt_b_dt)
        new_layers = list(self.layers)
        old_pl = self.layers[layer_idx]
        if kind == "attn":
            new_layers[layer_idx] = replace(
                old_pl, attn_router_q=rt_q, attn_router_q_acc=rt_q_acc, attn_router_b=rt_b
            )
        else:
            new_layers[layer_idx] = replace(
                old_pl, mlp_router_q=rt_q, mlp_router_q_acc=rt_q_acc, mlp_router_b=rt_b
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
            readout_router_q_acc=self.readout_router_q_acc,
            readout_router_b=self.readout_router_b,
            _relp_C_U_cache=self._relp_C_U_cache,
        )

    def with_readout_router(self, rt: tuple[np.ndarray, np.ndarray] | None) -> PreparedListing:
        """Return a shallow copy with only readout router tensors replaced (zero layer re-uploads)."""
        if rt is None:
            rr_q, rr_q_acc, rr_b = None, None, None
        else:
            rt_b_dt = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
            rr_q = _to_tensor(rt[0], self.device, self.dtype)
            rr_q_acc = rr_q if self.dtype == rt_b_dt else _to_tensor(rt[0], self.device, rt_b_dt)
            rr_b = _to_tensor(rt[1], self.device, rt_b_dt)
        return PreparedListing(
            device=self.device,
            dtype=self.dtype,
            embed=self.embed,
            val_bias=self.val_bias,
            pos=self.pos,
            reads=self.reads,
            layers=self.layers,
            readout_router_q=rr_q,
            readout_router_q_acc=rr_q_acc,
            readout_router_b=rr_b,
            _relp_C_U_cache=self._relp_C_U_cache,
        )

    def with_reads(self, reads: np.ndarray | torch.Tensor) -> PreparedListing:
        """Return a shallow copy with only the readout matrix `reads` replaced (zero layer re-uploads)."""
        if isinstance(reads, torch.Tensor):
            reads_t = (
                reads
                if (reads.device == self.device and reads.dtype == self.dtype)
                else reads.to(device=self.device, dtype=self.dtype)
            )
        else:
            reads_t = _to_tensor(reads, self.device, self.dtype)
        return PreparedListing(
            device=self.device,
            dtype=self.dtype,
            embed=self.embed,
            val_bias=self.val_bias,
            pos=self.pos,
            reads=reads_t,
            layers=self.layers,
            readout_router_q=self.readout_router_q,
            readout_router_q_acc=self.readout_router_q_acc,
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
    slim_prep: bool = False,
    reuse_attn: PreparedLayer | None = None,
    reuse_mlp: PreparedLayer | None = None,
) -> PreparedLayer:
    H, D = ly.q.shape[:2]
    M = ly.mlp.shape[0]
    HD = H * D
    T_ = lambda a: _to_tensor(a, device, dtype)
    skip_full = logits_only or slim_prep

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
            B_is_eye=reuse_attn.B_is_eye,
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
        B_t = None if skip_full else T_(ly.B)

        pl = PreparedLayer(mixer=ly.mixer, mixer_alive=mixer_alive, live_heads=live_heads, B=B_t)
        if mixer_alive:
            lh = list(live_heads)
            Hl = len(lh)
            all_h = Hl == H
            if ly.mixer == "btga":
                live_ov = tuple(
                    int(c) for c in np.flatnonzero((ov_w_any if all_h else ov_w_any[lh]).any(axis=0)).tolist()
                )
                pl.live_ov_cols = live_ov
                Ol = len(live_ov)
                all_ov = all_h and (Ol == D)

                q_lh = ly.q if all_h else ly.q[lh]
                k_lh = ly.k if all_h else ly.k[lh]
                q_lh_any = q_lh.any(axis=-1)  # [Hl, D]
                k_lh_any = k_lh.any(axis=-1)  # [Hl, D]
                all_uniform = bool(np.all((~q_lh_any.any(axis=-1)) | (~k_lh_any.any(axis=-1))))
                pl.all_uniform = all_uniform

                live_q = () if all_uniform else tuple(int(c) for c in np.flatnonzero(q_lh_any.any(axis=0)).tolist())
                live_k = () if all_uniform else tuple(int(c) for c in np.flatnonzero(k_lh_any.any(axis=0)).tolist())
                if (not all_uniform) and (not live_q or not live_k):
                    pl.all_uniform = True
                    all_uniform = True
                pl.live_q_cols = live_q
                pl.live_k_cols = live_k
                Ql, Kl = len(live_q), len(live_k)
                all_full_btga = (not all_uniform) and all_ov and Ql == D and Kl == D

                if all_full_btga:
                    # Single fused upload; when slim_prep=True keep only `_sub` views (full attrs stay None).
                    W_qg_t = T_(np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0))
                    W_kv_t = T_(np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0))
                    Wo_t = T_(ly.ov[:, :, 2].reshape(HD, d))
                    gamma_t = T_(ly.gamma)
                    eye_D = np.eye(D, dtype=ly.B.dtype)
                    pl.B_is_eye = bool(np.array_equal(ly.B, np.broadcast_to(eye_D, (H, D, D))))
                    B_full_t = pl.B if pl.B is not None else T_(ly.B)
                    pl.W_q_sub = W_qg_t[:HD]
                    pl.W_g_sub = W_qg_t[HD:]
                    pl.W_k_sub = W_kv_t[:HD]
                    pl.W_v_sub = W_kv_t[HD:]
                    pl.Wo_sub = Wo_t
                    pl.gamma_sub = gamma_t
                    pl.B_sub = B_full_t
                    if not slim_prep:
                        pl.W_qg = W_qg_t
                        pl.W_kv = W_kv_t
                        pl.Wo = Wo_t
                        pl.gamma = gamma_t
                        pl.B = B_full_t
                else:
                    if not skip_full:
                        pl.Wo = T_(ly.ov[:, :, 2].reshape(HD, d))
                        pl.W_qg = T_(np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0))
                        pl.W_kv = T_(np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0))
                        pl.gamma = T_(ly.gamma)
                    if all_ov:
                        if pl.W_qg is not None and pl.W_kv is not None and pl.Wo is not None:
                            pl.W_g_sub = pl.W_qg[HD:]
                            pl.W_v_sub = pl.W_kv[HD:]
                            pl.Wo_sub = pl.Wo
                        else:
                            pl.W_g_sub = T_(ly.ov[:, :, 0].reshape(HD, d))
                            pl.W_v_sub = T_(ly.ov[:, :, 1].reshape(HD, d))
                            pl.Wo_sub = T_(ly.ov[:, :, 2].reshape(HD, d))
                            if not slim_prep:
                                pl.Wo = pl.Wo_sub
                    else:
                        ov_l = ly.ov[:, list(live_ov)] if all_h else ly.ov[lh][:, list(live_ov)]
                        pl.W_g_sub = T_(ov_l[:, :, 0].reshape(Hl * Ol, d))
                        pl.W_v_sub = T_(ov_l[:, :, 1].reshape(Hl * Ol, d))
                        pl.Wo_sub = T_(ov_l[:, :, 2].reshape(Hl * Ol, d))
                    if not all_uniform:
                        if all_h and Ql == D:
                            pl.W_q_sub = pl.W_qg[:HD] if pl.W_qg is not None else T_(ly.q.reshape(HD, d))
                            pl.gamma_sub = pl.gamma if pl.gamma is not None else T_(ly.gamma)
                            if (not slim_prep) and pl.gamma is None:
                                pl.gamma = pl.gamma_sub
                        else:
                            pl.W_q_sub = T_(q_lh[:, list(live_q)].reshape(Hl * Ql, d))
                            pl.gamma_sub = T_((ly.gamma if all_h else ly.gamma[lh])[:, list(live_q)])
                        if all_h and Kl == D:
                            pl.W_k_sub = pl.W_kv[:HD] if pl.W_kv is not None else T_(ly.k.reshape(HD, d))
                        else:
                            pl.W_k_sub = T_(k_lh[:, list(live_k)].reshape(Hl * Kl, d))
                        B_lh = ly.B if all_h else ly.B[lh]
                        if Ql == D and Kl == D:
                            eye_D = np.eye(D, dtype=ly.B.dtype)
                            pl.B_is_eye = bool(np.array_equal(B_lh, np.broadcast_to(eye_D, (Hl, D, D))))
                            if all_h and pl.B is not None:
                                pl.B_sub = pl.B
                            else:
                                pl.B_sub = T_(B_lh)
                                if (not slim_prep) and all_h:
                                    pl.B = pl.B_sub
                        else:
                            pl.B_sub = T_(B_lh[:, list(live_q)][:, :, list(live_k)])
            else:  # bgdn or bkda
                is_kda = ly.mixer == "bkda"
                gate_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                eye_D = np.eye(D, dtype=ly.B.dtype)
                B_lh = ly.B if all_h else ly.B[lh]
                pl.B_is_eye = bool(np.array_equal(B_lh, np.broadcast_to(eye_D, (Hl, D, D))))
                if all_h:
                    # Single upload; when slim_prep=True keep only `_sub` tensors (full attrs stay None).
                    a_flat_full = ly.a_read.reshape(HD, d) if is_kda else ly.a_read
                    W_all_t = T_(
                        np.concatenate(
                            [
                                ly.q.reshape(HD, d),
                                ly.k.reshape(HD, d),
                                ly.ov[:, :, 1].reshape(HD, d),
                                a_flat_full,
                                ly.b_read,
                            ],
                            axis=0,
                        )
                    )
                    W_g_t = T_(ly.ov[:, :, 0].reshape(HD, d))
                    Wo_t = T_(ly.ov[:, :, 2].reshape(HD, d))
                    B_full_t = pl.B if pl.B is not None else T_(ly.B)
                    qkv_conv_t = T_(
                        np.concatenate(
                            [
                                ly.q_conv.reshape(HD, conv_size),
                                ly.k_conv.reshape(HD, conv_size),
                                ly.v_conv.reshape(HD, conv_size),
                            ],
                            axis=0,
                        )
                    )
                    A_log_t = _to_tensor(ly.A_log, device, gate_dt)
                    dt_bias_t = _to_tensor(ly.dt_bias, device, gate_dt)
                    pl.W_all_sub = W_all_t
                    pl.W_g_sub = W_g_t
                    pl.Wo_sub = Wo_t
                    pl.B_sub = B_full_t
                    pl.qkv_conv_sub = qkv_conv_t
                    pl.A_log_sub = A_log_t
                    pl.dt_bias_sub = dt_bias_t
                    if not slim_prep:
                        pl.W_all = W_all_t
                        pl.W_g = W_g_t
                        pl.Wo = Wo_t
                        pl.B = B_full_t
                        pl.qkv_conv = qkv_conv_t
                        pl.A_log = A_log_t
                        pl.dt_bias_1d = dt_bias_t
                else:
                    if not skip_full:
                        a_flat_full = ly.a_read.reshape(HD, d) if is_kda else ly.a_read
                        pl.Wo = T_(ly.ov[:, :, 2].reshape(HD, d))
                        pl.W_all = T_(
                            np.concatenate(
                                [
                                    ly.q.reshape(HD, d),
                                    ly.k.reshape(HD, d),
                                    ly.ov[:, :, 1].reshape(HD, d),
                                    a_flat_full,
                                    ly.b_read,
                                ],
                                axis=0,
                            )
                        )
                        pl.W_g = T_(ly.ov[:, :, 0].reshape(HD, d))
                        pl.qkv_conv = T_(
                            np.concatenate(
                                [
                                    ly.q_conv.reshape(HD, conv_size),
                                    ly.k_conv.reshape(HD, conv_size),
                                    ly.v_conv.reshape(HD, conv_size),
                                ],
                                axis=0,
                            )
                        )
                        pl.A_log = _to_tensor(ly.A_log, device, gate_dt)
                        pl.dt_bias_1d = _to_tensor(ly.dt_bias, device, gate_dt)
                    HlD = Hl * D
                    a_flat_sub = ly.a_read[lh].reshape(HlD, d) if is_kda else ly.a_read[lh]
                    pl.W_all_sub = T_(
                        np.concatenate(
                            [
                                ly.q[lh].reshape(HlD, d),
                                ly.k[lh].reshape(HlD, d),
                                ly.ov[lh, :, 1].reshape(HlD, d),
                                a_flat_sub,
                                ly.b_read[lh],
                            ],
                            axis=0,
                        )
                    )
                    pl.W_g_sub = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                    pl.Wo_sub = T_(ly.ov[lh, :, 2].reshape(HlD, d))
                    pl.B_sub = T_(B_lh)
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
            if len(live_mlp) == M:
                W_gu_t = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
                W_d_t = T_(ly.mlp[:, 2])
                pl.W_mlp_gu_sub = W_gu_t
                pl.W_mlp_d_sub = W_d_t
                if not slim_prep:
                    pl.W_mlp_gu = W_gu_t
                    pl.W_mlp_d = W_d_t
            else:
                if not skip_full:
                    pl.W_mlp_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
                    pl.W_mlp_d = T_(ly.mlp[:, 2])
                lm = list(live_mlp)
                pl.W_mlp_gu_sub = T_(ly.mlp[lm, :2].transpose(1, 0, 2).reshape(2 * len(lm), d))
                pl.W_mlp_d_sub = T_(ly.mlp[lm, 2])
    rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    if ly.attn_router is not None:
        if reuse_attn is not None and reuse_attn.attn_router_q is not None and reuse_attn.attn_router_b is not None:
            pl.attn_router_q = reuse_attn.attn_router_q
            pl.attn_router_q_acc = (
                reuse_attn.attn_router_q_acc
                if reuse_attn.attn_router_q_acc is not None
                else (reuse_attn.attn_router_q if dtype == rt_b_dt else reuse_attn.attn_router_q.to(rt_b_dt))
            )
            pl.attn_router_b = reuse_attn.attn_router_b
        else:
            pl.attn_router_q = _to_tensor(ly.attn_router[0], device, dtype)
            pl.attn_router_q_acc = pl.attn_router_q if dtype == rt_b_dt else _to_tensor(ly.attn_router[0], device, rt_b_dt)
            pl.attn_router_b = _to_tensor(ly.attn_router[1], device, rt_b_dt)
    if ly.mlp_router is not None:
        if reuse_mlp is not None and reuse_mlp.mlp_router_q is not None and reuse_mlp.mlp_router_b is not None:
            pl.mlp_router_q = reuse_mlp.mlp_router_q
            pl.mlp_router_q_acc = (
                reuse_mlp.mlp_router_q_acc
                if reuse_mlp.mlp_router_q_acc is not None
                else (reuse_mlp.mlp_router_q if dtype == rt_b_dt else _to_tensor(ly.mlp_router[0], device, rt_b_dt))
            )
            pl.mlp_router_b = reuse_mlp.mlp_router_b
        else:
            pl.mlp_router_q = _to_tensor(ly.mlp_router[0], device, dtype)
            pl.mlp_router_q_acc = pl.mlp_router_q if dtype == rt_b_dt else _to_tensor(ly.mlp_router[0], device, rt_b_dt)
            pl.mlp_router_b = _to_tensor(ly.mlp_router[1], device, rt_b_dt)
    return pl


def prepare_listing(
    lst: Listing,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    *,
    logits_only: bool = False,
    slim_prep: bool = False,
    reuse_io: tuple[Listing, PreparedListing] | None = None,
) -> PreparedListing:
    """Pre-upload all listing arrays to `(device, dtype)` once for fast repeated `interpret` calls."""
    dev = torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    if dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    T_ = lambda a: _to_tensor(a, dev, dtype)
    rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    prev_lst, prev_prep = (None, None)
    if reuse_io is not None and reuse_io[1].device == dev and reuse_io[1].dtype == dtype:
        prev_lst, prev_prep = reuse_io

    embed_t = prev_prep.embed if (prev_lst is not None and prev_prep is not None and lst.embed is prev_lst.embed) else T_(lst.embed)
    if lst.val_bias is None:
        vb_t = None
    elif prev_lst is not None and prev_prep is not None and lst.val_bias is prev_lst.val_bias:
        vb_t = prev_prep.val_bias
    else:
        vb_t = T_(lst.val_bias)
    if not lst.pos_embed:
        pos_t = None
    elif prev_lst is not None and prev_prep is not None and prev_lst.pos_embed and lst.pos is prev_lst.pos:
        pos_t = prev_prep.pos
    else:
        pos_t = T_(lst.pos)
    reuse_reads = prev_lst is not None and prev_prep is not None and lst.reads is prev_lst.reads
    reads_t = prev_prep.reads if reuse_reads else T_(lst.reads)
    c_u_cache = prev_prep._relp_C_U_cache if reuse_reads else {}
    if lst.readout_router is None:
        rr_q, rr_q_acc, rr_b = None, None, None
    elif prev_lst is not None and prev_prep is not None and lst.readout_router is prev_lst.readout_router:
        rr_q, rr_q_acc, rr_b = prev_prep.readout_router_q, prev_prep.readout_router_q_acc, prev_prep.readout_router_b
        if rr_q_acc is None and rr_q is not None:
            rr_q_acc = rr_q if dtype == rt_b_dt else rr_q.to(rt_b_dt)
    else:
        rr_q = T_(lst.readout_router[0])
        rr_q_acc = rr_q if dtype == rt_b_dt else _to_tensor(lst.readout_router[0], dev, rt_b_dt)
        rr_b = _to_tensor(lst.readout_router[1], dev, rt_b_dt)

    return PreparedListing(
        device=dev,
        dtype=dtype,
        embed=embed_t,
        val_bias=vb_t,
        pos=pos_t,
        reads=reads_t,
        layers=[
            prepare_layer(ly, lst.d, lst.conv_size, dev, dtype, logits_only=logits_only, slim_prep=slim_prep)
            for ly in lst.layers
        ],
        readout_router_q=rr_q,
        readout_router_q_acc=rr_q_acc,
        readout_router_b=rr_b,
        _relp_C_U_cache=c_u_cache,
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
    return_hidden: bool = False,
    defer_units: bool = True,
    slim_cache: bool = False,
    keep_mlp: bool = False,
    cache_layers: set[int] | frozenset[int] | None = None,
    drop_writes: bool = False,
    writes_only: bool = False,
    start_site: str | None = None,
    stop_site: str | None = None,
    prepared: PreparedListing | None = None,
    r_init: torch.Tensor | None = None,
    br_init: tuple[list[torch.Tensor], torch.Tensor | None] | None = None,
    br_bank_cache: list[torch.Tensor] | tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, int, int]] | None = None,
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
      - `return_hidden=True`: when combined with `logits_only=True`, returns post-final-norm
        `nr_out` (`[B, Tq, d]`) in `Run.logits`, skipping the `[B, Tq, V]` readout projection.
      - `defer_units=False`: skip per-unit `run.units`/`run.writes` deferral while preserving
        `run.resid`, `run.layers`, and top-level source writes (`token`/`x`/`bias`/`pos`).
      - `slim_cache=True`: when `not logits_only`, omit `"q"`, `"q_routed"`, and `"k"` from
        `run.layers[l]`, and on `bgdn` layers store `"out_raw_e2"` (`[B, Tq, H]` float32 squared
        norm of `out_raw`) instead of full `"out_raw"`.
      - `keep_mlp=True`: when combined with `slim_cache=True`, retain `"mlp"` (`[B, Tq, M]`) in
        `run.layers[l]` in the run's native `dtype` (skipping redundant `mlp_mu`/`mlp_sd` reductions).
      - `cache_layers`: optional set/frozenset of layer indices to retain in `run.layers[l]` when
        `not logits_only`; layers not in `cache_layers` store `{}` (and skip heavy tensor
        retention via the compacted forward path when `not defer_units` and `not patch`) while
        still recording `run.resid` and `run.br_state`/`run.br_banks` identically for resumption.
      - `drop_writes=True`: omit `"attn write"`, `"mlp write"`, and `"out_raw"` even on cached layers.
      - `writes_only=True`: retain only `"attn write"` and `"mlp write"` in `run.layers[l]` (for
        cached layers), avoiding `q`/`k`/`A`/`o`/`ov`/`mlp`/`alpha`/`beta` retention.
      - `prepared`: optional `PreparedListing` with tensors already resident on `(device, dtype)`.
    """
    ablate = ablate or {}
    patch = patch or {}
    block = block or {}
    patch_B = patch_B or {}
    patch_route = patch_route or {}
    inject_resid = inject_resid or {}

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

    sm_t: torch.Tensor | None = None
    if slot_mask is not None:
        sm_t = slot_mask if isinstance(slot_mask, torch.Tensor) else torch.as_tensor(slot_mask)
        if sm_t.device != dev or sm_t.dtype != dtype:
            sm_t = sm_t.to(device=dev, dtype=dtype)

    T_ = lambda a: _to_tensor(a, dev, dtype)
    B, T = x.shape
    d, M, L = lst.d, lst.mlp_dim, lst.n_layers
    last = lst.readout == "last"
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    order = _site_order(L, M)
    sites_list = list(order)
    start = 0
    stop_idx = order[stop_site] if (stop_site is not None and not logits_only) else order["output"]
    if use_br:
        if r_init is not None:
            raise ValueError("r_init is unsupported for listings with block-routing")
        if br_init is not None:
            if start_site is None:
                raise ValueError("br_init requires start_site")
            start = order[start_site]
        elif base is None:
            start = 0
        elif start_site is not None:
            bslot = base.setup[10] if len(base.setup) >= 11 else None
            if not _same_slot_mask(sm_t, bslot):
                start = 0
                base = None
            else:
                start = order[start_site]
                binject = (base.setup[9] if len(base.setup) >= 10 else None) or {}
                if inject_resid or binject:
                    inj_cur = inject_resid or {}
                    for key in inj_cur.keys() | binject.keys():
                        if not _same(inj_cur.get(key), binject.get(key)):
                            l_i, kind_i = key
                            site_i = "output" if kind_i == "output" else (f"L{l_i} mlp" if (kind_i == "mlp" and M > 0) else f"L{l_i} attn")
                            start = min(start, order[site_i])
        else:
            res_start = _resume(
                lst, x, dtype, dev, ablate, patch, block, patch_B, patch_route, inject_resid, base, sm_t
            )
            if res_start is None:
                start = 0
                base = None
            else:
                start = res_start
    else:
        if br_init is not None:
            raise ValueError("br_init is only supported for listings with block-routing")
        if r_init is not None:
            if start_site is None:
                raise ValueError("r_init requires start_site")
            start = order[start_site]
        elif base is None:
            start = 0
        elif start_site is not None:
            bslot = base.setup[10] if len(base.setup) >= 11 else None
            if not _same_slot_mask(sm_t, bslot):
                start = 0
                base = None
            else:
                start = order[start_site]
                binject = (base.setup[9] if len(base.setup) >= 10 else None) or {}
                if inject_resid or binject:
                    inj_cur = inject_resid or {}
                    for key in inj_cur.keys() | binject.keys():
                        if not _same(inj_cur.get(key), binject.get(key)):
                            l_i, kind_i = key
                            site_i = "output" if kind_i == "output" else (f"L{l_i} mlp" if (kind_i == "mlp" and M > 0) else f"L{l_i} attn")
                            start = min(start, order[site_i])
        else:
            res_start = _resume(
                lst, x, dtype, dev, ablate, patch, block, patch_B, patch_route, inject_resid, base, sm_t
            )
            if res_start is None:
                start = 0
                base = None
            else:
                start = res_start

    run = Run(setup=(lst, x, dtype, dev, ablate, patch, block, patch_B, patch_route, inject_resid, sm_t))

    inp = "token" if lst.vocab is not None else "x"
    src_keys = [inp]
    if lst.val_bias is not None:
        src_keys.append("bias")
    if lst.pos_embed:
        src_keys.append("pos")

    r: torch.Tensor | None = None
    if use_br and (br_init is not None or start > 0):
        if not logits_only and base is not None:
            run.writes.take(base.writes, src_keys)
    elif r_init is not None:
        r = r_init if (r_init.device == dev and r_init.dtype == dtype) else r_init.to(device=dev, dtype=dtype)
        if sm_t is not None:
            r = r * sm_t
        if not logits_only and base is not None:
            run.writes.take(base.writes, src_keys)
    elif start:
        if not logits_only:
            run.writes.take(base.writes, src_keys)
        r = base.resid[sites_list[start]]
        if r.device != dev or r.dtype != dtype:
            r = r.to(device=dev, dtype=dtype)
    else:
        emb_t = prepared.embed if prepared is not None else T_(lst.embed)
        w_inp = emb_t[x] if lst.vocab is not None else x.to(dtype)[..., None] * emb_t[0]
        if not logits_only:
            run.writes.put(inp, w_inp * sm_t if sm_t is not None else w_inp)
        r = w_inp
        if lst.val_bias is not None:
            vb_t = prepared.val_bias if prepared is not None else T_(lst.val_bias)
            w_bias = vb_t.expand(B, T, d)
            if not logits_only:
                run.writes.put("bias", w_bias * sm_t if sm_t is not None else w_bias)
            r = r + w_bias
        if lst.pos_embed:
            pos_t = prepared.pos if prepared is not None else T_(lst.pos)
            w_pos = pos_t[:T].expand(B, T, d)
            if not logits_only:
                run.writes.put("pos", w_pos * sm_t if sm_t is not None else w_pos)
            r = r + w_pos
        if sm_t is not None:
            r = r * sm_t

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

    # Pre-bucket interventions by (layer, kind) once before the layer loop for O(|iv_l|) dispatch.
    iv_attn_layers: set[int] = set()
    iv_mlp_layers: set[int] = set()
    ablate_buckets: dict[tuple[int, str], list] = {}
    patch_buckets: dict[tuple[int, str, str], list[tuple[int, dict]]] = {}
    patch_B_by_l: dict[int, list[tuple[int, int, int, float]]] = {}
    patch_route_by_l: dict[int, list[tuple[int, int, object]]] = {}

    if ablate:
        for name in ablate:
            parts = name.split()
            li = int(parts[0][1:])
            kind = parts[1]
            if kind == "MLP":
                iv_mlp_layers.add(li)
                ablate_buckets.setdefault((li, kind), []).append((int(parts[2]), name))
            elif kind == "ALPHA":
                iv_attn_layers.add(li)
                if "." in parts[2]:
                    if lst.layers[li].mixer != "bkda":
                        raise ValueError(
                            f"Per-channel ALPHA ablation {name!r} is only valid on bkda layers "
                            f"(layer {li} is {lst.layers[li].mixer})"
                        )
                    hi, ci = map(int, parts[2].split("."))
                    ablate_buckets.setdefault((li, kind), []).append((hi, ci, name))
                else:
                    ablate_buckets.setdefault((li, kind), []).append((int(parts[2]), name))
            elif kind == "BETA":
                iv_attn_layers.add(li)
                if "." in parts[2]:
                    raise ValueError(f"BETA ablation takes a head index, not per-channel {name!r}")
                ablate_buckets.setdefault((li, kind), []).append((int(parts[2]), name))
            else:
                iv_attn_layers.add(li)
                hi, ci = map(int, parts[2].split("."))
                ablate_buckets.setdefault((li, kind), []).append((hi, ci, name))

    if patch:
        for (uname, side), swap in patch.items():
            if not swap or uname == "output":
                continue
            parts = uname.split()
            li = int(parts[0][1:])
            kind = parts[1]
            if kind == "MLP":
                iv_mlp_layers.add(li)
                patch_buckets.setdefault((li, kind, side), []).append((int(parts[2]), swap))
            elif kind == "ALPHA":
                iv_attn_layers.add(li)
                ly_i = lst.layers[li]
                if "." in parts[2]:
                    if ly_i.mixer != "bkda":
                        raise ValueError(
                            f"Per-channel ALPHA patch {uname!r} is only valid on bkda layers "
                            f"(layer {li} is {ly_i.mixer})"
                        )
                    hi, ci = map(int, parts[2].split("."))
                    patch_buckets.setdefault((li, kind, side), []).append((hi * ly_i.head_dim + ci, swap))
                elif ly_i.mixer == "bkda":
                    hi = int(parts[2])
                    for ci in range(ly_i.head_dim):
                        patch_buckets.setdefault((li, kind, side), []).append((hi * ly_i.head_dim + ci, swap))
                else:
                    patch_buckets.setdefault((li, kind, side), []).append((int(parts[2]), swap))
            elif kind == "BETA":
                iv_attn_layers.add(li)
                if "." in parts[2]:
                    raise ValueError(f"BETA patch takes a head index, not per-channel {uname!r}")
                patch_buckets.setdefault((li, kind, side), []).append((int(parts[2]), swap))
            else:
                iv_attn_layers.add(li)
                hi, ci = map(int, parts[2].split("."))
                idx = hi * lst.layers[li].head_dim + ci
                patch_buckets.setdefault((li, kind, side), []).append((idx, swap))

    if block:
        iv_attn_layers.update(block.keys())

    if patch_B:
        for (li, ph, pi, pj), val in patch_B.items():
            iv_attn_layers.add(li)
            patch_B_by_l.setdefault(li, []).append((ph, pi, pj, float(val)))

    if patch_route:
        for (li, ph, pc), val in patch_route.items():
            iv_attn_layers.add(li)
            patch_route_by_l.setdefault(li, []).append((ph, pc, val))

    def _patched_resid(
        r_slice: torch.Tensor,
        swap: dict,
        at: slice,
        *,
        cur_site_idx: int,
        router: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for s_name in swap:
            if s_name.startswith("L"):
                w_site = _site(s_name)
                if w_site not in order or order[w_site] >= cur_site_idx:
                    raise ValueError(
                        f"Writer {s_name!r} has not written before site {sites_list[cur_site_idx]!r}"
                    )
        if not use_br:
            rp = r_slice - sum(_get_write(s, at) - _at(w, at) for s, w in swap.items())
            return rp * sm_t if sm_t is not None else rp
        srcs = [s_b[:, at] if (at != every and s_b.shape[1] > 1) else s_b for s_b in bank_sources]
        if extra is not None:
            srcs.append(extra[:, at] if (at != every and extra.shape[1] > 1) else extra)
        deltas: dict[int, torch.Tensor] = {}
        for s_name, w_val in swap.items():
            if s_name in ("token", "x", "bias", "pos"):
                idx = 0
            elif s_name.startswith("L"):
                l_w = int(s_name.split()[0][1:])
                idx = 1 + l_w // K_br
            else:
                raise ValueError(f"Unknown residual writer {s_name!r} for BAR patch")
            if idx >= len(srcs):
                raise ValueError(f"Writer {s_name!r} is not present in BAR sources at this site")
            delta = _get_write(s_name, at) - _at(w_val, at)
            deltas[idx] = delta if idx not in deltas else (deltas[idx] + delta)
        for idx, delta in deltas.items():
            srcs[idx] = srcs[idx] - delta
            if sm_t is not None:
                srcs[idx] = srcs[idx] * sm_t
        if router is not None:
            rp = _route_bank(srcs, router[0], router[1])
        else:
            rp = sum(srcs[1:], srcs[0])
        return rp * sm_t if sm_t is not None else rp

    def reads(
        r_: torch.Tensor,
        nr: torch.Tensor,
        W: torch.Tensor,
        l_idx: int,
        specs: list[tuple[str, str, int]],
        at: slice,
        *,
        router: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = nr[:, at] @ W.T
        if patch_buckets:
            nrp_cache: dict[int, torch.Tensor] = {}
            for kind, side, col_off in specs:
                entries = patch_buckets.get((l_idx, kind, side))
                if entries:
                    cur_site_idx = order[f"L{l_idx} {'mlp' if kind == 'MLP' else 'attn'}"]
                    for u, swap in entries:
                        sid = id(swap)
                        nrp = nrp_cache.get(sid)
                        if nrp is None:
                            rp = _patched_resid(
                                r_[:, at],
                                swap,
                                at,
                                cur_site_idx=cur_site_idx,
                                router=router,
                                extra=extra,
                            )
                            nrp = norm(rp)
                            nrp_cache[sid] = nrp
                        out[..., col_off + u] = nrp @ W[col_off + u]
        return out

    def ablated(name: str, shape: tuple, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        tdt = dtype if target_dtype is None else target_dtype
        v = ablate[name]
        vt = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=tdt, device=dev)
        if vt.device != dev or vt.dtype != tdt:
            vt = vt.to(device=dev, dtype=tdt)
        if len(shape) == 2 and vt.ndim == 2 and shape[1] == 1 and vt.shape[1] > 1:
            vt = vt[:, -1:]
        elif len(shape) == 3:
            # Head-wide bkda ALPHA ablation with shape (B, T, D): accept scalar, [D], [T],
            # [B, T], [T, D], [B, 1, D], or [B, T, D] (prefer explicit 3D when B == T == D).
            B_s, T_s, D_s = shape
            if vt.ndim == 1:
                if vt.shape[0] == D_s or vt.shape[0] == 1:
                    vt = vt.view(1, 1, vt.shape[0])
                elif vt.shape[0] == T_s:
                    vt = vt.view(1, T_s, 1)
            elif vt.ndim == 2:
                if vt.shape[0] in (1, B_s) and vt.shape[1] in (1, T_s):
                    vt = vt.unsqueeze(-1)
                elif vt.shape[0] in (1, T_s) and vt.shape[1] == D_s:
                    vt = vt.unsqueeze(0)
                elif T_s == 1 and vt.shape[0] in (1, B_s) and vt.shape[1] > 1:
                    vt = vt[:, -1:].unsqueeze(-1)
            elif vt.ndim == 3 and T_s == 1 and vt.shape[1] > 1:
                vt = vt[:, -1:]
        return vt.expand(shape).clone()

    cmask = causal_mask(T, dev) if lst.causal else None
    every = slice(None)
    br_acc_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    bank_sources: list[torch.Tensor] = []
    bank_inv_rms: list[torch.Tensor] = []
    cell_partial: torch.Tensor | None = None

    def _append_bank(s: torch.Tensor) -> None:
        s_acc = s if s.dtype == br_acc_dt else s.to(br_acc_dt)
        s_inv = torch.rsqrt(s_acc.square().mean(dim=-1) + EPS)
        bank_sources.append(s)
        bank_inv_rms.append(s_inv)
        if not logits_only:
            run.br_banks[len(bank_sources) - 1] = s

    def _route_cached_banks(
        at_s: slice,
        rq: torch.Tensor,
        rb: torch.Tensor,
        *,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if at_s == every:
            return _route_bank(bank_sources, rq, rb, cached=(bank_inv_rms,), extra=extra)
        s_sl = [s[:, at_s] if s.shape[1] > 1 else s for s in bank_sources]
        inv_sl = [iv[:, at_s] if iv.shape[1] > 1 else iv for iv in bank_inv_rms]
        return _route_bank(s_sl, rq, rb, cached=(inv_sl,), extra=extra)

    if use_br:
        if br_init is not None:
            init_banks, init_partial = br_init
            if isinstance(br_bank_cache, list) and sm_t is None and len(br_bank_cache) == len(init_banks):
                bank_sources.extend(init_banks)
                bank_inv_rms.extend(br_bank_cache)
                if not logits_only:
                    for k_b, b_t in enumerate(init_banks):
                        run.br_banks[k_b] = b_t
            else:
                for b_t in init_banks:
                    if b_t.device != dev or b_t.dtype != dtype:
                        b_t = b_t.to(device=dev, dtype=dtype)
                    if sm_t is not None:
                        b_t = b_t * sm_t
                    _append_bank(b_t)
            if init_partial is not None:
                cell_partial = (
                    init_partial
                    if (init_partial.device == dev and init_partial.dtype == dtype)
                    else init_partial.to(device=dev, dtype=dtype)
                )
                if sm_t is not None:
                    cell_partial = cell_partial * sm_t
        elif start > 0:
            assert base is not None
            n_fin, cp_base = base.br_state[sites_list[start]]
            if isinstance(br_bank_cache, list) and sm_t is None and len(br_bank_cache) == n_fin:
                for k_b in range(n_fin):
                    b_t = base.br_banks[k_b]
                    bank_sources.append(b_t)
                    if not logits_only:
                        run.br_banks[k_b] = b_t
                bank_inv_rms.extend(br_bank_cache)
            else:
                for k_b in range(n_fin):
                    b_t = base.br_banks[k_b]
                    if b_t.device != dev or b_t.dtype != dtype:
                        b_t = b_t.to(device=dev, dtype=dtype)
                    _append_bank(b_t)
            if cp_base is not None:
                cell_partial = (
                    cp_base
                    if (cp_base.device == dev and cp_base.dtype == dtype)
                    else cp_base.to(device=dev, dtype=dtype)
                )
        else:
            assert r is not None
            _append_bank(r)

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        HD = H * D
        M_l = ly.mlp.shape[0]
        pl = prepared.layers[l] if prepared is not None else None
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        opens = use_br and (l % K_br == 0)
        rt_b_dt = br_acc_dt
        attn_write_br: torch.Tensor | None = None
        attn_site_idx = order[f"L{l} attn"]
        keep_layer_l = (cache_layers is None) or (l in cache_layers)
        fast_skip_layer_l = (not logits_only) and (not defer_units) and (not patch) and ((not keep_layer_l) or writes_only)
        fast_attn_l = logits_only or fast_skip_layer_l
        fast_mlp_l = logits_only or fast_skip_layer_l

        if attn_site_idx < start:
            if not logits_only:
                if base is not None:
                    run.resid[f"L{l} attn"] = base.resid[f"L{l} attn"]
                    if use_br and f"L{l} attn" in base.br_state:
                        run.br_state[f"L{l} attn"] = base.br_state[f"L{l} attn"]
                    if defer_units:
                        k_names, q_names, a_names, b_names, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                        if not k_names or k_names[0] in base.units:
                            run.units.take(base.units, k_names + a_names + b_names + q_names + ov_names)
                        if not ov_names or ov_names[0] in base.writes:
                            run.writes.take(base.writes, ov_names)
                    if not keep_layer_l:
                        run.layers.append({})
                    elif writes_only:
                        aw_b = base.layers[l].get("attn write")
                        run.layers.append({"attn write": aw_b} if aw_b is not None else {})
                    elif slim_cache:
                        drop = ("q", "q_routed", "k", "out_raw", "o") if ly.mixer == "btga" else ("q", "q_routed", "k", "out_raw")
                        if drop_writes:
                            drop = (*drop, "attn write")
                        copied = {
                            k: v
                            for k, v in base.layers[l].items()
                            if not k.startswith("mlp") and k not in drop
                        }
                        if "out_raw_e2" not in copied and "out_raw" in base.layers[l]:
                            copied["out_raw_e2"] = base.layers[l]["out_raw"].float().square().sum(dim=-1)
                        run.layers.append(copied)
                    else:
                        drop_w = ("attn write", "out_raw") if drop_writes else ()
                        run.layers.append(
                            {k: v for k, v in base.layers[l].items() if not k.startswith("mlp") and k not in drop_w}
                        )
                else:
                    run.layers.append({})
        else:
            attn_router_t: tuple[torch.Tensor, torch.Tensor] | None = None
            if use_br:
                if not logits_only:
                    run.br_state[f"L{l} attn"] = (len(bank_sources), cell_partial)
                if ly.attn_router is not None:
                    if pl is not None and pl.attn_router_q_acc is not None:
                        rq = pl.attn_router_q_acc
                    elif pl is not None and pl.attn_router_q is not None:
                        rq = pl.attn_router_q
                    else:
                        rq = _to_tensor(ly.attn_router[0], dev, rt_b_dt)
                    rb = pl.attn_router_b if (pl is not None and pl.attn_router_b is not None) else _to_tensor(ly.attn_router[1], dev, rt_b_dt)
                    attn_router_t = (rq, rb)
                    r = _route_cached_banks(every, rq, rb, extra=None if opens else cell_partial)
                else:
                    attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
                    r = sum(attn_srcs[1:], attn_srcs[0])
                if sm_t is not None:
                    r = r * sm_t
            r_attn_in = r
            if not logits_only:
                run.resid[f"L{l} attn"] = r
                if attn_site_idx >= stop_idx:
                    run.layers.append({})
                    break
            mixer_alive = pl.mixer_alive if pl is not None else bool(ly.ov[:, :, 2].any())

            if fast_attn_l and not mixer_alive:
                r = r[:, at]
                if sm_t is not None:
                    r = r * sm_t
                if not logits_only:
                    run.layers.append({})
            elif fast_attn_l and l not in iv_attn_layers:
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
                            q_f = q_act.float() if q_act.dtype in (torch.bfloat16, torch.float16) else q_act
                            q = (q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(q_act.dtype) * pl_eff.gamma_sub
                        k_act = F.silu((nr @ pl_eff.W_k_sub.T).reshape(B, T, Hl, Kl))
                        if Kl == D:
                            k = F.rms_norm(k_act, (D,), None, EPS)
                        else:
                            k_f = k_act.float() if k_act.dtype in (torch.bfloat16, torch.float16) else k_act
                            k = (k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(k_act.dtype)
                        q_h = q.transpose(1, 2) if pl_eff.B_is_eye else torch.matmul(q.transpose(1, 2), pl_eff.B_sub)
                        if (
                            (
                                (dev.type == "cuda" and dtype in (torch.bfloat16, torch.float16))
                                or (dev.type == "mps" and dtype == torch.float32)
                            )
                            and not is_last_only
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
                    if sm_t is not None:
                        attn_write_br = attn_write_br * sm_t
                    r = r[:, at] + attn_write_br
                    if sm_t is not None:
                        r = r * sm_t
                    if not logits_only:
                        run.layers.append({"attn write": attn_write_br} if (writes_only and keep_layer_l) else {})
                else:  # bgdn or bkda
                    is_kda = ly.mixer == "bkda"
                    HlD = Hl * D
                    a_dim = HlD if is_kda else Hl
                    all_lin = nr @ pl_eff.W_all_sub.T
                    qkv_lin, raw_a_flat, raw_b = all_lin.split((3 * HlD, a_dim, Hl), dim=-1)
                    g_pre = nr[:, at] @ pl_eff.W_g_sub.T
                    q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                        qkv_lin, pl_eff.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS
                    )
                    if is_kda:
                        raw_a = raw_a_flat.reshape(B, T, Hl, D)
                        if (not is_last_only) and dtype != torch.float64 and should_use_fla_kda(dev, T, D):
                            if pl_eff.B_is_eye:
                                q_routed = q_full
                            else:
                                B_q = pl_eff.B_sub if pl_eff.B_sub.dtype == q_full.dtype else pl_eff.B_sub.to(q_full.dtype)
                                q_routed = torch.matmul(q_full.transpose(1, 2), B_q).transpose(1, 2)
                            out_raw, _ = fla_kda_recurrence(
                                q=q_routed,
                                k=k,
                                v=v_act,
                                scale=D**-0.5,
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl_eff.A_log_sub,
                                dt_bias=pl_eff.dt_bias_sub,
                                lower_bound=lst.kda_decay_lower_bound,
                                safe_gate=lst.kda_safe_gate,
                                output_final_state=False,
                            )
                        else:
                            q = q_full[:, at]
                            decay = kda_decay(raw_a, pl_eff.A_log_sub, pl_eff.dt_bias_sub, lower_bound=lst.kda_decay_lower_bound)
                            beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
                            q_t = q.transpose(1, 2)
                            if pl_eff.B_is_eye:
                                q_h = q_t
                            else:
                                B_q = pl_eff.B_sub if pl_eff.B_sub.dtype == q.dtype else pl_eff.B_sub.to(q.dtype)
                                q_h = torch.matmul(q_t, B_q)
                            out_raw, _ = kda_recurrence(
                                q_h,
                                k.transpose(1, 2),
                                v_act.transpose(1, 2),
                                None,
                                beta.transpose(1, 2),
                                scale=D**-0.5,
                                decay_h=decay.transpose(1, 2),
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl_eff.A_log_sub,
                                dt_bias=pl_eff.dt_bias_sub,
                                lower_bound=lst.kda_decay_lower_bound,
                                safe_gate=lst.kda_safe_gate,
                                last_only=is_last_only,
                                allow_fla=False,
                            )
                    else:
                        raw_a = raw_a_flat
                        if (not is_last_only) and dtype != torch.float64 and should_use_fla_gdn(dev, T, D):
                            if pl_eff.B_is_eye:
                                q_routed = q_full
                            else:
                                B_q = pl_eff.B_sub if pl_eff.B_sub.dtype == q_full.dtype else pl_eff.B_sub.to(q_full.dtype)
                                q_routed = torch.matmul(q_full.transpose(1, 2), B_q).transpose(1, 2)
                            out_raw, _ = fla_gdn_recurrence(
                                q=q_routed,
                                k=k,
                                v=v_act,
                                scale=D**-0.5,
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl_eff.A_log_sub,
                                dt_bias=pl_eff.dt_bias_sub,
                                output_final_state=False,
                            )
                        else:
                            q = q_full[:, at]
                            decay = gdn_decay(raw_a, pl_eff.A_log_sub, pl_eff.dt_bias_sub)
                            beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
                            q_t = q.transpose(1, 2)
                            if pl_eff.B_is_eye:
                                q_h = q_t
                            else:
                                B_q = pl_eff.B_sub if pl_eff.B_sub.dtype == q.dtype else pl_eff.B_sub.to(q.dtype)
                                q_h = torch.matmul(q_t, B_q)
                            out_raw, _ = gdn_recurrence(
                                q_h,
                                k.transpose(1, 2),
                                v_act.transpose(1, 2),
                                None,
                                beta.transpose(1, 2),
                                scale=D**-0.5,
                                decay_h=decay.transpose(1, 2),
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl_eff.A_log_sub,
                                dt_bias=pl_eff.dt_bias_sub,
                                last_only=is_last_only,
                                allow_fla=False,
                            )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    if o.dtype != dtype:
                        o = o.to(dtype)
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HlD)
                    attn_write_br = act @ pl_eff.Wo_sub
                    if sm_t is not None:
                        attn_write_br = attn_write_br * sm_t
                    r = r[:, at] + attn_write_br
                    if sm_t is not None:
                        r = r * sm_t
                    if not logits_only:
                        run.layers.append({"attn write": attn_write_br} if (writes_only and keep_layer_l) else {})
            elif (
                slim_cache
                and (not logits_only)
                and (l not in iv_attn_layers)
                and (pl is not None)
                and ((ly.mixer == "btga" and pl.W_qg is None) or (ly.mixer in ("bgdn", "bkda") and pl.W_all is None))
            ):
                if not pl.mixer_alive:
                    write = torch.zeros_like(r[:, at])
                    act = torch.zeros((B, Tq, HD), dtype=dtype, device=dev)
                    if ly.mixer == "btga":
                        if lst.causal:
                            A_base = torch.tril(torch.ones((T, T), dtype=dtype, device=dev))
                            A_base = A_base / A_base.sum(dim=-1, keepdim=True)
                            A = A_base[at].view(1, 1, Tq, T).expand(B, H, Tq, T)
                        else:
                            A = torch.full((B, H, Tq, T), 1.0 / float(T), dtype=dtype, device=dev)
                        if defer_units:
                            k_names, q_names, _, _, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            for name in k_names:
                                run.units.defer(name, _zero_tensor, (B, T), dtype, dev)
                            for name in q_names:
                                run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                            for name in ov_names:
                                run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)
                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        else:
                            ly_a = {"mixer": "btga", "A": A, "ov": act}
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                    else:  # bgdn or bkda
                        is_kda = ly.mixer == "bkda"
                        gate_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                        alpha = torch.zeros((B, T, H, D) if is_kda else (B, T, H), dtype=gate_dt, device=dev)
                        beta = torch.zeros((B, T, H), dtype=gate_dt, device=dev)
                        o = torch.zeros((B, Tq, H, D), dtype=dtype, device=dev)
                        out_raw_e2 = torch.zeros((B, Tq, H), dtype=torch.float32, device=dev)
                        if defer_units:
                            k_names, q_names, a_names, b_names, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            for name in k_names:
                                run.units.defer(name, _zero_tensor, (B, T), dtype, dev)
                            for name in q_names:
                                run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                            for name in a_names:
                                run.units.defer(name, _zero_tensor, (B, T), gate_dt, dev)
                            for name in b_names:
                                run.units.defer(name, _zero_tensor, (B, T), gate_dt, dev)
                            for name in ov_names:
                                run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)
                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        else:
                            ly_a = {
                                "mixer": ly.mixer,
                                "A": None,
                                "alpha": alpha,
                                "beta": beta,
                                "o": o,
                                "out_raw_e2": out_raw_e2,
                                "ov": act,
                            }
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                    attn_write_br = write
                    r = r[:, at]
                    if sm_t is not None:
                        r = r * sm_t
                else:
                    nr = norm(r)
                    Hl = len(pl.live_heads)
                    all_h = Hl == H
                    if ly.mixer == "btga":
                        Ol = len(pl.live_ov_cols)
                        g_pre = nr[:, at] @ pl.W_g_sub.T
                        v = (nr @ pl.W_v_sub.T).reshape(B, T, Hl, Ol)
                        if pl.all_uniform:
                            if lst.causal:
                                A_base = torch.tril(torch.ones((T, T), dtype=dtype, device=dev))
                                A_base = A_base / A_base.sum(dim=-1, keepdim=True)
                                A_sub = A_base[at].view(1, 1, Tq, T).expand(B, Hl, Tq, T)
                                if is_last_only:
                                    o_sub = v.mean(dim=1, keepdim=True)
                                else:
                                    denom = torch.arange(1, T + 1, device=dev, dtype=dtype).view(1, T, 1, 1)
                                    o_sub = v.cumsum(dim=1) / denom
                            else:
                                A_sub = torch.full((B, Hl, Tq, T), 1.0 / float(T), dtype=dtype, device=dev)
                                o_sub = v.mean(dim=1, keepdim=True).expand(B, Tq, Hl, Ol)
                            q_sub = k_sub = None
                        else:
                            Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
                            q_act = F.silu((nr[:, at] @ pl.W_q_sub.T).reshape(B, Tq, Hl, Ql))
                            if Ql == D:
                                q_sub = F.rms_norm(q_act, (D,), None, EPS) * pl.gamma_sub
                            else:
                                q_f = q_act.float() if q_act.dtype in (torch.bfloat16, torch.float16) else q_act
                                q_sub = (q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(q_act.dtype) * pl.gamma_sub
                            k_act = F.silu((nr @ pl.W_k_sub.T).reshape(B, T, Hl, Kl))
                            if Kl == D:
                                k_sub = F.rms_norm(k_act, (D,), None, EPS)
                            else:
                                k_f = k_act.float() if k_act.dtype in (torch.bfloat16, torch.float16) else k_act
                                k_sub = (k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(k_act.dtype)
                            q_h = q_sub.transpose(1, 2) if pl.B_is_eye else torch.matmul(q_sub.transpose(1, 2), pl.B_sub)
                            scores = torch.matmul(q_h, k_sub.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                            if lst.causal:
                                scores = scores.masked_fill(cmask[at], float("-inf"))
                            A_sub = scores.softmax(-1)
                            o_sub = torch.matmul(A_sub, v.transpose(1, 2)).transpose(1, 2)

                        act_sub = torch.sigmoid(g_pre) * o_sub.reshape(B, Tq, Hl * Ol)
                        write = act_sub @ pl.Wo_sub
                        if sm_t is not None:
                            write = write * sm_t

                        if all_h:
                            A = A_sub
                        else:
                            if lst.causal:
                                A_base = torch.tril(torch.ones((T, T), dtype=dtype, device=dev))
                                A_base = A_base / A_base.sum(dim=-1, keepdim=True)
                                A = A_base[at].view(1, 1, Tq, T).expand(B, H, Tq, T).clone()
                            else:
                                A = torch.full((B, H, Tq, T), 1.0 / float(T), dtype=dtype, device=dev)
                            A[:, list(pl.live_heads)] = A_sub

                        if all_h and Ol == D:
                            act = act_sub
                        else:
                            act_hd = torch.zeros((B, Tq, H, D), dtype=dtype, device=dev)
                            lh_idx = torch.as_tensor(pl.live_heads, dtype=torch.long, device=dev)
                            ov_idx = torch.as_tensor(pl.live_ov_cols, dtype=torch.long, device=dev)
                            act_hd[:, :, lh_idx[:, None], ov_idx[None, :]] = act_sub.reshape(B, Tq, Hl, Ol)
                            act = act_hd.reshape(B, Tq, HD)

                        if defer_units:
                            k_names, q_names, _, _, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            h_map = {h: hi for hi, h in enumerate(pl.live_heads)}
                            k_map = {c: ci for ci, c in enumerate(pl.live_k_cols)}
                            q_map = {c: ci for ci, c in enumerate(pl.live_q_cols)}
                            ov_map = {c: ci for ci, c in enumerate(pl.live_ov_cols)}
                            for u, name in enumerate(k_names):
                                h, c = divmod(u, D)
                                if k_sub is not None and h in h_map and c in k_map:
                                    run.units.defer(name, _head_ch, k_sub, h_map[h], k_map[c])
                                else:
                                    run.units.defer(name, _zero_tensor, (B, T), dtype, dev)
                            for u, name in enumerate(q_names):
                                h, c = divmod(u, D)
                                if q_sub is not None and h in h_map and c in q_map:
                                    run.units.defer(name, _head_ch, q_sub, h_map[h], q_map[c])
                                else:
                                    run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                            for u, name in enumerate(ov_names):
                                h, c = divmod(u, D)
                                if h in h_map and c in ov_map:
                                    sub_u = h_map[h] * Ol + ov_map[c]
                                    run.units.defer(name, _column, act_sub, sub_u)
                                    if sm_t is not None:
                                        run.writes.defer(name, _write_masked, act_sub, pl.Wo_sub, sub_u, sm_t)
                                    else:
                                        run.writes.defer(name, _write, act_sub, pl.Wo_sub, sub_u)
                                else:
                                    run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                    run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)

                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        else:
                            ly_a = {"mixer": "btga", "A": A, "ov": act}
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                        attn_write_br = write
                        r = r[:, at] + write
                        if sm_t is not None:
                            r = r * sm_t
                    else:  # bgdn or bkda
                        is_kda = ly.mixer == "bkda"
                        HlD = Hl * D
                        a_dim = HlD if is_kda else Hl
                        all_lin = nr @ pl.W_all_sub.T
                        qkv_lin, raw_a_flat, raw_b = all_lin.split((3 * HlD, a_dim, Hl), dim=-1)
                        g_pre = nr[:, at] @ pl.W_g_sub.T
                        q_full, k_sub, v_act = fused_qkv_conv_silu_l2norm(
                            qkv_lin, pl.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS
                        )
                        q_sub = q_full[:, at]
                        beta_sub = 2.0 * torch.sigmoid(
                            raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                        )
                        q_t = q_sub.transpose(1, 2)
                        if pl.B_is_eye:
                            q_h = q_t
                        else:
                            B_q = pl.B_sub if pl.B_sub.dtype == q_sub.dtype else pl.B_sub.to(q_sub.dtype)
                            q_h = torch.matmul(q_t, B_q)
                        if is_kda:
                            raw_a = raw_a_flat.reshape(B, T, Hl, D)
                            decay = kda_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub, lower_bound=lst.kda_decay_lower_bound)
                            alpha_sub = decay.exp()
                            out_raw_sub, _ = kda_recurrence(
                                q_h,
                                k_sub.transpose(1, 2),
                                v_act.transpose(1, 2),
                                alpha_sub.transpose(1, 2),
                                beta_sub.transpose(1, 2),
                                scale=D**-0.5,
                                decay_h=decay.transpose(1, 2),
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl.A_log_sub,
                                dt_bias=pl.dt_bias_sub,
                                lower_bound=lst.kda_decay_lower_bound,
                                safe_gate=lst.kda_safe_gate,
                                last_only=is_last_only,
                            )
                        else:
                            raw_a = raw_a_flat
                            decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
                            alpha_sub = decay.exp()
                            out_raw_sub, _ = gdn_recurrence(
                                q_h,
                                k_sub.transpose(1, 2),
                                v_act.transpose(1, 2),
                                alpha_sub.transpose(1, 2),
                                beta_sub.transpose(1, 2),
                                scale=D**-0.5,
                                decay_h=decay.transpose(1, 2),
                                b_logits=raw_b,
                                raw_decay=raw_a,
                                A_log=pl.A_log_sub,
                                dt_bias=pl.dt_bias_sub,
                                last_only=is_last_only,
                            )
                        o_sub = F.rms_norm(out_raw_sub, (D,), None, EPS)
                        if o_sub.dtype != dtype:
                            o_sub = o_sub.to(dtype)
                        act_sub = torch.sigmoid(g_pre) * o_sub.reshape(B, Tq, HlD)
                        write = act_sub @ pl.Wo_sub
                        if sm_t is not None:
                            write = write * sm_t
                        out_raw_e2_sub = out_raw_sub.float().square().sum(dim=-1)

                        if all_h:
                            alpha, beta, o, out_raw_e2, act = alpha_sub, beta_sub, o_sub, out_raw_e2_sub, act_sub
                        else:
                            lh_idx = torch.as_tensor(pl.live_heads, dtype=torch.long, device=dev)
                            alpha = torch.zeros((B, T, H, D) if is_kda else (B, T, H), dtype=alpha_sub.dtype, device=dev)
                            alpha[:, :, lh_idx] = alpha_sub
                            beta = torch.zeros((B, T, H), dtype=beta_sub.dtype, device=dev)
                            beta[:, :, lh_idx] = beta_sub
                            o = torch.zeros((B, Tq, H, D), dtype=dtype, device=dev)
                            o[:, :, lh_idx] = o_sub
                            out_raw_e2 = torch.zeros((B, Tq, H), dtype=torch.float32, device=dev)
                            out_raw_e2[:, :, lh_idx] = out_raw_e2_sub
                            act_hd = torch.zeros((B, Tq, H, D), dtype=dtype, device=dev)
                            act_hd[:, :, lh_idx] = act_sub.reshape(B, Tq, Hl, D)
                            act = act_hd.reshape(B, Tq, HD)

                        if defer_units:
                            k_names, q_names, a_names, b_names, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            h_map = {h: hi for hi, h in enumerate(pl.live_heads)}
                            for u, name in enumerate(k_names):
                                h, c = divmod(u, D)
                                if h in h_map:
                                    run.units.defer(name, _head_ch, k_sub, h_map[h], c)
                                else:
                                    run.units.defer(name, _zero_tensor, (B, T), dtype, dev)
                            for u, name in enumerate(q_names):
                                h, c = divmod(u, D)
                                if h in h_map:
                                    run.units.defer(name, _head_ch, q_sub, h_map[h], c)
                                else:
                                    run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                            if is_kda:
                                for u, name in enumerate(a_names):
                                    h, c = divmod(u, D)
                                    if h in h_map:
                                        run.units.defer(name, _head_ch, alpha_sub, h_map[h], c)
                                    else:
                                        run.units.defer(name, _zero_tensor, (B, T), alpha_sub.dtype, dev)
                            else:
                                for h, name in enumerate(a_names):
                                    if h in h_map:
                                        run.units.defer(name, _head_scalar, alpha_sub, h_map[h])
                                    else:
                                        run.units.defer(name, _zero_tensor, (B, T), alpha_sub.dtype, dev)
                            for h, name in enumerate(b_names):
                                if h in h_map:
                                    run.units.defer(name, _head_scalar, beta_sub, h_map[h])
                                else:
                                    run.units.defer(name, _zero_tensor, (B, T), beta_sub.dtype, dev)
                            for u, name in enumerate(ov_names):
                                h, c = divmod(u, D)
                                if h in h_map:
                                    sub_u = h_map[h] * D + c
                                    run.units.defer(name, _column, act_sub, sub_u)
                                    if sm_t is not None:
                                        run.writes.defer(name, _write_masked, act_sub, pl.Wo_sub, sub_u, sm_t)
                                    else:
                                        run.writes.defer(name, _write, act_sub, pl.Wo_sub, sub_u)
                                else:
                                    run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                    run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)

                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        else:
                            ly_a = {
                                "mixer": ly.mixer,
                                "A": None,
                                "alpha": alpha,
                                "beta": beta,
                                "o": o,
                                "out_raw_e2": out_raw_e2,
                                "ov": act,
                            }
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                        attn_write_br = write
                        r = r[:, at] + write
                        if sm_t is not None:
                            r = r * sm_t
            else:
                nr = norm(r)
                l_patch_B = patch_B_by_l.get(l)
                B_mat = (
                    pl.B.clone()
                    if (pl is not None and pl.B is not None and l_patch_B)
                    else (pl.B if (pl is not None and pl.B is not None) else T_(ly.B))
                )
                if l_patch_B:
                    if pl is None or pl.B is None:
                        B_mat = B_mat.clone()
                    for ph, pi, pj, val in l_patch_B:
                        B_mat[ph, pi, pj] = val

                l_patch_route = patch_route_by_l.get(l)

                if ly.mixer == "btga":
                    W_qg = pl.W_qg if (pl is not None and pl.W_qg is not None) else T_(
                        np.concatenate([ly.q.reshape(HD, d), ly.ov[:, :, 0].reshape(HD, d)], axis=0)
                    )
                    W_kv = pl.W_kv if (pl is not None and pl.W_kv is not None) else T_(
                        np.concatenate([ly.k.reshape(HD, d), ly.ov[:, :, 1].reshape(HD, d)], axis=0)
                    )
                    gamma_t = pl.gamma if (pl is not None and pl.gamma is not None) else T_(ly.gamma)
                    Wo = pl.Wo if (pl is not None and pl.Wo is not None) else T_(ly.ov[:, :, 2].reshape(HD, d))

                    attn_extra = None if opens else cell_partial
                    q_pre, g_pre = reads(
                        r, nr, W_qg, l, [("Q", "q", 0), ("OV", "gate", HD)], at, router=attn_router_t, extra=attn_extra
                    ).split(HD, -1)
                    k_pre, v = reads(
                        r, nr, W_kv, l, [("K", "k", 0), ("OV", "v", HD)], every, router=attn_router_t, extra=attn_extra
                    ).split(HD, -1)

                    q_act = F.silu(q_pre.reshape(B, Tq, H, D))
                    q = F.rms_norm(q_act, (D,), None, EPS) * gamma_t
                    k_act = F.silu(k_pre.reshape(B, T, H, D))
                    k = F.rms_norm(k_act, (D,), None, EPS)

                    for hi, ci, name in ablate_buckets.get((l, "K"), ()):
                        k[:, :, hi, ci] = ablated(name, (B, T))
                    for hi, ci, name in ablate_buckets.get((l, "Q"), ()):
                        q[:, :, hi, ci] = ablated(name, (B, Tq))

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
                    if l_patch_route:
                        o = o.clone()
                        for ph, pc, val in l_patch_route:
                            vt = val if isinstance(val, torch.Tensor) else torch.as_tensor(val, dtype=dtype, device=dev)
                            if vt.device != dev or vt.dtype != dtype:
                                vt = vt.to(device=dev, dtype=dtype)
                            o[:, :, ph, pc] = vt
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HD)
                    for hi, ci, name in ablate_buckets.get((l, "OV"), ()):
                        act[..., hi * D + ci] = ablated(name, (B, Tq))

                    write = act @ Wo
                    if sm_t is not None:
                        write = write * sm_t
                    if not logits_only:
                        if defer_units:
                            k_names, q_names, _, _, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            for u, name in enumerate(k_names):
                                h, c = divmod(u, D)
                                run.units.defer(name, _head_ch, k, h, c)
                            for u, name in enumerate(q_names):
                                h, c = divmod(u, D)
                                run.units.defer(name, _head_ch, q, h, c)
                            for u, name in enumerate(ov_names):
                                run.units.defer(name, _column, act, u)
                                if sm_t is not None:
                                    run.writes.defer(name, _write_masked, act, Wo, u, sm_t)
                                else:
                                    run.writes.defer(name, _write, act, Wo, u)
                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        elif slim_cache:
                            ly_a = {"mixer": "btga", "A": A, "ov": act}
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                        else:
                            ly_a = {
                                "mixer": "btga",
                                "A": A,
                                "q": q,
                                "q_routed": q_routed,
                                "k": k,
                                "o": o,
                                "ov": act,
                            }
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                    attn_write_br = write
                    r = r[:, at] + write
                    if sm_t is not None:
                        r = r * sm_t
                else:  # bgdn or bkda
                    is_kda = ly.mixer == "bkda"
                    a_dim = HD if is_kda else H
                    a_flat = ly.a_read.reshape(HD, d) if is_kda else ly.a_read
                    W_all = pl.W_all if (pl is not None and pl.W_all is not None) else T_(
                        np.concatenate(
                            [
                                ly.q.reshape(HD, d),
                                ly.k.reshape(HD, d),
                                ly.ov[:, :, 1].reshape(HD, d),
                                a_flat,
                                ly.b_read,
                            ],
                            axis=0,
                        )
                    )
                    W_g = pl.W_g if (pl is not None and pl.W_g is not None) else T_(ly.ov[:, :, 0].reshape(HD, d))
                    qkv_conv_t = (
                        pl.qkv_conv
                        if (pl is not None and pl.qkv_conv is not None)
                        else T_(
                            np.concatenate(
                                [
                                    ly.q_conv.reshape(HD, lst.conv_size),
                                    ly.k_conv.reshape(HD, lst.conv_size),
                                    ly.v_conv.reshape(HD, lst.conv_size),
                                ],
                                axis=0,
                            )
                        )
                    )
                    gate_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                    A_log_t = pl.A_log if (pl is not None and pl.A_log is not None) else _to_tensor(ly.A_log, dev, gate_dt)
                    dt_b_t = pl.dt_bias_1d if (pl is not None and pl.dt_bias_1d is not None) else _to_tensor(ly.dt_bias, dev, gate_dt)
                    Wo = pl.Wo if (pl is not None and pl.Wo is not None) else T_(ly.ov[:, :, 2].reshape(HD, d))

                    attn_extra = None if opens else cell_partial
                    all_lin = reads(
                        r,
                        nr,
                        W_all,
                        l,
                        [("Q", "q", 0), ("K", "k", HD), ("OV", "v", 2 * HD), ("ALPHA", "a", 3 * HD), ("BETA", "b", 3 * HD + a_dim)],
                        every,
                        router=attn_router_t,
                        extra=attn_extra,
                    )
                    qkv_lin, raw_a_flat, raw_b = all_lin.split((3 * HD, a_dim, H), dim=-1)
                    g_pre = reads(r, nr, W_g, l, [("OV", "gate", 0)], at, router=attn_router_t, extra=attn_extra)

                    q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                        qkv_lin, qkv_conv_t, n_heads=H, head_dim=D, eps=EPS
                    )
                    ab_q = ablate_buckets.get((l, "Q"))
                    ab_k = ablate_buckets.get((l, "K"))
                    ab_a = ablate_buckets.get((l, "ALPHA"))
                    ab_b = ablate_buckets.get((l, "BETA"))
                    q = q_full[:, at].clone() if ab_q else q_full[:, at]
                    if ab_k:
                        k = k.clone()

                    raw_a = raw_a_flat.reshape(B, T, H, D) if is_kda else raw_a_flat
                    decay = (
                        kda_decay(raw_a, A_log_t, dt_b_t, lower_bound=lst.kda_decay_lower_bound)
                        if is_kda
                        else gdn_decay(raw_a, A_log_t, dt_b_t)
                    )
                    alpha = decay.exp()
                    beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)

                    alpha_ablated = False
                    beta_ablated = False
                    if ab_k:
                        for hi, ci, name in ab_k:
                            k[:, :, hi, ci] = ablated(name, (B, T))
                    if ab_q:
                        for hi, ci, name in ab_q:
                            q[:, :, hi, ci] = ablated(name, (B, Tq))
                    if ab_a:
                        for entry in ab_a:
                            if len(entry) == 3:
                                hi, ci, name = entry
                                alpha[:, :, hi, ci] = ablated(name, (B, T), target_dtype=alpha.dtype)
                            else:
                                hi, name = entry
                                if is_kda:
                                    alpha[:, :, hi, :] = ablated(name, (B, T, D), target_dtype=alpha.dtype)
                                else:
                                    alpha[:, :, hi] = ablated(name, (B, T), target_dtype=alpha.dtype)
                        alpha_ablated = True
                    if ab_b:
                        for hi, name in ab_b:
                            beta[:, :, hi] = ablated(name, (B, T), target_dtype=beta.dtype)
                        beta_ablated = True

                    B_q = B_mat if B_mat.dtype == q.dtype else B_mat.to(q.dtype)
                    q_routed_h = torch.matmul(q.transpose(1, 2), B_q)
                    q_routed = q_routed_h.transpose(1, 2)
                    if is_kda:
                        out_raw, _ = kda_recurrence(
                            q_routed_h,
                            k.transpose(1, 2),
                            v_act.transpose(1, 2),
                            alpha.transpose(1, 2),
                            beta.transpose(1, 2),
                            scale=D**-0.5,
                            decay_h=None if alpha_ablated else decay.transpose(1, 2),
                            b_logits=None if beta_ablated else raw_b,
                            raw_decay=None if alpha_ablated else raw_a,
                            A_log=None if alpha_ablated else A_log_t,
                            dt_bias=None if alpha_ablated else dt_b_t,
                            lower_bound=lst.kda_decay_lower_bound,
                            safe_gate=lst.kda_safe_gate,
                            last_only=is_last_only,
                        )
                    else:
                        out_raw, _ = gdn_recurrence(
                            q_routed_h,
                            k.transpose(1, 2),
                            v_act.transpose(1, 2),
                            alpha.transpose(1, 2),
                            beta.transpose(1, 2),
                            scale=D**-0.5,
                            decay_h=None if alpha_ablated else decay.transpose(1, 2),
                            b_logits=None if beta_ablated else raw_b,
                            raw_decay=None if alpha_ablated else raw_a,
                            A_log=None if alpha_ablated else A_log_t,
                            dt_bias=None if alpha_ablated else dt_b_t,
                            last_only=is_last_only,
                        )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    if o.dtype != dtype:
                        o = o.to(dtype)
                    if l_patch_route:
                        o = o.clone()
                        for ph, pc, val in l_patch_route:
                            vt = val if isinstance(val, torch.Tensor) else torch.as_tensor(val, dtype=dtype, device=dev)
                            if vt.device != dev or vt.dtype != dtype:
                                vt = vt.to(device=dev, dtype=dtype)
                            o[:, :, ph, pc] = vt
                    act = torch.sigmoid(g_pre) * o.reshape(B, Tq, HD)
                    for hi, ci, name in ablate_buckets.get((l, "OV"), ()):
                        act[..., hi * D + ci] = ablated(name, (B, Tq))

                    write = act @ Wo
                    if sm_t is not None:
                        write = write * sm_t
                    if not logits_only:
                        if defer_units:
                            k_names, q_names, a_names, b_names, ov_names, _ = _layer_names(l, ly.mixer, H, D, M_l)
                            for u, name in enumerate(k_names):
                                h, c = divmod(u, D)
                                run.units.defer(name, _head_ch, k, h, c)
                            for u, name in enumerate(q_names):
                                h, c = divmod(u, D)
                                run.units.defer(name, _head_ch, q, h, c)
                            if is_kda:
                                for u, name in enumerate(a_names):
                                    h, c = divmod(u, D)
                                    run.units.defer(name, _head_ch, alpha, h, c)
                            else:
                                for h, name in enumerate(a_names):
                                    run.units.defer(name, _head_scalar, alpha, h)
                            for h, name in enumerate(b_names):
                                run.units.defer(name, _head_scalar, beta, h)
                            for u, name in enumerate(ov_names):
                                run.units.defer(name, _column, act, u)
                                if sm_t is not None:
                                    run.writes.defer(name, _write_masked, act, Wo, u, sm_t)
                                else:
                                    run.writes.defer(name, _write, act, Wo, u)
                        if not keep_layer_l:
                            run.layers.append({})
                        elif writes_only:
                            run.layers.append({"attn write": write})
                        elif slim_cache:
                            ly_a = {
                                "mixer": ly.mixer,
                                "A": None,
                                "alpha": alpha,
                                "beta": beta,
                                "o": o,
                                "out_raw_e2": out_raw.float().square().sum(dim=-1),
                                "ov": act,
                            }
                            if not drop_writes:
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                        else:
                            ly_a = {
                                "mixer": ly.mixer,
                                "A": None,
                                "q": q,
                                "q_routed": q_routed,
                                "k": k,
                                "alpha": alpha,
                                "beta": beta,
                                "o": o,
                                "ov": act,
                            }
                            if not drop_writes:
                                ly_a["out_raw"] = out_raw
                                ly_a["attn write"] = write
                            run.layers.append(ly_a)
                    attn_write_br = write
                    r = r[:, at] + write
                    if sm_t is not None:
                        r = r * sm_t

        if attn_site_idx >= start:
            if inject_resid and (l, "attn") in inject_resid:
                inj_a = inject_resid[(l, "attn")]
                if inj_a.device != dev or inj_a.dtype != dtype:
                    inj_a = inj_a.to(device=dev, dtype=dtype)
                if inj_a.ndim == 1:
                    inj_a = inj_a.view(1, 1, int(inj_a.shape[0]))
                elif inj_a.ndim == 2:
                    inj_a = inj_a.unsqueeze(0)
                if inj_a.shape[1] != Tq and Tq == 1:
                    inj_a = inj_a[:, -1:]
                if sm_t is not None:
                    inj_a = inj_a * sm_t
                if use_br and tuple(inj_a.shape[:2]) != (B, Tq):
                    inj_a = inj_a.expand(B, Tq, d)
                attn_write_br = inj_a if attn_write_br is None else (attn_write_br + inj_a)
                if not use_br:
                    r = r + inj_a
                    if sm_t is not None:
                        r = r * sm_t

            if use_br:
                aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r_attn_in[:, at])
                cell_partial = aw if opens else cell_partial[:, at] + aw
                if sm_t is not None:
                    cell_partial = cell_partial * sm_t

        mlp_write_br: torch.Tensor | None = None
        mlp_site_idx = order[f"L{l} mlp"] if M_l else attn_site_idx
        if M_l:
            if mlp_site_idx < start:
                if not logits_only and base is not None:
                    run.resid[f"L{l} mlp"] = base.resid[f"L{l} mlp"]
                    if use_br and f"L{l} mlp" in base.br_state:
                        run.br_state[f"L{l} mlp"] = base.br_state[f"L{l} mlp"]
                    if defer_units:
                        _, _, _, _, _, mlp_names = _layer_names(l, ly.mixer, H, D, M_l)
                        if not mlp_names or mlp_names[0] in base.units:
                            run.units.take(base.units, mlp_names)
                        if not mlp_names or mlp_names[0] in base.writes:
                            run.writes.take(base.writes, mlp_names)
                    if keep_layer_l:
                        if writes_only:
                            mw_b = base.layers[l].get("mlp write")
                            if mw_b is not None:
                                run.layers[l]["mlp write"] = mw_b
                        elif slim_cache and not keep_mlp:
                            mlp_copied = {
                                k: v
                                for k, v in base.layers[l].items()
                                if k.startswith("mlp") and k != "mlp" and not (drop_writes and k == "mlp write")
                            }
                            if "mlp_mu" not in mlp_copied and "mlp" in base.layers[l]:
                                m_f = base.layers[l]["mlp"].float()
                                mlp_copied["mlp_mu"] = m_f.mean(dim=(0, 1))
                                mlp_copied["mlp_sd"] = m_f.std(dim=(0, 1), unbiased=False)
                            run.layers[l].update(mlp_copied)
                        else:
                            run.layers[l].update(
                                {
                                    k: v
                                    for k, v in base.layers[l].items()
                                    if k.startswith("mlp") and not (drop_writes and k == "mlp write")
                                }
                            )
            else:
                mlp_router_t: tuple[torch.Tensor, torch.Tensor] | None = None
                if use_br:
                    if not logits_only:
                        run.br_state[f"L{l} mlp"] = (len(bank_sources), cell_partial)
                    if ly.mlp_router is not None:
                        if pl is not None and pl.mlp_router_q_acc is not None:
                            rq = pl.mlp_router_q_acc
                        elif pl is not None and pl.mlp_router_q is not None:
                            rq = pl.mlp_router_q
                        else:
                            rq = _to_tensor(ly.mlp_router[0], dev, rt_b_dt)
                        rb = pl.mlp_router_b if (pl is not None and pl.mlp_router_b is not None) else _to_tensor(ly.mlp_router[1], dev, rt_b_dt)
                        mlp_router_t = (rq, rb)
                        r = _route_cached_banks(at, rq, rb, extra=cell_partial)
                    else:
                        mlp_srcs = [*[s[:, at] for s in bank_sources], cell_partial]
                        r = sum(mlp_srcs[1:], mlp_srcs[0])
                    if sm_t is not None:
                        r = r * sm_t
                if not logits_only:
                    run.resid[f"L{l} mlp"] = r
                    if mlp_site_idx >= stop_idx:
                        break
                mlp_alive = pl.mlp_alive if pl is not None else bool(ly.mlp[:, 2].any())
                if not (fast_mlp_l and not mlp_alive):
                    if fast_mlp_l and l not in iv_mlp_layers:
                        pl_eff = pl if pl is not None else prepare_layer(ly, d, lst.conv_size, dev, dtype, logits_only=True)
                        Ml = len(pl_eff.live_mlp)
                        gate, up = (norm(r) @ pl_eff.W_mlp_gu_sub.T).split(Ml, -1)
                        mlp_write_br = (F.silu(gate) * up) @ pl_eff.W_mlp_d_sub
                        if sm_t is not None:
                            mlp_write_br = mlp_write_br * sm_t
                        r = r + mlp_write_br
                        if sm_t is not None:
                            r = r * sm_t
                        if not logits_only and writes_only and keep_layer_l:
                            run.layers[l]["mlp write"] = mlp_write_br
                    elif (
                        slim_cache
                        and (not logits_only)
                        and (l not in iv_mlp_layers)
                        and (pl is not None)
                        and (pl.W_mlp_gu is None)
                    ):
                        if not pl.mlp_alive:
                            write = torch.zeros_like(r)
                            mlp_write_br = write
                            if defer_units:
                                _, _, _, _, _, mlp_names = _layer_names(l, ly.mixer, H, D, M_l)
                                for name in mlp_names:
                                    run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                    run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)
                            if keep_layer_l:
                                if writes_only:
                                    run.layers[l]["mlp write"] = write
                                elif keep_mlp:
                                    mlp_d = {"mlp": torch.zeros((B, Tq, M_l), dtype=dtype, device=dev)}
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                                else:
                                    mlp_d = {
                                        "mlp_mu": torch.zeros(M_l, dtype=torch.float32, device=dev),
                                        "mlp_sd": torch.zeros(M_l, dtype=torch.float32, device=dev),
                                    }
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                        else:
                            Ml = len(pl.live_mlp)
                            gate, up = (norm(r) @ pl.W_mlp_gu_sub.T).split(Ml, -1)
                            act_sub = F.silu(gate) * up
                            write = act_sub @ pl.W_mlp_d_sub
                            if sm_t is not None:
                                write = write * sm_t
                            mlp_write_br = write
                            if defer_units:
                                _, _, _, _, _, mlp_names = _layer_names(l, ly.mixer, H, D, M_l)
                                m_map = {u: ui for ui, u in enumerate(pl.live_mlp)}
                                for u, name in enumerate(mlp_names):
                                    if u in m_map:
                                        sub_u = m_map[u]
                                        run.units.defer(name, _column, act_sub, sub_u)
                                        if sm_t is not None:
                                            run.writes.defer(name, _write_masked, act_sub, pl.W_mlp_d_sub, sub_u, sm_t)
                                        else:
                                            run.writes.defer(name, _write, act_sub, pl.W_mlp_d_sub, sub_u)
                                    else:
                                        run.units.defer(name, _zero_tensor, (B, Tq), dtype, dev)
                                        run.writes.defer(name, _zero_tensor, (B, Tq, d), dtype, dev)
                            if keep_layer_l:
                                if writes_only:
                                    run.layers[l]["mlp write"] = write
                                elif keep_mlp:
                                    if Ml == M_l:
                                        mlp_full = act_sub
                                    else:
                                        mlp_full = torch.zeros((B, Tq, M_l), dtype=dtype, device=dev)
                                        idx_m = torch.as_tensor(pl.live_mlp, dtype=torch.long, device=dev)
                                        mlp_full[:, :, idx_m] = act_sub
                                    mlp_d = {"mlp": mlp_full}
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                                else:
                                    m_f = act_sub.float()
                                    if Ml == M_l:
                                        mlp_mu = m_f.mean(dim=(0, 1))
                                        mlp_sd = m_f.std(dim=(0, 1), unbiased=False)
                                    else:
                                        mlp_mu = torch.zeros(M_l, dtype=torch.float32, device=dev)
                                        mlp_sd = torch.zeros(M_l, dtype=torch.float32, device=dev)
                                        idx_m = torch.as_tensor(pl.live_mlp, dtype=torch.long, device=dev)
                                        mlp_mu[idx_m] = m_f.mean(dim=(0, 1))
                                        mlp_sd[idx_m] = m_f.std(dim=(0, 1), unbiased=False)
                                    mlp_d = {"mlp_mu": mlp_mu, "mlp_sd": mlp_sd}
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                            r = r + write
                            if sm_t is not None:
                                r = r * sm_t
                    else:
                        W = pl.W_mlp_gu if (pl is not None and pl.W_mlp_gu is not None) else T_(
                            ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M_l, d)
                        )
                        Wd = pl.W_mlp_d if (pl is not None and pl.W_mlp_d is not None) else T_(ly.mlp[:, 2])
                        gate, up = reads(
                            r, norm(r), W, l, [("MLP", "gate", 0), ("MLP", "up", M_l)], at, router=mlp_router_t, extra=cell_partial
                        ).split(M_l, -1)
                        act = F.silu(gate) * up
                        for ui, name in ablate_buckets.get((l, "MLP"), ()):
                            act[..., ui] = ablated(name, (B, Tq))
                        write = act @ Wd
                        if sm_t is not None:
                            write = write * sm_t
                        mlp_write_br = write
                        if not logits_only:
                            if defer_units:
                                _, _, _, _, _, mlp_names = _layer_names(l, ly.mixer, H, D, M_l)
                                for u, name in enumerate(mlp_names):
                                    run.units.defer(name, _column, act, u)
                                    if sm_t is not None:
                                        run.writes.defer(name, _write_masked, act, Wd, u, sm_t)
                                    else:
                                        run.writes.defer(name, _write, act, Wd, u)
                            if keep_layer_l:
                                if writes_only:
                                    run.layers[l]["mlp write"] = write
                                elif slim_cache and not keep_mlp:
                                    m_f = act.float()
                                    mlp_d = {
                                        "mlp_mu": m_f.mean(dim=(0, 1)),
                                        "mlp_sd": m_f.std(dim=(0, 1), unbiased=False),
                                    }
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                                else:
                                    mlp_d = {"mlp": act}
                                    if not drop_writes:
                                        mlp_d["mlp write"] = write
                                    run.layers[l].update(mlp_d)
                        r = r + write
                        if sm_t is not None:
                            r = r * sm_t

        if mlp_site_idx >= start:
            if inject_resid and (l, "mlp") in inject_resid:
                inj_m = inject_resid[(l, "mlp")]
                if inj_m.device != dev or inj_m.dtype != dtype:
                    inj_m = inj_m.to(device=dev, dtype=dtype)
                if inj_m.ndim == 1:
                    inj_m = inj_m.view(1, 1, int(inj_m.shape[0]))
                elif inj_m.ndim == 2:
                    inj_m = inj_m.unsqueeze(0)
                if inj_m.shape[1] != Tq and Tq == 1:
                    inj_m = inj_m[:, -1:]
                if sm_t is not None:
                    inj_m = inj_m * sm_t
                if use_br and tuple(inj_m.shape[:2]) != (B, Tq):
                    inj_m = inj_m.expand(B, Tq, d)
                mlp_write_br = inj_m if mlp_write_br is None else (mlp_write_br + inj_m)
                if not use_br:
                    r = r + inj_m
                    if sm_t is not None:
                        r = r * sm_t

            if use_br:
                if mlp_write_br is not None:
                    cell_partial = cell_partial + mlp_write_br
                if sm_t is not None and cell_partial is not None:
                    cell_partial = cell_partial * sm_t
                if (l + 1) % K_br == 0 or l == L - 1:
                    _append_bank(cell_partial)
                    cell_partial = None

    if stop_site is not None and not logits_only and stop_idx < order["output"]:
        while len(run.layers) < L:
            run.layers.append({})
        return run

    readout_router_t: tuple[torch.Tensor, torch.Tensor] | None = None
    if use_br:
        if not logits_only:
            run.br_state["output"] = (len(bank_sources), cell_partial)
        at_f = slice(-1, None) if last else every
        if lst.readout_router is not None:
            rt_b_dt = br_acc_dt
            if prepared is not None and prepared.readout_router_q_acc is not None:
                rq = prepared.readout_router_q_acc
            elif prepared is not None and prepared.readout_router_q is not None:
                rq = prepared.readout_router_q
            else:
                rq = _to_tensor(lst.readout_router[0], dev, rt_b_dt)
            rb = prepared.readout_router_b if (prepared is not None and prepared.readout_router_b is not None) else _to_tensor(lst.readout_router[1], dev, rt_b_dt)
            readout_router_t = (rq, rb)
            r = _route_cached_banks(at_f, rq, rb)
        else:
            final_srcs = [s[:, at_f] if s.shape[1] > 1 and at_f != every else s for s in bank_sources]
            r = sum(final_srcs[1:], final_srcs[0])
        if sm_t is not None:
            r = r * sm_t

    if not logits_only:
        run.resid["output"] = r
    if inject_resid:
        for out_key in ((None, "output"), (-1, "output")):
            inj_o = inject_resid.get(out_key)
            if inj_o is not None:
                if inj_o.device != dev or inj_o.dtype != dtype:
                    inj_o = inj_o.to(device=dev, dtype=dtype)
                if inj_o.ndim == 1:
                    inj_o = inj_o.view(1, 1, int(inj_o.shape[0]))
                elif inj_o.ndim == 2:
                    inj_o = inj_o.unsqueeze(0)
                Tq_o = int(r.shape[1])
                if inj_o.shape[1] != Tq_o and Tq_o == 1:
                    inj_o = inj_o[:, -1:]
                if sm_t is not None:
                    inj_o = inj_o * sm_t
                r = r + inj_o
                if sm_t is not None:
                    r = r * sm_t
    swap = patch.get(("output", "read"))
    if swap:
        at = slice(-1, None) if last else every
        r = _patched_resid(r, swap, at, cur_site_idx=order["output"], router=readout_router_t, extra=None)
    nr_out = norm(r)
    if return_hidden:
        run.logits = nr_out if lst.readout == "all" else nr_out[:, -1:]
        return run
    reads_t = prepared.reads if prepared is not None else T_(lst.reads)
    logits = nr_out @ reads_t.T
    run.logits = logits if lst.readout == "all" else logits[:, -1]
    return run


def br_state_with_delta(
    lst: Listing,
    base_run: Run,
    site: str,
    delta: torch.Tensor,
) -> tuple[str, tuple[list[torch.Tensor], torch.Tensor | None]]:
    """Compute the exact block-routing state `(next_site, (banks_at_next, partial_at_next))`
    resulting from adding a single-site residual perturbation `+delta` to `site` (`"L{l} attn"`
    or `"L{l} mlp"`), ready to pass as `start_site=next_site, br_init=(banks_at_next, partial_at_next)`
    into `interpret(...)`.

    Handles interior sites, block-closing boundaries (`(l + 1) % K_br == 0`), the final layer
    (`next_site == "output"`), `mlp_dim == 0`, and `readout == "last"`.
    """
    K_br = lst.routing_block_size
    if K_br <= 0:
        raise ValueError("br_state_with_delta requires a listing with routing_block_size > 0")
    L, M = lst.n_layers, lst.mlp_dim
    order = _site_order(L, M)
    if site not in order or site == "output":
        raise ValueError(f"site must be a layer sublayer site ('L{{l}} attn' or 'L{{l}} mlp'), got {site!r}")
    parts = site.split()
    l = int(parts[0][1:])
    kind = parts[1]
    sites_list = list(order)
    next_site = sites_list[order[site] + 1]
    n_fin, cp_next = base_run.br_state[next_site]

    def _align_delta(target: torch.Tensor) -> torch.Tensor:
        dt = delta
        if dt.device != target.device or dt.dtype != target.dtype:
            dt = dt.to(device=target.device, dtype=target.dtype)
        if dt.shape[1] != target.shape[1] and target.shape[1] == 1:
            dt = dt[:, -1:]
        return dt

    closes = (kind == "mlp" or M == 0) and (((l + 1) % K_br == 0) or (l == L - 1))
    if closes:
        last_bank = base_run.br_banks[n_fin - 1]
        banks_at_next = [base_run.br_banks[k] for k in range(n_fin - 1)] + [last_bank + _align_delta(last_bank)]
        return next_site, (banks_at_next, None)

    assert cp_next is not None
    banks_at_next = [base_run.br_banks[k] for k in range(n_fin)]
    return next_site, (banks_at_next, cp_next + _align_delta(cp_next))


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
