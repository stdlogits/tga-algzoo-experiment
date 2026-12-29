"""RelP R-lens, S-lens, bGDN delta-rule unrolling, and bTGA pair credits for etaoin Listings.

Delegates all core math to ``stdlogits/core``:
- ``sprout.diagnostics``: :class:`UnrolledBGDN`, :func:`unroll_bgdn`,
  :func:`bgdn_slot_to_ov_energy`, and :func:`btga_pair_credits`.
- ``relp``: zero-copy :func:`listing_to_spec` adapter producing a :class:`relp.StackSpec`.
- ``rslens``: :func:`rslens.transport.fit_rs_lenses` for RelP-linearized forward (**S-lens**) and
  reverse (**R-lens**) Jacobian transport and residual covariances, plus ``rslens.metric`` for
  :func:`polar_matrix`, :func:`readout_gram`, and :func:`read_metric_matrix`.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)
from rslens import hessian as rslens_hessian
from rslens import metric as rslens_metric
from rslens import transport as rslens_transport
from sprout.diagnostics import (
    UnrolledBGDN,
    UnrolledBKDA,
    bgdn_slot_to_ov_energy,
    bkda_slot_to_ov_energy,
    unroll_bgdn,
    unroll_bkda,
)
from sprout.diagnostics import btga_pair_credits as _sprout_btga_pair_credits
from sprout.gdn_ops import causal_depthwise_conv, gdn_decay
from sprout.kda_ops import kda_decay

from tga_algzoo.etaoin import asm
from tga_algzoo.runtime import configure_cuda_backend

EPS = asm.EPS


@torch.no_grad()
def unroll_bgdn_layer(
    ly: asm.Layer,
    r_in: torch.Tensor,
    *,
    eps: float = EPS,
) -> UnrolledBGDN:
    """Unroll one etaoin ``bGDN`` layer via :func:`sprout.diagnostics.unroll_bgdn`."""
    assert ly.mixer == "bgdn"
    dev = r_in.device
    calc_dt = torch.float64 if (r_in.dtype == torch.float64 and dev.type != "mps") else torch.float32
    B, T, d = r_in.shape
    H, D = ly.heads, ly.head_dim
    HD = H * D

    def T_(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=calc_dt, device=dev)

    nr = F.rms_norm(r_in.to(calc_dt), (d,), None, eps)
    W_qkv = torch.cat(
        [
            T_(ly.q.reshape(HD, d)),
            T_(ly.k.reshape(HD, d)),
            T_(ly.ov[:, :, 1].reshape(HD, d)),
        ],
        dim=0,
    )
    qkv_conv = torch.cat(
        [
            T_(ly.q_conv.reshape(HD, -1)),
            T_(ly.k_conv.reshape(HD, -1)),
            T_(ly.v_conv.reshape(HD, -1)),
        ],
        dim=0,
    )
    qkv_pre = causal_depthwise_conv(nr @ W_qkv.T, qkv_conv)
    q_pre, k_pre, v_pre = qkv_pre.split(HD, dim=-1)
    q_act = F.silu(q_pre).reshape(B, T, H, D)
    k_act = F.silu(k_pre).reshape(B, T, H, D)
    v_act = F.silu(v_pre).reshape(B, T, H, D)

    q_u = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + eps)
    k_u = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + eps)
    q_routed = torch.matmul(q_u.transpose(1, 2), T_(ly.B))
    k_h = k_u.transpose(1, 2)
    v_h = v_act.transpose(1, 2)

    raw_a = nr @ T_(ly.a_read).T
    raw_b = nr @ T_(ly.b_read).T
    decay = gdn_decay(raw_a, T_(ly.A_log), T_(ly.dt_bias)).transpose(1, 2)
    beta = 2.0 * torch.sigmoid(raw_b).transpose(1, 2)
    g_pre = nr @ T_(ly.ov[:, :, 0].reshape(HD, d)).T

    return unroll_bgdn(q_routed, k_h, v_h, decay, beta, g_pre=g_pre, eps=eps)


@torch.no_grad()
def unroll_bkda_layer(
    ly: asm.Layer,
    r_in: torch.Tensor,
    *,
    eps: float = EPS,
    decay_lower_bound: float | None = None,
) -> UnrolledBKDA:
    """Unroll one etaoin ``bKDA`` layer via :func:`sprout.diagnostics.unroll_bkda`.

    Pass ``decay_lower_bound=lst.kda_decay_lower_bound`` when unrolling a listing trained
    with a bounded decay gate, since :class:`asm.Layer` does not carry listing-level flags.
    """
    assert ly.mixer == "bkda"
    dev = r_in.device
    calc_dt = torch.float64 if (r_in.dtype == torch.float64 and dev.type != "mps") else torch.float32
    B, T, d = r_in.shape
    H, D = ly.heads, ly.head_dim
    HD = H * D

    def T_(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=calc_dt, device=dev)

    nr = F.rms_norm(r_in.to(calc_dt), (d,), None, eps)
    W_all = T_(
        np.concatenate(
            [
                ly.q.reshape(HD, d),
                ly.k.reshape(HD, d),
                ly.ov[:, :, 1].reshape(HD, d),
                ly.a_read.reshape(HD, d),
                ly.b_read,
                ly.ov[:, :, 0].reshape(HD, d),
            ],
            axis=0,
        )
    )
    qkv_conv = T_(
        np.concatenate(
            [
                ly.q_conv.reshape(HD, -1),
                ly.k_conv.reshape(HD, -1),
                ly.v_conv.reshape(HD, -1),
            ],
            axis=0,
        )
    )
    qkv_lin, raw_f_flat, raw_b, g_pre = (nr @ W_all.T).split((3 * HD, HD, H, HD), dim=-1)
    qkv_pre = causal_depthwise_conv(qkv_lin, qkv_conv)
    q_pre, k_pre, v_pre = qkv_pre.split(HD, dim=-1)
    q_act = F.silu(q_pre).reshape(B, T, H, D)
    k_act = F.silu(k_pre).reshape(B, T, H, D)
    v_act = F.silu(v_pre).reshape(B, T, H, D)

    q_u = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + eps)
    k_u = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + eps)
    q_routed = torch.matmul(q_u.transpose(1, 2), T_(ly.B))
    k_h = k_u.transpose(1, 2)
    v_h = v_act.transpose(1, 2)

    raw_f = raw_f_flat.reshape(B, T, H, D)
    decay = kda_decay(raw_f, T_(ly.A_log), T_(ly.dt_bias), lower_bound=decay_lower_bound).transpose(1, 2)
    beta = 2.0 * torch.sigmoid(raw_b).transpose(1, 2)

    return unroll_bkda(q_routed, k_h, v_h, decay, beta, g_pre=g_pre, eps=eps)


@torch.no_grad()
def btga_pair_credits(
    ly: asm.Layer,
    q: torch.Tensor,
    k: torch.Tensor,
    A: torch.Tensor,
    *,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-``(Q_i, K_j)`` attention-neuron pair credits ``[H, D, D]`` via ``sprout.diagnostics``."""
    assert ly.mixer == "btga"
    B_h = torch.as_tensor(np.ascontiguousarray(ly.B), dtype=q.dtype, device=A.device)
    if q.shape[1] == 1 and k.shape[1] > 1:
        dev = A.device
        w_dt = torch.float64 if (q.dtype == torch.float64 and dev.type != "mps") else torch.float32
        B, _, H, D = q.shape
        qf = q.to(device=dev, dtype=w_dt).permute(0, 2, 1, 3)  # [B, H, 1, D]
        kf = k.to(device=dev, dtype=w_dt).permute(0, 2, 1, 3)  # [B, H_kv, T_k, D]
        if kf.shape[1] != H:
            if kf.shape[1] < 1 or H % kf.shape[1] != 0:
                raise ValueError(f"q heads ({H}) must be divisible by k heads ({kf.shape[1]})")
            kf = kf.repeat_interleave(H // kf.shape[1], dim=1)
        Af = A.to(device=dev, dtype=w_dt)  # [B, H, 1, T_k]
        Bf = B_h.to(device=dev, dtype=w_dt)
        # A single final-position query sees all T_k keys (causal or non-causal), so the uniform
        # mean over shifted keys is identically zero.
        kf_shifted = kf - kf.mean(dim=2, keepdim=True)
        k_mean = torch.matmul(Af, kf_shifted)  # [B, H, 1, D]
        k2_mean = torch.matmul(Af, kf_shifted.square())
        k_dev2 = (k2_mean - k_mean.square()).clamp_min(0.0) + k_mean.square()
        scale = D**-0.5
        pair_ms = torch.einsum("bhti,bhtj->hij", qf.square(), k_dev2) / max(1, B)
        rms_credit = (Bf.abs() * scale) * pair_ms.clamp_min(0.0).sqrt()
        lift = torch.einsum("bhti,bhtj->hij", qf, k_mean) / max(1, B)
        signed_credit = (Bf * scale) * lift
        return rms_credit, signed_credit
    return _sprout_btga_pair_credits(q, k, A, qk_bilinear=B_h, causal=causal)


def embed_gram(W_E: np.ndarray | torch.Tensor, *, chunk: int = 16384) -> np.ndarray:
    """``[d, d]`` float64 centred embedding Gram ``W_bar_E^T W_bar_E`` via ``rslens.metric.embed_gram``."""
    Wt = W_E if isinstance(W_E, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(W_E), dtype=torch.float64)
    return rslens_metric.embed_gram(Wt, chunk=chunk).cpu().numpy()


def polar_matrix(
    K: np.ndarray,
    gram: np.ndarray,
    sigma_out: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """``[d, d]`` float64 zero-tuning Hessian-floored polar whitener via ``rslens.metric.polar_matrix``."""
    Kt = torch.as_tensor(np.ascontiguousarray(K), dtype=torch.float64)
    Gt = torch.as_tensor(np.ascontiguousarray(gram), dtype=torch.float64)
    St = torch.as_tensor(np.ascontiguousarray(sigma_out), dtype=torch.float64)
    return rslens_metric.polar_matrix(Kt, Gt, St, device=device).cpu().numpy()


def readout_gram(W_U: np.ndarray | torch.Tensor, *, chunk: int = 16384) -> np.ndarray:
    """``[d, d]`` float64 centred unembedding Gram ``W_bar_U^T W_bar_U`` via ``rslens.metric.readout_gram``."""
    Wt = W_U if isinstance(W_U, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(W_U), dtype=torch.float64)
    return rslens_metric.readout_gram(Wt, chunk=chunk).cpu().numpy()


def read_metric_matrix(
    J: np.ndarray,
    S_cov: np.ndarray,
    gram: np.ndarray,
    sigma_in: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """``[d, d]`` float64 zero-tuning Hessian-floored R-lens read metric via ``rslens.metric.read_metric_matrix``.

    Converts raw residual covariance ``S_cov`` to the SPD residual metric ``S = Sigma^{1/2}`` via
    :func:`rslens.metric.from_cov` before delegating to ``rslens.metric.read_metric_matrix``, then
    rescales ``G`` to unit mean diagonal (``tr(G)/d == 1``) so the metric stays strictly
    equivariant under arbitrary orthogonal reframings ``Q``.
    """
    Jt = torch.as_tensor(np.ascontiguousarray(J), dtype=torch.float64)
    St = torch.as_tensor(np.ascontiguousarray(S_cov), dtype=torch.float64)
    Gt = torch.as_tensor(np.ascontiguousarray(gram), dtype=torch.float64)
    Ht = torch.as_tensor(np.ascontiguousarray(sigma_in), dtype=torch.float64)
    S_spd, _, _ = rslens_metric.from_cov(St, device=device)
    G = rslens_metric.read_metric_matrix(Jt, S_spd, Gt, Ht, device=device)
    md = G.diagonal().mean()
    if float(md.item()) > 1e-12:
        G = G / md
    return G.cpu().numpy()


def listing_to_spec(
    lst: asm.Listing,
    prepared: asm.PreparedListing | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> StackSpec:
    """Zero-copy adapter from an etaoin :class:`Listing` (+ optional :class:`PreparedListing`) to :class:`relp.StackSpec`."""
    if any(ly.mixer == "bkda" for ly in lst.layers):
        raise NotImplementedError(
            "listing_to_spec does not yet support bkda layers (relp-lm has no KDASpec)"
        )
    if prepared is not None and device is None:
        dev = prepared.device
    else:
        dev = torch.device("cpu") if device is None else torch.device(device)
    if dtype is None:
        dt = prepared.dtype if prepared is not None else torch.float32
    else:
        dt = dtype
    if dev.type == "mps" and dt == torch.float64:
        dt = torch.float32

    use_prep = prepared is not None and prepared.device == dev and prepared.dtype == dt

    def T_(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    L, d = lst.n_layers, lst.d
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    unit_norm = NormSpec(weight=None, eps=EPS)

    def _router_spec(
        rt: tuple[np.ndarray, np.ndarray] | None,
        prep_q: torch.Tensor | None = None,
        prep_b: torch.Tensor | None = None,
    ) -> RouterSpec | None:
        if not use_br or rt is None:
            return None
        q_t = prep_q if (use_prep and prep_q is not None) else T_(rt[0])
        b_t = prep_b if (use_prep and prep_b is not None) else T_(rt[1])
        return RouterSpec(query=q_t, bias=b_t, eps=EPS)

    blocks: list[BlockSpec] = []
    for l, ly in enumerate(lst.layers):
        pl = prepared.layers[l] if use_prep and prepared is not None else None
        H, D = ly.heads, ly.head_dim
        lh = list(pl.live_heads) if pl is not None else [h for h in range(H) if ly.ov[h, :, 2].any()]

        mixer: AttentionSpec | DeltaNetSpec | None
        if not lh:
            mixer = None
        elif ly.mixer == "btga":
            Hl = len(lh)
            HlD = Hl * D
            if (
                pl is not None
                and Hl == H
                and pl.W_qg is not None
                and pl.W_kv is not None
                and pl.Wo is not None
                and pl.gamma is not None
                and pl.B is not None
            ):
                wq, w_gate = pl.W_qg.split(HlD, dim=0)
                wk, wv = pl.W_kv.split(HlD, dim=0)
                wo = pl.Wo.T
                gamma_t = pl.gamma
                B_t = pl.B
            elif (
                pl is not None
                and len(pl.live_q_cols) == D
                and len(pl.live_k_cols) == D
                and len(pl.live_ov_cols) == D
                and pl.W_q_sub is not None
                and pl.W_k_sub is not None
                and pl.W_g_sub is not None
                and pl.W_v_sub is not None
                and pl.Wo_sub is not None
                and pl.gamma_sub is not None
                and pl.B_sub is not None
            ):
                wq = pl.W_q_sub
                wk = pl.W_k_sub
                w_gate = pl.W_g_sub
                wv = pl.W_v_sub
                wo = pl.Wo_sub.T
                gamma_t = pl.gamma_sub
                B_t = pl.B_sub
            else:
                wq = T_(ly.q[lh].reshape(HlD, d))
                wk = T_(ly.k[lh].reshape(HlD, d))
                w_gate = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                wv = T_(ly.ov[lh, :, 1].reshape(HlD, d))
                wo = T_(ly.ov[lh, :, 2].reshape(HlD, d)).T
                gamma_t = T_(ly.gamma[lh])
                B_t = T_(ly.B[lh])
            mixer = AttentionSpec(
                wo=wo,
                n_heads=Hl,
                n_kv_heads=Hl,
                head_dim=D,
                scaling=D**-0.5,
                wq=wq,
                wk=wk,
                wv=wv,
                w_gate=w_gate,
                q_norm=NormSpec(weight=gamma_t, eps=EPS),
                k_norm=unit_norm,
                qk_silu=True,
                B=B_t,
                causal=lst.causal,
            )
        elif ly.mixer == "bkda":
            raise NotImplementedError(
                "listing_to_spec does not yet support bkda layers (relp-lm has no KDASpec)"
            )
        else:
            Hl = len(lh)
            HlD = Hl * D
            if (
                pl is not None
                and pl.W_all_sub is not None
                and pl.W_g_sub is not None
                and pl.Wo_sub is not None
                and pl.qkv_conv_sub is not None
                and pl.A_log_sub is not None
                and pl.dt_bias_sub is not None
                and pl.B_sub is not None
            ):
                w_qkv = pl.W_all_sub[: 3 * HlD]
                w_a = pl.W_all_sub[3 * HlD : 3 * HlD + Hl]
                w_b = pl.W_all_sub[3 * HlD + Hl :]
                w_z = pl.W_g_sub
                w_out = pl.Wo_sub.T
                conv_w = pl.qkv_conv_sub
                A_log_t = pl.A_log_sub
                dt_bias_t = pl.dt_bias_sub
                B_t = pl.B_sub
            else:
                w_qkv = T_(
                    np.concatenate(
                        [
                            ly.q[lh].reshape(HlD, d),
                            ly.k[lh].reshape(HlD, d),
                            ly.ov[lh, :, 1].reshape(HlD, d),
                        ],
                        axis=0,
                    )
                )
                w_a = T_(ly.a_read[lh])
                w_b = T_(ly.b_read[lh])
                w_z = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                w_out = T_(ly.ov[lh, :, 2].reshape(HlD, d)).T
                conv_w = T_(
                    np.concatenate(
                        [
                            ly.q_conv[lh].reshape(HlD, lst.conv_size),
                            ly.k_conv[lh].reshape(HlD, lst.conv_size),
                            ly.v_conv[lh].reshape(HlD, lst.conv_size),
                        ],
                        axis=0,
                    )
                )
                A_log_t = T_(ly.A_log[lh])
                dt_bias_t = T_(ly.dt_bias[lh])
                B_t = T_(ly.B[lh])
            mixer = DeltaNetSpec(
                w_qkv=w_qkv,
                w_z=w_z,
                w_a=w_a,
                w_b=w_b,
                w_out=w_out,
                conv_w=conv_w,
                A_log=A_log_t,
                dt_bias=dt_bias_t,
                num_k_heads=Hl,
                num_v_heads=Hl,
                head_k_dim=D,
                head_v_dim=D,
                out_norm=unit_norm,
                B=B_t,
                gate_act="sigmoid",
                beta_scale=2.0,
                eps=EPS,
            )

        lm = (
            list(pl.live_mlp)
            if pl is not None
            else ([u for u in range(lst.mlp_dim) if ly.mlp[u, 2].any()] if lst.mlp_dim else [])
        )
        mlp: DenseMLPSpec | None
        if not lm:
            mlp = None
        elif pl is not None and pl.W_mlp_gu_sub is not None and pl.W_mlp_d_sub is not None:
            Ml = len(lm)
            wg, wu = pl.W_mlp_gu_sub.split(Ml, dim=0)
            wd = pl.W_mlp_d_sub.T
            mlp = DenseMLPSpec(wg=wg, wu=wu, wd=wd, act_name="silu")
        else:
            mlp = DenseMLPSpec(
                wg=T_(ly.mlp[lm, 0]),
                wu=T_(ly.mlp[lm, 1]),
                wd=T_(ly.mlp[lm, 2]).T,
                act_name="silu",
            )

        opens = use_br and (l % K_br == 0)
        closes = use_br and ((l + 1) % K_br == 0 or l == L - 1)
        attn_rt = _router_spec(
            ly.attn_router,
            None if pl is None else pl.attn_router_q,
            None if pl is None else pl.attn_router_b,
        )
        mlp_rt = _router_spec(
            ly.mlp_router,
            None if pl is None else pl.mlp_router_q,
            None if pl is None else pl.mlp_router_b,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l,
                mixer=mixer,
                mlp=mlp,
                n1=unit_norm,
                n2=unit_norm,
                attn_router=attn_rt,
                mlp_router=mlp_rt,
                opens_cell=opens,
                closes_cell=closes,
            )
        )

    # Always expose the listing's embed weight (even [1, d] for continuous listings) so rslens
    # preserves `(dev, dt)` when layer 0 has no live mixer or MLP.
    embed_w = prepared.embed if (use_prep and prepared is not None) else T_(lst.embed)
    pos_w = (
        (prepared.pos if (use_prep and prepared is not None and prepared.pos is not None) else T_(lst.pos))
        if lst.pos_embed
        else None
    )
    reads_w = prepared.reads if (use_prep and prepared is not None) else T_(lst.reads)
    ro_rt = _router_spec(
        lst.readout_router,
        None if prepared is None else prepared.readout_router_q,
        None if prepared is None else prepared.readout_router_b,
    )
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=embed_w,
        embed_pos_weight=pos_w,
        final_norm=unit_norm,
        unembed_weight=reads_w,
        readout_router=ro_rt,
        routing_block_size=K_br if use_br else 0,
    )


_W_CACHE_MAX: int = 8


@dataclass
class RSLenses:
    """RelP-linearized dual S-lens (input space) and R-lens (output space) per sublayer.

    Exposes float64 NumPy Jacobian/covariance arrays matching ``tga_algzoo``'s decompiler/peeler
    conventions while delegating all polar, Gram, and read-metric math to ``rslens.metric`` and
    aligning site pairing strictly with :class:`rslens.metric.RSLenses`:
    - ``S_attn[l]`` (``in[l]``) / ``S_mlp[l]`` (``mid[l]``) / ``S_out_all[l]`` (``out[l]``):
      forward Jacobians from embedding space to layer ``l``'s attn input, MLP input (attn output),
      and MLP output.
    - ``R_in[l]`` / ``R_attn[l]`` / ``R_mid[l]`` / ``R_mlp[l]`` (``out[l]``):
      reverse Jacobians from layer ``l``'s attn input, attn output, MLP input, and MLP output to
      final pre-norm.
    """

    S_attn: np.ndarray
    S_mlp: np.ndarray
    R_attn: np.ndarray
    R_mlp: np.ndarray
    s2_attn: np.ndarray
    s2_mlp: np.ndarray
    s2_out: np.ndarray
    cov_attn: np.ndarray | None = None
    cov_mlp: np.ndarray | None = None
    cov_out: np.ndarray | None = None
    S_out: np.ndarray | None = None
    HR_attn_out: np.ndarray | None = None
    HR_attn_in: np.ndarray | None = None
    HR_mlp_out: np.ndarray | None = None
    HR_mlp_in: np.ndarray | None = None
    HS_attn_out: np.ndarray | None = None
    HS_attn_in: np.ndarray | None = None
    HS_mlp_out: np.ndarray | None = None
    HS_mlp_in: np.ndarray | None = None
    HS_out_out: np.ndarray | None = None
    HS_out_in: np.ndarray | None = None
    S_out_all: np.ndarray | None = None
    R_in: np.ndarray | None = None
    R_mid: np.ndarray | None = None
    HR_in_out: np.ndarray | None = None
    HR_in_in: np.ndarray | None = None
    HR_mid_out: np.ndarray | None = None
    HR_mid_in: np.ndarray | None = None
    HS_out_all_out: np.ndarray | None = None
    HS_out_all_in: np.ndarray | None = None
    is_bar: bool = False
    mean_readout_rw: np.ndarray | None = None
    mean_attn_rw: list[np.ndarray | None] = field(default_factory=list)
    mean_mlp_rw: list[np.ndarray | None] = field(default_factory=list)
    _core: rslens_metric.RSLenses | None = field(default=None, repr=False)
    _s_cond_cache: dict[tuple[str, int], np.ndarray] = field(default_factory=dict, repr=False)
    _r_cond_cache: dict[tuple[str, int], np.ndarray] = field(default_factory=dict, repr=False)
    _polar_cache: OrderedDict[
        tuple[Any, ...],
        tuple[weakref.ref[torch.Tensor], dict[tuple[str, int], np.ndarray]],
    ] = field(default_factory=OrderedDict, repr=False)
    _gram_cache: OrderedDict[
        tuple[Any, ...],
        tuple[weakref.ref[torch.Tensor], np.ndarray],
    ] = field(default_factory=OrderedDict, repr=False)
    _embed_gram_cache: OrderedDict[
        tuple[Any, ...],
        tuple[weakref.ref[torch.Tensor], np.ndarray],
    ] = field(default_factory=OrderedDict, repr=False)
    _read_metric_cache: OrderedDict[
        tuple[Any, ...],
        tuple[weakref.ref[torch.Tensor], dict[tuple[str, int], np.ndarray]],
    ] = field(default_factory=OrderedDict, repr=False)

    def clear_caches(self) -> None:
        self._s_cond_cache.clear()
        self._r_cond_cache.clear()
        self._polar_cache.clear()
        self._gram_cache.clear()
        self._embed_gram_cache.clear()
        self._read_metric_cache.clear()

    @property
    def n_layers(self) -> int:
        return int(self.S_attn.shape[0])

    @staticmethod
    def _w_cache_key(W: np.ndarray | torch.Tensor) -> tuple[Any, ...] | None:
        if isinstance(W, torch.Tensor):
            return (
                id(W),
                int(W.data_ptr()),
                int(W._version),
                tuple(int(s) for s in W.shape),
                str(W.device),
                str(W.dtype),
            )
        return None

    def _make_w_ref(
        self,
        w_key: tuple[Any, ...],
        W: torch.Tensor,
    ) -> weakref.ref[torch.Tensor] | None:
        self_ref = weakref.ref(self)

        def _evict(r: weakref.ref[torch.Tensor]) -> None:
            owner = self_ref()
            if owner is not None:
                for cache in (
                    owner._gram_cache,
                    owner._embed_gram_cache,
                    owner._read_metric_cache,
                    owner._polar_cache,
                ):
                    cur = cache.get(w_key)
                    if cur is not None and (cur[0] is r or cur[0]() is None):
                        cache.pop(w_key, None)

        try:
            return weakref.ref(W, _evict)
        except TypeError:
            return None

    def _bucket_for(
        self,
        cache: OrderedDict[
            tuple[Any, ...],
            tuple[weakref.ref[torch.Tensor], dict[tuple[str, int], np.ndarray]],
        ],
        w_key: tuple[Any, ...] | None,
        W: np.ndarray | torch.Tensor,
    ) -> dict[tuple[str, int], np.ndarray] | None:
        if w_key is None or not isinstance(W, torch.Tensor):
            return None
        entry = cache.get(w_key)
        if entry is not None:
            ref, bucket = entry
            if ref() is W:
                cache.move_to_end(w_key)
                return bucket
            cache.pop(w_key, None)
        ref_new = self._make_w_ref(w_key, W)
        if ref_new is None:
            return None
        bucket: dict[tuple[str, int], np.ndarray] = {}
        cache[w_key] = (ref_new, bucket)
        cache.move_to_end(w_key)
        while len(cache) > _W_CACHE_MAX:
            cache.popitem(last=False)
        return bucket

    @staticmethod
    def _resolve_read_point(site: str) -> str:
        if site in ("attn", "in"):
            return "in"
        if site in ("mlp", "mid"):
            return "mid"
        if site == "out":
            return "out"
        raise ValueError(f"Unknown read site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    @staticmethod
    def _resolve_s_write_point(site: str) -> str:
        if site in ("attn", "mid"):
            return "mid"
        if site in ("mlp", "out"):
            return "out"
        if site == "in":
            return "in"
        raise ValueError(f"Unknown S-write site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    @staticmethod
    def _resolve_r_write_point(site: str) -> str:
        if site == "attn":
            return "attn"
        if site == "mid":
            return "mid"
        if site in ("mlp", "out"):
            return "out"
        if site == "in":
            return "in"
        raise ValueError(f"Unknown R-write site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    def _canon_s_key(self, point: str, l: int) -> tuple[str, int]:
        li = int(l)
        if point == "in" and li > 0:
            return ("out", li - 1)
        return (point, li)

    def _canon_r_key(self, point: str, l: int) -> tuple[str, int]:
        li = int(l)
        if point == "in" and li > 0:
            has_own_r = self.R_in is not None and li < int(self.R_in.shape[0])
            has_own_h = self.HR_in_out is not None and li < int(self.HR_in_out.shape[0])
            if (not has_own_r) and (not has_own_h):
                return ("out", li - 1)
        if point == "attn" and (not self.is_bar):
            return ("mid", li)
        return (point, li)

    def _s_at(self, point: str, l: int) -> np.ndarray:
        li = int(l)
        L = self.n_layers
        if point == "in":
            return self.S_attn[li]
        if point == "mid":
            return self.S_mlp[li]
        if point == "out":
            if self.S_out_all is not None:
                return self.S_out_all[li]
            if li + 1 < L:
                return self.S_attn[li + 1]
            if self.S_out is not None:
                return self.S_out
            return self.S_mlp[li]
        raise ValueError(f"Unknown S-lens point {point!r}; expected 'in', 'mid', or 'out'")

    def _hs_at(self, point: str, l: int) -> tuple[np.ndarray, np.ndarray]:
        li = int(l)
        L = self.n_layers
        d = int(self.S_attn.shape[-1])
        z = np.zeros((d, d), dtype=np.float64)
        if point == "in":
            so = z if self.HS_attn_out is None else self.HS_attn_out[li]
            si = z if self.HS_attn_in is None else self.HS_attn_in[li]
            return so, si
        if point == "mid":
            so = z if self.HS_mlp_out is None else self.HS_mlp_out[li]
            si = z if self.HS_mlp_in is None else self.HS_mlp_in[li]
            return so, si
        if point == "out":
            if self.HS_out_all_out is not None and self.HS_out_all_in is not None:
                return self.HS_out_all_out[li], self.HS_out_all_in[li]
            if li + 1 < L:
                so = z if self.HS_attn_out is None else self.HS_attn_out[li + 1]
                si = z if self.HS_attn_in is None else self.HS_attn_in[li + 1]
                return so, si
            so = z if self.HS_out_out is None else self.HS_out_out
            si = z if self.HS_out_in is None else self.HS_out_in
            return so, si
        raise ValueError(f"Unknown S-Hessian point {point!r}; expected 'in', 'mid', or 'out'")

    def _r_at(self, point: str, l: int) -> np.ndarray:
        li = int(l)
        if point == "in":
            if self.R_in is not None and li < int(self.R_in.shape[0]):
                return self.R_in[li]
            if li > 0:
                return self.R_mlp[li - 1]
            return self.R_attn[0]
        if point == "attn":
            return self.R_attn[li]
        if point == "mid":
            if self.R_mid is not None:
                return self.R_mid[li]
            return self.R_attn[li]
        if point == "out":
            return self.R_mlp[li]
        raise ValueError(f"Unknown R-lens point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _hr_at(self, point: str, l: int) -> tuple[np.ndarray, np.ndarray]:
        li = int(l)
        d = int(self.R_attn.shape[-1])
        z = np.zeros((d, d), dtype=np.float64)
        if point == "in":
            if self.HR_in_out is not None and self.HR_in_in is not None and li < int(self.HR_in_out.shape[0]):
                return self.HR_in_out[li], self.HR_in_in[li]
            if li > 0:
                so = z if self.HR_mlp_out is None else self.HR_mlp_out[li - 1]
                si = z if self.HR_mlp_in is None else self.HR_mlp_in[li - 1]
                return so, si
            so = z if self.HR_attn_out is None else self.HR_attn_out[0]
            si = z if self.HR_attn_in is None else self.HR_attn_in[0]
            return so, si
        if point == "attn":
            so = z if self.HR_attn_out is None else self.HR_attn_out[li]
            si = z if self.HR_attn_in is None else self.HR_attn_in[li]
            return so, si
        if point == "mid":
            if self.HR_mid_out is not None and self.HR_mid_in is not None:
                return self.HR_mid_out[li], self.HR_mid_in[li]
            so = z if self.HR_attn_out is None else self.HR_attn_out[li]
            si = z if self.HR_attn_in is None else self.HR_attn_in[li]
            return so, si
        if point == "out":
            so = z if self.HR_mlp_out is None else self.HR_mlp_out[li]
            si = z if self.HR_mlp_in is None else self.HR_mlp_in[li]
            return so, si
        raise ValueError(f"Unknown R-Hessian point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _cov_at(self, point: str, l: int) -> np.ndarray:
        li = int(l)
        L = self.n_layers
        if point == "in":
            if li == L:
                return self.cov_out if self.cov_out is not None else np.diag(self.s2_out**2)
            return self.cov_attn[li] if self.cov_attn is not None else np.diag(self.s2_attn[li] ** 2)
        if point in ("mid", "attn"):
            return self.cov_mlp[li] if self.cov_mlp is not None else np.diag(self.s2_mlp[li] ** 2)
        if point == "out":
            return self._cov_at("in", li + 1)
        raise ValueError(f"Unknown covariance point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _embed_gram_for(self, W_E: np.ndarray | torch.Tensor) -> tuple[tuple[Any, ...] | None, np.ndarray]:
        w_key = self._w_cache_key(W_E)
        if w_key is None or not isinstance(W_E, torch.Tensor):
            return None, embed_gram(W_E)
        entry = self._embed_gram_cache.get(w_key)
        if entry is not None:
            ref, gE = entry
            if ref() is W_E:
                self._embed_gram_cache.move_to_end(w_key)
                return w_key, gE
            self._embed_gram_cache.pop(w_key, None)
            self._polar_cache.pop(w_key, None)
        gE = embed_gram(W_E)
        ref_new = self._make_w_ref(w_key, W_E)
        if ref_new is not None:
            self._embed_gram_cache[w_key] = (ref_new, gE)
            self._embed_gram_cache.move_to_end(w_key)
            while len(self._embed_gram_cache) > _W_CACHE_MAX:
                evicted_k, _ = self._embed_gram_cache.popitem(last=False)
                self._polar_cache.pop(evicted_k, None)
        return w_key, gE

    def readout_gram_for(self, W_U: torch.Tensor | np.ndarray) -> np.ndarray:
        """Bounded-cached ``[d, d]`` float64 centred unembedding Gram ``readout_gram(W_U)``."""
        w_key = self._w_cache_key(W_U)
        if w_key is None or not isinstance(W_U, torch.Tensor):
            return readout_gram(W_U)
        entry = self._gram_cache.get(w_key)
        if entry is not None:
            ref, gram = entry
            if ref() is W_U:
                self._gram_cache.move_to_end(w_key)
                return gram
            self._gram_cache.pop(w_key, None)
            self._read_metric_cache.pop(w_key, None)
        gram = readout_gram(W_U)
        ref_new = self._make_w_ref(w_key, W_U)
        if ref_new is not None:
            self._gram_cache[w_key] = (ref_new, gram)
            self._gram_cache.move_to_end(w_key)
            while len(self._gram_cache) > _W_CACHE_MAX:
                evicted_k, _ = self._gram_cache.popitem(last=False)
                self._read_metric_cache.pop(evicted_k, None)
        return gram

    def _s_cond_for(self, l: int, point: str, W_ref: np.ndarray | torch.Tensor) -> np.ndarray:
        key = self._canon_s_key(point, l)
        Sc = self._s_cond_cache.get(key)
        if Sc is None:
            S = self._s_at(key[0], key[1])
            so, si = self._hs_at(key[0], key[1])
            eigh_dev = W_ref.device if (isinstance(W_ref, torch.Tensor) and W_ref.device.type == "cuda") else None
            Sc = (
                rslens_hessian.condition_trace_floor(
                    torch.as_tensor(np.ascontiguousarray(S), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(so), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(si), dtype=torch.float64),
                    sides="both",
                    power=0.5,
                    device=eigh_dev,
                )
                .cpu()
                .numpy()
            )
            self._s_cond_cache[key] = Sc
        return Sc

    def _r_cond_for(self, l: int, point: str, W_ref: np.ndarray | torch.Tensor) -> np.ndarray:
        key = self._canon_r_key(point, l)
        Rc = self._r_cond_cache.get(key)
        if Rc is None:
            R = self._r_at(key[0], key[1])
            so, si = self._hr_at(key[0], key[1])
            eigh_dev = W_ref.device if (isinstance(W_ref, torch.Tensor) and W_ref.device.type == "cuda") else None
            Rc = (
                rslens_hessian.condition_trace_floor(
                    torch.as_tensor(np.ascontiguousarray(R), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(so), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(si), dtype=torch.float64),
                    sides="both",
                    power=0.5,
                    device=eigh_dev,
                )
                .cpu()
                .numpy()
            )
            self._r_cond_cache[key] = Rc
        return Rc

    def _polar_for(self, l: int, point: str, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        w_key, gE = self._embed_gram_for(W_E)
        bucket = self._bucket_for(self._polar_cache, w_key, W_E)
        site_key = self._canon_s_key(point, l)
        P = None if bucket is None else bucket.get(site_key)
        if P is None:
            S = self._s_at(site_key[0], site_key[1])
            so, _ = self._hs_at(site_key[0], site_key[1])
            eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
            P = polar_matrix(S, gE, so, device=eigh_dev)
            if bucket is not None:
                bucket[site_key] = P
        return P

    def _read_metric_for(self, l: int, point: str, W_U: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        site_key = self._canon_r_key(point, l)
        R = self._r_at(site_key[0], site_key[1])
        gram = self.readout_gram_for(W_U)
        w_key = self._w_cache_key(W_U)
        bucket = self._bucket_for(self._read_metric_cache, w_key, W_U)
        G = None if bucket is None else bucket.get(site_key)
        if G is None:
            S_cov = self._cov_at(site_key[0], site_key[1])
            _, si = self._hr_at(site_key[0], site_key[1])
            eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
            G = read_metric_matrix(R, S_cov, gram, si, device=eigh_dev)
            if bucket is not None:
                bucket[site_key] = G
        return R, G

    def r_conditioned(self, layer: int, site: str, W_U: torch.Tensor | np.ndarray) -> np.ndarray:
        """``[d, d]`` float64 two-sided trace-floor conditioned R-lens at ``(layer, site)``."""
        pt = self._resolve_r_write_point(site)
        return self._r_cond_for(layer, pt, W_U)

    def s_write_basis(self, layer: int, site: str) -> np.ndarray:
        """``[d, d]`` float64 post-sublayer S-lens matrix for a writer at ``(layer, site)``."""
        pt = self._resolve_s_write_point(site)
        return self._s_at(pt, layer)

    def s_write_dvec(
        self,
        layer: int,
        site: str,
        vec_d: np.ndarray,
        W_E: torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        """Transport writer residual vector(s) ``vec_d`` (``[d]`` or ``[..., d]``) to embedding space."""
        pt = self._resolve_s_write_point(site)
        S_post = self._s_at(pt, layer)
        P_post = self._polar_for(layer, pt, W_E)
        v = np.asarray(vec_d, dtype=np.float64)
        if v.ndim == 1:
            return S_post.T @ (P_post @ v)
        return (v @ P_post.T) @ S_post

    def r_write_dvec(
        self,
        layer: int,
        site: str,
        vec_d: np.ndarray,
        W_U: torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        """Transport writer residual vector(s) ``vec_d`` (``[d]`` or ``[..., d]``) to readout space."""
        Rc = self.r_conditioned(layer, site, W_U)
        v = np.asarray(vec_d, dtype=np.float64)
        if v.ndim == 1:
            return Rc @ v
        return v @ Rc.T

    def _resolve_r_draft_point(self, layer: int, site: str) -> tuple[int, str]:
        """Resolve the pre-sublayer residual-stream (bypass-carrying) R-lens point entering ``(layer, site)``.

        On standard residual stacks this matches :meth:`_resolve_read_point`. On Block AttnRes
        (``is_bar=True``), ``R_in[l]`` and ``R_mid[l]`` are branch-only Jacobians through ``attn[l]``
        and ``mlp[l]`` with zero residual bypass, whereas ``R_out[l - 1]`` (for ``attn[l]``, ``l > 0``)
        and ``R_attn[l]`` (for ``mlp[l]``) carry the pre-sublayer residual stream to readout.
        """
        li = int(layer)
        if site in ("attn", "in"):
            if self.is_bar:
                return (li - 1, "out") if li > 0 else (0, "attn")
            return (li, "in")
        if site in ("mlp", "mid"):
            return (li, "attn") if self.is_bar else (li, "mid")
        if site == "out":
            return (li, "out")
        raise ValueError(f"Unknown draft read site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    def r_draft_conditioned(
        self,
        layer: int,
        site: str,
        W_U: torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        """Conditioned residual-stream R-lens ``[d, d]`` entering ``(layer, site)`` (bypass-carrying on BAR)."""
        dl, dpt = self._resolve_r_draft_point(layer, site)
        return self.r_conditioned(dl, dpt, W_U)

    def r_draft_read(
        self,
        l: int,
        site: str,
        w_read: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Residual-stream draft R-lens read projection ``[d] -> [V]`` entering ``(l, site)``."""
        dl, dpt = self._resolve_r_draft_point(l, site)
        R, G = self._read_metric_for(dl, dpt, W_U)
        return self._proj(W_U, R @ (G @ np.asarray(w_read, dtype=np.float64)))

    def r_draft_read_batch_tensor(
        self,
        l: int,
        site: str,
        W_read: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Batched residual-stream draft R-lens read projection ``[K, d] -> [K, V]`` entering ``(l, site)``."""
        dl, dpt = self._resolve_r_draft_point(l, site)
        R, G = self._read_metric_for(dl, dpt, W_U)
        return self._proj_batch_tensor(W_U, (np.asarray(W_read, dtype=np.float64) @ G.T) @ R.T)

    @staticmethod
    def _proj(W: np.ndarray | torch.Tensor, v: np.ndarray) -> np.ndarray:
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(v.astype(np.float32), device=W.device, dtype=W.dtype)
            return (W @ vt).detach().float().cpu().numpy()
        return (W.astype(np.float64) @ v.astype(np.float64)).astype(np.float32)

    @staticmethod
    def _proj_batch(W: np.ndarray | torch.Tensor, V: np.ndarray) -> np.ndarray:
        if V.shape[0] == 0:
            return np.empty((0, int(W.shape[0])), dtype=np.float32)
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return (vt @ W.T).detach().float().cpu().numpy()
        return (V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)

    @staticmethod
    def _proj_batch_tensor(W: np.ndarray | torch.Tensor, V: np.ndarray) -> torch.Tensor:
        if isinstance(W, torch.Tensor):
            if V.shape[0] == 0:
                return torch.empty((0, int(W.shape[0])), dtype=W.dtype, device=W.device)
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return vt @ W.T
        if V.shape[0] == 0:
            return torch.empty((0, int(W.shape[0])), dtype=torch.float32)
        return torch.from_numpy((V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32))

    def s_read(self, l: int, site: str, w_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        pt = self._resolve_read_point(site)
        Sc = self._s_cond_for(l, pt, W_E)
        return self._proj(W_E, Sc.T @ np.asarray(w_read, dtype=np.float64))

    def s_read_batch(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        pt = self._resolve_read_point(site)
        Sc = self._s_cond_for(l, pt, W_E)
        return self._proj_batch(W_E, np.asarray(W_read, dtype=np.float64) @ Sc)

    def s_read_batch_tensor(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        pt = self._resolve_read_point(site)
        Sc = self._s_cond_for(l, pt, W_E)
        return self._proj_batch_tensor(W_E, np.asarray(W_read, dtype=np.float64) @ Sc)

    def s_write(self, l: int, site: str, w_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        return self._proj(W_E, self.s_write_dvec(l, site, w_write, W_E))

    def s_write_batch(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        return self._proj_batch(W_E, self.s_write_dvec(l, site, W_write, W_E))

    def s_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        return self._proj_batch_tensor(W_E, self.s_write_dvec(l, site, W_write, W_E))

    def r_read(self, l: int, site: str, w_read: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        pt = self._resolve_read_point(site)
        R, G = self._read_metric_for(l, pt, W_U)
        return self._proj(W_U, R @ (G @ np.asarray(w_read, dtype=np.float64)))

    def r_read_batch(self, l: int, site: str, W_read: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        pt = self._resolve_read_point(site)
        R, G = self._read_metric_for(l, pt, W_U)
        return self._proj_batch(W_U, (np.asarray(W_read, dtype=np.float64) @ G.T) @ R.T)

    def r_read_batch_tensor(
        self,
        l: int,
        site: str,
        W_read: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        pt = self._resolve_read_point(site)
        R, G = self._read_metric_for(l, pt, W_U)
        return self._proj_batch_tensor(W_U, (np.asarray(W_read, dtype=np.float64) @ G.T) @ R.T)

    def r_write(self, l: int, site: str, w_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        return self._proj(W_U, self.r_write_dvec(l, site, w_write, W_U))

    def r_write_batch(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        return self._proj_batch(W_U, self.r_write_dvec(l, site, W_write, W_U))

    def r_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> torch.Tensor:
        return self._proj_batch_tensor(W_U, self.r_write_dvec(l, site, W_write, W_U))

    def s_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_E: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        if sub == "readout" or l is None or l < 0:
            return self.s_read(self.n_layers - 1, "out", router_q, W_E)
        if sub == "attn":
            return self.s_read(l, "in", router_q, W_E)
        return self.s_read(l, "mid", router_q, W_E)

    def r_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        if sub == "readout" or l is None or l < 0:
            d = int(self.s2_out.shape[0])
            gram = self.readout_gram_for(W_U)
            w_key = self._w_cache_key(W_U)
            bucket = self._bucket_for(self._read_metric_cache, w_key, W_U)
            site_key = ("readout", -1)
            G = None if bucket is None else bucket.get(site_key)
            if G is None:
                S_cov = self._cov_at("in", self.n_layers)
                eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
                G = read_metric_matrix(
                    np.eye(d, dtype=np.float64), S_cov, gram, np.zeros((d, d), dtype=np.float64), device=eigh_dev
                )
                if bucket is not None:
                    bucket[site_key] = G
            return self._proj(W_U, G @ np.asarray(router_q, dtype=np.float64))
        if sub == "attn":
            return self.r_read(l, "in", router_q, W_U)
        return self.r_read(l, "mid", router_q, W_U)


@torch.no_grad()
def fit_rs_lenses(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    skip_first: int = 0,
    max_docs: int = 16,
    max_seq: int = 128,
    penultimate_r: bool = True,
    inject_resid: Mapping[tuple[int | None, str], torch.Tensor] | None = None,
    n_probes: int | None = None,
    prepared: asm.PreparedListing | None = None,
) -> RSLenses:
    """Fit exact RelP-linearized S-lens and R-lens matrices via ``rslens.transport.fit_rs_lenses``."""
    dev = x.device if device is None else torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    eff_dt = torch.float32 if (dev.type == "mps" and dtype == torch.float64) else dtype
    if n_probes is not None and int(n_probes) <= 0:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")

    x_sub = x[:max_docs, :max_seq].to(dev)
    B, T = int(x_sub.shape[0]), int(x_sub.shape[1])
    d = lst.d
    # For causal every-token models, dropping the final token before the primal is exact and saves
    # work. For bidirectional models and `readout == "last"` models, keep all T positions and leave
    # row masks as None so rslens accumulates full Hessians aligned with cov_callback.
    drop_last = lst.causal and (lst.readout != "last") and (T > 1)
    T_eff = (T - 1) if drop_last else T
    eff_skip = min(int(skip_first), max(0, T_eff - 1))

    spec = listing_to_spec(lst, prepared=prepared, device=dev, dtype=eff_dt)

    # Continuous listings embed x * val + val_bias (+ pos) before handing off to StackSpec.
    embeds: torch.Tensor | None = None
    if lst.vocab is None:
        emb_w = torch.as_tensor(np.ascontiguousarray(lst.embed[0]), dtype=eff_dt, device=dev)
        h = x_sub.to(eff_dt).unsqueeze(-1) * emb_w
        if lst.val_bias is not None:
            h = h + torch.as_tensor(np.ascontiguousarray(lst.val_bias), dtype=eff_dt, device=dev)
        if lst.pos_embed:
            h = h + torch.as_tensor(np.ascontiguousarray(lst.pos[:T]), dtype=eff_dt, device=dev).unsqueeze(0)
        embeds = h

    inj_clean: dict[tuple[int, str], torch.Tensor] | None = None
    if inject_resid:
        inj_clean = {}
        for (l_i, sub_i), val in inject_resid.items():
            if l_i is None:
                continue
            vt = val.detach().to(device=dev, dtype=eff_dt)
            if vt.ndim == 1:
                vt = vt.view(1, 1, d).expand(B, T, d)
            elif vt.ndim == 2:
                vt = vt[:T].unsqueeze(0).expand(B, -1, -1)
            elif vt.ndim == 3:
                vt = vt[:B, :T]
                if vt.shape[0] == 1 and B > 1:
                    vt = vt.expand(B, -1, -1)
            inj_clean[(int(l_i), str(sub_i))] = vt

    core_rs = rslens_transport.fit_rs_lenses(
        spec,
        embeds if embeds is not None else x_sub,
        rules="relp",
        skip_first=eff_skip,
        drop_last=drop_last,
        penultimate_r=penultimate_r,
        inject_resid=inj_clean,
        n_probes=n_probes,
        source_rows=None,
        target_rows=None,
        seed_rows=None,
        read_rows=None,
        acc_device="cpu",
    )

    def _np64(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float64)

    S_attn = _np64(core_rs.S_attn)
    S_mlp = _np64(core_rs.S_mid)
    S_out_all = _np64(core_rs.S_out)
    S_out = S_out_all[-1]
    R_mid = _np64(core_rs.R_mid)
    R_attn = _np64(core_rs.R_attn) if core_rs.R_attn is not None else R_mid
    R_mlp = _np64(core_rs.R_out)
    R_in = None if core_rs.R_in is None else _np64(core_rs.R_in)

    HR_mid_out = _np64(core_rs.HR_mid_out)
    HR_mid_in = _np64(core_rs.HR_mid_in)
    HR_attn_out = _np64(core_rs.HR_attn_out) if core_rs.HR_attn_out is not None else HR_mid_out
    HR_attn_in = _np64(core_rs.HR_attn_in) if core_rs.HR_attn_in is not None else HR_mid_in
    HR_mlp_out = _np64(core_rs.HR_out_out)
    HR_mlp_in = _np64(core_rs.HR_out_in)
    HR_in_out = None if core_rs.HR_in_out is None else _np64(core_rs.HR_in_out)
    HR_in_in = None if core_rs.HR_in_in is None else _np64(core_rs.HR_in_in)

    z0 = np.zeros((1, d, d), dtype=np.float64)
    HS_out_all_out = _np64(core_rs.HS_out_out)
    HS_out_all_in = _np64(core_rs.HS_out_in)
    HS_attn_out = np.concatenate((z0, HS_out_all_out[:-1]), axis=0) if lst.n_layers > 1 else z0
    HS_attn_in = np.concatenate((z0, HS_out_all_in[:-1]), axis=0) if lst.n_layers > 1 else z0
    HS_mlp_out = _np64(core_rs.HS_mid_out)
    HS_mlp_in = _np64(core_rs.HS_mid_in)
    HS_out_out = HS_out_all_out[-1]
    HS_out_in = HS_out_all_in[-1]

    cov_in = _np64(core_rs.cov_in)
    cov_attn = cov_in[:-1]
    cov_out = cov_in[-1]
    cov_mlp = _np64(core_rs.cov_mid)
    s2_attn = np.sqrt(np.maximum(np.diagonal(cov_attn, axis1=-2, axis2=-1), 0.0))
    s2_mlp = np.sqrt(np.maximum(np.diagonal(cov_mlp, axis1=-2, axis2=-1), 0.0))
    s2_out = np.sqrt(np.maximum(np.diag(cov_out), 0.0))

    mean_ro_rw = None if core_rs.mean_readout_rw is None else _np64(core_rs.mean_readout_rw)
    mean_attn_rw = [None if t is None else _np64(t) for t in core_rs.mean_attn_rw]
    mean_mlp_rw = [None if t is None else _np64(t) for t in core_rs.mean_mlp_rw]

    return RSLenses(
        S_attn=S_attn,
        S_mlp=S_mlp,
        R_attn=R_attn,
        R_mlp=R_mlp,
        s2_attn=s2_attn,
        s2_mlp=s2_mlp,
        s2_out=s2_out,
        cov_attn=cov_attn,
        cov_mlp=cov_mlp,
        cov_out=cov_out,
        S_out=S_out,
        HR_attn_out=HR_attn_out,
        HR_attn_in=HR_attn_in,
        HR_mlp_out=HR_mlp_out,
        HR_mlp_in=HR_mlp_in,
        HS_attn_out=HS_attn_out,
        HS_attn_in=HS_attn_in,
        HS_mlp_out=HS_mlp_out,
        HS_mlp_in=HS_mlp_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        S_out_all=S_out_all,
        R_in=R_in,
        R_mid=R_mid,
        HR_in_out=HR_in_out,
        HR_in_in=HR_in_in,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HS_out_all_out=HS_out_all_out,
        HS_out_all_in=HS_out_all_in,
        is_bar=bool(core_rs.is_bar),
        mean_readout_rw=mean_ro_rw,
        mean_attn_rw=mean_attn_rw,
        mean_mlp_rw=mean_mlp_rw,
        _core=core_rs,
    )


__all__ = [
    "EPS",
    "RSLenses",
    "UnrolledBGDN",
    "UnrolledBKDA",
    "bgdn_slot_to_ov_energy",
    "bkda_slot_to_ov_energy",
    "btga_pair_credits",
    "embed_gram",
    "fit_rs_lenses",
    "listing_to_spec",
    "polar_matrix",
    "read_metric_matrix",
    "readout_gram",
    "unroll_bgdn_layer",
    "unroll_bkda_layer",
]
