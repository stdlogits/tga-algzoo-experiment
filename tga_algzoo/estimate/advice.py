"""Tier 1 (and Tier 2-ready) circuit structural advice `pi` for mechanistic estimation.

Strict anti-FM1 discipline:
- `StructuralAdvice` contains ONLY structural circuit metadata (active unit masks, sub-head
  channel regimes, effective low-rank circuit subspaces, smooth-vs-sharp attention flags,
  and pivot order `m`).
- It NEVER stores fitted behavioral accuracies, empirical logit tables, or task-specific formulas.
- Size is strictly smaller than `|theta|`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from ..etaoin import asm, interp

Regime = Literal["dead", "pos_only", "local", "recurrent"]
AttnRegime = Literal["dead", "smooth", "sharp"]


@dataclass
class CircuitSpec:
    """Structural metadata for one circuit/channel group inside a layer."""

    layer: int
    kind: Literal["bgdn_head", "btga_head", "mlp_bank"]
    head: int = -1
    active_ov: list[int] = field(default_factory=list)
    active_q: list[int] = field(default_factory=list)
    active_k: list[int] = field(default_factory=list)
    active_mlp: list[int] = field(default_factory=list)
    # bGDN channel-level temporal regime (sub-head split: pos_only vs local vs recurrent)
    ov_regimes: dict[int, Regime] = field(default_factory=dict)
    # Effective low-rank basis of bGDN state/output (or None for full)
    state_rank: int = 0
    # bTGA attention sharpness regime + analytical score scale
    attn_regime: AttnRegime = "smooth"
    score_std: float = 0.0


@dataclass
class StructuralAdvice:
    """Compact structural advice `pi` guiding the zero-sample deductive propagator.

    Can be produced by Tier 1 (circuit trace + lightweight structural probe, NO behavioral fitting)
    or Tier 2 (pure weight-only bottom-up analytical discovery).
    """

    tier: Literal["tier1", "tier2"]
    pivot_order: int  # 0 (smooth/random), 1 (single extreme), 2 (top-2 extremes)
    circuits: list[CircuitSpec] = field(default_factory=list)
    # Per-layer quick lookup of active unit indices
    active_mlp_by_layer: dict[int, list[int]] = field(default_factory=dict)
    sharp_attn_heads: dict[tuple[int, int], float] = field(default_factory=dict)
    pos_only_bgdn_channels: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    advice_bits_approx: int = 0
    max_score_std: float = 0.0
    max_sharp_imp_dsc: float = 0.0
    advice_flops: int = 0


def extract_tier1_advice(
    lst: asm.Listing,
    *,
    n_probe: int = 128,
    seed: int = 0,
    pivot_order: int | None = None,
    eps: float = 1e-6,
) -> StructuralAdvice:
    """Extract Tier 1 circuit structural advice `pi` from a listing.

    Inspects ONLY unit activity, sub-head temporal dependence (pos-only vs input-dependent),
    and attention score sharpness (smooth vs sharp) to classify circuits and choose pivot order.
    Never fits accuracies, never reads task labels, and never stores behavioral lookup tables.
    """
    torch.manual_seed(seed)
    x = torch.randn(n_probe, lst.n)
    run = interp.interpret(lst, x)

    circuits: list[CircuitSpec] = []
    active_mlp_by_layer: dict[int, list[int]] = {}
    sharp_attn_heads: dict[tuple[int, int], float] = {}
    pos_only_bgdn_channels: dict[tuple[int, int], list[int]] = {}

    max_score_std = 0.0
    max_bgdn_nonpos = 0.0

    for l, ly in enumerate(lst.layers):
        l_run = run.layers[l]
        H, D = ly.heads, ly.head_dim

        # Active MLP units (strictly unit-level)
        if ly.mlp.shape[0] > 0:
            m_alive = [m for m in range(ly.mlp.shape[0]) if float(np.abs(ly.mlp[m, 2]).max()) > eps]
        else:
            m_alive = []
        active_mlp_by_layer[l] = m_alive
        if m_alive:
            circuits.append(CircuitSpec(layer=l, kind="mlp_bank", active_mlp=m_alive))

        if ly.mixer == "bgdn":
            ov_act = l_run["ov"].detach().cpu().numpy()  # [B, T, H*D]
            for h in range(H):
                a_ov = [c for c in range(D) if float(np.abs(ly.ov[h, c, 2]).max()) > eps]
                a_q = [c for c in range(D) if float(np.abs(ly.q[h, c]).max()) > eps]
                a_k = [c for c in range(D) if float(np.abs(ly.k[h, c]).max()) > eps]
                if not a_ov:
                    continue
                ov_regimes: dict[int, Regime] = {}
                pos_ch: list[int] = []
                for c in a_ov:
                    ch_act = ov_act[:, :, h * D + c]  # [B, T]
                    wo_n2 = float(np.sum(ly.ov[h, c, 2].astype(np.float64) ** 2))
                    tot_v = float(np.var(ch_act))
                    pos_m = ch_act.mean(axis=0, keepdims=True)
                    non_pos_abs = float(np.mean((ch_act - pos_m) ** 2))
                    non_pos = non_pos_abs / max(tot_v, 1e-12)
                    write_nonpos = non_pos_abs * wo_n2
                    if tot_v * wo_n2 < 1e-8:
                        ov_regimes[c] = "dead"
                    elif non_pos < 0.02 or write_nonpos < 1e-3:
                        ov_regimes[c] = "pos_only"
                        pos_ch.append(c)
                    else:
                        ov_regimes[c] = "recurrent"
                        max_bgdn_nonpos = max(max_bgdn_nonpos, non_pos)
                if pos_ch:
                    pos_only_bgdn_channels[(l, h)] = pos_ch
                # Effective rank of head output at last token
                h_last = ov_act[:, -1, h * D : (h + 1) * D]
                h_last_c = h_last - h_last.mean(axis=0, keepdims=True)
                sv = np.linalg.svd(h_last_c, compute_uv=False)
                vtot = float(np.sum(sv * sv))
                rank = int(np.sum(np.cumsum(sv * sv) / max(vtot, 1e-12) < 0.99)) + 1 if vtot > 1e-12 else 0
                circuits.append(
                    CircuitSpec(
                        layer=l,
                        kind="bgdn_head",
                        head=h,
                        active_ov=a_ov,
                        active_q=a_q,
                        active_k=a_k,
                        ov_regimes=ov_regimes,
                        state_rank=min(rank, D),
                    )
                )
        else:  # btga
            q_r = l_run["q_routed"].detach().cpu().numpy()  # [B, Tq, H, D]
            k_a = l_run["k"].detach().cpu().numpy()         # [B, T, H, D]
            scale = 1.0 / np.sqrt(float(D))
            for h in range(H):
                a_ov = [c for c in range(D) if float(np.abs(ly.ov[h, c, 2]).max()) > eps]
                a_q = [c for c in range(D) if float(np.abs(ly.q[h, c]).max()) > eps]
                a_k = [c for c in range(D) if float(np.abs(ly.k[h, c]).max()) > eps]
                if not a_ov:
                    continue
                scores = np.einsum("bqd,btd->bqt", q_r[:, :, h, :], k_a[:, :, h, :]) * scale
                s_std = float(scores[:, -1, :].std(axis=-1).mean())
                max_score_std = max(max_score_std, s_std)
                regime: AttnRegime = "sharp" if s_std > 2.5 else "smooth"
                if regime == "sharp":
                    sharp_attn_heads[(l, h)] = s_std
                circuits.append(
                    CircuitSpec(
                        layer=l,
                        kind="btga_head",
                        head=h,
                        active_ov=a_ov,
                        active_q=a_q,
                        active_k=a_k,
                        attn_regime=regime,
                        score_std=s_std,
                    )
                )

    # Automatic physics-based pivot order selection (ZERO task knowledge!):
    # - Smooth models (no sharp attention): m = 0 (pure cumulant / Schwinger-Laplace)
    # - Sharp attention with nearly pos-only L0 (query doesn't depend on global extremes): m = 1
    # - Sharp attention with strong recurrent L0 (query depends on global sequence extremes): m = 2
    if pivot_order is None:
        if max_score_std <= 2.5:
            pivot_order = 0
        elif max_bgdn_nonpos < 0.05:
            pivot_order = 1
        else:
            pivot_order = 2

    # Honest upper bound on advice size in bits (~2 bits per unit + 8 bits per circuit)
    n_units = sum(len(c.active_ov) + len(c.active_q) + len(c.active_k) + len(c.active_mlp) for c in circuits)
    advice_bits = 16 + 2 * n_units + 16 * len(circuits)

    return StructuralAdvice(
        tier="tier1",
        pivot_order=int(pivot_order),
        circuits=circuits,
        active_mlp_by_layer=active_mlp_by_layer,
        sharp_attn_heads=sharp_attn_heads,
        pos_only_bgdn_channels=pos_only_bgdn_channels,
        advice_bits_approx=advice_bits,
        max_score_std=float(max_score_std),
    )


def extract_tier2_advice(
    lst: asm.Listing,
    *,
    pivot_order: int | None = None,
    eps: float = 1e-6,
) -> StructuralAdvice:
    """Extract Tier 2 circuit structural advice `pi` with ZERO forward passes on data.

    Derives active unit masks, sub-head bGDN channel temporal regimes, and L1 bTGA
    attention sharpness purely from the weights `theta` + a single `m=0` analytical
    1D Gauss-Hermite pushforward of `x ~ N(0, 1)`.
    """
    from .flops import FlopCounter
    from .propagator import (
        EstimateConfig,
        _bgdn_output_from_state,
        _bgdn_step_from_pre,
        _build_bulk_l0_cache,
        _mlp_det,
        _project_bgdn_inputs,
        _q1_moments_from_r,
        _rmsnorm_vec,
        _route_bank_det,
    )

    fc = FlopCounter()
    circuits: list[CircuitSpec] = []
    active_mlp_by_layer: dict[int, list[int]] = {}
    sharp_attn_heads: dict[tuple[int, int], float] = {}
    pos_only_bgdn_channels: dict[tuple[int, int], list[int]] = {}

    for l, ly in enumerate(lst.layers):
        if ly.mlp.shape[0] > 0:
            m_alive = [m for m in range(ly.mlp.shape[0]) if float(np.abs(ly.mlp[m, 2]).max()) > eps]
        else:
            m_alive = []
        active_mlp_by_layer[l] = m_alive
        if m_alive:
            circuits.append(CircuitSpec(layer=l, kind="mlp_bank", active_mlp=m_alive))

    if lst.arch != "hybrid" or lst.n_layers != 2 or lst.vocab is not None:
        # Weight-only fallback for non-hybrid / btga listings
        for l, ly in enumerate(lst.layers):
            H, D = ly.heads, ly.head_dim
            for h in range(H):
                a_ov = [c for c in range(D) if float(np.abs(ly.ov[h, c, 2]).max()) > eps]
                a_q = [c for c in range(D) if float(np.abs(ly.q[h, c]).max()) > eps]
                a_k = [c for c in range(D) if float(np.abs(ly.k[h, c]).max()) > eps]
                if not a_ov:
                    continue
                if ly.mixer == "btga":
                    g_max = float(np.max(np.abs(ly.gamma[h]))) if ly.gamma is not None else 1.0
                    s_est = g_max / math.sqrt(float(D))
                    regime: AttnRegime = "sharp" if s_est > 2.5 else "smooth"
                    if regime == "sharp":
                        sharp_attn_heads[(l, h)] = s_est
                    circuits.append(CircuitSpec(layer=l, kind="btga_head", head=h, active_ov=a_ov, active_q=a_q, active_k=a_k, attn_regime=regime, score_std=s_est))
                else:
                    circuits.append(CircuitSpec(layer=l, kind="bgdn_head", head=h, active_ov=a_ov, active_q=a_q, active_k=a_k))
        m_auto = 1 if sharp_attn_heads else 0
        n_units = sum(len(c.active_ov) + len(c.active_q) + len(c.active_k) + len(c.active_mlp) for c in circuits)
        return StructuralAdvice(
            tier="tier2",
            pivot_order=int(m_auto if pivot_order is None else pivot_order),
            circuits=circuits,
            active_mlp_by_layer=active_mlp_by_layer,
            sharp_attn_heads=sharp_attn_heads,
            pos_only_bgdn_channels=pos_only_bgdn_channels,
            advice_bits_approx=16 + 2 * n_units + 16 * len(circuits),
        )

    # Zero-sample m=0 analytical pushforward on x ~ N(0, 1) (5-point Gauss-Hermite!)
    stub = StructuralAdvice(tier="tier2", pivot_order=0, active_mlp_by_layer=active_mlp_by_layer)
    cfg0 = EstimateConfig(q_bulk=5, track_bulk_var=False)
    cache = _build_bulk_l0_cache(lst, stub, float("inf"), cfg0, fc)

    ly0, ly1 = lst.layers[0], lst.layers[1]
    H0, D0 = ly0.heads, ly0.head_dim
    H1, D1 = ly1.heads, ly1.head_dim
    T = lst.n

    # 1. Analytically classify every L0 bGDN OV channel (pos_only vs recurrent) from cache!
    # Check both state transition sensitivity (dA_grid, dB_grid) and write energy across x_grid!
    max_bgdn_nonpos = 0.0
    S_prev_last = cache.S_bulk[T - 2] if T >= 2 else np.zeros((H0, D0, D0), dtype=np.float64)
    S_last_g = np.einsum("hvk,ahkj->ahvj", S_prev_last, cache.A_grid_int) + cache.B_grid_int  # [q_b, H0, D0, D0]
    o_raw_g = np.einsum("ahvk,ahk->ahv", S_last_g, cache.q_grid_int) * (float(D0) ** -0.5)
    inv_g = 1.0 / np.sqrt(np.mean(o_raw_g * o_raw_g, axis=-1, keepdims=True) + eps)
    ov_g = (o_raw_g * inv_g) * cache.proj_grid.g_sig  # [q_b, H0, D0]

    # Also compute mean ov across t for total temporal variance proxy
    o_raw_t = np.einsum("thvk,thk->thv", cache.S_bulk, cache.q_bulk_t) * (float(D0) ** -0.5)
    inv_t = 1.0 / np.sqrt(np.mean(o_raw_t * o_raw_t, axis=-1, keepdims=True) + eps)
    ov_t = (o_raw_t * inv_t) * cache.g_bulk_mean[None, :, :]  # [T, H0, D0]

    for h in range(H0):
        a_ov = [c for c in range(D0) if float(np.abs(ly0.ov[h, c, 2]).max()) > eps]
        a_q = [c for c in range(D0) if float(np.abs(ly0.q[h, c]).max()) > eps]
        a_k = [c for c in range(D0) if float(np.abs(ly0.k[h, c]).max()) > eps]
        if not a_ov:
            continue
        ov_regimes: dict[int, Regime] = {}
        pos_ch: list[int] = []
        # Also measure state sensitivity of head h across x_grid
        st_sens = float(np.max(np.abs(cache.dA_grid[:, h]))) + float(np.max(np.abs(cache.dB_grid[:, h])))
        for c in a_ov:
            wo_n2 = float(np.sum(ly0.ov[h, c, 2].astype(np.float64) ** 2))
            ch_g = ov_g[:, h, c]
            mu_c = float(np.sum(cache.w_grid * ch_g))
            var_x_c = float(np.sum(cache.w_grid * (ch_g - mu_c) ** 2))
            var_t_c = float(np.var(ov_t[:, h, c]))
            tot_v = var_x_c + var_t_c
            non_pos = var_x_c / max(tot_v, 1e-12)
            write_nonpos = var_x_c * wo_n2
            # Include state-driven sensitivity when st_sens is large
            if tot_v * wo_n2 < 1e-8 and st_sens < 1e-2:
                ov_regimes[c] = "dead"
            elif (non_pos < 0.02 or write_nonpos < 1e-3) and st_sens < 0.15:
                ov_regimes[c] = "pos_only"
                pos_ch.append(c)
            else:
                ov_regimes[c] = "recurrent"
                max_bgdn_nonpos = max(max_bgdn_nonpos, max(non_pos, min(st_sens, 1.0)))
        if pos_ch:
            pos_only_bgdn_channels[(0, h)] = pos_ch
        circuits.append(CircuitSpec(layer=0, kind="bgdn_head", head=h, active_ov=a_ov, active_q=a_q, active_k=a_k, ov_regimes=ov_regimes, state_rank=D0))

    # 2. Analytically compute L1 query at bulk mean AND under an interior +/-2.5 impulse!
    # This directly tests two physical properties without any data samples or task knowledge:
    # (a) L1 attention score scale (smooth vs sharp), including heads whose query activates
    #     only when L0 carries a non-zero extreme;
    # (b) whether an earlier extreme token materially shifts a sharp L1 head's query
    #     (distinguishing m=1 single-extreme routing from m=2 coupled two-extreme routing).
    m0_act = active_mlp_by_layer.get(0, [])

    def _l1_q_from_state(S_last: np.ndarray) -> np.ndarray:
        d_attn = _bgdn_output_from_state(S_last, cache.q_bulk_t[T - 1], cache.g_bulk_mean, ly0, fc)
        if lst.routing_block_size > 0:
            rm0 = _route_bank_det([cache.r0_mean, d_attn], ly0.mlp_router, fc)
            part0 = d_attn + _mlp_det(rm0, ly0, m0_act, fc)
            r_l1 = _route_bank_det([cache.r0_mean, part0], ly1.attn_router, fc)
        else:
            ra = cache.r0_mean + d_attn
            r_l1 = ra + _mlp_det(ra, ly0, m0_act, fc)
        q_out, _, _, _, _, _ = _q1_moments_from_r(r_l1, np.zeros((lst.d, lst.d)), ly1, 3, fc)
        return q_out

    q_mu = _l1_q_from_state(cache.S_bulk[T - 1])

    # Two deterministic interior impulses (x = +2.5 and -2.5 at t0 = max(0, T // 2 - 1))
    t0 = max(0, T // 2 - 1)
    HD0 = H0 * D0
    wq_c = ly0.q_conv.reshape(HD0, -1).astype(np.float64)
    wk_c = ly0.k_conv.reshape(HD0, -1).astype(np.float64)
    wv_c = ly0.v_conv.reshape(HD0, -1).astype(np.float64)
    K_c = wq_c.shape[1]
    w_val = lst.embed[0].astype(np.float64)
    b_val = lst.val_bias.astype(np.float64) if lst.val_bias is not None else np.zeros(lst.d, dtype=np.float64)
    q_imps: list[np.ndarray] = []
    for xv in (2.5, -2.5):
        r0_imp = np.tile(cache.r0_mean[None, :], (T, 1))
        r0_imp[t0] = xv * w_val + b_val
        lin_imp = _project_bgdn_inputs(_rmsnorm_vec(r0_imp), ly0, fc)
        S_imp = cache.S_bulk[t0 - 1].copy() if t0 > 0 else np.zeros_like(cache.S_bulk[0])
        for t in range(t0, T):
            if t - t0 < K_c:
                qp = np.zeros(HD0, dtype=np.float64)
                kp = np.zeros(HD0, dtype=np.float64)
                vp = np.zeros(HD0, dtype=np.float64)
                for lag in range(K_c):
                    src = t - (K_c - 1 - lag)
                    if src >= 0:
                        qp += wq_c[:, lag] * lin_imp.q_lin[src]
                        kp += wk_c[:, lag] * lin_imp.k_lin[src]
                        vp += wv_c[:, lag] * lin_imp.v_lin[src]
                At, Bt, _ = _bgdn_step_from_pre(qp, kp, vp, lin_imp.alpha[t], lin_imp.beta[t], ly0, fc)
            else:
                At, Bt = cache.A_bulk_t[t], cache.B_bulk_t[t]
            S_imp = np.einsum("hvk,hkj->hvj", S_imp, At) + Bt
            fc.matmul(D0, D0, D0, batch=H0)
        q_imps.append(_l1_q_from_state(S_imp))

    scale = 1.0 / math.sqrt(float(D1))
    max_score_std = 0.0
    max_sharp_imp_dsc = 0.0
    for h in range(H1):
        a_ov = [c for c in range(D1) if float(np.abs(ly1.ov[h, c, 2]).max()) > eps]
        a_q = [c for c in range(D1) if float(np.abs(ly1.q[h, c]).max()) > eps]
        a_k = [c for c in range(D1) if float(np.abs(ly1.k[h, c]).max()) > eps]
        if not a_ov:
            continue
        # Score std at bulk mean AND under +/-2.5 impulses: [T, q_b]
        s_std = 0.0
        for q_cand in (q_mu[h], q_imps[0][h], q_imps[1][h]):
            sc = np.einsum("tad,d->ta", cache.k1_bulk_grid[:, :, h, :], q_cand) * scale
            mu_s = float(np.mean(sc @ cache.w_grid))
            var_s = float(np.mean(np.sum(((sc - mu_s) ** 2) * cache.w_grid[None, :], axis=-1)))
            s_std = max(s_std, math.sqrt(max(var_s, 0.0)))
        imp_dsc = 0.0
        for q_imp in q_imps:
            dq = q_imp[h] - q_mu[h]
            dsc = np.einsum("tad,d->ta", cache.k1_bulk_grid[:, :, h, :], dq) * scale
            imp_dsc = max(imp_dsc, math.sqrt(max(float(np.mean(np.sum((dsc ** 2) * cache.w_grid[None, :], axis=-1))), 0.0)))
        max_score_std = max(max_score_std, s_std)
        regime_a: AttnRegime = "sharp" if s_std > 2.5 else "smooth"
        if regime_a == "sharp":
            sharp_attn_heads[(1, h)] = s_std
            max_sharp_imp_dsc = max(max_sharp_imp_dsc, imp_dsc)
        circuits.append(CircuitSpec(layer=1, kind="btga_head", head=h, active_ov=a_ov, active_q=a_q, active_k=a_k, attn_regime=regime_a, score_std=s_std))

    if pivot_order is None:
        if max_score_std <= 2.5:
            pivot_order = 0
        elif max_sharp_imp_dsc < 0.5:
            pivot_order = 1
        else:
            pivot_order = 2

    n_units = sum(len(c.active_ov) + len(c.active_q) + len(c.active_k) + len(c.active_mlp) for c in circuits)
    return StructuralAdvice(
        tier="tier2",
        pivot_order=int(pivot_order),
        circuits=circuits,
        active_mlp_by_layer=active_mlp_by_layer,
        sharp_attn_heads=sharp_attn_heads,
        pos_only_bgdn_channels=pos_only_bgdn_channels,
        advice_bits_approx=16 + 2 * n_units + 16 * len(circuits),
        max_score_std=float(max_score_std),
        max_sharp_imp_dsc=float(max_sharp_imp_dsc),
        advice_flops=int(fc.total),
    )
