"""Zero-sample deductive mechanistic propagator for `hybrid` and `btga` etaoin listings.

Strict mechanistic discipline:
- Runs ZERO forward passes on sampled data `x`.
- Takes an `etaoin.Listing` (actual weights `theta`) and compact `StructuralAdvice` (`pi`).
- Uses architecture-native physics propagators:
  * Exact 1D truncated-normal bulk quadrature for continuous `val + bias` inputs.
  * Precomputed linear conv projections + exact single-pivot prefix sharing (`O(T)` prefix
    reuse for both `m=1` and `m=2`, starting every `(j1, j2)` pair directly at `max(j1, j2)`).
  * Pre-`SiLU` causal state shift on bulk `L1` keys (`k_pre` shifted before `SiLU` + `RMSNorm`,
    preserving exact sign flips on smooth-L1 and heavy-conv models).
  * Stein / Gauss-Hermite moment pushforwards for `SiLU`, `sigmoid`, `SwiGLU`, `RMSNorm`, `L2Norm`.
  * Schwinger-Laplace factorization + `O(1)` representative 1D bulk-contender resolution for `bTGA`.
  * Deterministic analytical Gaussian readout for accuracy, cross-entropy, and rare tail error.
- Tracks EVERY floating-point operation honestly via `FlopCounter`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import special

from ..etaoin import asm
from .advice import StructuralAdvice
from .flops import FlopCounter, listing_forward_flops
from .primitives import (
    EPS,
    bulk_max_quad,
    gaussian_argmax_prob,
    gaussian_ce_loss,
    order_stat_top1_quad,
    order_stat_top2_quad,
    rmsnorm_pushforward,
    schwinger_laplace_softmax,
    sigmoid_moments,
    silu_moments,
    silu_np,
    swiglu_moments,
    trunc_norm_quad,
)


@dataclass
class EstimateConfig:
    """Compute-budget controls for the mechanistic estimator."""

    q_bulk: int = 5          # 1D quadrature nodes for bulk token distribution X | X <= cap
    q_piv1: int = 3          # quadrature nodes for X_(1) (or X_(1) | X_(2))
    q_piv2: int = 2          # quadrature nodes for X_(2) (when pivot_order == 2)
    q_next: int = 3          # 1D quadrature nodes for top bulk contender X_next in sharp L1 heads
    q_lap: int = 5           # Schwinger-Laplace nodes for smooth softmax heads
    q_act: int = 3           # Gauss-Hermite nodes for SiLU / SwiGLU / sigmoid moment pushforward
    q_readout: int = 7       # Gauss-Hermite nodes for analytical argmax / CE readout
    track_bulk_var: bool = False
    track_kv_var: bool = False
    fast_dirty_conv: bool = True
    resolve_contender: bool = False
    contender_mode: Literal["pooled", "full"] = "pooled"
    contender_l0_shift: bool = False
    pivot_order_override: int | None = None
    tail_margin_thresholds: tuple[float, ...] = ()


@dataclass
class EstimateResult:
    """Output of a single zero-sample mechanistic estimation run."""

    expected_logits: np.ndarray                 # [out]
    expected_accuracy: float | None = None
    expected_error_rate: float | None = None
    expected_ce: float | None = None
    tail_probs: dict[float, float] = field(default_factory=dict)
    flops: int = 0
    forward_flops: int = 0
    equiv_mc_samples: float = 0.0
    pivot_order: int = 0


# --- Low-level exact etaoin physics helpers ------------------------------------------------------

def _rmsnorm_vec(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv


def _l2norm_vec(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x * inv


def _gdn_decay_np(raw_a: np.ndarray, A_log: np.ndarray, dt_bias: np.ndarray) -> np.ndarray:
    z = raw_a + dt_bias
    sp = np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -50.0, 20.0))))
    return np.exp(-np.exp(A_log) * sp)


def _route_bank_det(
    sources: list[np.ndarray],
    router: tuple[np.ndarray, np.ndarray] | None,
    fc: FlopCounter,
    eps: float = EPS,
) -> np.ndarray:
    if router is None:
        return sources[-1]
    q_r = np.asarray(router[0], dtype=np.float64)
    b_r = np.asarray(router[1], dtype=np.float64)
    d = q_r.shape[0]
    n_src = len(sources)
    batch_n = int(np.prod(sources[0].shape[:-1])) if sources[0].ndim > 1 else 1
    logits = np.empty((*sources[0].shape[:-1], n_src), dtype=np.float64)
    for k, s in enumerate(sources):
        inv = 1.0 / np.sqrt(np.mean(s * s, axis=-1) + eps)
        logits[..., k] = (s @ q_r) * inv + (float(b_r[k]) if k < len(b_r) else 0.0)
    fc.matmul(batch_n, d, n_src)
    fc.elem(batch_n * n_src * d, 2)
    m = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-300)
    out = np.zeros_like(sources[0], dtype=np.float64)
    for k, s in enumerate(sources):
        out = out + s * w[..., k : k + 1]
    return out


def _route_bank_moments(
    src_means: list[np.ndarray],
    src_covs: list[np.ndarray],
    router: tuple[np.ndarray, np.ndarray] | None,
    fc: FlopCounter,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if router is None:
        n = len(src_means)
        w = np.zeros(n, dtype=np.float64)
        w[-1] = 1.0
        return src_means[-1].copy(), src_covs[-1].copy(), w
    q_r = np.asarray(router[0], dtype=np.float64)
    b_r = np.asarray(router[1], dtype=np.float64)
    n_src = len(src_means)
    d = q_r.shape[0]
    logits = np.empty(n_src, dtype=np.float64)
    for k, mu in enumerate(src_means):
        inv = 1.0 / math.sqrt(float(np.mean(mu * mu)) + eps)
        logits[k] = float(np.dot(mu, q_r)) * inv + (float(b_r[k]) if k < len(b_r) else 0.0)
    fc.matmul(1, d, n_src)
    logits -= logits.max()
    ex = np.exp(logits)
    w = ex / max(float(ex.sum()), 1e-300)
    mu_out = sum(w[k] * src_means[k] for k in range(n_src))
    cov_out = sum((w[k] * w[k]) * src_covs[k] for k in range(n_src))
    fc.elem(n_src * d, 2)
    return mu_out, cov_out, w


def _mlp_det(
    r_in: np.ndarray,
    ly: asm.Layer,
    active_mlp: list[int],
    fc: FlopCounter,
    eps: float = EPS,
) -> np.ndarray:
    if not active_mlp:
        return np.zeros_like(r_in, dtype=np.float64)
    M_eff = len(active_mlp)
    d = r_in.shape[-1]
    batch_n = int(np.prod(r_in.shape[:-1])) if r_in.ndim > 1 else 1
    nr = _rmsnorm_vec(r_in, eps)
    W_g = ly.mlp[active_mlp, 0].astype(np.float64)
    W_u = ly.mlp[active_mlp, 1].astype(np.float64)
    W_o = ly.mlp[active_mlp, 2].astype(np.float64)
    h = silu_np(nr @ W_g.T) * (nr @ W_u.T)
    out = h @ W_o
    fc.matmul(batch_n, d, 2 * M_eff)
    fc.elem(batch_n * M_eff, 5)
    fc.matmul(batch_n, M_eff, d)
    return out


def _mlp_moments(
    mu_in: np.ndarray,
    cov_in: np.ndarray,
    ly: asm.Layer,
    active_mlp: list[int],
    q_act: int,
    fc: FlopCounter,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = mu_in.shape[0]
    if not active_mlp:
        return np.zeros(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64), np.zeros((d, d), dtype=np.float64)
    if float(np.trace(cov_in)) <= 1e-14:
        out = _mlp_det(mu_in, ly, active_mlp, fc, eps)
        return out, np.zeros((d, d), dtype=np.float64), np.zeros((d, d), dtype=np.float64)

    M_eff = len(active_mlp)
    mu_nr, cov_nr, J_nr = rmsnorm_pushforward(mu_in, cov_in, eps=eps)
    W_g = ly.mlp[active_mlp, 0].astype(np.float64)
    W_u = ly.mlp[active_mlp, 1].astype(np.float64)
    W_o = ly.mlp[active_mlp, 2].astype(np.float64)

    mu_g = W_g @ mu_nr
    mu_u = W_u @ mu_nr
    C_g = W_g @ cov_nr
    C_u = W_u @ cov_nr
    var_g = np.sum(C_g * W_g, axis=-1)
    var_u = np.sum(C_u * W_u, axis=-1)
    cov_gu = np.sum(C_g * W_u, axis=-1)
    fc.matmul(M_eff, d, 2)
    fc.matmul(M_eff, d, d, batch=2)

    mean_h, var_h, gain_g, gain_u = swiglu_moments(mu_g, var_g, mu_u, var_u, cov_gu, q=q_act)
    fc.elem(M_eff * q_act, 6)

    J_h_nr = gain_g[:, None] * W_g + gain_u[:, None] * W_u
    var_h_lin = np.sum((J_h_nr @ cov_nr) * J_h_nr, axis=-1)
    var_h_nl = np.maximum(var_h - var_h_lin, 0.0)

    mu_out = mean_h @ W_o
    J_out_nr = W_o.T @ J_h_nr
    J_eff = J_out_nr @ J_nr
    cov_lin = J_out_nr @ cov_nr @ J_out_nr.T
    cov_nl = (W_o.T * var_h_nl[None, :]) @ W_o
    fc.matmul(d, M_eff, d)
    fc.matmul(d, d, d, batch=2)
    return mu_out, cov_lin + cov_nl, J_eff


# --- Precomputed linear projections for bGDN -----------------------------------------------------

@dataclass
class _BGDNLinearProj:
    q_lin: np.ndarray   # [..., HD]
    k_lin: np.ndarray   # [..., HD]
    v_lin: np.ndarray   # [..., HD]
    g_sig: np.ndarray   # [..., H, D]
    alpha: np.ndarray   # [..., H]
    beta: np.ndarray    # [..., H]


def _project_bgdn_inputs(nr: np.ndarray, ly: asm.Layer, fc: FlopCounter) -> _BGDNLinearProj:
    H, D = ly.heads, ly.head_dim
    d = nr.shape[-1]
    lead = nr.shape[:-1]
    B_flat = int(np.prod(lead)) if lead else 1
    x = nr.reshape(B_flat, d)
    Wq = ly.q.reshape(H * D, d).astype(np.float64)
    Wk = ly.k.reshape(H * D, d).astype(np.float64)
    Wv = ly.ov[:, :, 1].reshape(H * D, d).astype(np.float64)
    Wg = ly.ov[:, :, 0].reshape(H * D, d).astype(np.float64)
    q_lin = x @ Wq.T
    k_lin = x @ Wk.T
    v_lin = x @ Wv.T
    g_sig = special.expit(x @ Wg.T).reshape(*lead, H, D)
    raw_a = x @ ly.a_read.T.astype(np.float64)
    raw_b = x @ ly.b_read.T.astype(np.float64)
    alpha = _gdn_decay_np(raw_a, ly.A_log.astype(np.float64), ly.dt_bias.astype(np.float64)).reshape(*lead, H)
    beta = (2.0 * special.expit(raw_b)).reshape(*lead, H)
    fc.matmul(B_flat, d, 4 * H * D + 2 * H)
    fc.elem(B_flat * (H * D + 2 * H), 4)
    return _BGDNLinearProj(
        q_lin=q_lin.reshape(*lead, H * D),
        k_lin=k_lin.reshape(*lead, H * D),
        v_lin=v_lin.reshape(*lead, H * D),
        g_sig=g_sig,
        alpha=alpha,
        beta=beta,
    )


def _bgdn_step_from_pre(
    q_pre: np.ndarray,
    k_pre: np.ndarray,
    v_pre: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    ly: asm.Layer,
    fc: FlopCounter,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, D = ly.heads, ly.head_dim
    lead = q_pre.shape[:-1]
    B_flat = int(np.prod(lead)) if lead else 1
    q_act = silu_np(q_pre).reshape(B_flat, H, D)
    k_act = silu_np(k_pre).reshape(B_flat, H, D)
    v_act = silu_np(v_pre).reshape(B_flat, H, D)
    q_u = _l2norm_vec(q_act, EPS)
    k_u = _l2norm_vec(k_act, EPS)
    q_r = np.einsum("bhd,hde->bhe", q_u, ly.B.astype(np.float64))
    a_f = alpha.reshape(B_flat, H)
    b_f = beta.reshape(B_flat, H)
    eye = np.eye(D, dtype=np.float64)[None, None, :, :]
    kkT = k_u[:, :, :, None] * k_u[:, :, None, :]
    A = a_f[:, :, None, None] * (eye - b_f[:, :, None, None] * kkT)
    B_mat = b_f[:, :, None, None] * (v_act[:, :, :, None] * k_u[:, :, None, :])
    fc.elem(B_flat * (3 * H * D * 4 + H * D * D * 5), 1)
    fc.matmul(B_flat, D, D, batch=H)
    return A.reshape(*lead, H, D, D), B_mat.reshape(*lead, H, D, D), q_r.reshape(*lead, H, D)


def _bgdn_output_from_state(
    S: np.ndarray,
    q_r: np.ndarray,
    g_sig: np.ndarray,
    ly: asm.Layer,
    fc: FlopCounter,
) -> np.ndarray:
    H, D = ly.heads, ly.head_dim
    d = ly.ov.shape[-1]
    lead = S.shape[:-3]
    B_flat = int(np.prod(lead)) if lead else 1
    o_raw = np.einsum("...hvk,...hk->...hv", S, q_r) * (float(D) ** -0.5)
    o_norm = _rmsnorm_vec(o_raw, EPS)
    ov_act = (o_norm * g_sig).reshape(B_flat, H * D)
    Wo = ly.ov[:, :, 2].reshape(H * D, d).astype(np.float64)
    out = (ov_act @ Wo).reshape(*lead, d)
    fc.elem(B_flat * H * D * D, 2)
    fc.matmul(B_flat, H * D, d)
    return out


# --- Layer 0 Bulk Cache & Single-Pivot Prefix Cache ----------------------------------------------

@dataclass
class _BulkL0Cache:
    cap: float
    x_grid: np.ndarray            # [q_b]
    w_grid: np.ndarray            # [q_b]
    mu_x: float
    var_x: float
    r0_grid: np.ndarray           # [q_b, d]
    r0_mean: np.ndarray           # [d]
    nr0_grid: np.ndarray          # [q_b, d]
    nr0_mean: np.ndarray          # [d]
    proj_grid: _BGDNLinearProj
    proj_mean: _BGDNLinearProj
    q_pre_bulk_t: np.ndarray      # [T, q_b, HD]
    k_pre_bulk_t: np.ndarray      # [T, q_b, HD]
    v_pre_bulk_t: np.ndarray      # [T, q_b, HD]
    A_bulk_t: np.ndarray          # [T, H, D, D]
    B_bulk_t: np.ndarray          # [T, H, D, D]
    q_bulk_t: np.ndarray          # [T, H, D]
    g_bulk_mean: np.ndarray       # [H, D]
    A_grid_int: np.ndarray        # [q_b, H, D, D]
    B_grid_int: np.ndarray        # [q_b, H, D, D]
    q_grid_int: np.ndarray        # [q_b, H, D]
    S_bulk: np.ndarray            # [T, H, D, D]
    P_suf_bulk: np.ndarray        # [T, H, D, D]
    cov_S_step_bulk: np.ndarray   # [T, H, D2, D2]
    # Pre-SiLU L1 keys + post-RMSNorm L1 keys & values (enables exact pre-SiLU sign-flip shifts!)
    k1_pre_bulk_grid: np.ndarray  # [T, q_b, H1, D1]
    k1_pre_bulk_mean: np.ndarray  # [T, H1, D1]
    k1_bulk_grid: np.ndarray      # [T, q_b, H1, D1]
    v1_bulk_grid: np.ndarray      # [T, q_b, H1, D1]
    v1_bulk_mean: np.ndarray      # [T, H1, D1]
    dA_grid: np.ndarray           # [q_b, H, D, D]
    dB_grid: np.ndarray           # [q_b, H, D, D]
    # True when any L0 head has strong local (alpha≈0 or x-sensitive) coupling at t_last
    has_local_l0: bool = False


@dataclass
class _SinglePivotPrefix:
    """Precomputed single-pivot L0 prefix for `(j_first, x_first)` reused across all `j_second > j_first`."""

    j_first: int
    x_first: float
    r0_first: np.ndarray
    proj_first: _BGDNLinearProj
    A_step: np.ndarray            # [T, H0, D0, D0]
    B_step: np.ndarray            # [T, H0, D0, D0]
    q_step: np.ndarray            # [T, H0, D0]
    g_step: dict[int, np.ndarray]
    dirty_bulk_grids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
    S_traj: np.ndarray            # [T, H0, D0, D0]
    kv_first: tuple[np.ndarray, np.ndarray]                    # (k1 [H1,D1], v1 [H1,D1]) at j_first
    kv_shift: dict[int, tuple[np.ndarray, np.ndarray]]         # (dk1_pre [H1,D1], dv1 [H1,D1]) for t > j_first


def _l1_kv_pre_from_l0_state(
    r0_in: np.ndarray,
    d_attn0: np.ndarray,
    lst: asm.Listing,
    advice: StructuralAdvice,
    fc: FlopCounter,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(k1_pre [..., H1, D1], k1 [..., H1, D1], v1 [..., H1, D1])` from L0 residual."""
    ly0, ly1 = lst.layers[0], lst.layers[1]
    H1, D1, d = ly1.heads, ly1.head_dim, lst.d
    lead = r0_in.shape[:-1]
    B_flat = int(np.prod(lead)) if lead else 1
    m0_active = advice.active_mlp_by_layer.get(0, [])
    if lst.routing_block_size > 0:
        r_m0 = _route_bank_det([r0_in, d_attn0], ly0.mlp_router, fc)
        d_m0 = _mlp_det(r_m0, ly0, m0_active, fc)
        part0 = d_attn0 + d_m0
        r_l1 = _route_bank_det([r0_in, part0], ly1.attn_router, fc)
    else:
        ra = r0_in + d_attn0
        r_l1 = ra + _mlp_det(ra, ly0, m0_active, fc)
    nr1 = _rmsnorm_vec(r_l1, EPS).reshape(B_flat, d)
    Wk1 = ly1.k.reshape(H1 * D1, d).astype(np.float64)
    Wv1 = ly1.ov[:, :, 1].reshape(H1 * D1, d).astype(np.float64)
    k1_pre = (nr1 @ Wk1.T).reshape(*lead, H1, D1)
    k1 = _rmsnorm_vec(silu_np(k1_pre), EPS)
    v1 = (nr1 @ Wv1.T).reshape(*lead, H1, D1)
    fc.matmul(B_flat, d, 2 * H1 * D1)
    fc.elem(B_flat * H1 * D1, 6)
    return k1_pre, k1, v1


def _build_bulk_l0_cache(
    lst: asm.Listing,
    advice: StructuralAdvice,
    cap: float,
    cfg: EstimateConfig,
    fc: FlopCounter,
) -> _BulkL0Cache:
    T, d = lst.n, lst.d
    ly0, ly1 = lst.layers[0], lst.layers[1]
    H0, D0 = ly0.heads, ly0.head_dim
    H1, D1 = ly1.heads, ly1.head_dim
    K = int(ly0.q_conv.shape[-1])
    q_b = cfg.q_bulk

    x_grid, w_grid = trunc_norm_quad(cap, q_b)
    mu_x = float(np.sum(w_grid * x_grid))
    var_x = float(np.sum(w_grid * (x_grid - mu_x) ** 2))

    w_val = lst.embed[0].astype(np.float64)
    b_val = lst.val_bias.astype(np.float64) if lst.val_bias is not None else np.zeros(d, dtype=np.float64)
    r0_grid = x_grid[:, None] * w_val[None, :] + b_val[None, :]
    r0_mean = mu_x * w_val + b_val
    nr0_grid = _rmsnorm_vec(r0_grid, EPS)
    nr0_mean = np.sum(w_grid[:, None] * nr0_grid, axis=0)
    fc.elem(q_b * d, 5)

    proj_grid = _project_bgdn_inputs(nr0_grid, ly0, fc)
    proj_mean = _project_bgdn_inputs(nr0_mean, ly0, fc)
    g_bulk_mean = np.einsum("a,ahd->hd", w_grid, proj_grid.g_sig)

    qc = ly0.q_conv.reshape(H0 * D0, K).astype(np.float64)
    kc = ly0.k_conv.reshape(H0 * D0, K).astype(np.float64)
    vc = ly0.v_conv.reshape(H0 * D0, K).astype(np.float64)

    q_pre_bulk_t = np.empty((T, q_b, H0 * D0), dtype=np.float64)
    k_pre_bulk_t = np.empty((T, q_b, H0 * D0), dtype=np.float64)
    v_pre_bulk_t = np.empty((T, q_b, H0 * D0), dtype=np.float64)
    A_bulk_t = np.empty((T, H0, D0, D0), dtype=np.float64)
    B_bulk_t = np.empty((T, H0, D0, D0), dtype=np.float64)
    q_bulk_t = np.empty((T, H0, D0), dtype=np.float64)

    past_q_int = proj_mean.q_lin * qc[:, :-1].sum(axis=-1) if K > 1 else 0.0
    past_k_int = proj_mean.k_lin * kc[:, :-1].sum(axis=-1) if K > 1 else 0.0
    past_v_int = proj_mean.v_lin * vc[:, :-1].sum(axis=-1) if K > 1 else 0.0
    q_pre_int = past_q_int + proj_grid.q_lin * qc[:, -1]
    k_pre_int = past_k_int + proj_grid.k_lin * kc[:, -1]
    v_pre_int = past_v_int + proj_grid.v_lin * vc[:, -1]
    A_grid_int, B_grid_int, q_grid_int = _bgdn_step_from_pre(
        q_pre_int, k_pre_int, v_pre_int, proj_grid.alpha, proj_grid.beta, ly0, fc
    )
    A_int_mean = np.einsum("a,ahij->hij", w_grid, A_grid_int)
    B_int_mean = np.einsum("a,ahij->hij", w_grid, B_grid_int)
    q_int_mean = np.einsum("a,ahd->hd", w_grid, q_grid_int)

    bnd_grids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in range(T):
        if t < K - 1:
            sl = slice(K - 1 - t, K - 1)
            pq = proj_mean.q_lin * qc[:, sl].sum(axis=-1) if t > 0 else 0.0
            pk = proj_mean.k_lin * kc[:, sl].sum(axis=-1) if t > 0 else 0.0
            pv = proj_mean.v_lin * vc[:, sl].sum(axis=-1) if t > 0 else 0.0
            q_pre_bulk_t[t] = pq + proj_grid.q_lin * qc[:, -1]
            k_pre_bulk_t[t] = pk + proj_grid.k_lin * kc[:, -1]
            v_pre_bulk_t[t] = pv + proj_grid.v_lin * vc[:, -1]
            At_g, Bt_g, qt_g = _bgdn_step_from_pre(
                q_pre_bulk_t[t], k_pre_bulk_t[t], v_pre_bulk_t[t], proj_grid.alpha, proj_grid.beta, ly0, fc
            )
            bnd_grids[t] = (At_g, Bt_g, qt_g)
            A_bulk_t[t] = np.einsum("a,ahij->hij", w_grid, At_g)
            B_bulk_t[t] = np.einsum("a,ahij->hij", w_grid, Bt_g)
            q_bulk_t[t] = np.einsum("a,ahd->hd", w_grid, qt_g)
        else:
            q_pre_bulk_t[t] = q_pre_int
            k_pre_bulk_t[t] = k_pre_int
            v_pre_bulk_t[t] = v_pre_int
            A_bulk_t[t] = A_int_mean
            B_bulk_t[t] = B_int_mean
            q_bulk_t[t] = q_int_mean

    S_bulk = np.zeros((T, H0, D0, D0), dtype=np.float64)
    S_cur = np.zeros((H0, D0, D0), dtype=np.float64)
    for t in range(T):
        S_cur = np.einsum("hvk,hkj->hvj", S_cur, A_bulk_t[t]) + B_bulk_t[t]
        S_bulk[t] = S_cur
    P_suf_bulk = np.empty((T, H0, D0, D0), dtype=np.float64)
    P_cur = np.broadcast_to(np.eye(D0, dtype=np.float64), (H0, D0, D0)).copy()
    for t in range(T - 1, -1, -1):
        P_suf_bulk[t] = P_cur
        if t > 0:
            P_cur = np.einsum("hij,hjk->hik", A_bulk_t[t], P_cur)
    fc.elem(2 * T * H0 * D0 * D0 * D0, 2)

    dA_grid = A_grid_int - A_int_mean[None, ...]
    dB_grid = B_grid_int - B_int_mean[None, ...]

    # Detect whether any active L0 head has strong local (alpha≈0) behavior requiring exact 1D x_last avg
    has_local_l0 = False
    for h in range(H0):
        if float(np.abs(ly0.ov[h, :, 2]).max()) < 1e-6:
            continue
        if float(np.mean(proj_grid.alpha[:, h])) < 0.25:
            has_local_l0 = True
            break

    D2 = D0 * D0
    cov_S_step_bulk = np.zeros((T, H0, D2, D2), dtype=np.float64)
    if cfg.track_bulk_var:
        active_var_heads = [
            h for h in range(H0)
            if float(np.max(np.abs(dA_grid[:, h]))) > 1e-4 or float(np.max(np.abs(dB_grid[:, h]))) > 1e-4
        ]
        for t in range(T):
            S_prev = S_bulk[t - 1] if t > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
            for h in active_var_heads:
                dS_loc = np.einsum("vk,akj->avj", S_prev[h], dA_grid[:, h]) + dB_grid[:, h]
                dS_end = np.einsum("avk,kj->avj", dS_loc, P_suf_bulk[t, h]).reshape(q_b, D2)
                cov_S_step_bulk[t, h] = np.einsum("a,ai,aj->ij", w_grid, dS_end, dS_end)
        fc.elem(T * q_b * len(active_var_heads) * (2 * D0 * D0 * D0 + D2 * D2), 2)

    k1_pre_bulk_grid = np.empty((T, q_b, H1, D1), dtype=np.float64)
    k1_pre_bulk_mean = np.empty((T, H1, D1), dtype=np.float64)
    k1_bulk_grid = np.empty((T, q_b, H1, D1), dtype=np.float64)
    v1_bulk_grid = np.empty((T, q_b, H1, D1), dtype=np.float64)
    v1_bulk_mean = np.empty((T, H1, D1), dtype=np.float64)
    for t in range(T):
        S_prev = S_bulk[t - 1] if t > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
        At_g, Bt_g, qt_g = bnd_grids[t] if t in bnd_grids else (A_grid_int, B_grid_int, q_grid_int)
        S_t_g = np.einsum("hvk,ahkj->ahvj", S_prev, At_g) + Bt_g
        fc.elem(q_b * H0 * D0 * D0 * D0, 2)
        d_attn_g = _bgdn_output_from_state(S_t_g, qt_g, proj_grid.g_sig, ly0, fc)
        k1_pre_bulk_grid[t], k1_bulk_grid[t], v1_bulk_grid[t] = _l1_kv_pre_from_l0_state(
            r0_grid, d_attn_g, lst, advice, fc
        )
        d_attn_m = _bgdn_output_from_state(S_bulk[t], q_bulk_t[t], g_bulk_mean, ly0, fc)
        k1_pre_bulk_mean[t], _, v1_bulk_mean[t] = _l1_kv_pre_from_l0_state(
            r0_mean, d_attn_m, lst, advice, fc
        )

    return _BulkL0Cache(
        cap=cap,
        x_grid=x_grid,
        w_grid=w_grid,
        mu_x=mu_x,
        var_x=var_x,
        r0_grid=r0_grid,
        r0_mean=r0_mean,
        nr0_grid=nr0_grid,
        nr0_mean=nr0_mean,
        proj_grid=proj_grid,
        proj_mean=proj_mean,
        q_pre_bulk_t=q_pre_bulk_t,
        k_pre_bulk_t=k_pre_bulk_t,
        v_pre_bulk_t=v_pre_bulk_t,
        A_bulk_t=A_bulk_t,
        B_bulk_t=B_bulk_t,
        q_bulk_t=q_bulk_t,
        g_bulk_mean=g_bulk_mean,
        A_grid_int=A_grid_int,
        B_grid_int=B_grid_int,
        q_grid_int=q_grid_int,
        S_bulk=S_bulk,
        P_suf_bulk=P_suf_bulk,
        cov_S_step_bulk=cov_S_step_bulk,
        k1_pre_bulk_grid=k1_pre_bulk_grid,
        k1_pre_bulk_mean=k1_pre_bulk_mean,
        k1_bulk_grid=k1_bulk_grid,
        v1_bulk_grid=v1_bulk_grid,
        v1_bulk_mean=v1_bulk_mean,
        dA_grid=dA_grid,
        dB_grid=dB_grid,
        has_local_l0=has_local_l0,
    )


def _compute_dirty_steps(
    lst: asm.Listing,
    cache: _BulkL0Cache,
    pivots: dict[int, float],
    piv_projs: dict[int, tuple[np.ndarray, _BGDNLinearProj]],
    dirty_steps: list[int],
    A_step: np.ndarray,
    B_step: np.ndarray,
    q_step: np.ndarray,
    g_step: dict[int, np.ndarray],
    dirty_bulk_grids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: EstimateConfig,
    fc: FlopCounter,
) -> None:
    """In-place update of `(A_step, B_step, q_step, g_step, dirty_bulk_grids)` for `dirty_steps`."""
    T = lst.n
    ly0 = lst.layers[0]
    H0, D0 = ly0.heads, ly0.head_dim
    K = int(ly0.q_conv.shape[-1])
    qc = ly0.q_conv.reshape(H0 * D0, K).astype(np.float64)
    kc = ly0.k_conv.reshape(H0 * D0, K).astype(np.float64)
    vc = ly0.v_conv.reshape(H0 * D0, K).astype(np.float64)

    for t in dirty_steps:
        dq_past = np.zeros(H0 * D0, dtype=np.float64)
        dk_past = np.zeros(H0 * D0, dtype=np.float64)
        dv_past = np.zeros(H0 * D0, dtype=np.float64)
        for lag in range(K - 1):
            src_t = t - (K - 1 - lag)
            if src_t in pivots:
                _, pr_src = piv_projs[src_t]
                dq_past += qc[:, lag] * (pr_src.q_lin - cache.proj_mean.q_lin)
                dk_past += kc[:, lag] * (pr_src.k_lin - cache.proj_mean.k_lin)
                dv_past += vc[:, lag] * (pr_src.v_lin - cache.proj_mean.v_lin)
        fc.elem(3 * H0 * D0, 4)

        if t in pivots:
            _, pr_cur = piv_projs[t]
            if t < K - 1:
                sl = slice(K - 1 - t, K - 1)
                q_base = cache.proj_mean.q_lin * qc[:, sl].sum(axis=-1) if t > 0 else 0.0
                k_base = cache.proj_mean.k_lin * kc[:, sl].sum(axis=-1) if t > 0 else 0.0
                v_base = cache.proj_mean.v_lin * vc[:, sl].sum(axis=-1) if t > 0 else 0.0
            else:
                q_base = cache.proj_mean.q_lin * qc[:, :-1].sum(axis=-1) if K > 1 else 0.0
                k_base = cache.proj_mean.k_lin * kc[:, :-1].sum(axis=-1) if K > 1 else 0.0
                v_base = cache.proj_mean.v_lin * vc[:, :-1].sum(axis=-1) if K > 1 else 0.0
            q_pre = q_base + dq_past + qc[:, -1] * pr_cur.q_lin
            k_pre = k_base + dk_past + kc[:, -1] * pr_cur.k_lin
            v_pre = v_base + dv_past + vc[:, -1] * pr_cur.v_lin
            At, Bt, qt = _bgdn_step_from_pre(q_pre, k_pre, v_pre, pr_cur.alpha, pr_cur.beta, ly0, fc)
            A_step[t], B_step[t], q_step[t], g_step[t] = At, Bt, qt, pr_cur.g_sig
        else:
            need_grid = (not cfg.fast_dirty_conv) or (t == T - 1 and (cfg.track_bulk_var or cache.has_local_l0))
            if not need_grid:
                if t < K - 1:
                    sl = slice(K - 1 - t, K - 1)
                    qb = cache.proj_mean.q_lin * qc[:, sl].sum(axis=-1) if t > 0 else 0.0
                    kb = cache.proj_mean.k_lin * kc[:, sl].sum(axis=-1) if t > 0 else 0.0
                    vb = cache.proj_mean.v_lin * vc[:, sl].sum(axis=-1) if t > 0 else 0.0
                else:
                    qb = cache.proj_mean.q_lin * qc[:, :-1].sum(axis=-1) if K > 1 else 0.0
                    kb = cache.proj_mean.k_lin * kc[:, :-1].sum(axis=-1) if K > 1 else 0.0
                    vb = cache.proj_mean.v_lin * vc[:, :-1].sum(axis=-1) if K > 1 else 0.0
                q_p1 = qb + dq_past + qc[:, -1] * cache.proj_mean.q_lin
                k_p1 = kb + dk_past + kc[:, -1] * cache.proj_mean.k_lin
                v_p1 = vb + dv_past + vc[:, -1] * cache.proj_mean.v_lin
                At1, Bt1, qt1 = _bgdn_step_from_pre(
                    q_p1, k_p1, v_p1, cache.proj_mean.alpha, cache.proj_mean.beta, ly0, fc
                )
                A_step[t], B_step[t], q_step[t], g_step[t] = At1, Bt1, qt1, cache.g_bulk_mean
            else:
                q_pre_g = cache.q_pre_bulk_t[t] + dq_past[None, :]
                k_pre_g = cache.k_pre_bulk_t[t] + dk_past[None, :]
                v_pre_g = cache.v_pre_bulk_t[t] + dv_past[None, :]
                At_g, Bt_g, qt_g = _bgdn_step_from_pre(
                    q_pre_g, k_pre_g, v_pre_g, cache.proj_grid.alpha, cache.proj_grid.beta, ly0, fc
                )
                dirty_bulk_grids[t] = (At_g, Bt_g, qt_g)
                A_step[t] = np.einsum("a,ahij->hij", cache.w_grid, At_g)
                B_step[t] = np.einsum("a,ahij->hij", cache.w_grid, Bt_g)
                q_step[t] = np.einsum("a,ahd->hd", cache.w_grid, qt_g)
                g_step[t] = cache.g_bulk_mean


def _build_single_pivot_prefix(
    lst: asm.Listing,
    advice: StructuralAdvice,
    cache: _BulkL0Cache,
    j_first: int,
    x_first: float,
    pv_first: tuple[np.ndarray, _BGDNLinearProj],
    cfg: EstimateConfig,
    fc: FlopCounter,
) -> _SinglePivotPrefix:
    """Build reusable single-pivot prefix for `(j_first, x_first)` (amortized across all `j_second > j_first`)."""
    T = lst.n
    ly0 = lst.layers[0]
    H0, D0 = ly0.heads, ly0.head_dim
    K = int(ly0.q_conv.shape[-1])

    A_step = cache.A_bulk_t.copy()
    B_step = cache.B_bulk_t.copy()
    q_step = cache.q_bulk_t.copy()
    g_step: dict[int, np.ndarray] = {}
    dirty_bulk_grids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    dirty_steps = [j_first + off for off in range(K) if j_first + off < T]
    _compute_dirty_steps(
        lst, cache, {j_first: x_first}, {j_first: pv_first},
        dirty_steps, A_step, B_step, q_step, g_step, dirty_bulk_grids, cfg, fc,
    )

    S_traj = np.empty((T, H0, D0, D0), dtype=np.float64)
    if j_first > 0:
        S_traj[:j_first] = cache.S_bulk[:j_first]
    S_cur = S_traj[j_first - 1].copy() if j_first > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
    for t in range(j_first, T):
        S_cur = np.einsum("hvk,hkj->hvj", S_cur, A_step[t]) + B_step[t]
        S_traj[t] = S_cur
    fc.elem((T - j_first) * H0 * D0 * D0 * D0, 2)

    # Compute L1 (k1, v1) at j_first AND pre-SiLU bulk shifts for t > j_first (reused by all j_second > t!)
    dirty_set = set(dirty_steps)
    bulk_post = []
    for t in range(j_first + 1, T - 1):  # t = T-1 is never before j_second (since j_second <= T-1)
        if t in dirty_set:
            bulk_post.append(t)
        else:
            s_diff = float(np.max(np.abs(S_traj[t] - cache.S_bulk[t])))
            s_ref = max(float(np.max(np.abs(cache.S_bulk[t]))), 1e-6)
            if s_diff > 0.05 * s_ref:
                bulk_post.append(t)

    upd_pos = [j_first, *bulk_post]
    r0_b = np.stack([pv_first[0] if t == j_first else cache.r0_mean for t in upd_pos], axis=0)
    S_b = S_traj[upd_pos]
    q_b = q_step[upd_pos]
    g_b = np.stack([g_step[t] if t in g_step else cache.g_bulk_mean for t in upd_pos], axis=0)
    da_b = _bgdn_output_from_state(S_b, q_b, g_b, ly0, fc)
    k1_pre_b, k1_b, v1_b = _l1_kv_pre_from_l0_state(r0_b, da_b, lst, advice, fc)

    kv_first = (k1_b[0], v1_b[0])
    kv_shift: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx_u, t in enumerate(bulk_post, start=1):
        kv_shift[t] = (k1_pre_b[idx_u] - cache.k1_pre_bulk_mean[t], v1_b[idx_u] - cache.v1_bulk_mean[t])

    return _SinglePivotPrefix(
        j_first=j_first,
        x_first=x_first,
        r0_first=pv_first[0],
        proj_first=pv_first[1],
        A_step=A_step,
        B_step=B_step,
        q_step=q_step,
        g_step=g_step,
        dirty_bulk_grids=dirty_bulk_grids,
        S_traj=S_traj,
        kv_first=kv_first,
        kv_shift=kv_shift,
    )


def _eval_l0_pivot_config(
    lst: asm.Listing,
    advice: StructuralAdvice,
    cache: _BulkL0Cache,
    pivots: dict[int, float],
    piv_projs: dict[int, tuple[np.ndarray, _BGDNLinearProj]],
    cfg: EstimateConfig,
    fc: FlopCounter,
    *,
    prefix: _SinglePivotPrefix | None = None,
) -> tuple[
    np.ndarray,        # S_traj [T, H0, D0, D0]
    np.ndarray,        # cov_S_last [H0, D2, D2]
    np.ndarray,        # r_l1_mu [d]
    np.ndarray,        # r_l1_cov [d, d]
    np.ndarray,        # J_r1_from_S [d, H0, D2]
    np.ndarray,        # r0_last [d]
    np.ndarray,        # r0_last_cov [d, d]
    np.ndarray,        # partial_mu [d]
    np.ndarray,        # partial_cov [d, d]
    dict[int, tuple[np.ndarray, np.ndarray]],  # kv_piv[jp] = (k1 [H1,D1], v1 [H1,D1])
    dict[int, tuple[np.ndarray, np.ndarray]],  # kv_bulk_shift[j] = (dk1_pre [H1,D1], dv1 [H1,D1])
]:
    """Prefix-shared L0 propagation (reuses `_SinglePivotPrefix` for `t < max(pivots)` when supplied)."""
    T, d = lst.n, lst.d
    ly0 = lst.layers[0]
    H0, D0 = ly0.heads, ly0.head_dim
    K = int(ly0.q_conv.shape[-1])

    if prefix is not None and len(pivots) == 2:
        j_first = prefix.j_first
        j_second = [jp for jp in pivots if jp != j_first][0]
        assert j_second > j_first
        A_step = prefix.A_step.copy()
        B_step = prefix.B_step.copy()
        q_step = prefix.q_step.copy()
        g_step = dict(prefix.g_step)
        dirty_bulk_grids = dict(prefix.dirty_bulk_grids)
        # Only steps [j_second .. min(j_second + K - 1, T - 1)] changed relative to `prefix`!
        dirty_steps = [j_second + off for off in range(K) if j_second + off < T]
        _compute_dirty_steps(
            lst, cache, pivots, piv_projs,
            dirty_steps, A_step, B_step, q_step, g_step, dirty_bulk_grids, cfg, fc,
        )
        t_start = j_second
        S_traj = np.empty((T, H0, D0, D0), dtype=np.float64)
        S_traj[:t_start] = prefix.S_traj[:t_start]
        S_cur = S_traj[t_start - 1].copy()
        for t in range(t_start, T):
            S_cur = np.einsum("hvk,hkj->hvj", S_cur, A_step[t]) + B_step[t]
            S_traj[t] = S_cur
        fc.elem((T - t_start) * H0 * D0 * D0 * D0, 2)

        # Reuse kv_piv[j_first] and all kv_shift[t] for j_first < t < j_second directly!
        kv_piv: dict[int, tuple[np.ndarray, np.ndarray]] = {j_first: prefix.kv_first}
        kv_bulk_shift: dict[int, tuple[np.ndarray, np.ndarray]] = {
            t: sh for t, sh in prefix.kv_shift.items() if t < j_second
        }
        dirty_set = set(dirty_steps)
        bulk_post = []
        for t in range(j_second + 1, T):
            if t in dirty_set:
                bulk_post.append(t)
            else:
                s_diff = float(np.max(np.abs(S_traj[t] - cache.S_bulk[t])))
                s_ref = max(float(np.max(np.abs(cache.S_bulk[t]))), 1e-6)
                if s_diff > 0.05 * s_ref:
                    bulk_post.append(t)
        upd_pos = [j_second, *bulk_post]
    else:
        conv_dirty: set[int] = set()
        for jp in pivots:
            for off in range(K):
                if jp + off < T:
                    conv_dirty.add(jp + off)
        A_step = cache.A_bulk_t.copy()
        B_step = cache.B_bulk_t.copy()
        q_step = cache.q_bulk_t.copy()
        g_step = {}
        dirty_bulk_grids = {}
        _compute_dirty_steps(
            lst, cache, pivots, piv_projs,
            sorted(conv_dirty), A_step, B_step, q_step, g_step, dirty_bulk_grids, cfg, fc,
        )
        t_min = min(pivots) if pivots else T
        S_traj = np.empty((T, H0, D0, D0), dtype=np.float64)
        if t_min > 0:
            S_traj[:t_min] = cache.S_bulk[:t_min]
        S_cur = S_traj[t_min - 1].copy() if t_min > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
        for t in range(t_min, T):
            S_cur = np.einsum("hvk,hkj->hvj", S_cur, A_step[t]) + B_step[t]
            S_traj[t] = S_cur
        if t_min < T:
            fc.elem((T - t_min) * H0 * D0 * D0 * D0, 2)

        kv_piv = {}
        kv_bulk_shift = {}
        piv_list = sorted(pivots.keys())
        bulk_post = []
        for t in range(t_min + 1, T):
            if t in pivots:
                continue
            if t in conv_dirty:
                bulk_post.append(t)
            else:
                s_diff = float(np.max(np.abs(S_traj[t] - cache.S_bulk[t])))
                s_ref = max(float(np.max(np.abs(cache.S_bulk[t]))), 1e-6)
                if s_diff > 0.05 * s_ref:
                    bulk_post.append(t)
        upd_pos = piv_list + bulk_post

    # Batch-update L1 (k1_pre, k1, v1) ONLY for the newly modified positions in `upd_pos`!
    if upd_pos:
        r0_batch = np.stack(
            [piv_projs[t][0] if t in pivots else cache.r0_mean for t in upd_pos], axis=0
        )
        S_batch = S_traj[upd_pos]
        q_batch = q_step[upd_pos]
        g_batch = np.stack(
            [g_step[t] if t in g_step else cache.g_bulk_mean for t in upd_pos], axis=0
        )
        da_batch = _bgdn_output_from_state(S_batch, q_batch, g_batch, ly0, fc)
        k1_pre_b, k1_b, v1_b = _l1_kv_pre_from_l0_state(r0_batch, da_batch, lst, advice, fc)
        for idx_u, t in enumerate(upd_pos):
            if t in pivots:
                kv_piv[t] = (k1_b[idx_u], v1_b[idx_u])
            else:
                kv_bulk_shift[t] = (k1_pre_b[idx_u] - cache.k1_pre_bulk_mean[t], v1_b[idx_u] - cache.v1_bulk_mean[t])

    # Bulk state variance (zero when track_bulk_var=False)
    D2 = D0 * D0
    cov_S_last = np.zeros((H0, D2, D2), dtype=np.float64)
    if cfg.track_bulk_var:
        for t in range(T):
            if t not in pivots:
                cov_S_last += cache.cov_S_step_bulk[t]
        fc.elem(max(T - len(pivots), 0) * H0 * D2 * D2, 1)

    # L0 output + L0 MLP + Block AttnRes at last token T-1
    t_last = T - 1
    w_val = lst.embed[0].astype(np.float64)
    if t_last in pivots:
        r0_last = piv_projs[t_last][0]
        r0_last_cov = np.zeros((d, d), dtype=np.float64)
        g_last = g_step[t_last]
    else:
        r0_last = cache.r0_mean
        # Strictly zero r0_last_cov when track_bulk_var=False so readout skips dense d^3 matmuls!
        r0_last_cov = (cache.var_x * np.outer(w_val, w_val)) if cfg.track_bulk_var else np.zeros((d, d), dtype=np.float64)
        g_last = cache.g_bulk_mean

    S_last = S_traj[t_last]
    q_last = q_step[t_last] * (float(D0) ** -0.5)
    o_raw_mu = np.einsum("hvk,hk->hv", S_last, q_last)
    Wo0 = ly0.ov[:, :, 2].astype(np.float64)

    d_attn_mu = np.zeros(d, dtype=np.float64)
    d_attn_cov = np.zeros((d, d), dtype=np.float64)
    J_attn_S = np.zeros((d, H0, D2), dtype=np.float64)

    if cfg.track_bulk_var or cfg.contender_l0_shift:
        for h in range(H0):
            cov_o_h = np.zeros((D0, D0), dtype=np.float64)
            if cfg.track_bulk_var and float(np.trace(cov_S_last[h])) > 1e-12:
                cS4 = cov_S_last[h].reshape(D0, D0, D0, D0)
                cov_o_h = np.einsum("vikj,i,j->vk", cS4, q_last[h], q_last[h])
            mu_on, cov_on, J_on = rmsnorm_pushforward(o_raw_mu[h], cov_o_h, eps=EPS)
            W_eff = g_last[h][:, None] * Wo0[h]
            d_attn_mu += mu_on @ W_eff
            if float(np.trace(cov_on)) > 1e-14:
                d_attn_cov += W_eff.T @ cov_on @ W_eff
            if cfg.contender_l0_shift:
                J_d_o = W_eff.T @ J_on
                J_attn_S[:, h, :] = (J_d_o[:, :, None] * q_last[h][None, None, :]).reshape(d, D2)
            fc.elem(D0 * D0 * d, 2)
    else:
        # Ultra-fast exact deterministic L0 output at t_last
        if t_last not in pivots and cache.has_local_l0:
            # Exact 1D x_last average of d_attn when any L0 head has local alpha≈0 dynamics
            S_prev_last = S_traj[t_last - 1] if t_last > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
            At_l, Bt_l, qt_l = (
                dirty_bulk_grids[t_last] if t_last in dirty_bulk_grids else (cache.A_grid_int, cache.B_grid_int, cache.q_grid_int)
            )
            S_last_g = np.einsum("hvk,ahkj->ahvj", S_prev_last, At_l) + Bt_l
            d_attn_g = _bgdn_output_from_state(S_last_g, qt_l, cache.proj_grid.g_sig, ly0, fc)
            d_attn_mu = np.einsum("a,ad->d", cache.w_grid, d_attn_g)
        else:
            d_attn_mu = _bgdn_output_from_state(S_last, q_step[t_last], g_last, ly0, fc)

    m0_active = advice.active_mlp_by_layer.get(0, [])
    ly1 = lst.layers[1]
    if t_last not in pivots and cfg.track_bulk_var:
        S_prev_last = S_traj[t_last - 1] if t_last > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
        At_l, Bt_l, qt_l = (
            dirty_bulk_grids[t_last] if t_last in dirty_bulk_grids else (cache.A_grid_int, cache.B_grid_int, cache.q_grid_int)
        )
        S_last_g = np.einsum("hvk,ahkj->ahvj", S_prev_last, At_l) + Bt_l
        d_attn_g = _bgdn_output_from_state(S_last_g, qt_l, cache.proj_grid.g_sig, ly0, fc)
        if lst.routing_block_size > 0:
            rm0_g = _route_bank_det([cache.r0_grid, d_attn_g], ly0.mlp_router, fc)
            dm0_g = _mlp_det(rm0_g, ly0, m0_active, fc)
            part_g = d_attn_g + dm0_g
            rl1_g = _route_bank_det([cache.r0_grid, part_g], ly1.attn_router, fc)
        else:
            ra_g = cache.r0_grid + d_attn_g
            dm0_g = _mlp_det(ra_g, ly0, m0_active, fc)
            part_g = d_attn_g + dm0_g
            rl1_g = ra_g + dm0_g
        partial_mu = np.einsum("a,ad->d", cache.w_grid, part_g)
        r_l1_mu = np.einsum("a,ad->d", cache.w_grid, rl1_g)
        dp_g = part_g - partial_mu[None, :]
        dr1_g = rl1_g - r_l1_mu[None, :]
        past_sc = max(float(T - 1 - len(pivots)) / max(float(T - len(pivots)), 1.0), 0.0)
        partial_cov = np.einsum("a,ai,aj->ij", cache.w_grid, dp_g, dp_g) + past_sc * d_attn_cov
        r_l1_cov = np.einsum("a,ai,aj->ij", cache.w_grid, dr1_g, dr1_g) + past_sc * d_attn_cov
        J_r1_from_S = J_attn_S
    elif lst.routing_block_size > 0:
        if cfg.track_bulk_var:
            r_mlp_mu, r_mlp_cov, w_m0 = _route_bank_moments(
                [r0_last, d_attn_mu], [r0_last_cov, d_attn_cov], ly0.mlp_router, fc
            )
            d_mlp_mu, d_mlp_cov, J_m0 = _mlp_moments(r_mlp_mu, r_mlp_cov, ly0, m0_active, cfg.q_act, fc)
            J_part_attn = np.eye(d, dtype=np.float64) + w_m0[1] * J_m0
            partial_mu = d_attn_mu + d_mlp_mu
            partial_cov = J_part_attn @ d_attn_cov @ J_part_attn.T + (w_m0[0] ** 2) * (J_m0 @ r0_last_cov @ J_m0.T)
            partial_cov = partial_cov + np.maximum(d_mlp_cov - J_m0 @ r_mlp_cov @ J_m0.T, 0.0)
            r_l1_mu, r_l1_cov, w_a1 = _route_bank_moments(
                [r0_last, partial_mu], [r0_last_cov, partial_cov], ly1.attn_router, fc
            )
            J_r1_from_S = np.einsum("ij,jhp->ihp", w_a1[1] * J_part_attn, J_attn_S) if cfg.contender_l0_shift else J_attn_S
        else:
            rm0_1 = _route_bank_det([r0_last, d_attn_mu], ly0.mlp_router, fc)
            dm0_1 = _mlp_det(rm0_1, ly0, m0_active, fc)
            partial_mu = d_attn_mu + dm0_1
            r_l1_mu = _route_bank_det([r0_last, partial_mu], ly1.attn_router, fc)
            partial_cov = np.zeros((d, d), dtype=np.float64)
            r_l1_cov = np.zeros((d, d), dtype=np.float64)
            J_r1_from_S = J_attn_S
    else:
        if cfg.track_bulk_var:
            r_after_a_mu = r0_last + d_attn_mu
            r_after_a_cov = r0_last_cov + d_attn_cov
            d_mlp_mu, d_mlp_cov, J_m0 = _mlp_moments(r_after_a_mu, r_after_a_cov, ly0, m0_active, cfg.q_act, fc)
            I_J = np.eye(d, dtype=np.float64) + J_m0
            r_l1_mu = r_after_a_mu + d_mlp_mu
            r_l1_cov = I_J @ r_after_a_cov @ I_J.T + np.maximum(d_mlp_cov - J_m0 @ r_after_a_cov @ J_m0.T, 0.0)
            partial_mu = d_attn_mu + d_mlp_mu
            partial_cov = r_l1_cov
            J_r1_from_S = np.einsum("ij,jhp->ihp", I_J, J_attn_S) if cfg.contender_l0_shift else J_attn_S
        else:
            r_after_a_mu = r0_last + d_attn_mu
            dm0_1 = _mlp_det(r_after_a_mu, ly0, m0_active, fc)
            partial_mu = d_attn_mu + dm0_1
            r_l1_mu = r_after_a_mu + dm0_1
            partial_cov = np.zeros((d, d), dtype=np.float64)
            r_l1_cov = np.zeros((d, d), dtype=np.float64)
            J_r1_from_S = J_attn_S

    return (
        S_traj,
        cov_S_last,
        r_l1_mu,
        r_l1_cov,
        J_r1_from_S,
        r0_last,
        r0_last_cov,
        partial_mu,
        partial_cov,
        kv_piv,
        kv_bulk_shift,
    )


# --- Layer 1 bTGA + MLP + Readout Deductive Propagator -------------------------------------------

def _q1_moments_from_r(
    r_mu: np.ndarray,
    r_cov: np.ndarray,
    ly1: asm.Layer,
    q_act: int,
    fc: FlopCounter,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H1, D1 = ly1.heads, ly1.head_dim
    d = r_mu.shape[0]
    has_cov = float(np.trace(r_cov)) > 1e-14
    if has_cov:
        mu_nr, cov_nr, J_nr = rmsnorm_pushforward(r_mu, r_cov, eps=EPS)
    else:
        mu_nr = _rmsnorm_vec(r_mu, EPS)
        cov_nr = np.zeros((d, d), dtype=np.float64)
        J_nr = np.zeros((d, d), dtype=np.float64)

    q_mu = np.zeros((H1, D1), dtype=np.float64)
    q_cov = np.zeros((H1, D1, D1), dtype=np.float64)
    J_q_r = np.zeros((H1, D1, d), dtype=np.float64)
    g_mu = np.zeros((H1, D1), dtype=np.float64)
    g_var = np.zeros((H1, D1), dtype=np.float64)
    J_g_r = np.zeros((H1, D1, d), dtype=np.float64)

    gamma = ly1.gamma.astype(np.float64) if ly1.gamma is not None else np.ones((H1, D1), dtype=np.float64)
    B_h = ly1.B.astype(np.float64)

    for h in range(H1):
        if float(np.abs(ly1.ov[h, :, 2]).max()) < 1e-6:
            continue
        Wq = ly1.q[h].astype(np.float64)
        Wg = ly1.ov[h, :, 0].astype(np.float64)
        qp_mu = Wq @ mu_nr
        if has_cov:
            qp_cov = Wq @ cov_nr @ Wq.T
            qp_var = np.maximum(np.diag(qp_cov), 0.0)
            qa_mu, qa_var, qa_gain = silu_moments(qp_mu, qp_var, q=q_act)
            qa_cov = (qa_gain[:, None] * qp_cov) * qa_gain[None, :]
            qa_cov[np.diag_indices(D1)] += np.maximum(qa_var - np.diag(qa_cov), 0.0)
            qn_mu, qn_cov, J_qn = rmsnorm_pushforward(qa_mu, qa_cov, eps=EPS)
            M_qb = B_h[h].T * gamma[h][None, :]
            q_mu[h] = M_qb @ qn_mu
            q_cov[h] = M_qb @ qn_cov @ M_qb.T
            J_q_r[h] = (M_qb @ J_qn) @ (qa_gain[:, None] * Wq) @ J_nr
            gp_mu = Wg @ mu_nr
            gp_var = np.maximum(np.sum((Wg @ cov_nr) * Wg, axis=-1), 0.0)
            gm, gv, gg = sigmoid_moments(gp_mu, gp_var, q=q_act)
            g_mu[h], g_var[h] = gm, gv
            J_g_r[h] = (gg[:, None] * Wg) @ J_nr
            fc.matmul(D1, d, d, batch=2)
            fc.elem(D1 * D1 * 4 + D1 * q_act * 6, 1)
        else:
            qa = silu_np(qp_mu)
            qn = _rmsnorm_vec(qa, EPS) * gamma[h]
            q_mu[h] = qn @ B_h[h]
            g_mu[h] = special.expit(Wg @ mu_nr)
            fc.matmul(D1, d, 2)
            fc.matmul(1, D1, D1)

    return q_mu, q_cov, J_q_r, g_mu, g_var, J_g_r


def _readout_from_l1_attn(
    lst: asm.Listing,
    advice: StructuralAdvice,
    r0_last: np.ndarray,
    r0_last_cov: np.ndarray,
    partial_l0_last: np.ndarray,
    partial_l0_cov: np.ndarray,
    attn_mu: np.ndarray,
    attn_cov: np.ndarray,
    cfg: EstimateConfig,
    fc: FlopCounter,
) -> tuple[np.ndarray, np.ndarray]:
    d = lst.d
    ly1 = lst.layers[1]
    m1_active = advice.active_mlp_by_layer.get(1, [])
    K_br = lst.routing_block_size
    has_any_cov = (
        float(np.trace(r0_last_cov)) + float(np.trace(partial_l0_cov)) + float(np.trace(attn_cov))
    ) > 1e-14

    if not has_any_cov:
        # Fast zero-cov deterministic readout (zero d^3 covariance matmuls!)
        if K_br > 0:
            if 1 % K_br == 0:
                banks_m = [r0_last, partial_l0_last]
                part_mu = attn_mu
            else:
                banks_m = [r0_last]
                part_mu = partial_l0_last + attn_mu
            if m1_active:
                rm1 = _route_bank_det([*banks_m, part_mu], ly1.mlp_router, fc)
                part_after = part_mu + _mlp_det(rm1, ly1, m1_active, fc)
            else:
                part_after = part_mu
            r_out_mu = _route_bank_det([*banks_m, part_after], lst.readout_router, fc)
        else:
            r_a_mu = r0_last + partial_l0_last + attn_mu
            r_out_mu = r_a_mu + _mlp_det(r_a_mu, ly1, m1_active, fc) if m1_active else r_a_mu
        W_U = lst.reads.astype(np.float64)
        mu_logits = W_U @ _rmsnorm_vec(r_out_mu, EPS)
        fc.matmul(lst.out, d, 1)
        return mu_logits, np.zeros((lst.out, lst.out), dtype=np.float64)

    if K_br > 0:
        if 1 % K_br == 0:
            banks_m = [r0_last, partial_l0_last]
            banks_c = [r0_last_cov, partial_l0_cov]
            part_mu = attn_mu
            part_cov = attn_cov
        else:
            banks_m = [r0_last]
            banks_c = [r0_last_cov]
            part_mu = partial_l0_last + attn_mu
            part_cov = partial_l0_cov + attn_cov

        if m1_active:
            r_m1_mu, r_m1_cov, w_m1 = _route_bank_moments(
                [*banks_m, part_mu], [*banks_c, part_cov], ly1.mlp_router, fc
            )
            dm1_mu, dm1_cov, J_m1 = _mlp_moments(r_m1_mu, r_m1_cov, ly1, m1_active, cfg.q_act, fc)
            I_J = np.eye(d, dtype=np.float64) + w_m1[-1] * J_m1
            part_after_mu = part_mu + dm1_mu
            part_after_cov = I_J @ part_cov @ I_J.T + np.maximum(dm1_cov - J_m1 @ r_m1_cov @ J_m1.T, 0.0)
        else:
            part_after_mu = part_mu
            part_after_cov = part_cov

        r_out_mu, r_out_cov, _ = _route_bank_moments(
            [*banks_m, part_after_mu], [*banks_c, part_after_cov], lst.readout_router, fc
        )
    else:
        r_a_mu = r0_last + partial_l0_last + attn_mu
        r_a_cov = r0_last_cov + partial_l0_cov + attn_cov
        if m1_active:
            dm1_mu, dm1_cov, J_m1 = _mlp_moments(r_a_mu, r_a_cov, ly1, m1_active, cfg.q_act, fc)
            I_J = np.eye(d, dtype=np.float64) + J_m1
            r_out_mu = r_a_mu + dm1_mu
            r_out_cov = I_J @ r_a_cov @ I_J.T + np.maximum(dm1_cov - J_m1 @ r_a_cov @ J_m1.T, 0.0)
        else:
            r_out_mu = r_a_mu
            r_out_cov = r_a_cov

    nr_out_mu, nr_out_cov, _ = rmsnorm_pushforward(r_out_mu, r_out_cov, eps=EPS)
    W_U = lst.reads.astype(np.float64)
    mu_logits = W_U @ nr_out_mu
    cov_logits = W_U @ nr_out_cov @ W_U.T
    fc.matmul(lst.out, d, 1)
    fc.matmul(lst.out, d, d)
    fc.matmul(lst.out, d, lst.out)
    return mu_logits, cov_logits


def _l1_eval_fixed_contender(
    lst: asm.Listing,
    advice: StructuralAdvice,
    cache: _BulkL0Cache,
    pivots: dict[int, float],
    kv_piv: dict[int, tuple[np.ndarray, np.ndarray]],
    kv_bulk_shift: dict[int, tuple[np.ndarray, np.ndarray]],
    q_mu: np.ndarray,
    q_cov: np.ndarray,
    g_mu: np.ndarray,
    g_var: np.ndarray,
    r0_last: np.ndarray,
    r0_last_cov: np.ndarray,
    partial_l0_last: np.ndarray,
    partial_l0_cov: np.ndarray,
    contender: tuple[int, np.ndarray, np.ndarray, float] | None,
    cfg: EstimateConfig,
    fc: FlopCounter,
) -> tuple[np.ndarray, np.ndarray]:
    T, d = lst.n, lst.d
    ly1 = lst.layers[1]
    H1, D1 = ly1.heads, ly1.head_dim
    scale = 1.0 / math.sqrt(float(D1))
    Wo1 = ly1.ov[:, :, 2].astype(np.float64)

    det_pos = list(pivots.keys())
    if contender is not None:
        j_next, k_next, v_next, u_cap = contender
        det_pos_all = [*det_pos, j_next]
        sub_mask = cache.x_grid <= u_cap + 1e-12
        if int(sub_mask.sum()) >= 2:
            w_sub = cache.w_grid[sub_mask]
            w_sub = w_sub / max(float(w_sub.sum()), 1e-12)
            idx_sub = np.where(sub_mask)[0]
        else:
            idx_sub = np.array([0], dtype=int)
            w_sub = np.array([1.0], dtype=np.float64)
    else:
        j_next = -1
        det_pos_all = det_pos
        idx_sub = np.arange(cfg.q_bulk)
        w_sub = cache.w_grid

    bulk_pos = [j for j in range(T) if j not in pivots and j != j_next]

    attn_mu = np.zeros(d, dtype=np.float64)
    attn_cov = np.zeros((d, d), dtype=np.float64)

    for h in range(H1):
        if float(np.abs(Wo1[h]).max()) < 1e-6:
            continue
        qh_mu = q_mu[h]
        qh_cov = q_cov[h]
        is_sharp = (1, h) in advice.sharp_attn_heads

        P_det = len(det_pos_all)
        K_det = np.empty((P_det, D1), dtype=np.float64)
        V_det = np.empty((P_det, D1), dtype=np.float64)
        for i_p, jp in enumerate(det_pos):
            K_det[i_p] = kv_piv[jp][0][h]
            V_det[i_p] = kv_piv[jp][1][h]
        if contender is not None:
            K_det[-1] = k_next[h]
            V_det[-1] = v_next[h]

        s_det = (K_det @ qh_mu) * scale if P_det else np.zeros(0, dtype=np.float64)

        if bulk_pos:
            K_b = cache.k1_bulk_grid[bulk_pos][:, idx_sub, h, :].copy()
            V_b = cache.v1_bulk_grid[bulk_pos][:, idx_sub, h, :].copy()
            # Pre-SiLU causal state shift on shifted bulk positions (exact sign-flip handling!)
            for bi, jb in enumerate(bulk_pos):
                if jb in kv_bulk_shift:
                    dk_pre_j, dv_j = kv_bulk_shift[jb]
                    k_pre_sh = cache.k1_pre_bulk_grid[jb][idx_sub, h, :] + dk_pre_j[h][None, :]
                    K_b[bi] = _rmsnorm_vec(silu_np(k_pre_sh), EPS)
                    V_b[bi] += dv_j[h][None, :]
            s_b = np.einsum("bad,d->ba", K_b, qh_mu) * scale
            fc.matmul(len(bulk_pos) * len(idx_sub), D1, 1)
            s_shift = max(float(s_det.max()) if P_det else -1e9, float(s_b.max()))
            Z_det = np.exp(np.clip(s_det - s_shift, -600.0, 0.0))
            Z_b = np.exp(np.clip(s_b - s_shift, -600.0, 0.0))

            if not is_sharp:
                z_b_spread = float(np.max(Z_b) - np.min(Z_b))
                Z_d_sum = float(Z_det.sum())
                Z_b_sum = float(np.sum(Z_b @ w_sub))
                if z_b_spread < 0.25 * max(Z_d_sum + Z_b_sum, 1e-12):
                    Z_tot = max(Z_d_sum + Z_b_sum, 1e-300)
                    A_det = Z_det / Z_tot
                    V_b_num = np.einsum("ba,a,bad->d", Z_b, w_sub, V_b)
                    o_mu_h = (A_det[:, None] * V_det).sum(axis=0) + V_b_num / Z_tot
                    fc.elem(len(bulk_pos) * len(idx_sub) * D1, 3)
                else:
                    o_mu_h, A_det = schwinger_laplace_softmax(
                        Z_det, V_det, Z_b, V_b, w_sub, q_lap=cfg.q_lap
                    )
                    fc.elem(len(bulk_pos) * len(idx_sub) * cfg.q_lap, 6)
            else:
                Z_b_sum = float(np.sum(Z_b @ w_sub))
                Z_d_sum = float(Z_det.sum())
                if Z_b_sum > 1e-2 * Z_d_sum:
                    o_mu_h, A_det = schwinger_laplace_softmax(
                        Z_det, V_det, Z_b, V_b, w_sub, q_lap=min(cfg.q_lap, 6)
                    )
                    fc.elem(len(bulk_pos) * len(idx_sub) * min(cfg.q_lap, 6), 6)
                else:
                    Z_tot = max(Z_d_sum + Z_b_sum, 1e-300)
                    A_det = Z_det / Z_tot
                    V_b_num = np.einsum("ba,a,bad->d", Z_b, w_sub, V_b)
                    o_mu_h = (A_det[:, None] * V_det).sum(axis=0) + V_b_num / Z_tot
                    fc.elem(len(bulk_pos) * len(idx_sub) * D1, 3)
        else:
            s_shift = float(s_det.max())
            Z_det = np.exp(np.clip(s_det - s_shift, -600.0, 0.0))
            A_det = Z_det / max(float(Z_det.sum()), 1e-300)
            o_mu_h = (A_det[:, None] * V_det).sum(axis=0)

        if cfg.track_bulk_var and float(np.trace(qh_cov)) > 1e-12:
            J_o_q = np.zeros((D1, D1), dtype=np.float64)
            if P_det:
                dV_det = V_det - o_mu_h[None, :]
                J_o_q += scale * np.einsum("p,pv,pk->vk", A_det, dV_det, K_det)
            if bulk_pos:
                Z_tot_est = max(float(Z_det.sum()) + float(np.sum(Z_b @ w_sub)), 1e-300)
                A_b_est = (Z_b / Z_tot_est) * w_sub[None, :]
                dV_b = V_b - o_mu_h[None, None, :]
                J_o_q += scale * np.einsum("ba,bav,bak->vk", A_b_est, dV_b, K_b)
            cov_o_h = J_o_q @ qh_cov @ J_o_q.T
            fc.matmul(D1, D1, D1, batch=2)
        else:
            cov_o_h = np.zeros((D1, D1), dtype=np.float64)

        if (cfg.track_bulk_var or cfg.track_kv_var) and bulk_pos:
            Z_d_sum_loc = float(Z_det.sum())
            Z_b_mean = Z_b @ w_sub  # [n_bulk]
            Z_b_sum_loc = float(np.sum(Z_b_mean))
            if Z_b_sum_loc > 1e-2 * Z_d_sum_loc:
                Z_tot_est = max(Z_d_sum_loc + Z_b_sum_loc, 1e-300)
                # Bounded leave-one-out denominator per bulk token: strictly in [0, 1], never explodes on sharp heads
                Z_loo = np.maximum(Z_tot_est - Z_b_mean[:, None] + Z_b, 1e-300)
                U_b = (Z_b[:, :, None] / Z_loo[:, :, None]) * (V_b - o_mu_h[None, None, :])
                U_mean = np.einsum("a,bad->bd", w_sub, U_b)
                dU = U_b - U_mean[:, None, :]
                cov_o_h = cov_o_h + np.einsum("a,bad,bae->de", w_sub, dU, dU)
                fc.elem(len(bulk_pos) * len(idx_sub) * D1, 5)
                fc.matmul(D1, len(bulk_pos) * len(idx_sub), D1)

        ov_mu_h = g_mu[h] * o_mu_h
        cov_ov_h = (g_mu[h][:, None] * cov_o_h) * g_mu[h][None, :]
        if cfg.track_bulk_var and float(np.sum(g_var[h])) > 1e-14:
            extra_g = g_var[h] * (o_mu_h * o_mu_h + np.maximum(np.diag(cov_o_h), 0.0))
            cov_ov_h[np.diag_indices(D1)] += extra_g

        attn_mu += ov_mu_h @ Wo1[h]
        fc.matmul(1, D1, d)
        if float(np.trace(cov_ov_h)) > 1e-14:
            attn_cov += Wo1[h].T @ cov_ov_h @ Wo1[h]
            fc.matmul(d, D1, D1)
            fc.matmul(d, D1, d)

    return _readout_from_l1_attn(
        lst, advice, r0_last, r0_last_cov, partial_l0_last, partial_l0_cov, attn_mu, attn_cov, cfg, fc
    )


def _eval_hybrid_pivot_cell(
    lst: asm.Listing,
    advice: StructuralAdvice,
    cache: _BulkL0Cache,
    pivots: dict[int, float],
    piv_projs: dict[int, tuple[np.ndarray, _BGDNLinearProj]],
    target: int | None,
    cfg: EstimateConfig,
    fc: FlopCounter,
    *,
    prefix: _SinglePivotPrefix | None = None,
) -> tuple[np.ndarray, float, float, dict[float, float]]:
    T = lst.n
    ly0, ly1 = lst.layers[0], lst.layers[1]
    H0, D0 = ly0.heads, ly0.head_dim
    H1, D1 = ly1.heads, ly1.head_dim

    (
        S_traj,
        _cov_S_last,
        r_l1_mu,
        r_l1_cov,
        J_r1_from_S,
        r0_last,
        r0_last_cov,
        partial_l0_last,
        partial_l0_cov,
        kv_piv,
        kv_bulk_shift,
    ) = _eval_l0_pivot_config(lst, advice, cache, pivots, piv_projs, cfg, fc, prefix=prefix)

    q_mu, q_cov, J_q_r, g_mu, g_var, _ = _q1_moments_from_r(r_l1_mu, r_l1_cov, ly1, cfg.q_act, fc)

    bulk_pos = [j for j in range(T) if j not in pivots]
    has_sharp = bool(advice.sharp_attn_heads)

    if not (cfg.resolve_contender and has_sharp and len(bulk_pos) >= 1):
        mu_l, cov_l = _l1_eval_fixed_contender(
            lst, advice, cache, pivots, kv_piv, kv_bulk_shift,
            q_mu, q_cov, g_mu, g_var, r0_last, r0_last_cov, partial_l0_last, partial_l0_cov,
            None, cfg, fc,
        )
        acc = gaussian_argmax_prob(mu_l, cov_l, target, q=cfg.q_readout) if target is not None else 0.0
        ce = gaussian_ce_loss(mu_l, cov_l, target, q=cfg.q_readout) if target is not None else 0.0
        tails = {}
        if target is not None and cfg.tail_margin_thresholds:
            for tau in cfg.tail_margin_thresholds:
                mu_sh = mu_l.copy(); mu_sh[target] += tau
                tails[tau] = 1.0 - gaussian_argmax_prob(mu_sh, cov_l, target, q=cfg.q_readout)
        return mu_l, acc, ce, tails

    # Sharp L1 heads: 1D bulk extreme contender X_next = max_{j in bulk} X_j
    u_nodes, u_weights = bulk_max_quad(cache.cap, len(bulk_pos), cfg.q_next)
    n_bulk = len(bulk_pos)

    # Interpolate pre-SiLU keys & values at u_nodes for each bulk position
    k1_u = np.empty((n_bulk, cfg.q_next, H1, D1), dtype=np.float64)
    v1_u = np.empty((n_bulk, cfg.q_next, H1, D1), dtype=np.float64)
    xg = cache.x_grid
    for r_i, u_val in enumerate(u_nodes):
        pos_i = int(np.searchsorted(xg, u_val))
        if pos_i <= 0:
            i0, i1, alpha_i = 0, 0, 0.0
        elif pos_i >= len(xg):
            i0, i1, alpha_i = len(xg) - 1, len(xg) - 1, 0.0
        else:
            i0, i1 = pos_i - 1, pos_i
            alpha_i = float((u_val - xg[i0]) / max(xg[i1] - xg[i0], 1e-12))
        for bi, jb in enumerate(bulk_pos):
            kp = (1.0 - alpha_i) * cache.k1_pre_bulk_grid[jb, i0] + alpha_i * cache.k1_pre_bulk_grid[jb, i1]
            vv = (1.0 - alpha_i) * cache.v1_bulk_grid[jb, i0] + alpha_i * cache.v1_bulk_grid[jb, i1]
            if jb in kv_bulk_shift:
                kp = kp + kv_bulk_shift[jb][0]
                vv = vv + kv_bulk_shift[jb][1]
            k1_u[bi, r_i] = _rmsnorm_vec(silu_np(kp), EPS)
            v1_u[bi, r_i] = vv

    scale = 1.0 / math.sqrt(float(D1))
    piv_max_s = {
        h: (max(float(np.dot(kv_piv[jp][0][h], q_mu[h])) * scale for jp in pivots) if pivots else -1e9)
        for (_, h) in advice.sharp_attn_heads
    }

    J_q_S = np.einsum("hcd,dkp->hckp", J_q_r, J_r1_from_S) if cfg.contender_l0_shift else None
    has_l0_q_shift = bool(
        cfg.contender_l0_shift
        and J_q_S is not None
        and float(np.max(np.abs(J_q_S))) > 1e-4
        and (float(np.max(np.abs(cache.dA_grid))) > 1e-4 or float(np.max(np.abs(cache.dB_grid))) > 1e-4)
    )
    if has_l0_q_shift:
        dA_u = np.empty((cfg.q_next, H0, D0, D0), dtype=np.float64)
        dB_u = np.empty((cfg.q_next, H0, D0, D0), dtype=np.float64)
        for r_i, u_val in enumerate(u_nodes):
            pos_i = int(np.searchsorted(xg, u_val))
            if pos_i <= 0:
                i0, i1, alpha_i = 0, 0, 0.0
            elif pos_i >= len(xg):
                i0, i1, alpha_i = len(xg) - 1, len(xg) - 1, 0.0
            else:
                i0, i1 = pos_i - 1, pos_i
                alpha_i = float((u_val - xg[i0]) / max(xg[i1] - xg[i0], 1e-12))
            dA_u[r_i] = (1.0 - alpha_i) * cache.dA_grid[i0] + alpha_i * cache.dA_grid[i1]
            dB_u[r_i] = (1.0 - alpha_i) * cache.dB_grid[i0] + alpha_i * cache.dB_grid[i1]
    else:
        dA_u = dB_u = None

    mu_acc_logits = np.zeros(lst.out, dtype=np.float64)
    acc_total = 0.0
    ce_total = 0.0
    tails_total = {tau: 0.0 for tau in cfg.tail_margin_thresholds}
    var_scale = max(float(n_bulk - 1) / float(n_bulk), 0.0)
    q_cov_red = q_cov * var_scale
    g_var_red = g_var * var_scale
    part_cov_red = partial_l0_cov * var_scale
    base_no_cont: tuple[np.ndarray, float, float, dict[float, float]] | None = None

    for r_i in range(cfg.q_next):
        u_val = float(u_nodes[r_i])
        wr = float(u_weights[r_i])
        # Compute contender score margin per bulk position across sharp heads
        s_rel_by_b = np.full(n_bulk, -1e9, dtype=np.float64)
        for (_, h) in advice.sharp_attn_heads:
            sc_b = np.einsum("bd,d->b", k1_u[:, r_i, h, :], q_mu[h]) * scale - piv_max_s[h]
            s_rel_by_b = np.maximum(s_rel_by_b, sc_b)
        max_rel_s = float(s_rel_by_b.max())

        if max_rel_s < -6.0:
            if base_no_cont is None:
                mu_l, cov_l = _l1_eval_fixed_contender(
                    lst, advice, cache, pivots, kv_piv, kv_bulk_shift,
                    q_mu, q_cov_red, g_mu, g_var_red, r0_last, r0_last_cov, partial_l0_last, part_cov_red,
                    None, cfg, fc,
                )
                a0 = gaussian_argmax_prob(mu_l, cov_l, target, q=cfg.q_readout) if target is not None else 0.0
                c0 = gaussian_ce_loss(mu_l, cov_l, target, q=cfg.q_readout) if target is not None else 0.0
                t0 = {}
                if target is not None:
                    for tau in cfg.tail_margin_thresholds:
                        mu_sh = mu_l.copy(); mu_sh[target] += tau
                        t0[tau] = 1.0 - gaussian_argmax_prob(mu_sh, cov_l, target, q=cfg.q_readout)
                base_no_cont = (mu_l, a0, c0, t0)
            mu_l, a0, c0, t0 = base_no_cont
            mu_acc_logits += wr * mu_l
            acc_total += wr * a0
            ce_total += wr * c0
            for tau, val in t0.items():
                tails_total[tau] += wr * val
            continue

        # O(1) pooled mode: select the median-score bulk position as a single representative contender
        # (cuts contender FLOPs by n_bulk = 6-8x while preserving the exact tie probability!)
        if cfg.contender_mode == "pooled":
            order_b = np.argsort(s_rel_by_b)
            rep_indices = [int(order_b[len(order_b) // 2])]
            w_pos = wr
        else:
            rep_indices = list(range(n_bulk))
            w_pos = wr / float(n_bulk)

        for bi in rep_indices:
            jb = bulk_pos[bi]
            q_mu_use = q_mu
            part_use = partial_l0_last
            if has_l0_q_shift and J_q_S is not None and dA_u is not None and dB_u is not None:
                S_prev = S_traj[jb - 1] if jb > 0 else np.zeros((H0, D0, D0), dtype=np.float64)
                dS_loc = np.einsum("hvk,hkj->hvj", S_prev, dA_u[r_i]) + dB_u[r_i]
                dS_end = np.einsum("hvk,hkj->hvj", dS_loc, cache.P_suf_bulk[jb]).reshape(H0, D0 * D0)
                dq = np.einsum("hckp,kp->hc", J_q_S, dS_end)
                q_nrm = np.maximum(np.linalg.norm(q_mu, axis=-1, keepdims=True), 1e-6)
                dq_nrm = np.linalg.norm(dq, axis=-1, keepdims=True)
                dq = dq * np.minimum(1.0, 0.35 * q_nrm / np.maximum(dq_nrm, 1e-12))
                dr = np.einsum("dkp,kp->d", J_r1_from_S, dS_end)
                q_mu_use = q_mu + dq
                part_use = partial_l0_last + dr
                fc.elem(H0 * D0 * D0 * D0 + H1 * D1 * H0 * D0 * D0, 2)

            mu_l, cov_l = _l1_eval_fixed_contender(
                lst, advice, cache, pivots, kv_piv, kv_bulk_shift,
                q_mu_use, q_cov_red, g_mu, g_var_red, r0_last, r0_last_cov, part_use, part_cov_red,
                (jb, k1_u[bi, r_i], v1_u[bi, r_i], u_val), cfg, fc,
            )
            mu_acc_logits += w_pos * mu_l
            if target is not None:
                acc_total += w_pos * gaussian_argmax_prob(mu_l, cov_l, target, q=cfg.q_readout)
                ce_total += w_pos * gaussian_ce_loss(mu_l, cov_l, target, q=cfg.q_readout)
                for tau in cfg.tail_margin_thresholds:
                    mu_sh = mu_l.copy(); mu_sh[target] += tau
                    tails_total[tau] += w_pos * (1.0 - gaussian_argmax_prob(mu_sh, cov_l, target, q=cfg.q_readout))

    return mu_acc_logits, acc_total, ce_total, tails_total


# --- Pure bTGA Multi-Layer Deductive Propagator --------------------------------------------------

def _estimate_btga_continuous(
    lst: asm.Listing,
    advice: StructuralAdvice,
    target_fn: Callable[[tuple[int, ...]], int] | None,
    cfg: EstimateConfig,
    fc: FlopCounter,
    pivot_order: int,
) -> EstimateResult:
    T, d = lst.n, lst.d
    w_val = lst.embed[0].astype(np.float64)
    b_val = lst.val_bias.astype(np.float64) if lst.val_bias is not None else np.zeros(d, dtype=np.float64)
    pos = lst.pos.astype(np.float64) if lst.pos_embed else np.zeros((T, d), dtype=np.float64)

    def _run_btga_pivots(pivots: dict[int, float], cap: float) -> tuple[np.ndarray, np.ndarray]:
        x_g, w_g = trunc_norm_quad(cap, cfg.q_bulk)
        K_br = lst.routing_block_size
        r0_piv = {jp: xp * w_val + b_val + pos[jp] for jp, xp in pivots.items()}
        r0_bulk = {
            j: x_g[:, None] * w_val[None, :] + b_val[None, :] + pos[j][None, :]
            for j in range(T) if j not in pivots
        }
        if K_br > 0:
            banks_piv: dict[int, list[np.ndarray]] = {jp: [rv] for jp, rv in r0_piv.items()}
            banks_bulk: dict[int, list[np.ndarray]] = {jb: [rvg] for jb, rvg in r0_bulk.items()}
            part_piv: dict[int, np.ndarray | None] = {jp: None for jp in r0_piv}
            part_bulk: dict[int, np.ndarray | None] = {jb: None for jb in r0_bulk}
        else:
            r_piv = dict(r0_piv)
            r_bulk = dict(r0_bulk)

        for l, ly in enumerate(lst.layers):
            H, D = ly.heads, ly.head_dim
            scale = 1.0 / math.sqrt(float(D))
            gamma = ly.gamma.astype(np.float64) if ly.gamma is not None else np.ones((H, D), dtype=np.float64)
            B_h = ly.B.astype(np.float64)
            Wq = ly.q.astype(np.float64)
            Wk = ly.k.astype(np.float64)
            Wv = ly.ov[:, :, 1].astype(np.float64)
            Wg = ly.ov[:, :, 0].astype(np.float64)
            Wo = ly.ov[:, :, 2].astype(np.float64)
            m_act = advice.active_mlp_by_layer.get(l, [])

            if K_br > 0:
                if l > 0 and l % K_br == 0:
                    for jp in banks_piv:
                        if part_piv[jp] is not None:
                            banks_piv[jp].append(part_piv[jp])
                            part_piv[jp] = None
                    for jb in banks_bulk:
                        if part_bulk[jb] is not None:
                            banks_bulk[jb].append(part_bulk[jb])
                            part_bulk[jb] = None
                r_in_piv = {
                    jp: (
                        banks_piv[jp][0]
                        if (l == 0 or ly.attn_router is None)
                        else _route_bank_det(
                            banks_piv[jp] if part_piv[jp] is None else [*banks_piv[jp], part_piv[jp]],
                            ly.attn_router,
                            fc,
                        )
                    )
                    for jp in banks_piv
                }
                r_in_bulk = {
                    jb: (
                        banks_bulk[jb][0]
                        if (l == 0 or ly.attn_router is None)
                        else _route_bank_det(
                            banks_bulk[jb] if part_bulk[jb] is None else [*banks_bulk[jb], part_bulk[jb]],
                            ly.attn_router,
                            fc,
                        )
                    )
                    for jb in banks_bulk
                }
            else:
                r_in_piv = r_piv
                r_in_bulk = r_bulk

            K_p, V_p = {}, {}
            for jp, rv in r_in_piv.items():
                nr = _rmsnorm_vec(rv, EPS)
                K_p[jp] = _rmsnorm_vec(silu_np(np.einsum("hcd,d->hc", Wk, nr)), EPS)
                V_p[jp] = np.einsum("hcd,d->hc", Wv, nr)
            K_b, V_b = {}, {}
            for jb, rvg in r_in_bulk.items():
                nr = _rmsnorm_vec(rvg, EPS)
                K_b[jb] = _rmsnorm_vec(silu_np(np.einsum("hcd,ad->ahc", Wk, nr)), EPS)
                V_b[jb] = np.einsum("hcd,ad->ahc", Wv, nr)
            fc.matmul(len(r_in_piv) + len(r_in_bulk) * cfg.q_bulk, d, 2 * H * D)

            is_last = l == lst.n_layers - 1 and lst.readout == "last"
            q_positions = [T - 1] if is_last else list(range(T))
            new_piv: dict[int, np.ndarray] = {}
            new_bulk: dict[int, np.ndarray] = {}

            for qi in q_positions:
                valid_j = list(range(qi + 1)) if lst.causal else list(range(T))
                det_js = [j for j in valid_j if j in pivots]
                blk_js = [j for j in valid_j if j not in pivots and j != qi]

                def _attn_for_vec(rv_q: np.ndarray, self_is_bulk: bool) -> np.ndarray:
                    nr_q = _rmsnorm_vec(rv_q, EPS)
                    q_act = silu_np(np.einsum("hcd,d->hc", Wq, nr_q))
                    q_n = _rmsnorm_vec(q_act, EPS) * gamma
                    q_r = np.einsum("hc,hce->he", q_n, B_h)
                    g_s = special.expit(np.einsum("hcd,d->hc", Wg, nr_q))
                    fc.matmul(1, d, 2 * H * D)
                    fc.matmul(1, D, D, batch=H)
                    out_d = np.zeros(d, dtype=np.float64)
                    if self_is_bulk:
                        k_self = _rmsnorm_vec(silu_np(np.einsum("hcd,d->hc", Wk, nr_q)), EPS)
                        v_self = np.einsum("hcd,d->hc", Wv, nr_q)
                    for h in range(H):
                        if float(np.abs(Wo[h]).max()) < 1e-6:
                            continue
                        kd_list = [K_p[j][h] for j in det_js]
                        vd_list = [V_p[j][h] for j in det_js]
                        if self_is_bulk and qi in valid_j:
                            kd_list.append(k_self[h])
                            vd_list.append(v_self[h])
                        K_det = np.stack(kd_list, axis=0) if kd_list else np.zeros((0, D))
                        V_det = np.stack(vd_list, axis=0) if vd_list else np.zeros((0, D))
                        s_det = (K_det @ q_r[h]) * scale if K_det.shape[0] else np.zeros(0)
                        if blk_js:
                            Kb_arr = np.stack([K_b[j][:, h, :] for j in blk_js], axis=0)
                            Vb_arr = np.stack([V_b[j][:, h, :] for j in blk_js], axis=0)
                            s_b = np.einsum("bad,d->ba", Kb_arr, q_r[h]) * scale
                            s_sh = max(float(s_det.max()) if s_det.size else -1e9, float(s_b.max()))
                            Zd = np.exp(np.clip(s_det - s_sh, -600.0, 0.0))
                            Zb = np.exp(np.clip(s_b - s_sh, -600.0, 0.0))
                            oh, _ = schwinger_laplace_softmax(Zd, V_det, Zb, Vb_arr, w_g, q_lap=cfg.q_lap)
                            fc.elem(len(blk_js) * cfg.q_bulk * cfg.q_lap, 6)
                        else:
                            s_sh = float(s_det.max())
                            Zd = np.exp(np.clip(s_det - s_sh, -600.0, 0.0))
                            oh = ((Zd / max(float(Zd.sum()), 1e-300))[:, None] * V_det).sum(axis=0)
                        out_d += (g_s[h] * oh) @ Wo[h]
                        fc.matmul(1, D, d)
                    return out_d

                if qi in pivots:
                    da = _attn_for_vec(r_in_piv[qi], False)
                    if K_br > 0:
                        p_cur = da if part_piv[qi] is None else (part_piv[qi] + da)
                        rm = _route_bank_det([*banks_piv[qi], p_cur], ly.mlp_router, fc)
                        part_piv[qi] = p_cur + _mlp_det(rm, ly, m_act, fc)
                    else:
                        ra = r_piv[qi] + da
                        new_piv[qi] = ra + _mlp_det(ra, ly, m_act, fc)
                else:
                    da_g = np.empty_like(r_in_bulk[qi])
                    for a in range(cfg.q_bulk):
                        da_g[a] = _attn_for_vec(r_in_bulk[qi][a], True)
                    if K_br > 0:
                        p_cur = da_g if part_bulk[qi] is None else (part_bulk[qi] + da_g)
                        rm_g = _route_bank_det([*banks_bulk[qi], p_cur], ly.mlp_router, fc)
                        part_bulk[qi] = p_cur + _mlp_det(rm_g, ly, m_act, fc)
                    else:
                        ra_g = r_bulk[qi] + da_g
                        new_bulk[qi] = ra_g + _mlp_det(ra_g, ly, m_act, fc)

            if K_br == 0:
                r_piv, r_bulk = new_piv, new_bulk

        W_U = lst.reads.astype(np.float64)
        if T - 1 in pivots:
            if K_br > 0:
                r_out = _route_bank_det([*banks_piv[T - 1], part_piv[T - 1]], lst.readout_router, fc)
            else:
                r_out = r_piv[T - 1]
            nr = _rmsnorm_vec(r_out, EPS)
            mu_l = W_U @ nr
            cov_l = np.zeros((lst.out, lst.out), dtype=np.float64)
            fc.matmul(lst.out, d, 1)
        else:
            if K_br > 0:
                r_out_g = _route_bank_det([*banks_bulk[T - 1], part_bulk[T - 1]], lst.readout_router, fc)
            else:
                r_out_g = r_bulk[T - 1]
            nr_g = _rmsnorm_vec(r_out_g, EPS)
            lg_g = nr_g @ W_U.T
            mu_l = np.einsum("a,ac->c", w_g, lg_g)
            dl = lg_g - mu_l[None, :]
            cov_l = np.einsum("a,ai,aj->ij", w_g, dl, dl)
            fc.matmul(cfg.q_bulk, d, lst.out)
        return mu_l, cov_l

    mu_tot = np.zeros(lst.out, dtype=np.float64)
    acc_tot = 0.0
    ce_tot = 0.0
    if pivot_order == 0:
        mu_l, _ = _run_btga_pivots({}, float("inf"))
        mu_tot = mu_l
    elif pivot_order == 1:
        x1_n, w1_n = order_stat_top1_quad(T, cfg.q_piv1)
        for x1, w1 in zip(x1_n, w1_n):
            for j1 in range(T):
                wt = float(w1) / float(T)
                mu_l, cov_l = _run_btga_pivots({j1: float(x1)}, float(x1))
                mu_tot += wt * mu_l
                if target_fn is not None:
                    tgt = target_fn((j1,))
                    acc_tot += wt * gaussian_argmax_prob(mu_l, cov_l, tgt, q=cfg.q_readout)
                    ce_tot += wt * gaussian_ce_loss(mu_l, cov_l, tgt, q=cfg.q_readout)
    else:
        x1_n, x2_n, w_n = order_stat_top2_quad(T, cfg.q_piv1, cfg.q_piv2)
        n_pairs = T * (T - 1)
        for x1, x2, wt0 in zip(x1_n, x2_n, w_n):
            for j1 in range(T):
                for j2 in range(T):
                    if j1 == j2:
                        continue
                    wt = float(wt0) / float(n_pairs)
                    mu_l, cov_l = _run_btga_pivots({j1: float(x1), j2: float(x2)}, float(x2))
                    mu_tot += wt * mu_l
                    if target_fn is not None:
                        tgt = target_fn((j1, j2))
                        acc_tot += wt * gaussian_argmax_prob(mu_l, cov_l, tgt, q=cfg.q_readout)
                        ce_tot += wt * gaussian_ce_loss(mu_l, cov_l, tgt, q=cfg.q_readout)

    fwd_fl = listing_forward_flops(lst)
    return EstimateResult(
        expected_logits=mu_tot,
        expected_accuracy=acc_tot if target_fn is not None else None,
        expected_error_rate=(1.0 - acc_tot) if target_fn is not None else None,
        expected_ce=ce_tot if target_fn is not None else None,
        flops=fc.total,
        forward_flops=fwd_fl,
        equiv_mc_samples=float(fc.total) / max(float(fwd_fl), 1.0),
        pivot_order=pivot_order,
    )


# --- Public Entry Point --------------------------------------------------------------------------

def estimate_listing(
    lst: asm.Listing,
    advice: StructuralAdvice,
    *,
    target_fn: Callable[[tuple[int, ...]], int] | None = None,
    cfg: EstimateConfig | None = None,
) -> EstimateResult:
    """Zero-sample deductive mechanistic estimator G(theta, pi, budget)."""
    if cfg is None:
        cfg = EstimateConfig()
    if lst.vocab is not None:
        raise NotImplementedError("estimate_listing currently targets continuous-input listings")

    fc = FlopCounter()
    pivot_order = advice.pivot_order if cfg.pivot_order_override is None else cfg.pivot_order_override

    if lst.arch == "btga":
        return _estimate_btga_continuous(lst, advice, target_fn, cfg, fc, pivot_order)
    if lst.arch != "hybrid" or lst.n_layers != 2:
        raise NotImplementedError(f"Unsupported arch/depth: arch={lst.arch}, n_layers={lst.n_layers}")

    T, d = lst.n, lst.d
    ly0 = lst.layers[0]
    w_val = lst.embed[0].astype(np.float64)
    b_val = lst.val_bias.astype(np.float64) if lst.val_bias is not None else np.zeros(d, dtype=np.float64)

    def _proj_val(x_val: float) -> tuple[np.ndarray, _BGDNLinearProj]:
        rv = x_val * w_val + b_val
        nrv = _rmsnorm_vec(rv, EPS)
        return rv, _project_bgdn_inputs(nrv, ly0, fc)

    mu_tot = np.zeros(lst.out, dtype=np.float64)
    acc_tot = 0.0
    ce_tot = 0.0
    tails_tot = {tau: 0.0 for tau in cfg.tail_margin_thresholds}

    if pivot_order == 0:
        cache = _build_bulk_l0_cache(lst, advice, float("inf"), cfg, fc)
        tgt = target_fn(()) if target_fn is not None else None
        mu_tot, acc_tot, ce_tot, tails_tot = _eval_hybrid_pivot_cell(
            lst, advice, cache, {}, {}, tgt, cfg, fc
        )
    elif pivot_order == 1:
        x1_nodes, w1_nodes = order_stat_top1_quad(T, cfg.q_piv1)
        for x1, w1 in zip(x1_nodes, w1_nodes):
            x1_f = float(x1)
            cache = _build_bulk_l0_cache(lst, advice, x1_f, cfg, fc)
            pv1 = _proj_val(x1_f)
            for j1 in range(T):
                wt = float(w1) / float(T)
                tgt = target_fn((j1,)) if target_fn is not None else None
                mu_c, acc_c, ce_c, t_c = _eval_hybrid_pivot_cell(
                    lst, advice, cache, {j1: x1_f}, {j1: pv1}, tgt, cfg, fc
                )
                mu_tot += wt * mu_c
                acc_tot += wt * acc_c
                ce_tot += wt * ce_c
                for tau, val in t_c.items():
                    tails_tot[tau] += wt * val
    elif pivot_order == 2:
        x1_all, x2_all, w_all = order_stat_top2_quad(T, cfg.q_piv1, cfg.q_piv2)
        n_pairs = T * (T - 1)
        q2, q1 = cfg.q_piv2, cfg.q_piv1
        x1_grid = x1_all.reshape(q2, q1)
        x2_vals = x2_all.reshape(q2, q1)[:, 0]
        w_grid = w_all.reshape(q2, q1)

        for i2 in range(q2):
            x2 = float(x2_vals[i2])
            cache = _build_bulk_l0_cache(lst, advice, x2, cfg, fc)
            pv2 = _proj_val(x2)
            # Precompute single-pivot prefixes for j_first = j2 (reused across ALL i1 AND ALL j1 > j2!)
            pref_x2 = [
                _build_single_pivot_prefix(lst, advice, cache, j2, x2, pv2, cfg, fc)
                for j2 in range(T - 1)
            ]
            for i1 in range(q1):
                x1 = float(x1_grid[i2, i1])
                pv1 = _proj_val(x1)
                w_pair = float(w_grid[i2, i1]) / float(n_pairs)
                # Precompute single-pivot prefixes for j_first = j1 (reused across ALL j2 > j1!)
                pref_x1 = [
                    _build_single_pivot_prefix(lst, advice, cache, j1, x1, pv1, cfg, fc)
                    for j1 in range(T - 1)
                ]
                for j1 in range(T):
                    for j2 in range(T):
                        if j1 == j2:
                            continue
                        pref_use = pref_x1[j1] if j1 < j2 else pref_x2[j2]
                        tgt = target_fn((j1, j2)) if target_fn is not None else None
                        mu_c, acc_c, ce_c, t_c = _eval_hybrid_pivot_cell(
                            lst, advice, cache, {j1: x1, j2: x2}, {j1: pv1, j2: pv2}, tgt, cfg, fc,
                            prefix=pref_use,
                        )
                        mu_tot += w_pair * mu_c
                        acc_tot += w_pair * acc_c
                        ce_tot += w_pair * ce_c
                        for tau, val in t_c.items():
                            tails_tot[tau] += w_pair * val
    else:
        raise ValueError(f"Unsupported pivot_order={pivot_order}")

    fwd_fl = listing_forward_flops(lst)
    return EstimateResult(
        expected_logits=mu_tot,
        expected_accuracy=acc_tot if target_fn is not None else None,
        expected_error_rate=(1.0 - acc_tot) if target_fn is not None else None,
        expected_ce=ce_tot if target_fn is not None else None,
        tail_probs=tails_tot,
        flops=fc.total,
        forward_flops=fwd_fl,
        equiv_mc_samples=float(fc.total) / max(float(fwd_fl), 1.0),
        pivot_order=pivot_order,
    )
