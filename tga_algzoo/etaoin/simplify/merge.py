"""Stage 3c twin-head merging and Stage 3d functional unit-pair merging."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from ...analysis.inspect import excess_kurtosis, random_orthogonal
from ...analysis.relp import HALF_RULE_BETA, relp_attribution
from ...models.gdn_ops import (
    causal_mask,
    fla_gdn_recurrence,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_wy_precompute,
    gdn_wy_query,
    l2norm,
    should_use_fla_gdn,
)
from ...runtime import resolve_eval_device_dtype
from .. import asm, frame
from ..asm import (
    EPS,
    Layer,
    Listing,
    PreparedListing,
    Run,
    _causal_depthwise_conv,
    _is_eye_row,
    _site_order,
    interpret,
    prepare_listing,
)
from ..interp import PreparedLayer, _route_bank, br_state_with_delta

from .drop import _apply_head_kqb, _apply_layer_kqb, _cleanup_dead_kq_head
from .eval import _FastEval, _accept, _get_run, _np32, _np64, _ok, _to_like
from .gauge import (
    _cleanup_dead_kq,
    _constant_anchor_slot,
    _constant_anchor_slot_from_resid,
    _diagonalize_B_head,
    _eye_row,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
)
from .eval import _BoundOk, _init_resid_0, _route_br_sublayer, _silu_f32, _step_skipped_layer_resid
from .gauge import _basis_is_unprivileged, _finalize_stage_gauge, _prune_bgdn_ov_layer, _prune_k_head, _prune_q_head

def _rank1_merge_err(
    a_new: np.ndarray, w_new: np.ndarray,
    a1: np.ndarray, w1: np.ndarray,
    a2: np.ndarray, w2: np.ndarray,
) -> float:
    """Exact Frobenius relative error `||a_new w_new^T - (a1 w1^T + a2 w2^T)||_F / ||a1 w1^T + a2 w2^T||_F`
    in `O(N + d)` without materializing `[N, d]` matrices."""
    s11, s22, s12 = float(np.dot(a1, a1)), float(np.dot(a2, a2)), float(np.dot(a1, a2))
    t11, t22, t12 = float(np.dot(w1, w1)), float(np.dot(w2, w2)), float(np.dot(w1, w2))
    snn, tnn = float(np.dot(a_new, a_new)), float(np.dot(w_new, w_new))
    sn1, sn2 = float(np.dot(a_new, a1)), float(np.dot(a_new, a2))
    tn1, tn2 = float(np.dot(w_new, w1)), float(np.dot(w_new, w2))
    target_sq = max(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    if target_sq <= 1e-24:
        return 0.0
    diff_sq = max(0.0, snn * tnn + target_sq - 2.0 * (sn1 * tn1 + sn2 * tn2))
    return math.sqrt(diff_sq / target_sq)


def _best_bilinear_merge_vectors(
    g1: np.ndarray, o1: np.ndarray, v1: np.ndarray, w1: np.ndarray,
    g2: np.ndarray, o2: np.ndarray, v2: np.ndarray, w2: np.ndarray,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    """Evaluate both exact rank-1 factorizations (shared read vs. shared write) for two bilinear
    units in activation space; return `(rel_err, mode, new_v, new_w)` for the tighter fit."""
    gg = float(np.dot(g1, g1))
    g2_sq = float(np.dot(g2, g2))
    if gg <= 1e-20 or g2_sq <= 1e-20:
        return None
    alpha = float(np.dot(g2, g1) / gg)
    if alpha <= 0.0:
        return None
    g_res = math.sqrt(max(0.0, g2_sq - alpha * alpha * gg) / g2_sq)
    if g_res > 0.30:
        return None

    a1, a2 = g1 * o1, g2 * o2
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None

    o1_sq = float(np.dot(o1, o1))
    if o1_sq > 1e-20:
        beta_v = float(np.dot(o2, o1) / o1_sq)
        w_new = w1 + (alpha * beta_v) * w2
        err_a = _rank1_merge_err(g1 * o1, w_new, a1, w1, a2, w2)
        best = (err_a, "w", v1, w_new)

    w1_sq = float(np.dot(w1, w1))
    if w1_sq > 1e-20:
        beta_w = float(np.dot(w2, w1) / w1_sq)
        v_new = v1 + (alpha * beta_w) * v2
        o_new = o1 + (alpha * beta_w) * o2
        err_b = _rank1_merge_err(g1 * o_new, w1, a1, w1, a2, w2)
        if best is None or err_b < best[0]:
            best = (err_b, "v", v_new, w1)

    return best


def _best_bilinear_pair_merge(
    g_acts: np.ndarray, v_acts: np.ndarray, vs: np.ndarray, ws: np.ndarray, i: int, j: int,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    return _best_bilinear_merge_vectors(
        g_acts[:, i], v_acts[:, i], vs[i], ws[i],
        g_acts[:, j], v_acts[:, j], vs[j], ws[j],
    )


def _gram_prefilter_gate(
    g_acts: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(iu_pass, ju_pass, alpha_pass)` for pairs with `alpha > 0` and `g_res <= 0.30`.
    Runs `G.T @ G` in FP32 on GPU/MPS to avoid copying large `[N, M]` matrices or stalling on FP64."""
    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        G_t = g_acts.detach().to(torch.float32)
        GG = G_t.T @ G_t
        k = GG.shape[0]
        g_sq = GG.diagonal()
        tri = torch.triu_indices(k, k, offset=1, device=dev)
        iu, ju = tri[0], tri[1]
        g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
        keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
        if not bool(keep.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_k, ju_k = iu[keep], ju[keep]
        alpha_k = g12[keep] / g1_sq[keep]
        res_sq = (g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]).clamp_min(0.0) / g2_sq[keep]
        pass_m = res_sq <= 0.0905
        if not bool(pass_m.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_p, ju_p, a_p, r_p = iu_k[pass_m], ju_k[pass_m], alpha_k[pass_m], res_sq[pass_m]
        if iu_p.numel() > 4096:
            top = torch.topk(r_p, 4096, largest=False).indices
            iu_p, ju_p, a_p = iu_p[top], ju_p[top], a_p[top]
        return (
            iu_p.cpu().numpy(),
            ju_p.cpu().numpy(),
            a_p.cpu().to(torch.float64).numpy(),
        )

    G = _np64(g_acts) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts, dtype=np.float64)
    k = G.shape[1]
    GG = G.T @ G
    g_sq = np.diag(GG)
    if not (g_sq > 1e-20).any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu, ju = np.triu_indices(k, k=1)
    g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
    keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
    if not keep.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu_k, ju_k = iu[keep], ju[keep]
    alpha_k = g12[keep] / g1_sq[keep]
    res_sq = np.maximum(0.0, g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]) / g2_sq[keep]
    pass_idx = np.flatnonzero(res_sq <= 0.09)
    if len(pass_idx) > 4096:
        top = np.argpartition(res_sq[pass_idx], 4096)[:4096]
        pass_idx = pass_idx[top]
    return iu_k[pass_idx], ju_k[pass_idx], alpha_k[pass_idx]


def _find_bilinear_pair_merges(
    g_acts: torch.Tensor | np.ndarray,
    v_acts: torch.Tensor | np.ndarray,
    vs: np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable bilinear unit pairs `(c1, c2)`.

    Scores all prefiltered pairs simultaneously via 6 small GEMMs (`G^T G`, `V^T V`, `A^T A`,
    `W W^T`, `(G^2)^T (V^2)`, `G^T (A*V)`) on GPU (FP32) or CPU (FP64) with zero `[N, m]`
    host transfers and zero per-pair dot-product loops.
    """
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    cmap = np.empty(k, dtype=np.int64)
    cmap[needed] = np.arange(len(needed), dtype=np.int64)
    ci_np = cmap[iu_p]
    cj_np = cmap[ju_p]

    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=dev)
        ci_t = torch.as_tensor(ci_np, dtype=torch.long, device=dev)
        cj_t = torch.as_tensor(cj_np, dtype=torch.long, device=dev)
        G_s = g_acts.detach().index_select(1, idx_t).float()
        V_s = (
            v_acts.detach().index_select(1, idx_t).float()
            if isinstance(v_acts, torch.Tensor)
            else torch.as_tensor(np.ascontiguousarray(v_acts[:, needed]), dtype=torch.float32, device=dev)
        )
        A_s = G_s * V_s
        W_s = torch.as_tensor(np.ascontiguousarray(ws[needed]), dtype=torch.float32, device=dev)
        n_pairs = len(ci_np)
        n_need = len(needed)
        if n_need >= 64 and n_pairs < (n_need * n_need) // 8:
            # Sparse pair regime (e.g. M=2752 MLP with <=4096 surviving pairs): compute only the
            # needed pair dots in 512-pair chunks instead of 6 dense [n_need, n_need] GEMMs!
            g_sq_all = (G_s * G_s).sum(dim=0)
            v_sq_all = (V_s * V_s).sum(dim=0)
            a_sq_all = (A_s * A_s).sum(dim=0)
            w_sq_all = (W_s * W_s).sum(dim=1)
            g1_sq = g_sq_all[ci_t]
            g2_sq = g_sq_all[cj_t]
            o1_sq = v_sq_all[ci_t]
            s11 = a_sq_all[ci_t]
            s22 = a_sq_all[cj_t]
            t11 = w_sq_all[ci_t]
            t22 = w_sq_all[cj_t]
            g12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            o12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            s12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            t12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            b_sq = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            b_a2 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            for s_p in range(0, n_pairs, 512):
                e_p = min(n_pairs, s_p + 512)
                ci_c = ci_t[s_p:e_p]
                cj_c = cj_t[s_p:e_p]
                Gi, Gj = G_s[:, ci_c], G_s[:, cj_c]
                Vi, Vj = V_s[:, ci_c], V_s[:, cj_c]
                Ai, Aj = A_s[:, ci_c], A_s[:, cj_c]
                g12[s_p:e_p] = (Gi * Gj).sum(dim=0)
                o12[s_p:e_p] = (Vi * Vj).sum(dim=0)
                s12[s_p:e_p] = (Ai * Aj).sum(dim=0)
                t12[s_p:e_p] = (W_s[ci_c] * W_s[cj_c]).sum(dim=1)
                b_sq[s_p:e_p] = ((Gi * Gi) * (Vj * Vj)).sum(dim=0)
                b_a2[s_p:e_p] = (Gi * (Aj * Vj)).sum(dim=0)
        else:
            GG = G_s.T @ G_s
            VV = V_s.T @ V_s
            AA = A_s.T @ A_s
            WW = W_s @ W_s.T
            G2V2 = (G_s * G_s).T @ (V_s * V_s)
            G_AV = G_s.T @ (A_s * V_s)

            g1_sq, g2_sq, g12 = GG[ci_t, ci_t], GG[cj_t, cj_t], GG[ci_t, cj_t]
            s11, s22, s12 = AA[ci_t, ci_t], AA[cj_t, cj_t], AA[ci_t, cj_t]
            t11, t22, t12 = WW[ci_t, ci_t], WW[cj_t, cj_t], WW[ci_t, cj_t]
            o1_sq, o12 = VV[ci_t, ci_t], VV[cj_t, ci_t]
            b_sq, b_a2 = G2V2[ci_t, cj_t], G_AV[ci_t, cj_t]

        alpha = g12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905)

        target_sq = (s11 * t11 + s22 * t22 + 2.0 * s12 * t12).clamp_min(0.0)

        ok_a = g_ok & (o1_sq > 1e-20)
        c_a = alpha * (o12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22).clamp_min(0.0)
        inf_t = torch.full_like(diff_a, float("inf"))
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            inf_t,
        )

        ok_b = g_ok & (t11 > 1e-20)
        c_b = alpha * (t12 / t11.clamp_min(1e-30))
        diff_b = (c_b * c_b * b_sq * t11 + s22 * t22 - 2.0 * c_b * b_a2 * t12).clamp_min(0.0)
        err_b = torch.where(
            ok_b,
            torch.where(target_sq > 1e-24, (diff_b / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_b)),
            inf_t,
        )

        use_b = err_b < err_a
        best_err = torch.where(use_b, err_b, err_a)
        surv = (best_err < max_err).nonzero(as_tuple=False).squeeze(-1)
        if surv.numel() == 0:
            return []
        s_idx = surv.cpu().tolist()
        s_err = best_err.index_select(0, surv).cpu().to(torch.float64).tolist()
        s_is_b = use_b.index_select(0, surv).cpu().tolist()
        s_coef = torch.where(use_b, c_b, c_a).index_select(0, surv).cpu().to(torch.float64).tolist()

        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for p_k, err_v, is_b_v, coef_v in zip(s_idx, s_err, s_is_b, s_coef):
            i, j = int(iu_p[p_k]), int(ju_p[p_k])
            if is_b_v:
                cands.append((err_v, act_ids[i], act_ids[j], vs[i] + coef_v * vs[j], ws[i]))
            else:
                cands.append((err_v, act_ids[i], act_ids[j], vs[i], ws[i] + coef_v * ws[j]))
        cands.sort(key=lambda t: t[0])
        return cands

    G_sub = _np64(g_acts[:, needed]) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    V_sub = _np64(v_acts[:, needed]) if isinstance(v_acts, torch.Tensor) else np.ascontiguousarray(v_acts[:, needed], dtype=np.float64)
    A_sub = G_sub * V_sub
    W_sub = np.ascontiguousarray(ws[needed], dtype=np.float64)

    GG = G_sub.T @ G_sub
    VV = V_sub.T @ V_sub
    AA = A_sub.T @ A_sub
    WW = W_sub @ W_sub.T
    G2V2 = (G_sub * G_sub).T @ (V_sub * V_sub)
    G_AV = G_sub.T @ (A_sub * V_sub)

    g1_sq, g2_sq, g12 = GG[ci_np, ci_np], GG[cj_np, cj_np], GG[ci_np, cj_np]
    alpha = g12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09)

    s11, s22, s12 = AA[ci_np, ci_np], AA[cj_np, cj_np], AA[ci_np, cj_np]
    t11, t22, t12 = WW[ci_np, ci_np], WW[cj_np, cj_np], WW[ci_np, cj_np]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)

    o1_sq, o12 = VV[ci_np, ci_np], VV[cj_np, ci_np]
    ok_a = g_ok & (o1_sq > 1e-20)
    c_a = alpha * (o12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    ok_b = g_ok & (t11 > 1e-20)
    c_b = alpha * (t12 / np.maximum(t11, 1e-300))
    b_sq, b_a2 = G2V2[ci_np, cj_np], G_AV[ci_np, cj_np]
    diff_b = np.maximum(0.0, c_b * c_b * b_sq * t11 + s22 * t22 - 2.0 * c_b * b_a2 * t12)
    err_b = np.where(
        ok_b,
        np.where(target_sq > 1e-24, np.sqrt(diff_b / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    use_b = err_b < err_a
    best_err = np.where(use_b, err_b, err_a)
    surv = np.flatnonzero(best_err < max_err)
    cands = []
    for p_k in surv.tolist():
        i, j = int(iu_p[p_k]), int(ju_p[p_k])
        if bool(use_b[p_k]):
            cands.append((float(best_err[p_k]), act_ids[i], act_ids[j], vs[i] + float(c_b[p_k]) * vs[j], ws[i]))
        else:
            cands.append((float(best_err[p_k]), act_ids[i], act_ids[j], vs[i], ws[i] + float(c_a[p_k]) * ws[j]))
    cands.sort(key=lambda t: t[0])
    return cands


def _find_cross_head_bilinear_merges(
    g1: torch.Tensor,
    o1: torch.Tensor,
    v1: np.ndarray,
    w1: np.ndarray,
    a1: list[int],
    g2: torch.Tensor,
    o2: torch.Tensor,
    v2: np.ndarray,
    w2: np.ndarray,
    a2: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
    """Vectorized rectangular Gram prefilter + scorer for cross-head bilinear OV merges (`h1` vs `h2`).

    Matches the exact algebra of `_best_bilinear_merge_vectors` via 6 rectangular GEMMs
    (`G1^T G2`, `O1^T O2`, `A1^T A2`, `W1 W2^T`, `(G1^2)^T (O2^2)`, `G1^T (A2*O2)`) directly on
    device tensors, replacing the `O(D^2)` Python double loop.
    """
    if not a1 or not a2:
        return []
    if g1.device.type != "cpu":
        dev = g1.device
        G1_f = g1.detach().float()
        G2_f = g2.detach().float()
        G12 = G1_f.T @ G2_f
        g1_sq = (G1_f * G1_f).sum(dim=0)[:, None]
        g2_sq = (G2_f * G2_f).sum(dim=0)[None, :]
        alpha = G12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905)
        if not bool(g_ok.any().item()):
            return []

        O1_f = o1.detach().float()
        O2_f = o2.detach().float()
        A1_f = G1_f * O1_f
        A2_f = G2_f * O2_f
        W1_f = torch.as_tensor(np.ascontiguousarray(w1), dtype=torch.float32, device=dev)
        W2_f = torch.as_tensor(np.ascontiguousarray(w2), dtype=torch.float32, device=dev)

        O12 = O1_f.T @ O2_f
        A12 = A1_f.T @ A2_f
        W12 = W1_f @ W2_f.T
        G2O2 = (G1_f * G1_f).T @ (O2_f * O2_f)
        G1_A2O2 = G1_f.T @ (A2_f * O2_f)

        o1_sq = (O1_f * O1_f).sum(dim=0)[:, None]
        s11 = (A1_f * A1_f).sum(dim=0)[:, None]
        s22 = (A2_f * A2_f).sum(dim=0)[None, :]
        t11 = (W1_f * W1_f).sum(dim=1)[:, None]
        t22 = (W2_f * W2_f).sum(dim=1)[None, :]
        target_sq = (s11 * t11 + s22 * t22 + 2.0 * A12 * W12).clamp_min(0.0)
        inf_t = torch.full_like(G12, float("inf"))

        ok_a = g_ok & (o1_sq > 1e-20)
        c_a = alpha * (O12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * A12 + s22) * t22).clamp_min(0.0)
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            inf_t,
        )

        ok_b = g_ok & (t11 > 1e-20)
        c_b = alpha * (W12 / t11.clamp_min(1e-30))
        diff_b = (c_b * c_b * G2O2 * t11 + s22 * t22 - 2.0 * c_b * G1_A2O2 * W12).clamp_min(0.0)
        err_b = torch.where(
            ok_b,
            torch.where(target_sq > 1e-24, (diff_b / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_b)),
            inf_t,
        )

        use_b = err_b < err_a
        best_err = torch.where(use_b, err_b, err_a)
        surv = (best_err < max_err).nonzero(as_tuple=False)
        if surv.numel() == 0:
            return []
        si = surv[:, 0]
        sj = surv[:, 1]
        s_ij = surv.cpu().tolist()
        s_err = best_err[si, sj].cpu().to(torch.float64).tolist()
        s_is_b = use_b[si, sj].cpu().tolist()
        s_coef = torch.where(use_b, c_b, c_a)[si, sj].cpu().to(torch.float64).tolist()
        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for (i, j), err_v, is_b_v, coef_v in zip(s_ij, s_err, s_is_b, s_coef):
            if is_b_v:
                cands.append((err_v, a1[i], a2[j], v1[i] + coef_v * v2[j], w1[i]))
            else:
                cands.append((err_v, a1[i], a2[j], v1[i], w1[i] + coef_v * w2[j]))
        cands.sort(key=lambda t: t[0])
        return cands

    G1_n = _np64(g1)
    G2_n = _np64(g2)
    G12 = G1_n.T @ G2_n
    g1_sq = np.sum(G1_n * G1_n, axis=0)[:, None]
    g2_sq = np.sum(G2_n * G2_n, axis=0)[None, :]
    alpha = G12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09)
    if not g_ok.any():
        return []

    O1_n = _np64(o1)
    O2_n = _np64(o2)
    A1_n = G1_n * O1_n
    A2_n = G2_n * O2_n
    O12 = O1_n.T @ O2_n
    A12 = A1_n.T @ A2_n
    W12 = w1 @ w2.T
    G2O2 = (G1_n * G1_n).T @ (O2_n * O2_n)
    G1_A2O2 = G1_n.T @ (A2_n * O2_n)

    o1_sq = np.sum(O1_n * O1_n, axis=0)[:, None]
    s11 = np.sum(A1_n * A1_n, axis=0)[:, None]
    s22 = np.sum(A2_n * A2_n, axis=0)[None, :]
    t11 = np.sum(w1 * w1, axis=1)[:, None]
    t22 = np.sum(w2 * w2, axis=1)[None, :]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * A12 * W12)

    ok_a = g_ok & (o1_sq > 1e-20)
    c_a = alpha * (O12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * A12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    ok_b = g_ok & (t11 > 1e-20)
    c_b = alpha * (W12 / np.maximum(t11, 1e-300))
    diff_b = np.maximum(0.0, c_b * c_b * G2O2 * t11 + s22 * t22 - 2.0 * c_b * G1_A2O2 * W12)
    err_b = np.where(
        ok_b,
        np.where(target_sq > 1e-24, np.sqrt(diff_b / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    use_b = err_b < err_a
    best_err = np.where(use_b, err_b, err_a)
    si_n, sj_n = np.nonzero(best_err < max_err)
    cands = []
    for i, j in zip(si_n.tolist(), sj_n.tolist()):
        if bool(use_b[i, j]):
            cands.append((float(best_err[i, j]), a1[i], a2[j], v1[i] + float(c_b[i, j]) * v2[j], w1[i]))
        else:
            cands.append((float(best_err[i, j]), a1[i], a2[j], v1[i], w1[i] + float(c_a[i, j]) * w2[j]))
    cands.sort(key=lambda t: t[0])
    return cands


def _find_shared_write_merges(
    g_acts: torch.Tensor | np.ndarray,
    o_acts: torch.Tensor | np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable OV pairs in shared-write mode only (valid for
    bGDN, where `v` passes through conv+SiLU and cannot be linearly combined in weight space)."""
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    cmap = np.empty(k, dtype=np.int64)
    cmap[needed] = np.arange(len(needed), dtype=np.int64)
    ci_np = cmap[iu_p]
    cj_np = cmap[ju_p]

    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=dev)
        ci_t = torch.as_tensor(ci_np, dtype=torch.long, device=dev)
        cj_t = torch.as_tensor(cj_np, dtype=torch.long, device=dev)
        G_s = g_acts.detach().index_select(1, idx_t).float()
        O_s = (
            o_acts.detach().index_select(1, idx_t).float()
            if isinstance(o_acts, torch.Tensor)
            else torch.as_tensor(np.ascontiguousarray(o_acts[:, needed]), dtype=torch.float32, device=dev)
        )
        A_s = G_s * O_s
        W_s = torch.as_tensor(np.ascontiguousarray(ws[needed]), dtype=torch.float32, device=dev)
        GG = G_s.T @ G_s
        OO = O_s.T @ O_s
        AA = A_s.T @ A_s
        WW = W_s @ W_s.T

        g1_sq, g2_sq, g12 = GG[ci_t, ci_t], GG[cj_t, cj_t], GG[ci_t, cj_t]
        alpha = g12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        o1_sq, o12 = OO[ci_t, ci_t], OO[cj_t, ci_t]
        ok_a = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905) & (o1_sq > 1e-20)

        s11, s22, s12 = AA[ci_t, ci_t], AA[cj_t, cj_t], AA[ci_t, cj_t]
        t11, t22, t12 = WW[ci_t, ci_t], WW[cj_t, cj_t], WW[ci_t, cj_t]
        target_sq = (s11 * t11 + s22 * t22 + 2.0 * s12 * t12).clamp_min(0.0)
        c_a = alpha * (o12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22).clamp_min(0.0)
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            torch.full_like(diff_a, float("inf")),
        )
        surv = (err_a < max_err).nonzero(as_tuple=False).squeeze(-1)
        if surv.numel() == 0:
            return []
        s_idx = surv.cpu().tolist()
        s_err = err_a.index_select(0, surv).cpu().to(torch.float64).tolist()
        s_coef = c_a.index_select(0, surv).cpu().to(torch.float64).tolist()
        cands = [
            (err_v, act_ids[int(iu_p[p_k])], act_ids[int(ju_p[p_k])], ws[int(iu_p[p_k])] + coef_v * ws[int(ju_p[p_k])])
            for p_k, err_v, coef_v in zip(s_idx, s_err, s_coef)
        ]
        cands.sort(key=lambda t: t[0])
        return cands

    G_sub = _np64(g_acts[:, needed]) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    O_sub = _np64(o_acts[:, needed]) if isinstance(o_acts, torch.Tensor) else np.ascontiguousarray(o_acts[:, needed], dtype=np.float64)
    A_sub = G_sub * O_sub
    W_sub = np.ascontiguousarray(ws[needed], dtype=np.float64)
    GG = G_sub.T @ G_sub
    OO = O_sub.T @ O_sub
    AA = A_sub.T @ A_sub
    WW = W_sub @ W_sub.T

    g1_sq, g2_sq, g12 = GG[ci_np, ci_np], GG[cj_np, cj_np], GG[ci_np, cj_np]
    alpha = g12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    o1_sq, o12 = OO[ci_np, ci_np], OO[cj_np, ci_np]
    ok_a = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09) & (o1_sq > 1e-20)
    s11, s22, s12 = AA[ci_np, ci_np], AA[cj_np, cj_np], AA[ci_np, cj_np]
    t11, t22, t12 = WW[ci_np, ci_np], WW[cj_np, cj_np], WW[ci_np, cj_np]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    c_a = alpha * (o12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )
    surv = np.flatnonzero(err_a < max_err)
    cands = [
        (float(err_a[p_k]), act_ids[int(iu_p[p_k])], act_ids[int(ju_p[p_k])], ws[int(iu_p[p_k])] + float(c_a[p_k]) * ws[int(ju_p[p_k])])
        for p_k in surv.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


def _find_linear_pair_merges(
    acts: torch.Tensor | np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.25,
) -> list[tuple[float, int, int, float]]:
    """Vectorized Gram-matrix search for collinear K or Q activation pairs `(i, j)`."""
    k = len(act_ids)
    if k <= 1:
        return []
    if isinstance(acts, torch.Tensor) and acts.device.type != "cpu":
        X_t = acts.detach().to(torch.float32)
        XX = (X_t.T @ X_t).cpu().to(torch.float64).numpy()
    else:
        X = _np64(acts) if isinstance(acts, torch.Tensor) else np.ascontiguousarray(acts, dtype=np.float64)
        XX = X.T @ X
    x_sq = np.diag(XX)
    iu, ju = np.triu_indices(k, k=1)
    x1s, x2s, x12 = x_sq[iu], x_sq[ju], XX[iu, ju]
    valid = (x1s > 1e-20) & (x2s > 1e-20)
    if not valid.any():
        return []
    iu_v, ju_v = iu[valid], ju[valid]
    c_val = x12[valid] / x1s[valid]
    err_sq = np.maximum(0.0, x2s[valid] - c_val * c_val * x1s[valid]) / x2s[valid]
    pass_idx = np.flatnonzero(err_sq < max_err * max_err)
    cands = [
        (math.sqrt(float(err_sq[p])), act_ids[int(iu_v[p])], act_ids[int(ju_v[p])], float(c_val[p]))
        for p in pass_idx.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


def _stage_merge_heads(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    tv_tol: float = 0.06,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A`.
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open`.
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    init_out = out = lst
    has_btga = any(ly.mixer == "btga" for ly in out.layers)
    has_bgdn = any(ly.mixer == "bgdn" for ly in out.layers)
    if not has_btga and not has_bgdn:
        return out
    run = _get_run(ok_fn, out, x)
    L, d = out.n_layers, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts_dev(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = _to_like(ly_c.ov[h, units, 0], nr_a)
        Wv = _to_like(ly_c.ov[h, units, 1], nr_a)
        g_t = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units))
        o_t = torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units))
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_t, o_t, vs, ws

    for l in range(L):
        if (layer_set is not None and l not in layer_set) or out.layers[l].mixer != "btga":
            continue
        H, D = out.layers[l].heads, out.layers[l].head_dim
        site_a = f"L{l} attn"
        run = _get_run(ok_fn, out, x)
        A_l = run.layers[l]["A"]
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item()) if one_slot is not None else 0.0

        alive = [h for h in range(H) if _head_alive(out.layers[l], h)]
        pairs = []
        if len(alive) >= 2:
            ly_cur = out.layers[l]
            pair_hs: list[tuple[int, int]] = []
            tv_tensors: list[torch.Tensor] = []
            for idx, ha in enumerate(alive):
                for hb in alive[idx + 1 :]:
                    pair_hs.append((ha, hb))
                    tv_tensors.append(0.5 * (A_l[:, ha] - A_l[:, hb]).abs().sum(-1).mean())
            tv_vals = torch.stack(tv_tensors).cpu().tolist()
            for (ha, hb), tv in zip(pair_hs, tv_vals):
                if tv < tv_tol:
                    # Target head `h1` = fewer (Q + K) units (prefer keeping uniform/lighter QK head!),
                    # tie-breaking by more OV units.
                    qk_a = int(ly_cur.q[ha].any(axis=-1).sum() + ly_cur.k[ha].any(axis=-1).sum())
                    qk_b = int(ly_cur.q[hb].any(axis=-1).sum() + ly_cur.k[hb].any(axis=-1).sum())
                    ov_a = int(ly_cur.ov[ha, :, 2].any(axis=-1).sum())
                    ov_b = int(ly_cur.ov[hb, :, 2].any(axis=-1).sum())
                    if (qk_b, -ov_b) < (qk_a, -ov_a):
                        pairs.append((float(tv), hb, ha))
                    else:
                        pairs.append((float(tv), ha, hb))
        pairs.sort(key=lambda t: t[0])

        dead_h: set[int] = set()
        for _, h1, h2 in pairs:
            if h1 in dead_h or h2 in dead_h:
                continue
            ly = out.layers[l]
            a1 = [u for u in range(D) if ly.ov[h1, u].any()]
            a2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if not a1 or not a2:
                continue

            # 1. Cross-head overlap folding (A) — vectorized rectangular GPU Gram scorer
            g1_t, o1_t, v1, w1 = _head_ov_acts_dev(out, run, l, h1, a1)
            g2_t, o2_t, v2, w2 = _head_ov_acts_dev(out, run, l, h2, a2)
            ov_pairs = _find_cross_head_bilinear_merges(
                g1_t, o1_t, v1, w1, a1,
                g2_t, o2_t, v2, w2, a2,
                max_err=0.35,
            )
            matched1: set[int] = set()
            matched2: set[int] = set()
            for _, u1, u2, v_new, w_new in ov_pairs:
                if u1 in matched1 or u2 in matched2:
                    continue
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                c_ly.ov[h1, u1, 1] = v_new.astype(np.float32)
                c_ly.ov[h1, u1, 2] = w_new.astype(np.float32)
                c_ly.ov[h2, u2] = 0.0
                if not _head_alive(c_ly, h2):
                    _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    matched1.add(u1)
                    matched2.add(u2)

            if not _head_alive(out.layers[l], h2):
                dead_h.add(h2)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            ly = out.layers[l]
            B_u = [u for u in range(D) if ly.ov[h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if ly.ov[h2, u].any()]
            if B_u and C_u:
                gb_t, ob_t, _, wb = _head_ov_acts_dev(out, run, l, h1, B_u)
                gc_t, oc_t, _, wc = _head_ov_acts_dev(out, run, l, h2, C_u)
                wb_t = torch.as_tensor(np.ascontiguousarray(wb), dtype=torch.float32, device=gb_t.device)
                wc_t = torch.as_tensor(np.ascontiguousarray(wc), dtype=torch.float32, device=gc_t.device)
                YB_t = (gb_t.float() * ob_t.float()) @ wb_t
                YC_t = (gc_t.float() * oc_t.float()) @ wc_t
                yb_sq = float((YB_t * YB_t).sum().item())
                yc_sq = float((YC_t * YC_t).sum().item())
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float((YC_t * YB_t).sum().item() / yb_sq)
                    rel_err = math.sqrt(max(0.0, yc_sq - alpha * alpha * yb_sq) / yc_sq)
                    if rel_err < 0.30 and abs(alpha) > 1e-3:
                        if len(B_u) <= len(C_u):
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for u in B_u:
                                c_ly.ov[h1, u, 2] = (c_ly.ov[h1, u, 2].astype(np.float64) * (1.0 + alpha)).astype(np.float32)
                            for u in C_u:
                                c_ly.ov[h2, u] = 0.0
                            if not _head_alive(c_ly, h2):
                                _zero_head(c_ly, h2)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue
                        else:
                            free_plus_b = [u for u in range(D) if not ly.ov[h1, u].any()] + B_u
                            if len(C_u) <= len(free_plus_b):
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in B_u:
                                    c_ly.ov[h1, u] = 0.0
                                for dst, src in zip(free_plus_b, C_u):
                                    c_ly.ov[h1, dst] = c_ly.ov[h2, src]
                                    c_ly.ov[h1, dst, 2] = (
                                        c_ly.ov[h1, dst, 2].astype(np.float64) * (1.0 + 1.0 / alpha)
                                    ).astype(np.float32)
                                    c_ly.ov[h2, src] = 0.0
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    out = c
                                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                    if not _head_alive(out.layers[l], h2):
                                        dead_h.add(h2)
                                        continue

            # 3. SVD-merge structurally constant-open unprivileged sub-bundles B_open + C_open
            ly = out.layers[l]
            if one_slot is not None and abs(nr_one) >= 0.05:
                b_open = [u for u in range(D) if ly.ov[h1, u].any() and _is_snapped_open_gate(ly.ov[h1, u, 0], one_slot, nr_one)]
                c_open = [u for u in range(D) if ly.ov[h2, u].any() and _is_snapped_open_gate(ly.ov[h2, u, 0], one_slot, nr_one)]
                if c_open and len(b_open) + len(c_open) >= 2:
                    if b_open:
                        gbo_t, obo_t, vbo, wbo = _head_ov_acts_dev(out, run, l, h1, b_open)
                    else:
                        gbo_t = obo_t = None
                        vbo = np.zeros((0, d))
                        wbo = np.zeros((0, d))
                    gco_t, oco_t, vco, wco = _head_ov_acts_dev(out, run, l, h2, c_open)
                    o_comb = torch.cat([obo_t, oco_t], dim=1) if obo_t is not None else oco_t
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * _np64(gco_t.float().mean(0))[:, None]).T @ vco
                        if gbo_t is not None:
                            M_comb = M_comb + (wbo * _np64(gbo_t.float().mean(0))[:, None]).T @ vbo
                        U, S, Vt = np.linalg.svd(M_comb, full_matrices=False)
                        free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
                        avail = b_open + free1
                        nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                        max_r = min(len(avail), nz_r)
                        if max_r > 0:
                            gv = np.zeros(d, dtype=np.float32)
                            gv[one_slot] = np.float32(6.0 / nr_one)
                            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                            lo, hi, best_cand = 1, max_r, None
                            while lo <= hi:
                                mid = (lo + hi) // 2
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in b_open:
                                    c_ly.ov[h1, u] = 0.0
                                for u in c_open:
                                    c_ly.ov[h2, u] = 0.0
                                for r_i in range(mid):
                                    dst = avail[r_i]
                                    c_ly.ov[h1, dst, 0] = gv
                                    c_ly.ov[h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    c_ly.ov[h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    best_cand = c
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                            if best_cand is not None:
                                out = best_cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue

            # 4. Migrate any remaining units in h2 into free slots of h1
            ly = out.layers[l]
            free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
            rem2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if rem2 and len(rem2) <= len(free1):
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for dc, sc in zip(free1, rem2):
                    c_ly.ov[h1, dc] = c_ly.ov[h2, sc]
                _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    dead_h.add(h2)

    # bGDN head merging: (1) vectorized [D, D] Gram-algebra behavioral write folding (both directions,
    # zero [N, d] VRAM, 1 CPU transfer per layer!), (2) compatible alpha/beta twin/packed head merging
    # using vectorized [H, H] da/db and true pre-RMSNorm `out_raw_e2` / `out_raw`!
    if has_bgdn:
        run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        if H <= 1 or "ov" not in run.layers[l]:
            continue
        site_a = f"L{l} attn"
        alive_h = [h for h in range(H) if _head_alive(ly, h)]
        if len(alive_h) <= 1:
            continue
        ov_l = run.layers[l]["ov"]
        alpha_l = run.layers[l].get("alpha")
        beta_l = run.layers[l].get("beta")
        out_raw_e2_l = run.layers[l].get("out_raw_e2")
        out_raw_l = run.layers[l].get("out_raw")
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

        # ONE [H*D, H*D] Gram GEMM + [H, H] da/db + pre-norm energies ONCE per layer!
        dev_m = ov_l.device
        ov_flat = ov_l.reshape(-1, H * D).float()
        G_ov = ov_flat.T @ ov_flat  # [H*D, H*D]
        ov_u_map: dict[int, list[int]] = {}
        Wo_h_map: dict[int, torch.Tensor] = {}
        WW_h_map: dict[int, torch.Tensor] = {}
        w_ss_t_list: list[tuple[int, torch.Tensor]] = []
        oraw_e2: dict[int, torch.Tensor] = {}
        for h_i in alive_h:
            ov_u = [u for u in range(D) if ly.ov[h_i, u, 2].any()]
            if not ov_u:
                continue
            ov_u_map[h_i] = ov_u
            idx_h = [h_i * D + u for u in ov_u]
            Wo_t = torch.as_tensor(ly.ov[h_i, ov_u, 2], dtype=torch.float32, device=dev_m)
            WW_t = Wo_t @ Wo_t.T  # [k_h, k_h]
            G_hh = G_ov[idx_h][:, idx_h]
            Wo_h_map[h_i] = Wo_t
            WW_h_map[h_i] = WW_t
            w_ss_t_list.append((h_i, (G_hh * WW_t).sum()))
            if out_raw_e2_l is not None:
                oraw_e2[h_i] = out_raw_e2_l[:, :, h_i].float()
            elif out_raw_l is not None:
                v_u = [u for u in range(D) if ly.ov[h_i, u, 1].any() and ly.v_conv[h_i, u].any()]
                if v_u:
                    oraw_e2[h_i] = out_raw_l[:, :, h_i, v_u].float().square().sum(dim=-1)
        w_ss_map: dict[int, float] = {}
        if w_ss_t_list:
            w_ss_vals = torch.stack([t for _, t in w_ss_t_list]).cpu().tolist()
            w_ss_map = {h_i: float(v) for (h_i, _), v in zip(w_ss_t_list, w_ss_vals)}

        # Precompute exact Case-1 Gram solve errors for ALL directed pairs (src -> dst) on GPU
        # with ONE scalar-stack GPU sync per layer (zero per-pair `.item()` stalls!).
        raw_pairs: list[tuple[int, int, torch.Tensor]] = []
        err_tensors: list[torch.Tensor] = []
        live_list = [h_i for h_i in alive_h if h_i in ov_u_map]
        for dst_h in live_list:
            idx_d = [dst_h * D + u for u in ov_u_map[dst_h]]
            G_dd = G_ov[idx_d][:, idx_d]
            reg_t = 1e-6 * G_dd.diagonal().mean() + 1e-8
            G_reg = G_dd + torch.eye(len(idx_d), dtype=torch.float32, device=dev_m) * reg_t
            other_hs = [s_h for s_h in live_list if s_h != dst_h and w_ss_map[s_h] > 1e-12]
            if not other_hs:
                continue
            src_slices: list[tuple[int, int, int]] = []
            all_s_idx: list[int] = []
            for s_h in other_hs:
                st = len(all_s_idx)
                all_s_idx.extend(s_h * D + u for u in ov_u_map[s_h])
                src_slices.append((s_h, st, len(all_s_idx)))
            G_ds = G_ov[idx_d][:, all_s_idx]  # [k_d, sum k_s]
            try:
                X_all = torch.linalg.solve(G_reg, G_ds)
            except RuntimeError:
                continue
            for s_h, st, en in src_slices:
                X = X_all[:, st:en]
                idx_s = all_s_idx[st:en]
                G_ss = G_ov[idx_s][:, idx_s]
                G_d_s = G_ds[:, st:en]
                # Residual Gram: E = G_ss - G_sd X - X^T G_ds + X^T G_dd X; err = tr(E @ WW_s) / w_ss_s
                E_mat = G_ss - G_d_s.T @ X - X.T @ G_d_s + X.T @ (G_dd @ X)
                raw_pairs.append((dst_h, s_h, X))
                err_tensors.append((E_mat * WW_h_map[s_h]).sum() / w_ss_map[s_h])
        fold_cands: list[tuple[float, int, int, np.ndarray]] = []  # (err_r, dst_h, src_h, C_np)
        if err_tensors:
            err_vals = torch.stack(err_tensors).clamp_(min=0.0).cpu().tolist()
            for (dst_h, s_h, X), err_r in zip(raw_pairs, err_vals):
                if err_r <= 0.15:
                    C_np = _np64(X @ Wo_h_map[s_h])
                    fold_cands.append((float(err_r), dst_h, s_h, C_np))
        fold_cands.sort(key=lambda t: t[0])

        dead_bgdn: set[int] = set()
        layer_merged = False
        for _, dst_h, src_h, C_np in fold_cands:
            if dst_h in dead_bgdn or src_h in dead_bgdn:
                continue
            if not _head_alive(out.layers[l], dst_h) or not _head_alive(out.layers[l], src_h):
                continue
            ov_d = ov_u_map[dst_h]
            cand = out.copy(layers={l}, copy_io=False)
            cand.layers[l].ov[dst_h, ov_d, 2] = (
                cand.layers[l].ov[dst_h, ov_d, 2].astype(np.float64) + C_np
            ).astype(np.float32)
            _zero_head(cand.layers[l], src_h)
            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                out = cand
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                dead_bgdn.add(src_h)
                layer_merged = True

        # Vectorized [H, H] pairwise alpha/beta distance matrices (1 transfer per layer!)
        if alpha_l is not None and beta_l is not None:
            af = alpha_l.float().reshape(-1, H)
            bf = beta_l.float().reshape(-1, H)
            da_mat = _np32((af.unsqueeze(2) - af.unsqueeze(1)).abs().mean(dim=0))
            db_mat = _np32((bf.unsqueeze(2) - bf.unsqueeze(1)).abs().mean(dim=0))
        else:
            da_mat = db_mat = None

        def _norm_ratio(e1_t: torch.Tensor, e2_t: torch.Tensor) -> tuple[float, float]:
            e_tot = e1_t + e2_t + EPS
            m1 = e1_t > 1e-8
            m2 = e2_t > 1e-8
            r1 = float(torch.sqrt(e_tot[m1] / (e1_t[m1] + EPS)).mean().item()) if m1.any() else 1.0
            r2 = float(torch.sqrt(e_tot[m2] / (e2_t[m2] + EPS)).mean().item()) if m2.any() else 1.0
            return r1, r2

        def _act_e2(arr_w, arr_c, h_i: int, cols: list[int], use_at: bool) -> torch.Tensor:
            Wc = _to_like(arr_w[h_i, cols], nr_a)
            cc = _to_like(arr_c[h_i, cols], nr_a)
            pre = _causal_depthwise_conv(nr_a @ Wc.T, cc)
            if use_at:
                pre = pre[:, at]
            return F.silu(pre.float()).square().sum(dim=-1)

        if da_mat is not None and db_mat is not None:
            for i_h, h1 in enumerate(alive_h):
                if h1 in dead_bgdn or not _head_alive(out.layers[l], h1):
                    continue
                for h2 in alive_h[i_h + 1 :]:
                    if h2 in dead_bgdn or not _head_alive(out.layers[l], h2):
                        continue
                    if float(da_mat[h1, h2]) >= 0.08 or float(db_mat[h1, h2]) >= 0.15:
                        continue
                    ly = out.layers[l]
                    q1 = [u for u in range(D) if ly.q[h1, u].any() and ly.q_conv[h1, u].any()]
                    q2 = [u for u in range(D) if ly.q[h2, u].any() and ly.q_conv[h2, u].any()]
                    k1 = [u for u in range(D) if ly.k[h1, u].any() and ly.k_conv[h1, u].any()]
                    k2 = [u for u in range(D) if ly.k[h2, u].any() and ly.k_conv[h2, u].any()]
                    v1 = [u for u in range(D) if ly.ov[h1, u, 1].any() and ly.v_conv[h1, u].any()]
                    v2 = [u for u in range(D) if ly.ov[h2, u, 1].any() and ly.v_conv[h2, u].any()]
                    free_q = [u for u in range(D) if u not in q1]
                    free_k = [u for u in range(D) if u not in k1]
                    free_v = [u for u in range(D) if u not in v1]
                    if len(v2) > len(free_v):
                        continue
                    if h1 in oraw_e2 and h2 in oraw_e2:
                        so1, so2 = _norm_ratio(oraw_e2[h1], oraw_e2[h2])
                    else:
                        so1, so2 = math.sqrt(2.0), math.sqrt(2.0)

                    # Subcase 2a: Twin-head OV packing (share h1's q/k/B; try both +wo2_s and -wo2_s!)
                    merged_h2 = False
                    for wo1_s, wo2_s in ((so1, so2), (so1, -so2), (1.0, 1.0)):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        v_map = dict(zip(v2, free_v[: len(v2)]))
                        if wo1_s != 1.0 and v1:
                            c_ly.ov[h1, v1, 2] = (
                                c_ly.ov[h1, v1, 2].astype(np.float64) * wo1_s
                            ).astype(np.float32)
                        for sv, dv in v_map.items():
                            c_ly.ov[h1, dv] = c_ly.ov[h2, sv]
                            if wo2_s != 1.0:
                                c_ly.ov[h1, dv, 2] = (
                                    c_ly.ov[h1, dv, 2].astype(np.float64) * wo2_s
                                ).astype(np.float32)
                            c_ly.v_conv[h1, dv] = c_ly.v_conv[h2, sv]
                        _zero_head(c_ly, h2)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            dead_bgdn.add(h2)
                            if h1 in oraw_e2 and h2 in oraw_e2:
                                oraw_e2[h1] = oraw_e2[h1] + oraw_e2[h2]
                            layer_merged = True
                            merged_h2 = True
                            break
                    if merged_h2:
                        continue

                    if len(q2) <= len(free_q) and len(k2) <= len(free_k):
                        # Subcase 2b: General channel packing (Q/K/B/OV into h1's free slots)
                        sq1, sq2 = _norm_ratio(_act_e2(ly.q, ly.q_conv, h1, q1, True), _act_e2(ly.q, ly.q_conv, h2, q2, True)) if (q1 and q2) else (1.0, 1.0)
                        sk1, sk2 = _norm_ratio(_act_e2(ly.k, ly.k_conv, h1, k1, False), _act_e2(ly.k, ly.k_conv, h2, k2, False)) if (k1 and k2) else (1.0, 1.0)
                        for (b1_s, b2_s, wo1_s, wo2_s) in (
                            (sq1 * sk1, sq2 * sk2, so1, so2),
                            (sq1, sq2, so1, so2),
                            (1.0, 1.0, 1.0, 1.0),
                        ):
                            cand = out.copy(layers={l}, copy_io=False)
                            c_ly = cand.layers[l]
                            q_map = dict(zip(q2, free_q[: len(q2)]))
                            k_map = dict(zip(k2, free_k[: len(k2)]))
                            v_map = dict(zip(v2, free_v[: len(v2)]))
                            if b1_s != 1.0 and q1 and k1:
                                c_ly.B[h1][np.ix_(q1, k1)] = (
                                    c_ly.B[h1][np.ix_(q1, k1)].astype(np.float64) * b1_s
                                ).astype(np.float32)
                            if wo1_s != 1.0 and v1:
                                c_ly.ov[h1, v1, 2] = (
                                    c_ly.ov[h1, v1, 2].astype(np.float64) * wo1_s
                                ).astype(np.float32)
                            for sq, dq in q_map.items():
                                c_ly.q[h1, dq] = c_ly.q[h2, sq]
                                c_ly.q_conv[h1, dq] = c_ly.q_conv[h2, sq]
                                c_ly.B[h1, dq] = 0.0
                                for sk, dk in k_map.items():
                                    c_ly.B[h1, dq, dk] = np.float32(float(c_ly.B[h2, sq, sk]) * b2_s)
                            for sk, dk in k_map.items():
                                c_ly.k[h1, dk] = c_ly.k[h2, sk]
                                c_ly.k_conv[h1, dk] = c_ly.k_conv[h2, sk]
                            for sv, dv in v_map.items():
                                c_ly.ov[h1, dv] = c_ly.ov[h2, sv]
                                if wo2_s != 1.0:
                                    c_ly.ov[h1, dv, 2] = (
                                        c_ly.ov[h1, dv, 2].astype(np.float64) * wo2_s
                                    ).astype(np.float32)
                                c_ly.v_conv[h1, dv] = c_ly.v_conv[h2, sv]
                            _zero_head(c_ly, h2)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                dead_bgdn.add(h2)
                                if h1 in oraw_e2 and h2 in oraw_e2:
                                    oraw_e2[h1] = oraw_e2[h1] + oraw_e2[h2]
                                layer_merged = True
                                break
        if layer_merged and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    return _finalize_stage_gauge(lst, out, init_out)


def _stage_merge_units(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3d: Activation-space functional merging of:
    - within-head bTGA OV pairs,
    - within-head bTGA K pairs (folding column `B_h[:, j2]` into `B_h[:, j1]`),
    - within-head bTGA Q pairs (folding row `gamma[i2] * B_h[i2, :]` into `gamma[i1] * B_h[i1, :]`),
    - within-head bGDN Q pairs (zero-recurrence WY fast path) & shared-write bGDN OV pairs
      (cached `out_raw` + `RMSNorm_D` fast path),
    - within-layer MLP pairs (all architectures).

    When backed by `_FastEval` (both standard and block-routed), steps `(r_cur, br_banks, br_partial)`
    locally across `l = 0..L-1` (zero `ensure_run` refreshes inside the loop) and batch-probes
    disjoint pairs across all heads in layer `l` before bisecting (`O(1)` when clean, `O(log P)` worst case).
    """
    init_out = out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    def _accept_delta(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str, part: str) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    def _batch_accept_prefix(items: list, try_batch):
        """Probe all disjoint pairs at once (1 forward if clean). If rejected and `len <= 4`,
        try individually to keep exact toy-model recall; otherwise binary search `1..len-1`."""
        n_p = len(items)
        if n_p == 0:
            return None
        res_all = try_batch(items)
        if res_all is not None:
            return (items, res_all)
        if n_p == 1:
            return None
        if n_p <= 4:
            return None  # Caller handles 1-by-1 fallback for small batches
        lo_p, hi_p, best_p = 1, n_p - 1, None
        while lo_p <= hi_p:
            mid_p = (lo_p + hi_p) // 2
            res_m = try_batch(items[:mid_p])
            if res_m is not None:
                best_p = (items[:mid_p], res_m)
                lo_p = mid_p + 1
            else:
                hi_p = mid_p - 1
        return best_p

    run_cur: Run | None = None
    r_cur: torch.Tensor | None = None
    br_banks_cur: list[torch.Tensor] = []
    br_partial_cur: torch.Tensor | None = None
    dirty_resid = False
    if ev is not None:
        prep_init = ev.ensure_prep(out, logits_only=True)
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                r_cur = run_cur.resid["L0 attn"]
                if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                    r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
            dirty_resid = False
        else:
            run_cur = None
            if use_br:
                if ev.cur_run is not None and 0 in ev.cur_run.br_banks:
                    b0 = ev.cur_run.br_banks[0]
                    if b0.device != ev.device or b0.dtype != ev.dtype:
                        b0 = b0.to(device=ev.device, dtype=ev.dtype)
                else:
                    b0 = _init_resid_0(out, ev.x, prep_init)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True

    if layer_set is not None and not layer_set:
        return out
    max_target_l = max(layer_set) if layer_set else (L - 1)

    for l in range(L):
        if layer_set is not None:
            if l > max_target_l:
                break
            if l not in layer_set:
                if ev is not None:
                    r_cur, br_banks_cur, br_partial_cur = _step_skipped_layer_resid(
                        out, ev, l, r_cur, br_banks_cur, br_partial_cur, run_cur, dirty_resid
                    )
                continue
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        is_last_only = out.readout == "last" and l == L - 1
        opens = use_br and (l % K_br == 0)
        closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))

        if ev is not None:
            pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if use_br:
                if not dirty_resid and run_cur is not None:
                    r_a = run_cur.resid[site_a]
                    if r_a.device != ev.device or r_a.dtype != ev.dtype:
                        r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_a = _route_br_sublayer(
                        br_banks_cur,
                        None if opens else br_partial_cur,
                        pl_l.attn_router_q_acc if pl_l.attn_router_q_acc is not None else pl_l.attn_router_q,
                        pl_l.attn_router_b,
                        slice(None),
                    )
            else:
                assert r_cur is not None
                r_a = r_cur

            B_n, T_n = r_a.shape[0], r_a.shape[1]
            Tq_n = 1 if is_last_only else T_n
            inv_sqrt_d = 1.0 / math.sqrt(D)
            gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype
            inj_a_3d = ev._inject_at(l, "attn", Tq_n)

            def _eval_attn_write_3d(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_3d is None else (cand_aw + inj_a_3d)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at] + aw_eff, next_site_a, frac=frac)

            if not _mixer_alive(ly):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            elif ly.mixer == "btga":
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

                # Compute per-head A, v, sig_g, q_silu, k_silu, ov_act locally on device
                v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                sig_g_all = torch.sigmoid(
                    nr_a[:, at] @ _to_like(ly.ov[lh, :, 0].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, Tq_n, Hl, D)
                q_silu_all = F.silu(
                    nr_a[:, at] @ _to_like(ly.q[lh].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, Tq_n, Hl, D)
                k_silu_all = F.silu(
                    nr_a @ _to_like(ly.k[lh].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, T_n, Hl, D)
                Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)

                if not dirty_resid and run_cur is not None:
                    A_all = run_cur.layers[l]["A"][:, lh]  # [B, Hl, Tq, T]
                    ov_run_l = run_cur.layers[l]["ov"]
                    ov_all = torch.stack([ov_run_l[:, :, h * D : (h + 1) * D] for h in lh], dim=2)
                    attn_write_cur = run_cur.layers[l]["attn write"]
                else:
                    q_n0 = F.rms_norm(q_silu_all, (D,), None, EPS) * _to_like(ly.gamma[lh], r_a).view(1, 1, Hl, D)
                    k_n0 = F.rms_norm(k_silu_all, (D,), None, EPS)
                    q_h0 = torch.matmul(q_n0.transpose(1, 2), _to_like(ly.B[lh], r_a))
                    sc0 = torch.matmul(q_h0, k_n0.permute(0, 2, 3, 1)) * inv_sqrt_d
                    if cmask is not None:
                        sc0 = sc0.masked_fill(cmask[at], float("-inf"))
                    A_all = sc0.softmax(-1)  # [B, Hl, Tq, T]
                    o_all0 = torch.matmul(A_all, v_all.transpose(1, 2)).transpose(1, 2)
                    ov_all = sig_g_all * o_all0
                    attn_write_cur = ov_all.reshape(B_n, Tq_n, Hl * D) @ Wo_all

                # 1. bTGA OV merging pooled across all live heads in layer l
                pooled_ov: list[tuple[float, int, int, int, np.ndarray, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    v_acts = torch.bmm(A_all[:, hi], v_all[:, :, hi, act]).reshape(-1, len(act))
                    vs = ly.ov[h, act, 1].astype(np.float64)
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    cands = _find_bilinear_pair_merges(g_acts, v_acts, vs, ws, act, max_err=0.35)
                    touched: set[int] = set()
                    for err_v, c1, c2, v_new, w_new in cands:
                        if c1 not in touched and c2 not in touched:
                            pooled_ov.append((err_v, h, c1, c2, v_new, w_new))
                            touched.add(c1)
                            touched.add(c2)
                pooled_ov.sort(key=lambda t: t[0])

                if pooled_ov:
                    def _try_btga_ov_batch(batch):
                        delta_aw = r_a.new_zeros(B_n, Tq_n, d)
                        by_h: dict[int, list] = {}
                        for item in batch:
                            by_h.setdefault(item[1], []).append(item)
                        for h_b, h_items in by_h.items():
                            hi_b = h_to_hi[h_b]
                            old_u = [u for _, _, c1, c2, _, _ in h_items for u in (c1, c2)]
                            old_w = _to_like(np.stack([ly.ov[h_b, u, 2] for u in old_u], axis=0), r_a)
                            old_wr = ov_all[:, :, hi_b, old_u] @ old_w
                            g_c1 = sig_g_all[:, :, hi_b, [c1 for _, _, c1, _, _, _ in h_items]]
                            V_new = _to_like(np.stack([vn.astype(np.float32) for _, _, _, _, vn, _ in h_items], axis=0), r_a)
                            W_new = _to_like(np.stack([wn.astype(np.float32) for _, _, _, _, _, wn in h_items], axis=0), r_a)
                            o_new = torch.bmm(A_all[:, hi_b], nr_a @ V_new.T)
                            delta_aw = delta_aw + ((g_c1 * o_new) @ W_new - old_wr)
                        aw_c = attn_write_cur + delta_aw
                        ok_b, res_b = _eval_attn_write_3d(aw_c)
                        return (res_b, aw_c, ev._last_metrics) if ok_b else None

                    def _commit_btga_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, v_all, Wo_all
                        res_b, aw_c, met_b = res_tup
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, c2, v_new, w_new in batch:
                            cand.layers[l].ov[h_b, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c2] = 0.0
                        out = cand
                        ly = out.layers[l]
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_b, met_b, l, site_a, "attn")
                        v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                        Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)

                    acc_ov = _batch_accept_prefix(pooled_ov, _try_btga_ov_batch)
                    if acc_ov is not None:
                        _commit_btga_ov(*acc_ov)
                    elif len(pooled_ov) <= 4:
                        for item in pooled_ov:
                            res_1 = _try_btga_ov_batch([item])
                            if res_1 is not None:
                                _commit_btga_ov([item], res_1)

                # Helper to evaluate bTGA K/Q merges on cached GPU tensors
                k_ch_e = _np64(k_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))
                q_ch_e = _np64(q_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))

                def _eval_btga_kq_cand(cand_ly: Layer, q_s: torch.Tensor, k_s: torch.Tensor):
                    q_live = cand_ly.q[lh].any(axis=-1)
                    k_live = cand_ly.k[lh].any(axis=-1)
                    unif_h = (~q_live.any(axis=-1)) | (~k_live.any(axis=-1))
                    if unif_h.all():
                        if not out.causal or is_last_only:
                            o_c = v_all.mean(dim=1, keepdim=True).expand(B_n, Tq_n, Hl, D)
                        else:
                            denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                            o_c = v_all.cumsum(dim=1) / denom
                    else:
                        q_a = q_s if q_live.all() else q_s * _to_like(q_live.astype(np.float32), r_a).view(1, 1, Hl, D)
                        k_a = k_s if k_live.all() else k_s * _to_like(k_live.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_n = F.rms_norm(q_a, (D,), None, EPS) * _to_like(cand_ly.gamma[lh], r_a).view(1, 1, Hl, D)
                        k_n = F.rms_norm(k_a, (D,), None, EPS)
                        q_h = torch.matmul(q_n.transpose(1, 2), _to_like(cand_ly.B[lh], r_a))
                        if (
                            r_a.device.type == "cuda"
                            and r_a.dtype in (torch.bfloat16, torch.float16)
                            and not is_last_only
                            and T_n >= 32
                        ):
                            o_c = F.scaled_dot_product_attention(
                                q_h, k_n.transpose(1, 2), v_all.transpose(1, 2),
                                is_causal=out.causal, scale=inv_sqrt_d,
                            ).transpose(1, 2)
                        else:
                            sc = torch.matmul(q_h, k_n.permute(0, 2, 3, 1)) * inv_sqrt_d
                            if cmask is not None:
                                sc = sc.masked_fill(cmask[at], float("-inf"))
                            o_c = torch.matmul(sc.softmax(-1), v_all.transpose(1, 2)).transpose(1, 2)
                        if unif_h.any():
                            u_idx = np.flatnonzero(unif_h).tolist()
                            v_u = v_all[:, :, u_idx]
                            if not out.causal or is_last_only:
                                o_u = v_u.mean(dim=1, keepdim=True).expand(B_n, Tq_n, len(u_idx), D)
                            else:
                                denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                o_u = v_u.cumsum(dim=1) / denom
                            o_c = o_c.clone()
                            o_c[:, :, u_idx] = o_u
                    aw_c = (sig_g_all * o_c).reshape(B_n, Tq_n, Hl * D) @ Wo_all
                    ok_c, res_c = _eval_attn_write_3d(aw_c)
                    return ok_c, res_c, aw_c, ev._last_metrics

                # 2a. Pooled bTGA K neuron merging across all live heads
                pooled_k: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_k = [u for u in range(D) if ly.k[h, u].any()]
                    if len(act_k) <= 1:
                        continue
                    ks = k_silu_all[:, :, hi, act_k].reshape(-1, len(act_k))
                    k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                    touched_k: set[int] = set()
                    for err_v, j1, j2, bk in k_cands:
                        if j1 not in touched_k and j2 not in touched_k:
                            pooled_k.append((err_v, h, j1, j2, bk))
                            touched_k.add(j1)
                            touched_k.add(j2)
                pooled_k.sort(key=lambda t: t[0])

                if pooled_k:
                    def _try_btga_k_batch(batch):
                        # Mode 1: norm-preserving scale (sk = sqrt(1 + bk^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        k_s_mod = k_silu_all.clone()
                        for _, h_b, j1, j2, bk in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sk = math.sqrt(1.0 + bk * bk)
                            c_ly.k[h_b, j1] = (c_ly.k[h_b, j1].astype(np.float64) * sk).astype(np.float32)
                            q_l_h = c_ly.q[h_b].any(axis=-1)
                            if q_l_h.any():
                                c_ly.B[h_b, q_l_h, j1] = (
                                    (c_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * c_ly.B[h_b, q_l_h, j2].astype(np.float64)) / sk
                                ).astype(np.float32)
                                c_ly.B[h_b, q_l_h, j2] = 0.0
                            c_ly.k[h_b, j2] = 0.0
                            k_s_mod[:, :, hi_b, j1] = F.silu(nr_a @ _to_like(c_ly.k[h_b, j1], r_a))
                            k_s_mod[:, :, hi_b, j2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_ly, q_silu_all, k_s_mod)
                        if ok_c:
                            return (c_norm, k_s_mod, res_c, aw_c, met_c)

                        # Mode 2: unscaled fold + RMSNorm compensation (skip uncomp if |ratio - 1| < 1e-3)
                        c_un = out.copy(layers={l}, copy_io=False)
                        u_ly = c_un.layers[l]
                        k_tot_by_h = (k_ch_e * ly.k[lh].any(axis=-1)).sum(axis=-1)
                        for _, h_b, j1, j2, bk in batch:
                            q_l_h = u_ly.q[h_b].any(axis=-1)
                            if q_l_h.any():
                                u_ly.B[h_b, q_l_h, j1] = (
                                    u_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * u_ly.B[h_b, q_l_h, j2].astype(np.float64)
                                ).astype(np.float32)
                            u_ly.k[h_b, j2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(u_ly, h_b)
                        ratios = []
                        c_comp = c_un.copy(layers={l}, copy_io=False)
                        for h_b in touched_hs:
                            hi_b = h_to_hi[h_b]
                            kl_h = c_comp.layers[l].k[h_b].any(axis=-1)
                            ql_h = c_comp.layers[l].q[h_b].any(axis=-1)
                            if kl_h.any() and ql_h.any():
                                r_h = math.sqrt((float(k_ch_e[hi_b, kl_h].sum()) + EPS) / (float(k_tot_by_h[hi_b]) + EPS))
                                ratios.append(abs(r_h - 1.0))
                                c_comp.layers[l].gamma[h_b, ql_h] = (
                                    c_comp.layers[l].gamma[h_b, ql_h].astype(np.float64) * r_h
                                ).astype(np.float32)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_comp.layers[l], q_silu_all, k_silu_all)
                        if ok_c:
                            return (c_comp, k_silu_all, res_c, aw_c, met_c)
                        if ratios and max(ratios) >= 1e-3:
                            ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(u_ly, q_silu_all, k_silu_all)
                            if ok_c:
                                return (c_un, k_silu_all, res_c, aw_c, met_c)
                        return None

                    def _commit_btga_k(res_tup):
                        nonlocal out, ly, k_silu_all, attn_write_cur, dirty_resid
                        cand_k, k_s_new, res_c, aw_c, met_c = res_tup
                        out = cand_k
                        ly = out.layers[l]
                        k_silu_all = k_s_new
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_c, met_c, l, site_a, "attn")

                    acc_k = _batch_accept_prefix(pooled_k, _try_btga_k_batch)
                    if acc_k is not None:
                        _commit_btga_k(acc_k[1])
                    elif len(pooled_k) <= 4:
                        for item in pooled_k:
                            res_1 = _try_btga_k_batch([item])
                            if res_1 is not None:
                                _commit_btga_k(res_1)

                # 2b. Pooled bTGA Q neuron merging across all live heads
                pooled_q: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_silu_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_q.append((err_v, h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_q.sort(key=lambda t: t[0])

                if pooled_q:
                    def _try_btga_q_batch(batch):
                        # Mode 1: norm-preserving scale (sq = sqrt(1 + aq^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        q_s_mod = q_silu_all.clone()
                        for _, h_b, i1, i2, aq in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sq = math.sqrt(1.0 + aq * aq)
                            row_comb = (
                                float(c_ly.gamma[h_b, i1]) * c_ly.B[h_b, i1].astype(np.float64)
                                + aq * float(c_ly.gamma[h_b, i2]) * c_ly.B[h_b, i2].astype(np.float64)
                            )
                            c_ly.q[h_b, i1] = (c_ly.q[h_b, i1].astype(np.float64) * sq).astype(np.float32)
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            c_ly.gamma[h_b, i1] = np.float32(1.0 / sq)
                            _zero_q_unit(c_ly, h_b, i2)
                            q_s_mod[:, :, hi_b, i1] = F.silu(nr_a[:, at] @ _to_like(c_ly.q[h_b, i1], r_a))
                            q_s_mod[:, :, hi_b, i2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_ly, q_s_mod, k_silu_all)
                        if ok_c:
                            return (c_norm, q_s_mod, res_c, aw_c, met_c)

                        # Mode 2: unscaled fold + RMSNorm compensation
                        c_un = out.copy(layers={l}, copy_io=False)
                        u_ly = c_un.layers[l]
                        q_tot_by_h = (q_ch_e * ly.q[lh].any(axis=-1)).sum(axis=-1)
                        for _, h_b, i1, i2, aq in batch:
                            row_comb = (
                                float(u_ly.gamma[h_b, i1]) * u_ly.B[h_b, i1].astype(np.float64)
                                + aq * float(u_ly.gamma[h_b, i2]) * u_ly.B[h_b, i2].astype(np.float64)
                            )
                            u_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            u_ly.gamma[h_b, i1] = np.float32(1.0)
                            _zero_q_unit(u_ly, h_b, i2)
                        for h_b in touched_hs:
                            _cleanup_dead_kq(u_ly, h_b)
                        ratios = []
                        c_comp = c_un.copy(layers={l}, copy_io=False)
                        for h_b in touched_hs:
                            hi_b = h_to_hi[h_b]
                            ql_h = c_comp.layers[l].q[h_b].any(axis=-1)
                            if ql_h.any():
                                r_h = math.sqrt((float(q_ch_e[hi_b, ql_h].sum()) + EPS) / (float(q_tot_by_h[hi_b]) + EPS))
                                ratios.append(abs(r_h - 1.0))
                                c_comp.layers[l].gamma[h_b, ql_h] = (
                                    c_comp.layers[l].gamma[h_b, ql_h].astype(np.float64) * r_h
                                ).astype(np.float32)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_comp.layers[l], q_silu_all, k_silu_all)
                        if ok_c:
                            return (c_comp, q_silu_all, res_c, aw_c, met_c)
                        if ratios and max(ratios) >= 1e-3:
                            ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(u_ly, q_silu_all, k_silu_all)
                            if ok_c:
                                return (c_un, q_silu_all, res_c, aw_c, met_c)
                        return None

                    def _commit_btga_q(res_tup):
                        nonlocal out, ly, q_silu_all, attn_write_cur, dirty_resid
                        cand_q, q_s_new, res_c, aw_c, met_c = res_tup
                        out = cand_q
                        ly = out.layers[l]
                        q_silu_all = q_s_new
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_c, met_c, l, site_a, "attn")

                    acc_q = _batch_accept_prefix(pooled_q, _try_btga_q_batch)
                    if acc_q is not None:
                        _commit_btga_q(acc_q[1])
                    elif len(pooled_q) <= 4:
                        for item in pooled_q:
                            res_1 = _try_btga_q_batch([item])
                            if res_1 is not None:
                                _commit_btga_q(res_1)
            else:  # bgdn: GPU-cached zero-recurrence WY for Q merges & cached out_raw for OV merges!
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                HlD = Hl * D
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

                all_lin = nr_a @ pl_l.W_all_sub.T
                qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                qkv_pre = _causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub)
                q_pre_full, k_pre_all, v_pre_all = (t.reshape(B_n, T_n, Hl, D) for t in qkv_pre.split(HlD, dim=-1))
                q_pre_all = q_pre_full[:, at]   # [B, Tq, Hl, D]
                q_act_all = _silu_f32(q_pre_all)
                k_act_all = _silu_f32(k_pre_all)
                v_act_all = _silu_f32(v_pre_all)
                sig_g_all = torch.sigmoid(nr_a[:, at] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D)
                Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)  # [Hl, D, d]
                decay_all = gdn_decay(raw_a_all, pl_l.A_log_sub, pl_l.dt_bias_sub).transpose(1, 2)
                beta_all = (2.0 * torch.sigmoid(raw_b_all.to(gate_dt))).transpose(1, 2)
                k_u_all = l2norm(k_act_all, EPS).transpose(1, 2)
                v_h4_all = v_act_all.transpose(1, 2)

                # 1. Find bGDN Q merge candidates FIRST so we only pay gdn_wy_precompute when needed!
                pooled_gq: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_act_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_gq.append((err_v, h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_gq.sort(key=lambda t: t[0])

                q_r0 = torch.matmul(l2norm(q_act_all, EPS).transpose(1, 2), _to_like(ly.B[lh], q_act_all)) * inv_sqrt_d
                if pooled_gq:
                    wy_cache_all = gdn_wy_precompute(k_u_all, v_h4_all, decay_all, beta_all, last_only=is_last_only)
                    out_raw_all = gdn_wy_query(q_r0, wy_cache_all, last_only=is_last_only)  # [B, Tq, Hl, D]
                else:
                    wy_cache_all = None
                    out_raw_all, _ = gdn_recurrence(
                        q_r0,
                        k_u_all,
                        v_h4_all,
                        None,
                        beta_all,
                        decay_h=decay_all,
                        b_logits=raw_b_all,
                        raw_decay=raw_a_all,
                        A_log=pl_l.A_log_sub,
                        dt_bias=pl_l.dt_bias_sub,
                        last_only=is_last_only,
                    )
                o_all_cur = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                attn_write_cur = (sig_g_all * o_all_cur).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)

                if pooled_gq:
                    def _eval_bgdn_q_batch(batch, *, norm_preserve: bool):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        q_pre_mod = q_pre_all.clone() if norm_preserve else None
                        q_act_mod = q_act_all.clone()
                        touched_hs: set[int] = set()
                        for _, h_b, i1, i2, aq in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sq = math.sqrt(1.0 + aq * aq) if norm_preserve else 1.0
                            row_comb = (
                                c_ly.B[h_b, i1].astype(np.float64)
                                + aq * c_ly.B[h_b, i2].astype(np.float64)
                            ) / sq
                            if norm_preserve and sq != 1.0:
                                assert q_pre_mod is not None
                                c_ly.q_conv[h_b, i1] = (c_ly.q_conv[h_b, i1].astype(np.float64) * sq).astype(np.float32)
                                q_pre_mod[:, :, hi_b, i1] = q_pre_all[:, :, hi_b, i1] * sq
                                q_act_mod[:, :, hi_b, i1] = _silu_f32(q_pre_mod[:, :, hi_b, i1])
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            _zero_q_unit(c_ly, h_b, i2)
                            q_act_mod[:, :, hi_b, i2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ql_m = c_ly.q[lh].any(axis=-1) & c_ly.q_conv[lh].any(axis=-1)
                        if not ql_m.all():
                            q_act_mod = q_act_mod * _to_like(ql_m.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u_m = l2norm(q_act_mod, EPS)
                        q_r_m = torch.matmul(q_u_m.transpose(1, 2), _to_like(c_ly.B[lh], q_u_m)) * inv_sqrt_d
                        or_m = gdn_wy_query(q_r_m, wy_cache_all, last_only=is_last_only)
                        o_m = F.rms_norm(or_m, (D,), None, EPS).to(r_a.dtype)
                        aw_m = (sig_g_all * o_m).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)
                        ok_m, res_m = _eval_attn_write_3d(aw_m)
                        if ok_m:
                            return (cand, q_pre_mod if q_pre_mod is not None else q_pre_all, q_act_mod, or_m, o_m, aw_m, res_m, ev._last_metrics)
                        return None

                    def _try_bgdn_q_batch(batch):
                        res_np = _eval_bgdn_q_batch(batch, norm_preserve=True)
                        if res_np is not None:
                            return res_np
                        max_sq_dev = max(abs(math.sqrt(1.0 + aq * aq) - 1.0) for _, _, _, _, aq in batch)
                        if max_sq_dev >= 1e-3:
                            return _eval_bgdn_q_batch(batch, norm_preserve=False)
                        return None

                    def _commit_bgdn_q(res_tup):
                        nonlocal out, ly, q_pre_all, q_act_all, out_raw_all, o_all_cur, attn_write_cur, dirty_resid
                        cand_q, qp_n, qa_n, or_n, o_n, aw_n, res_n, met_n = res_tup
                        out = cand_q
                        ly = out.layers[l]
                        q_pre_all, q_act_all, out_raw_all, o_all_cur = qp_n, qa_n, or_n, o_n
                        attn_write_cur = aw_n
                        dirty_resid = True
                        _accept_delta(out, res_n, met_n, l, site_a, "attn")

                    acc_gq = _batch_accept_prefix(pooled_gq, _try_bgdn_q_batch)
                    if acc_gq is not None:
                        _commit_bgdn_q(acc_gq[1])
                    elif len(pooled_gq) <= 4:
                        for item in pooled_gq:
                            res_1 = _try_bgdn_q_batch([item])
                            if res_1 is not None:
                                _commit_bgdn_q(res_1)

                # 2. Pooled bGDN OV merging (shared-write mode, zero recurrence via cached out_raw_all!)
                pooled_gov: list[tuple[float, int, int, int, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    o_acts = o_all_cur[:, :, hi, act].reshape(-1, len(act))
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    cands = _find_shared_write_merges(g_acts, o_acts, ws, act, max_err=0.35)
                    touched_o: set[int] = set()
                    for err_v, c1, c2, w_new in cands:
                        if c1 not in touched_o and c2 not in touched_o:
                            pooled_gov.append((err_v, h, c1, c2, w_new))
                            touched_o.add(c1)
                            touched_o.add(c2)
                pooled_gov.sort(key=lambda t: t[0])

                if pooled_gov:
                    ov_live_lh = ly.ov[lh].any(axis=(-2, -1)) | ly.v_conv[lh].any(axis=-1)
                    o_sq_ch = _np64(o_all_cur.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)                  # [Hl]
                    head_scale = np.ones(Hl, dtype=np.float64)

                    def _try_bgdn_ov_batch(batch):
                        keep_lh = ov_live_lh.copy()
                        Wo_mod = Wo_hd_lh.clone()
                        for _, h_b, c1, c2, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            keep_lh[hi_b, c2] = False
                            Wo_mod[hi_b, c1] = _to_like((w_new * head_scale[hi_b]).astype(np.float32), r_a)
                            Wo_mod[hi_b, c2] = 0.0
                        km_t = _to_like(keep_lh.astype(np.float32), out_raw_all)
                        o_m = F.rms_norm(out_raw_all * km_t, (D,), None, EPS).to(r_a.dtype)
                        act_base = sig_g_all * o_m * km_t
                        dropped_h = (ov_live_lh & (~keep_lh)).any(axis=-1)
                        ratios_h = np.ones(Hl, dtype=np.float64)
                        if dropped_h.any():
                            kept_e = (o_sq_ch * (ov_live_lh & keep_lh)).sum(axis=-1)
                            ratios_h = np.sqrt((kept_e + EPS) / (o_sq_tot + EPS))
                            scale_h = _to_like(np.where(dropped_h, ratios_h, 1.0).astype(np.float32), r_a)
                            aw_comp = (act_base * scale_h.view(1, 1, Hl, 1)).reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                            ok_c, res_c = _eval_attn_write_3d(aw_comp)
                            if ok_c:
                                return (True, aw_comp, res_c, ev._last_metrics, Wo_mod, keep_lh, o_m, ratios_h, dropped_h)
                            if float(np.abs(ratios_h[dropped_h] - 1.0).max()) < 1e-3:
                                return None
                        aw_raw = act_base.reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                        ok_r, res_r = _eval_attn_write_3d(aw_raw)
                        if ok_r:
                            return (False, aw_raw, res_r, ev._last_metrics, Wo_mod, keep_lh, o_m, ratios_h, dropped_h)
                        return None

                    def _commit_bgdn_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, Wo_hd_lh, ov_live_lh, o_all_cur, o_sq_ch, o_sq_tot
                        comp_flag, aw_n, res_n, met_n, Wo_mod, keep_lh, o_m, ratios_h, dropped_h = res_tup
                        drop_pairs = {(h_b, c2) for _, h_b, _, c2, _ in batch}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh, uu) not in drop_pairs
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, _, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            base_m.layers[l].ov[h_b, c1, 2] = (w_new * head_scale[hi_b]).astype(np.float32)
                        o_full_l = r_a.new_zeros(B_n, Tq_n, H, D)
                        for hi_b, h_b in enumerate(lh):
                            o_full_l[:, :, h_b] = o_all_cur[:, :, hi_b]
                        run_fake = Run(layers=[{"o": o_full_l} if idx_l == l else {} for idx_l in range(L)])
                        out = _prune_bgdn_ov_layer(base_m, run_fake, l, keep_ov, compensate=comp_flag)
                        ly = out.layers[l]
                        attn_write_cur = aw_n
                        dirty_resid = True
                        Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)
                        ov_live_lh = keep_lh
                        o_all_cur = o_m
                        # Recompute o_sq_ch/o_sq_tot and cumulative head_scale so subsequent 1-by-1
                        # commits in the same head match _try_bgdn_ov_batch bit-for-bit!
                        o_sq_ch = _np64(o_all_cur.pow(2).mean(dim=(0, 1)) * (1.0 / D))
                        o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)
                        if comp_flag and dropped_h.any():
                            head_scale[dropped_h] *= ratios_h[dropped_h]
                        _accept_delta(out, res_n, met_n, l, site_a, "attn")

                    acc_gov = _batch_accept_prefix(pooled_gov, _try_bgdn_ov_batch)
                    if acc_gov is not None:
                        _commit_bgdn_ov(*acc_gov)
                    elif len(pooled_gov) <= 4:
                        for item in pooled_gov:
                            res_1 = _try_bgdn_ov_batch([item])
                            if res_1 is not None:
                                _commit_bgdn_ov([item], res_1)

            # Advance state past L{l} attn locally (ZERO ensure_run!)
            aw_step_3d = attn_write_cur if inj_a_3d is None else (attn_write_cur + inj_a_3d)
            if use_br:
                cp_after_attn = aw_step_3d if opens else (br_partial_cur[:, at] + aw_step_3d)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at] + aw_step_3d

            # 3. MLP unit merging within layer l (GPU-cached rank-2 delta evals, both standard & block-routed!)
            ly = out.layers[l]
            if M > 0:
                site_m = f"L{l} mlp"
                next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
                inj_m_3d = ev._inject_at(l, "mlp", Tq_n)
                if not ly.mlp.any():
                    if use_br:
                        assert br_partial_cur is not None
                        cp_dead = br_partial_cur if inj_m_3d is None else (br_partial_cur + inj_m_3d)
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_dead]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_dead
                    elif inj_m_3d is not None:
                        assert r_cur is not None
                        r_cur = r_cur + inj_m_3d
                else:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    if use_br:
                        if not dirty_resid and run_cur is not None:
                            r_m = run_cur.resid[site_m]
                            if r_m.device != ev.device or r_m.dtype != ev.dtype:
                                r_m = r_m.to(device=ev.device, dtype=ev.dtype)
                        else:
                            r_m = _route_br_sublayer(
                                br_banks_cur,
                                br_partial_cur,
                                pl_l.mlp_router_q_acc if pl_l.mlp_router_q_acc is not None else pl_l.mlp_router_q,
                                pl_l.mlp_router_b,
                                at,
                            )
                    else:
                        assert r_cur is not None
                        r_m = r_cur

                    nr_m = F.rms_norm(r_m, (d,), None, EPS)
                    act_m = [u for u in range(M) if ly.mlp[u].any()]
                    Wg_m = _to_like(ly.mlp[act_m, 0], nr_m)
                    Wu_m = _to_like(ly.mlp[act_m, 1], nr_m)
                    Wd_act = _to_like(ly.mlp[act_m, 2], nr_m)
                    g_m_3d = F.silu(nr_m @ Wg_m.T)
                    u_m_3d = nr_m @ Wu_m.T
                    act_m_3d = g_m_3d * u_m_3d
                    mlp_write_cur = act_m_3d @ Wd_act

                    if len(act_m) > 1:
                        g_acts = g_m_3d.reshape(-1, len(act_m))
                        u_acts = u_m_3d.reshape(-1, len(act_m))
                        us = ly.mlp[act_m, 1].astype(np.float64)
                        ws = ly.mlp[act_m, 2].astype(np.float64)
                        m_cands = _find_bilinear_pair_merges(g_acts, u_acts, us, ws, act_m, max_err=0.35)
                        disjoint_m: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                        touched_m: set[int] = set()
                        for item in m_cands:
                            _, c1, c2, _, _ = item
                            if c1 not in touched_m and c2 not in touched_m:
                                disjoint_m.append(item)
                                touched_m.add(c1)
                                touched_m.add(c2)

                        if disjoint_m:
                            act_pos = {u: idx for idx, u in enumerate(act_m)}

                            def _eval_mlp_write_3d(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                                mw_eff = cand_mw if inj_m_3d is None else (cand_mw + inj_m_3d)
                                if use_br:
                                    assert br_partial_cur is not None
                                    cand_cp = br_partial_cur + mw_eff
                                    if closes_l:
                                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                                return ev.check_from_resid(r_m + mw_eff, next_site_m, frac=frac)

                            def _try_mlp_batch(batch):
                                old_pos = [act_pos[u] for _, c1, c2, _, _ in batch for u in (c1, c2)]
                                old_w = _to_like(
                                    np.stack([ly.mlp[u, 2] for _, c1, c2, _, _ in batch for u in (c1, c2)], axis=0),
                                    nr_m,
                                )
                                old_write = act_m_3d[..., old_pos] @ old_w
                                g_c1 = g_m_3d[..., [act_pos[c1] for _, c1, _, _, _ in batch]]
                                U_new = _to_like(np.stack([u_new.astype(np.float32) for _, _, _, u_new, _ in batch], axis=0), nr_m)
                                W_new = _to_like(np.stack([w_new.astype(np.float32) for _, _, _, _, w_new in batch], axis=0), nr_m)
                                new_write = (g_c1 * (nr_m @ U_new.T)) @ W_new
                                mw_cand = mlp_write_cur + (new_write - old_write)
                                ok_b, res_b = _eval_mlp_write_3d(mw_cand)
                                return (res_b, mw_cand, ev._last_metrics) if ok_b else None

                            def _commit_mlp(batch, res_tup):
                                nonlocal out, ly, mlp_write_cur, dirty_resid
                                res_b, mw_cand, met_b = res_tup
                                cand = out.copy(layers={l}, copy_io=False)
                                for _, c1, c2, u_new, w_new in batch:
                                    cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                                    cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                                    cand.layers[l].mlp[c2] = 0.0
                                out = cand
                                ly = out.layers[l]
                                mlp_write_cur = mw_cand
                                dirty_resid = True
                                _accept_delta(out, res_b, met_b, l, site_m, "mlp")

                            acc_m = _batch_accept_prefix(disjoint_m, _try_mlp_batch)
                            if acc_m is not None:
                                _commit_mlp(*acc_m)
                            elif len(disjoint_m) <= 4:
                                for item in disjoint_m:
                                    res_1 = _try_mlp_batch([item])
                                    if res_1 is not None:
                                        _commit_mlp([item], res_1)

                    mw_step_3d = mlp_write_cur if inj_m_3d is None else (mlp_write_cur + inj_m_3d)
                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mw_step_3d
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mw_step_3d
            continue

        # Fallback path for custom non-_BoundOk callables
        if ly.mixer == "btga":
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            A_l = run.layers[l]["A"]

            for h in range(H):
                act = [u for u in range(D) if ly.ov[h, u].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                Wv = _to_like(ly.ov[h, act, 1], nr_a)
                g_3d = torch.sigmoid(nr_a[:, at] @ Wg.T)
                g_acts = g_3d.reshape(-1, len(act))
                v_acts = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(act))
                vs = ly.ov[h, act, 1].astype(np.float64)
                ws = ly.ov[h, act, 2].astype(np.float64)
                cands = _find_bilinear_pair_merges(g_acts, v_acts, vs, ws, act, max_err=0.35)
                disjoint: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                touched: set[int] = set()
                for item in cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched and c2 not in touched:
                        disjoint.append(item)
                        touched.add(c1)
                        touched.add(c2)
                if not disjoint:
                    continue
                if len(disjoint) <= 16:
                    for _, c1, c2, v_new, w_new in disjoint:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                        cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, v_new, w_new in disjoint[:mid_o]:
                            cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            best_o = cand
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

            for h in range(H):
                act_k = [u for u in range(D) if ly.k[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                touched_k: set[int] = set()
                for _, j1, j2, bk in k_cands:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sk = math.sqrt(1.0 + bk * bk)
                    c_ly.k[h, j1] = (c_ly.k[h, j1].astype(np.float64) * sk).astype(np.float32)
                    for qi in range(D):
                        if c_ly.q[h, qi].any():
                            c_ly.B[h, qi, j1] = np.float32((float(c_ly.B[h, qi, j1]) + bk * float(c_ly.B[h, qi, j2])) / sk)
                            c_ly.B[h, qi, j2] = 0.0
                    c_ly.k[h, j2] = 0.0
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_k.add(j1)
                        touched_k.add(j2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        for qi in range(D):
                            if b_ly.q[h, qi].any():
                                b_ly.B[h, qi, j1] = np.float32(float(b_ly.B[h, qi, j1]) + bk * float(b_ly.B[h, qi, j2]))
                        keep_k = [u for u in range(D) if b_ly.k[h, u].any() and u != j2]
                        for comp in (True, False):
                            cand = _prune_k_head(base, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_k.add(j1)
                                touched_k.add(j2)
                                accepted = True
                                break

            for h in range(H):
                act_q = [u for u in range(D) if ly.q[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q))
                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sq = math.sqrt(1.0 + aq * aq)
                    row_comb = (
                        float(c_ly.gamma[h, i1]) * c_ly.B[h, i1].astype(np.float64)
                        + aq * float(c_ly.gamma[h, i2]) * c_ly.B[h, i2].astype(np.float64)
                    )
                    c_ly.q[h, i1] = (c_ly.q[h, i1].astype(np.float64) * sq).astype(np.float32)
                    c_ly.B[h, i1] = row_comb.astype(np.float32)
                    c_ly.gamma[h, i1] = np.float32(1.0 / sq)
                    _zero_q_unit(c_ly, h, i2)
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_q.add(i1)
                        touched_q.add(i2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        row_comb = (
                            float(b_ly.gamma[h, i1]) * b_ly.B[h, i1].astype(np.float64)
                            + aq * float(b_ly.gamma[h, i2]) * b_ly.B[h, i2].astype(np.float64)
                        )
                        b_ly.B[h, i1] = row_comb.astype(np.float32)
                        b_ly.gamma[h, i1] = np.float32(1.0)
                        keep_q = [u for u in range(D) if b_ly.q[h, u].any() and u != i2]
                        for comp in (True, False):
                            cand = _prune_q_head(base, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_q.add(i1)
                                touched_q.add(i2)
                                accepted = True
                                break
        else:
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qc = _to_like(ly.q_conv[h, act_q], nr_a)
                q_pre = _causal_depthwise_conv(nr_a @ Wq.T, qc)[:, at]
                qs = F.silu(q_pre).reshape(-1, len(act_q))
                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    sq = math.sqrt(1.0 + aq * aq)
                    scales = (sq, 1.0) if abs(sq - 1.0) >= 1e-3 else (sq,)
                    for scale_q in scales:
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        row_comb = (
                            c_ly.B[h, i1].astype(np.float64)
                            + aq * c_ly.B[h, i2].astype(np.float64)
                        ) / scale_q
                        if scale_q != 1.0:
                            c_ly.q_conv[h, i1] = (c_ly.q_conv[h, i1].astype(np.float64) * scale_q).astype(np.float32)
                        c_ly.B[h, i1] = row_comb.astype(np.float32)
                        _zero_q_unit(c_ly, h, i2)
                        _cleanup_dead_kq(c_ly, h)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            touched_q.add(i1)
                            touched_q.add(i2)
                            break

            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            o_l = run.layers[l]["o"]
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act))
                o_acts = o_l[:, :, h, act].reshape(-1, len(act))
                ws = ly.ov[h, act, 2].astype(np.float64)
                cands = _find_shared_write_merges(g_acts, o_acts, ws, act, max_err=0.35)
                disjoint_o: list[tuple[float, int, int, np.ndarray]] = []
                touched_o: set[int] = set()
                for item in cands:
                    _, c1, c2, _ = item
                    if c1 not in touched_o and c2 not in touched_o:
                        disjoint_o.append(item)
                        touched_o.add(c1)
                        touched_o.add(c2)
                if len(disjoint_o) <= 16:
                    for _, c1, c2, w_new in disjoint_o:
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu != c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                break
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint_o), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        drop_c2 = {c2 for _, _, c2, _ in disjoint_o[:mid_o]}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu not in drop_c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, c1, _, w_new in disjoint_o[:mid_o]:
                            base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        accepted_o = None
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted_o = cand
                                break
                        if accepted_o is not None:
                            best_o = accepted_o
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

        ly = out.layers[l]
        if M > 1 and ly.mlp.any():
            act_m = [u for u in range(M) if ly.mlp[u].any()]
            if len(act_m) > 1:
                site_m = f"L{l} mlp"
                run = _get_run(ok_fn, out, x, resid_site=site_m)
                nr_m = _norm_resid(run, site_m)
                Wg_m = _to_like(ly.mlp[act_m, 0], nr_m)
                Wu_m = _to_like(ly.mlp[act_m, 1], nr_m)
                g_m_3d = F.silu(nr_m @ Wg_m.T)
                u_m_3d = nr_m @ Wu_m.T
                g_acts = g_m_3d.reshape(-1, len(act_m))
                u_acts = u_m_3d.reshape(-1, len(act_m))
                us = ly.mlp[act_m, 1].astype(np.float64)
                ws = ly.mlp[act_m, 2].astype(np.float64)
                m_cands = _find_bilinear_pair_merges(g_acts, u_acts, us, ws, act_m, max_err=0.35)
                disjoint_m = []
                touched_m: set[int] = set()
                for item in m_cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched_m and c2 not in touched_m:
                        disjoint_m.append(item)
                        touched_m.add(c1)
                        touched_m.add(c2)
                if not disjoint_m:
                    continue
                if len(disjoint_m) <= 16:
                    for _, c1, c2, u_new, w_new in disjoint_m:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                        cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                else:
                    lo_m, hi_m, best_m = 1, len(disjoint_m), None
                    while lo_m <= hi_m:
                        mid_m = (lo_m + hi_m) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, u_new, w_new in disjoint_m[:mid_m]:
                            cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                            cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            best_m = cand
                            lo_m = mid_m + 1
                        else:
                            hi_m = mid_m - 1
                    if best_m is not None:
                        out = best_m
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    # Flush deferred cur_prep invalidation BEFORE Extended Stage 3d so `_get_run` and `_ok`
    # see the exact post-merge weights from the main loop above (prevents stale cur_prep!).
    if ev is not None and out is not init_out:
        ev.cur_prep = None

    # Extended Stage 3d passes: (1) bGDN K pair merging (folding B_h columns),
    # (2) cross-head collinear OV merging (both bTGA and bGDN, incl. constant-v OV-as-MLP pairs).
    need_ext_3d = any(
        (layer_set is None or l in layer_set)
        and _mixer_alive(ly)
        and (
            int(ly.ov[:, :, 2].any(axis=-1).sum()) >= 2
            or (ly.mixer == "bgdn" and any(int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum()) >= 2 for h in range(ly.heads)))
        )
        for l, ly in enumerate(out.layers)
    )
    if need_ext_3d:
        run = _get_run(ok_fn, out, x)
    for l, ly in (enumerate(out.layers) if need_ext_3d else ()):
        if (layer_set is not None and l not in layer_set) or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        layer_k_changed = False

        # (1) bGDN K pair merging (folding column B_h[:, j2] into B_h[:, j1])
        if ly.mixer == "bgdn":
            nr_a = _norm_resid(run, site_a)
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    continue
                ly = out.layers[l]
                act_k = [u for u in range(D) if ly.k[h, u].any() and ly.k_conv[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                kc = _to_like(ly.k_conv[h, act_k], nr_a)
                k_pre = _causal_depthwise_conv(nr_a @ Wk.T, kc)
                ks = F.silu(k_pre).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                touched_k: set[int] = set()
                for _, j1, j2, ak in k_cands[:16]:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    sk = math.sqrt(1.0 + ak * ak)
                    scales = (sk, 1.0) if abs(sk - 1.0) >= 1e-3 else (sk,)
                    for scale_k in scales:
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        col_comb = (
                            c_ly.B[h, :, j1].astype(np.float64)
                            + ak * c_ly.B[h, :, j2].astype(np.float64)
                        ) / scale_k
                        if scale_k != 1.0:
                            c_ly.k_conv[h, j1] = (c_ly.k_conv[h, j1].astype(np.float64) * scale_k).astype(np.float32)
                        c_ly.B[h, :, j1] = col_comb.astype(np.float32)
                        _zero_k_unit(c_ly, h, j2)
                        _cleanup_dead_kq(c_ly, h)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            touched_k.add(j1)
                            touched_k.add(j2)
                            layer_k_changed = True
                            break

        if layer_k_changed:
            run = _get_run(ok_fn, out, x)

        # (2) Collinear OV merging across ALL live OV units in layer l (within-head & cross-head;
        # works at LM scale by capping tested pairs per layer instead of skipping > 64 units!)
        ly = out.layers[l]
        layer_ov_changed = False
        if "ov" in run.layers[l]:
            ov_all = run.layers[l]["ov"]
            live_units = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any()
            ]
            if len(live_units) >= 2:
                flat_idx = [h * D + u for h, u in live_units]
                acts_ov = ov_all[..., flat_idx].reshape(-1, len(live_units))
                ov_cands = _find_linear_pair_merges(acts_ov, list(range(len(live_units))), max_err=0.12)
                touched_u: set[int] = set()
                tested_ov = 0
                for _, idx1, idx2, alpha_ov in ov_cands:
                    if idx1 in touched_u or idx2 in touched_u:
                        continue
                    if tested_ov >= 16:
                        break
                    h1, u1 = live_units[idx1]
                    h2, u2 = live_units[idx2]
                    if not out.layers[l].ov[h1, u1, 2].any() or not out.layers[l].ov[h2, u2, 2].any():
                        continue
                    tested_ov += 1
                    if ly.mixer == "btga":
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h1, u1, 2] = (
                            cand.layers[l].ov[h1, u1, 2].astype(np.float64)
                            + alpha_ov * cand.layers[l].ov[h2, u2, 2].astype(np.float64)
                        ).astype(np.float32)
                        _zero_ov_unit(cand.layers[l], h2, u2)
                        if not _head_alive(cand.layers[l], h2):
                            _zero_head(cand.layers[l], h2)
                    else:
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h2 or uu != u2)
                            and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                        }
                        if h1 == h2:
                            base_m = out.copy(layers={l}, copy_io=False)
                            base_m.layers[l].ov[h1, u1, 2] = (
                                base_m.layers[l].ov[h1, u1, 2].astype(np.float64)
                                + alpha_ov * base_m.layers[l].ov[h2, u2, 2].astype(np.float64)
                            ).astype(np.float32)
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov)
                        else:
                            cand = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                            cand.layers[l].ov[h1, u1, 2] = (
                                cand.layers[l].ov[h1, u1, 2].astype(np.float64)
                                + alpha_ov * out.layers[l].ov[h2, u2, 2].astype(np.float64)
                            ).astype(np.float32)
                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        touched_u.add(idx1)
                        touched_u.add(idx2)
                        layer_ov_changed = True
        if layer_ov_changed and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    if ev is not None and out is not init_out:
        ev.cur_prep = None
    return _finalize_stage_gauge(lst, out, init_out)

