"""Stage 3c twin-head merging and Stage 3d functional unit-pair merging."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from sprout.diagnostics import excess_kurtosis, random_orthogonal
from sprout.gdn_ops import (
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

from ...analysis.relp import HALF_RULE_BETA, relp_attribution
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
from .eval import (
    _BoundOk,
    _FastEval,
    _accept,
    _accept_split_batch,
    _get_layer_attn_cache,
    _get_run,
    _init_resid_0,
    _np32,
    _np64,
    _ok,
    _route_br_sublayer,
    _silu_f32,
    _step_attn_sublayer,
    _step_skipped_layer_resid,
    _to_like,
)
from .gauge import (
    _basis_is_unprivileged,
    _cleanup_dead_kq,
    _diagonalize_B_head,
    _eye_row,
    _finalize_stage_gauge,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _prune_k_head,
    _prune_q_head,
    _site_constant_slot,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
)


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
    Runs `G.T @ G` in FP32 on GPU/MPS to avoid copying large `[N, M]` matrices or stalling on FP64.
    When > 4096 pairs pass, reserves up to half the budget (2048) for genuinely varying-gate pairs
    (spilling unused slots to the other side) so constant-open units can never starve gated pairs."""
    budget = 4096
    half_budget = 2048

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
        if iu_p.numel() > budget:
            g_mu = G_t.mean(dim=0).abs()
            g_sd = G_t.std(dim=0, unbiased=False)
            is_const = g_sd < 0.05 * g_mu
            con_m = is_const[iu_p] & is_const[ju_p]
            var_idx = (~con_m).nonzero(as_tuple=False).squeeze(-1)
            con_idx = con_m.nonzero(as_tuple=False).squeeze(-1)
            n_var, n_con = int(var_idx.numel()), int(con_idx.numel())
            k_var = min(n_var, max(half_budget, budget - n_con))
            k_con = min(n_con, budget - k_var)
            chosen: list[torch.Tensor] = []
            if k_var > 0:
                if n_var > k_var:
                    top_v = torch.topk(r_p.index_select(0, var_idx), k_var, largest=False).indices
                    chosen.append(var_idx.index_select(0, top_v))
                else:
                    chosen.append(var_idx)
            if k_con > 0:
                if n_con > k_con:
                    top_c = torch.topk(r_p.index_select(0, con_idx), k_con, largest=False).indices
                    chosen.append(con_idx.index_select(0, top_c))
                else:
                    chosen.append(con_idx)
            sel = torch.cat(chosen, dim=0)
            iu_p, ju_p, a_p = iu_p.index_select(0, sel), ju_p.index_select(0, sel), a_p.index_select(0, sel)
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
    if len(pass_idx) > budget:
        g_mu = np.abs(G.mean(axis=0))
        g_sd = G.std(axis=0)
        is_const = g_sd < 0.05 * g_mu
        con_m = is_const[iu_k[pass_idx]] & is_const[ju_k[pass_idx]]
        var_pos = np.flatnonzero(~con_m)
        con_pos = np.flatnonzero(con_m)
        n_var, n_con = len(var_pos), len(con_pos)
        k_var = min(n_var, max(half_budget, budget - n_con))
        k_con = min(n_con, budget - k_var)
        parts: list[np.ndarray] = []
        if k_var > 0:
            if n_var > k_var:
                r_var = res_sq[pass_idx[var_pos]]
                top_v = np.argpartition(r_var, k_var)[:k_var]
                parts.append(pass_idx[var_pos[top_v]])
            else:
                parts.append(pass_idx[var_pos])
        if k_con > 0:
            if n_con > k_con:
                r_con = res_sq[pass_idx[con_pos]]
                top_c = np.argpartition(r_con, k_con)[:k_con]
                parts.append(pass_idx[con_pos[top_c]])
            else:
                parts.append(pass_idx[con_pos])
        pass_idx = np.concatenate(parts)
    return iu_k[pass_idx], ju_k[pass_idx], alpha_k[pass_idx]


def _orient_pair_indices(
    iu_p: np.ndarray,
    ju_p: np.ndarray,
    prefer_keep_key: list[tuple] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient candidate pairs `(iu_p, ju_p)` so the unit with smaller `prefer_keep_key` is kept."""
    if prefer_keep_key is None or len(iu_p) == 0:
        return iu_p, ju_p
    if isinstance(prefer_keep_key, np.ndarray):
        swap = prefer_keep_key[ju_p] < prefer_keep_key[iu_p]
    elif len(iu_p) > len(prefer_keep_key):
        order = sorted(range(len(prefer_keep_key)), key=prefer_keep_key.__getitem__)
        ranks = np.empty(len(prefer_keep_key), dtype=np.int64)
        r = 0
        prev = prefer_keep_key[order[0]]
        for idx in order:
            cur = prefer_keep_key[idx]
            if prev < cur:
                r += 1
                prev = cur
            ranks[idx] = r
        swap = ranks[ju_p] < ranks[iu_p]
    else:
        swap = np.fromiter(
            (prefer_keep_key[int(j)] < prefer_keep_key[int(i)] for i, j in zip(iu_p, ju_p)),
            dtype=bool,
            count=len(iu_p),
        )
    if swap.any():
        iu_o = iu_p.copy()
        ju_o = ju_p.copy()
        iu_o[swap], ju_o[swap] = ju_p[swap], iu_p[swap]
        return iu_o, ju_o
    return iu_p, ju_p


def _find_bilinear_pair_merges(
    g_acts: torch.Tensor | np.ndarray,
    v_acts: torch.Tensor | np.ndarray,
    vs: np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
    prefer_keep_key: list[tuple] | np.ndarray | None = None,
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
    iu_p, ju_p = _orient_pair_indices(iu_p, ju_p, prefer_keep_key)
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
        packed = torch.stack(
            (
                surv.to(torch.float32),
                best_err.index_select(0, surv),
                use_b.index_select(0, surv).to(torch.float32),
                torch.where(use_b, c_b, c_a).index_select(0, surv),
            ),
            dim=1,
        ).cpu().tolist()

        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for p_kf, err_v, is_b_f, coef_v in packed:
            p_k = int(p_kf)
            i, j = int(iu_p[p_k]), int(ju_p[p_k])
            if is_b_f > 0.5:
                cands.append((float(err_v), act_ids[i], act_ids[j], vs[i] + float(coef_v) * vs[j], ws[i]))
            else:
                cands.append((float(err_v), act_ids[i], act_ids[j], vs[i], ws[i] + float(coef_v) * ws[j]))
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
        packed = torch.stack(
            (
                si.to(torch.float32),
                sj.to(torch.float32),
                best_err[si, sj],
                use_b[si, sj].to(torch.float32),
                torch.where(use_b, c_b, c_a)[si, sj],
            ),
            dim=1,
        ).cpu().tolist()
        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for i_f, j_f, err_v, is_b_f, coef_v in packed:
            i, j = int(i_f), int(j_f)
            if is_b_f > 0.5:
                cands.append((float(err_v), a1[i], a2[j], v1[i] + float(coef_v) * v2[j], w1[i]))
            else:
                cands.append((float(err_v), a1[i], a2[j], v1[i], w1[i] + float(coef_v) * w2[j]))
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
    prefer_keep_key: list[tuple] | np.ndarray | None = None,
) -> list[tuple[float, int, int, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable OV pairs in shared-write mode only (valid for
    bGDN, where `v` passes through conv+SiLU and cannot be linearly combined in weight space)."""
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    iu_p, ju_p = _orient_pair_indices(iu_p, ju_p, prefer_keep_key)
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
        packed = torch.stack(
            (
                surv.to(torch.float32),
                err_a.index_select(0, surv),
                c_a.index_select(0, surv),
            ),
            dim=1,
        ).cpu().tolist()
        cands = [
            (
                float(err_v),
                act_ids[int(iu_p[int(p_kf)])],
                act_ids[int(ju_p[int(p_kf)])],
                ws[int(iu_p[int(p_kf)])] + float(coef_v) * ws[int(ju_p[int(p_kf)])],
            )
            for p_kf, err_v, coef_v in packed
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
    prefer_keep_key: list[tuple] | np.ndarray | None = None,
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
    valid = (x_sq[iu] > 1e-20) & (x_sq[ju] > 1e-20)
    if not valid.any():
        return []
    iu_u, ju_u = iu[valid], ju[valid]
    x1s_u, x2s_u, x12_u = x_sq[iu_u], x_sq[ju_u], XX[iu_u, ju_u]
    err_sq_u = np.maximum(0.0, 1.0 - (x12_u * x12_u) / (x1s_u * x2s_u))
    pass_u = np.flatnonzero(err_sq_u < max_err * max_err + 1e-12)
    if len(pass_u) == 0:
        return []
    iu_v, ju_v = _orient_pair_indices(iu_u[pass_u], ju_u[pass_u], prefer_keep_key)
    x1s, x2s, x12 = x_sq[iu_v], x_sq[ju_v], XX[iu_v, ju_v]
    c_val = x12 / x1s
    err_sq = np.maximum(0.0, x2s - c_val * c_val * x1s) / x2s
    pass_idx = np.flatnonzero(err_sq < max_err * max_err)
    cands = [
        (math.sqrt(float(err_sq[p])), act_ids[int(iu_v[p])], act_ids[int(ju_v[p])], float(c_val[p]))
        for p in pass_idx.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


def _bgdn_head_keep_key(ly: Layer, h: int) -> tuple[int, int, int, int, int, int]:
    """Symmetric preference key for which bGDN head to keep in Case-2 head packing (smaller is better):
    1. Fewer `a_read`/`b_read` nnz,
    2. Simpler constant alpha/beta (fewer dynamic controls, `A_log == 0`, `dt_bias == 0`),
    3. More OV units,
    4. Head index tie-breaker."""
    ab_nnz = int(np.count_nonzero(ly.a_read[h])) + int(np.count_nonzero(ly.b_read[h]))
    n_dyn = int(ly.a_read[h].any()) + int(ly.b_read[h].any())
    has_alog = int(float(ly.A_log[h]) != 0.0)
    has_dtb = int(float(ly.dt_bias[h]) != 0.0)
    n_ov = int(ly.ov[h, :, 2].any(axis=-1).sum())
    return (ab_nnz, n_dyn, has_alog, has_dtb, -n_ov, h)


def _stage_merge_heads(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    tv_tol: float = 0.06,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`
    and bGDN heads:
    - bTGA:
      1. Cross-head activation-space folding of overlapping units `A`.
      2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
      3. SVD merging of constant-open unprivileged sub-bundles `B_open + C_open`.
      4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    - bGDN:
      1. Whole-head and per-unit Gram-algebra behavioral OV write folding across heads (recomputing
         writes from live `out` for exact chained folds and tracking per-head RMS scale).
      2. Symmetric compatible alpha/beta twin/packed head merging.
    """
    init_out = out = lst
    has_btga = any(
        (layer_set is None or l in layer_set)
        and ly.mixer == "btga"
        and sum(_head_alive(ly, h) for h in range(ly.heads)) >= 2
        for l, ly in enumerate(out.layers)
    )
    has_bgdn = any(
        (layer_set is None or l in layer_set)
        and ly.mixer == "bgdn"
        and sum(_head_alive(ly, h) for h in range(ly.heads)) >= 2
        for l, ly in enumerate(out.layers)
    )
    if not has_btga and not has_bgdn:
        return out
    L, d = out.n_layers, out.d

    def _head_ov_acts_dev(cur: Listing, nr_a: torch.Tensor, A_l: torch.Tensor, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = A_l[:, h]
        Wg = _to_like(ly_c.ov[h, units, 0], nr_a)
        Wv = _to_like(ly_c.ov[h, units, 1], nr_a)
        g_t = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units))
        o_t = torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units))
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_t, o_t, vs, ws

    def _open_ov_units(
        ly_c: Layer,
        nr_a_t: torch.Tensor,
        at_s: slice,
        h: int,
        site_slot: int | None,
        nr_one: float,
    ) -> tuple[list[int], list[float], list[float]]:
        D_c = ly_c.head_dim
        live_u = [u for u in range(D_c) if ly_c.ov[h, u].any()]
        if not live_u:
            return [], [], []
        Wg = _to_like(ly_c.ov[h, live_u, 0], nr_a_t)
        g_all = torch.sigmoid(nr_a_t[:, at_s] @ Wg.T).reshape(-1, len(live_u))
        g_mu = _np32(g_all.mean(0))
        g_sd = _np32(g_all.std(0, unbiased=False))
        us, mus, sds = [], [], []
        for idx, u in enumerate(live_u):
            gm, gs = float(g_mu[idx]), float(g_sd[idx])
            if (gm > 0.90 and gs < 0.03) or _is_snapped_open_gate(ly_c.ov[h, u, 0], site_slot, nr_one):
                us.append(u)
                mus.append(gm)
                sds.append(gs)
        return us, mus, sds

    for l in range(L):
        if (layer_set is not None and l not in layer_set) or out.layers[l].mixer != "btga" or not _mixer_alive(out.layers[l]):
            continue
        H, D = out.layers[l].heads, out.layers[l].head_dim
        alive = [h for h in range(H) if _head_alive(out.layers[l], h)]
        if len(alive) < 2:
            continue
        site_a = f"L{l} attn"
        run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=True)
        if "A" not in ld_l:
            del ld_l
            continue
        A_l = ld_l["A"]
        del ld_l
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        slot_info = _site_constant_slot(nr_a[:, at])
        site_slot, nr_one = slot_info if slot_info is not None else (None, 0.0)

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
            g1_t, o1_t, v1, w1 = _head_ov_acts_dev(out, nr_a, A_l, l, h1, a1)
            g2_t, o2_t, v2, w2 = _head_ov_acts_dev(out, nr_a, A_l, l, h2, a2)
            ov_pairs = _find_cross_head_bilinear_merges(
                g1_t, o1_t, v1, w1, a1,
                g2_t, o2_t, v2, w2, a2,
                max_err=0.35,
            )
            disjoint_ov_pairs: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
            seen1: set[int] = set()
            seen2: set[int] = set()
            for item in ov_pairs:
                _, u1, u2, _, _ = item
                if u1 not in seen1 and u2 not in seen2:
                    disjoint_ov_pairs.append(item)
                    seen1.add(u1)
                    seen2.add(u2)
            matched1: set[int] = set()
            matched2: set[int] = set()
            if disjoint_ov_pairs:
                def _try_xh_ov(batch, *, _l: int = l, _h1: int = h1, _h2: int = h2, _site: str = site_a):
                    c = out.copy(layers={_l}, copy_io=False)
                    c_ly = c.layers[_l]
                    for _, u1, u2, v_new, w_new in batch:
                        c_ly.ov[_h1, u1, 1] = v_new.astype(np.float32)
                        c_ly.ov[_h1, u1, 2] = w_new.astype(np.float32)
                        c_ly.ov[_h2, u2] = 0.0
                    if not _head_alive(c_ly, _h2):
                        _zero_head(c_ly, _h2)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_xh_ov(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    for _, u1, u2, _, _ in batch:
                        matched1.add(u1)
                        matched2.add(u2)

                _accept_split_batch(disjoint_ov_pairs, _try_xh_ov, _commit_xh_ov, max_evals=16)

            if not _head_alive(out.layers[l], h2):
                dead_h.add(h2)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            ly = out.layers[l]
            B_u = [u for u in range(D) if ly.ov[h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if ly.ov[h2, u].any()]
            if B_u and C_u:
                gb_t, ob_t, _, wb = _head_ov_acts_dev(out, nr_a, A_l, l, h1, B_u)
                gc_t, oc_t, _, wc = _head_ov_acts_dev(out, nr_a, A_l, l, h2, C_u)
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

            # 3. SVD-merge constant-open unprivileged sub-bundles B_open + C_open
            ly = out.layers[l]
            b_open, b_g_mu, b_g_sd = _open_ov_units(ly, nr_a, at, h1, site_slot, nr_one)
            c_open, c_g_mu, c_g_sd = _open_ov_units(ly, nr_a, at, h2, site_slot, nr_one)
            if c_open and len(b_open) + len(c_open) >= 2:
                if b_open:
                    gbo_t, obo_t, vbo, wbo = _head_ov_acts_dev(out, nr_a, A_l, l, h1, b_open)
                else:
                    gbo_t = obo_t = None
                    vbo = np.zeros((0, d))
                    wbo = np.zeros((0, d))
                gco_t, oco_t, vco, wco = _head_ov_acts_dev(out, nr_a, A_l, l, h2, c_open)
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
                        if site_slot is not None:
                            gv = np.zeros(d, dtype=np.float32)
                            gv[site_slot] = np.float32(6.0 / nr_one)
                            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                        else:
                            cand_gates = (
                                [(sd, mu, h1, u) for u, mu, sd in zip(b_open, b_g_mu, b_g_sd)]
                                + [(sd, mu, h2, u) for u, mu, sd in zip(c_open, c_g_mu, c_g_sd)]
                            )
                            _, g_eff, best_h, best_u = min(cand_gates, key=lambda t: t[0])
                            gv = ly.ov[best_h, best_u, 0].copy()
                        if abs(g_eff) >= 1e-6:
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
        del A_l, nr_a

    # bGDN head merging: (1) vectorized [D, D] Gram-algebra whole-head AND per-unit behavioral
    # write folding (recomputing writes from live `out` for exact chained folds), (2) symmetric
    # compatible alpha/beta twin/packed head merging.
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        if H <= 1:
            continue
        site_a = f"L{l} attn"
        alive_h = [h for h in range(H) if _head_alive(ly, h)]
        if len(alive_h) <= 1:
            continue
        run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
        if "ov" not in ld_l:
            del ld_l
            continue
        ov_l = ld_l["ov"]
        alpha_l = ld_l.get("alpha")
        beta_l = ld_l.get("beta")
        out_raw_e2_l = ld_l.get("out_raw_e2")
        out_raw_l = ld_l.get("out_raw")
        o_l_c1 = ld_l.get("o")
        del ld_l
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

        dev_m = ov_l.device
        ov_flat = ov_l.reshape(-1, H * D).float()
        G_ov = ov_flat.T @ ov_flat  # [H*D, H*D]
        ov_u_map: dict[int, list[int]] = {}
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

        # Precompute exact Case-1 Gram solve errors (both whole-head and per-unit) on GPU
        # with ONE CPU sync per layer!
        raw_pairs: list[tuple[int, int, torch.Tensor, int, int]] = []
        err_tensors: list[torch.Tensor] = []
        unit_err_parts: list[torch.Tensor] = []
        u_offset = 0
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
                E_mat = G_ss - G_d_s.T @ X - X.T @ G_d_s + X.T @ (G_dd @ X)
                g_uu = G_ss.diagonal()
                e_uu = E_mat.diagonal().clamp(min=0.0)
                u_err_t = torch.where(
                    g_uu > 1e-12, e_uu / g_uu.clamp_min(1e-12), torch.full_like(e_uu, 2.0)
                )
                k_s = en - st
                raw_pairs.append((dst_h, s_h, X, u_offset, u_offset + k_s))
                u_offset += k_s
                err_tensors.append((E_mat * WW_h_map[s_h]).sum() / w_ss_map[s_h])
                unit_err_parts.append(u_err_t)

        fold_cands: list[tuple[float, int, int, np.ndarray]] = []  # (err_r, dst_h, src_h, X_np)
        unit_fold_cands: list[tuple[float, int, int, int, np.ndarray]] = []  # (u_err, dst_h, src_h, u_s, x_col_np)
        if err_tensors:
            all_err_t = torch.cat([torch.stack(err_tensors).clamp_(min=0.0), torch.cat(unit_err_parts, dim=0)], dim=0)
            all_err_vals = all_err_t.cpu().tolist()
            n_head_pairs = len(err_tensors)
            head_err_vals = all_err_vals[:n_head_pairs]
            unit_err_vals = all_err_vals[n_head_pairs:]
            for (dst_h, s_h, X, u_st, u_en), err_r in zip(raw_pairs, head_err_vals):
                u_errs = unit_err_vals[u_st:u_en]
                has_head = err_r <= 0.15
                pass_cols = [col_k for col_k, ue in enumerate(u_errs) if ue <= 0.15]
                if not has_head and not pass_cols:
                    continue
                X_np = _np64(X)
                if has_head:
                    fold_cands.append((float(err_r), dst_h, s_h, X_np))
                s_units = ov_u_map[s_h]
                for col_k in pass_cols:
                    unit_fold_cands.append((float(u_errs[col_k]), dst_h, s_h, s_units[col_k], X_np[:, col_k].copy()))
        fold_cands.sort(key=lambda t: t[0])

        dead_bgdn: set[int] = set()
        layer_merged = False
        # 1a. Whole-head folding via non-conflicting split-batch waves (recomputing C_np from live `out`!)
        tried_head_folds: set[tuple[int, int]] = set()
        rem_budget_1a = 24
        for _wave in range(3):
            if rem_budget_1a <= 0:
                break
            wave_cands: list[tuple[float, int, int, np.ndarray]] = []
            wave_srcs: set[int] = set()
            wave_dsts: set[int] = set()
            for item in fold_cands:
                _, dst_h, src_h, _ = item
                if dst_h in dead_bgdn or src_h in dead_bgdn or (dst_h, src_h) in tried_head_folds:
                    continue
                if not _head_alive(out.layers[l], dst_h) or not _head_alive(out.layers[l], src_h):
                    continue
                if src_h in wave_srcs or src_h in wave_dsts or dst_h in wave_srcs:
                    continue
                wave_cands.append(item)
                wave_srcs.add(src_h)
                wave_dsts.add(dst_h)
            if not wave_cands:
                break
            for _, dst_h, src_h, _ in wave_cands:
                tried_head_folds.add((dst_h, src_h))

            def _try_head_fold(batch, *, _l: int = l, _site: str = site_a):
                ly_cur = out.layers[_l]
                live_b = [
                    it
                    for it in batch
                    if it[1] not in dead_bgdn
                    and it[2] not in dead_bgdn
                    and _head_alive(ly_cur, it[1])
                    and _head_alive(ly_cur, it[2])
                ]
                if not live_b:
                    return None
                cand = out.copy(layers={_l}, copy_io=False)
                c_ly = cand.layers[_l]
                dst_deltas: dict[int, np.ndarray] = {}
                for _, dst_h, src_h, X_np in live_b:
                    live_Wo_src = ly_cur.ov[src_h, ov_u_map[src_h], 2].astype(np.float64)
                    C_np = X_np @ live_Wo_src
                    if dst_h in dst_deltas:
                        dst_deltas[dst_h] += C_np
                    else:
                        dst_deltas[dst_h] = C_np
                    _zero_head(c_ly, src_h)
                for dst_h, C_sum in dst_deltas.items():
                    ov_d = ov_u_map[dst_h]
                    c_ly.ov[dst_h, ov_d, 2] = (
                        c_ly.ov[dst_h, ov_d, 2].astype(np.float64) + C_sum
                    ).astype(np.float32)
                return cand if _ok(ok_fn, cand, start_site=_site, edit_layer=_l) else None

            def _commit_head_fold(batch, cand, *, _l: int = l, _site: str = site_a):
                nonlocal out, layer_merged
                out = cand
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                for _, _, src_h, _ in batch:
                    dead_bgdn.add(src_h)
                layer_merged = True

            wave_evals = min(rem_budget_1a, 16)
            n_acc_1a = _accept_split_batch(wave_cands, _try_head_fold, _commit_head_fold, max_evals=wave_evals)
            rem_budget_1a -= wave_evals
            if n_acc_1a == 0:
                break

        # 1b. Unit-level cross-head OV folding for surviving heads (precomputed CPU o_sq + split-batch)
        any_unit_folded = False
        if unit_fold_cands:
            unit_fold_cands.sort(key=lambda t: t[0])
            head_rms_scale = np.ones(H, dtype=np.float64)
            o_sq_ch_np = (
                _np64(o_l_c1.float().square().mean(dim=(0, 1)) * (1.0 / D))
                if o_l_c1 is not None
                else None
            )
            best_unit_cands: list[tuple[float, int, int, int, np.ndarray]] = []
            seen_src_u: set[tuple[int, int]] = set()
            batch_src_hs: set[int] = set()
            batch_dst_hs: set[int] = set()
            for item in unit_fold_cands:
                _, dst_h, src_h, u_s, _ = item
                if dst_h == src_h or dst_h in dead_bgdn or src_h in dead_bgdn:
                    continue
                if (src_h, u_s) in seen_src_u:
                    continue
                if not _head_alive(out.layers[l], dst_h) or not out.layers[l].ov[src_h, u_s, 2].any():
                    continue
                if dst_h in batch_src_hs or src_h in batch_dst_hs:
                    continue
                best_unit_cands.append(item)
                seen_src_u.add((src_h, u_s))
                batch_src_hs.add(src_h)
                batch_dst_hs.add(dst_h)

            if best_unit_cands:
                def _try_unit_fold(batch, *, _l: int = l, _site: str = site_a):
                    ly_cur = out.layers[_l]
                    live_b = [
                        it
                        for it in batch
                        if it[1] not in dead_bgdn
                        and it[2] not in dead_bgdn
                        and _head_alive(ly_cur, it[1])
                        and ly_cur.ov[it[2], it[3], 2].any()
                    ]
                    if not live_b:
                        return None
                    drop_by_h: dict[int, set[int]] = {}
                    dst_deltas: dict[int, np.ndarray] = {}
                    for _, dst_h, src_h, u_s, x_col_np in live_b:
                        drop_by_h.setdefault(src_h, set()).add(u_s)
                        scale_u = head_rms_scale[dst_h] / head_rms_scale[src_h]
                        c_mat = np.outer(x_col_np * scale_u, ly_cur.ov[src_h, u_s, 2].astype(np.float64))
                        if dst_h in dst_deltas:
                            dst_deltas[dst_h] += c_mat
                        else:
                            dst_deltas[dst_h] = c_mat

                    ratios_h: dict[int, float] = {}
                    kept_by_h: dict[int, list[int]] = {}
                    for src_h, drop_us in drop_by_h.items():
                        was_live_s = [
                            u for u in range(D) if ly_cur.ov[src_h, u].any() or ly_cur.v_conv[src_h, u].any()
                        ]
                        kept_s = [u for u in was_live_s if u not in drop_us]
                        kept_by_h[src_h] = kept_s
                        if kept_s and o_sq_ch_np is not None:
                            tot_s = float(o_sq_ch_np[src_h, was_live_s].sum())
                            kept_e_s = float(o_sq_ch_np[src_h, kept_s].sum())
                            ratios_h[src_h] = math.sqrt((kept_e_s + EPS) / (tot_s + EPS))
                        else:
                            ratios_h[src_h] = 1.0

                    need_uncomp = any(abs(r - 1.0) >= 1e-3 for h_s, r in ratios_h.items() if kept_by_h[h_s])
                    for comp in ((True, False) if need_uncomp else (True,)):
                        cand = out.copy(layers={_l}, copy_io=False)
                        c_ly = cand.layers[_l]
                        for src_h, drop_us in drop_by_h.items():
                            for u_s in drop_us:
                                c_ly.ov[src_h, u_s] = 0.0
                                c_ly.v_conv[src_h, u_s] = 0.0
                            if not _head_alive(c_ly, src_h):
                                _zero_head(c_ly, src_h)
                            elif comp and ratios_h[src_h] != 1.0 and kept_by_h[src_h]:
                                ks = kept_by_h[src_h]
                                c_ly.ov[src_h, ks, 2] = (
                                    c_ly.ov[src_h, ks, 2].astype(np.float64) * ratios_h[src_h]
                                ).astype(np.float32)
                        for dst_h, delta_mat in dst_deltas.items():
                            ov_d = ov_u_map[dst_h]
                            c_ly.ov[dst_h, ov_d, 2] = (
                                c_ly.ov[dst_h, ov_d, 2].astype(np.float64) + delta_mat
                            ).astype(np.float32)
                        if _ok(ok_fn, cand, start_site=_site, edit_layer=_l):
                            return (cand, ratios_h, drop_by_h)
                    return None

                def _commit_unit_fold(batch, res, *, _l: int = l, _site: str = site_a):
                    nonlocal out, layer_merged, any_unit_folded
                    cand, ratios_h, drop_by_h = res
                    out = cand
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    layer_merged = True
                    any_unit_folded = True
                    for src_h in drop_by_h:
                        if not _head_alive(out.layers[_l], src_h):
                            dead_bgdn.add(src_h)
                        else:
                            head_rms_scale[src_h] *= ratios_h[src_h]

                _accept_split_batch(best_unit_cands, _try_unit_fold, _commit_unit_fold, max_evals=24)

        if any_unit_folded:
            run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
            out_raw_e2_l = ld_l.get("out_raw_e2")
            out_raw_l = ld_l.get("out_raw")
            del ld_l
            oraw_e2 = {}
            ly_cur = out.layers[l]
            for h_i in alive_h:
                if h_i in dead_bgdn or not _head_alive(ly_cur, h_i):
                    continue
                if out_raw_e2_l is not None:
                    oraw_e2[h_i] = out_raw_e2_l[:, :, h_i].float()
                elif out_raw_l is not None:
                    v_u = [u for u in range(D) if ly_cur.ov[h_i, u, 1].any() and ly_cur.v_conv[h_i, u].any()]
                    if v_u:
                        oraw_e2[h_i] = out_raw_l[:, :, h_i, v_u].float().square().sum(dim=-1)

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
            pack_pairs: list[tuple[float, int, int]] = []
            for i_h, ha in enumerate(alive_h):
                if ha in dead_bgdn or not _head_alive(out.layers[l], ha):
                    continue
                for hb in alive_h[i_h + 1 :]:
                    if hb in dead_bgdn or not _head_alive(out.layers[l], hb):
                        continue
                    da_v, db_v = float(da_mat[ha, hb]), float(db_mat[ha, hb])
                    if da_v < 0.08 and db_v < 0.15:
                        pack_pairs.append((da_v + db_v, ha, hb))
            pack_pairs.sort(key=lambda t: t[0])
            if len(pack_pairs) > 32:
                pack_pairs = pack_pairs[:32]

            for _, ha, hb in pack_pairs:
                if ha in dead_bgdn or hb in dead_bgdn:
                    continue
                ly = out.layers[l]
                if not _head_alive(ly, ha) or not _head_alive(ly, hb):
                    continue
                # Choose which head to keep symmetrically (fewer a_read/b_read nnz, simpler const
                # alpha/beta, more OV units) instead of always keeping the lower index!
                if _bgdn_head_keep_key(ly, hb) < _bgdn_head_keep_key(ly, ha):
                    h1, h2 = hb, ha
                else:
                    h1, h2 = ha, hb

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
                trials_2a = (
                    ((so1, so2), (so1, -so2), (1.0, 1.0), (1.0, -1.0))
                    if (abs(so1 - 1.0) > 1e-3 or abs(so2 - 1.0) > 1e-3)
                    else ((1.0, 1.0), (1.0, -1.0))
                )
                for wo1_s, wo2_s in trials_2a:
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
        del ov_l, ov_flat, G_ov, alpha_l, beta_l, out_raw_e2_l, out_raw_l, o_l_c1, nr_a

    return _finalize_stage_gauge(lst, out, init_out, ok_fn=ok_fn)


def _stage_merge_units(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    scores: dict[str, np.ndarray] | None = None,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3d: Activation-space functional merging of:
    - within-head bTGA OV pairs,
    - within-head bTGA K pairs (folding column `B_h[:, j2]` into `B_h[:, j1]`),
    - within-head bTGA Q pairs (folding row `gamma[i2] * B_h[i2, :]` into `gamma[i1] * B_h[i1, :]`),
    - within-head bGDN Q pairs (zero-recurrence WY fast path) & shared-write bGDN OV pairs
      (cached `out_raw` + `RMSNorm_D` fast path),
    - within-layer MLP pairs (all architectures),
    - extended within-head bGDN K pairs and cross-head collinear OV pairs.

    When `scores` (RelP attributions) is provided, candidate pairs are ranked by RelP-weighted
    error `err * (relp_u1 + relp_u2)` (tie-breaking by `err`). All pools use `_accept_split_batch`
    so a single sensitive pair never blocks clean duplicates.
    """
    init_out = out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    if L == 0:
        return lst
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    low_prec = (ev is not None) and (ev.dtype in (torch.bfloat16, torch.float16))
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_base = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    def _pair_rank_head(kind: str, l_i: int, h_i: int, u1: int, u2: int, err_v: float) -> tuple[float, float]:
        if scores is not None and kind in scores:
            sc_arr = scores[kind]
            if l_i < sc_arr.shape[0] and h_i < sc_arr.shape[1] and u1 < sc_arr.shape[2] and u2 < sc_arr.shape[2]:
                r_sum = float(sc_arr[l_i, h_i, u1]) + float(sc_arr[l_i, h_i, u2])
                return (err_v * r_sum, err_v)
        return (err_v, err_v)

    def _pair_rank_cross_ov(l_i: int, h1: int, u1: int, h2: int, u2: int, err_v: float) -> tuple[float, float]:
        if scores is not None and "ov" in scores:
            sc_arr = scores["ov"]
            if (
                l_i < sc_arr.shape[0]
                and h1 < sc_arr.shape[1]
                and h2 < sc_arr.shape[1]
                and u1 < sc_arr.shape[2]
                and u2 < sc_arr.shape[2]
            ):
                r_sum = float(sc_arr[l_i, h1, u1]) + float(sc_arr[l_i, h2, u2])
                return (err_v * r_sum, err_v)
        return (err_v, err_v)

    def _pair_rank_mlp(l_i: int, u1: int, u2: int, err_v: float) -> tuple[float, float]:
        if scores is not None and "mlp" in scores:
            sc_arr = scores["mlp"]
            if l_i < sc_arr.shape[0] and u1 < sc_arr.shape[1] and u2 < sc_arr.shape[1]:
                r_sum = float(sc_arr[l_i, u1]) + float(sc_arr[l_i, u2])
                return (err_v * r_sum, err_v)
        return (err_v, err_v)

    dirty_parts: dict[int, str] = {}

    def _mark_dirty(l_idx: int, part: str) -> None:
        prev = dirty_parts.get(l_idx)
        if prev is None or prev == part:
            dirty_parts[l_idx] = part
        else:
            dirty_parts[l_idx] = "both"

    def _flush_dirty_prep(cur_lst: Listing) -> None:
        assert ev is not None
        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, cur_lst, logits_only=True)
            ev._io_ref = ev._io_only_ref(cur_lst, ev.cur_prep)
            dirty_parts.clear()

    def _accept_delta(
        new_out: Listing,
        res_t: torch.Tensor,
        met,
        l_idx: int,
        site: str,
        part: str,
        *,
        r_site: torch.Tensor | None = None,
        br_partial_site: torch.Tensor | None = None,
    ) -> bool:
        """Accept a Stage 3d fast-path candidate; under BF16/FP16 (`low_prec`), verify `new_out`
        against exact suffix `interpret` via `ev.check(...)` first so rounding drift can never
        commit an out-of-budget merge."""
        assert ev is not None
        if low_prec:
            _flush_dirty_prep(out)
            if not ev.check(
                new_out,
                frac=frac,
                start_site=site,
                edit_layer=l_idx,
                max_step_kl=max_step_kl_base,
                r_init=(None if use_br else r_site),
                br_init=((br_banks_cur, br_partial_site) if use_br else None),
            ):
                return False
            ev.set_current(new_out, start_site=site, edit_layer=l_idx)
            return True
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False
        ev._br_bank_cache = None
        ev._last_ok = None
        _mark_dirty(l_idx, part)
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
        return True

    if layer_set is not None and not layer_set:
        return out
    max_target_l = max(layer_set) if layer_set else (L - 1)

    run_cur: Run | None = None
    r_cur: torch.Tensor | None = None
    br_banks_cur: list[torch.Tensor] = []
    br_partial_cur: torch.Tensor | None = None
    dirty_resid = False
    if ev is not None:
        prep_init = ev.ensure_prep(out, logits_only=True)
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"] and ev.cur_cache_mode == "full":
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
            if ev.cur_run is not None and ev.cur_cache_mode != "full":
                ev.invalidate_run()
            dirty_resid = True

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
            attn_changed = False
            br_partial_a = None if opens else br_partial_cur
            pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if use_br:
                if not dirty_resid and run_cur is not None:
                    r_a = run_cur.resid[site_a]
                    if r_a.device != ev.device or r_a.dtype != ev.dtype:
                        r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_a = _route_br_sublayer(
                        br_banks_cur,
                        br_partial_a,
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
            inj_a_3d = ev._inject_post_attn(l, M, Tq_n)

            def _eval_attn_write_3d(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_3d is None else (cand_aw + inj_a_3d)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(
                            ([*br_banks_cur, cand_cp], None),
                            next_site_a,
                            frac=frac,
                            max_step_kl=max_step_kl_base,
                        )
                    return ev.check_from_br(
                        (br_banks_cur, cand_cp),
                        next_site_a,
                        frac=frac,
                        max_step_kl=max_step_kl_base,
                    )
                return ev.check_from_resid(
                    r_a[:, at] + aw_eff,
                    next_site_a,
                    frac=frac,
                    max_step_kl=max_step_kl_base,
                )

            if not _mixer_alive(ly):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            elif ly.mixer == "btga":
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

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
                    del ov_run_l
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
                    del q_n0, k_n0, q_h0, sc0, o_all0

                # 1. bTGA OV merging pooled across all live heads in layer l
                pooled_ov: list[tuple[tuple[float, float], int, int, int, np.ndarray, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    v_acts = torch.bmm(A_all[:, hi], v_all[:, :, hi, act]).reshape(-1, len(act))
                    vs = ly.ov[h, act, 1].astype(np.float64)
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    gate_nnz = np.count_nonzero(ly.ov[h, act, 0], axis=-1)
                    cands = _find_bilinear_pair_merges(
                        g_acts, v_acts, vs, ws, act, max_err=0.35, prefer_keep_key=gate_nnz
                    )
                    if scores is not None:
                        cands.sort(key=lambda t: _pair_rank_head("ov", l, h, t[1], t[2], t[0]))
                    touched: set[int] = set()
                    for err_v, c1, c2, v_new, w_new in cands:
                        if c1 not in touched and c2 not in touched:
                            pooled_ov.append((_pair_rank_head("ov", l, h, c1, c2, err_v), h, c1, c2, v_new, w_new))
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
                        nonlocal out, ly, attn_write_cur, dirty_resid, attn_changed, v_all, Wo_all
                        res_b, aw_c, met_b = res_tup
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, c2, v_new, w_new in batch:
                            cand.layers[l].ov[h_b, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c2] = 0.0
                        if not _accept_delta(
                            cand, res_b, met_b, l, site_a, "attn", r_site=r_a, br_partial_site=br_partial_a
                        ):
                            return
                        out = cand
                        ly = out.layers[l]
                        attn_write_cur = aw_c
                        dirty_resid = True
                        attn_changed = True
                        v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                        Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)

                    _accept_split_batch(pooled_ov, _try_btga_ov_batch, _commit_btga_ov)
                    del _try_btga_ov_batch, _commit_btga_ov
                del A_all, ov_all

                # Helper to evaluate bTGA K/Q merges on cached GPU tensors
                k_ch_e = _np64(k_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))
                q_ch_e = _np64(q_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))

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
                            (
                                (r_a.device.type == "cuda" and r_a.dtype in (torch.bfloat16, torch.float16))
                                or (r_a.device.type == "mps" and r_a.dtype == torch.float32)
                            )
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
                pooled_k: list[tuple[tuple[float, float], int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_k = [u for u in range(D) if ly.k[h, u].any()]
                    if len(act_k) <= 1:
                        continue
                    ks = k_silu_all[:, :, hi, act_k].reshape(-1, len(act_k))
                    k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                    if scores is not None:
                        k_cands.sort(key=lambda t: _pair_rank_head("k", l, h, t[1], t[2], t[0]))
                    touched_k: set[int] = set()
                    for err_v, j1, j2, bk in k_cands:
                        if j1 not in touched_k and j2 not in touched_k:
                            pooled_k.append((_pair_rank_head("k", l, h, j1, j2, err_v), h, j1, j2, bk))
                            touched_k.add(j1)
                            touched_k.add(j2)
                pooled_k.sort(key=lambda t: t[0])

                if pooled_k:
                    def _try_btga_k_batch(batch):
                        live_b = [it for it in batch if ly.k[it[1], it[2]].any() and ly.k[it[1], it[3]].any()]
                        if not live_b:
                            return None
                        # Mode 1: norm-preserving scale (sk = sqrt(1 + bk^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        k_s_mod = k_silu_all.clone()
                        for _, h_b, j1, j2, bk in live_b:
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
                        for _, h_b, j1, j2, bk in live_b:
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

                    def _commit_btga_k(batch, res_tup):
                        nonlocal out, ly, k_silu_all, k_ch_e, attn_write_cur, dirty_resid, attn_changed
                        cand_k, k_s_new, res_c, aw_c, met_c = res_tup
                        if not _accept_delta(
                            cand_k, res_c, met_c, l, site_a, "attn", r_site=r_a, br_partial_site=br_partial_a
                        ):
                            return
                        out = cand_k
                        ly = out.layers[l]
                        if k_s_new is not k_silu_all:
                            k_silu_all = k_s_new
                            k_ch_e = _np64(k_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))
                        attn_write_cur = aw_c
                        dirty_resid = True
                        attn_changed = True

                    _accept_split_batch(pooled_k, _try_btga_k_batch, _commit_btga_k)
                    del _try_btga_k_batch, _commit_btga_k

                # 2b. Pooled bTGA Q neuron merging across all live heads
                pooled_q: list[tuple[tuple[float, float], int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_silu_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    if scores is not None:
                        q_cands.sort(key=lambda t: _pair_rank_head("q", l, h, t[1], t[2], t[0]))
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_q.append((_pair_rank_head("q", l, h, i1, i2, err_v), h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_q.sort(key=lambda t: t[0])

                if pooled_q:
                    def _try_btga_q_batch(batch):
                        live_b = [it for it in batch if ly.q[it[1], it[2]].any() and ly.q[it[1], it[3]].any()]
                        if not live_b:
                            return None
                        # Mode 1: norm-preserving scale (sq = sqrt(1 + aq^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        q_s_mod = q_silu_all.clone()
                        for _, h_b, i1, i2, aq in live_b:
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
                        for _, h_b, i1, i2, aq in live_b:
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

                    def _commit_btga_q(batch, res_tup):
                        nonlocal out, ly, q_silu_all, q_ch_e, attn_write_cur, dirty_resid, attn_changed
                        cand_q, q_s_new, res_c, aw_c, met_c = res_tup
                        if not _accept_delta(
                            cand_q, res_c, met_c, l, site_a, "attn", r_site=r_a, br_partial_site=br_partial_a
                        ):
                            return
                        out = cand_q
                        ly = out.layers[l]
                        if q_s_new is not q_silu_all:
                            q_silu_all = q_s_new
                            q_ch_e = _np64(q_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))
                        attn_write_cur = aw_c
                        dirty_resid = True
                        attn_changed = True

                    _accept_split_batch(pooled_q, _try_btga_q_batch, _commit_btga_q)
                    del _try_btga_q_batch, _commit_btga_q
                del _eval_btga_kq_cand, nr_a, cmask, v_all, sig_g_all, q_silu_all, k_silu_all, Wo_all
            else:  # bgdn: GPU-cached zero-recurrence WY for Q merges & cached out_raw for OV merges!
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                HlD = Hl * D
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

                all_lin = nr_a @ pl_l.W_all_sub.T
                qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                raw_a_all = raw_a_all.clone()
                raw_b_all = raw_b_all.clone()
                qkv_pre = _causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub)
                del all_lin, qkv_lin
                q_pre_full, k_pre_all, v_pre_all = (t.reshape(B_n, T_n, Hl, D) for t in qkv_pre.split(HlD, dim=-1))
                q_pre_all = q_pre_full[:, at].clone()   # [B, Tq, Hl, D]; detached from qkv_pre
                # Keep float32 through BOTH SiLU and l2norm under BF16/FP16 to match `fused_qkv_conv_silu_l2norm`.
                q_act_all = F.silu(q_pre_all.float() if low_prec else q_pre_all)
                k_act_all = F.silu(k_pre_all.float() if low_prec else k_pre_all)
                v_act_raw = F.silu(v_pre_all.float() if low_prec else v_pre_all)
                v_act_all = v_act_raw.to(r_a.dtype) if v_act_raw.dtype != r_a.dtype else v_act_raw
                del qkv_pre, q_pre_full, k_pre_all, v_pre_all, v_act_raw
                sig_g_all = torch.sigmoid(nr_a[:, at] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D)
                del nr_a
                Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)  # [Hl, D, d]
                decay_all = gdn_decay(raw_a_all, pl_l.A_log_sub, pl_l.dt_bias_sub).transpose(1, 2)
                beta_all = (2.0 * torch.sigmoid(raw_b_all.to(gate_dt))).transpose(1, 2)
                k_u_all = l2norm(k_act_all, EPS).to(r_a.dtype).transpose(1, 2)
                v_h4_all = v_act_all.transpose(1, 2)
                del k_act_all, v_act_all

                # 1. Find bGDN Q merge candidates FIRST so we only pay gdn_wy_precompute when needed!
                pooled_gq: list[tuple[tuple[float, float], int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_act_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    if scores is not None:
                        q_cands.sort(key=lambda t: _pair_rank_head("q", l, h, t[1], t[2], t[0]))
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_gq.append((_pair_rank_head("q", l, h, i1, i2, err_v), h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_gq.sort(key=lambda t: t[0])

                q_u0 = l2norm(q_act_all, EPS).to(r_a.dtype)
                q_r0 = torch.matmul(q_u0.transpose(1, 2), _to_like(ly.B[lh], q_u0))
                del q_u0
                if pooled_gq:
                    del raw_a_all, raw_b_all
                    wy_cache_all = gdn_wy_precompute(k_u_all, v_h4_all, decay_all, beta_all, last_only=is_last_only)
                    out_raw_all = gdn_wy_query(q_r0 * inv_sqrt_d, wy_cache_all, last_only=is_last_only)  # [B, Tq, Hl, D]
                else:
                    del q_pre_all, q_act_all
                    wy_cache_all = None
                    out_raw_all, _ = gdn_recurrence(
                        q_r0,
                        k_u_all,
                        v_h4_all,
                        None,
                        beta_all,
                        scale=D**-0.5,
                        decay_h=decay_all,
                        b_logits=raw_b_all,
                        raw_decay=raw_a_all,
                        A_log=pl_l.A_log_sub,
                        dt_bias=pl_l.dt_bias_sub,
                        last_only=is_last_only,
                    )
                    del raw_a_all, raw_b_all
                o_all_cur = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                attn_write_cur = (sig_g_all * o_all_cur).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)
                del decay_all, beta_all, k_u_all, v_h4_all, q_r0

                if pooled_gq:
                    def _eval_bgdn_q_batch(live_b, *, norm_preserve: bool):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        q_pre_mod = q_pre_all.clone() if norm_preserve else None
                        q_act_mod = q_act_all.clone()
                        touched_hs: set[int] = set()
                        for _, h_b, i1, i2, aq in live_b:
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
                                q_act_mod[:, :, hi_b, i1] = F.silu(
                                    q_pre_mod[:, :, hi_b, i1].float() if low_prec else q_pre_mod[:, :, hi_b, i1]
                                )
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            _zero_q_unit(c_ly, h_b, i2)
                            q_act_mod[:, :, hi_b, i2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ql_m = c_ly.q[lh].any(axis=-1) & c_ly.q_conv[lh].any(axis=-1)
                        if not ql_m.all():
                            q_act_mod = q_act_mod * _to_like(ql_m.astype(np.float32), q_act_mod).view(1, 1, Hl, D)
                        q_u_m = l2norm(q_act_mod, EPS).to(r_a.dtype)
                        q_r_m = torch.matmul(q_u_m.transpose(1, 2), _to_like(c_ly.B[lh], q_u_m)) * inv_sqrt_d
                        or_m = gdn_wy_query(q_r_m, wy_cache_all, last_only=is_last_only)
                        o_m = F.rms_norm(or_m, (D,), None, EPS).to(r_a.dtype)
                        aw_m = (sig_g_all * o_m).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)
                        ok_m, res_m = _eval_attn_write_3d(aw_m)
                        if ok_m:
                            return (cand, q_pre_mod if q_pre_mod is not None else q_pre_all, q_act_mod, or_m, o_m, aw_m, res_m, ev._last_metrics)
                        return None

                    def _try_bgdn_q_batch(batch):
                        live_b = [
                            it
                            for it in batch
                            if ly.q[it[1], it[2]].any()
                            and ly.q_conv[it[1], it[2]].any()
                            and ly.q[it[1], it[3]].any()
                            and ly.q_conv[it[1], it[3]].any()
                        ]
                        if not live_b:
                            return None
                        res_np = _eval_bgdn_q_batch(live_b, norm_preserve=True)
                        if res_np is not None:
                            return res_np
                        max_sq_dev = max(abs(math.sqrt(1.0 + aq * aq) - 1.0) for _, _, _, _, aq in live_b)
                        if max_sq_dev >= 1e-3:
                            return _eval_bgdn_q_batch(live_b, norm_preserve=False)
                        return None

                    def _commit_bgdn_q(batch, res_tup):
                        nonlocal out, ly, q_pre_all, q_act_all, out_raw_all, o_all_cur, attn_write_cur, dirty_resid, attn_changed
                        cand_q, qp_n, qa_n, or_n, o_n, aw_n, res_n, met_n = res_tup
                        if not _accept_delta(
                            cand_q, res_n, met_n, l, site_a, "attn", r_site=r_a, br_partial_site=br_partial_a
                        ):
                            return
                        out = cand_q
                        ly = out.layers[l]
                        q_pre_all, q_act_all, out_raw_all, o_all_cur = qp_n, qa_n, or_n, o_n
                        attn_write_cur = aw_n
                        dirty_resid = True
                        attn_changed = True

                    _accept_split_batch(pooled_gq, _try_bgdn_q_batch, _commit_bgdn_q)
                    del _eval_bgdn_q_batch, _try_bgdn_q_batch, _commit_bgdn_q, q_pre_all, q_act_all
                del wy_cache_all

                # 2. Pooled bGDN OV merging (shared-write mode, zero recurrence via cached out_raw_all!)
                pooled_gov: list[tuple[tuple[float, float], int, int, int, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    o_acts = o_all_cur[:, :, hi, act].reshape(-1, len(act))
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    gate_nnz = np.count_nonzero(ly.ov[h, act, 0], axis=-1)
                    cands = _find_shared_write_merges(
                        g_acts, o_acts, ws, act, max_err=0.35, prefer_keep_key=gate_nnz
                    )
                    if scores is not None:
                        cands.sort(key=lambda t: _pair_rank_head("ov", l, h, t[1], t[2], t[0]))
                    touched_o: set[int] = set()
                    for err_v, c1, c2, w_new in cands:
                        if c1 not in touched_o and c2 not in touched_o:
                            pooled_gov.append((_pair_rank_head("ov", l, h, c1, c2, err_v), h, c1, c2, w_new))
                            touched_o.add(c1)
                            touched_o.add(c2)
                pooled_gov.sort(key=lambda t: t[0])

                if pooled_gov:
                    ov_live_lh = ly.ov[lh].any(axis=(-2, -1)) | ly.v_conv[lh].any(axis=-1)
                    o_sq_ch = _np64(o_all_cur.float().square().mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)                  # [Hl]
                    head_scale = np.ones(Hl, dtype=np.float64)
                    Wo_hd_lh_src = (
                        torch.as_tensor(np.ascontiguousarray(ly.ov[lh, :, 2]), dtype=torch.float32, device=r_a.device)
                        if low_prec
                        else Wo_hd_lh
                    )

                    def _try_bgdn_ov_batch(batch):
                        keep_lh = ov_live_lh.copy()
                        Wo_mod_src = Wo_hd_lh_src.clone()
                        for _, h_b, c1, c2, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            keep_lh[hi_b, c2] = False
                            Wo_mod_src[hi_b, c1] = _to_like((w_new * head_scale[hi_b]).astype(np.float32), Wo_mod_src)
                            Wo_mod_src[hi_b, c2] = 0.0
                        Wo_mod = Wo_mod_src.to(r_a.dtype) if Wo_mod_src.dtype != r_a.dtype else Wo_mod_src
                        km_t = _to_like(keep_lh.astype(np.float32), out_raw_all)
                        o_m = F.rms_norm(out_raw_all * km_t, (D,), None, EPS).to(r_a.dtype)
                        km_t_r = km_t if km_t.dtype == r_a.dtype else km_t.to(r_a.dtype)
                        act_base = sig_g_all * o_m * km_t_r
                        dropped_h = (ov_live_lh & (~keep_lh)).any(axis=-1)
                        ratios_h = np.ones(Hl, dtype=np.float64)
                        if dropped_h.any():
                            kept_e = (o_sq_ch * (ov_live_lh & keep_lh)).sum(axis=-1)
                            ratios_h = np.sqrt((kept_e + EPS) / (o_sq_tot + EPS))
                            scale_h_t = torch.as_tensor(
                                np.where(dropped_h, ratios_h, 1.0),
                                dtype=(torch.float32 if low_prec else r_a.dtype),
                                device=r_a.device,
                            )
                            # Pre-scale `Wo_eff` before `@` so BF16/FP16 matmul matches `_prune_bgdn_ov_layer`.
                            Wo_eff = (
                                (Wo_mod_src.float() * scale_h_t.view(Hl, 1, 1)).to(r_a.dtype)
                                if low_prec
                                else (Wo_mod_src * scale_h_t.view(Hl, 1, 1))
                            )
                            aw_comp = act_base.reshape(B_n, Tq_n, HlD) @ Wo_eff.reshape(HlD, d)
                            ok_c, res_c = _eval_attn_write_3d(aw_comp)
                            if ok_c:
                                return (True, aw_comp, res_c, ev._last_metrics, keep_lh, o_m, ratios_h, dropped_h)
                            if float(np.abs(ratios_h[dropped_h] - 1.0).max()) < 1e-3:
                                return None
                        aw_raw = act_base.reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                        ok_r, res_r = _eval_attn_write_3d(aw_raw)
                        if ok_r:
                            return (False, aw_raw, res_r, ev._last_metrics, keep_lh, o_m, ratios_h, dropped_h)
                        return None

                    def _commit_bgdn_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, attn_changed, Wo_hd_lh, Wo_hd_lh_src, ov_live_lh, o_all_cur, o_sq_ch, o_sq_tot
                        comp_flag, aw_n, res_n, met_n, keep_lh, o_m, ratios_h, dropped_h = res_tup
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
                        cand_gov = _prune_bgdn_ov_layer(base_m, run_fake, l, keep_ov, compensate=comp_flag)
                        if not _accept_delta(
                            cand_gov, res_n, met_n, l, site_a, "attn", r_site=r_a, br_partial_site=br_partial_a
                        ):
                            return
                        out = cand_gov
                        ly = out.layers[l]
                        attn_write_cur = aw_n
                        dirty_resid = True
                        attn_changed = True
                        Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)
                        Wo_hd_lh_src = (
                            torch.as_tensor(np.ascontiguousarray(ly.ov[lh, :, 2]), dtype=torch.float32, device=r_a.device)
                            if low_prec
                            else Wo_hd_lh
                        )
                        ov_live_lh = keep_lh
                        o_all_cur = o_m
                        o_sq_ch = _np64(o_all_cur.float().square().mean(dim=(0, 1)) * (1.0 / D))
                        o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)
                        if comp_flag and dropped_h.any():
                            head_scale[dropped_h] *= ratios_h[dropped_h]

                    _accept_split_batch(pooled_gov, _try_bgdn_ov_batch, _commit_bgdn_ov)
                    del _try_bgdn_ov_batch, _commit_bgdn_ov, Wo_hd_lh_src
                del sig_g_all, Wo_hd_lh, out_raw_all, o_all_cur

            # Under BF16/FP16, refresh `attn_write_cur` from the exact post-merge prepared layer so
            # downstream `r_cur` / `br_partial_cur` carry zero accumulated delta drift.
            if low_prec and attn_changed:
                if not _mixer_alive(out.layers[l]):
                    attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
                else:
                    pl_a_ex = ev.ensure_prep(out, logits_only=True).layers[l]
                    _, attn_write_cur = _step_attn_sublayer(
                        out.layers[l], pl_a_ex, r_a, F.rms_norm(r_a, (d,), None, EPS), out, l
                    )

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
            del _eval_attn_write_3d, attn_write_cur, aw_step_3d, r_a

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
                    mlp_changed = False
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
                        gate_nnz_m = np.count_nonzero(ly.mlp[act_m, 0], axis=-1)
                        m_cands = _find_bilinear_pair_merges(
                            g_acts, u_acts, us, ws, act_m, max_err=0.35, prefer_keep_key=gate_nnz_m
                        )
                        if scores is not None:
                            m_cands.sort(key=lambda t: _pair_rank_mlp(l, t[1], t[2], t[0]))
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
                                        return ev.check_from_br(
                                            ([*br_banks_cur, cand_cp], None),
                                            next_site_m,
                                            frac=frac,
                                            max_step_kl=max_step_kl_base,
                                        )
                                    return ev.check_from_br(
                                        (br_banks_cur, cand_cp),
                                        next_site_m,
                                        frac=frac,
                                        max_step_kl=max_step_kl_base,
                                    )
                                return ev.check_from_resid(
                                    r_m + mw_eff,
                                    next_site_m,
                                    frac=frac,
                                    max_step_kl=max_step_kl_base,
                                )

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
                                nonlocal out, ly, mlp_write_cur, dirty_resid, mlp_changed
                                res_b, mw_cand, met_b = res_tup
                                cand = out.copy(layers={l}, copy_io=False)
                                for _, c1, c2, u_new, w_new in batch:
                                    cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                                    cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                                    cand.layers[l].mlp[c2] = 0.0
                                if not _accept_delta(
                                    cand, res_b, met_b, l, site_m, "mlp", r_site=r_m, br_partial_site=br_partial_cur
                                ):
                                    return
                                out = cand
                                ly = out.layers[l]
                                mlp_write_cur = mw_cand
                                dirty_resid = True
                                mlp_changed = True

                            _accept_split_batch(disjoint_m, _try_mlp_batch, _commit_mlp)
                            del _eval_mlp_write_3d, _try_mlp_batch, _commit_mlp

                    if low_prec and mlp_changed:
                        pl_m_ex = ev.ensure_prep(out, logits_only=True).layers[l]
                        if pl_m_ex.mlp_alive and pl_m_ex.W_mlp_gu_sub is not None and pl_m_ex.W_mlp_d_sub is not None:
                            n_ml = int(pl_m_ex.W_mlp_d_sub.shape[0])
                            g_ex, u_ex = (nr_m @ pl_m_ex.W_mlp_gu_sub.T).split(n_ml, dim=-1)
                            mlp_write_cur = (F.silu(g_ex) * u_ex) @ pl_m_ex.W_mlp_d_sub
                            del g_ex, u_ex
                        else:
                            mlp_write_cur = r_m.new_zeros(r_m.shape)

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
                    del r_m, nr_m, Wg_m, Wu_m, Wd_act, g_m_3d, u_m_3d, act_m_3d, mlp_write_cur, mw_step_3d
            continue

        # Fallback path for custom non-_BoundOk callables (all pools use `_accept_split_batch`)
        if ly.mixer == "btga":
            run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=True)
            nr_a = _norm_resid(run, site_a)
            A_l = ld_l["A"]
            del ld_l

            pooled_fb_ov: list[tuple[tuple[float, float], int, int, int, np.ndarray, np.ndarray]] = []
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
                gate_nnz = np.count_nonzero(ly.ov[h, act, 0], axis=-1)
                cands = _find_bilinear_pair_merges(
                    g_acts, v_acts, vs, ws, act, max_err=0.35, prefer_keep_key=gate_nnz
                )
                if scores is not None:
                    cands.sort(key=lambda t: _pair_rank_head("ov", l, h, t[1], t[2], t[0]))
                touched: set[int] = set()
                for err_v, c1, c2, v_new, w_new in cands:
                    if c1 not in touched and c2 not in touched:
                        pooled_fb_ov.append((_pair_rank_head("ov", l, h, c1, c2, err_v), h, c1, c2, v_new, w_new))
                        touched.add(c1)
                        touched.add(c2)
            if pooled_fb_ov:
                pooled_fb_ov.sort(key=lambda t: t[0])

                def _try_fb_btga_ov(batch):
                    cand = out.copy(layers={l}, copy_io=False)
                    for _, h_b, c1, c2, v_new, w_new in batch:
                        cand.layers[l].ov[h_b, c1, 1] = v_new.astype(np.float32)
                        cand.layers[l].ov[h_b, c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].ov[h_b, c2] = 0.0
                    return cand if _ok(ok_fn, cand, start_site=site_a, edit_layer=l) else None

                def _commit_fb_btga_ov(batch, cand):
                    nonlocal out, ly
                    out = cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

                _accept_split_batch(pooled_fb_ov, _try_fb_btga_ov, _commit_fb_btga_ov)

            pooled_fb_k: list[tuple[tuple[float, float], int, int, int, float]] = []
            for h in range(H):
                act_k = [u for u in range(D) if ly.k[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                if scores is not None:
                    k_cands.sort(key=lambda t: _pair_rank_head("k", l, h, t[1], t[2], t[0]))
                touched_k: set[int] = set()
                for err_v, j1, j2, bk in k_cands:
                    if j1 not in touched_k and j2 not in touched_k:
                        pooled_fb_k.append((_pair_rank_head("k", l, h, j1, j2, err_v), h, j1, j2, bk))
                        touched_k.add(j1)
                        touched_k.add(j2)
            if pooled_fb_k:
                pooled_fb_k.sort(key=lambda t: t[0])

                def _try_fb_btga_k(batch):
                    live_b = [it for it in batch if ly.k[it[1], it[2]].any() and ly.k[it[1], it[3]].any()]
                    if not live_b:
                        return None
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    touched_hs: set[int] = set()
                    for _, h_b, j1, j2, bk in live_b:
                        touched_hs.add(h_b)
                        sk = math.sqrt(1.0 + bk * bk)
                        c_ly.k[h_b, j1] = (c_ly.k[h_b, j1].astype(np.float64) * sk).astype(np.float32)
                        q_l_h = c_ly.q[h_b].any(axis=-1)
                        if q_l_h.any():
                            c_ly.B[h_b, q_l_h, j1] = (
                                (c_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * c_ly.B[h_b, q_l_h, j2].astype(np.float64)) / sk
                            ).astype(np.float32)
                            c_ly.B[h_b, q_l_h, j2] = 0.0
                        c_ly.k[h_b, j2] = 0.0
                    for h_b in touched_hs:
                        _cleanup_dead_kq(c_ly, h_b)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        return c_norm

                    base = out.copy(layers={l}, copy_io=False)
                    b_ly = base.layers[l]
                    drop_by_h: dict[int, set[int]] = {}
                    for _, h_b, j1, j2, bk in live_b:
                        q_l_h = b_ly.q[h_b].any(axis=-1)
                        if q_l_h.any():
                            b_ly.B[h_b, q_l_h, j1] = (
                                b_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * b_ly.B[h_b, q_l_h, j2].astype(np.float64)
                            ).astype(np.float32)
                        drop_by_h.setdefault(h_b, set()).add(j2)
                    for comp in (True, False):
                        cand = base
                        for h_b, drops in drop_by_h.items():
                            keep_k = [u for u in range(D) if cand.layers[l].k[h_b, u].any() and u not in drops]
                            cand = _prune_k_head(cand, run, l, h_b, keep_k, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            return cand
                    return None

                def _commit_fb_btga_k(batch, cand):
                    nonlocal out, ly
                    out = cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

                _accept_split_batch(pooled_fb_k, _try_fb_btga_k, _commit_fb_btga_k)

            pooled_fb_q: list[tuple[tuple[float, float], int, int, int, float]] = []
            for h in range(H):
                act_q = [u for u in range(D) if ly.q[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q))
                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                if scores is not None:
                    q_cands.sort(key=lambda t: _pair_rank_head("q", l, h, t[1], t[2], t[0]))
                touched_q: set[int] = set()
                for err_v, i1, i2, aq in q_cands:
                    if i1 not in touched_q and i2 not in touched_q:
                        pooled_fb_q.append((_pair_rank_head("q", l, h, i1, i2, err_v), h, i1, i2, aq))
                        touched_q.add(i1)
                        touched_q.add(i2)
            if pooled_fb_q:
                pooled_fb_q.sort(key=lambda t: t[0])

                def _try_fb_btga_q(batch):
                    live_b = [it for it in batch if ly.q[it[1], it[2]].any() and ly.q[it[1], it[3]].any()]
                    if not live_b:
                        return None
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    touched_hs: set[int] = set()
                    for _, h_b, i1, i2, aq in live_b:
                        touched_hs.add(h_b)
                        sq = math.sqrt(1.0 + aq * aq)
                        row_comb = (
                            float(c_ly.gamma[h_b, i1]) * c_ly.B[h_b, i1].astype(np.float64)
                            + aq * float(c_ly.gamma[h_b, i2]) * c_ly.B[h_b, i2].astype(np.float64)
                        )
                        c_ly.q[h_b, i1] = (c_ly.q[h_b, i1].astype(np.float64) * sq).astype(np.float32)
                        c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                        c_ly.gamma[h_b, i1] = np.float32(1.0 / sq)
                        _zero_q_unit(c_ly, h_b, i2)
                    for h_b in touched_hs:
                        _cleanup_dead_kq(c_ly, h_b)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        return c_norm

                    base = out.copy(layers={l}, copy_io=False)
                    b_ly = base.layers[l]
                    drop_by_h: dict[int, set[int]] = {}
                    for _, h_b, i1, i2, aq in live_b:
                        row_comb = (
                            float(b_ly.gamma[h_b, i1]) * b_ly.B[h_b, i1].astype(np.float64)
                            + aq * float(b_ly.gamma[h_b, i2]) * b_ly.B[h_b, i2].astype(np.float64)
                        )
                        b_ly.B[h_b, i1] = row_comb.astype(np.float32)
                        b_ly.gamma[h_b, i1] = np.float32(1.0)
                        drop_by_h.setdefault(h_b, set()).add(i2)
                    for comp in (True, False):
                        cand = base
                        for h_b, drops in drop_by_h.items():
                            keep_q = [u for u in range(D) if cand.layers[l].q[h_b, u].any() and u not in drops]
                            cand = _prune_q_head(cand, run, l, h_b, keep_q, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            return cand
                    return None

                def _commit_fb_btga_q(batch, cand):
                    nonlocal out, ly
                    out = cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

                _accept_split_batch(pooled_fb_q, _try_fb_btga_q, _commit_fb_btga_q)
        else:
            run = _get_run(ok_fn, out, x, resid_site=site_a)
            nr_a = _norm_resid(run, site_a)
            pooled_fb_gq: list[tuple[tuple[float, float], int, int, int, float]] = []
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
                if scores is not None:
                    q_cands.sort(key=lambda t: _pair_rank_head("q", l, h, t[1], t[2], t[0]))
                touched_q: set[int] = set()
                for err_v, i1, i2, aq in q_cands:
                    if i1 not in touched_q and i2 not in touched_q:
                        pooled_fb_gq.append((_pair_rank_head("q", l, h, i1, i2, err_v), h, i1, i2, aq))
                        touched_q.add(i1)
                        touched_q.add(i2)
            if pooled_fb_gq:
                pooled_fb_gq.sort(key=lambda t: t[0])

                def _try_fb_bgdn_q(batch):
                    live_b = [
                        it
                        for it in batch
                        if ly.q[it[1], it[2]].any()
                        and ly.q_conv[it[1], it[2]].any()
                        and ly.q[it[1], it[3]].any()
                        and ly.q_conv[it[1], it[3]].any()
                    ]
                    if not live_b:
                        return None
                    max_sq_dev = max(abs(math.sqrt(1.0 + aq * aq) - 1.0) for _, _, _, _, aq in live_b)
                    for norm_p in ((True, False) if max_sq_dev >= 1e-3 else (True,)):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        touched_hs: set[int] = set()
                        for _, h_b, i1, i2, aq in live_b:
                            touched_hs.add(h_b)
                            scale_q = math.sqrt(1.0 + aq * aq) if norm_p else 1.0
                            row_comb = (
                                c_ly.B[h_b, i1].astype(np.float64)
                                + aq * c_ly.B[h_b, i2].astype(np.float64)
                            ) / scale_q
                            if norm_p and scale_q != 1.0:
                                c_ly.q_conv[h_b, i1] = (c_ly.q_conv[h_b, i1].astype(np.float64) * scale_q).astype(np.float32)
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            _zero_q_unit(c_ly, h_b, i2)
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            return cand
                    return None

                def _commit_fb_bgdn_q(batch, cand):
                    nonlocal out, ly
                    out = cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

                _accept_split_batch(pooled_fb_gq, _try_fb_bgdn_q, _commit_fb_bgdn_q)

            run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
            nr_a = _norm_resid(run, site_a)
            o_l = ld_l["o"]
            del ld_l
            pooled_fb_gov: list[tuple[tuple[float, float], int, int, int, np.ndarray]] = []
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
                gate_nnz = np.count_nonzero(ly.ov[h, act, 0], axis=-1)
                cands = _find_shared_write_merges(
                    g_acts, o_acts, ws, act, max_err=0.35, prefer_keep_key=gate_nnz
                )
                if scores is not None:
                    cands.sort(key=lambda t: _pair_rank_head("ov", l, h, t[1], t[2], t[0]))
                touched_o: set[int] = set()
                for err_v, c1, c2, w_new in cands:
                    if c1 not in touched_o and c2 not in touched_o:
                        pooled_fb_gov.append((_pair_rank_head("ov", l, h, c1, c2, err_v), h, c1, c2, w_new))
                        touched_o.add(c1)
                        touched_o.add(c2)
            if pooled_fb_gov:
                pooled_fb_gov.sort(key=lambda t: t[0])
                fb_head_scale = np.ones(H, dtype=np.float64)
                o_sq_ch_fb = _np64(o_l.float().square().mean(dim=(0, 1)) * (1.0 / D))

                def _try_fb_bgdn_ov(batch):
                    drop_pairs = {(h_b, c2) for _, h_b, _, c2, _ in batch}
                    base_m = out.copy(layers={l}, copy_io=False)
                    dropped_hs: set[int] = set()
                    for _, h_b, c1, _, w_new in batch:
                        dropped_hs.add(h_b)
                        base_m.layers[l].ov[h_b, c1, 2] = (w_new * fb_head_scale[h_b]).astype(np.float32)
                    ratios_d: dict[int, float] = {}
                    kept_by_h: dict[int, list[int]] = {}
                    for h_d in dropped_hs:
                        was_l = [u for u in range(D) if ly.ov[h_d, u].any() or ly.v_conv[h_d, u].any()]
                        kept_l = [u for u in was_l if (h_d, u) not in drop_pairs]
                        kept_by_h[h_d] = kept_l
                        if kept_l:
                            tot = float(o_sq_ch_fb[h_d, was_l].sum())
                            ke = float(o_sq_ch_fb[h_d, kept_l].sum())
                            ratios_d[h_d] = math.sqrt((ke + EPS) / (tot + EPS))
                    need_uncomp = any(abs(r - 1.0) >= 1e-3 for r in ratios_d.values())
                    for comp in ((True, False) if need_uncomp else (True,)):
                        cand = base_m.copy(layers={l}, copy_io=False) if need_uncomp else base_m
                        c_ly = cand.layers[l]
                        for h_b, c2 in drop_pairs:
                            c_ly.ov[h_b, c2] = 0.0
                            c_ly.v_conv[h_b, c2] = 0.0
                        for h_d in dropped_hs:
                            if not _head_alive(c_ly, h_d):
                                _zero_head(c_ly, h_d)
                            elif comp and h_d in ratios_d and ratios_d[h_d] != 1.0:
                                ks = kept_by_h[h_d]
                                c_ly.ov[h_d, ks, 2] = (
                                    c_ly.ov[h_d, ks, 2].astype(np.float64) * ratios_d[h_d]
                                ).astype(np.float32)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            return (cand, comp, ratios_d)
                    return None

                def _commit_fb_bgdn_ov(batch, res):
                    nonlocal out, ly
                    cand, comp, ratios_d = res
                    out = cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    if comp:
                        for h_d, r_d in ratios_d.items():
                            fb_head_scale[h_d] *= r_d

                _accept_split_batch(pooled_fb_gov, _try_fb_bgdn_ov, _commit_fb_bgdn_ov)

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
                gate_nnz_m = np.count_nonzero(ly.mlp[act_m, 0], axis=-1)
                m_cands = _find_bilinear_pair_merges(
                    g_acts, u_acts, us, ws, act_m, max_err=0.35, prefer_keep_key=gate_nnz_m
                )
                if scores is not None:
                    m_cands.sort(key=lambda t: _pair_rank_mlp(l, t[1], t[2], t[0]))
                disjoint_m = []
                touched_m: set[int] = set()
                for item in m_cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched_m and c2 not in touched_m:
                        disjoint_m.append(item)
                        touched_m.add(c1)
                        touched_m.add(c2)
                if disjoint_m:
                    def _try_fb_mlp(batch):
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, u_new, w_new in batch:
                            cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                            cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].mlp[c2] = 0.0
                        return cand if _ok(ok_fn, cand, start_site=site_m, edit_layer=l) else None

                    def _commit_fb_mlp(batch, cand):
                        nonlocal out
                        out = cand
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

                    _accept_split_batch(disjoint_m, _try_fb_mlp, _commit_fb_mlp)

    # Sync deferred cur_prep updates on edited layers BEFORE Extended Stage 3d so `_get_run` and
    # `_ok` see the exact post-merge weights without rebuilding untouched layers.
    if ev is not None and out is not init_out:
        _flush_dirty_prep(out)
        ev._br_bank_cache = None
        ev._last_ok = None

    # Extended Stage 3d passes: (1) bGDN K pair merging (folding B_h columns),
    # (2) cross-head collinear OV merging (both bTGA and bGDN, incl. constant-v OV-as-MLP pairs).
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        need_gk = ly.mixer == "bgdn" and any(
            _head_alive(ly, h) and int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum()) >= 2
            for h in range(H)
        )
        need_ov = int(ly.ov[:, :, 2].any(axis=-1).sum()) >= 2
        if not need_gk and not need_ov:
            continue
        site_a = f"L{l} attn"

        # (1) bGDN K pair merging (folding column B_h[:, j2] into B_h[:, j1], pooled per-layer split-batch)
        if need_gk:
            run = _get_run(ok_fn, out, x, resid_site=site_a, cache_mode="resid_only")
            nr_a = _norm_resid(run, site_a)
            pooled_gk: list[tuple[tuple[float, float], int, int, int, float]] = []
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act_k = [u for u in range(D) if ly.k[h, u].any() and ly.k_conv[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                kc = _to_like(ly.k_conv[h, act_k], nr_a)
                k_pre = _causal_depthwise_conv(nr_a @ Wk.T, kc)
                ks = F.silu(k_pre).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                if scores is not None:
                    k_cands.sort(key=lambda t: _pair_rank_head("k", l, h, t[1], t[2], t[0]))
                touched_k: set[int] = set()
                for err_v, j1, j2, ak in k_cands:
                    if j1 not in touched_k and j2 not in touched_k:
                        pooled_gk.append((_pair_rank_head("k", l, h, j1, j2, err_v), h, j1, j2, ak))
                        touched_k.add(j1)
                        touched_k.add(j2)
            if pooled_gk:
                pooled_gk.sort(key=lambda t: t[0])

                def _try_ext_gk(batch, *, _l: int = l, _site: str = site_a):
                    ly_cur = out.layers[_l]
                    live_b = [
                        it
                        for it in batch
                        if ly_cur.k[it[1], it[2]].any()
                        and ly_cur.k_conv[it[1], it[2]].any()
                        and ly_cur.k[it[1], it[3]].any()
                        and ly_cur.k_conv[it[1], it[3]].any()
                    ]
                    if not live_b:
                        return None
                    max_sk_dev = max(abs(math.sqrt(1.0 + ak * ak) - 1.0) for _, _, _, _, ak in live_b)
                    for norm_p in ((True, False) if max_sk_dev >= 1e-3 else (True,)):
                        cand = out.copy(layers={_l}, copy_io=False)
                        c_ly = cand.layers[_l]
                        touched_hs: set[int] = set()
                        for _, h_b, j1, j2, ak in live_b:
                            touched_hs.add(h_b)
                            scale_k = math.sqrt(1.0 + ak * ak) if norm_p else 1.0
                            col_comb = (
                                c_ly.B[h_b, :, j1].astype(np.float64)
                                + ak * c_ly.B[h_b, :, j2].astype(np.float64)
                            ) / scale_k
                            if norm_p and scale_k != 1.0:
                                c_ly.k_conv[h_b, j1] = (c_ly.k_conv[h_b, j1].astype(np.float64) * scale_k).astype(np.float32)
                            c_ly.B[h_b, :, j1] = col_comb.astype(np.float32)
                            _zero_k_unit(c_ly, h_b, j2)
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        if _ok(ok_fn, cand, start_site=_site, edit_layer=_l):
                            return cand
                    return None

                def _commit_ext_gk(batch, cand, *, _l: int = l, _site: str = site_a):
                    nonlocal out
                    out = cand
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)

                _accept_split_batch(pooled_gk, _try_ext_gk, _commit_ext_gk, max_evals=32)

        # (2) Collinear OV merging across ALL live OV units in layer l (within-head & cross-head;
        # ranked by RelP-weighted error, split-batch accepted, with exact per-head RMS scale tracking!)
        ly = out.layers[l]
        live_units = [
            (h, u) for h in range(H) for u in range(D)
            if ly.ov[h, u, 2].any()
        ]
        if len(live_units) >= 2:
            run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
            if "ov" in ld_l:
                ov_all = ld_l["ov"]
                o_l_ext = ld_l.get("o")
                del ld_l
                flat_idx = [h * D + u for h, u in live_units]
                acts_ov = ov_all.reshape(-1, H * D)[:, flat_idx]
                del ov_all
                n_ov_h = [int(ly.ov[h, :, 2].any(axis=-1).sum()) for h in range(H)]
                if ly.mixer == "bgdn":
                    head_keys = [(-n_ov_h[h], *_bgdn_head_keep_key(ly, h)) for h in range(H)]
                else:
                    n_qk_h = [int(ly.q[h].any(axis=-1).sum() + ly.k[h].any(axis=-1).sum()) for h in range(H)]
                    head_keys = [(-n_ov_h[h], n_qk_h[h], h) for h in range(H)]
                unit_keep_keys = [
                    (*head_keys[h], int(np.count_nonzero(ly.ov[h, u, 0])), u)
                    for h, u in live_units
                ]
                ov_cands = _find_linear_pair_merges(
                    acts_ov, list(range(len(live_units))), max_err=0.12, prefer_keep_key=unit_keep_keys
                )
                del acts_ov
                if scores is not None:
                    ov_cands.sort(
                        key=lambda t: _pair_rank_cross_ov(
                            l,
                            live_units[t[1]][0], live_units[t[1]][1],
                            live_units[t[2]][0], live_units[t[2]][1],
                            t[0],
                        )
                    )
                disjoint_ov: list[tuple[tuple[float, float], int, int, int, int, float]] = []
                touched_u: set[int] = set()
                for err_v, idx1, idx2, alpha_ov in ov_cands:
                    if idx1 not in touched_u and idx2 not in touched_u:
                        h1, u1 = live_units[idx1]
                        h2, u2 = live_units[idx2]
                        disjoint_ov.append(
                            (_pair_rank_cross_ov(l, h1, u1, h2, u2, err_v), h1, u1, h2, u2, alpha_ov)
                        )
                        touched_u.add(idx1)
                        touched_u.add(idx2)

                if disjoint_ov:
                    head_rms_scale = np.ones(H, dtype=np.float64)
                    is_bgdn_ext = ly.mixer == "bgdn"
                    o_sq_ch_ext = (
                        _np64(o_l_ext.float().square().mean(dim=(0, 1)) * (1.0 / D))
                        if (is_bgdn_ext and o_l_ext is not None)
                        else None
                    )
                    del o_l_ext

                    def _try_ext_ov(batch, *, _l: int = l, _site: str = site_a, _bgdn: bool = is_bgdn_ext):
                        ly_cur = out.layers[_l]
                        live_b = [
                            it
                            for it in batch
                            if ly_cur.ov[it[1], it[2], 2].any() and ly_cur.ov[it[3], it[4], 2].any()
                        ]
                        if not live_b:
                            return None
                        if not _bgdn:
                            cand = out.copy(layers={_l}, copy_io=False)
                            c_ly = cand.layers[_l]
                            touched_h2: set[int] = set()
                            for _, h1, u1, h2, u2, alpha_ov in live_b:
                                c_ly.ov[h1, u1, 2] = (
                                    c_ly.ov[h1, u1, 2].astype(np.float64)
                                    + alpha_ov * ly_cur.ov[h2, u2, 2].astype(np.float64)
                                ).astype(np.float32)
                                _zero_ov_unit(c_ly, h2, u2)
                                touched_h2.add(h2)
                            for h2 in touched_h2:
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                            return (cand, {}) if _ok(ok_fn, cand, start_site=_site, edit_layer=_l) else None

                        drop_pairs = {(h2, u2) for _, _, _, h2, u2, _ in live_b}
                        base_m = out.copy(layers={_l}, copy_io=False)
                        dropped_hs: set[int] = set()
                        for _, h1, u1, h2, u2, alpha_ov in live_b:
                            dropped_hs.add(h2)
                            eff_alpha = alpha_ov * (head_rms_scale[h1] / head_rms_scale[h2])
                            base_m.layers[_l].ov[h1, u1, 2] = (
                                base_m.layers[_l].ov[h1, u1, 2].astype(np.float64)
                                + eff_alpha * ly_cur.ov[h2, u2, 2].astype(np.float64)
                            ).astype(np.float32)
                        ratios_d: dict[int, float] = {}
                        kept_by_h: dict[int, list[int]] = {}
                        for h_d in dropped_hs:
                            was_l = [u for u in range(D) if ly_cur.ov[h_d, u].any() or ly_cur.v_conv[h_d, u].any()]
                            kept_l = [u for u in was_l if (h_d, u) not in drop_pairs]
                            kept_by_h[h_d] = kept_l
                            if kept_l and o_sq_ch_ext is not None:
                                tot = float(o_sq_ch_ext[h_d, was_l].sum())
                                ke = float(o_sq_ch_ext[h_d, kept_l].sum())
                                ratios_d[h_d] = math.sqrt((ke + EPS) / (tot + EPS))
                        need_uncomp = any(abs(r - 1.0) >= 1e-3 for r in ratios_d.values())
                        for comp in ((True, False) if need_uncomp else (True,)):
                            cand = base_m.copy(layers={_l}, copy_io=False) if need_uncomp else base_m
                            c_ly = cand.layers[_l]
                            for h2, u2 in drop_pairs:
                                c_ly.ov[h2, u2] = 0.0
                                c_ly.v_conv[h2, u2] = 0.0
                            for h_d in dropped_hs:
                                if not _head_alive(c_ly, h_d):
                                    _zero_head(c_ly, h_d)
                                elif comp and h_d in ratios_d and ratios_d[h_d] != 1.0:
                                    ks = kept_by_h[h_d]
                                    c_ly.ov[h_d, ks, 2] = (
                                        c_ly.ov[h_d, ks, 2].astype(np.float64) * ratios_d[h_d]
                                    ).astype(np.float32)
                            if _ok(ok_fn, cand, start_site=_site, edit_layer=_l):
                                return (cand, ratios_d)
                        return None

                    def _commit_ext_ov(batch, res, *, _l: int = l, _site: str = site_a):
                        nonlocal out
                        cand, ratios_d = res
                        out = cand
                        _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                        for h_d, r_d in ratios_d.items():
                            head_rms_scale[h_d] *= r_d

                    _accept_split_batch(disjoint_ov, _try_ext_ov, _commit_ext_ov, max_evals=32)
                else:
                    del o_l_ext
            else:
                del ld_l

    if ev is not None:
        ev._br_bank_cache = None
        ev._last_ok = None
    return _finalize_stage_gauge(lst, out, init_out, ok_fn=ok_fn)
