"""bTGA routing circuit lifter and attention selection simulators."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ... import shrdlu
from ...analysis import lens
from ...etaoin import asm, interp
from ..ledger.types import (
    DecompileConfig,
    _CircuitEntry,
    _in_set_expr,
    _round_clean,
    _score_copy_expr,
    _score_vote_expr,
    _tok_lit,
)
from .bgdn import _sim_kv_match, _sim_latch_val
from .context import (
    LiftContext,
    _batch_pos_r2,
    _batch_sharp_dvecs,
    _bin_pos_r2,
    _build_token_index,
    _canon_comm_desc,
    _desc_dof,
    _eval_desc_split,
    _extract_slens_peaks_batch,
    _fast_isin,
    _gloss_tokens,
    _greedy_prune_tokens,
    _greedy_union_ngram_cands,
    _heldout_r2_1d,
    _heldout_r2_multi,
    _lag_arr,
    _make_isin_lut,
    _materialize_bool_desc,
    _materialize_desc,
    _ov_unit_dof,
    _per_unit_upstream_candidates,
    _prune_shadowed_cond_branches,
    _rank_upstream_streams,
    _slug_name,
    _stream_bool_tr_cnt,
    _stream_bool_tr_f32,
    _stream_lag_toks,
    _stream_ngram_cands,
    _top_firing_tokens,
    _try_amplitude_tiered_case,
    _unit_dof_by_name,
    _unit_write_vec_by_name,
    _unsigned_r2_1d,
    recruit_units_for_features,
)


def _sim_mean_where(pred_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> np.ndarray:
    """Exact vectorized simulation of v4 `(attend (j) (if (at j pred_k) 0 -inf) (at j val_v) 0.0)`."""
    v_f = np.asarray(val_v, dtype=np.float64)
    if causal:
        num = np.cumsum(np.where(pred_k, v_f, 0.0), axis=1)
        den = np.cumsum(pred_k.astype(np.float64), axis=1)
        return np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0)
    num = np.where(pred_k, v_f, 0.0).sum(axis=1, keepdims=True)
    den = pred_k.astype(np.float64).sum(axis=1, keepdims=True)
    return np.broadcast_to(np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0), v_f.shape).copy()


def _strict_past_kv_match(k_arr: np.ndarray, q_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """O(B * T log T) strictly-past (`s < t`) latest match `(found [B, T], s_star [B, T])` (zero `[B, T, T]`!)."""
    _, found, s_lag1 = _sim_kv_match(_lag_arr(k_arr, 1), q_arr, need_index=False)
    s_star = np.where(found, s_lag1 - 1, -1)
    return found, s_star


def _detect_btga_induction_gating(
    A_tr: np.ndarray,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    ind_mask_tr: np.ndarray | None,
    ind_mask_va: np.ndarray | None,
    has_ind_tr: np.ndarray,
    has_ind_va: np.ndarray,
    prev_tok_tr: np.ndarray,
    prev2_tr: np.ndarray,
    prev_tok_va: np.ndarray,
    prev2_va: np.ndarray,
    tril_past: np.ndarray | None,
    pos_cur_ex: Any,
    *,
    min_induction_mass: float,
    max_set_tokens: int,
    in_set_fn: Callable[[Any, list[int]], Any],
    isin_lut: np.ndarray | None = None,
) -> tuple[Any, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, float, str, list[int]]:
    """Derive BOS-sink / stopword or 2-token bigram induction gating directly from `A_h` on `x_tr`.

    On large LMs (e.g. `L15 H0/H1`), induction heads copy exact repeated continuations (`0.75-0.95` mass)
    but park on BOS (`pos == 0`) on high-frequency stopwords even when an earlier match exists, diluting
    ungated induction mass 5-10x. Extracts the compact BOS-sink token set (`<= max_set_tokens`) strictly
    from `A_tr[:, :, 0] > 0.5` on `has_ind_tr`, and also competes a zero-DOF 2-token bigram match.
    """
    vs_i, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    ind_cond_base: Any = [
        "and",
        ["<", ["at", "j", pos_cur_ex], pos_cur_ex],
        ["=", "in", ["at", "j", ["prev", "in", 1]]],
    ]
    ex_ind_base: Any = [
        "attend", ["j"],
        ["if", ind_cond_base, ["real", ["at", "j", pos_cur_ex]], float("-inf")],
        ["at", "j", "in"], "'none",
    ]
    if T < 3 or int(A_tr.shape[1]) != T or int(A_tr.shape[2]) != T or not has_ind_tr.any():
        return ex_ind_base, ind_mask_tr, ind_mask_va, has_ind_tr, has_ind_va, 0.0, "none", []

    use_dense = (
        ind_mask_tr is not None
        and ind_mask_va is not None
        and tril_past is not None
        and (vs_i * T * T <= 2_000_000)
    )
    pos_j = np.arange(T, dtype=np.int64)[None, :]

    if use_dense:
        assert ind_mask_tr is not None
        ind_att_tr = (A_tr * ind_mask_tr).sum(axis=-1)
    else:
        ind_att_tr = np.zeros((vs_i, T), dtype=np.float64)
        b_hi, t_hi = np.nonzero(has_ind_tr)
        for s_i in range(0, b_hi.size, 1024):
            e_i = min(b_hi.size, s_i + 1024)
            bh_c, th_c = b_hi[s_i:e_i], t_hi[s_i:e_i]
            m_c = (prev_tok_tr[bh_c] == x_tr[bh_c, th_c][:, None]) & (prev_tok_tr[bh_c] >= 0) & (pos_j < th_c[:, None])
            ind_att_tr[bh_c, th_c] = (A_tr[bh_c, th_c] * m_c).sum(axis=-1)
    bos_mass_tr = A_tr[:, :, 0]
    bos_park_rate = float((bos_mass_tr[has_ind_tr] > 0.5).mean())
    raw_floor = min(0.08, 0.35 * float(min_induction_mass))

    def _ind_mass_pair(att_arr: np.ndarray, has_m: np.ndarray) -> tuple[float, float]:
        raw_m = float(att_arr[has_m].mean())
        bos_sel = bos_mass_tr[has_m]
        att_sel = att_arr[has_m]
        # Per-position non-BOS conditional induction mass `A_ind / max(1 - A_bos, 1e-6)`
        # (for fully BOS-parked positions `A_bos >= 0.95`, keep raw `A_ind` so 0.01/0.02 noise doesn't inflate!)
        cond_vec = np.where(
            bos_sel < 0.95,
            np.minimum(1.0, att_sel / np.maximum(1.0 - bos_sel, 1e-6)),
            att_sel,
        )
        cond_m = float(cond_vec.mean())
        bos_p = float((bos_sel > 0.35).mean())
        eff_m = max(raw_m, cond_m) if (raw_m >= raw_floor and bos_p >= 0.20) else raw_m
        return eff_m, raw_m

    ind_mass_all, raw_mass_all = _ind_mass_pair(ind_att_tr, has_ind_tr)

    # 1. Derive BOS-sink exclusion tokens directly from `A_tr[:, :, 0]` on `has_ind_tr`
    sink_toks: list[int] = []
    ind_mass_sink, raw_mass_sink = 0.0, 0.0
    sink_mask_tr = ind_mask_tr
    sink_mask_va = ind_mask_va
    has_sink_tr = has_ind_tr
    has_sink_va = has_ind_va
    ns_tr: np.ndarray | None = None
    ns_va: np.ndarray | None = None

    ind_toks_flat = x_tr[has_ind_tr]
    ind_bos_flat = bos_mass_tr[has_ind_tr]
    ind_att_flat = ind_att_tr[has_ind_tr]
    uniq_t, inv_t, cnt_t = np.unique(ind_toks_flat, return_inverse=True, return_counts=True)
    if uniq_t.size > 0:
        bos_sum = np.bincount(inv_t, weights=ind_bos_flat, minlength=uniq_t.size)
        bos_hi_cnt = np.bincount(inv_t, weights=(ind_bos_flat > 0.5).astype(np.float64), minlength=uniq_t.size)
        att_sum = np.bincount(inv_t, weights=ind_att_flat, minlength=uniq_t.size)
        nb_sum = np.bincount(inv_t, weights=np.maximum(1.0 - ind_bos_flat, 1e-6), minlength=uniq_t.size)
        bos_mu = bos_sum / np.maximum(cnt_t, 1)
        bos_frac = bos_hi_cnt / np.maximum(cnt_t, 1)
        att_mu = att_sum / np.maximum(cnt_t, 1)
        cond_att_mu = att_sum / np.maximum(nb_sum, 1e-6)
        cand_sinks: list[tuple[float, int]] = []
        for idx_u, tid in enumerate(uniq_t.tolist()):
            c_i = int(cnt_t[idx_u])
            if c_i < 2 or int(tid) < 0:
                continue
            # Keep content tokens on heavily BOS-parked heads when their non-BOS mass goes to induction!
            if cond_att_mu[idx_u] >= 0.35 and not (bos_mu[idx_u] >= 0.90 and att_mu[idx_u] < 0.05):
                continue
            if (bos_frac[idx_u] >= 0.50 and att_mu[idx_u] < 0.35) or (bos_mu[idx_u] >= 0.45 and att_mu[idx_u] < 0.25):
                cand_sinks.append((float(c_i) * float(bos_mu[idx_u] - att_mu[idx_u]), int(tid)))
        if cand_sinks:
            cand_sinks.sort(key=lambda z: -z[0])
            cap_sink = min(16, max(4, int(max_set_tokens)))
            sink_toks = [tid for _, tid in cand_sinks[:cap_sink]]
            ns_tr = ~_fast_isin(x_tr, sink_toks, isin_lut)
            ns_va = ~_fast_isin(x_va, sink_toks, isin_lut)
            has_sink_tr = has_ind_tr & ns_tr
            has_sink_va = has_ind_va & ns_va
            if use_dense:
                assert ind_mask_tr is not None and ind_mask_va is not None
                sink_mask_tr = ind_mask_tr & ns_tr[:, :, None]
                sink_mask_va = ind_mask_va & ns_va[:, :, None]
            if int(has_sink_tr.sum()) >= 4 and has_sink_va.any():
                ind_mass_sink, raw_mass_sink = _ind_mass_pair(ind_att_tr, has_sink_tr)

    # 2. Evaluate 2-token bigram prefix match `(and (= in (at j (prev in 1))) (= (prev in 1) (at j (prev in 2))))`
    bi_mask_tr: np.ndarray | None = None
    bi_mask_va: np.ndarray | None = None
    if use_dense:
        assert ind_mask_tr is not None and ind_mask_va is not None and tril_past is not None
        bi_mask_tr = ind_mask_tr & (prev_tok_tr[:, :, None] == prev2_tr[:, None, :]) & (prev2_tr[:, None, :] >= 0) & tril_past
        bi_mask_va = ind_mask_va & (prev_tok_va[:, :, None] == prev2_va[:, None, :]) & (prev2_va[:, None, :] >= 0) & tril_past
        has_bi_tr = bi_mask_tr.any(axis=-1)
        has_bi_va = bi_mask_va.any(axis=-1)
        bi_att_tr = (A_tr * bi_mask_tr).sum(axis=-1)
    else:
        max_tok = max(
            int(x_tr.max()) if x_tr.size else 0,
            int(x_va.max()) if x_va.size else 0,
            1,
        )
        stride_bi = max_tok + 1
        k_bi_tr = np.where((prev2_tr >= 0) & (prev_tok_tr >= 0), prev2_tr.astype(np.int64) * stride_bi + prev_tok_tr.astype(np.int64), -1)
        q_bi_tr = np.where((prev_tok_tr >= 0) & (x_tr >= 0), prev_tok_tr.astype(np.int64) * stride_bi + x_tr.astype(np.int64), -1)
        has_bi_tr, _ = _strict_past_kv_match(k_bi_tr, q_bi_tr)
        k_bi_va = np.where((prev2_va >= 0) & (prev_tok_va >= 0), prev2_va.astype(np.int64) * stride_bi + prev_tok_va.astype(np.int64), -1)
        q_bi_va = np.where((prev_tok_va >= 0) & (x_va >= 0), prev_tok_va.astype(np.int64) * stride_bi + x_va.astype(np.int64), -1)
        has_bi_va, _ = _strict_past_kv_match(k_bi_va, q_bi_va)
        bi_att_tr = np.zeros((vs_i, T), dtype=np.float64)
        b_hb, t_hb = np.nonzero(has_bi_tr)
        for s_i in range(0, b_hb.size, 1024):
            e_i = min(b_hb.size, s_i + 1024)
            bh_c, th_c = b_hb[s_i:e_i], t_hb[s_i:e_i]
            m_c = (
                (prev_tok_tr[bh_c] == x_tr[bh_c, th_c][:, None])
                & (prev2_tr[bh_c] == prev_tok_tr[bh_c, th_c][:, None])
                & (prev2_tr[bh_c] >= 0)
                & (pos_j < th_c[:, None])
            )
            bi_att_tr[bh_c, th_c] = (A_tr[bh_c, th_c] * m_c).sum(axis=-1)
    ind_mass_bi, raw_mass_bi = (
        _ind_mass_pair(bi_att_tr, has_bi_tr)
        if (int(has_bi_tr.sum()) >= 4 and has_bi_va.any())
        else (0.0, 0.0)
    )

    # 3. Evaluate combined bigram + BOS-sink gating
    bi_sink_mask_tr = bi_mask_tr
    bi_sink_mask_va = bi_mask_va
    has_bi_sink_tr = has_bi_tr
    has_bi_sink_va = has_bi_va
    ind_mass_bi_sink, raw_mass_bi_sink = 0.0, 0.0
    if sink_toks and ns_tr is not None and ns_va is not None:
        has_bi_sink_tr = has_bi_tr & ns_tr
        has_bi_sink_va = has_bi_va & ns_va
        if use_dense:
            assert bi_mask_tr is not None and bi_mask_va is not None
            bi_sink_mask_tr = bi_mask_tr & ns_tr[:, :, None]
            bi_sink_mask_va = bi_mask_va & ns_va[:, :, None]
        if int(has_bi_sink_tr.sum()) >= 4 and has_bi_sink_va.any():
            ind_mass_bi_sink, raw_mass_bi_sink = _ind_mass_pair(bi_att_tr, has_bi_sink_tr)

    use_sink = bool(
        sink_toks
        and ind_mass_sink >= min_induction_mass
        and (
            ind_mass_all < min_induction_mass
            or raw_mass_sink >= raw_mass_all + 0.06
            or (bos_park_rate >= 0.25 and raw_mass_sink >= raw_mass_all + 0.03)
            or (ind_mass_sink >= ind_mass_all + 0.06 and raw_mass_sink >= raw_mass_all + 0.015)
        )
    )
    base_uni_mass = ind_mass_sink if use_sink else ind_mass_all
    base_uni_raw = raw_mass_sink if use_sink else raw_mass_all
    use_bi = bool(
        ind_mass_bi >= min_induction_mass
        and (
            (not use_sink and ind_mass_all < min_induction_mass)
            or raw_mass_bi >= base_uni_raw + 0.15
            or (ind_mass_bi >= base_uni_mass + 0.12 and raw_mass_bi >= base_uni_raw + 0.03)
        )
    )
    use_bi_sink = bool(
        sink_toks
        and ind_mass_bi_sink >= min_induction_mass
        and (
            (not use_sink and not use_bi and ind_mass_all < min_induction_mass)
            or (
                use_bi
                and (
                    raw_mass_bi_sink >= raw_mass_bi + 0.06
                    or (bos_park_rate >= 0.25 and raw_mass_bi_sink >= raw_mass_bi + 0.03)
                    or (ind_mass_bi_sink >= ind_mass_bi + 0.06 and raw_mass_bi_sink >= raw_mass_bi + 0.015)
                )
            )
            or (
                not use_bi
                and (
                    raw_mass_bi_sink >= base_uni_raw + 0.15
                    or (ind_mass_bi_sink >= base_uni_mass + 0.12 and raw_mass_bi_sink >= base_uni_raw + 0.03)
                )
            )
        )
    )

    if use_bi_sink or use_bi:
        bi_cond: Any = [
            "and",
            ["<", ["at", "j", pos_cur_ex], pos_cur_ex],
            [
                "and",
                ["=", "in", ["at", "j", ["prev", "in", 1]]],
                ["=", ["prev", "in", 1], ["at", "j", ["prev", "in", 2]]],
            ],
        ]
        ex_bi: Any = [
            "attend", ["j"],
            ["if", bi_cond, ["real", ["at", "j", pos_cur_ex]], float("-inf")],
            ["at", "j", "in"], "'none",
        ]
        if use_bi_sink:
            ex_bi_sink: Any = ["if", ["not", in_set_fn("in", sink_toks)], ex_bi, "'none"]
            return ex_bi_sink, bi_sink_mask_tr, bi_sink_mask_va, has_bi_sink_tr, has_bi_sink_va, ind_mass_bi_sink, "bigram+bos-sink", sink_toks
        return ex_bi, bi_mask_tr, bi_mask_va, has_bi_tr, has_bi_va, ind_mass_bi, "bigram", []

    if use_sink:
        ex_sink: Any = ["if", ["not", in_set_fn("in", sink_toks)], ex_ind_base, "'none"]
        return ex_sink, sink_mask_tr, sink_mask_va, has_sink_tr, has_sink_va, ind_mass_sink, "bos-sink", sink_toks

    return ex_ind_base, ind_mask_tr, ind_mask_va, has_ind_tr, has_ind_va, ind_mass_all, "none", []


def _extract_anchor_sink_tokens(
    A_h: np.ndarray,
    x_tr: np.ndarray,
    *,
    causal: bool,
    max_tokens: int = 12,
    wk_slens_z: np.ndarray | None = None,
    isin_lut: np.ndarray | None = None,
) -> tuple[list[int], float]:
    """Extract high-mass non-BOS anchor/function-word key token IDs directly from `A_h` (`[vs, T, T]`),
    cross-checked against `W_k` S-lens z-scores when provided. Returns `(anchor_set, anc_mass_tr)`."""
    vs_a, T_a = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T_a < 3 or A_h.shape != (vs_a, T_a, T_a):
        return [], 0.0
    # Exclude BOS key column `j = 0` so positional BOS sinks aren't confused with token anchors
    x_keys = x_tr[:, 1:].reshape(-1)
    recv_mass = A_h[:, :, 1:].sum(axis=1).reshape(-1).astype(np.float64)
    tot_nb_mass = float(recv_mass.sum())
    if tot_nb_mass < 1e-6:
        return [], 0.0

    valid_k = x_keys >= 0
    if not valid_k.all():
        x_keys = x_keys[valid_k]
        recv_mass = recv_mass[valid_k]
    if x_keys.size < 4:
        return [], 0.0

    uniq_k, inv_k, cnt_k = np.unique(x_keys, return_inverse=True, return_counts=True)
    mass_by_t = np.bincount(inv_k, weights=recv_mass, minlength=uniq_k.size)
    share_by_t = mass_by_t / tot_nb_mass
    mean_recv_t = mass_by_t / np.maximum(cnt_k, 1)
    global_mean_recv = tot_nb_mass / float(max(1, x_keys.size))

    scored: list[tuple[float, float, int]] = []
    for idx_u, tid in enumerate(uniq_k.tolist()):
        c_i = int(cnt_k[idx_u])
        sh_i = float(share_by_t[idx_u])
        mr_i = float(mean_recv_t[idx_u])
        if c_i < 2 or sh_i < 0.02 or mr_i < 1.35 * global_mean_recv:
            continue
        wk_bonus = 1.0
        if wk_slens_z is not None and 0 <= int(tid) < wk_slens_z.shape[0]:
            zk = float(wk_slens_z[int(tid)])
            if zk > 1.0:
                wk_bonus = 1.0 + 0.25 * min(4.0, zk)
        scored.append((sh_i * (mr_i / max(global_mean_recv, 1e-8)) * wk_bonus, sh_i, int(tid)))

    if not scored:
        return [], 0.0
    scored.sort(key=lambda z: -z[0])

    anchor_set: list[int] = []
    cum_share = 0.0
    for _, sh_i, tid in scored:
        if len(anchor_set) >= max_tokens:
            break
        if anchor_set and sh_i < 0.03 and cum_share >= 0.75:
            break
        anchor_set.append(tid)
        cum_share += sh_i
        if cum_share >= 0.92:
            break

    if not anchor_set:
        return [], 0.0
    am_tr = _fast_isin(x_tr, anchor_set, isin_lut)
    has_anc = (np.cumsum(am_tr.astype(np.int32), axis=1) > 0) if causal else np.broadcast_to(am_tr.any(axis=1, keepdims=True), am_tr.shape)
    if int(has_anc.sum()) < 4 or not (~am_tr).any():
        return [], 0.0
    anc_mass = float((A_h * am_tr[:, None, :]).sum(axis=-1)[has_anc].mean())
    if anc_mass < 0.40:
        return [], 0.0
    return anchor_set, anc_mass


def _sim_last_where(pred_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of v4 `(lookup-last pred_k val_v #t 0)` -> `(values [B, T], found [B, T])`."""
    B_s, T_s = pred_k.shape
    if causal:
        return _sim_latch_val(pred_k, val_v)
    s_idx = np.arange(T_s, dtype=np.int64)[None, :]
    last_pos = np.where(pred_k, s_idx, -1).max(axis=1)
    has_any = last_pos >= 0
    b_idx = np.arange(B_s, dtype=np.int64)
    v_last = np.where(has_any, val_v[b_idx, np.maximum(last_pos, 0)], 0.0)
    return (
        np.broadcast_to(v_last[:, None], (B_s, T_s)).copy(),
        np.broadcast_to(has_any[:, None], (B_s, T_s)).copy(),
    )


def _precompute_last_where_idx(pred_k: np.ndarray, *, causal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(idx_safe, found)` once per predicate for `_apply_last_where_idx`."""
    T_s = pred_k.shape[1]
    t_idx = np.arange(T_s, dtype=np.int64)[None, :]
    if causal:
        last_w = np.maximum.accumulate(np.where(pred_k, t_idx, -1), axis=1)
        return np.maximum(last_w, 0), (last_w >= 0)
    last_pos = np.where(pred_k, t_idx, -1).max(axis=1)
    return np.maximum(last_pos, 0), (last_pos >= 0)


def _apply_last_where_idx(
    idx_safe: np.ndarray, found: np.ndarray, val_v: np.ndarray, *, causal: bool
) -> np.ndarray:
    B_s, T_s = val_v.shape
    if causal:
        b_idx = np.arange(B_s, dtype=np.int64)[:, None]
        return np.where(found, val_v[b_idx, idx_safe], 0.0).astype(np.float64, copy=False)
    b_idx = np.arange(B_s, dtype=np.int64)
    v_last = np.where(found, val_v[b_idx, idx_safe], 0.0)
    return np.broadcast_to(v_last[:, None], (B_s, T_s)).astype(np.float64, copy=True)


def _precompute_soft_eq_index(
    feat_q: np.ndarray,
    feat_k: np.ndarray,
    *,
    causal: bool,
) -> dict[str, Any]:
    """Exact O(B * T) (bool) / O(B * T log T) (int) zero-`[B, T, T]` index for soft-eq attention.

    Since `exp(1_{fk == fq}) in {1, e}`,
        `(attend~ (j) (if (= (at j fk) fq) 1.0 0.0) v_j) = (S_all + (e - 1) * S_eq) / (C_all + (e - 1) * C_eq)`.
    """
    fq = np.asarray(feat_q)
    fk = np.asarray(feat_k)
    B_s, T_s = int(fq.shape[0]), int(fq.shape[1])
    if B_s == 0 or T_s == 0:
        return {"mode": "empty", "shape": (B_s, T_s), "causal": causal}

    # Fast O(B * T) binary path when keys & queries are boolean / {0, 1}
    if fq.dtype == np.bool_ and fk.dtype == np.bool_:
        return {"mode": "bool", "m_q": fq, "m_k": fk, "causal": causal}
    fq_f = fq.astype(np.float64, copy=False)
    fk_f = fk.astype(np.float64, copy=False)
    is_bin = bool(
        np.all((np.abs(fq_f) < 1e-6) | (np.abs(fq_f - 1.0) < 1e-6))
        and np.all((np.abs(fk_f) < 1e-6) | (np.abs(fk_f - 1.0) < 1e-6))
    )
    if is_bin:
        return {"mode": "bool", "m_q": fq_f > 0.5, "m_k": fk_f > 0.5, "causal": causal}

    # Exact O(B * T log T) grouped prefix-sum index for integer / discrete-float streams
    if np.all(np.abs(fq_f - np.rint(fq_f)) < 1e-6) and np.all(np.abs(fk_f - np.rint(fk_f)) < 1e-6):
        q_int = np.rint(fq_f).astype(np.int64)
        k_int = np.rint(fk_f).astype(np.int64)
    else:
        q_int = np.rint(fq_f * 1e6).astype(np.int64)
        k_int = np.rint(fk_f * 1e6).astype(np.int64)

    N_tot = B_s * T_s
    b_flat = np.repeat(np.arange(B_s, dtype=np.int64), T_s)
    t_flat = np.tile(np.arange(T_s, dtype=np.int64), B_s)
    k_flat = k_int.reshape(-1)
    q_flat = q_int.reshape(-1)

    k_min = int(min(int(k_flat.min()), int(q_flat.min())))
    k_max = int(max(int(k_flat.max()), int(q_flat.max())))
    k_span = k_max - k_min + 1
    if B_s * k_span * T_s < (1 << 62):
        pair_k = b_flat * k_span + (k_flat - k_min)
        pair_q = b_flat * k_span + (q_flat - k_min)
    else:
        uniq_k = np.unique(np.concatenate([k_flat, q_flat]))
        uk_span = int(uniq_k.size)
        pair_k = b_flat * uk_span + np.searchsorted(uniq_k, k_flat)
        pair_q = b_flat * uk_span + np.searchsorted(uniq_k, q_flat)

    code_k = pair_k * T_s + t_flat
    order_k = np.argsort(code_k, kind="quicksort")
    code_k_s = code_k[order_k]
    pk_s = pair_k[order_k]
    bk_s = b_flat[order_k]
    jk_s = t_flat[order_k]

    is_start = np.empty(N_tot, dtype=bool)
    is_start[0] = True
    if N_tot > 1:
        is_start[1:] = pk_s[1:] != pk_s[:-1]
    g_starts = np.flatnonzero(is_start)
    g_lens = np.diff(np.append(g_starts, N_tot))
    g_start_of = np.repeat(g_starts, g_lens)
    g_prev = g_start_of - 1
    pos_in_g = np.arange(N_tot, dtype=np.int64) - g_start_of

    t_query_lim = t_flat if causal else np.full(N_tot, T_s - 1, dtype=np.int64)
    code_q = pair_q * T_s + t_query_lim
    idx_q = np.searchsorted(code_k_s, code_q, side="right") - 1
    idx_safe = np.maximum(idx_q, 0)
    hit_q = (idx_q >= 0) & (pk_s[idx_safe] == pair_q)
    if hit_q.any():
        bq_hit = b_flat[hit_q]
        tq_hit = t_flat[hit_q]
        idx_hit = idx_q[hit_q]
        c_eq_hit = (pos_in_g[idx_hit] + 1).astype(np.float64)
    else:
        bq_hit = np.empty(0, dtype=np.int64)
        tq_hit = np.empty(0, dtype=np.int64)
        idx_hit = np.empty(0, dtype=np.int64)
        c_eq_hit = np.empty(0, dtype=np.float64)

    return {
        "mode": "int",
        "shape": (B_s, T_s),
        "causal": causal,
        "bk_s": bk_s,
        "jk_s": jk_s,
        "g_prev": g_prev,
        "has_prev": g_prev >= 0,
        "gp_safe": np.maximum(g_prev, 0),
        "bq_hit": bq_hit,
        "tq_hit": tq_hit,
        "idx_hit": idx_hit,
        "c_eq_hit": c_eq_hit,
    }


def _apply_soft_eq_index(idx_obj: dict[str, Any], val_v: np.ndarray) -> np.ndarray:
    """Apply precomputed O(B * T) / O(B * T log T) soft-eq index to `val_v` `[B, T]`."""
    mode = idx_obj["mode"]
    v_f = np.asarray(val_v, dtype=np.float64)
    if mode == "empty":
        return np.zeros(idx_obj["shape"], dtype=np.float64)
    causal = bool(idx_obj["causal"])
    B_s, T_s = int(v_f.shape[0]), int(v_f.shape[1])
    em1 = math.e - 1.0
    if causal:
        S_all = np.cumsum(v_f, axis=1)
        C_all: np.ndarray | float = np.arange(1, T_s + 1, dtype=np.float64)[None, :]
    else:
        S_all = v_f.sum(axis=1, keepdims=True)
        C_all = float(T_s)

    if mode == "bool":
        m_q: np.ndarray = idx_obj["m_q"]
        m_k: np.ndarray = idx_obj["m_k"]
        if causal:
            S_1 = np.cumsum(np.where(m_k, v_f, 0.0), axis=1)
            C_1 = np.cumsum(m_k.astype(np.float64), axis=1)
        else:
            S_1 = np.where(m_k, v_f, 0.0).sum(axis=1, keepdims=True)
            C_1 = m_k.sum(axis=1, keepdims=True).astype(np.float64)
        S_eq = np.where(m_q, S_1, S_all - S_1)
        C_eq = np.where(m_q, C_1, C_all - C_1)
        return (S_all + em1 * S_eq) / np.maximum(C_all + em1 * C_eq, 1e-12)

    bk_s: np.ndarray = idx_obj["bk_s"]
    jk_s: np.ndarray = idx_obj["jk_s"]
    has_prev: np.ndarray = idx_obj["has_prev"]
    gp_safe: np.ndarray = idx_obj["gp_safe"]
    bq_hit: np.ndarray = idx_obj["bq_hit"]
    tq_hit: np.ndarray = idx_obj["tq_hit"]
    idx_hit: np.ndarray = idx_obj["idx_hit"]
    c_eq_hit: np.ndarray = idx_obj["c_eq_hit"]

    S_eq = np.zeros((B_s, T_s), dtype=np.float64)
    C_eq = np.zeros((B_s, T_s), dtype=np.float64)
    if bq_hit.size > 0:
        cs_v = np.cumsum(v_f[bk_s, jk_s])
        s_grp = cs_v - np.where(has_prev, cs_v[gp_safe], 0.0)
        S_eq[bq_hit, tq_hit] = s_grp[idx_hit]
        C_eq[bq_hit, tq_hit] = c_eq_hit
    return (S_all + em1 * S_eq) / np.maximum(C_all + em1 * C_eq, 1e-12)


def _sim_select_soft_eq(feat_q: np.ndarray, feat_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> np.ndarray:
    """Exact O(B * T) / O(B * T log T) simulation of v4 `(attend~ (j) (if (= (at j fk) fq) 1.0 0.0) (real (at j v)))`."""
    idx_obj = _precompute_soft_eq_index(feat_q, feat_k, causal=causal)
    return _apply_soft_eq_index(idx_obj, val_v)


def _lift_btga_routing_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]],
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    refine_rules: list[tuple[Any, str]] | None,
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    stream_stats: Any | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """bTGA `lookup-last`, `exists?`/`frac`, category `attend~`, `W_g` gate factoring, prev-token copy,
    gated-OV `stream_stats` lag-`0..3` + `W_g` lifter, and R-lens draft copy-suppression (v4)."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 3:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    C = int(lst.out)
    max_set = min(24, max(16, cfg.max_set_tokens))

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, "attn", W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, "attn", W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            return rs_lenses.r_write_dvec(li, site, v_d, W_U_dt)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    can_prev = can_cur_pos
    n_lags = min(4, T) if can_prev else 1
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    N_tr = int(x_tr.size)
    pos_j_bt = np.arange(T, dtype=np.int64)[None, :]
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "btga" or "ov" not in base_run.layers[l]:
            continue
        H, D = ly.heads, ly.head_dim
        ov_all_l = _act_cpu(l, "ov")
        Tq = int(ov_all_l.shape[1])
        last_only_l = (Tq == 1 and T > 1)
        if Tq != T and not last_only_l:
            continue
        ov_tr_l = ov_all_l[:vs]
        ov_va_l = ov_all_l[vs:]
        A_src_l = base_run.layers[l].get("A") if isinstance(base_run.layers[l].get("A"), torch.Tensor) else None

        live_heads = [
            h for h in range(H)
            if any((l, h, c) not in claimed_ov and ly.ov[h, c, 2].any() for c in range(D))
        ]
        if not live_heads:
            if lift_ctx is not None:
                lift_ctx.evict_cpu(l)
            continue

        W_v_bt = ly.ov[live_heads, :, 1].reshape(-1, d).astype(np.float32)
        up_streams = _rank_upstream_streams(
            stream_info, l, "attn", x_tr.shape,
            w_read_mat=W_v_bt,
            a_tr_mat=(ov_tr_l.reshape(-1, H * D) if not last_only_l else None),
            max_k=12, bank_route_w_fn=bank_route_w_fn,
            lift_ctx=lift_ctx, device=dev,
        )

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        # Precompute draft top-1 & O(B * T log T) `has_cs_tr` ONCE per layer (zero `[B, T, T]`!)
        draft_tr_l: np.ndarray | None = None
        draft_va_l: np.ndarray | None = None
        has_cs_tr_l: np.ndarray | None = None
        cs_tr_hits_l: tuple[np.ndarray, np.ndarray] | None = None
        has_cs_va_box: list[np.ndarray] = []
        if (
            lst.causal and can_cur_pos
            and refine_rules is not None and l >= max(1, lst.n_layers // 2)
            and layer_draft_top1 is not None and f"L{l} attn" in base_run.resid
            and A_src_l is not None and Tq == T and C >= V
        ):
            d_all = layer_draft_top1(l, "attn")
            draft_tr_l, draft_va_l = d_all[:vs], d_all[vs:]
            has_cs_tr_l, _ = _strict_past_kv_match(x_tr, draft_tr_l)
            if int(has_cs_tr_l.sum()) >= 6:
                cs_tr_hits_l = np.nonzero(has_cs_tr_l)
            else:
                has_cs_tr_l = None

        # Hoist BOTH `_per_unit_upstream_candidates` calls out of `for h in live_heads:` into ONE layer-wide call!
        all_unclaimed_hc = [
            (h, c)
            for h in live_heads
            for c in range(D)
            if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
        ]
        hc_to_v_up: dict[tuple[int, int], list[tuple[str, dict[str, Any], float]]] = {}
        hc_to_gv_up: dict[tuple[int, int], list[tuple[str, dict[str, Any], float]]] = {}
        if all_unclaimed_hc:
            W_v_layer = np.stack([ly.ov[h, c, 1] for h, c in all_unclaimed_hc], axis=0).astype(np.float32)
            A_ov_layer = (
                ov_tr_l[:, :, [h * D + c for h, c in all_unclaimed_hc]].reshape(-1, len(all_unclaimed_hc))
                if not last_only_l
                else None
            )
            if not last_only_l:
                W_gv_layer = np.stack([(ly.ov[h, c, 0] + ly.ov[h, c, 1]) for h, c in all_unclaimed_hc], axis=0).astype(np.float32)
                layer_v_up, layer_gv_up = _per_unit_upstream_candidates(
                    stream_info, l, "attn", x_tr.shape,
                    None, A_ov_layer,
                    w_read_mats=[W_v_layer, W_gv_layer],
                    top_k_per_unit=32, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
                    lift_ctx=lift_ctx,
                )
                hc_to_v_up = {hc: layer_v_up[i] for i, hc in enumerate(all_unclaimed_hc)}
                hc_to_gv_up = {hc: layer_gv_up[i] for i, hc in enumerate(all_unclaimed_hc)}
            else:
                layer_v_up = _per_unit_upstream_candidates(
                    stream_info, l, "attn", x_tr.shape,
                    W_v_layer, None,
                    top_k_per_unit=32, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
                    lift_ctx=lift_ctx,
                )
                hc_to_v_up = {hc: layer_v_up[i] for i, hc in enumerate(all_unclaimed_hc)}

        for h in live_heads:
            unclaimed_chs = [
                c for c in range(D)
                if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
            ]
            if not unclaimed_chs:
                continue

            # Slice `A[:vs, h]` per-head instead of caching full `[B, H, T, T]` float32 in `_layer_cpu_cache`!
            A_tr_h = A_src_l[:vs, h].detach().float().cpu().numpy() if A_src_l is not None else None

            # 0a. Prev-token (`s = t - 1`) copy head check (strictly on `[:vs]`)
            if A_tr_h is not None and T >= 3 and Tq == T and can_cur_pos:
                prev_diag = np.diagonal(A_tr_h, offset=-1, axis1=1, axis2=2)  # [vs, T-1]
                prev_mass = float(prev_diag.mean())
                idx_t2 = np.arange(2, T)
                non_bos_m = np.maximum(1.0 - A_tr_h[:, idx_t2, 0], 1e-4)
                prev_mass_nobos = float((A_tr_h[:, idx_t2, idx_t2 - 1] / non_bos_m).mean())
                if prev_mass >= 0.40 and prev_mass_nobos >= 0.55 and len(unclaimed_chs) >= max(1, D // 4):
                    ex_pt: Any = ["prev", "in", 1]
                    b_dof_pt = sum(_ov_unit_dof(ly, h, c) for c in unclaimed_chs)
                    e_dof_pt = shrdlu.expr_dof(ex_pt)
                    if not cfg.strict_dof or e_dof_pt < b_dof_pt:
                        cname = _slug_name("prev1", [], decode_token, used_names)
                        gl = f"prev-token copy (mass={prev_mass:.2f}, {len(unclaimed_chs)} OV chs)"
                        u_ids_pt = [f"L{l} OV {h}.{c}" for c in unclaimed_chs]
                        entry_pt = _CircuitEntry(
                            name=cname, kind="btga-prev", expr=ex_pt,
                            units=u_ids_pt, layers=[l],
                            relp_score=float(scores["ov"][l, h, unclaimed_chs].sum()),
                            bank_dof=b_dof_pt, expr_dof=e_dof_pt,
                            metrics={"basis": "S->S", "prev_mass": round(prev_mass, 3), "n_units": len(unclaimed_chs)},
                            is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h,
                            notes=f"bTGA prev-token copy head: {gl}",
                        )
                        circuits.append(entry_pt)
                        added.append(entry_pt)
                        stream_exprs.append((cname, ex_pt, "btga-prev", gl))
                        for c in unclaimed_chs:
                            claimed_ov.add((l, h, c))
                            layer_taken.add(f"L{l} OV {h}.{c}")
                            lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                            unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                        continue

            # 0b. R-lens draft copy-suppression (`(= top (at j (prev in 1)))`, strict past `j < t`) in late bTGA heads (zero `[B, T, T]`!)
            if (
                draft_tr_l is not None and draft_va_l is not None
                and A_tr_h is not None and refine_rules is not None
                and has_cs_tr_l is not None and cs_tr_hits_l is not None
            ):
                b_i, t_i = cs_tr_hits_l
                cs_mass_sum = 0.0
                for s_ci in range(0, b_i.size, 1024):
                    e_ci = min(b_i.size, s_ci + 1024)
                    bh_c, th_c = b_i[s_ci:e_ci], t_i[s_ci:e_ci]
                    m_c = (x_tr[bh_c] == draft_tr_l[bh_c, th_c][:, None]) & (pos_j_bt < th_c[:, None])
                    cs_mass_sum += float((A_tr_h[bh_c, th_c] * m_c).sum())
                cs_mass_tr = cs_mass_sum / float(b_i.size)
                if cs_mass_tr >= 0.25:
                    dtok_tr = draft_tr_l[b_i, t_i]
                    valid_d = (dtok_tr >= 0) & (dtok_tr < C)
                    if valid_d.any():
                        b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dtok_tr[valid_d]
                        Wo_sel = ly.ov[h, unclaimed_chs, 2].astype(np.float64)
                        Wo_eff = (
                            Wo_sel @ rs_lenses.r_conditioned(l, "attn", W_U_dt).T
                            if rs_lenses is not None
                            else Wo_sel
                        )
                        u_d = lst.reads[tok_v].astype(np.float64)
                        ov_sel = ov_tr_l[b_v, t_v][:, [h * D + c for c in unclaimed_chs]].astype(np.float64)
                        dots = ov_sel * (u_d @ Wo_eff.T)
                        supp_chs = [
                            unclaimed_chs[k_i] for k_i in range(len(unclaimed_chs))
                            if float(dots[:, k_i].mean()) < -1e-4 and float((dots[:, k_i] < 0).mean()) >= 0.60
                        ]
                        if supp_chs:
                            w_cs = float(_round_clean(abs(float(dots[:, [unclaimed_chs.index(c) for c in supp_chs]].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)))
                            if w_cs >= 0.05:
                                if not has_cs_va_box:
                                    has_cs_va_box.append(_strict_past_kv_match(x_va, draft_va_l)[0])
                                has_cs_va = has_cs_va_box[0]
                                ex_cs_hit: Any = [
                                    "attend",
                                    ["j"],
                                    ["if", ["=", "top", ["at", "j", ["prev", "in", 1]]], 0, float("-inf")],
                                    ["at", "j", ["prev", "in", 1]],
                                    "'none",
                                ]
                                rule_cs = _score_copy_expr(ex_cs_hit, w_cs, polarity="suppress")
                                b_dof_cs = sum(_ov_unit_dof(ly, h, c) for c in supp_chs)
                                e_dof_cs = shrdlu.expr_dof(rule_cs)
                                ok_cs = (not cfg.strict_dof) or (e_dof_cs < b_dof_cs)
                                kl_on_cs, kl_off_cs = None, None
                                if ok_cs and run_causal and n_causal_checks < max_causal_per_layer and has_cs_va.any() and (~has_cs_va).any():
                                    ab_cs = {}
                                    for c in supp_chs:
                                        tr_u = ov_tr_l[:, :, h * D + c]
                                        off_v = float(tr_u[~has_cs_tr_l].mean()) if (~has_cs_tr_l).any() else float(tr_u.mean())
                                        ab_cs[f"L{l} OV {h}.{c}"] = torch.full((1, T), off_v, device=dev, dtype=dt)
                                    assert val_kl_on_off is not None
                                    kl_on_cs, kl_off_cs = val_kl_on_off(has_cs_va, ablate=ab_cs)
                                    n_causal_checks += 1
                                    if kl_on_cs <= max(1e-5, 1.3 * kl_off_cs):
                                        ok_cs = False
                                if ok_cs:
                                    cname = _slug_name("copy-supp", [], decode_token, used_names)
                                    gl = f"R-lens draft copy-suppression (mass={cs_mass_tr:.2f}, w=-{w_cs}, {len(supp_chs)} OVs)"
                                    u_ids_cs = [f"L{l} OV {h}.{c}" for c in supp_chs]
                                    entry_cs = _CircuitEntry(
                                        name=cname, kind="copy-suppress", expr=rule_cs,
                                        units=u_ids_cs, layers=[l],
                                        relp_score=float(scores["ov"][l, h, supp_chs].sum()),
                                        bank_dof=b_dof_cs, expr_dof=e_dof_cs,
                                        ablate_kl=None if kl_on_cs is None else round(kl_on_cs, 5),
                                        control_kl=None if kl_off_cs is None else round(kl_off_cs, 5),
                                        metrics={"basis": "R->R", "cs_mass": round(cs_mass_tr, 3), "n_units": len(supp_chs)},
                                        is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h,
                                        score_expr=rule_cs,
                                        notes=f"[R->R] bTGA draft copy-suppression: {gl}",
                                    )
                                    circuits.append(entry_cs)
                                    added.append(entry_cs)
                                    refine_rules.append((rule_cs, gl))
                                    for c in supp_chs:
                                        claimed_ov.add((l, h, c))
                                        layer_taken.add(f"L{l} OV {h}.{c}")
                                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                                    unclaimed_chs = [c for c in unclaimed_chs if c not in supp_chs]
                                    if not unclaimed_chs:
                                        continue

            if l in btga_credits:
                pmag_h = btga_credits[l][0][h]
                k_scores = pmag_h.sum(axis=0)
                q_scores = pmag_h.sum(axis=1)
            else:
                k_scores = scores["k"][l, h, :D]
                q_scores = scores["q"][l, h, :D]
            top_ks = [int(kj) for kj in np.argsort(-k_scores)[: min(6, D)] if float(np.linalg.norm(ly.k[h, kj])) > 1e-6]
            top_qs = [int(qi) for qi in np.argsort(-q_scores)[: min(6, D)] if float(np.linalg.norm(ly.q[h, qi])) > 1e-6]

            k_preds: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            seen_kp: set[tuple[Any, ...]] = set()
            anchor_toks_h: list[int] = []
            anchor_mass_h: float = 0.0

            def _add_k_toks(toks: list[int], *, prepend: bool = False, tag_prefix: str = "") -> None:
                if not toks:
                    return
                t_c = list(dict.fromkeys(int(t) for t in toks))[:max_set]
                tk = ("tok", tuple(t_c))
                if tk in seen_kp:
                    return
                m_tr = _fast_isin(x_tr, t_c, isin_lut)
                if int(m_tr.sum()) < 2 or int(m_tr.sum()) >= int(x_tr.size) - 2:
                    return
                seen_kp.add(tk)
                m_va = _fast_isin(x_va, t_c, isin_lut)
                gl_k = f"{tag_prefix}{_gloss_tokens(t_c[:3], decode_token)}"
                item_k = (_in_set("in", t_c), m_tr, m_va, t_c, [], gl_k)
                if prepend:
                    k_preds.insert(0, item_k)
                else:
                    k_preds.append(item_k)

            wk_slens_z_h: np.ndarray | None = None
            if top_ks:
                W_k_top = np.stack([ly.k[h, kj] for kj in top_ks], axis=0).astype(np.float32)
                sr_k = _sr_batch(l, W_k_top)
                sr_kf = sr_k.float()
                sr_k_mu = sr_kf.mean(dim=-1, keepdim=True)
                sr_k_sd = sr_kf.std(dim=-1, correction=0, keepdim=True).clamp_min(1e-8)
                wk_slens_z_h = ((sr_kf - sr_k_mu).abs() / sr_k_sd).amax(dim=0).cpu().numpy()
                k_pks = _extract_slens_peaks_batch(sr_k, max_tokens=max_set)
                del sr_k, sr_kf
                for kp_pos, _ in k_pks:
                    _add_k_toks(kp_pos[:4])
                    if kp_pos:
                        _add_k_toks([kp_pos[0]])

            # Extract high-mass non-BOS anchor/function-word key tokens directly from `A_tr_h`
            # (cross-checked against `W_k` S-lens z-scores) and prepend to `k_preds`!
            if A_tr_h is not None and Tq == T and T >= 3:
                anchor_toks_h, anchor_mass_h = _extract_anchor_sink_tokens(
                    A_tr_h, x_tr,
                    causal=lst.causal, max_tokens=min(12, max_set),
                    wk_slens_z=wk_slens_z_h, isin_lut=isin_lut,
                )
                if anchor_toks_h:
                    if len(anchor_toks_h) > 4:
                        _add_k_toks(anchor_toks_h[:4], prepend=True, tag_prefix="anchor:")
                    _add_k_toks(anchor_toks_h, prepend=True, tag_prefix="anchor:")

            if lift_ctx is not None:
                ov_sl_h = lift_ctx.ov_slens_peaks(
                    l, [h * D + c for c in unclaimed_chs], max_tokens=max_set, need_spectral=(V >= 64),
                )
                v_pks = ov_sl_h["v_peaks"]
                g_pks = ov_sl_h["g_peaks"]
            else:
                W_v_h = np.stack([ly.ov[h, c, 1] for c in unclaimed_chs], axis=0).astype(np.float32)
                sr_v = _sr_batch(l, W_v_h)
                v_pks = _extract_slens_peaks_batch(sr_v, max_tokens=max_set)
                del sr_v
                # Also compute batched S-lens on W_g (OV sigmoid gate) to factor gated bTGA OV banks!
                W_g_h = np.stack([ly.ov[h, c, 0] for c in unclaimed_chs], axis=0).astype(np.float32)
                sr_g = _sr_batch(l, W_g_h)
                g_pks = _extract_slens_peaks_batch(sr_g, max_tokens=max_set)
                del sr_g

            for vp_pos, vp_neg in v_pks:
                _add_k_toks(vp_pos[:4])
                _add_k_toks(vp_neg[:4])
                if vp_pos:
                    _add_k_toks([vp_pos[0]])

            for sn, si in up_streams:
                if si["bool_tr"].any() and (~si["bool_tr"]).any():
                    s_ex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                    k_preds.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))

            head_cands: list[dict[str, Any]] = []

            for p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl in k_preds[:8]:
                if lst.causal:
                    ex_tr = (np.cumsum(pm_tr.astype(np.int32), axis=1) > 0).astype(np.float64)
                    denom = np.arange(1, T + 1, dtype=np.float64)[None, :]
                    fr_tr = np.cumsum(pm_tr.astype(np.float64), axis=1) / denom
                    _mk_ex_va = lambda _pmv=pm_va: (np.cumsum(_pmv.astype(np.int32), axis=1) > 0).astype(np.float64)
                    _mk_fr_va = lambda _pmv=pm_va, _dn=denom: np.cumsum(_pmv.astype(np.float64), axis=1) / _dn
                else:
                    ex_tr = np.broadcast_to(pm_tr.any(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    fr_tr = np.broadcast_to(pm_tr.mean(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    _mk_ex_va = lambda _pmv=pm_va: np.broadcast_to(_pmv.any(axis=1, keepdims=True), _pmv.shape).astype(np.float64)
                    _mk_fr_va = lambda _pmv=pm_va: np.broadcast_to(_pmv.mean(axis=1, keepdims=True), _pmv.shape).astype(np.float64)
                is_anc_ef = p_gl.startswith("anchor:")
                head_cands.append({
                    "sub_kind": "anchor-sink" if is_anc_ef else "exists", "expr": ["exists?", p_ex],
                    "f_tr": ex_tr, "make_f_va": _mk_ex_va, "base_tr": pm_tr.astype(np.float64), "min_gain": 0.08,
                    "tids": p_tids[:2], "deps": p_deps, "gl": f"exists?({p_gl})", "is_real": False,
                    "stream_kind": "bool",
                    "target_chs": unclaimed_chs,
                    "anchor_mass": anchor_mass_h if is_anc_ef else 0.0,
                })
                head_cands.append({
                    "sub_kind": "anchor-sink" if is_anc_ef else "frac", "expr": ["frac", p_ex],
                    "f_tr": fr_tr, "make_f_va": _mk_fr_va, "base_tr": pm_tr.astype(np.float64), "min_gain": 0.08,
                    "tids": p_tids[:2], "deps": p_deps, "gl": f"frac({p_gl})", "is_real": True,
                    "stream_kind": "real",
                    "target_chs": unclaimed_chs,
                    "anchor_mass": anchor_mass_h if is_anc_ef else 0.0,
                })

            # Hoist `last_where` indices ONCE per `k_preds[:4]` (4 calls instead of 1,024!)
            lw_idx_tr_list: list[tuple[np.ndarray, np.ndarray]] = (
                [_precompute_last_where_idx(pm_tr, causal=lst.causal) for _, pm_tr, *_ in k_preds[:4]]
                if can_cur_pos
                else []
            )
            lw_idx_va_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def _get_lw_idx_va(pi_k: int, pm_va_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                res = lw_idx_va_cache.get(pi_k)
                if res is None:
                    res = _precompute_last_where_idx(pm_va_k, causal=lst.causal)
                    lw_idx_va_cache[pi_k] = res
                return res

            # Hoist O(B * T) / O(B * T log T) soft-eq index ONCE per `q_up[:4]` OUTSIDE `for idx_c` (zero `[B, T, T]`!)
            q_up_hoisted: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            idx_va_by_sn: dict[str, dict[str, Any]] = {}
            if up_streams and top_qs and top_ks:
                q_up_raw = [(sn, si) for sn, si in up_streams if si["kind"] in ("bool", "int")][:4]
                for sn_q, si_q in q_up_raw:
                    fq_tr = si_q["act_tr"] if si_q["kind"] == "int" else si_q["bool_tr"]
                    idx_tr_q = _precompute_soft_eq_index(fq_tr, fq_tr, causal=lst.causal)
                    q_up_hoisted.append((sn_q, si_q, idx_tr_q))

            def _get_idx_va_q(sn_q: str, si_q: dict[str, Any]) -> dict[str, Any]:
                idx_v = idx_va_by_sn.get(sn_q)
                if idx_v is None:
                    fq_va = si_q["act_va"] if si_q["kind"] == "int" else si_q["bool_va"]
                    idx_v = _precompute_soft_eq_index(fq_va, fq_va, causal=lst.causal)
                    idx_va_by_sn[sn_q] = idx_v
                return idx_v

            head_up_per_ch = [hc_to_v_up.get((h, c), []) for c in unclaimed_chs]
            anchor_set_s = set(anchor_toks_h)
            for idx_c, c in enumerate(unclaimed_chs):
                val_cands_c: list[tuple[Any, np.ndarray, Callable[[], np.ndarray], list[int], list[str], str, str]] = []
                vp_pos, vp_neg = v_pks[idx_c]
                seen_vt: set[tuple[int, ...]] = set()
                v_tok_proposals: list[list[int]] = [vp_pos[:4], vp_neg[:4]]
                if anchor_set_s:
                    # Also propose `W_v` tokens restricted to the `A_h` anchor set (key-subset values!)
                    vp_anc_p = [t for t in vp_pos if t in anchor_set_s][:4]
                    vp_anc_n = [t for t in vp_neg if t in anchor_set_s][:4]
                    if vp_anc_p:
                        v_tok_proposals.insert(0, vp_anc_p)
                    if vp_anc_n:
                        v_tok_proposals.insert(1, vp_anc_n)
                for vt in v_tok_proposals:
                    if vt:
                        vk_t = tuple(int(t) for t in vt)
                        if vk_t in seen_vt:
                            continue
                        seen_vt.add(vk_t)
                        vm_tr = _fast_isin(x_tr, vt, isin_lut).astype(np.float64)
                        if 2 <= int(vm_tr.sum()) < int(x_tr.size) - 2:
                            _vm_va_box: list[np.ndarray] = []

                            def _get_vm_va(_vt: list[int] = vt, _box: list[np.ndarray] = _vm_va_box) -> np.ndarray:
                                if not _box:
                                    _box.append(_fast_isin(x_va, _vt, isin_lut).astype(np.float64))
                                return _box[0]

                            val_cands_c.append((
                                ["if", _in_set("in", vt), 1.0, 0.0],
                                vm_tr, _get_vm_va, vt[:2], [], _gloss_tokens(vt[:2], decode_token), "real",
                            ))
                seen_val_up: set[str] = set()
                for sn, si, sc_up in head_up_per_ch[idx_c][:8]:
                    if sc_up < 0.12 or sn in seen_val_up:
                        continue
                    seen_val_up.add(sn)
                    s_kind_v = str(si.get("kind", "real"))
                    sv_tr = si["act_tr"].astype(np.float64) if s_kind_v in ("real", "int") else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"].astype(np.float64) if s_kind_v in ("real", "int") else si["bool_va"].astype(np.float64)
                    val_cands_c.append((sn, sv_tr, lambda _sv=sv_va: _sv, [], [sn], sn, s_kind_v))

                # v4 `(lookup-last pred_k val_v #t 0.0)` using hoisted `lw_idx_tr_list` + lazy `va`!
                if can_cur_pos and val_cands_c:
                    for pi_k, (p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl) in enumerate(k_preds[:4]):
                        idx_s_tr, fnd_tr = lw_idx_tr_list[pi_k]
                        is_anc_k = p_gl.startswith("anchor:")
                        sk_tag = "anchor-sink" if is_anc_k else "lookup-last"
                        for v_ex, vv_tr, get_vv_va, v_tids, v_deps, v_gl, v_kind in val_cands_c[:3]:
                            v_is_real = v_kind == "real"
                            lw_tr = _apply_last_where_idx(idx_s_tr, fnd_tr, vv_tr, causal=lst.causal)
                            lw_def: Any = 0.0 if v_kind == "real" else (0 if v_kind == "int" else False)
                            ex_lw: Any = ["lookup-last", p_ex, v_ex, "#t", lw_def]
                            head_cands.append({
                                "sub_kind": sk_tag, "expr": ex_lw,
                                "f_tr": lw_tr,
                                "make_f_va": lambda _pk=pi_k, _pmv=pm_va, _gv=get_vv_va: _apply_last_where_idx(
                                    *_get_lw_idx_va(_pk, _pmv), _gv(), causal=lst.causal
                                ),
                                "base_tr": vv_tr, "base2_tr": pm_tr.astype(np.float64), "min_gain": 0.06,
                                "tids": p_tids[:1] + v_tids[:1], "deps": list(dict.fromkeys(p_deps + v_deps)),
                                "gl": f"lookup-last({p_gl} -> {v_gl})", "is_real": v_is_real,
                                "stream_kind": v_kind,
                                "target_chs": [c],
                                "anchor_mass": anchor_mass_h if is_anc_k else 0.0,
                            })

                # Uniform-over-anchors `(attend (j) (if (at j pred_k) 0 -inf) (at j val_v) 0.0)` (also legal on NoPE btga!)
                if anchor_toks_h and val_cands_c:
                    for p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl in k_preds[:2]:
                        if not p_gl.startswith("anchor:"):
                            continue
                        for v_ex, vv_tr, get_vv_va, v_tids, v_deps, v_gl, v_kind in val_cands_c[:3]:
                            v_is_real = v_kind == "real"
                            mw_tr = _sim_mean_where(pm_tr, vv_tr, causal=lst.causal)
                            v_at_j_a = ["at", "j", v_ex] if v_is_real else ["real", ["at", "j", v_ex]]
                            ex_anc: Any = ["attend", ["j"], ["if", ["at", "j", p_ex], 0, float("-inf")], v_at_j_a, 0.0]
                            head_cands.append({
                                "sub_kind": "anchor-sink", "expr": ex_anc,
                                "f_tr": mw_tr,
                                "make_f_va": lambda _pmv=pm_va, _gv=get_vv_va: _sim_mean_where(_pmv, _gv(), causal=lst.causal),
                                "base_tr": vv_tr, "base2_tr": pm_tr.astype(np.float64), "min_gain": 0.06,
                                "tids": p_tids[:1] + v_tids[:1], "deps": list(dict.fromkeys(p_deps + v_deps)),
                                "gl": f"attend-anchor({p_gl} -> {v_gl})", "is_real": True,
                                "stream_kind": "real",
                                "target_chs": [c],
                                "anchor_mass": anchor_mass_h,
                            })

                # Category / rep soft induction using hoisted O(B * T) / O(B * T log T) soft-eq index + lazy `va`!
                if q_up_hoisted and val_cands_c:
                    for sn_q, si_q, idx_tr_q in q_up_hoisted:
                        for v_ex, vv_tr, get_vv_va, v_tids, v_deps, v_gl, v_kind in val_cands_c[:2]:
                            v_is_real = v_kind == "real"
                            ind_tr = _apply_soft_eq_index(idx_tr_q, vv_tr)
                            v_at_j = ["at", "j", v_ex] if v_is_real else ["real", ["at", "j", v_ex]]
                            ex_ci: Any = ["attend~", ["j"], ["if", ["=", ["at", "j", sn_q], sn_q], 1.0, 0.0], v_at_j]
                            head_cands.append({
                                "sub_kind": "rep-ind", "expr": ex_ci,
                                "f_tr": ind_tr,
                                "make_f_va": lambda _sn=sn_q, _si=si_q, _gv=get_vv_va: _apply_soft_eq_index(
                                    _get_idx_va_q(_sn, _si), _gv()
                                ),
                                "base_tr": vv_tr, "min_gain": 0.06,
                                "tids": v_tids[:2], "deps": list(dict.fromkeys([sn_q, *v_deps])),
                                "gl": f"rep-ind({sn_q} -> {v_gl})", "is_real": True,
                                "stream_kind": "real",
                                "target_chs": [c],
                            })

            # Precompute `Y_tr_c32` and `y_ss_h` ONCE per head + precompute per-channel `W_g` masks!
            min_r2_tr_bt = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bt = 0.68 if (V is not None and V <= 32) else 0.25
            r2_screen_bt = min_r2_tr_bt - 1e-3

            Y_tr_h32 = np.ascontiguousarray(ov_tr_l[:, :, h * D : (h + 1) * D].reshape(-1, D).T, dtype=np.float32)
            y_tr_mu_h = Y_tr_h32.mean(axis=1, dtype=np.float64)
            Y_tr_c64_tmp = Y_tr_h32.astype(np.float64) - y_tr_mu_h[:, None]
            y_ss_h = np.einsum("dn,dn->d", Y_tr_c64_tmp, Y_tr_c64_tmp)
            Y_tr_c32 = np.ascontiguousarray(Y_tr_c64_tmp, dtype=np.float32)
            del Y_tr_c64_tmp
            valid_ch_h = y_ss_h >= 1e-10

            y_tr64_h: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
            y_va64_h: dict[int, np.ndarray] = {}

            def _get_y_tr64_bt(c_id: int) -> tuple[np.ndarray, np.ndarray, float]:
                res = y_tr64_h.get(c_id)
                if res is None:
                    a_tr_c = ov_tr_l[:, :, h * D + c_id].astype(np.float64)
                    y_f_c = a_tr_c.reshape(-1)
                    y_c_c = y_f_c - y_f_c.mean()
                    y_ss_c = float(np.dot(y_c_c, y_c_c))
                    res = (a_tr_c, y_c_c, y_ss_c)
                    y_tr64_h[c_id] = res
                return res

            def _get_y_va64_bt(c_id: int) -> np.ndarray:
                res = y_va64_h.get(c_id)
                if res is None:
                    res = ov_va_l[:, :, h * D + c_id].astype(np.float64)
                    y_va64_h[c_id] = res
                return res

            x_tr_g_ref = x_tr[:, -1:] if last_only_l else x_tr
            x_va_g_ref = x_va[:, -1:] if last_only_l else x_va
            g_mask_by_ch: dict[int, tuple[list[int], np.ndarray]] = {}
            g_va_mask_by_ch: dict[int, np.ndarray] = {}
            for idx_c, c in enumerate(unclaimed_chs):
                if g_pks[idx_c][0]:
                    g_toks_c = g_pks[idx_c][0][:4]
                    gm_tr_c = _fast_isin(x_tr_g_ref, g_toks_c, isin_lut)
                    if gm_tr_c.any() and (~gm_tr_c).any():
                        g_mask_by_ch[c] = (g_toks_c, gm_tr_c)

            def _get_gm_va(c_id: int, g_toks_c: list[int]) -> np.ndarray:
                res = g_va_mask_by_ch.get(c_id)
                if res is None:
                    res = _fast_isin(x_va_g_ref, g_toks_c, isin_lut)
                    g_va_mask_by_ch[c_id] = res
                return res

            winners_h: list[dict[str, Any]] = []
            for hc in head_cands:
                f_tr_e = hc["f_tr"][:, -1:] if last_only_l else hc["f_tr"]
                f_tr_flat = f_tr_e.reshape(-1)
                f_mu = float(f_tr_flat.mean())
                fc32 = np.asarray(f_tr_flat - f_mu, dtype=np.float32)
                fss32 = float(np.dot(fc32, fc32))
                if fss32 < 1e-14:
                    continue
                b1_tr_e = hc["base_tr"][:, -1:] if last_only_l else hc["base_tr"]
                b2_tr_e = (hc["base2_tr"][:, -1:] if last_only_l else hc["base2_tr"]) if "base2_tr" in hc else None

                f_va_full_box: list[np.ndarray] = []

                def _get_hc_f_va(_hc: dict[str, Any] = hc, _box: list[np.ndarray] = f_va_full_box) -> tuple[np.ndarray, np.ndarray]:
                    if not _box:
                        fv_full = _hc["make_f_va"]()
                        _box.append(fv_full)
                        _box.append(fv_full[:, -1:] if last_only_l else fv_full)
                    return _box[0], _box[1]

                best_ch = -1
                best_r2_tr = 0.0
                best_ex = hc["expr"]
                best_f_tr_e = f_tr_e
                best_gl = hc["gl"]
                best_real = hc["is_real"]
                best_g_toks: list[int] | None = None
                best_a_tr: np.ndarray | None = None
                hc_sk = str(hc.get("stream_kind", "real" if hc["is_real"] else "bool"))
                gate_else: Any = 0.0 if hc_sk == "real" else (0 if hc_sk == "int" else "#f")

                t_chs = hc["target_chs"]
                if len(t_chs) > 1:
                    t_arr = np.asarray(t_chs, dtype=np.int64)
                    dots_all = (Y_tr_c32[t_arr] @ fc32).astype(np.float64)
                    r2_fast_map = {
                        int(t_chs[i]): (float(dots_all[i] * dots_all[i]) / (fss32 * float(y_ss_h[t_chs[i]])) if bool(valid_ch_h[t_chs[i]]) else 0.0)
                        for i in range(len(t_chs))
                    }
                else:
                    c0 = t_chs[0]
                    if bool(valid_ch_h[c0]):
                        d0 = float(np.dot(fc32, Y_tr_c32[c0]))
                        r2_fast_map = {c0: (d0 * d0) / (fss32 * float(y_ss_h[c0]))}
                    else:
                        r2_fast_map = {c0: 0.0}

                for c in t_chs:
                    if not bool(valid_ch_h[c]) or f"L{l} OV {h}.{c}" in layer_taken:
                        continue
                    r2_t_est = r2_fast_map[c]
                    g_info = g_mask_by_ch.get(c)
                    r2_gt_est = 0.0
                    fg_tr_c: np.ndarray | None = None
                    if g_info is not None:
                        g_toks_c, gm_tr_c = g_info
                        fg_tr_c = np.where(gm_tr_c, f_tr_e, 0.0)
                        fg_flat = fg_tr_c.reshape(-1)
                        fg_c32 = np.asarray(fg_flat - float(fg_flat.mean()), dtype=np.float32)
                        fg_ss32 = float(np.dot(fg_c32, fg_c32))
                        if fg_ss32 >= 1e-14:
                            dg = float(np.dot(fg_c32, Y_tr_c32[c]))
                            r2_gt_est = (dg * dg) / (fg_ss32 * float(y_ss_h[c]))

                    if max(r2_t_est, r2_gt_est) < r2_screen_bt:
                        continue

                    a_tr, y_c, y_ss = _get_y_tr64_bt(c)
                    if y_ss < 1e-10:
                        continue
                    r2_t = _unsigned_r2_1d(f_tr_e, y_c, y_ss)
                    cand_ex, cand_f_tr_e, cand_gl, cand_real = hc["expr"], f_tr_e, hc["gl"], hc["is_real"]
                    cand_g_toks: list[int] | None = None

                    # Decide W_g OV sigmoid gate factoring strictly on train `x_tr` (zero `x_va` leakage).
                    if g_info is not None and fg_tr_c is not None and r2_gt_est >= max(r2_screen_bt, r2_t + 0.055):
                        g_toks_c, _ = g_info
                        r2_gt = _unsigned_r2_1d(fg_tr_c, y_c, y_ss)
                        if r2_gt >= max(min_r2_tr_bt, r2_t + 0.06):
                            r2_t = r2_gt
                            cand_ex = ["if", _in_set("in", g_toks_c), hc["expr"], gate_else]
                            cand_f_tr_e = fg_tr_c
                            cand_gl = f"gated({_gloss_tokens(g_toks_c[:2], decode_token)}) & {hc['gl']}"
                            cand_g_toks = g_toks_c

                    if r2_t < min_r2_tr_bt or r2_t <= best_r2_tr:
                        continue
                    r2_b1 = _unsigned_r2_1d(b1_tr_e, y_c, y_ss)
                    r2_b2 = _unsigned_r2_1d(b2_tr_e, y_c, y_ss) if b2_tr_e is not None else 0.0
                    if r2_t < max(r2_b1, r2_b2) + hc["min_gain"]:
                        continue
                    best_ch = c
                    best_r2_tr = r2_t
                    best_ex, best_f_tr_e, best_gl, best_real, best_g_toks, best_a_tr = (
                        cand_ex, cand_f_tr_e, cand_gl, cand_real, cand_g_toks, a_tr
                    )

                if best_ch >= 0:
                    assert best_a_tr is not None
                    fv_full, fv_e = _get_hc_f_va()
                    if best_g_toks is not None:
                        gm_va_e = _get_gm_va(best_ch, best_g_toks)
                        if last_only_l:
                            best_f_tr_full = np.where(_fast_isin(x_tr, best_g_toks, isin_lut), hc["f_tr"], 0.0)
                            best_f_va_full = np.where(_fast_isin(x_va, best_g_toks, isin_lut), fv_full, 0.0)
                            best_f_va_e = np.where(gm_va_e, fv_e, 0.0)
                        else:
                            best_f_tr_full = best_f_tr_e
                            best_f_va_full = np.where(gm_va_e, fv_full, 0.0)
                            best_f_va_e = best_f_va_full
                    else:
                        best_f_tr_full = hc["f_tr"]
                        best_f_va_full = fv_full
                        best_f_va_e = fv_e
                    best_r2_va = _heldout_r2_1d(best_f_tr_e, best_a_tr, best_f_va_e, _get_y_va64_bt(best_ch))
                    if best_r2_va >= min_r2_va_bt:
                        winners_h.append({
                            **hc, "c": best_ch, "r2_tr": best_r2_tr, "r2_va": best_r2_va,
                            "expr": best_ex,
                            "f_tr": best_f_tr_full, "f_tr_e": best_f_tr_e,
                            "f_va": best_f_va_full, "f_va_e": best_f_va_e,
                            "gl": best_gl, "is_real": best_real, "stream_kind": hc_sk,
                        })

            winners_h.sort(key=lambda z: -z["r2_tr"])
            pending_bt: list[dict[str, Any]] = []
            for w_item in winners_h:
                seed_uid = f"L{l} OV {h}.{w_item['c']}"
                if seed_uid in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    w_item["f_tr_e"][..., None], w_item["f_va_e"][..., None], vs,
                    [seed_uid], layer_taken,
                    min_r2_tr=0.30, min_r2_va=0.25, max_units=96, device=dev,
                    layer_cache=rcache, site_filter="ov",
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                ex_w = w_item["expr"]
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_w)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                mask_tr = np.abs(w_item["f_tr_e"]) > 1e-4
                mask_va = np.abs(w_item["f_va_e"]) > 1e-4
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        tr_u = ov_tr_l[:, :, hi * D + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, Tq), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    mask_kl = mask_va if not last_only_l else mask_va[:, 0]
                    kl_on, kl_off = val_kl_on_off(mask_kl, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                for dep in w_item["deps"]:
                    _mat(dep)

                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_dir_sum += info_w[2]
                        w_r_sum += _rw_d(info_w[0], info_w[1], info_w[2])
                    layer_taken.add(u_s.rstrip("+-"))
                pending_bt.append({
                    "w_item": w_item, "kept_units": kept_units, "b_dof": b_dof, "e_dof": e_dof,
                    "kl_on": kl_on, "kl_off": kl_off, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
                })

            if pending_bt:
                bt_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_bt], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_bt, bt_sharps):
                    w_item = p_it["w_item"]
                    kept_units = p_it["kept_units"]
                    w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                    cname = _slug_name(w_item["sub_kind"], w_item["tids"][:2], decode_token, used_names)
                    gl = f"{w_item['gl']} (r2_tr={w_item['r2_tr']:.2f}, r2_va={w_item['r2_va']:.2f})"

                    sk_w = str(w_item.get("stream_kind", "real" if w_item["is_real"] else "bool"))
                    s_expr = None
                    if pol_r in ("boost", "suppress") and tgt_r and sk_w == "bool":
                        w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                        if float(w_eff) > 0.05:
                            s_expr = _score_vote_expr(
                                cname, tgt_r, float(w_eff), polarity=pol_r,
                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                            )
                            combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                    bt_metrics: dict[str, Any] = {
                        "basis": "S->R" if pol_r != "none" else "S->S",
                        "sub_kind": w_item["sub_kind"],
                        "r2_tr": round(float(w_item["r2_tr"]), 4), "r2_va": round(float(w_item["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                    }
                    if float(w_item.get("anchor_mass", 0.0)) > 0.0:
                        bt_metrics["anchor_mass"] = round(float(w_item["anchor_mass"]), 3)
                    entry = _CircuitEntry(
                        name=cname, kind="btga-route", expr=w_item["expr"],
                        units=kept_units, layers=[l],
                        relp_score=float(scores["ov"][l, h, w_item["c"]]),
                        bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics=bt_metrics,
                        is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h if len(kept_units) == 1 else None,
                        recruited=True,
                        score_expr=s_expr,
                        notes=f"bTGA {w_item['sub_kind']} routing ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, w_item["expr"], "btga-route", gl))
                    stream_info[cname] = {
                        "kind": sk_w,
                        "act_tr": w_item["f_tr"], "act_va": w_item["f_va"],
                        "bool_tr": np.abs(w_item["f_tr"]) > 1e-4, "bool_va": np.abs(w_item["f_va"]) > 1e-4,
                        "gloss": gl, "layer": l, "sublayer": "attn",
                        "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                    }
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                        unit_to_stream[bu] = cname
                        pts = bu.split()
                        if pts[1] == "OV":
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            claimed_ov.add((l, hi, ci))

            # --- bTGA Gated-OV `stream_stats` lag-`0..3`, `ngram_triggers`, per-unit upstream & bipolar `(cond ...)` ---
            if not last_only_l:
                rem_chs = [
                    (idx_c, c) for idx_c, c in enumerate(unclaimed_chs)
                    if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken
                ]
                ov_wins_bt: list[dict[str, Any]] = []
                raw_bipolar_bt: list[dict[str, Any]] = []
                min_r2_tr_ov = 0.45 if (V is not None and V <= 32) else (0.18 if (V is not None and V > 256) else 0.25)
                min_r2_va_ov = 0.40 if (V is not None and V <= 32) else (0.15 if (V is not None and V > 256) else 0.20)
                ov_up_per_unit = [hc_to_gv_up.get((h, c), []) for _, c in rem_chs]

                for r_idx, (idx_c, c) in enumerate(rem_chs):
                    u = h * D + c
                    a_tr_raw = ov_tr_l[:, :, u].astype(np.float64)
                    a_va_raw = ov_va_l[:, :, u].astype(np.float64)
                    if float(a_tr_raw.std()) < 1e-5:
                        continue
                    p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
                    pole_signs = [1] if p_max >= n_max else [-1]
                    if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                        pole_signs.append(-pole_signs[0])
                    b_dof_u = _ov_unit_dof(ly, h, c)
                    g_pk_c = g_pks[idx_c][0]
                    v_pk_p, v_pk_n = v_pks[idx_c]
                    wv_row_c = ly.ov[h, c, 1].astype(np.float64)
                    pole_wins_bt: dict[int, dict[str, Any]] = {}

                    for sgn in pole_signs:
                        a_tr_p = a_tr_raw * sgn
                        a_va_p = a_va_raw * sgn
                        y_f = a_tr_p.reshape(-1)
                        y_c = y_f - y_f.mean()
                        y_ss = float(np.dot(y_c, y_c))
                        if y_ss < 1e-10:
                            continue

                        cands_ov: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str], float]] = []
                        seen_od: set[tuple[Any, ...]] = set()
                        g_masks_c: list[tuple[list[int], np.ndarray, float]] = []

                        def _add_ov_lag(toks_raw: list[int], lk: int, is_gate: bool = False) -> None:
                            if not toks_raw or lk >= n_lags:
                                return
                            sub = _greedy_prune_tokens(
                                toks_raw, pos_maps_lags[lk], y_c, y_ss,
                                max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                            )
                            if not sub:
                                return
                            desc_o = ("tok", lk, tuple(sub))
                            if desc_o in seen_od:
                                return
                            m_tr = _fast_isin(x_tr_lags[lk], sub, isin_lut)
                            n_m = int(m_tr.sum())
                            if n_m < 2 or n_m >= N_tr - 2:
                                return
                            seen_od.add(desc_o)
                            r2_s = _bin_pos_r2(n_m, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                            cands_ov.append((desc_o, m_tr.astype(np.float64), sub, [], 0.0))
                            if is_gate and lk == 0:
                                g_masks_c.append((sub, m_tr, r2_s))

                        _add_ov_lag(g_pk_c, 0, is_gate=True)
                        _add_ov_lag(v_pk_p if sgn > 0 else v_pk_n, 0, is_gate=False)
                        for lk in range(n_lags):
                            st_t = _stream_lag_toks(stream_stats, l, "ov", u, sgn, lk, max_set)
                            if st_t:
                                _add_ov_lag(st_t, lk, is_gate=(lk == 0))
                        if stream_stats is None:
                            emp0 = (
                                lift_ctx.top_firing_tokens(l, "ov", u, sgn, 0, a_tr_p, x_tr, max_tokens=max_set)
                                if lift_ctx is not None
                                else _top_firing_tokens(a_tr_p, x_tr, max_tokens=max_set, pos_map=pos_maps_lags[0])
                            )
                            _add_ov_lag(emp0, 0, is_gate=True)

                        # Mined n-gram / skip-bigram triggers + greedy union of up to 4 co-firing n-grams
                        ng_cands_bt = (
                            _stream_ngram_cands(stream_stats, l, "ov", u, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
                            if can_prev
                            else []
                        )
                        for desc_ng, m_ng, tids_ng in ng_cands_bt:
                            if desc_ng not in seen_od:
                                seen_od.add(desc_ng)
                                cands_ov.append((desc_ng, m_ng.astype(np.float64), tids_ng[:3], [], 0.0))
                        for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_bt, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                            if u_desc not in seen_od:
                                seen_od.add(u_desc)
                                cands_ov.append((u_desc, u_mask.astype(np.float64), u_tids[:3], [], u_req))

                        # Top-10 highest-scoring upstream streams (from GPU top-32 search) using cached float32 `bool_tr`
                        for sn, sinfo, sc_up in ov_up_per_unit[r_idx][:10]:
                            if sc_up < 0.12:
                                continue
                            if _stream_bool_tr_cnt(sinfo) >= 2:
                                sb_tr = _stream_bool_tr_f32(sinfo)
                                d_up = ("seed", 0, sn, sinfo["kind"] == "bool")
                                r2_up = float(_batch_pos_r2(y_c, y_ss, sb_tr.reshape(1, -1))[0])
                                if d_up not in seen_od:
                                    seen_od.add(d_up)
                                    cands_ov.append((d_up, sb_tr, [], [sn], 0.0))
                                sb_mask = sinfo["bool_tr"]
                                for gs, gm, r2_g in g_masks_c[:2]:
                                    mc = sb_mask & gm
                                    if int(mc.sum()) >= 2:
                                        dc_u = _canon_comm_desc("and", d_up, ("tok", 0, tuple(gs)))
                                        if dc_u not in seen_od:
                                            seen_od.add(dc_u)
                                            cands_ov.append((dc_u, mc.astype(np.float32), gs[:2], [sn], max(r2_up, r2_g) + 0.06))
                            if sinfo["kind"] == "real" and g_masks_c:
                                wd_s = sinfo.get("write_dir")
                                if wd_s is not None:
                                    s_dot = float(np.dot(wv_row_c, np.asarray(wd_s, dtype=np.float64))) * float(sgn)
                                else:
                                    s_dot = float(np.dot(y_c, sinfo["act_tr"].reshape(-1).astype(np.float64)))
                                v_sgn = 1 if s_dot >= 0.0 else -1
                                v_tr = sinfo["act_tr"] * float(v_sgn)
                                r2_v = float(_batch_pos_r2(y_c, y_ss, v_tr.reshape(1, -1))[0])
                                for gs, gm, r2_g in g_masks_c[:2]:
                                    fg_tr = np.where(gm, v_tr, 0.0)
                                    d_if = ("if0", ("tok", 0, tuple(gs)), ("cont", sn, v_sgn))
                                    if d_if not in seen_od:
                                        seen_od.add(d_if)
                                        cands_ov.append((d_if, fg_tr, gs[:2], [sn], max(r2_g + 0.06, r2_v + 0.05)))

                        # Test `W_g`-gated lag-k conjunctions `(and (in? (prev in k) ...) (in? in g_toks))`
                        for desc_o, f_o, sub_o, _, _ in list(cands_ov):
                            if desc_o[0] == "tok" and int(desc_o[1]) > 0:
                                m_lk = f_o > 0.5
                                r2_lk = _bin_pos_r2(int(m_lk.sum()), float(y_c[m_lk.reshape(-1)].sum()), N_tr, y_ss)
                                for gs, gm, r2_g in g_masks_c[:2]:
                                    mc = m_lk & gm
                                    if int(mc.sum()) >= 2:
                                        dc = _canon_comm_desc("and", desc_o, ("tok", 0, tuple(gs)))
                                        if dc not in seen_od:
                                            seen_od.add(dc)
                                            cands_ov.append((dc, mc.astype(np.float32), sub_o[:2] + gs[:2], [], max(r2_lk, r2_g) + 0.06))

                        if not cands_ov:
                            continue
                        F_ov = np.stack([ci[1].reshape(-1) for ci in cands_ov], axis=0)
                        r2_ov = _batch_pos_r2(y_c, y_ss, F_ov)
                        best_i, best_obj = -1, -1.0
                        for ci_k, ci_item in enumerate(cands_ov):
                            rk = float(r2_ov[ci_k])
                            if rk < max(min_r2_tr_ov, ci_item[4]):
                                continue
                            ed_k = _desc_dof(ci_item[0])
                            if cfg.strict_dof and not scan_all_band_units and ed_k >= b_dof_u:
                                continue
                            obj_k = rk - 0.002 * ed_k
                            if obj_k > best_obj:
                                best_obj = obj_k
                                best_i = ci_k
                        if best_i >= 0:
                            db, fb_tr, stids, deps_b, _ = cands_ov[best_i]
                            pole_wins_bt[sgn] = {
                                "r2_tr": float(r2_ov[best_i]), "c": c, "u": u, "sgn": sgn,
                                "seed_uid": f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}",
                                "desc": db, "f_tr": fb_tr, "tids": stids, "dep_streams": deps_b,
                                "a_tr": a_tr_p, "a_va": a_va_p,
                            }

                    # Bipolar `(cond ...)` unification: decide bipolar vs monopolar strictly on train `r2_tr`;
                    # held-out `r2_va` is checked ONCE as the final gate in the emission loop!
                    emitted_bp_bt = False
                    if 1 in pole_wins_bt and -1 in pole_wins_bt:
                        pw_p, pw_n = pole_wins_bt[1], pole_wins_bt[-1]
                        if pw_p["desc"][0] != "if0" and pw_n["desc"][0] != "if0":
                            mp_tr_raw, mn_tr_raw = pw_p["f_tr"] > 0.5, pw_n["f_tr"] > 0.5
                            kept_bp_bt = _prune_shadowed_cond_branches(
                                [pw_p["desc"], pw_n["desc"]],
                                [mp_tr_raw, mn_tr_raw],
                                x_tr_lags=x_tr_lags,
                                isin_lut=isin_lut,
                            )
                            if len(kept_bp_bt) == 2:
                                desc_p_c, mp_tr = kept_bp_bt[0][1], kept_bp_bt[0][2]
                                desc_n_c, mn_tr = kept_bp_bt[1][1], kept_bp_bt[1][2]
                                fp_tr_c = pw_p["f_tr"] if desc_p_c == pw_p["desc"] else mp_tr.astype(np.float64)
                                fn_tr_c = pw_n["f_tr"] if desc_n_c == pw_n["desc"] else mn_tr.astype(np.float64)
                                r2t_p = _heldout_r2_1d(fp_tr_c, pw_p["a_tr"], fp_tr_c, pw_p["a_tr"])
                                r2t_n = _heldout_r2_1d(fn_tr_c, pw_n["a_tr"], fn_tr_c, pw_n["a_tr"])
                                if r2t_p >= 0.15 and r2t_n >= 0.15:
                                    enum_tr = np.where(mp_tr, 1, np.where(mn_tr, 2, 0)).astype(np.int64)
                                    oh_tr = np.stack([(enum_tr == 1).astype(np.float64), (enum_tr == 2).astype(np.float64)], axis=-1)
                                    r2_bi_tr = _heldout_r2_multi(oh_tr, a_tr_raw, oh_tr, a_tr_raw)
                                    if r2_bi_tr >= max(r2t_p, r2t_n, 0.22):
                                        raw_bipolar_bt.append({
                                            "l": l, "h": h, "c": c, "u": u, "sc": float(scores["ov"][l, h, c]),
                                            "base_uid": f"L{l} OV {h}.{c}",
                                            "desc_p": desc_p_c, "desc_n": desc_n_c,
                                            "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                                            "slug_tids": pw_p["tids"][:2] + pw_n["tids"][:2],
                                            "enum_tr": enum_tr,
                                            "oh_tr": oh_tr,
                                            "r2_tr": r2_bi_tr,
                                            "a_tr": a_tr_raw, "a_va": a_va_raw,
                                        })
                                        emitted_bp_bt = True
                    if not emitted_bp_bt:
                        for pw in pole_wins_bt.values():
                            ov_wins_bt.append(pw)

                # Emit unified bipolar bTGA OV `(cond ...)` circuits first (sorted strictly by train `r2_tr`, single held-out `r2_va` gate!)
                for bp in sorted(raw_bipolar_bt, key=lambda z: -z["r2_tr"]):
                    if bp["base_uid"] in layer_taken:
                        continue
                    ex_bp: Any = [
                        "cond",
                        [_materialize_bool_desc(bp["desc_p"], _in_set, _tlit), 1],
                        [_materialize_bool_desc(bp["desc_n"], _in_set, _tlit), 2],
                        ["else", 0],
                    ]
                    b_dof_bp = _ov_unit_dof(ly, bp["h"], bp["c"])
                    e_dof_bp = shrdlu.expr_dof(ex_bp)
                    if cfg.strict_dof and e_dof_bp >= b_dof_bp:
                        continue
                    fp_va = _eval_desc_split(bp["desc_p"], x_va_lags, stream_info, "va", isin_lut)
                    fn_va = _eval_desc_split(bp["desc_n"], x_va_lags, stream_info, "va", isin_lut)
                    mp_va, mn_va = fp_va > 0.5, fn_va > 0.5
                    enum_va = np.where(mp_va, 1, np.where(mn_va, 2, 0)).astype(np.int64)
                    oh_va = np.stack([(enum_va == 1).astype(np.float64), (enum_va == 2).astype(np.float64)], axis=-1)
                    r2_bi_va = _heldout_r2_multi(bp["oh_tr"], bp["a_tr"], oh_va, bp["a_va"])
                    if r2_bi_va < 0.22:
                        continue
                    mask_tr_bp = bp["enum_tr"] > 0
                    mask_va_bp = enum_va > 0
                    kl_on_b, kl_off_b = None, None
                    if run_causal and n_causal_checks < max_causal_per_layer and mask_va_bp.any() and (~mask_va_bp).any():
                        tr_u = ov_tr_l[:, :, bp["u"]]
                        off_v = float(tr_u[~mask_tr_bp].mean()) if (~mask_tr_bp).any() else float(tr_u.mean())
                        assert val_kl_on_off is not None
                        kl_on_b, kl_off_b = val_kl_on_off(mask_va_bp, ablate={bp["base_uid"]: torch.full((1, T), off_v, device=dev, dtype=dt)})
                        n_causal_checks += 1
                        if kl_on_b <= max(1e-5, 1.25 * kl_off_b):
                            continue
                    for dep in bp["deps"]:
                        _mat(dep)
                    cname = _slug_name("btga-bipolar", bp["slug_tids"][:2], decode_token, used_names)
                    gl = f"bipolar bTGA OV ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={r2_bi_va:.2f})"
                    wv_bp = ly.ov[bp["h"], bp["c"], 2].astype(np.float64)
                    w_n_bp = float(np.linalg.norm(wv_bp))
                    entry_bp = _CircuitEntry(
                        name=cname, kind="btga-bipolar", expr=ex_bp,
                        units=[bp["base_uid"]], layers=[l],
                        relp_score=float(bp["sc"]), bank_dof=b_dof_bp, expr_dof=e_dof_bp,
                        ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                        control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                        metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(r2_bi_va, 4), "n_units": 1, "bipolar": True},
                        is_hole=False, gloss=gl, layer=l, sublayer="btga", head=bp["h"],
                        notes=f"[S->S] bipolar bTGA OV: {gl}",
                    )
                    circuits.append(entry_bp)
                    added.append(entry_bp)
                    stream_exprs.append((cname, ex_bp, "btga-bipolar", gl))
                    stream_info[cname] = {
                        "kind": "int", "domain": 3,
                        "act_tr": bp["enum_tr"].astype(np.float64), "act_va": enum_va.astype(np.float64),
                        "bool_tr": mask_tr_bp, "bool_va": mask_va_bp,
                        "gloss": gl, "layer": l, "sublayer": "attn",
                        "write_dir": (wv_bp / w_n_bp).astype(np.float32) if w_n_bp > 1e-8 else None,
                    }
                    layer_taken.add(bp["base_uid"])
                    lifted_unit_dof[bp["base_uid"]] = b_dof_bp
                    unit_to_stream[bp["base_uid"]] = cname
                    claimed_ov.add((l, bp["h"], bp["c"]))

                if ov_wins_bt:
                    ov_wins_bt.sort(key=lambda z: -z["r2_tr"])
                    pending_bt_ov: list[dict[str, Any]] = []
                    for ow in ov_wins_bt:
                        bu = ow["seed_uid"].rstrip("+-")
                        if bu in layer_taken:
                            continue
                        f_va = _eval_desc_split(ow["desc"], x_va_lags, stream_info, "va", isin_lut)
                        r2_va = _heldout_r2_1d(ow["f_tr"], ow["a_tr"], f_va, ow["a_va"])
                        if r2_va < min_r2_va_ov:
                            continue
                        is_gated_bt = ow["desc"][0] == "if0"
                        if is_gated_bt:
                            p_tr_only = _eval_desc_split(ow["desc"][1], x_tr_lags, stream_info, "tr", isin_lut)
                            p_va_only = _eval_desc_split(ow["desc"][1], x_va_lags, stream_info, "va", isin_lut)
                            if r2_va <= _heldout_r2_1d(p_tr_only, ow["a_tr"], p_va_only, ow["a_va"]):
                                continue
                        rec = (
                            recruit_units_for_features(
                                lst, base_run, l,
                                ow["f_tr"][..., None], f_va[..., None], vs,
                                [ow["seed_uid"]], layer_taken,
                                min_r2_tr=0.35, min_r2_va=0.25, max_units=64, device=dev,
                                layer_cache=rcache, site_filter="ov",
                            )
                            if scan_all_band_units
                            else [ow["seed_uid"]]
                        )
                        kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                        if not kept_units:
                            continue
                        b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                        tiered_ex: Any | None = None
                        tiered_dom: int | None = None
                        f_tr_use, f_va_use, r2_tr_use = ow["f_tr"], f_va, ow["r2_tr"]
                        if (not is_gated_bt) and ow["desc"][0] == "tok" and len(ow["desc"][2]) >= 2:
                            lk_t = int(ow["desc"][1])
                            t_up = _try_amplitude_tiered_case(
                                ow["desc"][2], lk_t, x_tr_lags[lk_t], x_va_lags[lk_t],
                                ow["a_tr"], ow["a_va"], 0.0,
                                b_dof=b_dof, strict_dof=cfg.strict_dof, tlit_fn=_tlit, isin_lut=isin_lut,
                                min_gain_va=0.08, min_r2_va=None,
                            )
                            if t_up is not None:
                                tiered_ex, f_tr_use, f_va_use, r2_tr_use, r2_va, n_tiers = t_up
                                if r2_va < min_r2_va_ov:
                                    continue
                                tiered_dom = n_tiers + 1
                        ex_ov = tiered_ex if tiered_ex is not None else _materialize_desc(ow["desc"], _in_set, _tlit)
                        e_dof = shrdlu.expr_dof(ex_ov)
                        if cfg.strict_dof and e_dof >= b_dof:
                            continue
                        mask_tr = (np.abs(f_tr_use) > 1e-4) if (is_gated_bt or tiered_dom is not None) else (f_tr_use > 0.5)
                        mask_va = (np.abs(f_va_use) > 1e-4) if (is_gated_bt or tiered_dom is not None) else (f_va_use > 0.5)
                        kl_on_o, kl_off_o = None, None
                        if run_causal and n_causal_checks < max_causal_per_layer:
                            if not (mask_va.any() and (~mask_va).any()):
                                continue
                            ab_o = {}
                            for u_s in kept_units:
                                bu_o = u_s.rstrip("+-")
                                pts_o = bu_o.split()
                                hi_o, ci_o = (int(z) for z in pts_o[2].split(".", 1))
                                tr_u = ov_tr_l[:, :, hi_o * D + ci_o]
                                off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                                ab_o[bu_o] = torch.full((1, T), off_v, device=dev, dtype=dt)
                            assert val_kl_on_off is not None
                            kl_on_o, kl_off_o = val_kl_on_off(mask_va, ablate=ab_o)
                            n_causal_checks += 1
                            if kl_on_o <= max(1e-5, 1.25 * kl_off_o):
                                continue
                        for dep in ow.get("dep_streams", ()):
                            _mat(dep)
                        w_r_sum = np.zeros(d, dtype=np.float64)
                        w_dir_sum = np.zeros(d, dtype=np.float64)
                        a_sc_tr = float(ow["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                        for u_s in kept_units:
                            info_w = _unit_write_vec_by_name(lst, u_s)
                            if info_w is not None:
                                w_dir_sum += info_w[2]
                                w_r_sum += a_sc_tr * _rw_d(info_w[0], info_w[1], info_w[2])
                            layer_taken.add(u_s.rstrip("+-"))
                        pending_bt_ov.append({
                            "ow": ow, "kept_units": kept_units, "ex_ov": ex_ov, "b_dof": b_dof, "e_dof": e_dof,
                            "f_tr": f_tr_use, "f_va": f_va_use, "mask_tr": mask_tr, "mask_va": mask_va,
                            "r2_tr": r2_tr_use, "r2_va": r2_va, "tiered_dom": tiered_dom, "is_gated": is_gated_bt,
                            "kl_on": kl_on_o, "kl_off": kl_off_o, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
                        })
                    if pending_bt_ov:
                        bto_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_bt_ov], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                        for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_bt_ov, bto_sharps):
                            ow = p_it["ow"]
                            kept_units = p_it["kept_units"]
                            tiered_dom = p_it["tiered_dom"]
                            is_gated_bt = p_it["is_gated"]
                            cname = _slug_name("btga-gated" if is_gated_bt else ("btga-ov" if tiered_dom is None else "btga-tier"), ow["tids"][:2], decode_token, used_names)
                            gl = f"btga-ov ({_gloss_tokens(ow['tids'][:4], decode_token)}, r2_va={p_it['r2_va']:.2f})"
                            s_expr = None
                            if pol_r in ("boost", "suppress") and tgt_r and tiered_dom is None:
                                w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                                if float(w_eff) > 0.05:
                                    s_expr = _score_vote_expr(
                                        cname, tgt_r, float(w_eff), polarity=pol_r,
                                        stream_is_real=is_gated_bt, signed_real=is_gated_bt,
                                        use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                                    )
                                    combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))
                                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                            entry = _CircuitEntry(
                                name=cname, kind="btga-ov", expr=p_it["ex_ov"],
                                units=kept_units, layers=[l],
                                relp_score=float(scores["ov"][l, h, ow["c"]]),
                                bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                                ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                                control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                                metrics={
                                    "basis": "S->R" if pol_r != "none" else "S->S",
                                    "r2_tr": round(float(p_it["r2_tr"]), 4), "r2_va": round(float(p_it["r2_va"]), 4),
                                    "n_units": len(kept_units), "r_out": tgt_r[:4],
                                },
                                is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h if len(kept_units) == 1 else None,
                                recruited=bool(scan_all_band_units),
                                score_expr=s_expr,
                                notes=f"bTGA gated-OV ({len(kept_units)} units): {gl}",
                            )
                            circuits.append(entry)
                            added.append(entry)
                            stream_exprs.append((cname, p_it["ex_ov"], "btga-ov", gl))
                            w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                            si_bt: dict[str, Any] = {
                                "kind": "int" if tiered_dom is not None else ("real" if is_gated_bt else "bool"),
                                "act_tr": p_it["f_tr"], "act_va": p_it["f_va"],
                                "bool_tr": p_it["mask_tr"], "bool_va": p_it["mask_va"],
                                "gloss": gl, "layer": l, "sublayer": "attn",
                                "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                            }
                            if tiered_dom is not None:
                                si_bt["domain"] = tiered_dom
                            stream_info[cname] = si_bt
                            for u_s in kept_units:
                                bu = u_s.rstrip("+-")
                                lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                                unit_to_stream[bu] = cname
                                pts = bu.split()
                                if pts[1] == "OV":
                                    hi, ci = (int(z) for z in pts[2].split(".", 1))
                                    claimed_ov.add((l, hi, ci))

        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

    return added
