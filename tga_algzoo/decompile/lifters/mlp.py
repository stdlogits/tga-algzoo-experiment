"""Split SwiGLU, polysemantic branch, and subspace cooperative bank lifters."""

from __future__ import annotations

import copy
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
    _score_vote_expr,
    _shift_array,
    _tok_lit,
)
from .context import (
    LiftContext,
    _batch_pos_r2,
    _batch_sharp_dvecs,
    _bin_pos_r2,
    _build_token_index,
    _canon_comm_desc,
    _desc_dof,
    _desc_sort_key,
    _detect_structural_class_batch,
    _eval_desc_split,
    _excess_kurtosis,
    _extract_slens_peaks_batch,
    _fast_isin,
    _find_best_gated_cont_upgrade,
    _gloss_tokens,
    _greedy_multibranch_or_cands,
    _greedy_prune_tokens,
    _greedy_union_ngram_cands,
    _heldout_r2_1d,
    _heldout_r2_multi,
    _lag_arr,
    _make_isin_lut,
    _materialize_bool_desc,
    _materialize_desc,
    _mlp_unit_dof,
    _per_unit_upstream_candidates,
    _positional_desc_cands,
    _prune_participating_units,
    _prune_shadowed_cond_branches,
    _r_read_batch_tensor_for_layer,
    _rank_upstream_streams,
    _score_cands_pos_r2,
    _shift_bool,
    _slug_name,
    _spectral_s_read_tokens_batch,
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


def _lift_split_swiglu_circuits(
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
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    refine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    include_single_factor: bool = True,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    s_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    struct_classes: list[dict[str, Any]] | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """Single-pass split `w_g`/`w_u` SwiGLU conjunction, gated-value, structural-class, tiered `case`,
    bipolar `cond` & bulk MLP lifter across all lags 0..3 (v4)."""
    if lst.mlp_dim <= 0:
        return []
    l_lo, l_hi = layer_range
    L, d = lst.n_layers, lst.d
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(24, max(16, cfg.max_set_tokens))
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if s_write_dvec is not None:
            return s_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            return rs_lenses.s_write_dvec(li, site, v_d, W_E_dt)
        return v_d.astype(np.float64)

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
    x_tr_lags: dict[int, np.ndarray] = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags: dict[int, np.ndarray] = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    pos_map_0 = pos_maps_lags[0]
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
    prev_valid = np.broadcast_to(np.arange(T, dtype=np.int64)[None, :] >= 1, (vs, T))
    prev_valid_flat = prev_valid.reshape(-1)
    pos_cands_tr = _positional_desc_cands(x_tr.shape, can_cur_pos=can_cur_pos, use_ape=bool(lst.pos_embed))
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mlp.shape[0] <= 0 or "mlp" not in base_run.layers[l]:
            continue
        mlp_all_l = _act_cpu(l, "mlp")
        if mlp_all_l.shape[1] != T:
            continue
        M_l = int(ly.mlp.shape[0])
        mlp_sc_l = scores["mlp"][l]

        live_m = [m for m in range(M_l) if (l, m) not in claimed_mlp and ly.mlp[m, 2].any()]
        if not live_m:
            continue
        live_m.sort(key=lambda mi: -float(mlp_sc_l[mi]))
        if not scan_all_band_units:
            live_m = live_m[: max(cfg.top_k_mlp_units, 128)]

        n_m = len(live_m)
        W_g = ly.mlp[live_m, 0]
        W_u = ly.mlp[live_m, 1]

        # Reuse shared `LiftContext` for ALL `0..M_l-1` (computed ONCE per layer!)
        if lift_ctx is not None:
            sl_cache = lift_ctx.mlp_slens_peaks(
                l, live_m, max_tokens=max_set, need_spectral=(V >= 64), struct_classes=struct_classes
            )
            g_peaks = sl_cache["g_peaks"]
            u_peaks = sl_cache["u_peaks"]
            g_specs = sl_cache["g_specs"]
            u_specs = sl_cache["u_specs"]
            struct_hits_p = sl_cache["struct_hits_p"]
            struct_hits_m = sl_cache["struct_hits_m"]
        else:
            def _sr_b(W_c: np.ndarray) -> torch.Tensor:
                if s_read_batch_tensor is not None:
                    return s_read_batch_tensor(l, "mlp", W_c)
                if rs_lenses is not None:
                    return rs_lenses.s_read_batch_tensor(l, "mlp", W_c, W_E_dt)
                return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

            g_peaks, u_peaks, g_specs, u_specs, struct_hits_p, struct_hits_m = [], [], [], [], [], []
            for s0 in range(0, n_m, 256):
                e0 = min(n_m, s0 + 256)
                sr_g = _sr_b(W_g[s0:e0])
                sr_u = _sr_b(W_u[s0:e0])
                g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=max_set))
                u_peaks.extend(_extract_slens_peaks_batch(sr_u, max_tokens=max_set))
                g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=max_set) if V >= 64 else [([], []) for _ in range(e0 - s0)])
                u_specs.extend(_spectral_s_read_tokens_batch(sr_u, max_tokens=max_set) if V >= 64 else [([], []) for _ in range(e0 - s0)])
                struct_hits_p.extend(_detect_structural_class_batch(sr_g + sr_u, struct_classes) if struct_classes else [None] * (e0 - s0))
                struct_hits_m.extend(_detect_structural_class_batch(sr_g - sr_u, struct_classes) if struct_classes else [None] * (e0 - s0))
                del sr_g, sr_u

        r_g_peaks: list[tuple[list[int], list[int]]] | None = None
        draft_tr_l: np.ndarray | None = None
        draft_va_l: np.ndarray | None = None
        draft_pos_map: dict[int, np.ndarray] | None = None
        if include_single_factor and l >= max(1, L // 2) and layer_draft_top1 is not None and f"L{l} mlp" in base_run.resid:
            r_g_peaks = []
            W_gu_sum = (W_g + W_u).astype(np.float32)
            for s0 in range(0, n_m, 256):
                e0 = min(n_m, s0 + 256)
                rr_t = _r_read_batch_tensor_for_layer(rs_lenses, l, "mlp", W_gu_sum[s0:e0], W_U_dt)
                r_g_peaks.extend(_extract_slens_peaks_batch(rr_t, max_tokens=max_set))
                del rr_t
            d_all = layer_draft_top1(l, "mlp")
            draft_tr_l, draft_va_l = d_all[:vs], d_all[vs:]
            draft_pos_map = _build_token_index(draft_tr_l)

        mlp_tr_l = mlp_all_l[:vs]
        mlp_va_l = mlp_all_l[vs:]
        mlp_tr_live_mat = mlp_tr_l[:, :, live_m].reshape(-1, n_m)
        g_up_per_unit, u_up_per_unit = _per_unit_upstream_candidates(
            stream_info, l, "mlp", x_tr.shape,
            None, mlp_tr_live_mat,
            w_read_mats=[W_g, W_u],
            top_k_per_unit=32, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
            lift_ctx=lift_ctx,
        )

        kurt_l = _excess_kurtosis(mlp_tr_l.reshape(-1, M_l))
        raw_winners: list[dict[str, Any]] = []
        raw_bipolar_mlp: list[dict[str, Any]] = []
        raw_r_refine: list[dict[str, Any]] = []

        for idx_m, m in enumerate(live_m):
            a_tr_raw = mlp_tr_l[:, :, m].astype(np.float64)
            a_va_raw = mlp_va_l[:, :, m].astype(np.float64)
            if float(a_tr_raw.std()) < 1e-5:
                continue
            p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
            pole_signs = [1] if p_max >= n_max else [-1]
            if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
                pole_signs.append(-pole_signs[0])

            is_sparse_mid = (l >= 2) and (float(kurt_l[m]) >= 4.0)
            do_emp = (stream_stats is None) or (n_m <= 128) or (idx_m < 96) or (float(kurt_l[m]) >= 8.0) or is_sparse_mid
            b_dof_m = _mlp_unit_dof(ly, m)
            pole_wins_m: dict[int, dict[str, Any]] = {}

            for sgn in pole_signs:
                a_tr_p = a_tr_raw * sgn
                a_va_p = a_va_raw * sgn
                y_flat = a_tr_p.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                g_factors: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                u_factors: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                u_cont_factors: list[tuple[tuple[Any, ...], np.ndarray, list[str]]] = []
                seen_g: set[tuple[Any, ...]] = set()
                seen_u: set[tuple[Any, ...]] = set()

                def _add_tok_factor(
                    target_list: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]],
                    seen_set: set[tuple[Any, ...]],
                    toks: list[int],
                    lag_k: int,
                ) -> None:
                    if not toks:
                        return
                    x_tr_k = x_tr_lags.get(lag_k)
                    pmap = pos_maps_lags.get(lag_k)
                    if x_tr_k is None or pmap is None:
                        return
                    sub = _greedy_prune_tokens(
                        toks, pmap, y_c, y_ss,
                        max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                    )
                    if not sub:
                        return
                    desc_f = ("tok", lag_k, tuple(sub))
                    if desc_f in seen_set:
                        return
                    m_tr = _fast_isin(x_tr_k, sub, isin_lut)
                    if m_tr.any() and not m_tr.all():
                        seen_set.add(desc_f)
                        target_list.append((desc_f, m_tr, sub, []))

                # NoPE / APE positional & BOS detectors (`(= (cur-pos) 0)`, `(< (cur-pos) k)`) — kept as np.bool_!
                for p_desc, p_mask, _ in pos_cands_tr:
                    if p_desc not in seen_g:
                        seen_g.add(p_desc)
                        g_factors.append((p_desc, p_mask, [], []))

                # Use ALL 4 `stream_stats` lags 0..3!
                for lk in range(n_lags):
                    st_lk = _stream_lag_toks(stream_stats, l, "mlp", m, sgn, lk, max_set)
                    if st_lk:
                        _add_tok_factor(g_factors, seen_g, st_lk, lk)
                        _add_tok_factor(u_factors, seen_u, st_lk, lk)

                # Weight-first tokenizer-structural class candidate on BOTH `sr_plus` and `sr_minus`!
                sh_m = struct_hits_p[idx_m] if sgn > 0 else struct_hits_m[idx_m]
                if sh_m is not None:
                    _add_tok_factor(g_factors, seen_g, sh_m[1], 0)
                    _add_tok_factor(u_factors, seen_u, sh_m[1], 0)

                _add_tok_factor(g_factors, seen_g, g_specs[idx_m][0], 0)
                _add_tok_factor(g_factors, seen_g, g_peaks[idx_m][0], 0)
                u_pos_pk = u_peaks[idx_m][0] if sgn > 0 else u_peaks[idx_m][1]
                u_neg_pk = u_peaks[idx_m][1] if sgn > 0 else u_peaks[idx_m][0]
                u_pos_sp = u_specs[idx_m][0] if sgn > 0 else u_specs[idx_m][1]
                u_neg_sp = u_specs[idx_m][1] if sgn > 0 else u_specs[idx_m][0]
                _add_tok_factor(u_factors, seen_u, u_pos_sp, 0)
                _add_tok_factor(u_factors, seen_u, u_pos_pk, 0)
                u_neg_tok_lists = [tl for tl in (u_neg_sp, u_neg_pk) if tl]

                act_seeded_descs: set[tuple[Any, ...]] = set()
                if do_emp:
                    for lk in range(min(2, n_lags)):
                        emp_k = (
                            lift_ctx.top_firing_tokens(l, "mlp", m, sgn, lk, a_tr_p, x_tr_lags[lk], max_tokens=max_set)
                            if lift_ctx is not None
                            else _top_firing_tokens(a_tr_p, x_tr_lags[lk], max_tokens=max_set, pos_map=pos_maps_lags[lk])
                        )
                        pre_g = set(seen_g)
                        _add_tok_factor(g_factors, seen_g, emp_k, lk)
                        _add_tok_factor(u_factors, seen_u, emp_k, lk)
                        if l >= 2:
                            act_seeded_descs.update(seen_g - pre_g)

                # Top-10 highest-scoring upstream streams (from GPU top-32 search) kept as np.bool_ (zero float64 copies!)
                for sn, sinfo, sc_g in g_up_per_unit[idx_m][:10]:
                    if sc_g >= 0.08:
                        desc_s = ("seed", 0, sn, sinfo["kind"] == "bool")
                        if desc_s not in seen_g and _stream_bool_tr_cnt(sinfo) > 0:
                            seen_g.add(desc_s)
                            g_factors.append((desc_s, sinfo["bool_tr"], [], [sn]))
                wu_row_m = W_u[idx_m].astype(np.float64)
                for sn, sinfo, sc_u in u_up_per_unit[idx_m][:10]:
                    if sc_u >= 0.08:
                        if sinfo["kind"] == "bool":
                            desc_s = ("seed", 0, sn, True)
                            if desc_s not in seen_u and _stream_bool_tr_cnt(sinfo) > 0:
                                seen_u.add(desc_s)
                                u_factors.append((desc_s, sinfo["bool_tr"], [], [sn]))
                        else:
                            wd_s = sinfo.get("write_dir")
                            if wd_s is not None:
                                s_dot = float(np.dot(wu_row_m, np.asarray(wd_s, dtype=np.float64))) * float(sgn)
                            else:
                                s_dot = float(np.dot(y_c, sinfo["act_tr"].reshape(-1).astype(np.float64)))
                            v_sgn = 1 if s_dot >= 0.0 else -1
                            desc_v = ("cont", sn, v_sgn)
                            if len(u_cont_factors) < 8:
                                u_cont_factors.append((desc_v, sinfo["act_tr"] * float(v_sgn), [sn]))
                            desc_sb = ("seed", 0, sn, False)
                            if desc_sb not in seen_u and _stream_bool_tr_cnt(sinfo) > 0:
                                seen_u.add(desc_sb)
                                u_factors.append((desc_sb, sinfo["bool_tr"], [], [sn]))

                # Mined n-gram & skip-bigram triggers from `stream_stats.ngram_triggers`
                ng_cands_m = (
                    _stream_ngram_cands(stream_stats, l, "mlp", m, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
                    if can_prev
                    else []
                )

                # Activation-first 2-token bigram seeding `(and (= (prev in 1) t1) (= in t0))` on mid-to-late layers (`l >= 2`)
                # where S-lens Jacobian `J_S` attenuates (strictly on train `x_tr` with `t >= 1` masked so BOS pad never leaks!)
                if can_prev and l >= 2 and 1 in x_tr_lags and do_emp and T >= 2:
                    y_std_bi = math.sqrt(max(0.0, y_ss / max(1, N_tr)))
                    y_mu_bi = float(y_flat.mean())
                    if y_std_bi > 1e-6:
                        y_bi_flat = np.where(prev_valid_flat, y_flat, -np.inf)
                        k_pk = min(64, max(8, N_tr // 16))
                        pk_idx = np.argpartition(-y_bi_flat, k_pk - 1)[:k_pk] if k_pk < N_tr else np.arange(N_tr, dtype=np.int64)
                        pk_idx = pk_idx[prev_valid_flat[pk_idx] & (y_flat[pk_idx] > y_mu_bi + 1.5 * y_std_bi)]
                        if pk_idx.size >= 2:
                            x0_flat = x_tr_lags[0].reshape(-1)
                            x1_flat = x_tr_lags[1].reshape(-1)
                            x0_pk = x0_flat[pk_idx]
                            x1_pk = x1_flat[pk_idx]
                            ok_pk = prev_valid_flat[pk_idx] & (x0_pk >= 0) & (x1_pk >= 0)
                            if int(ok_pk.sum()) >= 2:
                                t0_pk = x0_pk[ok_pk].astype(np.int64)
                                t1_pk = x1_pk[ok_pk].astype(np.int64)
                                w_pk = (y_flat[pk_idx[ok_pk]] - y_mu_bi).astype(np.float64)
                                stride_bi = max(int(V), int(t0_pk.max()) + 1, 1)
                                codes_bi = t1_pk * stride_bi + t0_pk
                                u_bi, inv_bi, cnt_bi = np.unique(codes_bi, return_inverse=True, return_counts=True)
                                keep_bi = cnt_bi >= 2
                                if keep_bi.any():
                                    w_sum_bi = np.bincount(inv_bi, weights=w_pk, minlength=u_bi.size)
                                    cand_ord = np.flatnonzero(keep_bi)
                                    cand_ord = cand_ord[np.argsort(-w_sum_bi[cand_ord])[:6]]
                                    seen_ng_d = {d_ng[0] for d_ng in ng_cands_m}
                                    pmap_0_bi = pos_maps_lags[0]
                                    pmap_1_bi = pos_maps_lags[1]
                                    for ci_bi in cand_ord.tolist():
                                        t1_v, t0_v = divmod(int(u_bi[ci_bi]), stride_bi)
                                        desc_bi = _canon_comm_desc("and", ("tok", 1, (int(t1_v),)), ("tok", 0, (int(t0_v),)))
                                        if desc_bi in seen_ng_d:
                                            continue
                                        p0 = pmap_0_bi.get(int(t0_v))
                                        p1 = pmap_1_bi.get(int(t1_v))
                                        if p0 is None or p1 is None or p0.size < 2 or p1.size < 2:
                                            continue
                                        hit_p = p0[x1_flat[p0] == int(t1_v)] if p0.size <= p1.size else p1[x0_flat[p1] == int(t0_v)]
                                        hit_p = hit_p[prev_valid_flat[hit_p]]
                                        if hit_p.size < 2 or hit_p.size >= N_tr - 2:
                                            continue
                                        m_bi_flat = np.zeros(N_tr, dtype=bool)
                                        m_bi_flat[hit_p] = True
                                        m_bi = m_bi_flat.reshape(x_tr.shape) & prev_valid
                                        seen_ng_d.add(desc_bi)
                                        ng_cands_m.append((desc_bi, m_bi, [int(t1_v), int(t0_v)]))
                                        act_seeded_descs.add(desc_bi)

                g_top: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                u_top: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                if g_factors or u_factors or u_cont_factors or ng_cands_m:
                    all_singles = list(g_factors)
                    seen_all = {f[0] for f in all_singles}
                    for uf in u_factors:
                        if uf[0] not in seen_all:
                            seen_all.add(uf[0])
                            all_singles.append(uf)

                    single_r2_map: dict[tuple[Any, ...], float] = {}
                    if all_singles:
                        r2_s = _score_cands_pos_r2(y_c, y_ss, [f[1] for f in all_singles])
                        for fi_k, f_item in enumerate(all_singles):
                            single_r2_map[f_item[0]] = float(r2_s[fi_k])

                    g_top = sorted(g_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:6]
                    u_top = sorted(u_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:6]
                    up_seed_top = sorted(
                        [f for f in all_singles if f[0][0] == "seed"],
                        key=lambda f: -single_r2_map.get(f[0], 0.0),
                    )[:6]
                    tok_lag1_top = sorted(
                        [f for f in all_singles if f[0][0] == "tok" and int(f[0][1]) == 1],
                        key=lambda f: -single_r2_map.get(f[0], 0.0),
                    )[:3]
                    tok_lag0_top = sorted(
                        [f for f in all_singles if f[0][0] == "tok" and int(f[0][1]) == 0],
                        key=lambda f: -single_r2_map.get(f[0], 0.0),
                    )[:3]

                    cands: list[tuple[tuple[Any, ...], np.ndarray, str, list[int], list[str], float]] = []

                    # Direct mined n-gram/skip-bigram descriptors + greedy union of up to 4 co-firing n-grams (np.bool_!)
                    for desc_ng, m_ng, tids_ng in ng_cands_m:
                        cands.append((desc_ng, m_ng, "swiglu-conj", tids_ng[:3], [], 0.20))
                    for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_m, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                        cands.append((u_desc, u_mask, "swiglu-conj", u_tids[:3], [], max(0.20, u_req)))

                    seen_pairs: set[frozenset[tuple[Any, ...]]] = set()

                    def _add_conj_pair(
                        fa: tuple[tuple[Any, ...], np.ndarray, list[int], list[str]],
                        fb: tuple[tuple[Any, ...], np.ndarray, list[int], list[str]],
                        r2_a_ovr: float | None = None,
                        r2_b_ovr: float | None = None,
                    ) -> None:
                        ka, kb = fa[0], fb[0]
                        if ka == kb:
                            return
                        pk_f = frozenset((ka, kb))
                        if pk_f in seen_pairs:
                            return
                        seen_pairs.add(pk_f)
                        ma_tr = fa[1] if fa[1].dtype == np.bool_ else (fa[1] > 0.5)
                        mb_tr = fb[1] if fb[1].dtype == np.bool_ else (fb[1] > 0.5)
                        if np.array_equal(ma_tr, mb_tr):
                            return
                        mc_tr = ma_tr & mb_tr
                        if int(mc_tr.sum()) < 2:
                            return
                        r2_a = single_r2_map.get(ka, 0.0) if r2_a_ovr is None else r2_a_ovr
                        r2_b = single_r2_map.get(kb, 0.0) if r2_b_ovr is None else r2_b_ovr
                        req = max(0.25, max(r2_a, r2_b) + 0.08)
                        cands.append((
                            _canon_comm_desc("and", ka, kb), mc_tr, "swiglu-conj",
                            fa[2][:2] + fb[2][:2], list(dict.fromkeys(fa[3] + fb[3])), req,
                        ))

                    for gf in g_top:
                        for uf in u_top:
                            _add_conj_pair(gf, uf)

                    # Explicit 2-stream conjunctions `(and s1 s2)` among top-6 upstream streams!
                    for ia_s, fa_s in enumerate(up_seed_top):
                        for fb_s in up_seed_top[ia_s + 1 :]:
                            _add_conj_pair(fa_s, fb_s)

                    # Explicit lag-1 x upstream `(and (in? (prev in 1) ...) s_up)` & upstream x lag-0 `(and s_up (in? in ...))`!
                    for fa_s in up_seed_top[:4]:
                        for ft1 in tok_lag1_top:
                            _add_conj_pair(ft1, fa_s)
                        for ft0 in tok_lag0_top:
                            _add_conj_pair(fa_s, ft0)
                    # Conditioned lag-1 token mining on top-2 upstream streams (catches high-freq lag-1 like "the" + noun!)
                    if can_prev and 1 in x_tr_lags:
                        for fa_s in up_seed_top[:2]:
                            ma_s = (fa_s[1] if fa_s[1].dtype == np.bool_ else (fa_s[1] > 0.5)) & prev_valid
                            if int(ma_s.sum()) < 4:
                                continue
                            cond_t1 = _top_firing_tokens(np.where(ma_s, a_tr_p, 0.0), x_tr_lags[1], max_tokens=4, pos_map=pos_maps_lags[1])
                            if cond_t1:
                                sub_c1 = _greedy_prune_tokens(
                                    cond_t1, pos_maps_lags[1], y_c * ma_s.reshape(-1), y_ss,
                                    max_tokens=4, first_min_r2=0.02, min_gain=0.015, allow_weak_seed=True,
                                ) or cond_t1[:1]
                                m_c1 = _fast_isin(x_tr_lags[1], sub_c1, isin_lut) & prev_valid
                                n_c1 = int(m_c1.sum())
                                if n_c1 >= 2:
                                    r2_c1 = _bin_pos_r2(n_c1, float(y_c[m_c1.reshape(-1)].sum()), N_tr, y_ss)
                                    _add_conj_pair((("tok", 1, tuple(sub_c1)), m_c1, sub_c1, []), fa_s, r2_a_ovr=r2_c1)
                    # Lag-1 shifted upstream x lag-0 token `(and (prev s_up 1) (in? in ...))`
                    if can_prev and T >= 2 and tok_lag0_top:
                        for fa_s in up_seed_top[:3]:
                            sn_s = str(fa_s[0][2])
                            is_b_s = bool(fa_s[0][3])
                            ma_b_s = fa_s[1] if fa_s[1].dtype == np.bool_ else (fa_s[1] > 0.5)
                            sh_b = _shift_bool(ma_b_s, 1)
                            n_sh_b = int(np.count_nonzero(sh_b))
                            if n_sh_b >= 2:
                                r2_sh = _bin_pos_r2(n_sh_b, float(y_c[sh_b.reshape(-1)].sum()), N_tr, y_ss)
                                sh_item = (("seed", 1, sn_s, is_b_s), sh_b, [], [sn_s])
                                for ft0 in tok_lag0_top[:2]:
                                    _add_conj_pair(sh_item, ft0, r2_a_ovr=r2_sh)

                    if u_neg_tok_lists:
                        seen_neg_descs: set[tuple[Any, ...]] = set()
                        for gf in g_top[:3]:
                            r2_g = single_r2_map.get(gf[0], 0.0)
                            gm_tr = gf[1] if gf[1].dtype == np.bool_ else (gf[1] > 0.5)
                            gm_flat = gm_tr.reshape(-1)
                            base_n = int(gm_flat.sum())
                            if base_n < 4:
                                continue
                            base_s = float(y_c[gm_flat].sum())
                            req_neg = max(0.25, r2_g + 0.10)
                            for neg_list in u_neg_tok_lists:
                                cur_n, cur_s, cur_r2 = base_n, base_s, r2_g
                                kept_neg: list[int] = []
                                seen_nt: set[int] = set()
                                for t_raw in neg_list[:max_set]:
                                    t = int(t_raw)
                                    if t in seen_nt:
                                        continue
                                    seen_nt.add(t)
                                    p_idx = pos_map_0.get(t)
                                    if p_idx is None:
                                        continue
                                    hit = p_idx[gm_flat[p_idx]]
                                    if hit.size == 0:
                                        continue
                                    new_n = cur_n - int(hit.size)
                                    if new_n < 2:
                                        continue
                                    new_s = cur_s - float(y_c[hit].sum())
                                    new_r2 = _bin_pos_r2(new_n, new_s, N_tr, y_ss)
                                    if new_r2 - cur_r2 >= 0.015:
                                        kept_neg.append(t)
                                        cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
                                if kept_neg and cur_r2 >= req_neg:
                                    desc_i = ("and_not", gf[0], ("tok", 0, tuple(kept_neg)))
                                    if desc_i in seen_neg_descs:
                                        continue
                                    nm_tr = _fast_isin(x_tr, kept_neg, isin_lut)
                                    mc_tr = gm_tr & (~nm_tr)
                                    if int(mc_tr.sum()) >= 2 and not np.array_equal(mc_tr, gm_tr):
                                        seen_neg_descs.add(desc_i)
                                        cands.append((desc_i, mc_tr, "swiglu-conj", gf[2][:2] + kept_neg[:1], gf[3], req_neg))

                    for gf in g_top[:3]:
                        r2_g = single_r2_map.get(gf[0], 0.0)
                        gm_tr = gf[1] if gf[1].dtype == np.bool_ else (gf[1] > 0.5)
                        for v_desc, v_tr, v_deps in u_cont_factors[:4]:
                            r2_v = float(_score_cands_pos_r2(y_c, y_ss, [v_tr])[0])
                            fg_tr = np.where(gm_tr, v_tr, 0.0)
                            req = max(0.25, r2_g + 0.06, r2_v + 0.05)
                            desc_g = ("if0", gf[0], v_desc)
                            cands.append((desc_g, fg_tr, "swiglu-gated", gf[2][:2], gf[3] + v_deps, req))

                    sf_floor = 0.45 if (V is not None and V <= 32) else (0.18 if (V is not None and V > 256) else 0.22)
                    if include_single_factor:
                        for sf in sorted(all_singles, key=lambda f: -single_r2_map.get(f[0], 0.0))[:12]:
                            r2_sf = single_r2_map.get(sf[0], 0.0)
                            if r2_sf >= sf_floor:
                                sk_m = "mlp-pos" if sf[0][0] in ("pos_eq", "pos_lt") else "mlp-feature"
                                cands.append((sf[0], sf[1], sk_m, sf[2][:3], sf[3], sf_floor))

                    if cands:
                        min_r2_tr_floor = sf_floor
                        r2_c = _score_cands_pos_r2(y_c, y_ss, [c_item[1] for c_item in cands])

                        # Multi-branch per-unit union (`or`) when 2..4 complementary branches explain one MLP pole!
                        or_pool_m = [
                            (cands[ci_k][0], cands[ci_k][1], cands[ci_k][3], cands[ci_k][4], float(r2_c[ci_k]))
                            for ci_k in range(len(cands))
                            if float(r2_c[ci_k]) >= 0.05 and cands[ci_k][0][0] not in ("or", "if0", "cont")
                        ]
                        if include_single_factor:
                            seen_op_m = {x[0] for x in or_pool_m}
                            for sf in sorted(all_singles, key=lambda f: -single_r2_map.get(f[0], 0.0))[:12]:
                                r2_sf = single_r2_map.get(sf[0], 0.0)
                                if r2_sf >= 0.05 and sf[0] not in seen_op_m:
                                    seen_op_m.add(sf[0])
                                    or_pool_m.append((sf[0], sf[1], sf[2][:3], sf[3], r2_sf))
                        or_unions_m = _greedy_multibranch_or_cands(or_pool_m, y_c, y_ss, N_tr, max_branches=4, min_branch_r2=0.05, min_gain=0.05)
                        if or_unions_m:
                            seen_cd_m = {c_item[0] for c_item in cands}
                            extra_m_arrs: list[np.ndarray] = []
                            for u_desc, u_f, u_tids, u_deps, u_req in or_unions_m:
                                if u_desc not in seen_cd_m:
                                    seen_cd_m.add(u_desc)
                                    cands.append((u_desc, u_f, "multi-branch", u_tids, u_deps, max(min_r2_tr_floor, u_req)))
                                    extra_m_arrs.append(u_f)
                            if extra_m_arrs:
                                r2_ex_m = _score_cands_pos_r2(y_c, y_ss, extra_m_arrs)
                                r2_c = np.concatenate([r2_c, r2_ex_m], axis=0)
                        best_i = -1
                        best_obj = -1.0
                        for ci_k, c_item in enumerate(cands):
                            rk = float(r2_c[ci_k])
                            if rk < max(min_r2_tr_floor, c_item[5]):
                                continue
                            ed_k = _desc_dof(c_item[0])
                            if cfg.strict_dof and not scan_all_band_units and ed_k >= b_dof_m:
                                continue
                            bonus = 0.02 if c_item[2] in ("swiglu-conj", "swiglu-gated") else 0.0
                            obj_k = rk + bonus - 0.002 * ed_k
                            if obj_k > best_obj:
                                best_obj = obj_k
                                best_i = ci_k
                        if best_i >= 0:
                            desc_b, f_tr_raw_b, ckind_b, slug_tids, dep_streams, _ = cands[best_i]
                            f_tr_b = f_tr_raw_b.astype(np.float64) if f_tr_raw_b.dtype == np.bool_ else f_tr_raw_b
                            pole_wins_m[sgn] = {
                                "r2_tr": float(r2_c[best_i]),
                                "l": l, "m": m, "idx_m": idx_m, "sgn": sgn, "sc": float(mlp_sc_l[m]),
                                "seed_uid": f"L{l} MLP {m}{'+' if sgn > 0 else '-'}",
                                "desc": desc_b,
                                "f_tr": f_tr_b,
                                "kind": ckind_b,
                                "slug_tids": slug_tids,
                                "dep_streams": dep_streams,
                                "a_tr": a_tr_p,
                                "a_va": a_va_p,
                                "act_seeded": (desc_b in act_seeded_descs),
                            }
                            continue

                # Late-layer R-lens draft-read check (uses `top = (argmax draft)`, NEVER bare `out`!)
                if r_g_peaks is not None and draft_tr_l is not None and draft_va_l is not None and draft_pos_map is not None:
                    r_pk = r_g_peaks[idx_m][0] if sgn > 0 else r_g_peaks[idx_m][1]
                    if r_pk:
                        r_sub = _greedy_prune_tokens(
                            r_pk, draft_pos_map, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=False,
                        )
                        if r_sub:
                            rm_tr = _fast_isin(draft_tr_l, r_sub, isin_lut)
                            n_rm = int(np.count_nonzero(rm_tr))
                            if 0 < n_rm < N_tr:
                                r2_rr = _bin_pos_r2(n_rm, float(y_c[rm_tr.reshape(-1)].sum()), N_tr, y_ss)
                                if r2_rr >= 0.30:
                                    raw_r_refine.append({
                                        "r2_tr": r2_rr, "l": l, "m": m, "sgn": sgn, "sc": float(mlp_sc_l[m]),
                                        "seed_uid": f"L{l} MLP {m}{'+' if sgn > 0 else '-'}",
                                        "r_toks": r_sub,
                                        "pred_in_desc": None, "pred_in_deps": [],
                                        "f_tr": rm_tr.astype(np.float64),
                                        "f_va": _fast_isin(draft_va_l, r_sub, isin_lut).astype(np.float64),
                                        "a_tr": a_tr_p, "a_va": a_va_p,
                                    })
                                elif 0.10 <= r2_rr < 0.30:
                                    # Conditional `r-refine`: `(and (in? top r_toks) pred_in)` with `g_top[0]` / `u_top[0]`
                                    cond_pool: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                                    seen_cp: set[tuple[Any, ...]] = set()
                                    for cf in (g_top[:1] + u_top[:1]):
                                        if cf[0][0] != "cont" and cf[0] not in seen_cp:
                                            seen_cp.add(cf[0])
                                            cond_pool.append(cf)
                                    best_cond_rr: tuple[float, tuple[Any, ...], list[str], np.ndarray] | None = None
                                    for c_desc, c_f_tr, _, c_deps in cond_pool:
                                        cm_tr = rm_tr & (c_f_tr if c_f_tr.dtype == np.bool_ else (c_f_tr > 0.5))
                                        n_cm_tr = int(np.count_nonzero(cm_tr))
                                        if n_cm_tr < 2 or np.array_equal(cm_tr, rm_tr):
                                            continue
                                        r2_comb = _bin_pos_r2(n_cm_tr, float(y_c[cm_tr.reshape(-1)].sum()), N_tr, y_ss)
                                        if r2_comb >= 0.28 and r2_comb >= r2_rr + 0.06:
                                            if best_cond_rr is None or r2_comb > best_cond_rr[0]:
                                                best_cond_rr = (r2_comb, c_desc, list(c_deps), cm_tr)
                                    if best_cond_rr is not None:
                                        r2_comb, c_desc, c_deps, cm_tr = best_cond_rr
                                        c_va_m = _eval_desc_split(c_desc, x_va_lags, stream_info, "va", isin_lut) > 0.5
                                        cm_va = _fast_isin(draft_va_l, r_sub, isin_lut) & c_va_m
                                        raw_r_refine.append({
                                            "r2_tr": r2_comb, "l": l, "m": m, "sgn": sgn, "sc": float(mlp_sc_l[m]),
                                            "seed_uid": f"L{l} MLP {m}{'+' if sgn > 0 else '-'}",
                                            "r_toks": r_sub,
                                            "pred_in_desc": c_desc, "pred_in_deps": c_deps,
                                            "f_tr": cm_tr.astype(np.float64),
                                            "f_va": cm_va.astype(np.float64),
                                            "a_tr": a_tr_p, "a_va": a_va_p,
                                        })

            # Bipolar unification for MLPs: decide bipolar vs monopolar strictly on train `r2_tr`;
            # held-out `r2_va` is checked ONCE as the final gate in the emission loop!
            emitted_bp = False
            if 1 in pole_wins_m and -1 in pole_wins_m:
                pw_p, pw_n = pole_wins_m[1], pole_wins_m[-1]
                mp_tr_raw, mn_tr_raw = pw_p["f_tr"] > 0.5, pw_n["f_tr"] > 0.5
                kept_bp = _prune_shadowed_cond_branches(
                    [pw_p["desc"], pw_n["desc"]],
                    [mp_tr_raw, mn_tr_raw],
                    x_tr_lags=x_tr_lags,
                    isin_lut=isin_lut,
                )
                if len(kept_bp) == 2:
                    desc_p_c, mp_tr = kept_bp[0][1], kept_bp[0][2]
                    desc_n_c, mn_tr = kept_bp[1][1], kept_bp[1][2]
                    fp_tr_c = pw_p["f_tr"] if desc_p_c == pw_p["desc"] else mp_tr.astype(np.float64)
                    fn_tr_c = pw_n["f_tr"] if desc_n_c == pw_n["desc"] else mn_tr.astype(np.float64)
                    r2t_p = _heldout_r2_1d(fp_tr_c, pw_p["a_tr"], fp_tr_c, pw_p["a_tr"])
                    r2t_n = _heldout_r2_1d(fn_tr_c, pw_n["a_tr"], fn_tr_c, pw_n["a_tr"])
                    if r2t_p >= 0.15 and r2t_n >= 0.15:
                        enum_tr = np.where(mp_tr, 1, np.where(mn_tr, 2, 0)).astype(np.int64)
                        oh_tr = np.stack([(enum_tr == 1).astype(np.float64), (enum_tr == 2).astype(np.float64)], axis=-1)
                        r2_bi_tr = _heldout_r2_multi(oh_tr, a_tr_raw, oh_tr, a_tr_raw)
                        if r2_bi_tr >= max(r2t_p, r2t_n, 0.22):
                            raw_bipolar_mlp.append({
                                "l": l, "m": m, "sc": float(mlp_sc_l[m]),
                                "base_uid": f"L{l} MLP {m}",
                                "desc_p": desc_p_c, "desc_n": desc_n_c,
                                "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                                "slug_tids": pw_p["slug_tids"][:2] + pw_n["slug_tids"][:2],
                                "enum_tr": enum_tr,
                                "oh_tr": oh_tr,
                                "r2_tr": r2_bi_tr,
                                "a_tr": a_tr_raw, "a_va": a_va_raw,
                            })
                            emitted_bp = True
            if not emitted_bp:
                for pw in pole_wins_m.values():
                    raw_winners.append(pw)

        excl_layer = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        # Emit unified bipolar MLP `(cond ...)` circuits first (sorted strictly by train `r2_tr`, single held-out `r2_va` gate!)
        for bp in sorted(raw_bipolar_mlp, key=lambda z: -z["r2_tr"]):
            if bp["base_uid"] in layer_taken:
                continue
            ex_bp: Any = [
                "cond",
                [_materialize_bool_desc(bp["desc_p"], _in_set, _tlit), 1],
                [_materialize_bool_desc(bp["desc_n"], _in_set, _tlit), 2],
                ["else", 0],
            ]
            b_dof = _mlp_unit_dof(ly, bp["m"])
            e_dof = shrdlu.expr_dof(ex_bp)
            if cfg.strict_dof and e_dof >= b_dof:
                continue
            fp_va = _eval_desc_split(bp["desc_p"], x_va_lags, stream_info, "va", isin_lut)
            fn_va = _eval_desc_split(bp["desc_n"], x_va_lags, stream_info, "va", isin_lut)
            mp_va, mn_va = fp_va > 0.5, fn_va > 0.5
            enum_va = np.where(mp_va, 1, np.where(mn_va, 2, 0)).astype(np.int64)
            oh_va = np.stack([(enum_va == 1).astype(np.float64), (enum_va == 2).astype(np.float64)], axis=-1)
            r2_bi_va = _heldout_r2_multi(bp["oh_tr"], bp["a_tr"], oh_va, bp["a_va"])
            if r2_bi_va < 0.22:
                continue
            mask_tr = bp["enum_tr"] > 0
            mask_va = enum_va > 0
            kl_on_b, kl_off_b = None, None
            if run_causal and n_causal_checks < max_causal_per_layer and mask_va.any() and (~mask_va).any():
                tr_u = mlp_tr_l[:, :, bp["m"]]
                off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                assert val_kl_on_off is not None
                kl_on_b, kl_off_b = val_kl_on_off(mask_va, ablate={bp["base_uid"]: torch.full((1, T), off_v, device=dev, dtype=dt)})
                n_causal_checks += 1
                if kl_on_b <= max(1e-5, 1.25 * kl_off_b):
                    continue
            for dep in bp["deps"]:
                _mat(dep)
            cname = _slug_name("bipolar", bp["slug_tids"][:2], decode_token, used_names)
            gl = f"bipolar MLP ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={r2_bi_va:.2f})"
            wv = ly.mlp[bp["m"], 2].astype(np.float64)
            w_n = float(np.linalg.norm(wv))
            entry = _CircuitEntry(
                name=cname, kind="mlp-bipolar", expr=ex_bp,
                units=[bp["base_uid"]], layers=[l],
                relp_score=float(bp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(r2_bi_va, 4), "n_units": 1, "bipolar": True},
                is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                notes=f"[S->S] bipolar MLP: {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_bp, "mlp-bipolar", gl))
            stream_info[cname] = {
                "kind": "int", "domain": 3,
                "act_tr": bp["enum_tr"].astype(np.float64), "act_va": enum_va.astype(np.float64),
                "bool_tr": mask_tr, "bool_va": mask_va,
                "gloss": gl, "layer": l, "sublayer": "mlp",
                "write_dir": (wv / w_n).astype(np.float32) if w_n > 1e-8 else None,
            }
            layer_taken.add(bp["base_uid"])
            lifted_unit_dof[bp["base_uid"]] = b_dof
            unit_to_stream[bp["base_uid"]] = cname
            claimed_mlp.add((l, bp["m"]))

        if raw_winners:
            raw_winners.sort(key=lambda z: -z["r2_tr"])
            by_desc: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rw in raw_winners:
                dk = rw["desc"]
                if dk not in by_desc:
                    rw["seed_uids"] = [rw["seed_uid"]]
                    by_desc[dk] = rw
                elif rw["seed_uid"] not in by_desc[dk]["seed_uids"]:
                    by_desc[dk]["seed_uids"].append(rw["seed_uid"])

            clusters: list[dict[str, Any]] = []
            seen_seed_bases: set[str] = set()
            for rw in sorted(by_desc.values(), key=lambda z: -z["r2_tr"]):
                s_bases = [su.rstrip("+-") for su in rw["seed_uids"]]
                if all(sb in seen_seed_bases for sb in s_bases):
                    continue
                rw["f_va"] = _eval_desc_split(rw["desc"], x_va_lags, stream_info, "va", isin_lut)
                if scan_all_band_units:
                    rec = recruit_units_for_features(
                        lst, base_run, l,
                        rw["f_tr"][..., None], rw["f_va"][..., None], vs,
                        rw["seed_uids"], layer_taken,
                        min_r2_tr=0.35, min_r2_va=0.30, max_units=96, device=dev,
                        layer_cache=rcache,
                    )
                    rw["recruited"] = True
                else:
                    rec = list(rw["seed_uids"])
                    rw["recruited"] = False
                for ru in rec:
                    seen_seed_bases.add(ru.rstrip("+-"))
                rw["rec_units"] = rec
                rw["cluster_score"] = rw["r2_tr"] * math.sqrt(max(1, len(rec)))
                clusters.append(rw)

            cont_up_mlp = _rank_upstream_streams(
                stream_info, l, "mlp", x_tr.shape,
                w_read_mat=(W_g + W_u).astype(np.float32),
                a_tr_mat=mlp_tr_l[:, :, live_m].reshape(-1, n_m),
                max_k=12, bank_route_w_fn=bank_route_w_fn, kind_filter={"real"},
                lift_ctx=lift_ctx, device=dev,
            )

            clusters.sort(key=lambda z: -z["cluster_score"])
            pending_mlp: list[dict[str, Any]] = []
            for cl in clusters:
                kept_units = [u_s for u_s in cl["rec_units"] if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof_est = _desc_dof(cl["desc"])
                if cfg.strict_dof and e_dof_est >= b_dof:
                    continue

                min_r2_va_floor = 0.40 if (V is not None and V <= 32) else (0.15 if (V is not None and V > 256) else 0.18)
                if cl.get("act_seeded"):
                    min_r2_va_floor = max(min_r2_va_floor, 0.25)

                tiered_ex: Any | None = None
                tiered_dom: int | None = None
                r2_va: float | None = None
                if cl["kind"] == "swiglu-gated" and cl["desc"][0] == "if0":
                    r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
                    if r2_va < min_r2_va_floor:
                        continue
                    p_tr_only = _eval_desc_split(cl["desc"][1], x_tr_lags, stream_info, "tr", isin_lut)
                    p_va_only = _eval_desc_split(cl["desc"][1], x_va_lags, stream_info, "va", isin_lut)
                    r2_p_va = _heldout_r2_1d(p_tr_only, cl["a_tr"], p_va_only, cl["a_va"])
                    if r2_va <= r2_p_va:
                        continue
                else:
                    upgraded = False
                    cl_cont_mlp = [(sn, si) for sn, si, sc_u2 in u_up_per_unit[cl["idx_m"]] if si.get("kind") == "real" and sc_u2 >= 0.12]
                    if not cl_cont_mlp:
                        cl_cont_mlp = cont_up_mlp
                    if cl_cont_mlp:
                        gated_up = _find_best_gated_cont_upgrade(
                            cl["desc"], cl["f_tr"], cl["f_va"], cl["a_tr"], cl["a_va"],
                            float(cl["r2_tr"]), 0.0, cl_cont_mlp,
                            b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06, min_r2_va=None,
                        )
                        if gated_up is not None:
                            desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, cont_sn = gated_up
                            cl = dict(cl)
                            cl["desc"] = desc_g
                            cl["f_tr"] = fg_tr
                            cl["f_va"] = fg_va
                            cl["r2_tr"] = r2_g_tr
                            cl["kind"] = "swiglu-gated"
                            cl["dep_streams"] = list(dict.fromkeys([*cl["dep_streams"], cont_sn]))
                            r2_va = r2_g_va
                            upgraded = True
                    if not upgraded and cl["desc"][0] == "tok" and len(cl["desc"][2]) >= 2:
                        lk_t = int(cl["desc"][1])
                        tier_up = _try_amplitude_tiered_case(
                            cl["desc"][2], lk_t, x_tr_lags[lk_t], x_va_lags[lk_t],
                            cl["a_tr"], cl["a_va"], 0.0,
                            b_dof=b_dof, strict_dof=cfg.strict_dof, tlit_fn=_tlit, isin_lut=isin_lut,
                            min_gain_va=0.08, min_r2_va=None,
                        )
                        if tier_up is not None:
                            tiered_ex, f_t_tr, f_t_va, r2_t_tr, r2_t_va, n_tiers = tier_up
                            cl = dict(cl)
                            cl["f_tr"] = f_t_tr
                            cl["f_va"] = f_t_va
                            cl["r2_tr"] = r2_t_tr
                            r2_va = r2_t_va
                            tiered_dom = n_tiers + 1
                    if r2_va is None:
                        r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
                    if r2_va < min_r2_va_floor:
                        continue

                is_gated = cl["kind"] == "swiglu-gated"
                mask_tr = (np.abs(cl["f_tr"]) > 1e-4) if (is_gated or tiered_ex is not None) else (cl["f_tr"] > 0.5)
                mask_va = (np.abs(cl["f_va"]) > 1e-4) if (is_gated or tiered_ex is not None) else (cl["f_va"] > 0.5)
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        if pts[1] == "MLP":
                            tr_u = mlp_tr_l[:, :, int(pts[2])]
                        else:
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    kl_on, kl_off = val_kl_on_off(mask_va, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                ex_c = tiered_ex if tiered_ex is not None else _materialize_desc(cl["desc"], _in_set, _tlit)
                e_dof = shrdlu.expr_dof(ex_c)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                for dep in cl["dep_streams"]:
                    _mat(dep)

                w_s_sum = np.zeros(d, dtype=np.float64)
                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        li_w, site_w, wv = info_w
                        w_dir_sum += wv
                        w_s_sum += a_sc_tr * _sw_d(li_w, site_w, wv)
                        w_r_sum += a_sc_tr * _rw_d(li_w, site_w, wv)
                for u_s in kept_units:
                    layer_taken.add(u_s.rstrip("+-"))
                pending_mlp.append({
                    "cl": cl, "kept_units": kept_units, "b_dof": b_dof, "e_dof": e_dof,
                    "ex_c": ex_c, "r2_va": r2_va, "is_gated": is_gated, "tiered_dom": tiered_dom,
                    "mask_tr": mask_tr, "mask_va": mask_va, "kl_on": kl_on, "kl_off": kl_off,
                    "w_s_sum": w_s_sum, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
                })

            if pending_mlp:
                s_sharp_m = _batch_sharp_dvecs(W_E_dt, [p["w_s_sum"] for p in pending_mlp], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                r_sharp_m = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_mlp], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for p_it, (pol_s, tgt_s, ef_s, _), (pol_r, tgt_r, ef_r, mean_r) in zip(pending_mlp, s_sharp_m, r_sharp_m):
                    cl = p_it["cl"]
                    kept_units = p_it["kept_units"]
                    r2_va = p_it["r2_va"]
                    is_gated = p_it["is_gated"]
                    tiered_dom = p_it["tiered_dom"]
                    basis_tag = f"S->{'S+R' if (pol_s != 'none' and pol_r != 'none') else ('R' if pol_r != 'none' else ('S' if pol_s != 'none' else 'latent'))}"
                    ckind_m = "mlp-tiered" if tiered_dom is not None else cl["kind"]
                    if tiered_dom is not None:
                        pref = "tier"
                    elif cl["desc"][0] == "pos_eq":
                        pref = "bos"
                    elif cl["desc"][0] == "pos_lt":
                        pref = f"pos-lt{int(cl['desc'][1])}"
                    elif cl["kind"] == "multi-branch":
                        pref = "union"
                    elif cl["kind"] == "swiglu-conj":
                        pref = "conj"
                    elif is_gated:
                        pref = "gated"
                    else:
                        pref = "feat"
                    cname = _slug_name(pref, cl["slug_tids"], decode_token, used_names)
                    gl = f"{ckind_m} ({_gloss_tokens(cl['slug_tids'][:4], decode_token)}, r2_tr={cl['r2_tr']:.2f}, r2_va={r2_va:.2f})"
                    if pol_r != "none":
                        gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"

                    s_expr = None
                    if pol_r in ("boost", "suppress") and tgt_r and tiered_dom is None:
                        w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                        if float(w_eff) > 0.05:
                            s_expr = _score_vote_expr(
                                cname, tgt_r, float(w_eff), polarity=pol_r,
                                stream_is_real=is_gated, signed_real=is_gated,
                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                            )
                            combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                    entry = _CircuitEntry(
                        name=cname, kind=ckind_m, expr=p_it["ex_c"],
                        units=kept_units, layers=[l],
                        relp_score=float(cl["sc"]), bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics={
                            "basis": basis_tag, "r2_tr": round(cl["r2_tr"], 4), "r2_va": round(r2_va, 4),
                            "n_units": len(kept_units), "s_out": tgt_s[:4], "r_out": tgt_r[:4],
                            "trig": cl["slug_tids"][:max_set],
                        },
                        is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                        recruited=bool(cl.get("recruited", False)),
                        score_expr=s_expr,
                        notes=f"[{basis_tag}] {ckind_m} ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, p_it["ex_c"], ckind_m, gl))

                    w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                    si_m: dict[str, Any] = {
                        "kind": "int" if tiered_dom is not None else ("real" if is_gated else "bool"),
                        "act_tr": cl["f_tr"], "act_va": cl["f_va"],
                        "bool_tr": p_it["mask_tr"], "bool_va": p_it["mask_va"],
                        "gloss": gl, "layer": l, "sublayer": "mlp",
                        "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                    }
                    if tiered_dom is not None:
                        si_m["domain"] = tiered_dom
                    stream_info[cname] = si_m
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                        unit_to_stream[bu] = cname
                        pts = bu.split()
                        if pts[1] == "MLP":
                            claimed_mlp.add((l, int(pts[2])))
                        elif pts[1] == "OV":
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            claimed_ov.add((l, hi, ci))

        if raw_r_refine:
            raw_r_refine.sort(key=lambda z: -z["r2_tr"])
            by_rr_key: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rr in raw_r_refine:
                k_rr = (tuple(rr["r_toks"]), rr.get("pred_in_desc"))
                if k_rr not in by_rr_key:
                    rr["seed_uids"] = [rr["seed_uid"]]
                    by_rr_key[k_rr] = rr
                elif rr["seed_uid"] not in by_rr_key[k_rr]["seed_uids"]:
                    by_rr_key[k_rr]["seed_uids"].append(rr["seed_uid"])

            rr_cap = 256 if scan_all_band_units else 32
            rr_min_va = 0.20 if (V is not None and V > 256) else 0.25
            seen_rr_units: set[str] = set(layer_taken)
            rr_cands_pass: list[tuple[dict[str, Any], list[str], float, np.ndarray, np.ndarray, np.ndarray]] = []
            for rr in sorted(by_rr_key.values(), key=lambda z: -z["r2_tr"])[:rr_cap]:
                seed_avail = [u_s for u_s in rr["seed_uids"] if u_s.rstrip("+-") not in seen_rr_units]
                if not seed_avail:
                    continue
                r2_va = _heldout_r2_1d(rr["f_tr"], rr["a_tr"], rr["f_va"], rr["a_va"])
                if r2_va < rr_min_va:
                    continue
                mask_tr = rr["f_tr"] > 0.5
                mask_va = rr["f_va"] > 0.5
                if not (mask_va.any() and (~mask_va).any()):
                    continue
                rec_rr = (
                    recruit_units_for_features(
                        lst, base_run, l,
                        rr["f_tr"][..., None], rr["f_va"][..., None], vs,
                        seed_avail, seen_rr_units,
                        min_r2_tr=0.25, min_r2_va=0.20, max_units=64, device=dev,
                        layer_cache=rcache,
                        site_filter="mlp",
                    )
                    if scan_all_band_units
                    else list(seed_avail)
                )
                kept_units = [u_s for u_s in rec_rr if u_s.rstrip("+-") not in seen_rr_units]
                if not kept_units:
                    continue
                a_sc_tr = float(rr["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                w_r_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_r_sum += a_sc_tr * _rw_d(info_w[0], info_w[1], info_w[2])
                    seen_rr_units.add(u_s.rstrip("+-"))
                rr_cands_pass.append((rr, kept_units, r2_va, mask_tr, mask_va, w_r_sum))

            if rr_cands_pass:
                rr_sharps = _batch_sharp_dvecs(W_U_dt, [z[5] for z in rr_cands_pass], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for (rr, kept_units_raw, r2_va, mask_tr, mask_va, _), (pol_r, tgt_r, ef_r, mean_r) in zip(rr_cands_pass, rr_sharps):
                    kept_units = [u_s for u_s in kept_units_raw if u_s.rstrip("+-") not in layer_taken]
                    if not kept_units or pol_r == "none" or not tgt_r:
                        continue
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) <= 0.05:
                        continue
                    # v4: NEVER bare `out`! Use `top` (bound to `(argmax draft)`).
                    cond_draft = _in_set("top", rr["r_toks"])
                    pred_in_ex: Any | None = (
                        _materialize_desc(rr["pred_in_desc"], _in_set, _tlit)
                        if rr.get("pred_in_desc") is not None
                        else None
                    )
                    cond_r: Any = ["and", cond_draft, pred_in_ex] if pred_in_ex is not None else cond_draft
                    rule = _score_vote_expr(
                        cond_r, tgt_r, float(w_eff), polarity=pol_r,
                        use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                    )
                    b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                    e_dof = shrdlu.expr_dof(rule)
                    if cfg.strict_dof and e_dof >= b_dof:
                        continue
                    kl_on_r: float | None = None
                    kl_off_r: float | None = None
                    if run_causal and n_causal_checks < max_causal_per_layer:
                        ab_rr: dict[str, torch.Tensor] = {}
                        for u_s in kept_units:
                            bu_r = u_s.rstrip("+-")
                            pts_r = bu_r.split()
                            if pts_r[1] == "MLP":
                                tr_u = mlp_tr_l[:, :, int(pts_r[2])]
                            else:
                                hi_r, ci_r = (int(z) for z in pts_r[2].split(".", 1))
                                tr_u = _act_cpu(l, "ov")[:vs, :, hi_r * ly.head_dim + ci_r]
                            off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                            ab_rr[bu_r] = torch.full((1, T), off_v, device=dev, dtype=dt)
                        assert val_kl_on_off is not None
                        kl_on_r, kl_off_r = val_kl_on_off(mask_va, ablate=ab_rr)
                        n_causal_checks += 1
                        if cfg.verify_subcircuit:
                            if kl_on_r < max(1e-4, 2.0 * kl_off_r):
                                continue
                        elif kl_on_r <= max(1e-5, 1.3 * kl_off_r):
                            continue
                    for dep in rr.get("pred_in_deps", ()):
                        _mat(dep)
                    cname = _slug_name("refine", [rr["r_toks"][0], tgt_r[0]], decode_token, used_names)
                    gl = f"draft({_gloss_tokens(rr['r_toks'][:4], decode_token)})"
                    if pred_in_ex is not None:
                        gl += " & cond"
                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                    meta_rr_sw: dict[str, Any] = {
                        "basis": "R->R", "draft_trig": rr["r_toks"], "targets": tgt_r,
                        "r2_tr": round(rr["r2_tr"], 4), "r2_va": round(r2_va, 4),
                        "n_units": len(kept_units), "recruited": bool(scan_all_band_units),
                    }
                    if pred_in_ex is not None:
                        meta_rr_sw["pred_in_expr"] = copy.deepcopy(pred_in_ex)
                    entry = _CircuitEntry(
                        name=cname, kind="r-refine", expr=rule,
                        units=kept_units, layers=[l],
                        relp_score=float(rr["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                        ablate_kl=None if kl_on_r is None else round(kl_on_r, 5),
                        control_kl=None if kl_off_r is None else round(kl_off_r, 5),
                        metrics=meta_rr_sw,
                        is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                        recruited=bool(scan_all_band_units),
                        score_expr=rule,
                        notes=f"[R->R] batched draft refinement ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    refine_rules.append((rule, gl))
                    for u_s in kept_units:
                        bu_r = u_s.rstrip("+-")
                        layer_taken.add(bu_r)
                        lifted_unit_dof[bu_r] = _unit_dof_by_name(lst, bu_r)
                        pts_r = bu_r.split()
                        if pts_r[1] == "MLP":
                            claimed_mlp.add((l, int(pts_r[2])))
                        elif pts_r[1] == "OV":
                            hi_r, ci_r = (int(z) for z in pts_r[2].split(".", 1))
                            claimed_ov.add((l, hi_r, ci_r))

        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

    return added


def _lift_polysemantic_branches(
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
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    struct_classes: list[dict[str, Any]] | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """Multi-branch sparse OMP (`k=2..6`) polysemantic splitting on unclaimed high-kurtosis units (v4)."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = 8

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, site: str, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, site, W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, site, W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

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
    isin_lut = _make_isin_lut(V, x_tr, x_va)
    N_tr = int(x_tr.size)
    pos_cands_poly = _positional_desc_cands(x_tr.shape, can_cur_pos=can_cur_pos, use_ape=bool(lst.pos_embed))
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        for site in ("mlp", "attn"):
            act_key = "mlp" if site == "mlp" else "ov"
            if act_key not in base_run.layers[l]:
                continue
            if site == "mlp" and ly.mlp.shape[0] <= 0:
                continue
            act_all_l = _act_cpu(l, act_key)
            if int(act_all_l.shape[1]) != T:
                continue

            act_tr_l = act_all_l[:vs]
            act_va_l = act_all_l[vs:]
            U_l = int(act_tr_l.shape[-1])
            kurt_l = _excess_kurtosis(act_tr_l.reshape(-1, U_l))

            cand_units: list[tuple[float, str, int, int, int, float]] = []
            if site == "mlp":
                sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or f"L{l} MLP {m}" in layer_taken or not ly.mlp[m, 2].any():
                        continue
                    kv = float(kurt_l[m])
                    if kv >= 8.0 and float(act_tr_l[:, :, m].std()) >= 1e-5:
                        cand_units.append((float(sc_l[m]), f"L{l} MLP {m}", m, 0, m, kv))
            else:
                H_l, D_l = ly.heads, ly.head_dim
                sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or f"L{l} OV {h}.{c}" in layer_taken or not ly.ov[h, c, 2].any():
                            continue
                        u = h * D_l + c
                        kv = float(kurt_l[u])
                        if kv >= 8.0 and float(act_tr_l[:, :, u].std()) >= 1e-5:
                            cand_units.append((float(sc_l[h, c]), f"L{l} OV {h}.{c}", u, h, c, kv))

            if not cand_units:
                continue
            cand_units.sort(key=lambda z: (-(z[0] * math.log1p(max(0.0, z[5]))), -z[0], -z[5]))
            cap_u = 256 if scan_all_band_units else min(256, max(cfg.top_k_mlp_units, 128) if site == "mlp" else max(cfg.top_k_ov_units, 128))
            cand_units = cand_units[:cap_u]

            n_u = len(cand_units)
            sl_peaks: list[tuple[list[int], list[int]]] = []
            sl_alt_peaks: list[tuple[list[int], list[int]]] = []
            struct_hits_p: list[tuple[str, list[int], float] | None] = [None] * n_u
            struct_hits_m: list[tuple[str, list[int], float] | None] = [None] * n_u
            if site == "mlp":
                m_ids = [z[4] for z in cand_units]
                W_read = (ly.mlp[m_ids, 0] + ly.mlp[m_ids, 1]).astype(np.float32)
                if lift_ctx is not None:
                    sl_c = lift_ctx.mlp_slens_peaks(
                        l, m_ids, max_tokens=max_set, need_spectral=(V >= 64), struct_classes=struct_classes
                    )
                    sl_peaks = sl_c["gp_peaks"]
                    sl_alt_peaks = sl_c["gm_peaks"]
                    struct_hits_p = sl_c["struct_hits_p"]
                    struct_hits_m = sl_c["struct_hits_m"]
                else:
                    W_alt = (ly.mlp[m_ids, 0] - ly.mlp[m_ids, 1]).astype(np.float32)
                    for s0 in range(0, n_u, 256):
                        e0 = min(n_u, s0 + 256)
                        sr_t = _sr_batch(l, site, W_read[s0:e0])
                        sl_peaks.extend(_extract_slens_peaks_batch(sr_t, max_tokens=max_set))
                        if struct_classes:
                            struct_hits_p[s0:e0] = _detect_structural_class_batch(sr_t, struct_classes)
                        del sr_t
                        sr_a = _sr_batch(l, site, W_alt[s0:e0])
                        sl_alt_peaks.extend(_extract_slens_peaks_batch(sr_a, max_tokens=max_set))
                        if struct_classes:
                            struct_hits_m[s0:e0] = _detect_structural_class_batch(sr_a, struct_classes)
                        del sr_a
            else:
                W_read = np.stack([ly.ov[z[3], z[4], 1] for z in cand_units], axis=0).astype(np.float32)
                if lift_ctx is not None:
                    ov_flat_ids = [z[2] for z in cand_units]
                    ov_sl = lift_ctx.ov_slens_peaks(
                        l, ov_flat_ids, max_tokens=max_set, need_spectral=(V >= 64),
                        struct_classes=struct_classes, struct_min_z=2.5,
                    )
                    sl_peaks = ov_sl["v_peaks"]
                    sl_alt_peaks = ov_sl["g_peaks"]
                    struct_hits_p = ov_sl["v_struct_p"]
                else:
                    W_alt = np.stack([ly.ov[z[3], z[4], 0] for z in cand_units], axis=0).astype(np.float32)
                    for s0 in range(0, n_u, 256):
                        e0 = min(n_u, s0 + 256)
                        sr_t = _sr_batch(l, site, W_read[s0:e0])
                        sl_peaks.extend(_extract_slens_peaks_batch(sr_t, max_tokens=max_set))
                        if struct_classes:
                            struct_hits_p[s0:e0] = _detect_structural_class_batch(sr_t, struct_classes)
                        del sr_t
                        sr_a = _sr_batch(l, site, W_alt[s0:e0])
                        sl_alt_peaks.extend(_extract_slens_peaks_batch(sr_a, max_tokens=max_set))
                        del sr_a

            sel_flat_u = [z[2] for z in cand_units]
            up_per_unit = _per_unit_upstream_candidates(
                stream_info, l, site, x_tr.shape,
                W_read, act_tr_l[:, :, sel_flat_u].reshape(-1, n_u),
                top_k_per_unit=32, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
                lift_ctx=lift_ctx,
            )

            raw_poly: list[dict[str, Any]] = []

            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i, kv_u) in enumerate(cand_units):
                if base_uid in layer_taken:
                    continue
                a_tr = act_tr_l[:, :, flat_u].astype(np.float64)
                a_va = act_va_l[:, :, flat_u].astype(np.float64)
                y_flat = a_tr.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                pred_cands: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                seen_desc: set[tuple[Any, ...]] = set()

                def _try_add_pred(desc_p: tuple[Any, ...], m_tr: np.ndarray, tids: list[int], deps: list[str]) -> None:
                    if len(pred_cands) >= 64 or desc_p in seen_desc:
                        return
                    cnt = int(m_tr.sum())
                    if cnt < 2 or cnt >= N_tr - 2:
                        return
                    seen_desc.add(desc_p)
                    pred_cands.append((desc_p, m_tr, tids, deps))

                # 0. NoPE / APE positional & BOS branches
                for p_desc, p_mask, _ in pos_cands_poly:
                    _try_add_pred(p_desc, p_mask, [], [])

                # 1. S-lens peaks (single tokens + multi-token greedy set <= 8)
                pos_pk, neg_pk = sl_peaks[idx_u]
                alt_pos, alt_neg = sl_alt_peaks[idx_u]
                all_sl0 = list(dict.fromkeys(pos_pk[:6] + alt_pos[:6] + neg_pk[:4] + alt_neg[:2]))
                for t in all_sl0[:8]:
                    _try_add_pred(("tok", 0, (int(t),)), x_tr == int(t), [int(t)], [])
                if len(all_sl0) >= 2:
                    for psgn_g in (1, -1):
                        yc_g = y_c * psgn_g
                        sub_sl = _greedy_prune_tokens(
                            all_sl0, pos_maps_lags[0], yc_g, y_ss,
                            max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=False,
                        )
                        if len(sub_sl) >= 2:
                            _try_add_pred(("tok", 0, tuple(sub_sl)), _fast_isin(x_tr, sub_sl, isin_lut), sub_sl[:2], [])

                # 2. Structural token-class branches
                for sh_u, psgn_s in ((struct_hits_p[idx_u], 1), (struct_hits_m[idx_u], -1)):
                    if sh_u is not None and sh_u[1]:
                        sub_st = _greedy_prune_tokens(
                            sh_u[1], pos_maps_lags[0], y_c * psgn_s, y_ss,
                            max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                        )
                        if sub_st:
                            _try_add_pred(("tok", 0, tuple(sub_st)), _fast_isin(x_tr, sub_st, isin_lut), sub_st[:2], [])

                # 3. `stream_stats` lags 0..3 + mined n-gram / skip-bigram branches on both poles!
                top_lag_toks: dict[int, list[int]] = {k: [] for k in range(n_lags)}
                if stream_stats is not None:
                    if can_prev:
                        for psgn in (1, -1):
                            for desc_ng, m_ng, tids_ng in _stream_ngram_cands(stream_stats, l, act_key, flat_u, psgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags):
                                _try_add_pred(desc_ng, m_ng, tids_ng[:3], [])
                    for lag_k in range(n_lags):
                        pmap_k = pos_maps_lags[lag_k]
                        for psgn in (1, -1):
                            st_toks = _stream_lag_toks(stream_stats, l, act_key, flat_u, psgn, lag_k, 8)
                            if not st_toks:
                                continue
                            for t in st_toks[:8]:
                                if int(t) not in top_lag_toks[lag_k]:
                                    top_lag_toks[lag_k].append(int(t))
                                _try_add_pred(("tok", lag_k, (int(t),)), x_tr_lags[lag_k] == int(t), [int(t)], [])
                            if len(st_toks) >= 2:
                                sub_k = _greedy_prune_tokens(
                                    st_toks, pmap_k, y_c * psgn, y_ss,
                                    max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=False,
                                )
                                if len(sub_k) >= 2:
                                    _try_add_pred(("tok", lag_k, tuple(sub_k)), _fast_isin(x_tr_lags[lag_k], sub_k, isin_lut), sub_k[:2], [])

                # 4. Top-10 highest-scoring upstream streams (from GPU top-32 search) + canonical 2-stream & lag-1 conjunctions
                poly_up_list: list[tuple[tuple[Any, ...], np.ndarray, str]] = []
                for sn, si, sc_up in up_per_unit[idx_u][:10]:
                    if sc_up >= 0.10:
                        d_up = ("seed", 0, sn, si["kind"] == "bool")
                        _try_add_pred(d_up, si["bool_tr"], [], [sn])
                        if len(poly_up_list) < 6 and _stream_bool_tr_cnt(si) >= 2:
                            poly_up_list.append((d_up, si["bool_tr"], sn))
                for ia_p, (da_p, ma_p, sna_p) in enumerate(poly_up_list[:4]):
                    for db_p, mb_p, snb_p in poly_up_list[ia_p + 1 : 4]:
                        mc_p = ma_p & mb_p
                        if int(mc_p.sum()) >= 2:
                            _try_add_pred(_canon_comm_desc("and", da_p, db_p), mc_p, [], [sna_p, snb_p])
                    if 1 in x_tr_lags:
                        for tk_prev in top_lag_toks[1][:2]:
                            mc_l1 = (x_tr_lags[1] == tk_prev) & ma_p
                            if int(mc_l1.sum()) >= 2:
                                _try_add_pred(_canon_comm_desc("and", ("tok", 1, (tk_prev,)), da_p), mc_l1, [tk_prev], [sna_p])
                    for tk_cur in (top_lag_toks[0][:2] or all_sl0[:2]):
                        mc_l0 = ma_p & (x_tr == tk_cur)
                        if int(mc_l0.sum()) >= 2:
                            _try_add_pred(_canon_comm_desc("and", da_p, ("tok", 0, (tk_cur,))), mc_l0, [tk_cur], [sna_p])

                # 5. Empirical top firing tokens across lags 0..2 + per-lag greedy multi-token sets
                if stream_stats is None or len(pred_cands) < 16:
                    for psgn in (1, -1):
                        a_p = a_tr * psgn
                        for lag_k in range(min(3, n_lags)):
                            if lift_ctx is not None:
                                emp_k = lift_ctx.top_firing_tokens(l, act_key, flat_u, psgn, lag_k, a_p, x_tr_lags[lag_k], max_tokens=8, q_hi=0.96)
                            else:
                                emp_k = _top_firing_tokens(a_p, x_tr_lags[lag_k], max_tokens=8, q_hi=0.96, pos_map=pos_maps_lags[lag_k])
                            for t in emp_k[:4 if lag_k > 0 else 6]:
                                if int(t) not in top_lag_toks[lag_k]:
                                    top_lag_toks[lag_k].append(int(t))
                                _try_add_pred(("tok", lag_k, (int(t),)), x_tr_lags[lag_k] == int(t), [int(t)], [])
                            if len(emp_k) >= 2:
                                sub_e = _greedy_prune_tokens(
                                    emp_k, pos_maps_lags[lag_k], y_c * psgn, y_ss,
                                    max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=False,
                                )
                                if len(sub_e) >= 2:
                                    _try_add_pred(("tok", lag_k, tuple(sub_e)), _fast_isin(x_tr_lags[lag_k], sub_e, isin_lut), sub_e[:2], [])

                # 6. Conjunctive `(and (prev in k) in)` candidate branches!
                lag0_t = top_lag_toks[0][:3] or all_sl0[:3]
                for lag_k in (1, 2):
                    if lag_k >= n_lags:
                        break
                    for tk_prev in top_lag_toks[lag_k][:3]:
                        m_prev = x_tr_lags[lag_k] == tk_prev
                        for tk_cur in lag0_t:
                            mc = m_prev & (x_tr == tk_cur)
                            if int(mc.sum()) >= 2:
                                _try_add_pred(
                                    _canon_comm_desc("and", ("tok", lag_k, (tk_prev,)), ("tok", 0, (tk_cur,))),
                                    mc, [tk_prev, tk_cur], [],
                                )

                if len(pred_cands) < 2:
                    continue

                # Pre-screen candidates with cheap vectorized dot product `r2_single >= 0.035` BEFORE `M_f @ M_f.T` & OMP!
                M_f_all = np.stack([pc[1].reshape(-1) for pc in pred_cands], axis=0).astype(np.float32)
                m_cnt_all = M_f_all.sum(axis=1)
                f_ss_single = m_cnt_all.astype(np.float64) * (1.0 - m_cnt_all.astype(np.float64) / float(N_tr))
                res = y_c.astype(np.float32, copy=True)
                dots0 = (M_f_all @ res).astype(np.float64)
                r2_single = np.where(
                    f_ss_single > 1e-10,
                    (dots0 * dots0) / (np.maximum(f_ss_single, 1e-10) * y_ss),
                    0.0,
                )
                keep_c = np.flatnonzero(r2_single >= 0.035)
                if keep_c.size < 2:
                    continue
                pred_cands = [pred_cands[int(i)] for i in keep_c.tolist()]
                K_c = len(pred_cands)
                M_f = np.ascontiguousarray(M_f_all[keep_c], dtype=np.float32)
                m_cnt = np.maximum(m_cnt_all[keep_c], np.float32(1.0))
                blocked_by = ((M_f @ M_f.T) / m_cnt[:, None]) >= 0.20

                F_res = M_f
                F_res -= F_res.mean(axis=1, keepdims=True)
                f_ss = (F_res * F_res).sum(axis=1)
                f_ss_floor = np.maximum(np.float32(1e-10), np.float32(1e-6) * f_ss)
                avail = np.ones(K_c, dtype=bool)
                r2_cur = 0.0
                sel_indices: list[int] = []
                sel_masks: list[np.ndarray] = []

                for _ in range(8):
                    valid = avail & (f_ss >= f_ss_floor)
                    if not valid.any():
                        break
                    dots = F_res @ res
                    dr2 = np.where(valid, (dots.astype(np.float64) * dots.astype(np.float64)) / (np.maximum(f_ss.astype(np.float64), 1e-10) * y_ss), -1.0)
                    best_ci = int(np.argmax(dr2))
                    if float(dr2[best_ci]) < 0.035:
                        break
                    v_best = F_res[best_ci]
                    v_ss = float(np.dot(v_best, v_best))
                    if v_ss < 1e-10:
                        avail[best_ci] = False
                        continue
                    q_new = v_best / np.float32(math.sqrt(v_ss))
                    dot_qr = float(np.dot(q_new, res))
                    best_dr2 = (dot_qr * dot_qr) / y_ss
                    if best_dr2 < 0.035:
                        break
                    sel_indices.append(best_ci)
                    sel_masks.append(pred_cands[best_ci][1])
                    avail &= ~blocked_by[:, best_ci]
                    avail[best_ci] = False
                    res -= np.float32(dot_qr) * q_new
                    r2_cur += best_dr2
                    proj = F_res @ q_new
                    F_res -= np.outer(proj, q_new)
                    f_ss = np.maximum(np.float32(0.0), f_ss - proj * proj)

                k_br = len(sel_indices)
                if k_br < 2 or r2_cur < 0.30:
                    continue

                any_tr = np.zeros_like(sel_masks[0], dtype=bool)
                for mm in sel_masks:
                    any_tr |= mm
                base_mu = float(a_tr[~any_tr].mean()) if (~any_tr).any() else float(a_tr.mean())
                br_deltas = [float(a_tr[sel_masks[bi]].mean()) - base_mu for bi in range(k_br)]
                br_order = sorted(range(k_br), key=lambda bi: abs(br_deltas[bi]))
                raw_ord_descs = [pred_cands[sel_indices[bi]][0] for bi in br_order]
                raw_ord_m_tr = [sel_masks[bi] for bi in br_order]
                pruned_br = _prune_shadowed_cond_branches(
                    raw_ord_descs, raw_ord_m_tr, x_tr_lags=x_tr_lags, isin_lut=isin_lut,
                )
                if len(pruned_br) < 2:
                    continue
                k_br = len(pruned_br)
                ord_descs = [d_p for _, d_p, _ in pruned_br]
                ord_m_tr = [m_p for _, _, m_p in pruned_br]
                kept_br_deltas = [br_deltas[br_order[oi]] for oi, _, _ in pruned_br]
                ord_tids = [t for oi, _, _ in pruned_br for t in pred_cands[sel_indices[br_order[oi]]][2]]
                ord_deps = list(dict.fromkeys(dp for oi, _, _ in pruned_br for dp in pred_cands[sel_indices[br_order[oi]]][3]))

                enum_tr = np.zeros((vs, T), dtype=np.int64)
                enum_va = np.zeros((x_va.shape[0], T), dtype=np.int64)
                ord_m_va = [_eval_desc_split(d_j, x_va_lags, stream_info, "va", isin_lut) > 0.5 for d_j in ord_descs]
                for bi in range(k_br - 1, -1, -1):
                    enum_tr = np.where(ord_m_tr[bi], bi + 1, enum_tr)
                    enum_va = np.where(ord_m_va[bi], bi + 1, enum_va)

                oh_tr = np.stack([(enum_tr == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)
                oh_va = np.stack([(enum_va == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)

                # Select `use_or_union` strictly on internal train split (NEVER held-out val!)
                same_sign = all(d_b > 0 for d_b in kept_br_deltas) or all(d_b < 0 for d_b in kept_br_deltas)
                use_or_union = False
                if same_sign and k_br <= 4:
                    or_tr = (enum_tr > 0).astype(np.float64)
                    if vs >= 4:
                        mid = vs // 2
                        r2_multi_in = _heldout_r2_multi(oh_tr[:mid], a_tr[:mid], oh_tr[mid:], a_tr[mid:])
                        r2_or_in = _heldout_r2_1d(or_tr[:mid], a_tr[:mid], or_tr[mid:], a_tr[mid:])
                    else:
                        r2_multi_in = _heldout_r2_multi(oh_tr, a_tr, oh_tr, a_tr)
                        r2_or_in = _heldout_r2_1d(or_tr, a_tr, or_tr, a_tr)
                    if r2_or_in >= max(0.28, r2_multi_in - 0.04):
                        use_or_union = True

                # Single held-out validation gate on the already-selected model
                if use_or_union:
                    or_tr = (enum_tr > 0).astype(np.float64)
                    or_va = (enum_va > 0).astype(np.float64)
                    r2_va = _heldout_r2_1d(or_tr, a_tr, or_va, a_va)
                else:
                    r2_va = _heldout_r2_multi(oh_tr, a_tr, oh_va, a_va)
                if r2_va < 0.25:
                    continue

                raw_poly.append({
                    "r2_tr": r2_cur, "r2_va": r2_va, "k": k_br, "sc": sc_u,
                    "base_uid": base_uid, "site": site, "descs": ord_descs,
                    "tids": ord_tids, "deps": ord_deps, "use_or": use_or_union,
                    "enum_tr": enum_tr, "enum_va": enum_va, "oh_tr": oh_tr, "oh_va": oh_va,
                    "a_tr": a_tr, "a_va": a_va,
                })

            if not raw_poly:
                continue

            raw_poly.sort(key=lambda z: -z["r2_tr"])
            for rp in raw_poly:
                if rp["base_uid"] in layer_taken:
                    continue
                use_or = bool(rp.get("use_or", False))
                rec_f_tr = (rp["enum_tr"] > 0).astype(np.float64)[..., None] if use_or else rp["oh_tr"]
                rec_f_va = (rp["enum_va"] > 0).astype(np.float64)[..., None] if use_or else rp["oh_va"]
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    rec_f_tr, rec_f_va, vs,
                    [rp["base_uid"]], layer_taken,
                    min_r2_tr=0.30, min_r2_va=0.25, max_units=96, device=dev,
                    layer_cache=rcache,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                if use_or:
                    or_descs = sorted(rp["descs"], key=_desc_sort_key)
                    ex_poly: Any = _materialize_bool_desc(or_descs[0], _in_set, _tlit)
                    for d_j in or_descs[1:]:
                        ex_poly = ["or", ex_poly, _materialize_bool_desc(d_j, _in_set, _tlit)]
                else:
                    ex_poly = ["cond"]
                    for bi, d_j in enumerate(rp["descs"]):
                        ex_poly.append([_materialize_bool_desc(d_j, _in_set, _tlit), bi + 1])
                    ex_poly.append(["else", 0])

                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_poly)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                mask_tr = rp["enum_tr"] > 0
                mask_va = rp["enum_va"] > 0
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        if pts[1] == "MLP":
                            tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                        else:
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    kl_on, kl_off = val_kl_on_off(mask_va, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                for dep in rp["deps"]:
                    _mat(dep)

                w_dir_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_dir_sum += info_w[2]
                w_dir_n = float(np.linalg.norm(w_dir_sum))

                ckind_p = "multi-branch" if use_or else "poly-branch"
                cname = _slug_name("union" if use_or else "poly", rp["tids"][:3], decode_token, used_names)
                gl = f"{'or' if use_or else 'poly'}-{rp['k']}br ({_gloss_tokens(rp['tids'][:4], decode_token)}, r2_tr={rp['r2_tr']:.2f}, r2_va={rp['r2_va']:.2f})"
                entry = _CircuitEntry(
                    name=cname, kind=ckind_p, expr=ex_poly,
                    units=kept_units, layers=[l],
                    relp_score=float(rp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": "S->S" if use_or else "S->poly", "n_branches": rp["k"],
                        "r2_tr": round(float(rp["r2_tr"]), 4), "r2_va": round(float(rp["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                        "partial_branch": bool(rp["r2_va"] < 0.60),
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                    recruited=True,
                    notes=f"[{'S->S' if use_or else 'S->poly'}] {rp['k']}-branch {'union' if use_or else 'polysemantic split'} ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_poly, ckind_p, gl))
                si_poly: dict[str, Any] = {
                    "kind": "bool" if use_or else "int",
                    "act_tr": mask_tr.astype(np.float64) if use_or else rp["enum_tr"].astype(np.float64),
                    "act_va": mask_va.astype(np.float64) if use_or else rp["enum_va"].astype(np.float64),
                    "bool_tr": mask_tr, "bool_va": mask_va,
                    "gloss": gl, "layer": l, "sublayer": site,
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                if not use_or:
                    si_poly["domain"] = rp["k"] + 1
                stream_info[cname] = si_poly
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "MLP":
                        claimed_mlp.add((l, int(pts[2])))
                    elif pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))

    return added


def _complete_linkage_ball_clusters(
    sim_abs: np.ndarray,
    *,
    thresh: float = 0.45,
    min_size: int = 2,
    max_size: int = 32,
) -> list[list[int]]:
    """Deterministic greedy complete-linkage ball clustering on `|C_act| >= thresh` (size `min_size..max_size`)."""
    N = int(sim_abs.shape[0])
    if N < min_size:
        return []
    adj = sim_abs >= float(thresh)
    np.fill_diagonal(adj, False)
    deg = adj.sum(axis=1)
    # Seed by highest degree (tie-break by input RelP order `i`)
    order = sorted(range(N), key=lambda i: (-int(deg[i]), i))
    assigned = np.zeros(N, dtype=bool)
    clusters: list[list[int]] = []
    for seed in order:
        if assigned[seed] or deg[seed] == 0:
            continue
        nbrs = [int(j) for j in np.flatnonzero(adj[seed] & (~assigned)).tolist()]
        if not nbrs:
            continue
        nbrs.sort(key=lambda j: -float(sim_abs[seed, j]))
        cl = [seed]
        for j in nbrs:
            if len(cl) >= max_size:
                break
            if all(bool(adj[j, k]) for k in cl):
                cl.append(j)
        if len(cl) >= min_size:
            for k in cl:
                assigned[k] = True
            clusters.append(sorted(cl))
    return clusters


def _lift_bos_anchor_banks(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    sites: tuple[str, ...] = ("mlp", "attn"),
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    min_bos_ratio: float = 25.0,
    min_bos_sq: float = 1e-4,
    min_r2_va: float = 0.70,
) -> list[_CircuitEntry]:
    """Pre-peel BOS-dedicated MLP/OV units (`E[a^2|t=0] / E[a^2|t>=1] >= 25`) into zero-DOF `(= (cur-pos) 0)` banks.

    Detected strictly on train `[:vs]`, verified per-unit on held-out `x_va` (`r2_va >= 0.70`), so massive
    `t=0` BOS spikes never collapse late-layer SVD / write-space clustering rank.
    """
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 2 or not (lst.causal and (lst.arch != "btga" or lst.pos_embed)):
        return []
    l_lo, l_hi = layer_range
    d = lst.d
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            return rs_lenses.r_write_dvec(li, site, v_d, W_U_dt)
        return v_d.astype(np.float64)

    Bv = int(x_va.shape[0])
    m_bos_tr = np.zeros((vs, T), dtype=bool)
    m_bos_tr[:, 0] = True
    m_bos_va = np.zeros((Bv, T), dtype=bool)
    m_bos_va[:, 0] = True
    f_bos_tr = m_bos_tr.astype(np.float64)
    f_bos_va = m_bos_va.astype(np.float64)
    ex_bos: Any = ["=", ["cur-pos"], 0]
    e_dof_bos = shrdlu.expr_dof(ex_bos)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None)

        for site in sites:
            if site == "mlp":
                if ly.mlp.shape[0] <= 0 or "mlp" not in base_run.layers[l]:
                    continue
                act_key = "mlp"
            else:
                if "ov" not in base_run.layers[l] or ly.mixer not in ("bgdn", "btga"):
                    continue
                act_key = "ov"
            act_t = base_run.layers[l][act_key]
            if int(act_t.shape[1]) != T:
                continue

            u_list: list[tuple[float, str, int, int, int, np.ndarray]] = []
            if site == "mlp":
                sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or not ly.mlp[m, 2].any():
                        continue
                    u_list.append((float(sc_l[m]), f"L{l} MLP {m}", m, 0, m, ly.mlp[m, 2].astype(np.float64)))
            else:
                H_l, D_l = ly.heads, ly.head_dim
                sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or not ly.ov[h, c, 2].any():
                            continue
                        u_list.append((float(sc_l[h, c]), f"L{l} OV {h}.{c}", h * D_l + c, h, c, ly.ov[h, c, 2].astype(np.float64)))

            if not u_list:
                continue

            flat_ids = [z[2] for z in u_list]
            # Compute `sq_t0` / `sq_tge1` directly on device (zero CPU copy of rejected units!)
            with torch.no_grad():
                flat_ids_t = torch.as_tensor(flat_ids, device=act_t.device, dtype=torch.long)
                a_tr_t = act_t[:vs]
                sq_t0_all = a_tr_t[:, 0, :].float().square().mean(dim=0)
                sq_tge1_all = a_tr_t[:, 1:, :].float().square().mean(dim=(0, 1))
                sq_t0 = sq_t0_all.index_select(0, flat_ids_t).cpu().numpy().astype(np.float64)
                sq_tge1 = sq_tge1_all.index_select(0, flat_ids_t).cpu().numpy().astype(np.float64)
                del flat_ids_t, sq_t0_all, sq_tge1_all
            bos_ratio = sq_t0 / np.maximum(sq_tge1, 1e-12)
            cand_idx = np.flatnonzero((sq_t0 > min_bos_sq) & (bos_ratio >= min_bos_ratio))
            if cand_idx.size == 0:
                continue

            # Copy ONLY the surviving candidate columns to CPU!
            cand_flats = [u_list[int(i)][2] for i in cand_idx.tolist()]
            with torch.no_grad():
                cand_flats_t = torch.as_tensor(cand_flats, device=act_t.device, dtype=torch.long)
                cand_act = act_t.index_select(-1, cand_flats_t).detach().float().cpu().numpy()
                del cand_flats_t
            cand_tr = cand_act[:vs]
            cand_va = cand_act[vs:]

            # Strict per-unit held-out R² verification (`r2_va >= 0.70`)
            U_tr = np.ascontiguousarray(cand_tr.reshape(-1, cand_idx.size).T, dtype=np.float32)
            U_va = np.ascontiguousarray(cand_va.reshape(-1, cand_idx.size).T, dtype=np.float32)
            keep_mask = _prune_participating_units(U_tr, U_va, f_bos_tr, f_bos_va, min_r2_tr=0.50, min_r2_va=min_r2_va)
            kept_local = np.flatnonzero(keep_mask)
            if kept_local.size == 0:
                continue

            kept_idx = [int(cand_idx[int(k)]) for k in kept_local.tolist()]
            kept_units = [u_list[i][1] for i in kept_idx]
            b_dof = sum(_unit_dof_by_name(lst, bu) for bu in kept_units)
            if cfg.strict_dof and e_dof_bos >= b_dof:
                continue

            # Compute signed bank trace & held-out R² (hoist `_rw_d` outside the per-unit sum!)
            diffs_t0: list[float] = []
            w_dir_sum = np.zeros(d, dtype=np.float64)
            bank_tr = np.zeros((vs, T), dtype=np.float64)
            bank_va = np.zeros((Bv, T), dtype=np.float64)
            for k_loc, i in zip(kept_local.tolist(), kept_idx):
                _, _, _, _, _, wv = u_list[i]
                a_tr_u = cand_tr[:, :, int(k_loc)].astype(np.float64)
                a_va_u = cand_va[:, :, int(k_loc)].astype(np.float64)
                d0 = float(a_tr_u[:, 0].mean() - a_tr_u[:, 1:].mean())
                sgn_u = 1.0 if d0 >= 0.0 else -1.0
                diffs_t0.append(abs(d0))
                bank_tr += sgn_u * a_tr_u
                bank_va += sgn_u * a_va_u
                w_dir_sum += d0 * wv
            w_r_sum = _rw_d(l, site, w_dir_sum)

            r2_tr_bank = _heldout_r2_1d(f_bos_tr, bank_tr, f_bos_tr, bank_tr)
            r2_va_bank = _heldout_r2_1d(f_bos_tr, bank_tr, f_bos_va, bank_va)
            if r2_va_bank < min_r2_va:
                continue

            kl_on: float | None = None
            kl_off: float | None = None
            if run_causal:
                ab_bos: dict[str, torch.Tensor] = {}
                for k_loc, i in zip(kept_local.tolist(), kept_idx):
                    _, bu, _, _, _, _ = u_list[i]
                    off_v = float(cand_tr[:, 1:, int(k_loc)].mean())
                    ab_bos[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                assert val_kl_on_off is not None
                kl_on, kl_off = val_kl_on_off(m_bos_va, ablate=ab_bos)
                if cfg.verify_subcircuit:
                    if kl_on < max(1e-4, 2.0 * kl_off):
                        continue
                elif kl_on <= max(1e-5, 1.25 * kl_off):
                    continue

            pol_r, tgt_r, _, mean_r = _batch_sharp_dvecs(
                W_U_dt, [w_r_sum], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )[0]
            kind_bos = "mlp-pos" if site == "mlp" else ("bgdn-pos" if ly.mixer == "bgdn" else "btga-pos")
            cname = _slug_name("bos", [], decode_token, used_names)
            med_ratio = float(np.median(bos_ratio[kept_idx]))
            gl = f"BOS-anchor({len(kept_units)} {site} units, ratio={med_ratio:.1f}x, r2_va={r2_va_bank:.2f})"
            s_expr = None
            if pol_r in ("boost", "suppress") and tgt_r:
                w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                if float(w_eff) > 0.05:
                    s_expr = _score_vote_expr(
                        cname, tgt_r, float(w_eff), polarity=pol_r,
                        use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                    )
                    combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

            w_dir_n = float(np.linalg.norm(w_dir_sum))
            entry = _CircuitEntry(
                name=cname, kind=kind_bos, expr=ex_bos,
                units=kept_units, layers=[l],
                relp_score=sum(u_list[i][0] for i in kept_idx),
                bank_dof=b_dof, expr_dof=e_dof_bos,
                ablate_kl=None if kl_on is None else round(kl_on, 5),
                control_kl=None if kl_off is None else round(kl_off, 5),
                metrics={
                    "basis": "pos->R" if pol_r != "none" else "pos->S",
                    "bos_anchor": True,
                    "bos_ratio_med": round(med_ratio, 2),
                    "n_units": len(kept_units),
                    "r2_tr": round(r2_tr_bank, 4),
                    "r2_va": round(r2_va_bank, 4),
                    "r_out": tgt_r[:4],
                },
                is_hole=False, gloss=gl, layer=l, sublayer=site,
                score_expr=s_expr,
                notes=f"[BOS-anchor] {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_bos, kind_bos, gl))
            stream_info[cname] = {
                "kind": "bool",
                "act_tr": f_bos_tr, "act_va": f_bos_va,
                "bool_tr": m_bos_tr, "bool_va": m_bos_va,
                "gloss": gl, "layer": l, "sublayer": site,
                "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
            }
            for i in kept_idx:
                _, bu, _, hi, ci, _ = u_list[i]
                lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                unit_to_stream[bu] = cname
                if site == "mlp":
                    claimed_mlp.add((l, ci))
                else:
                    claimed_ov.add((l, hi, ci))

    return added


def _lift_subspace_coop_banks(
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
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    stream_stats: Any | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
) -> list[_CircuitEntry]:
    """Cluster unclaimed `mlp`, `bgdn` OV, and `btga` OV units by:
    1. Single-layer activation-space `|C_act| >= 0.45` complete-linkage ball clustering (size `2..32`);
    2. Within-layer Stage-1 signed RelP-community clustering (cosine `>= 0.45` on signed edge vectors);
    3. Cross-layer RelP producer->consumer communities (`l -> l+1` or `l attn -> l mlp`, `side in (v, gate, up)`,
       `share >= 0.08`, size `2..16`) when `l_hi - l_lo >= 2`.

    Explains rank-1..3 (or rank-1..2 cross-layer) cluster SVD components via `stream_stats` lags `0..3`
    + S-lens + ranked upstream `seed_streams` (`r2_va >= 0.22`), with causal on/off KL and strict DOF checks."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    C = int(lst.out)
    max_set = min(24, max(16, cfg.max_set_tokens))
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, site: str, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, site, W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, site, W_c, W_E_dt)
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

    def _edge_signed_weight(edge: dict[str, Any]) -> float:
        sh = float(edge.get("share", 0.0))
        if sh <= 0.0:
            return 0.0
        if "sign" in edge and edge["sign"] is not None:
            sg = float(edge["sign"])
        elif "pos_frac" in edge and edge["pos_frac"] is not None:
            sg = 2.0 * float(edge["pos_frac"]) - 1.0
        else:
            sg = 1.0
        if abs(sg) < 1e-6:
            sg = 1.0
        return sh * sg

    can_cur_pos_sb = bool(lst.pos_embed or lst.arch != "btga")
    can_prev = can_cur_pos_sb
    n_lags = min(4, T) if can_prev else 1
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    has_tge1 = bool(lst.causal and T >= 2)
    x_tr_lags_tge1 = {k: arr[:, 1:] for k, arr in x_tr_lags.items()} if has_tge1 else x_tr_lags
    pos_maps_lags_tge1 = (
        {k: _build_token_index(arr) for k, arr in x_tr_lags_tge1.items()}
        if has_tge1
        else pos_maps_lags
    )
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    N_tr = int(x_tr.size)
    N_tr_tge1 = int(vs * (T - 1)) if has_tge1 else N_tr
    pos_cands_sb = _positional_desc_cands(x_tr.shape, can_cur_pos=can_cur_pos_sb, use_ape=bool(lst.pos_embed))
    added: list[_CircuitEntry] = []

    # Pre-peel any remaining BOS-dedicated units before SVD / clustering so +410 t=0 spikes never collapse rank
    if lst.causal and can_cur_pos_sb and T >= 2:
        bos_added = _lift_bos_anchor_banks(
            lst, base_run, x_tr, x_va,
            dev=dev, dt=dt, cfg=cfg, scores=scores,
            W_U_dt=W_U_dt, rs_lenses=rs_lenses,
            layer_range=(l_lo, l_hi),
            claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
            lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
            stream_info=stream_info, stream_exprs=stream_exprs,
            combine_rules=combine_rules, circuits=circuits, used_names=used_names,
            rho_out_tr=rho_out_tr,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            val_kl_on_off=val_kl_on_off, layer_act_cpu=_act_cpu, r_write_dvec=r_write_dvec,
        )
        added.extend(bos_added)

    # Pre-index signed RelP edge vectors per canonical unit name for fast within-layer lookups
    unit_edge_vecs: dict[str, dict[tuple[str, str, str], float]] = {}
    if ug_edges:
        for e in ug_edges:
            w_e = _edge_signed_weight(e)
            if abs(w_e) < 1e-6:
                continue
            src_u = str(e.get("source", "")).rstrip("+-")
            dst_u = str(e.get("target", "")).rstrip("+-")
            side_e = str(e.get("side", ""))
            if src_u.startswith("L"):
                d_s = unit_edge_vecs.setdefault(src_u, {})
                k_out = ("out", dst_u, side_e)
                d_s[k_out] = d_s.get(k_out, 0.0) + w_e
            if dst_u.startswith("L"):
                d_t = unit_edge_vecs.setdefault(dst_u, {})
                k_in = ("in", src_u, side_e)
                d_t[k_in] = d_t.get(k_in, 0.0) + w_e

    L_tot = lst.n_layers
    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        is_late_l = l >= (L_tot // 2)
        use_tge1 = bool(is_late_l and has_tge1 and T >= 3)
        t_sl = slice(1, None) if use_tge1 else slice(None)
        N_eff = N_tr_tge1 if use_tge1 else N_tr
        x_tr_lags_use = x_tr_lags_tge1 if use_tge1 else x_tr_lags
        pos_maps_use = pos_maps_lags_tge1 if use_tge1 else pos_maps_lags
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal = 0

        for site in ("mlp", "attn"):
            if site == "mlp" and (ly.mlp.shape[0] <= 0 or "mlp" not in base_run.layers[l]):
                continue
            if site == "attn" and ("ov" not in base_run.layers[l] or ly.mixer not in ("bgdn", "btga")):
                continue
            act_key = "mlp" if site == "mlp" else "ov"
            act_t = base_run.layers[l][act_key]
            if int(act_t.shape[1]) != T:
                continue

            u_meta: list[tuple[float, str, int, int, int, np.ndarray, np.ndarray]] = []
            if site == "mlp":
                sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or not ly.mlp[m, 2].any():
                        continue
                    r_v = (ly.mlp[m, 0] + ly.mlp[m, 1]).astype(np.float32)
                    w_v = ly.mlp[m, 2].astype(np.float32)
                    u_meta.append((float(sc_l[m]), f"L{l} MLP {m}", m, 0, m, r_v, w_v))
            else:
                H_l, D_l = ly.heads, ly.head_dim
                sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or not ly.ov[h, c, 2].any():
                            continue
                        r_v = ly.ov[h, c, 1].astype(np.float32)
                        w_v = ly.ov[h, c, 2].astype(np.float32)
                        u_meta.append((float(sc_l[h, c]), f"L{l} OV {h}.{c}", h * D_l + c, h, c, r_v, w_v))

            if len(u_meta) < 2:
                continue
            u_meta.sort(key=lambda z: -z[0])
            if not scan_all_band_units:
                u_meta = u_meta[:256]

            flat_ids_all = [z[2] for z in u_meta]
            # Compute `alive_cols` & `|C_act| = |A_norm.T @ A_norm|` in-place directly on device (zero CPU copy of unclustered units!)
            with torch.no_grad():
                fid_t = torch.as_tensor(flat_ids_all, device=act_t.device, dtype=torch.long)
                a_tr_t = act_t[:vs, t_sl, :].index_select(-1, fid_t).reshape(N_eff, len(u_meta)).to(device=dev, dtype=torch.float32)
                a_tr_t.sub_(a_tr_t.mean(dim=0, keepdim=True))
                col_norms_t = a_tr_t.norm(dim=0)
                alive_mask_t = col_norms_t > 1e-5
                alive_cols = torch.nonzero(alive_mask_t, as_tuple=False).squeeze(-1).cpu().numpy()
                if alive_cols.size < 2:
                    del fid_t, a_tr_t, col_norms_t, alive_mask_t
                    continue
                a_tr_t.div_(col_norms_t.clamp_min(1e-12).unsqueeze(0))
                if not bool(alive_mask_t.all().item()):
                    a_tr_t = a_tr_t[:, alive_mask_t]
                C_act_abs = torch.abs(a_tr_t.T @ a_tr_t).cpu().numpy()
                del fid_t, a_tr_t, col_norms_t, alive_mask_t
            u_meta = [u_meta[int(i)] for i in alive_cols.tolist()]

            # 1. Activation-space complete-linkage ball clustering: `|C_act| = |A_tr_norm.T @ A_tr_norm| >= 0.45`!
            act_clusters = _complete_linkage_ball_clusters(C_act_abs, thresh=0.45, min_size=2, max_size=32)
            clusters_tagged: list[tuple[list[int], str]] = [(cl, "act-ball") for cl in act_clusters]
            seen_cl_tuples: set[tuple[int, ...]] = {tuple(cl) for cl in act_clusters}

            # 2. Within-layer Stage-1 signed RelP-community clustering (cosine >= 0.45 on signed edge vectors)
            if unit_edge_vecs:
                feat_idx_map: dict[tuple[str, str, str], int] = {}
                nonempty_rows: list[tuple[int, dict[tuple[str, str, str], float]]] = []
                for ri, z in enumerate(u_meta):
                    ev = unit_edge_vecs.get(z[1])
                    if not ev:
                        continue
                    nonempty_rows.append((ri, ev))
                    for fk in ev:
                        if fk not in feat_idx_map:
                            feat_idx_map[fk] = len(feat_idx_map)
                if len(nonempty_rows) >= 2 and feat_idx_map:
                    E_sub = np.zeros((len(nonempty_rows), len(feat_idx_map)), dtype=np.float32)
                    for r_sub, (_, ev) in enumerate(nonempty_rows):
                        for fk, wv_e in ev.items():
                            E_sub[r_sub, feat_idx_map[fk]] = float(wv_e)
                    e_norms = np.linalg.norm(E_sub, axis=1)
                    valid_sub = np.flatnonzero(e_norms > 1e-6)
                    if valid_sub.size >= 2:
                        valid_idx = np.array([nonempty_rows[int(i)][0] for i in valid_sub.tolist()], dtype=np.int64)
                        E_norm = E_sub[valid_sub] / e_norms[valid_sub, None]
                        C_relp_abs = np.abs(E_norm @ E_norm.T)
                        relp_clusters_sub = _complete_linkage_ball_clusters(C_relp_abs, thresh=0.45, min_size=2, max_size=32)
                        for rcl_sub in relp_clusters_sub:
                            rcl = [int(valid_idx[i]) for i in rcl_sub]
                            rt = tuple(rcl)
                            if rt not in seen_cl_tuples:
                                seen_cl_tuples.add(rt)
                                clusters_tagged.append((rcl, "relp-community"))

            R_mat = np.stack([z[5] for z in u_meta], axis=0)
            W_mat = np.stack([z[6] for z in u_meta], axis=0)

            # 2b. Late-layer R-space output-convergent write-cosine clustering (`|cos(W_o @ R_l.T)| >= 0.35`, ONE BLAS matmul!)
            w_clusters_tagged: list[tuple[list[int], str]] = []
            W_rn_late: np.ndarray | None = None
            if is_late_l and (rs_lenses is not None or l == L_tot - 1):
                M_w = min(len(u_meta), 512)
                W_sub = W_mat[:M_w].astype(np.float32, copy=False)
                if rs_lenses is not None:
                    R_l = rs_lenses.r_conditioned(l, site, W_U_dt).astype(np.float32)
                    W_r_mat = W_sub @ R_l.T
                else:
                    W_r_mat = W_sub
                w_norms_r = np.linalg.norm(W_r_mat, axis=1, keepdims=True)
                W_rn_late = W_r_mat / np.maximum(w_norms_r, 1e-12)
                C_w_abs = np.abs(W_rn_late @ W_rn_late.T)
                w_clusters = _complete_linkage_ball_clusters(C_w_abs, thresh=0.35, min_size=2, max_size=16)
                for wcl in w_clusters:
                    wt = tuple(wcl)
                    if wt not in seen_cl_tuples:
                        seen_cl_tuples.add(wt)
                        w_clusters_tagged.append((wcl, "r-write-cos"))

            clusters_to_run = clusters_tagged[:24] + w_clusters_tagged[:16]
            if not clusters_to_run:
                continue

            # Copy ONLY the union of clustered unit columns to CPU!
            needed_cl_u = sorted({idx for cl, _ in clusters_to_run for idx in cl})
            cl_pos_map = {idx: pos for pos, idx in enumerate(needed_cl_u)}
            needed_flats = [u_meta[idx][2] for idx in needed_cl_u]
            with torch.no_grad():
                nf_t = torch.as_tensor(needed_flats, device=act_t.device, dtype=torch.long)
                act_cl_all = act_t.index_select(-1, nf_t).detach().float().cpu().numpy()
                del nf_t
            act_cl_tr = act_cl_all[:vs]
            act_cl_va = act_cl_all[vs:]
            A_cl_full_c = act_cl_tr.reshape(N_tr, len(needed_cl_u)).astype(np.float32)
            A_cl_full_c = A_cl_full_c - A_cl_full_c.mean(axis=0, keepdims=True)

            up_streams = _rank_upstream_streams(
                stream_info, l, site, x_tr.shape,
                w_read_mat=R_mat[needed_cl_u], a_tr_mat=A_cl_full_c,
                max_k=12, bank_route_w_fn=bank_route_w_fn,
                lift_ctx=lift_ctx, device=dev,
            )

            # Precompute cluster SVD components via `[k, k]` Gram `eigh` (zero `U_svd` allocation!) & batched S-lens
            comp_jobs: list[dict[str, Any]] = []
            comp_read_vecs: list[np.ndarray] = []
            for cl_id, (cl, cl_src) in enumerate(clusters_to_run):
                loc_cl = [cl_pos_map[idx] for idx in cl]
                A_cl_tr_sub_raw = act_cl_tr[:, t_sl, :][:, :, loc_cl].reshape(N_eff, len(cl)).astype(np.float64)
                cl_mu = A_cl_tr_sub_raw.mean(axis=0)
                A_cl_tr_sub_c = A_cl_tr_sub_raw - cl_mu[None, :]
                cl_std = np.maximum(np.std(A_cl_tr_sub_c, axis=0), 1e-8)
                A_cl_tr_sub = A_cl_tr_sub_c / cl_std[None, :]
                A_cl_tr_full = (
                    act_cl_tr[:, :, loc_cl].reshape(N_tr, len(cl)).astype(np.float64) - cl_mu[None, :]
                ) / cl_std[None, :]
                A_cl_va = (
                    act_cl_va[:, :, loc_cl].reshape(-1, len(cl)).astype(np.float64) - cl_mu[None, :]
                ) / cl_std[None, :]

                # For R-space write-aligned clusters, test the constructive write-aligned sum FIRST
                # (captures disjunctive output-convergent banks where units fire on different tokens/streams!)
                if cl_src == "r-write-cos" and W_rn_late is not None:
                    W_cl_rn = W_rn_late[cl].astype(np.float64)
                    G_w = W_cl_rn @ W_cl_rn.T
                    _, eig_w = np.linalg.eigh(G_w)
                    v_w = eig_w[:, -1]
                    z_w_tr = (A_cl_tr_full @ v_w).reshape(vs, T)
                    z_w_va = (A_cl_va @ v_w).reshape(x_va.shape[0], T)
                    z_w_sub = z_w_tr[:, t_sl]
                    b_sgn_w = 1.0 if float(z_w_sub.max()) >= float(abs(z_w_sub.min())) else -1.0
                    vr_w = v_w * b_sgn_w
                    w_rd_w = (vr_w.astype(np.float32) @ R_mat[cl]).astype(np.float32)
                    comp_read_vecs.append(w_rd_w)
                    comp_jobs.append({
                        "cl_id": cl_id, "cl": cl, "cl_src": cl_src, "r_i": 0, "vr": vr_w,
                        "a_tr": z_w_tr * b_sgn_w, "a_va": z_w_va * b_sgn_w, "w_rd": w_rd_w,
                    })

                G_cl = A_cl_tr_sub.T @ A_cl_tr_sub  # [k, k], k <= 32 (zero `U_svd` allocation!)
                evals_cl, evecs_cl = np.linalg.eigh(G_cl)
                ord_cl = np.argsort(evals_cl)[::-1]
                evals_cl = np.maximum(evals_cl[ord_cl], 0.0)
                s_svd = np.sqrt(evals_cl)
                Vt_svd = evecs_cl[:, ord_cl].T
                tot_s2 = float(np.sum(evals_cl))
                if tot_s2 < 1e-10:
                    continue
                r1_frac = float(evals_cl[0] / tot_s2)
                r_max = 1 if r1_frac >= 0.75 else min(3, len(s_svd))
                Z_tr_svd = A_cl_tr_full @ Vt_svd[:r_max].T
                Z_va = A_cl_va @ Vt_svd[:r_max].T
                for r_i in range(r_max):
                    if r_i > 0 and float(s_svd[r_i]) < 0.25 * float(s_svd[0]):
                        break
                    z_tr = Z_tr_svd[:, r_i].reshape(vs, T)
                    z_va = Z_va[:, r_i].reshape(x_va.shape[0], T)
                    z_sub = z_tr[:, t_sl]
                    b_sgn = 1.0 if float(z_sub.max()) >= float(abs(z_sub.min())) else -1.0
                    z_tr_p, z_va_p = z_tr * b_sgn, z_va * b_sgn
                    vr = Vt_svd[r_i] * b_sgn
                    w_rd_c = (vr.astype(np.float32) @ R_mat[cl]).astype(np.float32)
                    comp_read_vecs.append(w_rd_c)
                    comp_jobs.append({
                        "cl_id": cl_id, "cl": cl, "cl_src": cl_src, "r_i": r_i, "vr": vr,
                        "a_tr": z_tr_p, "a_va": z_va_p, "w_rd": w_rd_c,
                    })

            if not comp_jobs:
                continue

            sr_comp = _sr_batch(l, site, np.stack(comp_read_vecs, axis=0))
            comp_sl_peaks = _extract_slens_peaks_batch(sr_comp, max_tokens=max_set)
            del sr_comp

            pending_banks: list[dict[str, Any]] = []
            claimed_clusters: set[int] = set()
            site_claimed_uids: set[str] = set()
            for j_idx, job in enumerate(comp_jobs):
                if job["cl_id"] in claimed_clusters:
                    continue
                cl = job["cl"]
                kept_units = [u_meta[idx][1] for idx in cl]
                if any(bu in site_claimed_uids for bu in kept_units):
                    continue
                a_tr_p, a_va_p = job["a_tr"], job["a_va"]
                a_tr_sub = a_tr_p[:, t_sl]
                a_va_sub = a_va_p[:, t_sl]
                y_flat = a_tr_sub.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                cands_b: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                seen_bd: set[tuple[Any, ...]] = set()

                def _add_bank_toks(toks_raw: list[int], lk: int) -> None:
                    if not toks_raw or lk >= n_lags:
                        return
                    sub = _greedy_prune_tokens(
                        toks_raw, pos_maps_use[lk], y_c, y_ss,
                        max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                    )
                    if not sub:
                        return
                    dk = ("tok", lk, tuple(sub))
                    if dk in seen_bd:
                        return
                    m_tr = _fast_isin(x_tr_lags[lk], sub, isin_lut)
                    n_m = int(m_tr[:, t_sl].sum())
                    if n_m < 2 or n_m >= N_eff - 2:
                        return
                    seen_bd.add(dk)
                    cands_b.append((dk, m_tr.astype(np.float64), sub, []))

                # 0. NoPE / APE positional & BOS predicates (only when t=0 is included)
                if not use_tge1:
                    for p_desc, p_mask, _ in pos_cands_sb:
                        if p_desc not in seen_bd:
                            seen_bd.add(p_desc)
                            cands_b.append((p_desc, p_mask.astype(np.float64), [], []))

                # 1. S-lens peaks of SVD / write-aligned component read vector
                pk_pos, pk_neg = comp_sl_peaks[j_idx]
                _add_bank_toks(pk_pos, 0)
                _add_bank_toks(pk_neg, 0)

                # 2. `stream_stats` lags 0..3 aggregated across cluster units
                if stream_stats is not None:
                    for lk in range(n_lags):
                        agg_t: list[int] = []
                        for idx_u in cl[:8]:
                            fu = u_meta[idx_u][2]
                            for psgn in (1, -1):
                                for t in _stream_lag_toks(stream_stats, l, act_key, fu, psgn, lk, 6):
                                    if t not in agg_t:
                                        agg_t.append(t)
                        if agg_t:
                            _add_bank_toks(agg_t, lk)

                # 3. Empirical firing tokens on lags 0..2
                for lk in range(min(3, n_lags)):
                    emp_b = _top_firing_tokens(a_tr_sub, x_tr_lags_use[lk], max_tokens=max_set, pos_map=pos_maps_use[lk])
                    _add_bank_toks(emp_b, lk)

                # 4. Top-12 ranked upstream `seed_streams`
                for sn, si in up_streams:
                    dk = ("seed", 0, sn, si["kind"] == "bool")
                    if dk in seen_bd:
                        continue
                    sb = si["bool_tr"]
                    n_sb = int(sb[:, t_sl].sum())
                    if 2 <= n_sb < N_eff - 2:
                        seen_bd.add(dk)
                        cands_b.append((dk, sb.astype(np.float64), [], [sn]))

                if not cands_b:
                    continue

                F_b = np.stack([ci[1][:, t_sl].reshape(-1) for ci in cands_b], axis=0)
                r2_b = _batch_pos_r2(y_c, y_ss, F_b)

                # For R-space write-aligned clusters, also test greedy unions (`or`) of upstream `stream_info`
                if job["cl_src"] == "r-write-cos":
                    or_pool_w = [
                        (cands_b[ci_k][0], cands_b[ci_k][1][:, t_sl], cands_b[ci_k][2], cands_b[ci_k][3], float(r2_b[ci_k]))
                        for ci_k in range(len(cands_b))
                        if float(r2_b[ci_k]) >= 0.04 and cands_b[ci_k][0][0] in ("seed", "tok")
                    ]
                    or_unions_w = _greedy_multibranch_or_cands(
                        or_pool_w, y_c, y_ss, N_eff, max_branches=4, min_branch_r2=0.04, min_gain=0.05
                    )
                    if or_unions_w:
                        extra_w_rows: list[np.ndarray] = []
                        for u_desc, _, u_tids, u_deps, _ in or_unions_w:
                            if u_desc not in seen_bd:
                                seen_bd.add(u_desc)
                                f_tr_u = _eval_desc_split(u_desc, x_tr_lags, stream_info, "tr", isin_lut)
                                cands_b.append((u_desc, f_tr_u, u_tids, u_deps))
                                extra_w_rows.append(f_tr_u[:, t_sl].reshape(-1))
                        if extra_w_rows:
                            r2_ex_w = _batch_pos_r2(y_c, y_ss, np.stack(extra_w_rows, axis=0))
                            r2_b = np.concatenate([r2_b, r2_ex_w], axis=0)

                best_i = int(np.argmax(r2_b))
                r2_tr = float(r2_b[best_i])
                if r2_tr < 0.26:
                    continue

                desc_b, f_tr_b, trig_b, deps_b = cands_b[best_i]
                f_va_b = _eval_desc_split(desc_b, x_va_lags, stream_info, "va", isin_lut)
                m_tr = f_tr_b > 0.5
                m_va = f_va_b > 0.5
                m_tr_sub = m_tr[:, t_sl]
                m_va_sub = m_va[:, t_sl]
                if not (m_tr_sub.any() and (~m_tr_sub).any() and m_va_sub.any() and (~m_va_sub).any()):
                    continue
                r2_va = _heldout_r2_1d(f_tr_b[:, t_sl], a_tr_sub, f_va_b[:, t_sl], a_va_sub)
                if r2_va < 0.22:
                    continue

                # Prune passenger units that do not individually correlate with the lifted trigger (vectorized)
                uncl_pairs = [(k_pos, idx) for k_pos, idx in enumerate(cl) if u_meta[idx][1] not in site_claimed_uids]
                if len(uncl_pairs) < 2:
                    continue
                loc_ids_cl = [cl_pos_map[idx] for _, idx in uncl_pairs]
                U_tr_cl = np.ascontiguousarray(act_cl_tr[:, t_sl, :][:, :, loc_ids_cl].reshape(-1, len(uncl_pairs)).T, dtype=np.float32)
                U_va_cl = np.ascontiguousarray(act_cl_va[:, t_sl, :][:, :, loc_ids_cl].reshape(-1, len(uncl_pairs)).T, dtype=np.float32)
                if job["cl_src"] == "r-write-cos" and len(uncl_pairs) >= 4:
                    u_r2_tr_min = max(0.04, 0.50 / float(len(uncl_pairs)))
                    u_r2_va_min = max(0.03, 0.40 / float(len(uncl_pairs)))
                else:
                    u_r2_tr_min = 0.10
                    u_r2_va_min = 0.08
                keep_mask = _prune_participating_units(
                    U_tr_cl, U_va_cl, f_tr_b[:, t_sl], f_va_b[:, t_sl],
                    min_r2_tr=u_r2_tr_min, min_r2_va=u_r2_va_min,
                )
                kept_pairs = [uncl_pairs[i] for i in np.flatnonzero(keep_mask).tolist()]
                if len(kept_pairs) < 2:
                    continue
                kept_cl = [idx for _, idx in kept_pairs]
                kept_vr = [float(job["vr"][k_pos]) for k_pos, _ in kept_pairs]
                kept_units = [u_meta[idx][1] for idx in kept_cl]

                ex_b = _materialize_desc(desc_b, _in_set, _tlit)
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_b)
                if (cfg.strict_dof or job["cl_src"] == "relp-community") and e_dof >= b_dof:
                    continue

                kl_on, kl_off = None, None
                if run_causal and n_causal < 16:
                    ab_grp: dict[str, torch.Tensor] = {}
                    for idx in kept_cl:
                        bu = u_meta[idx][1]
                        tr_u = act_cl_tr[:, :, cl_pos_map[idx]]
                        off_v = float(tr_u[~m_tr].mean()) if (~m_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    kl_on, kl_off = val_kl_on_off(m_va, ablate=ab_grp)
                    n_causal += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.3 * kl_off):
                        continue

                for dep in deps_b:
                    _mat(dep)

                w_dir_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = (
                    float(a_tr_p[m_tr].mean() - a_tr_p[~m_tr].mean())
                    if (~m_tr).any()
                    else float(a_tr_p[m_tr].mean())
                )
                for weight_u, idx in zip(kept_vr, kept_cl):
                    w_dir_sum += W_mat[idx].astype(np.float64) * float(weight_u)
                w_r_sum = a_sc_tr * _rw_d(l, site, w_dir_sum)

                claimed_clusters.add(job["cl_id"])
                site_claimed_uids.update(kept_units)
                pending_banks.append({
                    "cl": kept_cl, "cl_src": job["cl_src"], "r_i": job["r_i"], "kept_units": kept_units, "ex_b": ex_b,
                    "b_dof": b_dof, "e_dof": e_dof, "r2_tr": r2_tr, "r2_va": r2_va,
                    "trig": trig_b, "f_tr": f_tr_b, "f_va": f_va_b, "m_tr": m_tr, "m_va": m_va,
                    "kl_on": kl_on, "kl_off": kl_off, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
                })

            if pending_banks:
                bk_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_banks], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_banks, bk_sharps):
                    cl = p_it["cl"]
                    trig = p_it["trig"]
                    cname = _slug_name("subbank", trig[:2], decode_token, used_names)
                    gl = f"subspace-bank({len(cl)} {site} units, {p_it['cl_src']}, svd#{p_it['r_i']}, {_gloss_tokens(trig[:3], decode_token)}, r2_va={p_it['r2_va']:.2f})"
                    s_expr = None
                    if pol_r in ("boost", "suppress") and tgt_r:
                        w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                        if float(w_eff) > 0.05:
                            s_expr = _score_vote_expr(
                                cname, tgt_r, float(w_eff), polarity=pol_r,
                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                            )
                            combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                    w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                    entry = _CircuitEntry(
                        name=cname, kind="subspace-bank", expr=p_it["ex_b"],
                        units=p_it["kept_units"], layers=[l],
                        relp_score=sum(u_meta[idx][0] for idx in cl),
                        bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics={
                            "basis": "S->R" if pol_r != "none" else "S->S",
                            "source": p_it["cl_src"],
                            "n_units": len(cl), "svd_rank": p_it["r_i"],
                            "r2_tr": round(p_it["r2_tr"], 4), "r2_va": round(p_it["r2_va"], 4),
                            "trig": trig, "r_out": tgt_r[:4],
                        },
                        is_hole=False, gloss=gl, layer=l, sublayer=site,
                        score_expr=s_expr,
                        notes=f"[subspace-first/{p_it['cl_src']}] {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, p_it["ex_b"], "subspace-bank", gl))
                    stream_info[cname] = {
                        "kind": "bool", "act_tr": p_it["f_tr"], "act_va": p_it["f_va"],
                        "bool_tr": p_it["m_tr"], "bool_va": p_it["m_va"], "gloss": gl, "layer": l, "sublayer": site,
                        "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                    }
                    for idx in cl:
                        bu = u_meta[idx][1]
                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                        unit_to_stream[bu] = cname
                        if site == "mlp":
                            claimed_mlp.add((l, u_meta[idx][4]))
                        else:
                            claimed_ov.add((l, u_meta[idx][3], u_meta[idx][4]))

        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

    # 3. Cross-layer RelP producer->consumer communities (`l -> l+1` or `l attn -> l mlp`)
    if ug_edges and (l_hi - l_lo) >= 1:
        run_causal_x = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_x = 0

        def _parse_unclaimed_unit(u_raw: str) -> tuple[int, str, int, int, int, str, float, np.ndarray, np.ndarray] | None:
            bu = str(u_raw).rstrip("+-")
            pts = bu.split()
            if len(pts) != 3 or not pts[0].startswith("L"):
                return None
            try:
                li = int(pts[0][1:])
            except ValueError:
                return None
            if li < l_lo or li >= l_hi or li < 0 or li >= len(lst.layers):
                return None
            ly_u = lst.layers[li]
            if pts[1] == "MLP":
                try:
                    mi = int(pts[2])
                except ValueError:
                    return None
                if mi < 0 or mi >= int(ly_u.mlp.shape[0]) or (li, mi) in claimed_mlp:
                    return None
                if not ly_u.mlp[mi, 2].any() or "mlp" not in base_run.layers[li]:
                    return None
                if int(base_run.layers[li]["mlp"].shape[1]) != T:
                    return None
                sc_u = float(scores["mlp"][li, mi]) if "mlp" in scores else 0.0
                r_v = (ly_u.mlp[mi, 0] + ly_u.mlp[mi, 1]).astype(np.float32)
                w_v = ly_u.mlp[mi, 2].astype(np.float32)
                return (li, "mlp", mi, 0, mi, bu, sc_u, r_v, w_v)
            if pts[1] == "OV" and "." in pts[2]:
                try:
                    hi, ci = (int(z) for z in pts[2].split(".", 1))
                except ValueError:
                    return None
                if ly_u.mixer not in ("bgdn", "btga") or hi < 0 or hi >= ly_u.heads or ci < 0 or ci >= ly_u.head_dim:
                    return None
                if (li, hi, ci) in claimed_ov or not ly_u.ov[hi, ci, 2].any() or "ov" not in base_run.layers[li]:
                    return None
                if int(base_run.layers[li]["ov"].shape[1]) != T:
                    return None
                sc_u = float(scores["ov"][li, hi, ci]) if "ov" in scores else 0.0
                r_v = ly_u.ov[hi, ci, 1].astype(np.float32)
                w_v = ly_u.ov[hi, ci, 2].astype(np.float32)
                return (li, "attn", hi * ly_u.head_dim + ci, hi, ci, bu, sc_u, r_v, w_v)
            return None

        parsed_cache: dict[str, tuple[int, str, int, int, int, str, float, np.ndarray, np.ndarray] | None] = {}

        def _get_parsed(u_raw: str) -> tuple[int, str, int, int, int, str, float, np.ndarray, np.ndarray] | None:
            bu = str(u_raw).rstrip("+-")
            if bu not in parsed_cache:
                parsed_cache[bu] = _parse_unclaimed_unit(bu)
            return parsed_cache[bu]

        carry_adj: dict[str, dict[str, float]] = {}
        node_share: dict[str, float] = {}
        for e in ug_edges:
            if str(e.get("side", "")) not in ("v", "gate", "up"):
                continue
            sh = float(e.get("share", 0.0))
            if sh < 0.08:
                continue
            p_src = _get_parsed(str(e.get("source", "")))
            p_dst = _get_parsed(str(e.get("target", "")))
            if p_src is None or p_dst is None or p_src[5] == p_dst[5]:
                continue
            src_l, src_site = p_src[0], p_src[1]
            dst_l, dst_site = p_dst[0], p_dst[1]
            dl = dst_l - src_l
            is_next_layer = dl == 1
            is_same_layer_attn_mlp = (dl == 0) and (src_site == "attn") and (dst_site == "mlp")
            if not (0 <= dl <= 1 and (is_next_layer or is_same_layer_attn_mlp)):
                continue
            s_bu, d_bu = p_src[5], p_dst[5]
            carry_adj.setdefault(s_bu, {})[d_bu] = max(carry_adj.get(s_bu, {}).get(d_bu, 0.0), sh)
            carry_adj.setdefault(d_bu, {})[s_bu] = max(carry_adj.get(d_bu, {}).get(s_bu, 0.0), sh)
            node_share[s_bu] = node_share.get(s_bu, 0.0) + sh
            node_share[d_bu] = node_share.get(d_bu, 0.0) + sh

        # Extract adjacent-layer carry communities of size 2..16 without swallowing trimmed nodes
        visited_x: set[str] = set()
        cross_comms: list[tuple[float, list[str]]] = []
        for seed_u in sorted(carry_adj, key=lambda u: (-node_share.get(u, 0.0), u)):
            if seed_u in visited_x:
                continue
            p_seed = _get_parsed(seed_u)
            if p_seed is None:
                visited_x.add(seed_u)
                continue
            min_l_c = max_l_c = p_seed[0]
            comp: list[str] = []
            queue = [seed_u]
            seen_comp: set[str] = {seed_u}
            while queue:
                cur_u = queue.pop(0)
                comp.append(cur_u)
                for nbr_u in sorted(carry_adj[cur_u], key=lambda u: (-carry_adj[cur_u][u], u)):
                    if nbr_u in visited_x or nbr_u in seen_comp:
                        continue
                    p_nbr = _get_parsed(nbr_u)
                    if p_nbr is None:
                        continue
                    nl_min = min(min_l_c, p_nbr[0])
                    nl_max = max(max_l_c, p_nbr[0])
                    if (nl_max - nl_min) > 1:
                        continue
                    min_l_c, max_l_c = nl_min, nl_max
                    seen_comp.add(nbr_u)
                    queue.append(nbr_u)
            if len(comp) < 2:
                visited_x.update(comp)
                continue
            if len(comp) > 16:
                # Keep top-16 connected core starting from the highest-share seed; leave trimmed nodes unvisited
                best_seed = max(comp, key=lambda u: (node_share.get(u, 0.0), u))
                core: list[str] = [best_seed]
                core_set = {best_seed}
                while len(core) < 16:
                    best_nbr = None
                    best_w = -1.0
                    for cu in core:
                        for nu, nw in carry_adj[cu].items():
                            if nu in seen_comp and nu not in core_set and nw > best_w:
                                best_w = nw
                                best_nbr = nu
                    if best_nbr is None:
                        break
                    core.append(best_nbr)
                    core_set.add(best_nbr)
                comp = core
            visited_x.update(comp)
            comp_score = sum(node_share.get(u, 0.0) for u in comp)
            cross_comms.append((comp_score, comp))

        cross_comms.sort(key=lambda z: -z[0])
        pending_cross: list[dict[str, Any]] = []
        cross_taken: set[str] = set()

        # Phase 1: precompute cross-layer SVD jobs and group earliest-stage read vectors by `(min_l, min_site)`
        comp_jobs_x: list[dict[str, Any]] = []
        slens_groups_x: dict[tuple[int, str], list[tuple[int, np.ndarray]]] = {}

        # Pre-gather ONLY requested unit columns across `cross_comms[:24]` (ONE batched D2H copy per `(layer, key)`)
        cross_needed: dict[tuple[int, str], list[int]] = {}
        cross_col_pos: dict[tuple[int, str, int], int] = {}
        for _, comp_bus in cross_comms[:24]:
            for bu in comp_bus:
                info_u = _get_parsed(bu)
                if info_u is None:
                    continue
                if info_u[1] == "mlp" and (info_u[0], info_u[4]) in claimed_mlp:
                    continue
                if info_u[1] == "attn" and (info_u[0], info_u[3], info_u[4]) in claimed_ov:
                    continue
                act_k = "mlp" if info_u[1] == "mlp" else "ov"
                k_u = (info_u[0], act_k, info_u[2])
                if k_u not in cross_col_pos:
                    cols_l = cross_needed.setdefault((info_u[0], act_k), [])
                    cross_col_pos[k_u] = len(cols_l)
                    cols_l.append(info_u[2])
        cross_col_bufs: dict[tuple[int, str], np.ndarray] = {}
        for (li_k, act_k), cols_l in cross_needed.items():
            t_src = base_run.layers[li_k][act_k]
            idx_t = torch.as_tensor(cols_l, dtype=torch.long, device=t_src.device)
            cross_col_bufs[(li_k, act_k)] = t_src.index_select(2, idx_t).detach().float().cpu().numpy()

        for comm_id, (_, comp_bus) in enumerate(cross_comms[:24]):
            alive_infos: list[tuple[int, str, int, int, int, str, float, np.ndarray, np.ndarray]] = []
            for bu in comp_bus:
                info_u = _get_parsed(bu)
                if info_u is None:
                    continue
                if info_u[1] == "mlp" and (info_u[0], info_u[4]) in claimed_mlp:
                    continue
                if info_u[1] == "attn" and (info_u[0], info_u[3], info_u[4]) in claimed_ov:
                    continue
                alive_infos.append(info_u)
            if len(alive_infos) < 2:
                continue
            alive_infos.sort(key=lambda z: (z[0], 0 if z[1] == "attn" else 1, z[2]))

            cols_tr: list[np.ndarray] = []
            cols_va: list[np.ndarray] = []
            raw_u_tr: list[np.ndarray] = []
            raw_u_va: list[np.ndarray] = []
            kept_infos: list[tuple[int, str, int, int, int, str, float, np.ndarray, np.ndarray]] = []
            for info_u in alive_infos:
                li_u, site_u, flat_u = info_u[0], info_u[1], info_u[2]
                act_k = "mlp" if site_u == "mlp" else "ov"
                act_u_col = cross_col_bufs[(li_u, act_k)][:, :, cross_col_pos[(li_u, act_k, flat_u)]]
                a_tr_u32 = act_u_col[:vs].reshape(-1)
                a_va_u32 = act_u_col[vs:].reshape(-1)
                a_tr_u = a_tr_u32.astype(np.float64)
                a_va_u = a_va_u32.astype(np.float64)
                mu_u = float(a_tr_u.mean())
                a_tr_uc = a_tr_u - mu_u
                std_u = float(np.std(a_tr_uc))
                if std_u <= 1e-6 or float(np.linalg.norm(a_tr_uc)) <= 1e-5:
                    continue
                cols_tr.append(a_tr_uc / std_u)
                cols_va.append((a_va_u - mu_u) / std_u)
                raw_u_tr.append(np.asarray(a_tr_u32, dtype=np.float32))
                raw_u_va.append(np.asarray(a_va_u32, dtype=np.float32))
                kept_infos.append(info_u)
            if len(kept_infos) < 2:
                continue

            A_tr_comm = np.stack(cols_tr, axis=1)
            A_va_comm = np.stack(cols_va, axis=1)
            U_tr_comm = np.stack(raw_u_tr, axis=0)
            U_va_comm = np.stack(raw_u_va, axis=0)
            G_comm = A_tr_comm.T @ A_tr_comm  # [k, k], k <= 16 (zero `U_svd` allocation!)
            evals_c, evecs_c = np.linalg.eigh(G_comm)
            ord_c = np.argsort(evals_c)[::-1]
            evals_c = np.maximum(evals_c[ord_c], 0.0)
            s_svd = np.sqrt(evals_c)
            Vt_svd = evecs_c[:, ord_c].T
            tot_s2 = float(np.sum(evals_c))
            if tot_s2 < 1e-10:
                continue
            r1_frac = float(evals_c[0] / tot_s2)
            r_max = 1 if r1_frac >= 0.75 else min(2, len(s_svd))
            Z_tr_c = A_tr_comm @ Vt_svd[:r_max].T
            Z_va_c = A_va_comm @ Vt_svd[:r_max].T

            min_l = min(z[0] for z in kept_infos)
            min_site = "attn" if any(z[0] == min_l and z[1] == "attn" for z in kept_infos) else "mlp"

            # Upstream streams strictly preceding `(min_l, min_site)` so shrdlu definitions stay acyclic
            early_r = np.stack([z[7] for z in kept_infos if z[0] == min_l and z[1] == min_site], axis=0)
            up_cross = _rank_upstream_streams(
                stream_info, min_l, min_site, x_tr.shape,
                w_read_mat=early_r, a_tr_mat=A_tr_comm.astype(np.float32),
                max_k=12, bank_route_w_fn=bank_route_w_fn,
                lift_ctx=lift_ctx, device=dev,
            )

            for r_i in range(r_max):
                if r_i > 0 and float(s_svd[r_i]) < 0.25 * float(s_svd[0]):
                    break
                z_tr = Z_tr_c[:, r_i].reshape(vs, T)
                z_va = Z_va_c[:, r_i].reshape(x_va.shape[0], T)
                b_sgn = 1.0 if float(z_tr.max()) >= float(abs(z_tr.min())) else -1.0
                z_tr_p, z_va_p = z_tr * b_sgn, z_va * b_sgn
                vr = Vt_svd[r_i] * b_sgn

                y_flat = z_tr_p.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                early_rd = np.zeros(d, dtype=np.float32)
                for wt_u, info_u in zip(vr.tolist(), kept_infos):
                    if info_u[0] == min_l and info_u[1] == min_site:
                        early_rd += float(wt_u) * info_u[7]

                j_idx = len(comp_jobs_x)
                comp_jobs_x.append({
                    "comm_id": comm_id,
                    "r_i": r_i,
                    "kept_infos": kept_infos,
                    "U_tr_comm": U_tr_comm,
                    "U_va_comm": U_va_comm,
                    "up_cross": up_cross,
                    "z_tr_p": z_tr_p,
                    "z_va_p": z_va_p,
                    "vr": vr,
                    "y_c": y_c,
                    "y_ss": y_ss,
                })
                if float(np.linalg.norm(early_rd)) > 1e-8:
                    slens_groups_x.setdefault((min_l, min_site), []).append((j_idx, early_rd))

        del cross_col_bufs, cross_col_pos, cross_needed

        # Phase 2: ONE batched `_sr_batch` + `_extract_slens_peaks_batch` per `(min_l, min_site)`
        comp_x_sl_peaks: list[tuple[list[int], list[int]]] = [([], []) for _ in comp_jobs_x]
        for (gl_l, gl_site), grp_items in slens_groups_x.items():
            W_grp = np.stack([rd for _, rd in grp_items], axis=0)
            sr_grp = _sr_batch(gl_l, gl_site, W_grp)
            pks_grp = _extract_slens_peaks_batch(sr_grp, max_tokens=max_set)
            del sr_grp
            for (j_i, _), pk_i in zip(grp_items, pks_grp):
                comp_x_sl_peaks[j_i] = pk_i

        # Phase 3: evaluate cross-layer SVD jobs in original `(comm_id, r_i)` order
        claimed_comm_ids: set[int] = set()
        for j_idx, job_x in enumerate(comp_jobs_x):
            comm_id = job_x["comm_id"]
            if comm_id in claimed_comm_ids:
                continue
            kept_infos = job_x["kept_infos"]
            if any(info_u[5] in cross_taken for info_u in kept_infos):
                continue
            r_i = job_x["r_i"]
            U_tr_comm = job_x["U_tr_comm"]
            U_va_comm = job_x["U_va_comm"]
            up_cross = job_x["up_cross"]
            z_tr_p = job_x["z_tr_p"]
            z_va_p = job_x["z_va_p"]
            vr = job_x["vr"]
            y_c = job_x["y_c"]
            y_ss = job_x["y_ss"]

            cands_x: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
            seen_xd: set[tuple[Any, ...]] = set()

            def _add_x_toks(toks_raw: list[int], lk: int) -> None:
                if not toks_raw or lk >= n_lags:
                    return
                sub = _greedy_prune_tokens(
                    toks_raw, pos_maps_lags[lk], y_c, y_ss,
                    max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                )
                if not sub:
                    return
                dk = ("tok", lk, tuple(sub))
                if dk in seen_xd:
                    return
                m_tr = _fast_isin(x_tr_lags[lk], sub, isin_lut)
                n_m = int(m_tr.sum())
                if n_m < 2 or n_m >= N_tr - 2:
                    return
                seen_xd.add(dk)
                cands_x.append((dk, m_tr.astype(np.float64), sub, []))

            # 1. Batched S-lens peaks of earliest-stage producer read vector(s)
            x_pks = comp_x_sl_peaks[j_idx]
            if x_pks[0] or x_pks[1]:
                _add_x_toks(x_pks[0], 0)
                _add_x_toks(x_pks[1], 0)

            # 2. `stream_stats` lags 0..3 aggregated across community units
            if stream_stats is not None:
                for lk in range(n_lags):
                    agg_t: list[int] = []
                    for info_u in kept_infos[:8]:
                        ak_u = "mlp" if info_u[1] == "mlp" else "ov"
                        for psgn in (1, -1):
                            for t in _stream_lag_toks(stream_stats, info_u[0], ak_u, info_u[2], psgn, lk, 6):
                                if t not in agg_t:
                                    agg_t.append(t)
                    if agg_t:
                        _add_x_toks(agg_t, lk)

            # 3. Empirical firing tokens on lags 0..2
            for lk in range(min(3, n_lags)):
                emp_x = _top_firing_tokens(z_tr_p, x_tr_lags[lk], max_tokens=max_set, pos_map=pos_maps_lags[lk])
                _add_x_toks(emp_x, lk)

            # 4. Upstream `seed_streams` strictly preceding `(min_l, min_site)`
            for sn, si in up_cross:
                dk = ("seed", 0, sn, si["kind"] == "bool")
                if dk in seen_xd:
                    continue
                sb = si["bool_tr"]
                if 2 <= int(sb.sum()) < N_tr - 2:
                    seen_xd.add(dk)
                    cands_x.append((dk, sb.astype(np.float64), [], [sn]))

            if not cands_x:
                continue

            F_x = np.stack([ci[1].reshape(-1) for ci in cands_x], axis=0)
            r2_x = _batch_pos_r2(y_c, y_ss, F_x)
            best_i = int(np.argmax(r2_x))
            r2_tr = float(r2_x[best_i])
            if r2_tr < 0.26:
                continue

            desc_x, f_tr_x, trig_x, deps_x = cands_x[best_i]
            f_va_x = _eval_desc_split(desc_x, x_va_lags, stream_info, "va", isin_lut)
            m_tr = f_tr_x > 0.5
            m_va = f_va_x > 0.5
            if not (m_tr.any() and (~m_tr).any() and m_va.any() and (~m_va).any()):
                continue
            r2_va = _heldout_r2_1d(f_tr_x, z_tr_p, f_va_x, z_va_p)
            if r2_va < 0.22:
                continue

            # Prune passenger units that do not individually correlate with the lifted trigger (vectorized)
            keep_mask_x = _prune_participating_units(U_tr_comm, U_va_comm, f_tr_x, f_va_x, min_r2_tr=0.10, min_r2_va=0.08)
            pruned_pairs = [(k_pos, kept_infos[k_pos]) for k_pos in np.flatnonzero(keep_mask_x).tolist()]
            if len(pruned_pairs) < 2:
                continue
            distinct_stages = {(info_u[0], info_u[1]) for _, info_u in pruned_pairs}
            if len(distinct_stages) < 2:
                continue

            pruned_infos = [info_u for _, info_u in pruned_pairs]
            pruned_vr = [float(vr[k_pos]) for k_pos, _ in pruned_pairs]
            kept_units = [z[5] for z in pruned_infos]
            comm_layers_p = sorted({z[0] for z in pruned_infos})
            max_l_p = max(z[0] for z in pruned_infos)
            max_site_p = "mlp" if any(z[0] == max_l_p and z[1] == "mlp" for z in pruned_infos) else "attn"

            ex_x = _materialize_desc(desc_x, _in_set, _tlit)
            b_dof = sum(_unit_dof_by_name(lst, bu) for bu in kept_units)
            e_dof = shrdlu.expr_dof(ex_x)
            if e_dof >= b_dof:
                continue

            kl_on, kl_off = None, None
            if run_causal_x and n_causal_x < 16:
                ab_grp: dict[str, torch.Tensor] = {}
                m_tr_flat = m_tr.reshape(-1)
                has_off_x = bool((~m_tr_flat).any())
                for k_pos, info_u in pruned_pairs:
                    tr_u = U_tr_comm[k_pos]
                    off_v = float(tr_u[~m_tr_flat].mean()) if has_off_x else float(tr_u.mean())
                    ab_grp[info_u[5]] = torch.full((1, T), off_v, device=dev, dtype=dt)
                assert val_kl_on_off is not None
                kl_on, kl_off = val_kl_on_off(m_va, ablate=ab_grp)
                n_causal_x += 1
                if cfg.verify_subcircuit:
                    if kl_on < max(1e-4, 2.0 * kl_off):
                        continue
                elif kl_on <= max(1e-5, 1.3 * kl_off):
                    continue

            for dep in deps_x:
                _mat(dep)

            w_r_sum = np.zeros(d, dtype=np.float64)
            w_dir_sum = np.zeros(d, dtype=np.float64)
            w_by_stage: dict[tuple[int, str], np.ndarray] = {}
            a_sc_tr = (
                float(z_tr_p[m_tr].mean() - z_tr_p[~m_tr].mean())
                if (~m_tr).any()
                else float(z_tr_p[m_tr].mean())
            )
            for wt_u, info_u in zip(pruned_vr, pruned_infos):
                wv = info_u[8].astype(np.float64) * float(wt_u)
                if info_u[0] == max_l_p and info_u[1] == max_site_p:
                    w_dir_sum += wv
                st_k = (info_u[0], info_u[1])
                if st_k in w_by_stage:
                    w_by_stage[st_k] += wv
                else:
                    w_by_stage[st_k] = wv.copy()
            for (li_st, si_st), w_st in w_by_stage.items():
                w_r_sum += a_sc_tr * _rw_d(li_st, si_st, w_st)

            cross_taken.update(kept_units)
            claimed_comm_ids.add(comm_id)
            pending_cross.append({
                "infos": pruned_infos, "kept_units": kept_units, "layers": comm_layers_p,
                "max_l": max_l_p, "max_site": max_site_p, "r_i": r_i,
                "ex_b": ex_x, "b_dof": b_dof, "e_dof": e_dof,
                "r2_tr": r2_tr, "r2_va": r2_va, "trig": trig_x,
                "f_tr": f_tr_x, "f_va": f_va_x, "m_tr": m_tr, "m_va": m_va,
                "kl_on": kl_on, "kl_off": kl_off, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
            })

        if pending_cross:
            xc_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_cross], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_cross, xc_sharps):
                trig = p_it["trig"]
                comm_layers = p_it["layers"]
                cname = _slug_name("relpbank", trig[:2], decode_token, used_names)
                ly_tag = "-".join(f"L{li}" for li in comm_layers)
                gl = f"cross-layer relp-community({len(p_it['kept_units'])} units {ly_tag}, svd#{p_it['r_i']}, {_gloss_tokens(trig[:3], decode_token)}, r2_va={p_it['r2_va']:.2f})"
                s_expr = None
                if pol_r in ("boost", "suppress") and tgt_r:
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) > 0.05:
                        s_expr = _score_vote_expr(
                            cname, tgt_r, float(w_eff), polarity=pol_r,
                            use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                        )
                        combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                entry = _CircuitEntry(
                    name=cname, kind="subspace-bank", expr=p_it["ex_b"],
                    units=p_it["kept_units"], layers=comm_layers,
                    relp_score=sum(z[6] for z in p_it["infos"]),
                    bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                    ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                    control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                    metrics={
                        "basis": "S->R" if pol_r != "none" else "S->S",
                        "source": "relp-community",
                        "cross_layer": True,
                        "n_units": len(p_it["kept_units"]), "svd_rank": p_it["r_i"],
                        "r2_tr": round(p_it["r2_tr"], 4), "r2_va": round(p_it["r2_va"], 4),
                        "trig": trig, "r_out": tgt_r[:4],
                    },
                    is_hole=False, gloss=gl, layer=p_it["max_l"], sublayer=p_it["max_site"],
                    score_expr=s_expr,
                    notes=f"[relp-community/cross-layer] {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, p_it["ex_b"], "subspace-bank", gl))
                stream_info[cname] = {
                    "kind": "bool", "act_tr": p_it["f_tr"], "act_va": p_it["f_va"],
                    "bool_tr": p_it["m_tr"], "bool_va": p_it["m_va"],
                    "gloss": gl, "layer": p_it["max_l"], "sublayer": p_it["max_site"],
                    "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                for info_u in p_it["infos"]:
                    bu = info_u[5]
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    if info_u[1] == "mlp":
                        claimed_mlp.add((info_u[0], info_u[4]))
                    else:
                        claimed_ov.add((info_u[0], info_u[3], info_u[4]))

    return added
