"""bGDN convolution and multi-slot KV circuit lifters and recurrence simulators."""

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
    _conv_lag_unit,
    _desc_dof,
    _eval_desc_split,
    _excess_kurtosis,
    _extract_slens_peaks_batch,
    _fast_isin,
    _find_best_gated_cont_upgrade,
    _gloss_tokens,
    _greedy_prune_tokens,
    _greedy_union_ngram_cands,
    _heldout_r2_1d,
    _heldout_r2_multi,
    _lag_arr,
    _make_isin_lut,
    _materialize_desc,
    _ov_unit_dof,
    _per_unit_upstream_candidates,
    _rank_upstream_streams,
    _slug_name,
    _spectral_s_read_tokens_batch,
    _stream_lag_toks,
    _stream_ngram_cands,
    _top_firing_tokens,
    _try_amplitude_tiered_case,
    _unit_dof_by_name,
    _unit_write_vec_by_name,
    _unsigned_r2_1d,
    recruit_units_for_features,
)


def _sim_reset_count(rst_m: np.ndarray) -> np.ndarray:
    """Exact vectorized simulation of v4 `(since rst)` -> `[B, T]` float64."""
    T_s = rst_m.shape[1]
    t_idx = np.arange(T_s, dtype=np.int64)[None, :]
    last_r = np.maximum.accumulate(np.where(rst_m, t_idx, -1), axis=1)
    return (t_idx - last_r).astype(np.float64)


def _sim_prefix_parity(trig_m: np.ndarray) -> np.ndarray:
    """Exact simulation of v4 `(prefix-parity trig)` -> `[B, T]` float64 in `{0.0, 1.0}`."""
    return (np.cumsum(trig_m.astype(np.int64), axis=1) & 1).astype(np.float64)


def _sim_latch_val(w_m: np.ndarray, v_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized simulation of v4 `(latch w val 'none)` -> `(values [B, T], has_written [B, T])`."""
    B_s, T_s = w_m.shape
    t_idx = np.arange(T_s, dtype=np.int64)[None, :]
    last_w = np.maximum.accumulate(np.where(w_m, t_idx, -1), axis=1)
    seen = last_w >= 0
    b_idx = np.arange(B_s, dtype=np.int64)[:, None]
    vals = v_arr[b_idx, np.maximum(last_w, 0)]
    return np.where(seen, vals, 0.0).astype(np.float64, copy=False), seen


def _sim_accum_decay(alpha_c: float, v_arr: np.ndarray) -> np.ndarray:
    """Exact simulation of v4 `(scan~ alpha_c val)` -> `[B, T]` float64."""
    B_s, T_s = v_arr.shape
    out = np.zeros((B_s, T_s), dtype=np.float64)
    cur = np.zeros(B_s, dtype=np.float64)
    for t in range(T_s):
        cur = alpha_c * cur + v_arr[:, t]
        out[:, t] = cur
    return out


def _sim_kv_match(k_arr: np.ndarray, q_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute `(valid [B, T, T], found [B, T], s_star [B, T])` for key/query pairs."""
    T_s = k_arr.shape[1]
    tril = np.tril(np.ones((T_s, T_s), dtype=bool))
    valid = (
        tril[None]
        & (q_arr[:, :, None] == k_arr[:, None, :])
        & (q_arr[:, :, None] >= 0)
        & (k_arr[:, None, :] >= 0)
    )
    found = valid.any(axis=-1)
    s_idx = np.arange(T_s, dtype=np.int64)[None, None, :]
    s_star = np.where(valid, s_idx, -1).max(axis=-1)
    return valid, found, s_star


def _sim_kv_get(
    k_arr: np.ndarray,
    v_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    decay: float | np.ndarray = 1.0,
    mode: str = "overwrite",
    precomputed_match: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of v4 `(dict-lookup k v q 'none)` / `(ref (scan-dict[~] dec k v ['add|'flip]) q)`.

    Accurately matches `shrdlu.py` for `decay < 1.0` (scalar or `[B, T]` array), `mode == "overwrite"`,
    `mode == "add"`, and `mode == "flip"` (`2 * v_t - prev`).
    """
    B_s, T_s = k_arr.shape
    valid, found, s_star = precomputed_match if precomputed_match is not None else _sim_kv_match(k_arr, q_arr)
    v_f = np.asarray(v_arr, dtype=np.float64)
    is_arr_dec = isinstance(decay, np.ndarray)
    is_unit_dec = (not is_arr_dec) and (abs(float(decay) - 1.0) < 1e-12)

    if mode == "overwrite":
        s_safe = np.maximum(s_star, 0)
        b_idx = np.arange(B_s, dtype=np.int64)[:, None]
        vals = v_f[b_idx, s_safe]
        if not is_unit_dec:
            t_idx = np.arange(T_s, dtype=np.int64)[None, :]
            if not is_arr_dec:
                d_s = float(decay)
                if d_s == 0.0:
                    vals = np.where(s_safe == t_idx, vals, 0.0)
                else:
                    vals = vals * (d_s ** np.maximum(0, t_idx - s_safe))
            else:
                d_arr = np.asarray(decay, dtype=np.float64)
                has_zero = bool((d_arr <= 0.0).any())
                log_c = np.cumsum(np.log(np.maximum(d_arr, 1e-30)), axis=1)
                dec_f = np.exp(log_c - log_c[b_idx, s_safe])
                if has_zero:
                    last_z = np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
                    dec_f = np.where(last_z > s_safe, 0.0, dec_f)
                vals = vals * dec_f
        return np.where(found, vals, 0.0), found

    # Compute `[B_or_1, T, T]` causal decay matrix `W[b, t, s] = prod_{u=s+1}^t decay[b, u]`
    t_col = np.arange(T_s, dtype=np.int64)[:, None]
    s_row = np.arange(T_s, dtype=np.int64)[None, :]
    if is_unit_dec:
        W_dec: np.ndarray | float = 1.0
    elif not is_arr_dec:
        d_s = float(decay)
        if d_s == 0.0:
            W_dec = (t_col == s_row).astype(np.float64)[None]
        else:
            W_dec = np.where(s_row <= t_col, d_s ** np.maximum(0, t_col - s_row), 0.0)[None]
    else:
        d_arr = np.asarray(decay, dtype=np.float64)
        log_c = np.cumsum(np.log(np.maximum(d_arr, 1e-30)), axis=1)
        W_dec = np.where((s_row <= t_col)[None], np.exp(np.clip(log_c[:, :, None] - log_c[:, None, :], -700.0, 700.0)), 0.0)
        if bool((d_arr <= 0.0).any()):
            t_idx = np.arange(T_s, dtype=np.int64)[None, :]
            last_z = np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
            W_dec = np.where(last_z[:, :, None] > s_row[None], 0.0, W_dec)

    if mode == "add":
        weights = valid.astype(np.float64) * W_dec
        vals = np.einsum("bts,bs->bt", weights, v_f)
        return np.where(found, vals, 0.0), found

    if mode == "flip":
        cum_m = np.cumsum(valid, axis=-1)
        m_after = cum_m[:, :, -1:] - cum_m
        sgn = np.where((m_after & 1) == 0, 2.0, -2.0)
        weights = np.where(valid, sgn, 0.0) * W_dec
        vals = np.einsum("bts,bs->bt", weights, v_f)
        return np.where(found, vals, 0.0), found

    raise ValueError(f"unknown scan-dict mode: {mode!r}")


def _lift_bgdn_conv_circuits(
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
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    s_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """bGDN per-channel multi-tap conv window (lags 0..3), 3-gram/4-gram `ngram?`, tiered `case`,
    bipolar `cond`, and shifted-composition lifter (v4)."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 2:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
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

    def _sw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if s_write_dvec is not None:
            return s_write_dvec(li, site, v_d)
        return v_d.astype(np.float64)

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    n_lags = min(4, T)
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "bgdn" or ly.v_conv is None or ly.v_conv.shape[-1] < 2:
            continue
        H, D = ly.heads, ly.head_dim
        K = int(ly.v_conv.shape[-1])
        ov_all_l = _act_cpu(l, "ov")
        if ov_all_l.shape[1] != T:
            continue
        alpha_all_l = _act_cpu(l, "alpha") if "alpha" in base_run.layers[l] else None

        cand_hcs: list[tuple[float, int, int, int, int, int, np.ndarray]] = []
        ov_sc_l = scores["ov"][l]
        for h in range(H):
            for c in range(D):
                if (l, h, c) in claimed_ov or not ly.ov[h, c, 2].any():
                    continue
                w_lag = ly.v_conv[h, c].astype(np.float64)[::-1]
                w_abs = np.abs(w_lag)
                w_tot = float(w_abs.sum())
                if w_tot < 1e-8:
                    continue
                tau_1 = int(np.argmax(w_abs))
                tau_nz = 1 + int(np.argmax(w_abs[1:])) if (len(w_abs) > 1 and T >= 2) else 0
                if tau_nz >= T:
                    tau_nz = 0
                tap_sgn_nz = 1 if float(w_lag[tau_nz if tau_nz > 0 else 0]) >= 0.0 else -1
                cand_hcs.append((float(ov_sc_l[h, c]), h, c, tau_1, tau_nz, tap_sgn_nz, w_lag))

        if not cand_hcs:
            continue
        cand_hcs.sort(key=lambda z: -z[0])
        if not scan_all_band_units:
            cand_hcs = cand_hcs[: max(cfg.top_k_ov_units, 128)]

        n_c = len(cand_hcs)
        W_v_mat = np.stack([ly.ov[h, c, 1] for _, h, c, *_ in cand_hcs], axis=0)
        W_g_mat = np.stack([ly.ov[h, c, 0] for _, h, c, *_ in cand_hcs], axis=0)

        v_peaks: list[tuple[list[int], list[int]]] = []
        g_peaks: list[tuple[list[int], list[int]]] = []
        v_specs: list[tuple[list[int], list[int]]] = []
        g_specs: list[tuple[list[int], list[int]]] = []
        for s0 in range(0, n_c, 256):
            e0 = min(n_c, s0 + 256)
            sr_v = _sr_batch(l, W_v_mat[s0:e0])
            v_peaks.extend(_extract_slens_peaks_batch(sr_v, max_tokens=max_set))
            v_specs.extend(_spectral_s_read_tokens_batch(sr_v, max_tokens=max_set) if V >= 64 else [([], []) for _ in range(e0 - s0)])
            del sr_v
            sr_g = _sr_batch(l, W_g_mat[s0:e0])
            g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=max_set))
            g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=max_set) if V >= 64 else [([], []) for _ in range(e0 - s0)])
            del sr_g

        ov_tr_l = ov_all_l[:vs]
        ov_va_l = ov_all_l[vs:]
        sel_u_idx = [h * D + c for _, h, c, *_ in cand_hcs]
        up_per_unit = _per_unit_upstream_candidates(
            stream_info, l, "attn", x_tr.shape,
            W_v_mat, ov_tr_l[:, :, sel_u_idx].reshape(-1, n_c),
            top_k_per_unit=6, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
            lift_ctx=lift_ctx,
        )

        kurt_l = _excess_kurtosis(ov_tr_l.reshape(-1, H * D))
        raw_winners: list[dict[str, Any]] = []
        raw_bipolar_ov: list[dict[str, Any]] = []

        for idx_u, (sc_u, h, c, tau_1, tau_nz, tap_sgn_nz, w_lag) in enumerate(cand_hcs):
            u = h * D + c
            a_tr_raw = ov_tr_l[:, :, u].astype(np.float64)
            a_va_raw = ov_va_l[:, :, u].astype(np.float64)
            if float(a_tr_raw.std()) < 1e-5:
                continue
            a_med = float(np.median(alpha_all_l[:vs, :, h])) if alpha_all_l is not None else 0.0
            p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
            pole_signs = [1] if p_max >= n_max else [-1]
            if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                pole_signs.append(-pole_signs[0])

            w_abs = np.abs(w_lag)
            w_tot = float(w_abs.sum()) + 1e-12
            do_emp = (stream_stats is None) or (idx_u < 64) or (float(kurt_l[u]) >= 8.0)
            b_dof_u = _ov_unit_dof(ly, h, c)
            pole_wins: dict[int, dict[str, Any]] = {}

            for sgn in pole_signs:
                a_tr_p = a_tr_raw * sgn
                a_va_p = a_va_raw * sgn
                y_flat = a_tr_p.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                eff_v_pos = (sgn * tap_sgn_nz) > 0
                v_pk = v_peaks[idx_u][0] if eff_v_pos else v_peaks[idx_u][1]
                v_sp = v_specs[idx_u][0] if eff_v_pos else v_specs[idx_u][1]
                g_pk = g_peaks[idx_u][0]
                g_sp = g_specs[idx_u][0]

                def _tok_sets_for_lag(lag_k: int, extra_slens: list[list[int]]) -> list[list[int]]:
                    sets_out: list[list[int]] = []
                    seen_ts: set[tuple[int, ...]] = set()
                    pmap = pos_maps_lags.get(lag_k)
                    if pmap is None:
                        return sets_out

                    def _add(ts: list[int]) -> None:
                        if not ts:
                            return
                        sub = _greedy_prune_tokens(
                            ts, pmap, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                        )
                        if not sub:
                            return
                        tk = tuple(sub)
                        if tk not in seen_ts:
                            seen_ts.add(tk)
                            sets_out.append(sub)

                    _add(_stream_lag_toks(stream_stats, l, "ov", u, sgn, lag_k, max_set))
                    for es in extra_slens:
                        _add(es)
                    if do_emp and lag_k in x_tr_lags:
                        emp_t = (
                            lift_ctx.top_firing_tokens(l, "ov", u, sgn, lag_k, a_tr_p, x_tr_lags[lag_k], max_tokens=max_set)
                            if lift_ctx is not None
                            else _top_firing_tokens(a_tr_p, x_tr_lags[lag_k], max_tokens=max_set, pos_map=pmap)
                        )
                        _add(emp_t)
                    return sets_out

                # Check ALL 4 lags `0..n_lags-1` (stream_stats + S-lens + empirical)!
                sets_by_lag: dict[int, list[list[int]]] = {}
                sets_by_lag[0] = _tok_sets_for_lag(0, [g_sp, g_pk, v_sp, v_pk])
                for lk in range(1, n_lags):
                    sets_by_lag[lk] = _tok_sets_for_lag(lk, [v_sp, v_pk] if lk == tau_nz else [v_pk])

                cands_desc: list[tuple[tuple[Any, ...], np.ndarray, str, list[int], list[str], float]] = []

                zero_masks: list[tuple[list[int], np.ndarray, float]] = []
                for ts0 in sets_by_lag[0][:4]:
                    m0_tr = _fast_isin(x_tr_lags[0], ts0, isin_lut)
                    n_m0 = int(m0_tr.sum())
                    if n_m0 <= 0 or n_m0 >= N_tr:
                        continue
                    r2_0 = _bin_pos_r2(n_m0, float(y_c[m0_tr.reshape(-1)].sum()), N_tr, y_ss)
                    zero_masks.append((ts0, m0_tr, r2_0))
                    cands_desc.append((("tok", 0, tuple(ts0)), m0_tr.astype(np.float64), "ov-pred", ts0, [], 0.0))
                r2_lag0_best = max((zm[2] for zm in zero_masks), default=0.0)

                lag_masks: dict[int, list[tuple[list[int], np.ndarray, float]]] = {}
                for lk in range(1, n_lags):
                    lm_k: list[tuple[list[int], np.ndarray, float]] = []
                    for ts in sets_by_lag[lk][:3]:
                        m_tr = _fast_isin(x_tr_lags[lk], ts, isin_lut)
                        n_m_tr = int(m_tr.sum())
                        if n_m_tr <= 0 or n_m_tr >= N_tr:
                            continue
                        r2_t = _bin_pos_r2(n_m_tr, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                        lm_k.append((ts, m_tr, r2_t))
                        cands_desc.append((("tok", lk, tuple(ts)), m_tr.astype(np.float64), "shift-pred", ts, [], r2_lag0_best + 0.03))
                    lag_masks[lk] = lm_k

                # Pairwise gated bigrams across ALL non-zero lags `1..n_lags-1` with lag 0
                for lk in range(1, n_lags):
                    for ts_t, mt_tr, r2_t in lag_masks[lk][:2]:
                        for ts_0, m0_tr, r2_0 in zero_masks[:2]:
                            mc_tr = mt_tr & m0_tr
                            if int(mc_tr.sum()) < 2:
                                continue
                            if lk == 1 and len(ts_t) == 1 and len(ts_0) == 1:
                                desc_c: tuple[Any, ...] = ("ngram", (ts_t[0], ts_0[0]))
                            else:
                                desc_c = ("and", ("tok", lk, tuple(ts_t)), ("tok", 0, tuple(ts_0)))
                            cands_desc.append((desc_c, mc_tr.astype(np.float64), "gated-bigram", ts_t[:2] + ts_0[:2], [], max(r2_t, r2_0) + 0.06))

                # 3-gram & 4-gram `(ngram? (vec t0 t1 t2 [t3]) in)` across K >= 3 / K == 4 taps!
                if K >= 3 and T >= 3 and zero_masks:
                    sets_1 = sets_by_lag.get(1, [])
                    sets_2 = sets_by_lag.get(2, [])
                    if sets_1 and sets_2:
                        m0_top = x_tr_lags[0] == zero_masks[0][0][0]
                        m1_top = x_tr_lags[1] == sets_1[0][0]
                        m2_top = x_tr_lags[2] == sets_2[0][0]
                        m12 = m1_top & m2_top
                        m012 = m0_top & m12
                        r2_12 = _bin_pos_r2(int(m12.sum()), float(y_c[m12.reshape(-1)].sum()), N_tr, y_ss)
                        if int(m012.sum()) >= 2:
                            pat3 = (int(sets_2[0][0]), int(sets_1[0][0]), int(zero_masks[0][0][0]))
                            cands_desc.append((("ngram", pat3), m012.astype(np.float64), "ngram-3", list(pat3), [], max(r2_12, zero_masks[0][2]) + 0.06))
                            if K >= 4 and T >= 4 and n_lags >= 4:
                                sets_3 = sets_by_lag.get(3, [])
                                if sets_3:
                                    m3_top = x_tr_lags[3] == sets_3[0][0]
                                    m0123 = m012 & m3_top
                                    r2_012 = _bin_pos_r2(int(m012.sum()), float(y_c[m012.reshape(-1)].sum()), N_tr, y_ss)
                                    if int(m0123.sum()) >= 2:
                                        pat4 = (int(sets_3[0][0]), *pat3)
                                        cands_desc.append((("ngram", pat4), m0123.astype(np.float64), "ngram-4", list(pat4[:3]), [], r2_012 + 0.05))
                        if w_abs[1] >= 0.15 * w_tot and w_abs[2] >= 0.15 * w_tot:
                            m1_tr = _fast_isin(x_tr_lags[1], sets_1[0], isin_lut)
                            m2_tr = _fast_isin(x_tr_lags[2], sets_2[0], isin_lut)
                            r2_1 = _bin_pos_r2(int(m1_tr.sum()), float(y_c[m1_tr.reshape(-1)].sum()), N_tr, y_ss)
                            r2_2 = _bin_pos_r2(int(m2_tr.sum()), float(y_c[m2_tr.reshape(-1)].sum()), N_tr, y_ss)
                            if int((m1_tr & m2_tr).sum()) >= 2:
                                desc_a = ("and", ("tok", 2, tuple(sets_2[0])), ("tok", 1, tuple(sets_1[0])))
                                cands_desc.append((desc_a, (m1_tr & m2_tr).astype(np.float64), "multilag-and", sets_2[0][:2] + sets_1[0][:2], [], max(r2_1, r2_2) + 0.06))
                            if (m1_tr | m2_tr).any():
                                desc_o = ("or", ("tok", 1, tuple(sets_1[0])), ("tok", 2, tuple(sets_2[0])))
                                cands_desc.append((desc_o, (m1_tr | m2_tr).astype(np.float64), "multilag-or", sets_1[0][:2] + sets_2[0][:2], [], r2_lag0_best + 0.03))

                if w_abs[0] >= 0.15 * w_tot and len(w_abs) > 1 and w_abs[1] >= 0.15 * w_tot and zero_masks and lag_masks.get(1):
                    ts_1, m1_tr, _ = lag_masks[1][0]
                    ts_0, m0_tr, _ = zero_masks[0]
                    desc_w = ("or", ("tok", 0, tuple(ts_0)), ("tok", 1, tuple(ts_1)))
                    cands_desc.append((desc_w, (m0_tr | m1_tr).astype(np.float64), "window-or", ts_0[:2] + ts_1[:2], [], r2_lag0_best + 0.03))

                # Mined n-gram & skip-bigram triggers + greedy union of up to 4 co-firing n-grams
                ng_cands_ov = _stream_ngram_cands(stream_stats, l, "ov", u, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
                for desc_ng, m_ng, tids_ng in ng_cands_ov:
                    cands_desc.append((desc_ng, m_ng.astype(np.float64), "stream-ngram", tids_ng[:3], [], 0.0))
                for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_ov, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                    cands_desc.append((u_desc, u_mask.astype(np.float64), "stream-ngram-or", u_tids[:3], [], u_req))

                # Per-unit personally aligned cross-layer upstream streams (lag 0 & lag `tau_nz`, plus lag-0 gated)
                for sn, sinfo, sc_up in up_per_unit[idx_u]:
                    if sc_up < 0.12:
                        continue
                    sb0_tr = sinfo["bool_tr"].astype(np.float64)
                    if sb0_tr.sum() >= 2:
                        d0_s = ("seed", 0, sn, sinfo["kind"] == "bool")
                        r2_s0 = float(_batch_pos_r2(y_c, y_ss, sb0_tr.reshape(1, -1))[0])
                        cands_desc.append((d0_s, sb0_tr, "up-rep", [], [sn], 0.0))
                        if zero_masks:
                            ts_0, m0_tr, r2_0 = zero_masks[0]
                            mc0 = (sb0_tr > 0.5) & m0_tr
                            if int(mc0.sum()) >= 2:
                                cands_desc.append((("and", d0_s, ("tok", 0, tuple(ts_0))), mc0.astype(np.float64), "up-rep-gated", ts_0[:2], [sn], max(r2_s0, r2_0) + 0.06))
                    if tau_nz > 0:
                        sb_tr = _shift_array(sinfo["bool_tr"].astype(np.float64), tau_nz)
                        if sb_tr.sum() >= 2:
                            sh_desc = ("seed", tau_nz, sn, sinfo["kind"] == "bool")
                            r2_sh = float(_batch_pos_r2(y_c, y_ss, sb_tr.reshape(1, -1))[0])
                            cands_desc.append((sh_desc, sb_tr, "shift-rep", [], [sn], 0.0))
                            if zero_masks:
                                ts_0, m0_tr, r2_0 = zero_masks[0]
                                mc_tr = (sb_tr > 0.5) & m0_tr
                                if int(mc_tr.sum()) >= 2:
                                    desc_rg = ("and", sh_desc, ("tok", 0, tuple(ts_0)))
                                    cands_desc.append((desc_rg, mc_tr.astype(np.float64), "shift-rep-gated", ts_0[:2], [sn], max(r2_sh, r2_0) + 0.06))

                if not cands_desc:
                    continue

                F_mat = np.stack([c_item[1].reshape(-1) for c_item in cands_desc], axis=0)
                r2_arr = _batch_pos_r2(y_c, y_ss, F_mat)
                min_r2_tr_floor = 0.45 if (V is not None and V <= 32) else (0.18 if (V is not None and V > 256) else 0.22)
                best_idx = -1
                best_obj = -1.0
                for ci_k, c_item in enumerate(cands_desc):
                    r2_k = float(r2_arr[ci_k])
                    if r2_k < max(min_r2_tr_floor, c_item[5]):
                        continue
                    is_pure_lag_shift = (
                        c_item[2] in ("shift-pred", "shift-rep", "multilag-or", "window-or")
                        or (c_item[0][0] in ("tok", "seed") and int(c_item[0][1]) >= 1)
                    )
                    if a_med >= 0.75 and is_pure_lag_shift and r2_k < 0.40:
                        continue
                    e_dof_k = _desc_dof(c_item[0])
                    if cfg.strict_dof and not scan_all_band_units and e_dof_k >= b_dof_u:
                        continue
                    obj_k = r2_k - 0.002 * e_dof_k
                    if obj_k > best_obj:
                        best_obj = obj_k
                        best_idx = ci_k

                if best_idx < 0:
                    continue
                desc_b, f_tr_b, sub_tag, slug_tids, dep_streams, _ = cands_desc[best_idx]
                pole_wins[sgn] = {
                    "r2_tr": float(r2_arr[best_idx]),
                    "l": l, "h": h, "c": c, "u": u, "idx_u": idx_u, "sgn": sgn, "sc": sc_u,
                    "seed_uid": f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}",
                    "desc": desc_b,
                    "f_tr": f_tr_b,
                    "sub_tag": sub_tag,
                    "tau_nz": tau_nz,
                    "slug_tids": slug_tids,
                    "dep_streams": dep_streams,
                    "a_tr": a_tr_p,
                    "a_va": a_va_p,
                    "a_med": a_med,
                }

            # Bipolar unification: if BOTH `+` and `-` poles are cleanly explained (`r2_va >= 0.15` each), emit ONE `(cond ...)`!
            emitted_bipolar = False
            if 1 in pole_wins and -1 in pole_wins:
                pw_p, pw_n = pole_wins[1], pole_wins[-1]
                fp_va = _eval_desc_split(pw_p["desc"], x_va_lags, stream_info, "va", isin_lut)
                fn_va = _eval_desc_split(pw_n["desc"], x_va_lags, stream_info, "va", isin_lut)
                r2v_p = _heldout_r2_1d(pw_p["f_tr"], pw_p["a_tr"], fp_va, pw_p["a_va"])
                r2v_n = _heldout_r2_1d(pw_n["f_tr"], pw_n["a_tr"], fn_va, pw_n["a_va"])
                if r2v_p >= 0.15 and r2v_n >= 0.15:
                    mp_tr, mn_tr = pw_p["f_tr"] > 0.5, pw_n["f_tr"] > 0.5
                    mp_va, mn_va = fp_va > 0.5, fn_va > 0.5
                    enum_tr = np.where(mp_tr, 1, np.where(mn_tr, 2, 0)).astype(np.int64)
                    enum_va = np.where(mp_va, 1, np.where(mn_va, 2, 0)).astype(np.int64)
                    oh_tr = np.stack([(enum_tr == 1).astype(np.float64), (enum_tr == 2).astype(np.float64)], axis=-1)
                    oh_va = np.stack([(enum_va == 1).astype(np.float64), (enum_va == 2).astype(np.float64)], axis=-1)
                    r2_bi_va = _heldout_r2_multi(oh_tr, a_tr_raw, oh_va, a_va_raw)
                    r2_bi_tr = _heldout_r2_multi(oh_tr, a_tr_raw, oh_tr, a_tr_raw)
                    if r2_bi_va >= max(r2v_p, r2v_n, 0.22):
                        raw_bipolar_ov.append({
                            "l": l, "h": h, "c": c, "u": u, "sc": sc_u,
                            "base_uid": f"L{l} OV {h}.{c}",
                            "desc_p": pw_p["desc"], "desc_n": pw_n["desc"],
                            "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                            "slug_tids": pw_p["slug_tids"][:2] + pw_n["slug_tids"][:2],
                            "enum_tr": enum_tr, "enum_va": enum_va,
                            "oh_tr": oh_tr, "oh_va": oh_va,
                            "r2_tr": r2_bi_tr, "r2_va": r2_bi_va,
                            "a_tr": a_tr_raw, "a_va": a_va_raw,
                        })
                        emitted_bipolar = True
            if not emitted_bipolar:
                for pw in pole_wins.values():
                    raw_winners.append(pw)

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        excl_ov_recruit = excl_layer | {f"L{l} MLP {mi}" for mi in range(ly.mlp.shape[0])}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        # Emit unified bipolar OV `(cond ...)` circuits first
        for bp in sorted(raw_bipolar_ov, key=lambda z: -z["r2_va"]):
            if bp["base_uid"] in layer_taken:
                continue
            ex_bp: Any = [
                "cond",
                [_materialize_desc(bp["desc_p"], _in_set, _tlit), 1],
                [_materialize_desc(bp["desc_n"], _in_set, _tlit), 2],
                ["else", 0],
            ]
            kept_units = [bp["base_uid"]]
            b_dof = _unit_dof_by_name(lst, bp["base_uid"])
            e_dof = shrdlu.expr_dof(ex_bp)
            if cfg.strict_dof and e_dof >= b_dof:
                continue
            mask_tr = bp["enum_tr"] > 0
            mask_va = bp["enum_va"] > 0
            kl_on_b, kl_off_b = None, None
            if run_causal and n_causal_checks < max_causal_per_layer and mask_va.any() and (~mask_va).any():
                tr_u = ov_tr_l[:, :, bp["u"]]
                off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                assert val_kl_on_off is not None
                kl_on_b, kl_off_b = val_kl_on_off(mask_va, ablate={bp["base_uid"]: torch.full((1, T), off_v, device=dev, dtype=dt)})
                n_causal_checks += 1
                if kl_on_b <= max(1e-5, 1.25 * kl_off_b):
                    continue
            for dep in bp["deps"]:
                _mat(dep)
            cname = _slug_name("bipolar", bp["slug_tids"][:2], decode_token, used_names)
            gl = f"bipolar OV ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={bp['r2_va']:.2f})"
            wv = ly.ov[bp["h"], bp["c"], 2].astype(np.float64)
            w_n = float(np.linalg.norm(wv))
            entry = _CircuitEntry(
                name=cname, kind="bgdn-bipolar", expr=ex_bp,
                units=kept_units, layers=[l],
                relp_score=float(bp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(bp["r2_va"], 4), "n_units": 1, "bipolar": True},
                is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=bp["h"],
                notes=f"[S->S] bipolar bGDN OV: {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_bp, "bgdn-bipolar", gl))
            stream_info[cname] = {
                "kind": "int", "domain": 3,
                "act_tr": bp["enum_tr"].astype(np.float64), "act_va": bp["enum_va"].astype(np.float64),
                "bool_tr": mask_tr, "bool_va": mask_va,
                "gloss": gl, "layer": l, "sublayer": "attn",
                "write_dir": (wv / w_n).astype(np.float32) if w_n > 1e-8 else None,
            }
            layer_taken.add(bp["base_uid"])
            lifted_unit_dof[bp["base_uid"]] = b_dof
            unit_to_stream[bp["base_uid"]] = cname
            claimed_ov.add((l, bp["h"], bp["c"]))

        if not raw_winners:
            continue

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
                    rw["seed_uids"], excl_ov_recruit | layer_taken,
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

        clusters.sort(key=lambda z: -z["cluster_score"])
        cont_up_streams = _rank_upstream_streams(
            stream_info, l, "attn", x_tr.shape,
            w_read_mat=W_v_mat, a_tr_mat=ov_tr_l[:, :, sel_u_idx].reshape(-1, n_c),
            max_k=12, bank_route_w_fn=bank_route_w_fn, kind_filter={"real"},
        )

        pending_emit: list[dict[str, Any]] = []
        for cl in clusters:
            kept_units = [u_s for u_s in cl["rec_units"] if u_s.rstrip("+-") not in layer_taken]
            if not kept_units:
                continue
            b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
            e_dof_est = _desc_dof(cl["desc"])
            if cfg.strict_dof and e_dof_est >= b_dof:
                continue

            min_r2_va_floor = 0.40 if (V is not None and V <= 32) else (0.15 if (V is not None and V > 256) else 0.18)
            r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
            if r2_va < min_r2_va_floor:
                continue

            is_gated_c = False
            tiered_ex: Any | None = None
            tiered_dom: int | None = None
            cl_cont_cands = [(sn, si) for sn, si, sc_u2 in up_per_unit[cl["idx_u"]] if si.get("kind") == "real" and sc_u2 >= 0.12]
            if not cl_cont_cands:
                cl_cont_cands = cont_up_streams
            gated_up = _find_best_gated_cont_upgrade(
                cl["desc"], cl["f_tr"], cl["f_va"], cl["a_tr"], cl["a_va"],
                float(cl["r2_tr"]), r2_va, cl_cont_cands,
                b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06,
            )
            if gated_up is not None:
                desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, cont_sn = gated_up
                cl = dict(cl)
                cl["desc"] = desc_g
                cl["f_tr"] = fg_tr
                cl["f_va"] = fg_va
                cl["r2_tr"] = r2_g_tr
                cl["dep_streams"] = list(dict.fromkeys([*cl["dep_streams"], cont_sn]))
                r2_va = r2_g_va
                is_gated_c = True
            elif cl["desc"][0] == "tok" and len(cl["desc"][2]) >= 2:
                lk_t = int(cl["desc"][1])
                tier_up = _try_amplitude_tiered_case(
                    cl["desc"][2], lk_t, x_tr_lags[lk_t], x_va_lags[lk_t],
                    cl["a_tr"], cl["a_va"], r2_va,
                    b_dof=b_dof, strict_dof=cfg.strict_dof, tlit_fn=_tlit, isin_lut=isin_lut, min_gain_va=0.08,
                )
                if tier_up is not None:
                    tiered_ex, f_t_tr, f_t_va, r2_t_tr, r2_t_va, n_tiers = tier_up
                    cl = dict(cl)
                    cl["f_tr"] = f_t_tr
                    cl["f_va"] = f_t_va
                    cl["r2_tr"] = r2_t_tr
                    r2_va = r2_t_va
                    tiered_dom = n_tiers + 1

            mask_tr = (np.abs(cl["f_tr"]) > 1e-4) if (is_gated_c or tiered_ex is not None) else (cl["f_tr"] > 0.5)
            mask_va = (np.abs(cl["f_va"]) > 1e-4) if (is_gated_c or tiered_ex is not None) else (cl["f_va"] > 0.5)
            kl_on: float | None = None
            kl_off: float | None = None
            if run_causal and n_causal_checks < max_causal_per_layer:
                if not (mask_va.any() and (~mask_va).any()):
                    continue
                ab_grp: dict[str, torch.Tensor] = {}
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    pts = bu.split()
                    if pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        tr_u = ov_tr_l[:, :, hi * D + ci]
                    else:
                        tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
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
            pending_emit.append({
                "cl": cl, "kept_units": kept_units, "b_dof": b_dof, "e_dof": e_dof,
                "ex_c": ex_c, "r2_va": r2_va, "is_gated_c": is_gated_c, "tiered_dom": tiered_dom,
                "mask_tr": mask_tr, "mask_va": mask_va, "kl_on": kl_on, "kl_off": kl_off,
                "w_s_sum": w_s_sum, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
            })

        if pending_emit:
            s_sharp_all = _batch_sharp_dvecs(W_E_dt, [p["w_s_sum"] for p in pending_emit], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            r_sharp_all = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_emit], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            for p_it, (pol_s, tgt_s, ef_s, _), (pol_r, tgt_r, ef_r, mean_r) in zip(pending_emit, s_sharp_all, r_sharp_all):
                cl = p_it["cl"]
                kept_units = p_it["kept_units"]
                r2_va = p_it["r2_va"]
                is_gated_c = p_it["is_gated_c"]
                tiered_dom = p_it["tiered_dom"]
                basis_tag = f"S->{'S+R' if (pol_s != 'none' and pol_r != 'none') else ('R' if pol_r != 'none' else ('S' if pol_s != 'none' else 'latent'))}"
                ckind_c = "bgdn-gated" if is_gated_c else ("bgdn-tiered" if tiered_dom is not None else "bgdn-conv")
                pref_c = "gated" if is_gated_c else ("tier" if tiered_dom is not None else f"conv{cl['tau_nz']}")
                cname = _slug_name(pref_c, cl["slug_tids"], decode_token, used_names)
                gl = f"{ckind_c} lag-{cl['tau_nz']} ({_gloss_tokens(cl['slug_tids'][:4], decode_token)}, r2_tr={cl['r2_tr']:.2f}, r2_va={r2_va:.2f})"
                if pol_r != "none":
                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"

                s_expr = None
                if pol_r in ("boost", "suppress") and tgt_r and tiered_dom is None:
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) > 0.05:
                        s_expr = _score_vote_expr(
                            cname, tgt_r, float(w_eff), polarity=pol_r,
                            stream_is_real=is_gated_c, signed_real=is_gated_c,
                            use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                        )
                        combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                entry = _CircuitEntry(
                    name=cname, kind=ckind_c, expr=p_it["ex_c"],
                    units=kept_units, layers=[l],
                    relp_score=float(cl["sc"]), bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                    ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                    control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                    metrics={
                        "basis": basis_tag, "sub_kind": cl["sub_tag"], "tau_nz": cl["tau_nz"],
                        "r2_tr": round(cl["r2_tr"], 4), "r2_va": round(r2_va, 4),
                        "n_units": len(kept_units), "s_out": tgt_s[:4], "r_out": tgt_r[:4],
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=cl["h"] if len(kept_units) == 1 else None,
                    recruited=bool(cl.get("recruited", False)),
                    score_expr=s_expr,
                    notes=f"[{basis_tag}] bGDN {ckind_c} ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, p_it["ex_c"], ckind_c, gl))

                w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                si_entry: dict[str, Any] = {
                    "kind": "int" if tiered_dom is not None else ("real" if is_gated_c else "bool"),
                    "act_tr": cl["f_tr"], "act_va": cl["f_va"],
                    "bool_tr": p_it["mask_tr"], "bool_va": p_it["mask_va"],
                    "gloss": gl, "layer": l, "sublayer": "attn",
                    "write_dir": (p_it["w_dir_sum"] / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                if tiered_dom is not None:
                    si_entry["domain"] = tiered_dom
                stream_info[cname] = si_entry
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))
                    elif pts[1] == "MLP":
                        claimed_mlp.add((l, int(pts[2])))

    return added


def _lift_bgdn_multislot_kv(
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
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """bGDN multi-slot KV (`dict-lookup`/`scan-dict`/`scan-dict~`), `β ∈ (1,2)` reflections,
    per-channel conv lags, dynamic `α_t`, selective latch, `since`, and `ema` lifter (v4)."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 3:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(16, max(8, cfg.max_set_tokens))

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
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
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(min(4, T))}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(min(4, T))}
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    kv_match_tr_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    kv_match_va_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "bgdn" or "ov" not in base_run.layers[l]:
            continue
        H, D = ly.heads, ly.head_dim
        ov_all_l = _act_cpu(l, "ov")
        Tq = int(ov_all_l.shape[1])
        last_only_l = (Tq == 1 and T > 1)
        if Tq != T and not last_only_l:
            continue
        ov_tr_l = ov_all_l[:vs]
        ov_va_l = ov_all_l[vs:]
        alpha_all_l = _act_cpu(l, "alpha") if "alpha" in base_run.layers[l] else None
        beta_all_l = _act_cpu(l, "beta") if "beta" in base_run.layers[l] else None

        live_heads = [
            h for h in range(H)
            if any((l, h, c) not in claimed_ov and ly.ov[h, c, 2].any() for c in range(D))
        ]
        if not live_heads:
            continue

        # Reuse cached `unroll_bgdn_layer` + `bgdn_slot_to_ov_energy` via `LiftContext`!
        slot_ov_l: np.ndarray | None = None
        if lift_ctx is not None:
            slot_ov_l = lift_ctx.bgdn_slot_ov(l)
        elif f"L{l} attn" in base_run.resid:
            try:
                r_in_sub = base_run.resid[f"L{l} attn"][: min(vs, 8)].to(dev)
                un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                slot_ov_l = lens.bgdn_slot_to_ov_energy(un_l).detach().cpu().numpy()
            except Exception:
                slot_ov_l = None

        a_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        b_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        if ly.a_read is not None and ly.b_read is not None:
            sr_a = _sr_batch(l, ly.a_read[live_heads].astype(np.float32))
            ap_list = _extract_slens_peaks_batch(sr_a, max_tokens=max_set)
            del sr_a
            sr_b = _sr_batch(l, ly.b_read[live_heads].astype(np.float32))
            bp_list = _extract_slens_peaks_batch(sr_b, max_tokens=max_set)
            del sr_b
            for idx_h, h in enumerate(live_heads):
                a_peaks_h[h] = ap_list[idx_h]
                b_peaks_h[h] = bp_list[idx_h]

        W_v_layer = ly.ov[live_heads, :, 1].reshape(-1, d).astype(np.float32)
        up_streams = _rank_upstream_streams(
            stream_info, l, "attn", x_tr.shape,
            w_read_mat=W_v_layer,
            a_tr_mat=(ov_tr_l.reshape(-1, H * D) if not last_only_l else None),
            max_k=12, bank_route_w_fn=bank_route_w_fn,
        )

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        excl_ov_only = excl_layer | {f"L{l} MLP {mi}" for mi in range(ly.mlp.shape[0])}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        for h in live_heads:
            unclaimed_chs = [
                c for c in range(D)
                if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
            ]
            if not unclaimed_chs:
                continue

            def _dom_lag(conv_h: np.ndarray | None) -> int:
                if conv_h is None or conv_h.size == 0:
                    return 0
                e_tap = np.sum(conv_h.astype(np.float64) ** 2, axis=0)
                if float(e_tap.sum()) < 1e-12:
                    return 0
                return min(T - 1, int(len(e_tap) - 1 - int(np.argmax(e_tap))))

            q_lag_h = _dom_lag(ly.q_conv[h] if ly.q_conv is not None else None)
            k_lag_h = _dom_lag(ly.k_conv[h] if ly.k_conv is not None else None)

            a_h_tr = alpha_all_l[:vs, :, h].astype(np.float64) if alpha_all_l is not None else None
            b_h_tr = beta_all_l[:vs, :, h].astype(np.float64) if beta_all_l is not None else None
            a_mean = float(a_h_tr.mean()) if a_h_tr is not None else 0.5
            a_med = float(np.median(a_h_tr)) if a_h_tr is not None else 0.5
            b_q95 = float(np.quantile(b_h_tr, 0.95)) if b_h_tr is not None else 0.5
            b_med = float(np.median(b_h_tr)) if b_h_tr is not None else 0.5

            reset_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            write_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            flip_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            seen_rst: set[tuple[int, ...]] = set()
            seen_wr: set[tuple[int, ...]] = set()
            seen_fl: set[tuple[int, ...]] = set()

            def _add_ctrl_toks(
                dst: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]],
                seen_s: set[tuple[int, ...]],
                toks: list[int],
            ) -> None:
                if not toks:
                    return
                t_clean = list(dict.fromkeys(int(t) for t in toks))[:max_set]
                tk = tuple(t_clean)
                if tk in seen_s:
                    return
                m_tr = _fast_isin(x_tr, t_clean, isin_lut)
                if int(m_tr.sum()) < 2 or int(m_tr.sum()) >= int(x_tr.size) - 2:
                    return
                seen_s.add(tk)
                m_va = _fast_isin(x_va, t_clean, isin_lut)
                dst.append((_in_set("in", t_clean), m_tr, m_va, t_clean, [], _gloss_tokens(t_clean[:3], decode_token)))

            if h in a_peaks_h:
                a_pos_pk, a_neg_pk = a_peaks_h[h]
                _add_ctrl_toks(reset_cands, seen_rst, a_pos_pk[:4])
                if a_pos_pk:
                    _add_ctrl_toks(reset_cands, seen_rst, [a_pos_pk[0]])
                _add_ctrl_toks(reset_cands, seen_rst, a_neg_pk[:4])
            if h in b_peaks_h:
                b_pos_pk, _ = b_peaks_h[h]
                _add_ctrl_toks(write_cands, seen_wr, b_pos_pk[:4])
                if b_pos_pk:
                    _add_ctrl_toks(write_cands, seen_wr, [b_pos_pk[0]])
                if b_q95 > 1.25:
                    _add_ctrl_toks(flip_cands, seen_fl, b_pos_pk[:4])
                    if b_pos_pk:
                        _add_ctrl_toks(flip_cands, seen_fl, [b_pos_pk[0]])

            if a_h_tr is not None and float(a_h_tr.std()) > 0.05:
                emp_rst = _top_firing_tokens(-a_h_tr, x_tr, max_tokens=4)
                _add_ctrl_toks(reset_cands, seen_rst, emp_rst)
                if emp_rst:
                    _add_ctrl_toks(reset_cands, seen_rst, [emp_rst[0]])
            if b_h_tr is not None and float(b_h_tr.std()) > 0.05:
                emp_wr = _top_firing_tokens(b_h_tr, x_tr, max_tokens=4)
                _add_ctrl_toks(write_cands, seen_wr, emp_wr)
                if emp_wr:
                    _add_ctrl_toks(write_cands, seen_wr, [emp_wr[0]])
                if b_q95 > 1.25:
                    emp_fl = _top_firing_tokens((b_h_tr > 1.2).astype(np.float64), x_tr, max_tokens=4)
                    _add_ctrl_toks(flip_cands, seen_fl, emp_fl)
                    if emp_fl:
                        _add_ctrl_toks(flip_cands, seen_fl, [emp_fl[0]])

            for sn, si in up_streams:
                if si["bool_tr"].any() and (~si["bool_tr"]).any():
                    s_ex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                    wd = si.get("write_dir")
                    if wd is not None and ly.a_read is not None:
                        cos_a = abs(float(np.dot(ly.a_read[h], wd) / ((np.linalg.norm(ly.a_read[h]) + 1e-12) * (np.linalg.norm(wd) + 1e-12))))
                        if cos_a >= 0.15:
                            reset_cands.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))
                    if wd is not None and ly.b_read is not None:
                        cos_b = abs(float(np.dot(ly.b_read[h], wd) / ((np.linalg.norm(ly.b_read[h]) + 1e-12) * (np.linalg.norm(wd) + 1e-12))))
                        if cos_b >= 0.15:
                            write_cands.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))
                            if b_q95 > 1.25:
                                flip_cands.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))

            all_ctrl_cands = write_cands + [rc for rc in reset_cands if not any(rc[3] == wc[3] and rc[4] == wc[4] for wc in write_cands)]

            W_v_h = np.stack([ly.ov[h, c, 1] for c in unclaimed_chs], axis=0).astype(np.float32)
            sr_vh = _sr_batch(l, W_v_h)
            v_peaks_h = _extract_slens_peaks_batch(sr_vh, max_tokens=max_set)
            del sr_vh
            W_g_h = np.stack([ly.ov[h, c, 0] for c in unclaimed_chs], axis=0).astype(np.float32)
            sr_gh = _sr_batch(l, W_g_h)
            g_peaks_h = _extract_slens_peaks_batch(sr_gh, max_tokens=max_set)
            del sr_gh

            coupled_ov_e = slot_ov_l[h].sum(axis=0) if slot_ov_l is not None else np.ones(D, dtype=np.float64)
            B_abs_h = np.abs(ly.B[h].astype(np.float64))
            top_b_flat = np.argsort(-B_abs_h.reshape(-1))[: min(8, D * D)]
            top_qk_wires = [divmod(int(fi), D) for fi in top_b_flat.tolist() if B_abs_h.reshape(-1)[fi] > 1e-4]

            head_cands: list[dict[str, Any]] = []

            # 0. Native `β ∈ (1, 2)` Householder reflection -> `(prefix-parity pred)`!
            if b_q95 > 1.25:
                for fl_ex, fl_tr, fl_va, fl_tids, fl_deps, fl_gl in flip_cands[:4]:
                    pp_tr = _sim_prefix_parity(fl_tr)
                    pp_va = _sim_prefix_parity(fl_va)
                    head_cands.append({
                        "kind": "bgdn-parity",
                        "expr": ["prefix-parity", fl_ex],
                        "f_tr": pp_tr, "f_va": pp_va,
                        "base_tr": fl_tr.astype(np.float64), "min_gain": 0.08,
                        "tids": fl_tids, "deps": fl_deps,
                        "gl": f"prefix-parity({fl_gl})", "is_real": False,
                        "target_chs": unclaimed_chs,
                    })

            # 1. Resetting counter -> v4 `(since reset_pred)`
            for rst_ex, rst_tr, rst_va, rst_tids, rst_deps, rst_gl in reset_cands[:4]:
                rc_tr = _sim_reset_count(rst_tr)
                rc_va = _sim_reset_count(rst_va)
                head_cands.append({
                    "kind": "bgdn-counter",
                    "expr": ["since", rst_ex],
                    "f_tr": rc_tr, "f_va": rc_va,
                    "base_tr": rst_tr.astype(np.float64), "min_gain": 0.08,
                    "tids": rst_tids, "deps": rst_deps,
                    "gl": f"since({rst_gl})", "is_real": True,
                    "target_chs": unclaimed_chs,
                })

            # 2. Upstream-driven decay scan -> v4 `(scan~ alpha_c seed_stream)` (clamped strictly < 0.995!)
            if 0.15 <= a_med <= 0.995 and up_streams:
                alpha_c = round(min(0.994, max(0.15, float(a_med))), 3)
                for sn, si in up_streams:
                    s_tr_in = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    s_va_in = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    acc_tr = _sim_accum_decay(alpha_c, s_tr_in)
                    acc_va = _sim_accum_decay(alpha_c, s_va_in)
                    head_cands.append({
                        "kind": "topic-state",
                        "expr": ["scan~", alpha_c, sn] if si["kind"] == "real" else ["scan~", alpha_c, ["if", sn, 1.0, 0.0]],
                        "f_tr": acc_tr, "f_va": acc_va,
                        "base_tr": s_tr_in, "min_gain": 0.05,
                        "tids": [], "deps": [sn],
                        "gl": f"scan~({alpha_c}, {sn})", "is_real": True,
                        "target_chs": unclaimed_chs,
                    })

            # 3. Dynamic `α_t` boundary-triggered partial decay for dict lookup
            dyn_dec_expr: Any = 1 if a_med >= 0.94 else round(min(0.994, max(0.05, float(a_med))), 3)
            dec_sim_tr: float | np.ndarray = float(dyn_dec_expr)
            dec_sim_va: float | np.ndarray = float(dyn_dec_expr)
            if a_h_tr is not None and float(a_h_tr.std()) > 0.08 and reset_cands:
                rst_ex0, rst_tr0, rst_va0, _, _, _ = reset_cands[0]
                d_lo = round(min(0.994, max(0.0, float(np.median(a_h_tr[rst_tr0])))), 3)
                d_hi = round(min(0.994, max(0.0, float(np.median(a_h_tr[~rst_tr0])))), 3)
                if abs(float(d_hi) - float(d_lo)) >= 0.12 and float(d_lo) > 0.05:
                    dyn_dec_expr = ["if", rst_ex0, d_lo, d_hi]
                    dec_sim_tr = np.where(rst_tr0, float(d_lo), float(d_hi))
                    dec_sim_va = np.where(rst_va0, float(d_lo), float(d_hi))

            # 4. Per-channel conv lags (`v_conv[h, c]`, `k_conv[h, c]`, `q_conv[h, c]`), latch & associative dict
            dict_mode = "flip" if b_q95 > 1.5 else ("add" if b_med < 0.35 else "overwrite")

            for idx_c, c in enumerate(unclaimed_chs):
                if float(coupled_ov_e[c]) < 1e-6:
                    continue
                v_lag_c, v_lf_c = _conv_lag_unit(ly.v_conv[h, c]) if ly.v_conv is not None else (0, 0.0)
                v_lag_eff = min(T - 1, v_lag_c) if v_lf_c >= 0.50 else 0
                k_lag_c, k_lf_c = _conv_lag_unit(ly.k_conv[h, c]) if ly.k_conv is not None else (k_lag_h, 0.0)
                q_lag_c, q_lf_c = _conv_lag_unit(ly.q_conv[h, c]) if ly.q_conv is not None else (q_lag_h, 0.0)
                k_lag_eff = min(T - 1, k_lag_c if k_lf_c >= 0.55 else k_lag_h)
                q_lag_eff = min(T - 1, q_lag_c if q_lf_c >= 0.55 else q_lag_h)
                k_lk, q_lk, v_lk = min(3, k_lag_eff), min(3, q_lag_eff), min(3, v_lag_eff)

                k_arr_tr, k_arr_va = x_tr_lags[k_lk], x_va_lags[k_lk]
                q_arr_tr, q_arr_va = x_tr_lags[q_lk], x_va_lags[q_lk]
                v_arr_tr, v_arr_va = x_tr_lags[v_lk], x_va_lags[v_lk]
                k_ex: Any = ["prev", "in", k_lag_eff] if k_lag_eff > 0 else "in"
                q_ex: Any = ["prev", "in", q_lag_eff] if q_lag_eff > 0 else "in"
                v_stream_ex: Any = ["prev", "in", v_lag_eff] if v_lag_eff > 0 else "in"

                val_cands_c: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str, bool]] = []
                vp_pos, vp_neg = v_peaks_h[idx_c]
                for v_toks in (vp_pos[:4], vp_neg[:4]):
                    if v_toks:
                        vm_tr = _fast_isin(v_arr_tr, v_toks, isin_lut).astype(np.float64)
                        if vm_tr.sum() >= 2 and vm_tr.sum() < vm_tr.size - 2:
                            vm_va = _fast_isin(v_arr_va, v_toks, isin_lut).astype(np.float64)
                            val_cands_c.append((
                                ["if", _in_set(v_stream_ex, v_toks), 1.0, 0.0],
                                vm_tr, vm_va, v_toks[:2], [], _gloss_tokens(v_toks[:2], decode_token), True,
                            ))
                wv_c = ly.ov[h, c, 1].astype(np.float64)
                wv_n = float(np.linalg.norm(wv_c)) + 1e-12
                for sn, si in up_streams:
                    wd = si.get("write_dir")
                    if wd is not None:
                        cos_v = abs(float(np.dot(wv_c, wd) / (wv_n * (float(np.linalg.norm(wd)) + 1e-12))))
                        if cos_v < 0.12:
                            continue
                    sv_tr = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    val_cands_c.append((sn, sv_tr, sv_va, [], [sn], sn, si["kind"] == "real"))

                for w_ex, w_tr, w_va, w_tids, w_deps, w_gl in all_ctrl_cands[:3]:
                    for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                        l_tr, _ = _sim_latch_val(w_tr, vv_tr)
                        l_va, _ = _sim_latch_val(w_va, vv_va)
                        use_soft_l = a_med < 0.90
                        if use_soft_l:
                            ex_l: Any = ["latch~", ["if", w_ex, 1.0, 0.0], v_ex if v_is_real else ["real", v_ex]]
                        else:
                            ex_l = ["latch", w_ex, v_ex, 0.0 if v_is_real else "'none"]
                        head_cands.append({
                            "kind": "bgdn-latch",
                            "expr": ex_l,
                            "f_tr": l_tr, "f_va": l_va,
                            "base_tr": vv_tr, "base2_tr": w_tr.astype(np.float64),
                            "min_gain": 0.06,
                            "tids": w_tids[:2] + v_tids[:2],
                            "deps": list(dict.fromkeys(w_deps + v_deps)),
                            "gl": f"latch({w_gl} -> {v_gl})",
                            "is_real": v_is_real or use_soft_l,
                            "target_chs": [c],
                        })

                if top_qk_wires and val_cands_c:
                    mk_key = (k_lk, q_lk)
                    if mk_key not in kv_match_tr_cache:
                        kv_match_tr_cache[mk_key] = _sim_kv_match(k_arr_tr, q_arr_tr)
                        kv_match_va_cache[mk_key] = _sim_kv_match(k_arr_va, q_arr_va)
                    pm_tr_kv = kv_match_tr_cache[mk_key]
                    pm_va_kv = kv_match_va_cache[mk_key]
                    for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                        kv_tr, _ = _sim_kv_get(
                            k_arr_tr, vv_tr, q_arr_tr,
                            decay=dec_sim_tr, mode=dict_mode, precomputed_match=pm_tr_kv,
                        )
                        kv_va, _ = _sim_kv_get(
                            k_arr_va, vv_va, q_arr_va,
                            decay=dec_sim_va, mode=dict_mode, precomputed_match=pm_va_kv,
                        )
                        v_real_ex = v_ex if v_is_real else ["real", v_ex]
                        if dyn_dec_expr == 1 and dict_mode == "overwrite":
                            ex_kv: Any = ["dict-lookup", k_ex, v_real_ex, q_ex, 0.0]
                        elif dict_mode in ("add", "flip"):
                            op_d = "scan-dict" if dyn_dec_expr == 1 else "scan-dict~"
                            ex_kv = ["ref", [op_d, dyn_dec_expr, k_ex, v_real_ex, f"'{dict_mode}"], q_ex]
                        else:
                            ex_kv = ["ref", ["scan-dict~", dyn_dec_expr, k_ex, v_real_ex], q_ex]
                        head_cands.append({
                            "kind": "bgdn-kv",
                            "expr": ex_kv,
                            "f_tr": kv_tr, "f_va": kv_va,
                            "base_tr": vv_tr, "min_gain": 0.06,
                            "tids": v_tids[:2], "deps": v_deps,
                            "gl": f"dict(lag{k_lag_eff}->{v_gl}, {dict_mode})",
                            "is_real": True,
                            "target_chs": [c],
                        })

            # 5. Gated & ungated EMA candidates on bGDN heads with `0.25 <= a_med <= 0.99`!
            if 0.25 <= a_med <= 0.99:
                dec_ema = round(min(0.99, max(0.25, float(a_med))), 3)
                N_tr_ema = int(x_tr.size)
                for idx_c, c in enumerate(unclaimed_chs):
                    u_c = h * D + c
                    vp_pos, vp_neg = v_peaks_h[idx_c]
                    gp_pos, _ = g_peaks_h[idx_c]

                    v_ema_cands: list[tuple[int, list[int]]] = []
                    seen_ve: set[tuple[int, tuple[int, ...]]] = set()

                    def _add_ve(lk_e: int, toks_e: list[int]) -> None:
                        if not toks_e or lk_e not in x_tr_lags or len(v_ema_cands) >= 3:
                            return
                        tc_e = list(dict.fromkeys(int(t) for t in toks_e))[:6]
                        key_e = (lk_e, tuple(tc_e))
                        if key_e in seen_ve:
                            return
                        cnt_e = int(_fast_isin(x_tr_lags[lk_e], tc_e, isin_lut).sum())
                        if cnt_e < 2 or cnt_e >= N_tr_ema - 2:
                            return
                        seen_ve.add(key_e)
                        v_ema_cands.append((lk_e, tc_e))

                    _add_ve(0, vp_pos[:6])
                    _add_ve(0, vp_neg[:6])
                    for lk_s in (0, 1):
                        for psgn_s in (1, -1):
                            _add_ve(lk_s, _stream_lag_toks(stream_stats, l, "ov", u_c, psgn_s, lk_s, 6))

                    g_ema_cands: list[list[int]] = []
                    seen_ge: set[tuple[int, ...]] = set()

                    def _add_ge(toks_g: list[int]) -> None:
                        if not toks_g or len(g_ema_cands) >= 2:
                            return
                        tc_g = list(dict.fromkeys(int(t) for t in toks_g))[:6]
                        key_g = tuple(tc_g)
                        if key_g in seen_ge:
                            return
                        cnt_g = int(_fast_isin(x_tr, tc_g, isin_lut).sum())
                        if cnt_g < 2 or cnt_g >= N_tr_ema - 2:
                            return
                        seen_ge.add(key_g)
                        g_ema_cands.append(tc_g)

                    _add_ge(gp_pos[:6])
                    for psgn_s in (1, -1):
                        _add_ge(_stream_lag_toks(stream_stats, l, "ov", u_c, psgn_s, 0, 6))

                    for lk_e, v_toks in v_ema_cands:
                        v_src_ex: Any = "in" if lk_e == 0 else ["prev", "in", lk_e]
                        vm_tr = _fast_isin(x_tr_lags[lk_e], v_toks, isin_lut).astype(np.float64)
                        vm_va = _fast_isin(x_va_lags[lk_e], v_toks, isin_lut).astype(np.float64)
                        ema_tr = (1.0 - dec_ema) * _sim_accum_decay(dec_ema, vm_tr)
                        ema_va = (1.0 - dec_ema) * _sim_accum_decay(dec_ema, vm_va)
                        ema_ex: Any = ["ema", dec_ema, ["if", _in_set(v_src_ex, v_toks), 1.0, 0.0]]
                        v_gl = _gloss_tokens(v_toks[:2], decode_token)
                        head_cands.append({
                            "kind": "bgdn-ema",
                            "expr": ema_ex,
                            "f_tr": ema_tr, "f_va": ema_va,
                            "base_tr": vm_tr, "min_gain": 0.06,
                            "tids": v_toks[:2], "deps": [],
                            "gl": f"ema({dec_ema}, {v_gl})",
                            "is_real": True,
                            "target_chs": [c],
                        })
                        for g_toks in g_ema_cands:
                            gm_tr = _fast_isin(x_tr, g_toks, isin_lut)
                            gm_va = _fast_isin(x_va, g_toks, isin_lut)
                            gema_tr = np.where(gm_tr, ema_tr, 0.0)
                            if int((np.abs(gema_tr) > 1e-6).sum()) < 2:
                                continue
                            gema_va = np.where(gm_va, ema_va, 0.0)
                            gema_ex: Any = ["if", _in_set("in", g_toks), ema_ex, 0.0]
                            g_gl = _gloss_tokens(g_toks[:2], decode_token)
                            head_cands.append({
                                "kind": "bgdn-ema",
                                "expr": gema_ex,
                                "f_tr": gema_tr, "f_va": gema_va,
                                "base_tr": gm_tr.astype(np.float64),
                                "base2_tr": vm_tr,
                                "base3_tr": (gm_tr & (vm_tr > 0.5)).astype(np.float64),
                                "min_gain": 0.06,
                                "tids": g_toks[:1] + v_toks[:1], "deps": [],
                                "gl": f"if({g_gl}, ema({dec_ema}, {v_gl}))",
                                "is_real": True,
                                "target_chs": [c],
                            })

            min_r2_tr_bg = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bg = 0.68 if (V is not None and V <= 32) else 0.25
            winners_h: list[dict[str, Any]] = []
            for hc in head_cands:
                f_tr_e = hc["f_tr"][:, -1:] if last_only_l else hc["f_tr"]
                f_va_e = hc["f_va"][:, -1:] if last_only_l else hc["f_va"]
                b1_tr_e = hc["base_tr"][:, -1:] if last_only_l else hc["base_tr"]
                b2_tr_e = (hc["base2_tr"][:, -1:] if last_only_l else hc["base2_tr"]) if "base2_tr" in hc else None
                b3_tr_e = (hc["base3_tr"][:, -1:] if last_only_l else hc["base3_tr"]) if "base3_tr" in hc else None

                best_ch = -1
                best_r2_tr = 0.0
                best_r2_va = 0.0
                for c in hc["target_chs"]:
                    if f"L{l} OV {h}.{c}" in layer_taken:
                        continue
                    a_tr = ov_tr_l[:, :, h * D + c].astype(np.float64)
                    a_va = ov_va_l[:, :, h * D + c].astype(np.float64)
                    y_f = a_tr.reshape(-1)
                    y_c = y_f - y_f.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue
                    r2_t = _unsigned_r2_1d(f_tr_e, y_c, y_ss)
                    if r2_t < min_r2_tr_bg or r2_t <= best_r2_tr:
                        continue
                    r2_b1 = _unsigned_r2_1d(b1_tr_e, y_c, y_ss)
                    r2_b2 = _unsigned_r2_1d(b2_tr_e, y_c, y_ss) if b2_tr_e is not None else 0.0
                    r2_b3 = _unsigned_r2_1d(b3_tr_e, y_c, y_ss) if b3_tr_e is not None else 0.0
                    if r2_t < max(r2_b1, r2_b2, r2_b3) + hc["min_gain"]:
                        continue
                    r2_v = _heldout_r2_1d(f_tr_e, a_tr, f_va_e, a_va)
                    if r2_v >= min_r2_va_bg:
                        best_ch = c
                        best_r2_tr = r2_t
                        best_r2_va = r2_v

                if best_ch >= 0:
                    winners_h.append({
                        **hc, "c": best_ch, "r2_tr": best_r2_tr, "r2_va": best_r2_va,
                        "f_tr_e": f_tr_e, "f_va_e": f_va_e,
                    })

            winners_h.sort(key=lambda z: -z["r2_tr"])
            pending_kv: list[dict[str, Any]] = []
            for w_item in winners_h:
                seed_uid = f"L{l} OV {h}.{w_item['c']}"
                if seed_uid in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    w_item["f_tr_e"][..., None], w_item["f_va_e"][..., None], vs,
                    [seed_uid], excl_ov_only | layer_taken,
                    min_r2_tr=0.30, min_r2_va=0.25, max_units=96, device=dev,
                    layer_cache=rcache,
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
                pending_kv.append({
                    "w_item": w_item, "kept_units": kept_units, "b_dof": b_dof, "e_dof": e_dof,
                    "kl_on": kl_on, "kl_off": kl_off, "w_r_sum": w_r_sum, "w_dir_sum": w_dir_sum,
                })

            if pending_kv:
                kv_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_kv], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                pref_map = {
                    "bgdn-counter": "since", "bgdn-latch": "latch", "bgdn-kv": "kv",
                    "topic-state": "acc", "bgdn-parity": "parity", "bgdn-ema": "ema",
                }
                for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_kv, kv_sharps):
                    w_item = p_it["w_item"]
                    kept_units = p_it["kept_units"]
                    w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                    cname = _slug_name(pref_map.get(w_item["kind"], "bgdn"), w_item["tids"][:2], decode_token, used_names)
                    gl = f"{w_item['gl']} (r2_tr={w_item['r2_tr']:.2f}, r2_va={w_item['r2_va']:.2f})"

                    s_expr = None
                    if pol_r in ("boost", "suppress") and tgt_r and not w_item["is_real"]:
                        w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                        if float(w_eff) > 0.05:
                            s_expr = _score_vote_expr(
                                cname, tgt_r, float(w_eff), polarity=pol_r,
                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                            )
                            combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                    entry = _CircuitEntry(
                        name=cname, kind=w_item["kind"], expr=w_item["expr"],
                        units=kept_units, layers=[l],
                        relp_score=float(scores["ov"][l, h, w_item["c"]]),
                        bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics={
                            "basis": "S->R" if pol_r != "none" else "S->S",
                            "alpha_mean": round(a_mean, 4),
                            "r2_tr": round(float(w_item["r2_tr"]), 4), "r2_va": round(float(w_item["r2_va"]), 4),
                            "recruited": True, "n_units": len(kept_units),
                        },
                        is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h if len(kept_units) == 1 else None,
                        recruited=True,
                        score_expr=s_expr,
                        notes=f"bGDN {w_item['kind']} ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, w_item["expr"], w_item["kind"], gl))
                    stream_info[cname] = {
                        "kind": "real" if w_item["is_real"] else "bool",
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

    return added
