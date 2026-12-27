"""bGDN convolution and multi-slot KV circuit lifters and recurrence simulators."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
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
    _detect_structural_class_batch,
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


@lru_cache(maxsize=256)
def _toeplitz_decay_kernel(T_s: int, alpha_key: float) -> np.ndarray:
    """Lower-triangular causal Toeplitz decay kernel `K[t, s] = alpha**(t - s)` for `s <= t` (`[T, T]` float64)."""
    if T_s <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    if alpha_key == 0.0:
        return np.eye(T_s, dtype=np.float64)
    idx = np.arange(T_s, dtype=np.int64)
    diff = idx[:, None] - idx[None, :]
    mask = diff >= 0
    pows = np.power(float(alpha_key), idx)
    K = np.zeros((T_s, T_s), dtype=np.float64)
    K[mask] = pows[diff[mask]]
    return K


def _sim_accum_decay(alpha_c: float, v_arr: np.ndarray) -> np.ndarray:
    """Exact vectorized simulation of v4 `(scan~ alpha_c val)` -> `[..., T]` float64."""
    v_f = np.asarray(v_arr, dtype=np.float64)
    T_s = int(v_f.shape[-1])
    if T_s == 0:
        return np.zeros(v_f.shape, dtype=np.float64)
    a_f = float(alpha_c)
    if abs(a_f - 1.0) < 1e-12:
        return np.cumsum(v_f, axis=-1)
    if a_f == 0.0:
        return v_f.copy()
    K = _toeplitz_decay_kernel(T_s, round(a_f, 6))
    if v_f.ndim == 2:
        return v_f @ K.T
    orig_shape = v_f.shape
    return (v_f.reshape(-1, T_s) @ K.T).reshape(orig_shape)


def _sim_kv_match(
    k_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    k_valid: np.ndarray | None = None,
    q_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute `(valid [B, T, T], found [B, T], s_star [B, T])` for key/query pairs.

    When `k_valid` / `q_valid` boolean masks are supplied, validity comes directly from them
    (supporting signed/negative integer keys such as balanced depth counters); otherwise `< 0`
    is treated as `'none` (matching `_lag_arr` sentinel `-1` for non-negative token IDs).
    """
    T_s = k_arr.shape[1]
    tril = np.tril(np.ones((T_s, T_s), dtype=bool))
    if k_valid is not None or q_valid is not None:
        k_ok = np.ones_like(k_arr, dtype=bool) if k_valid is None else np.asarray(k_valid, dtype=bool)
        q_ok = np.ones_like(q_arr, dtype=bool) if q_valid is None else np.asarray(q_valid, dtype=bool)
        valid = (
            tril[None]
            & (q_arr[:, :, None] == k_arr[:, None, :])
            & q_ok[:, :, None]
            & k_ok[:, None, :]
        )
    else:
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


def _precompute_kv_decay(
    decay: float | np.ndarray,
    T_s: int,
    mode: str,
) -> tuple[np.ndarray | float | None, tuple[np.ndarray, np.ndarray | None] | None]:
    """Precompute `(W_dec, (log_c, last_z))` for `_sim_kv_get` once per `(head, dict_mode)`."""
    is_arr_dec = isinstance(decay, np.ndarray)
    is_unit_dec = (not is_arr_dec) and (abs(float(decay) - 1.0) < 1e-12)
    if mode == "overwrite":
        if is_arr_dec:
            d_arr = np.asarray(decay, dtype=np.float64)
            log_c = np.cumsum(np.log(np.maximum(d_arr, 1e-30)), axis=1)
            if bool((d_arr <= 0.0).any()):
                t_idx = np.arange(T_s, dtype=np.int64)[None, :]
                last_z: np.ndarray | None = np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
            else:
                last_z = None
            return None, (log_c, last_z)
        return None, None
    if is_unit_dec:
        return 1.0, None
    if not is_arr_dec:
        d_s = float(decay)
        if d_s == 0.0:
            return np.eye(T_s, dtype=np.float64)[None], None
        if abs(d_s - round(d_s, 6)) < 1e-12:
            return _toeplitz_decay_kernel(T_s, round(d_s, 6))[None], None
        t_col = np.arange(T_s, dtype=np.int64)[:, None]
        s_row = np.arange(T_s, dtype=np.int64)[None, :]
        return np.where(s_row <= t_col, d_s ** np.maximum(0, t_col - s_row), 0.0)[None], None
    t_col = np.arange(T_s, dtype=np.int64)[:, None]
    s_row = np.arange(T_s, dtype=np.int64)[None, :]
    d_arr = np.asarray(decay, dtype=np.float64)
    log_c = np.cumsum(np.log(np.maximum(d_arr, 1e-30)), axis=1)
    W_dec = np.where((s_row <= t_col)[None], np.exp(np.clip(log_c[:, :, None] - log_c[:, None, :], -700.0, 700.0)), 0.0)
    if bool((d_arr <= 0.0).any()):
        t_idx = np.arange(T_s, dtype=np.int64)[None, :]
        last_z_w = np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
        W_dec = np.where(last_z_w[:, :, None] > s_row[None], 0.0, W_dec)
    return W_dec, None


def _precompute_kv_weights(
    valid: np.ndarray,
    W_dec: np.ndarray | float,
    mode: str,
) -> np.ndarray:
    """Precompute `[B, T, T]` float32 weight matrix once per `(mk_key, dict_mode)` for `_sim_kv_get`."""
    w_dec32: np.ndarray | np.float32 = (
        np.float32(W_dec) if isinstance(W_dec, (int, float)) else np.asarray(W_dec, dtype=np.float32)
    )
    if mode == "add":
        return valid.astype(np.float32) * w_dec32
    if mode == "flip":
        cum_m = np.cumsum(valid, axis=-1)
        m_after = cum_m[:, :, -1:] - cum_m
        sgn = np.where((m_after & 1) == 0, np.float32(2.0), np.float32(-2.0))
        return np.where(valid, sgn, np.float32(0.0)) * w_dec32
    raise ValueError(f"unknown scan-dict mode for precomputed weights: {mode!r}")


def _sim_kv_get(
    k_arr: np.ndarray,
    v_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    decay: float | np.ndarray = 1.0,
    mode: str = "overwrite",
    precomputed_match: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    precomputed_W_dec: np.ndarray | float | None = None,
    precomputed_log_c: np.ndarray | tuple[np.ndarray, np.ndarray | None] | None = None,
    precomputed_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of v4 `(dict-lookup k v q 'none)` / `(ref (scan-dict[~] dec k v ['add|'flip]) q)`.

    Accurately matches `shrdlu.py` for `decay < 1.0` (scalar or `[B, T]` array), `mode == "overwrite"`,
    `mode == "add"`, and `mode == "flip"` (`2 * v_t - prev`).
    """
    B_s, T_s = k_arr.shape
    valid, found, s_star = precomputed_match if precomputed_match is not None else _sim_kv_match(k_arr, q_arr)
    if precomputed_weights is not None and mode in ("add", "flip"):
        v_w = np.asarray(v_arr, dtype=precomputed_weights.dtype)
        vals = (precomputed_weights @ v_w[:, :, None])[:, :, 0].astype(np.float64, copy=False)
        return np.where(found, vals, 0.0), found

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
                if precomputed_log_c is not None:
                    if isinstance(precomputed_log_c, tuple):
                        log_c, last_z = precomputed_log_c
                    else:
                        log_c = precomputed_log_c
                        d_arr = np.asarray(decay, dtype=np.float64)
                        last_z = (
                            np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
                            if bool((d_arr <= 0.0).any())
                            else None
                        )
                else:
                    d_arr = np.asarray(decay, dtype=np.float64)
                    log_c = np.cumsum(np.log(np.maximum(d_arr, 1e-30)), axis=1)
                    last_z = (
                        np.maximum.accumulate(np.where(d_arr <= 0.0, t_idx, -1), axis=1)
                        if bool((d_arr <= 0.0).any())
                        else None
                    )
                dec_f = np.exp(log_c - log_c[b_idx, s_safe])
                if last_z is not None:
                    dec_f = np.where(last_z > s_safe, 0.0, dec_f)
                vals = vals * dec_f
        return np.where(found, vals, 0.0), found

    # Compute `[B_or_1, T, T]` causal decay matrix `W[b, t, s] = prod_{u=s+1}^t decay[b, u]`
    if precomputed_W_dec is not None:
        W_dec: np.ndarray | float = precomputed_W_dec
    else:
        W_dec_pre, _ = _precompute_kv_decay(decay, T_s, mode)
        assert W_dec_pre is not None
        W_dec = W_dec_pre

    if mode == "add":
        weights = valid.astype(np.float64) * W_dec
        vals = (weights @ v_f[:, :, None])[:, :, 0]
        return np.where(found, vals, 0.0), found

    if mode == "flip":
        cum_m = np.cumsum(valid, axis=-1)
        m_after = cum_m[:, :, -1:] - cum_m
        sgn = np.where((m_after & 1) == 0, 2.0, -2.0)
        weights = np.where(valid, sgn, 0.0) * W_dec
        vals = (weights @ v_f[:, :, None])[:, :, 0]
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
        sel_u_idx = [h * D + c for _, h, c, *_ in cand_hcs]
        W_v_mat = np.stack([ly.ov[h, c, 1] for _, h, c, *_ in cand_hcs], axis=0)
        if lift_ctx is not None:
            ov_sl = lift_ctx.ov_slens_peaks(l, sel_u_idx, max_tokens=max_set, need_spectral=(V >= 64))
            v_peaks = ov_sl["v_peaks"]
            g_peaks = ov_sl["g_peaks"]
            v_specs = ov_sl["v_specs"]
            g_specs = ov_sl["g_specs"]
        else:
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
                    rw["seed_uids"], layer_taken,
                    min_r2_tr=0.35, min_r2_va=0.30, max_units=96, device=dev,
                    layer_cache=rcache, site_filter="ov",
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
            lift_ctx=lift_ctx, device=dev,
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
    struct_classes: list[dict[str, Any]] | None = None,
) -> list[_CircuitEntry]:
    """bGDN multi-slot KV (`dict-lookup`/`scan-dict`/`scan-dict~` on raw tokens or aligned upstream streams),
    `β ∈ (1,2)` reflections, effective decay `ρ_eff`, structural token-class EMAs/`since`, signed balanced
    depth counters (`scan~`/`prefix-sum`), per-channel conv lags, dynamic `α_t`, selective latch, `since`,
    and `ema` lifter (v4)."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 3:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(16, max(8, cfg.max_set_tokens))

    # Normalize optional `struct_classes` so `tids_t` is always present on `dev`
    norm_struct_classes: list[dict[str, Any]] = []
    if struct_classes:
        for sc_d in struct_classes:
            tids_t = sc_d.get("tids_t")
            if tids_t is None:
                tids_raw = sc_d.get("tok_ids")
                if tids_raw is None or len(tids_raw) == 0:
                    continue
                tids_t = torch.as_tensor(tids_raw, dtype=torch.long, device=dev)
            elif tids_t.device != dev:
                tids_t = tids_t.to(dev)
            if int(tids_t.numel()) > 0:
                norm_struct_classes.append({**sc_d, "tids_t": tids_t})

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
    kv_match_tr_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    kv_match_va_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        # Clear stream-keyed `[B, T, T]` match caches each layer to keep RAM bounded
        for _ck in [k for k in kv_match_tr_cache if k[0] == "stream"]:
            kv_match_tr_cache.pop(_ck, None)
            kv_match_va_cache.pop(_ck, None)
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
        un_l: lens.UnrolledBGDN | None = None
        if lift_ctx is not None:
            slot_ov_l = lift_ctx.bgdn_slot_ov(l)
            pair_u = lift_ctx._bgdn_unroll.get(l)
            un_l = None if pair_u is None else pair_u[0]
        elif f"L{l} attn" in base_run.resid:
            try:
                r_in_sub = base_run.resid[f"L{l} attn"][: min(vs, 8)].to(dev)
                un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                slot_ov_l = lens.bgdn_slot_to_ov_energy(un_l).detach().cpu().numpy()
            except Exception:
                slot_ov_l = None
                un_l = None

        a_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        b_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        a_struct_h: dict[int, list[tuple[str, list[int], float]]] = {}
        if ly.a_read is not None and ly.b_read is not None:
            sr_a = _sr_batch(l, ly.a_read[live_heads].astype(np.float32))
            ap_list = _extract_slens_peaks_batch(sr_a, max_tokens=max_set)
            if norm_struct_classes:
                as_pos = _detect_structural_class_batch(sr_a, norm_struct_classes, min_z=2.0, max_rep_tokens=max_set)
                as_neg = _detect_structural_class_batch(-sr_a, norm_struct_classes, min_z=2.0, max_rep_tokens=max_set)
                for idx_h, h in enumerate(live_heads):
                    hits_ah = [ht for ht in (as_pos[idx_h], as_neg[idx_h]) if ht is not None]
                    if hits_ah:
                        a_struct_h[h] = hits_ah
            del sr_a
            sr_b = _sr_batch(l, ly.b_read[live_heads].astype(np.float32))
            bp_list = _extract_slens_peaks_batch(sr_b, max_tokens=max_set)
            del sr_b
            for idx_h, h in enumerate(live_heads):
                a_peaks_h[h] = ap_list[idx_h]
                b_peaks_h[h] = bp_list[idx_h]

        W_v_layer = ly.ov[live_heads, :, 1].reshape(-1, d).astype(np.float32)
        W_qkv_layer = np.concatenate(
            [
                W_v_layer,
                ly.k[live_heads].reshape(-1, d).astype(np.float32),
                ly.q[live_heads].reshape(-1, d).astype(np.float32),
            ],
            axis=0,
        )
        up_streams = _rank_upstream_streams(
            stream_info, l, "attn", x_tr.shape,
            w_read_mat=W_qkv_layer,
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

            # Data-driven effective decay `rho_eff`: median(alpha_t * (1 - beta_t * <k_t, k_bar>^2))
            # plus lag-1/lag-2 autocorrelation decay of head OV activations on `[:vs]`!
            rho_eff_val: float | None = None
            dec_cands: list[float] = []

            def _add_dec_cand(val_raw: float) -> None:
                if len(dec_cands) >= 2:
                    return
                if not math.isfinite(val_raw) or val_raw < 0.15 or val_raw > 1.005:
                    return
                dc = round(min(0.994, max(0.20, float(val_raw))), 3)
                if all(abs(dc - ex_d) >= 0.04 for ex_d in dec_cands):
                    dec_cands.append(dc)

            if 0.15 <= a_med <= 1.005:
                _add_dec_cand(a_med)

            if un_l is not None:
                try:
                    k_h = un_l.k[:, h].detach().float().cpu().numpy()
                    k_bar = k_h.mean(axis=(0, 1))
                    kb_n = float(np.linalg.norm(k_bar))
                    if kb_n > 1e-6:
                        k_hat = k_bar / kb_n
                        cos2 = np.square(np.einsum("btd,d->bt", k_h, k_hat))
                        a_u = un_l.alpha[:, h].detach().float().cpu().numpy()
                        b_u = un_l.beta[:, h].detach().float().cpu().numpy()
                        rho_k = float(np.median(a_u * (1.0 - b_u * cos2)))
                        if math.isfinite(rho_k) and 0.15 <= rho_k <= 1.005:
                            rho_eff_val = round(min(0.994, max(0.20, rho_k)), 4)
                            _add_dec_cand(rho_k)
                except Exception:
                    pass

            if not last_only_l and T >= 3 and (rho_eff_val is None or len(dec_cands) < 2):
                ac_ests: list[float] = []
                for c_ac in unclaimed_chs:
                    yc = ov_tr_l[:, :, h * D + c_ac].astype(np.float64)
                    yc = yc - yc.mean()
                    c0 = float(np.mean(yc * yc))
                    if c0 <= 1e-10:
                        continue
                    c1 = float(np.mean(yc[:, 1:] * yc[:, :-1]))
                    c2 = float(np.mean(yc[:, 2:] * yc[:, :-2]))
                    if c1 > 1e-8 and c2 > 1e-8:
                        r_est = c2 / c1
                        if 0.15 <= r_est <= 0.999:
                            ac_ests.append(r_est)
                    elif c1 > 1e-8:
                        r_est = c1 / c0
                        if 0.15 <= r_est <= 0.999:
                            ac_ests.append(r_est)
                if ac_ests:
                    rho_ac = float(np.median(ac_ests))
                    if rho_eff_val is None:
                        rho_eff_val = round(min(0.994, max(0.20, rho_ac)), 4)
                    _add_dec_cand(rho_ac)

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
                label_override: str | None = None,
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
                gl_t = label_override if label_override else _gloss_tokens(t_clean[:3], decode_token)
                dst.append((_in_set("in", t_clean), m_tr, m_va, t_clean, [], gl_t))

            if h in a_struct_h:
                for cls_nm, rep_toks, _ in a_struct_h[h]:
                    _add_ctrl_toks(reset_cands, seen_rst, rep_toks, label_override=f"class:{cls_nm}")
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

            if lift_ctx is not None:
                ov_sl_h = lift_ctx.ov_slens_peaks(
                    l, [h * D + c for c in unclaimed_chs],
                    max_tokens=max_set, need_spectral=(V >= 64),
                    struct_classes=norm_struct_classes if norm_struct_classes else None,
                    struct_min_z=2.0,
                )
                v_peaks_h = ov_sl_h["v_peaks"]
                g_peaks_h = ov_sl_h["g_peaks"]
                v_struct_pos_h = ov_sl_h["v_struct_p"] if norm_struct_classes else [None] * len(unclaimed_chs)
                v_struct_neg_h = ov_sl_h["v_struct_m"] if norm_struct_classes else [None] * len(unclaimed_chs)
            else:
                W_v_h = np.stack([ly.ov[h, c, 1] for c in unclaimed_chs], axis=0).astype(np.float32)
                sr_vh = _sr_batch(l, W_v_h)
                v_peaks_h = _extract_slens_peaks_batch(sr_vh, max_tokens=max_set)
                v_struct_pos_h = (
                    _detect_structural_class_batch(sr_vh, norm_struct_classes, min_z=2.0, max_rep_tokens=max_set)
                    if norm_struct_classes
                    else [None] * len(unclaimed_chs)
                )
                v_struct_neg_h = (
                    _detect_structural_class_batch(-sr_vh, norm_struct_classes, min_z=2.0, max_rep_tokens=max_set)
                    if norm_struct_classes
                    else [None] * len(unclaimed_chs)
                )
                del sr_vh
                W_g_h = np.stack([ly.ov[h, c, 0] for c in unclaimed_chs], axis=0).astype(np.float32)
                sr_gh = _sr_batch(l, W_g_h)
                g_peaks_h = _extract_slens_peaks_batch(sr_gh, max_tokens=max_set)
                del sr_gh

            coupled_ov_e = slot_ov_l[h].sum(axis=0) if slot_ov_l is not None else np.ones(D, dtype=np.float64)
            B_abs_h = np.abs(ly.B[h].astype(np.float64))
            top_b_flat = np.argsort(-B_abs_h.reshape(-1))[: min(8, D * D)]
            top_qk_wires = [divmod(int(fi), D) for fi in top_b_flat.tolist() if B_abs_h.reshape(-1)[fi] > 1e-4]

            # Semantic/structural upstream discrete/boolean KV keys & queries aligned with `k_read`/`q_read`
            sem_k_streams: list[tuple[float, str, Any, np.ndarray, np.ndarray]] = []
            sem_q_streams: list[tuple[float, str, Any, np.ndarray, np.ndarray]] = []
            if top_qk_wires and up_streams:
                K_h_w = ly.k[h].astype(np.float64)
                Q_h_w = ly.q[h].astype(np.float64)
                kn_h = np.linalg.norm(K_h_w, axis=-1) + 1e-12
                qn_h = np.linalg.norm(Q_h_w, axis=-1) + 1e-12
                for sn, si in up_streams:
                    if si.get("kind") not in ("bool", "int"):
                        continue
                    wd = si.get("write_dir")
                    if wd is None:
                        continue
                    wd64 = np.asarray(wd, dtype=np.float64)
                    wd_n = float(np.linalg.norm(wd64)) + 1e-12
                    cos_k = float(np.max(np.abs(K_h_w @ wd64) / (kn_h * wd_n)))
                    cos_q = float(np.max(np.abs(Q_h_w @ wd64) / (qn_h * wd_n)))
                    if max(cos_k, cos_q) < 0.15:
                        continue
                    if si["kind"] == "bool":
                        arr_tr_s = si["bool_tr"].astype(np.int64)
                        arr_va_s = si["bool_va"].astype(np.int64)
                        ex_s: Any = ["int", sn]
                    else:
                        arr_tr_s = np.rint(si["act_tr"]).astype(np.int64)
                        arr_va_s = np.rint(si["act_va"]).astype(np.int64)
                        ex_s = sn
                    if np.unique(arr_tr_s).size < 2:
                        continue
                    if cos_k >= 0.15:
                        sem_k_streams.append((cos_k, sn, ex_s, arr_tr_s, arr_va_s))
                    if cos_q >= 0.15:
                        sem_q_streams.append((cos_q, sn, ex_s, arr_tr_s, arr_va_s))
                sem_k_streams.sort(key=lambda z: -z[0])
                sem_q_streams.sort(key=lambda z: -z[0])

            sem_kq_pairs: list[tuple[
                str, str, Any, Any,
                np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                list[str],
            ]] = []
            seen_sem_kq: set[tuple[str, str]] = set()
            for _, sn_k, ex_k_s, tr_k_s, va_k_s in sem_k_streams[:3]:
                ones_k_tr = np.ones(tr_k_s.shape, dtype=bool)
                ones_k_va = np.ones(va_k_s.shape, dtype=bool)
                if (sn_k, sn_k) not in seen_sem_kq:
                    seen_sem_kq.add((sn_k, sn_k))
                    sem_kq_pairs.append((
                        sn_k, sn_k, ex_k_s, ex_k_s,
                        tr_k_s, va_k_s, tr_k_s, va_k_s,
                        ones_k_tr, ones_k_va, ones_k_tr, ones_k_va,
                        [sn_k],
                    ))
                if k_lag_h > 0:
                    lag_tag = f"{sn_k}@-{k_lag_h}"
                    if (lag_tag, sn_k) not in seen_sem_kq:
                        seen_sem_kq.add((lag_tag, sn_k))
                        tr_ks_sh = np.zeros_like(tr_k_s)
                        va_ks_sh = np.zeros_like(va_k_s)
                        v_k_tr_sh = np.zeros(tr_k_s.shape, dtype=bool)
                        v_k_va_sh = np.zeros(va_k_s.shape, dtype=bool)
                        if k_lag_h < T:
                            tr_ks_sh[:, k_lag_h:] = tr_k_s[:, :-k_lag_h]
                            va_ks_sh[:, k_lag_h:] = va_k_s[:, :-k_lag_h]
                            v_k_tr_sh[:, k_lag_h:] = True
                            v_k_va_sh[:, k_lag_h:] = True
                        sem_kq_pairs.append((
                            lag_tag, sn_k, ["prev", ex_k_s, k_lag_h], ex_k_s,
                            tr_ks_sh, va_ks_sh, tr_k_s, va_k_s,
                            v_k_tr_sh, v_k_va_sh, ones_k_tr, ones_k_va,
                            [sn_k],
                        ))
                for _, sn_q, ex_q_s, tr_q_s, va_q_s in sem_q_streams[:2]:
                    if sn_q != sn_k and (sn_k, sn_q) not in seen_sem_kq:
                        seen_sem_kq.add((sn_k, sn_q))
                        ones_q_tr = np.ones(tr_q_s.shape, dtype=bool)
                        ones_q_va = np.ones(va_q_s.shape, dtype=bool)
                        sem_kq_pairs.append((
                            sn_k, sn_q, ex_k_s, ex_q_s,
                            tr_k_s, va_k_s, tr_q_s, va_q_s,
                            ones_k_tr, ones_k_va, ones_q_tr, ones_q_va,
                            [sn_k, sn_q],
                        ))

            # Precompute head OV targets once and run two-stage lazy vectorized scoring
            min_r2_tr_bg = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bg = 0.68 if (V is not None and V <= 32) else 0.25
            r2_screen_thr = min_r2_tr_bg - 1e-3

            Y_tr_h32 = np.ascontiguousarray(ov_tr_l[:, :, h * D : (h + 1) * D].reshape(-1, D).T, dtype=np.float32)
            y_tr_mu_h = Y_tr_h32.mean(axis=1, dtype=np.float64)
            Y_tr_c64_tmp = Y_tr_h32.astype(np.float64) - y_tr_mu_h[:, None]
            y_ss_h = np.einsum("dn,dn->d", Y_tr_c64_tmp, Y_tr_c64_tmp)
            Y_tr_c32 = np.ascontiguousarray(Y_tr_c64_tmp, dtype=np.float32)
            del Y_tr_c64_tmp
            valid_ch_mask = y_ss_h >= 1e-10
            uncl_arr = np.asarray([c for c in unclaimed_chs if bool(valid_ch_mask[c])], dtype=np.int64)
            Y_uncl_c32 = (
                np.ascontiguousarray(Y_tr_c32[uncl_arr], dtype=np.float32)
                if uncl_arr.size > 0
                else np.zeros((0, Y_tr_c32.shape[1]), dtype=np.float32)
            )
            y_ss_uncl = y_ss_h[uncl_arr] if uncl_arr.size > 0 else np.zeros(0, dtype=np.float64)

            y_tr64_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
            y_va64_cache: dict[int, np.ndarray] = {}

            def _get_y_tr64(c_id: int) -> tuple[np.ndarray, np.ndarray, float]:
                res = y_tr64_cache.get(c_id)
                if res is None:
                    a_tr_c = ov_tr_l[:, :, h * D + c_id].astype(np.float64)
                    y_f_c = a_tr_c.reshape(-1)
                    y_c_c = y_f_c - y_f_c.mean()
                    y_ss_c = float(np.dot(y_c_c, y_c_c))
                    res = (a_tr_c, y_c_c, y_ss_c)
                    y_tr64_cache[c_id] = res
                return res

            def _get_y_va64(c_id: int) -> np.ndarray:
                res = y_va64_cache.get(c_id)
                if res is None:
                    res = ov_va_l[:, :, h * D + c_id].astype(np.float64)
                    y_va64_cache[c_id] = res
                return res

            winners_h: list[dict[str, Any]] = []

            def _score_cand(
                *,
                kind: str,
                f_tr: np.ndarray,
                make_f_va: Callable[[], np.ndarray],
                make_bases_tr: Callable[[], list[np.ndarray]],
                make_expr: Callable[[], Any],
                make_gl: Callable[[], str],
                min_gain: float,
                tids: list[int],
                deps: list[str],
                stream_kind: str,
                target_ch: int | None = None,
            ) -> None:
                f_tr_e = f_tr[:, -1:] if last_only_l else f_tr
                ff = f_tr_e.reshape(-1)
                f_mu = float(ff.mean())
                fc32 = np.asarray(ff - f_mu, dtype=np.float32)
                fss32 = float(np.dot(fc32, fc32))
                if fss32 < 1e-14:
                    return
                if target_ch is not None:
                    if not bool(valid_ch_mask[target_ch]) or f"L{l} OV {h}.{target_ch}" in layer_taken:
                        return
                    dot_fy = float(np.dot(fc32, Y_tr_c32[target_ch]))
                    if (dot_fy * dot_fy) / (fss32 * float(y_ss_h[target_ch])) < r2_screen_thr:
                        return
                    pass_chs = [target_ch]
                else:
                    if uncl_arr.size == 0:
                        return
                    dots = (Y_uncl_c32 @ fc32).astype(np.float64)
                    r2_vec = (dots * dots) / (fss32 * y_ss_uncl)
                    pos_hit = np.flatnonzero(r2_vec >= r2_screen_thr)
                    if pos_hit.size == 0:
                        return
                    pass_chs = [int(uncl_arr[i]) for i in pos_hit.tolist()]

                bases_e: list[np.ndarray] | None = None
                f_va_full: np.ndarray | None = None
                f_va_e: np.ndarray | None = None
                best_ch = -1
                best_r2_tr = 0.0
                best_r2_va = 0.0
                for c_id in pass_chs:
                    if f"L{l} OV {h}.{c_id}" in layer_taken:
                        continue
                    a_tr_c, y_c_c, y_ss_c = _get_y_tr64(c_id)
                    if y_ss_c < 1e-10:
                        continue
                    r2_t = _unsigned_r2_1d(f_tr_e, y_c_c, y_ss_c)
                    if r2_t < min_r2_tr_bg or r2_t <= best_r2_tr:
                        continue
                    if bases_e is None:
                        bases_e = [(b[:, -1:] if last_only_l else b) for b in make_bases_tr()]
                    r2_b_max = 0.0
                    for b_e in bases_e:
                        r2_b = _unsigned_r2_1d(b_e, y_c_c, y_ss_c)
                        if r2_b > r2_b_max:
                            r2_b_max = r2_b
                    if r2_t < r2_b_max + min_gain:
                        continue
                    if f_va_full is None:
                        f_va_full = make_f_va()
                        f_va_e = f_va_full[:, -1:] if last_only_l else f_va_full
                    assert f_va_e is not None
                    r2_v = _heldout_r2_1d(f_tr_e, a_tr_c, f_va_e, _get_y_va64(c_id))
                    if r2_v >= min_r2_va_bg:
                        best_ch = c_id
                        best_r2_tr = r2_t
                        best_r2_va = r2_v

                if best_ch >= 0:
                    assert f_va_full is not None and f_va_e is not None
                    winners_h.append({
                        "kind": kind,
                        "expr": make_expr(),
                        "f_tr": f_tr,
                        "f_va": f_va_full,
                        "f_tr_e": f_tr_e,
                        "f_va_e": f_va_e,
                        "min_gain": min_gain,
                        "tids": tids,
                        "deps": deps,
                        "gl": make_gl(),
                        "stream_kind": stream_kind,
                        "c": best_ch,
                        "r2_tr": best_r2_tr,
                        "r2_va": best_r2_va,
                    })

            # 0. Native `β ∈ (1, 2)` Householder reflection -> `(prefix-parity pred)`!
            if b_q95 > 1.25:
                for fl_ex, fl_tr, fl_va, fl_tids, fl_deps, fl_gl in flip_cands[:4]:
                    pp_tr = _sim_prefix_parity(fl_tr)
                    _score_cand(
                        kind="bgdn-parity",
                        f_tr=pp_tr,
                        make_f_va=lambda _fl=fl_va: _sim_prefix_parity(_fl),
                        make_bases_tr=lambda _fl=fl_tr: [_fl.astype(np.float64)],
                        make_expr=lambda _ex=fl_ex: ["prefix-parity", _ex],
                        make_gl=lambda _g=fl_gl: f"prefix-parity({_g})",
                        min_gain=0.08,
                        tids=fl_tids,
                        deps=fl_deps,
                        stream_kind="bool",
                    )

            # 1. Resetting counter -> v4 `(since reset_pred)` (includes `a_read`-aligned `struct_classes`!)
            for rst_ex, rst_tr, rst_va, rst_tids, rst_deps, rst_gl in reset_cands[:6]:
                rc_tr = _sim_reset_count(rst_tr)
                _score_cand(
                    kind="bgdn-counter",
                    f_tr=rc_tr,
                    make_f_va=lambda _r=rst_va: _sim_reset_count(_r),
                    make_bases_tr=lambda _r=rst_tr: [_r.astype(np.float64)],
                    make_expr=lambda _ex=rst_ex: ["since", _ex],
                    make_gl=lambda _g=rst_gl: f"since({_g})",
                    min_gain=0.08,
                    tids=rst_tids,
                    deps=rst_deps,
                    stream_kind="int",
                )

            # 2. Upstream-driven decay scan -> v4 `(scan~ dec_c seed_stream)` across BOTH `a_med` and `rho_eff`!
            if dec_cands and up_streams:
                up_tr_list: list[tuple[str, str, np.ndarray, np.ndarray]] = []
                for sn, si in up_streams:
                    s_kind_u = str(si.get("kind", "real"))
                    s_tr_in = si["act_tr"] if s_kind_u in ("real", "int") else si["bool_tr"].astype(np.float64)
                    s_va_in = si["act_va"] if s_kind_u in ("real", "int") else si["bool_va"].astype(np.float64)
                    up_tr_list.append((sn, s_kind_u, s_tr_in, s_va_in))
                S_up_tr = np.stack([u_it[2] for u_it in up_tr_list], axis=0)
                for alpha_c in dec_cands:
                    acc_tr_batch = _sim_accum_decay(alpha_c, S_up_tr)
                    for ui_s, (sn, s_kind_u, s_tr_in, s_va_in) in enumerate(up_tr_list):
                        s_scan_ex: Any = (
                            sn if s_kind_u == "real"
                            else (["real", sn] if s_kind_u == "int" else ["if", sn, 1.0, 0.0])
                        )
                        _score_cand(
                            kind="topic-state",
                            f_tr=acc_tr_batch[ui_s],
                            make_f_va=lambda _a=alpha_c, _v=s_va_in: _sim_accum_decay(_a, _v),
                            make_bases_tr=lambda _b=s_tr_in: [_b],
                            make_expr=lambda _a=alpha_c, _ex=s_scan_ex: ["scan~", _a, _ex],
                            make_gl=lambda _a=alpha_c, _sn=sn: f"scan~({_a}, {_sn})",
                            min_gain=0.05,
                            tids=[],
                            deps=[sn],
                            stream_kind="real",
                        )

            # 3. Dynamic `α_t` boundary-triggered partial decay for dict lookup
            dyn_dec_expr: Any = 1 if a_med >= 0.94 else round(min(0.994, max(0.20, float(a_med))), 3)
            dyn_dec_deps: list[str] = []
            dec_sim_tr: float | np.ndarray = float(dyn_dec_expr)
            dec_sim_va: float | np.ndarray = float(dyn_dec_expr)
            if a_h_tr is not None and float(a_h_tr.std()) > 0.08 and reset_cands:
                rst_ex0, rst_tr0, rst_va0, _, rst_deps0, _ = reset_cands[0]
                d_lo = round(min(0.994, max(0.0, float(np.median(a_h_tr[rst_tr0])))), 3)
                d_hi = round(min(0.994, max(0.0, float(np.median(a_h_tr[~rst_tr0])))), 3)
                if abs(float(d_hi) - float(d_lo)) >= 0.12 and float(d_lo) > 0.05:
                    dyn_dec_expr = ["if", rst_ex0, d_lo, d_hi]
                    dyn_dec_deps = list(rst_deps0)
                    dec_sim_tr = np.where(rst_tr0, float(d_lo), float(d_hi))
                    dec_sim_va = np.where(rst_va0, float(d_lo), float(d_hi))

            # 4. Per-channel conv lags (`v_conv[h, c]`, `k_conv[h, c]`, `q_conv[h, c]`), latch & associative dict
            dict_mode = "flip" if b_q95 > 1.5 else ("add" if b_med < 0.35 else "overwrite")
            W_dec_tr, log_c_tr = _precompute_kv_decay(dec_sim_tr, T, dict_mode)
            kv_dec_va_box: list[tuple[np.ndarray | float | None, tuple[np.ndarray, np.ndarray | None] | None]] = []
            kv_weights_tr_cache: dict[tuple[Any, ...], np.ndarray] = {}
            kv_weights_va_cache: dict[tuple[Any, ...], np.ndarray] = {}

            def _get_kv_dec_va() -> tuple[np.ndarray | float | None, tuple[np.ndarray, np.ndarray | None] | None]:
                if not kv_dec_va_box:
                    kv_dec_va_box.append(_precompute_kv_decay(dec_sim_va, T, dict_mode))
                return kv_dec_va_box[0]

            def _get_kv_weights_tr(mk_k: tuple[Any, ...], valid_tr: np.ndarray) -> np.ndarray | None:
                if dict_mode not in ("add", "flip"):
                    return None
                wk = (mk_k, dict_mode)
                w = kv_weights_tr_cache.get(wk)
                if w is None:
                    assert W_dec_tr is not None
                    w = _precompute_kv_weights(valid_tr, W_dec_tr, dict_mode)
                    kv_weights_tr_cache[wk] = w
                return w

            def _get_kv_weights_va(mk_k: tuple[Any, ...], valid_va: np.ndarray, w_va_d: np.ndarray | float | None) -> np.ndarray | None:
                if dict_mode not in ("add", "flip"):
                    return None
                wk = (mk_k, dict_mode)
                w = kv_weights_va_cache.get(wk)
                if w is None:
                    assert w_va_d is not None
                    w = _precompute_kv_weights(valid_va, w_va_d, dict_mode)
                    kv_weights_va_cache[wk] = w
                return w

            for idx_c, c in enumerate(unclaimed_chs):
                if not bool(valid_ch_mask[c]) or float(coupled_ov_e[c]) < 1e-6:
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

                val_cands_c: list[tuple[Callable[[], Any], np.ndarray, Callable[[], np.ndarray], list[int], list[str], Callable[[], str], str]] = []
                vp_pos, vp_neg = v_peaks_h[idx_c]
                for v_toks in (vp_pos[:4], vp_neg[:4]):
                    if v_toks:
                        vm_tr = _fast_isin(v_arr_tr, v_toks, isin_lut).astype(np.float64)
                        if vm_tr.sum() >= 2 and vm_tr.sum() < vm_tr.size - 2:
                            _vm_va_box: list[np.ndarray] = []

                            def _get_vm_va(
                                _vt: list[int] = v_toks,
                                _varr: np.ndarray = v_arr_va,
                                _box: list[np.ndarray] = _vm_va_box,
                            ) -> np.ndarray:
                                if not _box:
                                    _box.append(_fast_isin(_varr, _vt, isin_lut).astype(np.float64))
                                return _box[0]

                            val_cands_c.append((
                                lambda _vs=v_stream_ex, _vt=v_toks: ["if", _in_set(_vs, _vt), 1.0, 0.0],
                                vm_tr,
                                _get_vm_va,
                                v_toks[:2],
                                [],
                                lambda _vt=v_toks[:2]: _gloss_tokens(_vt, decode_token),
                                "real",
                            ))
                wv_c = ly.ov[h, c, 1].astype(np.float64)
                wv_n = float(np.linalg.norm(wv_c)) + 1e-12
                for sn, si in up_streams:
                    wd = si.get("write_dir")
                    if wd is not None:
                        cos_v = abs(float(np.dot(wv_c, wd) / (wv_n * (float(np.linalg.norm(wd)) + 1e-12))))
                        if cos_v < 0.12:
                            continue
                    s_kind_v = str(si.get("kind", "real"))
                    sv_tr = si["act_tr"] if s_kind_v in ("real", "int") else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"] if s_kind_v in ("real", "int") else si["bool_va"].astype(np.float64)
                    val_cands_c.append((
                        lambda _sn=sn: _sn,
                        sv_tr,
                        lambda _sv=sv_va: _sv,
                        [],
                        [sn],
                        lambda _sn=sn: _sn,
                        s_kind_v,
                    ))

                use_soft_l = a_med < 0.90
                for w_ex, w_tr, w_va, w_tids, w_deps, w_gl in all_ctrl_cands[:3]:
                    for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:2]:
                        v_is_real = v_kind == "real"
                        l_tr, _ = _sim_latch_val(w_tr, vv_tr)
                        latch_sk = "real" if use_soft_l else v_kind

                        def _mk_latch_ex(
                            _w_ex: Any = w_ex,
                            _mv: Callable[[], Any] = make_v_ex,
                            _vr: bool = v_is_real,
                            _soft: bool = use_soft_l,
                        ) -> Any:
                            v_ex_r = _mv()
                            if _soft:
                                return ["latch~", ["if", _w_ex, 1.0, 0.0], v_ex_r if _vr else ["real", v_ex_r]]
                            return ["latch", _w_ex, v_ex_r, 0.0 if _vr else "'none"]

                        _score_cand(
                            kind="bgdn-latch",
                            f_tr=l_tr,
                            make_f_va=lambda _wva=w_va, _gvva=get_vv_va: _sim_latch_val(_wva, _gvva())[0],
                            make_bases_tr=lambda _vtr=vv_tr, _wtr=w_tr: [_vtr, _wtr.astype(np.float64)],
                            make_expr=_mk_latch_ex,
                            make_gl=lambda _wg=w_gl, _mvg=make_v_gl: f"latch({_wg} -> {_mvg()})",
                            min_gain=0.06,
                            tids=w_tids[:2] + v_tids[:2],
                            deps=list(dict.fromkeys(w_deps + v_deps)),
                            stream_kind=latch_sk,
                            target_ch=c,
                        )

                if top_qk_wires and val_cands_c:
                    def _emit_kv_expr(k_e: Any, q_e: Any, v_e: Any, v_kind: str) -> Any:
                        v_real_ex = v_e if v_kind == "real" else ["real", v_e]
                        if dyn_dec_expr == 1 and dict_mode == "overwrite":
                            return ["dict-lookup", k_e, v_real_ex, q_e, 0.0]
                        if dict_mode in ("add", "flip"):
                            op_d = "scan-dict" if dyn_dec_expr == 1 else "scan-dict~"
                            return ["ref", [op_d, dyn_dec_expr, k_e, v_real_ex, f"'{dict_mode}"], q_e]
                        return ["ref", ["scan-dict~", dyn_dec_expr, k_e, v_real_ex], q_e]

                    mk_key = ("tok", k_lk, q_lk)
                    if mk_key not in kv_match_tr_cache:
                        kv_match_tr_cache[mk_key] = _sim_kv_match(k_arr_tr, q_arr_tr)
                    pm_tr_kv = kv_match_tr_cache[mk_key]
                    w_tr_kv = _get_kv_weights_tr(mk_key, pm_tr_kv[0])
                    for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:2]:
                        kv_tr, _ = _sim_kv_get(
                            k_arr_tr, vv_tr, q_arr_tr,
                            decay=dec_sim_tr, mode=dict_mode, precomputed_match=pm_tr_kv,
                            precomputed_W_dec=W_dec_tr, precomputed_log_c=log_c_tr,
                            precomputed_weights=w_tr_kv,
                        )

                        def _mk_kv_va(
                            _mk: tuple[Any, ...] = mk_key,
                            _ka: np.ndarray = k_arr_va,
                            _qa: np.ndarray = q_arr_va,
                            _gvva: Callable[[], np.ndarray] = get_vv_va,
                        ) -> np.ndarray:
                            if _mk not in kv_match_va_cache:
                                kv_match_va_cache[_mk] = _sim_kv_match(_ka, _qa)
                            pm_va_kv = kv_match_va_cache[_mk]
                            w_va_d, lc_va_d = _get_kv_dec_va()
                            w_va_kv = _get_kv_weights_va(_mk, pm_va_kv[0], w_va_d)
                            return _sim_kv_get(
                                _ka, _gvva(), _qa,
                                decay=dec_sim_va, mode=dict_mode, precomputed_match=pm_va_kv,
                                precomputed_W_dec=w_va_d, precomputed_log_c=lc_va_d,
                                precomputed_weights=w_va_kv,
                            )[0]

                        _score_cand(
                            kind="bgdn-kv",
                            f_tr=kv_tr,
                            make_f_va=_mk_kv_va,
                            make_bases_tr=lambda _vtr=vv_tr: [_vtr],
                            make_expr=lambda _ke=k_ex, _qe=q_ex, _mv=make_v_ex, _vk=v_kind: _emit_kv_expr(_ke, _qe, _mv(), _vk),
                            make_gl=lambda _kl=k_lag_eff, _mvg=make_v_gl: f"dict(lag{_kl}->{_mvg()}, {dict_mode})",
                            min_gain=0.06,
                            tids=v_tids[:2],
                            deps=list(dict.fromkeys(dyn_dec_deps + v_deps)),
                            stream_kind="real",
                            target_ch=c,
                        )

                    # Semantic/structural-keyed KV on aligned discrete/bool upstream streams!
                    for (
                        sk_tag, sq_tag, sk_ex, sq_ex,
                        sk_tr, sk_va, sq_tr, sq_va,
                        sk_v_tr, sk_v_va, sq_v_tr, sq_v_va,
                        skq_deps,
                    ) in sem_kq_pairs[:4]:
                        smk_key = ("stream", sk_tag, sq_tag)
                        if smk_key not in kv_match_tr_cache:
                            kv_match_tr_cache[smk_key] = _sim_kv_match(
                                sk_tr, sq_tr, k_valid=sk_v_tr, q_valid=sq_v_tr,
                            )
                        pm_tr_s = kv_match_tr_cache[smk_key]
                        w_tr_s = _get_kv_weights_tr(smk_key, pm_tr_s[0])
                        for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:2]:
                            kv_tr_s, _ = _sim_kv_get(
                                sk_tr, vv_tr, sq_tr,
                                decay=dec_sim_tr, mode=dict_mode, precomputed_match=pm_tr_s,
                                precomputed_W_dec=W_dec_tr, precomputed_log_c=log_c_tr,
                                precomputed_weights=w_tr_s,
                            )

                            def _mk_sem_kv_va(
                                _mk: tuple[Any, ...] = smk_key,
                                _ska: np.ndarray = sk_va,
                                _sqa: np.ndarray = sq_va,
                                _skva: np.ndarray = sk_v_va,
                                _sqva: np.ndarray = sq_v_va,
                                _gvva: Callable[[], np.ndarray] = get_vv_va,
                            ) -> np.ndarray:
                                if _mk not in kv_match_va_cache:
                                    kv_match_va_cache[_mk] = _sim_kv_match(
                                        _ska, _sqa, k_valid=_skva, q_valid=_sqva,
                                    )
                                pm_va_s = kv_match_va_cache[_mk]
                                w_va_d, lc_va_d = _get_kv_dec_va()
                                w_va_s = _get_kv_weights_va(_mk, pm_va_s[0], w_va_d)
                                return _sim_kv_get(
                                    _ska, _gvva(), _sqa,
                                    decay=dec_sim_va, mode=dict_mode, precomputed_match=pm_va_s,
                                    precomputed_W_dec=w_va_d, precomputed_log_c=lc_va_d,
                                    precomputed_weights=w_va_s,
                                )[0]

                            _score_cand(
                                kind="bgdn-kv",
                                f_tr=kv_tr_s,
                                make_f_va=_mk_sem_kv_va,
                                make_bases_tr=lambda _vtr=vv_tr, _skt=sk_tr, _sqt=sq_tr: [
                                    _vtr, _skt.astype(np.float64), _sqt.astype(np.float64),
                                ],
                                make_expr=lambda _ske=sk_ex, _sqe=sq_ex, _mv=make_v_ex, _vk=v_kind: _emit_kv_expr(_ske, _sqe, _mv(), _vk),
                                make_gl=lambda _skt=sk_tag, _sqt=sq_tag, _mvg=make_v_gl: f"sem-dict({_skt}/{_sqt}->{_mvg()}, {dict_mode})",
                                min_gain=0.06,
                                tids=v_tids[:2],
                                deps=list(dict.fromkeys(dyn_dec_deps + skq_deps + v_deps)),
                                stream_kind="real",
                                target_ch=c,
                            )

            # 5. Gated & ungated EMA + structural token-class EMA/`since` across BOTH `a_med` and `rho_eff`!
            N_tr_ema = int(x_tr.size)
            if dec_cands:
                for idx_c, c in enumerate(unclaimed_chs):
                    if not bool(valid_ch_mask[c]):
                        continue
                    u_c = h * D + c
                    vp_pos, vp_neg = v_peaks_h[idx_c]
                    gp_pos, _ = g_peaks_h[idx_c]

                    v_ema_cands: list[tuple[int, list[int], str | None, np.ndarray]] = []
                    seen_ve: set[tuple[int, tuple[int, ...]]] = set()

                    def _add_ve(lk_e: int, toks_e: list[int], cls_lbl: str | None = None, *, limit: int = 6) -> None:
                        if not toks_e or lk_e not in x_tr_lags or len(v_ema_cands) >= 5:
                            return
                        tc_e = list(dict.fromkeys(int(t) for t in toks_e))[:limit]
                        key_e = (lk_e, tuple(tc_e))
                        if key_e in seen_ve:
                            return
                        vm_m = _fast_isin(x_tr_lags[lk_e], tc_e, isin_lut)
                        cnt_e = int(vm_m.sum())
                        if cnt_e < 2 or cnt_e >= N_tr_ema - 2:
                            return
                        seen_ve.add(key_e)
                        v_ema_cands.append((lk_e, tc_e, cls_lbl, vm_m))

                    # Structural token classes aligned with `W_v[h, c]` (line-length, punctuation, digits, etc.)
                    for sh_v in (v_struct_pos_h[idx_c], v_struct_neg_h[idx_c]):
                        if sh_v is not None:
                            cls_nm, rep_toks, _ = sh_v
                            _add_ve(0, rep_toks, cls_lbl=f"class:{cls_nm}", limit=max_set)
                            # Also test delimiter `(since (in? in S_class))` on `W_v`-aligned structural class
                            rep_sub = rep_toks[:max_set]
                            sm_tr_c = _fast_isin(x_tr, rep_sub, isin_lut)
                            if 2 <= int(sm_tr_c.sum()) < N_tr_ema - 2:
                                _score_cand(
                                    kind="bgdn-counter",
                                    f_tr=_sim_reset_count(sm_tr_c),
                                    make_f_va=lambda _rt=rep_sub: _sim_reset_count(_fast_isin(x_va, _rt, isin_lut)),
                                    make_bases_tr=lambda _sm=sm_tr_c: [_sm.astype(np.float64)],
                                    make_expr=lambda _rt=rep_sub: ["since", _in_set("in", _rt)],
                                    make_gl=lambda _cn=cls_nm: f"since(class:{_cn})",
                                    min_gain=0.08,
                                    tids=rep_toks[:2],
                                    deps=[],
                                    stream_kind="int",
                                    target_ch=c,
                                )

                    _add_ve(0, vp_pos[:6])
                    _add_ve(0, vp_neg[:6])
                    for lk_s in (0, 1):
                        for psgn_s in (1, -1):
                            _add_ve(lk_s, _stream_lag_toks(stream_stats, l, "ov", u_c, psgn_s, lk_s, 6))

                    if not v_ema_cands:
                        continue

                    g_ema_cands: list[tuple[list[int], np.ndarray, list[np.ndarray]]] = []
                    seen_ge: set[tuple[int, ...]] = set()

                    def _add_ge(toks_g: list[int]) -> None:
                        if not toks_g or len(g_ema_cands) >= 2:
                            return
                        tc_g = list(dict.fromkeys(int(t) for t in toks_g))[:6]
                        key_g = tuple(tc_g)
                        if key_g in seen_ge:
                            return
                        gm_m = _fast_isin(x_tr, tc_g, isin_lut)
                        cnt_g = int(gm_m.sum())
                        if cnt_g < 2 or cnt_g >= N_tr_ema - 2:
                            return
                        seen_ge.add(key_g)
                        g_ema_cands.append((tc_g, gm_m, []))

                    _add_ge(gp_pos[:6])
                    for psgn_s in (1, -1):
                        _add_ge(_stream_lag_toks(stream_stats, l, "ov", u_c, psgn_s, 0, 6))

                    # Batch Toeplitz decay across all `v_ema_cands` per `dec_ema`, hoist `_fast_isin`, defer all `va`!
                    V_ema_tr = np.stack([vm_m.astype(np.float64) for _, _, _, vm_m in v_ema_cands], axis=0)
                    ema_tr_by_dec = {
                        dec_ema: (1.0 - dec_ema) * _sim_accum_decay(dec_ema, V_ema_tr)
                        for dec_ema in dec_cands
                    }
                    for vi_e, (lk_e, v_toks, cls_lbl, vm_tr_m) in enumerate(v_ema_cands):
                        v_src_ex: Any = "in" if lk_e == 0 else ["prev", "in", lk_e]
                        vm_tr = V_ema_tr[vi_e]
                        vm_va_box: list[np.ndarray] = []

                        def _get_vm_va_e(
                            _lk: int = lk_e,
                            _vt: list[int] = v_toks,
                            _box: list[np.ndarray] = vm_va_box,
                        ) -> np.ndarray:
                            if not _box:
                                _box.append(_fast_isin(x_va_lags[_lk], _vt, isin_lut).astype(np.float64))
                            return _box[0]

                        for dec_ema in dec_cands:
                            ema_tr = ema_tr_by_dec[dec_ema][vi_e]
                            ema_va_box: list[np.ndarray] = []

                            def _get_ema_va(
                                _d: float = dec_ema,
                                _gvm: Callable[[], np.ndarray] = _get_vm_va_e,
                                _box: list[np.ndarray] = ema_va_box,
                            ) -> np.ndarray:
                                if not _box:
                                    _box.append((1.0 - _d) * _sim_accum_decay(_d, _gvm()))
                                return _box[0]

                            def _mk_ema_ex(_d: float = dec_ema, _vse: Any = v_src_ex, _vt: list[int] = v_toks) -> Any:
                                return ["ema", _d, ["if", _in_set(_vse, _vt), 1.0, 0.0]]

                            def _mk_v_gl(_cl: str | None = cls_lbl, _vt: list[int] = v_toks) -> str:
                                return _cl if _cl else _gloss_tokens(_vt[:2], decode_token)

                            _score_cand(
                                kind="bgdn-ema",
                                f_tr=ema_tr,
                                make_f_va=_get_ema_va,
                                make_bases_tr=lambda _vm=vm_tr: [_vm],
                                make_expr=_mk_ema_ex,
                                make_gl=lambda _d=dec_ema, _mvg=_mk_v_gl: f"ema({_d}, {_mvg()})",
                                min_gain=0.06,
                                tids=v_toks[:2],
                                deps=[],
                                stream_kind="real",
                                target_ch=c,
                            )
                            for g_toks, gm_tr, gm_va_box in g_ema_cands:
                                gema_tr = np.where(gm_tr, ema_tr, 0.0)
                                if int((np.abs(gema_tr) > 1e-6).sum()) < 2:
                                    continue

                                def _mk_gema_va(
                                    _gt: list[int] = g_toks,
                                    _gbox: list[np.ndarray] = gm_va_box,
                                    _geva: Callable[[], np.ndarray] = _get_ema_va,
                                ) -> np.ndarray:
                                    if not _gbox:
                                        _gbox.append(_fast_isin(x_va, _gt, isin_lut))
                                    return np.where(_gbox[0], _geva(), 0.0)

                                _score_cand(
                                    kind="bgdn-ema",
                                    f_tr=gema_tr,
                                    make_f_va=_mk_gema_va,
                                    make_bases_tr=lambda _gm=gm_tr, _vm=vm_tr, _vmm=vm_tr_m: [
                                        _gm.astype(np.float64),
                                        _vm,
                                        (_gm & _vmm).astype(np.float64),
                                    ],
                                    make_expr=lambda _gt=g_toks, _me=_mk_ema_ex: ["if", _in_set("in", _gt), _me(), 0.0],
                                    make_gl=lambda _gt=g_toks, _d=dec_ema, _mvg=_mk_v_gl: (
                                        f"if({_gloss_tokens(_gt[:2], decode_token)}, ema({_d}, {_mvg()}))"
                                    ),
                                    min_gain=0.06,
                                    tids=g_toks[:1] + v_toks[:1],
                                    deps=[],
                                    stream_kind="real",
                                    target_ch=c,
                                )

            # 6. Salience-gated & signed balanced depth counters (`(scan~ dec (cond ...))` / `(prefix-sum ...)`)
            if a_med >= 0.88 or (dec_cands and max(dec_cands) >= 0.88):
                depth_decs = [dc for dc in dec_cands if dc >= 0.80]
                if not depth_decs:
                    depth_decs = [round(min(0.994, max(0.20, float(a_med))), 3)]
                for idx_c, c in enumerate(unclaimed_chs):
                    if not bool(valid_ch_mask[c]):
                        continue
                    vp_pos, vp_neg = v_peaks_h[idx_c]
                    pn_pairs: list[tuple[list[int], list[int], str]] = []
                    seen_pn: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

                    def _add_pn(pt_raw: list[int], nt_raw: list[int], lbl: str) -> None:
                        pt_c = list(dict.fromkeys(int(t) for t in pt_raw))[:6]
                        pt_s = set(pt_c)
                        nt_c = [t for t in dict.fromkeys(int(t) for t in nt_raw) if t not in pt_s][:6]
                        if not pt_c or not nt_c:
                            return
                        pk = (tuple(pt_c), tuple(nt_c))
                        if pk in seen_pn:
                            return
                        seen_pn.add(pk)
                        pn_pairs.append((pt_c, nt_c, lbl))

                    if vp_pos and vp_neg:
                        _add_pn(vp_pos[:4], vp_neg[:4], f"{_gloss_tokens(vp_pos[:2], decode_token)}/{_gloss_tokens(vp_neg[:2], decode_token)}")
                        if len(vp_pos) > 1 or len(vp_neg) > 1:
                            _add_pn([vp_pos[0]], [vp_neg[0]], f"{_gloss_tokens(vp_pos[:1], decode_token)}/{_gloss_tokens(vp_neg[:1], decode_token)}")
                    sh_p, sh_n = v_struct_pos_h[idx_c], v_struct_neg_h[idx_c]
                    if sh_p is not None and sh_n is not None and sh_p[0] != sh_n[0]:
                        _add_pn(sh_p[1][:6], sh_n[1][:6], f"class:{sh_p[0]}/class:{sh_n[0]}")

                    for pos_t, neg_t, pn_gl in pn_pairs:
                        mp_tr = _fast_isin(x_tr, pos_t, isin_lut)
                        mn_tr = _fast_isin(x_tr, neg_t, isin_lut)
                        if int(mp_tr.sum()) < 2 or int(mn_tr.sum()) < 2 or int((mp_tr | mn_tr).sum()) >= N_tr_ema - 2:
                            continue
                        mp_tr_f = mp_tr.astype(np.float64)
                        mn_tr_f = mn_tr.astype(np.float64)
                        step_tr = mp_tr_f - mn_tr_f
                        step_va_box: list[np.ndarray] = []

                        def _get_step_va(
                            _pt: list[int] = pos_t,
                            _nt: list[int] = neg_t,
                            _box: list[np.ndarray] = step_va_box,
                        ) -> np.ndarray:
                            if not _box:
                                mp_v = _fast_isin(x_va, _pt, isin_lut).astype(np.float64)
                                mn_v = _fast_isin(x_va, _nt, isin_lut).astype(np.float64)
                                _box.append(mp_v - mn_v)
                            return _box[0]

                        if a_med >= 0.96:
                            ema_pos_1 = _sim_accum_decay(1.0, mp_tr_f)
                            ema_neg_1 = _sim_accum_decay(1.0, mn_tr_f)
                            bal_tr_1 = ema_pos_1 - ema_neg_1
                            _score_cand(
                                kind="bgdn-depth",
                                f_tr=bal_tr_1,
                                make_f_va=lambda _gsv=_get_step_va: _sim_accum_decay(1.0, _gsv()),
                                make_bases_tr=lambda _ep=ema_pos_1, _en=ema_neg_1, _st=step_tr, _mp=mp_tr_f, _mn=mn_tr_f: [
                                    _ep, _en, _st, _mp, _mn,
                                ],
                                make_expr=lambda _pt=pos_t, _nt=neg_t: [
                                    "prefix-sum",
                                    ["cond", [_in_set("in", _pt), 1], [_in_set("in", _nt), -1], ["else", 0]],
                                ],
                                make_gl=lambda _g=pn_gl: f"depth({_g})",
                                min_gain=0.06,
                                tids=pos_t[:1] + neg_t[:1],
                                deps=[],
                                stream_kind="int",
                                target_ch=c,
                            )

                        pn_stack_tr = np.stack([mp_tr_f, mn_tr_f], axis=0)
                        for dec_d in depth_decs:
                            ema_pn = _sim_accum_decay(dec_d, pn_stack_tr)
                            ema_pos = ema_pn[0]
                            ema_neg = ema_pn[1]
                            bal_tr = ema_pos - ema_neg
                            _score_cand(
                                kind="bgdn-depth",
                                f_tr=bal_tr,
                                make_f_va=lambda _d=dec_d, _gsv=_get_step_va: _sim_accum_decay(_d, _gsv()),
                                make_bases_tr=lambda _ep=ema_pos, _en=ema_neg, _st=step_tr, _mp=mp_tr_f, _mn=mn_tr_f: [
                                    _ep, _en, _st, _mp, _mn,
                                ],
                                make_expr=lambda _d=dec_d, _pt=pos_t, _nt=neg_t: [
                                    "scan~", _d,
                                    ["cond", [_in_set("in", _pt), 1.0], [_in_set("in", _nt), -1.0], ["else", 0.0]],
                                ],
                                make_gl=lambda _d=dec_d, _g=pn_gl: f"scan~({_d}, {_g})",
                                min_gain=0.06,
                                tids=pos_t[:1] + neg_t[:1],
                                deps=[],
                                stream_kind="real",
                                target_ch=c,
                            )

            winners_h.sort(key=lambda z: -z["r2_tr"])
            pending_kv: list[dict[str, Any]] = []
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
                if w_item["kind"] in ("bgdn-ema", "bgdn-depth", "bgdn-counter", "topic-state"):
                    if float((~mask_va).mean()) < 0.05 or float(mask_va.mean()) > 0.95:
                        f_tr_arr = w_item["f_tr_e"]
                        f_va_arr = w_item["f_va_e"]
                        if float(f_tr_arr.min()) < -1e-6 and float(f_tr_arr.max()) > 1e-6:
                            med_tr = float(np.median(f_tr_arr))
                            std_tr = float(np.std(f_tr_arr))
                            thr_s = 0.5 * std_tr
                            mask_tr = np.abs(f_tr_arr - med_tr) > thr_s
                            mask_va = np.abs(f_va_arr - med_tr) > thr_s
                        else:
                            q75 = float(np.quantile(f_tr_arr, 0.75))
                            mask_tr = f_tr_arr > q75
                            mask_va = f_va_arr > q75
                            if not (mask_va.any() and (~mask_va).any()):
                                q50 = float(np.median(f_tr_arr))
                                mask_tr = f_tr_arr > q50
                                mask_va = f_va_arr > q50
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
                    "bgdn-depth": "depth",
                }
                for p_it, (pol_r, tgt_r, _, mean_r) in zip(pending_kv, kv_sharps):
                    w_item = p_it["w_item"]
                    kept_units = p_it["kept_units"]
                    w_dir_n = float(np.linalg.norm(p_it["w_dir_sum"]))
                    cname = _slug_name(pref_map.get(w_item["kind"], "bgdn"), w_item["tids"][:2], decode_token, used_names)
                    gl = f"{w_item['gl']} (r2_tr={w_item['r2_tr']:.2f}, r2_va={w_item['r2_va']:.2f})"

                    s_expr = None
                    w_skind = str(w_item["stream_kind"])
                    if pol_r in ("boost", "suppress") and tgt_r and w_skind == "bool":
                        w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                        if float(w_eff) > 0.05:
                            s_expr = _score_vote_expr(
                                cname, tgt_r, float(w_eff), polarity=pol_r,
                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                            )
                            combine_rules.append((s_expr, _gloss_tokens(tgt_r[:4], decode_token)))

                    bg_metrics: dict[str, Any] = {
                        "basis": "S->R" if pol_r != "none" else "S->S",
                        "alpha_mean": round(a_mean, 4),
                        "r2_tr": round(float(w_item["r2_tr"]), 4), "r2_va": round(float(w_item["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                    }
                    if rho_eff_val is not None:
                        bg_metrics["rho_eff"] = rho_eff_val
                    entry = _CircuitEntry(
                        name=cname, kind=w_item["kind"], expr=w_item["expr"],
                        units=kept_units, layers=[l],
                        relp_score=float(scores["ov"][l, h, w_item["c"]]),
                        bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics=bg_metrics,
                        is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h if len(kept_units) == 1 else None,
                        recruited=True,
                        score_expr=s_expr,
                        notes=f"bGDN {w_item['kind']} ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, w_item["expr"], w_item["kind"], gl))
                    stream_info[cname] = {
                        "kind": w_skind,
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

    kv_match_tr_cache.clear()
    kv_match_va_cache.clear()
    return added
