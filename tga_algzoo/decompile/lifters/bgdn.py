"""bGDN convolution and multi-slot KV circuit lifters and recurrence simulators."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn.functional as F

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
    _conv_lag_unit,
    _desc_dof,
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
    _ov_unit_dof,
    _per_unit_upstream_candidates,
    _positional_desc_cands,
    _prune_participating_units,
    _prune_shadowed_cond_branches,
    _rank_ema_upstream_streams,
    _rank_upstream_streams,
    _score_cands_pos_r2,
    _shift_bool,
    _slug_name,
    _spectral_s_read_tokens_batch,
    _stream_bool_tr_cnt,
    _stream_bool_tr_f32,
    _stream_lag_toks,
    _stream_ngram_cands,
    _top_eigvecs_subspace_iter,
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
    """Exact `O(B * T)` linear scan simulation of v4 `(scan~ alpha_c val)` -> `[..., T]` float64 (zero `[T, T]` alloc!)."""
    v_f = np.asarray(v_arr, dtype=np.float64)
    T_s = int(v_f.shape[-1])
    if T_s == 0:
        return np.zeros(v_f.shape, dtype=np.float64)
    a_f = float(alpha_c)
    if abs(a_f - 1.0) < 1e-12:
        return np.cumsum(v_f, axis=-1)
    if a_f == 0.0:
        return v_f.copy()
    return np.asarray(lfilter([1.0], [1.0, -a_f], v_f, axis=-1), dtype=np.float64)


def _sim_ema_decay(alpha_c: float, v_arr: np.ndarray) -> np.ndarray:
    """Exact `O(B * T)` linear scan simulation of v4 `(ema alpha_c val)` -> `[..., T]` float64."""
    v_f = np.asarray(v_arr, dtype=np.float64)
    T_s = int(v_f.shape[-1])
    if T_s == 0:
        return np.zeros(v_f.shape, dtype=np.float64)
    a_f = float(alpha_c)
    if abs(a_f - 1.0) < 1e-12:
        return np.zeros(v_f.shape, dtype=np.float64)
    if a_f == 0.0:
        return v_f.copy()
    return np.asarray(lfilter([1.0 - a_f], [1.0, -a_f], v_f, axis=-1), dtype=np.float64)


def _sim_kv_match(
    k_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    k_valid: np.ndarray | None = None,
    q_valid: np.ndarray | None = None,
    seg_id: np.ndarray | None = None,
    need_index: bool = True,
) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray]:
    """O(B * T log T) zero-`[B, T, T]` KV match precomputation -> `(kv_index, found [B, T], s_star [B, T])`.

    When `k_valid` / `q_valid` boolean masks are supplied, validity comes directly from them
    (supporting signed/negative integer keys such as balanced depth counters); otherwise `< 0`
    is treated as `'none` (matching `_lag_arr` sentinel `-1` for non-negative token IDs).
    When `seg_id` (`[B, T]` int64, e.g. `cumsum(decay <= 0.0)`) is supplied, `(b, seg_id, key)`
    is used as the uniform sort/group key so hard resets isolate segments identically across
    all modes (`overwrite`, `add`, `flip`).
    """
    B_s, T_s = int(k_arr.shape[0]), int(k_arr.shape[1])
    found = np.zeros((B_s, T_s), dtype=bool)
    s_star = np.full((B_s, T_s), -1, dtype=np.int64)
    if B_s == 0 or T_s == 0:
        empty_idx: dict[str, Any] | None = (
            {
                "nw": 0, "nh": 0, "max_glen": 0,
                "bw_s": np.empty(0, dtype=np.int64), "sw_s": np.empty(0, dtype=np.int64),
                "is_start": np.empty(0, dtype=bool), "g_prev": np.empty(0, dtype=np.int64),
                "pos_in_g": np.empty(0, dtype=np.int64),
                "bq_hit": np.empty(0, dtype=np.int64), "tq_hit": np.empty(0, dtype=np.int64),
                "idx_hit": np.empty(0, dtype=np.int64),
                "seg_id": seg_id, "k_valid": k_valid, "q_valid": q_valid,
            }
            if need_index
            else None
        )
        return empty_idx, found, s_star

    if k_valid is not None or q_valid is not None:
        k_ok = np.ones((B_s, T_s), dtype=bool) if k_valid is None else np.asarray(k_valid, dtype=bool)
        q_ok = np.ones((B_s, T_s), dtype=bool) if q_valid is None else np.asarray(q_valid, dtype=bool)
    else:
        k_ok = k_arr >= 0
        q_ok = q_arr >= 0

    b_w, s_w = np.nonzero(k_ok)
    b_q, t_q = np.nonzero(q_ok)
    nw = int(b_w.size)
    nq = int(b_q.size)
    if nw == 0 or nq == 0:
        empty_idx = (
            {
                "nw": 0, "nh": 0, "max_glen": 0,
                "bw_s": np.empty(0, dtype=np.int64), "sw_s": np.empty(0, dtype=np.int64),
                "is_start": np.empty(0, dtype=bool), "g_prev": np.empty(0, dtype=np.int64),
                "pos_in_g": np.empty(0, dtype=np.int64),
                "bq_hit": np.empty(0, dtype=np.int64), "tq_hit": np.empty(0, dtype=np.int64),
                "idx_hit": np.empty(0, dtype=np.int64),
                "seg_id": seg_id, "k_valid": k_valid, "q_valid": q_valid,
            }
            if need_index
            else None
        )
        return empty_idx, found, s_star

    k_w = k_arr[b_w, s_w].astype(np.int64, copy=False)
    q_q = q_arr[b_q, t_q].astype(np.int64, copy=False)
    k_min = int(min(int(k_w.min()), int(q_q.min())))
    k_max = int(max(int(k_w.max()), int(q_q.max())))
    k_span = k_max - k_min + 1
    if seg_id is not None:
        seg_w = seg_id[b_w, s_w].astype(np.int64, copy=False)
        seg_q = seg_id[b_q, t_q].astype(np.int64, copy=False)
        seg_min = int(min(int(seg_w.min()), int(seg_q.min())))
        seg_max = int(max(int(seg_w.max()), int(seg_q.max())))
        seg_span = seg_max - seg_min + 1
        bseg_w = b_w.astype(np.int64) * seg_span + (seg_w - seg_min)
        bseg_q = b_q.astype(np.int64) * seg_span + (seg_q - seg_min)
        bseg_tot = B_s * seg_span
    else:
        bseg_w = b_w.astype(np.int64)
        bseg_q = b_q.astype(np.int64)
        bseg_tot = B_s

    if bseg_tot * k_span * T_s < (1 << 62):
        pair_w = bseg_w * k_span + (k_w - k_min)
        pair_q = bseg_q * k_span + (q_q - k_min)
    else:
        uniq_k = np.unique(np.concatenate([k_w, q_q]))
        uk_span = int(uniq_k.size)
        pair_w = bseg_w * uk_span + np.searchsorted(uniq_k, k_w)
        pair_q = bseg_q * uk_span + np.searchsorted(uniq_k, q_q)

    code_w = pair_w * T_s + s_w.astype(np.int64)
    code_q = pair_q * T_s + t_q.astype(np.int64)
    order_w = np.argsort(code_w, kind="quicksort")
    code_w_s = code_w[order_w]
    pw_s = pair_w[order_w]
    sw_s = s_w[order_w].astype(np.int64, copy=False)

    idx_q = np.searchsorted(code_w_s, code_q, side="right") - 1
    idx_safe = np.maximum(idx_q, 0)
    hit_q = (idx_q >= 0) & (pw_s[idx_safe] == pair_q)
    if hit_q.any():
        bq_hit = b_q[hit_q].astype(np.int64, copy=False)
        tq_hit = t_q[hit_q].astype(np.int64, copy=False)
        idx_hit = idx_q[hit_q].astype(np.int64, copy=False)
        found[bq_hit, tq_hit] = True
        s_star[bq_hit, tq_hit] = sw_s[idx_hit]
    else:
        bq_hit = np.empty(0, dtype=np.int64)
        tq_hit = np.empty(0, dtype=np.int64)
        idx_hit = np.empty(0, dtype=np.int64)

    if not need_index:
        return None, found, s_star

    bw_s = b_w[order_w].astype(np.int64, copy=False)
    is_start = np.empty(nw, dtype=bool)
    is_start[0] = True
    if nw > 1:
        is_start[1:] = pw_s[1:] != pw_s[:-1]
    g_starts = np.flatnonzero(is_start)
    g_lens = np.diff(np.append(g_starts, nw))
    max_glen = int(g_lens.max()) if g_lens.size else 0
    g_start_of = np.repeat(g_starts, g_lens)
    g_prev = g_start_of - 1
    pos_in_g = np.arange(nw, dtype=np.int64) - g_start_of
    kv_index: dict[str, Any] = {
        "nw": nw,
        "nh": int(bq_hit.size),
        "max_glen": max_glen,
        "bw_s": bw_s,
        "sw_s": sw_s,
        "is_start": is_start,
        "g_prev": g_prev,
        "pos_in_g": pos_in_g,
        "bq_hit": bq_hit,
        "tq_hit": tq_hit,
        "idx_hit": idx_hit,
        "seg_id": seg_id,
        "k_valid": k_valid,
        "q_valid": q_valid,
    }
    return kv_index, found, s_star


def _precompute_kv_decay(
    decay: float | np.ndarray,
    T_s: int,
    mode: str,
) -> tuple[None, tuple[str, Any, Any]]:
    """O(B * T) decay precomputation for `_sim_kv_get` (ZERO `[B, T, T]` allocation!)."""
    _ = mode, T_s
    is_arr_dec = isinstance(decay, np.ndarray)
    if not is_arr_dec:
        d_s = float(decay)
        if abs(d_s - 1.0) < 1e-12:
            return None, ("unit", None, None)
        if d_s == 0.0:
            return None, ("zero", None, None)
        return None, ("scalar", d_s, math.log(max(abs(d_s), 1e-300)))
    d_arr = np.asarray(decay, dtype=np.float64)
    is_zero = d_arr <= 0.0
    has_zero = bool(is_zero.any())
    log_d = np.where(is_zero, 0.0, np.log(np.maximum(d_arr, 1e-300)))
    log_c = np.cumsum(log_d, axis=1)
    seg: np.ndarray | None = np.cumsum(is_zero, axis=1, dtype=np.int64) if has_zero else None
    return None, ("array", log_c, (None, seg))


def _sim_kv_get(
    k_arr: np.ndarray,
    v_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    decay: float | np.ndarray = 1.0,
    mode: str = "overwrite",
    k_valid: np.ndarray | None = None,
    q_valid: np.ndarray | None = None,
    precomputed_match: tuple[Any, ...] | None = None,
    precomputed_W_dec: Any | None = None,
    precomputed_log_c: Any | None = None,
    precomputed_weights: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(B * T log T) simulation of v4 `(dict-lookup k v q 'none)` / `(ref (scan-dict[~] dec k v ['add|'flip]) q)`.

    Accurately matches `shrdlu.py` for `decay < 1.0` (scalar or `[B, T]` array, including `decay == 0.0`
    hard resets via uniform `(b, seg_id, key)` segmentation), `mode == "overwrite"`, `mode == "add"`,
    and `mode == "flip"` (`2 * v_t - prev`) with ZERO `[B, T, T]` allocations.
    """
    _ = precomputed_W_dec, precomputed_weights
    B_s, T_s = int(k_arr.shape[0]), int(k_arr.shape[1])
    v_f = np.asarray(v_arr, dtype=np.float64)

    # Resolve compact O(B * T) decay metadata FIRST so `seg_id` can segment `(b, seg_id, key)` uniformly
    if (
        isinstance(precomputed_log_c, tuple)
        and len(precomputed_log_c) == 3
        and isinstance(precomputed_log_c[0], str)
    ):
        dec_kind, dec_p1, dec_p2 = precomputed_log_c
    else:
        _, (dec_kind, dec_p1, dec_p2) = _precompute_kv_decay(decay, T_s, mode)

    if mode not in ("overwrite", "add", "flip"):
        raise ValueError(f"unknown scan-dict mode: {mode!r}")

    seg_eff: np.ndarray | None = dec_p2[1] if dec_kind == "array" else None

    if dec_kind == "zero":
        if precomputed_match is None:
            _, found, s_star = _sim_kv_match(
                k_arr, q_arr, k_valid=k_valid, q_valid=q_valid, need_index=False,
            )
        elif len(precomputed_match) == 2:
            found, s_star = precomputed_match[0], precomputed_match[1]
        else:
            found, s_star = precomputed_match[1], precomputed_match[2]
        t_idx = np.arange(T_s, dtype=np.int64)[None, :]
        found_z = found & (s_star == t_idx)
        scale_z = 2.0 if mode == "flip" else 1.0
        return np.where(found_z, scale_z * v_f, 0.0), found_z

    if mode == "overwrite":
        if precomputed_match is None:
            _, found, s_star = _sim_kv_match(
                k_arr, q_arr, k_valid=k_valid, q_valid=q_valid, seg_id=seg_eff, need_index=False,
            )
        elif len(precomputed_match) == 2:
            found, s_star = precomputed_match[0], precomputed_match[1]
            if seg_eff is not None:
                b_idx_0 = np.arange(B_s, dtype=np.int64)[:, None]
                found = found & (seg_eff == seg_eff[b_idx_0, np.maximum(s_star, 0)])
        else:
            kv_idx_ow, found, s_star = precomputed_match[0], precomputed_match[1], precomputed_match[2]
            if seg_eff is not None and not (isinstance(kv_idx_ow, dict) and kv_idx_ow.get("seg_id") is seg_eff):
                b_idx_0 = np.arange(B_s, dtype=np.int64)[:, None]
                found = found & (seg_eff == seg_eff[b_idx_0, np.maximum(s_star, 0)])

        s_safe = np.maximum(s_star, 0)
        b_idx = np.arange(B_s, dtype=np.int64)[:, None]
        vals = v_f[b_idx, s_safe]
        if dec_kind == "scalar":
            t_idx = np.arange(T_s, dtype=np.int64)[None, :]
            d_s = float(dec_p1)
            vals = vals * (d_s ** np.maximum(0, t_idx - s_safe))
        elif dec_kind == "array":
            log_c = dec_p1
            dec_f = np.exp(np.clip(log_c - log_c[b_idx, s_safe], -700.0, 700.0))
            vals = vals * dec_f
        return np.where(found, vals, 0.0), found

    # `mode in ("add", "flip")`: ensure `kv_index` matches `seg_eff` (`(b, seg_id, key)` grouping!)
    if precomputed_match is None:
        kv_index, found, s_star = _sim_kv_match(
            k_arr, q_arr, k_valid=k_valid, q_valid=q_valid, seg_id=seg_eff, need_index=True,
        )
    elif len(precomputed_match) == 2:
        kv_index = None
        found, s_star = precomputed_match[0], precomputed_match[1]
    else:
        kv_index, found, s_star = precomputed_match[0], precomputed_match[1], precomputed_match[2]

    need_rebuild = (
        not isinstance(kv_index, dict)
        or (seg_eff is not None and kv_index.get("seg_id") is not seg_eff)
        or (seg_eff is None and kv_index.get("seg_id") is not None)
    )
    if need_rebuild:
        kv_v = k_valid if k_valid is not None else (kv_index.get("k_valid") if isinstance(kv_index, dict) else None)
        qv_v = q_valid if q_valid is not None else (kv_index.get("q_valid") if isinstance(kv_index, dict) else None)
        kv_index, found, s_star = _sim_kv_match(
            k_arr, q_arr, k_valid=kv_v, q_valid=qv_v, seg_id=seg_eff, need_index=True,
        )
    assert isinstance(kv_index, dict)

    out = np.zeros((B_s, T_s), dtype=np.float64)
    nw = int(kv_index["nw"])
    nh = int(kv_index["nh"])
    if nw == 0 or nh == 0:
        return out, found

    bw_s: np.ndarray = kv_index["bw_s"]
    sw_s: np.ndarray = kv_index["sw_s"]
    bq_hit: np.ndarray = kv_index["bq_hit"]
    tq_hit: np.ndarray = kv_index["tq_hit"]
    idx_hit: np.ndarray = kv_index["idx_hit"]
    v_w = v_f[bw_s, sw_s]

    if dec_kind == "unit":
        g_prev: np.ndarray = kv_index["g_prev"]
        has_prev = g_prev >= 0
        gp_safe = np.maximum(g_prev, 0)
        if mode == "add":
            cs = np.cumsum(v_w)
            S_val = cs - np.where(has_prev, cs[gp_safe], 0.0)
        else:
            pos_in_g: np.ndarray = kv_index["pos_in_g"]
            alt = np.where((pos_in_g & 1) == 0, 1.0, -1.0)
            cs = np.cumsum(alt * v_w)
            S_val = 2.0 * alt * (cs - np.where(has_prev, cs[gp_safe], 0.0))
        out[bq_hit, tq_hit] = S_val[idx_hit]
        return out, found

    # General O(Nw * log(max_glen)) segmented Hillis-Steele affine scan (overflow-free, seg-isolated!)
    is_start: np.ndarray = kv_index["is_start"]
    max_glen = int(kv_index["max_glen"])
    a_scan = np.zeros(nw, dtype=np.float64)
    idx_ns = np.flatnonzero(~is_start)
    if idx_ns.size > 0:
        if dec_kind == "scalar":
            log_d = float(dec_p2)
            dt_step = (sw_s[idx_ns] - sw_s[idx_ns - 1]).astype(np.float64)
            ratio = np.exp(np.clip(dt_step * log_d, -700.0, 700.0))
        else:
            log_c = dec_p1
            b_ns = bw_s[idx_ns]
            s_cur = sw_s[idx_ns]
            s_prv = sw_s[idx_ns - 1]
            ratio = np.exp(np.clip(log_c[b_ns, s_cur] - log_c[b_ns, s_prv], -700.0, 700.0))
        a_scan[idx_ns] = -ratio if mode == "flip" else ratio

    b_scan = (2.0 * v_w) if mode == "flip" else v_w.copy()
    stride = 1
    while stride < max_glen:
        b_scan[stride:] = a_scan[stride:] * b_scan[:-stride] + b_scan[stride:]
        a_scan[stride:] = a_scan[stride:] * a_scan[:-stride]
        stride <<= 1

    s_hit = sw_s[idx_hit]
    if dec_kind == "scalar":
        log_d = float(dec_p2)
        q_fac = np.exp(np.clip((tq_hit - s_hit).astype(np.float64) * log_d, -700.0, 700.0))
    else:
        log_c = dec_p1
        q_fac = np.exp(np.clip(log_c[bq_hit, tq_hit] - log_c[bq_hit, s_hit], -700.0, 700.0))
    out[bq_hit, tq_hit] = b_scan[idx_hit] * q_fac
    return out, found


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

    n_lags = min(4, T)
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    pos_cands_tr = _positional_desc_cands(x_tr.shape, can_cur_pos=can_cur_pos, use_ape=bool(lst.pos_embed))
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
            top_k_per_unit=32, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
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

                # NoPE / APE positional & BOS detectors (`(= (cur-pos) 0)`, `(< (cur-pos) k)`) — kept as np.bool_!
                for p_desc, p_mask, p_tag in pos_cands_tr:
                    cands_desc.append((p_desc, p_mask, p_tag, [], [], 0.0))

                zero_masks: list[tuple[list[int], np.ndarray, float]] = []
                for ts0 in sets_by_lag[0][:4]:
                    m0_tr = _fast_isin(x_tr_lags[0], ts0, isin_lut)
                    n_m0 = int(m0_tr.sum())
                    if n_m0 <= 0 or n_m0 >= N_tr:
                        continue
                    r2_0 = _bin_pos_r2(n_m0, float(y_c[m0_tr.reshape(-1)].sum()), N_tr, y_ss)
                    zero_masks.append((ts0, m0_tr, r2_0))
                    cands_desc.append((("tok", 0, tuple(ts0)), m0_tr, "ov-pred", ts0, [], 0.0))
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
                        cands_desc.append((("tok", lk, tuple(ts)), m_tr, "shift-pred", ts, [], r2_lag0_best + 0.03))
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
                                desc_c = _canon_comm_desc("and", ("tok", lk, tuple(ts_t)), ("tok", 0, tuple(ts_0)))
                            cands_desc.append((desc_c, mc_tr, "gated-bigram", ts_t[:2] + ts_0[:2], [], max(r2_t, r2_0) + 0.06))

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
                            cands_desc.append((("ngram", pat3), m012, "ngram-3", list(pat3), [], max(r2_12, zero_masks[0][2]) + 0.06))
                            if K >= 4 and T >= 4 and n_lags >= 4:
                                sets_3 = sets_by_lag.get(3, [])
                                if sets_3:
                                    m3_top = x_tr_lags[3] == sets_3[0][0]
                                    m0123 = m012 & m3_top
                                    r2_012 = _bin_pos_r2(int(m012.sum()), float(y_c[m012.reshape(-1)].sum()), N_tr, y_ss)
                                    if int(m0123.sum()) >= 2:
                                        pat4 = (int(sets_3[0][0]), *pat3)
                                        cands_desc.append((("ngram", pat4), m0123, "ngram-4", list(pat4[:3]), [], r2_012 + 0.05))
                        if w_abs[1] >= 0.15 * w_tot and w_abs[2] >= 0.15 * w_tot:
                            m1_tr = _fast_isin(x_tr_lags[1], sets_1[0], isin_lut)
                            m2_tr = _fast_isin(x_tr_lags[2], sets_2[0], isin_lut)
                            r2_1 = _bin_pos_r2(int(m1_tr.sum()), float(y_c[m1_tr.reshape(-1)].sum()), N_tr, y_ss)
                            r2_2 = _bin_pos_r2(int(m2_tr.sum()), float(y_c[m2_tr.reshape(-1)].sum()), N_tr, y_ss)
                            if int((m1_tr & m2_tr).sum()) >= 2:
                                desc_a = _canon_comm_desc("and", ("tok", 2, tuple(sets_2[0])), ("tok", 1, tuple(sets_1[0])))
                                cands_desc.append((desc_a, m1_tr & m2_tr, "multilag-and", sets_2[0][:2] + sets_1[0][:2], [], max(r2_1, r2_2) + 0.06))
                            if (m1_tr | m2_tr).any():
                                desc_o = _canon_comm_desc("or", ("tok", 1, tuple(sets_1[0])), ("tok", 2, tuple(sets_2[0])))
                                cands_desc.append((desc_o, m1_tr | m2_tr, "multilag-or", sets_1[0][:2] + sets_2[0][:2], [], r2_lag0_best + 0.03))

                if w_abs[0] >= 0.15 * w_tot and len(w_abs) > 1 and w_abs[1] >= 0.15 * w_tot and zero_masks and lag_masks.get(1):
                    ts_1, m1_tr, _ = lag_masks[1][0]
                    ts_0, m0_tr, _ = zero_masks[0]
                    desc_w = _canon_comm_desc("or", ("tok", 0, tuple(ts_0)), ("tok", 1, tuple(ts_1)))
                    cands_desc.append((desc_w, m0_tr | m1_tr, "window-or", ts_0[:2] + ts_1[:2], [], r2_lag0_best + 0.03))

                # Mined n-gram & skip-bigram triggers + greedy union of up to 4 co-firing n-grams
                ng_cands_ov = _stream_ngram_cands(stream_stats, l, "ov", u, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
                for desc_ng, m_ng, tids_ng in ng_cands_ov:
                    cands_desc.append((desc_ng, m_ng, "stream-ngram", tids_ng[:3], [], 0.0))
                for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_ov, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                    cands_desc.append((u_desc, u_mask, "stream-ngram-or", u_tids[:3], [], u_req))

                # Top-10 highest-scoring upstream streams (from GPU top-32 search) kept as np.bool_ (zero float64 copies!)
                up_pool_u: list[tuple[str, dict[str, Any], float, np.ndarray, tuple[Any, ...]]] = []
                for sn, sinfo, sc_up in up_per_unit[idx_u][:10]:
                    if sc_up < 0.08:
                        continue
                    if _stream_bool_tr_cnt(sinfo) >= 2:
                        d0_s = ("seed", 0, sn, sinfo["kind"] == "bool")
                        up_pool_u.append((sn, sinfo, sc_up, sinfo["bool_tr"], d0_s))
                if up_pool_u:
                    r2_up_all = _score_cands_pos_r2(y_c, y_ss, [u_p[3] for u_p in up_pool_u])
                    for ui_p, (sn, sinfo, sc_up, sb0_tr, d0_s) in enumerate(up_pool_u):
                        cands_desc.append((d0_s, sb0_tr, "up-rep", [], [sn], 0.0))
                    top_up_idx = sorted(range(len(up_pool_u)), key=lambda i: (-float(r2_up_all[i]), -up_pool_u[i][2]))[:6]
                    for rank_a, ia in enumerate(top_up_idx):
                        sn_a, si_a, _, ma_b, d_a = up_pool_u[ia]
                        r2_a = float(r2_up_all[ia])
                        # Upstream x lag-0 token conjunction
                        for ts_0, m0_tr, r2_0 in zero_masks[:2]:
                            mc0 = ma_b & m0_tr
                            if int(mc0.sum()) >= 2:
                                cands_desc.append((_canon_comm_desc("and", d_a, ("tok", 0, tuple(ts_0))), mc0, "up-rep-gated", ts_0[:2], [sn_a], max(r2_a, r2_0) + 0.06))
                        # Lag-1 token x upstream conjunction (`(and (in? (prev in 1) ...) s_up)`)
                        for ts_1, m1_tr, r2_1 in lag_masks.get(1, [])[:2]:
                            mc1 = m1_tr & ma_b
                            if int(mc1.sum()) >= 2:
                                cands_desc.append((_canon_comm_desc("and", ("tok", 1, tuple(ts_1)), d_a), mc1, "lag1-up-conj", ts_1[:2], [sn_a], max(r2_1, r2_a) + 0.06))
                        # Conditioned lag-1 token mining for top-2 upstream streams (catches frequent lag-1 tokens like "the"!)
                        if rank_a < 2 and 1 in x_tr_lags and _stream_bool_tr_cnt(si_a) >= 4:
                            cond_t1 = _top_firing_tokens(np.where(ma_b, a_tr_p, 0.0), x_tr_lags[1], max_tokens=4, pos_map=pos_maps_lags[1])
                            if cond_t1:
                                m_ct1 = _fast_isin(x_tr_lags[1], cond_t1[:2], isin_lut)
                                mc_ct1 = m_ct1 & ma_b
                                if int(mc_ct1.sum()) >= 2 and not np.array_equal(mc_ct1, ma_b):
                                    r2_ct1 = _bin_pos_r2(int(m_ct1.sum()), float(y_c[m_ct1.reshape(-1)].sum()), N_tr, y_ss)
                                    cands_desc.append((_canon_comm_desc("and", ("tok", 1, tuple(cond_t1[:2])), d_a), mc_ct1, "lag1-up-conj", cond_t1[:2], [sn_a], max(r2_ct1, r2_a) + 0.06))
                        # 2-stream conjunctions `(and s1 s2)` among top-6 upstream streams (canonicalized!)
                        for ib in top_up_idx[rank_a + 1 :]:
                            sn_b, si_b, _, _, d_b = up_pool_u[ib]
                            mc_ab = ma_b & si_b["bool_tr"]
                            if int(mc_ab.sum()) >= 2 and not np.array_equal(mc_ab, ma_b):
                                r2_b = float(r2_up_all[ib])
                                cands_desc.append((_canon_comm_desc("and", d_a, d_b), mc_ab, "up-2stream-conj", [], [sn_a, sn_b], max(r2_a, r2_b) + 0.06))
                        # Shifted upstream `prev(s_up, tau)` + shifted x lag-0
                        lag_sh = tau_nz if tau_nz > 0 else (1 if T >= 2 else 0)
                        if lag_sh > 0 and rank_a < 4:
                            sb_tr_b = _shift_bool(ma_b, lag_sh)
                            n_sh = int(np.count_nonzero(sb_tr_b))
                            if n_sh >= 2:
                                sh_desc = ("seed", lag_sh, sn_a, si_a["kind"] == "bool")
                                r2_sh = _bin_pos_r2(n_sh, float(y_c[sb_tr_b.reshape(-1)].sum()), N_tr, y_ss)
                                cands_desc.append((sh_desc, sb_tr_b, "shift-rep", [], [sn_a], 0.0))
                                for ts_0, m0_tr, r2_0 in zero_masks[:2]:
                                    mc_tr = sb_tr_b & m0_tr
                                    if int(mc_tr.sum()) >= 2:
                                        desc_rg = _canon_comm_desc("and", sh_desc, ("tok", 0, tuple(ts_0)))
                                        cands_desc.append((desc_rg, mc_tr, "shift-rep-gated", ts_0[:2], [sn_a], max(r2_sh, r2_0) + 0.06))

                if not cands_desc:
                    continue

                r2_arr = _score_cands_pos_r2(y_c, y_ss, [c_item[1] for c_item in cands_desc])

                # Multi-branch per-unit union (`or`) when 2..4 complementary high-precision branches explain one OV unit!
                or_pool_ov = [
                    (cands_desc[ci_k][0], cands_desc[ci_k][1], cands_desc[ci_k][3], cands_desc[ci_k][4], float(r2_arr[ci_k]))
                    for ci_k in range(len(cands_desc))
                    if float(r2_arr[ci_k]) >= 0.05 and cands_desc[ci_k][0][0] != "or"
                ]
                or_unions_ov = _greedy_multibranch_or_cands(or_pool_ov, y_c, y_ss, N_tr, max_branches=4, min_branch_r2=0.05, min_gain=0.05)
                if or_unions_ov:
                    seen_cd_ov = {c_item[0] for c_item in cands_desc}
                    extra_arrs: list[np.ndarray] = []
                    for u_desc, u_f, u_tids, u_deps, u_req in or_unions_ov:
                        if u_desc not in seen_cd_ov:
                            seen_cd_ov.add(u_desc)
                            cands_desc.append((u_desc, u_f, "multi-branch", u_tids, u_deps, u_req))
                            extra_arrs.append(u_f)
                    if extra_arrs:
                        r2_extra = _score_cands_pos_r2(y_c, y_ss, extra_arrs)
                        r2_arr = np.concatenate([r2_arr, r2_extra], axis=0)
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
                desc_b, f_tr_raw_b, sub_tag, slug_tids, dep_streams, _ = cands_desc[best_idx]
                f_tr_b = f_tr_raw_b.astype(np.float64) if f_tr_raw_b.dtype == np.bool_ else f_tr_raw_b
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

            # Bipolar unification: decide bipolar vs monopolar strictly on train `r2_tr`;
            # held-out `r2_va` is checked ONCE as the final gate in the emission loop!
            emitted_bipolar = False
            if 1 in pole_wins and -1 in pole_wins:
                pw_p, pw_n = pole_wins[1], pole_wins[-1]
                mp_tr_raw, mn_tr_raw = pw_p["f_tr"] > 0.5, pw_n["f_tr"] > 0.5
                kept_bp_ov = _prune_shadowed_cond_branches(
                    [pw_p["desc"], pw_n["desc"]],
                    [mp_tr_raw, mn_tr_raw],
                    x_tr_lags=x_tr_lags,
                    isin_lut=isin_lut,
                )
                if len(kept_bp_ov) == 2:
                    desc_p_c, mp_tr = kept_bp_ov[0][1], kept_bp_ov[0][2]
                    desc_n_c, mn_tr = kept_bp_ov[1][1], kept_bp_ov[1][2]
                    fp_tr_c = pw_p["f_tr"] if desc_p_c == pw_p["desc"] else mp_tr.astype(np.float64)
                    fn_tr_c = pw_n["f_tr"] if desc_n_c == pw_n["desc"] else mn_tr.astype(np.float64)
                    r2t_p = _heldout_r2_1d(fp_tr_c, pw_p["a_tr"], fp_tr_c, pw_p["a_tr"])
                    r2t_n = _heldout_r2_1d(fn_tr_c, pw_n["a_tr"], fn_tr_c, pw_n["a_tr"])
                    if r2t_p >= 0.15 and r2t_n >= 0.15:
                        enum_tr = np.where(mp_tr, 1, np.where(mn_tr, 2, 0)).astype(np.int64)
                        oh_tr = np.stack([(enum_tr == 1).astype(np.float64), (enum_tr == 2).astype(np.float64)], axis=-1)
                        r2_bi_tr = _heldout_r2_multi(oh_tr, a_tr_raw, oh_tr, a_tr_raw)
                        if r2_bi_tr >= max(r2t_p, r2t_n, 0.22):
                            raw_bipolar_ov.append({
                                "l": l, "h": h, "c": c, "u": u, "sc": sc_u,
                                "base_uid": f"L{l} OV {h}.{c}",
                                "desc_p": desc_p_c, "desc_n": desc_n_c,
                                "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                                "slug_tids": pw_p["slug_tids"][:2] + pw_n["slug_tids"][:2],
                                "enum_tr": enum_tr,
                                "oh_tr": oh_tr,
                                "r2_tr": r2_bi_tr,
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

        # Emit unified bipolar OV `(cond ...)` circuits first (sorted strictly by train `r2_tr`, single held-out `r2_va` gate!)
        for bp in sorted(raw_bipolar_ov, key=lambda z: -z["r2_tr"]):
            if bp["base_uid"] in layer_taken:
                continue
            ex_bp: Any = [
                "cond",
                [_materialize_bool_desc(bp["desc_p"], _in_set, _tlit), 1],
                [_materialize_bool_desc(bp["desc_n"], _in_set, _tlit), 2],
                ["else", 0],
            ]
            kept_units = [bp["base_uid"]]
            b_dof = _unit_dof_by_name(lst, bp["base_uid"])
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
            gl = f"bipolar OV ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={r2_bi_va:.2f})"
            wv = ly.ov[bp["h"], bp["c"], 2].astype(np.float64)
            w_n = float(np.linalg.norm(wv))
            entry = _CircuitEntry(
                name=cname, kind="bgdn-bipolar", expr=ex_bp,
                units=kept_units, layers=[l],
                relp_score=float(bp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(r2_bi_va, 4), "n_units": 1, "bipolar": True},
                is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=bp["h"],
                notes=f"[S->S] bipolar bGDN OV: {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_bp, "bgdn-bipolar", gl))
            stream_info[cname] = {
                "kind": "int", "domain": 3,
                "act_tr": bp["enum_tr"].astype(np.float64), "act_va": enum_va.astype(np.float64),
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

            is_gated_c = False
            tiered_ex: Any | None = None
            tiered_dom: int | None = None
            r2_va: float | None = None
            cl_cont_cands = [(sn, si) for sn, si, sc_u2 in up_per_unit[cl["idx_u"]] if si.get("kind") == "real" and sc_u2 >= 0.12]
            if not cl_cont_cands:
                cl_cont_cands = cont_up_streams
            gated_up = _find_best_gated_cont_upgrade(
                cl["desc"], cl["f_tr"], cl["f_va"], cl["a_tr"], cl["a_va"],
                float(cl["r2_tr"]), 0.0, cl_cont_cands,
                b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06, min_r2_va=None,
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
                is_pos_c = cl["desc"][0] in ("pos_eq", "pos_lt")
                ckind_c = "bgdn-pos" if is_pos_c else ("bgdn-gated" if is_gated_c else ("bgdn-tiered" if tiered_dom is not None else "bgdn-conv"))
                pref_c = cl["sub_tag"] if is_pos_c else ("gated" if is_gated_c else ("tier" if tiered_dom is not None else f"conv{cl['tau_nz']}"))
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
        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

    return added


def _extract_head_reset_triggers(
    a_h_tr: np.ndarray | None,
    b_h_tr: np.ndarray | None,
    a_peaks: tuple[list[int], list[int]] | None,
    b_peaks: tuple[list[int], list[int]] | None,
    x_tr: np.ndarray,
    pos_map_0: dict[int, np.ndarray],
    isin_lut: np.ndarray,
    *,
    max_tokens: int = 12,
) -> list[tuple[str, list[int], np.ndarray]]:
    """Extract head-shared bGDN state-reset / boundary trigger token sets strictly from `a_read`/`b_read` S-lens peaks.

    Fires on heads where:
      - `alpha_t` drops sharply (`min_alpha < 0.35`, `median_alpha > 0.75`), or
      - `beta_t` spikes sparsely on boundary tokens (`0.01 <= frac <= 0.30`).
    Uses ZERO tokenizer string predicates; prunes candidate S-lens peaks directly against `-alpha_t` / `beta_t`.
    """
    out: list[tuple[str, list[int], np.ndarray]] = []
    seen_sets: set[tuple[int, ...]] = set()
    N_tot = int(x_tr.size)
    if N_tot < 8:
        return out

    # 1. Sharp `alpha_t` drop trigger (`min_alpha < 0.35`, `median_alpha > 0.75`) via `a_read` S-lens peaks
    if a_h_tr is not None and a_peaks is not None:
        a_min = float(a_h_tr.min())
        a_med = float(np.median(a_h_tr))
        if a_min < 0.35 and a_med > 0.75:
            y_a = (-a_h_tr).reshape(-1).astype(np.float64)
            y_ac = y_a - y_a.mean()
            y_ass = float(np.dot(y_ac, y_ac))
            if y_ass > 1e-10:
                a_pos_pk, a_neg_pk = a_peaks
                cand_a = list(dict.fromkeys([*a_pos_pk[:max_tokens], *a_neg_pk[: max(4, max_tokens // 2)]]))
                pruned_a = _greedy_prune_tokens(
                    cand_a, pos_map_0, y_ac, y_ass,
                    max_tokens=max_tokens, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                )
                if pruned_a:
                    m_a = _fast_isin(x_tr, pruned_a, isin_lut)
                    cnt_a = int(m_a.sum())
                    frac_a = cnt_a / float(N_tot)
                    if cnt_a >= 2 and (0.005 <= frac_a <= 0.35) and (~m_a).any():
                        if float(a_h_tr[m_a].mean()) < float(a_h_tr[~m_a].mean()) - 0.10:
                            tk = tuple(pruned_a)
                            if tk not in seen_sets:
                                seen_sets.add(tk)
                                out.append(("alpha-reset", pruned_a, m_a))

    # 2. Sparse `beta_t` boundary spike trigger (`0.01 <= frac <= 0.30`) via `b_read` S-lens peaks
    if b_h_tr is not None and b_peaks is not None:
        b_med = float(np.median(b_h_tr))
        b_q90 = float(np.quantile(b_h_tr, 0.90))
        b_thr = max(b_med + 0.35, b_q90)
        spike_frac = float((b_h_tr > b_thr).mean()) if float(b_h_tr.max()) > b_med + 0.25 else 0.0
        b_pos_pk, b_neg_pk = b_peaks
        if b_pos_pk and (spike_frac >= 0.005 or float(b_h_tr.std()) > 0.08):
            y_b = b_h_tr.reshape(-1).astype(np.float64)
            y_bc = y_b - y_b.mean()
            y_bss = float(np.dot(y_bc, y_bc))
            if y_bss > 1e-10:
                cand_b = list(dict.fromkeys([*b_pos_pk[:max_tokens], *b_neg_pk[: max(4, max_tokens // 2)]]))
                pruned_b = _greedy_prune_tokens(
                    cand_b, pos_map_0, y_bc, y_bss,
                    max_tokens=max_tokens, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                )
                if pruned_b:
                    m_b = _fast_isin(x_tr, pruned_b, isin_lut)
                    cnt_b = int(m_b.sum())
                    frac_b = cnt_b / float(N_tot)
                    if cnt_b >= 2 and (0.01 <= frac_b <= 0.30) and (~m_b).any():
                        if float(b_h_tr[m_b].mean()) > float(b_h_tr[~m_b].mean()) + 0.15:
                            tk = tuple(pruned_b)
                            if tk not in seen_sets:
                                seen_sets.add(tk)
                                out.append(("beta-spike", pruned_b, m_b))
    return out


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
            return rs_lenses.r_write_dvec(li, site, v_d, W_U_dt)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(min(4, T))}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(min(4, T))}
    pos_maps_lags = {
        k: (
            lift_ctx.lag_pos_map(k)
            if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None)
            else _build_token_index(arr)
        )
        for k, arr in x_tr_lags.items()
    }
    pos_map_0 = pos_maps_lags[0]
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    # Hoist `x_tr`-only document-frequency index ONCE outside layer/head/channel loops!
    doc_tok_idx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if lift_ctx is not None:
        doc_tok_idx = lift_ctx.doc_token_index()
    elif vs >= 4 and x_tr.size > 0:
        _max_tid_tr = int(x_tr.max()) + 1
        if _max_tid_tr > 0:
            _b_rep = np.broadcast_to(np.arange(vs, dtype=np.int64)[:, None], x_tr.shape).reshape(-1)
            _xf = x_tr.reshape(-1)
            _vf = _xf >= 0
            if _vf.any():
                _pairs = np.unique(_b_rep[_vf] * _max_tid_tr + _xf[_vf])
                _p_docs = _pairs // _max_tid_tr
                _p_toks = _pairs % _max_tid_tr
                _u_dt, _inv_dt, _n_docs_dt = np.unique(_p_toks, return_inverse=True, return_counts=True)
                _keep_dt = (_n_docs_dt >= 2) & (_n_docs_dt <= max(2, int(0.80 * vs)))
                _u_k = _u_dt[_keep_dt]
                _n_docs_k = _n_docs_dt[_keep_dt].astype(np.float64)
                doc_tok_idx = (_p_docs, _u_dt, _inv_dt, _n_docs_dt, _keep_dt, _u_k, _n_docs_k, 1.0 / np.sqrt(np.maximum(_n_docs_k, 1.0)))
    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    pos_cands_tr_kv = _positional_desc_cands(x_tr.shape, can_cur_pos=can_cur_pos, use_ape=bool(lst.pos_embed))
    kv_match_tr_cache: dict[tuple[Any, ...], tuple[dict[str, Any] | None, np.ndarray, np.ndarray]] = {}
    kv_match_va_cache: dict[tuple[Any, ...], tuple[dict[str, Any] | None, np.ndarray, np.ndarray]] = {}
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

        # [A3a] Pre-peel any remaining BOS-dedicated bGDN OV channels (`E[t=0]/E[t>=1] >= 25`, held-out `r2_va >= 0.70`)
        if (not last_only_l) and lst.causal and can_cur_pos and T >= 2:
            from .mlp import _lift_bos_anchor_banks
            bos_ov_added = _lift_bos_anchor_banks(
                lst, base_run, x_tr, x_va,
                dev=dev, dt=dt, cfg=cfg, scores=scores,
                W_U_dt=W_U_dt, rs_lenses=rs_lenses,
                layer_range=(l, l + 1),
                claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
                lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
                stream_info=stream_info, stream_exprs=stream_exprs,
                combine_rules=combine_rules, circuits=circuits, used_names=used_names,
                rho_out_tr=rho_out_tr, sites=("attn",),
                decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
                val_kl_on_off=val_kl_on_off, layer_act_cpu=_act_cpu, r_write_dvec=r_write_dvec,
            )
            added.extend(bos_ov_added)

        g_all_l, o_pre_all_l, opre_from_div_l = (
            _extract_bgdn_gate_and_opre(lst, base_run, l, _act_cpu, dev)
            if (not last_only_l)
            else (None, None, False)
        )
        head_dec_map: dict[int, list[float]] = {}
        head_bq95_map: dict[int, float] = {}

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

            head_dec_map[h] = list(dec_cands)
            head_bq95_map[h] = float(b_q95)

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

            # Head-shared bGDN state-reset triggers strictly from `a_read`/`b_read` S-lens peaks (zero string predicates!)
            head_reset_triggers = _extract_head_reset_triggers(
                a_h_tr, b_h_tr,
                a_peaks_h.get(h), b_peaks_h.get(h),
                x_tr, pos_map_0, isin_lut, max_tokens=min(12, max_set),
            )
            head_reset_tids_set: set[tuple[int, ...]] = set()
            for trig_tag, trig_toks, trig_m_tr in head_reset_triggers:
                tk = tuple(trig_toks)
                head_reset_tids_set.add(tk)
                seen_rst.add(tk)
                trig_m_va = _fast_isin(x_va, trig_toks, isin_lut)
                trig_gl = f"{trig_tag}({_gloss_tokens(trig_toks[:3], decode_token)})"
                trig_entry = (_in_set("in", trig_toks), trig_m_tr, trig_m_va, trig_toks, [], trig_gl)
                reset_cands.append(trig_entry)
                if trig_tag == "beta-spike" and tk not in seen_wr:
                    seen_wr.add(tk)
                    write_cands.append(trig_entry)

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

            # Prioritize head-shared `a_read`/`b_read` reset triggers first in `all_ctrl_cands`
            all_ctrl_cands = (
                [rc for rc in reset_cands if tuple(rc[3]) in head_reset_tids_set]
                + [wc for wc in write_cands if tuple(wc[3]) not in head_reset_tids_set]
                + [rc for rc in reset_cands if tuple(rc[3]) not in head_reset_tids_set and not any(rc[3] == wc[3] and rc[4] == wc[4] for wc in write_cands)]
            )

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
                best_ch = -1
                best_r2_tr = 0.0
                best_a_tr: np.ndarray | None = None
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
                    best_ch = c_id
                    best_r2_tr = r2_t
                    best_a_tr = a_tr_c

                if best_ch >= 0:
                    assert best_a_tr is not None
                    f_va_full = make_f_va()
                    f_va_e = f_va_full[:, -1:] if last_only_l else f_va_full
                    best_r2_va = _heldout_r2_1d(f_tr_e, best_a_tr, f_va_e, _get_y_va64(best_ch))
                    if best_r2_va >= min_r2_va_bg:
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

            # 2. Upstream-driven slow-EMA & decay scan over committed upstream streams (`seed_streams` / `L00..L_{l-1}`)!
            # Compute per-channel document-level ICC (`var_between / var_total`) to catch slow topic integrators.
            doc_icc_h = np.zeros(D, dtype=np.float64)
            if (not last_only_l) and vs >= 2 and T >= 2:
                ov_h_3d = ov_tr_l[:, :, h * D : (h + 1) * D].astype(np.float64)
                ch_mu_doc_h = ov_h_3d.mean(axis=1)
                var_bet_h = ch_mu_doc_h.var(axis=0)
                var_tot_h = ov_h_3d.reshape(-1, D).var(axis=0)
                doc_icc_h = np.where(var_tot_h > 1e-10, var_bet_h / np.maximum(var_tot_h, 1e-10), 0.0)
            has_high_icc = bool(uncl_arr.size > 0 and (doc_icc_h[uncl_arr] >= 0.15).any())

            if dec_cands and stream_info:
                ema_up_streams = list(up_streams)
                seen_up_sn = {sn for sn, _ in ema_up_streams}
                if (not last_only_l) and (a_med >= 0.70 or has_high_icc) and uncl_arr.size > 0:
                    ema_ranked = _rank_ema_upstream_streams(
                        stream_info, l, "attn", x_tr.shape, dec_cands,
                        a_tr_mat=ov_tr_l[:, :, h * D + uncl_arr].reshape(-1, uncl_arr.size),
                        w_read_mat=ly.ov[h, uncl_arr, 1].astype(np.float32),
                        max_k=48, max_pool=256,
                        bank_route_w_fn=bank_route_w_fn, lift_ctx=lift_ctx, device=dev,
                    )
                    for sn_e, si_e in ema_ranked:
                        if sn_e not in seen_up_sn:
                            seen_up_sn.add(sn_e)
                            ema_up_streams.append((sn_e, si_e))
                if ema_up_streams:
                    up_tr_list: list[tuple[str, str, np.ndarray, np.ndarray]] = []
                    for sn, si in ema_up_streams:
                        s_kind_u = str(si.get("kind", "real"))
                        s_tr_in = si["act_tr"] if s_kind_u in ("real", "int") else si["bool_tr"].astype(np.float64)
                        s_va_in = si["act_va"] if s_kind_u in ("real", "int") else si["bool_va"].astype(np.float64)
                        up_tr_list.append((sn, s_kind_u, s_tr_in, s_va_in))
                    S_up_tr = np.stack([u_it[2] for u_it in up_tr_list], axis=0)
                    for alpha_c in dec_cands:
                        acc_tr_batch = _sim_accum_decay(alpha_c, S_up_tr)
                        ema_tr_batch = (1.0 - alpha_c) * acc_tr_batch
                        for ui_s, (sn, s_kind_u, s_tr_in, s_va_in) in enumerate(up_tr_list):
                            s_scan_ex: Any = (
                                sn if s_kind_u == "real"
                                else (["real", sn] if s_kind_u == "int" else ["if", sn, 1.0, 0.0])
                            )
                            # Emit canonical `(ema dec_c s_up)` for slow-EMA document integrators!
                            _score_cand(
                                kind="bgdn-ema",
                                f_tr=ema_tr_batch[ui_s],
                                make_f_va=lambda _a=alpha_c, _v=s_va_in: (1.0 - _a) * _sim_accum_decay(_a, _v),
                                make_bases_tr=lambda _b=s_tr_in: [_b],
                                make_expr=lambda _a=alpha_c, _ex=s_scan_ex: ["ema", _a, _ex],
                                make_gl=lambda _a=alpha_c, _sn=sn: f"ema({_a}, {_sn})",
                                min_gain=0.05,
                                tids=[],
                                deps=[sn],
                                stream_kind="real",
                            )

            # 2b. NoPE / APE positional & BOS detectors (`(= (cur-pos) 0)`, `(< (cur-pos) k)`)
            if pos_cands_tr_kv and (not last_only_l):
                for p_desc, p_mask_tr, p_tag in pos_cands_tr_kv:
                    p_f_tr = p_mask_tr.astype(np.float64)
                    _score_cand(
                        kind="bgdn-pos",
                        f_tr=p_f_tr,
                        make_f_va=lambda _d=p_desc: _eval_desc_split(_d, x_va_lags, stream_info, "va", isin_lut),
                        make_bases_tr=lambda: [],
                        make_expr=lambda _d=p_desc: _materialize_desc(_d, _in_set, None),
                        make_gl=lambda _t=p_tag: _t,
                        min_gain=0.0,
                        tids=[],
                        deps=[],
                        stream_kind="bool",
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
            need_kv_idx = dict_mode != "overwrite"
            _, log_c_tr = _precompute_kv_decay(dec_sim_tr, T, dict_mode)
            kv_dec_va_box: list[tuple[None, tuple[str, Any, Any]]] = []

            def _get_kv_dec_va() -> tuple[None, tuple[str, Any, Any]]:
                if not kv_dec_va_box:
                    kv_dec_va_box.append(_precompute_kv_decay(dec_sim_va, T, dict_mode))
                return kv_dec_va_box[0]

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
                ctrl_cap = 5 if head_reset_tids_set else 3
                val_cap = 3 if head_reset_tids_set else 2
                for w_ex, w_tr, w_va, w_tids, w_deps, w_gl in all_ctrl_cands[:ctrl_cap]:
                    is_hr = bool(w_tids) and (tuple(w_tids) in head_reset_tids_set)
                    emit_soft_l = use_soft_l or is_hr
                    for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:val_cap]:
                        v_is_real = v_kind == "real"
                        l_tr, _ = _sim_latch_val(w_tr, vv_tr)
                        latch_sk = "real" if emit_soft_l else v_kind

                        def _mk_latch_ex(
                            _w_ex: Any = w_ex,
                            _mv: Callable[[], Any] = make_v_ex,
                            _vr: bool = v_is_real,
                            _vk: str = v_kind,
                            _soft: bool = emit_soft_l,
                        ) -> Any:
                            v_ex_r = _mv()
                            if _soft:
                                return ["latch~", ["if", _w_ex, 1.0, 0.0], v_ex_r if _vr else ["real", v_ex_r]]
                            l_def: Any = 0.0 if _vr else (False if _vk == "bool" else "'none")
                            return ["latch", _w_ex, v_ex_r, l_def]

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

                    mk_key = ("tok", k_lk, q_lk, id(log_c_tr[2][1]) if log_c_tr[0] == "array" else 0)
                    seg_tr_kv = log_c_tr[2][1] if log_c_tr[0] == "array" else None
                    pm_tr_kv = kv_match_tr_cache.get(mk_key)
                    if pm_tr_kv is None or (need_kv_idx and pm_tr_kv[0] is None):
                        pm_tr_kv = _sim_kv_match(k_arr_tr, q_arr_tr, seg_id=seg_tr_kv, need_index=need_kv_idx)
                        kv_match_tr_cache[mk_key] = pm_tr_kv
                    for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:2]:
                        kv_tr, _ = _sim_kv_get(
                            k_arr_tr, vv_tr, q_arr_tr,
                            decay=dec_sim_tr, mode=dict_mode, precomputed_match=pm_tr_kv,
                            precomputed_log_c=log_c_tr,
                        )

                        def _mk_kv_va(
                            _mk: tuple[Any, ...] = mk_key,
                            _ka: np.ndarray = k_arr_va,
                            _qa: np.ndarray = q_arr_va,
                            _gvva: Callable[[], np.ndarray] = get_vv_va,
                            _ni: bool = need_kv_idx,
                        ) -> np.ndarray:
                            _, lc_va_d = _get_kv_dec_va()
                            seg_va_kv = lc_va_d[2][1] if lc_va_d[0] == "array" else None
                            mk_va = (_mk[0], _mk[1], _mk[2], id(seg_va_kv) if seg_va_kv is not None else 0)
                            pm_va_kv = kv_match_va_cache.get(mk_va)
                            if pm_va_kv is None or (_ni and pm_va_kv[0] is None):
                                pm_va_kv = _sim_kv_match(_ka, _qa, seg_id=seg_va_kv, need_index=_ni)
                                kv_match_va_cache[mk_va] = pm_va_kv
                            return _sim_kv_get(
                                _ka, _gvva(), _qa,
                                decay=dec_sim_va, mode=dict_mode, precomputed_match=pm_va_kv,
                                precomputed_log_c=lc_va_d,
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
                        seg_tr_s = log_c_tr[2][1] if log_c_tr[0] == "array" else None
                        smk_key = ("stream", sk_tag, sq_tag, id(seg_tr_s) if seg_tr_s is not None else 0)
                        pm_tr_s = kv_match_tr_cache.get(smk_key)
                        if pm_tr_s is None or (need_kv_idx and pm_tr_s[0] is None):
                            pm_tr_s = _sim_kv_match(
                                sk_tr, sq_tr, k_valid=sk_v_tr, q_valid=sq_v_tr, seg_id=seg_tr_s, need_index=need_kv_idx,
                            )
                            kv_match_tr_cache[smk_key] = pm_tr_s
                        for make_v_ex, vv_tr, get_vv_va, v_tids, v_deps, make_v_gl, v_kind in val_cands_c[:2]:
                            kv_tr_s, _ = _sim_kv_get(
                                sk_tr, vv_tr, sq_tr,
                                decay=dec_sim_tr, mode=dict_mode,
                                k_valid=sk_v_tr, q_valid=sq_v_tr,
                                precomputed_match=pm_tr_s,
                                precomputed_log_c=log_c_tr,
                            )

                            def _mk_sem_kv_va(
                                _mk: tuple[Any, ...] = smk_key,
                                _ska: np.ndarray = sk_va,
                                _sqa: np.ndarray = sq_va,
                                _skva: np.ndarray = sk_v_va,
                                _sqva: np.ndarray = sq_v_va,
                                _gvva: Callable[[], np.ndarray] = get_vv_va,
                                _ni: bool = need_kv_idx,
                            ) -> np.ndarray:
                                _, lc_va_d = _get_kv_dec_va()
                                seg_va_s = lc_va_d[2][1] if lc_va_d[0] == "array" else None
                                smk_va = (_mk[0], _mk[1], _mk[2], id(seg_va_s) if seg_va_s is not None else 0)
                                pm_va_s = kv_match_va_cache.get(smk_va)
                                if pm_va_s is None or (_ni and pm_va_s[0] is None):
                                    pm_va_s = _sim_kv_match(
                                        _ska, _sqa, k_valid=_skva, q_valid=_sqva, seg_id=seg_va_s, need_index=_ni,
                                    )
                                    kv_match_va_cache[smk_va] = pm_va_s
                                return _sim_kv_get(
                                    _ska, _gvva(), _sqa,
                                    decay=dec_sim_va, mode=dict_mode,
                                    k_valid=_skva, q_valid=_sqva,
                                    precomputed_match=pm_va_s,
                                    precomputed_log_c=lc_va_d,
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
                        if not toks_e or lk_e not in x_tr_lags or len(v_ema_cands) >= 8:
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

                    # High-ICC document-level topic token clusters (`doc_icc >= 0.15`)!
                    if (not last_only_l) and vs >= 4 and float(doc_icc_h[c]) >= 0.15:
                        a_tr_c, y_c_c, y_ss_c = _get_y_tr64(c)
                        dec_ref = dec_cands[0]
                        prev_c = np.zeros_like(a_tr_c)
                        prev_c[:, 1:] = a_tr_c[:, :-1]
                        innov_c = a_tr_c - dec_ref * prev_c
                        for sgn_i in (1.0, -1.0):
                            inn_toks = _top_firing_tokens(innov_c * sgn_i, x_tr, max_tokens=min(12, max_set))
                            if inn_toks:
                                _add_ve(0, inn_toks, cls_lbl="icc-topic", limit=min(12, max_set))
                        # Document-enriched token cluster: reuse hoisted `doc_tok_idx` + exploit EMA linearity!
                        doc_mu_c = a_tr_c.mean(axis=1)
                        doc_z_c = doc_mu_c - float(doc_mu_c.mean())
                        if float(doc_z_c.std()) > 1e-6 and doc_tok_idx is not None:
                            p_docs, u_dt, inv_dt, _, keep_dt, u_k, _, inv_sqrt_n_docs_k = doc_tok_idx
                            if u_k.size > 0:
                                z_sum_dt = np.bincount(inv_dt, weights=doc_z_c[p_docs], minlength=u_dt.size)
                                sc_dt = z_sum_dt[keep_dt] * inv_sqrt_n_docs_k
                                for sgn_d in (1.0, -1.0):
                                    ord_d = np.argsort(-(sc_dt * sgn_d))[: min(16, max_set)]
                                    cand_d = [int(u_k[i]) for i in ord_d.tolist() if float(sc_dt[i] * sgn_d) > 0.0]
                                    if not cand_d:
                                        continue
                                    # Precompute disjoint token EMAs ONCE and accumulate via EMA linearity `O(vs * T)`!
                                    cand_arr = np.asarray(cand_d, dtype=x_tr.dtype)
                                    M_cand = (x_tr[None, :, :] == cand_arr[:, None, None]).astype(np.float64)
                                    ema_cands = _sim_ema_decay(dec_ref, M_cand)
                                    kept_icc: list[int] = []
                                    ema_cur = np.zeros((vs, T), dtype=np.float64)
                                    cur_r2_icc = 0.0
                                    for ci_d, tid_d in enumerate(cand_d):
                                        if len(kept_icc) >= min(12, max_set):
                                            break
                                        ema_try = ema_cur + ema_cands[ci_d]
                                        r2_try = _unsigned_r2_1d(ema_try, y_c_c, y_ss_c)
                                        if (not kept_icc and r2_try >= 0.08) or (kept_icc and r2_try >= cur_r2_icc + 0.015):
                                            kept_icc.append(tid_d)
                                            ema_cur = ema_try
                                            cur_r2_icc = r2_try
                                    if kept_icc:
                                        _add_ve(0, kept_icc, cls_lbl="icc-topic", limit=min(12, max_set))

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
                    "bgdn-depth": "depth", "bgdn-pos": "pos",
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

            # [A2b] Slow-head spectral signed-EMA & positional clock lifting (`rho_eff >= 0.85` and `ac1 >= 0.65`, SVD on `o_pre` t >= 1!)
            rem_chs_h = [
                c for c in range(D)
                if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
            ]
            # When `o_pre` is available, `a_med` reflects the true pre-gate recurrence decay (post-gate `ov` ac1 is diluted by `g`)!
            rho_head_val = (
                max(float(rho_eff_val), float(a_med))
                if (rho_eff_val is not None and o_pre_all_l is not None)
                else (float(rho_eff_val) if rho_eff_val is not None else float(a_med))
            )
            if (not last_only_l) and T >= 3 and vs >= 4 and len(rem_chs_h) >= 2 and rho_head_val >= 0.85:
                spec_added = _lift_bgdn_slow_spectral_ema(
                    lst, ly, l, h, rem_chs_h,
                    ov_tr_l=ov_tr_l, ov_va_l=ov_va_l,
                    o_pre_tr=(None if o_pre_all_l is None else o_pre_all_l[:vs]),
                    o_pre_va=(None if o_pre_all_l is None else o_pre_all_l[vs:]),
                    x_tr=x_tr, x_va=x_va,
                    rho_head=rho_head_val, a_mean=a_mean,
                    dev=dev, dt=dt, cfg=cfg, scores=scores,
                    W_U_dt=W_U_dt,
                    sr_batch_fn=lambda Wc: _sr_batch(l, Wc),
                    rw_d_fn=lambda v: _rw_d(l, "attn", v),
                    in_set_fn=_in_set, isin_lut=isin_lut,
                    claimed_ov=claimed_ov, layer_taken=layer_taken,
                    lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
                    stream_info=stream_info, stream_exprs=stream_exprs,
                    combine_rules=combine_rules, circuits=circuits, used_names=used_names,
                    rho_out_tr=rho_out_tr, decode_token=decode_token,
                    val_kl_on_off=val_kl_on_off if (run_causal and n_causal_checks < max_causal_per_layer) else None,
                    doc_tok_idx=doc_tok_idx,
                )
                added.extend(spec_added)

        # [A2a] Pre-gate vs. post-gate bilinear factoring (`g * o_pre`) on remaining high-kurtosis unclaimed OV channels!
        if (not last_only_l) and g_all_l is not None and o_pre_all_l is not None and T >= 2:
            bilin_added = _lift_bgdn_bilinear_factored(
                lst, ly, l,
                ov_tr_l=ov_tr_l, ov_va_l=ov_va_l,
                g_tr_l=g_all_l[:vs], g_va_l=g_all_l[vs:],
                o_pre_tr_l=o_pre_all_l[:vs], o_pre_va_l=o_pre_all_l[vs:],
                opre_from_div=opre_from_div_l,
                x_tr=x_tr, x_va=x_va,
                x_tr_lags=x_tr_lags, x_va_lags=x_va_lags,
                pos_maps_lags=pos_maps_lags,
                head_dec_map=head_dec_map, head_bq95_map=head_bq95_map,
                dev=dev, dt=dt, cfg=cfg, scores=scores,
                W_U_dt=W_U_dt,
                sr_batch_fn=lambda Wc: _sr_batch(l, Wc),
                rw_d_fn=lambda v: _rw_d(l, "attn", v),
                in_set_fn=_in_set, isin_lut=isin_lut,
                claimed_ov=claimed_ov, layer_taken=layer_taken,
                lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
                stream_info=stream_info, stream_exprs=stream_exprs,
                combine_rules=combine_rules, circuits=circuits, used_names=used_names,
                rho_out_tr=rho_out_tr,
                scan_all_band_units=scan_all_band_units,
                decode_token=decode_token,
                val_kl_on_off=val_kl_on_off if (run_causal and n_causal_checks < max_causal_per_layer) else None,
                materialize_stream=_mat,
                lift_ctx=lift_ctx,
                bank_route_w_fn=bank_route_w_fn,
            )
            added.extend(bilin_added)

        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

    kv_match_tr_cache.clear()
    kv_match_va_cache.clear()
    return added


def _extract_bgdn_gate_and_opre(
    lst: asm.Listing,
    base_run: interp.Run,
    l: int,
    act_cpu_fn: Callable[[int, str], np.ndarray],
    dev: torch.device,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Extract `(g_all, o_pre_all, opre_from_div)` each `[B, Tq, H*D]` float32 for `bgdn` layer `l`.

    Uses cached `"gate"` / `"o"` / `"out_raw"` when exposed in `base_run.layers[l]`, falls back to
    `g = sigmoid(rms_norm(r_attn) @ W_g.T)` and `o_pre = ov / clamp(g, 1e-3)` on `g > 0.05`.
    """
    ly = lst.layers[l]
    ly_d = base_run.layers[l]
    H, D, d = ly.heads, ly.head_dim, lst.d
    HD = H * D
    ov_all = act_cpu_fn(l, "ov")
    B_all, Tq = int(ov_all.shape[0]), int(ov_all.shape[1])

    g_all: np.ndarray | None = None
    if "gate" in ly_d:
        g_all = act_cpu_fn(l, "gate").reshape(B_all, Tq, HD).astype(np.float32, copy=False)
    elif "g" in ly_d:
        g_all = act_cpu_fn(l, "g").reshape(B_all, Tq, HD).astype(np.float32, copy=False)
    elif f"L{l} attn" in base_run.resid and ly.ov[:, :, 0].any():
        r_in = base_run.resid[f"L{l} attn"]
        if int(r_in.shape[0]) == B_all:
            if int(r_in.shape[1]) != Tq and Tq == 1:
                r_in = r_in[:, -1:]
            if int(r_in.shape[1]) == Tq:
                with torch.no_grad():
                    r_f = r_in.detach().to(device=dev, dtype=torch.float32)
                    if float(r_f.abs().max().item()) > 1e-8:
                        nr = F.rms_norm(r_f, (d,), None, asm.EPS)
                        Wg = torch.as_tensor(
                            np.ascontiguousarray(ly.ov[:, :, 0].reshape(HD, d), dtype=np.float32),
                            device=dev,
                            dtype=torch.float32,
                        )
                        g_all = torch.sigmoid(nr @ Wg.T).cpu().numpy()
                        del nr, Wg
                    del r_f

    o_pre_all: np.ndarray | None = None
    opre_from_div = False
    if "o" in ly_d:
        o_pre_all = act_cpu_fn(l, "o").reshape(B_all, Tq, HD).astype(np.float32, copy=False)
    elif "out_raw" in ly_d:
        oraw = act_cpu_fn(l, "out_raw").reshape(B_all, Tq, H, D).astype(np.float64, copy=False)
        rms = np.sqrt(np.mean(oraw * oraw, axis=-1, keepdims=True) + asm.EPS)
        o_pre_all = (oraw / rms).astype(np.float32).reshape(B_all, Tq, HD)
    elif g_all is not None:
        o_pre_all = np.where(g_all > 0.05, ov_all / np.maximum(g_all, 1e-3), 0.0).astype(np.float32)
        opre_from_div = True

    if o_pre_all is not None and g_all is None:
        nz = np.abs(o_pre_all) > 1e-4
        if int(nz.sum()) >= 16:
            g_est = np.where(nz, np.clip(ov_all / np.where(nz, o_pre_all, 1.0), 0.0, 1.0), 0.0).astype(np.float32)
            if float(np.std(g_est[nz])) > 1e-3:
                g_all = g_est

    return g_all, o_pre_all, opre_from_div


def _lift_bgdn_slow_spectral_ema(
    lst: asm.Listing,
    ly: asm.Layer,
    l: int,
    h: int,
    unclaimed_chs: list[int],
    *,
    ov_tr_l: np.ndarray,
    ov_va_l: np.ndarray,
    o_pre_tr: np.ndarray | None,
    o_pre_va: np.ndarray | None,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    rho_head: float,
    a_mean: float,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_U_dt: torch.Tensor,
    sr_batch_fn: Callable[[np.ndarray], torch.Tensor],
    rw_d_fn: Callable[[np.ndarray], np.ndarray],
    in_set_fn: Callable[[Any, list[int]], Any],
    isin_lut: np.ndarray,
    claimed_ov: set[tuple[int, int, int]],
    layer_taken: set[str],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    decode_token: Callable[[int], str] | None = None,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    doc_tok_idx: tuple[Any, ...] | None = None,
) -> list[_CircuitEntry]:
    """[A2b] Slow-head spectral signed-EMA topic lifting (`rho_eff >= 0.85` and `ac1 >= 0.65`, SVD on `o_pre` t >= 1).

    Extracts top-`k` (`k <= 4`) SVD modes of `o_pre` on `t >= 1` via `_top_eigvecs_subspace_iter`, selects
    positive/negative driving tokens strictly from `v_conv` S-lens weights + `x_tr` correlation (zero
    tokenizer string predicates, `|S_pos| + |S_neg| <= 16`, greedily pruned via linear EMA addition on
    internal train split `[:vs//2]` vs `[vs//2:vs]`), and gates strictly on held-out `r2_va >= 0.25`.
    """
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    Bv = int(x_va.shape[0])
    D, d = ly.head_dim, lst.d
    if T < 3 or vs < 4 or len(unclaimed_chs) < 2 or rho_head < 0.85:
        return []

    src_tr = o_pre_tr if o_pre_tr is not None else ov_tr_l
    src_va = o_pre_va if o_pre_va is not None else ov_va_l
    u_cols = [h * D + c for c in unclaimed_chs]
    Y_tr_full = src_tr[:, :, u_cols].astype(np.float64, copy=False)  # [vs, T, U]
    Y_va_full = src_va[:, :, u_cols].astype(np.float64, copy=False)  # [Bv, T, U]
    Y_tr_1 = Y_tr_full[:, 1:, :]  # strictly t >= 1

    # Compute energy-weighted basis-invariant lag-1 autocorrelation `ac1` across unclaimed channels on `t >= 1`
    Yc_1 = Y_tr_1 - Y_tr_1.mean(axis=(0, 1), keepdims=True)
    c0_ch = np.mean(Yc_1 * Yc_1, axis=(0, 1))
    c1_ch = np.mean(Yc_1[:, 1:, :] * Yc_1[:, :-1, :], axis=(0, 1))
    alive_ac = c0_ch > 1e-10
    if int(alive_ac.sum()) < 2:
        return []
    ac1_h = float(np.sum(c1_ch[alive_ac]) / max(float(np.sum(c0_ch[alive_ac])), 1e-12))

    # Top-k (k <= 4) SVD modes of `o_pre` on `t >= 1` via fast `[U, U]` Gram + `_top_eigvecs_subspace_iter`
    U_n = len(unclaimed_chs)
    X_1 = Yc_1.reshape(-1, U_n).astype(np.float32)
    G_h = torch.from_numpy((X_1.T @ X_1).astype(np.float32))
    k_modes = min(4, U_n)
    V_modes = _top_eigvecs_subspace_iter(G_h, k_modes, oversample=8, n_iter=3, seed=0).cpu().numpy().astype(np.float64)
    mu_ch = Y_tr_1.mean(axis=(0, 1))  # [U]

    # Check mode-0 lag-1 autocorrelation on `t >= 1` so heads with a slow dominant subspace aren't masked by fast channels
    z0_1 = (Y_tr_1 - mu_ch[None, None, :]) @ V_modes[:, 0]
    z0_c = z0_1 - z0_1.mean()
    z0_c0 = float(np.mean(z0_c * z0_c))
    ac1_m0 = float(np.mean(z0_c[:, 1:] * z0_c[:, :-1]) / max(z0_c0, 1e-12)) if z0_c0 > 1e-10 else 0.0
    if max(ac1_h, ac1_m0) < 0.65:
        return []

    # Batch `v_conv` S-lens projections across all `k_modes` (<= 4 rows!)
    v_conv_sums = np.array(
        [
            (float(ly.v_conv[h, c].sum()) if (ly.v_conv is not None and abs(float(ly.v_conv[h, c].sum())) > 1e-4) else 1.0)
            for c in unclaimed_chs
        ],
        dtype=np.float64,
    )
    W_v_h = ly.ov[h, unclaimed_chs, 1].astype(np.float64) * v_conv_sums[:, None]  # [U, d]
    W_v_modes = (V_modes.T @ W_v_h).astype(np.float32)  # [k_modes, d]
    sr_modes_t = sr_batch_fn(W_v_modes)  # [k_modes, V]
    sr_peaks_modes = _extract_slens_peaks_batch(sr_modes_t, max_tokens=16)
    k_sr_top = min(16, int(sr_modes_t.shape[1]))
    sr_top_pos_all = torch.topk(sr_modes_t.float(), k=k_sr_top, dim=-1, largest=True, sorted=True).indices.cpu().numpy()
    sr_top_neg_all = torch.topk(sr_modes_t.float(), k=k_sr_top, dim=-1, largest=False, sorted=True).indices.cpu().numpy()
    del sr_modes_t

    rho = round(min(0.994, max(0.85, float(rho_head))), 3)
    vs_in = max(2, vs // 2)
    # Build internal-train document-token index on `[:vs_in]` (zero leakage into `[vs_in:vs]` or `[vs:]`!)
    x_in_a = x_tr[:vs_in, 1:]
    max_tid_a = int(x_in_a.max()) + 1 if x_in_a.size else 1
    doc_ids_a = np.broadcast_to(np.arange(vs_in, dtype=np.int64)[:, None], x_in_a.shape).reshape(-1)
    pairs_a = np.unique(doc_ids_a * max_tid_a + x_in_a.reshape(-1))
    p_docs_a = pairs_a // max_tid_a
    p_toks_a = pairs_a % max_tid_a
    u_dt_a, inv_dt_a, n_docs_a = np.unique(p_toks_a, return_inverse=True, return_counts=True)
    keep_dt_a = (n_docs_a >= 2) & (n_docs_a <= max(2, int(0.85 * vs_in)))
    u_k_a = u_dt_a[keep_dt_a]
    inv_sqrt_nd_a = 1.0 / np.sqrt(np.maximum(n_docs_a[keep_dt_a].astype(np.float64), 1.0))

    added: list[_CircuitEntry] = []
    mode_claimed_local: set[int] = set()

    # Precompute 0-vocab 1-DOF positional decay clocks ONCE per head (strictly suppress `cur-pos` on NoPE `btga`!)
    can_cur_pos_sp = bool(lst.pos_embed or lst.arch != "btga")
    pos_clock_cands: list[tuple[str, Any, np.ndarray, np.ndarray]] = []
    seen_pos_decs: set[float] = set()
    t_steps_1 = np.arange(1, T + 1, dtype=np.float64)
    for dec_raw in (rho, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.985, 0.994):
        d_r = round(float(dec_raw), 3)
        if d_r in seen_pos_decs or d_r <= 0.0 or d_r >= 1.0:
            continue
        seen_pos_decs.add(d_r)
        c_1d = 1.0 - (d_r ** t_steps_1)
        pos_clock_cands.append((
            f"ema-clock({d_r})",
            ["ema", d_r, 1.0],
            np.broadcast_to(c_1d[None, :], (vs, T)),
            np.broadcast_to(c_1d[None, :], (Bv, T)),
        ))
    if can_cur_pos_sp:
        pos_sym_e: Any = "pos" if lst.pos_embed else ["cur-pos"]
        t_idx_f = np.arange(T, dtype=np.float64)
        pos_clock_cands.append((
            "linear-pos",
            ["real", pos_sym_e],
            np.broadcast_to(t_idx_f[None, :], (vs, T)),
            np.broadcast_to(t_idx_f[None, :], (Bv, T)),
        ))
        for k_sat in (4.0, 16.0):
            r_1d = t_idx_f / (t_idx_f + k_sat)
            pos_clock_cands.append((
                f"sat-pos({int(k_sat)})",
                ["/", ["real", pos_sym_e], ["+", ["real", pos_sym_e], k_sat]],
                np.broadcast_to(r_1d[None, :], (vs, T)),
                np.broadcast_to(r_1d[None, :], (Bv, T)),
            ))

    for m_idx in range(k_modes):
        v_m = V_modes[:, m_idx]
        z_tr_m = (Y_tr_full - mu_ch[None, None, :]) @ v_m  # [vs, T]
        z_va_m = (Y_va_full - mu_ch[None, None, :]) @ v_m  # [Bv, T]
        z_tr_1 = z_tr_m[:, 1:]
        zm_c = z_tr_1 - z_tr_1.mean()
        zm_c0 = float(np.mean(zm_c * zm_c))
        if zm_c0 < 1e-10:
            continue
        ac1_mode = float(np.mean(zm_c[:, 1:] * zm_c[:, :-1]) / max(zm_c0, 1e-12))
        if ac1_mode < 0.65:
            continue

        z_a_1 = z_tr_1[:vs_in]
        z_b_1 = z_tr_1[vs_in:]
        za_f = z_a_1.reshape(-1)
        za_c = za_f - za_f.mean()
        za_ss = float(np.dot(za_c, za_c))
        if za_ss < 1e-10:
            continue

        # 0. Test 0-vocab 1-DOF positional decay clocks strictly on internal train split `[:vs_in]` vs `[vs_in:vs]`
        best_pos_clk: tuple[str, Any, np.ndarray, np.ndarray] | None = None
        best_pos_r2_b = 0.0
        for clk_item in pos_clock_cands:
            clk_tr_c = clk_item[2]
            r2_p_b = _heldout_r2_1d(clk_tr_c[:vs_in, 1:], z_a_1, clk_tr_c[vs_in:, 1:], z_b_1)
            if r2_p_b > best_pos_r2_b:
                best_pos_r2_b = r2_p_b
                best_pos_clk = clk_item

        # Candidate positive & negative driving tokens strictly from `v_conv` S-lens + `x_tr[:vs_in]` correlation!
        cand_pos: list[int] = []
        cand_neg: list[int] = []
        sr_pk_p, sr_pk_n = sr_peaks_modes[m_idx]
        for t in sr_pk_p + sr_top_pos_all[m_idx].tolist():
            ti = int(t)
            if ti not in cand_pos:
                cand_pos.append(ti)
        for t in sr_pk_n + sr_top_neg_all[m_idx].tolist():
            ti = int(t)
            if ti not in cand_neg:
                cand_neg.append(ti)

        # Innovation & document-level correlation strictly on internal train half `[:vs_in]`
        z_in_a = z_tr_m[:vs_in]
        innov_a = z_in_a[:, 1:] - rho * z_in_a[:, :-1]
        for t in _top_firing_tokens(innov_a, x_in_a, max_tokens=12):
            if t not in cand_pos:
                cand_pos.append(t)
        for t in _top_firing_tokens(-innov_a, x_in_a, max_tokens=12):
            if t not in cand_neg:
                cand_neg.append(t)

        if u_k_a.size > 0:
            doc_mu_a = z_in_a[:, 1:].mean(axis=1)
            doc_z_a = doc_mu_a - float(doc_mu_a.mean())
            if float(doc_z_a.std()) > 1e-6:
                z_sum_a = np.bincount(inv_dt_a, weights=doc_z_a[p_docs_a], minlength=u_dt_a.size)
                sc_a = z_sum_a[keep_dt_a] * inv_sqrt_nd_a
                for idx_p in np.argsort(-sc_a)[:12].tolist():
                    if float(sc_a[idx_p]) > 0.0:
                        ti = int(u_k_a[idx_p])
                        if ti not in cand_pos:
                            cand_pos.append(ti)
                for idx_n in np.argsort(sc_a)[:12].tolist():
                    if float(sc_a[idx_n]) < 0.0:
                        ti = int(u_k_a[idx_n])
                        if ti not in cand_neg:
                            cand_neg.append(ti)

        # Keep tokens actually present in `x_tr[:vs_in]` and resolve pos/neg overlap by `innov_a` sign
        present_a = set(np.unique(x_in_a).tolist())
        cand_pos = [t for t in cand_pos if t in present_a][:24]
        cand_neg = [t for t in cand_neg if t in present_a][:24]
        overlap = set(cand_pos) & set(cand_neg)
        if overlap:
            for t in overlap:
                mt = x_in_a == t
                mv = float(innov_a[mt].mean()) if mt.any() else 0.0
                if mv >= 0.0:
                    cand_neg = [x for x in cand_neg if x != t]
                else:
                    cand_pos = [x for x in cand_pos if x != t]

        cand_signed: list[tuple[int, float]] = [(t, 1.0) for t in cand_pos] + [(t, -1.0) for t in cand_neg]
        S_pos: list[int] = []
        S_neg: list[int] = []
        use_signed = False
        best_topic_r2_b = 0.0
        f_tr_topic: np.ndarray | None = None

        if cand_signed:
            # Precompute per-token EMAs ONCE on `x_tr` and greedily prune via zero-copy float32 norm updates!
            cand_tids_arr = np.asarray([t for t, _ in cand_signed], dtype=x_tr.dtype)
            M_cands = (x_tr[None, :, :] == cand_tids_arr[:, None, None]).astype(np.float64)
            E_cands = _sim_ema_decay(rho, M_cands)  # [N_cands, vs, T]
            E_cands_1 = E_cands[:, :, 1:]

            used_ci: set[int] = set()
            ema_cur_1 = np.zeros((vs, T - 1), dtype=np.float64)
            cur_r2_a = 0.0
            cur_r2_b = 0.0
            n_cands = len(cand_signed)
            sgn_vec = np.asarray([s for _, s in cand_signed], dtype=np.float32)
            E_signed_a = (E_cands_1[:, :vs_in].reshape(n_cands, -1).astype(np.float32) * sgn_vec[:, None])
            E_c_a = E_signed_a - E_signed_a.mean(axis=1, keepdims=True)
            e_ss = np.sum(E_c_a.astype(np.float64) ** 2, axis=1)
            e_zdot = (E_c_a @ za_c.astype(np.float32)).astype(np.float64)

            for _ in range(16):
                rem_ci = [ci for ci in range(n_cands) if ci not in used_ci]
                if not rem_ci:
                    break
                base_a = ema_cur_1[:vs_in].reshape(-1)
                b_c = base_a - float(base_a.mean())
                b_ss = float(np.dot(b_c, b_c))
                b_zdot = float(np.dot(b_c, za_c))
                E_rem = E_c_a[rem_ci]
                dots_eb = (E_rem @ b_c.astype(np.float32)).astype(np.float64) if b_ss > 0.0 else np.zeros(len(rem_ci), dtype=np.float64)
                pos_dots = np.maximum(0.0, b_zdot + e_zdot[rem_ci])
                f_ss = b_ss + e_ss[rem_ci] + 2.0 * dots_eb
                r2_try_a = np.where(f_ss > 1e-10, (pos_dots * pos_dots) / np.maximum(f_ss * za_ss, 1e-12), 0.0)
                best_loc = int(np.argmax(r2_try_a))
                best_r2_a = float(r2_try_a[best_loc])
                best_ci = rem_ci[best_loc]
                if (len(S_pos) + len(S_neg)) == 0:
                    if best_r2_a < 0.06:
                        break
                elif best_r2_a < cur_r2_a + 0.015:
                    break

                tid_b, sgn_b = cand_signed[best_ci]
                ema_try_1 = ema_cur_1 + sgn_b * E_cands_1[best_ci]
                r2_try_b = _heldout_r2_1d(ema_try_1[:vs_in], z_a_1, ema_try_1[vs_in:], z_b_1)
                if (len(S_pos) + len(S_neg)) == 0:
                    if r2_try_b < 0.04:
                        used_ci.add(best_ci)
                        continue
                elif r2_try_b < cur_r2_b + 0.008:
                    used_ci.add(best_ci)
                    continue

                used_ci.add(best_ci)
                ema_cur_1 = ema_try_1
                cur_r2_a = best_r2_a
                cur_r2_b = r2_try_b
                if sgn_b > 0.0:
                    S_pos.append(tid_b)
                else:
                    S_neg.append(tid_b)

            if S_pos or S_neg:
                # Compare signed vs single-sign strictly on internal train split `[vs_in:vs]`!
                if S_pos and S_neg:
                    m_pos_tr = _fast_isin(x_tr, S_pos, isin_lut).astype(np.float64)
                    m_neg_tr = _fast_isin(x_tr, S_neg, isin_lut).astype(np.float64)
                    ema_p = _sim_ema_decay(rho, m_pos_tr)
                    ema_n = _sim_ema_decay(rho, m_neg_tr)
                    ema_diff = ema_p - ema_n
                    r2_b_diff = _heldout_r2_1d(ema_diff[:vs_in, 1:], z_a_1, ema_diff[vs_in:, 1:], z_b_1)
                    r2_b_pos = _heldout_r2_1d(ema_p[:vs_in, 1:], z_a_1, ema_p[vs_in:, 1:], z_b_1)
                    r2_b_neg = _heldout_r2_1d(ema_n[:vs_in, 1:], z_a_1, ema_n[vs_in:, 1:], z_b_1)
                    if r2_b_diff >= max(r2_b_pos, r2_b_neg) + 0.03:
                        use_signed = True
                        f_tr_topic = ema_diff
                        best_topic_r2_b = r2_b_diff
                    elif r2_b_pos >= r2_b_neg:
                        S_neg = []
                        f_tr_topic = ema_p
                        best_topic_r2_b = r2_b_pos
                    else:
                        S_pos = list(S_neg)
                        S_neg = []
                        f_tr_topic = ema_n
                        best_topic_r2_b = r2_b_neg
                else:
                    S_only = S_pos if S_pos else S_neg
                    S_pos, S_neg = S_only, []
                    f_tr_topic = _sim_ema_decay(rho, _fast_isin(x_tr, S_pos, isin_lut).astype(np.float64))
                    best_topic_r2_b = _heldout_r2_1d(f_tr_topic[:vs_in, 1:], z_a_1, f_tr_topic[vs_in:, 1:], z_b_1)

        # Compete 0-vocab 1-DOF positional decay clock vs topic EMA strictly on internal train split `[vs_in:vs]`!
        is_pos_clock = bool(
            best_pos_clk is not None
            and best_pos_r2_b >= 0.25
            and (f_tr_topic is None or best_topic_r2_b < best_pos_r2_b + 0.08)
        )
        if is_pos_clock:
            assert best_pos_clk is not None
            pos_tag, ex_ema, f_tr_m, f_va_m = best_pos_clk
            S_pos, S_neg, use_signed = [], [], False
        elif f_tr_topic is not None:
            pos_tag = ""
            f_tr_m = f_tr_topic
            if use_signed:
                f_va_m = _sim_ema_decay(
                    rho,
                    _fast_isin(x_va, S_pos, isin_lut).astype(np.float64)
                    - _fast_isin(x_va, S_neg, isin_lut).astype(np.float64),
                )
                ex_ema = [
                    "ema",
                    rho,
                    ["-", ["if", in_set_fn("in", S_pos), 1.0, 0.0], ["if", in_set_fn("in", S_neg), 1.0, 0.0]],
                ]
            else:
                f_va_m = _sim_ema_decay(rho, _fast_isin(x_va, S_pos, isin_lut).astype(np.float64))
                ex_ema = ["ema", rho, ["if", in_set_fn("in", S_pos), 1.0, 0.0]]
        else:
            continue

        # Strict held-out verification on `x_va` (`t >= 1`, `r2_va >= 0.25`)!
        r2_tr_m = _heldout_r2_1d(f_tr_m[:, 1:], z_tr_m[:, 1:], f_tr_m[:, 1:], z_tr_m[:, 1:])
        r2_va_m = _heldout_r2_1d(f_tr_m[:, 1:], z_tr_m[:, 1:], f_va_m[:, 1:], z_va_m[:, 1:])
        if r2_va_m < 0.25:
            continue

        # Identify participating unclaimed channels in head `(l, h)` via vectorized `_prune_participating_units`
        avail_loc = [j for j in range(U_n) if j not in mode_claimed_local and f"L{l} OV {h}.{unclaimed_chs[j]}" not in layer_taken]
        if not avail_loc:
            continue
        U_tr_av = np.ascontiguousarray(Y_tr_full[:, 1:, avail_loc].reshape(-1, len(avail_loc)).T, dtype=np.float32)
        U_va_av = np.ascontiguousarray(Y_va_full[:, 1:, avail_loc].reshape(-1, len(avail_loc)).T, dtype=np.float32)
        keep_av = _prune_participating_units(U_tr_av, U_va_av, f_tr_m[:, 1:], f_va_m[:, 1:], min_r2_tr=0.15, min_r2_va=0.12)
        part_loc = [avail_loc[k] for k in np.flatnonzero(keep_av).tolist()]
        if not part_loc:
            vmax = max(abs(float(v_m[j])) for j in avail_loc)
            top_loc = [j for j in avail_loc if abs(float(v_m[j])) >= 0.20 * max(vmax, 1e-8)]
            if top_loc:
                z_sub_tr = (Y_tr_full[:, :, top_loc] - mu_ch[None, None, top_loc]) @ v_m[top_loc]
                z_sub_va = (Y_va_full[:, :, top_loc] - mu_ch[None, None, top_loc]) @ v_m[top_loc]
                if _heldout_r2_1d(f_tr_m[:, 1:], z_sub_tr[:, 1:], f_va_m[:, 1:], z_sub_va[:, 1:]) >= 0.25:
                    part_loc = top_loc
        if not part_loc:
            continue

        kept_chs = [unclaimed_chs[j] for j in part_loc]
        kept_units = [f"L{l} OV {h}.{c}" for c in kept_chs]
        b_dof = sum(_ov_unit_dof(ly, h, c) for c in kept_chs)
        e_dof = shrdlu.expr_dof(ex_ema)
        if cfg.strict_dof and e_dof >= b_dof:
            continue

        kl_on: float | None = None
        kl_off: float | None = None
        if val_kl_on_off is not None:
            med_f = float(np.median(f_tr_m[:, 1:]))
            std_f = float(np.std(f_tr_m[:, 1:]))
            mask_tr_k = np.abs(f_tr_m - med_f) > 0.5 * std_f
            mask_va_k = np.abs(f_va_m - med_f) > 0.5 * std_f
            if mask_va_k.any() and (~mask_va_k).any():
                ab_grp = {}
                for c in kept_chs:
                    tr_u = ov_tr_l[:, :, h * D + c]
                    off_v = float(tr_u[~mask_tr_k].mean()) if (~mask_tr_k).any() else float(tr_u.mean())
                    ab_grp[f"L{l} OV {h}.{c}"] = torch.full((1, T), off_v, device=dev, dtype=dt)
                kl_on, kl_off = val_kl_on_off(mask_va_k, ablate=ab_grp)
                if cfg.verify_subcircuit:
                    if kl_on < max(1e-4, 2.0 * kl_off):
                        continue
                elif kl_on <= max(1e-5, 1.25 * kl_off):
                    continue

        w_dir_sum = np.zeros(d, dtype=np.float64)
        for j, c in zip(part_loc, kept_chs):
            w_dir_sum += float(v_m[j]) * ly.ov[h, c, 2].astype(np.float64)
        w_dir_n = float(np.linalg.norm(w_dir_sum))

        if is_pos_clock:
            cname = _slug_name("pos-clock", [], decode_token, used_names)
            kind_sp = "bgdn-pos"
            gl = f"pos-clock({pos_tag}, svd#{m_idx}, r2_va={r2_va_m:.2f})"
            note_sp = f"[bGDN-pos-clock] {gl}"
        else:
            slug_tids = (S_pos[:1] + S_neg[:1]) if use_signed else S_pos[:2]
            cname = _slug_name("topic-ema", slug_tids, decode_token, used_names)
            kind_sp = "bgdn-ema"
            if use_signed:
                gl = (
                    f"spectral-ema({rho}, +{_gloss_tokens(S_pos[:3], decode_token)} / -{_gloss_tokens(S_neg[:3], decode_token)}, "
                    f"svd#{m_idx}, r2_va={r2_va_m:.2f})"
                )
            else:
                gl = f"spectral-ema({rho}, {_gloss_tokens(S_pos[:3], decode_token)}, svd#{m_idx}, r2_va={r2_va_m:.2f})"
            note_sp = f"[bGDN-spectral-EMA] {gl}"

        entry = _CircuitEntry(
            name=cname, kind=kind_sp, expr=ex_ema,
            units=kept_units, layers=[l],
            relp_score=float(sum(scores["ov"][l, h, c] for c in kept_chs)),
            bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=None if kl_on is None else round(kl_on, 5),
            control_kl=None if kl_off is None else round(kl_off, 5),
            metrics={
                "basis": "pos->S" if is_pos_clock else "S->S",
                "spectral_ema": True,
                "pos_clock": bool(is_pos_clock),
                "signed": bool(use_signed),
                "rho_eff": rho,
                "ac1": round(ac1_h, 4),
                "alpha_mean": round(a_mean, 4),
                "svd_mode": m_idx,
                "n_pos": len(S_pos),
                "n_neg": len(S_neg),
                "pos_toks": list(S_pos),
                "neg_toks": list(S_neg),
                "r2_tr": round(float(r2_tr_m), 4),
                "r2_va": round(float(r2_va_m), 4),
                "n_units": len(kept_units),
            },
            is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
            notes=note_sp,
        )
        circuits.append(entry)
        added.append(entry)
        stream_exprs.append((cname, ex_ema, kind_sp, gl))
        stream_info[cname] = {
            "kind": "real",
            "act_tr": f_tr_m, "act_va": f_va_m,
            "bool_tr": np.abs(f_tr_m) > 1e-4, "bool_va": np.abs(f_va_m) > 1e-4,
            "gloss": gl, "layer": l, "sublayer": "attn",
            "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
        }
        mode_claimed_local.update(part_loc)
        for c in kept_chs:
            bu = f"L{l} OV {h}.{c}"
            layer_taken.add(bu)
            claimed_ov.add((l, h, c))
            lifted_unit_dof[bu] = _ov_unit_dof(ly, h, c)
            unit_to_stream[bu] = cname

    return added


def _lift_bgdn_bilinear_factored(
    lst: asm.Listing,
    ly: asm.Layer,
    l: int,
    *,
    ov_tr_l: np.ndarray,
    ov_va_l: np.ndarray,
    g_tr_l: np.ndarray,
    g_va_l: np.ndarray,
    o_pre_tr_l: np.ndarray,
    o_pre_va_l: np.ndarray,
    opre_from_div: bool,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    x_tr_lags: dict[int, np.ndarray],
    x_va_lags: dict[int, np.ndarray],
    pos_maps_lags: dict[int, dict[int, np.ndarray]],
    head_dec_map: dict[int, list[float]],
    head_bq95_map: dict[int, float],
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_U_dt: torch.Tensor,
    sr_batch_fn: Callable[[np.ndarray], torch.Tensor],
    rw_d_fn: Callable[[np.ndarray], np.ndarray],
    in_set_fn: Callable[[Any, list[int]], Any],
    isin_lut: np.ndarray,
    claimed_ov: set[tuple[int, int, int]],
    layer_taken: set[str],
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
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """[A2a] Pre-gate vs. post-gate bilinear factoring (`g * o_pre`) for high-kurtosis unclaimed bGDN OV channels.

    Triggers when `kurt(ov) > 15` and `kurt(ov) > 1.5 * kurt(o_pre)`. Separately attributes query-side gate `g`
    and recurrent state `o_pre`, combines as `(if g_expr o_expr 0.0)` or `(and g_expr o_expr)`, and enforces
    strict anti-FM1 verification: product MUST beat BOTH `g`-only and `o_pre`-only on held-out `r2_va` by >= +0.05
    (with `r2_va >= 0.25`).
    """
    H, D, d = ly.heads, ly.head_dim, lst.d
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_tr = int(x_tr.size)
    n_lags = len(x_tr_lags)
    can_prev = bool(lst.pos_embed or lst.arch != "btga")
    max_set = min(16, max(8, cfg.max_set_tokens))

    cand_u: list[tuple[float, int, int, int, float, float]] = []
    ov_sc_l = scores["ov"][l]
    for h in range(H):
        for c in range(D):
            bu = f"L{l} OV {h}.{c}"
            if (l, h, c) in claimed_ov or bu in layer_taken or not ly.ov[h, c, 2].any():
                continue
            u = h * D + c
            ov_u = ov_tr_l[:, :, u]
            g_u = g_tr_l[:, :, u]
            o_u = o_pre_tr_l[:, :, u]
            if float(np.std(ov_u)) < 1e-5 or float(np.std(g_u)) < 1e-4 or float(np.std(o_u)) < 1e-5:
                continue
            k_ov = float(_excess_kurtosis(ov_u.reshape(-1, 1))[0])
            if k_ov <= 15.0:
                continue
            act_g = g_u > 0.05
            o_for_k = o_u[act_g] if int(act_g.sum()) >= 16 else o_u.reshape(-1)
            k_opre = float(_excess_kurtosis(o_for_k.reshape(-1, 1))[0])
            if k_ov <= 1.5 * max(0.0, k_opre):
                continue
            cand_u.append((float(ov_sc_l[h, c]), h, c, u, k_ov, k_opre))

    if not cand_u:
        return []
    cand_u.sort(key=lambda z: -z[0])
    if not scan_all_band_units:
        cand_u = cand_u[:64]

    n_c = len(cand_u)
    sel_u_ids = [z[3] for z in cand_u]
    W_g_mat = np.stack([ly.ov[h, c, 0] for _, h, c, *_ in cand_u], axis=0).astype(np.float32)
    W_v_mat = np.stack([ly.ov[h, c, 1] for _, h, c, *_ in cand_u], axis=0).astype(np.float32)

    if lift_ctx is not None:
        ov_sl = lift_ctx.ov_slens_peaks(l, sel_u_ids, max_tokens=max_set, need_spectral=False)
        g_peaks = ov_sl["g_peaks"]
        v_peaks = ov_sl["v_peaks"]
    else:
        sr_g = sr_batch_fn(W_g_mat)
        g_peaks = _extract_slens_peaks_batch(sr_g, max_tokens=max_set)
        del sr_g
        sr_v = sr_batch_fn(W_v_mat)
        v_peaks = _extract_slens_peaks_batch(sr_v, max_tokens=max_set)
        del sr_v

    g_up_per_u = _per_unit_upstream_candidates(
        stream_info, l, "attn", x_tr.shape,
        W_g_mat, g_tr_l[:, :, sel_u_ids].reshape(-1, n_c),
        top_k_per_unit=8, max_pool=512, bank_route_w_fn=bank_route_w_fn, device=dev, lift_ctx=lift_ctx,
    )
    o_up_per_u = _per_unit_upstream_candidates(
        stream_info, l, "attn", x_tr.shape,
        W_v_mat, o_pre_tr_l[:, :, sel_u_ids].reshape(-1, n_c),
        top_k_per_unit=8, max_pool=512, bank_route_w_fn=bank_route_w_fn, device=dev, lift_ctx=lift_ctx,
    )

    added: list[_CircuitEntry] = []
    for idx_u, (sc_u, h, c, u, k_ov, k_opre) in enumerate(cand_u):
        bu = f"L{l} OV {h}.{c}"
        if (l, h, c) in claimed_ov or bu in layer_taken:
            continue
        ov_tr_u = ov_tr_l[:, :, u].astype(np.float64)
        ov_va_u = ov_va_l[:, :, u].astype(np.float64)
        g_tr_u = g_tr_l[:, :, u].astype(np.float64)
        o_tr_u = o_pre_tr_l[:, :, u].astype(np.float64)

        y_ov_f = ov_tr_u.reshape(-1)
        y_ov_c = y_ov_f - y_ov_f.mean()
        y_ov_ss = float(np.dot(y_ov_c, y_ov_c))
        if y_ov_ss < 1e-10:
            continue

        # --- Step 1: Attribute query-side gate `g` ---
        yg_f = g_tr_u.reshape(-1)
        yg_c = yg_f - yg_f.mean()
        yg_ss = float(np.dot(yg_c, yg_c))
        if yg_ss < 1e-10:
            continue

        # `(g_expr, g_m_tr, g_m_va, g_tids, g_deps, g_gl, r2_g_tr)`
        g_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str, float]] = []
        seen_g_toks: set[tuple[int, ...]] = set()

        def _try_g_toks(toks_raw: list[int]) -> None:
            if not toks_raw:
                return
            sub = _greedy_prune_tokens(
                toks_raw, pos_maps_lags[0], yg_c, yg_ss,
                max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
            )
            if not sub:
                return
            tk = tuple(sub)
            if tk in seen_g_toks:
                return
            gm_tr = _fast_isin(x_tr, sub, isin_lut)
            n_g = int(gm_tr.sum())
            if n_g < 2 or n_g >= N_tr - 2:
                return
            r2_g = _bin_pos_r2(n_g, float(yg_c[gm_tr.reshape(-1)].sum()), N_tr, yg_ss)
            if r2_g < 0.12:
                return
            seen_g_toks.add(tk)
            gm_va = _fast_isin(x_va, sub, isin_lut)
            g_cands.append((in_set_fn("in", sub), gm_tr, gm_va, sub, [], _gloss_tokens(sub[:3], decode_token), r2_g))

        _try_g_toks(g_peaks[idx_u][0])
        _try_g_toks(_top_firing_tokens(g_tr_u, x_tr, max_tokens=max_set, pos_map=pos_maps_lags[0]))
        for sn_g, si_g, sc_g in g_up_per_u[idx_u][:6]:
            if sc_g < 0.08 or _stream_bool_tr_cnt(si_g) < 2:
                continue
            gm_tr = si_g["bool_tr"]
            r2_g = _unsigned_r2_1d(gm_tr.astype(np.float64), yg_c, yg_ss)
            if r2_g >= 0.12:
                g_ex = sn_g if si_g["kind"] == "bool" else [">", sn_g, 0.5]
                g_cands.append((g_ex, gm_tr, si_g["bool_va"], [], [sn_g], sn_g, r2_g))

        if not g_cands:
            continue
        g_cands.sort(key=lambda z: -z[6])
        g_cands = g_cands[:3]

        # --- Step 2: Attribute recurrent pre-gate state `o_pre` ---
        eval_m = (g_tr_u > 0.05) if (opre_from_div and int((g_tr_u > 0.05).sum()) >= 16) else np.ones_like(g_tr_u, dtype=bool)
        eval_flat = eval_m.reshape(-1)
        yo_ev = o_tr_u.reshape(-1)[eval_flat]
        yo_c = yo_ev - yo_ev.mean()
        yo_ss = float(np.dot(yo_c, yo_c))
        if yo_ss < 1e-10:
            continue

        def _r2_opre(f_tr_cand: np.ndarray) -> float:
            return _unsigned_r2_1d(f_tr_cand.reshape(-1)[eval_flat], yo_c, yo_ss)

        # `(o_expr, o_f_tr, o_f_va, o_is_bool, o_tids, o_deps, o_gl, r2_o_tr)`
        o_cands: list[tuple[Any, np.ndarray, np.ndarray, bool, list[int], list[str], str, float]] = []
        seen_o_keys: set[tuple[Any, ...]] = set()
        o_tr_masked = np.where(eval_m, o_tr_u, 0.0)
        vp_pos, vp_neg = v_peaks[idx_u]

        # 2a. Lag-0/1/2/3 token triggers (from `W_v` S-lens + empirical firing on `±o_pre`)
        lag_tok_sets: dict[int, list[int]] = {}
        for lk in range(min(4, n_lags) if can_prev else min(1, n_lags)):
            pmap_lk = pos_maps_lags[lk]
            cand_lists_lk: list[list[int]] = []
            if lk == 0:
                if vp_pos:
                    cand_lists_lk.append(vp_pos)
                if vp_neg:
                    cand_lists_lk.append(vp_neg)
            for sgn_o in (1.0, -1.0):
                emp_o = _top_firing_tokens(o_tr_masked * sgn_o, x_tr_lags[lk], max_tokens=max_set, pos_map=pmap_lk)
                if emp_o:
                    cand_lists_lk.append(emp_o)
            yo_full_c = o_tr_masked.reshape(-1) - o_tr_masked.mean()
            yo_full_ss = float(np.dot(yo_full_c, yo_full_c))
            for tl_raw in cand_lists_lk:
                for sgn_y in (1.0, -1.0):
                    sub_o = _greedy_prune_tokens(
                        tl_raw, pmap_lk, yo_full_c * sgn_y, yo_full_ss,
                        max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                    )
                    if not sub_o:
                        continue
                    okey = ("tok", lk, tuple(sub_o))
                    if okey in seen_o_keys:
                        continue
                    om_tr = _fast_isin(x_tr_lags[lk], sub_o, isin_lut)
                    if int(om_tr.sum()) < 2 or int(om_tr.sum()) >= N_tr - 2:
                        continue
                    r2_o = _r2_opre(om_tr.astype(np.float64))
                    if r2_o >= 0.08:
                        seen_o_keys.add(okey)
                        lag_tok_sets.setdefault(lk, sub_o)
                        om_va = _fast_isin(x_va_lags[lk], sub_o, isin_lut)
                        src_ex: Any = "in" if lk == 0 else ["prev", "in", lk]
                        o_cands.append((
                            in_set_fn(src_ex, sub_o),
                            om_tr.astype(np.float64), om_va.astype(np.float64), True,
                            sub_o, [], f"lag{lk}({_gloss_tokens(sub_o[:2], decode_token)})", r2_o,
                        ))

        # 2a-bis. Activation-derived `prev(1)`/`prev(2)` token-set candidates on `o_pre` restricted to train positions where `g` fires!
        for _g_ex_k, gm_tr_k, *_ in (g_cands[:2] if can_prev else ()):
            n_gm = int(gm_tr_k.sum())
            if n_gm < 6:
                continue
            o_on_gm = o_tr_u[gm_tr_k]
            yo_gm_c = o_on_gm - float(o_on_gm.mean())
            yo_gm_ss = float(np.dot(yo_gm_c, yo_gm_c))
            if yo_gm_ss < 1e-10:
                continue
            for lk in (1, 2):
                if lk >= n_lags:
                    continue
                x_lk_gm = x_tr_lags[lk][gm_tr_k]
                valid_gm = x_lk_gm >= 0
                if int(valid_gm.sum()) < 4:
                    continue
                u_tk, inv_tk, cnt_tk = np.unique(x_lk_gm[valid_gm], return_inverse=True, return_counts=True)
                if u_tk.size < 2:
                    continue
                y_v = yo_gm_c[valid_gm]
                sum_tk = np.bincount(inv_tk, weights=y_v, minlength=u_tk.size)
                for sgn_g in (1.0, -1.0):
                    s_sgn = sum_tk * sgn_g
                    # Rank tokens by individual binary R² on `g`-active positions
                    r2_indiv = np.where(
                        (cnt_tk >= 2) & (cnt_tk < n_gm) & (s_sgn > 0.0),
                        (float(n_gm) * (s_sgn * s_sgn)) / np.maximum(cnt_tk * (float(n_gm) - cnt_tk) * yo_gm_ss, 1e-12),
                        0.0,
                    )
                    ord_tk = np.argsort(-r2_indiv)
                    cur_n_g = 0
                    cur_s_g = 0.0
                    cur_r2_g = 0.0
                    sub_gm: list[int] = []
                    for ti_k in ord_tk[: max_set * 2].tolist():
                        if len(sub_gm) >= max_set:
                            break
                        if float(s_sgn[ti_k]) <= 0.0 or int(cnt_tk[ti_k]) < 2:
                            continue
                        new_n_g = cur_n_g + int(cnt_tk[ti_k])
                        if new_n_g >= n_gm:
                            continue
                        new_s_g = cur_s_g + float(s_sgn[ti_k])
                        new_r2_g = _bin_pos_r2(new_n_g, new_s_g, n_gm, yo_gm_ss)
                        if (not sub_gm and new_r2_g >= 0.08) or (sub_gm and new_r2_g >= cur_r2_g + 0.02):
                            sub_gm.append(int(u_tk[ti_k]))
                            cur_n_g, cur_s_g, cur_r2_g = new_n_g, new_s_g, new_r2_g
                    if not sub_gm or cur_r2_g < 0.12:
                        continue
                    okey_g = ("tok", lk, tuple(sub_gm))
                    if okey_g in seen_o_keys:
                        continue
                    om_tr_g = _fast_isin(x_tr_lags[lk], sub_gm, isin_lut)
                    n_hit_g = int((gm_tr_k & om_tr_g).sum())
                    if n_hit_g < 2 or n_hit_g >= n_gm:
                        continue
                    seen_o_keys.add(okey_g)
                    om_va_g = _fast_isin(x_va_lags[lk], sub_gm, isin_lut)
                    src_ex_g: Any = ["prev", "in", lk]
                    o_cands.append((
                        in_set_fn(src_ex_g, sub_gm),
                        om_tr_g.astype(np.float64), om_va_g.astype(np.float64), True,
                        sub_gm, [], f"g-lag{lk}({_gloss_tokens(sub_gm[:2], decode_token)})", cur_r2_g,
                    ))

        # 2b. Conv-diff across opposite-sign `v_conv` taps (or lag-0 vs lag-1 diff)
        if can_prev and ly.v_conv is not None and n_lags >= 2:
            w_lag = ly.v_conv[h, c].astype(np.float64)[::-1]
            pos_taps = [k for k in range(min(len(w_lag), n_lags)) if w_lag[k] > 0.15 * float(np.abs(w_lag).sum() + 1e-12)]
            neg_taps = [k for k in range(min(len(w_lag), n_lags)) if w_lag[k] < -0.15 * float(np.abs(w_lag).sum() + 1e-12)]
            for lk1 in pos_taps[:2]:
                for lk2 in neg_taps[:2]:
                    t_set = lag_tok_sets.get(lk1) or lag_tok_sets.get(lk2) or vp_pos[:4] or vp_neg[:4]
                    if not t_set:
                        continue
                    d_tr = _fast_isin(x_tr_lags[lk1], t_set, isin_lut).astype(np.float64) - _fast_isin(x_tr_lags[lk2], t_set, isin_lut).astype(np.float64)
                    r2_d = _r2_opre(d_tr)
                    if r2_d >= 0.10:
                        d_va = _fast_isin(x_va_lags[lk1], t_set, isin_lut).astype(np.float64) - _fast_isin(x_va_lags[lk2], t_set, isin_lut).astype(np.float64)
                        s1_ex: Any = "in" if lk1 == 0 else ["prev", "in", lk1]
                        s2_ex: Any = "in" if lk2 == 0 else ["prev", "in", lk2]
                        ex_cd = ["-", ["if", in_set_fn(s1_ex, t_set), 1.0, 0.0], ["if", in_set_fn(s2_ex, t_set), 1.0, 0.0]]
                        o_cands.append((ex_cd, d_tr, d_va, False, t_set[:2], [], f"conv-diff({lk1}-{lk2})", r2_d))

        # 2c. Slow-EMA on `o_pre` (from `W_v` S-lens / innovation tokens + upstream streams)
        dec_list_h = [dc for dc in head_dec_map.get(h, []) if dc >= 0.40]
        if dec_list_h:
            dec_o = dec_list_h[0]
            ema_tok_pools: list[list[int]] = []
            if vp_pos:
                ema_tok_pools.append(vp_pos[:8])
            if vp_neg:
                ema_tok_pools.append(vp_neg[:8])
            if T >= 2:
                prev_o = np.zeros_like(o_tr_u)
                prev_o[:, 1:] = o_tr_u[:, :-1]
                inn_o = np.where(eval_m, o_tr_u - dec_o * prev_o, 0.0)
                for sgn_i in (1.0, -1.0):
                    itoks = _top_firing_tokens(inn_o * sgn_i, x_tr, max_tokens=8, pos_map=pos_maps_lags[0])
                    if itoks:
                        ema_tok_pools.append(itoks)
            seen_ema_t: set[tuple[int, ...]] = set()
            for epool in ema_tok_pools:
                tk = tuple(epool)
                if tk in seen_ema_t:
                    continue
                seen_ema_t.add(tk)
                em_tr = _sim_ema_decay(dec_o, _fast_isin(x_tr, epool, isin_lut).astype(np.float64))
                r2_e = _r2_opre(em_tr)
                if r2_e >= 0.10:
                    em_va = _sim_ema_decay(dec_o, _fast_isin(x_va, epool, isin_lut).astype(np.float64))
                    ex_e: Any = ["ema", dec_o, ["if", in_set_fn("in", epool), 1.0, 0.0]]
                    o_cands.append((ex_e, em_tr, em_va, False, epool[:2], [], f"ema({dec_o},{_gloss_tokens(epool[:2], decode_token)})", r2_e))

        # 2d. `beta > 1` local contrast (`(and (not (= (prev in 1) 'none)) (not (= in (prev in 1))))`) and parity
        if head_bq95_map.get(h, 0.5) > 1.0:
            if can_prev and 1 in x_tr_lags:
                chg_tr = (x_tr != x_tr_lags[1]) & (x_tr_lags[1] >= 0)
                r2_chg = _r2_opre(chg_tr.astype(np.float64))
                if r2_chg >= 0.10:
                    chg_va = (x_va != x_va_lags[1]) & (x_va_lags[1] >= 0)
                    chg_ex: Any = [
                        "and",
                        ["not", ["=", ["prev", "in", 1], "'none"]],
                        ["not", ["=", "in", ["prev", "in", 1]]],
                    ]
                    o_cands.append((chg_ex, chg_tr.astype(np.float64), chg_va.astype(np.float64), True, [], [], "local-contrast", r2_chg))
            for p_pool in (vp_pos[:4], vp_neg[:4]):
                if not p_pool:
                    continue
                pp_tr = _sim_prefix_parity(_fast_isin(x_tr, p_pool, isin_lut))
                r2_pp = _r2_opre(pp_tr)
                if r2_pp >= 0.12:
                    pp_va = _sim_prefix_parity(_fast_isin(x_va, p_pool, isin_lut))
                    o_cands.append((["prefix-parity", in_set_fn("in", p_pool)], pp_tr, pp_va, True, p_pool[:2], [], f"parity({_gloss_tokens(p_pool[:2], decode_token)})", r2_pp))

        # 2e. Upstream `stream_info` streams aligned with `W_v` / `o_pre`
        for sn_o, si_o, sc_o in o_up_per_u[idx_u][:6]:
            if sc_o < 0.08:
                continue
            sk_o = str(si_o.get("kind", "real"))
            is_b_o = sk_o == "bool"
            of_tr = si_o["bool_tr"].astype(np.float64) if is_b_o else si_o["act_tr"].astype(np.float64)
            r2_os = _r2_opre(of_tr)
            if r2_os >= 0.10:
                of_va = si_o["bool_va"].astype(np.float64) if is_b_o else si_o["act_va"].astype(np.float64)
                o_ex: Any = sn_o if (is_b_o or sk_o == "real") else ["real", sn_o]
                o_cands.append((o_ex, of_tr, of_va, is_b_o, [], [sn_o], sn_o, r2_os))
                if dec_list_h:
                    dec_o = dec_list_h[0]
                    em_u_tr = _sim_ema_decay(dec_o, of_tr)
                    r2_eu = _r2_opre(em_u_tr)
                    if r2_eu >= r2_os + 0.05 and r2_eu >= 0.12:
                        em_u_va = _sim_ema_decay(dec_o, of_va)
                        in_ex_u: Any = ["if", sn_o, 1.0, 0.0] if is_b_o else (sn_o if sk_o == "real" else ["real", sn_o])
                        o_cands.append((["ema", dec_o, in_ex_u], em_u_tr, em_u_va, False, [], [sn_o], f"ema({dec_o},{sn_o})", r2_eu))

        if not o_cands:
            continue
        o_cands.sort(key=lambda z: -z[7])
        o_cands = o_cands[:8]

        # --- Step 3: Select best bilinear product strictly on train `[:vs]` ---
        best_pair: dict[str, Any] | None = None
        for g_ex, gm_tr, gm_va, g_tids, g_deps, g_gl, _ in g_cands:
            gf_tr = gm_tr.astype(np.float64)
            r2_g_tr_ov = _unsigned_r2_1d(gf_tr, y_ov_c, y_ov_ss)
            for o_ex, of_tr, of_va, o_is_b, o_tids, o_deps, o_gl, _ in o_cands:
                r2_o_tr_ov = _unsigned_r2_1d(of_tr, y_ov_c, y_ov_ss)
                if o_is_b:
                    comb_tr = (gm_tr & (of_tr > 0.5)).astype(np.float64)
                    comb_va = (gm_va & (of_va > 0.5)).astype(np.float64)
                    comb_ex: Any = ["and", g_ex, o_ex]
                    out_sk = "bool"
                else:
                    comb_tr = np.where(gm_tr, of_tr, 0.0)
                    comb_va = np.where(gm_va, of_va, 0.0)
                    comb_ex = ["if", g_ex, o_ex, 0.0]
                    out_sk = "real"
                if int((np.abs(comb_tr) > 1e-6).sum()) < 2:
                    continue
                r2_p_tr = _unsigned_r2_1d(comb_tr, y_ov_c, y_ov_ss)
                if r2_p_tr < max(0.25, max(r2_g_tr_ov, r2_o_tr_ov) + 0.05):
                    continue
                if best_pair is None or r2_p_tr > best_pair["r2_tr"]:
                    best_pair = {
                        "expr": comb_ex, "out_sk": out_sk,
                        "comb_tr": comb_tr, "comb_va": comb_va,
                        "gf_tr": gf_tr, "gf_va": gm_va.astype(np.float64),
                        "of_tr": of_tr, "of_va": of_va,
                        "r2_tr": r2_p_tr, "r2_g_tr": r2_g_tr_ov, "r2_o_tr": r2_o_tr_ov,
                        "tids": list(dict.fromkeys(g_tids[:2] + o_tids[:2])),
                        "deps": list(dict.fromkeys(g_deps + o_deps)),
                        "gl": f"gate({g_gl}) * state({o_gl})",
                    }

        if best_pair is None:
            continue

        # --- Step 4: Strict anti-FM1 held-out verification (product MUST beat BOTH g-only AND o_pre-only by >= +0.05!) ---
        r2_p_va = _heldout_r2_1d(best_pair["comb_tr"], ov_tr_u, best_pair["comb_va"], ov_va_u)
        r2_g_va = _heldout_r2_1d(best_pair["gf_tr"], ov_tr_u, best_pair["gf_va"], ov_va_u)
        r2_o_va = _heldout_r2_1d(best_pair["of_tr"], ov_tr_u, best_pair["of_va"], ov_va_u)
        if r2_p_va < 0.25 or r2_p_va < max(r2_g_va, r2_o_va) + 0.05:
            continue

        b_dof = _ov_unit_dof(ly, h, c)
        e_dof = shrdlu.expr_dof(best_pair["expr"])
        if cfg.strict_dof and e_dof >= b_dof:
            continue

        mask_tr = np.abs(best_pair["comb_tr"]) > 1e-4
        mask_va = np.abs(best_pair["comb_va"]) > 1e-4
        if not (mask_va.any() and (~mask_va).any()):
            continue

        kl_on: float | None = None
        kl_off: float | None = None
        if val_kl_on_off is not None:
            off_v = float(ov_tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(ov_tr_u.mean())
            kl_on, kl_off = val_kl_on_off(mask_va, ablate={bu: torch.full((1, T), off_v, device=dev, dtype=dt)})
            if cfg.verify_subcircuit:
                if kl_on < max(1e-4, 2.0 * kl_off):
                    continue
            elif kl_on <= max(1e-5, 1.25 * kl_off):
                continue

        if materialize_stream is not None:
            for dep in best_pair["deps"]:
                materialize_stream(dep)

        wv = ly.ov[h, c, 2].astype(np.float64)
        w_n = float(np.linalg.norm(wv))
        cname = _slug_name("bilin", best_pair["tids"][:2], decode_token, used_names)
        gl = f"{best_pair['gl']} (r2_va={r2_p_va:.2f} vs g={r2_g_va:.2f}, o={r2_o_va:.2f})"
        entry = _CircuitEntry(
            name=cname, kind="bgdn-bilinear", expr=best_pair["expr"],
            units=[bu], layers=[l],
            relp_score=sc_u, bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=None if kl_on is None else round(kl_on, 5),
            control_kl=None if kl_off is None else round(kl_off, 5),
            metrics={
                "basis": "S->S",
                "bilinear_factored": True,
                "kurt_ov": round(k_ov, 2),
                "kurt_opre": round(k_opre, 2),
                "r2_tr": round(float(best_pair["r2_tr"]), 4),
                "r2_va": round(float(r2_p_va), 4),
                "r2_g_only_va": round(float(r2_g_va), 4),
                "r2_o_only_va": round(float(r2_o_va), 4),
                "n_units": 1,
            },
            is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
            notes=f"[bGDN-bilinear g*o_pre] {gl}",
        )
        circuits.append(entry)
        added.append(entry)
        stream_exprs.append((cname, best_pair["expr"], "bgdn-bilinear", gl))
        stream_info[cname] = {
            "kind": best_pair["out_sk"],
            "act_tr": best_pair["comb_tr"], "act_va": best_pair["comb_va"],
            "bool_tr": mask_tr, "bool_va": mask_va,
            "gloss": gl, "layer": l, "sublayer": "attn",
            "write_dir": (wv / w_n).astype(np.float32) if w_n > 1e-8 else None,
        }
        layer_taken.add(bu)
        claimed_ov.add((l, h, c))
        lifted_unit_dof[bu] = b_dof
        unit_to_stream[bu] = cname

    return added
