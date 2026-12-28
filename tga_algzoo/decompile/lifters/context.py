"""Shared LiftContext, tokenizer/naming helpers, recruitment, S/R lens spectral helpers, and upstream matching."""

from __future__ import annotations

from bisect import bisect_left
import copy
import itertools
import math
import re
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ... import shrdlu
from ...analysis import lens
from ...etaoin import asm, interp
from ..ledger.types import (
    _shift_array,
    _slice_br_run,
)


def _last_match_or_bos(mask: np.ndarray) -> np.ndarray:
    """Vectorized `[Bv, T, T]` attention weights putting 1.0 on the latest matched key or BOS (0)."""
    T = mask.shape[-1]
    idx_k = np.arange(T, dtype=np.int64)[None, None, :]
    last_m = np.where(mask, idx_k, -1).max(axis=-1)
    tgt_k = np.where(last_m >= 0, last_m, 0)
    A = np.zeros(mask.shape, dtype=np.float32)
    np.put_along_axis(A, tgt_k[:, :, None], 1.0, axis=-1)
    return A


def _tok_label(tid: int, decode_token: Callable[[int], str] | None) -> str:
    if decode_token is None:
        return str(tid)
    try:
        return repr(decode_token(int(tid)))
    except Exception:
        return str(tid)


def _slug_name(prefix: str, tids: list[int], decode_token: Callable[[int], str] | None, used: set[str]) -> str:
    """Create a clean, unique, human-readable Scheme identifier (no layer/head/unit IDs!)."""
    parts: list[str] = []
    if decode_token is not None:
        for t in tids[:2]:
            try:
                raw = decode_token(int(t)).strip().lower()
            except Exception:
                raw = ""
            clean = re.sub(r"[^a-z0-9]+", "", raw)[:10]
            if clean and clean not in parts:
                parts.append(clean)
    base = f"{prefix}-{'-'.join(parts)}" if parts else prefix
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}-{i}" in used:
        i += 1
    name = f"{base}-{i}"
    used.add(name)
    return name


_TOKENIZER_DEC_CACHE: dict[int, tuple[weakref.ref[Any] | None, Callable[[int], str]]] = {}
_TOKENIZER_ENC_CACHE: dict[int, tuple[weakref.ref[Any] | None, Callable[[str], list[int]]]] = {}


def _safe_weakref(obj: Any) -> weakref.ref[Any] | None:
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def _register_cache_finalizer(obj: Any, cache: dict[Any, Any], key: Any) -> None:
    if obj is None:
        return
    try:
        weakref.finalize(obj, cache.pop, key, None)
    except TypeError:
        pass


def _resolve_tokenizer_io(
    tokenizer: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> tuple[str | None, Callable[[int], str] | None, Callable[[str], list[int]] | None]:
    """Normalize `(tokenizer, decode_token, encode_token)` into `(tokenizer_id, decode_fn, encode_fn)`."""
    tok_id: str | None = None
    tok_obj: Any = None
    if isinstance(tokenizer, str):
        tok_id = tokenizer
        tok_obj = shrdlu._load_hf_tokenizer(tokenizer)
    elif tokenizer is not None:
        tok_obj = tokenizer
        tok_id = getattr(tokenizer, "name_or_path", None)
    dec_fn = decode_token
    enc_fn = encode_token
    if dec_fn is None and tok_obj is not None:
        tid_obj = id(tok_obj)
        cached_d = _TOKENIZER_DEC_CACHE.get(tid_obj)
        if cached_d is not None and cached_d[0] is not None and cached_d[0]() is tok_obj:
            dec_fn = cached_d[1]
        else:
            _tobj_d = tok_obj

            @lru_cache(maxsize=65536)
            def _dec_cached(tid: int) -> str:
                return _tobj_d.decode([tid])

            def _dec_wrap(tid: int) -> str:
                return _dec_cached(int(tid))

            _dec_wrap._tok_cached = True  # type: ignore[attr-defined]
            _dec_wrap._tok_cache_key = ("tok_id", tid_obj)  # type: ignore[attr-defined]
            _dec_wrap._tok_cache_ref = _safe_weakref(tok_obj)  # type: ignore[attr-defined]
            dec_fn = _dec_wrap
            if _dec_wrap._tok_cache_ref is not None:
                if len(_TOKENIZER_DEC_CACHE) >= 32:
                    _TOKENIZER_DEC_CACHE.pop(next(iter(_TOKENIZER_DEC_CACHE)))
                _TOKENIZER_DEC_CACHE[tid_obj] = (_dec_wrap._tok_cache_ref, _dec_wrap)
                _register_cache_finalizer(tok_obj, _TOKENIZER_DEC_CACHE, tid_obj)
    elif dec_fn is not None and not getattr(dec_fn, "_tok_cached", False) and getattr(dec_fn, "__wrapped__", None) is None:
        _raw_d = dec_fn

        @lru_cache(maxsize=65536)
        def _dec_cached_u(tid: int) -> str:
            return _raw_d(tid)

        def _dec_wrap_u(tid: int) -> str:
            return _dec_cached_u(int(tid))

        _dec_wrap_u._tok_cached = True  # type: ignore[attr-defined]
        _dec_wrap_u._tok_cache_key = getattr(_raw_d, "_tok_cache_key", _raw_d)  # type: ignore[attr-defined]
        _dec_wrap_u._tok_cache_ref = getattr(_raw_d, "_tok_cache_ref", _safe_weakref(_raw_d))  # type: ignore[attr-defined]
        dec_fn = _dec_wrap_u

    if enc_fn is None and tok_obj is not None:
        tid_obj = id(tok_obj)
        cached_e = _TOKENIZER_ENC_CACHE.get(tid_obj)
        if cached_e is not None and cached_e[0] is not None and cached_e[0]() is tok_obj:
            enc_fn = cached_e[1]
        else:
            _tobj_e = tok_obj

            @lru_cache(maxsize=65536)
            def _enc_cached(s: str) -> tuple[int, ...]:
                return tuple(int(i) for i in _tobj_e.encode(s, add_special_tokens=False))

            def _enc_wrap(s: str) -> list[int]:
                return list(_enc_cached(s))

            _enc_wrap._tok_cached = True  # type: ignore[attr-defined]
            _enc_wrap._tok_cache_key = ("tok_id", tid_obj)  # type: ignore[attr-defined]
            _enc_wrap._tok_cache_ref = _safe_weakref(tok_obj)  # type: ignore[attr-defined]
            enc_fn = _enc_wrap
            if _enc_wrap._tok_cache_ref is not None:
                if len(_TOKENIZER_ENC_CACHE) >= 32:
                    _TOKENIZER_ENC_CACHE.pop(next(iter(_TOKENIZER_ENC_CACHE)))
                _TOKENIZER_ENC_CACHE[tid_obj] = (_enc_wrap._tok_cache_ref, _enc_wrap)
                _register_cache_finalizer(tok_obj, _TOKENIZER_ENC_CACHE, tid_obj)
    elif enc_fn is not None and not getattr(enc_fn, "_tok_cached", False) and getattr(enc_fn, "__wrapped__", None) is None:
        _raw_e = enc_fn

        @lru_cache(maxsize=65536)
        def _enc_cached_u(s: str) -> tuple[int, ...]:
            return tuple(int(i) for i in _raw_e(s))

        def _enc_wrap_u(s: str) -> list[int]:
            return list(_enc_cached_u(s))

        _enc_wrap_u._tok_cached = True  # type: ignore[attr-defined]
        _enc_wrap_u._tok_cache_key = getattr(_raw_e, "_tok_cache_key", _raw_e)  # type: ignore[attr-defined]
        _enc_wrap_u._tok_cache_ref = getattr(_raw_e, "_tok_cache_ref", _safe_weakref(_raw_e))  # type: ignore[attr-defined]
        enc_fn = _enc_wrap_u
    return tok_id, dec_fn, enc_fn


def _gloss_tokens(tok_ids: list[int], decode_token: Callable[[int], str] | None, limit: int = 5) -> str:
    if decode_token is None:
        return ""
    return ", ".join(_tok_label(t, decode_token) for t in tok_ids[:limit])


def _conv_lag_unit(conv_1d: np.ndarray) -> tuple[int, float]:
    """Return `(dominant_lag, energy_frac)` for one channel's `[K]` causal conv taps."""
    e = conv_1d.astype(np.float64) ** 2
    tot = float(e.sum())
    if tot < 1e-12:
        return 0, 0.0
    K = len(e)
    top = int(np.argmax(e))
    return int(K - 1 - top), float(e[top] / tot)


def _ov_unit_dof(ly: asm.Layer, h: int, c: int, eps: float = 1e-4) -> int:
    cnt = int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.v_conv[h, c]) > eps))
    return max(1, cnt)


def _mlp_unit_dof(ly: asm.Layer, m: int, eps: float = 1e-4) -> int:
    return max(1, int(np.count_nonzero(np.abs(ly.mlp[m]) > eps)))


def _qk_pair_dof(ly: asm.Layer, h: int, qi: int, kj: int, eps: float = 1e-4) -> int:
    cnt = (
        int(np.count_nonzero(np.abs(ly.q[h, qi]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h, kj]) > eps))
        + 1
    )
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.q_conv[h, qi]) > eps)) + int(np.count_nonzero(np.abs(ly.k_conv[h, kj]) > eps))
    return max(1, cnt)


def _head_bank_dof(ly: asm.Layer, h: int, eps: float = 1e-4) -> int:
    c = (
        int(np.count_nonzero(np.abs(ly.q[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.B[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.ov[h]) > eps))
    )
    if ly.mixer == "bgdn":
        c += (
            int(np.count_nonzero(np.abs(ly.a_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.b_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.q_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.k_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.v_conv[h]) > eps))
            + 2
        )
    elif ly.gamma is not None:
        c += int(np.count_nonzero(np.abs(ly.gamma[h] - 1.0) > eps))
    return max(1, c)


def _lag_arr(arr: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return arr
    if lag >= arr.shape[1]:
        return np.full_like(arr, -1)
    return np.concatenate([np.full((arr.shape[0], lag), -1, dtype=arr.dtype), arr[:, :-lag]], axis=1)


def _unit_dof_by_name(lst: asm.Listing, uid: str, eps: float = 1e-4) -> int:
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return 1
    l = int(parts[0][1:])
    if not (0 <= l < lst.n_layers):
        return 1
    ly = lst.layers[l]
    if parts[1] == "OV" and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        return _ov_unit_dof(ly, h, c, eps=eps)
    if parts[1] == "MLP":
        return _mlp_unit_dof(ly, int(parts[2]), eps=eps)
    return 1


def _unit_write_vec_by_name(lst: asm.Listing, uid: str) -> tuple[int, str, np.ndarray] | None:
    s_raw = str(uid)
    sgn = -1.0 if s_raw.endswith("-") else 1.0
    parts = s_raw.rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    l = int(parts[0][1:])
    if not (0 <= l < lst.n_layers):
        return None
    ly = lst.layers[l]
    if parts[1] == "OV" and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        return (l, "attn", ly.ov[h, c, 2].astype(np.float64) * sgn)
    if parts[1] == "MLP":
        m = int(parts[2])
        return (l, "mlp", ly.mlp[m, 2].astype(np.float64) * sgn)
    return None


def _stream_lag_toks(
    stream_stats: Any | None,
    l: int,
    kind: str,
    unit_idx: int,
    pole_sgn: int,
    lag: int,
    max_tokens: int,
) -> list[int]:
    if stream_stats is None:
        return []
    lt = getattr(stream_stats, "lag_triggers", None)
    if not lt:
        return []
    entries = lt.get((l, kind, unit_idx, pole_sgn, lag))
    if not entries:
        return []
    return [int(tid) for tid, prec, rec in entries[:max_tokens] if prec >= 0.08 or rec >= 0.08]


_NGRAM_LAG_PATTERNS: tuple[tuple[int, ...], ...] = (
    (1, 0),
    (2, 0),
    (3, 0),
    (2, 1),
    (2, 1, 0),
)


def _stream_ngram_cands(
    stream_stats: Any | None,
    l: int,
    kind: str,
    u: int,
    sgn: int,
    x_tr_lags: dict[int, np.ndarray],
    max_cands: int = 8,
    pos_maps_lags: dict[int, dict[int, np.ndarray]] | None = None,
) -> list[tuple[tuple[Any, ...], np.ndarray, list[int]]]:
    """Extract mined n-gram / skip-bigram descriptors `(desc, mask_tr, slug_tids)` from `stream_stats.ngram_triggers`.

    Safe no-op when `stream_stats` is None or lacks `ngram_triggers`.
    """
    if stream_stats is None or not x_tr_lags or 0 not in x_tr_lags:
        return []
    nt = getattr(stream_stats, "ngram_triggers", None)
    if not nt:
        return []
    base_shape = x_tr_lags[0].shape
    N_tr = int(x_tr_lags[0].size)
    if N_tr < 4:
        return []

    scored_raw: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    for lag_pat in _NGRAM_LAG_PATTERNS:
        if any(lk not in x_tr_lags for lk in lag_pat):
            continue
        entries = nt.get((l, kind, u, sgn, lag_pat))
        if not entries:
            continue
        plen = len(lag_pat)
        for tok_tuple, prec, rec in entries:
            if len(tok_tuple) != plen:
                continue
            p_f, r_f = float(prec), float(rec)
            if p_f < 0.08 and r_f < 0.08:
                continue
            sc = p_f * math.sqrt(max(r_f, 1e-4))
            scored_raw.append((sc, lag_pat, tuple(int(t) for t in tok_tuple)))

    if not scored_raw:
        return []
    scored_raw.sort(key=lambda z: -z[0])

    x_tr_lags_flat = (
        {lk: arr.reshape(-1) for lk, arr in x_tr_lags.items()}
        if pos_maps_lags is not None
        else None
    )

    out: list[tuple[tuple[Any, ...], np.ndarray, list[int]]] = []
    seen_descs: set[tuple[Any, ...]] = set()
    for _, lag_pat, tok_tuple in scored_raw:
        if len(out) >= max_cands:
            break
        if lag_pat == (1, 0) or lag_pat == (2, 1, 0):
            desc: tuple[Any, ...] = ("ngram", tok_tuple)
        elif len(lag_pat) == 2:
            lag_a, lag_b = lag_pat
            ta, tb = tok_tuple
            desc = ("and", ("tok", int(lag_a), (int(ta),)), ("tok", int(lag_b), (int(tb),)))
        elif lag_pat == tuple(range(len(lag_pat) - 1, -1, -1)):
            desc = ("ngram", tok_tuple)
        else:
            continue
        if desc in seen_descs:
            continue

        # O(1) pos_map prefilter: look up token positions without scanning `[B, T]`,
        # intersect only on the smallest flat index list, and allocate `[B, T]` only on hit!
        used_pmap = False
        if pos_maps_lags is not None and x_tr_lags_flat is not None and all(tid >= 0 for tid in tok_tuple):
            anchor_j = -1
            p_idx: np.ndarray | None = None
            miss = False
            for j in range(len(lag_pat) - 1, -1, -1):
                pm = pos_maps_lags.get(lag_pat[j])
                if pm is None:
                    continue
                pi = pm.get(tok_tuple[j])
                if pi is None or pi.size < 2:
                    miss = True
                    break
                if p_idx is None or pi.size < p_idx.size:
                    p_idx = pi
                    anchor_j = j
            if miss:
                continue
            if p_idx is not None:
                used_pmap = True
                keep = np.ones(p_idx.size, dtype=bool)
                for j, (lk, tid) in enumerate(zip(lag_pat, tok_tuple)):
                    if j == anchor_j:
                        continue
                    keep &= x_tr_lags_flat[lk][p_idx] == tid
                cnt = int(keep.sum())
                if cnt < 2 or cnt >= N_tr - 2:
                    continue
                m_flat = np.zeros(N_tr, dtype=bool)
                m_flat[p_idx[keep]] = True
                m_tr = m_flat.reshape(base_shape)

        if not used_pmap:
            m_tr = np.ones_like(x_tr_lags[0], dtype=bool)
            for lk, tid in zip(lag_pat, tok_tuple):
                m_tr &= x_tr_lags[lk] == tid
            cnt = int(m_tr.sum())
            if cnt < 2 or cnt >= N_tr - 2:
                continue
        seen_descs.add(desc)
        out.append((desc, m_tr, list(tok_tuple)))
    return out


def _greedy_union_ngram_cands(
    ng_cands: list[tuple[tuple[Any, ...], np.ndarray, list[int]]],
    y_c: np.ndarray,
    y_ss: float,
    N_tr: int,
    *,
    max_terms: int = 4,
    min_gain: float = 0.03,
) -> list[tuple[tuple[Any, ...], np.ndarray, list[int], float]]:
    """Greedily union up to `max_terms` co-firing n-grams via `("or", d1, d2)` adding `>= min_gain` R²."""
    if len(ng_cands) < 2 or y_ss < 1e-12:
        return []
    scored: list[tuple[float, tuple[Any, ...], np.ndarray, list[int]]] = []
    for desc, m_tr, tids in ng_cands:
        n_m = int(m_tr.sum())
        if n_m < 2 or n_m >= N_tr - 2:
            continue
        r2_m = _bin_pos_r2(n_m, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
        if r2_m > 0.005:
            scored.append((r2_m, desc, m_tr, tids))
    if len(scored) < 2:
        return []
    scored.sort(key=lambda z: -z[0])

    cur_r2, cur_desc, cur_mask, cur_tids_raw = scored[0]
    cur_tids = list(cur_tids_raw)
    used_idx = {0}
    unions: list[tuple[tuple[Any, ...], np.ndarray, list[int], float]] = []
    for _ in range(max_terms - 1):
        best_j = -1
        best_r2 = cur_r2 + min_gain
        best_mask: np.ndarray | None = None
        for j in range(1, len(scored)):
            if j in used_idx:
                continue
            cand_m = cur_mask | scored[j][2]
            n_c = int(cand_m.sum())
            if n_c <= int(cur_mask.sum()) or n_c >= N_tr - 1:
                continue
            r2_c = _bin_pos_r2(n_c, float(y_c[cand_m.reshape(-1)].sum()), N_tr, y_ss)
            if r2_c >= best_r2:
                best_r2 = r2_c
                best_j = j
                best_mask = cand_m
        if best_j < 0 or best_mask is None:
            break
        used_idx.add(best_j)
        req_r2 = cur_r2 + min_gain
        cur_desc = _canon_comm_desc("or", cur_desc, scored[best_j][1])
        cur_mask = best_mask
        for t in scored[best_j][3]:
            if t not in cur_tids:
                cur_tids.append(t)
        cur_r2 = best_r2
        unions.append((cur_desc, cur_mask, cur_tids[:4], req_r2))
    return unions


# --- Vectorized Clustering, Token Indexing & Firing Extraction -----------------------------------

def _cluster_cosine_fast(
    vecs: np.ndarray,
    cos_thresh: float = 0.55,
    *,
    signed: bool = True,
    extra_adj: np.ndarray | None = None,
    device: torch.device | None = None,
) -> list[list[int]]:
    """Vectorized `A_norm @ A_norm.T` connected-component clustering (replaces O(N^2) Python loops)."""
    N = int(vecs.shape[0])
    if N <= 1:
        return [list(range(N))] if N == 1 else []
    vf = np.ascontiguousarray(vecs, dtype=np.float32)
    if device is not None and device.type in ("cuda", "mps") and N >= 128:
        with torch.no_grad():
            vt = torch.as_tensor(vf, device=device, dtype=torch.float32)
            vn_t = vt / vt.norm(dim=1, keepdim=True).clamp_min(1e-12)
            sim_t = vn_t @ vn_t.T
            if not signed:
                sim_t = sim_t.abs()
            adj = (sim_t >= float(cos_thresh)).cpu().numpy()
            del vt, vn_t, sim_t
    else:
        norms = np.linalg.norm(vf, axis=1, keepdims=True)
        vn = vf / np.maximum(norms, 1e-12)
        sim = vn @ vn.T
        if not signed:
            sim = np.abs(sim)
        adj = sim >= float(cos_thresh)
    if extra_adj is not None:
        adj = adj | extra_adj
    np.fill_diagonal(adj, False)
    visited = np.zeros(N, dtype=bool)
    clusters: list[list[int]] = []
    for i in range(N):
        if visited[i]:
            continue
        comp: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            nbrs = np.flatnonzero(adj[cur] & (~visited)).tolist()
            for j in nbrs:
                visited[j] = True
                stack.append(j)
        clusters.append(sorted(comp))
    return clusters


def _prune_participating_units(
    U_tr: np.ndarray,
    U_va: np.ndarray,
    f_tr: np.ndarray,
    f_va: np.ndarray,
    *,
    min_r2_tr: float = 0.10,
    min_r2_va: float = 0.08,
) -> np.ndarray:
    """Vectorized per-unit participation check: `r2_tr >= min_r2_tr` and held-out `r2_va >= min_r2_va`.

    `U_tr`: `[k, N_tr]`, `U_va`: `[k, N_va]`. Returns boolean mask `[k]`.
    """
    k = int(U_tr.shape[0])
    keep = np.zeros(k, dtype=bool)
    if k == 0:
        return keep
    f_tr_f = f_tr.reshape(-1).astype(np.float64)
    f_tr_mu = float(f_tr_f.mean())
    f_tr_c64 = f_tr_f - f_tr_mu
    f_tr_ss = float(np.dot(f_tr_c64, f_tr_c64))
    if f_tr_ss < 1e-12:
        return keep

    U_tr_32 = np.ascontiguousarray(U_tr, dtype=np.float32)
    u_tr_mu = U_tr_32.mean(axis=1, dtype=np.float64)
    U_tr_c32 = U_tr_32 - u_tr_mu.astype(np.float32)[:, None]
    u_ss = np.sum(U_tr_c32.astype(np.float64) ** 2, axis=1)
    dots = (U_tr_c32 @ f_tr_c64.astype(np.float32)).astype(np.float64)
    valid_u = u_ss >= 1e-12
    r2_tr_vec = np.zeros(k, dtype=np.float64)
    r2_tr_vec[valid_u] = (dots[valid_u] ** 2) / (u_ss[valid_u] * f_tr_ss)

    pass_tr = np.flatnonzero(r2_tr_vec >= min_r2_tr)
    if pass_tr.size == 0:
        return keep

    f_va_f = f_va.reshape(-1).astype(np.float64)
    a_i = dots[pass_tr] / f_tr_ss
    b_i = u_tr_mu[pass_tr] - a_i * f_tr_mu
    U_va_p = np.asarray(U_va[pass_tr], dtype=np.float64)
    y_hat = a_i[:, None] * f_va_f[None, :] + b_i[:, None]
    u_va_c = U_va_p - U_va_p.mean(axis=1, keepdims=True)
    sst = np.sum(u_va_c * u_va_c, axis=1)
    diff = U_va_p - y_hat
    sse = np.sum(diff * diff, axis=1)
    r2_va_p = np.where(sst >= 1e-12, 1.0 - sse / np.maximum(sst, 1e-12), 0.0)
    keep[pass_tr[r2_va_p >= min_r2_va]] = True
    return keep


def _make_isin_lut(vocab_sz: int, *arrs: np.ndarray) -> np.ndarray:
    """Allocate a reusable boolean LUT with `lut[-1]` permanently False for `-1` lag padding."""
    hi = max(1, int(vocab_sz))
    for a in arrs:
        if a.size:
            m = int(a.max()) + 1
            if m > hi:
                hi = m
    return np.zeros(hi + 1, dtype=bool)


def _fast_isin(
    arr: np.ndarray,
    tids: Sequence[int] | np.ndarray,
    lut: np.ndarray | None = None,
) -> np.ndarray:
    """O(N) membership mask replacing `np.isin` for integer token arrays (handles `-1` lag padding)."""
    if isinstance(tids, np.ndarray):
        n = int(tids.size)
        if n == 0:
            return np.zeros(arr.shape, dtype=bool)
        if n <= 4:
            tl = tids.tolist()
            if n == 1:
                return arr == tl[0]
            if n == 2:
                return (arr == tl[0]) | (arr == tl[1])
            if n == 3:
                return (arr == tl[0]) | (arr == tl[1]) | (arr == tl[2])
            return (arr == tl[0]) | (arr == tl[1]) | (arr == tl[2]) | (arr == tl[3])
    else:
        n = len(tids)
        if n == 0:
            return np.zeros(arr.shape, dtype=bool)
        if n == 1:
            return arr == tids[0]
        if n == 2:
            return (arr == tids[0]) | (arr == tids[1])
        if n == 3:
            return (arr == tids[0]) | (arr == tids[1]) | (arr == tids[2])
        if n == 4:
            return (arr == tids[0]) | (arr == tids[1]) | (arr == tids[2]) | (arr == tids[3])

    if lut is not None:
        lim = int(lut.shape[0]) - 1
        if isinstance(tids, np.ndarray):
            valid_t = tids[(tids >= 0) & (tids < lim)]
            if valid_t.size == 0:
                return np.zeros(arr.shape, dtype=bool)
        else:
            valid_t = [int(t) for t in tids if 0 <= int(t) < lim]
            if not valid_t:
                return np.zeros(arr.shape, dtype=bool)
        lut[valid_t] = True
        try:
            out = lut[arr]
        finally:
            lut[valid_t] = False
        return out
    return np.isin(arr, tids)


def _build_token_index(x_arr: np.ndarray) -> dict[int, np.ndarray]:
    """Map each non-negative token ID in `x_arr` to its flat positions (zero-copy index views)."""
    xf = x_arr.reshape(-1)
    if xf.size == 0:
        return {}
    valid_idx = np.nonzero(xf >= 0)[0]
    if valid_idx.size == 0:
        return {}
    vals = xf[valid_idx]
    order = np.argsort(vals, kind="mergesort")
    s_vals = vals[order]
    s_idx = valid_idx[order]
    u_toks, starts, counts = np.unique(s_vals, return_index=True, return_counts=True)
    return {
        int(t): s_idx[int(st) : int(st + cnt)]
        for t, st, cnt in zip(u_toks.tolist(), starts.tolist(), counts.tolist())
    }


def _excess_kurtosis(mat_nt: np.ndarray) -> np.ndarray:
    """Excess kurtosis per column `[N, U]` -> `[U]` (chunked <= 256 cols to bound peak memory)."""
    U = int(mat_nt.shape[1]) if mat_nt.ndim >= 2 else 0
    if U == 0 or int(mat_nt.shape[0]) == 0:
        return np.zeros(U, dtype=np.float64)
    out = np.empty(U, dtype=np.float64)
    col_chunk = 256
    for c0 in range(0, U, col_chunk):
        c1 = min(U, c0 + col_chunk)
        xc = np.array(mat_nt[:, c0:c1], dtype=np.float32, copy=True)
        xc -= xc.mean(axis=0, keepdims=True)
        np.square(xc, out=xc)
        v = np.maximum(xc.mean(axis=0), 1e-12)
        np.square(xc, out=xc)
        out[c0:c1] = (xc.mean(axis=0) / (v * v) - 3.0).astype(np.float64)
    return out


def _top_firing_tokens(
    act_tr: np.ndarray,
    x_tr: np.ndarray,
    *,
    max_tokens: int,
    q_hi: float = 0.96,
    min_count: int = 2,
    min_docs: int | None = None,
    q_hi_override: float | None = None,
    pos_map: dict[int, np.ndarray] | None = None,
    tok_counts: np.ndarray | None = None,
) -> list[int]:
    """Extract the dominant triggering token IDs for a positive-pole activation on train split `[:vs]`."""
    hi = float(q_hi_override) if q_hi_override is not None else float(np.quantile(act_tr, q_hi))
    if hi <= 1e-4:
        return []
    fired = act_tr >= hi
    is_2d = x_tr.ndim == 2 and act_tr.ndim == 2
    if is_2d:
        b_idx, t_idx = np.nonzero(fired)
        if b_idx.size < min_count:
            return []
        f_toks = x_tr[b_idx, t_idx]
        valid_f = f_toks >= 0
        if not valid_f.all():
            b_idx = b_idx[valid_f]
            f_toks = f_toks[valid_f]
    else:
        f_idx = np.nonzero(fired)[0]
        if f_idx.size < min_count:
            return []
        f_toks = x_tr[f_idx]
        f_toks = f_toks[f_toks >= 0]
        b_idx = None

    if f_toks.size < min_count:
        return []
    tids, cnts = np.unique(f_toks, return_counts=True)
    keep_c = cnts >= min_count
    tids, cnts = tids[keep_c], cnts[keep_c]
    if tids.size == 0:
        return []

    B_tr = int(x_tr.shape[0]) if is_2d else 1
    if min_docs is None:
        req_docs = 3 if B_tr >= 32 else (2 if B_tr >= 8 else 1)
    else:
        req_docs = max(1, int(min_docs))

    if is_2d and b_idx is not None:
        max_f_tok = int(f_toks.max()) + 1
        uniq_pairs = np.unique(b_idx.astype(np.int64) * max_f_tok + f_toks.astype(np.int64))
        pair_toks = uniq_pairs % max_f_tok
        u_pt, dc_pt = np.unique(pair_toks, return_counts=True)
        n_docs_arr = dc_pt[np.searchsorted(u_pt, tids)]
        if req_docs > 1:
            keep_d = n_docs_arr >= req_docs
            tids = tids[keep_d]
            n_docs_arr = n_docs_arr[keep_d]
            if tids.size == 0:
                return []
    else:
        n_docs_arr = cnts

    a_flat = act_tr.reshape(-1)
    if a_flat.size == 0:
        return []

    if pos_map is not None:
        ma_list: list[float] = []
        for t_i in tids.tolist():
            p_idx = pos_map.get(int(t_i))
            ma_list.append(float(a_flat[p_idx].mean()) if (p_idx is not None and p_idx.size > 0) else 0.0)
        ma_arr = np.asarray(ma_list, dtype=np.float64)
    else:
        x_flat = x_tr.reshape(-1)
        x_min = int(x_flat.min())
        if x_min < 0:
            valid_x = x_flat >= 0
            xv = x_flat[valid_x]
            av = a_flat[valid_x]
        else:
            xv = x_flat
            av = a_flat
        max_id = max(int(tids.max()), int(xv.max())) if xv.size else int(tids.max())
        if max_id <= 262_144:
            tot_cnt = (
                tok_counts
                if (tok_counts is not None and tok_counts.shape[0] > max_id)
                else np.bincount(xv, minlength=max_id + 1)
            )
            # Score only positions belonging to candidate `tids` (avoids full-[V] float64 bincount!)
            if tids.size <= 32:
                ma_list_f = []
                for t_i in tids.tolist():
                    denom = int(tot_cnt[t_i])
                    ma_list_f.append(float(av[xv == t_i].sum()) / max(denom, 1) if denom > 0 else 0.0)
                ma_arr = np.asarray(ma_list_f, dtype=np.float64)
            else:
                sum_a = np.bincount(xv, weights=av, minlength=max_id + 1)
                ma_arr = sum_a[tids] / np.maximum(tot_cnt[tids], 1)
        else:
            pos = np.searchsorted(tids, xv)
            in_t = (pos < tids.size) & (tids[np.minimum(pos, tids.size - 1)] == xv)
            pos_hit = pos[in_t]
            tot_cnt = np.bincount(pos_hit, minlength=tids.size)
            sum_a = np.bincount(pos_hit, weights=av[in_t], minlength=tids.size)
            ma_arr = sum_a / np.maximum(tot_cnt, 1)

    bg = float(np.mean(np.abs(act_tr))) + 1e-6
    keep_ma = ma_arr > 2.2 * bg
    if not keep_ma.any():
        return []
    t_keep = tids[keep_ma]
    sc_keep = ma_arr[keep_ma] * np.log1p(np.maximum(1, n_docs_arr[keep_ma]))
    order = np.argsort(-sc_keep, kind="mergesort")[:max_tokens]
    return [int(t) for t in t_keep[order].tolist()]


# --- Ordered & Tokenizer-Structural Predicate Basis (FM1-Clean, Weight-First) --------------------

_ORDERED_FAMILY_CACHE: dict[tuple[Any, Any, int], list[dict[str, Any]]] = {}
_STRUCTURAL_CLASS_CACHE: dict[tuple[Any, int, int], list[dict[str, Any]]] = {}


def _build_ordered_token_families(
    V: int,
    decode_token: Callable[[int], str] | None,
    encode_token: Callable[[str], list[int]] | None = None,
    *,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Discover natural ordered / periodic token families directly from the tokenizer vocabulary."""
    if decode_token is None or V < 16:
        return []
    tok_obj = shrdlu._load_hf_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    if tok_obj is not None:
        dec_key: Any = ("tok_id", id(tok_obj))
        enc_key: Any = None if encode_token is None else ("tok_id", id(tok_obj))
        fin_obj: Any = tok_obj
    else:
        dec_key = getattr(decode_token, "_tok_cache_key", decode_token)
        enc_key = None if encode_token is None else getattr(encode_token, "_tok_cache_key", encode_token)
        ref_d = getattr(decode_token, "_tok_cache_ref", None)
        fin_obj = ref_d() if ref_d is not None else None
    cache_key = (dec_key, enc_key, int(V))
    cached = _ORDERED_FAMILY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    specs: list[tuple[str, list[tuple[str, float]], int, int | None]] = [
        ("digit", [(str(k), k) for k in range(10)], 8, 10),
        ("space-digit", [(f" {k}", k) for k in range(10)], 8, 10),
        ("small-int", [(str(k), k) for k in range(20)], 12, None),
        ("indent", [(" " * k, k) for k in range(1, 9)], 4, None),
        ("month", [(f" {m}", k) for k, m in enumerate(months)], 10, 12),
        ("weekday", [(f" {d_s}", k) for k, d_s in enumerate(days)], 7, 7),
    ]

    str_to_id: dict[str, int] = {}
    if encode_token is not None:
        wanted = {s_k for _, items, _, _ in specs for s_k, _ in items}
        for s_k in wanted:
            try:
                ids = encode_token(s_k)
                if len(ids) == 1 and 0 <= int(ids[0]) < V and decode_token(int(ids[0])) == s_k:
                    str_to_id[s_k] = int(ids[0])
            except Exception:
                continue
    else:
        for tid in range(V):
            try:
                s = decode_token(tid)
            except Exception:
                continue
            if s and s not in str_to_id:
                str_to_id[s] = tid

    families: list[dict[str, Any]] = []
    for name, items, min_len, period in specs:
        tids: list[int] = []
        vals: list[float] = []
        for s_k, v_k in items:
            if s_k in str_to_id:
                tids.append(str_to_id[s_k])
                vals.append(float(v_k))
        if len(tids) >= min_len:
            vals_arr = np.asarray(vals, dtype=np.float64)
            X_lin = np.stack([vals_arr, np.ones_like(vals_arr)], axis=1)
            pinv_lin = np.linalg.pinv(X_lin)
            mod_bases: list[tuple[int, np.ndarray, np.ndarray]] = []
            for P in (2, 3, 4, 5, 7, 10, 12):
                if P > len(vals_arr) or P >= len(vals_arr) - 1:
                    continue
                ang = 2.0 * math.pi * vals_arr / float(P)
                X_f = np.stack([np.cos(ang), np.sin(ang), np.ones_like(vals_arr)], axis=1)
                mod_bases.append((P, X_f, np.linalg.pinv(X_f)))
            families.append({
                "name": name,
                "tok_ids": np.asarray(tids, dtype=np.int64),
                "vals": vals_arr,
                "period": period,
                "X_lin": X_lin,
                "pinv_lin": pinv_lin,
                "val_span": float(vals_arr.max() - vals_arr.min()),
                "mod_bases": mod_bases,
            })

    if len(_ORDERED_FAMILY_CACHE) >= 16:
        _ORDERED_FAMILY_CACHE.pop(next(iter(_ORDERED_FAMILY_CACHE)))
    _ORDERED_FAMILY_CACHE[cache_key] = families
    _register_cache_finalizer(fin_obj, _ORDERED_FAMILY_CACHE, cache_key)
    return families


def _build_structural_token_classes(
    V: int,
    decode_token: Callable[[int], str] | None,
    *,
    bos_id: int = 0,
    max_scan: int = 65536,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Deterministic zero-DOF tokenizer-structural & morphological token classes for weight-first S-lens testing.

    Classes: `bos`, `leading_space`, `subword_cont`, `capitalized`, `all_caps`, `ascii_digit`,
    `punct`, `whitespace`, `newline`, `open_bracket`, `close_bracket`.
    """
    if decode_token is None or V < 16:
        return []
    tok_obj = shrdlu._load_hf_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    if tok_obj is not None:
        dec_key: Any = ("tok_id", id(tok_obj))
        fin_obj: Any = tok_obj
    else:
        dec_key = getattr(decode_token, "_tok_cache_key", decode_token)
        ref_d = getattr(decode_token, "_tok_cache_ref", None)
        fin_obj = ref_d() if ref_d is not None else None
    cache_key = (dec_key, int(V), int(bos_id))
    cached = _STRUCTURAL_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    n_scan = min(int(V), max_scan)
    buckets: dict[str, list[int]] = {
        "bos": [int(bos_id)] if 0 <= int(bos_id) < V else [],
        "leading_space": [],
        "subword_cont": [],
        "capitalized": [],
        "all_caps": [],
        "ascii_digit": [],
        "punct": [],
        "whitespace": [],
        "newline": [],
        "open_bracket": [],
        "close_bracket": [],
    }
    open_br = {"(", "[", "{", "<"}
    close_br = {")", "]", "}", ">"}
    for tid in range(n_scan):
        try:
            s = decode_token(tid)
        except Exception:
            continue
        if not isinstance(s, str) or not s:
            continue
        st = s.strip()
        if "\n" in s or "\r" in s:
            buckets["newline"].append(tid)
        elif s.isspace():
            buckets["whitespace"].append(tid)
        if not st:
            continue
        if st in open_br:
            buckets["open_bracket"].append(tid)
        elif st in close_br:
            buckets["close_bracket"].append(tid)
        if all(not ch.isalnum() and not ch.isspace() for ch in st):
            buckets["punct"].append(tid)
        if st.isascii() and st.isdigit():
            buckets["ascii_digit"].append(tid)
        if s.startswith(" ") and st[0].isalpha():
            buckets["leading_space"].append(tid)
        if not s[0].isspace() and s.isalpha() and s.islower():
            buckets["subword_cont"].append(tid)
        if st.isalpha() and len(st) >= 2 and st.isupper():
            buckets["all_caps"].append(tid)
        elif st[0].isupper() and (len(st) == 1 or st[1:].islower()):
            buckets["capitalized"].append(tid)

    classes: list[dict[str, Any]] = []
    for cname, tids in buckets.items():
        if len(tids) >= 1 and len(tids) < n_scan - 1:
            classes.append({
                "name": cname,
                "tok_ids": np.asarray(tids, dtype=np.int64),
            })

    if len(_STRUCTURAL_CLASS_CACHE) >= 16:
        _STRUCTURAL_CLASS_CACHE.pop(next(iter(_STRUCTURAL_CLASS_CACHE)))
    _STRUCTURAL_CLASS_CACHE[cache_key] = classes
    _register_cache_finalizer(fin_obj, _STRUCTURAL_CLASS_CACHE, cache_key)
    return classes


def _prepare_ordered_families(
    families: list[dict[str, Any]],
    x_tr: np.ndarray,
    x_va: np.ndarray,
) -> list[dict[str, Any]]:
    """Precompute `(m_tr, m_va, v_tr, v_va)` once per family for a `(x_tr, x_va)` batch."""
    if not families:
        return []
    max_tid = max((int(f["tok_ids"].max()) + 1 for f in families if f["tok_ids"].size), default=1)
    isin_lut = _make_isin_lut(max_tid, x_tr, x_va)
    prepared: list[dict[str, Any]] = []
    for fam in families:
        tids = fam["tok_ids"]
        vals = fam["vals"]
        m_tr = _fast_isin(x_tr, tids, isin_lut)
        m_va = _fast_isin(x_va, tids, isin_lut)
        if int(m_tr.sum()) < 6 or int(m_va.sum()) < 4:
            continue
        if len(set(x_tr[m_tr].tolist())) < 4 or len(set(x_va[m_va].tolist())) < 3:
            continue
        v_tr = np.zeros(x_tr.shape, dtype=np.float64)
        v_va = np.zeros(x_va.shape, dtype=np.float64)
        for t_i, v_i in zip(tids.tolist(), vals.tolist()):
            v_tr[x_tr == t_i] = v_i
            v_va[x_va == t_i] = v_i
        pf = dict(fam)
        pf["m_tr"] = m_tr
        pf["m_va"] = m_va
        pf["v_tr"] = v_tr
        pf["v_va"] = v_va
        prepared.append(pf)
    return prepared


def _detect_value_manifold(
    s_read_vec: np.ndarray | None,
    act_tr: np.ndarray,
    act_va: np.ndarray,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    families: list[dict[str, Any]],
    *,
    tlit_fn: Callable[[int], Any],
    min_weight_r2: float = 0.85,
    min_val_corr: float = 0.65,
    sr_std_override: float | None = None,
    sr_fam_vals: list[np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Weight-first ordered linear & Fourier-modular manifold detector in `S`-space (Detector A)."""
    if not families:
        return None
    if sr_fam_vals is not None and sr_std_override is not None:
        sr = None
        sr_std = float(sr_std_override)
    else:
        assert s_read_vec is not None
        sr = np.asarray(s_read_vec, dtype=np.float64).reshape(-1)
        sr_std = float(np.std(sr))
    if sr_std < 1e-8:
        return None

    def _corr_on(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        av, bv = a[m], b[m]
        ac, bc = av - av.mean(), bv - bv.mean()
        den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
        return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0

    # Select winning family + model strictly on train `x_tr` (with internal train split when `vs >= 4`);
    # evaluate held-out `x_va` ONCE on the single train-selected winner!
    vs_tr = int(act_tr.shape[0]) if act_tr.ndim >= 1 else 0
    h_tr = vs_tr // 2 if vs_tr >= 4 else 0

    def _train_select_corr(a_t: np.ndarray, f_t: np.ndarray, m_t: np.ndarray) -> tuple[float, float]:
        """Return `(r_tr_full, r_sel)` strictly from train (internal split when sufficient hits exist)."""
        r_full = _corr_on(a_t, f_t, m_t)
        if h_tr >= 2:
            m_a, m_b = m_t[:h_tr], m_t[h_tr:]
            if int(m_a.sum()) >= 3 and int(m_b.sum()) >= 3:
                r_a = _corr_on(a_t[:h_tr], f_t[:h_tr], m_a)
                r_b = _corr_on(a_t[h_tr:], f_t[h_tr:], m_b)
                if r_a * r_b <= 0:
                    return r_full, 0.0
                return r_full, abs(r_b)
        return r_full, abs(r_full)

    best_cand: dict[str, Any] | None = None
    best_tr_score = 0.0
    for fi, fam in enumerate(families):
        tids = fam["tok_ids"]
        vals = fam["vals"]
        if sr_fam_vals is not None:
            y_w = np.asarray(sr_fam_vals[fi], dtype=np.float64)
        else:
            assert sr is not None
            if int(tids.max()) >= sr.size:
                continue
            y_w = sr[tids]
        y_wc = y_w - y_w.mean()
        sst_w = float(np.sum(y_wc ** 2))
        if sst_w < 1e-10:
            continue

        if "pinv_lin" in fam:
            X_lin = fam["X_lin"]
            coef_l = fam["pinv_lin"] @ y_w
            val_span = fam["val_span"]
        else:
            X_lin = np.stack([vals, np.ones_like(vals)], axis=1)
            coef_l, *_ = np.linalg.lstsq(X_lin, y_w, rcond=None)
            val_span = float(vals.max() - vals.min())
        yhat_l = X_lin @ coef_l
        r2_lin = 1.0 - float(np.sum((y_w - yhat_l) ** 2)) / sst_w
        span_z = abs(float(coef_l[0] * val_span)) / sr_std
        lin_pass = (r2_lin >= min_weight_r2 and span_z >= 2.0)

        mod_hits: list[tuple[int, float, float]] = []
        if "mod_bases" in fam:
            for P, X_f, pinv_f in fam["mod_bases"]:
                coef_f = pinv_f @ y_w
                yhat_f = X_f @ coef_f
                r2_mod = 1.0 - float(np.sum((y_w - yhat_f) ** 2)) / sst_w
                amp_z = float(math.hypot(coef_f[0], coef_f[1])) / sr_std
                if r2_mod >= max(min_weight_r2 + 0.03, r2_lin + 0.12) and amp_z >= 1.5:
                    mod_hits.append((P, r2_mod, math.atan2(float(coef_f[1]), float(coef_f[0]))))
        else:
            for P in (2, 3, 4, 5, 7, 10, 12):
                if P > len(vals) or P >= len(vals) - 1:
                    continue
                ang = 2.0 * math.pi * vals / float(P)
                X_f = np.stack([np.cos(ang), np.sin(ang), np.ones_like(vals)], axis=1)
                coef_f, *_ = np.linalg.lstsq(X_f, y_w, rcond=None)
                yhat_f = X_f @ coef_f
                r2_mod = 1.0 - float(np.sum((y_w - yhat_f) ** 2)) / sst_w
                amp_z = float(math.hypot(coef_f[0], coef_f[1])) / sr_std
                if r2_mod >= max(min_weight_r2 + 0.03, r2_lin + 0.12) and amp_z >= 1.5:
                    mod_hits.append((P, r2_mod, math.atan2(float(coef_f[1]), float(coef_f[0]))))

        if not lin_pass and not mod_hits:
            continue

        if "m_tr" in fam:
            m_tr, v_tr = fam["m_tr"], fam["v_tr"]
        else:
            m_tr = _fast_isin(x_tr, tids)
            if int(m_tr.sum()) < 6 or len(set(x_tr[m_tr].tolist())) < 4:
                continue
            v_tr = np.zeros_like(act_tr, dtype=np.float64)
            for t_i, v_i in zip(tids.tolist(), vals.tolist()):
                v_tr[x_tr == t_i] = v_i

        if lin_pass:
            r_tr, r_sel = _train_select_corr(act_tr, v_tr, m_tr)
            sc_c = r2_lin * r_sel
            if r_sel > 0.0 and sc_c > best_tr_score:
                best_tr_score = sc_c
                best_cand = {
                    "fam": fam, "tids": tids, "vals": vals,
                    "mode": "linear", "period": None, "phi": 0.0,
                    "weight_r2": r2_lin, "r_tr": r_tr,
                    "m_tr": m_tr, "v_tr": v_tr,
                }

        for P, r2_mod, phi in mod_hits:
            mv_tr = np.mod(v_tr, P)
            f_tr = np.cos(2.0 * math.pi * mv_tr / float(P) - phi)
            r_tr, r_sel = _train_select_corr(act_tr, f_tr, m_tr)
            sc_c = r2_mod * r_sel
            if r_sel > 0.0 and sc_c > best_tr_score:
                best_tr_score = sc_c
                best_cand = {
                    "fam": fam, "tids": tids, "vals": vals,
                    "mode": f"mod-{P}", "period": P, "phi": phi,
                    "weight_r2": r2_mod, "r_tr": r_tr,
                    "m_tr": m_tr, "v_tr": v_tr, "mv_tr": mv_tr,
                }

    if best_cand is None:
        return None

    # Evaluate held-out `x_va` ONCE on the train-selected winner!
    fam_w = best_cand["fam"]
    tids_w = best_cand["tids"]
    vals_w = best_cand["vals"]
    if "m_va" in fam_w:
        m_va, v_va = fam_w["m_va"], fam_w["v_va"]
    else:
        m_va = _fast_isin(x_va, tids_w)
        if int(m_va.sum()) < 4 or len(set(x_va[m_va].tolist())) < 3:
            return None
        v_va = np.zeros_like(act_va, dtype=np.float64)
        for t_i, v_i in zip(tids_w.tolist(), vals_w.tolist()):
            v_va[x_va == t_i] = v_i

    P_w = best_cand["period"]
    r_tr_w = float(best_cand["r_tr"])
    w_r2 = float(best_cand["weight_r2"])
    if P_w is None:
        r_va = _corr_on(act_va, v_va, m_va)
        if not (r_tr_w * r_va > 0 and abs(r_va) >= min_val_corr):
            return None
        branches: list[Any] = [
            [tlit_fn(int(t)), int(v) if float(v).is_integer() else float(v)]
            for t, v in zip(tids_w.tolist(), vals_w.tolist())
        ]
        branches.append(["else", 0])
        return {
            "kind": "value-manifold",
            "family": fam_w["name"],
            "mode": "linear",
            "period": None,
            "expr": ["case", "in", *branches],
            "weight_r2": round(w_r2, 4),
            "val_corr": round(r_va, 4),
            "sym_tr": best_cand["v_tr"],
            "sym_va": v_va,
            "mask_tr": best_cand["m_tr"],
            "mask_va": m_va,
            "gloss": f"linear {fam_w['name']} axis (wR2={w_r2:.2f}, r_val={r_va:.2f})",
        }

    mv_va = np.mod(v_va, P_w)
    f_va = np.cos(2.0 * math.pi * mv_va / float(P_w) - float(best_cand["phi"]))
    r_va = _corr_on(act_va, f_va, m_va)
    if not (r_tr_w * r_va > 0 and abs(r_va) >= min_val_corr):
        return None
    branches = [
        [tlit_fn(int(t)), int(v) if float(v).is_integer() else float(v)]
        for t, v in zip(tids_w.tolist(), vals_w.tolist())
    ]
    branches.append(["else", 0])
    return {
        "kind": "modular-manifold",
        "family": fam_w["name"],
        "mode": f"mod-{P_w}",
        "period": P_w,
        "expr": ["%", ["case", "in", *branches], P_w],
        "weight_r2": round(w_r2, 4),
        "val_corr": round(r_va, 4),
        "sym_tr": best_cand["mv_tr"],
        "sym_va": mv_va,
        "mask_tr": best_cand["m_tr"],
        "mask_va": m_va,
        "gloss": f"mod-{P_w} {fam_w['name']} manifold (wR2={w_r2:.2f}, r_val={r_va:.2f})",
    }


def _detect_structural_class_batch(
    sr_t: torch.Tensor,
    struct_classes: list[dict[str, Any]],
    *,
    min_z: float = 2.5,
    max_rep_tokens: int = 16,
) -> list[tuple[str, list[int], float] | None]:
    """Weight-first test of tokenizer-structural token classes on a batched `[K, V]` S-lens tensor.

    Returns per row either `(class_name, top_representative_toks<=16, z_score)` or `None`.
    """
    K_rows, V = int(sr_t.shape[0]), int(sr_t.shape[1])
    out: list[tuple[str, list[int], float] | None] = [None] * K_rows
    if K_rows == 0 or not struct_classes:
        return out
    srf = sr_t.float()
    mu = srf.mean(dim=-1)
    sd = srf.std(dim=-1, correction=0).clamp_min(1e-8)
    best_z = torch.full((K_rows,), float(min_z), dtype=torch.float32, device=srf.device)
    best_cls_idx = torch.full((K_rows,), -1, dtype=torch.long, device=srf.device)

    for ci, sc in enumerate(struct_classes):
        tids_t = sc.get("tids_t")
        if tids_t is None or int(tids_t.numel()) == 0:
            continue
        c_mean = srf.index_select(1, tids_t).mean(dim=-1)
        z_c = (c_mean - mu) / sd
        better = z_c > best_z
        best_z = torch.where(better, z_c, best_z)
        best_cls_idx = torch.where(better, torch.full_like(best_cls_idx, ci), best_cls_idx)

    hits = (best_cls_idx >= 0).nonzero(as_tuple=False).flatten().cpu().tolist()
    if not hits:
        return out
    bz_cpu = best_z.cpu().tolist()
    bc_cpu = best_cls_idx.cpu().tolist()
    for ri in hits:
        ci = int(bc_cpu[ri])
        sc = struct_classes[ci]
        tids_t = sc["tids_t"]
        vals_c = srf[ri].index_select(0, tids_t)
        k_take = min(max_rep_tokens, int(tids_t.numel()))
        top_loc = torch.topk(vals_c, k=k_take, largest=True, sorted=True).indices
        rep_toks = tids_t.index_select(0, top_loc).cpu().tolist()
        out[ri] = (str(sc["name"]), [int(t) for t in rep_toks], float(bz_cpu[ri]))
    return out


# --- Spectral S-Lens & Parseval Sharp-Target Extractors ------------------------------------------

def _spectral_s_read_tokens(
    s_read_vec: np.ndarray,
    *,
    max_tokens: int = 16,
    min_kurtosis: float = 20.0,
    min_z: float = 5.5,
    min_gap_ratio: float = 1.25,
) -> list[int]:
    """Weight-first spectral S-lens class extraction directly from `W_E @ (S_l @ w_read)` `[V]`."""
    v64 = np.asarray(s_read_vec, dtype=np.float64).reshape(-1)
    V = v64.size
    if V < 64:
        return []
    mu = float(v64.mean())
    vc = v64 - mu
    var = float(np.mean(vc * vc))
    if var < 1e-12:
        return []
    std = math.sqrt(var)
    kurt = float(np.mean(vc ** 4) / (var * var) - 3.0)
    if kurt < min_kurtosis:
        return []
    z = vc / std
    hi_idx = np.where(z >= min_z)[0]
    if hi_idx.size < 1 or hi_idx.size > max_tokens * 2:
        return []
    order = hi_idx[np.argsort(-z[hi_idx])][:max_tokens]
    mask_out = np.ones(V, dtype=bool)
    mask_out[order] = False
    z_out = float(z[mask_out].max()) if mask_out.any() else 0.0
    if float(z[order[-1]]) < max(min_z, z_out * min_gap_ratio):
        return []
    return [int(i) for i in order.tolist()]


@torch.no_grad()
def _spectral_s_read_tokens_batch(
    V_t: torch.Tensor,
    *,
    max_tokens: int = 16,
    min_kurtosis: float = 20.0,
    min_z: float = 5.5,
    min_gap_ratio: float = 1.25,
    row_chunk: int = 128,
) -> list[tuple[list[int], list[int]]]:
    """Batched on-device `_spectral_s_read_tokens` for BOTH `(+v, -v)` without copying `[K, V]` to CPU."""
    K_rows, V = int(V_t.shape[0]), int(V_t.shape[1])
    out: list[tuple[list[int], list[int]]] = [([], []) for _ in range(K_rows)]
    if K_rows == 0 or V < 64:
        return out
    k_lim = min(V, max_tokens * 2 + 1)

    def _check_sorted_top(vals_np: np.ndarray, idx_np: np.ndarray) -> list[int]:
        hi_cnt = int(np.sum(vals_np >= min_z))
        if hi_cnt < 1 or hi_cnt > max_tokens * 2:
            return []
        m_take = min(hi_cnt, max_tokens)
        z_out = float(vals_np[m_take]) if m_take < len(vals_np) else 0.0
        if float(vals_np[m_take - 1]) < max(min_z, z_out * min_gap_ratio):
            return []
        return [int(i) for i in idx_np[:m_take].tolist()]

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        vf = V_t[s:e].float()
        vc = vf - vf.mean(dim=-1, keepdim=True)
        var = vc.square().mean(dim=-1)
        kurt = vc.square().square().mean(dim=-1) / var.square().clamp_min(1e-24) - 3.0
        alive_m = (var >= 1e-12) & (kurt >= min_kurtosis)
        z_all = vc / var.clamp_min(1e-12).sqrt().unsqueeze(-1)
        p_vals, p_idx = torch.topk(z_all, k_lim, dim=-1, largest=True, sorted=True)
        n_vals, n_idx = torch.topk(-z_all, k_lim, dim=-1, largest=True, sorted=True)
        vals_pack = torch.cat([alive_m.float().unsqueeze(-1), p_vals, n_vals], dim=-1).cpu().numpy()
        idx_pack = torch.cat([p_idx, n_idx], dim=-1).cpu().numpy()
        for r_i in range(e - s):
            if vals_pack[r_i, 0] < 0.5:
                continue
            out[s + r_i] = (
                _check_sorted_top(vals_pack[r_i, 1 : 1 + k_lim], idx_pack[r_i, :k_lim]),
                _check_sorted_top(vals_pack[r_i, 1 + k_lim :], idx_pack[r_i, k_lim:]),
            )
    return out


@torch.no_grad()
def _select_sharp_targets_batch(
    U_t: torch.Tensor,
    *,
    d_model: int = 0,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
    min_z: float = 5.0,
    row_chunk: int = 128,
) -> list[tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]]:
    """Batched on-device `_select_sharp_targets` returning `((+u result), (-u result))` per row."""
    K_rows, C = int(U_t.shape[0]), int(U_t.shape[1])
    if K_rows == 0:
        return []
    k = min(max_targets, C)
    p_scale = float(C / d_model) if (d_model > 0 and C > d_model) else 1.0
    z_req = min(min_z, max(1.5, 0.55 * math.sqrt(max(1, C - 1)))) if C <= 64 else min_z
    out: list[tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = []

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        uf = U_t[s:e].float()
        tot_e = uf.square().sum(dim=-1)
        mu = uf.mean(dim=-1)
        std = uf.std(dim=-1, correction=0) + 1e-12
        pos_vals, pos_idx = torch.topk(uf, k, dim=-1, largest=True, sorted=True)
        neg_vals, neg_idx = torch.topk(uf, k, dim=-1, largest=False, sorted=True)

        # Pack into 2 CPU transfers per chunk (1 float32, 1 int64)
        f_pack = torch.cat([tot_e.unsqueeze(-1), mu.unsqueeze(-1), std.unsqueeze(-1), pos_vals, neg_vals], dim=-1).cpu().numpy()
        i_pack = torch.cat([pos_idx, neg_idx], dim=-1).cpu().numpy()

        for r in range(e - s):
            te = float(f_pack[r, 0])
            if te < 1e-12:
                none_r = ("none", [], 0.0, 0.0)
                out.append((none_r, none_r))
                continue
            mu_r = float(f_pack[r, 1])
            std_r = float(f_pack[r, 2])
            pvs = f_pack[r, 3 : 3 + k].tolist()
            nvs = f_pack[r, 3 + k :].tolist()
            pis = i_pack[r, :k].tolist()
            nis = i_pack[r, k:].tolist()

            pos_z = (pvs[0] - mu_r) / std_r if pvs else 0.0
            pos_keep: list[int] = []
            pos_sq = 0.0
            pos_sum = 0.0
            p_th = 0.65 * pvs[0]
            p_zth = mu_r + 3.0 * std_r
            for idx_v, v in zip(pis, pvs):
                if v > p_th and v > p_zth:
                    pos_keep.append(int(idx_v))
                    pos_sq += v * v
                    pos_sum += v
            if not pos_keep and pvs[0] > 0.0:
                pos_keep = [int(pis[0])]
                pos_sq = pvs[0] * pvs[0]
                pos_sum = pvs[0]
            pos_e = p_scale * pos_sq / te if pos_keep else 0.0
            pos_mean = pos_sum / len(pos_keep) if pos_keep else 0.0

            neg_z = (mu_r - nvs[0]) / std_r if nvs else 0.0
            neg_keep: list[int] = []
            neg_sq = 0.0
            neg_sum = 0.0
            n_th = 0.65 * nvs[0]
            n_zth = mu_r - 3.0 * std_r
            for idx_v, v in zip(nis, nvs):
                if v < n_th and v < n_zth:
                    neg_keep.append(int(idx_v))
                    neg_sq += v * v
                    neg_sum += -v
            if not neg_keep and nvs[0] < 0.0:
                neg_keep = [int(nis[0])]
                neg_sq = nvs[0] * nvs[0]
                neg_sum = -nvs[0]
            neg_e = p_scale * neg_sq / te if neg_keep else 0.0
            neg_mean = neg_sum / len(neg_keep) if neg_keep else 0.0

            if pos_e >= neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
                r_pos = ("boost", pos_keep, min(1.0, pos_e), pos_mean)
            elif neg_e > pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
                r_pos = ("suppress", neg_keep, min(1.0, neg_e), neg_mean)
            else:
                r_pos = ("none", [], min(1.0, max(pos_e, neg_e)), 0.0)

            if neg_e >= pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
                r_neg = ("boost", neg_keep, min(1.0, neg_e), neg_mean)
            elif pos_e > neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
                r_neg = ("suppress", pos_keep, min(1.0, pos_e), pos_mean)
            else:
                r_neg = ("none", [], min(1.0, max(pos_e, neg_e)), 0.0)

            out.append((r_pos, r_neg))
    return out


def _select_sharp_targets(
    u_vec: np.ndarray,
    *,
    d_model: int = 0,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
    min_z: float = 5.0,
) -> tuple[str, list[int], float, float]:
    """Parseval-normalized sharpness check on a `[C]` logit projection vector."""
    u64 = u_vec.astype(np.float64)
    tot_e = float(np.sum(u64 ** 2))
    if tot_e < 1e-12:
        return "none", [], 0.0, 0.0
    C = len(u64)
    k = min(max_targets, C)
    mu = float(u64.mean())
    std = float(u64.std()) + 1e-12
    p_scale = float(C / d_model) if (d_model > 0 and C > d_model) else 1.0

    pos_idx = np.argpartition(-u64, k - 1)[:k]
    pos_idx = pos_idx[np.argsort(-u64[pos_idx])]
    pos_vals = u64[pos_idx]
    pos_z = float((pos_vals[0] - mu) / std) if len(pos_vals) else 0.0
    pos_keep = [int(i) for i, v in zip(pos_idx.tolist(), pos_vals.tolist()) if v > 0.65 * float(pos_vals[0]) and v > mu + 3.0 * std]
    if not pos_keep and pos_vals[0] > 0:
        pos_keep = [int(pos_idx[0])]
    pos_e = float(p_scale * np.sum(u64[pos_keep] ** 2) / tot_e) if pos_keep else 0.0

    neg_idx = np.argpartition(u64, k - 1)[:k]
    neg_idx = neg_idx[np.argsort(u64[neg_idx])]
    neg_vals = u64[neg_idx]
    neg_z = float((mu - neg_vals[0]) / std) if len(neg_vals) else 0.0
    neg_keep = [int(i) for i, v in zip(neg_idx.tolist(), neg_vals.tolist()) if v < 0.65 * float(neg_vals[0]) and v < mu - 3.0 * std]
    if not neg_keep and neg_vals[0] < 0:
        neg_keep = [int(neg_idx[0])]
    neg_e = float(p_scale * np.sum(u64[neg_keep] ** 2) / tot_e) if neg_keep else 0.0

    z_req = min(min_z, max(1.5, 0.55 * math.sqrt(max(1, C - 1)))) if C <= 64 else min_z
    if pos_e >= neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
        return "boost", pos_keep, min(1.0, pos_e), float(np.mean(u64[pos_keep]))
    if neg_e > pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
        return "suppress", neg_keep, min(1.0, neg_e), float(np.mean(-u64[neg_keep]))
    return "none", [], min(1.0, max(pos_e, neg_e)), 0.0


@torch.no_grad()
def _extract_slens_peaks_batch(
    V_t: torch.Tensor,
    *,
    max_tokens: int = 12,
    row_chunk: int = 256,
) -> list[tuple[list[int], list[int]]]:
    """On-device sharp positive/negative token peak extractor (zero `[K, V]` CPU copy)."""
    K_rows, V = int(V_t.shape[0]), int(V_t.shape[1])
    out: list[tuple[list[int], list[int]]] = [([], []) for _ in range(K_rows)]
    if K_rows == 0 or V < 2:
        return out
    k_lim = min(V, max_tokens + 4)
    z_min = 3.0 if V >= 256 else (2.0 if V >= 32 else 1.4)

    def _pick_peak(vals_np: np.ndarray, idx_np: np.ndarray) -> list[int]:
        hi = int(np.sum(vals_np >= z_min))
        if hi < 1:
            return []
        m_cap = min(hi, max_tokens)
        if m_cap == 1:
            return [int(idx_np[0])]
        best_k = m_cap
        best_ratio = 1.25
        for kk in range(1, min(m_cap + 1, len(vals_np))):
            if kk < len(vals_np):
                nxt = max(float(vals_np[kk]), 0.1)
                ratio = float(vals_np[kk - 1]) / nxt
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_k = kk
        return [int(i) for i in idx_np[:best_k].tolist()]

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        vf = V_t[s:e].float()
        vc = vf - vf.mean(dim=-1, keepdim=True)
        std = vc.square().mean(dim=-1).sqrt()
        alive_m = std >= 1e-6
        z_all = vc / std.clamp_min(1e-6).unsqueeze(-1)
        p_vals, p_idx = torch.topk(z_all, k_lim, dim=-1, largest=True, sorted=True)
        n_vals, n_idx = torch.topk(-z_all, k_lim, dim=-1, largest=True, sorted=True)
        vals_pack = torch.cat([alive_m.float().unsqueeze(-1), p_vals, n_vals], dim=-1).cpu().numpy()
        idx_pack = torch.cat([p_idx, n_idx], dim=-1).cpu().numpy()
        for r_i in range(e - s):
            if vals_pack[r_i, 0] < 0.5:
                continue
            out[s + r_i] = (
                _pick_peak(vals_pack[r_i, 1 : 1 + k_lim], idx_pack[r_i, :k_lim]),
                _pick_peak(vals_pack[r_i, 1 + k_lim :], idx_pack[r_i, k_lim:]),
            )
    return out


def _r_read_batch_tensor_for_layer(
    rs_lenses: lens.RSLenses | None,
    l: int,
    site: str,
    W_read: np.ndarray,
    W_U_dt: torch.Tensor,
    *,
    bank_w: float = 1.0,
) -> torch.Tensor:
    """Batched on-device R-lens read projection `W_read @ G.T @ R.T @ W_U.T`."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    if W_read.shape[0] == 0:
        return torch.empty((0, int(W_U_dt.shape[0])), dtype=dt, device=dev)
    if rs_lenses is None:
        vt = torch.as_tensor(np.ascontiguousarray(W_read * bank_w, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_U_dt.T
    return rs_lenses.r_draft_read_batch_tensor(l, site, W_read, W_U_dt)


# --- Single-Site Delta Skip Helpers --------------------------------------------------------------

def _filter_downstream_inject(
    lst: asm.Listing,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None,
    min_site_idx: int,
) -> dict[tuple[int, str], torch.Tensor] | None:
    """Keep only `inject_resid` entries at sites `>= min_site_idx` so resumed runs never double-inject."""
    if not inject_resid:
        return None
    order = interp._site_order(lst.n_layers, lst.mlp_dim)
    out: dict[tuple[int, str], torch.Tensor] = {}
    for (li, ki), vt in inject_resid.items():
        s_i = f"L{li} mlp" if (ki == "mlp" and lst.mlp_dim > 0) else f"L{li} attn"
        if order.get(s_i, -1) >= min_site_idx:
            out[(li, ki)] = vt
    return out or None


def _try_single_site_delta_spec(
    lst: asm.Listing,
    ablate: dict[str, Any] | None,
    extra_inject: dict[tuple[int, str], torch.Tensor] | None = None,
    patch_route: dict | None = None,
    patch_B: dict | None = None,
) -> tuple[int, str, list[tuple[int, Any]]] | None:
    """If an intervention only touches OV or MLP units at ONE `(layer, sublayer)`, return `(l, sub, col_vals)`."""
    if patch_route or patch_B:
        return None
    target_l: int | None = None
    target_sub: str | None = None
    col_vals: list[tuple[int, Any]] = []
    if ablate:
        for k_ab, v_ab in ablate.items():
            parts = str(k_ab).split()
            if len(parts) != 3 or not parts[0].startswith("L"):
                return None
            l = int(parts[0][1:])
            if not (0 <= l < lst.n_layers):
                return None
            ly = lst.layers[l]
            if parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                if not (0 <= h < ly.heads and 0 <= c < ly.head_dim):
                    return None
                sub = "attn"
                col = h * ly.head_dim + c
            elif parts[1] == "MLP":
                m = int(parts[2])
                if not (0 <= m < ly.mlp.shape[0]):
                    return None
                sub = "mlp"
                col = m
            else:
                return None
            if target_l is None:
                target_l, target_sub = l, sub
            elif l != target_l or sub != target_sub:
                return None
            col_vals.append((col, v_ab))
    if extra_inject:
        for (l_i, sub_i) in extra_inject:
            if target_l is None:
                target_l, target_sub = int(l_i), str(sub_i)
            elif int(l_i) != target_l or str(sub_i) != target_sub:
                return None
    if target_l is None or target_sub is None:
        return None
    return target_l, target_sub, col_vals


def _run_single_site_delta_chunk(
    lst: asm.Listing,
    prep: interp.PreparedListing,
    x_chunk: torch.Tensor,
    base_run: interp.Run,
    b0: int,
    b1: int,
    spec: tuple[int, str, list[tuple[int, Any]]],
    *,
    extra_inj_chunk: torch.Tensor | None,
    base_inject_chunk: dict[tuple[int, str], torch.Tensor] | None,
    dev: torch.device,
    dt: torch.dtype,
    return_hidden: bool = False,
) -> torch.Tensor | None:
    """Rank-`k` single-site OV/MLP delta skip: compute `+delta` and advance directly to `next_site`."""
    l, sublayer, col_vals = spec
    act_key = "ov" if sublayer == "attn" else "mlp"
    if l >= len(base_run.layers) or act_key not in base_run.layers[l]:
        return None
    order = interp._site_order(lst.n_layers, lst.mlp_dim)
    site_names = list(order)
    site = f"L{l} {sublayer}"
    if site not in order:
        return None
    site_idx = order[site]
    next_idx = site_idx + 1
    next_site = site_names[next_idx]
    use_br = lst.routing_block_size > 0
    if use_br:
        if getattr(base_run, "br_banks", None) is None or getattr(base_run, "br_state", None) is None:
            return None
    else:
        if next_site not in base_run.resid:
            return None

    act_base = base_run.layers[l][act_key][b0:b1]
    B_c, Tq = int(act_base.shape[0]), int(act_base.shape[1])
    delta: torch.Tensor | None = None
    if col_vals:
        cols = [c for c, _ in col_vals]
        base_cols = act_base[:, :, cols].to(device=dev, dtype=dt)
        vals_list: list[torch.Tensor] = []
        for _, v in col_vals:
            if isinstance(v, torch.Tensor):
                vt = v if (v.device == dev and v.dtype == dt) else v.to(device=dev, dtype=dt)
                if vt.ndim == 0:
                    vt = vt.expand(B_c, Tq)
                elif vt.ndim == 1:
                    if int(vt.shape[0]) == Tq:
                        vt = vt.unsqueeze(0).expand(B_c, Tq)
                    elif int(vt.shape[0]) == 1:
                        vt = vt.expand(B_c, Tq)
                    else:
                        vt = vt[-1:].unsqueeze(0).expand(B_c, Tq)
                else:
                    if int(vt.shape[1]) != Tq and Tq == 1:
                        vt = vt[:, -1:]
                    if int(vt.shape[0]) == 1 and B_c > 1:
                        vt = vt.expand(B_c, Tq)
                vals_list.append(vt)
            else:
                vals_list.append(torch.full((B_c, Tq), float(v), device=dev, dtype=dt))
        val_cols = torch.stack(vals_list, dim=-1)
        pl = prep.layers[l]
        if sublayer == "attn":
            W_out = pl.Wo if pl.Wo is not None else torch.as_tensor(
                np.ascontiguousarray(lst.layers[l].ov[:, :, 2].reshape(-1, lst.d)), device=dev, dtype=dt
            )
        else:
            W_out = pl.W_mlp_d if pl.W_mlp_d is not None else torch.as_tensor(
                np.ascontiguousarray(lst.layers[l].mlp[:, 2]), device=dev, dtype=dt
            )
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long)
        delta = (val_cols - base_cols) @ W_out.index_select(0, cols_t)

    if extra_inj_chunk is not None:
        inj_t = extra_inj_chunk if (extra_inj_chunk.device == dev and extra_inj_chunk.dtype == dt) else extra_inj_chunk.to(device=dev, dtype=dt)
        if int(inj_t.shape[1]) != Tq and Tq == 1:
            inj_t = inj_t[:, -1:]
        delta = inj_t if delta is None else (delta + inj_t)
    if delta is None:
        return None

    down_inj = _filter_downstream_inject(lst, base_inject_chunk, next_idx)
    if use_br:
        base_c = _slice_br_run(base_run, b0, b1, dev, dt, (site, next_site))
        ns, br_init = interp.br_state_with_delta(lst, base_c, site, delta)
        return interp.interpret(
            lst, x_chunk, start_site=ns, br_init=br_init,
            inject_resid=down_inj, logits_only=True, return_hidden=return_hidden, prepared=prep,
        ).logits

    r_next = base_run.resid[next_site][b0:b1].to(device=dev, dtype=dt) + delta
    if next_site == "output":
        nr_out = F.rms_norm(r_next, (lst.d,), None, interp.EPS)
        if return_hidden:
            return nr_out[:, -1:] if lst.readout == "last" else nr_out
        lg_out = nr_out @ prep.reads.T
        return lg_out[:, -1] if lst.readout == "last" else lg_out
    return interp.interpret(
        lst, x_chunk, start_site=next_site, r_init=r_next,
        inject_resid=down_inj, logits_only=True, return_hidden=return_hidden, prepared=prep,
    ).logits


# --- Shared Per-Layer LiftContext & Fast Device-Resident Unit Recruitment ------------------------

@dataclass
class _LayerRecruitCache:
    """Device-resident per-layer activation cache for O(1) matvec 1D OLS recruitment (CUDA & MPS)."""

    layer: int
    device: torch.device
    Tq: int
    vs: int
    unit_names: list[str]
    name_to_col: dict[str, int]
    A_tr_c: torch.Tensor       # [N_tr, U] float32 centered train activations
    A_tr_mean: torch.Tensor    # [1, U] float32 train means
    sst_tr: torch.Tensor       # [U] float32 train sum of squares
    A_va: torch.Tensor         # [N_va, U] float32 val activations
    n_ov: int = 0
    ov_mask: torch.Tensor | None = None    # [U] bool on device
    mlp_mask: torch.Tensor | None = None   # [U] bool on device
    live_mask: torch.Tensor | None = None  # [U] bool persistent on device
    _synced_raw: set[str] = field(default_factory=set)
    _col_excl_cnt: dict[int, int] = field(default_factory=dict)


@torch.no_grad()
def build_layer_recruit_cache(
    lst: asm.Listing,
    base_run: interp.Run,
    layer: int,
    vs: int,
    *,
    device: torch.device | None = None,
) -> _LayerRecruitCache | None:
    """Build `_LayerRecruitCache` ONCE per layer on CUDA, MPS, or CPU."""
    if not (0 <= layer < lst.n_layers):
        return None
    ly = lst.layers[layer]
    ly_run = base_run.layers[layer] if layer < len(base_run.layers) else {}
    ov_t = ly_run.get("ov")
    mlp_t = ly_run.get("mlp")
    ref_t = ov_t if isinstance(ov_t, torch.Tensor) else mlp_t
    if not isinstance(ref_t, torch.Tensor):
        return None
    B_tot = int(ref_t.shape[0])
    tqs = [int(t.shape[1]) for t in (ov_t, mlp_t) if isinstance(t, torch.Tensor)]
    Tq = min(tqs)
    if vs <= 0 or vs >= B_tot:
        return None

    # Support CUDA AND MPS directly! (1D matvec needs zero QR/pinv.)
    if device is not None and device.type in ("cuda", "mps"):
        calc_dev = device
    elif ref_t.device.type in ("cuda", "mps"):
        calc_dev = ref_t.device
    else:
        calc_dev = torch.device("cpu")

    unit_names: list[str] = []
    ov_idx: list[int] = []
    mlp_idx: list[int] = []
    if isinstance(ov_t, torch.Tensor):
        D = ly.head_dim
        ov_live = ly.ov[:, :, 2].any(axis=-1).reshape(-1)
        for u in np.flatnonzero(ov_live).tolist():
            h_i, c_i = divmod(int(u), D)
            unit_names.append(f"L{layer} OV {h_i}.{c_i}")
            ov_idx.append(int(u))
    if isinstance(mlp_t, torch.Tensor) and ly.mlp.shape[0] > 0:
        mlp_live = ly.mlp[:, 2].any(axis=-1)
        for m in np.flatnonzero(mlp_live).tolist():
            unit_names.append(f"L{layer} MLP {int(m)}")
            mlp_idx.append(int(m))
    if not unit_names:
        return None

    a_tr_parts: list[torch.Tensor] = []
    a_va_parts: list[torch.Tensor] = []
    if ov_idx and isinstance(ov_t, torch.Tensor):
        oi = torch.as_tensor(ov_idx, dtype=torch.long, device=ov_t.device)
        ov_sl = ov_t[:, -Tq:] if int(ov_t.shape[1]) > Tq else ov_t
        a_tr_parts.append(ov_sl[:vs].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(ov_sl[vs:].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device="cpu", dtype=torch.float32))
    if mlp_idx and isinstance(mlp_t, torch.Tensor):
        mi = torch.as_tensor(mlp_idx, dtype=torch.long, device=mlp_t.device)
        mlp_sl = mlp_t[:, -Tq:] if int(mlp_t.shape[1]) > Tq else mlp_t
        a_tr_parts.append(mlp_sl[:vs].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(mlp_sl[vs:].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device="cpu", dtype=torch.float32))

    A_tr = torch.cat(a_tr_parts, dim=1) if len(a_tr_parts) > 1 else a_tr_parts[0]
    del a_tr_parts
    A_va = torch.cat(a_va_parts, dim=1) if len(a_va_parts) > 1 else a_va_parts[0]
    del a_va_parts
    A_tr_mean = A_tr.mean(dim=0, keepdim=True)
    A_tr.sub_(A_tr_mean)
    A_tr_c = A_tr
    sst_tr = A_tr_c.square().sum(dim=0)
    U_tot = len(unit_names)
    n_ov = len(ov_idx)
    ov_mask = torch.zeros(U_tot, dtype=torch.bool, device=calc_dev)
    if n_ov > 0:
        ov_mask[:n_ov] = True
    mlp_mask = ~ov_mask
    live_mask = torch.ones(U_tot, dtype=torch.bool, device=calc_dev)
    return _LayerRecruitCache(
        layer=layer,
        device=calc_dev,
        Tq=Tq,
        vs=vs,
        unit_names=unit_names,
        name_to_col={nm: idx for idx, nm in enumerate(unit_names)},
        A_tr_c=A_tr_c,
        A_tr_mean=A_tr_mean,
        sst_tr=sst_tr,
        A_va=A_va,
        n_ov=n_ov,
        ov_mask=ov_mask,
        mlp_mask=mlp_mask,
        live_mask=live_mask,
    )


@torch.no_grad()
def _sync_recruit_live_mask(
    cache: _LayerRecruitCache,
    excluded_units: set[str],
    seed_base: set[str],
    site_filter: str | None,
) -> torch.Tensor:
    """Incrementally sync persistent GPU `cache.live_mask` in O(|delta|) and apply `site_filter` & `seed_base`."""
    U_tot = len(cache.unit_names)
    if cache.live_mask is None:
        cache.live_mask = torch.ones(U_tot, dtype=torch.bool, device=cache.device)
        cache._synced_raw.clear()
        cache._col_excl_cnt.clear()

    raw_added = excluded_units - cache._synced_raw
    raw_removed = cache._synced_raw - excluded_units
    if raw_added or raw_removed:
        to_false: list[int] = []
        to_true: list[int] = []
        name_to_col = cache.name_to_col
        cnts = cache._col_excl_cnt
        for u in raw_added:
            bu = u[:-1] if (isinstance(u, str) and u and u[-1] in "+-") else str(u).rstrip("+-")
            col = name_to_col.get(bu)
            if col is not None:
                prev = cnts.get(col, 0)
                cnts[col] = prev + 1
                if prev == 0:
                    to_false.append(col)
        for u in raw_removed:
            bu = u[:-1] if (isinstance(u, str) and u and u[-1] in "+-") else str(u).rstrip("+-")
            col = name_to_col.get(bu)
            if col is not None:
                prev = cnts.get(col, 0)
                if prev <= 1:
                    cnts.pop(col, None)
                    to_true.append(col)
                else:
                    cnts[col] = prev - 1
        if to_false:
            cache.live_mask[torch.as_tensor(to_false, dtype=torch.long, device=cache.device)] = False
        if to_true:
            cache.live_mask[torch.as_tensor(to_true, dtype=torch.long, device=cache.device)] = True
        cache._synced_raw.update(raw_added)
        cache._synced_raw.difference_update(raw_removed)

    mask = cache.live_mask
    if site_filter == "ov":
        if cache.ov_mask is not None:
            mask = mask & cache.ov_mask
    elif site_filter == "mlp":
        if cache.mlp_mask is not None:
            mask = mask & cache.mlp_mask

    if seed_base:
        seed_cols = [cache.name_to_col[nm] for nm in seed_base if nm in cache.name_to_col]
        if seed_cols:
            if mask is cache.live_mask:
                mask = mask.clone()
            mask[torch.as_tensor(seed_cols, dtype=torch.long, device=cache.device)] = False
    return mask


@torch.no_grad()
def recruit_units_for_features(
    lst: asm.Listing,
    base_run: interp.Run,
    layer: int,
    feats_tr: np.ndarray,
    feats_va: np.ndarray,
    vs: int,
    seed_units: list[str],
    excluded_units: set[str],
    *,
    min_r2_tr: float = 0.35,
    min_r2_va: float = 0.30,
    max_units: int = 48,
    device: torch.device | None = None,
    layer_cache: _LayerRecruitCache | None = None,
    site_filter: str | None = None,
) -> list[str]:
    """Recruit co-firing OV/MLP units in `layer` via fast 1D matvec (CUDA/MPS) or tiny normal eqs.

    Strictly zero `x_val` peeking: selects top recruits on `[:vs]`, fits OLS strictly on `[:vs]`,
    and keeps only recruits passing `r2_va >= min_r2_va` on `[vs:]`.
    """
    dedup_seeds: list[str] = []
    seed_base: set[str] = set()
    for u in seed_units:
        bu = str(u).rstrip("+-")
        if bu not in seed_base:
            seed_base.add(bu)
            dedup_seeds.append(str(u))

    budget = max(0, int(max_units) - len(dedup_seeds))
    if budget <= 0 or not (0 <= layer < lst.n_layers):
        return dedup_seeds

    cache = layer_cache if (layer_cache is not None and layer_cache.layer == layer and layer_cache.vs == vs) else build_layer_recruit_cache(
        lst, base_run, layer, vs, device=device
    )
    if cache is None:
        return dedup_seeds

    calc_dev = cache.device
    Tq = cache.Tq
    U_tot = len(cache.unit_names)

    live_mask = _sync_recruit_live_mask(cache, excluded_units, seed_base, site_filter)

    f_tr_arr = np.asarray(feats_tr, dtype=np.float32)
    f_va_arr = np.asarray(feats_va, dtype=np.float32)
    if f_tr_arr.ndim == 2 and f_tr_arr.shape[0] == vs and f_tr_arr.shape[1] >= Tq:
        if Tq == 1 and f_tr_arr.shape[1] > 1:
            f_tr_arr = f_tr_arr[:, -1:]
            f_va_arr = f_va_arr[:, -1:]
        if f_tr_arr.shape[1] == Tq:
            f_tr_arr = f_tr_arr[..., None]
            f_va_arr = f_va_arr[..., None]
    elif f_tr_arr.ndim == 3 and Tq == 1 and f_tr_arr.shape[1] > 1:
        f_tr_arr = f_tr_arr[:, -1:, :]
        f_va_arr = f_va_arr[:, -1:, :]
    elif f_tr_arr.ndim == 1:
        f_tr_arr = f_tr_arr[:, None]
        f_va_arr = f_va_arr[:, None]
    F_dim = int(f_tr_arr.shape[-1])
    X_tr = torch.as_tensor(np.ascontiguousarray(f_tr_arr.reshape(-1, F_dim)), dtype=torch.float32, device=calc_dev)
    X_va = torch.as_tensor(np.ascontiguousarray(f_va_arr.reshape(-1, F_dim)), dtype=torch.float32, device=calc_dev)

    if X_tr.shape[0] != cache.A_tr_c.shape[0] or X_va.shape[0] != cache.A_va.shape[0]:
        return dedup_seeds

    # Fast exact 1D OLS path: ONE matvec `x_c @ A_tr_c` directly on CUDA or MPS!
    if F_dim == 1:
        x_tr_1 = X_tr[:, 0]
        x_m = x_tr_1.mean()
        x_c = x_tr_1 - x_m
        xss = (x_c * x_c).sum()
        if float(xss.item()) < 1e-12:
            return dedup_seeds
        dots = x_c @ cache.A_tr_c  # [U]
        r2_tr = torch.where(
            live_mask & (cache.sst_tr > 1e-10),
            (dots * dots) / (xss * cache.sst_tr.clamp_min(1e-12)),
            torch.zeros(U_tot, dtype=torch.float32, device=calc_dev),
        )
        cand_mask = live_mask & (r2_tr >= float(min_r2_tr))
        if not bool(cand_mask.any().item()):
            return dedup_seeds
        hit_idx = cand_mask.nonzero(as_tuple=False).flatten()
        hit_scores = r2_tr.index_select(0, hit_idx)
        k_sel = min(budget, int(hit_idx.numel()))
        top_pos = torch.topk(hit_scores, k=k_sel, largest=True, sorted=True).indices
        rec_idx = hit_idx.index_select(0, top_pos)

        slopes = dots.index_select(0, rec_idx) / xss  # [k_sel]
        x_va_c = X_va[:, 0] - x_m
        rec_idx_cpu_t = rec_idx.cpu()
        A_va_sel = cache.A_va.index_select(1, rec_idx_cpu_t).to(device=calc_dev, dtype=torch.float32)
        A_va_hat = x_va_c.unsqueeze(1) * slopes.unsqueeze(0) + cache.A_tr_mean.index_select(1, rec_idx)
        sse_va = (A_va_sel - A_va_hat).square().sum(dim=0)
        sst_va = (A_va_sel - A_va_sel.mean(dim=0, keepdim=True)).square().sum(dim=0)
        r2_va = torch.where(
            sst_va > 1e-10,
            1.0 - sse_va / sst_va.clamp_min(1e-12),
            torch.zeros_like(sst_va),
        )
        rec_idx_cpu = rec_idx_cpu_t.tolist()
        r2_va_cpu = r2_va.cpu().tolist()
        out = list(dedup_seeds)
        for ci, rv in zip(rec_idx_cpu, r2_va_cpu):
            if rv >= float(min_r2_va):
                out.append(cache.unit_names[int(ci)])
        return out

    # Multi-feature `F_dim > 1`: tiny `[F, F]` normal equations (works cleanly on CPU/CUDA/MPS!)
    X_tr_mean = X_tr.mean(dim=0, keepdim=True)
    X_tr_c = X_tr - X_tr_mean
    col_norm = X_tr_c.norm(dim=0)
    keep_f = col_norm > 1e-7
    if not bool(keep_f.any().item()):
        return dedup_seeds
    X_tr_c = X_tr_c[:, keep_f]
    X_va_c = (X_va - X_tr_mean)[:, keep_f]
    F_eff = int(X_tr_c.shape[1])

    # Compute tiny `[F_eff, F_eff]` Gram + `[F_eff, U]` RHS on device, solve tiny `[F_eff, F_eff]` on CPU if MPS
    G_ff = X_tr_c.T @ X_tr_c
    XtA = X_tr_c.T @ cache.A_tr_c  # [F_eff, U]
    ridge = 1e-6 * float(G_ff.diagonal().mean().clamp_min(1e-6).item())
    G_reg = G_ff + ridge * torch.eye(F_eff, dtype=torch.float32, device=calc_dev)
    if calc_dev.type == "mps":
        W_all = torch.linalg.solve(G_reg.cpu(), XtA.cpu()).to(calc_dev)
    else:
        W_all = torch.linalg.solve(G_reg, XtA)
    # Explained SS = sum_f W_all[f, u] * XtA[f, u]
    ss_exp = (W_all * XtA).sum(dim=0).clamp_min(0.0)
    r2_tr = torch.where(
        live_mask & (cache.sst_tr > 1e-10),
        ss_exp / cache.sst_tr.clamp_min(1e-12),
        torch.zeros(U_tot, dtype=torch.float32, device=calc_dev),
    )
    cand_mask = live_mask & (r2_tr >= float(min_r2_tr))
    if not bool(cand_mask.any().item()):
        return dedup_seeds
    hit_idx = cand_mask.nonzero(as_tuple=False).flatten()
    hit_scores = r2_tr.index_select(0, hit_idx)
    k_sel = min(budget, int(hit_idx.numel()))
    top_pos = torch.topk(hit_scores, k=k_sel, largest=True, sorted=True).indices
    rec_idx = hit_idx.index_select(0, top_pos)

    W_rec = W_all.index_select(1, rec_idx)
    rec_idx_cpu_t = rec_idx.cpu()
    A_va_sel = cache.A_va.index_select(1, rec_idx_cpu_t).to(device=calc_dev, dtype=torch.float32)
    A_va_hat = X_va_c @ W_rec + cache.A_tr_mean.index_select(1, rec_idx)
    sse_va = (A_va_sel - A_va_hat).square().sum(dim=0)
    sst_va = (A_va_sel - A_va_sel.mean(dim=0, keepdim=True)).square().sum(dim=0)
    r2_va = torch.where(
        sst_va > 1e-10,
        1.0 - sse_va / sst_va.clamp_min(1e-12),
        torch.zeros_like(sst_va),
    )
    rec_idx_cpu = rec_idx_cpu_t.tolist()
    r2_va_cpu = r2_va.cpu().tolist()
    out = list(dedup_seeds)
    for ci, rv in zip(rec_idx_cpu, r2_va_cpu):
        if rv >= float(min_r2_va):
            out.append(cache.unit_names[int(ci)])
    return out


_SUB_ATTN = 0
_SUB_MLP = 1
_SUB_OTHER = 2


def _normalize_struct_classes_dev(
    struct_classes: list[dict[str, Any]] | None,
    dev: torch.device,
) -> list[dict[str, Any]]:
    if not struct_classes:
        return []
    out: list[dict[str, Any]] = []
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
            out.append({**sc_d, "tids_t": tids_t})
    return out


class LiftContext:
    """Shared per-layer cache across Dual-Lens lifters (zero duplicate S-lens / bGDN unroll / recruitment / quantiles)."""

    def __init__(
        self,
        lst: asm.Listing,
        base_run: interp.Run,
        vs: int,
        dev: torch.device,
        dt: torch.dtype,
        W_E_dt: torch.Tensor,
        rs_lenses: lens.RSLenses | None,
        layer_act_cpu_fn: Callable[[int, str], np.ndarray],
        evict_cpu_fn: Callable[[int], None] | None = None,
        x_tr: np.ndarray | None = None,
        shared_io: dict[str, Any] | None = None,
        struct_classes: list[dict[str, Any]] | None = None,
    ) -> None:
        self.lst = lst
        self.base_run = base_run
        self.vs = vs
        self.dev = dev
        self.dt = dt
        self.W_E_dt = W_E_dt
        self.rs_lenses = rs_lenses
        self._layer_act_cpu_fn = layer_act_cpu_fn
        self._evict_cpu_fn = evict_cpu_fn
        self._shared_io = shared_io
        self._default_struct_classes: list[dict[str, Any]] = _normalize_struct_classes_dev(struct_classes, dev)
        self._recruit_caches: dict[int, _LayerRecruitCache | None] = {}
        self._bgdn_unroll: dict[int, tuple[lens.UnrolledBGDN, np.ndarray] | None] = {}
        self._mlp_slens: dict[int, dict[str, Any]] = {}
        self._ov_slens: dict[int, dict[str, Any]] = {}
        self._qhi_cache: dict[tuple[int, str, float], tuple[np.ndarray, np.ndarray]] = {}
        self._top_toks_cache: dict[tuple[int, str, int, int, int, float], list[int]] = {}
        self._upstream_pool_cache: dict[tuple[int, str, int, str, int], dict[str, Any]] = {}
        self._ema_raw_cache: dict[tuple[int, str, int, str, int], torch.Tensor] = {}
        self._ema_scan_cache: dict[tuple[int, str, int, str, int, float], torch.Tensor] = {}
        self._x_tr_ref: np.ndarray | None = None
        self._doc_tok_index: tuple[Any, ...] | None = None
        self._lag_x_tr: dict[int, np.ndarray] = {}
        self._lag_pos_maps: dict[int, dict[int, np.ndarray]] = {}
        self._lag_tok_counts: dict[int, np.ndarray] = {}
        # Append-only GPU stream table for O(delta) upstream_pool & _rank_upstream_streams
        self._st_dict_id: int = 0
        self._st_x_shape: tuple[int, int] | None = None
        self._st_dev: torch.device | None = None
        self._st_seen_total: int = 0
        self._st_n: int = 0
        self._st_cap: int = 0
        self.S_act_norm: torch.Tensor | None = None   # [cap, N_tr] float32 on _st_dev
        self.S_wdir_norm: torch.Tensor | None = None  # [cap, d] float32 on _st_dev
        self.S_has_wdir: np.ndarray = np.zeros(0, dtype=bool)
        self.S_var: np.ndarray = np.zeros(0, dtype=np.float32)
        self.S_layer: np.ndarray = np.zeros(0, dtype=np.int64)
        self.S_sub: np.ndarray = np.zeros(0, dtype=np.int8)
        self.S_kind: list[str] = []
        self.S_names: list[str] = []
        if x_tr is not None:
            self.set_x_tr(x_tr)

    def set_struct_classes(self, struct_classes: list[dict[str, Any]] | None) -> None:
        self._default_struct_classes = _normalize_struct_classes_dev(struct_classes, self.dev)

    def _reset_stream_table(self) -> None:
        self._st_dict_id = 0
        self._st_x_shape = None
        self._st_dev = None
        self._st_seen_total = 0
        self._st_n = 0
        self._st_cap = 0
        self.S_act_norm = None
        self.S_wdir_norm = None
        self.S_has_wdir = np.zeros(0, dtype=bool)
        self.S_var = np.zeros(0, dtype=np.float32)
        self.S_layer = np.zeros(0, dtype=np.int64)
        self.S_sub = np.zeros(0, dtype=np.int8)
        self.S_kind = []
        self.S_names = []

    @torch.no_grad()
    def _sync_stream_table(
        self,
        stream_info: dict[str, dict[str, Any]],
        x_tr_shape: tuple[int, int],
        calc_dev: torch.device,
    ) -> int:
        """Append ONLY new delta entries from `stream_info` into the GPU stream table in O(delta)."""
        tgt_shape = tuple(x_tr_shape)
        cur_len = len(stream_info)
        if (
            self._st_dict_id != id(stream_info)
            or self._st_x_shape != tgt_shape
            or self._st_dev != calc_dev
            or cur_len < self._st_seen_total
        ):
            self._reset_stream_table()
            self._st_dict_id = id(stream_info)
            self._st_x_shape = tgt_shape
            self._st_dev = calc_dev

        if cur_len == self._st_seen_total:
            return self._st_n

        d = int(self.lst.d)
        N_tr = int(tgt_shape[0]) * int(tgt_shape[1])
        new_names: list[str] = []
        new_acts: list[np.ndarray] = []
        new_wdirs: list[np.ndarray] = []
        new_has_wd: list[bool] = []
        new_layers: list[int] = []
        new_subs: list[int] = []
        new_kinds: list[str] = []
        zero_d = np.zeros(d, dtype=np.float32)

        for sn, si in itertools.islice(stream_info.items(), self._st_seen_total, None):
            act_tr = si.get("act_tr")
            if act_tr is None or tuple(act_tr.shape) != tgt_shape:
                continue
            new_names.append(sn)
            new_acts.append(np.asarray(act_tr, dtype=np.float32).reshape(-1))
            wd = si.get("write_dir")
            if wd is not None:
                wd_arr = np.asarray(wd, dtype=np.float32).reshape(-1)
                if wd_arr.shape[0] == d:
                    new_wdirs.append(wd_arr)
                    new_has_wd.append(True)
                else:
                    new_wdirs.append(zero_d)
                    new_has_wd.append(False)
            else:
                new_wdirs.append(zero_d)
                new_has_wd.append(False)
            new_layers.append(int(si.get("layer", -1)))
            ssub = str(si.get("sublayer", ""))
            new_subs.append(_SUB_ATTN if ssub == "attn" else (_SUB_MLP if ssub == "mlp" else _SUB_OTHER))
            new_kinds.append(str(si.get("kind", "")))

        self._st_seen_total = cur_len
        delta = len(new_names)
        if delta == 0:
            return self._st_n

        old_n = self._st_n
        new_n = old_n + delta
        if new_n > self._st_cap:
            new_cap = max(256, self._st_cap * 2)
            while new_cap < new_n:
                new_cap *= 2
            act_buf = torch.empty((new_cap, N_tr), dtype=torch.float32, device=calc_dev)
            wd_buf = torch.empty((new_cap, d), dtype=torch.float32, device=calc_dev)
            has_wd_buf = np.zeros(new_cap, dtype=bool)
            var_buf = np.zeros(new_cap, dtype=np.float32)
            lyr_buf = np.zeros(new_cap, dtype=np.int64)
            sub_buf = np.zeros(new_cap, dtype=np.int8)
            if old_n > 0:
                assert self.S_act_norm is not None and self.S_wdir_norm is not None
                act_buf[:old_n].copy_(self.S_act_norm[:old_n])
                wd_buf[:old_n].copy_(self.S_wdir_norm[:old_n])
                has_wd_buf[:old_n] = self.S_has_wdir[:old_n]
                var_buf[:old_n] = self.S_var[:old_n]
                lyr_buf[:old_n] = self.S_layer[:old_n]
                sub_buf[:old_n] = self.S_sub[:old_n]
            self.S_act_norm = act_buf
            self.S_wdir_norm = wd_buf
            self.S_has_wdir = has_wd_buf
            self.S_var = var_buf
            self.S_layer = lyr_buf
            self.S_sub = sub_buf
            self._st_cap = new_cap

        assert self.S_act_norm is not None and self.S_wdir_norm is not None
        act_t = torch.as_tensor(np.ascontiguousarray(np.stack(new_acts, axis=0)), dtype=torch.float32, device=calc_dev)
        act_c = act_t - act_t.mean(dim=1, keepdim=True)
        ss_t = act_c.square().sum(dim=1)
        var_t = ss_t / float(max(1, N_tr))
        norm_t = ss_t.sqrt()
        act_norm = torch.where(
            norm_t.unsqueeze(1) > 1e-12,
            act_c / norm_t.unsqueeze(1).clamp_min(1e-12),
            torch.zeros_like(act_c),
        )
        self.S_act_norm[old_n:new_n].copy_(act_norm)
        self.S_var[old_n:new_n] = var_t.cpu().numpy()

        wd_t = torch.as_tensor(np.ascontiguousarray(np.stack(new_wdirs, axis=0)), dtype=torch.float32, device=calc_dev)
        wd_n = wd_t.norm(dim=-1, keepdim=True)
        wd_norm = torch.where(wd_n > 1e-12, wd_t / wd_n.clamp_min(1e-12), torch.zeros_like(wd_t))
        self.S_wdir_norm[old_n:new_n].copy_(wd_norm)
        self.S_has_wdir[old_n:new_n] = np.asarray(new_has_wd, dtype=bool)
        self.S_layer[old_n:new_n] = np.asarray(new_layers, dtype=np.int64)
        self.S_sub[old_n:new_n] = np.asarray(new_subs, dtype=np.int8)
        self.S_kind.extend(new_kinds)
        self.S_names.extend(new_names)
        self._st_n = new_n
        return new_n

    def set_x_tr(self, x_tr: np.ndarray) -> None:
        self._x_tr_ref = x_tr
        self._doc_tok_index = None
        T_tr = int(x_tr.shape[1]) if x_tr.ndim == 2 else 1
        self._lag_x_tr = {k: _lag_arr(x_tr, k) for k in range(min(4, T_tr))}
        self._lag_pos_maps = {k: _build_token_index(arr) for k, arr in self._lag_x_tr.items()}
        self._lag_tok_counts = {}
        for k, arr in self._lag_x_tr.items():
            xf = arr.reshape(-1)
            xv = xf[xf >= 0] if (xf.size and int(xf.min()) < 0) else xf
            if xv.size and int(xv.max()) <= 262_144:
                self._lag_tok_counts[k] = np.bincount(xv, minlength=int(xv.max()) + 1)

    def doc_token_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Cached per-`x_tr` document-token incidence index (computed ONCE across all layers/heads/channels)."""
        if self._doc_tok_index is not None:
            return self._doc_tok_index
        x_tr = self._x_tr_ref
        if x_tr is None or x_tr.ndim != 2 or x_tr.shape[0] < 4 or x_tr.size == 0:
            return None
        max_tid_tr = int(x_tr.max()) + 1
        if max_tid_tr <= 0:
            return None
        vs_loc = int(x_tr.shape[0])
        b_rep = np.broadcast_to(np.arange(vs_loc, dtype=np.int64)[:, None], x_tr.shape).reshape(-1)
        x_f_tr = x_tr.reshape(-1)
        val_f = x_f_tr >= 0
        if not val_f.any():
            return None
        pairs_dt = np.unique(b_rep[val_f] * max_tid_tr + x_f_tr[val_f])
        p_docs = pairs_dt // max_tid_tr
        p_toks = pairs_dt % max_tid_tr
        u_dt, inv_dt, n_docs_dt = np.unique(p_toks, return_inverse=True, return_counts=True)
        keep_dt = (n_docs_dt >= 2) & (n_docs_dt <= max(2, int(0.80 * vs_loc)))
        u_k = u_dt[keep_dt]
        n_docs_k = n_docs_dt[keep_dt].astype(np.float64)
        inv_sqrt_n_docs_k = 1.0 / np.sqrt(np.maximum(n_docs_k, 1.0))
        self._doc_tok_index = (p_docs, u_dt, inv_dt, n_docs_dt, keep_dt, u_k, n_docs_k, inv_sqrt_n_docs_k)
        return self._doc_tok_index

    def lag_pos_map(self, lag: int) -> dict[int, np.ndarray] | None:
        return self._lag_pos_maps.get(lag)

    def lag_tok_counts(self, lag: int) -> np.ndarray | None:
        return self._lag_tok_counts.get(lag)

    @torch.no_grad()
    def layer_q_hi(self, l: int, act_key: str, q_hi: float = 0.96) -> tuple[np.ndarray, np.ndarray]:
        """Precompute per-unit `q_hi` thresholds for ALL units (`+` and `-` poles) in ONE device `torch.topk`!"""
        q_k = round(float(q_hi), 4)
        key = (l, act_key, q_k)
        cached = self._qhi_cache.get(key)
        if cached is not None:
            return cached
        act_t = self.base_run.layers[l][act_key][: self.vs].detach()
        U = int(act_t.shape[-1])
        A_flat = act_t.reshape(-1, U).to(device=self.dev, dtype=torch.float32)
        N = int(A_flat.shape[0])
        if N <= 0:
            z = np.zeros(U, dtype=np.float32)
            self._qhi_cache[key] = (z, z)
            return z, z
        # Exact rank matching `np.quantile(..., q_hi)` upper-tail threshold via one `topk`
        k_pos = max(1, min(N, int(math.floor((1.0 - q_k) * (N - 1))) + 1))
        pos_q = torch.topk(A_flat, k=k_pos, dim=0, largest=True, sorted=True).values[-1]
        neg_q = torch.topk(-A_flat, k=k_pos, dim=0, largest=True, sorted=True).values[-1]
        both = torch.stack([pos_q, neg_q], dim=0).cpu().numpy()
        res = (both[0], both[1])
        self._qhi_cache[key] = res
        return res

    def top_firing_tokens(
        self,
        l: int,
        act_key: str,
        unit: int,
        sgn: int,
        lag: int,
        act_tr_p: np.ndarray,
        x_tr_lag: np.ndarray,
        *,
        max_tokens: int,
        q_hi: float = 0.96,
        min_count: int = 2,
    ) -> list[int]:
        """Memoized `_top_firing_tokens` using batched `layer_q_hi` and precomputed per-lag `pos_map`."""
        q_k = round(float(q_hi), 4)
        ckey = (l, act_key, int(unit), 1 if sgn > 0 else -1, int(lag), q_k)
        cached = self._top_toks_cache.get(ckey)
        if cached is not None:
            return cached[:max_tokens]
        pos_q, neg_q = self.layer_q_hi(l, act_key, q_hi=q_k)
        q_ovr = float(pos_q[unit] if sgn > 0 else neg_q[unit]) if (0 <= unit < pos_q.shape[0]) else None
        pmap = self._lag_pos_maps.get(lag)
        tcnt = self._lag_tok_counts.get(lag)
        toks = _top_firing_tokens(
            act_tr_p, x_tr_lag,
            max_tokens=max(24, max_tokens), q_hi=q_k, min_count=min_count,
            q_hi_override=q_ovr, pos_map=pmap, tok_counts=tcnt,
        )
        self._top_toks_cache[ckey] = toks
        return toks[:max_tokens]

    def recruit_cache(self, l: int) -> _LayerRecruitCache | None:
        if l not in self._recruit_caches:
            # Cap VRAM residency to LRU=1 layer so multi-layer sweeps never accumulate A_tr_c across layers.
            self._recruit_caches.clear()
            self._recruit_caches[l] = build_layer_recruit_cache(
                self.lst, self.base_run, l, self.vs, device=self.dev
            )
        return self._recruit_caches[l]

    def evict_cpu(self, l: int) -> None:
        """Evict cached float32 CPU activations for layer `l` immediately after lifting finishes."""
        if self._evict_cpu_fn is not None:
            self._evict_cpu_fn(l)

    def bgdn_slot_ov(self, l: int) -> np.ndarray | None:
        if l not in self._bgdn_unroll:
            ly = self.lst.layers[l]
            if ly.mixer != "bgdn" or f"L{l} attn" not in self.base_run.resid:
                self._bgdn_unroll[l] = None
            else:
                try:
                    r_in_sub = self.base_run.resid[f"L{l} attn"][: min(self.vs, 8)].to(self.dev)
                    un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                    s_ov = lens.bgdn_slot_to_ov_energy(un_l).detach().cpu().numpy()
                    self._bgdn_unroll[l] = (un_l, s_ov)
                except Exception:
                    self._bgdn_unroll[l] = None
        pair = self._bgdn_unroll[l]
        return None if pair is None else pair[1]

    @torch.no_grad()
    def _sr_chunk_site(self, l: int, site: str, W_c: np.ndarray, W_E_sub: torch.Tensor | None = None) -> torch.Tensor:
        we = self.W_E_dt if W_E_sub is None else W_E_sub
        if self.rs_lenses is not None:
            return self.rs_lenses.s_read_batch_tensor(l, site, W_c, we)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=self.dev, dtype=self.dt) @ we.T

    def _mlp_slens_persist_key(self, l: int) -> tuple[Any, ...]:
        ly = self.lst.layers[l]
        rs = self.rs_lenses
        s_ptr = int(rs.S_mlp[l].ctypes.data) if (rs is not None and l < len(rs.S_mlp)) else 0
        return (
            int(l),
            id(rs) if rs is not None else 0,
            s_ptr,
            int(ly.mlp.ctypes.data),
            tuple(ly.mlp.shape),
            float(ly.mlp[:, 0].sum()),
            float(ly.mlp[:, 1].sum()),
            int(self.W_E_dt.data_ptr()),
        )

    def _ov_slens_persist_key(self, l: int) -> tuple[Any, ...]:
        ly = self.lst.layers[l]
        rs = self.rs_lenses
        s_ptr = int(rs.S_attn[l].ctypes.data) if (rs is not None and l < len(rs.S_attn)) else 0
        return (
            int(l),
            id(rs) if rs is not None else 0,
            s_ptr,
            int(ly.ov.ctypes.data),
            tuple(ly.ov.shape),
            float(ly.ov[:, :, 0].sum()),
            float(ly.ov[:, :, 1].sum()),
            int(self.W_E_dt.data_ptr()),
        )

    @torch.no_grad()
    def _project_fam_mats(
        self,
        l: int,
        site: str,
        W_mat: np.ndarray,
        fam_tids_t: list[torch.Tensor],
    ) -> list[np.ndarray]:
        """Project `W_mat` `[K, d]` ONLY onto the tiny subset of ordered-family token embeddings."""
        lens_f = [int(t.numel()) for t in fam_tids_t]
        tot_f = sum(lens_f)
        if tot_f <= 0 or W_mat.shape[0] == 0:
            return [np.zeros((W_mat.shape[0], n_f), dtype=np.float32) for n_f in lens_f]
        tids_all = torch.cat([t.to(device=self.dev, dtype=torch.long) for t in fam_tids_t], dim=0)
        W_E_sub = self.W_E_dt.index_select(0, tids_all)
        proj = self._sr_chunk_site(l, site, W_mat, W_E_sub).float().cpu().numpy()
        out: list[np.ndarray] = []
        off = 0
        for n_f in lens_f:
            out.append(proj[:, off : off + n_f])
            off += n_f
        return out

    @torch.no_grad()
    def mlp_slens_peaks(
        self,
        l: int,
        m_ids: list[int],
        *,
        max_tokens: int = 16,
        need_spectral: bool = True,
        struct_classes: list[dict[str, Any]] | None = None,
        fam_tids_t: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Compute chunked `W_g @ S @ W_E.T` and `W_u @ S @ W_E.T` ONCE for ALL `0..M_l-1` per layer,
        persisted in `shared_io` across probe domains; `fam_tids_t` uses a tiny `[M_l, d] @ [d, N_fam]`
        projection and NEVER triggers a `[M_l, V]` cache miss!"""
        s_classes_eff = _normalize_struct_classes_dev(struct_classes, self.dev) if struct_classes else self._default_struct_classes
        has_struct = bool(s_classes_eff)
        has_fams = bool(fam_tids_t)
        persist_key = self._mlp_slens_persist_key(l)

        cached = self._mlp_slens.get(l)
        if cached is None and self._shared_io is not None:
            p_store = self._shared_io.get("_mlp_slens_cache")
            if isinstance(p_store, dict):
                p_ent = p_store.get(l)
                if p_ent is not None and p_ent.get("_persist_key") == persist_key:
                    cached = p_ent
                    self._mlp_slens[l] = cached

        # NEVER trigger a `[M_l, V]` recompute just because `fam_tids_t` wasn't passed on the first call!
        need_compute = (
            cached is None
            or cached["max_tokens"] < max_tokens
            or (has_struct and not cached["has_struct"])
            or (need_spectral and not cached["need_spectral"])
        )
        if need_compute:
            ly = self.lst.layers[l]
            M_l = int(ly.mlp.shape[0])
            W_g = ly.mlp[:, 0].astype(np.float32)
            W_u = ly.mlp[:, 1].astype(np.float32)
            V = int(self.W_E_dt.shape[0])
            eff_max = max(max_tokens, 24)
            eff_spec = need_spectral or (cached["need_spectral"] if cached is not None else (V >= 64))

            g_peaks: list[tuple[list[int], list[int]]] = []
            u_peaks: list[tuple[list[int], list[int]]] = []
            g_specs: list[tuple[list[int], list[int]]] = []
            u_specs: list[tuple[list[int], list[int]]] = []
            gp_peaks: list[tuple[list[int], list[int]]] = []
            gm_peaks: list[tuple[list[int], list[int]]] = []
            gp_specs: list[tuple[list[int], list[int]]] = []
            gm_specs: list[tuple[list[int], list[int]]] = []
            gp_z: list[float] = []
            gm_z: list[float] = []
            gp_std_parts: list[np.ndarray] = []
            struct_hits_p: list[tuple[str, list[int], float] | None] = []
            struct_hits_m: list[tuple[str, list[int], float] | None] = []
            fam_mats_parts: list[list[np.ndarray]] = [[] for _ in (fam_tids_t or [])]

            for s0 in range(0, M_l, 256):
                e0 = min(M_l, s0 + 256)
                sr_g = self._sr_chunk_site(l, "mlp", W_g[s0:e0])
                sr_u = self._sr_chunk_site(l, "mlp", W_u[s0:e0])
                g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=eff_max))
                u_peaks.extend(_extract_slens_peaks_batch(sr_u, max_tokens=eff_max))
                sr_plus = sr_g + sr_u
                sr_minus = sr_g - sr_u
                gp_peaks.extend(_extract_slens_peaks_batch(sr_plus, max_tokens=eff_max))
                gm_peaks.extend(_extract_slens_peaks_batch(sr_minus, max_tokens=eff_max))
                srf_p = sr_plus.float()
                mu_p = srf_p.mean(dim=-1)
                sd_p = srf_p.std(dim=-1, correction=0)
                gp_z.extend(((srf_p.amax(dim=-1) - mu_p) / sd_p.clamp_min(1e-8)).cpu().tolist())
                gp_std_parts.append(sd_p.cpu().numpy())
                srf_m = sr_minus.float()
                mu_m = srf_m.mean(dim=-1)
                sd_m = srf_m.std(dim=-1, correction=0).clamp_min(1e-8)
                gm_z.extend(((srf_m.amax(dim=-1) - mu_m) / sd_m).cpu().tolist())
                if eff_spec and V >= 64:
                    g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=eff_max))
                    u_specs.extend(_spectral_s_read_tokens_batch(sr_u, max_tokens=eff_max))
                    gp_specs.extend(_spectral_s_read_tokens_batch(sr_plus, max_tokens=eff_max))
                    gm_specs.extend(_spectral_s_read_tokens_batch(sr_minus, max_tokens=eff_max))
                else:
                    empty_s = [([], []) for _ in range(e0 - s0)]
                    g_specs.extend(empty_s)
                    u_specs.extend(empty_s)
                    gp_specs.extend(empty_s)
                    gm_specs.extend(empty_s)
                if s_classes_eff:
                    struct_hits_p.extend(_detect_structural_class_batch(sr_plus, s_classes_eff))
                    struct_hits_m.extend(_detect_structural_class_batch(sr_minus, s_classes_eff))
                else:
                    none_s = [None] * (e0 - s0)
                    struct_hits_p.extend(none_s)
                    struct_hits_m.extend(none_s)
                if fam_tids_t:
                    for fi, tids_t in enumerate(fam_tids_t):
                        fam_mats_parts[fi].append(srf_p.index_select(1, tids_t.to(device=self.dev, dtype=torch.long)).cpu().numpy())
                del sr_g, sr_u, sr_plus, sr_minus, srf_p, srf_m

            gp_std_all = np.concatenate(gp_std_parts, axis=0) if gp_std_parts else np.zeros(0, dtype=np.float32)
            fam_sig = tuple(int(t.numel()) for t in fam_tids_t) if fam_tids_t else None
            cached = {
                "_persist_key": persist_key,
                "max_tokens": eff_max,
                "has_struct": bool(s_classes_eff),
                "need_spectral": eff_spec,
                "has_fams": bool(fam_tids_t),
                "_fam_sig": fam_sig,
                "g_peaks": g_peaks,
                "u_peaks": u_peaks,
                "g_specs": g_specs,
                "u_specs": u_specs,
                "gp_peaks": gp_peaks,
                "gm_peaks": gm_peaks,
                "gp_specs": gp_specs,
                "gm_specs": gm_specs,
                "gp_z": gp_z,
                "gm_z": gm_z,
                "gp_std": gp_std_all,
                "struct_hits": struct_hits_p,
                "struct_hits_p": struct_hits_p,
                "struct_hits_m": struct_hits_m,
                "fam_stds": gp_std_all if fam_tids_t else None,
                "fam_mats": [np.concatenate(parts, axis=0) for parts in fam_mats_parts] if fam_tids_t else None,
            }
            self._mlp_slens[l] = cached
            if self._shared_io is not None:
                p_store = self._shared_io.setdefault("_mlp_slens_cache", {})
                p_store[l] = cached
        elif has_fams:
            assert fam_tids_t is not None
            fam_sig = tuple(int(t.numel()) for t in fam_tids_t)
            if (not cached["has_fams"]) or cached.get("_fam_sig") != fam_sig:
                ly = self.lst.layers[l]
                W_gu = (ly.mlp[:, 0] + ly.mlp[:, 1]).astype(np.float32)
                cached["fam_mats"] = self._project_fam_mats(l, "mlp", W_gu, fam_tids_t)
                cached["fam_stds"] = cached["gp_std"]
                cached["has_fams"] = True
                cached["_fam_sig"] = fam_sig

        # Return lightweight `m_ids`-indexed view!
        if len(m_ids) == len(cached["g_peaks"]) and m_ids == list(range(len(m_ids))):
            return cached
        return {
            "max_tokens": cached["max_tokens"],
            "g_peaks": [cached["g_peaks"][m] for m in m_ids],
            "u_peaks": [cached["u_peaks"][m] for m in m_ids],
            "g_specs": [cached["g_specs"][m] for m in m_ids],
            "u_specs": [cached["u_specs"][m] for m in m_ids],
            "gp_peaks": [cached["gp_peaks"][m] for m in m_ids],
            "gm_peaks": [cached["gm_peaks"][m] for m in m_ids],
            "gp_specs": [cached["gp_specs"][m] for m in m_ids],
            "gm_specs": [cached["gm_specs"][m] for m in m_ids],
            "gp_z": [cached["gp_z"][m] for m in m_ids],
            "gm_z": [cached["gm_z"][m] for m in m_ids],
            "struct_hits": [cached["struct_hits_p"][m] for m in m_ids],
            "struct_hits_p": [cached["struct_hits_p"][m] for m in m_ids],
            "struct_hits_m": [cached["struct_hits_m"][m] for m in m_ids],
            "fam_stds": (cached["fam_stds"][m_ids] if cached["fam_stds"] is not None else None),
            "fam_mats": ([fm[m_ids] for fm in cached["fam_mats"]] if cached["fam_mats"] is not None else None),
        }

    @torch.no_grad()
    def ov_slens_peaks(
        self,
        l: int,
        flat_ids: list[int] | None = None,
        *,
        max_tokens: int = 16,
        need_spectral: bool = True,
        struct_classes: list[dict[str, Any]] | None = None,
        struct_min_z: float = 2.0,
        fam_tids_t: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Compute chunked `W_v @ S_attn @ W_E.T` and `W_g @ S_attn @ W_E.T` ONCE for ALL `0..H*D-1` OV units,
        persisted in `shared_io` across probe domains and reused by `bgdn.py`, `btga.py`, `dual_lens.py`, `mlp.py`!"""
        s_classes_eff = _normalize_struct_classes_dev(struct_classes, self.dev) if struct_classes else self._default_struct_classes
        has_struct = bool(s_classes_eff)
        has_fams = bool(fam_tids_t)
        persist_key = self._ov_slens_persist_key(l)

        cached = self._ov_slens.get(l)
        if cached is None and self._shared_io is not None:
            p_store = self._shared_io.get("_ov_slens_cache")
            if isinstance(p_store, dict):
                p_ent = p_store.get(l)
                if p_ent is not None and p_ent.get("_persist_key") == persist_key:
                    cached = p_ent
                    self._ov_slens[l] = cached

        need_compute = (
            cached is None
            or cached["max_tokens"] < max_tokens
            or (has_struct and not cached["has_struct"])
            or (need_spectral and not cached["need_spectral"])
        )
        if need_compute:
            ly = self.lst.layers[l]
            HD = int(ly.heads * ly.head_dim)
            d = int(self.lst.d)
            V = int(self.W_E_dt.shape[0])
            W_v = ly.ov[:, :, 1].reshape(HD, d).astype(np.float32)
            W_g = ly.ov[:, :, 0].reshape(HD, d).astype(np.float32)
            eff_max = max(max_tokens, 24)
            eff_spec = need_spectral or (cached["need_spectral"] if cached is not None else (V >= 64))
            top_k_ov = min(6, V)

            v_peaks: list[tuple[list[int], list[int]]] = []
            g_peaks: list[tuple[list[int], list[int]]] = []
            v_specs: list[tuple[list[int], list[int]]] = []
            g_specs: list[tuple[list[int], list[int]]] = []
            v_top_pos: list[list[int]] = []
            v_top_neg: list[list[int]] = []
            v_std_parts: list[np.ndarray] = []
            v_struct_p: list[tuple[str, list[int], float] | None] = []
            v_struct_m: list[tuple[str, list[int], float] | None] = []
            fam_mats_parts: list[list[np.ndarray]] = [[] for _ in (fam_tids_t or [])]

            for s0 in range(0, HD, 256):
                e0 = min(HD, s0 + 256)
                sr_v = self._sr_chunk_site(l, "attn", W_v[s0:e0])
                sr_g = self._sr_chunk_site(l, "attn", W_g[s0:e0])
                v_peaks.extend(_extract_slens_peaks_batch(sr_v, max_tokens=eff_max))
                g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=eff_max))
                tp = torch.topk(sr_v, top_k_ov, dim=-1, largest=True, sorted=True).indices.cpu().tolist()
                tn = torch.topk(sr_v, top_k_ov, dim=-1, largest=False, sorted=True).indices.cpu().tolist()
                v_top_pos.extend(tp)
                v_top_neg.extend(tn)
                srf_v = sr_v.float()
                v_std_parts.append(srf_v.std(dim=-1, correction=0).cpu().numpy())
                if eff_spec and V >= 64:
                    v_specs.extend(_spectral_s_read_tokens_batch(sr_v, max_tokens=eff_max))
                    g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=eff_max))
                else:
                    empty_s = [([], []) for _ in range(e0 - s0)]
                    v_specs.extend(empty_s)
                    g_specs.extend(empty_s)
                if s_classes_eff:
                    v_struct_p.extend(_detect_structural_class_batch(sr_v, s_classes_eff, min_z=2.0, max_rep_tokens=eff_max))
                    v_struct_m.extend(_detect_structural_class_batch(-sr_v, s_classes_eff, min_z=2.0, max_rep_tokens=eff_max))
                else:
                    none_s = [None] * (e0 - s0)
                    v_struct_p.extend(none_s)
                    v_struct_m.extend(none_s)
                if fam_tids_t:
                    for fi, tids_t in enumerate(fam_tids_t):
                        fam_mats_parts[fi].append(srf_v.index_select(1, tids_t.to(device=self.dev, dtype=torch.long)).cpu().numpy())
                del sr_v, sr_g, srf_v

            v_std_all = np.concatenate(v_std_parts, axis=0) if v_std_parts else np.zeros(0, dtype=np.float32)
            fam_sig = tuple(int(t.numel()) for t in fam_tids_t) if fam_tids_t else None
            cached = {
                "_persist_key": persist_key,
                "max_tokens": eff_max,
                "has_struct": bool(s_classes_eff),
                "need_spectral": eff_spec,
                "has_fams": bool(fam_tids_t),
                "_fam_sig": fam_sig,
                "v_peaks": v_peaks,
                "g_peaks": g_peaks,
                "v_specs": v_specs,
                "g_specs": g_specs,
                "v_top_pos": v_top_pos,
                "v_top_neg": v_top_neg,
                "v_std": v_std_all,
                "v_struct_p": v_struct_p,
                "v_struct_m": v_struct_m,
                "fam_stds": v_std_all if fam_tids_t else None,
                "fam_mats": [np.concatenate(parts, axis=0) for parts in fam_mats_parts] if fam_tids_t else None,
            }
            self._ov_slens[l] = cached
            if self._shared_io is not None:
                p_store = self._shared_io.setdefault("_ov_slens_cache", {})
                p_store[l] = cached
        elif has_fams:
            assert fam_tids_t is not None
            fam_sig = tuple(int(t.numel()) for t in fam_tids_t)
            if (not cached["has_fams"]) or cached.get("_fam_sig") != fam_sig:
                ly = self.lst.layers[l]
                HD = int(ly.heads * ly.head_dim)
                W_v = ly.ov[:, :, 1].reshape(HD, int(self.lst.d)).astype(np.float32)
                cached["fam_mats"] = self._project_fam_mats(l, "attn", W_v, fam_tids_t)
                cached["fam_stds"] = cached["v_std"]
                cached["has_fams"] = True
                cached["_fam_sig"] = fam_sig

        def _filt_struct(items: list[tuple[str, list[int], float] | None]) -> list[tuple[str, list[int], float] | None]:
            if struct_min_z <= 2.0:
                return items
            return [h if (h is not None and h[2] > struct_min_z) else None for h in items]

        if flat_ids is None or (len(flat_ids) == len(cached["v_peaks"]) and flat_ids == list(range(len(flat_ids)))):
            if struct_min_z <= 2.0:
                return cached
            return {
                **cached,
                "v_struct_p": _filt_struct(cached["v_struct_p"]),
                "v_struct_m": _filt_struct(cached["v_struct_m"]),
            }
        return {
            "max_tokens": cached["max_tokens"],
            "v_peaks": [cached["v_peaks"][u] for u in flat_ids],
            "g_peaks": [cached["g_peaks"][u] for u in flat_ids],
            "v_specs": [cached["v_specs"][u] for u in flat_ids],
            "g_specs": [cached["g_specs"][u] for u in flat_ids],
            "v_top_pos": [cached["v_top_pos"][u] for u in flat_ids],
            "v_top_neg": [cached["v_top_neg"][u] for u in flat_ids],
            "v_std": cached["v_std"][flat_ids],
            "v_struct_p": _filt_struct([cached["v_struct_p"][u] for u in flat_ids]),
            "v_struct_m": _filt_struct([cached["v_struct_m"][u] for u in flat_ids]),
            "fam_stds": (cached["fam_stds"][flat_ids] if cached["fam_stds"] is not None else None),
            "fam_mats": ([fm[flat_ids] for fm in cached["fam_mats"]] if cached["fam_mats"] is not None else None),
        }

    @torch.no_grad()
    def upstream_pool(
        self,
        stream_info: dict[str, dict[str, Any]],
        l: int,
        site: str,
        x_tr_shape: tuple[int, int],
        *,
        max_pool: int = 1024,
        bank_route_w_fn: Callable[[int, int, str], float] | None = None,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        """Cache normalized upstream pool `(pool, Sd_t, Sm_t, bw_sqrt)` backed by the append-only GPU stream table."""
        calc_dev = device if (device is not None and device.type in ("cuda", "mps")) else torch.device("cpu")
        dev_s = str(calc_dev)
        n_si = len(stream_info)
        mp_req = int(max_pool)
        tgt_shape = tuple(x_tr_shape)
        key = (int(l), str(site), n_si, dev_s, mp_req)
        cached = self._upstream_pool_cache.get(key)
        if cached is not None and cached["x_tr_shape"] == tgt_shape:
            return cached

        # Reuse an already-cached larger pool for the same `(l, site, n_si, dev_s)` by slicing `[:mp_req]`
        # instead of evicting `max_pool=1024` when a smaller caller asks for `max_pool=256`!
        best_sup: dict[str, Any] | None = None
        best_sup_mp = -1
        for k_ex, v_ex in self._upstream_pool_cache.items():
            if k_ex[0] == int(l) and k_ex[1] == str(site) and k_ex[2] == n_si and k_ex[3] == dev_s:
                if v_ex["x_tr_shape"] != tgt_shape:
                    continue
                if (k_ex[4] >= mp_req or len(v_ex["pool"]) < k_ex[4]) and k_ex[4] > best_sup_mp:
                    best_sup = v_ex
                    best_sup_mp = k_ex[4]
        if best_sup is not None:
            pool_all = best_sup["pool"]
            if len(pool_all) <= mp_req:
                return best_sup
            wd_all: list[int] = best_sup["wd_idx"]
            n_wd_s = bisect_left(wd_all, mp_req)
            wd_idx_s = wd_all[:n_wd_s]
            Sd_all: torch.Tensor | None = best_sup["Sd_t"]
            Sd_s = Sd_all[:n_wd_s] if (Sd_all is not None and n_wd_s > 0) else None
            wd_t_s: torch.Tensor | None = None
            if n_wd_s > 0 and n_wd_s < mp_req:
                wd_t_all: torch.Tensor | None = best_sup["wd_t"]
                if wd_t_all is not None:
                    wd_t_s = wd_t_all[:n_wd_s]
                else:
                    wd_t_s = torch.as_tensor(wd_idx_s, dtype=torch.long, device=calc_dev)
            Sm_all: torch.Tensor | None = best_sup["Sm_t"]
            bw_all: torch.Tensor | None = best_sup["bw_sqrt"]
            return {
                "x_tr_shape": tgt_shape,
                "pool": pool_all[:mp_req],
                "wd_idx": wd_idx_s,
                "wd_t": wd_t_s,
                "Sd_t": Sd_s,
                "Sm_t": Sm_all[:, :mp_req] if Sm_all is not None else None,
                "bw_sqrt": bw_all[:mp_req] if bw_all is not None else None,
            }

        # Evict only genuinely stale entries (different `len(stream_info)`, `calc_dev`, or superseded smaller `max_pool`)
        for k_old in [
            k for k in self._upstream_pool_cache
            if k[0] == int(l) and k[1] == str(site) and (k[2] != n_si or k[3] != dev_s or k[4] < mp_req)
        ]:
            self._upstream_pool_cache.pop(k_old, None)

        n_tot = self._sync_stream_table(stream_info, x_tr_shape, calc_dev)
        if n_tot == 0:
            built: dict[str, Any] = {
                "x_tr_shape": tuple(x_tr_shape),
                "pool": [],
                "wd_idx": [],
                "wd_t": None,
                "Sd_t": None,
                "Sm_t": None,
                "bw_sqrt": None,
            }
            self._upstream_pool_cache[key] = built
            return built

        layers = self.S_layer[:n_tot]
        subs = self.S_sub[:n_tot]
        vars_arr = self.S_var[:n_tot]
        is_up = (layers < l) | ((layers == l) & (subs == _SUB_ATTN) & (site == "mlp"))
        mask = is_up & (vars_arr >= 1e-12)
        if bank_route_w_fn is not None:
            bw_arr = np.ones(n_tot, dtype=np.float32)
            uniq_ls = np.unique(layers[mask])
            for sl_v in uniq_ls.tolist():
                if sl_v >= 0:
                    bw_v = float(bank_route_w_fn(int(sl_v), l, site))
                    bw_arr[layers == sl_v] = bw_v
            mask &= bw_arr >= 0.01
        else:
            bw_arr = np.ones(n_tot, dtype=np.float32)

        keep_idx = np.flatnonzero(mask)
        if keep_idx.size == 0:
            built = {
                "x_tr_shape": tuple(x_tr_shape),
                "pool": [],
                "wd_idx": [],
                "wd_t": None,
                "Sd_t": None,
                "Sm_t": None,
                "bw_sqrt": None,
            }
            self._upstream_pool_cache[key] = built
            return built

        # Always sort by descending `bw * var` so slicing `[:k]` from a larger cached pool is exact!
        pri = bw_arr[keep_idx] * vars_arr[keep_idx]
        ord_top = np.argsort(-pri, kind="mergesort")[:max_pool]
        keep_idx = keep_idx[ord_top]

        n_up = int(keep_idx.size)
        assert self.S_act_norm is not None and self.S_wdir_norm is not None
        idx_t = torch.as_tensor(keep_idx, dtype=torch.long, device=calc_dev)
        Sm_t = self.S_act_norm.index_select(0, idx_t).T  # [N_tr, n_up] view

        has_wd = self.S_has_wdir[keep_idx]
        wd_idx = np.flatnonzero(has_wd).tolist()
        Sd_t: torch.Tensor | None = None
        wd_t: torch.Tensor | None = None
        if wd_idx:
            wd_global_t = torch.as_tensor(keep_idx[wd_idx], dtype=torch.long, device=calc_dev)
            Sd_t = self.S_wdir_norm.index_select(0, wd_global_t)
            if len(wd_idx) < n_up:
                wd_t = torch.as_tensor(wd_idx, dtype=torch.long, device=calc_dev)

        bw_sel = bw_arr[keep_idx]
        bw_sqrt = torch.as_tensor(np.sqrt(np.maximum(0.01, bw_sel)), dtype=torch.float32, device=calc_dev)
        names = self.S_names
        pool = [
            (float(bw_arr[i] * vars_arr[i]), names[i], stream_info[names[i]], float(bw_arr[i]))
            for i in keep_idx.tolist()
        ]
        built = {
            "x_tr_shape": tuple(x_tr_shape),
            "pool": pool,
            "wd_idx": wd_idx,
            "wd_t": wd_t,
            "Sd_t": Sd_t,
            "Sm_t": Sm_t,
            "bw_sqrt": bw_sqrt,
        }
        self._upstream_pool_cache[key] = built
        return built

    def evict_layer(self, l: int) -> None:
        """Free per-layer caches once layer `l` is completely finished."""
        self._recruit_caches.pop(l, None)
        self._bgdn_unroll.pop(l, None)
        self._mlp_slens.pop(l, None)
        self._ov_slens.pop(l, None)
        for k in [k for k in self._qhi_cache if k[0] == l]:
            self._qhi_cache.pop(k, None)
        for k in [k for k in self._top_toks_cache if k[0] == l]:
            self._top_toks_cache.pop(k, None)
        for k in [k for k in self._upstream_pool_cache if k[0] == l]:
            self._upstream_pool_cache.pop(k, None)
        for k in [k for k in self._ema_raw_cache if k[0] == l]:
            self._ema_raw_cache.pop(k, None)
        for k in [k for k in self._ema_scan_cache if k[0] == l]:
            self._ema_scan_cache.pop(k, None)
        if self._evict_cpu_fn is not None:
            self._evict_cpu_fn(l)


# --- Statistical, EMA Scan, Randomized Spectral & AST Hygiene Helpers (v4!) ----------------------

def _stream_bool_tr_f32(sinfo: dict[str, Any]) -> np.ndarray:
    """Lazily cache float32 `[B, T]` view of `sinfo['bool_tr']` once per stream (zero per-unit float64 copies)."""
    cached = sinfo.get("_bool_tr_f32")
    if cached is not None:
        return cached
    arr = np.asarray(sinfo["bool_tr"], dtype=np.float32)
    sinfo["_bool_tr_f32"] = arr
    return arr


def _stream_bool_tr_cnt(sinfo: dict[str, Any]) -> int:
    """Lazily cache `int(sinfo['bool_tr'].sum())` once per stream."""
    cached = sinfo.get("_bool_tr_cnt")
    if cached is not None:
        return int(cached)
    cnt = int(np.count_nonzero(sinfo["bool_tr"]))
    sinfo["_bool_tr_cnt"] = cnt
    return cnt


def _desc_sort_key(desc: Any) -> tuple[Any, ...]:
    """Deterministic total-order sort key for arbitrary factor descriptors (safe across mixed int/str/tuple)."""
    if isinstance(desc, tuple):
        return (0, tuple(_desc_sort_key(x) for x in desc))
    if isinstance(desc, bool):
        return (1, int(desc))
    if isinstance(desc, int):
        return (2, desc)
    if isinstance(desc, float):
        return (3, desc)
    return (4, str(desc))


def _canon_comm_desc(op: str, a: tuple[Any, ...], b: tuple[Any, ...]) -> tuple[Any, ...]:
    """Canonicalize commutative binary descriptors `('and'|'or', a, b)` so `(op a b)` and `(op b a)` deduplicate."""
    if op in ("and", "or") and _desc_sort_key(a) > _desc_sort_key(b):
        a, b = b, a
    return (op, a, b)


@torch.no_grad()
def _chunked_ema_scan_torch(
    X: torch.Tensor,
    decay: float,
    *,
    time_dim: int = -2,
    scale_one_minus_a: bool = True,
    chunk: int = 64,
) -> torch.Tensor:
    """Exact `O(B * T)` block-parallel causal EMA scan on CUDA/MPS/CPU (`chunk=64`, zero `[T, T]` allocation!).

    For `X` with time length `T` along `time_dim` (supports `[..., T]` or `[..., T, D]`):
    computes `Y[..., t, ...] = sum_{s <= t} decay**(t - s) * X[..., s, ...]` (scaled by `1 - decay`
    when `scale_one_minus_a=True`). Uses only a `[chunk, chunk]` (`<= 16 KB`) local Toeplitz block!
    """
    ndim = X.ndim
    td = time_dim if time_dim >= 0 else (ndim + time_dim)
    if td not in (ndim - 1, ndim - 2):
        raise ValueError(f"unsupported time_dim={time_dim} for ndim={ndim}")
    has_feat = (td == ndim - 2)
    T = int(X.shape[td])
    if T == 0:
        return torch.zeros_like(X)
    a = float(decay)
    if a == 0.0:
        return X * (1.0 - a) if scale_one_minus_a else X.clone()
    if abs(a - 1.0) < 1e-12:
        out = torch.cumsum(X.float(), dim=td).to(dtype=X.dtype)
        return out * (1.0 - a) if scale_one_minus_a else out

    dev = X.device
    orig_dtype = X.dtype
    orig_shape = X.shape
    if has_feat:
        D = int(X.shape[-1])
        Xf = X.reshape(-1, T, D).float()
    else:
        D = 1
        Xf = X.reshape(-1, T, 1).float()
    M = int(Xf.shape[0])

    B_c = min(max(1, int(chunk)), T)
    n_chunks = (T + B_c - 1) // B_c
    pad = n_chunks * B_c - T
    if pad > 0:
        Xf_pad = torch.cat([Xf, torch.zeros((M, pad, D), dtype=torch.float32, device=dev)], dim=1)
    else:
        Xf_pad = Xf
    X_blk = Xf_pad.reshape(M, n_chunks, B_c, D)

    # Tiny `[B_c, B_c]` (`<= 64 x 64`) lower-triangular decay block computed on CPU once -> tiny H2D copy
    idx = np.arange(B_c, dtype=np.int64)
    diff = idx[:, None] - idx[None, :]
    pows_np = np.power(a, idx.astype(np.float64))
    K_np = np.zeros((B_c, B_c), dtype=np.float32)
    mask = diff >= 0
    K_np[mask] = pows_np[diff[mask]].astype(np.float32)
    K_blk = torch.as_tensor(K_np, dtype=torch.float32, device=dev)

    # Batched intra-chunk causal scan: `[B_c, B_c] @ [M, n_chunks, B_c, D]`
    Y_blk = torch.matmul(K_blk, X_blk)

    if n_chunks > 1:
        pows_carry = torch.as_tensor(
            np.power(a, np.arange(1, B_c + 1, dtype=np.float64)).astype(np.float32),
            dtype=torch.float32, device=dev,
        )
        a_blk = float(a ** B_c)
        carry = torch.zeros((M, D), dtype=torch.float32, device=dev)
        # Inter-chunk carry propagation (only `n_chunks = ceil(T / 64)` steps!)
        out_chunks: list[torch.Tensor] = [Y_blk[:, 0]]
        carry = Y_blk[:, 0, -1, :]
        for ci in range(1, n_chunks):
            yc = Y_blk[:, ci] + carry.unsqueeze(1) * pows_carry.view(1, B_c, 1)
            out_chunks.append(yc)
            carry = a_blk * carry + Y_blk[:, ci, -1, :]
        Y_full = torch.cat(out_chunks, dim=1)[:, :T, :]
    else:
        Y_full = Y_blk[:, 0, :T, :]

    if scale_one_minus_a:
        Y_full = Y_full * float(1.0 - a)
    return Y_full.reshape(orig_shape).to(dtype=orig_dtype)


@torch.no_grad()
def _top_eigvecs_subspace_iter(
    G: torch.Tensor,
    r_proj: int,
    *,
    oversample: int = 8,
    n_iter: int = 3,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic randomized subspace iteration for top-`r_proj` eigenvectors of symmetric PSD `G [d, d]`.

    Uses `O(d^2 r)` GPU matmuls + tiny `[r+oversample, r+oversample]` `eigh` on CPU (zero MPS fallback warning!).
    """
    d = int(G.shape[0])
    r = min(max(1, int(r_proj)), d)
    k = min(d, r + max(0, int(oversample)))
    if k >= d:
        G_cpu = G.float().cpu()
        G_cpu = 0.5 * (G_cpu + G_cpu.T)
        _, eigvecs = torch.linalg.eigh(G_cpu)
        return eigvecs[:, -r:].flip(dims=[1]).to(device=G.device, dtype=G.dtype)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    Omega = torch.randn((d, k), generator=gen, dtype=torch.float32).to(device=G.device, dtype=G.dtype)
    Q = Omega
    for _ in range(max(1, int(n_iter))):
        Y = G @ Q
        Q, _ = torch.linalg.qr(Y)
    # Exact Rayleigh-Ritz on tiny `[k, k]` matrix on CPU (never triggers MPS `eigh` fallback)
    B = (Q.T @ (G @ Q)).float().cpu()
    B = 0.5 * (B + B.T)
    _, V_b = torch.linalg.eigh(B)
    V_top = V_b[:, -r:].flip(dims=[1]).to(device=G.device, dtype=Q.dtype)
    return Q @ V_top


def _batch_pos_r2(y_c: np.ndarray, y_ss: float, F_mat: np.ndarray) -> np.ndarray:
    """Exact positive-slope OLS `R^2` for each candidate row of `F_mat` `[C, N]` vs centered `y_c` `[N]`."""
    if y_ss < 1e-12 or F_mat.shape[0] == 0:
        return np.zeros(F_mat.shape[0], dtype=np.float64)
    if F_mat.dtype == np.float32:
        Fc = F_mat - F_mat.mean(axis=1, keepdims=True)
        f_ss = np.einsum("cn,cn->c", Fc, Fc, dtype=np.float64)
        dots = (Fc @ np.asarray(y_c, dtype=np.float32)).astype(np.float64)
    else:
        Fc = F_mat - F_mat.mean(axis=1, keepdims=True)
        f_ss = np.einsum("cn,cn->c", Fc, Fc)
        dots = Fc @ y_c
    valid = (f_ss > 1e-12) & (dots > 0.0)
    out = np.zeros(F_mat.shape[0], dtype=np.float64)
    out[valid] = (dots[valid] * dots[valid]) / (f_ss[valid] * y_ss)
    return out


def _shift_bool(mask: np.ndarray, lag: int) -> np.ndarray:
    """Right-shift a 2D boolean mask by `lag` steps along time axis 1 (zero-alloc float conversion)."""
    if lag <= 0:
        return mask
    out = np.zeros(mask.shape, dtype=bool)
    if lag < mask.shape[1]:
        out[:, lag:] = mask[:, :-lag]
    return out


def _score_cands_pos_r2(y_c: np.ndarray, y_ss: float, cand_arrs: list[np.ndarray]) -> np.ndarray:
    """Score heterogeneous boolean (`np.bool_`) and continuous candidate arrays without stacking into float64."""
    n_c = len(cand_arrs)
    if y_ss < 1e-12 or n_c == 0:
        return np.zeros(n_c, dtype=np.float64)
    N = int(y_c.shape[0])
    out = np.zeros(n_c, dtype=np.float64)
    for i, arr in enumerate(cand_arrs):
        if arr.dtype == np.bool_:
            af = arr.reshape(-1)
            n_m = int(np.count_nonzero(af))
            if 0 < n_m < N:
                out[i] = _bin_pos_r2(n_m, float(y_c[af].sum()), N, y_ss)
        else:
            f = np.asarray(arr, dtype=np.float64).reshape(-1)
            fc = f - float(f.mean())
            dot = float(np.dot(fc, y_c))
            if dot > 0.0:
                fss = float(np.dot(fc, fc))
                if fss > 1e-12:
                    out[i] = (dot * dot) / (fss * y_ss)
    return out


def _heldout_r2_1d(f_tr: np.ndarray, y_tr: np.ndarray, f_va: np.ndarray, y_va: np.ndarray) -> float:
    """Fit 1D OLS `(slope, intercept)` strictly on train `(f_tr, y_tr)` and return held-out `R^2`."""
    xt = f_tr.reshape(-1).astype(np.float64)
    yt = y_tr.reshape(-1).astype(np.float64)
    xv = f_va.reshape(-1).astype(np.float64)
    yv = y_va.reshape(-1).astype(np.float64)
    xm, ym = float(xt.mean()), float(yt.mean())
    xc, yc = xt - xm, yt - ym
    xss = float(np.dot(xc, xc))
    if xss < 1e-12:
        return 0.0
    slope = float(np.dot(xc, yc)) / xss
    y_hat = ym + slope * (xv - xm)
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-12:
        return 0.0
    sse = float(np.sum((yv - y_hat) ** 2))
    return float(1.0 - sse / sst)


def _heldout_r2_multi(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> float:
    """Fit multi-feature OLS strictly on train `(X_tr, y_tr)` (`[N, F]`) and return held-out `R^2`."""
    Xt = np.asarray(X_tr, dtype=np.float64)
    Xv = np.asarray(X_va, dtype=np.float64)
    if Xt.ndim > 2:
        Xt = Xt.reshape(-1, Xt.shape[-1])
        Xv = Xv.reshape(-1, Xv.shape[-1])
    elif Xt.ndim == 1:
        Xt = Xt[:, None]
        Xv = Xv[:, None]
    yt = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_va, dtype=np.float64).reshape(-1)
    if Xt.shape[0] != yt.shape[0] or Xv.shape[0] != yv.shape[0] or Xt.shape[1] == 0:
        return 0.0
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-12:
        return 0.0
    F_dim = Xt.shape[1]
    Xa = np.concatenate([Xt, np.ones((Xt.shape[0], 1), dtype=np.float64)], axis=1)
    Xva = np.concatenate([Xv, np.ones((Xv.shape[0], 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    try:
        w = np.linalg.solve(G, Xa.T @ yt)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(Xa, yt, rcond=None)[0]
    y_hat = Xva @ w
    sse = float(np.sum((yv - y_hat) ** 2))
    return float(1.0 - sse / sst)


def _unsigned_r2_1d(f_tr: np.ndarray, y_c: np.ndarray, y_ss: float) -> float:
    if y_ss < 1e-12:
        return 0.0
    ff = f_tr.reshape(-1).astype(np.float64)
    fc = ff - ff.mean()
    fss = float(np.dot(fc, fc))
    if fss < 1e-12:
        return 0.0
    dot_fy = float(np.dot(fc, y_c))
    return float((dot_fy * dot_fy) / (fss * y_ss))


def _bin_pos_r2(n: int, s: float, N: int, y_ss: float) -> float:
    if n <= 0 or n >= N or s <= 0.0 or y_ss < 1e-12:
        return 0.0
    return (N * s * s) / (n * (N - n) * y_ss)


def _greedy_prune_tokens(
    toks: Sequence[int],
    pos_map: dict[int, np.ndarray],
    y_c: np.ndarray,
    y_ss: float,
    *,
    max_tokens: int,
    first_min_r2: float = 0.08,
    min_gain: float = 0.015,
    allow_weak_seed: bool = False,
) -> list[int]:
    """Greedily add ranked tokens in order, keeping `t_i` iff `ΔR² >= min_gain`."""
    if not toks or y_ss < 1e-12:
        return []
    N = int(y_c.size)
    uniq = list(dict.fromkeys(int(t) for t in toks))[:max_tokens]
    stats: list[tuple[int, int, float, float]] = []
    for t in uniq:
        p_idx = pos_map.get(t)
        if p_idx is None:
            continue
        n_t = int(p_idx.size)
        if n_t <= 0 or n_t >= N:
            continue
        s_t = float(y_c[p_idx].sum())
        if s_t <= 0.0:
            continue
        stats.append((t, n_t, s_t, _bin_pos_r2(n_t, s_t, N, y_ss)))
    if not stats:
        return []

    kept: list[int] = []
    cur_n = 0
    cur_s = 0.0
    cur_r2 = 0.0

    seed_pos = -1
    for i, (_, _, _, r2_t) in enumerate(stats):
        if r2_t >= first_min_r2:
            seed_pos = i
            break

    if seed_pos >= 0:
        t0, n0, s0, r2_0 = stats[seed_pos]
        kept.append(t0)
        cur_n, cur_s, cur_r2 = n0, s0, r2_0
        for i, (t, n_t, s_t, _) in enumerate(stats):
            if i == seed_pos:
                continue
            new_n = cur_n + n_t
            new_s = cur_s + s_t
            new_r2 = _bin_pos_r2(new_n, new_s, N, y_ss)
            if new_r2 - cur_r2 >= min_gain:
                kept.append(t)
                cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
        return kept

    for t, n_t, s_t, _ in stats:
        new_n = cur_n + n_t
        new_s = cur_s + s_t
        new_r2 = _bin_pos_r2(new_n, new_s, N, y_ss)
        if new_r2 - cur_r2 >= min_gain:
            kept.append(t)
            cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
    if kept:
        return kept
    if allow_weak_seed:
        best_t, _, _, best_r2 = max(stats, key=lambda z: z[3])
        if best_r2 > 0.002:
            return [best_t]
    return []


def _desc_dof(desc: tuple[Any, ...]) -> int:
    """Exact v4 `shrdlu.expr_dof` estimate computed directly on a lightweight raw factor descriptor."""
    tag = desc[0]
    if tag == "tok":
        lag = int(desc[1])
        return len(desc[2]) + (0 if lag <= 2 else 1)
    if tag == "ngram":
        return len(desc[1])
    if tag == "seed":
        lag, is_bool = int(desc[1]), bool(desc[3])
        return (0 if lag <= 2 else 1) + (0 if is_bool else 1)
    if tag in ("pos_eq", "pos_lt"):
        return 0 if abs(int(desc[1])) <= 2 else 1
    if tag == "cont":
        return 0
    if tag in ("and", "or", "and_not", "if0"):
        return _desc_dof(desc[1]) + _desc_dof(desc[2])
    return 1


def _positional_desc_cands(
    shape_tr: tuple[int, int],
    *,
    can_cur_pos: bool,
    use_ape: bool,
) -> list[tuple[tuple[Any, ...], np.ndarray, str]]:
    """Build positional/BOS descriptors `(= (cur-pos) 0)` and `(< (cur-pos) k)` (`k in (2, 4, 8)`) when legal."""
    B_tr, T_tr = int(shape_tr[0]), int(shape_tr[1])
    if (not can_cur_pos) or T_tr < 2:
        return []
    pos_idx = np.arange(T_tr, dtype=np.int64)[None, :]
    out: list[tuple[tuple[Any, ...], np.ndarray, str]] = []
    m0 = np.broadcast_to(pos_idx == 0, (B_tr, T_tr)).copy()
    out.append((("pos_eq", 0, bool(use_ape)), m0, "bos"))
    for k in (2, 4, 8):
        if k < T_tr:
            mk = np.broadcast_to(pos_idx < k, (B_tr, T_tr)).copy()
            out.append((("pos_lt", k, bool(use_ape)), mk, f"pos-lt{k}"))
    return out


def _greedy_multibranch_or_cands(
    branch_cands: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str], float]],
    y_c: np.ndarray,
    y_ss: float,
    N_tr: int,
    *,
    max_branches: int = 4,
    min_branch_r2: float = 0.04,
    min_gain: float = 0.05,
    max_overlap: float = 0.30,
) -> list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str], float]]:
    """Greedily combine 2..`max_branches` complementary high-precision boolean branches via `("or", d1, d2)`.

    Each branch item is `(desc, mask_tr_bool_or_f64, slug_tids, dep_streams, r2_single)`.
    Returns union candidates `(desc_or, f_tr_f64, tids, deps, req_r2)` where each added branch adds `>= min_gain` R².
    """
    if len(branch_cands) < 2 or y_ss < 1e-12:
        return []
    scored = [
        (float(r2_s), desc, (m > 0.5) if m.dtype != bool else m, tids, deps)
        for desc, m, tids, deps, r2_s in branch_cands
        if float(r2_s) >= min_branch_r2 and desc[0] not in ("if0", "cont")
    ]
    if len(scored) < 2:
        return []
    scored.sort(key=lambda z: -z[0])
    # Cap pool to top-16 distinct branches for O(1) speed
    scored = scored[:16]

    cur_r2, cur_desc, cur_mask, cur_tids_raw, cur_deps_raw = scored[0]
    cur_tids = list(cur_tids_raw)
    cur_deps = list(cur_deps_raw)
    used_idx = {0}
    unions: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str], float]] = []

    for _ in range(max_branches - 1):
        cur_cnt = int(cur_mask.sum())
        best_j = -1
        best_r2 = cur_r2 + min_gain
        best_mask: np.ndarray | None = None
        for j in range(1, len(scored)):
            if j in used_idx:
                continue
            m_j = scored[j][2]
            cnt_j = int(m_j.sum())
            if cnt_j < 2:
                continue
            ov = int((cur_mask & m_j).sum())
            if ov / max(1, min(cur_cnt, cnt_j)) >= max_overlap:
                continue
            cand_m = cur_mask | m_j
            n_c = int(cand_m.sum())
            if n_c <= cur_cnt or n_c >= N_tr - 1:
                continue
            r2_c = _bin_pos_r2(n_c, float(y_c[cand_m.reshape(-1)].sum()), N_tr, y_ss)
            if r2_c >= best_r2:
                best_r2 = r2_c
                best_j = j
                best_mask = cand_m
        if best_j < 0 or best_mask is None:
            break
        used_idx.add(best_j)
        req_r2 = cur_r2 + min_gain
        cur_desc = _canon_comm_desc("or", cur_desc, scored[best_j][1])
        cur_mask = best_mask
        for t in scored[best_j][3]:
            if t not in cur_tids:
                cur_tids.append(t)
        for dp in scored[best_j][4]:
            if dp not in cur_deps:
                cur_deps.append(dp)
        cur_r2 = best_r2
        unions.append((cur_desc, cur_mask, cur_tids[:4], list(cur_deps), req_r2))
    return unions


def _materialize_desc(
    desc: tuple[Any, ...],
    in_set_fn: Callable[[Any, list[int]], Any],
    tlit_fn: Callable[[int], Any] | None = None,
) -> Any:
    """Materialize a winning raw factor descriptor into its final native v4 `shrdlu` AST."""
    tag = desc[0]
    if tag == "tok":
        lag = int(desc[1])
        stream_ex: Any = "in" if lag == 0 else ["prev", "in", lag]
        return in_set_fn(stream_ex, list(desc[2]))
    if tag == "ngram":
        # desc[1] = tuple of tokens from oldest to newest `(t_{k-1}, ..., t_0)` -> `(ngram? (vec ...) in)`
        toks = [tlit_fn(int(t)) if tlit_fn is not None else int(t) for t in desc[1]]
        return ["ngram?", ["vec", *toks], "in"]
    if tag == "seed":
        lag, sn, is_bool = int(desc[1]), str(desc[2]), bool(desc[3])
        base_ex: Any = sn if lag == 0 else ["prev", sn, lag]
        return base_ex if is_bool else [">", base_ex, 0.5]
    if tag == "pos_eq":
        pos_ex: Any = "pos" if bool(desc[2]) else ["cur-pos"]
        return ["=", pos_ex, int(desc[1])]
    if tag == "pos_lt":
        pos_ex = "pos" if bool(desc[2]) else ["cur-pos"]
        return ["<", pos_ex, int(desc[1])]
    if tag == "cont":
        sn, v_sgn = str(desc[1]), int(desc[2])
        return sn if v_sgn > 0 else ["-", sn]
    if tag == "and":
        return ["and", _materialize_desc(desc[1], in_set_fn, tlit_fn), _materialize_desc(desc[2], in_set_fn, tlit_fn)]
    if tag == "and_not":
        return ["and", _materialize_desc(desc[1], in_set_fn, tlit_fn), ["not", _materialize_desc(desc[2], in_set_fn, tlit_fn)]]
    if tag == "or":
        return ["or", _materialize_desc(desc[1], in_set_fn, tlit_fn), _materialize_desc(desc[2], in_set_fn, tlit_fn)]
    if tag == "if0":
        return ["if", _materialize_desc(desc[1], in_set_fn, tlit_fn), _materialize_desc(desc[2], in_set_fn, tlit_fn), 0.0]
    raise ValueError(f"unknown factor descriptor tag: {tag!r}")


def _materialize_bool_desc(
    desc: tuple[Any, ...],
    in_set_fn: Callable[[Any, list[int]], Any],
    tlit_fn: Callable[[int], Any] | None = None,
) -> Any:
    """Materialize a factor descriptor as a strictly boolean `shrdlu` predicate (safe inside `cond` / `if`).

    Never places a `real`-typed `(if feat (- bipolar) 0.0)` inside a `cond` test; converts continuous
    streams `('cont', sn, sgn)` into `(> sn 0.5)` / `(< sn -0.5)` and `('if0', p, c)` into `(and p c_bool)`.
    """
    tag = desc[0]
    if tag == "cont":
        sn, v_sgn = str(desc[1]), int(desc[2])
        return [">", sn, 0.5] if v_sgn > 0 else ["<", sn, -0.5]
    if tag == "if0":
        return [
            "and",
            _materialize_bool_desc(desc[1], in_set_fn, tlit_fn),
            _materialize_bool_desc(desc[2], in_set_fn, tlit_fn),
        ]
    if tag == "and":
        return [
            "and",
            _materialize_bool_desc(desc[1], in_set_fn, tlit_fn),
            _materialize_bool_desc(desc[2], in_set_fn, tlit_fn),
        ]
    if tag == "and_not":
        return [
            "and",
            _materialize_bool_desc(desc[1], in_set_fn, tlit_fn),
            ["not", _materialize_bool_desc(desc[2], in_set_fn, tlit_fn)],
        ]
    if tag == "or":
        return [
            "or",
            _materialize_bool_desc(desc[1], in_set_fn, tlit_fn),
            _materialize_bool_desc(desc[2], in_set_fn, tlit_fn),
        ]
    return _materialize_desc(desc, in_set_fn, tlit_fn)


def _prune_shadowed_cond_branches(
    descs: list[tuple[Any, ...]],
    masks_tr: list[np.ndarray],
    *,
    x_tr_lags: dict[int, np.ndarray] | None = None,
    isin_lut: np.ndarray | None = None,
) -> list[tuple[int, tuple[Any, ...], np.ndarray]]:
    """Eliminate dead shadowed `cond` branches and strip duplicate tokens already covered by earlier `in?` branches.

    Returns list of `(orig_idx, cleaned_desc, mask_tr)` where every branch has non-empty uncovered firing positions.
    """
    if not descs:
        return []
    covered_tr = np.zeros_like(masks_tr[0], dtype=bool)
    covered_toks_by_lag: dict[int, set[int]] = {}
    seen_descs: set[tuple[Any, ...]] = set()
    kept: list[tuple[int, tuple[Any, ...], np.ndarray]] = []

    for orig_i, (desc_k, raw_m) in enumerate(zip(descs, masks_tr)):
        m_k = raw_m if raw_m.dtype == bool else (raw_m > 0.5)
        d_clean = desc_k
        if d_clean[0] == "tok":
            lk = int(d_clean[1])
            prev_t = covered_toks_by_lag.get(lk)
            if prev_t:
                rem_t = tuple(int(t) for t in d_clean[2] if int(t) not in prev_t)
                if not rem_t:
                    continue
                if len(rem_t) < len(d_clean[2]):
                    d_clean = ("tok", lk, rem_t)
                    if x_tr_lags is not None and lk in x_tr_lags:
                        m_k = _fast_isin(x_tr_lags[lk], rem_t, isin_lut)
        if d_clean in seen_descs:
            continue
        uncovered = m_k & (~covered_tr)
        if not bool(uncovered.any()):
            continue
        seen_descs.add(d_clean)
        kept.append((orig_i, d_clean, m_k))
        covered_tr = covered_tr | m_k
        if d_clean[0] == "tok":
            lk = int(d_clean[1])
            covered_toks_by_lag.setdefault(lk, set()).update(int(t) for t in d_clean[2])
    return kept


def _eval_desc_split(
    desc: tuple[Any, ...],
    x_lags: dict[int, np.ndarray],
    stream_info: dict[str, dict[str, Any]],
    split: str,
    lut: np.ndarray,
) -> np.ndarray:
    """Evaluate a winning raw factor descriptor into float64 features on the requested split."""
    tag = desc[0]
    if tag == "tok":
        lk = int(desc[1])
        if lk not in x_lags:
            return np.zeros_like(x_lags[0], dtype=np.float64)
        return _fast_isin(x_lags[lk], desc[2], lut).astype(np.float64)
    if tag == "ngram":
        pat = desc[1]
        k = len(pat)
        if k == 0 or (k - 1) not in x_lags:
            return np.zeros_like(x_lags[0], dtype=np.float64)
        m = np.ones_like(x_lags[0], dtype=bool)
        for idx_p, tid in enumerate(pat):
            lag = k - 1 - idx_p
            m = m & (x_lags[lag] == int(tid))
        return m.astype(np.float64)
    if tag == "seed":
        lag, sn = int(desc[1]), str(desc[2])
        arr = stream_info[sn][f"bool_{split}"].astype(np.float64)
        return arr if lag == 0 else _shift_array(arr, lag)
    if tag == "pos_eq":
        B_s, T_s = x_lags[0].shape
        m_p = (np.arange(T_s, dtype=np.int64)[None, :] == int(desc[1]))
        return np.broadcast_to(m_p, (B_s, T_s)).astype(np.float64)
    if tag == "pos_lt":
        B_s, T_s = x_lags[0].shape
        m_p = (np.arange(T_s, dtype=np.int64)[None, :] < int(desc[1]))
        return np.broadcast_to(m_p, (B_s, T_s)).astype(np.float64)
    if tag == "cont":
        sn, v_sgn = str(desc[1]), int(desc[2])
        return stream_info[sn][f"act_{split}"] * float(v_sgn)
    if tag == "and":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a & b).astype(np.float64)
    if tag == "and_not":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a & (~b)).astype(np.float64)
    if tag == "or":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a | b).astype(np.float64)
    if tag == "if0":
        g = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        v = _eval_desc_split(desc[2], x_lags, stream_info, split, lut)
        return np.where(g, v, 0.0)
    raise ValueError(f"unknown factor descriptor tag: {tag!r}")


def _find_best_gated_cont_upgrade(
    pred_desc: tuple[Any, ...],
    f_pred_tr: np.ndarray,
    f_pred_va: np.ndarray,
    a_tr: np.ndarray,
    a_va: np.ndarray,
    r2_pred_tr: float,
    r2_pred_va: float,
    cont_streams: list[tuple[str, dict[str, Any]]],
    *,
    b_dof: int,
    strict_dof: bool,
    min_delta_r2_tr: float = 0.06,
    min_r2_va: float | None = 0.15,
) -> tuple[tuple[Any, ...], np.ndarray, np.ndarray, float, float, str] | None:
    """Decide `(if pred cont_stream 0.0)` upgrade strictly on train / internal train split, then verify held-out `x_va` ONCE."""
    del r2_pred_va  # upgrade decision must never use held-out `x_va`
    if not cont_streams:
        return None
    y_flat = a_tr.reshape(-1).astype(np.float64)
    y_c = y_flat - y_flat.mean()
    y_ss = float(np.dot(y_c, y_c))
    if y_ss < 1e-12:
        return None
    m_tr = f_pred_tr > 0.5
    if int(m_tr.sum()) < 2:
        return None

    vs_tr = int(f_pred_tr.shape[0]) if f_pred_tr.ndim >= 1 else 0
    h_tr = vs_tr // 2 if vs_tr >= 4 else 0
    r2_pred_int = (
        _heldout_r2_1d(f_pred_tr[:h_tr], a_tr[:h_tr], f_pred_tr[h_tr:], a_tr[h_tr:])
        if h_tr >= 2
        else r2_pred_tr
    )

    best_tr: tuple[float, float, str, tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
    for sn, sinfo in cont_streams:
        v_tr = sinfo["act_tr"]
        if v_tr.shape != f_pred_tr.shape:
            continue
        desc_g = ("if0", pred_desc, ("cont", sn, 1))
        if strict_dof and _desc_dof(desc_g) >= b_dof:
            continue
        fg_tr = np.where(m_tr, v_tr, 0.0)
        r2_g_tr = _unsigned_r2_1d(fg_tr, y_c, y_ss)
        if r2_g_tr < r2_pred_tr + min_delta_r2_tr:
            continue
        if h_tr >= 2:
            r2_g_int = _heldout_r2_1d(fg_tr[:h_tr], a_tr[:h_tr], fg_tr[h_tr:], a_tr[h_tr:])
            if r2_g_int <= r2_pred_int:
                continue
            sel_sc = r2_g_int
        else:
            sel_sc = r2_g_tr
        if best_tr is None or sel_sc > best_tr[0]:
            best_tr = (sel_sc, r2_g_tr, sn, desc_g, fg_tr, sinfo)

    if best_tr is None:
        return None
    _, r2_g_tr, best_sn, desc_g, fg_tr, best_si = best_tr
    fg_va = np.where(f_pred_va > 0.5, best_si["act_va"], 0.0)
    r2_g_va = _heldout_r2_1d(fg_tr, a_tr, fg_va, a_va)
    if min_r2_va is not None and r2_g_va < min_r2_va:
        return None
    return (desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, best_sn)


@torch.no_grad()
def _batch_sharp_dvecs(
    W_t: torch.Tensor,
    vecs: list[np.ndarray] | np.ndarray,
    *,
    d_model: int,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
) -> list[tuple[str, list[int], float, float]]:
    """Batched sharp-target projection across K winning circuit vectors (eliminates K=1 vocab matmuls!)."""
    if isinstance(vecs, list):
        if not vecs:
            return []
        mat = np.stack(vecs, axis=0).astype(np.float32, copy=False)
    else:
        if vecs.shape[0] == 0:
            return []
        mat = np.ascontiguousarray(vecs, dtype=np.float32)
    vt = torch.as_tensor(np.ascontiguousarray(mat, dtype=np.float32), device=W_t.device, dtype=W_t.dtype)
    u_t = vt @ W_t.T
    res = _select_sharp_targets_batch(u_t, d_model=d_model, max_targets=max_targets, min_energy_frac=min_energy_frac)
    del u_t
    return [r[0] for r in res]


@torch.no_grad()
def _rank_upstream_streams(
    stream_info: dict[str, dict[str, Any]],
    layer_idx: int,
    sublayer_cur: str,
    target_shape: tuple[int, int],
    *,
    w_read_mat: np.ndarray | None = None,
    a_tr_mat: np.ndarray | None = None,
    max_k: int = 12,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    kind_filter: set[str] | None = None,
    require_write_dir: bool = False,
    lift_ctx: LiftContext | None = None,
    device: torch.device | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Rank strictly upstream streams by Block-AttnRes-weighted bridge cosine + batched activation corr (top-K)."""
    if lift_ctx is not None:
        dev_use = device if device is not None else lift_ctx.dev
        calc_dev = dev_use if dev_use.type in ("cuda", "mps") else torch.device("cpu")
        n_tot = lift_ctx._sync_stream_table(stream_info, target_shape, calc_dev)
        if n_tot == 0:
            return []
        layers = lift_ctx.S_layer[:n_tot]
        subs = lift_ctx.S_sub[:n_tot]
        mask = (layers < layer_idx) | ((layers == layer_idx) & (subs == _SUB_ATTN) & (sublayer_cur == "mlp"))
        if require_write_dir:
            mask &= lift_ctx.S_has_wdir[:n_tot]
        if kind_filter is not None:
            kind_ok = np.array([k in kind_filter for k in lift_ctx.S_kind[:n_tot]], dtype=bool)
            mask &= kind_ok
        if bank_route_w_fn is not None:
            bw_arr = np.ones(n_tot, dtype=np.float32)
            uniq_ls = np.unique(layers[mask])
            for sl_v in uniq_ls.tolist():
                if sl_v >= 0:
                    bw_arr[layers == sl_v] = float(bank_route_w_fn(int(sl_v), layer_idx, sublayer_cur))
            mask &= bw_arr >= 0.01
        else:
            bw_arr = np.ones(n_tot, dtype=np.float32)

        keep_idx = np.flatnonzero(mask)
        names = lift_ctx.S_names
        if keep_idx.size <= max_k:
            return [(names[i], stream_info[names[i]]) for i in keep_idx.tolist()]

        n_c = int(keep_idx.size)
        bw_sel = np.maximum(0.2, bw_arr[keep_idx]).astype(np.float64)
        scores = np.zeros(n_c, dtype=np.float64)
        assert lift_ctx.S_act_norm is not None and lift_ctx.S_wdir_norm is not None

        # 1. Block-AttnRes-weighted bridge cosine on GPU: max_u |W_read[u] @ W_bridge[s]| * max(0.2, bw)
        if w_read_mat is not None and w_read_mat.size > 0:
            wd_loc = np.flatnonzero(lift_ctx.S_has_wdir[keep_idx])
            if wd_loc.size > 0:
                Wr = np.asarray(w_read_mat, dtype=np.float32)
                if Wr.ndim == 1:
                    Wr = Wr[None, :]
                Wr_t = torch.as_tensor(np.ascontiguousarray(Wr), dtype=torch.float32, device=calc_dev)
                Wr_t = Wr_t / Wr_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                wd_g_t = torch.as_tensor(keep_idx[wd_loc], dtype=torch.long, device=calc_dev)
                Wb_t = lift_ctx.S_wdir_norm.index_select(0, wd_g_t)
                cos_max = (Wr_t @ Wb_t.T).abs().amax(dim=0).cpu().numpy().astype(np.float64)
                scores[wd_loc] = np.maximum(scores[wd_loc], cos_max * bw_sel[wd_loc])
                del Wr_t, Wb_t

        # 2. Fast GPU GEMM activation correlation: max_u |S_act_norm @ A_m_norm| * 0.85 * max(0.2, bw)
        if a_tr_mat is not None and a_tr_mat.size > 0:
            A_m = np.asarray(a_tr_mat, dtype=np.float32)
            if A_m.ndim == 1:
                A_m = A_m[:, None]
            if A_m.shape[0] == lift_ctx.S_act_norm.shape[1]:
                Am_t = torch.as_tensor(np.ascontiguousarray(A_m), dtype=torch.float32, device=calc_dev)
                Am_t = Am_t - Am_t.mean(dim=0, keepdim=True)
                Am_t = Am_t / Am_t.norm(dim=0, keepdim=True).clamp_min(1e-12)
                idx_t = torch.as_tensor(keep_idx, dtype=torch.long, device=calc_dev)
                S_sel = lift_ctx.S_act_norm.index_select(0, idx_t)
                corr_max = (S_sel @ Am_t).abs().amax(dim=1).cpu().numpy().astype(np.float64)
                scores = np.maximum(scores, 0.85 * corr_max * bw_sel)
                del Am_t, S_sel

        if float(scores.max()) < 1e-9:
            scores = bw_arr[keep_idx].astype(np.float64) * (1.0 + 0.05 * np.maximum(0, layers[keep_idx]))

        top_loc = np.argsort(-scores, kind="mergesort")[:max_k]
        return [(names[int(keep_idx[i])], stream_info[names[int(keep_idx[i])]]) for i in top_loc.tolist()]

    cands: list[tuple[str, dict[str, Any], float]] = []
    for sn, si in stream_info.items():
        if kind_filter is not None and si.get("kind") not in kind_filter:
            continue
        if require_write_dir and si.get("write_dir") is None:
            continue
        act_tr = si.get("act_tr")
        if act_tr is None or act_tr.shape != target_shape:
            continue
        sl_s = int(si.get("layer", -1))
        ssub_s = str(si.get("sublayer", ""))
        is_up = (sl_s < layer_idx) or (sl_s == layer_idx and ssub_s == "attn" and sublayer_cur == "mlp")
        if not is_up:
            continue
        bw = float(bank_route_w_fn(sl_s, layer_idx, sublayer_cur)) if (bank_route_w_fn is not None and sl_s >= 0) else 1.0
        if bw < 0.01:
            continue
        cands.append((sn, si, bw))
    if len(cands) <= max_k:
        return [(sn, si) for sn, si, _ in cands]

    scores = np.zeros(len(cands), dtype=np.float64)
    # 1. Block-AttnRes-weighted bridge cosine: max_u |W_read[u] @ W_bridge[s]| * bw_s
    if w_read_mat is not None and w_read_mat.size > 0:
        wd_idx = [i for i, (_, si, _) in enumerate(cands) if si.get("write_dir") is not None]
        if wd_idx:
            Wr = np.asarray(w_read_mat, dtype=np.float32)
            if Wr.ndim == 1:
                Wr = Wr[None, :]
            Wr = Wr / np.maximum(np.linalg.norm(Wr, axis=-1, keepdims=True), 1e-12)
            Wb = np.stack([np.asarray(cands[i][1]["write_dir"], dtype=np.float32) for i in wd_idx], axis=0)
            Wb = Wb / np.maximum(np.linalg.norm(Wb, axis=-1, keepdims=True), 1e-12)
            cos_max = np.abs(Wr @ Wb.T).max(axis=0)
            for j, ci in enumerate(wd_idx):
                scores[ci] = max(scores[ci], float(cos_max[j]) * max(0.2, cands[ci][2]))

    # 2. Fast batched activation correlation fallback `|S_tr_norm @ A_tr_norm|`
    if a_tr_mat is not None and a_tr_mat.size > 0:
        S_mat = np.stack([c[1]["act_tr"].reshape(-1).astype(np.float32) for c in cands], axis=0)
        S_mat = S_mat - S_mat.mean(axis=1, keepdims=True)
        S_mat /= np.maximum(np.linalg.norm(S_mat, axis=1, keepdims=True), 1e-12)
        A_m = np.asarray(a_tr_mat, dtype=np.float32)
        if A_m.ndim == 1:
            A_m = A_m[:, None]
        A_m = A_m - A_m.mean(axis=0, keepdims=True)
        A_m /= np.maximum(np.linalg.norm(A_m, axis=0, keepdims=True), 1e-12)
        corr_max = np.abs(S_mat @ A_m).max(axis=1)
        for ci in range(len(cands)):
            scores[ci] = max(scores[ci], 0.85 * float(corr_max[ci]) * max(0.2, cands[ci][2]))

    # Recency tie-break when neither weight nor activation matrix was provided
    if float(scores.max()) < 1e-9:
        for ci, (_, si, bw) in enumerate(cands):
            scores[ci] = bw * (1.0 + 0.05 * max(0, int(si.get("layer", 0))))

    top_idx = np.argsort(-scores, kind="mergesort")[:max_k]
    return [(cands[int(i)][0], cands[int(i)][1]) for i in top_idx.tolist()]


@torch.no_grad()
def _build_upstream_pool(
    stream_info: dict[str, dict[str, Any]],
    l: int,
    site: str,
    x_tr_shape: tuple[int, int],
    *,
    max_pool: int = 1024,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    calc_dev: torch.device,
) -> dict[str, Any]:
    """Build normalized upstream pool `(pool, Sd_t, Sm_t, bw_sqrt)` on `calc_dev`."""
    pool: list[tuple[float, str, dict[str, Any], float]] = []
    for sn, si in stream_info.items():
        act_tr = si.get("act_tr")
        if act_tr is None or tuple(act_tr.shape) != tuple(x_tr_shape):
            continue
        sl_s = int(si.get("layer", -1))
        ssub_s = str(si.get("sublayer", ""))
        is_up = (sl_s < l) or (sl_s == l and ssub_s == "attn" and site == "mlp")
        if not is_up:
            continue
        bw = float(bank_route_w_fn(sl_s, l, site)) if (bank_route_w_fn is not None and sl_s >= 0) else 1.0
        if bw < 0.01:
            continue
        var_s = float(np.var(act_tr))
        if var_s < 1e-12:
            continue
        pool.append((bw * var_s, sn, si, bw))

    if not pool:
        return {
            "x_tr_shape": tuple(x_tr_shape),
            "pool": [],
            "wd_idx": [],
            "wd_t": None,
            "Sd_t": None,
            "Sm_t": None,
            "bw_sqrt": None,
        }
    if len(pool) > max_pool:
        pool.sort(key=lambda z: -z[0])
        pool = pool[:max_pool]

    n_up = len(pool)
    wd_idx = [i for i, (_, _, si, _) in enumerate(pool) if si.get("write_dir") is not None]
    Sd_t: torch.Tensor | None = None
    wd_t: torch.Tensor | None = None
    if wd_idx:
        Sd_np = np.stack([np.asarray(pool[i][2]["write_dir"], dtype=np.float32) for i in wd_idx], axis=0)
        Sd_t = torch.as_tensor(np.ascontiguousarray(Sd_np), dtype=torch.float32, device=calc_dev)
        Sd_t = Sd_t / Sd_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if len(wd_idx) < n_up:
            wd_t = torch.as_tensor(wd_idx, dtype=torch.long, device=calc_dev)

    Sm_np = np.stack([np.asarray(p[2]["act_tr"], dtype=np.float32).reshape(-1) for p in pool], axis=1)
    Sm_t = torch.as_tensor(np.ascontiguousarray(Sm_np), dtype=torch.float32, device=calc_dev)
    Sm_t = Sm_t - Sm_t.mean(dim=0, keepdim=True)
    Sm_t = Sm_t / Sm_t.norm(dim=0, keepdim=True).clamp_min(1e-12)

    bw_sqrt = torch.as_tensor(
        [math.sqrt(max(0.01, p[3])) for p in pool], dtype=torch.float32, device=calc_dev
    )
    return {
        "x_tr_shape": tuple(x_tr_shape),
        "pool": pool,
        "wd_idx": wd_idx,
        "wd_t": wd_t,
        "Sd_t": Sd_t,
        "Sm_t": Sm_t,
        "bw_sqrt": bw_sqrt,
    }


@torch.no_grad()
def _rank_ema_upstream_streams(
    stream_info: dict[str, dict[str, Any]],
    layer_idx: int,
    sublayer_cur: str,
    target_shape: tuple[int, int],
    decays: Sequence[float],
    *,
    a_tr_mat: np.ndarray,
    w_read_mat: np.ndarray | None = None,
    max_k: int = 48,
    max_pool: int = 256,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    lift_ctx: LiftContext | None = None,
    device: torch.device | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Rank strictly upstream streams by **EMA-filtered correlation** with slow-integrating target units.

    Standard instantaneous correlation misses slow-EMA topic integrators (`corr(EMA(u), u) ~ sqrt((1-a)/(1+a))`),
    so this applies the causal Toeplitz decay kernel to the upstream pool in one batched matmul before scoring.
    """
    B_tr, T_tr = int(target_shape[0]), int(target_shape[1])
    if not stream_info or not decays or T_tr < 2 or a_tr_mat.size == 0:
        return []
    dev_use = device if device is not None else (lift_ctx.dev if lift_ctx is not None else torch.device("cpu"))
    calc_dev = dev_use if dev_use.type in ("cuda", "mps") else torch.device("cpu")

    if lift_ctx is not None:
        up_pack = lift_ctx.upstream_pool(
            stream_info, layer_idx, sublayer_cur, target_shape,
            max_pool=max_pool, bank_route_w_fn=bank_route_w_fn, device=calc_dev,
        )
    else:
        up_pack = _build_upstream_pool(
            stream_info, layer_idx, sublayer_cur, target_shape,
            max_pool=max_pool, bank_route_w_fn=bank_route_w_fn, calc_dev=calc_dev,
        )

    pool: list[tuple[float, str, dict[str, Any], float]] = up_pack["pool"]
    if not pool:
        return []
    if len(pool) <= max_k:
        return [(p[1], p[2]) for p in pool]

    n_up = len(pool)
    N_tr = B_tr * T_tr
    A_m = np.asarray(a_tr_mat, dtype=np.float32)
    if A_m.ndim == 1:
        A_m = A_m[:, None]
    if A_m.shape[0] != N_tr:
        return [(p[1], p[2]) for p in pool[:max_k]]

    Am_t = torch.as_tensor(np.ascontiguousarray(A_m), dtype=torch.float32, device=calc_dev)
    Am_t = Am_t - Am_t.mean(dim=0, keepdim=True)
    Am_t = Am_t / Am_t.norm(dim=0, keepdim=True).clamp_min(1e-12)

    # Reuse cached raw upstream activations `[n_up, B_tr, T_tr]` on `LiftContext` (ZERO per-head CPU re-upload!)
    # and hoist normalized `S_ema` per `(layer_idx, quantized_decay)` across all heads in layer `l`!
    raw_cache_key = (int(layer_idx), str(sublayer_cur), len(stream_info), str(calc_dev), n_up)
    S_t: torch.Tensor | None = None
    if lift_ctx is not None:
        S_t = lift_ctx._ema_raw_cache.get(raw_cache_key)
    if S_t is None or tuple(S_t.shape) != (n_up, B_tr, T_tr):
        S_raw = np.stack([np.asarray(p[2]["act_tr"], dtype=np.float32) for p in pool], axis=0)
        S_t = torch.as_tensor(np.ascontiguousarray(S_raw), dtype=torch.float32, device=calc_dev)
        if lift_ctx is not None:
            lift_ctx._ema_raw_cache[raw_cache_key] = S_t

    scores = torch.zeros(n_up, dtype=torch.float32, device=calc_dev)
    for dec_v in decays:
        d_f = float(dec_v)
        if not (0.10 <= d_f <= 0.999):
            continue
        q_dec = round(d_f, 3)
        scan_key = (*raw_cache_key, q_dec)
        S_ema = lift_ctx._ema_scan_cache.get(scan_key) if lift_ctx is not None else None
        if S_ema is None or tuple(S_ema.shape) != (n_up, N_tr):
            # `O(n_up * B_tr * T_tr * 64)` block-parallel scan (ZERO `[T, T]` Toeplitz allocation!)
            S_ema = _chunked_ema_scan_torch(
                S_t, q_dec, time_dim=-1, scale_one_minus_a=False, chunk=64,
            ).reshape(n_up, N_tr)
            S_ema = S_ema - S_ema.mean(dim=1, keepdim=True)
            S_ema = S_ema / S_ema.norm(dim=1, keepdim=True).clamp_min(1e-12)
            if lift_ctx is not None:
                lift_ctx._ema_scan_cache[scan_key] = S_ema
        corr_max = (S_ema @ Am_t).abs().amax(dim=1)
        scores = torch.maximum(scores, corr_max)
        if lift_ctx is None:
            del S_ema

    # Also blend `W_v` bridge cosine when available
    Sd_t: torch.Tensor | None = up_pack["Sd_t"]
    wd_idx: list[int] = up_pack["wd_idx"]
    wd_t: torch.Tensor | None = up_pack["wd_t"]
    if w_read_mat is not None and w_read_mat.size > 0 and Sd_t is not None and wd_idx:
        Wr = np.asarray(w_read_mat, dtype=np.float32)
        if Wr.ndim == 1:
            Wr = Wr[None, :]
        Wr_t = torch.as_tensor(np.ascontiguousarray(Wr), dtype=torch.float32, device=calc_dev)
        Wr_t = Wr_t / Wr_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos_max = (Wr_t @ Sd_t.T).abs().amax(dim=0) * 0.85
        if len(wd_idx) == n_up:
            scores = torch.maximum(scores, cos_max)
        else:
            assert wd_t is not None
            scores.index_copy_(0, wd_t, torch.maximum(scores.index_select(0, wd_t), cos_max))
        del Wr_t, cos_max

    bw_sqrt: torch.Tensor = up_pack["bw_sqrt"]
    scores = scores * bw_sqrt
    k_sel = min(max_k, n_up)
    top_idx = torch.topk(scores, k=k_sel, largest=True, sorted=True).indices.cpu().tolist()
    if lift_ctx is None:
        del S_t
    del Am_t, scores
    return [(pool[i][1], pool[i][2]) for i in top_idx]


@torch.no_grad()
def _per_unit_upstream_candidates(
    stream_info: dict[str, dict[str, Any]],
    l: int,
    site: str,
    x_tr_shape: tuple[int, int],
    w_read_mat: np.ndarray | None,
    a_tr_mat: np.ndarray | None,
    *,
    top_k_per_unit: int = 32,
    max_pool: int = 1024,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    device: torch.device | None = None,
    lift_ctx: LiftContext | None = None,
    w_read_mats: Sequence[np.ndarray | None] | None = None,
) -> Any:
    """Per-unit vectorized cross-layer upstream matching via ONE batched matmul (`max_pool=1024`).

    Combines weight alignment `|W_read_norm @ S_dirs.T|` and activation correlation `|A_tr_norm.T @ S_tr_norm|`,
    weighted by `sqrt(bank_route_w)`, returning per-unit top-`top_k_per_unit` `(stream_name, stream_info, score)` lists.
    When `w_read_mats` is passed, computes `act_corr` ONCE and returns a list of results (one per read matrix).
    """
    multi = w_read_mats is not None
    w_list: list[np.ndarray | None] = list(w_read_mats) if multi else [w_read_mat]

    n_u = 0
    for wm in w_list:
        if wm is not None and wm.size > 0:
            n_u = int(wm.shape[0]) if wm.ndim >= 2 else 1
            break
    if n_u <= 0 and a_tr_mat is not None and a_tr_mat.size > 0:
        n_u = int(a_tr_mat.shape[1]) if a_tr_mat.ndim >= 2 else 1
    if n_u <= 0 or not stream_info:
        empty = [[] for _ in range(n_u)]
        return [copy.deepcopy(empty) for _ in w_list] if multi else empty

    calc_dev = device if (device is not None and device.type in ("cuda", "mps")) else torch.device("cpu")
    if lift_ctx is not None:
        up_pack = lift_ctx.upstream_pool(
            stream_info, l, site, x_tr_shape,
            max_pool=max_pool, bank_route_w_fn=bank_route_w_fn, device=calc_dev,
        )
    else:
        up_pack = _build_upstream_pool(
            stream_info, l, site, x_tr_shape,
            max_pool=max_pool, bank_route_w_fn=bank_route_w_fn, calc_dev=calc_dev,
        )

    pool: list[tuple[float, str, dict[str, Any], float]] = up_pack["pool"]
    if not pool:
        empty = [[] for _ in range(n_u)]
        return [copy.deepcopy(empty) for _ in w_list] if multi else empty

    n_up = len(pool)
    Sd_t: torch.Tensor | None = up_pack["Sd_t"]
    Sm_t: torch.Tensor | None = up_pack["Sm_t"]
    wd_idx: list[int] = up_pack["wd_idx"]
    wd_t: torch.Tensor | None = up_pack["wd_t"]
    bw_sqrt: torch.Tensor = up_pack["bw_sqrt"]

    # Compute batched activation correlation `|A_tr_norm.T @ S_tr_norm|` ONCE and reuse across `w_list`
    act_corr: torch.Tensor | None = None
    if a_tr_mat is not None and a_tr_mat.size > 0 and Sm_t is not None:
        Am_np = np.asarray(a_tr_mat, dtype=np.float32)
        if Am_np.ndim == 1:
            Am_np = Am_np[:, None]
        if Am_np.shape[1] == n_u and Sm_t.shape[0] == Am_np.shape[0]:
            Am_t = torch.as_tensor(np.ascontiguousarray(Am_np), dtype=torch.float32, device=calc_dev)
            Am_t = Am_t - Am_t.mean(dim=0, keepdim=True)
            Am_t = Am_t / Am_t.norm(dim=0, keepdim=True).clamp_min(1e-12)
            act_corr = (Am_t.T @ Sm_t).abs()
            del Am_t

    k_take = min(max(1, int(top_k_per_unit)), n_up)
    all_outs: list[list[list[tuple[str, dict[str, Any], float]]]] = []

    for wi, wm in enumerate(w_list):
        if act_corr is not None:
            scores_mat = act_corr if (len(w_list) == 1) else act_corr.clone()
        else:
            scores_mat = torch.zeros((n_u, n_up), dtype=torch.float32, device=calc_dev)

        if wm is not None and wm.size > 0 and Sd_t is not None:
            Wr_np = np.asarray(wm, dtype=np.float32)
            if Wr_np.ndim == 1:
                Wr_np = Wr_np[None, :]
            Wr_t = torch.as_tensor(np.ascontiguousarray(Wr_np), dtype=torch.float32, device=calc_dev)
            Wr_t = Wr_t / Wr_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            w_cos = (Wr_t @ Sd_t.T).abs()
            if len(wd_idx) == n_up:
                scores_mat = w_cos if act_corr is None else torch.maximum(scores_mat, w_cos)
            else:
                assert wd_t is not None
                if act_corr is None:
                    scores_mat.index_copy_(1, wd_t, w_cos)
                else:
                    scores_mat.index_copy_(1, wd_t, torch.maximum(scores_mat.index_select(1, wd_t), w_cos))
            del Wr_t, w_cos

        scores_mat = scores_mat * bw_sqrt.unsqueeze(0)
        top_vals, top_idx = torch.topk(scores_mat, k=k_take, dim=1, largest=True, sorted=True)
        tv_cpu = top_vals.cpu().numpy()
        ti_cpu = top_idx.cpu().numpy()
        del scores_mat, top_vals, top_idx

        out: list[list[tuple[str, dict[str, Any], float]]] = []
        for u_i in range(n_u):
            row_out: list[tuple[str, dict[str, Any], float]] = []
            for k_i in range(k_take):
                sc_v = float(tv_cpu[u_i, k_i])
                if sc_v <= 1e-4:
                    break
                p_idx = int(ti_cpu[u_i, k_i])
                row_out.append((pool[p_idx][1], pool[p_idx][2], sc_v))
            out.append(row_out)
        all_outs.append(out)

    if act_corr is not None:
        del act_corr
    return all_outs if multi else all_outs[0]


def _try_amplitude_tiered_case(
    toks: Sequence[int],
    lag: int,
    x_tr_lag: np.ndarray,
    x_va_lag: np.ndarray,
    a_tr: np.ndarray,
    a_va: np.ndarray,
    r2_va_base: float,
    *,
    b_dof: int,
    strict_dof: bool,
    tlit_fn: Callable[[int], Any],
    isin_lut: np.ndarray | None = None,
    min_gain_va: float = 0.08,
    min_r2_va: float | None = 0.15,
) -> tuple[Any, np.ndarray, np.ndarray, float, float, int] | None:
    """Test 2- or 3-tier `(case stream ((vec hi) 2) ((vec lo) 1) (else 0))` for heterogeneous amplitudes.

    Decides tier upgrade strictly on train + internal train split (`>= +min_gain_va` gain over binary `(in? ...)`
    AND `expr_dof < b_dof`), then evaluates held-out `x_va` ONCE to verify.
    Returns `(case_expr, tier_tr, tier_va, r2_tr, r2_va, n_tiers)` or `None`.
    """
    del r2_va_base  # upgrade decision must never use held-out `x_va`
    uniq_t = list(dict.fromkeys(int(t) for t in toks))
    if len(uniq_t) < 2:
        return None
    mu_pairs: list[tuple[float, int]] = []
    for t in uniq_t:
        mt = x_tr_lag == t
        if int(mt.sum()) >= 1:
            mu_pairs.append((float(a_tr[mt].mean()), t))
    if len(mu_pairs) < 2:
        return None
    mu_pairs.sort(key=lambda z: -z[0])  # descending by train amplitude
    mus = [z[0] for z in mu_pairs]
    ordered_t = [z[1] for z in mu_pairs]
    if mus[0] <= 1e-4 or (mus[0] - mus[-1]) < 0.25 * max(abs(mus[0]), 1e-4):
        return None

    y_f = a_tr.reshape(-1).astype(np.float64)
    y_c = y_f - y_f.mean()
    y_ss = float(np.dot(y_c, y_c))
    if y_ss < 1e-12:
        return None

    base_f_tr = _fast_isin(x_tr_lag, ordered_t, isin_lut).astype(np.float64)
    r2_tr_base = _unsigned_r2_1d(base_f_tr, y_c, y_ss)

    k = len(ordered_t)
    # Precompute per-token masks on train
    tok_masks_tr = [x_tr_lag == t for t in ordered_t]

    best_tr_r2 = -1.0
    best_tiers: list[list[int]] | None = None
    best_f_tr: np.ndarray | None = None

    # 2-tier splits: hi=2, lo=1, else=0
    for c1 in range(1, k):
        hi_t, lo_t = ordered_t[:c1], ordered_t[c1:]
        m_hi = np.zeros_like(x_tr_lag, dtype=bool)
        for j in range(c1):
            m_hi |= tok_masks_tr[j]
        m_lo = np.zeros_like(x_tr_lag, dtype=bool)
        for j in range(c1, k):
            m_lo |= tok_masks_tr[j]
        f_tr = np.where(m_hi, 2.0, np.where(m_lo, 1.0, 0.0))
        r2_t = _unsigned_r2_1d(f_tr, y_c, y_ss)
        if r2_t > best_tr_r2:
            best_tr_r2 = r2_t
            best_tiers = [hi_t, lo_t]
            best_f_tr = f_tr

    # 3-tier splits: hi=3, mid=2, lo=1, else=0 (when k >= 3 and k <= 16 for speed)
    if 3 <= k <= 16:
        for c1 in range(1, k - 1):
            m_hi = np.zeros_like(x_tr_lag, dtype=bool)
            for j in range(c1):
                m_hi |= tok_masks_tr[j]
            for c2 in range(c1 + 1, k):
                m_mid = np.zeros_like(x_tr_lag, dtype=bool)
                for j in range(c1, c2):
                    m_mid |= tok_masks_tr[j]
                m_lo = np.zeros_like(x_tr_lag, dtype=bool)
                for j in range(c2, k):
                    m_lo |= tok_masks_tr[j]
                f_tr = np.where(m_hi, 3.0, np.where(m_mid, 2.0, np.where(m_lo, 1.0, 0.0)))
                r2_t = _unsigned_r2_1d(f_tr, y_c, y_ss)
                if r2_t > best_tr_r2 + 0.02:
                    best_tr_r2 = r2_t
                    best_tiers = [ordered_t[:c1], ordered_t[c1:c2], ordered_t[c2:]]
                    best_f_tr = f_tr

    if best_tiers is None or best_f_tr is None or best_tr_r2 < r2_tr_base + min_gain_va:
        return None

    vs_tr = int(x_tr_lag.shape[0]) if x_tr_lag.ndim >= 1 else 0
    if vs_tr >= 4:
        h_tr = vs_tr // 2
        r2_int_base = _heldout_r2_1d(base_f_tr[:h_tr], a_tr[:h_tr], base_f_tr[h_tr:], a_tr[h_tr:])
        r2_int_tier = _heldout_r2_1d(best_f_tr[:h_tr], a_tr[:h_tr], best_f_tr[h_tr:], a_tr[h_tr:])
        if r2_int_tier < r2_int_base + min_gain_va:
            return None

    n_tiers = len(best_tiers)
    stream_ex: Any = "in" if lag == 0 else ["prev", "in", lag]
    clauses: list[Any] = []
    for ti_idx, tier_toks in enumerate(best_tiers):
        val_i = n_tiers - ti_idx
        pat: Any = tlit_fn(tier_toks[0]) if len(tier_toks) == 1 else ["vec", *(tlit_fn(t) for t in tier_toks)]
        clauses.append([pat, val_i])
    clauses.append(["else", 0])
    case_ex: Any = ["case", stream_ex, *clauses]
    if strict_dof and shrdlu.expr_dof(case_ex) >= b_dof:
        return None

    f_va = np.zeros(x_va_lag.shape, dtype=np.float64)
    for ti_idx, tier_toks in enumerate(best_tiers):
        val_i = float(n_tiers - ti_idx)
        m_v = _fast_isin(x_va_lag, tier_toks, isin_lut)
        f_va = np.where(m_v, val_i, f_va)

    r2_va_tier = _heldout_r2_1d(best_f_tr, a_tr, f_va, a_va)
    if min_r2_va is not None and r2_va_tier < min_r2_va:
        return None
    return (case_ex, best_f_tr, f_va, best_tr_r2, r2_va_tier, n_tiers)
