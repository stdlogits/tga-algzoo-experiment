"""Dual S/R-Lens specialized v4 circuit lifters, shared `LiftContext`, and fast unit recruitment.

Extracted from `tga_algzoo/decompile.py` (every public & internal symbol imported by `peel.py`,
`cli.py`, and `tests/` is re-exported on `tga_algzoo.decompile`).
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, shrdlu
from .decompile_ledger import (
    EPS,
    DecompileConfig,
    _CircuitEntry,
    _in_set_expr,
    _round_clean,
    _score_copy_expr,
    _score_vote_expr,
    _shift_array,
    _slice_br_run,
    _tok_lit,
)


# --- Tokenizer, Naming & Unit DOF Helpers --------------------------------------------------------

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
        _tobj_d = tok_obj

        @lru_cache(maxsize=65536)
        def _dec_cached(tid: int) -> str:
            return _tobj_d.decode([tid])

        def _dec_wrap(tid: int) -> str:
            return _dec_cached(int(tid))

        _dec_wrap._agy_cached = True  # type: ignore[attr-defined]
        dec_fn = _dec_wrap
    elif dec_fn is not None and not getattr(dec_fn, "_agy_cached", False) and getattr(dec_fn, "__wrapped__", None) is None:
        _raw_d = dec_fn

        @lru_cache(maxsize=65536)
        def _dec_cached_u(tid: int) -> str:
            return _raw_d(tid)

        def _dec_wrap_u(tid: int) -> str:
            return _dec_cached_u(int(tid))

        _dec_wrap_u._agy_cached = True  # type: ignore[attr-defined]
        dec_fn = _dec_wrap_u

    if enc_fn is None and tok_obj is not None:
        _tobj_e = tok_obj

        @lru_cache(maxsize=65536)
        def _enc_cached(s: str) -> tuple[int, ...]:
            return tuple(int(i) for i in _tobj_e.encode(s, add_special_tokens=False))

        def _enc_wrap(s: str) -> list[int]:
            return list(_enc_cached(s))

        _enc_wrap._agy_cached = True  # type: ignore[attr-defined]
        enc_fn = _enc_wrap
    elif enc_fn is not None and not getattr(enc_fn, "_agy_cached", False) and getattr(enc_fn, "__wrapped__", None) is None:
        _raw_e = enc_fn

        @lru_cache(maxsize=65536)
        def _enc_cached_u(s: str) -> tuple[int, ...]:
            return tuple(int(i) for i in _raw_e(s))

        def _enc_wrap_u(s: str) -> list[int]:
            return list(_enc_cached_u(s))

        _enc_wrap_u._agy_cached = True  # type: ignore[attr-defined]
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
        cur_desc = ("or", cur_desc, scored[best_j][1])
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
) -> list[list[int]]:
    """Vectorized `A_norm @ A_norm.T` connected-component clustering (replaces O(N^2) Python loops)."""
    N = int(vecs.shape[0])
    if N <= 1:
        return [list(range(N))] if N == 1 else []
    vf = np.ascontiguousarray(vecs, dtype=np.float32)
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
    """Excess kurtosis per column `[N, U]` -> `[U]` (computed in float32 to avoid copies)."""
    xf = np.asarray(mat_nt, dtype=np.float32)
    xc = xf - xf.mean(axis=0, keepdims=True)
    v = np.maximum(np.mean(xc * xc, axis=0), 1e-12)
    return (np.mean((xc * xc) ** 2, axis=0) / (v * v) - 3.0).astype(np.float64)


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
        doc_counts_all = np.bincount(pair_toks, minlength=max_f_tok)
        n_docs_arr = doc_counts_all[tids]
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
) -> list[dict[str, Any]]:
    """Discover natural ordered / periodic token families directly from the tokenizer vocabulary."""
    if decode_token is None or V < 16:
        return []
    cache_key = (decode_token, encode_token, int(V))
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
    return families


def _build_structural_token_classes(
    V: int,
    decode_token: Callable[[int], str] | None,
    *,
    bos_id: int = 0,
    max_scan: int = 65536,
) -> list[dict[str, Any]]:
    """Deterministic zero-DOF tokenizer-structural & morphological token classes for weight-first S-lens testing.

    Classes: `bos`, `leading_space`, `subword_cont`, `capitalized`, `all_caps`, `ascii_digit`,
    `punct`, `whitespace`, `newline`, `open_bracket`, `close_bracket`.
    """
    if decode_token is None or V < 16:
        return []
    cache_key = (decode_token, int(V), int(bos_id))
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

    best: dict[str, Any] | None = None
    best_score = 0.0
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
            m_tr, m_va = fam["m_tr"], fam["m_va"]
            v_tr, v_va = fam["v_tr"], fam["v_va"]
        else:
            m_tr = _fast_isin(x_tr, tids)
            m_va = _fast_isin(x_va, tids)
            if int(m_tr.sum()) < 6 or int(m_va.sum()) < 4:
                continue
            if len(set(x_tr[m_tr].tolist())) < 4 or len(set(x_va[m_va].tolist())) < 3:
                continue
            v_tr = np.zeros_like(act_tr, dtype=np.float64)
            v_va = np.zeros_like(act_va, dtype=np.float64)
            for t_i, v_i in zip(tids.tolist(), vals.tolist()):
                v_tr[x_tr == t_i] = v_i
                v_va[x_va == t_i] = v_i

        if lin_pass:
            r_tr = _corr_on(act_tr, v_tr, m_tr)
            r_va = _corr_on(act_va, v_va, m_va)
            if r_tr * r_va > 0 and abs(r_va) >= min_val_corr:
                branches: list[Any] = [
                    [tlit_fn(int(t)), int(v) if float(v).is_integer() else float(v)]
                    for t, v in zip(tids.tolist(), vals.tolist())
                ]
                branches.append(["else", 0])
                ex = ["case", "in", *branches]
                sc_c = r2_lin * abs(r_va)
                if sc_c > best_score:
                    best_score = sc_c
                    best = {
                        "kind": "value-manifold",
                        "family": fam["name"],
                        "mode": "linear",
                        "period": None,
                        "expr": ex,
                        "weight_r2": round(r2_lin, 4),
                        "val_corr": round(r_va, 4),
                        "sym_tr": v_tr,
                        "sym_va": v_va,
                        "mask_tr": m_tr,
                        "mask_va": m_va,
                        "gloss": f"linear {fam['name']} axis (wR2={r2_lin:.2f}, r_val={r_va:.2f})",
                    }

        for P, r2_mod, phi in mod_hits:
            mv_tr = np.mod(v_tr, P)
            mv_va = np.mod(v_va, P)
            f_tr = np.cos(2.0 * math.pi * mv_tr / float(P) - phi)
            f_va = np.cos(2.0 * math.pi * mv_va / float(P) - phi)
            r_tr = _corr_on(act_tr, f_tr, m_tr)
            r_va = _corr_on(act_va, f_va, m_va)
            if r_tr * r_va > 0 and abs(r_va) >= min_val_corr:
                branches = [
                    [tlit_fn(int(t)), int(v) if float(v).is_integer() else float(v)]
                    for t, v in zip(tids.tolist(), vals.tolist())
                ]
                branches.append(["else", 0])
                ex = ["%", ["case", "in", *branches], P]
                sc_c = r2_mod * abs(r_va)
                if sc_c > best_score:
                    best_score = sc_c
                    best = {
                        "kind": "modular-manifold",
                        "family": fam["name"],
                        "mode": f"mod-{P}",
                        "period": P,
                        "expr": ex,
                        "weight_r2": round(r2_mod, 4),
                        "val_corr": round(r_va, 4),
                        "sym_tr": mv_tr,
                        "sym_va": mv_va,
                        "mask_tr": m_tr,
                        "mask_va": m_va,
                        "gloss": f"mod-{P} {fam['name']} manifold (wR2={r2_mod:.2f}, r_val={r_va:.2f})",
                    }
    return best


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
    return rs_lenses.r_read_batch_tensor(l, site, W_read, W_U_dt)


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
    B_tot, Tq = int(ref_t.shape[0]), int(ref_t.shape[1])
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
        a_tr_parts.append(ov_t[:vs].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(ov_t[vs:].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device=calc_dev, dtype=torch.float32))
    if mlp_idx and isinstance(mlp_t, torch.Tensor):
        mi = torch.as_tensor(mlp_idx, dtype=torch.long, device=mlp_t.device)
        a_tr_parts.append(mlp_t[:vs].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(mlp_t[vs:].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device=calc_dev, dtype=torch.float32))

    A_tr = torch.cat(a_tr_parts, dim=1) if len(a_tr_parts) > 1 else a_tr_parts[0]
    A_va = torch.cat(a_va_parts, dim=1) if len(a_va_parts) > 1 else a_va_parts[0]
    A_tr_mean = A_tr.mean(dim=0, keepdim=True)
    A_tr_c = A_tr - A_tr_mean
    sst_tr = A_tr_c.square().sum(dim=0)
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
    )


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

    excl_base = {str(u).rstrip("+-") for u in excluded_units} | seed_base
    live_mask_np = np.array([nm not in excl_base for nm in cache.unit_names], dtype=bool)
    if not live_mask_np.any():
        return dedup_seeds
    live_mask = torch.as_tensor(live_mask_np, dtype=torch.bool, device=calc_dev)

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
        cand_mask = r2_tr >= float(min_r2_tr)
        if not bool(cand_mask.any().item()):
            return dedup_seeds
        hit_idx = cand_mask.nonzero(as_tuple=False).flatten()
        hit_scores = r2_tr.index_select(0, hit_idx)
        k_sel = min(budget, int(hit_idx.numel()))
        top_pos = torch.topk(hit_scores, k=k_sel, largest=True, sorted=True).indices
        rec_idx = hit_idx.index_select(0, top_pos)

        slopes = dots.index_select(0, rec_idx) / xss  # [k_sel]
        x_va_c = X_va[:, 0] - x_m
        A_va_sel = cache.A_va.index_select(1, rec_idx)
        A_va_hat = x_va_c.unsqueeze(1) * slopes.unsqueeze(0) + cache.A_tr_mean.index_select(1, rec_idx)
        sse_va = (A_va_sel - A_va_hat).square().sum(dim=0)
        sst_va = (A_va_sel - A_va_sel.mean(dim=0, keepdim=True)).square().sum(dim=0)
        r2_va = torch.where(
            sst_va > 1e-10,
            1.0 - sse_va / sst_va.clamp_min(1e-12),
            torch.zeros_like(sst_va),
        )
        rec_idx_cpu = rec_idx.cpu().tolist()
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
    cand_mask = r2_tr >= float(min_r2_tr)
    if not bool(cand_mask.any().item()):
        return dedup_seeds
    hit_idx = cand_mask.nonzero(as_tuple=False).flatten()
    hit_scores = r2_tr.index_select(0, hit_idx)
    k_sel = min(budget, int(hit_idx.numel()))
    top_pos = torch.topk(hit_scores, k=k_sel, largest=True, sorted=True).indices
    rec_idx = hit_idx.index_select(0, top_pos)

    W_rec = W_all.index_select(1, rec_idx)
    A_va_sel = cache.A_va.index_select(1, rec_idx)
    A_va_hat = X_va_c @ W_rec + cache.A_tr_mean.index_select(1, rec_idx)
    sse_va = (A_va_sel - A_va_hat).square().sum(dim=0)
    sst_va = (A_va_sel - A_va_sel.mean(dim=0, keepdim=True)).square().sum(dim=0)
    r2_va = torch.where(
        sst_va > 1e-10,
        1.0 - sse_va / sst_va.clamp_min(1e-12),
        torch.zeros_like(sst_va),
    )
    rec_idx_cpu = rec_idx.cpu().tolist()
    r2_va_cpu = r2_va.cpu().tolist()
    out = list(dedup_seeds)
    for ci, rv in zip(rec_idx_cpu, r2_va_cpu):
        if rv >= float(min_r2_va):
            out.append(cache.unit_names[int(ci)])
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
        self._recruit_caches: dict[int, _LayerRecruitCache | None] = {}
        self._bgdn_unroll: dict[int, tuple[lens.UnrolledBGDN, np.ndarray] | None] = {}
        self._mlp_slens: dict[int, dict[str, Any]] = {}
        self._qhi_cache: dict[tuple[int, str, float], tuple[np.ndarray, np.ndarray]] = {}
        self._top_toks_cache: dict[tuple[int, str, int, int, int, float], list[int]] = {}
        self._upstream_pool_cache: dict[tuple[int, str, int, str, int], dict[str, Any]] = {}
        self._lag_x_tr: dict[int, np.ndarray] = {}
        self._lag_pos_maps: dict[int, dict[int, np.ndarray]] = {}
        self._lag_tok_counts: dict[int, np.ndarray] = {}
        if x_tr is not None:
            self.set_x_tr(x_tr)

    def set_x_tr(self, x_tr: np.ndarray) -> None:
        T_tr = int(x_tr.shape[1]) if x_tr.ndim == 2 else 1
        self._lag_x_tr = {k: _lag_arr(x_tr, k) for k in range(min(4, T_tr))}
        self._lag_pos_maps = {k: _build_token_index(arr) for k, arr in self._lag_x_tr.items()}
        self._lag_tok_counts = {}
        for k, arr in self._lag_x_tr.items():
            xf = arr.reshape(-1)
            xv = xf[xf >= 0] if (xf.size and int(xf.min()) < 0) else xf
            if xv.size and int(xv.max()) <= 262_144:
                self._lag_tok_counts[k] = np.bincount(xv, minlength=int(xv.max()) + 1)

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
            self._recruit_caches[l] = build_layer_recruit_cache(
                self.lst, self.base_run, l, self.vs, device=self.dev
            )
        return self._recruit_caches[l]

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
        deriving `W_g ± W_u` peaks, z-scores, spectral tokens, `fam_vals`, and `struct_hits` on both
        poles linearly on device, then returning lightweight `m_ids`-indexed views!"""
        has_struct = bool(struct_classes)
        has_fams = bool(fam_tids_t)
        cached = self._mlp_slens.get(l)
        need_compute = (
            cached is None
            or cached["max_tokens"] < max_tokens
            or (has_struct and not cached["has_struct"])
            or (need_spectral and not cached["need_spectral"])
            or (has_fams and not cached["has_fams"])
        )
        if need_compute:
            ly = self.lst.layers[l]
            M_l = int(ly.mlp.shape[0])
            W_g = ly.mlp[:, 0].astype(np.float32)
            W_u = ly.mlp[:, 1].astype(np.float32)
            V = int(self.W_E_dt.shape[0])
            eff_max = max(max_tokens, 24)
            eff_struct = has_struct or (cached["has_struct"] if cached is not None else False)
            eff_spec = need_spectral or (cached["need_spectral"] if cached is not None else False)
            eff_fams = has_fams or (cached["has_fams"] if cached is not None else False)
            s_classes = struct_classes if has_struct else (cached.get("_struct_classes") if cached else None)
            f_tids = fam_tids_t if has_fams else (cached.get("_fam_tids_t") if cached else None)

            def _sr_chunk(W_c: np.ndarray) -> torch.Tensor:
                if self.rs_lenses is not None:
                    return self.rs_lenses.s_read_batch_tensor(l, "mlp", W_c, self.W_E_dt)
                return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=self.dev, dtype=self.dt) @ self.W_E_dt.T

            def _max_z_chunk(mat_t: torch.Tensor) -> list[float]:
                mf = mat_t.float()
                mu = mf.mean(dim=-1)
                sd = mf.std(dim=-1, correction=0).clamp_min(1e-8)
                return ((mf.amax(dim=-1) - mu) / sd).cpu().tolist()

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
            struct_hits_p: list[tuple[str, list[int], float] | None] = []
            struct_hits_m: list[tuple[str, list[int], float] | None] = []
            fam_stds_parts: list[np.ndarray] = []
            fam_mats_parts: list[list[np.ndarray]] = [[] for _ in (f_tids or [])]

            for s0 in range(0, M_l, 256):
                e0 = min(M_l, s0 + 256)
                sr_g = _sr_chunk(W_g[s0:e0])
                sr_u = _sr_chunk(W_u[s0:e0])
                g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=eff_max))
                u_peaks.extend(_extract_slens_peaks_batch(sr_u, max_tokens=eff_max))
                sr_plus = sr_g + sr_u
                sr_minus = sr_g - sr_u
                gp_peaks.extend(_extract_slens_peaks_batch(sr_plus, max_tokens=eff_max))
                gm_peaks.extend(_extract_slens_peaks_batch(sr_minus, max_tokens=eff_max))
                gp_z.extend(_max_z_chunk(sr_plus))
                gm_z.extend(_max_z_chunk(sr_minus))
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
                if s_classes:
                    struct_hits_p.extend(_detect_structural_class_batch(sr_plus, s_classes))
                    struct_hits_m.extend(_detect_structural_class_batch(sr_minus, s_classes))
                else:
                    none_s = [None] * (e0 - s0)
                    struct_hits_p.extend(none_s)
                    struct_hits_m.extend(none_s)
                if f_tids:
                    srf_p = sr_plus.float()
                    fam_stds_parts.append(srf_p.std(dim=-1, correction=0).cpu().numpy())
                    for fi, tids_t in enumerate(f_tids):
                        fam_mats_parts[fi].append(srf_p.index_select(1, tids_t).cpu().numpy())
                del sr_g, sr_u, sr_plus, sr_minus

            cached = {
                "max_tokens": eff_max,
                "has_struct": bool(s_classes),
                "need_spectral": eff_spec,
                "has_fams": bool(f_tids),
                "_struct_classes": s_classes,
                "_fam_tids_t": f_tids,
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
                "struct_hits": struct_hits_p,
                "struct_hits_p": struct_hits_p,
                "struct_hits_m": struct_hits_m,
                "fam_stds": np.concatenate(fam_stds_parts, axis=0) if fam_stds_parts else None,
                "fam_mats": [np.concatenate(parts, axis=0) for parts in fam_mats_parts] if f_tids else None,
            }
            self._mlp_slens[l] = cached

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
        """Cache normalized upstream pool `(pool, Sd_t, Sm_t, bw_sqrt)` keyed by `(l, site, len(stream_info), dev)`."""
        calc_dev = device if (device is not None and device.type in ("cuda", "mps")) else torch.device("cpu")
        key = (int(l), str(site), len(stream_info), str(calc_dev), int(max_pool))
        cached = self._upstream_pool_cache.get(key)
        if cached is not None and cached["x_tr_shape"] == tuple(x_tr_shape):
            return cached
        # Evict stale entries for this `(l, site)` so device tensors do not accumulate
        for k_old in [k for k in self._upstream_pool_cache if k[0] == int(l) and k[1] == str(site)]:
            self._upstream_pool_cache.pop(k_old, None)
        built = _build_upstream_pool(
            stream_info, l, site, x_tr_shape,
            max_pool=max_pool, bank_route_w_fn=bank_route_w_fn, calc_dev=calc_dev,
        )
        self._upstream_pool_cache[key] = built
        return built

    def evict_layer(self, l: int) -> None:
        """Free per-layer caches once layer `l` is completely finished."""
        self._recruit_caches.pop(l, None)
        self._bgdn_unroll.pop(l, None)
        self._mlp_slens.pop(l, None)
        for k in [k for k in self._qhi_cache if k[0] == l]:
            self._qhi_cache.pop(k, None)
        for k in [k for k in self._top_toks_cache if k[0] == l]:
            self._top_toks_cache.pop(k, None)
        for k in [k for k in self._upstream_pool_cache if k[0] == l]:
            self._upstream_pool_cache.pop(k, None)
        if self._evict_cpu_fn is not None:
            self._evict_cpu_fn(l)


# --- Statistical & Simulation Helpers (v4 ASTs!) -------------------------------------------------

def _batch_pos_r2(y_c: np.ndarray, y_ss: float, F_mat: np.ndarray) -> np.ndarray:
    """Exact positive-slope OLS `R^2` for each candidate row of `F_mat` `[C, N]` vs centered `y_c` `[N]`."""
    if y_ss < 1e-12 or F_mat.shape[0] == 0:
        return np.zeros(F_mat.shape[0], dtype=np.float64)
    Fc = F_mat - F_mat.mean(axis=1, keepdims=True)
    f_ss = np.einsum("cn,cn->c", Fc, Fc)
    dots = Fc @ y_c
    valid = (f_ss > 1e-12) & (dots > 0.0)
    out = np.zeros(F_mat.shape[0], dtype=np.float64)
    out[valid] = (dots[valid] * dots[valid]) / (f_ss[valid] * y_ss)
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
    if tag == "cont":
        return 0
    if tag in ("and", "or", "and_not", "if0"):
        return _desc_dof(desc[1]) + _desc_dof(desc[2])
    return 1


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
) -> tuple[tuple[Any, ...], np.ndarray, np.ndarray, float, float, str] | None:
    """Check if `(if pred cont_stream 0.0)` beats `pred` by `ΔR²_tr >= 0.06` & improves held-out `r2_va`."""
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

    best_tr: tuple[float, str, tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
    for sn, sinfo in cont_streams:
        v_tr = sinfo["act_tr"]
        if v_tr.shape != f_pred_tr.shape:
            continue
        desc_g = ("if0", pred_desc, ("cont", sn, 1))
        if strict_dof and _desc_dof(desc_g) >= b_dof:
            continue
        fg_tr = np.where(m_tr, v_tr, 0.0)
        r2_g_tr = _unsigned_r2_1d(fg_tr, y_c, y_ss)
        if r2_g_tr >= r2_pred_tr + min_delta_r2_tr:
            if best_tr is None or r2_g_tr > best_tr[0]:
                best_tr = (r2_g_tr, sn, desc_g, fg_tr, sinfo)

    if best_tr is None:
        return None
    r2_g_tr, best_sn, desc_g, fg_tr, best_si = best_tr
    fg_va = np.where(f_pred_va > 0.5, best_si["act_va"], 0.0)
    r2_g_va = _heldout_r2_1d(fg_tr, a_tr, fg_va, a_va)
    if r2_g_va > r2_pred_va:
        return (desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, best_sn)
    return None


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
) -> list[tuple[str, dict[str, Any]]]:
    """Rank strictly upstream streams by Block-AttnRes-weighted bridge cosine + batched activation corr (top-K)."""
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
def _per_unit_upstream_candidates(
    stream_info: dict[str, dict[str, Any]],
    l: int,
    site: str,
    x_tr_shape: tuple[int, int],
    w_read_mat: np.ndarray | None,
    a_tr_mat: np.ndarray | None,
    *,
    top_k_per_unit: int = 6,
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
) -> tuple[Any, np.ndarray, np.ndarray, float, float, int] | None:
    """Test 2- or 3-tier `(case stream ((vec hi) 2) ((vec lo) 1) (else 0))` for heterogeneous amplitudes.

    Emits iff held-out `r2_va` gains `>= +min_gain_va` over binary `(in? ...)` AND `expr_dof < b_dof`.
    Returns `(case_expr, tier_tr, tier_va, r2_tr, r2_va, n_tiers)` or `None`.
    """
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

    if best_tiers is None or best_f_tr is None:
        return None

    n_tiers = len(best_tiers)
    f_va = np.zeros(x_va_lag.shape, dtype=np.float64)
    for ti_idx, tier_toks in enumerate(best_tiers):
        val_i = float(n_tiers - ti_idx)
        m_v = _fast_isin(x_va_lag, tier_toks, isin_lut)
        f_va = np.where(m_v, val_i, f_va)

    r2_va_tier = _heldout_r2_1d(best_f_tr, a_tr, f_va, a_va)
    if r2_va_tier < r2_va_base + min_gain_va:
        return None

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
    return (case_ex, best_f_tr, f_va, best_tr_r2, r2_va_tier, n_tiers)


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


def _sim_select_soft_eq(feat_q: np.ndarray, feat_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> np.ndarray:
    """Exact simulation of v4 `(attend~ (j) (if (= (at j fk) fq) 1.0 0.0) (real (at j v)))`."""
    T_s = feat_q.shape[1]
    sc = (np.abs(feat_q[:, :, None] - feat_k[:, None, :]) < 1e-6).astype(np.float64)
    if causal:
        cm = np.triu(np.ones((T_s, T_s), dtype=bool), 1)[None]
        sc = np.where(cm, -1e9, sc)
    sc_max = sc.max(axis=-1, keepdims=True)
    ex = np.exp(sc - sc_max)
    if causal:
        ex = np.where(cm, 0.0, ex)
    w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
    return np.einsum("bts,bs->bt", w, val_v)


# --- Specialized v4 Dual-Lens Lifters ------------------------------------------------------------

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
    x_tr_lags: dict[int, np.ndarray] = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags: dict[int, np.ndarray] = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    pos_map_0 = pos_maps_lags[0]
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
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
            for s0 in range(0, n_m, 512):
                e0 = min(n_m, s0 + 512)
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
            top_k_per_unit=6, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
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

            do_emp = (stream_stats is None) or (n_m <= 128) or (idx_m < 96) or (float(kurt_l[m]) >= 8.0)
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
                        target_list.append((desc_f, m_tr.astype(np.float64), sub, []))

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

                if do_emp:
                    for lk in range(min(2, n_lags)):
                        emp_k = (
                            lift_ctx.top_firing_tokens(l, "mlp", m, sgn, lk, a_tr_p, x_tr_lags[lk], max_tokens=max_set)
                            if lift_ctx is not None
                            else _top_firing_tokens(a_tr_p, x_tr_lags[lk], max_tokens=max_set, pos_map=pos_maps_lags[lk])
                        )
                        _add_tok_factor(g_factors, seen_g, emp_k, lk)
                        _add_tok_factor(u_factors, seen_u, emp_k, lk)

                # Per-unit top-6 personally aligned cross-layer upstream streams for W_g, W_u, & continuous W_u
                for sn, sinfo, sc_g in g_up_per_unit[idx_m]:
                    if sc_g >= 0.12:
                        desc_s = ("seed", 0, sn, sinfo["kind"] == "bool")
                        if desc_s not in seen_g and sinfo["bool_tr"].any():
                            seen_g.add(desc_s)
                            g_factors.append((desc_s, sinfo["bool_tr"].astype(np.float64), [], [sn]))
                wu_row_m = W_u[idx_m].astype(np.float64)
                for sn, sinfo, sc_u in u_up_per_unit[idx_m]:
                    if sc_u >= 0.12:
                        if sinfo["kind"] == "bool":
                            desc_s = ("seed", 0, sn, True)
                            if desc_s not in seen_u and sinfo["bool_tr"].any():
                                seen_u.add(desc_s)
                                u_factors.append((desc_s, sinfo["bool_tr"].astype(np.float64), [], [sn]))
                        else:
                            wd_s = sinfo.get("write_dir")
                            if wd_s is not None:
                                s_dot = float(np.dot(wu_row_m, np.asarray(wd_s, dtype=np.float64))) * float(sgn)
                            else:
                                s_dot = float(np.dot(y_c, sinfo["act_tr"].reshape(-1).astype(np.float64)))
                            v_sgn = 1 if s_dot >= 0.0 else -1
                            desc_v = ("cont", sn, v_sgn)
                            u_cont_factors.append((desc_v, sinfo["act_tr"] * float(v_sgn), [sn]))
                            desc_sb = ("seed", 0, sn, False)
                            if desc_sb not in seen_u and sinfo["bool_tr"].any():
                                seen_u.add(desc_sb)
                                u_factors.append((desc_sb, sinfo["bool_tr"].astype(np.float64), [], [sn]))

                # Mined n-gram & skip-bigram triggers from `stream_stats.ngram_triggers`
                ng_cands_m = _stream_ngram_cands(stream_stats, l, "mlp", m, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)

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
                        F_s = np.stack([f[1].reshape(-1) for f in all_singles], axis=0)
                        r2_s = _batch_pos_r2(y_c, y_ss, F_s)
                        for fi_k, f_item in enumerate(all_singles):
                            single_r2_map[f_item[0]] = float(r2_s[fi_k])

                    g_top = sorted(g_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:4]
                    u_top = sorted(u_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:4]

                    cands: list[tuple[tuple[Any, ...], np.ndarray, str, list[int], list[str], float]] = []

                    # Direct mined n-gram/skip-bigram descriptors + greedy union of up to 4 co-firing n-grams
                    for desc_ng, m_ng, tids_ng in ng_cands_m:
                        cands.append((desc_ng, m_ng.astype(np.float64), "swiglu-conj", tids_ng[:3], [], 0.20))
                    for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_m, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                        cands.append((u_desc, u_mask.astype(np.float64), "swiglu-conj", u_tids[:3], [], max(0.20, u_req)))

                    seen_pairs: set[frozenset[tuple[Any, ...]]] = set()
                    for gf in g_top:
                        gk = gf[0]
                        r2_g = single_r2_map.get(gk, 0.0)
                        gm_tr = gf[1] > 0.5
                        for uf in u_top:
                            uk = uf[0]
                            if gk == uk:
                                continue
                            pk_f = frozenset((gk, uk))
                            if pk_f in seen_pairs:
                                continue
                            seen_pairs.add(pk_f)
                            um_tr = uf[1] > 0.5
                            if np.array_equal(gm_tr, um_tr):
                                continue
                            mc_tr = gm_tr & um_tr
                            if int(mc_tr.sum()) < 2:
                                continue
                            r2_u = single_r2_map.get(uk, 0.0)
                            req = max(0.25, max(r2_g, r2_u) + 0.08)
                            desc_c = ("and", gk, uk)
                            cands.append((desc_c, mc_tr.astype(np.float64), "swiglu-conj", gf[2][:2] + uf[2][:2], gf[3] + uf[3], req))

                    if u_neg_tok_lists:
                        seen_neg_descs: set[tuple[Any, ...]] = set()
                        for gf in g_top[:3]:
                            r2_g = single_r2_map.get(gf[0], 0.0)
                            gm_tr = gf[1] > 0.5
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
                                        cands.append((desc_i, mc_tr.astype(np.float64), "swiglu-conj", gf[2][:2] + kept_neg[:1], gf[3], req_neg))

                    for gf in g_top[:3]:
                        r2_g = single_r2_map.get(gf[0], 0.0)
                        gm_tr = gf[1] > 0.5
                        for v_desc, v_tr, v_deps in u_cont_factors[:4]:
                            r2_v = float(_batch_pos_r2(y_c, y_ss, v_tr.reshape(1, -1))[0])
                            fg_tr = np.where(gm_tr, v_tr, 0.0)
                            req = max(0.25, r2_g + 0.06, r2_v + 0.05)
                            desc_g = ("if0", gf[0], v_desc)
                            cands.append((desc_g, fg_tr, "swiglu-gated", gf[2][:2], gf[3] + v_deps, req))

                    sf_floor = 0.45 if (V is not None and V <= 32) else (0.18 if (V is not None and V > 256) else 0.22)
                    if include_single_factor:
                        for sf in all_singles[:8]:
                            r2_sf = single_r2_map.get(sf[0], 0.0)
                            if r2_sf >= sf_floor:
                                cands.append((sf[0], sf[1], "mlp-feature", sf[2][:3], sf[3], sf_floor))

                    if cands:
                        min_r2_tr_floor = sf_floor
                        F_c = np.stack([c_item[1].reshape(-1) for c_item in cands], axis=0)
                        r2_c = _batch_pos_r2(y_c, y_ss, F_c)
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
                            desc_b, f_tr_b, ckind_b, slug_tids, dep_streams, _ = cands[best_i]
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
                            if rm_tr.any() and not rm_tr.all():
                                r2_rr = float(_batch_pos_r2(y_c, y_ss, rm_tr.astype(np.float64).reshape(1, -1))[0])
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
                                        cm_tr = rm_tr & (c_f_tr > 0.5)
                                        if int(cm_tr.sum()) < 2 or np.array_equal(cm_tr, rm_tr):
                                            continue
                                        r2_comb = float(_batch_pos_r2(y_c, y_ss, cm_tr.astype(np.float64).reshape(1, -1))[0])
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

            # Bipolar unification for MLPs with BOTH `+` and `-` poles cleanly explained (`r2_va >= 0.15` each)
            emitted_bp = False
            if 1 in pole_wins_m and -1 in pole_wins_m:
                pw_p, pw_n = pole_wins_m[1], pole_wins_m[-1]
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
                        raw_bipolar_mlp.append({
                            "l": l, "m": m, "sc": float(mlp_sc_l[m]),
                            "base_uid": f"L{l} MLP {m}",
                            "desc_p": pw_p["desc"], "desc_n": pw_n["desc"],
                            "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                            "slug_tids": pw_p["slug_tids"][:2] + pw_n["slug_tids"][:2],
                            "enum_tr": enum_tr, "enum_va": enum_va,
                            "r2_tr": r2_bi_tr, "r2_va": r2_bi_va,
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

        # Emit unified bipolar MLP `(cond ...)` circuits first
        for bp in sorted(raw_bipolar_mlp, key=lambda z: -z["r2_va"]):
            if bp["base_uid"] in layer_taken:
                continue
            ex_bp: Any = [
                "cond",
                [_materialize_desc(bp["desc_p"], _in_set, _tlit), 1],
                [_materialize_desc(bp["desc_n"], _in_set, _tlit), 2],
                ["else", 0],
            ]
            b_dof = _mlp_unit_dof(ly, bp["m"])
            e_dof = shrdlu.expr_dof(ex_bp)
            if cfg.strict_dof and e_dof >= b_dof:
                continue
            mask_tr = bp["enum_tr"] > 0
            mask_va = bp["enum_va"] > 0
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
            gl = f"bipolar MLP ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={bp['r2_va']:.2f})"
            wv = ly.mlp[bp["m"], 2].astype(np.float64)
            w_n = float(np.linalg.norm(wv))
            entry = _CircuitEntry(
                name=cname, kind="mlp-bipolar", expr=ex_bp,
                units=[bp["base_uid"]], layers=[l],
                relp_score=float(bp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(bp["r2_va"], 4), "n_units": 1, "bipolar": True},
                is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                notes=f"[S->S] bipolar MLP: {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_bp, "mlp-bipolar", gl))
            stream_info[cname] = {
                "kind": "int", "domain": 3,
                "act_tr": bp["enum_tr"].astype(np.float64), "act_va": bp["enum_va"].astype(np.float64),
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
                r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
                if r2_va < min_r2_va_floor:
                    continue

                tiered_ex: Any | None = None
                tiered_dom: int | None = None
                if cl["kind"] == "swiglu-gated" and cl["desc"][0] == "if0":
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
                            float(cl["r2_tr"]), r2_va, cl_cont_mlp,
                            b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06,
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
                    pref = "tier" if tiered_dom is not None else ("conj" if cl["kind"] == "swiglu-conj" else ("gated" if is_gated else "feat"))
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

    return added


def _lift_rlens_draft_refinement(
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
    stream_info: dict[str, dict[str, Any]],
    refine_rules: list[tuple[Any, str]],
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
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """Full late-layer batched R-lens draft refinement across unclaimed live MLP & OV units (v4)."""
    L, d, C = lst.n_layers, lst.d, lst.out
    if L < 2 or layer_draft_top1 is None:
        return []
    l_lo, l_hi = layer_range
    l_start = max(l_lo, max(1, L // 2))
    if l_start >= l_hi:
        return []

    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(16, max(8, cfg.max_set_tokens))
    r2_tr_floor = 0.45 if C <= 32 else 0.25
    r2_va_floor = 0.20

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
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    pos_map_0 = (
        lift_ctx.lag_pos_map(0)
        if (lift_ctx is not None and lift_ctx.lag_pos_map(0) is not None)
        else _build_token_index(x_tr)
    )
    added: list[_CircuitEntry] = []

    for l in range(l_start, l_hi):
        ly = lst.layers[l]
        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        for site in ("mlp", "attn"):
            act_key = "mlp" if site == "mlp" else "ov"
            if f"L{l} {site}" not in base_run.resid or act_key not in base_run.layers[l]:
                continue
            if site == "mlp" and ly.mlp.shape[0] <= 0:
                continue

            act_all_l = _act_cpu(l, act_key)
            Tq = int(act_all_l.shape[1])
            last_only_l = (Tq == 1 and T > 1)
            if Tq != T and not last_only_l:
                continue

            d_all = layer_draft_top1(l, site)
            draft_tr_l = d_all[:vs, -1:] if last_only_l else d_all[:vs]
            draft_va_l = d_all[vs:, -1:] if last_only_l else d_all[vs:]
            x_tr_s = x_tr[:, -1:] if last_only_l else x_tr
            x_va_s = x_va[:, -1:] if last_only_l else x_va
            pmap_0_s = _build_token_index(x_tr_s) if last_only_l else pos_map_0
            draft_pos_map = _build_token_index(draft_tr_l)
            N_tr = int(draft_tr_l.size)

            unit_meta: list[tuple[float, str, int, int, int]] = []
            if site == "mlp":
                mlp_sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or f"L{l} MLP {m}" in layer_taken or not ly.mlp[m, 2].any():
                        continue
                    unit_meta.append((float(mlp_sc_l[m]), f"L{l} MLP {m}", m, 0, m))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_mlp_units, 128)]
            else:
                H_l, D_l = ly.heads, ly.head_dim
                ov_sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or f"L{l} OV {h}.{c}" in layer_taken or not ly.ov[h, c, 2].any():
                            continue
                        unit_meta.append((float(ov_sc_l[h, c]), f"L{l} OV {h}.{c}", h * D_l + c, h, c))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_ov_units, 128)]

            if not unit_meta:
                continue

            n_u = len(unit_meta)
            mlp_sl_reuse: dict[str, Any] | None = None
            if site == "mlp":
                m_ids = [z[4] for z in unit_meta]
                W_g = ly.mlp[m_ids, 0].astype(np.float32)
                W_u = ly.mlp[m_ids, 1].astype(np.float32)
                W_rd_pos = W_g + W_u
                W_rd_neg = W_g - W_u
                if lift_ctx is not None:
                    mlp_sl_reuse = lift_ctx.mlp_slens_peaks(l, m_ids, max_tokens=max_set, need_spectral=(V >= 64))
            else:
                W_v_list, W_g_list = [], []
                for _, _, _, h_i, c_i in unit_meta:
                    v_sc = 1.0
                    if ly.v_conv is not None:
                        vs_c = float(ly.v_conv[h_i, c_i].sum())
                        if abs(vs_c) > 1e-4:
                            v_sc = vs_c
                    W_v_list.append(ly.ov[h_i, c_i, 1] * v_sc)
                    W_g_list.append(ly.ov[h_i, c_i, 0])
                W_v_arr = np.stack(W_v_list, axis=0).astype(np.float32)
                W_g_arr = np.stack(W_g_list, axis=0).astype(np.float32)
                W_rd_pos = W_v_arr + W_g_arr
                W_rd_neg = -W_v_arr + W_g_arr

            rr_sharp_pos: list[list[int]] = []
            rr_sharp_neg: list[list[int]] = []
            rr_peaks_pos: list[list[int]] = []
            rr_peaks_neg: list[list[int]] = []
            rr_z_pos: list[float] = []
            rr_z_neg: list[float] = []
            sr_z_pos: list[float] = list(mlp_sl_reuse["gp_z"]) if mlp_sl_reuse is not None else []
            sr_z_neg: list[float] = list(mlp_sl_reuse["gm_z"]) if mlp_sl_reuse is not None else []
            sr_peaks_pos: list[list[int]] = [pk[0] for pk in mlp_sl_reuse["gp_peaks"]] if mlp_sl_reuse is not None else []
            sr_peaks_neg: list[list[int]] = [pk[0] for pk in mlp_sl_reuse["gm_peaks"]] if mlp_sl_reuse is not None else []

            def _max_z(mat_t: torch.Tensor) -> list[float]:
                mf = mat_t.float()
                mu = mf.mean(dim=-1)
                sd = mf.std(dim=-1, correction=0).clamp_min(1e-8)
                return ((mf.amax(dim=-1) - mu) / sd).cpu().tolist()

            for s0 in range(0, n_u, 256):
                e0 = min(n_u, s0 + 256)
                rr_p = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_pos[s0:e0], W_U_dt)
                sh_p = _select_sharp_targets_batch(rr_p, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_p = _extract_slens_peaks_batch(rr_p, max_tokens=max_set)
                rr_z_pos.extend(_max_z(rr_p))
                for (rp_pos, _), (pk_pos, _) in zip(sh_p, pk_p):
                    rr_sharp_pos.append(list(rp_pos[1]) if rp_pos[0] == "boost" else [])
                    rr_peaks_pos.append(pk_pos)
                del rr_p

                rr_n = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_neg[s0:e0], W_U_dt)
                sh_n = _select_sharp_targets_batch(rr_n, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_n = _extract_slens_peaks_batch(rr_n, max_tokens=max_set)
                rr_z_neg.extend(_max_z(rr_n))
                for (rn_pos, _), (pk_pos, _) in zip(sh_n, pk_n):
                    rr_sharp_neg.append(list(rn_pos[1]) if rn_pos[0] == "boost" else [])
                    rr_peaks_neg.append(pk_pos)
                del rr_n

                if mlp_sl_reuse is None:
                    sr_p = _sr_batch(l, site, W_rd_pos[s0:e0])
                    sr_z_pos.extend(_max_z(sr_p))
                    sr_peaks_pos.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_p, max_tokens=max_set)])
                    del sr_p

                    sr_n = _sr_batch(l, site, W_rd_neg[s0:e0])
                    sr_z_neg.extend(_max_z(sr_n))
                    sr_peaks_neg.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_n, max_tokens=max_set)])
                    del sr_n

            act_tr_l = act_all_l[:vs]
            act_va_l = act_all_l[vs:]
            sel_flat_u = [z[2] for z in unit_meta]
            up_bool_streams = _rank_upstream_streams(
                stream_info, l, site, x_tr.shape,
                w_read_mat=W_rd_pos,
                a_tr_mat=(act_tr_l[:, :, sel_flat_u].reshape(-1, n_u) if not last_only_l else None),
                max_k=12, bank_route_w_fn=bank_route_w_fn,
            )
            raw_cands: list[dict[str, Any]] = []

            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i) in enumerate(unit_meta):
                a_tr_raw = act_tr_l[:, :, flat_u].astype(np.float64)
                a_va_raw = act_va_l[:, :, flat_u].astype(np.float64)
                if float(a_tr_raw.std()) < 1e-5:
                    continue
                p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
                pole_signs = [1] if p_max >= n_max else [-1]
                if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                    pole_signs.append(-pole_signs[0])

                for sgn in pole_signs:
                    a_tr_p = a_tr_raw * sgn
                    a_va_p = a_va_raw * sgn
                    y_flat = a_tr_p.reshape(-1)
                    y_c = y_flat - y_flat.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue

                    cand_tok_lists: list[list[int]] = []
                    if sgn > 0:
                        if rr_sharp_pos[idx_u]:
                            cand_tok_lists.append(rr_sharp_pos[idx_u])
                        if rr_peaks_pos[idx_u]:
                            cand_tok_lists.append(rr_peaks_pos[idx_u])
                        rz_u, sz_u = rr_z_pos[idx_u], sr_z_pos[idx_u]
                        sr_pk_u = sr_peaks_pos[idx_u]
                    else:
                        if rr_sharp_neg[idx_u]:
                            cand_tok_lists.append(rr_sharp_neg[idx_u])
                        if rr_peaks_neg[idx_u]:
                            cand_tok_lists.append(rr_peaks_neg[idx_u])
                        rz_u, sz_u = rr_z_neg[idx_u], sr_z_neg[idx_u]
                        sr_pk_u = sr_peaks_neg[idx_u]

                    if not cand_tok_lists:
                        continue

                    best_s_draft: list[int] = []
                    best_r2_tr = 0.0
                    best_m_tr: np.ndarray | None = None
                    seen_sd: set[tuple[int, ...]] = set()
                    for raw_tl in cand_tok_lists:
                        pruned = _greedy_prune_tokens(
                            raw_tl, draft_pos_map, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.015, allow_weak_seed=False,
                        )
                        if not pruned:
                            continue
                        tk = tuple(pruned)
                        if tk in seen_sd:
                            continue
                        seen_sd.add(tk)
                        m_tr = _fast_isin(draft_tr_l, pruned, isin_lut)
                        n_m = int(m_tr.sum())
                        if n_m <= 0 or n_m >= N_tr:
                            continue
                        r2_t = _bin_pos_r2(n_m, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_t > best_r2_tr:
                            best_r2_tr = r2_t
                            best_s_draft = pruned
                            best_m_tr = m_tr

                    if not best_s_draft or best_m_tr is None or best_r2_tr < r2_tr_floor:
                        continue

                    if sz_u > 1.5 * max(rz_u, 1e-4) and sr_pk_u:
                        s_tok_p = _greedy_prune_tokens(
                            sr_pk_u, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.015, allow_weak_seed=False,
                        )
                        if s_tok_p:
                            m_tok_tr = _fast_isin(x_tr_s, s_tok_p, isin_lut)
                            r2_tok_tr = _bin_pos_r2(int(m_tok_tr.sum()), float(y_c[m_tok_tr.reshape(-1)].sum()), N_tr, y_ss)
                            if r2_tok_tr > best_r2_tr + 0.05:
                                continue

                    m_va = _fast_isin(draft_va_l, best_s_draft, isin_lut)
                    if not (m_va.any() and (~m_va).any()):
                        continue
                    f_tr = best_m_tr.astype(np.float64)
                    f_va = m_va.astype(np.float64)
                    r2_va = _heldout_r2_1d(f_tr, a_tr_p, f_va, a_va_p)
                    if r2_va < r2_va_floor:
                        continue

                    pred_in_desc: tuple[Any, ...] | None = None
                    pred_in_deps: list[str] = []
                    pred_in_gl = ""
                    best_conj_tr = best_r2_tr
                    best_conj_spec: tuple[tuple[Any, ...], np.ndarray, np.ndarray, list[str], str] | None = None

                    in_tok_cands: list[list[int]] = []
                    if sr_pk_u:
                        in_tok_cands.append(sr_pk_u)
                    st_l0 = _stream_lag_toks(stream_stats, l, act_key, flat_u, sgn, 0, max_set)
                    if st_l0:
                        in_tok_cands.append(st_l0)
                    for raw_in in in_tok_cands:
                        pr_in = _greedy_prune_tokens(
                            raw_in, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                        )
                        if not pr_in:
                            continue
                        mi_tr = _fast_isin(x_tr_s, pr_in, isin_lut)
                        mc_tr = best_m_tr & mi_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            mi_va = _fast_isin(x_va_s, pr_in, isin_lut)
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("tok", 0, tuple(pr_in)),
                                mc_tr,
                                m_va & mi_va,
                                [],
                                _gloss_tokens(pr_in[:3], decode_token),
                            )

                    for sn, si in up_bool_streams:
                        sb_tr = si["bool_tr"][:, -1:] if last_only_l else si["bool_tr"]
                        mc_tr = best_m_tr & sb_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            sb_va = si["bool_va"][:, -1:] if last_only_l else si["bool_va"]
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("seed", 0, sn, si["kind"] == "bool"),
                                mc_tr,
                                m_va & sb_va,
                                [sn],
                                sn,
                            )

                    if best_conj_spec is not None:
                        p_desc_c, mc_tr, mc_va, deps_c, gl_c = best_conj_spec
                        if mc_va.any() and (~mc_va).any():
                            r2_va_c = _heldout_r2_1d(mc_tr.astype(np.float64), a_tr_p, mc_va.astype(np.float64), a_va_p)
                            if r2_va_c >= max(r2_va_floor, r2_va):
                                best_r2_tr = best_conj_tr
                                r2_va = r2_va_c
                                best_m_tr = mc_tr
                                m_va = mc_va
                                f_tr = mc_tr.astype(np.float64)
                                f_va = mc_va.astype(np.float64)
                                pred_in_desc = p_desc_c
                                pred_in_deps = deps_c
                                pred_in_gl = gl_c

                    raw_cands.append({
                        "r2_tr": best_r2_tr, "r2_va": r2_va, "l": l, "site": site, "sc": sc_u,
                        "seed_uid": f"{base_uid}{'+' if sgn > 0 else '-'}",
                        "draft_toks": best_s_draft,
                        "pred_in_desc": pred_in_desc, "pred_in_deps": pred_in_deps, "pred_in_gl": pred_in_gl,
                        "f_tr": f_tr, "f_va": f_va, "a_tr": a_tr_p, "a_va": a_va_p, "last_only": last_only_l,
                    })

            if not raw_cands:
                continue

            raw_cands.sort(key=lambda z: -z["r2_tr"])
            by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rc in raw_cands:
                key_r = (tuple(rc["draft_toks"]), rc["pred_in_desc"])
                if key_r not in by_key:
                    rc["seed_uids"] = [rc["seed_uid"]]
                    by_key[key_r] = rc
                elif rc["seed_uid"] not in by_key[key_r]["seed_uids"]:
                    by_key[key_r]["seed_uids"].append(rc["seed_uid"])

            # Recruit & collect winning `w_r_sum` vectors, then batch ONE `W_U_dt` matmul per `(l, site)`!
            pending_rr: list[dict[str, Any]] = []
            seen_rr_units: set[str] = set(layer_taken)
            for cl in sorted(by_key.values(), key=lambda z: -z["r2_tr"])[:256]:
                seed_avail = [u_s for u_s in cl["seed_uids"] if u_s.rstrip("+-") not in seen_rr_units]
                if not seed_avail:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    cl["f_tr"][..., None], cl["f_va"][..., None], vs,
                    seed_avail, seen_rr_units,
                    min_r2_tr=0.25, min_r2_va=0.20, max_units=96, device=dev,
                    layer_cache=rcache,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in seen_rr_units]
                if not kept_units:
                    continue

                mask_tr = cl["f_tr"] > 0.5
                mask_va = cl["f_va"] > 0.5
                if not (mask_va.any() and (~mask_va).any()):
                    continue

                w_r_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_r_sum += a_sc_tr * _rw_d(info_w[0], info_w[1], info_w[2])
                for u_s in kept_units:
                    seen_rr_units.add(u_s.rstrip("+-"))
                pending_rr.append({
                    "cl": cl, "kept_units": kept_units, "mask_tr": mask_tr, "mask_va": mask_va, "w_r_sum": w_r_sum,
                })

            if pending_rr:
                rr_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_rr], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for p_it, (pol, tgt_r, ef_r, mean_r) in zip(pending_rr, rr_sharps):
                    if pol not in ("boost", "suppress") or not tgt_r:
                        continue
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) <= 0.05:
                        continue
                    cl = p_it["cl"]
                    kept_units = [u_s for u_s in p_it["kept_units"] if u_s.rstrip("+-") not in layer_taken]
                    if not kept_units:
                        continue
                    mask_tr = p_it["mask_tr"]
                    mask_va = p_it["mask_va"]

                    # v4: `top` is bound to `(argmax draft)` — NEVER bare `out`!
                    cond_draft = _in_set("top", cl["draft_toks"])
                    pred_in_ex_rl: Any | None = (
                        _materialize_desc(cl["pred_in_desc"], _in_set, _tlit)
                        if cl["pred_in_desc"] is not None
                        else None
                    )
                    if pred_in_ex_rl is not None:
                        cond_r: Any = ["and", cond_draft, pred_in_ex_rl]
                    else:
                        cond_r = cond_draft
                    rule = _score_vote_expr(
                        cond_r, tgt_r, float(w_eff), polarity=pol,
                        use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                    )

                    b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                    e_dof = shrdlu.expr_dof(rule)
                    if cfg.strict_dof and e_dof >= b_dof:
                        continue

                    kl_on_r: float | None = None
                    kl_off_r: float | None = None
                    if run_causal and n_causal_checks < max_causal_per_layer:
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
                            ab_grp[bu] = torch.full((1, int(tr_u.shape[1])), off_v, device=dev, dtype=dt)
                        assert val_kl_on_off is not None
                        mask_kl = mask_va if not cl["last_only"] else mask_va[:, 0]
                        kl_on_r, kl_off_r = val_kl_on_off(mask_kl, ablate=ab_grp)
                        n_causal_checks += 1
                        if cfg.verify_subcircuit:
                            if kl_on_r < max(1e-4, 2.0 * kl_off_r):
                                continue
                        elif kl_on_r <= max(1e-5, 1.3 * kl_off_r):
                            continue

                    for dep in cl["pred_in_deps"]:
                        _mat(dep)

                    cname = _slug_name("refine", [cl["draft_toks"][0], tgt_r[0]], decode_token, used_names)
                    gl = f"draft({_gloss_tokens(cl['draft_toks'][:4], decode_token)})"
                    if cl["pred_in_gl"]:
                        gl += f" & {cl['pred_in_gl']}"
                    gl += f" => {pol} {_gloss_tokens(tgt_r[:4], decode_token)}"

                    meta_rr: dict[str, Any] = {
                        "basis": "R->R", "draft_trig": list(cl["draft_toks"]), "targets": list(tgt_r),
                        "pol": pol, "r2_tr": round(float(cl["r2_tr"]), 4), "r2_va": round(float(cl["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                    }
                    if cl["pred_in_gl"]:
                        meta_rr["pred_in"] = cl["pred_in_gl"]
                    if pred_in_ex_rl is not None:
                        meta_rr["pred_in_expr"] = copy.deepcopy(pred_in_ex_rl)

                    entry = _CircuitEntry(
                        name=cname, kind="r-refine", expr=rule,
                        units=kept_units, layers=[l],
                        relp_score=float(cl["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                        ablate_kl=None if kl_on_r is None else round(kl_on_r, 5),
                        control_kl=None if kl_off_r is None else round(kl_off_r, 5),
                        metrics=meta_rr,
                        is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                        recruited=True,
                        score_expr=rule,
                        notes=f"[R->R] batched late-{site} draft refinement ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    refine_rules.append((rule, gl))
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        layer_taken.add(bu)
                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                        pts = bu.split()
                        if pts[1] == "MLP":
                            claimed_mlp.add((l, int(pts[2])))
                        elif pts[1] == "OV":
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            claimed_ov.add((l, hi, ci))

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

    n_lags = min(4, T)
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    isin_lut = _make_isin_lut(V, x_tr, x_va)
    N_tr = int(x_tr.size)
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
            cand_units.sort(key=lambda z: (-z[0], -z[5]))
            if not scan_all_band_units:
                cap_u = max(cfg.top_k_mlp_units, 128) if site == "mlp" else max(cfg.top_k_ov_units, 128)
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
                top_k_per_unit=6, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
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

                # 4. Per-unit top-6 personally aligned upstream `seed_streams`
                for sn, si, sc_up in up_per_unit[idx_u]:
                    if sc_up >= 0.12:
                        _try_add_pred(("seed", 0, sn, si["kind"] == "bool"), si["bool_tr"], [], [sn])

                # 5. Empirical top firing tokens across lags 0..2 + per-lag greedy multi-token sets
                if stream_stats is None or len(pred_cands) < 16:
                    for psgn in (1, -1):
                        a_p = a_tr * psgn
                        for lag_k in range(min(3, n_lags)):
                            if lift_ctx is not None:
                                emp_k = lift_ctx.top_firing_tokens(l, act_key, flat_u, psgn, lag_k, a_p, x_tr_lags[lag_k], max_tokens=8, q_hi=0.985)
                                if not emp_k:
                                    emp_k = lift_ctx.top_firing_tokens(l, act_key, flat_u, psgn, lag_k, a_p, x_tr_lags[lag_k], max_tokens=8, q_hi=0.96)
                            else:
                                emp_k = _top_firing_tokens(a_p, x_tr_lags[lag_k], max_tokens=8, q_hi=0.985, pos_map=pos_maps_lags[lag_k])
                                if not emp_k:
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
                                    ("and", ("tok", lag_k, (tk_prev,)), ("tok", 0, (tk_cur,))),
                                    mc, [tk_prev, tk_cur], [],
                                )

                if len(pred_cands) < 2:
                    continue

                # Vectorized BLAS OMP over `[K_c, N_tr]` float32 matrix + one-matmul `[K_c, K_c]` overlap table
                K_c = len(pred_cands)
                M_f = np.stack([pc[1].reshape(-1) for pc in pred_cands], axis=0).astype(np.float32)
                m_cnt = np.maximum(M_f.sum(axis=1), np.float32(1.0))
                blocked_by = ((M_f @ M_f.T) / m_cnt[:, None]) >= 0.20

                F_res = M_f
                F_res -= F_res.mean(axis=1, keepdims=True)
                f_ss = (F_res * F_res).sum(axis=1)
                f_ss_floor = np.maximum(np.float32(1e-10), np.float32(1e-6) * f_ss)
                res = y_c.astype(np.float32, copy=True)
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
                if k_br < 2 or r2_cur < 0.24:
                    continue

                any_tr = np.zeros_like(sel_masks[0], dtype=bool)
                for mm in sel_masks:
                    any_tr |= mm
                base_mu = float(a_tr[~any_tr].mean()) if (~any_tr).any() else float(a_tr.mean())
                br_order = sorted(range(k_br), key=lambda bi: abs(float(a_tr[sel_masks[bi]].mean()) - base_mu))
                ord_descs = [pred_cands[sel_indices[bi]][0] for bi in br_order]
                ord_m_tr = [sel_masks[bi] for bi in br_order]
                ord_tids = [t for bi in br_order for t in pred_cands[sel_indices[bi]][2]]
                ord_deps = list(dict.fromkeys(dp for bi in br_order for dp in pred_cands[sel_indices[bi]][3]))

                enum_tr = np.zeros((vs, T), dtype=np.int64)
                enum_va = np.zeros((x_va.shape[0], T), dtype=np.int64)
                ord_m_va = [_eval_desc_split(d_j, x_va_lags, stream_info, "va", isin_lut) > 0.5 for d_j in ord_descs]
                for bi in range(k_br - 1, -1, -1):
                    enum_tr = np.where(ord_m_tr[bi], bi + 1, enum_tr)
                    enum_va = np.where(ord_m_va[bi], bi + 1, enum_va)

                oh_tr = np.stack([(enum_tr == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)
                oh_va = np.stack([(enum_va == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)
                r2_va = _heldout_r2_multi(oh_tr, a_tr, oh_va, a_va)
                if r2_va < 0.18:
                    continue

                raw_poly.append({
                    "r2_tr": r2_cur, "r2_va": r2_va, "k": k_br, "sc": sc_u,
                    "base_uid": base_uid, "site": site, "descs": ord_descs,
                    "tids": ord_tids, "deps": ord_deps,
                    "enum_tr": enum_tr, "enum_va": enum_va, "oh_tr": oh_tr, "oh_va": oh_va,
                    "a_tr": a_tr, "a_va": a_va,
                })

            if not raw_poly:
                continue

            raw_poly.sort(key=lambda z: -z["r2_tr"])
            for rp in raw_poly:
                if rp["base_uid"] in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    rp["oh_tr"], rp["oh_va"], vs,
                    [rp["base_uid"]], layer_taken,
                    min_r2_tr=0.24, min_r2_va=0.18, max_units=96, device=dev,
                    layer_cache=rcache,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                ex_poly: list[Any] = ["cond"]
                for bi, d_j in enumerate(rp["descs"]):
                    ex_poly.append([_materialize_desc(d_j, _in_set, _tlit), bi + 1])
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

                cname = _slug_name("poly", rp["tids"][:3], decode_token, used_names)
                gl = f"poly-{rp['k']}br ({_gloss_tokens(rp['tids'][:4], decode_token)}, r2_tr={rp['r2_tr']:.2f}, r2_va={rp['r2_va']:.2f})"
                entry = _CircuitEntry(
                    name=cname, kind="poly-branch", expr=ex_poly,
                    units=kept_units, layers=[l],
                    relp_score=float(rp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": "S->poly", "n_branches": rp["k"],
                        "r2_tr": round(float(rp["r2_tr"]), 4), "r2_va": round(float(rp["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                        "partial_branch": bool(rp["r2_va"] < 0.60),
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                    recruited=True,
                    notes=f"[S->poly] {rp['k']}-branch polysemantic split ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_poly, "poly-branch", gl))
                stream_info[cname] = {
                    "kind": "int", "domain": rp["k"] + 1,
                    "act_tr": rp["enum_tr"].astype(np.float64), "act_va": rp["enum_va"].astype(np.float64),
                    "bool_tr": mask_tr, "bool_va": mask_va,
                    "gloss": gl, "layer": l, "sublayer": site,
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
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
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    n_lags = min(4, T)
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(n_lags)}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(n_lags)}
    pos_maps_lags = {
        k: (lift_ctx.lag_pos_map(k) if (lift_ctx is not None and lift_ctx.lag_pos_map(k) is not None) else _build_token_index(arr))
        for k, arr in x_tr_lags.items()
    }
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    tril_past = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    N_tr = int(x_tr.size)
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
        A_tr_l = _act_cpu(l, "A")[:vs] if "A" in base_run.layers[l] else None

        live_heads = [
            h for h in range(H)
            if any((l, h, c) not in claimed_ov and ly.ov[h, c, 2].any() for c in range(D))
        ]
        if not live_heads:
            continue

        W_v_bt = ly.ov[live_heads, :, 1].reshape(-1, d).astype(np.float32)
        up_streams = _rank_upstream_streams(
            stream_info, l, "attn", x_tr.shape,
            w_read_mat=W_v_bt,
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

        # Precompute draft top-1 for late-layer R-lens draft copy-suppression `(= top (at j in))`!
        draft_tr_l: np.ndarray | None = None
        draft_va_l: np.ndarray | None = None
        if (
            refine_rules is not None and l >= max(1, lst.n_layers // 2)
            and layer_draft_top1 is not None and f"L{l} attn" in base_run.resid
            and A_tr_l is not None and Tq == T and C >= V
        ):
            d_all = layer_draft_top1(l, "attn")
            draft_tr_l, draft_va_l = d_all[:vs], d_all[vs:]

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
                    top_k_per_unit=6, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
                    lift_ctx=lift_ctx,
                )
                hc_to_v_up = {hc: layer_v_up[i] for i, hc in enumerate(all_unclaimed_hc)}
                hc_to_gv_up = {hc: layer_gv_up[i] for i, hc in enumerate(all_unclaimed_hc)}
            else:
                layer_v_up = _per_unit_upstream_candidates(
                    stream_info, l, "attn", x_tr.shape,
                    W_v_layer, None,
                    top_k_per_unit=6, max_pool=1024, bank_route_w_fn=bank_route_w_fn, device=dev,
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

            # 0a. Prev-token (`s = t - 1`) copy head check (strictly on `[:vs]`)
            if A_tr_l is not None and T >= 3 and Tq == T and can_cur_pos:
                prev_diag = np.diagonal(A_tr_l[:, h], offset=-1, axis1=1, axis2=2)  # [vs, T-1]
                prev_mass = float(prev_diag.mean())
                idx_t2 = np.arange(2, T)
                non_bos_m = np.maximum(1.0 - A_tr_l[:, h, idx_t2, 0], 1e-4)
                prev_mass_nobos = float((A_tr_l[:, h, idx_t2, idx_t2 - 1] / non_bos_m).mean())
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

            # 0b. R-lens draft copy-suppression (`(= top (at j in))`) in late bTGA heads!
            if draft_tr_l is not None and draft_va_l is not None and A_tr_l is not None and refine_rules is not None:
                cs_mask_tr = (draft_tr_l[:, :, None] == x_tr[:, None, :]) & tril_past
                has_cs_tr = cs_mask_tr.any(axis=-1)
                if has_cs_tr.sum() >= 6:
                    cs_mass_tr = float((A_tr_l[:, h] * cs_mask_tr).sum(axis=-1)[has_cs_tr].mean())
                    if cs_mass_tr >= 0.25:
                        b_i, t_i = np.where(has_cs_tr)
                        dtok_tr = draft_tr_l[b_i, t_i]
                        valid_d = (dtok_tr >= 0) & (dtok_tr < C)
                        if valid_d.any():
                            b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dtok_tr[valid_d]
                            Wo_sel = ly.ov[h, unclaimed_chs, 2].astype(np.float64)
                            Wo_eff = (Wo_sel @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_sel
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
                                    cs_mask_va = (draft_va_l[:, :, None] == x_va[:, None, :]) & tril_past
                                    has_cs_va = cs_mask_va.any(axis=-1)
                                    ex_cs_hit: Any = ["attend", ["j"], ["if", ["=", "top", ["at", "j", "in"]], 0, float("-inf")], ["at", "j", "in"], "'none"]
                                    rule_cs = _score_copy_expr(ex_cs_hit, w_cs, polarity="suppress")
                                    b_dof_cs = sum(_ov_unit_dof(ly, h, c) for c in supp_chs)
                                    e_dof_cs = shrdlu.expr_dof(rule_cs)
                                    ok_cs = (not cfg.strict_dof) or (e_dof_cs < b_dof_cs)
                                    kl_on_cs, kl_off_cs = None, None
                                    if ok_cs and run_causal and n_causal_checks < max_causal_per_layer and has_cs_va.any() and (~has_cs_va).any():
                                        ab_cs = {}
                                        for c in supp_chs:
                                            tr_u = ov_tr_l[:, :, h * D + c]
                                            off_v = float(tr_u[~has_cs_tr].mean()) if (~has_cs_tr).any() else float(tr_u.mean())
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

            def _add_k_toks(toks: list[int]) -> None:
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
                k_preds.append((_in_set("in", t_c), m_tr, m_va, t_c, [], _gloss_tokens(t_c[:3], decode_token)))

            if top_ks:
                W_k_top = np.stack([ly.k[h, kj] for kj in top_ks], axis=0).astype(np.float32)
                sr_k = _sr_batch(l, W_k_top)
                k_pks = _extract_slens_peaks_batch(sr_k, max_tokens=max_set)
                del sr_k
                for kp_pos, _ in k_pks:
                    _add_k_toks(kp_pos[:4])
                    if kp_pos:
                        _add_k_toks([kp_pos[0]])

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
                    ex_va = (np.cumsum(pm_va.astype(np.int32), axis=1) > 0).astype(np.float64)
                    denom = np.arange(1, T + 1, dtype=np.float64)[None, :]
                    fr_tr = np.cumsum(pm_tr.astype(np.float64), axis=1) / denom
                    fr_va = np.cumsum(pm_va.astype(np.float64), axis=1) / denom
                else:
                    ex_tr = np.broadcast_to(pm_tr.any(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    ex_va = np.broadcast_to(pm_va.any(axis=1, keepdims=True), pm_va.shape).astype(np.float64)
                    fr_tr = np.broadcast_to(pm_tr.mean(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    fr_va = np.broadcast_to(pm_va.mean(axis=1, keepdims=True), pm_va.shape).astype(np.float64)
                head_cands.append({
                    "sub_kind": "exists", "expr": ["exists?", p_ex],
                    "f_tr": ex_tr, "f_va": ex_va, "base_tr": pm_tr.astype(np.float64), "min_gain": 0.08,
                    "tids": p_tids[:2], "deps": p_deps, "gl": f"exists?({p_gl})", "is_real": False,
                    "target_chs": unclaimed_chs,
                })
                head_cands.append({
                    "sub_kind": "frac", "expr": ["frac", p_ex],
                    "f_tr": fr_tr, "f_va": fr_va, "base_tr": pm_tr.astype(np.float64), "min_gain": 0.08,
                    "tids": p_tids[:2], "deps": p_deps, "gl": f"frac({p_gl})", "is_real": True,
                    "target_chs": unclaimed_chs,
                })

            head_up_per_ch = [hc_to_v_up.get((h, c), []) for c in unclaimed_chs]
            for idx_c, c in enumerate(unclaimed_chs):
                val_cands_c: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str, bool]] = []
                vp_pos, vp_neg = v_pks[idx_c]
                for vt in (vp_pos[:4], vp_neg[:4]):
                    if vt:
                        vm_tr = _fast_isin(x_tr, vt, isin_lut).astype(np.float64)
                        if 2 <= int(vm_tr.sum()) < int(x_tr.size) - 2:
                            vm_va = _fast_isin(x_va, vt, isin_lut).astype(np.float64)
                            val_cands_c.append((
                                ["if", _in_set("in", vt), 1.0, 0.0],
                                vm_tr, vm_va, vt[:2], [], _gloss_tokens(vt[:2], decode_token), True,
                            ))
                seen_val_up: set[str] = set()
                for sn, si, sc_up in head_up_per_ch[idx_c]:
                    if sc_up < 0.12 or sn in seen_val_up:
                        continue
                    seen_val_up.add(sn)
                    sv_tr = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    val_cands_c.append((sn, sv_tr, sv_va, [], [sn], sn, si["kind"] == "real"))

                # v4 `(lookup-last pred_k val_v #t 0.0)` (uses `(cur-pos)` automatically on ape/hybrid!)
                if can_cur_pos:
                    for p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl in k_preds[:4]:
                        for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                            lw_tr, _ = _sim_last_where(pm_tr, vv_tr, causal=lst.causal)
                            lw_va, _ = _sim_last_where(pm_va, vv_va, causal=lst.causal)
                            ex_lw: Any = ["lookup-last", p_ex, v_ex, "#t", 0.0 if v_is_real else 0]
                            head_cands.append({
                                "sub_kind": "lookup-last", "expr": ex_lw,
                                "f_tr": lw_tr, "f_va": lw_va,
                                "base_tr": vv_tr, "base2_tr": pm_tr.astype(np.float64), "min_gain": 0.06,
                                "tids": p_tids[:1] + v_tids[:1], "deps": list(dict.fromkeys(p_deps + v_deps)),
                                "gl": f"lookup-last({p_gl} -> {v_gl})", "is_real": v_is_real,
                                "target_chs": [c],
                            })

                # Category / rep soft induction: v4 `(attend~ (j) (if (= (at j sn_q) sn_q) 1.0 0.0) (real (at j v_ex)))`
                if up_streams and val_cands_c and top_qs and top_ks:
                    q_up = [(sn, si) for sn, si in up_streams if si["kind"] in ("bool", "int")]
                    for sn_q, si_q in q_up[:4]:
                        fq_tr = si_q["act_tr"] if si_q["kind"] == "int" else si_q["bool_tr"].astype(np.float64)
                        fq_va = si_q["act_va"] if si_q["kind"] == "int" else si_q["bool_va"].astype(np.float64)
                        for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                            ind_tr = _sim_select_soft_eq(fq_tr, fq_tr, vv_tr, causal=lst.causal)
                            ind_va = _sim_select_soft_eq(fq_va, fq_va, vv_va, causal=lst.causal)
                            v_at_j = ["at", "j", v_ex] if v_is_real else ["real", ["at", "j", v_ex]]
                            ex_ci: Any = ["attend~", ["j"], ["if", ["=", ["at", "j", sn_q], sn_q], 1.0, 0.0], v_at_j]
                            head_cands.append({
                                "sub_kind": "rep-ind", "expr": ex_ci,
                                "f_tr": ind_tr, "f_va": ind_va, "base_tr": vv_tr, "min_gain": 0.06,
                                "tids": v_tids[:2], "deps": list(dict.fromkeys([sn_q, *v_deps])),
                                "gl": f"rep-ind({sn_q} -> {v_gl})", "is_real": True,
                                "target_chs": [c],
                            })

            # Screen routing candidates + check W_g OV sigmoid gate factoring `(if g_pred routed 0.0)`!
            min_r2_tr_bt = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bt = 0.68 if (V is not None and V <= 32) else 0.25
            ch_to_idx = {c: i for i, c in enumerate(unclaimed_chs)}
            winners_h: list[dict[str, Any]] = []
            for hc in head_cands:
                f_tr_e = hc["f_tr"][:, -1:] if last_only_l else hc["f_tr"]
                f_va_e = hc["f_va"][:, -1:] if last_only_l else hc["f_va"]
                b1_tr_e = hc["base_tr"][:, -1:] if last_only_l else hc["base_tr"]
                b2_tr_e = (hc["base2_tr"][:, -1:] if last_only_l else hc["base2_tr"]) if "base2_tr" in hc else None

                best_ch = -1
                best_r2_tr = 0.0
                best_r2_va = 0.0
                best_ex = hc["expr"]
                best_f_tr = f_tr_e
                best_f_va = f_va_e
                best_gl = hc["gl"]
                best_real = hc["is_real"]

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
                    cand_ex, cand_f_tr, cand_f_va, cand_gl, cand_real = hc["expr"], f_tr_e, f_va_e, hc["gl"], hc["is_real"]

                    # Factor W_g OV sigmoid gate if gating by top S-lens W_g tokens boosts R²_tr by >= 0.06!
                    ci_loc = ch_to_idx.get(c, -1)
                    if ci_loc >= 0 and g_pks[ci_loc][0]:
                        g_toks = g_pks[ci_loc][0][:4]
                        gm_tr = _fast_isin(x_tr[:, -1:] if last_only_l else x_tr, g_toks, isin_lut)
                        if gm_tr.any() and (~gm_tr).any():
                            fg_tr = np.where(gm_tr, f_tr_e, 0.0)
                            r2_gt = _unsigned_r2_1d(fg_tr, y_c, y_ss)
                            if r2_gt >= max(min_r2_tr_bt, r2_t + 0.06):
                                gm_va = _fast_isin(x_va[:, -1:] if last_only_l else x_va, g_toks, isin_lut)
                                fg_va = np.where(gm_va, f_va_e, 0.0)
                                r2_gv = _heldout_r2_1d(fg_tr, a_tr, fg_va, a_va)
                                if r2_gv >= min_r2_va_bt:
                                    r2_t = r2_gt
                                    cand_ex = ["if", _in_set("in", g_toks), hc["expr"], 0.0 if hc["is_real"] else "#f"]
                                    cand_f_tr, cand_f_va = fg_tr, fg_va
                                    cand_gl = f"gated({_gloss_tokens(g_toks[:2], decode_token)}) & {hc['gl']}"

                    if r2_t < min_r2_tr_bt or r2_t <= best_r2_tr:
                        continue
                    r2_b1 = _unsigned_r2_1d(b1_tr_e, y_c, y_ss)
                    r2_b2 = _unsigned_r2_1d(b2_tr_e, y_c, y_ss) if b2_tr_e is not None else 0.0
                    if r2_t < max(r2_b1, r2_b2) + hc["min_gain"]:
                        continue
                    r2_v = _heldout_r2_1d(cand_f_tr, a_tr, cand_f_va, a_va)
                    if r2_v >= min_r2_va_bt:
                        best_ch = c
                        best_r2_tr = r2_t
                        best_r2_va = r2_v
                        best_ex, best_f_tr, best_f_va, best_gl, best_real = cand_ex, cand_f_tr, cand_f_va, cand_gl, cand_real

                if best_ch >= 0:
                    winners_h.append({
                        **hc, "c": best_ch, "r2_tr": best_r2_tr, "r2_va": best_r2_va,
                        "expr": best_ex, "f_tr_e": best_f_tr, "f_va_e": best_f_va,
                        "gl": best_gl, "is_real": best_real,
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
                        name=cname, kind="btga-route", expr=w_item["expr"],
                        units=kept_units, layers=[l],
                        relp_score=float(scores["ov"][l, h, w_item["c"]]),
                        bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                        ablate_kl=None if p_it["kl_on"] is None else round(p_it["kl_on"], 5),
                        control_kl=None if p_it["kl_off"] is None else round(p_it["kl_off"], 5),
                        metrics={
                            "basis": "S->R" if pol_r != "none" else "S->S",
                            "sub_kind": w_item["sub_kind"],
                            "r2_tr": round(float(w_item["r2_tr"]), 4), "r2_va": round(float(w_item["r2_va"]), 4),
                            "recruited": True, "n_units": len(kept_units),
                        },
                        is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h if len(kept_units) == 1 else None,
                        recruited=True,
                        score_expr=s_expr,
                        notes=f"bTGA {w_item['sub_kind']} routing ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    stream_exprs.append((cname, w_item["expr"], "btga-route", gl))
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
                        ng_cands_bt = _stream_ngram_cands(stream_stats, l, "ov", u, sgn, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
                        for desc_ng, m_ng, tids_ng in ng_cands_bt:
                            if desc_ng not in seen_od:
                                seen_od.add(desc_ng)
                                cands_ov.append((desc_ng, m_ng.astype(np.float64), tids_ng[:3], [], 0.0))
                        for u_desc, u_mask, u_tids, u_req in _greedy_union_ngram_cands(ng_cands_bt, y_c, y_ss, N_tr, max_terms=4, min_gain=0.03):
                            if u_desc not in seen_od:
                                seen_od.add(u_desc)
                                cands_ov.append((u_desc, u_mask.astype(np.float64), u_tids[:3], [], u_req))

                        # Per-unit top-6 personally aligned cross-layer upstream streams (`seed`, `and`, `if0`)
                        for sn, sinfo, sc_up in ov_up_per_unit[r_idx]:
                            if sc_up < 0.12:
                                continue
                            sb_tr = sinfo["bool_tr"].astype(np.float64)
                            if int(sb_tr.sum()) >= 2:
                                d_up = ("seed", 0, sn, sinfo["kind"] == "bool")
                                r2_up = float(_batch_pos_r2(y_c, y_ss, sb_tr.reshape(1, -1))[0])
                                if d_up not in seen_od:
                                    seen_od.add(d_up)
                                    cands_ov.append((d_up, sb_tr, [], [sn], 0.0))
                                for gs, gm, r2_g in g_masks_c[:2]:
                                    mc = (sb_tr > 0.5) & gm
                                    if int(mc.sum()) >= 2:
                                        dc_u = ("and", d_up, ("tok", 0, tuple(gs)))
                                        if dc_u not in seen_od:
                                            seen_od.add(dc_u)
                                            cands_ov.append((dc_u, mc.astype(np.float64), gs[:2], [sn], max(r2_up, r2_g) + 0.06))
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
                                        dc = ("and", desc_o, ("tok", 0, tuple(gs)))
                                        if dc not in seen_od:
                                            seen_od.add(dc)
                                            cands_ov.append((dc, mc.astype(np.float64), sub_o[:2] + gs[:2], [], max(r2_lk, r2_g) + 0.06))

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

                    # Bipolar `(cond ...)` unification when BOTH `+` and `-` poles explain the OV unit cleanly!
                    emitted_bp_bt = False
                    if 1 in pole_wins_bt and -1 in pole_wins_bt:
                        pw_p, pw_n = pole_wins_bt[1], pole_wins_bt[-1]
                        if pw_p["desc"][0] != "if0" and pw_n["desc"][0] != "if0":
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
                                    raw_bipolar_bt.append({
                                        "l": l, "h": h, "c": c, "u": u, "sc": float(scores["ov"][l, h, c]),
                                        "base_uid": f"L{l} OV {h}.{c}",
                                        "desc_p": pw_p["desc"], "desc_n": pw_n["desc"],
                                        "deps": list(dict.fromkeys([*pw_p["dep_streams"], *pw_n["dep_streams"]])),
                                        "slug_tids": pw_p["tids"][:2] + pw_n["tids"][:2],
                                        "enum_tr": enum_tr, "enum_va": enum_va,
                                        "r2_tr": r2_bi_tr, "r2_va": r2_bi_va,
                                    })
                                    emitted_bp_bt = True
                    if not emitted_bp_bt:
                        for pw in pole_wins_bt.values():
                            ov_wins_bt.append(pw)

                # Emit unified bipolar bTGA OV `(cond ...)` circuits first
                for bp in sorted(raw_bipolar_bt, key=lambda z: -z["r2_va"]):
                    if bp["base_uid"] in layer_taken:
                        continue
                    ex_bp: Any = [
                        "cond",
                        [_materialize_desc(bp["desc_p"], _in_set, _tlit), 1],
                        [_materialize_desc(bp["desc_n"], _in_set, _tlit), 2],
                        ["else", 0],
                    ]
                    b_dof_bp = _ov_unit_dof(ly, bp["h"], bp["c"])
                    e_dof_bp = shrdlu.expr_dof(ex_bp)
                    if cfg.strict_dof and e_dof_bp >= b_dof_bp:
                        continue
                    mask_tr_bp = bp["enum_tr"] > 0
                    mask_va_bp = bp["enum_va"] > 0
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
                    gl = f"bipolar bTGA OV ({_gloss_tokens(bp['slug_tids'][:4], decode_token)}, r2_va={bp['r2_va']:.2f})"
                    wv_bp = ly.ov[bp["h"], bp["c"], 2].astype(np.float64)
                    w_n_bp = float(np.linalg.norm(wv_bp))
                    entry_bp = _CircuitEntry(
                        name=cname, kind="btga-bipolar", expr=ex_bp,
                        units=[bp["base_uid"]], layers=[l],
                        relp_score=float(bp["sc"]), bank_dof=b_dof_bp, expr_dof=e_dof_bp,
                        ablate_kl=None if kl_on_b is None else round(kl_on_b, 5),
                        control_kl=None if kl_off_b is None else round(kl_off_b, 5),
                        metrics={"basis": "S->S", "r2_tr": round(bp["r2_tr"], 4), "r2_va": round(bp["r2_va"], 4), "n_units": 1, "bipolar": True},
                        is_hole=False, gloss=gl, layer=l, sublayer="btga", head=bp["h"],
                        notes=f"[S->S] bipolar bTGA OV: {gl}",
                    )
                    circuits.append(entry_bp)
                    added.append(entry_bp)
                    stream_exprs.append((cname, ex_bp, "btga-bipolar", gl))
                    stream_info[cname] = {
                        "kind": "int", "domain": 3,
                        "act_tr": bp["enum_tr"].astype(np.float64), "act_va": bp["enum_va"].astype(np.float64),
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
                                [ow["seed_uid"]], excl_ov_only | layer_taken,
                                min_r2_tr=0.35, min_r2_va=0.25, max_units=64, device=dev,
                                layer_cache=rcache,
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
                                ow["a_tr"], ow["a_va"], r2_va,
                                b_dof=b_dof, strict_dof=cfg.strict_dof, tlit_fn=_tlit, isin_lut=isin_lut, min_gain_va=0.08,
                            )
                            if t_up is not None:
                                tiered_ex, f_tr_use, f_va_use, r2_tr_use, r2_va, n_tiers = t_up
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

    return added


# --- Dynamic Block AttnRes Router Lifter (Dual-Lens Side) ----------------------------------------

def _lift_router_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    cfg: DecompileConfig,
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    router_importance: dict[str, dict[str, Any]] | None,
    layer_range: tuple[int, int],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Lift dynamic Block AttnRes routers (`Var(w_b(x)) > 0.02`) using `lens.s_read_router`/`r_read_router`."""
    if lst.routing_block_size <= 0 or not router_importance or rs_lenses is None:
        return []
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    added: list[_CircuitEntry] = []

    from .decompile_ledger import _compute_br_router_weights

    for rname, rinfo in router_importance.items():
        max_var = float(rinfo.get("max_var", 0.0))
        if max_var <= 0.02:
            continue
        li = rinfo.get("layer")
        rkind = str(rinfo.get("kind", ""))
        if li is not None and not (l_lo <= int(li) < l_hi):
            continue
        if rkind == "readout_router":
            router_pair = lst.readout_router
            site_nm, sub_arg = "output", "readout"
        elif li is not None and rkind == "attn_router":
            router_pair = lst.layers[int(li)].attn_router
            site_nm, sub_arg = f"L{int(li)} attn", "attn"
        elif li is not None and rkind == "mlp_router":
            router_pair = lst.layers[int(li)].mlp_router
            site_nm, sub_arg = f"L{int(li)} mlp", "mlp"
        else:
            continue
        if router_pair is None:
            continue

        rw_all = _compute_br_router_weights(base_run, site_nm, router_pair)
        if rw_all is None or rw_all.shape[0] < 2:
            continue
        rw_tr, rw_va = rw_all[:, :vs, :], rw_all[:, vs:, :]
        var_b = np.var(rw_tr, axis=(1, 2))
        if float(var_b.max()) <= 0.02:
            continue
        ord_b = np.argsort(-var_b)
        b_hi, b_lo = int(ord_b[0]), int(ord_b[1])
        # When 2 banks tie in variance (e.g. N_src=2 where w_0 = 1 - w_1), pick the sparser spike bank!
        if abs(float(var_b[b_hi] - var_b[b_lo])) <= 1e-4 * max(float(var_b[b_hi]), 1e-8) and float(rw_tr[b_hi].mean()) > float(rw_tr[b_lo].mean()):
            b_hi, b_lo = b_lo, b_hi
        w_tr, w_va = rw_tr[b_hi], rw_va[b_hi]
        if w_tr.shape != x_tr.shape:
            continue

        rq_np = router_pair[0]
        sr_vec = rs_lenses.s_read_router(li, sub_arg, rq_np, W_E_dt)
        rr_vec = rs_lenses.r_read_router(li, sub_arg, rq_np, W_U_dt)
        sr_toks = _spectral_s_read_tokens(sr_vec, max_tokens=6)
        if not sr_toks:
            sr_toks = _top_firing_tokens(w_tr, x_tr, max_tokens=6)
        if not sr_toks:
            continue
        m_tr = _fast_isin(x_tr, sr_toks, isin_lut)
        m_va = _fast_isin(x_va, sr_toks, isin_lut)
        if not (m_tr.any() and (~m_tr).any() and m_va.any() and (~m_va).any()):
            continue
        r2_va = _heldout_r2_1d(m_tr.astype(np.float64), w_tr, m_va.astype(np.float64), w_va)
        if r2_va < 0.30:
            continue

        # Select representative causal real/bool streams from banks `b_hi` and `b_lo` if available, else 1.0/0.0 gate
        router_layer = lst.n_layers if li is None else int(li)
        K_br = lst.routing_block_size
        bank_streams = {
            sn: si for sn, si in stream_info.items()
            if si.get("kind") in ("real", "bool")
            and (
                int(si.get("layer", -1)) < router_layer
                or (
                    rkind == "mlp_router"
                    and int(si.get("layer", -1)) == router_layer
                    and str(si.get("sublayer", "")) in ("attn", "btga", "bgdn")
                )
            )
            and (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) in (b_hi, b_lo)
        }
        st_a = next((sn for sn, si in bank_streams.items() if (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) == b_hi), None)
        st_b = next((sn for sn, si in bank_streams.items() if (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) == b_lo), None)

        cond_ex = _in_set("in", sr_toks)
        is_sharp = float(np.mean((w_tr > 0.85) | (w_tr < 0.15))) >= 0.75
        if st_a is not None and st_b is not None and stream_info[st_a]["kind"] == stream_info[st_b]["kind"]:
            if materialize_stream is not None:
                materialize_stream(st_a)
                materialize_stream(st_b)
            sa_tr = stream_info[st_a]["act_tr"].astype(np.float64)
            sb_tr = stream_info[st_b]["act_tr"].astype(np.float64)
            sa_va = stream_info[st_a]["act_va"].astype(np.float64)
            sb_va = stream_info[st_b]["act_va"].astype(np.float64)
            sym_tr = np.where(m_tr, sa_tr, sb_tr)
            sym_va = np.where(m_va, sa_va, sb_va)
            if is_sharp:
                ex_rt: Any = ["if", cond_ex, st_a, st_b]
                out_kind = stream_info[st_a]["kind"]
            else:
                ex_rt = ["if~", ["if", cond_ex, 1.0, 0.0], ["real", st_a], ["real", st_b]]
                out_kind = "real"
        else:
            ex_rt = cond_ex if is_sharp else ["if~", ["if", cond_ex, 1.0, 0.0], 1.0, 0.0]
            out_kind = "bool" if is_sharp else "real"
            sym_tr = m_tr.astype(np.float64)
            sym_va = m_va.astype(np.float64)

        b_dof = int(np.count_nonzero(np.abs(rq_np) > cfg.active_eps)) + len(router_pair[1])
        e_dof = shrdlu.expr_dof(ex_rt)
        if cfg.strict_dof and e_dof >= b_dof:
            continue

        cname = _slug_name("route", sr_toks[:2], decode_token, used_names)
        gl = f"dynamic block-router (banks {b_hi}/{b_lo}, var={max_var:.3f}, r2_va={r2_va:.2f})"
        entry = _CircuitEntry(
            name=cname, kind="router", expr=ex_rt,
            units=[rname], layers=[router_layer],
            relp_score=float(rinfo.get("relp", 0.0)),
            bank_dof=b_dof, expr_dof=e_dof,
            metrics={
                "basis": "S->router", "bank_hi": b_hi, "bank_lo": b_lo,
                "max_var": round(max_var, 4), "r2_va": round(r2_va, 4),
                "rr_peak": int(np.argmax(np.abs(rr_vec))) if rr_vec.size else -1,
            },
            is_hole=False, gloss=gl, layer=router_layer, sublayer=rkind,
            notes=f"[BlockAttnRes] {gl}",
        )
        circuits.append(entry)
        added.append(entry)
        stream_exprs.append((cname, ex_rt, "router", gl))
        # Store exact symbolic simulation (NEVER raw neural router weights!)
        stream_info[cname] = {
            "kind": out_kind, "act_tr": sym_tr, "act_va": sym_va,
            "bool_tr": sym_tr > 0.5, "bool_va": sym_va > 0.5, "gloss": gl,
            "layer": router_layer, "sublayer": rkind,
        }

    return added


# --- Subspace-First Cooperative Bank Lifter (LM-Scale Breakthrough, FM1/FM2/FM3-Clean) -----------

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
) -> list[_CircuitEntry]:
    """Cluster unclaimed `mlp`, `bgdn` OV, and `btga` OV units by activation-space `C_act = A_tr_norm.T @ A_tr_norm`
    complete-linkage ball clustering (`|C_act| >= 0.45`, size `2..32`), explaining rank-1..3 cluster SVD
    components via `stream_stats` lags `0..3` + S-lens + ranked upstream `seed_streams` (`r2_va >= 0.22`)."""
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
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    N_tr = int(x_tr.size)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal = 0

        for site in ("mlp", "attn"):
            if site == "mlp" and (ly.mlp.shape[0] <= 0 or "mlp" not in base_run.layers[l]):
                continue
            if site == "attn" and ("ov" not in base_run.layers[l] or ly.mixer not in ("bgdn", "btga")):
                continue
            act_key = "mlp" if site == "mlp" else "ov"
            act_l = _act_cpu(l, act_key)
            if int(act_l.shape[1]) != T:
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

            act_tr_l = act_l[:vs]
            act_va_l = act_l[vs:]
            flat_ids_all = [z[2] for z in u_meta]
            A_tr_all = act_tr_l[:, :, flat_ids_all].reshape(N_tr, len(u_meta)).astype(np.float32)
            A_tr_c = A_tr_all - A_tr_all.mean(axis=0, keepdims=True)
            col_norms = np.linalg.norm(A_tr_c, axis=0)
            alive_cols = np.flatnonzero(col_norms > 1e-5)
            if alive_cols.size < 2:
                continue
            u_meta = [u_meta[int(i)] for i in alive_cols.tolist()]
            A_tr_c = A_tr_c[:, alive_cols]
            A_tr_norm = A_tr_c / np.maximum(col_norms[alive_cols][None, :], 1e-12)

            # Activation-space complete-linkage ball clustering: `|C_act| = |A_tr_norm.T @ A_tr_norm| >= 0.45`!
            C_act_abs = np.abs(A_tr_norm.T @ A_tr_norm)
            clusters = _complete_linkage_ball_clusters(C_act_abs, thresh=0.45, min_size=2, max_size=32)
            if not clusters:
                continue

            R_mat = np.stack([z[5] for z in u_meta], axis=0)
            W_mat = np.stack([z[6] for z in u_meta], axis=0)
            up_streams = _rank_upstream_streams(
                stream_info, l, site, x_tr.shape,
                w_read_mat=R_mat, a_tr_mat=A_tr_c,
                max_k=12, bank_route_w_fn=bank_route_w_fn,
            )

            # Precompute cluster SVD components & batched S-lens on their combined read directions!
            comp_jobs: list[dict[str, Any]] = []
            comp_read_vecs: list[np.ndarray] = []
            for cl_id, cl in enumerate(clusters[:24]):
                A_cl_tr = A_tr_c[:, cl].astype(np.float64)
                A_cl_va_raw = np.stack([act_va_l[:, :, u_meta[idx][2]].reshape(-1) for idx in cl], axis=1).astype(np.float64)
                cl_mu = np.array([float(act_tr_l[:, :, u_meta[idx][2]].mean()) for idx in cl], dtype=np.float64)
                A_cl_va = A_cl_va_raw - cl_mu[None, :]

                U_svd, s_svd, Vt_svd = np.linalg.svd(A_cl_tr, full_matrices=False)
                tot_s2 = float(np.sum(s_svd ** 2))
                if tot_s2 < 1e-10:
                    continue
                r1_frac = float((s_svd[0] ** 2) / tot_s2)
                r_max = 1 if r1_frac >= 0.75 else min(3, len(s_svd))
                Z_va = A_cl_va @ Vt_svd[:r_max].T
                for r_i in range(r_max):
                    if r_i > 0 and float(s_svd[r_i]) < 0.25 * float(s_svd[0]):
                        break
                    z_tr = (U_svd[:, r_i] * s_svd[r_i]).reshape(vs, T)
                    z_va = Z_va[:, r_i].reshape(x_va.shape[0], T)
                    b_sgn = 1.0 if float(z_tr.max()) >= float(abs(z_tr.min())) else -1.0
                    z_tr_p, z_va_p = z_tr * b_sgn, z_va * b_sgn
                    vr = Vt_svd[r_i] * b_sgn
                    w_rd_c = (vr.astype(np.float32) @ R_mat[cl]).astype(np.float32)
                    comp_read_vecs.append(w_rd_c)
                    comp_jobs.append({
                        "cl_id": cl_id, "cl": cl, "r_i": r_i, "vr": vr,
                        "a_tr": z_tr_p, "a_va": z_va_p, "w_rd": w_rd_c,
                    })

            if not comp_jobs:
                continue

            sr_comp = _sr_batch(l, site, np.stack(comp_read_vecs, axis=0))
            comp_sl_peaks = _extract_slens_peaks_batch(sr_comp, max_tokens=max_set)
            del sr_comp

            pending_banks: list[dict[str, Any]] = []
            claimed_clusters: set[int] = set()
            for j_idx, job in enumerate(comp_jobs):
                cl = job["cl"]
                a_tr_p, a_va_p = job["a_tr"], job["a_va"]
                y_flat = a_tr_p.reshape(-1)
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
                        toks_raw, pos_maps_lags[lk], y_c, y_ss,
                        max_tokens=max_set, first_min_r2=0.06, min_gain=0.015, allow_weak_seed=True,
                    )
                    if not sub:
                        return
                    dk = ("tok", lk, tuple(sub))
                    if dk in seen_bd:
                        return
                    m_tr = _fast_isin(x_tr_lags[lk], sub, isin_lut)
                    n_m = int(m_tr.sum())
                    if n_m < 2 or n_m >= N_tr - 2:
                        return
                    seen_bd.add(dk)
                    cands_b.append((dk, m_tr.astype(np.float64), sub, []))

                # 1. S-lens peaks of SVD component read vector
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
                    emp_b = _top_firing_tokens(a_tr_p, x_tr_lags[lk], max_tokens=max_set, pos_map=pos_maps_lags[lk])
                    _add_bank_toks(emp_b, lk)

                # 4. Top-12 ranked upstream `seed_streams`
                for sn, si in up_streams:
                    dk = ("seed", 0, sn, si["kind"] == "bool")
                    if dk in seen_bd:
                        continue
                    sb = si["bool_tr"]
                    if 2 <= int(sb.sum()) < N_tr - 2:
                        seen_bd.add(dk)
                        cands_b.append((dk, sb.astype(np.float64), [], [sn]))

                if not cands_b:
                    continue

                F_b = np.stack([ci[1].reshape(-1) for ci in cands_b], axis=0)
                r2_b = _batch_pos_r2(y_c, y_ss, F_b)
                best_i = int(np.argmax(r2_b))
                r2_tr = float(r2_b[best_i])
                if r2_tr < 0.26:
                    continue

                desc_b, f_tr_b, trig_b, deps_b = cands_b[best_i]
                f_va_b = _eval_desc_split(desc_b, x_va_lags, stream_info, "va", isin_lut)
                m_tr = f_tr_b > 0.5
                m_va = f_va_b > 0.5
                if not (m_tr.any() and (~m_tr).any() and m_va.any() and (~m_va).any()):
                    continue
                r2_va = _heldout_r2_1d(f_tr_b, a_tr_p, f_va_b, a_va_p)
                if r2_va < 0.22:
                    continue

                ex_b = _materialize_desc(desc_b, _in_set, _tlit)
                kept_units = [u_meta[idx][1] for idx in cl]
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_b)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                kl_on, kl_off = None, None
                if run_causal and n_causal < 16:
                    ab_grp: dict[str, torch.Tensor] = {}
                    for idx in cl:
                        bu = u_meta[idx][1]
                        tr_u = act_tr_l[:, :, u_meta[idx][2]]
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

                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(a_tr_p[m_tr].mean()) if m_tr.any() else 1.0
                for weight_u, idx in zip(job["vr"].tolist(), cl):
                    wv = W_mat[idx].astype(np.float64) * float(weight_u)
                    w_dir_sum += wv
                    w_r_sum += a_sc_tr * _rw_d(l, site, wv)

                claimed_clusters.add(job["cl_id"])
                pending_banks.append({
                    "cl": cl, "r_i": job["r_i"], "kept_units": kept_units, "ex_b": ex_b,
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
                    gl = f"subspace-bank({len(cl)} {site} units, svd#{p_it['r_i']}, {_gloss_tokens(trig[:3], decode_token)}, r2_va={p_it['r2_va']:.2f})"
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
                            "n_units": len(cl), "svd_rank": p_it["r_i"],
                            "r2_tr": round(p_it["r2_tr"], 4), "r2_va": round(p_it["r2_va"], 4),
                            "trig": trig, "r_out": tgt_r[:4],
                        },
                        is_hole=False, gloss=gl, layer=l, sublayer=site,
                        score_expr=s_expr,
                        notes=f"[subspace-first] {gl}",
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

    return added
