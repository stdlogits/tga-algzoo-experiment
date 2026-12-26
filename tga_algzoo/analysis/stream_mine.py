"""Fast GPU/CPU streaming activation miner (`tga_algzoo/stream_mine.py`).

Streams large token corpora (`[N_docs, T]`, e.g. 65k-130k+ tokens) through an `etaoin`
listing without ever materializing `[B, T, V]` output logits (`return_hidden=True`),
collecting per-unit moments, sparse firing rates, multi-lag (`0..3`) triggering token
precision/recall tables, and per-unit active document indices for stratified batching.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from tga_algzoo.etaoin import asm, interp
from tga_algzoo.runtime import resolve_eval_device_dtype

_N_LAGS = 4
_MAX_ACTIVE_DOCS = 16
_MAX_EVENTS_PER_UNIT = 384
_NGRAM_PATTERNS: tuple[tuple[int, ...], ...] = (
    (1, 0),
    (2, 0),
    (3, 0),
    (2, 1),
    (2, 1, 0),
)
_MAX_INT64_PACK_TRIGRAM_VOCAB = 2_000_000
_MAX_INT64_PACK_BIGRAM_VOCAB = 3_000_000_000


@dataclass
class StreamCorpusStats:
    """Streaming corpus-level activation & lag-trigger summary for an `etaoin` listing."""

    n_docs: int
    seq_len: int
    n_tokens: int
    vocab: int
    tok_counts: np.ndarray                                                      # [V] int64
    ov_mean: dict[int, np.ndarray] = field(default_factory=dict)                # layer -> [H*D] float32
    ov_std: dict[int, np.ndarray] = field(default_factory=dict)                 # layer -> [H*D] float32
    ov_max_abs: dict[int, np.ndarray] = field(default_factory=dict)             # layer -> [H*D] float32
    ov_fire_rate: dict[int, np.ndarray] = field(default_factory=dict)           # layer -> [H*D] float32
    mlp_mean: dict[int, np.ndarray] = field(default_factory=dict)               # layer -> [M] float32
    mlp_std: dict[int, np.ndarray] = field(default_factory=dict)                # layer -> [M] float32
    mlp_max_abs: dict[int, np.ndarray] = field(default_factory=dict)            # layer -> [M] float32
    mlp_fire_rate: dict[int, np.ndarray] = field(default_factory=dict)          # layer -> [M] float32
    # (layer, "ov"|"mlp", unit_idx, pole_sgn (+1|-1), lag in 0..3) -> [(tok_id, precision, recall), ...]
    lag_triggers: dict[tuple[int, str, int, int, int], list[tuple[int, float, float]]] = field(default_factory=dict)
    # (layer, "ov"|"mlp", unit_idx, pole_sgn (+1|-1), lag_pattern) -> [(tok_tuple, precision, recall), ...]
    ngram_triggers: dict[
        tuple[int, str, int, int, tuple[int, ...]], list[tuple[tuple[int, ...], float, float]]
    ] = field(default_factory=dict)
    # (layer, "ov"|"mlp", unit_idx) -> up to max_active_docs strongest-firing doc_idx ints (int32)
    unit_active_docs: dict[tuple[int, str, int], np.ndarray] = field(default_factory=dict)
    # layer -> head_dim for formatting canonical `"L{l} OV {h}.{c}"` unit names
    ov_head_dim: dict[int, int] = field(default_factory=dict)


def _can_pack_int64(n_cols: int, vocab: int) -> bool:
    if n_cols == 2:
        return vocab <= _MAX_INT64_PACK_BIGRAM_VOCAB
    if n_cols == 3:
        return vocab <= _MAX_INT64_PACK_TRIGRAM_VOCAB
    return False


def _pack_ngram_cols(cols: list[np.ndarray], v_stride: int) -> tuple[np.ndarray, bool]:
    """Pack `k` aligned 1D int64 token columns into a 1D sortable key array.

    Uses overflow-free `int64` polynomial packing when `V^k` fits safely in signed int64
    (including trigrams up to `V = 2,000,000`), and falls back to big-endian fixed-width
    `np.void` records otherwise.
    """
    k = len(cols)
    if _can_pack_int64(k, v_stride):
        vs = np.int64(v_stride)
        if k == 2:
            return cols[0].astype(np.int64, copy=False) * vs + cols[1].astype(np.int64, copy=False), True
        if k == 3:
            c0 = cols[0].astype(np.int64, copy=False)
            c1 = cols[1].astype(np.int64, copy=False)
            c2 = cols[2].astype(np.int64, copy=False)
            return (c0 * vs + c1) * vs + c2, True
    mat = np.ascontiguousarray(np.stack(cols, axis=1).astype(">i8", copy=False))
    return mat.view(np.dtype((np.void, 8 * k))).ravel(), False


def _unpack_ngram_slice(keys: np.ndarray, k: int, v_stride: int, is_int64: bool) -> list[tuple[int, ...]]:
    """Decode a slice of packed n-gram keys back into `[(tok_0, ..., tok_{k-1}), ...]`."""
    if keys.size == 0:
        return []
    if is_int64:
        if k == 2:
            out: list[tuple[int, ...]] = []
            for val in keys.tolist():
                a, b = divmod(int(val), v_stride)
                out.append((a, b))
            return out
        if k == 3:
            out = []
            for val in keys.tolist():
                ab, c = divmod(int(val), v_stride)
                a, b = divmod(ab, v_stride)
                out.append((a, b, c))
            return out
    rows = np.ascontiguousarray(keys).view(">i8").reshape(-1, k)
    return [tuple(int(x) for x in row) for row in rows.tolist()]


def _build_corpus_ngram_table(
    x_np: np.ndarray,
    pat: tuple[int, ...],
    vocab: int,
    last_only: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute exact sorted `(corp_keys, corp_cnts, is_int64)` over `x_np` for `pat`."""
    seq_len = int(x_np.shape[1])
    max_lag = max(pat)
    v_stride = max(1, vocab)
    is_int64 = _can_pack_int64(len(pat), v_stride)
    empty_keys = (
        np.empty(0, dtype=np.int64)
        if is_int64
        else np.empty(0, dtype=np.dtype((np.void, 8 * len(pat))))
    )
    if max_lag >= seq_len or x_np.shape[0] == 0:
        return empty_keys, np.empty(0, dtype=np.int64), is_int64

    if last_only:
        cols = [x_np[:, seq_len - 1 - lag] for lag in pat]
    else:
        cols = [x_np[:, max_lag - lag : seq_len - lag].reshape(-1) for lag in pat]

    valid = np.ones(cols[0].shape[0], dtype=bool)
    for c in cols:
        valid &= (c >= 0) & (c < vocab)
    if not valid.any():
        return empty_keys, np.empty(0, dtype=np.int64), is_int64
    if not valid.all():
        cols = [c[valid] for c in cols]

    packed, is_int64 = _pack_ngram_cols(cols, v_stride)
    corp_keys, corp_cnts = np.unique(packed, return_counts=True)
    return corp_keys, corp_cnts.astype(np.int64, copy=False), is_int64


def _needs_full_prepare(prep: interp.PreparedListing) -> bool:
    for pl in prep.layers:
        if pl.mixer_alive:
            if pl.B is None or pl.Wo is None:
                return True
            if pl.mixer == "btga" and (pl.W_qg is None or pl.W_kv is None or pl.gamma is None):
                return True
            if pl.mixer == "bgdn" and (
                pl.W_all is None
                or pl.W_g is None
                or pl.qkv_conv is None
                or pl.A_log is None
                or pl.dt_bias_1d is None
            ):
                return True
        if pl.mlp_alive and (pl.W_mlp_gu is None or pl.W_mlp_d is None):
            return True
    return False


def _compute_thresholds_from_moments(
    mu: torch.Tensor,
    std: torch.Tensor,
    min_v: torch.Tensor,
    max_v: torch.Tensor,
    fire_z: float,
    live_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-unit `(thr_pos, thr_neg)` from calibrated `(mu, std, min_v, max_v)` tensors.

    Uses `mu +/- fire_z * std` for heavy-tailed / Gaussian units, and snaps gracefully
    for moderately frequent bounded bimodal units (`p ~ 0.1-0.35`) whose peak falls
    below `mu + fire_z * std` while staying strictly above `mu + 1.25 * std`.
    """
    std_safe = std.clamp_min(1e-3)

    thr_pos = mu + fire_z * std_safe
    bimodal_pos = (max_v > mu + 1.25 * std_safe) & (thr_pos >= mu + 0.92 * (max_v - mu))
    thr_pos = torch.where(bimodal_pos, mu + 0.5 * (max_v - mu), thr_pos)

    thr_neg = mu - fire_z * std_safe
    bimodal_neg = (min_v < mu - 1.25 * std_safe) & (thr_neg <= mu + 0.92 * (min_v - mu))
    thr_neg = torch.where(bimodal_neg, mu + 0.5 * (min_v - mu), thr_neg)

    inf_t = torch.full_like(thr_pos, float("inf"))
    thr_pos = torch.where(live_mask, thr_pos, inf_t)
    thr_neg = torch.where(live_mask, thr_neg, -inf_t)
    return thr_pos, thr_neg


def _compute_thresholds(
    a_flat: torch.Tensor,
    fire_z: float,
    live_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-unit `(thr_pos, thr_neg)` directly from activation matrix `[N, U]`."""
    mu = a_flat.mean(dim=0)
    std = a_flat.std(dim=0, correction=0)
    min_v = a_flat.amin(dim=0)
    max_v = a_flat.amax(dim=0)
    return _compute_thresholds_from_moments(mu, std, min_v, max_v, fire_z, live_mask)


def _build_chunk_lag_tokens(x_chunk: torch.Tensor, last_only: bool) -> torch.Tensor:
    """Return `[4, N_pos]` int64 shifted token IDs for lags `0..3` (`-1` where `t < lag`)."""
    Bc, T = x_chunk.shape
    dev = x_chunk.device
    if last_only:
        out = torch.full((_N_LAGS, Bc), -1, dtype=torch.int64, device=dev)
        for lag in range(_N_LAGS):
            if T - 1 - lag >= 0:
                out[lag] = x_chunk[:, T - 1 - lag]
        return out
    out = torch.full((_N_LAGS, Bc, T), -1, dtype=torch.int64, device=dev)
    out[0] = x_chunk
    for lag in range(1, _N_LAGS):
        if lag < T:
            out[lag, :, lag:] = x_chunk[:, :-lag]
    return out.reshape(_N_LAGS, Bc * T)


def _slice_inject_resid(
    inject_resid: dict[tuple[int, str], torch.Tensor] | None,
    lst: asm.Listing,
    s: int,
    e: int,
    n_docs_raw: int,
    seq_len: int,
    dev: torch.device,
    dt: torch.dtype,
    *,
    pre_sliced: bool = False,
) -> dict[tuple[int, str], torch.Tensor] | None:
    """Slice and move optional `inject_resid` for chunk `[s:e]` (zero-copy expand for block-routing)."""
    if not inject_resid:
        return None
    Bc = e - s
    use_br = lst.routing_block_size > 0
    out: dict[tuple[int, str], torch.Tensor] = {}
    for k, v in inject_resid.items():
        if v.ndim >= 1 and int(v.shape[0]) == 1:
            t = v
        elif pre_sliced and v.ndim >= 1 and int(v.shape[0]) == Bc:
            t = v
        elif v.ndim >= 1 and int(v.shape[0]) >= e and (s != 0 or e != int(v.shape[0])):
            t = v[s:e]
        elif v.ndim >= 1 and int(v.shape[0]) == n_docs_raw:
            t = v[s:e]
        else:
            t = v
        if t.device != dev or t.dtype != dt:
            t = t.to(device=dev, dtype=dt)
        if use_br and t.ndim == 3:
            Tq_k = 1 if (lst.readout == "last" and k[0] == lst.n_layers - 1) else seq_len
            if (int(t.shape[0]) == 1 or int(t.shape[1]) == 1) and (
                int(t.shape[0]) != Bc or int(t.shape[1]) != Tq_k
            ):
                t = t.expand(Bc, Tq_k, int(t.shape[2]))
        out[k] = t
    return out


def _extract_site_activations(
    lst: asm.Listing,
    prep: interp.PreparedListing,
    run_c: interp.Run,
    l: int,
    kind: str,
    U: int,
) -> torch.Tensor | None:
    """Return `[Bc, Tq, U]` float32 activations for `(l, kind)` from a `slim_cache=True` run.

    `interp.interpret(..., slim_cache=True)` retains `"ov"` directly while omitting `"mlp"` to avoid
    pinning `[L, Bc, Tq, M]` simultaneously in VRAM; for `"mlp"`, we recompute ONE layer's activations
    on the fly from `run_c.resid[f"L{l} mlp"]` and release it immediately after the layer loop step.
    """
    ly_dict = run_c.layers[l]
    if kind in ly_dict:
        return ly_dict[kind].detach().float()
    if kind != "mlp":
        return None
    site_m = f"L{l} mlp"
    if site_m not in run_c.resid:
        return None
    r_m = run_c.resid[site_m]
    Bc, Tq, d_m = int(r_m.shape[0]), int(r_m.shape[1]), int(r_m.shape[2])
    pl = prep.layers[l]
    if not pl.mlp_alive:
        return torch.zeros((Bc, Tq, U), dtype=torch.float32, device=r_m.device)
    nr_m = F.rms_norm(r_m, (d_m,), None, asm.EPS)
    if pl.W_mlp_gu is not None:
        gate, up = (nr_m @ pl.W_mlp_gu.T).split(U, dim=-1)
        return (F.silu(gate) * up).float()
    assert pl.W_mlp_gu_sub is not None
    Ml = len(pl.live_mlp)
    gate, up = (nr_m @ pl.W_mlp_gu_sub.T).split(Ml, dim=-1)
    act_sub = (F.silu(gate) * up).float()
    if Ml == U:
        return act_sub
    full = torch.zeros((Bc, Tq, U), dtype=torch.float32, device=r_m.device)
    idx_m = torch.as_tensor(pl.live_mlp, dtype=torch.long, device=r_m.device)
    full[:, :, idx_m] = act_sub
    return full


@torch.no_grad()
def mine_streaming_corpus(
    lst: asm.Listing,
    x_stream: torch.Tensor,
    *,
    prepared: interp.PreparedListing | None = None,
    layers: list[int] | tuple[int, ...] | None = None,
    chunk_size: int = 64,
    top_k_toks: int = 12,
    mine_ngrams: bool = True,
    top_k_ngrams: int = 8,
    fire_z: float = 3.0,
    min_fire_count: int = 3,
    max_tokens: int | None = None,
    max_events_per_unit: int = 384,
    max_active_docs: int = 16,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    inject_fn: Callable[[int, int], dict[tuple[int, str], torch.Tensor] | None] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> StreamCorpusStats:
    """Stream `x_stream` `[N_docs, T]` through `lst` and mine memory-bounded stats & lag-`0..3` triggers."""
    if x_stream.ndim != 2:
        raise ValueError(f"x_stream must be 2D [N_docs, T], got shape {tuple(x_stream.shape)}")

    n_docs_raw, seq_len = int(x_stream.shape[0]), int(x_stream.shape[1])
    if max_tokens is not None and seq_len > 0:
        if int(max_tokens) <= 0:
            n_docs = 0
        else:
            n_docs = min(n_docs_raw, max(1, int(max_tokens) // seq_len))
    else:
        n_docs = n_docs_raw
    n_tokens = n_docs * seq_len
    ev_cap = max(1, int(max_events_per_unit))
    act_cap = max(1, int(max_active_docs))
    x_cpu = x_stream[:n_docs].detach().cpu()
    x_np = x_cpu.numpy().astype(np.int64, copy=False)

    if lst.vocab is not None:
        vocab = int(lst.vocab)
    elif n_tokens > 0:
        vocab = max(1, int(x_np.max()) + 1)
    else:
        vocab = 1

    if n_docs == 0 or seq_len == 0:
        return StreamCorpusStats(
            n_docs=n_docs,
            seq_len=seq_len,
            n_tokens=n_tokens,
            vocab=vocab,
            tok_counts=np.zeros(vocab, dtype=np.int64),
        )

    # Exact global per-lag token frequencies for precision = P(unit fires | tok at t-lag)
    x_flat_all = x_np.reshape(-1)
    valid_all = (x_flat_all >= 0) & (x_flat_all < vocab)
    tok_counts = np.bincount(x_flat_all[valid_all], minlength=vocab).astype(np.int64)
    tok_counts_lag: list[np.ndarray] = [tok_counts]
    for lag in range(1, _N_LAGS):
        if lag < seq_len:
            xl = x_np[:, : seq_len - lag].reshape(-1)
            vl = (xl >= 0) & (xl < vocab)
            tok_counts_lag.append(np.bincount(xl[vl], minlength=vocab).astype(np.int64))
        else:
            tok_counts_lag.append(np.zeros(vocab, dtype=np.int64))

    if lst.readout == "last":
        tok_counts_last_lag: list[np.ndarray] = []
        for lag in range(_N_LAGS):
            if seq_len - 1 - lag >= 0:
                xl = x_np[:, seq_len - 1 - lag]
                vl = (xl >= 0) & (xl < vocab)
                tok_counts_last_lag.append(np.bincount(xl[vl], minlength=vocab).astype(np.int64))
            else:
                tok_counts_last_lag.append(np.zeros(vocab, dtype=np.int64))
    else:
        tok_counts_last_lag = tok_counts_lag

    cs = max(1, int(chunk_size))
    req_dt = dtype if dtype is not None else torch.float32
    dev, dt = resolve_eval_device_dtype(
        device,
        req_dt,
        fallback_device=x_stream.device,
        work_size=min(n_docs, cs) * seq_len * lst.d,
    )

    if prepared is not None:
        prep = prepared
        dev = prep.device
        dt = prep.dtype
    else:
        # `slim_cache=True` uses compacted live-unit weights cleanly from `logits_only=True`
        prep = interp.prepare_listing(lst, device=dev, dtype=dt, logits_only=True)

    L = lst.n_layers
    if layers is None:
        target_layers = list(range(L))
    else:
        target_layers = sorted({int(l) for l in layers if 0 <= int(l) < L})

    # Per-(layer, kind) live masks and streaming accumulators (all kept on-device during chunk loop!)
    site_specs: list[tuple[int, str, int, torch.Tensor]] = []
    ov_head_dim: dict[int, int] = {}
    for l in target_layers:
        ly = lst.layers[l]
        ov_head_dim[l] = int(ly.head_dim)
        u_ov = ly.heads * ly.head_dim
        ov_live = torch.as_tensor(
            ly.ov[:, :, 2].any(axis=-1).reshape(u_ov), dtype=torch.bool, device=dev
        )
        site_specs.append((l, "ov", u_ov, ov_live))
        if ly.mlp.shape[0] > 0:
            u_m = int(ly.mlp.shape[0])
            m_live = torch.as_tensor(ly.mlp[:, 2].any(axis=-1), dtype=torch.bool, device=dev)
            site_specs.append((l, "mlp", u_m, m_live))

    acc_dt = torch.float32 if dev.type == "mps" else torch.float64

    sum1: dict[tuple[int, str], torch.Tensor] = {}
    sum2: dict[tuple[int, str], torch.Tensor] = {}
    max_abs: dict[tuple[int, str], torch.Tensor] = {}
    n_seen: dict[tuple[int, str], int] = {}
    fire_any_cnt: dict[tuple[int, str], torch.Tensor] = {}
    fire_lag_cnt: dict[tuple[int, str, int], torch.Tensor] = {}    # (l, kind, sgn) -> [4, U] int64 on dev
    collected_cnt: dict[tuple[int, str, int], torch.Tensor] = {}   # (l, kind, sgn) -> [U] int64 on dev
    thresholds: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    top_doc_vals: dict[tuple[int, str], torch.Tensor] = {}
    top_doc_ids: dict[tuple[int, str], torch.Tensor] = {}

    ev_units: dict[tuple[int, str, int], list[np.ndarray]] = {}
    ev_toks: dict[tuple[int, str, int], list[np.ndarray]] = {}

    for l, kind, U, _ in site_specs:
        key = (l, kind)
        sum1[key] = torch.zeros(U, dtype=acc_dt, device=dev)
        sum2[key] = torch.zeros(U, dtype=acc_dt, device=dev)
        max_abs[key] = torch.zeros(U, dtype=torch.float32, device=dev)
        n_seen[key] = 0
        fire_any_cnt[key] = torch.zeros(U, dtype=torch.int64, device=dev)
        top_doc_vals[key] = torch.zeros((U, act_cap), dtype=torch.float32, device=dev)
        top_doc_ids[key] = torch.full((U, act_cap), -1, dtype=torch.int64, device=dev)
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            fire_lag_cnt[pk] = torch.zeros((_N_LAGS, U), dtype=torch.int64, device=dev)
            collected_cnt[pk] = torch.zeros(U, dtype=torch.int64, device=dev)
            ev_units[pk] = []
            ev_toks[pk] = []

    chunk_ranges = [(s, min(n_docs, s + cs)) for s in range(0, n_docs, cs)]
    n_chunks = len(chunk_ranges)
    # Memoize up to 4 Pass-1 calibration chunks (on CPU) so `inject_fn` is called once per chunk
    cal_inj_cache: dict[tuple[int, int], dict[tuple[int, str], torch.Tensor] | None] = {}

    def _get_chunk_inject(s: int, e: int, *, cache_for_pass2: bool) -> dict[tuple[int, str], torch.Tensor] | None:
        if inject_resid is not None:
            return _slice_inject_resid(inject_resid, lst, s, e, n_docs_raw, seq_len, dev, dt)
        if inject_fn is None:
            return None
        ck = (s, e)
        if not cache_for_pass2 and ck in cal_inj_cache:
            raw_inj = cal_inj_cache.pop(ck)
        else:
            raw_inj = inject_fn(s, e)
            if cache_for_pass2:
                cal_inj_cache[ck] = (
                    {k: v.detach().to(device="cpu", copy=True) for k, v in raw_inj.items()}
                    if raw_inj is not None
                    else None
                )
        return _slice_inject_resid(
            raw_inj, lst, s, e, n_docs_raw, seq_len, dev, dt, pre_sliced=True
        )

    # Pass 1 (multi-chunk corpora): calibrate per-unit `(thr_pos, thr_neg)` across up to 4 evenly
    # spaced chunks spanning the full corpus (zero event collection, zero GPU->CPU syncs) so rare or
    # domain-specific units don't flood `ev_cap` with chunk-0 noise!
    if n_chunks >= 2 and site_specs:
        n_cal = min(4, n_chunks)
        cal_indices = sorted({int(i) for i in np.linspace(0, n_chunks - 1, n_cal)})
        cal_s1 = {
            (l, kind): torch.zeros(U, dtype=acc_dt, device=dev) for l, kind, U, _ in site_specs
        }
        cal_s2 = {
            (l, kind): torch.zeros(U, dtype=acc_dt, device=dev) for l, kind, U, _ in site_specs
        }
        cal_min = {
            (l, kind): torch.full((U,), float("inf"), dtype=torch.float32, device=dev)
            for l, kind, U, _ in site_specs
        }
        cal_max = {
            (l, kind): torch.full((U,), float("-inf"), dtype=torch.float32, device=dev)
            for l, kind, U, _ in site_specs
        }
        cal_n = {(l, kind): 0 for l, kind, _, _ in site_specs}

        for ci in cal_indices:
            s, e = chunk_ranges[ci]
            x_c = x_cpu[s:e].to(dev)
            inj_c = _get_chunk_inject(s, e, cache_for_pass2=True)
            run_c = interp.interpret(
                lst,
                x_c,
                prepared=prep,
                defer_units=False,
                return_hidden=True,
                slim_cache=True,
                inject_resid=inj_c,
            )
            del inj_c
            for l, kind, U, _ in site_specs:
                a_bt = _extract_site_activations(lst, prep, run_c, l, kind, U)
                if a_bt is None:
                    continue
                a_flat = a_bt.reshape(-1, U)
                key = (l, kind)
                cal_s1[key].add_(a_flat.sum(dim=0, dtype=acc_dt))
                cal_s2[key].add_(a_flat.square().sum(dim=0, dtype=acc_dt))
                torch.minimum(cal_min[key], a_flat.amin(dim=0), out=cal_min[key])
                torch.maximum(cal_max[key], a_flat.amax(dim=0), out=cal_max[key])
                cal_n[key] += int(a_flat.shape[0])
                del a_bt
            del run_c

        for l, kind, U, live_mask in site_specs:
            key = (l, kind)
            nc = cal_n[key]
            if nc > 0:
                mu_c = (cal_s1[key] / float(nc)).float()
                var_c = ((cal_s2[key] / float(nc)) - (cal_s1[key] / float(nc)).square()).clamp_min(0.0)
                std_c = var_c.sqrt().float()
                thresholds[key] = _compute_thresholds_from_moments(
                    mu_c, std_c, cal_min[key], cal_max[key], fire_z, live_mask
                )

    # Pass 2 (or sole pass when n_chunks == 1): full corpus moments, active docs & lag-0..3 events
    for s, e in chunk_ranges:
        Bc = e - s
        x_c = x_cpu[s:e].to(dev)
        inj_c = _get_chunk_inject(s, e, cache_for_pass2=False)
        run_c = interp.interpret(
            lst,
            x_c,
            prepared=prep,
            defer_units=False,
            return_hidden=True,
            slim_cache=True,
            inject_resid=inj_c,
        )
        del inj_c
        lag_toks_full = _build_chunk_lag_tokens(x_c, last_only=False)
        lag_toks_last = _build_chunk_lag_tokens(x_c, last_only=True) if lst.readout == "last" else None
        doc_ids_c = torch.arange(s, e, dtype=torch.int64, device=dev)

        for l, kind, U, live_mask in site_specs:
            a_bt = _extract_site_activations(lst, prep, run_c, l, kind, U)
            if a_bt is None:
                continue
            Tq = int(a_bt.shape[1])
            N_c = Bc * Tq
            a_flat = a_bt.reshape(N_c, U)
            key = (l, kind)
            last_only_site = (lst.readout == "last" and Tq == 1 and seq_len > 1)
            lag_toks_c = lag_toks_last if last_only_site else lag_toks_full
            assert lag_toks_c is not None

            # Keep running moments purely on-device (ZERO per-chunk GPU->CPU sync!)
            sum1[key].add_(a_flat.sum(dim=0, dtype=acc_dt))
            sum2[key].add_(a_flat.square().sum(dim=0, dtype=acc_dt))
            torch.maximum(max_abs[key], a_flat.abs().amax(dim=0), out=max_abs[key])
            n_seen[key] += N_c

            if key not in thresholds:
                thresholds[key] = _compute_thresholds(a_flat, fire_z, live_mask)
            thr_pos, thr_neg = thresholds[key]

            fire_pos_bt = a_bt > thr_pos.view(1, 1, U)
            fire_neg_bt = a_bt < thr_neg.view(1, 1, U)
            fire_any_bt = fire_pos_bt | fire_neg_bt
            fire_any_cnt[key].add_(fire_any_bt.sum(dim=(0, 1), dtype=torch.int64))

            # Update exact top-`act_cap` active docs per unit on device (`[U, act_cap + Bc]` topk)
            doc_fired = fire_any_bt.any(dim=1)  # [Bc, U]
            doc_peak = torch.where(
                doc_fired, a_bt.abs().amax(dim=1), torch.zeros((), device=dev, dtype=torch.float32)
            )
            cand_vals = torch.cat((top_doc_vals[key], doc_peak.T), dim=1)  # [U, act_cap + Bc]
            cand_ids = torch.cat(
                (top_doc_ids[key], doc_ids_c.unsqueeze(0).expand(U, Bc)),
                dim=1,
            )
            k_top = min(act_cap, int(cand_vals.shape[1]))
            new_vals, top_idx = torch.topk(cand_vals, k=k_top, dim=1, largest=True, sorted=True)
            new_ids = torch.gather(cand_ids, 1, top_idx)
            new_ids = torch.where(new_vals > 0.0, new_ids, torch.full_like(new_ids, -1))
            top_doc_vals[key] = new_vals
            top_doc_ids[key] = new_ids

            # Harvest sparse firing events per pole (on-device lag fire counts + strictly capped events)
            for sgn, f_bt in ((1, fire_pos_bt), (-1, fire_neg_bt)):
                pk = (l, kind, sgn)
                # Exact total firing count at each lag valid range (`t >= lag`) via single per_t reduction
                if last_only_site:
                    c_all = f_bt.sum(dim=(0, 1), dtype=torch.int64)
                    for lag in range(_N_LAGS):
                        if seq_len - 1 - lag >= 0:
                            fire_lag_cnt[pk][lag].add_(c_all)
                else:
                    per_t = f_bt.sum(dim=0, dtype=torch.int64)  # [Tq, U]
                    tot_u = per_t.sum(dim=0)                    # [U]
                    fire_lag_cnt[pk][0].add_(tot_u)
                    if Tq > 1:
                        rem_u = tot_u
                        for lag in range(1, min(_N_LAGS, Tq)):
                            rem_u = rem_u - per_t[lag - 1]
                            fire_lag_cnt[pk][lag].add_(rem_u)

                rem = (ev_cap - collected_cnt[pk]).clamp_min(0)
                need_more = rem > 0
                f_collect = f_bt.reshape(N_c, U) & need_more.unsqueeze(0)
                nz = f_collect.nonzero(as_tuple=False)  # [K, 2] -> (pos_i, u)
                if nz.numel() == 0:
                    continue
                pos_idx = nz[:, 0]
                u_idx = nz[:, 1]
                # Enforce strict per-unit cap `ev_cap` even within a single chunk
                chunk_cnts = torch.bincount(u_idx, minlength=U)
                if bool((chunk_cnts > rem).any().item()):
                    order_u = torch.argsort(u_idx, stable=True)
                    u_s = u_idx.index_select(0, order_u)
                    p_s = pos_idx.index_select(0, order_u)
                    starts = torch.cumsum(chunk_cnts, dim=0) - chunk_cnts
                    ranks = torch.arange(int(u_s.numel()), device=dev, dtype=torch.int64) - starts.index_select(0, u_s)
                    keep_ev = ranks < rem.index_select(0, u_s)
                    u_idx = u_s[keep_ev]
                    pos_idx = p_s[keep_ev]
                    if u_idx.numel() == 0:
                        continue
                # Update per-unit collected counts on device
                collected_cnt[pk].scatter_add_(
                    0, u_idx, torch.ones_like(u_idx, dtype=torch.int64)
                )
                toks_ev = lag_toks_c[:, pos_idx]  # [4, K]
                ev_units[pk].append(u_idx.to(torch.int32).cpu().numpy())
                ev_toks[pk].append(toks_ev.to(torch.int32).cpu().numpy())
                # Periodically compact fragment lists so 16k+ doc streams stay flat in RAM
                if len(ev_units[pk]) >= 64:
                    ev_units[pk] = [np.concatenate(ev_units[pk], axis=0)]
                    ev_toks[pk] = [np.concatenate(ev_toks[pk], axis=1)]

            del a_bt

        del run_c

    ov_mean: dict[int, np.ndarray] = {}
    ov_std: dict[int, np.ndarray] = {}
    ov_max_abs: dict[int, np.ndarray] = {}
    ov_fire_rate: dict[int, np.ndarray] = {}
    mlp_mean: dict[int, np.ndarray] = {}
    mlp_std: dict[int, np.ndarray] = {}
    mlp_max_abs: dict[int, np.ndarray] = {}
    mlp_fire_rate: dict[int, np.ndarray] = {}
    lag_triggers: dict[tuple[int, str, int, int, int], list[tuple[int, float, float]]] = {}
    ngram_triggers: dict[
        tuple[int, str, int, int, tuple[int, ...]], list[tuple[tuple[int, ...], float, float]]
    ] = {}
    unit_active_docs: dict[tuple[int, str, int], np.ndarray] = {}

    v_stride = max(1, vocab)
    min_req = max(1, int(min_fire_count))
    top_k_ng = max(0, int(top_k_ngrams))
    corpus_ngram_cache: dict[tuple[bool, tuple[int, ...]], tuple[np.ndarray, np.ndarray, bool]] = {}

    def _get_corpus_ngram_table(
        last_only_flag: bool, pat: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        ck = (last_only_flag, pat)
        tbl = corpus_ngram_cache.get(ck)
        if tbl is None:
            tbl = _build_corpus_ngram_table(x_np, pat, vocab, last_only_flag)
            corpus_ngram_cache[ck] = tbl
        return tbl

    # Single transfer of all per-site on-device accumulators after the chunk loop
    for l, kind, U, _ in site_specs:
        key = (l, kind)
        ns = max(1, n_seen[key])
        s1_np = sum1[key].cpu().numpy().astype(np.float64, copy=False)
        s2_np = sum2[key].cpu().numpy().astype(np.float64, copy=False)
        ma_np = max_abs[key].cpu().numpy().astype(np.float32, copy=False)
        fa_np = fire_any_cnt[key].cpu().numpy().astype(np.int64, copy=False)

        mu_np = (s1_np / ns).astype(np.float32)
        var_np = np.maximum(0.0, (s2_np / ns) - (s1_np / ns) ** 2)
        std_np = np.sqrt(var_np).astype(np.float32)
        fr_np = (fa_np.astype(np.float64) / ns).astype(np.float32)

        if kind == "ov":
            ov_mean[l] = mu_np
            ov_std[l] = std_np
            ov_max_abs[l] = ma_np
            ov_fire_rate[l] = fr_np
        else:
            mlp_mean[l] = mu_np
            mlp_std[l] = std_np
            mlp_max_abs[l] = ma_np
            mlp_fire_rate[l] = fr_np

        # Store compact int32 active doc indices per unit (filtering sentinel -1)
        ids_np = top_doc_ids[key].cpu().numpy()
        vals_np = top_doc_vals[key].cpu().numpy()
        for u in range(U):
            valid_d = (ids_np[u] >= 0) & (vals_np[u] > 0.0)
            if valid_d.any():
                unit_active_docs[(l, kind, u)] = ids_np[u, valid_d][:act_cap].astype(np.int32, copy=True)

        # Vectorized lag-trigger aggregation via packed `(u * V + tok)` sorting
        is_last_only_site = (lst.readout == "last" and n_seen[key] == n_docs and seq_len > 1)
        tc_lags = tok_counts_last_lag if is_last_only_site else tok_counts_lag
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            u_frags = ev_units.pop(pk, None)
            t_frags = ev_toks.pop(pk, None)
            fire_lag_t = fire_lag_cnt.pop(pk, None)
            if not u_frags or not t_frags or fire_lag_t is None:
                continue
            u_all = np.concatenate(u_frags, axis=0).astype(np.int64, copy=False)
            t_all = np.concatenate(t_frags, axis=1).astype(np.int64, copy=False)  # [4, E]
            del u_frags, t_frags
            n_fire_lag = fire_lag_t.cpu().numpy()  # [4, U]
            del fire_lag_t

            # Presort ONCE per `(l, kind, sgn)` by `u_all` and precompute unit slice offsets
            ord_u = np.argsort(u_all, kind="quicksort")
            u_all = u_all[ord_u]
            t_all = t_all[:, ord_u]
            del ord_u

            u_cnts = np.bincount(u_all, minlength=U)
            u_offs = np.empty(U + 1, dtype=np.int64)
            u_offs[0] = 0
            np.cumsum(u_cnts, out=u_offs[1:])

            valid_lags = [(t_all[lag] >= 0) & (t_all[lag] < vocab) for lag in range(_N_LAGS)]

            for lag in range(_N_LAGS):
                t_lag = t_all[lag]
                valid = valid_lags[lag]
                if not valid.any():
                    continue
                u_v = u_all[valid]
                t_v = t_lag[valid]
                n_kept_u = np.bincount(u_v, minlength=U).astype(np.float64)

                packed = u_v * v_stride + t_v
                uniq_k, cnts = np.unique(packed, return_counts=True)
                u_k = uniq_k // v_stride
                t_k = uniq_k % v_stride

                # Scale exact Bayes joint count when a frequent unit hit `ev_cap`
                scale_u = n_fire_lag[lag, u_k].astype(np.float64) / np.maximum(n_kept_u[u_k], 1.0)
                est_joint = cnts.astype(np.float64) * scale_u
                keep = est_joint >= float(min_req)
                if not keep.any():
                    continue

                u_k = u_k[keep]
                t_k = t_k[keep]
                cnts_k = cnts[keep].astype(np.float64)
                est_joint_k = est_joint[keep]

                recall_k = np.minimum(1.0, cnts_k / np.maximum(n_kept_u[u_k], 1.0))
                denom_tok = np.maximum(tc_lags[lag][t_k].astype(np.float64), 1.0)
                prec_k = np.minimum(1.0, est_joint_k / denom_tok)
                f1_k = (2.0 * prec_k * recall_k) / np.maximum(prec_k + recall_k, 1e-12)

                order = np.lexsort((-f1_k, u_k))
                u_s = u_k[order]
                t_s = t_k[order]
                p_s = prec_k[order]
                r_s = recall_k[order]

                splits = np.flatnonzero(np.diff(u_s)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [u_s.size]))
                for st_i, en_i in zip(starts.tolist(), ends.tolist()):
                    u_id = int(u_s[st_i])
                    en_cap = min(en_i, st_i + top_k_toks)
                    lag_triggers[(l, kind, u_id, sgn, lag)] = [
                        (int(t_s[idx]), float(p_s[idx]), float(r_s[idx]))
                        for idx in range(st_i, en_cap)
                    ]

            if mine_ngrams and top_k_ng > 0:
                min_req_f = float(min_req)
                active_units = np.flatnonzero(u_cnts).tolist()
                for pat in _NGRAM_PATTERNS:
                    max_lag = max(pat)
                    if max_lag >= seq_len:
                        continue
                    k_pat = len(pat)
                    valid_ng = valid_lags[pat[0]]
                    for lag in pat[1:]:
                        valid_ng = valid_ng & valid_lags[lag]
                    if not valid_ng.any():
                        continue

                    corp_keys, corp_cnts, is_int64 = _get_corpus_ngram_table(is_last_only_site, pat)
                    if corp_keys.size == 0:
                        continue

                    pat_all, is_int64_ev = _pack_ngram_cols([t_all[lag] for lag in pat], v_stride)
                    assert is_int64_ev == is_int64
                    all_valid_ng = bool(valid_ng.all())
                    n_fire_pat = n_fire_lag[max_lag]

                    cand_u: list[np.ndarray] = []
                    cand_p: list[np.ndarray] = []
                    cand_cnt: list[np.ndarray] = []
                    cand_est: list[np.ndarray] = []
                    cand_nkept: list[np.ndarray] = []

                    # Per-unit in-place sort on small `<= ev_cap` slices (avoids global lexsort)
                    for u in active_units:
                        n_fire_u = float(n_fire_pat[u])
                        if n_fire_u < min_req_f:
                            continue
                        a = int(u_offs[u])
                        b = int(u_offs[u + 1])
                        if all_valid_ng:
                            p_u = pat_all[a:b]
                        else:
                            p_u = pat_all[a:b][valid_ng[a:b]]
                        n_kept = p_u.size
                        if n_kept == 0:
                            continue

                        scale_u = n_fire_u / float(n_kept)
                        if n_kept == 1:
                            if scale_u < min_req_f:
                                continue
                            uniq_p = p_u
                            cnts_u = np.ones(1, dtype=np.int64)
                        else:
                            p_u.sort()
                            if scale_u < min_req_f:
                                # Count == 1 cannot satisfy `cnt * scale_u >= min_req`; inspect only duplicate runs
                                eq = p_u[1:] == p_u[:-1]
                                if not eq.any():
                                    continue
                                idx_eq = np.flatnonzero(eq)
                                if idx_eq.size == 1:
                                    i0 = int(idx_eq[0])
                                    uniq_p = p_u[i0 : i0 + 1]
                                    cnts_u = np.array([2], dtype=np.int64)
                                else:
                                    gaps = np.flatnonzero(np.diff(idx_eq) > 1) + 1
                                    if gaps.size == 0:
                                        i0 = int(idx_eq[0])
                                        uniq_p = p_u[i0 : i0 + 1]
                                        cnts_u = np.array([idx_eq.size + 1], dtype=np.int64)
                                    else:
                                        rs = np.empty(gaps.size + 1, dtype=np.int64)
                                        rs[0] = 0
                                        rs[1:] = gaps
                                        re = np.empty(gaps.size + 1, dtype=np.int64)
                                        re[:-1] = gaps
                                        re[-1] = idx_eq.size
                                        uniq_p = p_u[idx_eq[rs]]
                                        cnts_u = (re - rs) + 1
                            else:
                                splits_u = np.flatnonzero(p_u[1:] != p_u[:-1]) + 1
                                if splits_u.size == 0:
                                    uniq_p = p_u[:1]
                                    cnts_u = np.array([n_kept], dtype=np.int64)
                                else:
                                    run_starts = np.empty(splits_u.size + 1, dtype=np.int64)
                                    run_starts[0] = 0
                                    run_starts[1:] = splits_u
                                    run_ends = np.empty(splits_u.size + 1, dtype=np.int64)
                                    run_ends[:-1] = splits_u
                                    run_ends[-1] = n_kept
                                    uniq_p = p_u[run_starts]
                                    cnts_u = run_ends - run_starts

                        est_joint_u = cnts_u.astype(np.float64) * scale_u
                        keep_cnt = est_joint_u >= min_req_f
                        if not keep_cnt.any():
                            continue

                        kept_p = uniq_p[keep_cnt]
                        m = kept_p.size
                        cand_u.append(np.full(m, u, dtype=np.int64))
                        cand_p.append(kept_p)
                        cand_cnt.append(cnts_u[keep_cnt].astype(np.float64))
                        cand_est.append(est_joint_u[keep_cnt])
                        cand_nkept.append(np.full(m, float(n_kept), dtype=np.float64))

                    if not cand_p:
                        continue

                    u_k = np.concatenate(cand_u)
                    pat_k = np.concatenate(cand_p)
                    cnts_k = np.concatenate(cand_cnt)
                    est_joint_k = np.concatenate(cand_est)
                    n_kept_k = np.concatenate(cand_nkept)

                    # Single batched vectorized corpus lookup across all surviving `(u, pat)` pairs
                    pos = np.searchsorted(corp_keys, pat_k)
                    in_bounds = pos < corp_keys.size
                    matched = np.zeros(pat_k.size, dtype=bool)
                    matched[in_bounds] = corp_keys[pos[in_bounds]] == pat_k[in_bounds]
                    denom_pat = np.ones(pat_k.size, dtype=np.float64)
                    denom_pat[matched] = np.maximum(corp_cnts[pos[matched]].astype(np.float64), 1.0)

                    recall_k = np.minimum(1.0, cnts_k / n_kept_k)
                    prec_k = np.minimum(1.0, est_joint_k / denom_pat)
                    keep_pr = (prec_k >= 0.20) | (recall_k >= 0.12)
                    if not keep_pr.any():
                        continue

                    u_k = u_k[keep_pr]
                    pat_k = pat_k[keep_pr]
                    prec_k = prec_k[keep_pr]
                    recall_k = recall_k[keep_pr]
                    f1_k = (2.0 * prec_k * recall_k) / np.maximum(prec_k + recall_k, 1e-12)

                    order_ng = np.lexsort((-f1_k, u_k))
                    u_s2 = u_k[order_ng]
                    p_s2 = pat_k[order_ng]
                    pr_s2 = prec_k[order_ng]
                    rc_s2 = recall_k[order_ng]

                    splits = np.flatnonzero(np.diff(u_s2)) + 1
                    starts = np.concatenate(([0], splits))
                    ends = np.concatenate((splits, [u_s2.size]))
                    for st_i, en_i in zip(starts.tolist(), ends.tolist()):
                        u_id = int(u_s2[st_i])
                        en_cap = min(en_i, st_i + top_k_ng)
                        tok_tuples = _unpack_ngram_slice(p_s2[st_i:en_cap], k_pat, v_stride, is_int64)
                        ngram_triggers[(l, kind, u_id, sgn, pat)] = [
                            (tok_tuples[idx - st_i], float(pr_s2[idx]), float(rc_s2[idx]))
                            for idx in range(st_i, en_cap)
                        ]

            del u_all, t_all, u_cnts, u_offs, valid_lags

    return StreamCorpusStats(
        n_docs=n_docs,
        seq_len=seq_len,
        n_tokens=n_tokens,
        vocab=vocab,
        tok_counts=tok_counts,
        ov_mean=ov_mean,
        ov_std=ov_std,
        ov_max_abs=ov_max_abs,
        ov_fire_rate=ov_fire_rate,
        mlp_mean=mlp_mean,
        mlp_std=mlp_std,
        mlp_max_abs=mlp_max_abs,
        mlp_fire_rate=mlp_fire_rate,
        lag_triggers=lag_triggers,
        ngram_triggers=ngram_triggers,
        unit_active_docs=unit_active_docs,
        ov_head_dim=ov_head_dim,
    )


def merge_stream_stats(
    base: StreamCorpusStats,
    updated: StreamCorpusStats,
) -> StreamCorpusStats:
    """Merge re-mined layer stats from `updated` into `base` without mutating either.

    Any layer present in `updated` replaces all per-layer moments, active docs, lag triggers,
    and n-gram triggers for that layer in `base`; all other layers from `base` are preserved.
    """
    updated_layers: set[int] = (
        set(updated.ov_mean)
        | set(updated.ov_std)
        | set(updated.ov_max_abs)
        | set(updated.ov_fire_rate)
        | set(updated.mlp_mean)
        | set(updated.mlp_std)
        | set(updated.mlp_max_abs)
        | set(updated.mlp_fire_rate)
        | set(updated.ov_head_dim)
        | {k[0] for k in updated.lag_triggers}
        | {k[0] for k in updated.ngram_triggers}
        | {k[0] for k in updated.unit_active_docs}
    )

    def _merge_layer_dict(
        b: dict[int, np.ndarray], u: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        out = {l: v for l, v in b.items() if l not in updated_layers}
        out.update(u)
        return out

    ov_head_dim = {l: v for l, v in base.ov_head_dim.items() if l not in updated_layers}
    ov_head_dim.update(updated.ov_head_dim)

    lag_triggers = {k: v for k, v in base.lag_triggers.items() if k[0] not in updated_layers}
    lag_triggers.update(updated.lag_triggers)

    ngram_triggers = {k: v for k, v in base.ngram_triggers.items() if k[0] not in updated_layers}
    ngram_triggers.update(updated.ngram_triggers)

    unit_active_docs = {
        k: v for k, v in base.unit_active_docs.items() if k[0] not in updated_layers
    }
    unit_active_docs.update(updated.unit_active_docs)

    meta_src = updated if (base.n_tokens == 0 and updated.n_tokens > 0) else base

    return StreamCorpusStats(
        n_docs=meta_src.n_docs,
        seq_len=meta_src.seq_len,
        n_tokens=meta_src.n_tokens,
        vocab=meta_src.vocab,
        tok_counts=meta_src.tok_counts,
        ov_mean=_merge_layer_dict(base.ov_mean, updated.ov_mean),
        ov_std=_merge_layer_dict(base.ov_std, updated.ov_std),
        ov_max_abs=_merge_layer_dict(base.ov_max_abs, updated.ov_max_abs),
        ov_fire_rate=_merge_layer_dict(base.ov_fire_rate, updated.ov_fire_rate),
        mlp_mean=_merge_layer_dict(base.mlp_mean, updated.mlp_mean),
        mlp_std=_merge_layer_dict(base.mlp_std, updated.mlp_std),
        mlp_max_abs=_merge_layer_dict(base.mlp_max_abs, updated.mlp_max_abs),
        mlp_fire_rate=_merge_layer_dict(base.mlp_fire_rate, updated.mlp_fire_rate),
        lag_triggers=lag_triggers,
        ngram_triggers=ngram_triggers,
        unit_active_docs=unit_active_docs,
        ov_head_dim=ov_head_dim,
    )


def build_stratified_batch(
    x_stream: torch.Tensor,
    stats: StreamCorpusStats,
    layer: int,
    *,
    max_docs: int = 64,
    seed: int = 0,
) -> torch.Tensor | None:
    """Build a balanced `[<=max_docs, T]` batch pairing rare-unit docs in `layer` with uniform docs.

    Distributes rare-unit documents symmetrically across the train (`[:vs]`) and held-out (`[vs:]`)
    halves so sparse units appear in both splits without train/val distribution skew.
    """
    n_docs = int(x_stream.shape[0])
    if n_docs == 0 or max_docs <= 0:
        return None
    if n_docs <= max_docs:
        return x_stream.clone()

    rng = np.random.default_rng(seed)
    n_tr = max_docs // 2
    n_va = max_docs - n_tr
    rare_tr_cap = n_tr // 2
    rare_va_cap = n_va // 2

    # Collect active units in `layer`, sorted rarest-first (`fire_rate > 0`)
    unit_entries: list[tuple[float, str, int]] = []
    if layer in stats.ov_fire_rate:
        fr_ov = stats.ov_fire_rate[layer]
        for u in range(int(fr_ov.shape[0])):
            if (layer, "ov", u) in stats.unit_active_docs and float(fr_ov[u]) > 0.0:
                unit_entries.append((float(fr_ov[u]), "ov", u))
    if layer in stats.mlp_fire_rate:
        fr_m = stats.mlp_fire_rate[layer]
        for u in range(int(fr_m.shape[0])):
            if (layer, "mlp", u) in stats.unit_active_docs and float(fr_m[u]) > 0.0:
                unit_entries.append((float(fr_m[u]), "mlp", u))
    unit_entries.sort(key=lambda z: z[0])

    tr_docs: list[int] = []
    va_docs: list[int] = []
    used: set[int] = set()

    for _, kind, u in unit_entries:
        if len(tr_docs) >= rare_tr_cap and len(va_docs) >= rare_va_cap:
            break
        docs_u = stats.unit_active_docs[(layer, kind, u)]
        avail = [int(d) for d in docs_u.tolist() if 0 <= int(d) < n_docs and int(d) not in used]
        if not avail:
            continue
        if len(avail) >= 2 and len(tr_docs) < rare_tr_cap and len(va_docs) < rare_va_cap:
            tr_docs.append(avail[0])
            va_docs.append(avail[1])
            used.add(avail[0])
            used.add(avail[1])
        elif len(tr_docs) < rare_tr_cap and (len(tr_docs) <= len(va_docs) or len(va_docs) >= rare_va_cap):
            tr_docs.append(avail[0])
            used.add(avail[0])
        elif len(va_docs) < rare_va_cap:
            va_docs.append(avail[0])
            used.add(avail[0])

    # Fill remaining slots uniformly from unselected documents
    need_tr = n_tr - len(tr_docs)
    need_va = n_va - len(va_docs)
    need_tot = need_tr + need_va
    if need_tot > 0:
        avail_all = np.array([d for d in range(n_docs) if d not in used], dtype=np.int64)
        pick = rng.choice(avail_all, size=min(need_tot, avail_all.size), replace=False).tolist()
        tr_docs.extend(pick[:need_tr])
        va_docs.extend(pick[need_tr : need_tr + need_va])

    rng.shuffle(tr_docs)
    rng.shuffle(va_docs)
    idx = torch.as_tensor(tr_docs + va_docs, dtype=torch.long, device=x_stream.device)
    return x_stream.index_select(0, idx)


def build_rare_unit_batches(
    x_stream: torch.Tensor,
    stats: StreamCorpusStats,
    layer: int,
    *,
    max_fire_rate: float = 0.015,
    min_fire_rate: float = 0.0,
    batch_docs: int = 64,
    max_batches: int = 4,
    seed: int = 0,
    excluded_units: set[str] | None = None,
) -> list[tuple[list[str], torch.Tensor]]:
    """Pack rare OV & MLP units in `layer` into up to `max_batches` train/val-balanced stratified batches.

    Finds live rare units with `min_fire_rate < fire_rate <= max_fire_rate` having at least 2 active
    documents in `stats.unit_active_docs` (skipping any unit names in `excluded_units`), greedily packs
    them rarest-first placing half of each unit's selected active docs in `[:vs]` train and half in
    `[vs:]` held-out val, and fills remaining slots uniformly from `x_stream`.
    Returns `[(unit_names_covered, x_batch), ...]`.
    """
    n_docs = int(x_stream.shape[0])
    if n_docs < 2 or batch_docs < 2 or max_batches <= 0:
        return []

    eff_batch = min(int(batch_docs), n_docs)
    vs = eff_batch // 2
    n_va = eff_batch - vs
    if vs < 1 or n_va < 1:
        return []

    head_dim = int(stats.ov_head_dim.get(layer, 0))
    rare_units: list[tuple[float, str, list[int]]] = []

    if layer in stats.ov_fire_rate:
        fr_ov = stats.ov_fire_rate[layer]
        ma_ov = stats.ov_max_abs.get(layer)
        for u in range(int(fr_ov.shape[0])):
            if ma_ov is not None and u < int(ma_ov.shape[0]) and float(ma_ov[u]) <= 1e-6:
                continue
            fr = float(fr_ov[u])
            if not (min_fire_rate < fr <= max_fire_rate):
                continue
            docs_raw = stats.unit_active_docs.get((layer, "ov", u))
            if docs_raw is None:
                continue
            docs_u = list(dict.fromkeys(int(d) for d in docs_raw.tolist() if 0 <= int(d) < n_docs))
            if len(docs_u) < 2:
                continue
            if head_dim > 0:
                h_i, c_i = divmod(u, head_dim)
                uname = f"L{layer} OV {h_i}.{c_i}"
            else:
                uname = f"L{layer} OV {u}"
            if excluded_units and uname in excluded_units:
                continue
            rare_units.append((fr, uname, docs_u))

    if layer in stats.mlp_fire_rate:
        fr_m = stats.mlp_fire_rate[layer]
        ma_m = stats.mlp_max_abs.get(layer)
        for u in range(int(fr_m.shape[0])):
            if ma_m is not None and u < int(ma_m.shape[0]) and float(ma_m[u]) <= 1e-6:
                continue
            fr = float(fr_m[u])
            if not (min_fire_rate < fr <= max_fire_rate):
                continue
            docs_raw = stats.unit_active_docs.get((layer, "mlp", u))
            if docs_raw is None:
                continue
            docs_u = list(dict.fromkeys(int(d) for d in docs_raw.tolist() if 0 <= int(d) < n_docs))
            if len(docs_u) < 2:
                continue
            uname = f"L{layer} MLP {u}"
            if excluded_units and uname in excluded_units:
                continue
            rare_units.append((fr, uname, docs_u))

    if not rare_units:
        return []

    rare_units.sort(key=lambda z: (z[0], z[1]))

    bg_tr = min(vs - 1, max(1, vs // 4)) if vs >= 2 else 0
    bg_va = min(n_va - 1, max(1, n_va // 4)) if n_va >= 2 else 0
    rare_tr_cap = max(1, vs - bg_tr)
    rare_va_cap = max(1, n_va - bg_va)

    remaining = list(rare_units)
    batches: list[tuple[list[str], torch.Tensor]] = []

    for b_idx in range(int(max_batches)):
        if not remaining:
            break
        rng = np.random.default_rng(int(seed) + b_idx)
        tr_docs: list[int] = []
        va_docs: list[int] = []
        tr_set: set[int] = set()
        va_set: set[int] = set()
        used: set[int] = set()
        covered: list[str] = []
        next_remaining: list[tuple[float, str, list[int]]] = []

        per_half_cap = 2 if len(remaining) > 6 else 4

        for entry in remaining:
            fr, uname, docs_u = entry
            in_tr = sum(1 for d in docs_u if d in tr_set)
            in_va = sum(1 for d in docs_u if d in va_set)
            if in_tr >= 1 and in_va >= 1:
                covered.append(uname)
                continue

            avail = [d for d in docs_u if d not in used]
            need_tr_u = max(0, 1 - in_tr)
            need_va_u = max(0, 1 - in_va)
            rem_tr = rare_tr_cap - len(tr_docs)
            rem_va = rare_va_cap - len(va_docs)
            if len(avail) < (need_tr_u + need_va_u) or rem_tr < need_tr_u or rem_va < need_va_u:
                next_remaining.append(entry)
                continue

            # Place half of this unit's selected active docs in `[:vs]` and half in `[vs:]`
            max_pairs = min(
                per_half_cap,
                len(avail) // 2 if (need_tr_u == 1 and need_va_u == 1) else max(need_tr_u, need_va_u),
                rem_tr,
                rem_va,
            )
            add_tr = max(need_tr_u, max_pairs) if need_tr_u > 0 else 0
            add_va = max(need_va_u, max_pairs) if need_va_u > 0 else 0
            while add_tr + add_va > len(avail) or add_tr > rem_tr or add_va > rem_va:
                if add_tr > need_tr_u and add_tr >= add_va:
                    add_tr -= 1
                elif add_va > need_va_u:
                    add_va -= 1
                else:
                    break
            if add_tr < need_tr_u or add_va < need_va_u or (add_tr + add_va) > len(avail):
                next_remaining.append(entry)
                continue

            # Interleave strongest-firing docs across train and val halves (even -> train, odd -> val)
            picked_tr: list[int] = []
            picked_va: list[int] = []
            for d in avail:
                if len(picked_tr) < add_tr and (len(picked_tr) <= len(picked_va) or len(picked_va) >= add_va):
                    picked_tr.append(d)
                elif len(picked_va) < add_va:
                    picked_va.append(d)
                if len(picked_tr) >= add_tr and len(picked_va) >= add_va:
                    break

            for d in picked_tr:
                tr_docs.append(d)
                tr_set.add(d)
                used.add(d)
            for d in picked_va:
                va_docs.append(d)
                va_set.add(d)
                used.add(d)
            covered.append(uname)

        if not covered:
            break

        need_tr = vs - len(tr_docs)
        need_va = n_va - len(va_docs)
        need_tot = need_tr + need_va
        if need_tot > 0:
            avail_all = np.array([d for d in range(n_docs) if d not in used], dtype=np.int64)
            pick = rng.choice(avail_all, size=min(need_tot, avail_all.size), replace=False).tolist()
            tr_docs.extend(pick[:need_tr])
            va_docs.extend(pick[need_tr : need_tr + need_va])

        rng.shuffle(tr_docs)
        rng.shuffle(va_docs)
        idx = torch.as_tensor(tr_docs + va_docs, dtype=torch.long, device=x_stream.device)
        batches.append((covered, x_stream.index_select(0, idx)))
        remaining = next_remaining

    return batches
