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
        if v.ndim == 3:
            b0 = int(v.shape[0])
            if b0 == 1 or (pre_sliced and b0 == Bc):
                t = v
            elif (b0 >= e and (s != 0 or e != b0)) or b0 == n_docs_raw:
                t = v[s:e]
            else:
                t = v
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
    if x_stream.is_floating_point() or x_stream.dtype == torch.bool:
        raise ValueError(
            f"x_stream must contain integer token IDs for discrete streaming mining, got dtype={x_stream.dtype}"
        )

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
    elem_bytes = torch.empty((), dtype=dt).element_size()
    mlp_cache_bytes = L * min(n_docs, cs) * seq_len * lst.mlp_dim * elem_bytes
    mlp_budget = (1024 * 1024 * 1024) if dev.type == "cuda" else (256 * 1024 * 1024)
    use_keep_mlp = (lst.mlp_dim > 0) and (mlp_cache_bytes <= mlp_budget)

    sum1: dict[tuple[int, str], torch.Tensor] = {}
    sum2: dict[tuple[int, str], torch.Tensor] = {}
    shift: dict[tuple[int, str], torch.Tensor | None] = {}
    max_abs: dict[tuple[int, str], torch.Tensor] = {}
    n_seen: dict[tuple[int, str], int] = {}
    fire_any_cnt: dict[tuple[int, str], torch.Tensor] = {}
    fire_lag_cnt: dict[tuple[int, str, int], torch.Tensor] = {}    # (l, kind, sgn) -> [4, U] int64 on dev
    thresholds: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    top_doc_vals: dict[tuple[int, str], torch.Tensor] = {}
    top_doc_ids: dict[tuple[int, str], torch.Tensor] = {}

    # Assign every `(l, kind, sgn)` pole a contiguous global column range inside its `Tq` group
    # (`False` = full sequence `Tq == seq_len`, `True` = last-only `Tq == 1` when `readout == "last"`).
    pole_group: dict[tuple[int, str], bool] = {}
    pole_range: dict[tuple[int, str, int], tuple[int, int]] = {}
    grp_U: dict[bool, int] = {False: 0, True: 0}
    grp_site_order: dict[bool, list[tuple[int, str, int]]] = {False: [], True: []}

    for l, kind, U, _ in site_specs:
        key = (l, kind)
        sum1[key] = torch.zeros(U, dtype=acc_dt, device=dev)
        sum2[key] = torch.zeros(U, dtype=acc_dt, device=dev)
        shift[key] = None
        max_abs[key] = torch.zeros(U, dtype=torch.float32, device=dev)
        n_seen[key] = 0
        fire_any_cnt[key] = torch.zeros(U, dtype=torch.int64, device=dev)
        top_doc_vals[key] = torch.zeros((U, act_cap), dtype=torch.float32, device=dev)
        top_doc_ids[key] = torch.full((U, act_cap), -1, dtype=torch.int64, device=dev)
        is_last_grp = bool(lst.readout == "last" and l == L - 1 and seq_len > 1)
        pole_group[key] = is_last_grp
        grp_site_order[is_last_grp].append((l, kind, U))
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            fire_lag_cnt[pk] = torch.zeros((_N_LAGS, U), dtype=torch.int64, device=dev)
            g0 = grp_U[is_last_grp]
            g1 = g0 + U
            pole_range[pk] = (g0, g1)
            grp_U[is_last_grp] = g1

    # Partition each `Tq` group's sites into memory-bounded bool batches (typically 1 batch/chunk)
    # so `f_buf.nonzero()` executes ONCE per chunk instead of 2 * len(site_specs) times per chunk.
    max_bool_bytes = (384 * 1024 * 1024) if dev.type == "cuda" else (64 * 1024 * 1024)
    batch_start_meta: dict[tuple[int, str], tuple[bool, int, int]] = {}
    batch_end_meta: dict[tuple[int, str], tuple[bool, int, int]] = {}
    for grp_flag in (False, True):
        sites_g = grp_site_order[grp_flag]
        if not sites_g:
            continue
        max_nc_g = max(1, min(n_docs, cs) * (1 if grp_flag else seq_len))
        max_cols_g = max(1, max_bool_bytes // max_nc_g)
        b_start_site: tuple[int, str] | None = None
        b0 = 0
        cur_cols = 0
        prev_site: tuple[int, str] | None = None
        for l_s, kind_s, u_s in sites_g:
            cols_s = 2 * u_s
            if b_start_site is not None and (cur_cols + cols_s) > max_cols_g:
                assert prev_site is not None
                b1 = b0 + cur_cols
                batch_start_meta[b_start_site] = (grp_flag, b0, b1)
                batch_end_meta[prev_site] = (grp_flag, b0, b1)
                b_start_site = (l_s, kind_s)
                b0 = b1
                cur_cols = cols_s
            else:
                if b_start_site is None:
                    b_start_site = (l_s, kind_s)
                cur_cols += cols_s
            prev_site = (l_s, kind_s)
        if b_start_site is not None:
            assert prev_site is not None
            b1 = b0 + cur_cols
            batch_start_meta[b_start_site] = (grp_flag, b0, b1)
            batch_end_meta[prev_site] = (grp_flag, b0, b1)

    pos_dt = torch.int32 if (n_docs * seq_len < (1 << 31)) else torch.int64
    collected_grp: dict[bool, torch.Tensor] = {
        gf: torch.zeros(grp_U[gf], dtype=torch.int64, device=dev) for gf in (False, True)
    }
    gpu_ev_g: dict[bool, list[torch.Tensor]] = {False: [], True: []}
    gpu_ev_pos: dict[bool, list[torch.Tensor]] = {False: [], True: []}
    gpu_ev_cnt: dict[bool, int] = {False: 0, True: 0}
    cpu_ev_g: dict[bool, list[np.ndarray]] = {False: [], True: []}
    cpu_ev_pos: dict[bool, list[np.ndarray]] = {False: [], True: []}
    _GPU_EV_FLUSH_CAP = 16_000_000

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
        cal_shift: dict[tuple[int, str], torch.Tensor | None] = {
            (l, kind): None for l, kind, _, _ in site_specs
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
                keep_mlp=use_keep_mlp,
                inject_resid=inj_c,
            )
            del inj_c
            for l, kind, U, _ in site_specs:
                a_bt = _extract_site_activations(lst, prep, run_c, l, kind, U)
                run_c.layers[l].pop(kind, None)
                if a_bt is None:
                    continue
                a_flat = a_bt.reshape(-1, U)
                key = (l, kind)
                if a_flat.shape[0] > 0:
                    sh_c = cal_shift[key]
                    if sh_c is None:
                        sh_c = a_flat.mean(dim=0, dtype=acc_dt)
                        cal_shift[key] = sh_c
                    diff_c = a_flat.to(acc_dt) - sh_c
                    cal_s1[key].add_(diff_c.sum(dim=0))
                    cal_s2[key].add_(diff_c.square().sum(dim=0))
                    torch.minimum(cal_min[key], a_flat.amin(dim=0), out=cal_min[key])
                    torch.maximum(cal_max[key], a_flat.amax(dim=0), out=cal_max[key])
                    cal_n[key] += int(a_flat.shape[0])
                del a_bt
            del run_c

        for l, kind, U, live_mask in site_specs:
            key = (l, kind)
            nc = cal_n[key]
            if nc > 0:
                sh_c = cal_shift[key]
                assert sh_c is not None
                mean_diff_c = cal_s1[key] / float(nc)
                mu_c = (sh_c + mean_diff_c).float()
                var_c = ((cal_s2[key] / float(nc)) - mean_diff_c.square()).clamp_min(0.0)
                std_c = var_c.sqrt().float()
                thresholds[key] = _compute_thresholds_from_moments(
                    mu_c, std_c, cal_min[key], cal_max[key], fire_z, live_mask
                )

    # Pass 2 (or sole pass when n_chunks == 1): full corpus moments, active docs & batched GPU events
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
            keep_mlp=use_keep_mlp,
            inject_resid=inj_c,
        )
        del inj_c
        doc_ids_c = torch.arange(s, e, dtype=torch.int64, device=dev)
        active_buf: dict[bool, tuple[int, int, int, torch.Tensor]] = {}

        for l, kind, U, live_mask in site_specs:
            key = (l, kind)
            grp_flag = pole_group[key]
            Tq_exp = 1 if grp_flag else seq_len
            N_c_exp = Bc * Tq_exp

            if key in batch_start_meta:
                _, b0_s, b1_s = batch_start_meta[key]
                active_buf[grp_flag] = (
                    b0_s,
                    b1_s,
                    Tq_exp,
                    torch.zeros((N_c_exp, b1_s - b0_s), dtype=torch.bool, device=dev),
                )

            a_bt = _extract_site_activations(lst, prep, run_c, l, kind, U)
            run_c.layers[l].pop(kind, None)
            if a_bt is not None:
                Tq = int(a_bt.shape[1])
                N_c = Bc * Tq
                a_flat = a_bt.reshape(N_c, U)
                last_only_site = (lst.readout == "last" and Tq == 1 and seq_len > 1)

                # Keep shifted running moments purely on-device (ZERO per-chunk GPU->CPU sync!)
                if N_c > 0:
                    sh_k = shift[key]
                    if sh_k is None:
                        sh_k = a_flat.mean(dim=0, dtype=acc_dt)
                        shift[key] = sh_k
                    diff = a_flat.to(acc_dt) - sh_k
                    sum1[key].add_(diff.sum(dim=0))
                    sum2[key].add_(diff.square().sum(dim=0))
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

                b0_cur, _, _, f_buf = active_buf[grp_flag]
                coll_g = collected_grp[grp_flag]
                # Stage sparse firing masks into batched `f_buf` (ZERO per-site/pole CUDA syncs!)
                for sgn, f_bt in ((1, fire_pos_bt), (-1, fire_neg_bt)):
                    pk = (l, kind, sgn)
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

                    g0, g1 = pole_range[pk]
                    need_more = coll_g[g0:g1] < ev_cap
                    f_buf[:, g0 - b0_cur : g1 - b0_cur] = f_bt.reshape(N_c, U) & need_more.unsqueeze(0)

                del a_bt

            if key in batch_end_meta:
                b0_e, b1_e, Tq_e, f_buf_e = active_buf.pop(grp_flag)
                nz = f_buf_e.nonzero(as_tuple=False)  # ONE sync per batch (typically 1 per chunk!)
                del f_buf_e
                n_nz = int(nz.shape[0])
                if n_nz > 0:
                    pos_idx = nz[:, 0]
                    c_idx = nz[:, 1]
                    chunk_cnts = torch.bincount(c_idx, minlength=b1_e - b0_e)
                    collected_grp[grp_flag][b0_e:b1_e].add_(chunk_cnts)
                    g_ev = (c_idx + b0_e).to(torch.int32) if b0_e else c_idx.to(torch.int32)
                    p_ev = (pos_idx + (s * Tq_e)).to(pos_dt)
                    gpu_ev_g[grp_flag].append(g_ev)
                    gpu_ev_pos[grp_flag].append(p_ev)
                    gpu_ev_cnt[grp_flag] += n_nz
                    if gpu_ev_cnt[grp_flag] >= _GPU_EV_FLUSH_CAP:
                        cpu_ev_g[grp_flag].append(torch.cat(gpu_ev_g[grp_flag], dim=0).cpu().numpy())
                        cpu_ev_pos[grp_flag].append(torch.cat(gpu_ev_pos[grp_flag], dim=0).cpu().numpy())
                        gpu_ev_g[grp_flag].clear()
                        gpu_ev_pos[grp_flag].clear()
                        gpu_ev_cnt[grp_flag] = 0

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

    # Batched D2H transfer of all GPU event buffers + per-site accumulators AFTER the chunk loop
    grp_events: dict[bool, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {
        False: None,
        True: None,
    }
    for gf in (False, True):
        if gpu_ev_g[gf]:
            cpu_ev_g[gf].append(torch.cat(gpu_ev_g[gf], dim=0).cpu().numpy())
            cpu_ev_pos[gf].append(torch.cat(gpu_ev_pos[gf], dim=0).cpu().numpy())
            gpu_ev_g[gf].clear()
            gpu_ev_pos[gf].clear()
        if not cpu_ev_g[gf]:
            continue
        g_all = (
            cpu_ev_g[gf][0]
            if len(cpu_ev_g[gf]) == 1
            else np.concatenate(cpu_ev_g[gf], axis=0)
        )
        pos_all = (
            cpu_ev_pos[gf][0]
            if len(cpu_ev_pos[gf]) == 1
            else np.concatenate(cpu_ev_pos[gf], axis=0)
        )
        cpu_ev_g[gf].clear()
        cpu_ev_pos[gf].clear()
        # Stable sort by global pole-unit preserves exact chronological position order within each unit
        ord_g = np.argsort(g_all, kind="stable")
        g_all = g_all[ord_g]
        pos_all = pos_all[ord_g]
        del ord_g
        u_tot_g = grp_U[gf]
        g_cnts = np.bincount(g_all, minlength=u_tot_g)
        g_offs = np.empty(u_tot_g + 1, dtype=np.int64)
        g_offs[0] = 0
        np.cumsum(g_cnts, out=g_offs[1:])
        # Enforce strict per-unit `ev_cap` keeping the exact earliest `ev_cap` chronological events
        if g_cnts.size > 0 and int(g_cnts.max()) > ev_cap:
            ranks = np.arange(g_all.size, dtype=np.int64) - np.repeat(g_offs[:-1], g_cnts)
            keep_cap = ranks < ev_cap
            g_all = g_all[keep_cap]
            pos_all = pos_all[keep_cap]
            g_cnts = np.minimum(g_cnts, ev_cap)
            g_offs[0] = 0
            np.cumsum(g_cnts, out=g_offs[1:])
        grp_events[gf] = (g_all, pos_all, g_cnts, g_offs)

    if site_specs:
        sum1_all = torch.cat([sum1[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy().astype(np.float64, copy=False)
        sum2_all = torch.cat([sum2[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy().astype(np.float64, copy=False)
        shift_all = torch.cat(
            [
                shift[(l, k)] if shift[(l, k)] is not None else torch.zeros(U, dtype=acc_dt, device=dev)
                for l, k, U, _ in site_specs
            ],
            dim=0,
        ).cpu().numpy().astype(np.float64, copy=False)
        ma_all = torch.cat([max_abs[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy().astype(np.float32, copy=False)
        fa_all = torch.cat([fire_any_cnt[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy().astype(np.int64, copy=False)
        ids_all = torch.cat([top_doc_ids[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy()
        vals_all = torch.cat([top_doc_vals[(l, k)] for l, k, _, _ in site_specs], dim=0).cpu().numpy()
        fire_lag_all = torch.cat(
            [fire_lag_cnt[(l, k, sgn)] for l, k, _, _ in site_specs for sgn in (1, -1)],
            dim=1,
        ).cpu().numpy()
        sum1.clear()
        sum2.clear()
        shift.clear()
        max_abs.clear()
        fire_any_cnt.clear()
        top_doc_ids.clear()
        top_doc_vals.clear()
        fire_lag_cnt.clear()

    site_u_off = 0
    pole_u_off = 0
    for l, kind, U, _ in site_specs:
        key = (l, kind)
        ns = max(1, n_seen[key])
        s1_np = sum1_all[site_u_off : site_u_off + U]
        s2_np = sum2_all[site_u_off : site_u_off + U]
        sh_np = shift_all[site_u_off : site_u_off + U]
        ma_np = ma_all[site_u_off : site_u_off + U].copy()
        fa_np = fa_all[site_u_off : site_u_off + U]
        ids_np = ids_all[site_u_off : site_u_off + U]
        vals_np = vals_all[site_u_off : site_u_off + U]
        site_u_off += U

        mean_diff_np = s1_np / ns
        mu_np = (sh_np + mean_diff_np).astype(np.float32)
        var_np = np.maximum(0.0, (s2_np / ns) - mean_diff_np ** 2)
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
        valid_mask_2d = (ids_np >= 0) & (vals_np > 0.0)
        for u in np.flatnonzero(valid_mask_2d.any(axis=1)).tolist():
            unit_active_docs[(l, kind, u)] = ids_np[u, valid_mask_2d[u]][:act_cap].astype(np.int32, copy=True)

        # Vectorized lag-trigger & n-gram aggregation from contiguous per-pole event slices
        grp_flag = pole_group[key]
        is_last_only_site = (lst.readout == "last" and n_seen[key] == n_docs and seq_len > 1)
        tc_lags = tok_counts_last_lag if is_last_only_site else tok_counts_lag
        ge = grp_events[grp_flag]
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            n_fire_lag = fire_lag_all[:, pole_u_off : pole_u_off + U]  # [4, U]
            pole_u_off += U
            if ge is None:
                continue
            g_all_e, pos_all_e, g_cnts_e, g_offs_e = ge
            g0, g1 = pole_range[pk]
            st_g = int(g_offs_e[g0])
            en_g = int(g_offs_e[g1])
            if st_g >= en_g:
                continue

            u_all = (g_all_e[st_g:en_g] - g0).astype(np.int64, copy=False)
            p_slice = pos_all_e[st_g:en_g].astype(np.int64, copy=False)
            u_cnts = g_cnts_e[g0:g1]

            # Gather exact lag-0..3 tokens directly from `x_np` / `x_flat_all`
            t_all = np.full((_N_LAGS, p_slice.size), -1, dtype=np.int64)
            if is_last_only_site:
                for lag in range(_N_LAGS):
                    if seq_len - 1 - lag >= 0:
                        t_all[lag] = x_np[p_slice, seq_len - 1 - lag]
            else:
                t_all[0] = x_flat_all[p_slice]
                t_pos = p_slice % seq_len
                for lag in range(1, _N_LAGS):
                    if lag < seq_len:
                        ok_l = t_pos >= lag
                        if ok_l.any():
                            t_all[lag, ok_l] = x_flat_all[p_slice[ok_l] - lag]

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
                non_diffuse_u = (
                    (fr_np <= 0.15)
                    if ((not is_last_only_site) and ns >= 1024)
                    else np.ones(U, dtype=bool)
                )
                base_elig_u = (u_cnts > 0) & non_diffuse_u
                if base_elig_u.any():
                    for pat in _NGRAM_PATTERNS:
                        max_lag = max(pat)
                        if max_lag >= seq_len:
                            continue
                        n_fire_pat = n_fire_lag[max_lag]
                        elig_u = base_elig_u & (n_fire_pat >= min_req)
                        if not elig_u.any():
                            continue

                        k_pat = len(pat)
                        valid_ng = valid_lags[pat[0]]
                        for lag in pat[1:]:
                            valid_ng = valid_ng & valid_lags[lag]
                        ev_mask = valid_ng & elig_u[u_all]
                        if not ev_mask.any():
                            continue

                        corp_keys, corp_cnts, is_int64 = _get_corpus_ngram_table(is_last_only_site, pat)
                        if corp_keys.size == 0:
                            continue

                        u_v = u_all[ev_mask]
                        n_kept_u = np.bincount(u_v, minlength=U).astype(np.float64)
                        pat_v, is_int64_ev = _pack_ngram_cols([t_all[lag][ev_mask] for lag in pat], v_stride)
                        assert is_int64_ev == is_int64

                        # Vectorized `(u_id, packed_ngram)` counting in ONE pass (no Python per-unit loop!)
                        pat_stride = v_stride ** k_pat
                        if is_int64 and (U * pat_stride < (1 << 63)):
                            p_stride_i64 = np.int64(pat_stride)
                            uniq_up, cnts = np.unique(u_v * p_stride_i64 + pat_v, return_counts=True)
                            u_k = uniq_up // p_stride_i64
                            pat_k = uniq_up % p_stride_i64
                        else:
                            ord_up = np.lexsort((pat_v, u_v))
                            us = u_v[ord_up]
                            ps = pat_v[ord_up]
                            if us.size == 1:
                                u_k = us
                                pat_k = ps
                                cnts = np.ones(1, dtype=np.int64)
                            else:
                                ch = (us[1:] != us[:-1]) | (ps[1:] != ps[:-1])
                                ch_idx = np.flatnonzero(ch) + 1
                                run_starts = np.empty(ch_idx.size + 1, dtype=np.int64)
                                run_starts[0] = 0
                                run_starts[1:] = ch_idx
                                run_ends = np.empty(ch_idx.size + 1, dtype=np.int64)
                                run_ends[:-1] = ch_idx
                                run_ends[-1] = us.size
                                u_k = us[run_starts]
                                pat_k = ps[run_starts]
                                cnts = run_ends - run_starts

                        n_kept_k = n_kept_u[u_k]
                        scale_k = n_fire_pat[u_k].astype(np.float64) / np.maximum(n_kept_k, 1.0)
                        cnts_f = cnts.astype(np.float64)
                        est_joint_k = cnts_f * scale_k
                        keep_cnt = est_joint_k >= min_req_f
                        if not keep_cnt.any():
                            continue

                        u_k = u_k[keep_cnt]
                        pat_k = pat_k[keep_cnt]
                        cnts_k = cnts_f[keep_cnt]
                        est_joint_k = est_joint_k[keep_cnt]
                        n_kept_k = n_kept_k[keep_cnt]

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

            del u_all, t_all, p_slice, valid_lags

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
