"""Fast GPU/CPU streaming activation miner (`tga_algzoo/stream_mine.py`).

Streams large token corpora (`[N_docs, T]`, e.g. 65k-130k+ tokens) through an `etaoin`
listing without ever materializing `[B, T, V]` output logits (`return_hidden=True`),
collecting per-unit moments, sparse firing rates, multi-lag (`0..3`) triggering token
precision/recall tables, and per-unit active document indices for stratified batching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import asm, interp
from .runtime import resolve_eval_device_dtype

_N_LAGS = 4
_MAX_ACTIVE_DOCS = 16
_MAX_EVENTS_PER_UNIT = 256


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
    # (layer, "ov"|"mlp", unit_idx) -> up to max_active_docs strongest-firing doc_idx ints (int32)
    unit_active_docs: dict[tuple[int, str, int], np.ndarray] = field(default_factory=dict)
    # layer -> head_dim for formatting canonical `"L{l} OV {h}.{c}"` unit names
    ov_head_dim: dict[int, int] = field(default_factory=dict)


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


def _compute_thresholds(
    a_flat: torch.Tensor,
    fire_z: float,
    live_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-unit `(thr_pos, thr_neg)` from chunk 0 activations `[N, U]`.

    Uses `mu +/- fire_z * std` for heavy-tailed / Gaussian units, and snaps gracefully
    for moderately frequent bounded bimodal units (`p ~ 0.1-0.35`) whose peak falls
    below `mu + fire_z * std` while staying strictly above `mu + 1.25 * std`.
    """
    mu = a_flat.mean(dim=0)
    std = a_flat.std(dim=0, correction=0)
    std_safe = std.clamp_min(1e-3)

    thr_pos = mu + fire_z * std_safe
    max_v = a_flat.amax(dim=0)
    bimodal_pos = (max_v > mu + 1.25 * std_safe) & (thr_pos >= mu + 0.92 * (max_v - mu))
    thr_pos = torch.where(bimodal_pos, mu + 0.5 * (max_v - mu), thr_pos)

    thr_neg = mu - fire_z * std_safe
    min_v = a_flat.amin(dim=0)
    bimodal_neg = (min_v < mu - 1.25 * std_safe) & (thr_neg <= mu + 0.92 * (min_v - mu))
    thr_neg = torch.where(bimodal_neg, mu + 0.5 * (min_v - mu), thr_neg)

    inf_t = torch.full_like(thr_pos, float("inf"))
    thr_pos = torch.where(live_mask, thr_pos, inf_t)
    thr_neg = torch.where(live_mask, thr_neg, -inf_t)
    return thr_pos, thr_neg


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


@torch.no_grad()
def mine_streaming_corpus(
    lst: asm.Listing,
    x_stream: torch.Tensor,
    *,
    prepared: interp.PreparedListing | None = None,
    layers: list[int] | tuple[int, ...] | None = None,
    chunk_size: int = 64,
    top_k_toks: int = 12,
    fire_z: float = 3.0,
    min_fire_count: int = 3,
    max_tokens: int | None = None,
    max_events_per_unit: int = 256,
    max_active_docs: int = 16,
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

    if prepared is not None and not _needs_full_prepare(prepared):
        prep = prepared
        dev = prep.device
        dt = prep.dtype
    else:
        prep = interp.prepare_listing(lst, device=dev, dtype=dt, logits_only=False)

    L = lst.n_layers
    if layers is None:
        target_layers = list(range(L))
    else:
        target_layers = sorted({int(l) for l in layers if 0 <= int(l) < L})

    # Per-(layer, kind) live masks and streaming accumulators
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

    sum1: dict[tuple[int, str], np.ndarray] = {}
    sum2: dict[tuple[int, str], np.ndarray] = {}
    max_abs: dict[tuple[int, str], np.ndarray] = {}
    n_seen: dict[tuple[int, str], int] = {}
    fire_any_cnt: dict[tuple[int, str], np.ndarray] = {}
    fire_lag_cnt: dict[tuple[int, str, int], np.ndarray] = {}      # (l, kind, sgn) -> [4, U] int64
    collected_cnt: dict[tuple[int, str, int], torch.Tensor] = {}   # (l, kind, sgn) -> [U] int64 on dev
    thresholds: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    top_doc_vals: dict[tuple[int, str], torch.Tensor] = {}
    top_doc_ids: dict[tuple[int, str], torch.Tensor] = {}

    ev_units: dict[tuple[int, str, int], list[np.ndarray]] = {}
    ev_toks: dict[tuple[int, str, int], list[np.ndarray]] = {}

    for l, kind, U, _ in site_specs:
        key = (l, kind)
        sum1[key] = np.zeros(U, dtype=np.float64)
        sum2[key] = np.zeros(U, dtype=np.float64)
        max_abs[key] = np.zeros(U, dtype=np.float32)
        n_seen[key] = 0
        fire_any_cnt[key] = np.zeros(U, dtype=np.int64)
        top_doc_vals[key] = torch.zeros((U, act_cap), dtype=torch.float32, device=dev)
        top_doc_ids[key] = torch.full((U, act_cap), -1, dtype=torch.int64, device=dev)
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            fire_lag_cnt[pk] = np.zeros((_N_LAGS, U), dtype=np.int64)
            collected_cnt[pk] = torch.zeros(U, dtype=torch.int64, device=dev)
            ev_units[pk] = []
            ev_toks[pk] = []

    for s in range(0, n_docs, cs):
        e = min(n_docs, s + cs)
        Bc = e - s
        x_c = x_cpu[s:e].to(dev)
        run_c = interp.interpret(
            lst,
            x_c,
            prepared=prep,
            defer_units=False,
            return_hidden=True,
        )
        lag_toks_full = _build_chunk_lag_tokens(x_c, last_only=False)
        lag_toks_last = _build_chunk_lag_tokens(x_c, last_only=True) if lst.readout == "last" else None
        doc_ids_c = torch.arange(s, e, dtype=torch.int64, device=dev)

        for l, kind, U, live_mask in site_specs:
            ly_dict = run_c.layers[l]
            if kind not in ly_dict:
                continue
            a_bt = ly_dict[kind].detach().float()  # [Bc, Tq, U]
            Tq = int(a_bt.shape[1])
            N_c = Bc * Tq
            a_flat = a_bt.reshape(N_c, U)
            key = (l, kind)
            last_only_site = (lst.readout == "last" and Tq == 1 and seq_len > 1)
            lag_toks_c = lag_toks_last if last_only_site else lag_toks_full
            assert lag_toks_c is not None

            # Update exact running moments (1 tiny [3, U] GPU->CPU transfer per site per chunk)
            c_s1 = a_flat.sum(dim=0)
            c_s2 = a_flat.square().sum(dim=0)
            c_ma = a_flat.abs().amax(dim=0)
            mom_np = torch.stack((c_s1, c_s2, c_ma), dim=0).cpu().numpy()
            sum1[key] += mom_np[0].astype(np.float64)
            sum2[key] += mom_np[1].astype(np.float64)
            np.maximum(max_abs[key], mom_np[2].astype(np.float32), out=max_abs[key])
            n_seen[key] += N_c

            if key not in thresholds:
                thresholds[key] = _compute_thresholds(a_flat, fire_z, live_mask)
            thr_pos, thr_neg = thresholds[key]

            fire_pos_bt = a_bt > thr_pos.view(1, 1, U)
            fire_neg_bt = a_bt < thr_neg.view(1, 1, U)
            fire_any_bt = fire_pos_bt | fire_neg_bt
            fire_any_cnt[key] += fire_any_bt.sum(dim=(0, 1)).cpu().numpy().astype(np.int64)

            # Update exact top-`act_cap` active docs per unit on device (`[U, act_cap + Bc]` topk)
            doc_fired = fire_any_bt.any(dim=1)  # [Bc, U]
            doc_peak = torch.where(doc_fired, a_bt.abs().amax(dim=1), torch.zeros((), device=dev, dtype=torch.float32))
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

            # Harvest sparse firing events per pole (exact lag fire counts + strictly capped per-unit events)
            for sgn, f_bt in ((1, fire_pos_bt), (-1, fire_neg_bt)):
                pk = (l, kind, sgn)
                # Exact total firing count at each lag valid range (`t >= lag`)
                lag_cnts_t = torch.empty((_N_LAGS, U), dtype=torch.int64, device=dev)
                if last_only_site:
                    c_all = f_bt.sum(dim=(0, 1))
                    for lag in range(_N_LAGS):
                        lag_cnts_t[lag] = c_all if (seq_len - 1 - lag >= 0) else 0
                else:
                    for lag in range(_N_LAGS):
                        if lag < Tq:
                            lag_cnts_t[lag] = f_bt[:, lag:, :].sum(dim=(0, 1))
                        else:
                            lag_cnts_t[lag] = 0
                fire_lag_cnt[pk] += lag_cnts_t.cpu().numpy()

                rem = (ev_cap - collected_cnt[pk]).clamp_min(0)
                need_more = rem > 0
                if not bool(need_more.any().item()):
                    continue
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
    unit_active_docs: dict[tuple[int, str, int], np.ndarray] = {}

    v_stride = max(1, vocab)
    min_req = max(1, int(min_fire_count))

    for l, kind, U, _ in site_specs:
        key = (l, kind)
        ns = max(1, n_seen[key])
        mu_np = (sum1[key] / ns).astype(np.float32)
        var_np = np.maximum(0.0, (sum2[key] / ns) - (sum1[key] / ns) ** 2)
        std_np = np.sqrt(var_np).astype(np.float32)
        fr_np = (fire_any_cnt[key].astype(np.float64) / ns).astype(np.float32)

        if kind == "ov":
            ov_mean[l] = mu_np
            ov_std[l] = std_np
            ov_max_abs[l] = max_abs[key]
            ov_fire_rate[l] = fr_np
        else:
            mlp_mean[l] = mu_np
            mlp_std[l] = std_np
            mlp_max_abs[l] = max_abs[key]
            mlp_fire_rate[l] = fr_np

        # Store compact int32 active doc indices per unit (filtering sentinel -1)
        ids_np = top_doc_ids[key].cpu().numpy()
        vals_np = top_doc_vals[key].cpu().numpy()
        for u in range(U):
            valid_d = (ids_np[u] >= 0) & (vals_np[u] > 0.0)
            if valid_d.any():
                unit_active_docs[(l, kind, u)] = ids_np[u, valid_d][:act_cap].astype(np.int32, copy=True)

        # Vectorized lag-trigger aggregation via packed `(u * V + tok)` sorting
        tc_lags = tok_counts_last_lag if (lst.readout == "last" and n_seen[key] == n_docs and seq_len > 1) else tok_counts_lag
        for sgn in (1, -1):
            pk = (l, kind, sgn)
            if not ev_units[pk]:
                continue
            u_all = np.concatenate(ev_units[pk], axis=0).astype(np.int64, copy=False)
            t_all = np.concatenate(ev_toks[pk], axis=1).astype(np.int64, copy=False)  # [4, E]
            n_fire_lag = fire_lag_cnt[pk]  # [4, U]

            for lag in range(_N_LAGS):
                t_lag = t_all[lag]
                valid = (t_lag >= 0) & (t_lag < vocab)
                if not valid.any():
                    continue
                u_v = u_all[valid]
                t_v = t_lag[valid]
                n_kept_u = np.bincount(u_v, minlength=U).astype(np.float64)

                packed = u_v * v_stride + t_v
                uniq_k, cnts = np.unique(packed, return_counts=True)
                u_k = uniq_k // v_stride
                t_k = uniq_k % v_stride

                # Scale exact Bayes joint count when a frequent unit hit `_MAX_EVENTS_PER_UNIT`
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
) -> list[tuple[list[str], torch.Tensor]]:
    """Pack rare OV & MLP units in `layer` into up to `max_batches` train/val-balanced stratified batches.

    Finds live rare units with `min_fire_rate < fire_rate <= max_fire_rate` having at least 2 active
    documents in `stats.unit_active_docs`, greedily packs them rarest-first placing half of each unit's
    selected active docs in `[:vs]` train and half in `[vs:]` held-out val, and fills remaining slots
    uniformly from `x_stream`. Returns `[(unit_names_covered, x_batch), ...]`.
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
        for u in range(int(fr_ov.shape[0])):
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
            rare_units.append((fr, uname, docs_u))

    if layer in stats.mlp_fire_rate:
        fr_m = stats.mlp_fire_rate[layer]
        for u in range(int(fr_m.shape[0])):
            fr = float(fr_m[u])
            if not (min_fire_rate < fr <= max_fire_rate):
                continue
            docs_raw = stats.unit_active_docs.get((layer, "mlp", u))
            if docs_raw is None:
                continue
            docs_u = list(dict.fromkeys(int(d) for d in docs_raw.tolist() if 0 <= int(d) < n_docs))
            if len(docs_u) < 2:
                continue
            rare_units.append((fr, f"L{layer} MLP {u}", docs_u))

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
