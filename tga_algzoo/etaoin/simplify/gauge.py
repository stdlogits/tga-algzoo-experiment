"""Gauge canonicalization, zeroing/cleanup helpers, and listing statistics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from sprout.diagnostics import excess_kurtosis, random_orthogonal
from sprout.gdn_ops import (
    causal_mask,
    fla_gdn_recurrence,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_wy_precompute,
    gdn_wy_query,
    l2norm,
    should_use_fla_gdn,
)

from ...analysis.relp import HALF_RULE_BETA, relp_attribution
from ...runtime import resolve_eval_device_dtype
from .. import asm, frame
from ..asm import (
    EPS,
    Layer,
    Listing,
    PreparedListing,
    Run,
    _causal_depthwise_conv,
    _is_eye_row,
    _site_order,
    interpret,
    prepare_listing,
)
from ..interp import PreparedLayer, _route_bank, br_state_with_delta

from .eval import _np32, _np64
from .eval import _to_like

def _eye_row(D: int, c: int) -> np.ndarray:
    e = np.zeros(D, dtype=np.float32)
    e[c] = 1.0
    return e


def _zero_q_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.q.shape[1]
    ly.q[h, c] = 0.0
    ly.B[h, c] = _eye_row(D, c)
    if ly.mixer == "btga":
        ly.gamma[h, c] = 1.0
    else:
        ly.q_conv[h, c] = 0.0


def _zero_k_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.k.shape[1]
    ly.k[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.k_conv[h, c] = 0.0
    for i in range(D):
        if ly.q[h, i].any():
            ly.B[h, i, c] = 0.0


def _zero_ov_unit(ly: Layer, h: int, c: int) -> None:
    ly.ov[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.v_conv[h, c] = 0.0


def _zero_head(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.B[h] = np.eye(D, dtype=np.float32)
    ly.ov[h] = 0.0
    if ly.mixer == "btga":
        ly.gamma[h] = 1.0
    else:
        ly.q_conv[h] = 0.0
        ly.k_conv[h] = 0.0
        ly.v_conv[h] = 0.0
        ly.a_read[h] = 0.0
        ly.b_read[h] = 0.0
        ly.A_log[h] = 0.0
        ly.dt_bias[h] = 0.0


def _zero_mixer(ly: Layer) -> None:
    for h in range(ly.q.shape[0]):
        _zero_head(ly, h)


def _zero_btga_qk(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.gamma[h] = 1.0
    ly.B[h] = np.eye(D, dtype=np.float32)


def _head_alive(ly: Layer, h: int) -> bool:
    return bool(ly.ov[h, :, 2].any())


def _mixer_alive(ly: Layer) -> bool:
    return bool(ly.ov[:, :, 2].any())


def _cleanup_dead_kq(ly: Layer, h: int, *, preserve_rmsnorm_ballast: bool = False) -> None:
    """Clean up dead Q/K units and dead B_h wires inside head `h`.

    When `preserve_rmsnorm_ballast=True` (used by strictly 0-KL `canonicalize_gauge`), nonzero
    `btga` Q/K vectors that have zero `B_h` row/col or `gamma == 0` are preserved whenever the
    head still has any nonzero score contribution (since they still enter `RMSNorm_D(q/k)` and
    alter softmax temperature); only genuinely zero-activation channels or completely dead-score
    heads are zeroed.
    """
    D = ly.q.shape[1]
    eye = np.eye(D, dtype=np.float32)

    q_any = ly.q[h].any(axis=-1)
    b_row_any = ly.B[h].any(axis=-1)
    if ly.mixer == "btga":
        if preserve_rmsnorm_ballast:
            k_any0 = ly.k[h].any(axis=-1)
            eff_q = q_any & b_row_any & (ly.gamma[h] != 0.0)
            has_score = bool(eff_q.any() and k_any0.any() and ly.B[h][np.ix_(eff_q, k_any0)].any())
            if not has_score:
                # Entire score matrix is identically zero -> uniform attention, 0-KL to drop all Q/K
                ly.q[h] = 0.0
                ly.k[h] = 0.0
                ly.B[h] = eye
                ly.gamma[h] = 1.0
                return
            dead_q = ~q_any
        else:
            dead_q = (~q_any) | (~b_row_any) | (ly.gamma[h] == 0.0)
    else:
        q_conv_any = ly.q_conv[h].any(axis=-1)
        if preserve_rmsnorm_ballast:
            k_eff0 = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
            eff_q = q_any & q_conv_any & b_row_any
            has_score = bool(eff_q.any() and k_eff0.any() and ly.B[h][np.ix_(eff_q, k_eff0)].any())
            if not has_score:
                ly.q[h] = 0.0
                ly.k[h] = 0.0
                ly.q_conv[h] = 0.0
                ly.k_conv[h] = 0.0
                ly.B[h] = eye
                return
            dead_q = (~q_any) | (~q_conv_any)
        else:
            dead_q = (~q_any) | (~b_row_any) | (~q_conv_any)
    if dead_q.any():
        ly.q[h, dead_q] = 0.0
        ly.B[h, dead_q] = eye[dead_q]
        if ly.mixer == "btga":
            ly.gamma[h, dead_q] = 1.0
        else:
            ly.q_conv[h, dead_q] = 0.0
        q_any = q_any & (~dead_q)

    k_any = ly.k[h].any(axis=-1)
    if ly.mixer == "btga":
        dead_k = ~k_any
    else:
        dead_k = (~k_any) | (~ly.k_conv[h].any(axis=-1))
    if dead_k.any():
        ly.k[h, dead_k] = 0.0
        if ly.mixer == "bgdn":
            ly.k_conv[h, dead_k] = 0.0
        if q_any.any():
            ly.B[h][np.ix_(q_any, dead_k)] = 0.0
        k_any = k_any & (~dead_k)

    # Second pass: Q rows that lost all live K targets become dead (skip when preserving norm ballast)
    if not preserve_rmsnorm_ballast:
        dead_q2 = q_any & (~ly.B[h].any(axis=-1))
        if dead_q2.any():
            ly.q[h, dead_q2] = 0.0
            ly.B[h, dead_q2] = eye[dead_q2]
            if ly.mixer == "btga":
                ly.gamma[h, dead_q2] = 1.0
            else:
                ly.q_conv[h, dead_q2] = 0.0
            q_any = q_any & (~dead_q2)

        # On bTGA, K channels with zero column across all live Q rows never enter scores
        if ly.mixer == "btga" and k_any.any():
            if not q_any.any():
                ly.k[h, k_any] = 0.0
            else:
                dead_k2 = k_any & (~ly.B[h, q_any].any(axis=0))
                if dead_k2.any():
                    ly.k[h, dead_k2] = 0.0


def listing_stats(
    lst: Listing,
    *,
    _io_cache: dict[int, tuple[np.ndarray, int, np.ndarray]] | None = None,
) -> dict[str, int]:
    """Structural size of a listing: active K/Q/OV/MLP units, active B_h wires, heads, layers,
    residual slots, and nonzero parameters."""
    M = lst.mlp_dim
    n_k = n_q = n_ov = n_mlp = n_b = n_heads = n_layers = nnz = 0
    used = np.zeros(lst.d, dtype=bool)

    def _track(arr: np.ndarray | None, *, cacheable: bool = False) -> None:
        nonlocal nnz
        if arr is None:
            return
        if cacheable and _io_cache is not None and arr.size >= 65536:
            key = id(arr)
            hit = _io_cache.get(key)
            if hit is not None and hit[0] is arr:
                nnz += hit[1]
                used[:] |= hit[2]
                return
            arr_nnz = int(np.count_nonzero(arr))
            arr_used = (arr != 0).any(axis=tuple(range(arr.ndim - 1)))
            _io_cache[key] = (arr, arr_nnz, arr_used)
            nnz += arr_nnz
            used[:] |= arr_used
            return
        nnz += int(np.count_nonzero(arr))
        used[:] |= (arr != 0).any(axis=tuple(range(arr.ndim - 1)))

    _track(lst.embed, cacheable=True)
    if lst.pos_embed:
        _track(lst.pos)
    if lst.val_bias is not None:
        _track(lst.val_bias)
    _track(lst.reads, cacheable=True)
    if lst.readout_router is not None:
        _track(lst.readout_router[0])
        nnz += int(np.count_nonzero(lst.readout_router[1]))

    for ly in lst.layers:
        lD = ly.head_dim
        eye_D = np.eye(lD, dtype=np.float32)
        if ly.attn_router is not None:
            _track(ly.attn_router[0])
            nnz += int(np.count_nonzero(ly.attn_router[1]))
        if ly.mlp_router is not None:
            _track(ly.mlp_router[0])
            nnz += int(np.count_nonzero(ly.mlp_router[1]))
        _track(ly.q)
        _track(ly.k)
        _track(ly.ov)
        if M > 0:
            _track(ly.mlp)
        if ly.mixer == "btga":
            nnz += int(np.count_nonzero(ly.gamma != 1.0))
        else:
            _track(ly.a_read)
            _track(ly.b_read)
            nnz += int(np.count_nonzero(ly.A_log))
            nnz += int(np.count_nonzero(ly.dt_bias))
            nnz += int(np.count_nonzero(ly.q_conv))
            nnz += int(np.count_nonzero(ly.k_conv))
            nnz += int(np.count_nonzero(ly.v_conv))

        q_any = ly.q.any(axis=-1)           # [H, D]
        k_any = ly.k.any(axis=-1)           # [H, D]
        ov_any = ly.ov.any(axis=(-2, -1))   # [H, D]
        row_eye = (ly.B == eye_D[None, :, :]).all(axis=-1)  # [H, D]
        if (~row_eye).any():
            nnz += int(np.count_nonzero(ly.B[~row_eye]))

        if ly.mixer == "btga":
            head_live = ov_any.any(axis=-1)
            k_live = k_any
            q_live = q_any | (~row_eye) | (ly.gamma != 1.0)
            ov_live = ov_any
        else:
            vc_any = ly.v_conv.any(axis=-1)
            kc_any = ly.k_conv.any(axis=-1)
            qc_any = ly.q_conv.any(axis=-1)
            ov_live = ov_any | vc_any
            head_live = ov_live.any(axis=-1)
            k_live = k_any | kc_any
            q_live = q_any | (~row_eye) | qc_any

        n_heads += int(head_live.sum())
        n_k += int(k_live.sum())
        n_q += int(q_live.sum())
        n_ov += int(ov_live.sum())
        n_b += int(np.count_nonzero(ly.B & (q_any[:, :, None] & k_any[:, None, :]) if ly.B.dtype == bool else (ly.B != 0.0) & q_any[:, :, None] & k_any[:, None, :]))

        mlp_live = ly.mlp.any(axis=(-2, -1)) if M > 0 else np.zeros(0, dtype=bool)
        n_mlp_l = int(mlp_live.sum())
        n_mlp += n_mlp_l
        if bool(head_live.any()) or n_mlp_l > 0:
            n_layers += 1

    return {
        "units": n_k + n_q + n_ov + n_mlp,
        "k": n_k,
        "q": n_q,
        "ov": n_ov,
        "mlp": n_mlp,
        "b_nnz": n_b,
        "heads": n_heads,
        "layers": n_layers,
        "slots": int(used.sum()),
        "nnz": nnz,
    }


def _diagonalize_B_head(ly: Layer, h: int) -> None:
    """Exact 0-KL gauge symmetry: jointly permute Q channels (rows of `B_h`, plus `gamma`/`q_conv`)
    and K channels (columns of `B_h`, plus `k_conv`) so the maximum-weight 1-to-1 Q-K matching sits
    contiguously on the diagonal `(0, 0) .. (m-1, m-1)`, while keeping every dead Q row at exact
    identity `e_i`."""
    D = ly.head_dim
    if D <= 1:
        return
    q_live = np.flatnonzero(ly.q[h].any(axis=-1))
    k_live = np.flatnonzero(ly.k[h].any(axis=-1))
    if len(q_live) == 0 or len(k_live) == 0:
        return
    B_sub = np.abs(ly.B[h][np.ix_(q_live, k_live)].astype(np.float64))
    if not B_sub.any():
        return
    # O(D) fast-path: skip scipy linear_sum_assignment if Q/K are already contiguous at 0..m-1
    # and B_sub is strictly diagonal (common on compiled/already-canonicalized heads!).
    nq_l, nk_l = len(q_live), len(k_live)
    m_min = min(nq_l, nk_l)
    if (
        int(q_live[-1]) == nq_l - 1
        and int(k_live[-1]) == nk_l - 1
        and (B_sub > 0).sum() == m_min
    ):
        diag_sub = np.diag(B_sub[:m_min, :m_min])
        if (diag_sub > 0).all() and (m_min <= 1 or bool(np.all(diag_sub[:-1] >= diag_sub[1:]))):
            return
    from scipy.optimize import linear_sum_assignment

    r_ind, c_ind = linear_sum_assignment(-B_sub)
    matched: list[tuple[float, int, int]] = []
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        w = float(B_sub[ri, ci])
        if w > 0.0:
            matched.append((w, int(q_live[ri]), int(k_live[ci])))
    if not matched:
        return
    # Order matched pairs by descending matching weight so strongest pairs sit at 0..m-1
    matched.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_q = {qi for _, qi, _ in matched}
    used_k = {ki for _, _, ki in matched}
    q_perm = (
        [qi for _, qi, _ in matched]
        + [int(qi) for qi in q_live if int(qi) not in used_q]
        + [i for i in range(D) if i not in used_q and not ly.q[h, i].any()]
    )
    k_perm = (
        [ki for _, _, ki in matched]
        + [int(ki) for ki in k_live if int(ki) not in used_k]
        + [j for j in range(D) if j not in used_k and not ly.k[h, j].any()]
    )
    if q_perm == list(range(D)) and k_perm == list(range(D)):
        return
    pq = np.array(q_perm, dtype=np.int64)
    pk = np.array(k_perm, dtype=np.int64)
    ly.q[h] = ly.q[h, pq].copy()
    ly.k[h] = ly.k[h, pk].copy()
    if ly.mixer == "btga":
        ly.gamma[h] = ly.gamma[h, pq].copy()
    else:
        ly.q_conv[h] = ly.q_conv[h, pq].copy()
        ly.k_conv[h] = ly.k_conv[h, pk].copy()
    ly.B[h] = ly.B[h][np.ix_(pq, pk)].copy()
    # Restore every dead Q row to exact identity `e_i` so no phantom Q units are ever emitted!
    dead_q = ~ly.q[h].any(axis=-1)
    if dead_q.any():
        ly.B[h, dead_q] = np.eye(D, dtype=np.float32)[dead_q]


def _zero_router(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if rt is None:
        return None
    return (np.zeros_like(rt[0]), np.zeros_like(rt[1]))


def _center_router(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if rt is None:
        return None
    q_r, b_r = rt
    if b_r.any():
        b64 = b_r.astype(np.float64)
        b_c = (b64 - b64.mean()).astype(np.float32)
        if np.max(np.abs(b_c)) < 1e-6:
            b_c = np.zeros_like(b_c)
        return (q_r, b_c)
    return rt


def canonicalize_gauge(
    lst: Listing,
    *,
    center_reads: bool = True,
    _copy_io: bool = True,
    in_place: bool = False,
    layers: Iterable[int] | None = None,
) -> Listing:
    """Exact 0-loss gauge normalization:
    - bTGA: `||v||=1` (OV), positive dominant write sign, unit-norm active `B_h` rows absorbed
      into `gamma` (with positive dominant `B` entry), dead-by-zero cleanup.
    - bGDN: positive-scale balancing `||q_read||=1`, `||k_read||=1`, `||v_read||=1` folded into
      `q_conv`/`k_conv`/`v_conv` (never flipping signs across SiLU), dead-by-zero cleanup without
      disturbing `RMSNorm_D(out_raw)` on live heads.
    - MLP: `||up||=1`, positive dominant write sign.
    - Readout: mean-centered rows for classification (`out > 1`).
    """
    if any(ly.mixer == "bkda" for ly in lst.layers):
        raise NotImplementedError("canonicalize_gauge does not yet support bkda layers")
    layer_idx = None if layers is None else set(layers)
    out = lst if in_place else lst.copy(layers=layer_idx, copy_io=_copy_io)
    M = out.mlp_dim
    target_layers = out.layers if layer_idx is None else [out.layers[l] for l in sorted(layer_idx)]

    for ly in target_layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        for h in range(H):
            if not _head_alive(ly, h):
                _zero_head(ly, h)
                continue

            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)

            if ly.mixer == "btga":
                q_live = ly.q[h].any(axis=-1)
                if q_live.any():
                    B64 = ly.B[h, q_live].astype(np.float64)
                    nb = np.linalg.norm(B64, axis=-1)
                    nz = nb > 0.0
                    if nz.any():
                        q_idx = np.flatnonzero(q_live)[nz]
                        rows = B64[nz]
                        nb_nz = nb[nz]
                        dom = np.argmax(np.abs(rows), axis=-1)
                        sgn = np.where(rows[np.arange(len(q_idx)), dom] >= 0.0, 1.0, -1.0)
                        b_new = ((rows / nb_nz[:, None]) * sgn[:, None]).astype(np.float32)
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_new, axis=-1) == 1) & np.all(
                            np.isclose(b_new, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            b_new[is_one_e] = e_rows[is_one_e]
                        ly.B[h, q_idx] = b_new
                        ly.gamma[h, q_idx] = (ly.gamma[h, q_idx].astype(np.float64) * nb_nz * sgn).astype(np.float32)

                v_h = ly.ov[h, :, 1]
                w_h = ly.ov[h, :, 2]
                nv = np.linalg.norm(v_h.astype(np.float64), axis=-1)
                nw = np.linalg.norm(w_h.astype(np.float64), axis=-1)
                dead_ov = (nv == 0.0) | (nw == 0.0)
                if dead_ov.any():
                    ly.ov[h, dead_ov] = 0.0
                live_ov = ~dead_ov
                if live_ov.any():
                    wl = w_h[live_ov]
                    dom = np.argmax(np.abs(wl), axis=-1)
                    sgn = np.where(wl[np.arange(len(wl)), dom] >= 0.0, 1.0, -1.0)
                    nvl = nv[live_ov]
                    ly.ov[h, live_ov, 1] = ((v_h[live_ov].astype(np.float64) / nvl[:, None]) * sgn[:, None]).astype(np.float32)
                    ly.ov[h, live_ov, 2] = ((wl.astype(np.float64) * nvl[:, None]) * sgn[:, None]).astype(np.float32)
                if not _head_alive(ly, h):
                    _zero_head(ly, h)
            else:  # bgdn
                # Exact 0-KL positive-scale balancing + joint sign orientation (dominant conv tap > 0)
                nq = np.linalg.norm(ly.q[h].astype(np.float64), axis=-1)
                ql = nq > 0.0
                if ql.any():
                    q_idx = np.flatnonzero(ql)
                    qc = ly.q_conv[h, q_idx]
                    dom_q = qc[np.arange(len(q_idx)), np.argmax(np.abs(qc), axis=-1)]
                    sgn_q = np.where(dom_q < 0.0, -1.0, 1.0)
                    ly.q[h, q_idx] = ((ly.q[h, q_idx].astype(np.float64) / nq[q_idx, None]) * sgn_q[:, None]).astype(np.float32)
                    ly.q_conv[h, q_idx] = ((qc.astype(np.float64) * nq[q_idx, None]) * sgn_q[:, None]).astype(np.float32)
                nk = np.linalg.norm(ly.k[h].astype(np.float64), axis=-1)
                kl = nk > 0.0
                if kl.any():
                    k_idx = np.flatnonzero(kl)
                    kc = ly.k_conv[h, k_idx]
                    dom_k = kc[np.arange(len(k_idx)), np.argmax(np.abs(kc), axis=-1)]
                    sgn_k = np.where(dom_k < 0.0, -1.0, 1.0)
                    ly.k[h, k_idx] = ((ly.k[h, k_idx].astype(np.float64) / nk[k_idx, None]) * sgn_k[:, None]).astype(np.float32)
                    ly.k_conv[h, k_idx] = ((kc.astype(np.float64) * nk[k_idx, None]) * sgn_k[:, None]).astype(np.float32)
                nv = np.linalg.norm(ly.ov[h, :, 1].astype(np.float64), axis=-1)
                dead_v = (nv == 0.0) | (~ly.v_conv[h].any(axis=-1))
                if dead_v.any():
                    ly.ov[h, dead_v] = 0.0
                    ly.v_conv[h, dead_v] = 0.0
                live_v = ~dead_v
                if live_v.any():
                    v_idx = np.flatnonzero(live_v)
                    vc = ly.v_conv[h, v_idx]
                    dom_v = vc[np.arange(len(v_idx)), np.argmax(np.abs(vc), axis=-1)]
                    sgn_v = np.where(dom_v < 0.0, -1.0, 1.0)
                    ly.ov[h, v_idx, 1] = ((ly.ov[h, v_idx, 1].astype(np.float64) / nv[v_idx, None]) * sgn_v[:, None]).astype(np.float32)
                    ly.v_conv[h, v_idx] = ((vc.astype(np.float64) * nv[v_idx, None]) * sgn_v[:, None]).astype(np.float32)
                    zero_w = live_v & (~ly.ov[h, :, 2].any(axis=-1))
                    if zero_w.any():
                        ly.ov[h, zero_w, 0] = 0.0
                # Exact 0-KL constant-alpha gauge: when a_read == 0, fold (A_log, dt_bias) into A_log = 0
                if not ly.a_read[h].any() and float(ly.A_log[h]) != 0.0:
                    dt_b = float(ly.dt_bias[h])
                    sp = dt_b if dt_b > 20.0 else math.log1p(math.exp(max(dt_b, -50.0)))
                    g_abs = math.exp(float(ly.A_log[h])) * sp
                    ly.A_log[h] = np.float32(0.0)
                    if g_abs <= 1e-10:
                        ly.dt_bias[h] = np.float32(-25.0)
                    elif g_abs > 20.0:
                        ly.dt_bias[h] = np.float32(g_abs)
                    else:
                        ly.dt_bias[h] = np.float32(math.log(math.expm1(g_abs)))

        if M > 0:
            ng = np.linalg.norm(ly.mlp[:, 0].astype(np.float64), axis=-1)
            nu = np.linalg.norm(ly.mlp[:, 1].astype(np.float64), axis=-1)
            nw = np.linalg.norm(ly.mlp[:, 2].astype(np.float64), axis=-1)
            dead_m = (ng == 0.0) | (nu == 0.0) | (nw == 0.0)
            if dead_m.any():
                ly.mlp[dead_m] = 0.0
            live_m = ~dead_m
            if live_m.any():
                wm = ly.mlp[live_m, 2]
                dom = np.argmax(np.abs(wm), axis=-1)
                sgn = np.where(wm[np.arange(len(wm)), dom] >= 0.0, 1.0, -1.0)
                nul = nu[live_m]
                ly.mlp[live_m, 1] = ((ly.mlp[live_m, 1].astype(np.float64) / nul[:, None]) * sgn[:, None]).astype(np.float32)
                ly.mlp[live_m, 2] = ((wm.astype(np.float64) * nul[:, None]) * sgn[:, None]).astype(np.float32)

        # Diagonalize B_h on every live head (exact 0-KL Q/K-channel permutation)
        for h in range(H):
            if _head_alive(ly, h):
                _diagonalize_B_head(ly, h)
                q_live = ly.q[h].any(axis=-1)
                if ly.mixer == "btga":
                    if q_live.any():
                        q_idx = np.flatnonzero(q_live)
                        b_rows = ly.B[h, q_idx]
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                            np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            ly.B[h, q_idx[is_one_e]] = e_rows[is_one_e]
                else:  # bgdn: exact 0-KL sign normalization of B_h (exact even with RMSNorm eps!);
                    # positive global scale normalization is gated by ok_fn in Stage 3a!
                    if q_live.any():
                        q_idx = np.flatnonzero(q_live)
                        b_live = ly.B[h, q_idx].astype(np.float64)
                        diag_vals = np.array([b_live[ii, qi] for ii, qi in enumerate(q_idx)], dtype=np.float64)
                        if np.abs(diag_vals).max() > 1e-8:
                            c_dom = float(diag_vals[int(np.argmax(np.abs(diag_vals)))])
                        else:
                            flat_i = int(np.argmax(np.abs(b_live)))
                            c_dom = float(b_live.reshape(-1)[flat_i])
                        if c_dom < -1e-8:
                            ly.B[h, q_idx] = (-b_live).astype(np.float32)
                            ly.ov[h, :, 2] = (-ly.ov[h, :, 2].astype(np.float64)).astype(np.float32)
                        b_rows = ly.B[h, q_idx]
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                            np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            ly.B[h, q_idx[is_one_e]] = e_rows[is_one_e]

        # Exact 0-KL router cleanup: dead sublayers drop their routers, live routers center bias
        if ly.attn_router is not None:
            ly.attn_router = _zero_router(ly.attn_router) if not _mixer_alive(ly) else _center_router(ly.attn_router)
        if ly.mlp_router is not None:
            mlp_alive_l = bool(M > 0 and ly.mlp[:, 2].any())
            ly.mlp_router = _zero_router(ly.mlp_router) if not mlp_alive_l else _center_router(ly.mlp_router)

    if layer_idx is None and out.readout_router is not None:
        out.readout_router = _center_router(out.readout_router)

    if center_reads and out.out > 1:
        r_mu = out.reads.mean(axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
        if np.any(r_mu != 0.0):
            r_c = out.reads - r_mu
            # Do not densify already-sparse clean readouts (e.g. one-hot / binary single-slot readouts)
            if int(np.count_nonzero(r_c)) <= int(np.count_nonzero(out.reads)):
                out.reads = r_c
    return out


def _finalize_stage_gauge(lst: Listing, out: Listing, init_out: Listing) -> Listing:
    """Canonicalize ONLY layers modified by a stage (already private copies, never aliasing `init_out`)."""
    if out is init_out:
        return lst
    edited = [l for l, ly in enumerate(out.layers) if ly is not init_out.layers[l]]
    return canonicalize_gauge(out, center_reads=False, _copy_io=False, in_place=True, layers=edited)


def _constant_anchor_slot_from_resid(r_emb: torch.Tensor, d: int) -> int | None:
    """Slot with a genuinely near-constant nonzero mean embedding (`one_slot`) from `[B, T, d]`."""
    emb = r_emb.reshape(-1, d).float()
    mu = _np32(emb.mean(0))
    sd = _np32(emb.std(0))
    abs_mu = np.abs(mu)
    max_rms = float(np.sqrt(np.mean(mu * mu + sd * sd)))
    if max_rms <= 1e-6:
        return None
    strong = abs_mu > 1e-3 * max_rms
    # Prefer strictly near-constant slots (`sd < 0.2 * |mu|`), picking largest `|mu|`
    strict = strong & (sd < 0.2 * abs_mu)
    if strict.any():
        idx = np.flatnonzero(strict)
        return int(idx[int(np.argmax(abs_mu[idx]))])
    # Mild fallback (`sd < 0.5 * |mu|`), maximizing signal-to-variation ratio
    mild = strong & (sd < 0.5 * abs_mu)
    if mild.any():
        idx = np.flatnonzero(mild)
        score = abs_mu[idx] / (sd[idx] + 0.1 * abs_mu[idx])
        return int(idx[int(np.argmax(score))])
    return None


def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with a genuinely near-constant nonzero mean embedding (`one_slot`), guarding against
    picking a high-variance non-zero-mean input coordinate over a true constant bias slot."""
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes)
    return _constant_anchor_slot_from_resid(emb, d)


def _norm_resid(run: Run, site: str) -> torch.Tensor:
    r = run.resid[site]
    return F.rms_norm(r, (r.shape[-1],), None, EPS)


def _is_snapped_open_gate(gate_vec: np.ndarray, one_slot: int | None, nr_one: float) -> bool:
    """Purely structural check (no extra threshold): True iff `snap_units` snapped this unit's
    gate vector to a single positive-pre-activation entry along `one_slot`."""
    if one_slot is None or abs(nr_one) < 0.05:
        return False
    return int(np.count_nonzero(gate_vec)) == 1 and float(gate_vec[one_slot]) * nr_one > 1.5


def _prune_bgdn_ov_layer(
    lst: Listing,
    run: Run,
    l: int,
    keep_ov: set[tuple[int, int]],
    *,
    compensate: bool = True,
) -> Listing:
    """Keep only `(h, u) in keep_ov` OV units in layer `l`. For bGDN heads where at least one OV
    unit was dropped, optionally compensate surviving `ov_write` vectors for the `RMSNorm_D(out_raw)`
    denominator shift `sqrt(mean(o_kept^2) / mean(o_all^2))`."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    H, D = ly.heads, ly.head_dim
    o_l = run.layers[l]["o"] if (compensate and ly.mixer == "bgdn" and l < len(run.layers)) else None

    was_live_m = ly.ov.any(axis=(-2, -1))
    if ly.mixer == "bgdn":
        was_live_m = was_live_m | ly.v_conv.any(axis=-1)
    keep_m = np.zeros((H, D), dtype=bool)
    for h, u in keep_ov:
        keep_m[h, u] = True
    drop_m = was_live_m & (~keep_m)
    if drop_m.any():
        ly.ov[drop_m] = 0.0
        if ly.mixer == "bgdn":
            ly.v_conv[drop_m] = 0.0

    ov_w_any = ly.ov[:, :, 2].any(axis=-1)
    for h in range(H):
        if not ov_w_any[h].any():
            _zero_head(ly, h)
        elif compensate and ly.mixer == "bgdn" and drop_m[h].any() and o_l is not None:
            kept_h = np.flatnonzero(was_live_m[h] & keep_m[h]).tolist()
            if kept_h:
                was_live_h = np.flatnonzero(was_live_m[h]).tolist()
                o_h = o_l[:, :, h]
                tot = o_h[..., was_live_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                kept_e = o_h[..., kept_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                ratio = float(torch.sqrt((kept_e + EPS) / (tot + EPS)).item())
                if ratio != 1.0:
                    w_live = kept_h
                    ly.ov[h, w_live, 2] = (ly.ov[h, w_live, 2].astype(np.float64) * ratio).astype(np.float32)
    return out


def _prune_k_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` K channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all K channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for j in range(D):
                _zero_k_unit(ly, h, j)
            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        Wk = _to_like(ly.k[h], nr)
        ks = F.silu(nr @ Wk.T)
        ks_sq = ks.pow(2)
        tot = ks_sq.mean()
        kept_sum = ks_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for j in range(D):
        if j not in keep_set:
            _zero_k_unit(ly, h, j)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in range(D):
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _prune_q_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` Q channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all Q channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for i in range(D):
                _zero_q_unit(ly, h, i)
            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        at = slice(-1, None) if (out.readout == "last" and l == out.n_layers - 1) else slice(None)
        Wq = _to_like(ly.q[h], nr)
        qs = F.silu(nr[:, at] @ Wq.T)
        qs_sq = qs.pow(2)
        tot = qs_sq.mean()
        kept_sum = qs_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for i in range(D):
        if i not in keep_set:
            _zero_q_unit(ly, h, i)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in keep_idx:
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _basis_is_unprivileged(acts: torch.Tensor, *, n_rot: int = 4) -> bool:
    """Return True iff activations `[N, k]` show no excess-kurtosis basis privilege over
    deterministic Haar orthogonal rotations (same metric as `inspect.py`)."""
    k = acts.shape[-1]
    if k <= 1:
        return True
    acts_cpu = acts.detach().cpu().double()
    raw_k = excess_kurtosis(acts_cpu)
    raw_v = raw_k[~torch.isnan(raw_k)]
    if raw_v.numel() == 0:
        return True
    raw_med = float(torch.quantile(raw_v, 0.5).item())
    raw_p90 = float(torch.quantile(raw_v, 0.9).item())
    raw_max = float(raw_v.max().item())

    gen = torch.Generator().manual_seed(0)
    rots = [random_orthogonal(k, generator=gen) for _ in range(n_rot)]
    R_all = torch.cat(rots, dim=1)
    all_rk = excess_kurtosis(acts_cpu @ R_all).reshape(n_rot, k)
    rot_meds, rot_p90s, rot_maxs = [], [], []
    for ri in range(n_rot):
        rv = all_rk[ri][~torch.isnan(all_rk[ri])]
        if rv.numel() == 0:
            continue
        rot_meds.append(float(torch.quantile(rv, 0.5).item()))
        rot_p90s.append(float(torch.quantile(rv, 0.9).item()))
        rot_maxs.append(float(rv.max().item()))
    if not rot_meds:
        return True
    r_med = float(np.mean(rot_meds))
    r_p90 = float(np.mean(rot_p90s))
    r_max = float(np.mean(rot_maxs))
    return (raw_med <= r_med + 0.25) and (raw_p90 <= r_p90 + 0.50) and (raw_max <= max(3.0, r_max + 1.5))

