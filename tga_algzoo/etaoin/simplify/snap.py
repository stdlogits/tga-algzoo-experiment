"""Stage 3a unit snapping and Stage 3b kurtosis-guarded SVD subset realignment."""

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

from .eval import (
    _BoundOk,
    _FastEval,
    _accept,
    _accept_split_batch,
    _bgdn_layer_alpha_beta,
    _get_layer_attn_cache,
    _get_run,
    _np32,
    _np64,
    _ok,
    _to_like,
)
from .gauge import (
    _basis_is_unprivileged,
    _cleanup_dead_kq,
    _eye_row,
    _finalize_stage_gauge,
    _fold_bgdn_const_alpha,
    _folded_bgdn_dt_bias,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _prune_k_head,
    _prune_q_head,
    _site_constant_slot,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
)


def _stage_snap_units(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3a:
    1. Always-closed OV (`sigmoid(g) < 0.02`) & MLP (`g < -6.0`) units -> 0.
    2. Always-closed K/Q (`pre < -6.0`) and (for bTGA) key-constant K channels -> 0.
    3. Constant-open OV gates -> 1-term per-site constant slot.
    4. Constant-gate MLP units -> 1-term per-site constant slot.
    5. Constant-Q/V (bTGA) and constant-up (MLP) reads -> 1-term per-site constant slot,
       plus bTGA `gamma ≈ 1` and bGDN `B_h` global-scale / near-1 diagonal snapping.
    6. bGDN constant `alpha` (fold mean into `dt_bias`, zero `a_read`), constant `beta`
       (zero `b_read` if `~1`, else 1-term per-site constant slot), single-tap lag-`k`
       depthwise conv snapping, constant pre-conv Q/K/V reads, and constant-input conv collapse.
    7. Collinear SwiGLU snapping (`gate ≈ c * up`).
    """
    init_out = out = lst
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run = _get_run(ok_fn, out, x, cache_mode="resid_only")
    run_dirty = False
    L, M, d = out.n_layers, out.mlp_dim, out.d

    def _fresh_run(*, resid_site: str | None = None) -> Run:
        nonlocal run, run_dirty
        if ev is not None:
            run = ev.ensure_run(out, resid_site=resid_site, cache_mode="resid_only")
            run_dirty = False
            return run
        if run_dirty:
            run = _get_run(ok_fn, out, x)
            run_dirty = False
        return run

    # 1. Always-closed OV & MLP units -> 0 (vectorized scan per layer, per-unit split-batch)
    prep_3a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    closed_ov_by_l: dict[int, list[tuple[float, int, int]]] = {}
    closed_m_by_l: dict[int, list[tuple[float, int]]] = {}
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        H, D = ly.heads, ly.head_dim
        pl = prep_3a.layers[l] if prep_3a is not None else None
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        if ly.ov.any():
            live_ov = [(h, u) for h in range(H) for u in range(D) if ly.ov[h, u].any()]
            if live_ov:
                Wg = None
                closed_in_l: list[tuple[float, int, int]] = []
                if pl is not None and pl.mixer_alive and pl.W_g_sub is not None:
                    if ly.mixer == "bgdn":
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        if all(h in h_to_hi for h, _ in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(len(pl.live_heads), D)
                            closed_in_l = [
                                (float(gmax_sub[h_to_hi[h], u]), h, u)
                                for h, u in live_ov
                                if float(gmax_sub[h_to_hi[h], u]) < 0.02
                            ]
                            Wg = pl.W_g_sub
                    else:
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        u_to_oi = {uu: oi for oi, uu in enumerate(pl.live_ov_cols)}
                        if all(h in h_to_hi and u in u_to_oi for h, u in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(
                                len(pl.live_heads), len(pl.live_ov_cols)
                            )
                            closed_in_l = [
                                (float(gmax_sub[h_to_hi[h], u_to_oi[u]]), h, u)
                                for h, u in live_ov
                                if float(gmax_sub[h_to_hi[h], u_to_oi[u]]) < 0.02
                            ]
                            Wg = pl.W_g_sub
                if Wg is None:
                    Wg_t = _to_like(np.stack([ly.ov[h, u, 0] for h, u in live_ov], axis=0), nr_a)
                    gp_all = nr_a[:, at] @ Wg_t.T  # [B, Tq, K]
                    gmax = _np32(torch.sigmoid(gp_all).amax(dim=(0, 1)))
                    closed_in_l = [
                        (float(gmax[idx]), live_ov[idx][0], live_ov[idx][1])
                        for idx in np.flatnonzero(gmax < 0.02).tolist()
                    ]
                if closed_in_l:
                    closed_in_l.sort(key=lambda t: t[0])
                    closed_ov_by_l[l] = closed_in_l
        if M > 0 and ly.mlp.any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            live_m = [u for u in range(M) if ly.mlp[u].any()]
            if live_m:
                if (
                    pl is not None
                    and pl.mlp_alive
                    and pl.W_mlp_gu_sub is not None
                    and len(pl.live_mlp) == len(live_m)
                    and list(pl.live_mlp) == live_m
                ):
                    Wg_m = pl.W_mlp_gu_sub[: len(live_m)]
                else:
                    Wg_m = _to_like(ly.mlp[live_m, 0], nr_m)
                gmax_m = _np32((nr_m @ Wg_m.T).amax(dim=(0, 1)))
                cm = [
                    (float(gmax_m[idx]), live_m[idx])
                    for idx in np.flatnonzero(gmax_m < -6.0).tolist()
                ]
                if cm:
                    cm.sort(key=lambda t: t[0])
                    closed_m_by_l[l] = cm

    for l in sorted(set(closed_ov_by_l) | set(closed_m_by_l)):
        if l in closed_ov_by_l:
            items_ov = closed_ov_by_l[l]
            site_a = f"L{l} attn"
            is_bgdn = out.layers[l].mixer == "bgdn"
            if is_bgdn:
                run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
                run_dirty = False
                o_run_l: Run | None = (
                    Run(layers=[{"o": ld_l["o"]} if idx_l == l else {} for idx_l in range(L)])
                    if "o" in ld_l
                    else run
                )
                del ld_l
            else:
                run = _fresh_run(resid_site=site_a)
                o_run_l = None
            accepted_ov: set[tuple[int, int]] = set()

            def _try_closed_ov(
                batch,
                *,
                _l: int = l,
                _site: str = site_a,
                _bgdn: bool = is_bgdn,
                _o_run: Run | None = o_run_l,
            ):
                ly_cur = out.layers[_l]
                H_c, D_c = ly_cur.heads, ly_cur.head_dim
                drop_set = {
                    (h, u)
                    for _, h, u in batch
                    if ly_cur.ov[h, u].any() or (_bgdn and ly_cur.v_conv[h, u].any())
                }
                if not drop_set:
                    return None
                if not _bgdn:
                    c = out.copy(layers={_l}, copy_io=False)
                    ly_c = c.layers[_l]
                    for h, u in drop_set:
                        _zero_ov_unit(ly_c, h, u)
                    for h in range(H_c):
                        if not _head_alive(ly_c, h):
                            _zero_head(ly_c, h)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None
                assert _o_run is not None
                keep_ov = {
                    (hh, uu)
                    for hh in range(H_c)
                    for uu in range(D_c)
                    if (hh, uu) not in drop_set
                    and (ly_cur.ov[hh, uu].any() or ly_cur.v_conv[hh, uu].any())
                }
                c_comp = _prune_bgdn_ov_layer(out, _o_run, _l, keep_ov, compensate=True)
                if _ok(ok_fn, c_comp, start_site=_site, edit_layer=_l):
                    return c_comp
                c_raw = _prune_bgdn_ov_layer(out, _o_run, _l, keep_ov, compensate=False)
                if not np.array_equal(c_comp.layers[_l].ov[:, :, 2], c_raw.layers[_l].ov[:, :, 2]):
                    if _ok(ok_fn, c_raw, start_site=_site, edit_layer=_l):
                        return c_raw
                return None

            def _commit_closed_ov(batch, c, *, _site: str = site_a, _l: int = l):
                nonlocal out, run_dirty
                out = c
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                run_dirty = True
                accepted_ov.update((h, u) for _, h, u in batch)

            _accept_split_batch(items_ov, _try_closed_ov, _commit_closed_ov)
            del _try_closed_ov, _commit_closed_ov, o_run_l

            if is_bgdn:
                # Fallback for bGDN closed OV units whose v/v_conv acts as output_norm ballast:
                # zero ONLY gate (`ov[h, u, 0]`) and write (`ov[h, u, 2]`), preserving `v`/`v_conv`!
                rem_ov = [
                    it
                    for it in items_ov
                    if (it[1], it[2]) not in accepted_ov
                    and (out.layers[l].ov[it[1], it[2], 0].any() or out.layers[l].ov[it[1], it[2], 2].any())
                ]
                if rem_ov:
                    def _try_closed_ov_bal(batch, *, _l: int = l, _site: str = site_a):
                        ly_cur = out.layers[_l]
                        pairs = [
                            (h, u)
                            for _, h, u in batch
                            if ly_cur.ov[h, u, 0].any() or ly_cur.ov[h, u, 2].any()
                        ]
                        if not pairs:
                            return None
                        c_bal = out.copy(layers={_l}, copy_io=False)
                        ly_b = c_bal.layers[_l]
                        for h, u in pairs:
                            ly_b.ov[h, u, 0] = 0.0
                            ly_b.ov[h, u, 2] = 0.0
                        for h in range(ly_b.heads):
                            if not _head_alive(ly_b, h):
                                _zero_head(ly_b, h)
                        return c_bal if _ok(ok_fn, c_bal, start_site=_site, edit_layer=_l) else None

                    def _commit_closed_ov_bal(batch, c, *, _site: str = site_a, _l: int = l):
                        nonlocal out, run_dirty
                        out = c
                        _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                        run_dirty = True

                    _accept_split_batch(rem_ov, _try_closed_ov_bal, _commit_closed_ov_bal)

        if l in closed_m_by_l:
            items_m = closed_m_by_l[l]
            site_m = f"L{l} mlp"
            run = _fresh_run(resid_site=site_m)

            def _try_closed_m(batch, *, _l: int = l, _site: str = site_m):
                us = [u for _, u in batch if out.layers[_l].mlp[u].any()]
                if not us:
                    return None
                c = out.copy(layers={_l}, copy_io=False)
                c.layers[_l].mlp[us] = 0.0
                return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

            def _commit_closed_m(batch, c, *, _site: str = site_m, _l: int = l):
                nonlocal out, run_dirty
                out = c
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                run_dirty = True

            _accept_split_batch(items_m, _try_closed_m, _commit_closed_m)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only), per-unit split-batch
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        prep_step2 = ev.ensure_prep(out, logits_only=True) if ev is not None else None
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        pl = prep_step2.layers[l] if prep_step2 is not None else None
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        if not live_hs:
            continue

        drop_k_items: list[tuple[tuple[int, float], int, int]] = []
        drop_q_items: list[tuple[float, int, int]] = []
        if ly.mixer == "btga":
            live_k_pairs = [(h, u) for h in live_hs for u in range(D) if ly.k[h, u].any()]
            if live_k_pairs:
                k_pre_all = None
                if pl is not None and pl.mixer_alive and not pl.all_uniform and pl.W_k_sub is not None:
                    h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                    u_to_ki = {uu: ki for ki, uu in enumerate(pl.live_k_cols)}
                    if all(h in h_to_hi and u in u_to_ki for h, u in live_k_pairs):
                        Kl = len(pl.live_k_cols)
                        k_pre_sub = nr_a @ pl.W_k_sub.T
                        kmax_sub = _np32(k_pre_sub.amax(dim=(0, 1))).reshape(len(pl.live_heads), Kl)
                        ks_sub = F.silu(k_pre_sub)
                        k_rms_sub = _np32(ks_sub.float().square().mean(dim=(0, 1)).sqrt()).reshape(len(pl.live_heads), Kl)
                        if ks_sub.shape[1] > 1:
                            k_std_sub = _np32(ks_sub.float().std(dim=1, unbiased=False).square().mean(dim=0).sqrt()).reshape(len(pl.live_heads), Kl)
                        else:
                            k_std_sub = np.zeros_like(k_rms_sub)
                        for h, u in live_k_pairs:
                            hi_k, ki_k = h_to_hi[h], u_to_ki[u]
                            km = float(kmax_sub[hi_k, ki_k])
                            k_rms = float(k_rms_sub[hi_k, ki_k])
                            k_sd = float(k_std_sub[hi_k, ki_k])
                            if km < -6.0:
                                drop_k_items.append(((0, km), h, u))
                            elif k_rms > 1e-8 and k_sd < 0.02 * k_rms:
                                drop_k_items.append(((1, k_sd / k_rms), h, u))
                        k_pre_all = k_pre_sub
                if k_pre_all is None:
                    Wk = _to_like(np.stack([ly.k[h, u] for h, u in live_k_pairs], axis=0), nr_a)
                    k_pre_all = nr_a @ Wk.T
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    ks_all = F.silu(k_pre_all)
                    k_rms_all = _np32(ks_all.float().square().mean(dim=(0, 1)).sqrt())
                    if ks_all.shape[1] > 1:
                        k_seq_std_all = _np32(ks_all.float().std(dim=1, unbiased=False).square().mean(dim=0).sqrt())
                    else:
                        k_seq_std_all = np.zeros(len(live_k_pairs))
                    for idx, (h, u) in enumerate(live_k_pairs):
                        km = float(kmax[idx])
                        k_rms = float(k_rms_all[idx])
                        k_sd = float(k_seq_std_all[idx])
                        if km < -6.0:
                            drop_k_items.append(((0, km), h, u))
                        elif k_rms > 1e-8 and k_sd < 0.02 * k_rms:
                            drop_k_items.append(((1, k_sd / k_rms), h, u))

            live_q_pairs = [(h, u) for h in live_hs for u in range(D) if ly.q[h, u].any()]
            if live_q_pairs:
                qmax_done = False
                if pl is not None and pl.mixer_alive and not pl.all_uniform and pl.W_q_sub is not None:
                    h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                    u_to_qi = {uu: qi for qi, uu in enumerate(pl.live_q_cols)}
                    if all(h in h_to_hi and u in u_to_qi for h, u in live_q_pairs):
                        Ql = len(pl.live_q_cols)
                        qmax_sub = _np32((nr_a[:, at] @ pl.W_q_sub.T).amax(dim=(0, 1))).reshape(len(pl.live_heads), Ql)
                        for h, u in live_q_pairs:
                            qm = float(qmax_sub[h_to_hi[h], u_to_qi[u]])
                            if qm < -6.0:
                                drop_q_items.append((qm, h, u))
                        qmax_done = True
                if not qmax_done:
                    Wq = _to_like(np.stack([ly.q[h, u] for h, u in live_q_pairs], axis=0), nr_a)
                    qmax = _np32((nr_a[:, at] @ Wq.T).amax(dim=(0, 1)))
                    for idx, (h, u) in enumerate(live_q_pairs):
                        qm = float(qmax[idx])
                        if qm < -6.0:
                            drop_q_items.append((qm, h, u))
        else:  # bgdn: 1 batched GPU pass per layer reusing pl.W_all_sub / pl.qkv_conv_sub!
            if pl is not None and pl.mixer_alive and pl.W_all_sub is not None and pl.qkv_conv_sub is not None:
                lh_g = list(pl.live_heads)
                Hl_g = len(lh_g)
                HlD_g = Hl_g * D
                qk_lin = nr_a @ pl.W_all_sub[: 2 * HlD_g].T
                qk_pre = _causal_depthwise_conv(qk_lin, pl.qkv_conv_sub[: 2 * HlD_g])
            else:
                lh_g = live_hs
                Hl_g = len(lh_g)
                HlD_g = Hl_g * D
                W_qk = _to_like(
                    np.concatenate([ly.q[lh_g].reshape(HlD_g, d), ly.k[lh_g].reshape(HlD_g, d)], axis=0), nr_a
                )
                qk_conv = _to_like(
                    np.concatenate(
                        [ly.q_conv[lh_g].reshape(HlD_g, out.conv_size), ly.k_conv[lh_g].reshape(HlD_g, out.conv_size)],
                        axis=0,
                    ),
                    nr_a,
                )
                qk_pre = _causal_depthwise_conv(nr_a @ W_qk.T, qk_conv)
            q_pre_l, k_pre_l = qk_pre.split(HlD_g, dim=-1)
            qmax_l = _np32(q_pre_l[:, at].amax(dim=(0, 1))).reshape(Hl_g, D)
            kmax_l = _np32(k_pre_l.amax(dim=(0, 1))).reshape(Hl_g, D)
            for hi_g, h in enumerate(lh_g):
                for u in range(D):
                    if ly.k[h, u].any() and float(kmax_l[hi_g, u]) < -6.0:
                        drop_k_items.append(((0, float(kmax_l[hi_g, u])), h, u))
                    if ly.q[h, u].any() and float(qmax_l[hi_g, u]) < -6.0:
                        drop_q_items.append((float(qmax_l[hi_g, u]), h, u))

        if drop_k_items:
            drop_k_items.sort(key=lambda t: t[0])
            comps_k = (True, False) if ly.mixer == "btga" else (False,)

            def _try_drop_k(batch, *, _l: int = l, _site: str = site_a, _D: int = D, _nr_a=nr_a, _comps=comps_k):
                by_h: dict[int, set[int]] = {}
                ly_cur = out.layers[_l]
                for _, h_b, u_b in batch:
                    if ly_cur.k[h_b, u_b].any():
                        by_h.setdefault(h_b, set()).add(u_b)
                if not by_h:
                    return None
                for comp in _comps:
                    cand = out
                    for h_b, drop_us in by_h.items():
                        alive_k = [u for u in range(_D) if cand.layers[_l].k[h_b, u].any()]
                        keep_k = [u for u in alive_k if u not in drop_us]
                        cand = _prune_k_head(cand, run, _l, h_b, keep_k, compensate=comp, nr_a=_nr_a)
                    if _ok(ok_fn, cand, start_site=_site, edit_layer=_l):
                        return cand
                return None

            def _commit_drop_k(batch, cand, *, _l: int = l, _site: str = site_a):
                nonlocal out, ly, run_dirty
                out = cand
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                ly = out.layers[_l]
                run_dirty = True

            _accept_split_batch(drop_k_items, _try_drop_k, _commit_drop_k)

        if drop_q_items:
            drop_q_items.sort(key=lambda t: t[0])
            comps_q = (True, False) if ly.mixer == "btga" else (False,)

            def _try_drop_q(batch, *, _l: int = l, _site: str = site_a, _D: int = D, _nr_a=nr_a, _comps=comps_q):
                by_h: dict[int, set[int]] = {}
                ly_cur = out.layers[_l]
                for _, h_b, u_b in batch:
                    if ly_cur.q[h_b, u_b].any():
                        by_h.setdefault(h_b, set()).add(u_b)
                if not by_h:
                    return None
                for comp in _comps:
                    cand = out
                    for h_b, drop_us in by_h.items():
                        alive_q = [u for u in range(_D) if cand.layers[_l].q[h_b, u].any()]
                        keep_q = [u for u in alive_q if u not in drop_us]
                        cand = _prune_q_head(cand, run, _l, h_b, keep_q, compensate=comp, nr_a=_nr_a)
                    if _ok(ok_fn, cand, start_site=_site, edit_layer=_l):
                        return cand
                return None

            def _commit_drop_q(batch, cand, *, _l: int = l, _site: str = site_a):
                nonlocal out, ly, run_dirty
                out = cand
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                ly = out.layers[_l]
                run_dirty = True

            _accept_split_batch(drop_q_items, _try_drop_q, _commit_drop_q)

    # 3. Constant-open OV gates -> 1-term per-site constant slot (per-unit split-batch per layer)
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if not ly.ov.any():
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        slot_info = _site_constant_slot(nr_a[:, at])
        if slot_info is None:
            continue
        site_slot, nr_one = slot_info
        cand_ov = [
            (h, u)
            for h in range(H)
            for u in range(D)
            if ly.ov[h, u, 2].any() and not _is_snapped_open_gate(ly.ov[h, u, 0], site_slot, nr_one)
        ]
        if not cand_ov:
            continue
        Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in cand_ov], axis=0), nr_a)
        gp = nr_a[:, at] @ Wg.T
        g = torch.sigmoid(gp)
        g_mu = _np32(g.mean(dim=(0, 1)))
        g_sd = _np32(g.reshape(-1, len(cand_ov)).std(dim=0, unbiased=False))
        gp_mu = _np32(gp.mean(dim=(0, 1)))
        ov_items: list[tuple[float, int, int, float]] = [
            (float(g_sd[idx]), h, u, float(gp_mu[idx]) / nr_one)
            for idx, (h, u) in enumerate(cand_ov)
            if float(g_mu[idx]) > 0.90 and float(g_sd[idx]) < 0.03
        ]
        if ov_items:
            ov_items.sort(key=lambda t: t[0])

            def _try_ov_gate(batch, *, _l: int = l, _site: str = site_a, _slot: int = site_slot):
                c = out.copy(layers={_l}, copy_io=False)
                for _, h_b, u_b, val in batch:
                    c.layers[_l].ov[h_b, u_b, 0] = 0.0
                    c.layers[_l].ov[h_b, u_b, 0, _slot] = np.float32(val)
                return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

            def _commit_ov_gate(batch, c, *, _l: int = l, _site: str = site_a):
                nonlocal out, run_dirty
                out = c
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                run_dirty = True

            _accept_split_batch(ov_items, _try_ov_gate, _commit_ov_gate)

    # 4. Constant-gate MLP units -> 1-term per-site constant slot (per-unit split-batch per layer)
    if M > 0:
        for l in range(L):
            if layer_set is not None and l not in layer_set:
                continue
            ly = out.layers[l]
            if not ly.mlp.any():
                continue
            site_m = f"L{l} mlp"
            run = _fresh_run(resid_site=site_m)
            nr_m = _norm_resid(run, site_m)
            slot_info = _site_constant_slot(nr_m)
            if slot_info is None:
                continue
            site_slot, nr_one = slot_info
            cand_m = [
                u for u in range(M)
                if ly.mlp[u].any() and not _is_snapped_open_gate(ly.mlp[u, 0], site_slot, nr_one)
            ]
            if not cand_m:
                continue
            Wg_m = _to_like(ly.mlp[cand_m, 0], nr_m)
            gp = (nr_m @ Wg_m.T).reshape(-1, len(cand_m))
            mu_all = _np32(gp.mean(dim=0))
            sd_all = _np32(gp.std(dim=0, unbiased=False))
            mlp_items: list[tuple[float, int, float]] = []
            for idx, u in enumerate(cand_m):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 1.5 and sd < 0.03 * mu:
                    mlp_items.append((sd / mu, u, mu / nr_one))
            if mlp_items:
                mlp_items.sort(key=lambda t: t[0])

                def _try_mlp_gate(batch, *, _l: int = l, _site: str = site_m, _slot: int = site_slot):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, u_b, val in batch:
                        c.layers[_l].mlp[u_b, 0] = 0.0
                        c.layers[_l].mlp[u_b, 0, _slot] = np.float32(val)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_mlp_gate(batch, c, *, _l: int = l, _site: str = site_m):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(mlp_items, _try_mlp_gate, _commit_mlp_gate)

    # 5. Constant-Q channels on bTGA layers (`key`-only score factors) -> 1-term per-site constant slot
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if ly.mixer != "btga" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        slot_info = _site_constant_slot(nr_a[:, at])
        if slot_info is None:
            continue
        site_slot, nr_one = slot_info
        cand_q = [
            (h, u)
            for h in range(H)
            for u in range(D)
            if ly.q[h, u].any()
            and not (int(np.count_nonzero(ly.q[h, u])) == 1 and ly.q[h, u, site_slot] != 0.0)
        ]
        if not cand_q:
            continue
        Wq = _to_like(np.stack([ly.q[h, u] for h, u in cand_q], axis=0), nr_a)
        qp = (nr_a[:, at] @ Wq.T).reshape(-1, len(cand_q))
        mu_all = _np32(qp.mean(dim=0))
        sd_all = _np32(qp.std(dim=0, unbiased=False))
        q_items: list[tuple[float, int, int, float]] = []
        for idx, (h, u) in enumerate(cand_q):
            mu, sd = float(mu_all[idx]), float(sd_all[idx])
            if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                q_items.append((sd / abs(mu), h, u, mu / nr_one))
        if q_items:
            q_items.sort(key=lambda t: t[0])

            def _try_q_snap(batch, *, _l: int = l, _site: str = site_a, _slot: int = site_slot):
                c = out.copy(layers={_l}, copy_io=False)
                for _, h_b, u_b, val in batch:
                    c.layers[_l].q[h_b, u_b] = 0.0
                    c.layers[_l].q[h_b, u_b, _slot] = np.float32(val)
                return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

            def _commit_q_snap(batch, c, *, _l: int = l, _site: str = site_a):
                nonlocal out, run_dirty
                out = c
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                run_dirty = True

            _accept_split_batch(q_items, _try_q_snap, _commit_q_snap)

    # 5b. Constant-v (bTGA) and constant-up (MLP) reads -> 1-term per-site constant slot
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if ly.mixer != "btga" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        nr_a = _norm_resid(run, site_a)
        slot_info = _site_constant_slot(nr_a)
        if slot_info is None:
            continue
        site_slot, nr_one = slot_info
        cand_v = [
            (h, u)
            for h in range(H)
            for u in range(D)
            if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
        ]
        if not cand_v:
            continue
        Wv = _to_like(np.stack([ly.ov[h, u, 1] for h, u in cand_v], axis=0), nr_a)
        vp = (nr_a @ Wv.T).reshape(-1, len(cand_v))
        mu_all = _np32(vp.mean(dim=0))
        sd_all = _np32(vp.std(dim=0, unbiased=False))
        v_items: list[tuple[float, int, int, float]] = []
        for idx, (h, u) in enumerate(cand_v):
            mu, sd = float(mu_all[idx]), float(sd_all[idx])
            if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                v_items.append((sd / abs(mu), h, u, mu / nr_one))
        if v_items:
            v_items.sort(key=lambda t: t[0])

            def _try_v_snap(batch, *, _l: int = l, _site: str = site_a, _slot: int = site_slot):
                c = out.copy(layers={_l}, copy_io=False)
                for _, h_b, u_b, val in batch:
                    c.layers[_l].ov[h_b, u_b, 1] = 0.0
                    c.layers[_l].ov[h_b, u_b, 1, _slot] = np.float32(val)
                return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

            def _commit_v_snap(batch, c, *, _l: int = l, _site: str = site_a):
                nonlocal out, run_dirty
                out = c
                _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                run_dirty = True

            _accept_split_batch(v_items, _try_v_snap, _commit_v_snap)

    if M > 0:
        for l in range(L):
            if layer_set is not None and l not in layer_set:
                continue
            ly = out.layers[l]
            if not ly.mlp[:, 2].any():
                continue
            site_m = f"L{l} mlp"
            run = _fresh_run(resid_site=site_m)
            nr_m = _norm_resid(run, site_m)
            slot_info = _site_constant_slot(nr_m)
            if slot_info is None:
                continue
            site_slot, nr_one = slot_info
            cand_u = [
                u for u in range(M)
                if ly.mlp[u, 2].any() and int(np.count_nonzero(ly.mlp[u, 1])) > 1
            ]
            if not cand_u:
                continue
            Wu_m = _to_like(ly.mlp[cand_u, 1], nr_m)
            up_p = (nr_m @ Wu_m.T).reshape(-1, len(cand_u))
            mu_all = _np32(up_p.mean(dim=0))
            sd_all = _np32(up_p.std(dim=0, unbiased=False))
            up_items: list[tuple[float, int, float]] = []
            for idx, u in enumerate(cand_u):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                    up_items.append((sd / abs(mu), u, mu / nr_one))
            if up_items:
                up_items.sort(key=lambda t: t[0])

                def _try_up_snap(batch, *, _l: int = l, _site: str = site_m, _slot: int = site_slot):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, u_b, val in batch:
                        c.layers[_l].mlp[u_b, 1] = 0.0
                        c.layers[_l].mlp[u_b, 1, _slot] = np.float32(val)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_up_snap(batch, c, *, _l: int = l, _site: str = site_m):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(up_items, _try_up_snap, _commit_up_snap)

    # 5c. Snap bTGA `gamma ≈ 1.0` -> exact `1.0` and normalize bGDN `B_h` global scale & near-1 diagonal rows
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if not _mixer_alive(ly):
            continue
        site_a = f"L{l} attn"
        if ly.mixer == "btga":
            q_live = ly.q.any(axis=-1)
            snap_g = q_live & (ly.gamma != 1.0) & (np.abs(ly.gamma - 1.0) < 0.15)
            if snap_g.any():
                if ev is not None:
                    run = _fresh_run(resid_site=site_a)
                hs_g, us_g = np.nonzero(snap_g)
                g_items = [
                    (abs(float(ly.gamma[h_i, u_i]) - 1.0), int(h_i), int(u_i))
                    for h_i, u_i in zip(hs_g.tolist(), us_g.tolist())
                ]
                g_items.sort(key=lambda t: t[0])

                def _try_gamma(batch, *, _l: int = l, _site: str = site_a):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, h_b, u_b in batch:
                        c.layers[_l].gamma[h_b, u_b] = np.float32(1.0)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_gamma(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(g_items, _try_gamma, _commit_gamma)
        else:  # bgdn: per-head global-scale normalization, then per-unit near-1 diagonal row snapping
            H_b, D_b = ly.heads, ly.head_dim
            eye_Db = np.eye(D_b, dtype=np.float32)
            scale_items: list[tuple[float, int, np.ndarray, np.ndarray]] = []
            for h in range(H_b):
                if not _head_alive(ly, h):
                    continue
                q_live_h = ly.q[h].any(axis=-1)
                if not q_live_h.any():
                    continue
                q_idx = np.flatnonzero(q_live_h)
                b_live = ly.B[h, q_idx].astype(np.float64)
                diag_vals = np.array([b_live[ii, qi] for ii, qi in enumerate(q_idx)], dtype=np.float64)
                if np.abs(diag_vals).max() > 1e-8:
                    c_dom = float(diag_vals[int(np.argmax(np.abs(diag_vals)))])
                else:
                    c_dom = float(b_live.reshape(-1)[int(np.argmax(np.abs(b_live)))])
                if abs(c_dom) > 1e-8 and abs(abs(c_dom) - 1.0) > 1e-4:
                    b_norm = (b_live / abs(c_dom)).astype(np.float32)
                    e_rows = eye_Db[q_idx]
                    is_one_e = (np.count_nonzero(b_norm, axis=-1) == 1) & np.all(
                        np.isclose(b_norm, e_rows, atol=1e-6), axis=-1
                    )
                    if is_one_e.any():
                        b_norm[is_one_e] = e_rows[is_one_e]
                    scale_items.append((abs(abs(c_dom) - 1.0), h, q_idx, b_norm))
            if scale_items:
                if ev is not None:
                    run = _fresh_run(resid_site=site_a)
                scale_items.sort(key=lambda t: t[0])

                def _try_b_scale(batch, *, _l: int = l, _site: str = site_a):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, h_b, q_idx_b, b_norm_b in batch:
                        c.layers[_l].B[h_b, q_idx_b] = b_norm_b
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_b_scale(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(scale_items, _try_b_scale, _commit_b_scale)

            ly = out.layers[l]
            diag_items: list[tuple[float, int, int]] = []
            for h in range(H_b):
                if not _head_alive(ly, h):
                    continue
                q_idx = np.flatnonzero(ly.q[h].any(axis=-1))
                for qi in q_idx.tolist():
                    row = ly.B[h, qi]
                    if (
                        int(np.count_nonzero(row)) == 1
                        and row[qi] != 0.0
                        and abs(float(row[qi]) - 1.0) < 0.15
                        and float(row[qi]) != 1.0
                    ):
                        diag_items.append((abs(float(row[qi]) - 1.0), h, qi))
            if diag_items:
                if ev is not None:
                    run = _fresh_run(resid_site=site_a)
                diag_items.sort(key=lambda t: t[0])

                def _try_b_diag(batch, *, _l: int = l, _site: str = site_a, _eye=eye_Db):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, h_b, qi_b in batch:
                        c.layers[_l].B[h_b, qi_b] = _eye[qi_b]
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_b_diag(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(diag_items, _try_b_diag, _commit_b_diag)

    # 6. bGDN control & depthwise conv snapping
    if any(ly.mixer == "bgdn" and (layer_set is None or l in layer_set) for l, ly in enumerate(out.layers)):
        for l in range(L):
            if layer_set is not None and l not in layer_set:
                continue
            ly = out.layers[l]
            if ly.mixer != "bgdn" or not _mixer_alive(ly):
                continue
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            run = _fresh_run(resid_site=site_a)
            nr_a = _norm_resid(run, site_a)
            slot_info = _site_constant_slot(nr_a)
            site_slot, nr_one = slot_info if slot_info is not None else (None, 0.0)
            if ev is not None:
                pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                r_a = run.resid[site_a]
                if r_a.device != ev.device or r_a.dtype != ev.dtype:
                    r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                alpha_l, beta_l = _bgdn_layer_alpha_beta(ly, pl_l, r_a)
            else:
                alpha_l = run.layers[l]["alpha"]
                beta_l = run.layers[l]["beta"]
            af = alpha_l.float()
            bf = beta_l.float()
            g_abs_t = (-torch.log(af.clamp(min=1e-30, max=1.0))).mean(dim=(0, 1))
            ab_stats = _np64(
                torch.stack(
                    (
                        af.std(dim=(0, 1), unbiased=False),
                        bf.std(dim=(0, 1), unbiased=False),
                        bf.mean(dim=(0, 1)),
                        g_abs_t,
                    ),
                    dim=0,
                )
            )
            a_std_h, b_std_h, b_mu_h, g_abs_h = ab_stats[0], ab_stats[1], ab_stats[2], ab_stats[3]

            # 6a. Constant alpha -> exact log-alpha fit (`g_abs = mean(-log(alpha))`) into A_log=0, dt_bias'
            alpha_items: list[tuple[float, int, float]] = []
            for h in range(H):
                if _head_alive(ly, h) and ly.a_read[h].any() and float(a_std_h[h]) < 0.01:
                    g_abs = float(g_abs_h[h])
                    if g_abs <= 1e-10:
                        dt_new = -25.0
                    elif g_abs > 20.0:
                        dt_new = g_abs
                    else:
                        dt_new = math.log(math.expm1(g_abs))
                    alpha_items.append((float(a_std_h[h]), h, dt_new))
            if alpha_items:
                alpha_items.sort(key=lambda t: t[0])

                def _try_alpha(batch, *, _l: int = l, _site: str = site_a):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, h_b, dt_new in batch:
                        c.layers[_l].a_read[h_b] = 0.0
                        c.layers[_l].A_log[h_b] = np.float32(0.0)
                        c.layers[_l].dt_bias[h_b] = np.float32(dt_new)
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_alpha(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out, ly, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    ly = out.layers[_l]
                    run_dirty = True

                _accept_split_batch(alpha_items, _try_alpha, _commit_alpha)

            # 6b. Constant beta -> 0 (exact beta = 1) or 1-term per-site constant slot
            beta_zero_items: list[tuple[float, int]] = []
            for h in range(H):
                if (
                    _head_alive(ly, h)
                    and ly.b_read[h].any()
                    and float(b_std_h[h]) < 0.01
                    and abs(float(b_mu_h[h]) - 1.0) < 0.05
                ):
                    beta_zero_items.append((abs(float(b_mu_h[h]) - 1.0), h))
            if beta_zero_items:
                beta_zero_items.sort(key=lambda t: t[0])

                def _try_beta_zero(batch, *, _l: int = l, _site: str = site_a):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, h_b in batch:
                        c.layers[_l].b_read[h_b] = 0.0
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_beta_zero(batch, c, *, _l: int = l, _site: str = site_a):
                    nonlocal out, ly, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    ly = out.layers[_l]
                    run_dirty = True

                _accept_split_batch(beta_zero_items, _try_beta_zero, _commit_beta_zero)

            if site_slot is not None:
                cand_b_hs = [
                    h
                    for h in range(H)
                    if _head_alive(ly, h)
                    and ly.b_read[h].any()
                    and float(b_std_h[h]) < 0.01
                    and int(np.count_nonzero(ly.b_read[h])) > 1
                ]
                beta_slot_items: list[tuple[float, int, float]] = []
                if cand_b_hs:
                    Wb = _to_like(ly.b_read[cand_b_hs], nr_a)
                    raw_b_mus = _np32((nr_a @ Wb.T).mean(dim=(0, 1)))
                    for idx_b, h in enumerate(cand_b_hs):
                        beta_slot_items.append((float(b_std_h[h]), h, float(raw_b_mus[idx_b]) / nr_one))
                if beta_slot_items:
                    beta_slot_items.sort(key=lambda t: t[0])

                    def _try_beta_slot(batch, *, _l: int = l, _site: str = site_a, _slot: int = site_slot):
                        c = out.copy(layers={_l}, copy_io=False)
                        for _, h_b, val in batch:
                            c.layers[_l].b_read[h_b] = 0.0
                            c.layers[_l].b_read[h_b, _slot] = np.float32(val)
                        return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                    def _commit_beta_slot(batch, c, *, _l: int = l, _site: str = site_a):
                        nonlocal out, ly, run_dirty
                        out = c
                        _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                        ly = out.layers[_l]
                        run_dirty = True

                    _accept_split_batch(beta_slot_items, _try_beta_slot, _commit_beta_slot)

            # 6c. General single-tap lag-k depthwise conv snapping (per-channel split-batch!)
            if out.conv_size > 1:
                conv_items: list[tuple[float, str, int, int, int, float]] = []
                for attr_c in ("q_conv", "k_conv", "v_conv"):
                    conv_arr = getattr(ly, attr_c)
                    abs_c = np.abs(conv_arr)
                    dom_idx = np.argmax(abs_c, axis=-1)  # [H, D]
                    dom_val = np.take_along_axis(abs_c, dom_idx[..., None], axis=-1)[..., 0]
                    tot_sq = np.square(conv_arr.astype(np.float64)).sum(axis=-1)
                    other_norm = np.sqrt(np.maximum(0.0, tot_sq - np.square(dom_val.astype(np.float64))))
                    n_nz = np.count_nonzero(conv_arr, axis=-1)
                    snap_m = (n_nz > 1) & (dom_val > 0.0) & (other_norm < 0.25 * dom_val)
                    if snap_m.any():
                        hs, ds = np.nonzero(snap_m)
                        for hi_s, di_s in zip(hs.tolist(), ds.tolist()):
                            if not _head_alive(ly, hi_s):
                                continue
                            j_dom = int(dom_idx[hi_s, di_s])
                            val_dom = float(conv_arr[hi_s, di_s, j_dom])
                            ratio_c = float(other_norm[hi_s, di_s] / dom_val[hi_s, di_s])
                            conv_items.append((ratio_c, attr_c, hi_s, di_s, j_dom, val_dom))
                if conv_items:
                    conv_items.sort(key=lambda it: it[0])

                    def _try_conv_snap(batch, *, _l: int = l, _site: str = site_a):
                        c = out.copy(layers={_l}, copy_io=False)
                        c_ly = c.layers[_l]
                        for _, attr_c, h_i, u_i, j_dom, val_dom in batch:
                            arr_c = getattr(c_ly, attr_c)
                            arr_c[h_i, u_i] = 0.0
                            arr_c[h_i, u_i, j_dom] = np.float32(val_dom)
                        return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                    def _commit_conv_snap(batch, c, *, _l: int = l, _site: str = site_a):
                        nonlocal out, ly, run_dirty
                        out = c
                        _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                        ly = out.layers[_l]
                        run_dirty = True

                    _accept_split_batch(conv_items, _try_conv_snap, _commit_conv_snap)

            # 6d. Constant pre-conv Q/K/V reads -> 1-term per-site constant slot & constant-input conv collapse
            if site_slot is not None:
                qkv_items: list[tuple[float, str, int, int, float]] = []
                for label_r in ("q", "k", "v"):
                    if label_r == "v":
                        cand_u = [
                            (h, u)
                            for h in range(H)
                            if _head_alive(ly, h)
                            for u in range(D)
                            if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
                        ]
                        vecs = [ly.ov[h, u, 1] for h, u in cand_u]
                    else:
                        arr = getattr(ly, label_r)
                        cand_u = [
                            (h, u)
                            for h in range(H)
                            if _head_alive(ly, h)
                            for u in range(D)
                            if int(np.count_nonzero(arr[h, u])) > 1
                        ]
                        vecs = [arr[h, u] for h, u in cand_u]
                    if not cand_u:
                        continue
                    W_u = _to_like(np.stack(vecs, axis=0), nr_a)
                    lin_u = (nr_a @ W_u.T).reshape(-1, len(cand_u))
                    mu_all = _np32(lin_u.mean(dim=0))
                    sd_all = _np32(lin_u.std(dim=0, unbiased=False))
                    for idx, (h, u) in enumerate(cand_u):
                        mu, sd = float(mu_all[idx]), float(sd_all[idx])
                        if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                            qkv_items.append((sd / abs(mu), label_r, h, u, mu / nr_one))
                if qkv_items:
                    qkv_items.sort(key=lambda it: it[0])

                    def _try_qkv_const(batch, *, _l: int = l, _site: str = site_a, _slot: int = site_slot):
                        c = out.copy(layers={_l}, copy_io=False)
                        c_ly = c.layers[_l]
                        for _, label_r, h_i, u_i, val in batch:
                            vec = c_ly.ov[h_i, u_i, 1] if label_r == "v" else getattr(c_ly, label_r)[h_i, u_i]
                            vec[:] = 0.0
                            vec[_slot] = np.float32(val)
                        return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                    def _commit_qkv_const(batch, c, *, _l: int = l, _site: str = site_a):
                        nonlocal out, ly, run_dirty
                        out = c
                        _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                        ly = out.layers[_l]
                        run_dirty = True

                    _accept_split_batch(qkv_items, _try_qkv_const, _commit_qkv_const)

                # Collapse multi-tap conv on Q/K/V channels reading ONLY `site_slot` to lag-0 sum
                if out.conv_size > 1:
                    cc_items: list[tuple[float, str, int, int, float]] = []
                    for c_attr, r_is_one in (
                        ("q_conv", lambda h_i, u_i: int(np.count_nonzero(ly.q[h_i, u_i])) == 1 and ly.q[h_i, u_i, site_slot] != 0.0),
                        ("k_conv", lambda h_i, u_i: int(np.count_nonzero(ly.k[h_i, u_i])) == 1 and ly.k[h_i, u_i, site_slot] != 0.0),
                        ("v_conv", lambda h_i, u_i: int(np.count_nonzero(ly.ov[h_i, u_i, 1])) == 1 and ly.ov[h_i, u_i, 1, site_slot] != 0.0),
                    ):
                        c_arr = getattr(ly, c_attr)
                        for h in range(H):
                            if not _head_alive(ly, h):
                                continue
                            for u in range(D):
                                if r_is_one(h, u) and int(np.count_nonzero(c_arr[h, u])) > 1:
                                    row = c_arr[h, u].astype(np.float64)
                                    older_frac = float(np.linalg.norm(row[:-1]) / (np.linalg.norm(row) + EPS))
                                    cc_items.append((older_frac, c_attr, h, u, float(row.sum())))
                    if cc_items:
                        cc_items.sort(key=lambda it: it[0])

                        def _try_cc(batch, *, _l: int = l, _site: str = site_a):
                            c = out.copy(layers={_l}, copy_io=False)
                            c_ly = c.layers[_l]
                            for _, c_attr_i, h_i, u_i, c_sum_i in batch:
                                getattr(c_ly, c_attr_i)[h_i, u_i] = 0.0
                                getattr(c_ly, c_attr_i)[h_i, u_i, -1] = np.float32(c_sum_i)
                            return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                        def _commit_cc(batch, c, *, _l: int = l, _site: str = site_a):
                            nonlocal out, ly, run_dirty
                            out = c
                            _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                            ly = out.layers[_l]
                            run_dirty = True

                        _accept_split_batch(cc_items, _try_cc, _commit_cc)

    # 7. Vectorized Collinear SwiGLU snapping (`gate ≈ c * up` -> single shared read direction)
    if M > 0:
        for l in range(L):
            if layer_set is not None and l not in layer_set:
                continue
            ly = out.layers[l]
            if not ly.mlp[:, 2].any():
                continue
            site_m = f"L{l} mlp"
            run = _fresh_run(resid_site=site_m)
            nr_m = _norm_resid(run, site_m)
            live_m = np.flatnonzero(ly.mlp[:, 2].any(axis=-1))
            if len(live_m) == 0:
                continue
            wg_np = ly.mlp[live_m, 0].astype(np.float64)
            wu_np = ly.mlp[live_m, 1].astype(np.float64)
            ng_np = np.linalg.norm(wg_np, axis=-1)
            nu_np = np.linalg.norm(wu_np, axis=-1)
            valid_w = (ng_np >= 1e-8) & (nu_np >= 1e-8)
            cos_w = np.zeros(len(live_m), dtype=np.float64)
            if valid_w.any():
                cos_w[valid_w] = np.abs(np.sum(wg_np[valid_w] * wu_np[valid_w], axis=-1)) / (
                    ng_np[valid_w] * nu_np[valid_w]
                )
            check_mask = valid_w & (cos_w < 0.9999)
            if not check_mask.any():
                continue
            check_idx = np.flatnonzero(check_mask)
            check_u = live_m[check_idx]
            nr_flat = nr_m.reshape(-1, d)
            n_chk = len(check_u)
            denom_t = torch.empty(n_chk, dtype=torch.float32, device=nr_m.device)
            un2_t = torch.empty(n_chk, dtype=torch.float32, device=nr_m.device)
            dot_t = torch.empty(n_chk, dtype=torch.float32, device=nr_m.device)
            col_chunk = 512
            for cs in range(0, n_chk, col_chunk):
                ce = min(n_chk, cs + col_chunk)
                cu_c = check_u[cs:ce]
                Wg_c = _to_like(ly.mlp[cu_c, 0], nr_m)
                Wu_c = _to_like(ly.mlp[cu_c, 1], nr_m)
                ga_c = (nr_flat @ Wg_c.T).float()
                ua_c = (nr_flat @ Wu_c.T).float()
                denom_t[cs:ce] = (ga_c * ga_c).sum(dim=0)
                un2_t[cs:ce] = (ua_c * ua_c).sum(dim=0)
                dot_t[cs:ce] = (ga_c * ua_c).sum(dim=0)
                del ga_c, ua_c
            denom_np, un2_np, dot_np = _np64(denom_t), _np64(un2_t), _np64(dot_t)
            alpha_np = dot_np / np.maximum(denom_np, 1e-12)
            err_np = np.maximum(0.0, 1.0 - alpha_np * (dot_np / np.maximum(un2_np, 1e-12)))
            snaps_col: list[tuple[float, int, np.ndarray, np.ndarray]] = []
            for j, ci in enumerate(check_idx.tolist()):
                if denom_np[j] < 1e-10 or un2_np[j] < 1e-10:
                    continue
                if err_np[j] <= 0.03 or cos_w[ci] >= 0.985:
                    u_i = int(live_m[ci])
                    alpha_v = float(alpha_np[j])
                    sgn = 1.0 if alpha_v >= 0.0 else -1.0
                    new_wu = (sgn * wg_np[ci] / ng_np[ci]).astype(np.float32)
                    scale_d = abs(alpha_v) * ng_np[ci]
                    new_wd = (ly.mlp[u_i, 2].astype(np.float64) * scale_d).astype(np.float32)
                    snaps_col.append((float(err_np[j]), u_i, new_wu, new_wd))
            if snaps_col:
                snaps_col.sort(key=lambda it: it[0])

                def _try_col(batch, *, _l: int = l, _site: str = site_m):
                    c = out.copy(layers={_l}, copy_io=False)
                    for _, u_i, new_wu, new_wd in batch:
                        c.layers[_l].mlp[u_i, 1] = new_wu
                        c.layers[_l].mlp[u_i, 2] = new_wd
                    return c if _ok(ok_fn, c, start_site=_site, edit_layer=_l) else None

                def _commit_col(batch, c, *, _l: int = l, _site: str = site_m):
                    nonlocal out, run_dirty
                    out = c
                    _accept(ok_fn, out, start_site=_site, edit_layer=_l)
                    run_dirty = True

                _accept_split_batch(snaps_col, _try_col, _commit_col)

    return _finalize_stage_gauge(lst, out, init_out, ok_fn=ok_fn)


def _stage_realign_subsets(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    allow_same_rank: bool = True,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3b: Kurtosis-guarded SVD realignment of constant-open unit subsets:
    1. Constant-open OV subsets within each bTGA head (rank reduction or same-rank SVD realignment).
    1b. Constant-open same-lag single-tap OV subsets within each bGDN head (strict rank reduction,
        with SiLU-sign orientation and empirical `RMSNorm_D` energy compensation).
    2. Constant-open MLP subsets within each layer (rank reduction or same-rank SVD realignment).

    Constant-open units are detected directly from their gate activations at each site (plus any
    already snapped 1-term gate on the site's constant slot). When a per-site constant slot exists,
    realigned units receive a clean 1-term open gate; otherwise they reuse the cleanest existing
    constant-open gate vector from the subset with its empirical mean gate value, so Stage 3b runs
    even before reframing, on zero-mean LMs, and on `layers=`/`inject_resid` calls.
    """
    init_out = out = lst
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run: Run | None = None
    run_dirty = True
    L, M, d = out.n_layers, out.mlp_dim, out.d

    def _fresh_run(*, resid_site: str | None = None) -> Run:
        nonlocal run, run_dirty
        if ev is not None:
            run = ev.ensure_run(out, resid_site=resid_site, cache_mode="resid_only")
            run_dirty = False
            return run
        if run is None or run_dirty:
            run = _get_run(ok_fn, out, x)
            run_dirty = False
        return run

    # 1. Constant-open OV subsets within each bTGA head
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "btga" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        slot_info = _site_constant_slot(nr_a[:, at])
        site_slot, nr_one = slot_info if slot_info is not None else (None, 0.0)
        cand_heads: list[tuple[int, list[int], list[float], list[float]]] = []
        for h in range(H):
            live_u = [u for u in range(D) if ly.ov[h, u].any()]
            if len(live_u) <= 1:
                continue
            Wg_all = _to_like(ly.ov[h, live_u, 0], nr_a)
            g_all = torch.sigmoid(nr_a[:, at] @ Wg_all.T).reshape(-1, len(live_u))
            g_mu_all = _np32(g_all.mean(0))
            g_sd_all = _np32(g_all.std(0, unbiased=False))
            open_ov: list[int] = []
            open_g_mu: list[float] = []
            open_g_sd: list[float] = []
            for idx, u in enumerate(live_u):
                gm, gs = float(g_mu_all[idx]), float(g_sd_all[idx])
                if (gm > 0.90 and gs < 0.03) or _is_snapped_open_gate(ly.ov[h, u, 0], site_slot, nr_one):
                    open_ov.append(u)
                    open_g_mu.append(gm)
                    open_g_sd.append(gs)
            if len(open_ov) > 1:
                cand_heads.append((h, open_ov, open_g_mu, open_g_sd))
        if not cand_heads:
            continue
        run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=True)
        run_dirty = False
        if "A" not in ld_l:
            del ld_l
            continue
        A_l = ld_l["A"]
        del ld_l
        for h, open_ov, open_g_mu, open_g_sd in cand_heads:
            Wv = _to_like(ly.ov[h, open_ov, 1], nr_a)
            g_mean = np.asarray(open_g_mu, dtype=np.float64)
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ ly.ov[h, open_ov, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_ov) if allow_same_rank else len(open_ov) - 1, nz_r)
            if max_r <= 0:
                continue
            if site_slot is not None:
                gv = np.zeros(d, dtype=np.float32)
                gv[site_slot] = np.float32(6.0 / nr_one)
                g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
            else:
                best_idx = int(np.argmin(open_g_sd))
                gv = ly.ov[h, open_ov[best_idx], 0].copy()
                g_eff = float(open_g_mu[best_idx])
                if abs(g_eff) < 1e-6:
                    continue
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_ov:
                    c_ly.ov[h, u] = 0.0
                for r_i in range(mid):
                    dst = open_ov[r_i]
                    c_ly.ov[h, dst, 0] = gv
                    c_ly.ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_dirty = True
        del A_l

    # 1b. Constant-open same-lag single-tap OV subsets within each bGDN head (kurtosis-guarded)
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        run = _fresh_run(resid_site=site_a)
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        slot_info = _site_constant_slot(nr_a[:, at])
        site_slot, nr_one = slot_info if slot_info is not None else (None, 0.0)
        cand_heads_g: list[tuple[int, dict[int, list[tuple[int, float, float, float]]]]] = []
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            single_tap: list[tuple[int, int, float]] = []
            for u in range(D):
                if not ly.ov[h, u, 2].any():
                    continue
                nz_t = np.flatnonzero(ly.v_conv[h, u])
                if len(nz_t) == 1:
                    lag = int(nz_t[0])
                    single_tap.append((u, lag, float(ly.v_conv[h, u, lag])))
            if len(single_tap) <= 1:
                continue
            Wg_all = _to_like(np.stack([ly.ov[h, u, 0] for u, _, _ in single_tap], axis=0), nr_a)
            g_all = torch.sigmoid(nr_a[:, at] @ Wg_all.T).reshape(-1, len(single_tap))
            g_mu_all = _np32(g_all.mean(0))
            g_sd_all = _np32(g_all.std(0, unbiased=False))
            by_lag: dict[int, list[tuple[int, float, float, float]]] = {}
            for idx, (u, lag, tv) in enumerate(single_tap):
                gm, gs = float(g_mu_all[idx]), float(g_sd_all[idx])
                if (gm > 0.90 and gs < 0.03) or _is_snapped_open_gate(ly.ov[h, u, 0], site_slot, nr_one):
                    by_lag.setdefault(lag, []).append((u, tv, gm, gs))
            by_lag = {lag: items for lag, items in by_lag.items() if len(items) > 1}
            if by_lag:
                cand_heads_g.append((h, by_lag))
        if not cand_heads_g:
            continue
        run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
        run_dirty = False
        if "o" not in ld_l:
            del ld_l
            continue
        o_l = ld_l["o"]
        del ld_l
        for h, by_lag in cand_heads_g:
            head_dirty = False
            for lag, items in by_lag.items():
                if head_dirty:
                    run, ld_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
                    run_dirty = False
                    o_l = ld_l["o"]
                    del ld_l
                    head_dirty = False
                open_ov = [u for u, _, _, _ in items]
                o_open = o_l[:, :, h, open_ov].reshape(-1, len(open_ov))
                if not _basis_is_unprivileged(o_open):
                    continue
                g_mean = np.array([gm for _, _, gm, _ in items], dtype=np.float64)
                open_g_sd = [gs for _, _, _, gs in items]
                taps_v = np.array([tv for _, tv, _, _ in items], dtype=np.float64)
                M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ (
                    ly.ov[h, open_ov, 1].astype(np.float64) * taps_v[:, None]
                )
                U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
                nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                max_r = min(len(open_ov) - 1, nz_r)  # only accept strict rank drop on bGDN
                if max_r <= 0:
                    continue
                if site_slot is not None:
                    gv = np.zeros(d, dtype=np.float32)
                    gv[site_slot] = np.float32(6.0 / nr_one)
                    g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                else:
                    best_idx = int(np.argmin(open_g_sd))
                    gv = ly.ov[h, open_ov[best_idx], 0].copy()
                    g_eff = float(g_mean[best_idx])
                    if abs(g_eff) < 1e-6:
                        continue
                tap_scale = float(np.sqrt(np.mean(np.square(taps_v))))
                if tap_scale < 1e-6:
                    continue
                nr_mu = _np64(nr_a.reshape(-1, d).float().mean(dim=0))
                U_o = U.copy()
                Vt_o = Vt.copy()
                for r_i in range(max_r):
                    if float(np.dot(Vt_o[r_i], nr_mu)) < 0.0:
                        Vt_o[r_i] = -Vt_o[r_i]
                        U_o[:, r_i] = -U_o[:, r_i]
                o_h_all = o_l[:, :, h].float()
                e_open_before = float(o_h_all[..., open_ov].square().sum(dim=-1).mean().item())
                other_ov = [u for u in range(D) if u not in open_ov and (ly.ov[h, u].any() or ly.v_conv[h, u].any())]
                e_other = float(o_h_all[..., other_ov].square().sum(dim=-1).mean().item()) if other_ov else 0.0
                e_tot_before = e_open_before + e_other + EPS
                lo, hi, best_cand = 1, max_r, None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    s_frac = float(np.square(S[:mid]).sum() / (np.square(S).sum() + 1e-12))
                    rms_ratio = math.sqrt((e_other + e_open_before * s_frac + EPS) / e_tot_before)
                    found_mid = None
                    for r_scale in ((rms_ratio, 1.0) if abs(rms_ratio - 1.0) > 1e-3 else (1.0,)):
                        c = out.copy(layers={l}, copy_io=False)
                        c_ly = c.layers[l]
                        for u in open_ov:
                            c_ly.ov[h, u] = 0.0
                            c_ly.v_conv[h, u] = 0.0
                        if r_scale != 1.0 and other_ov:
                            c_ly.ov[h, other_ov, 2] = (
                                c_ly.ov[h, other_ov, 2].astype(np.float64) * r_scale
                            ).astype(np.float32)
                        for r_i in range(mid):
                            dst = open_ov[r_i]
                            c_ly.ov[h, dst, 0] = gv
                            c_ly.ov[h, dst, 1] = Vt_o[r_i].astype(np.float32)
                            c_ly.v_conv[h, dst, lag] = np.float32(tap_scale)
                            c_ly.ov[h, dst, 2] = (U_o[:, r_i] * (S[r_i] * r_scale / (g_eff * tap_scale))).astype(np.float32)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            found_mid = c
                            break
                    if found_mid is not None:
                        best_cand = found_mid
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not None:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_dirty = True
                    head_dirty = True
        del o_l

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or not ly.mlp.any():
                continue
            site_m = f"L{l} mlp"
            run = _fresh_run(resid_site=site_m)
            nr_m = _norm_resid(run, site_m)
            slot_info = _site_constant_slot(nr_m)
            site_slot, nr_one = slot_info if slot_info is not None else (None, 0.0)
            live_m = [u for u in range(M) if ly.mlp[u].any()]
            if len(live_m) <= 1:
                continue
            Wg_all = _to_like(ly.mlp[live_m, 0], nr_m)
            gp_all = (nr_m @ Wg_all.T).reshape(-1, len(live_m))
            gp_mu = _np32(gp_all.mean(0))
            gp_sd = _np32(gp_all.std(0, unbiased=False))
            a_all = _np32(F.silu(gp_all).mean(0))
            open_mlp: list[int] = []
            open_a_mu: list[float] = []
            open_cv: list[float] = []
            for idx, u in enumerate(live_m):
                mu, sd = float(gp_mu[idx]), float(gp_sd[idx])
                if (mu > 1.5 and sd < 0.03 * mu) or _is_snapped_open_gate(ly.mlp[u, 0], site_slot, nr_one):
                    open_mlp.append(u)
                    open_a_mu.append(float(a_all[idx]))
                    open_cv.append(sd / max(abs(mu), 1e-8))
            if len(open_mlp) <= 1:
                continue
            Wu = _to_like(ly.mlp[open_mlp, 1], nr_m)
            a_mean = np.asarray(open_a_mu, dtype=np.float64)
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (ly.mlp[open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ ly.mlp[open_mlp, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_mlp, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_mlp) if allow_same_rank else len(open_mlp) - 1, nz_r)
            if max_r <= 0:
                continue
            if site_slot is not None:
                gv = np.zeros(d, dtype=np.float32)
                gv[site_slot] = np.float32(6.0 / nr_one)
                a_eff = float(6.0 / (1.0 + math.exp(-6.0)))
            else:
                best_idx = int(np.argmin(open_cv))
                gv = ly.mlp[open_mlp[best_idx], 0].copy()
                a_eff = float(open_a_mu[best_idx])
                if abs(a_eff) < 1e-6:
                    continue
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_mlp:
                    c_ly.mlp[u] = 0.0
                for r_i in range(mid):
                    dst = open_mlp[r_i]
                    c_ly.mlp[dst, 0] = gv
                    c_ly.mlp[dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.mlp[dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                run_dirty = True

    return _finalize_stage_gauge(lst, out, init_out, ok_fn=ok_fn)
