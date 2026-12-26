"""Stage 3a unit snapping and Stage 3b kurtosis-guarded SVD subset realignment."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from ...analysis.inspect import excess_kurtosis, random_orthogonal
from ...analysis.relp import HALF_RULE_BETA, relp_attribution
from ...models.gdn_ops import (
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

from .bgdn_drop import _fold_bgdn_const_alpha, _folded_bgdn_dt_bias
from .eval import _FastEval, _accept, _get_run, _np32, _np64, _ok, _to_like
from .gauge import (
    _basis_is_unprivileged,
    _cleanup_dead_kq,
    _constant_anchor_slot,
    _constant_anchor_slot_from_resid,
    _eye_row,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
)
from .eval import _BoundOk
from .gauge import _finalize_stage_gauge, _prune_bgdn_ov_layer, _prune_k_head, _prune_q_head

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
    3. Constant-open OV gates -> 1-term `one_slot`.
    4. Constant-gate MLP units -> 1-term `one_slot`.
    5. Constant-Q bTGA queries -> 1-term `one_slot`.
    6. bGDN constant `alpha` (fold mean into `dt_bias`, zero `a_read`), constant `beta`
       (zero `b_read` if `~1`, else 1-term `one_slot`), and near-lag-0 depthwise conv snapping.
    """
    init_out = out = lst
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _probe1_bisect_layer(l_idx: int, site: str, items: list, apply_fn) -> None:
        nonlocal out
        if len(items) <= 1:
            return
        c1 = out.copy(layers={l_idx}, copy_io=False)
        apply_fn(c1.layers[l_idx], items[0])
        if not _ok(ok_fn, c1, start_site=site, edit_layer=l_idx):
            return
        best_c = c1
        lo_p, hi_p = 2, len(items) - 1
        while lo_p <= hi_p:
            mid_p = (lo_p + hi_p) // 2
            cm = out.copy(layers={l_idx}, copy_io=False)
            for it in items[:mid_p]:
                apply_fn(cm.layers[l_idx], it)
            if _ok(ok_fn, cm, start_site=site, edit_layer=l_idx):
                best_c = cm
                lo_p = mid_p + 1
            else:
                hi_p = mid_p - 1
        out = best_c
        _accept(ok_fn, out, start_site=site, edit_layer=l_idx)

    # 1. Always-closed OV & MLP units -> 0 (vectorized per layer; reuses device weights when resident)
    prep_3a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    closed_ov_by_l: dict[int, set[tuple[int, int]]] = {}
    closed_m_by_l: dict[int, list[int]] = {}
    first_closed_site: str | None = None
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
                if pl is not None and pl.mixer_alive and pl.W_g_sub is not None:
                    if ly.mixer == "bgdn":
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        if all(h in h_to_hi for h, _ in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(len(pl.live_heads), D)
                            closed_in_l = {
                                (h, u) for h, u in live_ov if float(gmax_sub[h_to_hi[h], u]) < 0.02
                            }
                            Wg = pl.W_g_sub  # sentinel indicating already computed
                    else:
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        u_to_oi = {uu: oi for oi, uu in enumerate(pl.live_ov_cols)}
                        if all(h in h_to_hi and u in u_to_oi for h, u in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(
                                len(pl.live_heads), len(pl.live_ov_cols)
                            )
                            closed_in_l = {
                                (h, u) for h, u in live_ov if float(gmax_sub[h_to_hi[h], u_to_oi[u]]) < 0.02
                            }
                            Wg = pl.W_g_sub
                if Wg is None:
                    Wg_t = _to_like(np.stack([ly.ov[h, u, 0] for h, u in live_ov], axis=0), nr_a)
                    gp_all = nr_a[:, at] @ Wg_t.T  # [B, Tq, K]
                    gmax = _np32(torch.sigmoid(gp_all).amax(dim=(0, 1)))
                    closed_in_l = {live_ov[idx] for idx in np.flatnonzero(gmax < 0.02).tolist()}
                if closed_in_l:
                    closed_ov_by_l[l] = closed_in_l
                    if first_closed_site is None:
                        first_closed_site = f"L{l} attn"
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
                cm = [live_m[idx] for idx in np.flatnonzero(gmax_m < -6.0).tolist()]
                if cm:
                    closed_m_by_l[l] = cm
                    if first_closed_site is None:
                        first_closed_site = f"L{l} mlp"
    if closed_ov_by_l or closed_m_by_l:
        edit_ls = set(closed_ov_by_l) | set(closed_m_by_l)
        closed_layers: dict[int, str] = {
            l: ("both" if (l in closed_ov_by_l and l in closed_m_by_l) else ("attn" if l in closed_ov_by_l else "mlp"))
            for l in edit_ls
        }
        c = out.copy(layers=edit_ls, copy_io=False)
        has_bgdn_closed = any(out.layers[l].mixer == "bgdn" for l in closed_ov_by_l)
        c_comp = out.copy(layers=edit_ls, copy_io=False) if has_bgdn_closed else None
        for l, closed_in_l in closed_ov_by_l.items():
            ly_c = c.layers[l]
            H, D = ly_c.heads, ly_c.head_dim
            for h, u in closed_in_l:
                _zero_ov_unit(ly_c, h, u)
            for h in range(H):
                if not _head_alive(ly_c, h):
                    _zero_head(ly_c, h)
            if c_comp is not None:
                keep_ov = {
                    (h, u) for h in range(H) for u in range(D)
                    if (h, u) not in closed_in_l
                    and (out.layers[l].ov[h, u].any() or (ly_c.mixer == "bgdn" and out.layers[l].v_conv[h, u].any()))
                }
                c_comp.layers[l] = _prune_bgdn_ov_layer(c_comp, run, l, keep_ov, compensate=(ly_c.mixer == "bgdn")).layers[l]
        for l, cm in closed_m_by_l.items():
            c.layers[l].mlp[cm] = 0.0
            if c_comp is not None:
                c_comp.layers[l].mlp[cm] = 0.0
        if c_comp is not None and _ok(ok_fn, c_comp, start_site=first_closed_site, edit_layers=closed_layers):
            out = c_comp
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif _ok(ok_fn, c, start_site=first_closed_site, edit_layers=closed_layers):
            out = c
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif has_bgdn_closed:
            # Fallback for bGDN closed OV units whose v/v_conv acts as output_norm ballast:
            # zero ONLY gate (`ov[h, u, 0]`) and write (`ov[h, u, 2]`), preserving `v`/`v_conv`!
            c_bal = out.copy(layers=edit_ls, copy_io=False)
            for l, closed_in_l in closed_ov_by_l.items():
                ly_b = c_bal.layers[l]
                for h, u in closed_in_l:
                    if ly_b.mixer == "bgdn":
                        ly_b.ov[h, u, 0] = 0.0
                        ly_b.ov[h, u, 2] = 0.0
                    else:
                        _zero_ov_unit(ly_b, h, u)
                for h in range(ly_b.heads):
                    if not _head_alive(ly_b, h):
                        _zero_head(ly_b, h)
            for l, cm in closed_m_by_l.items():
                c_bal.layers[l].mlp[cm] = 0.0
            if _ok(ok_fn, c_bal, start_site=first_closed_site, edit_layers=closed_layers):
                out = c_bal
                _accept(ok_fn, out, start_site=first_closed_site)
                run = _get_run(ok_fn, out, x)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only), batched per layer
    prep_step2 = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        pl = prep_step2.layers[l] if prep_step2 is not None else None
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        if not live_hs:
            continue

        drop_k_by_h: dict[int, set[int]] = {}
        drop_q_by_h: dict[int, set[int]] = {}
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
                        k_rms_sub = _np32(ks_sub.pow(2).mean(dim=(0, 1)).sqrt()).reshape(len(pl.live_heads), Kl)
                        if ks_sub.shape[1] > 1:
                            k_std_sub = _np32(ks_sub.std(dim=1).pow(2).mean(dim=0).sqrt()).reshape(len(pl.live_heads), Kl)
                        else:
                            k_std_sub = np.zeros_like(k_rms_sub)
                        for h, u in live_k_pairs:
                            hi_k, ki_k = h_to_hi[h], u_to_ki[u]
                            if float(kmax_sub[hi_k, ki_k]) < -6.0 or (
                                float(k_rms_sub[hi_k, ki_k]) > 1e-8
                                and float(k_std_sub[hi_k, ki_k]) < 0.02 * float(k_rms_sub[hi_k, ki_k])
                            ):
                                drop_k_by_h.setdefault(h, set()).add(u)
                        k_pre_all = k_pre_sub
                if k_pre_all is None:
                    Wk = _to_like(np.stack([ly.k[h, u] for h, u in live_k_pairs], axis=0), nr_a)
                    k_pre_all = nr_a @ Wk.T
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    ks_all = F.silu(k_pre_all)
                    k_rms_all = _np32(ks_all.pow(2).mean(dim=(0, 1)).sqrt())
                    if ks_all.shape[1] > 1:
                        k_seq_std_all = _np32(ks_all.std(dim=1).pow(2).mean(dim=0).sqrt())
                    else:
                        k_seq_std_all = np.zeros(len(live_k_pairs))
                    for idx, (h, u) in enumerate(live_k_pairs):
                        if float(kmax[idx]) < -6.0 or (
                            float(k_rms_all[idx]) > 1e-8 and float(k_seq_std_all[idx]) < 0.02 * float(k_rms_all[idx])
                        ):
                            drop_k_by_h.setdefault(h, set()).add(u)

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
                            if float(qmax_sub[h_to_hi[h], u_to_qi[u]]) < -6.0:
                                drop_q_by_h.setdefault(h, set()).add(u)
                        qmax_done = True
                if not qmax_done:
                    Wq = _to_like(np.stack([ly.q[h, u] for h, u in live_q_pairs], axis=0), nr_a)
                    qmax = _np32((nr_a[:, at] @ Wq.T).amax(dim=(0, 1)))
                    for idx, (h, u) in enumerate(live_q_pairs):
                        if float(qmax[idx]) < -6.0:
                            drop_q_by_h.setdefault(h, set()).add(u)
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
                        drop_k_by_h.setdefault(h, set()).add(u)
                    if ly.q[h, u].any() and float(qmax_l[hi_g, u]) < -6.0:
                        drop_q_by_h.setdefault(h, set()).add(u)

        for h in live_hs:
            drop_k = drop_k_by_h.get(h)
            if drop_k:
                alive_k = [u for u in range(D) if ly.k[h, u].any()]
                keep_k = [u for u in alive_k if u not in drop_k]
                comps = (True, False) if ly.mixer == "btga" else (False,)
                for comp in comps:
                    cand = _prune_k_head(out, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        break
            drop_q = drop_q_by_h.get(h)
            if drop_q:
                alive_q = [u for u in range(D) if ly.q[h, u].any()]
                keep_q = [u for u in alive_q if u not in drop_q]
                comps = (True, False) if ly.mixer == "btga" else (False,)
                for comp in comps:
                    cand = _prune_q_head(out, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        break

    run = _get_run(ok_fn, out, x)

    # 3. Constant-open OV gates -> 1-term one_slot
    if one_slot is not None:
        ov_snaps: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            if layer_set is not None and l not in layer_set:
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_ov = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.ov[h, u, 2].any() and not _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if not cand_ov:
                continue
            Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in cand_ov], axis=0), nr_a)
            gp = nr_a[:, at] @ Wg.T
            g = torch.sigmoid(gp)
            g_mu = _np32(g.mean(dim=(0, 1)))
            g_sd = _np32(g.reshape(-1, len(cand_ov)).std(dim=0))
            gp_mu = _np32(gp.mean(dim=(0, 1)))
            for idx, (h, u) in enumerate(cand_ov):
                if float(g_mu[idx]) > 0.90 and float(g_sd[idx]) < 0.03:
                    ov_snaps.setdefault((l, h), []).append((u, float(gp_mu[idx]) / nr_one))
        if ov_snaps:
            ov_ls = {l for l, _ in ov_snaps}
            min_l = min(ov_ls)
            c = out.copy(layers=ov_ls, copy_io=False)
            for (l, h), items in ov_snaps.items():
                for u, val in items:
                    c.layers[l].ov[h, u, 0] = 0.0
                    c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn", edit_layers={l: "attn" for l in ov_ls}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")
            else:
                for (l, h), items in ov_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].ov[h, u, 0] = 0.0
                        c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        # 4. Constant-gate MLP units -> 1-term one_slot
        mlp_snaps: dict[int, list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or M == 0 or not ly.mlp.any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_m = [
                u for u in range(M)
                if ly.mlp[u].any() and not _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if not cand_m:
                continue
            Wg_m = _to_like(ly.mlp[cand_m, 0], nr_m)
            gp = (nr_m @ Wg_m.T).reshape(-1, len(cand_m))
            mu_all = _np32(gp.mean(dim=0))
            sd_all = _np32(gp.std(dim=0))
            for idx, u in enumerate(cand_m):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 1.5 and sd < 0.03 * mu:
                    mlp_snaps.setdefault(l, []).append((u, mu / nr_one))
        if mlp_snaps:
            min_l = min(mlp_snaps)
            c = out.copy(layers=set(mlp_snaps), copy_io=False)
            for l, items in mlp_snaps.items():
                for u, val in items:
                    c.layers[l].mlp[u, 0] = 0.0
                    c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} mlp", edit_layers={l: "mlp" for l in mlp_snaps}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} mlp")
            else:
                for l, items in mlp_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].mlp[u, 0] = 0.0
                        c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} mlp", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)

        # 5. Constant-Q channels on bTGA layers (`key`-only score factors) -> 1-term one_slot
        q_snaps: list[tuple[int, int, int, float]] = []
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or ly.mixer != "btga":
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_q = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.q[h, u].any()
                and not (int(np.count_nonzero(ly.q[h, u])) == 1 and ly.q[h, u, one_slot] != 0.0)
            ]
            if not cand_q:
                continue
            Wq = _to_like(np.stack([ly.q[h, u] for h, u in cand_q], axis=0), nr_a)
            qp = (nr_a[:, at] @ Wq.T).reshape(-1, len(cand_q))
            mu_all = _np32(qp.mean(dim=0))
            sd_all = _np32(qp.std(dim=0))
            for idx, (h, u) in enumerate(cand_q):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                    q_snaps.append((l, h, u, mu / nr_one))
        if q_snaps:
            ls = {l for l, _, _, _ in q_snaps}
            min_l = min(ls)
            c = out.copy(layers=ls, copy_io=False)
            for l, h, u, val in q_snaps:
                c.layers[l].q[h, u] = 0.0
                c.layers[l].q[h, u, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn", edit_layers={l: "attn" for l in ls}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")
            elif len(ls) > 1 or len(q_snaps) > 1:
                by_lh_q: dict[tuple[int, int], list[tuple[int, float]]] = {}
                for l, h, u, val in q_snaps:
                    by_lh_q.setdefault((l, h), []).append((u, val))
                for (l, h), items in by_lh_q.items():
                    c2 = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c2.layers[l].q[h, u] = 0.0
                        c2.layers[l].q[h, u, one_slot] = np.float32(val)
                    if _ok(ok_fn, c2, start_site=f"L{l} attn", edit_layer=l):
                        out = c2
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        # 5b. Constant-v (bTGA) and constant-up (MLP) reads -> 1-term `one_slot`, plus bTGA `gamma ≈ 1` snap
        v_snaps: list[tuple[int, int, int, float]] = []
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or ly.mixer != "btga" or not _mixer_alive(ly):
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            nr_one = float(nr_a[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_v = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
            ]
            if not cand_v:
                continue
            Wv = _to_like(np.stack([ly.ov[h, u, 1] for h, u in cand_v], axis=0), nr_a)
            vp = (nr_a @ Wv.T).reshape(-1, len(cand_v))
            mu_all = _np32(vp.mean(dim=0))
            sd_all = _np32(vp.std(dim=0))
            for idx, (h, u) in enumerate(cand_v):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                    v_snaps.append((l, h, u, mu / nr_one))
        if v_snaps:
            ls_v = {l for l, _, _, _ in v_snaps}
            min_lv = min(ls_v)
            c = out.copy(layers=ls_v, copy_io=False)
            for l, h, u, val in v_snaps:
                c.layers[l].ov[h, u, 1] = 0.0
                c.layers[l].ov[h, u, 1, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_lv} attn", edit_layers={l: "attn" for l in ls_v}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_lv} attn")
            elif len(ls_v) > 1 or len(v_snaps) > 1:
                by_lh_v: dict[tuple[int, int], list[tuple[int, float]]] = {}
                for l, h, u, val in v_snaps:
                    by_lh_v.setdefault((l, h), []).append((u, val))
                for (l, h), items in by_lh_v.items():
                    c2 = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c2.layers[l].ov[h, u, 1] = 0.0
                        c2.layers[l].ov[h, u, 1, one_slot] = np.float32(val)
                    if _ok(ok_fn, c2, start_site=f"L{l} attn", edit_layer=l):
                        out = c2
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        up_snaps: dict[int, list[tuple[int, float]]] = {}
        if M > 0:
            for l, ly in enumerate(out.layers):
                if (layer_set is not None and l not in layer_set) or not ly.mlp[:, 2].any():
                    continue
                nr_m = _norm_resid(run, f"L{l} mlp")
                nr_one = float(nr_m[..., one_slot].mean().item())
                if abs(nr_one) < 0.05:
                    continue
                cand_u = [
                    u for u in range(M)
                    if ly.mlp[u, 2].any() and int(np.count_nonzero(ly.mlp[u, 1])) > 1
                ]
                if not cand_u:
                    continue
                Wu_m = _to_like(ly.mlp[cand_u, 1], nr_m)
                up_p = (nr_m @ Wu_m.T).reshape(-1, len(cand_u))
                mu_all = _np32(up_p.mean(dim=0))
                sd_all = _np32(up_p.std(dim=0))
                for idx, u in enumerate(cand_u):
                    mu, sd = float(mu_all[idx]), float(sd_all[idx])
                    if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                        up_snaps.setdefault(l, []).append((u, mu / nr_one))
            if up_snaps:
                min_lu = min(up_snaps)
                c = out.copy(layers=set(up_snaps), copy_io=False)
                for l, items in up_snaps.items():
                    for u, val in items:
                        c.layers[l].mlp[u, 1] = 0.0
                        c.layers[l].mlp[u, 1, one_slot] = np.float32(val)
                if _ok(ok_fn, c, start_site=f"L{min_lu} mlp", edit_layers={l: "mlp" for l in up_snaps}):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{min_lu} mlp")
                elif len(up_snaps) > 1:
                    for l, items in up_snaps.items():
                        c2 = out.copy(layers={l}, copy_io=False)
                        for u, val in items:
                            c2.layers[l].mlp[u, 1] = 0.0
                            c2.layers[l].mlp[u, 1, one_slot] = np.float32(val)
                        if _ok(ok_fn, c2, start_site=f"L{l} mlp", edit_layer=l):
                            out = c2
                            _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)

    # 5c. Snap bTGA `gamma ≈ 1.0` -> exact `1.0` and normalize bGDN `B_h` global scale & diagonal `≈ 1.0`
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or not _mixer_alive(ly):
            continue
        if ly.mixer == "btga":
            q_live = ly.q.any(axis=-1)
            snap_g = q_live & (ly.gamma != 1.0) & (np.abs(ly.gamma - 1.0) < 0.15)
            if snap_g.any():
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].gamma[snap_g] = np.float32(1.0)
                if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
        else:  # bgdn: positive global-scale normalization + near-1 diagonal row snap (gated by ok_fn)
            H_b, D_b = ly.heads, ly.head_dim
            eye_Db = np.eye(D_b, dtype=np.float32)
            c = out.copy(layers={l}, copy_io=False)
            c_ly = c.layers[l]
            scaled_hs: list[int] = []
            for h in range(H_b):
                if not _head_alive(c_ly, h):
                    continue
                q_live_h = c_ly.q[h].any(axis=-1)
                if not q_live_h.any():
                    continue
                q_idx = np.flatnonzero(q_live_h)
                b_live = c_ly.B[h, q_idx].astype(np.float64)
                diag_vals = np.array([b_live[ii, qi] for ii, qi in enumerate(q_idx)], dtype=np.float64)
                if np.abs(diag_vals).max() > 1e-8:
                    c_dom = float(diag_vals[int(np.argmax(np.abs(diag_vals)))])
                else:
                    c_dom = float(b_live.reshape(-1)[int(np.argmax(np.abs(b_live)))])
                changed_h = False
                if abs(c_dom) > 1e-8 and abs(abs(c_dom) - 1.0) > 1e-4:
                    b_norm = (b_live / abs(c_dom)).astype(np.float32)
                    e_rows = eye_Db[q_idx]
                    is_one_e = (np.count_nonzero(b_norm, axis=-1) == 1) & np.all(
                        np.isclose(b_norm, e_rows, atol=1e-6), axis=-1
                    )
                    if is_one_e.any():
                        b_norm[is_one_e] = e_rows[is_one_e]
                    c_ly.B[h, q_idx] = b_norm
                    changed_h = True
                # Also snap single-nonzero diagonal rows with |B[h, i, i] - 1.0| < 0.15 to exact e_i
                for qi in q_idx.tolist():
                    row = c_ly.B[h, qi]
                    if int(np.count_nonzero(row)) == 1 and row[qi] != 0.0 and abs(float(row[qi]) - 1.0) < 0.15 and float(row[qi]) != 1.0:
                        c_ly.B[h, qi] = eye_Db[qi]
                        changed_h = True
                if changed_h:
                    scaled_hs.append(h)
            if scaled_hs:
                if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                elif len(scaled_hs) > 1:
                    scaled_items = sorted(
                        scaled_hs,
                        key=lambda h_i: float(np.linalg.norm(c.layers[l].B[h_i] - out.layers[l].B[h_i])),
                    )
                    _probe1_bisect_layer(
                        l,
                        f"L{l} attn",
                        scaled_items,
                        lambda c_ly_x, h_i: c_ly_x.B[h_i].__setitem__(slice(None), c.layers[l].B[h_i]),
                    )

    # 6. bGDN control & depthwise conv snapping
    if any(ly.mixer == "bgdn" and (layer_set is None or l in layer_set) for l, ly in enumerate(out.layers)):
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn":
                continue
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            nr_a = _norm_resid(run, site_a)
            nr_one = float(nr_a[..., one_slot].mean().item()) if one_slot is not None else 0.0
            alpha_l = run.layers[l]["alpha"]
            beta_l = run.layers[l]["beta"]
            # Vectorized per-layer std/mean (1 host transfer instead of 2*H .item() syncs!)
            a_std_h = _np32(alpha_l.float().std(dim=(0, 1)))
            b_std_h = _np32(beta_l.float().std(dim=(0, 1)))
            b_mu_h = _np32(beta_l.float().mean(dim=(0, 1)))

            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                # 6a. Constant alpha -> fold mean(raw_a) into dt_bias and zero a_read
                if ly.a_read[h].any() and float(a_std_h[h]) < 0.01:
                    raw_a_mu = float((nr_a @ _to_like(ly.a_read[h], nr_a)).mean().item())
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].a_read[h] = 0.0
                    c.layers[l].dt_bias[h] = np.float32(float(c.layers[l].dt_bias[h]) + raw_a_mu)
                    _fold_bgdn_const_alpha(c.layers[l], h)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

                # 6b. Constant beta -> 0 (exact beta = 1) or 1-term one_slot
                if ly.b_read[h].any() and float(b_std_h[h]) < 0.01:
                    b_mu = float(b_mu_h[h])
                    snapped_b = False
                    if abs(b_mu - 1.0) < 0.05:
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].b_read[h] = 0.0
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            snapped_b = True
                    if not snapped_b and one_slot is not None and abs(nr_one) >= 0.05:
                        if int(np.count_nonzero(ly.b_read[h])) > 1:
                            raw_b_mu = float((nr_a @ _to_like(ly.b_read[h], nr_a)).mean().item())
                            c = out.copy(layers={l}, copy_io=False)
                            c.layers[l].b_read[h] = 0.0
                            c.layers[l].b_read[h, one_slot] = np.float32(raw_b_mu / nr_one)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]

            # 6c. General single-tap lag-k depthwise conv snapping (any dominant tap, not just lag-0!)
            if out.conv_size > 1:
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                n_csnap = 0
                for conv_arr in (c_ly.q_conv, c_ly.k_conv, c_ly.v_conv):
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
                            j_dom = int(dom_idx[hi_s, di_s])
                            val_dom = conv_arr[hi_s, di_s, j_dom]
                            conv_arr[hi_s, di_s] = 0.0
                            conv_arr[hi_s, di_s, j_dom] = val_dom
                        n_csnap += len(hs)
                if n_csnap > 0:
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                    else:
                        # Probe-1 + bisection over heads ordered by smallest non-dominant conv energy ratio
                        head_conv_items: list[tuple[float, int]] = []
                        for h_s in range(H):
                            if not _head_alive(ly, h_s):
                                continue
                            max_r = -1.0
                            for attr_c in ("q_conv", "k_conv", "v_conv"):
                                src_a = getattr(ly, attr_c)[h_s]
                                dst_a = getattr(c.layers[l], attr_c)[h_s]
                                if not np.array_equal(src_a, dst_a):
                                    diff_n = float(np.linalg.norm((src_a - dst_a).astype(np.float64)))
                                    src_n = float(np.linalg.norm(src_a.astype(np.float64))) + EPS
                                    max_r = max(max_r, diff_n / src_n)
                            if max_r >= 0.0:
                                head_conv_items.append((max_r, h_s))
                        if len(head_conv_items) > 1:
                            head_conv_items.sort(key=lambda it: it[0])

                            def _apply_h_conv(c_ly_x: Layer, it: tuple[float, int]) -> None:
                                h_s_i = it[1]
                                c_ly_x.q_conv[h_s_i] = c.layers[l].q_conv[h_s_i]
                                c_ly_x.k_conv[h_s_i] = c.layers[l].k_conv[h_s_i]
                                c_ly_x.v_conv[h_s_i] = c.layers[l].v_conv[h_s_i]

                            _probe1_bisect_layer(l, site_a, head_conv_items, _apply_h_conv)
                            ly = out.layers[l]

            # 6d. Constant pre-conv Q / K / V reads -> 1-term one_slot & constant-input conv collapse
            if one_slot is not None and abs(nr_one) >= 0.05:
                for label_r in ("q", "k", "v"):
                    if label_r == "v":
                        cand_u = [
                            (h, u)
                            for h in range(H) if _head_alive(ly, h)
                            for u in range(D)
                            if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
                        ]
                        get_vec = lambda ly_x, h_i, u_i: ly_x.ov[h_i, u_i, 1]
                    else:
                        arr = getattr(ly, label_r)
                        cand_u = [
                            (h, u)
                            for h in range(H) if _head_alive(ly, h)
                            for u in range(D)
                            if int(np.count_nonzero(arr[h, u])) > 1
                        ]
                        get_vec = lambda ly_x, h_i, u_i, a=label_r: getattr(ly_x, a)[h_i, u_i]
                    if not cand_u:
                        continue
                    W_u = _to_like(np.stack([get_vec(ly, h, u) for h, u in cand_u], axis=0), nr_a)
                    lin_u = (nr_a @ W_u.T).reshape(-1, len(cand_u))
                    mu_all = _np32(lin_u.mean(dim=0))
                    sd_all = _np32(lin_u.std(dim=0))
                    snaps_u: list[tuple[int, int, float]] = []
                    for idx, (h, u) in enumerate(cand_u):
                        mu, sd = float(mu_all[idx]), float(sd_all[idx])
                        if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                            snaps_u.append((h, u, mu / nr_one))
                    if snaps_u:
                        c = out.copy(layers={l}, copy_io=False)
                        for h, u, val in snaps_u:
                            vec = get_vec(c.layers[l], h, u)
                            vec[:] = 0.0
                            vec[one_slot] = np.float32(val)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]

                # Collapse multi-tap conv on Q/K/V channels reading ONLY `one_slot` to lag-0 sum
                # (batched per layer first, per-channel fallback; rejected automatically if ramp matters!)
                if out.conv_size > 1:
                    cc_items: list[tuple[float, str, int, int, float]] = []
                    for c_attr, r_is_one in (
                        ("q_conv", lambda h_i, u_i: int(np.count_nonzero(ly.q[h_i, u_i])) == 1 and ly.q[h_i, u_i, one_slot] != 0.0),
                        ("k_conv", lambda h_i, u_i: int(np.count_nonzero(ly.k[h_i, u_i])) == 1 and ly.k[h_i, u_i, one_slot] != 0.0),
                        ("v_conv", lambda h_i, u_i: int(np.count_nonzero(ly.ov[h_i, u_i, 1])) == 1 and ly.ov[h_i, u_i, 1, one_slot] != 0.0),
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
                        cand_all = out.copy(layers={l}, copy_io=False)
                        for _, c_attr, h, u, c_sum in cc_items:
                            getattr(cand_all.layers[l], c_attr)[h, u] = 0.0
                            getattr(cand_all.layers[l], c_attr)[h, u, -1] = np.float32(c_sum)
                        if _ok(ok_fn, cand_all, start_site=site_a, edit_layer=l):
                            out = cand_all
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                        elif len(cc_items) > 1:
                            def _apply_cc(c_ly_x: Layer, it: tuple[float, str, int, int, float]) -> None:
                                _, c_attr_i, h_i, u_i, c_sum_i = it
                                getattr(c_ly_x, c_attr_i)[h_i, u_i] = 0.0
                                getattr(c_ly_x, c_attr_i)[h_i, u_i, -1] = np.float32(c_sum_i)

                            _probe1_bisect_layer(l, site_a, cc_items, _apply_cc)
                            ly = out.layers[l]

    # 7. Vectorized Collinear SwiGLU snapping (`gate ≈ c * up` -> single shared read direction)
    if M > 0:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or not ly.mlp[:, 2].any():
                continue
            site_m = f"L{l} mlp"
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
            Wg = _to_like(ly.mlp[check_u, 0], nr_m)
            Wu = _to_like(ly.mlp[check_u, 1], nr_m)
            ga = (nr_m @ Wg.T).reshape(-1, len(check_u)).float()
            ua = (nr_m @ Wu.T).reshape(-1, len(check_u)).float()
            # Single batched GPU reduction -> 1 host transfer (zero per-unit .item() syncs!)
            denom_t = (ga * ga).sum(dim=0)
            un2_t = (ua * ua).sum(dim=0)
            dot_t = (ga * ua).sum(dim=0)
            alpha_t = dot_t / denom_t.clamp_min(1e-12)
            err_t = (ua - ga * alpha_t.unsqueeze(0)).square().sum(dim=0) / un2_t.clamp_min(1e-12)
            denom_np, un2_np, alpha_np, err_np = (
                _np64(denom_t), _np64(un2_t), _np64(alpha_t), _np64(err_t)
            )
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
                snaps_col.sort(key=lambda it: it[0])  # cleanest collinear matches first
                c = out.copy(layers={l}, copy_io=False)
                for _, u_i, new_wu, new_wd in snaps_col:
                    c.layers[l].mlp[u_i, 1] = new_wu
                    c.layers[l].mlp[u_i, 2] = new_wd
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                elif len(snaps_col) > 1:
                    # Bisect cleanest prefix when full layer batch exceeds tolerance
                    lo_s, hi_s, best_s = 1, len(snaps_col) - 1, None
                    while lo_s <= hi_s:
                        mid_s = (lo_s + hi_s) // 2
                        c2 = out.copy(layers={l}, copy_io=False)
                        for _, u_i, new_wu, new_wd in snaps_col[:mid_s]:
                            c2.layers[l].mlp[u_i, 1] = new_wu
                            c2.layers[l].mlp[u_i, 2] = new_wd
                        if _ok(ok_fn, c2, start_site=site_m, edit_layer=l):
                            best_s = c2
                            lo_s = mid_s + 1
                        else:
                            hi_s = mid_s - 1
                    if best_s is not None:
                        out = best_s
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return _finalize_stage_gauge(lst, out, init_out)


def _stage_realign_subsets(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    allow_same_rank: bool = True,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3b: SVD-realign structurally constant-open (`one_slot`-snapped) bTGA OV subsets
    inside any head and constant-open MLP subsets inside any layer whenever kurtosis vs. Haar
    rotations confirms the subset's basis is unprivileged. Gated units (and bGDN OV units, whose
    value conv/SiLU and RMSNorm make their basis privileged) stay untouched."""
    init_out = out = lst
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is None:
        return out

    # 1. Constant-open OV subsets within each bTGA head
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "btga":
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        A_l = run.layers[l]["A"]
        for h in range(H):
            open_ov = [
                u for u in range(D)
                if ly.ov[h, u].any() and _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if len(open_ov) <= 1:
                continue
            Wg = _to_like(ly.ov[h, open_ov, 0], nr_a)
            Wv = _to_like(ly.ov[h, open_ov, 1], nr_a)
            g_mean = _np32(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0))
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ ly.ov[h, open_ov, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_ov) if allow_same_rank else len(open_ov) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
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

    # 1b. Constant-open same-lag single-tap OV subsets within each bGDN head (kurtosis-guarded)
    run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05 or "o" not in run.layers[l]:
            continue
        o_l = run.layers[l]["o"]
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            by_lag: dict[int, list[tuple[int, float]]] = {}
            for u in range(D):
                if not ly.ov[h, u, 2].any() or not _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one):
                    continue
                nz_t = np.flatnonzero(ly.v_conv[h, u])
                if len(nz_t) == 1:
                    lag = int(nz_t[0])
                    by_lag.setdefault(lag, []).append((u, float(ly.v_conv[h, u, lag])))
            for lag, items in by_lag.items():
                if len(items) <= 1:
                    continue
                open_ov = [u for u, _ in items]
                o_open = o_l[:, :, h, open_ov].reshape(-1, len(open_ov))
                if not _basis_is_unprivileged(o_open):
                    continue
                Wg = _to_like(ly.ov[h, open_ov, 0], nr_a)
                g_mean = _np32(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0))
                taps_v = np.array([tv for _, tv in items], dtype=np.float64)
                # Try orthogonal SVD compression on `W_v_eff = diag(taps_v) @ W_v` vs `W_o * g_mean`
                M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ (
                    ly.ov[h, open_ov, 1].astype(np.float64) * taps_v[:, None]
                )
                U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
                nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                max_r = min(len(open_ov) - 1, nz_r)  # only accept strict rank drop on bGDN
                if max_r <= 0:
                    continue
                gv = np.zeros(d, dtype=np.float32)
                gv[one_slot] = np.float32(6.0 / nr_one)
                g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                tap_scale = float(np.sqrt(np.mean(np.square(taps_v))))
                if tap_scale < 1e-6:
                    continue
                # Orient SVD modes so `mean(nr_a @ Vt[r_i]) >= 0` (avoids 50% SiLU sign-crush!)
                # and compute empirical RMSNorm_D energy compensation across head h!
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
                    # Approximate retained open-subset energy by singular value share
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

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or not ly.mlp.any():
                continue
            site_m = f"L{l} mlp"
            nr_m = _norm_resid(run, site_m)
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            open_mlp = [
                u for u in range(M)
                if ly.mlp[u].any() and _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if len(open_mlp) <= 1:
                continue
            Wg = _to_like(ly.mlp[open_mlp, 0], nr_m)
            Wu = _to_like(ly.mlp[open_mlp, 1], nr_m)
            a_mean = _np32(F.silu(nr_m @ Wg.T).reshape(-1, len(open_mlp)).mean(0))
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (ly.mlp[open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ ly.mlp[open_mlp, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_mlp, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_mlp) if allow_same_rank else len(open_mlp) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            a_eff = float(6.0 / (1.0 + math.exp(-6.0)))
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

    return _finalize_stage_gauge(lst, out, init_out)

