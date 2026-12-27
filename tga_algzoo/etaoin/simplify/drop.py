"""Stage 2a coarse dropping and Stage 2b RelP-ordered unit bisection dropping."""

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

from .bgdn_drop import _drop_units_with_mean_absorb, _prune_bgdn_controls_and_convs
from .eval import _BoundOk, _FastEval, _accept, _get_run, _np32, _np64, _ok, _to_like
from .gauge import (
    _cleanup_dead_kq,
    _constant_anchor_slot,
    _constant_anchor_slot_from_resid,
    _eye_row,
    _head_alive,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _prune_k_head,
    _prune_q_head,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
)
from .eval import _bisect_step_tol, _init_resid_0, _route_br_sublayer, _silu_f32, _step_attn_sublayer, _step_skipped_layer_resid

def _stage_coarse_drop(
    lst: Listing,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform bTGA heads, dead heads, and depleted head-finish cleanup."""
    out = lst
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac_c = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_c = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0

    if layer_set is None and out.pos_embed and out.pos.any():
        c = out.copy(layers=(), copy_io=True)
        c.pos[:] = 0.0
        if _ok(ok_fn, c):
            out = c
            _accept(ok_fn, out)
        elif out.vocab is not None:
            # Constant positional bias on a discrete task folds cleanly into token embeddings
            c = out.copy(layers=(), copy_io=True)
            pos_mu = c.pos.astype(np.float64).mean(axis=0, keepdims=True)
            c.embed = (c.embed.astype(np.float64) + pos_mu).astype(np.float32)
            c.pos[:] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)
        if out.pos.any():
            # On compact discrete tasks, fold exact 0-KL median positional offset into `embed` so
            # BOS/EOS-only models expose zero rows in `pos` before per-position pruning!
            if out.vocab is not None and out.vocab <= 256:
                pos_med = np.median(out.pos.astype(np.float64), axis=0, keepdims=True)
                if np.abs(pos_med).max() > 1e-6:
                    c_med = out.copy(layers=(), copy_io=True)
                    c_med.embed = (c_med.embed.astype(np.float64) + pos_med).astype(np.float32)
                    c_med.pos = (c_med.pos.astype(np.float64) - pos_med).astype(np.float32)
                    c_med.pos[np.abs(c_med.pos) < 1e-6] = 0.0
                    if (
                        float(np.square(c_med.pos.astype(np.float64)).sum())
                        < 0.99 * float(np.square(out.pos.astype(np.float64)).sum())
                        and _ok(ok_fn, c_med)
                    ):
                        out = c_med
                        _accept(ok_fn, out)
            # Per-position pruning by ascending row norm (e.g. BOS-only pos[0] with pos[1:] -> 0)
            live_p = np.flatnonzero(out.pos.any(axis=-1))
            if len(live_p) > 1:
                p_nrm = np.linalg.norm(out.pos[live_p].astype(np.float64), axis=-1)
                ord_p = live_p[np.argsort(p_nrm, kind="stable")]
                lo_p, hi_p, best_p = 1, len(ord_p) - 1, None
                while lo_p <= hi_p:
                    mid_p = (lo_p + hi_p) // 2
                    c = out.copy(layers=(), copy_io=True)
                    c.pos[ord_p[:mid_p]] = 0.0
                    if _ok(ok_fn, c):
                        best_p = c
                        lo_p = mid_p + 1
                    else:
                        hi_p = mid_p - 1
                if best_p is not None:
                    out = best_p
                    _accept(ok_fn, out)

    if layer_set is None and out.val_bias is not None and out.val_bias.any():
        c = out.copy(layers=(), copy_io=True)
        c.val_bias[:] = 0.0
        if _ok(ok_fn, c):
            out = c
            _accept(ok_fn, out)

    sublayers: list[tuple[float, int, str]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _mixer_alive(ly):
            sublayers.append((float(scores["ov"][l].sum()), l, "attn"))
        if M > 0 and ly.mlp.any():
            sublayers.append((float(scores["mlp"][l].sum()), l, "mlp"))
    sublayers.sort(key=lambda t: (t[0], t[1]))

    def _zero_sub(c: Listing, l: int, kind: str) -> None:
        if kind == "mlp":
            c.layers[l].mlp[:] = 0.0
        else:
            _zero_mixer(c.layers[l])

    def _accept_fast_2a(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str, part: str) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False
        if ev.cur_prep is not None:
            ev.cur_prep = ev.cur_prep.with_layer(l_idx, new_out.layers[l_idx], new_out, part=part, logits_only=True)
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    run_2a: Run | None = None
    for _, l, kind in sublayers:
        ly = out.layers[l]
        if (kind == "mlp" and not ly.mlp.any()) or (kind == "attn" and not _mixer_alive(ly)):
            continue
        site = f"L{l} {kind}"
        if ev is not None:
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            w_key = "mlp write" if kind == "mlp" else "attn write"
            if w_key in run_2a.layers[l]:
                w_sub = run_2a.layers[l][w_key]
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site, -w_sub)
                    ok_s, res_s = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    next_site = (
                        f"L{l} mlp"
                        if (kind == "attn" and M > 0)
                        else (f"L{l + 1} attn" if l + 1 < L else "output")
                    )
                    at_l = slice(-1, None) if (kind == "attn" and out.readout == "last" and l == L - 1) else slice(None)
                    r_next = run_2a.resid[site][:, at_l] if kind == "attn" else run_2a.resid[site]
                    inj_s = ev._inject_at(l, kind, int(r_next.shape[1]))
                    if inj_s is not None:
                        r_next = r_next + inj_s
                    ok_s, res_s = ev.check_from_resid(
                        r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_s:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_sub(c, l, kind)
                    out = c
                    _accept_fast_2a(out, res_s, ev._last_metrics, l, site, kind)
                    run_2a = None
                continue
        c = out.copy(layers={l}, copy_io=False)
        _zero_sub(c, l, kind)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None

    # Multi-layer cancelling-pair check on surviving adjacent sublayers (O(L) forwards)
    surv = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _mixer_alive(ly):
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and ly.mlp.any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        med_s = float(np.median([s[2] for s in surv]))
        for i in range(len(surv) - 1):
            l1, k1, s1 = surv[i]
            l2, k2, s2 = surv[i + 1]
            if s1 > med_s and s2 > med_s:
                continue
            ly1, ly2 = out.layers[l1], out.layers[l2]
            if ((k1 == "mlp" and not ly1.mlp.any()) or (k1 == "attn" and not _mixer_alive(ly1)) or
                    (k2 == "mlp" and not ly2.mlp.any()) or (k2 == "attn" and not _mixer_alive(ly2))):
                continue
            site = f"L{l1} {k1}"
            c = out.copy(layers={l1, l2}, copy_io=False)
            _zero_sub(c, l1, k1)
            _zero_sub(c, l2, k2)
            ed_map = {l1: "both"} if l1 == l2 else {l1: k1, l2: k2}
            if _ok(ok_fn, c, start_site=site, edit_layers=ed_map):
                out = c
                _accept(ok_fn, out, start_site=site)
                run_2a = None

    # Try uniform heads on bTGA layers (all Q/K dropped, B = I, gamma = 1)
    qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "btga" and (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    qk_heads.sort(key=lambda t: (t[0], t[1]))
    if len(qk_heads) < 16:
        for _, l, h in qk_heads:
            site = f"L{l} attn"
            c = out.copy(layers={l}, copy_io=False)
            _zero_btga_qk(c.layers[l], h)
            if _ok(ok_fn, c, start_site=site, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site, edit_layer=l)
                run_2a = None
    else:
        # W2b: RelP-ordered probe-1 + bisection + bounded max_miss=3 tail scan on large head counts
        def _try_unif_prefix(pref: list[tuple[float, int, int]]) -> tuple[Listing, str] | None:
            l_set = {l_i for _, l_i, _ in pref}
            min_l = min(l_set)
            site_p = f"L{min_l} attn"
            c_p = out.copy(layers=l_set, copy_io=False)
            for _, l_i, h_i in pref:
                _zero_btga_qk(c_p.layers[l_i], h_i)
            ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
            if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                return c_p, site_p
            return None

        best_k_u = 0
        best_u_res: tuple[Listing, str] | None = None
        failed_u_k: set[int] = set()
        r1_u = _try_unif_prefix(qk_heads[:1])
        if r1_u is not None:
            best_k_u = 1
            best_u_res = r1_u
            lo_u, hi_u = 2, len(qk_heads)
            while lo_u <= hi_u:
                mid_u = (lo_u + hi_u) // 2
                rm_u = _try_unif_prefix(qk_heads[:mid_u])
                if rm_u is not None:
                    best_k_u = mid_u
                    best_u_res = rm_u
                    lo_u = mid_u + 1
                else:
                    failed_u_k.add(mid_u)
                    hi_u = mid_u - 1
        else:
            failed_u_k.add(1)
        if best_k_u > 0 and best_u_res is not None:
            out, site_u = best_u_res
            _accept(ok_fn, out, start_site=site_u)
            run_2a = None
        misses_u = 0
        for idx_u in range(best_k_u, len(qk_heads)):
            if misses_u >= 3:
                break
            if idx_u == best_k_u and (best_k_u + 1) in failed_u_k:
                misses_u += 1
                continue
            _, l, h = qk_heads[idx_u]
            site = f"L{l} attn"
            c = out.copy(layers={l}, copy_io=False)
            _zero_btga_qk(c.layers[l], h)
            if _ok(ok_fn, c, start_site=site, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site, edit_layer=l)
                run_2a = None
                misses_u = 0
            else:
                misses_u += 1

    # Try constant-QK / uniform-recurrence head collapse on bGDN layers (exact bGDN analogue of
    # uniform bTGA heads: collapses entire Q/K/q_conv/k_conv/B_h to 1-channel `one_slot` pair!)
    bgdn_qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "bgdn" and (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h)
        and (
            int(ly.q[h].any(axis=-1).sum()) > 1
            or int(ly.k[h].any(axis=-1).sum()) > 1
            or int(np.count_nonzero(ly.q[h])) > 1
            or int(np.count_nonzero(ly.k[h])) > 1
            or int(np.count_nonzero(ly.q_conv[h])) > 1
            or int(np.count_nonzero(ly.k_conv[h])) > 1
        )
    ]
    if bgdn_qk_heads and ev is not None:
        if run_2a is None:
            run_2a = ev.ensure_run(out)
        one_s_2a = _constant_anchor_slot(run_2a, out.d)
        if one_s_2a is not None:
            bgdn_qk_heads.sort(key=lambda t: (t[0], t[1]))
            prefilter_qk = len(bgdn_qk_heads) > 16
            bgdn_layer_cache: dict[int, tuple] = {}
            misses_bgdn = 0
            for _, l, h in bgdn_qk_heads:
                if not _head_alive(out.layers[l], h):
                    continue
                site = f"L{l} attn"
                if run_2a is None:
                    run_2a = ev.ensure_run(out)
                    bgdn_layer_cache.clear()
                ly_l = out.layers[l]
                D_l = ly_l.head_dim
                is_last_l = out.readout == "last" and l == L - 1
                at_l = slice(-1, None) if is_last_l else slice(None)
                if l not in bgdn_layer_cache:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    lh = list(pl_l.live_heads)
                    h_to_hi = {hh: idx for idx, hh in enumerate(lh)}
                    nr_a_2a = _norm_resid(run_2a, site)
                    B_n, T_n = nr_a_2a.shape[0], nr_a_2a.shape[1]
                    Tq_n = 1 if is_last_l else T_n
                    Hl = len(lh)
                    HlD = Hl * D_l
                    all_lin = nr_a_2a @ pl_l.W_all_sub.T
                    qkv_lin, raw_a_l, raw_b_l = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    q_full_l, k_full_l, v_act_l = fused_qkv_conv_silu_l2norm(
                        qkv_lin, pl_l.qkv_conv_sub, n_heads=Hl, head_dim=D_l, eps=EPS
                    )
                    sig_g_l = torch.sigmoid(nr_a_2a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D_l)
                    q_var_l = _np32(1.0 - q_full_l[:, at_l].float().mean(dim=(0, 1)).square().sum(dim=-1))
                    k_var_l = _np32(1.0 - k_full_l.float().mean(dim=(0, 1)).square().sum(dim=-1))
                    nr_one_2a = float(nr_a_2a[..., one_s_2a].mean().item())
                    bgdn_layer_cache[l] = (
                        pl_l, h_to_hi, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l, q_var_l, k_var_l, nr_one_2a,
                    )
                pl_l, h_to_hi, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l, q_var_l, k_var_l, nr_one_2a = bgdn_layer_cache[l]
                if h not in h_to_hi or abs(nr_one_2a) < 0.05:
                    continue
                hi = h_to_hi[h]
                if prefilter_qk and (float(q_var_l[hi]) >= 0.5 or float(k_var_l[hi]) >= 0.5):
                    continue
                sgn_one = 1.0 if nr_one_2a >= 0.0 else -1.0
                B_n, T_n = nr_a_2a.shape[0], nr_a_2a.shape[1]
                Tq_n = 1 if is_last_l else T_n
                ov_h = run_2a.layers[l]["ov"][:, :, h * D_l : (h + 1) * D_l]
                Wo_h = pl_l.Wo_sub[hi * D_l : (hi + 1) * D_l]
                write_old_h = ov_h @ Wo_h

                q_act_0 = _silu_f32(nr_a_2a[..., one_s_2a] * (4.0 * sgn_one))
                q_u_0 = l2norm(q_act_0.unsqueeze(-1), EPS).squeeze(-1)
                q_1 = nr_a_2a.new_zeros(B_n, Tq_n, 1, D_l)
                q_1[:, :, 0, 0] = q_u_0[:, at_l]
                k_1 = nr_a_2a.new_zeros(B_n, T_n, 1, D_l)
                k_1[:, :, 0, 0] = q_u_0
                v_1 = v_act_l[:, :, hi : hi + 1]
                raw_a_1 = raw_a_l[:, :, hi : hi + 1]
                raw_b_1 = raw_b_l[:, :, hi : hi + 1]
                A_log_1 = pl_l.A_log_sub[hi : hi + 1]
                dt_b_1 = pl_l.dt_bias_sub[hi : hi + 1]
                gate_dt = torch.float32 if nr_a_2a.dtype in (torch.float16, torch.bfloat16) else nr_a_2a.dtype
                if (not is_last_l) and nr_a_2a.dtype != torch.float64 and should_use_fla_gdn(nr_a_2a.device, T_n, D_l):
                    out_raw_1, _ = fla_gdn_recurrence(
                        q=q_1, k=k_1, v=v_1, scale=D_l**-0.5,
                        b_logits=raw_b_1, raw_decay=raw_a_1, A_log=A_log_1, dt_bias=dt_b_1, output_final_state=False,
                    )
                else:
                    decay_1 = gdn_decay(raw_a_1, A_log_1, dt_b_1).transpose(1, 2)
                    beta_1 = (2.0 * torch.sigmoid(raw_b_1.to(gate_dt))).transpose(1, 2)
                    out_raw_1, _ = gdn_recurrence(
                        (q_1 * (D_l**-0.5)).transpose(1, 2),
                        k_1.transpose(1, 2),
                        v_1.transpose(1, 2),
                        None,
                        beta_1,
                        decay_h=decay_1,
                        b_logits=raw_b_1,
                        raw_decay=raw_a_1,
                        A_log=A_log_1,
                        dt_bias=dt_b_1,
                        last_only=is_last_l,
                    )
                o_1 = F.rms_norm(out_raw_1, (D_l,), None, EPS).to(nr_a_2a.dtype)[:, :, 0]
                write_new_h = (sig_g_l[:, :, hi] * o_1) @ Wo_h

                accepted_h = False
                for w_sign in (1.0, -1.0):
                    delta_w = (write_new_h if w_sign > 0.0 else -write_new_h) - write_old_h
                    if use_br:
                        next_site, br_cand = br_state_with_delta(out, run_2a, site, delta_w)
                        ok_h, res_h = ev.check_from_br(
                            br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    else:
                        next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                        r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] + delta_w)
                        inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                        if inj_a is not None:
                            r_next = r_next + inj_a
                        ok_h, res_h = ev.check_from_resid(
                            r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    if ok_h:
                        c = out.copy(layers={l}, copy_io=False)
                        c_ly = c.layers[l]
                        c_ly.q[h] = 0.0
                        c_ly.k[h] = 0.0
                        c_ly.q_conv[h] = 0.0
                        c_ly.k_conv[h] = 0.0
                        c_ly.B[h] = np.eye(D_l, dtype=np.float32)
                        c_ly.q[h, 0, one_s_2a] = np.float32(sgn_one)
                        c_ly.k[h, 0, one_s_2a] = np.float32(sgn_one)
                        c_ly.q_conv[h, 0, -1] = np.float32(4.0)
                        c_ly.k_conv[h, 0, -1] = np.float32(4.0)
                        if w_sign < 0.0:
                            c_ly.ov[h, :, 2] = (-c_ly.ov[h, :, 2].astype(np.float64)).astype(np.float32)
                        out = c
                        _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                        run_2a = None
                        bgdn_layer_cache.clear()
                        accepted_h = True
                        misses_bgdn = 0
                        break
                if not accepted_h:
                    misses_bgdn += 1
                    if prefilter_qk and misses_bgdn >= 4:
                        break

    # Drop dead heads (both bTGA and bGDN) — zero-upload via check_from_br / check_from_resid
    live_heads = [
        (float(scores["ov"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h)
    ]
    live_heads.sort(key=lambda t: (t[0], t[1]))

    def _try_drop_single_head(l: int, h: int) -> bool:
        nonlocal out, run_2a
        if not _head_alive(out.layers[l], h):
            return False
        site = f"L{l} attn"
        if ev is not None:
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            if "ov" in run_2a.layers[l] and "attn write" in run_2a.layers[l]:
                ly_l = out.layers[l]
                D_l = ly_l.head_dim
                ov_h = run_2a.layers[l]["ov"][:, :, h * D_l : (h + 1) * D_l]
                prep_l = ev.ensure_prep(out, logits_only=True).layers[l]
                if prep_l.Wo is not None:
                    Wo_h = prep_l.Wo[h * D_l : (h + 1) * D_l]
                else:
                    Wo_h = _to_like(ly_l.ov[h, :, 2], ov_h)
                write_h = ov_h @ Wo_h
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site, -write_h)
                    ok_h, res_h = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                    at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
                    r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] - write_h)
                    inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                    if inj_a is not None:
                        r_next = r_next + inj_a
                    ok_h, res_h = ev.check_from_resid(
                        r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_h:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_head(c.layers[l], h)
                    out = c
                    _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                    run_2a = None
                    return True
                return False
        c = out.copy(layers={l}, copy_io=False)
        _zero_head(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None
            return True
        return False

    if len(live_heads) < 16:
        for _, l, h in live_heads:
            _try_drop_single_head(l, h)
    else:
        # W2b: RelP-ordered probe-1 + bisection + bounded max_miss=3 tail scan on large head counts
        start_idx_dh = 0
        misses_dh = 0
        failed_dh_k: set[int] = set()
        if _try_drop_single_head(live_heads[0][1], live_heads[0][2]):
            start_idx_dh = 1
            rem_dh = live_heads[1:]

            def _try_dead_prefix(pref: list[tuple[float, int, int]]) -> tuple[Listing, str] | None:
                l_set = {l_i for _, l_i, _ in pref}
                min_l = min(l_set)
                site_p = f"L{min_l} attn"
                c_p = out.copy(layers=l_set, copy_io=False)
                for _, l_i, h_i in pref:
                    _zero_head(c_p.layers[l_i], h_i)
                ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
                if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                    return c_p, site_p
                return None

            best_k_dh = 0
            best_dh_res: tuple[Listing, str] | None = None
            if rem_dh:
                lo_d, hi_d = 1, len(rem_dh)
                while lo_d <= hi_d:
                    mid_d = (lo_d + hi_d) // 2
                    rm_d = _try_dead_prefix(rem_dh[:mid_d])
                    if rm_d is not None:
                        best_k_dh = mid_d
                        best_dh_res = rm_d
                        lo_d = mid_d + 1
                    else:
                        failed_dh_k.add(mid_d)
                        hi_d = mid_d - 1
            if best_k_dh > 0 and best_dh_res is not None:
                out, site_d = best_dh_res
                _accept(ok_fn, out, start_site=site_d)
                run_2a = None
            start_idx_dh = 1 + best_k_dh
            for idx_d in range(start_idx_dh, len(live_heads)):
                if misses_dh >= 3:
                    break
                if idx_d == start_idx_dh and (best_k_dh + 1) in failed_dh_k:
                    misses_dh += 1
                    continue
                if _try_drop_single_head(live_heads[idx_d][1], live_heads[idx_d][2]):
                    misses_dh = 0
                else:
                    misses_dh += 1
        else:
            misses_dh = 1
            for idx_d in range(1, len(live_heads)):
                if misses_dh >= 3:
                    break
                if _try_drop_single_head(live_heads[idx_d][1], live_heads[idx_d][2]):
                    misses_dh = 0
                else:
                    misses_dh += 1

    # Head-finish cleanup: when a head has >=50% of its OV channels already zeroed (e.g. peeled)
    # and <=16 live OV channels left, explicitly test dropping the remaining live OV channels
    # (raw zero-drop first, then mean-absorbed drop) as a single coarse move to free all Q/K/B/convs.
    finish_heads: list[tuple[float, int, int]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        D_l = ly.head_dim
        for h in range(ly.heads):
            if not _head_alive(ly, h):
                continue
            n_live_ov = int(ly.ov[h, :, 2].any(axis=-1).sum())
            if 0 < n_live_ov <= 16 and 2 * n_live_ov <= D_l:
                finish_heads.append((float(scores["ov"][l, h, :D_l].sum()), l, h))
    finish_heads.sort(key=lambda t: (t[0], t[1]))
    if finish_heads:
        for _, l, h in finish_heads:
            if not _head_alive(out.layers[l], h):
                continue
            if _try_drop_single_head(l, h):
                continue
            # Mean-absorbed whole-head finish check
            if ev is None:
                continue
            site = f"L{l} attn"
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            if "ov" not in run_2a.layers[l] or "attn write" not in run_2a.layers[l]:
                continue
            ly_l = out.layers[l]
            H_l, D_l = ly_l.heads, ly_l.head_dim
            ov_all_l = run_2a.layers[l]["ov"]
            ov_h = ov_all_l[:, :, h * D_l : (h + 1) * D_l]
            prep_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if prep_l.Wo is not None:
                Wo_h = prep_l.Wo[h * D_l : (h + 1) * D_l]
            else:
                Wo_h = _to_like(ly_l.ov[h, :, 2], ov_h)
            write_h = ov_h @ Wo_h
            wh_mu_t = write_h.reshape(-1, out.d).float().mean(dim=0)
            wh_mu_np = _np64(wh_mu_t)
            if float(np.linalg.norm(wh_mu_np)) < 1e-4:
                continue
            # Fast GPU pre-check: if ideal mean-ablation of head h fails, skip carrier search!
            delta_m = wh_mu_t.view(1, 1, out.d).to(write_h.dtype) - write_h
            if use_br:
                next_site, br_cand = br_state_with_delta(out, run_2a, site, delta_m)
                ok_m, _ = ev.check_from_br(br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c)
            else:
                next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
                r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] + delta_m)
                inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                if inj_a is not None:
                    r_next = r_next + inj_a
                ok_m, _ = ev.check_from_resid(r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c)
            if not ok_m:
                continue

            c_drop = out.copy(layers={l}, copy_io=False)
            _zero_head(c_drop.layers[l], h)
            absorbed = False

            # Target (a): same-layer constant-open surviving OV carrier in another head ch != h
            if _mixer_alive(c_drop.layers[l]):
                ov_f = ov_all_l.reshape(-1, H_l * D_l).float()
                ov_mu = _np32(ov_f.mean(dim=0))
                ov_sd = _np32(ov_f.std(dim=0))
                live_m = c_drop.layers[l].ov[:, :, 2].any(axis=-1).reshape(-1)
                abs_mu = np.abs(ov_mu)
                ok_car = live_m & (abs_mu > 0.1) & (ov_sd < 0.05 * abs_mu)
                if ok_car.any():
                    cand_i = np.flatnonzero(ok_car)
                    best_ci = int(cand_i[int(np.argmin(ov_sd[cand_i] / abs_mu[cand_i]))])
                    ch, cu = best_ci // D_l, best_ci % D_l
                    cmu = float(ov_mu[best_ci])
                    cand = c_drop.copy(layers={l}, copy_io=False)
                    cand.layers[l].ov[ch, cu, 2] = (
                        cand.layers[l].ov[ch, cu, 2].astype(np.float64) + wh_mu_np / cmu
                    ).astype(np.float32)
                    if _ok(ok_fn, cand, start_site=site, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site, edit_layer=l)
                        run_2a = None
                        absorbed = True

            # Target (b): IO constant bias (only in full-model mode when `layer_set is None`)
            if not absorbed and layer_set is None:
                if out.vocab is not None and out.vocab <= 64:
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.embed = (cand.embed.astype(np.float64) + wh_mu_np[None, :]).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True
                elif out.val_bias is not None:
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.val_bias = (cand.val_bias.astype(np.float64) + wh_mu_np).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True
                elif out.pos_embed and out.pos is not None and out.pos.any():
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.pos = (cand.pos.astype(np.float64) + wh_mu_np[None, :]).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True

    return out


def _cleanup_dead_kq_head(
    mixer: str,
    q_any: np.ndarray,
    k_any: np.ndarray,
    B_h: np.ndarray,
    gamma_h: np.ndarray | None,
    q_conv_any: np.ndarray | None,
    k_conv_any: np.ndarray | None,
    eye_D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Lightweight head-only equivalent of `_cleanup_dead_kq` operating on `[D]`/`[D, D]` arrays
    with zero `Layer.copy()` allocation."""
    ql = q_any.copy()
    kl = k_any.copy()
    B_n = B_h.copy()
    gm_n = None if gamma_h is None else gamma_h.copy()

    b_row_any = B_n.any(axis=-1)
    if mixer == "btga":
        assert gm_n is not None
        dead_q = (~ql) | (~b_row_any) | (gm_n == 0.0)
    else:
        assert q_conv_any is not None
        dead_q = (~ql) | (~b_row_any) | (~q_conv_any)
    if dead_q.any():
        B_n[dead_q] = eye_D[dead_q]
        if gm_n is not None:
            gm_n[dead_q] = 1.0
        ql[dead_q] = False

    if mixer == "btga":
        dead_k = ~kl
    else:
        assert k_conv_any is not None
        dead_k = (~kl) | (~k_conv_any)
    if dead_k.any():
        if ql.any():
            B_n[np.ix_(ql, dead_k)] = 0.0
        kl[dead_k] = False

    dead_q2 = ql & (~B_n.any(axis=-1))
    if dead_q2.any():
        B_n[dead_q2] = eye_D[dead_q2]
        if gm_n is not None:
            gm_n[dead_q2] = 1.0
        ql[dead_q2] = False

    if mixer == "btga" and kl.any():
        if not ql.any():
            kl[:] = False
        else:
            dead_k2 = kl & (~B_n[ql].any(axis=0))
            if dead_k2.any():
                kl[dead_k2] = False

    return ql, kl, B_n, gm_n


def _apply_head_kqb(
    out: Listing,
    l: int,
    h: int,
    ql: np.ndarray,
    kl: np.ndarray,
    B_n: np.ndarray,
    gm_n: np.ndarray | None,
) -> Listing:
    """Materialize a single `Layer.copy()` once on accept after lightweight K/Q/B bisection."""
    c = out.copy(layers={l}, copy_io=False)
    ly = c.layers[l]
    dead_q = ~ql
    dead_k = ~kl
    if dead_q.any():
        ly.q[h, dead_q] = 0.0
        if ly.mixer == "bgdn":
            ly.q_conv[h, dead_q] = 0.0
    if dead_k.any():
        ly.k[h, dead_k] = 0.0
        if ly.mixer == "bgdn":
            ly.k_conv[h, dead_k] = 0.0
    ly.B[h] = B_n
    if ly.mixer == "btga" and gm_n is not None:
        ly.gamma[h] = gm_n
    _cleanup_dead_kq(ly, h)
    return c




def _apply_layer_kqb(
    out: Listing,
    l: int,
    lh: list[int],
    ql_all: np.ndarray,
    kl_all: np.ndarray,
    B_all: np.ndarray,
    gm_all: np.ndarray | None,
) -> Listing:
    """Materialize a single `Layer.copy()` once on accept after per-layer pooled K/Q/B bisection."""
    c = out.copy(layers={l}, copy_io=False)
    ly = c.layers[l]
    for hi, h in enumerate(lh):
        dead_q = ~ql_all[hi]
        dead_k = ~kl_all[hi]
        if dead_q.any():
            ly.q[h, dead_q] = 0.0
            if ly.mixer == "bgdn":
                ly.q_conv[h, dead_q] = 0.0
        if dead_k.any():
            ly.k[h, dead_k] = 0.0
            if ly.mixer == "bgdn":
                ly.k_conv[h, dead_k] = 0.0
        ly.B[h] = B_all[hi]
        if ly.mixer == "btga" and gm_all is not None:
            ly.gamma[h] = gm_all[hi]
        _cleanup_dead_kq(ly, h)
    return c












def _stage_unit_drop(
    lst: Listing,
    x: torch.Tensor,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    probe_last: bool = False,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (bottom-up: attn K/Q/`B_h`/OV, then MLP).

    Walks `L0 -> L(L-1)` so pruned early units clean the residual stream before later layers
    are tested. When backed by `_FastEval` (for both standard and block-routed listings), steps
    `(r_cur, br_banks, br_partial)` forward locally one sublayer at a time on GPU (zero `O(L^2)`
    `ensure_run` suffix refreshes!), pools K/Q/`B_h` across all live heads in layer `l` into
    batched SDPA / bGDN WY launches, avoids `Layer.copy()` inside bisection loops, and uses
    `step_tol = max(1, N // 128)` for large pools (`N > 256`).
    """
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    run_cur: Run | None
    r_cur: torch.Tensor | None = None
    br_banks_cur: list[torch.Tensor] = []
    br_partial_cur: torch.Tensor | None = None
    dirty_resid = False
    if ev is not None:
        prep_init = ev.ensure_prep(out, logits_only=True)
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                r_cur = run_cur.resid["L0 attn"]
                if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                    r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
            dirty_resid = False
        else:
            run_cur = None
            if use_br:
                if ev.cur_run is not None and 0 in ev.cur_run.br_banks:
                    b0 = ev.cur_run.br_banks[0]
                    if b0.device != ev.device or b0.dtype != ev.dtype:
                        b0 = b0.to(device=ev.device, dtype=ev.dtype)
                else:
                    b0 = _init_resid_0(out, ev.x, prep_init)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True
    else:
        run_cur = _get_run(ok_fn, out, x)

    earliest_edit_site: str | None = None
    dirty_parts: dict[int, str] = {}

    def _mark_dirty(l_idx: int, part: str) -> None:
        prev = dirty_parts.get(l_idx)
        if prev is None or prev == part:
            dirty_parts[l_idx] = part
        else:
            dirty_parts[l_idx] = "both"

    def _note_edit(site: str) -> None:
        nonlocal earliest_edit_site
        if ev is None:
            return
        if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
            earliest_edit_site = site
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    def _record_fast_state(new_out: Listing, res_t: torch.Tensor, met: tuple[float, float | None, float | None]) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False

    def _sync_fast_accept(
        new_out: Listing,
        res_t: torch.Tensor,
        met: tuple[float, float | None, float | None],
        l_idx: int,
        site: str,
        part: str,
    ) -> None:
        assert ev is not None
        _record_fast_state(new_out, res_t, met)
        _mark_dirty(l_idx, part)
        _note_edit(site)

    max_target_l = max(layer_set) if layer_set else (L - 1)
    if layer_set is not None and not layer_set:
        return out

    for l in range(L):
        if layer_set is not None:
            if l > max_target_l:
                break
            if l not in layer_set:
                if ev is not None:
                    r_cur, br_banks_cur, br_partial_cur = _step_skipped_layer_resid(
                        out, ev, l, r_cur, br_banks_cur, br_partial_cur, run_cur, dirty_resid
                    )
                continue
        H, D = out.layers[l].heads, out.layers[l].head_dim
        ly = out.layers[l]
        eye_D = np.eye(D, dtype=np.float32)

        site_a = f"L{l} attn"
        next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
        at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        is_last_only = out.readout == "last" and l == L - 1
        opens = use_br and (l % K_br == 0)
        closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))
        kqb_changed = False
        attn_changed = False

        if ev is not None:
            pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if use_br:
                if not dirty_resid and run_cur is not None:
                    r_a = run_cur.resid[site_a]
                    if r_a.device != ev.device or r_a.dtype != ev.dtype:
                        r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_a = _route_br_sublayer(
                        br_banks_cur,
                        None if opens else br_partial_cur,
                        pl_l.attn_router_q_acc if pl_l.attn_router_q_acc is not None else pl_l.attn_router_q,
                        pl_l.attn_router_b,
                        slice(None),
                    )
            else:
                assert r_cur is not None
                r_a = r_cur

            B_n, T_n = r_a.shape[0], r_a.shape[1]
            Tq_n = 1 if is_last_only else T_n
            inj_a_l = ev._inject_at(l, "attn", Tq_n)

            def _eval_attn_write(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_l is None else (cand_aw + inj_a_l)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at_l] + aw_eff, next_site_a, frac=frac)

            if not _mixer_alive(out.layers[l]):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            else:
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                inv_sqrt_d = 1.0 / math.sqrt(D)
                gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype

                if not dirty_resid and run_cur is not None:
                    attn_write_cur = run_cur.layers[l]["attn write"]
                    ov_run_l = run_cur.layers[l]["ov"]
                    ov_by_h: list[torch.Tensor | None] = [
                        ov_run_l[:, :, h * D : (h + 1) * D] if _head_alive(ly, h) else None
                        for h in range(H)
                    ]
                else:
                    ov_by_h, attn_write_cur = _step_attn_sublayer(ly, pl_l, r_a, nr_a, out, l)

                head_acts_btga: list[torch.Tensor | None] = [None] * H
                head_out_raw_bgdn: list[torch.Tensor | None] = [None] * H
                head_sig_g_bgdn: list[torch.Tensor | None] = [None] * H

                if Hl > 0 and ly.mixer == "btga":
                    # Per-layer batched precompute across all live heads in layer l
                    v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                    sig_g_all = torch.sigmoid(
                        nr_a[:, at_l] @ _to_like(ly.ov[lh, :, 0].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, Tq_n, Hl, D)
                    q_silu_all = F.silu(
                        nr_a[:, at_l] @ _to_like(ly.q[lh].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, Tq_n, Hl, D)
                    k_silu_all = F.silu(
                        nr_a @ _to_like(ly.k[lh].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, T_n, Hl, D)
                    Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)
                    for hi, h in enumerate(lh):
                        head_acts_btga[h] = ov_by_h[h]

                    k_ch_e = _np64(k_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    q_ch_e = _np64(q_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]

                    def _eval_btga_layer(
                        ql_all: np.ndarray,
                        kl_all: np.ndarray,
                        gm_all: np.ndarray,
                        B_all: np.ndarray,
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        unif_h = (~ql_all.any(axis=-1)) | (~kl_all.any(axis=-1))  # [Hl]
                        if unif_h.all():
                            if not out.causal or is_last_only:
                                o_all = v_all.mean(dim=1, keepdim=True).expand(B_n, Tq_n, Hl, D)
                            else:
                                denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                o_all = v_all.cumsum(dim=1) / denom
                        else:
                            q_act = q_silu_all if ql_all.all() else q_silu_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                            k_act = k_silu_all if kl_all.all() else k_silu_all * _to_like(kl_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                            q_n = F.rms_norm(q_act, (D,), None, EPS) * _to_like(gm_all, r_a).view(1, 1, Hl, D)
                            k_n = F.rms_norm(k_act, (D,), None, EPS)
                            q_h = torch.matmul(q_n.transpose(1, 2), _to_like(B_all, r_a))  # [B, Hl, Tq, D]
                            if (
                                r_a.device.type == "cuda"
                                and r_a.dtype in (torch.bfloat16, torch.float16)
                                and not is_last_only
                                and T_n >= 32
                            ):
                                o_all = F.scaled_dot_product_attention(
                                    q_h, k_n.transpose(1, 2), v_all.transpose(1, 2),
                                    is_causal=out.causal, scale=inv_sqrt_d,
                                ).transpose(1, 2)
                            else:
                                sc = torch.matmul(q_h, k_n.permute(0, 2, 3, 1)) * inv_sqrt_d
                                if cmask is not None:
                                    sc = sc.masked_fill(cmask[at_l], float("-inf"))
                                o_all = torch.matmul(sc.softmax(-1), v_all.transpose(1, 2)).transpose(1, 2)
                            if unif_h.any():
                                u_idx = np.flatnonzero(unif_h).tolist()
                                v_u = v_all[:, :, u_idx]
                                if not out.causal or is_last_only:
                                    o_u = v_u.mean(dim=1, keepdim=True).expand(B_n, Tq_n, len(u_idx), D)
                                else:
                                    denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                    o_u = v_u.cumsum(dim=1) / denom
                                o_all = o_all.clone()
                                o_all[:, :, u_idx] = o_u
                        act_all = sig_g_all * o_all
                        aw = act_all.reshape(B_n, Tq_n, Hl * D) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, act_all, aw, lg_l, ev._last_metrics

                    def _cleanup_btga_all(
                        q_m: np.ndarray, k_m: np.ndarray, B_m: np.ndarray, gm_m: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                        ql_o = np.empty_like(q_m)
                        kl_o = np.empty_like(k_m)
                        B_o = np.empty_like(B_m)
                        gm_o = np.empty_like(gm_m)
                        for hi in range(Hl):
                            ql_o[hi], kl_o[hi], B_o[hi], gm_h = _cleanup_dead_kq_head(
                                "btga", q_m[hi], k_m[hi], B_m[hi], gm_m[hi], None, None, eye_D
                            )
                            assert gm_h is not None
                            gm_o[hi] = gm_h
                        return ql_o, kl_o, B_o, gm_o

                    # 2a. Pooled K units across all live bTGA heads in layer l
                    q_any_k = ly.q[lh].any(axis=-1)  # [Hl, D]
                    k_any_k = ly.k[lh].any(axis=-1)  # [Hl, D]
                    kh_nz, ku_nz = np.nonzero(k_any_k)
                    if len(kh_nz) > 0:
                        k_sc = scores["k"][l, np.asarray(lh)[kh_nz], ku_nz]
                        k_perm = np.argsort(-k_sc, kind="stable")
                        ord_kh, ord_ku = kh_nz[k_perm], ku_nz[k_perm]
                        n_k = len(ord_kh)
                        k_tot_e = (k_ch_e * k_any_k).sum(axis=-1)  # [Hl]
                        step_k = _bisect_step_tol(n_k)
                        lo, hi = 0, n_k
                        best_k = None
                        best_mid_k = n_k
                        tested_fail_k: set[int] = set()

                        def _try_btga_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_any_k, kl_try, ly.B[lh], ly.gamma[lh])
                            kept_e = (k_ch_e * kl_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (k_tot_e + EPS))
                            changed_h = (kl_try != k_any_k).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi_i in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(ratios[hi_i])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi_i in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi_i])
                                if r_h != 1.0:
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_btga_k_pool(mid_k: int):
                            kl_try = np.zeros((Hl, D), dtype=bool)
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            return _try_btga_k_mask(kl_try)

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_k.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_k.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA K units
                        cur_kl = np.zeros((Hl, D), dtype=bool)
                        if best_mid_k > 0:
                            cur_kl[ord_kh[:best_mid_k], ord_ku[:best_mid_k]] = True
                        n_skip_k = min(8, best_mid_k)
                        max_miss_k = 2 if n_k >= 16 else n_skip_k
                        consec_miss_k = 0
                        skip_k_changed = False
                        for idx_s in range(best_mid_k - 1, best_mid_k - 1 - n_skip_k, -1):
                            if consec_miss_k >= max_miss_k:
                                break
                            if idx_s == best_mid_k - 1 and (best_mid_k - 1) in tested_fail_k and not skip_k_changed:
                                consec_miss_k += 1
                                continue
                            trial_kl = cur_kl.copy()
                            trial_kl[ord_kh[idx_s], ord_ku[idx_s]] = False
                            acc_s = _try_btga_k_mask(trial_kl)
                            if acc_s is not None:
                                cur_kl = trial_kl
                                best_k = acc_s
                                skip_k_changed = True
                                consec_miss_k = 0
                            else:
                                consec_miss_k += 1
                        if best_k is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_k
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2b. Pooled Q units across all live bTGA heads in layer l
                    ly = out.layers[l]
                    q_any_q = ly.q[lh].any(axis=-1)
                    k_any_q = ly.k[lh].any(axis=-1)
                    qh_nz, qu_nz = np.nonzero(q_any_q)
                    if len(qh_nz) > 0:
                        q_sc = scores["q"][l, np.asarray(lh)[qh_nz], qu_nz]
                        q_perm = np.argsort(-q_sc, kind="stable")
                        ord_qh, ord_qu = qh_nz[q_perm], qu_nz[q_perm]
                        n_q = len(ord_qh)
                        q_tot_e = (q_ch_e * q_any_q).sum(axis=-1)
                        step_q = _bisect_step_tol(n_q)
                        lo, hi = 0, n_q
                        best_q = None
                        best_mid_q = n_q
                        tested_fail_q: set[int] = set()

                        def _try_btga_q_mask(ql_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(ql_try, k_any_q, ly.B[lh], ly.gamma[lh])
                            kept_e = (q_ch_e * ql_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (q_tot_e + EPS))
                            changed_h = (ql_try != q_any_q).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi_i in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(ratios[hi_i])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi_i in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi_i])
                                if r_h != 1.0:
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_btga_q_pool(mid_q: int):
                            ql_try = np.zeros((Hl, D), dtype=bool)
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            return _try_btga_q_mask(ql_try)

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_q.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_q.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA Q units
                        cur_ql = np.zeros((Hl, D), dtype=bool)
                        if best_mid_q > 0:
                            cur_ql[ord_qh[:best_mid_q], ord_qu[:best_mid_q]] = True
                        n_skip_q = min(8, best_mid_q)
                        max_miss_q = 2 if n_q >= 16 else n_skip_q
                        consec_miss_q = 0
                        skip_q_changed = False
                        for idx_s in range(best_mid_q - 1, best_mid_q - 1 - n_skip_q, -1):
                            if consec_miss_q >= max_miss_q:
                                break
                            if idx_s == best_mid_q - 1 and (best_mid_q - 1) in tested_fail_q and not skip_q_changed:
                                consec_miss_q += 1
                                continue
                            trial_ql = cur_ql.copy()
                            trial_ql[ord_qh[idx_s], ord_qu[idx_s]] = False
                            acc_s = _try_btga_q_mask(trial_ql)
                            if acc_s is not None:
                                cur_ql = trial_ql
                                best_q = acc_s
                                skip_q_changed = True
                                consec_miss_q = 0
                            else:
                                consec_miss_q += 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bTGA heads (sole-wire ballast weighted + skip-over!)
                    ly = out.layers[l]
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    wh_nz, wi_nz, wj_nz = np.nonzero(wire_m)
                    n_b = len(wh_nz)
                    if n_b > 1:
                        lh_arr = np.asarray(lh)
                        h_w = lh_arr[wh_nz]
                        b_sc = scores["B"][l, h_w, wi_nz, wj_nz].copy()
                        row_cnt = wire_m.sum(axis=-1)
                        col_cnt = wire_m.sum(axis=-2)
                        sole_q = row_cnt[wh_nz, wi_nz] == 1
                        sole_k = col_cnt[wh_nz, wj_nz] == 1
                        if sole_q.any():
                            b_sc[sole_q] = np.maximum(b_sc[sole_q], scores["q"][l, h_w[sole_q], wi_nz[sole_q]])
                        if sole_k.any():
                            b_sc[sole_k] = np.maximum(b_sc[sole_k], scores["k"][l, h_w[sole_k], wj_nz[sole_k]])
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        n_q_before = q_live_b.sum(axis=-1)
                        n_k_before = k_live_b.sum(axis=-1)
                        q_tot_b = (q_ch_e * q_live_b).sum(axis=-1)
                        k_tot_b = (k_ch_e * k_live_b).sum(axis=-1)
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None
                        best_mid_b = n_b
                        tested_fail_b: set[int] = set()

                        def _try_btga_b_pool(drop_h: np.ndarray, drop_i: np.ndarray, drop_j: np.ndarray):
                            B_try = ly.B[lh].copy()
                            B_try[drop_h, drop_i, drop_j] = 0.0
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_live_b, k_live_b, B_try, ly.gamma[lh])
                            n_qc = ql_c.sum(axis=-1)
                            n_kc = kl_c.sum(axis=-1)
                            shrunk = (n_qc > 0) & (n_kc > 0) & ((n_qc < n_q_before) | (n_kc < n_k_before))
                            if shrunk.any():
                                cq = np.sqrt(((q_ch_e * ql_c).sum(axis=-1) + EPS) / (q_tot_b + EPS))
                                ck = np.sqrt(((k_ch_e * kl_c).sum(axis=-1) + EPS) / (k_tot_b + EPS))
                                comps = cq * ck
                                if float(np.abs(comps[shrunk] - 1.0).max()) >= 1e-3:
                                    gm_comp = gm_c.copy()
                                    for hi_i in np.flatnonzero(shrunk).tolist():
                                        gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(comps[hi_i])).astype(np.float32)
                                    ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                    if ok_l:
                                        return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                            return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_b >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_btga_b_pool(ord_bh[mid : mid + 1], ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_b.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_btga_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_b.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA B_h wires
                        cur_drop_b = np.zeros_like(wire_m)
                        if best_mid_b < n_b:
                            cur_drop_b[ord_bh[best_mid_b:], ord_bi[best_mid_b:], ord_bj[best_mid_b:]] = True
                        n_skip_b = min(8, best_mid_b)
                        max_miss_b = 2 if n_b >= 16 else n_skip_b
                        consec_miss_b = 0
                        skip_b_changed = False
                        for idx_s in range(best_mid_b - 1, best_mid_b - 1 - n_skip_b, -1):
                            if consec_miss_b >= max_miss_b:
                                break
                            if idx_s == best_mid_b - 1 and (best_mid_b - 1) in tested_fail_b and not skip_b_changed:
                                consec_miss_b += 1
                                continue
                            trial_drop = cur_drop_b.copy()
                            trial_drop[ord_bh[idx_s], ord_bi[idx_s], ord_bj[idx_s]] = True
                            dh_s, di_s, dj_s = np.nonzero(trial_drop)
                            acc_s = _try_btga_b_pool(dh_s, di_s, dj_s)
                            if acc_s is not None:
                                cur_drop_b = trial_drop
                                best_b = acc_s
                                skip_b_changed = True
                                consec_miss_b = 0
                            else:
                                consec_miss_b += 1
                        if best_b is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_b
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True
                elif Hl > 0:  # bgdn: per-layer batched conv/SiLU/decay + query-independent WY cache across all Hl heads
                    HlD = Hl * D
                    all_lin = nr_a @ pl_l.W_all_sub.T
                    qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    qkv_conv_out = _silu_f32(_causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub))
                    q_act_full, k_act_all, v_act_all = (
                        t.reshape(B_n, T_n, Hl, D) for t in qkv_conv_out.split(HlD, dim=-1)
                    )
                    q_act_all = q_act_full[:, at_l]  # [B, Tq, Hl, D]
                    sig_g_all = torch.sigmoid(nr_a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D)
                    Wo_all = pl_l.Wo_sub  # [Hl*D, d]
                    decay_all = gdn_decay(raw_a_all, pl_l.A_log_sub, pl_l.dt_bias_sub).transpose(1, 2)  # [B, Hl, T]
                    beta_all = (2.0 * torch.sigmoid(raw_b_all.to(gate_dt))).transpose(1, 2)             # [B, Hl, T]
                    v_h4_all = v_act_all.transpose(1, 2)                                                 # [B, Hl, T, D]
                    for hi, h in enumerate(lh):
                        head_sig_g_bgdn[h] = sig_g_all[:, :, hi]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)  # [Hl, D]
                    kc_any_all = ly.k_conv[lh].any(axis=-1)  # [Hl, D]
                    use_fla_k = (not is_last_only) and r_a.dtype != torch.float64 and should_use_fla_gdn(r_a.device, T_n, D)

                    def _cleanup_bgdn_all(
                        q_m: np.ndarray, k_m: np.ndarray, B_m: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                        ql_o = np.empty_like(q_m)
                        kl_o = np.empty_like(k_m)
                        B_o = np.empty_like(B_m)
                        for hi in range(Hl):
                            ql_o[hi], kl_o[hi], B_o[hi], _ = _cleanup_dead_kq_head(
                                "bgdn", q_m[hi], k_m[hi], B_m[hi], None, qc_any_all[hi], kc_any_all[hi], eye_D
                            )
                        return ql_o, kl_o, B_o

                    def _eval_bgdn_k_layer(
                        ql_all: np.ndarray, kl_all: np.ndarray, B_all: np.ndarray
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        k_a = k_act_all if kl_all.all() else k_act_all * _to_like(kl_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u = l2norm(q_a, EPS)
                        k_u = l2norm(k_a, EPS)
                        B_t = _to_like(B_all, q_u)
                        q_routed = torch.einsum("bthd,hde->bthe", q_u, B_t)
                        if use_fla_k:
                            out_raw_all, _ = fla_gdn_recurrence(
                                q=q_routed,
                                k=k_u,
                                v=v_act_all,
                                scale=inv_sqrt_d,
                                b_logits=raw_b_all,
                                raw_decay=raw_a_all,
                                A_log=pl_l.A_log_sub,
                                dt_bias=pl_l.dt_bias_sub,
                                output_final_state=False,
                            )
                        else:
                            out_raw_all, _ = gdn_recurrence(
                                (q_routed * inv_sqrt_d).transpose(1, 2),
                                k_u.transpose(1, 2),
                                v_h4_all,
                                None,
                                beta_all,
                                decay_h=decay_all,
                                b_logits=raw_b_all,
                                raw_decay=raw_a_all,
                                A_log=pl_l.A_log_sub,
                                dt_bias=pl_l.dt_bias_sub,
                                last_only=is_last_only,
                            )
                        o_all = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                        aw = (sig_g_all * o_all).reshape(B_n, Tq_n, HlD) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, out_raw_all, aw, lg_l, ev._last_metrics

                    # 2a. Pooled K units across all live bGDN heads (pin top-1 live K per head -> lo=1 invariant)
                    q_any_k = ly.q[lh].any(axis=-1)
                    k_any_k = ly.k[lh].any(axis=-1)
                    pinned_k = np.zeros((Hl, D), dtype=bool)
                    for hi, h in enumerate(lh):
                        au = np.flatnonzero(k_any_k[hi])
                        if len(au) > 0:
                            u_pin = int(au[int(np.argmax(scores["k"][l, h, au]))])
                            pinned_k[hi, u_pin] = True
                    drop_pool_k = k_any_k & (~pinned_k)
                    kh_nz, ku_nz = np.nonzero(drop_pool_k)
                    if len(kh_nz) > 0:
                        k_sc = scores["k"][l, np.asarray(lh)[kh_nz], ku_nz]
                        k_perm = np.argsort(-k_sc, kind="stable")
                        ord_kh, ord_ku = kh_nz[k_perm], ku_nz[k_perm]
                        n_k = len(ord_kh)
                        step_k = _bisect_step_tol(n_k)
                        lo, hi = 0, n_k
                        best_k = None
                        best_mid_k = n_k
                        tested_fail_gk: set[int] = set()

                        def _try_bgdn_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_any_k, kl_try, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_k_layer(ql_c, kl_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_bgdn_k_pool(mid_k: int):
                            kl_try = pinned_k.copy()
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            return _try_bgdn_k_mask(kl_try)

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_gk.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_gk.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN K units
                        cur_kl_g = pinned_k.copy()
                        if best_mid_k > 0:
                            cur_kl_g[ord_kh[:best_mid_k], ord_ku[:best_mid_k]] = True
                        n_skip_gk = min(8, best_mid_k)
                        max_miss_gk = 2 if n_k >= 16 else n_skip_gk
                        consec_miss_gk = 0
                        skip_gk_changed = False
                        for idx_s in range(best_mid_k - 1, best_mid_k - 1 - n_skip_gk, -1):
                            if consec_miss_gk >= max_miss_gk:
                                break
                            if idx_s == best_mid_k - 1 and (best_mid_k - 1) in tested_fail_gk and not skip_gk_changed:
                                consec_miss_gk += 1
                                continue
                            trial_kl = cur_kl_g.copy()
                            trial_kl[ord_kh[idx_s], ord_ku[idx_s]] = False
                            acc_s = _try_bgdn_k_mask(trial_kl)
                            if acc_s is not None:
                                cur_kl_g = trial_kl
                                best_k = acc_s
                                skip_gk_changed = True
                                consec_miss_gk = 0
                            else:
                                consec_miss_gk += 1
                        if best_k is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_k
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Precompute query-independent WY chunk cache ONCE for ALL Hl heads in layer l!
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
                    kl_final = ly.k[lh].any(axis=-1) & kc_any_all
                    k_u_final = l2norm(
                        k_act_all if kl_final.all() else k_act_all * _to_like(kl_final.astype(np.float32), r_a).view(1, 1, Hl, D),
                        EPS,
                    ).transpose(1, 2)  # [B, Hl, T, D]
                    wy_cache_all = gdn_wy_precompute(k_u_final, v_h4_all, decay_all, beta_all, last_only=is_last_only)

                    def _eval_bgdn_qb_layer(
                        ql_all: np.ndarray, B_all: np.ndarray
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u = l2norm(q_a, EPS)
                        q_r = torch.matmul(q_u.transpose(1, 2), _to_like(B_all, q_u)) * inv_sqrt_d
                        out_raw_all = gdn_wy_query(q_r, wy_cache_all, last_only=is_last_only)
                        o_all = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                        aw = (sig_g_all * o_all).reshape(B_n, Tq_n, HlD) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, out_raw_all, aw, lg_l, ev._last_metrics

                    # 2b. Pooled Q units across all live bGDN heads (pin top-1 live Q per head -> lo=1 invariant)
                    k_any_q = ly.k[lh].any(axis=-1)
                    q_any_q = ly.q[lh].any(axis=-1)
                    pinned_q = np.zeros((Hl, D), dtype=bool)
                    for hi, h in enumerate(lh):
                        au = np.flatnonzero(q_any_q[hi])
                        if len(au) > 0:
                            u_pin = int(au[int(np.argmax(scores["q"][l, h, au]))])
                            pinned_q[hi, u_pin] = True
                    drop_pool_q = q_any_q & (~pinned_q)
                    qh_nz, qu_nz = np.nonzero(drop_pool_q)
                    if len(qh_nz) > 0:
                        q_sc = scores["q"][l, np.asarray(lh)[qh_nz], qu_nz]
                        q_perm = np.argsort(-q_sc, kind="stable")
                        ord_qh, ord_qu = qh_nz[q_perm], qu_nz[q_perm]
                        n_q = len(ord_qh)
                        step_q = _bisect_step_tol(n_q)
                        lo, hi = 0, n_q
                        best_q = None
                        best_mid_q = n_q
                        tested_fail_gq: set[int] = set()

                        def _try_bgdn_q_mask(ql_try: np.ndarray):
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(ql_try, k_any_q, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_bgdn_q_pool(mid_q: int):
                            ql_try = pinned_q.copy()
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            return _try_bgdn_q_mask(ql_try)

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_gq.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_gq.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN Q units
                        cur_ql_g = pinned_q.copy()
                        if best_mid_q > 0:
                            cur_ql_g[ord_qh[:best_mid_q], ord_qu[:best_mid_q]] = True
                        n_skip_gq = min(8, best_mid_q)
                        max_miss_gq = 2 if n_q >= 16 else n_skip_gq
                        consec_miss_gq = 0
                        skip_gq_changed = False
                        for idx_s in range(best_mid_q - 1, best_mid_q - 1 - n_skip_gq, -1):
                            if consec_miss_gq >= max_miss_gq:
                                break
                            if idx_s == best_mid_q - 1 and (best_mid_q - 1) in tested_fail_gq and not skip_gq_changed:
                                consec_miss_gq += 1
                                continue
                            trial_ql = cur_ql_g.copy()
                            trial_ql[ord_qh[idx_s], ord_qu[idx_s]] = False
                            acc_s = _try_bgdn_q_mask(trial_ql)
                            if acc_s is not None:
                                cur_ql_g = trial_ql
                                best_q = acc_s
                                skip_gq_changed = True
                                consec_miss_gq = 0
                            else:
                                consec_miss_gq += 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bGDN heads (sole-wire ballast weighted + skip-over!)
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    row_cnt_g = wire_m.sum(axis=-1)
                    pin_w_m = np.zeros_like(wire_m)
                    for hi, h in enumerate(lh):
                        wi_h, wj_h = np.nonzero(wire_m[hi])
                        if len(wi_h) > 0:
                            sc_h = scores["B"][l, h, wi_h, wj_h].copy()
                            sq_h = row_cnt_g[hi, wi_h] == 1
                            if sq_h.any():
                                sc_h[sq_h] = np.maximum(sc_h[sq_h], scores["q"][l, h, wi_h[sq_h]])
                            best_idx = int(np.argmax(sc_h))
                            pin_w_m[hi, wi_h[best_idx], wj_h[best_idx]] = True
                    drop_wire_m = wire_m & (~pin_w_m)
                    wh_nz, wi_nz, wj_nz = np.nonzero(drop_wire_m)
                    n_b = len(wh_nz)
                    if n_b > 0:
                        h_w = np.asarray(lh)[wh_nz]
                        b_sc = scores["B"][l, h_w, wi_nz, wj_nz].copy()
                        sole_q = row_cnt_g[wh_nz, wi_nz] == 1
                        if sole_q.any():
                            b_sc[sole_q] = np.maximum(b_sc[sole_q], scores["q"][l, h_w[sole_q], wi_nz[sole_q]])
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None
                        best_mid_b = n_b
                        tested_fail_gb: set[int] = set()

                        def _try_bgdn_b_pool(drop_h: np.ndarray, drop_i: np.ndarray, drop_j: np.ndarray):
                            B_try = ly.B[lh].copy()
                            B_try[drop_h, drop_i, drop_j] = 0.0
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_live_b, k_live_b, B_try)
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_b >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_bgdn_b_pool(ord_bh[mid : mid + 1], ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_gb.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_bgdn_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_gb.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN B_h wires
                        cur_drop_gb = np.zeros_like(wire_m)
                        if best_mid_b < n_b:
                            cur_drop_gb[ord_bh[best_mid_b:], ord_bi[best_mid_b:], ord_bj[best_mid_b:]] = True
                        n_skip_gb = min(8, best_mid_b)
                        max_miss_gb = 2 if n_b >= 16 else n_skip_gb
                        consec_miss_gb = 0
                        skip_gb_changed = False
                        for idx_s in range(best_mid_b - 1, best_mid_b - 1 - n_skip_gb, -1):
                            if consec_miss_gb >= max_miss_gb:
                                break
                            if idx_s == best_mid_b - 1 and (best_mid_b - 1) in tested_fail_gb and not skip_gb_changed:
                                consec_miss_gb += 1
                                continue
                            trial_drop = cur_drop_gb.copy()
                            trial_drop[ord_bh[idx_s], ord_bi[idx_s], ord_bj[idx_s]] = True
                            dh_s, di_s, dj_s = np.nonzero(trial_drop)
                            acc_s = _try_bgdn_b_pool(dh_s, di_s, dj_s)
                            if acc_s is not None:
                                cur_drop_gb = trial_drop
                                best_b = acc_s
                                skip_gb_changed = True
                                consec_miss_gb = 0
                            else:
                                consec_miss_gb += 1
                        if best_b is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_b
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Ensure we have final out_raw for all live heads for zero-recurrence OV bisection below
                    if any(head_out_raw_bgdn[h] is None for h in lh):
                        ly = out.layers[l]
                        ql_f = ly.q[lh].any(axis=-1) & ly.q_conv[lh].any(axis=-1)
                        q_u_f = l2norm(
                            q_act_all if ql_f.all() else q_act_all * _to_like(ql_f.astype(np.float32), r_a).view(1, 1, Hl, D),
                            EPS,
                        )
                        q_r_f = torch.matmul(q_u_f.transpose(1, 2), _to_like(ly.B[lh], q_u_f)) * inv_sqrt_d
                        or_all_f = gdn_wy_query(q_r_f, wy_cache_all, last_only=is_last_only)
                        for hi, h in enumerate(lh):
                            head_out_raw_bgdn[h] = or_all_f[:, :, hi]

                # 3. OV units across layer l (GPU-cached, zero attention / zero recurrence!)
                ly = out.layers[l]
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                if ov_live_m.any():
                    oh_nz, ou_nz = np.nonzero(ov_live_m)
                    ov_sc = scores["ov"][l, oh_nz, ou_nz]
                    ov_perm = np.argsort(-ov_sc, kind="stable")
                    order_ov_h = oh_nz[ov_perm]
                    order_ov_u = ou_nz[ov_perm]
                    order_ov = list(zip(order_ov_h.tolist(), order_ov_u.tolist()))
                    n_ov = len(order_ov)
                    step_ov = _bisect_step_tol(n_ov)
                    lo, hi = 0, n_ov
                    best_ov_res: tuple[int, bool, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]] | None = None

                    if ly.mixer == "btga":
                        act_parts = [
                            head_acts_btga[h] if head_acts_btga[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                            for h in range(H)
                        ]
                        act_ov_l = torch.cat(act_parts, dim=-1)  # [B, Tq, H*D]
                        Wo_l = _to_like(ly.ov[:, :, 2].reshape(H * D, d), r_a)
                        order_cols = (order_ov_h * D + order_ov_u).tolist()
                        act_ov_ord = act_ov_l[..., order_cols]
                        Wo_ord = Wo_l[order_cols]

                        def _try_btga_ov(mid_k: int) -> tuple[bool, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                            aw_o = r_a.new_zeros(B_n, Tq_n, d) if mid_k == 0 else (act_ov_ord[..., :mid_k] @ Wo_ord[:mid_k])
                            ok_o, lg_o = _eval_attn_write(aw_o)
                            return ok_o, lg_o, aw_o, ev._last_metrics

                        tested_fail_ov: set[int] = set()
                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, lg_o, aw_o, met_o = _try_btga_ov(mid)
                            if ok_o:
                                best_ov_res = (mid, False, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_ov.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_ov:
                            mid = (lo + hi) // 2
                            if mid == n_ov:
                                hi = mid - 1
                                continue
                            ok_o, lg_o, aw_o, met_o = _try_btga_ov(mid)
                            if ok_o:
                                best_ov_res = (mid, False, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_ov.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving OV units using cached act_ov_ord @ Wo_ord
                        kept_ov_n = best_ov_res[0] if best_ov_res is not None else n_ov
                        keep_ov_idx = list(range(kept_ov_n))
                        cur_aw_ov = best_ov_res[3] if best_ov_res is not None else attn_write_cur
                        best_ov_lg = best_ov_res[2] if best_ov_res is not None else None
                        best_ov_met = best_ov_res[4] if best_ov_res is not None else None
                        skip_ov_changed = False
                        n_skip_ov = min(8, kept_ov_n)
                        max_miss_ov = 2 if n_ov >= 16 else n_skip_ov
                        consec_miss_ov = 0
                        for idx_s in range(kept_ov_n - 1, kept_ov_n - 1 - n_skip_ov, -1):
                            if consec_miss_ov >= max_miss_ov:
                                break
                            if idx_s == kept_ov_n - 1 and (kept_ov_n - 1) in tested_fail_ov and not skip_ov_changed:
                                consec_miss_ov += 1
                                continue
                            if len(keep_ov_idx) == 1:
                                aw_try = r_a.new_zeros(B_n, Tq_n, d)
                            else:
                                aw_try = cur_aw_ov - act_ov_ord[..., idx_s : idx_s + 1] @ Wo_ord[idx_s : idx_s + 1]
                            ok_s, lg_s = _eval_attn_write(aw_try)
                            if ok_s:
                                keep_ov_idx.remove(idx_s)
                                cur_aw_ov = aw_try
                                best_ov_lg = lg_s
                                best_ov_met = ev._last_metrics
                                skip_ov_changed = True
                                consec_miss_ov = 0
                            else:
                                consec_miss_ov += 1
                        if best_ov_res is not None or skip_ov_changed:
                            assert best_ov_lg is not None and best_ov_met is not None
                            keep_set = {order_ov[i] for i in keep_ov_idx}
                            out = _prune_bgdn_ov_layer(out, Run(), l, keep_set, compensate=False)
                            _sync_fast_accept(out, best_ov_lg, best_ov_met, l, site_a, "attn")
                            attn_write_cur = cur_aw_ov
                            attn_changed = True
                            kqb_changed = False
                    else:  # bgdn: mask out_raw on GPU + exact RMSNorm_D compensation!
                        out_raw_l = torch.stack(
                            [
                                head_out_raw_bgdn[h] if head_out_raw_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                                for h in range(H)
                            ],
                            dim=2,
                        )  # [B, Tq, H, D]
                        sig_g_l = torch.stack(
                            [
                                head_sig_g_bgdn[h] if head_sig_g_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                                for h in range(H)
                            ],
                            dim=2,
                        )  # [B, Tq, H, D]
                        o_norm_l = F.rms_norm(out_raw_l, (D,), None, EPS)
                        o_sq_mean_ch_np = _np64(o_norm_l.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [H, D] on CPU
                        o_sq_tot_h_np = (o_sq_mean_ch_np * ov_live_m).sum(axis=-1)              # [H] on CPU
                        Wo_hd = _to_like(ly.ov[:, :, 2], r_a)                                   # [H, D, d]
                        ov_w_live = ly.ov[:, :, 2].any(axis=-1)                                 # [H, D]

                        def _try_bgdn_ov_mask(keep_m: np.ndarray):
                            head_surv = (keep_m & ov_w_live).any(axis=-1)  # [H]
                            eff_keep = keep_m & head_surv[:, None]
                            if not eff_keep.any():
                                aw_zero = r_a.new_zeros(B_n, Tq_n, d)
                                ok_o, lg_o = _eval_attn_write(aw_zero)
                                return ok_o, False, lg_o, aw_zero, ev._last_metrics
                            km_t = _to_like(eff_keep.astype(np.float32), out_raw_l)
                            o_m = F.rms_norm(out_raw_l * km_t, (D,), None, EPS).to(r_a.dtype)
                            act_base = sig_g_l * o_m * km_t  # [B, Tq, H, D]
                            dropped_h = (ov_live_m & (~eff_keep)).any(axis=-1) & head_surv
                            if dropped_h.any():
                                kept_e_h_np = (o_sq_mean_ch_np * (ov_live_m & eff_keep)).sum(axis=-1)
                                ratio_h_np = np.sqrt((kept_e_h_np + EPS) / (o_sq_tot_h_np + EPS))
                                scale_h_np = np.where(dropped_h, ratio_h_np, 1.0).astype(np.float32)
                                scale_h = _to_like(scale_h_np, r_a)
                                aw_comp = (act_base * scale_h.view(1, 1, H, 1)).reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                                ok_c, lg_c = _eval_attn_write(aw_comp)
                                if ok_c:
                                    return True, True, lg_c, aw_comp, ev._last_metrics
                                if float(np.abs(ratio_h_np[dropped_h] - 1.0).max()) < 1e-3:
                                    return False, False, None, None, None
                            aw_raw = act_base.reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                            ok_r, lg_r = _eval_attn_write(aw_raw)
                            return ok_r, False, lg_r, aw_raw, ev._last_metrics

                        def _try_bgdn_ov(mid_k: int):
                            keep_m = np.zeros((H, D), dtype=bool)
                            if mid_k > 0:
                                keep_m[order_ov_h[:mid_k], order_ov_u[:mid_k]] = True
                            return _try_bgdn_ov_mask(keep_m)

                        tested_fail_gov: set[int] = set()
                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov(mid)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                best_ov_res = (mid, comp_o, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_gov.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_ov:
                            mid = (lo + hi) // 2
                            if mid == n_ov:
                                hi = mid - 1
                                continue
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov(mid)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                best_ov_res = (mid, comp_o, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_gov.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN OV units
                        kept_gov_n = best_ov_res[0] if best_ov_res is not None else n_ov
                        cur_keep_m = np.zeros((H, D), dtype=bool)
                        if kept_gov_n > 0:
                            cur_keep_m[order_ov_h[:kept_gov_n], order_ov_u[:kept_gov_n]] = True
                        best_gov_comp = best_ov_res[1] if best_ov_res is not None else False
                        best_gov_lg = best_ov_res[2] if best_ov_res is not None else None
                        best_gov_aw = best_ov_res[3] if best_ov_res is not None else None
                        best_gov_met = best_ov_res[4] if best_ov_res is not None else None
                        skip_gov_changed = False
                        n_skip_gov = min(8, kept_gov_n)
                        max_miss_gov = 2 if n_ov >= 16 else n_skip_gov
                        consec_miss_gov = 0
                        for idx_s in range(kept_gov_n - 1, kept_gov_n - 1 - n_skip_gov, -1):
                            if consec_miss_gov >= max_miss_gov:
                                break
                            if idx_s == kept_gov_n - 1 and (kept_gov_n - 1) in tested_fail_gov and not skip_gov_changed:
                                consec_miss_gov += 1
                                continue
                            trial_m = cur_keep_m.copy()
                            trial_m[order_ov_h[idx_s], order_ov_u[idx_s]] = False
                            ok_s, comp_s, lg_s, aw_s, met_s = _try_bgdn_ov_mask(trial_m)
                            if ok_s and lg_s is not None and aw_s is not None and met_s is not None:
                                cur_keep_m = trial_m
                                best_gov_comp = comp_s
                                best_gov_lg = lg_s
                                best_gov_aw = aw_s
                                best_gov_met = met_s
                                skip_gov_changed = True
                                consec_miss_gov = 0
                            else:
                                consec_miss_gov += 1
                        if best_ov_res is not None or skip_gov_changed:
                            assert best_gov_lg is not None and best_gov_aw is not None and best_gov_met is not None
                            kh_f, ku_f = np.nonzero(cur_keep_m)
                            keep_set = set(zip(kh_f.tolist(), ku_f.tolist()))
                            run_fake = Run(layers=[{"o": o_norm_l} if idx_l == l else {} for idx_l in range(L)])
                            out = _prune_bgdn_ov_layer(out, run_fake, l, keep_set, compensate=best_gov_comp)
                            _sync_fast_accept(out, best_gov_lg, best_gov_met, l, site_a, "attn")
                            attn_write_cur = best_gov_aw
                            attn_changed = True
                            kqb_changed = False

                if kqb_changed:
                    attn_changed = True
                    _mark_dirty(l, "attn")

                if attn_changed:
                    dirty_resid = True

            # Step state forward past L{l} attn locally (ZERO full-suffix ensure_run!)
            aw_step = attn_write_cur if inj_a_l is None else (attn_write_cur + inj_a_l)
            if use_br:
                cp_after_attn = aw_step if opens else (br_partial_cur[:, at_l] + aw_step)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at_l] + aw_step
        elif _mixer_alive(out.layers[l]):
            assert run_cur is not None
            nr_a = _norm_resid(run_cur, site_a) if out.layers[l].mixer == "btga" else None
            # Fallback path for custom non-_BoundOk callables
            for h in range(H):
                ly = out.layers[l]
                if not _head_alive(ly, h):
                    continue

                # 2a. K units
                alive_k = np.flatnonzero(ly.k[h].any(axis=-1)).tolist()
                if alive_k:
                    order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                    step_k = _bisect_step_tol(len(order_k))
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_k), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if (probe_last or len(order_k) >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_k:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2b. Q units
                ly = out.layers[l]
                alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                if alive_q:
                    order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                    step_q = _bisect_step_tol(len(order_q))
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_q), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if (probe_last or len(order_q) >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_q:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2c. Individual B_h[i, j] wires (sole-wire ballast weighted + skip-over!)
                ly = out.layers[l]
                q_live_b = ly.q[h].any(axis=-1)
                k_live_b = ly.k[h].any(axis=-1)
                wire_m_h = (ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :]
                wi_nz, wj_nz = np.nonzero(wire_m_h)
                if len(wi_nz) > 1:
                    b_sc = scores["B"][l, h, wi_nz, wj_nz].copy()
                    row_cnt_h = wire_m_h.sum(axis=-1)
                    col_cnt_h = wire_m_h.sum(axis=-2)
                    sole_q_h = row_cnt_h[wi_nz] == 1
                    if sole_q_h.any():
                        b_sc[sole_q_h] = np.maximum(b_sc[sole_q_h], scores["q"][l, h, wi_nz[sole_q_h]])
                    if ly.mixer == "btga":
                        sole_k_h = col_cnt_h[wj_nz] == 1
                        if sole_k_h.any():
                            b_sc[sole_k_h] = np.maximum(b_sc[sole_k_h], scores["k"][l, h, wj_nz[sole_k_h]])
                    b_perm = np.argsort(-b_sc, kind="stable")
                    ord_bi, ord_bj = wi_nz[b_perm], wj_nz[b_perm]
                    n_b = len(ord_bi)
                    step_b = _bisect_step_tol(n_b)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), n_b, out
                    best_mid_b_fb = n_b
                    tested_fail_b_fb: set[int] = set()
                    n_q_before = int(q_live_b.sum())
                    n_k_before = int(k_live_b.sum())
                    qs_sq_b = ks_sq_b = None
                    if ly.mixer == "btga" and nr_a is not None:
                        qs_sq_b = F.silu(nr_a[:, at_l] @ _to_like(ly.q[h], nr_a).T).pow(2)
                        ks_sq_b = F.silu(nr_a @ _to_like(ly.k[h], nr_a).T).pow(2)

                    def _try_b_drop(drop_i: np.ndarray, drop_j: np.ndarray) -> Listing | None:
                        c_raw = out.copy(layers={l}, copy_io=False)
                        c_ly = c_raw.layers[l]
                        c_ly.B[h, drop_i, drop_j] = 0.0
                        _cleanup_dead_kq(c_ly, h)
                        if ly.mixer == "btga" and qs_sq_b is not None and ks_sq_b is not None:
                            keep_q = np.flatnonzero(c_ly.q[h].any(axis=-1)).tolist()
                            keep_k = np.flatnonzero(c_ly.k[h].any(axis=-1)).tolist()
                            if keep_q and keep_k and (len(keep_q) < n_q_before or len(keep_k) < n_k_before):
                                cq = float(torch.sqrt((qs_sq_b[..., keep_q].sum(-1).mean() / D + EPS) / (qs_sq_b.mean() + EPS)).item())
                                ck = float(torch.sqrt((ks_sq_b[..., keep_k].sum(-1).mean() / D + EPS) / (ks_sq_b.mean() + EPS)).item())
                                comp = cq * ck
                                if abs(comp - 1.0) > 1e-4:
                                    c_comp = c_raw.copy(layers={l}, copy_io=False)
                                    c_comp.layers[l].gamma[h, keep_q] = (
                                        c_comp.layers[l].gamma[h, keep_q].astype(np.float64) * comp
                                    ).astype(np.float32)
                                    if _ok(ok_fn, c_comp, start_site=site_a, edit_layer=l):
                                        return c_comp
                        if _ok(ok_fn, c_raw, start_site=site_a, edit_layer=l):
                            return c_raw
                        return None

                    if (probe_last or n_b >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = _try_b_drop(ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                        if accepted is not None:
                            best_cand = accepted
                            best_mid_b_fb = mid
                            hi = mid - 1
                        else:
                            tested_fail_b_fb.add(mid)
                            lo = hi + 1
                    while (hi - lo + 1) >= step_b:
                        mid = (lo + hi) // 2
                        accepted = _try_b_drop(ord_bi[mid:], ord_bj[mid:])
                        if accepted is not None:
                            best_cand = accepted
                            best_mid_b_fb = mid
                            hi = mid - 1
                        else:
                            tested_fail_b_fb.add(mid)
                            lo = mid + 1
                    # Bounded O(8) skip-over on lowest surviving B_h wires
                    cur_drop_b_fb = np.zeros_like(wire_m_h)
                    if best_mid_b_fb < n_b:
                        cur_drop_b_fb[ord_bi[best_mid_b_fb:], ord_bj[best_mid_b_fb:]] = True
                    min_keep_b = 0 if ly.mixer == "btga" else 1
                    n_skip_b_fb = min(8, max(0, best_mid_b_fb - min_keep_b))
                    max_miss_b_fb = 2 if n_b >= 16 else n_skip_b_fb
                    consec_miss_b_fb = 0
                    skip_b_fb_changed = False
                    for idx_s in range(best_mid_b_fb - 1, best_mid_b_fb - 1 - n_skip_b_fb, -1):
                        if consec_miss_b_fb >= max_miss_b_fb:
                            break
                        if idx_s == best_mid_b_fb - 1 and (best_mid_b_fb - 1) in tested_fail_b_fb and not skip_b_fb_changed:
                            consec_miss_b_fb += 1
                            continue
                        trial_drop = cur_drop_b_fb.copy()
                        trial_drop[ord_bi[idx_s], ord_bj[idx_s]] = True
                        di_s, dj_s = np.nonzero(trial_drop)
                        accepted = _try_b_drop(di_s, dj_s)
                        if accepted is not None:
                            cur_drop_b_fb = trial_drop
                            best_cand = accepted
                            skip_b_fb_changed = True
                            consec_miss_b_fb = 0
                        else:
                            consec_miss_b_fb += 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

            # 3. OV units across layer l (fallback)
            ly = out.layers[l]
            if ly.ov.any() or (ly.mixer == "bgdn" and ly.v_conv.any()):
                run_ov = _get_run(ok_fn, out, x) if (ly.mixer == "bgdn" and kqb_changed) else run_cur
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                oh_nz, ou_nz = np.nonzero(ov_live_m)
                ov_perm = np.argsort(-scores["ov"][l, oh_nz, ou_nz], kind="stable")
                order_ov = list(zip(oh_nz[ov_perm].tolist(), ou_nz[ov_perm].tolist()))
                step_ov = _bisect_step_tol(len(order_ov))
                lo, hi, best_cand = 0, len(order_ov), out
                best_mid_ov = len(order_ov)
                tested_fail_ov_fb: set[int] = set()
                ov_comps = (True, False) if ly.mixer == "bgdn" else (False,)
                if (probe_last or len(order_ov) >= 16) and hi - lo >= 2:
                    mid = hi - 1
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        best_mid_ov = mid
                        hi = mid - 1
                    else:
                        tested_fail_ov_fb.add(mid)
                        lo = hi + 1
                while (hi - lo + 1) >= step_ov:
                    mid = (lo + hi) // 2
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        best_mid_ov = mid
                        hi = mid - 1
                    else:
                        tested_fail_ov_fb.add(mid)
                        lo = mid + 1
                # Bounded O(8) skip-over on lowest surviving OV units
                keep_set_fb = set(order_ov[:best_mid_ov])
                skip_fb_changed = False
                n_skip_fb = min(8, best_mid_ov)
                max_miss_ov_fb = 2 if len(order_ov) >= 16 else n_skip_fb
                consec_miss_ov_fb = 0
                for idx_s in range(best_mid_ov - 1, best_mid_ov - 1 - n_skip_fb, -1):
                    if consec_miss_ov_fb >= max_miss_ov_fb:
                        break
                    if idx_s == best_mid_ov - 1 and (best_mid_ov - 1) in tested_fail_ov_fb and not skip_fb_changed:
                        consec_miss_ov_fb += 1
                        continue
                    trial_set = keep_set_fb - {order_ov[idx_s]}
                    dropped_s = False
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, trial_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            best_cand = cand
                            keep_set_fb = trial_set
                            skip_fb_changed = True
                            dropped_s = True
                            break
                    if dropped_s:
                        consec_miss_ov_fb = 0
                    else:
                        consec_miss_ov_fb += 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    attn_changed = True

            # Fallback refresh only when not backed by _FastEval
            if attn_changed and ((M > 0 and out.layers[l].mlp.any()) or l + 1 < L):
                run_cur = _get_run(ok_fn, out, x)

        # 2. MLP units in layer l (bottom-up: sees post-attn-pruned residual stream!)
        ly = out.layers[l]
        mlp_changed = False
        if M > 0:
            site_m = f"L{l} mlp"
            next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
            if ev is not None:
                inj_m_l = ev._inject_at(l, "mlp", Tq_n)
                if not ly.mlp.any():
                    if use_br:
                        assert br_partial_cur is not None
                        cp_dead = br_partial_cur if inj_m_l is None else (br_partial_cur + inj_m_l)
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_dead]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_dead
                    elif inj_m_l is not None:
                        assert r_cur is not None
                        r_cur = r_cur + inj_m_l
                else:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    if use_br:
                        if not dirty_resid and run_cur is not None:
                            r_m = run_cur.resid[site_m]
                            if r_m.device != ev.device or r_m.dtype != ev.dtype:
                                r_m = r_m.to(device=ev.device, dtype=ev.dtype)
                        else:
                            r_m = _route_br_sublayer(
                                br_banks_cur,
                                br_partial_cur,
                                pl_l.mlp_router_q_acc if pl_l.mlp_router_q_acc is not None else pl_l.mlp_router_q,
                                pl_l.mlp_router_b,
                                at_l,
                            )
                    else:
                        assert r_cur is not None
                        r_m = r_cur

                    alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                    order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
                    n_m = len(order)
                    step_m = _bisect_step_tol(n_m)
                    Wd_ord = _to_like(ly.mlp[order, 2], r_m)
                    if not dirty_resid and run_cur is not None and "mlp" in run_cur.layers[l]:
                        act_ord = run_cur.layers[l]["mlp"][..., order]
                        mlp_write_orig = run_cur.layers[l]["mlp write"]
                    else:
                        nr_m = F.rms_norm(r_m, (d,), None, EPS)
                        W_gu_ord = _to_like(np.concatenate([ly.mlp[order, 0], ly.mlp[order, 1]], axis=0), r_m)
                        g_m, u_m = (nr_m @ W_gu_ord.T).split(n_m, dim=-1)
                        act_ord = F.silu(g_m) * u_m
                        mlp_write_orig = act_ord @ Wd_ord

                    def _eval_mlp_write(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                        mw_eff = cand_mw if inj_m_l is None else (cand_mw + inj_m_l)
                        if use_br:
                            assert br_partial_cur is not None
                            cand_cp = br_partial_cur + mw_eff
                            if closes_l:
                                return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                            return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                        return ev.check_from_resid(r_m + mw_eff, next_site_m, frac=frac)

                    lo, hi = 0, n_m
                    best_mid: int | None = None
                    best_lg_m: torch.Tensor | None = None
                    best_mw_m: torch.Tensor | None = None
                    best_met_m: tuple[float, float | None, float | None] | None = None
                    tested_fail_m: set[int] = set()

                    def _try_mlp_mid(mid_k: int):
                        mw_c = r_m.new_zeros(r_m.shape) if mid_k == 0 else (act_ord[..., :mid_k] @ Wd_ord[:mid_k])
                        ok_m, lg_m = _eval_mlp_write(mw_c)
                        return ok_m, lg_m, mw_c, ev._last_metrics

                    if (probe_last or n_m >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        ok_m, lg_m, mw_m, met_m = _try_mlp_mid(mid)
                        if ok_m:
                            best_mid, best_lg_m, best_mw_m, best_met_m = mid, lg_m, mw_m, met_m
                            hi = mid - 1
                        else:
                            tested_fail_m.add(mid)
                            lo = hi + 1
                    while (hi - lo + 1) >= step_m:
                        mid = (lo + hi) // 2
                        if mid == n_m:
                            hi = mid - 1
                            continue
                        ok_m, lg_m, mw_m, met_m = _try_mlp_mid(mid)
                        if ok_m:
                            best_mid, best_lg_m, best_mw_m, best_met_m = mid, lg_m, mw_m, met_m
                            hi = mid - 1
                        else:
                            tested_fail_m.add(mid)
                            lo = mid + 1
                    # Bounded O(8) skip-over on lowest surviving MLP units using cached act_ord @ Wd_ord
                    kept_m_n = best_mid if best_mid is not None else n_m
                    keep_m_idx = list(range(kept_m_n))
                    cur_mw = best_mw_m if best_mw_m is not None else mlp_write_orig
                    skip_m_changed = False
                    n_skip_m = min(8, kept_m_n)
                    max_miss_m = 2 if n_m >= 16 else n_skip_m
                    consec_miss_m = 0
                    for idx_s in range(kept_m_n - 1, kept_m_n - 1 - n_skip_m, -1):
                        if consec_miss_m >= max_miss_m:
                            break
                        if idx_s == kept_m_n - 1 and (kept_m_n - 1) in tested_fail_m and not skip_m_changed:
                            consec_miss_m += 1
                            continue
                        if len(keep_m_idx) == 1:
                            mw_try = r_m.new_zeros(r_m.shape)
                        else:
                            mw_try = cur_mw - act_ord[..., idx_s : idx_s + 1] @ Wd_ord[idx_s : idx_s + 1]
                        ok_s, lg_s = _eval_mlp_write(mw_try)
                        if ok_s:
                            keep_m_idx.remove(idx_s)
                            cur_mw = mw_try
                            best_lg_m = lg_s
                            best_met_m = ev._last_metrics
                            skip_m_changed = True
                            consec_miss_m = 0
                        else:
                            consec_miss_m += 1
                    if (best_mid is not None or skip_m_changed) and best_lg_m is not None and best_met_m is not None:
                        keep_m_set = set(keep_m_idx)
                        drop_m_u = [order[i] for i in range(n_m) if i not in keep_m_set]
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].mlp[drop_m_u] = 0.0
                        out = c
                        _sync_fast_accept(out, best_lg_m, best_met_m, l, site_m, "mlp")
                        mlp_write_cur = cur_mw
                        mlp_changed = True
                        dirty_resid = True
                    else:
                        mlp_write_cur = mlp_write_orig

                    mw_step = mlp_write_cur if inj_m_l is None else (mlp_write_cur + inj_m_l)
                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mw_step
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mw_step
            elif ly.mlp.any():
                alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
                step_m = _bisect_step_tol(len(order))
                lo, hi, best_cand = 0, len(order), out
                best_mid_m_fb = len(order)
                tested_fail_m_fb: set[int] = set()
                if (probe_last or len(order) >= 16) and hi - lo >= 2:
                    mid = hi - 1
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        best_mid_m_fb = mid
                        hi = mid - 1
                    else:
                        tested_fail_m_fb.add(mid)
                        lo = hi + 1
                while (hi - lo + 1) >= step_m:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid:]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        best_mid_m_fb = mid
                        hi = mid - 1
                    else:
                        tested_fail_m_fb.add(mid)
                        lo = mid + 1
                # Bounded O(8) skip-over on lowest surviving MLP units
                skip_m_fb_changed = False
                n_skip_m_fb = min(8, best_mid_m_fb)
                max_miss_m_fb = 2 if len(order) >= 16 else n_skip_m_fb
                consec_miss_m_fb = 0
                for idx_s in range(best_mid_m_fb - 1, best_mid_m_fb - 1 - n_skip_m_fb, -1):
                    if consec_miss_m_fb >= max_miss_m_fb:
                        break
                    if idx_s == best_mid_m_fb - 1 and (best_mid_m_fb - 1) in tested_fail_m_fb and not skip_m_fb_changed:
                        consec_miss_m_fb += 1
                        continue
                    c = best_cand.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[idx_s]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        skip_m_fb_changed = True
                        consec_miss_m_fb = 0
                    else:
                        consec_miss_m_fb += 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                    mlp_changed = True

                # Fallback refresh only when not backed by _FastEval
                if mlp_changed and l + 1 < L:
                    run_cur = _get_run(ok_fn, out, x)

    if ev is not None:
        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, out, logits_only=True)
            ev._io_ref = ev._io_only_ref(out, ev.cur_prep)
        if earliest_edit_site is not None and ev.cur_run is not None:
            si = ev.order[earliest_edit_site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
        ev._br_bank_cache = None

    # Extended Stage 2b passes covering ALL remaining components:
    # 1. bGDN unqueried-K ballast, alpha/beta control pruning (RelP-ordered + bisected), and per-tap conv pruning.
    out = _prune_bgdn_controls_and_convs(out, x, ok_fn, scores=scores, layer_set=layer_set)
    # 2. Mild mean-write absorption (variance-ordered near-constant batch + whole-head + per-unit fallback).
    out = _drop_units_with_mean_absorb(out, x, scores, ok_fn, layer_set=layer_set)
    return out

