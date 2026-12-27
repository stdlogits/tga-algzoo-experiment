"""bGDN control/conv pruning and mean-absorption unit dropping."""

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

from .eval import _FastEval, _accept, _get_run, _np32, _np64, _ok, _to_like
from .gauge import (
    _cleanup_dead_kq,
    _constant_anchor_slot,
    _constant_anchor_slot_from_resid,
    _eye_row,
    _head_alive,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _zero_head,
    _zero_mixer,
    _zero_ov_unit,
)
from .eval import _BoundOk, _bisect_step_tol, _init_resid_0, _route_br_sublayer, _step_attn_sublayer
from .gauge import _zero_k_unit

def _folded_bgdn_dt_bias(a_log_val: float, dt_b_val: float) -> float:
    """Exact folded `dt_bias'` equivalent to `(A_log, dt_bias)` with `A_log' = 0.0`."""
    sp = dt_b_val if dt_b_val > 20.0 else math.log1p(math.exp(max(dt_b_val, -50.0)))
    g_abs = math.exp(a_log_val) * sp
    if g_abs <= 1e-10:
        return -25.0
    if g_abs > 20.0:
        return g_abs
    return math.log(math.expm1(g_abs))


def _fold_bgdn_const_alpha(ly: Layer, h: int) -> None:
    """Exact 0-KL fold of `(A_log, dt_bias)` into `(0.0, dt_bias')` when `a_read[h] == 0`."""
    if ly.a_read[h].any() or float(ly.A_log[h]) == 0.0:
        return
    ly.dt_bias[h] = np.float32(_folded_bgdn_dt_bias(float(ly.A_log[h]), float(ly.dt_bias[h])))
    ly.A_log[h] = np.float32(0.0)


def _prune_bgdn_controls_and_convs(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    scores: dict[str, np.ndarray] | None = None,
    layer_set: set[int] | None = None,
) -> Listing:
    """Prune bGDN-specific controls and conv taps across all live bGDN layers:
    - unqueried K ballast channels (live K whose B_h column is all-zero; batched + bisected),
    - `a_read` -> 0 / `alpha = 1` (`dt_bias = -25`) / `alpha ≈ 0` (`dt_bias = 10`) / default `alpha = 0.5`
      and `b_read` -> 0 (`beta = 1`) / near-reflection `beta ≈ 2` -> 1-term `one_slot`
      (RelP-ordered + bisected with probe-1, zero O(H) linear scan on all-live LMs!),
    - per-tap pruning of non-dominant taps across `q_conv`, `k_conv`, `v_conv` via probe-1 + bisection.

    When backed by `_FastEval`, caches `qkv_lin, raw_a, raw_b, sig_g, Wo, B, q_routed, k, v_act`
    once per layer on GPU and evaluates trials via `check_from_br` / `check_from_resid` (zero
    `prepare_layer`, zero `Layer.copy()` during bisection, zero `ensure_run` refreshes).
    """
    out = lst
    bgdn_targets = [
        l for l, ly in enumerate(out.layers)
        if (layer_set is None or l in layer_set) and ly.mixer == "bgdn" and _mixer_alive(ly)
    ]
    if not bgdn_targets:
        return out

    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    if ev is not None:
        L, M, d = out.n_layers, out.mlp_dim, out.d
        frac = ok_fn.frac
        use_br = out.routing_block_size > 0
        K_br = out.routing_block_size
        last_bgdn_l = max(bgdn_targets)

        prep_init = ev.ensure_prep(out, logits_only=True)
        run_cur: Run | None
        r_cur: torch.Tensor | None = None
        br_banks_cur: list[torch.Tensor] = []
        br_partial_cur: torch.Tensor | None = None
        dirty_resid = False
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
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
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True

        r0_emb = br_banks_cur[0] if use_br else r_cur
        assert r0_emb is not None
        one_slot = _constant_anchor_slot_from_resid(r0_emb, d)

        earliest_edit_site: str | None = None
        dirty_parts: dict[int, str] = {}

        def _sync_bgdn_accept(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str) -> None:
            nonlocal earliest_edit_site
            ev.cur_lst = new_out
            if ev._chunked_kl:
                ev.cur_hidden = res_t
                ev.cur_logits = None
            else:
                ev.cur_logits = res_t
                ev.cur_hidden = None
            ev.cur_metrics = met
            ev._metrics_stale = False
            prev_p = dirty_parts.get(l_idx)
            dirty_parts[l_idx] = "attn" if (prev_p is None or prev_p == "attn") else "both"
            if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
                earliest_edit_site = site
            if ev.cur_run is not None:
                si = ev.order[site]
                ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
                ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

        for l in range(last_bgdn_l + 1):
            ly = out.layers[l]
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
            is_last_only = out.readout == "last" and l == L - 1
            at_l = slice(-1, None) if is_last_only else slice(None)
            opens = use_br and (l % K_br == 0)
            closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))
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
            attn_write_cur: torch.Tensor | None = None

            if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
                if l < last_bgdn_l:
                    if not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
                        attn_write_cur = run_cur.layers[l]["attn write"]
                    elif not _mixer_alive(ly):
                        attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
                    else:
                        nr_a_s = F.rms_norm(r_a, (d,), None, EPS)
                        _, attn_write_cur = _step_attn_sublayer(ly, pl_l, r_a, nr_a_s, out, l)
            else:
                lh = list(pl_l.live_heads)
                Hl = len(lh)
                HlD = Hl * D
                h_to_hi = {h: hi for hi, h in enumerate(lh)}
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                all_lin = nr_a @ pl_l.W_all_sub.T
                qkv_lin, raw_a_cur, raw_b_cur = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                sig_g = torch.sigmoid(nr_a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, HlD)
                Wo_sub = pl_l.Wo_sub
                B_sub = pl_l.B_sub
                B_is_eye = pl_l.B_is_eye
                qkv_conv_cur = pl_l.qkv_conv_sub
                qkv_conv_np = np.concatenate(
                    [
                        ly.q_conv[lh].reshape(HlD, out.conv_size),
                        ly.k_conv[lh].reshape(HlD, out.conv_size),
                        ly.v_conv[lh].reshape(HlD, out.conv_size),
                    ],
                    axis=0,
                ).astype(np.float32, copy=True)
                A_log_cur = pl_l.A_log_sub.clone()
                dt_bias_cur = pl_l.dt_bias_sub.clone()
                gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype
                use_fla = (not is_last_only) and r_a.dtype != torch.float64 and should_use_fla_gdn(r_a.device, T_n, D)
                inv_sqrt_d = D**-0.5

                q_full_cur, k_cur, v_act_cur = fused_qkv_conv_silu_l2norm(
                    qkv_lin, qkv_conv_cur, n_heads=Hl, head_dim=D, eps=EPS
                )

                def _route_q(q_f: torch.Tensor) -> torch.Tensor:
                    q_sl = q_f[:, at_l]
                    if B_is_eye:
                        return q_sl
                    B_q = B_sub if B_sub.dtype == q_sl.dtype else B_sub.to(q_sl.dtype)
                    return torch.matmul(q_sl.transpose(1, 2), B_q).transpose(1, 2)

                q_routed_cur = _route_q(q_full_cur)
                if not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
                    attn_write_cur = run_cur.layers[l]["attn write"]

                def _gdn_attn_write(
                    q_r_t: torch.Tensor,
                    k_t: torch.Tensor,
                    v_t: torch.Tensor,
                    ra_t: torch.Tensor,
                    rb_t: torch.Tensor,
                    al_t: torch.Tensor,
                    dtb_t: torch.Tensor,
                ) -> torch.Tensor:
                    if use_fla:
                        out_raw, _ = fla_gdn_recurrence(
                            q=q_r_t,
                            k=k_t,
                            v=v_t,
                            scale=inv_sqrt_d,
                            b_logits=rb_t,
                            raw_decay=ra_t,
                            A_log=al_t,
                            dt_bias=dtb_t,
                            output_final_state=False,
                        )
                    else:
                        decay = gdn_decay(ra_t, al_t, dtb_t).transpose(1, 2)
                        beta = (2.0 * torch.sigmoid(rb_t.to(gate_dt))).transpose(1, 2)
                        out_raw, _ = gdn_recurrence(
                            (q_r_t * inv_sqrt_d).transpose(1, 2),
                            k_t.transpose(1, 2),
                            v_t.transpose(1, 2),
                            None,
                            beta,
                            decay_h=decay,
                            b_logits=rb_t,
                            raw_decay=ra_t,
                            A_log=al_t,
                            dt_bias=dtb_t,
                            last_only=is_last_only,
                        )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    if o.dtype != r_a.dtype:
                        o = o.to(r_a.dtype)
                    return (sig_g * o.reshape(B_n, Tq_n, HlD)) @ Wo_sub

                inj_a_b = ev._inject_at(l, "attn", Tq_n)

                def _eval_aw_bgdn(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                    aw_eff = cand_aw if inj_a_b is None else (cand_aw + inj_a_b)
                    if use_br:
                        cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                        if M == 0 and closes_l:
                            return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                        return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                    return ev.check_from_resid(r_a[:, at_l] + aw_eff, next_site_a, frac=frac)

                # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), batched + bisected
                unq_list: list[tuple[float, int, int]] = []
                for h in lh:
                    q_live = ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)
                    k_live = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
                    if not k_live.any():
                        continue
                    B_eff = ly.B[h][q_live] if q_live.any() else np.zeros((0, D), dtype=np.float32)
                    k_queried = B_eff.any(axis=0) if B_eff.size else np.zeros(D, dtype=bool)
                    for j in np.flatnonzero(k_live & ~k_queried).tolist():
                        mag = float(np.linalg.norm(ly.k_conv[h, j]))
                        unq_list.append((mag, h, j))
                if unq_list:
                    unq_list.sort(key=lambda it: it[0])

                    def _try_unq_prefix(prefix: list[tuple[float, int, int]]):
                        qc_try = qkv_conv_np.copy()
                        for _, h_u, j_u in prefix:
                            qc_try[HlD + h_to_hi[h_u] * D + j_u] = 0.0
                        qc_t = _to_like(qc_try, r_a)
                        qf_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
                            qkv_lin, qc_t, n_heads=Hl, head_dim=D, eps=EPS
                        )
                        qr_t = _route_q(qf_t)
                        aw_t = _gdn_attn_write(qr_t, k_t, v_t, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur)
                        ok_u, res_u = _eval_aw_bgdn(aw_t)
                        return (qc_try, qc_t, qr_t, k_t, v_t, aw_t, res_u, ev._last_metrics) if ok_u else None

                    best_unq_k = 0
                    best_unq_res = _try_unq_prefix(unq_list)
                    if best_unq_res is not None:
                        best_unq_k = len(unq_list)
                    elif len(unq_list) > 1:
                        r1 = _try_unq_prefix(unq_list[:1])
                        if r1 is not None:
                            best_unq_k = 1
                            best_unq_res = r1
                            lo_u, hi_u = 2, len(unq_list) - 1
                            while lo_u <= hi_u:
                                mid_u = (lo_u + hi_u) // 2
                                rm = _try_unq_prefix(unq_list[:mid_u])
                                if rm is not None:
                                    best_unq_k = mid_u
                                    best_unq_res = rm
                                    lo_u = mid_u + 1
                                else:
                                    hi_u = mid_u - 1
                    if best_unq_k > 0 and best_unq_res is not None:
                        qkv_conv_np, qkv_conv_cur, q_routed_cur, k_cur, v_act_cur, aw_u, res_u, met_u = best_unq_res
                        c = out.copy(layers={l}, copy_io=False)
                        touched_h: set[int] = set()
                        for _, h_u, j_u in unq_list[:best_unq_k]:
                            _zero_k_unit(c.layers[l], h_u, j_u)
                            _cleanup_dead_kq(c.layers[l], h_u, preserve_rmsnorm_ballast=True)
                            touched_h.add(h_u)
                        # Sync qkv_conv_np if preserve_rmsnorm_ballast=True zeroed a dead-score head
                        # (`has_score == False`), keeping Step 3 conv tap pruning bit-exact.
                        conv_synced = False
                        for h_u in touched_h:
                            hi_u = h_to_hi[h_u]
                            q_sl = c.layers[l].q_conv[h_u]
                            k_sl = c.layers[l].k_conv[h_u]
                            if not np.array_equal(qkv_conv_np[hi_u * D : (hi_u + 1) * D], q_sl):
                                qkv_conv_np[hi_u * D : (hi_u + 1) * D] = q_sl
                                conv_synced = True
                            if not np.array_equal(qkv_conv_np[HlD + hi_u * D : HlD + (hi_u + 1) * D], k_sl):
                                qkv_conv_np[HlD + hi_u * D : HlD + (hi_u + 1) * D] = k_sl
                                conv_synced = True
                        if conv_synced:
                            qkv_conv_cur = _to_like(qkv_conv_np, r_a)
                            qf_s, k_cur, v_act_cur = fused_qkv_conv_silu_l2norm(
                                qkv_lin, qkv_conv_cur, n_heads=Hl, head_dim=D, eps=EPS
                            )
                            q_routed_cur = _route_q(qf_s)
                        out = c
                        ly = out.layers[l]
                        attn_write_cur = aw_u
                        dirty_resid = True
                        _sync_bgdn_accept(out, res_u, met_u, l, site_a)

                # 2. bGDN alpha / beta control pruning (RelP-ordered + bisected, GPU-cached!)
                need_ctrl = any(
                    ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
                    or (-20.0 < float(ly.dt_bias[h]) < 9.5)
                    for h in lh
                )
                if need_ctrl:
                    alpha_l = gdn_decay(raw_a_cur, A_log_cur, dt_bias_cur).exp()
                    beta_l = 2.0 * torch.sigmoid(raw_b_cur.to(gate_dt))
                    a_means_sub = _np32(alpha_l.float().mean(dim=(0, 1)))
                    b_means_sub = _np32(beta_l.float().mean(dim=(0, 1)))
                    sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
                    sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

                    def _bisect_ctrl_gpu(items: list, patch_fn, apply_fn) -> None:
                        nonlocal out, ly, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, attn_write_cur, dirty_resid
                        if not items:
                            return

                        def _try_pref(pref: list):
                            ra_t, rb_t, al_t, dtb_t = patch_fn(pref)
                            aw_t = _gdn_attn_write(q_routed_cur, k_cur, v_act_cur, ra_t, rb_t, al_t, dtb_t)
                            ok_c, res_c = _eval_aw_bgdn(aw_t)
                            return (ra_t, rb_t, al_t, dtb_t, aw_t, res_c, ev._last_metrics) if ok_c else None

                        best_k = 0
                        best_r = _try_pref(items)
                        if best_r is not None:
                            best_k = len(items)
                        elif len(items) > 1:
                            r1 = _try_pref(items[:1])
                            if r1 is not None:
                                best_k = 1
                                best_r = r1
                                lo_h, hi_h = 2, len(items) - 1
                                while lo_h <= hi_h:
                                    mid_h = (lo_h + hi_h) // 2
                                    rm = _try_pref(items[:mid_h])
                                    if rm is not None:
                                        best_k = mid_h
                                        best_r = rm
                                        lo_h = mid_h + 1
                                    else:
                                        hi_h = mid_h - 1
                        if best_k > 0 and best_r is not None:
                            raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, aw_c, res_c, met_c = best_r
                            c = out.copy(layers={l}, copy_io=False)
                            for it in items[:best_k]:
                                apply_fn(c.layers[l], it)
                            out = c
                            ly = out.layers[l]
                            attn_write_cur = aw_c
                            dirty_resid = True
                            _sync_bgdn_accept(out, res_c, met_c, l, site_a)

                    # 2a. Snap near-1 / near-0 / near-0.5 alpha
                    a_edits: list[tuple[float, int, float]] = []
                    for hi, h in enumerate(lh):
                        am = float(a_means_sub[hi])
                        sa = float(sc_a[h]) if sc_a is not None else float(h)
                        if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                            a_edits.append((sa, h, -25.0))
                        elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                            a_edits.append((sa, h, 10.0))
                        elif 0.42 < am < 0.58 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0):
                            a_edits.append((sa, h, 0.0))
                    a_edits.sort(key=lambda it: it[0])

                    def _patch_a_snap(pref: list[tuple[float, int, float]]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for _, h_i, dtb in pref:
                            hi_i = h_to_hi[h_i]
                            ra_t[:, :, hi_i] = 0.0
                            al_t[hi_i] = 0.0
                            dtb_t[hi_i] = dtb
                        return ra_t, raw_b_cur, al_t, dtb_t

                    def _apply_a_snap_g(c_ly: Layer, it: tuple[float, int, float]) -> None:
                        _, h_i, dtb = it
                        c_ly.a_read[h_i] = 0.0
                        c_ly.A_log[h_i] = np.float32(0.0)
                        c_ly.dt_bias[h_i] = np.float32(dtb)

                    _bisect_ctrl_gpu(a_edits, _patch_a_snap, _apply_a_snap_g)

                    # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately)
                    rem_a = sorted(
                        [h for h in lh if ly.a_read[h].any()],
                        key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
                    )

                    def _patch_a_zero(pref: list[int]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for h_i in pref:
                            hi_i = h_to_hi[h_i]
                            ra_t[:, :, hi_i] = 0.0
                            if float(ly.A_log[h_i]) != 0.0:
                                dtb_t[hi_i] = _folded_bgdn_dt_bias(float(ly.A_log[h_i]), float(ly.dt_bias[h_i]))
                                al_t[hi_i] = 0.0
                        return ra_t, raw_b_cur, al_t, dtb_t

                    def _apply_a_zero_g(c_ly: Layer, h_i: int) -> None:
                        c_ly.a_read[h_i] = 0.0
                        _fold_bgdn_const_alpha(c_ly, h_i)

                    _bisect_ctrl_gpu(rem_a, _patch_a_zero, _apply_a_zero_g)

                    # 2c. `b_read -> 0` (`beta = 1`) + near-reflection `beta > 1.85` -> 1-term `one_slot`
                    b1_hs = sorted(
                        [h for hi, h in enumerate(lh) if ly.b_read[h].any() and float(b_means_sub[hi]) <= 1.85],
                        key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
                    )

                    def _patch_b1(pref: list[int]):
                        rb_t = raw_b_cur.clone()
                        for h_i in pref:
                            rb_t[:, :, h_to_hi[h_i]] = 0.0
                        return raw_a_cur, rb_t, A_log_cur, dt_bias_cur

                    _bisect_ctrl_gpu(
                        b1_hs, _patch_b1, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0)
                    )

                    b2_hs = [
                        h for hi, h in enumerate(lh)
                        if float(b_means_sub[hi]) > 1.85 and int(np.count_nonzero(ly.b_read[h])) > 1
                    ]
                    if b2_hs and one_slot is not None:
                        nr_one_t = nr_a[..., one_slot]
                        nr_one = float(nr_one_t.mean().item())
                        if abs(nr_one) >= 0.05:
                            rb_mu = _np32(raw_b_cur[:, :, [h_to_hi[h] for h in b2_hs]].float().mean(dim=(0, 1)))
                            b2_items = [(h, float(rb_mu[idx_b]) / nr_one) for idx_b, h in enumerate(b2_hs)]

                            def _patch_b2(pref: list[tuple[int, float]]):
                                rb_t = raw_b_cur.clone()
                                for h_i, val in pref:
                                    rb_t[:, :, h_to_hi[h_i]] = nr_one_t * val
                                return raw_a_cur, rb_t, A_log_cur, dt_bias_cur

                            def _apply_b2_g(c_ly: Layer, it: tuple[int, float]) -> None:
                                h_i, val = it
                                c_ly.b_read[h_i] = 0.0
                                c_ly.b_read[h_i, one_slot] = np.float32(val)

                            _bisect_ctrl_gpu(b2_items, _patch_b2, _apply_b2_g)

                # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv (GPU-cached!)
                if out.conv_size > 1:
                    taps: list[tuple[tuple[int, float, float], str, int, int, int, int]] = []
                    n_q_by_h = {
                        h: int((ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)).sum())
                        for h in lh
                    }
                    n_k_by_h = {
                        h: int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum())
                        for h in lh
                    }
                    for attr, sc_key, base_off, live_fn in (
                        ("q_conv", "q", 0, lambda h_i, c_i: bool(ly.q[h_i, c_i].any())),
                        ("k_conv", "k", HlD, lambda h_i, c_i: bool(ly.k[h_i, c_i].any())),
                        ("v_conv", "ov", 2 * HlD, lambda h_i, c_i: bool(ly.ov[h_i, c_i, 1].any())),
                    ):
                        arr = getattr(ly, attr)
                        tap_sc_arr = (
                            scores[attr][l]
                            if (
                                scores is not None
                                and attr in scores
                                and scores[attr].ndim == 4
                                and scores[attr].shape[-1] == out.conv_size
                            )
                            else None
                        )
                        sc_arr = scores[sc_key][l] if (scores is not None and sc_key in scores) else None
                        for hi, h in enumerate(lh):
                            is_1ch_head = (
                                (n_q_by_h[h] == 1)
                                if attr == "q_conv"
                                else ((n_k_by_h[h] == 1) if attr == "k_conv" else False)
                            )
                            for c_i in range(D):
                                if not live_fn(h, c_i):
                                    continue
                                row = arr[h, c_i]
                                nz = np.flatnonzero(row)
                                if len(nz) <= 1:
                                    continue
                                dom = int(nz[np.argmax(np.abs(row[nz]))])
                                minlag_t = int(nz[-1])
                                rn = float(np.linalg.norm(row)) + EPS
                                flat_row = base_off + hi * D + c_i
                                u_relp = float(sc_arr[h, c_i]) if sc_arr is not None else 1.0
                                for t_i in nz.tolist():
                                    if t_i == dom:
                                        continue
                                    rel_mag = float(abs(row[t_i])) / rn
                                    tap_score = (
                                        float(tap_sc_arr[h, c_i, t_i])
                                        if tap_sc_arr is not None
                                        else (u_relp * rel_mag)
                                    )
                                    is_1ch_minlag = 1 if (is_1ch_head and t_i == minlag_t) else 0
                                    taps.append(
                                        ((is_1ch_minlag, tap_score, rel_mag), attr, h, c_i, t_i, flat_row)
                                    )
                    if taps:
                        taps.sort(key=lambda it: it[0])
                        n_t = len(taps)
                        step_t = _bisect_step_tol(n_t)

                        def _try_taps_idx(drop_idx: list[int]):
                            qc_try = qkv_conv_np.copy()
                            for idx_d in drop_idx:
                                _, _, _, _, t_i, f_row = taps[idx_d]
                                qc_try[f_row, t_i] = 0.0
                            qc_t = _to_like(qc_try, r_a)
                            qf_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
                                qkv_lin, qc_t, n_heads=Hl, head_dim=D, eps=EPS
                            )
                            qr_t = _route_q(qf_t)
                            aw_t = _gdn_attn_write(qr_t, k_t, v_t, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur)
                            ok_t, res_t = _eval_aw_bgdn(aw_t)
                            return (aw_t, res_t, ev._last_metrics) if ok_t else None

                        lo, hi, best_k = 1, n_t, 0
                        best_t_res = None
                        tested_fail_t: set[int] = set()
                        if n_t >= 16:
                            r1 = _try_taps_idx([0])
                            if r1 is not None:
                                best_k = 1
                                best_t_res = r1
                                lo = 2
                            else:
                                tested_fail_t.add(1)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_t:
                            mid = (lo + hi) // 2
                            rm = _try_taps_idx(list(range(mid)))
                            if rm is not None:
                                best_k = mid
                                best_t_res = rm
                                lo = mid + 1
                            else:
                                tested_fail_t.add(mid)
                                hi = mid - 1
                        # Bounded O(8) skip-over on lowest surviving non-dominant taps (reusing GPU qkv_lin!)
                        dropped_t_idx = list(range(best_k))
                        n_skip_t = min(8, n_t - best_k)
                        max_miss_t = 2 if n_t >= 16 else n_skip_t
                        consec_miss_t = 0
                        skip_t_changed = False
                        for idx_s in range(best_k, best_k + n_skip_t):
                            if consec_miss_t >= max_miss_t:
                                break
                            if idx_s == best_k and (best_k + 1) in tested_fail_t and not skip_t_changed:
                                consec_miss_t += 1
                                continue
                            trial_drop = [*dropped_t_idx, idx_s]
                            rm_s = _try_taps_idx(trial_drop)
                            if rm_s is not None:
                                dropped_t_idx = trial_drop
                                best_t_res = rm_s
                                skip_t_changed = True
                                consec_miss_t = 0
                            else:
                                consec_miss_t += 1
                        if dropped_t_idx and best_t_res is not None:
                            aw_t, res_t, met_t = best_t_res
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for idx_d in dropped_t_idx:
                                _, attr, h, c_i, t_i, _ = taps[idx_d]
                                getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                            out = c
                            attn_write_cur = aw_t
                            dirty_resid = True
                            _sync_bgdn_accept(out, res_t, met_t, l, site_a)

                if l < last_bgdn_l and attn_write_cur is None:
                    attn_write_cur = _gdn_attn_write(
                        q_routed_cur, k_cur, v_act_cur, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur
                    )

            # Advance residual / block-routing state locally if more bGDN layers remain
            if l < last_bgdn_l:
                assert attn_write_cur is not None
                inj_a_step = ev._inject_at(l, "attn", Tq_n)
                aw_step_b = attn_write_cur if inj_a_step is None else (attn_write_cur + inj_a_step)
                if use_br:
                    cp_after_attn = aw_step_b if opens else (br_partial_cur[:, at_l] + aw_step_b)
                    if M == 0:
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_attn]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_attn
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    r_cur = r_a[:, at_l] + aw_step_b

                if M > 0:
                    site_m = f"L{l} mlp"
                    inj_m_b = ev._inject_at(l, "mlp", Tq_n)
                    if not ly.mlp[:, 2].any() or not pl_l.mlp_alive or pl_l.W_mlp_gu_sub is None or pl_l.W_mlp_d_sub is None:
                        if use_br:
                            assert br_partial_cur is not None
                            cp_dead = br_partial_cur if inj_m_b is None else (br_partial_cur + inj_m_b)
                            if closes_l:
                                br_banks_cur = [*br_banks_cur, cp_dead]
                                br_partial_cur = None
                            else:
                                br_partial_cur = cp_dead
                        elif inj_m_b is not None:
                            assert r_cur is not None
                            r_cur = r_cur + inj_m_b
                    else:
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

                        if not dirty_resid and run_cur is not None and "mlp write" in run_cur.layers[l]:
                            mw_l = run_cur.layers[l]["mlp write"]
                        else:
                            nr_m = F.rms_norm(r_m, (d,), None, EPS)
                            Ml_l = len(pl_l.live_mlp)
                            g_m, u_m = (nr_m @ pl_l.W_mlp_gu_sub.T).split(Ml_l, dim=-1)
                            mw_l = (F.silu(g_m) * u_m) @ pl_l.W_mlp_d_sub

                        mw_step_b = mw_l if inj_m_b is None else (mw_l + inj_m_b)
                        if use_br:
                            assert br_partial_cur is not None
                            cp_after_mlp = br_partial_cur + mw_step_b
                            if closes_l:
                                br_banks_cur = [*br_banks_cur, cp_after_mlp]
                                br_partial_cur = None
                            else:
                                br_partial_cur = cp_after_mlp
                        else:
                            r_cur = r_m + mw_step_b

        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, out, logits_only=True)
            ev._io_ref = ev._io_only_ref(out, ev.cur_prep)
        if earliest_edit_site is not None and ev.cur_run is not None:
            si = ev.order[earliest_edit_site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
        ev._br_bank_cache = None
        return out

    one_slot: int | None = None
    run_ctrl: Run | None = None

    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"

        # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), batched + bisected
        unq_list: list[tuple[float, int, int]] = []
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            q_live = ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)
            k_live = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
            if not k_live.any():
                continue
            B_eff = ly.B[h][q_live] if q_live.any() else np.zeros((0, D), dtype=np.float32)
            k_queried = B_eff.any(axis=0) if B_eff.size else np.zeros(D, dtype=bool)
            for j in np.flatnonzero(k_live & ~k_queried).tolist():
                mag = float(np.linalg.norm(ly.k_conv[h, j]))
                unq_list.append((mag, h, j))
        if unq_list:
            unq_list.sort(key=lambda it: it[0])
            c = out.copy(layers={l}, copy_io=False)
            for _, h, j in unq_list:
                _zero_k_unit(c.layers[l], h, j)
                _cleanup_dead_kq(c.layers[l], h, preserve_rmsnorm_ballast=True)
            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_ctrl = None
            elif len(unq_list) > 1:
                lo_u, hi_u, best_u = 1, len(unq_list) - 1, None
                c1 = out.copy(layers={l}, copy_io=False)
                _zero_k_unit(c1.layers[l], unq_list[0][1], unq_list[0][2])
                _cleanup_dead_kq(c1.layers[l], unq_list[0][1], preserve_rmsnorm_ballast=True)
                if _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                    best_u = c1
                    lo_u = 2
                    while lo_u <= hi_u:
                        mid_u = (lo_u + hi_u) // 2
                        c2 = out.copy(layers={l}, copy_io=False)
                        for _, h, j in unq_list[:mid_u]:
                            _zero_k_unit(c2.layers[l], h, j)
                            _cleanup_dead_kq(c2.layers[l], h, preserve_rmsnorm_ballast=True)
                        if _ok(ok_fn, c2, start_site=site_a, edit_layer=l):
                            best_u = c2
                            lo_u = mid_u + 1
                        else:
                            hi_u = mid_u - 1
                if best_u is not None:
                    out = best_u
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_ctrl = None

        # 2. bGDN alpha / beta control pruning (RelP-ordered + bisected with probe-1!)
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        need_ctrl = any(
            ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
            or (-20.0 < float(ly.dt_bias[h]) < 9.5)
            for h in live_hs
        )
        if live_hs and need_ctrl:
            if run_ctrl is None:
                run_ctrl = _get_run(ok_fn, out, x)
                if one_slot is None:
                    one_slot = _constant_anchor_slot(run_ctrl, out.d)
            alpha_l = run_ctrl.layers[l].get("alpha")
            beta_l = run_ctrl.layers[l].get("beta")
            a_means = (
                _np32(alpha_l.float().mean(dim=(0, 1)))
                if alpha_l is not None
                else np.full(H, 0.5, dtype=np.float32)
            )
            b_means = (
                _np32(beta_l.float().mean(dim=(0, 1)))
                if beta_l is not None
                else np.full(H, 1.0, dtype=np.float32)
            )
            sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
            sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

            def _bisect_head_edits(items: list, apply_fn) -> None:
                nonlocal out, ly, run_ctrl
                if not items:
                    return
                c_all = out.copy(layers={l}, copy_io=False)
                for it in items:
                    apply_fn(c_all.layers[l], it)
                if _ok(ok_fn, c_all, start_site=site_a, edit_layer=l):
                    out = c_all
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_ctrl = None
                    return
                if len(items) == 1:
                    return
                c1 = out.copy(layers={l}, copy_io=False)
                apply_fn(c1.layers[l], items[0])
                if not _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                    return
                best_c = c1
                lo_h, hi_h = 2, len(items) - 1
                while lo_h <= hi_h:
                    mid_h = (lo_h + hi_h) // 2
                    cm = out.copy(layers={l}, copy_io=False)
                    for it in items[:mid_h]:
                        apply_fn(cm.layers[l], it)
                    if _ok(ok_fn, cm, start_site=site_a, edit_layer=l):
                        best_c = cm
                        lo_h = mid_h + 1
                    else:
                        hi_h = mid_h - 1
                out = best_c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_ctrl = None

            # 2a. Snap near-1 accumulators (`alpha=1`), near-0 stateless heads (`alpha~0`),
            # and near-default `alpha=0.5` (`(0, 0, 0)` -> omitted from .etaoin!)
            a_edits: list[tuple[float, int, float]] = []
            for h in live_hs:
                am = float(a_means[h])
                sa = float(sc_a[h]) if sc_a is not None else float(h)
                if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                    a_edits.append((sa, h, -25.0))
                elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                    a_edits.append((sa, h, 10.0))
                elif 0.42 < am < 0.58 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0):
                    a_edits.append((sa, h, 0.0))
            a_edits.sort(key=lambda it: it[0])

            def _apply_a_snap(c_ly: Layer, it: tuple[float, int, float]) -> None:
                _, h_i, dtb = it
                c_ly.a_read[h_i] = 0.0
                c_ly.A_log[h_i] = np.float32(0.0)
                c_ly.dt_bias[h_i] = np.float32(dtb)

            _bisect_head_edits(a_edits, _apply_a_snap)

            # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately, RelP-ordered + bisected)
            rem_a = sorted(
                [h for h in live_hs if ly.a_read[h].any()],
                key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
            )

            def _apply_a_zero(c_ly: Layer, h_i: int) -> None:
                c_ly.a_read[h_i] = 0.0
                _fold_bgdn_const_alpha(c_ly, h_i)

            _bisect_head_edits(rem_a, _apply_a_zero)

            # 2c. `b_read -> 0` (`beta = 1`, RelP-ordered + bisected) + near-reflection `beta > 1.85` -> 1-term `one_slot`
            b1_hs = sorted(
                [h for h in live_hs if ly.b_read[h].any() and float(b_means[h]) <= 1.85],
                key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
            )
            _bisect_head_edits(b1_hs, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0))

            b2_hs = [
                h for h in live_hs
                if float(b_means[h]) > 1.85 and int(np.count_nonzero(ly.b_read[h])) > 1
            ]
            if b2_hs and one_slot is not None:
                if run_ctrl is None:
                    run_ctrl = _get_run(ok_fn, out, x)
                nr_a = _norm_resid(run_ctrl, site_a)
                nr_one = float(nr_a[..., one_slot].mean().item())
                if abs(nr_one) >= 0.05:
                    Wb2 = _to_like(ly.b_read[b2_hs], nr_a)
                    rb_mu = _np32((nr_a @ Wb2.T).mean(dim=(0, 1)))
                    b2_items = [(h, float(rb_mu[idx_b]) / nr_one) for idx_b, h in enumerate(b2_hs)]

                    def _apply_b2(c_ly: Layer, it: tuple[int, float]) -> None:
                        h_i, val = it
                        c_ly.b_read[h_i] = 0.0
                        c_ly.b_read[h_i, one_slot] = np.float32(val)

                    _bisect_head_edits(b2_items, _apply_b2)

        # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv (probe-1 + bisection + skip-over!)
        if out.conv_size > 1:
            taps: list[tuple[tuple[int, float, float], str, int, int, int]] = []
            n_q_by_h_fb = {
                h: int((ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)).sum())
                for h in range(H)
                if _head_alive(ly, h)
            }
            n_k_by_h_fb = {
                h: int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum())
                for h in range(H)
                if _head_alive(ly, h)
            }
            for attr, sc_key, live_fn in (
                ("q_conv", "q", lambda h_i, c_i: bool(ly.q[h_i, c_i].any())),
                ("k_conv", "k", lambda h_i, c_i: bool(ly.k[h_i, c_i].any())),
                ("v_conv", "ov", lambda h_i, c_i: bool(ly.ov[h_i, c_i, 1].any())),
            ):
                arr = getattr(ly, attr)
                tap_sc_arr = (
                    scores[attr][l]
                    if (
                        scores is not None
                        and attr in scores
                        and scores[attr].ndim == 4
                        and scores[attr].shape[-1] == out.conv_size
                    )
                    else None
                )
                sc_arr = scores[sc_key][l] if (scores is not None and sc_key in scores) else None
                for h in range(H):
                    if not _head_alive(ly, h):
                        continue
                    is_1ch_head = (
                        (n_q_by_h_fb[h] == 1)
                        if attr == "q_conv"
                        else ((n_k_by_h_fb[h] == 1) if attr == "k_conv" else False)
                    )
                    for c_i in range(D):
                        if not live_fn(h, c_i):
                            continue
                        row = arr[h, c_i]
                        nz = np.flatnonzero(row)
                        if len(nz) <= 1:
                            continue
                        dom = int(nz[np.argmax(np.abs(row[nz]))])
                        minlag_t = int(nz[-1])
                        rn = float(np.linalg.norm(row)) + EPS
                        u_relp = float(sc_arr[h, c_i]) if sc_arr is not None else 1.0
                        for t_i in nz.tolist():
                            if t_i == dom:
                                continue
                            rel_mag = float(abs(row[t_i])) / rn
                            tap_score = (
                                float(tap_sc_arr[h, c_i, t_i])
                                if tap_sc_arr is not None
                                else (u_relp * rel_mag)
                            )
                            is_1ch_minlag = 1 if (is_1ch_head and t_i == minlag_t) else 0
                            taps.append(((is_1ch_minlag, tap_score, rel_mag), attr, h, c_i, t_i))
            if taps:
                taps.sort(key=lambda it: it[0])  # smallest RelP-weighted relative tap first
                n_t = len(taps)
                step_t = _bisect_step_tol(n_t)
                lo, hi, best_k = 1, n_t, 0
                best_c = out
                tested_fail_t_fb: set[int] = set()
                if n_t >= 16:
                    c1 = out.copy(layers={l}, copy_io=False)
                    _, a1, h1, ci1, ti1 = taps[0]
                    getattr(c1.layers[l], a1)[h1, ci1, ti1] = 0.0
                    if _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                        best_k = 1
                        best_c = c1
                        lo = 2
                    else:
                        tested_fail_t_fb.add(1)
                        lo = hi + 1
                while (hi - lo + 1) >= step_t:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c_ly = c.layers[l]
                    for _, attr, h, c_i, t_i in taps[:mid]:
                        getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        best_k = mid
                        best_c = c
                        lo = mid + 1
                    else:
                        tested_fail_t_fb.add(mid)
                        hi = mid - 1
                # Bounded O(8) skip-over on lowest surviving non-dominant taps
                n_skip_t_fb = min(8, n_t - best_k)
                max_miss_t_fb = 2 if n_t >= 16 else n_skip_t_fb
                consec_miss_t_fb = 0
                skip_t_fb_changed = False
                for idx_s in range(best_k, best_k + n_skip_t_fb):
                    if consec_miss_t_fb >= max_miss_t_fb:
                        break
                    if idx_s == best_k and (best_k + 1) in tested_fail_t_fb and not skip_t_fb_changed:
                        consec_miss_t_fb += 1
                        continue
                    c = best_c.copy(layers={l}, copy_io=False)
                    _, attr, h, c_i, t_i = taps[idx_s]
                    getattr(c.layers[l], attr)[h, c_i, t_i] = 0.0
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        best_c = c
                        skip_t_fb_changed = True
                        consec_miss_t_fb = 0
                    else:
                        consec_miss_t_fb += 1
                if best_c is not out:
                    out = best_c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    run_ctrl = None

    return out


def _drop_units_with_mean_absorb(
    lst: Listing,
    x: torch.Tensor,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    max_trials_per_sublayer: int = 8,
    max_consecutive_misses: int = 2,
    layer_set: set[int] | None = None,
) -> Listing:
    """Mild mean-write absorption (mean ablation) when raw zero-ablation fails:
    prioritizes genuinely near-constant units by ascending coefficient of variation `sd / |mu|`
    (trying a batch of strictly constant `sd < 0.05 * |mu|` units and whole-head constant writes
    first!) before falling back to low-RelP units. Absorbs `delta_mean` into:
    (a) a vectorized nearly-constant surviving carrier in the same sublayer (O(1) suffix-only),
    (c) final-layer `reads[:, one_slot]` (Block AttnRes scaled & centered, suffix-only),
    (b) `val_bias` / live `pos` / compact-vocab `embed` (`V <= 64`, Block AttnRes scaled).
    """
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    run = _get_run(ok_fn, out, x)
    one_slot = _constant_anchor_slot(run, d)
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    ro_w: np.ndarray | None = None
    if use_br and run.br_banks and "output" in run.br_state:
        n_fin, cp = run.br_state["output"]
        banks_o = [run.br_banks[k] for k in range(n_fin)]
        if cp is not None:
            banks_o.append(cp)
        n_b = len(banks_o)
        if n_b >= 1:
            if out.readout_router is None or (not out.readout_router[0].any() and not out.readout_router[1].any()):
                ro_w = np.full(n_b, 1.0 / n_b, dtype=np.float64)
            else:
                q_r, b_r = out.readout_router
                if len(b_r) == n_b:
                    dev_r = banks_o[0].device
                    q_t = torch.as_tensor(q_r, dtype=torch.float32, device=dev_r)
                    b_t = torch.as_tensor(b_r, dtype=torch.float32, device=dev_r)
                    T_min = min(bk.shape[1] for bk in banks_o)
                    sc_l = []
                    for ki, bk in enumerate(banks_o):
                        bks = bk[:, -1:] if (T_min == 1 and bk.shape[1] > 1) else bk
                        bkf = bks.float()
                        bkn = bkf * torch.rsqrt(bkf.square().mean(dim=-1, keepdim=True) + EPS)
                        sc_l.append((bkn * q_t).sum(dim=-1) + b_t[ki])
                    ro_w = _np64(F.softmax(torch.stack(sc_l, dim=-1), dim=-1).reshape(-1, n_b).mean(dim=0))

    nr_one_out: float = 0.0
    rms_out_mean: float = 0.0
    if one_slot is not None and "output" in run.resid:
        nr_out = _norm_resid(run, "output")
        nr_one_out = float(nr_out[..., one_slot].mean().item())
        r_out = run.resid["output"].reshape(-1, d).float()
        rms_out_mean = float(torch.sqrt(r_out.square().mean(dim=-1) + EPS).mean().item())

    allow_embed_absorb = bool(out.vocab is not None and out.vocab <= 64)
    total_live = sum(
        int(ly.ov[:, :, 2].any(axis=-1).sum()) + (int(ly.mlp[:, 2].any(axis=-1).sum()) if M > 0 else 0)
        for ly in out.layers
    )
    eff_trials = min(max_trials_per_sublayer, 4 if total_live > 512 else max_trials_per_sublayer)

    def _find_ov_carrier(cur_ly: Layer, ov_mu: np.ndarray, ov_sd: np.ndarray) -> tuple[int, int, float] | None:
        H_l, D_l = cur_ly.heads, cur_ly.head_dim
        live_m = cur_ly.ov[:, :, 2].any(axis=-1).reshape(-1)
        abs_mu = np.abs(ov_mu)
        ok_m = live_m & (abs_mu > 0.1) & (ov_sd < 0.03 * abs_mu)
        if not ok_m.any():
            return None
        cand_i = np.flatnonzero(ok_m)
        best_idx = int(cand_i[int(np.argmin(ov_sd[cand_i] / abs_mu[cand_i]))])
        return best_idx // D_l, best_idx % D_l, float(ov_mu[best_idx])

    def _find_mlp_carrier(cur_ly: Layer, m_mu: np.ndarray, m_sd: np.ndarray) -> tuple[int, float] | None:
        live_m = cur_ly.mlp[:, 2].any(axis=-1)
        abs_mu = np.abs(m_mu)
        ok_m = live_m & (abs_mu > 0.1) & (m_sd < 0.03 * abs_mu)
        if not ok_m.any():
            return None
        cand_i = np.flatnonzero(ok_m)
        best_idx = int(cand_i[int(np.argmin(m_sd[cand_i] / abs_mu[cand_i]))])
        return best_idx, float(m_mu[best_idx])

    def _try_absorb_candidate(
        cur: Listing,
        base_drop: Listing,
        l_idx: int,
        sub: str,
        delta_mean: np.ndarray,
        ov_stats: tuple[np.ndarray, np.ndarray] | None,
        mlp_stats: tuple[np.ndarray, np.ndarray] | None,
    ) -> Listing | None:
        if float(np.linalg.norm(delta_mean)) < 1e-4:
            return None
        site = f"L{l_idx} {sub}"
        c_ly = base_drop.layers[l_idx]

        # Target (a): vectorized same-sublayer constant-open carrier (O(1) suffix-only)
        if sub == "attn" and _mixer_alive(c_ly) and ov_stats is not None:
            carrier = _find_ov_carrier(c_ly, ov_stats[0], ov_stats[1])
            if carrier is not None:
                ch, cu, cmu = carrier
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].ov[ch, cu, 2] = (
                    cand.layers[l_idx].ov[ch, cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        if sub == "mlp" and M > 0 and c_ly.mlp[:, 2].any() and mlp_stats is not None:
            carrier_m = _find_mlp_carrier(c_ly, mlp_stats[0], mlp_stats[1])
            if carrier_m is not None:
                cu, cmu = carrier_m
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].mlp[cu, 2] = (
                    cand.layers[l_idx].mlp[cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        # Target (c) & Target (b): IO/readout absorption (only when `layer_set is None`)
        if layer_set is not None:
            return None

        # Target (c): final-layer readout `one_slot` logit-bias absorption (Block AttnRes scaled & centered)
        has_down = any(
            _mixer_alive(cur.layers[ll]) or (M > 0 and cur.layers[ll].mlp[:, 2].any())
            for ll in range(l_idx + 1, L)
        )
        if sub == "attn" and M > 0 and cur.layers[l_idx].mlp[:, 2].any():
            has_down = True
        if not has_down and one_slot is not None and abs(nr_one_out) >= 0.05 and rms_out_mean > 1e-4:
            w_scale = 1.0
            if use_br and ro_w is not None:
                bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
                w_scale = float(ro_w[bank_idx])
            if w_scale > 1e-3:
                d_logits = ((delta_mean * w_scale) / rms_out_mean) @ cur.reads.astype(np.float64).T
                if cur.out > 1:
                    d_logits = d_logits - d_logits.mean()
                cand = base_drop.copy(layers={l_idx}, copy_io=True)
                cand.reads[:, one_slot] = (
                    cand.reads[:, one_slot].astype(np.float64) + d_logits / nr_one_out
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        # Target (b): constant input bias (`val_bias`, already-live `pos`, or compact-vocab `embed`)
        emb_scale = 1.0
        if use_br and ro_w is not None and len(ro_w) >= 2:
            bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
            if ro_w[0] > 0.05:
                emb_scale = float(np.clip(ro_w[bank_idx] / ro_w[0], 0.25, 4.0))
        d_in = delta_mean * emb_scale
        if allow_embed_absorb:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.embed = (cand.embed.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.val_bias is not None:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.val_bias = (cand.val_bias.astype(np.float64) + d_in).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.pos_embed and cur.pos is not None and cur.pos.any():
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.pos = (cand.pos.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        return None

    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        layer_changed = False

        # 1. Surviving OV heads & units (whole-head constant/depleted -> CV batch -> per-unit CV -> low-RelP)
        if _mixer_alive(ly) and "ov" in run.layers[l]:
            ov_f = run.layers[l]["ov"].reshape(-1, H * D).float()
            ov_mu = _np32(ov_f.mean(dim=0))
            ov_sd = _np32(ov_f.std(dim=0))

            # 1a. Whole-head near-constant write absorption AND depleted head-finish cleanup
            # (>=50% OV zeroed and <=16 live OV left -> test raw drop + mean-absorbed drop)
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    continue
                ov_h = [u for u in range(D) if out.layers[l].ov[h, u, 2].any()]
                is_depleted = 0 < len(ov_h) <= 16 and 2 * len(ov_h) <= D
                if not is_depleted and len(ov_h) < 2:
                    continue
                if is_depleted:
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_head(c_drop.layers[l], h)
                    if _ok(ok_fn, c_drop, start_site=f"L{l} attn", edit_layer=l):
                        out = c_drop
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                        layer_changed = True
                        continue
                ah = ov_f[:, [h * D + u for u in ov_h]]
                wh = ah @ torch.as_tensor(out.layers[l].ov[h, ov_h, 2], dtype=torch.float32, device=ah.device)
                wh_mu = wh.mean(dim=0)
                wh_mu_n = float(wh_mu.norm().item())
                wh_sd_n = float((wh - wh_mu).square().sum(dim=-1).mean().sqrt().item())
                if (wh_mu_n > 1e-3 and wh_sd_n < 0.10 * wh_mu_n) or (is_depleted and wh_mu_n > 1e-4):
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_head(c_drop.layers[l], h)
                    accepted = _try_absorb_candidate(
                        out, c_drop, l, "attn", _np64(wh_mu), (ov_mu, ov_sd), None
                    )
                    if accepted is not None:
                        out = accepted
                        layer_changed = True

            # 1b. Batch-try strictly near-constant OV units (`sd < 0.05 * |mu|`) first
            const_ov = [
                (float(ov_sd[h * D + u]) / (abs(float(ov_mu[h * D + u])) + 1e-6), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any()
                and abs(float(ov_mu[h * D + u])) > 1e-3
                and float(ov_sd[h * D + u]) < 0.05 * abs(float(ov_mu[h * D + u]))
            ]
            if len(const_ov) >= 2:
                const_ov.sort(key=lambda it: it[0])
                drop_set = {(h, u) for _, h, u in const_ov}
                delta_tot = sum(
                    float(ov_mu[h * D + u]) * out.layers[l].ov[h, u, 2].astype(np.float64)
                    for _, h, u in const_ov
                )
                if ly.mixer == "btga":
                    c_b = out.copy(layers={l}, copy_io=False)
                    for h, u in drop_set:
                        _zero_ov_unit(c_b.layers[l], h, u)
                    for h in {h for h, _ in drop_set}:
                        if not _head_alive(c_b.layers[l], h):
                            _zero_head(c_b.layers[l], h)
                else:
                    keep_ov = {
                        (hh, uu) for hh in range(H) for uu in range(D)
                        if (hh, uu) not in drop_set
                        and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                    }
                    c_b = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                accepted = _try_absorb_candidate(out, c_b, l, "attn", delta_tot, (ov_mu, ov_sd), None)
                if accepted is not None:
                    out = accepted
                    layer_changed = True

            # 1c. Per-unit trials: near-constant CV (`sd < 0.25 * |mu|`) first, then low-RelP fallback
            cv_ov = [
                (float(ov_sd[h * D + u]) / (abs(float(ov_mu[h * D + u])) + 1e-6), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any()
                and abs(float(ov_mu[h * D + u])) > 1e-3
                and float(ov_sd[h * D + u]) < 0.25 * abs(float(ov_mu[h * D + u]))
            ]
            cv_ov.sort(key=lambda it: it[0])
            seen_ov = {(h, u) for _, h, u in cv_ov}
            relp_ov = [
                (float(scores["ov"][l, h, u]), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any() and (h, u) not in seen_ov
            ]
            relp_ov.sort(key=lambda it: it[0])
            order_ov = [(h, u) for _, h, u in cv_ov[:eff_trials]] + [(h, u) for _, h, u in relp_ov[:eff_trials]]
            misses = 0
            for h, u in order_ov[: max(eff_trials, len(cv_ov[:eff_trials]) + 2)]:
                if not out.layers[l].ov[h, u, 2].any():
                    continue
                mu_act = float(ov_mu[h * D + u])
                delta_mu = mu_act * out.layers[l].ov[h, u, 2].astype(np.float64)
                if float(np.linalg.norm(delta_mu)) < 1e-4:
                    continue
                if ly.mixer == "btga":
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_ov_unit(c_drop.layers[l], h, u)
                    if not _head_alive(c_drop.layers[l], h):
                        _zero_head(c_drop.layers[l], h)
                else:
                    keep_ov = {
                        (hh, uu) for hh in range(H) for uu in range(D)
                        if (hh != h or uu != u)
                        and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                    }
                    c_drop = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                accepted = _try_absorb_candidate(out, c_drop, l, "attn", delta_mu, (ov_mu, ov_sd), None)
                if accepted is not None:
                    out = accepted
                    layer_changed = True
                    misses = 0
                else:
                    misses += 1
                    if misses >= max_consecutive_misses and (h, u) not in seen_ov:
                        break

        if layer_changed:
            run = _get_run(ok_fn, out, x)
            layer_changed = False

        # 2. Surviving MLP units (CV batch -> per-unit CV -> low-RelP fallback)
        if M > 0 and out.layers[l].mlp[:, 2].any() and ("mlp_mu" in run.layers[l] or "mlp" in run.layers[l]):
            if "mlp_mu" in run.layers[l] and "mlp_sd" in run.layers[l]:
                m_mu = _np32(run.layers[l]["mlp_mu"])
                m_sd = _np32(run.layers[l]["mlp_sd"])
            else:
                m_f = run.layers[l]["mlp"].reshape(-1, M).float()
                m_mu = _np32(m_f.mean(dim=0))
                m_sd = _np32(m_f.std(dim=0))

            const_m = [
                (float(m_sd[u]) / (abs(float(m_mu[u])) + 1e-6), u)
                for u in range(M)
                if out.layers[l].mlp[u, 2].any()
                and abs(float(m_mu[u])) > 1e-3
                and float(m_sd[u]) < 0.05 * abs(float(m_mu[u]))
            ]
            if len(const_m) >= 2:
                delta_tot_m = sum(
                    float(m_mu[u]) * out.layers[l].mlp[u, 2].astype(np.float64)
                    for _, u in const_m
                )
                c_bm = out.copy(layers={l}, copy_io=False)
                for _, u in const_m:
                    c_bm.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_bm, l, "mlp", delta_tot_m, None, (m_mu, m_sd))
                if accepted is not None:
                    out = accepted
                    layer_changed = True

            cv_m = [
                (float(m_sd[u]) / (abs(float(m_mu[u])) + 1e-6), u)
                for u in range(M)
                if out.layers[l].mlp[u, 2].any()
                and abs(float(m_mu[u])) > 1e-3
                and float(m_sd[u]) < 0.25 * abs(float(m_mu[u]))
            ]
            cv_m.sort(key=lambda it: it[0])
            seen_m = {u for _, u in cv_m}
            relp_m = [
                (float(scores["mlp"][l, u]), u)
                for u in range(M) if out.layers[l].mlp[u, 2].any() and u not in seen_m
            ]
            relp_m.sort(key=lambda it: it[0])
            order_m = [u for _, u in cv_m[:eff_trials]] + [u for _, u in relp_m[:eff_trials]]
            misses = 0
            for u in order_m[: max(eff_trials, len(cv_m[:eff_trials]) + 2)]:
                if not out.layers[l].mlp[u, 2].any():
                    continue
                mu_act = float(m_mu[u])
                delta_mu = mu_act * out.layers[l].mlp[u, 2].astype(np.float64)
                if float(np.linalg.norm(delta_mu)) < 1e-4:
                    continue
                c_drop = out.copy(layers={l}, copy_io=False)
                c_drop.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_drop, l, "mlp", delta_mu, None, (m_mu, m_sd))
                if accepted is not None:
                    out = accepted
                    layer_changed = True
                    misses = 0
                else:
                    misses += 1
                    if misses >= max_consecutive_misses and u not in seen_m:
                        break

        if layer_changed and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    return out

