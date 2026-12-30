"""bGDN control/conv pruning and mean-absorption unit dropping."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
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
    _bisect_step_tol,
    _drop_tail_adaptive,
    _get_layer_attn_cache,
    _get_run,
    _init_resid_0,
    _np32,
    _np64,
    _ok,
    _route_br_sublayer,
    _step_attn_sublayer,
    _to_like,
)
from .gauge import (
    _cleanup_dead_kq,
    _embed_bias_absorb_allowed,
    _eye_row,
    _fold_bgdn_const_alpha,
    _folded_bgdn_dt_bias,
    _head_alive,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _site_constant_slot,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
)


def _dt_bias_for_g_abs(g_abs: float) -> float:
    """Solve `softplus(dt_bias') = g_abs` with `A_log' = 0.0`, clamping tiny `g_abs` to `-25.0`."""
    if g_abs <= 1e-10:
        return -25.0
    if g_abs > 20.0:
        return float(g_abs)
    return float(math.log(math.expm1(g_abs)))


def _bgdn_ov_comp_ratios(
    lst: Listing,
    run: Run,
    l: int,
    keep_ov: set[tuple[int, int]],
) -> dict[int, float]:
    """Per-head `RMSNorm_D` compensation ratios applied by `_prune_bgdn_ov_layer` on layer `l`."""
    ly = lst.layers[l]
    if ly.mixer != "bgdn" or l >= len(run.layers) or "o" not in run.layers[l]:
        return {}
    H, D = ly.heads, ly.head_dim
    o_l = run.layers[l]["o"]
    was_live_m = ly.ov.any(axis=(-2, -1)) | ly.v_conv.any(axis=-1)
    keep_m = np.zeros((H, D), dtype=bool)
    for h, u in keep_ov:
        keep_m[h, u] = True
    drop_m = was_live_m & (~keep_m)
    ratios: dict[int, float] = {}
    for h in range(H):
        if not drop_m[h].any():
            continue
        kept_h = np.flatnonzero(was_live_m[h] & keep_m[h]).tolist()
        if not kept_h or not ly.ov[h, kept_h, 2].any():
            continue
        was_live_h = np.flatnonzero(was_live_m[h]).tolist()
        o_h = o_l[:, :, h].float()
        tot = o_h[..., was_live_h].square().sum(dim=-1).mean() * (1.0 / D)
        kept_e = o_h[..., kept_h].square().sum(dim=-1).mean() * (1.0 / D)
        ratios[h] = float(torch.sqrt((kept_e + EPS) / (tot + EPS)).item())
    return ratios


def _prune_bgdn_controls_and_convs(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    scores: dict[str, np.ndarray] | None = None,
    layer_set: set[int] | None = None,
    layer_frac_fn: Callable[[int], float] | None = None,
) -> Listing:
    """Prune bGDN-specific controls and conv taps across all live bGDN layers:
    - unqueried K ballast channels (live K whose B_h column is all-zero; BFS split-batch),
    - `a_read` -> 0 / `alpha = 1` (`dt_bias = -25`) / `alpha ≈ 0` (`dt_bias = 10`) and
      `b_read` -> 0 (`beta = 1`) via BFS `_accept_split_batch`,
    - per-tap pruning of non-dominant taps across `q_conv`, `k_conv`, `v_conv` via
      `_drop_tail_adaptive` (protecting the highest-RelP tap per channel).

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

        low_prec = ev.dtype in (torch.bfloat16, torch.float16)
        max_step_kl = ok_fn.max_step_kl
        earliest_edit_site: str | None = None
        dirty_parts: dict[int, str] = {}

        def _flush_dirty_prep(cur_lst: Listing) -> None:
            if ev.cur_prep is not None and dirty_parts:
                ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, cur_lst, logits_only=True)
                ev._io_ref = ev._io_only_ref(cur_lst, ev.cur_prep)
                dirty_parts.clear()

        def _sync_bgdn_accept(
            new_out: Listing,
            res_t: torch.Tensor,
            met,
            l_idx: int,
            site: str,
            *,
            frac_use: float,
            r_init: torch.Tensor | None = None,
            br_init: tuple[list[torch.Tensor], torch.Tensor | None] | None = None,
        ) -> bool:
            nonlocal earliest_edit_site
            if low_prec:
                _flush_dirty_prep(out)
                if not ev.check(
                    new_out,
                    frac=frac_use,
                    start_site=site,
                    edit_layer=l_idx,
                    max_step_kl=max_step_kl,
                    r_init=r_init,
                    br_init=br_init,
                ):
                    return False
                ev.set_current(new_out, start_site=site, edit_layer=l_idx)
                if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
                    earliest_edit_site = site
                if ev.cur_run is not None:
                    si = ev.order[site]
                    ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
                    ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
                return True
            ev.cur_lst = new_out
            if ev._chunked_kl:
                ev.cur_hidden = res_t
                ev.cur_logits = None
            else:
                ev.cur_logits = res_t
                ev.cur_hidden = None
            ev.cur_metrics = met
            ev._metrics_stale = False
            ev._last_ok = None
            prev_p = dirty_parts.get(l_idx)
            dirty_parts[l_idx] = "attn" if (prev_p is None or prev_p == "attn") else "both"
            if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
                earliest_edit_site = site
            if ev.cur_run is not None:
                si = ev.order[site]
                ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
                ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
            return True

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
                            q_r_t.transpose(1, 2),
                            k_t.transpose(1, 2),
                            v_t.transpose(1, 2),
                            None,
                            beta,
                            scale=inv_sqrt_d,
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

                inj_a_b = ev._inject_post_attn(l, M, Tq_n)
                layer_frac = float(layer_frac_fn(l)) if layer_frac_fn is not None else frac
                r_init_a = None if use_br else r_a
                br_init_a = (br_banks_cur, None if opens else br_partial_cur) if use_br else None

                def _eval_aw_bgdn(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                    aw_eff = cand_aw if inj_a_b is None else (cand_aw + inj_a_b)
                    if use_br:
                        cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                        if M == 0 and closes_l:
                            return ev.check_from_br(
                                ([*br_banks_cur, cand_cp], None), next_site_a, frac=layer_frac, max_step_kl=max_step_kl
                            )
                        return ev.check_from_br(
                            (br_banks_cur, cand_cp), next_site_a, frac=layer_frac, max_step_kl=max_step_kl
                        )
                    return ev.check_from_resid(
                        r_a[:, at_l] + aw_eff, next_site_a, frac=layer_frac, max_step_kl=max_step_kl
                    )

                # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), BFS split-batch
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

                    def _try_unq_batch(batch: list[tuple[float, int, int]]):
                        qc_try = qkv_conv_np.copy()
                        for _, h_u, j_u in batch:
                            qc_try[HlD + h_to_hi[h_u] * D + j_u] = 0.0
                        qc_t = _to_like(qc_try, r_a)
                        qf_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
                            qkv_lin, qc_t, n_heads=Hl, head_dim=D, eps=EPS
                        )
                        qr_t = _route_q(qf_t)
                        aw_t = _gdn_attn_write(qr_t, k_t, v_t, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur)
                        ok_u, res_u = _eval_aw_bgdn(aw_t)
                        return (qc_try, qc_t, qr_t, k_t, v_t, aw_t, res_u, ev._last_metrics) if ok_u else None

                    def _commit_unq_batch(batch: list[tuple[float, int, int]], res_u_pack) -> None:
                        nonlocal out, ly, qkv_conv_np, qkv_conv_cur, q_routed_cur, k_cur, v_act_cur, attn_write_cur, dirty_resid
                        qc_try, qc_t, qr_t, k_t, v_t, aw_u, res_u, met_u = res_u_pack
                        c = out.copy(layers={l}, copy_io=False)
                        touched_h: set[int] = set()
                        for _, h_u, j_u in batch:
                            _zero_k_unit(c.layers[l], h_u, j_u)
                            _cleanup_dead_kq(c.layers[l], h_u, preserve_rmsnorm_ballast=True)
                            touched_h.add(h_u)
                        if not _sync_bgdn_accept(
                            c, res_u, met_u, l, site_a, frac_use=layer_frac, r_init=r_init_a, br_init=br_init_a
                        ):
                            return
                        qkv_conv_np, qkv_conv_cur, q_routed_cur, k_cur, v_act_cur = qc_try, qc_t, qr_t, k_t, v_t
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

                    _accept_split_batch(unq_list, _try_unq_batch, _commit_unq_batch)

                # 2. bGDN alpha / beta control pruning (RelP-ordered + BFS split-batch, GPU-cached!)
                need_ctrl = any(
                    ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
                    or (-20.0 < float(ly.dt_bias[h]) < 9.5)
                    for h in lh
                )
                if need_ctrl:
                    log_alpha_l = gdn_decay(raw_a_cur, A_log_cur, dt_bias_cur)
                    alpha_l = log_alpha_l.exp()
                    a_means_sub = _np32(alpha_l.float().mean(dim=(0, 1)))
                    g_abs_sub = _np64((-log_alpha_l).float().mean(dim=(0, 1)))
                    sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
                    sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

                    def _split_ctrl_gpu(items: list, patch_fn, apply_fn) -> None:
                        nonlocal out, ly, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, attn_write_cur, dirty_resid
                        if not items:
                            return

                        def _try_batch(batch: list):
                            ra_t, rb_t, al_t, dtb_t = patch_fn(batch)
                            aw_t = _gdn_attn_write(q_routed_cur, k_cur, v_act_cur, ra_t, rb_t, al_t, dtb_t)
                            ok_c, res_c = _eval_aw_bgdn(aw_t)
                            return (ra_t, rb_t, al_t, dtb_t, aw_t, res_c, ev._last_metrics) if ok_c else None

                        def _commit_batch(batch: list, res_c_pack) -> None:
                            nonlocal out, ly, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, attn_write_cur, dirty_resid
                            ra_c, rb_c, al_c, dtb_c, aw_c, res_c, met_c = res_c_pack
                            c = out.copy(layers={l}, copy_io=False)
                            for it in batch:
                                apply_fn(c.layers[l], it)
                            if not _sync_bgdn_accept(
                                c, res_c, met_c, l, site_a, frac_use=layer_frac, r_init=r_init_a, br_init=br_init_a
                            ):
                                return
                            raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur = ra_c, rb_c, al_c, dtb_c
                            out = c
                            ly = out.layers[l]
                            attn_write_cur = aw_c
                            dirty_resid = True

                        _accept_split_batch(items, _try_batch, _commit_batch)

                    # 2a. Snap canonical fixed points: near-1 accumulators (`alpha=1`) & near-0 stateless (`alpha≈0`)
                    a_edits: list[tuple[float, int, float]] = []
                    for hi, h in enumerate(lh):
                        am = float(a_means_sub[hi])
                        sa = float(sc_a[h]) if sc_a is not None else float(h)
                        if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                            a_edits.append((sa, h, -25.0))
                        elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                            a_edits.append((sa, h, 10.0))
                    a_edits.sort(key=lambda it: it[0])

                    def _patch_a_snap(batch: list[tuple[float, int, float]]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for _, h_i, dtb in batch:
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

                    _split_ctrl_gpu(a_edits, _patch_a_snap, _apply_a_snap_g)

                    # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately)
                    rem_a = sorted(
                        [h for h in lh if ly.a_read[h].any()],
                        key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
                    )

                    def _patch_a_zero(batch: list[int]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for h_i in batch:
                            hi_i = h_to_hi[h_i]
                            ra_t[:, :, hi_i] = 0.0
                            if float(ly.A_log[h_i]) != 0.0:
                                dtb_t[hi_i] = _folded_bgdn_dt_bias(float(ly.A_log[h_i]), float(ly.dt_bias[h_i]))
                                al_t[hi_i] = 0.0
                        return ra_t, raw_b_cur, al_t, dtb_t

                    def _apply_a_zero_g(c_ly: Layer, h_i: int) -> None:
                        c_ly.a_read[h_i] = 0.0
                        _fold_bgdn_const_alpha(c_ly, h_i)

                    _split_ctrl_gpu(rem_a, _patch_a_zero, _apply_a_zero_g)

                    # 2b'. For heads where raw `a_read -> 0` (unchanged `dt_bias`) was rejected,
                    # try mean-log-alpha folding (`A_log' = 0`, `softplus(dt_bias') = -mean(log(alpha))`)
                    rem_a_fold: list[tuple[int, float]] = []
                    for h in rem_a:
                        if not ly.a_read[h].any():
                            continue
                        dtb_f = _dt_bias_for_g_abs(float(g_abs_sub[h_to_hi[h]]))
                        dtb_0 = _folded_bgdn_dt_bias(float(ly.A_log[h]), float(ly.dt_bias[h]))
                        if abs(dtb_f - dtb_0) >= 1e-4:
                            rem_a_fold.append((h, dtb_f))
                    if rem_a_fold:
                        def _patch_a_fold(batch: list[tuple[int, float]]):
                            ra_t = raw_a_cur.clone()
                            al_t = A_log_cur.clone()
                            dtb_t = dt_bias_cur.clone()
                            for h_i, dtb_f in batch:
                                hi_i = h_to_hi[h_i]
                                ra_t[:, :, hi_i] = 0.0
                                al_t[hi_i] = 0.0
                                dtb_t[hi_i] = dtb_f
                            return ra_t, raw_b_cur, al_t, dtb_t

                        def _apply_a_fold(c_ly: Layer, it: tuple[int, float]) -> None:
                            h_i, dtb_f = it
                            c_ly.a_read[h_i] = 0.0
                            c_ly.A_log[h_i] = np.float32(0.0)
                            c_ly.dt_bias[h_i] = np.float32(dtb_f)

                        _split_ctrl_gpu(rem_a_fold, _patch_a_fold, _apply_a_fold)

                    # 2c. `b_read -> 0` (`beta = 1`) for all live `b_read` heads ordered by ascending `scores["beta"]`
                    b1_hs = sorted(
                        [h for h in lh if ly.b_read[h].any()],
                        key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
                    )

                    def _patch_b1(batch: list[int]):
                        rb_t = raw_b_cur.clone()
                        for h_i in batch:
                            rb_t[:, :, h_to_hi[h_i]] = 0.0
                        return raw_a_cur, rb_t, A_log_cur, dt_bias_cur

                    _split_ctrl_gpu(
                        b1_hs, _patch_b1, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0)
                    )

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
                                if tap_sc_arr is not None:
                                    sc_nz = tap_sc_arr[h, c_i, nz]
                                    dom = int(nz[int(np.lexsort((-np.abs(row[nz]), -sc_nz))[0])])
                                else:
                                    dom = int(nz[int(np.argmax(np.abs(row[nz])))])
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
                        # Most-important tap first (index 0), least-important tap last (index n_t - 1),
                        # keeping `is_1ch_minlag == 1` at the front so it is dropped last.
                        taps.sort(key=lambda it: it[0], reverse=True)
                        n_t = len(taps)

                        def _try_taps_keep(keep_m: np.ndarray):
                            drop_idx = np.flatnonzero(~keep_m)
                            if len(drop_idx) == 0:
                                return None
                            qc_try = qkv_conv_np.copy()
                            for idx_d in drop_idx.tolist():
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

                        best_t_mask, best_t_res = _drop_tail_adaptive(n_t, _try_taps_keep, min_keep=0)
                        if best_t_mask is not None and best_t_res is not None:
                            aw_t, res_t, met_t = best_t_res
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for idx_d in np.flatnonzero(~best_t_mask).tolist():
                                _, attr, h, c_i, t_i, _ = taps[idx_d]
                                getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                            if _sync_bgdn_accept(
                                c, res_t, met_t, l, site_a, frac_use=layer_frac, r_init=r_init_a, br_init=br_init_a
                            ):
                                out = c
                                ly = out.layers[l]
                                attn_write_cur = aw_t
                                dirty_resid = True

                if l < last_bgdn_l and attn_write_cur is None:
                    attn_write_cur = _gdn_attn_write(
                        q_routed_cur, k_cur, v_act_cur, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur
                    )

            # Advance residual / block-routing state locally if more bGDN layers remain
            if l < last_bgdn_l:
                assert attn_write_cur is not None
                inj_a_step = ev._inject_post_attn(l, M, Tq_n)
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

    run_ctrl: Run | None = None

    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"

        # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), BFS split-batch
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

            def _try_unq_fb(batch: list[tuple[float, int, int]]) -> Listing | None:
                c = out.copy(layers={l}, copy_io=False)
                for _, h_u, j_u in batch:
                    _zero_k_unit(c.layers[l], h_u, j_u)
                    _cleanup_dead_kq(c.layers[l], h_u, preserve_rmsnorm_ballast=True)
                return c if _ok(ok_fn, c, start_site=site_a, edit_layer=l) else None

            def _commit_unq_fb(batch: list[tuple[float, int, int]], c: Listing) -> None:
                nonlocal out, ly, run_ctrl
                out = c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_ctrl = None

            _accept_split_batch(unq_list, _try_unq_fb, _commit_unq_fb)

        # 2. bGDN alpha / beta control pruning (RelP-ordered + BFS split-batch!)
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        need_ctrl = any(
            ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
            or (-20.0 < float(ly.dt_bias[h]) < 9.5)
            for h in live_hs
        )
        if live_hs and need_ctrl:
            if isinstance(ok_fn, _BoundOk):
                _, layer_ctrl_l = _get_layer_attn_cache(ok_fn, out, x, l, need_A=False)
            else:
                if run_ctrl is None:
                    run_ctrl = interpret(out, x)
                layer_ctrl_l = run_ctrl.layers[l]
            alpha_l = layer_ctrl_l.get("alpha")
            a_means = (
                _np32(alpha_l.float().mean(dim=(0, 1)))
                if alpha_l is not None
                else np.full(H, 0.5, dtype=np.float32)
            )
            g_abs_fb = (
                _np64((-alpha_l.float().clamp_min(1e-30).log()).mean(dim=(0, 1)))
                if alpha_l is not None
                else None
            )
            sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
            sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

            def _split_head_edits(items: list, apply_fn) -> None:
                nonlocal out, ly, run_ctrl
                if not items:
                    return

                def _try_batch(batch: list) -> Listing | None:
                    c = out.copy(layers={l}, copy_io=False)
                    for it in batch:
                        apply_fn(c.layers[l], it)
                    return c if _ok(ok_fn, c, start_site=site_a, edit_layer=l) else None

                def _commit_batch(batch: list, c: Listing) -> None:
                    nonlocal out, ly, run_ctrl
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_ctrl = None

                _accept_split_batch(items, _try_batch, _commit_batch)

            # 2a. Snap canonical fixed points: near-1 accumulators (`alpha=1`) & near-0 stateless (`alpha≈0`)
            a_edits: list[tuple[float, int, float]] = []
            for h in live_hs:
                am = float(a_means[h])
                sa = float(sc_a[h]) if sc_a is not None else float(h)
                if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                    a_edits.append((sa, h, -25.0))
                elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                    a_edits.append((sa, h, 10.0))
            a_edits.sort(key=lambda it: it[0])

            def _apply_a_snap(c_ly: Layer, it: tuple[float, int, float]) -> None:
                _, h_i, dtb = it
                c_ly.a_read[h_i] = 0.0
                c_ly.A_log[h_i] = np.float32(0.0)
                c_ly.dt_bias[h_i] = np.float32(dtb)

            _split_head_edits(a_edits, _apply_a_snap)

            # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately)
            rem_a = sorted(
                [h for h in live_hs if ly.a_read[h].any()],
                key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
            )

            def _apply_a_zero(c_ly: Layer, h_i: int) -> None:
                c_ly.a_read[h_i] = 0.0
                _fold_bgdn_const_alpha(c_ly, h_i)

            _split_head_edits(rem_a, _apply_a_zero)

            # 2b'. For heads where raw `a_read -> 0` (unchanged `dt_bias`) was rejected,
            # try mean-log-alpha folding (`A_log' = 0`, `softplus(dt_bias') = -mean(log(alpha))`)
            if g_abs_fb is not None:
                rem_a_fold_fb: list[tuple[int, float]] = []
                for h in rem_a:
                    if not ly.a_read[h].any():
                        continue
                    dtb_f = _dt_bias_for_g_abs(float(g_abs_fb[h]))
                    dtb_0 = _folded_bgdn_dt_bias(float(ly.A_log[h]), float(ly.dt_bias[h]))
                    if abs(dtb_f - dtb_0) >= 1e-4:
                        rem_a_fold_fb.append((h, dtb_f))
                if rem_a_fold_fb:
                    def _apply_a_fold_fb(c_ly: Layer, it: tuple[int, float]) -> None:
                        h_i, dtb_f = it
                        c_ly.a_read[h_i] = 0.0
                        c_ly.A_log[h_i] = np.float32(0.0)
                        c_ly.dt_bias[h_i] = np.float32(dtb_f)

                    _split_head_edits(rem_a_fold_fb, _apply_a_fold_fb)

            # 2c. `b_read -> 0` (`beta = 1`) for all live `b_read` heads ordered by ascending `scores["beta"]`
            b1_hs = sorted(
                [h for h in live_hs if ly.b_read[h].any()],
                key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
            )
            _split_head_edits(b1_hs, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0))

        # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv via `_drop_tail_adaptive`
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
                        if tap_sc_arr is not None:
                            sc_nz = tap_sc_arr[h, c_i, nz]
                            dom = int(nz[int(np.lexsort((-np.abs(row[nz]), -sc_nz))[0])])
                        else:
                            dom = int(nz[int(np.argmax(np.abs(row[nz])))])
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
                taps.sort(key=lambda it: it[0], reverse=True)
                n_t = len(taps)

                def _try_taps_fb(keep_m: np.ndarray) -> Listing | None:
                    drop_idx = np.flatnonzero(~keep_m)
                    if len(drop_idx) == 0:
                        return None
                    c = out.copy(layers={l}, copy_io=False)
                    c_ly = c.layers[l]
                    for idx_d in drop_idx.tolist():
                        _, attr, h, c_i, t_i = taps[idx_d]
                        getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                    return c if _ok(ok_fn, c, start_site=site_a, edit_layer=l) else None

                _, best_c = _drop_tail_adaptive(n_t, _try_taps_fb, min_keep=0)
                if best_c is not None:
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
    layer_frac_fn: Callable[[int], float] | None = None,
) -> Listing:
    """Mild mean-write absorption (mean ablation) when raw zero-ablation fails:
    prioritizes genuinely near-constant units by ascending coefficient of variation `sd / |mu|`
    (trying a batch of strictly constant `sd < 0.05 * |mu|` units and whole-head constant writes
    first!) before falling back to low-RelP units. Absorbs `delta_mean` into:
    (a) a vectorized nearly-constant surviving carrier in the same sublayer (O(1) suffix-only),
    (c) final-layer `reads[:, one_slot_out]` (site-constant output slot, Block AttnRes scaled & centered),
    (b) `val_bias` / live `pos` / `embed` (guarded by `_embed_bias_absorb_allowed`, Block AttnRes scaled).
    """
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    max_step_kl_base = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size
    eff_trials = max_trials_per_sublayer

    run: Run | None = None
    ro_w: np.ndarray | None = None
    one_slot_out: int | None = None
    nr_one_out: float = 0.0
    rms_out_mean: float = 0.0
    output_stats_valid: bool = False

    def _refresh_run_state(cur_lst: Listing) -> None:
        nonlocal run, ro_w, one_slot_out, nr_one_out, rms_out_mean, output_stats_valid
        run = _get_run(ok_fn, cur_lst, x, resid_site="output", cache_mode="resid_only")
        ro_w = None
        if use_br and run.br_banks and "output" in run.br_state:
            n_fin, cp = run.br_state["output"]
            banks_o = [run.br_banks[k] for k in range(n_fin)]
            if cp is not None:
                banks_o.append(cp)
            n_b = len(banks_o)
            if n_b >= 1:
                if cur_lst.readout_router is None or (
                    not cur_lst.readout_router[0].any() and not cur_lst.readout_router[1].any()
                ):
                    ro_w = np.full(n_b, 1.0 / n_b, dtype=np.float64)
                else:
                    q_r, b_r = cur_lst.readout_router
                    if len(b_r) == n_b:
                        dev_r = banks_o[0].device
                        q_t = torch.as_tensor(q_r, dtype=torch.float32, device=dev_r)
                        b_t = torch.as_tensor(b_r, dtype=torch.float32, device=dev_r)
                        T_min = min(bk.shape[1] for bk in banks_o)
                        sc_l = []
                        for ki, bk in enumerate(banks_o):
                            bks = bk[:, -1:] if (T_min == 1 and bk.shape[1] > 1) else bk
                            bkf = bks.float()
                            inv_rms = torch.rsqrt(bkf.square().mean(dim=-1) + EPS)
                            sc_l.append((bkf @ q_t) * inv_rms + b_t[ki])
                        ro_w = _np64(F.softmax(torch.stack(sc_l, dim=-1), dim=-1).reshape(-1, n_b).mean(dim=0))

        one_slot_out = None
        nr_one_out = 0.0
        rms_out_mean = 0.0
        if "output" in run.resid:
            nr_out = _norm_resid(run, "output")
            slot_info = _site_constant_slot(nr_out)
            if slot_info is not None:
                one_slot_out, nr_one_out = slot_info
                r_out = run.resid["output"].reshape(-1, d).float()
                rms_out_mean = float(torch.sqrt(r_out.square().mean(dim=-1) + EPS).mean().item())
        output_stats_valid = True

    def _ensure_output_stats(cur_lst: Listing) -> None:
        if not output_stats_valid:
            _refresh_run_state(cur_lst)

    if ev is None:
        _refresh_run_state(out)

    def _load_layer_attn(cur_lst: Listing, l_idx: int) -> dict[str, torch.Tensor]:
        nonlocal run
        if ev is not None:
            run, ac = _get_layer_attn_cache(ok_fn, cur_lst, x, l_idx, need_A=False)
            return ac
        assert run is not None
        return run.layers[l_idx] if l_idx < len(run.layers) else {}

    @torch.no_grad()
    def _load_mlp_stats(cur_lst: Listing, l_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        nonlocal run
        if M <= 0 or not cur_lst.layers[l_idx].mlp[:, 2].any():
            return None
        if ev is None:
            assert run is not None
            if l_idx >= len(run.layers):
                return None
            ly_r = run.layers[l_idx]
            if "mlp_mu" in ly_r and "mlp_sd" in ly_r:
                return _np32(ly_r["mlp_mu"]), _np32(ly_r["mlp_sd"])
            if "mlp" in ly_r:
                m_f = ly_r["mlp"].reshape(-1, M).float()
                return _np32(m_f.mean(dim=0)), _np32(m_f.std(dim=0, unbiased=False))
            return None
        site_m = f"L{l_idx} mlp"
        run = ev.ensure_run(cur_lst, resid_site=site_m, cache_mode="resid_only")
        if site_m not in run.resid:
            return None
        pl_l = ev.ensure_prep(cur_lst, logits_only=True).layers[l_idx]
        if not pl_l.mlp_alive or not pl_l.live_mlp or pl_l.W_mlp_gu_sub is None:
            return None
        r_m = run.resid[site_m]
        if r_m.device != ev.device or r_m.dtype != ev.dtype:
            r_m = r_m.to(device=ev.device, dtype=ev.dtype)
        nr_m = F.rms_norm(r_m, (d,), None, EPS)
        Ml = len(pl_l.live_mlp)
        nr_flat = nr_m.reshape(-1, d)
        n_tok = int(nr_flat.shape[0])
        W_gu_t = pl_l.W_mlp_gu_sub.T
        acc_dev = torch.device("cpu") if ev.device.type == "mps" else ev.device
        sum_x = torch.zeros(Ml, dtype=torch.float64, device=acc_dev)
        sum_x2 = torch.zeros(Ml, dtype=torch.float64, device=acc_dev)
        tok_chunk = max(256, 4_194_304 // max(1, Ml))
        for t0 in range(0, n_tok, tok_chunk):
            t1 = min(n_tok, t0 + tok_chunk)
            g_c, u_c = (nr_flat[t0:t1] @ W_gu_t).split(Ml, dim=-1)
            act_c = (F.silu(g_c) * u_c).float()
            if ev.device.type == "mps":
                sum_x += act_c.sum(dim=0).cpu().double()
                sum_x2 += act_c.square().sum(dim=0).cpu().double()
            else:
                sum_x += act_c.sum(dim=0, dtype=torch.float64)
                sum_x2 += act_c.square().sum(dim=0, dtype=torch.float64)
        inv_n = 1.0 / max(1, n_tok)
        mu_sub = sum_x * inv_n
        sd_sub = (sum_x2 * inv_n - mu_sub.square()).clamp_min(0.0).sqrt()
        m_mu_full = np.zeros(M, dtype=np.float32)
        m_sd_full = np.zeros(M, dtype=np.float32)
        idx_live = np.asarray(pl_l.live_mlp, dtype=np.intp)
        m_mu_full[idx_live] = mu_sub.float().cpu().numpy()
        m_sd_full[idx_live] = sd_sub.float().cpu().numpy()
        return m_mu_full, m_sd_full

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
        ok_use,
        *,
        comp_ratios: dict[int, float] | None = None,
        fallback_carrier: tuple | None = None,
    ) -> Listing | None:
        nonlocal output_stats_valid
        if float(np.linalg.norm(delta_mean)) < 1e-4:
            return None
        site = f"L{l_idx} {sub}"
        c_ly = base_drop.layers[l_idx]

        # Target (a): vectorized same-sublayer constant-open carrier (O(1) suffix-only)
        if sub == "attn" and _mixer_alive(c_ly) and ov_stats is not None:
            carrier = _find_ov_carrier(c_ly, ov_stats[0], ov_stats[1])
            if carrier is None and fallback_carrier is not None:
                ch_f, cu_f, cmu_f = fallback_carrier
                if c_ly.ov[ch_f, cu_f, 2].any() and abs(cmu_f) > 1e-3:
                    carrier = (ch_f, cu_f, cmu_f)
            if carrier is not None:
                ch, cu, cmu = carrier
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                ratio = float(comp_ratios.get(ch, 1.0)) if (c_ly.mixer == "bgdn" and comp_ratios is not None) else 1.0
                cand.layers[l_idx].ov[ch, cu, 2] = (
                    cand.layers[l_idx].ov[ch, cu, 2].astype(np.float64) + (delta_mean * ratio) / cmu
                ).astype(np.float32)
                if _ok(ok_use, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_use, cand, start_site=site, edit_layer=l_idx)
                    output_stats_valid = False
                    return cand

        if sub == "mlp" and M > 0 and c_ly.mlp[:, 2].any() and mlp_stats is not None:
            carrier_m = _find_mlp_carrier(c_ly, mlp_stats[0], mlp_stats[1])
            if carrier_m is None and fallback_carrier is not None:
                cu_f, cmu_f = fallback_carrier
                if c_ly.mlp[cu_f, 2].any() and abs(cmu_f) > 1e-3:
                    carrier_m = (cu_f, cmu_f)
            if carrier_m is not None:
                cu, cmu = carrier_m
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].mlp[cu, 2] = (
                    cand.layers[l_idx].mlp[cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_use, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_use, cand, start_site=site, edit_layer=l_idx)
                    output_stats_valid = False
                    return cand

        # Target (c) & Target (b): IO/readout absorption (only when `layer_set is None`)
        if layer_set is not None:
            return None

        # Target (c): final-layer readout `one_slot_out` logit-bias absorption (Block AttnRes scaled & centered)
        has_down = any(
            _mixer_alive(cur.layers[ll]) or (M > 0 and cur.layers[ll].mlp[:, 2].any())
            for ll in range(l_idx + 1, L)
        )
        if sub == "attn" and M > 0 and cur.layers[l_idx].mlp[:, 2].any():
            has_down = True
        if not has_down:
            _ensure_output_stats(cur)
        if not has_down and one_slot_out is not None and abs(nr_one_out) >= 0.05 and rms_out_mean > 1e-4:
            w_scale = 1.0
            if use_br and ro_w is not None:
                bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
                w_scale = float(ro_w[bank_idx])
            if w_scale > 1e-3:
                delta_scaled_f32 = ((delta_mean * w_scale) / rms_out_mean).astype(np.float32)
                d_logits = (delta_scaled_f32 @ cur.reads.T).astype(np.float64)
                is_scalar = (ev is not None and ev.scalar) or (isinstance(ok_use, _BoundOk) and ok_use.ev.scalar)
                if cur.out > 1 and not is_scalar:
                    d_logits = d_logits - d_logits.mean()
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.reads = base_drop.reads.copy()
                cand.reads[:, one_slot_out] = (
                    cand.reads[:, one_slot_out].astype(np.float64) + d_logits / nr_one_out
                ).astype(np.float32)
                if _ok(ok_use, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_use, cand, start_site=site, edit_layer=l_idx)
                    output_stats_valid = False
                    return cand

        # Target (b): constant input bias (`embed` if allowed by nnz/size guard, `val_bias`, or live `pos`)
        has_nontrivial_ro_router = (
            use_br
            and cur.readout_router is not None
            and bool(cur.readout_router[0].any() or cur.readout_router[1].any())
        )
        can_target_b = (
            (cur.vocab is not None and _embed_bias_absorb_allowed(cur.embed, delta_mean))
            or (cur.val_bias is not None)
            or (cur.pos_embed and cur.pos is not None and cur.pos.any())
        )
        if has_nontrivial_ro_router and can_target_b:
            _ensure_output_stats(cur)
        emb_scale = 1.0
        if has_nontrivial_ro_router and ro_w is not None and len(ro_w) >= 2:
            bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
            if ro_w[0] > 0.05:
                emb_scale = float(np.clip(ro_w[bank_idx] / ro_w[0], 0.25, 4.0))
        d_in = delta_mean * emb_scale
        if cur.vocab is not None and _embed_bias_absorb_allowed(cur.embed, d_in):
            cand = base_drop.copy(layers=set(), copy_io=False)
            cand.embed = (base_drop.embed.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_use, cand):
                _accept(ok_use, cand)
                output_stats_valid = False
                return cand
        elif cur.val_bias is not None:
            cand = base_drop.copy(layers=set(), copy_io=False)
            cand.val_bias = (base_drop.val_bias.astype(np.float64) + d_in).astype(np.float32)
            if _ok(ok_use, cand):
                _accept(ok_use, cand)
                output_stats_valid = False
                return cand
        elif cur.pos_embed and cur.pos is not None and cur.pos.any():
            cand = base_drop.copy(layers=set(), copy_io=False)
            cand.pos = (base_drop.pos.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_use, cand):
                _accept(ok_use, cand)
                output_stats_valid = False
                return cand
        return None

    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        ok_l = (
            ev.bind(float(layer_frac_fn(l)), max_step_kl=max_step_kl_base)
            if (layer_frac_fn is not None and ev is not None)
            else ok_fn
        )
        layer_changed = False

        # 1. Surviving OV heads & units (whole-head near-constant -> CV batch -> per-unit CV -> low-RelP)
        layer_attn_l: dict[str, torch.Tensor] | None = _load_layer_attn(out, l) if _mixer_alive(ly) else None
        if _mixer_alive(ly) and layer_attn_l is not None and "ov" in layer_attn_l:
            ov_f = layer_attn_l["ov"].reshape(-1, H * D).float()
            ov_mu = _np32(ov_f.mean(dim=0))
            ov_sd = _np32(ov_f.std(dim=0, unbiased=False))
            ov_dirty = False

            def _sync_ov_after_edit() -> bool:
                nonlocal layer_attn_l, ov_f, ov_mu, ov_sd, ov_dirty, layer_changed
                layer_attn_l = None
                if ev is None:
                    _refresh_run_state(out)
                    layer_changed = False
                ov_dirty = False
                if not _mixer_alive(out.layers[l]):
                    return False
                layer_attn_l = _load_layer_attn(out, l)
                if "ov" not in layer_attn_l:
                    return False
                ov_f = layer_attn_l["ov"].reshape(-1, H * D).float()
                ov_mu = _np32(ov_f.mean(dim=0))
                ov_sd = _np32(ov_f.std(dim=0, unbiased=False))
                return True

            def _try_ov_drop_and_absorb(
                drop_set: set[tuple[int, int]],
                delta_mean: np.ndarray,
                *,
                fallback_carrier: tuple[int, int, float] | None = None,
            ) -> Listing | None:
                if ly.mixer == "btga":
                    c_d = out.copy(layers={l}, copy_io=False)
                    for h_d, u_d in drop_set:
                        _zero_ov_unit(c_d.layers[l], h_d, u_d)
                    for h_d in {h_i for h_i, _ in drop_set}:
                        if not _head_alive(c_d.layers[l], h_d):
                            _zero_head(c_d.layers[l], h_d)
                    return _try_absorb_candidate(
                        out,
                        c_d,
                        l,
                        "attn",
                        delta_mean,
                        (ov_mu, ov_sd),
                        None,
                        ok_l,
                        fallback_carrier=fallback_carrier,
                    )
                keep_ov = {
                    (hh, uu)
                    for hh in range(H)
                    for uu in range(D)
                    if (hh, uu) not in drop_set
                    and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                }
                assert layer_attn_l is not None
                run_o_l = Run(layers=[layer_attn_l if idx_l == l else {} for idx_l in range(L)])
                comp_ratios = _bgdn_ov_comp_ratios(out, run_o_l, l, keep_ov)
                c_comp = _prune_bgdn_ov_layer(out, run_o_l, l, keep_ov, compensate=True)
                acc = _try_absorb_candidate(
                    out,
                    c_comp,
                    l,
                    "attn",
                    delta_mean,
                    (ov_mu, ov_sd),
                    None,
                    ok_l,
                    comp_ratios=comp_ratios,
                    fallback_carrier=fallback_carrier,
                )
                if acc is not None:
                    return acc
                if any(abs(r_h - 1.0) > 1e-6 for r_h in comp_ratios.values()):
                    c_raw = _prune_bgdn_ov_layer(out, run_o_l, l, keep_ov, compensate=False)
                    return _try_absorb_candidate(
                        out,
                        c_raw,
                        l,
                        "attn",
                        delta_mean,
                        (ov_mu, ov_sd),
                        None,
                        ok_l,
                        comp_ratios=comp_ratios,
                        fallback_carrier=fallback_carrier,
                    )
                return None

            def _head_covs_np() -> np.ndarray:
                n_tok = max(1, int(ov_f.shape[0]))
                ov_3d = ov_f.reshape(n_tok, H, D)
                a_c = (ov_3d - ov_3d.mean(dim=0, keepdim=True)).permute(1, 0, 2)  # [H, n_tok, D]
                cov_h = torch.bmm(a_c.transpose(1, 2), a_c) * (1.0 / n_tok)       # [H, D, D]
                return _np64(cov_h)

            # 1a. Whole-head near-constant write absorption on any multi-unit head via [D, D] Gram algebra
            cov_h_np: np.ndarray | None = None
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    continue
                ov_h = [u for u in range(D) if out.layers[l].ov[h, u, 2].any()]
                if len(ov_h) < 2:
                    continue
                if cov_h_np is None:
                    cov_h_np = _head_covs_np()
                W_h = out.layers[l].ov[h, ov_h, 2].astype(np.float64)
                G_w = W_h @ W_h.T
                mu_h = ov_mu[h * D : (h + 1) * D][ov_h].astype(np.float64)
                cov_sub = cov_h_np[h][np.ix_(ov_h, ov_h)]
                wh_mu_n = math.sqrt(max(0.0, float(mu_h @ G_w @ mu_h)))
                wh_sd_n = math.sqrt(max(0.0, float(np.sum(cov_sub * G_w))))
                if wh_mu_n > 1e-3 and wh_sd_n < 0.10 * wh_mu_n:
                    wh_mu = mu_h @ W_h
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_head(c_drop.layers[l], h)
                    accepted = _try_absorb_candidate(
                        out, c_drop, l, "attn", wh_mu, (ov_mu, ov_sd), None, ok_l
                    )
                    if accepted is not None:
                        out = accepted
                        layer_changed = True
                        ov_dirty = True
                        cov_h_np = None
                        if not _sync_ov_after_edit():
                            break

            # 1b. Batch-try strictly near-constant OV units (`sd < 0.05 * |mu|`) first
            if _mixer_alive(out.layers[l]) and layer_attn_l is not None and "ov" in layer_attn_l:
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
                    accepted = _try_ov_drop_and_absorb(drop_set, delta_tot)
                    if accepted is None:
                        # Dropping all near-constant units may have eliminated the only carrier;
                        # retry keeping `const_ov[0]` as carrier and absorbing `const_ov[1:]` into it.
                        _, h0, u0 = const_ov[0]
                        drop_set_1 = {(h, u) for _, h, u in const_ov[1:]}
                        delta_tot_1 = sum(
                            float(ov_mu[h * D + u]) * out.layers[l].ov[h, u, 2].astype(np.float64)
                            for _, h, u in const_ov[1:]
                        )
                        accepted = _try_ov_drop_and_absorb(
                            drop_set_1,
                            delta_tot_1,
                            fallback_carrier=(h0, u0, float(ov_mu[h0 * D + u0])),
                        )
                    if accepted is not None:
                        out = accepted
                        layer_changed = True
                        ov_dirty = True

            # Refresh `run`, `ov_mu`, `ov_sd`, and readout stats before Step 1c whenever Step 1a/1b modified `out`
            if ov_dirty:
                _sync_ov_after_edit()

            # 1c. Per-unit trials: near-constant CV (`sd < 0.25 * |mu|`) first, then low-RelP fallback
            if _mixer_alive(out.layers[l]) and layer_attn_l is not None and "ov" in layer_attn_l:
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
                cv_ov_limit = max(32, eff_trials)
                for phase_units in (
                    [(h, u) for _, h, u in cv_ov[:cv_ov_limit]],
                    [(h, u) for _, h, u in relp_ov[:eff_trials]],
                ):
                    if not _mixer_alive(out.layers[l]) or layer_attn_l is None or "ov" not in layer_attn_l:
                        break
                    misses = 0
                    for h, u in phase_units:
                        if not out.layers[l].ov[h, u, 2].any():
                            continue
                        mu_act = float(ov_mu[h * D + u])
                        delta_mu = mu_act * out.layers[l].ov[h, u, 2].astype(np.float64)
                        if float(np.linalg.norm(delta_mu)) < 1e-4:
                            continue
                        accepted = _try_ov_drop_and_absorb({(h, u)}, delta_mu)
                        if accepted is not None:
                            io_changed = (
                                accepted.reads is not out.reads
                                or accepted.embed is not out.embed
                                or accepted.val_bias is not out.val_bias
                                or accepted.pos is not out.pos
                            )
                            out = accepted
                            layer_changed = True
                            misses = 0
                            # Refresh immediately on bgdn (prevents stale `run`/`ratio` double-scaling!)
                            # or whenever IO/readout changed.
                            if ly.mixer == "bgdn" or io_changed:
                                if not _sync_ov_after_edit():
                                    break
                        else:
                            misses += 1
                            if misses >= max_consecutive_misses:
                                break
            del ov_f
        layer_attn_l = None

        if ev is None and layer_changed:
            _refresh_run_state(out)
            layer_changed = False

        # 2. Surviving MLP units (CV batch -> per-unit CV -> low-RelP fallback)
        mlp_stats_l = _load_mlp_stats(out, l) if (M > 0 and out.layers[l].mlp[:, 2].any()) else None
        if mlp_stats_l is not None:
            m_mu, m_sd = mlp_stats_l

            const_m = [
                (float(m_sd[u]) / (abs(float(m_mu[u])) + 1e-6), u)
                for u in range(M)
                if out.layers[l].mlp[u, 2].any()
                and abs(float(m_mu[u])) > 1e-3
                and float(m_sd[u]) < 0.05 * abs(float(m_mu[u]))
            ]
            if len(const_m) >= 2:
                const_m.sort(key=lambda it: it[0])
                delta_tot_m = sum(
                    float(m_mu[u]) * out.layers[l].mlp[u, 2].astype(np.float64)
                    for _, u in const_m
                )
                c_bm = out.copy(layers={l}, copy_io=False)
                for _, u in const_m:
                    c_bm.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_bm, l, "mlp", delta_tot_m, None, (m_mu, m_sd), ok_l)
                if accepted is None:
                    # Dropping all near-constant units may have eliminated the only carrier;
                    # retry keeping `const_m[0]` as carrier and absorbing `const_m[1:]` into it.
                    _, u0 = const_m[0]
                    delta_tot_m1 = sum(
                        float(m_mu[u]) * out.layers[l].mlp[u, 2].astype(np.float64)
                        for _, u in const_m[1:]
                    )
                    c_bm1 = out.copy(layers={l}, copy_io=False)
                    for _, u in const_m[1:]:
                        c_bm1.layers[l].mlp[u] = 0.0
                    accepted = _try_absorb_candidate(
                        out,
                        c_bm1,
                        l,
                        "mlp",
                        delta_tot_m1,
                        None,
                        (m_mu, m_sd),
                        ok_l,
                        fallback_carrier=(u0, float(m_mu[u0])),
                    )
                if accepted is not None:
                    out = accepted
                    if ev is None:
                        _refresh_run_state(out)
                        layer_changed = False
                    else:
                        layer_changed = True
                    mlp_stats_l = _load_mlp_stats(out, l)
                    if mlp_stats_l is not None:
                        m_mu, m_sd = mlp_stats_l

            if mlp_stats_l is not None and out.layers[l].mlp[:, 2].any():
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
                cv_m_limit = max(32, eff_trials)
                for phase_m in (
                    [u for _, u in cv_m[:cv_m_limit]],
                    [u for _, u in relp_m[:eff_trials]],
                ):
                    if mlp_stats_l is None or not out.layers[l].mlp[:, 2].any():
                        break
                    misses = 0
                    for u in phase_m:
                        if not out.layers[l].mlp[u, 2].any():
                            continue
                        mu_act = float(m_mu[u])
                        delta_mu = mu_act * out.layers[l].mlp[u, 2].astype(np.float64)
                        if float(np.linalg.norm(delta_mu)) < 1e-4:
                            continue
                        c_drop = out.copy(layers={l}, copy_io=False)
                        c_drop.layers[l].mlp[u] = 0.0
                        accepted = _try_absorb_candidate(out, c_drop, l, "mlp", delta_mu, None, (m_mu, m_sd), ok_l)
                        if accepted is not None:
                            io_changed = (
                                accepted.reads is not out.reads
                                or accepted.embed is not out.embed
                                or accepted.val_bias is not out.val_bias
                                or accepted.pos is not out.pos
                            )
                            out = accepted
                            layer_changed = True
                            misses = 0
                            if io_changed:
                                if ev is None:
                                    _refresh_run_state(out)
                                    layer_changed = False
                                mlp_stats_l = _load_mlp_stats(out, l)
                                if mlp_stats_l is None or not out.layers[l].mlp[:, 2].any():
                                    break
                                m_mu, m_sd = mlp_stats_l
                        else:
                            misses += 1
                            if misses >= max_consecutive_misses:
                                break

        if ev is None and layer_changed and l + 1 < L:
            _refresh_run_state(out)

    return out

