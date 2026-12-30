"""Stage 2a coarse dropping and Stage 2b RelP-ordered unit bisection dropping."""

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

from .bgdn_drop import _drop_units_with_mean_absorb, _prune_bgdn_controls_and_convs
from .eval import (
    _BoundOk,
    _FastEval,
    _accept,
    _bisect_step_tol,
    _drop_tail_adaptive,
    _get_run,
    _init_resid_0,
    _layer_attn_cache,
    _np32,
    _np64,
    _ok,
    _route_br_sublayer,
    _silu_f32,
    _step_attn_sublayer,
    _step_skipped_layer_resid,
    _to_like,
)
from .gauge import (
    _cleanup_dead_kq,
    _embed_bias_absorb_allowed,
    _eye_row,
    _head_alive,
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

def _stage_coarse_drop(
    lst: Listing,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    layer_set: set[int] | None = None,
    seq_len: int | None = None,
) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform bTGA heads, constant-QK bGDN heads, and dead heads."""
    out = lst
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    low_prec_2a = (ev is not None) and (ev.dtype in (torch.bfloat16, torch.float16))
    frac_c = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_c = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0

    if layer_set is None and out.pos_embed and out.pos is not None:
        T_cal = min(
            int(out.pos.shape[0]),
            int(seq_len) if seq_len is not None else (int(ev.x.shape[1]) if ev is not None else int(out.pos.shape[0])),
        )
        if T_cal > 0 and out.pos[:T_cal].any():
            c = out.copy(layers=(), copy_io=False)
            c.pos = out.pos.copy()
            c.pos[:T_cal] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)
            elif out.vocab is not None:
                # Constant positional bias on a discrete task folds cleanly into token embeddings
                pos_view = out.pos[:T_cal]
                pos_mu = pos_view.astype(np.float64).mean(axis=0, keepdims=True)
                if _embed_bias_absorb_allowed(out.embed, pos_mu[0]):
                    c = out.copy(layers=(), copy_io=False)
                    c.embed = (out.embed.astype(np.float64) + pos_mu).astype(np.float32)
                    c.pos = out.pos.copy()
                    c.pos[:T_cal] = 0.0
                    if _ok(ok_fn, c):
                        out = c
                        _accept(ok_fn, out)
            if out.pos[:T_cal].any():
                # Fold exact 0-KL median positional offset into `embed` when the nnz/size guard allows,
                # exposing zero rows in `pos[:T_cal]` (e.g. BOS/EOS-only models) before per-position pruning.
                if out.vocab is not None:
                    pos_view = out.pos[:T_cal]
                    pos_med = np.median(pos_view.astype(np.float64), axis=0, keepdims=True)
                    if np.abs(pos_med).max() > 1e-6 and _embed_bias_absorb_allowed(out.embed, pos_med[0]):
                        c_med = out.copy(layers=(), copy_io=False)
                        c_med.embed = (out.embed.astype(np.float64) + pos_med).astype(np.float32)
                        c_med.pos = out.pos.copy()
                        c_med_view = (pos_view.astype(np.float64) - pos_med).astype(np.float32)
                        c_med_view[np.abs(c_med_view) < 1e-6] = 0.0
                        c_med.pos[:T_cal] = c_med_view
                        if (
                            float(np.square(c_med_view.astype(np.float64)).sum())
                            < 0.99 * float(np.square(pos_view.astype(np.float64)).sum())
                            and _ok(ok_fn, c_med)
                        ):
                            out = c_med
                            _accept(ok_fn, out)
                # Per-position pruning in descending norm order via `_drop_tail_adaptive` so a single
                # small-norm load-bearing position at the tail never blocks dropping other dead positions.
                live_p = np.flatnonzero(out.pos[:T_cal].any(axis=-1))
                if len(live_p) > 1:
                    p_nrm = np.linalg.norm(out.pos[live_p].astype(np.float64), axis=-1)
                    ord_p = live_p[np.argsort(-p_nrm, kind="stable")]

                    def _try_pos_mask(keep_m: np.ndarray) -> Listing | None:
                        # All-zero `pos[:T_cal]` was already tried above; never waste an eval on `not keep_m.any()`.
                        if not keep_m.any():
                            return None
                        drop_p = ord_p[~keep_m]
                        if len(drop_p) == 0:
                            return None
                        c_p = out.copy(layers=(), copy_io=False)
                        c_p.pos = out.pos.copy()
                        c_p.pos[drop_p] = 0.0
                        return c_p if _ok(ok_fn, c_p) else None

                    _, best_p = _drop_tail_adaptive(len(ord_p), _try_pos_mask, min_keep=0)
                    if best_p is not None:
                        out = best_p
                        _accept(ok_fn, out)

    if layer_set is None and out.val_bias is not None and out.val_bias.any():
        c = out.copy(layers=(), copy_io=False)
        c.val_bias = np.zeros_like(out.val_bias)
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
        ev._last_ok = None
        if ev.cur_prep is not None:
            ev.cur_prep = ev.cur_prep.with_layer(l_idx, new_out.layers[l_idx], new_out, part=part, logits_only=True)
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    run_2a: Run | None = None
    if sublayers:
        sublayers.sort(key=lambda t: (-t[0], t[1], 0 if t[2] == "attn" else 1))

        def _try_sub_mask(keep_m: np.ndarray):
            nonlocal run_2a
            drop_idx = np.flatnonzero(~keep_m)
            if len(drop_idx) == 0:
                return None
            dropped = [(sublayers[i][1], sublayers[i][2]) for i in drop_idx.tolist()]
            if len(dropped) == 1 and ev is not None:
                l_only, kind_only = dropped[0]
                site_only = f"L{l_only} {kind_only}"
                if run_2a is None:
                    run_2a = ev.ensure_run(out, cache_mode="writes_only")
                w_key = "mlp write" if kind_only == "mlp" else "attn write"
                if w_key in run_2a.layers[l_only]:
                    w_sub = run_2a.layers[l_only][w_key]
                    if use_br:
                        next_site, br_cand = br_state_with_delta(out, run_2a, site_only, -w_sub)
                        ok_s, res_s = ev.check_from_br(
                            br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    else:
                        next_site = (
                            f"L{l_only} mlp"
                            if (kind_only == "attn" and M > 0)
                            else (f"L{l_only + 1} attn" if l_only + 1 < L else "output")
                        )
                        at_l = (
                            slice(-1, None)
                            if (kind_only == "attn" and out.readout == "last" and l_only == L - 1)
                            else slice(None)
                        )
                        r_next = run_2a.resid[site_only][:, at_l] if kind_only == "attn" else run_2a.resid[site_only]
                        inj_s = (
                            ev._inject_post_attn(l_only, M, int(r_next.shape[1]))
                            if kind_only == "attn"
                            else ev._inject_at(l_only, kind_only, int(r_next.shape[1]))
                        )
                        if inj_s is not None:
                            r_next = r_next + inj_s
                        ok_s, res_s = ev.check_from_resid(
                            r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    if ok_s:
                        return ("fast", l_only, kind_only, res_s, ev._last_metrics, site_only)
                    return None
            l_set = {l_i for l_i, _ in dropped}
            min_l, min_kind = min(dropped, key=lambda lk: (lk[0], 0 if lk[1] == "attn" else 1))
            site_p = f"L{min_l} {min_kind}"
            c_p = out.copy(layers=l_set, copy_io=False)
            ed_map: dict[int, str] = {}
            for l_i, k_i in dropped:
                _zero_sub(c_p, l_i, k_i)
                prev_k = ed_map.get(l_i)
                ed_map[l_i] = k_i if (prev_k is None or prev_k == k_i) else "both"
            single_part_edit = len(l_set) == 1 and ed_map[min_l] != "both"
            ed_kw = {"edit_layer": min_l} if single_part_edit else {"edit_layers": ed_map}
            if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                return ("full", c_p, site_p, (min_l if single_part_edit else None))
            return None

        _, best_sub_res = _drop_tail_adaptive(len(sublayers), _try_sub_mask, min_keep=0)
        if best_sub_res is not None:
            if best_sub_res[0] == "fast":
                _, l_only, kind_only, res_s, met_s, site_only = best_sub_res
                c = out.copy(layers={l_only}, copy_io=False)
                _zero_sub(c, l_only, kind_only)
                if low_prec_2a:
                    if _ok(ok_fn, c, start_site=site_only, edit_layer=l_only):
                        out = c
                        _accept(ok_fn, out, start_site=site_only, edit_layer=l_only)
                        run_2a = None
                else:
                    out = c
                    _accept_fast_2a(out, res_s, met_s, l_only, site_only, kind_only)
                    run_2a = None
            else:
                _, c_p, site_p, edit_l_p = best_sub_res
                out = c_p
                _accept(ok_fn, out, start_site=site_p, edit_layer=edit_l_p)
                run_2a = None

    # Multi-layer cancelling-pair check on surviving sublayers (adjacent AND non-adjacent):
    # detects anti-correlated write pairs `cos(w_i, w_j) < -0.5` (including high-RelP pairs!)
    # capped at top 32 most negative pairs, with adjacent-pair fallback when run writes are unavailable.
    surv: list[tuple[int, str, float]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _mixer_alive(ly):
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and ly.mlp.any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        cand_pairs: list[tuple[float, tuple[int, str], tuple[int, str]]] = []
        if ev is not None and run_2a is None:
            run_2a = ev.ensure_run(out, cache_mode="writes_only")
        writes_avail = run_2a is not None and all(
            ("mlp write" if k == "mlp" else "attn write") in run_2a.layers[l]
            for l, k, _ in surv
        )
        if writes_avail:
            assert run_2a is not None
            ws = [run_2a.layers[l]["mlp write" if k == "mlp" else "attn write"] for l, k, _ in surv]
            S_n = len(ws)
            full_idx = [i for i, w in enumerate(ws) if w.shape[1] > 1]
            last_idx = [i for i, w in enumerate(ws) if w.shape[1] == 1]
            if not full_idx:
                full_idx = last_idx
                last_idx = []
            if len(full_idx) >= 2:
                w0 = ws[full_idx[0]]
                n_rows = int(w0.shape[0] * w0.shape[1])
                d_w = int(w0.shape[2])
                row_chunk = max(256, 2097152 // max(1, len(full_idx) * d_w))
                G = torch.zeros((len(full_idx), len(full_idx)), dtype=torch.float32, device=w0.device)
                flats = [ws[i].reshape(n_rows, d_w) for i in full_idx]
                for r0 in range(0, n_rows, row_chunk):
                    r1 = min(n_rows, r0 + row_chunk)
                    X_c = torch.stack([f[r0:r1].reshape(-1).float() for f in flats], dim=0)
                    G += X_c @ X_c.T
                G_np = G.cpu().numpy()
                norms = np.sqrt(np.maximum(np.diag(G_np), 0.0))
                for a in range(len(full_idx)):
                    if norms[a] <= 1e-12:
                        continue
                    for b in range(a + 1, len(full_idx)):
                        if norms[b] <= 1e-12:
                            continue
                        cos_ab = float(G_np[a, b] / (norms[a] * norms[b]))
                        if cos_ab < -0.5:
                            rel_cancel = 1.0 + 2.0 * float(G_np[a, b]) / float(G_np[a, a] + G_np[b, b])
                            ia, ib = full_idx[a], full_idx[b]
                            cand_pairs.append((rel_cancel, (surv[ia][0], surv[ia][1]), (surv[ib][0], surv[ib][1])))
            if last_idx:
                X_last = torch.stack([ws[i][:, -1:].reshape(-1).float() for i in range(S_n)], dim=0)
                G_last = (X_last @ X_last.T).cpu().numpy()
                n_last = np.sqrt(np.maximum(np.diag(G_last), 0.0))
                last_set = set(last_idx)
                for i in range(S_n):
                    if n_last[i] <= 1e-12:
                        continue
                    for j in range(i + 1, S_n):
                        if (i not in last_set and j not in last_set) or n_last[j] <= 1e-12:
                            continue
                        cos_ij = float(G_last[i, j] / (n_last[i] * n_last[j]))
                        if cos_ij < -0.5:
                            rel_cancel = 1.0 + 2.0 * float(G_last[i, j]) / float(G_last[i, i] + G_last[j, j])
                            cand_pairs.append((rel_cancel, (surv[i][0], surv[i][1]), (surv[j][0], surv[j][1])))
            cand_pairs.sort(key=lambda t: t[0])
            cand_pairs = cand_pairs[:32]
        else:
            for i in range(len(surv) - 1):
                l1, k1, s1 = surv[i]
                l2, k2, s2 = surv[i + 1]
                cand_pairs.append((s1 + s2, (l1, k1), (l2, k2)))
            cand_pairs.sort(key=lambda t: t[0])
            cand_pairs = cand_pairs[:32]

        for _, (l1, k1), (l2, k2) in cand_pairs:
            if l1 > l2 or (l1 == l2 and k1 == "mlp" and k2 == "attn"):
                l1, k1, l2, k2 = l2, k2, l1, k1
            ly1, ly2 = out.layers[l1], out.layers[l2]
            if (
                (k1 == "mlp" and not ly1.mlp.any())
                or (k1 == "attn" and not _mixer_alive(ly1))
                or (k2 == "mlp" and not ly2.mlp.any())
                or (k2 == "attn" and not _mixer_alive(ly2))
            ):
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

    # Try uniform heads on bTGA layers (all Q/K dropped, B = I, gamma = 1) via scale-agnostic `_drop_tail_adaptive`
    qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "btga" and (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    if qk_heads:
        qk_heads.sort(key=lambda t: (-t[0], t[1], t[2]))

        def _try_unif_mask(keep_m: np.ndarray) -> tuple[Listing, str, int | None] | None:
            drop_idx = np.flatnonzero(~keep_m)
            if len(drop_idx) == 0:
                return None
            l_set = {qk_heads[i][1] for i in drop_idx.tolist()}
            min_l = min(l_set)
            site_p = f"L{min_l} attn"
            c_p = out.copy(layers=l_set, copy_io=False)
            for i in drop_idx.tolist():
                _, l_i, h_i = qk_heads[i]
                _zero_btga_qk(c_p.layers[l_i], h_i)
            ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
            if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                return c_p, site_p, (min_l if len(l_set) == 1 else None)
            return None

        _, best_u_res = _drop_tail_adaptive(len(qk_heads), _try_unif_mask, min_keep=0)
        if best_u_res is not None:
            out, site_u, edit_l_u = best_u_res
            _accept(ok_fn, out, start_site=site_u, edit_layer=edit_l_u)
            run_2a = None

    # Try constant-QK / uniform-recurrence head collapse on bGDN layers (exact bGDN analogue of
    # uniform bTGA heads: collapses entire Q/K/q_conv/k_conv/B_h to 1-channel site-constant pair!)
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
        layer_qk_sum: dict[int, float] = {}
        for sc_h, l_i, _ in bgdn_qk_heads:
            layer_qk_sum[l_i] = layer_qk_sum.get(l_i, 0.0) + sc_h
        bgdn_qk_heads.sort(key=lambda t: (layer_qk_sum[t[1]], t[1], t[0], t[2]))
        bgdn_layer_cache: dict[int, tuple] = {}
        if ev.cur_run is not None and ev.cur_cache_mode != "resid_only":
            for ld_old in ev.cur_run.layers:
                ld_old.clear()
            ev.cur_layer_valid_upto = -1
            ev.cur_cache_mode = "resid_only"
        for _, l, h in bgdn_qk_heads:
            if not _head_alive(out.layers[l], h):
                continue
            site = f"L{l} attn"
            next_site_l = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
            need_site_l = next_site_l if use_br else site
            if (
                run_2a is None
                or ev.cur_resid_valid_upto < ev.order[need_site_l]
                or need_site_l not in run_2a.resid
            ):
                run_2a = ev.ensure_run(out, resid_site=need_site_l, cache_mode="resid_only")
                bgdn_layer_cache.clear()
            elif l not in bgdn_layer_cache:
                bgdn_layer_cache.clear()
            ly_l = out.layers[l]
            D_l = ly_l.head_dim
            is_last_l = out.readout == "last" and l == L - 1
            at_l = slice(-1, None) if is_last_l else slice(None)
            if l not in bgdn_layer_cache:
                pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                lh = list(pl_l.live_heads)
                h_to_hi = {hh: idx for idx, hh in enumerate(lh)}
                r_a_2a = run_2a.resid[site]
                if r_a_2a.device != ev.device or r_a_2a.dtype != ev.dtype:
                    r_a_2a = r_a_2a.to(device=ev.device, dtype=ev.dtype)
                nr_a_2a = F.rms_norm(r_a_2a, (out.d,), None, EPS)
                site_slot = _site_constant_slot(nr_a_2a)
                if site_slot is None:
                    bgdn_layer_cache[l] = (None,)
                else:
                    one_s_l, nr_one_l = site_slot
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
                    # Scale-agnostic rank-1 dominance lambda_max(Q^T Q) / tr(Q^T Q) (handles antipodal Q/K!)
                    q_mat = q_full_l[:, at_l].float().permute(2, 0, 1, 3).reshape(Hl, B_n * Tq_n, D_l)
                    Gq = torch.bmm(q_mat.transpose(1, 2), q_mat)
                    Gq_ev = Gq.cpu() if Gq.device.type == "mps" else Gq
                    ev_q = torch.linalg.eigvalsh(Gq_ev)[:, -1]
                    tr_q = Gq_ev.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(EPS)
                    q_r1_l = _np32(ev_q / tr_q)
                    k_mat = k_full_l.float().permute(2, 0, 1, 3).reshape(Hl, B_n * T_n, D_l)
                    Gk = torch.bmm(k_mat.transpose(1, 2), k_mat)
                    Gk_ev = Gk.cpu() if Gk.device.type == "mps" else Gk
                    ev_k = torch.linalg.eigvalsh(Gk_ev)[:, -1]
                    tr_k = Gk_ev.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(EPS)
                    k_r1_l = _np32(ev_k / tr_k)
                    if bool(((q_r1_l >= 0.5) & (k_r1_l >= 0.5)).any()):
                        ac_2a = _layer_attn_cache(out, pl_l, l, r_a_2a, need_A=False)
                        ov_2a_l = ac_2a["ov"]
                        aw_2a_l = ac_2a["attn write"]
                        del ac_2a
                    else:
                        ov_2a_l = None
                        aw_2a_l = None
                    bgdn_layer_cache[l] = (
                        pl_l, h_to_hi, r_a_2a, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l,
                        q_r1_l, k_r1_l, one_s_l, nr_one_l, ov_2a_l, aw_2a_l,
                    )
            cached_l = bgdn_layer_cache[l]
            if cached_l[0] is None:
                continue
            (
                pl_l, h_to_hi, r_a_2a, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l,
                q_r1_l, k_r1_l, one_s_l, nr_one_l, ov_2a_l, aw_2a_l,
            ) = cached_l
            if h not in h_to_hi:
                continue
            hi = h_to_hi[h]
            if float(q_r1_l[hi]) < 0.5 or float(k_r1_l[hi]) < 0.5:
                continue
            assert ov_2a_l is not None and aw_2a_l is not None
            sgn_one = 1.0 if nr_one_l >= 0.0 else -1.0
            B_n, T_n = nr_a_2a.shape[0], nr_a_2a.shape[1]
            Tq_n = 1 if is_last_l else T_n
            ov_h = ov_2a_l[:, :, h] if ov_2a_l.ndim == 4 else ov_2a_l[:, :, h * D_l : (h + 1) * D_l]
            Wo_h = pl_l.Wo_sub[hi * D_l : (hi + 1) * D_l]
            write_old_h = ov_h @ Wo_h

            q_pre_0 = nr_a_2a[..., one_s_l] * (4.0 * sgn_one)
            q_act_0 = F.silu(q_pre_0.float() if nr_a_2a.dtype in (torch.bfloat16, torch.float16) else q_pre_0)
            q_u_0 = l2norm(q_act_0.unsqueeze(-1), EPS).squeeze(-1).to(nr_a_2a.dtype)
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
                    q_1.transpose(1, 2),
                    k_1.transpose(1, 2),
                    v_1.transpose(1, 2),
                    None,
                    beta_1,
                    scale=D_l**-0.5,
                    decay_h=decay_1,
                    b_logits=raw_b_1,
                    raw_decay=raw_a_1,
                    A_log=A_log_1,
                    dt_bias=dt_b_1,
                    last_only=is_last_l,
                )
            o_1 = F.rms_norm(out_raw_1, (D_l,), None, EPS).to(nr_a_2a.dtype)[:, :, 0]
            write_new_h = (sig_g_l[:, :, hi] * o_1) @ Wo_h

            for w_sign in (1.0, -1.0):
                delta_w = (write_new_h if w_sign > 0.0 else -write_new_h) - write_old_h
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site, delta_w)
                    ok_h, res_h = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                    r_next = r_a_2a[:, at_l] + (aw_2a_l + delta_w)
                    inj_a = ev._inject_post_attn(l, M, int(r_next.shape[1]))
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
                    c_ly.q[h, 0, one_s_l] = np.float32(sgn_one)
                    c_ly.k[h, 0, one_s_l] = np.float32(sgn_one)
                    c_ly.q_conv[h, 0, -1] = np.float32(4.0)
                    c_ly.k_conv[h, 0, -1] = np.float32(4.0)
                    if w_sign < 0.0:
                        c_ly.ov[h, :, 2] = (-c_ly.ov[h, :, 2].astype(np.float64)).astype(np.float32)
                    if low_prec_2a:
                        if not _ok(ok_fn, c, start_site=site, edit_layer=l):
                            continue
                        out = c
                        _accept(ok_fn, out, start_site=site, edit_layer=l)
                    else:
                        out = c
                        _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                    run_2a = None
                    bgdn_layer_cache.clear()
                    break
        bgdn_layer_cache.clear()

    # Drop dead heads (both bTGA and bGDN) via scale-agnostic `_drop_tail_adaptive`
    live_heads = [
        (float(scores["ov"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h)
    ]
    if live_heads:
        live_heads.sort(key=lambda t: (-t[0], t[1], t[2]))
        dead_layer_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def _try_dead_mask(keep_m: np.ndarray):
            nonlocal run_2a
            drop_idx = np.flatnonzero(~keep_m)
            if len(drop_idx) == 0:
                return None
            dropped = [(live_heads[i][1], live_heads[i][2]) for i in drop_idx.tolist()]
            l_set = {l_i for l_i, _ in dropped}
            if len(l_set) == 1 and ev is not None:
                l_only = next(iter(l_set))
                site_l = f"L{l_only} attn"
                next_site_l = f"L{l_only} mlp" if M > 0 else (f"L{l_only + 1} attn" if l_only + 1 < L else "output")
                need_site_l = next_site_l if use_br else site_l
                if (
                    run_2a is None
                    or ev.cur_resid_valid_upto < ev.order[need_site_l]
                    or need_site_l not in run_2a.resid
                ):
                    run_2a = ev.ensure_run(out, resid_site=need_site_l, cache_mode="resid_only")
                    dead_layer_cache.clear()
                prep_l = ev.ensure_prep(out, logits_only=True).layers[l_only]
                if l_only not in dead_layer_cache:
                    dead_layer_cache.clear()
                    r_a_l = run_2a.resid[site_l]
                    if r_a_l.device != ev.device or r_a_l.dtype != ev.dtype:
                        r_a_l = r_a_l.to(device=ev.device, dtype=ev.dtype)
                    ac_l = _layer_attn_cache(out, prep_l, l_only, r_a_l, need_A=False)
                    dead_layer_cache[l_only] = (r_a_l, ac_l["ov"], ac_l["attn write"])
                    del ac_l
                r_a_l, ov_l, aw_l = dead_layer_cache[l_only]
                ly_l = out.layers[l_only]
                D_l = ly_l.head_dim
                lh_map = {hh: idx for idx, hh in enumerate(prep_l.live_heads)} if prep_l.Wo is None else None
                write_drop: torch.Tensor | None = None
                for _, h_i in dropped:
                    ov_h = ov_l[:, :, h_i] if ov_l.ndim == 4 else ov_l[:, :, h_i * D_l : (h_i + 1) * D_l]
                    if prep_l.Wo is not None:
                        Wo_h = prep_l.Wo[h_i * D_l : (h_i + 1) * D_l]
                    elif (
                        lh_map is not None
                        and h_i in lh_map
                        and prep_l.Wo_sub is not None
                        and (ly_l.mixer == "bgdn" or len(prep_l.live_ov_cols) == D_l)
                    ):
                        hi_s = lh_map[h_i]
                        Wo_h = prep_l.Wo_sub[hi_s * D_l : (hi_s + 1) * D_l]
                    else:
                        Wo_h = _to_like(ly_l.ov[h_i, :, 2], ov_h)
                    wh = ov_h @ Wo_h
                    write_drop = wh if write_drop is None else (write_drop + wh)
                assert write_drop is not None
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site_l, -write_drop)
                    ok_h, res_h = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    at_l = slice(-1, None) if (out.readout == "last" and l_only == L - 1) else slice(None)
                    r_next = r_a_l[:, at_l] + (aw_l - write_drop)
                    inj_a = ev._inject_post_attn(l_only, M, int(r_next.shape[1]))
                    if inj_a is not None:
                        r_next = r_next + inj_a
                    ok_h, res_h = ev.check_from_resid(
                        r_next, next_site_l, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_h:
                    return ("fast", l_only, [h_i for _, h_i in dropped], res_h, ev._last_metrics, site_l)
                return None
            min_l = min(l_set)
            site_p = f"L{min_l} attn"
            c_p = out.copy(layers=l_set, copy_io=False)
            for l_i, h_i in dropped:
                _zero_head(c_p.layers[l_i], h_i)
            ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
            if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                return ("full", c_p, site_p, (min_l if len(l_set) == 1 else None))
            return None

        _, best_dh_res = _drop_tail_adaptive(len(live_heads), _try_dead_mask, min_keep=0)
        dead_layer_cache.clear()
        if best_dh_res is not None:
            if best_dh_res[0] == "fast":
                _, l_only, drop_hs, res_h, met_h, site_l = best_dh_res
                c = out.copy(layers={l_only}, copy_io=False)
                for h_i in drop_hs:
                    _zero_head(c.layers[l_only], h_i)
                if low_prec_2a:
                    if _ok(ok_fn, c, start_site=site_l, edit_layer=l_only):
                        out = c
                        _accept(ok_fn, out, start_site=site_l, edit_layer=l_only)
                        run_2a = None
                else:
                    out = c
                    _accept_fast_2a(out, res_h, met_h, l_only, site_l, "attn")
                    run_2a = None
            else:
                _, c_p, site_p, edit_l_p = best_dh_res
                out = c_p
                _accept(ok_fn, out, start_site=site_p, edit_layer=edit_l_p)
                run_2a = None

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
    layer_frac_fn: Callable[[int], float] | None = None,
) -> Listing:
    """Stage 2b: Per-sublayer RelP adaptive tail dropping (bottom-up: attn K/Q/`B_h`/OV, then MLP).

    Walks `L0 -> L(L-1)` so pruned early units clean the residual stream before later layers
    are tested. When backed by `_FastEval` (for both standard and block-routed listings), steps
    `(r_cur, br_banks, br_partial)` forward locally one sublayer at a time on GPU (zero `O(L^2)`
    `ensure_run` suffix refreshes!), pools K/Q/`B_h` across all live heads in layer `l` into
    batched SDPA / bGDN WY launches, avoids `Layer.copy()` inside bisection loops, and uses
    scale-agnostic `_drop_tail_adaptive` across all unit pools.
    """
    _ = probe_last  # retained for backwards compatibility
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    if L == 0:
        return out
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    low_prec = (ev is not None) and (ev.dtype in (torch.bfloat16, torch.float16))
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_base = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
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
        ev._last_ok = None

    def _flush_dirty_prep(cur_lst: Listing) -> None:
        assert ev is not None
        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, cur_lst, logits_only=True)
            ev._io_ref = ev._io_only_ref(cur_lst, ev.cur_prep)
            dirty_parts.clear()

    def _verify_and_accept_fast(
        cand: Listing,
        res_t: torch.Tensor,
        met: tuple[float, float | None, float | None],
        l_idx: int,
        site: str,
        part: str,
        *,
        frac_use: float,
        mark_dirty: bool = True,
        r_init: torch.Tensor | None = None,
        br_init: tuple[list[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> bool:
        """Accept a Stage 2b fast-path candidate; under BF16/FP16 (`low_prec`), verify `cand`
        against exact `interpret` via `ev.check(...)` first so rounding drift can never commit
        an out-of-budget listing."""
        assert ev is not None
        if low_prec:
            _flush_dirty_prep(out)
            if not ev.check(
                cand,
                frac=frac_use,
                start_site=site,
                edit_layer=l_idx,
                max_step_kl=max_step_kl_base,
                r_init=r_init,
                br_init=br_init,
            ):
                return False
            ev.set_current(cand, start_site=site, edit_layer=l_idx)
            _note_edit(site)
            return True
        _record_fast_state(cand, res_t, met)
        if mark_dirty:
            _mark_dirty(l_idx, part)
        _note_edit(site)
        return True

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
        layer_frac = float(layer_frac_fn(l)) if (layer_frac_fn is not None and ev is not None) else frac
        ok_l = (
            ev.bind(layer_frac, max_step_kl=max_step_kl_base)
            if (layer_frac_fn is not None and ev is not None)
            else ok_fn
        )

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
            inj_a_l = ev._inject_post_attn(l, M, Tq_n)
            r_init_a = None if use_br else r_a
            br_init_a = (br_banks_cur, None if opens else br_partial_cur) if use_br else None

            def _eval_attn_write(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_l is None else (cand_aw + inj_a_l)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(
                            ([*br_banks_cur, cand_cp], None), next_site_a, frac=layer_frac, max_step_kl=max_step_kl_base
                        )
                    return ev.check_from_br(
                        (br_banks_cur, cand_cp), next_site_a, frac=layer_frac, max_step_kl=max_step_kl_base
                    )
                return ev.check_from_resid(
                    r_a[:, at_l] + aw_eff, next_site_a, frac=layer_frac, max_step_kl=max_step_kl_base
                )

            if not _mixer_alive(out.layers[l]):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            else:
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                inv_sqrt_d = 1.0 / math.sqrt(D)
                gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype

                if not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l] and "ov" in run_cur.layers[l]:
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

                    k_ch_e = _np64(k_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    q_ch_e = _np64(q_silu_all.float().square().mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]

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
                                (
                                    (r_a.device.type == "cuda" and r_a.dtype in (torch.bfloat16, torch.float16))
                                    or (r_a.device.type == "mps" and r_a.dtype == torch.float32)
                                )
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
                        q_tot_e_k = (q_ch_e * q_any_k).sum(axis=-1)  # [Hl]

                        def _try_btga_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_any_k, kl_try, ly.B[lh], ly.gamma[lh])
                            kept_ke = (k_ch_e * kl_c).sum(axis=-1)
                            kept_qe = (q_ch_e * ql_c).sum(axis=-1)
                            ck = np.sqrt((kept_ke + EPS) / (k_tot_e + EPS))
                            cq = np.sqrt((kept_qe + EPS) / (q_tot_e_k + EPS))
                            ratios = cq * ck
                            changed_h = (
                                ((kl_c != k_any_k).any(axis=-1) | (ql_c != q_any_k).any(axis=-1))
                                & ql_c.any(axis=-1)
                                & kl_c.any(axis=-1)
                            )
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

                        def _try_btga_k_keep(keep_m: np.ndarray):
                            kl_try = np.zeros((Hl, D), dtype=bool)
                            if keep_m.any():
                                kl_try[ord_kh[keep_m], ord_ku[keep_m]] = True
                            return _try_btga_k_mask(kl_try)

                        _, best_k = _drop_tail_adaptive(n_k, _try_btga_k_keep, min_keep=0)
                        if best_k is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_k
                            cand_k = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            if _verify_and_accept_fast(
                                cand_k,
                                lg_l,
                                met_l,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                mark_dirty=False,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_k
                                for hi, h in enumerate(lh):
                                    head_acts_btga[h] = act_l[:, :, hi]
                                attn_write_cur = aw_l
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
                        k_tot_e_q = (k_ch_e * k_any_q).sum(axis=-1)

                        def _try_btga_q_mask(ql_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(ql_try, k_any_q, ly.B[lh], ly.gamma[lh])
                            kept_qe = (q_ch_e * ql_c).sum(axis=-1)
                            kept_ke = (k_ch_e * kl_c).sum(axis=-1)
                            cq = np.sqrt((kept_qe + EPS) / (q_tot_e + EPS))
                            ck = np.sqrt((kept_ke + EPS) / (k_tot_e_q + EPS))
                            ratios = cq * ck
                            changed_h = (
                                ((ql_c != q_any_q).any(axis=-1) | (kl_c != k_any_q).any(axis=-1))
                                & ql_c.any(axis=-1)
                                & kl_c.any(axis=-1)
                            )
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

                        def _try_btga_q_keep(keep_m: np.ndarray):
                            ql_try = np.zeros((Hl, D), dtype=bool)
                            if keep_m.any():
                                ql_try[ord_qh[keep_m], ord_qu[keep_m]] = True
                            return _try_btga_q_mask(ql_try)

                        _, best_q = _drop_tail_adaptive(n_q, _try_btga_q_keep, min_keep=0)
                        if best_q is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_q
                            cand_q = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            if _verify_and_accept_fast(
                                cand_q,
                                lg_l,
                                met_l,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                mark_dirty=False,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_q
                                for hi, h in enumerate(lh):
                                    head_acts_btga[h] = act_l[:, :, hi]
                                attn_write_cur = aw_l
                                kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bTGA heads (sole-wire ballast weighted!)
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

                        def _try_btga_b_keep(keep_m: np.ndarray):
                            drop_m = ~keep_m
                            return _try_btga_b_pool(ord_bh[drop_m], ord_bi[drop_m], ord_bj[drop_m])

                        _, best_b = _drop_tail_adaptive(n_b, _try_btga_b_keep, min_keep=0)
                        if best_b is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_b
                            cand_b = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            if _verify_and_accept_fast(
                                cand_b,
                                lg_l,
                                met_l,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                mark_dirty=False,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_b
                                for hi, h in enumerate(lh):
                                    head_acts_btga[h] = act_l[:, :, hi]
                                attn_write_cur = aw_l
                                kqb_changed = True
                    del v_all, sig_g_all, q_silu_all, k_silu_all, Wo_all, _eval_btga_layer
                elif Hl > 0:  # bgdn: per-layer batched conv/SiLU/decay + query-independent WY cache across all Hl heads
                    HlD = Hl * D
                    all_lin = nr_a @ pl_l.W_all_sub.T
                    qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    qkv_pre = _causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub)
                    # Keep float32 through BOTH SiLU and l2norm under BF16/FP16 to match `fused_qkv_conv_silu_l2norm`.
                    qkv_conv_out = F.silu(qkv_pre.float() if low_prec else qkv_pre)
                    del qkv_pre
                    raw_a_all = raw_a_all.clone()
                    raw_b_all = raw_b_all.clone()
                    del all_lin, qkv_lin
                    q_act_full, k_act_all, v_act_raw = (
                        t.reshape(B_n, T_n, Hl, D) for t in qkv_conv_out.split(HlD, dim=-1)
                    )
                    q_act_all = q_act_full[:, at_l]  # [B, Tq, Hl, D] (float32 when low_prec)
                    v_act_all = v_act_raw.to(r_a.dtype) if v_act_raw.dtype != r_a.dtype else v_act_raw
                    del v_act_raw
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
                        q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), q_act_all).view(1, 1, Hl, D)
                        k_a = k_act_all if kl_all.all() else k_act_all * _to_like(kl_all.astype(np.float32), k_act_all).view(1, 1, Hl, D)
                        q_u = l2norm(q_a, EPS).to(r_a.dtype)
                        k_u = l2norm(k_a, EPS).to(r_a.dtype)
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
                                q_routed.transpose(1, 2),
                                k_u.transpose(1, 2),
                                v_h4_all,
                                None,
                                beta_all,
                                scale=inv_sqrt_d,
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

                        def _try_bgdn_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_any_k, kl_try, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_k_layer(ql_c, kl_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_bgdn_k_keep(keep_m: np.ndarray):
                            kl_try = pinned_k.copy()
                            if keep_m.any():
                                kl_try[ord_kh[keep_m], ord_ku[keep_m]] = True
                            return _try_bgdn_k_mask(kl_try)

                        _, best_k = _drop_tail_adaptive(n_k, _try_bgdn_k_keep, min_keep=0)
                        if best_k is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_k
                            cand_k = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            if _verify_and_accept_fast(
                                cand_k,
                                lg_l,
                                met_l,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                mark_dirty=False,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_k
                                for hi, h in enumerate(lh):
                                    head_out_raw_bgdn[h] = or_l[:, :, hi]
                                attn_write_cur = aw_l
                                kqb_changed = True

                    # Precompute query-independent WY chunk cache ONLY when Q or B dropping has candidates!
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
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
                    wire_m_init = (ly.B[lh] != 0.0) & q_any_q[:, :, None] & k_any_q[:, None, :]
                    has_b_drop = bool((wire_m_init.sum(axis=(-2, -1)) > 1).any())

                    wy_cache_all = None
                    if len(qh_nz) > 0 or has_b_drop:
                        kl_final = k_any_q & kc_any_all
                        k_u_final = l2norm(
                            k_act_all if kl_final.all() else k_act_all * _to_like(kl_final.astype(np.float32), k_act_all).view(1, 1, Hl, D),
                            EPS,
                        ).to(r_a.dtype).transpose(1, 2)  # [B, Hl, T, D]
                        wy_cache_all = gdn_wy_precompute(k_u_final, v_h4_all, decay_all, beta_all, last_only=is_last_only)
                        del k_u_final

                        def _eval_bgdn_qb_layer(
                            ql_all: np.ndarray, B_all: np.ndarray
                        ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                            q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), q_act_all).view(1, 1, Hl, D)
                            q_u = l2norm(q_a, EPS).to(r_a.dtype)
                            q_r = torch.matmul(q_u.transpose(1, 2), _to_like(B_all, q_u)) * inv_sqrt_d
                            out_raw_all = gdn_wy_query(q_r, wy_cache_all, last_only=is_last_only)
                            o_all = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                            aw = (sig_g_all * o_all).reshape(B_n, Tq_n, HlD) @ Wo_all
                            ok_l, lg_l = _eval_attn_write(aw)
                            return ok_l, out_raw_all, aw, lg_l, ev._last_metrics

                        # 2b. Pooled Q units across all live bGDN heads (pin top-1 live Q per head -> lo=1 invariant)
                        if len(qh_nz) > 0:
                            q_sc = scores["q"][l, np.asarray(lh)[qh_nz], qu_nz]
                            q_perm = np.argsort(-q_sc, kind="stable")
                            ord_qh, ord_qu = qh_nz[q_perm], qu_nz[q_perm]
                            n_q = len(ord_qh)

                            def _try_bgdn_q_mask(ql_try: np.ndarray):
                                ql_c, kl_c, B_c = _cleanup_bgdn_all(ql_try, k_any_q, ly.B[lh])
                                ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                                return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                            def _try_bgdn_q_keep(keep_m: np.ndarray):
                                ql_try = pinned_q.copy()
                                if keep_m.any():
                                    ql_try[ord_qh[keep_m], ord_qu[keep_m]] = True
                                return _try_bgdn_q_mask(ql_try)

                            _, best_q = _drop_tail_adaptive(n_q, _try_bgdn_q_keep, min_keep=0)
                            if best_q is not None:
                                ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_q
                                cand_q = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                                if _verify_and_accept_fast(
                                    cand_q,
                                    lg_l,
                                    met_l,
                                    l,
                                    site_a,
                                    "attn",
                                    frac_use=layer_frac,
                                    mark_dirty=False,
                                    r_init=r_init_a,
                                    br_init=br_init_a,
                                ):
                                    out = cand_q
                                    for hi, h in enumerate(lh):
                                        head_out_raw_bgdn[h] = or_l[:, :, hi]
                                    attn_write_cur = aw_l
                                    kqb_changed = True

                        # 2c. Pooled B_h[i, j] wires across all live bGDN heads (sole-wire ballast weighted!)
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

                            def _try_bgdn_b_pool(drop_h: np.ndarray, drop_i: np.ndarray, drop_j: np.ndarray):
                                B_try = ly.B[lh].copy()
                                B_try[drop_h, drop_i, drop_j] = 0.0
                                ql_c, kl_c, B_c = _cleanup_bgdn_all(q_live_b, k_live_b, B_try)
                                ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                                return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                            def _try_bgdn_b_keep(keep_m: np.ndarray):
                                drop_m = ~keep_m
                                return _try_bgdn_b_pool(ord_bh[drop_m], ord_bi[drop_m], ord_bj[drop_m])

                            _, best_b = _drop_tail_adaptive(n_b, _try_bgdn_b_keep, min_keep=0)
                            if best_b is not None:
                                ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_b
                                cand_b = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                                if _verify_and_accept_fast(
                                    cand_b,
                                    lg_l,
                                    met_l,
                                    l,
                                    site_a,
                                    "attn",
                                    frac_use=layer_frac,
                                    mark_dirty=False,
                                    r_init=r_init_a,
                                    br_init=br_init_a,
                                ):
                                    out = cand_b
                                    for hi, h in enumerate(lh):
                                        head_out_raw_bgdn[h] = or_l[:, :, hi]
                                    attn_write_cur = aw_l
                                    kqb_changed = True
                        del _eval_bgdn_qb_layer

                    # Ensure we have final out_raw for all live heads for zero-recurrence OV bisection below
                    if any(head_out_raw_bgdn[h] is None for h in lh):
                        ly = out.layers[l]
                        ql_f = ly.q[lh].any(axis=-1) & ly.q_conv[lh].any(axis=-1)
                        q_u_f = l2norm(
                            q_act_all if ql_f.all() else q_act_all * _to_like(ql_f.astype(np.float32), q_act_all).view(1, 1, Hl, D),
                            EPS,
                        ).to(r_a.dtype)
                        if wy_cache_all is not None:
                            q_r_f = torch.matmul(q_u_f.transpose(1, 2), _to_like(ly.B[lh], q_u_f)) * inv_sqrt_d
                            or_all_f = gdn_wy_query(q_r_f, wy_cache_all, last_only=is_last_only)
                        else:
                            kl_f = ly.k[lh].any(axis=-1) & ly.k_conv[lh].any(axis=-1)
                            k_u_f = l2norm(
                                k_act_all if kl_f.all() else k_act_all * _to_like(kl_f.astype(np.float32), k_act_all).view(1, 1, Hl, D),
                                EPS,
                            ).to(r_a.dtype)
                            q_routed_f = torch.einsum("bthd,hde->bthe", q_u_f, _to_like(ly.B[lh], q_u_f))
                            if use_fla_k:
                                or_all_f, _ = fla_gdn_recurrence(
                                    q=q_routed_f,
                                    k=k_u_f,
                                    v=v_act_all,
                                    scale=inv_sqrt_d,
                                    b_logits=raw_b_all,
                                    raw_decay=raw_a_all,
                                    A_log=pl_l.A_log_sub,
                                    dt_bias=pl_l.dt_bias_sub,
                                    output_final_state=False,
                                )
                            else:
                                or_all_f, _ = gdn_recurrence(
                                    q_routed_f.transpose(1, 2),
                                    k_u_f.transpose(1, 2),
                                    v_h4_all,
                                    None,
                                    beta_all,
                                    scale=inv_sqrt_d,
                                    decay_h=decay_all,
                                    b_logits=raw_b_all,
                                    raw_decay=raw_a_all,
                                    A_log=pl_l.A_log_sub,
                                    dt_bias=pl_l.dt_bias_sub,
                                    last_only=is_last_only,
                                )
                        for hi, h in enumerate(lh):
                            head_out_raw_bgdn[h] = or_all_f[:, :, hi]

                    del (
                        wy_cache_all,
                        qkv_conv_out,
                        q_act_full,
                        q_act_all,
                        k_act_all,
                        v_act_all,
                        v_h4_all,
                        raw_a_all,
                        raw_b_all,
                        decay_all,
                        beta_all,
                        sig_g_all,
                        Wo_all,
                        _eval_bgdn_k_layer,
                    )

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
                        attn_write_orig = attn_write_cur

                        def _try_btga_ov_keep(keep_m: np.ndarray):
                            if not keep_m.any():
                                aw_o = r_a.new_zeros(B_n, Tq_n, d)
                            else:
                                idx_k = np.flatnonzero(keep_m)
                                n_keep = len(idx_k)
                                n_drop = n_ov - n_keep
                                if n_drop == 0:
                                    aw_o = attn_write_orig
                                elif n_drop < n_keep:
                                    idx_d = np.flatnonzero(~keep_m)
                                    if idx_d[0] + n_drop == n_ov:
                                        aw_o = attn_write_orig - (
                                            act_ov_ord[..., int(idx_d[0]) :] @ Wo_ord[int(idx_d[0]) :]
                                        )
                                    else:
                                        aw_o = attn_write_orig - (act_ov_ord[..., idx_d] @ Wo_ord[idx_d])
                                elif n_keep == int(idx_k[-1]) + 1:
                                    aw_o = act_ov_ord[..., :n_keep] @ Wo_ord[:n_keep]
                                else:
                                    aw_o = act_ov_ord[..., idx_k] @ Wo_ord[idx_k]
                            ok_o, lg_o = _eval_attn_write(aw_o)
                            return (lg_o, aw_o, ev._last_metrics) if ok_o else None

                        best_ov_mask, best_ov_res = _drop_tail_adaptive(n_ov, _try_btga_ov_keep, min_keep=0)
                        if best_ov_mask is not None and best_ov_res is not None:
                            best_ov_lg, cur_aw_ov, best_ov_met = best_ov_res
                            keep_set = {order_ov[i] for i in np.flatnonzero(best_ov_mask).tolist()}
                            cand_ov = _prune_bgdn_ov_layer(out, Run(), l, keep_set, compensate=False)
                            if _verify_and_accept_fast(
                                cand_ov,
                                best_ov_lg,
                                best_ov_met,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_ov
                                attn_write_cur = cur_aw_ov
                                attn_changed = True
                                kqb_changed = False
                        del act_parts, act_ov_l, Wo_l, act_ov_ord, Wo_ord, attn_write_orig, _try_btga_ov_keep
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
                        o_sq_mean_ch_np = _np64(o_norm_l.float().square().mean(dim=(0, 1)) * (1.0 / D))  # [H, D] on CPU
                        o_sq_tot_h_np = (o_sq_mean_ch_np * ov_live_m).sum(axis=-1)              # [H] on CPU
                        Wo_hd = _to_like(ly.ov[:, :, 2], r_a)                                   # [H, D, d]
                        Wo_hd_src = (
                            torch.as_tensor(np.ascontiguousarray(ly.ov[:, :, 2]), dtype=torch.float32, device=r_a.device)
                            if low_prec
                            else Wo_hd
                        )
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
                            km_t_r = km_t if km_t.dtype == r_a.dtype else km_t.to(r_a.dtype)
                            act_base = sig_g_l * o_m * km_t_r  # [B, Tq, H, D]
                            dropped_h = (ov_live_m & (~eff_keep)).any(axis=-1) & head_surv
                            if dropped_h.any():
                                kept_e_h_np = (o_sq_mean_ch_np * (ov_live_m & eff_keep)).sum(axis=-1)
                                ratio_h_np = np.sqrt((kept_e_h_np + EPS) / (o_sq_tot_h_np + EPS))
                                scale_h_np = np.where(dropped_h, ratio_h_np, 1.0)
                                scale_h_t = torch.as_tensor(
                                    scale_h_np,
                                    dtype=(torch.float32 if low_prec else r_a.dtype),
                                    device=r_a.device,
                                )
                                # Pre-scale `Wo_eff` before `@` so BF16/FP16 matmul matches `_prune_bgdn_ov_layer`.
                                Wo_eff = (Wo_hd_src * scale_h_t.view(H, 1, 1)).to(r_a.dtype)
                                aw_comp = act_base.reshape(B_n, Tq_n, H * D) @ Wo_eff.reshape(H * D, d)
                                ok_c, lg_c = _eval_attn_write(aw_comp)
                                if ok_c:
                                    return True, True, lg_c, aw_comp, ev._last_metrics
                                if float(np.abs(ratio_h_np[dropped_h] - 1.0).max()) < 1e-3:
                                    return False, False, None, None, None
                            aw_raw = act_base.reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                            ok_r, lg_r = _eval_attn_write(aw_raw)
                            return ok_r, False, lg_r, aw_raw, ev._last_metrics

                        def _try_bgdn_ov_keep(keep_m: np.ndarray):
                            km_hd = np.zeros((H, D), dtype=bool)
                            if keep_m.any():
                                km_hd[order_ov_h[keep_m], order_ov_u[keep_m]] = True
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov_mask(km_hd)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                return (km_hd, comp_o, lg_o, aw_o, met_o)
                            return None

                        _, best_gov_res = _drop_tail_adaptive(n_ov, _try_bgdn_ov_keep, min_keep=0)
                        if best_gov_res is not None:
                            cur_keep_m, best_gov_comp, best_gov_lg, best_gov_aw, best_gov_met = best_gov_res
                            kh_f, ku_f = np.nonzero(cur_keep_m)
                            keep_set = set(zip(kh_f.tolist(), ku_f.tolist()))
                            run_fake = Run(layers=[{"o": o_norm_l} if idx_l == l else {} for idx_l in range(L)])
                            cand_gov = _prune_bgdn_ov_layer(out, run_fake, l, keep_set, compensate=best_gov_comp)
                            if _verify_and_accept_fast(
                                cand_gov,
                                best_gov_lg,
                                best_gov_met,
                                l,
                                site_a,
                                "attn",
                                frac_use=layer_frac,
                                r_init=r_init_a,
                                br_init=br_init_a,
                            ):
                                out = cand_gov
                                attn_write_cur = best_gov_aw
                                attn_changed = True
                                kqb_changed = False
                        del out_raw_l, sig_g_l, o_norm_l, Wo_hd, Wo_hd_src, _try_bgdn_ov_mask, _try_bgdn_ov_keep

                head_acts_btga.clear()
                head_out_raw_bgdn.clear()
                head_sig_g_bgdn.clear()
                ov_by_h.clear()
                del nr_a

                if kqb_changed:
                    attn_changed = True
                    if not low_prec:
                        _mark_dirty(l, "attn")

                if attn_changed:
                    dirty_resid = True
                    if low_prec:
                        pl_a_ex = ev.ensure_prep(out, logits_only=True).layers[l]
                        if not _mixer_alive(out.layers[l]) or not pl_a_ex.mixer_alive:
                            attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
                        else:
                            nr_a_ex = F.rms_norm(r_a, (d,), None, EPS)
                            _, attn_write_cur = _step_attn_sublayer(out.layers[l], pl_a_ex, r_a, nr_a_ex, out, l)
                            del nr_a_ex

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
                min_keep_k = 0 if ly.mixer == "btga" else 1
                if len(alive_k) > min_keep_k:
                    order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                    comps = (True, False) if ly.mixer == "btga" else (False,)

                    def _try_k_fb(keep_m: np.ndarray) -> Listing | None:
                        if int(keep_m.sum()) < min_keep_k:
                            return None
                        keep_u = [order_k[i] for i in np.flatnonzero(keep_m).tolist()]
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, keep_u, compensate=comp, nr_a=nr_a)
                            if _ok(ok_l, cand, start_site=site_a, edit_layer=l):
                                return cand
                        return None

                    _, best_cand = _drop_tail_adaptive(len(order_k), _try_k_fb, min_keep=min_keep_k)
                    if best_cand is not None:
                        out = best_cand
                        _accept(ok_l, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2b. Q units
                ly = out.layers[l]
                alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                min_keep_q = 0 if ly.mixer == "btga" else 1
                if len(alive_q) > min_keep_q:
                    order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                    comps = (True, False) if ly.mixer == "btga" else (False,)

                    def _try_q_fb(keep_m: np.ndarray) -> Listing | None:
                        if int(keep_m.sum()) < min_keep_q:
                            return None
                        keep_u = [order_q[i] for i in np.flatnonzero(keep_m).tolist()]
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, keep_u, compensate=comp, nr_a=nr_a)
                            if _ok(ok_l, cand, start_site=site_a, edit_layer=l):
                                return cand
                        return None

                    _, best_cand = _drop_tail_adaptive(len(order_q), _try_q_fb, min_keep=min_keep_q)
                    if best_cand is not None:
                        out = best_cand
                        _accept(ok_l, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2c. Individual B_h[i, j] wires (sole-wire ballast weighted!)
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
                    min_keep_b = 0 if ly.mixer == "btga" else 1
                    n_q_before = int(q_live_b.sum())
                    n_k_before = int(k_live_b.sum())
                    qs_sq_b = ks_sq_b = None
                    if ly.mixer == "btga" and nr_a is not None:
                        qs_sq_b = F.silu(nr_a[:, at_l] @ _to_like(ly.q[h], nr_a).T).float().square()
                        ks_sq_b = F.silu(nr_a @ _to_like(ly.k[h], nr_a).T).float().square()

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
                                    if _ok(ok_l, c_comp, start_site=site_a, edit_layer=l):
                                        return c_comp
                        if _ok(ok_l, c_raw, start_site=site_a, edit_layer=l):
                            return c_raw
                        return None

                    def _try_b_fb(keep_m: np.ndarray) -> Listing | None:
                        if int(keep_m.sum()) < min_keep_b:
                            return None
                        drop_m = ~keep_m
                        return _try_b_drop(ord_bi[drop_m], ord_bj[drop_m])

                    _, best_cand = _drop_tail_adaptive(n_b, _try_b_fb, min_keep=min_keep_b)
                    if best_cand is not None:
                        out = best_cand
                        _accept(ok_l, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

            # 3. OV units across layer l (fallback)
            ly = out.layers[l]
            if ly.ov.any() or (ly.mixer == "bgdn" and ly.v_conv.any()):
                run_ov = _get_run(ok_l, out, x) if (ly.mixer == "bgdn" and kqb_changed) else run_cur
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                oh_nz, ou_nz = np.nonzero(ov_live_m)
                ov_perm = np.argsort(-scores["ov"][l, oh_nz, ou_nz], kind="stable")
                order_ov = list(zip(oh_nz[ov_perm].tolist(), ou_nz[ov_perm].tolist()))
                ov_comps = (True, False) if ly.mixer == "bgdn" else (False,)

                def _try_ov_fb(keep_m: np.ndarray) -> Listing | None:
                    keep_set = {order_ov[i] for i in np.flatnonzero(keep_m).tolist()}
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_l, cand, start_site=site_a, edit_layer=l):
                            return cand
                    return None

                _, best_cand = _drop_tail_adaptive(len(order_ov), _try_ov_fb, min_keep=0)
                if best_cand is not None:
                    out = best_cand
                    _accept(ok_l, out, start_site=site_a, edit_layer=l)
                    attn_changed = True

            # Fallback refresh only when not backed by _FastEval
            if attn_changed and ((M > 0 and out.layers[l].mlp.any()) or l + 1 < L):
                run_cur = _get_run(ok_l, out, x)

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
                    Wd_ord = _to_like(ly.mlp[order, 2], r_m)
                    if not dirty_resid and run_cur is not None and "mlp" in run_cur.layers[l]:
                        act_ord = run_cur.layers[l]["mlp"][..., order]
                        mlp_write_orig = run_cur.layers[l]["mlp write"]
                    else:
                        nr_m = F.rms_norm(r_m, (d,), None, EPS)
                        W_gu_ord = _to_like(np.concatenate([ly.mlp[order, 0], ly.mlp[order, 1]], axis=0), r_m)
                        g_m, u_m = (nr_m @ W_gu_ord.T).split(n_m, dim=-1)
                        act_ord = F.silu(g_m) * u_m
                        del nr_m, W_gu_ord, g_m, u_m
                        mlp_write_orig = act_ord @ Wd_ord

                    def _eval_mlp_write(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                        mw_eff = cand_mw if inj_m_l is None else (cand_mw + inj_m_l)
                        if use_br:
                            assert br_partial_cur is not None
                            cand_cp = br_partial_cur + mw_eff
                            if closes_l:
                                return ev.check_from_br(
                                    ([*br_banks_cur, cand_cp], None), next_site_m, frac=layer_frac, max_step_kl=max_step_kl_base
                                )
                            return ev.check_from_br(
                                (br_banks_cur, cand_cp), next_site_m, frac=layer_frac, max_step_kl=max_step_kl_base
                            )
                        return ev.check_from_resid(
                            r_m + mw_eff, next_site_m, frac=layer_frac, max_step_kl=max_step_kl_base
                        )

                    def _try_mlp_keep(keep_m: np.ndarray):
                        if not keep_m.any():
                            mw_c = r_m.new_zeros(r_m.shape)
                        else:
                            idx_k = np.flatnonzero(keep_m)
                            n_keep = len(idx_k)
                            n_drop = n_m - n_keep
                            if n_drop == 0:
                                mw_c = mlp_write_orig
                            elif n_drop < n_keep:
                                idx_d = np.flatnonzero(~keep_m)
                                if idx_d[0] + n_drop == n_m:
                                    mw_c = mlp_write_orig - (
                                        act_ord[..., int(idx_d[0]) :] @ Wd_ord[int(idx_d[0]) :]
                                    )
                                else:
                                    mw_c = mlp_write_orig - (act_ord[..., idx_d] @ Wd_ord[idx_d])
                            elif n_keep == int(idx_k[-1]) + 1:
                                mw_c = act_ord[..., :n_keep] @ Wd_ord[:n_keep]
                            else:
                                mw_c = act_ord[..., idx_k] @ Wd_ord[idx_k]
                        ok_m, lg_m = _eval_mlp_write(mw_c)
                        return (lg_m, mw_c, ev._last_metrics) if ok_m else None

                    best_m_mask, best_m_res = _drop_tail_adaptive(n_m, _try_mlp_keep, min_keep=0)
                    if best_m_mask is not None and best_m_res is not None:
                        best_lg_m, cur_mw, best_met_m = best_m_res
                        drop_m_u = [order[i] for i in np.flatnonzero(~best_m_mask).tolist()]
                        cand_m = out.copy(layers={l}, copy_io=False)
                        cand_m.layers[l].mlp[drop_m_u] = 0.0
                        if _verify_and_accept_fast(
                            cand_m,
                            best_lg_m,
                            best_met_m,
                            l,
                            site_m,
                            "mlp",
                            frac_use=layer_frac,
                            r_init=(None if use_br else r_m),
                            br_init=((br_banks_cur, br_partial_cur) if use_br else None),
                        ):
                            out = cand_m
                            if low_prec:
                                pl_m_ex = ev.ensure_prep(out, logits_only=True).layers[l]
                                if not pl_m_ex.mlp_alive or pl_m_ex.W_mlp_gu_sub is None or pl_m_ex.W_mlp_d_sub is None:
                                    mlp_write_cur = r_m.new_zeros(B_n, Tq_n, d)
                                else:
                                    nr_m_ex = F.rms_norm(r_m, (d,), None, EPS)
                                    Ml_ex = len(pl_m_ex.live_mlp)
                                    g_ex, u_ex = (nr_m_ex @ pl_m_ex.W_mlp_gu_sub.T).split(Ml_ex, dim=-1)
                                    mlp_write_cur = (F.silu(g_ex) * u_ex) @ pl_m_ex.W_mlp_d_sub
                                    del nr_m_ex, g_ex, u_ex
                            else:
                                mlp_write_cur = cur_mw
                            mlp_changed = True
                            dirty_resid = True
                        else:
                            mlp_write_cur = mlp_write_orig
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
                    del act_ord, Wd_ord, mlp_write_orig, mlp_write_cur, mw_step, best_m_res, r_m, _eval_mlp_write, _try_mlp_keep
            elif ly.mlp.any():
                alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)

                def _try_mlp_fb(keep_m: np.ndarray) -> Listing | None:
                    drop_u = [order[i] for i in np.flatnonzero(~keep_m).tolist()]
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[drop_u] = 0.0
                    return c if _ok(ok_l, c, start_site=site_m, edit_layer=l) else None

                _, best_cand = _drop_tail_adaptive(len(order), _try_mlp_fb, min_keep=0)
                if best_cand is not None:
                    out = best_cand
                    _accept(ok_l, out, start_site=site_m, edit_layer=l)
                    mlp_changed = True

                # Fallback refresh only when not backed by _FastEval
                if mlp_changed and l + 1 < L:
                    run_cur = _get_run(ok_l, out, x)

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
    # 1. bGDN unqueried-K ballast, alpha/beta control pruning (BFS split-batch), and per-tap conv pruning.
    out = _prune_bgdn_controls_and_convs(
        out, x, ok_fn, scores=scores, layer_set=layer_set, layer_frac_fn=layer_frac_fn
    )
    # 2. Mild mean-write absorption (variance-ordered near-constant batch + whole-head + per-unit fallback).
    out = _drop_units_with_mean_absorb(
        out, x, scores, ok_fn, layer_set=layer_set, layer_frac_fn=layer_frac_fn
    )
    return out

