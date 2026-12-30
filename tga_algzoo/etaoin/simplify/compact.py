"""Stage 4 router simplification, nullspace/width pruning, slot reframing, and sparsify/compact."""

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
    _drop_tail_adaptive,
    _get_run,
    _init_resid_0,
    _np32,
    _np64,
    _ok,
    _to_like,
)
from .gauge import (
    _center_router,
    _cleanup_dead_kq,
    _constant_anchor_slot_from_resid,
    _diagonalize_B_head,
    _head_alive,
    _mixer_alive,
    _norm_resid,
    _zero_btga_qk,
    _zero_head,
    _zero_mixer,
    _zero_router,
    canonicalize_gauge,
    listing_stats,
)

def _zero_slots(lst: Listing, dead: np.ndarray) -> None:
    """Zero residual coordinates `dead` across every embedding, read, and write vector."""
    lst.embed[..., dead] = 0.0
    if lst.pos_embed:
        lst.pos[..., dead] = 0.0
    if lst.val_bias is not None:
        lst.val_bias[..., dead] = 0.0
    lst.reads[..., dead] = 0.0
    if lst.readout_router is not None:
        lst.readout_router[0][..., dead] = 0.0
    for ly in lst.layers:
        ly.q[..., dead] = 0.0
        ly.k[..., dead] = 0.0
        ly.ov[..., dead] = 0.0
        ly.mlp[..., dead] = 0.0
        if ly.attn_router is not None:
            ly.attn_router[0][..., dead] = 0.0
        if ly.mlp_router is not None:
            ly.mlp_router[0][..., dead] = 0.0
        if ly.mixer == "bgdn":
            ly.a_read[..., dead] = 0.0
            ly.b_read[..., dead] = 0.0


def _router_is_nondefault(rt: tuple[np.ndarray, np.ndarray] | None) -> bool:
    return rt is not None and (bool(rt[0].any()) or bool(rt[1].any()))


def _simplify_routers(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    failed_cache: dict[tuple[int | None, str, bytes], float] | None = None,
    layer_set: set[int] | None = None,
) -> Listing:
    """Prune and snap Block AttnRes routers across all sublayers and readout:
    1. Dead sublayers -> `(0, 0)` (exact 0-KL; omitted in `.etaoin`).
    2. Batch-probe uniform default `(0, 0)` across all live routers first (`with_router`, 4 KB upload).
    3. Per live router: try uniform `(0, 0)`, else hard single-bank pick (gated on `max(w_mean) > 0.85`),
       else static constant weights (gated on `max_bank_std < 0.15`), else drop bias (`b=0`).
    """
    if lst.routing_block_size <= 0:
        return lst
    out = lst
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac_r = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    step_cap_r = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None

    # Step 0: exact 0-KL cleanup on dead sublayers
    dead_layers: set[int] = set()
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _router_is_nondefault(ly.attn_router) and not _mixer_alive(ly):
            dead_layers.add(l)
        if _router_is_nondefault(ly.mlp_router) and not (M > 0 and ly.mlp[:, 2].any()):
            dead_layers.add(l)
    if dead_layers:
        c = out.copy(layers=dead_layers, copy_io=False)
        dead_updates: list[tuple[int, str, tuple[np.ndarray, np.ndarray]]] = []
        for l in sorted(dead_layers):
            ly = c.layers[l]
            if _router_is_nondefault(ly.attn_router) and not _mixer_alive(ly):
                z_rt = _zero_router(ly.attn_router)
                assert z_rt is not None
                ly.attn_router = z_rt
                dead_updates.append((l, "attn", z_rt))
            if _router_is_nondefault(ly.mlp_router) and not (M > 0 and ly.mlp[:, 2].any()):
                z_rt = _zero_router(ly.mlp_router)
                assert z_rt is not None
                ly.mlp_router = z_rt
                dead_updates.append((l, "mlp", z_rt))
        prev_out = out
        out = c
        if ev is not None and ev.cur_lst is prev_out:
            ev.cur_lst = out
            if ev.cur_prep is not None:
                prep_d = ev.cur_prep
                if hasattr(prep_d, "with_router"):
                    for l_d, kind_d, z_rt in dead_updates:
                        prep_d = prep_d.with_router(l_d, kind_d, z_rt)
                else:
                    prep_d = prep_d.with_layers(dead_layers, out, logits_only=True)
                ev.cur_prep = prep_d
                ev._io_ref = ev._io_only_ref(out, prep_d)
        else:
            _accept(ok_fn, out)

    def _router_key(l_idx: int | None, kind: str, rt: tuple[np.ndarray, np.ndarray]) -> tuple[int | None, str, bytes]:
        return (l_idx, kind, rt[0].tobytes() + rt[1].tobytes())

    def _site_rank(l_i: int | None, k_i: str) -> tuple[int, int]:
        if k_i == "readout" or l_i is None:
            return (L, 2)
        return (l_i, 0 if k_i == "attn" else 1)

    def _invalidate_higher_cache(l_i: int | None, k_i: str) -> None:
        if not failed_cache:
            return
        acc_rank = _site_rank(l_i, k_i)
        for fk in [fk for fk in failed_cache if _site_rank(fk[0], fk[1]) > acc_rank]:
            failed_cache.pop(fk, None)

    def _check_rt(
        cand: Listing,
        updates: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray] | None]],
        site: str,
    ) -> bool:
        if ev is not None:
            return ev.check_routers(cand, updates, start_site=site, frac=frac_r, max_step_kl=step_cap_r)
        el = updates[0][0] if len(updates) == 1 else None
        return _ok(ok_fn, cand, start_site=site, edit_layer=el)

    # Step 1: Batch-probe uniform `(0, 0)` across all live non-default routers in 1 forward!
    live_rts: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray], str]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _router_is_nondefault(ly.attn_router):
            assert ly.attn_router is not None
            live_rts.append((l, "attn", ly.attn_router, f"L{l} attn"))
        if M > 0 and _router_is_nondefault(ly.mlp_router):
            assert ly.mlp_router is not None
            live_rts.append((l, "mlp", ly.mlp_router, f"L{l} mlp"))
    if layer_set is None and _router_is_nondefault(out.readout_router):
        assert out.readout_router is not None
        live_rts.append((None, "readout", out.readout_router, "output"))

    if len(live_rts) >= 2 and not (
        failed_cache is not None
        and any(failed_cache.get(_router_key(l_i, k_i, rt_i), -1.0) >= frac_r for l_i, k_i, rt_i, _ in live_rts)
    ):
        l_set = {l_i for l_i, _, _, _ in live_rts if l_i is not None}
        c_all0 = out.copy(layers=l_set, copy_io=False)
        updates_all: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray] | None]] = []
        for l_i, k_i, rt_i, _ in live_rts:
            z_rt = (np.zeros_like(rt_i[0]), np.zeros_like(rt_i[1]))
            updates_all.append((l_i, k_i, z_rt))
            if k_i == "readout":
                c_all0.readout_router = z_rt
            elif k_i == "attn":
                assert l_i is not None
                c_all0.layers[l_i].attn_router = z_rt
            else:
                assert l_i is not None
                c_all0.layers[l_i].mlp_router = z_rt
        first_site = live_rts[0][3]
        if _check_rt(c_all0, updates_all, first_site):
            _accept(ok_fn, c_all0, start_site=first_site)
            _invalidate_higher_cache(live_rts[0][0], live_rts[0][1])
            return c_all0

    run: Run | None = None

    def _router_weight_stats(
        cur: Listing, site: str, rt: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, float] | None:
        nonlocal run
        if ev is not None:
            run = ev.ensure_run(cur, resid_site=site, cache_mode="resid_only")
        elif run is None:
            run = _get_run(ok_fn, cur, x)
        if not run.br_banks or site not in run.br_state:
            return None
        n_fin, cp = run.br_state[site]
        banks = [run.br_banks[k] for k in range(n_fin)]
        if cp is not None:
            banks.append(cp)
        q_r, b_r = rt
        if len(banks) != len(b_r):
            return None
        dev = banks[0].device
        q_t = torch.as_tensor(q_r, dtype=torch.float32, device=dev)
        b_t = torch.as_tensor(b_r, dtype=torch.float32, device=dev)
        T_min = min(b.shape[1] for b in banks)
        scores_list = []
        for k_i, bk in enumerate(banks):
            bk_s = bk[:, -1:] if (T_min == 1 and bk.shape[1] > 1) else bk
            bk_f = bk_s.float()
            scores_list.append((bk_f @ q_t) * torch.rsqrt(bk_f.square().mean(dim=-1) + EPS) + b_t[k_i])
        logits_r = torch.stack(scores_list, dim=-1)
        w = F.softmax(logits_r, dim=-1)
        w_flat = w.reshape(-1, len(banks))
        w_mean = _np32(w_flat.mean(dim=0))
        w_std = float(w_flat.std(dim=0, unbiased=False).max().item()) if w_flat.shape[0] > 1 else 0.0
        return w_mean, w_std

    def _try_router_site(cur: Listing, l_idx: int | None, kind: str) -> Listing:
        nonlocal run
        if kind == "readout":
            rt = cur.readout_router
            site = "output"
        elif kind == "attn":
            assert l_idx is not None
            rt = cur.layers[l_idx].attn_router
            site = f"L{l_idx} attn"
        else:
            assert l_idx is not None
            rt = cur.layers[l_idx].mlp_router
            site = f"L{l_idx} mlp"

        if not _router_is_nondefault(rt):
            return cur
        assert rt is not None
        rt_key = _router_key(l_idx, kind, rt)
        if failed_cache is not None and failed_cache.get(rt_key, -1.0) >= frac_r:
            return cur
        q_r, b_r = rt

        def _make_cand(new_rt: tuple[np.ndarray, np.ndarray]) -> Listing:
            if kind == "readout":
                c = cur.copy(layers=set(), copy_io=False)
                c.readout_router = new_rt
                return c
            assert l_idx is not None
            c = cur.copy(layers={l_idx}, copy_io=False)
            if kind == "attn":
                c.layers[l_idx].attn_router = new_rt
            else:
                c.layers[l_idx].mlp_router = new_rt
            return c

        el = None if kind == "readout" else l_idx
        min_fail_frac: float | None = 1.0 if (ev is not None and not ev.scalar and ev.max_kl is not None) else None

        def _track_fail() -> None:
            nonlocal min_fail_frac
            if min_fail_frac is None or ev is None:
                return
            mkl_f = ev._last_metrics[1]
            tkl_f = ev._last_metrics[2]
            cand_f = 0.0
            if ev.max_kl is not None and mkl_f is not None:
                if not math.isfinite(mkl_f):
                    cand_f = 1.0 if not math.isnan(mkl_f) else 0.0
                elif mkl_f > ev.max_kl:
                    cand_f = 1.0
                elif ev.max_kl > 0.0 and mkl_f > 0.0:
                    cand_f = min(1.0 - 1e-9, mkl_f / ev.max_kl)
            if ev.max_tail_kl is not None and tkl_f is not None:
                if not math.isfinite(tkl_f):
                    cand_tf = 1.0 if not math.isnan(tkl_f) else 0.0
                elif tkl_f > ev.max_tail_kl:
                    cand_tf = 1.0
                elif ev.max_tail_kl > 0.0 and tkl_f > 0.0:
                    cand_tf = min(1.0 - 1e-9, tkl_f / ev.max_tail_kl)
                else:
                    cand_tf = 0.0
                cand_f = max(cand_f, cand_tf)
            min_fail_frac = min(min_fail_frac, cand_f)

        def _commit_router(cand_r: Listing) -> Listing:
            nonlocal run
            _accept(ok_fn, cand_r, start_site=site, edit_layer=el)
            _invalidate_higher_cache(l_idx, kind)
            if ev is None:
                run = None
            return cand_r

        # 1. Try uniform default (0, 0) — exact residual sum, omitted from .etaoin!
        z_rt = (np.zeros_like(q_r), np.zeros_like(b_r))
        c0 = _make_cand(z_rt)
        if _check_rt(c0, [(l_idx, kind, z_rt)], site):
            return _commit_router(c0)
        _track_fail()

        # 2. Try hard single-bank pick (q=0, one-hot bias with finite -30 floor), gated on max(w_mean) > 0.85
        stats = _router_weight_stats(cur, site, rt)
        w_mean = stats[0] if stats is not None else None
        w_std = stats[1] if stats is not None else None
        if w_mean is not None and len(w_mean) >= 2 and float(w_mean.max()) > 0.85:
            pick = int(np.argmax(w_mean))
            b_hard = np.full_like(b_r, -30.0, dtype=np.float32)
            b_hard[pick] = 0.0
            b_hard = (b_hard.astype(np.float64) - b_hard.astype(np.float64).mean()).astype(np.float32)
            if q_r.any() or not np.allclose(b_r, b_hard, atol=1e-2):
                hard_rt = (np.zeros_like(q_r), b_hard)
                c_hard = _make_cand(hard_rt)
                if _check_rt(c_hard, [(l_idx, kind, hard_rt)], site):
                    return _commit_router(c_hard)
                _track_fail()

        # 3. Try static constant weights (q=0, centered log-mean bias or existing bias), gated on low w_std < 0.15
        if q_r.any() and (w_std is None or w_std < 0.15):
            b_cands: list[np.ndarray] = []
            if w_mean is not None:
                lw = np.log(np.clip(w_mean.astype(np.float64), 1e-12, 1.0))
                b_fit = (lw - lw.mean()).astype(np.float32)
                b_cands.append(b_fit)
            b_cent = _center_router((np.zeros_like(q_r), b_r))[1]
            if not b_cands or not np.allclose(b_cent, b_cands[0], atol=1e-2):
                b_cands.append(b_cent)
            for b_try in b_cands:
                stat_rt = (np.zeros_like(q_r), b_try)
                c_stat = _make_cand(stat_rt)
                if _check_rt(c_stat, [(l_idx, kind, stat_rt)], site):
                    return _commit_router(c_stat)
                _track_fail()

        # 4. If q is still live and b is non-zero, try dropping b -> 0
        if q_r.any() and b_r.any():
            nob_rt = (q_r.copy(), np.zeros_like(b_r))
            c_nob = _make_cand(nob_rt)
            if _check_rt(c_nob, [(l_idx, kind, nob_rt)], site):
                return _commit_router(c_nob)
            _track_fail()

        if failed_cache is not None:
            base_f = frac_r if step_cap_r is None else min(frac_r, 0.01)
            eff_f = max(base_f, min_fail_frac) if min_fail_frac is not None else base_f
            failed_cache[rt_key] = max(failed_cache.get(rt_key, -1.0), eff_f)
        return cur

    # Pre-populate a `resid_only` run up to the highest uncached router so top-down probing gets
    # `can_resume=True` for every router in 1 pass (editing a higher site preserves all earlier ones).
    uncached_rts = [
        rt_info for rt_info in live_rts
        if failed_cache is None or failed_cache.get(_router_key(rt_info[0], rt_info[1], rt_info[2]), -1.0) < frac_r
    ]
    if ev is not None and uncached_rts and ev.order[uncached_rts[-1][3]] > 0:
        run = ev.ensure_run(out, resid_site=uncached_rts[-1][3], cache_mode="resid_only")

    # Process routers top-down (readout, then layers L-1..0 with mlp before attn)
    if layer_set is None:
        out = _try_router_site(out, None, "readout")
    for l in range(L - 1, -1, -1):
        if layer_set is not None and l not in layer_set:
            continue
        if M > 0:
            out = _try_router_site(out, l, "mlp")
        out = _try_router_site(out, l, "attn")
    return out


def _prune_downstream_nullspace_writes(
    lst: Listing,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Prune residual write coordinates never read by any downstream live unit, router, or readout
    (strictly gated by `ok_fn` so RMSNorm ballast is preserved whenever causally needed)."""
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d

    def _layer_reads_mask(ly: Layer, include_attn: bool, include_mlp: bool) -> np.ndarray:
        m = np.zeros(d, dtype=bool)
        if include_attn and _mixer_alive(ly):
            m |= ly.q.any(axis=(0, 1))
            m |= ly.k.any(axis=(0, 1))
            m |= ly.ov[:, :, 0].any(axis=(0, 1))
            m |= ly.ov[:, :, 1].any(axis=(0, 1))
            if ly.mixer == "bgdn":
                m |= ly.a_read.any(axis=0)
                m |= ly.b_read.any(axis=0)
            if ly.attn_router is not None:
                m |= ly.attn_router[0].astype(bool)
        if include_mlp and M > 0 and ly.mlp[:, 2].any():
            m |= ly.mlp[:, 0].any(axis=0)
            m |= ly.mlp[:, 1].any(axis=0)
            if ly.mlp_router is not None:
                m |= ly.mlp_router[0].astype(bool)
        return m

    # Accumulate slots read downstream of each sublayer walking backward from readout
    down_mask = out.reads.any(axis=0).copy()
    if out.readout_router is not None:
        down_mask |= out.readout_router[0].astype(bool)

    if layer_set is not None and not layer_set:
        return out
    min_target_l = min(layer_set) if layer_set is not None else 0
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run_ensured = False

    for l in range(L - 1, -1, -1):
        if l < min_target_l:
            break
        ly = out.layers[l]
        can_edit_l = layer_set is None or l in layer_set
        # L{l} mlp writes -> read by layers > l and readout (down_mask)
        if M > 0 and ly.mlp[:, 2].any():
            if can_edit_l:
                null_m = ~down_mask
                null_m_idx = np.flatnonzero(null_m & ly.mlp[:, 2].any(axis=0))
                if len(null_m_idx) > 0:
                    if ev is not None and not run_ensured:
                        ev.ensure_run(out, resid_site=f"L{l} mlp", cache_mode="resid_only")
                        run_ensured = True
                    m_e = np.linalg.norm(ly.mlp[:, 2, null_m_idx].astype(np.float64), axis=0)
                    null_m_idx = null_m_idx[np.argsort(m_e, kind="stable")]

                    def _clean_mlp_zombies(c_ly: Layer) -> None:
                        dead_m = ~c_ly.mlp[:, 2].any(axis=-1)
                        if dead_m.any():
                            c_ly.mlp[dead_m] = 0.0

                    def _try_mlp_null(sub: list[int], _l: int = l) -> Listing | None:
                        c = out.copy(layers={_l}, copy_io=False)
                        c.layers[_l].mlp[:, 2, sub] = 0.0
                        _clean_mlp_zombies(c.layers[_l])
                        return c if _ok(ok_fn, c, start_site=f"L{_l} mlp", edit_layer=_l) else None

                    def _commit_mlp_null(_sub: list[int], c: Listing, _l: int = l) -> None:
                        nonlocal out, ly
                        out = c
                        _accept(ok_fn, out, start_site=f"L{_l} mlp", edit_layer=_l)
                        ly = out.layers[_l]

                    _accept_split_batch(null_m_idx.tolist(), _try_mlp_null, _commit_mlp_null)
            down_mask |= _layer_reads_mask(ly, include_attn=False, include_mlp=True)

        # L{l} attn writes -> read by L{l} mlp, layers > l, and readout (down_mask)
        if _mixer_alive(ly):
            if can_edit_l:
                null_a = ~down_mask
                null_a_idx = np.flatnonzero(null_a & ly.ov[:, :, 2].any(axis=(0, 1)))
                if len(null_a_idx) > 0:
                    if ev is not None and not run_ensured:
                        ev.ensure_run(out, resid_site=f"L{l} attn", cache_mode="resid_only")
                        run_ensured = True
                    a_e = np.linalg.norm(
                        ly.ov[:, :, 2, null_a_idx].astype(np.float64).reshape(-1, len(null_a_idx)), axis=0
                    )
                    null_a_idx = null_a_idx[np.argsort(a_e, kind="stable")]

                    def _clean_attn_zombies(c_ly: Layer) -> None:
                        dead_ov = ~c_ly.ov[:, :, 2].any(axis=-1)
                        if dead_ov.any():
                            if c_ly.mixer == "btga":
                                c_ly.ov[dead_ov] = 0.0
                            else:
                                # On bGDN, dead-write OV gate does nothing (0-KL), while v/v_conv may be output_norm ballast
                                c_ly.ov[dead_ov, 0] = 0.0
                        # Zero completely dead heads on BOTH btga and bgdn (no zombie bGDN heads!)
                        for h_i in range(c_ly.heads):
                            if not _head_alive(c_ly, h_i):
                                _zero_head(c_ly, h_i)

                    def _try_attn_null(sub: list[int], _l: int = l) -> Listing | None:
                        c = out.copy(layers={_l}, copy_io=False)
                        c.layers[_l].ov[:, :, 2, sub] = 0.0
                        _clean_attn_zombies(c.layers[_l])
                        return c if _ok(ok_fn, c, start_site=f"L{_l} attn", edit_layer=_l) else None

                    def _commit_attn_null(_sub: list[int], c: Listing, _l: int = l) -> None:
                        nonlocal out, ly
                        out = c
                        _accept(ok_fn, out, start_site=f"L{_l} attn", edit_layer=_l)
                        ly = out.layers[_l]

                    _accept_split_batch(null_a_idx.tolist(), _try_attn_null, _commit_attn_null)
            down_mask |= _layer_reads_mask(ly, include_attn=True, include_mlp=False)

    # Embed / pos / val_bias writes in slots unread by ANY live unit/router/readout
    null_emb = ~down_mask
    if layer_set is None and null_emb.any():
        emb_any = out.embed.any(axis=0)
        if out.pos_embed and out.pos is not None:
            emb_any = emb_any | out.pos.any(axis=0)
        if out.val_bias is not None:
            emb_any = emb_any | out.val_bias.astype(bool)
        null_e_idx = np.flatnonzero(null_emb & emb_any)
        if len(null_e_idx) > 0:
            e_sq = np.zeros(len(null_e_idx), dtype=np.float64)
            if out.embed.size > 0:
                emb_2d = out.embed.reshape(-1, d)
                for r0 in range(0, emb_2d.shape[0], 8192):
                    sub_e = emb_2d[r0 : r0 + 8192, null_e_idx].astype(np.float64)
                    e_sq += np.square(sub_e).sum(axis=0)
            if out.pos_embed and out.pos is not None and out.pos.size > 0:
                sub_p = out.pos[..., null_e_idx].reshape(-1, len(null_e_idx)).astype(np.float64)
                e_sq += np.square(sub_p).sum(axis=0)
            if out.val_bias is not None and out.val_bias.size > 0:
                sub_v = out.val_bias[..., null_e_idx].reshape(-1, len(null_e_idx)).astype(np.float64)
                e_sq += np.square(sub_v).sum(axis=0)
            null_e_idx = null_e_idx[np.argsort(e_sq, kind="stable")]

            def _try_emb_null(sub: list[int]) -> Listing | None:
                c = out.copy(layers=set(), copy_io=False)
                if out.embed[..., sub].any():
                    c.embed = out.embed.copy()
                    c.embed[..., sub] = 0.0
                if c.pos_embed and c.pos is not None and c.pos[..., sub].any():
                    c.pos = out.pos.copy()
                    c.pos[..., sub] = 0.0
                if c.val_bias is not None and c.val_bias[..., sub].any():
                    c.val_bias = out.val_bias.copy()
                    c.val_bias[..., sub] = 0.0
                return c if _ok(ok_fn, c) else None

            def _commit_emb_null(_sub: list[int], c: Listing) -> None:
                nonlocal out
                out = c
                _accept(ok_fn, out)

            _accept_split_batch(null_e_idx.tolist(), _try_emb_null, _commit_emb_null)

    return out


def _shrink_width_d(lst: Listing, keep: np.ndarray) -> Listing:
    """Permute and shrink residual width `d -> k = len(keep)` with exact `sqrt(d / k)` rescaling
    of all read weights and router queries so `RMSNorm_k(x')` matches `RMSNorm_d(x)`."""
    d_old = lst.d
    k = int(len(keep))
    s = float(math.sqrt(d_old / k)) if k < d_old else 1.0
    p = np.asarray(keep, dtype=np.int64)

    def _scale_read(arr: np.ndarray) -> np.ndarray:
        sub = arr[..., p]
        return (sub.astype(np.float64) * s).astype(np.float32) if s != 1.0 else sub.copy()

    def _slice_rt(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        if rt is None:
            return None
        return (_scale_read(rt[0]), rt[1].copy())

    new_layers: list[Layer] = []
    for ly in lst.layers:
        ov_n = np.zeros((ly.heads, ly.head_dim, 3, k), dtype=np.float32)
        ov_n[:, :, 0] = _scale_read(ly.ov[:, :, 0])
        ov_n[:, :, 1] = _scale_read(ly.ov[:, :, 1])
        ov_n[:, :, 2] = ly.ov[:, :, 2, p].copy()
        if lst.mlp_dim > 0:
            mlp_n = np.zeros((lst.mlp_dim, 3, k), dtype=np.float32)
            mlp_n[:, 0] = _scale_read(ly.mlp[:, 0])
            mlp_n[:, 1] = _scale_read(ly.mlp[:, 1])
            mlp_n[:, 2] = ly.mlp[:, 2, p].copy()
        else:
            mlp_n = np.zeros((0, 3, k), dtype=np.float32)
        new_layers.append(
            Layer(
                mixer=ly.mixer,
                q=_scale_read(ly.q),
                k=_scale_read(ly.k),
                B=ly.B.copy(),
                ov=ov_n,
                mlp=mlp_n,
                gamma=None if ly.gamma is None else ly.gamma.copy(),
                q_conv=None if ly.q_conv is None else ly.q_conv.copy(),
                k_conv=None if ly.k_conv is None else ly.k_conv.copy(),
                v_conv=None if ly.v_conv is None else ly.v_conv.copy(),
                a_read=None if ly.a_read is None else _scale_read(ly.a_read),
                b_read=None if ly.b_read is None else _scale_read(ly.b_read),
                A_log=None if ly.A_log is None else ly.A_log.copy(),
                dt_bias=None if ly.dt_bias is None else ly.dt_bias.copy(),
                attn_router=_slice_rt(ly.attn_router),
                mlp_router=_slice_rt(ly.mlp_router),
            )
        )

    return Listing(
        arch=lst.arch,
        n=lst.n,
        readout=lst.readout,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        heads=lst.heads,
        head_dim=lst.head_dim,
        mlp_dim=lst.mlp_dim,
        d=k,
        vocab=lst.vocab,
        out=lst.out,
        embed=lst.embed[..., p].copy(),
        pos=None if lst.pos is None else lst.pos[..., p].copy(),
        layers=new_layers,
        reads=_scale_read(lst.reads),
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else lst.val_bias[..., p].copy(),
        routing_block_size=lst.routing_block_size,
        readout_router=_slice_rt(lst.readout_router),
    )


def _prune_width_d(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Permute active residual slots to contiguous `0..k-1` (keeping the constant anchor at 0
    when present) and shrink `lst.d -> k` for minimal-width `.etaoin`."""
    d = lst.d
    if d <= 1:
        return lst
    used = np.zeros(d, dtype=bool)

    def _acc_used(arr: np.ndarray | None) -> None:
        if arr is None or arr.size == 0 or used.all():
            return
        nz = arr != 0
        if arr.ndim > 1:
            used[:] |= nz.any(axis=tuple(range(arr.ndim - 1)))
        else:
            used[:] |= nz

    # Scan smaller arrays first so dense models short-circuit before touching huge [V, d] tables
    if lst.pos_embed:
        _acc_used(lst.pos)
    _acc_used(lst.val_bias)
    if lst.readout_router is not None:
        _acc_used(lst.readout_router[0])
    for ly in lst.layers:
        if used.all():
            break
        if _mixer_alive(ly):
            _acc_used(ly.q)
            _acc_used(ly.k)
            _acc_used(ly.ov)
            if ly.mixer == "bgdn":
                _acc_used(ly.a_read)
                _acc_used(ly.b_read)
            if ly.attn_router is not None:
                _acc_used(ly.attn_router[0])
        if lst.mlp_dim > 0 and ly.mlp[:, 2].any():
            _acc_used(ly.mlp)
            if ly.mlp_router is not None:
                _acc_used(ly.mlp_router[0])
    _acc_used(lst.reads)
    _acc_used(lst.embed)

    live = np.flatnonzero(used)
    if len(live) == 0:
        live = np.array([0], dtype=np.int64)

    # Compute constant anchor `one_slot` directly from the input embedding residual (zero transformer layers!).
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    one_slot: int | None = None
    try:
        if ev is not None and ev.cur_prep is not None and ev.cur_lst is lst:
            r0 = _init_resid_0(lst, ev.x, ev.cur_prep)
            one_slot = _constant_anchor_slot_from_resid(r0, d)
            del r0
        else:
            if lst.vocab is not None:
                x_np = x.detach().cpu().numpy()
                r_np = lst.embed[x_np].astype(np.float32, copy=True)
            else:
                x_np = x.detach().cpu().numpy().astype(np.float32, copy=False)
                r_np = x_np[..., None] * lst.embed[0].astype(np.float32, copy=False)
            if lst.val_bias is not None:
                r_np = r_np + lst.val_bias.astype(np.float32, copy=False)
            if lst.pos_embed and lst.pos is not None:
                r_np = r_np + lst.pos[: x.shape[1]].astype(np.float32, copy=False)
            one_slot = _constant_anchor_slot_from_resid(torch.from_numpy(r_np), d)
    except Exception:
        one_slot = None

    if len(live) == d:
        if one_slot is None or one_slot == 0:
            return lst
        keep = np.array([one_slot] + [i for i in range(d) if i != one_slot], dtype=np.int64)
    else:
        energy = np.zeros(len(live), dtype=np.float64)

        def _acc_energy(arr: np.ndarray | None) -> None:
            if arr is None or arr.size == 0:
                return
            if arr.ndim == 1:
                sub = arr[live].astype(np.float64)
                energy[:] += np.square(sub)
                return
            flat = arr.reshape(-1, arr.shape[-1])
            n_rows = flat.shape[0]
            if n_rows > 4096:
                for r0 in range(0, n_rows, 4096):
                    sub = flat[r0 : r0 + 4096, live].astype(np.float64)
                    energy[:] += np.square(sub).sum(axis=0)
            else:
                sub = flat[:, live].astype(np.float64)
                energy[:] += np.square(sub).sum(axis=0)

        _acc_energy(lst.embed)
        if lst.pos_embed:
            _acc_energy(lst.pos)
        _acc_energy(lst.val_bias)
        _acc_energy(lst.reads)
        if lst.readout_router is not None:
            _acc_energy(lst.readout_router[0])
        for ly in lst.layers:
            if _mixer_alive(ly):
                _acc_energy(ly.q)
                _acc_energy(ly.k)
                _acc_energy(ly.ov)
                if ly.mixer == "bgdn":
                    _acc_energy(ly.a_read)
                    _acc_energy(ly.b_read)
                if ly.attn_router is not None:
                    _acc_energy(ly.attn_router[0])
            if lst.mlp_dim > 0 and ly.mlp[:, 2].any():
                _acc_energy(ly.mlp)
                if ly.mlp_router is not None:
                    _acc_energy(ly.mlp_router[0])

        energy_by_slot = {int(s): float(energy[i]) for i, s in enumerate(live.tolist())}
        order_list = sorted(live.tolist(), key=lambda i: (-energy_by_slot[i], i))
        if one_slot is not None and one_slot in order_list:
            order_list.remove(one_slot)
            order_list.insert(0, one_slot)
        keep = np.array(order_list, dtype=np.int64)

    if len(keep) == d and np.array_equal(keep, np.arange(d)):
        return lst

    low_prec = ev is not None and ev.dtype in (torch.bfloat16, torch.float16)
    cand = _shrink_width_d(lst, keep)
    cand = canonicalize_gauge(
        cand, center_reads=False, rescale=(not low_prec), _copy_io=False, in_place=True
    )
    if ev is not None:
        ev.invalidate_run()
        ev.release_prep(drop_io=True)
    if _ok(ok_fn, cand):
        _accept(ok_fn, cand)
        return cand
    return lst


def _stage_reframe_slots(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    force_reframe: bool = True,
    scores: dict[str, np.ndarray] | None = None,
    probe_last: bool = False,  # deprecated/ignored (kept for backwards compatibility)
    io_cache: dict[int, tuple[np.ndarray, int, np.ndarray]] | None = None,
) -> Listing:
    """Stage 4a: RelP-weighted canonical re-framing of the active circuit + dead-slot elimination."""
    del probe_last
    out = lst
    d = out.d
    cur_slots = listing_stats(out, _io_cache=io_cache)["slots"]
    if not force_reframe and cur_slots <= 1:
        return out
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    dev = ev.device if ev is not None else x.device
    dt = ev.dtype if ev is not None else None
    low_prec = ev is not None and ev.dtype in (torch.bfloat16, torch.float16)
    x_eval = ev.x if ev is not None else x

    if ev is not None and scores is None and out.reads.any():
        ev.invalidate_run()
        scores = relp_attribution(
            out,
            x_eval,
            scalar=ev.scalar,
            dtype=dt,
            device=dev,
            prepared=ev.ensure_prep(out, logits_only=True),
            inject_resid=ev.inject_resid,
        )

    prep_4a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    use_relp_4a = scores is not None and any(
        float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta") if k in scores
    )
    all_layers_dead_4a = all(
        (not _mixer_alive(ly)) and (not (out.mlp_dim > 0 and ly.mlp[:, 2].any()))
        for ly in out.layers
    )
    if use_relp_4a or all_layers_dead_4a:
        # Release any cached `cur_run` BEFORE Jacobi diagonalization so activations don't sit in VRAM.
        if ev is not None:
            ev.invalidate_run()
        # When RelP scores are present, `canonical_frame_with_imp` only reads pre-L0 embedding
        # writes and `run.resid` (0 transformer layers!).
        with torch.no_grad():
            eff_dev = prep_4a.device if prep_4a is not None else dev
            eff_dt = (
                prep_4a.dtype
                if prep_4a is not None
                else (dt if dt is not None else (torch.float32 if eff_dev.type == "mps" else torch.float64))
            )
            x_0 = x_eval.to(eff_dev) if x_eval.device != eff_dev else x_eval
            B_0, T_0 = int(x_0.shape[0]), int(x_0.shape[1])
            run = Run()
            emb_t = (
                prep_4a.embed
                if prep_4a is not None
                else torch.as_tensor(np.ascontiguousarray(out.embed), dtype=eff_dt, device=eff_dev)
            )
            inp_key = "token" if out.vocab is not None else "x"
            w_inp = emb_t[x_0] if out.vocab is not None else x_0.to(eff_dt)[..., None] * emb_t[0]
            run.writes.put(inp_key, w_inp)
            r0 = w_inp
            if out.val_bias is not None:
                vb_t = (
                    prep_4a.val_bias
                    if (prep_4a is not None and prep_4a.val_bias is not None)
                    else torch.as_tensor(np.ascontiguousarray(out.val_bias), dtype=eff_dt, device=eff_dev)
                )
                w_bias = vb_t.expand(B_0, T_0, d)
                run.writes.put("bias", w_bias)
                r0 = r0 + w_bias
            if out.pos_embed and out.pos is not None:
                pos_t = (
                    prep_4a.pos
                    if (prep_4a is not None and prep_4a.pos is not None)
                    else torch.as_tensor(np.ascontiguousarray(out.pos), dtype=eff_dt, device=eff_dev)
                )
                w_pos = pos_t[:T_0].expand(B_0, T_0, d)
                run.writes.put("pos", w_pos)
                r0 = r0 + w_pos
            run.resid["L0 attn" if out.n_layers > 0 else "output"] = r0
    else:
        run = _get_run(ok_fn, out, x)
        if ev is not None:
            ev.invalidate_run()
    Q, slot_imp = frame.canonical_frame_with_imp(
        out, x_eval, run=run, scores=scores, dtype=dt, device=dev, prepared=prep_4a,
    )
    del run, prep_4a
    if (
        not np.all(np.isfinite(Q))
        or not np.all(np.isfinite(slot_imp))
        or not np.any(slot_imp)
    ):
        return out
    cand = canonicalize_gauge(
        asm.reframe(out, Q, device=dev),
        center_reads=(not (ev is not None and ev.scalar)),
        rescale=(not low_prec),
        _copy_io=False,
        in_place=True,
    )
    s_order = np.argsort(-slot_imp)
    best_s, best_cand = d, cand
    any_ok = False

    if ev is not None:
        # Release old GPU/CPU layer weights unconditionally BEFORE uploading reframed `cand` so two
        # 300M GPU models never overlap in VRAM! Keep `saved_ref` for `_restore_ref()`.
        saved_ref = (ev.ref_expected_w, ev._ref_reads_arr, ev._ref_W_U)
        ev.release_prep(drop_io=True)
        # Prepare reframed listing ONCE on device and test dead-slot masks with zero re-uploads.
        prep_cand = prepare_listing(cand, device=dev, dtype=ev.dtype, logits_only=True)
        if ev._chunked_kl:
            ev._sync_expected_w(cand.reads, prep_cand.reads)
        frac_s = ok_fn.frac
        last_mask_metrics: tuple[float | None, float | None, float | None] | None = None

        def _restore_ref() -> None:
            if ev._chunked_kl:
                ev.ref_expected_w, ev._ref_reads_arr, ev._ref_W_U = saved_ref

        def _check_dead_mask(dead_m: np.ndarray) -> bool:
            nonlocal last_mask_metrics
            mask_np = (~dead_m).astype(np.float32)
            mask_t = torch.as_tensor(mask_np, dtype=ev.dtype, device=dev)
            if ev.check_with_slot_mask(cand, prep_cand, mask_t, frac=frac_s):
                last_mask_metrics = ev._last_metrics
                return True
            return False

        def _try_keep_mask(keep_m: np.ndarray) -> np.ndarray | None:
            dead_m = np.zeros(d, dtype=bool)
            dead_m[s_order[~keep_m]] = True
            return dead_m if _check_dead_mask(dead_m) else None

        best_mask, dead_res = _drop_tail_adaptive(d, _try_keep_mask, min_keep=1)
        if best_mask is not None and dead_res is not None:
            dead_slots = dead_res
            best_s = int(best_mask.sum())
            any_ok = True
        else:
            dead_slots = np.zeros(d, dtype=bool)
            best_s = d
            any_ok = bool(force_reframe and _check_dead_mask(dead_slots))

        if not any_ok or (not force_reframe and best_s >= cur_slots):
            del prep_cand
            _restore_ref()
            return out
        dead_idx = np.flatnonzero(dead_slots)
        if len(dead_idx) > 0:
            # M3: mutate freshly-created `cand` in place (avoid 3rd simultaneous 300M CPU Listing copy!)
            _zero_slots(cand, dead_idx)
            canonicalize_gauge(
                cand, center_reads=False, rescale=(not low_prec), _copy_io=False, in_place=True
            )
            if ev._chunked_kl:
                ev._ref_reads_arr = None
                ev._ref_W_U = None
                ev.ref_expected_w = None
            del prep_cand
            mask_metrics = last_mask_metrics if last_mask_metrics is not None else ev.cur_metrics
            strict_gate = (
                low_prec
                or not ev._chunked_kl
                or (ev.max_kl is not None and ev.max_kl <= 0.0)
                or (ev.max_tail_kl is not None and ev.max_tail_kl <= 0.0)
                or (ev.min_score is not None and ev.min_score >= 1.0)
                or (ev._ext_ref_logits is not None)
                or (ev._orig_W_U is not None and saved_ref[2] is not None and ev._orig_W_U is not saved_ref[2])
                or (
                    mask_metrics[1] is not None
                    and ev.max_kl is not None
                    and (ev.max_kl * frac_s - mask_metrics[1]) < 1e-4
                )
                or (
                    mask_metrics[2] is not None
                    and ev.max_tail_kl is not None
                    and (ev.max_tail_kl * frac_s - mask_metrics[2]) < 1e-4
                )
            )
            if strict_gate:
                if not _ok(ok_fn, cand):
                    _restore_ref()
                    return out
                best_cand = cand
                _accept(ok_fn, best_cand)
            else:
                best_cand = cand
                ev.set_current(best_cand)
        else:
            # Preserve already-uploaded `prep_cand` so Stage 4b avoids a redundant 300M re-upload!
            ev.set_current(best_cand)
            ev.cur_prep = prep_cand
            ev._io_ref = ev._io_only_ref(best_cand, prep_cand)
        return best_cand

    def _try_keep_mask_cpu(keep_m: np.ndarray) -> Listing | None:
        dead_idx = s_order[~keep_m]
        c = cand.copy()
        if len(dead_idx) > 0:
            _zero_slots(c, dead_idx)
            canonicalize_gauge(
                c, center_reads=False, rescale=(not low_prec), _copy_io=False, in_place=True
            )
        return c if _ok(ok_fn, c) else None

    best_mask_cpu, best_res_cpu = _drop_tail_adaptive(d, _try_keep_mask_cpu, min_keep=1)
    if best_mask_cpu is not None and best_res_cpu is not None:
        best_cand = best_res_cpu
        best_s = int(best_mask_cpu.sum())
        any_ok = True
    else:
        best_s = d
        if force_reframe and _ok(ok_fn, cand):
            best_cand = cand
            any_ok = True
        else:
            any_ok = False

    if not any_ok or (not force_reframe and best_s >= cur_slots):
        return out
    if best_cand is not out:
        _accept(ok_fn, best_cand)
    return best_cand


def _layer_needs_compact(ly: Layer, M: int) -> bool:
    """Return True iff `_compact_units` would modify any array in layer `ly`."""
    H, D = ly.heads, ly.head_dim
    eye_D = np.eye(D, dtype=np.float32)
    live_h = np.flatnonzero(ly.ov[:, :, 2].any(axis=(1, 2))).tolist()
    nh_live = len(live_h)
    if nh_live and live_h != list(range(nh_live)):
        return True
    live_h_set = set(live_h)
    for h_i in range(H):
        if h_i not in live_h_set:
            if (
                ly.q[h_i].any()
                or ly.k[h_i].any()
                or ly.ov[h_i].any()
                or not np.array_equal(ly.B[h_i], eye_D)
            ):
                return True
            if ly.mixer == "btga":
                if not np.all(ly.gamma[h_i] == 1.0):
                    return True
            else:
                if (
                    ly.q_conv[h_i].any()
                    or ly.k_conv[h_i].any()
                    or ly.v_conv[h_i].any()
                    or ly.a_read[h_i].any()
                    or ly.b_read[h_i].any()
                    or float(ly.A_log[h_i]) != 0.0
                    or float(ly.dt_bias[h_i]) != 0.0
                ):
                    return True
    k_any_h = ly.k.any(axis=-1)
    q_any_h = ly.q.any(axis=-1)
    ov_any_h = ly.ov.any(axis=(-2, -1))
    if ly.mixer == "bgdn":
        ov_any_h = ov_any_h | ly.v_conv.any(axis=-1)
    for h in live_h:
        keep_k = np.flatnonzero(k_any_h[h])
        keep_q = np.flatnonzero(q_any_h[h])
        keep_o = np.flatnonzero(ov_any_h[h])
        nk, nq, no = len(keep_k), len(keep_q), len(keep_o)
        if nk and int(keep_k[-1]) != nk - 1:
            return True
        if nq and int(keep_q[-1]) != nq - 1:
            return True
        if no and int(keep_o[-1]) != no - 1:
            return True
        if nq < D and not np.array_equal(ly.B[h, nq:], eye_D[nq:]):
            return True
        if nq and nk < D and ly.B[h, :nq, nk:].any():
            return True
        if ly.mixer == "btga":
            if nq < D and not np.all(ly.gamma[h, nq:] == 1.0):
                return True
            if nq and nk:
                b_rows = ly.B[h, :nq]
                e_rows = eye_D[:nq]
                is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                    np.isclose(b_rows, e_rows, rtol=0.0, atol=1e-7), axis=-1
                )
                if is_one_e.any() and not np.array_equal(b_rows[is_one_e], e_rows[is_one_e]):
                    return True
        else:
            if nk < D and ly.k_conv[h, nk:].any():
                return True
            if nq < D and ly.q_conv[h, nq:].any():
                return True
            if no < D and ly.v_conv[h, no:].any():
                return True
        if nq and nk and D > 1:
            B_sub = np.abs(ly.B[h, :nq, :nk].astype(np.float64))
            if B_sub.any():
                m_min = min(nq, nk)
                diag_sub = np.diag(B_sub[:m_min, :m_min])
                if not (
                    (B_sub > 0).sum() == m_min
                    and (diag_sub > 0).all()
                    and (m_min <= 1 or bool(np.all(diag_sub[:-1] >= diag_sub[1:])))
                ):
                    from scipy.optimize import linear_sum_assignment

                    r_ind, c_ind = linear_sum_assignment(-B_sub)
                    matched = [
                        (float(B_sub[ri, ci]), int(ri), int(ci))
                        for ri, ci in zip(r_ind.tolist(), c_ind.tolist())
                        if float(B_sub[ri, ci]) > 0.0
                    ]
                    if matched:
                        matched.sort(key=lambda t: (-t[0], t[1], t[2]))
                        used_q = {qi for _, qi, _ in matched}
                        used_k = {ki for _, _, ki in matched}
                        q_perm = (
                            [qi for _, qi, _ in matched]
                            + [i for i in range(nq) if i not in used_q]
                            + list(range(nq, D))
                        )
                        k_perm = (
                            [ki for _, _, ki in matched]
                            + [j for j in range(nk) if j not in used_k]
                            + list(range(nk, D))
                        )
                        if q_perm != list(range(D)) or k_perm != list(range(D)):
                            return True
    if M > 0:
        keep_m = np.flatnonzero(ly.mlp.any(axis=(-2, -1)))
        nm = len(keep_m)
        if nm and int(keep_m[-1]) != nm - 1:
            return True
    return False


def _compact_units(
    lst: Listing,
    *,
    in_place: bool = False,
    layer_set: set[int] | None = None,
) -> Listing:
    """Exact gauge symmetry: permute live heads, K neurons (and `B_h` columns), Q neurons (and
    `B_h` rows & `gamma`), OV units (and `v_conv`), and MLP units to contiguous indices 0, 1, ..."""
    M = lst.mlp_dim
    if not in_place:
        dirty_layers = [
            l for l, ly in enumerate(lst.layers)
            if (layer_set is None or l in layer_set) and _layer_needs_compact(ly, M)
        ]
        if not dirty_layers:
            return lst
        out = lst.copy(layers=set(dirty_layers), copy_io=False)
        target_layers = [out.layers[l] for l in dirty_layers]
    else:
        out = lst
        target_layers = (
            out.layers
            if layer_set is None
            else [out.layers[l] for l in sorted(layer_set) if 0 <= l < len(out.layers)]
        )

    for ly in target_layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        # 1. Zero any dead heads unconditionally, then compact live heads to 0..nh_live-1
        for h_i in range(H):
            if not _head_alive(ly, h_i):
                _zero_head(ly, h_i)
        live_h = np.flatnonzero(ly.ov[:, :, 2].any(axis=(1, 2))).tolist()
        nh_live = len(live_h)
        if nh_live and live_h != list(range(nh_live)):
            q_n = np.zeros_like(ly.q)
            k_n = np.zeros_like(ly.k)
            B_n = np.broadcast_to(eye_D, ly.B.shape).copy()
            ov_n = np.zeros_like(ly.ov)
            q_n[:nh_live] = ly.q[live_h]
            k_n[:nh_live] = ly.k[live_h]
            B_n[:nh_live] = ly.B[live_h]
            ov_n[:nh_live] = ly.ov[live_h]
            ly.q, ly.k, ly.B, ly.ov = q_n, k_n, B_n, ov_n
            if ly.mixer == "btga":
                gm_n = np.ones_like(ly.gamma)
                gm_n[:nh_live] = ly.gamma[live_h]
                ly.gamma = gm_n
            else:
                for attr in ("q_conv", "k_conv", "v_conv", "a_read", "b_read", "A_log", "dt_bias"):
                    arr = getattr(ly, attr)
                    arr_n = np.zeros_like(arr)
                    arr_n[:nh_live] = arr[live_h]
                    setattr(ly, attr, arr_n)

        # 2. Compact K, Q (jointly permuting B_h columns and rows), and OV within each head
        k_any_h = ly.k.any(axis=-1)
        q_any_h = ly.q.any(axis=-1)
        ov_any_h = ly.ov.any(axis=(-2, -1))
        if ly.mixer == "bgdn":
            ov_any_h = ov_any_h | ly.v_conv.any(axis=-1)

        for h in range(H):
            keep_k = np.flatnonzero(k_any_h[h])
            keep_q = np.flatnonzero(q_any_h[h])
            nk, nq = len(keep_k), len(keep_q)

            k_n = np.zeros_like(ly.k[h])
            if nk:
                k_n[:nk] = ly.k[h, keep_k]
            ly.k[h] = k_n

            q_n = np.zeros_like(ly.q[h])
            if nq:
                q_n[:nq] = ly.q[h, keep_q]
            ly.q[h] = q_n

            B_n = eye_D.copy()
            if nq:
                B_n[:nq] = 0.0
                if nk:
                    B_n[:nq, :nk] = ly.B[h][np.ix_(keep_q, keep_k)]
            ly.B[h] = B_n

            if ly.mixer == "btga":
                g_n = np.ones_like(ly.gamma[h])
                if nq:
                    g_n[:nq] = ly.gamma[h, keep_q]
                ly.gamma[h] = g_n
            else:
                kc_n = np.zeros_like(ly.k_conv[h])
                if nk:
                    kc_n[:nk] = ly.k_conv[h, keep_k]
                ly.k_conv[h] = kc_n
                qc_n = np.zeros_like(ly.q_conv[h])
                if nq:
                    qc_n[:nq] = ly.q_conv[h, keep_q]
                ly.q_conv[h] = qc_n

            # Exact 0-KL Hungarian matching to put strongest 1-to-1 Q-K pairs on the diagonal
            if nq and nk:
                _diagonalize_B_head(ly, h)
                if ly.mixer == "btga":
                    b_rows = ly.B[h, :nq]
                    e_rows = eye_D[:nq]
                    is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                        np.isclose(b_rows, e_rows, rtol=0.0, atol=1e-7), axis=-1
                    )
                    if is_one_e.any():
                        ly.B[h, np.flatnonzero(is_one_e)] = e_rows[is_one_e]

            keep_o = np.flatnonzero(ov_any_h[h])
            no = len(keep_o)
            o_n = np.zeros_like(ly.ov[h])
            if no:
                o_n[:no] = ly.ov[h, keep_o]
            ly.ov[h] = o_n
            if ly.mixer == "bgdn":
                vc_n = np.zeros_like(ly.v_conv[h])
                if no:
                    vc_n[:no] = ly.v_conv[h, keep_o]
                ly.v_conv[h] = vc_n

        # 3. Compact live MLP units
        if M > 0:
            keep_m = np.flatnonzero(ly.mlp.any(axis=(-2, -1)))
            nm = len(keep_m)
            m_n = np.zeros_like(ly.mlp)
            if nm:
                m_n[:nm] = ly.mlp[keep_m]
            ly.mlp = m_n

    return out


def _thresh_listing(
    base: Listing,
    w_tol: float,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Apply L∞-relative per-row weight thresholding `|w| < w_tol * max(|row|)` to a copy of `base`."""
    def _thresh_arr(arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        nrm = np.max(np.abs(arr), axis=-1, keepdims=True)
        arr[np.abs(arr) < w_tol * nrm] = 0.0

    c = base.copy(layers=layer_set, copy_io=(layer_set is None))
    if layer_set is None:
        _thresh_arr(c.embed)
        if c.pos_embed:
            _thresh_arr(c.pos)
        if c.val_bias is not None:
            _thresh_arr(c.val_bias)
        _thresh_arr(c.reads)
        if c.readout_router is not None:
            # Only threshold router query `q_r`, NEVER shift-invariant bias `b_r`!
            _thresh_arr(c.readout_router[0])
    for l_i, ly in enumerate(c.layers):
        if layer_set is not None and l_i not in layer_set:
            continue
        _thresh_arr(ly.q)
        _thresh_arr(ly.k)
        _thresh_arr(ly.ov)
        if c.mlp_dim > 0:
            _thresh_arr(ly.mlp)
        if ly.attn_router is not None:
            _thresh_arr(ly.attn_router[0])
        if ly.mlp_router is not None:
            _thresh_arr(ly.mlp_router[0])
        for h in range(ly.heads):
            live_q = [i for i in range(ly.head_dim) if ly.q[h, i].any()]
            if not live_q:
                continue
            if ly.mixer == "btga":
                for i in live_q:
                    _thresh_arr(ly.B[h, i])
            else:
                # bGDN has no per-row gamma, so threshold live B_h rows against head max entry
                max_rn = max(float(np.max(np.abs(ly.B[h, i]))) for i in live_q)
                if max_rn > 0.0:
                    thr = w_tol * max_rn
                    for i in live_q:
                        row = ly.B[h, i]
                        row[np.abs(row) < thr] = 0.0
        if ly.mixer == "bgdn":
            _thresh_arr(ly.a_read)
            _thresh_arr(ly.b_read)
            _thresh_arr(ly.q_conv)
            _thresh_arr(ly.k_conv)
            _thresh_arr(ly.v_conv)
    return c


def _prepare_sparsify_norms(
    lst: Listing,
    base_prep: PreparedListing,
    *,
    layer_set: set[int] | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    list[dict[str, torch.Tensor | None]],
]:
    """Precompute per-row L∞ max norms for streaming Stage 4b weight-threshold trials."""
    dev = base_prep.device

    def _row_nrm(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None or t.numel() == 0:
            return None
        if t.dtype in (torch.bfloat16, torch.float16) and t.ndim >= 2 and t.numel() > 4_000_000:
            cols = int(t.shape[-1])
            t_2d = t.reshape(-1, cols)
            n_rows = int(t_2d.shape[0])
            out_n = torch.empty((*t.shape[:-1], 1), dtype=torch.float32, device=t.device)
            out_2d = out_n.reshape(n_rows, 1)
            row_chunk = 4096
            for r0 in range(0, n_rows, row_chunk):
                r1 = min(n_rows, r0 + row_chunk)
                out_2d[r0:r1] = t_2d[r0:r1].float().abs().amax(dim=-1, keepdim=True)
            return out_n
        return t.float().abs().amax(dim=-1, keepdim=True)

    if layer_set is None:
        emb_nrm = _row_nrm(base_prep.embed)
        pos_nrm = _row_nrm(base_prep.pos)
        vb_nrm = _row_nrm(base_prep.val_bias)
        reads_nrm = _row_nrm(base_prep.reads)
        ro_q_src = base_prep.readout_router_q_acc if base_prep.readout_router_q_acc is not None else base_prep.readout_router_q
        ro_q_nrm = _row_nrm(ro_q_src)
    else:
        emb_nrm = pos_nrm = vb_nrm = reads_nrm = ro_q_nrm = None

    layer_nrms: list[dict[str, torch.Tensor | None]] = []
    for l_i, (ly, pl) in enumerate(zip(lst.layers, base_prep.layers)):
        if layer_set is not None and l_i not in layer_set:
            layer_nrms.append({
                "ar_q": None,
                "mr_q": None,
                "W_g": None,
                "W_v": None,
                "Wo": None,
                "W_q": None,
                "W_k": None,
                "B": None,
                "W_all": None,
                "qkv_conv": None,
                "B_rn": None,
                "W_gu": None,
                "W_d": None,
            })
            continue
        ar_q_src = pl.attn_router_q_acc if pl.attn_router_q_acc is not None else pl.attn_router_q
        mr_q_src = pl.mlp_router_q_acc if pl.mlp_router_q_acc is not None else pl.mlp_router_q
        info: dict[str, torch.Tensor | None] = {
            "ar_q": _row_nrm(ar_q_src),
            "mr_q": _row_nrm(mr_q_src),
        }
        if pl.mixer_alive:
            if ly.mixer == "btga":
                info["W_g"] = _row_nrm(pl.W_g_sub)
                info["W_v"] = _row_nrm(pl.W_v_sub)
                info["Wo"] = _row_nrm(pl.Wo_sub)
                if not pl.all_uniform:
                    info["W_q"] = _row_nrm(pl.W_q_sub)
                    info["W_k"] = _row_nrm(pl.W_k_sub)
                    lh = list(pl.live_heads)
                    lq = list(pl.live_q_cols)
                    if lh and lq:
                        b_full_nrm = np.max(np.abs(ly.B[lh][:, lq]), axis=-1, keepdims=True).astype(np.float32)
                        info["B"] = torch.as_tensor(np.ascontiguousarray(b_full_nrm), dtype=torch.float32, device=dev)
                    else:
                        info["B"] = None
            else:
                info["W_all"] = _row_nrm(pl.W_all_sub)
                info["W_g"] = _row_nrm(pl.W_g_sub)
                info["Wo"] = _row_nrm(pl.Wo_sub)
                info["qkv_conv"] = _row_nrm(pl.qkv_conv_sub)
                info["B_rn"] = (
                    None if (pl.B_sub is None or pl.B_sub.numel() == 0) else pl.B_sub.float().abs().amax(dim=-1)
                )
        if pl.mlp_alive:
            info["W_gu"] = _row_nrm(pl.W_mlp_gu_sub)
            info["W_d"] = _row_nrm(pl.W_mlp_d_sub)
        layer_nrms.append(info)
    return emb_nrm, pos_nrm, vb_nrm, reads_nrm, ro_q_nrm, layer_nrms


@torch.no_grad()
def _streaming_sparsify_forward(
    lst: Listing,
    x: torch.Tensor,
    base_prep: PreparedListing,
    w_tol: float,
    norms: tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[dict[str, torch.Tensor | None]],
    ],
    *,
    return_hidden: bool = False,
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """M2: streaming layer-by-layer weight-thresholded forward on GPU (peak extra VRAM = 1 layer)."""
    emb_nrm, pos_nrm, vb_nrm, reads_nrm, ro_q_nrm, layer_nrms = norms
    dev, dt = base_prep.device, base_prep.dtype
    d_m = lst.d
    B_s, T_s = x.shape
    L_s = lst.n_layers
    last_s = lst.readout == "last"
    use_br_s = lst.routing_block_size > 0
    K_br_s = lst.routing_block_size
    br_acc_dt_s = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
    cmask_s = causal_mask(T_s, dev) if lst.causal else None
    every_s = slice(None)

    def _t_mask(t: torch.Tensor | None, nrm: torch.Tensor | None) -> torch.Tensor | None:
        if t is None or nrm is None:
            return t
        if t.dtype in (torch.bfloat16, torch.float16) and t.ndim >= 2 and t.numel() > 4_000_000:
            cols = int(t.shape[-1])
            t_2d = t.reshape(-1, cols)
            nrm_2d = nrm.reshape(-1, 1)
            n_rows = int(t_2d.shape[0])
            out_t = torch.empty(t.shape, dtype=t.dtype, device=t.device)
            out_2d = out_t.reshape(n_rows, cols)
            row_chunk = 4096
            for r0 in range(0, n_rows, row_chunk):
                r1 = min(n_rows, r0 + row_chunk)
                tc = t_2d[r0:r1]
                out_2d[r0:r1] = torch.where(tc.float().abs() < w_tol * nrm_2d[r0:r1], 0, tc)
            return out_t
        return torch.where(t.float().abs() < w_tol * nrm, 0, t)

    if lst.vocab is not None:
        r = _t_mask(base_prep.embed[x], emb_nrm[x] if emb_nrm is not None else None)
    else:
        emb0 = _t_mask(base_prep.embed[:1], emb_nrm[:1] if emb_nrm is not None else None)[0]
        r = x.to(dt)[..., None] * emb0
    assert r is not None
    if lst.val_bias is not None:
        vb_t = _t_mask(base_prep.val_bias, vb_nrm)
        assert vb_t is not None
        r = r + vb_t.expand(B_s, T_s, d_m)
        del vb_t
    if lst.pos_embed and base_prep.pos is not None:
        pos_t = _t_mask(base_prep.pos[:T_s], pos_nrm[:T_s] if pos_nrm is not None else None)
        assert pos_t is not None
        r = r + pos_t.expand(B_s, T_s, d_m)
        del pos_t

    bank_sources: list[torch.Tensor] = []
    bank_inv_rms: list[torch.Tensor] = []
    cell_partial: torch.Tensor | None = None

    def _append_bank_s(s_t: torch.Tensor) -> None:
        s_acc = s_t if s_t.dtype == br_acc_dt_s else s_t.to(br_acc_dt_s)
        s_inv = torch.rsqrt(s_acc.square().mean(dim=-1) + EPS)
        bank_sources.append(s_t)
        bank_inv_rms.append(s_inv)

    def _route_cached_s(
        at_s: slice,
        rq: torch.Tensor,
        rb: torch.Tensor,
        *,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if at_s == every_s:
            return _route_bank(bank_sources, rq, rb, cached=(bank_inv_rms,), extra=extra)
        s_sl = [s_t[:, at_s] if s_t.shape[1] > 1 else s_t for s_t in bank_sources]
        inv_sl = [iv_t[:, at_s] if iv_t.shape[1] > 1 else iv_t for iv_t in bank_inv_rms]
        return _route_bank(s_sl, rq, rb, cached=(inv_sl,), extra=extra)

    if use_br_s:
        _append_bank_s(r)

    for l_i, (ly, pl, info) in enumerate(zip(lst.layers, base_prep.layers, layer_nrms)):
        D_l = ly.head_dim
        M_l = ly.mlp.shape[0]
        at = slice(-1, None) if (last_s and l_i == L_s - 1) else every_s
        Tq = 1 if at != every_s else T_s
        is_last_only = last_s and l_i == L_s - 1
        opens = use_br_s and (l_i % K_br_s == 0)

        if use_br_s:
            ar_q_base = pl.attn_router_q_acc if pl.attn_router_q_acc is not None else pl.attn_router_q
            if ly.attn_router is not None and ar_q_base is not None and pl.attn_router_b is not None:
                ar_q = _t_mask(ar_q_base, info["ar_q"])
                assert ar_q is not None
                rq = ar_q if ar_q.dtype == br_acc_dt_s else ar_q.to(br_acc_dt_s)
                r = _route_cached_s(every_s, rq, pl.attn_router_b, extra=None if opens else cell_partial)
                del ar_q, rq
            else:
                attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
                r = sum(attn_srcs[1:], attn_srcs[0])

        r_attn_in = r
        attn_write_br: torch.Tensor | None = None
        if not pl.mixer_alive:
            r = r[:, at]
        else:
            nr = F.rms_norm(r, (d_m,), None, EPS)
            Hl = len(pl.live_heads)
            if ly.mixer == "btga":
                Ol = len(pl.live_ov_cols)
                W_g = _t_mask(pl.W_g_sub, info["W_g"])
                W_v = _t_mask(pl.W_v_sub, info["W_v"])
                assert W_g is not None and W_v is not None
                g_pre = nr[:, at] @ W_g.T
                v = (nr @ W_v.T).reshape(B_s, T_s, Hl, Ol)
                del W_g, W_v
                if pl.all_uniform:
                    if not lst.causal or is_last_only:
                        o = v.mean(dim=1, keepdim=True).expand(B_s, Tq, Hl, Ol)
                    else:
                        denom = torch.arange(1, T_s + 1, device=dev, dtype=dt).view(1, T_s, 1, 1)
                        o = v.cumsum(dim=1) / denom
                else:
                    Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
                    W_q = _t_mask(pl.W_q_sub, info["W_q"])
                    W_k = _t_mask(pl.W_k_sub, info["W_k"])
                    assert W_q is not None and W_k is not None
                    q_act = F.silu((nr[:, at] @ W_q.T).reshape(B_s, Tq, Hl, Ql))
                    if Ql == D_l:
                        q = F.rms_norm(q_act, (D_l,), None, EPS) * pl.gamma_sub
                    else:
                        q_f = q_act.float() if q_act.dtype in (torch.bfloat16, torch.float16) else q_act
                        q = (q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) * (1.0 / D_l) + EPS)).to(q_act.dtype) * pl.gamma_sub
                    k_act = F.silu((nr @ W_k.T).reshape(B_s, T_s, Hl, Kl))
                    if Kl == D_l:
                        k = F.rms_norm(k_act, (D_l,), None, EPS)
                    else:
                        k_f = k_act.float() if k_act.dtype in (torch.bfloat16, torch.float16) else k_act
                        k = (k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) * (1.0 / D_l) + EPS)).to(k_act.dtype)
                    if pl.B_sub is not None and info["B"] is not None:
                        q_live = (W_q.view(Hl, Ql, d_m) != 0).any(dim=-1, keepdim=True)
                        B_t = torch.where(
                            q_live & (pl.B_sub.float().abs() < w_tol * info["B"]),
                            torch.zeros_like(pl.B_sub),
                            pl.B_sub,
                        )
                    else:
                        B_t = pl.B_sub
                    del W_q, W_k
                    q_h = torch.matmul(q.transpose(1, 2), B_t)
                    del B_t
                    if (
                        (
                            (dev.type == "cuda" and dt in (torch.bfloat16, torch.float16))
                            or (dev.type == "mps" and dt == torch.float32)
                        )
                        and not is_last_only
                        and T_s >= 32
                    ):
                        o = F.scaled_dot_product_attention(
                            q_h, k.transpose(1, 2), v.transpose(1, 2),
                            is_causal=lst.causal, scale=1.0 / math.sqrt(D_l),
                        ).transpose(1, 2)
                    else:
                        sc = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D_l))
                        if lst.causal and cmask_s is not None:
                            sc = sc.masked_fill(cmask_s[at], float("-inf"))
                        o = torch.matmul(sc.softmax(-1), v.transpose(1, 2)).transpose(1, 2)
                act = torch.sigmoid(g_pre) * o.reshape(B_s, Tq, Hl * Ol)
                Wo = _t_mask(pl.Wo_sub, info["Wo"])
                assert Wo is not None
                attn_write_br = act @ Wo
                del Wo, act, o, g_pre, v
                r = r[:, at] + attn_write_br
            else:  # bgdn
                HlD = Hl * D_l
                W_all = _t_mask(pl.W_all_sub, info["W_all"])
                W_g = _t_mask(pl.W_g_sub, info["W_g"])
                qkv_conv = _t_mask(pl.qkv_conv_sub, info["qkv_conv"])
                assert W_all is not None and W_g is not None and qkv_conv is not None
                all_lin = nr @ W_all.T
                qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                g_pre = nr[:, at] @ W_g.T
                if pl.B_sub is not None and info["B_rn"] is not None:
                    q_live = (W_all[:HlD].view(Hl, D_l, d_m) != 0).any(dim=-1)
                    max_rn = torch.where(
                        q_live, info["B_rn"], torch.zeros_like(info["B_rn"])
                    ).amax(dim=-1, keepdim=True).unsqueeze(-1)
                    B_t = torch.where(
                        q_live.unsqueeze(-1) & (pl.B_sub.float().abs() < w_tol * max_rn),
                        torch.zeros_like(pl.B_sub),
                        pl.B_sub,
                    )
                else:
                    B_t = pl.B_sub
                del W_all, W_g
                q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                    qkv_lin, qkv_conv, n_heads=Hl, head_dim=D_l, eps=EPS
                )
                del qkv_conv, qkv_lin
                if (not is_last_only) and dt != torch.float64 and should_use_fla_gdn(dev, T_s, D_l):
                    B_q = B_t if B_t.dtype == q_full.dtype else B_t.to(q_full.dtype)
                    q_routed = torch.matmul(q_full.transpose(1, 2), B_q).transpose(1, 2)
                    out_raw, _ = fla_gdn_recurrence(
                        q=q_routed,
                        k=k,
                        v=v_act,
                        scale=D_l**-0.5,
                        b_logits=raw_b,
                        raw_decay=raw_a,
                        A_log=pl.A_log_sub,
                        dt_bias=pl.dt_bias_sub,
                        output_final_state=False,
                    )
                else:
                    q = q_full[:, at]
                    decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
                    beta = 2.0 * torch.sigmoid(
                        raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                    )
                    B_q = B_t if B_t.dtype == q.dtype else B_t.to(q.dtype)
                    q_h = torch.matmul(q.transpose(1, 2), B_q)
                    out_raw, _ = gdn_recurrence(
                        q_h,
                        k.transpose(1, 2),
                        v_act.transpose(1, 2),
                        None,
                        beta.transpose(1, 2),
                        scale=D_l**-0.5,
                        decay_h=decay.transpose(1, 2),
                        b_logits=raw_b,
                        raw_decay=raw_a,
                        A_log=pl.A_log_sub,
                        dt_bias=pl.dt_bias_sub,
                        last_only=is_last_only,
                    )
                del B_t
                o = F.rms_norm(out_raw, (D_l,), None, EPS)
                if o.dtype != dt:
                    o = o.to(dt)
                act = torch.sigmoid(g_pre) * o.reshape(B_s, Tq, HlD)
                Wo = _t_mask(pl.Wo_sub, info["Wo"])
                assert Wo is not None
                attn_write_br = act @ Wo
                del Wo, act, o, out_raw, g_pre, q_full, k, v_act
                r = r[:, at] + attn_write_br

        if inject_resid and (l_i, "attn") in inject_resid:
            inj_a = inject_resid[(l_i, "attn")]
            if inj_a.device != dev or inj_a.dtype != dt:
                inj_a = inj_a.to(device=dev, dtype=dt)
            if inj_a.ndim == 1:
                inj_a = inj_a.view(1, 1, int(inj_a.shape[0]))
            elif inj_a.ndim == 2:
                inj_a = inj_a.unsqueeze(0)
            if inj_a.shape[1] != Tq and Tq == 1:
                inj_a = inj_a[:, -1:]
            if use_br_s and tuple(inj_a.shape[:2]) != (B_s, Tq):
                inj_a = inj_a.expand(B_s, Tq, d_m)
            attn_write_br = inj_a if attn_write_br is None else (attn_write_br + inj_a)
            if not use_br_s:
                r = r + inj_a

        if use_br_s:
            aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r_attn_in[:, at])
            cell_partial = aw if opens else (cell_partial[:, at] + aw)

        mlp_write_br: torch.Tensor | None = None
        if M_l:
            if use_br_s:
                mr_q_base = pl.mlp_router_q_acc if pl.mlp_router_q_acc is not None else pl.mlp_router_q
                if ly.mlp_router is not None and mr_q_base is not None and pl.mlp_router_b is not None:
                    mr_q = _t_mask(mr_q_base, info["mr_q"])
                    assert mr_q is not None
                    rq = mr_q if mr_q.dtype == br_acc_dt_s else mr_q.to(br_acc_dt_s)
                    r = _route_cached_s(at, rq, pl.mlp_router_b, extra=cell_partial)
                    del mr_q, rq
                else:
                    mlp_srcs = [*[s_t[:, at] for s_t in bank_sources], cell_partial]
                    r = sum(mlp_srcs[1:], mlp_srcs[0])
            if pl.mlp_alive:
                Ml = len(pl.live_mlp)
                W_gu = _t_mask(pl.W_mlp_gu_sub, info["W_gu"])
                W_d = _t_mask(pl.W_mlp_d_sub, info["W_d"])
                assert W_gu is not None and W_d is not None
                gate, up = (F.rms_norm(r, (d_m,), None, EPS) @ W_gu.T).split(Ml, -1)
                mlp_write_br = (F.silu(gate) * up) @ W_d
                del W_gu, W_d, gate, up
                r = r + mlp_write_br

        if inject_resid and (l_i, "mlp") in inject_resid:
            inj_m = inject_resid[(l_i, "mlp")]
            if inj_m.device != dev or inj_m.dtype != dt:
                inj_m = inj_m.to(device=dev, dtype=dt)
            if inj_m.ndim == 1:
                inj_m = inj_m.view(1, 1, int(inj_m.shape[0]))
            elif inj_m.ndim == 2:
                inj_m = inj_m.unsqueeze(0)
            if inj_m.shape[1] != Tq and Tq == 1:
                inj_m = inj_m[:, -1:]
            if use_br_s and tuple(inj_m.shape[:2]) != (B_s, Tq):
                inj_m = inj_m.expand(B_s, Tq, d_m)
            mlp_write_br = inj_m if mlp_write_br is None else (mlp_write_br + inj_m)
            if not use_br_s:
                r = r + inj_m

        if use_br_s:
            if mlp_write_br is not None:
                cell_partial = cell_partial + mlp_write_br
            if (l_i + 1) % K_br_s == 0 or l_i == L_s - 1:
                _append_bank_s(cell_partial)
                cell_partial = None

    if use_br_s:
        at_f = slice(-1, None) if last_s else every_s
        ro_q_base = base_prep.readout_router_q_acc if base_prep.readout_router_q_acc is not None else base_prep.readout_router_q
        if lst.readout_router is not None and ro_q_base is not None and base_prep.readout_router_b is not None:
            ro_q = _t_mask(ro_q_base, ro_q_nrm)
            assert ro_q is not None
            rq = ro_q if ro_q.dtype == br_acc_dt_s else ro_q.to(br_acc_dt_s)
            r = _route_cached_s(at_f, rq, base_prep.readout_router_b)
            del ro_q, rq
        else:
            final_srcs = [s_t[:, at_f] if s_t.shape[1] > 1 and at_f != every_s else s_t for s_t in bank_sources]
            r = sum(final_srcs[1:], final_srcs[0])

    if inject_resid:
        for out_key in ((None, "output"), (-1, "output")):
            inj_o = inject_resid.get(out_key)
            if inj_o is not None:
                if inj_o.device != dev or inj_o.dtype != dt:
                    inj_o = inj_o.to(device=dev, dtype=dt)
                if inj_o.ndim == 1:
                    inj_o = inj_o.view(1, 1, int(inj_o.shape[0]))
                elif inj_o.ndim == 2:
                    inj_o = inj_o.unsqueeze(0)
                Tq_o = int(r.shape[1])
                if inj_o.shape[1] != Tq_o and Tq_o == 1:
                    inj_o = inj_o[:, -1:]
                r = r + inj_o

    nr_out = F.rms_norm(r, (d_m,), None, EPS)
    reads_t = _t_mask(base_prep.reads, reads_nrm)
    assert reads_t is not None
    if return_hidden:
        hid_w = nr_out if lst.readout == "all" else nr_out[:, -1:]
        return hid_w, reads_t
    logits_w = nr_out @ reads_t.T
    del reads_t
    res_out = logits_w if lst.readout == "all" else logits_w[:, -1]
    return res_out, None


def _stage_sparsify_compact(
    lst: Listing,
    ok_fn,
    *,
    compact: bool = True,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 4b: Relative weight sparsification (vectors, live `B_h` rows, bGDN convs) + optional
    exact contiguous unit/head compaction."""
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    low_prec = ev is not None and ev.dtype in (torch.bfloat16, torch.float16)
    # Before weight thresholding, prune softmax-invariant near-constant columns of `reads` (out > 1)
    if layer_set is None and not (ev is not None and ev.scalar) and lst.out > 1 and lst.reads.any():
        if ev is not None and ev.cur_prep is not None and ev.cur_lst is lst:
            r_t = ev.cur_prep.reads
            n_r, d_r = int(r_t.shape[0]), int(r_t.shape[1])
            r_dt = torch.float64 if r_t.device.type == "cuda" else torch.float32
            r_sum = torch.zeros(d_r, dtype=r_dt, device=r_t.device)
            for v0 in range(0, n_r, 8192):
                r_sum += r_t[v0 : v0 + 8192].to(r_dt).sum(dim=0)
            r_mu_t = r_sum / float(n_r)
            r_ss = torch.zeros(d_r, dtype=r_dt, device=r_t.device)
            for v0 in range(0, n_r, 8192):
                diff_v = r_t[v0 : v0 + 8192].to(r_dt) - r_mu_t
                r_ss += diff_v.square().sum(dim=0)
            r_mu = r_mu_t.detach().cpu().to(torch.float64).numpy()
            r_sd = (r_ss / float(n_r)).sqrt().detach().cpu().to(torch.float64).numpy()
            del r_sum, r_mu_t, r_ss
        else:
            r_mu = lst.reads.mean(axis=0, dtype=np.float64)
            r_sd = lst.reads.std(axis=0, dtype=np.float64)
        abs_mu = np.abs(r_mu)
        const_cols = np.flatnonzero((abs_mu > 1e-6) & (r_sd < 0.05 * abs_mu))
        if len(const_cols) > 0:
            order_c = np.argsort(r_sd[const_cols] / abs_mu[const_cols], kind="stable")
            const_cols = const_cols[order_c]

            def _try_const_cols(sub: list[int]) -> Listing | None:
                c_rc = lst.copy(layers=set(), copy_io=False)
                c_rc.reads = lst.reads.copy()
                c_rc.reads[:, sub] = 0.0
                return c_rc if _ok(ok_fn, c_rc, start_site="output") else None

            def _commit_const_cols(_sub: list[int], c_rc: Listing) -> None:
                nonlocal lst
                lst = c_rc
                _accept(ok_fn, lst, start_site="output")

            _accept_split_batch(const_cols.tolist(), _try_const_cols, _commit_const_cols)

    if ev is not None:
        # Run all 7 bisection weight-threshold trials directly on GPU via streaming layer-masked
        # forward (peak extra VRAM = 1 layer, zero CPU Listing.copy()), applying CPU _thresh_listing ONCE!
        base_prep = ev.ensure_prep(lst, logits_only=True)
        frac_w = ok_fn.frac
        norms = _prepare_sparsify_norms(lst, base_prep, layer_set=layer_set)

        lo_w, hi_w = 0.0, 0.35
        best_tol: float | None = None
        for _ in range(7):
            mid_w = 0.5 * (lo_w + hi_w)
            res_w, reads_w = _streaming_sparsify_forward(
                lst,
                ev.x,
                base_prep,
                mid_w,
                norms,
                return_hidden=ev._chunked_kl,
                inject_resid=ev.inject_resid,
            )
            if ev._chunked_kl:
                assert reads_w is not None
                reads_same_w = (reads_w is ev._ref_W_U) or (
                    reads_w is base_prep.reads and lst.reads is ev._ref_reads_arr
                )
                ok_w = ev._eval_hidden(
                    res_w,
                    reads_w,
                    None,
                    reads_same=reads_same_w,
                    frac=frac_w,
                    start_site=None,
                    edit_layer=None,
                    prep_c=None,
                )
            else:
                ok_w = ev._eval_logits(
                    res_w, None, frac=frac_w, start_site=None, edit_layer=None, prep_c=None
                )
            if ok_w:
                best_tol = mid_w
                lo_w = mid_w
            else:
                hi_w = mid_w
            del res_w, reads_w

        del base_prep, norms

        best_w = lst
        accepted = False
        if best_tol is not None:
            # Release old GPU/CPU model layers BEFORE verifying CPU `cand_w` so two 300M GPU models don't overlap!
            ev.release_prep(drop_io=True)
            cand_w = None
            for mult in (1.0, 0.85):
                cand_w = None
                cand_w = _thresh_listing(lst, best_tol * mult, layer_set=layer_set)
                cand_w = canonicalize_gauge(
                    cand_w,
                    center_reads=False,
                    rescale=(not low_prec),
                    _copy_io=False,
                    in_place=True,
                    layers=layer_set,
                )
                if compact:
                    cand_w = _compact_units(cand_w, in_place=True, layer_set=layer_set)
                if _ok(ok_fn, cand_w):
                    best_w = cand_w
                    _accept(ok_fn, best_w)
                    accepted = True
                    break
            if not accepted:
                cand_w = None
        if not accepted:
            cand_nc = canonicalize_gauge(
                lst, center_reads=False, rescale=(not low_prec), _copy_io=False, layers=layer_set
            )
            if compact:
                cand_nc = _compact_units(cand_nc, in_place=True, layer_set=layer_set)
            ev.release_prep(drop_io=True)
            if _ok(ok_fn, cand_nc):
                best_w = cand_nc
                _accept(ok_fn, best_w)
            elif (
                not low_prec
                and not ev.scalar
                and ev._ext_ref_logits is None
                and ev.max_kl is not None
                and ev.max_kl < 0.0
                and ev._last_metrics[1] is not None
                and ev._last_metrics[1] <= 1e-12
                and (ev._last_metrics[2] is None or ev._last_metrics[2] <= 1e-12)
            ):
                # Impossible negative KL budget (used to disable all lossy `w_tol` trials):
                # still allow exact 0-KL canonicalization/compaction cleanup.
                best_w = cand_nc
            else:
                best_w = lst
        return best_w

    lo_w, hi_w, best_w = 0.0, 0.35, lst
    for _ in range(7):
        mid_w = 0.5 * (lo_w + hi_w)
        cand = _thresh_listing(lst, mid_w, layer_set=layer_set)
        if _ok(ok_fn, cand):
            best_w = cand
            lo_w = mid_w
        else:
            hi_w = mid_w
    if best_w is not lst:
        cand_w = canonicalize_gauge(best_w, center_reads=False, _copy_io=False, layers=layer_set)
        if compact:
            cand_w = _compact_units(cand_w, layer_set=layer_set)
        if _ok(ok_fn, cand_w):
            return cand_w
        if compact:
            cand_c = _compact_units(best_w, layer_set=layer_set)
            if _ok(ok_fn, cand_c):
                return cand_c
        return best_w
    cand_nc = canonicalize_gauge(lst, center_reads=False, _copy_io=False, layers=layer_set)
    if compact:
        cand_nc = _compact_units(cand_nc, in_place=True, layer_set=layer_set)
    if _ok(ok_fn, cand_nc):
        return cand_nc
    if compact:
        cand_c = _compact_units(lst, layer_set=layer_set)
        if _ok(ok_fn, cand_c):
            return cand_c
    # Bit-exact 0-ULP zombie `v_conv` cleanup (dead `v_read == 0` produces identical 0.0 output).
    z_layers = [
        l_i
        for l_i, ly in enumerate(lst.layers)
        if (layer_set is None or l_i in layer_set)
        and ly.mixer == "bgdn"
        and ly.v_conv is not None
        and ((~ly.ov[:, :, 1].any(axis=-1)) & ly.v_conv.any(axis=-1)).any()
    ]
    if z_layers:
        out_z = lst.copy(layers=set(z_layers), copy_io=False)
        for l_i in z_layers:
            ly = out_z.layers[l_i]
            dead_v = ~ly.ov[:, :, 1].any(axis=-1)
            ly.v_conv[dead_v] = 0.0
        return out_z
    return lst

