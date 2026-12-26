"""Multi-band peeling loop (`peel_loop`), probe-driven peeling (`peel_with_probes`), and prompt driver."""

from __future__ import annotations

import inspect
import math
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

import tga_algzoo.decompile as dec_mod
from tga_algzoo import metrics_kl
from tga_algzoo.analysis import lens
from tga_algzoo.decompile import ledger as ledger_mod, lifters as lifters_mod
from tga_algzoo.etaoin import interp, simplify as simp_mod
from tga_algzoo.runtime import resolve_eval_device_dtype

try:
    from tga_algzoo.analysis import stream_mine
except ImportError:  # pragma: no cover
    stream_mine = None  # type: ignore[assignment]

from .bridges import (
    Hotspot,
    PeelConfig,
    _band_peel_cfg,
    _call_eval_bindings_env,
    _effective_tail_cap,
    _interpret_logits_chunked,
    _is_post_draft,
    _precompute_lse,
    _resolve_peel_cfg,
)
from .checkpoint import DecompileCheckpoint, compact_checkpoint
from .commit import _PeelCache, _commit_circuit_if_cum_ok, _ensure_prep_orig
from .prune import _unit_site, _units_dof, prune_dead_remainder
from .search import bounded_circuit_search
from .step import peel_step


def _call_peel_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Dispatch `peel_step` via package namespace so test monkeypatches on `peel.peel_step` apply."""
    pkg = sys.modules.get(__package__)
    fn = getattr(pkg, "peel_step", None) if pkg is not None else None
    return (fn if fn is not None else peel_step)(*args, **kwargs)


def peel_loop(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    max_outer_rounds: int = 2,
    max_passes_per_band: int = 1,
    simplify_every_n_bands: int | None = None,
    run_simplify_remainder: bool = False,
    x_stream: torch.Tensor | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Bottom-up, layer-stratified decompile–simplify loop modeled on `simplify.py`.

    Runs mandatory tight initial simplification on `ckpt.remainder` (keeping `ckpt.orig` untouched
    and accounting for `simplified_removed_units` separately from `peeled_units`), optionally mines
    a streaming corpus `x_stream` ONCE across all layers, and sweeps layer bands bottom-up so early
    representations are peeled and committed before downstream layers are lifted.
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    L = ckpt.orig.n_layers
    band = max(1, int(layers_per_band))
    bands = [(lo, min(L, lo + band)) for lo in range(0, L, band)]
    vs = max(1, int(x.shape[0]) // 2)
    T_all = int(x.shape[1])
    sweep_logs: list[dict[str, Any]] = []
    tot_dead_ov = 0
    tot_dead_mlp = 0
    tot_dead_heads = 0
    tot_dead_routers = 0

    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        simplify_initial_info = ckpt.simplify_initial(x[:vs], cfg=pcfg, device=dev, dtype=dt)

    # Thread one cross-band cache across all bands and outer sweeps!
    loop_cache = _PeelCache()
    use_hidden_kl_loop = ckpt.orig.out >= 4096

    def _mine_stream(*, layers: list[int] | None = None) -> Any | None:
        if x_stream is None:
            return None
        if loop_cache.prep_rem is None:
            loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
        sm_mod = stream_mine
        if sm_mod is None:
            from tga_algzoo.analysis import stream_mine as sm_mod
        has_pre_bridges = any((not _is_post_draft(c)) and c.bridges for c in ckpt.circuits)
        mine_kw: dict[str, Any] = {
            "prepared": loop_cache.prep_rem,
            "chunk_size": max(32, int(pcfg.chunk_size)),
            "device": dev,
            "dtype": dt,
        }
        if "inject_fn" in inspect.signature(sm_mod.mine_streaming_corpus).parameters:
            mine_kw["inject_fn"] = (
                (lambda s, e: ckpt.eval_inject_chunk(
                    x_stream[s:e], max_one_hot=pcfg.max_discrete_table,
                    encode_token=encode_token, inj_dev=dev, inj_dt=dt,
                ))
                if has_pre_bridges
                else None
            )
        elif has_pre_bridges:
            _, inj_stream = ckpt._get_cached_env_and_inject(
                x_stream, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                inj_dev=torch.device("cpu"), inj_dt=torch.float32,
            )
            mine_kw["inject_resid"] = inj_stream or None
        else:
            mine_kw["inject_resid"] = None
        if layers is not None:
            mine_kw["layers"] = layers
        return sm_mod.mine_streaming_corpus(ckpt.remainder, x_stream, **mine_kw)

    def _remine_stream_after_band(cur_stats: Any | None, hi_layer: int) -> Any | None:
        if x_stream is None or hi_layer >= L:
            return cur_stats
        sm_mod = stream_mine
        if sm_mod is None:
            from tga_algzoo.analysis import stream_mine as sm_mod
        merge_fn = getattr(sm_mod, "merge_stream_stats", None)
        if merge_fn is not None and cur_stats is not None:
            upper_stats = _mine_stream(layers=list(range(hi_layer, L)))
            if upper_stats is not None:
                return merge_fn(cur_stats, upper_stats)
            return cur_stats
        return _mine_stream()

    stream_stats: Any | None = _mine_stream()

    def _refresh_rs_lenses_if_needed(*, force: bool = False) -> None:
        if (
            loop_cache.cached_rs_lenses is None
            or ckpt.remainder.n_layers < 1
            or (decompile_cfg is not None and not decompile_cfg.fit_rs_lens)
        ):
            return
        if not force and (len(ckpt.peeled_units) - loop_cache.rs_peeled_at_fit) < max(1, int(0.05 * ckpt._total_orig_units)):
            return
        n_rs_docs = min(vs, 16)
        n_rs_seq = min(T_all, 128)
        _, inj_all = ckpt._get_cached_env_and_inject(
            x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=torch.device("cpu"), inj_dt=torch.float32,
        )
        inj_rs: dict[tuple[int, str], torch.Tensor] | None = None
        if inj_all:
            inj_rs = {
                k_r: (v_r[:n_rs_docs, :n_rs_seq] if v_r.ndim == 3 else v_r).to(device=dev, dtype=dt)
                for k_r, v_r in inj_all.items()
            }
        n_probes_rs = min(ckpt.remainder.d, 128) if ckpt.remainder.d >= 256 else None
        loop_cache.cached_rs_lenses = lens.fit_rs_lenses(
            ckpt.remainder,
            x[:n_rs_docs, :n_rs_seq].to(dev),
            device=dev,
            dtype=dt,
            skip_first=min(4, max(0, T_all // 8)) if T_all >= 16 else 0,
            max_docs=n_rs_docs,
            max_seq=n_rs_seq,
            inject_resid=inj_rs,
            n_probes=n_probes_rs,
        )
        loop_cache.rs_peeled_at_fit = len(ckpt.peeled_units)
        loop_cache.site_metric_cache.clear()

    def _tight_simplify_remainder(
        *,
        layers: tuple[int, int] | None = None,
        cur_kl_hint: float | None = None,
    ) -> dict[str, Any]:
        if loop_cache.cur_fid is not None:
            cur_kl_before = float(loop_cache.cur_fid.get("cum_kl", 0.0))
        elif cur_kl_hint is not None:
            cur_kl_before = float(cur_kl_hint)
        else:
            cur_kl_before = 0.0
        rem_kl_headroom = max(0.0, float(pcfg.max_cum_kl) - cur_kl_before)
        if ckpt.orig.out > 1 and rem_kl_headroom < 0.002:
            return {
                "accepted": False,
                "skipped": True,
                "reason": "low_kl_headroom",
                "layers": list(layers) if layers is not None else None,
                "removed_ov_mlp": 0,
            }
        before_u = ckpt.remainder_units
        x_cal = x[: min(vs, max(1, int(pcfg.chunk_size)))]
        prep_o = _ensure_prep_orig(loop_cache, ckpt, dev, dt)
        _, inj_cal = ckpt._get_cached_env_and_inject(
            x_cal, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=dev, inj_dt=dt,
        )
        simp_params = inspect.signature(simp_mod.simplify).parameters
        simp_kw: dict[str, Any] = {
            "max_kl": min(0.015, max(0.002, min(pcfg.max_step_kl_inc * 0.5, 0.25 * rem_kl_headroom))),
            "max_tail_kl": min(0.25, max(0.05, pcfg.max_step_kl_inc * 4.0)),
            "min_score": pcfg.simplify_min_score,
            "scalar": (ckpt.orig.out == 1),
            "max_rounds": 1,
            "prune_width": False,
            "inject_resid": inj_cal or None,
            "device": dev,
            "dtype": dt,
        }
        if "compact" in simp_params:
            simp_kw["compact"] = False
        if "layers" in simp_params and layers is not None:
            simp_kw["layers"] = layers
        if "coarse_frac_r0" in simp_params:
            simp_kw["coarse_frac_r0"] = 0.0
        s_res = simp_mod.simplify(ckpt.remainder, x_cal, **simp_kw)
        old_rem = ckpt.remainder
        reads_changed = not np.array_equal(s_res.listing.reads, old_rem.reads)
        cur_tail_before = float(loop_cache.cur_fid.get("cum_tail_kl", 0.0)) if loop_cache.cur_fid is not None else None
        ckpt.remainder = s_res.listing
        fid_s = ckpt.eval_cumulative_fidelity(
            x[vs:],
            orig_logits=loop_cache.orig_logits_val,
            orig_lse=loop_cache.orig_lse_val,
            orig_ent=loop_cache.orig_ent_val,
            orig_expw=(None if reads_changed else loop_cache.orig_expw_val),
            pos_mask=(None if pos_mask is None else pos_mask[vs:]),
            device=dev,
            dtype=dt,
            prepared_orig=prep_o,
            encode_token=encode_token,
            chunk_size=pcfg.chunk_size,
        )
        if ckpt.orig.out == 1:
            fid_ok = float(fid_s.get("cum_r2", 1.0 - fid_s["cum_kl"])) >= pcfg.min_cum_r2
        else:
            eff_tail_cap_s = _effective_tail_cap(pcfg.max_cum_tail_kl, cur_tail_before)
            fid_ok = (
                fid_s["cum_kl"] <= pcfg.max_cum_kl
                and fid_s["cum_tail_kl"] <= eff_tail_cap_s
            )
        if fid_ok:
            if reads_changed:
                loop_cache.orig_expw_val = None
            after_u = ckpt.remainder_units
            removed_u = max(0, before_u - after_u)
            ckpt.simplified_removed_units += removed_u
            fid_s["simplified_removed_units"] = ckpt.simplified_removed_units
            fid_s["live_after_simplify_units"] = ckpt.live_after_simplify_units
            fid_s["peeled_fraction"] = ckpt.peeled_fraction
            fid_s["peeled_of_orig"] = ckpt.peeled_of_orig
            fid_s["explained_fraction"] = ckpt.explained_fraction
            fid_s["total_explained_fraction"] = ckpt.total_explained_fraction
            # Remainder weights changed -> refresh remainder-derived caches (keep orig refs & prep_orig!)
            loop_cache.prep_rem = None
            loop_cache.cached_rs_lenses = None
            loop_cache.site_metric_cache.clear()
            loop_cache.cached_relp = None
            loop_cache.cached_hyb_run = None
            loop_cache.hyb_guard_run = None
            loop_cache.hyb_guard_logits = None
            loop_cache.cur_fid = fid_s
            loop_cache.shared_io.clear()
            loop_cache.failed_unit_sets.clear()
            out_acc: dict[str, Any] = {
                "accepted": True,
                "layers": list(layers) if layers is not None else None,
                "raw_units": s_res.report["raw"]["units"],
                "simplified_units": s_res.report["simplified"]["units"],
                "removed_ov_mlp": removed_u,
                "kl": s_res.report.get("kl"),
                "tail_kl": s_res.report.get("tail_kl"),
                "cum_kl": fid_s["cum_kl"],
                "cum_tail_kl": fid_s["cum_tail_kl"],
            }
            if "cum_r2" in fid_s:
                out_acc["cum_r2"] = fid_s["cum_r2"]
            return out_acc
        ckpt.remainder = old_rem
        out_rej: dict[str, Any] = {
            "accepted": False,
            "layers": list(layers) if layers is not None else None,
            "raw_units": s_res.report["raw"]["units"],
            "simplified_units": s_res.report["simplified"]["units"],
            "removed_ov_mlp": 0,
            "kl": s_res.report.get("kl"),
            "tail_kl": s_res.report.get("tail_kl"),
            "rejected_cum_kl": fid_s["cum_kl"],
            "rejected_cum_tail_kl": fid_s["cum_tail_kl"],
        }
        if "cum_r2" in fid_s:
            out_rej["rejected_cum_r2"] = fid_s["cum_r2"]
        return out_rej

    def _band_live_units(lo_b: int, hi_b: int) -> int:
        tot_b = 0
        for l_b in range(lo_b, hi_b):
            ly_b = ckpt.remainder.layers[l_b]
            tot_b += int(ly_b.ov[:, :, 2].any(axis=-1).sum())
            if ly_b.mlp.shape[0] > 0:
                tot_b += int(ly_b.mlp[:, 2].any(axis=-1).sum())
        return tot_b

    base_kl_loop = float(simplify_initial_info.get("kl", 0.0)) if (simplify_initial_info and not simplify_initial_info.get("skipped")) else 0.0
    base_tail_kl_loop = float(simplify_initial_info.get("tail_kl", 0.0)) if (simplify_initial_info and not simplify_initial_info.get("skipped")) else 0.0
    n_passes = max(1, int(max_passes_per_band))
    simp_every = int(simplify_every_n_bands) if (simplify_every_n_bands is not None and simplify_every_n_bands > 0) else None
    x_val_general = x[vs:]

    for outer in range(max(1, int(max_outer_rounds))):
        outer_commits = 0
        band_recs: list[dict[str, Any]] = []
        mid_simplifies: list[dict[str, Any]] = []
        bands_since_simp = 0
        commits_since_simp = 0
        hit_budget = False
        for b_idx, (lo, hi) in enumerate(bands):
            if ckpt.remainder_units == 0:
                break
            _refresh_rs_lenses_if_needed()
            band_live_before = _band_live_units(lo, hi)
            peeled_before_band = len(ckpt.peeled_units)
            band_cfg = _band_peel_cfg(
                pcfg, b_idx, len(bands),
                base_kl=base_kl_loop, base_tail_kl=base_tail_kl_loop,
            )
            band_commits = 0
            band_hit_cap = False
            for pass_i in range(n_passes):
                if ckpt.remainder_units == 0:
                    break
                rec = _call_peel_step(
                    ckpt, x, cfg=band_cfg, decompile_cfg=decompile_cfg,
                    pos_mask=pos_mask, layer_range=(lo, hi),
                    stream_stats=stream_stats,
                    decode_token=decode_token, encode_token=encode_token,
                    tokenizer=tokenizer, device=dev, dtype=dt,
                    _cache=loop_cache,
                )
                touched_p: set[int] = set()
                dead_info = prune_dead_remainder(ckpt.remainder, touched_out=touched_p)
                if touched_p:
                    # 0-ULP lossless dead-unit cascade never alters committed circuits or bridges!
                    ckpt.invalidate_remainder_units(invalidate_cache=False)
                if loop_cache.prep_rem is not None and touched_p:
                    np_p = loop_cache.prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
                    for tl in touched_p:
                        loop_cache.prep_rem.layers[tl] = np_p.layers[tl]
                tot_dead_ov += dead_info["dead_ov_channels"]
                tot_dead_mlp += dead_info["dead_mlp_units"]
                tot_dead_heads += dead_info["dead_heads"]
                tot_dead_routers += dead_info.get("dead_routers", 0)
                rec["pruned_dead"] = dead_info
                rec["band_pass"] = pass_i + 1
                rec["band_max_cum_kl"] = round(float(band_cfg.max_cum_kl), 5)
                rec["band_max_cum_tail_kl"] = round(float(band_cfg.max_cum_tail_kl), 5)
                band_recs.append(rec)
                n_c = len(rec.get("committed", ()))
                band_commits += n_c
                outer_commits += n_c
                cur_rec_kl = float(rec.get("cum_kl", 0.0))
                if cur_rec_kl >= pcfg.max_cum_kl * 0.95:
                    hit_budget = True
                    band_hit_cap = True
                    break
                if cur_rec_kl >= band_cfg.max_cum_kl * 0.95:
                    band_hit_cap = True
                    break
                if n_c == 0:
                    break

            # Stratified rare-tail peeling across ALL layers in `[lo, hi)` (decoupled from `(hi - lo) == 1`!)
            if (
                pcfg.peel_rare_tail
                and x_stream is not None
                and stream_stats is not None
                and ckpt.remainder_units > 0
                and not hit_budget
                and not band_hit_cap
            ):
                sm_mod = stream_mine
                if sm_mod is None:
                    from tga_algzoo.analysis import stream_mine as sm_mod
                build_rare_fn = getattr(sm_mod, "build_rare_unit_batches", None)
                if build_rare_fn is not None:
                    if loop_cache.prep_rem is None:
                        loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
                    prep_o_loop = _ensure_prep_orig(loop_cache, ckpt, dev, dt)
                    if use_hidden_kl_loop:
                        if loop_cache.orig_ent_val is None or loop_cache.orig_expw_val is None:
                            orig_hid_g = _interpret_logits_chunked(
                                ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                                prepared=prep_o_loop, return_hidden=True,
                            )
                            loop_cache.orig_ent_val, loop_cache.orig_expw_val = metrics_kl.precompute_hidden_kl_ref_from_hidden(
                                orig_hid_g, prep_o_loop.reads, cand_reads=loop_cache.prep_rem.reads,
                            )
                    else:
                        if loop_cache.orig_logits_val is None:
                            loop_cache.orig_logits_val = _interpret_logits_chunked(
                                ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                                prepared=prep_o_loop,
                            )
                        if loop_cache.orig_lse_val is None and loop_cache.orig_logits_val.shape[-1] > 1:
                            loop_cache.orig_lse_val = _precompute_lse(loop_cache.orig_logits_val)

                    orig_lg_g = loop_cache.orig_logits_val
                    orig_lse_g = loop_cache.orig_lse_val
                    orig_ent_g = loop_cache.orig_ent_val
                    orig_expw_g = loop_cache.orig_expw_val
                    rare_has_excl = "excluded_units" in inspect.signature(build_rare_fn).parameters

                    for l_rare in range(lo, hi):
                        if ckpt.remainder_units == 0 or hit_budget or band_hit_cap:
                            break
                        rare_kw: dict[str, Any] = {
                            "max_fire_rate": pcfg.rare_max_fire_rate,
                            "batch_docs": min(64, int(x_stream.shape[0])),
                            "max_batches": pcfg.rare_max_batches,
                            "seed": pcfg.seed + l_rare,
                        }
                        if rare_has_excl:
                            rare_kw["excluded_units"] = ckpt.peeled_units
                        rare_batches = build_rare_fn(x_stream, stream_stats, l_rare, **rare_kw)
                        for rb_idx, (rare_units, x_strat) in enumerate(rare_batches):
                            if ckpt.remainder_units == 0 or hit_budget or band_hit_cap:
                                break
                            if x_strat.ndim != 2 or int(x_strat.shape[0]) < 2:
                                continue
                            if rare_units and all(u in ckpt.peeled_units for u in rare_units):
                                continue
                            vs_s = int(x_strat.shape[0]) // 2
                            orig_s_val: torch.Tensor | None = None
                            orig_lse_s: torch.Tensor | None = None
                            orig_ent_s: torch.Tensor | None = None
                            orig_expw_s: torch.Tensor | None = None
                            if use_hidden_kl_loop:
                                orig_hid_s = _interpret_logits_chunked(
                                    ckpt.orig, x_strat[vs_s:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                                    prepared=prep_o_loop, return_hidden=True,
                                )
                                orig_ent_s, orig_expw_s = metrics_kl.precompute_hidden_kl_ref_from_hidden(
                                    orig_hid_s, prep_o_loop.reads, cand_reads=loop_cache.prep_rem.reads,
                                )
                            else:
                                orig_s_val = _interpret_logits_chunked(
                                    ckpt.orig, x_strat[vs_s:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                                    prepared=prep_o_loop,
                                )
                                if orig_s_val.shape[-1] > 1:
                                    orig_lse_s = _precompute_lse(orig_s_val)

                            if int(x_strat.shape[1]) == int(x_val_general.shape[1]):
                                rare_orig_val = (
                                    torch.cat([orig_s_val.to(orig_lg_g.device), orig_lg_g], dim=0)
                                    if (orig_s_val is not None and orig_lg_g is not None)
                                    else None
                                )
                                rare_lse_val = (
                                    torch.cat([orig_lse_s.to(orig_lse_g.device), orig_lse_g], dim=0)
                                    if (orig_lse_s is not None and orig_lse_g is not None)
                                    else None
                                )
                                rare_ent_val = (
                                    torch.cat([orig_ent_s.to(orig_ent_g.device), orig_ent_g], dim=0)
                                    if (orig_ent_s is not None and orig_ent_g is not None)
                                    else None
                                )
                                rare_expw_val = (
                                    torch.cat([orig_expw_s.to(orig_expw_g.device), orig_expw_g], dim=0)
                                    if (orig_expw_s is not None and orig_expw_g is not None)
                                    else None
                                )
                                x_guard_arg: torch.Tensor | None = x_val_general
                            else:
                                rare_orig_val = orig_s_val
                                rare_lse_val = orig_lse_s
                                rare_ent_val = orig_ent_s
                                rare_expw_val = orig_expw_s
                                x_guard_arg = None

                            rare_cache = _PeelCache(
                                orig_logits_val=rare_orig_val,
                                orig_lse_val=rare_lse_val,
                                orig_ent_val=rare_ent_val,
                                orig_expw_val=rare_expw_val,
                                prep_rem=loop_cache.prep_rem,
                                prep_orig=prep_o_loop,
                                cached_rs_lenses=loop_cache.cached_rs_lenses,
                                rs_peeled_at_fit=loop_cache.rs_peeled_at_fit,
                                site_metric_cache=loop_cache.site_metric_cache,
                                hyb_guard_run=loop_cache.hyb_guard_run,
                                hyb_guard_logits=loop_cache.hyb_guard_logits,
                                shared_io=loop_cache.shared_io,
                            )
                            rec_r = _call_peel_step(
                                ckpt, x_strat, cfg=band_cfg, decompile_cfg=decompile_cfg,
                                layer_range=(l_rare, l_rare + 1), x_eval_guard=x_guard_arg,
                                stream_stats=stream_stats,
                                decode_token=decode_token, encode_token=encode_token,
                                tokenizer=tokenizer, device=dev, dtype=dt,
                                _cache=rare_cache,
                            )
                            loop_cache.prep_rem = rare_cache.prep_rem
                            if rare_cache.cached_rs_lenses is not None:
                                loop_cache.cached_rs_lenses = rare_cache.cached_rs_lenses
                                loop_cache.rs_peeled_at_fit = rare_cache.rs_peeled_at_fit
                            loop_cache.hyb_guard_run = rare_cache.hyb_guard_run
                            loop_cache.hyb_guard_logits = rare_cache.hyb_guard_logits

                            touched_r: set[int] = set()
                            dead_r = prune_dead_remainder(ckpt.remainder, touched_out=touched_r)
                            if touched_r:
                                ckpt.invalidate_remainder_units(invalidate_cache=False)
                            if loop_cache.prep_rem is not None and touched_r:
                                np_r = loop_cache.prep_rem.with_layers(touched_r, ckpt.remainder, logits_only=False)
                                for tl in touched_r:
                                    loop_cache.prep_rem.layers[tl] = np_r.layers[tl]
                            tot_dead_ov += dead_r["dead_ov_channels"]
                            tot_dead_mlp += dead_r["dead_mlp_units"]
                            tot_dead_heads += dead_r["dead_heads"]
                            tot_dead_routers += dead_r.get("dead_routers", 0)
                            rec_r["pruned_dead"] = dead_r
                            rec_r["rare_tail_batch"] = rb_idx + 1
                            rec_r["rare_target_units"] = list(rare_units)
                            rec_r["band_max_cum_kl"] = round(float(band_cfg.max_cum_kl), 5)
                            rec_r["band_max_cum_tail_kl"] = round(float(band_cfg.max_cum_tail_kl), 5)
                            band_recs.append(rec_r)

                            n_cr = len(rec_r.get("committed", ()))
                            if n_cr > 0:
                                band_commits += n_cr
                                outer_commits += n_cr
                                loop_cache.cached_hyb_run = None
                                loop_cache.cached_relp = None
                                loop_cache.cur_fid = None
                                loop_cache.ev_val_env = None
                            cur_rk = float(rec_r.get("cum_kl", 0.0))
                            if cur_rk >= pcfg.max_cum_kl * 0.95:
                                hit_budget = True
                                band_hit_cap = True
                                break
                            if cur_rk >= band_cfg.max_cum_kl * 0.95:
                                band_hit_cap = True
                                break

            # Refresh `cached_rs_lenses` whenever >= 15% of this band's live units were peeled!
            band_peeled_units = len(ckpt.peeled_units) - peeled_before_band
            if band_live_before > 0 and band_peeled_units >= max(1, int(math.ceil(0.15 * band_live_before))):
                _refresh_rs_lenses_if_needed(force=True)

            bands_since_simp += 1
            commits_since_simp += band_commits
            cur_kl_hint_b = float(band_recs[-1].get("cum_kl", 0.0)) if band_recs else 0.0
            remine_min_removed = max(16, int(0.05 * band_live_before))
            if simp_every is not None and bands_since_simp >= simp_every:
                bands_since_simp = 0
                if commits_since_simp > 0 and ckpt.remainder_units > 0 and not hit_budget:
                    commits_since_simp = 0
                    s_mid = _tight_simplify_remainder(layers=(lo, hi), cur_kl_hint=cur_kl_hint_b)
                    mid_simplifies.append({"after_band": [lo, hi], **s_mid})
                    if s_mid.get("accepted") and x_stream is not None and s_mid.get("removed_ov_mlp", 0) >= remine_min_removed:
                        stream_stats = _remine_stream_after_band(stream_stats, hi)
            elif run_simplify_remainder and band_commits > 0 and ckpt.remainder_units > 0 and not hit_budget:
                # Fast band-local `simplify(..., layers=(lo, hi), compact=False)` frees dead Q/K/B_h/alpha/beta!
                if "layers" in inspect.signature(simp_mod.simplify).parameters:
                    s_band = _tight_simplify_remainder(layers=(lo, hi), cur_kl_hint=cur_kl_hint_b)
                    mid_simplifies.append({"after_band": [lo, hi], **s_band})
                    if s_band.get("accepted") and x_stream is not None and s_band.get("removed_ov_mlp", 0) >= remine_min_removed:
                        stream_stats = _remine_stream_after_band(stream_stats, hi)
            if hit_budget:
                break

        simp_info: dict[str, Any] | None = None
        if run_simplify_remainder and outer_commits > 0 and ckpt.remainder_units > 0 and not mid_simplifies:
            cur_kl_hint_end = float(band_recs[-1].get("cum_kl", 0.0)) if band_recs else 0.0
            simp_info = _tight_simplify_remainder(cur_kl_hint=cur_kl_hint_end)
            if (
                simp_info.get("accepted")
                and x_stream is not None
                and outer + 1 < max(1, int(max_outer_rounds))
                and simp_info.get("removed_ov_mlp", 0) >= max(16, int(0.05 * max(1, ckpt.live_after_simplify_units)))
            ):
                stream_stats = _mine_stream()

        comp = compact_checkpoint(ckpt)
        sweep_logs.append({
            "outer_round": outer + 1,
            "committed_count": outer_commits,
            "bands": band_recs,
            "mid_band_simplifies": mid_simplifies,
            "simplify_remainder": simp_info,
            "compact": comp,
        })
        if outer_commits == 0 or ckpt.remainder_units == 0:
            break
        last_kl = float(band_recs[-1].get("cum_kl", 0.0)) if band_recs else 0.0
        if last_kl >= pcfg.max_cum_kl * 0.95:
            break

    if loop_cache.cur_fid is not None:
        final_fid = dict(loop_cache.cur_fid)
        final_fid["round"] = ckpt.round_idx
        final_fid["simplified_removed_units"] = ckpt.simplified_removed_units
        final_fid["live_after_simplify_units"] = ckpt.live_after_simplify_units
        final_fid["peeled_units"] = len(ckpt.peeled_units)
        final_fid["peeled_routers"] = len(ckpt.peeled_routers)
        final_fid["router_circuits"] = ckpt.router_circuits
        final_fid["remainder_units"] = ckpt.remainder_units
        final_fid["peeled_fraction"] = ckpt.peeled_fraction
        final_fid["peeled_of_orig"] = ckpt.peeled_of_orig
        final_fid["explained_fraction"] = ckpt.explained_fraction
        final_fid["total_explained_fraction"] = ckpt.total_explained_fraction
        final_fid["hole_fraction"] = ckpt.hole_fraction
    else:
        final_fid = ckpt.eval_cumulative_fidelity(
            x[vs:], orig_logits=loop_cache.orig_logits_val,
            orig_lse=loop_cache.orig_lse_val,
            orig_ent=loop_cache.orig_ent_val, orig_expw=loop_cache.orig_expw_val,
            pos_mask=(None if pos_mask is None else pos_mask[vs:]),
            device=dev, dtype=dt, prepared_rem=loop_cache.prep_rem,
            prepared_orig=loop_cache.prep_orig,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
    return {
        "final": final_fid,
        "simplify_initial": simplify_initial_info,
        "sweeps": sweep_logs,
        "pruned_dead_total": {
            "dead_ov_channels": tot_dead_ov,
            "dead_mlp_units": tot_dead_mlp,
            "dead_heads": tot_dead_heads,
            "dead_routers": tot_dead_routers,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def peel_with_probes(
    ckpt: DecompileCheckpoint,
    x_general: torch.Tensor,
    probe_batches: dict[str, torch.Tensor],
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    max_general_guard: int = 32,
    x_stream: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Discover algorithmic circuits on targeted domain probes (`code`, `math`, `structured`,
    `induction`, `multilingual`, `syntax`) while verifying every commit against BOTH the probe's
    held-out split AND a held-out guard slice of `x_general` (preventing any regression on general text!).
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_general.device, work_size=x_general.numel() * ckpt.orig.d)
    L = ckpt.orig.n_layers
    band = max(1, int(layers_per_band))
    bands = [(lo, min(L, lo + band)) for lo in range(0, L, band)]
    vs_gen = max(1, int(x_general.shape[0]) // 2)
    x_guard = x_general[vs_gen : vs_gen + max(2, int(max_general_guard))]

    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        simplify_initial_info = ckpt.simplify_initial(x_general[:vs_gen], cfg=pcfg, device=dev, dtype=dt)

    # Precompute `x_guard` original refs, `prep_rem`, `prep_orig`, `shared_io`, `hyb_guard_run`,
    # and shared `rs_lenses` ONCE across all probe domains & bands (zero `[B, T, V]` alloc when out >= 4096)!
    shared_prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    probe_root_cache = _PeelCache(prep_rem=shared_prep_rem)
    shared_prep_orig = _ensure_prep_orig(probe_root_cache, ckpt, dev, dt)
    if stream_stats is None and x_stream is not None:
        sm_mod = stream_mine
        if sm_mod is None:
            from tga_algzoo.analysis import stream_mine as sm_mod
        has_pre_bridges_p = any((not _is_post_draft(c)) and c.bridges for c in ckpt.circuits)
        mine_kw_p: dict[str, Any] = {
            "prepared": shared_prep_rem,
            "chunk_size": max(32, int(pcfg.chunk_size)),
            "device": dev,
            "dtype": dt,
        }
        if "inject_fn" in inspect.signature(sm_mod.mine_streaming_corpus).parameters:
            mine_kw_p["inject_fn"] = (
                (lambda s, e: ckpt.eval_inject_chunk(
                    x_stream[s:e], max_one_hot=pcfg.max_discrete_table,
                    encode_token=encode_token, inj_dev=dev, inj_dt=dt,
                ))
                if has_pre_bridges_p
                else None
            )
        elif has_pre_bridges_p:
            _, inj_st = ckpt._get_cached_env_and_inject(
                x_stream, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                inj_dev=torch.device("cpu"), inj_dt=torch.float32,
            )
            mine_kw_p["inject_resid"] = inj_st or None
        else:
            mine_kw_p["inject_resid"] = None
        stream_stats = sm_mod.mine_streaming_corpus(ckpt.remainder, x_stream, **mine_kw_p)
    use_hidden_kl_p = ckpt.orig.out >= 4096
    orig_logits_guard: torch.Tensor | None = None
    orig_lse_guard: torch.Tensor | None = None
    orig_ent_guard: torch.Tensor | None = None
    orig_expw_guard: torch.Tensor | None = None
    if use_hidden_kl_p:
        orig_hid_guard = _interpret_logits_chunked(
            ckpt.orig, x_guard, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
            prepared=shared_prep_orig, return_hidden=True,
        )
        orig_ent_guard, orig_expw_guard = metrics_kl.precompute_hidden_kl_ref_from_hidden(
            orig_hid_guard, shared_prep_orig.reads, cand_reads=shared_prep_rem.reads,
        )
    else:
        orig_logits_guard = _interpret_logits_chunked(
            ckpt.orig, x_guard, chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=shared_prep_orig,
        )
        orig_lse_guard = _precompute_lse(orig_logits_guard)
    shared_io: dict[str, Any] = {}
    shared_hyb_guard_run: interp.Run | None = None
    shared_hyb_guard_logits: torch.Tensor | None = None
    shared_rs_lenses: lens.RSLenses | None = None
    shared_metric_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray] | None] = {}
    rs_peeled_at_fit = len(ckpt.peeled_units)

    def _fit_shared_rs() -> None:
        nonlocal shared_rs_lenses, rs_peeled_at_fit
        T_g = int(x_general.shape[1])
        n_rs_docs = min(max(1, vs_gen), 16)
        n_rs_seq = min(T_g, 128)
        _, inj_gen = ckpt._get_cached_env_and_inject(
            x_general[:n_rs_docs, :n_rs_seq], max_one_hot=pcfg.max_discrete_table,
            encode_token=encode_token, inj_dev=dev, inj_dt=dt,
        )
        n_probes_rs = min(ckpt.remainder.d, 128) if ckpt.remainder.d >= 256 else None
        shared_rs_lenses = lens.fit_rs_lenses(
            ckpt.remainder,
            x_general[:n_rs_docs, :n_rs_seq].to(dev),
            device=dev,
            dtype=dt,
            skip_first=min(4, max(0, T_g // 8)) if T_g >= 16 else 0,
            max_docs=n_rs_docs,
            max_seq=n_rs_seq,
            inject_resid=inj_gen or None,
            n_probes=n_probes_rs,
        )
        rs_peeled_at_fit = len(ckpt.peeled_units)
        shared_metric_cache.clear()

    if ckpt.remainder.n_layers >= 1 and (decompile_cfg is None or decompile_cfg.fit_rs_lens):
        _fit_shared_rs()

    domain_logs: dict[str, Any] = {}
    tot_dead_ov = tot_dead_mlp = tot_dead_heads = tot_dead_routers = 0

    for dom, x_probe in probe_batches.items():
        if x_probe.ndim != 2 or x_probe.shape[0] < 2:
            continue
        # Refresh shared `rs_lenses` only if >5% of units have been peeled since last fit!
        if shared_rs_lenses is not None and (len(ckpt.peeled_units) - rs_peeled_at_fit) > 0.05 * ckpt._total_orig_units:
            _fit_shared_rs()

        vs_p = int(x_probe.shape[0]) // 2
        orig_probe_val: torch.Tensor | None = None
        orig_lse_p: torch.Tensor | None = None
        orig_ent_p: torch.Tensor | None = None
        orig_expw_p: torch.Tensor | None = None
        if use_hidden_kl_p:
            orig_hid_p = _interpret_logits_chunked(
                ckpt.orig, x_probe[vs_p:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                prepared=shared_prep_orig, return_hidden=True,
            )
            orig_ent_p, orig_expw_p = metrics_kl.precompute_hidden_kl_ref_from_hidden(
                orig_hid_p, shared_prep_orig.reads, cand_reads=shared_prep_rem.reads,
            )
        else:
            orig_probe_val = _interpret_logits_chunked(
                ckpt.orig, x_probe[vs_p:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                prepared=shared_prep_orig,
            )
            orig_lse_p = _precompute_lse(orig_probe_val)
        if x_probe.shape[1] == x_guard.shape[1]:
            dom_orig_val = (
                torch.cat([orig_probe_val.to(orig_logits_guard.device), orig_logits_guard], dim=0)
                if (orig_probe_val is not None and orig_logits_guard is not None)
                else None
            )
            dom_lse_val = (
                torch.cat([orig_lse_p.to(orig_lse_guard.device), orig_lse_guard], dim=0)
                if (orig_lse_p is not None and orig_lse_guard is not None)
                else None
            )
            dom_ent_val = (
                torch.cat([orig_ent_p.to(orig_ent_guard.device), orig_ent_guard], dim=0)
                if (orig_ent_p is not None and orig_ent_guard is not None)
                else None
            )
            dom_expw_val = (
                torch.cat([orig_expw_p.to(orig_expw_guard.device), orig_expw_guard], dim=0)
                if (orig_expw_p is not None and orig_expw_guard is not None)
                else None
            )
        else:
            dom_orig_val = orig_probe_val
            dom_lse_val = orig_lse_p
            dom_ent_val = orig_ent_p
            dom_expw_val = orig_expw_p
        dom_cache = _PeelCache(
            orig_logits_val=dom_orig_val,
            orig_lse_val=dom_lse_val,
            orig_ent_val=dom_ent_val,
            orig_expw_val=dom_expw_val,
            prep_rem=shared_prep_rem,
            prep_orig=shared_prep_orig,
            cached_rs_lenses=shared_rs_lenses,
            rs_peeled_at_fit=rs_peeled_at_fit,
            site_metric_cache=shared_metric_cache,
            hyb_guard_run=shared_hyb_guard_run,
            hyb_guard_logits=shared_hyb_guard_logits,
            shared_io=shared_io,
        )

        dom_recs: list[dict[str, Any]] = []
        dom_commits: list[str] = []
        for lo, hi in bands:
            if ckpt.remainder_units == 0:
                break
            rec = _call_peel_step(
                ckpt, x_probe, cfg=pcfg, decompile_cfg=decompile_cfg,
                layer_range=(lo, hi), x_eval_guard=x_guard,
                stream_stats=stream_stats,
                decode_token=decode_token, encode_token=encode_token,
                tokenizer=tokenizer, device=dev, dtype=dt,
                _cache=dom_cache,
            )
            shared_prep_rem = dom_cache.prep_rem
            shared_hyb_guard_run = dom_cache.hyb_guard_run
            shared_hyb_guard_logits = dom_cache.hyb_guard_logits
            if dom_cache.cached_rs_lenses is not None:
                shared_rs_lenses = dom_cache.cached_rs_lenses
                rs_peeled_at_fit = dom_cache.rs_peeled_at_fit
            touched_p: set[int] = set()
            dead_info = prune_dead_remainder(ckpt.remainder, touched_out=touched_p)
            if touched_p:
                ckpt.invalidate_remainder_units(invalidate_cache=False)
            if shared_prep_rem is not None and touched_p:
                np_sp = shared_prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
                for tl in touched_p:
                    shared_prep_rem.layers[tl] = np_sp.layers[tl]
            tot_dead_ov += dead_info["dead_ov_channels"]
            tot_dead_mlp += dead_info["dead_mlp_units"]
            tot_dead_heads += dead_info["dead_heads"]
            tot_dead_routers += dead_info.get("dead_routers", 0)
            rec["pruned_dead"] = dead_info
            dom_recs.append(rec)
            dom_commits.extend(rec.get("committed", ()))
            if float(rec.get("cum_kl", 0.0)) >= pcfg.max_cum_kl * 0.95:
                break
        domain_logs[dom] = {"committed": dom_commits, "bands": dom_recs}

    same_gen_guard = int(x_general[vs_gen:].shape[0]) == int(x_guard.shape[0])
    final_gen = ckpt.eval_cumulative_fidelity(
        x_general[vs_gen:],
        orig_logits=(orig_logits_guard if same_gen_guard else None),
        orig_lse=(orig_lse_guard if same_gen_guard else None),
        orig_ent=(orig_ent_guard if same_gen_guard else None),
        orig_expw=(orig_expw_guard if same_gen_guard else None),
        hyb_logits=(shared_hyb_guard_logits if (same_gen_guard and not use_hidden_kl_p) else None),
        hyb_hidden=(shared_hyb_guard_logits if (same_gen_guard and use_hidden_kl_p) else None),
        device=dev, dtype=dt, prepared_rem=shared_prep_rem, prepared_orig=shared_prep_orig,
        encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    return {
        "final_general": final_gen,
        "simplify_initial": simplify_initial_info,
        "domains": domain_logs,
        "pruned_dead_total": {
            "dead_ov_channels": tot_dead_ov,
            "dead_mlp_units": tot_dead_mlp,
            "dead_heads": tot_dead_heads,
            "dead_routers": tot_dead_routers,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def peel_from_prompt(
    ckpt: DecompileCheckpoint,
    x_prompt: torch.Tensor,
    x_corpus: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    cfg: PeelConfig | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Discover unexplained hotspots on one prompt via `decompile_prompt(ckpt.remainder, ...)`,
    then test promoting them into `ckpt` under held-out corpus + cumulative fidelity gates."""
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_corpus.device, work_size=x_corpus.numel() * ckpt.orig.d)
    pres = dec_mod.decompile_prompt(
        ckpt.remainder, x_prompt, target_pos=target_pos, target_tokens=target_tokens,
        x_bg=x_corpus[: min(4, int(x_corpus.shape[0]))], decode_token=decode_token, encode_token=encode_token,
        tokenizer=(tokenizer if tokenizer is not None else ckpt.tokenizer),
        max_zooids=2, device=dev, dtype=dt,
    )

    vs = x_corpus.shape[0] // 2
    x_dev_c = x_corpus.to(dev)
    x_val = x_dev_c[vs:]
    T_c = int(x_corpus.shape[1])
    prep_rem = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    p_cache = _PeelCache(prep_rem=prep_rem)
    prep_orig = _ensure_prep_orig(p_cache, ckpt, dev, dt)
    use_hidden_kl = ckpt.orig.out >= 4096

    orig_logits_val: torch.Tensor | None = None
    orig_lse_val: torch.Tensor | None = None
    orig_ent_val: torch.Tensor | None = None
    orig_expw_val: torch.Tensor | None = None
    if use_hidden_kl:
        orig_hid_val = _interpret_logits_chunked(
            ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
            prepared=prep_orig, return_hidden=True,
        )
        orig_ent_val, orig_expw_val = metrics_kl.precompute_hidden_kl_ref_from_hidden(
            orig_hid_val, prep_orig.reads, cand_reads=prep_rem.reads,
        )
    else:
        orig_logits_val = _interpret_logits_chunked(
            ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=prep_orig,
        )
        orig_lse_val = _precompute_lse(orig_logits_val)

    fid0_p = ckpt.eval_cumulative_fidelity(
        x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
        orig_ent=orig_ent_val, orig_expw=orig_expw_val,
        device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
        encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    cur_kl = float(fid0_p["cum_kl"])
    cur_tail_kl = float(fid0_p.get("cum_tail_kl", 0.0))
    hyb_c = ckpt.run_hybrid(
        x_dev_c, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    ev_c = _call_eval_bindings_env(
        ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu(),
        encode_token=encode_token, vocab_size=ckpt.orig.out,
    )

    promoted: list[str] = []
    for pv in pres.provenance:
        if len(promoted) >= pcfg.max_commits_per_step:
            break
        ov_mlp_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
        ov_mlp_u = [u for u in ov_mlp_u if u not in ckpt.peeled_units]
        if not ov_mlp_u:
            continue
        by_site: dict[tuple[int, str], list[str]] = {}
        for u in ov_mlp_u:
            st = _unit_site(u)
            if st is not None:
                by_site.setdefault(st, []).append(u)
        # Promote each single-site prompt cluster via bounded circuit search against the corpus!
        for (sl, ssub), s_units in by_site.items():
            hs = Hotspot(
                layer=sl, sublayer=ssub, units=s_units,
                relp_score=float(pv.get("relp_score", 1.0)),
                parents=["in"] if ckpt.orig.vocab is not None else ["x"],
                bank_dof=_units_dof(ckpt.remainder, s_units),
                note=f"prompt-zooid L{sl} {ssub}",
            )
            cand = bounded_circuit_search(
                ckpt, hs, x_corpus, cfg=pcfg, hyb_run=hyb_c, base_ev=ev_c,
                prepared_rem=prep_rem, prepared_orig=prep_orig,
                orig_logits_val=orig_logits_val, orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                cur_cum_kl=cur_kl, cur_cum_tail_kl=cur_tail_kl,
                decode_token=decode_token, encode_token=encode_token, device=dev, dtype=dt,
            )
            if cand is not None:
                cand.source = "prompt"
                c_met_p: dict[str, Any] = {}
                ok, cur_kl, cur_tail_kl, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    prepared_rem=prep_rem, orig_lse_val=orig_lse_val,
                    orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                    encode_token=encode_token, device=dev, dtype=dt,
                    cur_cum_kl=cur_kl, cur_cum_tail_kl=cur_tail_kl,
                    _out_metrics=c_met_p,
                )
                if ok:
                    promoted.append(str(c_met_p.get("committed_name", cand.name)))
                    hyb_c = ckpt.run_hybrid(
                        x_dev_c, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                    )
                    ev_c = _call_eval_bindings_env(
                        ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu(),
                        encode_token=encode_token, vocab_size=ckpt.orig.out,
                    )

    ckpt.round_idx += 1
    rec = ckpt.eval_cumulative_fidelity(
        x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
        orig_ent=orig_ent_val, orig_expw=orig_expw_val,
        device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
        encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    rec["promoted_from_prompt"] = promoted
    rec["prompt_zooids"] = pres.stats.get("zooids_traced", 0)
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec
