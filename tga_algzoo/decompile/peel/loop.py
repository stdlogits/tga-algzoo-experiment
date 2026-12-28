"""Multi-band peeling loop (`peel_loop`), probe-driven peeling (`peel_with_probes`), and prompt driver."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import sys
import time
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from rslens import kl as rslens_kl

import tga_algzoo.decompile as dec_mod
from tga_algzoo import shrdlu
from tga_algzoo.analysis import lens
from tga_algzoo.decompile import ledger as ledger_mod, lifters as lifters_mod
from tga_algzoo.etaoin import asm, interp, simplify as simp_mod
from tga_algzoo.runtime import resolve_eval_device_dtype

try:
    from tga_algzoo.analysis import stream_mine
except ImportError:  # pragma: no cover
    stream_mine = None  # type: ignore[assignment]

from .bridges import (
    Hotspot,
    PeelConfig,
    _RD_MULT_BACKBONE,
    _effective_backbone_r2,
    _effective_max_cum_tail_kl,
    _effective_max_step_kl_inc,
    _effective_probe_max_kl_inc,
    _effective_rd_cap_per_unit,
    _effective_tail_cap,
    _expand_inject_for_br,
    _has_site_r_refine_bridges,
    _interpret_logits_chunked,
    _is_post_draft,
    _kl_tail,
    _kl_tail_hidden,
    _precompute_lse,
    _resolve_kl_budget_from_entropy,
    _resolve_peel_cfg,
    _scalar_r2,
    _with_sub_budget,
)
from .checkpoint import DecompileCheckpoint, compact_checkpoint
from .commit import _PeelCache, _commit_circuit_if_cum_ok, _ensure_prep_orig
from .prune import _unit_site, _units_dof, prune_dead_remainder
from .search import bounded_circuit_search
from .step import peel_step


def _site_rr_router_sites(ckpt: DecompileCheckpoint) -> set[tuple[int, str]]:
    """Block AttnRes `(layer, sublayer)` sites whose router still feeds a committed site-`r-refine` bridge."""
    return {
        (br.layer, br.sublayer)
        for c in ckpt.circuits
        if _has_site_r_refine_bridges(c)
        for br in c.bridges
        if br.sublayer in ("attn", "mlp")
    }


def _call_peel_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Dispatch `peel_step` via package namespace so test monkeypatches on `peel.peel_step` apply."""
    pkg = sys.modules.get(__package__)
    fn = getattr(pkg, "peel_step", None) if pkg is not None else None
    return (fn if fn is not None else peel_step)(*args, **kwargs)


def _snapshot_remainder_layers(lst: asm.Listing) -> asm.Listing:
    """Fast remainder snapshot sharing immutable IO tables (`embed`, `reads`, `pos`, `val_bias`)."""
    return lst.copy(copy_io=False)


def _snapshot_circuits(circuits: list[Any]) -> list[Any]:
    """Fast shallow snapshot of `PeeledCircuit` list & mutable containers without deep-copying ASTs/arrays."""
    out: list[Any] = []
    for c in circuits:
        c_cp = copy.copy(c)
        c_cp.units = list(c.units)
        c_cp.bridges = [copy.copy(br) for br in c.bridges]
        c_cp.score_exprs = list(c.score_exprs)
        c_cp.draft_trig = list(c.draft_trig)
        out.append(c_cp)
    return out


def _slice_hyb_run_batch(run_full: interp.Run, s: int, e: int) -> interp.Run:
    """Slice a full `interp.Run` along batch dim 0 `[s:e]` (including Block AttnRes state if present)."""
    if run_full.logits is not None:
        B_r = int(run_full.logits.shape[0])
    elif run_full.resid:
        B_r = int(next(iter(run_full.resid.values())).shape[0])
    else:
        B_r = e
    lg_s = run_full.logits[s:e] if run_full.logits is not None else None
    res_s = {k: v[s:e] for k, v in run_full.resid.items()}
    lays_s = [
        {
            kk: (vv[s:e] if isinstance(vv, torch.Tensor) and vv.ndim >= 2 and int(vv.shape[0]) == B_r else vv)
            for kk, vv in ly.items()
        }
        for ly in run_full.layers
    ]
    out_r = interp.Run(logits=lg_s, resid=res_s, layers=lays_s)
    br_banks = getattr(run_full, "br_banks", None)
    br_state = getattr(run_full, "br_state", None)
    if br_banks is not None:
        vals_b = list(br_banks.values()) if isinstance(br_banks, dict) else list(br_banks)
        ref_t = next((t for t in vals_b if isinstance(t, torch.Tensor)), None)
        dev_b = ref_t.device if ref_t is not None else torch.device("cpu")
        dt_b = ref_t.dtype if ref_t is not None else torch.float32
        out_r.br_banks = ledger_mod._slice_br_obj(br_banks, s, e, B_r, dev_b, dt_b)
        if br_state is not None:
            out_r.br_state = ledger_mod._slice_br_obj(br_state, s, e, B_r, dev_b, dt_b)
    return out_r


def _pack_band_rare_batches(
    x_stream: torch.Tensor,
    stats: Any,
    rem_lst: asm.Listing,
    lo: int,
    hi: int,
    *,
    max_fire_rate: float = 0.035,
    batch_docs: int = 64,
    max_batches: int = 2,
    seed: int = 0,
    excluded_units: set[str] | None = None,
    build_rare_fn: Callable[..., list[tuple[list[str], torch.Tensor]]] | None = None,
) -> list[tuple[list[str], torch.Tensor]]:
    """Pack live rare OV & MLP units across ALL layers `[lo, hi)` into `<= max_batches` stratified band batches.

    Avoids O(layers_per_band) redundant forward passes when `layers_per_band > 1` while skipping
    already-peeled or zeroed units in `rem_lst`.
    """
    if hi - lo == 1 and build_rare_fn is not None:
        rare_kw: dict[str, Any] = {
            "max_fire_rate": max_fire_rate,
            "batch_docs": batch_docs,
            "max_batches": max_batches,
            "seed": seed + lo,
        }
        if "excluded_units" in inspect.signature(build_rare_fn).parameters:
            rare_kw["excluded_units"] = excluded_units
        return build_rare_fn(x_stream, stats, lo, **rare_kw)

    n_docs = int(x_stream.shape[0])
    if n_docs < 2 or batch_docs < 2 or max_batches <= 0:
        return []
    eff_batch = min(int(batch_docs), n_docs)
    vs = eff_batch // 2
    n_va = eff_batch - vs
    if vs < 1 or n_va < 1:
        return []

    ov_fr_map = getattr(stats, "ov_fire_rate", None) or {}
    mlp_fr_map = getattr(stats, "mlp_fire_rate", None) or {}
    ov_ma_map = getattr(stats, "ov_max_abs", None) or {}
    mlp_ma_map = getattr(stats, "mlp_max_abs", None) or {}
    u_docs_map = getattr(stats, "unit_active_docs", None) or {}
    ov_hd_map = getattr(stats, "ov_head_dim", None) or {}

    rare_units: list[tuple[float, str, list[int]]] = []
    for l_i in range(lo, hi):
        if not (0 <= l_i < rem_lst.n_layers):
            continue
        ly_i = rem_lst.layers[l_i]
        hd_i = int(ov_hd_map.get(l_i, ly_i.head_dim))
        if l_i in ov_fr_map:
            fr_ov = np.asarray(ov_fr_map[l_i], dtype=np.float64)
            mask_ov = (fr_ov > 0.0) & (fr_ov <= max_fire_rate)
            ma_ov = ov_ma_map.get(l_i)
            if ma_ov is not None:
                ma_arr = np.asarray(ma_ov, dtype=np.float64)
                n_ma = min(mask_ov.shape[0], ma_arr.shape[0])
                mask_ov[:n_ma] &= ma_arr[:n_ma] > 1e-6
            if hd_i > 0:
                live_ov = ly_i.ov[:, :, 2].any(axis=-1).reshape(-1)
                n_lim = min(mask_ov.shape[0], live_ov.shape[0])
                mask_ov[:n_lim] &= live_ov[:n_lim]
                mask_ov[n_lim:] = False
            for u in np.flatnonzero(mask_ov).tolist():
                if hd_i > 0:
                    h_i, c_i = divmod(u, hd_i)
                    uname = f"L{l_i} OV {h_i}.{c_i}"
                else:
                    uname = f"L{l_i} OV {u}"
                if excluded_units and uname in excluded_units:
                    continue
                docs_raw = u_docs_map.get((l_i, "ov", u))
                if docs_raw is None:
                    continue
                docs_u = list(dict.fromkeys(int(d) for d in docs_raw.tolist() if 0 <= int(d) < n_docs))
                if len(docs_u) >= 2:
                    rare_units.append((float(fr_ov[u]), uname, docs_u))
        if l_i in mlp_fr_map and ly_i.mlp.shape[0] > 0:
            fr_m = np.asarray(mlp_fr_map[l_i], dtype=np.float64)
            live_m = ly_i.mlp[:, 2].any(axis=-1)
            n_lim_m = min(fr_m.shape[0], live_m.shape[0])
            mask_m = (fr_m[:n_lim_m] > 0.0) & (fr_m[:n_lim_m] <= max_fire_rate) & live_m[:n_lim_m]
            ma_m = mlp_ma_map.get(l_i)
            if ma_m is not None:
                ma_arr_m = np.asarray(ma_m, dtype=np.float64)
                n_ma_m = min(n_lim_m, ma_arr_m.shape[0])
                mask_m[:n_ma_m] &= ma_arr_m[:n_ma_m] > 1e-6
            for u in np.flatnonzero(mask_m).tolist():
                uname = f"L{l_i} MLP {u}"
                if excluded_units and uname in excluded_units:
                    continue
                docs_raw = u_docs_map.get((l_i, "mlp", u))
                if docs_raw is None:
                    continue
                docs_u = list(dict.fromkeys(int(d) for d in docs_raw.tolist() if 0 <= int(d) < n_docs))
                if len(docs_u) >= 2:
                    rare_units.append((float(fr_m[u]), uname, docs_u))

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
        rng = np.random.default_rng(int(seed) + lo * 31 + b_idx)
        tr_docs: list[int] = []
        va_docs: list[int] = []
        tr_set: set[int] = set()
        va_set: set[int] = set()
        used: set[int] = set()
        covered: list[str] = []
        next_remaining: list[tuple[float, str, list[int]]] = []
        per_half_cap = 2 if len(remaining) > 6 else 4

        for entry in remaining:
            _, uname, docs_u = entry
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


def peel_loop(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    max_bands: int | None = None,
    max_outer_rounds: int = 2,
    max_passes_per_band: int = 1,
    simplify_every_n_bands: int | None = None,
    run_simplify_remainder: bool = False,
    x_stream: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    rs_lenses: lens.RSLenses | None = None,
    rs_peeled_at_fit: int = -1,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    verbose: bool = False,
    _state_out: dict[str, Any] | None = None,
    _orig_refs_in: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bottom-up, layer-stratified decompile–simplify loop modeled on `simplify.py`.

    Runs mandatory tight initial simplification on `ckpt.remainder` (keeping `ckpt.orig` untouched
    and accounting for `simplified_removed_units` separately from `peeled_units`), optionally mines
    a streaming corpus `x_stream` ONCE across all layers, and sweeps layer bands bottom-up so early
    representations are peeled and committed before downstream layers are lifted.
    """
    if int(x.shape[0]) < 2:
        raise ValueError(f"peel_loop requires B >= 2 for held-out train/val split, got B={int(x.shape[0])}")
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
    if max_bands is not None and int(max_bands) > 0:
        bands = bands[: int(max_bands)]
    vs = max(1, int(x.shape[0]) // 2)
    T_all = int(x.shape[1])
    sweep_logs: list[dict[str, Any]] = []
    tot_dead_ov = 0
    tot_dead_mlp = 0
    tot_dead_heads = 0
    tot_dead_routers = 0

    # Thread one cross-band cache across all bands and outer sweeps!
    loop_cache = _PeelCache(
        orig_logits_val=(_orig_refs_in.get("orig_logits_val") if _orig_refs_in else None),
        orig_lse_val=(_orig_refs_in.get("orig_lse_val") if _orig_refs_in else None),
        orig_ent_val=(_orig_refs_in.get("orig_ent_val") if _orig_refs_in else None),
        orig_expw_val=(_orig_refs_in.get("orig_expw_val") if _orig_refs_in else None),
        cached_rs_lenses=rs_lenses,
        rs_peeled_at_fit=(
            rs_peeled_at_fit
            if (rs_lenses is not None and rs_peeled_at_fit >= 0)
            else (len(ckpt.peeled_units) if rs_lenses is not None else -1)
        ),
    )
    use_hidden_kl_loop = ckpt.orig.out >= 4096

    # Resolve dimensionless `kl_frac * H(p_orig)` BEFORE `simplify_initial` (reusing cached orig refs!)
    resolved_base_ent: float | None = None
    if pcfg.kl_frac is not None and ckpt.orig.out > 1:
        pm_val_e = None if pos_mask is None else pos_mask[vs:]
        if use_hidden_kl_loop:
            if loop_cache.orig_ent_val is None or loop_cache.orig_expw_val is None:
                prep_o_e = _ensure_prep_orig(loop_cache, ckpt, dev, dt)
                if loop_cache.prep_rem is None:
                    loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
                orig_hid_e = _interpret_logits_chunked(
                    ckpt.orig, x[vs:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_o_e, return_hidden=True,
                )
                loop_cache.orig_ent_val, loop_cache.orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                    orig_hid_e, prep_o_e.reads, cand_reads=loop_cache.prep_rem.reads,
                )
        else:
            if loop_cache.orig_logits_val is None:
                prep_o_e = _ensure_prep_orig(loop_cache, ckpt, dev, dt)
                loop_cache.orig_logits_val = _interpret_logits_chunked(
                    ckpt.orig, x[vs:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_o_e,
                )
            if loop_cache.orig_lse_val is None and loop_cache.orig_logits_val.shape[-1] > 1:
                loop_cache.orig_lse_val = _precompute_lse(loop_cache.orig_logits_val)
        pcfg, resolved_base_ent = _resolve_kl_budget_from_entropy(
            pcfg, ckpt.orig,
            orig_ent_val=loop_cache.orig_ent_val,
            orig_logits_val=loop_cache.orig_logits_val,
            orig_lse_val=loop_cache.orig_lse_val,
            pos_mask_val=pm_val_e,
        )

    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        old_rem_reads = ckpt.remainder.reads.copy()
        simplify_initial_info = ckpt.simplify_initial(x[:vs], cfg=pcfg, device=dev, dtype=dt)
        if not np.array_equal(ckpt.remainder.reads, old_rem_reads):
            loop_cache.orig_expw_val = None
            loop_cache.prep_rem = None
        elif loop_cache.prep_rem is not None:
            loop_cache.prep_rem = None

    def _mine_stream(*, layers: list[int] | None = None) -> Any | None:
        if x_stream is None:
            return None
        if loop_cache.prep_rem is None:
            loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
        sm_mod = stream_mine
        if sm_mod is None:
            from tga_algzoo.analysis import stream_mine as sm_mod
        has_pre_bridges = any(
            ((not _is_post_draft(c)) or _has_site_r_refine_bridges(c)) and c.bridges
            for c in ckpt.circuits
        )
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
                    prepared_rem=loop_cache.prep_rem,
                ))
                if has_pre_bridges
                else None
            )
        elif has_pre_bridges:
            inj_stream = ckpt.eval_inject_chunk(
                x_stream, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                inj_dev=torch.device("cpu"), inj_dt=dt, prepared_rem=loop_cache.prep_rem,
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

    if stream_stats is None:
        stream_stats = _mine_stream()

    simp_removed_since_rs = 0

    def _refresh_rs_lenses_if_needed(*, force: bool = False) -> None:
        nonlocal simp_removed_since_rs
        if (
            loop_cache.cached_rs_lenses is None
            or ckpt.remainder.n_layers < 1
            or (decompile_cfg is not None and not decompile_cfg.fit_rs_lens)
        ):
            return
        if not force and ((len(ckpt.peeled_units) - loop_cache.rs_peeled_at_fit) + simp_removed_since_rs) < max(
            1, int(math.ceil(0.08 * max(1, ckpt.live_after_simplify_units)))
        ):
            return
        if loop_cache.prep_rem is None:
            loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
        n_rs_docs = min(vs, 16)
        n_rs_seq = min(T_all, 128)
        inj_rs = (
            ckpt.eval_inject_chunk(
                x[:n_rs_docs, :n_rs_seq], max_one_hot=pcfg.max_discrete_table,
                encode_token=encode_token, inj_dev=dev, inj_dt=dt,
                prepared_rem=loop_cache.prep_rem,
            )
            or None
        )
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
            prepared=loop_cache.prep_rem,
        )
        loop_cache.rs_peeled_at_fit = len(ckpt.peeled_units)
        simp_removed_since_rs = 0
        loop_cache.site_metric_cache.clear()

    def _tight_simplify_remainder(
        *,
        layers: tuple[int, int] | None = None,
        cur_kl_hint: float | None = None,
    ) -> dict[str, Any]:
        nonlocal simp_removed_since_rs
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
        inj_cal = ckpt.eval_inject_chunk(
            x_cal, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=dev, inj_dt=dt, prepared_rem=loop_cache.prep_rem,
        )
        simp_params = inspect.signature(simp_mod.simplify).parameters
        eff_step_simp = _effective_max_step_kl_inc(pcfg)
        simp_kw: dict[str, Any] = {
            "max_kl": min(0.015, max(0.002, min(eff_step_simp * 0.5, 0.25 * rem_kl_headroom))),
            "max_tail_kl": min(0.25, max(0.05, eff_step_simp * 4.0)),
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
        val_bias_changed = (
            (s_res.listing.val_bias is None) != (old_rem.val_bias is None)
            or (
                s_res.listing.val_bias is not None
                and old_rem.val_bias is not None
                and not np.array_equal(s_res.listing.val_bias, old_rem.val_bias)
            )
        )
        rr_changed = (
            (s_res.listing.readout_router is None) != (old_rem.readout_router is None)
            or (
                s_res.listing.readout_router is not None
                and old_rem.readout_router is not None
                and (
                    not np.array_equal(s_res.listing.readout_router[0], old_rem.readout_router[0])
                    or not np.array_equal(s_res.listing.readout_router[1], old_rem.readout_router[1])
                )
            )
        )
        io_changed = (
            reads_changed
            or val_bias_changed
            or rr_changed
            or not np.array_equal(s_res.listing.embed, old_rem.embed)
            or not np.array_equal(s_res.listing.pos, old_rem.pos)
        )
        cand_prep: interp.PreparedListing | None = None
        if (
            layers is not None
            and not io_changed
            and loop_cache.prep_rem is not None
            and hasattr(loop_cache.prep_rem, "with_layers")
        ):
            cand_prep = loop_cache.prep_rem.with_layers(
                range(layers[0], layers[1]), s_res.listing, logits_only=False,
            )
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
            prepared_rem=cand_prep,
            prepared_orig=prep_o,
            encode_token=encode_token,
            chunk_size=pcfg.chunk_size,
        )
        if ckpt.orig.out == 1:
            fid_ok = float(fid_s.get("cum_r2", 1.0 - fid_s["cum_kl"])) >= pcfg.min_cum_r2
        else:
            eff_tail_cap_s = _effective_tail_cap(_effective_max_cum_tail_kl(pcfg), cur_tail_before)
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
            simp_removed_since_rs += removed_u
            fid_s["simplified_removed_units"] = ckpt.simplified_removed_units
            fid_s["live_after_simplify_units"] = ckpt.live_after_simplify_units
            fid_s["peeled_fraction"] = ckpt.peeled_fraction
            fid_s["peeled_of_orig"] = ckpt.peeled_of_orig
            fid_s["explained_fraction"] = ckpt.explained_fraction
            fid_s["total_explained_fraction"] = ckpt.total_explained_fraction
            # Preserve `prep_rem` incrementally via `with_layers`; only clear `cached_rs_lenses` on `reads_changed`
            # or when cumulative peeled + simplified removals cross the 8% global threshold!
            loop_cache.prep_rem = cand_prep
            rs_thresh = max(1, int(math.ceil(0.08 * max(1, ckpt.live_after_simplify_units))))
            if (
                reads_changed
                or ((len(ckpt.peeled_units) - loop_cache.rs_peeled_at_fit) + simp_removed_since_rs) >= rs_thresh
            ):
                loop_cache.cached_rs_lenses = None
                loop_cache.site_metric_cache.clear()
                simp_removed_since_rs = 0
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

    n_passes = max(1, int(max_passes_per_band))
    simp_every = int(simplify_every_n_bands) if (simplify_every_n_bands is not None and simplify_every_n_bands > 0) else None
    x_val_general = x[vs:]

    # Two-tier rate-distortion schedule (active for L >= 4 when max_cum_kl > 0):
    #   Pass 1 (tier=1): global high-precision backbone across ALL bands 0..L-1 (tight RD cap + backbone lexical R²)
    #   Pass 2 (tier=2): budget-optimal refinement across bands 0..L-1 (full min_explained + relaxed RD cap + rare_tail)
    eff_bb_r2 = _effective_backbone_r2(pcfg)
    use_two_tier = (
        bool(pcfg.two_tier_schedule)
        and L >= 4
        and ckpt.orig.out > 1
        and float(pcfg.max_cum_kl) > 0.0
        and eff_bb_r2 > float(pcfg.min_explained)
    )

    commit_ver = 0
    commit_dirty_history: list[tuple[int, int]] = []
    band_last_full_ver: dict[tuple[int, int], int] = {}
    cur_kl_loop = (
        float(simplify_initial_info.get("kl", 0.0))
        if (simplify_initial_info and not simplify_initial_info.get("skipped"))
        else (float(loop_cache.cur_fid.get("cum_kl", 0.0)) if loop_cache.cur_fid is not None else 0.0)
    )

    def _record_dirty(min_layer: int) -> None:
        nonlocal commit_ver
        commit_ver += 1
        commit_dirty_history.append((commit_ver, int(min_layer)))

    def _has_upstream_commit_since(ver: int, hi_layer: int) -> bool:
        for v_i, l_i in commit_dirty_history:
            if v_i > ver and l_i < hi_layer:
                return True
        return False

    for outer in range(max(1, int(max_outer_rounds))):
        round_tiers: list[int | None] = [1, 2] if (use_two_tier and outer == 0) else ([2] if use_two_tier else [None])
        outer_commits = 0
        hit_budget_outer = False

        for sched_tier in round_tiers:
            if ckpt.remainder_units == 0 or hit_budget_outer:
                break
            tier_dcfg = decompile_cfg
            pass_used_backbone_only = False
            if sched_tier == 1:
                tier_cfg = copy.copy(pcfg)
                tier_cfg.backbone_lexical_r2 = max(float(pcfg.min_explained), eff_bb_r2)
                if pcfg.rd_cap_mult is None:
                    tier_cfg.rd_cap_mult = _RD_MULT_BACKBONE
                elif float(pcfg.rd_cap_mult) > 0.0 and math.isfinite(float(pcfg.rd_cap_mult)):
                    tier_cfg.rd_cap_mult = 0.25 * float(pcfg.rd_cap_mult)
                tier_cfg.peel_rare_tail = False
                if tier_dcfg is None:
                    tier_dcfg = ledger_mod.DecompileConfig(device=dev, dtype=dt, chunk_size=pcfg.chunk_size)
                if hasattr(tier_dcfg, "backbone_only"):
                    tier_dcfg = dataclasses.replace(tier_dcfg, backbone_only=True)
                    pass_used_backbone_only = True
            else:
                tier_cfg = pcfg
                if sched_tier == 2:
                    loop_cache.failed_unit_sets.clear()
                    # Refresh RS lenses ONCE between Pass 1 and Pass 2 if Pass 1 peeled any units
                    if len(ckpt.peeled_units) > loop_cache.rs_peeled_at_fit:
                        _refresh_rs_lenses_if_needed(force=True)

            tier_commits = 0
            band_recs: list[dict[str, Any]] = []
            mid_simplifies: list[dict[str, Any]] = []
            bands_since_simp = 0
            commits_since_simp = 0
            hit_budget = False
            is_followup_sweep = (sched_tier == 2) or (outer > 0)
            for b_idx, (lo, hi) in enumerate(bands):
                if ckpt.remainder_units == 0:
                    break
                _refresh_rs_lenses_if_needed()
                band_live_before = _band_live_units(lo, hi)
                if is_followup_sweep and band_live_before == 0:
                    continue
                later_live = sum(_band_live_units(lo2, hi2) for lo2, hi2 in bands[b_idx + 1 :])
                band_kl_start = cur_kl_loop
                if (
                    ckpt.orig.out > 1
                    and float(tier_cfg.max_cum_kl) > 0.0
                    and band_live_before > 0
                    and later_live > 0
                ):
                    rem_kl_band = max(0.0, float(tier_cfg.max_cum_kl) - band_kl_start)
                    w_band = float(band_live_before) / float(band_live_before + later_live)
                    band_alloc = rem_kl_band * min(1.0, 1.25 * w_band)
                    band_cap_kl = min(float(tier_cfg.max_cum_kl), band_kl_start + band_alloc)
                    band_cfg = _with_sub_budget(tier_cfg, band_cap_kl, ckpt.live_after_simplify_units)
                else:
                    band_cfg = tier_cfg
                band_rd_cap = _effective_rd_cap_per_unit(band_cfg, ckpt.live_after_simplify_units)
                band_stop_kl = band_kl_start + 0.95 * max(0.0, float(band_cfg.max_cum_kl) - band_kl_start)
                band_commits = 0
                band_hit_cap = False
                band_rej_r2 = 0
                band_rej_budget = 0
                prev_full_v = band_last_full_ver.get((lo, hi))
                skip_main_decompile = (
                    is_followup_sweep
                    and prev_full_v is not None
                    and not _has_upstream_commit_since(prev_full_v, hi)
                )
                for pass_i in range(0 if skip_main_decompile else n_passes):
                    if ckpt.remainder_units == 0:
                        break
                    rec = _call_peel_step(
                        ckpt, x, cfg=band_cfg, decompile_cfg=tier_dcfg,
                        pos_mask=pos_mask, layer_range=(lo, hi),
                        x_stream=x_stream, stream_stats=stream_stats,
                        decode_token=decode_token, encode_token=encode_token,
                        tokenizer=tokenizer, device=dev, dtype=dt,
                        _cache=loop_cache,
                    )
                    touched_p: set[int] = set()
                    dead_info = prune_dead_remainder(
                        ckpt.remainder,
                        touched_out=touched_p,
                        keep_router_sites=_site_rr_router_sites(ckpt),
                    )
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
                    rec["band_max_cum_tail_kl"] = round(_effective_max_cum_tail_kl(band_cfg), 5)
                    if band_rd_cap is not None:
                        rec["rd_cap_per_unit"] = round(float(band_rd_cap), 7)
                    if sched_tier is not None:
                        rec["schedule_tier"] = sched_tier
                    band_recs.append(rec)
                    n_c = len(rec.get("committed", ()))
                    band_rej_r2 += int(rec.get("tier1_rejected_r2", 0))
                    band_rej_budget += int(rec.get("tier1_rejected_budget", 0))
                    band_commits += n_c
                    tier_commits += n_c
                    outer_commits += n_c
                    if n_c > 0:
                        _record_dirty(lo)
                    cur_rec_kl = float(rec.get("cum_kl", 0.0))
                    cur_kl_loop = cur_rec_kl
                    if verbose:
                        t_tag = f" t{sched_tier}" if sched_tier is not None else ""
                        print(
                            f"  [peel_loop r{outer + 1}{t_tag}] L{lo:02d}..{hi:02d}: +{n_c} circuits "
                            f"(peeled={len(ckpt.peeled_units)}, rej_ma={rec.get('tier1_rejected_mean_ablate', 0)}, "
                            f"rej_b={rec.get('tier1_rejected_budget', 0)}) | cum_kl={cur_rec_kl:.4f} | {rec.get('elapsed_s', 0.0):.1f}s",
                            flush=True,
                        )
                    if cur_rec_kl >= pcfg.max_cum_kl * 0.95:
                        hit_budget = True
                        hit_budget_outer = True
                        band_hit_cap = True
                        break
                    if cur_rec_kl >= band_stop_kl:
                        band_hit_cap = True
                        break
                    if n_c == 0:
                        break
                if (
                    not skip_main_decompile
                    and not pass_used_backbone_only
                    and not band_hit_cap
                    and (sched_tier != 1 or (band_rej_r2 == 0 and band_rej_budget == 0))
                ):
                    band_last_full_ver[(lo, hi)] = commit_ver

                # Stratified rare-tail peeling across ALL layers in `[lo, hi)` (deferred to Pass 2 when two-tier active)
                if (
                    tier_cfg.peel_rare_tail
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
                                loop_cache.orig_ent_val, loop_cache.orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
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
                        rare_batches = _pack_band_rare_batches(
                            x_stream, stream_stats, ckpt.remainder, lo, hi,
                            max_fire_rate=pcfg.rare_max_fire_rate,
                            batch_docs=min(64, int(x_stream.shape[0])),
                            max_batches=pcfg.rare_max_batches,
                            seed=pcfg.seed,
                            excluded_units=ckpt.peeled_units,
                            build_rare_fn=build_rare_fn,
                        )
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
                                orig_ent_s, orig_expw_s = rslens_kl.precompute_hidden_kl_ref_from_hidden(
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

                            if (
                                x_guard_arg is not None
                                and loop_cache.hyb_guard_run is None
                                and loop_cache.cached_hyb_run is not None
                                and loop_cache.cached_hyb_run.logits is not None
                                and int(loop_cache.cached_hyb_run.logits.shape[0]) == int(x.shape[0])
                            ):
                                loop_cache.hyb_guard_run = _slice_hyb_run_batch(loop_cache.cached_hyb_run, vs, int(x.shape[0]))
                                loop_cache.hyb_guard_logits = loop_cache.hyb_guard_run.logits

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
                                layer_range=(lo, hi), x_eval_guard=x_guard_arg,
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
                            dead_r = prune_dead_remainder(
                                ckpt.remainder,
                                touched_out=touched_r,
                                keep_router_sites=_site_rr_router_sites(ckpt),
                            )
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
                            rec_r["band_max_cum_tail_kl"] = round(_effective_max_cum_tail_kl(band_cfg), 5)
                            if band_rd_cap is not None:
                                rec_r["rd_cap_per_unit"] = round(float(band_rd_cap), 7)
                            if sched_tier is not None:
                                rec_r["schedule_tier"] = sched_tier
                            band_recs.append(rec_r)

                            n_cr = len(rec_r.get("committed", ()))
                            if n_cr > 0:
                                band_commits += n_cr
                                tier_commits += n_cr
                                outer_commits += n_cr
                                _record_dirty(lo)
                                loop_cache.cached_hyb_run = None
                                loop_cache.cached_relp = None
                                loop_cache.cur_fid = None
                                loop_cache.ev_val_env = None
                            cur_rk = float(rec_r.get("cum_kl", 0.0))
                            if rec_r.get("guard_kl") is not None:
                                cur_kl_loop = float(rec_r["guard_kl"])
                            if cur_rk >= band_stop_kl or cur_rk >= pcfg.max_cum_kl * 0.95:
                                # Only abort the outer `peel_loop` if GENERAL-val `guard_kl` hit budget!
                                guard_kl_eff: float | None = (
                                    float(rec_r["guard_kl"]) if rec_r.get("guard_kl") is not None else None
                                )
                                if guard_kl_eff is None:
                                    if n_cr == 0 and loop_cache.cur_fid is not None:
                                        guard_kl_eff = float(loop_cache.cur_fid.get("cum_kl", 0.0))
                                    else:
                                        fid_g_chk = ckpt.eval_cumulative_fidelity(
                                            x_val_general,
                                            orig_logits=orig_lg_g, orig_lse=orig_lse_g,
                                            orig_ent=orig_ent_g, orig_expw=orig_expw_g,
                                            pos_mask=(None if pos_mask is None else pos_mask[vs:]),
                                            device=dev, dtype=dt,
                                            prepared_rem=loop_cache.prep_rem, prepared_orig=prep_o_loop,
                                            encode_token=encode_token, chunk_size=pcfg.chunk_size,
                                            compute_program_dof=False,
                                        )
                                        loop_cache.cur_fid = fid_g_chk
                                        guard_kl_eff = float(fid_g_chk.get("cum_kl", 0.0))
                                rec_r["guard_kl"] = round(float(guard_kl_eff), 5)
                                cur_kl_loop = float(guard_kl_eff)
                                if guard_kl_eff >= pcfg.max_cum_kl * 0.95:
                                    hit_budget = True
                                    hit_budget_outer = True
                                    band_hit_cap = True
                                break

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
                        if s_mid.get("accepted"):
                            _record_dirty(lo)
                            if s_mid.get("cum_kl") is not None:
                                cur_kl_loop = float(s_mid["cum_kl"])
                            if x_stream is not None and s_mid.get("removed_ov_mlp", 0) >= remine_min_removed:
                                stream_stats = _remine_stream_after_band(stream_stats, hi)
                elif run_simplify_remainder and band_commits > 0 and ckpt.remainder_units > 0 and not hit_budget:
                    # Fast band-local `simplify(..., layers=(lo, hi), compact=False)` frees dead Q/K/B_h/alpha/beta!
                    if "layers" in inspect.signature(simp_mod.simplify).parameters:
                        s_band = _tight_simplify_remainder(layers=(lo, hi), cur_kl_hint=cur_kl_hint_b)
                        mid_simplifies.append({"after_band": [lo, hi], **s_band})
                        if s_band.get("accepted"):
                            _record_dirty(lo)
                            if x_stream is not None and s_band.get("removed_ov_mlp", 0) >= remine_min_removed:
                                stream_stats = _remine_stream_after_band(stream_stats, hi)
                if hit_budget:
                    break

            simp_info: dict[str, Any] | None = None
            if run_simplify_remainder and tier_commits > 0 and ckpt.remainder_units > 0 and not mid_simplifies:
                cur_kl_hint_end = float(band_recs[-1].get("cum_kl", 0.0)) if band_recs else 0.0
                simp_info = _tight_simplify_remainder(cur_kl_hint=cur_kl_hint_end)
                if simp_info.get("accepted"):
                    _record_dirty(0)
                if (
                    simp_info.get("accepted")
                    and x_stream is not None
                    and (sched_tier == 1 or outer + 1 < max(1, int(max_outer_rounds)))
                    and simp_info.get("removed_ov_mlp", 0) >= max(16, int(0.05 * max(1, ckpt.live_after_simplify_units)))
                ):
                    stream_stats = _mine_stream()

            comp = compact_checkpoint(ckpt)
            sw_entry: dict[str, Any] = {
                "outer_round": outer + 1,
                "committed_count": tier_commits,
                "bands": band_recs,
                "mid_band_simplifies": mid_simplifies,
                "simplify_remainder": simp_info,
                "compact": comp,
            }
            if sched_tier is not None:
                sw_entry["schedule_tier"] = sched_tier
            sweep_logs.append(sw_entry)
            if loop_cache.cur_fid is not None:
                last_kl_t = float(loop_cache.cur_fid.get("cum_kl", 0.0))
            else:
                last_gen_rec = next((r for r in reversed(band_recs) if "rare_tail_batch" not in r), None)
                if last_gen_rec is not None:
                    last_kl_t = float(last_gen_rec.get("cum_kl", 0.0))
                elif band_recs:
                    last_kl_t = float(band_recs[-1].get("guard_kl", band_recs[-1].get("cum_kl", 0.0)))
                else:
                    last_kl_t = 0.0
            if last_kl_t >= pcfg.max_cum_kl * 0.95:
                hit_budget_outer = True

        if outer_commits == 0 or ckpt.remainder_units == 0 or hit_budget_outer:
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
    if _state_out is not None:
        _state_out["stream_stats"] = stream_stats
        _state_out["rs_lenses"] = loop_cache.cached_rs_lenses
        _state_out["rs_peeled_at_fit"] = loop_cache.rs_peeled_at_fit
        _state_out["orig_logits_val"] = loop_cache.orig_logits_val
        _state_out["orig_lse_val"] = loop_cache.orig_lse_val
        _state_out["orig_ent_val"] = loop_cache.orig_ent_val
        _state_out["orig_expw_val"] = loop_cache.orig_expw_val
    out_loop: dict[str, Any] = {
        "final": final_fid,
        "simplify_initial": simplify_initial_info,
        "sweeps": sweep_logs,
        "resolved_max_cum_kl": round(float(pcfg.max_cum_kl), 5),
        "pruned_dead_total": {
            "dead_ov_channels": tot_dead_ov,
            "dead_mlp_units": tot_dead_mlp,
            "dead_heads": tot_dead_heads,
            "dead_routers": tot_dead_routers,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if resolved_base_ent is not None:
        out_loop["base_entropy"] = round(float(resolved_base_ent), 5)
    return out_loop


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
    rs_lenses: lens.RSLenses | None = None,
    rs_peeled_at_fit: int = -1,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    verbose: bool = False,
    _state_out: dict[str, Any] | None = None,
    _orig_refs_in: dict[str, Any] | None = None,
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
        has_pre_bridges_p = any(
            ((not _is_post_draft(c)) or _has_site_r_refine_bridges(c)) and c.bridges
            for c in ckpt.circuits
        )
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
                    prepared_rem=shared_prep_rem,
                ))
                if has_pre_bridges_p
                else None
            )
        elif has_pre_bridges_p:
            inj_st = ckpt.eval_inject_chunk(
                x_stream, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                inj_dev=torch.device("cpu"), inj_dt=dt, prepared_rem=shared_prep_rem,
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
    n_g_guard = int(x_guard.shape[0])
    if use_hidden_kl_p:
        in_ent = _orig_refs_in.get("orig_ent_val") if _orig_refs_in else None
        in_expw = _orig_refs_in.get("orig_expw_val") if _orig_refs_in else None
        if (
            in_ent is not None and in_expw is not None
            and int(in_ent.shape[0]) >= n_g_guard
            and int(in_expw.shape[0]) >= n_g_guard
        ):
            orig_ent_guard = in_ent[:n_g_guard]
            orig_expw_guard = in_expw[:n_g_guard]
        else:
            orig_hid_guard = _interpret_logits_chunked(
                ckpt.orig, x_guard, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                prepared=shared_prep_orig, return_hidden=True,
            )
            orig_ent_guard, orig_expw_guard = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                orig_hid_guard, shared_prep_orig.reads, cand_reads=shared_prep_rem.reads,
            )
    else:
        in_lg = _orig_refs_in.get("orig_logits_val") if _orig_refs_in else None
        in_lse = _orig_refs_in.get("orig_lse_val") if _orig_refs_in else None
        if in_lg is not None and int(in_lg.shape[0]) >= n_g_guard:
            orig_logits_guard = in_lg[:n_g_guard]
            orig_lse_guard = (
                in_lse[:n_g_guard]
                if (in_lse is not None and int(in_lse.shape[0]) >= n_g_guard)
                else _precompute_lse(orig_logits_guard)
            )
        else:
            orig_logits_guard = _interpret_logits_chunked(
                ckpt.orig, x_guard, chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=shared_prep_orig,
            )
            orig_lse_guard = _precompute_lse(orig_logits_guard)
    shared_io: dict[str, Any] = {}
    shared_hyb_guard_run: interp.Run | None = None
    shared_hyb_guard_logits: torch.Tensor | None = None
    shared_rs_lenses: lens.RSLenses | None = rs_lenses
    shared_metric_cache: dict[Any, Any] = {}
    rs_peeled_at_fit = (
        rs_peeled_at_fit
        if (rs_lenses is not None and rs_peeled_at_fit >= 0)
        else len(ckpt.peeled_units)
    )

    def _fit_shared_rs() -> None:
        nonlocal shared_rs_lenses, rs_peeled_at_fit
        T_g = int(x_general.shape[1])
        n_rs_docs = min(max(1, vs_gen), 16)
        n_rs_seq = min(T_g, 128)
        inj_gen = ckpt.eval_inject_chunk(
            x_general[:n_rs_docs, :n_rs_seq], max_one_hot=pcfg.max_discrete_table,
            encode_token=encode_token, inj_dev=dev, inj_dt=dt,
            prepared_rem=shared_prep_rem,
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
            prepared=shared_prep_rem,
        )
        rs_peeled_at_fit = len(ckpt.peeled_units)
        shared_metric_cache.clear()

    if ckpt.remainder.n_layers >= 1 and (decompile_cfg is None or decompile_cfg.fit_rs_lens):
        if (
            shared_rs_lenses is None
            or (len(ckpt.peeled_units) - rs_peeled_at_fit) > 0.05 * ckpt._total_orig_units
        ):
            _fit_shared_rs()

    if pcfg.kl_frac is not None and ckpt.orig.out > 1:
        pcfg, _ = _resolve_kl_budget_from_entropy(
            pcfg, ckpt.orig,
            orig_ent_val=orig_ent_guard,
            orig_logits_val=orig_logits_guard,
            orig_lse_val=orig_lse_guard,
        )
    eff_probe_inc_p = _effective_probe_max_kl_inc(pcfg)
    domain_logs: dict[str, Any] = {}
    tot_dead_ov = tot_dead_mlp = tot_dead_heads = tot_dead_routers = 0
    same_gen_guard = int(x_general[vs_gen:].shape[0]) == int(x_guard.shape[0])
    prev_gen_tail_kl: float | None = None
    last_gen_fid_cached: dict[str, Any] | None = None
    probe_step_cfg = copy.copy(pcfg)
    probe_step_cfg.min_explained = max(float(pcfg.min_explained), min(0.85, float(pcfg.min_explained) + 0.10))

    valid_probes = [
        (dom, x_p) for dom, x_p in probe_batches.items()
        if x_p.ndim == 2 and x_p.shape[0] >= 2
    ]

    # Measure initial general-prose guard KL ONCE when multi-domain water-filling is active
    # (cached in `shared_hyb_guard_run` for Band 0 reuse!)
    cur_guard_kl_p = 0.0
    if len(valid_probes) > 1 and ckpt.orig.out > 1:
        shared_hyb_guard_run = ckpt.run_hybrid(
            x_guard, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl_p,
            prepared_rem=shared_prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
            resid_only=True,
        )
        shared_hyb_guard_logits = shared_hyb_guard_run.logits
        if use_hidden_kl_p:
            assert orig_ent_guard is not None and orig_expw_guard is not None
            cur_guard_kl_p, g_t0 = _kl_tail_hidden(
                orig_ent_guard, orig_expw_guard, shared_hyb_guard_logits, shared_prep_rem.reads, None,
            )
            prev_gen_tail_kl = float(g_t0)
        else:
            assert orig_logits_guard is not None
            cur_guard_kl_p, g_t0 = _kl_tail(
                orig_logits_guard, shared_hyb_guard_logits, None, base_lse=orig_lse_guard,
            )
            prev_gen_tail_kl = float(g_t0)

    def _run_domain_pass(dom_list: list[tuple[str, torch.Tensor]], *, is_cleanup: bool = False) -> list[tuple[str, torch.Tensor]]:
        nonlocal shared_prep_rem, shared_hyb_guard_run, shared_hyb_guard_logits
        nonlocal shared_rs_lenses, rs_peeled_at_fit
        nonlocal tot_dead_ov, tot_dead_mlp, tot_dead_heads, tot_dead_routers
        nonlocal prev_gen_tail_kl, last_gen_fid_cached, cur_guard_kl_p

        capped_next: list[tuple[str, torch.Tensor]] = []
        n_doms = len(dom_list)
        for d_idx, (dom, x_probe) in enumerate(dom_list):
            if ckpt.remainder_units == 0:
                break
            if ckpt.orig.out > 1 and cur_guard_kl_p >= float(pcfg.max_cum_kl) * 0.995:
                break
            # Water-fill remaining general-prose guard headroom across remaining domains so the first
            # domain never monopolizes Phase B (unused headroom automatically rolls forward!).
            rem_doms = n_doms - d_idx
            dom_kl_start = cur_guard_kl_p
            if ckpt.orig.out > 1 and rem_doms > 1 and float(pcfg.max_cum_kl) > 0.0:
                rem_g_dom = max(0.0, float(pcfg.max_cum_kl) - dom_kl_start)
                dom_alloc = rem_g_dom * min(1.0, 1.25 / float(rem_doms))
                dom_guard_cap = min(float(pcfg.max_cum_kl), dom_kl_start + dom_alloc)
                dom_step_cfg = _with_sub_budget(probe_step_cfg, dom_guard_cap, ckpt.live_after_simplify_units)
            else:
                dom_guard_cap = float(pcfg.max_cum_kl)
                dom_step_cfg = probe_step_cfg
            dom_stop_kl = dom_kl_start + 0.95 * max(0.0, dom_guard_cap - dom_kl_start)
            dom_hit_guard_cap = False

            # Refresh shared `rs_lenses` only if >5% of units have been peeled since last fit!
            if shared_rs_lenses is not None and (len(ckpt.peeled_units) - rs_peeled_at_fit) > 0.05 * ckpt._total_orig_units:
                _fit_shared_rs()

            # Snapshot checkpoint state before this domain (sharing immutable embed/reads/pos & ASTs!)
            snap_circuits = _snapshot_circuits(ckpt.circuits)
            snap_remainder = _snapshot_remainder_layers(ckpt.remainder)
            snap_score_exprs = list(ckpt.score_exprs)
            snap_glosses = dict(ckpt.glosses)
            snap_history = list(ckpt.history)
            snap_round_idx = ckpt.round_idx
            snap_simp_removed = ckpt.simplified_removed_units
            snap_peeled_n = len(ckpt.peeled_units)
            snap_rem_u = ckpt.remainder_units
            snap_dead = (tot_dead_ov, tot_dead_mlp, tot_dead_heads, tot_dead_routers)
            snap_rs_lenses = shared_rs_lenses
            snap_rs_peeled = rs_peeled_at_fit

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
                orig_ent_p, orig_expw_p = rslens_kl.precompute_hidden_kl_ref_from_hidden(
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

            # Populate `dom_cache.cached_hyb_run` ONCE on full `x_probe` scoped to Band 0 layers
            # and slice `[vs_p:]` for `probe_base_kl_dom` (0 redundant forward passes on Band 0!)
            dom_b0_cl: set[int] | None = None
            dom_resid_only = not bands
            if bands:
                _b0_set = set(range(bands[0][0], bands[0][1]))
                if len(_b0_set) < L:
                    dom_b0_cl = _b0_set
            dom_hyb_full = ckpt.run_hybrid(
                x_probe, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl_p,
                prepared_rem=shared_prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                resid_only=dom_resid_only, cache_layers=dom_b0_cl,
            )
            dom_cache.cached_hyb_run = dom_hyb_full
            hyb_probe_base = dom_hyb_full.logits[vs_p:]
            if use_hidden_kl_p:
                assert orig_ent_p is not None and orig_expw_p is not None
                probe_base_kl_dom, _ = _kl_tail_hidden(
                    orig_ent_p, orig_expw_p, hyb_probe_base, shared_prep_rem.reads, None,
                )
            elif ckpt.orig.out == 1:
                assert orig_probe_val is not None
                probe_base_kl_dom = max(0.0, 1.0 - _scalar_r2(orig_probe_val, hyb_probe_base, None))
            else:
                assert orig_probe_val is not None
                probe_base_kl_dom, _ = _kl_tail(orig_probe_val, hyb_probe_base, None, base_lse=orig_lse_p)

            dom_recs: list[dict[str, Any]] = []
            dom_commits: list[str] = []
            for lo, hi in bands:
                if ckpt.remainder_units == 0:
                    break
                rec = _call_peel_step(
                    ckpt, x_probe, cfg=dom_step_cfg, decompile_cfg=decompile_cfg,
                    layer_range=(lo, hi), x_eval_guard=x_guard,
                    stream_stats=stream_stats,
                    probe_base_kl=probe_base_kl_dom,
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
                dead_info = prune_dead_remainder(
                    ckpt.remainder,
                    touched_out=touched_p,
                    keep_router_sites=_site_rr_router_sites(ckpt),
                )
                if touched_p:
                    ckpt.invalidate_remainder_units(invalidate_cache=False, touched_layers=touched_p)
                if shared_prep_rem is not None and touched_p:
                    np_sp = shared_prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
                    for tl in touched_p:
                        shared_prep_rem.layers[tl] = np_sp.layers[tl]
                tot_dead_ov += dead_info["dead_ov_channels"]
                tot_dead_mlp += dead_info["dead_mlp_units"]
                tot_dead_heads += dead_info["dead_heads"]
                tot_dead_routers += dead_info.get("dead_routers", 0)
                rec["pruned_dead"] = dead_info
                rec["dom_guard_cap"] = round(float(dom_guard_cap), 5)
                dom_recs.append(rec)
                dom_commits.extend(rec.get("committed", ()))
                rec_guard_kl = rec.get("guard_kl")
                rec_probe_kl = rec.get("probe_kl")
                if verbose:
                    g_str = f"guard_kl={float(rec_guard_kl):.4f}" if rec_guard_kl is not None else f"cum_kl={float(rec.get('cum_kl', 0.0)):.4f}"
                    p_str = (
                        f" probe_kl={float(rec_probe_kl):.4f} (base={probe_base_kl_dom:.4f})"
                        if rec_probe_kl is not None
                        else ""
                    )
                    tag_c = " cleanup" if is_cleanup else ""
                    print(
                        f"  [probe:{dom}{tag_c}] L{lo:02d}..{hi:02d}: +{len(rec.get('committed', ()))} "
                        f"(rej_ma={rec.get('tier1_rejected_mean_ablate', 0)}, rej_b={rec.get('tier1_rejected_budget', 0)}) "
                        f"| {g_str}/{dom_guard_cap:.4f}{p_str} | {rec.get('elapsed_s', 0.0):.1f}s",
                        flush=True,
                    )
                if rec_guard_kl is not None and float(rec_guard_kl) >= dom_stop_kl:
                    if dom_guard_cap < float(pcfg.max_cum_kl) - 1e-6:
                        dom_hit_guard_cap = True
                    break
                if rec_probe_kl is not None and float(rec_probe_kl) >= probe_base_kl_dom + eff_probe_inc_p * 0.95:
                    break
                if rec_guard_kl is None and rec_probe_kl is None and float(rec.get("cum_kl", 0.0)) >= dom_stop_kl:
                    if dom_guard_cap < float(pcfg.max_cum_kl) - 1e-6:
                        dom_hit_guard_cap = True
                    break

            # Strict post-domain guard on full held-out `x_general[vs_gen:]` (reusing `dom_recs[-1]` when `same_gen_guard`!)
            if (
                dom_commits
                or len(ckpt.circuits) != len(snap_circuits)
                or len(ckpt.peeled_units) != snap_peeled_n
                or ckpt.remainder_units != snap_rem_u
                or ckpt.simplified_removed_units != snap_simp_removed
            ):
                last_dom_rec = dom_recs[-1] if dom_recs else None
                if (
                    same_gen_guard
                    and last_dom_rec is not None
                    and last_dom_rec.get("guard_kl") is not None
                    and last_dom_rec.get("guard_tail_kl") is not None
                ):
                    g_kl_d = float(last_dom_rec["guard_kl"])
                    g_tkl_d = float(last_dom_rec["guard_tail_kl"])
                    gen_fid_dom: dict[str, Any] = {
                        "round": ckpt.round_idx,
                        "n_circuits": len(ckpt.circuits),
                        "simplified_removed_units": ckpt.simplified_removed_units,
                        "live_after_simplify_units": ckpt.live_after_simplify_units,
                        "peeled_units": len(ckpt.peeled_units),
                        "peeled_routers": len(ckpt.peeled_routers),
                        "router_circuits": ckpt.router_circuits,
                        "remainder_units": ckpt.remainder_units,
                        "total_units": ckpt._total_orig_units,
                        "peeled_fraction": ckpt.peeled_fraction,
                        "peeled_of_orig": ckpt.peeled_of_orig,
                        "explained_fraction": ckpt.explained_fraction,
                        "total_explained_fraction": ckpt.total_explained_fraction,
                        "hole_fraction": ckpt.hole_fraction,
                        "cum_kl": round(g_kl_d, 5),
                        "cum_tail_kl": round(g_tkl_d, 5),
                        "program_dof": int(sum(int(c.expr_dof) for c in ckpt.circuits)),
                    }
                    if ckpt.orig.out == 1:
                        gen_fid_dom["cum_r2"] = round(max(0.0, 1.0 - g_kl_d), 4)
                else:
                    if x_probe.shape[1] != x_guard.shape[1]:
                        shared_hyb_guard_run = None
                        shared_hyb_guard_logits = None
                    gen_fid_dom = ckpt.eval_cumulative_fidelity(
                        x_general[vs_gen:],
                        orig_logits=(orig_logits_guard if same_gen_guard else None),
                        orig_lse=(orig_lse_guard if same_gen_guard else None),
                        orig_ent=(orig_ent_guard if same_gen_guard else None),
                        orig_expw=(orig_expw_guard if same_gen_guard else None),
                        hyb_logits=(shared_hyb_guard_logits if (same_gen_guard and not use_hidden_kl_p) else None),
                        hyb_hidden=(shared_hyb_guard_logits if (same_gen_guard and use_hidden_kl_p) else None),
                        device=dev, dtype=dt, prepared_rem=shared_prep_rem, prepared_orig=shared_prep_orig,
                        encode_token=encode_token, chunk_size=pcfg.chunk_size,
                        compute_program_dof=False,
                    )
                if ckpt.orig.out == 1:
                    gen_ok = float(gen_fid_dom.get("cum_r2", 1.0 - gen_fid_dom["cum_kl"])) >= pcfg.min_cum_r2
                else:
                    eff_tail_cap_dom = _effective_tail_cap(_effective_max_cum_tail_kl(pcfg), prev_gen_tail_kl)
                    gen_ok = (
                        float(gen_fid_dom["cum_kl"]) <= pcfg.max_cum_kl
                        and float(gen_fid_dom["cum_tail_kl"]) <= eff_tail_cap_dom
                    )
                if not gen_ok:
                    ckpt.circuits = snap_circuits
                    ckpt.remainder = snap_remainder
                    ckpt.score_exprs = snap_score_exprs
                    ckpt.glosses = snap_glosses
                    ckpt.history = snap_history
                    ckpt.round_idx = snap_round_idx
                    ckpt.simplified_removed_units = snap_simp_removed
                    ckpt._env_cache.clear()
                    ckpt.invalidate_remainder_units(invalidate_cache=True)
                    shared_prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
                    shared_hyb_guard_run = None
                    shared_hyb_guard_logits = None
                    shared_rs_lenses = snap_rs_lenses
                    rs_peeled_at_fit = snap_rs_peeled
                    shared_metric_cache.clear()
                    tot_dead_ov, tot_dead_mlp, tot_dead_heads, tot_dead_routers = snap_dead
                    if is_cleanup and dom in domain_logs:
                        domain_logs[dom]["cleanup_rolled_back"] = True
                    else:
                        domain_logs[dom] = {
                            "committed": [],
                            "rolled_back": True,
                            "rejected_general_kl": gen_fid_dom["cum_kl"],
                            "rejected_general_tail_kl": gen_fid_dom["cum_tail_kl"],
                            "dom_guard_cap": round(float(dom_guard_cap), 5),
                            "bands": dom_recs,
                        }
                else:
                    cur_guard_kl_p = float(gen_fid_dom["cum_kl"])
                    prev_gen_tail_kl = float(gen_fid_dom["cum_tail_kl"])
                    last_gen_fid_cached = dict(gen_fid_dom)
                    if dom_hit_guard_cap:
                        capped_next.append((dom, x_probe))
                    if is_cleanup and dom in domain_logs and not domain_logs[dom].get("rolled_back"):
                        domain_logs[dom]["committed"] = list(domain_logs[dom]["committed"]) + dom_commits
                        domain_logs[dom]["bands"] = list(domain_logs[dom]["bands"]) + dom_recs
                        domain_logs[dom]["general_kl"] = gen_fid_dom["cum_kl"]
                        domain_logs[dom]["general_tail_kl"] = gen_fid_dom["cum_tail_kl"]
                        domain_logs[dom]["dom_guard_cap"] = round(float(dom_guard_cap), 5)
                    else:
                        domain_logs[dom] = {
                            "committed": dom_commits,
                            "rolled_back": False,
                            "general_kl": gen_fid_dom["cum_kl"],
                            "general_tail_kl": gen_fid_dom["cum_tail_kl"],
                            "dom_guard_cap": round(float(dom_guard_cap), 5),
                            "bands": dom_recs,
                        }
            else:
                if (
                    same_gen_guard
                    and last_gen_fid_cached is None
                    and dom_recs
                    and dom_recs[-1].get("guard_kl") is not None
                    and dom_recs[-1].get("guard_tail_kl") is not None
                ):
                    g_kl_0 = float(dom_recs[-1]["guard_kl"])
                    g_tkl_0 = float(dom_recs[-1]["guard_tail_kl"])
                    cur_guard_kl_p = g_kl_0
                    last_gen_fid_cached = {
                        "round": ckpt.round_idx,
                        "n_circuits": len(ckpt.circuits),
                        "simplified_removed_units": ckpt.simplified_removed_units,
                        "live_after_simplify_units": ckpt.live_after_simplify_units,
                        "peeled_units": len(ckpt.peeled_units),
                        "peeled_routers": len(ckpt.peeled_routers),
                        "router_circuits": ckpt.router_circuits,
                        "remainder_units": ckpt.remainder_units,
                        "total_units": ckpt._total_orig_units,
                        "peeled_fraction": ckpt.peeled_fraction,
                        "peeled_of_orig": ckpt.peeled_of_orig,
                        "explained_fraction": ckpt.explained_fraction,
                        "total_explained_fraction": ckpt.total_explained_fraction,
                        "hole_fraction": ckpt.hole_fraction,
                        "cum_kl": round(g_kl_0, 5),
                        "cum_tail_kl": round(g_tkl_0, 5),
                    }
                    if ckpt.orig.out == 1:
                        last_gen_fid_cached["cum_r2"] = round(max(0.0, 1.0 - g_kl_0), 4)
                if not (is_cleanup and dom in domain_logs):
                    domain_logs[dom] = {
                        "committed": dom_commits,
                        "rolled_back": False,
                        "dom_guard_cap": round(float(dom_guard_cap), 5),
                        "bands": dom_recs,
                    }

            # Evict probe-specific cached env/inject tensors so completed probe domains don't linger in RAM
            ckpt.evict_tensor_caches(x_probe)
            ckpt.evict_tensor_caches(x_probe[vs_p:])
            if dom_cache.cached_x_val is not None:
                ckpt.evict_tensor_caches(dom_cache.cached_x_val)
            dom_cache.cached_hyb_run = None
            dom_cache.cached_x_val = None
            dom_cache.ev_val_env = None
            del dom_hyb_full, dom_cache

        return capped_next

    capped_doms = _run_domain_pass(valid_probes, is_cleanup=False)
    # If any domains hit their fair-share guard cap and unused headroom remains after all domains
    # received their share, run one cleanup pass over only the capped domains!
    if (
        ckpt.orig.out > 1
        and capped_doms
        and ckpt.remainder_units > 0
        and cur_guard_kl_p < float(pcfg.max_cum_kl) * 0.90
        and (float(pcfg.max_cum_kl) - cur_guard_kl_p) > 0.01 * float(pcfg.max_cum_kl)
    ):
        _run_domain_pass(capped_doms, is_cleanup=True)

    if same_gen_guard and last_gen_fid_cached is not None:
        final_gen = dict(last_gen_fid_cached)
        final_gen["round"] = ckpt.round_idx
        final_gen["n_circuits"] = len(ckpt.circuits)
        final_gen["simplified_removed_units"] = ckpt.simplified_removed_units
        final_gen["live_after_simplify_units"] = ckpt.live_after_simplify_units
        final_gen["peeled_units"] = len(ckpt.peeled_units)
        final_gen["peeled_routers"] = len(ckpt.peeled_routers)
        final_gen["router_circuits"] = ckpt.router_circuits
        final_gen["remainder_units"] = ckpt.remainder_units
        final_gen["peeled_fraction"] = ckpt.peeled_fraction
        final_gen["peeled_of_orig"] = ckpt.peeled_of_orig
        final_gen["explained_fraction"] = ckpt.explained_fraction
        final_gen["total_explained_fraction"] = ckpt.total_explained_fraction
        final_gen["hole_fraction"] = ckpt.hole_fraction
        final_gen["program_dof"] = shrdlu.program_dof(ckpt.build_program(simplify=True))
    else:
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
    if _state_out is not None:
        _state_out["stream_stats"] = stream_stats
        _state_out["rs_lenses"] = shared_rs_lenses
        _state_out["rs_peeled_at_fit"] = rs_peeled_at_fit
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
    x_eval_guard: torch.Tensor | None = None,
    cfg: PeelConfig | None = None,
    max_zooids: int = 2,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    _cache: _PeelCache | None = None,
) -> dict[str, Any]:
    """Discover unexplained hotspots on one prompt via `decompile_prompt(ckpt.remainder, ...)`,
    then test promoting them into `ckpt` under held-out corpus (+ optional guard) and cumulative fidelity gates."""
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(
        device or pcfg.device,
        dtype or pcfg.dtype,
        fallback_device=x_corpus.device,
        work_size=x_corpus.numel() * ckpt.orig.d,
    )

    # Normalize 1D `[T]`, 2D `[1, T]`, or batched 2D `[B_p, T]` prompts safely without crashing
    if x_prompt.ndim == 1:
        x_prompt_1 = x_prompt.unsqueeze(0)
    elif x_prompt.ndim == 2 and x_prompt.shape[0] >= 1:
        x_prompt_1 = x_prompt[:1]
    else:
        raise ValueError(f"peel_from_prompt expects [T] or [B, T] prompt tensor, got shape {tuple(x_prompt.shape)}")

    vs = max(1, int(x_corpus.shape[0]) // 2)
    x_dev_c = x_corpus.to(dev)
    T_c = int(x_corpus.shape[1])
    x_val_local = x_dev_c[vs:] if vs < int(x_dev_c.shape[0]) else x_dev_c
    use_guard = (
        x_eval_guard is not None
        and x_eval_guard.ndim == 2
        and int(x_eval_guard.shape[0]) >= 1
        and int(x_eval_guard.shape[1]) == T_c
    )
    if use_guard:
        assert x_eval_guard is not None
        x_val = torch.cat([x_val_local, x_eval_guard.to(dev)], dim=0)
    else:
        x_val = x_val_local

    p_cache = _cache if _cache is not None else _PeelCache()
    if p_cache.prep_rem is None:
        p_cache.prep_rem = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    prep_rem = p_cache.prep_rem
    prep_orig = _ensure_prep_orig(p_cache, ckpt, dev, dt)
    use_hidden_kl = ckpt.orig.out >= 4096

    # Key cached orig references on corpus/guard identity, shape, and remainder readout weights (not shape alone!)
    ref_key = (
        id(x_corpus),
        id(x_eval_guard) if use_guard else None,
        tuple(x_val.shape),
        int(ckpt.remainder.reads.ctypes.data),
        float(ckpt.remainder.reads.sum()),
    )
    cached_ref_key = p_cache.shared_io.get("_orig_ref_key")
    cached_c_wref = p_cache.shared_io.get("_orig_ref_corpus_wref")
    cached_g_wref = p_cache.shared_io.get("_orig_ref_guard_wref")
    key_matches = (
        cached_ref_key == ref_key
        and (cached_c_wref is None or cached_c_wref() is x_corpus)
        and ((not use_guard) or cached_g_wref is None or cached_g_wref() is x_eval_guard)
    )

    def _ref_matches(t: torch.Tensor | None) -> bool:
        return key_matches and t is not None and t.ndim >= 2 and tuple(t.shape[:2]) == (int(x_val.shape[0]), T_c)

    def _record_ref_key() -> None:
        if _cache is None:
            return
        p_cache.shared_io["_orig_ref_key"] = ref_key
        try:
            p_cache.shared_io["_orig_ref_corpus_wref"] = weakref.ref(x_corpus)
        except TypeError:
            p_cache.shared_io["_orig_ref_corpus_wref"] = None
        if use_guard and x_eval_guard is not None:
            try:
                p_cache.shared_io["_orig_ref_guard_wref"] = weakref.ref(x_eval_guard)
            except TypeError:
                p_cache.shared_io["_orig_ref_guard_wref"] = None
        else:
            p_cache.shared_io["_orig_ref_guard_wref"] = None

    if use_hidden_kl:
        if _ref_matches(p_cache.orig_ent_val) and _ref_matches(p_cache.orig_expw_val):
            orig_ent_val = p_cache.orig_ent_val
            orig_expw_val = p_cache.orig_expw_val
        else:
            orig_hid_val = _interpret_logits_chunked(
                ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                prepared=prep_orig, return_hidden=True,
            )
            orig_ent_val, orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                orig_hid_val, prep_orig.reads, cand_reads=prep_rem.reads,
            )
            del orig_hid_val
            if _cache is not None:
                p_cache.orig_ent_val = orig_ent_val
                p_cache.orig_expw_val = orig_expw_val
                _record_ref_key()
        orig_logits_val = None
        orig_lse_val = None
    else:
        if _ref_matches(p_cache.orig_logits_val):
            orig_logits_val = p_cache.orig_logits_val
            orig_lse_val = p_cache.orig_lse_val
            if orig_lse_val is None and orig_logits_val is not None and orig_logits_val.shape[-1] > 1:
                orig_lse_val = _precompute_lse(orig_logits_val)
                if _cache is not None:
                    p_cache.orig_lse_val = orig_lse_val
        else:
            orig_logits_val = _interpret_logits_chunked(
                ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=prep_orig,
            )
            orig_lse_val = _precompute_lse(orig_logits_val) if orig_logits_val.shape[-1] > 1 else None
            if _cache is not None:
                p_cache.orig_logits_val = orig_logits_val
                p_cache.orig_lse_val = orig_lse_val
                _record_ref_key()
        orig_ent_val = None
        orig_expw_val = None

    if ckpt.remainder_units == 0 or ckpt.orig.vocab is None:
        rec_done = ckpt.eval_cumulative_fidelity(
            x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
            orig_ent=orig_ent_val, orig_expw=orig_expw_val,
            device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
        rec_done["promoted_from_prompt"] = []
        rec_done["prompt_zooids"] = 0
        rec_done["pruned_dead"] = {"dead_ov_channels": 0, "dead_mlp_units": 0, "dead_heads": 0, "dead_routers": 0}
        rec_done["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return rec_done

    has_pre_bridges_p = any(
        ((not _is_post_draft(c)) or _has_site_r_refine_bridges(c)) and c.bridges
        for c in ckpt.circuits
    )
    if ckpt.remainder.n_layers >= 1:
        need_rs = (
            p_cache.cached_rs_lenses is None
            or (len(ckpt.peeled_units) - p_cache.rs_peeled_at_fit) > 0.05 * ckpt._total_orig_units
            or p_cache.shared_io.get("_rs_corpus_id") != id(x_corpus)
        )
        if need_rs:
            n_rs_docs = min(max(1, vs), 16)
            n_rs_seq = min(T_c, 128)
            x_rs = x_corpus[:n_rs_docs, :n_rs_seq]
            inj_rs = (
                ckpt.eval_inject_chunk(
                    x_rs, max_one_hot=pcfg.max_discrete_table,
                    encode_token=encode_token, inj_dev=dev, inj_dt=dt,
                    prepared_rem=prep_rem,
                )
                if has_pre_bridges_p
                else None
            )
            n_probes_rs = min(ckpt.remainder.d, 128) if ckpt.remainder.d >= 256 else None
            p_cache.cached_rs_lenses = lens.fit_rs_lenses(
                ckpt.remainder,
                x_rs.to(dev),
                device=dev,
                dtype=dt,
                skip_first=min(4, max(0, T_c // 8)) if T_c >= 16 else 0,
                max_docs=n_rs_docs,
                max_seq=n_rs_seq,
                inject_resid=(inj_rs or None),
                n_probes=n_probes_rs,
                prepared=prep_rem,
            )
            p_cache.rs_peeled_at_fit = len(ckpt.peeled_units)
            p_cache.shared_io["_rs_corpus_id"] = id(x_corpus)

    inj_p = (
        ckpt.eval_inject_chunk(
            x_prompt_1, max_one_hot=pcfg.max_discrete_table,
            encode_token=encode_token, inj_dev=dev, inj_dt=dt,
            prepared_rem=prep_rem,
        )
        if has_pre_bridges_p
        else None
    )
    pres = dec_mod.decompile_prompt(
        ckpt.remainder, x_prompt_1, target_pos=target_pos, target_tokens=target_tokens,
        x_bg=x_corpus[: min(4, int(x_corpus.shape[0]))], decode_token=decode_token, encode_token=encode_token,
        tokenizer=(tokenizer if tokenizer is not None else ckpt.tokenizer),
        max_zooids=max_zooids, prepared=prep_rem, inject_resid=(inj_p or None),
        rs_lenses=p_cache.cached_rs_lenses, verify_causal=False, trace_bgdn_route=False,
        device=dev, dtype=dt,
    )
    zooids_traced = int(pres.stats.get("zooids_traced", 0))
    provenance_items = list(pres.provenance)
    del pres

    fid_key = (ref_key, ckpt._version, ckpt._circuits_version)
    fid0_p: dict[str, Any] | None = (
        p_cache.cur_fid
        if (p_cache.cur_fid is not None and p_cache.shared_io.get("_cur_fid_key") == fid_key)
        else None
    )

    n_loc_c = int(x_val_local.shape[0])

    def _compute_local_kl(hyb_run_obj: interp.Run, cur_kl_v: float, cur_tail_v: float) -> tuple[float, float]:
        if not use_guard:
            return cur_kl_v, cur_tail_v
        hyb_loc = hyb_run_obj.logits[vs:] if vs < int(hyb_run_obj.logits.shape[0]) else hyb_run_obj.logits
        if use_hidden_kl:
            assert orig_ent_val is not None and orig_expw_val is not None
            return _kl_tail_hidden(
                orig_ent_val[:n_loc_c], orig_expw_val[:n_loc_c], hyb_loc, prep_rem.reads, None,
            )
        assert orig_logits_val is not None
        if ckpt.orig.out == 1:
            r2_l = _scalar_r2(orig_logits_val[:n_loc_c], hyb_loc, None)
            kl_l = max(0.0, 1.0 - r2_l)
            return kl_l, kl_l
        return _kl_tail(
            orig_logits_val[:n_loc_c], hyb_loc, None,
            base_lse=(None if orig_lse_val is None else orig_lse_val[:n_loc_c]),
        )

    def _make_ev_from_cache() -> shrdlu.EvalResult:
        env_d = ckpt._get_cached_env(x_corpus, encode_token=encode_token)
        return shrdlu.EvalResult(
            value=next(iter(env_d.values())) if env_d else shrdlu.StreamVal(torch.zeros((int(x_corpus.shape[0]), T_c)), "real"),
            preds=torch.zeros((int(x_corpus.shape[0]), T_c), dtype=torch.int64),
            env=env_d,
            has_holes=False,
        )

    # Pre-filter candidate site unit-sets and skip already-failed clusters across prompts!
    cand_sites: list[tuple[dict[str, Any], int, str, list[str], frozenset[str]]] = []
    seen_prompt_sets: set[frozenset[str]] = set()
    if provenance_items and ckpt.remainder_units > 0:
        peeled_now = ckpt.peeled_units
        for pv in provenance_items:
            ov_mlp_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
            ov_mlp_u = [u for u in ov_mlp_u if u not in peeled_now]
            if not ov_mlp_u:
                continue
            by_site: dict[tuple[int, str], list[str]] = {}
            for u in ov_mlp_u:
                st = _unit_site(u)
                if st is not None:
                    by_site.setdefault(st, []).append(u)
            for (sl, ssub), s_units in by_site.items():
                ukey = frozenset(s_units)
                if ukey in p_cache.failed_unit_sets or ukey in seen_prompt_sets:
                    continue
                seen_prompt_sets.add(ukey)
                cand_sites.append((pv, sl, ssub, s_units, ukey))

    promoted: list[str] = []
    hyb_c: interp.Run | None = None
    if cand_sites and ckpt.remainder_units > 0:
        cand_layers_all = {sl for (_, sl, _, _, _) in cand_sites}
        cand_cache_layers: set[int] | None = (
            cand_layers_all if len(cand_layers_all) < ckpt.remainder.n_layers else None
        )
        hyb_key = (id(x_corpus), tuple(x_corpus.shape), ckpt._version, ckpt._circuits_version)
        cached_cl_p = (
            getattr(p_cache.cached_hyb_run, "_cache_layers", None)
            if p_cache.cached_hyb_run is not None
            else None
        )
        if (
            p_cache.cached_hyb_run is not None
            and bool(p_cache.cached_hyb_run.layers)
            and p_cache.shared_io.get("_hyb_run_key") == hyb_key
            and (cached_cl_p is None or cand_layers_all.issubset(cached_cl_p))
        ):
            hyb_c = p_cache.cached_hyb_run
        else:
            hyb_c = ckpt.run_hybrid(
                x_corpus, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                cache_layers=cand_cache_layers,
            )
            if _cache is not None:
                p_cache.cached_hyb_run = hyb_c
                p_cache.shared_io["_hyb_run_key"] = hyb_key

        if fid0_p is None:
            hyb_val_out = (
                (hyb_c.logits[vs:] if vs < int(hyb_c.logits.shape[0]) else hyb_c.logits)
                if not use_guard
                else None
            )
            fid0_p = ckpt.eval_cumulative_fidelity(
                x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
                orig_ent=orig_ent_val, orig_expw=orig_expw_val,
                hyb_logits=(hyb_val_out if (hyb_val_out is not None and not use_hidden_kl) else None),
                hyb_hidden=(hyb_val_out if (hyb_val_out is not None and use_hidden_kl) else None),
                device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
                encode_token=encode_token, chunk_size=pcfg.chunk_size,
                compute_program_dof=False,
            )
            if _cache is not None:
                p_cache.cur_fid = dict(fid0_p)
                p_cache.shared_io["_cur_fid_key"] = fid_key

        cur_kl = float(fid0_p["cum_kl"])
        cur_tail_kl = float(fid0_p.get("cum_tail_kl", 0.0))
        cur_kl_local, cur_tail_local = _compute_local_kl(hyb_c, cur_kl, cur_tail_kl)
        ev_c = _make_ev_from_cache()
        hyb_c_dirty = False

        for idx_cs, (pv, sl, ssub, raw_s_units, _) in enumerate(cand_sites):
            if len(promoted) >= pcfg.max_commits_per_step or ckpt.remainder_units == 0:
                break
            s_units = [u for u in raw_s_units if u not in ckpt.peeled_units]
            if not s_units:
                continue
            ukey = frozenset(s_units)
            if ukey in p_cache.failed_unit_sets:
                continue
            if hyb_c_dirty or hyb_c is None:
                rem_layers = {
                    sl_r
                    for (_, sl_r, _, raw_u_r, _) in cand_sites[idx_cs:]
                    if any(u not in ckpt.peeled_units for u in raw_u_r)
                }
                rem_cl: set[int] | None = (
                    rem_layers if len(rem_layers) < ckpt.remainder.n_layers else None
                )
                hyb_c = ckpt.run_hybrid(
                    x_corpus, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                    prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                    cache_layers=rem_cl,
                )
                cur_kl_local, cur_tail_local = _compute_local_kl(hyb_c, cur_kl, cur_tail_kl)
                ev_c = _make_ev_from_cache()
                hyb_c_dirty = False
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
                orig_logits_val=(None if orig_logits_val is None else orig_logits_val[:n_loc_c]),
                orig_lse_val=(None if orig_lse_val is None else orig_lse_val[:n_loc_c]),
                orig_ent_val=(None if orig_ent_val is None else orig_ent_val[:n_loc_c]),
                orig_expw_val=(None if orig_expw_val is None else orig_expw_val[:n_loc_c]),
                cur_cum_kl=cur_kl_local, cur_cum_tail_kl=cur_tail_local,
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
                    p_cache.failed_unit_sets.clear()
                    hyb_c_dirty = True
                    hyb_c = None
                    if not use_guard:
                        cur_kl_local, cur_tail_local = cur_kl, cur_tail_kl
                else:
                    p_cache.failed_unit_sets.add(ukey)
            else:
                p_cache.failed_unit_sets.add(ukey)
        del ev_c
    elif fid0_p is None:
        fid0_p = ckpt.eval_cumulative_fidelity(
            x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
            orig_ent=orig_ent_val, orig_expw=orig_expw_val,
            device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
            compute_program_dof=False,
        )
        if _cache is not None:
            p_cache.cur_fid = dict(fid0_p)
            p_cache.shared_io["_cur_fid_key"] = fid_key

    if promoted:
        hyb_c = None
        p_cache.cached_hyb_run = None
        p_cache.shared_io.pop("_hyb_run_key", None)
        p_cache.cached_relp = None
        p_cache.cur_fid = None
        p_cache.ev_val_env = None
        p_cache.hyb_guard_run = None
        p_cache.hyb_guard_logits = None

    touched_p: set[int] = set()
    dead_info = prune_dead_remainder(
        ckpt.remainder,
        touched_out=touched_p,
        keep_router_sites=_site_rr_router_sites(ckpt),
    )
    if touched_p:
        ckpt.invalidate_remainder_units(invalidate_cache=False)
        np_p = prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
        for tl in touched_p:
            prep_rem.layers[tl] = np_p.layers[tl]

    ckpt.round_idx += 1
    if promoted:
        hyb_end_out = (
            (hyb_c.logits[vs:] if vs < int(hyb_c.logits.shape[0]) else hyb_c.logits)
            if (hyb_c is not None and not use_guard)
            else None
        )
        rec = ckpt.eval_cumulative_fidelity(
            x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
            orig_ent=orig_ent_val, orig_expw=orig_expw_val,
            hyb_logits=(hyb_end_out if (hyb_end_out is not None and not use_hidden_kl) else None),
            hyb_hidden=(hyb_end_out if (hyb_end_out is not None and use_hidden_kl) else None),
            device=dev, dtype=dt, prepared_rem=prep_rem, prepared_orig=prep_orig,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
            compute_program_dof=(_cache is None),
        )
        if _cache is not None:
            p_cache.cur_fid = dict(rec)
            p_cache.shared_io["_cur_fid_key"] = (ref_key, ckpt._version, ckpt._circuits_version)
            if p_cache.cached_hyb_run is not None:
                p_cache.shared_io["_hyb_run_key"] = (
                    id(x_corpus), tuple(x_corpus.shape), ckpt._version, ckpt._circuits_version,
                )
    else:
        assert fid0_p is not None
        rec = dict(fid0_p)
        rec["round"] = ckpt.round_idx
        rec["n_circuits"] = len(ckpt.circuits)
        rec["simplified_removed_units"] = ckpt.simplified_removed_units
        rec["live_after_simplify_units"] = ckpt.live_after_simplify_units
        rec["peeled_units"] = len(ckpt.peeled_units)
        rec["peeled_routers"] = len(ckpt.peeled_routers)
        rec["router_circuits"] = ckpt.router_circuits
        rec["remainder_units"] = ckpt.remainder_units
        rec["peeled_fraction"] = ckpt.peeled_fraction
        rec["peeled_of_orig"] = ckpt.peeled_of_orig
        rec["explained_fraction"] = ckpt.explained_fraction
        rec["total_explained_fraction"] = ckpt.total_explained_fraction
        rec["hole_fraction"] = ckpt.hole_fraction
        if _cache is not None:
            p_cache.cur_fid = dict(rec)
            p_cache.shared_io["_cur_fid_key"] = (ref_key, ckpt._version, ckpt._circuits_version)
            if touched_p and p_cache.cached_hyb_run is not None:
                p_cache.shared_io["_hyb_run_key"] = (
                    id(x_corpus), tuple(x_corpus.shape), ckpt._version, ckpt._circuits_version,
                )
    rec["promoted_from_prompt"] = promoted
    rec["prompt_zooids"] = zooids_traced
    rec["pruned_dead"] = dead_info
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec


@torch.no_grad()
def _select_active_prompts_by_residual(
    ckpt: DecompileCheckpoint,
    batch: torch.Tensor,
    *,
    max_k: int,
    dev: torch.device,
    dt: torch.dtype,
    prep_rem: interp.PreparedListing | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    max_one_hot: int = 64,
    chunk_size: int = 32,
) -> list[torch.Tensor]:
    """Select up to `max_k` prompts from `batch` where `ckpt.remainder` (running in the bridged
    hybrid model) carries the largest unexplained layer-write residual norm (zero `[B, T, V]`
    logit allocation for large vocab)."""
    if max_k <= 0 or batch.ndim != 2 or int(batch.shape[0]) == 0:
        return []
    n_docs = int(batch.shape[0])
    T_b = int(batch.shape[1])
    prep = prep_rem if prep_rem is not None else interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    use_hidden = ckpt.orig.out >= 4096
    has_pre_bridges = any(
        ((not _is_post_draft(c)) or _has_site_r_refine_bridges(c)) and c.bridges
        for c in ckpt.circuits
    )
    prog_b = ckpt.build_program(simplify=False, seq_len=T_b) if has_pre_bridges else None
    doc_scores = np.zeros(n_docs, dtype=np.float64)
    cs = max(1, min(int(chunk_size), max(1, 8192 // max(1, T_b))))
    for s in range(0, n_docs, cs):
        e = min(n_docs, s + cs)
        inj_c = (
            _expand_inject_for_br(
                ckpt.eval_inject_chunk(
                    batch[s:e], max_one_hot=max_one_hot, encode_token=encode_token,
                    inj_dev=dev, inj_dt=dt, prog=prog_b, prepared_rem=prep,
                ),
                ckpt.remainder, e - s, T_b,
            )
            if has_pre_bridges
            else None
        )
        run_c = interp.interpret(
            ckpt.remainder,
            batch[s:e].to(dev),
            device=dev,
            dtype=dt,
            prepared=prep,
            logits_only=False,
            return_hidden=use_hidden,
            defer_units=False,
            writes_only=True,
            inject_resid=(inj_c or None),
        )
        chunk_sc = torch.zeros(e - s, dtype=torch.float32, device=dev)
        for ly_d in run_c.layers:
            aw = ly_d.get("attn write")
            if isinstance(aw, torch.Tensor):
                chunk_sc = chunk_sc + aw.float().square().mean(dim=(-2, -1))
            mw = ly_d.get("mlp write")
            if isinstance(mw, torch.Tensor):
                chunk_sc = chunk_sc + mw.float().square().mean(dim=(-2, -1))
        doc_scores[s:e] = chunk_sc.detach().cpu().numpy().astype(np.float64)
        del run_c, chunk_sc, inj_c
    order = np.argsort(-doc_scores)
    selected: list[torch.Tensor] = []
    for idx in order[:max_k]:
        if float(doc_scores[int(idx)]) > 1e-10:
            selected.append(batch[int(idx)].detach().cpu())
    return selected


def peel_active_discover(
    ckpt: DecompileCheckpoint,
    x_general: torch.Tensor,
    *,
    prompts: dict[str, list[torch.Tensor]] | list[torch.Tensor] | None = None,
    probe_batches: dict[str, torch.Tensor] | None = None,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    probe_layers_per_band: int | None = None,
    max_rounds: int = 2,
    max_prompts_per_domain: int = 4,
    simplify_between_rounds: bool = True,
    x_stream: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Automated multi-pass Peel <-> Simplify driver with active prompt-zooid discovery.

    Each outer round executes:
      - Phase A: Bottom-up general-corpus peeling (`peel_loop`, 1 outer sweep)
      - Phase B: Targeted domain-probe peeling (`peel_with_probes`, if `probe_batches` given)
      - Phase C: Active prompt-zooid discovery (`peel_from_prompt` on explicit `prompts` or
        highest-unexplained-residual-norm prompts auto-selected from `probe_batches` + `x_general[:vs]`)
      - Phase D: Inter-round tight fidelity-guarded remainder simplification & early stopping.
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(
        device or pcfg.device,
        dtype or pcfg.dtype,
        fallback_device=x_general.device,
        work_size=x_general.numel() * ckpt.orig.d,
    )
    vs = max(1, int(x_general.shape[0]) // 2)
    x_val_general = x_general[vs:] if vs < int(x_general.shape[0]) else x_general
    use_hidden_kl = ckpt.orig.out >= 4096

    # Lazily populated cache for Phase C, Phase D, & final eval (never holds duplicate GPU weights during Phases A/B!)
    disc_cache = _PeelCache()
    cached_rem_reads: np.ndarray | None = None

    def _release_disc_gpu_weights() -> None:
        disc_cache.prep_rem = None
        disc_cache.prep_orig = None
        disc_cache.cached_hyb_run = None
        disc_cache.hyb_guard_run = None
        disc_cache.hyb_guard_logits = None
        disc_cache.cur_fid = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_disc_orig_refs() -> None:
        nonlocal cached_rem_reads
        prep_orig_cur = _ensure_prep_orig(disc_cache, ckpt, dev, dt)
        ref_key_g = (
            id(x_general),
            None,
            tuple(x_val_general.shape),
            int(ckpt.remainder.reads.ctypes.data),
            float(ckpt.remainder.reads.sum()),
        )
        if use_hidden_kl:
            reads_stale = (cached_rem_reads is None) or (not np.array_equal(ckpt.remainder.reads, cached_rem_reads))
            if disc_cache.orig_ent_val is None or disc_cache.orig_expw_val is None or reads_stale:
                if disc_cache.prep_rem is None or reads_stale:
                    disc_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
                orig_hid_g = _interpret_logits_chunked(
                    ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_orig_cur, return_hidden=True,
                )
                disc_cache.orig_ent_val, disc_cache.orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                    orig_hid_g, prep_orig_cur.reads, cand_reads=disc_cache.prep_rem.reads,
                )
                del orig_hid_g
                cached_rem_reads = ckpt.remainder.reads.copy()
        else:
            if disc_cache.orig_logits_val is None:
                disc_cache.orig_logits_val = _interpret_logits_chunked(
                    ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_orig_cur,
                )
            if disc_cache.orig_lse_val is None and disc_cache.orig_logits_val.shape[-1] > 1:
                disc_cache.orig_lse_val = _precompute_lse(disc_cache.orig_logits_val)
        disc_cache.shared_io["_orig_ref_key"] = ref_key_g
        try:
            disc_cache.shared_io["_orig_ref_corpus_wref"] = weakref.ref(x_general)
        except TypeError:
            disc_cache.shared_io["_orig_ref_corpus_wref"] = None
        disc_cache.shared_io["_orig_ref_guard_wref"] = None

    if pcfg.kl_frac is not None and ckpt.orig.out > 1:
        _ensure_disc_orig_refs()
        pcfg, _ = _resolve_kl_budget_from_entropy(
            pcfg, ckpt.orig,
            orig_ent_val=disc_cache.orig_ent_val,
            orig_logits_val=disc_cache.orig_logits_val,
            orig_lse_val=disc_cache.orig_lse_val,
        )

    # Mandatory initial simplification on `ckpt.remainder` if not yet run
    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        old_rem_reads_d = ckpt.remainder.reads.copy()
        simplify_initial_info = ckpt.simplify_initial(x_general[:vs], cfg=pcfg, device=dev, dtype=dt)
        if not np.array_equal(ckpt.remainder.reads, old_rem_reads_d):
            disc_cache.orig_expw_val = None
            cached_rem_reads = None
        disc_cache.prep_rem = None

    def _run_guarded_simplify_round(cur_kl_hint: float, cur_tail_hint: float | None) -> dict[str, Any]:
        nonlocal cached_rem_reads
        rem_kl_headroom = max(0.0, float(pcfg.max_cum_kl) - cur_kl_hint)
        if ckpt.orig.out > 1 and rem_kl_headroom < 0.002:
            return {"accepted": False, "skipped": True, "reason": "low_kl_headroom", "removed_ov_mlp": 0}
        before_u = ckpt.remainder_units
        x_cal = x_general[: min(vs, max(1, int(pcfg.chunk_size)))]
        inj_cal = ckpt.eval_inject_chunk(
            x_cal, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=dev, inj_dt=dt, prepared_rem=disc_cache.prep_rem,
        )
        simp_params = inspect.signature(simp_mod.simplify).parameters
        eff_step_simp = _effective_max_step_kl_inc(pcfg)
        simp_kw: dict[str, Any] = {
            "max_kl": min(0.015, max(0.002, min(eff_step_simp * 0.5, 0.25 * rem_kl_headroom))),
            "max_tail_kl": min(0.25, max(0.05, eff_step_simp * 4.0)),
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
        if "coarse_frac_r0" in simp_params:
            simp_kw["coarse_frac_r0"] = 0.0
        s_res = simp_mod.simplify(ckpt.remainder, x_cal, **simp_kw)
        old_rem = ckpt.remainder
        reads_changed = not np.array_equal(s_res.listing.reads, old_rem.reads)
        _ensure_disc_orig_refs()
        prep_orig_s = _ensure_prep_orig(disc_cache, ckpt, dev, dt)
        cand_prep_rem = interp.prepare_listing(s_res.listing, dev, dt, logits_only=False)
        cand_ent_val = disc_cache.orig_ent_val
        cand_expw_val = disc_cache.orig_expw_val
        if use_hidden_kl and reads_changed:
            orig_hid_g = _interpret_logits_chunked(
                ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                prepared=prep_orig_s, return_hidden=True,
            )
            cand_ent_val, cand_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                orig_hid_g, prep_orig_s.reads, cand_reads=cand_prep_rem.reads,
            )
            del orig_hid_g
        ckpt.remainder = s_res.listing
        try:
            fid_s = ckpt.eval_cumulative_fidelity(
                x_val_general,
                orig_logits=disc_cache.orig_logits_val,
                orig_lse=disc_cache.orig_lse_val,
                orig_ent=cand_ent_val,
                orig_expw=cand_expw_val,
                device=dev,
                dtype=dt,
                prepared_rem=cand_prep_rem,
                prepared_orig=prep_orig_s,
                encode_token=encode_token,
                chunk_size=pcfg.chunk_size,
                compute_program_dof=False,
            )
        except Exception:
            ckpt.remainder = old_rem
            raise
        if ckpt.orig.out == 1:
            fid_ok = float(fid_s.get("cum_r2", 1.0 - fid_s["cum_kl"])) >= pcfg.min_cum_r2
        else:
            eff_tail_cap = _effective_tail_cap(_effective_max_cum_tail_kl(pcfg), cur_tail_hint)
            fid_ok = (fid_s["cum_kl"] <= pcfg.max_cum_kl) and (fid_s["cum_tail_kl"] <= eff_tail_cap)
        if fid_ok:
            removed_u = max(0, before_u - ckpt.remainder_units)
            ckpt.simplified_removed_units += removed_u
            disc_cache.prep_rem = cand_prep_rem
            if use_hidden_kl and reads_changed:
                disc_cache.orig_ent_val = cand_ent_val
                disc_cache.orig_expw_val = cand_expw_val
            cached_rem_reads = ckpt.remainder.reads.copy()
            disc_cache.shared_io["_orig_ref_key"] = (
                id(x_general),
                None,
                tuple(x_val_general.shape),
                int(ckpt.remainder.reads.ctypes.data),
                float(ckpt.remainder.reads.sum()),
            )
            disc_cache.cached_rs_lenses = None
            disc_cache.rs_peeled_at_fit = -1
            disc_cache.cached_hyb_run = None
            disc_cache.cur_fid = None
            disc_cache.failed_unit_sets.clear()
            out_acc: dict[str, Any] = {
                "accepted": True,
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

    round_logs: list[dict[str, Any]] = []
    cur_kl = 0.0
    cur_tail_kl: float | None = None
    cur_r2: float | None = 1.0 if ckpt.orig.out == 1 else None
    shared_stream_stats: Any | None = None
    shared_rs_lenses: lens.RSLenses | None = None
    shared_rs_peeled_at_fit: int = -1

    def _within_budget() -> bool:
        if ckpt.orig.out == 1:
            eff_r2 = cur_r2 if cur_r2 is not None else (1.0 - cur_kl)
            return eff_r2 > pcfg.min_cum_r2
        return cur_kl < 0.95 * pcfg.max_cum_kl

    for r_idx in range(max(1, int(max_rounds))):
        circuits_before = len(ckpt.circuits)
        peeled_before = len(ckpt.peeled_units)
        simp_before = ckpt.simplified_removed_units
        dead_removed_r = 0

        # Release duplicate GPU PreparedListings before Phase A & Phase B!
        _release_disc_gpu_weights()

        # Phase A: Bottom-up corpus peeling (1 outer sweep; Phase D owns inter-round simplification!)
        # Reserve 15% of KL headroom for Phases B+C when `probe_batches` is provided, while strictly
        # enforcing `pcfg.max_cum_kl` end-to-end!
        phase_a_cfg = copy.copy(pcfg)
        if probe_batches and ckpt.orig.out > 1 and r_idx == 0:
            phase_a_cfg.max_cum_kl = float(pcfg.max_cum_kl) * 0.85
        phase_a_orig_in: dict[str, Any] = {
            "orig_logits_val": disc_cache.orig_logits_val,
            "orig_lse_val": disc_cache.orig_lse_val,
            "orig_ent_val": disc_cache.orig_ent_val,
            "orig_expw_val": disc_cache.orig_expw_val,
        }
        phase_a_state: dict[str, Any] = {}
        t_pa = time.perf_counter()
        corpus_res = peel_loop(
            ckpt,
            x_general,
            cfg=phase_a_cfg,
            decompile_cfg=decompile_cfg,
            layers_per_band=layers_per_band,
            max_outer_rounds=1,
            run_simplify_remainder=False,
            x_stream=x_stream,
            stream_stats=shared_stream_stats,
            rs_lenses=shared_rs_lenses,
            rs_peeled_at_fit=shared_rs_peeled_at_fit,
            decode_token=decode_token,
            encode_token=encode_token,
            tokenizer=tokenizer,
            device=dev,
            dtype=dt,
            verbose=verbose,
            _state_out=phase_a_state,
            _orig_refs_in=phase_a_orig_in,
        )
        if phase_a_state.get("stream_stats") is not None:
            shared_stream_stats = phase_a_state["stream_stats"]
        if phase_a_state.get("rs_lenses") is not None:
            shared_rs_lenses = phase_a_state["rs_lenses"]
            shared_rs_peeled_at_fit = int(phase_a_state.get("rs_peeled_at_fit", len(ckpt.peeled_units)))
        # Thread Phase A's computed orig refs across Phases B, C, D, and final eval (0 redundant orig forwards!)
        if phase_a_state.get("orig_ent_val") is not None and phase_a_state.get("orig_expw_val") is not None:
            disc_cache.orig_ent_val = phase_a_state["orig_ent_val"]
            disc_cache.orig_expw_val = phase_a_state["orig_expw_val"]
            cached_rem_reads = ckpt.remainder.reads.copy()
        if phase_a_state.get("orig_logits_val") is not None:
            disc_cache.orig_logits_val = phase_a_state["orig_logits_val"]
            disc_cache.orig_lse_val = phase_a_state.get("orig_lse_val")
        corpus_commits = sum(int(sw.get("committed_count", 0)) for sw in corpus_res.get("sweeps", ()))
        dead_a = corpus_res.get("pruned_dead_total", {})
        dead_removed_r += int(dead_a.get("dead_ov_channels", 0)) + int(dead_a.get("dead_mlp_units", 0))
        cur_kl = float(corpus_res["final"]["cum_kl"])
        cur_tail_kl = float(corpus_res["final"].get("cum_tail_kl", 0.0))
        if "cum_r2" in corpus_res["final"]:
            cur_r2 = float(corpus_res["final"]["cum_r2"])
        if verbose:
            print(
                f"[Phase A r{r_idx + 1}] +{corpus_commits} circuits (peeled={len(ckpt.peeled_units)}) "
                f"| cum_kl={cur_kl:.4f} | tail={cur_tail_kl:.3f} | {time.perf_counter() - t_pa:.1f}s",
                flush=True,
            )

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Phase B: Domain probe peeling (if `probe_batches` given)
        probes_res: dict[str, Any] | None = None
        probe_commits = 0
        if (
            probe_batches
            and ckpt.remainder_units > 0
            and _within_budget()
        ):
            t_pb = time.perf_counter()
            phase_b_state: dict[str, Any] = {}
            phase_b_orig_in: dict[str, Any] = {
                "orig_logits_val": disc_cache.orig_logits_val,
                "orig_lse_val": disc_cache.orig_lse_val,
                "orig_ent_val": disc_cache.orig_ent_val,
                "orig_expw_val": disc_cache.orig_expw_val,
            }
            probes_res = peel_with_probes(
                ckpt,
                x_general,
                probe_batches,
                cfg=pcfg,
                decompile_cfg=decompile_cfg,
                layers_per_band=(int(probe_layers_per_band) if probe_layers_per_band is not None else max(int(layers_per_band), 4)),
                x_stream=None,
                stream_stats=shared_stream_stats,
                rs_lenses=shared_rs_lenses,
                rs_peeled_at_fit=shared_rs_peeled_at_fit,
                decode_token=decode_token,
                encode_token=encode_token,
                tokenizer=tokenizer,
                device=dev,
                dtype=dt,
                verbose=verbose,
                _state_out=phase_b_state,
                _orig_refs_in=phase_b_orig_in,
            )
            if phase_b_state.get("rs_lenses") is not None:
                shared_rs_lenses = phase_b_state["rs_lenses"]
                shared_rs_peeled_at_fit = int(phase_b_state.get("rs_peeled_at_fit", len(ckpt.peeled_units)))
            probe_commits = sum(
                len(v.get("committed", ()))
                for v in probes_res.get("domains", {}).values()
            )
            dead_b = probes_res.get("pruned_dead_total", {})
            dead_removed_r += int(dead_b.get("dead_ov_channels", 0)) + int(dead_b.get("dead_mlp_units", 0))
            cur_kl = float(probes_res["final_general"]["cum_kl"])
            cur_tail_kl = float(probes_res["final_general"].get("cum_tail_kl", 0.0))
            if "cum_r2" in probes_res["final_general"]:
                cur_r2 = float(probes_res["final_general"]["cum_r2"])
            if verbose:
                print(
                    f"[Phase B r{r_idx + 1}] +{probe_commits} circuits (peeled={len(ckpt.peeled_units)}) "
                    f"| cum_kl={cur_kl:.4f} | tail={cur_tail_kl:.3f} | {time.perf_counter() - t_pb:.1f}s",
                    flush=True,
                )
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Phase C: Active prompt-zooid discovery (recreate `prep_rem` lazily here, threading `shared_rs_lenses`!)
        prompt_logs: list[dict[str, Any]] = []
        prompt_commits = 0
        if (
            ckpt.remainder_units > 0
            and ckpt.orig.vocab is not None
            and _within_budget()
        ):
            disc_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
            disc_cache.cached_rs_lenses = shared_rs_lenses
            disc_cache.rs_peeled_at_fit = shared_rs_peeled_at_fit
            if shared_rs_lenses is not None:
                disc_cache.shared_io["_rs_corpus_id"] = id(x_general)
            disc_cache.cached_hyb_run = None
            disc_cache.cur_fid = None
            disc_cache.failed_unit_sets.clear()
            _ensure_disc_orig_refs()
            selected_prompts: list[tuple[str, torch.Tensor]] = []
            max_p = max(1, int(max_prompts_per_domain))
            if prompts is not None:
                if isinstance(prompts, dict):
                    for dom_nm, p_list in prompts.items():
                        for p_t in list(p_list)[:max_p]:
                            selected_prompts.append((str(dom_nm), p_t))
                else:
                    for p_t in list(prompts)[:max_p]:
                        selected_prompts.append(("prompt", p_t))
            else:
                if probe_batches:
                    for dom_nm, x_pb in probe_batches.items():
                        if x_pb.ndim == 2 and int(x_pb.shape[0]) > 0:
                            vs_pb = max(1, int(x_pb.shape[0]) // 2)
                            cand_ps = _select_active_prompts_by_residual(
                                ckpt, x_pb[:vs_pb], max_k=max_p,
                                dev=dev, dt=dt, prep_rem=disc_cache.prep_rem,
                                encode_token=encode_token, max_one_hot=pcfg.max_discrete_table,
                                chunk_size=pcfg.chunk_size,
                            )
                            for p_t in cand_ps:
                                selected_prompts.append((str(dom_nm), p_t))
                gen_ps = _select_active_prompts_by_residual(
                    ckpt, x_general[:vs], max_k=max_p,
                    dev=dev, dt=dt, prep_rem=disc_cache.prep_rem,
                    encode_token=encode_token, max_one_hot=pcfg.max_discrete_table,
                    chunk_size=pcfg.chunk_size,
                )
                for p_t in gen_ps:
                    selected_prompts.append(("general", p_t))

            for p_idx, (dom_tag, x_p) in enumerate(selected_prompts):
                if ckpt.remainder_units == 0 or not _within_budget():
                    break
                p_rec = peel_from_prompt(
                    ckpt,
                    x_p,
                    x_general,
                    cfg=pcfg,
                    max_zooids=1,
                    decode_token=decode_token,
                    encode_token=encode_token,
                    tokenizer=tokenizer,
                    device=dev,
                    dtype=dt,
                    _cache=disc_cache,
                )
                dead_p = p_rec.get("pruned_dead", {})
                dead_removed_r += int(dead_p.get("dead_ov_channels", 0)) + int(dead_p.get("dead_mlp_units", 0))
                n_prom = len(p_rec.get("promoted_from_prompt", ()))
                prompt_commits += n_prom
                cur_kl = float(p_rec.get("cum_kl", cur_kl))
                cur_tail_kl = float(p_rec.get("cum_tail_kl", cur_tail_kl or 0.0))
                if "cum_r2" in p_rec:
                    cur_r2 = float(p_rec["cum_r2"])
                prompt_logs.append({
                    "domain": dom_tag,
                    "prompt_index": p_idx,
                    "promoted": list(p_rec.get("promoted_from_prompt", ())),
                    "prompt_zooids": int(p_rec.get("prompt_zooids", 0)),
                    "cum_kl": cur_kl,
                    "cum_tail_kl": cur_tail_kl,
                    "pruned_dead": dead_p,
                })
            if disc_cache.cached_rs_lenses is not None:
                shared_rs_lenses = disc_cache.cached_rs_lenses
                shared_rs_peeled_at_fit = disc_cache.rs_peeled_at_fit

        # Phase D: Inter-round tight simplify & early stop
        simplify_round_info: dict[str, Any] | None = None
        if (
            simplify_between_rounds
            and (corpus_commits + probe_commits + prompt_commits) > 0
            and ckpt.remainder_units > 0
            and _within_budget()
        ):
            simplify_round_info = _run_guarded_simplify_round(cur_kl, cur_tail_kl)
            if simplify_round_info.get("accepted"):
                shared_rs_lenses = None
                shared_rs_peeled_at_fit = -1
                if simplify_round_info.get("removed_ov_mlp", 0) >= max(
                    16, int(0.05 * max(1, ckpt.live_after_simplify_units))
                ):
                    shared_stream_stats = None
                cur_kl = float(simplify_round_info.get("cum_kl", cur_kl))
                cur_tail_kl = float(simplify_round_info.get("cum_tail_kl", cur_tail_kl or 0.0))
                if "cum_r2" in simplify_round_info:
                    cur_r2 = float(simplify_round_info["cum_r2"])

        compact_info: dict[str, Any] | None = None
        if (probe_commits + prompt_commits) > 0:
            compact_info = compact_checkpoint(ckpt)

        round_new_circuits = len(ckpt.circuits) - circuits_before
        round_new_peeled = len(ckpt.peeled_units) - peeled_before
        round_removed_units = (ckpt.simplified_removed_units - simp_before) + dead_removed_r
        round_logs.append({
            "round": r_idx + 1,
            "corpus": corpus_res,
            "probes": probes_res,
            "prompt_discovery": prompt_logs,
            "simplify_round": simplify_round_info,
            "compact": compact_info,
            "committed_circuits": round_new_circuits,
            "peeled_new_units": round_new_peeled,
            "removed_units": round_removed_units,
            "cum_kl": cur_kl,
            "cum_tail_kl": cur_tail_kl,
            **({"cum_r2": cur_r2} if cur_r2 is not None else {}),
        })

        if (
            (round_new_circuits == 0 and round_new_peeled == 0 and round_removed_units == 0)
            or ckpt.remainder_units == 0
            or not _within_budget()
        ):
            break

    prep_rem_final = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    disc_cache.prep_rem = prep_rem_final
    _ensure_disc_orig_refs()
    prep_orig_final = _ensure_prep_orig(disc_cache, ckpt, dev, dt)
    final_fid = ckpt.eval_cumulative_fidelity(
        x_val_general,
        orig_logits=disc_cache.orig_logits_val,
        orig_lse=disc_cache.orig_lse_val,
        orig_ent=disc_cache.orig_ent_val,
        orig_expw=disc_cache.orig_expw_val,
        device=dev,
        dtype=dt,
        prepared_rem=prep_rem_final,
        prepared_orig=prep_orig_final,
        encode_token=encode_token,
        chunk_size=pcfg.chunk_size,
    )
    return {
        "final": final_fid,
        "simplify_initial": simplify_initial_info,
        "rounds": round_logs,
        "peeled_units": len(ckpt.peeled_units),
        "simplified_removed_units": ckpt.simplified_removed_units,
        "explained_fraction": ckpt.explained_fraction,
        "total_explained_fraction": ckpt.total_explained_fraction,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
