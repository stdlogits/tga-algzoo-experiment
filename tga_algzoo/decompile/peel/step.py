"""Single-round incremental peeling driver (`peel_step`)."""

from __future__ import annotations

import copy
import inspect
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rslens import kl as rslens_kl

import tga_algzoo.decompile as dec_mod
from tga_algzoo import shrdlu
from tga_algzoo.analysis import lens, unit_graph
from tga_algzoo.decompile import ledger as ledger_mod, lifters as lifters_mod
from tga_algzoo.etaoin import asm, interp
from tga_algzoo.runtime import resolve_eval_device_dtype
from tga_algzoo.shrdlu import opt as shrdlu_opt

from .bridges import (
    PeelConfig,
    PeeledCircuit,
    SiteBridge,
    _build_site_metric_factors,
    _call_eval_bindings_env,
    _draft_top1_from_hidden,
    _eval_tok_proj_features,
    _extract_bank_Wv_basis,
    _extract_v4_score_terms,
    _fit_bridge,
    _interpret_logits_chunked,
    _is_large_vec_ema_expr,
    _is_post_draft,
    _is_v4_score_expr,
    _isin_tensor,
    _kl_tail,
    _kl_tail_hidden,
    _match_vec_ema_onehot,
    _precompute_lse,
    _resolve_peel_cfg,
    _slice_tensor_map,
    _stream_to_features,
    _unit_active_mask_from_dev_norm_np,
    _unit_active_mask_from_dev_norm_torch,
)
from .checkpoint import (
    DecompileCheckpoint,
    _build_ckpt_seed_streams_and_inject,
    _recalibrate_site_bridges,
)
from .commit import (
    _CommitBatchState,
    _PeelCache,
    _Tier1Candidate,
    _commit_circuit_if_cum_ok,
    _commit_circuits_batched,
    _ensure_prep_orig,
)
from .prune import (
    _parse_router_unit,
    _refresh_prep_rem_layers,
    _unit_site,
    _units_dof,
    _zero_units_in_listing,
    _zero_units_inplace,
)
from .search import (
    _bank_delta_from_run,
    _bank_delta_from_run_tensor,
    bounded_circuit_search,
    find_hotspots,
)


def peel_step(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    x_eval_guard: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    _cache: _PeelCache | None = None,
) -> dict[str, Any]:
    """Run ONE incremental Ghidra-style peeling round on `ckpt`, committing verified circuits.

    Pass `layer_range=(lo, hi)` to restrict lifting and hotspot discovery to one layer band
    (used by bottom-up `peel_loop`). Pass `x_eval_guard` (e.g. held-out general prose when
    discovering circuits on a targeted probe batch `x`) so every commit must preserve cumulative
    fidelity on BOTH `x[vs:]` AND `x_eval_guard`!
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = lifters_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    use_str_p = bool(ckpt.tokenizer and decode_token is not None)
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    vs = B // 2
    x_val_local = x[vs:]
    use_guard = x_eval_guard is not None and x_eval_guard.shape[1] == T
    cache = _cache if _cache is not None else _PeelCache()
    # Combine local held-out split with optional general-prose guard batch for cumulative checks!
    if use_guard:
        assert x_eval_guard is not None
        xv_key = (id(x), id(x_eval_guard))
        if (
            cache.cached_x_val is not None
            and cache.cached_x_val_key == xv_key
            and int(cache.cached_x_val.shape[0]) == int(x_val_local.shape[0]) + int(x_eval_guard.shape[0])
            and int(cache.cached_x_val.shape[1]) == T
        ):
            x_val = cache.cached_x_val
        else:
            x_val = torch.cat([x_val_local, x_eval_guard.to(x_val_local.device)], dim=0)
            cache.cached_x_val = x_val
            cache.cached_x_val_key = xv_key
        pm_val = None
    else:
        x_val = x_val_local
        pm_val = None if pos_mask is None else pos_mask[vs:]

    if cache.prep_rem is None:
        cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    prep_rem = cache.prep_rem
    prep_orig = _ensure_prep_orig(cache, ckpt, dev, dt)

    use_hidden_kl = ckpt.orig.out >= 4096
    if use_hidden_kl:
        if cache.orig_ent_val is None or cache.orig_expw_val is None:
            if cache.orig_logits_val is not None:
                cache.orig_ent_val, cache.orig_expw_val = rslens_kl.precompute_hidden_kl_ref(
                    cache.orig_logits_val, prep_rem.reads,
                )
            else:
                orig_hid_val = _interpret_logits_chunked(
                    ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_orig, return_hidden=True,
                )
                cache.orig_ent_val, cache.orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                    orig_hid_val, prep_orig.reads, cand_reads=prep_rem.reads,
                )
    else:
        if cache.orig_logits_val is None:
            cache.orig_logits_val = _interpret_logits_chunked(
                ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=prep_orig,
            )
        if cache.orig_lse_val is None and cache.orig_logits_val.shape[-1] > 1:
            cache.orig_lse_val = _precompute_lse(cache.orig_logits_val)
    orig_logits_val = cache.orig_logits_val
    orig_lse_val = cache.orig_lse_val
    orig_ent_val = cache.orig_ent_val
    orig_expw_val = cache.orig_expw_val

    def _compose_x_val_cache() -> None:
        if not ckpt.circuits:
            return
        B_v = int(x_val.shape[0])
        do_chunk_v = pcfg.chunk_size > 0 and B_v > pcfg.chunk_size
        keep_on_dev_v = (dev.type in ("cuda", "mps")) and (B_v * T <= 8192)
        inj_dev_v = dev if keep_on_dev_v else torch.device("cpu")
        inj_dt_v = dt if keep_on_dev_v else torch.float32
        parts_v: list[tuple[torch.Tensor, int, int]] = [(x, vs, B)]
        if use_guard and x_eval_guard is not None:
            parts_v.append((x_eval_guard, 0, int(x_eval_guard.shape[0])))
        ckpt.compose_cached_env_and_inject(
            x_val, parts_v, max_one_hot=pcfg.max_discrete_table,
            inj_dev=inj_dev_v, inj_dt=inj_dt_v,
        )
        if not do_chunk_v and (inj_dev_v != dev or inj_dt_v != dt):
            ckpt.compose_cached_env_and_inject(
                x_val, parts_v, max_one_hot=pcfg.max_discrete_table,
                inj_dev=dev, inj_dt=dt,
            )

    def _ensure_hyb_runs() -> tuple[
        interp.Run,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[tuple[int, int, interp.Run, int, int]],
    ]:
        if cache.cached_hyb_run is None:
            cache.cached_hyb_run = ckpt.run_hybrid(
                x, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
            )
        hyb_r = cache.cached_hyb_run
        n_loc = B - vs
        if use_guard:
            assert x_eval_guard is not None
            if cache.hyb_guard_run is None or cache.hyb_guard_logits is None:
                cache.hyb_guard_run = ckpt.run_hybrid(
                    x_eval_guard, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                    prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                )
                cache.hyb_guard_logits = cache.hyb_guard_run.logits
            n_g = int(x_eval_guard.shape[0])
            hyb_val_out = torch.cat(
                [hyb_r.logits[vs:].to(cache.hyb_guard_logits.device), cache.hyb_guard_logits], dim=0
            )
            val_segs = [(0, n_loc, hyb_r, vs, B), (n_loc, n_loc + n_g, cache.hyb_guard_run, 0, n_g)]
        else:
            hyb_val_out = hyb_r.logits[vs:]
            val_segs = [(0, n_loc, hyb_r, vs, B)]
        _compose_x_val_cache()
        if use_hidden_kl:
            if int(hyb_val_out.shape[-1]) == ckpt.remainder.d:
                hent, hexpw = rslens_kl.precompute_hidden_kl_ref_from_hidden(hyb_val_out, prep_rem.reads)
            else:
                hent, hexpw = rslens_kl.precompute_hidden_kl_ref(hyb_val_out, prep_rem.reads)
            return hyb_r, None, hyb_val_out, None, hent, hexpw, val_segs
        hlse = _precompute_lse(hyb_val_out)
        return hyb_r, hyb_val_out, None, hlse, None, None, val_segs

    def _ensure_ev_val_env() -> dict[str, Any]:
        if cache.ev_val_env is None or cache.ev_val_n_circuits != len(ckpt.circuits):
            _compose_x_val_cache()
            env_v = ckpt._get_cached_env(x_val, encode_token=encode_token)
            cache.ev_val_env = dict(env_v)
            cache.ev_val_n_circuits = len(ckpt.circuits)
        return cache.ev_val_env

    def _get_site_metric(sl: int, ssub: str) -> tuple[np.ndarray, np.ndarray] | None:
        if not pcfg.use_metric_bridges or cache.cached_rs_lenses is None or ckpt.remainder.d <= 32:
            return None
        key_m = (sl, ssub)
        if key_m not in cache.site_metric_cache:
            cache.site_metric_cache[key_m] = _build_site_metric_factors(
                ckpt.remainder, cache.cached_rs_lenses, sl, ssub, W_U=prep_rem.reads,
            )
        return cache.site_metric_cache[key_m]

    hyb_t1: interp.Run | None = None
    hyb_logits_val_cur: torch.Tensor | None = None
    hyb_hidden_val_cur: torch.Tensor | None = None
    hyb_lse_val_cur: torch.Tensor | None = None
    hyb_ent_val_cur: torch.Tensor | None = None
    hyb_expw_val_cur: torch.Tensor | None = None
    cur_val_segs: list[tuple[int, int, interp.Run, int, int]] | None = None

    if cache.cur_fid is None:
        (
            hyb_t1, hyb_logits_val_cur, hyb_hidden_val_cur,
            hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
        ) = _ensure_hyb_runs()
        cache.cur_fid = ckpt.eval_cumulative_fidelity(
            x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
            orig_ent=orig_ent_val, orig_expw=orig_expw_val,
            hyb_logits=hyb_logits_val_cur, hyb_hidden=hyb_hidden_val_cur,
            pos_mask=pm_val, device=dev, dtype=dt,
            prepared_rem=prep_rem, prepared_orig=prep_orig,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
            compute_program_dof=False,
        )
    cur_fid = cache.cur_fid
    cur_kl = float(cur_fid["cum_kl"])
    cur_tail_kl = float(cur_fid.get("cum_tail_kl", 0.0))
    committed: list[str] = []
    last_commit_fid: tuple[float, float, float | None] | None = None
    tier1_rejected_r2 = 0
    tier1_rejected_mean_ablate = 0
    tier1_rejected_budget = 0
    recalibrated_sites = 0

    dcfg_base = copy.copy(decompile_cfg) if decompile_cfg is not None else ledger_mod.DecompileConfig(device=dev, dtype=dt, chunk_size=pcfg.chunk_size)
    dcfg_base.chunk_size = pcfg.chunk_size
    dcfg_base.skip_local_causal = True
    if layer_range is not None or ckpt.round_idx > 0:
        dcfg_base.verify_subcircuit = False
        dcfg_base.eval_symbolic = False

    def _ensure_relp(
        lst_for_relp: asm.Listing,
        *,
        inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any] | None]:
        if cache.cached_relp is None:
            relp_b = min(vs, max(2, int(pcfg.chunk_size)))
            x_relp_d = x[:relp_b].to(dev)
            pm_relp_d = None if pos_mask is None else pos_mask[:relp_b].to(dev)
            inj_relp = _slice_tensor_map(inject_resid, 0, relp_b, B, dev, dt) if inject_resid else None
            ub = {
                "ov": max(dcfg_base.top_k_ov_units, pcfg.top_k_ov_units),
                "mlp": max(dcfg_base.top_k_mlp_units, pcfg.top_k_mlp_units),
                "q": max(dcfg_base.top_k_qk_units, 48),
                "k": max(dcfg_base.top_k_qk_units, 48),
                "alpha": max(dcfg_base.top_k_ctrl_units, 16),
                "beta": max(dcfg_base.top_k_ctrl_units, 16),
            }
            ug_g, r_sc = unit_graph.trace_listing(
                lst_for_relp,
                x_relp_d,
                scalar=(ckpt.orig.out == 1),
                min_edge=min(dcfg_base.min_relp_edge, pcfg.min_relp_edge),
                unit_budget=ub,
                pos_mask=pm_relp_d,
                dtype=dt,
                device=dev,
                return_scores=True,
                signed=True,
                prepared=prep_rem,
                inject_resid=inj_relp,
                include_routers=(lst_for_relp.routing_block_size > 0),
                trace_bgdn_route=(not bool(ckpt.rep_graph)),
            )
            cache.cached_relp = (r_sc, ug_g["edges"], ug_g.get("router_importance"))
        return cache.cached_relp

    # --- Tier 1: Mechanistic lifting on `ckpt.remainder` (runs in Session 1 AND Session 2+!) ---
    if pcfg.use_mechanistic and ckpt.remainder_units > 0:
        dcfg = dcfg_base
        target_lst = ckpt.remainder
        keep_on_dev_x = (dev.type in ("cuda", "mps")) and (B * T <= 8192)
        do_chunk_x = pcfg.chunk_size > 0 and B > pcfg.chunk_size
        inj_dev_x = dev if (keep_on_dev_x or not do_chunk_x) else torch.device("cpu")
        inj_dt_x = dt if (keep_on_dev_x or not do_chunk_x) else torch.float32
        seed_streams_t1, inject_t1 = _build_ckpt_seed_streams_and_inject(
            ckpt, x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=inj_dev_x, inj_dt=inj_dt_x,
        )
        relp_sc_t1: dict[str, np.ndarray] | None = None
        ug_ed_t1: list[dict[str, Any]] | None = None
        rt_imp_t1: dict[str, Any] | None = None
        if dcfg.trace_edges and target_lst.n_layers >= 1:
            relp_sc_t1, ug_ed_t1, rt_imp_t1 = _ensure_relp(target_lst, inject_resid=inject_t1 or None)
        if dcfg.fit_rs_lens and target_lst.n_layers >= 1 and cache.cached_rs_lenses is None:
            n_rs_docs = min(vs, 16)
            n_rs_seq = min(T, 128)
            inj_rs: dict[tuple[int, str], torch.Tensor] | None = None
            if inject_t1:
                inj_rs = {}
                for k_r, v_r in inject_t1.items():
                    vr = v_r[:n_rs_docs, :n_rs_seq] if v_r.ndim == 3 else v_r
                    inj_rs[k_r] = vr.to(device=dev, dtype=dt)
            n_probes_rs = min(target_lst.d, 128) if target_lst.d >= 256 else None
            cache.cached_rs_lenses = lens.fit_rs_lenses(
                target_lst,
                x[:n_rs_docs, :n_rs_seq].to(dev),
                device=dev,
                dtype=dt,
                skip_first=min(4, max(0, T // 8)) if T >= 16 else 0,
                max_docs=n_rs_docs,
                max_seq=n_rs_seq,
                inject_resid=inj_rs,
                n_probes=n_probes_rs,
            )
            cache.rs_peeled_at_fit = len(ckpt.peeled_units)
            cache.site_metric_cache.clear()
        # Ensure `cached_hyb_run` ONCE before `decompile()` and thread it directly (0 duplicate forward pass!)
        if hyb_t1 is None:
            (
                hyb_t1, hyb_logits_val_cur, hyb_hidden_val_cur,
                hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
            ) = _ensure_hyb_runs()
        scan_all_band = bool(pcfg.scan_all_band_units and layer_range is not None)
        dec_kwargs: dict[str, Any] = {
            "pos_mask": pos_mask,
            "decode_token": decode_token,
            "encode_token": encode_token,
            "tokenizer": (tokenizer if tokenizer is not None else ckpt.tokenizer),
            "layer_range": layer_range,
            "seed_streams": seed_streams_t1 or None,
            "inject_resid": inject_t1 or None,
            "relp_scores": relp_sc_t1,
            "ug_edges": ug_ed_t1,
            "rs_lenses": cache.cached_rs_lenses,
            "prepared": prep_rem,
            "base_run": hyb_t1,
            "base_logits_tr": hyb_t1.logits[:vs],
            "base_logits_val": hyb_t1.logits[vs:],
            "shared_io": cache.shared_io,
            "stream_stats": stream_stats,
            "scan_all_band_units": scan_all_band,
            "config": dcfg,
            "device": dev,
            "dtype": dt,
        }
        if "router_importance" in inspect.signature(dec_mod.decompile).parameters:
            dec_kwargs["router_importance"] = rt_imp_t1
        dres = dec_mod.decompile(target_lst, x, **dec_kwargs)
        if not ckpt.rep_graph:
            ckpt.rep_graph = dres.rep_graph

        # If Round 0 Ledger fully solved the model with 0 holes and high accuracy, commit directly!
        ledger_ok_thresh = pcfg.min_cum_r2 if ckpt.orig.out == 1 else 0.95
        if layer_range is None and ckpt.round_idx == 0 and not ckpt.circuits and dres.hole_fraction == 0.0 and dres.eval_agree is not None and dres.eval_agree >= ledger_ok_thresh:
            for form in dres.program.body[:-1]:
                if isinstance(form, list) and len(form) == 3 and form[0] == "define":
                    nm = str(form[1])
                    pv_match = next((p for p in dres.provenance if p.get("name") == nm), None)
                    u_list = [str(u) for u in (pv_match.get("units", []) if pv_match else [])]
                    target_f, _ = ckpt.commit_circuit(
                        PeeledCircuit(
                            name=nm, kind=str(pv_match.get("kind", "ledger")) if pv_match else "ledger",
                            expr=form[2], def_head="define", units=u_list, bridges=[],
                            bank_dof=int(pv_match.get("bank_dof", 1)) if pv_match else 1,
                            expr_dof=shrdlu.expr_dof(form[2]), round_added=1, source="mechanistic",
                            gloss=str(pv_match.get("notes", "")) if pv_match else "",
                        )
                    )
                    committed.append(target_f.name)
            ckpt.final_expr = copy.deepcopy(dres.program.body[-1])
            ckpt.remainder = _zero_units_in_listing(ckpt.remainder, unit_graph.active_units(ckpt.remainder))
            ckpt.round_idx = 1
            cache.prep_rem = None
            cache.cached_relp = None
            cache.cached_hyb_run = None
            cache.hyb_guard_run = None
            cache.hyb_guard_logits = None
            cache.ev_val_env = None
            rec = ckpt.eval_cumulative_fidelity(
                x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
                orig_ent=orig_ent_val, orig_expw=orig_expw_val,
                pos_mask=pm_val, device=dev, dtype=dt,
                prepared_orig=prep_orig, chunk_size=pcfg.chunk_size,
            )
            rec["cum_kl"] = 0.0
            rec["cum_tail_kl"] = 0.0
            if ckpt.orig.out == 1:
                rec["cum_r2"] = round(float(dres.eval_agree), 4)
            rec["committed"] = committed
            rec["source"] = "mechanistic-full"
            rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
            cache.cur_fid = rec
            ckpt.history.append(rec)
            return rec

        # Partial mechanistic lift on `ckpt.remainder` (Session 1 AND Session 2+!):
        # Pass 1: Pure linear-algebra bridge fitting + optional co-firing ensemble recruitment
        # Pass 2: Greedy unit-disjoint selection + dependency-safe batched commit & bisection!
        base_env_x, _ = ckpt._get_cached_env_and_inject(
            x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=inj_dev_x, inj_dt=inj_dt_x, need_env=True,
        )
        prepend_new = [
            ("define", c.name, c.expr)
            for c in ckpt.circuits
            if not _is_post_draft(c) and c.name not in base_env_x
        ]
        ev_seed = _call_eval_bindings_env(
            dres.program, x.detach().cpu(),
            prepend_bindings=(prepend_new or None),
            encode_token=encode_token, vocab_size=ckpt.orig.out,
            initial_env=(base_env_x if base_env_x else None),
            skip_check=True,
        )
        def_expr_by_name = {
            str(f[1]): ("define", f[2])
            for f in dres.program.body[:-1]
            if isinstance(f, list) and len(f) == 3 and f[0] == "define"
        }

        seed_score_cands: list[Any] = []
        if "draft" in def_expr_by_name:
            seed_score_cands.extend(_extract_v4_score_terms(def_expr_by_name["draft"][1]))
        else:
            seed_score_cands.extend(_extract_v4_score_terms(dres.program.body[-1]))

        def _rename_ref(form_x: Any, old_nm: str, new_nm: str) -> Any:
            if old_nm == new_nm:
                return copy.deepcopy(form_x)
            return shrdlu_opt._rename_expr(copy.deepcopy(form_x), {old_nm: new_nm})

        rules_by_ref: dict[str, list[Any]] = {}
        for r in seed_score_cands:
            refs_r: set[str] = set()
            shrdlu_opt._collect_free_refs(r, refs_r)
            if "draft" in refs_r or "top" in refs_r:
                continue
            for ref_nm in refs_r - {"in", "out", "x", "pos", "n"}:
                rules_by_ref.setdefault(ref_nm, []).append(r)

        _builtins = {"in", "out", "x", "pos", "n"}
        used_nms = {c.name for c in ckpt.circuits} | {"in", "out", "x", "pos", "n", "lg", "draft", "top"}
        assigned_nms = set(used_nms)
        orig_to_assigned: dict[str, str] = {}
        f_cap_t1 = min(pcfg.max_bridge_features, max(2, (vs * T) // 16))
        x_cpu_full = x.detach().cpu()
        eval_env_t1: dict[str, Any] = dict(ev_seed.env)
        peeled_init = set(ckpt.peeled_units)
        peeled_routers_init = set(ckpt.peeled_routers)
        recruit_caches: dict[int, Any] = {}

        def _fit_t1_bridges(
            unit_list: list[str],
            feats_arr: np.ndarray,
            f_kind_s: str,
            f_dom_s: int | None,
            *,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            dict[tuple[int, str], torch.Tensor],
            float,
            torch.Tensor | None,
            dict[tuple[int, str], np.ndarray],
            float,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None, {}, 1.0
            d_m = ckpt.remainder.d
            ridge = 1e-4
            first_sl, first_sub = next(iter(by_site))
            first_act = hyb_t1.layers[first_sl]["ov" if first_sub == "attn" else "mlp"]
            use_gpu = first_act.device.type != "cpu"

            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            site_deltas_tr: dict[tuple[int, str], np.ndarray] = {}

            if use_gpu:
                dev_g = first_act.device
                acc_dt = torch.float64 if dev_g.type == "cuda" else torch.float32
                va_sse_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                va_sst_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                err_m_cand_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                err_m_mean_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                var_m_va_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                n_va_tot = 0
                gpu_sites: list[tuple[int, str, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]] = []
                feats_g_cache: dict[int, torch.Tensor] = {}
                for (sl, ssub), s_units in sorted(by_site.items()):
                    delta_t = _bank_delta_from_run_tensor(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                    if delta_t.device != dev_g:
                        delta_t = delta_t.to(dev_g)
                    Tq_s = int(delta_t.shape[1])
                    f_t = feats_g_cache.get(Tq_s)
                    if f_t is None:
                        f_s = feats_arr[:, -1:] if (Tq_s == 1 and feats_arr.shape[1] > 1) else feats_arr
                        f_t = torch.as_tensor(np.ascontiguousarray(f_s, dtype=np.float32), device=dev_g)
                        feats_g_cache[Tq_s] = f_t
                    F_dim = int(f_t.shape[-1])
                    X_tr_t = f_t[:vs].reshape(-1, F_dim)
                    Y_tr_t = delta_t[:vs].reshape(-1, d_m)
                    X_va_t = f_t[vs:].reshape(-1, F_dim)
                    Y_va_t = delta_t[vs:].reshape(-1, d_m)
                    n_va_tot += int(Y_va_t.shape[0])
                    s_metric = _get_site_metric(sl, ssub)
                    use_metric_g = s_metric is not None and Y_tr_t.shape[1] == s_metric[0].shape[0]
                    mu_tr_vec = Y_tr_t.mean(dim=0, keepdim=True)
                    if use_metric_g:
                        assert s_metric is not None
                        lam_m, Q_m = s_metric
                        x_mu_t = X_tr_t.mean(dim=0, keepdim=True)
                        Xc_t = X_tr_t - x_mu_t
                        Yc_t = Y_tr_t - mu_tr_vec
                        # Pack (S, C, x_mu, y_mu) into two contiguous transfers
                        SC_t = torch.cat([Xc_t.T @ Xc_t, Xc_t.T @ Yc_t], dim=1)
                        SC_np = SC_t.cpu().numpy().astype(np.float64)
                        S_np = SC_np[:, :F_dim]
                        C_np = SC_np[:, F_dim:]
                        xym_np = torch.cat([x_mu_t.reshape(-1), mu_tr_vec.reshape(-1)], dim=0).cpu().numpy().astype(np.float64)
                        x_mu_np = xym_np[:F_dim].reshape(1, F_dim)
                        y_mu_np = xym_np[F_dim:].reshape(1, d_m)
                        mu_x, U_x = np.linalg.eigh(0.5 * (S_np + S_np.T))
                        mu_x = np.maximum(mu_x, 0.0)
                        eff_ridge = max(ridge, 1e-4 * max(1.0, float(mu_x.mean()) * 1e-2))
                        C_uq = (U_x.T @ C_np) @ Q_m
                        W_uq = (lam_m[None, :] / (mu_x[:, None] * lam_m[None, :] + eff_ridge)) * C_uq
                        W_np = (U_x @ W_uq) @ Q_m.T
                        b_np = (y_mu_np - x_mu_np @ W_np).reshape(-1)
                        W_t = torch.as_tensor(W_np.astype(np.float32), device=dev_g)
                        b_t = torch.as_tensor(b_np.astype(np.float32), device=dev_g)
                    else:
                        ones_tr = torch.ones((int(X_tr_t.shape[0]), 1), device=dev_g, dtype=torch.float32)
                        Xa_t = torch.cat([X_tr_t, ones_tr], dim=1)
                        if dev_g.type == "cuda":
                            G_t = (Xa_t.T @ Xa_t).to(torch.float64)
                            RHS_t = (Xa_t.T @ Y_tr_t).to(torch.float64)
                            rd = torch.full((F_dim + 1,), ridge, device=dev_g, dtype=torch.float64)
                            rd[-1] = ridge * 0.001
                            G_t = G_t + torch.diag(rd)
                            W_aug_t = torch.linalg.solve(G_t, RHS_t).to(torch.float32)
                        else:
                            GR_np = torch.cat([Xa_t.T @ Xa_t, Xa_t.T @ Y_tr_t], dim=1).cpu().numpy().astype(np.float64)
                            G_np = GR_np[:, : F_dim + 1]
                            RHS_np = GR_np[:, F_dim + 1 :]
                            G_np[np.diag_indices(F_dim + 1)] += ridge
                            G_np[-1, -1] -= ridge * 0.999
                            W_aug_t = torch.as_tensor(np.linalg.solve(G_np, RHS_np).astype(np.float32), device=dev_g)
                        W_t = W_aug_t[:-1]
                        b_t = W_aug_t[-1]
                    Y_hat_va_t = X_va_t @ W_t + b_t
                    err_cand = Y_va_t - Y_hat_va_t
                    Y_va_mu = Y_va_t.mean(dim=0, keepdim=True)
                    err_va_c = Y_va_t - Y_va_mu
                    err_mean = Y_va_t - mu_tr_vec
                    va_sse_t = va_sse_t + err_cand.square().sum(dtype=acc_dt)
                    va_sst_t = va_sst_t + err_va_c.square().sum(dtype=acc_dt)
                    if use_metric_g:
                        assert s_metric is not None
                        gpu_m_key = ((sl, ssub), str(dev_g))
                        gpu_m = cache.site_metric_cache.get(gpu_m_key)
                        if gpu_m is None:
                            lam_m, Q_m = s_metric
                            Q_g = torch.as_tensor(np.ascontiguousarray(Q_m, dtype=np.float32), device=dev_g)
                            lam_g = torch.as_tensor(np.ascontiguousarray(lam_m, dtype=np.float32), device=dev_g)
                            gpu_m = (lam_g, Q_g)
                            cache.site_metric_cache[gpu_m_key] = gpu_m
                        else:
                            lam_g, Q_g = gpu_m
                        err_m_cand_t = err_m_cand_t + ((err_cand @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                        err_m_mean_t = err_m_mean_t + ((err_mean @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                        var_m_va_t = var_m_va_t + ((err_va_c @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                    else:
                        err_m_cand_t = err_m_cand_t + err_cand.square().sum(dtype=acc_dt)
                        err_m_mean_t = err_m_mean_t + err_mean.square().sum(dtype=acc_dt)
                        var_m_va_t = var_m_va_t + err_va_c.square().sum(dtype=acc_dt)
                    mu_tr_t = mu_tr_vec.reshape(-1) if pcfg.tier1_beat_mean_ablate else None
                    delta_va_t = delta_t[vs:] if (pcfg.tier1_beat_mean_ablate and Tq_s == T) else None
                    gpu_sites.append((sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t, delta_t[:vs]))
                sse_val, sst_val, em_cand, em_mean, vm_va = torch.stack(
                    [va_sse_t, va_sst_t, err_m_cand_t, err_m_mean_t, var_m_va_t]
                ).cpu().tolist()
                r2_v = 1.0 - float(sse_val) / max(float(sst_val), 1e-12) if float(sst_val) > 1e-12 else 0.0
                site_var_va = float(vm_va) / max(1, n_va_tot)
                if (min_r2 is not None and r2_v < min_r2) or (float(em_mean) > 1e-12 and float(em_cand) > 0.99 * float(em_mean)):
                    return [], {}, r2_v, None, {}, site_var_va
                unit_act_g: torch.Tensor | None = None
                for sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t, delta_tr_t in gpu_sites:
                    W_b = W_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    b_b = b_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
                    if pcfg.recalibrate_site_bridges:
                        site_deltas_tr[(sl, ssub)] = delta_tr_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    if pcfg.tier1_beat_mean_ablate and mu_tr_t is not None:
                        mi_map[(sl, ssub)] = mu_tr_t.reshape(1, 1, d_m).to(device=dev, dtype=dt)
                        if delta_va_t is not None:
                            dev_n = torch.linalg.vector_norm(delta_va_t - mu_tr_t.reshape(1, 1, d_m), dim=-1)
                            um_s = _unit_active_mask_from_dev_norm_torch(dev_n)
                            unit_act_g = um_s if unit_act_g is None else (unit_act_g | um_s)
                unit_act_t: torch.Tensor | None = None
                if unit_act_g is not None:
                    if use_guard and int(x_val.shape[0]) > int(unit_act_g.shape[0]):
                        pad_u = torch.zeros(
                            (int(x_val.shape[0]) - int(unit_act_g.shape[0]), int(unit_act_g.shape[1])),
                            dtype=torch.bool, device=unit_act_g.device,
                        )
                        unit_act_g = torch.cat([unit_act_g, pad_u], dim=0)
                    unit_act_t = unit_act_g
                return brs, mi_map, r2_v, unit_act_t, site_deltas_tr, site_var_va

            va_sse = 0.0
            va_sst = 0.0
            em_cand_c = 0.0
            em_mean_c = 0.0
            vm_va_c = 0.0
            n_va_tot = 0
            cpu_sites: list[tuple[int, str, int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]] = []
            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = delta_s.shape[1]
                f_s = feats_arr[:, -1:] if (Tq_s == 1 and feats_arr.shape[1] > 1) else feats_arr
                X_tr_s = f_s[:vs].reshape(-1, f_s.shape[-1])
                Y_tr_s = delta_s[:vs].reshape(-1, d_m)
                X_va_s = f_s[vs:].reshape(-1, f_s.shape[-1])
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                n_va_tot += int(Y_va_s.shape[0])
                s_metric = _get_site_metric(sl, ssub)
                W_b, b_b = _fit_bridge(X_tr_s, Y_tr_s, site_metric=s_metric)
                Y_hat_va = X_va_s @ W_b.astype(np.float64) + b_b.astype(np.float64)
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
                err_cand = Y_va_s - Y_hat_va
                err_va_c = Y_va_s - Y_va_s.mean(axis=0, keepdims=True)
                err_mean = Y_va_s - mu_tr_s.reshape(1, -1)
                va_sse += float(np.sum(err_cand ** 2))
                va_sst += float(np.sum(err_va_c ** 2))
                if s_metric is not None and Y_va_s.shape[1] == s_metric[0].shape[0]:
                    lam_m, Q_m = s_metric
                    em_cand_c += float(np.sum(((err_cand @ Q_m) ** 2) * lam_m[None, :]))
                    em_mean_c += float(np.sum(((err_mean @ Q_m) ** 2) * lam_m[None, :]))
                    vm_va_c += float(np.sum(((err_va_c @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    em_cand_c += float(np.sum(err_cand ** 2))
                    em_mean_c += float(np.sum(err_mean ** 2))
                    vm_va_c += float(np.sum(err_va_c ** 2))
                delta_va_s = delta_s[vs:] if (pcfg.tier1_beat_mean_ablate and (Tq_s == T or ckpt.orig.readout == "last")) else None
                cpu_sites.append((sl, ssub, Tq_s, W_b, b_b, mu_tr_s if pcfg.tier1_beat_mean_ablate else None, delta_va_s, delta_s[:vs]))
            r2_v = 1.0 - va_sse / max(va_sst, 1e-12) if va_sst > 1e-12 else 0.0
            site_var_va = vm_va_c / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (em_mean_c > 1e-12 and em_cand_c > 0.99 * em_mean_c):
                return [], {}, r2_v, None, {}, site_var_va
            unit_act_np: np.ndarray | None = None
            for sl, ssub, Tq_s, W_b, b_b, mu_tr_s, delta_va_s, delta_tr_s in cpu_sites:
                brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
                if pcfg.recalibrate_site_bridges:
                    site_deltas_tr[(sl, ssub)] = delta_tr_s.astype(np.float32, copy=False)
                if pcfg.tier1_beat_mean_ablate and mu_tr_s is not None:
                    mi_map[(sl, ssub)] = torch.as_tensor(
                        mu_tr_s.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt
                    )
                    if delta_va_s is not None:
                        dev_n = np.linalg.norm(delta_va_s - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                        um_s = _unit_active_mask_from_dev_norm_np(dev_n)
                        if ckpt.orig.readout == "last" and um_s.ndim == 2 and um_s.shape[1] > 1:
                            um_s = um_s[:, -1:]
                        unit_act_np = um_s if unit_act_np is None else (unit_act_np | um_s)
            unit_act_t = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t, site_deltas_tr, site_var_va

        def _fit_tok_scalar_on_arrays(
            idx_all: np.ndarray,
            is_n_all: np.ndarray | None,
            delta_all: np.ndarray,
            sl: int,
            ssub: str,
            *,
            allow_rs_lens: bool = True,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
            """Fit closed-form 2- or 4-scalar `tok_scalar` bridge (`DOF <= 4`, zero `[d, d]` fitted matrix).

            Returns `(proj, w_none [1, d], b [d], r2_va, em_cand, em_mean, vm_va)`.
            """
            d_m = int(delta_all.shape[-1])
            V_e, d_e = ckpt.orig.embed.shape
            V_u, d_u = ckpt.orig.reads.shape
            idx_e = np.clip(idx_all, 0, V_e - 1)
            idx_u = np.clip(idx_all, 0, V_u - 1)
            is_n_flat_tr = (
                is_n_all[:vs].reshape(-1).astype(bool)
                if is_n_all is not None
                else np.zeros(int(idx_all[:vs].size), dtype=bool)
            )
            is_n_flat_va = (
                is_n_all[vs:].reshape(-1).astype(bool)
                if is_n_all is not None
                else np.zeros(int(idx_all[vs:].size), dtype=bool)
            )
            Y_tr = delta_all[:vs].reshape(-1, d_m).astype(np.float64)
            Y_va = delta_all[vs:].reshape(-1, d_m).astype(np.float64)
            valid_tr = ~is_n_flat_tr
            if int(valid_tr.sum()) < 4:
                return np.zeros(2, dtype=np.float32), np.zeros((1, d_m), dtype=np.float32), np.zeros(d_m, dtype=np.float32), 0.0, 1.0, 1.0, 1.0

            B0_tr = ckpt.orig.embed[idx_e[:vs].reshape(-1)].astype(np.float64) if d_e == d_m else np.zeros_like(Y_tr)
            B0_va = ckpt.orig.embed[idx_e[vs:].reshape(-1)].astype(np.float64) if d_e == d_m else np.zeros_like(Y_va)
            B1_tr = ckpt.orig.reads[idx_u[:vs].reshape(-1)].astype(np.float64) if d_u == d_m else np.zeros_like(Y_tr)
            B1_va = ckpt.orig.reads[idx_u[vs:].reshape(-1)].astype(np.float64) if d_u == d_m else np.zeros_like(Y_va)

            s_metric = _get_site_metric(sl, ssub) if ssub in ("attn", "mlp") else None
            use_m = s_metric is not None and d_m == s_metric[0].shape[0]
            lam_m, Q_m = s_metric if use_m else (None, None)

            def _solve_k(basis_tr: list[np.ndarray], basis_va: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
                k = len(basis_tr)
                Yv = Y_tr[valid_tr]
                yv_mu = Yv.mean(axis=0, keepdims=True)
                Yc = Yv - yv_mu
                Bcs = [b[valid_tr] - b[valid_tr].mean(axis=0, keepdims=True) for b in basis_tr]
                if use_m:
                    assert lam_m is not None and Q_m is not None
                    Yc_w = (Yc @ Q_m) * np.sqrt(lam_m)[None, :]
                    Bcs_w = [(bc @ Q_m) * np.sqrt(lam_m)[None, :] for bc in Bcs]
                else:
                    Yc_w = Yc
                    Bcs_w = Bcs
                G = np.zeros((k, k), dtype=np.float64)
                rhs = np.zeros(k, dtype=np.float64)
                for i in range(k):
                    rhs[i] = float(np.sum(Bcs_w[i] * Yc_w))
                    for j in range(i, k):
                        v_ij = float(np.sum(Bcs_w[i] * Bcs_w[j]))
                        G[i, j] = G[j, i] = v_ij
                ridge_k = 1e-4 * max(1.0, float(np.mean(np.diag(G))) * 1e-4)
                G[np.diag_indices(k)] += ridge_k
                alpha = np.linalg.solve(G, rhs)
                b_vec = yv_mu.reshape(-1).copy()
                for i in range(k):
                    b_vec -= alpha[i] * basis_tr[i][valid_tr].mean(axis=0)
                if bool(is_n_flat_tr.any()):
                    w_none_v = Y_tr[is_n_flat_tr].mean(axis=0) - b_vec
                else:
                    w_none_v = np.zeros(d_m, dtype=np.float64)
                Y_hat_va = np.zeros_like(Y_va)
                for i in range(k):
                    if abs(alpha[i]) > 1e-12:
                        Y_hat_va += alpha[i] * basis_va[i]
                if bool(is_n_flat_va.any()):
                    Y_hat_va[is_n_flat_va] = w_none_v
                Y_hat_va += b_vec[None, :]
                mu_tr = Y_tr.mean(axis=0, keepdims=True)
                err_c = Y_va - Y_hat_va
                err_vc = Y_va - Y_va.mean(axis=0, keepdims=True)
                err_m = Y_va - mu_tr
                sse = float(np.sum(err_c ** 2))
                sst = float(np.sum(err_vc ** 2))
                r2 = 1.0 - sse / max(sst, 1e-12) if sst > 1e-12 else 0.0
                if use_m:
                    assert lam_m is not None and Q_m is not None
                    emc = float(np.sum(((err_c @ Q_m) ** 2) * lam_m[None, :]))
                    emm = float(np.sum(((err_m @ Q_m) ** 2) * lam_m[None, :]))
                    vmv = float(np.sum(((err_vc @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    emc = sse
                    emm = float(np.sum(err_m ** 2))
                    vmv = sst
                return alpha, w_none_v, b_vec, r2, emc, emm, vmv

            a2, wn2, b2, r2_2, emc2, emm2, vmv2 = _solve_k([B0_tr, B1_tr], [B0_va, B1_va])
            best_proj: np.ndarray = a2.astype(np.float32)
            best_wn, best_b, best_r2, best_emc, best_emm, best_vmv = wn2, b2, r2_2, emc2, emm2, vmv2

            rs_l = cache.cached_rs_lenses
            if (
                allow_rs_lens
                and rs_l is not None
                and ssub in ("attn", "mlp")
                and 0 <= sl < rs_l.S_attn.shape[0]
                and rs_l.S_attn.shape[1] == d_m
            ):
                S_l = (rs_l.S_attn[sl] if ssub == "attn" else rs_l.S_mlp[sl]).astype(np.float64)
                R_l = (rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl]).astype(np.float64)
                B2_tr = B0_tr @ S_l.T
                B2_va = B0_va @ S_l.T
                B3_tr = B1_tr @ R_l
                B3_va = B1_va @ R_l
                a4, wn4, b4, r2_4, emc4, emm4, vmv4 = _solve_k(
                    [B0_tr, B1_tr, B2_tr, B3_tr], [B0_va, B1_va, B2_va, B3_va],
                )
                if r2_4 > best_r2 + 0.02 and r2_4 > max(0.0, best_r2) / 0.98:
                    eye_d = np.eye(d_m, dtype=np.float64)
                    M_E = float(a4[0]) * eye_d + float(a4[2]) * S_l.T
                    M_U = float(a4[1]) * eye_d + float(a4[3]) * R_l
                    best_proj = np.stack([M_E, M_U], axis=0).astype(np.float32)
                    best_wn, best_b, best_r2, best_emc, best_emm, best_vmv = wn4, b4, r2_4, emc4, emm4, vmv4

            return (
                best_proj,
                best_wn.astype(np.float32).reshape(1, d_m),
                best_b.astype(np.float32),
                float(best_r2),
                float(best_emc),
                float(best_emm),
                float(best_vmv),
            )

        def _fit_t1_tok_scalar_bridges(
            unit_list: list[str],
            sv_full: shrdlu.StreamVal,
            *,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            dict[tuple[int, str], torch.Tensor],
            float,
            torch.Tensor | None,
            float,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site or sv_full.data.ndim != 2:
                return [], {}, 0.0, None, 1.0
            d_m = ckpt.remainder.d
            arr_full = np.rint(sv_full.data.detach().cpu().numpy()).astype(np.int64)
            is_n_full = sv_full.is_none.detach().cpu().numpy() if sv_full.is_none is not None else None
            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            tot_sse = 0.0
            tot_sst = 0.0
            tot_emc = 0.0
            tot_emm = 0.0
            tot_vmv = 0.0
            n_va_tot = 0
            unit_act_np: np.ndarray | None = None

            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = int(delta_s.shape[1])
                idx_s = arr_full[:, -1:] if (Tq_s == 1 and arr_full.shape[1] > 1) else arr_full
                isn_s = (is_n_full[:, -1:] if (Tq_s == 1 and is_n_full.shape[1] > 1) else is_n_full) if is_n_full is not None else None
                proj_s, wn_s, b_s, r2_s, emc_s, emm_s, vmv_s = _fit_tok_scalar_on_arrays(
                    idx_s, isn_s, delta_s, sl, ssub, allow_rs_lens=True,
                )
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                n_va_tot += int(Y_va_s.shape[0])
                sst_s = float(np.sum((Y_va_s - Y_va_s.mean(axis=0, keepdims=True)) ** 2))
                sse_s = max(0.0, (1.0 - r2_s) * sst_s)
                tot_sse += sse_s
                tot_sst += sst_s
                tot_emc += emc_s
                tot_emm += emm_s
                tot_vmv += vmv_s
                brs.append(SiteBridge(
                    layer=sl, sublayer=ssub, feat_kind="tok_scalar",
                    domain=sv_full.domain or ckpt.orig.vocab, W=wn_s, b=b_s, proj=proj_s,
                ))
                if pcfg.tier1_beat_mean_ablate:
                    mu_tr_s = delta_s[:vs].reshape(-1, d_m).mean(axis=0, dtype=np.float64)
                    mi_map[(sl, ssub)] = torch.as_tensor(
                        mu_tr_s.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt
                    )
                    if Tq_s == T or ckpt.orig.readout == "last":
                        dev_n = np.linalg.norm(delta_s[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                        um_s = _unit_active_mask_from_dev_norm_np(dev_n)
                        if ckpt.orig.readout == "last" and um_s.ndim == 2 and um_s.shape[1] > 1:
                            um_s = um_s[:, -1:]
                        unit_act_np = um_s if unit_act_np is None else (unit_act_np | um_s)

            r2_v = 1.0 - tot_sse / max(tot_sst, 1e-12) if tot_sst > 1e-12 else 0.0
            site_var_va = tot_vmv / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (tot_emm > 1e-12 and tot_emc > 0.99 * tot_emm):
                return [], {}, r2_v, None, site_var_va
            unit_act_t: torch.Tensor | None = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t, site_var_va

        def _fit_t1_tok_proj_bridges(
            unit_list: list[str],
            sv_full: shrdlu.StreamVal | None,
            expr_c: Any,
            *,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            dict[tuple[int, str], torch.Tensor],
            float,
            torch.Tensor | None,
            dict[tuple[int, str], np.ndarray],
            float,
            np.ndarray | None,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None, {}, 1.0, None
            d_m = ckpt.remainder.d
            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            site_deltas_tr: dict[tuple[int, str], np.ndarray] = {}
            va_sse = 0.0
            va_sst = 0.0
            em_cand_c = 0.0
            em_mean_c = 0.0
            vm_va_c = 0.0
            n_va_tot = 0
            unit_act_np: np.ndarray | None = None
            single_site_feats: np.ndarray | None = None

            for (sl, ssub), s_units in sorted(by_site.items()):
                r_max = min(12, len(s_units), max(1, f_cap_t1 - 1), d_m)
                U_r = _extract_bank_Wv_basis(ckpt.remainder, s_units, r_max)
                if U_r is None:
                    return [], {}, 0.0, None, {}, 1.0, None
                feats_p = _eval_tok_proj_features(
                    sv_full, expr_c, U_r, ckpt.orig, x_cpu_full, eval_env_t1,
                    include_none_col=True, encode_token=encode_token, tokenizer=ckpt.tokenizer,
                )
                if feats_p is None:
                    return [], {}, 0.0, None, {}, 1.0, None
                if len(by_site) == 1:
                    single_site_feats = feats_p
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = int(delta_s.shape[1])
                f_s = feats_p[:, -1:] if (Tq_s == 1 and feats_p.shape[1] > 1) else feats_p
                X_tr_s = f_s[:vs].reshape(-1, f_s.shape[-1])
                Y_tr_s = delta_s[:vs].reshape(-1, d_m)
                X_va_s = f_s[vs:].reshape(-1, f_s.shape[-1])
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                n_va_tot += int(Y_va_s.shape[0])
                s_metric = _get_site_metric(sl, ssub)
                W_b, b_b = _fit_bridge(X_tr_s, Y_tr_s, site_metric=s_metric)
                Y_hat_va = X_va_s @ W_b.astype(np.float64) + b_b.astype(np.float64)
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
                err_cand = Y_va_s - Y_hat_va
                err_va_c = Y_va_s - Y_va_s.mean(axis=0, keepdims=True)
                err_mean = Y_va_s - mu_tr_s.reshape(1, -1)
                va_sse += float(np.sum(err_cand ** 2))
                va_sst += float(np.sum(err_va_c ** 2))
                if s_metric is not None and Y_va_s.shape[1] == s_metric[0].shape[0]:
                    lam_m, Q_m = s_metric
                    em_cand_c += float(np.sum(((err_cand @ Q_m) ** 2) * lam_m[None, :]))
                    em_mean_c += float(np.sum(((err_mean @ Q_m) ** 2) * lam_m[None, :]))
                    vm_va_c += float(np.sum(((err_va_c @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    em_cand_c += float(np.sum(err_cand ** 2))
                    em_mean_c += float(np.sum(err_mean ** 2))
                    vm_va_c += float(np.sum(err_va_c ** 2))
                brs.append(SiteBridge(
                    layer=sl, sublayer=ssub, feat_kind="tok_proj",
                    domain=(sv_full.domain if sv_full is not None else ckpt.orig.vocab),
                    W=W_b, b=b_b, proj=U_r,
                ))
                if pcfg.recalibrate_site_bridges and len(by_site) == 1:
                    site_deltas_tr[(sl, ssub)] = delta_s[:vs].astype(np.float32, copy=False)
                if pcfg.tier1_beat_mean_ablate:
                    mi_map[(sl, ssub)] = torch.as_tensor(
                        mu_tr_s.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt
                    )
                    if Tq_s == T or ckpt.orig.readout == "last":
                        dev_n = np.linalg.norm(delta_s[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                        um_s = _unit_active_mask_from_dev_norm_np(dev_n)
                        if ckpt.orig.readout == "last" and um_s.ndim == 2 and um_s.shape[1] > 1:
                            um_s = um_s[:, -1:]
                        unit_act_np = um_s if unit_act_np is None else (unit_act_np | um_s)

            r2_v = 1.0 - va_sse / max(va_sst, 1e-12) if va_sst > 1e-12 else 0.0
            site_var_va = vm_va_c / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (em_mean_c > 1e-12 and em_cand_c > 0.99 * em_mean_c):
                return [], {}, r2_v, None, {}, site_var_va, None
            unit_act_t: torch.Tensor | None = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t, site_deltas_tr, site_var_va, single_site_feats

        def _compute_post_draft_delta_and_top1(
            unit_list: list[str],
        ) -> tuple[np.ndarray, torch.Tensor, int] | None:
            """Compute tangent-projected post-final-norm `delta_hid [B, Tq_o, d]` and `draft_top1 [B, Tq_o]`."""
            if ckpt.orig.out <= 1 or "output" not in hyb_t1.resid:
                return None
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return None
            d_m = ckpt.remainder.d
            r_out_t = hyb_t1.resid["output"]
            if ckpt.orig.readout == "last" and int(r_out_t.shape[1]) > 1:
                r_out_t = r_out_t[:, -1:]
            Tq_o = int(r_out_t.shape[1])
            r_out_d = r_out_t.detach().to(device=dev, dtype=torch.float32)

            delta_r_out: torch.Tensor | None = None
            rs_l = cache.cached_rs_lenses
            for (sl, ssub), s_units in sorted(by_site.items()):
                ds_t = _bank_delta_from_run_tensor(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                if int(ds_t.shape[1]) > Tq_o:
                    ds_t = ds_t[:, -1:]
                ds_d = ds_t.to(device=dev, dtype=torch.float32)
                if rs_l is not None and 0 <= sl < rs_l.R_mlp.shape[0]:
                    r_g_key = ("R", id(rs_l), sl, ssub, str(dev))
                    R_t = cache.site_metric_cache.get(r_g_key)
                    if R_t is None:
                        R_mat = rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl]
                        R_t = torch.as_tensor(np.ascontiguousarray(R_mat, dtype=np.float32), device=dev)
                        cache.site_metric_cache[r_g_key] = R_t
                    dr_s = ds_d @ R_t.T
                elif ckpt.remainder.routing_block_size > 0:
                    K_br = ckpt.remainder.routing_block_size
                    n_banks = 1 + (ckpt.remainder.n_layers + K_br - 1) // K_br
                    b_idx_s = 1 + sl // K_br
                    if ckpt.remainder.readout_router is not None:
                        rb_np = np.asarray(ckpt.remainder.readout_router[1], dtype=np.float64)
                        ew = np.exp(rb_np - rb_np.max())
                        w_b = float((ew / np.maximum(ew.sum(), 1e-12))[min(b_idx_s, len(ew) - 1)])
                    else:
                        w_b = 1.0 / float(max(1, n_banks))
                    dr_s = ds_d * w_b
                else:
                    dr_s = ds_d
                delta_r_out = dr_s if delta_r_out is None else (delta_r_out + dr_s)
            if delta_r_out is None:
                return None

            nr_with = F.rms_norm(r_out_d, (d_m,), None, asm.EPS)
            nr_draft = F.rms_norm(r_out_d - delta_r_out, (d_m,), None, asm.EPS)
            delta_raw = nr_with - nr_draft
            # Subtract radial `(delta · u_hat) * u_hat` component so RMSNorm curvature/radial noise
            # does not depress `r2_va`!
            u_hat = nr_draft / nr_draft.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            delta_tan = delta_raw - (delta_raw * u_hat).sum(dim=-1, keepdim=True) * u_hat
            delta_hid = delta_tan.cpu().numpy().astype(np.float64)  # [B, Tq_o, d]
            W_U_r = prep_rem.reads if prep_rem is not None else torch.as_tensor(np.ascontiguousarray(ckpt.remainder.reads), device=dev, dtype=dt)
            draft_top1 = _draft_top1_from_hidden(nr_draft.to(dtype=W_U_r.dtype), W_U_r)
            return delta_hid, draft_top1, Tq_o

        def _fit_r_refine_bridge(
            unit_list: list[str],
            draft_trig: list[int],
            *,
            pred_in_mask: np.ndarray | None = None,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            list[Any],
            float,
            np.ndarray | None,
            torch.Tensor | None,
            float,
        ]:
            """Fit a post-draft `r-refine` bridge in tangent-projected post-final-norm output hidden space."""
            if not draft_trig:
                return [], [], 0.0, None, None, 1.0
            pd_pack = _compute_post_draft_delta_and_top1(unit_list)
            if pd_pack is None:
                return [], [], 0.0, None, None, 1.0
            delta_hid, draft_top1, Tq_o = pd_pack
            d_m = ckpt.remainder.d
            feats_pd = _isin_tensor(draft_top1, draft_trig).float().cpu().numpy().astype(np.float64)  # [B, Tq_o, 1]
            if pred_in_mask is not None:
                pm_np = pred_in_mask.astype(np.float64)
                if Tq_o == 1 and pm_np.shape[1] > 1:
                    pm_np = pm_np[:, -1:]
                feats_pd = feats_pd * pm_np[..., None]

            X_tr_s = feats_pd[:vs].reshape(-1, 1)
            Y_tr_s = delta_hid[:vs].reshape(-1, d_m)
            X_va_s = feats_pd[vs:].reshape(-1, 1)
            Y_va_s = delta_hid[vs:].reshape(-1, d_m)
            if float(np.var(X_tr_s)) < 1e-10 or float(np.var(Y_va_s)) < 1e-12:
                return [], [], 0.0, feats_pd, None, 1.0

            W_p, b_p = _fit_bridge(X_tr_s, Y_tr_s)
            Y_hat_va = X_va_s @ W_p.astype(np.float64) + b_p.astype(np.float64)
            r2_v = ledger_mod._r2_multi(Y_va_s, Y_hat_va)
            mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
            err_cand_p = float(np.sum((Y_va_s - Y_hat_va) ** 2))
            err_mean_p = float(np.sum((Y_va_s - mu_tr_s.reshape(1, -1)) ** 2))
            site_var_va = float(np.sum((Y_va_s - Y_va_s.mean(axis=0, keepdims=True)) ** 2)) / max(1, int(Y_va_s.shape[0]))
            if (min_r2 is not None and r2_v < min_r2) or (err_mean_p > 1e-12 and err_cand_p > 0.99 * err_mean_p):
                return [], [], r2_v, feats_pd, None, site_var_va

            br_post = SiteBridge(
                layer=max(0, ckpt.orig.n_layers - 1),
                sublayer="output",
                feat_kind="scalar",
                domain=2,
                W=W_p,
                b=b_p,
            )
            mean_pd: list[Any] = []
            unit_act_t: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                mean_br = SiteBridge(
                    layer=max(0, ckpt.orig.n_layers - 1),
                    sublayer="output",
                    feat_kind="scalar",
                    domain=2,
                    W=np.zeros((1, d_m), dtype=np.float32),
                    b=mu_tr_s.astype(np.float32),
                )
                mean_pd.append(([], mean_br))
                if Tq_o == T:
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    um_np = _unit_active_mask_from_dev_norm_np(dev_n)
                    if use_guard and int(x_val.shape[0]) > um_np.shape[0]:
                        pad_u = np.zeros((int(x_val.shape[0]) - um_np.shape[0], um_np.shape[1]), dtype=bool)
                        um_np = np.concatenate([um_np, pad_u], axis=0)
                    if bool(um_np.any()):
                        unit_act_t = torch.as_tensor(um_np, dtype=torch.bool)
            return [br_post], mean_pd, r2_v, feats_pd, unit_act_t, site_var_va

        def _fit_copy_suppress_bridge(
            unit_list: list[str],
            *,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            list[Any],
            float,
            np.ndarray | None,
            torch.Tensor | None,
            float,
        ]:
            """Fit a post-draft `copy-suppress` low-DOF `tok_scalar` bridge (`DOF = 2`) in output space."""
            pd_pack = _compute_post_draft_delta_and_top1(unit_list)
            if pd_pack is None:
                return [], [], 0.0, None, None, 1.0
            delta_hid, draft_top1, Tq_o = pd_pack
            d_m = ckpt.remainder.d
            dt_np = draft_top1.detach().cpu().numpy().astype(np.int64)  # [B, Tq_o]
            x_np_all = x_cpu_full.numpy().astype(np.int64)
            if Tq_o == 1 and T > 1:
                has_cs = (dt_np == x_np_all[:, :-1]).any(axis=-1, keepdims=True)
            else:
                tril_past = np.tril(np.ones((Tq_o, T), dtype=bool), k=-1)
                has_cs = ((dt_np[:, :, None] == x_np_all[:, None, :]) & tril_past[None, :, :]).any(axis=-1)
            is_n_cs = ~has_cs
            if int(has_cs[:vs].sum()) < 4:
                return [], [], 0.0, has_cs.astype(np.float64)[..., None], None, 1.0
            proj_s, wn_s, b_s, r2_v, emc_s, emm_s, vmv_s = _fit_tok_scalar_on_arrays(
                dt_np, is_n_cs, delta_hid, max(0, ckpt.orig.n_layers - 1), "output", allow_rs_lens=False,
            )
            site_var_va = vmv_s / max(1, int(delta_hid[vs:].shape[0] * delta_hid[vs:].shape[1]))
            feats_cs = has_cs.astype(np.float64)[..., None]
            if (min_r2 is not None and r2_v < min_r2) or (emm_s > 1e-12 and emc_s > 0.99 * emm_s):
                return [], [], r2_v, feats_cs, None, site_var_va

            br_cs = SiteBridge(
                layer=max(0, ckpt.orig.n_layers - 1),
                sublayer="output",
                feat_kind="tok_scalar",
                domain=ckpt.orig.out,
                W=wn_s,
                b=b_s,
                proj=proj_s,
            )
            mean_pd: list[Any] = []
            unit_act_t: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                mu_tr_s = delta_hid[:vs].reshape(-1, d_m).mean(axis=0, dtype=np.float64)
                mean_br = SiteBridge(
                    layer=max(0, ckpt.orig.n_layers - 1),
                    sublayer="output",
                    feat_kind="scalar",
                    domain=2,
                    W=np.zeros((1, d_m), dtype=np.float32),
                    b=mu_tr_s.astype(np.float32),
                )
                mean_pd.append(([], mean_br))
                if Tq_o == T:
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    um_np = _unit_active_mask_from_dev_norm_np(dev_n)
                    if use_guard and int(x_val.shape[0]) > um_np.shape[0]:
                        pad_u = np.zeros((int(x_val.shape[0]) - um_np.shape[0], um_np.shape[1]), dtype=bool)
                        um_np = np.concatenate([um_np, pad_u], axis=0)
                    if bool(um_np.any()):
                        unit_act_t = torch.as_tensor(um_np, dtype=torch.bool)
            return [br_cs], mean_pd, r2_v, feats_cs, unit_act_t, site_var_va

        def _extract_pred_in_conjunct(rule_expr: Any, meta_dict: dict[str, Any]) -> Any | None:
            if meta_dict.get("pred_in_expr") is not None:
                return copy.deepcopy(meta_dict["pred_in_expr"])
            if (
                isinstance(rule_expr, list)
                and len(rule_expr) >= 2
                and rule_expr[0] == "vote"
                and isinstance(rule_expr[1], list)
                and len(rule_expr[1]) >= 3
                and rule_expr[1][0] == "and"
            ):
                others: list[Any] = []
                for sub_e in rule_expr[1][1:]:
                    rs: set[str] = set()
                    shrdlu_opt._collect_free_refs(sub_e, rs)
                    if "top" not in rs and "draft" not in rs:
                        others.append(copy.deepcopy(sub_e))
                if len(others) == 1:
                    return others[0]
                if len(others) > 1:
                    return ["and", *others]
            return None

        raw_t1_cands: list[_Tier1Candidate] = []
        can_recruit = bool(pcfg.recruit_ensembles and hasattr(dec_mod, "recruit_units_for_features"))

        for pv in dres.provenance:
            if pv.get("is_hole") or pv.get("kind") == "dead":
                continue
            nm_orig = str(pv["name"])
            kind_pv = str(pv.get("kind", "circuit"))
            meta_pv = pv.get("metrics", {}) or {}

            # Graceful Block AttnRes dynamic router recording (honest accounting: does NOT inflate `peeled_units`!)
            if kind_pv == "router":
                rt_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _parse_router_unit(str(u)) is not None]
                rt_u = [u for u in rt_u if u not in peeled_routers_init]
                if not rt_u:
                    continue
                if layer_range is not None:
                    lo_l, hi_l = layer_range
                    rt_u = [
                        u for u in rt_u
                        if (rp := _parse_router_unit(u)) is not None
                        and (rp[0] is None or lo_l <= rp[0] < hi_l)
                    ]
                if not rt_u or nm_orig not in def_expr_by_name:
                    continue
                _, ex_rt = def_expr_by_name[nm_orig]
                refs_rt: set[str] = set()
                shrdlu_opt._collect_free_refs(ex_rt, refs_rt)
                avail_rt = {c.name for c in ckpt.circuits if not _is_post_draft(c)}
                if not (refs_rt <= (avail_rt | _builtins)):
                    continue
                if len(committed) >= pcfg.max_commits_per_step:
                    continue
                nm_rt = nm_orig
                if nm_rt in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm_rt = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm_rt)
                orig_to_assigned[nm_orig] = nm_rt
                cand_rt = PeeledCircuit(
                    name=nm_rt, kind="router", expr=ex_rt, def_head="define",
                    units=rt_u, bridges=[],
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, rt_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_rt))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    subspace_r2=round(float(meta_pv.get("r2_va", 0.5)), 4),
                    gloss=str(pv.get("gloss") or pv.get("notes", "")),
                )
                n_before_rt = len(ckpt.circuits)
                target_rt, _ = ckpt.commit_circuit(cand_rt)
                if cache.ev_val_env is not None and cache.ev_val_n_circuits == n_before_rt:
                    cache.ev_val_n_circuits = len(ckpt.circuits)
                peeled_routers_init.update(rt_u)
                used_nms.add(target_rt.name)
                committed.append(target_rt.name)
                continue

            seed_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
            seed_u = [u for u in seed_u if u not in peeled_init]
            if layer_range is not None:
                lo_l, hi_l = layer_range
                seed_u = [u for u in seed_u if (st := _unit_site(u)) is not None and lo_l <= st[0] < hi_l]
            if not seed_u:
                continue

            # First-class post-draft `copy-suppress` peeling (`(= top (at j in))` in final-layer bTGA heads)
            if kind_pv == "copy-suppress":
                unit_layers_cs = {st[0] for u in seed_u if (st := _unit_site(u)) is not None}
                if not unit_layers_cs or any(l_u != ckpt.orig.n_layers - 1 for l_u in unit_layers_cs):
                    continue
                pv_rule_cs = pv.get("score_expr") or pv.get("combine_rule") or pv.get("expr")
                if not _is_v4_score_expr(pv_rule_cs):
                    continue
                r_own_cs = copy.deepcopy(pv_rule_cs)
                br_cs, mean_cs, r2_cs, feats_cs, ua_cs, svar_cs = _fit_copy_suppress_bridge(
                    seed_u, min_r2=pcfg.min_tier1_r2,
                )
                if not br_cs or feats_cs is None or r2_cs < pcfg.min_tier1_r2:
                    tier1_rejected_r2 += 1
                    continue
                act_mask_cs: torch.Tensor | None = None
                if pcfg.tier1_beat_mean_ablate:
                    m_cs = feats_cs[vs:, :, 0] > 0.5
                    if ckpt.orig.readout == "last" and m_cs.ndim == 2 and m_cs.shape[1] > 1:
                        m_cs = m_cs[:, -1:]
                    if use_guard and int(x_val.shape[0]) > m_cs.shape[0]:
                        pad_m = np.zeros((int(x_val.shape[0]) - m_cs.shape[0], m_cs.shape[1]), dtype=bool)
                        m_cs = np.concatenate([m_cs, pad_m], axis=0)
                    if bool(m_cs.any()):
                        act_mask_cs = torch.as_tensor(m_cs, dtype=torch.bool)
                nm = nm_orig
                if nm in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm)
                orig_to_assigned[nm_orig] = nm
                cand_cs = PeeledCircuit(
                    name=nm, kind="copy-suppress", expr=r_own_cs, def_head="define",
                    units=list(seed_u), bridges=br_cs,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(r_own_cs))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_cs), 4),
                    gloss=str(pv.get("gloss") or pv.get("notes", "")),
                    score_exprs=[r_own_cs],
                    draft_trig=[],
                )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_cs, nm_orig=nm_orig, feats_all=feats_cs,
                        feats_val=None, mean_inj=None,
                        mean_post_draft=(mean_cs if pcfg.tier1_beat_mean_ablate else None),
                        active_mask_val=act_mask_cs, r2_va=float(r2_cs), deps=set(),
                        unit_active_mask_val=ua_cs, site_weighted_var_va=float(svar_cs),
                    )
                )
                continue

            # First-class post-draft `r-refine` peeling (`R->R` draft refinement using v4 `top`, final layer only!)
            if kind_pv == "r-refine":
                draft_trig = [int(t) for t in (meta_pv.get("draft_trig") or [])]
                if not draft_trig:
                    continue
                unit_layers_rr = {st[0] for u in seed_u if (st := _unit_site(u)) is not None}
                # Post-draft `sublayer="output"` bridges are ONLY valid for final-layer (`l == L - 1`) units!
                if not unit_layers_rr or any(l_u != ckpt.orig.n_layers - 1 for l_u in unit_layers_rr):
                    continue
                pv_rule = pv.get("score_expr") or pv.get("combine_rule")
                if not _is_v4_score_expr(pv_rule):
                    targets_r = [int(t) for t in (meta_pv.get("targets") or [])]
                    pol_r = str(meta_pv.get("pol") or "boost")
                    if not targets_r:
                        continue
                    cond_r = ledger_mod._in_set_expr(
                        "top", draft_trig,
                        use_str=use_str_p, decode_token=decode_token, encode_token=encode_token,
                    )
                    pv_rule = ledger_mod._score_vote_expr(
                        cond_r, targets_r, 1.0, polarity=pol_r,
                        use_str=use_str_p, decode_token=decode_token, encode_token=encode_token,
                    )
                r_own = copy.deepcopy(pv_rule)
                pred_in_raw = _extract_pred_in_conjunct(r_own, meta_pv)
                refs_pd: set[str] = set()
                shrdlu_opt._collect_free_refs(r_own, refs_pd)
                if pred_in_raw is not None:
                    shrdlu_opt._collect_free_refs(pred_in_raw, refs_pd)
                avail_pd = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                if not (refs_pd <= (avail_pd | _builtins | {"draft", "top"})):
                    continue
                # Evaluate optional `pred_in_expr` on `eval_env_t1` BEFORE renaming
                pred_in_mask_all: np.ndarray | None = None
                pred_mask_val_t: torch.Tensor | None = None
                if pred_in_raw is not None:
                    sv_pm_all = ledger_mod._eval_expr_on_env(
                        ckpt.orig, pred_in_raw, x_cpu_full, [],
                        tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=eval_env_t1,
                    )
                    if sv_pm_all is None or sv_pm_all.data.ndim != 2:
                        continue
                    pred_in_mask_all = sv_pm_all.data.bool().cpu().numpy()
                    if not use_guard:
                        pred_mask_val_t = sv_pm_all.data[vs:].bool()
                pred_in_ren = copy.deepcopy(pred_in_raw) if pred_in_raw is not None else None
                for r_ref_n in list(refs_pd):
                    if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                        r_own = _rename_ref(r_own, r_ref_n, orig_to_assigned[r_ref_n])
                        if pred_in_ren is not None:
                            pred_in_ren = _rename_ref(pred_in_ren, r_ref_n, orig_to_assigned[r_ref_n])
                deps_pd = {orig_to_assigned.get(r_n, r_n) for r_n in refs_pd} - (_builtins | {"draft", "top"})
                br_pd, mean_pd, r2_pd, feats_pd, ua_pd, svar_pd = _fit_r_refine_bridge(
                    seed_u, draft_trig, pred_in_mask=pred_in_mask_all, min_r2=pcfg.min_tier1_r2,
                )
                if not br_pd or feats_pd is None or r2_pd < pcfg.min_tier1_r2:
                    tier1_rejected_r2 += 1
                    continue

                act_mask_pd: torch.Tensor | None = None
                if pcfg.tier1_beat_mean_ablate:
                    m_pd = feats_pd[vs:, :, 0] > 0.5
                    if ckpt.orig.readout == "last" and m_pd.ndim == 2 and m_pd.shape[1] > 1:
                        m_pd = m_pd[:, -1:]
                    if use_guard and int(x_val.shape[0]) > m_pd.shape[0]:
                        pad_m = np.zeros((int(x_val.shape[0]) - m_pd.shape[0], m_pd.shape[1]), dtype=bool)
                        m_pd = np.concatenate([m_pd, pad_m], axis=0)
                    if bool(m_pd.any()):
                        act_mask_pd = torch.as_tensor(m_pd, dtype=torch.bool)

                nm = nm_orig
                if nm in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm)
                orig_to_assigned[nm_orig] = nm
                base_gloss = str(pv.get("gloss") or pv.get("notes", ""))
                cand_pd = PeeledCircuit(
                    name=nm, kind="r-refine", expr=r_own, def_head="define",
                    units=list(seed_u), bridges=br_pd,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(r_own))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_pd), 4),
                    gloss=base_gloss,
                    score_exprs=[r_own],
                    draft_trig=draft_trig,
                    pred_in_expr=pred_in_ren,
                )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_pd, nm_orig=nm_orig, feats_all=feats_pd,
                        feats_val=None, mean_inj=None,
                        mean_post_draft=(mean_pd if pcfg.tier1_beat_mean_ablate else None),
                        active_mask_val=act_mask_pd, r2_va=float(r2_pd), deps=set(deps_pd),
                        unit_active_mask_val=ua_pd, pred_mask_val=pred_mask_val_t,
                        site_weighted_var_va=float(svar_pd),
                    )
                )
                continue

            ex_c: Any = None
            sv: shrdlu.StreamVal | None = None
            deps_c: set[str] = set()
            is_vec_ema = kind_pv == "vec-ema"

            if nm_orig in def_expr_by_name and (nm_orig in eval_env_t1 or _is_large_vec_ema_expr(def_expr_by_name[nm_orig][1], ckpt.orig.out)):
                _, ex_c = def_expr_by_name[nm_orig]
                refs_ex: set[str] = set()
                shrdlu_opt._collect_free_refs(ex_c, refs_ex)
                avail_nms = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                if not (refs_ex <= (avail_nms | _builtins)):
                    continue
                for r_ref_n in list(refs_ex):
                    if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                        ex_c = _rename_ref(ex_c, r_ref_n, orig_to_assigned[r_ref_n])
                deps_c = {orig_to_assigned.get(r_n, r_n) for r_n in refs_ex} - _builtins
                sv_raw = eval_env_t1.get(nm_orig)
                if isinstance(sv_raw, shrdlu.StreamVal):
                    sv = sv_raw
                if _match_vec_ema_onehot(ex_c) is not None:
                    is_vec_ema = True
            elif kind_pv in ("mlp-rule", "coop-rule"):
                # Extract condition directly from `cond_expr` -> `pv_score[1]` (`(vote cond ...)`) -> `composed_from` -> `trig`!
                pv_score_r = pv.get("score_expr") or pv.get("combine_rule") or pv.get("expr")
                cond_raw: Any = meta_pv.get("cond_expr")
                if cond_raw is None and isinstance(pv_score_r, list) and len(pv_score_r) >= 2 and pv_score_r[0] == "vote":
                    cond_raw = pv_score_r[1]
                if cond_raw is None and meta_pv.get("composed_from") is not None:
                    cond_raw = meta_pv["composed_from"]
                if cond_raw is None:
                    trig_ids = meta_pv.get("trig") or ([meta_pv["trigger_tok"]] if "trigger_tok" in meta_pv else None)
                    if trig_ids:
                        cond_raw = ledger_mod._in_set_expr(
                            "in", [int(t) for t in trig_ids],
                            use_str=use_str_p, decode_token=decode_token, encode_token=encode_token,
                        )
                if cond_raw is not None:
                    refs_c: set[str] = set()
                    shrdlu_opt._collect_free_refs(cond_raw, refs_c)
                    avail_nms = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                    if "draft" in refs_c or "top" in refs_c or not (refs_c <= (avail_nms | _builtins)):
                        continue
                    sv = ledger_mod._eval_expr_on_env(
                        ckpt.orig, cond_raw, x_cpu_full, [],
                        tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=eval_env_t1,
                    )
                    ex_c = copy.deepcopy(cond_raw)
                    for r_ref_n in list(refs_c):
                        if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                            ex_c = _rename_ref(ex_c, r_ref_n, orig_to_assigned[r_ref_n])
                    deps_c = {orig_to_assigned.get(r_n, r_n) for r_n in refs_c} - _builtins

            if ex_c is None or (sv is None and not is_vec_ema):
                continue

            is_partial_poly = (
                kind_pv in ("poly-branch", "polysemantic", "poly-split")
                or bool(meta_pv.get("partial_branch") or meta_pv.get("polysemantic"))
            )

            # Check if this is a Tier-1 token-valued or `vec-ema` circuit needing low-DOF `tok_scalar` / `tok_proj`!
            need_tok_lowdof = is_vec_ema or (
                sv is not None
                and sv.kind == "int"
                and sv.domain is not None
                and sv.domain > pcfg.max_discrete_table
            )
            if not need_tok_lowdof:
                assert sv is not None
                feats, f_kind, f_dom = _stream_to_features(sv, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex_c)
                if f_kind == "embed":
                    need_tok_lowdof = True
                elif feats.shape[-1] > f_cap_t1:
                    continue

            if need_tok_lowdof:
                # Frozen-W_E/W_U low-DOF token-valued bridges (`tok_scalar` DOF<=4, `tok_proj` deterministic W_v SVD)!
                best_mode: str | None = None
                bridges: list[SiteBridge] = []
                mean_inj_t1: dict[tuple[int, str], torch.Tensor] = {}
                r2_va_t1 = -1.0
                unit_act_va: torch.Tensor | None = None
                deltas_tr_t1: dict[tuple[int, str], np.ndarray] = {}
                svar_t1 = 1.0
                feats_for_cand: np.ndarray | None = None

                if is_vec_ema:
                    p_br, p_mi, p_r2, p_ua, p_dtr, p_svar, p_feats = _fit_t1_tok_proj_bridges(
                        seed_u, sv, ex_c, min_r2=pcfg.min_tier1_r2,
                    )
                    if p_br and p_r2 >= pcfg.min_tier1_r2:
                        best_mode = "tok_proj"
                        bridges, mean_inj_t1, r2_va_t1, unit_act_va, deltas_tr_t1, svar_t1, feats_for_cand = (
                            p_br, p_mi, p_r2, p_ua, p_dtr, p_svar, p_feats
                        )
                else:
                    assert sv is not None
                    s_br, s_mi, s_r2, s_ua, s_svar = _fit_t1_tok_scalar_bridges(
                        seed_u, sv, min_r2=pcfg.min_tier1_r2,
                    )
                    if s_br and s_r2 >= pcfg.min_tier1_r2:
                        best_mode = "tok_scalar"
                        bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1 = s_br, s_mi, s_r2, s_ua, s_svar
                    try_proj = (
                        kind_pv not in ("induction", "dup-copy")
                        or not s_br
                        or s_r2 < max(pcfg.min_tier1_r2, 0.35)
                    )
                    if try_proj:
                        p_br, p_mi, p_r2, p_ua, p_dtr, p_svar, p_feats = _fit_t1_tok_proj_bridges(
                            seed_u, sv, ex_c, min_r2=pcfg.min_tier1_r2,
                        )
                        if p_br and p_r2 >= pcfg.min_tier1_r2:
                            # Prefer ultra-low-DOF `tok_scalar` whenever within 90% of `tok_proj` R^2!
                            if best_mode is None or r2_va_t1 < 0.90 * p_r2:
                                best_mode = "tok_proj"
                                bridges, mean_inj_t1, r2_va_t1, unit_act_va, deltas_tr_t1, svar_t1, feats_for_cand = (
                                    p_br, p_mi, p_r2, p_ua, p_dtr, p_svar, p_feats
                                )

                if best_mode is None or not bridges:
                    tier1_rejected_r2 += 1
                    continue

                act_mask_va: torch.Tensor | None = None
                if pcfg.tier1_beat_mean_ablate and sv is not None and sv.is_none is not None:
                    m_np = ~sv.is_none[vs:].detach().cpu().numpy()
                    if ckpt.orig.readout == "last" and m_np.ndim == 2 and m_np.shape[1] > 1:
                        m_np = m_np[:, -1:]
                    if use_guard and int(x_val.shape[0]) > m_np.shape[0]:
                        pad_m = np.zeros((int(x_val.shape[0]) - m_np.shape[0], m_np.shape[1]), dtype=bool)
                        m_np = np.concatenate([m_np, pad_m], axis=0)
                    if bool(m_np.any()):
                        act_mask_va = torch.as_tensor(m_np, dtype=torch.bool)

                nm = nm_orig
                if nm in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm)
                orig_to_assigned[nm_orig] = nm
                if sv is not None:
                    eval_env_t1[nm] = sv

                cand_scores: list[Any] = []
                pv_score = pv.get("score_expr") or pv.get("combine_rule")
                if _is_v4_score_expr(pv_score):
                    cand_scores.append(_rename_ref(pv_score, nm_orig, nm))
                else:
                    for r_ref in rules_by_ref.get(nm_orig, ()):
                        cand_scores.append(_rename_ref(r_ref, nm_orig, nm))

                base_gloss = str(pv.get("gloss") or pv.get("notes", ""))
                cand_tok = PeeledCircuit(
                    name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                    units=list(seed_u), bridges=bridges,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_va_t1), 4),
                    gloss=base_gloss,
                    score_exprs=cand_scores,
                )
                sv_val_tok: shrdlu.StreamVal | None = None
                if sv is not None and not use_guard:
                    sv_val_tok = shrdlu.StreamVal(
                        data=sv.data[vs:],
                        kind=sv.kind,
                        domain=sv.domain,
                        is_none=(sv.is_none[vs:] if sv.is_none is not None else None),
                    )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_tok, nm_orig=nm_orig,
                        feats_all=feats_for_cand,
                        feats_val=(feats_for_cand[vs:] if (feats_for_cand is not None and not use_guard) else None),
                        mean_inj=(mean_inj_t1 if pcfg.tier1_beat_mean_ablate else None),
                        active_mask_val=act_mask_va, r2_va=float(r2_va_t1), deps=set(deps_c),
                        unit_active_mask_val=unit_act_va, is_partial_branch=is_partial_poly,
                        site_deltas_tr=deltas_tr_t1, sv_val=sv_val_tok, sv_all=sv,
                        site_weighted_var_va=float(svar_t1),
                    )
                )
                continue

            # Fit seed bridge first; skip redundant recruitment when `decompile.py` already recruited
            # or when seed units fail `min_tier1_r2`!
            already_recruited = bool(pv.get("recruited") or meta_pv.get("recruited"))
            ov_mlp_u = list(seed_u)
            seed_br, seed_mi, seed_r2, seed_ua, seed_dtr, seed_svar = _fit_t1_bridges(
                seed_u, feats, f_kind, f_dom, min_r2=pcfg.min_tier1_r2,
            )
            if not seed_br or seed_r2 < pcfg.min_tier1_r2:
                tier1_rejected_r2 += 1
                continue

            bridges, mean_inj_t1, r2_va_t1, unit_act_va, deltas_tr_t1, svar_t1 = (
                seed_br, seed_mi, seed_r2, seed_ua, seed_dtr, seed_svar
            )
            recruited_extra = False
            seed_fb_tuple: tuple[
                list[SiteBridge],
                dict[tuple[int, str], torch.Tensor],
                float,
                torch.Tensor | None,
                dict[tuple[int, str], np.ndarray],
                float,
            ] | None = None

            if not already_recruited and can_recruit and len(seed_u) < pcfg.max_ensemble_units:
                layer_counts: dict[int, int] = {}
                for u_s in seed_u:
                    st_s = _unit_site(u_s)
                    if st_s is not None:
                        layer_counts[st_s[0]] = layer_counts.get(st_s[0], 0) + 1
                if layer_counts:
                    l_c = max(layer_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                    seed_lc = [u_s for u_s in seed_u if (st_s := _unit_site(u_s)) is not None and st_s[0] == l_c]
                    Tq_lc = 1 if (ckpt.orig.readout == "last" and l_c == ckpt.orig.n_layers - 1) else T
                    feats_lc = feats[:, -1:] if (Tq_lc == 1 and feats.shape[1] > 1) else feats
                    if l_c not in recruit_caches and hasattr(dec_mod, "build_layer_recruit_cache"):
                        recruit_caches[l_c] = lifters_mod.build_layer_recruit_cache(
                            ckpt.remainder, hyb_t1, l_c, vs, device=dev,
                        )
                    rec_raw = lifters_mod.recruit_units_for_features(
                        ckpt.remainder,
                        hyb_t1,
                        l_c,
                        feats_lc[:vs],
                        feats_lc[vs:],
                        vs,
                        seed_lc,
                        peeled_init,
                        min_r2_tr=pcfg.recruit_min_r2_tr,
                        min_r2_va=pcfg.recruit_min_r2_va,
                        max_units=pcfg.max_ensemble_units,
                        device=dev,
                        layer_cache=recruit_caches.get(l_c),
                    )
                    seen_ru = set(ov_mlp_u)
                    for ru in rec_raw:
                        ru_s = str(ru).rstrip("+-")
                        st_r = _unit_site(ru_s)
                        if st_r is None or ru_s in seen_ru or ru_s in peeled_init:
                            continue
                        if layer_range is not None and not (layer_range[0] <= st_r[0] < layer_range[1]):
                            continue
                        ov_mlp_u.append(ru_s)
                        seen_ru.add(ru_s)
                        if len(ov_mlp_u) >= pcfg.max_ensemble_units:
                            break
                    if len(ov_mlp_u) > len(seed_u):
                        rec_br, rec_mi, rec_r2, rec_ua, rec_dtr, rec_svar = _fit_t1_bridges(
                            ov_mlp_u, feats, f_kind, f_dom, min_r2=pcfg.min_tier1_r2,
                        )
                        if rec_br and rec_r2 >= pcfg.min_tier1_r2:
                            recruited_extra = True
                            bridges, mean_inj_t1, r2_va_t1, unit_act_va, deltas_tr_t1, svar_t1 = (
                                rec_br, rec_mi, rec_r2, rec_ua, rec_dtr, rec_svar
                            )
                            seed_fb_tuple = (seed_br, seed_mi, seed_r2, seed_ua, seed_dtr, seed_svar)
                        else:
                            ov_mlp_u = list(seed_u)

            # Active positions on held-out split (where this symbolic predicate/feature actually fires)
            act_mask_va: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                f_va_0 = feats[vs:]
                if f_va_0.shape[-1] == 1:
                    f0 = f_va_0[..., 0]
                    med0 = float(np.median(f0))
                    m_np = np.abs(f0 - med0) > 0.25 * max(float(np.std(f0)), 1e-3)
                else:
                    mu_f = f_va_0.mean(axis=(0, 1), keepdims=True)
                    m_np = np.linalg.norm(f_va_0 - mu_f, axis=-1) > 0.25
                if ckpt.orig.readout == "last" and m_np.ndim == 2 and m_np.shape[1] > 1:
                    m_np = m_np[:, -1:]
                if use_guard and int(x_val.shape[0]) > m_np.shape[0]:
                    pad_m = np.zeros((int(x_val.shape[0]) - m_np.shape[0], m_np.shape[1]), dtype=bool)
                    m_np = np.concatenate([m_np, pad_m], axis=0)
                if bool(m_np.any()):
                    act_mask_va = torch.as_tensor(m_np, dtype=torch.bool)

            nm = nm_orig
            if nm in assigned_nms:
                idx_n = 2
                while f"{nm_orig}-r{idx_n}" in assigned_nms:
                    idx_n += 1
                nm = f"{nm_orig}-r{idx_n}"
            assigned_nms.add(nm)
            orig_to_assigned[nm_orig] = nm
            if sv is not None:
                eval_env_t1[nm] = sv

            # Bind v4 score expressions strictly to THIS `PeeledCircuit` so rejected circuits
            # never leak orphan rules and multi-sweep peeling never emits duplicate rules!
            cand_scores = []
            pv_score = pv.get("score_expr") or pv.get("combine_rule")
            if _is_v4_score_expr(pv_score):
                r_own = _rename_ref(pv_score, nm_orig, nm)
                cand_scores.append(r_own)
            else:
                for r_ref in rules_by_ref.get(nm_orig, ()):
                    cand_scores.append(_rename_ref(r_ref, nm_orig, nm))

            base_gloss = str(pv.get("gloss") or pv.get("notes", ""))
            cand = PeeledCircuit(
                name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                units=ov_mlp_u, bridges=bridges,
                bank_dof=(_units_dof(ckpt.remainder, ov_mlp_u) if recruited_extra else int(pv.get("bank_dof", _units_dof(ckpt.remainder, ov_mlp_u)))),
                expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                round_added=ckpt.round_idx + 1, source="mechanistic",
                local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                ctrl_kl=float(pv.get("control_kl") or 0.0),
                subspace_r2=round(float(r2_va_t1), 4),
                gloss=base_gloss,
                score_exprs=cand_scores,
            )
            fb_item: _Tier1Candidate | None = None
            if seed_fb_tuple is not None:
                fb_br, fb_mi, fb_r2, fb_ua, fb_dtr, fb_svar = seed_fb_tuple
                fb_cand = PeeledCircuit(
                    name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                    units=list(seed_u), bridges=fb_br,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(fb_r2), 4),
                    gloss=base_gloss,
                    score_exprs=cand_scores,
                )
                fb_item = _Tier1Candidate(
                    cand=fb_cand, nm_orig=nm_orig, feats_all=feats,
                    feats_val=(feats[vs:] if not use_guard else None),
                    mean_inj=(fb_mi if pcfg.tier1_beat_mean_ablate else None),
                    active_mask_val=act_mask_va, r2_va=float(fb_r2), deps=set(deps_c),
                    unit_active_mask_val=fb_ua, is_partial_branch=is_partial_poly,
                    site_deltas_tr=fb_dtr, site_weighted_var_va=float(fb_svar),
                )
            raw_t1_cands.append(
                _Tier1Candidate(
                    cand=cand, nm_orig=nm_orig, feats_all=feats,
                    feats_val=(feats[vs:] if not use_guard else None),
                    mean_inj=(mean_inj_t1 if pcfg.tier1_beat_mean_ablate else None),
                    active_mask_val=act_mask_va, r2_va=float(r2_va_t1), deps=set(deps_c),
                    unit_active_mask_val=unit_act_va, is_partial_branch=is_partial_poly,
                    site_deltas_tr=deltas_tr_t1, site_weighted_var_va=float(svar_t1),
                    seed_fallback=fb_item,
                )
            )

        def _knapsack_sort_key(it: _Tier1Candidate) -> tuple[float, float, float]:
            num = float(len(it.cand.units)) * (float(it.r2_va) ** 2)
            den = max(1e-6, max(1e-6, 1.0 - float(it.r2_va)) * max(1e-8, float(it.site_weighted_var_va)))
            return (-(num / den), -num, -float(it.r2_va))

        # Greedy unit-disjoint selection sorted by KL-efficiency knapsack priority!
        raw_t1_cands.sort(key=_knapsack_sort_key)
        disjoint_sel: list[_Tier1Candidate] = []
        selected_units: set[str] = set()
        for it in raw_t1_cands:
            u_set = set(it.cand.units)
            chosen_it: _Tier1Candidate | None = None
            if not (u_set & selected_units):
                chosen_it = it
            elif it.seed_fallback is not None and not (set(it.seed_fallback.cand.units) & selected_units):
                trimmed_u = [u for u in it.cand.units if u not in selected_units]
                if len(trimmed_u) > len(it.seed_fallback.cand.units) and it.feats_all is not None:
                    f_kind_t = it.cand.bridges[0].feat_kind if it.cand.bridges else "scalar"
                    f_dom_t = it.cand.bridges[0].domain if it.cand.bridges else None
                    if f_kind_t not in ("tok_scalar", "tok_proj"):
                        tr_br, tr_mi, tr_r2, tr_ua, tr_dtr, tr_svar = _fit_t1_bridges(
                            trimmed_u, it.feats_all, f_kind_t, f_dom_t, min_r2=pcfg.min_tier1_r2,
                        )
                    else:
                        tr_br, tr_r2 = [], 0.0
                        tr_mi, tr_ua, tr_dtr, tr_svar = {}, None, {}, 1.0
                    if tr_br and tr_r2 >= pcfg.min_tier1_r2:
                        tr_cand = copy.copy(it.cand)
                        tr_cand.units = trimmed_u
                        tr_cand.bridges = tr_br
                        tr_cand.bank_dof = _units_dof(ckpt.remainder, trimmed_u)
                        tr_cand.subspace_r2 = round(float(tr_r2), 4)
                        chosen_it = _Tier1Candidate(
                            cand=tr_cand, nm_orig=it.nm_orig, feats_all=it.feats_all,
                            feats_val=it.feats_val,
                            mean_inj=(tr_mi if pcfg.tier1_beat_mean_ablate else None),
                            active_mask_val=it.active_mask_val, r2_va=float(tr_r2),
                            deps=set(it.deps), unit_active_mask_val=tr_ua,
                            is_partial_branch=it.is_partial_branch,
                            site_deltas_tr=tr_dtr, site_weighted_var_va=float(tr_svar),
                            seed_fallback=it.seed_fallback,
                        )
                    else:
                        chosen_it = it.seed_fallback
                else:
                    chosen_it = it.seed_fallback
            if chosen_it is not None:
                disjoint_sel.append(chosen_it)
                selected_units.update(chosen_it.cand.units)

        # Priority-preserving topological order so intra-pass expression references always commit parents first!
        base_committed_nms = {c.name for c in ckpt.circuits}
        rem_pool = list(disjoint_sel)
        while True:
            live_nms = base_committed_nms | {it.cand.name for it in rem_pool}
            nxt_pool = [it for it in rem_pool if it.deps <= live_nms]
            if len(nxt_pool) == len(rem_pool):
                break
            rem_pool = nxt_pool
        ordered_t1: list[_Tier1Candidate] = []
        sat_nms = set(base_committed_nms)
        rem_pool.sort(key=_knapsack_sort_key)
        while rem_pool:
            pick_i: int | None = None
            for idx_p, it in enumerate(rem_pool):
                if it.deps <= sat_nms:
                    pick_i = idx_p
                    break
            if pick_i is None:
                break
            chosen_o = rem_pool.pop(pick_i)
            ordered_t1.append(chosen_o)
            sat_nms.add(chosen_o.cand.name)

        # Snapshot pre-step site bridges ONLY for sites touched by `ordered_t1` so `_recalibrate_site_bridges`
        # NEVER wipes out pre-band merged weights while avoiding copying all 3,000 circuits every band!
        pre_step_site_bridges: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray]] = {}
        if pcfg.recalibrate_site_bridges and ordered_t1:
            t1_sites: set[tuple[int, str]] = set()
            for it_o in ordered_t1:
                if not _is_post_draft(it_o.cand):
                    for br_o in it_o.cand.bridges:
                        if br_o.feat_kind != "tok_scalar":
                            t1_sites.add((br_o.layer, br_o.sublayer))
                if it_o.seed_fallback is not None and not _is_post_draft(it_o.seed_fallback.cand):
                    for br_o in it_o.seed_fallback.cand.bridges:
                        if br_o.feat_kind != "tok_scalar":
                            t1_sites.add((br_o.layer, br_o.sublayer))
            if t1_sites:
                for c_pre in ckpt.circuits:
                    if _is_post_draft(c_pre):
                        continue
                    for br_pre in c_pre.bridges:
                        if br_pre.feat_kind != "tok_scalar" and (br_pre.layer, br_pre.sublayer) in t1_sites:
                            pre_step_site_bridges[(id(c_pre), br_pre.layer, br_pre.sublayer)] = (
                                br_pre.W.copy(), br_pre.b.copy(),
                            )

        # Batched disjoint-circuit commit with diagnostic filtering & adaptive batch size!
        b_state = _CommitBatchState(
            cur_kl=cur_kl,
            cur_tail_kl=cur_tail_kl,
            last_hyb_ref_kl=cur_kl,
            last_commit_fid=last_commit_fid,
            hyb_logits_val_cur=hyb_logits_val_cur,
            hyb_hidden_val_cur=hyb_hidden_val_cur,
            hyb_lse_val_cur=hyb_lse_val_cur,
            hyb_ent_val_cur=hyb_ent_val_cur,
            hyb_expw_val_cur=hyb_expw_val_cur,
            hyb_ref_stale=False,
            band_dirty_layer=None,
            used_nms=used_nms,
            committed=committed,
            pre_step_site_bridges=pre_step_site_bridges,
        )
        base_batch_cap = max(1, int(pcfg.commit_batch_size))
        committed_now = {c.name for c in ckpt.circuits}
        consec_rejects = 0
        idx_o = 0
        while idx_o < len(ordered_t1) and len(b_state.committed) < pcfg.max_commits_per_step:
            if ckpt.orig.out > 1 and (pcfg.max_cum_kl - b_state.cur_kl) < 1e-6:
                break
            if (
                ckpt.orig.out > 1
                and (pcfg.max_cum_kl - b_state.cur_kl) < max(1e-6, 0.015 * pcfg.max_cum_kl)
                and consec_rejects >= 8
            ):
                break
            if base_batch_cap <= 1:
                batch_cap = 1
            elif b_state.ema_accept > 0.75:
                batch_cap = max(base_batch_cap, 16)
            elif b_state.ema_accept >= 0.50:
                batch_cap = min(base_batch_cap, 8)
            elif b_state.ema_accept >= 0.30:
                batch_cap = min(base_batch_cap, 4)
            else:
                batch_cap = 1
            if batch_cap == 1 and b_state.ema_accept < 0.15 and consec_rejects >= 24:
                break
            rem_budget = pcfg.max_commits_per_step - len(b_state.committed)
            lim_b = min(batch_cap, rem_budget)
            chunk_b: list[_Tier1Candidate] = []
            chunk_nms: set[str] = set()
            while idx_o < len(ordered_t1) and len(chunk_b) < lim_b:
                it_o = ordered_t1[idx_o]
                if b_state.name_redirects:
                    if it_o.deps & b_state.name_redirects.keys():
                        it_o.cand.expr = shrdlu_opt._rename_expr(it_o.cand.expr, b_state.name_redirects)
                        if it_o.cand.pred_in_expr is not None:
                            it_o.cand.pred_in_expr = shrdlu_opt._rename_expr(
                                it_o.cand.pred_in_expr, b_state.name_redirects
                            )
                        if it_o.seed_fallback is not None:
                            it_o.seed_fallback.cand.expr = shrdlu_opt._rename_expr(
                                it_o.seed_fallback.cand.expr, b_state.name_redirects
                            )
                        it_o.deps = {b_state.name_redirects.get(d_n, d_n) for d_n in it_o.deps}
                    if it_o.cand.score_exprs:
                        it_o.cand.score_exprs = [
                            shrdlu_opt._rename_expr(se, b_state.name_redirects) for se in it_o.cand.score_exprs
                        ]
                    if it_o.seed_fallback is not None and it_o.seed_fallback.cand.score_exprs:
                        it_o.seed_fallback.cand.score_exprs = [
                            shrdlu_opt._rename_expr(se, b_state.name_redirects)
                            for se in it_o.seed_fallback.cand.score_exprs
                        ]
                if it_o.deps & chunk_nms:
                    break
                if not (it_o.deps <= committed_now):
                    idx_o += 1
                    continue
                chunk_b.append(it_o)
                chunk_nms.add(it_o.cand.name)
                idx_o += 1
            if not chunk_b:
                break
            prev_t1_c = b_state.t1_committed
            prev_rej = b_state.rejected_mean_ablate + b_state.rejected_budget
            prev_n_comm = len(b_state.committed)
            _commit_circuits_batched(
                ckpt, chunk_b, b_state, x_val, orig_logits_val, pcfg,
                use_guard=use_guard, use_hidden_kl=use_hidden_kl,
                pos_mask_val=pm_val, prepared_rem=prep_rem,
                orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                base_val_segments=cur_val_segs, ensure_ev_val_env=_ensure_ev_val_env,
                cache=cache, encode_token=encode_token, device=dev, dtype=dt,
                vs_tr=vs,
            )
            if b_state.t1_committed > prev_t1_c:
                consec_rejects = 0
                committed_now.update(b_state.committed[prev_n_comm:])
            else:
                consec_rejects += max(1, (b_state.rejected_mean_ablate + b_state.rejected_budget) - prev_rej)

        cur_kl = b_state.cur_kl
        cur_tail_kl = b_state.cur_tail_kl
        last_commit_fid = b_state.last_commit_fid
        hyb_logits_val_cur = b_state.hyb_logits_val_cur
        hyb_hidden_val_cur = b_state.hyb_hidden_val_cur
        hyb_lse_val_cur = b_state.hyb_lse_val_cur
        hyb_ent_val_cur = b_state.hyb_ent_val_cur
        hyb_expw_val_cur = b_state.hyb_expw_val_cur
        t1_committed = b_state.t1_committed
        tier1_rejected_mean_ablate += b_state.rejected_mean_ablate
        tier1_rejected_budget += b_state.rejected_budget

        # End-of-band per-site joint bridge recalibration strictly on [:vs] (kept iff held-out KL strictly improves!)
        if pcfg.recalibrate_site_bridges and b_state.site_commit_records:
            cur_tail_r = last_commit_fid[1] if last_commit_fid is not None else cur_tail_kl
            cur_r2_r = last_commit_fid[2] if last_commit_fid is not None else None
            n_rec, rec_kl, rec_tail, rec_r2 = _recalibrate_site_bridges(
                ckpt, b_state.site_commit_records, x_val,
                orig_logits_val=orig_logits_val, orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                cur_kl=cur_kl, cur_tail_kl=cur_tail_r, cur_r2=cur_r2_r,
                pcfg=pcfg, pos_mask_val=pm_val, prepared_rem=prep_rem,
                site_metrics=cache.site_metric_cache,
                pre_step_site_bridges=b_state.pre_step_site_bridges,
                encode_token=encode_token, device=dev, dtype=dt,
            )
            if n_rec > 0:
                recalibrated_sites += n_rec
                cur_kl = rec_kl
                if rec_tail is not None:
                    cur_tail_kl = rec_tail
                last_commit_fid = (
                    rec_kl,
                    rec_tail if rec_tail is not None else (cur_tail_r or 0.0),
                    rec_r2,
                )

        # Invalidate cached full hybrid runs ONCE after the Tier-1 loop finishes if anything committed!
        if t1_committed > 0:
            cache.cached_hyb_run = None
            cache.hyb_guard_run = None
            cache.hyb_guard_logits = None
            cur_val_segs = None

    # --- Tier 2: Residual RelP Hotspot Discovery + Bounded Circuit-Aware Search ---
    if (
        pcfg.use_search
        and ckpt.remainder_units > 0
        and len(committed) < pcfg.max_commits_per_step
        and (ckpt.orig.out == 1 or (pcfg.max_cum_kl - cur_kl) >= 1e-4)
    ):
        (
            hyb_cached, hyb_logits_val_cur, hyb_hidden_val_cur,
            hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
        ) = _ensure_hyb_runs()
        env_cached_dict, inject_t2 = ckpt._get_cached_env_and_inject(
            x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token, need_env=True,
        )
        ev_cached = shrdlu.EvalResult(
            value=next(iter(env_cached_dict.values())) if env_cached_dict else shrdlu.StreamVal(torch.zeros((B, T)), "real"),
            preds=torch.zeros((B, T), dtype=torch.int64),
            env=env_cached_dict,
            has_holes=False,
        )
        relp_sc_t2, ug_ed_t2, _ = _ensure_relp(ckpt.remainder, inject_resid=inject_t2 or None)
        hotspots, _ = find_hotspots(
            ckpt, x[:vs], cfg=pcfg, hyb_run_tr=hyb_cached,
            pos_mask=(None if pos_mask is None else pos_mask[:vs]),
            layer_range=layer_range,
            relp_scores=relp_sc_t2, ug_edges=ug_ed_t2,
            inject_resid=inject_t2 or None,
            device=dev, dtype=dt,
        )
        n_loc = B - vs
        orig_loc = orig_logits_val[:n_loc] if (use_guard and orig_logits_val is not None) else orig_logits_val
        orig_lse_loc = orig_lse_val[:n_loc] if (use_guard and orig_lse_val is not None) else orig_lse_val
        orig_ent_loc = orig_ent_val[:n_loc] if (use_guard and orig_ent_val is not None) else orig_ent_val
        orig_expw_loc = orig_expw_val[:n_loc] if (use_guard and orig_expw_val is not None) else orig_expw_val
        if use_guard:
            if use_hidden_kl:
                assert orig_ent_loc is not None and orig_expw_loc is not None
                cur_cum_kl_loc, cur_cum_tkl_loc = _kl_tail_hidden(
                    orig_ent_loc, orig_expw_loc, hyb_cached.logits[vs:], prep_rem.reads,
                    None if pos_mask is None else pos_mask[vs:],
                )
            else:
                assert orig_loc is not None
                cur_cum_kl_loc, cur_cum_tkl_loc = _kl_tail(
                    orig_loc, hyb_cached.logits[vs:], None if pos_mask is None else pos_mask[vs:],
                    base_lse=orig_lse_loc,
                )
        else:
            cur_cum_kl_loc = cur_kl
            cur_cum_tkl_loc = cur_tail_kl
        hyb_lse_loc = hyb_lse_val_cur[:n_loc] if (use_guard and hyb_lse_val_cur is not None) else hyb_lse_val_cur
        hyb_ent_loc = hyb_ent_val_cur[:n_loc] if (use_guard and hyb_ent_val_cur is not None) else hyb_ent_val_cur
        hyb_expw_loc = hyb_expw_val_cur[:n_loc] if (use_guard and hyb_expw_val_cur is not None) else hyb_expw_val_cur

        for hs in hotspots:
            if len(committed) >= pcfg.max_commits_per_step or (ckpt.orig.out > 1 and (pcfg.max_cum_kl - cur_kl) < 1e-4):
                break
            peeled_now = ckpt.peeled_units
            if any(u in peeled_now for u in hs.units):
                continue
            hs_key = frozenset(hs.units)
            if hs_key in cache.failed_unit_sets:
                continue
            s_met: dict[str, Any] = {}
            cand = bounded_circuit_search(
                ckpt, hs, x, cfg=pcfg, hyb_run=hyb_cached, base_ev=ev_cached,
                prepared_rem=prep_rem, prepared_orig=prep_orig,
                orig_logits_val=orig_loc, orig_lse_val=orig_lse_loc,
                orig_ent_val=orig_ent_loc, orig_expw_val=orig_expw_loc,
                hyb_lse_val=hyb_lse_loc,
                hyb_ent_val=hyb_ent_loc, hyb_expw_val=hyb_expw_loc,
                cur_cum_kl=cur_cum_kl_loc, cur_cum_tail_kl=cur_cum_tkl_loc,
                base_val_segments=[(0, n_loc, hyb_cached, vs, B)],
                site_metric=_get_site_metric(hs.layer, hs.sublayer),
                pos_mask=pos_mask,
                decode_token=decode_token, encode_token=encode_token, device=dev, dtype=dt,
                _out_metrics=s_met,
            )
            if cand is None:
                cache.failed_unit_sets.add(hs_key)
                continue

            if not use_guard and "cum_kl" in s_met:
                # `bounded_circuit_search` ALREADY verified `cum_ok` on exact `x[vs:] == x_val`!
                touched_t2 = _zero_units_inplace(ckpt.remainder, cand.units)
                ckpt.invalidate_remainder_units()
                _refresh_prep_rem_layers(prep_rem, ckpt.remainder, cand.units, touched_t2)
                target_t2, _ = ckpt.commit_circuit(cand)
                committed_nm = target_t2.name
                cur_kl = float(s_met["cum_kl"])
                cur_tail_kl = float(s_met["cum_tail_kl"])
                last_commit_fid = (
                    cur_kl,
                    cur_tail_kl,
                    (float(s_met["cum_r2"]) if "cum_r2" in s_met else None),
                )
                ok = True
            else:
                ev_v_env = _ensure_ev_val_env()
                c_met2: dict[str, Any] = {}
                ok, cur_kl, cur_tail_kl, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    pos_mask_val=pm_val, prepared_rem=prep_rem, ev_val_env=ev_v_env,
                    orig_lse_val=orig_lse_val,
                    orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                    base_val_segments=cur_val_segs,
                    encode_token=encode_token, device=dev, dtype=dt,
                    cur_cum_kl=cur_kl, cur_cum_tail_kl=cur_tail_kl,
                    _out_metrics=c_met2,
                )
                committed_nm = str(c_met2.get("committed_name", cand.name))
                if ok:
                    cache.ev_val_n_circuits = len(ckpt.circuits)
                    last_commit_fid = (
                        float(c_met2["cum_kl"]),
                        float(c_met2["cum_tail_kl"]),
                        (float(c_met2["cum_r2"]) if "cum_r2" in c_met2 else None),
                    )
            if ok:
                committed.append(committed_nm)
                cache.cached_hyb_run = None
                cache.hyb_guard_run = None
                cache.hyb_guard_logits = None
                cache.failed_unit_sets.clear()
                if len(committed) < pcfg.max_commits_per_step and (ckpt.orig.out == 1 or (pcfg.max_cum_kl - cur_kl) >= 1e-4):
                    (
                        hyb_cached, hyb_logits_val_cur, hyb_hidden_val_cur,
                        hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
                    ) = _ensure_hyb_runs()
                    env_cached_dict, _ = ckpt._get_cached_env_and_inject(
                        x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token, need_env=True,
                    )
                    ev_cached = shrdlu.EvalResult(
                        value=next(iter(env_cached_dict.values())) if env_cached_dict else shrdlu.StreamVal(torch.zeros((B, T)), "real"),
                        preds=torch.zeros((B, T), dtype=torch.int64),
                        env=env_cached_dict,
                        has_holes=False,
                    )
                    if use_guard:
                        if use_hidden_kl:
                            assert orig_ent_loc is not None and orig_expw_loc is not None
                            cur_cum_kl_loc, cur_cum_tkl_loc = _kl_tail_hidden(
                                orig_ent_loc, orig_expw_loc, hyb_cached.logits[vs:], prep_rem.reads,
                                None if pos_mask is None else pos_mask[vs:],
                            )
                        else:
                            assert orig_loc is not None
                            cur_cum_kl_loc, cur_cum_tkl_loc = _kl_tail(
                                orig_loc, hyb_cached.logits[vs:], None if pos_mask is None else pos_mask[vs:],
                                base_lse=orig_lse_loc,
                            )
                    else:
                        cur_cum_kl_loc = cur_kl
                        cur_cum_tkl_loc = cur_tail_kl
                    hyb_lse_loc = hyb_lse_val_cur[:n_loc] if (use_guard and hyb_lse_val_cur is not None) else hyb_lse_val_cur
                    hyb_ent_loc = hyb_ent_val_cur[:n_loc] if (use_guard and hyb_ent_val_cur is not None) else hyb_ent_val_cur
                    hyb_expw_loc = hyb_expw_val_cur[:n_loc] if (use_guard and hyb_expw_val_cur is not None) else hyb_expw_val_cur
            else:
                cache.failed_unit_sets.add(hs_key)

    ckpt.round_idx += 1
    if committed:
        cache.cached_relp = None
        if last_commit_fid is not None:
            mkl_f, tkl_f, r2_f = last_commit_fid
            rec = {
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
                "cum_kl": round(mkl_f, 5),
                "cum_tail_kl": round(tkl_f, 5),
                "program_dof": int(sum(int(c.expr_dof) for c in ckpt.circuits)),
            }
            if r2_f is not None:
                rec["cum_r2"] = round(r2_f, 4)
        else:
            rec = ckpt.eval_cumulative_fidelity(
                x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
                orig_ent=orig_ent_val, orig_expw=orig_expw_val,
                pos_mask=pm_val, device=dev, dtype=dt,
                prepared_rem=prep_rem, prepared_orig=prep_orig,
                encode_token=encode_token, chunk_size=pcfg.chunk_size,
                compute_program_dof=False,
            )
        cache.cur_fid = dict(rec)
    else:
        rec = dict(cur_fid)
        rec["round"] = ckpt.round_idx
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
        cache.cur_fid = dict(rec)
    rec["committed"] = committed
    rec["layer_range"] = list(layer_range) if layer_range is not None else None
    rec["tier1_rejected_r2"] = tier1_rejected_r2
    rec["tier1_rejected_mean_ablate"] = tier1_rejected_mean_ablate
    rec["tier1_rejected_budget"] = tier1_rejected_budget
    rec["recalibrated_sites"] = recalibrated_sites
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec
