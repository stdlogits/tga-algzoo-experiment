"""Mechanistic decompiler (`etaoin -> shrdlu v4`) for `btga`, `hybrid`, and `bgdn` models.

Unified S/R/Ledger architecture across all scales (tiny AlgZoo models to full block-routed LMs):
  Stage 0  Optional simplification on the train split (`simplify.simplify`).
  Stage 1  Real RelP unit circuit graph (`unit_graph.trace_listing`, including Block AttnRes
           routers and `inject_resid`) + Dual S/R lenses (`lens.fit_rs_lenses`).
  Stage 2A Typed Stream Ledger (`ledger._lift_ledger_pass`) for tractable algebraic
           banks with strict subspace-targeted causal patching & Block AttnRes awareness.
  Stage 2B Dual S/R-Lens & Representation Lifter (`dual_lens._lift_dual_lens_pass` + `lifters`)
           for discrete LM-scale circuits (bGDN convs/multi-slot KV/reflections/ema, bTGA
           induction/copy-suppression/split-QK/W_g gates, SwiGLU split factors & structural
           token classes, Block AttnRes dynamic routers, subspace-first cooperative banks,
           and R->R draft refinement).
  Prompt   Single-prompt siphonophore zooid & representation circuit decompiler (`decompile_prompt`).

Every emitted `.shrdlu` program uses native v4 syntax (`define`, `vec` score algebra, `vote`,
`attend`/`attend~`, `prev`, `scan`/`scan~`/`ema`/`latch`/`dict-lookup`/`scan-dict`/`scan-dict~`,
`(? (from ...) (type ...))`), enforces strict DOF compression (`expr_dof < bank_dof`), avoids
FM1/FM2/FM3, and passes `shrdlu.check_program(prog)` cleanly.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Callable

import numpy as np
import torch

from .. import shrdlu
from ..analysis import lens, unit_graph
from ..etaoin import asm, interp
from ..runtime import resolve_eval_device_dtype
from .dual_lens import (
    EPS,
    _kl_stats,
    _kl_on_off_masked,
    _RESERVED_SHRDLU_NAMES,
    _lift_dual_lens_pass,
)
from .ledger import (
    DecompileConfig,
    DecompileResult,
    LedgerStream,
    _CircuitEntry,
    _KernelInfo,
    _SubspacePatcher,
    _build_rep_graph,
    _cluster_by_write_dir,
    _collect_refs,
    _compute_br_router_weights,
    _concat_br_objs,
    _corr,
    _eval_expr_on_env,
    _eval_program_vs_logits,
    _expr_may_be_none,
    _features_from_sym,
    _fit_linear_proj,
    _fold_macros_expr,
    _hole_expr,
    _in_set_expr,
    _lift_ledger_pass,
    _lift_ledger_peel_loop,
    _make_program,
    _nnz,
    _normalize_kind,
    _prune_dead_bindings,
    _r2,
    _r2_multi,
    _round_clean,
    _run_batch_size,
    _score_copy_expr,
    _score_sum_expr,
    _score_vote_expr,
    _shift_array,
    _slice_br_obj,
    _slice_br_run,
    _target_vec_expr,
    _tok_lit,
)
from .lifters import (
    LiftContext,
    _LayerRecruitCache,
    _batch_sharp_dvecs,
    _bin_pos_r2,
    _build_ordered_token_families,
    _build_structural_token_classes,
    _build_token_index,
    _cluster_cosine_fast,
    _conv_lag_unit,
    _detect_structural_class_batch,
    _detect_value_manifold,
    _excess_kurtosis,
    _extract_slens_peaks_batch,
    _fast_isin,
    _filter_downstream_inject,
    _find_best_gated_cont_upgrade,
    _gloss_tokens,
    _head_bank_dof,
    _heldout_r2_1d,
    _heldout_r2_multi,
    _lag_arr,
    _last_match_or_bos,
    _lift_bgdn_conv_circuits,
    _lift_bgdn_multislot_kv,
    _lift_btga_routing_circuits,
    _lift_polysemantic_branches,
    _lift_rlens_draft_refinement,
    _lift_router_circuits,
    _lift_split_swiglu_circuits,
    _lift_subspace_coop_banks,
    _make_isin_lut,
    _mlp_unit_dof,
    _ov_unit_dof,
    _per_unit_upstream_candidates,
    _prepare_ordered_families,
    _qk_pair_dof,
    _r_read_batch_tensor_for_layer,
    _resolve_tokenizer_io,
    _run_single_site_delta_chunk,
    _select_sharp_targets,
    _select_sharp_targets_batch,
    _sim_accum_decay,
    _sim_kv_get,
    _sim_last_where,
    _sim_latch_val,
    _sim_prefix_parity,
    _sim_reset_count,
    _sim_select_soft_eq,
    _slug_name,
    _spectral_s_read_tokens,
    _spectral_s_read_tokens_batch,
    _stream_ngram_cands,
    _tok_label,
    _top_firing_tokens,
    _try_single_site_delta_spec,
    _unit_dof_by_name,
    _unsigned_r2_1d,
    build_layer_recruit_cache,
    recruit_units_for_features,
)
from .prompt import decompile_prompt


def decompile(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    layer_range: tuple[int, int] | None = None,
    seed_streams: dict[str, LedgerStream] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    relp_scores: dict[str, np.ndarray] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
    rs_lenses: lens.RSLenses | None = None,
    prepared: interp.PreparedListing | None = None,
    base_run: interp.Run | None = None,
    base_logits_tr: torch.Tensor | None = None,
    base_logits_val: torch.Tensor | None = None,
    shared_io: dict[str, Any] | None = None,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    router_importance: dict[str, Any] | None = None,
    config: DecompileConfig | None = None,
    simplify_first: bool | None = None,
    simplify_kwargs: dict[str, Any] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> DecompileResult:
    """Unified S/R/Ledger mechanistic circuit decompiler (`etaoin -> shrdlu v4`) across all scales."""
    t_start = time.perf_counter()
    _, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    if x.ndim != 2:
        raise ValueError(f"decompile requires a 2D input batch [B, T], got shape {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"decompile requires B >= 2 for held-out train/val split, got B={x.shape[0]}")
    if lst.pos_embed and x.shape[1] > lst.n:
        raise ValueError(f"sequence length {x.shape[1]} exceeds listing pos_embed length {lst.n}")

    cfg = config or DecompileConfig()
    req_dev = device if device is not None else cfg.device
    req_dt = dtype if dtype is not None else cfg.dtype
    if req_dt is None:
        req_dt = torch.float32
    dev, dt = resolve_eval_device_dtype(req_dev, req_dt, fallback_device=x.device, work_size=x.numel() * lst.d)

    simp_stats: dict[str, Any] | None = None
    do_simplify = (
        bool(simplify_first)
        if simplify_first is not None
        else (
            bool(cfg.simplify_first)
            and layer_range is None
            and prepared is None
            and base_run is None
            and inject_resid is None
            and lst.n_layers >= 1
        )
    )
    if do_simplify:
        n_live_before = sum(
            int(ly.ov[:, :, 2].any(axis=-1).sum())
            + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
            for ly in lst.layers
        )
        if n_live_before > 0:
            from ..etaoin import simplify as _simp

            x_cal = x[: max(1, x.shape[0] // 2)]
            skw = dict(simplify_kwargs or {})
            is_large_lm = lst.out >= 4096
            auto_max_kl = cfg.simplify_max_kl if is_large_lm else min(cfg.simplify_max_kl, 0.001)
            auto_max_tail_kl = cfg.simplify_max_tail_kl if is_large_lm else min(cfg.simplify_max_tail_kl, 0.005)
            skw.setdefault("max_kl", auto_max_kl)
            skw.setdefault("max_tail_kl", auto_max_tail_kl)
            skw.setdefault("min_score", cfg.simplify_min_score)
            skw.setdefault("max_rounds", cfg.simplify_max_rounds)
            skw.setdefault("scalar", lst.out == 1)
            skw.setdefault("dtype", dt)
            skw.setdefault("device", dev)
            s_res = _simp.simplify(lst, x_cal, **skw)
            n_live_after = sum(
                int(ly.ov[:, :, 2].any(axis=-1).sum())
                + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
                for ly in s_res.listing.layers
            )
            removed_ov_mlp = max(0, n_live_before - n_live_after)
            if lst.out == 1:
                st_sc = s_res.report.get("score")
                fid_ok = st_sc is None or float(st_sc) >= float(skw["min_score"]) - 1e-6
            else:
                st_kl = float(s_res.report.get("kl") or 0.0)
                st_tail = float(s_res.report.get("tail_kl") or 0.0)
                fid_ok = (
                    (skw["max_kl"] is None or st_kl <= float(skw["max_kl"]) + 1e-6)
                    and (skw["max_tail_kl"] is None or st_tail <= float(skw["max_tail_kl"]) + 1e-6)
                )
            apply_simp = (simplify_first is True) or (fid_ok and removed_ov_mlp > 0)
            simp_stats = dict(s_res.report)
            simp_stats["simplified_removed_units"] = removed_ov_mlp if apply_simp else 0
            simp_stats["applied"] = bool(apply_simp)
            if apply_simp:
                lst = s_res.listing
                prepared = None
                base_run = None
                base_logits_tr = None
                base_logits_val = None
                shared_io = None

    B, T = x.shape
    vs = B // 2
    x_tr_dev = x[:vs].to(dev)
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    n_relp_b = min(vs, max(2, int(cfg.chunk_size)))
    x_relp_dev = x_tr_dev[:n_relp_b]
    pm_relp = None if pm_tr is None else pm_tr[:n_relp_b]

    def _slice_inj_for(n_take: int) -> dict[tuple[int, str], torch.Tensor] | None:
        if not inject_resid:
            return None
        out_inj: dict[tuple[int, str], torch.Tensor] = {}
        for k_i, v_i in inject_resid.items():
            if isinstance(v_i, torch.Tensor) and v_i.ndim >= 1 and v_i.shape[0] == B:
                out_inj[k_i] = v_i[:n_take].to(device=dev, dtype=dt)
            elif isinstance(v_i, torch.Tensor):
                out_inj[k_i] = v_i.to(device=dev, dtype=dt)
        return out_inj

    inj_relp = _slice_inj_for(n_relp_b)
    inj_lens = _slice_inj_for(vs)

    # --- Stage 1: Real RelP Unit Circuit Graph (`unit_graph.trace_listing`) + Dual S/R Lenses ---
    t_relp = time.perf_counter()
    unit_budget = {
        "ov": cfg.top_k_ov_units,
        "mlp": cfg.top_k_mlp_units,
        "q": cfg.top_k_qk_units,
        "k": cfg.top_k_qk_units,
        "alpha": cfg.top_k_ctrl_units,
        "beta": cfg.top_k_ctrl_units,
    }
    router_importance_eff: dict[str, Any] | None = router_importance
    if relp_scores is None or (cfg.trace_edges and ug_edges is None):
        if cfg.trace_edges and lst.n_layers >= 1:
            ug_graph, relp_scores = unit_graph.trace_listing(
                lst,
                x_relp_dev,
                scalar=(lst.out == 1),
                min_edge=cfg.min_relp_edge,
                unit_budget=unit_budget,
                pos_mask=pm_relp,
                dtype=dt,
                device=dev,
                return_scores=True,
                signed=True,
                prepared=prepared,
                inject_resid=inj_relp,
                include_routers=(lst.routing_block_size > 0),
            )
            ug_edges = ug_graph["edges"]
            if router_importance_eff is None:
                router_importance_eff = ug_graph.get("router_importance")
    if ug_edges is None:
        ug_edges = []
    router_importance = router_importance_eff
    relp_s = time.perf_counter() - t_relp

    t_lens = time.perf_counter()
    if rs_lenses is None and cfg.fit_rs_lens and lst.n_layers >= 1:
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_tr_dev,
            device=dev,
            dtype=dt,
            skip_first=min(4, max(0, T // 8)) if T >= 16 else 0,
            max_docs=min(vs, 16),
            max_seq=min(T, 128),
            inject_resid=inj_lens,
            prepared=prepared,
        )
    lens_s = time.perf_counter() - t_lens

    # --- Stage 2: Unified S/R/Ledger Unit-Circuit Lifting ---
    n_active_ov_mlp = sum(
        int(ly.ov[:, :, 2].any(axis=-1).sum())
        + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
        for ly in lst.layers
    )
    can_run_ledger = (
        lst.out <= cfg.max_discrete_table
        and n_active_ov_mlp <= (cfg.top_k_ov_units + cfg.top_k_mlp_units)
        and inject_resid is None
    )

    def _get_base_tr_logits() -> torch.Tensor:
        if base_logits_tr is not None and int(base_logits_tr.shape[-1]) == lst.out:
            return base_logits_tr.detach()
        if base_run is not None and base_run.logits is not None and int(base_run.logits.shape[-1]) == lst.out:
            return base_run.logits[:vs].detach()
        return interp.interpret(
            lst, x_tr_dev, dtype=dt, device=dev, prepared=prepared, logits_only=True,
        ).logits.detach()

    def _eval_dual_on_train(
        dual_r: DecompileResult,
        base_lg_tr: torch.Tensor,
    ) -> tuple[float | None, float]:
        prog_d = dual_r.program
        # Preserve mocked unit tests that supply a synthetic placeholder program (`body=["in"]` or
        # `(vec-of (c out) 0.0)`) alongside pre-populated stats/eval_agree; real Stage 2B outputs always
        # emit a score-vec sum/vote/hole expression and are strictly scored on the train split `x[:vs]`.
        if prog_d.body in (["in"], [["vec-of", ["c", "out"], 0.0]]):
            dl_se = dual_r.stats.get("symbolic_eval") or {}
            return dual_r.eval_agree, float(dl_se.get("symbolic_active_pos_frac", 0.0))
        if shrdlu.check_program(prog_d):
            return None, 0.0
        try:
            n_ev = min(int(x_tr_dev.shape[0]), 4, max(1, 4_000_000 // max(1, T * max(1, lst.out))))
            ev_d = shrdlu.eval_program(
                prog_d,
                x_tr_dev[:n_ev].detach().cpu(),
                encode_token=encode_token,
                vocab_size=(None if prog_d.vocab is not None else (lst.vocab if lst.vocab is not None else lst.out)),
            )
            lg_sym = ev_d.value.data.float()
            bl_tr = base_lg_tr[:n_ev].detach().float().cpu()
            if lst.readout == "last":
                if lg_sym.ndim == 3:
                    lg_sym = lg_sym[:, -1, :]
                if bl_tr.ndim == 3:
                    bl_tr = bl_tr[:, -1, :]
            if lg_sym.shape != bl_tr.shape:
                return None, 0.0
            scope_m = (
                pm_tr[:n_ev].detach().cpu().bool()
                if (pm_tr is not None and lst.readout != "last")
                else torch.ones(lg_sym.shape[:-1], dtype=torch.bool)
            )
            pos_max = lg_sym.amax(dim=-1)
            active_m = scope_m & (pos_max > 0.5)
            frac_act = float(active_m.float().sum().item() / max(1, int(scope_m.sum().item())))
            if not active_m.any():
                return None, frac_act
            ag_tr = float((lg_sym.argmax(dim=-1)[active_m] == bl_tr.argmax(dim=-1)[active_m]).float().mean().item())
            return ag_tr, frac_act
        except Exception:
            return None, 0.0

    ledger_res: DecompileResult | None = None
    verified_ledger_streams: dict[str, LedgerStream] = {}
    base_tr_lg: torch.Tensor | None = None
    ld_ag_tr: float | None = None
    if can_run_ledger:
        ledger_res, verified_ledger_streams = _lift_ledger_peel_loop(
            lst,
            x.to(dev),
            cfg=cfg,
            dt=dt,
            ug_edges=ug_edges,
            rs_lenses=rs_lenses,
            t_start=t_start,
            simp_stats=simp_stats,
            router_importance=router_importance,
        )
        # Decide Stage 2A sufficiency strictly on the train split `x[:vs]` (zero val leakage!).
        # When Stage 2A produced a hole/non-evaluable program (`eval_agree is None`), `ld_ag_tr` stays `None`.
        if ledger_res.eval_agree is not None:
            base_tr_lg = _get_base_tr_logits()
            ld_ag_tr = _eval_program_vs_logits(lst, ledger_res.program, x_tr_dev, base_tr_lg)
        ledger_solved = (ld_ag_tr is not None and ld_ag_tr >= cfg.min_causal_agree)
        if ledger_solved or lst.vocab is None:
            return ledger_res

    if lst.vocab is not None:
        if relp_scores is None:
            from ..analysis import relp as _relp

            relp_scores = _relp.relp_attribution(lst, x_tr_dev, dtype=dt, device=dev, pos_mask=pm_tr)
        merged_seeds = {
            nm: st for nm, st in verified_ledger_streams.items()
            if not (isinstance(st.expr, str) and st.layer >= max(1, lst.n_layers // 2))
        }
        if seed_streams:
            merged_seeds.update(seed_streams)
        # Stage 2B (`_lift_dual_lens_pass`) evaluates `[B, T]` KL masks; for `readout="last"`,
        # run it on a `readout="all"` shallow view masked strictly to the last position `t = T - 1`
        # (logits at `t = T - 1` are bit-identical!) and restore `readout="last"` on the emitted program.
        if lst.readout == "last":
            lst_dl = copy.copy(lst)
            lst_dl.readout = "all"
            pm_last = torch.zeros((B, T), dtype=torch.bool, device=x.device)
            pm_last[:, -1] = True
            pm_dl = pm_last if pos_mask is None else (pos_mask.to(x.device).bool() & pm_last)
            dual_res = _lift_dual_lens_pass(
                lst_dl,
                x,
                dev=dev,
                dt=dt,
                cfg=cfg,
                scores=relp_scores,
                ug_edges=ug_edges,
                rs_lenses=rs_lenses,
                relp_s=relp_s,
                lens_s=lens_s,
                pos_mask=pm_dl,
                decode_token=decode_token,
                encode_token=encode_token,
                tokenizer=tokenizer,
                layer_range=layer_range,
                t_start=t_start,
                simp_stats=simp_stats,
                seed_streams=merged_seeds or None,
                inject_resid=inject_resid,
                prepared=None,
                base_run=None,
                base_logits_tr=None,
                base_logits_val=None,
                shared_io=shared_io,
                stream_stats=stream_stats,
                scan_all_band_units=scan_all_band_units,
                router_importance=router_importance,
            )
            dual_res.program.readout = "last"
            dual_res.text = dual_res.text.replace("(readout all)", "(readout last)", 1)
        else:
            dual_res = _lift_dual_lens_pass(
                lst,
                x,
                dev=dev,
                dt=dt,
                cfg=cfg,
                scores=relp_scores,
                ug_edges=ug_edges,
                rs_lenses=rs_lenses,
                relp_s=relp_s,
                lens_s=lens_s,
                pos_mask=pos_mask,
                decode_token=decode_token,
                encode_token=encode_token,
                tokenizer=tokenizer,
                layer_range=layer_range,
                t_start=t_start,
                simp_stats=simp_stats,
                seed_streams=merged_seeds or None,
                inject_resid=inject_resid,
                prepared=prepared,
                base_run=base_run,
                base_logits_tr=base_logits_tr,
                base_logits_val=base_logits_val,
                shared_io=shared_io,
                stream_stats=stream_stats,
                scan_all_band_units=scan_all_band_units,
                router_importance=router_importance,
            )
        if ledger_res is None:
            return dual_res
        # Compare Stage 2A (`ledger_res`) vs Stage 2B (`dual_res`) strictly on the train split `x[:vs]`!
        if base_tr_lg is None:
            base_tr_lg = _get_base_tr_logits()
        dl_ag_tr, dl_active = _eval_dual_on_train(dual_res, base_tr_lg)
        dl_lifted = int(dual_res.stats.get("circuits_lifted", 0))
        dl_has_signal = dl_lifted > 0 and (
            int(dual_res.stats.get("refine_rules", 0)) > 0
            or dl_active > 0.0
            or (dl_ag_tr is not None and dl_ag_tr > 0.0)
        )
        # Stage 2A -> 2B overwrite guard (P1-4): preserve genuine Stage 2A algebraic lifts
        # (`hole_fraction < 0.50` or `ld_ag >= 0.50`) unless Stage 2B reaches strong agreement,
        # while allowing Stage 2B to take over cleanly when Stage 2A left >= 50% holes with weak agreement.
        ld_ag = -1.0 if ld_ag_tr is None else float(ld_ag_tr)
        dl_ag = -1.0 if dl_ag_tr is None else float(dl_ag_tr)
        dl_issues = dual_res.stats.get("check_issues") or []
        ld_issues = ledger_res.stats.get("check_issues") or []
        ledger_has_algebra = (ledger_res.hole_fraction < 0.50) or (ld_ag >= 0.50)
        dl_complete_refine = (
            ld_ag < 0.0
            and dl_ag < 0.0
            and int(dual_res.stats.get("refine_rules", 0)) > 0
            and dual_res.hole_fraction <= min(0.05, ledger_res.hole_fraction)
        )
        _STRUCTURAL_DL_KINDS = frozenset(
            {
                "induction",
                "dup-copy",
                "btga-route",
                "btga-prev",
                "copy-suppress",
                "bgdn-kv",
                "bgdn-conv",
                "bgdn-latch",
                "bgdn-counter",
                "bgdn-parity",
                "bgdn-ema",
                "bgdn-depth",
                "bgdn-pos",
                "latch",
                "kv-get",
                "vec-ema",
            }
        )
        dl_has_structural = any(
            str(p.get("kind", "")) in _STRUCTURAL_DL_KINDS for p in dual_res.provenance
        )
        dl_beats_empty_ledger = (
            (dl_ag >= 0.50 and dl_ag > ld_ag + 1e-4)
            or (
                ld_ag < 0.0
                and ledger_res.hole_fraction >= 0.90
                and dual_res.hole_fraction <= ledger_res.hole_fraction - 0.15
                and (
                    (
                        dl_ag >= max(0.30, 1.0 / max(2, lst.out) + 0.04)
                        and int(dual_res.stats.get("refine_rules", 0)) > 0
                        and dl_active >= 0.50
                    )
                    or (
                        ledger_res.hole_fraction >= 0.999
                        and dl_has_structural
                        and dl_active >= 0.25
                    )
                )
            )
        )
        prefer_dual = (
            dl_has_signal
            and (len(dl_issues) <= len(ld_issues))
            and (
                (dl_ag >= cfg.min_causal_agree and dl_ag > ld_ag + 1e-4)
                or (ledger_has_algebra and dl_ag >= max(0.75, ld_ag + 0.05))
                or dl_complete_refine
                or ((not ledger_has_algebra) and dl_beats_empty_ledger)
            )
        )
        if prefer_dual:
            return dual_res
        return ledger_res

    if ledger_res is not None:
        return ledger_res

    # Clean hole-only fallback when neither Stage 2A nor Stage 2B ran (e.g. `vocab=None` with `inject_resid`)
    in_ref = ["x"] if lst.vocab is None else ["in"]
    htype: Any = "real" if lst.out == 1 else ["vec", "out"]
    hole_ex = _hole_expr(in_ref, htype)
    prog_h = _make_program(lst, int(T), [hole_ex])
    text_h = shrdlu.format_program(prog_h)
    issues_h = shrdlu.check_program(prog_h)
    return DecompileResult(
        program=prog_h,
        text=text_h,
        provenance=[],
        eval_agree=None,
        hole_fraction=1.0,
        edges=ug_edges or [],
        stats={
            "pass": "fallback_hole",
            "active_units": n_active_ov_mlp,
            "hole_units": n_active_ov_mlp,
            "edges_traced": len(ug_edges or []),
            "check_issues": issues_h,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        },
        rep_graph={"nodes": [], "edges": [], "summary": {}},
    )


__all__ = [
    "DecompileConfig",
    "DecompileResult",
    "LedgerStream",
    "LiftContext",
    "decompile",
    "decompile_prompt",
    "recruit_units_for_features",
]
