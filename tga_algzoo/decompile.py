"""Mechanistic decompiler (`etaoin -> shrdlu v4`) for `btga`, `hybrid`, and `bgdn` models.

Unified S/R/Ledger architecture across all scales (tiny AlgZoo models to full block-routed LMs):
  Stage 0  Optional simplification on the train split (`simplify.simplify`).
  Stage 1  Real RelP unit circuit graph (`unit_graph.trace_listing`, including Block AttnRes
           routers and `inject_resid`) + Dual S/R lenses (`lens.fit_rs_lenses`).
  Stage 2A Typed Stream Ledger (`decompile_ledger._lift_ledger_pass`) for tractable algebraic
           banks with strict subspace-targeted causal patching & Block AttnRes awareness.
  Stage 2B Dual S/R-Lens & Representation Lifter (`_lift_dual_lens_pass` + `decompile_lifters`)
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
import math
import re
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, metrics_kl, shrdlu, shrdlu_opt, unit_graph
from .runtime import resolve_eval_device_dtype

EPS = asm.EPS

# --- Re-exports from helper modules (preserving all public & internal symbols) -------------------
from .decompile_ledger import (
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
from .decompile_lifters import (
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

# --- KL helpers delegated to `metrics_kl` (with legacy compat wrappers) --------------------------

@torch.no_grad()
def _kl_stats(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    need_tail: bool = True,
    base_lse: torch.Tensor | None = None,
    pos_chunk: int = 256,
) -> tuple[float, float]:
    return metrics_kl.kl_stats(
        ref_logits, cand_logits, ref_lse=base_lse, pos_mask=pos_mask, pos_chunk=pos_chunk
    )


@torch.no_grad()
def _kl_on_off_masked(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    mask_np: np.ndarray | torch.Tensor,
    *,
    base_lse: torch.Tensor | None = None,
    pos_chunk: int = 1024,
) -> tuple[float, float]:
    _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked(
        ref_logits, cand_logits, mask_np, ref_lse=base_lse, pos_chunk=pos_chunk
    )
    return kl_on, kl_off


@torch.no_grad()
def _precompute_hidden_kl_ref(
    ref_logits: torch.Tensor,
    W_U: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy wrapper returning `(-H_ref, expw)` for callers (e.g. `peel.py`) expecting `ent + lse - dot`.

    Internal `decompile.py` code calls `metrics_kl.precompute_hidden_kl_ref*` directly (positive `H_ref`).
    """
    h_ref, expw = metrics_kl.precompute_hidden_kl_ref(ref_logits, W_U, pos_chunk=chunk_size)
    return -h_ref, expw


@torch.no_grad()
def _precompute_hidden_kl_ref_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    W_U_f32: torch.Tensor | None = None,
    lead_shape: tuple[int, ...] | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy wrapper returning `(-H_ref, expw)` from post-norm hidden states (zero `[B, T, V]` alloc)."""
    h_ref, expw = metrics_kl.precompute_hidden_kl_ref_from_hidden(
        hid, W_U_dt, pos_chunk=chunk_size
    )
    if lead_shape is not None:
        h_ref = h_ref.reshape(lead_shape)
        expw = expw.reshape(*lead_shape, -1)
    return -h_ref, expw


@torch.no_grad()
def _kl_stats_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    need_tail: bool = True,
    pos_mask: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Legacy wrapper accepting negative-entropy `ref_ent = -H_ref`."""
    return metrics_kl.kl_stats_hidden(
        alt_hidden,
        -ref_ent,
        ref_expected_w,
        W_U_dt,
        pos_mask=pos_mask,
        pos_chunk=chunk_size,
    )


@torch.no_grad()
def _kl_on_off_masked_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    mask_np: np.ndarray,
    *,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Legacy wrapper accepting negative-entropy `ref_ent = -H_ref`."""
    _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked_hidden(
        alt_hidden,
        -ref_ent,
        ref_expected_w,
        W_U_dt,
        mask_np,
        pos_chunk=chunk_size,
    )
    return kl_on, kl_off


_RESERVED_SHRDLU_NAMES: frozenset[str] = frozenset(
    {
        "in", "out", "pos", "x", "n", "lg", "draft", "top", "uniform",
        "define", "define-syntax", "let", "let*", "if", "if~", "and", "not",
        "+", "-", "*", "/", "div", "%", "max", "real", "int",
        "vec", "vec-of", "len", "ref", "at", "attend", "attend~",
        "prev", "scan", "scan~", "scan-dict", "scan-dict~", "scan-group",
        "paired?", "domain", "argmax", "else", "?", "from", "type",
        "btga", "hybrid", "bgdn", "val", "readout", "blocks", "tokenizer",
        "bidirectional", "ape", "s3-mul", "d4-mul", "mod+",
    }
    | set(shrdlu._MACRO_FORMS)
    | set(shrdlu._CMP_OPS)
    | set(shrdlu._SOFT_CMP_OPS)
    | set(shrdlu._FOLD_OPS)
)


# --- Core Dual S/R-Lens Unit-Circuit Decompiler (Stage 2B, shrdlu v4) ----------------------------


def _lift_dual_lens_pass(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    relp_s: float,
    lens_s: float,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    layer_range: tuple[int, int] | None = None,
    t_start: float = 0.0,
    simp_stats: dict[str, Any] | None = None,
    seed_streams: dict[str, LedgerStream] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    prepared: interp.PreparedListing | None = None,
    base_run: interp.Run | None = None,
    base_logits_tr: torch.Tensor | None = None,
    base_logits_val: torch.Tensor | None = None,
    shared_io: dict[str, Any] | None = None,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    router_importance: dict[str, Any] | None = None,
) -> DecompileResult:
    """Fused RelP-driven Dual S/R-Lens & Representation unit-circuit lifter (Unified Stage 2B, v4)."""
    tok_id, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_lits = bool(tok_id and decode_token is not None)
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(
        tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _vote_rule = lambda cond, tids, w, pol="boost", is_real=False, signed_real=False: _score_vote_expr(
        cond,
        tids,
        w,
        polarity=pol,
        stream_is_real=is_real,
        signed_real=signed_real,
        use_str=use_str_lits,
        decode_token=decode_token,
        encode_token=encode_token,
    )
    top_k_qk_heads = cfg.top_k_qk_heads
    top_k_btga_heads = cfg.top_k_btga_heads
    top_k_mlp_units = cfg.top_k_mlp_units
    skip_causal = bool(cfg.skip_local_causal)

    rng = np.random.default_rng(cfg.seed)
    x_dev = x.to(dev)
    B, T = x_dev.shape
    vs = B // 2
    x_tr_dev = x_dev[:vs]
    x_val = x_dev[vs:]
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    x_np = x.detach().cpu().numpy()
    x_tr, x_va = x_np[:vs], x_np[vs:]
    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    assert V is not None
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)

    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    out_edges_by_source: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
        out_edges_by_source.setdefault(str(e["source"]), []).append(e)

    prep = prepared if prepared is not None else interp.prepare_listing(lst, dev, dt, logits_only=False)
    cs_eval = max(1, int(cfg.chunk_size))
    _use_hidden_kl = C >= 4096

    def _slice_override(ov_d: dict | None, s: int, e: int, n_tot: int) -> dict | None:
        if not ov_d:
            return ov_d
        out_d = {}
        for k, v in ov_d.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_tot:
                out_d[k] = v[s:e].to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            elif isinstance(v, torch.Tensor):
                out_d[k] = v.to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            else:
                out_d[k] = v
        return out_d

    inj_tr = _slice_override(inject_resid, 0, vs, B) if inject_resid else None
    inj_va = _slice_override(inject_resid, vs, B, B) if inject_resid else None

    # Precompute (or reuse via `shared_io`) W_U Gram `[d, d]` and persistent device-resident W_U/W_E!
    _io_key = (int(prep.reads.data_ptr()), int(prep.embed.data_ptr()), str(dev), str(dt))
    if shared_io is not None and shared_io.get("_key") == _io_key:
        W_U_dt = shared_io["W_U_dt"]
        W_E_dt = shared_io["W_E_dt"]
        W_U_dev = shared_io["W_U_dev"]
        W_E_dev = shared_io["W_E_dev"]
        G_U = shared_io["G_U"]
        W_U_np = shared_io["W_U_np"]
        wu_rms_col = shared_io["wu_rms_col"]
    else:
        W_U_dt = prep.reads
        W_E_dt = prep.embed
        W_U_dev = prep.reads.float()
        W_E_dev = prep.embed.float()
        G_U = (W_U_dev.T @ W_U_dev).detach().cpu().numpy().astype(np.float64)
        W_U_np = lst.reads.astype(np.float32)
        wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))
        if shared_io is not None:
            shared_io.clear()
            shared_io.update({
                "_key": _io_key,
                "W_U_dt": W_U_dt, "W_E_dt": W_E_dt,
                "W_U_dev": W_U_dev, "W_E_dev": W_E_dev,
                "G_U": G_U, "W_U_np": W_U_np, "wu_rms_col": wu_rms_col,
            })

    # Reuse caller-supplied `base_run` when available; otherwise run once with `defer_units=False`
    # and `return_hidden=_use_hidden_kl` so ZERO `[B, T, V]` logit tensor is EVER allocated when C >= 4096!
    base_hidden_tr: torch.Tensor | None = None
    base_hidden_val: torch.Tensor | None = None

    def _compute_nr_out(r_out_t: torch.Tensor) -> torch.Tensor:
        r_d = r_out_t.to(device=dev, dtype=dt)
        return F.rms_norm(r_d, (d,), None, EPS)

    if base_run is not None:
        if _use_hidden_kl:
            if base_logits_tr is not None and base_logits_tr.shape[-1] == d:
                base_hidden_tr = base_logits_tr
            elif "output" in base_run.resid:
                base_hidden_tr = _compute_nr_out(base_run.resid["output"][:vs])
            if base_logits_val is not None and base_logits_val.shape[-1] == d:
                base_hidden_val = base_logits_val
            elif "output" in base_run.resid:
                base_hidden_val = _compute_nr_out(base_run.resid["output"][vs:])
        else:
            if base_logits_tr is None:
                assert base_run.logits is not None
                base_logits_tr = base_run.logits[:vs]
            if base_logits_val is None:
                assert base_run.logits is not None
                base_logits_val = base_run.logits[vs:]
    elif B <= cs_eval:
        base_run = interp.interpret(
            lst, x_dev, dtype=dt, device=dev, prepared=prep, defer_units=False,
            return_hidden=_use_hidden_kl,
            inject_resid=_slice_override(inject_resid, 0, B, B) if inject_resid else None,
        )
        if _use_hidden_kl:
            base_hidden_tr = base_run.logits[:vs].detach()
            base_hidden_val = base_run.logits[vs:].detach()
            base_logits_tr = None
            base_logits_val = None
        else:
            base_logits_tr = base_run.logits[:vs]
            base_logits_val = base_run.logits[vs:]
    else:
        sub_runs: list[tuple[int, int, interp.Run]] = [
            (
                s,
                min(B, s + cs_eval),
                interp.interpret(
                    lst, x_dev[s : min(B, s + cs_eval)], dtype=dt, device=dev, prepared=prep,
                    defer_units=False, return_hidden=_use_hidden_kl,
                    inject_resid=_slice_override(inject_resid, s, min(B, s + cs_eval), B) if inject_resid else None,
                ),
            )
            for s in range(0, B, cs_eval)
        ]
        keep_on_dev = (dev.type in ("cuda", "mps")) and (B * T <= 8192)
        br_dev = dev if dev.type in ("cuda", "mps") else torch.device("cpu")
        if _use_hidden_kl:
            h_tr_parts: list[torch.Tensor] = []
            h_va_parts: list[torch.Tensor] = []
            for s, e, r_sub in sub_runs:
                hs = r_sub.logits.detach()
                if s < vs:
                    h_tr_parts.append(hs[: min(e, vs) - s].to(dev))
                if e > vs:
                    h_va_parts.append(hs[max(s, vs) - s :].to(dev))
            base_hidden_tr = torch.cat(h_tr_parts, dim=0)
            base_hidden_val = torch.cat(h_va_parts, dim=0)
            base_logits_tr = None
            base_logits_val = None
            run_lg_stub = base_hidden_val
        else:
            elem_bytes = sub_runs[0][2].logits.element_size()
            n_c_lg = int(sub_runs[0][2].logits.shape[-1])
            val_lg_bytes = (B - vs) * T * n_c_lg * elem_bytes
            tr_lg_bytes = vs * T * n_c_lg * elem_bytes
            lg_val_dev = dev if (dev.type != "cpu" and val_lg_bytes <= 2_500_000_000) else torch.device("cpu")
            lg_tr_dev = dev if (dev.type != "cpu" and tr_lg_bytes <= 1_500_000_000) else torch.device("cpu")
            tr_parts: list[torch.Tensor] = []
            va_parts: list[torch.Tensor] = []
            for s, e, r_sub in sub_runs:
                lg_s = r_sub.logits.detach()
                if s < vs:
                    tr_parts.append(lg_s[: min(e, vs) - s].to(lg_tr_dev))
                if e > vs:
                    va_parts.append(lg_s[max(s, vs) - s :].to(lg_val_dev))
            base_logits_tr = torch.cat(tr_parts, dim=0)
            base_logits_val = torch.cat(va_parts, dim=0)
            run_lg_stub = base_logits_val
        if keep_on_dev:
            res_all = {k: torch.cat([r.resid[k].detach() for _, _, r in sub_runs], dim=0) for k in sub_runs[0][2].resid}
            ly_all = [
                {
                    k: (
                        torch.cat([r.layers[li][k].detach() for _, _, r in sub_runs], dim=0)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in sub_runs[0][2].layers[li].items()
                }
                for li in range(L)
            ]
        else:
            res_all = {k: torch.cat([r.resid[k].detach().cpu() for _, _, r in sub_runs], dim=0) for k in sub_runs[0][2].resid}
            ly_all = [
                {
                    k: (
                        torch.cat([r.layers[li][k].detach().cpu() for _, _, r in sub_runs], dim=0)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in sub_runs[0][2].layers[li].items()
                }
                for li in range(L)
            ]
        base_run = interp.Run(logits=run_lg_stub, resid=res_all, layers=ly_all, writes={}, units={})
        if lst.routing_block_size > 0:
            if getattr(sub_runs[0][2], "br_banks", None) is not None:
                base_run.br_banks = _concat_br_objs([r.br_banks for _, _, r in sub_runs], target_dev=br_dev)
            if getattr(sub_runs[0][2], "br_state", None) is not None:
                base_run.br_state = _concat_br_objs([r.br_state for _, _, r in sub_runs], target_dev=br_dev)

    base_lse_val: torch.Tensor | None = None
    base_h_val: torch.Tensor | None = None       # positive Shannon entropy H_ref >= 0 (`metrics_kl` convention)
    base_expw_val: torch.Tensor | None = None
    if _use_hidden_kl:
        if base_hidden_val is not None:
            base_h_val, base_expw_val = metrics_kl.precompute_hidden_kl_ref_from_hidden(
                base_hidden_val, W_U_dt
            )
        else:
            assert base_logits_val is not None
            base_h_val, base_expw_val = metrics_kl.precompute_hidden_kl_ref(base_logits_val, W_U_dev)
    else:
        assert base_logits_val is not None
        _lse_dt = torch.float64 if (base_logits_val.device.type == "cpu" and C < 4096) else torch.float32
        _bl_flat = base_logits_val.reshape(-1, C)
        _lse_flat = torch.empty((_bl_flat.shape[0], 1), dtype=_lse_dt, device=base_logits_val.device)
        for _s in range(0, int(_bl_flat.shape[0]), 256):
            _e = min(int(_bl_flat.shape[0]), _s + 256)
            _lse_flat[_s:_e] = torch.logsumexp(_bl_flat[_s:_e].to(_lse_dt), dim=-1, keepdim=True)
        base_lse_val = _lse_flat.reshape(*base_logits_val.shape[:-1], 1)

    _site_ord = interp._site_order(L, lst.mlp_dim)
    _site_names = list(_site_ord)
    _use_br = lst.routing_block_size > 0

    def _earliest_start_site(
        ablate: dict | None,
        patch_route: dict | None,
        patch_B: dict | None,
    ) -> str | None:
        min_idx: int | None = None
        if ablate:
            for k_ab in ablate:
                idx_s = _site_ord.get(interp._site(str(k_ab)))
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_route:
            for k_pr in patch_route:
                idx_s = _site_ord.get(f"L{int(k_pr[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_B:
            for k_pb in patch_B:
                idx_s = _site_ord.get(f"L{int(k_pb[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if min_idx is not None and min_idx > 0:
            s_nm = _site_names[min_idx]
            if _use_br:
                br_st = getattr(base_run, "br_state", None)
                if getattr(base_run, "br_banks", None) is not None and br_st is not None and s_nm in br_st:
                    return s_nm
            elif s_nm in base_run.resid:
                return s_nm
        return None

    def _run_split_logits(
        x_sp: torch.Tensor,
        b_offset: int,
        target_dev: torch.device,
        inj_sp: dict | None,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        n_sp = int(x_sp.shape[0])
        spec_d = _try_single_site_delta_spec(lst, ablate, None, patch_route, patch_B)
        st_site = None if spec_d is not None else _earliest_start_site(ablate, patch_route, patch_B)
        st_idx = _site_ord[st_site] if st_site is not None else 0
        r_src = (base_run.resid[st_site] if (st_site is not None and not _use_br) else None)
        out_dev = dev if return_hidden else target_dev

        def _exec_chunk(s: int, e: int) -> torch.Tensor:
            ab_c = _slice_override(ablate, s, e, n_sp)
            inj_c = _slice_override(inj_sp, s, e, n_sp) if inj_sp else None
            if spec_d is not None:
                spec_c = _try_single_site_delta_spec(lst, ab_c)
                if spec_c is not None:
                    lg_fast = _run_single_site_delta_chunk(
                        lst, prep, x_sp[s:e], base_run, b_offset + s, b_offset + e, spec_c,
                        extra_inj_chunk=None, base_inject_chunk=inj_c, dev=dev, dt=dt,
                        return_hidden=return_hidden,
                    )
                    if lg_fast is not None:
                        return lg_fast
            pr_c = _slice_override(patch_route, s, e, n_sp)
            if st_site is not None:
                down_inj = _filter_downstream_inject(lst, inj_c, st_idx)
                if _use_br:
                    base_c = _slice_br_run(base_run, b_offset + s, b_offset + e, dev, dt, (st_site,))
                    return interp.interpret(
                        lst, x_sp[s:e],
                        ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                        inject_resid=down_inj, base=base_c, start_site=st_site,
                        logits_only=True, return_hidden=return_hidden, prepared=prep,
                    ).logits
                assert r_src is not None
                return interp.interpret(
                    lst, x_sp[s:e],
                    ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                    inject_resid=down_inj, start_site=st_site,
                    r_init=r_src[b_offset + s : b_offset + e],
                    logits_only=True, return_hidden=return_hidden, prepared=prep,
                ).logits
            return interp.interpret(
                lst, x_sp[s:e],
                ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                inject_resid=inj_c, logits_only=True, return_hidden=return_hidden, prepared=prep,
            ).logits

        if n_sp <= cs_eval and out_dev == dev:
            return _exec_chunk(0, n_sp)
        chunks = []
        for s in range(0, n_sp, cs_eval):
            e = min(n_sp, s + cs_eval)
            c_out = _exec_chunk(s, e).detach()
            chunks.append(c_out if c_out.device == out_dev else c_out.to(out_dev))
        return torch.cat(chunks, dim=0)

    def _tr_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        t_dev = dev if (return_hidden or base_logits_tr is None) else base_logits_tr.device
        return _run_split_logits(
            x_tr_dev, 0, t_dev, inj_tr,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    def _val_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        v_dev = dev if (return_hidden or base_logits_val is None) else base_logits_val.device
        return _run_split_logits(
            x_val, vs, v_dev, inj_va,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    r_out_all = base_run.resid["output"].detach().float().cpu().numpy()
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs].astype(np.float64) ** 2, axis=-1) + EPS)))

    def _val_kl_stats(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        mask: torch.Tensor | None = None,
        need_tail: bool = False,
    ) -> tuple[float, float]:
        if _use_hidden_kl:
            assert base_h_val is not None and base_expw_val is not None
            hid_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=True)
            return metrics_kl.kl_stats_hidden(
                hid_v, base_h_val, base_expw_val, W_U_dt, pos_mask=mask,
            )
        assert base_logits_val is not None
        lg_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B)
        return metrics_kl.kl_stats(
            base_logits_val, lg_v, ref_lse=base_lse_val, pos_mask=mask,
        )

    def _val_kl_on_off(
        mask_np: np.ndarray,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
    ) -> tuple[float, float]:
        if skip_causal:
            return 1.0, 0.0
        if _use_hidden_kl:
            assert base_h_val is not None and base_expw_val is not None
            hid_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=True)
            _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked_hidden(
                hid_v, base_h_val, base_expw_val, W_U_dt, mask_np
            )
            return kl_on, kl_off
        assert base_logits_val is not None
        lg_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B)
        _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked(
            base_logits_val, lg_v, mask_np, ref_lse=base_lse_val
        )
        return kl_on, kl_off

    # Lazy per-layer float32 CPU activation cache with explicit eviction!
    _layer_cpu_cache: dict[tuple[int, str], np.ndarray] = {}

    def _layer_act_cpu(l_i: int, key_a: str) -> np.ndarray:
        k_c = (l_i, key_a)
        arr = _layer_cpu_cache.get(k_c)
        if arr is None:
            arr = base_run.layers[l_i][key_a].detach().float().cpu().numpy()
            _layer_cpu_cache[k_c] = arr
        return arr

    def _evict_layer_cpu(l_i: int) -> None:
        for k_c in [k for k in _layer_cpu_cache if k[0] == l_i]:
            _layer_cpu_cache.pop(k_c, None)

    def _bank_readout_w(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _bank_route_w(src_layer: int, dst_layer: int, dst_sub: str) -> float:
        """Return mean Block AttnRes weight from `src_layer`'s bank into `(dst_layer, dst_sub)`."""
        if lst.routing_block_size <= 0 or rs_lenses is None:
            return 1.0
        bs = lst.routing_block_size
        src_bi = 1 + (src_layer // bs)
        dst_bi = 1 + (dst_layer // bs)
        if src_bi == dst_bi:
            return 1.0  # same partial block
        rw_arr = (
            getattr(rs_lenses, "mean_attn_rw", None)
            if dst_sub == "attn"
            else getattr(rs_lenses, "mean_mlp_rw", None)
        )
        if rw_arr is None or dst_layer >= len(rw_arr) or rw_arr[dst_layer] is None:
            return 1.0
        w_vec = rw_arr[dst_layer]
        return float(w_vec[src_bi]) if src_bi < len(w_vec) else 1.0

    def _s_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_read(l, site, cov_d, W_E_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_E_dev @ c_t).detach().cpu().numpy()

    def _r_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_read(l, site, cov_d, W_U_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_U_dev @ (c_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _s_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        v64 = vec_d.astype(np.float64)
        if rs_lenses is None:
            return v64
        S = rs_lenses.S_attn[l] if site == "attn" else rs_lenses.S_mlp[l]
        key = (l, site)
        P = rs_lenses._polar_cache.get(key)
        if P is None:
            P = lens.polar_matrix(S)
            rs_lenses._polar_cache[key] = P
        return S.T @ (P @ v64)

    def _r_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        v64 = vec_d.astype(np.float64)
        if rs_lenses is None:
            return v64 * _bank_readout_w(l)
        R = rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]
        return R @ v64

    def _s_read_batch_tensor(l: int, site: str, W_cov: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(l, site, W_cov, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_cov, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _s_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_write_batch_tensor(l, site, W_vec, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _r_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.r_write_batch_tensor(l, site, W_vec, W_U_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec * _bank_readout_w(l), dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_U_dt.T

    def _sharp_from_dvec(
        W_t: torch.Tensor, v_d: np.ndarray, *, max_targets: int = 6, min_energy_frac: float | None = None
    ) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        ef = cfg.min_wu_energy_frac if min_energy_frac is None else min_energy_frac
        return _select_sharp_targets_batch(u_t, d_model=d, max_targets=max_targets, min_energy_frac=ef)[0][0]

    def _mlp_read_dir(l: int, m: int, sgn: int) -> np.ndarray:
        ly_m = lst.layers[l]
        g = ly_m.mlp[m, 0].astype(np.float64)
        up = ly_m.mlp[m, 1].astype(np.float64)
        cov = None if (rs_lenses is None or rs_lenses.cov_mlp is None) else rs_lenses.cov_mlp[l]
        if cov is not None:
            ng = math.sqrt(max(0.0, float(g @ (cov @ g)))) + 1e-12
            nu = math.sqrt(max(0.0, float(up @ (cov @ up)))) + 1e-12
        else:
            ng = float(np.linalg.norm(g)) + 1e-12
            nu = float(np.linalg.norm(up)) + 1e-12
        return (g / ng) + (1.0 if sgn > 0 else -1.0) * (up / nu)

    draft_top1_cache: dict[tuple[int, str], np.ndarray] = {}

    def _layer_draft_top1(l: int, site: str, chunk: int = 1024) -> np.ndarray:
        key = (l, site)
        if key in draft_top1_cache:
            return draft_top1_cache[key]
        r_site = base_run.resid[f"L{l} {site}"].detach().to(device=dev, dtype=dt)
        if rs_lenses is not None:
            R_m = torch.as_tensor(
                np.ascontiguousarray(rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]),
                device=dev, dtype=dt,
            )
            r_eff = r_site @ R_m.T
        else:
            r_eff = r_site * _bank_readout_w(l)
        r_flat = r_eff.reshape(-1, d)
        n_tok = int(r_flat.shape[0])
        out_ids_t = torch.empty(n_tok, dtype=torch.int64, device=dev)
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            out_ids_t[s:e] = (r_flat[s:e] @ W_U_dt.T).argmax(dim=-1)
        res = out_ids_t.cpu().numpy().reshape(int(r_site.shape[0]), int(r_site.shape[1]))
        draft_top1_cache[key] = res
        return res

    def _classify_basis(reads_r: bool, pol_s: str, pol_r: str) -> str:
        r_src = "R" if reads_r else "S"
        has_s = pol_s != "none"
        has_r = pol_r != "none"
        if has_s and has_r:
            return f"{r_src}->S+R"
        if has_r:
            return f"{r_src}->R"
        if has_s:
            return f"{r_src}->S"
        return f"{r_src}->latent"

    # Shared per-layer LiftContext (S-lens W_g/W_u reuse, bGDN unroll cache, batched quantiles, fast recruit cache)
    lift_ctx = LiftContext(
        lst, base_run, vs, dev, dt, W_E_dt, rs_lenses, _layer_act_cpu, _evict_layer_cpu, x_tr=x_tr,
    )

    # --- Rank INDIVIDUAL units (OV poles, MLP poles, bTGA Q/K/B pairs, bGDN QK heads) ---
    l_lo, l_hi = (0, L) if layer_range is None else (max(0, int(layer_range[0])), min(L, int(layer_range[1])))
    scan_all_eff = bool(scan_all_band_units) or (layer_range is not None and (l_hi - l_lo) <= 2)
    _in_layer_range = lambda l_i: l_lo <= l_i < l_hi

    ov_rank: list[tuple[float, int, int, int, str]] = []
    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores["ov"][l, h, c])
                if sc > 0:
                    ov_rank.append((sc, l, h, c, ly.mixer))
    ov_rank.sort(key=lambda z: -z[0])
    max_ov_sc = ov_rank[0][0] if ov_rank else 1.0
    sel_ov_units = (
        ov_rank
        if scan_all_eff
        else [z for z in ov_rank[: cfg.top_k_ov_units] if z[0] >= cfg.min_relp_frac * max_ov_sc]
    )

    mlp_rank: list[tuple[float, int, int]] = []
    if lst.mlp_dim > 0 and l_lo < l_hi:
        ms = scores["mlp"][l_lo:l_hi]
        max_m_sc = float(ms.max()) if ms.size else 1.0
        n_pick = ms.size if scan_all_eff else min(top_k_mlp_units, ms.size)
        flat_idx = np.argsort(-ms.reshape(-1))[:n_pick]
        for fi in flat_idx.tolist():
            li_rel, mi = divmod(fi, lst.mlp_dim)
            li = l_lo + li_rel
            sc = float(ms[li_rel, mi])
            if sc > 0 and (scan_all_eff or sc >= cfg.min_relp_frac * max(max_m_sc, 1e-12)):
                mlp_rank.append((sc, li, mi))

    total_ov_cnt = sum(ly.heads * ly.head_dim for ly in lst.layers)
    total_mlp_cnt = L * lst.mlp_dim
    subcircuit_metrics: dict[str, Any] = {
        "n_total_ov_units": total_ov_cnt,
        "n_selected_ov_units": len(sel_ov_units),
        "n_total_mlp_units": total_mlp_cnt,
        "n_selected_mlp_units": len(mlp_rank),
        "relp_time_s": round(relp_s, 3),
        "rs_lens_time_s": round(lens_s, 3),
    }
    if cfg.verify_subcircuit and sel_ov_units and not skip_causal:
        sel_ov_set = {(l, h, c) for _, l, h, c, _ in sel_ov_units}
        ab_ov_only: dict[str, torch.Tensor] = {}
        for l, ly in enumerate(lst.layers):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ov_mu = ov_tr.mean(dim=0, keepdim=True)
            for h in range(ly.heads):
                for c in range(ly.head_dim):
                    if (l, h, c) not in sel_ov_set:
                        ab_ov_only[f"L{l} OV {h}.{c}"] = ov_mu[:, :, h * ly.head_dim + c]
        ov_kl, ov_tail_kl = _val_kl_stats(ablate=ab_ov_only, mask=pm_val, need_tail=True)
        subcircuit_metrics["kept_ov_units_kl"] = round(ov_kl, 5)
        subcircuit_metrics["kept_ov_units_tail_kl"] = round(ov_tail_kl, 5)

    used_names: set[str] = set(_RESERVED_SHRDLU_NAMES)
    circuits: list[_CircuitEntry] = []
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    stream_exprs: list[tuple[str, Any, str, str]] = []
    combine_rules: list[tuple[Any, str]] = []
    refine_rules: list[tuple[Any, str]] = []
    lazy_streams: dict[str, tuple[Any, str, str]] = {}

    ext_insert_pos = [0]

    def _materialize_stream(s_nm: str, _visiting: set[str] | None = None) -> None:
        vis = _visiting if _visiting is not None else set()
        if s_nm in vis:
            return
        if s_nm in lazy_streams:
            vis.add(s_nm)
            ex_l, kd_l, gl_l = lazy_streams.pop(s_nm)
            deps_l: set[str] = set()
            shrdlu_opt._collect_free_refs(ex_l, deps_l)
            for dep in sorted(deps_l):
                if dep != s_nm and (dep in lazy_streams or (seed_streams and dep in seed_streams)):
                    _materialize_stream(dep, vis)
            stream_exprs.append((s_nm, ex_l, kd_l, gl_l))
            vis.discard(s_nm)
        elif s_nm in stream_info and stream_info[s_nm].get("external") and not any(x[0] == s_nm for x in stream_exprs):
            st_ext = seed_streams.get(s_nm) if seed_streams else None
            if st_ext is not None:
                vis.add(s_nm)
                deps_e: set[str] = set()
                shrdlu_opt._collect_free_refs(st_ext.expr, deps_e)
                for dep in sorted(deps_e):
                    if dep != s_nm and seed_streams and dep in seed_streams:
                        _materialize_stream(dep, vis)
                if not any(x[0] == s_nm for x in stream_exprs):
                    stream_exprs.insert(ext_insert_pos[0], (s_nm, st_ext.expr, "external-rep", st_ext.notes))
                    ext_insert_pos[0] += 1
                vis.discard(s_nm)

    unit_to_stream: dict[str, str] = {}
    stream_info: dict[str, dict[str, Any]] = {}
    bos_ratios: dict[str, float] = {}

    def _record_bos_ratio(cname: str, act_tr: np.ndarray) -> None:
        if act_tr.ndim == 2 and act_tr.shape[1] >= 2:
            m_bos = float(np.mean(np.abs(act_tr[:, 0])))
            m_rest = float(np.mean(np.abs(act_tr[:, 1:]))) + 1e-6
            bos_ratios[cname] = m_bos / m_rest

    # Ingest any verified algebraic Ledger streams OR committed external `peel` circuits!
    if seed_streams:
        for nm_s, st_s in seed_streams.items():
            if st_s.is_hole or st_s.sym.ndim != 2 or st_s.sym.shape[1] != T:
                continue
            used_names.add(nm_s)
            sym_tr_s = st_s.sym[:vs].astype(np.float32)
            sym_va_s = st_s.sym[vs:].astype(np.float32)
            stream_info[nm_s] = {
                "kind": _normalize_kind(st_s.kind),
                "act_tr": sym_tr_s,
                "act_va": sym_va_s,
                "bool_tr": sym_tr_s > 0.5,
                "bool_va": sym_va_s > 0.5,
                "gloss": st_s.notes,
                "layer": st_s.layer,
                "sublayer": st_s.sublayer,
                "write_dir": st_s.write_dir,
                "external": st_s.external,
            }
            _record_bos_ratio(nm_s, sym_tr_s)
            if not st_s.external:
                stream_exprs.append((nm_s, st_s.expr, "ledger-stream", st_s.notes))
                ext_insert_pos[0] += 1
                circuits.append(_CircuitEntry(
                    name=nm_s, kind="ledger-stream", expr=st_s.expr, units=list(st_s.units),
                    layers=[st_s.layer] if st_s.layer >= 0 else [],
                    relp_score=1.0, bank_dof=st_s.bank_dof, expr_dof=st_s.expr_dof,
                    causal_kl=round(st_s.causal_kl, 5), control_kl=round(st_s.control_kl, 5),
                    metrics={"basis": "Ledger", "subspace_r2": round(st_s.subspace_r2, 4)},
                    is_hole=False, gloss=st_s.notes, layer=st_s.layer, sublayer=st_s.sublayer,
                    notes=f"[Ledger->DualLens] {st_s.notes}",
                ))
            for uid in st_s.units:
                base_u = str(uid).rstrip("+-")
                unit_to_stream[base_u] = nm_s
                parts_u = base_u.split()
                if len(parts_u) == 3 and parts_u[0].startswith("L"):
                    li_u = int(parts_u[0][1:])
                    if parts_u[1] == "OV" and "." in parts_u[2]:
                        hh_u, cc_u = (int(z) for z in parts_u[2].split(".", 1))
                        claimed_ov.add((li_u, hh_u, cc_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _ov_unit_dof(lst.layers[li_u], hh_u, cc_u)
                    elif parts_u[1] == "MLP":
                        mm_u = int(parts_u[2])
                        claimed_mlp.add((li_u, mm_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _mlp_unit_dof(lst.layers[li_u], mm_u)

    # Precompute tokenizer-derived ordered families & structural token classes once!
    ordered_families = _prepare_ordered_families(
        _build_ordered_token_families(V, decode_token, encode_token), x_tr, x_va
    )
    _fam_tids_t: list[torch.Tensor] = [
        torch.as_tensor(fam["tok_ids"], dtype=torch.long, device=dev)
        for fam in ordered_families
    ]
    raw_struct_classes = _build_structural_token_classes(V, decode_token)
    struct_classes: list[dict[str, Any]] = [
        {**sc_d, "tids_t": torch.as_tensor(sc_d["tok_ids"], dtype=torch.long, device=dev)}
        for sc_d in raw_struct_classes
    ]

    def _extract_fam_slice_from_sr(sr_t: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
        srf = sr_t.float()
        stds = srf.std(dim=-1, correction=0).cpu().numpy()
        f_mats = [srf.index_select(1, tids_t).cpu().numpy() for tids_t in _fam_tids_t]
        return stds, f_mats

    def _find_bridge_aligned_rep(
        layer_idx: int,
        sublayer_cur: str,
        w_read: np.ndarray,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        min_cos: float = 0.12,
        min_corr: float = 0.45,
    ) -> tuple[str, float] | None:
        """Bank-aware weight-space bridge alignment against committed upstream representations."""
        wn = float(np.linalg.norm(w_read))
        if wn < 1e-8 or not stream_info:
            return None
        a_f = a_tr.reshape(-1).astype(np.float32)
        an = float(np.linalg.norm(a_f)) + 1e-12
        best_m: tuple[str, float] | None = None
        best_sc = 0.0
        for sn, si in stream_info.items():
            wd_s = si.get("write_dir")
            if wd_s is None:
                continue
            sl_s = int(si.get("layer", -1))
            ssub_s = str(si.get("sublayer", ""))
            is_upstream = (sl_s < layer_idx) or (sl_s == layer_idx and ssub_s == "attn" and sublayer_cur == "mlp")
            if not is_upstream:
                continue
            # Block AttnRes bank-weight filter: skip dead early banks whose router weight < 0.01!
            bw_s = _bank_route_w(sl_s, layer_idx, sublayer_cur) if sl_s >= 0 else 1.0
            if bw_s < 0.01:
                continue
            wd_n = float(np.linalg.norm(wd_s))
            if wd_n < 1e-8:
                continue
            cos_w = abs(float(np.dot(w_read, wd_s) / (wn * wd_n)))
            if cos_w < min_cos:
                continue
            sf = si["act_tr"].reshape(-1).astype(np.float32)
            corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
            if corr_s < min_corr:
                continue
            mv = si["bool_va"]
            if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                sc_b = cos_w * corr_s * max(0.2, bw_s)
                if sc_b > best_sc:
                    best_sc = sc_b
                    best_m = (sn, cos_w)
        return best_m

    # =============================================================================================
    # FAMILY 0: Dynamic Block AttnRes Routers (`if` / `if~`)
    # =============================================================================================
    if lst.routing_block_size > 0:
        _lift_router_circuits(
            lst, base_run, x_tr, x_va,
            dev=dev, cfg=cfg,
            W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
            router_importance=router_importance,
            layer_range=(l_lo, l_hi),
            stream_info=stream_info, stream_exprs=stream_exprs,
            circuits=circuits, used_names=used_names,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            materialize_stream=_materialize_stream,
        )

    # =============================================================================================
    # FAMILY 1 & 2: bGDN Conv Window Lifter FIRST, then Remaining Individual OV-Channel Circuits!
    # =============================================================================================
    # --- Mechanism 3A: Bulk bGDN 4-Tap Conv Window / N-gram & Shifted-Composition Detector (R²-gated FIRST!) ---
    _lift_bgdn_conv_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
    )

    bgdn_state_candidates: list[dict[str, Any]] = []
    bgdn_ov_pool: dict[tuple[int, int, int], float] = {
        (l, h, c): sc for sc, l, h, c, mx in sel_ov_units
        if mx == "bgdn" and (l, h, c) not in claimed_ov
    }
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        ov_tr_np = _layer_act_cpu(l, "ov")[:vs].reshape(-1, ly.heads * ly.head_dim)
        kurt = _excess_kurtosis(ov_tr_np)
        rms = np.sqrt(np.mean(ov_tr_np ** 2, axis=0))
        k_score = rms * np.clip(kurt, 0.0, 250.0)
        for u in np.argsort(-k_score)[: max(2, min(6, ly.heads * ly.head_dim))].tolist():
            h, c = divmod(int(u), ly.head_dim)
            if (l, h, c) not in bgdn_ov_pool and (l, h, c) not in claimed_ov and rms[u] > 0.05 and kurt[u] >= 12.0:
                bgdn_ov_pool[(l, h, c)] = float(scores["ov"][l, h, c])

    bgdn_ov_s_top: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_s_spec: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_g_peaks: dict[tuple[int, int, int], list[int]] = {}
    bgdn_ov_s_vm: dict[tuple[int, int, int], tuple[float, list[np.ndarray]]] = {}
    bgdn_ov_s_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_ov_r_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_by_layer: dict[int, list[tuple[int, int]]] = {}
    for (l_i, h_i, c_i) in bgdn_ov_pool:
        bgdn_by_layer.setdefault(l_i, []).append((h_i, c_i))
    _ov_spec_max_toks = min(24, cfg.max_set_tokens + 4)
    _ov_top_k = min(6, V)
    for l_i, hcs in bgdn_by_layer.items():
        ly_i = lst.layers[l_i]
        W_v_l = np.stack([
            ly_i.ov[h_i, c_i, 1] * (float(ly_i.v_conv[h_i, c_i].sum()) if abs(float(ly_i.v_conv[h_i, c_i].sum())) > 1e-4 else 1.0)
            for h_i, c_i in hcs
        ], axis=0)
        W_g_l = np.stack([ly_i.ov[h_i, c_i, 0] for h_i, c_i in hcs], axis=0)
        W_o_l = np.stack([ly_i.ov[h_i, c_i, 2] for h_i, c_i in hcs], axis=0)
        sr_t = _s_read_batch_tensor(l_i, "attn", W_v_l)
        top_pos_np = torch.topk(sr_t, _ov_top_k, dim=-1, largest=True, sorted=True).indices.cpu().numpy()
        top_neg_np = torch.topk(sr_t, _ov_top_k, dim=-1, largest=False, sorted=True).indices.cpu().numpy()
        spec_list = _spectral_s_read_tokens_batch(sr_t, max_tokens=_ov_spec_max_toks) if V >= 64 else [([], []) for _ in hcs]
        fam_stds, fam_mats = _extract_fam_slice_from_sr(sr_t) if ordered_families else (None, None)
        del sr_t
        sr_g_t = _s_read_batch_tensor(l_i, "attn", W_g_l)
        g_pks_l = _extract_slens_peaks_batch(sr_g_t, max_tokens=min(16, cfg.max_set_tokens))
        del sr_g_t
        sw_t = _s_write_batch_tensor(l_i, "attn", W_o_l)
        sw_sharp_l = _select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del sw_t
        rw_t = _r_write_batch_tensor(l_i, "attn", W_o_l)
        rw_sharp_l = _select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del rw_t
        for idx_k, (h_i, c_i) in enumerate(hcs):
            key_u = (l_i, h_i, c_i)
            bgdn_ov_s_top[key_u] = (
                [int(z) for z in top_pos_np[idx_k].tolist()],
                [int(z) for z in top_neg_np[idx_k].tolist()],
            )
            bgdn_ov_s_spec[key_u] = spec_list[idx_k]
            bgdn_ov_g_peaks[key_u] = g_pks_l[idx_k][0]
            if fam_stds is not None and fam_mats is not None:
                bgdn_ov_s_vm[key_u] = (float(fam_stds[idx_k]), [fm[idx_k] for fm in fam_mats])
            bgdn_ov_s_sharp[key_u] = sw_sharp_l[idx_k]
            bgdn_ov_r_sharp[key_u] = rw_sharp_l[idx_k]

    for (l, h, c), sc_u in sorted(bgdn_ov_pool.items(), key=lambda kv: -kv[1]):
        ly = lst.layers[l]
        u = h * ly.head_dim + c
        act_all = _layer_act_cpu(l, "ov")[:, :, u]
        act_tr, act_va = act_all[:vs], act_all[vs:]
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])
        alpha_h = _layer_act_cpu(l, "alpha")[:, :, h]
        a_med = float(np.median(alpha_h[:vs]))
        v_lag, v_lf = _conv_lag_unit(ly.v_conv[h, c])
        v_conv_sum = float(ly.v_conv[h, c].sum())
        v_conv_sc = v_conv_sum if abs(v_conv_sum) > 1e-4 else 1.0

        # --- Detector B: Bipolar Two-Class State Machines on high-alpha bGDN OV Channels ---
        if a_med >= 0.80 and min(p_max, n_max) >= max(0.5, 0.30 * max(p_max, n_max)) and T >= 4:
            act_tr_prev = np.zeros_like(act_tr)
            act_tr_prev[:, 1:] = act_tr[:, :-1]
            innov_tr = act_tr - a_med * act_tr_prev
            pos_toks = _top_firing_tokens(innov_tr, x_tr, max_tokens=6)
            neg_toks = _top_firing_tokens(-innov_tr, x_tr, max_tokens=6)
            neg_toks = [t for t in neg_toks if t not in set(pos_toks)]
            if pos_toks and neg_toks:
                pos_tr = _fast_isin(x_tr, pos_toks, isin_lut)
                neg_tr = _fast_isin(x_tr, neg_toks, isin_lut)
                pos_va = _fast_isin(x_va, pos_toks, isin_lut)
                neg_va = _fast_isin(x_va, neg_toks, isin_lut)
                if pos_tr.any() and neg_tr.any() and pos_va.any() and neg_va.any():
                    a_eff = 1.0 if a_med >= 0.96 else float(_round_clean(a_med, tol=0.02))

                    def _sim_counter(p_m: np.ndarray, n_m: np.ndarray, dec_v: float) -> np.ndarray:
                        out_s = np.zeros_like(p_m, dtype=np.float32)
                        inp_s = p_m.astype(np.float32) - n_m.astype(np.float32)
                        out_s[:, 0] = inp_s[:, 0]
                        for ti in range(1, p_m.shape[1]):
                            out_s[:, ti] = dec_v * out_s[:, ti - 1] + inp_s[:, ti]
                        return out_s

                    def _sim_latch_b(p_m: np.ndarray, n_m: np.ndarray) -> np.ndarray:
                        out_s = np.zeros_like(p_m, dtype=np.float32)
                        w_m = p_m | n_m
                        cur = np.zeros(p_m.shape[0], dtype=np.float32)
                        for ti in range(p_m.shape[1]):
                            cur = np.where(w_m[:, ti], p_m[:, ti].astype(np.float32), cur)
                            out_s[:, ti] = cur
                        return out_s

                    s_cnt_tr = _sim_counter(pos_tr, neg_tr, a_eff)
                    s_lch_tr = _sim_latch_b(pos_tr, neg_tr)
                    r_cnt_tr = _corr(act_tr, s_cnt_tr)
                    r_lch_tr = _corr(act_tr, s_lch_tr)
                    if r_cnt_tr >= r_lch_tr:
                        sm_kind = "bipolar-counter"
                        s_tr_best = s_cnt_tr
                        s_va_best = _sim_counter(pos_va, neg_va, a_eff)
                        r_tr_b = r_cnt_tr
                        p_ex, n_ex = _in_set("in", pos_toks), _in_set("in", neg_toks)
                        step_ex = ["-", ["if", p_ex, 1, 0], ["if", n_ex, 1, 0]]
                        sm_ex: Any = ["prefix-sum", step_ex] if a_eff >= 0.999 else ["scan~", a_eff, step_ex]
                        sm_prefix = "depth"
                    else:
                        sm_kind = "bipolar-latch"
                        s_tr_best = s_lch_tr
                        s_va_best = _sim_latch_b(pos_va, neg_va)
                        r_tr_b = r_lch_tr
                        all_t = pos_toks + neg_toks
                        sm_ex = ["latch", _in_set("in", all_t), _in_set("in", pos_toks), "#f"]
                        sm_prefix = "mode"
                    r_va_b = _corr(act_va, s_va_best)
                    if r_tr_b >= 0.50 and r_va_b >= 0.50:
                        act_m_va = np.abs(s_va_best) > 0.25
                        if act_m_va.any() and (~act_m_va).any():
                            mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                            kl_on, kl_off = _val_kl_on_off(act_m_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                            b_dof_sm = _ov_unit_dof(ly, h, c)
                            e_dof_sm = shrdlu.expr_dof(sm_ex)
                            if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_sm < b_dof_sm:
                                cname = _slug_name(sm_prefix, [pos_toks[0], neg_toks[0]], decode_token, used_names)
                                gl = f"+{_gloss_tokens(pos_toks[:3], decode_token)} / -{_gloss_tokens(neg_toks[:3], decode_token)} (r_val={r_va_b:.2f})"
                                circuits.append(_CircuitEntry(
                                    name=cname, kind=sm_kind, expr=sm_ex,
                                    units=[f"L{l} OV {h}.{c}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof_sm, expr_dof=e_dof_sm,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={"basis": "S->S", "alpha_med": round(a_med, 3), "r_val": round(r_va_b, 3), "pos": pos_toks[:4], "neg": neg_toks[:4]},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[S->S] {sm_kind} ({gl})",
                                ))
                                stream_exprs.append((cname, sm_ex, sm_kind, gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_sm
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                stream_info[cname] = {
                                    "kind": "bool" if sm_kind == "bipolar-latch" else "real",
                                    "act_tr": s_tr_best, "act_va": s_va_best,
                                    "bool_tr": np.abs(s_tr_best) > 0.25, "bool_va": act_m_va,
                                    "gloss": gl, "layer": l, "sublayer": "attn",
                                }
                                continue

        # --- Detector A (OV): Ordered / Circular Value Manifold in S-space ---
        if ordered_families and (l, h, c) not in claimed_ov:
            sr_std_ov, sr_fams_ov = bgdn_ov_s_vm[(l, h, c)]
            vm_ov = _detect_value_manifold(
                None, act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_ov, sr_fam_vals=sr_fams_ov,
            )
            if vm_ov is not None:
                m_va_vm = vm_ov["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} OV {h}.{c}": mu_u})
                    b_dof_vm = _ov_unit_dof(ly, h, c)
                    e_dof_vm = shrdlu.expr_dof(vm_ov["expr"])
                    if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_ov['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_ov["kind"], expr=vm_ov["expr"],
                            units=[f"L{l} OV {h}.{c}"], layers=[l],
                            relp_score=sc_u, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_ov["family"], "mode": vm_ov["mode"], "weight_r2": vm_ov["weight_r2"], "val_corr": vm_ov["val_corr"]},
                            is_hole=False, gloss=vm_ov["gloss"], layer=l, sublayer="bgdn", head=h,
                            notes=f"[S->S] {vm_ov['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_ov["expr"], vm_ov["kind"], vm_ov["gloss"]))
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_vm
                        unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_ov["sym_tr"], "act_va": vm_ov["sym_va"],
                            "bool_tr": vm_ov["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_ov["gloss"], "layer": l, "sublayer": "attn",
                        }
                        continue

        s_top_pos, s_top_neg = bgdn_ov_s_top[(l, h, c)]
        s_spec_pos, s_spec_neg = bgdn_ov_s_spec[(l, h, c)]
        sw_pos_r, sw_neg_r = bgdn_ov_s_sharp[(l, h, c)]
        rw_pos_r, rw_neg_r = bgdn_ov_r_sharp[(l, h, c)]
        for sgn in pole_signs:
            a_tr_p = act_tr * sgn
            a_va_p = act_va * sgn
            wo_eff = ly.ov[h, c, 2] * sgn
            s_v_toks = s_top_pos if sgn > 0 else s_top_neg
            pol_s, tgt_s, ef_s, _ = sw_pos_r if sgn > 0 else sw_neg_r
            pol_r, tgt_r, ef_r, mean_r = rw_pos_r if sgn > 0 else rw_neg_r
            ov_basis = _classify_basis(False, pol_s, pol_r)

            trig0 = lift_ctx.top_firing_tokens(l, "ov", u, sgn, 0, a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            x_tr_lag = _lag_arr(x_tr, v_lag) if (1 <= v_lag < T) else x_tr
            trig_lag = (
                lift_ctx.top_firing_tokens(l, "ov", u, sgn, v_lag, a_tr_p, x_tr_lag, max_tokens=cfg.max_set_tokens)
                if (1 <= v_lag < T)
                else []
            )

            # --- Sub-family 1a: Conjunctive Conv Bigram (R²-gated: beats lag & lag-0 by +0.06, r2_tr>=0.20, r2_va>=0.14!) ---
            if 1 <= v_lag < T and v_lf >= 0.65 and trig_lag and trig0:
                x_va_lag = _lag_arr(x_va, v_lag)
                lag_m_tr = _fast_isin(x_tr_lag, trig_lag[:4], isin_lut)
                cur_m_tr = _fast_isin(x_tr, trig0[:4], isin_lut)
                conj_tr = lag_m_tr & cur_m_tr
                conj_va = _fast_isin(x_va_lag, trig_lag[:4], isin_lut) & _fast_isin(x_va, trig0[:4], isin_lut)
                if conj_tr.sum() >= 2 and conj_va.sum() >= 2 and (~conj_va).any():
                    y_bi = a_tr_p.reshape(-1).astype(np.float64)
                    yc_bi = y_bi - y_bi.mean()
                    yss_bi = float(np.dot(yc_bi, yc_bi))
                    N_bi = int(y_bi.size)
                    r2_conj_tr = _bin_pos_r2(int(conj_tr.sum()), float(yc_bi[conj_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_lag_tr = _bin_pos_r2(int(lag_m_tr.sum()), float(yc_bi[lag_m_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_0_tr = _bin_pos_r2(int(cur_m_tr.sum()), float(yc_bi[cur_m_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_conj_va = _heldout_r2_1d(conj_tr.astype(np.float64), a_tr_p, conj_va.astype(np.float64), a_va_p)
                    m_in_va = float(a_va_p[conj_va].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~conj_va])))
                    if (
                        r2_conj_tr >= max(0.20, max(r2_lag_tr, r2_0_tr) + 0.06)
                        and r2_conj_va >= 0.14
                        and m_in_va > 4.0 * (m_out_va + 1e-4)
                    ):
                        off_val = float(act_tr[~conj_tr].mean()) if (~conj_tr).any() else float(act_tr.mean())
                        mu_u = torch.full((1, T), off_val, device=dev, dtype=dt)
                        kl_on, kl_off = _val_kl_on_off(conj_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                        if skip_causal or kl_on > max(1e-5, 1.4 * kl_off):
                            ex = ["and", _in_set(["prev", "in", v_lag], trig_lag[:4]), _in_set("in", trig0[:4])]
                            b_dof = _ov_unit_dof(ly, h, c)
                            e_dof = shrdlu.expr_dof(ex)
                            if e_dof < b_dof:
                                cname = _slug_name("bigram", [trig_lag[0], trig0[0]], decode_token, used_names)
                                gl = f"{_gloss_tokens(trig_lag[:3], decode_token)} -> {_gloss_tokens(trig0[:3], decode_token)}"
                                sc_ex = None
                                if pol_r in ("boost", "suppress") and tgt_r:
                                    w_eff = _round_clean(abs(float(a_tr_p[conj_tr].mean()) * mean_r / max(rho_out_tr, 1e-6)))
                                    if float(w_eff) > 0.05:
                                        sc_ex = _vote_rule(cname, tgt_r, w_eff, pol=pol_r)
                                        gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                                        combine_rules.append((sc_ex, _gloss_tokens(tgt_r[:4], decode_token)))
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="bigram", expr=ex, score_expr=sc_ex,
                                    units=[f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof, expr_dof=e_dof,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={
                                        "basis": ov_basis, "v_lag": v_lag, "v_lag_frac": round(v_lf, 3),
                                        "r2_tr": round(r2_conj_tr, 4), "r2_va": round(r2_conj_va, 4),
                                        "s_v": s_v_toks[:4], "s_out": tgt_s[:4], "s_energy": round(ef_s, 3),
                                        "r_out": tgt_r[:4], "r_energy": round(ef_r, 3),
                                    },
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[{ov_basis}] conjunctive lag-{v_lag} OV bigram ({gl})",
                                ))
                                stream_exprs.append((cname, ex, "bigram", gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                # Store exact symbolic simulation (NEVER raw neural activations!)
                                stream_info[cname] = {
                                    "kind": "bool",
                                    "act_tr": conj_tr.astype(np.float64), "act_va": conj_va.astype(np.float64),
                                    "bool_tr": conj_tr, "bool_va": conj_va, "gloss": gl,
                                    "layer": l, "sublayer": "attn",
                                }
                                continue

            # --- Sub-family 1b: Monosemantic Decaying State / Topic / Syntactic OV Channel ---
            if not trig0 and V >= 64:
                eff_pos = (sgn > 0) == (v_conv_sc > 0)
                spec_ov = s_spec_pos if eff_pos else s_spec_neg
                if spec_ov:
                    trig0 = spec_ov
            if trig0:
                va_in = _fast_isin(x_va, trig0, isin_lut)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        bgdn_state_candidates.append({
                            "l": l, "h": h, "c": c, "u": u, "sgn": sgn, "sc": sc_u,
                            "a_med": a_med, "v_lag": v_lag, "v_lf": v_lf,
                            "trig": trig0, "g_toks": bgdn_ov_g_peaks.get((l, h, c), []),
                            "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                            "s_v": s_v_toks, "act_tr": a_tr_p, "act_va": a_va_p,
                            "wo": wo_eff, "dof": _ov_unit_dof(ly, h, c),
                        })

    # Vectorized cosine clustering for monosemantic bGDN OV channels across heads & layers!
    # Competes 4 exact v4 hypotheses on `[:vs]`/`[vs:]` by R²: (a) lag-0, (b) lag-k, (c) innov scan~, (d) W_g-gated scan~!
    if bgdn_state_candidates:
        n_sc_c = len(bgdn_state_candidates)
        vecs_sc = np.stack([c["act_tr"].reshape(-1) for c in bgdn_state_candidates], axis=0).astype(np.float32)
        extra_sc = np.zeros((n_sc_c, n_sc_c), dtype=bool)
        for i in range(n_sc_c):
            si_t = set(bgdn_state_candidates[i]["trig"])
            ai = bgdn_state_candidates[i]["a_med"]
            for j in range(i + 1, n_sc_c):
                if abs(ai - bgdn_state_candidates[j]["a_med"]) < 0.15:
                    sj_t = set(bgdn_state_candidates[j]["trig"])
                    if len(si_t & sj_t) / max(1, min(len(si_t), len(sj_t))) >= 0.50:
                        extra_sc[i, j] = extra_sc[j, i] = True
        sc_groups = _cluster_cosine_fast(vecs_sc, 0.55, signed=True, extra_adj=extra_sc)
        pending_sc: list[dict[str, Any]] = []
        for g_idx in sc_groups:
            grp = [bgdn_state_candidates[k] for k in g_idx]
            trig_merged: list[int] = []
            g_toks_merged: list[int] = []
            for g in grp:
                for t in g["trig"]:
                    if t not in trig_merged:
                        trig_merged.append(t)
                for gt in g.get("g_toks", ()):
                    if gt not in g_toks_merged:
                        g_toks_merged.append(gt)
            trig_merged = trig_merged[: cfg.max_set_tokens]
            g_toks_merged = g_toks_merged[: min(8, cfg.max_set_tokens)]
            tr_in_ov = _fast_isin(x_tr, trig_merged, isin_lut)
            va_in = _fast_isin(x_va, trig_merged, isin_lut)
            if not (tr_in_ov.any() and va_in.any() and (~va_in).any()):
                continue

            grp_act_tr = np.mean([g["act_tr"] for g in grp], axis=0).astype(np.float64)
            grp_act_va = np.mean([g["act_va"] for g in grp], axis=0).astype(np.float64)
            y_sc_f = grp_act_tr.reshape(-1)
            yc_sc = y_sc_f - y_sc_f.mean()
            yss_sc = float(np.dot(yc_sc, yc_sc))
            if yss_sc < 1e-10:
                continue

            # Hypothesis (a): lag-0 instantaneous `(in? in trig_merged)`
            f_a_tr = tr_in_ov.astype(np.float64)
            f_a_va = va_in.astype(np.float64)
            r2_a_tr = _unsigned_r2_1d(f_a_tr, yc_sc, yss_sc)
            r2_a_va = _heldout_r2_1d(f_a_tr, grp_act_tr, f_a_va, grp_act_va)
            best_inst = ("feature", "feat", _in_set("in", trig_merged), f_a_tr, f_a_va, tr_in_ov, va_in, trig_merged, r2_a_tr, r2_a_va)

            # Hypothesis (b): lag-k instantaneous `(in? (prev in k) trig_k)`
            v_lag_g = int(grp[0]["v_lag"])
            if 1 <= v_lag_g < T:
                x_tr_lk = _lag_arr(x_tr, v_lag_g)
                trig_k = _top_firing_tokens(grp_act_tr, x_tr_lk, max_tokens=cfg.max_set_tokens)
                if trig_k:
                    tr_k = _fast_isin(x_tr_lk, trig_k, isin_lut)
                    va_k = _fast_isin(_lag_arr(x_va, v_lag_g), trig_k, isin_lut)
                    if tr_k.any() and va_k.any() and (~va_k).any():
                        f_b_tr, f_b_va = tr_k.astype(np.float64), va_k.astype(np.float64)
                        r2_b_tr = _unsigned_r2_1d(f_b_tr, yc_sc, yss_sc)
                        r2_b_va = _heldout_r2_1d(f_b_tr, grp_act_tr, f_b_va, grp_act_va)
                        if r2_b_va > best_inst[9] + 0.01 and r2_b_tr > best_inst[8]:
                            best_inst = ("feature", "feat", _in_set(["prev", "in", v_lag_g], trig_k), f_b_tr, f_b_va, tr_k, va_k, trig_k, r2_b_tr, r2_b_va)

            # Hypotheses (c) & (d): innovation-triggered `scan~` and `W_g`-output-gated `scan~`
            a_med_g = float(np.median([g["a_med"] for g in grp]))
            dec_c = round(min(0.994, max(0.05, float(a_med_g))), 3)  # NEVER snap >=0.99 to 1!
            best_scan: tuple[Any, ...] | None = None
            if a_med_g >= 0.35 and T >= 2:
                prev_tr = np.zeros_like(grp_act_tr)
                prev_tr[:, 1:] = grp_act_tr[:, :-1]
                innov_tr = grp_act_tr - dec_c * prev_tr
                trig_innov = _top_firing_tokens(innov_tr, x_tr, max_tokens=cfg.max_set_tokens) or trig_merged
                in_tr_i = _fast_isin(x_tr, trig_innov, isin_lut)
                in_va_i = _fast_isin(x_va, trig_innov, isin_lut)
                if in_tr_i.any() and in_va_i.any():
                    f_c_tr = _sim_accum_decay(dec_c, in_tr_i.astype(np.float64))
                    f_c_va = _sim_accum_decay(dec_c, in_va_i.astype(np.float64))
                    r2_c_tr = _unsigned_r2_1d(f_c_tr, yc_sc, yss_sc)
                    r2_c_va = _heldout_r2_1d(f_c_tr, grp_act_tr, f_c_va, grp_act_va)
                    ex_c: Any = ["scan~", dec_c, ["if", _in_set("in", trig_innov), 1.0, 0.0]]
                    best_scan = ("topic-state", "ctx", ex_c, f_c_tr, f_c_va, f_c_tr > 0.1, f_c_va > 0.1, trig_innov, r2_c_tr, r2_c_va)

                    # Hypothesis (d): output-gated decay `(if (in? in g_toks) (scan~ dec ...) 0.0)`
                    if g_toks_merged:
                        g_tr = _fast_isin(x_tr, g_toks_merged, isin_lut)
                        g_va = _fast_isin(x_va, g_toks_merged, isin_lut)
                        if g_tr.any() and (~g_tr).any() and g_va.any() and (~g_va).any():
                            f_d_tr = np.where(g_tr, f_c_tr, 0.0)
                            f_d_va = np.where(g_va, f_c_va, 0.0)
                            r2_d_tr = _unsigned_r2_1d(f_d_tr, yc_sc, yss_sc)
                            r2_d_va = _heldout_r2_1d(f_d_tr, grp_act_tr, f_d_va, grp_act_va)
                            if r2_d_va > r2_c_va + 0.02 and r2_d_tr > r2_c_tr + 0.02:
                                ex_d: Any = ["if", _in_set("in", g_toks_merged), ex_c, 0.0]
                                best_scan = ("topic-state", "ctx", ex_d, f_d_tr, f_d_va, f_d_tr > 0.1, f_d_va > 0.1, trig_innov, r2_d_tr, r2_d_va)

            # Emit `scan~` (`topic-state`) ONLY when it beats instantaneous by `>= +0.05 R²`; else emit `feature`!
            if (
                best_scan is not None
                and best_scan[8] >= best_inst[8] + 0.05
                and best_scan[9] >= best_inst[9] + 0.05
            ):
                ckind, pref, ex, best_f_tr, best_f_va, best_m_tr, best_m_va, best_trig, best_r2_tr, best_r2_va = best_scan
            else:
                ckind, pref, ex, best_f_tr, best_f_va, best_m_tr, best_m_va, best_trig, best_r2_tr, best_r2_va = best_inst

            if best_r2_tr < 0.18 or best_r2_va < 0.14 or not (best_m_va.any() and (~best_m_va).any()):
                continue

            b_dof = sum(g["dof"] for g in grp)
            e_dof = shrdlu.expr_dof(ex)
            if e_dof >= b_dof:
                continue

            ab_grp = {}
            for g in grp:
                ov_tr_u = _layer_act_cpu(g["l"], "ov")[:vs, :, g["u"]]
                off_val = float(ov_tr_u[~best_m_tr].mean()) if (~best_m_tr).any() else float(ov_tr_u.mean())
                ab_grp[f"L{g['l']} OV {g['h']}.{g['c']}"] = torch.full((1, T), off_val, device=dev, dtype=dt)
            kl_on, kl_off = _val_kl_on_off(best_m_va, ablate=ab_grp)
            if not skip_causal and kl_on <= max(1e-5, 1.25 * kl_off):
                continue

            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][best_m_tr].mean()) if best_m_tr.any() else 1.0
                w_s_sum += a_sc * _s_write_dvec(g["l"], "attn", g["wo"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "attn", g["wo"])
            pending_sc.append({
                "grp": grp, "ckind": ckind, "pref": pref, "ex": ex,
                "best_f_tr": best_f_tr, "best_f_va": best_f_va,
                "best_m_tr": best_m_tr, "best_m_va": best_m_va,
                "best_trig": best_trig, "r2_tr": best_r2_tr, "r2_va": best_r2_va,
                "a_med_g": a_med_g, "dec_c": dec_c, "b_dof": b_dof, "e_dof": e_dof,
                "kl_on": kl_on, "kl_off": kl_off, "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })

        if pending_sc:
            sc_s_sharps = _batch_sharp_dvecs(W_E_dt, [p["w_s_sum"] for p in pending_sc], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            sc_r_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_sc], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            for p_it, (pol_sg, tgt_sg, ef_sg, _), (pol_g, tgt_g, ef_g, mean_g) in zip(pending_sc, sc_s_sharps, sc_r_sharps):
                grp = p_it["grp"]
                ckind = p_it["ckind"]
                grp_basis = _classify_basis(False, pol_sg, pol_g)
                cname = _slug_name(p_it["pref"], p_it["best_trig"], decode_token, used_names)
                gl = _gloss_tokens(p_it["best_trig"][:4], decode_token)
                sc_ex_g = None
                if pol_g in ("boost", "suppress") and tgt_g:
                    acc_scale = 1.0
                    if ckind == "topic-state":
                        p_trig = float(p_it["best_m_tr"].mean())
                        eff_len = min(float(T), 1.0 / max(1e-3, 1.0 - p_it["dec_c"]))
                        acc_scale = max(1.0, p_trig * eff_len)
                    w_eff = _round_clean(abs(mean_g / (max(rho_out_tr, 1e-6) * acc_scale)))
                    if float(w_eff) > 0.05:
                        sc_ex_g = _vote_rule(cname, tgt_g, w_eff, pol=pol_g, is_real=(ckind == "topic-state"))
                        gl += f" => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                        combine_rules.append((sc_ex_g, _gloss_tokens(tgt_g[:4], decode_token)))
                u_ids = [f"L{g['l']} OV {g['h']}.{g['c']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind=ckind, expr=p_it["ex"], score_expr=sc_ex_g, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                    ablate_kl=round(p_it["kl_on"], 5), control_kl=round(p_it["kl_off"], 5),
                    metrics={
                        "basis": grp_basis, "alpha_med": round(p_it["a_med_g"], 4), "n_units": len(grp),
                        "r2_tr": round(p_it["r2_tr"], 4), "r2_va": round(p_it["r2_va"], 4),
                        "s_out": tgt_sg[:5], "s_energy": round(ef_sg, 3),
                        "r_out": tgt_g[:5], "r_energy": round(ef_g, 3),
                    },
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="bgdn",
                    head=grp[0]["h"] if len(grp) == 1 else None,
                    notes=f"[{grp_basis}] monosemantic {ckind} ({len(grp)} OV units, α={p_it['a_med_g']:.3f}): {gl}",
                ))
                stream_exprs.append((cname, p_it["ex"], ckind, gl))
                # Store exact symbolic simulation (NEVER raw neural activations!)
                stream_info[cname] = {
                    "kind": "real" if ckind == "topic-state" else "bool",
                    "act_tr": p_it["best_f_tr"], "act_va": p_it["best_f_va"],
                    "bool_tr": p_it["best_m_tr"], "bool_va": p_it["best_m_va"], "gloss": gl,
                    "decay": float(p_it["dec_c"]) if ckind == "topic-state" else 0.0,
                    "layer": lyrs[0], "sublayer": "attn",
                }
                for g in grp:
                    claimed_ov.add((g["l"], g["h"], g["c"]))
                    lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['c']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} OV {g['h']}.{g['c']}"] = cname

    # =============================================================================================
    # FAMILY 3: bGDN QK-Slot Associative Memory, Stateless Shift, Sharp-Reset Latch & Multi-Channel EMA
    # =============================================================================================
    bgdn_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum() + scores["alpha"][l, h] + scores["beta"][l, h])
            if sc > 0:
                bgdn_head_rank.append((sc, l, h))
    bgdn_head_rank.sort(key=lambda z: -z[0])
    tril_past = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]

    for sc_h, l, h in bgdn_head_rank[:top_k_qk_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        alpha = _layer_act_cpu(l, "alpha")[:, :, h]
        beta = _layer_act_cpu(l, "beta")[:, :, h]
        a_med = float(np.median(alpha[:vs]))
        a_q05 = float(np.quantile(alpha[:vs], 0.05))
        b_q95 = float(np.quantile(beta[:vs], 0.95))

        # Stateless shift (per-channel lag!)
        v_lags = [_conv_lag_unit(ly.v_conv[h, c]) for c in range(D)]
        v_active_e = np.sum(ly.v_conv[h].astype(np.float64) ** 2, axis=0)
        dom_v_lag = int(len(v_active_e) - 1 - int(np.argmax(v_active_e))) if float(v_active_e.sum()) > 1e-12 else 0
        dom_v_ch = [c for c, (vl, vf) in enumerate(v_lags) if vl == dom_v_lag and vf >= 0.70 and (l, h, c) not in claimed_ov]
        if a_med < 0.12 and 1 <= dom_v_lag < T and len(dom_v_ch) >= max(1, D // 4):
            ab_kl = 1.0
            if not skip_causal:
                ov_tr = base_run.layers[l]["ov"][:vs]
                ab_ch = {f"L{l} OV {h}.{c}": ov_tr[:, :, h * D + c].mean(dim=0, keepdim=True) for c in dom_v_ch}
                ab_kl, _ = _val_kl_stats(ablate=ab_ch, mask=pm_val, need_tail=False)
            if skip_causal or ab_kl > 1e-4:
                ex = ["prev", "in", dom_v_lag]
                b_dof_s = sum(_ov_unit_dof(ly, h, c) for c in dom_v_ch)
                e_dof_s = shrdlu.expr_dof(ex)
                if e_dof_s < b_dof_s:
                    cname = _slug_name(f"prev{dom_v_lag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in dom_v_ch]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="shift", expr=ex, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_s, expr_dof=e_dof_s,
                        ablate_kl=round(ab_kl, 5), metrics={"v_lag": dom_v_lag, "n_channels": len(dom_v_ch), "alpha_med": round(a_med, 4)},
                        is_hole=False, gloss=f"lag-{dom_v_lag} token shift", layer=l, sublayer="bgdn", head=h,
                        notes=f"stateless lag-{dom_v_lag} conv shift ({len(dom_v_ch)}/{D} OV channels, α={a_med:.3f})",
                    ))
                    stream_exprs.append((cname, ex, "shift", f"lag-{dom_v_lag} token shift"))
                    for c in dom_v_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Multi-channel decaying `vec` `ema` scan `(ema dec (one-hot in))` on unclaimed decaying OV banks (works for ALL V!)
        uncl_ch = [c for c in range(D) if (l, h, c) not in claimed_ov and ly.ov[h, c, 2].any()]
        if 0.35 <= a_med <= 0.985 and float(np.std(alpha[:vs])) < 0.08 and len(uncl_ch) >= max(4, D // 3):
            dec_e = round(min(0.994, max(0.35, float(a_med))), 3)
            # Compute `ema_d` directly in R^d via `W_E[x]` + rank-r projection (ZERO `[B, T, V]` allocation!)
            W_E_np = lst.embed.astype(np.float32)
            e_tr_d = W_E_np[x_tr]
            e_va_d = W_E_np[x_va]
            ema_d_tr = np.empty_like(e_tr_d)
            ema_d_va = np.empty_like(e_va_d)
            ema_d_tr[:, 0] = (1.0 - dec_e) * e_tr_d[:, 0]
            ema_d_va[:, 0] = (1.0 - dec_e) * e_va_d[:, 0]
            for ti in range(1, T):
                ema_d_tr[:, ti] = dec_e * ema_d_tr[:, ti - 1] + (1.0 - dec_e) * e_tr_d[:, ti]
                ema_d_va[:, ti] = dec_e * ema_d_va[:, ti - 1] + (1.0 - dec_e) * e_va_d[:, ti]
            E_tr_flat = ema_d_tr.reshape(-1, d).astype(np.float64)
            E_va_flat = ema_d_va.reshape(-1, d).astype(np.float64)
            r_proj = min(d, max(8, len(uncl_ch)), 32)
            if r_proj < d:
                _, _, Vt_e = np.linalg.svd(E_tr_flat - E_tr_flat.mean(axis=0, keepdims=True), full_matrices=False)
                U_r = Vt_e[:r_proj].T
                X_ema_tr, X_ema_va = E_tr_flat @ U_r, E_va_flat @ U_r
            else:
                X_ema_tr, X_ema_va = E_tr_flat, E_va_flat
            ov_h_all = _layer_act_cpu(l, "ov")[:, :, h * D : (h + 1) * D][:, :, uncl_ch]
            pred_ov_va, _ = _fit_linear_proj(
                X_ema_tr, ov_h_all[:vs].reshape(-1, len(uncl_ch)), X_ema_va, ridge=1e-2
            )
            r2_ema = _r2_multi(ov_h_all[vs:].reshape(-1, len(uncl_ch)), pred_ov_va)
            if r2_ema >= 0.72:
                ab_kl_e = 1.0
                if not skip_causal:
                    ov_tr_t = base_run.layers[l]["ov"][:vs]
                    ab_e = {f"L{l} OV {h}.{c}": ov_tr_t[:, :, h * D + c].mean(dim=0, keepdim=True) for c in uncl_ch}
                    ab_kl_e, _ = _val_kl_stats(ablate=ab_e, mask=pm_val, need_tail=False)
                ex_ema = ["ema", dec_e, ["one-hot", "in"]] if C == V else ["ema", dec_e, ["one-hot", "in", V]]
                b_dof_e = sum(_ov_unit_dof(ly, h, c) for c in uncl_ch)
                e_dof_e = shrdlu.expr_dof(ex_ema)
                if (skip_causal or ab_kl_e > 1e-4) and e_dof_e < b_dof_e:
                    cname = _slug_name("ema-tok", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in uncl_ch]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="vec-ema", expr=ex_ema, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_e, expr_dof=e_dof_e,
                        ablate_kl=round(ab_kl_e, 5),
                        metrics={"decay": dec_e, "n_channels": len(uncl_ch), "val_r2": round(r2_ema, 3)},
                        is_hole=False, gloss=f"multi-channel token EMA (decay={dec_e}, R²={r2_ema:.2f})",
                        layer=l, sublayer="bgdn", head=h,
                        notes=f"multi-channel vec ema ({len(uncl_ch)}/{D} OV chs, dec={dec_e}, val_r2={r2_ema:.3f})",
                    ))
                    stream_exprs.append((cname, ex_ema, "vec-ema", f"multi-channel token EMA (dec={dec_e})"))
                    for c in uncl_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Sharp-reset write-gated latch (`alpha -> 0` with `beta` active on trigger tokens)
        if a_q05 < 0.12 and a_med > 0.65:
            uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
            means = np.bincount(inv.reshape(-1), weights=alpha[:vs].reshape(-1)) / np.maximum(cnts, 1)
            rst = sorted(
                [(int(t), int(c), float(m)) for t, c, m in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()) if c >= 2 and m < 0.18],
                key=lambda z: (-z[1], z[2]),
            )
            trig_ids = [z[0] for z in rst[: cfg.max_set_tokens]]
            if trig_ids:
                tm_va = _fast_isin(x_va, trig_ids, isin_lut)
                if tm_va.any() and (~tm_va).any():
                    a_on, a_off = float(alpha[vs:][tm_va].mean()), float(alpha[vs:][~tm_va].mean())
                    b_on, b_off = float(beta[vs:][tm_va].mean()), float(beta[vs:][~tm_va].mean())
                    if a_on < 0.25 and a_off > 0.55 and b_on >= 0.30 and b_on >= 0.50 * b_off:
                        sym_kl, ctrl_kl = 0.0, 1.0
                        if not skip_causal:
                            a_hi = float(np.median(alpha[:vs][~_fast_isin(x_tr, trig_ids, isin_lut)]))
                            a_sym = np.where(tm_va, 0.0, a_hi).astype(np.float32)
                            ctrl_m = rng.permutation(tm_va.reshape(-1)).reshape(tm_va.shape)
                            a_ctrl = np.where(ctrl_m, 0.0, a_hi).astype(np.float32)
                            sym_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=dev)}, mask=pm_val, need_tail=False)
                            ctrl_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=dev)}, mask=pm_val, need_tail=False)
                        if skip_causal or (sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50):
                            v_src: Any = ["prev", "in", dom_v_lag] if (1 <= dom_v_lag < T and len(dom_v_ch) >= D // 2) else "in"
                            ex = ["latch", _in_set("in", trig_ids), v_src, "'none"]
                            b_dof_l = _head_bank_dof(ly, h)
                            e_dof_l = shrdlu.expr_dof(ex)
                            if e_dof_l < b_dof_l:
                                cname = _slug_name("latch", trig_ids, decode_token, used_names)
                                gl = _gloss_tokens(trig_ids[:4], decode_token)
                                u_ids = [f"L{l} ALPHA {h}", f"L{l} BETA {h}"] + [f"L{l} OV {h}.{c}" for c in range(D) if ly.ov[h, c, 2].any()]
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="latch", expr=ex, units=u_ids, layers=[l],
                                    relp_score=sc_h, bank_dof=b_dof_l, expr_dof=e_dof_l,
                                    causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5),
                                    metrics={"val_alpha_on": round(a_on, 4), "val_beta_on": round(b_on, 4)},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"write-gated sharp-reset latch ({gl}, c_kl={sym_kl:.4f} vs ctrl={ctrl_kl:.4f})",
                                ))
                                stream_exprs.append((cname, ex, "latch", gl))
                                lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_l
                                for c in range(D):
                                    claimed_ov.add((l, h, c))
                                continue

        # Associative QK-slot circuit (reusing cached `lift_ctx.bgdn_slot_ov(l)`!)
        q_e_tap = np.sum(ly.q_conv[h].astype(np.float64) ** 2, axis=0)
        k_e_tap = np.sum(ly.k_conv[h].astype(np.float64) ** 2, axis=0)
        q_lag = int(len(q_e_tap) - 1 - int(np.argmax(q_e_tap))) if float(q_e_tap.sum()) > 1e-12 else 0
        k_lag = int(len(k_e_tap) - 1 - int(np.argmax(k_e_tap))) if float(k_e_tap.sum()) > 1e-12 else 0
        if q_lag < T and k_lag < T and dom_v_lag < T:
            qr = _layer_act_cpu(l, "q_routed")[:, :, h]
            kh = _layer_act_cpu(l, "k")[:, :, h]
            qt_tr, kt_tr = _lag_arr(x_tr, q_lag), _lag_arr(x_tr, k_lag)
            eq_tr = (qt_tr[:, :, None] == kt_tr[:, None, :]) & (qt_tr[:, :, None] >= 0) & tril_past
            neq_tr = (~eq_tr) & tril_past
            qt_va, kt_va = _lag_arr(x_va, q_lag), _lag_arr(x_va, k_lag)
            eq_va = (qt_va[:, :, None] == kt_va[:, None, :]) & (qt_va[:, :, None] >= 0) & tril_past
            neq_va = (~eq_va) & tril_past
            if eq_tr.sum() >= 8 and eq_va.sum() >= 8 and neq_va.sum() >= 20:
                dots_tr = np.matmul(qr[:vs], np.swapaxes(kh[:vs], -1, -2))
                dots_va = np.matmul(qr[vs:], np.swapaxes(kh[vs:], -1, -2))
                diff_tr = float(dots_tr[eq_tr].mean() - dots_tr[neq_tr].mean())
                diff_va = float(dots_va[eq_va].mean() - dots_va[neq_va].mean())
                z_kv = abs(diff_va) / (float(dots_va[neq_va].std()) + 1e-6)
                if diff_tr * diff_va > 0 and z_kv >= 2.2 and abs(diff_va) >= 0.12:
                    nw_kl = 1.0
                    if not skip_causal:
                        nw_kl, _ = _val_kl_stats(
                            ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=dev, dtype=torch.float32)},
                            mask=pm_val, need_tail=False,
                        )
                    if skip_causal or nw_kl > 1e-4:
                        s_ov_all = lift_ctx.bgdn_slot_ov(l)
                        if s_ov_all is not None:
                            slot_ov = s_ov_all[h]
                            slot_e = slot_ov.sum(axis=1)
                            ov_e = slot_ov.sum(axis=0)
                            top_slots = [int(c) for c in np.argsort(-slot_e)[: max(4, D // 4)] if slot_e[c] > 0.05 * max(float(slot_e.max()), 1e-12)]
                            top_ovs = [int(c) for c in np.argsort(-ov_e)[: max(4, D // 2)] if ov_e[c] > 0.05 * max(float(ov_e.max()), 1e-12)]
                        else:
                            top_slots = list(range(min(4, D)))
                            top_ovs = [c for c in range(D) if ly.ov[h, c, 2].any()]

                        vt_tr = _lag_arr(x_tr, dom_v_lag)
                        idx_k = np.arange(T, dtype=np.int64)[None, None, :]
                        last_m_tr = np.where(eq_tr, idx_k, -1).max(axis=-1)
                        has_kv_tr = last_m_tr >= 0
                        polarity = "neutral"
                        w_kv_eff = 1.0
                        if has_kv_tr.any() and top_ovs:
                            ov_tr_kv = _layer_act_cpu(l, "ov")[:vs, :, h * D : (h + 1) * D].astype(np.float64)
                            Wo_sel = ly.ov[h, top_ovs, 2].astype(np.float64)
                            Wo_kv = (Wo_sel @ rs_lenses.R_attn[l].T) if rs_lenses is not None else (Wo_sel * _bank_readout_w(l))
                            b_i, t_i = np.where(has_kv_tr)
                            ret_tok = vt_tr[b_i, last_m_tr[b_i, t_i]]
                            val_m = (ret_tok >= 0) & (ret_tok < C)
                            if val_m.any():
                                w_kv = (ov_tr_kv[:, :, top_ovs] @ Wo_kv)[b_i[val_m], t_i[val_m]]
                                kv_dots = np.sum(w_kv * W_U_np[ret_tok[val_m]], axis=-1)
                                pr_kv = float((kv_dots > 0).mean())
                                dm_kv = float(kv_dots.mean())
                                if pr_kv >= max(0.55, cfg.min_copy_boost) and dm_kv > 0:
                                    polarity = "copy"
                                    w_kv_eff = float(_round_clean(max(0.1, dm_kv / max(rho_out_tr, 1e-6))))
                                elif pr_kv <= 0.35 and dm_kv < 0:
                                    polarity = "suppress"
                                    w_kv_eff = float(_round_clean(max(0.1, -dm_kv / max(rho_out_tr, 1e-6))))
                        k_ex: Any = ["prev", "in", k_lag] if k_lag > 0 else "in"
                        v_ex: Any = ["prev", "in", dom_v_lag] if dom_v_lag > 0 else "in"
                        q_ex: Any = ["prev", "in", q_lag] if q_lag > 0 else "in"
                        dec = _round_clean(a_med, tol=0.02)
                        is_hard_kv = float(dec) >= 0.98
                        if is_hard_kv:
                            ex_kv: Any = ["dict-lookup", k_ex, v_ex, q_ex, "'none"]
                        elif C == V:
                            ex_kv = ["ref", ["scan-dict~", dec, k_ex, ["one-hot", v_ex]], q_ex]
                        else:
                            ex_kv = ["dict-lookup", k_ex, v_ex, q_ex, "'none"]
                            is_hard_kv = True
                        b_dof_kv = _head_bank_dof(ly, h)
                        e_dof_kv = shrdlu.expr_dof(ex_kv)
                        if e_dof_kv < b_dof_kv:
                            cname = _slug_name("kv-mem", [], decode_token, used_names)
                            u_ids = [f"L{l} QK {h}.{c}" for c in top_slots] + [f"L{l} OV {h}.{c}" for c in top_ovs]
                            sc_kv = None
                            if C >= V and polarity in ("copy", "suppress"):
                                if is_hard_kv:
                                    sc_kv = _score_copy_expr(cname, w_kv_eff, polarity=polarity)
                                else:
                                    w_s = w_kv_eff if polarity == "copy" else _round_clean(-abs(w_kv_eff))
                                    sc_kv = ["*", cname, w_s]
                                combine_rules.append((sc_kv, f"associative {polarity}"))
                            circuits.append(_CircuitEntry(
                                name=cname, kind="kv-get", expr=ex_kv, score_expr=sc_kv, units=u_ids, layers=[l],
                                relp_score=sc_h, bank_dof=b_dof_kv, expr_dof=e_dof_kv,
                                ablate_kl=round(nw_kl, 5),
                                metrics={"kv_z": round(z_kv, 2), "n_slots": len(top_slots), "n_ov": len(top_ovs), "readout_polarity": polarity, "beta_q95": round(b_q95, 2)},
                                is_hole=False, gloss=f"associative memory ({len(top_slots)} QK slots -> {len(top_ovs)} OV, {polarity})",
                                layer=l, sublayer="bgdn", head=h,
                                notes=f"QK-slot dict-lookup/scan-dict~ ({polarity}, z={z_kv:.2f}, {len(top_slots)} slots -> {len(top_ovs)} OVs)",
                            ))
                            stream_exprs.append((cname, ex_kv, "kv-get", f"associative memory ({polarity})"))
                            lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_kv
                            for c in top_ovs:
                                claimed_ov.add((l, h, c))

    # --- Mechanism 3A: Richer bGDN Multi-Slot KV / Latch / Reflections / Dynamic α_t / Since Lifter ---
    _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
    )

    # =============================================================================================
    # FAMILY 4: bTGA Attention-Neuron Circuits (Induction, Duplicate-Copy, Split-Q/K + Routed OV)
    # =============================================================================================
    btga_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum())
            if sc > 0:
                btga_head_rank.append((sc, l, h))
    btga_head_rank.sort(key=lambda z: -z[0])

    prev_tok_tr = _lag_arr(x_tr, 1)
    prev2_tr = _lag_arr(x_tr, 2) if T > 2 else prev_tok_tr
    ind_mask_tr = (x_tr[:, :, None] == prev_tok_tr[:, None, :]) & (prev_tok_tr[:, None, :] >= 0) & tril_past
    has_ind_tr = ind_mask_tr.any(axis=-1)
    dup_mask_tr = (x_tr[:, :, None] == x_tr[:, None, :]) & tril_past
    dup_mask_tr[:, :, 0] = False
    has_dup_tr = dup_mask_tr.any(axis=-1)

    prev_tok_va = _lag_arr(x_va, 1)
    prev2_va = _lag_arr(x_va, 2) if T > 2 else prev_tok_va
    ind_mask_va = (x_va[:, :, None] == prev_tok_va[:, None, :]) & (prev_tok_va[:, None, :] >= 0) & tril_past
    has_ind_va = ind_mask_va.any(axis=-1)
    dup_mask_va = (x_va[:, :, None] == x_va[:, None, :]) & tril_past
    dup_mask_va[:, :, 0] = False
    has_dup_va = dup_mask_va.any(axis=-1)

    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        rms_c, sgn_c = lens.btga_pair_credits(
            ly, base_run.layers[l]["q"][:vs].to(dev), base_run.layers[l]["k"][:vs].to(dev),
            base_run.layers[l]["A"][:vs].to(dev), causal=lst.causal,
        )
        btga_credits[l] = (rms_c.cpu().numpy(), sgn_c.cpu().numpy())

    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    pos_cur_ex: Any = "pos" if lst.pos_embed else ["cur-pos"]

    # Non-stopword induction masks for large-V LMs (stopwords like " the"/"," dilute induction mass!)
    has_ind_nonstop_tr: np.ndarray | None = None
    has_ind_nonstop_va: np.ndarray | None = None
    if V > 256 and T >= 3 and has_ind_tr.any():
        st_tc = getattr(stream_stats, "tok_counts", None) if stream_stats is not None else None
        if st_tc is not None and len(st_tc) >= V:
            tc_arr = np.asarray(st_tc, dtype=np.int64)
        else:
            xf_t = x_tr.reshape(-1)
            xf_t = xf_t[(xf_t >= 0) & (xf_t < V)]
            tc_arr = np.bincount(xf_t, minlength=V)
        k_stop = min(50, int(np.count_nonzero(tc_arr)))
        if k_stop > 0:
            stop_ids = np.argpartition(-tc_arr, k_stop - 1)[:k_stop]
            stop_tr = _fast_isin(x_tr, stop_ids, isin_lut)
            stop_va = _fast_isin(x_va, stop_ids, isin_lut)
            has_ind_nonstop_tr = has_ind_tr & (~stop_tr)
            has_ind_nonstop_va = has_ind_va & (~stop_va)

    btga_head_iter = btga_head_rank if scan_all_eff else btga_head_rank[:top_k_btga_heads]
    for sc_h, l, h in btga_head_iter:
        ly = lst.layers[l]
        D = ly.head_dim
        A_tr = _layer_act_cpu(l, "A")[:vs, h]
        r_in_tr = base_run.resid[f"L{l} attn"][:vs].to(dev)
        r_in_va = base_run.resid[f"L{l} attn"][vs:].to(dev)
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=dev, dtype=r_in_va.dtype)
        v_h_tr = F.rms_norm(r_in_tr, (d,), None, EPS) @ Wv_h.T
        v_h_va = F.rms_norm(r_in_va, (d,), None, EPS) @ Wv_h.T
        ov_tr_h = _layer_act_cpu(l, "ov")[:vs, :, h * D : (h + 1) * D].astype(np.float64)

        def _patch_ch_route_val(A_sym_np: np.ndarray, A_ctrl_np: np.ndarray, chs: list[int], mask_np: np.ndarray) -> tuple[float, float]:
            if skip_causal:
                return 0.0, 1.0
            o_s = torch.matmul(torch.as_tensor(A_sym_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            pr_s = {(l, h, c): o_s[:, :, c] for c in chs}
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            m_dev = dev if (_use_hidden_kl or base_logits_val is None) else base_logits_val.device
            mt = torch.as_tensor(mask_np, device=m_dev, dtype=torch.bool)
            if pm_val is not None:
                both = mt & pm_val.to(m_dev).bool()
                mt = both if both.any() else mt
            s_kl, _ = _val_kl_stats(patch_route=pr_s, mask=mt, need_tail=False)
            c_kl, _ = _val_kl_stats(patch_route=pr_c, mask=mt, need_tail=False)
            return s_kl, c_kl

        def _ctrl_logit_diff_tr(A_ctrl_np: np.ndarray, chs: list[int], bi_arr: np.ndarray, ti_arr: np.ndarray, tok_arr: np.ndarray) -> float:
            if bi_arr.size == 0 or skip_causal:
                return 0.0
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_tr.dtype), v_h_tr)
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            if _use_hidden_kl:
                hid_c_tr = _tr_logits(patch_route=pr_c, return_hidden=True)
                bt_d = torch.as_tensor(bi_arr, device=dev, dtype=torch.long)
                tt_d = torch.as_tensor(ti_arr, device=dev, dtype=torch.long)
                tk_d = torch.as_tensor(tok_arr, device=dev, dtype=torch.long)
                ctrl_sel = (hid_c_tr[bt_d, tt_d].float() * W_U_dev[tk_d]).sum(dim=-1)
                if base_hidden_tr is not None:
                    base_sel = (base_hidden_tr[bt_d, tt_d].float() * W_U_dev[tk_d]).sum(dim=-1)
                else:
                    assert base_logits_tr is not None
                    base_sel = base_logits_tr[bt_d.to(base_logits_tr.device), tt_d.to(base_logits_tr.device), tk_d.to(base_logits_tr.device)].float().to(dev)
                return float((base_sel - ctrl_sel).mean().item())
            assert base_logits_tr is not None
            bt_b = torch.as_tensor(bi_arr, device=base_logits_tr.device, dtype=torch.long)
            tt_b = torch.as_tensor(ti_arr, device=base_logits_tr.device, dtype=torch.long)
            tk_b = torch.as_tensor(tok_arr, device=base_logits_tr.device, dtype=torch.long)
            base_sel = base_logits_tr[bt_b, tt_b, tk_b].float()
            lg_c_tr = _tr_logits(patch_route=pr_c)
            return float((base_sel - lg_c_tr[bt_b, tt_b, tk_b].float()).mean().item())

        # --- 4a(i). Sub-head Conditional Induction (with non-stopword check for large-V LMs!) ---
        ind_mass_all_tr = float((A_tr * ind_mask_tr).sum(axis=-1)[has_ind_tr].mean()) if (T >= 3 and has_ind_tr.any()) else 0.0
        ind_mass_ns_tr = (
            float((A_tr * ind_mask_tr).sum(axis=-1)[has_ind_nonstop_tr].mean())
            if (T >= 3 and has_ind_nonstop_tr is not None and int(has_ind_nonstop_tr.sum()) >= 6)
            else 0.0
        )
        use_nonstop_ind = (
            ind_mass_all_tr < cfg.min_induction_mass
            and ind_mass_ns_tr >= cfg.min_induction_mass
            and has_ind_nonstop_tr is not None
            and has_ind_nonstop_va is not None
            and has_ind_nonstop_va.any()
        )
        ind_mass_tr = ind_mass_ns_tr if use_nonstop_ind else ind_mass_all_tr
        eff_has_ind_tr = has_ind_nonstop_tr if (use_nonstop_ind and has_ind_nonstop_tr is not None) else has_ind_tr
        eff_has_ind_va = has_ind_nonstop_va if (use_nonstop_ind and has_ind_nonstop_va is not None) else has_ind_va
        if can_cur_pos and T >= 3 and ind_mass_tr >= cfg.min_induction_mass and eff_has_ind_tr.any() and eff_has_ind_va.any():
            a_ind_tr = np.where(ind_mask_tr, A_tr, -1.0)
            s_star_tr = a_ind_tr.argmax(axis=-1)
            b_i, t_i = np.where(eff_has_ind_tr)
            copied_tok_tr = x_tr[b_i, s_star_tr[b_i, t_i]]
            valid_c = (copied_tok_tr >= 0) & (copied_tok_tr < C)
            copy_chs: list[int] = []
            supp_chs: list[int] = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_c.any():
                b_v, t_v, tok_v = b_i[valid_c], t_i[valid_c], copied_tok_tr[valid_c]
                u_cop = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_cop @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)
            pair_cred_h = btga_credits[l][0][h]
            k_bp = min(16, pair_cred_h.size)
            top_b = np.argpartition(-pair_cred_h.reshape(-1), k_bp - 1)[:k_bp]
            top_b = top_b[np.argsort(-pair_cred_h.reshape(-1)[top_b])]
            b_units = [
                f"L{l} B {h}.{wi // D}->{wi % D}"
                for wi in top_b.tolist()
                if pair_cred_h.reshape(-1)[wi] > 0.02 * max(1e-6, float(pair_cred_h.max()))
            ]

            A_sym_va = _last_match_or_bos(ind_mask_va)
            ctrl_m_va = (x_va[:, :, None] == prev2_va[:, None, :]) & (prev2_va[:, None, :] >= 0) & tril_past
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (x_tr[:, :, None] == prev2_tr[:, None, :]) & (prev2_tr[:, None, :] >= 0) & tril_past
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ind_cond = ["and", ["<", ["at", "j", pos_cur_ex], pos_cur_ex], ["=", "in", ["at", "j", ["prev", "in", 1]]]]
            ex_ind: Any = [
                "attend", ["j"],
                ["if", ind_cond, ["real", ["at", "j", pos_cur_ex]], float("-inf")],
                ["at", "j", "in"], "'none",
            ]
            e_dof_ind = shrdlu.expr_dof(ex_ind)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_ind = sum(_ov_unit_dof(ly, h, c) for c in chs) + len(b_units)
                if e_dof_ind >= b_dof_ind:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, eff_has_ind_va)
                if skip_causal or (s_kl < 0.85 * c_kl and s_kl <= 0.50):
                    mt_ind_tr = eff_has_ind_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_ind_tr.any():
                        mt_ind_tr = eff_has_ind_tr
                    bi_m, ti_m = np.where(mt_ind_tr)
                    cop_m = x_tr[bi_m, s_star_tr[bi_m, ti_m]]
                    vm_m = (cop_m >= 0) & (cop_m < C)
                    causal_dl = _ctrl_logit_diff_tr(A_ctrl_tr, chs, bi_m[vm_m], ti_m[vm_m], cop_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_ind_eff = float(_round_clean(raw_w))
                    if w_ind_eff < 0.05:
                        continue
                    cname = _slug_name(f"ind-{pol_tag}", [], decode_token, used_names)
                    u_ids = b_units[:8] + [f"L{l} OV {h}.{c}" for c in chs]
                    sc_ind = _score_copy_expr(cname, w_ind_eff, polarity=pol_tag) if C >= V else None
                    if sc_ind is not None:
                        combine_rules.append((sc_ind, f"induction {pol_tag}"))
                    circuits.append(_CircuitEntry(
                        name=cname, kind="induction", expr=ex_ind, score_expr=sc_ind, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_ind, expr_dof=e_dof_ind,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"ind_mass": round(ind_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_ind_eff},
                        is_hole=False, gloss=f"conditional induction {pol_tag} ({len(chs)}/{D} OV channels, w={w_ind_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head induction {pol_tag} ({len(chs)}/{D} OV chs, w={w_ind_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_ind, "induction", f"conditional induction ({pol_tag})"))
                    for bu in b_units:
                        lifted_unit_dof[bu] = 1
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)

        # --- 4a(ii). Sub-head Duplicate-Token Copy/Suppress OV Banks ---
        dup_mass_tr = float((A_tr * dup_mask_tr).sum(axis=-1)[has_dup_tr].mean()) if (T >= 3 and has_dup_tr.any()) else 0.0
        if T >= 3 and dup_mass_tr >= 0.30 and has_dup_tr.any() and has_dup_va.any():
            b_i, t_i = np.where(has_dup_tr)
            dup_tok_tr = x_tr[b_i, t_i]
            valid_d = (dup_tok_tr >= 0) & (dup_tok_tr < C)
            copy_chs = []
            supp_chs = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_d.any():
                b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dup_tok_tr[valid_d]
                u_dup = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_dup @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)

            A_sym_va = _last_match_or_bos(dup_mask_va)
            ctrl_m_va = (prev2_va[:, :, None] == x_va[:, None, :]) & (prev2_va[:, :, None] >= 0) & tril_past
            ctrl_m_va[:, :, 0] = False
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (prev2_tr[:, :, None] == x_tr[:, None, :]) & (prev2_tr[:, :, None] >= 0) & tril_past
            ctrl_m_tr[:, :, 0] = False
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ex_dup: Any = ["prev-same", "in", "in", "'none"]
            e_dof_dup = shrdlu.expr_dof(ex_dup)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_dup = sum(_ov_unit_dof(ly, h, c) for c in chs)
                if e_dof_dup >= b_dof_dup:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, has_dup_va)
                if skip_causal or (s_kl < 0.85 * c_kl and s_kl <= 0.50):
                    mt_dup_tr = has_dup_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_dup_tr.any():
                        mt_dup_tr = has_dup_tr
                    bi_m, ti_m = np.where(mt_dup_tr)
                    dt_m = x_tr[bi_m, ti_m]
                    vm_m = (dt_m >= 0) & (dt_m < C)
                    causal_dl = _ctrl_logit_diff_tr(A_ctrl_tr, chs, bi_m[vm_m], ti_m[vm_m], dt_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_dup_eff = float(_round_clean(raw_w))
                    if w_dup_eff < 0.05:
                        continue
                    cname = _slug_name(f"dup-{pol_tag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in chs]
                    sc_dup = _score_copy_expr(cname, w_dup_eff, polarity=pol_tag) if C >= V else None
                    if sc_dup is not None:
                        combine_rules.append((sc_dup, f"duplicate {pol_tag}"))
                    circuits.append(_CircuitEntry(
                        name=cname, kind="dup-copy", expr=ex_dup, score_expr=sc_dup, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_dup, expr_dof=e_dof_dup,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"dup_mass": round(dup_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_dup_eff},
                        is_hole=False, gloss=f"duplicate-token {pol_tag} ({len(chs)}/{D} OV channels, w={w_dup_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head duplicate-token {pol_tag} ({len(chs)}/{D} OV chs, w={w_dup_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_dup, "dup-copy", f"duplicate-token ({pol_tag})"))
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)

    # --- 4b. Split-Q/K Steering Circuits `(Q_i --B_{h,ij}--> K_j -> OV)` (binds routed OV units for peel!) ---
    attn_pair_cands: list[tuple[float, int, int, int, int, float, float]] = []
    for l, (rms_c, sgn_c) in btga_credits.items():
        ly = lst.layers[l]
        for h in range(ly.heads):
            pmag = rms_c[h]
            c_max = float(pmag.max()) if pmag.size else 0.0
            if c_max <= 1e-4:
                continue
            k_pick = min(10, pmag.size)
            top_fi = np.argpartition(-pmag.reshape(-1), k_pick - 1)[:k_pick]
            for fi in top_fi.tolist():
                qi, kj = divmod(fi, ly.head_dim)
                cred = float(pmag[qi, kj])
                if cred >= max(0.05, 0.15 * c_max):
                    attn_pair_cands.append((cred, l, h, qi, kj, float(ly.B[h, qi, kj]), float(sgn_c[h, qi, kj])))
    attn_pair_cands.sort(key=lambda z: -z[0])

    def _resolve_qk_driver(
        unit_name: str,
        side: str,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        layer_idx: int,
        w_vec: np.ndarray,
    ) -> dict[str, Any] | None:
        if in_edges_by_target and stream_info:
            src_sc: dict[str, float] = {}
            for e in in_edges_by_target.get(unit_name, ()):
                if str(e.get("side", "")) != side:
                    continue
                sn = unit_to_stream.get(str(e["source"]).rstrip("+-"))
                if sn and sn in stream_info:
                    src_sc[sn] = src_sc.get(sn, 0.0) + float(e["share"])
            a_f = a_tr.reshape(-1).astype(np.float32)
            an = float(np.linalg.norm(a_f)) + 1e-12
            for sn, esc in sorted(src_sc.items(), key=lambda kv: -kv[1]):
                si = stream_info[sn]
                sf = si["act_tr"].reshape(-1).astype(np.float32)
                corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
                if corr_s >= 0.45:
                    mv = si["bool_va"]
                    if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                        _materialize_stream(sn)
                        return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": mv, "gloss": sn, "edge_share": esc}
        bm = _find_bridge_aligned_rep(layer_idx, "attn", w_vec.astype(np.float64), a_tr, a_va)
        if bm is not None:
            sn, cos_w = bm
            si = stream_info[sn]
            _materialize_stream(sn)
            return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": si["bool_va"], "gloss": sn, "edge_share": cos_w}
        toks = _top_firing_tokens(a_tr, x_tr, max_tokens=5)
        if not toks:
            return None
        mv = _fast_isin(x_va, toks, isin_lut)
        if not (mv.any() and (~mv).any()):
            return None
        if float(a_va[mv].mean()) <= 2.2 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
            return None
        return {"rep": None, "expr": _in_set("in", toks), "toks": toks, "mask_va": mv, "gloss": _gloss_tokens(toks[:3], decode_token), "edge_share": 0.0}

    raw_pairs: list[dict[str, Any]] = []
    for cred, l, h, qi, kj, bval, sgn_cred in attn_pair_cands[: cfg.top_k_attn_pairs]:
        ly = lst.layers[l]
        q_l = _layer_act_cpu(l, "q")
        k_l = _layer_act_cpu(l, "k")
        qa_tr, qa_va = q_l[:vs, :, h, qi], q_l[vs:, :, h, qi]
        ka_tr, ka_va = k_l[:vs, :, h, kj], k_l[vs:, :, h, kj]
        q_drv = _resolve_qk_driver(f"L{l} Q {h}.{qi}", "q", qa_tr, qa_va, layer_idx=l, w_vec=ly.q[h, qi])
        k_drv = _resolve_qk_driver(f"L{l} K {h}.{kj}", "k", ka_tr, ka_va, layer_idx=l, w_vec=ly.k[h, kj])
        if q_drv is None or k_drv is None:
            continue
        pos_sgn = (sgn_cred >= 0) if abs(sgn_cred) > 1e-6 else (bval > 0)
        routed_ovs = [
            str(e["target"]) for e in out_edges_by_source.get(f"L{l} Q {h}.{qi}", ())
            if str(e.get("side", "")) == "route" and float(e.get("share", 0.0)) >= 0.05
        ]
        # Fallback: if RelP route edges weren't populated for this Q unit, bind top live OV channels in head (l, h)
        if not routed_ovs:
            ov_sc_h = scores["ov"][l, h, : ly.head_dim]
            ov_max_h = float(ov_sc_h.max()) if ov_sc_h.size else 0.0
            if ov_max_h > 0:
                top_c = np.argsort(-ov_sc_h)[: min(4, ly.head_dim)]
                routed_ovs = [
                    f"L{l} OV {h}.{int(ci)}" for ci in top_c.tolist()
                    if ov_sc_h[ci] >= 0.25 * ov_max_h and (l, h, int(ci)) not in claimed_ov
                ]
        raw_pairs.append({
            "cred": cred, "l": l, "h": h, "qi": qi, "kj": kj, "bval": bval, "sgn_cred": sgn_cred,
            "q_drv": q_drv, "k_drv": k_drv, "pos_sgn": pos_sgn, "routed_ovs": routed_ovs,
            "dof": _qk_pair_dof(ly, h, qi, kj),
        })

    used_rp: set[int] = set()
    for i, p0 in enumerate(raw_pairs):
        if i in used_rp:
            continue
        pgrp = [p0]
        used_rp.add(i)
        for j in range(i + 1, len(raw_pairs)):
            if j in used_rp:
                continue
            pj = raw_pairs[j]
            if pj["pos_sgn"] != p0["pos_sgn"]:
                continue
            q_same = (
                (p0["q_drv"]["rep"] is not None and p0["q_drv"]["rep"] == pj["q_drv"]["rep"])
                or (bool(p0["q_drv"]["toks"]) and bool(pj["q_drv"]["toks"]) and len(set(p0["q_drv"]["toks"]) & set(pj["q_drv"]["toks"])) / max(1, min(len(p0["q_drv"]["toks"]), len(pj["q_drv"]["toks"]))) >= 0.60)
            )
            k_same = (
                (p0["k_drv"]["rep"] is not None and p0["k_drv"]["rep"] == pj["k_drv"]["rep"])
                or (bool(p0["k_drv"]["toks"]) and bool(pj["k_drv"]["toks"]) and len(set(p0["k_drv"]["toks"]) & set(pj["k_drv"]["toks"])) / max(1, min(len(p0["k_drv"]["toks"]), len(pj["k_drv"]["toks"]))) >= 0.60)
            )
            if q_same and k_same:
                pgrp.append(pj)
                used_rp.add(j)

        if p0["q_drv"]["rep"] is not None:
            _materialize_stream(p0["q_drv"]["rep"])
            q_ex = p0["q_drv"]["expr"]
            q_merged: list[int] = []
            qm_va = p0["q_drv"]["mask_va"]
            q_gl = p0["q_drv"]["gloss"]
        else:
            q_merged = list(dict.fromkeys(t for p in pgrp for t in p["q_drv"]["toks"]))[:5]
            q_ex = _in_set("in", q_merged)
            qm_va = _fast_isin(x_va, q_merged, isin_lut)
            q_gl = _gloss_tokens(q_merged[:3], decode_token)

        if p0["k_drv"]["rep"] is not None:
            _materialize_stream(p0["k_drv"]["rep"])
            k_ex = p0["k_drv"]["expr"]
            k_merged: list[int] = []
            km_va = p0["k_drv"]["mask_va"]
            k_gl = p0["k_drv"]["gloss"]
        else:
            k_merged = list(dict.fromkeys(t for p in pgrp for t in p["k_drv"]["toks"]))[:5]
            k_ex = _in_set("in", k_merged)
            km_va = _fast_isin(x_va, k_merged, isin_lut)
            k_gl = _gloss_tokens(k_merged[:3], decode_token)

        has_k = (np.cumsum(km_va.astype(np.int32), axis=1) > 0) if lst.causal else np.broadcast_to(km_va.any(axis=1, keepdims=True), km_va.shape)
        pair_active = qm_va & has_k
        if not (pair_active.any() and (~pair_active).any()):
            continue
        pb_dict = {(p["l"], p["h"], p["qi"], p["kj"]): 0.0 for p in pgrp}
        kl_on, kl_off = _val_kl_on_off(pair_active, patch_B=pb_dict)
        if not skip_causal and kl_on <= max(1e-6, 1.3 * kl_off):
            continue

        sc_hit = 1.0 if p0["pos_sgn"] else -1.0
        ex_pair: Any = ["attend~", ["j"], ["if", ["and", q_ex, ["at", "j", k_ex]], sc_hit, 0.0], ["real", ["at", "j", "in"]]]
        routed_ov_all = list(dict.fromkeys(u for p in pgrp for u in p["routed_ovs"]))
        ov_dof_extra = sum(_unit_dof_by_name(lst, u) for u in routed_ov_all)
        b_dof = sum(p["dof"] for p in pgrp) + ov_dof_extra
        e_dof = shrdlu.expr_dof(ex_pair)
        if e_dof >= b_dof:
            continue
        slug_ids = (q_merged[:1] or []) + (k_merged[:1] or [])
        cname = _slug_name("steer", slug_ids, decode_token, used_names)
        gl = f"steer Q({q_gl}) -> K({k_gl})"
        u_ids: list[str] = []
        for p in pgrp:
            for uid in (f"L{p['l']} Q {p['h']}.{p['qi']}", f"L{p['l']} K {p['h']}.{p['kj']}", f"L{p['l']} B {p['h']}.{p['qi']}->{p['kj']}"):
                if uid not in u_ids:
                    u_ids.append(uid)
            lifted_unit_dof[f"L{p['l']} QKPAIR {p['h']}.{p['qi']}->{p['kj']}"] = p["dof"]
        # Bind routed OV units onto this circuit so `peel.py` can peel the full Q/K/B -> OV unit bank!
        for ov_u in routed_ov_all:
            if ov_u not in u_ids:
                u_ids.append(ov_u)
            lifted_unit_dof[ov_u] = _unit_dof_by_name(lst, ov_u)

        lyrs_p = sorted({p["l"] for p in pgrp})
        circuits.append(_CircuitEntry(
            name=cname, kind="attn-neuron", expr=ex_pair,
            units=u_ids, layers=lyrs_p,
            relp_score=sum(float(scores["q"][p["l"], p["h"], p["qi"]] + scores["k"][p["l"], p["h"], p["kj"]]) for p in pgrp),
            bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 6), control_kl=round(kl_off, 6),
            metrics={
                "n_pairs": len(pgrp), "pair_credit": round(sum(p["cred"] for p in pgrp), 4),
                "signed_credit": round(sum(p["sgn_cred"] for p in pgrp), 4),
                "q_toks": q_merged, "k_toks": k_merged,
                "q_rep": p0["q_drv"]["rep"], "k_rep": p0["k_drv"]["rep"],
                "routed_ov_count": len(routed_ov_all),
            },
            is_hole=False, gloss=gl, layer=lyrs_p[0], sublayer="btga",
            head=p0["h"] if len({(p["l"], p["h"]) for p in pgrp}) == 1 else None,
            notes=f"split-Q/K steer circuit ({len(pgrp)} Q/K pairs, {len(routed_ov_all)} routed OVs, credit={sum(p['cred'] for p in pgrp):.3f}, kl_on={kl_on:.5f} vs off={kl_off:.5f}): {gl}",
        ))
        stream_exprs.append((cname, ex_pair, "attn-neuron", gl))

    # --- Mechanism 3B: Richer bTGA Routing Lifter (prev-token, R-lens copy-suppression, W_g gate, exists?/frac/lookup-last) ---
    _lift_btga_routing_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        btga_credits=btga_credits,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        stream_stats=stream_stats,
        bank_route_w_fn=_bank_route_w,
    )

    # =============================================================================================
    # FAMILY 5: Dual S/R-Lens MLP-Pole Circuits Across ALL Layers
    #   Prioritized R²-gated lifters run FIRST:
    #     1. SwiGLU Pass 1 (genuine two-factor conjunctions; populates LiftContext S-lens cache)
    #     2. `_lift_rlens_draft_refinement` (batched late-layer R-lens draft refinement)
    #     3. SwiGLU Pass 2 (all-lag 0..3 single-factor, structural, tiered case & bipolar cond)
    #     4. `_lift_polysemantic_branches` (multi-branch polysemantic splitting)
    #     5. `_lift_subspace_coop_banks` (activation-space cooperative banks across MLP/bGDN/bTGA)
    #   Then legacy Family 5a-5e sweeps any remaining unclaimed MLPs with strict R² gates (`>=0.20/0.14`)
    #   reusing cached `LiftContext` S-lens & batched R-lens projections!
    # =============================================================================================
    swiglu_lifted = _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=False,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        struct_classes=struct_classes,
        bank_route_w_fn=_bank_route_w,
    )
    swiglu_mlp_set: set[tuple[int, int]] = set()
    for ce_sw in swiglu_lifted:
        for u_sw in ce_sw.units:
            pts_sw = str(u_sw).rstrip("+-").split()
            if len(pts_sw) == 3 and pts_sw[0].startswith("L") and pts_sw[1] == "MLP":
                swiglu_mlp_set.add((int(pts_sw[0][1:]), int(pts_sw[2])))

    # --- Mechanism 5: Full Late-Layer Batched R-Lens Draft Refinement (BEFORE legacy 5a-5e!) ---
    _lift_rlens_draft_refinement(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof,
        stream_info=stream_info, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
    )

    # --- Mechanism 3B (Pass 2): Single-Factor, All-Lag, Tiered Case & Bipolar SwiGLU Sweep ---
    _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=True,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        struct_classes=struct_classes,
        bank_route_w_fn=_bank_route_w,
    )

    # --- Mechanism 1: Multi-Branch Polysemantic Unit Splitting ---
    _lift_polysemantic_branches(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        circuits=circuits, used_names=used_names,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        struct_classes=struct_classes,
        bank_route_w_fn=_bank_route_w,
    )

    # --- Subspace-First Cooperative Bank Lifter (activation-space ball clustering across MLP/bGDN/bTGA) ---
    _lift_subspace_coop_banks(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        r_write_dvec=_r_write_dvec,
        stream_stats=stream_stats,
        s_read_batch_tensor=_s_read_batch_tensor,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
    )

    null_temp_units: list[tuple[int, int, float]] = []
    mlp_s_feat_cands: list[dict[str, Any]] = []
    mlp_mono_cands: list[dict[str, Any]] = []
    mlp_r_refine_cands: list[dict[str, Any]] = []
    superposed_mlp_pool: list[tuple[float, int, int, int]] = []

    mlp_live_items: list[tuple[float, int, int, np.ndarray]] = []
    mlp_by_layer: dict[int, list[int]] = {}
    # No hardcoded 192 cap when `scan_all_eff=True`!
    mlp_rank_family5 = mlp_rank if scan_all_eff else mlp_rank[: max(top_k_mlp_units, 192)]
    for sc, l, m in mlp_rank_family5:
        if (l, m) in swiglu_mlp_set or (l, m) in claimed_mlp:
            continue
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        if l == L - 1 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            null_th = 0.42 if C > d else 0.14
            if proj_norm / (wu_rms_col * wd_norm) < null_th:
                null_temp_units.append((l, m, sc))
                continue
        mlp_live_items.append((sc, l, m, wd))
        mlp_by_layer.setdefault(l, []).append(m)

    mlp_s_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    mlp_r_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    mlp_s_vm: dict[tuple[int, int], tuple[float, list[np.ndarray]]] = {}
    mlp_sr_z_spec: dict[tuple[int, int, int], tuple[float, list[int]]] = {}
    mlp_rr_z_top: dict[tuple[int, int, int], tuple[float, list[int]]] = {}
    _f5_spec_k = min(12, cfg.max_set_tokens + 4)
    _f5_rtop_k = min(max(8, cfg.max_set_tokens + 2), C)
    for l_i, ms_l in mlp_by_layer.items():
        ly_i = lst.layers[l_i]
        W_d_l = ly_i.mlp[ms_l, 2].astype(np.float64)
        sw_t = _s_write_batch_tensor(l_i, "mlp", W_d_l)
        sw_sharp_l = _select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del sw_t
        rw_t = _r_write_batch_tensor(l_i, "mlp", W_d_l)
        rw_sharp_l = _select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del rw_t
        # Reuse cached LiftContext S-lens for `gp_z`/`gm_z`, `gp_specs`/`gm_specs`, and `fam_stds`/`fam_mats`!
        sl_pack = lift_ctx.mlp_slens_peaks(
            l_i, ms_l,
            max_tokens=_f5_spec_k,
            need_spectral=(V >= 64),
            struct_classes=struct_classes,
            fam_tids_t=_fam_tids_t if ordered_families else None,
        )
        fam_stds = sl_pack.get("fam_stds")
        fam_mats = sl_pack.get("fam_mats")
        gp_z_l = sl_pack["gp_z"]
        gm_z_l = sl_pack["gm_z"]
        gp_sp_l = sl_pack["gp_specs"]
        gm_sp_l = sl_pack["gm_specs"]
        # Batch R-read projections once per late layer (zero per-unit `_r_read_proj` calls!)
        if l_i >= max(1, L // 2) and f"L{l_i} mlp" in base_run.resid:
            for sgn_r in (1, -1):
                W_rd_l = np.stack([_mlp_read_dir(l_i, m_i, sgn_r) for m_i in ms_l], axis=0)
                rr_t = _r_read_batch_tensor_for_layer(
                    rs_lenses, l_i, "mlp", W_rd_l, W_U_dt, bank_w=_bank_readout_w(l_i)
                ).float()
                rr_mu = rr_t.mean(dim=-1)
                rr_sd = rr_t.std(dim=-1, correction=0).clamp_min(1e-8)
                rr_mx = rr_t.amax(dim=-1)
                rr_zs = ((rr_mx - rr_mu) / rr_sd).cpu().numpy()
                rr_tops = rr_t.topk(_f5_rtop_k, dim=-1).indices.cpu().numpy()
                del rr_t
                for idx_k, m_i in enumerate(ms_l):
                    mlp_rr_z_top[(l_i, m_i, sgn_r)] = (float(rr_zs[idx_k]), rr_tops[idx_k].tolist())
        for idx_k, m_i in enumerate(ms_l):
            mlp_s_sharp[(l_i, m_i)] = sw_sharp_l[idx_k]
            mlp_r_sharp[(l_i, m_i)] = rw_sharp_l[idx_k]
            mlp_sr_z_spec[(l_i, m_i, 1)] = (float(gp_z_l[idx_k]), gp_sp_l[idx_k][0] if idx_k < len(gp_sp_l) else [])
            mlp_sr_z_spec[(l_i, m_i, -1)] = (float(gm_z_l[idx_k]), gm_sp_l[idx_k][0] if idx_k < len(gm_sp_l) else [])
            if fam_stds is not None and fam_mats is not None:
                mlp_s_vm[(l_i, m_i)] = (float(fam_stds[idx_k]), [fm[idx_k] for fm in fam_mats])

    def _mask_pos_r2(act_arr: np.ndarray, mask_arr: np.ndarray) -> float:
        af = act_arr.reshape(-1).astype(np.float64)
        mf = mask_arr.reshape(-1)
        n_m = int(mf.sum())
        N_m = int(af.size)
        if n_m <= 0 or n_m >= N_m:
            return 0.0
        yc = af - af.mean()
        yss = float(np.dot(yc, yc))
        return _bin_pos_r2(n_m, float(yc[mf].sum()), N_m, yss)

    for sc, l, m, wd in mlp_live_items:
        ly = lst.layers[l]
        act_all = _layer_act_cpu(l, "mlp")[:, :, m]
        act_tr, act_va = act_all[:vs], act_all[vs:]
        if ordered_families:
            sr_std_m, sr_fams_m = mlp_s_vm[(l, m)]
            vm_m = _detect_value_manifold(
                None, act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_m, sr_fam_vals=sr_fams_m,
            )
            if vm_m is not None:
                m_va_vm = vm_m["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_m = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} MLP {m}": mu_m})
                    b_dof_vm = _mlp_unit_dof(ly, m)
                    e_dof_vm = shrdlu.expr_dof(vm_m["expr"])
                    if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_m['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_m["kind"], expr=vm_m["expr"],
                            units=[f"L{l} MLP {m}"], layers=[l],
                            relp_score=sc, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_m["family"], "mode": vm_m["mode"], "weight_r2": vm_m["weight_r2"], "val_corr": vm_m["val_corr"]},
                            is_hole=False, gloss=vm_m["gloss"], layer=l, sublayer="mlp", head=None,
                            notes=f"[S->S] {vm_m['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_m["expr"], vm_m["kind"], vm_m["gloss"]))
                        claimed_mlp.add((l, m))
                        lifted_unit_dof[f"L{l} MLP {m}"] = b_dof_vm
                        unit_to_stream[f"L{l} MLP {m}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_m["sym_tr"], "act_va": vm_m["sym_va"],
                            "bool_tr": vm_m["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_m["gloss"], "layer": l, "sublayer": "mlp",
                        }
                        continue

        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.5, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])

        sw_m_pos, sw_m_neg = mlp_s_sharp[(l, m)]
        rw_m_pos, rw_m_neg = mlp_r_sharp[(l, m)]
        any_mono = False
        for sgn in pole_signs:
            a_tr_p, a_va_p = act_tr * sgn, act_va * sgn
            pol_s, tgt_s, ef_s, _ = sw_m_pos if sgn > 0 else sw_m_neg
            pol_r, tgt_r, ef_r, mean_r = rw_m_pos if sgn > 0 else rw_m_neg
            trig0 = lift_ctx.top_firing_tokens(l, "mlp", m, sgn, 0, a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)

            sel_tok_tr = 0.0
            tm_tr: np.ndarray | None = None
            if trig0:
                tm_tr = _fast_isin(x_tr, trig0, isin_lut)
                if tm_tr.any() and (~tm_tr).any():
                    sel_tok_tr = float(a_tr_p[tm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~tm_tr]))) + 1e-4)

            # --- 5a. Late `R->R` output-space draft refinement (`l >= L // 2`, R²-gated!) ---
            is_r_refine = False
            if l >= max(1, L // 2) and pol_r != "none" and (l, m, sgn) in mlp_rr_z_top:
                draft_all = _layer_draft_top1(l, "mlp")
                draft_tr, draft_va = draft_all[:vs], draft_all[vs:]
                r_trig = _top_firing_tokens(a_tr_p, draft_tr, max_tokens=cfg.max_set_tokens)
                if r_trig:
                    dm_tr = _fast_isin(draft_tr, r_trig, isin_lut)
                    if dm_tr.any() and (~dm_tr).any():
                        r2_tr_d = _mask_pos_r2(a_tr_p, dm_tr)
                        if r2_tr_d >= 0.20:
                            sel_draft_tr = float(a_tr_p[dm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~dm_tr]))) + 1e-4)
                            rr_z, rr_top_all = mlp_rr_z_top[(l, m, sgn)]
                            sr_z, _ = mlp_sr_z_spec[(l, m, sgn)]
                            kk_r = min(max(4, len(r_trig) + 2), len(rr_top_all))
                            r_read_hit = bool(set(r_trig) & set(rr_top_all[:kk_r]))
                            prefers_draft = (
                                sel_draft_tr > max(2.5, 1.25 * sel_tok_tr)
                                or (
                                    sel_draft_tr >= max(2.5, 0.90 * sel_tok_tr)
                                    and len(r_trig) < len(trig0)
                                    and r_read_hit
                                    and rr_z > 1.2 * sr_z
                                )
                            )
                            if prefers_draft:
                                dm_va = _fast_isin(draft_va, r_trig, isin_lut)
                                if dm_va.any() and (~dm_va).any():
                                    r2_va_d = _mask_pos_r2(a_va_p, dm_va)
                                    m_in_dva = float(a_va_p[dm_va].mean())
                                    m_out_dva = float(np.mean(np.abs(a_va_p[~dm_va])))
                                    if r2_va_d >= 0.14 and m_in_dva > 2.5 * (m_out_dva + 1e-4):
                                        mlp_r_refine_cands.append({
                                            "l": l, "m": m, "sgn": sgn, "sc": sc,
                                            "r_trig": r_trig, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                            "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                            "r_read_hit": r_read_hit,
                                            "sel_draft_tr": sel_draft_tr, "sel_tok_tr": sel_tok_tr,
                                            "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                                        })
                                        any_mono = True
                                        is_r_refine = True

            # --- 5b. Input-space / Feature MLP poles (`S->R`, `S->S+R`, `S->S`, R²-gated!) ---
            if not is_r_refine and not trig0 and V >= 64:
                _, spec_m = mlp_sr_z_spec[(l, m, sgn)]
                if spec_m:
                    trig0 = spec_m
                    tm_tr = _fast_isin(x_tr, trig0, isin_lut)
            if not is_r_refine and trig0:
                if tm_tr is None:
                    tm_tr = _fast_isin(x_tr, trig0, isin_lut)
                va_in = _fast_isin(x_va, trig0, isin_lut)
                if tm_tr.any() and (~tm_tr).any() and va_in.any() and (~va_in).any():
                    r2_tr_0 = _mask_pos_r2(a_tr_p, tm_tr)
                    r2_va_0 = _mask_pos_r2(a_va_p, va_in)
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if r2_tr_0 >= 0.20 and r2_va_0 >= 0.14 and m_in_va > 2.8 * (m_out_va + 1e-4):
                        if pol_r != "none":
                            mlp_mono_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
                        elif pol_s != "none" and l < L - 1:
                            mlp_s_feat_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
        if not any_mono:
            superposed_mlp_pool.append((sc, l, m, pole_signs[0]))

    # --- 5c. Early/mid `S->S` input-space MLP features (vectorized clustering, R²-gated!) ---
    mlp_s_feat_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_s_feat_cands:
        n_sf = len(mlp_s_feat_cands)
        vecs_sf = np.stack([c["act_tr"].reshape(-1) for c in mlp_s_feat_cands], axis=0).astype(np.float32)
        sf_groups = _cluster_cosine_fast(vecs_sf, 0.55, signed=True)
        for g_idx in sf_groups:
            # Respect `|l_j - l_0| <= 2` proximity split
            sub_grps: list[list[dict[str, Any]]] = []
            for k in g_idx:
                ck = mlp_s_feat_cands[k]
                placed = False
                for sg in sub_grps:
                    if abs(ck["l"] - sg[0]["l"]) <= 2:
                        sg.append(ck)
                        placed = True
                        break
                if not placed:
                    sub_grps.append([ck])
            for grp in sub_grps:
                s0 = grp[0]
                trig_s = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
                va_in = _fast_isin(x_va, trig_s, isin_lut)
                if not (va_in.any() and (~va_in).any()):
                    continue
                tr_in_s = _fast_isin(x_tr, trig_s, isin_lut)
                grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
                grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
                r2_tr_sf = _mask_pos_r2(grp_a_tr, tr_in_s)
                r2_va_sf = _mask_pos_r2(grp_a_va, va_in)
                if r2_tr_sf < 0.20 or r2_va_sf < 0.14:
                    continue
                ab_grp = {}
                for g in grp:
                    mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
                    ov_f = float(mt[~tr_in_s].mean()) if (~tr_in_s).any() else float(mt.mean())
                    ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
                if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                    continue
                ex = _in_set("in", trig_s)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(ex)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("feat", trig_s, decode_token, used_names)
                gl = f"{_gloss_tokens(trig_s[:4], decode_token)} -> S({_gloss_tokens(s0['tgt_s'][:3], decode_token)})"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind="mlp-feature", expr=ex, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={"basis": "S->S", "n_units": len(grp), "s_out": s0["tgt_s"][:5], "s_energy": round(s0["ef_s"], 3), "trig": trig_s, "r2_tr": round(r2_tr_sf, 4), "r2_va": round(r2_va_sf, 4)},
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[S->S] input-space MLP feature ({len(grp)} poles): {gl}",
                ))
                stream_exprs.append((cname, ex, "mlp-feature", gl))
                stream_info[cname] = {
                    "kind": "bool",
                    "act_tr": tr_in_s.astype(np.float32), "act_va": va_in.astype(np.float32),
                    "bool_tr": tr_in_s, "bool_va": va_in, "gloss": gl,
                    "layer": lyrs[0], "sublayer": "mlp",
                }
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} MLP {g['m']}"] = cname

    # --- 5d. Topological `S->R` / `S->S+R` MLP rules (batched sharp projection & R²-gated!) ---
    mlp_mono_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_mono_cands:
        n_mc = len(mlp_mono_cands)
        vecs_mc = np.stack([c["act_tr"].reshape(-1) for c in mlp_mono_cands], axis=0).astype(np.float32)
        extra_mc = np.zeros((n_mc, n_mc), dtype=bool)
        for i in range(n_mc):
            mi = mlp_mono_cands[i]
            ti_s, ri_s = set(mi["trig"]), set(mi["tgt_r"])
            for j in range(i + 1, n_mc):
                mj = mlp_mono_cands[j]
                if abs(mi["l"] - mj["l"]) <= 2 and (ti_s & set(mj["trig"])):
                    rj_s = set(mj["tgt_r"])
                    if len(ri_s & rj_s) / max(1, min(len(ri_s), len(rj_s))) >= 0.50:
                        extra_mc[i, j] = extra_mc[j, i] = True
        mc_groups = _cluster_cosine_fast(vecs_mc, 0.55, signed=True, extra_adj=extra_mc)
        mc_ready: list[dict[str, Any]] = []
        for g_idx in mc_groups:
            grp = [mlp_mono_cands[k] for k in g_idx]
            trig_m = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
            va_in = _fast_isin(x_va, trig_m, isin_lut)
            if not (va_in.any() and (~va_in).any()):
                continue
            tr_in_m = _fast_isin(x_tr, trig_m, isin_lut)
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            r2_tr_mc = _mask_pos_r2(grp_a_tr, tr_in_m)
            r2_va_mc = _mask_pos_r2(grp_a_va, va_in)
            if r2_tr_mc < 0.20 or r2_va_mc < 0.14:
                continue
            ab_grp = {}
            for g in grp:
                mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
                ov_f = float(mt[~tr_in_m].mean()) if (~tr_in_m).any() else float(mt.mean())
                ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
            kl_on, kl_off = 1.0, 0.0
            lg_ab: torch.Tensor | None = None
            if not skip_causal:
                lg_ab = _val_logits(ablate=ab_grp, return_hidden=_use_hidden_kl)
                if _use_hidden_kl:
                    assert base_h_val is not None and base_expw_val is not None
                    _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked_hidden(lg_ab, base_h_val, base_expw_val, W_U_dt, va_in)
                else:
                    assert base_logits_val is not None
                    _, _, kl_on, kl_off = metrics_kl.kl_on_off_masked(base_logits_val, lg_ab, va_in, ref_lse=base_lse_val)
                if kl_on <= max(1e-5, 1.3 * kl_off):
                    continue
            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][tr_in_m].mean())
                w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
            mc_ready.append({
                "grp": grp, "trig_m": trig_m, "tr_in_m": tr_in_m, "va_in": va_in,
                "grp_a_tr": grp_a_tr, "grp_a_va": grp_a_va,
                "r2_tr": r2_tr_mc, "r2_va": r2_va_mc,
                "kl_on": kl_on, "kl_off": kl_off, "lg_ab": lg_ab,
                "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })
        if mc_ready:
            mc_s_sharp = _batch_sharp_dvecs(
                W_E_dt, [z["w_s_sum"] for z in mc_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            mc_r_sharp = _batch_sharp_dvecs(
                W_U_dt, [z["w_r_sum"] for z in mc_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            for idx_mc, z in enumerate(mc_ready):
                grp = z["grp"]
                trig_m = z["trig_m"]
                tr_in_m = z["tr_in_m"]
                va_in = z["va_in"]
                kl_on, kl_off, lg_ab = z["kl_on"], z["kl_off"], z["lg_ab"]
                pol_sg, tgt_sg, ef_sg, _ = mc_s_sharp[idx_mc]
                pol_g, tgt_g, ef_g, mean_g = mc_r_sharp[idx_mc]
                if pol_g == "none" or not tgt_g:
                    continue
                w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                m_basis = _classify_basis(False, pol_sg, pol_g)

                composed_src: str | None = None
                composed_edge_sc: float = 0.0
                cond_ex: Any = _in_set("in", trig_m)
                if in_edges_by_target and stream_info:
                    best_src_sc: dict[str, float] = {}
                    for g in grp:
                        dst_nm = f"L{g['l']} MLP {g['m']}"
                        for e in in_edges_by_target.get(dst_nm, ()):
                            s_nm = unit_to_stream.get(str(e["source"]))
                            if s_nm is not None and s_nm in stream_info:
                                best_src_sc[s_nm] = best_src_sc.get(s_nm, 0.0) + float(e["share"])
                    if best_src_sc:
                        grp_flat = z["grp_a_tr"].reshape(-1).astype(np.float32)
                        gn_tr = float(np.linalg.norm(grp_flat)) + 1e-12
                        for s_nm, esc in sorted(best_src_sc.items(), key=lambda kv: -kv[1]):
                            si = stream_info[s_nm]
                            sa_tr = si["act_tr"].reshape(-1).astype(np.float32)
                            corr_s = float(np.dot(grp_flat, sa_tr) / (gn_tr * (float(np.linalg.norm(sa_tr)) + 1e-12)))
                            if corr_s >= 0.45:
                                sv_va = si["bool_va"]
                                if sv_va.any() and (~sv_va).any():
                                    ok_s = True
                                    if not skip_causal and lg_ab is not None:
                                        if _use_hidden_kl:
                                            assert base_h_val is not None and base_expw_val is not None
                                            _, _, ks_on, ks_off = metrics_kl.kl_on_off_masked_hidden(lg_ab, base_h_val, base_expw_val, W_U_dt, sv_va)
                                        else:
                                            assert base_logits_val is not None
                                            _, _, ks_on, ks_off = metrics_kl.kl_on_off_masked(base_logits_val, lg_ab, sv_va, ref_lse=base_lse_val)
                                        ok_s = ks_on > max(1e-5, 1.3 * ks_off)
                                    if ok_s:
                                        _materialize_stream(s_nm)
                                        composed_src = s_nm
                                        composed_edge_sc = esc
                                        cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]
                                        break
                if composed_src is None:
                    g0 = grp[0]
                    w_rd_g = _mlp_read_dir(g0["l"], g0["m"], g0["sgn"])
                    bm_m = _find_bridge_aligned_rep(g0["l"], "mlp", w_rd_g, z["grp_a_tr"], z["grp_a_va"])
                    if bm_m is not None:
                        s_nm, cos_w = bm_m
                        si = stream_info[s_nm]
                        sv_va = si["bool_va"]
                        if sv_va.any() and (~sv_va).any():
                            ok_s = True
                            if not skip_causal and lg_ab is not None:
                                if _use_hidden_kl:
                                    assert base_h_val is not None and base_expw_val is not None
                                    _, _, ks_on, ks_off = metrics_kl.kl_on_off_masked_hidden(lg_ab, base_h_val, base_expw_val, W_U_dt, sv_va)
                                else:
                                    assert base_logits_val is not None
                                    _, _, ks_on, ks_off = metrics_kl.kl_on_off_masked(base_logits_val, lg_ab, sv_va, ref_lse=base_lse_val)
                                ok_s = ks_on > max(1e-5, 1.3 * ks_off)
                            if ok_s:
                                _materialize_stream(s_nm)
                                composed_src = s_nm
                                composed_edge_sc = cos_w
                                cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]

                rule = _vote_rule(cond_ex, tgt_g, w_eff, pol=pol_g)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("rule", [trig_m[0], tgt_g[0]], decode_token, used_names)
                if composed_src is not None:
                    gl = f"{composed_src} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)} (via RelP edge {composed_edge_sc:.2f})"
                else:
                    gl = f"{_gloss_tokens(trig_m[:4], decode_token)} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                meta_m: dict[str, Any] = {
                    "basis": m_basis, "n_units": len(grp),
                    "s_out": tgt_sg[:4], "s_energy": round(ef_sg, 3),
                    "r_energy": round(ef_g, 3), "trig": trig_m, "targets": tgt_g,
                    "cond_expr": copy.deepcopy(cond_ex),
                    "r2_tr": round(z["r2_tr"], 4), "r2_va": round(z["r2_va"], 4),
                }
                if composed_src is not None:
                    meta_m["composed_from"] = composed_src
                    meta_m["edge_score"] = round(composed_edge_sc, 3)
                circuits.append(_CircuitEntry(
                    name=cname, kind="mlp-rule", expr=rule, score_expr=rule, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics=meta_m,
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[{m_basis}] {'composed ' if composed_src else 'monosemantic '}MLP {pol_g} circuit ({len(grp)} poles): {gl}",
                ))
                combine_rules.append((rule, gl))
                lazy_nm: str | None = None
                if max(lyrs) < L - 1 and composed_src is None:
                    lazy_nm = _slug_name("feat", trig_m, decode_token, used_names)
                    lazy_streams[lazy_nm] = (_in_set("in", trig_m), "mlp-feature", _gloss_tokens(trig_m[:4], decode_token))
                    stream_info[lazy_nm] = {
                        "kind": "bool",
                        "act_tr": tr_in_m.astype(np.float32),
                        "act_va": va_in.astype(np.float32),
                        "bool_tr": tr_in_m, "bool_va": va_in,
                        "gloss": _gloss_tokens(trig_m[:4], decode_token),
                        "layer": lyrs[0], "sublayer": "mlp",
                    }
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
                    if lazy_nm is not None:
                        unit_to_stream[f"L{g['l']} MLP {g['m']}"] = lazy_nm

    # --- 5e. Late `R->R` output-space draft refinement (batched sharp projection & R²-gated!) ---
    mlp_r_refine_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_r_refine_cands:
        n_rr = len(mlp_r_refine_cands)
        vecs_rr = np.stack([c["act_tr"].reshape(-1) for c in mlp_r_refine_cands], axis=0).astype(np.float32)
        extra_rr = np.zeros((n_rr, n_rr), dtype=bool)
        for i in range(n_rr):
            ri = mlp_r_refine_cands[i]
            ti_s, gi_s = set(ri["r_trig"]), set(ri["tgt_r"])
            for j in range(i + 1, n_rr):
                rj = mlp_r_refine_cands[j]
                if ti_s & set(rj["r_trig"]):
                    gj_s = set(rj["tgt_r"])
                    if len(gi_s & gj_s) / max(1, min(len(gi_s), len(gj_s))) >= 0.50:
                        extra_rr[i, j] = extra_rr[j, i] = True
        rr_groups = _cluster_cosine_fast(vecs_rr, 0.55, signed=True, extra_adj=extra_rr)
        rr_ready: list[dict[str, Any]] = []
        for g_idx in rr_groups:
            grp = [mlp_r_refine_cands[k] for k in g_idx]
            r_trig_m = list(dict.fromkeys(t for g in grp for t in g["r_trig"]))[: cfg.max_set_tokens]
            l_ref = min(g["l"] for g in grp)
            draft_ref = _layer_draft_top1(l_ref, "mlp")
            draft_ref_tr, draft_ref_va = draft_ref[:vs], draft_ref[vs:]
            va_in = _fast_isin(draft_ref_va, r_trig_m, isin_lut)
            if not (va_in.any() and (~va_in).any()):
                continue
            tr_in = _fast_isin(draft_ref_tr, r_trig_m, isin_lut)
            if not tr_in.any():
                continue
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            r2_tr_rr = _mask_pos_r2(grp_a_tr, tr_in)
            r2_va_rr = _mask_pos_r2(grp_a_va, va_in)
            if r2_tr_rr < 0.20 or r2_va_rr < 0.14:
                continue
            ab_grp = {}
            for g in grp:
                mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
                ov_f = float(mt[~tr_in].mean()) if (~tr_in).any() else float(mt.mean())
                ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
            kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
            if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                continue
            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][tr_in].mean())
                w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
            rr_ready.append({
                "grp": grp, "r_trig_m": r_trig_m, "kl_on": kl_on, "kl_off": kl_off,
                "r2_tr": r2_tr_rr, "r2_va": r2_va_rr, "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })
        if rr_ready:
            rr_s_sharp = _batch_sharp_dvecs(
                W_E_dt, [z["w_s_sum"] for z in rr_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            rr_r_sharp = _batch_sharp_dvecs(
                W_U_dt, [z["w_r_sum"] for z in rr_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            for idx_rr, z in enumerate(rr_ready):
                grp = z["grp"]
                r_trig_m = z["r_trig_m"]
                kl_on, kl_off = z["kl_on"], z["kl_off"]
                pol_sg, tgt_sg, ef_sg, _ = rr_s_sharp[idx_rr]
                pol_g, tgt_g, ef_g, mean_g = rr_r_sharp[idx_rr]
                if pol_g == "none" or not tgt_g:
                    continue
                w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                r_basis = _classify_basis(True, pol_sg, pol_g)
                cond_r = _in_set("top", r_trig_m)
                rule = _vote_rule(cond_r, tgt_g, w_eff, pol=pol_g)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("refine", [r_trig_m[0], tgt_g[0]], decode_token, used_names)
                gl = f"draft({_gloss_tokens(r_trig_m[:4], decode_token)}) => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind="r-refine", expr=rule, score_expr=rule, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={
                        "basis": r_basis, "n_units": len(grp),
                        "draft_trig": r_trig_m, "targets": tgt_g, "r_energy": round(ef_g, 3),
                        "r_read_hit": any(g["r_read_hit"] for g in grp),
                        "sel_draft_tr": round(float(np.mean([g["sel_draft_tr"] for g in grp])), 2),
                        "sel_tok_tr": round(float(np.mean([g["sel_tok_tr"] for g in grp])), 2),
                        "r2_tr": round(z["r2_tr"], 4), "r2_va": round(z["r2_va"], 4),
                    },
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[{r_basis}] output-space draft refinement ({len(grp)} poles): {gl}",
                ))
                refine_rules.append((rule, gl))
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]

    # =============================================================================================
    # FAMILY 5f: Blind / Readout-Null Steering Representations (no hardcoded caps when scan_all_eff!)
    # =============================================================================================
    if out_edges_by_source:
        steer_sides = {"q", "k", "a", "b"}
        blind_cands: list[dict[str, Any]] = []
        mlp_5f_pool = superposed_mlp_pool if scan_all_eff else superposed_mlp_pool[:96]
        ov_5f_pool = sel_ov_units if scan_all_eff else sel_ov_units[:64]
        for sc, l, m, sgn in mlp_5f_pool:
            if (l, m) in claimed_mlp or l >= L - 1:
                continue
            unm = f"L{l} MLP {m}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08:
                continue
            ly = lst.layers[l]
            a_all = _layer_act_cpu(l, "mlp")[:, :, m]
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "mlp", "l": l, "h": 0, "idx": m, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": len(out_st), "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _mlp_unit_dof(ly, m),
            })
        for sc, l, h, c, mx in ov_5f_pool:
            if (l, h, c) in claimed_ov or l >= L - 1:
                continue
            unm = f"L{l} OV {h}.{c}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08:
                continue
            ly = lst.layers[l]
            u = h * ly.head_dim + c
            a_all = _layer_act_cpu(l, "ov")[:, :, u]
            sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "ov", "l": l, "h": h, "idx": c, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": len(out_st), "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _ov_unit_dof(ly, h, c),
            })

        blind_cands.sort(key=lambda z: -z["steer_share"])
        if blind_cands:
            vecs_bl = np.stack([c["act_tr"].reshape(-1) for c in blind_cands], axis=0).astype(np.float32)
            bl_groups = _cluster_cosine_fast(vecs_bl, 0.55, signed=True)
            for g_idx in bl_groups:
                sub_grps_b: list[list[dict[str, Any]]] = []
                for k in g_idx:
                    ck = blind_cands[k]
                    placed = False
                    for sg in sub_grps_b:
                        if abs(ck["l"] - sg[0]["l"]) <= 2:
                            sg.append(ck)
                            placed = True
                            break
                    if not placed:
                        sub_grps_b.append([ck])
                for grp in sub_grps_b:
                    trig_m = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
                    tr_in_b = _fast_isin(x_tr, trig_m, isin_lut)
                    va_in_b = _fast_isin(x_va, trig_m, isin_lut)
                    if not (tr_in_b.any() and va_in_b.any() and (~va_in_b).any()):
                        continue
                    ab_bl: dict[str, torch.Tensor] = {}
                    u_ids_bl: list[str] = []
                    for g in grp:
                        if g["kind"] == "mlp":
                            mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["idx"]]
                            ov_f = float(mt[~tr_in_b].mean()) if (~tr_in_b).any() else float(mt.mean())
                            ab_bl[f"L{g['l']} MLP {g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_bl.append(f"L{g['l']} MLP {g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                        else:
                            u_fl = g["h"] * lst.layers[g["l"]].head_dim + g["idx"]
                            ot = _layer_act_cpu(g["l"], "ov")[:vs, :, u_fl]
                            ov_f = float(ot[~tr_in_b].mean()) if (~tr_in_b).any() else float(ot.mean())
                            ab_bl[f"L{g['l']} OV {g['h']}.{g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_bl.append(f"L{g['l']} OV {g['h']}.{g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                    kl_on, kl_off = _val_kl_on_off(va_in_b, ablate=ab_bl)
                    if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                        continue
                    ex_bl = _in_set("in", trig_m)
                    b_dof_bl = sum(g["dof"] for g in grp)
                    e_dof_bl = shrdlu.expr_dof(ex_bl)
                    if e_dof_bl >= b_dof_bl:
                        continue
                    cname = _slug_name("rep", trig_m, decode_token, used_names)
                    gl = f"blind-steer({_gloss_tokens(trig_m[:4], decode_token)}, out_steer={sum(g['steer_share'] for g in grp):.2f})"
                    lyrs_b = sorted({g["l"] for g in grp})
                    circuits.append(_CircuitEntry(
                        name=cname, kind="blind-rep", expr=ex_bl, units=u_ids_bl, layers=lyrs_b,
                        relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof_bl, expr_dof=e_dof_bl,
                        ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                        metrics={
                            "basis": "S->blind(steer)", "n_units": len(grp),
                            "steer_share": round(sum(g["steer_share"] for g in grp), 3),
                            "trig": trig_m,
                        },
                        is_hole=False, gloss=gl, layer=lyrs_b[0], sublayer="blind", head=None,
                        notes=f"[S->blind(steer)] readout-null steering representation ({len(grp)} units): {gl}",
                    ))
                    stream_exprs.append((cname, ex_bl, "blind-rep", gl))
                    grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
                    grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
                    _record_bos_ratio(cname, grp_a_tr)
                    stream_info[cname] = {
                        "kind": "bool", "act_tr": grp_a_tr, "act_va": grp_a_va,
                        "bool_tr": tr_in_b, "bool_va": va_in_b, "gloss": gl,
                        "layer": lyrs_b[0], "sublayer": "mlp",
                    }
                    for g in grp:
                        if g["kind"] == "mlp":
                            claimed_mlp.add((g["l"], g["idx"]))
                            lifted_unit_dof[f"L{g['l']} MLP {g['idx']}"] = g["dof"]
                            unit_to_stream[f"L{g['l']} MLP {g['idx']}"] = cname
                        else:
                            claimed_ov.add((g["l"], g["h"], g["idx"]))
                            lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['idx']}"] = g["dof"]
                            unit_to_stream[f"L{g['l']} OV {g['h']}.{g['idx']}"] = cname

    # =============================================================================================
    # FAMILY 6: Iterative-Peeling Superposition-Resolved Cooperative Circuits
    #   No hardcoded 96/64/16 caps when `scan_all_eff=True`!
    # =============================================================================================
    if cfg.top_k_coop_contexts > 0 and superposed_mlp_pool:
        p_scale_c = float(C / d) if (d > 0 and C > d) else 1.0
        coop_found = 0
        used_coop_conds: set[str] = set()
        max_sel_coop = 32 if scan_all_eff else 16
        for peel_round in range(2):
            if coop_found >= cfg.top_k_coop_contexts:
                break
            pool_units: list[tuple[str, int, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
            mlp_c_pool = superposed_mlp_pool if scan_all_eff else superposed_mlp_pool[:96]
            ov_c_pool = sel_ov_units if scan_all_eff else sel_ov_units[:64]
            for _, l, m, sgn in mlp_c_pool:
                if (l, m) in claimed_mlp:
                    continue
                ly = lst.layers[l]
                a_all = _layer_act_cpu(l, "mlp")[:, :, m]
                pool_units.append(("mlp", l, 0, m, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.mlp[m, 2] * sgn).astype(np.float64), _mlp_unit_dof(ly, m)))
            for _, l, h, c, mx in ov_c_pool:
                if (l, h, c) in claimed_ov:
                    continue
                ly = lst.layers[l]
                u = h * ly.head_dim + c
                a_all = _layer_act_cpu(l, "ov")[:, :, u]
                sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
                pool_units.append(("ov", l, h, c, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.ov[h, c, 2] * sgn).astype(np.float64), _ov_unit_dof(ly, h, c)))

            if len(pool_units) < 3:
                break

            coop_conds: list[tuple[str, Any, np.ndarray, np.ndarray, list[int], str]] = []
            if peel_round == 0:
                if pm_tr is not None:
                    pm_tr_np = pm_tr.detach().cpu().numpy().astype(bool)
                    cand_x = x_tr[pm_tr_np] if pm_tr_np.any() else x_tr.reshape(-1)
                else:
                    cand_x = x_tr.reshape(-1)
                u_toks, u_cnts = np.unique(cand_x, return_counts=True)
                cand_toks = [
                    int(t) for t, c in sorted(zip(u_toks.tolist(), u_cnts.tolist()), key=lambda z: -z[1])
                    if c >= 2
                ][: max(32, cfg.top_k_coop_contexts * 4)]
                for tid in cand_toks:
                    coop_conds.append((f"tok:{tid}", ["=", "in", _tlit(tid)], x_tr == tid, x_va == tid, [tid], _tok_label(tid, decode_token)))
            else:
                for sn, si in stream_info.items():
                    bm_tr, bm_va = si["bool_tr"], si["bool_va"]
                    if int(bm_tr.sum()) >= 2 and int(bm_va.sum()) >= 2 and (~bm_va).any():
                        cex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                        coop_conds.append((f"rep:{sn}", cex, bm_tr, bm_va, [], sn))

            if len(pool_units) < 3 or not coop_conds:
                continue

            N_tr_flat = vs * T
            A_pool = np.stack([p[5].reshape(-1) for p in pool_units], axis=0).astype(np.float32)
            unit_z_mean_bg = np.mean(np.abs(A_pool), axis=1) + 1e-6
            M_tok = np.zeros((N_tr_flat, len(coop_conds)), dtype=np.float32)
            for ci_c, (_, _, tr_m_c, _, _, _) in enumerate(coop_conds):
                m_f = tr_m_c.reshape(-1)
                cnt_c = int(m_f.sum())
                if cnt_c > 0:
                    M_tok[m_f, ci_c] = 1.0 / cnt_c
            mean_on_mat = A_pool @ M_tok
            ratio_mat = mean_on_mat / unit_z_mean_bg[:, None]

            W_r_pool = np.stack(
                [_r_write_dvec(p[1], "mlp" if p[0] == "mlp" else "attn", p[7]) for p in pool_units],
                axis=0,
            )
            te_pool = np.sum((W_r_pool @ G_U) * W_r_pool, axis=1)

            coop_stage1: list[dict[str, Any]] = []
            for ci_c, (ckey, cond_ex, tr_m, va_m, slug_tids, cond_gl) in enumerate(coop_conds):
                if ckey in used_coop_conds:
                    continue
                if int(va_m.sum()) < 2 or not (~va_m).any():
                    continue
                m_on_col = mean_on_mat[:, ci_c]
                rat_col = ratio_mat[:, ci_c]
                hit_pi = np.flatnonzero((rat_col >= 2.0) & (m_on_col > 0.1))
                if hit_pi.size < 3:
                    continue
                hit_sc = rat_col[hit_pi] * m_on_col[hit_pi]
                top_ord = hit_pi[np.argsort(-hit_sc)[:max_sel_coop]]
                # Filter to units with individual r2_tr >= 0.15 on `tr_m` so unrelated units aren't falsely zeroed!
                m_f = tr_m.reshape(-1)
                A_sub = A_pool[top_ord].astype(np.float64)
                keep_r2 = np.array(
                    [_mask_pos_r2(A_sub[ii], m_f) >= 0.15 for ii in range(A_sub.shape[0])],
                    dtype=bool,
                )
                if int(keep_r2.sum()) < 3:
                    continue
                pis_arr = top_ord[keep_r2]
                m_ons_arr = m_on_col[pis_arr].astype(np.float64)
                sel_idx = [(float(rat_col[pi] * m_on_col[pi]), int(pi), float(m_on_col[pi])) for pi in pis_arr.tolist()]
                w_sum = m_ons_arr @ W_r_pool[pis_arr]
                coop_stage1.append({
                    "ckey": ckey, "cond_ex": cond_ex, "tr_m": tr_m, "va_m": va_m,
                    "slug_tids": slug_tids, "cond_gl": cond_gl,
                    "pis_arr": pis_arr, "sel_idx": sel_idx, "w_sum": w_sum,
                })

            round_claimed_any = False
            if coop_stage1:
                coop_sharp_all = _batch_sharp_dvecs(
                    W_U_dt,
                    [z["w_sum"] for z in coop_stage1],
                    d_model=d, max_targets=4,
                    min_energy_frac=max(0.18, cfg.min_wu_energy_frac),
                )
                for idx_cs, z in enumerate(coop_stage1):
                    if coop_found >= cfg.top_k_coop_contexts:
                        break
                    ckey = z["ckey"]
                    if ckey in used_coop_conds:
                        continue
                    cond_ex, tr_m, va_m = z["cond_ex"], z["tr_m"], z["va_m"]
                    slug_tids, cond_gl = z["slug_tids"], z["cond_gl"]
                    pis_arr, sel_idx = z["pis_arr"], z["sel_idx"]
                    pol_c, tgt_c, ef_c, mean_c = coop_sharp_all[idx_cs]
                    if pol_c == "none" or not tgt_c:
                        continue
                    k_tgt = len(tgt_c)
                    te_sel = te_pool[pis_arr]
                    W_r_sel = W_r_pool[pis_arr]
                    same_num = np.sum((W_r_sel @ W_U_np[tgt_c].astype(np.float64).T) ** 2, axis=1)
                    U_sel_t = (torch.as_tensor(np.ascontiguousarray(W_r_sel, dtype=np.float32), device=dev, dtype=dt) @ W_U_dt.T).float()
                    topk_num = U_sel_t.square().topk(k_tgt, dim=-1).values.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
                    valid_te = te_sel >= 1e-12
                    indiv_same_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * same_num / np.maximum(te_sel, 1e-12)), 0.0)
                    indiv_topk_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * topk_num / np.maximum(te_sel, 1e-12)), 0.0)
                    mean_indiv = max(float(np.mean(indiv_same_efs)), float(np.mean(indiv_topk_efs)))
                    if ef_c <= 1.25 * mean_indiv:
                        continue

                    ab_bank: dict[str, torch.Tensor] = {}
                    u_ids_c: list[str] = []
                    lyrs_c: set[int] = set()
                    b_dof_c = 0
                    for _, pi, _ in sel_idx:
                        kind_p, lp, hp, idxp, sgnp, _, _, _, dof_p = pool_units[pi]
                        lyrs_c.add(lp)
                        b_dof_c += dof_p
                        if kind_p == "mlp":
                            mt = _layer_act_cpu(lp, "mlp")[:vs, :, idxp]
                            ov_f = float(mt[~tr_m].mean()) if (~tr_m).any() else float(mt.mean())
                            ab_bank[f"L{lp} MLP {idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_c.append(f"L{lp} MLP {idxp}{'+' if sgnp > 0 else '-'}")
                        else:
                            u_flat = hp * lst.layers[lp].head_dim + idxp
                            ot = _layer_act_cpu(lp, "ov")[:vs, :, u_flat]
                            ov_f = float(ot[~tr_m].mean()) if (~tr_m).any() else float(ot.mean())
                            ab_bank[f"L{lp} OV {hp}.{idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_c.append(f"L{lp} OV {hp}.{idxp}{'+' if sgnp > 0 else '-'}")
                    kl_on, kl_off = _val_kl_on_off(va_m, ablate=ab_bank)
                    if not skip_causal and kl_on <= max(1e-4, 1.5 * kl_off):
                        continue

                    w_eff = _round_clean(abs(mean_c / max(rho_out_tr, 1e-6)))
                    if float(w_eff) <= 0.05:
                        continue
                    if ckey.startswith("rep:"):
                        _materialize_stream(ckey[4:])
                    rule = _vote_rule(cond_ex, tgt_c, w_eff, pol=pol_c)
                    e_dof = shrdlu.expr_dof(rule)
                    if e_dof >= b_dof_c:
                        continue
                    cname = _slug_name("coop", slug_tids + [tgt_c[0]], decode_token, used_names)
                    gl = f"{cond_gl} => {pol_c} {_gloss_tokens(tgt_c[:4], decode_token)} ({len(sel_idx)} superposed units, peel={peel_round}, sharpen {ef_c / max(mean_indiv, 1e-4):.1f}x)"
                    coop_metrics: dict[str, Any] = {
                        "basis": "S->R", "n_units": len(sel_idx), "peel_round": peel_round,
                        "sum_energy_frac": round(ef_c, 3), "mean_indiv_energy_frac": round(mean_indiv, 3),
                        "sharpen_ratio": round(ef_c / max(mean_indiv, 1e-4), 2),
                        "cond": cond_gl, "targets": tgt_c,
                        "cond_expr": copy.deepcopy(cond_ex),
                    }
                    if peel_round == 0:
                        coop_metrics["trig"] = list(slug_tids)
                    elif peel_round == 1 and ckey.startswith("rep:"):
                        coop_metrics["composed_from"] = ckey[4:]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="coop-rule", expr=rule, score_expr=rule, units=u_ids_c, layers=sorted(lyrs_c),
                        relp_score=float(kl_on), bank_dof=b_dof_c, expr_dof=e_dof,
                        ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                        metrics=coop_metrics,
                        is_hole=False, gloss=gl, layer=min(lyrs_c), sublayer="coop", head=None,
                        notes=f"peeled cooperative {pol_c} ({gl})",
                    ))
                    combine_rules.append((rule, gl))
                    used_coop_conds.add(ckey)
                    round_claimed_any = True
                    for _, pi, _ in sel_idx:
                        kind_p, lp, hp, idxp, _, _, _, _, dof_p = pool_units[pi]
                        if kind_p == "mlp":
                            claimed_mlp.add((lp, idxp))
                            lifted_unit_dof[f"L{lp} MLP {idxp}"] = dof_p
                        else:
                            claimed_ov.add((lp, hp, idxp))
                            lifted_unit_dof[f"L{lp} OV {hp}.{idxp}"] = dof_p
                    coop_found += 1
            if not round_claimed_any and peel_round == 0:
                continue

    # =============================================================================================
    # FAMILY 7: Final-Layer W_U-Null-Space Temperature / Entropy Control (`(/ lg T)`)
    # =============================================================================================
    scale_temp_entry: _CircuitEntry | None = None
    if null_temp_units:
        l_last = L - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act_all = _layer_act_cpu(l_last, "mlp")[:, :, m_idxs].astype(np.float64)
        rw_last = _bank_readout_w(l_last)
        nt_delta = (m_act_all @ ly_last.mlp[m_idxs, 2].astype(np.float64)) * rw_last
        r_out_64 = r_out_all.astype(np.float64)
        rho_w_tr = np.sqrt(np.mean(r_out_64[:vs] ** 2, axis=-1) + EPS)
        rho_wo_tr = np.sqrt(np.mean((r_out_64[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_tr = float(np.median(rho_w_tr / np.maximum(rho_wo_tr, 1e-8)))
        rho_w_va = np.sqrt(np.mean(r_out_64[vs:] ** 2, axis=-1) + EPS)
        rho_wo_va = np.sqrt(np.mean((r_out_64[vs:] - nt_delta[vs:]) ** 2, axis=-1) + EPS)
        t_ratio_va = rho_w_va / np.maximum(rho_wo_va, 1e-8)
        t_va = float(np.median(t_ratio_va))
        t_med = _round_clean(t_tr)
        st_ex = ["/", "lg", t_med]
        b_dof_st = sum(_mlp_unit_dof(ly_last, m) for m in m_idxs)
        e_dof_st = shrdlu.expr_dof(st_ex)
        if abs(float(t_med) - 1.0) > 0.03 and abs(t_va - t_tr) < 0.15 and float(np.std(t_ratio_va)) < 0.25 and e_dof_st < b_dof_st:
            scale_temp_entry = _CircuitEntry(
                name="temp-ctrl", kind="scale-temp", expr=st_ex,
                units=[f"L{l_last} MLP {m}" for m in m_idxs], layers=[l_last],
                relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=b_dof_st, expr_dof=e_dof_st,
                metrics={"n_units": len(m_idxs), "T_med": t_med, "T_val": round(t_va, 4), "rw_last": round(rw_last, 4)},
                is_hole=False, gloss=f"W_U-null-space output temperature T={t_med}",
                layer=l_last, sublayer="mlp", head=None,
                notes=f"{len(m_idxs)} W_U-null-space entropy/temperature units (T={t_med}, val={t_va:.3f})",
            )
            circuits.append(scale_temp_entry)
            for m in m_idxs:
                claimed_mlp.add((l_last, m))
                lifted_unit_dof[f"L{l_last} MLP {m}"] = _mlp_unit_dof(ly_last, m)

    # Free per-layer caches now that lifting is complete!
    for l_ev in range(l_lo, l_hi):
        lift_ctx.evict_layer(l_ev)

    unit_edges = ug_edges

    # =============================================================================================
    # Assemble Clean, Human-Readable, Executable v4 `.shrdlu` Program!
    # =============================================================================================
    body: list[Any] = []
    stream_names: list[str] = []
    gloss_map: dict[str, str] = {}
    for sname, sexpr, skind, sgloss in stream_exprs:
        body.append(["define", sname, sexpr])
        stream_names.append(sname)
        if sgloss:
            gloss_map[sname] = sgloss
        if sname in stream_info and sname not in bos_ratios:
            _record_bos_ratio(sname, stream_info[sname]["act_tr"])

    unclaimed_ov = [z for z in sel_ov_units if (z[1], z[2], z[3]) not in claimed_ov]
    unclaimed_mlp = [z for z in mlp_rank if (z[1], z[2]) not in claimed_mlp]
    has_residual = bool(unclaimed_ov or unclaimed_mlp or not combine_rules)

    all_terms: list[Any] = [r for r, _ in combine_rules]
    if has_residual:
        hole_ins = stream_names[:16] if stream_names else ["in"]
        all_terms.append(_hole_expr(hole_ins, ["vec", "out"]))

    draft_expr = _score_sum_expr(all_terms)
    if refine_rules:
        body.append(["define", "draft", draft_expr])
        body.append(["define", "top", ["argmax", "draft"]])
        final_comb = _score_sum_expr([r for r, _ in refine_rules], init="draft")
        if scale_temp_entry is not None:
            body.append(["define", "lg", final_comb])
            body.append(["/", "lg", scale_temp_entry.metrics["T_med"]])
        else:
            body.append(final_comb)
    elif scale_temp_entry is not None:
        body.append(["define", "lg", draft_expr])
        body.append(["/", "lg", scale_temp_entry.metrics["T_med"]])
    else:
        body.append(draft_expr)

    prog = _make_program(lst, int(T), body, tokenizer=tok_id)
    raw_text = shrdlu.format_program(prog)
    if gloss_map:
        out_lines: list[str] = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog, vocab_size=V if tok_id else None)

    # Optionally execute the pure symbolic program on held-out `x_val` (zero full `[B, T, V]` alloc!)
    sym_eval_stats: dict[str, Any] = {}
    if cfg.eval_symbolic and not issues and (combine_rules or refine_rules):
        try:
            n_ev = min(int(x_val.shape[0]), 4, max(1, 4_000_000 // max(1, T * C)))
            xv_small = x_val[:n_ev].detach().cpu()
            ev = shrdlu.eval_program(prog, xv_small, encode_token=encode_token, vocab_size=C)
            lg_sym = ev.value.data.float()
            scope_m = (
                pm_val[:n_ev].detach().cpu().bool()
                if pm_val is not None
                else torch.ones(lg_sym.shape[:2], dtype=torch.bool)
            )
            pos_max = lg_sym.amax(dim=-1)
            active_m = scope_m & (pos_max > 0.5)
            frac_active = float(active_m.float().sum().item() / max(1, int(scope_m.sum().item())))
            sym_eval_stats["symbolic_active_pos_frac"] = round(frac_active, 4)
            if active_m.any():
                if _use_hidden_kl and base_hidden_val is not None:
                    bl_small = (base_hidden_val[:n_ev].to(device=dev, dtype=dt) @ W_U_dt.T).float().cpu()
                else:
                    assert base_logits_val is not None
                    bl_small = base_logits_val[:n_ev].detach().float().cpu()
                sym_top1 = lg_sym.argmax(dim=-1)
                mod_top1 = bl_small.argmax(dim=-1)
                mod_top5 = bl_small.topk(min(5, C), dim=-1).indices
                ag1 = float((sym_top1[active_m] == mod_top1[active_m]).float().mean().item())
                ag5 = float((mod_top5[active_m] == sym_top1[active_m].unsqueeze(-1)).any(dim=-1).float().mean().item())
                sym_eval_stats["symbolic_active_top1_agree"] = round(ag1, 4)
                sym_eval_stats["symbolic_active_top5_agree"] = round(ag5, 4)
                conf_m = scope_m & (pos_max >= 2.0)
                if conf_m.any():
                    sym_eval_stats["symbolic_confident_pos_frac"] = round(float(conf_m.float().sum().item() / max(1, int(scope_m.sum().item()))), 4)
                    sym_eval_stats["symbolic_confident_top1_agree"] = round(float((sym_top1[conf_m] == mod_top1[conf_m]).float().mean().item()), 4)
                    sym_eval_stats["symbolic_confident_top5_agree"] = round(float((mod_top5[conf_m] == sym_top1[conf_m].unsqueeze(-1)).any(dim=-1).float().mean().item()), 4)
        except Exception as exc:
            sym_eval_stats["eval_error"] = str(exc)

    lifted_circuits = [c for c in circuits if not c.is_hole]
    total_bank_dof = sum(lifted_unit_dof.values()) if lifted_unit_dof else sum(c.bank_dof for c in lifted_circuits)
    lifted_dof = sum(c.expr_dof for c in lifted_circuits)
    total_lifted_units = len({u for c in lifted_circuits for u in c.units})

    kind_counts: dict[str, int] = {}
    basis_counts: dict[str, int] = {}
    for c in lifted_circuits:
        kind_counts[c.kind] = kind_counts.get(c.kind, 0) + 1
        b_tag = c.metrics.get("basis")
        if b_tag:
            basis_counts[b_tag] = basis_counts.get(b_tag, 0) + 1

    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, unit_edges, bos_ratios=bos_ratios)
    ev_ag = sym_eval_stats.get("symbolic_active_top1_agree")
    n_sel = max(1, len(sel_ov_units) + len(mlp_rank))
    n_cl = len(claimed_ov) + len(claimed_mlp)
    hole_frac = max(0.0, min(1.0, 1.0 - n_cl / n_sel))
    p_dof = shrdlu.program_dof(prog)
    out_stats: dict[str, Any] = {
        "pass": "dual_lens",
        "circuits_lifted": len(lifted_circuits),
        "circuits_by_kind": kind_counts,
        "circuits_by_basis": basis_counts,
        "units_lifted": total_lifted_units,
        "edges_traced": len(unit_edges),
        "rep_graph_summary": rep_graph["summary"],
        "seed_ledger_streams": len(seed_streams) if seed_streams else 0,
        "ov_units_claimed": len(claimed_ov),
        "ov_units_selected": len(sel_ov_units),
        "mlp_units_claimed": len(claimed_mlp),
        "mlp_units_selected": len(mlp_rank),
        "combine_rules": len(combine_rules),
        "refine_rules": len(refine_rules),
        "has_scale_temp": scale_temp_entry is not None,
        "bank_dof": total_bank_dof,
        "lifted_expr_dof": lifted_dof,
        "program_dof": p_dof,
        "dof_ratio": round(lifted_dof / max(1, total_bank_dof), 5) if total_bank_dof else 0.0,
        "symbolic_eval": sym_eval_stats,
        "check_issues": issues,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
    if simp_stats is not None:
        out_stats["simplified_first"] = True
        out_stats["simplify_stats"] = simp_stats
        out_stats["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))
        subcircuit_metrics["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=ev_ag,
        hole_fraction=round(hole_frac, 4),
        stats=out_stats,
        edges=unit_edges,
        subcircuit_metrics=subcircuit_metrics,
        rep_graph=rep_graph,
    )


# --- Unified S/R/Ledger Decompiler Driver --------------------------------------------------------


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
            from . import simplify as _simp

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
        ug_edges_eff: list[dict[str, Any]] = []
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
            ug_edges_eff = ug_graph["edges"]
            if router_importance_eff is None:
                router_importance_eff = ug_graph.get("router_importance")
        ug_edges = ug_edges_eff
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

    ledger_res: DecompileResult | None = None
    verified_ledger_streams: dict[str, LedgerStream] = {}
    if can_run_ledger:
        ledger_res, verified_ledger_streams = _lift_ledger_peel_loop(
            lst,
            x,
            cfg=cfg,
            dt=dt,
            ug_edges=ug_edges,
            rs_lenses=rs_lenses,
            t_start=t_start,
            simp_stats=simp_stats,
            router_importance=router_importance,
        )
        ledger_solved = (
            ledger_res.eval_agree is not None
            and ledger_res.eval_agree >= cfg.min_causal_agree
        )
        if ledger_solved or lst.vocab is None or lst.readout != "all":
            return ledger_res

    if lst.vocab is not None and lst.readout == "all":
        if relp_scores is None:
            from . import relp as _relp

            relp_scores = _relp.relp_attribution(lst, x_tr_dev, dtype=dt, device=dev, pos_mask=pm_tr)
        merged_seeds = {
            nm: st for nm, st in verified_ledger_streams.items()
            if not (isinstance(st.expr, str) and st.layer >= max(1, lst.n_layers // 2))
        }
        if seed_streams:
            merged_seeds.update(seed_streams)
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
        dl_lifted = int(dual_res.stats.get("circuits_lifted", 0))
        dl_sym_eval = dual_res.stats.get("symbolic_eval") or {}
        dl_active = float(dl_sym_eval.get("symbolic_active_pos_frac", 0.0))
        dl_has_signal = dl_lifted > 0 and (
            int(dual_res.stats.get("refine_rules", 0)) > 0
            or dl_active > 0.0
            or (dual_res.eval_agree is not None and dual_res.eval_agree > 0.0)
        )
        # Never discard a higher-agreement Stage 2A Ledger result for a worse Stage 2B result;
        # when Stage 2A didn't solve readout (`eval_agree is None`), prefer Stage 2B if it has clean signal!
        ld_ag = -1.0 if ledger_res.eval_agree is None else float(ledger_res.eval_agree)
        dl_ag = -1.0 if dual_res.eval_agree is None else float(dual_res.eval_agree)
        dl_issues = dual_res.stats.get("check_issues") or []
        ld_issues = ledger_res.stats.get("check_issues") or []
        prefer_dual = (
            dl_has_signal
            and (len(dl_issues) <= len(ld_issues))
            and (
                (dl_ag > ld_ag + 1e-4)
                or (
                    ledger_res.eval_agree is None
                    and (
                        dual_res.hole_fraction <= ledger_res.hole_fraction + 0.05
                        or int(dual_res.stats.get("refine_rules", 0)) > 0
                    )
                )
            )
        )
        if prefer_dual:
            return dual_res
        return ledger_res

    assert ledger_res is not None
    return ledger_res


# --- Prompt-Level Siphonophore Zooid & Representation Circuit Decompiler (v4) --------------------


def decompile_prompt(
    lst: asm.Listing,
    x_prompt: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    x_bg: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    config: DecompileConfig | None = None,
    max_zooids: int = 4,
    max_reps: int = 12,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> DecompileResult:
    """Decompile the mechanistic representation circuit of a single prompt (`B == 1`) into v4 `.shrdlu`."""
    t_start = time.perf_counter()
    tok_id_p, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_p = bool(tok_id_p and decode_token is not None)
    _in_set_p = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    _tlit_p = lambda tid: _tok_lit(
        tid, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    _vote_p = lambda cond, tids, w, pol="boost": _score_vote_expr(
        cond, tids, w, polarity=pol, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    if x_prompt.ndim == 1:
        x_1 = x_prompt.unsqueeze(0)
    elif x_prompt.ndim == 2 and x_prompt.shape[0] == 1:
        x_1 = x_prompt
    else:
        raise ValueError(f"decompile_prompt expects [T] or [1, T], got shape {tuple(x_prompt.shape)}")
    if lst.vocab is None:
        raise ValueError("decompile_prompt currently requires a discrete-token listing (vocab is not None)")

    cfg = config or DecompileConfig()
    req_dev = device if device is not None else cfg.device
    req_dt = dtype if dtype is not None else cfg.dtype
    if req_dt is None:
        req_dt = torch.float32
    dev, dt = resolve_eval_device_dtype(req_dev, req_dt, fallback_device=x_1.device, work_size=x_1.numel() * lst.d)
    x_dev = x_1.to(dev)
    T = int(x_dev.shape[1])
    t_pos = target_pos if target_pos >= 0 else (T + target_pos)
    if not (0 <= t_pos < T):
        raise ValueError(f"target_pos={target_pos} out of range for prompt length {T}")

    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    x_np = x_1[0].detach().cpu().numpy()
    prep = interp.prepare_listing(lst, dev, dt, logits_only=False)
    base_run = interp.interpret(lst, x_dev, dtype=dt, device=dev, prepared=prep)

    base_lg_all = base_run.logits
    if base_lg_all.ndim == 3:
        lg_tgt = base_lg_all[0, t_pos].detach().float()
    else:
        lg_tgt = base_lg_all[0].detach().float()
    top2_ids = lg_tgt.topk(min(2, C)).indices.cpu().tolist()
    if target_tokens is None:
        ans_id = int(top2_ids[0])
        dist_id = int(top2_ids[1]) if len(top2_ids) > 1 else ans_id
        t_spec: tuple[int, int] | int | None = (ans_id, dist_id) if ans_id != dist_id else ans_id
    elif isinstance(target_tokens, tuple):
        ans_id, dist_id = int(target_tokens[0]), int(target_tokens[1])
        t_spec = (ans_id, dist_id)
    else:
        ans_id = int(target_tokens)
        dist_id = int(top2_ids[1]) if (len(top2_ids) > 1 and int(top2_ids[0]) == ans_id) else int(top2_ids[0])
        t_spec = ans_id

    base_margin = float((lg_tgt[ans_id] - lg_tgt[dist_id]).item()) if ans_id != dist_id else float(lg_tgt[ans_id].item())

    pm_1 = torch.zeros((1, T), dtype=torch.float32, device=dev)
    pm_1[0, t_pos] = 1.0

    unit_budget = {
        "ov": min(cfg.top_k_ov_units, 64),
        "mlp": min(cfg.top_k_mlp_units, 96),
        "q": min(cfg.top_k_qk_units, 48),
        "k": min(cfg.top_k_qk_units, 48),
        "alpha": min(cfg.top_k_ctrl_units, 16),
        "beta": min(cfg.top_k_ctrl_units, 16),
    }

    # --- Step 1: Primary signed single-prompt RelP trace ---
    ug_main, scores_main = unit_graph.trace_listing(
        lst,
        x_dev,
        scalar=(C == 1),
        min_edge=max(0.015, cfg.min_relp_edge),
        unit_budget=unit_budget,
        pos_mask=pm_1 if lst.readout == "all" else None,
        dtype=dt,
        device=dev,
        return_scores=True,
        signed=True,
        target_tokens=t_spec,
        include_routers=(lst.routing_block_size > 0),
    )
    all_edges: list[dict[str, Any]] = list(ug_main["edges"])

    # --- Step 2: Fit dual R/S lenses ---
    rs_lenses: lens.RSLenses | None = None
    if cfg.fit_rs_lens and L >= 1:
        x_lens = x_bg.to(dev) if x_bg is not None else x_dev
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_lens,
            device=dev,
            dtype=dt,
            skip_first=0 if x_bg is None else min(4, max(0, int(x_lens.shape[1]) // 8)),
            max_docs=min(int(x_lens.shape[0]), 16),
            max_seq=min(int(x_lens.shape[1]), 128),
        )

    W_U_dev = prep.reads.float()
    W_E_dev = prep.embed.float()
    r_out_1 = base_run.resid["output"][0].detach().float().cpu().numpy().astype(np.float64)
    rho_out = float(np.sqrt(np.mean(r_out_1[min(t_pos, len(r_out_1) - 1)] ** 2) + EPS))

    def _bank_rw(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _r_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_write(l, site, vec_d, W_U_dev)
        return (W_U_dev @ torch.as_tensor((vec_d * _bank_rw(l)).astype(np.float32), device=dev)).detach().cpu().numpy()

    def _s_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        return (W_E_dev @ torch.as_tensor(vec_d.astype(np.float32), device=dev)).detach().cpu().numpy()

    # --- Step 3: Siphonophore Zooid Discovery & Tracing ---
    spine_reads: list[dict[str, Any]] = []
    zooids: list[dict[str, Any]] = []
    zooid_units: set[str] = set()
    if max_zooids > 0 and L >= 2:
        prev_top = -1
        flip_cands: list[tuple[float, int, int, torch.Tensor]] = []
        for l in range(L - 1):
            r_key = f"L{l + 1} attn"
            if r_key not in base_run.resid:
                continue
            r_l = base_run.resid[r_key][0].detach().float()
            p_idx = min(t_pos, int(r_l.shape[0]) - 1)
            r_vec = r_l[p_idx]
            if rs_lenses is not None:
                R_m = torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                lg_l = (r_vec @ R_m.T) @ W_U_dev.T
            else:
                lg_l = (r_vec * _bank_rw(l)) @ W_U_dev.T
            top2_l = lg_l.topk(min(2, C))
            t1_l = int(top2_l.indices[0].item())
            gap_l = float((top2_l.values[0] - top2_l.values[1]).item()) if C > 1 else float(top2_l.values[0].item())
            spine_reads.append({
                "layer": l, "pos": p_idx, "top1": t1_l,
                "label": _tok_label(t1_l, decode_token), "margin": round(gap_l, 3),
            })
            if t1_l != prev_top and gap_l > 0.5:
                if rs_lenses is not None:
                    r_dir = W_U_dev[t1_l] @ torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                else:
                    r_dir = W_U_dev[t1_l]
                flip_cands.append((gap_l, l, t1_l, r_dir.detach()))
                prev_top = t1_l

        flip_cands.sort(key=lambda z: -z[0])
        for gap_l, l_z, tok_z, r_dir_z in flip_cands[:max_zooids]:
            z_graph, _ = unit_graph.trace_listing(
                lst, x_dev, scalar=(C == 1), min_edge=max(0.03, cfg.min_relp_edge),
                unit_budget={"ov": 24, "mlp": 32, "q": 16, "k": 16, "alpha": 8, "beta": 8},
                dtype=dt, device=dev, return_scores=True, signed=True,
                target_site=(l_z, t_pos, r_dir_z),
            )
            top_z_nodes = sorted(z_graph["nodes"], key=lambda n: -float(n["relp"]))[:8]
            z_unames = [str(n["name"]) for n in top_z_nodes if float(n["relp"]) > 0]
            zooid_units.update(z_unames)
            for e in z_graph["edges"]:
                e_copy = dict(e)
                e_copy["zooid"] = f"L{l_z}:{_tok_label(tok_z, decode_token)}"
                all_edges.append(e_copy)
            zooids.append({
                "layer": l_z, "pos": t_pos, "tok": tok_z,
                "label": _tok_label(tok_z, decode_token), "margin": round(gap_l, 3),
                "top_units": z_unames[:6], "n_edges": len(z_graph["edges"]),
            })

    # --- Step 4: Collect top prompt-active OV & MLP units and cluster into Representations ---
    out_by_src: dict[str, list[dict[str, Any]]] = {}
    for e in all_edges:
        out_by_src.setdefault(str(e["source"]), []).append(e)

    unit_records: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    cand_u_list: list[tuple[float, str, int, str, int, int]] = []
    for l, ly in enumerate(lst.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores_main["ov"][l, h, c])
                unm = f"L{l} OV {h}.{c}"
                if sc > 0 or unm in zooid_units:
                    cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "ov", h, c))
        for m in range(lst.mlp_dim):
            sc = float(scores_main["mlp"][l, m])
            unm = f"L{l} MLP {m}"
            if sc > 0 or unm in zooid_units:
                cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "mlp", 0, m))
    cand_u_list.sort(key=lambda z: -z[0])
    max_sc_p = cand_u_list[0][0] if cand_u_list else 1.0

    for sc, unm, l, kind_u, h, idx in cand_u_list[:48]:
        if unm in seen_u or sc < 0.02 * max(max_sc_p, 1e-12):
            continue
        seen_u.add(unm)
        ly = lst.layers[l]
        if kind_u == "ov":
            u_flat = h * ly.head_dim + idx
            act_1 = base_run.layers[l]["ov"][0, :, u_flat].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.ov[h, idx, 2].astype(np.float64)
            site_u = "attn"
            dof_u = _ov_unit_dof(ly, h, idx)
        else:
            act_1 = base_run.layers[l]["mlp"][0, :, idx].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.mlp[idx, 2].astype(np.float64)
            site_u = "mlp"
            dof_u = _mlp_unit_dof(ly, idx)

        p_len = len(act_1)
        a_tgt = float(act_1[min(t_pos, p_len - 1)])
        peak_p = int(np.argmax(np.abs(act_1)))
        a_peak = float(act_1[peak_p])
        eff_a = a_tgt if abs(a_tgt) >= 0.25 * max(abs(a_peak), 1e-8) else a_peak
        if abs(eff_a) < 1e-5:
            continue
        w_eff = w_out * eff_a
        u_r = _r_proj(l, site_u, w_eff)
        u_s = _s_proj(l, site_u, w_eff)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))
        m_push = float(u_r[ans_id] - u_r[dist_id]) if ans_id != dist_id else float(u_r[ans_id])
        bos_dom = (abs(float(act_1[0])) > 2.5 * (float(np.mean(np.abs(act_1[1:]))) + 1e-6)) if p_len >= 2 else False
        out_st = [e for e in out_by_src.get(unm, ()) if str(e.get("side", "")) in ("q", "k", "a", "b")]
        steer_out_sh = sum(float(e.get("share", 0.0)) for e in out_st)
        steer_targets = sorted({str(e["target"]) for e in out_st})

        r_norm = float(np.linalg.norm(u_r)) + 1e-12
        s_norm = float(np.linalg.norm(u_s)) + 1e-12
        unit_records.append({
            "unit": unm, "kind": kind_u, "l": l, "h": h, "idx": idx, "site": site_u,
            "relp": sc, "dof": dof_u, "act": act_1, "eff_a": eff_a, "peak_pos": peak_p,
            "peak_tok": int(x_np[min(peak_p, T - 1)]), "w_eff": w_eff,
            "u_r": u_r, "u_s": u_s, "r_unit": (u_r / r_norm).astype(np.float32), "s_unit": (u_s / s_norm).astype(np.float32),
            "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
            "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
            "margin_push": m_push, "bos_dom": bos_dom,
            "steer_out_sh": steer_out_sh, "steer_targets": set(steer_targets),
            "in_zooid": unm in zooid_units,
        })

    # Vectorized joint (R, S, blind-steer) representation clustering!
    clusters: list[list[dict[str, Any]]] = []
    if unit_records:
        n_ur = len(unit_records)
        R_mat = np.stack([u["r_unit"] for u in unit_records], axis=0)
        S_mat = np.stack([u["s_unit"] for u in unit_records], axis=0)
        W_mat = np.stack([u["w_eff"].astype(np.float32) for u in unit_records], axis=0)
        W_norm = W_mat / np.maximum(np.linalg.norm(W_mat, axis=1, keepdims=True), 1e-12)
        cos_r_m = R_mat @ R_mat.T
        cos_s_m = S_mat @ S_mat.T
        cos_w_m = W_norm @ W_norm.T
        adj_ur = np.minimum(cos_r_m, cos_s_m) >= 0.40
        for i in range(n_ur):
            if unit_records[i]["pol_r"] != "none":
                continue
            sti = unit_records[i]["steer_targets"]
            if not sti:
                continue
            for j in range(i + 1, n_ur):
                if unit_records[j]["pol_r"] == "none" and (sti & unit_records[j]["steer_targets"]) and cos_w_m[i, j] >= 0.35:
                    adj_ur[i, j] = adj_ur[j, i] = True
        used_ur: set[int] = set()
        for i in range(n_ur):
            if i in used_ur:
                continue
            grp_idx = [i]
            used_ur.add(i)
            for j in range(i + 1, n_ur):
                if j not in used_ur and adj_ur[i, j]:
                    grp_idx.append(j)
                    used_ur.add(j)
            clusters.append([unit_records[k] for k in grp_idx])

    used_names: set[str] = set(_RESERVED_SHRDLU_NAMES)
    circuits: list[_CircuitEntry] = []
    body: list[Any] = []
    gloss_map: dict[str, str] = {}
    combine_rules: list[Any] = []
    bos_ratios: dict[str, float] = {}
    rep_unit_set: set[str] = set()

    clusters.sort(key=lambda g: -sum(u["relp"] for u in g))
    for grp in clusters[:max_reps]:
        u_r_sum = sum(u["u_r"] for u in grp)
        u_s_sum = sum(u["u_s"] for u in grp)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        tot_mpush = sum(u["margin_push"] for u in grp)
        peak_toks = list(dict.fromkeys(u["peak_tok"] for u in grp))[:4]
        is_inh = all(u["bos_dom"] for u in grp)
        is_blind = (pol_r == "none" and sum(u["steer_out_sh"] for u in grp) >= 0.08)
        is_zooid = any(u["in_zooid"] for u in grp)

        if is_inh:
            rep_ex: Any = ["=", "in", _tlit_p(int(x_np[0]))]
            pref = "inh"
        elif peak_toks:
            rep_ex = _in_set_p("in", peak_toks)
            pref = "blind" if is_blind else ("zooid" if is_zooid else "rep")
        else:
            rep_ex = _hole_expr(["in"], "bool")
            pref = "rep"

        slug_t = tgt_r[:1] if tgt_r else peak_toks[:1]
        cname = _slug_name(pref, slug_t, decode_token, used_names)
        u_ids = [u["unit"] for u in grp]
        lyrs = sorted({u["l"] for u in grp})
        b_dof = sum(u["dof"] for u in grp)
        e_dof = shrdlu.expr_dof(rep_ex)
        basis_tag = "S->blind(steer)" if is_blind else ("S->S+R" if (pol_s != "none" and pol_r != "none") else ("S->R" if pol_r != "none" else ("S->S" if pol_s != "none" else "S->latent")))

        gl_parts = [f"in({_gloss_tokens(peak_toks[:3], decode_token) or peak_toks[:3]})"]
        if pol_r != "none" and tgt_r:
            gl_parts.append(f"{pol_r}({_gloss_tokens(tgt_r[:3], decode_token) or tgt_r[:3]})")
        elif is_blind:
            gl_parts.append(f"steer({len(set().union(*(u['steer_targets'] for u in grp)))} Q/K)")
        if is_inh:
            gl_parts.append("inherent/BOS")
        if is_zooid:
            gl_parts.append("zooid")
        gl = " -> ".join(gl_parts)

        bos_ratios[cname] = 5.0 if is_inh else 0.5
        body.append(["define", cname, rep_ex])
        gloss_map[cname] = gl
        rep_unit_set.update(u_ids)

        sc_p = None
        if pol_r in ("boost", "suppress") and tgt_r:
            w_p = _round_clean(max(0.1, abs(mean_r / max(rho_out, 1e-6))))
            sc_p = _vote_p(cname, tgt_r, w_p, pol=pol_r)
            combine_rules.append(sc_p)
        elif abs(tot_mpush) > 0.15 * max(abs(base_margin), 0.5):
            rk_m = "boost" if tot_mpush > 0 else "suppress"
            w_p = _round_clean(max(0.1, abs(tot_mpush / max(rho_out, 1e-6))))
            sc_p = _vote_p(cname, [ans_id], w_p, pol=rk_m)
            combine_rules.append(sc_p)

        circuits.append(_CircuitEntry(
            name=cname,
            kind="blind-rep" if is_blind else ("zooid-rep" if is_zooid else "prompt-rep"),
            expr=rep_ex, score_expr=sc_p, units=u_ids, layers=lyrs,
            relp_score=sum(u["relp"] for u in grp),
            bank_dof=b_dof, expr_dof=e_dof,
            metrics={
                "basis": basis_tag, "n_units": len(grp),
                "margin_push": round(tot_mpush, 4),
                "root_type": "inherent" if is_inh else "dependent",
                "in_zooid": is_zooid, "r_targets": tgt_r, "s_targets": tgt_s,
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="prompt-rep",
            notes=f"[{basis_tag}] prompt representation ({len(grp)} units, Δmargin={tot_mpush:+.3f}): {gl}",
        ))

    # --- Step 5: Lift Prompt Split-Q/K `bTGA` Steering Pathways (v4 `attend~`) ---
    btga_b_edges = []
    for e in all_edges:
        if str(e.get("side", "")) != "B":
            continue
        t_parts = str(e["target"]).split()
        if len(t_parts) == 3 and t_parts[0].startswith("L"):
            l_b = int(t_parts[0][1:])
            if 0 <= l_b < L and lst.layers[l_b].mixer == "btga":
                btga_b_edges.append(e)
    btga_b_edges.sort(key=lambda e: -float(e.get("score", 0.0)))
    seen_steer_pairs: set[tuple[int, int]] = set()
    for be in btga_b_edges[:16]:
        s_parts = str(be["source"]).split()
        t_parts = str(be["target"]).split()
        if len(s_parts) != 3 or len(t_parts) != 3:
            continue
        l_b = int(t_parts[0][1:])
        h_b, qi_b = (int(z) for z in t_parts[2].split("."))
        _, kj_b = (int(z) for z in s_parts[2].split("."))
        q_act_1 = base_run.layers[l_b]["q"][0, :, h_b, qi_b].detach().float().cpu().numpy()
        k_act_1 = base_run.layers[l_b]["k"][0, :, h_b, kj_b].detach().float().cpu().numpy()
        q_pk = min(t_pos, len(q_act_1) - 1)
        k_pk = int(np.argmax(np.abs(k_act_1[: t_pos + 1]))) if lst.causal else int(np.argmax(np.abs(k_act_1)))
        q_tok, k_tok = int(x_np[q_pk]), int(x_np[k_pk])
        if (q_tok, k_tok) in seen_steer_pairs:
            continue
        seen_steer_pairs.add((q_tok, k_tok))
        sc_w_p = 1.0 if float(be.get("weight", 1.0)) >= 0 else -1.0
        ex_st: Any = [
            "attend~", ["j"],
            ["if", ["and", ["=", "in", _tlit_p(q_tok)], ["at", "j", ["=", "in", _tlit_p(k_tok)]]], sc_w_p, 0.0],
            ["real", ["at", "j", "in"]],
        ]
        sname = _slug_name("steer", [q_tok, k_tok], decode_token, used_names)
        gl_st = f"Q({_tok_label(q_tok, decode_token)}) --B--> K({_tok_label(k_tok, decode_token)}@{k_pk})"
        body.append(["define", sname, ex_st])
        gloss_map[sname] = gl_st
        u_st = [str(be["target"]), str(be["source"])]
        routed_st = [str(e["target"]) for e in out_by_src.get(str(be["target"]), ()) if str(e.get("side", "")) == "route"]
        u_st.extend(routed_st[:4])
        circuits.append(_CircuitEntry(
            name=sname, kind="prompt-steer", expr=ex_st, units=u_st, layers=[l_b],
            relp_score=float(be.get("score", 0.0)),
            bank_dof=_qk_pair_dof(lst.layers[l_b], h_b, qi_b, kj_b),
            expr_dof=shrdlu.expr_dof(ex_st),
            metrics={"basis": "steer", "q_pos": q_pk, "k_pos": k_pk, "q_tok": q_tok, "k_tok": k_tok, "routed_ov": len(routed_st)},
            is_hole=False, gloss=gl_st, layer=l_b, sublayer="btga", head=h_b,
            notes=f"prompt split-Q/K steer ({gl_st})",
        ))
        if len(seen_steer_pairs) >= 4:
            break

    # --- Step 6: Prompt-Level Causal Ablation Verification ---
    rng = np.random.default_rng(cfg.seed)
    ab_circ: dict[str, torch.Tensor] = {}
    for unm in rep_unit_set:
        parts = unm.split()
        if len(parts) == 3 and parts[1] in ("OV", "MLP"):
            l_u = int(parts[0][1:])
            t_len = base_run.layers[l_u]["ov"].shape[1] if parts[1] == "OV" else base_run.layers[l_u]["mlp"].shape[1]
            ab_circ[unm] = torch.zeros((1, t_len), device=dev, dtype=dt)

    prompt_causal: dict[str, Any] = {
        "target_pos": t_pos,
        "ans_tok": ans_id,
        "ans_label": _tok_label(ans_id, decode_token),
        "dist_tok": dist_id,
        "dist_label": _tok_label(dist_id, decode_token),
        "base_margin": round(base_margin, 4),
        "n_circuit_units": len(ab_circ),
    }
    if ab_circ:
        lg_ab_c = interp.interpret(lst, x_dev, ablate=ab_circ, logits_only=True, prepared=prep).logits
        lg_c_t = lg_ab_c[0, t_pos].detach().float() if lg_ab_c.ndim == 3 else lg_ab_c[0].detach().float()
        c_margin = float((lg_c_t[ans_id] - lg_c_t[dist_id]).item()) if ans_id != dist_id else float(lg_c_t[ans_id].item())
        c_kl, _ = metrics_kl.kl_stats(lg_tgt.unsqueeze(0), lg_c_t.unsqueeze(0))
        prompt_causal["circuit_ablate_margin"] = round(c_margin, 4)
        prompt_causal["circuit_margin_drop"] = round(base_margin - c_margin, 4)
        prompt_causal["circuit_ablate_kl"] = round(c_kl, 5)

        all_ov_mlp = [u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP") and u not in ab_circ]
        if all_ov_mlp:
            k_r = min(len(ab_circ), len(all_ov_mlp))
            pick_r = rng.choice(len(all_ov_mlp), size=k_r, replace=False)
            ab_rand: dict[str, torch.Tensor] = {}
            for ri in pick_r.tolist():
                unm_r = all_ov_mlp[ri]
                parts_r = unm_r.split()
                l_r = int(parts_r[0][1:])
                t_len_r = base_run.layers[l_r]["ov"].shape[1] if parts_r[1] == "OV" else base_run.layers[l_r]["mlp"].shape[1]
                ab_rand[unm_r] = torch.zeros((1, t_len_r), device=dev, dtype=dt)
            lg_ab_r = interp.interpret(lst, x_dev, ablate=ab_rand, logits_only=True, prepared=prep).logits
            lg_r_t = lg_ab_r[0, t_pos].detach().float() if lg_ab_r.ndim == 3 else lg_ab_r[0].detach().float()
            r_margin = float((lg_r_t[ans_id] - lg_r_t[dist_id]).item()) if ans_id != dist_id else float(lg_r_t[ans_id].item())
            r_kl, _ = metrics_kl.kl_stats(lg_tgt.unsqueeze(0), lg_r_t.unsqueeze(0))
            prompt_causal["random_margin_drop"] = round(base_margin - r_margin, 4)
            prompt_causal["random_ablate_kl"] = round(r_kl, 5)

    # Assemble standalone v4 `.shrdlu` prompt circuit program
    hole_ins = [c.name for c in circuits[:8]] or ["in"]
    combine_rules.append(_hole_expr(hole_ins, ["vec", "out"]))
    body.append(_score_sum_expr(combine_rules))

    prog = _make_program(lst, T, body, tokenizer=tok_id_p)
    raw_text = shrdlu.format_program(prog)
    if gloss_map:
        out_lines = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog, vocab_size=V if tok_id_p else None)
    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, all_edges, bos_ratios=bos_ratios)
    rep_graph["zooids"] = zooids
    rep_graph["spine"] = spine_reads

    n_all_active = max(1, len([u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP")]))
    hole_frac = max(0.0, min(1.0, 1.0 - len(rep_unit_set) / n_all_active))

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=None,
        hole_fraction=round(hole_frac, 4),
        edges=all_edges,
        subcircuit_metrics=prompt_causal,
        rep_graph=rep_graph,
        stats={
            "pass": "prompt",
            "circuits_lifted": len(circuits),
            "zooids_traced": len(zooids),
            "edges_traced": len(all_edges),
            "rep_graph_summary": rep_graph["summary"],
            "prompt_causal": prompt_causal,
            "check_issues": issues,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        },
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
