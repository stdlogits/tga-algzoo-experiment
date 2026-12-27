"""Tier-1/Tier-2 cumulative fidelity verification, mean-ablation checks, batched commits, and peel cache."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from tga_algzoo import shrdlu
from tga_algzoo.analysis import lens
from tga_algzoo.decompile import ledger as ledger_mod
from tga_algzoo.etaoin import interp

from .bridges import (
    PeelConfig,
    PeeledCircuit,
    _PostDraftEntry,
    _compute_cand_lse_hidden,
    _effective_tail_cap,
    _eval_bridge_delta,
    _is_large_vec_ema_expr,
    _is_post_draft,
    _kl_tail,
    _kl_tail_hidden,
    _kl_vec,
    _kl_vec_hidden,
    _precompute_hidden_ref_from_hidden,
    _precompute_lse,
    _scalar_r2,
)
from .checkpoint import DecompileCheckpoint
from .prune import (
    _refresh_prep_rem_layers,
    _unit_site,
    _zero_ablate_map,
    _zero_units_inplace,
)


def _align_mask_to_kl_shape(
    mask: torch.Tensor | None,
    target_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor | None:
    """Align a boolean position mask to 1D (`[B]`) or 2D (`[B, 1]` / `[B, T]`) KL vector shape."""
    if mask is None:
        return None
    mc = mask.to(device=device, dtype=torch.bool)
    if tuple(mc.shape) == target_shape:
        return mc
    if len(target_shape) == 1 and mc.ndim == 2 and mc.shape[0] == target_shape[0]:
        if mc.shape[1] == 1:
            return mc[:, 0]
        if mc.shape[1] > 1:
            return mc[:, -1]
    if len(target_shape) == 2 and target_shape[1] == 1 and mc.shape[0] == target_shape[0]:
        if mc.ndim == 2 and mc.shape[1] > 1:
            return mc[:, -1:]
        if mc.ndim == 1:
            return mc.unsqueeze(1)
    return None


def _check_mean_ablate_beat(
    cand_out: torch.Tensor,
    mean_out: torch.Tensor,
    *,
    use_hidden_kl: bool,
    prepared_rem: interp.PreparedListing | None,
    pos_mask_val: torch.Tensor | None,
    active_mask_val: torch.Tensor | None,
    hyb_logits_val: torch.Tensor | None,
    hyb_lse_val: torch.Tensor | None,
    hyb_ent_val: torch.Tensor | None,
    hyb_expw_val: torch.Tensor | None,
    cand_lse: torch.Tensor | None = None,
    unit_active_mask_val: torch.Tensor | None = None,
    is_partial_branch: bool = False,
) -> tuple[bool, float, float]:
    """Check whether `cand_out` beats `mean_out` globally AND on `active_mask_val` (pure KL / scalar err).

    For verified partial-polysemantic branch commits (`is_partial_branch=True`), requires beating
    mean-ablation on symbolic active tokens (`active_mask_val`) and globally without rejecting due
    to unlifted sibling branches firing on `unit_active_mask_val`.

    Returns `(passed, kl_sym, kl_mean)`.
    """
    eps_kl = 1e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-7
    check_unit_m = (not is_partial_branch) and (unit_active_mask_val is not None)
    if not use_hidden_kl and hyb_logits_val is not None and hyb_logits_val.shape[-1] == 1:
        lead_sh_s = tuple(hyb_logits_val.shape[:-1])
        pm_s = _align_mask_to_kl_shape(pos_mask_val, lead_sh_s, hyb_logits_val.device)
        kl_sym, _ = _kl_tail(hyb_logits_val, cand_out, pm_s)
        kl_mean, _ = _kl_tail(hyb_logits_val, mean_out, pm_s)
        beats_active = True
        has_sym_active = False
        masks_s = [(True, active_mask_val)] + ([(False, unit_active_mask_val)] if check_unit_m else [])
        for is_sym_m, m_s in masks_s:
            mc_s = _align_mask_to_kl_shape(m_s, lead_sh_s, hyb_logits_val.device)
            if mc_s is not None and bool(mc_s.any()):
                eff_mask = mc_s if pm_s is None else (mc_s & pm_s)
                if bool(eff_mask.any()):
                    if is_sym_m:
                        has_sym_active = True
                    kl_sa, _ = _kl_tail(hyb_logits_val, cand_out, eff_mask)
                    kl_ma, _ = _kl_tail(hyb_logits_val, mean_out, eff_mask)
                    if not (kl_sa <= kl_ma * 0.90 + eps_kl):
                        beats_active = False
                        break
        global_mult = 0.98 if (has_sym_active and beats_active) else 0.95
        beats_global = kl_sym <= kl_mean * global_mult + eps_kl
        return (beats_global and beats_active), kl_sym, kl_mean

    if use_hidden_kl:
        assert hyb_ent_val is not None and hyb_expw_val is not None and prepared_rem is not None
        kl_sym_v = _kl_vec_hidden(
            hyb_ent_val, hyb_expw_val, cand_out, prepared_rem.reads, cand_lse=cand_lse,
        )
        kl_mean_v = _kl_vec_hidden(
            hyb_ent_val, hyb_expw_val, mean_out, prepared_rem.reads,
        )
    else:
        assert hyb_logits_val is not None
        kl_sym_v = _kl_vec(
            hyb_logits_val, cand_out, base_lse=hyb_lse_val,
        )
        kl_mean_v = _kl_vec(
            hyb_logits_val, mean_out, base_lse=hyb_lse_val,
        )
    kl_shape = tuple(kl_sym_v.shape)
    pm_d = None
    if pos_mask_val is not None and kl_sym_v.ndim in (1, 2):
        pm_c = _align_mask_to_kl_shape(pos_mask_val, kl_shape, kl_sym_v.device)
        if pm_c is not None and pm_c.any():
            pm_d = pm_c
    stat_tensors: list[torch.Tensor] = [
        kl_sym_v[pm_d].mean() if pm_d is not None else kl_sym_v.mean(),
        kl_mean_v[pm_d].mean() if pm_d is not None else kl_mean_v.mean(),
    ]
    sub_masks: list[torch.Tensor] = []
    has_sym_active = False
    if kl_sym_v.ndim in (1, 2):
        raw_ms = [(True, active_mask_val)] + ([(False, unit_active_mask_val)] if check_unit_m else [])
        for is_sym_m, m_raw in raw_ms:
            mc = _align_mask_to_kl_shape(m_raw, kl_shape, kl_sym_v.device)
            if mc is None:
                continue
            eff_c = mc if pm_d is None else (mc & pm_d)
            if eff_c.any():
                sub_masks.append(eff_c)
                if is_sym_m:
                    has_sym_active = True
    for eff_m in sub_masks:
        stat_tensors.extend([kl_sym_v[eff_m].mean(), kl_mean_v[eff_m].mean()])
    vals = torch.stack(stat_tensors).cpu().tolist()
    kl_sym, kl_mean = float(vals[0]), float(vals[1])
    beats_active = True
    for mi_idx in range(len(sub_masks)):
        bi = 2 + 2 * mi_idx
        if not (float(vals[bi]) <= float(vals[bi + 1]) * 0.90 + eps_kl):
            beats_active = False
            break
    global_mult = 0.98 if (has_sym_active and beats_active) else 0.95
    beats_global = kl_sym <= kl_mean * global_mult + eps_kl
    return (beats_global and beats_active), kl_sym, kl_mean


@dataclass
class _Tier1Candidate:
    """One pure-linear-algebra Tier-1 candidate queued for unit-disjoint batched causal commit."""

    cand: PeeledCircuit
    nm_orig: str
    feats_all: np.ndarray | None
    feats_val: np.ndarray | None
    mean_inj: dict[tuple[int, str], torch.Tensor] | None
    active_mask_val: torch.Tensor | None
    r2_va: float
    deps: set[str]
    mean_post_draft: list[Any] | None = None
    unit_active_mask_val: torch.Tensor | None = None
    is_partial_branch: bool = False
    site_deltas_tr: dict[tuple[int, str], np.ndarray] = field(default_factory=dict)
    sv_val: shrdlu.StreamVal | None = None
    sv_all: shrdlu.StreamVal | None = None
    pred_mask_val: torch.Tensor | None = None
    site_weighted_var_va: float = 1.0
    seed_fallback: _Tier1Candidate | None = None


@dataclass
class _CommitBatchState:
    """Mutable commit loop state shared across diagnostic filtering & bisection inside `_commit_circuits_batched`."""

    cur_kl: float
    last_commit_fid: tuple[float, float, float | None] | None
    hyb_logits_val_cur: torch.Tensor | None
    hyb_hidden_val_cur: torch.Tensor | None
    hyb_lse_val_cur: torch.Tensor | None
    hyb_ent_val_cur: torch.Tensor | None
    hyb_expw_val_cur: torch.Tensor | None
    hyb_ref_stale: bool
    band_dirty_layer: int | None
    used_nms: set[str]
    committed: list[str]
    cur_tail_kl: float = 0.0
    last_hyb_ref_kl: float = 0.0
    commits_since_hyb_ref: int = 0
    ema_accept: float = 0.75
    name_redirects: dict[str, str] = field(default_factory=dict)
    site_commit_records: dict[tuple[int, str], list[tuple[PeeledCircuit, np.ndarray, np.ndarray]]] = field(default_factory=dict)
    pre_step_site_bridges: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    t1_committed: int = 0
    rejected_mean_ablate: int = 0
    rejected_budget: int = 0


def _record_site_commit(
    state: _CommitBatchState,
    target_c: PeeledCircuit,
    item: _Tier1Candidate,
    vs: int,
) -> None:
    """Record pre-zeroed train-split `(circuit, feats_tr, delta_tr)` per site for end-of-band joint recalibration."""
    if _is_post_draft(target_c) or not item.site_deltas_tr or item.feats_all is None:
        return
    if any(br.feat_kind == "tok_scalar" for br in target_c.bridges):
        return
    for site_k, delta_tr_s in item.site_deltas_tr.items():
        Tq_s = int(delta_tr_s.shape[1])
        f_tr = item.feats_all[:vs]
        if Tq_s == 1 and f_tr.shape[1] > 1:
            f_tr = f_tr[:, -1:]
        state.site_commit_records.setdefault(site_k, []).append((target_c, f_tr, delta_tr_s))


def _build_cand_extra_inject_and_post(
    ckpt: DecompileCheckpoint,
    cand: PeeledCircuit,
    x_val_cpu: torch.Tensor,
    pcfg: PeelConfig,
    *,
    cand_feats_val: np.ndarray | None = None,
    sv_val_in: shrdlu.StreamVal | None = None,
    pred_mask_val: torch.Tensor | None = None,
    ev_val_env: dict[str, Any] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[tuple[int, str], torch.Tensor], list[Any], shrdlu.StreamVal | None]:
    """Build `(extra_inj, extra_post, sv_val)` for one candidate across all bridge kinds."""
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_post: list[Any] = []
    sv_v: shrdlu.StreamVal | None = sv_val_in
    if _is_post_draft(cand):
        if cand.kind == "copy-suppress":
            for br in cand.bridges:
                extra_post.append(_PostDraftEntry(draft_trig=[], bridge=br, is_copy_suppress=True))
        elif cand.draft_trig:
            pm_eff = pred_mask_val
            if pm_eff is None and cand.pred_in_expr is not None:
                extra_b = [] if ev_val_env is not None else [(c.name, c.expr) for c in ckpt.circuits if not _is_post_draft(c)]
                sv_pm = ledger_mod._eval_expr_on_env(
                    ckpt.orig, cand.pred_in_expr, x_val_cpu, extra_b,
                    tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=ev_val_env,
                )
                if sv_pm is not None:
                    pm_eff = sv_pm.data.bool()
                else:
                    pm_eff = torch.zeros((int(x_val_cpu.shape[0]), int(x_val_cpu.shape[1])), dtype=torch.bool)
            for br in cand.bridges:
                extra_post.append(_PostDraftEntry(draft_trig=cand.draft_trig, bridge=br, pred_mask=pm_eff))
        return extra_inj, extra_post, None

    if not cand.bridges:
        return extra_inj, extra_post, None

    need_sv = any(br.feat_kind in ("tok_scalar", "tok_proj") for br in cand.bridges) or cand_feats_val is None
    is_large_ema = _is_large_vec_ema_expr(cand.expr, ckpt.orig.out)
    if need_sv and sv_v is None and not is_large_ema:
        extra_b = [] if ev_val_env is not None else [(c.name, c.expr) for c in ckpt.circuits if not _is_post_draft(c)]
        sv_v = ledger_mod._eval_expr_on_env(
            ckpt.orig, cand.expr, x_val_cpu, extra_b,
            tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=ev_val_env,
        )

    for br in cand.bridges:
        cf_arg = cand_feats_val if br.feat_kind not in ("tok_scalar", "tok_proj") else None
        delta_np = _eval_bridge_delta(
            br, sv_v, ckpt.orig, x_val_cpu, env=ev_val_env,
            max_one_hot=pcfg.max_discrete_table, expr=cand.expr,
            cached_feats=cf_arg, encode_token=encode_token, tokenizer=ckpt.tokenizer,
        )
        if delta_np is None:
            continue
        dt_b = torch.as_tensor(delta_np, device=device, dtype=dtype)
        kb = (br.layer, br.sublayer)
        extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
    return extra_inj, extra_post, sv_v


def _commit_circuits_batched(
    ckpt: DecompileCheckpoint,
    batch: list[_Tier1Candidate],
    state: _CommitBatchState,
    x_val: torch.Tensor,
    orig_logits_val: torch.Tensor | None,
    pcfg: PeelConfig,
    *,
    use_guard: bool,
    use_hidden_kl: bool,
    pos_mask_val: torch.Tensor | None,
    prepared_rem: interp.PreparedListing | None,
    orig_lse_val: torch.Tensor | None,
    orig_ent_val: torch.Tensor | None,
    orig_expw_val: torch.Tensor | None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None,
    ensure_ev_val_env: Callable[[], dict[str, Any]],
    cache: _PeelCache,
    encode_token: Callable[[str], list[int]] | None,
    device: torch.device,
    dtype: torch.dtype,
    vs_tr: int = 0,
) -> None:
    """Verify & commit a batch of unit-disjoint, dependency-free Tier-1 candidates in ONE forward pass,
    using diagnostic per-item filtering on mean-ablation failure and bisecting only on budget/interaction failure!
    """
    if not batch or len(state.committed) >= pcfg.max_commits_per_step:
        return
    rem_slots = pcfg.max_commits_per_step - len(state.committed)
    if len(batch) > rem_slots:
        batch = batch[:rem_slots]

    def _refresh_hyb_ref_if_stale() -> None:
        if not pcfg.tier1_beat_mean_ablate:
            return
        missing_ref = (
            (
                use_hidden_kl
                and state.hyb_hidden_val_cur is not None
                and (state.hyb_ent_val_cur is None or state.hyb_expw_val_cur is None)
            )
            or (
                not use_hidden_kl
                and ckpt.orig.out > 1
                and state.hyb_logits_val_cur is not None
                and state.hyb_lse_val_cur is None
            )
        )
        if missing_ref or state.hyb_ref_stale:
            if use_hidden_kl:
                if state.hyb_hidden_val_cur is not None and orig_ent_val is not None and prepared_rem is not None:
                    state.hyb_ent_val_cur, state.hyb_expw_val_cur = _precompute_hidden_ref_from_hidden(
                        state.hyb_hidden_val_cur, prepared_rem.reads, lead_shape=orig_ent_val.shape,
                    )
            elif ckpt.orig.out > 1 and state.hyb_logits_val_cur is not None:
                state.hyb_lse_val_cur = _precompute_lse(state.hyb_logits_val_cur)
            state.hyb_ref_stale = False
            state.last_hyb_ref_kl = state.cur_kl
            state.commits_since_hyb_ref = 0

    def _commit_single(item: _Tier1Candidate) -> bool:
        if len(state.committed) >= pcfg.max_commits_per_step:
            return False
        peeled_now = ckpt.peeled_units
        if any(u in peeled_now for u in item.cand.units):
            return False
        _refresh_hyb_ref_if_stale()
        ev_v_env = ensure_ev_val_env() if use_guard else None
        skip_unit_m = item.is_partial_branch or float(item.cand.subspace_r2) < 0.65
        c_met: dict[str, Any] = {}
        ok, new_kl, new_tail, reason = _commit_circuit_if_cum_ok(
            ckpt, item.cand, x_val, orig_logits_val, pcfg,
            pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
            cand_feats_val=(item.feats_val if not use_guard else None),
            cand_sv_val=(item.sv_val if not use_guard else None),
            pred_mask_val=(item.pred_mask_val if not use_guard else None),
            ev_val_env=ev_v_env,
            orig_lse_val=orig_lse_val,
            orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
            hyb_logits_val=(state.hyb_logits_val_cur if (pcfg.tier1_beat_mean_ablate and not use_hidden_kl) else None),
            hyb_lse_val=(state.hyb_lse_val_cur if (pcfg.tier1_beat_mean_ablate and not use_hidden_kl) else None),
            hyb_ent_val=(state.hyb_ent_val_cur if (pcfg.tier1_beat_mean_ablate and use_hidden_kl) else None),
            hyb_expw_val=(state.hyb_expw_val_cur if (pcfg.tier1_beat_mean_ablate and use_hidden_kl) else None),
            base_val_segments=base_val_segments,
            max_resume_layer=state.band_dirty_layer,
            mean_inject=(item.mean_inj if pcfg.tier1_beat_mean_ablate else None),
            mean_post_draft=(item.mean_post_draft if pcfg.tier1_beat_mean_ablate else None),
            active_mask_val=item.active_mask_val,
            unit_active_mask_val=(None if skip_unit_m else item.unit_active_mask_val),
            is_partial_branch=skip_unit_m,
            encode_token=encode_token, device=device, dtype=dtype,
            cur_cum_kl=state.cur_kl, cur_cum_tail_kl=state.cur_tail_kl,
            _out_metrics=c_met,
        )
        if ok:
            eff_nm = str(c_met.get("committed_name", item.cand.name))
            target_c_obj = c_met.get("committed_circuit")
            if eff_nm != item.cand.name:
                state.name_redirects[item.cand.name] = eff_nm
            if isinstance(target_c_obj, PeeledCircuit) and vs_tr > 0:
                _record_site_commit(state, target_c_obj, item, vs_tr)
            state.cur_kl = new_kl
            state.cur_tail_kl = new_tail
            state.commits_since_hyb_ref += 1
            state.ema_accept = 0.85 * state.ema_accept + 0.15 * 1.0
            state.used_nms.add(eff_nm)
            state.committed.append(eff_nm)
            state.t1_committed += 1
            state.last_commit_fid = (
                float(c_met["cum_kl"]),
                float(c_met["cum_tail_kl"]),
                (float(c_met["cum_r2"]) if "cum_r2" in c_met else None),
            )
            if ev_v_env is not None:
                cache.ev_val_n_circuits = len(ckpt.circuits)
            cand_ls = [st[0] for u in item.cand.units if (st := _unit_site(u)) is not None] + [br.layer for br in item.cand.bridges]
            if cand_ls:
                min_cl = min(cand_ls)
                state.band_dirty_layer = min_cl if state.band_dirty_layer is None else min(state.band_dirty_layer, min_cl)
            if "cand_out" in c_met:
                if use_hidden_kl:
                    state.hyb_hidden_val_cur = c_met["cand_out"]
                else:
                    state.hyb_logits_val_cur = c_met["cand_out"]
                state.hyb_ref_stale = True
            cache.failed_unit_sets.clear()
            return True
        if item.seed_fallback is not None:
            return _commit_single(item.seed_fallback)
        state.ema_accept = 0.85 * state.ema_accept
        if reason == "mean_ablate":
            state.rejected_mean_ablate += 1
        else:
            state.rejected_budget += 1
        return False

    if len(batch) == 1:
        _commit_single(batch[0])
        return

    _refresh_hyb_ref_if_stale()
    T_v = int(x_val.shape[1])
    x_val_cpu = x_val.detach().cpu()
    k_b = len(batch)
    all_units: list[str] = []
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_post_b: list[Any] = []
    mean_inj_b: dict[tuple[int, str], torch.Tensor] = {}
    mean_post_b: list[Any] = []
    active_mask_b: torch.Tensor | None = None
    ev_v_env = ensure_ev_val_env() if use_guard else None
    batch_svs: list[tuple[str, shrdlu.StreamVal | None]] = []

    for item in batch:
        all_units.extend(item.cand.units)
        ei_it, ep_it, sv_v = _build_cand_extra_inject_and_post(
            ckpt, item.cand, x_val_cpu, pcfg,
            cand_feats_val=(item.feats_val if not use_guard else None),
            sv_val_in=(item.sv_val if not use_guard else None),
            pred_mask_val=(item.pred_mask_val if not use_guard else None),
            ev_val_env=ev_v_env, encode_token=encode_token, device=device, dtype=dtype,
        )
        if sv_v is not None and not use_guard:
            item.sv_val = sv_v
        batch_svs.append((item.cand.name, sv_v))
        for kb, dt_b in ei_it.items():
            extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
        if ep_it:
            extra_post_b.extend(ep_it)
        if pcfg.tier1_beat_mean_ablate:
            if item.mean_inj:
                for km, vm in item.mean_inj.items():
                    mean_inj_b[km] = vm if km not in mean_inj_b else (mean_inj_b[km] + vm)
            if item.mean_post_draft:
                mean_post_b.extend(item.mean_post_draft)
            if item.active_mask_val is not None:
                active_mask_b = item.active_mask_val if active_mask_b is None else (active_mask_b | item.active_mask_val)

    ab_zero = _zero_ablate_map(ckpt.remainder, all_units, T_v, device, dtype)
    cand_out = ckpt.run_hybrid(
        x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
        prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=extra_inj or None,
        extra_post_draft=extra_post_b or None,
        max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
        max_resume_layer=state.band_dirty_layer,
    ).logits

    lse_cand_b: torch.Tensor | None = None
    cum_r2: float | None = None
    if use_hidden_kl:
        assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
        lse_cand_b = _compute_cand_lse_hidden(cand_out, prepared_rem.reads)
        cum_kl, cum_tail_kl = _kl_tail_hidden(
            orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
            cand_lse=lse_cand_b,
        )
    elif ckpt.orig.out == 1:
        assert orig_logits_val is not None
        cum_r2 = _scalar_r2(orig_logits_val, cand_out, pos_mask_val)
        cum_kl = max(0.0, 1.0 - cum_r2)
        cum_tail_kl = cum_kl
    else:
        assert orig_logits_val is not None
        cum_kl, cum_tail_kl = _kl_tail(
            orig_logits_val, cand_out, pos_mask_val, base_lse=orig_lse_val,
        )

    if ckpt.orig.out == 1:
        assert cum_r2 is not None
        cum_ok = cum_r2 >= pcfg.min_cum_r2
    else:
        step_inc = cum_kl - state.cur_kl
        batch_kl_cap = min(pcfg.max_step_kl_inc * k_b, pcfg.max_cum_kl - state.cur_kl)
        eff_tail_cap = _effective_tail_cap(pcfg.max_cum_tail_kl, state.cur_tail_kl)
        cum_ok = (
            cum_kl <= pcfg.max_cum_kl
            and cum_tail_kl <= eff_tail_cap
            and step_inc <= batch_kl_cap + 1e-12
            and (step_inc / float(k_b)) <= pcfg.max_step_kl_inc
        )

    batch_ok = cum_ok
    kl_sym_b: float | None = None
    kl_mean_b: float | None = None
    item_passed: list[bool] | None = None
    eps_kl = 1e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-7
    has_hyb_ref = (
        (use_hidden_kl and state.hyb_ent_val_cur is not None and state.hyb_expw_val_cur is not None)
        or (not use_hidden_kl and state.hyb_logits_val_cur is not None)
    )
    if batch_ok and pcfg.tier1_beat_mean_ablate and (mean_inj_b or mean_post_b) and has_hyb_ref:
        mean_out = ckpt.run_hybrid(
            x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=mean_inj_b or None,
            extra_post_draft=mean_post_b or None,
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
            max_resume_layer=state.band_dirty_layer,
        ).logits
        item_passed = [True] * k_b
        if not use_hidden_kl and state.hyb_logits_val_cur is not None and state.hyb_logits_val_cur.shape[-1] == 1:
            batch_ok, kl_sym_b, kl_mean_b = _check_mean_ablate_beat(
                cand_out, mean_out,
                use_hidden_kl=False,
                prepared_rem=prepared_rem,
                pos_mask_val=pos_mask_val,
                active_mask_val=active_mask_b,
                hyb_logits_val=state.hyb_logits_val_cur,
                hyb_lse_val=state.hyb_lse_val_cur,
                hyb_ent_val=state.hyb_ent_val_cur,
                hyb_expw_val=state.hyb_expw_val_cur,
            )
            lead_sh_b = tuple(state.hyb_logits_val_cur.shape[:-1])
            pm_b_s = _align_mask_to_kl_shape(pos_mask_val, lead_sh_b, state.hyb_logits_val_cur.device)
            for it_idx, item in enumerate(batch):
                skip_unit_m = item.is_partial_branch or float(item.cand.subspace_r2) < 0.65
                item_masks = [item.active_mask_val] + ([] if skip_unit_m else [item.unit_active_mask_val])
                for m_it in item_masks:
                    mc_it = _align_mask_to_kl_shape(m_it, lead_sh_b, state.hyb_logits_val_cur.device)
                    if mc_it is not None and bool(mc_it.any()):
                        eff_m = mc_it if pm_b_s is None else (mc_it & pm_b_s)
                        if bool(eff_m.any()):
                            ks_i, _ = _kl_tail(state.hyb_logits_val_cur, cand_out, eff_m)
                            km_i, _ = _kl_tail(state.hyb_logits_val_cur, mean_out, eff_m)
                            if not (ks_i <= km_i * 0.90 + eps_kl):
                                item_passed[it_idx] = False
                                batch_ok = False
                                break
        else:
            if use_hidden_kl:
                assert state.hyb_ent_val_cur is not None and state.hyb_expw_val_cur is not None and prepared_rem is not None
                kl_sym_v = _kl_vec_hidden(
                    state.hyb_ent_val_cur, state.hyb_expw_val_cur, cand_out, prepared_rem.reads,
                    cand_lse=lse_cand_b,
                )
                kl_mean_v = _kl_vec_hidden(
                    state.hyb_ent_val_cur, state.hyb_expw_val_cur, mean_out, prepared_rem.reads,
                )
            else:
                assert state.hyb_logits_val_cur is not None
                kl_sym_v = _kl_vec(
                    state.hyb_logits_val_cur, cand_out, base_lse=state.hyb_lse_val_cur,
                )
                kl_mean_v = _kl_vec(
                    state.hyb_logits_val_cur, mean_out, base_lse=state.hyb_lse_val_cur,
                )
            kl_shape_b = tuple(kl_sym_v.shape)
            pm_d = None
            if pos_mask_val is not None and kl_sym_v.ndim in (1, 2):
                pm_c = _align_mask_to_kl_shape(pos_mask_val, kl_shape_b, kl_sym_v.device)
                if pm_c is not None and pm_c.any():
                    pm_d = pm_c
            # Collect global + union-active + every individual circuit's symbolic & (for non-partial) unit active masks
            # in ONE batched `.cpu().tolist()` sync (enabling diagnostic drop of failing items without bisection!).
            stat_tensors: list[torch.Tensor] = [
                kl_sym_v[pm_d].mean() if pm_d is not None else kl_sym_v.mean(),
                kl_mean_v[pm_d].mean() if pm_d is not None else kl_mean_v.mean(),
            ]
            sub_masks: list[torch.Tensor] = []
            mask_owner: list[int | None] = []
            if kl_sym_v.ndim in (1, 2):
                raw_tagged: list[tuple[int | None, torch.Tensor | None]] = [(None, active_mask_b)]
                for it_idx, item in enumerate(batch):
                    skip_unit_m = item.is_partial_branch or float(item.cand.subspace_r2) < 0.65
                    raw_tagged.append((it_idx, item.active_mask_val))
                    if not skip_unit_m:
                        raw_tagged.append((it_idx, item.unit_active_mask_val))
                for owner_i, m_raw in raw_tagged:
                    mc = _align_mask_to_kl_shape(m_raw, kl_shape_b, kl_sym_v.device)
                    if mc is None:
                        continue
                    eff_c = mc if pm_d is None else (mc & pm_d)
                    if eff_c.any():
                        sub_masks.append(eff_c)
                        mask_owner.append(owner_i)
            for eff_m in sub_masks:
                stat_tensors.extend([
                    kl_sym_v[eff_m].mean(),
                    kl_mean_v[eff_m].mean(),
                ])
            vals = torch.stack(stat_tensors).cpu().tolist()
            kl_sym_b, kl_mean_b = float(vals[0]), float(vals[1])
            has_active_b = any(owner_i is None for owner_i in mask_owner)
            beats_all_m = True
            for mi_idx, owner_i in enumerate(mask_owner):
                base_i = 2 + 2 * mi_idx
                ks_i, km_i = float(vals[base_i]), float(vals[base_i + 1])
                if not (ks_i <= km_i * 0.90 + eps_kl):
                    beats_all_m = False
                    if owner_i is not None:
                        item_passed[owner_i] = False
            global_mult_b = 0.98 if (has_active_b and beats_all_m) else 0.95
            beats_g = kl_sym_b <= kl_mean_b * global_mult_b + eps_kl
            batch_ok = beats_g and beats_all_m

    if batch_ok:
        pre_cver = ckpt._circuits_version
        pre_n = len(ckpt.circuits)
        pre_last_cid = id(ckpt.circuits[-1]) if ckpt.circuits else 0
        touched = _zero_units_inplace(ckpt.remainder, all_units)
        ckpt.invalidate_remainder_units()
        _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, all_units, touched)
        committed_svs: dict[str, shrdlu.StreamVal] = {}
        for item, (nm_sv, sv_v) in zip(batch, batch_svs):
            if kl_sym_b is not None and kl_mean_b is not None:
                item.cand.local_kl = round(kl_sym_b / float(k_b), 6)
                item.cand.ctrl_kl = round(kl_mean_b / float(k_b), 6)
            target_c, was_merged = ckpt.commit_circuit(item.cand, _update_inject_cache=False)
            if target_c.name != item.cand.name:
                state.name_redirects[item.cand.name] = target_c.name
            if vs_tr > 0:
                _record_site_commit(state, target_c, item, vs_tr)
            if sv_v is not None and not was_merged:
                committed_svs[target_c.name] = sv_v
                if ev_v_env is not None:
                    ev_v_env[target_c.name] = sv_v
            state.used_nms.add(target_c.name)
            state.committed.append(target_c.name)
            state.t1_committed += 1
        ckpt._advance_inject_cache_with_delta(
            x_val, extra_inj,
            pre_cver=pre_cver, pre_n=pre_n, pre_last_cid=pre_last_cid,
            new_svs=committed_svs or None,
        )
        if ev_v_env is not None:
            cache.ev_val_n_circuits = len(ckpt.circuits)
        state.cur_kl = cum_kl
        state.cur_tail_kl = cum_tail_kl
        state.commits_since_hyb_ref += k_b
        state.ema_accept = 0.7 * state.ema_accept + 0.3 * 1.0
        state.last_commit_fid = (cum_kl, cum_tail_kl, cum_r2)
        cand_ls = [st[0] for u in all_units if (st := _unit_site(u)) is not None] + [
            br.layer for item in batch for br in item.cand.bridges
        ]
        if cand_ls:
            min_cl = min(cand_ls)
            state.band_dirty_layer = min_cl if state.band_dirty_layer is None else min(state.band_dirty_layer, min_cl)
        if use_hidden_kl:
            state.hyb_hidden_val_cur = cand_out
        else:
            state.hyb_logits_val_cur = cand_out
        state.hyb_ref_stale = True
        cache.failed_unit_sets.clear()
        return

    # Diagnostic per-item filtering: when individual masks already identified failing items,
    # drop them immediately and retry ONLY the passing subset `S_pass` (plus any seed fallbacks)!
    if item_passed is not None:
        s_pass = [batch[i] for i in range(k_b) if item_passed[i]]
        s_fail = [batch[i] for i in range(k_b) if not item_passed[i]]
        if s_fail:
            state.ema_accept = 0.7 * state.ema_accept + 0.3 * (len(s_pass) / float(k_b))
            fallbacks: list[_Tier1Candidate] = []
            for it_f in s_fail:
                if it_f.seed_fallback is not None:
                    fallbacks.append(it_f.seed_fallback)
                else:
                    state.rejected_mean_ablate += 1
            retry_list = s_pass + fallbacks
            if retry_list:
                _commit_circuits_batched(
                    ckpt, retry_list, state, x_val, orig_logits_val, pcfg,
                    use_guard=use_guard, use_hidden_kl=use_hidden_kl,
                    pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
                    orig_lse_val=orig_lse_val,
                    orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                    base_val_segments=base_val_segments, ensure_ev_val_env=ensure_ev_val_env,
                    cache=cache, encode_token=encode_token, device=device, dtype=dtype,
                    vs_tr=vs_tr,
                )
            return

    # Budget or cross-item interaction failure -> bisect!
    mid = k_b // 2
    _commit_circuits_batched(
        ckpt, batch[:mid], state, x_val, orig_logits_val, pcfg,
        use_guard=use_guard, use_hidden_kl=use_hidden_kl,
        pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
        orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        base_val_segments=base_val_segments, ensure_ev_val_env=ensure_ev_val_env,
        cache=cache, encode_token=encode_token, device=device, dtype=dtype,
        vs_tr=vs_tr,
    )
    _commit_circuits_batched(
        ckpt, batch[mid:], state, x_val, orig_logits_val, pcfg,
        use_guard=use_guard, use_hidden_kl=use_hidden_kl,
        pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
        orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        base_val_segments=base_val_segments, ensure_ev_val_env=ensure_ev_val_env,
        cache=cache, encode_token=encode_token, device=device, dtype=dtype,
        vs_tr=vs_tr,
    )


def _commit_circuit_if_cum_ok(
    ckpt: DecompileCheckpoint,
    cand: PeeledCircuit,
    x_val: torch.Tensor,
    orig_logits_val: torch.Tensor | None,
    pcfg: PeelConfig,
    *,
    pos_mask_val: torch.Tensor | None = None,
    prepared_rem: interp.PreparedListing | None = None,
    cand_feats_val: np.ndarray | None = None,
    cand_sv_val: shrdlu.StreamVal | None = None,
    pred_mask_val: torch.Tensor | None = None,
    ev_val_env: dict[str, Any] | None = None,
    orig_lse_val: torch.Tensor | None = None,
    orig_ent_val: torch.Tensor | None = None,
    orig_expw_val: torch.Tensor | None = None,
    hyb_logits_val: torch.Tensor | None = None,
    hyb_lse_val: torch.Tensor | None = None,
    hyb_ent_val: torch.Tensor | None = None,
    hyb_expw_val: torch.Tensor | None = None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
    max_resume_layer: int | None = None,
    mean_inject: dict[tuple[int, str], torch.Tensor] | None = None,
    mean_post_draft: list[Any] | None = None,
    active_mask_val: torch.Tensor | None = None,
    unit_active_mask_val: torch.Tensor | None = None,
    is_partial_branch: bool = False,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
    cur_cum_kl: float,
    cur_cum_tail_kl: float | None = None,
    _out_metrics: dict[str, Any] | None = None,
) -> tuple[bool, float, float, str]:
    """Commit `cand` into `ckpt` iff held-out per-unit mean-ablation (when provided) AND
    cumulative fidelity against `orig` stay within budget (0 deepcopy!).

    Returns `(committed, new_cum_kl, new_cum_tail_kl, reject_reason)`.
    """
    T_v = int(x_val.shape[1])
    ab_zero = _zero_ablate_map(ckpt.remainder, cand.units, T_v, device, dtype)
    extra_inj, extra_post, sv_v = _build_cand_extra_inject_and_post(
        ckpt, cand, x_val.detach().cpu(), pcfg,
        cand_feats_val=cand_feats_val, sv_val_in=cand_sv_val,
        pred_mask_val=pred_mask_val, ev_val_env=ev_val_env,
        encode_token=encode_token, device=device, dtype=dtype,
    )

    use_hidden_kl = (
        ckpt.orig.out >= 4096
        and orig_ent_val is not None
        and orig_expw_val is not None
        and prepared_rem is not None
    )

    cand_out = ckpt.run_hybrid(
        x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
        prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=extra_inj or None,
        extra_post_draft=extra_post or None,
        max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
        max_resume_layer=max_resume_layer,
    ).logits

    # Check cumulative budget FIRST so rejected candidates skip the second `lg_mean` forward pass!
    lse_cand_s: torch.Tensor | None = None
    cum_r2: float | None = None
    if use_hidden_kl:
        assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
        lse_cand_s = _compute_cand_lse_hidden(cand_out, prepared_rem.reads)
        cum_kl, cum_tail_kl = _kl_tail_hidden(
            orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
            cand_lse=lse_cand_s,
        )
    elif ckpt.orig.out == 1:
        assert orig_logits_val is not None
        cum_r2 = _scalar_r2(orig_logits_val, cand_out, pos_mask_val)
        cum_kl = max(0.0, 1.0 - cum_r2)
        cum_tail_kl = cum_kl
    else:
        assert orig_logits_val is not None
        cum_kl, cum_tail_kl = _kl_tail(
            orig_logits_val, cand_out, pos_mask_val, base_lse=orig_lse_val,
        )
    if ckpt.orig.out == 1:
        assert cum_r2 is not None
        cum_ok = cum_r2 >= pcfg.min_cum_r2
    else:
        eff_tail_cap = _effective_tail_cap(pcfg.max_cum_tail_kl, cur_cum_tail_kl)
        cum_ok = (
            cum_kl <= pcfg.max_cum_kl
            and cum_tail_kl <= eff_tail_cap
            and (cum_kl - cur_cum_kl) <= pcfg.max_step_kl_inc
        )
    if not cum_ok:
        return False, cur_cum_kl, cum_tail_kl, "cum_budget"

    # Per-unit held-out mean-ablation gate: symbolic bridge must strictly beat replacing
    # `cand.units` by their constant train mean on held-out inputs (globally AND on active tokens)!
    has_hyb_ref = (
        (use_hidden_kl and hyb_ent_val is not None and hyb_expw_val is not None)
        or (not use_hidden_kl and hyb_logits_val is not None)
    )
    if (mean_inject is not None or mean_post_draft is not None) and has_hyb_ref:
        mean_out = ckpt.run_hybrid(
            x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=mean_inject,
            extra_post_draft=mean_post_draft,
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
            max_resume_layer=max_resume_layer,
        ).logits
        eff_partial = is_partial_branch or float(cand.subspace_r2) < 0.65
        beats_ma, kl_sym, kl_mean = _check_mean_ablate_beat(
            cand_out, mean_out,
            use_hidden_kl=use_hidden_kl,
            prepared_rem=prepared_rem,
            pos_mask_val=pos_mask_val,
            active_mask_val=active_mask_val,
            hyb_logits_val=hyb_logits_val,
            hyb_lse_val=hyb_lse_val,
            hyb_ent_val=hyb_ent_val,
            hyb_expw_val=hyb_expw_val,
            cand_lse=lse_cand_s,
            unit_active_mask_val=(None if eff_partial else unit_active_mask_val),
            is_partial_branch=eff_partial,
        )
        cand.local_kl = round(kl_sym, 6)
        cand.ctrl_kl = round(kl_mean, 6)
        if not beats_ma:
            return False, cur_cum_kl, cum_tail_kl, "mean_ablate"

    pre_cver_s = ckpt._circuits_version
    pre_n_s = len(ckpt.circuits)
    pre_last_cid_s = id(ckpt.circuits[-1]) if ckpt.circuits else 0
    touched = _zero_units_inplace(ckpt.remainder, cand.units)
    ckpt.invalidate_remainder_units()
    _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, cand.units, touched)
    target_c, was_merged = ckpt.commit_circuit(cand, _update_inject_cache=False)
    sv_map_s = {target_c.name: sv_v} if (sv_v is not None and not was_merged) else None
    ckpt._advance_inject_cache_with_delta(
        x_val, extra_inj,
        pre_cver=pre_cver_s, pre_n=pre_n_s, pre_last_cid=pre_last_cid_s,
        new_svs=sv_map_s,
    )
    if ev_val_env is not None and sv_v is not None and not was_merged:
        ev_val_env[target_c.name] = sv_v
    if _out_metrics is not None:
        _out_metrics["cum_kl"] = cum_kl
        _out_metrics["cum_tail_kl"] = cum_tail_kl
        if cum_r2 is not None:
            _out_metrics["cum_r2"] = cum_r2
        _out_metrics["cand_out"] = cand_out
        _out_metrics["committed_name"] = target_c.name
        _out_metrics["committed_circuit"] = target_c
        _out_metrics["was_merged"] = was_merged
    return True, cum_kl, cum_tail_kl, "ok"


@dataclass
class _PeelCache:
    """Cross-band reusable state threaded through `peel_step` by `peel_loop` & `peel_with_probes`."""

    orig_logits_val: torch.Tensor | None = None
    orig_lse_val: torch.Tensor | None = None
    orig_ent_val: torch.Tensor | None = None
    orig_expw_val: torch.Tensor | None = None
    prep_rem: interp.PreparedListing | None = None
    prep_orig: interp.PreparedListing | None = None
    cached_rs_lenses: lens.RSLenses | None = None
    rs_peeled_at_fit: int = -1
    site_metric_cache: dict[Any, Any] = field(default_factory=dict)
    cached_relp: tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any] | None] | None = None
    cached_hyb_run: interp.Run | None = None
    hyb_guard_run: interp.Run | None = None
    hyb_guard_logits: torch.Tensor | None = None
    cur_fid: dict[str, Any] | None = None
    shared_io: dict[str, Any] = field(default_factory=dict)
    ev_val_env: dict[str, Any] | None = None
    ev_val_n_circuits: int = -1
    cached_x_val: torch.Tensor | None = None
    cached_x_val_key: tuple[int, int] | None = None
    failed_unit_sets: set[frozenset[str]] = field(default_factory=set)


def _ensure_prep_orig(
    cache: _PeelCache,
    ckpt: DecompileCheckpoint,
    dev: torch.device,
    dt: torch.dtype,
) -> interp.PreparedListing:
    """Return cached `PreparedListing` for `ckpt.orig` (sharing `prep_rem` weights before round 0!)."""
    if cache.prep_orig is not None:
        return cache.prep_orig
    if (
        cache.prep_rem is not None
        and ckpt.round_idx == 0
        and not ckpt.circuits
        and ckpt.simplified_removed_units == 0
    ):
        po = copy.copy(cache.prep_rem)
        po.layers = list(cache.prep_rem.layers)
        cache.prep_orig = po
        return po
    cache.prep_orig = interp.prepare_listing(ckpt.orig, dev, dt, logits_only=True)
    return cache.prep_orig
