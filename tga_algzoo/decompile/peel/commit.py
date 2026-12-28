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
from tga_algzoo.etaoin import asm, interp

from .bridges import (
    PeelConfig,
    PeeledCircuit,
    _PostDraftEntry,
    _cand_effective_units,
    _compute_cand_lse_hidden,
    _effective_ma_ratios,
    _effective_max_cum_tail_kl,
    _effective_max_step_kl_inc,
    _effective_probe_max_kl_inc,
    _effective_rd_cap_per_unit,
    _effective_tail_cap,
    _effective_ws_min_explained,
    _eval_bridge_delta,
    _eval_tok_proj_features,
    _has_site_r_refine_bridges,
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
from .checkpoint import (
    DecompileCheckpoint,
    _apply_weight_deltas_inplace,
    _iter_weight_delta_rows,
    _restore_weight_snapshot_inplace,
)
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
    min_explained: float = 0.15,
) -> tuple[bool, float, float]:
    """Check whether `cand_out` beats `mean_out` globally AND on `active_mask_val` (pure KL / scalar err).

    Thresholds derive directly from `min_explained` via `_effective_ma_ratios`.
    For verified partial-polysemantic branch commits (`is_partial_branch=True`), requires beating
    mean-ablation on symbolic active tokens (`active_mask_val`) and globally without rejecting due
    to unlifted sibling branches firing on `unit_active_mask_val`.

    Returns `(passed, kl_sym, kl_mean)`.
    """
    eps_kl = 1e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-7
    act_mult, glob_no_act_mult, glob_with_act_mult = _effective_ma_ratios(min_explained)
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
                    if not (kl_sa <= kl_ma * act_mult + eps_kl):
                        beats_active = False
                        break
        global_mult = glob_with_act_mult if (has_sym_active and beats_active) else glob_no_act_mult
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
        if not (float(vals[bi]) <= float(vals[bi + 1]) * act_mult + eps_kl):
            beats_active = False
            break
    global_mult = glob_with_act_mult if (has_sym_active and beats_active) else glob_no_act_mult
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
    is_site_r_refine: bool = False
    allow_recalibrate: bool = True
    weight_deltas: list[tuple[str, np.ndarray]] | dict[Any, np.ndarray] | None = None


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
    hyb_hidden_val_ref: torch.Tensor | None = None
    hyb_logits_val_ref: torch.Tensor | None = None
    cur_tail_kl: float = 0.0
    cur_guard_kl: float | None = None
    cur_guard_tail_kl: float | None = None
    cur_probe_kl: float | None = None
    last_hyb_ref_kl: float = 0.0
    commits_since_hyb_ref: int = 0
    ema_accept: float = 0.75
    name_redirects: dict[str, str] = field(default_factory=dict)
    site_commit_records: dict[tuple[int, str], list[tuple[Any, ...]]] = field(default_factory=dict)
    pre_step_site_bridges: dict[Any, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    t1_committed: int = 0
    rejected_mean_ablate: int = 0
    rejected_budget: int = 0


def _snapshot_unit_write_weights(
    lst: asm.Listing,
    units: list[str],
) -> dict[tuple[int, str], tuple[list[int], np.ndarray]]:
    """Compactly snapshot `(unit_cols, W_k_f32 [k, d])` per `(sl, ssub)` BEFORE zeroing units (O(k*d) vs O(vs*T*d))."""
    by_site: dict[tuple[int, str], tuple[list[int], list[np.ndarray]]] = {}
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l_u = int(parts[0][1:])
        if not (0 <= l_u < lst.n_layers):
            continue
        ly = lst.layers[l_u]
        if parts[1] == "OV" and "." in parts[2]:
            h_u, c_u = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h_u < ly.heads and 0 <= c_u < ly.head_dim:
                cols_l, rows_l = by_site.setdefault((l_u, "attn"), ([], []))
                cols_l.append(h_u * ly.head_dim + c_u)
                rows_l.append(ly.ov[h_u, c_u, 2].astype(np.float32, copy=True))
        elif parts[1] == "MLP":
            m_u = int(parts[2])
            if 0 <= m_u < ly.mlp.shape[0]:
                cols_l, rows_l = by_site.setdefault((l_u, "mlp"), ([], []))
                cols_l.append(m_u)
                rows_l.append(ly.mlp[m_u, 2].astype(np.float32, copy=True))
    return {
        sk: (cols_l, np.stack(rows_l, axis=0).astype(np.float32, copy=False))
        for sk, (cols_l, rows_l) in by_site.items()
        if rows_l
    }


def _record_site_commit(
    state: _CommitBatchState,
    target_c: PeeledCircuit,
    item: _Tier1Candidate,
    vs: int,
    pre_zero_weights: dict[tuple[int, str], tuple[list[int], np.ndarray]] | None = None,
) -> None:
    """Record compact pre-zeroed unit write weights `(circuit, feats_tr, cols, W_k_f32)` per site for recalibration."""
    if not item.allow_recalibrate or _is_post_draft(target_c) or item.feats_all is None:
        return
    if any(br.feat_kind == "tok_scalar" for br in target_c.bridges):
        return
    f_tr = item.feats_all[:vs]
    if pre_zero_weights:
        br_sites = {(br.layer, br.sublayer) for br in target_c.bridges if br.sublayer in ("attn", "mlp")}
        for site_k, (cols_s, W_k_s) in pre_zero_weights.items():
            if site_k in br_sites and cols_s:
                state.site_commit_records.setdefault(site_k, []).append((target_c, f_tr, cols_s, W_k_s))
        return
    if item.site_deltas_tr:
        for site_k, delta_tr_s in item.site_deltas_tr.items():
            Tq_s = int(delta_tr_s.shape[1])
            f_tr_s = f_tr[:, -1:] if (Tq_s == 1 and f_tr.shape[1] > 1) else f_tr
            state.site_commit_records.setdefault(site_k, []).append((target_c, f_tr_s, delta_tr_s))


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
    prepared_rem: interp.PreparedListing | None = None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
    max_resume_layer: int | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[tuple[int, str], torch.Tensor], list[Any], shrdlu.StreamVal | None]:
    """Build `(extra_inj, extra_post, sv_val)` for one candidate across all bridge kinds."""
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_post: list[Any] = []
    dev_obj = torch.device(device) if isinstance(device, str) else device
    keep_on_dev = (dev_obj.type in ("cuda", "mps")) and (int(x_val_cpu.shape[0]) * int(x_val_cpu.shape[1]) <= 8192)
    inj_dev_v = dev_obj if keep_on_dev else torch.device("cpu")
    sv_v: shrdlu.StreamVal | None = sv_val_in
    if _is_post_draft(cand):
        if cand.kind == "copy-suppress":
            for br in cand.bridges:
                extra_post.append(_PostDraftEntry(draft_trig=[], bridge=br, is_copy_suppress=True))
        elif cand.draft_trig or cand.draft_margin_pred is not None:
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
            site_brs = [br for br in cand.bridges if br.sublayer in ("attn", "mlp")]
            for br in cand.bridges:
                if br.sublayer == "output":
                    extra_post.append(
                        _PostDraftEntry(
                            draft_trig=cand.draft_trig,
                            bridge=br,
                            pred_mask=pm_eff,
                            draft_margin_pred=cand.draft_margin_pred,
                            draft_stat_kind=cand.draft_stat_kind,
                        )
                    )
            if site_brs:
                order = interp._site_order(ckpt.remainder.n_layers, ckpt.remainder.mlp_dim)
                cand_site_idxs = [
                    order.get(f"L{b.layer} {b.sublayer}", b.layer * 2 + (1 if b.sublayer == "mlp" else 0))
                    for b in site_brs
                ]
                min_cand_idx = min(cand_site_idxs)
                max_cand_idx = max(cand_site_idxs)
                has_earlier_cand_unit = any(
                    (i_u := order.get(interp._site(str(u).rstrip("+-")))) is not None and i_u < min_cand_idx
                    for u in cand.units
                )
                max_site_idx: int | None = None
                if max_resume_layer is not None:
                    L_rem = ckpt.remainder.n_layers
                    if max_resume_layer < 0:
                        max_site_idx = -1
                    elif max_resume_layer < L_rem:
                        max_site_idx = order.get(f"L{max_resume_layer} attn", max_resume_layer * 2)
                    else:
                        max_site_idx = order.get("output", L_rem * 2)
                committed_rr = [c for c in ckpt.circuits if _has_site_r_refine_bridges(c)]
                earlier_rr = [
                    c for c in committed_rr
                    if any(
                        br_e.sublayer in ("attn", "mlp")
                        and order.get(
                            f"L{br_e.layer} {br_e.sublayer}",
                            br_e.layer * 2 + (1 if br_e.sublayer == "mlp" else 0),
                        ) < max_cand_idx
                        for br_e in c.bridges
                    )
                ] if committed_rr else []
                can_use_cached_feats = (
                    cand_feats_val is not None
                    and len(site_brs) == 1
                    and (max_site_idx is None or min_cand_idx <= max_site_idx)
                    and not earlier_rr
                    and not has_earlier_cand_unit
                )
                if can_use_cached_feats:
                    br = site_brs[0]
                    Tq_b = 1 if (ckpt.orig.readout == "last" and br.layer == ckpt.orig.n_layers - 1) else int(x_val_cpu.shape[1])
                    fv = cand_feats_val[:, -1:] if (Tq_b == 1 and cand_feats_val.shape[1] > 1) else cand_feats_val
                    delta_np = (
                        fv.astype(np.float32, copy=False) @ br.W.astype(np.float32, copy=False)
                        + br.b.astype(np.float32, copy=False)
                    )
                    extra_inj[(br.layer, br.sublayer)] = torch.as_tensor(delta_np, device=inj_dev_v, dtype=dtype)
                else:
                    env_v, base_inj_v = ckpt._get_cached_env_and_inject(
                        x_val_cpu, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                        inj_dev=inj_dev_v, inj_dt=dtype, need_env=False,
                    )
                    # Include committed site-level `r-refine`/`r-confidence` deltas strictly earlier than `max_cand_idx`!
                    # `_eval_site_r_refine_injects` injects only `prev_site_idx <= i_r < site_idx`, so bridges at `>=`
                    # each current evaluation site are automatically excluded while later sites in a multi-site `cand`
                    # see committed bridges at earlier sites (e.g. `(l, "attn")` when stepping to `(l, "mlp")`).
                    base_inj_eff: dict[tuple[int, str], torch.Tensor] = {
                        k: v for k, v in base_inj_v.items() if k[1] in ("attn", "mlp")
                    }
                    if earlier_rr:
                        earlier_eval: list[PeeledCircuit] = []
                        pm_earlier: dict[int, torch.Tensor | None] = {}
                        env_for_pm = ev_val_env if ev_val_env is not None else env_v
                        for c_e in earlier_rr:
                            kept_brs = [
                                br_e for br_e in c_e.bridges
                                if br_e.sublayer in ("attn", "mlp")
                                and order.get(
                                    f"L{br_e.layer} {br_e.sublayer}",
                                    br_e.layer * 2 + (1 if br_e.sublayer == "mlp" else 0),
                                ) < max_cand_idx
                            ]
                            if not kept_brs:
                                continue
                            if len(kept_brs) == len(c_e.bridges):
                                c_ev = c_e
                            else:
                                c_ev = copy.copy(c_e)
                                c_ev.bridges = kept_brs
                            earlier_eval.append(c_ev)
                            if c_e.pred_in_expr is not None:
                                if not env_for_pm:
                                    env_for_pm = ckpt._get_cached_env(x_val_cpu, encode_token=encode_token)
                                sv_pe = ledger_mod._eval_expr_on_env(
                                    ckpt.orig, c_e.pred_in_expr, x_val_cpu, [],
                                    tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_for_pm,
                                )
                                pm_earlier[id(c_ev)] = (
                                    sv_pe.data.bool()
                                    if sv_pe is not None
                                    else torch.zeros((int(x_val_cpu.shape[0]), int(x_val_cpu.shape[1])), dtype=torch.bool)
                                )
                        earlier_inj = ckpt._eval_site_r_refine_injects(
                            x_val_cpu, earlier_eval,
                            base_inject=base_inj_eff,
                            pred_masks_by_circ=pm_earlier,
                            prepared_rem=prepared_rem,
                            device=device, dtype=dtype, inj_dev=inj_dev_v, inj_dt=dtype,
                            chunk_size=pcfg.chunk_size,
                            base_segments=base_val_segments,
                            max_resume_layer=max_resume_layer,
                            use_cache=False,
                        )
                        for k_e, v_e in earlier_inj.items():
                            i_e = order.get(
                                f"L{k_e[0]} {k_e[1]}",
                                k_e[0] * 2 + (1 if k_e[1] == "mlp" else 0),
                            )
                            if i_e < max_cand_idx:
                                base_inj_eff[k_e] = (
                                    v_e if k_e not in base_inj_eff else (base_inj_eff[k_e] + v_e)
                                )
                    ab_cand = (
                        _zero_ablate_map(ckpt.remainder, cand.units, int(x_val_cpu.shape[1]), device, dtype)
                        if cand.units
                        else None
                    )
                    rr_inj = ckpt._eval_site_r_refine_injects(
                        x_val_cpu, [cand],
                        base_inject=base_inj_eff,
                        ablate=ab_cand or None,
                        pred_masks_by_circ={id(cand): pm_eff},
                        prepared_rem=prepared_rem,
                        device=device, dtype=dtype, inj_dev=inj_dev_v, inj_dt=dtype,
                        chunk_size=pcfg.chunk_size,
                        base_segments=base_val_segments,
                        max_resume_layer=max_resume_layer,
                        use_cache=False,
                    )
                    for kb, dt_b in rr_inj.items():
                        extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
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
        dt_b = torch.as_tensor(delta_np, device=inj_dev_v, dtype=dtype)
        kb = (br.layer, br.sublayer)
        extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
    return extra_inj, extra_post, sv_v


def _build_permuted_control_inject(
    ckpt: DecompileCheckpoint,
    cand: PeeledCircuit,
    x_val_cpu: torch.Tensor,
    pcfg: PeelConfig,
    *,
    sv_v: shrdlu.StreamVal | None,
    cand_feats_val: np.ndarray | None,
    ev_val_env: dict[str, Any] | None,
    encode_token: Callable[[str], list[int]] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[tuple[int, str], torch.Tensor]:
    """Build a wrong-key / permuted-feature control injection for weight-space Double Gate verification."""
    if not cand.bridges or _is_post_draft(cand):
        return {}
    perm_inj: dict[tuple[int, str], torch.Tensor] = {}
    has_tok_scalar = any(br.feat_kind == "tok_scalar" for br in cand.bridges)
    if has_tok_scalar and sv_v is not None and sv_v.data.ndim == 2:
        data_orig = sv_v.data.detach().cpu()
        is_n_orig = sv_v.is_none.detach().cpu() if sv_v.is_none is not None else None
        act_mask = (~is_n_orig) if is_n_orig is not None else torch.ones_like(data_orig, dtype=torch.bool)
        vals = data_orig[act_mask]
        if int(vals.numel()) >= 2 and int(torch.unique(vals).numel()) >= 2:
            n_act = int(vals.numel())
            g_p = torch.Generator(device="cpu").manual_seed(int(pcfg.seed) + 17)
            perm_idx = torch.randperm(n_act, generator=g_p)
            vals_p = vals[perm_idx]
            if float((vals_p == vals).float().mean().item()) > 0.90:
                vals_p = torch.roll(vals, shifts=max(1, n_act // 2), dims=0)
            if (vals_p == vals).all():
                for sh in range(1, min(n_act, 32)):
                    cand_roll = torch.roll(vals, shifts=sh, dims=0)
                    if not (cand_roll == vals).all():
                        vals_p = cand_roll
                        break
            if not (vals_p == vals).all():
                data_perm = data_orig.clone()
                data_perm[act_mask] = vals_p
                sv_perm = shrdlu.StreamVal(
                    data=data_perm,
                    kind=sv_v.kind,
                    domain=sv_v.domain,
                    is_none=is_n_orig,
                )
                for br in cand.bridges:
                    if br.feat_kind != "tok_scalar":
                        continue
                    delta_p = _eval_bridge_delta(
                        br, sv_perm, ckpt.orig, x_val_cpu, env=ev_val_env,
                        max_one_hot=pcfg.max_discrete_table, expr=cand.expr,
                        encode_token=encode_token, tokenizer=ckpt.tokenizer,
                    )
                    if delta_p is not None:
                        dt_p = torch.as_tensor(delta_p, device=device, dtype=dtype)
                        kb = (br.layer, br.sublayer)
                        perm_inj[kb] = dt_p if kb not in perm_inj else (perm_inj[kb] + dt_p)
        return perm_inj

    # Non-tok_scalar (e.g. static subspace peel or tok_proj / vec-ema operator peel):
    # permute features across batch (or time if batch-invariant)
    for br in cand.bridges:
        if br.feat_kind == "tok_scalar":
            continue
        fv_src = cand_feats_val
        if br.feat_kind == "tok_proj":
            if (
                fv_src is None
                or fv_src.ndim != 3
                or fv_src.shape[-1] != br.W.shape[0]
            ):
                if br.proj is None or br.proj.ndim != 2:
                    continue
                r_p = int(br.proj.shape[1])
                inc_none = int(br.W.shape[0]) == r_p + 1
                fv_src = _eval_tok_proj_features(
                    sv_v, cand.expr, br.proj, ckpt.orig, x_val_cpu, ev_val_env,
                    include_none_col=inc_none, encode_token=encode_token, tokenizer=ckpt.tokenizer,
                    basis=br.basis,
                )
        elif fv_src is None and sv_v is not None:
            from .bridges import _stream_to_features
            fv_src, _, _ = _stream_to_features(
                sv_v, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=cand.expr,
            )
        if fv_src is None or fv_src.ndim != 3 or fv_src.shape[-1] != br.W.shape[0]:
            continue
        B_f, T_f, _ = fv_src.shape
        fv_perm = np.roll(fv_src, 1, axis=0) if B_f >= 2 else fv_src.copy()
        if np.allclose(fv_perm, fv_src, atol=1e-6) and T_f >= 2:
            fv_perm = np.roll(fv_src, max(1, T_f // 2), axis=1)
        if np.allclose(fv_perm, fv_src, atol=1e-6):
            continue
        delta_p = _eval_bridge_delta(
            br, sv_v, ckpt.orig, x_val_cpu, env=ev_val_env,
            max_one_hot=pcfg.max_discrete_table, expr=cand.expr,
            cached_feats=fv_perm, encode_token=encode_token, tokenizer=ckpt.tokenizer,
        )
        if delta_p is not None:
            dt_p = torch.as_tensor(delta_p, device=device, dtype=dtype)
            kb = (br.layer, br.sublayer)
            perm_inj[kb] = dt_p if kb not in perm_inj else (perm_inj[kb] + dt_p)
    return perm_inj


def _check_weight_space_double_gate(
    cand_out: torch.Tensor,
    zero_out: torch.Tensor,
    perm_out: torch.Tensor | None,
    *,
    use_hidden_kl: bool,
    prepared_rem: interp.PreparedListing | None,
    pos_mask_val: torch.Tensor | None,
    active_mask_val: torch.Tensor | None,
    ref_logits_val: torch.Tensor | None,
    ref_lse_val: torch.Tensor | None,
    ref_ent_val: torch.Tensor | None,
    ref_expw_val: torch.Tensor | None,
    cand_lse: torch.Tensor | None = None,
    min_explained: float = 0.15,
) -> tuple[bool, float, float, float | None]:
    """Strict Anti-FM1 Causal Necessity Beat for additive weight-space (`operator` / `subspace`) peels.

    Requires:
      1. `KL_active(M_{W_O - ΔW_O} + P_sym) <= (1 - f_ws) * KL_active(M_{W_O - ΔW_O} + 0)`
         with `KL_zero > eps`, where `f_ws = _effective_ws_min_explained(min_explained)` (`1/3` at 0.15).
      2. When `perm_out` is provided (wrong-key/permuted control):
         `KL_active(M_{W_O - ΔW_O} + P_sym(perm)) > KL_active(M_{W_O - ΔW_O} + P_sym) + eps`

    Returns `(passed, kl_sym_act, kl_zero_act, kl_perm_act)`.
    """
    eps_kl = 1e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-7
    ws_max_ratio = 1.0 - _effective_ws_min_explained(min_explained)
    if not use_hidden_kl and ref_logits_val is not None and ref_logits_val.shape[-1] == 1:
        lead_sh = tuple(ref_logits_val.shape[:-1])
        pm_s = _align_mask_to_kl_shape(pos_mask_val, lead_sh, ref_logits_val.device)
        am_s = _align_mask_to_kl_shape(active_mask_val, lead_sh, ref_logits_val.device)
        eff_m = am_s if (am_s is not None and bool(am_s.any())) else None
        if eff_m is not None and pm_s is not None:
            both = eff_m & pm_s
            eff_m = both if bool(both.any()) else pm_s
        elif eff_m is None:
            eff_m = pm_s
        kl_sym, _ = _kl_tail(ref_logits_val, cand_out, eff_m)
        kl_zero, _ = _kl_tail(ref_logits_val, zero_out, eff_m)
        kl_perm: float | None = None
        if perm_out is not None:
            kl_perm, _ = _kl_tail(ref_logits_val, perm_out, eff_m)
        nec_ok = (kl_zero > eps_kl) and (kl_sym <= ws_max_ratio * kl_zero + 1e-12)
        perm_ok = True if kl_perm is None else (kl_perm > kl_sym + eps_kl)
        return (nec_ok and perm_ok), kl_sym, kl_zero, kl_perm

    if use_hidden_kl:
        assert ref_ent_val is not None and ref_expw_val is not None and prepared_rem is not None
        kl_sym_v = _kl_vec_hidden(ref_ent_val, ref_expw_val, cand_out, prepared_rem.reads, cand_lse=cand_lse)
        kl_zero_v = _kl_vec_hidden(ref_ent_val, ref_expw_val, zero_out, prepared_rem.reads)
        kl_perm_v = (
            _kl_vec_hidden(ref_ent_val, ref_expw_val, perm_out, prepared_rem.reads)
            if perm_out is not None
            else None
        )
    else:
        assert ref_logits_val is not None
        kl_sym_v = _kl_vec(ref_logits_val, cand_out, base_lse=ref_lse_val)
        kl_zero_v = _kl_vec(ref_logits_val, zero_out, base_lse=ref_lse_val)
        kl_perm_v = _kl_vec(ref_logits_val, perm_out, base_lse=ref_lse_val) if perm_out is not None else None

    kl_shape = tuple(kl_sym_v.shape)
    pm_d = _align_mask_to_kl_shape(pos_mask_val, kl_shape, kl_sym_v.device)
    if pm_d is not None and not bool(pm_d.any()):
        pm_d = None
    am_d = _align_mask_to_kl_shape(active_mask_val, kl_shape, kl_sym_v.device)
    if am_d is not None and pm_d is not None:
        am_d = am_d & pm_d
    eff_d = am_d if (am_d is not None and bool(am_d.any())) else pm_d

    tensors: list[torch.Tensor] = [
        kl_sym_v[eff_d].mean() if eff_d is not None else kl_sym_v.mean(),
        kl_zero_v[eff_d].mean() if eff_d is not None else kl_zero_v.mean(),
    ]
    if kl_perm_v is not None:
        tensors.append(kl_perm_v[eff_d].mean() if eff_d is not None else kl_perm_v.mean())
    vals = torch.stack(tensors).cpu().tolist()
    kl_sym = float(vals[0])
    kl_zero = float(vals[1])
    kl_perm = float(vals[2]) if kl_perm_v is not None else None

    nec_ok = (kl_zero > eps_kl) and (kl_sym <= ws_max_ratio * kl_zero + 1e-12)
    perm_ok = True if kl_perm is None else (kl_perm > kl_sym + eps_kl)
    return (nec_ok and perm_ok), kl_sym, kl_zero, kl_perm


def _eval_cum_and_split_kl(
    ckpt: DecompileCheckpoint,
    cand_out: torch.Tensor,
    orig_logits_val: torch.Tensor | None,
    pcfg: PeelConfig,
    *,
    use_hidden_kl: bool,
    pos_mask_val: torch.Tensor | None,
    prepared_rem: interp.PreparedListing | None,
    orig_lse_val: torch.Tensor | None,
    orig_ent_val: torch.Tensor | None,
    orig_expw_val: torch.Tensor | None,
    k_b: int,
    cur_cum_kl: float,
    cur_cum_tail_kl: float | None,
    batch_eff_units: float | None = None,
    probe_base_kl: float | None = None,
    n_probe_val: int | None = None,
    cur_guard_kl: float | None = None,
    cur_guard_tail_kl: float | None = None,
    cur_probe_kl: float | None = None,
) -> tuple[bool, float, float, float | None, torch.Tensor | None, float | None, float | None, float | None]:
    """Evaluate cumulative KL/R² and enforce cumulative, tail, blast-radius, and rate-distortion caps."""
    lse_cand: torch.Tensor | None = None
    cum_r2: float | None = None
    if use_hidden_kl:
        assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
        lse_cand = _compute_cand_lse_hidden(cand_out, prepared_rem.reads)
        cum_kl, cum_tail_kl = _kl_tail_hidden(
            orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
            cand_lse=lse_cand,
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

    eff_tail_base = _effective_max_cum_tail_kl(pcfg)
    eff_step_cap = _effective_max_step_kl_inc(pcfg)
    eff_probe_inc = _effective_probe_max_kl_inc(pcfg)
    rd_cap_u = _effective_rd_cap_per_unit(pcfg, ckpt.live_after_simplify_units)
    rd_eps = 5e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-5
    n_eff_u = float(k_b) if batch_eff_units is None else max(1.0, float(batch_eff_units))
    rd_batch_cap = float("inf") if rd_cap_u is None else max(rd_eps, rd_cap_u * n_eff_u)

    if probe_base_kl is None:
        if ckpt.orig.out == 1:
            assert cum_r2 is not None
            cum_ok = cum_r2 >= pcfg.min_cum_r2
        else:
            step_inc = cum_kl - cur_cum_kl
            batch_kl_cap = min(eff_step_cap * k_b, rd_batch_cap, pcfg.max_cum_kl - cur_cum_kl)
            eff_tail_cap = _effective_tail_cap(eff_tail_base, cur_cum_tail_kl)
            cum_ok = (
                cum_kl <= pcfg.max_cum_kl
                and cum_tail_kl <= eff_tail_cap
                and step_inc <= batch_kl_cap + 1e-12
                and (step_inc / float(k_b)) <= eff_step_cap + 1e-12
            )
        return cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand, None, None, None

    has_split = n_probe_val is not None and 0 < int(n_probe_val) < int(cand_out.shape[0])
    if has_split:
        n_p = int(n_probe_val)  # type: ignore[arg-type]
        pm_p = None if pos_mask_val is None else pos_mask_val[:n_p]
        pm_g = None if pos_mask_val is None else pos_mask_val[n_p:]
        if use_hidden_kl:
            assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
            lse_p = lse_cand[:n_p] if lse_cand is not None else None
            lse_g = lse_cand[n_p:] if lse_cand is not None else None
            probe_kl, _ = _kl_tail_hidden(
                orig_ent_val[:n_p], orig_expw_val[:n_p], cand_out[:n_p], prepared_rem.reads, pm_p,
                cand_lse=lse_p,
            )
            guard_kl, guard_tail_kl = _kl_tail_hidden(
                orig_ent_val[n_p:], orig_expw_val[n_p:], cand_out[n_p:], prepared_rem.reads, pm_g,
                cand_lse=lse_g,
            )
            guard_r2: float | None = None
        elif ckpt.orig.out == 1:
            assert orig_logits_val is not None
            probe_r2 = _scalar_r2(orig_logits_val[:n_p], cand_out[:n_p], pm_p)
            probe_kl = max(0.0, 1.0 - probe_r2)
            guard_r2 = _scalar_r2(orig_logits_val[n_p:], cand_out[n_p:], pm_g)
            guard_kl = max(0.0, 1.0 - guard_r2)
            guard_tail_kl = guard_kl
        else:
            assert orig_logits_val is not None
            lse_p = orig_lse_val[:n_p] if orig_lse_val is not None else None
            lse_g = orig_lse_val[n_p:] if orig_lse_val is not None else None
            probe_kl, _ = _kl_tail(orig_logits_val[:n_p], cand_out[:n_p], pm_p, base_lse=lse_p)
            guard_kl, guard_tail_kl = _kl_tail(orig_logits_val[n_p:], cand_out[n_p:], pm_g, base_lse=lse_g)
            guard_r2 = None

        if ckpt.orig.out == 1:
            assert guard_r2 is not None
            cum_ok = guard_r2 >= pcfg.min_cum_r2
        else:
            g_base = cur_guard_kl if cur_guard_kl is not None else 0.0
            g_step = guard_kl - g_base
            g_cap = min(eff_step_cap * k_b, rd_batch_cap, pcfg.max_cum_kl - g_base)
            # Prevent synthetic probe-domain commits from degrading general-prose `x_guard`!
            if cur_guard_kl is not None:
                g_nondeg_cap = max(0.002 * k_b, 0.05 * max(0.0, pcfg.max_cum_kl - g_base))
                g_cap = min(g_cap, g_nondeg_cap)
            g_tail_cap = _effective_tail_cap(eff_tail_base, cur_guard_tail_kl)
            guard_ok = (
                guard_kl <= pcfg.max_cum_kl
                and guard_tail_kl <= g_tail_cap
                and g_step <= g_cap + 1e-12
                and (g_step / float(k_b)) <= eff_step_cap + 1e-12
            )
            p_cap_abs = float(probe_base_kl) + eff_probe_inc
            p_base = cur_probe_kl if cur_probe_kl is not None else float(probe_base_kl)
            p_step = probe_kl - p_base
            p_step_cap = min(eff_step_cap * k_b, p_cap_abs - p_base)
            probe_ok = (
                probe_kl <= p_cap_abs + 1e-12
                and p_step <= p_step_cap + 1e-12
                and (p_step / float(k_b)) <= eff_step_cap + 1e-12
            )
            cum_ok = guard_ok and probe_ok
        return cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand, guard_kl, guard_tail_kl, probe_kl

    probe_kl = cum_kl
    if ckpt.orig.out == 1:
        assert cum_r2 is not None
        cum_ok = cum_r2 >= pcfg.min_cum_r2
    else:
        p_cap_abs = float(probe_base_kl) + eff_probe_inc
        p_base = cur_probe_kl if cur_probe_kl is not None else float(probe_base_kl)
        p_step = probe_kl - p_base
        p_step_cap = min(eff_step_cap * k_b, p_cap_abs - p_base)
        cum_ok = (
            probe_kl <= p_cap_abs + 1e-12
            and p_step <= p_step_cap + 1e-12
            and (p_step / float(k_b)) <= eff_step_cap + 1e-12
        )
    return cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand, None, None, probe_kl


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
    probe_base_kl: float | None = None,
    n_probe_val: int | None = None,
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
                    h_cur = state.hyb_hidden_val_cur
                    h_ref = state.hyb_hidden_val_ref
                    lead_sh = orig_ent_val.shape
                    d_h = int(h_cur.shape[-1])
                    can_inc = (
                        not missing_ref
                        and h_ref is not None
                        and h_ref.shape == h_cur.shape
                        and state.hyb_ent_val_cur is not None
                        and state.hyb_expw_val_cur is not None
                        and int(h_cur.numel()) == int(orig_ent_val.numel()) * d_h
                    )
                    if can_inc:
                        assert h_ref is not None and state.hyb_ent_val_cur is not None and state.hyb_expw_val_cur is not None
                        h_ref_d = h_ref if h_ref.device == h_cur.device else h_ref.to(h_cur.device)
                        tol_h = (
                            1e-5
                            if h_cur.dtype in (torch.bfloat16, torch.float16)
                            else (1e-9 if h_cur.dtype == torch.float64 else 1e-7)
                        )
                        h_cur_l = h_cur.reshape(*lead_sh, d_h)
                        h_ref_l = h_ref_d.reshape(*lead_sh, d_h)
                        diff_m = (h_cur_l - h_ref_l).abs().amax(dim=-1) > tol_h
                        n_ch = int(diff_m.sum().item())
                        n_tot = int(diff_m.numel())
                        if n_ch >= n_tot:
                            state.hyb_ent_val_cur, state.hyb_expw_val_cur = _precompute_hidden_ref_from_hidden(
                                h_cur, prepared_rem.reads, lead_shape=lead_sh,
                            )
                            state.hyb_hidden_val_ref = h_cur
                        elif n_ch > 0:
                            ent_sub, expw_sub = _precompute_hidden_ref_from_hidden(
                                h_cur_l[diff_m], prepared_rem.reads, lead_shape=(n_ch,),
                            )
                            new_ent = state.hyb_ent_val_cur.clone()
                            new_expw = state.hyb_expw_val_cur.clone()
                            dm_e = diff_m if diff_m.device == new_ent.device else diff_m.to(new_ent.device)
                            new_ent[dm_e] = ent_sub.to(device=new_ent.device, dtype=new_ent.dtype)
                            new_expw[dm_e] = expw_sub.to(device=new_expw.device, dtype=new_expw.dtype)
                            state.hyb_ent_val_cur = new_ent
                            state.hyb_expw_val_cur = new_expw
                            new_h_ref = h_ref_l.clone()
                            new_h_ref[diff_m] = h_cur_l[diff_m].to(dtype=new_h_ref.dtype)
                            state.hyb_hidden_val_ref = new_h_ref.reshape(h_cur.shape)
                    else:
                        state.hyb_ent_val_cur, state.hyb_expw_val_cur = _precompute_hidden_ref_from_hidden(
                            h_cur, prepared_rem.reads, lead_shape=lead_sh,
                        )
                        state.hyb_hidden_val_ref = h_cur
            elif ckpt.orig.out > 1 and state.hyb_logits_val_cur is not None:
                lg_cur = state.hyb_logits_val_cur
                lg_ref = state.hyb_logits_val_ref
                can_inc_lg = (
                    not missing_ref
                    and lg_ref is not None
                    and lg_ref.shape == lg_cur.shape
                    and state.hyb_lse_val_cur is not None
                    and state.hyb_lse_val_cur.shape == (*lg_cur.shape[:-1], 1)
                )
                if can_inc_lg:
                    assert lg_ref is not None and state.hyb_lse_val_cur is not None
                    lg_ref_d = lg_ref if lg_ref.device == lg_cur.device else lg_ref.to(lg_cur.device)
                    tol_l = (
                        1e-5
                        if lg_cur.dtype in (torch.bfloat16, torch.float16)
                        else (1e-9 if lg_cur.dtype == torch.float64 else 1e-7)
                    )
                    diff_l = (lg_cur - lg_ref_d).abs().amax(dim=-1) > tol_l
                    n_ch_l = int(diff_l.sum().item())
                    if n_ch_l >= int(diff_l.numel()):
                        state.hyb_lse_val_cur = _precompute_lse(lg_cur)
                        state.hyb_logits_val_ref = lg_cur
                    elif n_ch_l > 0:
                        lse_sub = _precompute_lse(lg_cur[diff_l])
                        assert lse_sub is not None
                        new_lse = state.hyb_lse_val_cur.clone()
                        dm_l = diff_l if diff_l.device == new_lse.device else diff_l.to(new_lse.device)
                        new_lse[dm_l] = lse_sub.to(device=new_lse.device, dtype=new_lse.dtype)
                        state.hyb_lse_val_cur = new_lse
                        new_lg_ref = lg_ref_d.clone()
                        new_lg_ref[diff_l] = lg_cur[diff_l].to(dtype=new_lg_ref.dtype)
                        state.hyb_logits_val_ref = new_lg_ref
                else:
                    state.hyb_lse_val_cur = _precompute_lse(lg_cur)
                    state.hyb_logits_val_ref = lg_cur
            state.hyb_ref_stale = False
            state.last_hyb_ref_kl = state.cur_kl
            state.commits_since_hyb_ref = 0

    def _commit_single(item: _Tier1Candidate) -> bool:
        if len(state.committed) >= pcfg.max_commits_per_step:
            return False
        peeled_now = ckpt.peeled_units
        if any(u in peeled_now for u in item.cand.units):
            return False
        if item.mean_inj or item.mean_post_draft or item.weight_deltas is not None:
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
            probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
            cur_guard_kl=state.cur_guard_kl, cur_guard_tail_kl=state.cur_guard_tail_kl,
            cur_probe_kl=state.cur_probe_kl,
            weight_deltas=item.weight_deltas,
            _out_metrics=c_met,
        )
        if ok:
            eff_nm = str(c_met.get("committed_name", item.cand.name))
            target_c_obj = c_met.get("committed_circuit")
            if eff_nm != item.cand.name:
                state.name_redirects[item.cand.name] = eff_nm
            if isinstance(target_c_obj, PeeledCircuit) and vs_tr > 0:
                _record_site_commit(state, target_c_obj, item, vs_tr, pre_zero_weights=c_met.get("pre_zero_weights"))
            state.cur_kl = new_kl
            state.cur_tail_kl = new_tail
            if c_met.get("guard_kl") is not None:
                state.cur_guard_kl = float(c_met["guard_kl"])
            if c_met.get("guard_tail_kl") is not None:
                state.cur_guard_tail_kl = float(c_met["guard_tail_kl"])
            if c_met.get("probe_kl") is not None:
                state.cur_probe_kl = float(c_met["probe_kl"])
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
                    if state.hyb_hidden_val_ref is None and state.hyb_hidden_val_cur is not None:
                        state.hyb_hidden_val_ref = state.hyb_hidden_val_cur
                    state.hyb_hidden_val_cur = c_met["cand_out"]
                else:
                    if state.hyb_logits_val_ref is None and state.hyb_logits_val_cur is not None:
                        state.hyb_logits_val_ref = state.hyb_logits_val_cur
                    state.hyb_logits_val_cur = c_met["cand_out"]
                state.hyb_ref_stale = True
            cache.failed_unit_sets.clear()
            return True
        if item.seed_fallback is not None:
            return _commit_single(item.seed_fallback)
        state.ema_accept = 0.85 * state.ema_accept
        if reason in ("mean_ablate", "causal_necessity"):
            state.rejected_mean_ablate += 1
        else:
            state.rejected_budget += 1
        return False

    if len(batch) == 1:
        _commit_single(batch[0])
        return

    # Weight-space peels mutate `W_O` rows in-place and run the Anti-FM1 Double Gate solo;
    # multi-site `r-refine` candidates step across sites and must not share a parallel batch with stale later residuals.
    if any(
        it.weight_deltas is not None
        or (
            it.is_site_r_refine
            and len({(br.layer, br.sublayer) for br in it.cand.bridges if br.sublayer in ("attn", "mlp")}) > 1
        )
        for it in batch
    ):
        for it in batch:
            _commit_single(it)
        return

    T_v = int(x_val.shape[1])
    x_val_cpu = x_val.detach().cpu()
    k_b = len(batch)
    all_units: list[str] = []
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_inj_pre: dict[tuple[int, str], torch.Tensor] = {}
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
            ev_val_env=ev_v_env,
            prepared_rem=prepared_rem,
            base_val_segments=base_val_segments,
            max_resume_layer=state.band_dirty_layer,
            encode_token=encode_token, device=device, dtype=dtype,
        )
        if sv_v is not None and not use_guard:
            item.sv_val = sv_v
        batch_svs.append((item.cand.name, sv_v))
        item_is_pd = _is_post_draft(item.cand)
        for kb, dt_b in ei_it.items():
            extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
            if not item_is_pd:
                extra_inj_pre[kb] = dt_b if kb not in extra_inj_pre else (extra_inj_pre[kb] + dt_b)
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

    (
        cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand_b,
        guard_kl_b, guard_tail_kl_b, probe_kl_b,
    ) = _eval_cum_and_split_kl(
        ckpt, cand_out, orig_logits_val, pcfg,
        use_hidden_kl=use_hidden_kl, pos_mask_val=pos_mask_val,
        prepared_rem=prepared_rem, orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        k_b=k_b, cur_cum_kl=state.cur_kl, cur_cum_tail_kl=state.cur_tail_kl,
        batch_eff_units=sum(_cand_effective_units(it.cand) for it in batch),
        probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
        cur_guard_kl=state.cur_guard_kl, cur_guard_tail_kl=state.cur_guard_tail_kl,
        cur_probe_kl=state.cur_probe_kl,
    )

    batch_ok = cum_ok
    kl_sym_b: float | None = None
    kl_mean_b: float | None = None
    item_passed: list[bool] | None = None
    eps_kl = 1e-5 if cand_out.dtype in (torch.bfloat16, torch.float16) else 1e-7
    act_mult_b, glob_no_act_b, glob_with_act_b = _effective_ma_ratios(pcfg.min_explained)
    if batch_ok and pcfg.tier1_beat_mean_ablate and (mean_inj_b or mean_post_b):
        _refresh_hyb_ref_if_stale()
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
        # In probe-relative mode with guard concatenated, score mean-ablation beat strictly on the probe slice!
        use_probe_ma_slice = (
            probe_base_kl is not None
            and n_probe_val is not None
            and 0 < int(n_probe_val) < int(cand_out.shape[0])
        )
        n_ma_p = int(n_probe_val) if use_probe_ma_slice else int(cand_out.shape[0])
        cand_ma = cand_out[:n_ma_p] if use_probe_ma_slice else cand_out
        mean_ma = mean_out[:n_ma_p] if use_probe_ma_slice else mean_out
        hyb_lg_ma = (
            state.hyb_logits_val_cur[:n_ma_p]
            if (use_probe_ma_slice and state.hyb_logits_val_cur is not None)
            else state.hyb_logits_val_cur
        )
        hyb_lse_ma = (
            state.hyb_lse_val_cur[:n_ma_p]
            if (use_probe_ma_slice and state.hyb_lse_val_cur is not None)
            else state.hyb_lse_val_cur
        )
        hyb_ent_ma = (
            state.hyb_ent_val_cur[:n_ma_p]
            if (use_probe_ma_slice and state.hyb_ent_val_cur is not None)
            else state.hyb_ent_val_cur
        )
        hyb_expw_ma = (
            state.hyb_expw_val_cur[:n_ma_p]
            if (use_probe_ma_slice and state.hyb_expw_val_cur is not None)
            else state.hyb_expw_val_cur
        )
        lse_cand_ma = (
            lse_cand_b[:n_ma_p]
            if (use_probe_ma_slice and lse_cand_b is not None)
            else lse_cand_b
        )
        pm_ma = pos_mask_val[:n_ma_p] if (use_probe_ma_slice and pos_mask_val is not None) else pos_mask_val
        am_b_ma = active_mask_b[:n_ma_p] if (use_probe_ma_slice and active_mask_b is not None) else active_mask_b

        item_passed = [True] * k_b
        if not use_hidden_kl and hyb_lg_ma is not None and hyb_lg_ma.shape[-1] == 1:
            batch_ok, kl_sym_b, kl_mean_b = _check_mean_ablate_beat(
                cand_ma, mean_ma,
                use_hidden_kl=False,
                prepared_rem=prepared_rem,
                pos_mask_val=pm_ma,
                active_mask_val=am_b_ma,
                hyb_logits_val=hyb_lg_ma,
                hyb_lse_val=hyb_lse_ma,
                hyb_ent_val=hyb_ent_ma,
                hyb_expw_val=hyb_expw_ma,
                min_explained=pcfg.min_explained,
            )
            lead_sh_b = tuple(hyb_lg_ma.shape[:-1])
            pm_b_s = _align_mask_to_kl_shape(pm_ma, lead_sh_b, hyb_lg_ma.device)
            for it_idx, item in enumerate(batch):
                skip_unit_m = item.is_partial_branch or float(item.cand.subspace_r2) < 0.65
                item_masks = [item.active_mask_val] + ([] if skip_unit_m else [item.unit_active_mask_val])
                for m_it in item_masks:
                    m_it_s = m_it[:n_ma_p] if (use_probe_ma_slice and m_it is not None) else m_it
                    mc_it = _align_mask_to_kl_shape(m_it_s, lead_sh_b, hyb_lg_ma.device)
                    if mc_it is not None and bool(mc_it.any()):
                        eff_m = mc_it if pm_b_s is None else (mc_it & pm_b_s)
                        if bool(eff_m.any()):
                            ks_i, _ = _kl_tail(hyb_lg_ma, cand_ma, eff_m)
                            km_i, _ = _kl_tail(hyb_lg_ma, mean_ma, eff_m)
                            if not (ks_i <= km_i * act_mult_b + eps_kl):
                                item_passed[it_idx] = False
                                batch_ok = False
                                break
        else:
            if use_hidden_kl:
                assert hyb_ent_ma is not None and hyb_expw_ma is not None and prepared_rem is not None
                kl_sym_v = _kl_vec_hidden(
                    hyb_ent_ma, hyb_expw_ma, cand_ma, prepared_rem.reads,
                    cand_lse=lse_cand_ma,
                )
                kl_mean_v = _kl_vec_hidden(
                    hyb_ent_ma, hyb_expw_ma, mean_ma, prepared_rem.reads,
                )
            else:
                assert hyb_lg_ma is not None
                kl_sym_v = _kl_vec(
                    hyb_lg_ma, cand_ma, base_lse=hyb_lse_ma,
                )
                kl_mean_v = _kl_vec(
                    hyb_lg_ma, mean_ma, base_lse=hyb_lse_ma,
                )
            kl_shape_b = tuple(kl_sym_v.shape)
            pm_d = None
            if pm_ma is not None and kl_sym_v.ndim in (1, 2):
                pm_c = _align_mask_to_kl_shape(pm_ma, kl_shape_b, kl_sym_v.device)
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
                raw_tagged: list[tuple[int | None, torch.Tensor | None]] = [(None, am_b_ma)]
                for it_idx, item in enumerate(batch):
                    skip_unit_m = item.is_partial_branch or float(item.cand.subspace_r2) < 0.65
                    am_it = item.active_mask_val[:n_ma_p] if (use_probe_ma_slice and item.active_mask_val is not None) else item.active_mask_val
                    raw_tagged.append((it_idx, am_it))
                    if not skip_unit_m:
                        um_it = item.unit_active_mask_val[:n_ma_p] if (use_probe_ma_slice and item.unit_active_mask_val is not None) else item.unit_active_mask_val
                        raw_tagged.append((it_idx, um_it))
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
                if not (ks_i <= km_i * act_mult_b + eps_kl):
                    beats_all_m = False
                    if owner_i is not None:
                        item_passed[owner_i] = False
            global_mult_b = glob_with_act_b if (has_active_b and beats_all_m) else glob_no_act_b
            beats_g = kl_sym_b <= kl_mean_b * global_mult_b + eps_kl
            batch_ok = beats_g and beats_all_m

    if batch_ok:
        pre_cver = ckpt._circuits_version
        pre_n = len(ckpt.circuits)
        pre_last_cid = id(ckpt.circuits[-1]) if ckpt.circuits else 0
        # Compactly snapshot pre-zero write weights BEFORE zeroing units (O(k*d) instead of O(vs*T*d)!)
        pre_zero_list = [
            (
                _snapshot_unit_write_weights(ckpt.remainder, item.cand.units)
                if (pcfg.recalibrate_site_bridges and vs_tr > 0 and item.allow_recalibrate and not _is_post_draft(item.cand))
                else None
            )
            for item in batch
        ]
        touched = _zero_units_inplace(ckpt.remainder, all_units)
        ckpt.invalidate_remainder_units(touched_layers=touched)
        _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, all_units, touched)
        committed_svs: dict[str, shrdlu.StreamVal] = {}
        for item, (nm_sv, sv_v), pz_w in zip(batch, batch_svs, pre_zero_list):
            if kl_sym_b is not None and kl_mean_b is not None:
                item.cand.local_kl = round(kl_sym_b / float(k_b), 6)
                item.cand.ctrl_kl = round(kl_mean_b / float(k_b), 6)
            target_c, was_merged = ckpt.commit_circuit(item.cand, encode_token=encode_token, _update_inject_cache=False)
            if target_c.name != item.cand.name:
                state.name_redirects[item.cand.name] = target_c.name
            if vs_tr > 0:
                _record_site_commit(state, target_c, item, vs_tr, pre_zero_weights=pz_w)
            if sv_v is not None and not was_merged:
                committed_svs[target_c.name] = sv_v
                if ev_v_env is not None:
                    ev_v_env[target_c.name] = sv_v
            state.used_nms.add(target_c.name)
            state.committed.append(target_c.name)
            state.t1_committed += 1
        ckpt._advance_inject_cache_with_delta(
            x_val, extra_inj_pre or None,
            pre_cver=pre_cver, pre_n=pre_n, pre_last_cid=pre_last_cid,
            new_svs=committed_svs or None,
        )
        if ev_v_env is not None:
            cache.ev_val_n_circuits = len(ckpt.circuits)
        state.cur_kl = cum_kl
        state.cur_tail_kl = cum_tail_kl
        if guard_kl_b is not None:
            state.cur_guard_kl = guard_kl_b
        if guard_tail_kl_b is not None:
            state.cur_guard_tail_kl = guard_tail_kl_b
        if probe_kl_b is not None:
            state.cur_probe_kl = probe_kl_b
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
            if state.hyb_hidden_val_ref is None and state.hyb_hidden_val_cur is not None:
                state.hyb_hidden_val_ref = state.hyb_hidden_val_cur
            state.hyb_hidden_val_cur = cand_out
        else:
            if state.hyb_logits_val_ref is None and state.hyb_logits_val_cur is not None:
                state.hyb_logits_val_ref = state.hyb_logits_val_cur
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
                    probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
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
        probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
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
        probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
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
    probe_base_kl: float | None = None,
    n_probe_val: int | None = None,
    cur_guard_kl: float | None = None,
    cur_guard_tail_kl: float | None = None,
    cur_probe_kl: float | None = None,
    weight_deltas: Any | None = None,
    _out_metrics: dict[str, Any] | None = None,
) -> tuple[bool, float, float, str]:
    """Commit `cand` into `ckpt` iff held-out per-unit mean-ablation (or weight-space Double Gate
    when `weight_deltas` is given) AND cumulative fidelity against `orig` stay within budget (0 deepcopy!).

    Returns `(committed, new_cum_kl, new_cum_tail_kl, reject_reason)`.
    """
    T_v = int(x_val.shape[1])
    x_val_cpu = x_val.detach().cpu()
    extra_inj, extra_post, sv_v = _build_cand_extra_inject_and_post(
        ckpt, cand, x_val_cpu, pcfg,
        cand_feats_val=cand_feats_val, sv_val_in=cand_sv_val,
        pred_mask_val=pred_mask_val, ev_val_env=ev_val_env,
        prepared_rem=prepared_rem,
        base_val_segments=base_val_segments,
        max_resume_layer=max_resume_layer,
        encode_token=encode_token, device=device, dtype=dtype,
    )

    use_hidden_kl = (
        ckpt.orig.out >= 4096
        and orig_ent_val is not None
        and orig_expw_val is not None
        and prepared_rem is not None
    )

    # --- Additive weight-space peel path (`operator` / `subspace`): ΔW_O subtraction + Anti-FM1 Double Gate ---
    if weight_deltas is not None:
        touched_wd, snap_wd = _apply_weight_deltas_inplace(ckpt.remainder, weight_deltas)
        if not touched_wd:
            return False, cur_cum_kl, float(cur_cum_tail_kl or 0.0), "empty_weight_deltas"
        committed_ok = False
        try:
            ckpt._bump_rr_cache()
            _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, cand.units, touched_wd)
            min_wd_l = min(touched_wd)
            wd_sites = {
                (l_u, ssub)
                for l_u, ssub, _, _, _ in _iter_weight_delta_rows(ckpt.remainder, weight_deltas)
            }
            only_min_l_mlp = (
                ckpt.remainder.mlp_dim > 0
                and bool(wd_sites)
                and all(l_u > min_wd_l or ssub == "mlp" for l_u, ssub in wd_sites)
            )
            eff_max_resume: int | None = max_resume_layer
            eff_max_resume_site: str | None = None
            if max_resume_layer is None or min_wd_l < max_resume_layer:
                if only_min_l_mlp:
                    eff_max_resume = None
                    eff_max_resume_site = f"L{min_wd_l} mlp"
                else:
                    eff_max_resume = min_wd_l

            cand_out = ckpt.run_hybrid(
                x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
                prepared_rem=prepared_rem, ablate=None, extra_inject=extra_inj or None,
                extra_post_draft=extra_post or None,
                max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
                max_resume_layer=eff_max_resume, max_resume_site=eff_max_resume_site,
            ).logits

            # Gate (a): Hybrid fidelity against M_orig within cumulative/step/tail/RD budgets
            (
                cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand_s,
                guard_kl_s, guard_tail_kl_s, probe_kl_s,
            ) = _eval_cum_and_split_kl(
                ckpt, cand_out, orig_logits_val, pcfg,
                use_hidden_kl=use_hidden_kl, pos_mask_val=pos_mask_val,
                prepared_rem=prepared_rem, orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                k_b=1, cur_cum_kl=cur_cum_kl, cur_cum_tail_kl=cur_cum_tail_kl,
                batch_eff_units=_cand_effective_units(cand),
                probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
                cur_guard_kl=cur_guard_kl, cur_guard_tail_kl=cur_guard_tail_kl,
                cur_probe_kl=cur_probe_kl,
            )
            if not cum_ok:
                return False, cur_cum_kl, cum_tail_kl, "cum_budget"

            # Gate (b): Causal Necessity Beat on M_{W_O - ΔW_O} + 0 AND wrong-key/permuted control
            zero_out = ckpt.run_hybrid(
                x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
                prepared_rem=prepared_rem, ablate=None, extra_inject=None, extra_post_draft=None,
                max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
                max_resume_layer=eff_max_resume, max_resume_site=eff_max_resume_site,
            ).logits
            perm_inj = _build_permuted_control_inject(
                ckpt, cand, x_val_cpu, pcfg,
                sv_v=sv_v, cand_feats_val=cand_feats_val, ev_val_env=ev_val_env,
                encode_token=encode_token, device=device, dtype=dtype,
            )
            perm_out: torch.Tensor | None = None
            if perm_inj:
                perm_out = ckpt.run_hybrid(
                    x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
                    prepared_rem=prepared_rem, ablate=None, extra_inject=perm_inj, extra_post_draft=None,
                    max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                    chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
                    max_resume_layer=eff_max_resume, max_resume_site=eff_max_resume_site,
                ).logits

            use_probe_slice = (
                probe_base_kl is not None
                and n_probe_val is not None
                and 0 < int(n_probe_val) < int(cand_out.shape[0])
            )
            n_ms = int(n_probe_val) if use_probe_slice else int(cand_out.shape[0])
            ref_lg_eff = hyb_logits_val if hyb_logits_val is not None else orig_logits_val
            ref_lse_eff = hyb_lse_val if hyb_logits_val is not None else orig_lse_val
            ref_ent_eff = hyb_ent_val if (hyb_ent_val is not None and hyb_expw_val is not None) else orig_ent_val
            ref_expw_eff = hyb_expw_val if (hyb_ent_val is not None and hyb_expw_val is not None) else orig_expw_val

            nec_ok, kl_sym_act, kl_zero_act, kl_perm_act = _check_weight_space_double_gate(
                (cand_out[:n_ms] if use_probe_slice else cand_out),
                (zero_out[:n_ms] if use_probe_slice else zero_out),
                (perm_out[:n_ms] if (use_probe_slice and perm_out is not None) else perm_out),
                use_hidden_kl=use_hidden_kl,
                prepared_rem=prepared_rem,
                pos_mask_val=(pos_mask_val[:n_ms] if (use_probe_slice and pos_mask_val is not None) else pos_mask_val),
                active_mask_val=(active_mask_val[:n_ms] if (use_probe_slice and active_mask_val is not None) else active_mask_val),
                ref_logits_val=(ref_lg_eff[:n_ms] if (use_probe_slice and ref_lg_eff is not None) else ref_lg_eff),
                ref_lse_val=(ref_lse_eff[:n_ms] if (use_probe_slice and ref_lse_eff is not None) else ref_lse_eff),
                ref_ent_val=(ref_ent_eff[:n_ms] if (use_probe_slice and ref_ent_eff is not None) else ref_ent_eff),
                ref_expw_val=(ref_expw_eff[:n_ms] if (use_probe_slice and ref_expw_eff is not None) else ref_expw_eff),
                cand_lse=(lse_cand_s[:n_ms] if (use_probe_slice and lse_cand_s is not None) else lse_cand_s),
                min_explained=pcfg.min_explained,
            )
            cand.local_kl = round(kl_sym_act, 6)
            cand.ctrl_kl = round(kl_zero_act, 6)
            if not nec_ok:
                return False, cur_cum_kl, cum_tail_kl, "causal_necessity"

            committed_ok = True
            pre_cver_w = ckpt._circuits_version
            pre_n_w = len(ckpt.circuits)
            pre_last_cid_w = id(ckpt.circuits[-1]) if ckpt.circuits else 0
            ckpt.invalidate_remainder_units(touched_layers=touched_wd)
            target_c, was_merged = ckpt.commit_circuit(cand, encode_token=encode_token, _update_inject_cache=False)
            sv_map_w = {target_c.name: sv_v} if (sv_v is not None and not was_merged) else None
            extra_inj_pre_w = None if _is_post_draft(cand) else (extra_inj or None)
            ckpt._advance_inject_cache_with_delta(
                x_val, extra_inj_pre_w,
                pre_cver=pre_cver_w, pre_n=pre_n_w, pre_last_cid=pre_last_cid_w,
                new_svs=sv_map_w,
            )
            if ev_val_env is not None and sv_v is not None and not was_merged:
                ev_val_env[target_c.name] = sv_v
            if _out_metrics is not None:
                _out_metrics["cum_kl"] = cum_kl
                _out_metrics["cum_tail_kl"] = cum_tail_kl
                if cum_r2 is not None:
                    _out_metrics["cum_r2"] = cum_r2
                if guard_kl_s is not None:
                    _out_metrics["guard_kl"] = guard_kl_s
                if guard_tail_kl_s is not None:
                    _out_metrics["guard_tail_kl"] = guard_tail_kl_s
                if probe_kl_s is not None:
                    _out_metrics["probe_kl"] = probe_kl_s
                _out_metrics["kl_sym_active"] = kl_sym_act
                _out_metrics["kl_zero_active"] = kl_zero_act
                if kl_perm_act is not None:
                    _out_metrics["kl_perm_active"] = kl_perm_act
                _out_metrics["cand_out"] = cand_out
                _out_metrics["committed_name"] = target_c.name
                _out_metrics["committed_circuit"] = target_c
                _out_metrics["was_merged"] = was_merged
            return True, cum_kl, cum_tail_kl, "ok"
        finally:
            if not committed_ok:
                _restore_weight_snapshot_inplace(ckpt.remainder, snap_wd)
                _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, cand.units, touched_wd)
                ckpt._bump_rr_cache()

    ab_zero = _zero_ablate_map(ckpt.remainder, cand.units, T_v, device, dtype)

    cand_out = ckpt.run_hybrid(
        x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
        prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=extra_inj or None,
        extra_post_draft=extra_post or None,
        max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
        max_resume_layer=max_resume_layer,
    ).logits

    # Check cumulative budget FIRST so rejected candidates skip the second `lg_mean` forward pass!
    (
        cum_ok, cum_kl, cum_tail_kl, cum_r2, lse_cand_s,
        guard_kl_s, guard_tail_kl_s, probe_kl_s,
    ) = _eval_cum_and_split_kl(
        ckpt, cand_out, orig_logits_val, pcfg,
        use_hidden_kl=use_hidden_kl, pos_mask_val=pos_mask_val,
        prepared_rem=prepared_rem, orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        k_b=1, cur_cum_kl=cur_cum_kl, cur_cum_tail_kl=cur_cum_tail_kl,
        batch_eff_units=_cand_effective_units(cand),
        probe_base_kl=probe_base_kl, n_probe_val=n_probe_val,
        cur_guard_kl=cur_guard_kl, cur_guard_tail_kl=cur_guard_tail_kl,
        cur_probe_kl=cur_probe_kl,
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
        use_probe_ma_s = (
            probe_base_kl is not None
            and n_probe_val is not None
            and 0 < int(n_probe_val) < int(cand_out.shape[0])
        )
        n_ms = int(n_probe_val) if use_probe_ma_s else int(cand_out.shape[0])
        eff_partial = is_partial_branch or float(cand.subspace_r2) < 0.65
        u_mask_s = None if eff_partial else unit_active_mask_val
        beats_ma, kl_sym, kl_mean = _check_mean_ablate_beat(
            (cand_out[:n_ms] if use_probe_ma_s else cand_out),
            (mean_out[:n_ms] if use_probe_ma_s else mean_out),
            use_hidden_kl=use_hidden_kl,
            prepared_rem=prepared_rem,
            pos_mask_val=(pos_mask_val[:n_ms] if (use_probe_ma_s and pos_mask_val is not None) else pos_mask_val),
            active_mask_val=(active_mask_val[:n_ms] if (use_probe_ma_s and active_mask_val is not None) else active_mask_val),
            hyb_logits_val=(hyb_logits_val[:n_ms] if (use_probe_ma_s and hyb_logits_val is not None) else hyb_logits_val),
            hyb_lse_val=(hyb_lse_val[:n_ms] if (use_probe_ma_s and hyb_lse_val is not None) else hyb_lse_val),
            hyb_ent_val=(hyb_ent_val[:n_ms] if (use_probe_ma_s and hyb_ent_val is not None) else hyb_ent_val),
            hyb_expw_val=(hyb_expw_val[:n_ms] if (use_probe_ma_s and hyb_expw_val is not None) else hyb_expw_val),
            cand_lse=(lse_cand_s[:n_ms] if (use_probe_ma_s and lse_cand_s is not None) else lse_cand_s),
            unit_active_mask_val=(u_mask_s[:n_ms] if (use_probe_ma_s and u_mask_s is not None) else u_mask_s),
            is_partial_branch=eff_partial,
            min_explained=pcfg.min_explained,
        )
        cand.local_kl = round(kl_sym, 6)
        cand.ctrl_kl = round(kl_mean, 6)
        if not beats_ma:
            return False, cur_cum_kl, cum_tail_kl, "mean_ablate"

    pre_cver_s = ckpt._circuits_version
    pre_n_s = len(ckpt.circuits)
    pre_last_cid_s = id(ckpt.circuits[-1]) if ckpt.circuits else 0
    pre_zero_w_s = (
        _snapshot_unit_write_weights(ckpt.remainder, cand.units)
        if (_out_metrics is not None and pcfg.recalibrate_site_bridges and not _is_post_draft(cand))
        else None
    )
    touched = _zero_units_inplace(ckpt.remainder, cand.units)
    ckpt.invalidate_remainder_units(touched_layers=touched)
    _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, cand.units, touched)
    target_c, was_merged = ckpt.commit_circuit(cand, encode_token=encode_token, _update_inject_cache=False)
    sv_map_s = {target_c.name: sv_v} if (sv_v is not None and not was_merged) else None
    extra_inj_pre_s = None if _is_post_draft(cand) else (extra_inj or None)
    ckpt._advance_inject_cache_with_delta(
        x_val, extra_inj_pre_s,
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
        if guard_kl_s is not None:
            _out_metrics["guard_kl"] = guard_kl_s
        if guard_tail_kl_s is not None:
            _out_metrics["guard_tail_kl"] = guard_tail_kl_s
        if probe_kl_s is not None:
            _out_metrics["probe_kl"] = probe_kl_s
        _out_metrics["cand_out"] = cand_out
        _out_metrics["committed_name"] = target_c.name
        _out_metrics["committed_circuit"] = target_c
        _out_metrics["was_merged"] = was_merged
        if pre_zero_w_s is not None:
            _out_metrics["pre_zero_weights"] = pre_zero_w_s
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
        and getattr(ckpt, "_orig_eq_rem", False)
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
