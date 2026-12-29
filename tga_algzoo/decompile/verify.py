"""Unified anti-FM1 verification gate: downstream-metric R^2, subspace patching, permutation control, and MDL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..etaoin import asm
from .discover import compute_router_weights
from .state import DecompileState, kl_and_tail, only_last_active
from .types import (
    CircuitCandidate,
    CommittedCircuit,
    DecompileConfig,
    LiftProposal,
    SiteBridge,
    features_from_sym,
    fit_linear_map,
    normalize_kind,
    r2_multi,
    tensor_to_np,
)


@dataclass
class VerificationReport:
    accepted: bool
    reason: str
    local_r2: float = 0.0
    causal_kl: float = 0.0
    causal_tail_kl: float = 0.0
    ctrl_kl: float = 0.0
    ablate_kl: float = 0.0
    expr_dof: int = 0
    bridge_dof: int = 0
    circuit: CommittedCircuit | None = None
    sv_all: shrdlu.StreamVal | None = None
    delta_actual_all: np.ndarray | None = None


def _compute_cand_site_deltas(
    lst: asm.Listing,
    run: Any,
    cand: CircuitCandidate,
) -> list[tuple[str, np.ndarray]]:
    """Return per-sublayer residual writes `[('attn', d_a)]`, `[('mlp', d_m)]`, or both for joint circuits."""
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    out: list[tuple[str, np.ndarray]] = []
    if cand.ov_channels:
        D = ly.head_dim
        cols = [h * D + c for h, c in cand.ov_channels]
        act = tensor_to_np(l_run["ov"][:, :, cols], np.float64)
        W_o = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in cand.ov_channels], axis=0)
        out.append(("attn", act @ W_o))
    if cand.mlp_units:
        act = tensor_to_np(l_run["mlp"][:, :, cand.mlp_units], np.float64)
        W_o = np.stack([ly.mlp[m, 2].astype(np.float64) for m in cand.mlp_units], axis=0)
        out.append(("mlp", act @ W_o))
    return out


def _compute_cand_delta_all(
    lst: asm.Listing,
    run: Any,
    cand: CircuitCandidate,
) -> np.ndarray:
    sites = _compute_cand_site_deltas(lst, run, cand)
    if not sites:
        return np.zeros((1, 1, lst.d), dtype=np.float64)
    total = sites[0][1].copy()
    for _, d_s in sites[1:]:
        total = total + d_s
    return total


def verify_and_build_circuit(
    state: DecompileState,
    hyb_run_all: Any,
    ref_out_val: torch.Tensor,
    cand: CircuitCandidate,
    prop: LiftProposal,
    x: torch.Tensor,
    vs: int,
    M_sqrt: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    rng: np.random.Generator,
    pos_mask_val: torch.Tensor | None = None,
    reads_ref: torch.Tensor | None = None,
    ref_hidden_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    inj_val_base: dict[tuple[int, str], torch.Tensor] | None = None,
    site_deltas_full: list[tuple[str, np.ndarray]] | None = None,
) -> VerificationReport:
    """Strictly verify a proposed circuit on held-out `x[vs:]` against all 4 anti-FM1 gates:

      1. MDL / DOF compression: `expr_dof + bridge_dof < bank_dof` (strictly enforced).
      2. High local downstream-metric fidelity `R^2_{M_down}` on held-out `x[vs:]`.
      3. Causal subspace patch beating a freedom-matched permuted control on `x[vs:]`.
      4. Cumulative KL / tail-KL budget (with principled intermediate-layer tail relaxation
         only when `R^2_{M_down} >= 0.78` and `ctrl_kl >= 3 * causal_kl`).
    """
    lst = state.remainder
    B, T = int(x.shape[0]), int(x.shape[1])
    x_val = x[vs:]
    val_sl = slice(vs, B)
    is_scalar = state.orig.out == 1
    use_hidden = state.orig.out >= 4096

    # 0. Dynamic router verification (verify held-out router gate fidelity on `x[vs:]`)
    if cand.sublayer == "router":
        expr_dof = shrdlu.expr_dof(prop.expr)
        if cfg.strict_dof and expr_dof >= cand.bank_dof:
            return VerificationReport(False, f"dof({expr_dof}>={cand.bank_dof})", expr_dof=expr_dof)
        sv_all = state.eval_stream_for_batch(prop.expr, x)
        if sv_all is None:
            return VerificationReport(False, "eval_failed")
        r_acc = 0.0
        if 0 <= cand.layer < lst.n_layers:
            ly_r = lst.layers[cand.layer]
            site_nm = None
            rt_vec = None
            u0_low = cand.units[0].lower() if cand.units else ""
            if "attn_router" in u0_low and ly_r.attn_router is not None:
                site_nm, rt_vec = f"L{cand.layer} attn", ly_r.attn_router
            elif "mlp_router" in u0_low and ly_r.mlp_router is not None:
                site_nm, rt_vec = f"L{cand.layer} mlp", ly_r.mlp_router
            if site_nm is not None and rt_vec is not None:
                w_va = compute_router_weights(hyb_run_all, site_nm, rt_vec, b_slice=val_sl)
                if w_va is not None and w_va.shape[0] >= 2:
                    gt_va = w_va[-1] > 0.5
                    pred_va = sv_all.data[vs:].detach().cpu().numpy() > 0.5
                    if gt_va.shape[1] == 1 and pred_va.shape[1] > 1:
                        pred_va = pred_va[:, -1:]
                    if gt_va.shape == pred_va.shape:
                        r_acc = float(np.mean(gt_va == pred_va))
        if r_acc < 0.90:
            return VerificationReport(False, f"router_acc({r_acc:.3f}<0.90)", local_r2=r_acc, expr_dof=expr_dof)
        cc = CommittedCircuit(
            name="_cand",
            kind="bool",
            expr=prop.expr,
            units=list(cand.units),
            dep_units=list(cand.dep_units),
            layer=cand.layer,
            sublayer="router",
            bank=cand.bank,
            domain=2,
            bank_dof=cand.bank_dof,
            expr_dof=expr_dof,
            bridge_dof=0,
            local_r2=r_acc,
            causal_kl=0.0,
            causal_tail_kl=0.0,
            ctrl_kl=0.0,
            bridges=[],
            round_added=state.round_idx,
            notes=prop.notes,
        )
        return VerificationReport(
            True, "ok_router", local_r2=r_acc, expr_dof=expr_dof,
            circuit=cc, sv_all=sv_all,
            delta_actual_all=np.zeros((B, T, lst.d), dtype=np.float32),
        )

    # 1. Evaluate symbolic expression on full batch `x` (train [:vs] for fitting, val [vs:] for gating!)
    sv_all = state.eval_stream_for_batch(prop.expr, x)
    if sv_all is None:
        return VerificationReport(False, "eval_failed")

    if site_deltas_full is None:
        site_deltas_full = _compute_cand_site_deltas(lst, hyb_run_all, cand)
    if not site_deltas_full or site_deltas_full[0][1].shape[0] != B:
        return VerificationReport(False, "delta_shape_mismatch")
    delta_full = site_deltas_full[0][1].copy()
    for _, d_s in site_deltas_full[1:]:
        delta_full = delta_full + d_s
    use_last_only = only_last_active(lst, cand.layer) and delta_full.shape[1] > 1
    site_deltas = [
        (sub_k, d_s[:, -1:] if use_last_only else d_s)
        for sub_k, d_s in site_deltas_full
    ]
    delta_all = delta_full[:, -1:] if use_last_only else delta_full
    Tq = delta_all.shape[1]

    sym_all = sv_all.data.detach().cpu().numpy().astype(np.float64)
    isn_all = sv_all.is_none.detach().cpu().numpy() if sv_all.is_none is not None else None
    if Tq == 1 and sym_all.shape[1] > 1:
        sym_all = sym_all[:, -1:]
        if isn_all is not None:
            isn_all = isn_all[:, -1:]
    if sym_all.shape[:2] != (B, Tq):
        return VerificationReport(False, "sym_shape_mismatch")

    eff_kind = normalize_kind(prop.kind or sv_all.kind)
    eff_dom = prop.domain if prop.domain is not None else sv_all.domain
    feats_all, feat_kind, br_dom = features_from_sym(
        sym_all,
        eff_kind,
        eff_dom,
        isn_all,
        max_one_hot=cfg.max_discrete_table,
        max_features=cfg.max_bridge_features,
        feat_mode=prop.feat_mode,
        embed_table=state.orig.embed,
        is_pos=prop.is_pos,
        fit_slice=vs,
    )
    F_dim = int(feats_all.shape[-1])
    if F_dim == 0 or F_dim > cfg.max_bridge_features:
        return VerificationReport(False, f"bridge_width({F_dim})")

    # 2. Gate 1: Strict MDL / DOF compression (anti-FM1)
    expr_dof = shrdlu.expr_dof(prop.expr)
    if feat_kind == "scalar":
        bridge_dof = max(0, F_dim - 1)
    elif feat_kind == "embed":
        bridge_dof = max(1, min(F_dim, 4))
    elif feat_kind == "clock":
        bridge_dof = 1
    elif feat_kind == "curve":
        bridge_dof = 2
    elif feat_kind == "onehot":
        bridge_dof = max(0, F_dim - 2) if F_dim > 2 else 0
    else:
        bridge_dof = max(0, F_dim - 1)
    if len(site_deltas) > 1:
        bridge_dof += 1
    if cfg.strict_dof and (expr_dof + bridge_dof) >= cand.bank_dof:
        return VerificationReport(
            False, f"dof({expr_dof}+{bridge_dof}>={cand.bank_dof})",
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )

    # 3. Fit linear bridge(s) strictly on TRAIN split `[:vs]`
    X_tr = feats_all[:vs].reshape(-1, F_dim)
    X_va = feats_all[vs:].reshape(-1, F_dim)
    Y_va = delta_all[vs:].reshape(-1, lst.d)
    if float(np.var(X_tr)) < 1e-12:
        return VerificationReport(False, "const_feature")

    fitted_sites: list[tuple[str, np.ndarray, np.ndarray]] = []
    Y_pred_va = np.zeros_like(Y_va)
    for sub_k, d_s in site_deltas:
        Ys_tr = d_s[:vs].reshape(-1, lst.d)
        Ws, bs = fit_linear_map(X_tr, Ys_tr)
        fitted_sites.append((sub_k, Ws, bs))
        Y_pred_va = Y_pred_va + (X_va @ Ws + bs)

    # 4. Gate 2: Held-out local downstream-metric R^2_{M_down} (anti-FM1!)
    local_r2 = r2_multi(Y_va, Y_pred_va, M_sqrt)
    is_sparse_lm = (state.orig.out > cfg.max_discrete_table) and (eff_kind == "bool")
    r2_floor = cfg.min_sparse_r2 if is_sparse_lm else cfg.min_local_r2
    if cand.sublayer == "joint":
        r2_floor = max(r2_floor, 0.80)
    # Soft `attend~` requires a strictly higher local-R^2 bar so vague soft averages cannot pass (anti-FM1)
    if isinstance(prop.expr, list) and prop.expr and prop.expr[0] == "attend~":
        r2_floor = max(r2_floor, 0.85)
    if local_r2 < r2_floor:
        return VerificationReport(
            False, f"local_r2({local_r2:.3f}<{r2_floor:.2f})",
            local_r2=local_r2, expr_dof=expr_dof, bridge_dof=bridge_dof,
        )

    # 5. Gate 3 & 4: Subspace-targeted causal patching vs. freedom-matched permuted control on `x[vs:]`!
    has_n_br = isn_all is not None and bool(np.any(isn_all[:vs]))
    bridges = [
        SiteBridge(
            layer=cand.layer,
            sublayer=sub_k,
            feat_kind=feat_kind,
            domain=br_dom,
            W=Ws.astype(np.float32),
            b=bs.astype(np.float32),
            has_none=has_n_br,
        )
        for sub_k, Ws, bs in fitted_sites
    ]
    cc_tmp = CommittedCircuit(
        name="_cand",
        kind=eff_kind,
        expr=prop.expr,
        units=list(cand.units),
        dep_units=list(cand.dep_units),
        layer=cand.layer,
        sublayer=cand.sublayer,
        bank=cand.bank,
        domain=eff_dom,
        is_pos=prop.is_pos,
        is_pos_clock=prop.is_pos_clock,
        bank_dof=cand.bank_dof,
        expr_dof=expr_dof,
        bridge_dof=bridge_dof,
        local_r2=local_r2,
        bridges=bridges,
        round_added=state.round_idx,
        notes=prop.notes,
        score_expr=prop.score_expr,
    )

    # 5a. Patched run (ablate `cand.units` in `remainder`, inject symbolic bridge `br`)
    run_patch = state.run_hybrid(
        x_val, dev=dev, dt=dt, logits_only=True, return_hidden=use_hidden,
        extra_circuits=[(cc_tmp, sv_all)],
        extra_ablate=cand.units,
        b_slice=val_sl,
        base_inj=inj_val_base,
    )
    out_patch = run_patch.logits
    causal_kl, causal_tail_kl, _ = kl_and_tail(
        ref_out_val, out_patch, is_scalar=is_scalar,
        pos_mask=pos_mask_val, reads_ref=reads_ref,
        ref_hidden_stats=ref_hidden_stats, return_hidden=use_hidden,
    )

    # Compute KL caps early so guaranteed-fail proposals skip the expensive `run_ctrl` pass!
    has_live_downstream = False
    if cand.sublayer == "attn":
        ly_cur = lst.layers[cand.layer]
        if ly_cur.mlp.shape[0] > 0 and float(np.abs(ly_cur.mlp[:, 2]).max()) > cfg.active_eps:
            has_live_downstream = True
    if not has_live_downstream:
        for l2 in range(cand.layer + 1, lst.n_layers):
            ly2 = lst.layers[l2]
            if (ly2.ov.size > 0 and float(np.abs(ly2.ov[:, :, 2]).max()) > cfg.active_eps) or (
                ly2.mlp.shape[0] > 0 and float(np.abs(ly2.mlp[:, 2]).max()) > cfg.active_eps
            ):
                has_live_downstream = True
                break
    is_intermediate = has_live_downstream

    kl_cap = float(cfg.max_cum_kl if cfg.max_cum_kl is not None else cfg.max_causal_kl)
    if is_scalar:
        kl_cap = min(kl_cap, 0.05)
    raw_tail_cap = float(cfg.max_causal_tail_kl) if cfg.max_causal_tail_kl is not None else (5.56 * kl_cap)
    tail_cap = min(raw_tail_cap, 12.0 * kl_cap) if is_scalar else raw_tail_cap

    max_possible_kl = kl_cap
    max_possible_tail = tail_cap
    if not is_scalar and local_r2 >= 0.85 and causal_kl <= 0.5 * kl_cap:
        # Sharp-logit final layers with very low mean KL and high local R^2 can still have 1%-tail
        # spikes from upstream bridge quantization; let `ctrl_kl` verify them before rejecting!
        max_possible_tail = max(max_possible_tail, min(8.0, float(cfg.max_intermediate_tail_kl)))
    if is_intermediate and not is_scalar and local_r2 >= 0.78:
        max_possible_tail = max(max_possible_tail, float(cfg.max_intermediate_tail_kl))
        if local_r2 >= 0.80:
            max_possible_kl = max(kl_cap, min(0.65, max(kl_cap, 3.0 * kl_cap)))

    if causal_kl > max_possible_kl:
        return VerificationReport(
            False, f"kl_early({causal_kl:.3f}>{max_possible_kl:.3f},r2={local_r2:.2f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )
    if causal_tail_kl > max_possible_tail:
        return VerificationReport(
            False, f"tail_kl_early({causal_tail_kl:.2f}>{max_possible_tail:.2f},kl={causal_kl:.3f},r2={local_r2:.2f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )

    # 5b. Freedom-matched permuted control in the EXACT SAME subspace!
    # For batch-invariant / positional streams (e.g. `(step-index)`), permute along `T` using
    # INDEPENDENT permutations on train vs val so invertible one-hot maps cannot un-permute `W`.
    ft_tr = feats_all[:vs]
    tot_fv = float(np.var(ft_tr))
    bm_fv = float(np.var(ft_tr.mean(axis=0, keepdims=True))) if ft_tr.shape[0] > 1 else 0.0
    is_batch_invariant = prop.is_pos or prop.is_pos_clock or (tot_fv > 1e-12 and (bm_fv / tot_fv) >= 0.90)

    if is_batch_invariant and feats_all.shape[1] > 1:
        T_f = feats_all.shape[1]
        perm_t_tr = rng.permutation(T_f)
        if np.array_equal(perm_t_tr, np.arange(T_f)):
            perm_t_tr = np.roll(perm_t_tr, 1)
        perm_t_va = rng.permutation(T_f)
        if np.array_equal(perm_t_va, perm_t_tr):
            perm_t_va = np.roll(perm_t_va, 1)
        X_ctrl_tr = feats_all[:vs, perm_t_tr, :].reshape(-1, F_dim)
        sv_ctrl_data = sv_all.data.clone()
        T_sv = int(sv_ctrl_data.shape[1])
        perm_t_sv = perm_t_va if T_sv == T_f else np.roll(np.arange(T_sv), 1)
        sv_ctrl_data[vs:] = sv_ctrl_data[vs:][:, torch.as_tensor(perm_t_sv, dtype=torch.long)]
        sv_ctrl_none = None
        if sv_all.is_none is not None:
            sv_ctrl_none = sv_all.is_none.clone()
            sv_ctrl_none[vs:] = sv_ctrl_none[vs:][:, torch.as_tensor(perm_t_sv, dtype=torch.long)]
    else:
        perm_tr = rng.permutation(vs)
        if vs > 1 and np.array_equal(perm_tr, np.arange(vs)):
            perm_tr = np.roll(perm_tr, 1)
        n_va = B - vs
        perm_va = rng.permutation(n_va)
        if n_va > 1 and np.array_equal(perm_va, np.arange(n_va)):
            perm_va = np.roll(perm_va, 1)
        X_ctrl_tr = feats_all[:vs][perm_tr].reshape(-1, F_dim)
        sv_ctrl_data = sv_all.data.clone()
        sv_ctrl_data[vs:] = sv_ctrl_data[vs:][torch.as_tensor(perm_va, dtype=torch.long)]
        sv_ctrl_none = None
        if sv_all.is_none is not None:
            sv_ctrl_none = sv_all.is_none.clone()
            sv_ctrl_none[vs:] = sv_ctrl_none[vs:][torch.as_tensor(perm_va, dtype=torch.long)]
    ctrl_bridges = []
    for sub_k, d_s in site_deltas:
        W_c, b_c = fit_linear_map(X_ctrl_tr, d_s[:vs].reshape(-1, lst.d))
        ctrl_bridges.append(SiteBridge(
            layer=cand.layer,
            sublayer=sub_k,
            feat_kind=feat_kind,
            domain=br_dom,
            W=W_c.astype(np.float32),
            b=b_c.astype(np.float32),
            has_none=has_n_br,
        ))
    sv_ctrl = shrdlu.StreamVal(sv_ctrl_data, sv_all.kind, is_none=sv_ctrl_none, domain=sv_all.domain, elem=sv_all.elem)
    cc_ctrl = CommittedCircuit(
        name="_ctrl", kind=eff_kind, expr=prop.expr, units=list(cand.units),
        layer=cand.layer, sublayer=cand.sublayer, bank=cand.bank, is_pos=prop.is_pos, bridges=ctrl_bridges,
    )
    run_ctrl = state.run_hybrid(
        x_val, dev=dev, dt=dt, logits_only=True, return_hidden=use_hidden,
        extra_circuits=[(cc_ctrl, sv_ctrl)],
        extra_ablate=cand.units,
        b_slice=val_sl,
        base_inj=inj_val_base,
    )
    out_ctrl = run_ctrl.logits
    ctrl_kl, _, _ = kl_and_tail(
        ref_out_val, out_ctrl, is_scalar=is_scalar,
        pos_mask=pos_mask_val, reads_ref=reads_ref,
        ref_hidden_stats=ref_hidden_stats, return_hidden=use_hidden,
    )

    # Principled tail-KL relaxation (never relaxes scalar regression `is_scalar`!):
    eff_kl_cap = kl_cap
    eff_tail_cap = tail_cap
    if not is_scalar and local_r2 >= 0.85 and causal_kl <= 0.5 * kl_cap and ctrl_kl >= max(5.0 * causal_kl, 0.50):
        eff_tail_cap = max(eff_tail_cap, min(8.0, float(cfg.max_intermediate_tail_kl)))
    if is_intermediate and not is_scalar and local_r2 >= 0.78 and ctrl_kl >= max(3.0 * causal_kl, 0.20):
        eff_tail_cap = max(eff_tail_cap, float(cfg.max_intermediate_tail_kl))
        if local_r2 >= 0.80 and ctrl_kl >= max(4.0 * causal_kl, 0.50):
            eff_kl_cap = max(kl_cap, min(0.65, 0.25 * ctrl_kl, max(kl_cap, 3.0 * kl_cap)))

    if causal_kl > eff_kl_cap:
        return VerificationReport(
            False, f"kl({causal_kl:.3f}>{eff_kl_cap:.3f},ctrl={ctrl_kl:.3f},r2={local_r2:.2f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl, ctrl_kl=ctrl_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )
    if causal_tail_kl > eff_tail_cap:
        return VerificationReport(
            False, f"tail_kl({causal_tail_kl:.2f}>{eff_tail_cap:.2f},kl={causal_kl:.3f},ctrl={ctrl_kl:.3f},r2={local_r2:.2f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl, ctrl_kl=ctrl_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )
    if max(ctrl_kl, causal_kl) > 1e-3 and causal_kl > (ctrl_kl / max(cfg.min_ctrl_ratio, 1.01)):
        return VerificationReport(
            False, f"ctrl_beat({causal_kl:.3f} vs ctrl={ctrl_kl:.3f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl, ctrl_kl=ctrl_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )
    if ctrl_kl <= 1e-3 and local_r2 < 0.85:
        return VerificationReport(
            False, f"weak_dead_unit(ctrl={ctrl_kl:.4f},r2={local_r2:.2f})",
            local_r2=local_r2, causal_kl=causal_kl, causal_tail_kl=causal_tail_kl, ctrl_kl=ctrl_kl,
            expr_dof=expr_dof, bridge_dof=bridge_dof,
        )

    cc_tmp.causal_kl = causal_kl
    cc_tmp.causal_tail_kl = causal_tail_kl
    cc_tmp.ctrl_kl = ctrl_kl
    return VerificationReport(
        True, "ok",
        local_r2=local_r2,
        causal_kl=causal_kl,
        causal_tail_kl=causal_tail_kl,
        ctrl_kl=ctrl_kl,
        expr_dof=expr_dof,
        bridge_dof=bridge_dof,
        circuit=cc_tmp,
        sv_all=sv_all,
        delta_actual_all=delta_full.astype(np.float32),
    )
