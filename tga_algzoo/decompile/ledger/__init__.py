"""Typed Stream Ledger & v4 core AST/math utilities for the mechanistic decompiler.

Covers:
- `DecompileConfig`, `LedgerStream`, `DecompileResult`, `_KernelInfo`, `_CircuitEntry`
- Pure shrdlu v4 AST & Program builders, subspace-targeted causal patching, and read attribution
- Native v4 `bGDN`, `bTGA`, MLP, composite, and Block AttnRes router Ledger lifters
- Iterative Stage 2A peel-simplify loop (`_lift_ledger_pass`, `_lift_ledger_peel_loop`)
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
from rslens import kl as rslens_kl

from ... import shrdlu
from ...analysis import lens
from ...etaoin import asm, interp
from . import composite
from .bgdn import (
    _try_lift_bgdn_head,
    _try_lift_bgdn_layer_joint,
)
from .btga import (
    _factor_discrete_score_table,
    _factor_btga_head_kernel,
    _lift_btga_ov_groups,
)
from .composite import (
    _corr_flat,
    _fit_lin,
    _r2_m,
    _kth_largest_score_expr,
    lift_composite_btga_kernel,
    lift_composite_mlp_bank,
    analyze_bgdn_operators,
    analyze_bgdn_conv_jacobian,
)
from .local import (
    _lift_local_banks,
    _fold_macros_expr,
    _prune_dead_bindings,
    _extract_final_readout,
    _try_lift_ledger_router,
)
from .types import (
    EPS,
    _collect_refs,
    DecompileConfig,
    LedgerStream,
    DecompileResult,
    _KernelInfo,
    _CircuitEntry,
    _normalize_kind,
    _expr_is_dict,
    _expr_may_be_none,
    _make_program,
    _hole_expr,
    _tok_lit,
    _in_set_expr,
    _target_vec_expr,
    _score_vote_expr,
    _score_copy_expr,
    _score_sum_expr,
    _r2,
    _r2_multi,
    _corr,
    _fit_linear_proj,
    _curved_basis_1d,
    _fit_rank1_curved_proj,
    _select_1d_bridge_on_train,
    _round_clean,
    _features_from_sym,
    _nnz,
    _eval_expr_on_env,
    _shift_array,
    _cluster_by_write_dir,
    _concat_br_objs,
    _slice_br_obj,
    _run_batch_size,
    _slice_br_run,
    _compute_br_router_weights,
    _SubspacePatcher,
    _classify_conv_taps,
    _attribute_vector,
    _attribute_unit_read,
    _build_rep_graph,
    _eval_simple_1d_pred,
    _analyze_1d_curve,
    _analyze_2d_surface,
    _derive_1d_bin_readout,
)


def _lift_ledger_pass(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    cfg: DecompileConfig,
    dt: torch.dtype,
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    t_start: float,
    simp_stats: dict[str, Any] | None,
    router_importance: dict[str, dict[str, Any]] | None = None,
) -> tuple[DecompileResult, dict[str, LedgerStream]]:
    """RelP-guided Typed Stream Ledger + subspace-targeted causal patching pass (v4 Native)."""
    rng = np.random.default_rng(cfg.seed)

    base_run = asm.interpret(lst, x, dtype=dt)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=dt)
    B, T = x.shape
    vs = patcher.val_start
    x_tr = x[:vs]
    d = lst.d
    L = lst.n_layers
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size

    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
    unit_to_ledger: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}

    W_U = lst.reads.astype(np.float64)
    G_U = W_U.T @ W_U
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))

    # --- Stage 1: Initialize Typed Stream Ledger (v4 types!) ---
    ledger: dict[str, LedgerStream] = {}
    bindings: list[tuple[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    if lst.vocab is not None:
        w_tok = base_run.writes["token"].detach().cpu().numpy().astype(np.float32)
        ledger["in"] = LedgerStream(
            name="in", kind="int", expr="in", delta=w_tok,
            sym=x.detach().cpu().numpy().astype(np.float64), domain=lst.vocab, bank=0,
        )
    else:
        w_x = base_run.writes["x"].detach().cpu().numpy().astype(np.float32)
        ledger["x"] = LedgerStream(
            name="x", kind="real", expr="x", delta=w_x,
            sym=x.detach().cpu().numpy().astype(np.float64), bank=0,
        )

    if lst.pos_embed and lst.arch == "btga" and "pos" in base_run.writes:
        w_pos = base_run.writes["pos"].detach().cpu().numpy().astype(np.float32)
        pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
        ledger["pos"] = LedgerStream(
            name="pos", kind="int", expr="pos", delta=w_pos, sym=pos_sym,
            domain=T, is_pos=True, is_pos_clock=True, bank=0,
        )

    w_one = (
        base_run.writes["bias"].detach().cpu().numpy().astype(np.float32)
        if "bias" in base_run.writes
        else np.zeros((B, T, d), dtype=np.float32)
    )
    ledger["one"] = LedgerStream(
        name="one", kind="real", expr=1, delta=w_one, sym=np.ones((B, T), dtype=np.float64), bank=0,
    )

    stream_counter = 0
    counted_units: set[str] = set()
    hole_units_set: set[str] = set()
    counted_head_dof: set[tuple[int, int]] = set()
    total_bank_dof = 0
    scale_temp_items: list[dict[str, Any]] = []
    verified_composites: list[tuple[str, int, str, list[str]]] = []
    superseded_streams: set[str] = set()

    def next_name(prefix: str = "s") -> str:
        nonlocal stream_counter
        nm = f"{prefix}{stream_counter}"
        stream_counter += 1
        return nm

    def current_bindings() -> list[tuple[str, Any]]:
        return [
            (nm, ex) for nm, ex in bindings
            if not ledger[nm].is_hole
            and not ledger[nm].is_feeder
            and nm not in superseded_streams
            and not (isinstance(ex, list) and ex[:1] == ["?"])
        ]

    def build_nr_map_tr(
        r_tensor: torch.Tensor,
        *,
        site_name: str | None = None,
        router: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Build centered `Δ_s / ρ` strictly on `[:vs]`, weighted by actual Block AttnRes bank weights."""
        r_np = r_tensor[:vs].detach().cpu().numpy().astype(np.float64)
        rho = np.sqrt(np.mean(r_np**2, axis=-1, keepdims=True) + EPS)
        nr_tot = r_np / rho
        Tq = r_np.shape[1]

        rw_tr = (
            _compute_br_router_weights(base_run, site_name, router, b_slice=slice(0, vs))
            if (use_br and site_name is not None and router is not None)
            else None
        )
        # Detect static overwrite router (early banks w < 0.01, latest bank w > 0.99)
        dead_banks: set[int] = set()
        if rw_tr is not None and rw_tr.shape[0] >= 2:
            mw = rw_tr.mean(axis=(1, 2))
            if float(mw[-1]) > 0.99:
                for b_i in range(len(mw) - 1):
                    if float(mw[b_i]) < 0.01:
                        dead_banks.add(b_i)

        nr_map: dict[str, np.ndarray] = {}
        # Lever 3b: Consolidate exact same-expression aliases within the same Block AttnRes bank
        # so downstream read attribution doesn't split variance 50/50 across identical streams!
        alias_canon: dict[tuple[int, str], str] = {}
        for nm, st in ledger.items():
            if st.bank in dead_banks or nm in superseded_streams or st.is_feeder:
                continue
            ds = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
            if ds.shape[1] == Tq:
                ds64 = ds.astype(np.float64)
                if rw_tr is not None and 0 <= st.bank < rw_tr.shape[0]:
                    wb = rw_tr[st.bank]
                    if wb.shape[1] > Tq and Tq == 1:
                        wb = wb[:, -1:]
                    ds64 = ds64 * wb[..., None]
                ds_c = ds64 - ds64.mean(axis=(0, 1), keepdims=True)
                nr_s = ds_c / rho
                if not st.is_hole and nm != "one":
                    akey = (st.bank, shrdlu.format_expr(st.expr))
                    if akey in alias_canon and alias_canon[akey] in nr_map:
                        nr_map[alias_canon[akey]] = nr_map[alias_canon[akey]] + nr_s
                        continue
                    alias_canon[akey] = nm
                nr_map[nm] = nr_s
        return nr_map, nr_tot

    def record_accounting(units: list[str], is_hole: bool, bank_dof: int, head_keys: list[tuple[int, int]] | None = None, head_dof: int = 0) -> None:
        nonlocal total_bank_dof
        for u in units:
            counted_units.add(u)
            if is_hole:
                hole_units_set.add(u)
            else:
                hole_units_set.discard(u)
        own_dof = bank_dof - head_dof
        total_bank_dof += max(0, own_dof)
        if head_keys:
            unseen = [hk for hk in head_keys if hk not in counted_head_dof]
            if unseen:
                total_bank_dof += head_dof * len(unseen) // max(1, len(head_keys))
                counted_head_dof.update(unseen)
        elif head_dof:
            total_bank_dof += head_dof

    def promote_or_hole(
        *,
        l: int,
        sublayer: str,
        expr: Any,
        kind: str,
        domain: int | None,
        delta_bank: np.ndarray,
        units: list[str],
        bank_dof: int,
        note: str,
        is_already_hole: bool = False,
        force_name: str | None = None,
        is_pos: bool = False,
        is_pos_clock: bool | None = None,
        head_keys: list[tuple[int, int]] | None = None,
        head_dof: int = 0,
        bgdn_prenorm: dict[str, Any] | None = None,
        is_composite: bool = False,
        unit_write_vecs: dict[str, np.ndarray] | None = None,
        skip_commit_on_hole: bool = False,
    ) -> LedgerStream | None:
        k_norm = _normalize_kind(kind) if kind not in ("hole", "dead", "cleanup") else kind
        l_bank = (1 + (l // K_br)) if (use_br and l >= 0) else 0
        is_pos_clock = bool(is_pos) if is_pos_clock is None else bool(is_pos_clock)
        flat_tr = delta_bank[:vs].reshape(-1, d).astype(np.float64)
        svs = np.linalg.svd(flat_tr - flat_tr.mean(0), compute_uv=False)
        sub_dim = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))
        nm = force_name or next_name()

        if k_norm == "dead":
            provenance.append({
                "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return LedgerStream(
                name=nm, kind="real", expr=0, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, is_hole=False, layer=l, sublayer=sublayer,
                bank=l_bank, notes=note,
            )

        if is_already_hole or k_norm == "hole":
            if skip_commit_on_hole:
                return None
            record_accounting(units, True, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind="real", expr=expr, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(expr),
                subspace_dim=sub_dim, is_hole=True, layer=l, sublayer=sublayer,
                bank=l_bank, notes=note,
            )
            ledger[nm] = st
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
                "expr_dof": st.expr_dof, "dof_ratio": 1.0, "is_hole": True,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return st

        sv = _eval_expr_on_env(lst, expr, x, current_bindings())
        e_dof = shrdlu.expr_dof(_fold_macros_expr(expr) if cfg.fold_macros else expr)
        dof_ok = (not cfg.strict_dof) or (e_dof < max(bank_dof, 1))

        def _check_gate(pr: dict[str, Any], *, allow_composite_scalar: bool = False) -> bool:
            if lst.out == 1:
                if allow_composite_scalar and pr["ctrl_kl"] >= 5.0 * pr["causal_kl"] + 0.25:
                    c_ok = pr["causal_r2"] is not None and pr["causal_kl"] <= cfg.max_causal_kl
                else:
                    c_ok = (
                        pr["causal_r2"] is not None
                        and pr["causal_r2"] >= cfg.min_causal_agree
                        and pr["causal_kl"] <= cfg.max_causal_kl
                    )
            else:
                is_cont_hard_attend = (
                    lst.vocab is None
                    and isinstance(expr, list)
                    and len(expr) >= 2
                    and expr[0] in ("attend", "argmax-of")
                )
                very_strong_causal = (
                    pr["subspace_r2"] >= 0.90
                    and pr["causal_kl"] <= cfg.max_causal_kl
                    and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 0.5
                )
                strong_causal = (
                    (pr["subspace_r2"] >= 0.70 and pr["ctrl_kl"] >= 8.0 * pr["causal_kl"] + 0.25)
                    or (pr["subspace_r2"] >= 0.55 and pr["ctrl_kl"] >= 10.0 * pr["causal_kl"] + 0.5)
                ) and pr["causal_kl"] <= cfg.max_causal_kl
                high_r2_sharp = (
                    (pr["subspace_r2"] >= 0.92 and pr["causal_kl"] <= min(cfg.max_causal_kl, 0.08) and pr["ctrl_kl"] >= 5.0 * pr["causal_kl"] + 0.1)
                    or strong_causal
                )
                if very_strong_causal:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.65 * pr["ctrl_tail_kl"])
                elif is_cont_hard_attend and pr["causal_kl"] <= min(cfg.max_causal_kl, 0.06) and pr["subspace_r2"] >= 0.92:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.6 * pr["ctrl_tail_kl"])
                elif high_r2_sharp:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.5 * pr["ctrl_tail_kl"])
                else:
                    tail_lim = cfg.max_causal_tail_kl
                c_ok = pr["causal_kl"] <= cfg.max_causal_kl and pr["causal_tail_kl"] <= tail_lim
            ctrl_margin = min(0.005, 0.25 * float(pr["mean_kl"]))
            beats_ctrl = pr["ctrl_kl"] > pr["causal_kl"] * 1.5 + ctrl_margin
            r2_ok = pr["subspace_r2"] >= cfg.min_subspace_r2
            return c_ok and beats_ctrl and r2_ok

        passed = False
        patch_res: dict[str, Any] = {
            "subspace_r2": 0.0, "causal_kl": 99.0, "causal_tail_kl": 99.0, "causal_r2": None,
            "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None,
        }
        sym_np = np.zeros(delta_bank.shape[:2], dtype=np.float64)
        is_none_np: np.ndarray | None = None
        Y_feats: np.ndarray | None = None

        if sv is not None and dof_ok:
            sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
            is_none_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
            Tq = delta_bank.shape[1]
            if Tq == 1 and sym_np.shape[1] > 1:
                sym_np = sym_np[:, -1:]
                if is_none_np is not None:
                    is_none_np = is_none_np[:, -1:]
            emb_tab = lst.embed if (k_norm == "int" and lst.vocab is not None and domain == lst.vocab) else None
            Y_feats = _features_from_sym(
                sym_np, k_norm, domain, is_none_np,
                max_one_hot=cfg.max_discrete_table, embed_table=emb_tab,
            )
            if (
                isinstance(expr, list) and len(expr) == 4 and expr[0] == "if"
                and (expr[3] == 0 or expr[3] == 0.0) and k_norm in ("int", "real")
            ):
                sv_p = _eval_expr_on_env(lst, expr[1], x, current_bindings())
                sv_in = _eval_expr_on_env(lst, expr[2], x, current_bindings())
                if sv_p is not None and sv_in is not None:
                    pm = (sv_p.data.detach().cpu().numpy() > 0.5).astype(np.float64)
                    in_s = sv_in.data.detach().cpu().numpy().astype(np.float64)
                    in_n = sv_in.is_none.detach().cpu().numpy() if sv_in.is_none is not None else None
                    if Tq == 1 and pm.shape[1] > 1:
                        pm, in_s = pm[:, -1:], in_s[:, -1:]
                        if in_n is not None:
                            in_n = in_n[:, -1:]
                    if k_norm == "int":
                        Y_feats = pm[..., None] * _features_from_sym(
                            in_s, k_norm, domain, in_n, max_one_hot=cfg.max_discrete_table, embed_table=emb_tab
                        )
                    else:
                        Y_feats = np.stack([pm, pm * in_s], axis=-1)

            is_1d_cont = (Y_feats.shape[-1] == 1) and (k_norm in ("real", "int"))
            allow_curved = is_1d_cont and (bank_dof >= 3 * d + 10)
            patch_res = patcher.verify_bank_patch(
                l, sublayer, delta_bank, Y_feats, rng,
                bgdn_prenorm=bgdn_prenorm,
                allow_curved=allow_curved,
                is_1d_cont=is_1d_cont,
                bank_dof=bank_dof,
            )

            is_dead = (
                patch_res["mean_kl"] < 2e-4
                if lst.out == 1
                else (patch_res["mean_kl"] < 2e-4 and patch_res["mean_tail_kl"] < 2e-3)
            )
            if is_dead:
                provenance.append({
                    "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                    "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                    "layer": l, "sublayer": sublayer, "notes": f"{note} (causally dead)",
                })
                return LedgerStream(
                    name=nm, kind=k_norm, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                    domain=domain, is_none=is_none_np, units=units, bank_dof=bank_dof,
                    is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock, layer=l, sublayer=sublayer,
                    bank=l_bank, notes=f"{note} (causally dead)",
                )

            extra_bridge_dof = int(patch_res.get("bridge_extra_dof", 0))
            bridge_dof_ok = (not cfg.strict_dof) or ((e_dof + extra_bridge_dof) < max(bank_dof, 1))
            passed = bridge_dof_ok and _check_gate(patch_res, allow_composite_scalar=is_composite)

        if passed:
            note_ok = f"{note} (pre-norm)" if patch_res.get("used_prenorm") else (
                f"{note} (curved-3)" if patch_res.get("used_curved") else note
            )
            b_extra_dof = int(patch_res.get("bridge_extra_dof", 0))
            eff_e_dof = e_dof + b_extra_dof
            record_accounting(units, False, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind=k_norm, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                domain=domain, is_none=is_none_np, units=units,
                bank_dof=bank_dof, expr_dof=eff_e_dof,
                causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
                control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
                subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
                is_hole=False, bridge_extra_dof=b_extra_dof, is_pos=is_pos, is_pos_clock=is_pos_clock,
                layer=l, sublayer=sublayer, bank=l_bank, notes=note_ok,
            )
            ledger[nm] = st
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": k_norm, "units": units, "bank_dof": bank_dof,
                "expr_dof": eff_e_dof, "bridge_extra_dof": b_extra_dof,
                "dof_ratio": round(eff_e_dof / max(1, bank_dof), 4),
                "causal_kl": round(patch_res["causal_kl"], 5),
                "causal_tail_kl": round(patch_res["causal_tail_kl"], 5),
                "control_kl": round(patch_res["ctrl_kl"], 5),
                "control_tail_kl": round(patch_res["ctrl_tail_kl"], 5),
                "subspace_r2": round(patch_res["subspace_r2"], 4),
                "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_ok,
            })
            if is_composite and l >= 1:
                verified_composites.append((nm, l, sublayer, list(units)))
            return st

        # Move 1a: Coupled multi-site patching, strictly restricted (P0-1):
        # - NEVER bundle unexplained earlier-layer holes (`st.layer < l`) into a final-layer `"output"`
        #   patch (where ZERO model layers execute downstream!).
        # - Allow ONLY (a) same-layer coupled sublayers (`l attn + l mlp`), OR (b) intermediate-layer
        #   patches (`next_sub != "output"`) where at least one downstream sublayer/layer executes!
        if is_composite and l >= 1 and sv is not None and Y_feats is not None:
            _next_l_m, next_sub_m, _ = patcher._next_site_after(l, sublayer)
            cur_ord = (l, 0 if sublayer == "attn" else 1)
            if next_sub_m == "output":
                all_up_holes = [
                    st_h for st_h in ledger.values()
                    if st_h.is_hole and not st_h.is_feeder
                    and st_h.layer == l and st_h.name not in superseded_streams
                    and (st_h.layer, 0 if st_h.sublayer == "attn" else 1) < cur_ord
                ]
            else:
                all_up_holes = [
                    st_h for st_h in ledger.values()
                    if st_h.is_hole and not st_h.is_feeder
                    and st_h.layer >= 0 and st_h.name not in superseded_streams
                    and (st_h.layer, 0 if st_h.sublayer == "attn" else 1) < cur_ord
                ]
            if all_up_holes:
                # Candidate feeder sets: (1) RelP-connected upstream holes if available, (2) same-layer/same-bank holes
                relp_up_names: set[str] = set()
                frontier = [str(u).rstrip("+-") for u in units]
                seen_u = set(frontier)
                while frontier:
                    u_cur = frontier.pop()
                    for e_in in in_edges_by_target.get(u_cur, ()):
                        src_u = str(e_in.get("source", "")).rstrip("+-")
                        src_nm = unit_to_ledger.get(src_u, "")
                        if src_nm and src_nm in ledger and ledger[src_nm].is_hole and not ledger[src_nm].is_feeder:
                            relp_up_names.add(src_nm)
                            if src_u not in seen_u:
                                seen_u.add(src_u)
                                frontier.append(src_u)
                relp_holes = [st_h for st_h in all_up_holes if st_h.name in relp_up_names]
                same_bank_holes = [st_h for st_h in all_up_holes if st_h.bank == l_bank]
                same_layer_holes = [st_h for st_h in same_bank_holes if st_h.layer == l]
                cand_sets: list[list[LedgerStream]] = []
                seen_keys: set[tuple[str, ...]] = set()
                for fs in (relp_holes, same_layer_holes, same_bank_holes, all_up_holes):
                    if not fs:
                        continue
                    fk = tuple(st_h.name for st_h in fs)
                    if fk not in seen_keys:
                        seen_keys.add(fk)
                        cand_sets.append(fs)

                # Rank candidate feeder sets strictly on train `[:vs]` by internal CV R² in `W_Uc` (zero val peek!)
                if len(cand_sets) > 1 and vs >= 4:
                    half_f = max(1, vs // 2)
                    Tq_f = delta_bank.shape[1]
                    Yf_tr = Y_feats[:vs, -1:] if (Tq_f == 1 and Y_feats.shape[1] > 1) else Y_feats[:vs]
                    Xf0 = Yf_tr[:half_f].reshape(-1, Yf_tr.shape[-1]).astype(np.float64)
                    Xf1 = Yf_tr[half_f:].reshape(-1, Yf_tr.shape[-1]).astype(np.float64)
                    W_Uc_f = (W_U - W_U.mean(axis=0, keepdims=True)) if lst.out >= 2 else None

                    def _score_fset_tr(fs: list[LedgerStream]) -> float:
                        dc = delta_bank[:vs].astype(np.float64).copy()
                        for st_h in fs:
                            if st_h.bank == l_bank or (not use_br):
                                dh = st_h.delta[:vs, -1:] if (Tq_f == 1 and st_h.delta.shape[1] > 1) else st_h.delta[:vs]
                                if dh.shape == dc.shape:
                                    dc = dc + dh.astype(np.float64)
                        y0, y1 = dc[:half_f].reshape(-1, d), dc[half_f:].reshape(-1, d)
                        yh1, _ = _fit_linear_proj(Xf0, y0, Xf1)
                        sc = _r2_multi(y1, yh1)
                        if W_Uc_f is not None and l == L - 1:
                            sc = max(sc, _r2_multi(y1 @ W_Uc_f.T, yh1 @ W_Uc_f.T))
                        return sc

                    cand_sets.sort(key=_score_fset_tr, reverse=True)
                # P2-2: Strictly pick top-1 candidate feeder set by train-only score (zero 2-way val selection!)
                feeder_sets = cand_sets[:1]

                for coupled_holes in feeder_sets:
                    total_coupled_dof = bank_dof + sum(st_h.bank_dof for st_h in coupled_holes)
                    is_1d_c = (Y_feats.shape[-1] == 1) and (k_norm in ("real", "int"))
                    allow_curv_c = is_1d_c and (total_coupled_dof >= 3 * d + 10)
                    sites_deltas = [
                        (st_h.layer, st_h.sublayer, st_h.bank, st_h.delta) for st_h in coupled_holes
                    ] + [(l, sublayer, l_bank, delta_bank)]
                    pr_joint = patcher.verify_multi_site_patch(
                        sites_deltas, Y_feats, rng,
                        allow_curved=allow_curv_c, is_1d_cont=is_1d_c, bank_dof=total_coupled_dof,
                    )
                    j_extra_dof = int(pr_joint.get("bridge_extra_dof", 0))
                    j_dof_ok = (not cfg.strict_dof) or ((e_dof + j_extra_dof) < max(total_coupled_dof, 1))
                    if j_dof_ok and _check_gate(pr_joint, allow_composite_scalar=True):
                        # Build combined same-bank residual write so downstream readout sees the true net write
                        Tq_c = delta_bank.shape[1]
                        delta_coupled = delta_bank.astype(np.float64).copy()
                        for st_h in coupled_holes:
                            if st_h.bank == l_bank or (not use_br):
                                dh = st_h.delta[:, -1:] if (Tq_c == 1 and st_h.delta.shape[1] > 1) else st_h.delta
                                if dh.shape == delta_coupled.shape:
                                    delta_coupled = delta_coupled + dh.astype(np.float64)
                        note_j = f"{note} (coupled +{len(coupled_holes)} holes)"
                        if pr_joint.get("used_curved"):
                            note_j += " (curved-3)"
                        eff_j_dof = e_dof + j_extra_dof
                        record_accounting(units, False, bank_dof, head_keys, head_dof)
                        for st_h in coupled_holes:
                            # P0-2: NEVER set `st_h.is_hole = False` while `st_h.expr` is `(? ...)`!
                            st_h.is_feeder = True
                            superseded_streams.add(st_h.name)
                            for pv_h in provenance:
                                if pv_h.get("name") == st_h.name and pv_h.get("is_hole"):
                                    pv_h["is_hole"] = False
                                    pv_h["kind"] = "feeder"
                                    pv_h["composite_feeder_for"] = nm
                                    # P2-4: Avoid double-counting `bank_dof` in provenance (consumer records `total_coupled_dof`)
                                    pv_h["original_bank_dof"] = pv_h.get("bank_dof", 0)
                                    pv_h["bank_dof"] = 0
                                    pv_h["dof_ratio"] = 0.0
                                    pv_h["notes"] = f"{pv_h.get('notes', '')} [coupled feeder for {nm}]"
                                    break
                        hole_units_set.clear()
                        hole_units_set.update(
                            u for pv in provenance if pv.get("is_hole") for u in pv.get("units", ())
                        )
                        st = LedgerStream(
                            name=nm, kind=k_norm, expr=expr, delta=delta_coupled.astype(np.float32), sym=sym_np,
                            domain=domain, is_none=is_none_np, units=units,
                            bank_dof=total_coupled_dof, expr_dof=eff_j_dof,
                            causal_kl=pr_joint["causal_kl"], causal_tail_kl=pr_joint["causal_tail_kl"],
                            control_kl=pr_joint["ctrl_kl"], control_tail_kl=pr_joint["ctrl_tail_kl"],
                            subspace_r2=pr_joint["subspace_r2"], subspace_dim=sub_dim,
                            is_hole=False, bridge_extra_dof=j_extra_dof, is_pos=is_pos, is_pos_clock=is_pos_clock,
                            layer=l, sublayer=sublayer, bank=l_bank, notes=note_j,
                        )
                        ledger[nm] = st
                        bindings.append((nm, expr))
                        for u_nm in units:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm
                        provenance.append({
                            "name": nm, "kind": k_norm, "units": units, "bank_dof": total_coupled_dof,
                            "expr_dof": eff_j_dof, "bridge_extra_dof": j_extra_dof,
                            "dof_ratio": round(eff_j_dof / max(1, total_coupled_dof), 4),
                            "causal_kl": round(pr_joint["causal_kl"], 5),
                            "causal_tail_kl": round(pr_joint["causal_tail_kl"], 5),
                            "control_kl": round(pr_joint["ctrl_kl"], 5),
                            "control_tail_kl": round(pr_joint["ctrl_tail_kl"], 5),
                            "subspace_r2": round(pr_joint["subspace_r2"], 4),
                            "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_j,
                        })
                        return st

        # Lever 3a: Sub-subspace peeling (`delta_bank = delta_proj + delta_perp`) when a multi-dim
        # bank failed whole-bank patching because of an orthogonal nuisance component!
        if sv is not None and dof_ok and Y_feats is not None and sub_dim >= 2:
            F_dim = Y_feats.shape[-1]
            X_tr_p = Y_feats[:vs].reshape(-1, F_dim).astype(np.float64)
            Y_tr_p = delta_bank[:vs].reshape(-1, d).astype(np.float64)
            Yh_tr_p, _ = _fit_linear_proj(X_tr_p, Y_tr_p, X_tr_p)
            Yh_c = Yh_tr_p - Yh_tr_p.mean(axis=0, keepdims=True)
            _, sv_p, Vt_p = np.linalg.svd(Yh_c, full_matrices=False)
            r_sym = int(np.sum(sv_p > 0.05 * max(float(sv_p[0]), 1e-12))) if sv_p.size else 0
            if 1 <= r_sym < sub_dim:
                U_sym = Vt_p[:r_sym]  # [r_sym, d] orthonormal basis fit strictly on `[:vs]`
                mu_tr_p = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
                d_centered = delta_bank.astype(np.float64) - mu_tr_p
                delta_proj = ((d_centered @ U_sym.T) @ U_sym) + mu_tr_p
                delta_perp = delta_bank.astype(np.float64) - delta_proj
                v_tot_p = float(np.var(delta_bank[:vs])) + 1e-12
                v_proj_p = float(np.var(delta_proj[:vs])) / v_tot_p
                if 0.30 <= v_proj_p <= 0.97:
                    pr_proj = patcher.verify_bank_patch(l, sublayer, delta_proj, Y_feats, rng)
                    is_dead_proj = (
                        pr_proj["mean_kl"] < 2e-4
                        if lst.out == 1
                        else (pr_proj["mean_kl"] < 2e-4 and pr_proj["mean_tail_kl"] < 2e-3)
                    )
                    if (not is_dead_proj) and _check_gate(pr_proj, allow_composite_scalar=True):
                        # Honest unit split: only credit a unit exclusively to `s_sym` if >= 70% of its write
                        # energy lies in `U_sym`. If `res_units` would be empty while `delta_perp` is non-trivial,
                        # retain units with `pe < 0.95` on `s_res` so active orthogonal holes are NEVER hidden!
                        sym_units: list[str] = []
                        res_units: list[str] = []
                        unit_pe: dict[str, float] = {}
                        for u_nm in units:
                            wv = None if unit_write_vecs is None else unit_write_vecs.get(u_nm)
                            pe = 0.0
                            if wv is not None:
                                wn2 = float(np.dot(wv, wv))
                                if wn2 > 1e-12:
                                    pe = float(np.sum((U_sym @ wv) ** 2)) / wn2
                            unit_pe[u_nm] = pe
                            if pe >= 0.70:
                                sym_units.append(u_nm)
                            else:
                                res_units.append(u_nm)
                        if not res_units:
                            # Keep every unit with < 95% energy in U_sym (or all units if superposed) on the hole!
                            res_units = [u_nm for u_nm in units if unit_pe.get(u_nm, 0.0) < 0.95] or list(units)
                            sym_units = [u_nm for u_nm in units if u_nm not in set(res_units)]
                        # Exact non-duplicating DOF split (`sym_dof + res_dof == own_dof`, head_dof counted once!)
                        own_dof_tot = max(0, bank_dof - head_dof)
                        sym_frac = len(sym_units) / max(1, len(units))
                        sym_own = int(round(own_dof_tot * sym_frac))
                        res_own = own_dof_tot - sym_own
                        if sym_units:
                            record_accounting(sym_units, False, sym_own + head_dof, head_keys, head_dof)
                        if res_units:
                            record_accounting(res_units, True, res_own + (0 if sym_units else head_dof), head_keys, 0 if sym_units else head_dof)
                        sym_prov_dof = sym_own + (head_dof if sym_units else 0)
                        res_prov_dof = res_own + (0 if sym_units else head_dof)
                        note_peel = f"{note} (subspace peel {v_proj_p:.0%})"
                        st_sym = LedgerStream(
                            name=nm, kind=k_norm, expr=expr, delta=delta_proj.astype(np.float32), sym=sym_np,
                            domain=domain, is_none=is_none_np, units=sym_units,
                            bank_dof=sym_prov_dof, expr_dof=e_dof,
                            causal_kl=pr_proj["causal_kl"], causal_tail_kl=pr_proj["causal_tail_kl"],
                            control_kl=pr_proj["ctrl_kl"], control_tail_kl=pr_proj["ctrl_tail_kl"],
                            subspace_r2=pr_proj["subspace_r2"], subspace_dim=r_sym,
                            is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock,
                            layer=l, sublayer=sublayer, bank=l_bank, notes=note_peel,
                        )
                        ledger[nm] = st_sym
                        bindings.append((nm, expr))
                        for u_nm in sym_units:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm
                        provenance.append({
                            "name": nm, "kind": k_norm, "units": sym_units, "bank_dof": sym_prov_dof,
                            "expr_dof": e_dof, "dof_ratio": round(e_dof / max(1, sym_prov_dof), 4),
                            "causal_kl": round(pr_proj["causal_kl"], 5),
                            "causal_tail_kl": round(pr_proj["causal_tail_kl"], 5),
                            "control_kl": round(pr_proj["ctrl_kl"], 5),
                            "control_tail_kl": round(pr_proj["ctrl_tail_kl"], 5),
                            "subspace_r2": round(pr_proj["subspace_r2"], 4),
                            "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_peel,
                        })
                        # Companion orthogonal residual hole stream `s_res`
                        nm_res = next_name()
                        refs_r: set[str] = set()
                        _collect_refs(expr, refs_r)
                        in_names_r = sorted(r for r in refs_r if r in ledger and r != "one")
                        rem_dim = max(1, sub_dim - r_sym)
                        hole_res_ex = _hole_expr(in_names_r, "real" if rem_dim <= 1 else ["vec", rem_dim])
                        st_res = LedgerStream(
                            name=nm_res, kind="real", expr=hole_res_ex, delta=delta_perp.astype(np.float32),
                            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                            units=res_units, bank_dof=res_prov_dof, expr_dof=shrdlu.expr_dof(hole_res_ex),
                            subspace_dim=rem_dim, is_hole=True, layer=l, sublayer=sublayer,
                            bank=l_bank, notes=f"orthogonal residual of {nm} ({1.0 - v_proj_p:.0%})",
                        )
                        ledger[nm_res] = st_res
                        bindings.append((nm_res, hole_res_ex))
                        for u_nm in res_units:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm_res
                        provenance.append({
                            "name": nm_res, "kind": "hole", "units": res_units, "bank_dof": res_prov_dof,
                            "expr_dof": st_res.expr_dof, "dof_ratio": 1.0,
                            "is_hole": True, "layer": l, "sublayer": sublayer, "notes": st_res.notes,
                        })
                        return st_sym

        if skip_commit_on_hole:
            return None

        record_accounting(units, True, bank_dof, head_keys, head_dof)
        refs: set[str] = set()
        _collect_refs(expr, refs)
        in_names = sorted(r for r in refs if r in ledger and r != "one")
        htype: Any = "real" if sub_dim <= 1 else ["vec", max(1, sub_dim)]
        hole_ex = _hole_expr(in_names, htype)
        reason = "dof" if not dof_ok else f"gate(kl={patch_res['causal_kl']:.3f},tail={patch_res['causal_tail_kl']:.3f},ctrl_kl={patch_res['ctrl_kl']:.3f},r2={patch_res['subspace_r2']:.2f})"
        st = LedgerStream(
            name=nm, kind="real", expr=hole_ex, delta=delta_bank.astype(np.float32),
            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
            units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(hole_ex),
            causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
            control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
            subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
            is_hole=True, layer=l, sublayer=sublayer, bank=l_bank, notes=f"{note} -> HOLE ({reason})",
        )
        ledger[nm] = st
        bindings.append((nm, hole_ex))
        for u_nm in units:
            unit_to_ledger[str(u_nm).rstrip("+-")] = nm
        provenance.append({
            "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
            "expr_dof": st.expr_dof, "dof_ratio": 1.0,
            "causal_kl": round(patch_res["causal_kl"], 5),
            "causal_tail_kl": round(patch_res["causal_tail_kl"], 5),
            "control_kl": round(patch_res["ctrl_kl"], 5),
            "control_tail_kl": round(patch_res["ctrl_tail_kl"], 5),
            "subspace_r2": round(patch_res["subspace_r2"], 4),
            "is_hole": True, "layer": l, "sublayer": sublayer, "notes": st.notes,
        })
        return st

    l0_attn_mats: list[np.ndarray] = []
    layer_attn_mats: dict[int, np.ndarray] = {}
    for l_idx in range(L):
        if lst.layers[l_idx].mixer == "btga" and "A" in base_run.layers[l_idx]:
            A_l_np = base_run.layers[l_idx]["A"][:vs].detach().cpu().numpy().astype(np.float64)
            layer_attn_mats[l_idx] = A_l_np
            if l_idx == 0:
                l0_attn_mats.append(A_l_np)
    l0_bgdn_max_alpha = 0.0
    if L >= 1 and lst.layers[0].mixer == "bgdn" and "alpha" in base_run.layers[0]:
        a0_np = base_run.layers[0]["alpha"][:vs].detach().cpu().numpy().astype(np.float64)
        l0_bgdn_max_alpha = max(
            (float(np.median(a0_np[:, :, h_i])) for h_i in range(a0_np.shape[2]) if lst.layers[0].ov[h_i, :, 2].any()),
            default=0.0,
        )

    # --- Walk Layers 0 .. L-1 ---
    for l, ly in enumerate(lst.layers):
        l_cache = base_run.layers[l]
        r_attn = base_run.resid[f"L{l} attn"]

        # Dynamic Block AttnRes attn_router check
        if use_br and ly.attn_router is not None:
            rt_res = _try_lift_ledger_router(
                lst, base_run, f"L{l} attn", l, ly.attn_router, ledger, vs,
                None if router_importance is None else router_importance.get(f"L{l} attn_router"),
            )
            if rt_res is not None:
                rt_ex, rt_k, rt_dom, rt_delta, rt_note = rt_res
                sv_rt = _eval_expr_on_env(lst, rt_ex, x, current_bindings())
                if sv_rt is not None:
                    rt_nm = next_name("rt")
                    ledger[rt_nm] = LedgerStream(
                        name=rt_nm, kind=rt_k, expr=rt_ex, delta=rt_delta.astype(np.float32),
                        sym=sv_rt.data.detach().cpu().numpy().astype(np.float64),
                        domain=rt_dom, units=[f"L{l} attn_router"],
                        bank_dof=_nnz(ly.attn_router[0], cfg.active_eps) + len(ly.attn_router[1]),
                        expr_dof=shrdlu.expr_dof(rt_ex),
                        layer=l, sublayer="attn_router", bank=(1 + l // K_br), notes=rt_note,
                    )
                    bindings.append((rt_nm, rt_ex))

        nr_map_a, nr_tot_a = build_nr_map_tr(r_attn, site_name=f"L{l} attn", router=ly.attn_router)
        ejected_ov: list[tuple[int, int]] = []
        H_l, D = ly.heads, ly.head_dim

        # === Attention / bGDN sublayer ===
        if ly.mixer == "btga":
            head_kernels: dict[int, _KernelInfo] = {}
            for h in range(H_l):
                if ly.ov[h, :, 2].any():
                    head_kernels[h] = _factor_btga_head_kernel(
                        lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, vs, cfg,
                        in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
                    )
            ov_banks, ejected_ov = _lift_btga_ov_groups(
                lst, l, ly, l_cache, head_kernels, ledger, nr_map_a, nr_tot_a, vs, cfg,
                in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger, x_tr=x_tr,
            )
            ov_all = l_cache["ov"].detach().cpu().numpy().astype(np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            for bk in ov_banks:
                ulist = bk["ov_units"]
                u_flat = [h * D + c for h, c in ulist]
                delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                ov_u_names = [f"L{l} OV {h}.{c}" for h, c in ulist]
                ov_wvecs = {f"L{l} OV {h}.{c}": ly.ov[h, c, 2].astype(np.float64) for h, c in ulist}
                ov_dof = sum(
                    _nnz(ly.ov[h, c, 0], cfg.active_eps)
                    + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                    + _nnz(ly.ov[h, c, 2], cfg.active_eps)
                    for h, c in ulist
                )
                bank_heads = sorted({h for h, _ in ulist})
                qk_u_names = [u for h in bank_heads for u in head_kernels[h].units]
                qk_dof = sum(head_kernels[h].bank_dof for h in bank_heads)
                st_ov = promote_or_hole(
                    l=l, sublayer="attn",
                    expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                    delta_bank=delta_b, units=qk_u_names + ov_u_names,
                    bank_dof=qk_dof + ov_dof, note=bk["note"],
                    is_already_hole=(bk["kind"] == "hole"),
                    is_pos=bool(bk.get("is_pos", False)),
                    is_pos_clock=bool(bk.get("is_pos_clock", False)),
                    head_keys=[(l, h) for h in bank_heads], head_dof=qk_dof,
                    is_composite=bool(bk.get("is_composite", False)),
                    unit_write_vecs=ov_wvecs,
                    skip_commit_on_hole=(l == L - 1 and l >= 1 and not bk.get("is_composite", False)),
                )
                if st_ov is None and l == L - 1 and l >= 1:
                    # Final-layer bTGA bank failed direct lift: test compositional lift before committing hole.
                    # P0-1: Only pass cross-layer hole sum when L-1 MLP genuinely executes downstream (`lst.mlp_dim > 0`).
                    l_bank_a = (1 + (l // K_br)) if use_br else 0
                    Tq_a = delta_b.shape[1]
                    acc_ha: np.ndarray | None = None
                    if lst.mlp_dim > 0:
                        for st_h in ledger.values():
                            if (
                                st_h.is_hole and not st_h.is_feeder and st_h.layer >= 0 and st_h.name not in superseded_streams
                                and ((not use_br) or st_h.bank == l_bank_a)
                            ):
                                dh_a = st_h.delta[:vs, -1:] if (Tq_a == 1 and st_h.delta.shape[1] > 1) else st_h.delta[:vs]
                                if dh_a.shape == (vs, Tq_a, d):
                                    acc_ha = dh_a.astype(np.float64) if acc_ha is None else (acc_ha + dh_a.astype(np.float64))
                    dc_a = (delta_b[:vs] + acc_ha) if acc_ha is not None else None
                    comp_a = composite.lift_composite_mlp_bank(
                        lst, delta_b[:vs], W_U, ledger, vs, cfg.max_discrete_table,
                        delta_coupled_tr=dc_a, l0_attn_mats=l0_attn_mats,
                        layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
                    )
                    if comp_a is not None:
                        ex_ca, k_ca, dom_ca, nt_ca = comp_a
                        st_ov = promote_or_hole(
                            l=l, sublayer="attn", expr=ex_ca, kind=k_ca, domain=dom_ca,
                            delta_bank=delta_b, units=qk_u_names + ov_u_names,
                            bank_dof=qk_dof + ov_dof, note=nt_ca.replace("composite L1", f"composite L{l} attn"),
                            is_already_hole=False, head_keys=[(l, h) for h in bank_heads],
                            head_dof=qk_dof, is_composite=True, unit_write_vecs=ov_wvecs,
                        )
                    else:
                        # P1-7: Never re-run `verify_bank_patch` on a failed `skip_commit_on_hole` fallback!
                        refs_fb: set[str] = set()
                        _collect_refs(bk["expr"], refs_fb)
                        in_fb = sorted(r for r in refs_fb if r in ledger and r != "one")
                        hole_ex_fb = bk["expr"] if bk["kind"] == "hole" else _hole_expr(in_fb, "real")
                        promote_or_hole(
                            l=l, sublayer="attn",
                            expr=hole_ex_fb, kind="hole", domain=None,
                            delta_bank=delta_b, units=qk_u_names + ov_u_names,
                            bank_dof=qk_dof + ov_dof, note=f"{bk['note']} -> HOLE",
                            is_already_hole=True,
                            head_keys=[(l, h) for h in bank_heads], head_dof=qk_dof,
                            is_composite=False, unit_write_vecs=ov_wvecs,
                        )

            if ejected_ov:
                nr_q_a = nr_tot_a[:, -1:] if (ov_all.shape[1] == 1 and nr_tot_a.shape[1] > 1) else nr_tot_a
                nr_q_map_a = {
                    k: (v[:, -1:] if (ov_all.shape[1] == 1 and v.shape[1] > 1) else v)
                    for k, v in nr_map_a.items()
                }
                ej_items = []
                for h, c in ejected_ov:
                    g_at = _attribute_unit_read(
                        f"L{l} OV {h}.{c}", ("gate",), ly.ov[h, c, 0], nr_q_map_a, nr_q_a,
                        in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                    )
                    ej_items.append({
                        "unit": f"L{l} OV {h}.{c}",
                        "reads": tuple(sorted({s for s, _ in g_at})),
                        "wd": ly.ov[h, c, 2].astype(np.float64),
                        "write": ov_all[:, :, h * D + c, None] * ly.ov[h, c, 2].astype(np.float64),
                        "dof": _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 2], cfg.active_eps),
                        "check_null_temp": False,
                    })
                ej_banks, _ = _lift_local_banks(
                    lst, l, ly, l_cache, ej_items, ledger, W_U, G_U, wu_rms_col,
                    is_final_layer=(l == L - 1 and lst.mlp_dim == 0), vs=vs, cfg=cfg,
                )
                for bk in ej_banks:
                    promote_or_hole(
                        l=l, sublayer="attn", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                        delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                        note=f"ejected-ov: {bk['note']}", is_already_hole=(bk["kind"] == "hole"),
                    )
        else:  # bgdn
            ov_all = l_cache["ov"].detach().cpu().numpy().astype(np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            out_raw_cache = l_cache.get("out_raw")
            r_attn_np_full = r_attn.detach().cpu().numpy().astype(np.float64)
            Tq_g = ov_all.shape[1]
            r_q_full = r_attn_np_full[:, -1:] if (Tq_g == 1 and r_attn_np_full.shape[1] > 1) else r_attn_np_full
            nr_q_full = r_q_full / np.sqrt(np.mean(r_q_full ** 2, axis=-1, keepdims=True) + EPS)
            bgdn_hole_heads: list[dict[str, Any]] = []
            bgdn_fallback_calls: list[dict[str, Any]] = []
            for h in range(H_l):
                active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
                if not active_ov:
                    continue
                cands = _try_lift_bgdn_head(
                    lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, x_tr, vs, cfg,
                    in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
                    r_in_tr=r_attn[:vs],
                )
                h_ctrl_dof = (
                    _nnz(ly.q[h], cfg.active_eps) + _nnz(ly.k[h], cfg.active_eps)
                    + _nnz(ly.B[h], cfg.active_eps) + _nnz(ly.a_read[h], cfg.active_eps)
                    + _nnz(ly.b_read[h], cfg.active_eps) + 2
                    + _nnz(ly.q_conv[h], cfg.active_eps) + _nnz(ly.k_conv[h], cfg.active_eps)
                )
                h_ctrl_units = (
                    [f"L{l} Q {h}.{c}" for c in range(D) if np.linalg.norm(ly.q[h, c]) > cfg.active_eps]
                    + [f"L{l} K {h}.{c}" for c in range(D) if np.linalg.norm(ly.k[h, c]) > cfg.active_eps]
                    + [f"L{l} ALPHA {h}", f"L{l} BETA {h}"]
                )
                out_raw_full_h = (
                    out_raw_cache[:, :, h].detach().cpu().numpy().astype(np.float64)
                    if out_raw_cache is not None
                    else None
                )
                claimed: set[int] = set()
                lifted_cols_h: set[int] = set()
                for ex, kind, dom, cols, note, is_p in cands:
                    claimed.update(cols)
                    u_flat = [h * D + c for c in cols]
                    delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                    ov_dof = sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in cols
                    )
                    u_names = h_ctrl_units + [f"L{l} OV {h}.{c}" for c in cols]
                    ov_wvecs_g = {f"L{l} OV {h}.{c}": ly.ov[h, c, 2].astype(np.float64) for c in cols}
                    prenorm_info = None
                    if out_raw_full_h is not None and cols:
                        Wg_c = ly.ov[h, cols, 0].astype(np.float64)
                        g_act_c = 1.0 / (1.0 + np.exp(-np.clip(nr_q_full @ Wg_c.T, -40.0, 40.0)))
                        prenorm_info = {
                            "out_raw_h": out_raw_full_h,
                            "cols": list(cols),
                            "g_act": g_act_c,
                            "Wo_cols": ly.ov[h, cols, 2].astype(np.float64),
                        }
                    # NEVER bind `"pos"` on NoPE models! Use `"step"` for `(step-index)`.
                    fname = "step" if (is_p and "step" not in ledger and not (lst.pos_embed and lst.arch == "btga")) else None
                    st_c = promote_or_hole(
                        l=l, sublayer="attn", expr=ex, kind=kind, domain=dom,
                        delta_bank=delta_b, units=u_names, bank_dof=h_ctrl_dof + ov_dof,
                        note=note, force_name=fname, is_pos=is_p, head_keys=[(l, h)], head_dof=h_ctrl_dof,
                        bgdn_prenorm=prenorm_info, unit_write_vecs=ov_wvecs_g,
                        skip_commit_on_hole=(H_l >= 2),
                    )
                    if st_c is not None and not st_c.is_hole:
                        lifted_cols_h.update(cols)
                    elif st_c is None:
                        # P1-7: Already failed Stage 4; commit directly as an honest hole without re-running verify_bank_patch!
                        refs_gf: set[str] = set()
                        _collect_refs(ex, refs_gf)
                        in_gf = sorted(r for r in refs_gf if r in ledger and r != "one")
                        bgdn_fallback_calls.append({
                            "expr": _hole_expr(in_gf, "real"), "kind": "hole", "domain": None,
                            "delta_bank": delta_b,
                            "units": u_names, "bank_dof": h_ctrl_dof + ov_dof, "note": f"{note} -> HOLE",
                            "force_name": None, "is_pos": False, "head_keys": [(l, h)],
                            "head_dof": h_ctrl_dof, "bgdn_prenorm": None,
                            "unit_write_vecs": ov_wvecs_g, "is_already_hole": True,
                        })
                rem = [c for c in active_ov if c not in claimed]
                if rem:
                    u_flat = [h * D + c for c in rem]
                    delta_rem = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                    in_s: set[str] = set()
                    for c in rem:
                        for sn, _ in _attribute_vector(ly.ov[h, c, 1], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                            in_s.add(sn)
                    for sn, _ in _attribute_vector(ly.a_read[h], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                        in_s.add(sn)
                    for sn, _ in _attribute_vector(ly.b_read[h], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                        in_s.add(sn)
                    rem_dof = h_ctrl_dof + sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in rem
                    )
                    bgdn_fallback_calls.append({
                        "expr": _hole_expr(sorted(in_s), "real"), "kind": "hole", "domain": None,
                        "delta_bank": delta_rem,
                        "units": h_ctrl_units + [f"L{l} OV {h}.{c}" for c in rem],
                        "bank_dof": rem_dof, "note": "unfactored bgdn head",
                        "force_name": None, "is_pos": False, "head_keys": [(l, h)],
                        "head_dof": h_ctrl_dof, "bgdn_prenorm": None,
                        "unit_write_vecs": None, "is_already_hole": True,
                    })
                # All unlifted OV channels on head `h` (both unclaimed `rem` AND failed per-head cands!)
                unlifted_h = [c for c in active_ov if c not in lifted_cols_h]
                if unlifted_h:
                    u_flat_u = [h * D + c for c in unlifted_h]
                    delta_u_h = ov_all[:, :, u_flat_u] @ Wo_flat[u_flat_u]
                    dof_u_h = h_ctrl_dof + sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in unlifted_h
                    )
                    bgdn_hole_heads.append({
                        "h": h, "cols": unlifted_h, "delta": delta_u_h,
                        "units": h_ctrl_units + [f"L{l} OV {h}.{c}" for c in unlifted_h],
                        "dof": dof_u_h, "head_dof": h_ctrl_dof,
                        "wvecs": {f"L{l} OV {h}.{c}": ly.ov[h, c, 2].astype(np.float64) for c in unlifted_h},
                    })

            # Move 1a: Whole-layer multi-head `bGDN` joint lifting when >= 2 heads remain unfactored!
            joint_lifted = False
            if len(bgdn_hole_heads) >= 2:
                j_cand = _try_lift_bgdn_layer_joint(
                    lst, l, ly, l_cache, bgdn_hole_heads, ledger, x_tr, vs, cfg,
                )
                if j_cand is not None:
                    ex_j, k_j, dom_j, note_j, isp_j = j_cand
                    delta_j = sum(hh["delta"] for hh in bgdn_hole_heads)
                    units_j = list(dict.fromkeys(u for hh in bgdn_hole_heads for u in hh["units"]))
                    dof_j = sum(int(hh["dof"]) for hh in bgdn_hole_heads)
                    hkeys_j = [(l, int(hh["h"])) for hh in bgdn_hole_heads]
                    hdof_j = sum(int(hh["head_dof"]) for hh in bgdn_hole_heads)
                    wvecs_j = {k_w: v_w for hh in bgdn_hole_heads for k_w, v_w in hh["wvecs"].items()}
                    fname_j = "step" if (isp_j and "step" not in ledger and not (lst.pos_embed and lst.arch == "btga")) else None
                    st_j = promote_or_hole(
                        l=l, sublayer="attn", expr=ex_j, kind=k_j, domain=dom_j,
                        delta_bank=delta_j, units=units_j, bank_dof=dof_j,
                        note=note_j, force_name=fname_j, is_pos=isp_j,
                        head_keys=hkeys_j, head_dof=hdof_j, unit_write_vecs=wvecs_j,
                        skip_commit_on_hole=True,
                    )
                    if st_j is not None and not st_j.is_hole:
                        joint_lifted = True

            if not joint_lifted:
                for fb in bgdn_fallback_calls:
                    promote_or_hole(
                        l=l, sublayer="attn", expr=fb["expr"], kind=fb["kind"], domain=fb["domain"],
                        delta_bank=fb["delta_bank"], units=fb["units"], bank_dof=fb["bank_dof"],
                        note=fb["note"], is_already_hole=fb["is_already_hole"],
                        force_name=fb["force_name"], is_pos=fb["is_pos"],
                        head_keys=fb["head_keys"], head_dof=fb["head_dof"],
                        bgdn_prenorm=fb["bgdn_prenorm"], unit_write_vecs=fb["unit_write_vecs"],
                    )

        # === MLP sublayer ===
        if lst.mlp_dim > 0 and f"L{l} mlp" in base_run.resid and l_cache.get("mlp") is not None:
            r_mlp = base_run.resid[f"L{l} mlp"]
            nr_map_m, nr_tot_m = build_nr_map_tr(r_mlp, site_name=f"L{l} mlp", router=ly.mlp_router)
            r_mlp_all = r_mlp.detach().cpu().numpy().astype(np.float64)
            nr_mlp_all = r_mlp_all / np.sqrt(np.mean(r_mlp_all**2, axis=-1, keepdims=True) + EPS)
            W_g = ly.mlp[:, 0].astype(np.float64)
            W_u = ly.mlp[:, 1].astype(np.float64)
            W_d = ly.mlp[:, 2].astype(np.float64)
            gate_pre = nr_mlp_all @ W_g.T
            up_pre = nr_mlp_all @ W_u.T
            silu_g = gate_pre / (1.0 + np.exp(-np.clip(gate_pre, -40.0, 40.0)))

            mlp_items: list[dict[str, Any]] = []
            for m in range(lst.mlp_dim):
                if float(np.linalg.norm(W_d[m])) <= cfg.active_eps:
                    continue
                g_at = _attribute_unit_read(
                    f"L{l} MLP {m}", ("gate",), W_g[m], nr_map_m, nr_tot_m,
                    in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                )
                u_at = _attribute_unit_read(
                    f"L{l} MLP {m}", ("up",), W_u[m], nr_map_m, nr_tot_m,
                    in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                )
                r_streams = tuple(sorted({s for s, _ in g_at + u_at}))
                dof_m = _nnz(W_g[m], cfg.active_eps) + _nnz(W_u[m], cfg.active_eps) + _nnz(W_d[m], cfg.active_eps)

                g_pos = gate_pre[:vs, :, m] > 0.0
                up_tr = up_pre[:vs, :, m]
                bipolar = False
                if g_pos.sum() >= 10:
                    u_on = up_tr[g_pos]
                    u_std = float(np.std(u_on))
                    if u_std > 1e-5 and float(np.quantile(u_on, 0.05)) < -0.15 * u_std and float(np.quantile(u_on, 0.95)) > 0.15 * u_std:
                        bipolar = True

                if bipolar:
                    act_p = silu_g[:, :, m] * np.maximum(up_pre[:, :, m], 0.0)
                    act_n = silu_g[:, :, m] * np.minimum(up_pre[:, :, m], 0.0)
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}+", "reads": r_streams, "wd": W_d[m],
                        "write": act_p[..., None] * W_d[m], "dof": dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}-", "reads": r_streams, "wd": -W_d[m],
                        "write": act_n[..., None] * W_d[m], "dof": dof_m - dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                else:
                    act_m = silu_g[:, :, m] * up_pre[:, :, m]
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}", "reads": r_streams, "wd": W_d[m],
                        "write": act_m[..., None] * W_d[m], "dof": dof_m, "check_null_temp": (l == L - 1),
                    })

            up_hole_tr: np.ndarray | None = None
            if l == L - 1 and l >= 1:
                l_bank_m = (1 + (l // K_br)) if use_br else 0
                Tq_m = r_mlp_all.shape[1]
                acc_h: np.ndarray | None = None
                # P0-1: At final-layer MLP (`next_sub == "output"`), only couple same-layer holes (`st_h.layer == l`),
                # NEVER earlier-layer L0 holes!
                for st_h in ledger.values():
                    if (
                        st_h.is_hole and not st_h.is_feeder and st_h.layer == l and st_h.name not in superseded_streams
                        and ((not use_br) or st_h.bank == l_bank_m)
                    ):
                        dh_tr = st_h.delta[:vs, -1:] if (Tq_m == 1 and st_h.delta.shape[1] > 1) else st_h.delta[:vs]
                        if dh_tr.shape == (vs, Tq_m, d):
                            acc_h = dh_tr.astype(np.float64) if acc_h is None else (acc_h + dh_tr.astype(np.float64))
                up_hole_tr = acc_h

            mlp_banks, nt_items = _lift_local_banks(
                lst, l, ly, l_cache, mlp_items, ledger, W_U, G_U, wu_rms_col,
                is_final_layer=(l == L - 1), vs=vs, cfg=cfg,
                upstream_hole_delta_tr=up_hole_tr, l0_attn_mats=l0_attn_mats,
                layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
            )
            if nt_items:
                scale_temp_items.extend(nt_items)

            for bk in mlp_banks:
                if bk["kind"] == "cleanup":
                    s_orig = ledger.get(bk["expr"])
                    st_cl = promote_or_hole(
                        l=l, sublayer="mlp", expr=bk["expr"], kind=s_orig.kind if s_orig else "int",
                        domain=bk.get("domain"), delta_bank=bk["delta"], units=bk["units"],
                        bank_dof=bk["dof"], note=bk["note"],
                        is_pos=(s_orig.is_pos if s_orig else False),
                        is_pos_clock=(s_orig.is_pos_clock if s_orig else False),
                    )
                    if not st_cl.is_hole and s_orig is not None and ((not use_br) or s_orig.bank == st_cl.bank):
                        if s_orig.delta.shape == bk["delta"].shape:
                            s_orig.delta = s_orig.delta + bk["delta"].astype(np.float32)
                        elif bk["delta"].shape[1] == 1 and s_orig.delta.shape[1] > 1:
                            d_copy = s_orig.delta.copy()
                            d_copy[:, -1:] += bk["delta"].astype(np.float32)
                            s_orig.delta = d_copy
                    continue
                mlp_wvecs = {
                    f"L{l} MLP {int(u.split()[2].rstrip('+-'))}": W_d[int(u.split()[2].rstrip('+-'))]
                    for u in bk["units"]
                    if len(u.split()) >= 3 and u.split()[1] == "MLP"
                }
                promote_or_hole(
                    l=l, sublayer="mlp", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                    delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                    note=bk["note"], is_already_hole=(bk["kind"] == "hole"),
                    is_composite=bool(bk.get("is_composite", False)),
                    unit_write_vecs=mlp_wvecs,
                )

        # Lever 3b: Inter-layer consolidation of disjoint bidirectional `(if (= v k) (frac (= v k)) 0.0)`
        # fragments from layer `l` into one canonical `(count-of v)` stream (non-destructive via `superseded_streams`)!
        can_cur_pos_cl = (lst.arch != "btga") or lst.pos_embed
        if (not lst.causal) and lst.arch != "bgdn" and can_cur_pos_cl and l + 1 < L:
            l_bank_cur = (1 + (l // K_br)) if use_br else 0
            frac_frags: dict[str, list[tuple[Any, LedgerStream]]] = {}
            for st_f in ledger.values():
                if st_f.is_hole or st_f.layer != l or st_f.bank != l_bank_cur or st_f.name in superseded_streams:
                    continue
                ex_f = st_f.expr
                if (
                    isinstance(ex_f, list) and len(ex_f) == 4 and ex_f[0] == "if"
                    and ex_f[3] in (0, 0.0)
                    and isinstance(ex_f[2], list) and len(ex_f[2]) == 2 and ex_f[2][0] == "frac"
                    and ex_f[2][1] == ex_f[1]
                    and isinstance(ex_f[1], list) and len(ex_f[1]) == 3 and ex_f[1][0] == "="
                    and isinstance(ex_f[1][1], str) and ex_f[1][1] in ledger
                    and ledger[ex_f[1][1]].kind == "int"
                    and isinstance(ex_f[1][2], int) and not isinstance(ex_f[1][2], bool)
                ):
                    frac_frags.setdefault(ex_f[1][1], []).append((ex_f[1][2], st_f))
            for v_nm_c, kv_list in frac_frags.items():
                by_k = {kv_k: st_f for kv_k, st_f in kv_list}
                f_list = list(by_k.values())
                if len(f_list) >= 2 and all(st_f.delta.shape == f_list[0].delta.shape for st_f in f_list):
                    co_ex = ["count-of", v_nm_c]
                    sv_co = _eval_expr_on_env(lst, co_ex, x, current_bindings())
                    if sv_co is not None:
                        co_sym = sv_co.data.detach().cpu().numpy().astype(np.float64)
                        if f_list[0].delta.shape[1] == 1 and co_sym.shape[1] > 1:
                            co_sym = co_sym[:, -1:]
                        co_delta = sum(st_f.delta for st_f in f_list)
                        nm_co = next_name()
                        ledger[nm_co] = LedgerStream(
                            name=nm_co, kind="int", expr=co_ex, delta=co_delta.astype(np.float32),
                            sym=co_sym, domain=lst.n + 1, units=[], bank_dof=0,
                            expr_dof=shrdlu.expr_dof(co_ex), layer=l, sublayer="consolidated",
                            bank=l_bank_cur, notes=f"consolidated count-of({v_nm_c}) from {len(f_list)} fragments",
                        )
                        bindings.append((nm_co, co_ex))
                        for st_f in f_list:
                            superseded_streams.add(st_f.name)

    # --- Lever 2 Post-Loop Joint Composite Feeder Verification (Strict RelP + Unread-by-Remaining-Holes) ---
    if verified_composites:
        # Map every hole to the set of downstream holes that reference it (via AST or RelP edges)
        remaining_holes = {
            nm_h: st_h for nm_h, st_h in ledger.items()
            if st_h.is_hole and not st_h.is_feeder and st_h.layer >= 0 and nm_h not in superseded_streams
        }
        hole_referenced_by_hole: set[str] = set()
        for nm_h, st_h in remaining_holes.items():
            refs_h: set[str] = set()
            _collect_refs(st_h.expr, refs_h)
            for r_h in refs_h:
                if r_h in remaining_holes and remaining_holes[r_h].layer < st_h.layer:
                    hole_referenced_by_hole.add(r_h)
            for u_dst in st_h.units:
                for e in in_edges_by_target.get(str(u_dst).rstrip("+-"), ()):
                    src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                    if src_nm in remaining_holes and remaining_holes[src_nm].layer < st_h.layer:
                        hole_referenced_by_hole.add(src_nm)

        for comp_nm, comp_l, comp_sub, comp_units in verified_composites:
            # Find upstream holes that ACTUALLY feed `comp_units` via RelP edges (and feed NO remaining hole!)
            relp_srcs: set[str] = set()
            for u_c in comp_units:
                for e in in_edges_by_target.get(str(u_c).rstrip("+-"), ()):
                    src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                    if src_nm in remaining_holes and remaining_holes[src_nm].layer < comp_l:
                        relp_srcs.add(src_nm)
            # Also skip if there are unlifted holes remaining in `(comp_l, comp_sub)` itself that aren't verified
            same_sub_holes = [
                st_h for st_h in remaining_holes.values()
                if st_h.layer == comp_l and st_h.sublayer == comp_sub
            ]
            if same_sub_holes:
                continue
            cand_feeders = [
                remaining_holes[sn] for sn in sorted(relp_srcs)
                if sn in remaining_holes and sn not in hole_referenced_by_hole
            ]
            if not cand_feeders:
                continue
            # JOINTLY mean-ablate all candidate feeders strictly after `(comp_l, comp_sub)` on held-out `[vs:]`!
            f_kl, f_tail, f_r2 = patcher.verify_feeders_downstream_inactive(
                comp_l, comp_sub, [(st_f.bank, st_f.delta) for st_f in cand_feeders],
            )
            f_inactive = (
                (f_r2 is not None and f_r2 >= cfg.min_causal_agree and f_kl <= cfg.max_causal_kl)
                if lst.out == 1
                else (f_kl <= cfg.max_causal_kl and f_tail <= cfg.max_causal_tail_kl)
            )
            if f_inactive:
                comp_pv = next((pv for pv in provenance if pv.get("name") == comp_nm), None)
                for st_f in cand_feeders:
                    # P0-2: Keep `st_f.is_hole = True`, mark `st_f.is_feeder = True` & supersede!
                    st_f.is_feeder = True
                    superseded_streams.add(st_f.name)
                    remaining_holes.pop(st_f.name, None)
                    for pv_h in provenance:
                        if pv_h.get("name") == st_f.name and pv_h.get("is_hole"):
                            orig_f_dof = int(pv_h.get("bank_dof", 0))
                            pv_h["is_hole"] = False
                            pv_h["kind"] = "feeder"
                            pv_h["composite_feeder_for"] = comp_nm
                            pv_h["original_bank_dof"] = orig_f_dof
                            pv_h["bank_dof"] = 0
                            pv_h["dof_ratio"] = 0.0
                            pv_h["notes"] = f"{pv_h.get('notes', '')} [jointly verified feeder for {comp_nm}]"
                            if comp_pv is not None:
                                comp_pv["bank_dof"] = int(comp_pv.get("bank_dof", 0)) + orig_f_dof
                                comp_pv["dof_ratio"] = round(
                                    int(comp_pv.get("expr_dof", 0)) / max(1, int(comp_pv["bank_dof"])), 4
                                )
                            break
        # Recompute `hole_units_set` strictly from still-open holes so shared units are NEVER dropped!
        hole_units_set = {
            u for pv in provenance if pv.get("is_hole") for u in pv.get("units", ())
        }

    # --- Final Readout Derivation ---
    final_expr, final_kind, readout_note, can_be_none = _extract_final_readout(
        lst, base_run, ledger, G_U, vs, x, cfg, superseded_streams=superseded_streams,
    )

    # --- Final-layer W_U-null-space temperature scaling (`(/ final_expr T)`) ---
    if scale_temp_items:
        nt_delta = sum(it["write"] for it in scale_temp_items)
        nt_units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in scale_temp_items))
        nt_dof = sum(it["dof"] for it in scale_temp_items)
        r_out_all = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
        rho_with = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_without = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_ratio = rho_with / np.maximum(rho_without, 1e-8)
        t_med = _round_clean(float(np.median(t_ratio)))
        if final_kind == "vec" and abs(float(t_med) - 1.0) > 0.05 and float(np.std(t_ratio)) < 0.25:
            record_accounting(nt_units, False, nt_dof)
            final_expr = ["/", final_expr, t_med]
            provenance.append({
                "name": "__scale_temp__", "kind": "scale_temp", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 2, "dof_ratio": round(2 / max(1, nt_dof), 4),
                "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space temperature (/ lg {t_med})",
            })
        else:
            record_accounting(nt_units, True, nt_dof)
            provenance.append({
                "name": "__scale_temp__", "kind": "hole", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 0, "dof_ratio": 1.0,
                "is_hole": True, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space bank not lifted (final_kind={final_kind}, T_med={t_med})",
            })

    # --- Stage 5: Dead-Stream Pruning & v4 Macro Folding ---
    raw_body = _prune_dead_bindings(bindings, final_expr)
    body = [_fold_macros_expr(f) for f in raw_body] if cfg.fold_macros else raw_body

    # Determine if output expression may evaluate to `'none` (for `(out C-1 none)`)
    nv_body: set[str] = set()
    dv_body: set[str] = set()
    for form in raw_body[:-1]:
        if isinstance(form, list) and len(form) == 3 and form[0] == "define" and isinstance(form[1], str):
            if _expr_may_be_none(form[2], nv_body, dv_body):
                nv_body.add(form[1])
            if _expr_is_dict(form[2], frozenset(dv_body)):
                dv_body.add(form[1])
    final_can_none = can_be_none or (
        final_kind == "int" and lst.out >= 2 and _expr_may_be_none(final_expr, nv_body, dv_body)
    )
    prog = _make_program(
        lst,
        lst.n,
        body,
        can_be_none=(final_can_none and final_kind != "hole" and lst.out >= 2),
    )
    text = shrdlu.format_program(prog)

    eval_agree: float | None = None
    issues = shrdlu.check_program(prog)
    if not issues:
        ev_res = shrdlu.eval_program(prog, x[vs:])
        if not ev_res.has_holes:
            if lst.out == 1:
                eval_agree = rslens_kl.scalar_r2(base_run.logits[vs:], ev_res.preds)
            else:
                bl_va = base_run.logits[vs:].detach().cpu().to(torch.float64)
                p_sym = ev_res.preds.detach().cpu()
                b_pred = bl_va.argmax(-1)
                b_max = bl_va.amax(-1)
                b_at_p = bl_va.gather(-1, p_sym.clamp(0, lst.out - 1).unsqueeze(-1)).squeeze(-1)
                eq_m = (p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)
                if ev_res.value.kind == "vec" and ev_res.value.data.shape == bl_va.shape:
                    sv_d = ev_res.value.data.detach().cpu().to(torch.float64)
                    sv_max = sv_d.amax(-1)
                    sv_min = sv_d.amin(-1)
                    sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                    eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
                elif (
                    isinstance(prog.body[-1], list)
                    and len(prog.body[-1]) == 2
                    and prog.body[-1][0] in ("argmax", "argmin")
                    and isinstance(prog.body[-1][1], str)
                    and prog.body[-1][1] in ev_res.env
                ):
                    v_sv = ev_res.env[prog.body[-1][1]]
                    if isinstance(v_sv, shrdlu.StreamVal) and v_sv.data.ndim == 3 and v_sv.data.shape[-1] == lst.out:
                        sv_d = v_sv.data.detach().cpu().to(torch.float64)
                        if lst.readout == "last":
                            sv_d = sv_d[:, -1]
                        if sv_d.shape == bl_va.shape:
                            sv_max = sv_d.amax(-1)
                            sv_min = sv_d.amin(-1)
                            sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                            tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax" else ((sv_at_b - sv_min) < 1e-6)
                            eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & tie_ok)
                eval_agree = float(eq_m.float().mean().item())

    basis_counts: dict[str, int] = {}
    if rs_lenses is not None and lst.vocab is not None and lst.out >= 2:
        W_E_np = lst.embed.astype(np.float64)
        W_U_np_b = lst.reads.astype(np.float64)

        def _peak_ratio(vec: np.ndarray) -> float:
            e2 = vec.astype(np.float64) ** 2
            tot = float(e2.sum())
            return float(e2.max() / tot) if tot > 1e-12 else 0.0

        for pv in provenance:
            pl_i = int(pv.get("layer", -1))
            psub = str(pv.get("sublayer", ""))
            if pl_i < 0 or pl_i >= lst.n_layers or psub not in ("attn", "mlp"):
                continue
            ly_p = lst.layers[pl_i]
            rd_vecs: list[np.ndarray] = []
            wr_vecs: list[np.ndarray] = []
            for uid in pv.get("units", []):
                parts = str(uid).split()
                if len(parts) < 3:
                    continue
                utype = parts[1]
                utok = parts[2].rstrip("+-")
                if utype == "OV" and "." in utok:
                    hh, cc = (int(z) for z in utok.split(".", 1))
                    rd_vecs.append(ly_p.ov[hh, cc, 1].astype(np.float64))
                    wr_vecs.append(ly_p.ov[hh, cc, 2].astype(np.float64))
                elif utype == "MLP":
                    mm = int(utok)
                    rd_vecs.append(ly_p.mlp[mm, 0].astype(np.float64))
                    wr_vecs.append(ly_p.mlp[mm, 2].astype(np.float64))
            if not wr_vecs:
                continue
            sr_sc = max(_peak_ratio(rs_lenses.s_read(pl_i, psub, rv, W_E_np)) for rv in rd_vecs)
            rr_sc = max(_peak_ratio(rs_lenses.r_draft_read(pl_i, psub, rv, W_U_np_b)) for rv in rd_vecs)
            sw_sc = max(_peak_ratio(rs_lenses.s_write(pl_i, psub, wv, W_E_np)) for wv in wr_vecs)
            rw_sc = max(_peak_ratio(rs_lenses.r_write(pl_i, psub, wv, W_U_np_b)) for wv in wr_vecs)
            s_rd_th = max(0.25, 2.0 / max(2, lst.vocab))
            r_rd_th = max(0.25, 2.0 / max(2, lst.out))
            r_src = "R" if (rr_sc >= r_rd_th and rr_sc > 1.2 * sr_sc) else "S"
            has_sw, has_rw = sw_sc >= s_rd_th, rw_sc >= r_rd_th
            if has_sw and has_rw:
                btag = f"{r_src}->S+R"
            elif has_rw:
                btag = f"{r_src}->R"
            elif has_sw:
                btag = f"{r_src}->S"
            else:
                btag = f"{r_src}->latent"
            pv["basis"] = btag
            if not pv.get("is_hole", False):
                basis_counts[btag] = basis_counts.get(btag, 0) + 1

    p_dof = shrdlu.program_dof(prog)
    total_bridge_extra_dof = sum(
        int(pv.get("bridge_extra_dof", 0)) for pv in provenance if not pv.get("is_hole")
    )
    eff_p_dof = p_dof + total_bridge_extra_dof
    total_active = len(counted_units)
    hole_active = len(hole_units_set)
    hole_frac = (1.0 if (total_active == 0 and "(?" in text) else float(hole_active / max(1, total_active)))
    elapsed = time.perf_counter() - t_start

    out_stats: dict[str, Any] = {
        "pass": "ledger",
        "active_units": total_active,
        "hole_units": hole_active,
        "edges_traced": len(ug_edges),
        "circuits_by_basis": basis_counts,
        "bank_dof": total_bank_dof,
        "program_dof": eff_p_dof,
        "bridge_extra_dof": total_bridge_extra_dof,
        "dof_ratio": round(eff_p_dof / max(1, total_bank_dof), 4),
        "readout_note": readout_note,
        "check_issues": issues,
        "elapsed_s": round(elapsed, 3),
    }
    if simp_stats is not None:
        out_stats["simplified_first"] = True
        out_stats["simplify_stats"] = simp_stats
        out_stats["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))

    rep_graph = _build_rep_graph(provenance, ug_edges)
    out_stats["rep_graph_summary"] = rep_graph["summary"]
    verified_streams = {
        nm: st for nm, st in ledger.items()
        if nm not in ("in", "x", "pos", "one")
        and not st.is_hole
        and not st.is_feeder
        and nm not in superseded_streams
        and not (isinstance(st.expr, list) and st.expr[:1] == ["?"])
        and st.units
    }

    return DecompileResult(
        program=prog,
        text=text,
        provenance=provenance,
        eval_agree=eval_agree,
        hole_fraction=hole_frac,
        edges=ug_edges,
        stats=out_stats,
        rep_graph=rep_graph,
    ), verified_streams


def _count_live_ov_mlp(lst: asm.Listing, eps: float = 1e-4) -> int:
    return sum(
        int((np.linalg.norm(ly.ov[:, :, 2], axis=-1) > eps).sum())
        + (int((np.linalg.norm(ly.mlp[:, 2], axis=-1) > eps).sum()) if lst.mlp_dim > 0 else 0)
        for ly in lst.layers
    )


def _zero_units_in_listing(lst: asm.Listing, unit_ids: list[str]) -> int:
    """Zero out the write vectors of specific OV / MLP units in `lst` in-place; return count zeroed."""
    n_zeroed = 0
    for uid in unit_ids:
        parts = str(uid).split()
        if len(parts) < 3 or not parts[0].startswith("L"):
            continue
        try:
            l_i = int(parts[0][1:])
        except ValueError:
            continue
        if not (0 <= l_i < lst.n_layers):
            continue
        ly = lst.layers[l_i]
        utype = parts[1]
        utok = parts[2].rstrip("+-")
        if utype == "OV" and "." in utok:
            try:
                hh, cc = (int(z) for z in utok.split(".", 1))
            except ValueError:
                continue
            if 0 <= hh < ly.heads and 0 <= cc < ly.head_dim and ly.ov[hh, cc, 2].any():
                ly.ov[hh, cc, 0] = 0.0
                ly.ov[hh, cc, 1] = 0.0
                ly.ov[hh, cc, 2] = 0.0
                n_zeroed += 1
        elif utype == "MLP" and lst.mlp_dim > 0:
            try:
                mm = int(utok)
            except ValueError:
                continue
            if 0 <= mm < lst.mlp_dim and ly.mlp[mm, 2].any():
                ly.mlp[mm, 0] = 0.0
                ly.mlp[mm, 1] = 0.0
                ly.mlp[mm, 2] = 0.0
                n_zeroed += 1
    return n_zeroed


def _eval_program_vs_logits(
    lst: asm.Listing,
    prog: shrdlu.Program,
    x_val: torch.Tensor,
    base_logits_val: torch.Tensor,
) -> float | None:
    """Evaluate a pure symbolic v4 program strictly against the original model's held-out logits."""
    if shrdlu.check_program(prog):
        return None
    ev_res = shrdlu.eval_program(prog, x_val)
    if ev_res.has_holes:
        return None
    if lst.out == 1:
        return rslens_kl.scalar_r2(base_logits_val, ev_res.preds)
    bl_va = base_logits_val.detach().cpu().to(torch.float64)
    p_sym = ev_res.preds.detach().cpu()
    b_pred = bl_va.argmax(-1)
    b_max = bl_va.amax(-1)
    b_at_p = bl_va.gather(-1, p_sym.clamp(0, lst.out - 1).unsqueeze(-1)).squeeze(-1)
    eq_m = (p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)
    if ev_res.value.kind == "vec" and ev_res.value.data.shape == bl_va.shape:
        sv_d = ev_res.value.data.detach().cpu().to(torch.float64)
        sv_max = sv_d.amax(-1)
        sv_min = sv_d.amin(-1)
        sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
        eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
    elif (
        isinstance(prog.body[-1], list)
        and len(prog.body[-1]) == 2
        and prog.body[-1][0] in ("argmax", "argmin")
        and isinstance(prog.body[-1][1], str)
        and prog.body[-1][1] in ev_res.env
    ):
        v_sv = ev_res.env[prog.body[-1][1]]
        if isinstance(v_sv, shrdlu.StreamVal) and v_sv.data.ndim == 3 and v_sv.data.shape[-1] == lst.out:
            sv_d = v_sv.data.detach().cpu().to(torch.float64)
            if lst.readout == "last":
                sv_d = sv_d[:, -1]
            if sv_d.shape == bl_va.shape:
                sv_max = sv_d.amax(-1)
                sv_min = sv_d.amin(-1)
                sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax" else ((sv_at_b - sv_min) < 1e-6)
                eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & tie_ok)
    return float(eq_m.float().mean().item())


def _lift_ledger_peel_loop(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    cfg: DecompileConfig,
    dt: torch.dtype,
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    t_start: float,
    simp_stats: dict[str, Any] | None,
    router_importance: dict[str, dict[str, Any]] | None = None,
) -> tuple[DecompileResult, dict[str, LedgerStream]]:
    """Lever 5: Unified Stage 2A iterative peel-simplify loop with strict fidelity & monotonicity guards.

    Round 1 runs `_lift_ledger_pass`. When `0 < hole_fraction` on a tractable model, Round 2
    tests pruning causally redundant hole banks strictly on train `x[:vs]` (plus a fast
    zero-coarse-drop `simplify` pass anchored to `base_logits_tr`), verifies fidelity against
    the ORIGINAL `lst` on held-out `x[vs:]`, re-lifts on the cleaner remainder, re-scores
    against the ORIGINAL `lst` logits, and keeps Round 2 ONLY on strict improvement!
    """
    res1, streams1 = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=dt, ug_edges=ug_edges, rs_lenses=rs_lenses,
        t_start=t_start, simp_stats=simp_stats, router_importance=router_importance,
    )
    n_live_0 = _count_live_ov_mlp(lst, cfg.active_eps)
    if (
        cfg.ledger_peel_rounds < 2
        or res1.hole_fraction <= 0.0
        or n_live_0 > 160
        or res1.stats.get("check_issues")
    ):
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    B = int(x.shape[0])
    vs = B // 2
    x_tr, x_va = x[:vs], x[vs:]
    base_tr = interp.interpret(lst, x_tr, dtype=dt, logits_only=True).logits.detach()
    base_va = interp.interpret(lst, x_va, dtype=dt, logits_only=True).logits.detach()
    base_lse_tr = rslens_kl.precompute_lse(base_tr) if lst.out > 1 else None
    base_lse_va = rslens_kl.precompute_lse(base_va) if lst.out > 1 else None

    verified_units: set[str] = set()
    hole_banks: list[dict[str, Any]] = []
    for pv in res1.provenance:
        if pv.get("is_hole"):
            hole_banks.append(pv)
        elif pv.get("kind") != "dead":
            for u in pv.get("units", ()):
                verified_units.add(str(u).rstrip("+-"))

    # Tighten Round 2 pruning thresholds on small models (`lst.out < 4096`) to stay near Stage 0 fidelity
    is_small = lst.out < 4096
    r2_tr_kl = 0.002 if is_small else 0.008
    r2_tr_tail = 0.015 if is_small else 0.08
    r2_va_kl = 0.005 if is_small else 0.02
    r2_va_tail = 0.04 if is_small else 0.20

    lst_r2 = copy.deepcopy(lst)
    pruned_units = 0
    hole_banks.sort(key=lambda pv: int(pv.get("bank_dof", 0)))
    for pv in hole_banks:
        excl_u = [
            str(u) for u in pv.get("units", ())
            if str(u).rstrip("+-") not in verified_units
            and len(str(u).split()) >= 3
            and str(u).split()[1] in ("OV", "MLP")
        ]
        if not excl_u:
            continue
        cand_lst = copy.deepcopy(lst_r2)
        nz = _zero_units_in_listing(cand_lst, excl_u)
        if nz == 0:
            continue
        cand_tr = interp.interpret(cand_lst, x_tr, dtype=dt, logits_only=True).logits
        if lst.out == 1:
            ok_tr = rslens_kl.scalar_r2(base_tr, cand_tr) >= 0.992
        else:
            mkl, tkl = rslens_kl.kl_stats(base_tr, cand_tr, ref_lse=base_lse_tr)
            ok_tr = (mkl <= r2_tr_kl and tkl <= r2_tr_tail)
        if ok_tr:
            lst_r2 = cand_lst
            pruned_units += nz

    # Also run 1 fast zero-coarse-drop `simplify` pass anchored to `base_tr` on `x_tr`
    s2_applied = False
    if pruned_units > 0 or n_live_0 <= 96:
        from ...etaoin import simplify as _simp

        s2 = _simp.simplify(
            lst_r2,
            x_tr,
            coarse_frac_r0=0.0,
            ref_logits=base_tr,
            max_kl=r2_tr_kl,
            max_tail_kl=r2_tr_tail,
            min_score=0.992,
            max_rounds=1,
            scalar=(lst.out == 1),
            dtype=dt,
            device=x.device,
        )
        n_before_s2 = _count_live_ov_mlp(lst_r2, cfg.active_eps)
        n_after_s2 = _count_live_ov_mlp(s2.listing, cfg.active_eps)
        if n_after_s2 < n_before_s2:
            lst_r2 = s2.listing
            pruned_units += (n_before_s2 - n_after_s2)
            s2_applied = True

    if pruned_units == 0:
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    # Verify `lst_r2` fidelity against ORIGINAL `lst` strictly on `x_tr` (zero val selection leak!)
    cand_tr_final = interp.interpret(lst_r2, x_tr, dtype=dt, logits_only=True).logits
    if lst.out == 1:
        fid_tr_ok = rslens_kl.scalar_r2(base_tr, cand_tr_final) >= 0.99
    else:
        tr_mkl, tr_tkl = rslens_kl.kl_stats(base_tr, cand_tr_final, ref_lse=base_lse_tr)
        fid_tr_ok = (tr_mkl <= r2_tr_kl * 1.5 and tr_tkl <= r2_tr_tail * 1.5)
    if not fid_tr_ok:
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    ug_edges_r2 = ug_edges
    router_imp_r2 = router_importance
    if cfg.trace_edges and lst_r2.n_layers >= 1:
        from ...analysis import unit_graph as _ug

        g2 = _ug.trace_listing(
            lst_r2, x_tr[: min(vs, max(2, int(cfg.chunk_size)))],
            scalar=(lst.out == 1), min_edge=cfg.min_relp_edge,
            dtype=dt, device=x.device, signed=True,
            include_routers=(lst_r2.routing_block_size > 0),
        )
        ug_edges_r2 = g2["edges"]
        router_imp_r2 = g2.get("router_importance")

    # P0 fix: Refit `rs_lenses` whenever `lst_r2` changed width/basis so `s_read`/`r_read` never mismatch!
    rs_lenses_r2 = rs_lenses
    if rs_lenses is not None and (s2_applied or lst_r2.d != lst.d or pruned_units > 0):
        T_r2 = int(x_tr.shape[1])
        rs_lenses_r2 = lens.fit_rs_lenses(
            lst_r2,
            x_tr,
            device=x.device,
            dtype=dt,
            skip_first=min(4, max(0, T_r2 // 8)) if T_r2 >= 16 else 0,
            max_docs=min(vs, 16),
            max_seq=min(T_r2, 128),
        )

    res2, streams2 = _lift_ledger_pass(
        lst_r2, x, cfg=cfg, dt=dt, ug_edges=ug_edges_r2, rs_lenses=rs_lenses_r2,
        t_start=t_start, simp_stats=simp_stats, router_importance=router_imp_r2,
    )
    if res2.stats.get("check_issues"):
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    # Select Round 2 over Round 1 STRICTLY on train split `x_tr` (zero adaptive peek at held-out `x_va`!)
    ag1_tr = _eval_program_vs_logits(lst, res1.program, x_tr, base_tr)
    ag2_tr = _eval_program_vs_logits(lst, res2.program, x_tr, base_tr)
    s1_tr = -1.0 if ag1_tr is None else float(ag1_tr)
    s2_tr = -1.0 if ag2_tr is None else float(ag2_tr)
    strictly_better = (s2_tr > s1_tr + 1e-4) or (
        s2_tr >= s1_tr - 1e-4 and res2.hole_fraction < res1.hole_fraction - 1e-4
    )
    if strictly_better:
        # Report final `eval_agree` strictly against ORIGINAL `lst` held-out `x_va` logits!
        res2.eval_agree = _eval_program_vs_logits(lst, res2.program, x_va, base_va)
        cand_va = interp.interpret(lst_r2, x_va, dtype=dt, logits_only=True).logits
        if lst.out == 1:
            fid_va_ok = rslens_kl.scalar_r2(base_va, cand_va) >= 0.985
        else:
            va_mkl, va_tkl = rslens_kl.kl_stats(base_va, cand_va, ref_lse=base_lse_va)
            fid_va_ok = (va_mkl <= r2_va_kl and va_tkl <= r2_va_tail)
        if fid_va_ok:
            res2.stats["peel_rounds"] = 2
            res2.stats["peel_pruned_units"] = pruned_units
            return res2, streams2

    res1.stats["peel_rounds"] = 1
    return res1, streams1
