"""Typed Stream Ledger & v4 core AST/math utilities for the mechanistic decompiler.

Covers:
- `DecompileConfig`, `LedgerStream`, `DecompileResult`, `_KernelInfo`, `_CircuitEntry`
- Pure shrdlu v4 AST & Program builders, subspace-targeted causal patching, and read attribution
- Native v4 `bGDN`, `bTGA`, MLP, composite, and Block AttnRes router Ledger lifters
- Iterative Stage 2A peel-simplify loop (`_lift_ledger_pass`, `_lift_ledger_peel_loop`)
"""

from __future__ import annotations

import copy
from dataclasses import replace as _dc_replace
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
    _can_use_cached_env,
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


def _tensor_to_np(t: torch.Tensor, dtype: Any | None = None) -> np.ndarray:
    """Convert a torch Tensor (including `bfloat16`) safely to a CPU NumPy array."""
    t_cpu = t.detach()
    if t_cpu.dtype == torch.bfloat16:
        t_cpu = t_cpu.float()
    arr = t_cpu.cpu().numpy()
    return arr.astype(dtype) if dtype is not None else arr


def _upcast_bf16(obj: Any) -> Any:
    """Recursively upcast `torch.bfloat16` tensors inside cached run containers to `float32`."""
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.dtype == torch.bfloat16 else obj
    if isinstance(obj, list):
        return [_upcast_bf16(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_upcast_bf16(v) for v in obj)
    if isinstance(obj, dict):
        return {k: _upcast_bf16(v) for k, v in obj.items()}
    return obj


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
    if dt == torch.bfloat16:
        if base_run.logits is not None and base_run.logits.dtype == torch.bfloat16:
            base_run.logits = base_run.logits.float()
        base_run.resid = _upcast_bf16(base_run.resid)
        base_run.layers = _upcast_bf16(base_run.layers)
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
    ledger_env: dict[str, shrdlu.StreamVal] = {}
    bindings: list[tuple[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    if lst.vocab is not None:
        w_tok = _tensor_to_np(base_run.writes["token"], np.float32)
        ledger["in"] = LedgerStream(
            name="in", kind="int", expr="in", delta=w_tok,
            sym=_tensor_to_np(x, np.float64), domain=lst.vocab, bank=0,
        )
    else:
        w_x = _tensor_to_np(base_run.writes["x"], np.float32)
        ledger["x"] = LedgerStream(
            name="x", kind="real", expr="x", delta=w_x,
            sym=_tensor_to_np(x, np.float64), bank=0,
        )

    if lst.pos_embed and lst.arch == "btga" and "pos" in base_run.writes:
        w_pos = _tensor_to_np(base_run.writes["pos"], np.float32)
        pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
        ledger["pos"] = LedgerStream(
            name="pos", kind="int", expr="pos", delta=w_pos, sym=pos_sym,
            domain=T, is_pos=True, is_pos_clock=True, bank=0,
        )

    w_one = (
        _tensor_to_np(base_run.writes["bias"], np.float32)
        if "bias" in base_run.writes
        else np.zeros((B, T, d), dtype=np.float32)
    )
    ledger["one"] = LedgerStream(
        name="one", kind="real", expr=1, delta=w_one, sym=np.ones((B, T), dtype=np.float64), bank=0,
    )

    stream_counter = 0
    counted_units: set[str] = set()
    lifted_units_set: set[str] = set()
    hole_units_set: set[str] = set()
    counted_head_dof: set[tuple[int, int]] = set()
    head_dof_by_key: dict[tuple[int, int], int] = {}
    stream_head_info: dict[str, tuple[list[tuple[int, int]], int]] = {}
    total_bank_dof = 0
    W_U_proj_tr = (W_U - W_U.mean(axis=0, keepdims=True)) if lst.out >= 2 else W_U
    scale_temp_items: list[dict[str, Any]] = []
    verified_composites: list[tuple[str, int, str, list[str]]] = []
    deferred_final_cands: list[dict[str, Any]] = []
    last_near_miss_cell: list[dict[str, Any] | None] = [None]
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

    def eval_with_ledger(
        expr_e: Any,
        x_e: torch.Tensor = x,
        env_e: dict[str, shrdlu.StreamVal] | None = ledger_env,
        bindings_e: list[tuple[str, Any]] | None = None,
    ) -> shrdlu.StreamVal | None:
        cur_b = current_bindings() if bindings_e is None else bindings_e
        if _can_use_cached_env(expr_e, cur_b, x_e, env_e):
            return _eval_expr_on_env(lst, expr_e, x_e, [], initial_env=env_e)
        return _eval_expr_on_env(lst, expr_e, x_e, cur_b)

    def build_nr_map_tr(
        r_tensor: torch.Tensor,
        *,
        site_name: str | None = None,
        router: tuple[np.ndarray, np.ndarray] | None = None,
        site_router_stream: tuple[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Build centered `Δ_s / ρ` strictly on `[:vs]`, weighted by actual Block AttnRes bank weights."""
        r_np = _tensor_to_np(r_tensor[:vs], np.float64)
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
            if st.bank < 0 or st.bank in dead_banks or nm in superseded_streams or st.is_feeder:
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
        if site_router_stream is not None:
            rt_name, rt_delta = site_router_stream
            ds_rt = rt_delta[:vs, -1:] if (Tq == 1 and rt_delta.shape[1] > 1) else rt_delta[:vs]
            if ds_rt.shape[1] == Tq:
                ds_rt64 = ds_rt.astype(np.float64)
                ds_rt_c = ds_rt64 - ds_rt64.mean(axis=(0, 1), keepdims=True)
                nr_map[rt_name] = ds_rt_c / rho
        return nr_map, nr_tot

    def _verify_attn_router_patch(
        l_rt: int,
        ly_rt: asm.Layer,
        rt_ex: Any,
    ) -> tuple[float, float, float, float] | None:
        """Verify causal necessity & symbolic fidelity of `L{l_rt} attn_router` on held-out `x[vs:]`.

        Compares mean-ablating the router's weights to their train mean (`ctrl_kl`) against
        patching `L{l_rt} attn_router` with the lifted symbolic weights (`causal_kl`).
        Returns `(causal_kl, causal_tail_kl, ctrl_kl, ctrl_tail_kl)` or `None` if unverifiable / dead.
        """
        if B <= vs or ly_rt.attn_router is None:
            return None
        if not patcher.prep.layers[l_rt].mixer_alive:
            return None
        if not (isinstance(rt_ex, list) and len(rt_ex) == 4 and rt_ex[0] in ("if", "if~")):
            return None
        cond_ex, a_nm, b_nm = rt_ex[1], rt_ex[2], rt_ex[3]
        if not (isinstance(a_nm, str) and isinstance(b_nm, str) and a_nm in ledger and b_nm in ledger):
            return None
        site_a = f"L{l_rt} attn"
        rw_all = _compute_br_router_weights(base_run, site_a, ly_rt.attn_router)
        if rw_all is None or rw_all.shape[0] < 2:
            return None
        n_src, _, T_rt = rw_all.shape
        b_hi, b_lo = ledger[a_nm].bank, ledger[b_nm].bank
        if not (0 <= b_hi < n_src and 0 <= b_lo < n_src and b_hi != b_lo):
            return None
        sv_cond = eval_with_ledger(cond_ex)
        if sv_cond is None:
            return None
        c_all = _tensor_to_np(sv_cond.data, np.float64)
        if T_rt == 1 and c_all.shape[1] > 1:
            c_all = c_all[:, -1:]
        if c_all.shape != (B, T_rt):
            return None

        c_va = c_all[vs:]
        g_va = (c_va > 0.5).astype(np.float64) if rt_ex[0] == "if" else np.clip(c_va, 0.0, 1.0)
        rw_tr = rw_all[:, :vs, :]
        w_mean = rw_tr.mean(axis=(1, 2))

        w_sym_va = np.zeros((n_src, B - vs, T_rt), dtype=np.float64)
        other_sum = 0.0
        for k_b in range(n_src):
            if k_b != b_hi and k_b != b_lo:
                wk = float(rw_tr[k_b].mean())
                w_sym_va[k_b] = wk
                other_sum += wk
        rem_w = max(0.0, 1.0 - other_sum)
        w_sym_va[b_hi] = rem_w * g_va
        w_sym_va[b_lo] = rem_w * (1.0 - g_va)

        if site_a not in base_run.br_state or "attn write" not in base_run.layers[l_rt]:
            return None
        n_fin, cp_full = base_run.br_state[site_a]
        opens_l = (l_rt % K_br == 0)
        srcs_val = [
            base_run.br_banks[k_b][vs:].to(device=patcher.device, dtype=patcher.dtype)
            for k_b in range(n_fin)
        ]
        if (not opens_l) and cp_full is not None:
            srcs_val.append(cp_full[vs:].to(device=patcher.device, dtype=patcher.dtype))
        if len(srcs_val) != n_src:
            return None

        S_val = torch.stack(srcs_val, dim=0)
        w_mean_t = torch.as_tensor(w_mean, device=patcher.device, dtype=patcher.dtype).view(n_src, 1, 1, 1)
        w_sym_t = torch.as_tensor(w_sym_va, device=patcher.device, dtype=patcher.dtype).unsqueeze(-1)
        r_mean_val = (w_mean_t * S_val).sum(dim=0)
        r_sym_val = (w_sym_t * S_val).sum(dim=0)

        ly_1 = copy.copy(ly_rt)
        ly_1.mlp = np.zeros((0, 3, d), dtype=ly_rt.mlp.dtype)
        ly_1.attn_router = None
        ly_1.mlp_router = None
        lst_1 = asm.Listing(
            arch=lst.arch,
            n=lst.n,
            readout=("last" if (lst.readout == "last" and l_rt == L - 1) else "all"),
            causal=lst.causal,
            pos_embed=False,
            heads=ly_rt.heads,
            head_dim=ly_rt.head_dim,
            mlp_dim=0,
            d=d,
            vocab=lst.vocab,
            out=lst.out,
            conv_size=lst.conv_size,
            embed=lst.embed,
            val_bias=lst.val_bias,
            pos=None,
            reads=lst.reads,
            layers=[ly_1],
            routing_block_size=1,
        )
        pl_1 = _dc_replace(
            patcher.prep.layers[l_rt],
            mlp_alive=False,
            attn_router_q=None,
            attn_router_q_acc=None,
            attn_router_b=None,
            mlp_router_q=None,
            mlp_router_q_acc=None,
            mlp_router_b=None,
        )
        prep_1 = interp.PreparedListing(
            device=patcher.device,
            dtype=patcher.dtype,
            embed=patcher.prep.embed,
            val_bias=patcher.prep.val_bias,
            pos=patcher.prep.pos,
            reads=patcher.prep.reads,
            layers=[pl_1],
        )
        w_base = base_run.layers[l_rt]["attn write"][vs:].to(device=patcher.device, dtype=patcher.dtype)
        next_l_r, next_sub_r, _ = patcher._next_site_after(l_rt, "attn")
        next_site_r = "output" if next_sub_r == "output" else f"L{next_l_r} {next_sub_r}"
        base_val_r = _slice_br_run(base_run, vs, B, patcher.device, patcher.dtype, (site_a, next_site_r))

        def _eval_routed(r_in_val: torch.Tensor) -> tuple[float, float]:
            run_a = interp.interpret(
                lst_1, x[vs:], start_site="L0 attn", br_init=([r_in_val], None),
                writes_only=True, defer_units=False, prepared=prep_1,
            )
            w_new = run_a.layers[0].get("attn write")
            if w_new is None:
                return 0.0, 0.0
            ns_r, br_init_r = interp.br_state_with_delta(lst, base_val_r, site_a, w_new - w_base)
            lg_r = interp.interpret(
                lst, x[vs:], start_site=ns_r, br_init=br_init_r,
                logits_only=True, prepared=patcher.prep,
            ).logits
            m_kl, t_kl, _ = patcher.metrics(lg_r)
            return float(m_kl), float(t_kl)

        ctrl_kl, ctrl_tail_kl = _eval_routed(r_mean_val)
        if ctrl_kl <= 1e-4:
            return (0.0, 0.0, ctrl_kl, ctrl_tail_kl)
        causal_kl, causal_tail_kl = _eval_routed(r_sym_val)
        return (causal_kl, causal_tail_kl, ctrl_kl, ctrl_tail_kl)

    def _recompute_hole_units() -> None:
        lifted_units_set.clear()
        lifted_units_set.update(
            u
            for pv in provenance
            if not pv.get("is_hole") and pv.get("kind") != "dead"
            for u in pv.get("units", ())
        )
        hole_units_set.clear()
        hole_units_set.update(
            u
            for pv in provenance
            if pv.get("is_hole")
            for u in pv.get("units", ())
            if u not in lifted_units_set
        )

    def _dedup_dof(
        items: list[tuple[int, list[tuple[int, int]], int]],
    ) -> tuple[int, list[tuple[int, int]], int]:
        """Deduplicate shared `(layer, head)` DOF across banks/holes, matching `record_accounting`.

        Returns `(total_dof, unique_head_keys, unique_head_dof)`.
        """
        own_total = 0
        head_total = 0
        seen_hk: list[tuple[int, int]] = []
        seen_set: set[tuple[int, int]] = set()
        for b_dof, h_keys, h_dof in items:
            own_total += max(0, int(b_dof) - int(h_dof))
            if h_keys:
                uniq_hk = list(dict.fromkeys(h_keys))
                unseen = [hk for hk in uniq_hk if hk not in seen_set]
                if unseen:
                    if (
                        all(hk in head_dof_by_key for hk in uniq_hk)
                        and sum(head_dof_by_key[hk] for hk in uniq_hk) == int(h_dof)
                    ):
                        head_total += sum(head_dof_by_key[hk] for hk in unseen)
                    else:
                        head_total += int(h_dof) * len(unseen) // max(1, len(uniq_hk))
                    for hk in unseen:
                        seen_set.add(hk)
                        seen_hk.append(hk)
            elif h_dof:
                head_total += int(h_dof)
        return own_total + head_total, seen_hk, head_total

    def _train_cv_r2(
        delta_arr: np.ndarray,
        Yf: np.ndarray,
        layer_i: int,
        *,
        allow_curved: bool = False,
    ) -> float:
        """Strictly train-only (`[:vs]`) internal CV R² of predicting `delta_arr` from `Yf`."""
        if vs < 2:
            return 0.0
        half_c = max(1, vs // 2)
        Tq_c = delta_arr.shape[1]
        Yf_c = Yf[:vs, -1:] if (Tq_c == 1 and Yf.shape[1] > 1) else Yf[:vs]
        if Yf_c.shape[1] != Tq_c:
            return 0.0
        fd_c = Yf_c.shape[-1]

        def _eval_split(X0_s: np.ndarray, Y0_s: np.ndarray, X1_s: np.ndarray, Y1_s: np.ndarray) -> float:
            if X0_s.shape[0] == 0 or X1_s.shape[0] == 0:
                return 0.0
            has_var_y1 = float(np.sum((Y1_s - Y1_s.mean(axis=0, keepdims=True)) ** 2)) >= 1e-12
            Y1_wu = (Y1_s @ W_U_proj_tr.T) if layer_i == L - 1 else None
            has_var_wu = (
                Y1_wu is not None
                and float(np.sum((Y1_wu - Y1_wu.mean(axis=0, keepdims=True)) ** 2)) >= 1e-12
            )
            if not has_var_y1 and not has_var_wu:
                return 0.0
            Yh1_s, _ = _fit_linear_proj(X0_s, Y0_s, X1_s)
            r2_s = _r2_multi(Y1_s, Yh1_s) if has_var_y1 else -1e9
            if has_var_wu:
                assert Y1_wu is not None
                r2_s = max(r2_s, _r2_multi(Y1_wu, Yh1_s @ W_U_proj_tr.T))
            if allow_curved and fd_c == 1 and X0_s.shape[0] >= 4:
                mu_s = float(np.mean(X0_s[:, 0]))
                sd_s = float(np.std(X0_s[:, 0]))
                if sd_s > 1e-6:
                    B0_s = _curved_basis_1d(X0_s, mu_s, sd_s)
                    B1_s = _curved_basis_1d(X1_s, mu_s, sd_s)
                    Yh1_curv, _ = _fit_rank1_curved_proj(B0_s, Y0_s, B1_s)
                    if has_var_y1:
                        r2_s = max(r2_s, _r2_multi(Y1_s, Yh1_curv))
                    if has_var_wu:
                        assert Y1_wu is not None
                        r2_s = max(r2_s, _r2_multi(Y1_wu, Yh1_curv @ W_U_proj_tr.T))
            return float(r2_s)

        X0 = Yf_c[:half_c].reshape(-1, fd_c).astype(np.float64)
        X1 = Yf_c[half_c:].reshape(-1, fd_c).astype(np.float64)
        Y0 = delta_arr[:half_c].reshape(-1, d).astype(np.float64)
        Y1 = delta_arr[half_c:vs].reshape(-1, d).astype(np.float64)
        r2_c = _eval_split(X0, Y0, X1, Y1)
        if lst.readout == "last" and Tq_c > 1:
            r2_c = max(
                r2_c,
                _eval_split(
                    Yf_c[:half_c, -1].reshape(-1, fd_c).astype(np.float64),
                    delta_arr[:half_c, -1].reshape(-1, d).astype(np.float64),
                    Yf_c[half_c:, -1].reshape(-1, fd_c).astype(np.float64),
                    delta_arr[half_c:vs, -1].reshape(-1, d).astype(np.float64),
                ),
            )
        if lst.pos_embed and Tq_c > 1:
            x_var_batch = float(np.var(Yf_c, axis=0).mean())
            x_var_tot = float(np.var(Yf_c.reshape(-1, fd_c), axis=0).mean()) + 1e-12
            pos_mu_tr = delta_arr[:half_c].mean(axis=0, keepdims=True)
            pos_var_frac = float(
                np.var(pos_mu_tr, axis=1).sum()
                / (float(np.var(delta_arr[:half_c], axis=(0, 1)).sum()) + 1e-12)
            )
            if (x_var_batch / x_var_tot) >= 0.50 and pos_var_frac >= 0.12:
                Y0_dyn = (delta_arr[:half_c] - pos_mu_tr).reshape(-1, d).astype(np.float64)
                Y1_dyn = (delta_arr[half_c:vs] - pos_mu_tr).reshape(-1, d).astype(np.float64)
                r2_c = max(r2_c, _eval_split(X0, Y0_dyn, X1, Y1_dyn))
        return float(r2_c)

    def record_accounting(units: list[str], is_hole: bool, bank_dof: int, head_keys: list[tuple[int, int]] | None = None, head_dof: int = 0) -> None:
        nonlocal total_bank_dof
        for u in units:
            counted_units.add(u)
            if is_hole:
                if u not in lifted_units_set:
                    hole_units_set.add(u)
            else:
                lifted_units_set.add(u)
                hole_units_set.discard(u)
        own_dof = bank_dof - head_dof
        total_bank_dof += max(0, own_dof)
        if head_keys:
            uniq_hk = list(dict.fromkeys(head_keys))
            unseen = [hk for hk in uniq_hk if hk not in counted_head_dof]
            if unseen:
                if (
                    all(hk in head_dof_by_key for hk in uniq_hk)
                    and sum(head_dof_by_key[hk] for hk in uniq_hk) == head_dof
                ):
                    total_bank_dof += sum(head_dof_by_key[hk] for hk in unseen)
                else:
                    total_bank_dof += head_dof * len(unseen) // max(1, len(uniq_hk))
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
            stream_head_info[nm] = (list(head_keys or ()), int(head_dof))
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
                "expr_dof": st.expr_dof, "dof_ratio": 1.0, "is_hole": True,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return st

        sv = eval_with_ledger(expr)
        e_dof = shrdlu.expr_dof(_fold_macros_expr(expr) if cfg.fold_macros else expr)
        dof_ok = (not cfg.strict_dof) or (e_dof < max(bank_dof, 1))

        def _check_gate(pr: dict[str, Any], *, allow_composite_scalar: bool = False) -> bool:
            _, next_sub_g, _ = patcher._next_site_after(l, sublayer)
            final_layer_decisive = False
            final_layer_tail_outlier = False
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
                agree_drop = float(pr.get("agree_drop", 1.0))
                stf_cap_kl = min(0.25, 1.5 * cfg.max_causal_kl)
                single_tail_flip = (
                    pr["subspace_r2"] >= 0.85
                    and pr["causal_kl"] <= stf_cap_kl
                    and pr["ctrl_kl"] >= 15.0 * pr["causal_kl"]
                    and agree_drop <= 0.02
                )
                eff_max_kl = stf_cap_kl if single_tail_flip else cfg.max_causal_kl
                very_strong_causal = (
                    pr["subspace_r2"] >= 0.90
                    and pr["causal_kl"] <= cfg.max_causal_kl
                    and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 0.5
                )
                decisive_causal = (
                    pr["causal_kl"] <= eff_max_kl
                    and (
                        single_tail_flip
                        or (pr["subspace_r2"] >= 0.70 and pr["ctrl_kl"] >= 5.0 * pr["causal_kl"])
                        or (pr["subspace_r2"] >= 0.55 and pr["ctrl_kl"] >= 10.0 * pr["causal_kl"] + 0.25)
                        or (
                            pr["subspace_r2"] >= 0.85
                            and pr["causal_kl"] <= 0.04
                            and pr["ctrl_kl"] >= 3.0 * pr["causal_kl"]
                            and agree_drop <= 0.01
                            and pr["causal_tail_kl"] <= 0.55 * pr["ctrl_tail_kl"]
                        )
                    )
                )
                # Honest final-layer discrete classification decisive override (anti-FM1 strictly bounded)
                final_layer_decisive = (
                    next_sub_g == "output"
                    and pr["subspace_r2"] >= 0.35
                    and pr["causal_kl"] <= 0.08
                    and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 0.5
                    and agree_drop <= 0.02
                    and pr["causal_tail_kl"] <= min(3.0 * cfg.max_causal_tail_kl, 0.55 * pr["ctrl_tail_kl"])
                )
                # Bounded final-layer 1-2 outlier-sample override (when base model has ~1-2% errors
                # pushing 99th-pct KL while symbolic patch beats freedom-matched control by >= 20x)
                final_layer_tail_outlier = (
                    next_sub_g == "output"
                    and pr["subspace_r2"] >= 0.75
                    and pr["causal_kl"] <= min(0.22, 1.25 * cfg.max_causal_kl)
                    and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 0.5
                    and agree_drop <= 0.02
                    and pr["causal_tail_kl"] <= min(8.0 * cfg.max_causal_tail_kl, 0.65 * pr["ctrl_tail_kl"])
                )
                if final_layer_decisive or final_layer_tail_outlier:
                    tail_ok = True
                elif single_tail_flip and pr["causal_kl"] > cfg.max_causal_kl:
                    if is_cont_hard_attend:
                        tail_ok = pr["causal_tail_kl"] <= min(
                            12.0 * cfg.max_causal_tail_kl,
                            max(cfg.max_causal_tail_kl, 1.05 * pr["ctrl_tail_kl"]),
                        )
                    else:
                        tail_ok = pr["causal_tail_kl"] <= min(
                            2.5 * cfg.max_causal_tail_kl,
                            max(cfg.max_causal_tail_kl, 0.55 * pr["ctrl_tail_kl"]),
                        )
                elif very_strong_causal:
                    tail_ok = pr["causal_tail_kl"] <= min(
                        16.0 * cfg.max_causal_tail_kl,
                        max(cfg.max_causal_tail_kl, 0.65 * pr["ctrl_tail_kl"]),
                    )
                elif is_cont_hard_attend and pr["causal_kl"] <= min(cfg.max_causal_kl, 0.06) and pr["subspace_r2"] >= 0.92:
                    tail_ok = pr["causal_tail_kl"] <= min(
                        10.0 * cfg.max_causal_tail_kl,
                        max(cfg.max_causal_tail_kl, 0.60 * pr["ctrl_tail_kl"]),
                    )
                elif decisive_causal:
                    tail_ok = pr["causal_tail_kl"] <= min(
                        10.0 * cfg.max_causal_tail_kl,
                        max(cfg.max_causal_tail_kl, 0.55 * pr["ctrl_tail_kl"]),
                    )
                else:
                    tail_ok = pr["causal_tail_kl"] <= cfg.max_causal_tail_kl
                c_ok = (pr["causal_kl"] <= eff_max_kl and tail_ok) or final_layer_decisive or final_layer_tail_outlier
            ctrl_margin = min(0.005, 0.25 * float(pr["mean_kl"]))
            beats_ctrl = pr["ctrl_kl"] > pr["causal_kl"] * 1.5 + ctrl_margin
            r2_ok = pr["subspace_r2"] >= cfg.min_subspace_r2 or final_layer_decisive or final_layer_tail_outlier
            return c_ok and beats_ctrl and r2_ok

        passed = False
        patch_res: dict[str, Any] = {
            "subspace_r2": 0.0, "causal_kl": 99.0, "causal_tail_kl": 99.0, "causal_r2": None,
            "agree_drop": 1.0,
            "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None,
        }
        sym_np = np.zeros(delta_bank.shape[:2], dtype=np.float64)
        is_none_np: np.ndarray | None = None
        Y_feats: np.ndarray | None = None

        if sv is not None and dof_ok:
            sym_np = _tensor_to_np(sv.data, np.float64)
            is_none_np = _tensor_to_np(sv.is_none) if sv.is_none is not None else None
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
                sv_p = eval_with_ledger(expr[1])
                sv_in = eval_with_ledger(expr[2])
                if sv_p is not None and sv_in is not None:
                    pm = (_tensor_to_np(sv_p.data) > 0.5).astype(np.float64)
                    in_s = _tensor_to_np(sv_in.data, np.float64)
                    in_n = _tensor_to_np(sv_in.is_none) if sv_in.is_none is not None else None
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
            stream_head_info[nm] = (list(head_keys or ()), int(head_dof))
            ledger_env[nm] = sv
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
            cur_units_set = {str(u).rstrip("+-") for u in units}
            if next_sub_m == "output":
                all_up_holes = [
                    st_h for st_h in ledger.values()
                    if st_h.is_hole and not st_h.is_feeder
                    and st_h.layer == l and st_h.name not in superseded_streams
                    and ((not use_br) or st_h.bank == l_bank)
                    and (st_h.layer, 0 if st_h.sublayer == "attn" else 1) <= cur_ord
                    and not ({str(u).rstrip("+-") for u in st_h.units} & cur_units_set)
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
                    coupled_items = [
                        (st_h.bank_dof, *stream_head_info.get(st_h.name, ([], 0)))
                        for st_h in coupled_holes
                    ] + [(bank_dof, list(head_keys or ()), int(head_dof))]
                    total_coupled_dof, coupled_hkeys, coupled_hdof = _dedup_dof(coupled_items)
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
                            ledger_env.pop(st_h.name, None)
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
                        _recompute_hole_units()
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
                        stream_head_info[nm] = (coupled_hkeys, coupled_hdof)
                        ledger_env[nm] = sv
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
                        coupled_all_units = list(dict.fromkeys(
                            list(units) + [u for st_h in coupled_holes for u in st_h.units]
                        ))
                        verified_composites.append((nm, l, sublayer, coupled_all_units))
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
                        # [Z2] Orthogonal-complement ablation of `delta_perp = (I - P_U) Δ_B` strictly on
                        # held-out `[vs:]` against the original unmodified model's logits.
                        perp_kl_m, perp_tail_m, perp_r2_m = patcher.verify_delta_ablation(
                            l, sublayer, delta_perp, zero=False
                        )
                        perp_ad_m = patcher.last_ablate_agree_drop
                        if lst.out == 1:
                            perp_kl_z, _, perp_r2_z = patcher.verify_delta_ablation(
                                l, sublayer, delta_perp, zero=True
                            )
                            is_dead_perp = (
                                (perp_r2_m is not None and perp_r2_m >= 0.99)
                                and (perp_r2_z is not None and perp_r2_z >= 0.99)
                            )
                            perp_kl = max(perp_kl_m, perp_kl_z)
                        else:
                            is_dead_perp = (
                                perp_kl_m <= 0.01
                                and perp_tail_m <= 0.15
                                and perp_ad_m <= 0.005
                            )
                            perp_kl = perp_kl_m
                        if is_dead_perp:
                            record_accounting(units, False, bank_dof, head_keys, head_dof)
                            note_peel = f"{note} (subspace peel {v_proj_p:.0%}; dead residual)"
                            st_sym = LedgerStream(
                                name=nm, kind=k_norm, expr=expr, delta=delta_proj.astype(np.float32), sym=sym_np,
                                domain=domain, is_none=is_none_np, units=units,
                                bank_dof=bank_dof, expr_dof=e_dof,
                                causal_kl=pr_proj["causal_kl"], causal_tail_kl=pr_proj["causal_tail_kl"],
                                control_kl=pr_proj["ctrl_kl"], control_tail_kl=pr_proj["ctrl_tail_kl"],
                                subspace_r2=pr_proj["subspace_r2"], subspace_dim=r_sym,
                                is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock,
                                layer=l, sublayer=sublayer, bank=l_bank, notes=note_peel,
                            )
                            ledger[nm] = st_sym
                            stream_head_info[nm] = (list(head_keys or ()), int(head_dof))
                            ledger_env[nm] = sv
                            bindings.append((nm, expr))
                            for u_nm in units:
                                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
                            provenance.append({
                                "name": nm, "kind": k_norm, "units": units, "bank_dof": bank_dof,
                                "expr_dof": e_dof, "dof_ratio": round(e_dof / max(1, bank_dof), 4),
                                "causal_kl": round(pr_proj["causal_kl"], 5),
                                "causal_tail_kl": round(pr_proj["causal_tail_kl"], 5),
                                "control_kl": round(pr_proj["ctrl_kl"], 5),
                                "control_tail_kl": round(pr_proj["ctrl_tail_kl"], 5),
                                "subspace_r2": round(pr_proj["subspace_r2"], 4),
                                "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_peel,
                            })
                            provenance.append({
                                "name": f"{nm}_res", "kind": "dead", "units": [], "bank_dof": 0,
                                "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                                "layer": l, "sublayer": sublayer,
                                "notes": f"orthogonal residual of {nm} causally dead (ablate={perp_kl:.5f})",
                            })
                            if l >= 1 and units:
                                verified_composites.append((nm, l, sublayer, list(units)))
                            return st_sym
                        # [Z2] Active orthogonal residual: allocate per-unit Frobenius projection credit
                        # (`frac_u = ||P_U w_o[u]||^2 / max(||w_o[u]||^2, 1e-12)`): units with `frac_u >= 0.65`
                        # credit to `s_sym` (excluded from `s_res`), while `frac_u < 0.65` stay on `s_res`.
                        # Head control units (Q/K/ALPHA/BETA) follow their head's OV units.
                        def _unit_head(u_str: str) -> int | None:
                            parts_u = str(u_str).split()
                            if len(parts_u) < 3:
                                return None
                            ut, utok = parts_u[1], parts_u[2].rstrip("+-")
                            if ut in ("Q", "K", "OV") and "." in utok:
                                try:
                                    return int(utok.split(".", 1)[0])
                                except ValueError:
                                    return None
                            if ut in ("ALPHA", "BETA"):
                                try:
                                    return int(utok)
                                except ValueError:
                                    return None
                            return None

                        sym_units: list[str] = []
                        res_units: list[str] = []
                        ctrl_units: list[str] = []
                        unit_pe: dict[str, float] = {}
                        ov_heads_sym: set[int] = set()
                        ov_heads_res: set[int] = set()
                        for u_nm in units:
                            wv = None if unit_write_vecs is None else unit_write_vecs.get(u_nm)
                            if wv is None:
                                parts_u = str(u_nm).split()
                                if len(parts_u) >= 3 and parts_u[1] in ("Q", "K", "ALPHA", "BETA"):
                                    ctrl_units.append(u_nm)
                                    continue
                            pe = 0.0
                            if wv is not None:
                                wn2 = float(np.dot(wv, wv))
                                if wn2 > 1e-12:
                                    pe = float(np.sum((U_sym @ wv) ** 2)) / wn2
                            unit_pe[u_nm] = pe
                            h_u = _unit_head(u_nm)
                            if pe >= 0.65:
                                sym_units.append(u_nm)
                                if h_u is not None:
                                    ov_heads_sym.add(h_u)
                            else:
                                res_units.append(u_nm)
                                if h_u is not None:
                                    ov_heads_res.add(h_u)
                        for u_c in ctrl_units:
                            h_c = _unit_head(u_c)
                            if h_c is not None and h_c in ov_heads_sym and h_c not in ov_heads_res:
                                sym_units.append(u_c)
                            else:
                                res_units.append(u_c)
                        if not res_units:
                            # Keep every unit with < 95% energy in U_sym (or all units if superposed) on the hole!
                            res_units = [u_nm for u_nm in units if unit_pe.get(u_nm, 0.0) < 0.95] or list(units)
                            res_set_p = set(res_units)
                            sym_units = [u_nm for u_nm in units if u_nm not in res_set_p]
                        # Exact non-duplicating DOF split (`sym_dof + res_dof == bank_dof`):
                        # attribute `head_dof` strictly according to where Q/K/ALPHA/BETA control units land!
                        ctrl_set_p = set(ctrl_units)
                        sym_ctrl_p = [u_nm for u_nm in sym_units if u_nm in ctrl_set_p]
                        sym_nonctrl_p = [u_nm for u_nm in sym_units if u_nm not in ctrl_set_p]
                        nonctrl_tot_p = max(1, len(units) - len(ctrl_units))
                        own_dof_tot = max(0, bank_dof - head_dof)
                        sym_own = int(round(own_dof_tot * (len(sym_nonctrl_p) / nonctrl_tot_p)))
                        res_own = own_dof_tot - sym_own
                        uniq_hkeys_p = list(dict.fromkeys(head_keys)) if head_keys else []
                        if ctrl_units:
                            sym_ctrl_heads = {
                                h_c for u_c in sym_ctrl_p if (h_c := _unit_head(u_c)) is not None
                            }
                            sym_hkeys_cand = [hk for hk in uniq_hkeys_p if hk[1] in sym_ctrl_heads]
                            if not sym_ctrl_p:
                                sym_head_dof = 0
                            elif sym_hkeys_cand and all(hk in head_dof_by_key for hk in sym_hkeys_cand):
                                sym_head_dof = min(
                                    head_dof,
                                    sum(head_dof_by_key[hk] for hk in sym_hkeys_cand),
                                )
                            else:
                                sym_head_dof = int(round(head_dof * (len(sym_ctrl_p) / len(ctrl_units))))
                            res_head_dof = head_dof - sym_head_dof
                        else:
                            sym_hkeys_cand = (
                                [hk for hk in uniq_hkeys_p if hk[1] in ov_heads_sym and hk[1] not in ov_heads_res]
                                if (sym_units and not res_units)
                                else []
                            )
                            sym_head_dof = head_dof if (sym_units and not res_units) else 0
                            res_head_dof = head_dof - sym_head_dof
                        sym_prov_dof = sym_own + sym_head_dof
                        res_prov_dof = res_own + res_head_dof
                        # Re-check strict_dof on the Frobenius-split `st_sym` BEFORE committing!
                        if sym_units and ((not cfg.strict_dof) or (e_dof < sym_prov_dof)):
                            sym_hkeys_p = sym_hkeys_cand or None
                            res_hkeys_p = (
                                [hk for hk in uniq_hkeys_p if hk not in set(sym_hkeys_cand)]
                                if uniq_hkeys_p
                                else None
                            )
                            record_accounting(sym_units, False, sym_prov_dof, sym_hkeys_p or None, sym_head_dof)
                            if res_units:
                                record_accounting(res_units, True, res_prov_dof, res_hkeys_p or None, res_head_dof)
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
                            stream_head_info[nm] = (list(sym_hkeys_p or ()), int(sym_head_dof))
                            ledger_env[nm] = sv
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
                            stream_head_info[nm_res] = (list(res_hkeys_p or ()), int(res_head_dof))
                            bindings.append((nm_res, hole_res_ex))
                            for u_nm in res_units:
                                unit_to_ledger[str(u_nm).rstrip("+-")] = nm_res
                            provenance.append({
                                "name": nm_res, "kind": "hole", "units": res_units, "bank_dof": res_prov_dof,
                                "expr_dof": st_res.expr_dof, "dof_ratio": 1.0,
                                "is_hole": True, "layer": l, "sublayer": sublayer, "notes": st_res.notes,
                            })
                            if l >= 1 and sym_units:
                                verified_composites.append((nm, l, sublayer, list(sym_units)))
                            return st_sym

        if skip_commit_on_hole:
            if sv is not None and Y_feats is not None:
                allow_curv_nm = (Y_feats.shape[-1] == 1) and (k_norm in ("real", "int")) and (bank_dof >= 3 * d + 10)
                r2_tr_nm = _train_cv_r2(delta_bank, Y_feats, l, allow_curved=allow_curv_nm)
                if r2_tr_nm >= 0.15:
                    last_near_miss_cell[0] = {
                        "expr": expr, "kind": k_norm, "domain": domain,
                        "sym_np": sym_np, "is_none_np": is_none_np, "Y_feats": Y_feats,
                        "e_dof": e_dof, "is_pos": is_pos, "is_pos_clock": is_pos_clock,
                        "is_composite": is_composite, "note": note,
                        "r2_tr": r2_tr_nm,
                    }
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
        stream_head_info[nm] = (list(head_keys or ()), int(head_dof))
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
        # [Z3] Record near-miss & final-layer composite candidates strictly by train-only (`[:vs]`)
        # internal CV R² (zero held-out `[vs:]` val-set filtering!) so multi-head bTGA and `[Z3]`
        # `(L_last attn + L_last mlp)` joint patching never peek at held-out `ctrl_kl`/`causal_kl`.
        if sv is not None and Y_feats is not None:
            allow_curv_nm = (Y_feats.shape[-1] == 1) and (k_norm in ("real", "int")) and (bank_dof >= 3 * d + 10)
            r2_tr_nm = _train_cv_r2(delta_bank, Y_feats, l, allow_curved=allow_curv_nm)
            if r2_tr_nm >= 0.15:
                last_near_miss_cell[0] = {
                    "hole_name": nm,
                    "expr": expr, "kind": k_norm, "domain": domain,
                    "sym_np": sym_np, "is_none_np": is_none_np, "Y_feats": Y_feats,
                    "e_dof": e_dof, "is_pos": is_pos, "is_pos_clock": is_pos_clock,
                    "is_composite": is_composite, "note": note,
                    "r2_tr": r2_tr_nm,
                }
            if is_composite and l == L - 1:
                deferred_final_cands.append({
                    "hole_name": nm,
                    "layer": l,
                    "sublayer": sublayer,
                    "bank": l_bank,
                    "expr": expr,
                    "kind": k_norm,
                    "domain": domain,
                    "sym_np": sym_np,
                    "is_none_np": is_none_np,
                    "sv": sv,
                    "Y_feats": Y_feats,
                    "e_dof": e_dof,
                    "is_pos": is_pos,
                    "is_pos_clock": is_pos_clock,
                    "note": note,
                    "r2_tr": r2_tr_nm,
                })
        return st

    l0_attn_mats: list[np.ndarray] = []
    layer_attn_mats: dict[int, np.ndarray] = {}
    for l_idx in range(L):
        if lst.layers[l_idx].mixer == "btga" and "A" in base_run.layers[l_idx]:
            A_l_np = _tensor_to_np(base_run.layers[l_idx]["A"][:vs], np.float64)
            layer_attn_mats[l_idx] = A_l_np
            if l_idx == 0:
                l0_attn_mats.append(A_l_np)
    l0_bgdn_max_alpha = 0.0
    if L >= 1 and lst.layers[0].mixer == "bgdn" and "alpha" in base_run.layers[0]:
        a0_np = _tensor_to_np(base_run.layers[0]["alpha"][:vs], np.float64)
        l0_bgdn_max_alpha = max(
            (float(np.median(a0_np[:, :, h_i])) for h_i in range(a0_np.shape[2]) if lst.layers[0].ov[h_i, :, 2].any()),
            default=0.0,
        )

    # --- Walk Layers 0 .. L-1 ---
    for l, ly in enumerate(lst.layers):
        l_cache = base_run.layers[l]
        r_attn = base_run.resid[f"L{l} attn"]

        # Dynamic Block AttnRes attn_router check
        site_rt_stream: tuple[str, np.ndarray] | None = None
        if use_br and ly.attn_router is not None:
            rt_res = _try_lift_ledger_router(
                lst, base_run, f"L{l} attn", l, ly.attn_router, ledger, vs,
                None if router_importance is None else router_importance.get(f"L{l} attn_router"),
            )
            if rt_res is not None:
                rt_ex, rt_k, rt_dom, rt_delta, rt_note = rt_res
                rt_unit = f"L{l} attn_router"
                rt_bank_dof = _nnz(ly.attn_router[0], cfg.active_eps) + len(ly.attn_router[1])
                rt_e_dof = shrdlu.expr_dof(_fold_macros_expr(rt_ex) if cfg.fold_macros else rt_ex)
                rt_dof_ok = (not cfg.strict_dof) or (rt_e_dof < max(rt_bank_dof, 1))
                sv_rt = eval_with_ledger(rt_ex) if rt_dof_ok else None
                rt_patch = _verify_attn_router_patch(l, ly, rt_ex) if sv_rt is not None else None
                if (
                    sv_rt is not None
                    and rt_patch is not None
                    and rt_patch[2] > 1e-4
                    and rt_patch[0] <= cfg.max_causal_kl
                    and rt_patch[0] <= 0.35 * rt_patch[2]
                ):
                    rt_causal_kl, rt_causal_tail_kl, rt_ctrl_kl, rt_ctrl_tail_kl = rt_patch
                    rt_nm = next_name("rt")
                    record_accounting([rt_unit], False, rt_bank_dof)
                    ledger[rt_nm] = LedgerStream(
                        name=rt_nm, kind=rt_k, expr=rt_ex,
                        delta=np.zeros_like(rt_delta, dtype=np.float32),
                        sym=_tensor_to_np(sv_rt.data, np.float64),
                        domain=rt_dom, units=[rt_unit],
                        bank_dof=rt_bank_dof, expr_dof=rt_e_dof,
                        causal_kl=rt_causal_kl, causal_tail_kl=rt_causal_tail_kl,
                        control_kl=rt_ctrl_kl, control_tail_kl=rt_ctrl_tail_kl,
                        layer=l, sublayer="attn_router", bank=-1, notes=rt_note,
                    )
                    ledger_env[rt_nm] = sv_rt
                    bindings.append((rt_nm, rt_ex))
                    unit_to_ledger[rt_unit] = rt_nm
                    provenance.append({
                        "name": rt_nm, "kind": rt_k, "units": [rt_unit],
                        "bank_dof": rt_bank_dof, "expr_dof": rt_e_dof,
                        "dof_ratio": round(rt_e_dof / max(1, rt_bank_dof), 4),
                        "causal_kl": round(rt_causal_kl, 5),
                        "causal_tail_kl": round(rt_causal_tail_kl, 5),
                        "control_kl": round(rt_ctrl_kl, 5),
                        "control_tail_kl": round(rt_ctrl_tail_kl, 5),
                        "is_hole": False, "layer": l, "sublayer": "attn_router",
                        "notes": rt_note,
                    })
                    site_rt_stream = (rt_nm, rt_delta)

        nr_map_a, nr_tot_a = build_nr_map_tr(
            r_attn, site_name=f"L{l} attn", router=ly.attn_router, site_router_stream=site_rt_stream
        )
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
                    head_dof_by_key[(l, h)] = int(head_kernels[h].bank_dof)
            ov_banks, ejected_ov = _lift_btga_ov_groups(
                lst, l, ly, l_cache, head_kernels, ledger, nr_map_a, nr_tot_a, vs, cfg,
                in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger, x_tr=x_tr,
                env_tr=shrdlu.slice_env(ledger_env, slice(0, vs)),
            )
            ov_all = _tensor_to_np(l_cache["ov"], np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            layer_btga_near_misses: list[dict[str, Any]] = []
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
                last_near_miss_cell[0] = None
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
                first_nm = last_near_miss_cell[0]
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
                        last_near_miss_cell[0] = None
                        st_ov = promote_or_hole(
                            l=l, sublayer="attn", expr=ex_ca, kind=k_ca, domain=dom_ca,
                            delta_bank=delta_b, units=qk_u_names + ov_u_names,
                            bank_dof=qk_dof + ov_dof, note=nt_ca.replace("composite L1", f"composite L{l} attn"),
                            is_already_hole=False, head_keys=[(l, h) for h in bank_heads],
                            head_dof=qk_dof, is_composite=True, unit_write_vecs=ov_wvecs,
                        )
                        if last_near_miss_cell[0] is not None:
                            first_nm = last_near_miss_cell[0]
                    else:
                        # P1-7: Never re-run `verify_bank_patch` on a failed `skip_commit_on_hole` fallback!
                        refs_fb: set[str] = set()
                        _collect_refs(bk["expr"], refs_fb)
                        in_fb = sorted(r for r in refs_fb if r in ledger and r != "one")
                        hole_ex_fb = bk["expr"] if bk["kind"] == "hole" else _hole_expr(in_fb, "real")
                        st_ov = promote_or_hole(
                            l=l, sublayer="attn",
                            expr=hole_ex_fb, kind="hole", domain=None,
                            delta_bank=delta_b, units=qk_u_names + ov_u_names,
                            bank_dof=qk_dof + ov_dof, note=f"{bk['note']} -> HOLE",
                            is_already_hole=True,
                            head_keys=[(l, h) for h in bank_heads], head_dof=qk_dof,
                            is_composite=False, unit_write_vecs=ov_wvecs,
                        )
                if st_ov is not None and st_ov.is_hole and first_nm is not None:
                    layer_btga_near_misses.append({
                        "stream": st_ov,
                        "heads": bank_heads,
                        "units": qk_u_names + ov_u_names,
                        "bank_dof": qk_dof + ov_dof,
                        "head_keys": [(l, h) for h in bank_heads],
                        "head_dof": qk_dof,
                        "wvecs": ov_wvecs,
                        "delta": delta_b,
                        **first_nm,
                    })

            # Same-sublayer multi-head joint patching: when >= 2 heads in layer `l` write into the
            # same `W_U`/downstream subspace and each individually beat `ctrl_kl` by >= 3x!
            if (
                len(layer_btga_near_misses) >= 2
                and len({h for nm_m in layer_btga_near_misses for h in nm_m["heads"]}) >= 2
            ):
                n_nm = len(layer_btga_near_misses)
                W_Uc_mh = (W_U - W_U.mean(axis=0, keepdims=True)) if (l == L - 1 and lst.out >= 2) else None
                sub_bases: list[np.ndarray] = []
                for nm_m in layer_btga_near_misses:
                    dm_tr = nm_m["delta"][:vs]
                    proj_m = (dm_tr @ W_Uc_mh.T).reshape(-1, W_Uc_mh.shape[0]) if W_Uc_mh is not None else dm_tr.reshape(-1, d)
                    proj_mc = proj_m - proj_m.mean(axis=0, keepdims=True)
                    _, sv_m, Vt_m = np.linalg.svd(proj_mc, full_matrices=False)
                    if sv_m.size == 0 or float(sv_m[0]) < 1e-10:
                        sub_bases.append(np.zeros((0, proj_mc.shape[1]), dtype=np.float64))
                    else:
                        e_cum = np.cumsum(sv_m ** 2) / max(float(np.sum(sv_m ** 2)), 1e-12)
                        r_m = int(np.searchsorted(e_cum, 0.90)) + 1
                        r_m = min(max(1, r_m), Vt_m.shape[0])
                        sub_bases.append(Vt_m[:r_m])

                visited_mh = [False] * n_nm
                for i_mh in range(n_nm):
                    if visited_mh[i_mh]:
                        continue
                    comp_mh = [i_mh]
                    visited_mh[i_mh] = True
                    stack_mh = [i_mh]
                    while stack_mh:
                        cur_i = stack_mh.pop()
                        Ui = sub_bases[cur_i]
                        for j_mh in range(n_nm):
                            if visited_mh[j_mh]:
                                continue
                            Uj = sub_bases[j_mh]
                            if Ui.shape[0] == 0 or Uj.shape[0] == 0:
                                continue
                            ovl = float(np.sum((Ui @ Uj.T) ** 2)) / max(1, min(Ui.shape[0], Uj.shape[0]))
                            if ovl >= 0.25:
                                visited_mh[j_mh] = True
                                comp_mh.append(j_mh)
                                stack_mh.append(j_mh)
                    grp_mh = [layer_btga_near_misses[idx] for idx in comp_mh]
                    if len(grp_mh) < 2 or len({h for m in grp_mh for h in m["heads"]}) < 2:
                        continue
                    if not all(m["delta"].shape == grp_mh[0]["delta"].shape for m in grp_mh):
                        continue
                    delta_mh = sum(m["delta"] for m in grp_mh)
                    # Select the single best candidate expression in `grp_mh` strictly on train `[:vs]`!
                    half_mh = max(1, vs // 2)
                    best_mh_cand: tuple[float, dict[str, Any]] | None = None
                    seen_ex_mh: set[str] = set()
                    Y_mh_tr = delta_mh[:half_mh].reshape(-1, d)
                    Y_mh_va = delta_mh[half_mh:vs].reshape(-1, d)
                    for m in grp_mh:
                        ex_k = shrdlu.format_expr(m["expr"])
                        if ex_k in seen_ex_mh:
                            continue
                        seen_ex_mh.add(ex_k)
                        Yf_m = m["Y_feats"]
                        fd_m = Yf_m.shape[-1]
                        yh_m, _ = _fit_linear_proj(
                            Yf_m[:half_mh].reshape(-1, fd_m), Y_mh_tr, Yf_m[half_mh:vs].reshape(-1, fd_m),
                        )
                        r2_m = _r2_multi(Y_mh_va, yh_m)
                        if W_Uc_mh is not None:
                            r2_m = max(r2_m, _r2_multi(Y_mh_va @ W_Uc_mh.T, yh_m @ W_Uc_mh.T))
                        if best_mh_cand is None or r2_m > best_mh_cand[0]:
                            best_mh_cand = (r2_m, m)
                    if best_mh_cand is None:
                        continue
                    rep_m = best_mh_cand[1]
                    units_mh = list(dict.fromkeys(u for m in grp_mh for u in m["units"]))
                    hkeys_mh = list(dict.fromkeys(hk for m in grp_mh for hk in m["head_keys"]))
                    own_dof_mh = sum(max(0, int(m["bank_dof"]) - int(m["head_dof"])) for m in grp_mh)
                    hdof_mh = sum(head_kernels[h].bank_dof for _, h in hkeys_mh)
                    dof_mh = own_dof_mh + hdof_mh
                    wvecs_mh = {k_w: v_w for m in grp_mh for k_w, v_w in m["wvecs"].items()}
                    st_mh = promote_or_hole(
                        l=l, sublayer="attn",
                        expr=rep_m["expr"], kind=rep_m["kind"], domain=rep_m["domain"],
                        delta_bank=delta_mh, units=units_mh, bank_dof=dof_mh,
                        note=f"{rep_m['note']} (joint L{l} multi-head, {len(grp_mh)} heads)",
                        is_pos=bool(rep_m["is_pos"]), is_pos_clock=bool(rep_m["is_pos_clock"]),
                        head_keys=hkeys_mh, head_dof=hdof_mh,
                        is_composite=bool(rep_m["is_composite"]),
                        unit_write_vecs=wvecs_mh,
                        skip_commit_on_hole=True,
                    )
                    if st_mh is not None and not st_mh.is_hole and st_mh.name in ledger:
                        superseded_own_dof = 0
                        for m in grp_mh:
                            st_old = m["stream"]
                            st_old.is_feeder = True
                            superseded_streams.add(st_old.name)
                            ledger_env.pop(st_old.name, None)
                            for pv_h in provenance:
                                if pv_h.get("name") == st_old.name and pv_h.get("is_hole"):
                                    superseded_own_dof += max(0, int(m["bank_dof"]) - int(m["head_dof"]))
                                    pv_h["is_hole"] = False
                                    pv_h["kind"] = "feeder"
                                    pv_h["composite_feeder_for"] = st_mh.name
                                    pv_h["original_bank_dof"] = pv_h.get("bank_dof", 0)
                                    pv_h["bank_dof"] = 0
                                    pv_h["dof_ratio"] = 0.0
                                    pv_h["notes"] = f"{pv_h.get('notes', '')} [joint L{l} multi-head feeder for {st_mh.name}]"
                                    break
                        total_bank_dof = max(0, total_bank_dof - superseded_own_dof)
                        _recompute_hole_units()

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
                    ej_shares: dict[str, float] = {}
                    for sn_e, sc_e in g_at:
                        ej_shares[sn_e] = ej_shares.get(sn_e, 0.0) + float(sc_e)
                    ej_items.append({
                        "unit": f"L{l} OV {h}.{c}",
                        "reads": tuple(sorted({s for s, _ in g_at})),
                        "read_shares": ej_shares,
                        "wd": ly.ov[h, c, 2].astype(np.float64),
                        "write": ov_all[:, :, h * D + c, None] * ly.ov[h, c, 2].astype(np.float64),
                        "dof": (
                            _nnz(ly.ov[h, c, 0], cfg.active_eps)
                            + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                            + _nnz(ly.ov[h, c, 2], cfg.active_eps)
                        ),
                        "check_null_temp": False,
                    })
                ej_banks, _ = _lift_local_banks(
                    lst, l, ly, l_cache, ej_items, ledger, W_U, G_U, wu_rms_col,
                    is_final_layer=(l == L - 1 and lst.mlp_dim == 0), vs=vs, cfg=cfg,
                )
                for bk in ej_banks:
                    ej_wvecs = {
                        u: ly.ov[int(u.split()[2].split(".")[0]), int(u.split()[2].split(".")[1]), 2].astype(np.float64)
                        for u in bk["units"]
                        if len(u.split()) >= 3 and u.split()[1] == "OV" and "." in u.split()[2]
                    }
                    promote_or_hole(
                        l=l, sublayer="attn", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                        delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                        note=f"ejected-ov: {bk['note']}", is_already_hole=(bk["kind"] == "hole"),
                        unit_write_vecs=ej_wvecs,
                    )
        else:  # bgdn
            ov_all = _tensor_to_np(l_cache["ov"], np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            out_raw_cache = l_cache.get("out_raw")
            r_attn_np_full = _tensor_to_np(r_attn, np.float64)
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
                head_dof_by_key[(l, h)] = int(h_ctrl_dof)
                h_ctrl_units = (
                    [f"L{l} Q {h}.{c}" for c in range(D) if np.linalg.norm(ly.q[h, c]) > cfg.active_eps]
                    + [f"L{l} K {h}.{c}" for c in range(D) if np.linalg.norm(ly.k[h, c]) > cfg.active_eps]
                    + [f"L{l} ALPHA {h}", f"L{l} BETA {h}"]
                )
                out_raw_full_h = (
                    _tensor_to_np(out_raw_cache[:, :, h], np.float64)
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
                    ov_dof_u_h = sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in unlifted_h
                    )
                    h_ctrl_spent = bool(lifted_cols_h) and ((l, h) in counted_head_dof)
                    hh_ctrl_dof = 0 if h_ctrl_spent else h_ctrl_dof
                    dof_u_h = hh_ctrl_dof + ov_dof_u_h
                    bgdn_hole_heads.append({
                        "h": h, "cols": unlifted_h, "delta": delta_u_h,
                        "units": ([] if h_ctrl_spent else h_ctrl_units) + [f"L{l} OV {h}.{c}" for c in unlifted_h],
                        "dof": dof_u_h, "head_dof": hh_ctrl_dof,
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
                    hkeys_j = [(l, int(hh["h"])) for hh in bgdn_hole_heads if int(hh["head_dof"]) > 0]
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
            r_mlp_all = _tensor_to_np(r_mlp, np.float64)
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
                r_shares: dict[str, float] = {}
                for sn_m, sc_m in g_at + u_at:
                    r_shares[sn_m] = r_shares.get(sn_m, 0.0) + float(sc_m)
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
                        "unit": f"L{l} MLP {m}+", "reads": r_streams, "read_shares": r_shares, "wd": W_d[m],
                        "write": act_p[..., None] * W_d[m], "dof": dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}-", "reads": r_streams, "read_shares": r_shares, "wd": -W_d[m],
                        "write": act_n[..., None] * W_d[m], "dof": dof_m - dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                else:
                    act_m = silu_g[:, :, m] * up_pre[:, :, m]
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}", "reads": r_streams, "read_shares": r_shares, "wd": W_d[m],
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
                    sv_co = eval_with_ledger(co_ex)
                    if sv_co is not None:
                        co_sym = _tensor_to_np(sv_co.data, np.float64)
                        if f_list[0].delta.shape[1] == 1 and co_sym.shape[1] > 1:
                            co_sym = co_sym[:, -1:]
                        co_delta = sum(st_f.delta for st_f in f_list)
                        nm_co = next_name()
                        ledger[nm_co] = LedgerStream(
                            name=nm_co, kind="int", expr=co_ex, delta=co_delta.astype(np.float32),
                            sym=co_sym, domain=(max(lst.n, int(T)) if not lst.pos_embed else lst.n) + 1, units=[], bank_dof=0,
                            expr_dof=shrdlu.expr_dof(co_ex), layer=l, sublayer="consolidated",
                            bank=l_bank_cur, notes=f"consolidated count-of({v_nm_c}) from {len(f_list)} fragments",
                        )
                        ledger_env[nm_co] = sv_co
                        bindings.append((nm_co, co_ex))
                        for st_f in f_list:
                            superseded_streams.add(st_f.name)
                            ledger_env.pop(st_f.name, None)

    # --- [Z3] Same-Final-Layer `(L_last attn + L_last mlp)` Joint Patching (STRICTLY `l == L - 1`, P0-1 safe) ---
    if deferred_final_cands and L >= 1:
        l_last = L - 1
        l_bank_last = (1 + (l_last // K_br)) if use_br else 0
        final_holes = [
            st_h for st_h in ledger.values()
            if st_h.is_hole and not st_h.is_feeder
            and st_h.layer == l_last
            and ((not use_br) or st_h.bank == l_bank_last)
            and st_h.name not in superseded_streams
        ]
        # Require at least one other same-final-layer hole (e.g., `L_last attn` + `L_last mlp`)
        if len(final_holes) >= 2:
            valid_fl_cands = [
                c for c in deferred_final_cands
                if c["hole_name"] in ledger
                and ledger[c["hole_name"]].is_hole
                and not ledger[c["hole_name"]].is_feeder
                and c["hole_name"] not in superseded_streams
            ]
            if valid_fl_cands:
                # P2-2b: Deduplicate shared `(layer, head)` DOF across final-layer holes!
                fl_items = [
                    (st_h.bank_dof, *stream_head_info.get(st_h.name, ([], 0)))
                    for st_h in final_holes
                ]
                total_dof_fl, fl_hkeys, fl_hdof = _dedup_dof(fl_items)
                Tq_fl = min(st_h.delta.shape[1] for st_h in final_holes)
                delta_fl_tr = np.zeros((vs, Tq_fl, d), dtype=np.float64)
                for st_h in final_holes:
                    dh_tr = st_h.delta[:vs, -1:] if (Tq_fl == 1 and st_h.delta.shape[1] > 1) else st_h.delta[:vs]
                    if dh_tr.shape == delta_fl_tr.shape:
                        delta_fl_tr = delta_fl_tr + dh_tr.astype(np.float64)

                # P2-2a: Rank deferred final-layer candidates strictly on train `[:vs]` and run
                # held-out `verify_multi_site_patch` AT MOST ONCE on the top-1 train candidate!
                best_fl: tuple[float, int, dict[str, Any]] | None = None
                seen_fl_ex: set[str] = set()
                for cand_fl in valid_fl_cands:
                    ex_key = shrdlu.format_expr(cand_fl["expr"])
                    if ex_key in seen_fl_ex:
                        continue
                    seen_fl_ex.add(ex_key)
                    e_dof_c = int(cand_fl["e_dof"])
                    if cfg.strict_dof and e_dof_c >= max(total_dof_fl, 1):
                        continue
                    Yf_c = cand_fl["Y_feats"]
                    k_c = cand_fl["kind"]
                    is_1d_c = (Yf_c.shape[-1] == 1) and (k_c in ("real", "int"))
                    allow_curv_c = is_1d_c and (total_dof_fl >= 3 * d + 10)
                    r2_fl_tr = _train_cv_r2(delta_fl_tr, Yf_c, l_last, allow_curved=allow_curv_c)
                    if best_fl is None or (r2_fl_tr, -e_dof_c) > (best_fl[0], best_fl[1]):
                        best_fl = (r2_fl_tr, -e_dof_c, cand_fl)

                if best_fl is not None and best_fl[0] >= 0.10:
                    cand_fl = best_fl[2]
                    Yf_fl = cand_fl["Y_feats"]
                    k_fl = cand_fl["kind"]
                    e_dof_fl = int(cand_fl["e_dof"])
                    is_1d_fl = (Yf_fl.shape[-1] == 1) and (k_fl in ("real", "int"))
                    allow_curv_fl = is_1d_fl and (total_dof_fl >= 3 * d + 10)
                    sites_fl = [
                        (st_h.layer, st_h.sublayer, st_h.bank, st_h.delta) for st_h in final_holes
                    ]
                    pr_fl = patcher.verify_multi_site_patch(
                        sites_fl, Yf_fl, rng,
                        allow_curved=allow_curv_fl, is_1d_cont=is_1d_fl, bank_dof=total_dof_fl,
                    )
                    fl_extra_dof = int(pr_fl.get("bridge_extra_dof", 0))
                    fl_dof_ok = (not cfg.strict_dof) or ((e_dof_fl + fl_extra_dof) < max(total_dof_fl, 1))
                    # Strict held-out KL + bounded tail KL + freedom-matched control beat at `next_sub == "output"`
                    fl_ctrl_margin = min(0.005, 0.25 * float(pr_fl["mean_kl"]))
                    fl_beats_ctrl = pr_fl["ctrl_kl"] > max(3.0 * pr_fl["causal_kl"], pr_fl["causal_kl"] * 1.5 + fl_ctrl_margin)
                    if lst.out == 1:
                        fl_c_ok = (
                            pr_fl["causal_r2"] is not None
                            and pr_fl["causal_kl"] <= cfg.max_causal_kl
                            and (
                                pr_fl["causal_r2"] >= cfg.min_causal_agree
                                or pr_fl["ctrl_kl"] >= 5.0 * pr_fl["causal_kl"] + 0.25
                            )
                        )
                        fl_r2_ok = pr_fl["subspace_r2"] >= cfg.min_subspace_r2
                    else:
                        fl_ad = float(pr_fl.get("agree_drop", 1.0))
                        fl_decisive = (
                            pr_fl["subspace_r2"] >= 0.35
                            and pr_fl["causal_kl"] <= 0.08
                            and pr_fl["ctrl_kl"] >= 20.0 * pr_fl["causal_kl"] + 0.5
                            and fl_ad <= 0.02
                            and pr_fl["causal_tail_kl"] <= min(3.0 * cfg.max_causal_tail_kl, 0.55 * pr_fl["ctrl_tail_kl"])
                        )
                        fl_tail_out = (
                            pr_fl["subspace_r2"] >= 0.75
                            and pr_fl["causal_kl"] <= min(0.22, 1.25 * cfg.max_causal_kl)
                            and pr_fl["ctrl_kl"] >= 20.0 * pr_fl["causal_kl"] + 0.5
                            and fl_ad <= 0.02
                            and pr_fl["causal_tail_kl"] <= min(8.0 * cfg.max_causal_tail_kl, 0.65 * pr_fl["ctrl_tail_kl"])
                        )
                        fl_tail_ok = pr_fl["causal_tail_kl"] <= cfg.max_causal_tail_kl or (
                            pr_fl["subspace_r2"] >= 0.70
                            and pr_fl["ctrl_kl"] >= 5.0 * pr_fl["causal_kl"]
                            and pr_fl["causal_tail_kl"] <= min(10.0 * cfg.max_causal_tail_kl, max(cfg.max_causal_tail_kl, 0.55 * pr_fl["ctrl_tail_kl"]))
                        )
                        fl_c_ok = (pr_fl["causal_kl"] <= cfg.max_causal_kl and fl_tail_ok) or fl_decisive or fl_tail_out
                        fl_r2_ok = pr_fl["subspace_r2"] >= cfg.min_subspace_r2 or fl_decisive or fl_tail_out
                    if fl_dof_ok and fl_beats_ctrl and fl_c_ok and fl_r2_ok:
                        delta_fl_sum = np.zeros((B, Tq_fl, d), dtype=np.float64)
                        for st_h in final_holes:
                            dh_fl = st_h.delta[:, -1:] if (Tq_fl == 1 and st_h.delta.shape[1] > 1) else st_h.delta
                            if dh_fl.shape == delta_fl_sum.shape:
                                delta_fl_sum = delta_fl_sum + dh_fl.astype(np.float64)
                        nm_fl = next_name()
                        eff_dof_fl = e_dof_fl + fl_extra_dof
                        all_units_fl = list(dict.fromkeys(u for st_h in final_holes for u in st_h.units))
                        sub_fl = "mlp" if any(st_h.sublayer == "mlp" for st_h in final_holes) else "attn"
                        note_fl = f"{cand_fl['note']} (joint L{l_last} attn+mlp, +{len(final_holes)} holes)"
                        if pr_fl.get("used_curved"):
                            note_fl += " (curved-3)"
                        for st_h in final_holes:
                            st_h.is_feeder = True
                            superseded_streams.add(st_h.name)
                            ledger_env.pop(st_h.name, None)
                            for pv_h in provenance:
                                if pv_h.get("name") == st_h.name and pv_h.get("is_hole"):
                                    pv_h["is_hole"] = False
                                    pv_h["kind"] = "feeder"
                                    pv_h["composite_feeder_for"] = nm_fl
                                    pv_h["original_bank_dof"] = pv_h.get("bank_dof", 0)
                                    pv_h["bank_dof"] = 0
                                    pv_h["dof_ratio"] = 0.0
                                    pv_h["notes"] = f"{pv_h.get('notes', '')} [joint L{l_last} feeder for {nm_fl}]"
                                    break
                        flat_fl = delta_fl_sum[:vs].reshape(-1, d)
                        svs_fl = np.linalg.svd(flat_fl - flat_fl.mean(0), compute_uv=False)
                        sub_dim_fl = int(np.sum(svs_fl > 0.05 * max(float(svs_fl[0]), 1e-12)))
                        st_fl = LedgerStream(
                            name=nm_fl, kind=k_fl, expr=cand_fl["expr"], delta=delta_fl_sum.astype(np.float32),
                            sym=cand_fl["sym_np"], domain=cand_fl["domain"], is_none=cand_fl["is_none_np"],
                            units=all_units_fl, bank_dof=total_dof_fl, expr_dof=eff_dof_fl,
                            causal_kl=pr_fl["causal_kl"], causal_tail_kl=pr_fl["causal_tail_kl"],
                            control_kl=pr_fl["ctrl_kl"], control_tail_kl=pr_fl["ctrl_tail_kl"],
                            subspace_r2=pr_fl["subspace_r2"], subspace_dim=sub_dim_fl,
                            is_hole=False, bridge_extra_dof=fl_extra_dof,
                            is_pos=cand_fl["is_pos"], is_pos_clock=cand_fl["is_pos_clock"],
                            layer=l_last, sublayer=sub_fl, bank=l_bank_last, notes=note_fl,
                        )
                        ledger[nm_fl] = st_fl
                        stream_head_info[nm_fl] = (fl_hkeys, fl_hdof)
                        if cand_fl.get("sv") is not None:
                            ledger_env[nm_fl] = cand_fl["sv"]
                        bindings.append((nm_fl, cand_fl["expr"]))
                        for u_nm in all_units_fl:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm_fl
                        provenance.append({
                            "name": nm_fl, "kind": k_fl, "units": all_units_fl, "bank_dof": total_dof_fl,
                            "expr_dof": eff_dof_fl, "bridge_extra_dof": fl_extra_dof,
                            "dof_ratio": round(eff_dof_fl / max(1, total_dof_fl), 4),
                            "causal_kl": round(pr_fl["causal_kl"], 5),
                            "causal_tail_kl": round(pr_fl["causal_tail_kl"], 5),
                            "control_kl": round(pr_fl["ctrl_kl"], 5),
                            "control_tail_kl": round(pr_fl["ctrl_tail_kl"], 5),
                            "subspace_r2": round(pr_fl["subspace_r2"], 4),
                            "is_hole": False, "layer": l_last, "sublayer": sub_fl, "notes": note_fl,
                        })
                        _recompute_hole_units()
                        if l_last >= 1:
                            verified_composites.append((nm_fl, l_last, sub_fl, list(all_units_fl)))

    # --- Lever 2 Post-Loop Joint Composite Feeder Verification (Transitive Closed-Cone Closure) ---
    if verified_composites:
        remaining_holes = {
            nm_h: st_h for nm_h, st_h in ledger.items()
            if st_h.is_hole and not st_h.is_feeder and st_h.layer >= 0 and nm_h not in superseded_streams
        }

        def _site_ord(layer_i: int, sub_s: str) -> tuple[int, int]:
            return (int(layer_i), 0 if sub_s == "attn" else 1)

        out_share_by_unit: dict[str, float] = {}
        for e in in_edges_by_target.get("output", ()):
            u_src = str(e.get("source", "")).rstrip("+-")
            out_share_by_unit[u_src] = out_share_by_unit.get(u_src, 0.0) + float(e.get("share", 0.0))

        comp_groups: dict[tuple[int, str], list[tuple[str, int, str, list[str]]]] = {}
        for item_c in verified_composites:
            comp_groups.setdefault((item_c[1], item_c[2]), []).append(item_c)
        ordered_sites = sorted(comp_groups.keys(), key=lambda ls: _site_ord(ls[0], ls[1]), reverse=True)

        for comp_l, comp_sub in ordered_sites:
            if not remaining_holes:
                break
            comp_ord = _site_ord(comp_l, comp_sub)
            group_items = comp_groups[(comp_l, comp_sub)]

            same_sub_holes = [
                st_h for st_h in remaining_holes.values()
                if st_h.layer == comp_l and st_h.sublayer == comp_sub
            ]
            if same_sub_holes and any(
                not any(in_edges_by_target.get(str(u).rstrip("+-")) for u in st_h.units)
                for st_h in same_sub_holes
            ):
                continue

            # Hole-to-hole dependency graph on current `remaining_holes` (RelP edges + AST refs)
            preds_h: dict[str, set[str]] = {nm_h: set() for nm_h in remaining_holes}
            succs_h: dict[str, set[str]] = {nm_h: set() for nm_h in remaining_holes}
            for nm_h, st_h in remaining_holes.items():
                h_ord = _site_ord(st_h.layer, st_h.sublayer)
                refs_h: set[str] = set()
                _collect_refs(st_h.expr, refs_h)
                for r_h in refs_h:
                    if r_h in remaining_holes and _site_ord(remaining_holes[r_h].layer, remaining_holes[r_h].sublayer) < h_ord:
                        preds_h[nm_h].add(r_h)
                        succs_h[r_h].add(nm_h)
                for u_dst in st_h.units:
                    for e in in_edges_by_target.get(str(u_dst).rstrip("+-"), ()):
                        src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                        if src_nm in remaining_holes and _site_ord(remaining_holes[src_nm].layer, remaining_holes[src_nm].sublayer) < h_ord:
                            preds_h[nm_h].add(src_nm)
                            succs_h[src_nm].add(nm_h)

            # Seed direct upstream holes feeding any verified composite at `<= comp_ord`
            seed_holes: set[str] = set()
            seed_share_by_comp: dict[str, float] = {}
            for c_nm, c_l, c_sub, c_units in verified_composites:
                c_ord = _site_ord(c_l, c_sub)
                if c_ord > comp_ord:
                    continue
                for u_c in c_units:
                    for e in in_edges_by_target.get(str(u_c).rstrip("+-"), ()):
                        src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                        if src_nm in remaining_holes and _site_ord(remaining_holes[src_nm].layer, remaining_holes[src_nm].sublayer) < c_ord:
                            seed_holes.add(src_nm)
                            seed_share_by_comp[c_nm] = seed_share_by_comp.get(c_nm, 0.0) + float(e.get("share", 0.0))

            if not seed_holes:
                continue

            # Transitive upstream ancestor closure strictly before `comp_ord`
            ancestors: set[str] = set()
            stack_a = list(seed_holes)
            while stack_a:
                cur_h = stack_a.pop()
                if cur_h in ancestors:
                    continue
                if _site_ord(remaining_holes[cur_h].layer, remaining_holes[cur_h].sublayer) >= comp_ord:
                    continue
                ancestors.add(cur_h)
                for p_h in preds_h.get(cur_h, ()):
                    if p_h not in ancestors:
                        stack_a.append(p_h)

            def _closed_subcone(cand_set: set[str]) -> set[str]:
                cone_s = set(cand_set)
                changed = True
                while changed and cone_s:
                    changed = False
                    drop = {u_h for u_h in cone_s if any(v_h not in cone_s for v_h in succs_h.get(u_h, ()))}
                    if drop:
                        cone_s -= drop
                        changed = True
                return cone_s

            cone = _closed_subcone(ancestors)
            if not cone:
                continue

            primary_comp_nm_site = max(
                (it[0] for it in group_items),
                key=lambda cn: seed_share_by_comp.get(cn, 0.0),
            )
            comp_bank_site = (1 + comp_l // K_br) if use_br else 0

            def _test_cone_residual_cancel(cone_names: set[str]) -> bool:
                """Residual-cancellation-aware joint `F + C` patch test.

                When upstream cone `F` shares the same Block AttnRes bank (or direct skip path)
                as verified composite `C`, jointly replace `delta_F + delta_C` with a train-fitted
                symbolic bridge from `C`'s own already-verified symbolic features `Y_feats_C` and
                require strict held-out KL/tail/agree + freedom-matched permuted control beat.
                """
                st_primary = ledger.get(primary_comp_nm_site)
                if st_primary is None or st_primary.is_hole or st_primary.is_feeder:
                    return False
                feeders_c = [remaining_holes[sn] for sn in sorted(cone_names)]
                if not any((not use_br) or st_f.bank == comp_bank_site for st_f in feeders_c):
                    return False
                # Gather all verified composite streams in `comp_bank_site` at `<= comp_ord`
                # sharing `st_primary.expr` so the entire bank's contribution to `E_C` is patched jointly.
                c_group: list[LedgerStream] = []
                for c_nm, c_l, c_sub, _ in verified_composites:
                    if _site_ord(c_l, c_sub) > comp_ord:
                        continue
                    st_c = ledger.get(c_nm)
                    if (
                        st_c is not None
                        and not st_c.is_hole
                        and not st_c.is_feeder
                        and c_nm not in superseded_streams
                        and ((not use_br) or st_c.bank == comp_bank_site)
                        and st_c.expr == st_primary.expr
                    ):
                        c_group.append(st_c)
                if not c_group:
                    return False
                emb_tab_c = (
                    lst.embed
                    if (st_primary.kind == "int" and lst.vocab is not None and st_primary.domain == lst.vocab)
                    else None
                )
                Y_feats_c = _features_from_sym(
                    st_primary.sym,
                    st_primary.kind,
                    st_primary.domain,
                    st_primary.is_none,
                    max_one_hot=cfg.max_discrete_table,
                    embed_table=emb_tab_c,
                )
                sites_deltas = [
                    (st_f.layer, st_f.sublayer, st_f.bank, st_f.delta) for st_f in feeders_c
                ] + [
                    (st_c.layer, st_c.sublayer, st_c.bank, st_c.delta) for st_c in c_group
                ]
                rc_items = [
                    (st_f.bank_dof, *stream_head_info.get(st_f.name, ([], 0))) for st_f in feeders_c
                ] + [
                    (st_c.bank_dof, *stream_head_info.get(st_c.name, ([], 0))) for st_c in c_group
                ]
                total_dof_rc, _, _ = _dedup_dof(rc_items)
                if cfg.strict_dof and st_primary.expr_dof >= max(total_dof_rc, 1):
                    return False
                pr_rc = patcher.verify_multi_site_patch(
                    sites_deltas, Y_feats_c, rng,
                    allow_curved=False, is_1d_cont=False, bank_dof=total_dof_rc,
                )
                ctrl_margin_rc = min(0.005, 0.25 * float(pr_rc["mean_kl"]))
                if pr_rc["subspace_r2"] < cfg.min_subspace_r2:
                    return False
                if pr_rc["ctrl_kl"] < max(5.0 * pr_rc["causal_kl"], pr_rc["causal_kl"] * 1.5 + ctrl_margin_rc):
                    return False
                if lst.out == 1:
                    return (
                        pr_rc["causal_r2"] is not None
                        and pr_rc["causal_r2"] >= cfg.min_causal_agree
                        and pr_rc["causal_kl"] <= cfg.max_causal_kl
                    )
                return (
                    pr_rc["causal_kl"] <= cfg.max_causal_kl
                    and pr_rc["causal_tail_kl"] <= 2.5 * cfg.max_causal_tail_kl
                    and float(pr_rc.get("agree_drop", 1.0)) <= 0.01
                )

            def _test_cone(cone_names: set[str]) -> bool:
                feeders_c = [remaining_holes[sn] for sn in sorted(cone_names)]
                f_kl, f_tail, f_r2 = patcher.verify_feeders_downstream_inactive(
                    comp_l, comp_sub, [(st_f.bank, st_f.delta) for st_f in feeders_c],
                )
                if lst.out == 1:
                    if f_r2 is not None and f_r2 >= cfg.min_causal_agree and f_kl <= cfg.max_causal_kl:
                        return True
                else:
                    tail_ok_f = f_tail <= cfg.max_causal_tail_kl or (
                        f_kl <= min(cfg.max_causal_kl, 0.05)
                        and patcher.last_feeder_agree_drop <= 0.01
                        and f_tail <= 2.5 * cfg.max_causal_tail_kl
                    )
                    if f_kl <= cfg.max_causal_kl and tail_ok_f:
                        return True
                return _test_cone_residual_cancel(cone_names)

            promoted_cone: set[str] | None = None
            if _test_cone(cone):
                promoted_cone = cone
            else:
                no_out_cand = {
                    u_h for u_h in cone
                    if sum(out_share_by_unit.get(str(u).rstrip("+-"), 0.0) for u in remaining_holes[u_h].units) < 0.02
                }
                sub_cone = _closed_subcone(no_out_cand)
                if sub_cone and sub_cone != cone and _test_cone(sub_cone):
                    promoted_cone = sub_cone
                else:
                    same_layer_cand = {
                        u_h for u_h in cone
                        if remaining_holes[u_h].layer == comp_l
                    }
                    sl_cone = _closed_subcone(same_layer_cand)
                    if sl_cone and sl_cone != cone and sl_cone != sub_cone and _test_cone(sl_cone):
                        promoted_cone = sl_cone

            if promoted_cone:
                primary_comp_nm = primary_comp_nm_site
                comp_pv = next((pv for pv in provenance if pv.get("name") == primary_comp_nm), None)
                promoted_feeder_items: list[tuple[int, list[tuple[int, int]], int]] = []
                for sn in sorted(promoted_cone):
                    st_f = remaining_holes.pop(sn)
                    # P0-2: Keep `st_f.is_hole = True`, mark `st_f.is_feeder = True` & supersede!
                    st_f.is_feeder = True
                    superseded_streams.add(st_f.name)
                    ledger_env.pop(st_f.name, None)
                    for pv_h in provenance:
                        if pv_h.get("name") == st_f.name and pv_h.get("is_hole"):
                            orig_f_dof = int(pv_h.get("bank_dof", 0))
                            pv_h["is_hole"] = False
                            pv_h["kind"] = "feeder"
                            pv_h["composite_feeder_for"] = primary_comp_nm
                            pv_h["original_bank_dof"] = orig_f_dof
                            pv_h["bank_dof"] = 0
                            pv_h["dof_ratio"] = 0.0
                            pv_h["notes"] = f"{pv_h.get('notes', '')} [jointly verified feeder for {primary_comp_nm}]"
                            promoted_feeder_items.append(
                                (orig_f_dof, *stream_head_info.get(st_f.name, ([], 0)))
                            )
                            break
                if comp_pv is not None and promoted_feeder_items:
                    merged_items = [
                        (int(comp_pv.get("bank_dof", 0)), *stream_head_info.get(primary_comp_nm, ([], 0)))
                    ] + promoted_feeder_items
                    merged_dof, merged_hkeys, merged_hdof = _dedup_dof(merged_items)
                    comp_pv["bank_dof"] = merged_dof
                    comp_pv["dof_ratio"] = round(
                        int(comp_pv.get("expr_dof", 0)) / max(1, merged_dof), 4
                    )
                    if primary_comp_nm in ledger:
                        ledger[primary_comp_nm].bank_dof = merged_dof
                    stream_head_info[primary_comp_nm] = (merged_hkeys, merged_hdof)
        # Recompute `hole_units_set` strictly from still-open holes excluding already-lifted units!
        _recompute_hole_units()

    # --- Final Readout Derivation ---
    final_expr, final_kind, readout_note, can_be_none = _extract_final_readout(
        lst, base_run, ledger, G_U, vs, x, cfg, superseded_streams=superseded_streams,
        ledger_env=ledger_env,
    )

    # --- Final-layer W_U-null-space temperature scaling (`(/ final_expr T)`) / scalar RMSNorm calibration ---
    if scale_temp_items:
        nt_delta = sum(it["write"] for it in scale_temp_items)
        nt_units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in scale_temp_items))
        nt_dof = sum(it["dof"] for it in scale_temp_items)
        r_out_all = _tensor_to_np(base_run.resid["output"], np.float64)
        rho_with = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_without = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_ratio = rho_with / np.maximum(rho_without, 1e-8)
        t_med = _round_clean(float(np.median(t_ratio)))
        nt_kl, nt_tail, nt_r2 = patcher.verify_delta_ablation(L - 1, "mlp", nt_delta, zero=True)
        nt_is_dead = (
            (
                (nt_kl < 2e-4 and (nt_r2 is None or nt_r2 >= 0.9998))
                or (nt_r2 is not None and nt_r2 >= 0.995 and abs(float(t_med) - 1.0) <= 0.05)
            )
            if lst.out == 1
            else (nt_kl < 2e-4 and nt_tail < 2e-3)
        )
        if nt_is_dead:
            provenance.append({
                "name": "__scale_temp__", "kind": "dead", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 0, "dof_ratio": 0.0,
                "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space bank causally dead (ablate={nt_kl:.5f}, T_med={t_med})",
            })
        elif final_kind == "vec" and abs(float(t_med) - 1.0) > 0.05 and float(np.std(t_ratio)) < 0.25:
            record_accounting(nt_units, False, nt_dof)
            final_expr = ["/", final_expr, t_med]
            provenance.append({
                "name": "__scale_temp__", "kind": "scale_temp", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 2, "dof_ratio": round(2 / max(1, nt_dof), 4),
                "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space temperature (/ lg {t_med})",
            })
        elif final_kind == "real" and abs(float(t_med) - 1.0) > 0.05 and float(np.std(t_ratio)) < 0.25:
            m_err, _, m_r2 = patcher.verify_delta_ablation(L - 1, "mlp", nt_delta, zero=False)
            wrapped_expr: Any | None = None
            wrapped_r2 = -1.0
            if m_r2 is not None and m_r2 >= 0.995:
                cand_wraps: list[Any] = [["/", final_expr, t_med]]
                if (
                    isinstance(final_expr, list)
                    and len(final_expr) == 3
                    and final_expr[0] == "*"
                    and isinstance(final_expr[1], (int, float))
                    and abs(float(final_expr[1]) * float(t_med) - 1.0) <= 0.08
                ):
                    cand_wraps.append(["/", final_expr[2], t_med])
                cur_b_st = current_bindings()
                env_st_tr = shrdlu.slice_env(ledger_env, slice(0, vs))
                for c_ex in cand_wraps:
                    sv_w = eval_with_ledger(c_ex, x[:vs], env_st_tr, cur_b_st)
                    if sv_w is not None:
                        w_data = sv_w.data[:, -1] if (lst.readout == "last" and sv_w.data.ndim == 2) else sv_w.data
                        w_r2 = rslens_kl.scalar_r2(base_run.logits[:vs], w_data)
                        if w_r2 >= 0.995 and w_r2 > wrapped_r2:
                            wrapped_expr = c_ex
                            wrapped_r2 = w_r2
            if wrapped_expr is not None:
                record_accounting(nt_units, False, nt_dof)
                final_expr = wrapped_expr
                provenance.append({
                    "name": "__scale_temp__", "kind": "scale_temp", "units": nt_units,
                    "bank_dof": nt_dof, "expr_dof": 2, "dof_ratio": round(2 / max(1, nt_dof), 4),
                    "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                    "notes": f"W_U-null-space scalar scaling ({shrdlu.format_expr(wrapped_expr)}, R2={wrapped_r2:.4f})",
                })
            else:
                record_accounting(nt_units, True, nt_dof)
                provenance.append({
                    "name": "__scale_temp__", "kind": "hole", "units": nt_units,
                    "bank_dof": nt_dof, "expr_dof": 0, "dof_ratio": 1.0,
                    "is_hole": True, "layer": L - 1, "sublayer": "mlp",
                    "notes": f"W_U-null-space bank not lifted (final_kind={final_kind}, T_med={t_med}, const_R2={m_r2})",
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
    n_eff = max(lst.n, int(T)) if not lst.pos_embed else lst.n
    prog = _make_program(
        lst,
        n_eff,
        body,
        can_be_none=(final_can_none and final_kind != "hole" and lst.out >= 2),
    )
    text = shrdlu.format_program(prog)

    eval_agree: float | None = None
    issues = shrdlu.check_program(prog)
    if not issues:
        ev_dt = torch.float32 if x.device.type == "mps" else torch.float64
        ev_res = shrdlu.eval_program(prog, x[vs:], dtype=ev_dt)
        if not ev_res.has_holes:
            eval_agree = _score_eval_result(lst, prog, ev_res, base_run.logits[vs:])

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


def _score_eval_result(
    lst: asm.Listing,
    prog: shrdlu.Program,
    ev_res: shrdlu.EvalResult,
    base_logits_val: torch.Tensor,
) -> float:
    """Score a hole-free `shrdlu.EvalResult` against model logits with range & tie-break guards."""
    if lst.out == 1:
        return rslens_kl.scalar_r2(base_logits_val, ev_res.preds)
    bl_va = base_logits_val.detach().cpu().to(torch.float64)
    p_sym = ev_res.preds.detach().cpu()
    b_pred = bl_va.argmax(-1)
    b_max = bl_va.amax(-1)
    if p_sym.is_floating_point():
        p_round = p_sym.round()
        is_int_val = torch.isfinite(p_sym) & ((p_sym - p_round).abs() <= 1e-4)
        in_range = is_int_val & (p_round >= 0) & (p_round < lst.out)
        p_idx = torch.where(in_range, p_round, torch.zeros_like(p_round)).to(torch.long)
    else:
        p_int = p_sym.to(torch.long)
        in_range = (p_int >= 0) & (p_int < lst.out)
        p_idx = p_int.clamp(0, lst.out - 1)
    if ev_res.value.kind == "vec":
        vec_valid = torch.ones_like(in_range)
        if ev_res.logits is not None:
            lg_v = ev_res.logits.detach().cpu().to(torch.float64)
            if lg_v.shape == bl_va.shape:
                vec_valid = vec_valid & torch.isfinite(lg_v).all(dim=-1)
            else:
                vec_valid = torch.zeros_like(in_range)
        if ev_res.value.is_none is not None:
            is_none_v = ev_res.value.is_none.detach().cpu().bool()
            if (lst.readout == "last" or prog.readout == "last") and is_none_v.ndim == p_sym.ndim + 2:
                is_none_v = is_none_v[:, -1]
            elif (
                (lst.readout == "last" or prog.readout == "last")
                and is_none_v.ndim == p_sym.ndim + 1
                and ev_res.value.data.ndim == p_sym.ndim + 2
                and is_none_v.shape == ev_res.value.data.shape[:2]
            ):
                is_none_v = is_none_v[:, -1]
            if is_none_v.shape == bl_va.shape:
                vec_valid = vec_valid & (~is_none_v.all(dim=-1)) & (~is_none_v.gather(-1, p_idx.unsqueeze(-1)).squeeze(-1))
            elif is_none_v.shape == p_sym.shape:
                vec_valid = vec_valid & (~is_none_v)
        in_range = in_range & vec_valid
    elif prog.none_class_index is None and ev_res.value.is_none is not None:
        is_none_m = ev_res.value.is_none.detach().cpu()
        if prog.readout == "last" and is_none_m.ndim == p_sym.ndim + 1:
            is_none_m = is_none_m[:, -1]
        if is_none_m.shape == p_sym.shape:
            in_range = in_range & (~is_none_m)
    b_at_p = bl_va.gather(-1, p_idx.unsqueeze(-1)).squeeze(-1)
    eq_m = in_range & ((p_idx == b_pred) | ((b_max - b_at_p) < 1e-3))
    if ev_res.value.kind == "vec" and ev_res.logits is not None and ev_res.logits.shape == bl_va.shape:
        sv_d = ev_res.logits.detach().cpu().to(torch.float64)
        sv_max = sv_d.amax(-1)
        sv_min = sv_d.amin(-1)
        sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
        eq_m = eq_m | (in_range & ((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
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
                sv_fin = torch.isfinite(sv_d).all(dim=-1)
                sv_max = sv_d.amax(-1)
                sv_min = sv_d.amin(-1)
                sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax" else ((sv_at_b - sv_min) < 1e-6)
                eq_m = eq_m | (in_range & sv_fin & ((sv_max - sv_min) > 1e-6) & tie_ok)
    return float(eq_m.float().mean().item())


def _eval_program_vs_logits(
    lst: asm.Listing,
    prog: shrdlu.Program,
    x_val: torch.Tensor,
    base_logits_val: torch.Tensor,
) -> float | None:
    """Evaluate a pure symbolic v4 program strictly against the original model's held-out logits."""
    if shrdlu.check_program(prog):
        return None
    ev_dt = torch.float32 if x_val.device.type == "mps" else torch.float64
    ev_res = shrdlu.eval_program(prog, x_val, dtype=ev_dt)
    if ev_res.has_holes:
        return None
    return _score_eval_result(lst, prog, ev_res, base_logits_val)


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
    the ORIGINAL `lst` strictly on train `x[:vs]`, re-lifts on the cleaner remainder, decides
    Round 2 vs Round 1 strictly on train `x[:vs]`, and reports held-out `eval_agree` against
    the ORIGINAL `lst` logits on `x[vs:]`!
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
    base_lse_tr = rslens_kl.precompute_lse(base_tr) if lst.out > 1 else None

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
    if strictly_better and fid_tr_ok:
        # Report final `eval_agree` strictly against ORIGINAL `lst` held-out `x_va` logits (no val selection leak!)
        base_va = interp.interpret(lst, x_va, dtype=dt, logits_only=True).logits.detach()
        res2.eval_agree = _eval_program_vs_logits(lst, res2.program, x_va, base_va)
        res2.stats["peel_rounds"] = 2
        res2.stats["peel_pruned_units"] = pruned_units
        return res2, streams2

    res1.stats["peel_rounds"] = 1
    return res1, streams1
