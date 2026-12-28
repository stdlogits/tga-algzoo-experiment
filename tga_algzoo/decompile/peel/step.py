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
from tga_algzoo.decompile.lifters.btga import _strict_past_kv_match
from tga_algzoo.etaoin import asm, interp
from tga_algzoo.runtime import resolve_eval_device_dtype
from tga_algzoo.shrdlu import opt as shrdlu_opt

from .bridges import (
    PeelConfig,
    PeeledCircuit,
    SiteBridge,
    _build_site_metric_factors,
    _call_eval_bindings_env,
    _draft_stats_from_hidden,
    _draft_top1_and_margin_from_hidden,
    _draft_top1_from_hidden,
    _effective_probe_max_kl_inc,
    _effective_recruit_r2,
    _effective_subspace_r2,
    _effective_tier1_r2,
    _eval_tok_proj_features,
    _eval_vec_ema_proj_features,
    _extract_bank_Wo_basis,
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
    _margin_pred_mask,
    _match_vec_ema_onehot,
    _precompute_lse,
    _resolve_kl_budget_from_entropy,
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
    _check_mean_ablate_beat,
    _commit_circuit_if_cum_ok,
    _commit_circuits_batched,
    _ensure_prep_orig,
)
from .prune import (
    _parse_router_unit,
    _refresh_prep_rem_layers,
    _unit_site,
    _units_dof,
    _zero_ablate_map,
    _zero_units_in_listing,
    _zero_units_inplace,
)
from .search import (
    _bank_act_and_W_from_run,
    _bank_delta_from_run,
    _bank_delta_from_run_tensor,
    bounded_circuit_search,
    find_hotspots,
)


def _clone_ast(node: Any) -> Any:
    """Iteratively deep-copy nested list ASTs without hitting Python recursion limits."""
    if not isinstance(node, list):
        return node if isinstance(node, (str, int, float, bool, type(None))) else copy.deepcopy(node)
    root: list[Any] = [None] * len(node)
    stack: list[tuple[list[Any], int, Any]] = [(root, i, item) for i, item in enumerate(node)]
    while stack:
        dst, idx, cur = stack.pop()
        if isinstance(cur, list):
            nxt: list[Any] = [None] * len(cur)
            dst[idx] = nxt
            for j, item in enumerate(cur):
                stack.append((nxt, j, item))
        elif isinstance(cur, (str, int, float, bool, type(None))):
            dst[idx] = cur
        else:
            dst[idx] = copy.deepcopy(cur)
    return root


def _subst_expr(expr: Any, subst_map: dict[str, Any], *, bound: frozenset[str] = frozenset()) -> Any:
    """Capture-avoiding iterative AST substitution replacing free symbols in `subst_map` with AST expressions."""
    root_box: list[Any] = [None]
    stack: list[tuple[list[Any], int, Any, frozenset[str]]] = [(root_box, 0, expr, bound)]
    while stack:
        dst, idx, node, cur_b = stack.pop()
        if isinstance(node, str):
            if node not in cur_b and node in subst_map:
                dst[idx] = _clone_ast(subst_map[node])
            else:
                dst[idx] = node
            continue
        if not isinstance(node, list) or not node:
            dst[idx] = _clone_ast(node)
            continue
        h = node[0]
        if h == "?":
            if len(node) == 3 and isinstance(node[1], list) and node[1][:1] == ["from"]:
                from_args = node[1][1:]
                from_out: list[Any] = ["from"] + [None] * len(from_args)
                dst[idx] = ["?", from_out, _clone_ast(node[2])]
                for j, a in enumerate(from_args):
                    stack.append((from_out, j + 1, a, cur_b))
            else:
                dst[idx] = _clone_ast(node)
            continue
        if h == "define" and len(node) == 3:
            out_def: list[Any] = ["define", node[1], None]
            dst[idx] = out_def
            stack.append((out_def, 2, node[2], cur_b))
            continue
        if h in ("let", "let*") and len(node) >= 3 and isinstance(node[1], list):
            cur = cur_b
            binds_out: list[Any] = []
            for b in node[1]:
                if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                    pair_out: list[Any] = [b[0], None]
                    binds_out.append(pair_out)
                    stack.append((pair_out, 1, b[1], cur if h == "let*" else cur_b))
                    cur = cur | {b[0]}
            body = node[2:]
            out_let: list[Any] = [h, binds_out] + [None] * len(body)
            dst[idx] = out_let
            for j, e in enumerate(body):
                stack.append((out_let, j + 2, e, cur))
            continue
        if h == "vec-of" and len(node) == 3 and isinstance(node[1], list) and len(node[1]) == 2:
            iv, bnd = node[1]
            hdr_out: list[Any] = [iv, None]
            out_v: list[Any] = ["vec-of", hdr_out, None]
            dst[idx] = out_v
            stack.append((hdr_out, 1, bnd, cur_b))
            stack.append((out_v, 2, node[2], cur_b | {iv}))
            continue
        if h in ("attend", "attend~") and len(node) in (4, 5) and isinstance(node[1], list) and len(node[1]) == 1:
            jv = node[1][0]
            sub = cur_b | {jv}
            out_att: list[Any] = [h, [jv], None, None] if len(node) == 4 else [h, [jv], None, None, None]
            dst[idx] = out_att
            stack.append((out_att, 2, node[2], sub))
            stack.append((out_att, 3, node[3], sub))
            if len(node) == 5:
                stack.append((out_att, 4, node[4], cur_b))
            continue
        if h == "at" and len(node) == 3:
            out_at: list[Any] = ["at", node[1], None]
            dst[idx] = out_at
            stack.append((out_at, 2, node[2], cur_b))
            continue
        if h == "cond":
            out_cond: list[Any] = ["cond"] + [None] * (len(node) - 1)
            dst[idx] = out_cond
            for j, cl in enumerate(node[1:]):
                if isinstance(cl, list) and len(cl) == 2:
                    cl_out: list[Any] = ["else" if cl[0] == "else" else None, None]
                    out_cond[j + 1] = cl_out
                    if cl[0] != "else":
                        stack.append((cl_out, 0, cl[0], cur_b))
                    stack.append((cl_out, 1, cl[1], cur_b))
                else:
                    out_cond[j + 1] = _clone_ast(cl)
            continue
        if h == "case" and len(node) >= 3:
            out_case: list[Any] = ["case", None] + [None] * (len(node) - 2)
            dst[idx] = out_case
            stack.append((out_case, 1, node[1], cur_b))
            for j, cl in enumerate(node[2:]):
                if isinstance(cl, list) and len(cl) == 2:
                    cl_out = [_clone_ast(cl[0]), None]
                    out_case[j + 2] = cl_out
                    stack.append((cl_out, 1, cl[1], cur_b))
                else:
                    out_case[j + 2] = _clone_ast(cl)
            continue
        out_gen: list[Any] = [h] + [None] * (len(node) - 1)
        dst[idx] = out_gen
        for j, a in enumerate(node[1:]):
            stack.append((out_gen, j + 1, a, cur_b))
    return root_box[0]


def _extract_draft_stat_pred(
    rule_expr: Any,
    meta_dict: dict[str, Any],
) -> tuple[str, tuple[str, float]] | None:
    """Extract `(stat_kind, (op, tau))` (`stat_kind` in `'margin'|'entropy'`) for `r-confidence`."""
    _ops = (">", ">=", "<", "<=")
    e_op = meta_dict.get("entropy_op")
    e_tau = meta_dict.get("entropy_tau")
    if isinstance(e_op, str) and e_op in _ops and isinstance(e_tau, (int, float)) and not isinstance(e_tau, bool):
        return ("entropy", (e_op, float(e_tau)))
    sk_meta = meta_dict.get("draft_stat_kind") or meta_dict.get("stat_kind")
    s_op = meta_dict.get("stat_op") or meta_dict.get("margin_op")
    s_tau = meta_dict.get("stat_tau") if meta_dict.get("stat_tau") is not None else meta_dict.get("margin_tau")
    if isinstance(s_op, str) and s_op in _ops and isinstance(s_tau, (int, float)) and not isinstance(s_tau, bool):
        kind_s = "entropy" if sk_meta == "entropy" else "margin"
        return (kind_s, (s_op, float(s_tau)))
    _flip = {">": "<", ">=": "<=", "<": ">", "<=": ">="}

    def _walk(node: Any) -> tuple[str, tuple[str, float]] | None:
        if not isinstance(node, list) or not node:
            return None
        if len(node) == 3 and isinstance(node[0], str) and node[0] in _flip:
            if node[1] in ("draft-margin", "draft-entropy") and isinstance(node[2], (int, float)) and not isinstance(node[2], bool):
                return ("entropy" if node[1] == "draft-entropy" else "margin", (node[0], float(node[2])))
            if node[2] in ("draft-margin", "draft-entropy") and isinstance(node[1], (int, float)) and not isinstance(node[1], bool):
                return ("entropy" if node[2] == "draft-entropy" else "margin", (_flip[node[0]], float(node[1])))
        for sub in node[1:]:
            got = _walk(sub)
            if got is not None:
                return got
        return None

    return _walk(rule_expr)


def _extract_margin_pred(rule_expr: Any, meta_dict: dict[str, Any]) -> tuple[str, float] | None:
    """Extract `(op, tau)` for `r-confidence` from `meta_dict` or AST `[op, 'draft-margin'|'draft-entropy', tau]`."""
    got = _extract_draft_stat_pred(rule_expr, meta_dict)
    return got[1] if got is not None else None


_STRUCTURAL_EXEMPT_KINDS: frozenset[str] = frozenset({
    "induction", "dup-copy", "bos", "bos-sink", "pos", "position",
    "r-refine", "r-confidence", "copy-suppress",
    "bgdn-ema", "vec-ema", "ema", "subspace-bank", "router",
    "copy", "prev-tok", "latch", "count",
})
_PLAIN_LEXICAL_KINDS: frozenset[str] = frozenset({
    "mlp-feature", "ov-feature", "bgdn-feature", "bgdn-conv",
    "mlp-rule", "coop-rule", "poly-branch", "polysemantic", "poly-split",
})
_STRUCTURAL_AST_HEADS: frozenset[str] = frozenset({
    "ema", "scan~", "lookup-last", "attend", "attend~", "latch", "count", "prev", "cur-pos",
})


def _expr_has_structural_primitive(expr: Any) -> bool:
    """Return True if `expr` references `pos` or a stateful/attention/EMA primitive."""
    if expr == "pos":
        return True
    if not isinstance(expr, list) or not expr:
        return False
    if isinstance(expr[0], str) and expr[0] in _STRUCTURAL_AST_HEADS:
        return True
    return any(_expr_has_structural_primitive(a) for a in expr[1:])


def _is_plain_lexical_kind(kind_pv: str, expr: Any, deps: set[str]) -> bool:
    """True for uncomposed plain lexical features that Pass-1 backbone mode gates at `backbone_lexical_r2`."""
    if kind_pv in _STRUCTURAL_EXEMPT_KINDS or deps:
        return False
    if kind_pv not in _PLAIN_LEXICAL_KINDS:
        return False
    return not _expr_has_structural_primitive(expr)


def _valid_site_units(rem_lst: asm.Listing, units: list[str]) -> tuple[tuple[int, str], list[str]] | None:
    """Validate that `units` are valid OV/MLP units at a single `(layer, sublayer)` and return deduplicated list."""
    seen: set[str] = set()
    valid_u: list[str] = []
    site: tuple[int, str] | None = None
    for u_raw in units:
        u = str(u_raw).rstrip("+-")
        if u in seen:
            continue
        st = _unit_site(u)
        if st is None:
            continue
        l_u, ssub = st
        if not (0 <= l_u < rem_lst.n_layers):
            continue
        ly = rem_lst.layers[l_u]
        parts = u.split()
        if ssub == "attn" and "." in parts[2]:
            h_u, c_u = (int(z) for z in parts[2].split(".", 1))
            if not (0 <= h_u < ly.heads and 0 <= c_u < ly.head_dim):
                continue
        elif ssub == "mlp":
            m_u = int(parts[2])
            if not (0 <= m_u < ly.mlp.shape[0]):
                continue
        else:
            continue
        if site is None:
            site = st
        elif site != st:
            return None
        seen.add(u)
        valid_u.append(u)
    if site is None or not valid_u:
        return None
    return site, valid_u


def _bank_act_tensor_and_W(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
) -> tuple[torch.Tensor, np.ndarray]:
    """Extract `(act_k [B, Tq, K] float32 on run's device, W_k [K, d] float64)` with zero CPU float64 copy."""
    ly = lst.layers[layer]
    d = lst.d
    if sublayer == "attn":
        ov_t = run.layers[layer]["ov"]
        D = ly.head_dim
        cols: list[int] = []
        W_rows: list[np.ndarray] = []
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                W_rows.append(ly.ov[h, c, 2].astype(np.float64))
        if not cols:
            return (
                torch.zeros((int(ov_t.shape[0]), int(ov_t.shape[1]), 0), dtype=torch.float32, device=ov_t.device),
                np.zeros((0, d), dtype=np.float64),
            )
        return ov_t[:, :, cols].detach().float(), np.stack(W_rows, axis=0)
    mlp_t = run.layers[layer]["mlp"]
    m_cols: list[int] = []
    W_m: list[np.ndarray] = []
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) == 3 and parts[1] == "MLP":
            m = int(parts[2])
            m_cols.append(m)
            W_m.append(ly.mlp[m, 2].astype(np.float64))
    if not m_cols:
        return (
            torch.zeros((int(mlp_t.shape[0]), int(mlp_t.shape[1]), 0), dtype=torch.float32, device=mlp_t.device),
            np.zeros((0, d), dtype=np.float64),
        )
    return mlp_t[:, :, m_cols].detach().float(), np.stack(W_m, axis=0)


def _fit_operator_wo_peel(
    rem_lst: asm.Listing,
    orig_lst: asm.Listing,
    hyb_run: interp.Run,
    units: list[str],
    sv_full: shrdlu.StreamVal,
    vs: int,
    *,
    rs_lenses: lens.RSLenses | None = None,
    min_energy_frac: float = 0.02,
    max_energy_frac: float = 0.90,
) -> tuple[SiteBridge, list[tuple[str, np.ndarray]], float, float, float, float] | None:
    """Fit additive weight-space operator subtraction `W_O_rem = W_O - ΔW_O` + 1-DOF `α · (W_U[sv] @ P_O)` strictly on `[:vs]`.

    Projects `W_U[sv]` deterministically onto `rowspan(W_O)` via `P_O = Q_O @ Q_O.T` (transported by `R_l`
    on intermediate layers), eliminating out-of-subspace error on multi-head (`H >= 2`) banks and working
    strictly in `[N, r_o]` (`r_o <= K`) with zero dense `[B, T, d]` allocations.
    Returns `(bridge, weight_deltas, peeled_energy_frac, r2_all_va, r2_act_va, var_va)` or `None`.
    """
    if sv_full.data.ndim != 2 or sv_full.is_none is None:
        return None
    parsed = _valid_site_units(rem_lst, units)
    if parsed is None:
        return None
    (sl, ssub), valid_u = parsed
    if not (sl == orig_lst.n_layers - 1 or rem_lst.layers[sl].mixer == "btga"):
        return None
    d_m = int(rem_lst.d)
    V_u, d_u = orig_lst.reads.shape
    if d_u != d_m:
        return None

    OV_all_t, W_O = _bank_act_tensor_and_W(rem_lst, hyb_run, valid_u, sl, ssub)
    K = int(W_O.shape[0])
    if K == 0 or K != len(valid_u):
        return None
    wo_norm2 = float(np.sum(W_O ** 2))
    if wo_norm2 <= 1e-12:
        return None

    Q_O_f32 = _extract_bank_Wo_basis(rem_lst, valid_u, d_m)
    if Q_O_f32 is None:
        return None
    Q_O = Q_O_f32.astype(np.float64, copy=False)  # [d, r_o]
    P_O = Q_O @ Q_O.T  # [d, d]
    W_O_q = W_O @ Q_O  # [K, r_o]

    Tq_s = int(OV_all_t.shape[1])
    arr_full = np.rint(sv_full.data.detach().cpu().numpy()).astype(np.int64)
    is_n_full = sv_full.is_none.detach().cpu().numpy().astype(bool)
    idx_s = np.clip(arr_full[:, -1:] if (Tq_s == 1 and arr_full.shape[1] > 1) else arr_full, 0, V_u - 1)
    isn_s = is_n_full[:, -1:] if (Tq_s == 1 and is_n_full.shape[1] > 1) else is_n_full

    idx_tr = idx_s[:vs].reshape(-1)
    idx_va = idx_s[vs:].reshape(-1)
    act_tr = ~isn_s[:vs].reshape(-1)
    act_va = ~isn_s[vs:].reshape(-1)
    if int(act_tr.sum()) < 4 or int(act_va.sum()) < 2:
        return None

    # Target direction in site write space projected onto rowspan(W_O): W_U[sv] @ (R_l @ Q_O if R_l else Q_O)
    R_l: np.ndarray | None = None
    if sl < orig_lst.n_layers - 1 and rs_lenses is not None and 0 <= sl < rs_lenses.n_layers and ssub in ("attn", "mlp"):
        R_l = (rs_lenses.R_attn[sl] if ssub == "attn" else rs_lenses.R_mlp[sl]).astype(np.float64)
    M_q = (R_l @ Q_O) if R_l is not None else Q_O  # [d, r_o]

    uids_tr, inv_tr = np.unique(idx_tr[act_tr], return_inverse=True)
    uids_va, inv_va = np.unique(idx_va[act_va], return_inverse=True)
    act_dev = OV_all_t.device
    use_gpu = act_dev.type in ("cuda", "mps")

    if use_gpu:
        acc_dt = torch.float64 if act_dev.type == "cuda" else torch.float32
        M_q_f32 = M_q.astype(np.float32)
        U_tr_q_np = (orig_lst.reads[uids_tr].astype(np.float32, copy=False) @ M_q_f32)[inv_tr]
        U_va_q_np = (orig_lst.reads[uids_va].astype(np.float32, copy=False) @ M_q_f32)[inv_va]

        OV_tr_t = OV_all_t[:vs].reshape(-1, K)
        OV_va_t = OV_all_t[vs:].reshape(-1, K)
        act_tr_t = torch.as_tensor(act_tr, device=act_dev, dtype=torch.bool)
        act_va_t = torch.as_tensor(act_va, device=act_dev, dtype=torch.bool)
        OV_tr_act_t = OV_tr_t[act_tr_t]
        W_O_q_t = torch.as_tensor(np.ascontiguousarray(W_O_q, dtype=np.float32), device=act_dev)
        U_tr_q_t = torch.as_tensor(np.ascontiguousarray(U_tr_q_np, dtype=np.float32), device=act_dev)
        U_va_q_t = torch.as_tensor(np.ascontiguousarray(U_va_q_np, dtype=np.float32), device=act_dev)

        # 1. Fit 1-DOF scalar gain `alpha` strictly on `x_tr` in `Q_O` coordinates
        Delta_tr_act_q = OV_tr_act_t @ W_O_q_t
        u_den, u_dot = torch.stack([
            (U_tr_q_t * U_tr_q_t).sum(dtype=acc_dt),
            (U_tr_q_t * Delta_tr_act_q).sum(dtype=acc_dt),
        ]).cpu().tolist()
        if float(u_den) <= 1e-12:
            return None
        alpha = float(u_dot) / float(u_den)
        if abs(alpha) <= 1e-6:
            return None

        # 2. Solve ridge-regularized minimum-Frobenius ΔW_O without allocating dense `[vs*T, d]` `C_sym_tr`
        G_t = OV_tr_t.T @ OV_tr_t
        RHS_q_t = OV_tr_act_t.T @ (alpha * U_tr_q_t)
        G_np = G_t.cpu().numpy().astype(np.float64)
        RHS_q_np = RHS_q_t.cpu().numpy().astype(np.float64)
        mean_diag = float(np.mean(np.diag(G_np))) if K > 0 else 0.0
        lam = max(1e-2 * mean_diag, 1e-4)
        G_reg = G_np + lam * np.eye(K, dtype=np.float64)
        try:
            dW_O_q = np.linalg.solve(G_reg, RHS_q_np)
        except np.linalg.LinAlgError:
            return None

        peeled_energy_frac = float(np.sum(dW_O_q ** 2)) / wo_norm2
        if not (min_energy_frac <= peeled_energy_frac <= max_energy_frac):
            return None

        # 3. Held-out local operator fidelity + causal-necessity pre-filter on `x_va` in `Q_O` space
        Y_orig_va_q = OV_va_t @ W_O_q_t
        W_rem_q_t = torch.as_tensor(np.ascontiguousarray(W_O_q - dW_O_q, dtype=np.float32), device=act_dev)
        Y_rem_va_q = OV_va_t @ W_rem_q_t
        Y_hyb_va_q = Y_rem_va_q.clone()
        Y_hyb_va_q[act_va_t] = Y_hyb_va_q[act_va_t] + (alpha * U_va_q_t)

        y_oa_q = Y_orig_va_q[act_va_t]
        sst_all, sse_all, sst_act, sse_hyb_act, sse_rem_act = torch.stack([
            (Y_orig_va_q - Y_orig_va_q.mean(dim=0, keepdim=True)).square().sum(dtype=acc_dt),
            (Y_orig_va_q - Y_hyb_va_q).square().sum(dtype=acc_dt),
            (y_oa_q - y_oa_q.mean(dim=0, keepdim=True)).square().sum(dtype=acc_dt),
            (y_oa_q - Y_hyb_va_q[act_va_t]).square().sum(dtype=acc_dt),
            (y_oa_q - Y_rem_va_q[act_va_t]).square().sum(dtype=acc_dt),
        ]).cpu().tolist()
        n_va_rows = int(OV_va_t.shape[0])
    else:
        U_tr_q = (orig_lst.reads[uids_tr].astype(np.float64) @ M_q)[inv_tr]  # [N_act_tr, r_o]
        U_va_q = (orig_lst.reads[uids_va].astype(np.float64) @ M_q)[inv_va]  # [N_act_va, r_o]
        OV_np = OV_all_t.cpu().numpy().astype(np.float64)
        OV_tr = OV_np[:vs].reshape(-1, K)
        OV_va = OV_np[vs:].reshape(-1, K)
        OV_tr_act = OV_tr[act_tr]

        # 1. Fit 1-DOF scalar gain `alpha` strictly on `x_tr` in `Q_O` coordinates
        Delta_tr_act_q = OV_tr_act @ W_O_q
        u_den = float(np.sum(U_tr_q * U_tr_q))
        if u_den <= 1e-12:
            return None
        alpha = float(np.sum(U_tr_q * Delta_tr_act_q)) / u_den
        if abs(alpha) <= 1e-6:
            return None

        # 2. Solve ridge-regularized minimum-Frobenius ΔW_O without allocating dense `[vs*T, d]` `C_sym_tr`
        G = OV_tr.T @ OV_tr
        mean_diag = float(np.mean(np.diag(G))) if K > 0 else 0.0
        lam = max(1e-2 * mean_diag, 1e-4)
        G_reg = G + lam * np.eye(K, dtype=np.float64)
        RHS_q = OV_tr_act.T @ (alpha * U_tr_q)
        try:
            dW_O_q = np.linalg.solve(G_reg, RHS_q)
        except np.linalg.LinAlgError:
            return None

        peeled_energy_frac = float(np.sum(dW_O_q ** 2)) / wo_norm2
        if not (min_energy_frac <= peeled_energy_frac <= max_energy_frac):
            return None

        # 3. Held-out local operator fidelity + causal-necessity pre-filter on `x_va` in `Q_O` space
        Y_orig_va_q = OV_va @ W_O_q
        Y_rem_va_q = OV_va @ (W_O_q - dW_O_q)
        Y_hyb_va_q = Y_rem_va_q.copy()
        Y_hyb_va_q[act_va] += alpha * U_va_q

        sst_all = float(np.sum((Y_orig_va_q - Y_orig_va_q.mean(axis=0, keepdims=True)) ** 2))
        sse_all = float(np.sum((Y_orig_va_q - Y_hyb_va_q) ** 2))
        y_oa_q = Y_orig_va_q[act_va]
        sst_act = float(np.sum((y_oa_q - y_oa_q.mean(axis=0, keepdims=True)) ** 2))
        sse_hyb_act = float(np.sum((y_oa_q - Y_hyb_va_q[act_va]) ** 2))
        sse_rem_act = float(np.sum((y_oa_q - Y_rem_va_q[act_va]) ** 2))
        n_va_rows = int(OV_va.shape[0])

    r2_all_va = 1.0 - float(sse_all) / max(float(sst_all), 1e-12) if float(sst_all) > 1e-12 else 0.0
    r2_act_va = 1.0 - float(sse_hyb_act) / max(float(sst_act), 1e-12) if float(sst_act) > 1e-12 else 0.0
    if r2_all_va < 0.40 or r2_act_va < 0.30 or not (float(sse_hyb_act) < 0.75 * float(sse_rem_act)):
        return None

    dW_O = dW_O_q @ Q_O.T  # [K, d]
    M_out = (R_l @ P_O) if R_l is not None else P_O
    proj_arr = np.stack(
        [np.zeros((d_m, d_m), dtype=np.float32), (alpha * M_out).astype(np.float32)],
        axis=0,
    )
    br = SiteBridge(
        layer=sl,
        sublayer=ssub,
        feat_kind="tok_scalar",
        domain=(sv_full.domain or orig_lst.vocab),
        W=np.zeros((1, d_m), dtype=np.float32),
        b=np.zeros(d_m, dtype=np.float32),
        proj=proj_arr,
    )
    weight_deltas = [(u, dW_O[i].astype(np.float32)) for i, u in enumerate(valid_u)]
    var_va = float(sst_all) / max(1, n_va_rows)
    return br, weight_deltas, float(peeled_energy_frac), float(r2_all_va), float(r2_act_va), float(var_va)


def _fit_vec_ema_operator_wo_peel(
    rem_lst: asm.Listing,
    orig_lst: asm.Listing,
    hyb_run: interp.Run,
    units: list[str],
    expr_c: Any,
    x_cpu_full: torch.Tensor,
    eval_env: dict[str, Any] | None,
    vs: int,
    *,
    rs_lenses: lens.RSLenses | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    min_energy_frac: float = 0.02,
    max_energy_frac: float = 0.90,
) -> tuple[SiteBridge, list[tuple[str, np.ndarray]], float, float, float, np.ndarray] | None:
    """Fit 1–2 DOF weight-space operator subtraction for `vec-ema` `(ema rho (one-hot in))` on slow `bGDN`/`bTGA` heads:
    `W_O_rem = W_O - ΔW_O` + `alpha * (ema rho (W_U[in] @ (R_l @ P_O)))` strictly in `rowspan(W_O)`!

    Returns `(bridge, weight_deltas, peeled_energy_frac, r2_all_va, var_va, feats_ema_q)` or `None`.
    """
    m_ema = _match_vec_ema_onehot(expr_c)
    if m_ema is None:
        return None
    rho, src_expr, _ = m_ema
    parsed = _valid_site_units(rem_lst, units)
    if parsed is None:
        return None
    (sl, ssub), valid_u = parsed
    d_m = int(rem_lst.d)
    V_u, d_u = orig_lst.reads.shape
    if d_u != d_m:
        return None

    OV_all_t, W_O = _bank_act_tensor_and_W(rem_lst, hyb_run, valid_u, sl, ssub)
    K = int(W_O.shape[0])
    if K == 0 or K != len(valid_u):
        return None
    wo_norm2 = float(np.sum(W_O ** 2))
    if wo_norm2 <= 1e-12:
        return None

    Q_O_f32 = _extract_bank_Wo_basis(rem_lst, valid_u, d_m)
    if Q_O_f32 is None:
        return None
    Q_O = Q_O_f32.astype(np.float64, copy=False)  # [d, r_o]
    W_O_q = W_O @ Q_O  # [K, r_o]

    R_l: np.ndarray | None = None
    if sl < orig_lst.n_layers - 1 and rs_lenses is not None and 0 <= sl < rs_lenses.n_layers and ssub in ("attn", "mlp"):
        R_l = (rs_lenses.R_attn[sl] if ssub == "attn" else rs_lenses.R_mlp[sl]).astype(np.float64)
    U_proj = ((R_l @ Q_O) if R_l is not None else Q_O).astype(np.float32)  # [d, r_o]

    F_ema_all = _eval_vec_ema_proj_features(
        rho, src_expr, U_proj, orig_lst, x_cpu_full, eval_env,
        include_none_col=False, encode_token=encode_token, tokenizer=tokenizer,
        basis="W_U",
    )
    if F_ema_all is None or F_ema_all.ndim != 3:
        return None

    Tq_s = int(OV_all_t.shape[1])
    F_s = F_ema_all[:, -1:] if (Tq_s == 1 and F_ema_all.shape[1] > 1) else F_ema_all
    r_o = int(F_s.shape[-1])
    if r_o != int(Q_O.shape[1]):
        return None
    if int(F_s[:vs].shape[0] * F_s[:vs].shape[1]) < 4 or int(F_s[vs:].shape[0] * F_s[vs:].shape[1]) < 2:
        return None

    act_dev = OV_all_t.device
    use_gpu = act_dev.type in ("cuda", "mps")

    if use_gpu:
        acc_dt = torch.float64 if act_dev.type == "cuda" else torch.float32
        OV_tr_t = OV_all_t[:vs].reshape(-1, K)
        OV_va_t = OV_all_t[vs:].reshape(-1, K)
        F_tr_t = torch.as_tensor(np.ascontiguousarray(F_s[:vs].reshape(-1, r_o), dtype=np.float32), device=act_dev)
        F_va_t = torch.as_tensor(np.ascontiguousarray(F_s[vs:].reshape(-1, r_o), dtype=np.float32), device=act_dev)
        W_O_q_t = torch.as_tensor(np.ascontiguousarray(W_O_q, dtype=np.float32), device=act_dev)

        Delta_tr_q = OV_tr_t @ W_O_q_t
        F_tr_c = F_tr_t - F_tr_t.mean(dim=0, keepdim=True)
        D_tr_c = Delta_tr_q - Delta_tr_q.mean(dim=0, keepdim=True)
        f_den, f_dot = torch.stack([
            (F_tr_c * F_tr_c).sum(dtype=acc_dt),
            (F_tr_c * D_tr_c).sum(dtype=acc_dt),
        ]).cpu().tolist()
        if float(f_den) <= 1e-12:
            return None
        alpha = float(f_dot) / float(f_den)
        if abs(alpha) <= 1e-6:
            return None

        G_np = (OV_tr_t.T @ OV_tr_t).cpu().numpy().astype(np.float64)
        RHS_q_np = (OV_tr_t.T @ (alpha * F_tr_t)).cpu().numpy().astype(np.float64)
        mean_diag = float(np.mean(np.diag(G_np))) if K > 0 else 0.0
        lam = max(1e-2 * mean_diag, 1e-4)
        try:
            dW_O_q = np.linalg.solve(G_np + lam * np.eye(K, dtype=np.float64), RHS_q_np)
        except np.linalg.LinAlgError:
            return None

        peeled_energy_frac = float(np.sum(dW_O_q ** 2)) / wo_norm2
        if not (min_energy_frac <= peeled_energy_frac <= max_energy_frac):
            return None

        Y_orig_va_q = OV_va_t @ W_O_q_t
        Y_rem_va_q = OV_va_t @ torch.as_tensor(np.ascontiguousarray(W_O_q - dW_O_q, dtype=np.float32), device=act_dev)
        Y_hyb_va_q = Y_rem_va_q + (alpha * F_va_t)
        sst_all, sse_hyb, sse_rem = torch.stack([
            (Y_orig_va_q - Y_orig_va_q.mean(dim=0, keepdim=True)).square().sum(dtype=acc_dt),
            (Y_orig_va_q - Y_hyb_va_q).square().sum(dtype=acc_dt),
            (Y_orig_va_q - Y_rem_va_q).square().sum(dtype=acc_dt),
        ]).cpu().tolist()
        n_va_rows = int(OV_va_t.shape[0])
    else:
        OV_np = OV_all_t.cpu().numpy().astype(np.float64)
        OV_tr = OV_np[:vs].reshape(-1, K)
        OV_va = OV_np[vs:].reshape(-1, K)
        F_tr = F_s[:vs].reshape(-1, r_o).astype(np.float64)
        F_va = F_s[vs:].reshape(-1, r_o).astype(np.float64)

        Delta_tr_q = OV_tr @ W_O_q
        F_tr_c = F_tr - F_tr.mean(axis=0, keepdims=True)
        D_tr_c = Delta_tr_q - Delta_tr_q.mean(axis=0, keepdims=True)
        f_den = float(np.sum(F_tr_c * F_tr_c))
        if f_den <= 1e-12:
            return None
        alpha = float(np.sum(F_tr_c * D_tr_c)) / f_den
        if abs(alpha) <= 1e-6:
            return None

        G = OV_tr.T @ OV_tr
        mean_diag = float(np.mean(np.diag(G))) if K > 0 else 0.0
        lam = max(1e-2 * mean_diag, 1e-4)
        try:
            dW_O_q = np.linalg.solve(G + lam * np.eye(K, dtype=np.float64), OV_tr.T @ (alpha * F_tr))
        except np.linalg.LinAlgError:
            return None

        peeled_energy_frac = float(np.sum(dW_O_q ** 2)) / wo_norm2
        if not (min_energy_frac <= peeled_energy_frac <= max_energy_frac):
            return None

        Y_orig_va_q = OV_va @ W_O_q
        Y_rem_va_q = OV_va @ (W_O_q - dW_O_q)
        Y_hyb_va_q = Y_rem_va_q + alpha * F_va
        sst_all = float(np.sum((Y_orig_va_q - Y_orig_va_q.mean(axis=0, keepdims=True)) ** 2))
        sse_hyb = float(np.sum((Y_orig_va_q - Y_hyb_va_q) ** 2))
        sse_rem = float(np.sum((Y_orig_va_q - Y_rem_va_q) ** 2))
        n_va_rows = int(OV_va.shape[0])

    r2_all_va = 1.0 - float(sse_hyb) / max(float(sst_all), 1e-12) if float(sst_all) > 1e-12 else 0.0
    if r2_all_va < 0.40 or not (float(sse_hyb) < 0.75 * float(sse_rem)):
        return None

    dW_O = dW_O_q @ Q_O.T
    br = SiteBridge(
        layer=sl,
        sublayer=ssub,
        feat_kind="tok_proj",
        domain=orig_lst.vocab,
        W=(alpha * Q_O.T).astype(np.float32),
        b=np.zeros(d_m, dtype=np.float32),
        proj=U_proj,
        basis="W_U",
    )
    weight_deltas = [(u, dW_O[i].astype(np.float32)) for i, u in enumerate(valid_u)]
    var_va = float(sst_all) / max(1, n_va_rows)
    return br, weight_deltas, float(peeled_energy_frac), float(r2_all_va), float(var_va), F_ema_all


def _fit_subspace_wo_peel(
    rem_lst: asm.Listing,
    hyb_run: interp.Run,
    units: list[str],
    feats_all: np.ndarray,
    f_kind: str,
    f_dom: int | None,
    vs: int,
    *,
    min_r2_sub: float = 0.55,
    max_rank: int = 4,
    proj: np.ndarray | None = None,
    basis: str = "W_E",
    min_energy_frac: float = 0.02,
    max_energy_frac: float = 0.90,
) -> tuple[SiteBridge, list[tuple[str, np.ndarray]], float, float, float, np.ndarray, float] | None:
    """Fit static low-rank orthogonal subspace peel `W_O_rem = W_O (I - U U^T)` strictly on `[:vs]`.

    Never materializes dense `[B, T, d]` `Delta_all = OV_all @ W_O`: computes `(X_tr.T @ OV_tr) @ W_O`,
    obtains `R_x` via `[F, F]` eigendecomposition of `Xc_tr.T @ Xc_tr`, and projects only into `[N, r]`.
    Returns `(bridge, weight_deltas, peeled_energy_frac, r2_sub_tr, r2_sub_va, U, var_u_va)` or `None`.
    """
    parsed = _valid_site_units(rem_lst, units)
    if parsed is None:
        return None
    (sl, ssub), valid_u = parsed
    if len(valid_u) < 4:
        return None
    d_m = int(rem_lst.d)
    if d_m < 2:
        return None

    OV_all_t, W_O = _bank_act_tensor_and_W(rem_lst, hyb_run, valid_u, sl, ssub)
    K = int(W_O.shape[0])
    if K < 4 or K != len(valid_u):
        return None
    wo_norm2 = float(np.sum(W_O ** 2))
    if wo_norm2 <= 1e-12:
        return None

    Tq_s = int(OV_all_t.shape[1])
    f_s = feats_all[:, -1:] if (Tq_s == 1 and feats_all.shape[1] > 1) else feats_all
    F_dim = int(f_s.shape[-1])
    if F_dim <= 0:
        return None
    X_tr = f_s[:vs].reshape(-1, F_dim).astype(np.float64, copy=False)
    X_va = f_s[vs:].reshape(-1, F_dim).astype(np.float64, copy=False)
    N_tr = int(X_tr.shape[0])
    N_va = int(X_va.shape[0])
    if N_tr < 4 or N_va < 2:
        return None

    # 1. Factored OLS `W_tr_full` via `(Xa_tr.T @ OV_tr) @ W_O` and `[F, F]` `S_xx` (ZERO `[B, T, d]` alloc!)
    act_dev = OV_all_t.device
    use_gpu = act_dev.type in ("cuda", "mps")
    if use_gpu:
        OV_tr_t = OV_all_t[:vs].reshape(-1, K)
        OV_va_t = OV_all_t[vs:].reshape(-1, K)
        X_tr_t = torch.as_tensor(np.ascontiguousarray(X_tr, dtype=np.float32), device=act_dev)
        x_sum = X_tr_t.sum(dim=0, keepdim=True).cpu().numpy().astype(np.float64)
        S_xx_raw = (X_tr_t.T @ X_tr_t).cpu().numpy().astype(np.float64)
        X_tr_OV = (X_tr_t.T @ OV_tr_t).cpu().numpy().astype(np.float64)
        ov_sum = OV_tr_t.sum(dim=0, keepdim=True).cpu().numpy().astype(np.float64)
    else:
        OV_np = OV_all_t.cpu().numpy().astype(np.float64)
        OV_tr = OV_np[:vs].reshape(-1, K)
        OV_va = OV_np[vs:].reshape(-1, K)
        x_sum = X_tr.sum(axis=0, keepdims=True)
        S_xx_raw = X_tr.T @ X_tr
        X_tr_OV = X_tr.T @ OV_tr
        ov_sum = OV_tr.sum(axis=0, keepdims=True)

    ridge = 1e-4
    G_aug = np.empty((F_dim + 1, F_dim + 1), dtype=np.float64)
    G_aug[:F_dim, :F_dim] = S_xx_raw
    G_aug[:F_dim, F_dim] = x_sum.reshape(-1)
    G_aug[F_dim, :F_dim] = x_sum.reshape(-1)
    G_aug[F_dim, F_dim] = float(N_tr)
    G_aug[np.diag_indices(F_dim + 1)] += ridge
    G_aug[-1, -1] -= ridge * 0.999
    Xa_T_OV = np.vstack([X_tr_OV, ov_sum])  # [F+1, K]
    try:
        W_aug = np.linalg.solve(G_aug, Xa_T_OV @ W_O)
    except np.linalg.LinAlgError:
        return None
    W_tr_full = W_aug[:-1]  # [F, d]

    x_mu = x_sum / float(N_tr)
    S_xx_c = S_xx_raw - float(N_tr) * (x_mu.T @ x_mu)
    if float(np.trace(S_xx_c)) <= 1e-12:
        return None
    try:
        ev_x, V_x = np.linalg.eigh(0.5 * (S_xx_c + S_xx_c.T))
        R_x = np.sqrt(np.maximum(ev_x, 0.0))[:, None] * V_x.T  # [F, F], R_x^T R_x == Xc_tr^T Xc_tr
        _, s_vals, Vt = np.linalg.svd(R_x @ W_tr_full, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s_vals.size == 0 or float(s_vals[0]) <= 1e-8:
        return None

    r_lim = min(int(max_rank), F_dim, d_m - 1, K - 1, int(Vt.shape[0]))
    if r_lim < 1:
        return None
    s_sig = s_vals[:r_lim]
    keep = s_sig > 1e-3 * float(s_vals[0])
    n_keep = int(keep.sum())
    if n_keep < 1:
        return None
    s2 = s_sig[:n_keep] ** 2
    cum_e = np.cumsum(s2) / max(float(s2.sum()), 1e-12)
    r = int(np.searchsorted(cum_e, 0.95) + 1)
    r = max(1, min(r, n_keep, r_lim))
    U = np.ascontiguousarray(Vt[:r].T, dtype=np.float64)  # [d, r], U^T U = I_r

    # 2. Orthogonal projection out of W_O: ΔW_O = (W_O @ U) @ U^T -> W_O_rem = W_O (I - U U^T)
    W_O_u = W_O @ U  # [K, r]
    dW_O = W_O_u @ U.T
    peeled_energy_frac = float(np.sum(W_O_u ** 2)) / wo_norm2
    if not (min_energy_frac <= peeled_energy_frac <= max_energy_frac):
        return None

    # 3. Project ONLY into `[N, r]` (256x smaller than `[N, d]`!) and verify train & held-out `r2_sub >= min_r2_sub`
    if use_gpu:
        W_O_u_t = torch.as_tensor(np.ascontiguousarray(W_O_u, dtype=np.float32), device=act_dev)
        Y_tr_u = (OV_tr_t @ W_O_u_t).cpu().numpy().astype(np.float64)
        Y_va_u = (OV_va_t @ W_O_u_t).cpu().numpy().astype(np.float64)
    else:
        Y_tr_u = OV_tr @ W_O_u
        Y_va_u = OV_va @ W_O_u

    W_sub_r, b_sub_r = _fit_bridge(X_tr, Y_tr_u, ridge=1e-4)
    Y_hat_tr_u = X_tr @ W_sub_r.astype(np.float64) + b_sub_r.astype(np.float64)
    Y_hat_va_u = X_va @ W_sub_r.astype(np.float64) + b_sub_r.astype(np.float64)

    sst_tr_u = float(np.sum((Y_tr_u - Y_tr_u.mean(axis=0, keepdims=True)) ** 2))
    sse_tr_u = float(np.sum((Y_tr_u - Y_hat_tr_u) ** 2))
    r2_sub_tr = 1.0 - sse_tr_u / max(sst_tr_u, 1e-12) if sst_tr_u > 1e-12 else 0.0

    sst_va_u = float(np.sum((Y_va_u - Y_va_u.mean(axis=0, keepdims=True)) ** 2))
    sse_va_u = float(np.sum((Y_va_u - Y_hat_va_u) ** 2))
    r2_sub_va = 1.0 - sse_va_u / max(sst_va_u, 1e-12) if sst_va_u > 1e-12 else 0.0
    if r2_sub_tr < min_r2_sub or r2_sub_va < min_r2_sub:
        return None

    W_sub = (W_sub_r.astype(np.float64) @ U.T).astype(np.float32)
    b_sub = (b_sub_r.astype(np.float64) @ U.T).astype(np.float32)
    br = SiteBridge(
        layer=sl,
        sublayer=ssub,
        feat_kind=f_kind,
        domain=f_dom,
        W=W_sub,
        b=b_sub,
        proj=proj,
        basis=basis,
    )
    weight_deltas = [(u, dW_O[i].astype(np.float32)) for i, u in enumerate(valid_u)]
    var_u_va = sst_va_u / max(1, N_va)
    return br, weight_deltas, float(peeled_energy_frac), float(r2_sub_tr), float(r2_sub_va), U, float(var_u_va)


def peel_step(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: ledger_mod.DecompileConfig | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    x_eval_guard: torch.Tensor | None = None,
    x_stream: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    probe_base_kl: float | None = None,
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
    if B < 2:
        raise ValueError(f"peel_step requires B >= 2 for held-out train/val split, got B={B}")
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
    if pcfg.kl_frac is not None and ckpt.orig.out > 1:
        n_loc_e = B - vs
        if use_guard and int(x_val.shape[0]) > n_loc_e:
            pcfg, _ = _resolve_kl_budget_from_entropy(
                pcfg, ckpt.orig,
                orig_ent_val=(None if orig_ent_val is None else orig_ent_val[n_loc_e:]),
                orig_logits_val=(None if orig_logits_val is None else orig_logits_val[n_loc_e:]),
                orig_lse_val=(None if orig_lse_val is None else orig_lse_val[n_loc_e:]),
                pos_mask_val=None,
            )
        else:
            pcfg, _ = _resolve_kl_budget_from_entropy(
                pcfg, ckpt.orig,
                orig_ent_val=orig_ent_val,
                orig_logits_val=orig_logits_val,
                orig_lse_val=orig_lse_val,
                pos_mask_val=pm_val,
            )

    def _compose_x_val_cache() -> None:
        if not ckpt.circuits:
            return
        B_v = int(x_val.shape[0])
        keep_on_dev_v = (dev.type in ("cuda", "mps")) and (B_v * T <= 8192)
        inj_dev_v = dev if keep_on_dev_v else torch.device("cpu")
        inj_dt_v = dt
        parts_v: list[tuple[torch.Tensor, int, int]] = [(x, vs, B)]
        if use_guard and x_eval_guard is not None:
            parts_v.append((x_eval_guard, 0, int(x_eval_guard.shape[0])))
        ckpt.compose_cached_env_and_inject(
            x_val, parts_v, max_one_hot=pcfg.max_discrete_table,
            inj_dev=inj_dev_v, inj_dt=inj_dt_v,
        )

    band_cache_layers: set[int] | None = None
    if layer_range is not None:
        _req_cl = set(range(max(0, int(layer_range[0])), min(ckpt.remainder.n_layers, int(layer_range[1]))))
        if len(_req_cl) < ckpt.remainder.n_layers:
            band_cache_layers = _req_cl

    def _ensure_hyb_runs() -> tuple[
        interp.Run,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[tuple[int, int, interp.Run, int, int]],
    ]:
        if cache.cached_hyb_run is not None:
            cached_cl = getattr(cache.cached_hyb_run, "_cache_layers", None)
            if cached_cl is not None and (band_cache_layers is None or not band_cache_layers.issubset(cached_cl)):
                cache.cached_hyb_run = None
        if cache.cached_hyb_run is None:
            cache.cached_hyb_run = ckpt.run_hybrid(
                x, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                cache_layers=band_cache_layers,
            )
        hyb_r = cache.cached_hyb_run
        n_loc = B - vs
        if use_guard:
            assert x_eval_guard is not None
            if cache.hyb_guard_run is None or cache.hyb_guard_logits is None:
                cache.hyb_guard_run = ckpt.run_hybrid(
                    x_eval_guard, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                    prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                    resid_only=True,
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
    n_probe_val_eff: int | None = (B - vs) if (probe_base_kl is not None and use_guard) else None
    cur_guard_kl: float | None = None
    cur_guard_tail_kl: float | None = None
    cur_probe_kl: float | None = None
    if probe_base_kl is not None:
        if use_guard and n_probe_val_eff is not None:
            # Compute current split `(probe_kl, guard_kl, guard_tail_kl)` from cached hybrid outputs (0 extra forwards)
            if hyb_t1 is None:
                (
                    hyb_t1, hyb_logits_val_cur, hyb_hidden_val_cur,
                    hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
                ) = _ensure_hyb_runs()
            hyb_v_cur = hyb_hidden_val_cur if use_hidden_kl else hyb_logits_val_cur
            if hyb_v_cur is not None and int(hyb_v_cur.shape[0]) > n_probe_val_eff:
                if use_hidden_kl:
                    assert orig_ent_val is not None and orig_expw_val is not None
                    cur_probe_kl, _ = _kl_tail_hidden(
                        orig_ent_val[:n_probe_val_eff], orig_expw_val[:n_probe_val_eff],
                        hyb_v_cur[:n_probe_val_eff], prep_rem.reads, None,
                    )
                    cur_guard_kl, cur_guard_tail_kl = _kl_tail_hidden(
                        orig_ent_val[n_probe_val_eff:], orig_expw_val[n_probe_val_eff:],
                        hyb_v_cur[n_probe_val_eff:], prep_rem.reads, None,
                    )
                else:
                    assert orig_logits_val is not None
                    cur_probe_kl, _ = _kl_tail(
                        orig_logits_val[:n_probe_val_eff], hyb_v_cur[:n_probe_val_eff], None,
                        base_lse=(None if orig_lse_val is None else orig_lse_val[:n_probe_val_eff]),
                    )
                    cur_guard_kl, cur_guard_tail_kl = _kl_tail(
                        orig_logits_val[n_probe_val_eff:], hyb_v_cur[n_probe_val_eff:], None,
                        base_lse=(None if orig_lse_val is None else orig_lse_val[n_probe_val_eff:]),
                    )
        else:
            cur_probe_kl = cur_kl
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
        inj_dev_x = dev if keep_on_dev_x else torch.device("cpu")
        inj_dt_x = dt
        seed_streams_t1, inject_t1 = _build_ckpt_seed_streams_and_inject(
            ckpt, x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=inj_dev_x, inj_dt=inj_dt_x,
            prepared_rem=prep_rem, device=dev, dtype=dt, chunk_size=pcfg.chunk_size,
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
                prepared=prep_rem,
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
                        ),
                        encode_token=encode_token,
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
        base_env_x = ckpt._get_cached_env(x, encode_token=encode_token)
        prepend_new = [
            ("define", c.name, c.expr)
            for c in ckpt.circuits
            if not _is_post_draft(c) and c.name not in base_env_x
        ]
        v_sz_t1 = ckpt.orig.vocab if ckpt.orig.vocab is not None else ckpt.orig.out
        ev_seed = _call_eval_bindings_env(
            dres.program, x.detach().cpu(),
            prepend_bindings=(prepend_new or None),
            encode_token=encode_token, vocab_size=v_sz_t1,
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
            if "draft" in refs_r or "top" in refs_r or "draft-margin" in refs_r or "draft-entropy" in refs_r:
                continue
            for ref_nm in refs_r - {"in", "out", "x", "pos", "n"}:
                rules_by_ref.setdefault(ref_nm, []).append(r)

        _builtins = {"in", "out", "x", "pos", "n"}
        used_nms = {c.name for c in ckpt.circuits} | {"in", "out", "x", "pos", "n", "lg", "draft", "top", "draft-margin", "draft-entropy"}
        assigned_nms = set(used_nms)
        orig_to_assigned: dict[str, str] = {}
        assigned_to_expr: dict[str, Any] = {}
        f_cap_t1 = min(pcfg.max_bridge_features, max(2, (vs * T) // 16))
        x_cpu_full = x.detach().cpu()
        eval_env_t1: dict[str, Any] = dict(ev_seed.env)
        peeled_init = set(ckpt.peeled_units)
        peeled_routers_init = set(ckpt.peeled_routers)
        recruit_caches: dict[int, Any] = {}

        prov_names_all = {str(pv["name"]) for pv in dres.provenance if pv.get("name")}
        lazy_def_expr_by_name = {
            nm_d: tup_d for nm_d, tup_d in def_expr_by_name.items() if nm_d not in prov_names_all
        }

        def _inline_lazy_refs(
            expr_in: Any,
            avail_set: set[str],
            extra_allowed: set[str],
        ) -> tuple[Any, set[str]] | None:
            """Inline unresolved refs present in `lazy_def_expr_by_name` (materialized `lazy_streams`
            with no provenance entry of their own) whose transitive refs resolve in `avail_set | extra_allowed`."""
            allowed = avail_set | extra_allowed
            refs0: set[str] = set()
            shrdlu_opt._collect_free_refs(expr_in, refs0)
            if refs0 <= allowed:
                return copy.deepcopy(expr_in), refs0

            def _expand_sym(sym: str, stack: frozenset[str]) -> Any | None:
                if sym in stack or sym not in lazy_def_expr_by_name:
                    return None
                raw_def = lazy_def_expr_by_name[sym][1]
                sub_refs: set[str] = set()
                shrdlu_opt._collect_free_refs(raw_def, sub_refs)
                sub_map: dict[str, Any] = {}
                for sr in sorted(sub_refs):
                    if sr in allowed:
                        continue
                    exp_sr = _expand_sym(sr, stack | {sym})
                    if exp_sr is None:
                        return None
                    sub_map[sr] = exp_sr
                return _subst_expr(raw_def, sub_map) if sub_map else copy.deepcopy(raw_def)

            subst_top: dict[str, Any] = {}
            for r_ref in sorted(refs0 - allowed):
                exp_r = _expand_sym(r_ref, frozenset())
                if exp_r is None:
                    return None
                subst_top[r_ref] = exp_r
            out_ex = _subst_expr(expr_in, subst_top)
            refs_final: set[str] = set()
            shrdlu_opt._collect_free_refs(out_ex, refs_final)
            if not (refs_final <= allowed):
                return None
            return out_ex, refs_final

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
            float,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None, 1.0
            d_m = ckpt.remainder.d
            ridge = 1e-4
            first_sl, first_sub = next(iter(by_site))
            first_act = hyb_t1.layers[first_sl]["ov" if first_sub == "attn" else "mlp"]
            use_gpu = first_act.device.type != "cpu"

            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}

            if use_gpu:
                dev_g = first_act.device
                acc_dt = torch.float64 if dev_g.type == "cuda" else torch.float32
                va_sse_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                va_sst_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                err_m_cand_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                err_m_mean_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                var_m_va_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                n_va_tot = 0
                gpu_sites: list[tuple[int, str, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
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
                    lam_g: torch.Tensor | None = None
                    Q_g: torch.Tensor | None = None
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
                        x_mu_t = X_tr_t.mean(dim=0, keepdim=True)
                        Xc_t = X_tr_t - x_mu_t
                        Yc_t = Y_tr_t - mu_tr_vec
                        S_t = Xc_t.T @ Xc_t
                        C_q = (Xc_t.T @ Yc_t) @ Q_g  # [F, d] directly on GPU!
                        solve_dt = torch.float64 if dev_g.type == "cuda" else torch.float32
                        lam_s = lam_g if lam_g.dtype == solve_dt else lam_g.to(solve_dt)
                        if F_dim == 1:
                            mu_x_t = S_t.reshape(1).to(solve_dt).clamp_min(0.0)
                            eff_r_t = ((mu_x_t.mean() * 1e-2).clamp_min(1.0) * 1e-4).clamp_min(ridge)
                            C_uq_t = C_q if C_q.dtype == solve_dt else C_q.to(solve_dt)
                            W_uq_t = (lam_s.unsqueeze(0) / (mu_x_t.unsqueeze(1) * lam_s.unsqueeze(0) + eff_r_t)) * C_uq_t
                            W_t = (W_uq_t if W_uq_t.dtype == torch.float32 else W_uq_t.to(torch.float32)) @ Q_g.T
                        elif dev_g.type == "cuda":
                            S_sym = 0.5 * (S_t + S_t.T).to(torch.float64)
                            mu_x_t, U_x_t = torch.linalg.eigh(S_sym)
                            mu_x_t = mu_x_t.clamp_min(0.0)
                            eff_r_t = ((mu_x_t.mean() * 1e-2).clamp_min(1.0) * 1e-4).clamp_min(ridge)
                            C_uq_t = U_x_t.T @ C_q.to(torch.float64)
                            W_uq_t = (lam_s.unsqueeze(0) / (mu_x_t.unsqueeze(1) * lam_s.unsqueeze(0) + eff_r_t)) * C_uq_t
                            W_t = (U_x_t @ W_uq_t).to(torch.float32) @ Q_g.T
                        else:
                            S_np = S_t.cpu().numpy().astype(np.float64)
                            mu_x_np, U_x_np = np.linalg.eigh(0.5 * (S_np + S_np.T))
                            mu_x_np = np.maximum(mu_x_np, 0.0)
                            eff_ridge = max(ridge, 1e-4 * max(1.0, float(mu_x_np.mean()) * 1e-2))
                            mu_x_t = torch.as_tensor(mu_x_np.astype(np.float32), device=dev_g)
                            U_x_t = torch.as_tensor(np.ascontiguousarray(U_x_np, dtype=np.float32), device=dev_g)
                            C_uq_t = U_x_t.T @ C_q
                            W_uq_t = (lam_s.unsqueeze(0) / (mu_x_t.unsqueeze(1) * lam_s.unsqueeze(0) + eff_ridge)) * C_uq_t
                            W_t = (U_x_t @ W_uq_t) @ Q_g.T
                        b_t = (mu_tr_vec - x_mu_t @ W_t).reshape(-1)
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
                            G_np = (Xa_t.T @ Xa_t).cpu().numpy().astype(np.float64)
                            G_np[np.diag_indices(F_dim + 1)] += ridge
                            G_np[-1, -1] -= ridge * 0.999
                            G_inv_t = torch.as_tensor(
                                np.linalg.solve(G_np, np.eye(F_dim + 1, dtype=np.float64)).astype(np.float32),
                                device=dev_g,
                            )
                            W_aug_t = G_inv_t @ (Xa_t.T @ Y_tr_t)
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
                        assert lam_g is not None and Q_g is not None
                        err_m_cand_t = err_m_cand_t + ((err_cand @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                        err_m_mean_t = err_m_mean_t + ((err_mean @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                        var_m_va_t = var_m_va_t + ((err_va_c @ Q_g).square() * lam_g).sum(dtype=acc_dt)
                    else:
                        err_m_cand_t = err_m_cand_t + err_cand.square().sum(dtype=acc_dt)
                        err_m_mean_t = err_m_mean_t + err_mean.square().sum(dtype=acc_dt)
                        var_m_va_t = var_m_va_t + err_va_c.square().sum(dtype=acc_dt)
                    mu_tr_t = mu_tr_vec.reshape(-1) if pcfg.tier1_beat_mean_ablate else None
                    delta_va_t = delta_t[vs:] if (pcfg.tier1_beat_mean_ablate and (Tq_s == T or ckpt.orig.readout == "last")) else None
                    gpu_sites.append((sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t))
                sse_val, sst_val, em_cand, em_mean, vm_va = torch.stack(
                    [va_sse_t, va_sst_t, err_m_cand_t, err_m_mean_t, var_m_va_t]
                ).cpu().tolist()
                r2_v = 1.0 - float(sse_val) / max(float(sst_val), 1e-12) if float(sst_val) > 1e-12 else 0.0
                site_var_va = float(vm_va) / max(1, n_va_tot)
                if (min_r2 is not None and r2_v < min_r2) or (float(em_mean) > 1e-12 and float(em_cand) > 0.99 * float(em_mean)):
                    return [], {}, r2_v, None, site_var_va
                unit_act_g: torch.Tensor | None = None
                for sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t in gpu_sites:
                    W_b = W_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    b_b = b_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
                    if pcfg.tier1_beat_mean_ablate and mu_tr_t is not None:
                        mi_map[(sl, ssub)] = mu_tr_t.reshape(1, 1, d_m).to(device=dev, dtype=dt)
                        if delta_va_t is not None:
                            dev_n = torch.linalg.vector_norm(delta_va_t - mu_tr_t.reshape(1, 1, d_m), dim=-1)
                            um_s = _unit_active_mask_from_dev_norm_torch(dev_n)
                            if ckpt.orig.readout == "last" and um_s.ndim == 2 and um_s.shape[1] > 1:
                                um_s = um_s[:, -1:]
                            unit_act_g = um_s if unit_act_g is None else (unit_act_g | um_s)
                unit_act_t: torch.Tensor | None = None
                if unit_act_g is not None and bool(unit_act_g.any()):
                    if use_guard and int(x_val.shape[0]) > int(unit_act_g.shape[0]):
                        pad_u = torch.zeros(
                            (int(x_val.shape[0]) - int(unit_act_g.shape[0]), int(unit_act_g.shape[1])),
                            dtype=torch.bool, device=unit_act_g.device,
                        )
                        unit_act_g = torch.cat([unit_act_g, pad_u], dim=0)
                    unit_act_t = unit_act_g
                return brs, mi_map, r2_v, unit_act_t, site_var_va

            va_sse = 0.0
            va_sst = 0.0
            em_cand_c = 0.0
            em_mean_c = 0.0
            vm_va_c = 0.0
            n_va_tot = 0
            cpu_sites: list[tuple[int, str, int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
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
                cpu_sites.append((sl, ssub, Tq_s, W_b, b_b, mu_tr_s if pcfg.tier1_beat_mean_ablate else None, delta_va_s))
            r2_v = 1.0 - va_sse / max(va_sst, 1e-12) if va_sst > 1e-12 else 0.0
            site_var_va = vm_va_c / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (em_mean_c > 1e-12 and em_cand_c > 0.99 * em_mean_c):
                return [], {}, r2_v, None, site_var_va
            unit_act_np: np.ndarray | None = None
            for sl, ssub, Tq_s, W_b, b_b, mu_tr_s, delta_va_s in cpu_sites:
                brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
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
            return brs, mi_map, r2_v, unit_act_t, site_var_va

        def _fit_tok_scalar_on_arrays(
            idx_all: np.ndarray,
            is_n_all: np.ndarray | None,
            delta_all: np.ndarray,
            sl: int,
            ssub: str,
            *,
            allow_rs_lens: bool = True,
            Q_o: np.ndarray | None = None,
            active_only_r2: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]:
            """Fit closed-form 2- or 4-scalar `tok_scalar` bridge (`DOF <= 4`, 0-extra-DOF `P_{W_o}` subspace option).

            Streams in bounded chunks (`<= 2048` rows, on GPU float32 when `dev.type in ('cuda', 'mps')`)
            so no `[vs*T, d]` float64 intermediate basis matrices are ever materialized on CPU.
            Performs ALL basis/subspace/2-vs-4 selection strictly on an internal train split
            (`[:vs//2]` vs `[vs//2:vs]` when `vs >= 4`, else train-only `[:vs]`), refits ONLY the
            winner on `[:vs]`, and evaluates `[vs:]` strictly ONCE for unbiased held-out `r2_va`.

            Returns `(proj, w_none [1, d], b [d], r2_va, em_cand, em_mean, vm_va, r2_sel)`.
            """
            d_m = int(delta_all.shape[-1])
            Tq_a = int(delta_all.shape[1])
            V_e, d_e = ckpt.orig.embed.shape
            V_u, d_u = ckpt.orig.reads.shape
            idx_e_tr = np.clip(idx_all[:vs].reshape(-1), 0, V_e - 1)
            idx_u_tr = np.clip(idx_all[:vs].reshape(-1), 0, V_u - 1)
            idx_e_va = np.clip(idx_all[vs:].reshape(-1), 0, V_e - 1)
            idx_u_va = np.clip(idx_all[vs:].reshape(-1), 0, V_u - 1)
            is_n_flat_tr = (
                is_n_all[:vs].astype(bool).reshape(-1)
                if is_n_all is not None
                else np.zeros(int(idx_e_tr.size), dtype=bool)
            )
            is_n_flat_va = (
                is_n_all[vs:].astype(bool).reshape(-1)
                if is_n_all is not None
                else np.zeros(int(idx_e_va.size), dtype=bool)
            )
            Y_tr_raw = delta_all[:vs].reshape(-1, d_m)
            Y_va_raw = delta_all[vs:].reshape(-1, d_m)
            valid_tr = ~is_n_flat_tr
            if int(valid_tr.sum()) < 4:
                return (
                    np.zeros(2, dtype=np.float32),
                    np.zeros((1, d_m), dtype=np.float32),
                    np.zeros(d_m, dtype=np.float32),
                    0.0, 1.0, 1.0, 1.0, 0.0,
                )

            s_metric = _get_site_metric(sl, ssub) if ssub in ("attn", "mlp") else None
            use_m = s_metric is not None and d_m == s_metric[0].shape[0]
            lam_m, Q_m = s_metric if use_m else (None, None)
            sqrt_lam_m = np.sqrt(lam_m) if (use_m and lam_m is not None) else None

            use_gpu_ts = dev.type in ("cuda", "mps")
            acc_dt_ts = torch.float64 if dev.type == "cuda" else torch.float32
            N_CHUNK = 2048
            Q_m_g: torch.Tensor | None = None
            sqrt_lam_g: torch.Tensor | None = None
            if use_gpu_ts and use_m and Q_m is not None and sqrt_lam_m is not None:
                Q_m_g = torch.as_tensor(np.ascontiguousarray(Q_m, dtype=np.float32), device=dev)
                sqrt_lam_g = torch.as_tensor(np.ascontiguousarray(sqrt_lam_m, dtype=np.float32), device=dev)
            mat_gpu_cache: dict[int, torch.Tensor] = {}

            def _get_mat_g(mat_np: np.ndarray | None) -> torch.Tensor | None:
                if mat_np is None:
                    return None
                mid = id(mat_np)
                got = mat_gpu_cache.get(mid)
                if got is None:
                    got = torch.as_tensor(np.ascontiguousarray(mat_np, dtype=np.float32), device=dev)
                    mat_gpu_cache[mid] = got
                return got

            def _fit_and_eval_chunked(
                basis_specs: list[tuple[bool, np.ndarray | None]],
                ie_fit: np.ndarray,
                iu_fit: np.ndarray,
                y_fit: np.ndarray,
                isn_fit: np.ndarray,
                ie_ev: np.ndarray,
                iu_ev: np.ndarray,
                y_ev: np.ndarray,
                isn_ev: np.ndarray,
                *,
                active_eval: bool = False,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
                val_idx = np.flatnonzero(~isn_fit)
                n_val_f = int(val_idx.size)
                k = len(basis_specs)
                if n_val_f < 2:
                    return (
                        np.zeros(k, dtype=np.float64),
                        np.zeros(d_m, dtype=np.float64),
                        np.zeros(d_m, dtype=np.float64),
                        -1.0, 1.0, 1.0, 1.0,
                    )

                # Pass 1: chunked means `y_mu [d]`, `b_mu [k, d]`, and `y_all_mu [d]` + `w_none` mean (O(k*d) RAM!)
                y_sum = np.zeros(d_m, dtype=np.float64)
                b_sums = [np.zeros(d_m, dtype=np.float64) for _ in range(k)]
                need_e = any((not is_u) for is_u, _ in basis_specs) and d_e == d_m
                need_u = any(is_u for is_u, _ in basis_specs) and d_u == d_m

                for s0 in range(0, n_val_f, N_CHUNK):
                    idx_c = val_idx[s0 : s0 + N_CHUNK]
                    y_sum += y_fit[idx_c].sum(axis=0, dtype=np.float64)
                    e_c = ckpt.orig.embed[ie_fit[idx_c]] if need_e else None
                    u_c = ckpt.orig.reads[iu_fit[idx_c]] if need_u else None
                    e_sum_c = e_c.sum(axis=0, dtype=np.float64) if e_c is not None else None
                    u_sum_c = u_c.sum(axis=0, dtype=np.float64) if u_c is not None else None
                    for bi, (is_u, mat_m) in enumerate(basis_specs):
                        src_s = u_sum_c if is_u else e_sum_c
                        if src_s is None:
                            continue
                        b_sums[bi] += src_s if mat_m is None else (src_s @ mat_m)

                yv_mu = y_sum / float(n_val_f)
                b_mus = [bs / float(n_val_f) for bs in b_sums]
                none_idx = np.flatnonzero(isn_fit)
                n_none_f = int(none_idx.size)
                if n_none_f > 0:
                    y_none_sum = np.zeros(d_m, dtype=np.float64)
                    for s0 in range(0, n_none_f, N_CHUNK):
                        y_none_sum += y_fit[none_idx[s0 : s0 + N_CHUNK]].sum(axis=0, dtype=np.float64)
                    y_none_mu = y_none_sum / float(n_none_f)
                    y_all_mu = (y_sum + y_none_sum) / float(n_val_f + n_none_f)
                else:
                    y_none_mu = None
                    y_all_mu = yv_mu

                # Pass 2: chunked `[k, k]` Gram matrix `G` and `[k]` `rhs` (on GPU float32 when available!)
                G = np.zeros((k, k), dtype=np.float64)
                rhs = np.zeros(k, dtype=np.float64)
                if use_gpu_ts:
                    yv_mu_g = torch.as_tensor(yv_mu.astype(np.float32), device=dev)
                    b_mus_g = [torch.as_tensor(bm.astype(np.float32), device=dev) for bm in b_mus]
                    mats_g = [_get_mat_g(m) for _, m in basis_specs]
                    G_g = torch.zeros((k, k), device=dev, dtype=acc_dt_ts)
                    rhs_g = torch.zeros(k, device=dev, dtype=acc_dt_ts)
                    for s0 in range(0, n_val_f, N_CHUNK):
                        idx_c = val_idx[s0 : s0 + N_CHUNK]
                        yc_g = torch.as_tensor(np.ascontiguousarray(y_fit[idx_c], dtype=np.float32), device=dev) - yv_mu_g
                        e_g = torch.as_tensor(np.ascontiguousarray(ckpt.orig.embed[ie_fit[idx_c]], dtype=np.float32), device=dev) if need_e else None
                        u_g = torch.as_tensor(np.ascontiguousarray(ckpt.orig.reads[iu_fit[idx_c]], dtype=np.float32), device=dev) if need_u else None
                        if use_m and Q_m_g is not None and sqrt_lam_g is not None:
                            yc_w = (yc_g @ Q_m_g) * sqrt_lam_g
                        else:
                            yc_w = yc_g
                        b_ws: list[torch.Tensor] = []
                        for bi, (is_u, _) in enumerate(basis_specs):
                            src_g = u_g if is_u else e_g
                            if src_g is None:
                                bc_g = torch.zeros_like(yc_g)
                            else:
                                mg = mats_g[bi]
                                bc_g = (src_g if mg is None else (src_g @ mg)) - b_mus_g[bi]
                            if use_m and Q_m_g is not None and sqrt_lam_g is not None:
                                b_ws.append((bc_g @ Q_m_g) * sqrt_lam_g)
                            else:
                                b_ws.append(bc_g)
                        for i in range(k):
                            rhs_g[i] += (b_ws[i] * yc_w).sum(dtype=acc_dt_ts)
                            for j in range(i, k):
                                v_ij = (b_ws[i] * b_ws[j]).sum(dtype=acc_dt_ts)
                                G_g[i, j] += v_ij
                                if j != i:
                                    G_g[j, i] += v_ij
                    G = G_g.cpu().numpy().astype(np.float64)
                    rhs = rhs_g.cpu().numpy().astype(np.float64)
                else:
                    for s0 in range(0, n_val_f, N_CHUNK):
                        idx_c = val_idx[s0 : s0 + N_CHUNK]
                        yc = y_fit[idx_c].astype(np.float64, copy=False) - yv_mu[None, :]
                        e_c = ckpt.orig.embed[ie_fit[idx_c]].astype(np.float64, copy=False) if need_e else None
                        u_c = ckpt.orig.reads[iu_fit[idx_c]].astype(np.float64, copy=False) if need_u else None
                        if use_m and Q_m is not None and sqrt_lam_m is not None:
                            yc_w = (yc @ Q_m) * sqrt_lam_m[None, :]
                        else:
                            yc_w = yc
                        b_ws_c: list[np.ndarray] = []
                        for bi, (is_u, mat_m) in enumerate(basis_specs):
                            src_c = u_c if is_u else e_c
                            if src_c is None:
                                bc = np.zeros_like(yc)
                            else:
                                bc = (src_c if mat_m is None else (src_c @ mat_m)) - b_mus[bi][None, :]
                            if use_m and Q_m is not None and sqrt_lam_m is not None:
                                b_ws_c.append((bc @ Q_m) * sqrt_lam_m[None, :])
                            else:
                                b_ws_c.append(bc)
                        for i in range(k):
                            rhs[i] += float(np.sum(b_ws_c[i] * yc_w))
                            for j in range(i, k):
                                v_ij = float(np.sum(b_ws_c[i] * b_ws_c[j]))
                                G[i, j] += v_ij
                                if j != i:
                                    G[j, i] += v_ij

                ridge_k = 1e-4 * max(1.0, float(np.mean(np.diag(G))) * 1e-4)
                G[np.diag_indices(k)] += ridge_k
                alpha = np.linalg.solve(G, rhs)
                b_vec = yv_mu.copy()
                for i in range(k):
                    b_vec -= alpha[i] * b_mus[i]
                w_none_v = (y_none_mu - b_vec) if y_none_mu is not None else np.zeros(d_m, dtype=np.float64)

                # Pass 3: chunked eval SSE / metric SSE (O(N_CHUNK * d) RAM!)
                if active_eval and bool((~isn_ev).any()):
                    ev_idx = np.flatnonzero(~isn_ev)
                    mu_ref = yv_mu
                else:
                    ev_idx = np.arange(int(y_ev.shape[0]), dtype=np.int64)
                    mu_ref = y_all_mu
                n_ev = int(ev_idx.size)
                if n_ev == 0:
                    return alpha, w_none_v, b_vec, 0.0, 0.0, 0.0, 0.0

                y_ev_sum = np.zeros(d_m, dtype=np.float64)
                for s0 in range(0, n_ev, N_CHUNK):
                    y_ev_sum += y_ev[ev_idx[s0 : s0 + N_CHUNK]].sum(axis=0, dtype=np.float64)
                y_ev_mu = y_ev_sum / float(n_ev)

                # Collapse effective linear maps `M_E_eff`, `M_U_eff` so eval takes <= 2 matmuls per chunk!
                eye_d_l = np.eye(d_m, dtype=np.float64)
                M_E_eff: np.ndarray | None = None
                M_U_eff: np.ndarray | None = None
                for i, (is_u, mat_m) in enumerate(basis_specs):
                    ai = float(alpha[i])
                    if abs(ai) <= 1e-12:
                        continue
                    term = (ai * eye_d_l) if mat_m is None else (ai * mat_m)
                    if is_u:
                        M_U_eff = term if M_U_eff is None else (M_U_eff + term)
                    else:
                        M_E_eff = term if M_E_eff is None else (M_E_eff + term)

                if use_gpu_ts:
                    b_vec_g = torch.as_tensor(b_vec.astype(np.float32), device=dev)
                    w_none_g = torch.as_tensor(w_none_v.astype(np.float32), device=dev)
                    y_ev_mu_g = torch.as_tensor(y_ev_mu.astype(np.float32), device=dev)
                    mu_ref_g = torch.as_tensor(mu_ref.astype(np.float32), device=dev)
                    ME_g = torch.as_tensor(np.ascontiguousarray(M_E_eff, dtype=np.float32), device=dev) if (M_E_eff is not None and d_e == d_m) else None
                    MU_g = torch.as_tensor(np.ascontiguousarray(M_U_eff, dtype=np.float32), device=dev) if (M_U_eff is not None and d_u == d_m) else None
                    emc_g = torch.zeros((), device=dev, dtype=acc_dt_ts)
                    emm_g = torch.zeros((), device=dev, dtype=acc_dt_ts)
                    vmv_g = torch.zeros((), device=dev, dtype=acc_dt_ts)
                    for s0 in range(0, n_ev, N_CHUNK):
                        idx_c = ev_idx[s0 : s0 + N_CHUNK]
                        yc_g = torch.as_tensor(np.ascontiguousarray(y_ev[idx_c], dtype=np.float32), device=dev)
                        yh_g = torch.zeros_like(yc_g)
                        if ME_g is not None:
                            eg = torch.as_tensor(np.ascontiguousarray(ckpt.orig.embed[ie_ev[idx_c]], dtype=np.float32), device=dev)
                            yh_g = yh_g + eg @ ME_g
                        if MU_g is not None:
                            ug = torch.as_tensor(np.ascontiguousarray(ckpt.orig.reads[iu_ev[idx_c]], dtype=np.float32), device=dev)
                            yh_g = yh_g + ug @ MU_g
                        isn_c = isn_ev[idx_c]
                        if bool(isn_c.any()):
                            isn_gt = torch.as_tensor(isn_c, device=dev, dtype=torch.bool)
                            yh_g = torch.where(isn_gt.unsqueeze(-1), w_none_g, yh_g)
                        yh_g = yh_g + b_vec_g
                        err_c = yc_g - yh_g
                        err_vc = yc_g - y_ev_mu_g
                        err_m = yc_g - mu_ref_g
                        if use_m and Q_m_g is not None and sqrt_lam_g is not None:
                            emc_g += ((err_c @ Q_m_g) * sqrt_lam_g).square().sum(dtype=acc_dt_ts)
                            emm_g += ((err_m @ Q_m_g) * sqrt_lam_g).square().sum(dtype=acc_dt_ts)
                            vmv_g += ((err_vc @ Q_m_g) * sqrt_lam_g).square().sum(dtype=acc_dt_ts)
                        else:
                            emc_g += err_c.square().sum(dtype=acc_dt_ts)
                            emm_g += err_m.square().sum(dtype=acc_dt_ts)
                            vmv_g += err_vc.square().sum(dtype=acc_dt_ts)
                    emc, emm, vmv = torch.stack([emc_g, emm_g, vmv_g]).cpu().tolist()
                    emc, emm, vmv = float(emc), float(emm), float(vmv)
                else:
                    emc = emm = vmv = 0.0
                    for s0 in range(0, n_ev, N_CHUNK):
                        idx_c = ev_idx[s0 : s0 + N_CHUNK]
                        yc = y_ev[idx_c].astype(np.float64, copy=False)
                        yh = np.zeros_like(yc)
                        if M_E_eff is not None and d_e == d_m:
                            yh += ckpt.orig.embed[ie_ev[idx_c]].astype(np.float64, copy=False) @ M_E_eff
                        if M_U_eff is not None and d_u == d_m:
                            yh += ckpt.orig.reads[iu_ev[idx_c]].astype(np.float64, copy=False) @ M_U_eff
                        isn_c = isn_ev[idx_c]
                        if bool(isn_c.any()):
                            yh[isn_c] = w_none_v
                        yh += b_vec[None, :]
                        err_c = yc - yh
                        err_vc = yc - y_ev_mu[None, :]
                        err_m = yc - mu_ref[None, :]
                        if use_m and Q_m is not None and lam_m is not None:
                            emc += float(np.sum(((err_c @ Q_m) ** 2) * lam_m[None, :]))
                            emm += float(np.sum(((err_m @ Q_m) ** 2) * lam_m[None, :]))
                            vmv += float(np.sum(((err_vc @ Q_m) ** 2) * lam_m[None, :]))
                        else:
                            emc += float(np.sum(err_c ** 2))
                            emm += float(np.sum(err_m ** 2))
                            vmv += float(np.sum(err_vc ** 2))

                r2 = 1.0 - emc / max(vmv, 1e-12) if vmv > 1e-12 else 0.0
                return alpha, w_none_v, b_vec, r2, emc, emm, vmv

            # Internal train-only split for model selection (ZERO val-split `Y_va` leakage!)
            use_in_split = vs >= 4
            if use_in_split:
                vs_in = vs // 2
                n_in_tr = vs_in * Tq_a
                if int((~is_n_flat_tr[:n_in_tr]).sum()) < 2 or int((~is_n_flat_tr[n_in_tr:]).sum()) < 2:
                    use_in_split = False
            if use_in_split:
                n_in_tr = (vs // 2) * Tq_a
                s_fit = slice(0, n_in_tr)
                s_ev = slice(n_in_tr, None)
            else:
                s_fit = slice(None)
                s_ev = slice(None)

            eye_d = np.eye(d_m, dtype=np.float64)
            P_o: np.ndarray | None = None
            if Q_o is not None and Q_o.ndim == 2 and Q_o.shape[0] == d_m and Q_o.shape[1] < d_m:
                Q_o64 = Q_o.astype(np.float64, copy=False)
                P_o = Q_o64 @ Q_o64.T  # exact orthogonal projector onto span(W_o)

            rs_l = cache.cached_rs_lenses
            has_rs = (
                allow_rs_lens
                and rs_l is not None
                and ssub in ("attn", "mlp")
                and 0 <= sl < rs_l.S_attn.shape[0]
                and rs_l.S_attn.shape[1] == d_m
            )
            S_l: np.ndarray | None = None
            R_l: np.ndarray | None = None
            S_l_T: np.ndarray | None = None
            S_l_T_Po: np.ndarray | None = None
            R_l_Po: np.ndarray | None = None
            if has_rs:
                assert rs_l is not None
                S_l = rs_l.s_write_basis(sl, ssub)
                S_l_T = np.ascontiguousarray(S_l.T, dtype=np.float64)
                R_l = (rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl]).astype(np.float64)
                if P_o is not None:
                    S_l_T_Po = S_l_T @ P_o
                    R_l_Po = R_l @ P_o

            cands_2: list[tuple[str, list[tuple[bool, np.ndarray | None]], np.ndarray | None, np.ndarray | None]] = [
                ("base2", [(False, None), (True, None)], None, None),
            ]
            if P_o is not None:
                cands_2.append(("proj2", [(False, P_o), (True, P_o)], P_o, P_o))
                if has_rs and S_l_T_Po is not None and R_l_Po is not None:
                    cands_2.append(("proj_rs2", [(False, S_l_T_Po), (True, R_l_Po)], S_l_T_Po, R_l_Po))

            best2_r2_in = -1e9
            best2_meta: tuple[list[tuple[bool, np.ndarray | None]], np.ndarray | None, np.ndarray | None] = (
                [(False, None), (True, None)], None, None,
            )
            for c_nm, specs_c, m_e_c, m_u_c in cands_2:
                _, _, _, r2_in, _, _, _ = _fit_and_eval_chunked(
                    specs_c,
                    idx_e_tr[s_fit], idx_u_tr[s_fit], Y_tr_raw[s_fit], is_n_flat_tr[s_fit],
                    idx_e_tr[s_ev], idx_u_tr[s_ev], Y_tr_raw[s_ev], is_n_flat_tr[s_ev],
                    active_eval=active_only_r2,
                )
                if r2_in > best2_r2_in + (0.005 if c_nm != "base2" else -1e9):
                    best2_r2_in = r2_in
                    best2_meta = (specs_c, m_e_c, m_u_c)

            win_is_4 = False
            win_4_proj_po = False
            best_r2_in = best2_r2_in
            if has_rs and S_l_T is not None and R_l is not None:
                cands_4: list[tuple[bool, list[tuple[bool, np.ndarray | None]]]] = [
                    (False, [(False, None), (True, None), (False, S_l_T), (True, R_l)]),
                ]
                if P_o is not None and S_l_T_Po is not None and R_l_Po is not None:
                    cands_4.append((True, [(False, P_o), (True, P_o), (False, S_l_T_Po), (True, R_l_Po)]))
                best4_r2_in = -1e9
                best4_po = False
                for is_po4, specs_4 in cands_4:
                    _, _, _, r2_4_in, _, _, _ = _fit_and_eval_chunked(
                        specs_4,
                        idx_e_tr[s_fit], idx_u_tr[s_fit], Y_tr_raw[s_fit], is_n_flat_tr[s_fit],
                        idx_e_tr[s_ev], idx_u_tr[s_ev], Y_tr_raw[s_ev], is_n_flat_tr[s_ev],
                        active_eval=active_only_r2,
                    )
                    if r2_4_in > best4_r2_in:
                        best4_r2_in = r2_4_in
                        best4_po = is_po4
                if best4_r2_in > best2_r2_in + 0.02 and best4_r2_in > max(0.0, best2_r2_in) / 0.98:
                    win_is_4 = True
                    win_4_proj_po = best4_po
                    best_r2_in = best4_r2_in

            # Refit ONLY the single winning configuration on full `[:vs]` and evaluate `[vs:]` ONCE!
            if win_is_4:
                assert S_l_T is not None and R_l is not None
                if win_4_proj_po and P_o is not None and S_l_T_Po is not None and R_l_Po is not None:
                    specs_win = [(False, P_o), (True, P_o), (False, S_l_T_Po), (True, R_l_Po)]
                else:
                    specs_win = [(False, None), (True, None), (False, S_l_T), (True, R_l)]
                a_w, wn_w, b_w, r2_va, emc_va, emm_va, vmv_va = _fit_and_eval_chunked(
                    specs_win,
                    idx_e_tr, idx_u_tr, Y_tr_raw, is_n_flat_tr,
                    idx_e_va, idx_u_va, Y_va_raw, is_n_flat_va,
                    active_eval=active_only_r2,
                )
                M_E = float(a_w[0]) * eye_d + float(a_w[2]) * S_l_T
                M_U = float(a_w[1]) * eye_d + float(a_w[3]) * R_l
                if win_4_proj_po and P_o is not None:
                    M_E = M_E @ P_o
                    M_U = M_U @ P_o
                best_proj = np.stack([M_E, M_U], axis=0).astype(np.float32)
            else:
                specs_win, m_e_w, m_u_w = best2_meta
                a_w, wn_w, b_w, r2_va, emc_va, emm_va, vmv_va = _fit_and_eval_chunked(
                    specs_win,
                    idx_e_tr, idx_u_tr, Y_tr_raw, is_n_flat_tr,
                    idx_e_va, idx_u_va, Y_va_raw, is_n_flat_va,
                    active_eval=active_only_r2,
                )
                if m_e_w is None and m_u_w is None:
                    best_proj = a_w.astype(np.float32)
                else:
                    assert m_e_w is not None and m_u_w is not None
                    best_proj = np.stack([float(a_w[0]) * m_e_w, float(a_w[1]) * m_u_w], axis=0).astype(np.float32)

            return (
                best_proj,
                wn_w.astype(np.float32).reshape(1, d_m),
                b_w.astype(np.float32),
                float(r2_va),
                float(emc_va),
                float(emm_va),
                float(vmv_va),
                float(best_r2_in),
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
            float,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site or sv_full.data.ndim != 2:
                return [], {}, 0.0, None, 1.0, 0.0
            d_m = ckpt.remainder.d
            arr_full = np.rint(sv_full.data.detach().cpu().numpy()).astype(np.int64)
            is_n_full = sv_full.is_none.detach().cpu().numpy() if sv_full.is_none is not None else None
            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            tot_emc = 0.0
            tot_emm = 0.0
            tot_vmv = 0.0
            r2_sel_sum = 0.0
            n_va_tot = 0
            unit_act_np: np.ndarray | None = None

            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = int(delta_s.shape[1])
                idx_s = arr_full[:, -1:] if (Tq_s == 1 and arr_full.shape[1] > 1) else arr_full
                isn_s = (is_n_full[:, -1:] if (Tq_s == 1 and is_n_full.shape[1] > 1) else is_n_full) if is_n_full is not None else None
                Q_o_s = _extract_bank_Wo_basis(ckpt.remainder, s_units, d_m)
                proj_s, wn_s, b_s, _r2_s, emc_s, emm_s, vmv_s, r2_sel_s = _fit_tok_scalar_on_arrays(
                    idx_s, isn_s, delta_s, sl, ssub, allow_rs_lens=True, Q_o=Q_o_s,
                )
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                n_va_tot += int(Y_va_s.shape[0])
                tot_emc += emc_s
                tot_emm += emm_s
                tot_vmv += vmv_s
                r2_sel_sum += r2_sel_s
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

            r2_v = 1.0 - tot_emc / max(tot_vmv, 1e-12) if tot_vmv > 1e-12 else 0.0
            r2_sel_avg = r2_sel_sum / max(1, len(by_site))
            site_var_va = tot_vmv / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (tot_emm > 1e-12 and tot_emc > 0.99 * tot_emm):
                return [], {}, r2_v, None, site_var_va, r2_sel_avg
            unit_act_t: torch.Tensor | None = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t, site_var_va, r2_sel_avg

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
            float,
            np.ndarray | None,
            float,
        ]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None, 1.0, None, 0.0
            d_m = ckpt.remainder.d
            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            em_cand_c = 0.0
            em_mean_c = 0.0
            vm_va_c = 0.0
            r2_sel_sum = 0.0
            n_va_tot = 0
            unit_act_np: np.ndarray | None = None
            single_site_feats: np.ndarray | None = None
            rs_l = cache.cached_rs_lenses

            # Precompute `np.unique(idx, return_inverse=True)` ONCE across bases when non-vec-ema!
            is_ema_ex = (expr_c is not None) and (_match_vec_ema_onehot(expr_c) is not None)
            precomp_by_v: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[int, ...]]] = {}
            sv_arr_np: np.ndarray | None = None
            sv_isn_np: np.ndarray | None = None
            if (not is_ema_ex) and sv_full is not None and sv_full.data.ndim == 2:
                sv_arr_np = np.rint(sv_full.data.detach().cpu().numpy()).astype(np.int64)
                sv_isn_np = sv_full.is_none.detach().cpu().numpy() if sv_full.is_none is not None else None

            def _get_precomp_idx(basis_nm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[int, ...]] | None:
                if sv_arr_np is None:
                    return None
                v_sz = int(ckpt.orig.reads.shape[0] if basis_nm == "W_U" else ckpt.orig.embed.shape[0])
                hit_p = precomp_by_v.get(v_sz)
                if hit_p is None:
                    idx_c = np.clip(sv_arr_np, 0, v_sz - 1)
                    uids_c, inv_c = np.unique(idx_c, return_inverse=True)
                    hit_p = (uids_c, inv_c, sv_isn_np, sv_arr_np.shape)
                    precomp_by_v[v_sz] = hit_p
                return hit_p

            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = int(delta_s.shape[1])
                if sv_isn_np is not None:
                    isn_tr_s = sv_isn_np[:vs, -1:] if (Tq_s == 1 and sv_isn_np.shape[1] > 1) else sv_isn_np[:vs]
                    n_active_tr = int((~isn_tr_s).sum())
                else:
                    n_active_tr = int(vs * Tq_s)
                # Sample-complexity guard: cap rank & scale ridge inversely with `n_active_tr`!
                r_cap_sc = max(1, n_active_tr // 16)
                r_max = min(12, len(s_units), max(1, f_cap_t1 - 1), d_m, r_cap_sc)
                ridge_tp = 1e-4 * max(1.0, 256.0 / max(1, n_active_tr))

                U_v = _extract_bank_Wv_basis(ckpt.remainder, s_units, r_max)
                R_l_tp = (
                    (rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl])
                    if (rs_l is not None and 0 <= sl < rs_l.n_layers and ssub in ("attn", "mlp"))
                    else None
                )
                U_o = _extract_bank_Wo_basis(ckpt.remainder, s_units, r_max, transport=R_l_tp)
                basis_cands: list[tuple[str, np.ndarray]] = []
                if U_v is not None:
                    basis_cands.append(("W_E", U_v))
                if U_o is not None:
                    basis_cands.append(("W_U", U_o))
                if U_v is not None:
                    basis_cands.append(("W_U", U_v))
                if not basis_cands:
                    return [], {}, 0.0, None, 1.0, None, 0.0

                Y_tr_s = delta_s[:vs].reshape(-1, d_m)
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                n_va_tot += int(Y_va_s.shape[0])
                s_metric = _get_site_metric(sl, ssub)
                use_m_tp = s_metric is not None and Y_va_s.shape[1] == s_metric[0].shape[0]
                lam_m, Q_m = s_metric if use_m_tp else (None, None)
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
                err_va_c = Y_va_s - Y_va_s.mean(axis=0, keepdims=True)
                err_mean = Y_va_s - mu_tr_s.reshape(1, -1)
                if use_m_tp:
                    assert lam_m is not None and Q_m is not None
                    vm_va_s = float(np.sum(((err_va_c @ Q_m) ** 2) * lam_m[None, :]))
                    em_mean_s = float(np.sum(((err_mean @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    vm_va_s = float(np.sum(err_va_c ** 2))
                    em_mean_s = float(np.sum(err_mean ** 2))

                # Select basis strictly on internal train split (ZERO val-split `Y_va_s` leakage!)
                use_in_tp = vs >= 4
                n_in_tr = (vs // 2) * Tq_s if use_in_tp else Y_tr_s.shape[0]
                Y_in_tr = Y_tr_s[:n_in_tr] if use_in_tp else Y_tr_s
                Y_in_ev = Y_tr_s[n_in_tr:] if use_in_tp else Y_tr_s
                err_in_vc = Y_in_ev - Y_in_ev.mean(axis=0, keepdims=True)
                if use_m_tp:
                    assert lam_m is not None and Q_m is not None
                    vm_in_ev = float(np.sum(((err_in_vc @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    vm_in_ev = float(np.sum(err_in_vc ** 2))

                best_tp_sel: tuple[float, str, np.ndarray, np.ndarray] | None = None
                for cand_basis, U_cand in basis_cands:
                    feats_cand = _eval_tok_proj_features(
                        sv_full, expr_c, U_cand, ckpt.orig, x_cpu_full, eval_env_t1,
                        include_none_col=True, encode_token=encode_token, tokenizer=ckpt.tokenizer,
                        basis=cand_basis, precomputed_idx=_get_precomp_idx(cand_basis),
                    )
                    if feats_cand is None:
                        continue
                    f_s = feats_cand[:, -1:] if (Tq_s == 1 and feats_cand.shape[1] > 1) else feats_cand
                    X_tr_all = f_s[:vs].reshape(-1, f_s.shape[-1])
                    X_in_tr = X_tr_all[:n_in_tr] if use_in_tp else X_tr_all
                    X_in_ev = X_tr_all[n_in_tr:] if use_in_tp else X_tr_all
                    W_in, b_in = _fit_bridge(X_in_tr, Y_in_tr, ridge=ridge_tp, site_metric=s_metric)
                    err_in_c = Y_in_ev - (X_in_ev @ W_in.astype(np.float64) + b_in.astype(np.float64))
                    if use_m_tp:
                        assert lam_m is not None and Q_m is not None
                        em_in_c = float(np.sum(((err_in_c @ Q_m) ** 2) * lam_m[None, :]))
                    else:
                        em_in_c = float(np.sum(err_in_c ** 2))
                    r2_in_m = 1.0 - em_in_c / max(vm_in_ev, 1e-12) if vm_in_ev > 1e-12 else 0.0
                    if best_tp_sel is None or r2_in_m > best_tp_sel[0]:
                        best_tp_sel = (r2_in_m, cand_basis, U_cand, feats_cand)

                if best_tp_sel is None:
                    return [], {}, 0.0, None, 1.0, None, 0.0
                r2_in_win, best_basis, best_U, feats_p = best_tp_sel
                r2_sel_sum += r2_in_win

                # Refit ONLY the winning basis on full `[:vs]` and evaluate `[vs:]` ONCE!
                f_s_w = feats_p[:, -1:] if (Tq_s == 1 and feats_p.shape[1] > 1) else feats_p
                X_tr_s = f_s_w[:vs].reshape(-1, f_s_w.shape[-1])
                X_va_s = f_s_w[vs:].reshape(-1, f_s_w.shape[-1])
                W_b, b_b = _fit_bridge(X_tr_s, Y_tr_s, ridge=ridge_tp, site_metric=s_metric)
                err_va_cand = Y_va_s - (X_va_s @ W_b.astype(np.float64) + b_b.astype(np.float64))
                if use_m_tp:
                    assert lam_m is not None and Q_m is not None
                    em_va_s = float(np.sum(((err_va_cand @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    em_va_s = float(np.sum(err_va_cand ** 2))

                if len(by_site) == 1:
                    single_site_feats = feats_p
                em_cand_c += em_va_s
                em_mean_c += em_mean_s
                vm_va_c += vm_va_s
                brs.append(SiteBridge(
                    layer=sl, sublayer=ssub, feat_kind="tok_proj",
                    domain=(sv_full.domain if sv_full is not None else ckpt.orig.vocab),
                    W=W_b, b=b_b, proj=best_U, basis=best_basis,
                ))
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

            r2_v = 1.0 - em_cand_c / max(vm_va_c, 1e-12) if vm_va_c > 1e-12 else 0.0
            r2_sel_avg = r2_sel_sum / max(1, len(by_site))
            site_var_va = vm_va_c / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (em_mean_c > 1e-12 and em_cand_c > 0.99 * em_mean_c):
                return [], {}, r2_v, None, site_var_va, None, r2_sel_avg
            unit_act_t: torch.Tensor | None = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t, site_var_va, single_site_feats, r2_sel_avg

        base_out_hid_cache: tuple[torch.Tensor, torch.Tensor, float, int] | None = None
        base_out_draft_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def _compute_output_hidden_delta(
            unit_list: list[str],
        ) -> tuple[np.ndarray, torch.Tensor, int, float, torch.Tensor] | None:
            """Compute tangent-projected post-final-norm `(delta_hid [B, Tq_o, d], nr_draft, Tq_o, rel_pert, nr_with)`."""
            nonlocal base_out_hid_cache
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
            if base_out_hid_cache is None:
                r_out_t = hyb_t1.resid["output"]
                if ckpt.orig.readout == "last" and int(r_out_t.shape[1]) > 1:
                    r_out_t = r_out_t[:, -1:]
                Tq_o = int(r_out_t.shape[1])
                r_out_d = r_out_t.detach().to(device=dev, dtype=torch.float32)
                nr_with = F.rms_norm(r_out_d, (d_m,), None, asm.EPS)
                r_out_norm = float(r_out_d.norm().item())
                base_out_hid_cache = (r_out_d, nr_with, r_out_norm, Tq_o)
            else:
                r_out_d, nr_with, r_out_norm, Tq_o = base_out_hid_cache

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

            rel_pert = float(delta_r_out.norm().item()) / max(r_out_norm, 1e-6)
            nr_draft = F.rms_norm(r_out_d - delta_r_out, (d_m,), None, asm.EPS)
            delta_raw = nr_with - nr_draft
            u_hat = nr_draft / nr_draft.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            delta_tan = delta_raw - (delta_raw * u_hat).sum(dim=-1, keepdim=True) * u_hat
            delta_hid = delta_tan.cpu().numpy().astype(np.float64)  # [B, Tq_o, d]
            return delta_hid, nr_draft, Tq_o, rel_pert, nr_with

        def _compute_post_draft_delta_and_top1(
            unit_list: list[str],
            *,
            need_margin: bool = False,
            need_entropy: bool = False,
        ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None:
            """Compute tangent-projected post-final-norm `(delta_hid, draft_top1, draft_margin_or_None, draft_entropy_or_None, Tq_o)`."""
            nonlocal base_out_draft_cache
            oh_pack = _compute_output_hidden_delta(unit_list)
            if oh_pack is None:
                return None
            delta_hid, nr_draft, Tq_o, rel_pert, nr_with = oh_pack
            W_U_r = prep_rem.reads if prep_rem is not None else torch.as_tensor(np.ascontiguousarray(ckpt.remainder.reads), device=dev, dtype=dt)
            if rel_pert < 0.05:
                if base_out_draft_cache is None:
                    base_out_draft_cache = _draft_stats_from_hidden(nr_with.to(dtype=W_U_r.dtype), W_U_r)
                base_dt1, base_dmar, base_dent = base_out_draft_cache
                return (
                    delta_hid,
                    base_dt1,
                    (base_dmar if (need_margin or need_entropy) else None),
                    (base_dent if need_entropy else None),
                    Tq_o,
                )
            if need_entropy:
                draft_top1, draft_margin, draft_entropy = _draft_stats_from_hidden(nr_draft.to(dtype=W_U_r.dtype), W_U_r)
            elif need_margin:
                draft_top1, draft_margin = _draft_top1_and_margin_from_hidden(nr_draft.to(dtype=W_U_r.dtype), W_U_r)
                draft_entropy = None
            else:
                draft_top1 = _draft_top1_from_hidden(nr_draft.to(dtype=W_U_r.dtype), W_U_r)
                draft_margin = None
                draft_entropy = None
            return delta_hid, draft_top1, draft_margin, draft_entropy, Tq_o

        def _fit_t1_output_tok_scalar_bridge(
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
            float,
        ]:
            """Fit final-layer (`l == L - 1`) output-space `tok_scalar` bridge (`sublayer='output'`, DOF=2)
            for `induction`/`dup-copy` with active-only `r2` check (`~is_none`), gated downstream by global+active KL."""
            if sv_full.data.ndim != 2:
                return [], {}, 0.0, None, 1.0, 0.0
            oh_pack = _compute_output_hidden_delta(unit_list)
            if oh_pack is None:
                return [], {}, 0.0, None, 1.0, 0.0
            delta_hid, _, Tq_o, _, _ = oh_pack
            d_m = ckpt.remainder.d
            arr_full = np.rint(sv_full.data.detach().cpu().numpy()).astype(np.int64)
            is_n_full = sv_full.is_none.detach().cpu().numpy() if sv_full.is_none is not None else None
            idx_o = arr_full[:, -1:] if (Tq_o == 1 and arr_full.shape[1] > 1) else arr_full
            isn_o = (is_n_full[:, -1:] if (Tq_o == 1 and is_n_full.shape[1] > 1) else is_n_full) if is_n_full is not None else None
            # Deterministic 0-extra-DOF output-space `P_{W_o}` projector (transported by `R_{L-1}` if available)
            u_sites = {st for u in unit_list if (st := _unit_site(u)) is not None}
            rs_l = cache.cached_rs_lenses
            R_last: np.ndarray | None = None
            if len(u_sites) == 1 and rs_l is not None:
                sl_o, ssub_o = next(iter(u_sites))
                if 0 <= sl_o < rs_l.n_layers:
                    R_last = rs_l.R_attn[sl_o] if ssub_o == "attn" else rs_l.R_mlp[sl_o]
            Q_o_out = _extract_bank_Wo_basis(ckpt.remainder, unit_list, d_m, transport=R_last)
            sl_last = max(0, ckpt.orig.n_layers - 1)
            proj_s, wn_s, b_s, r2_v, emc_s, emm_s, vmv_s, r2_sel = _fit_tok_scalar_on_arrays(
                idx_o, isn_o, delta_hid, sl_last, "output",
                allow_rs_lens=False, Q_o=Q_o_out, active_only_r2=True,
            )
            site_var_va = vmv_s / max(1, int(delta_hid[vs:].shape[0] * delta_hid[vs:].shape[1]))
            if (min_r2 is not None and r2_v < min_r2) or (emm_s > 1e-12 and emc_s > 0.99 * emm_s):
                return [], {}, r2_v, None, site_var_va, r2_sel
            br_out = SiteBridge(
                layer=sl_last, sublayer="output", feat_kind="tok_scalar",
                domain=sv_full.domain or ckpt.orig.vocab, W=wn_s, b=b_s, proj=proj_s,
            )
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            unit_act_t: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                mu_tr_s = delta_hid[:vs].reshape(-1, d_m).mean(axis=0, dtype=np.float64)
                mi_map[(sl_last, "output")] = torch.as_tensor(
                    mu_tr_s.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt
                )
                if Tq_o == T or ckpt.orig.readout == "last":
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    um_np = _unit_active_mask_from_dev_norm_np(dev_n)
                    if ckpt.orig.readout == "last" and um_np.ndim == 2 and um_np.shape[1] > 1:
                        um_np = um_np[:, -1:]
                    if use_guard and int(x_val.shape[0]) > um_np.shape[0]:
                        pad_u = np.zeros((int(x_val.shape[0]) - um_np.shape[0], um_np.shape[1]), dtype=bool)
                        um_np = np.concatenate([um_np, pad_u], axis=0)
                    if bool(um_np.any()):
                        unit_act_t = torch.as_tensor(um_np, dtype=torch.bool)
            return [br_out], mi_map, r2_v, unit_act_t, site_var_va, r2_sel

        def _fit_r_refine_bridge(
            unit_list: list[str],
            draft_trig: list[int],
            *,
            draft_margin_pred: tuple[str, float] | None = None,
            draft_stat_kind: str = "margin",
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
            """Fit a post-draft `r-refine` or `r-confidence` bridge in tangent-projected post-final-norm output space."""
            if not draft_trig and draft_margin_pred is None:
                return [], [], 0.0, None, None, 1.0
            pd_pack = _compute_post_draft_delta_and_top1(
                unit_list,
                need_margin=(draft_margin_pred is not None and draft_stat_kind != "entropy"),
                need_entropy=(draft_margin_pred is not None and draft_stat_kind == "entropy"),
            )
            if pd_pack is None:
                return [], [], 0.0, None, None, 1.0
            delta_hid, draft_top1, draft_margin, draft_entropy, Tq_o = pd_pack
            d_m = ckpt.remainder.d
            if draft_margin_pred is not None:
                stat_t = draft_entropy if draft_stat_kind == "entropy" else draft_margin
                assert stat_t is not None
                m_t = _margin_pred_mask(stat_t, draft_margin_pred)
                if draft_trig:
                    m_t = m_t & _isin_tensor(draft_top1, draft_trig)
            else:
                m_t = _isin_tensor(draft_top1, draft_trig)
            feats_pd = m_t.float().cpu().numpy().astype(np.float64)  # [B, Tq_o, 1]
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
                if Tq_o == T or ckpt.orig.readout == "last":
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    um_np = _unit_active_mask_from_dev_norm_np(dev_n)
                    if ckpt.orig.readout == "last" and um_np.ndim == 2 and um_np.shape[1] > 1:
                        um_np = um_np[:, -1:]
                    if use_guard and int(x_val.shape[0]) > um_np.shape[0]:
                        pad_u = np.zeros((int(x_val.shape[0]) - um_np.shape[0], um_np.shape[1]), dtype=bool)
                        um_np = np.concatenate([um_np, pad_u], axis=0)
                    if bool(um_np.any()):
                        unit_act_t = torch.as_tensor(um_np, dtype=torch.bool)
            return [br_post], mean_pd, r2_v, feats_pd, unit_act_t, site_var_va

        site_rr_top1_cache: dict[tuple[int, str], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, np.ndarray | None]]] = {}

        def _fit_r_refine_site_bridges(
            unit_list: list[str],
            draft_trig: list[int],
            *,
            draft_margin_pred: tuple[str, float] | None = None,
            draft_stat_kind: str = "margin",
            pred_in_mask: np.ndarray | None = None,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            dict[tuple[int, str], torch.Tensor],
            float,
            np.ndarray | None,
            torch.Tensor | None,
            float,
        ]:
            """Fit `r-refine` or `r-confidence` bridges directly at `(sl, ssub)` with internal-split R_site selection
            (zero val-split leakage) and metric-weighted `r2_v`."""
            if (not draft_trig and draft_margin_pred is None) or ckpt.orig.out <= 1:
                return [], {}, 0.0, None, None, 1.0
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None, None, 1.0
            d_m = ckpt.remainder.d
            W_U_r = (
                prep_rem.reads
                if prep_rem is not None
                else torch.as_tensor(np.ascontiguousarray(ckpt.remainder.reads), device=dev, dtype=dt)
            )
            rs_l = cache.cached_rs_lenses
            _sh_run_ref = cache.shared_io.get("_draft_cache_run_ref")
            _sh_run_ok = callable(_sh_run_ref) and (_sh_run_ref() is hyb_t1)
            shared_dt1_map = cache.shared_io.get("draft_top1_cache") if _sh_run_ok else None
            shared_dmar_map = cache.shared_io.get("draft_margin_cache") if _sh_run_ok else None
            shared_dent_map = cache.shared_io.get("draft_entropy_cache") if _sh_run_ok else None
            need_ent_call = draft_margin_pred is not None and draft_stat_kind == "entropy"
            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}
            em_cand_c = 0.0
            em_mean_c = 0.0
            vm_va_c = 0.0
            n_va_tot = 0
            unit_act_np: np.ndarray | None = None
            feats_rep: np.ndarray | None = None

            for (sl, ssub), s_units in sorted(by_site.items()):
                sname = f"L{sl} {ssub}"
                if sname not in hyb_t1.resid:
                    return [], {}, 0.0, None, None, 1.0
                cached_cands = site_rr_top1_cache.get((sl, ssub))
                if cached_cands is None or (need_ent_call and any(c_ent is None for _, _, c_ent, _ in cached_cands)):
                    r_site_t = hyb_t1.resid[sname].detach().to(device=dev, dtype=dt)
                    if sl == ckpt.orig.n_layers - 1 and ckpt.orig.readout == "last" and int(r_site_t.shape[1]) > 1:
                        r_site_t = r_site_t[:, -1:]
                    cached_cands = []
                    if rs_l is not None and 0 <= sl < rs_l.n_layers:
                        r_dc_mat = rs_l.r_draft_conditioned(sl, ssub, W_U_r)
                        R_dc_f32 = np.ascontiguousarray(r_dc_mat, dtype=np.float32)
                        # Reuse `dual_lens` `draft_top1_cache` / `draft_margin_cache` / `draft_entropy_cache` when shape-matched!
                        reused_sh = False
                        if isinstance(shared_dt1_map, dict) and isinstance(shared_dmar_map, dict):
                            sh_t1 = shared_dt1_map.get((sl, ssub))
                            sh_mr = shared_dmar_map.get((sl, ssub))
                            sh_en = shared_dent_map.get((sl, ssub)) if isinstance(shared_dent_map, dict) else None
                            ent_ok = (not need_ent_call) or (
                                sh_en is not None
                                and tuple(sh_en.shape[:2]) == (int(r_site_t.shape[0]), int(r_site_t.shape[1]))
                            )
                            if (
                                sh_t1 is not None and sh_mr is not None and ent_ok
                                and tuple(sh_t1.shape[:2]) == (int(r_site_t.shape[0]), int(r_site_t.shape[1]))
                            ):
                                cached_cands.append((
                                    torch.as_tensor(sh_t1, device=dev, dtype=torch.long),
                                    torch.as_tensor(sh_mr, device=dev, dtype=torch.float32),
                                    (torch.as_tensor(sh_en, device=dev, dtype=torch.float32) if sh_en is not None else None),
                                    R_dc_f32,
                                ))
                                reused_sh = True
                        if not reused_sh:
                            R_t_dc = torch.as_tensor(R_dc_f32, device=dev, dtype=dt)
                            dt1_dc, dmar_dc, dent_dc = _draft_stats_from_hidden(r_site_t @ R_t_dc.T, W_U_r)
                            cached_cands.append((dt1_dc, dmar_dc, dent_dc, R_dc_f32))
                        r_raw_mat = rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl]
                        R_raw_f32 = np.ascontiguousarray(r_raw_mat, dtype=np.float32)
                        R_t_raw = torch.as_tensor(R_raw_f32, device=dev, dtype=dt)
                        dt1_raw, dmar_raw, dent_raw = _draft_stats_from_hidden(r_site_t @ R_t_raw.T, W_U_r)
                        cached_cands.append((dt1_raw, dmar_raw, dent_raw, R_raw_f32))
                    # Identity residual projection
                    dt1_id, dmar_id, dent_id = _draft_stats_from_hidden(r_site_t, W_U_r)
                    cached_cands.append((dt1_id, dmar_id, dent_id, None))
                    site_rr_top1_cache[(sl, ssub)] = cached_cands

                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = int(delta_s.shape[1])
                Y_tr_s = delta_s[:vs].reshape(-1, d_m)
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                if float(np.var(Y_va_s)) < 1e-12:
                    return [], {}, 0.0, feats_rep, None, 1.0
                n_va_tot += int(Y_va_s.shape[0])
                s_metric = _get_site_metric(sl, ssub)
                use_m_rr = s_metric is not None and Y_va_s.shape[1] == s_metric[0].shape[0]
                lam_m, Q_m = s_metric if use_m_rr else (None, None)
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
                err_va_c = Y_va_s - Y_va_s.mean(axis=0, keepdims=True)
                err_mean = Y_va_s - mu_tr_s.reshape(1, -1)
                if use_m_rr:
                    assert lam_m is not None and Q_m is not None
                    em_mean_s = float(np.sum(((err_mean @ Q_m) ** 2) * lam_m[None, :]))
                    vm_va_s = float(np.sum(((err_va_c @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    em_mean_s = float(np.sum(err_mean ** 2))
                    vm_va_s = float(np.sum(err_va_c ** 2))

                # Select `R_site` strictly on internal train split (ZERO val-split `Y_va_s` leakage!)
                use_in_rr = vs >= 4
                n_in_tr = (vs // 2) * Tq_s if use_in_rr else Y_tr_s.shape[0]
                Y_in_tr = Y_tr_s[:n_in_tr] if use_in_rr else Y_tr_s
                Y_in_ev = Y_tr_s[n_in_tr:] if use_in_rr else Y_tr_s
                err_in_vc = Y_in_ev - Y_in_ev.mean(axis=0, keepdims=True)
                if use_m_rr:
                    assert lam_m is not None and Q_m is not None
                    vm_in_ev = float(np.sum(((err_in_vc @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    vm_in_ev = float(np.sum(err_in_vc ** 2))

                best_rr_sel: tuple[float, np.ndarray | None, np.ndarray] | None = None
                for dt1_c, dmar_c, dent_c, R_f32_c in cached_cands:
                    if draft_margin_pred is not None:
                        stat_c = dent_c if draft_stat_kind == "entropy" else dmar_c
                        if stat_c is None:
                            continue
                        m_c = _margin_pred_mask(stat_c, draft_margin_pred)
                        if draft_trig:
                            m_c = m_c & _isin_tensor(dt1_c, draft_trig)
                    else:
                        m_c = _isin_tensor(dt1_c, draft_trig)
                    feats_c = m_c.float().cpu().numpy().astype(np.float64)
                    if pred_in_mask is not None:
                        pm_np = pred_in_mask.astype(np.float64)
                        if feats_c.shape[1] == 1 and pm_np.shape[1] > 1:
                            pm_np = pm_np[:, -1:]
                        feats_c = feats_c * pm_np[..., None]
                    f_s = feats_c[:, -1:] if (Tq_s == 1 and feats_c.shape[1] > 1) else feats_c
                    X_tr_all = f_s[:vs].reshape(-1, 1)
                    if float(np.var(X_tr_all)) < 1e-10:
                        continue
                    X_in_tr = X_tr_all[:n_in_tr] if use_in_rr else X_tr_all
                    X_in_ev = X_tr_all[n_in_tr:] if use_in_rr else X_tr_all
                    if float(np.var(X_in_tr)) < 1e-10:
                        X_in_tr = X_tr_all
                        X_in_ev = X_tr_all
                        Y_fit_i = Y_tr_s
                        Y_ev_i = Y_tr_s
                        e_vc_i = Y_ev_i - Y_ev_i.mean(axis=0, keepdims=True)
                        vm_ev_i = (
                            float(np.sum(((e_vc_i @ Q_m) ** 2) * lam_m[None, :]))
                            if (use_m_rr and lam_m is not None and Q_m is not None)
                            else float(np.sum(e_vc_i ** 2))
                        )
                    else:
                        Y_fit_i = Y_in_tr
                        Y_ev_i = Y_in_ev
                        vm_ev_i = vm_in_ev
                    W_in, b_in = _fit_bridge(X_in_tr, Y_fit_i, site_metric=s_metric)
                    err_in_c = Y_ev_i - (X_in_ev @ W_in.astype(np.float64) + b_in.astype(np.float64))
                    if use_m_rr:
                        assert lam_m is not None and Q_m is not None
                        em_in_c = float(np.sum(((err_in_c @ Q_m) ** 2) * lam_m[None, :]))
                    else:
                        em_in_c = float(np.sum(err_in_c ** 2))
                    r2_in_m = 1.0 - em_in_c / max(vm_ev_i, 1e-12) if vm_ev_i > 1e-12 else 0.0
                    if best_rr_sel is None or r2_in_m > best_rr_sel[0]:
                        best_rr_sel = (r2_in_m, R_f32_c, feats_c)

                if best_rr_sel is None:
                    return [], {}, 0.0, feats_rep, None, 1.0
                _, R_f32, feats_s = best_rr_sel
                # Refit ONLY the winning `R_site` on full `[:vs]` and evaluate `[vs:]` ONCE!
                f_s_w = feats_s[:, -1:] if (Tq_s == 1 and feats_s.shape[1] > 1) else feats_s
                X_tr_s = f_s_w[:vs].reshape(-1, 1)
                X_va_s = f_s_w[vs:].reshape(-1, 1)
                W_b, b_b = _fit_bridge(X_tr_s, Y_tr_s, site_metric=s_metric)
                err_va_cand = Y_va_s - (X_va_s @ W_b.astype(np.float64) + b_b.astype(np.float64))
                if use_m_rr:
                    assert lam_m is not None and Q_m is not None
                    em_va_s = float(np.sum(((err_va_cand @ Q_m) ** 2) * lam_m[None, :]))
                else:
                    em_va_s = float(np.sum(err_va_cand ** 2))

                if feats_rep is None:
                    feats_rep = feats_s
                em_cand_c += em_va_s
                em_mean_c += em_mean_s
                vm_va_c += vm_va_s
                brs.append(SiteBridge(
                    layer=sl, sublayer=ssub, feat_kind="scalar", domain=2,
                    W=W_b, b=b_b, proj=R_f32,
                ))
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

            # Metric-weighted `r2_v` matching `_fit_t1_tok_proj_bridges`!
            r2_v = 1.0 - em_cand_c / max(vm_va_c, 1e-12) if vm_va_c > 1e-12 else 0.0
            site_var_va = vm_va_c / max(1, n_va_tot)
            if (min_r2 is not None and r2_v < min_r2) or (em_mean_c > 1e-12 and em_cand_c > 0.99 * em_mean_c):
                return [], {}, r2_v, feats_rep, None, site_var_va
            unit_act_t: torch.Tensor | None = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, feats_rep, unit_act_t, site_var_va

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
            delta_hid, draft_top1, _, _, Tq_o = pd_pack
            d_m = ckpt.remainder.d
            dt_np = draft_top1.detach().cpu().numpy().astype(np.int64)  # [B, Tq_o]
            x_np_all = x_cpu_full.numpy().astype(np.int64)
            if Tq_o == 1 and T > 1:
                has_cs = (dt_np == x_np_all[:, :-1]).any(axis=-1, keepdims=True)
            elif Tq_o <= T:
                x_past = x_np_all if Tq_o == T else x_np_all[:, :Tq_o]
                has_cs, _ = _strict_past_kv_match(x_past, dt_np)
            else:
                tril_past = np.tril(np.ones((Tq_o, T), dtype=bool), k=-1)
                has_cs = ((dt_np[:, :, None] == x_np_all[:, None, :]) & tril_past[None, :, :]).any(axis=-1)
            is_n_cs = ~has_cs
            if int(has_cs[:vs].sum()) < 4:
                return [], [], 0.0, has_cs.astype(np.float64)[..., None], None, 1.0
            proj_s, wn_s, b_s, r2_v, emc_s, emm_s, vmv_s, _ = _fit_tok_scalar_on_arrays(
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
                if Tq_o == T or ckpt.orig.readout == "last":
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    um_np = _unit_active_mask_from_dev_norm_np(dev_n)
                    if ckpt.orig.readout == "last" and um_np.ndim == 2 and um_np.shape[1] > 1:
                        um_np = um_np[:, -1:]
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
                    if "top" not in rs and "draft" not in rs and "draft-margin" not in rs and "draft-entropy" not in rs:
                        others.append(copy.deepcopy(sub_e))
                if len(others) == 1:
                    return others[0]
                if len(others) > 1:
                    return ["and", *others]
            return None

        eff_t1_r2 = _effective_tier1_r2(pcfg)
        eff_sub_r2 = _effective_subspace_r2(pcfg)
        eff_rec_tr_r2, eff_rec_va_r2 = _effective_recruit_r2(pcfg)

        def _count_tr_active(feats_arr: np.ndarray) -> int:
            f_tr_0 = feats_arr[:vs]
            if f_tr_0.shape[-1] == 1:
                f0 = f_tr_0[..., 0]
                med0 = float(np.median(f0))
                return int((np.abs(f0 - med0) > 0.25 * max(float(np.std(f0)), 1e-3)).sum())
            mu_f = f_tr_0.mean(axis=(0, 1), keepdims=True)
            return int((np.linalg.norm(f_tr_0 - mu_f, axis=-1) > 0.25).sum())

        def _make_active_mask_va(feats_arr: np.ndarray) -> torch.Tensor | None:
            if not pcfg.tier1_beat_mean_ablate:
                return None
            f_va_0 = feats_arr[vs:]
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
            return torch.as_tensor(m_np, dtype=torch.bool) if bool(m_np.any()) else None

        raw_t1_cands: list[_Tier1Candidate] = []
        weak_poly_pool: list[_Tier1Candidate] = []
        rare_refit_queue: list[tuple[str, str, Any, str, list[str], set[str], dict[str, Any], bool, np.ndarray, int | None, int]] = []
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
                _, ex_rt_raw = def_expr_by_name[nm_orig]
                avail_rt = {c.name for c in ckpt.circuits if not _is_post_draft(c)}
                inl_rt = _inline_lazy_refs(ex_rt_raw, avail_rt, _builtins)
                if inl_rt is None:
                    continue
                ex_rt, _ = inl_rt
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
                assigned_to_expr[nm_rt] = ex_rt
                cand_rt = PeeledCircuit(
                    name=nm_rt, kind="router", expr=ex_rt, def_head="define",
                    units=rt_u, bridges=[],
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, rt_u))),
                    expr_dof=int(shrdlu.expr_dof(ex_rt)),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    subspace_r2=round(float(meta_pv.get("r2_va", 0.5)), 4),
                    gloss=str(pv.get("gloss") or pv.get("notes", "")),
                )
                target_rt, _ = ckpt.commit_circuit(cand_rt, encode_token=encode_token)
                cache.ev_val_env = None
                cache.ev_val_n_circuits = -1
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
                    seed_u, min_r2=eff_t1_r2,
                )
                if not br_cs or feats_cs is None or r2_cs < eff_t1_r2:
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

            # First-class `r-refine` & `r-confidence` peeling on ALL layers:
            # `output` bridge for `l == L - 1` (with fallback to direct `(L-1, ssub)` site bridge!),
            # direct `(sl, ssub)` site bridge for `l < L - 1`!
            if kind_pv in ("r-refine", "r-confidence"):
                is_conf_pv = kind_pv == "r-confidence"
                draft_trig = [int(t) for t in (meta_pv.get("draft_trig") or [])]
                pv_rule = pv.get("score_expr") or pv.get("combine_rule") or (pv.get("expr") if is_conf_pv else None)
                margin_pred: tuple[str, float] | None = None
                stat_kind_pv: str = "margin"
                if is_conf_pv:
                    stat_pred = _extract_draft_stat_pred(pv_rule, meta_pv)
                    if stat_pred is None or not _is_v4_score_expr(pv_rule):
                        continue
                    stat_kind_pv, margin_pred = stat_pred
                else:
                    if not draft_trig:
                        continue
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
                unit_layers_rr = {st[0] for u in seed_u if (st := _unit_site(u)) is not None}
                if not unit_layers_rr:
                    continue
                is_final_layer_rr = all(l_u == ckpt.orig.n_layers - 1 for l_u in unit_layers_rr)
                r_own_raw = copy.deepcopy(pv_rule)
                pred_in_raw = _extract_pred_in_conjunct(r_own_raw, meta_pv)
                avail_pd = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                pd_allowed_extra = _builtins | {"draft", "top", "draft-margin", "draft-entropy"}
                inl_r = _inline_lazy_refs(r_own_raw, avail_pd, pd_allowed_extra)
                if inl_r is None:
                    continue
                r_own, refs_pd = inl_r
                pred_in_inl: Any | None = None
                if pred_in_raw is not None:
                    inl_p = _inline_lazy_refs(pred_in_raw, avail_pd, pd_allowed_extra)
                    if inl_p is None:
                        continue
                    pred_in_inl, refs_pm = inl_p
                    refs_pd = refs_pd | refs_pm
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
                pred_in_ren = copy.deepcopy(pred_in_inl) if pred_in_inl is not None else None
                for r_ref_n in list(refs_pd):
                    if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                        r_own = _rename_ref(r_own, r_ref_n, orig_to_assigned[r_ref_n])
                        if pred_in_ren is not None:
                            pred_in_ren = _rename_ref(pred_in_ren, r_ref_n, orig_to_assigned[r_ref_n])
                deps_pd = {orig_to_assigned.get(r_n, r_n) for r_n in refs_pd} - pd_allowed_extra

                mean_inj_rr: dict[tuple[int, str], torch.Tensor] | None = None
                mean_pd_rr: list[Any] | None = None
                used_site_rr = not is_final_layer_rr
                if is_final_layer_rr:
                    br_pd, mean_pd_out, r2_pd, feats_pd, ua_pd, svar_pd = _fit_r_refine_bridge(
                        seed_u, draft_trig,
                        draft_margin_pred=margin_pred,
                        draft_stat_kind=stat_kind_pv,
                        pred_in_mask=pred_in_mask_all,
                        min_r2=eff_t1_r2,
                    )
                    mean_pd_rr = mean_pd_out if pcfg.tier1_beat_mean_ablate else None
                    # Fallback on final layer (`L - 1`) to direct `(L - 1, ssub)` site bridge when
                    # `r_out - delta_this` disagrees with pre-site `resid["L{L-1} ssub"]` draft top1/margin!
                    if not br_pd or feats_pd is None or r2_pd < eff_t1_r2:
                        br_s, mi_s, r2_s, feats_s, ua_s, svar_s = _fit_r_refine_site_bridges(
                            seed_u, draft_trig,
                            draft_margin_pred=margin_pred,
                            draft_stat_kind=stat_kind_pv,
                            pred_in_mask=pred_in_mask_all,
                            min_r2=eff_t1_r2,
                        )
                        if br_s and feats_s is not None and r2_s >= eff_t1_r2:
                            br_pd, r2_pd, feats_pd, ua_pd, svar_pd = br_s, r2_s, feats_s, ua_s, svar_s
                            mean_pd_rr = None
                            mean_inj_rr = mi_s if pcfg.tier1_beat_mean_ablate else None
                            used_site_rr = True
                else:
                    br_pd, mean_mi_out, r2_pd, feats_pd, ua_pd, svar_pd = _fit_r_refine_site_bridges(
                        seed_u, draft_trig,
                        draft_margin_pred=margin_pred,
                        draft_stat_kind=stat_kind_pv,
                        pred_in_mask=pred_in_mask_all,
                        min_r2=eff_t1_r2,
                    )
                    mean_inj_rr = mean_mi_out if pcfg.tier1_beat_mean_ablate else None
                if not br_pd or feats_pd is None or r2_pd < eff_t1_r2:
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
                    name=nm, kind=kind_pv, expr=r_own, def_head="define",
                    units=list(seed_u), bridges=br_pd,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(shrdlu.expr_dof(r_own)),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_pd), 4),
                    gloss=base_gloss,
                    score_exprs=[r_own],
                    draft_trig=draft_trig,
                    pred_in_expr=pred_in_ren,
                    draft_margin_pred=margin_pred,
                    draft_stat_kind=stat_kind_pv,
                )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_pd, nm_orig=nm_orig, feats_all=feats_pd,
                        feats_val=(
                            feats_pd[vs:]
                            if (used_site_rr and (not use_guard) and len(br_pd) == 1)
                            else None
                        ),
                        mean_inj=mean_inj_rr,
                        mean_post_draft=mean_pd_rr,
                        active_mask_val=act_mask_pd, r2_va=float(r2_pd), deps=set(deps_pd),
                        unit_active_mask_val=ua_pd, pred_mask_val=pred_mask_val_t,
                        site_weighted_var_va=float(svar_pd),
                        is_site_r_refine=used_site_rr,
                    )
                )
                continue

            ex_c: Any = None
            sv: shrdlu.StreamVal | None = None
            deps_c: set[str] = set()
            is_vec_ema = kind_pv == "vec-ema"

            if nm_orig in def_expr_by_name and (nm_orig in eval_env_t1 or _is_large_vec_ema_expr(def_expr_by_name[nm_orig][1], ckpt.orig.out)):
                _, ex_raw = def_expr_by_name[nm_orig]
                avail_nms = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                inl_ex = _inline_lazy_refs(ex_raw, avail_nms, _builtins)
                if inl_ex is None:
                    continue
                ex_c, refs_ex = inl_ex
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
                    avail_nms = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                    inl_c = _inline_lazy_refs(cond_raw, avail_nms, _builtins)
                    if inl_c is None:
                        continue
                    ex_inl, refs_c = inl_c
                    if "draft" in refs_c or "top" in refs_c or "draft-margin" in refs_c or "draft-entropy" in refs_c:
                        continue
                    sv = ledger_mod._eval_expr_on_env(
                        ckpt.orig, cond_raw, x_cpu_full, [],
                        tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=eval_env_t1,
                    )
                    ex_c = ex_inl
                    for r_ref_n in list(refs_c):
                        if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                            ex_c = _rename_ref(ex_c, r_ref_n, orig_to_assigned[r_ref_n])
                    deps_c = {orig_to_assigned.get(r_n, r_n) for r_n in refs_c} - _builtins

            if ex_c is None or (sv is None and not is_vec_ema):
                continue

            # Raise pure-token-feature R^2 floor on synthetic probe domains to prevent probe-token overfitting,
            # and in Pass-1 two-tier backbone mode tighten plain lexical features while exempting structural/EMA/BOS!
            min_r2_cand = eff_t1_r2
            if (
                probe_base_kl is not None
                and not deps_c
                and kind_pv in ("mlp-feature", "ov-feature", "bgdn-feature", "bgdn-conv")
            ):
                min_r2_cand = max(min_r2_cand, min(0.85, eff_t1_r2 + 0.10))
            if pcfg.backbone_lexical_r2 is not None and _is_plain_lexical_kind(kind_pv, ex_c, deps_c):
                min_r2_cand = max(min_r2_cand, float(pcfg.backbone_lexical_r2))

            is_partial_poly = (
                kind_pv in ("poly-branch", "polysemantic", "poly-split")
                or bool(meta_pv.get("partial_branch") or meta_pv.get("polysemantic"))
            )

            # Check if this is a Tier-1 token-valued or `vec-ema` circuit needing low-DOF `tok_scalar` / `tok_proj`!
            need_tok_lowdof = is_vec_ema or (
                sv is not None
                and sv.kind == "int"
                and (
                    (sv.domain is not None and sv.domain > pcfg.max_discrete_table)
                    or (kind_pv in ("induction", "dup-copy") and sv.is_none is not None)
                )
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
                r2_sel_t1 = -1e9
                unit_act_va: torch.Tensor | None = None
                svar_t1 = 1.0
                feats_for_cand: np.ndarray | None = None
                peel_mode_tok = "unit"
                peeled_efrac_tok = 0.0
                wd_tok: list[tuple[str, np.ndarray]] | None = None
                op_fb_pack: tuple[SiteBridge, list[tuple[str, np.ndarray]], float, float, float, float] | None = None

                if is_vec_ema:
                    p_br, p_mi, p_r2, p_ua, p_svar, p_feats, p_sel = _fit_t1_tok_proj_bridges(
                        seed_u, sv, ex_c, min_r2=min_r2_cand,
                    )
                    if p_br and p_r2 >= min_r2_cand:
                        best_mode = "tok_proj"
                        bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1, feats_for_cand, r2_sel_t1 = (
                            p_br, p_mi, p_r2, p_ua, p_svar, p_feats, p_sel
                        )
                else:
                    assert sv is not None
                    s_br, s_mi, s_r2, s_ua, s_svar, s_sel = _fit_t1_tok_scalar_bridges(
                        seed_u, sv, min_r2=min_r2_cand,
                    )
                    if s_br and s_r2 >= min_r2_cand:
                        best_mode = "tok_scalar"
                        bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1, r2_sel_t1 = (
                            s_br, s_mi, s_r2, s_ua, s_svar, s_sel
                        )
                    # Final-layer (`l == L - 1`) `induction` / `dup-copy`: also try output-space `tok_scalar`
                    # (`sublayer='output'`, DOF=2, active-only R^2 check + full global+active KL gate)!
                    seed_layers_tok = {st[0] for u in seed_u if (st := _unit_site(u)) is not None}
                    if (
                        kind_pv in ("induction", "dup-copy")
                        and seed_layers_tok
                        and all(l_u == ckpt.orig.n_layers - 1 for l_u in seed_layers_tok)
                    ):
                        o_br, o_mi, o_r2, o_ua, o_svar, o_sel = _fit_t1_output_tok_scalar_bridge(
                            seed_u, sv, min_r2=min_r2_cand,
                        )
                        if o_br and o_r2 >= min_r2_cand and (best_mode is None or o_sel > r2_sel_t1 + 0.02):
                            best_mode = "tok_scalar"
                            bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1, r2_sel_t1 = (
                                o_br, o_mi, o_r2, o_ua, o_svar, o_sel
                            )
                    try_proj = (
                        kind_pv not in ("induction", "dup-copy")
                        or best_mode is None
                        or r2_sel_t1 < max(min_r2_cand, 0.35)
                    )
                    if try_proj:
                        p_br, p_mi, p_r2, p_ua, p_svar, p_feats, p_sel = _fit_t1_tok_proj_bridges(
                            seed_u, sv, ex_c, min_r2=min_r2_cand,
                        )
                        if p_br and p_r2 >= min_r2_cand:
                            # Compare strictly via internal `r2_sel` (zero val-split selection leakage!)
                            if best_mode is None or r2_sel_t1 < 0.90 * p_sel:
                                best_mode = "tok_proj"
                                bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1, feats_for_cand, r2_sel_t1 = (
                                    p_br, p_mi, p_r2, p_ua, p_svar, p_feats, p_sel
                                )

                # [A1] Additive weight-space operator ΔW_O subtraction for multiplexed `induction`/`dup-copy`
                # (built unconditionally as `seed_fallback` even when active-only `output` `tok_scalar` passes R²!)
                # AND for 2-DOF `vec-ema` unigram-cache `(ema rho (one-hot in))` on slow `bGDN`/`bTGA` heads!
                op_fb_feats: np.ndarray | None = None
                if (
                    pcfg.allow_operator_peel
                    and not is_vec_ema
                    and sv is not None
                    and sv.is_none is not None
                    and kind_pv in ("induction", "dup-copy")
                ):
                    op_res = _fit_operator_wo_peel(
                        ckpt.remainder, ckpt.orig, hyb_t1, seed_u, sv, vs,
                        rs_lenses=cache.cached_rs_lenses,
                    )
                    if op_res is not None:
                        if best_mode is None or not bridges:
                            op_br, wd_tok, peeled_efrac_tok, op_r2_all, _op_r2_act, svar_t1 = op_res
                            best_mode = "tok_scalar"
                            bridges = [op_br]
                            r2_va_t1 = op_r2_all
                            peel_mode_tok = "operator"
                            mean_inj_t1 = {}
                            unit_act_va = None
                        else:
                            op_fb_pack = op_res
                elif pcfg.allow_operator_peel and is_vec_ema:
                    vop_res = _fit_vec_ema_operator_wo_peel(
                        ckpt.remainder, ckpt.orig, hyb_t1, seed_u, ex_c,
                        x_cpu_full, eval_env_t1, vs,
                        rs_lenses=cache.cached_rs_lenses,
                        encode_token=encode_token, tokenizer=ckpt.tokenizer,
                    )
                    if vop_res is not None:
                        vop_br, vop_wd, vop_efrac, vop_r2_all, vop_svar, vop_feats = vop_res
                        if best_mode is None or not bridges:
                            best_mode = "tok_proj"
                            bridges = [vop_br]
                            wd_tok = vop_wd
                            peeled_efrac_tok = vop_efrac
                            r2_va_t1 = vop_r2_all
                            svar_t1 = vop_svar
                            feats_for_cand = vop_feats
                            peel_mode_tok = "operator"
                            mean_inj_t1 = {}
                            unit_act_va = None
                        else:
                            op_fb_pack = (vop_br, vop_wd, vop_efrac, vop_r2_all, vop_r2_all, vop_svar)
                            op_fb_feats = vop_feats

                # [A1] Static low-rank orthogonal subspace peel for multiplexed `vec-ema` / `tok_proj` banks (`len >= 4`)
                if (
                    (best_mode is None or not bridges)
                    and pcfg.allow_subspace_peel
                    and len(seed_u) >= 4
                ):
                    parsed_tp = _valid_site_units(ckpt.remainder, seed_u)
                    if parsed_tp is not None:
                        (sl_tp, ssub_tp), valid_tp = parsed_tp
                        r_max_tp = min(8, len(valid_tp), max(1, f_cap_t1 - 1), ckpt.remainder.d)
                        U_tp_cands: list[tuple[str, np.ndarray]] = []
                        U_v_tp = _extract_bank_Wv_basis(ckpt.remainder, valid_tp, r_max_tp)
                        if U_v_tp is not None:
                            U_tp_cands.append(("W_E", U_v_tp))
                        rs_l_tp = cache.cached_rs_lenses
                        R_tp = (
                            (rs_l_tp.R_attn[sl_tp] if ssub_tp == "attn" else rs_l_tp.R_mlp[sl_tp])
                            if (rs_l_tp is not None and 0 <= sl_tp < rs_l_tp.n_layers and ssub_tp in ("attn", "mlp"))
                            else None
                        )
                        U_o_tp = _extract_bank_Wo_basis(ckpt.remainder, valid_tp, r_max_tp, transport=R_tp)
                        if U_o_tp is not None:
                            U_tp_cands.append(("W_U", U_o_tp))
                        for basis_tp, U_tp in U_tp_cands:
                            feats_tp = _eval_tok_proj_features(
                                sv, ex_c, U_tp, ckpt.orig, x_cpu_full, eval_env_t1,
                                include_none_col=True, encode_token=encode_token, tokenizer=ckpt.tokenizer,
                                basis=basis_tp,
                            )
                            if feats_tp is None:
                                continue
                            sub_tp = _fit_subspace_wo_peel(
                                ckpt.remainder, hyb_t1, valid_tp, feats_tp, "tok_proj",
                                (sv.domain if sv is not None else ckpt.orig.vocab), vs,
                                min_r2_sub=eff_sub_r2, proj=U_tp, basis=basis_tp,
                            )
                            if sub_tp is not None:
                                sub_br, wd_tok, peeled_efrac_tok, _r2_str, r2_sva, _U_sub, svar_t1 = sub_tp
                                best_mode = "tok_proj"
                                bridges = [sub_br]
                                r2_va_t1 = r2_sva
                                feats_for_cand = feats_tp
                                peel_mode_tok = "subspace"
                                mean_inj_t1 = {}
                                unit_act_va = None
                                break

                if best_mode is None or not bridges:
                    tier1_rejected_r2 += 1
                    continue

                act_mask_va: torch.Tensor | None = None
                if sv is not None and sv.is_none is not None:
                    m_np = ~sv.is_none[vs:].detach().cpu().numpy()
                    if ckpt.orig.readout == "last" and m_np.ndim == 2 and m_np.shape[1] > 1:
                        m_np = m_np[:, -1:]
                    if use_guard and int(x_val.shape[0]) > m_np.shape[0]:
                        pad_m = np.zeros((int(x_val.shape[0]) - m_np.shape[0], m_np.shape[1]), dtype=bool)
                        m_np = np.concatenate([m_np, pad_m], axis=0)
                    if bool(m_np.any()):
                        act_mask_va = torch.as_tensor(m_np, dtype=torch.bool)
                elif feats_for_cand is not None and peel_mode_tok == "subspace":
                    act_mask_va = _make_active_mask_va(feats_for_cand)

                nm = nm_orig
                if nm in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm)
                orig_to_assigned[nm_orig] = nm
                assigned_to_expr[nm] = ex_c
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
                    expr_dof=int(shrdlu.expr_dof(ex_c)),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_va_t1), 4),
                    gloss=base_gloss,
                    score_exprs=cand_scores,
                    peel_mode=peel_mode_tok,
                    peeled_energy_frac=round(float(peeled_efrac_tok), 4),
                )
                sv_val_tok: shrdlu.StreamVal | None = None
                if sv is not None and not use_guard:
                    sv_val_tok = shrdlu.StreamVal(
                        data=sv.data[vs:],
                        kind=sv.kind,
                        domain=sv.domain,
                        is_none=(sv.is_none[vs:] if sv.is_none is not None else None),
                    )
                op_fb_item: _Tier1Candidate | None = None
                if op_fb_pack is not None:
                    fb_br_op, fb_wd_op, fb_efrac_op, fb_r2_op, _fb_r2_act, fb_svar_op = op_fb_pack
                    fb_cand_op = PeeledCircuit(
                        name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                        units=list(seed_u), bridges=[fb_br_op],
                        bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                        expr_dof=int(shrdlu.expr_dof(ex_c)),
                        round_added=ckpt.round_idx + 1, source="mechanistic",
                        local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                        ctrl_kl=float(pv.get("control_kl") or 0.0),
                        subspace_r2=round(float(fb_r2_op), 4),
                        gloss=base_gloss,
                        score_exprs=cand_scores,
                        peel_mode="operator",
                        peeled_energy_frac=round(float(fb_efrac_op), 4),
                    )
                    op_fb_item = _Tier1Candidate(
                        cand=fb_cand_op, nm_orig=nm_orig,
                        feats_all=op_fb_feats,
                        feats_val=(op_fb_feats[vs:] if (op_fb_feats is not None and not use_guard) else None),
                        mean_inj=None, active_mask_val=act_mask_va,
                        r2_va=float(fb_r2_op), deps=set(deps_c),
                        sv_val=sv_val_tok, sv_all=sv,
                        site_weighted_var_va=float(fb_svar_op),
                        allow_recalibrate=False,
                        weight_deltas=fb_wd_op,
                    )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_tok, nm_orig=nm_orig,
                        feats_all=feats_for_cand,
                        feats_val=(feats_for_cand[vs:] if (feats_for_cand is not None and not use_guard) else None),
                        mean_inj=(mean_inj_t1 if (pcfg.tier1_beat_mean_ablate and wd_tok is None) else None),
                        active_mask_val=act_mask_va, r2_va=float(r2_va_t1), deps=set(deps_c),
                        unit_active_mask_val=unit_act_va, is_partial_branch=is_partial_poly,
                        sv_val=sv_val_tok, sv_all=sv,
                        site_weighted_var_va=float(svar_t1),
                        seed_fallback=op_fb_item,
                        allow_recalibrate=(wd_tok is None),
                        weight_deltas=wd_tok,
                    )
                )
                continue

            # Fit seed bridge first; skip redundant recruitment when `decompile.py` already recruited
            # or when seed units fail `min_r2_cand`!
            already_recruited = bool(pv.get("recruited") or meta_pv.get("recruited"))
            ov_mlp_u = list(seed_u)
            n_tr_act_c = _count_tr_active(feats)
            is_rare_on_tr = (
                x_stream is not None
                and stream_stats is not None
                and pcfg.rare_bridge_min_tr_active > 0
                and n_tr_act_c < int(pcfg.rare_bridge_min_tr_active)
            )
            seed_br, seed_mi, seed_r2, seed_ua, seed_svar = _fit_t1_bridges(
                seed_u, feats, f_kind, f_dom, min_r2=min_r2_cand,
            )
            if not seed_br or seed_r2 < min_r2_cand:
                # [A1] Static low-rank orthogonal subspace peel (`W_O (I - U U^T)`) for multiplexed multi-unit banks!
                if pcfg.allow_subspace_peel and len(seed_u) >= 4:
                    sub_res = _fit_subspace_wo_peel(
                        ckpt.remainder, hyb_t1, seed_u, feats, f_kind, f_dom, vs,
                        min_r2_sub=eff_sub_r2,
                    )
                    if sub_res is not None:
                        sub_br, wd_sub, efrac_sub, _r2_str, r2_sva, _U_sub, svar_sub = sub_res
                        act_mask_sub = _make_active_mask_va(feats)
                        nm_sub = nm_orig
                        if nm_sub in assigned_nms:
                            idx_ns = 2
                            while f"{nm_orig}-r{idx_ns}" in assigned_nms:
                                idx_ns += 1
                            nm_sub = f"{nm_orig}-r{idx_ns}"
                        assigned_nms.add(nm_sub)
                        orig_to_assigned[nm_orig] = nm_sub
                        assigned_to_expr[nm_sub] = ex_c
                        if sv is not None:
                            eval_env_t1[nm_sub] = sv
                        cand_scores_sub: list[Any] = []
                        pv_sc_sub = pv.get("score_expr") or pv.get("combine_rule")
                        if _is_v4_score_expr(pv_sc_sub):
                            cand_scores_sub.append(_rename_ref(pv_sc_sub, nm_orig, nm_sub))
                        else:
                            for r_ref in rules_by_ref.get(nm_orig, ()):
                                cand_scores_sub.append(_rename_ref(r_ref, nm_orig, nm_sub))
                        cand_sub = PeeledCircuit(
                            name=nm_sub, kind=kind_pv, expr=ex_c, def_head="define",
                            units=list(seed_u), bridges=[sub_br],
                            bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                            expr_dof=int(shrdlu.expr_dof(ex_c)),
                            round_added=ckpt.round_idx + 1, source="mechanistic",
                            local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                            ctrl_kl=float(pv.get("control_kl") or 0.0),
                            subspace_r2=round(float(r2_sva), 4),
                            gloss=str(pv.get("gloss") or pv.get("notes", "")),
                            score_exprs=cand_scores_sub,
                            peel_mode="subspace",
                            peeled_energy_frac=round(float(efrac_sub), 4),
                        )
                        raw_t1_cands.append(
                            _Tier1Candidate(
                                cand=cand_sub, nm_orig=nm_orig,
                                feats_all=feats,
                                feats_val=(feats[vs:] if not use_guard else None),
                                mean_inj=None,
                                active_mask_val=act_mask_sub,
                                r2_va=float(r2_sva), deps=set(deps_c),
                                is_partial_branch=is_partial_poly,
                                sv_all=sv, site_weighted_var_va=float(svar_sub),
                                allow_recalibrate=False,
                                weight_deltas=wd_sub,
                            )
                        )
                        continue
                # Retain weak boolean branches (including smaller-amplitude secondary branches of a
                # polysemantic unit!) for Stage 1C multi-branch union aggregation before rejecting!
                if (
                    sv is not None
                    and sv.kind == "bool"
                    and feats.shape[-1] == 1
                    and (seed_r2 >= 0.05 or is_partial_poly or kind_pv in (
                        "poly-branch", "polysemantic", "poly-split",
                        "mlp-feature", "mlp-rule", "bgdn-conv", "bgdn-feature", "ov-feature",
                    ))
                ):
                    weak_c = PeeledCircuit(
                        name=nm_orig, kind=kind_pv, expr=ex_c, def_head="define",
                        units=list(seed_u), bridges=[],
                        bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                        expr_dof=int(shrdlu.expr_dof(ex_c)),
                        round_added=ckpt.round_idx + 1, source="mechanistic",
                        subspace_r2=round(float(seed_r2), 4),
                        gloss=str(pv.get("gloss") or pv.get("notes", "")),
                    )
                    weak_poly_pool.append(
                        _Tier1Candidate(
                            cand=weak_c, nm_orig=nm_orig, feats_all=feats,
                            feats_val=(feats[vs:] if not use_guard else None),
                            mean_inj=None, active_mask_val=_make_active_mask_va(feats),
                            r2_va=float(seed_r2), deps=set(deps_c),
                            is_partial_branch=True, sv_all=sv,
                            site_weighted_var_va=float(seed_svar),
                        )
                    )
                if is_rare_on_tr:
                    nm_q = nm_orig
                    if nm_q in assigned_nms:
                        idx_q = 2
                        while f"{nm_orig}-r{idx_q}" in assigned_nms:
                            idx_q += 1
                        nm_q = f"{nm_orig}-r{idx_q}"
                    assigned_nms.add(nm_q)
                    orig_to_assigned[nm_orig] = nm_q
                    assigned_to_expr[nm_q] = ex_c
                    rare_refit_queue.append(
                        (nm_q, nm_orig, ex_c, kind_pv, list(seed_u), set(deps_c), pv, is_partial_poly, feats, None, n_tr_act_c)
                    )
                tier1_rejected_r2 += 1
                continue

            bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1 = (
                seed_br, seed_mi, seed_r2, seed_ua, seed_svar
            )
            recruited_extra = False
            seed_fb_tuple: tuple[
                list[SiteBridge],
                dict[tuple[int, str], torch.Tensor],
                float,
                torch.Tensor | None,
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
                        min_r2_tr=eff_rec_tr_r2,
                        min_r2_va=eff_rec_va_r2,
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
                        rec_br, rec_mi, rec_r2, rec_ua, rec_svar = _fit_t1_bridges(
                            ov_mlp_u, feats, f_kind, f_dom, min_r2=min_r2_cand,
                        )
                        if rec_br and rec_r2 >= min_r2_cand:
                            recruited_extra = True
                            bridges, mean_inj_t1, r2_va_t1, unit_act_va, svar_t1 = (
                                rec_br, rec_mi, rec_r2, rec_ua, rec_svar
                            )
                            seed_fb_tuple = (seed_br, seed_mi, seed_r2, seed_ua, seed_svar)
                        else:
                            ov_mlp_u = list(seed_u)

            # Active positions on held-out split (where this symbolic predicate/feature actually fires)
            act_mask_va = _make_active_mask_va(feats)

            nm = nm_orig
            if nm in assigned_nms:
                idx_n = 2
                while f"{nm_orig}-r{idx_n}" in assigned_nms:
                    idx_n += 1
                nm = f"{nm_orig}-r{idx_n}"
            assigned_nms.add(nm)
            orig_to_assigned[nm_orig] = nm
            assigned_to_expr[nm] = ex_c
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
                expr_dof=int(shrdlu.expr_dof(ex_c)),
                round_added=ckpt.round_idx + 1, source="mechanistic",
                local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                ctrl_kl=float(pv.get("control_kl") or 0.0),
                subspace_r2=round(float(r2_va_t1), 4),
                gloss=base_gloss,
                score_exprs=cand_scores,
            )
            fb_item: _Tier1Candidate | None = None
            if seed_fb_tuple is not None:
                fb_br, fb_mi, fb_r2, fb_ua, fb_svar = seed_fb_tuple
                fb_cand = PeeledCircuit(
                    name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                    units=list(seed_u), bridges=fb_br,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(shrdlu.expr_dof(ex_c)),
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
                    sv_all=sv, site_weighted_var_va=float(fb_svar),
                )
            elif pcfg.allow_subspace_peel and len(seed_u) >= 4 and r2_va_t1 < 0.50:
                sub_fb = _fit_subspace_wo_peel(
                    ckpt.remainder, hyb_t1, seed_u, feats, f_kind, f_dom, vs,
                    min_r2_sub=eff_sub_r2,
                )
                if sub_fb is not None:
                    fb_s_br, fb_s_wd, fb_s_efrac, _fb_s_tr, fb_s_va, _fb_s_U, fb_s_var = sub_fb
                    fb_s_cand = PeeledCircuit(
                        name=nm, kind=kind_pv, expr=ex_c, def_head="define",
                        units=list(seed_u), bridges=[fb_s_br],
                        bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                        expr_dof=int(shrdlu.expr_dof(ex_c)),
                        round_added=ckpt.round_idx + 1, source="mechanistic",
                        local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                        ctrl_kl=float(pv.get("control_kl") or 0.0),
                        subspace_r2=round(float(fb_s_va), 4),
                        gloss=base_gloss,
                        score_exprs=cand_scores,
                        peel_mode="subspace",
                        peeled_energy_frac=round(float(fb_s_efrac), 4),
                    )
                    fb_item = _Tier1Candidate(
                        cand=fb_s_cand, nm_orig=nm_orig, feats_all=feats,
                        feats_val=(feats[vs:] if not use_guard else None),
                        mean_inj=None, active_mask_val=act_mask_va,
                        r2_va=float(fb_s_va), deps=set(deps_c),
                        is_partial_branch=is_partial_poly, sv_all=sv,
                        site_weighted_var_va=float(fb_s_var),
                        allow_recalibrate=False,
                        weight_deltas=fb_s_wd,
                    )
            cand_idx_app = len(raw_t1_cands)
            raw_t1_cands.append(
                _Tier1Candidate(
                    cand=cand, nm_orig=nm_orig, feats_all=feats,
                    feats_val=(feats[vs:] if not use_guard else None),
                    mean_inj=(mean_inj_t1 if pcfg.tier1_beat_mean_ablate else None),
                    active_mask_val=act_mask_va, r2_va=float(r2_va_t1), deps=set(deps_c),
                    unit_active_mask_val=unit_act_va, is_partial_branch=is_partial_poly,
                    sv_all=sv, site_weighted_var_va=float(svar_t1),
                    seed_fallback=fb_item,
                )
            )
            if is_rare_on_tr and not recruited_extra:
                rare_refit_queue.append(
                    (nm, nm_orig, ex_c, kind_pv, list(seed_u), set(deps_c), pv, is_partial_poly, feats, cand_idx_app, n_tr_act_c)
                )

        # --- Stage 1B: Stream-fitted bridges for candidates firing rarely on `x_tr` (1 batched forward pass!) ---
        if rare_refit_queue and x_stream is not None and stream_stats is not None and int(x_stream.shape[0]) >= 4:
            u_active_docs = getattr(stream_stats, "unit_active_docs", None)
            ov_hdim_map = getattr(stream_stats, "ov_head_dim", None) or {}
            n_st_docs = int(x_stream.shape[0])
            if isinstance(u_active_docs, dict) and u_active_docs:
                batch_cap_st = min(64, n_st_docs)
                vs_st = batch_cap_st // 2
                n_va_st = batch_cap_st - vs_st
                bg_tr_st = min(vs_st - 1, max(1, vs_st // 4)) if vs_st >= 2 else 0
                bg_va_st = min(n_va_st - 1, max(1, n_va_st // 4)) if n_va_st >= 2 else 0
                rare_tr_cap_st = max(1, vs_st - bg_tr_st)
                rare_va_cap_st = max(1, n_va_st - bg_va_st)
                tr_docs_st: list[int] = []
                va_docs_st: list[int] = []
                used_docs_st: set[int] = set()

                def _stream_unit_key(u_str: str) -> tuple[int, str, int] | None:
                    pts = str(u_str).rstrip("+-").split()
                    if len(pts) != 3 or not pts[0].startswith("L"):
                        return None
                    l_u = int(pts[0][1:])
                    if pts[1] == "MLP":
                        return (l_u, "mlp", int(pts[2]))
                    if pts[1] == "OV" and "." in pts[2]:
                        h_u, c_u = (int(z) for z in pts[2].split(".", 1))
                        hd_u = int(ov_hdim_map.get(l_u, ckpt.remainder.layers[l_u].head_dim if 0 <= l_u < ckpt.remainder.n_layers else 1))
                        return (l_u, "ov", h_u * hd_u + c_u)
                    return None

                packed_q_indices: list[int] = []
                for q_idx, q_ent in enumerate(rare_refit_queue):
                    if len(tr_docs_st) >= rare_tr_cap_st and len(va_docs_st) >= rare_va_cap_st:
                        break
                    q_units = q_ent[4]
                    cand_docs: list[int] = []
                    for u_q in q_units:
                        sk_q = _stream_unit_key(u_q)
                        if sk_q is None:
                            continue
                        d_arr = u_active_docs.get(sk_q)
                        if d_arr is not None:
                            for d_i in d_arr.tolist():
                                di = int(d_i)
                                if 0 <= di < n_st_docs and di not in used_docs_st and di not in cand_docs:
                                    cand_docs.append(di)
                    if len(cand_docs) < 2:
                        continue
                    n_pairs_q = min(2, len(cand_docs) // 2, rare_tr_cap_st - len(tr_docs_st), rare_va_cap_st - len(va_docs_st))
                    if n_pairs_q >= 1:
                        for p_i in range(n_pairs_q):
                            d_tr_i = cand_docs[2 * p_i]
                            d_va_i = cand_docs[2 * p_i + 1]
                            tr_docs_st.append(d_tr_i)
                            va_docs_st.append(d_va_i)
                            used_docs_st.add(d_tr_i)
                            used_docs_st.add(d_va_i)
                        packed_q_indices.append(q_idx)

                if packed_q_indices and len(tr_docs_st) >= 1 and len(va_docs_st) >= 1:
                    packed_queue = [rare_refit_queue[qi] for qi in packed_q_indices]
                    rng_st = np.random.default_rng(int(pcfg.seed) + 7919)
                    need_tr_st = vs_st - len(tr_docs_st)
                    need_va_st = n_va_st - len(va_docs_st)
                    need_tot_st = need_tr_st + need_va_st
                    if need_tot_st > 0:
                        avail_st = np.array([di for di in range(n_st_docs) if di not in used_docs_st], dtype=np.int64)
                        pick_st = rng_st.choice(avail_st, size=min(need_tot_st, avail_st.size), replace=False).tolist()
                        tr_docs_st.extend(pick_st[:need_tr_st])
                        va_docs_st.extend(pick_st[need_tr_st : need_tr_st + need_va_st])
                    idx_st = torch.as_tensor(tr_docs_st + va_docs_st, dtype=torch.long, device=x_stream.device)
                    x_strat = x_stream.index_select(0, idx_st)
                    B_st, T_st = int(x_strat.shape[0]), int(x_strat.shape[1])
                    vs_s = len(tr_docs_st)
                    if vs_s >= 1 and B_st - vs_s >= 1:
                        strat_cl_set = {
                            st_q[0]
                            for q_ent in packed_queue
                            for u_s in q_ent[4]
                            if (st_q := _unit_site(u_s)) is not None
                        }
                        strat_cache_layers: set[int] | None = (
                            strat_cl_set if len(strat_cl_set) < ckpt.remainder.n_layers else None
                        )
                        hyb_strat = ckpt.run_hybrid(
                            x_strat, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
                            prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                            cache_layers=strat_cache_layers,
                        )
                        # Compose cached env/inject for `x_strat[vs_s:]` ONCE before per-item causal checks!
                        B_sv = B_st - vs_s
                        keep_st_dev = (dev.type in ("cuda", "mps")) and (B_sv * T_st <= 8192)
                        inj_dev_sv = dev if keep_st_dev else torch.device("cpu")
                        inj_dt_sv = dt
                        ckpt.compose_cached_env_and_inject(
                            x_strat[vs_s:], [(x_strat, vs_s, B_st)],
                            max_one_hot=pcfg.max_discrete_table, inj_dev=inj_dev_sv, inj_dt=inj_dt_sv,
                        )
                        x_strat_cpu = x_strat.detach().cpu()
                        base_env_st = ckpt._get_cached_env(x_strat, encode_token=encode_token)
                        q_binds: list[Any] = []
                        q_seen_nms: set[str] = set(base_env_st.keys())

                        def _emit_q_dep(dep_nm: str, stack: frozenset[str]) -> bool:
                            if dep_nm in q_seen_nms or dep_nm in _builtins:
                                return True
                            if dep_nm in stack:
                                return False
                            dep_ex = assigned_to_expr.get(dep_nm)
                            if dep_ex is None and dep_nm in def_expr_by_name:
                                dep_ex = def_expr_by_name[dep_nm][1]
                            if dep_ex is None:
                                return False
                            d_refs: set[str] = set()
                            shrdlu_opt._collect_free_refs(dep_ex, d_refs)
                            for sr in sorted(d_refs - _builtins):
                                if not _emit_q_dep(sr, stack | {dep_nm}):
                                    return False
                            if dep_nm not in q_seen_nms:
                                q_binds.append(["define", dep_nm, dep_ex])
                                q_seen_nms.add(dep_nm)
                            return True

                        resolvable_packed: list[Any] = []
                        for q_ent in packed_queue:
                            nm_q, _nm_o, ex_q = q_ent[0], q_ent[1], q_ent[2]
                            q_refs: set[str] = set()
                            shrdlu_opt._collect_free_refs(ex_q, q_refs)
                            if not all(_emit_q_dep(sr, frozenset({nm_q})) for sr in sorted(q_refs - _builtins)):
                                continue
                            if nm_q not in q_seen_nms:
                                q_binds.append(["define", nm_q, ex_q])
                                q_seen_nms.add(nm_q)
                            resolvable_packed.append(q_ent)

                        if resolvable_packed:
                            q_binds.append(0)
                            p_strat = ledger_mod._make_program(
                                ckpt.orig, T_st, q_binds, tokenizer=ckpt.tokenizer,
                            )
                            ev_strat = _call_eval_bindings_env(
                                p_strat, x_strat_cpu, encode_token=encode_token,
                                vocab_size=(ckpt.orig.vocab if ckpt.orig.vocab is not None else ckpt.orig.out),
                                initial_env=(base_env_st if base_env_st else None), skip_check=True,
                            )
                        else:
                            ev_strat = None
                        # Precompute `hyb_strat` val reference ONCE for causal verification on `x_strat_val`!
                        hyb_st_val = hyb_strat.logits[vs_s:]
                        hyb_st_lse: torch.Tensor | None = None
                        hyb_st_ent: torch.Tensor | None = None
                        hyb_st_expw: torch.Tensor | None = None
                        if ev_strat is not None:
                            if use_hidden_kl:
                                if int(hyb_st_val.shape[-1]) == ckpt.remainder.d:
                                    hyb_st_ent, hyb_st_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(hyb_st_val, prep_rem.reads)
                                else:
                                    hyb_st_ent, hyb_st_expw = rslens_kl.precompute_hidden_kl_ref(hyb_st_val, prep_rem.reads)
                            elif ckpt.orig.out > 1:
                                hyb_st_lse = _precompute_lse(hyb_st_val)
                        strat_val_segs = [(0, B_st - vs_s, hyb_strat, vs_s, B_st)]

                        for (
                            nm_q, nm_orig_q, ex_q, kind_q, u_q, deps_q, pv_q,
                            is_partial_q, feats_gen_q, existing_idx, n_act_tr_gen,
                        ) in (resolvable_packed if ev_strat is not None else ()):
                            sv_st = ev_strat.env.get(nm_q)
                            if not isinstance(sv_st, shrdlu.StreamVal):
                                continue
                            feats_st, fk_st, fd_st = _stream_to_features(
                                sv_st, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex_q,
                            )
                            if feats_st.shape[-1] != feats_gen_q.shape[-1]:
                                continue
                            if feats_st.shape[-1] == 1:
                                f_st_tr = feats_st[:vs_s, :, 0]
                                f_st_va = feats_st[vs_s:, :, 0]
                                med_st = float(np.median(f_st_tr))
                                thr_st = 0.25 * max(float(np.std(f_st_tr)), 1e-3)
                                n_act_st_tr = int((np.abs(f_st_tr - med_st) > thr_st).sum())
                                act_st_va_np = np.abs(f_st_va - med_st) > thr_st
                            else:
                                mu_st = feats_st[:vs_s].mean(axis=(0, 1), keepdims=True)
                                n_act_st_tr = int((np.linalg.norm(feats_st[:vs_s] - mu_st, axis=-1) > 0.25).sum())
                                act_st_va_np = np.linalg.norm(feats_st[vs_s:] - mu_st, axis=-1) > 0.25
                            if ckpt.orig.readout == "last" and act_st_va_np.ndim == 2 and act_st_va_np.shape[1] > 1:
                                act_st_va_np = act_st_va_np[:, -1:]
                            n_act_st_va = int(act_st_va_np.sum())
                            if n_act_st_tr <= n_act_tr_gen or n_act_st_tr < 4 or n_act_st_va < 2:
                                continue

                            by_site_q: dict[tuple[int, str], list[str]] = {}
                            for u_s in u_q:
                                st_u = _unit_site(u_s)
                                if st_u is not None:
                                    by_site_q.setdefault(st_u, []).append(u_s)
                            if not by_site_q:
                                continue
                            d_m = ckpt.remainder.d
                            st_brs: list[SiteBridge] = []
                            st_mi_strat: dict[tuple[int, str], torch.Tensor] = {}
                            st_mi_gen: dict[tuple[int, str], torch.Tensor] = {}
                            st_extra_val: dict[tuple[int, str], torch.Tensor] = {}
                            st_emc = st_emm = st_vmv = 0.0
                            gen_emc = gen_emm = 0.0
                            n_st_va_tok = 0
                            unit_act_gen_np: np.ndarray | None = None

                            for (sl_q, ssub_q), s_units_q in sorted(by_site_q.items()):
                                delta_st = _bank_delta_from_run(ckpt.remainder, hyb_strat, s_units_q, sl_q, ssub_q, prep=prep_rem)
                                delta_gen = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units_q, sl_q, ssub_q, prep=prep_rem)
                                Tq_st = int(delta_st.shape[1])
                                Tq_gen = int(delta_gen.shape[1])
                                f_st_s = feats_st[:, -1:] if (Tq_st == 1 and feats_st.shape[1] > 1) else feats_st
                                f_gen_s = feats_gen_q[:, -1:] if (Tq_gen == 1 and feats_gen_q.shape[1] > 1) else feats_gen_q
                                X_st_tr = f_st_s[:vs_s].reshape(-1, f_st_s.shape[-1])
                                Y_st_tr = delta_st[:vs_s].reshape(-1, d_m)
                                X_st_va = f_st_s[vs_s:].reshape(-1, f_st_s.shape[-1])
                                Y_st_va = delta_st[vs_s:].reshape(-1, d_m)
                                X_gen_va = f_gen_s[vs:].reshape(-1, f_gen_s.shape[-1])
                                Y_gen_va = delta_gen[vs:].reshape(-1, d_m)
                                n_st_va_tok += int(Y_st_va.shape[0])
                                s_metric_q = _get_site_metric(sl_q, ssub_q)
                                W_q, b_q = _fit_bridge(X_st_tr, Y_st_tr, site_metric=s_metric_q)
                                Y_st_hat = X_st_va @ W_q.astype(np.float64) + b_q.astype(np.float64)
                                Y_gen_hat = X_gen_va @ W_q.astype(np.float64) + b_q.astype(np.float64)
                                mu_st_tr = Y_st_tr.mean(axis=0, dtype=np.float64)
                                mu_gen_tr = delta_gen[:vs].reshape(-1, d_m).mean(axis=0, dtype=np.float64)
                                e_st_c = Y_st_va - Y_st_hat
                                e_st_vc = Y_st_va - Y_st_va.mean(axis=0, keepdims=True)
                                e_st_m = Y_st_va - mu_st_tr.reshape(1, -1)
                                e_gen_c = Y_gen_va - Y_gen_hat
                                e_gen_m = Y_gen_va - mu_gen_tr.reshape(1, -1)
                                if s_metric_q is not None and Y_st_va.shape[1] == s_metric_q[0].shape[0]:
                                    lam_q, Q_q = s_metric_q
                                    st_emc += float(np.sum(((e_st_c @ Q_q) ** 2) * lam_q[None, :]))
                                    st_emm += float(np.sum(((e_st_m @ Q_q) ** 2) * lam_q[None, :]))
                                    st_vmv += float(np.sum(((e_st_vc @ Q_q) ** 2) * lam_q[None, :]))
                                    gen_emc += float(np.sum(((e_gen_c @ Q_q) ** 2) * lam_q[None, :]))
                                    gen_emm += float(np.sum(((e_gen_m @ Q_q) ** 2) * lam_q[None, :]))
                                else:
                                    st_emc += float(np.sum(e_st_c ** 2))
                                    st_emm += float(np.sum(e_st_m ** 2))
                                    st_vmv += float(np.sum(e_st_vc ** 2))
                                    gen_emc += float(np.sum(e_gen_c ** 2))
                                    gen_emm += float(np.sum(e_gen_m ** 2))
                                st_brs.append(SiteBridge(layer=sl_q, sublayer=ssub_q, feat_kind=fk_st, domain=fd_st, W=W_q, b=b_q))
                                st_extra_val[(sl_q, ssub_q)] = torch.as_tensor(
                                    (f_st_s[vs_s:].astype(np.float32) @ W_q + b_q), device=dev, dtype=dt,
                                )
                                st_mi_strat[(sl_q, ssub_q)] = torch.as_tensor(
                                    mu_st_tr.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt,
                                )
                                st_mi_gen[(sl_q, ssub_q)] = torch.as_tensor(
                                    mu_gen_tr.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt,
                                )
                                if pcfg.tier1_beat_mean_ablate and (Tq_gen == T or ckpt.orig.readout == "last"):
                                    dev_ng = np.linalg.norm(delta_gen[vs:] - mu_gen_tr.reshape(1, 1, d_m), axis=-1)
                                    um_g = _unit_active_mask_from_dev_norm_np(dev_ng)
                                    if ckpt.orig.readout == "last" and um_g.ndim == 2 and um_g.shape[1] > 1:
                                        um_g = um_g[:, -1:]
                                    unit_act_gen_np = um_g if unit_act_gen_np is None else (unit_act_gen_np | um_g)

                            # Metric-weighted `r2_st_va`!
                            r2_st_va = 1.0 - st_emc / max(st_vmv, 1e-12) if st_vmv > 1e-12 else 0.0
                            svar_st = st_vmv / max(1, n_st_va_tok)
                            if r2_st_va < eff_t1_r2 or (st_emm > 1e-12 and st_emc > 0.99 * st_emm):
                                continue
                            # Strict general-prose non-degradation check: never worsen general-prose residual error!
                            if gen_emm > 1e-12 and gen_emc > 1.02 * gen_emm + 1e-8:
                                continue

                            # Strict causal mean-ablation verification on held-out `x_strat_val`!
                            if pcfg.tier1_beat_mean_ablate:
                                ab_q = _zero_ablate_map(ckpt.remainder, u_q, T_st, dev, dt)
                                cand_st_out = ckpt.run_hybrid(
                                    x_strat[vs_s:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
                                    prepared_rem=prep_rem, ablate=ab_q, extra_inject=st_extra_val,
                                    max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                                    chunk_size=pcfg.chunk_size, base_segments=strat_val_segs,
                                ).logits
                                mean_st_out = ckpt.run_hybrid(
                                    x_strat[vs_s:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
                                    prepared_rem=prep_rem, ablate=ab_q, extra_inject=st_mi_strat,
                                    max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
                                    chunk_size=pcfg.chunk_size, base_segments=strat_val_segs,
                                ).logits
                                am_st_t = torch.as_tensor(act_st_va_np, dtype=torch.bool)
                                beats_st, _, _ = _check_mean_ablate_beat(
                                    cand_st_out, mean_st_out,
                                    use_hidden_kl=use_hidden_kl,
                                    prepared_rem=prep_rem,
                                    pos_mask_val=None,
                                    active_mask_val=am_st_t,
                                    hyb_logits_val=(None if use_hidden_kl else hyb_st_val),
                                    hyb_lse_val=hyb_st_lse,
                                    hyb_ent_val=hyb_st_ent,
                                    hyb_expw_val=hyb_st_expw,
                                    is_partial_branch=(is_partial_q or r2_st_va < 0.65),
                                    min_explained=pcfg.min_explained,
                                )
                                if not beats_st:
                                    continue

                            act_mask_gen_q = _make_active_mask_va(feats_gen_q)
                            unit_act_gen_t: torch.Tensor | None = None
                            if unit_act_gen_np is not None:
                                if use_guard and int(x_val.shape[0]) > unit_act_gen_np.shape[0]:
                                    pad_ug = np.zeros((int(x_val.shape[0]) - unit_act_gen_np.shape[0], unit_act_gen_np.shape[1]), dtype=bool)
                                    unit_act_gen_np = np.concatenate([unit_act_gen_np, pad_ug], axis=0)
                                if bool(unit_act_gen_np.any()):
                                    unit_act_gen_t = torch.as_tensor(unit_act_gen_np, dtype=torch.bool)

                            cand_scores_q: list[Any] = []
                            pv_sc_q = pv_q.get("score_expr") or pv_q.get("combine_rule")
                            if _is_v4_score_expr(pv_sc_q):
                                cand_scores_q.append(_rename_ref(pv_sc_q, nm_orig_q, nm_q))
                            else:
                                for r_ref in rules_by_ref.get(nm_orig_q, ()):
                                    cand_scores_q.append(_rename_ref(r_ref, nm_orig_q, nm_q))

                            cand_st = PeeledCircuit(
                                name=nm_q, kind=kind_q, expr=ex_q, def_head="define",
                                units=list(u_q), bridges=st_brs,
                                bank_dof=int(pv_q.get("bank_dof", _units_dof(ckpt.remainder, u_q))),
                                expr_dof=int(shrdlu.expr_dof(ex_q)),
                                round_added=ckpt.round_idx + 1, source="mechanistic",
                                local_kl=float(pv_q.get("causal_kl") or pv_q.get("ablate_kl") or 0.0),
                                ctrl_kl=float(pv_q.get("control_kl") or 0.0),
                                subspace_r2=round(float(r2_st_va), 4),
                                gloss=str(pv_q.get("gloss") or pv_q.get("notes", "")),
                                score_exprs=cand_scores_q,
                            )
                            prev_item = raw_t1_cands[existing_idx] if existing_idx is not None else None
                            # Omit site recalibration (`allow_recalibrate=False`) so general-prose recalibration
                            # NEVER overwrites rare firing weights!
                            item_st = _Tier1Candidate(
                                cand=cand_st, nm_orig=nm_orig_q, feats_all=feats_gen_q,
                                feats_val=(feats_gen_q[vs:] if not use_guard else None),
                                mean_inj=(st_mi_gen if pcfg.tier1_beat_mean_ablate else None),
                                active_mask_val=act_mask_gen_q, r2_va=float(r2_st_va),
                                deps=set(deps_q), unit_active_mask_val=unit_act_gen_t,
                                is_partial_branch=(is_partial_q or r2_st_va < 0.65),
                                site_weighted_var_va=float(svar_st),
                                seed_fallback=prev_item,
                                allow_recalibrate=False,
                            )
                            if existing_idx is not None:
                                raw_t1_cands[existing_idx] = item_st
                            else:
                                raw_t1_cands.append(item_st)
                                tier1_rejected_r2 = max(0, tier1_rejected_r2 - 1)

        # --- Stage 1C: Multi-branch union aggregation before zeroing (`cond` / `or` over disjoint branches) ---
        _mb_kinds = {
            "poly-branch", "polysemantic", "poly-split",
            "mlp-feature", "mlp-rule", "bgdn-conv", "bgdn-feature", "ov-feature",
        }
        mb_pool: list[tuple[bool, _Tier1Candidate]] = []
        for it_p in raw_t1_cands:
            if (
                not _is_post_draft(it_p.cand)
                and it_p.feats_all is not None
                and it_p.feats_all.ndim == 3
                and it_p.feats_all.shape[-1] == 1
                and it_p.sv_all is not None
                and it_p.sv_all.kind == "bool"
                and (it_p.cand.kind in _mb_kinds or it_p.is_partial_branch)
                and all(br.feat_kind not in ("tok_scalar", "tok_proj") for br in it_p.cand.bridges)
            ):
                mb_pool.append((True, it_p))
        for it_w in weak_poly_pool:
            if (
                it_w.feats_all is not None
                and it_w.feats_all.ndim == 3
                and it_w.feats_all.shape[-1] == 1
                and it_w.sv_all is not None
                and it_w.sv_all.kind == "bool"
            ):
                mb_pool.append((False, it_w))

        if len(mb_pool) >= 2:
            # Precompute `_canonical_key` ONCE per candidate and deduplicate groups by member frozenset!
            ck_by_id: dict[int, Any] = {
                id(it_m): shrdlu_opt._canonical_key(it_m.cand.expr) for _, it_m in mb_pool
            }
            exact_groups: dict[frozenset[str], list[tuple[bool, _Tier1Candidate]]] = {}
            unit_groups: dict[str, list[tuple[bool, _Tier1Candidate]]] = {}
            for is_strong, it_m in mb_pool:
                u_key_m = frozenset(it_m.cand.units)
                exact_groups.setdefault(u_key_m, []).append((is_strong, it_m))
                for u_m in u_key_m:
                    unit_groups.setdefault(u_m, []).append((is_strong, it_m))

            cand_groups: list[tuple[list[str], list[tuple[bool, _Tier1Candidate]]]] = []
            seen_u_sets: set[frozenset[str]] = set()
            seen_member_sets: set[tuple[frozenset[str], frozenset[int]]] = set()
            for u_fs, grp in exact_groups.items():
                if len(grp) >= 2:
                    m_fs = frozenset(id(it_m) for _, it_m in grp)
                    cand_groups.append((sorted(u_fs), grp))
                    seen_u_sets.add(u_fs)
                    seen_member_sets.add((u_fs, m_fs))
            for u_single, grp in unit_groups.items():
                u_fs = frozenset([u_single])
                m_fs = frozenset(id(it_m) for _, it_m in grp)
                if len(grp) >= 2 and u_fs not in seen_u_sets and (u_fs, m_fs) not in seen_member_sets:
                    cand_groups.append(([u_single], grp))
                    seen_u_sets.add(u_fs)
                    seen_member_sets.add((u_fs, m_fs))

            d_m_mb = ckpt.remainder.d
            use_in_mb = vs >= 4

            def _prep_mb_targets(
                u_list_s: list[str],
            ) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]], float]:
                by_s: dict[tuple[int, str], list[str]] = {}
                for u_i in u_list_s:
                    st_i = _unit_site(u_i)
                    if st_i is not None:
                        by_s.setdefault(st_i, []).append(u_i)
                if not by_s:
                    return [], 0.0
                targets: list[tuple[int, int, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]] = []
                vm_tot = 0.0
                for (sl_m, ssub_m), s_u_m in sorted(by_s.items()):
                    delta_m = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_u_m, sl_m, ssub_m, prep=prep_rem)
                    Tq_m = int(delta_m.shape[1])
                    Y_all = delta_m[:vs].reshape(-1, d_m_mb)
                    n_in = (vs // 2) * Tq_m if use_in_mb else Y_all.shape[0]
                    Y_fit = Y_all[:n_in] if use_in_mb else Y_all
                    Y_ev = Y_all[n_in:] if use_in_mb else Y_all
                    s_met = _get_site_metric(sl_m, ssub_m)
                    err_vc = Y_ev - Y_ev.mean(axis=0, keepdims=True)
                    if s_met is not None and Y_ev.shape[1] == s_met[0].shape[0]:
                        lam_m, Q_m = s_met
                        vm_tot += float(np.sum(((err_vc @ Q_m) ** 2) * lam_m[None, :]))
                    else:
                        vm_tot += float(np.sum(err_vc ** 2))
                    targets.append((Tq_m, n_in, Y_fit, Y_ev, s_met))
                return targets, vm_tot

            def _eval_mb_internal_r2(
                site_targets: list[tuple[int, int, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]],
                vm_tot: float,
                feats_s: np.ndarray,
            ) -> float:
                """Evaluate candidate features strictly on internal train split `[:vs//2]` -> `[vs//2:vs]` (zero val leakage!)."""
                if not site_targets:
                    return -1.0
                if vm_tot <= 1e-12:
                    return 0.0
                em_tot = 0.0
                for Tq_m, n_in, Y_fit, Y_ev, s_met in site_targets:
                    f_m = feats_s[:, -1:] if (Tq_m == 1 and feats_s.shape[1] > 1) else feats_s
                    X_all = f_m[:vs].reshape(-1, f_m.shape[-1])
                    X_fit = X_all[:n_in] if use_in_mb else X_all
                    X_ev = X_all[n_in:] if use_in_mb else X_all
                    W_in, b_in = _fit_bridge(X_fit, Y_fit, site_metric=s_met)
                    err_c = Y_ev - (X_ev @ W_in.astype(np.float64) + b_in.astype(np.float64))
                    if s_met is not None and Y_ev.shape[1] == s_met[0].shape[0]:
                        lam_m, Q_m = s_met
                        em_tot += float(np.sum(((err_c @ Q_m) ** 2) * lam_m[None, :]))
                    else:
                        em_tot += float(np.sum(err_c ** 2))
                return 1.0 - em_tot / max(vm_tot, 1e-12)

            max_mb = min(8, max(2, f_cap_t1 - 1))
            for u_list_mb, grp_mb in cand_groups:
                mb_targets, mb_vm_tot = _prep_mb_targets(u_list_mb)
                # Order branches strictly by internal train-split R^2 (ZERO val-split `r2_va` leakage!)
                grp_scored = [
                    (_eval_mb_internal_r2(mb_targets, mb_vm_tot, it_m.feats_all), is_s, it_m)
                    for is_s, it_m in grp_mb
                    if it_m.feats_all is not None
                ]
                grp_scored.sort(key=lambda tup: -float(tup[0]))
                selected_mb: list[tuple[bool, _Tier1Candidate, np.ndarray]] = []
                union_tr = np.zeros((vs, T), dtype=bool)
                seen_ex_keys: set[Any] = set()
                for _sc_tr, is_strong, it_m in grp_scored:
                    assert it_m.feats_all is not None
                    ek_m = ck_by_id[id(it_m)]
                    if ek_m in seen_ex_keys:
                        continue
                    m_all = it_m.feats_all[..., 0] > 0.5
                    m_tr = m_all[:vs]
                    n_m_tr = int(m_tr.sum())
                    if n_m_tr < 2:
                        continue
                    if selected_mb:
                        n_ov = int((m_tr & union_tr).sum())
                        n_new = int((m_tr & ~union_tr).sum())
                        if n_ov >= 0.50 * n_m_tr or n_new < 2:
                            continue
                    seen_ex_keys.add(ek_m)
                    selected_mb.append((is_strong, it_m, m_all))
                    union_tr |= m_tr
                    if len(selected_mb) >= max_mb:
                        break
                if len(selected_mb) < 2:
                    continue

                k_br = len(selected_mb)
                # Build native v4 binary left-nested `(or ...)` AND `(cond (p1 1) (p2 2) ... (else 0))`!
                ex_or: Any = copy.deepcopy(selected_mb[0][1].cand.expr)
                for _, it_b, _ in selected_mb[1:]:
                    ex_or = ["or", ex_or, copy.deepcopy(it_b.cand.expr)]
                ex_cond: Any = ["cond"] + [
                    [copy.deepcopy(it_b.cand.expr), bi_idx + 1]
                    for bi_idx, (_, it_b, _) in enumerate(selected_mb)
                ] + [["else", 0]]

                feats_or = np.zeros((B, T, 1), dtype=np.float64)
                cond_idx = np.zeros((B, T), dtype=np.int64)
                for bi_idx, (_, _, m_all) in enumerate(selected_mb):
                    feats_or[..., 0] = np.where(m_all, 1.0, feats_or[..., 0])
                    cond_idx = np.where((cond_idx == 0) & m_all, bi_idx + 1, cond_idx)
                feats_cond = np.eye(k_br + 1, dtype=np.float64)[cond_idx]

                # Select `or` vs `cond` strictly on internal train split (ZERO val-split `Y_va` leakage!),
                # then refit ONLY the winner on full `[:vs]` and evaluate `[vs:]` ONCE!
                or_r2_in = _eval_mb_internal_r2(mb_targets, mb_vm_tot, feats_or)
                cond_r2_in = _eval_mb_internal_r2(mb_targets, mb_vm_tot, feats_cond)
                if or_r2_in >= 0.95 * cond_r2_in:
                    ex_mb, feats_mb, fk_mb, fd_mb = ex_or, feats_or, "scalar", 2
                else:
                    ex_mb, feats_mb, fk_mb, fd_mb = ex_cond, feats_cond, "onehot", k_br + 1
                br_mb, mi_mb, r2_mb, ua_mb, svar_mb = _fit_t1_bridges(
                    u_list_mb, feats_mb, fk_mb, fd_mb, min_r2=eff_t1_r2,
                )
                if not br_mb:
                    continue

                best_single_r2 = max(float(it_b.r2_va) for _, it_b, _ in selected_mb)
                bank_dof_mb = _units_dof(ckpt.remainder, u_list_mb)
                expr_dof_mb = shrdlu.expr_dof(ex_mb)
                if (
                    r2_mb < eff_t1_r2
                    or r2_mb <= best_single_r2 + 0.02
                    or expr_dof_mb >= bank_dof_mb
                ):
                    continue

                base_nm_mb = f"{selected_mb[0][1].nm_orig}-union"
                nm_mb = base_nm_mb
                if nm_mb in assigned_nms:
                    idx_u = 2
                    while f"{base_nm_mb}-r{idx_u}" in assigned_nms:
                        idx_u += 1
                    nm_mb = f"{base_nm_mb}-r{idx_u}"
                assigned_nms.add(nm_mb)
                assigned_to_expr[nm_mb] = ex_mb

                deps_mb = set().union(*(it_b.deps for _, it_b, _ in selected_mb))
                act_mask_mb: torch.Tensor | None = None
                if pcfg.tier1_beat_mean_ablate:
                    m_mb_va = np.zeros((B - vs, T), dtype=bool)
                    for _, _, m_all in selected_mb:
                        m_mb_va |= m_all[vs:]
                    if ckpt.orig.readout == "last" and m_mb_va.ndim == 2 and m_mb_va.shape[1] > 1:
                        m_mb_va = m_mb_va[:, -1:]
                    if use_guard and int(x_val.shape[0]) > m_mb_va.shape[0]:
                        pad_mb = np.zeros((int(x_val.shape[0]) - m_mb_va.shape[0], m_mb_va.shape[1]), dtype=bool)
                        m_mb_va = np.concatenate([m_mb_va, pad_mb], axis=0)
                    if bool(m_mb_va.any()):
                        act_mask_mb = torch.as_tensor(m_mb_va, dtype=torch.bool)

                best_strong_fb = next(
                    (it_b for is_str, it_b, _ in selected_mb if is_str and set(it_b.cand.units) == set(u_list_mb)),
                    None,
                )
                gloss_mb = " | ".join(
                    g for _, it_b, _ in selected_mb[:4] if (g := it_b.cand.gloss)
                )
                cand_mb = PeeledCircuit(
                    name=nm_mb, kind="poly-branch", expr=ex_mb, def_head="define",
                    units=list(u_list_mb), bridges=br_mb,
                    bank_dof=bank_dof_mb, expr_dof=expr_dof_mb,
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    subspace_r2=round(float(r2_mb), 4),
                    gloss=gloss_mb,
                    score_exprs=[],
                )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_mb, nm_orig=nm_mb, feats_all=feats_mb,
                        feats_val=(feats_mb[vs:] if not use_guard else None),
                        mean_inj=(mi_mb if pcfg.tier1_beat_mean_ablate else None),
                        active_mask_val=act_mask_mb, r2_va=float(r2_mb), deps=deps_mb,
                        unit_active_mask_val=ua_mb, is_partial_branch=(r2_mb < 0.65),
                        site_weighted_var_va=float(svar_mb),
                        seed_fallback=best_strong_fb,
                    )
                )

        def _knapsack_sort_key(it: _Tier1Candidate) -> tuple[float, float, float]:
            eff_u = (
                float(len(it.cand.units)) * float(it.cand.peeled_energy_frac)
                if it.cand.peel_mode != "unit"
                else float(len(it.cand.units))
            )
            num = eff_u * (float(it.r2_va) ** 2)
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
                        tr_br, tr_mi, tr_r2, tr_ua, tr_svar = _fit_t1_bridges(
                            trimmed_u, it.feats_all, f_kind_t, f_dom_t, min_r2=eff_t1_r2,
                        )
                    else:
                        tr_br, tr_r2 = [], 0.0
                        tr_mi, tr_ua, tr_svar = {}, None, 1.0
                    if tr_br and tr_r2 >= eff_t1_r2:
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
                            site_weighted_var_va=float(tr_svar),
                            seed_fallback=it.seed_fallback,
                            allow_recalibrate=it.allow_recalibrate,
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

        # Snapshot pre-step site bridges keyed by `id(br_pre)` ONLY for sites touched by `ordered_t1`!
        pre_step_site_bridges: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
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
                            pre_step_site_bridges[id(br_pre)] = (
                                br_pre.W.copy(), br_pre.b.copy(),
                            )

        # Batched disjoint-circuit commit with diagnostic filtering & adaptive batch size!
        b_state = _CommitBatchState(
            cur_kl=cur_kl,
            cur_tail_kl=cur_tail_kl,
            cur_guard_kl=cur_guard_kl,
            cur_guard_tail_kl=cur_guard_tail_kl,
            cur_probe_kl=cur_probe_kl,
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

        eff_probe_inc = _effective_probe_max_kl_inc(pcfg)

        def _t1_kl_headroom() -> float:
            if probe_base_kl is None:
                return float(pcfg.max_cum_kl) - b_state.cur_kl
            p_rem = (float(probe_base_kl) + eff_probe_inc) - (
                b_state.cur_probe_kl if b_state.cur_probe_kl is not None else float(probe_base_kl)
            )
            if use_guard and b_state.cur_guard_kl is not None:
                return min(p_rem, float(pcfg.max_cum_kl) - b_state.cur_guard_kl)
            return p_rem

        base_batch_cap = max(1, int(pcfg.commit_batch_size))
        committed_now = {c.name for c in ckpt.circuits}
        consec_rejects = 0
        idx_o = 0
        while idx_o < len(ordered_t1) and len(b_state.committed) < pcfg.max_commits_per_step:
            rem_hr_t1 = _t1_kl_headroom()
            if ckpt.orig.out > 1 and rem_hr_t1 < 1e-6:
                break
            if (
                ckpt.orig.out > 1
                and rem_hr_t1 < max(1e-6, 0.015 * pcfg.max_cum_kl)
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
            chunk_rr_sites: set[tuple[int, str]] = set()
            chunk_has_site_rr = False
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
                if it_o.is_site_r_refine:
                    if chunk_b and not chunk_has_site_rr:
                        break
                    it_rr_s = {(br.layer, br.sublayer) for br in it_o.cand.bridges if br.sublayer in ("attn", "mlp")}
                    if len(it_rr_s) > 1:
                        if chunk_b:
                            break
                        chunk_b.append(it_o)
                        chunk_nms.add(it_o.cand.name)
                        idx_o += 1
                        break
                    if chunk_rr_sites and it_rr_s != chunk_rr_sites:
                        break
                    chunk_rr_sites.update(it_rr_s)
                    chunk_has_site_rr = True
                elif chunk_has_site_rr:
                    break
                # Weight-space operator/subspace peels mutate `W_O` rows in-place and run solo via Double Gate
                has_wd_o = (it_o.weight_deltas is not None) or (
                    it_o.seed_fallback is not None and it_o.seed_fallback.weight_deltas is not None
                )
                if has_wd_o:
                    if chunk_b:
                        break
                    chunk_b.append(it_o)
                    chunk_nms.add(it_o.cand.name)
                    idx_o += 1
                    break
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
                probe_base_kl=probe_base_kl, n_probe_val=n_probe_val_eff,
            )
            if b_state.t1_committed > prev_t1_c:
                consec_rejects = 0
                committed_now.update(b_state.committed[prev_n_comm:])
            else:
                consec_rejects += max(1, (b_state.rejected_mean_ablate + b_state.rejected_budget) - prev_rej)

        cur_kl = b_state.cur_kl
        cur_tail_kl = b_state.cur_tail_kl
        cur_guard_kl = b_state.cur_guard_kl
        cur_guard_tail_kl = b_state.cur_guard_tail_kl
        cur_probe_kl = b_state.cur_probe_kl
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
            recal_split: dict[str, float | None] = {}
            n_rec, rec_kl, rec_tail, rec_r2 = _recalibrate_site_bridges(
                ckpt, b_state.site_commit_records, x_val,
                orig_logits_val=orig_logits_val, orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                cur_kl=cur_kl, cur_tail_kl=cur_tail_r, cur_r2=cur_r2_r,
                pcfg=pcfg, pos_mask_val=pm_val, prepared_rem=prep_rem,
                site_metrics=cache.site_metric_cache,
                pre_step_site_bridges=b_state.pre_step_site_bridges,
                hyb_run=hyb_t1, vs_tr=vs,
                probe_base_kl=probe_base_kl, n_probe_val=n_probe_val_eff,
                cur_guard_kl=cur_guard_kl, cur_guard_tail_kl=cur_guard_tail_kl,
                cur_probe_kl=cur_probe_kl, _out_split=recal_split,
                encode_token=encode_token, device=dev, dtype=dt,
            )
            if n_rec > 0:
                recalibrated_sites += n_rec
                cur_kl = rec_kl
                if rec_tail is not None:
                    cur_tail_kl = rec_tail
                if recal_split.get("guard_kl") is not None:
                    cur_guard_kl = recal_split["guard_kl"]
                if recal_split.get("guard_tail_kl") is not None:
                    cur_guard_tail_kl = recal_split["guard_tail_kl"]
                if recal_split.get("probe_kl") is not None:
                    cur_probe_kl = recal_split["probe_kl"]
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

    eff_probe_inc_t2 = _effective_probe_max_kl_inc(pcfg)

    def _cur_kl_headroom() -> float:
        if probe_base_kl is None:
            return float(pcfg.max_cum_kl) - cur_kl
        p_rem = (float(probe_base_kl) + eff_probe_inc_t2) - (
            cur_probe_kl if cur_probe_kl is not None else float(probe_base_kl)
        )
        if use_guard and cur_guard_kl is not None:
            return min(p_rem, float(pcfg.max_cum_kl) - cur_guard_kl)
        return p_rem

    # --- Tier 2: Residual RelP Hotspot Discovery + Bounded Circuit-Aware Search ---
    if (
        pcfg.use_search
        and ckpt.remainder_units > 0
        and len(committed) < pcfg.max_commits_per_step
        and (ckpt.orig.out == 1 or _cur_kl_headroom() >= 1e-4)
    ):
        (
            hyb_cached, hyb_logits_val_cur, hyb_hidden_val_cur,
            hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
        ) = _ensure_hyb_runs()
        keep_on_dev_t2 = (dev.type in ("cuda", "mps")) and (B * T <= 8192)
        inj_dev_t2 = dev if keep_on_dev_t2 else torch.device("cpu")
        env_cached_dict = ckpt._get_cached_env(x, encode_token=encode_token)
        _, inject_t2 = _build_ckpt_seed_streams_and_inject(
            ckpt, x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            inj_dev=inj_dev_t2, inj_dt=dt,
            prepared_rem=prep_rem, device=dev, dtype=dt, chunk_size=pcfg.chunk_size,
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

        t2_search_cfg = pcfg
        if probe_base_kl is not None and ckpt.orig.out > 1:
            t2_search_cfg = copy.copy(pcfg)
            t2_search_cfg.max_cum_kl = float(probe_base_kl) + eff_probe_inc_t2

        for hs in hotspots:
            if len(committed) >= pcfg.max_commits_per_step or (ckpt.orig.out > 1 and _cur_kl_headroom() < 1e-4):
                break
            peeled_now = ckpt.peeled_units
            if any(u in peeled_now for u in hs.units):
                continue
            hs_key = frozenset(hs.units)
            if hs_key in cache.failed_unit_sets:
                continue
            s_met: dict[str, Any] = {}
            cand = bounded_circuit_search(
                ckpt, hs, x, cfg=t2_search_cfg, hyb_run=hyb_cached, base_ev=ev_cached,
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
                ckpt.invalidate_remainder_units(touched_layers=touched_t2)
                _refresh_prep_rem_layers(prep_rem, ckpt.remainder, cand.units, touched_t2)
                target_t2, _ = ckpt.commit_circuit(cand, encode_token=encode_token)
                committed_nm = target_t2.name
                cur_kl = float(s_met["cum_kl"])
                cur_tail_kl = float(s_met["cum_tail_kl"])
                if probe_base_kl is not None:
                    cur_probe_kl = cur_kl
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
                    probe_base_kl=probe_base_kl, n_probe_val=n_probe_val_eff,
                    cur_guard_kl=cur_guard_kl, cur_guard_tail_kl=cur_guard_tail_kl,
                    cur_probe_kl=cur_probe_kl,
                    _out_metrics=c_met2,
                )
                committed_nm = str(c_met2.get("committed_name", cand.name))
                if ok:
                    cache.ev_val_n_circuits = len(ckpt.circuits)
                    if c_met2.get("guard_kl") is not None:
                        cur_guard_kl = float(c_met2["guard_kl"])
                    if c_met2.get("guard_tail_kl") is not None:
                        cur_guard_tail_kl = float(c_met2["guard_tail_kl"])
                    if c_met2.get("probe_kl") is not None:
                        cur_probe_kl = float(c_met2["probe_kl"])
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
                if len(committed) < pcfg.max_commits_per_step and (ckpt.orig.out == 1 or _cur_kl_headroom() >= 1e-4):
                    (
                        hyb_cached, hyb_logits_val_cur, hyb_hidden_val_cur,
                        hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs,
                    ) = _ensure_hyb_runs()
                    env_cached_dict = ckpt._get_cached_env(x, encode_token=encode_token)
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
    if probe_base_kl is not None:
        rec["probe_base_kl"] = round(float(probe_base_kl), 5)
        if cur_probe_kl is not None:
            rec["probe_kl"] = round(float(cur_probe_kl), 5)
        if cur_guard_kl is not None:
            rec["guard_kl"] = round(float(cur_guard_kl), 5)
        if cur_guard_tail_kl is not None:
            rec["guard_tail_kl"] = round(float(cur_guard_tail_kl), 5)
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec
