"""bTGA head kernel factoring and OV bank lifting for the Typed Stream Ledger."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ... import shrdlu
from ...analysis import lens
from ...etaoin import asm
from . import composite as decompile_composite
from .types import (
    DecompileConfig,
    LedgerStream,
    _KernelInfo,
    _analyze_1d_curve,
    _analyze_2d_surface,
    _attribute_unit_read,
    _cluster_by_write_dir,
    _collect_refs,
    _corr,
    _eval_expr_on_env,
    _eval_simple_1d_pred,
    _features_from_sym,
    _fit_linear_proj,
    _hole_expr,
    _nnz,
    _r2,
    _r2_multi,
    _round_clean,
)


def _factor_discrete_score_table(
    M: np.ndarray,
    counts: np.ndarray,
    u_name: Any,
    v_name: Any,
    u_is_pos: bool,
    v_is_pos: bool,
    n_seq: int,
    *,
    u_kind: str = "int",
    v_kind: str = "int",
) -> tuple[Any, float, bool] | None:
    """Factor a `U x V` bilinear score table `M[a, b]` algebraically into a v4 score factor.

    Returns `(factor_expr, margin_or_span, is_bool_pred)`.
    Uses v4 `(at j expr)`, `(between? ...)`, and `(paired? (vec ...) (vec ...) q (at j k))`.
    """
    U, V = M.shape
    seen_rows = np.where(counts.sum(axis=1) > 0)[0]
    seen_cols = np.where(counts.sum(axis=0) > 0)[0]
    if len(seen_rows) < 1 or len(seen_cols) < 2:
        return None
    Ms = M[np.ix_(seen_rows, seen_cols)]
    span = float(Ms.max() - Ms.min())
    if span < 0.05:
        return None

    at_v: Any = ["at", "j", v_name]
    row_argmax = [int(seen_cols[int(np.argmax(M[r, seen_cols]))]) for r in seen_rows]
    row_argmin = [int(seen_cols[int(np.argmin(M[r, seen_cols]))]) for r in seen_rows]

    # 1. Constant column peak
    if len(set(row_argmax)) == 1 and len(seen_rows) >= 2:
        c0 = row_argmax[0]
        margins = [float(M[r, c0] - np.max([M[r, c] for c in seen_cols if c != c0])) for r in seen_rows]
        if float(np.median(margins)) > 0.25 * span:
            return (["=", at_v, c0], float(np.median(margins)), True)

    # 2. Bijective / permutation peak per row
    if len(seen_rows) >= 2:
        margins = []
        for r, pk in zip(seen_rows, row_argmax):
            others = [M[r, c] for c in seen_cols if c != pk]
            margins.append(float(M[r, pk] - max(others)))
        med_margin = float(np.median(margins))
        diag_exact = sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == r) == len(seen_rows)
        if med_margin > 0.20 * span or (diag_exact and med_margin >= 5.0 and med_margin > 0.015 * span):
            if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == r) >= 0.9 * len(seen_rows):
                return (["=", u_name, at_v], med_margin, True)
            if u_is_pos and v_is_pos:
                if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == (n_seq - 1 - r)) >= 0.9 * len(seen_rows):
                    return (["=", ["-", ["-", "n", 1], u_name], at_v], med_margin, True)
                diffs = [int(r - pk) for r, pk in zip(seen_rows, row_argmax) if r > pk]
                if diffs:
                    c_sh = int(round(float(np.median(diffs))))
                    if c_sh > 0:
                        elig = [(r, pk) for r, pk in zip(seen_rows, row_argmax) if r >= c_sh]
                        if len(elig) >= 2 and sum(1 for r, pk in elig if pk == r - c_sh) >= 0.9 * len(elig):
                            return (["=", ["-", u_name, c_sh], at_v], med_margin, True)
                rots = [(int(pk) - int(r)) % n_seq for r, pk in zip(seen_rows, row_argmax)]
                c_rot = max(set(rots), key=rots.count)
                if 0 < c_rot < n_seq and rots.count(c_rot) >= 0.9 * len(seen_rows):
                    return (["=", ["%", ["+", u_name, c_rot], "n"], at_v], med_margin, True)

    # 3. Unique diagonal minimum `(<> u (at j v))`
    if U == V and len(seen_rows) >= 2:
        if sum(1 for r, mn in zip(seen_rows, row_argmin) if mn == r) >= 0.9 * len(seen_rows):
            margins = [float(min(M[r, c] for c in seen_cols if c != r) - M[r, r]) for r in seen_rows]
            if float(np.median(margins)) > 0.25 * span:
                return (["<>", u_name, at_v], float(np.median(margins)), True)

    # 4. Triangular / positional window mask (using v4 `between?`)
    seen_pairs = [(int(r), int(c)) for r in seen_rows for c in seen_cols if counts[r, c] > 0]
    if len(seen_pairs) >= 4:
        def _match_pred(pred_fn) -> float:
            target = np.array([1.0 if pred_fn(r, c) else 0.0 for r, c in seen_pairs])
            if target.std() < 1e-6:
                return 0.0
            vals = np.array([M[r, c] for r, c in seen_pairs])
            return _corr(target, vals) ** 2

        best_op, best_r2 = None, 0.0
        for expr_c, fn in (
            (["<", at_v, u_name], lambda r, c: c < r),
            (["<=", at_v, u_name], lambda r, c: c <= r),
            ([">", at_v, u_name], lambda r, c: c > r),
            ([">=", at_v, u_name], lambda r, c: c >= r),
        ):
            r2_p = _match_pred(fn)
            if r2_p > best_r2:
                best_op, best_r2 = expr_c, r2_p
        if u_is_pos and v_is_pos:
            mid_v = 0.5 * (float(Ms.max()) + float(Ms.min()))
            hi_diffs = [r - c for r, c in seen_pairs if c <= r and M[r, c] > mid_v]
            if hi_diffs:
                w_est = int(max(hi_diffs))
                if 0 < w_est < n_seq - 1:
                    r2_w = _match_pred(lambda r, c, w=w_est: (r - w) <= c <= r)
                    if r2_w > best_r2:
                        best_op, best_r2 = ["between?", ["-", u_name, w_est], at_v, u_name], r2_w
        if best_op is not None and best_r2 > 0.85:
            return (best_op, span, True)

    # 5. Sparse non-bijective finite discrete relation -> v4 `(paired? (vec k0 ...) (vec v0 ...) u (at j v))`!
    if len(seen_pairs) >= 4:
        vals_sp = np.array([M[r, c] for r, c in seen_pairs], dtype=np.float64)
        hi_v, lo_v = float(vals_sp.max()), float(vals_sp.min())
        mid_v = 0.5 * (hi_v + lo_v)
        hi_pairs = [(r, c) for (r, c), vv in zip(seen_pairs, vals_sp.tolist()) if vv > mid_v]
        max_pairs = min(16, max(2, len(seen_pairs) // 3))
        if 2 <= len(hi_pairs) <= max_pairs:
            # Verify bimodal separation (high pairs clearly separated from low pairs)
            lo_vals = [vv for vv in vals_sp.tolist() if vv <= mid_v]
            hi_vals = [vv for vv in vals_sp.tolist() if vv > mid_v]
            if lo_vals and hi_vals:
                gap = float(min(hi_vals) - max(lo_vals))
                target_p = np.array([1.0 if vv > mid_v else 0.0 for vv in vals_sp.tolist()])
                r2_pair = _corr(target_p, vals_sp) ** 2
                if r2_pair > 0.88 and gap > 0.25 * span:
                    ks_vec = ["vec", *[r for r, _ in hi_pairs]]
                    vs_vec = ["vec", *[c for _, c in hi_pairs]]
                    return (["paired?", ks_vec, vs_vec, u_name, at_v], gap, True)

    # 6. Exponential positional decay `(* (- lam) (- u (at j v)))` on causal pairs c <= r
    if u_is_pos and v_is_pos:
        dists = [float(r - c) for r, c in seen_pairs if c <= r]
        vals = [float(M[r, c]) for r, c in seen_pairs if c <= r]
        if len(dists) >= 4:
            da, va = np.array(dists), np.array(vals)
            if da.std() > 1e-6 and va.std() > 1e-6:
                slope, intercept = np.polyfit(da, va, 1)
                r2_e = _r2(va, slope * da + intercept)
                if r2_e > 0.94 and slope < -0.05:
                    lam = _round_clean(-slope)
                    return (["*", ["-", lam], ["-", u_name, at_v]], span, False)

    # 7. Rank-1 & Rank-2 split-Q/K bilinear outer product -> v4 `(if (and q_pred (at j k_pred)) 1.0 0.0)`
    Mc = Ms - Ms.mean()
    U_svd, S_svd, Vt_svd = np.linalg.svd(Mc, full_matrices=False)
    tot_sv2 = max(1e-12, float(np.sum(S_svd**2)))
    if len(S_svd) >= 1 and float(S_svd[0] ** 2 / tot_sv2) > 0.88:
        u1, v1 = U_svd[:, 0], Vt_svd[0]
        if np.max(np.abs(u1)) > 1e-6 and np.max(np.abs(v1)) > 1e-6:
            if u1[np.argmax(np.abs(u1))] < 0:
                u1, v1 = -u1, -v1
            u_res = _analyze_1d_curve(seen_rows.astype(np.float64), u1, u_name, u_kind, U)
            v_res = _analyze_1d_curve(seen_cols.astype(np.float64), v1, v_name, v_kind, V)
            if u_res is not None and v_res is not None and u_res[2] == "bool" and v_res[2] == "bool":
                return (["and", u_res[0], ["at", "j", v_res[0]]], span, True)
    elif len(S_svd) >= 2 and float((S_svd[0] ** 2 + S_svd[1] ** 2) / tot_sv2) > 0.92:
        steers: list[Any] = []
        for rk in range(2):
            ur, vr = U_svd[:, rk], Vt_svd[:, rk] if False else Vt_svd[rk]
            if np.max(np.abs(ur)) <= 1e-6 or np.max(np.abs(vr)) <= 1e-6:
                continue
            if ur[np.argmax(np.abs(ur))] < 0:
                ur, vr = -ur, -vr
            u_r = _analyze_1d_curve(seen_rows.astype(np.float64), ur, u_name, u_kind, U)
            v_r = _analyze_1d_curve(seen_cols.astype(np.float64), vr, v_name, v_kind, V)
            if u_r is not None and v_r is not None and u_r[2] == "bool" and v_r[2] == "bool":
                steers.append(["if", ["and", u_r[0], ["at", "j", v_r[0]]], 1.0, 0.0])
        if len(steers) == 2:
            return (["+", steers[0], steers[1]], span, False)

    return None


def _factor_btga_head_kernel(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
) -> _KernelInfo:
    """Stage 3a: Pair-credit-guided v4 algebraic factoring of `bTGA` Q/K/B_h units on train split `[:vs]`."""
    D = ly.head_dim
    A_h = layer_cache["A"][:vs, h].detach().cpu().numpy().astype(np.float64)  # [vs, Tq, T]
    B_tr, Tq, T = A_h.shape

    if lst.causal:
        if Tq == 1:
            A_unif = np.full((1, 1, T), 1.0 / T, dtype=np.float64)
            valid_mask = np.ones((B_tr, 1, T), dtype=bool)
        else:
            tril = np.tril(np.ones((T, T), dtype=np.float64))
            A_unif = (tril / tril.sum(axis=-1, keepdims=True))[None]
            valid_mask = np.broadcast_to(np.tril(np.ones((T, T), dtype=bool))[None], (B_tr, T, T))
    else:
        A_unif = np.full((1, Tq, T), 1.0 / T, dtype=np.float64)
        valid_mask = np.ones((B_tr, Tq, T), dtype=bool)

    active_q = [i for i in range(D) if np.linalg.norm(ly.q[h, i]) > cfg.active_eps]
    active_k = [j for j in range(D) if np.linalg.norm(ly.k[h, j]) > cfg.active_eps]
    qk_units = [f"L{l} Q {h}.{i}" for i in active_q] + [f"L{l} K {h}.{j}" for j in active_k]
    gamma_dof = sum(1 for i in active_q if abs(float(ly.gamma[h, i]) - 1.0) > cfg.active_eps) if ly.gamma is not None else 0
    qk_dof = (
        sum(_nnz(ly.q[h, i], cfg.active_eps) for i in active_q)
        + sum(_nnz(ly.k[h, j], cfg.active_eps) for j in active_k)
        + _nnz(ly.B[h][np.ix_(active_q, active_k)] if (active_q and active_k) else None, cfg.active_eps)
        + gamma_dof
    )

    if not active_q or not active_k or float(np.max(np.abs(A_h - A_unif))) < 0.03:
        return _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=qk_units, bank_dof=qk_dof)

    credit_mask: np.ndarray | None = None
    if Tq == T:
        rms_c, _ = lens.btga_pair_credits(
            ly, layer_cache["q"][:vs], layer_cache["k"][:vs], layer_cache["A"][:vs], causal=lst.causal,
        )
        c_h = rms_c[h].detach().cpu().numpy()
        c_max = float(c_h.max()) if c_h.size else 0.0
        if c_max > 1e-6:
            credit_mask = c_h >= (0.015 * c_max)
            active_q = [i for i in active_q if bool(credit_mask[i].any())]
            active_k = [j for j in active_k if bool(credit_mask[:, j].any())]
            if not active_q or not active_k:
                return _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=qk_units, bank_dof=qk_dof)

    nr_q_tot = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {
        nm: (arr[:, -1:] if (Tq == 1 and arr.shape[1] > 1) else arr)
        for nm, arr in nr_by_stream.items()
    }

    # Allow `max_streams = 2` for Q/K attribution so affine 2-stream combos (e.g. `pos - k`, `x - mu`) work!
    q_attr_raw = {
        i: _attribute_unit_read(
            f"L{l} Q {h}.{i}", ("q",), ly.q[h, i], nr_q_map, nr_q_tot,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
        )
        for i in active_q
    }
    k_attr_raw = {
        j: _attribute_unit_read(
            f"L{l} K {h}.{j}", ("k",), ly.k[h, j], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
        )
        for j in active_k
    }

    # Build virtual 2-stream affine key/query entries when 2 real/int streams both carry >= 20% read variance
    virtual_streams: dict[str, LedgerStream] = {}

    def _resolve_stream_key(attr_list: list[tuple[str, float]], w_vec: np.ndarray, nr_t: np.ndarray, is_q: bool) -> str:
        if not attr_list:
            return "one"
        if len(attr_list) == 1 or attr_list[1][1] < 0.08:
            return attr_list[0][0]
        s1_n, s2_n = attr_list[0][0], attr_list[1][0]
        s1, s2 = ledger.get(s1_n), ledger.get(s2_n)
        if s1 is None or s2 is None or s1.kind == "vec" or s2.kind == "vec":
            return s1_n
        proj = nr_t @ w_vec.astype(np.float64)
        a_s = s1.sym[:vs, -1:] if (is_q and Tq == 1 and s1.sym.shape[1] > 1) else s1.sym[:vs]
        b_s = s2.sym[:vs, -1:] if (is_q and Tq == 1 and s2.sym.shape[1] > 1) else s2.sym[:vs]
        s1_tmp = LedgerStream(s1_n, s1.kind, s1.expr, s1.delta, a_s, s1.domain, is_pos=s1.is_pos)
        s2_tmp = LedgerStream(s2_n, s2.kind, s2.expr, s2.delta, b_s, s2.domain, is_pos=s2.is_pos)
        res2 = _analyze_2d_surface(s1_tmp, s2_tmp, proj)
        if res2 is not None and isinstance(res2[0], list) and res2[0][:1] in (["+"], ["-"]):
            op2 = res2[0][0]
            vk = f"__combo_{op2}_{s1_n}_{s2_n}"
            if vk not in virtual_streams:
                sym_full = (s1.sym + s2.sym) if op2 == "+" else (s1.sym - s2.sym)
                virtual_streams[vk] = LedgerStream(
                    name=vk, kind="real", expr=res2[0], delta=s1.delta,
                    sym=sym_full, domain=None, is_pos=False,
                )
            return vk
        return s1_n

    q_attr = {i: _resolve_stream_key(q_attr_raw[i], ly.q[h, i], nr_q_tot, True) for i in active_q}
    k_attr = {j: _resolve_stream_key(k_attr_raw[j], ly.k[h, j], nr_total, False) for j in active_k}
    all_streams = {**ledger, **virtual_streams}

    def _stream_expr_of(sn: str) -> Any:
        if sn in virtual_streams:
            return virtual_streams[sn].expr
        return sn

    def _real_in_names(sn_set: set[str]) -> list[str]:
        out_r: set[str] = set()
        for sn in sn_set:
            if sn == "one":
                continue
            if sn in virtual_streams:
                _collect_refs(virtual_streams[sn].expr, out_r)
            else:
                out_r.add(sn)
        return sorted(r for r in out_r if r in ledger and r != "one")

    q_act = layer_cache["q"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    k_act = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    B_h = ly.B[h].astype(np.float64)
    inv_sqrt_D = 1.0 / math.sqrt(D)

    q_by_s: dict[str, list[int]] = {}
    for i in active_q:
        q_by_s.setdefault(q_attr[i], []).append(i)
    k_by_s: dict[str, list[int]] = {}
    for j in active_k:
        k_by_s.setdefault(k_attr[j], []).append(j)

    # Whole-head pure positional attention check (checked ONCE outside per-group loop so
    # it never duplicates factors or hides unfactored groups!)
    pos_clock_nm = next(
        (nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole),
        None,
    )
    if pos_clock_nm is not None and Tq > 1:
        a_var_tot = float(np.var(A_h[valid_mask]))
        if a_var_tot > 1e-8:
            a_pos_mu = A_h.mean(axis=0, keepdims=True)
            a_pos_r2 = 1.0 - float(np.mean(((A_h - a_pos_mu) ** 2)[valid_mask])) / (a_var_tot + 1e-12)
            if a_pos_r2 >= 0.92:
                M_ap = np.log(np.clip(a_pos_mu[0], 1e-9, 1.0))
                C_ap = np.where(valid_mask[0], B_tr, 0).astype(np.int64)
                fac_ap = _factor_discrete_score_table(
                    M_ap, C_ap, pos_clock_nm, pos_clock_nm, True, True, T,
                    u_kind="int", v_kind="int",
                )
                if fac_ap is not None:
                    sc_ap = ["if", fac_ap[0], 0, float("-inf")] if fac_ap[2] else fac_ap[0]
                    top_m_ap = float(np.max(a_pos_mu[0], axis=-1).mean())
                    if top_m_ap >= 0.84:
                        return _KernelInfo(
                            expr=sc_ap, score_expr=sc_ap, kind="attend", soft=False,
                            q_streams=[pos_clock_nm], k_streams=[pos_clock_nm],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=fac_ap[2],
                        )
                    sc_ap_soft = ["if", fac_ap[0], 1.0, 0.0] if fac_ap[2] else fac_ap[0]
                    return _KernelInfo(
                        expr=sc_ap_soft, score_expr=sc_ap_soft, kind="attend~", soft=True,
                        q_streams=[pos_clock_nm], k_streams=[pos_clock_nm],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=fac_ap[2],
                    )

    # (factor_expr, S_grp, dyn, is_bool_pred)
    factors: list[tuple[Any, np.ndarray, float, bool]] = []
    unfactored_groups: list[tuple[float, str]] = []
    used_q: set[str] = set()
    used_k: set[str] = set()

    for qs_name, qi_list in q_by_s.items():
        for ks_name, kj_list in k_by_s.items():
            if ks_name == "one":
                continue
            B_sub = B_h[np.ix_(qi_list, kj_list)]
            if credit_mask is not None:
                B_sub = np.where(credit_mask[np.ix_(qi_list, kj_list)], B_sub, 0.0)
            if np.max(np.abs(B_sub)) <= cfg.active_eps:
                continue
            q_sub = q_act[:, :, qi_list]
            k_sub = k_act[:, :, kj_list]
            S_grp = np.matmul(np.matmul(q_sub, B_sub), np.swapaxes(k_sub, -1, -2)) * inv_sqrt_D

            # Row-center `S_grp` over valid keys to remove the softmax-invariant per-query shift `c(q_i)`!
            v_cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
            s_row_mu = np.where(valid_mask, S_grp, 0.0).sum(axis=-1, keepdims=True) / v_cnt
            S_c = np.where(valid_mask, S_grp - s_row_mu, 0.0)

            valid_vals = S_c[valid_mask]
            dyn = float(np.quantile(valid_vals, 0.998) - np.quantile(valid_vals, 0.002))
            if dyn < 0.05:
                continue

            ks = all_streams[ks_name]
            ks_ex = _stream_expr_of(ks_name)
            ks_sym_tr = ks.sym[:vs]
            var_over_q = float(np.var(S_c, axis=1).mean()) if Tq > 1 else 0.0
            var_over_k = float(np.var(S_c, axis=2).mean())

            # 0. Per-group pure positional shortcut (`pos_R2(S_c) >= 0.90`)
            if pos_clock_nm is not None and Tq > 1 and not (qs_name == pos_clock_nm and ks_name == pos_clock_nm):
                s_var_tot = float(np.var(S_c[valid_mask]))
                if s_var_tot > 1e-8:
                    s_pos_mu = S_c.mean(axis=0, keepdims=True)
                    s_pos_r2 = 1.0 - float(np.mean(((S_c - s_pos_mu) ** 2)[valid_mask])) / (s_var_tot + 1e-12)
                    if s_pos_r2 >= 0.90:
                        M_p = s_pos_mu[0]
                        C_p = np.where(valid_mask[0], B_tr, 0).astype(np.int64)
                        fac_p = _factor_discrete_score_table(
                            M_p, C_p, pos_clock_nm, pos_clock_nm, True, True, T,
                            u_kind="int", v_kind="int",
                        )
                        if fac_p is not None:
                            factors.append((fac_p[0], S_grp, dyn, fac_p[2]))
                            used_q.add(pos_clock_nm)
                            used_k.add(pos_clock_nm)
                            continue

            # 1. Key-only score `(at j f(v))` — works for `qs == "one"`, `Tq > 1` with low `var_over_q`,
            #    and `Tq == 1` ONLY when `S_c` has negligible dependence on `qs`!
            is_tq1_q_dep = False
            if Tq == 1 and qs_name != "one" and qs_name in all_streams:
                qs_chk = all_streams[qs_name]
                if qs_chk.kind in ("real", "int", "bool"):
                    q_v1 = np.broadcast_to(qs_chk.sym[:vs, -1:], (B_tr, T)).reshape(-1)
                    k_v1 = ks_sym_tr.reshape(-1)
                    s_v1 = S_c[:, 0, :].reshape(-1)
                    X_k1 = np.stack([k_v1, np.ones_like(k_v1)], axis=1)
                    X_qk1 = np.stack([k_v1, q_v1, k_v1 * q_v1, np.ones_like(k_v1)], axis=1)
                    wk1, *_ = np.linalg.lstsq(X_k1, s_v1, rcond=None)
                    wqk1, *_ = np.linalg.lstsq(X_qk1, s_v1, rcond=None)
                    if _r2(s_v1, X_qk1 @ wqk1) > _r2(s_v1, X_k1 @ wk1) + 0.04:
                        is_tq1_q_dep = True

            try_key_only = (
                qs_name == "one"
                or (Tq > 1 and var_over_q < 0.04 * max(var_over_k, 1e-12))
                or (Tq == 1 and not is_tq1_q_dep)
            )
            if try_key_only:
                # Use raw `S_grp` first for 1D key-only curves (avoids batch-varying `s_row_mu` noise on V-shaped `|x - mean(x)|`!)
                if lst.causal and Tq == T:
                    S_key_raw = (S_grp * valid_mask).sum(axis=1) / np.maximum(valid_mask.sum(axis=1), 1)
                    S_key_c = (S_c * valid_mask).sum(axis=1) / np.maximum(valid_mask.sum(axis=1), 1)
                else:
                    S_key_raw = S_grp.mean(axis=1)
                    S_key_c = S_c.mean(axis=1)
                min_ko_r2 = 0.85 if (Tq == 1 and qs_name != "one") else 0.0
                S_key = S_key_raw
                res_1d = _analyze_1d_curve(ks_sym_tr, S_key_raw, ks_ex, ks.kind, ks.domain)
                if res_1d is None or res_1d[1] < min_ko_r2:
                    res_1d_c = _analyze_1d_curve(ks_sym_tr, S_key_c, ks_ex, ks.kind, ks.domain)
                    if res_1d_c is not None and (res_1d is None or res_1d_c[1] > res_1d[1]):
                        res_1d = res_1d_c
                        S_key = S_key_c
                if res_1d is not None and res_1d[1] >= min_ko_r2:
                    f_expr, _r2v, fk = res_1d
                    if f_expr == ks_ex or f_expr == ks_name:
                        sgn = _corr(ks_sym_tr, S_key)
                        fac = ["at", "j", ks_ex] if sgn >= 0 else ["-", ["at", "j", ks_ex]]
                        is_b = (fk == "bool")
                    else:
                        ind = _eval_simple_1d_pred(f_expr, ks_sym_tr)
                        sgn = _corr(ind, S_key)
                        f_at = ["at", "j", f_expr]
                        if fk == "bool":
                            fac = f_at if sgn >= 0 else ["not", f_at]
                            is_b = True
                        else:
                            fac = f_at if sgn >= 0 else ["-", f_at]
                            is_b = False
                    factors.append((fac, S_grp, dyn, is_b))
                    used_k.add(ks_name)
                    continue
                if ks.kind == "real":
                    c_lin = _corr(ks_sym_tr, S_key_c)
                    # Any strictly monotone `SiLU(w*x)` preserves `argmax`/`argmin` identically!
                    s_key_m = np.where(valid_mask[:, 0, :] if Tq == 1 else np.ones_like(S_key_c, dtype=bool), S_key_c, -1e9)
                    argm_s = np.argmax(s_key_m, axis=-1)
                    argm_hi = float((argm_s == np.argmax(ks_sym_tr, axis=-1)).mean())
                    argm_lo = float((argm_s == np.argmin(ks_sym_tr, axis=-1)).mean())
                    if c_lin * c_lin > 0.72 or (max(argm_hi, argm_lo) >= 0.88 and abs(c_lin) >= 0.50):
                        pos_sgn = (argm_hi >= argm_lo) if max(argm_hi, argm_lo) >= 0.88 else (c_lin >= 0)
                        fac = ["at", "j", ks_ex] if pos_sgn else ["-", ["at", "j", ks_ex]]
                        factors.append((fac, S_grp, dyn, False))
                        used_k.add(ks_name)
                        continue
                if qs_name == "one":
                    unfactored_groups.append((dyn, f"unfactored key-only score ({ks_name})"))
                    continue

            qs = all_streams[qs_name]
            qs_ex = _stream_expr_of(qs_name)
            u_vals = qs.sym[:vs, -1:] if Tq == 1 else qs.sym[:vs]
            v_vals = ks_sym_tr

            # 2. Discrete x Discrete (small table OR LM-safe observed-pair equality!)
            #    Also test secondary attributed key/query stream (e.g. `position_of`: k reads both `pos` and `in`!)
            if qs.kind in ("int", "bool") and ks.kind in ("int", "bool"):
                cand_pairs: list[tuple[str, str]] = [(qs_name, ks_name)]
                sec_k = [
                    nm_s for j_k in kj_list for nm_s, sh_s in k_attr_raw.get(j_k, ())
                    if nm_s != ks_name and nm_s in all_streams and not all_streams[nm_s].is_hole and sh_s >= 0.10
                ]
                sec_q = [
                    nm_s for i_q in qi_list for nm_s, sh_s in q_attr_raw.get(i_q, ())
                    if nm_s != qs_name and nm_s in all_streams and not all_streams[nm_s].is_hole and sh_s >= 0.10
                ]
                for sk_n in dict.fromkeys(sec_k):
                    if all_streams[sk_n].kind in ("int", "bool"):
                        cand_pairs.append((qs_name, sk_n))
                for sq_n in dict.fromkeys(sec_q):
                    if all_streams[sq_n].kind in ("int", "bool"):
                        cand_pairs.append((sq_n, ks_name))

                matched_disc = False
                for cq_n, ck_n in cand_pairs:
                    cqs, cks = all_streams[cq_n], all_streams[ck_n]
                    cqs_ex, cks_ex = _stream_expr_of(cq_n), _stream_expr_of(ck_n)
                    cu_vals = cqs.sym[:vs, -1:] if Tq == 1 else cqs.sym[:vs]
                    cv_vals = cks.sym[:vs]
                    if (
                        cqs.domain is not None and cks.domain is not None
                        and cqs.domain <= cfg.max_discrete_table and cks.domain <= cfg.max_discrete_table
                    ):
                        U_d, V_d = cqs.domain, cks.domain
                        M = np.zeros((U_d, V_d), dtype=np.float64)
                        C_tab = np.zeros((U_d, V_d), dtype=np.int64)
                        ui = np.clip(np.rint(cu_vals).astype(np.int64), 0, U_d - 1)
                        vi = np.clip(np.rint(cv_vals).astype(np.int64), 0, V_d - 1)
                        ui_b = np.broadcast_to(ui[:, :, None], (B_tr, Tq, T))
                        vi_b = np.broadcast_to(vi[:, None, :], (B_tr, Tq, T))
                        vm_tab = valid_mask
                        if cqs.is_none is not None:
                            q_nm = cqs.is_none[:vs, -1:] if Tq == 1 else cqs.is_none[:vs]
                            vm_tab = vm_tab & (~q_nm[:, :, None])
                        if cks.is_none is not None:
                            vm_tab = vm_tab & (~cks.is_none[:vs, None, :])
                        np.add.at(M, (ui_b[vm_tab], vi_b[vm_tab]), S_c[vm_tab])
                        np.add.at(C_tab, (ui_b[vm_tab], vi_b[vm_tab]), 1)
                        M = np.divide(M, np.maximum(C_tab, 1))
                        fac_res = _factor_discrete_score_table(
                            M, C_tab, cqs_ex, cks_ex, cqs.is_pos, cks.is_pos, lst.n,
                            u_kind=cqs.kind, v_kind=cks.kind,
                        )
                        if fac_res is not None:
                            factors.append((fac_res[0], S_grp, dyn, fac_res[2]))
                            used_q.add(cq_n)
                            used_k.add(ck_n)
                            matched_disc = True
                            break
                    else:
                        eq_mask = (np.rint(cu_vals[:, :, None]) == np.rint(cv_vals[:, None, :])) & valid_mask
                        neq_mask = (~eq_mask) & valid_mask
                        if eq_mask.sum() >= 5 and neq_mask.sum() >= 10:
                            r2_eq = _corr(eq_mask[valid_mask].astype(np.float64), S_c[valid_mask]) ** 2
                            diff_m = float(S_c[eq_mask].mean() - S_c[neq_mask].mean())
                            if r2_eq > 0.70 or abs(diff_m) > 0.45 * dyn:
                                op = "=" if diff_m >= 0 else "<>"
                                factors.append(([op, cqs_ex, ["at", "j", cks_ex]], S_grp, dyn, True))
                                used_q.add(cq_n)
                                used_k.add(ck_n)
                                matched_disc = True
                                break
                if matched_disc:
                    continue

            # 3. Continuous x Continuous bilinear surface on row-centered `S_c`: width-free v4 `=~` / `<~` / `<`!
            if qs.kind == "real" and ks.kind == "real":
                diff = v_vals[:, None, :] - u_vals[:, :, None]
                df, sf_v = diff[valid_mask], S_c[valid_mask]
                df_std = max(float(np.std(df)), 1e-4)
                c_lin = _corr(df, sf_v)
                best_eq_c, best_eq_r2 = 0.0, 0.0
                for tau in (0.2, 0.5, 1.0, 2.0):
                    g_k = np.exp(-0.5 * ((df / (tau * df_std)) ** 2))
                    ce = _corr(g_k, sf_v)
                    if ce * ce > best_eq_r2:
                        best_eq_c, best_eq_r2 = ce, ce * ce
                c_lap = _corr(-np.abs(df), sf_v)
                if c_lap * c_lap > best_eq_r2:
                    best_eq_c, best_eq_r2 = c_lap, c_lap * c_lap
                best_mon_c, best_mon_r2, is_step = c_lin, c_lin * c_lin, False
                for tau in (0.15, 0.4, 1.0):
                    tm = np.tanh(df / (tau * df_std))
                    cm = _corr(tm, sf_v)
                    if cm * cm > best_mon_r2:
                        best_mon_c, best_mon_r2, is_step = cm, cm * cm, (tau <= 0.2)
                c_gt0 = _corr((df > 0.0).astype(np.float64), sf_v)
                if c_gt0 * c_gt0 > best_mon_r2:
                    best_mon_c, best_mon_r2, is_step = c_gt0, c_gt0 * c_gt0, True

                if best_eq_r2 > 0.60 and best_eq_r2 >= best_mon_r2:
                    fac_e: Any = ["=~", qs_ex, ["at", "j", ks_ex]]
                    if best_eq_c < 0:
                        fac_e = ["-", 1.0, fac_e]
                    factors.append((fac_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue
                if best_mon_r2 > 0.65:
                    op_m = "<" if (is_step and best_mon_r2 > 0.80) else "<~"
                    fac_m: Any = (
                        [op_m, qs_ex, ["at", "j", ks_ex]]
                        if best_mon_c > 0
                        else [op_m, ["at", "j", ks_ex], qs_ex]
                    )
                    factors.append((fac_m, S_grp, dyn, op_m == "<"))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue
                prod_qk = (u_vals[:, :, None] * v_vals[:, None, :])[valid_mask]
                c_pr = _corr(prod_qk, sf_v)
                if c_pr * c_pr > 0.72:
                    pr_e: Any = ["*", qs_ex, ["at", "j", ks_ex]]
                    if c_pr < 0:
                        pr_e = ["-", pr_e]
                    factors.append((pr_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue

            # 4. Mixed `int` (especially `pos_clock`) x `real` (or `real` x `int`):
            #    rank-to-position matching (`argsort`), bilinear `pos * x`, & causal window-argmax!
            if (qs.kind == "int" and ks.kind == "real") or (qs.kind == "real" and ks.kind == "int"):
                sf_v = S_c[valid_mask]
                matched_mixed = False
                # 4a. Rank-to-position matching: `qs` (`pos`) matches `(at j (rank ks))`!
                if qs.kind == "int" and ks.kind == "real" and Tq == T and not lst.causal:
                    rk_lt = (v_vals[:, None, :] < v_vals[:, :, None]).sum(axis=-1).astype(np.float64)
                    rk_gt = (v_vals[:, None, :] > v_vals[:, :, None]).sum(axis=-1).astype(np.float64)
                    for rk_arr, rk_ex in ((rk_lt, ["rank", ks_ex]), (rk_gt, ["rank", ["-", ks_ex]])):
                        eq_rk = (np.rint(u_vals[:, :, None]) == rk_arr[:, None, :]) & valid_mask
                        neq_rk = (~eq_rk) & valid_mask
                        if eq_rk.sum() >= 5 and neq_rk.sum() >= 10:
                            r2_rk = _corr(eq_rk[valid_mask].astype(np.float64), sf_v) ** 2
                            argm_rk = np.argmax(np.where(valid_mask, S_c, -1e9), axis=-1)
                            rk_at_argm = np.take_along_axis(rk_arr, argm_rk, axis=-1)
                            acc_rk = float((rk_at_argm == np.rint(u_vals)).mean())
                            if r2_rk > 0.72 or acc_rk >= 0.90:
                                factors.append((["=", qs_ex, ["at", "j", rk_ex]], S_grp, dyn, True))
                                used_q.add(qs_name)
                                used_k.add(ks_name)
                                matched_mixed = True
                                break
                    if matched_mixed:
                        continue
                # 4b. Causal positional window + value extremum `(if (between? (- cp w-1) (at j cp) cp) (at j ks) -inf)`!
                if qs.kind == "int" and qs.is_pos_clock and ks.kind == "real" and lst.causal and Tq == T:
                    p_q = np.arange(T)[None, :, None]
                    p_k = np.arange(T)[None, None, :]
                    for w_win in range(2, T):
                        in_w = (p_k >= (p_q - (w_win - 1))) & (p_k <= p_q)
                        if float((A_h * in_w).sum(axis=-1).mean()) >= 0.92:
                            w_mask = np.broadcast_to(in_w, S_c.shape)
                            kv_b = np.broadcast_to(v_vals[:, None, :], S_c.shape)
                            c_wk = _corr(kv_b[w_mask], S_c[w_mask])
                            if c_wk * c_wk > 0.78:
                                val_k = ["at", "j", ks_ex] if c_wk >= 0 else ["-", ["at", "j", ks_ex]]
                                w_cond = ["between?", ["-", qs_ex, w_win - 1], ["at", "j", qs_ex], qs_ex]
                                factors.append((["if", w_cond, val_k, float("-inf")], S_grp, dyn, False))
                                used_q.add(qs_name)
                                used_k.add(ks_name)
                                matched_mixed = True
                                break
                    if matched_mixed:
                        continue
                # 4c. Bilinear product `(* qs (at j ks))`
                prod_m = (u_vals[:, :, None] * v_vals[:, None, :])[valid_mask]
                c_pm = _corr(prod_m, sf_v)
                if c_pm * c_pm > 0.80:
                    pm_e: Any = ["*", ["real", qs_ex] if qs.kind == "int" else qs_ex, ["at", "j", ["real", ks_ex] if ks.kind == "int" else ks_ex]]
                    if c_pm < 0:
                        pm_e = ["-", pm_e]
                    factors.append((pm_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue

            unfactored_groups.append((dyn, f"unfactored bilinear score ({qs_name}, {ks_name})"))

    if not factors:
        if l >= 1:
            comp_ki = decompile_composite.lift_composite_btga_kernel(
                lst, l, h, A_h, valid_mask, ledger, vs, qk_units, qk_dof, _KernelInfo,
            )
            if comp_ki is not None:
                return comp_ki
        note_uf = max(unfactored_groups, key=lambda t: t[0])[1] if unfactored_groups else "non-uniform head with no factored score groups"
        return _KernelInfo(
            expr=_hole_expr(_real_in_names(set(q_attr.values()) | set(k_attr.values())), "real"),
            score_expr=None, kind="hole",
            q_streams=_real_in_names(set(q_attr.values())),
            k_streams=_real_in_names(set(k_attr.values())),
            units=qk_units, bank_dof=qk_dof, is_hole=True,
            notes=note_uf,
        )

    if unfactored_groups:
        # Allow minor tie-breaker/nuisance groups (e.g. single `pos` tie-breaker channel `K6` in `position_of`!)
        # ONLY if the factored groups already dominate dynamics OR reproduce `A_h` accurately (`TV <= 0.14`)!
        S_fact = sum(f[1] for f in factors)
        sf_m = np.where(valid_mask, S_fact, -1e9)
        sf_m = sf_m - sf_m.max(axis=-1, keepdims=True)
        ex_f = np.where(valid_mask, np.exp(sf_m), 0.0)
        A_fact = ex_f / np.maximum(ex_f.sum(axis=-1, keepdims=True), 1e-12)
        tv_fact = float(0.5 * np.abs(A_h - A_fact).sum(axis=-1).mean())
        max_uf_dyn, note_uf = max(unfactored_groups, key=lambda t: t[0])
        max_f_dyn = max(f[2] for f in factors)
        if tv_fact > 0.14 and max_uf_dyn >= 0.30 * max_f_dyn:
            if l >= 1:
                comp_ki = decompile_composite.lift_composite_btga_kernel(
                    lst, l, h, A_h, valid_mask, ledger, vs, qk_units, qk_dof, _KernelInfo,
                )
                if comp_ki is not None:
                    return comp_ki
            return _KernelInfo(
                expr=_hole_expr(_real_in_names(set(q_attr.values()) | set(k_attr.values())), "real"),
                score_expr=None, kind="hole",
                q_streams=_real_in_names(set(q_attr.values())),
                k_streams=_real_in_names(set(k_attr.values())),
                units=qk_units, bank_dof=qk_dof, is_hole=True,
                notes=note_uf,
            )

    factors.sort(key=lambda t: -t[2])
    is_bool_sc = False
    if len(factors) == 1:
        sc_expr, _, _, is_bool_sc = factors[0]
        # Detect positional decay `(* (- lam) (- pos (at j pos)))` -> soft `attend~`
        if (
            isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "*"
            and isinstance(sc_expr[2], list) and sc_expr[2][:1] == ["-"]
        ):
            return _KernelInfo(
                expr=sc_expr, score_expr=sc_expr, kind="ema~", soft=True,
                q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
                units=qk_units, bank_dof=qk_dof, is_bool_score=False,
            )
    elif len(factors) == 2:
        (f1, _s1, d1, b1), (f2, _s2, d2, b2) = factors
        if b1 and d1 > 1.5 * d2:
            sc_expr = ["if", f1, (["if", f2, 0, float("-inf")] if b2 else f2), float("-inf")]
            is_bool_sc = False
        elif b1 and b2:
            sc_expr = ["and", f1, f2]
            is_bool_sc = True
        else:
            f1_num = ["if", f1, 1.0, 0.0] if b1 else f1
            f2_num = ["if", f2, 1.0, 0.0] if b2 else f2
            sc_expr = ["+", ["*", 100.0, f1_num], f2_num] if d1 > 1.8 * d2 else ["+", f1_num, f2_num]
            is_bool_sc = False
    else:
        acc_e: Any = None
        for idx_f, (f_i, _si, _di, bi) in enumerate(reversed(factors)):
            fn = ["if", f_i, 1.0, 0.0] if bi else f_i
            if acc_e is None:
                acc_e = fn
            else:
                acc_e = ["if", f_i, acc_e, float("-inf")] if bi else ["+", ["*", 100.0, fn], acc_e]
        sc_expr = acc_e
        is_bool_sc = False

    S_raw = sum(f[1] for f in factors)
    S_masked_hi = np.where(valid_mask, S_raw, -1e9)
    s_max = S_masked_hi.max(axis=-1, keepdims=True)
    is_top = valid_mask & (S_raw >= (s_max - 0.15))
    is_masked_filter = is_bool_sc or (
        isinstance(sc_expr, list) and len(sc_expr) == 4 and sc_expr[0] == "if" and shrdlu._is_neg_inf(sc_expr[3])
    )
    if is_masked_filter:
        # For boolean filter / conditional `-inf` kernels (e.g. `position_of`, `prev-same`, `induction`, `kv_overflow`),
        # queries with NO matching key have flat scores (mapping to `'none`); evaluate sharpness on queries with a peak!
        S_masked_lo = np.where(valid_mask, S_raw, 1e9)
        s_span_q = s_max - S_masked_lo.min(axis=-1, keepdims=True)
        has_pk = s_span_q[..., 0] > max(1.0, 0.25 * float(np.quantile(s_span_q, 0.95)))
        if has_pk.any():
            top_mass = float((A_h * is_top).sum(axis=-1)[has_pk].mean())
        else:
            top_mass = float((A_h * is_top).sum(axis=-1).mean())
    else:
        top_mass = float((A_h * is_top).sum(axis=-1).mean())

    anti = False
    if isinstance(sc_expr, list) and sc_expr[0] == "-" and len(sc_expr) == 2:
        neg_masked = np.where(valid_mask, -S_raw, -1e9)
        s_inner_max = neg_masked.max(axis=-1, keepdims=True)
        is_inner_max = valid_mask & ((-S_raw) >= (s_inner_max - 0.15))
        inner_max_mass = float((A_h * is_inner_max).sum(axis=-1).mean())
        eff_keys = float(np.exp(-np.sum(np.where(valid_mask, A_h * np.log(np.clip(A_h, 1e-12, 1.0)), 0.0), axis=-1)).mean())
        if inner_max_mass < 0.06 and eff_keys > 1.6:
            anti = True
            sc_expr = sc_expr[1]

    if anti:
        temp_est = 1.0
        prefer_hard = top_mass < 0.55
        if (
            isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "at"
            and isinstance(sc_expr[2], str) and sc_expr[2] in ledger
        ):
            kv = ledger[sc_expr[2]].sym[:vs]
            logA = np.log(np.clip(A_h, 1e-12, 1.0))
            cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
            mu_l = np.where(valid_mask, logA, 0.0).sum(axis=-1, keepdims=True) / cnt
            d_logA = np.where(valid_mask, logA - mu_l, 0.0)
            kv_b = np.broadcast_to(-kv[:, None, :], d_logA.shape)
            mu_k = np.where(valid_mask, kv_b, 0.0).sum(axis=-1, keepdims=True) / cnt
            dkv = np.where(valid_mask, kv_b - mu_k, 0.0)
            denom = float(np.sum(dkv * dkv))
            if denom > 1e-8:
                slope = float(np.sum(d_logA * dkv) / denom)
                if slope > 0.05:
                    temp_est = _round_clean(1.0 / slope)
                    sc_soft = np.where(valid_mask, kv_b / float(temp_est), -1e9)
                    sc_soft = sc_soft - sc_soft.max(axis=-1, keepdims=True)
                    ex_s = np.where(valid_mask, np.exp(sc_soft), 0.0)
                    A_soft = ex_s / np.maximum(ex_s.sum(axis=-1, keepdims=True), 1e-12)
                    tv_soft = float(0.5 * np.abs(A_h - A_soft).sum(axis=-1).mean())
                    kv_pos = np.where(valid_mask, -kv_b, -1e9)
                    kv_max = kv_pos.max(axis=-1, keepdims=True)
                    non_max = valid_mask & (kv_pos < kv_max - 1e-9)
                    nm_cnt = non_max.sum(axis=-1, keepdims=True)
                    A_hard = np.where(nm_cnt > 0, non_max / np.maximum(nm_cnt, 1), valid_mask / cnt)
                    tv_hard = float(0.5 * np.abs(A_h - A_hard).sum(axis=-1).mean())
                    prefer_hard = tv_hard < tv_soft
        if prefer_hard:
            return _KernelInfo(
                expr=sc_expr, score_expr=sc_expr, kind="anti", anti=True, soft=False,
                q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
                units=qk_units, bank_dof=qk_dof, is_bool_score=False,
            )
        return _KernelInfo(
            expr=sc_expr, score_expr=sc_expr, kind="anti~", anti=True, soft=True, temp=float(temp_est),
            q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
            units=qk_units, bank_dof=qk_dof, is_bool_score=False,
        )

    if top_mass >= 0.84:
        eff_sc = ["if", sc_expr, 0, float("-inf")] if is_bool_sc else sc_expr
        return _KernelInfo(
            expr=eff_sc, score_expr=eff_sc, kind="attend", anti=False, soft=False,
            q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
            units=qk_units, bank_dof=qk_dof, is_bool_score=is_bool_sc or is_masked_filter,
        )
    # Before downgrading an `l >= 1` head to soft `attend~`, check if L0->L1 composite kernel
    # (e.g. `prev-same`, `induction`, `kv-lookup`, `nearest_smaller`, `window_argmax`) explains `A_h` cleanly!
    if l >= 1:
        comp_ki_soft = decompile_composite.lift_composite_btga_kernel(
            lst, l, h, A_h, valid_mask, ledger, vs, qk_units, qk_dof, _KernelInfo,
        )
        if comp_ki_soft is not None and not comp_ki_soft.soft:
            return comp_ki_soft
    eff_sc_soft = ["if", sc_expr, 1.0, 0.0] if is_bool_sc else sc_expr
    return _KernelInfo(
        expr=eff_sc_soft, score_expr=eff_sc_soft, kind="attend~", anti=False, soft=True,
        q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
        units=qk_units, bank_dof=qk_dof, is_bool_score=is_bool_sc,
    )


def _lift_btga_ov_groups(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    head_kernels: dict[int, _KernelInfo],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
    x_tr: torch.Tensor | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Stage 3c: Group active bTGA OV units across & inside heads on train split `[:vs]` (v4 ASTs)."""
    H, D, d = ly.heads, ly.head_dim, lst.d
    o_all = layer_cache["o"][:vs].detach().cpu().numpy().astype(np.float64)
    ov_all = layer_cache["ov"][:vs].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq = o_all.shape[0], o_all.shape[1]

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}
    ejected: list[tuple[int, int]] = []

    def _build_attend_expr(ki: _KernelInfo, val_expr: Any, val_kind: str, default_expr: Any | None = None) -> tuple[Any, str]:
        """Build canonical v4 `(attend (j) ...)` / `(attend~ (j) ...)` from `_KernelInfo`."""
        at_val = ["at", "j", val_expr]
        if ki.kind == "uniform":
            if val_kind == "bool":
                return (["frac", val_expr], "real")
            return (["mean", val_expr], "vec" if val_kind == "vec" else "real")
        if ki.kind == "anti":
            # Hard anti-pointer on outlier: `(argmax-of s val)` when attending away from max!
            return (["attend", ["j"], ki.score_expr, at_val], val_kind)
        if ki.kind == "anti~":
            # Soft anti-pointer: `attend~` with negated temperature-scaled score
            sc_neg = ["-", ki.score_expr]
            sc_t = sc_neg if abs(ki.temp - 1.0) < 0.15 else ["/", sc_neg, _round_clean(ki.temp)]
            if val_expr == "pos" or (isinstance(val_expr, str) and val_expr in ledger and ledger[val_expr].is_pos):
                return (["attend~", ["j"], sc_t, ["*", ["one-hot", at_val, "n"], -1.0]], "vec")
            v_r = at_val if val_kind in ("real", "vec") else ["real", at_val]
            return (["attend~", ["j"], sc_t, v_r], "vec" if val_kind == "vec" else "real")
        if ki.soft or ki.kind in ("attend~", "ema~"):
            v_r = at_val if val_kind in ("real", "vec") else ["real", at_val]
            ex: list[Any] = ["attend~", ["j"], ki.score_expr, v_r]
            if default_expr is not None:
                ex.append(default_expr)
            return (ex, "vec" if val_kind == "vec" else "real")
        ex = ["attend", ["j"], ki.score_expr, at_val]
        if default_expr is not None:
            ex.append(default_expr)
        return (ex, val_kind)

    by_kernel: dict[str, list[tuple[int, int, _KernelInfo]]] = {}
    for h in range(H):
        ki = head_kernels.get(h)
        if ki is None:
            continue
        for c in range(D):
            if np.linalg.norm(ly.ov[h, c, 2]) <= cfg.active_eps:
                continue
            oc = o_all[:, :, h, c]
            act_c = ov_all[:, :, h * D + c]
            if float(np.var(oc)) < 0.02 * max(float(np.var(act_c)), 1e-10):
                ejected.append((h, c))
                continue
            k_sig = f"{ki.kind}:{shrdlu.format_expr(ki.expr)}:{ki.temp}"
            by_kernel.setdefault(k_sig, []).append((h, c, ki))

    banks: list[dict[str, Any]] = []
    bindings_ov = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
    can_cur_pos_ov = (lst.arch != "btga") or lst.pos_embed
    pos_clock_ov = next((nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole), None)
    T_ov_len = int(nr_total.shape[1])

    def _try_composite_ov_value(ki_c: _KernelInfo, ulist_c: list[tuple[int, int]]) -> dict[str, Any] | None:
        """Lever 2: Derive value stream for an `l >= 1` composite/uniform bTGA bank reading L0 holes."""
        if l < 1 or B_tr < 2 or x_tr is None or not ulist_c:
            return None
        u_flat_c = [h_c * D + c_c for h_c, c_c in ulist_c]
        Wo_c = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in ulist_c], axis=0)
        delta_c = ov_all[:, :, u_flat_c] @ Wo_c  # [vs, Tq, d]
        half_c = max(1, B_tr // 2)
        cands_v: list[tuple[Any, str, int | None, bool, str]] = []
        if ki_c.kind == "uniform":
            if "in" in ledger and not ledger["in"].is_hole and ledger["in"].domain is not None and ledger["in"].domain <= cfg.max_discrete_table:
                cands_v.append((["hist", "in"], "vec", ledger["in"].domain, False, "composite L1 uniform hist"))
                if can_cur_pos_ov:
                    cands_v.append((["count-of", "in"], "int", T_ov_len + 1, False, "composite L1 uniform count-of"))
            if "x" in ledger and not ledger["x"].is_hole:
                cands_v.append((["mean", "x"], "real", None, False, "composite L1 uniform mean(x)"))
        else:
            def_c = "'none" if (ki_c.kind == "attend" and ki_c.is_bool_score) else None
            if "x" in ledger and not ledger["x"].is_hole:
                ex_x, k_x = _build_attend_expr(ki_c, "x", "real")
                cands_v.append((ex_x, k_x, None, False, f"composite L{l} attend(x)"))
            if "in" in ledger and not ledger["in"].is_hole:
                in_dom_c = ledger["in"].domain
                ex_i, k_i = _build_attend_expr(ki_c, "in", "int", default_expr=def_c)
                cands_v.append((ex_i, k_i, in_dom_c if k_i == "int" else None, False, f"composite L{l} attend(in)"))
                # Partitioned KV value offset derived directly from kernel's `>= K_kv` condition
                if k_i == "int" and in_dom_c is not None and isinstance(ki_c.score_expr, list):
                    sc_str_kv = shrdlu.format_expr(ki_c.score_expr)
                    if "(>= in " in sc_str_kv:
                        try:
                            k_tok_s = sc_str_kv.split("(>= in ", 1)[1].split(")", 1)[0].strip()
                            K_kv = int(k_tok_s)
                        except ValueError:
                            K_kv = 0
                        if 0 < K_kv < in_dom_c and (in_dom_c - K_kv) <= lst.out:
                            ex_i_nodef, _ = _build_attend_expr(ki_c, "in", "int", default_expr=None)
                            cands_v.append((["-", ex_i_nodef, K_kv], "int", in_dom_c - K_kv, False, f"composite L{l} attend(in)-{K_kv}"))
                if ki_c.is_bool_score and ((not lst.causal) or can_cur_pos_ov):
                    cands_v.append((["count-of", "in"], "int", T_ov_len + 1, False, f"composite L{l} count-of(in)"))
                    cands_v.append((["-", ["count-of", "in"], 1], "int", T_ov_len, False, f"composite L{l} count-prev(in)"))
            p_ex_c: Any = pos_clock_ov if pos_clock_ov is not None else (["cur-pos"] if can_cur_pos_ov else None)
            if p_ex_c is not None:
                ex_p, k_p = _build_attend_expr(ki_c, p_ex_c, "int", default_expr=def_c)
                cands_v.append((ex_p, k_p, T_ov_len if k_p == "int" else None, True, f"composite L{l} attend(pos)"))

        best_cv: tuple[float, dict[str, Any]] | None = None
        for ex_cv, k_cv, dom_cv, isp_cv, nt_cv in cands_v:
            sv_cv = _eval_expr_on_env(lst, ex_cv, x_tr, bindings_ov)
            if sv_cv is None:
                continue
            sym_cv = sv_cv.data.detach().cpu().numpy().astype(np.float64)
            none_cv = sv_cv.is_none.detach().cpu().numpy() if sv_cv.is_none is not None else None
            if Tq == 1 and sym_cv.shape[1] > 1:
                sym_cv = sym_cv[:, -1:]
                if none_cv is not None:
                    none_cv = none_cv[:, -1:]
            feats_cv = _features_from_sym(sym_cv, k_cv, dom_cv, none_cv, max_one_hot=cfg.max_discrete_table)
            fdim_cv = feats_cv.shape[-1]
            yh_cv, _ = _fit_linear_proj(
                feats_cv[:half_c].reshape(-1, fdim_cv),
                delta_c[:half_c].reshape(-1, d),
                feats_cv[half_c:].reshape(-1, fdim_cv),
            )
            r2_cv = _r2_multi(delta_c[half_c:].reshape(-1, d), yh_cv)
            wu_r2_cv = (
                _corr(sym_cv, (delta_c @ lst.reads.astype(np.float64).T)[..., 0]) ** 2
                if (lst.out == 1 and sym_cv.ndim == 2)
                else 0.0
            )
            sc_cv = max(r2_cv, wu_r2_cv if wu_r2_cv >= 0.85 else 0.0)
            if (r2_cv >= 0.72 or wu_r2_cv >= 0.85) and (best_cv is None or sc_cv > best_cv[0]):
                best_cv = (sc_cv, {
                    "kind": k_cv, "domain": dom_cv, "expr": ex_cv,
                    "ov_units": ulist_c, "kernel": ki_c,
                    "is_pos": isp_cv, "is_pos_clock": False,
                    "is_composite": True,
                    "note": f"{nt_cv} (r2={r2_cv:.2f})",
                })
        return None if best_cv is None else best_cv[1]

    for _k_sig, items in by_kernel.items():
        ki = items[0][2]
        is_comp_ki = ki.notes.startswith("composite")
        if ki.is_hole:
            hole_u_ki = [(h, c) for h, c, _ in items]
            if l == lst.n_layers - 1 and l >= 1 and hole_u_ki:
                u_flat_kh = [h_c * D + c_c for h_c, c_c in hole_u_ki]
                Wo_kh = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in hole_u_ki], axis=0)
                delta_kh = ov_all[:, :, u_flat_kh] @ Wo_kh
                comp_kh = decompile_composite.lift_composite_mlp_bank(
                    lst, delta_kh, lst.reads.astype(np.float64), ledger, vs, cfg.max_discrete_table,
                )
                if comp_kh is not None:
                    ex_kh, k_kh, dom_kh, nt_kh = comp_kh
                    banks.append({
                        "kind": k_kh, "domain": dom_kh, "expr": ex_kh,
                        "ov_units": hole_u_ki, "kernel": ki,
                        "is_composite": True,
                        "note": nt_kh.replace("composite L1", f"composite L{l} attn"),
                    })
                    continue
            banks.append({
                "kind": "hole",
                "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                "ov_units": hole_u_ki,
                "kernel": ki,
                "note": ki.notes,
            })
            continue

        # Lever 2 shortcut: for an `l >= 1` composite kernel, lift the whole kernel's OV bank
        # directly against clean non-hole value streams!
        if is_comp_ki:
            all_u_comp = [(h, c) for h, c, _ in items]
            cv_bk = _try_composite_ov_value(ki, all_u_comp)
            if cv_bk is not None:
                banks.append(cv_bk)
                continue
        n_banks_before = len(banks)

        open_units: list[tuple[int, int, str, list[str]]] = []
        gated_units: list[tuple[int, int, str, str, np.ndarray]] = []
        unattr_units: list[tuple[int, int]] = []

        for h, c, _ in items:
            g_pre = nr_q @ ly.ov[h, c, 0].astype(np.float64)
            g_act = 1.0 / (1.0 + np.exp(-np.clip(g_pre, -40.0, 40.0)))
            v_at = _attribute_unit_read(
                f"L{l} OV {h}.{c}", ("v",), ly.ov[h, c, 1], nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
            )
            v_names = [s for s, _ in v_at]
            v_name = v_names[0] if v_names else "one"
            if float(np.mean(g_act)) >= 0.45 and (float(np.std(g_act)) < 0.08 or float(np.quantile(g_act, 0.05)) >= 0.35):
                if v_name == "one":
                    unattr_units.append((h, c))
                else:
                    open_units.append((h, c, v_name, v_names))
            else:
                g_at = _attribute_unit_read(
                    f"L{l} OV {h}.{c}", ("gate",), ly.ov[h, c, 0], nr_q_map, nr_q,
                    in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                )
                g_name = g_at[0][0] if g_at else "one"
                if g_name == "one" or v_name == "one":
                    unattr_units.append((h, c))
                else:
                    gated_units.append((h, c, g_name, v_name, g_act))

        if unattr_units:
            banks.append({
                "kind": "hole",
                "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                "ov_units": unattr_units,
                "kernel": ki,
                "note": "unattributed OV units",
            })

        # --- 1. Open-gated units ---
        by_v: dict[str, list[tuple[int, int]]] = {}
        counts_v: dict[str, int] = {}
        for _, _, vn, _ in open_units:
            counts_v[vn] = counts_v.get(vn, 0) + 1
        maj_v = max(counts_v, key=counts_v.get) if counts_v else "one"
        for h, c, vn, vns in open_units:
            eff_v = maj_v if (vn != maj_v and maj_v in vns and counts_v.get(maj_v, 0) >= 2) else vn
            by_v.setdefault(eff_v, []).append((h, c))

        for vn, ulist in by_v.items():
            vs_s = ledger[vn]
            if vs_s.is_hole:
                cv_bk = _try_composite_ov_value(ki, ulist) if (l >= 1 and (is_comp_ki or ki.kind == "uniform")) else None
                if cv_bk is not None:
                    banks.append(cv_bk)
                    continue
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams + [vn])), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"open OV reading hole ({vn})",
                })
                continue
            Wo_bank = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
            svs = np.linalg.svd(Wo_bank, compute_uv=False)
            eff_rank = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            if ki.kind == "uniform" and vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                if eff_rank >= 2:
                    banks.append({
                        "kind": "vec", "domain": vs_s.domain,
                        "expr": ["hist", vn],
                        "ov_units": ulist, "kernel": ki, "note": "btga uniform vec hist",
                    })
                    continue

            # OV Fourier `(cos, sin)` quadrature detection for `(% (+ a b) p)` (strictly `T == 2, Tq == 1` & `cur-pos` legal!)
            T_ov = int(nr_total.shape[1])
            can_cur_pos = (lst.arch != "btga") or lst.pos_embed
            if (
                can_cur_pos and eff_rank >= 2 and vs_s.kind == "int" and vs_s.domain is not None
                and 3 <= vs_s.domain <= cfg.max_discrete_table and lst.out == vs_s.domain
                and T_ov == 2 and Tq == 1 and vs_s.sym.shape[1] == 2
            ):
                p = vs_s.domain
                u_flat_q = [h * D + c for h, c in ulist]
                delta_q = ov_all[:, :, u_flat_q] @ Wo_bank
                v0 = np.clip(np.rint(vs_s.sym[:vs, 0]).astype(np.int64), 0, p - 1)
                v1 = np.clip(np.rint(vs_s.sym[:vs, 1]).astype(np.int64), 0, p - 1)
                s_idx_q = (v0 + v1) % p
                half = max(1, B_tr // 2)
                dq_tgt = delta_q[:, 0]
                mu_q = np.zeros((p, d), dtype=np.float64)
                for kp in range(p):
                    mk = s_idx_q[:half] == kp
                    if mk.any():
                        mu_q[kp] = dq_tgt[:half][mk].mean(axis=0)
                fft_pw_q = np.sum(np.abs(np.fft.rfft(mu_q, axis=0)) ** 2, axis=-1)
                n_fq = max(1, min(3, len(fft_pw_q) - 1))
                top_kq = [int(k) + 1 for k in np.argsort(-fft_pw_q[1:])[:n_fq]]
                ang_s = (2.0 * math.pi / p) * s_idx_q
                B_q = np.stack([fn(k_f * ang_s) for k_f in top_kq for fn in (np.cos, np.sin)], axis=1)
                yh_q, _ = _fit_linear_proj(B_q[:half], dq_tgt[:half], B_q[half:])
                if _r2_multi(dq_tgt[half:], yh_q) > 0.85:
                    banks.append({
                        "kind": "int", "domain": p,
                        "expr": ["%", ["+", ["gather", vn, 0], vn], p],
                        "ov_units": ulist, "kernel": ki, "note": f"btga OV Fourier quadrature Z_{p}",
                    })
                    continue

            if eff_rank == 1 and vs_s.kind in ("int", "real"):
                h0, c0 = max(ulist, key=lambda hc: float(np.linalg.norm(ly.ov[hc[0], hc[1], 2])))
                v_proj = nr_total @ ly.ov[h0, c0, 1].astype(np.float64)
                res_v = _analyze_1d_curve(vs_s.sym[:vs], v_proj, vn, vs_s.kind, vs_s.domain)
                if res_v is not None and res_v[0] != vn:
                    ex_a, k_a = _build_attend_expr(ki, res_v[0], res_v[2])
                    banks.append({
                        "kind": k_a,
                        "domain": None if k_a == "real" else (2 if k_a == "bool" else vs_s.domain),
                        "expr": ex_a,
                        "ov_units": ulist, "kernel": ki, "note": "btga scalar predicate attend",
                    })
                    continue

            # Destructive write check `(- vn (attend ...))`
            u_flat = [h * D + c for h, c in ulist]
            delta_b = ov_all[:, :, u_flat] @ Wo_bank
            vn_delta = vs_s.delta[:vs, -1:] if (Tq == 1 and vs_s.delta.shape[1] > 1) else vs_s.delta[:vs]
            if _corr(delta_b, -vn_delta) > 0.65 and ki.kind in ("uniform", "attend~", "ema~"):
                ex_a, _ = _build_attend_expr(ki, vn, vs_s.kind)
                banks.append({
                    "kind": "real" if ki.kind in ("uniform", "attend~", "ema~") else vs_s.kind,
                    "domain": None if ki.kind in ("uniform", "attend~", "ema~") else vs_s.domain,
                    "expr": ["-", vn, ex_a],
                    "ov_units": ulist, "kernel": ki, "note": "btga destructive write",
                })
                continue

            # Default `'none` ONLY when a hard boolean filter can actually miss (not total `gather` on `domain <= T`!)
            is_total_gather = False
            if (
                ki.kind == "attend" and ki.is_bool_score and isinstance(ki.score_expr, list)
                and len(ki.score_expr) == 4 and ki.score_expr[0] == "if"
                and isinstance(ki.score_expr[1], list) and ki.score_expr[1][:1] == ["="]
                and not lst.causal and len(ki.k_streams) == 1 and ki.k_streams[0] in ledger
                and ledger[ki.k_streams[0]].is_pos_clock
                and len(ki.q_streams) == 1 and ki.q_streams[0] in ledger
            ):
                qst_g = ledger[ki.q_streams[0]]
                if qst_g.domain is not None and qst_g.domain <= int(nr_total.shape[1]) and (qst_g.is_none is None or not bool(qst_g.is_none.any())):
                    is_total_gather = True
            def_ex = "'none" if (ki.kind == "attend" and ki.is_bool_score and vs_s.kind == "int" and not is_total_gather) else None
            ex_a, k_a = _build_attend_expr(ki, vn, vs_s.kind, default_expr=def_ex)
            dom_a = (int(nr_total.shape[1]) if (ki.kind == "anti~" and vs_s.is_pos) else (vs_s.domain if k_a == vs_s.kind else None))
            banks.append({
                "kind": k_a, "domain": dom_a,
                "expr": ex_a,
                "ov_units": ulist, "kernel": ki,
                "is_pos": (vs_s.is_pos and k_a == "int"),
                "is_pos_clock": False,
                "note": f"btga open attend ({ki.kind})",
            })

        # --- 2. Gated units ---
        by_gv: dict[tuple[str, str], list[tuple[int, int, np.ndarray]]] = {}
        for h, c, gn, vn, ga in gated_units:
            by_gv.setdefault((gn, vn), []).append((h, c, ga))

        for (gn, vn), gulist in by_gv.items():
            gs, vs_s = ledger[gn], ledger[vn]
            ulist = [(h, c) for h, c, _ in gulist]

            # Never try to build expressions referencing hole streams (prevents `kl=99.0` dead patches!)
            if gs.is_hole or vs_s.is_hole:
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted({gn, vn}), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"gated OV reading hole ({gn}, {vn})",
                })
                continue

            # 2a. Disjoint discrete partition gate OR whole-bank linear-bridge -> v4 `(count-of gn)`!
            can_cur_pos_g = (lst.arch != "btga") or lst.pos_embed
            if ((not lst.causal) or can_cur_pos_g) and gs.kind == "int" and gs.domain is not None and gn == vn and len(gulist) >= 2 and gs.domain <= 32 and ki.kind == "uniform":
                g_stack = np.stack([ga for _, _, ga in gulist], axis=-1)
                gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
                gi = np.clip(np.rint(gs_q).astype(np.int64), 0, gs.domain - 1)
                peaks = [
                    int(np.argmax([float(g_stack[gi == k, u].mean()) if (gi == k).any() else -1.0 for k in range(gs.domain)]))
                    for u in range(len(gulist))
                ]
                g_sum = g_stack.sum(axis=-1)
                is_partition = len(set(peaks)) >= 2 and float(np.std(g_sum)) < 0.35 and float(np.mean(g_sum)) > 0.5
                if not is_partition and len(set(peaks)) >= 2:
                    # Also check whole-bank held-out linear bridge from `(count-of gn)` directly!
                    u_flat_c = [h * D + c for h, c in ulist]
                    Wo_c = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                    delta_c = ov_all[:, :, u_flat_c] @ Wo_c
                    gv_c = gs.sym[:vs]
                    T_c = gv_c.shape[1]
                    eq_c = (np.rint(gv_c[:, :, None]) == np.rint(gv_c[:, None, :]))
                    if lst.causal:
                        eq_c = eq_c & np.tril(np.ones((T_c, T_c), dtype=bool))[None]
                    cnt_c = eq_c.sum(axis=-1).astype(np.float64)
                    if Tq == 1:
                        cnt_c = cnt_c[:, -1:]
                    cnt_oh = np.eye(T_c + 1, dtype=np.float64)[np.clip(np.rint(cnt_c).astype(np.int64), 0, T_c)]
                    half = max(1, B_tr // 2)
                    Yh_c, _ = _fit_linear_proj(
                        cnt_oh[:half].reshape(-1, T_c + 1), delta_c[:half].reshape(-1, d),
                        cnt_oh[half:].reshape(-1, T_c + 1),
                    )
                    if _r2_multi(delta_c[half:].reshape(-1, d), Yh_c) >= 0.85:
                        is_partition = True
                if is_partition:
                    banks.append({
                        "kind": "int", "domain": lst.n + 1,
                        "expr": ["count-of", gn],
                        "ov_units": ulist, "kernel": ki, "note": "btga disjoint count-of",
                    })
                    continue

            # 2a(ii). `pos`-gated bidirectional uniform histogram bank -> v4 `cumsum` sort!
            T_ov_g = int(nr_total.shape[1])
            can_cur_pos_g = (lst.arch != "btga") or lst.pos_embed
            if (
                not lst.causal and gs.is_pos_clock and vs_s.kind == "int" and vs_s.domain is not None
                and vs_s.domain <= cfg.max_discrete_table and ki.kind == "uniform" and len(gulist) >= 2
                and T_ov_g == lst.n
            ):
                u_flat_s = [h * D + c for h, c in ulist]
                Wo_s = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_s = ov_all[:, :, u_flat_s] @ Wo_s
                half = max(1, B_tr // 2)
                vi_s = np.clip(np.rint(vs_s.sym[:vs]).astype(np.int64), 0, vs_s.domain - 1)
                oh_s = np.eye(vs_s.domain, dtype=np.float64)[vi_s]
                hist_s = oh_s.mean(axis=1, keepdims=True)  # [B_tr, 1, V]
                cdf_s = np.cumsum(hist_s, axis=-1) * float(T_ov_g)
                pq_s = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
                sort_p = np.argmax(pq_s[..., None] < cdf_s - 1e-6, axis=-1)
                sort_p = np.where(~(pq_s[..., None] < cdf_s - 1e-6).any(axis=-1), vs_s.domain - 1, sort_p)
                sort_oh = np.eye(vs_s.domain, dtype=np.float64)[sort_p]
                Yh_so, _ = _fit_linear_proj(
                    sort_oh[:half].reshape(-1, vs_s.domain), delta_s[:half].reshape(-1, d),
                    sort_oh[half:].reshape(-1, vs_s.domain),
                )
                if _r2_multi(delta_s[half:].reshape(-1, d), Yh_so) >= 0.85:
                    clauses = [
                        [["<", gn, ["*", ["ref", "_cdf", k], "n"]], k]
                        for k in range(vs_s.domain - 1)
                    ]
                    clauses.append(["else", vs_s.domain - 1])
                    banks.append({
                        "kind": "int", "domain": vs_s.domain,
                        "expr": ["let", [["_cdf", ["cumsum", ["hist", vn]]]], ["cond", *clauses]],
                        "ov_units": ulist, "kernel": ki, "note": "btga pos-gated cumsum sort",
                    })
                    continue

            # 2a(iii). Gated OV Fourier quadrature `sigmoid(W_g(in_cur)) * W_v(in_other)` -> `(% (+ (gather in 0) in) p)`!
            if (
                can_cur_pos_g and gn == vn and vs_s.kind == "int" and vs_s.domain is not None
                and 3 <= vs_s.domain <= cfg.max_discrete_table and lst.out == vs_s.domain
                and T_ov_g == 2 and Tq == 1 and vs_s.sym.shape[1] == 2 and len(gulist) >= 2
            ):
                p = vs_s.domain
                u_flat_fq = [h * D + c for h, c in ulist]
                Wo_fq = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_fq = ov_all[:, :, u_flat_fq] @ Wo_fq
                v0 = np.clip(np.rint(vs_s.sym[:vs, 0]).astype(np.int64), 0, p - 1)
                v1 = np.clip(np.rint(vs_s.sym[:vs, 1]).astype(np.int64), 0, p - 1)
                s_idx_fq = (v0 + v1) % p
                half = max(1, B_tr // 2)
                dq_tgt = delta_fq[:, 0]
                mu_fq = np.zeros((p, d), dtype=np.float64)
                for kp in range(p):
                    mk = s_idx_fq[:half] == kp
                    if mk.any():
                        mu_fq[kp] = dq_tgt[:half][mk].mean(axis=0)
                fft_pw = np.sum(np.abs(np.fft.rfft(mu_fq, axis=0)) ** 2, axis=-1)
                n_f = max(1, min(3, len(fft_pw) - 1))
                top_ks = [int(k) + 1 for k in np.argsort(-fft_pw[1:])[:n_f]]
                ang_s = (2.0 * math.pi / p) * s_idx_fq
                B_fq = np.stack([fn(k_f * ang_s) for k_f in top_ks for fn in (np.cos, np.sin)], axis=1)
                yh_fq, _ = _fit_linear_proj(B_fq[:half], dq_tgt[:half], B_fq[half:])
                if _r2_multi(dq_tgt[half:], yh_fq) > 0.80:
                    banks.append({
                        "kind": "int", "domain": p,
                        "expr": ["%", ["+", ["gather", vn, 0], vn], p],
                        "ov_units": ulist, "kernel": ki, "note": f"btga gated OV Fourier quadrature Z_{p}",
                    })
                    continue

            # 2b. Staggered continuous `x`-gate -> v4 `(rank gn)` (strictly `j <= i` when `lst.causal`!)
            if gs.kind == "real" and len(gulist) >= 3:
                u_flat = [h * D + c for h, c in ulist]
                Wo_b = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_b = ov_all[:, :, u_flat] @ Wo_b
                flat_d = delta_b.reshape(-1, d)
                _, _, Vt = np.linalg.svd(flat_d - flat_d.mean(0), full_matrices=False)
                pc1 = (flat_d @ Vt[0]).reshape(B_tr, Tq)
                gv = gs.sym[:vs]  # [B_tr, T]
                T_g = gv.shape[1]
                if lst.causal:
                    tril_g = np.tril(np.ones((T_g, T_g), dtype=bool))[None]
                    rk_lt = ((gv[:, None, :] < gv[:, :, None]) & tril_g).sum(axis=-1).astype(np.float64)
                    rk_gt = ((gv[:, None, :] > gv[:, :, None]) & tril_g).sum(axis=-1).astype(np.float64)
                else:
                    rk_lt = (gv[:, None, :] < gv[:, :, None]).sum(axis=-1).astype(np.float64)
                    rk_gt = (gv[:, None, :] > gv[:, :, None]).sum(axis=-1).astype(np.float64)
                if Tq == 1:
                    rk_lt, rk_gt = rk_lt[:, -1:], rk_gt[:, -1:]
                r2_lt, r2_gt = _corr(pc1, rk_lt) ** 2, _corr(pc1, rk_gt) ** 2
                best_rk_r2 = max(r2_lt, r2_gt)
                best_rk_ex: Any = ["rank", gn] if r2_lt >= r2_gt else ["rank", ["-", gn]]
                if best_rk_r2 <= 0.85 and T_g <= cfg.max_discrete_table:
                    half = max(1, B_tr // 2)
                    for rk_arr, rk_cand_ex in ((rk_lt, ["rank", gn]), (rk_gt, ["rank", ["-", gn]])):
                        rk_oh = np.eye(T_g, dtype=np.float64)[np.clip(np.rint(rk_arr).astype(np.int64), 0, T_g - 1)]
                        Yh_rk, _ = _fit_linear_proj(
                            rk_oh[:half].reshape(-1, T_g), delta_b[:half].reshape(-1, d),
                            rk_oh[half:].reshape(-1, T_g),
                        )
                        r2_oh = _r2_multi(delta_b[half:].reshape(-1, d), Yh_rk)
                        if r2_oh > best_rk_r2:
                            best_rk_r2, best_rk_ex = r2_oh, rk_cand_ex
                if best_rk_r2 > 0.80:
                    banks.append({
                        "kind": "int", "domain": T_g,
                        "expr": best_rk_ex,
                        "ov_units": ulist, "kernel": ki, "note": "btga staggered rank",
                    })
                    continue

            # 2c. Cluster gated units by gate activation correlation (v4: always `(if pred expr 0)`, never `(at pred expr)`!)
            g_vecs = np.stack([ga.reshape(-1) for _, _, ga in gulist], axis=0)
            g_clusters = _cluster_by_write_dir(g_vecs - g_vecs.mean(axis=-1, keepdims=True), cos_thresh=0.80)
            gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
            for cl in g_clusters:
                sub_u = [ulist[idx] for idx in cl]
                g0 = gulist[cl[0]][2]
                g_pred = _analyze_1d_curve(gs_q, g0, gn, gs.kind, gs.domain)
                # Inspect `W_v` projection for discrete `uniform` heads so we emit `(frac (= vn c))` instead of bogus `(mean (real vn))`!
                v_ex_use: Any = vn
                v_k_use: str = vs_s.kind
                if ki.kind == "uniform" and vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                    h_v0, c_v0 = max(sub_u, key=lambda hc: float(np.linalg.norm(ly.ov[hc[0], hc[1], 2])))
                    v_proj_c = nr_total @ ly.ov[h_v0, c_v0, 1].astype(np.float64)
                    res_vc = _analyze_1d_curve(vs_s.sym[:vs], v_proj_c, vn, vs_s.kind, vs_s.domain)
                    if res_vc is not None and res_vc[0] != vn:
                        v_ex_use, v_k_use = res_vc[0], res_vc[2]
                ex_inner, k_inner = _build_attend_expr(ki, v_ex_use, v_k_use)
                if g_pred is not None and g_pred[2] == "bool":
                    zero_lit: Any = 0.0 if k_inner == "real" else 0
                    ex = ["if", g_pred[0], ex_inner, zero_lit]
                    banks.append({
                        "kind": k_inner, "domain": vs_s.domain if k_inner == vs_s.kind else None,
                        "expr": ex,
                        "ov_units": sub_u, "kernel": ki, "note": "btga if-gated attend",
                    })
                elif gs.kind == "real" and k_inner == "real":
                    banks.append({
                        "kind": "real", "domain": None, "expr": ["*", gn, ex_inner],
                        "ov_units": sub_u, "kernel": ki, "note": "btga bilinear product",
                    })
                else:
                    # Fallback: try un-gated `(attend kernel val)` (e.g. `rotate` / `hop2` with soft positive gate scaling!)
                    # `verify_bank_patch` strictly falsifies this if the gate actually mattered!
                    def_f = "'none" if (ki.kind == "attend" and ki.is_bool_score and v_k_use == "int") else None
                    ex_ug, k_ug = _build_attend_expr(ki, v_ex_use, v_k_use, default_expr=def_f)
                    dom_ug = vs_s.domain if k_ug == vs_s.kind else None
                    banks.append({
                        "kind": k_ug, "domain": dom_ug, "expr": ex_ug,
                        "ov_units": sub_u, "kernel": ki,
                        "is_pos": (vs_s.is_pos and k_ug == "int"),
                        "is_pos_clock": False,
                        "note": f"btga softly-gated attend ({ki.kind})",
                    })

        # Lever 2 pooled fallback: for an `l >= 1` non-hole kernel, if per-(g,v) lifting
        # fragmented hole-reading OV units into holes, pool them and test `_try_composite_ov_value`!
        if l >= 1:
            hole_idxs = [
                idx_b for idx_b in range(n_banks_before, len(banks))
                if banks[idx_b].get("kind") == "hole"
            ]
            if hole_idxs:
                pooled_u = [hc for idx_b in hole_idxs for hc in banks[idx_b]["ov_units"]]
                cv_pool = _try_composite_ov_value(ki, pooled_u)
                if cv_pool is not None:
                    hole_set = set(hole_idxs)
                    banks = [bk for idx_b, bk in enumerate(banks) if idx_b not in hole_set]
                    banks.append(cv_pool)

    return banks, ejected
