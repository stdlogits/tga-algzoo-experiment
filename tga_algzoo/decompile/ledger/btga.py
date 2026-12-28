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
    _analyze_discrete_indicator,
    _attribute_unit_read,
    _cluster_by_write_dir,
    _collect_refs,
    _corr,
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
    shift_tables: list[tuple[Any, np.ndarray, np.ndarray]] | None = None,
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

    # 2. Bijective / permutation peak per row (full >= 90% OR crisp partial/masked >= 75%!)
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

        # 2b. Partial / masked bijective kernels (`>= 75%` of active rows have crisp peaks in row-local softmax scale,
        #     e.g. `4/5 = 0.80` on `longest_cycle` where readout row `n-1` is excluded!)
        min_part_rows = 3 if len(seen_rows) >= 4 else 2
        row_spans = [float(M[r, seen_cols].max() - M[r, seen_cols].min()) for r in seen_rows]

        def _is_crisp_row(mg: float, r_sp: float) -> bool:
            if mg > 0.25 * span:
                return True
            return r_sp > 0.05 and mg > 0.25 * r_sp and (mg >= 2.0 or mg > 0.12 * span)

        def _mask_for_rows(matched_rows: list[int]) -> Any:
            sr_list = [int(r) for r in seen_rows]
            m_sorted = sorted(int(r) for r in matched_rows)
            if m_sorted == list(range(len(m_sorted))):
                return ["<", u_name, len(m_sorted)]
            missing = [r for r in sr_list if r not in set(m_sorted)]
            if len(missing) == 1:
                return ["<>", u_name, missing[0]]
            return ["in?", u_name, ["vec", *m_sorted]]

        crisp_diag = [
            (int(r), mg) for r, pk, mg, rsp in zip(seen_rows, row_argmax, margins, row_spans)
            if int(pk) == int(r) and _is_crisp_row(mg, rsp)
        ]
        if len(crisp_diag) >= min_part_rows and len(crisp_diag) >= 0.75 * len(seen_rows):
            m_rows = [r for r, _ in crisp_diag]
            m_med = float(np.median([mg for _, mg in crisp_diag]))
            return (["and", _mask_for_rows(m_rows), ["=", u_name, at_v]], m_med, True)

        if u_is_pos and v_is_pos:
            crisp_rev = [
                (int(r), mg) for r, pk, mg, rsp in zip(seen_rows, row_argmax, margins, row_spans)
                if int(pk) == (n_seq - 1 - int(r)) and _is_crisp_row(mg, rsp)
            ]
            if len(crisp_rev) >= min_part_rows and len(crisp_rev) >= 0.75 * len(seen_rows):
                m_rows = [r for r, _ in crisp_rev]
                m_med = float(np.median([mg for _, mg in crisp_rev]))
                return (["and", _mask_for_rows(m_rows), ["=", ["-", ["-", "n", 1], u_name], at_v]], m_med, True)
            crisp_rots = [
                (int(r), (int(pk) - int(r)) % n_seq, mg)
                for r, pk, mg, rsp in zip(seen_rows, row_argmax, margins, row_spans)
                if _is_crisp_row(mg, rsp)
            ]
            if crisp_rots:
                rot_vals = [rv for _, rv, _ in crisp_rots if 0 < rv < n_seq]
                if rot_vals:
                    c_rot_p = max(set(rot_vals), key=rot_vals.count)
                    m_rot = [(r, mg) for r, rv, mg in crisp_rots if rv == c_rot_p]
                    if len(m_rot) >= min_part_rows and len(m_rot) >= 0.75 * len(seen_rows):
                        m_rows = [r for r, _ in m_rot]
                        m_med = float(np.median([mg for _, mg in m_rot]))
                        return (["and", _mask_for_rows(m_rows), ["=", ["%", ["+", u_name, c_rot_p], "n"], at_v]], m_med, True)

    # 2c. Data-dependent cyclic shift `(= (% (+ pos shift) n) (at j pos))` via upstream broadcast `shift_tables`!
    if u_is_pos and v_is_pos and shift_tables:
        for sh_expr, M3, C3 in shift_tables:
            S_dim = M3.shape[0]
            if S_dim < 2 or M3.shape[1] != U or M3.shape[2] != V:
                continue
            for sign_dir in (1, -1):
                good_shifts: list[int] = []
                active_shifts: list[int] = []
                sh_margins: list[float] = []
                for s_val in range(S_dim):
                    c_s = C3[s_val]
                    sr_s = np.where(c_s.sum(axis=1) > 0)[0]
                    sc_s = np.where(c_s.sum(axis=0) > 0)[0]
                    if len(sr_s) < 2 or len(sc_s) < 2:
                        continue
                    active_shifts.append(s_val)
                    ms_s = M3[s_val][np.ix_(sr_s, sc_s)]
                    sp_s = float(ms_s.max() - ms_s.min())
                    if sp_s < 0.05:
                        continue
                    hits_s = 0
                    mgs_s: list[float] = []
                    row_ratios_s: list[float] = []
                    for r_s in sr_s:
                        pk_s = int(sc_s[int(np.argmax(M3[s_val, r_s, sc_s]))])
                        tgt_s = (int(r_s) + sign_dir * s_val) % n_seq
                        if pk_s == tgt_s:
                            hits_s += 1
                            oth_s = [M3[s_val, r_s, c_i] for c_i in sc_s if c_i != pk_s]
                            mg_rs = float(M3[s_val, r_s, pk_s] - max(oth_s))
                            rsp_rs = float(M3[s_val, r_s, sc_s].max() - M3[s_val, r_s, sc_s].min())
                            mgs_s.append(mg_rs)
                            if rsp_rs > 0.05:
                                row_ratios_s.append(mg_rs / rsp_rs)
                    med_mg_s = float(np.median(mgs_s)) if mgs_s else 0.0
                    med_rr_s = float(np.median(row_ratios_s)) if row_ratios_s else 0.0
                    if hits_s >= 0.85 * len(sr_s) and (med_mg_s > 0.20 * sp_s or (med_rr_s > 0.22 and med_mg_s > 0.12 * sp_s)):
                        good_shifts.append(s_val)
                        sh_margins.append(med_mg_s)
                if len(active_shifts) >= 2 and len(good_shifts) >= max(2, int(math.ceil(0.75 * len(active_shifts)))):
                    idx_expr: Any = (
                        ["%", ["+", u_name, sh_expr], "n"]
                        if sign_dir == 1
                        else ["%", ["+", ["-", u_name, sh_expr], "n"], "n"]
                    )
                    eq_ex: Any = ["=", idx_expr, at_v]
                    if len(good_shifts) < len(active_shifts):
                        miss_sh = [sv for sv in active_shifts if sv not in set(good_shifts)]
                        if len(miss_sh) == 1:
                            eq_ex = ["and", ["<>", sh_expr, miss_sh[0]], eq_ex]
                        else:
                            eq_ex = ["and", ["in?", sh_expr, ["vec", *good_shifts]], eq_ex]
                    return (eq_ex, float(np.median(sh_margins)), True)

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
            raw_t = np.array([1.0 if pred_fn(r, c) else 0.0 for r, c in seen_pairs], dtype=np.float64)
            if raw_t.std() < 1e-6:
                return 0.0
            vals = np.array([M[r, c] for r, c in seen_pairs], dtype=np.float64)
            c_raw = _corr(raw_t, vals)
            best_c = (c_raw * c_raw) if c_raw > 0.0 else 0.0
            # `M` is built from row-centered `S_c`, so triangular masks `(j <= i)` have row-varying means;
            # also compare against row-centered `target` over observed columns of each row!
            row_sums: dict[int, float] = {}
            row_cnts: dict[int, int] = {}
            for (r, _c), tv in zip(seen_pairs, raw_t.tolist()):
                row_sums[r] = row_sums.get(r, 0.0) + tv
                row_cnts[r] = row_cnts.get(r, 0) + 1
            rc_t = np.array([tv - row_sums[r] / row_cnts[r] for (r, _c), tv in zip(seen_pairs, raw_t.tolist())], dtype=np.float64)
            if rc_t.std() >= 1e-6:
                c_rc = _corr(rc_t, vals)
                if c_rc > 0.0:
                    best_c = max(best_c, c_rc * c_rc)
            return best_c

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


def _try_anova_score_decomp(
    lst: asm.Listing,
    S_raw: np.ndarray,
    S_c: np.ndarray,
    valid_mask: np.ndarray,
    ledger: dict[str, LedgerStream],
    pos_clock_nm: str | None,
    vs: int,
    cfg: DecompileConfig,
) -> tuple[Any, bool, str | None, str, float, float, float] | None:
    """Exact zero-parameter ANOVA decomposition `S_c = S_pos(i, j) + S_key(j; v_j) + residual`.

    Returns `(score_expr, is_bool_pred, pos_stream_nm, key_stream_nm, r2_anova, r2_pos, r2_key_add)`
    when BOTH `S_pos` and `S_key` explain non-trivial variance (`>= 0.10` each) and additive
    `R²_anova >= 0.85` on valid unmasked entries.
    """
    B_tr, Tq, T = S_c.shape
    can_cur_pos = (lst.arch != "btga") or lst.pos_embed
    pos_ex: Any = pos_clock_nm if pos_clock_nm is not None else (["cur-pos"] if can_cur_pos else None)
    if pos_ex is None or B_tr < 4 or T < 2:
        return None

    var_tot = float(np.var(S_c[valid_mask]))
    if var_tot < 1e-8:
        return None

    v_cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
    S_pos = S_c.mean(axis=0, keepdims=True)  # [1, Tq, T], zeroed outside valid_mask
    res_pos = np.where(valid_mask, S_c - S_pos, 0.0)
    r2_pos = 1.0 - float(np.var(res_pos[valid_mask])) / (var_tot + 1e-12)
    if r2_pos < 0.10:
        return None

    # 1. Factor `S_pos(i, j)` into a clean positional predicate or score
    vm0 = valid_mask[0]
    M_p = S_pos[0]
    if not bool(vm0.any()):
        return None
    pos_vals_v = M_p[vm0]
    pos_span = float(pos_vals_v.max() - pos_vals_v.min())
    if pos_span < 0.05:
        return None

    pos_expr: Any = None
    pos_is_bool = False
    if Tq == T and Tq > 1:
        C_p = np.where(vm0, B_tr, 0).astype(np.int64)
        fac_p = _factor_discrete_score_table(
            M_p, C_p, pos_ex, pos_ex, True, True, T, u_kind="int", v_kind="int",
        )
        if fac_p is not None:
            pos_expr, _, pos_is_bool = fac_p
        else:
            # Check row-centered linear recency / earliest bias `(at j pos)` / `(- (at j pos))`
            j_grid = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (Tq, T))
            j_mu = np.where(vm0, j_grid, 0.0).sum(axis=-1, keepdims=True) / np.maximum(vm0.sum(axis=-1, keepdims=True), 1)
            j_rc = np.where(vm0, j_grid - j_mu, 0.0)
            c_j = _corr(j_rc[vm0], M_p[vm0])
            if c_j * c_j >= 0.85:
                pos_expr = ["at", "j", pos_ex] if c_j > 0.0 else ["-", ["at", "j", pos_ex]]
                pos_is_bool = False
    elif Tq == 1:
        p_idx = np.arange(T, dtype=np.float64)
        m_1d = M_p[0]
        res_p1 = _analyze_1d_curve(p_idx, m_1d, pos_ex, "int", T)
        if res_p1 is not None:
            fe_p, _, fk_p = res_p1
            if fe_p == pos_ex:
                c_p1 = _corr(p_idx, m_1d)
                pos_expr = ["at", "j", pos_ex] if c_p1 >= 0.0 else ["-", ["at", "j", pos_ex]]
                pos_is_bool = False
            else:
                ind_p1 = _eval_simple_1d_pred(fe_p, p_idx)
                c_p1 = _corr(ind_p1, m_1d)
                fe_at = ["at", "j", fe_p]
                if fk_p == "bool":
                    pos_expr = fe_at if c_p1 >= 0.0 else ["not", fe_at]
                    pos_is_bool = True
                else:
                    pos_expr = fe_at if c_p1 >= 0.0 else ["-", fe_at]
                    pos_is_bool = False
        else:
            c_j = _corr(p_idx, m_1d)
            if c_j * c_j >= 0.85:
                pos_expr = ["at", "j", pos_ex] if c_j > 0.0 else ["-", ["at", "j", pos_ex]]
                pos_is_bool = False
    if pos_expr is None:
        return None

    pos_mid = 0.5 * (float(pos_vals_v.max()) + float(pos_vals_v.min()))
    pos_mask_2d = M_p > pos_mid
    if pos_is_bool and Tq == T and Tq > 1 and isinstance(pos_expr, list) and len(pos_expr) == 3:
        p_q_g = np.arange(T)[:, None]
        p_k_g = np.arange(T)[None, :]
        op_pe = pos_expr[0]
        if op_pe == "<=":
            pos_mask_2d = p_k_g <= p_q_g
        elif op_pe == "<":
            pos_mask_2d = p_k_g < p_q_g
        elif op_pe == ">=":
            pos_mask_2d = p_k_g >= p_q_g
        elif op_pe == ">":
            pos_mask_2d = p_k_g > p_q_g
        elif op_pe == "=" and pos_expr[1] == pos_ex and pos_expr[2] == ["at", "j", pos_ex]:
            pos_mask_2d = p_k_g == p_q_g
        elif op_pe == "=" and pos_expr[1] == ["at", "j", pos_ex] and isinstance(pos_expr[2], int):
            pos_mask_2d = p_k_g == int(pos_expr[2])
        elif op_pe == "<>" and pos_expr[1] == pos_ex and pos_expr[2] == ["at", "j", pos_ex]:
            pos_mask_2d = p_k_g != p_q_g
    pos_mask_3d = np.broadcast_to(pos_mask_2d[None], (B_tr, Tq, T)) & valid_mask

    # Softmax distribution of `S_raw` for disambiguating hard AND-filter vs soft additive combination
    sr_m = np.where(valid_mask, S_raw, -1e9)
    sr_m = sr_m - sr_m.max(axis=-1, keepdims=True)
    ex_r = np.where(valid_mask, np.exp(sr_m), 0.0)
    A_grp = ex_r / np.maximum(ex_r.sum(axis=-1, keepdims=True), 1e-12)

    # 2. Test every discrete candidate key stream `k_s` (`in` or lifted `int`/`bool` with `domain <= max_discrete_table`)
    cand_k_streams = [
        (nm, st) for nm, st in ledger.items()
        if not st.is_hole and not st.is_feeder and nm not in ("one", pos_clock_nm)
        and st.kind in ("int", "bool") and not st.is_pos_clock
        and st.domain is not None and 2 <= st.domain <= cfg.max_discrete_table
        and st.sym.ndim == 2 and st.sym.shape[0] >= vs and st.sym.shape[1] == T
    ]
    cand_k_streams.sort(key=lambda kv: (0 if kv[0] == "in" else 1, kv[0]))

    best: tuple[float, Any, bool, str | None, str, float, float, float] | None = None
    for ks_nm, ks_st in cand_k_streams:
        V = int(ks_st.domain)
        vi = np.clip(np.rint(ks_st.sym[:vs]).astype(np.int64), 0, V - 1)
        vi_b = np.broadcast_to(vi[:, None, :], (B_tr, Tq, T))
        vm_k = valid_mask
        if ks_st.is_none is not None:
            vm_k = vm_k & (~ks_st.is_none[:vs, None, :])

        vi_valid = vi_b[vm_k].ravel()
        res_valid = res_pos[vm_k].ravel()
        counts_v = np.bincount(vi_valid, minlength=V)
        sums_v = np.bincount(vi_valid, weights=res_valid, minlength=V)
        seen_mask = counts_v >= 4
        kv_means = np.where(seen_mask, sums_v / np.maximum(counts_v, 1), 0.0)
        seen_v = np.flatnonzero(seen_mask).tolist()
        if len(seen_v) < 2:
            continue

        S_key = np.where(vm_k, kv_means[vi_b], 0.0)
        # Also evaluate row-centered `S_key_rc` since `S_c` lives in the row-centered subspace
        S_key_rc = np.where(valid_mask, S_key - np.where(valid_mask, S_key, 0.0).sum(axis=-1, keepdims=True) / v_cnt, 0.0)
        r2_raw = 1.0 - float(np.var((S_c - S_pos - S_key)[valid_mask])) / (var_tot + 1e-12)
        r2_rc = 1.0 - float(np.var((S_c - S_pos - S_key_rc)[valid_mask])) / (var_tot + 1e-12)
        r2_anova = max(r2_raw, r2_rc)
        r2_key_add = r2_anova - r2_pos
        if r2_anova < 0.85 or r2_key_add < 0.10:
            continue

        # 3. Factor `S_key` into a clean key-value predicate or linear score
        seen_arr = np.array(seen_v, dtype=np.int64)
        kv_vals = kv_means[seen_arr]
        key_span = float(kv_vals.max() - kv_vals.min())
        if key_span < 0.05:
            continue

        key_expr: Any = None
        key_is_bool = False
        hi_vs: list[int] = []
        if len(seen_v) == 2:
            v_hi = int(seen_v[int(np.argmax(kv_vals))])
            hi_vs = [v_hi]
            if ks_st.kind == "bool":
                key_expr = ["at", "j", ks_nm] if v_hi == 1 else ["not", ["at", "j", ks_nm]]
            else:
                key_expr = ["=", ["at", "j", ks_nm], v_hi]
            key_is_bool = True
        else:
            order_k = np.argsort(kv_vals)
            sv_sorted = kv_vals[order_k]
            gaps = np.diff(sv_sorted)
            g_idx = int(np.argmax(gaps))
            if float(gaps[g_idx]) >= 0.45 * key_span:
                thresh_k = 0.5 * (float(sv_sorted[g_idx]) + float(sv_sorted[g_idx + 1]))
                is_hi = kv_vals >= thresh_k
                if _corr(is_hi.astype(np.float64), kv_vals) ** 2 >= 0.85:
                    hi_vs = sorted(int(seen_v[idx_k]) for idx_k in range(len(seen_v)) if is_hi[idx_k])
                    lo_vs = sorted(int(seen_v[idx_k]) for idx_k in range(len(seen_v)) if not is_hi[idx_k])
                    if 1 <= len(hi_vs) < len(seen_v):
                        at_ks: Any = ["at", "j", ks_nm]
                        if len(hi_vs) == 1:
                            key_expr = ["=", at_ks, hi_vs[0]]
                            key_is_bool = True
                        elif len(lo_vs) == 1:
                            key_expr = ["<>", at_ks, lo_vs[0]]
                            key_is_bool = True
                        elif hi_vs == list(range(hi_vs[0], seen_v[-1] + 1)):
                            key_expr = [">=", at_ks, hi_vs[0]]
                            key_is_bool = True
                        elif hi_vs == list(range(seen_v[0], hi_vs[-1] + 1)):
                            key_expr = ["<=", at_ks, hi_vs[-1]]
                            key_is_bool = True
                        elif len(hi_vs) <= cfg.max_set_tokens:
                            key_expr = ["in?", at_ks, ["vec", *hi_vs]]
                            key_is_bool = True
            if key_expr is None:
                res_k1 = _analyze_1d_curve(seen_arr.astype(np.float64), kv_vals, ks_nm, ks_st.kind, ks_st.domain)
                if res_k1 is not None:
                    fe_k, _, fk_k = res_k1
                    if fe_k == ks_nm:
                        c_k1 = _corr(seen_arr.astype(np.float64), kv_vals)
                        key_expr = ["at", "j", ks_nm] if c_k1 >= 0.0 else ["-", ["at", "j", ks_nm]]
                        key_is_bool = False
                    else:
                        ind_k1 = _eval_simple_1d_pred(fe_k, seen_arr.astype(np.float64))
                        c_k1 = _corr(ind_k1, kv_vals)
                        fe_at_k = ["at", "j", fe_k]
                        if fk_k == "bool":
                            key_expr = fe_at_k if c_k1 >= 0.0 else ["not", fe_at_k]
                            key_is_bool = True
                            hi_vs = [int(seen_v[idx_k]) for idx_k in range(len(seen_v)) if (ind_k1[idx_k] > 0.5) == (c_k1 >= 0.0)]
                        else:
                            key_expr = fe_at_k if c_k1 >= 0.0 else ["-", fe_at_k]
                            key_is_bool = False
        if key_expr is None:
            continue

        key_mid = 0.5 * (float(kv_vals.max()) + float(kv_vals.min()))
        key_mask_3d = (
            np.isin(vi_b, hi_vs) & vm_k
            if hi_vs
            else ((S_key > key_mid) & vm_k)
        )

        # 4. Recombine `pos_expr` and `key_expr` cleanly
        comb_expr: Any
        comb_is_bool = False
        if pos_is_bool and key_is_bool:
            both_m = pos_mask_3d & key_mask_3d
            has_both = both_m.any(axis=-1)
            mass_both = float((A_grp * both_m).sum(axis=-1)[has_both].mean()) if has_both.any() else 0.0
            if mass_both >= 0.80:
                comb_expr = ["and", pos_expr, key_expr]
                comb_is_bool = True
            else:
                # Compare softmax TV of AND-filter vs additive `pos_m + key_m`
                pos_f = pos_mask_3d.astype(np.float64)
                key_f = key_mask_3d.astype(np.float64)
                both_f = both_m.astype(np.float64)
                add_f = pos_f + key_f
                best_tv_and, best_tv_add = 1.0, 1.0
                for tau_a in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                    for sc_f, is_and_c in ((both_f, True), (add_f, False)):
                        z_a = np.where(valid_mask, tau_a * sc_f, -1e9)
                        z_a = z_a - z_a.max(axis=-1, keepdims=True)
                        e_a = np.where(valid_mask, np.exp(z_a), 0.0)
                        A_a = e_a / np.maximum(e_a.sum(axis=-1, keepdims=True), 1e-12)
                        tv_a = float(0.5 * np.abs(A_grp - A_a).sum(axis=-1).mean())
                        if is_and_c and tv_a < best_tv_and:
                            best_tv_and = tv_a
                        elif (not is_and_c) and tv_a < best_tv_add:
                            best_tv_add = tv_a
                if best_tv_and <= best_tv_add + 0.03:
                    comb_expr = ["and", pos_expr, key_expr]
                    comb_is_bool = True
                else:
                    comb_expr = ["+", ["if", pos_expr, 1.0, 0.0], ["if", key_expr, 1.0, 0.0]]
                    comb_is_bool = False
        elif key_is_bool and not pos_is_bool:
            has_k = key_mask_3d.any(axis=-1)
            mass_k = float((A_grp * key_mask_3d).sum(axis=-1)[has_k].mean()) if has_k.any() else 0.0
            if mass_k >= 0.80 or key_span >= 1.5 * pos_span:
                comb_expr = ["if", key_expr, pos_expr, float("-inf")]
            else:
                comb_expr = ["+", pos_expr, ["if", key_expr, 1.0, 0.0]]
            comb_is_bool = False
        elif pos_is_bool and not key_is_bool:
            has_p = pos_mask_3d.any(axis=-1)
            mass_p = float((A_grp * pos_mask_3d).sum(axis=-1)[has_p].mean()) if has_p.any() else 0.0
            if mass_p >= 0.80 or pos_span >= 1.5 * key_span:
                comb_expr = ["if", pos_expr, key_expr, float("-inf")]
            else:
                comb_expr = ["+", ["if", pos_expr, 1.0, 0.0], key_expr]
            comb_is_bool = False
        else:
            comb_expr = ["+", pos_expr, key_expr]
            comb_is_bool = False

        if best is None or r2_anova > best[0]:
            best = (r2_anova, comb_expr, comb_is_bool, pos_clock_nm, ks_nm, r2_anova, r2_pos, r2_key_add)

    if best is None:
        return None
    return best[1], best[2], best[3], best[4], best[5], best[6], best[7]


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
                if qs_chk.is_hole:
                    is_tq1_q_dep = True
                elif qs_chk.kind in ("real", "int", "bool"):
                    q_v1 = np.broadcast_to(qs_chk.sym[:vs, -1:], (B_tr, T)).reshape(-1)
                    k_v1 = ks_sym_tr.reshape(-1)
                    s_v1 = S_c[:, 0, :].reshape(-1)
                    X_k1 = np.stack([k_v1, np.ones_like(k_v1)], axis=1)
                    X_qk1 = np.stack([k_v1, q_v1, k_v1 * q_v1, np.ones_like(k_v1)], axis=1)
                    wk1, *_ = np.linalg.lstsq(X_k1, s_v1, rcond=None)
                    wqk1, *_ = np.linalg.lstsq(X_qk1, s_v1, rcond=None)
                    if _r2(s_v1, X_qk1 @ wqk1) > _r2(s_v1, X_k1 @ wk1) + 0.04:
                        is_tq1_q_dep = True

            try_key_only = (not ks.is_hole) and (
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
            if qs.is_hole or ks.is_hole:
                unfactored_groups.append((dyn, f"unfactored bilinear score ({qs_name}, {ks_name})"))
                continue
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
                        # Build optional data-dependent cyclic-shift tables when `(pos, pos)` + upstream broadcast shift stream exists!
                        sh_tabs_arg: list[tuple[Any, np.ndarray, np.ndarray]] | None = None
                        if cqs.is_pos and cks.is_pos:
                            cand_sh_tabs: list[tuple[Any, np.ndarray, np.ndarray]] = []
                            for sh_nm, sh_st in ledger.items():
                                if (
                                    sh_st.is_hole or sh_st.is_feeder or sh_nm in ("one", cq_n, ck_n)
                                    or sh_st.kind != "int" or sh_st.is_pos_clock
                                    or sh_st.domain is None or not (2 <= sh_st.domain <= cfg.max_discrete_table)
                                    or sh_st.sym.ndim != 2 or sh_st.sym.shape[1] < 2
                                ):
                                    continue
                                sh_vals = sh_st.sym[:vs]
                                # Broadcast / constant-across-sequence stream (e.g. `(gather in 0)`)
                                if float(np.std(sh_vals, axis=1).mean()) > 0.05:
                                    continue
                                S_d = int(sh_st.domain)
                                shi = np.clip(np.rint(sh_vals[:, 0]).astype(np.int64), 0, S_d - 1)
                                shi_b = np.broadcast_to(shi[:, None, None], (B_tr, Tq, T))
                                M3 = np.zeros((S_d, U_d, V_d), dtype=np.float64)
                                C3 = np.zeros((S_d, U_d, V_d), dtype=np.int64)
                                np.add.at(M3, (shi_b[vm_tab], ui_b[vm_tab], vi_b[vm_tab]), S_c[vm_tab])
                                np.add.at(C3, (shi_b[vm_tab], ui_b[vm_tab], vi_b[vm_tab]), 1)
                                M3 = np.divide(M3, np.maximum(C3, 1))
                                cand_sh_tabs.append((sh_nm, M3, C3))
                            if cand_sh_tabs:
                                sh_tabs_arg = cand_sh_tabs
                        fac_res = _factor_discrete_score_table(
                            M, C_tab, cqs_ex, cks_ex, cqs.is_pos, cks.is_pos, lst.n,
                            u_kind=cqs.kind, v_kind=cks.kind, shift_tables=sh_tabs_arg,
                        )
                        if fac_res is not None:
                            # If `M[u, v]` explains `< 72%` of `S_c` variance (e.g. mixed `S_pos + S_key`),
                            # check exact zero-parameter ANOVA first so we don't drop the key filter!
                            if sh_tabs_arg is None and float(np.var(S_c[vm_tab])) > 1e-8:
                                r2_tab = 1.0 - float(np.var((S_c - M[ui_b, vi_b])[vm_tab])) / (float(np.var(S_c[vm_tab])) + 1e-12)
                                if r2_tab < 0.72:
                                    anova_t = _try_anova_score_decomp(lst, S_grp, S_c, valid_mask, ledger, pos_clock_nm, vs, cfg)
                                    if anova_t is not None:
                                        a_ex, a_is_b, a_pos_nm, a_ks_nm, _, _, _ = anova_t
                                        factors.append((a_ex, S_grp, dyn, a_is_b))
                                        if a_pos_nm is not None:
                                            used_q.add(a_pos_nm)
                                            used_k.add(a_pos_nm)
                                        used_k.add(a_ks_nm)
                                        matched_disc = True
                                        break
                            factors.append((fac_res[0], S_grp, dyn, fac_res[2]))
                            used_q.add(cq_n)
                            used_k.add(ck_n)
                            if sh_tabs_arg is not None:
                                r_sh: set[str] = set()
                                _collect_refs(fac_res[0], r_sh)
                                for rn_s in r_sh:
                                    if rn_s in ledger:
                                        used_q.add(rn_s)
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

                # Softmax-space (`A_grp` vs `softmax(tau * score)`) continuous kernel factoring:
                # eliminates distortion from irrelevant large negative tails (`-10` vs `-20`)!
                sg_m = np.where(valid_mask, S_grp, -1e9)
                sg_m = sg_m - sg_m.max(axis=-1, keepdims=True)
                ex_g = np.where(valid_mask, np.exp(sg_m), 0.0)
                A_grp = ex_g / np.maximum(ex_g.sum(axis=-1, keepdims=True), 1e-12)
                tv_unif_g = float(0.5 * np.abs(A_grp - A_unif).sum(axis=-1).mean())
                if tv_unif_g > 0.06:
                    diff_norm = diff / df_std
                    sm_cands: list[tuple[Any, np.ndarray, bool]] = [
                        (["=~", qs_ex, ["at", "j", ks_ex]], -np.abs(diff_norm), False),
                        (["=~", qs_ex, ["at", "j", ks_ex]], -0.5 * (diff_norm ** 2), False),
                        (["<~", qs_ex, ["at", "j", ks_ex]], diff_norm, False),
                        (["<~", ["at", "j", ks_ex], qs_ex], -diff_norm, False),
                        (["<", qs_ex, ["at", "j", ks_ex]], (diff > 0.0).astype(np.float64), True),
                        (["<", ["at", "j", ks_ex], qs_ex], (diff < 0.0).astype(np.float64), True),
                    ]
                    best_sm: tuple[float, Any, bool] | None = None
                    for cand_ex_sm, cand_sc_sm, is_b_sm in sm_cands:
                        for tau_sm in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                            z_sm = np.where(valid_mask, tau_sm * cand_sc_sm, -1e9)
                            z_sm = z_sm - z_sm.max(axis=-1, keepdims=True)
                            e_sm = np.where(valid_mask, np.exp(z_sm), 0.0)
                            A_sm = e_sm / np.maximum(e_sm.sum(axis=-1, keepdims=True), 1e-12)
                            tv_sm = float(0.5 * np.abs(A_grp - A_sm).sum(axis=-1).mean())
                            if best_sm is None or tv_sm < best_sm[0]:
                                best_sm = (tv_sm, cand_ex_sm, is_b_sm)
                    if best_sm is not None and best_sm[0] <= 0.16 and best_sm[0] <= 0.60 * tv_unif_g:
                        factors.append((best_sm[1], S_grp, dyn, best_sm[2]))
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
                # 4a-cont. Unified continuous-to-discrete matching: `(=~ (at j real_stream) int_or_pos_stream)`
                #          (supports direct, ±1 shifted, and `n`-scaled `frac`/rank streams for `kth_one`, `argsort`, `rank`!)
                real_is_k = (ks.kind == "real")
                real_v = v_vals if real_is_k else u_vals
                int_v = u_vals if real_is_k else v_vals
                real_ex = ks_ex if real_is_k else qs_ex
                int_ex = qs_ex if real_is_k else ks_ex

                def _make_eq_approx(r_e: Any, i_e: Any, *, _rk: bool = real_is_k) -> Any:
                    if _rk:
                        return ["=~", ["at", "j", r_e], i_e]
                    return ["=~", r_e, ["at", "j", i_e]]

                approx_cands: list[tuple[np.ndarray, Any, float]] = []
                # Unscaled direct and ±1 integer-shifted matches
                for sh_i in (0, 1, -1):
                    if real_is_k:
                        d_m = real_v[:, None, :] - (int_v[:, :, None] + float(sh_i))
                    else:
                        d_m = real_v[:, :, None] - (int_v[:, None, :] + float(sh_i))
                    i_e_sh: Any = int_ex if sh_i == 0 else (["+", int_ex, 1] if sh_i == 1 else ["-", int_ex, 1])
                    approx_cands.append((d_m, _make_eq_approx(real_ex, i_e_sh), 0.0 if sh_i == 0 else 0.015))
                # Length-scaled match `(* real_stream n)` when `real_stream` lives in `[0, 1]` and `int_stream` in `0..T`
                if float(np.quantile(real_v, 0.02)) >= -0.15 and float(np.quantile(real_v, 0.98)) <= 1.15 and float(int_v.max()) >= 1.5:
                    r_sc_v = real_v * float(T)
                    r_sc_e: Any = ["*", real_ex, "n"]
                    for sh_i in (0, 1):
                        if real_is_k:
                            d_m = r_sc_v[:, None, :] - (int_v[:, :, None] + float(sh_i))
                        else:
                            d_m = r_sc_v[:, :, None] - (int_v[:, None, :] + float(sh_i))
                        i_e_sh = int_ex if sh_i == 0 else ["+", int_ex, 1]
                        approx_cands.append((d_m, _make_eq_approx(r_sc_e, i_e_sh), 0.01 if sh_i == 0 else 0.02))

                sg_m_cd = np.where(valid_mask, S_grp, -1e9)
                sg_m_cd = sg_m_cd - sg_m_cd.max(axis=-1, keepdims=True)
                ex_g_cd = np.where(valid_mask, np.exp(sg_m_cd), 0.0)
                A_grp_cd = ex_g_cd / np.maximum(ex_g_cd.sum(axis=-1, keepdims=True), 1e-12)
                tv_unif_cd = float(0.5 * np.abs(A_grp_cd - A_unif).sum(axis=-1).mean())
                argm_cd = np.argmax(np.where(valid_mask, S_c, -1e9), axis=-1)

                best_cd: tuple[float, Any] | None = None
                for d_cand, fac_cand, pen_cd in approx_cands:
                    df_cd = d_cand[valid_mask]
                    df_std_cd = max(float(np.std(df_cd)), 1e-4)
                    # Check raw negative-distance & Gaussian correlation
                    best_r2_cd = 0.0
                    c_lap_cd = _corr(-np.abs(df_cd), sf_v)
                    if c_lap_cd > 0.0:
                        best_r2_cd = max(best_r2_cd, c_lap_cd * c_lap_cd)
                    for tau_cd in (0.25, 0.5, 1.0, 2.0):
                        gk_cd = np.exp(-0.5 * ((df_cd / (tau_cd * df_std_cd)) ** 2))
                        cg_cd = _corr(gk_cd, sf_v)
                        if cg_cd > 0.0:
                            best_r2_cd = max(best_r2_cd, cg_cd * cg_cd)
                    # Check softmax-space TV and near-match argmax accuracy
                    best_tv_cd = 1.0
                    if tv_unif_cd > 0.06:
                        d_norm_cd = -np.abs(d_cand) / df_std_cd
                        for tau_s in (1.0, 2.0, 4.0, 8.0, 16.0):
                            z_cd = np.where(valid_mask, tau_s * d_norm_cd, -1e9)
                            z_cd = z_cd - z_cd.max(axis=-1, keepdims=True)
                            e_cd = np.where(valid_mask, np.exp(z_cd), 0.0)
                            A_cd = e_cd / np.maximum(e_cd.sum(axis=-1, keepdims=True), 1e-12)
                            tv_c = float(0.5 * np.abs(A_grp_cd - A_cd).sum(axis=-1).mean())
                            if tv_c < best_tv_cd:
                                best_tv_cd = tv_c
                    abs_d_masked = np.where(valid_mask, np.abs(d_cand), 1e9)
                    min_d_row = abs_d_masked.min(axis=-1)
                    has_hit = min_d_row <= 0.55
                    acc_cd = 0.0
                    if int(has_hit.sum()) >= 10:
                        d_at_argm = np.take_along_axis(abs_d_masked, argm_cd[..., None], axis=-1)[..., 0]
                        acc_cd = float((d_at_argm[has_hit] <= (min_d_row[has_hit] + 0.15)).mean())
                    ok_cd = (
                        best_r2_cd > 0.62
                        or (tv_unif_cd > 0.06 and best_tv_cd <= 0.16 and best_tv_cd <= 0.60 * tv_unif_cd)
                        or (acc_cd >= 0.88 and best_r2_cd > 0.30)
                    )
                    if ok_cd:
                        sc_cd = max(best_r2_cd, 1.0 - best_tv_cd, acc_cd) - pen_cd
                        if best_cd is None or sc_cd > best_cd[0]:
                            best_cd = (sc_cd, fac_cand)
                if best_cd is not None:
                    factors.append((best_cd[1], S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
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

            # 5. Exact zero-parameter score-surface ANOVA (`S_c = S_pos(i, j) + S_key(j; v_j)`)
            anova_grp = _try_anova_score_decomp(lst, S_grp, S_c, valid_mask, ledger, pos_clock_nm, vs, cfg)
            if anova_grp is not None:
                a_ex, a_is_b, a_pos_nm, a_ks_nm, _, _, _ = anova_grp
                factors.append((a_ex, S_grp, dyn, a_is_b))
                if a_pos_nm is not None:
                    used_q.add(a_pos_nm)
                    used_k.add(a_pos_nm)
                used_k.add(a_ks_nm)
                continue

            unfactored_groups.append((dyn, f"unfactored bilinear score ({qs_name}, {ks_name})"))

    def _try_whole_head_anova() -> _KernelInfo | None:
        """Whole-head zero-parameter score-surface ANOVA fallback when per-group factoring fails."""
        B_act = B_h[np.ix_(active_q, active_k)]
        if credit_mask is not None:
            B_act = np.where(credit_mask[np.ix_(active_q, active_k)], B_act, 0.0)
        if B_act.size == 0 or float(np.max(np.abs(B_act))) <= cfg.active_eps:
            return None
        S_head = np.matmul(np.matmul(q_act[:, :, active_q], B_act), np.swapaxes(k_act[:, :, active_k], -1, -2)) * inv_sqrt_D
        v_cnt_h = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
        s_mu_h = np.where(valid_mask, S_head, 0.0).sum(axis=-1, keepdims=True) / v_cnt_h
        S_c_head = np.where(valid_mask, S_head - s_mu_h, 0.0)
        anova_h = _try_anova_score_decomp(lst, S_head, S_c_head, valid_mask, ledger, pos_clock_nm, vs, cfg)
        if anova_h is None:
            return None
        a_ex, a_is_b, a_pos_nm, a_ks_nm, r2_an, r2_p, r2_k = anova_h
        S_m_hi = np.where(valid_mask, S_head, -1e9)
        s_max_h = S_m_hi.max(axis=-1, keepdims=True)
        is_top_h = valid_mask & (S_head >= (s_max_h - 0.15))
        is_filt_h = a_is_b or (isinstance(a_ex, list) and len(a_ex) == 4 and a_ex[0] == "if" and shrdlu._is_neg_inf(a_ex[3]))
        if is_filt_h:
            S_m_lo = np.where(valid_mask, S_head, 1e9)
            s_sp_h = s_max_h - S_m_lo.min(axis=-1, keepdims=True)
            has_pk_h = s_sp_h[..., 0] > max(1.0, 0.25 * float(np.quantile(s_sp_h, 0.95)))
            tm_h = float((A_h * is_top_h).sum(axis=-1)[has_pk_h].mean()) if has_pk_h.any() else float((A_h * is_top_h).sum(axis=-1).mean())
        else:
            tm_h = float((A_h * is_top_h).sum(axis=-1).mean())
        q_st_l = [a_pos_nm] if a_pos_nm is not None else []
        k_st_l = sorted(set(([a_pos_nm] if a_pos_nm is not None else []) + [a_ks_nm]))
        note_an = f"anova pos+key ({a_ks_nm}, r2={r2_an:.2f}, pos={r2_p:.2f}, key={r2_k:.2f})"
        if tm_h >= 0.84:
            eff_sc_a = ["if", a_ex, 0, float("-inf")] if a_is_b else a_ex
            return _KernelInfo(
                expr=eff_sc_a, score_expr=eff_sc_a, kind="attend", anti=False, soft=False,
                q_streams=q_st_l, k_streams=k_st_l, units=qk_units, bank_dof=qk_dof,
                is_bool_score=a_is_b or is_filt_h, notes=note_an,
            )
        eff_sc_s = ["if", a_ex, 1.0, 0.0] if a_is_b else a_ex
        return _KernelInfo(
            expr=eff_sc_s, score_expr=eff_sc_s, kind="attend~", anti=False, soft=True,
            q_streams=q_st_l, k_streams=k_st_l, units=qk_units, bank_dof=qk_dof,
            is_bool_score=a_is_b, notes=note_an,
        )

    def _try_pointer_gather_kernel() -> _KernelInfo | None:
        """Multi-hop pointer-gather kernel detector for ANY lifted `int` pointer stream (including nullable) at `l >= 1`."""
        can_cp = (lst.arch != "btga") or lst.pos_embed
        pos_ex_p: Any = pos_clock_nm if pos_clock_nm is not None else (["cur-pos"] if can_cp else None)
        if pos_ex_p is None:
            return None
        argm_p = np.argmax(np.where(valid_mask, A_h, -1.0), axis=-1)
        best_ptr: tuple[float, str, _KernelInfo] | None = None
        for pnm, pst in ledger.items():
            if (
                pst.is_hole or pst.is_feeder or pnm in ("one", pos_clock_nm)
                or pst.kind != "int" or pst.is_pos_clock or pst.sym.ndim != 2
            ):
                continue
            if pst.domain is not None and pst.domain > max(T + 1, cfg.max_discrete_table):
                continue
            p_raw = pst.sym[:vs, -1:] if (Tq == 1 and pst.sym.shape[1] > 1) else pst.sym[:vs]
            if p_raw.shape != (B_tr, Tq):
                continue
            p_int = np.rint(p_raw).astype(np.int64)
            ok_p = (p_int >= 0) & (p_int < T)
            if pst.is_none is not None:
                pn_s = pst.is_none[:vs, -1:] if (Tq == 1 and pst.is_none.shape[1] > 1) else pst.is_none[:vs]
                ok_p = ok_p & (~pn_s)
            if lst.causal and Tq == T:
                ok_p = ok_p & (p_int <= np.arange(T)[None, :])
            if int(ok_p.sum()) < 10:
                continue
            acc_p = float((argm_p[ok_p] == p_int[ok_p]).mean())
            mass_p = float(np.take_along_axis(A_h, np.clip(p_int, 0, T - 1)[..., None], axis=-1)[..., 0][ok_p].mean())
            if acc_p >= 0.88 or mass_p >= 0.80:
                sc_ptr = ["if", ["=", pnm, ["at", "j", pos_ex_p]], 0, float("-inf")]
                ki_p = _KernelInfo(
                    expr=sc_ptr, score_expr=sc_ptr, kind="attend", soft=False,
                    q_streams=[pnm], k_streams=[pos_clock_nm] if pos_clock_nm else [],
                    units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                    notes=f"pointer-gather L{l} ({pnm}, acc={acc_p:.2f}, mass={mass_p:.2f})",
                )
                score_p = 0.5 * (acc_p + mass_p) + (0.02 if pnm != "in" else 0.0)
                if best_ptr is None or score_p > best_ptr[0]:
                    best_ptr = (score_p, pnm, ki_p)
        return None if best_ptr is None else best_ptr[2]

    if not factors:
        anova_ki = _try_whole_head_anova()
        if anova_ki is not None:
            return anova_ki
        if l >= 1:
            ptr_ki = _try_pointer_gather_kernel()
            if ptr_ki is not None:
                return ptr_ki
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
            anova_ki = _try_whole_head_anova()
            if anova_ki is not None:
                return anova_ki
            if l >= 1:
                ptr_ki = _try_pointer_gather_kernel()
                if ptr_ki is not None:
                    return ptr_ki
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
        # For continuous non-boolean kernels, detect near-tie softness and fit temperature `temp`
        # so `_lift_btga_ov_groups` can also evaluate soft `attend~` on continuous values!
        tie_temp = 1.0
        tie_note = ""
        if not (is_bool_sc or is_masked_filter) and top_mass < 0.96:
            soft_tie_frac = float((np.max(A_h, axis=-1) < 0.80).mean())
            if soft_tie_frac >= 0.08:
                logA_t = np.log(np.clip(A_h, 1e-9, 1.0))
                cnt_t = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
                d_la = np.where(valid_mask, logA_t - np.where(valid_mask, logA_t, 0.0).sum(axis=-1, keepdims=True) / cnt_t, 0.0)
                d_sr = np.where(valid_mask, S_raw - np.where(valid_mask, S_raw, 0.0).sum(axis=-1, keepdims=True) / cnt_t, 0.0)
                den_t = float(np.sum(d_sr * d_sr))
                if den_t > 1e-8:
                    sl_t = float(np.sum(d_la * d_sr) / den_t)
                    if sl_t > 0.05:
                        tie_temp = float(_round_clean(1.0 / sl_t))
                tie_note = "soft-tie"
        return _KernelInfo(
            expr=eff_sc, score_expr=eff_sc, kind="attend", anti=False, soft=False,
            temp=tie_temp,
            q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
            units=qk_units, bank_dof=qk_dof, is_bool_score=is_bool_sc or is_masked_filter,
            notes=tie_note,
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


def _has_bare_stream_ref(expr: Any, ledger: dict[str, LedgerStream] | None = None) -> bool:
    """Return True if `expr` references any query-side stream outside an `(at j ...)` wrapper."""
    if isinstance(expr, str):
        if expr in ("#t", "#f", "'none", "n", "one"):
            return False
        if expr.startswith("'") or expr.startswith("\""):
            return False
        if ledger is not None:
            return expr in ledger or expr in ("in", "x", "pos")
        return True
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] == "at" and len(expr) == 3 and expr[1] == "j":
        return False
    if expr[0] in ("cur-pos", "cur-len", "step-index"):
        return True
    return any(_has_bare_stream_ref(sub, ledger) for sub in expr[1:])


def _strip_at_j(expr: Any) -> Any:
    """Strip `(at j e)` wrappers from a pure key-side predicate/expression."""
    if isinstance(expr, list) and len(expr) == 3 and expr[0] == "at" and expr[1] == "j":
        return expr[2]
    if isinstance(expr, list):
        return [_strip_at_j(e) for e in expr]
    return expr


def _extract_pos_key_preds_from_kernel(
    ki: _KernelInfo,
    ledger: dict[str, LedgerStream],
) -> tuple[Any, Any, str | None] | None:
    """Extract `(pos_pred, key_pred, causal_op)` from a combined `pos + key` kernel score.

    Recognizes `(if (and p k) 0 -inf)`, `(if (and p k) 1.0 0.0)`, and `(+ (if p 1.0 0.0) (if k 1.0 0.0))`.
    `causal_op` is `"<="` or `"<"` when `pos_pred` is a causal positional comparison `(op (at j pos) pos)`.
    """
    sc = ki.score_expr
    if not isinstance(sc, list) or not sc:
        return None
    p_cand: Any = None
    k_cand: Any = None
    if sc[0] == "if" and len(sc) == 4 and isinstance(sc[1], list) and len(sc[1]) == 3 and sc[1][0] == "and":
        p_cand, k_cand = sc[1][1], sc[1][2]
    elif sc[0] == "+" and len(sc) == 3:
        a, b = sc[1], sc[2]
        if (
            isinstance(a, list) and len(a) == 4 and a[0] == "if"
            and isinstance(b, list) and len(b) == 4 and b[0] == "if"
        ):
            p_cand, k_cand = a[1], b[1]
    if p_cand is None or k_cand is None:
        return None

    def _is_pos_expr(e: Any) -> bool:
        if e == "pos" or e == ["cur-pos"]:
            return True
        return isinstance(e, str) and e in ledger and ledger[e].is_pos_clock

    def _classify_pos_pred(pr: Any) -> str | None:
        if not (isinstance(pr, list) and len(pr) == 3 and pr[0] in ("<=", "<", ">=", ">", "=")):
            return None
        op, lhs, rhs = pr
        if isinstance(lhs, list) and len(lhs) == 3 and lhs[0] == "at" and lhs[1] == "j" and _is_pos_expr(lhs[2]) and _is_pos_expr(rhs):
            return op if op in ("<=", "<") else ""
        if isinstance(rhs, list) and len(rhs) == 3 and rhs[0] == "at" and rhs[1] == "j" and _is_pos_expr(rhs[2]) and _is_pos_expr(lhs):
            flip = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "=": "="}[op]
            return flip if flip in ("<=", "<") else ""
        return None

    op_p = _classify_pos_pred(p_cand)
    if op_p is not None:
        return (p_cand, k_cand, op_p or None)
    op_k = _classify_pos_pred(k_cand)
    if op_k is not None:
        return (k_cand, p_cand, op_k or None)
    return None


def _extract_gather_ptr_from_kernel(
    ki: _KernelInfo,
    ledger: dict[str, LedgerStream],
) -> Any | None:
    """If `ki` is a hard positional gather `(if (= ptr (at j pos_clock)) 0 -inf)`, return `ptr`."""
    if ki.kind != "attend" or ki.soft or not ki.is_bool_score:
        return None
    sc = ki.score_expr
    if not (isinstance(sc, list) and len(sc) == 4 and sc[0] == "if" and sc[2] == 0 and shrdlu._is_neg_inf(sc[3])):
        return None
    cond = sc[1]
    if not (isinstance(cond, list) and len(cond) == 3 and cond[0] == "="):
        return None

    def _is_pos_at_j(e: Any) -> bool:
        if not (isinstance(e, list) and len(e) == 3 and e[0] == "at" and e[1] == "j"):
            return False
        inner = e[2]
        if inner == "pos" or inner == ["cur-pos"]:
            return True
        return isinstance(inner, str) and inner in ledger and ledger[inner].is_pos_clock

    if _is_pos_at_j(cond[2]):
        return cond[1]
    if _is_pos_at_j(cond[1]):
        return cond[2]
    return None


def _try_lift_btga_layer_joint(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    head_kernels: dict[int, _KernelInfo],
    pooled_units: list[tuple[int, int]],
    ledger: dict[str, LedgerStream],
    x_tr: torch.Tensor,
    vs: int,
    cfg: DecompileConfig,
    *,
    env_tr: dict[str, shrdlu.StreamVal] | None = None,
    bindings_cur: list[tuple[str, Any]] | None = None,
) -> tuple[Any, str, int | None, str, bool] | None:
    """Same-layer multi-head `bTGA` joint lifting when `>= 2` heads fail individually or split keys/shifts.

    Symmetric with `_try_lift_bgdn_layer_joint`: tests summed layer-level `delta_layer` on train `[:vs]`
    (Stage 4 causal patching + freedom-matched control in `promote_or_hole` verifies on `[vs:]`):
      1. Union of key-partitioned KV lookups (derived mechanistically via `_infer_kv_write_candidates`).
      2. Summed Fourier `modadd` heads (`(% (+ prev_or_g0 in) p)`).
      3. Shift-partitioned `rotate` heads (`(= (% (+ pos sh) n) (at j pos))`).
      4. Multi-head distributed `hist` / `count-of` / `mean` / `rank` / pointer `gather` (incl. doubling).
    """
    pooled_heads = sorted({h for h, _ in pooled_units})
    if len(pooled_heads) < 2 or vs < 4:
        return None
    ov_t = layer_cache.get("ov")
    if ov_t is None:
        return None
    D, d = ly.head_dim, lst.d
    ov_all = ov_t[:vs].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq = ov_all.shape[0], ov_all.shape[1]
    T = int(x_tr.shape[1])
    half = max(1, B_tr // 2)

    u_flat = [h_c * D + c_c for h_c, c_c in pooled_units]
    Wo_pool = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in pooled_units], axis=0)
    delta_layer = ov_all[:, :, u_flat] @ Wo_pool  # [vs, Tq, d]
    Y_d0 = delta_layer[:half].reshape(-1, d)
    Y_d1 = delta_layer[half:].reshape(-1, d)
    is_final_layer = (l == lst.n_layers - 1)

    if bindings_cur is None:
        bindings_cur = [
            (k, v.expr) for k, v in ledger.items()
            if k not in ("in", "x", "pos", "one") and not v.is_hole and not v.is_feeder
            and not (isinstance(v.expr, list) and v.expr[:1] == ["?"])
        ]
    if env_tr is None:
        env_tr = decompile_composite._build_ledger_env(ledger, x_tr, vs)

    can_cur_pos = (lst.arch != "btga") or lst.pos_embed
    pos_clock_nm = next(
        (nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole and not st_p.is_feeder),
        None,
    )
    cp_ex: Any = pos_clock_nm if pos_clock_nm is not None else (["cur-pos"] if can_cur_pos else None)

    cands: list[tuple[Any, str, int | None, str, bool]] = []
    seen_c: set[str] = set()

    def _add_cand(ex: Any, kind: str, dom: int | None, note: str, is_pos: bool = False) -> None:
        ks = shrdlu.format_expr(ex)
        if ks not in seen_c:
            seen_c.add(ks)
            cands.append((ex, kind, dom, note, is_pos))

    A_t = layer_cache.get("A")
    A_pool: np.ndarray | None = (
        A_t[:vs, pooled_heads].detach().cpu().numpy().astype(np.float64)
        if A_t is not None
        else None
    )

    # 1. Union of key-partitioned KV lookups (mechanistically inferred, zero `T % 2 == 1` assumption!)
    if (
        "in" in ledger and not ledger["in"].is_hole and not ledger["in"].is_feeder
        and ledger["in"].domain is not None and 4 <= ledger["in"].domain <= cfg.max_discrete_table
        and lst.causal and cp_ex is not None and T >= 3
    ):
        V_in = int(ledger["in"].domain)
        iv = np.rint(ledger["in"].sym[:vs]).astype(np.int64)
        prev1_nm = next(
            (
                nm for nm, st in ledger.items()
                if nm not in ("in", "x", "pos", "one") and not st.is_hole and not st.is_feeder
                and decompile_composite._is_lifted_prev1_key(st.expr)
            ),
            None,
        )
        p_ref: Any = prev1_nm if prev1_nm is not None else ["prev", "in", 1]
        A_last_avg = A_pool[:, :, -1, :].mean(axis=1) if (A_pool is not None and A_pool.shape[-1] == T) else None
        kv_cands = decompile_composite._infer_kv_write_candidates(
            iv, V_in,
            A_h_last=A_last_avg,
            prev1_expr=ledger[prev1_nm].expr if prev1_nm is not None else None,
        )
        for w_pred, K_kv, w_tag in kv_cands:
            cond_kv = ["and", ["at", "j", w_pred], ["=", "in", ["at", "j", p_ref]]]
            sc_kv = ["if", cond_kv, ["at", "j", cp_ex], float("-inf")]
            _add_cand(
                ["attend", ["j"], sc_kv, ["at", "j", "in"], "'none"],
                "int", V_in, f"btga joint multi-head kv-lookup ({w_tag})",
            )
            if K_kv is not None and 0 < K_kv < V_in and (V_in - K_kv) <= lst.out:
                _add_cand(
                    ["-", ["attend", ["j"], sc_kv, ["at", "j", "in"]], K_kv],
                    "int", V_in - K_kv, f"btga joint multi-head kv-lookup-{K_kv} ({w_tag})",
                )

    # 2. Summed Fourier `modadd` heads (`T == 2, Tq == 1, 3 <= V == out <= max_discrete_table`)
    if (
        can_cur_pos and "in" in ledger and not ledger["in"].is_hole and not ledger["in"].is_feeder
        and ledger["in"].domain is not None and 3 <= ledger["in"].domain == lst.out <= cfg.max_discrete_table
        and T == 2 and Tq == 1 and ledger["in"].sym.shape[1] == 2
    ):
        p = int(ledger["in"].domain)
        v0 = np.clip(np.rint(ledger["in"].sym[:vs, 0]).astype(np.int64), 0, p - 1)
        v1 = np.clip(np.rint(ledger["in"].sym[:vs, 1]).astype(np.int64), 0, p - 1)
        s_mod = (v0 + v1) % p
        d_mod = (v0 - v1) % p
        oh_s = np.eye(p, dtype=np.float64)[s_mod]
        oh_d = np.eye(p, dtype=np.float64)[d_mod]
        yh_s, _ = _fit_linear_proj(oh_s[:half], delta_layer[:half, 0], oh_s[half:])
        yh_d, _ = _fit_linear_proj(oh_d[:half], delta_layer[:half, 0], oh_d[half:])
        r2_s = _r2_multi(delta_layer[half:, 0], yh_s)
        r2_d = _r2_multi(delta_layer[half:, 0], yh_d)
        if r2_s >= 0.78 and r2_s > r2_d + 0.30:
            prev_g0 = next(
                (
                    nm for nm, st in ledger.items()
                    if nm not in ("in", "x", "pos", "one") and not st.is_hole and not st.is_feeder
                    and decompile_composite._is_lifted_prev_or_gather0(st.expr)
                ),
                None,
            )
            op0: Any = prev_g0 if prev_g0 is not None else ["gather", "in", 0]
            return (["%", ["+", op0, "in"], p], "int", p, f"btga joint multi-head Fourier Z_{p} (r2={r2_s:.2f})", False)

    # 3. Shift-partitioned `rotate` heads (`(= (% (+ pos sh) n) (at j pos))`)
    if pos_clock_nm is not None and (not lst.causal) and Tq == T and T >= 3:
        val_cands_r = [
            nm for nm in ("in", "x") if nm in ledger and not ledger[nm].is_hole and not ledger[nm].is_feeder
        ]
        for sh_nm, sh_st in ledger.items():
            if (
                sh_st.is_hole or sh_st.is_feeder or sh_nm in ("one", pos_clock_nm, "in", "x")
                or sh_st.kind != "int" or sh_st.is_pos_clock
                or sh_st.domain is None or not (2 <= sh_st.domain <= cfg.max_discrete_table)
                or sh_st.sym.ndim != 2 or sh_st.sym.shape[1] != T
            ):
                continue
            if float(np.std(sh_st.sym[:vs], axis=1).mean()) > 0.05:
                continue
            for v_nm in val_cands_r[:1]:
                v_st = ledger[v_nm]
                for sign_dir, idx_e in (
                    ("+", ["%", ["+", pos_clock_nm, sh_nm], "n"]),
                    ("-", ["%", ["+", ["-", pos_clock_nm, sh_nm], "n"], "n"]),
                ):
                    ex_rot = ["gather", v_nm, idx_e]
                    _add_cand(ex_rot, v_st.kind, v_st.domain, f"btga joint multi-head rotate({sign_dir}{sh_nm})")

    # 4. Distributed multi-head `hist` / `count-of` / `mean` / `rank` / pointer `gather`
    if "in" in ledger and not ledger["in"].is_hole and ledger["in"].domain is not None and ledger["in"].domain <= cfg.max_discrete_table:
        _add_cand(["hist", "in"], "vec", ledger["in"].domain, "btga joint multi-head hist")
        if (not lst.causal) or can_cur_pos:
            _add_cand(["count-of", "in"], "int", T + 1, "btga joint multi-head count-of")
    if "x" in ledger and not ledger["x"].is_hole:
        _add_cand(["mean", "x"], "real", None, "btga joint multi-head mean(x)")
        if (not lst.causal) or can_cur_pos:
            _add_cand(["rank", "x"], "int", T, "btga joint multi-head rank(x)")
            _add_cand(["rank", ["-", "x"]], "int", T, "btga joint multi-head rank(-x)")
        # Order-statistics (`2nd_argmax` / `argmedian` / `median`) when `>= 2` L >= 1 heads split the write!
        if l >= 1 and Tq == 1 and T >= 2 and ((not lst.causal) or can_cur_pos):
            is_bidir_j = (not lst.causal) and lst.arch == "btga"
            if lst.out == 1:
                _add_cand(
                    decompile_composite._median_value_expr("x", T, bidirectional=is_bidir_j),
                    "real", None, f"btga joint multi-head median (n={T})",
                )
            elif lst.out == T and cp_ex is not None:
                if T == 2:
                    _add_cand(
                        ["attend", ["j"], ["-", ["at", "j", "x"]], ["at", "j", cp_ex]],
                        "int", T, "btga joint multi-head arg-2th-largest (argmin)", is_pos=True,
                    )
                else:
                    cand_ks_j = [2]
                    med_k_j = (T + 1) // 2
                    if med_k_j >= 3 and med_k_j not in cand_ks_j:
                        cand_ks_j.append(med_k_j)
                    for k_1b_j in cand_ks_j:
                        sc_kj = decompile_composite._kth_largest_score_expr("x", k_1b_j, bidirectional=is_bidir_j)
                        _add_cand(
                            ["attend", ["j"], sc_kj, ["at", "j", cp_ex]],
                            "int", T, f"btga joint multi-head arg-{k_1b_j}th-largest", is_pos=True,
                        )
    if can_cur_pos and pos_clock_nm is not None:
        ptr_streams = [
            (nm, st) for nm, st in ledger.items()
            if not st.is_hole and not st.is_feeder and nm not in ("one", pos_clock_nm)
            and st.kind == "int" and not st.is_pos_clock and st.sym.ndim == 2
            and st.domain is not None and st.domain <= max(T + 1, cfg.max_discrete_table)
        ]
        for pnm, pst in ptr_streams[:3]:
            is_tot_p = (not lst.causal) and pst.domain <= T and (pst.is_none is None or not bool(pst.is_none[:vs].any()))
            for vnm in ("in", pnm):
                if vnm not in ledger or ledger[vnm].is_hole:
                    continue
                vst = ledger[vnm]
                ex_g = ["gather", vnm, pnm] if is_tot_p else ["gather", vnm, pnm, "'none"]
                _add_cand(ex_g, vst.kind, vst.domain, f"btga joint multi-head gather({vnm}, {pnm})")

    best_j: tuple[float, Any, str, int | None, str, bool] | None = None
    for ex_c, k_c, dom_c, nt_c, isp_c in cands:
        sv_c = decompile_composite._eval_expr_cached(lst, ex_c, x_tr, bindings_cur, env_tr)
        if sv_c is None:
            continue
        sym_c = sv_c.data.detach().cpu().numpy().astype(np.float64)
        isn_c = sv_c.is_none.detach().cpu().numpy() if sv_c.is_none is not None else None
        if Tq == 1 and sym_c.shape[1] > 1:
            sym_c = sym_c[:, -1:]
            if isn_c is not None:
                isn_c = isn_c[:, -1:]
        emb_c = lst.embed if (k_c == "int" and lst.vocab is not None and dom_c == lst.vocab) else None
        feats_c = _features_from_sym(sym_c, k_c, dom_c, isn_c, max_one_hot=cfg.max_discrete_table, embed_table=emb_c)
        fdim_c = feats_c.shape[-1]
        yh_c, _ = _fit_linear_proj(
            feats_c[:half].reshape(-1, fdim_c), Y_d0, feats_c[half:].reshape(-1, fdim_c),
        )
        r2_c = _r2_multi(Y_d1, yh_c)
        wu_r2_c = (
            _corr(sym_c, (delta_layer @ lst.reads.astype(np.float64).T)[..., 0]) ** 2
            if (is_final_layer and lst.out == 1 and sym_c.ndim == 2)
            else 0.0
        )
        sc_c = max(r2_c, wu_r2_c if wu_r2_c >= 0.88 else 0.0)
        if (r2_c >= 0.78 or wu_r2_c >= 0.88) and (best_j is None or sc_c > best_j[0]):
            best_j = (sc_c, ex_c, k_c, dom_c, f"{nt_c} (r2={r2_c:.2f})", isp_c)

    if best_j is None:
        return None
    _, ex_b, k_b, dom_b, nt_b, isp_b = best_j
    return ex_b, k_b, dom_b, nt_b, isp_b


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
    env_tr: dict[str, shrdlu.StreamVal] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Stage 3c: Group active bTGA OV units across & inside heads on train split `[:vs]` (v4 ASTs)."""
    H, D, d = ly.heads, ly.head_dim, lst.d
    o_all = layer_cache["o"][:vs].detach().cpu().numpy().astype(np.float64)
    ov_all = layer_cache["ov"][:vs].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq = o_all.shape[0], o_all.shape[1]
    is_final_layer = (l == lst.n_layers - 1)

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}
    ejected: list[tuple[int, int]] = []
    can_cur_pos_ov = (lst.arch != "btga") or lst.pos_embed

    def _build_attend_expr(ki: _KernelInfo, val_expr: Any, val_kind: str, default_expr: Any | None = None) -> tuple[Any, str]:
        """Build canonical v4 `(attend (j) ...)` / `(attend~ (j) ...)` / `(gather ...)` from `_KernelInfo`."""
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
        # Canonical `(gather val ptr [def])` for hard positional pointer lookups!
        if can_cur_pos_ov:
            ptr_ex = _extract_gather_ptr_from_kernel(ki, ledger)
            if ptr_ex is not None:
                eff_def = default_expr if (default_expr is not None and val_kind == "int") else None
                ex_g: list[Any] = ["gather", val_expr, ptr_ex]
                if eff_def is not None:
                    ex_g.append(eff_def)
                return (ex_g, val_kind)
        ex = ["attend", ["j"], ki.score_expr, at_val]
        if default_expr is not None and val_kind == "int":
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
    if env_tr is None and x_tr is not None:
        env_tr = decompile_composite._build_ledger_env(ledger, x_tr, vs)
    pos_clock_ov = next((nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole), None)
    T_ov_len = int(nr_total.shape[1])

    def _eval_bank_train_r2(bk: dict[str, Any]) -> float:
        """Fast train-split `[:half] -> [half:vs]` R² check for one candidate bank using cached `env_tr`."""
        if B_tr < 2 or x_tr is None or bk.get("kind") == "hole":
            return 0.0
        ulist_b = bk.get("ov_units") or []
        if not ulist_b:
            return 0.0
        sv_b = decompile_composite._eval_expr_cached(lst, bk["expr"], x_tr, bindings_ov, env_tr)
        if sv_b is None:
            return 0.0
        sym_b = sv_b.data.detach().cpu().numpy().astype(np.float64)
        isn_b = sv_b.is_none.detach().cpu().numpy() if sv_b.is_none is not None else None
        if Tq == 1 and sym_b.shape[1] > 1:
            sym_b = sym_b[:, -1:]
            if isn_b is not None:
                isn_b = isn_b[:, -1:]
        k_b = bk["kind"]
        dom_b = bk.get("domain")
        emb_b = lst.embed if (k_b == "int" and lst.vocab is not None and dom_b == lst.vocab) else None
        feats_b = _features_from_sym(sym_b, k_b, dom_b, isn_b, max_one_hot=cfg.max_discrete_table, embed_table=emb_b)
        u_flat_b = [h_c * D + c_c for h_c, c_c in ulist_b]
        Wo_b = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in ulist_b], axis=0)
        delta_b_ev = ov_all[:, :, u_flat_b] @ Wo_b
        half_b = max(1, B_tr // 2)
        fdim_b = feats_b.shape[-1]
        yh_b, _ = _fit_linear_proj(
            feats_b[:half_b].reshape(-1, fdim_b),
            delta_b_ev[:half_b].reshape(-1, d),
            feats_b[half_b:].reshape(-1, fdim_b),
        )
        r2_b = _r2_multi(delta_b_ev[half_b:].reshape(-1, d), yh_b)
        if is_final_layer and lst.out == 1 and sym_b.ndim == 2:
            r2_b = max(r2_b, _corr(sym_b, (delta_b_ev @ lst.reads.astype(np.float64).T)[..., 0]) ** 2)
        return r2_b

    def _try_whole_kernel_consolidation(
        ki_w: _KernelInfo,
        ulist_w: list[tuple[int, int]],
        *,
        allow_single: bool = False,
    ) -> dict[str, Any] | None:
        """Whole-kernel OV consolidation for a shared kernel when channels form one coherent write."""
        if (len(ulist_w) < 2 and not allow_single) or not ulist_w or B_tr < 2 or x_tr is None:
            return None
        u_flat_wk = [h_c * D + c_c for h_c, c_c in ulist_w]
        Wo_wk = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in ulist_w], axis=0)
        delta_wk = ov_all[:, :, u_flat_wk] @ Wo_wk  # [vs, Tq, d]
        half_wk = max(1, B_tr // 2)
        wk_cands: list[tuple[Any, str, int | None, bool, str]] = []
        v_votes_wk: dict[str, float] = {}
        for h_w, c_w in ulist_w:
            v_at_w = _attribute_unit_read(
                f"L{l} OV {h_w}.{c_w}", ("v",), ly.ov[h_w, c_w, 1], nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
            )
            if v_at_w and not ledger[v_at_w[0][0]].is_hole and v_at_w[0][0] != "one":
                v_votes_wk[v_at_w[0][0]] = v_votes_wk.get(v_at_w[0][0], 0.0) + float(np.linalg.norm(ly.ov[h_w, c_w, 2]))
        top_v_wk = [nm_v for nm_v, _ in sorted(v_votes_wk.items(), key=lambda kv: -kv[1])[:2]]
        if ki_w.kind == "uniform":
            if "in" in ledger and not ledger["in"].is_hole and ledger["in"].domain is not None and ledger["in"].domain <= cfg.max_discrete_table:
                wk_cands.append((["hist", "in"], "vec", ledger["in"].domain, False, "btga whole-kernel uniform hist"))
                if can_cur_pos_ov:
                    wk_cands.append((["count-of", "in"], "int", T_ov_len + 1, False, "btga whole-kernel uniform count-of"))
            if "x" in ledger and not ledger["x"].is_hole:
                wk_cands.append((["mean", "x"], "real", None, False, "btga whole-kernel uniform mean(x)"))
                wk_cands.append((["rank", "x"], "int", T_ov_len, False, "btga whole-kernel uniform rank(x)"))
                wk_cands.append((["rank", ["-", "x"]], "int", T_ov_len, False, "btga whole-kernel uniform rank(-x)"))
        else:
            ptr_wk = _extract_gather_ptr_from_kernel(ki_w, ledger)
            is_tot_ptr_wk = False
            if isinstance(ptr_wk, str) and ptr_wk in ledger and not lst.causal:
                pst_wk = ledger[ptr_wk]
                if pst_wk.domain is not None and pst_wk.domain <= T_ov_len and (pst_wk.is_none is None or not bool(pst_wk.is_none[:vs].any())):
                    is_tot_ptr_wk = True
            def_wk = "'none" if (ki_w.kind == "attend" and ki_w.is_bool_score and not is_tot_ptr_wk) else None
            ptr_val_extra = [ptr_wk] if (isinstance(ptr_wk, str) and ptr_wk in ledger and not ledger[ptr_wk].is_hole) else []
            # Arbitrary-depth `L >= 2` lifted-stream `gather` value binding: allow binding value streams
            # to ANY previously lifted non-hole `int` stream `s` (newest-layer-first!) for any `l >= 1`!
            lifted_int_wk: list[str] = []
            if l >= 1:
                lifted_int_pairs = [
                    (nm_p, st_p) for nm_p, st_p in ledger.items()
                    if not st_p.is_hole and not st_p.is_feeder and nm_p not in ("one", "in", "x", pos_clock_ov)
                    and st_p.kind == "int" and not st_p.is_pos_clock and st_p.sym.ndim == 2
                ]
                lifted_int_pairs.sort(key=lambda kv: (-int(kv[1].layer), kv[0]))
                lifted_int_wk = [nm_p for nm_p, _ in lifted_int_pairs[:8]]
            cand_val_nms = list(dict.fromkeys(
                top_v_wk
                + ptr_val_extra
                + lifted_int_wk
                + ([nm_x for nm_x in ("x", "in") if nm_x in ledger and not ledger[nm_x].is_hole])
                + ([pos_clock_ov] if pos_clock_ov is not None else [])
            ))
            val_cap_wk = 10 if (l >= 1 and (ptr_wk is not None or lifted_int_wk)) else 4
            for vn_w in cand_val_nms[:val_cap_wk]:
                vst_w = ledger[vn_w]
                def_use = def_wk if (vst_w.kind == "int") else None
                ex_w, k_w = _build_attend_expr(ki_w, vn_w, vst_w.kind, default_expr=def_use)
                dom_w = vst_w.domain if k_w == vst_w.kind else None
                wk_cands.append((ex_w, k_w, dom_w, bool(vst_w.is_pos and k_w == "int"), f"btga whole-kernel attend({vn_w})"))
                if ki_w.kind == "attend" and not ki_w.soft and ki_w.notes == "soft-tie" and vst_w.kind == "real":
                    sc_t_w = ki_w.score_expr if abs(ki_w.temp - 1.0) < 0.15 else ["/", ki_w.score_expr, _round_clean(ki_w.temp)]
                    wk_cands.append((["attend~", ["j"], sc_t_w, ["at", "j", vn_w]], "real", None, False, f"btga whole-kernel soft attend~({vn_w})"))
            if "x" in ledger and not ledger["x"].is_hole:
                if ki_w.score_expr == ["at", "j", "x"] and lst.causal:
                    wk_cands.append((["max-of", "x"], "real", None, False, "btga whole-kernel max-of(x)"))
                if ki_w.kind in ("attend", "attend~") and any(s == "x" for s in ki_w.k_streams):
                    wk_cands.append((["rank", "x"], "int", T_ov_len, False, "btga whole-kernel soft rank(x)"))
                    wk_cands.append((["rank", ["-", "x"]], "int", T_ov_len, False, "btga whole-kernel soft rank(-x)"))

            # Combined `pos + key` ANOVA kernel OV values: `count`/`sum`/`frac`/`prefix-count` of matching keys
            # and `attend` lookup of `pos` / `k_s`!
            pk_info = _extract_pos_key_preds_from_kernel(ki_w, ledger)
            if pk_info is not None:
                pos_p_w, key_p_w, causal_op_w = pk_info
                and_pk = ["and", pos_p_w, key_p_w]
                if causal_op_w in ("<=", "<") and lst.arch != "btga" and not _has_bare_stream_ref(key_p_w, ledger):
                    key_unsh = _strip_at_j(key_p_w)
                    if causal_op_w == "<=":
                        wk_cands.append((["prefix-count", key_unsh], "int", T_ov_len + 1, False, "btga anova prefix-count"))
                    else:
                        wk_cands.append((["-", ["prefix-count", key_unsh], ["if", key_unsh, 1, 0]], "int", T_ov_len + 1, False, "btga anova strict-prefix-count"))
                if (not lst.causal) or can_cur_pos_ov:
                    len_ex_w: Any = "n" if not lst.causal else ["cur-len"]
                    frac_all_pk = ["attend", ["j"], 0, ["real", ["if", and_pk, 1, 0]]]
                    wk_cands.append((["int", ["*", frac_all_pk, len_ex_w]], "int", T_ov_len + 1, False, "btga anova count(pos&key)"))
                    wk_cands.append((frac_all_pk, "real", None, False, "btga anova frac(pos&key)"))
                    wk_cands.append((["attend", ["j"], ["if", pos_p_w, 0, float("-inf")], ["real", ["if", key_p_w, 1, 0]]], "real", None, False, "btga anova cond-frac(key|pos)"))
                    for vn_sum in cand_val_nms[:2]:
                        vst_s = ledger[vn_sum]
                        if vst_s.kind in ("real", "int"):
                            val_at_j = ["at", "j", vn_sum] if vst_s.kind == "real" else ["real", ["at", "j", vn_sum]]
                            wk_cands.append((["*", ["attend", ["j"], 0, ["if", and_pk, val_at_j, 0.0]], len_ex_w], "real", None, False, f"btga anova sum({vn_sum})"))
                p_ref_a: Any = pos_clock_ov if pos_clock_ov is not None else (["cur-pos"] if can_cur_pos_ov else None)
                if p_ref_a is not None:
                    wk_cands.append((["attend", ["j"], ["if", and_pk, 0, float("-inf")], ["at", "j", p_ref_a], "'none"], "int", T_ov_len, True, "btga anova attend(pos)"))
                    wk_cands.append((["attend", ["j"], ["if", and_pk, ["at", "j", p_ref_a], float("-inf")], ["at", "j", p_ref_a], "'none"], "int", T_ov_len, True, "btga anova last-attend(pos)"))
                    wk_cands.append((["attend", ["j"], ["if", and_pk, ["-", ["at", "j", p_ref_a]], float("-inf")], ["at", "j", p_ref_a], "'none"], "int", T_ov_len, True, "btga anova first-attend(pos)"))

        best_wk: tuple[float, dict[str, Any]] | None = None
        seen_wk_ex: set[str] = set()
        for ex_w, k_w, dom_w, isp_w, nt_w in wk_cands:
            ex_key = shrdlu.format_expr(ex_w)
            if ex_key in seen_wk_ex:
                continue
            seen_wk_ex.add(ex_key)
            sv_w = decompile_composite._eval_expr_cached(lst, ex_w, x_tr, bindings_ov, env_tr)
            if sv_w is None:
                continue
            sym_w = sv_w.data.detach().cpu().numpy().astype(np.float64)
            isn_w = sv_w.is_none.detach().cpu().numpy() if sv_w.is_none is not None else None
            if Tq == 1 and sym_w.shape[1] > 1:
                sym_w = sym_w[:, -1:]
                if isn_w is not None:
                    isn_w = isn_w[:, -1:]
            emb_w = lst.embed if (k_w == "int" and lst.vocab is not None and dom_w == lst.vocab) else None
            feats_w = _features_from_sym(sym_w, k_w, dom_w, isn_w, max_one_hot=cfg.max_discrete_table, embed_table=emb_w)
            fdim_w = feats_w.shape[-1]
            yh_w, _ = _fit_linear_proj(
                feats_w[:half_wk].reshape(-1, fdim_w),
                delta_wk[:half_wk].reshape(-1, d),
                feats_w[half_wk:].reshape(-1, fdim_w),
            )
            r2_w = _r2_multi(delta_wk[half_wk:].reshape(-1, d), yh_w)
            # Restrict scalar `W_U`-projection shortcut strictly to final layer `l == L - 1`!
            wu_r2_w = (
                _corr(sym_w, (delta_wk @ lst.reads.astype(np.float64).T)[..., 0]) ** 2
                if (is_final_layer and lst.out == 1 and sym_w.ndim == 2)
                else 0.0
            )
            sc_w = max(r2_w, wu_r2_w if wu_r2_w >= 0.88 else 0.0)
            if (r2_w >= 0.82 or wu_r2_w >= 0.88) and (best_wk is None or sc_w > best_wk[0]):
                best_wk = (sc_w, {
                    "kind": k_w, "domain": dom_w, "expr": ex_w,
                    "ov_units": ulist_w, "kernel": ki_w,
                    "is_pos": isp_w, "is_pos_clock": False,
                    "note": f"{nt_w} (r2={r2_w:.2f})",
                })
        return None if best_wk is None else best_wk[1]

    def _try_composite_ov_value(ki_c: _KernelInfo, ulist_c: list[tuple[int, int]]) -> dict[str, Any] | None:
        """Lever 2: Derive value stream for an `l >= 1` composite/pointer/uniform bTGA bank."""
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
            ptr_c = _extract_gather_ptr_from_kernel(ki_c, ledger)
            is_tot_ptr_c = False
            if isinstance(ptr_c, str) and ptr_c in ledger and not lst.causal:
                pst_c = ledger[ptr_c]
                if pst_c.domain is not None and pst_c.domain <= T_ov_len and (pst_c.is_none is None or not bool(pst_c.is_none[:vs].any())):
                    is_tot_ptr_c = True
            def_c = "'none" if (ki_c.kind == "attend" and ki_c.is_bool_score and not is_tot_ptr_c) else None
            # Multi-hop pointer doubling & lifted-pointer composition `(gather ptr ptr 'none)` / `(gather val ptr 'none)`!
            if ptr_c is not None:
                lifted_ptrs = [
                    (nm_p, st_p) for nm_p, st_p in ledger.items()
                    if not st_p.is_hole and not st_p.is_feeder and nm_p not in ("one", "in", "x", pos_clock_ov)
                    and st_p.kind == "int" and not st_p.is_pos_clock and st_p.sym.ndim == 2
                ]
                lifted_ptrs.sort(key=lambda kv: (-int(kv[1].layer), kv[0]))
                for lnm, lst_p in lifted_ptrs[:8]:
                    ex_lp, k_lp = _build_attend_expr(ki_c, lnm, "int", default_expr=def_c)
                    cands_v.append((ex_lp, k_lp, lst_p.domain if k_lp == "int" else None, False, f"composite L{l} multi-hop gather({lnm})"))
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
            sv_cv = decompile_composite._eval_expr_cached(lst, ex_cv, x_tr, bindings_ov, env_tr)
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
                if (is_final_layer and lst.out == 1 and sym_cv.ndim == 2)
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
        is_comp_ki = ki.notes.startswith("composite") or ki.notes.startswith("pointer-gather")
        if ki.is_hole:
            hole_u_ki = [(h, c) for h, c, _ in items]
            if is_final_layer and l >= 1 and hole_u_ki:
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

        # Lever 2 shortcut: for an `l >= 1` composite or multi-hop pointer kernel, lift the kernel's OV bank
        # directly against clean non-hole value streams (respecting open vs gated sub-head split when cleaner!).
        if is_comp_ki:
            all_u_comp = [(h, c) for h, c, _ in items]
            cv_all = _try_composite_ov_value(ki, all_u_comp)
            open_u_comp: list[tuple[int, int]] = []
            gated_u_comp: list[tuple[int, int]] = []
            for h_c, c_c, _ in items:
                gp_c = nr_q @ ly.ov[h_c, c_c, 0].astype(np.float64)
                ga_c = 1.0 / (1.0 + np.exp(-np.clip(gp_c, -40.0, 40.0)))
                if float(np.mean(ga_c)) >= 0.45 and (float(np.std(ga_c)) < 0.08 or float(np.quantile(ga_c, 0.05)) >= 0.35):
                    open_u_comp.append((h_c, c_c))
                else:
                    gated_u_comp.append((h_c, c_c))
            if open_u_comp and gated_u_comp:
                cv_open = _try_composite_ov_value(ki, open_u_comp)
                if cv_open is not None and (cv_all is None or _eval_bank_train_r2(cv_open) >= _eval_bank_train_r2(cv_all) + 0.02):
                    banks.append(cv_open)
                    cv_g = _try_composite_ov_value(ki, gated_u_comp)
                    if cv_g is not None:
                        banks.append(cv_g)
                    else:
                        banks.append({
                            "kind": "hole",
                            "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                            "ov_units": gated_u_comp,
                            "kernel": ki,
                            "note": f"gated sub-bank under {ki.notes}",
                        })
                    continue
            if cv_all is not None:
                banks.append(cv_all)
                continue

        # Run gate-regime separation FIRST into `local_banks` so distinct verified sub-head gate
        # clusters are NEVER swallowed (cures FM3!), trying co-kernel cooperative grouping within
        # each identical gate regime BEFORE fragmenting orthogonal basis vectors of a single discrete token!
        local_banks: list[dict[str, Any]] = []
        is_gather_ki = _extract_gather_ptr_from_kernel(ki, ledger) is not None

        open_all_hc: list[tuple[int, int]] = []
        gated_raw_items: list[tuple[int, int, np.ndarray]] = []
        for h, c, _ in items:
            g_pre = nr_q @ ly.ov[h, c, 0].astype(np.float64)
            g_act = 1.0 / (1.0 + np.exp(-np.clip(g_pre, -40.0, 40.0)))
            if float(np.mean(g_act)) >= 0.45 and (float(np.std(g_act)) < 0.08 or float(np.quantile(g_act, 0.05)) >= 0.35):
                open_all_hc.append((h, c))
            else:
                gated_raw_items.append((h, c, g_act))

        # Co-kernel cooperative open-gated OV grouping (FM3-safe: strictly open-gated units sharing `ki`!):
        # prevents fragmenting orthogonal basis vectors of one discrete token across `by_v` / `unattr_units`!
        open_handled_coop = False
        if len(open_all_hc) >= 2 and B_tr >= 2 and x_tr is not None:
            wk_open = _try_whole_kernel_consolidation(ki, open_all_hc)
            if wk_open is None and l >= 1 and is_gather_ki:
                wk_open = _try_composite_ov_value(ki, open_all_hc)
            if wk_open is not None:
                local_banks.append(wk_open)
                open_handled_coop = True

        # Co-kernel cooperative same-`W_g`-gate grouping (FM3-safe: clusters non-open units by gate
        # correlation `cos >= 0.80` first so different gate regimes are NEVER merged!).
        gated_remaining: list[tuple[int, int, np.ndarray]] = []
        if len(gated_raw_items) >= 2 and B_tr >= 2 and x_tr is not None:
            g_raw_vecs = np.stack([ga.reshape(-1) for _, _, ga in gated_raw_items], axis=0)
            g_raw_clusters = _cluster_by_write_dir(
                g_raw_vecs - g_raw_vecs.mean(axis=-1, keepdims=True), cos_thresh=0.80,
            )
            for g_cl in g_raw_clusters:
                if len(g_cl) >= 2:
                    g_cl_hc = [(gated_raw_items[idx][0], gated_raw_items[idx][1]) for idx in g_cl]
                    # Only consolidate a co-gated cluster if it has a clean un-gated/whole-kernel fit
                    # AND all gates in this cluster are non-trivially correlated (same gate regime).
                    wk_gcl = _try_whole_kernel_consolidation(ki, g_cl_hc)
                    if wk_gcl is not None:
                        local_banks.append(wk_gcl)
                        continue
                for idx in g_cl:
                    gated_remaining.append(gated_raw_items[idx])
        else:
            gated_remaining = gated_raw_items

        open_units: list[tuple[int, int, str, list[str]]] = []
        gated_units: list[tuple[int, int, str, str, np.ndarray]] = []
        unattr_units: list[tuple[int, int]] = []

        if not open_handled_coop:
            for h, c in open_all_hc:
                v_at = _attribute_unit_read(
                    f"L{l} OV {h}.{c}", ("v",), ly.ov[h, c, 1], nr_by_stream, nr_total,
                    in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
                )
                v_names = [s for s, _ in v_at]
                v_name = v_names[0] if v_names else "one"
                if v_name == "one":
                    unattr_units.append((h, c))
                else:
                    open_units.append((h, c, v_name, v_names))

        for h, c, g_act in gated_remaining:
            v_at = _attribute_unit_read(
                f"L{l} OV {h}.{c}", ("v",), ly.ov[h, c, 1], nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
            )
            v_names = [s for s, _ in v_at]
            v_name = v_names[0] if v_names else "one"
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
            # Uniform-attention `W_g`-gated OV channels (`sigmoid(w_g · r) * const_v`, where `W_v`
            # writes a constant so `v_name == "one"`): lift 1-DOF discrete indicators `(= s c)`,
            # `(none? s)`, `(< s c)`, `(>= s c)` over already-lifted discrete/int streams!
            rem_unattr: list[tuple[int, int]] = []
            if ki.kind == "uniform":
                for h_u, c_u in unattr_units:
                    oc_u = o_all[:, :, h_u, c_u]
                    act_u = ov_all[:, :, h_u * D + c_u]
                    g_pre_u = nr_q @ ly.ov[h_u, c_u, 0].astype(np.float64)
                    g_act_u = 1.0 / (1.0 + np.exp(-np.clip(g_pre_u, -40.0, 40.0)))
                    const_v_u = float(np.mean(oc_u))
                    lifted_u = False
                    if (
                        float(np.std(g_act_u)) >= 0.08
                        and abs(const_v_u) > 1e-4
                        and float(np.std(oc_u)) <= 0.10 * abs(const_v_u)
                        and float(np.var(oc_u)) < 0.05 * max(float(np.var(act_u)), 1e-10)
                        and _r2(act_u, g_act_u * const_v_u) >= 0.85
                    ):
                        g_at_u = _attribute_unit_read(
                            f"L{l} OV {h_u}.{c_u}", ("gate",), ly.ov[h_u, c_u, 0], nr_q_map, nr_q,
                            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
                        )
                        best_u_ind: tuple[float, Any, str] | None = None
                        for gn_u, _ in g_at_u:
                            gst_u = ledger.get(gn_u)
                            if (
                                gst_u is None or gst_u.is_hole or gst_u.is_feeder
                                or gst_u.kind not in ("int", "bool")
                                or gst_u.domain is None or not (2 <= gst_u.domain <= cfg.max_discrete_table)
                            ):
                                continue
                            gs_qu = gst_u.sym[:vs, -1:] if (Tq == 1 and gst_u.sym.shape[1] > 1) else gst_u.sym[:vs]
                            gs_nqu = (
                                (gst_u.is_none[:vs, -1:] if (Tq == 1 and gst_u.is_none.shape[1] > 1) else gst_u.is_none[:vs])
                                if gst_u.is_none is not None
                                else None
                            )
                            ind_u = _analyze_discrete_indicator(gs_qu, gs_nqu, act_u, gn_u, gst_u.domain, min_r2=0.85)
                            if ind_u is not None and (best_u_ind is None or ind_u[1] > best_u_ind[0]):
                                best_u_ind = (ind_u[1], ind_u[0], gn_u)
                        if best_u_ind is not None:
                            local_banks.append({
                                "kind": "bool", "domain": 2, "expr": best_u_ind[1],
                                "ov_units": [(h_u, c_u)], "kernel": ki,
                                "note": f"btga uniform W_g-gated 1-DOF indicator of {best_u_ind[2]} (r2={best_u_ind[0]:.2f})",
                            })
                            lifted_u = True
                    if not lifted_u:
                        rem_unattr.append((h_u, c_u))
            else:
                rem_unattr = unattr_units
            if rem_unattr:
                local_banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                    "ov_units": rem_unattr,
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
                cv_bk = _try_composite_ov_value(ki, ulist) if (l >= 1 and (is_comp_ki or ki.kind == "uniform" or is_gather_ki)) else None
                if cv_bk is not None:
                    local_banks.append(cv_bk)
                    continue
                local_banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams + [vn])), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"open OV reading hole ({vn})",
                })
                continue
            # Arbitrary-depth `L >= 2` lifted-stream `gather` value binding: even when `W_v` attributes
            # to `"in"` (shared embedding space), test binding to ANY previously lifted `int` stream!
            if l >= 1 and is_gather_ki and B_tr >= 2 and x_tr is not None:
                wk_g = _try_whole_kernel_consolidation(ki, ulist, allow_single=True)
                if wk_g is not None:
                    local_banks.append(wk_g)
                    continue
            Wo_bank = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
            svs = np.linalg.svd(Wo_bank, compute_uv=False)
            eff_rank = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            if ki.kind == "uniform" and vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                if eff_rank >= 2:
                    local_banks.append({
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
                    local_banks.append({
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
                    local_banks.append({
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
                local_banks.append({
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
                if qst_g.domain is not None and qst_g.domain <= int(nr_total.shape[1]) and (qst_g.is_none is None or not bool(qst_g.is_none[:vs].any())):
                    is_total_gather = True
            def_ex = "'none" if (ki.kind == "attend" and ki.is_bool_score and vs_s.kind == "int" and not is_total_gather) else None
            ex_a, k_a = _build_attend_expr(ki, vn, vs_s.kind, default_expr=def_ex)
            note_a = f"btga open attend ({ki.kind})"
            # Near-tie softness check on continuous `real` open-gated attend: compare hard `attend` vs soft `attend~`!
            if (
                ki.kind == "attend" and not ki.soft and ki.notes == "soft-tie"
                and vs_s.kind == "real" and x_tr is not None and B_tr >= 2
            ):
                sc_t_o = ki.score_expr if abs(ki.temp - 1.0) < 0.15 else ["/", ki.score_expr, _round_clean(ki.temp)]
                ex_soft_o = ["attend~", ["j"], sc_t_o, ["at", "j", vn]]
                sv_h_o = decompile_composite._eval_expr_cached(lst, ex_a, x_tr, bindings_ov, env_tr)
                sv_s_o = decompile_composite._eval_expr_cached(lst, ex_soft_o, x_tr, bindings_ov, env_tr)
                if sv_h_o is not None and sv_s_o is not None:
                    half_o = max(1, B_tr // 2)
                    sh_np = sv_h_o.data.detach().cpu().numpy().astype(np.float64)
                    ss_np = sv_s_o.data.detach().cpu().numpy().astype(np.float64)
                    if Tq == 1 and sh_np.shape[1] > 1:
                        sh_np, ss_np = sh_np[:, -1:], ss_np[:, -1:]
                    yh_ho, _ = _fit_linear_proj(sh_np[:half_o].reshape(-1, 1), delta_b[:half_o].reshape(-1, d), sh_np[half_o:].reshape(-1, 1))
                    yh_so, _ = _fit_linear_proj(ss_np[:half_o].reshape(-1, 1), delta_b[:half_o].reshape(-1, d), ss_np[half_o:].reshape(-1, 1))
                    if _r2_multi(delta_b[half_o:].reshape(-1, d), yh_so) >= _r2_multi(delta_b[half_o:].reshape(-1, d), yh_ho) + 0.02:
                        ex_a, k_a = ex_soft_o, "real"
                        note_a = "btga open soft-tie attend~"
            dom_a = (int(nr_total.shape[1]) if (ki.kind == "anti~" and vs_s.is_pos) else (vs_s.domain if k_a == vs_s.kind else None))
            local_banks.append({
                "kind": k_a, "domain": dom_a,
                "expr": ex_a,
                "ov_units": ulist, "kernel": ki,
                "is_pos": (vs_s.is_pos and k_a == "int"),
                "is_pos_clock": False,
                "note": note_a,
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
                local_banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted({gn, vn}), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"gated OV reading hole ({gn}, {vn})",
                })
                continue

            # 2a. Disjoint discrete partition gate -> v4 `(count-of gn)` (strictly verified on train split!)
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
                is_partition = False
                if len(set(peaks)) >= 2 and B_tr >= 2:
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
                    r2_cnt = _r2_multi(delta_c[half:].reshape(-1, d), Yh_c)
                    g_part_clean = float(np.std(g_sum)) < 0.35 and float(np.mean(g_sum)) > 0.5
                    if r2_cnt >= 0.85 or (g_part_clean and r2_cnt >= 0.72):
                        is_partition = True
                if is_partition:
                    local_banks.append({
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
                    local_banks.append({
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
                    local_banks.append({
                        "kind": "int", "domain": p,
                        "expr": ["%", ["+", ["gather", vn, 0], vn], p],
                        "ov_units": ulist, "kernel": ki, "note": f"btga gated OV Fourier quadrature Z_{p}",
                    })
                    continue

            # 2b. Staggered continuous `x`-gate -> v4 `(rank gn)` (strictly `j <= i` when `lst.causal`!)
            if gs.kind == "real" and len(gulist) >= 2:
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
                    local_banks.append({
                        "kind": "int", "domain": T_g,
                        "expr": best_rk_ex,
                        "ov_units": ulist, "kernel": ki, "note": "btga staggered rank",
                    })
                    continue

            # 2c. Cluster gated units by gate activation correlation (v4: always `(if pred expr 0)`, never `(at pred expr)`!)
            g_vecs = np.stack([ga.reshape(-1) for _, _, ga in gulist], axis=0)
            g_clusters = _cluster_by_write_dir(g_vecs - g_vecs.mean(axis=-1, keepdims=True), cos_thresh=0.80)
            gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
            gs_nq = (
                (gs.is_none[:vs, -1:] if (Tq == 1 and gs.is_none.shape[1] > 1) else gs.is_none[:vs])
                if gs.is_none is not None
                else None
            )
            for cl in g_clusters:
                sub_u = [ulist[idx] for idx in cl]
                g0 = gulist[cl[0]][2]
                g_pred = None
                if (
                    gs.kind in ("int", "bool")
                    and gs.domain is not None
                    and 2 <= gs.domain <= cfg.max_discrete_table
                ):
                    g_pred = _analyze_discrete_indicator(gs_q, gs_nq, g0, gn, gs.domain)
                if g_pred is None:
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
                    # If `ki.kind == "uniform"` and `o_c` is effectively constant (`sigmoid(w_g · r) * const_v`),
                    # lift directly as the 1-DOF boolean indicator `g_pred[0]` (verified on `act_c` R² >= 0.85)!
                    h_g0, c_g0 = sub_u[0]
                    act_g0 = ov_all[:, :, h_g0 * D + c_g0]
                    oc_g0 = o_all[:, :, h_g0, c_g0]
                    cv_g0 = float(np.mean(oc_g0))
                    if (
                        ki.kind == "uniform"
                        and abs(cv_g0) > 1e-4
                        and float(np.std(oc_g0)) <= 0.10 * abs(cv_g0)
                        and float(np.var(oc_g0)) < 0.05 * max(float(np.var(act_g0)), 1e-10)
                        and _r2(act_g0, g0 * cv_g0) >= 0.85
                        and gs.kind in ("int", "bool")
                        and gs.domain is not None
                        and 2 <= gs.domain <= cfg.max_discrete_table
                        and _analyze_discrete_indicator(gs_q, gs_nq, act_g0, gn, gs.domain, min_r2=0.85) is not None
                    ):
                        local_banks.append({
                            "kind": "bool", "domain": 2, "expr": g_pred[0],
                            "ov_units": sub_u, "kernel": ki,
                            "note": f"btga uniform W_g-gated 1-DOF indicator ({gn})",
                        })
                    else:
                        zero_lit: Any = 0.0 if k_inner == "real" else 0
                        ex = ["if", g_pred[0], ex_inner, zero_lit]
                        local_banks.append({
                            "kind": k_inner, "domain": vs_s.domain if k_inner == vs_s.kind else None,
                            "expr": ex,
                            "ov_units": sub_u, "kernel": ki, "note": "btga if-gated attend",
                        })
                elif gs.kind == "real" and k_inner == "real":
                    local_banks.append({
                        "kind": "real", "domain": None, "expr": ["*", gn, ex_inner],
                        "ov_units": sub_u, "kernel": ki, "note": "btga bilinear product",
                    })
                else:
                    # Fallback: try un-gated `(attend kernel val)` (e.g. `rotate` / `hop2` with soft positive gate scaling!)
                    # `verify_bank_patch` strictly falsifies this if the gate actually mattered!
                    def_f = "'none" if (ki.kind == "attend" and ki.is_bool_score and v_k_use == "int") else None
                    ex_ug, k_ug = _build_attend_expr(ki, v_ex_use, v_k_use, default_expr=def_f)
                    dom_ug = vs_s.domain if k_ug == vs_s.kind else None
                    local_banks.append({
                        "kind": k_ug, "domain": dom_ug, "expr": ex_ug,
                        "ov_units": sub_u, "kernel": ki,
                        "is_pos": (vs_s.is_pos and k_ug == "int"),
                        "is_pos_clock": False,
                        "note": f"btga softly-gated attend ({ki.kind})",
                    })

        # FM3-safe whole-kernel OV consolidation:
        # Preserve distinct verified gate/value clusters when `>= 2` distinct expressions verify cleanly;
        # consolidate specifically when per-channel splitting left unresolved holes/unverified fragments
        # OR when multiple fragments share the same underlying stream!
        is_anova_ki = ki.notes.startswith("anova") or (_extract_pos_key_preds_from_kernel(ki, ledger) is not None)
        if (len(items) >= 2 or is_anova_ki) and B_tr >= 2 and x_tr is not None:
            verified_local: list[dict[str, Any]] = []
            unverified_local: list[dict[str, Any]] = []
            for bk_l in local_banks:
                if bk_l.get("kind") == "hole":
                    unverified_local.append(bk_l)
                elif _eval_bank_train_r2(bk_l) >= 0.72:
                    verified_local.append(bk_l)
                else:
                    unverified_local.append(bk_l)
            distinct_ver_exprs = {shrdlu.format_expr(bk_l["expr"]) for bk_l in verified_local}
            if len(distinct_ver_exprs) >= 2:
                # Multiple distinct sub-head circuits verified cleanly: keep them intact!
                if unverified_local:
                    rem_u = [hc for bk_u in unverified_local for hc in bk_u["ov_units"]]
                    wk_rem = _try_whole_kernel_consolidation(ki, rem_u, allow_single=is_anova_ki)
                    if wk_rem is not None:
                        local_banks = verified_local + [wk_rem]
            elif not (len(local_banks) == 1 and len(verified_local) == 1):
                # Either unresolved fragments exist OR multiple fragments share one stream: try whole-kernel consolidation!
                all_u_wk = [(h, c) for h, c, _ in items]
                wk_bk = _try_whole_kernel_consolidation(ki, all_u_wk, allow_single=is_anova_ki)
                if wk_bk is not None:
                    banks.append(wk_bk)
                    continue

        n_banks_before = len(banks)
        banks.extend(local_banks)

        # Lever 2 pooled fallback: if per-(g,v) lifting fragmented hole-reading OV units under
        # this shared kernel into multiple holes, pool them and test `_try_composite_ov_value`
        # (and even if unlifted, keep them consolidated as ONE co-kernel hole instead of shattering!)
        hole_idxs = [
            idx_b for idx_b in range(n_banks_before, len(banks))
            if banks[idx_b].get("kind") == "hole"
        ]
        if hole_idxs:
            pooled_u = [hc for idx_b in hole_idxs for hc in banks[idx_b]["ov_units"]]
            cv_pool = _try_composite_ov_value(ki, pooled_u) if l >= 1 else None
            if cv_pool is not None:
                hole_set = set(hole_idxs)
                banks = [bk for idx_b, bk in enumerate(banks) if idx_b not in hole_set]
                banks.append(cv_pool)
            elif len(hole_idxs) >= 2:
                hole_set = set(hole_idxs)
                in_refs_h: set[str] = set(ki.q_streams + ki.k_streams)
                for idx_b in hole_idxs:
                    _collect_refs(banks[idx_b]["expr"], in_refs_h)
                banks = [bk for idx_b, bk in enumerate(banks) if idx_b not in hole_set]
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted(r for r in in_refs_h if r in ledger and r != "one"), "real"),
                    "ov_units": pooled_u,
                    "kernel": ki,
                    "note": f"co-kernel OV hole ({len(pooled_u)} units, {ki.kind})",
                })

    # Same-layer multi-head `bTGA` joint lifting when `>= 2` heads remain holes OR partial key/shift partitions!
    if B_tr >= 4 and x_tr is not None:
        def _is_partial_partition_bank(bk_p: dict[str, Any]) -> bool:
            ki_p = bk_p.get("kernel")
            if ki_p is None:
                return False
            if "key-partitioned" in ki_p.notes:
                return True
            sc_p = ki_p.score_expr
            if isinstance(sc_p, list) and len(sc_p) == 4 and sc_p[0] == "if" and isinstance(sc_p[1], list) and sc_p[1][:1] == ["and"]:
                s_fmt = shrdlu.format_expr(sc_p[1])
                if "(%" in s_fmt and ("(<>" in s_fmt or "(in?" in s_fmt):
                    return True
            return False

        cand_joint_sets: list[list[int]] = []
        all_hole_idxs = [i for i, bk in enumerate(banks) if bk.get("kind") == "hole"]
        if len({h for i in all_hole_idxs for h, _ in banks[i]["ov_units"]}) >= 2:
            cand_joint_sets.append(all_hole_idxs)
        part_idxs = [i for i, bk in enumerate(banks) if bk.get("kind") != "hole" and _is_partial_partition_bank(bk)]
        if part_idxs:
            comb_idxs = sorted(set(part_idxs + all_hole_idxs))
            if len({h for i in comb_idxs for h, _ in banks[i]["ov_units"]}) >= 2 and comb_idxs not in cand_joint_sets:
                cand_joint_sets.append(comb_idxs)

        for idx_set in cand_joint_sets:
            pooled_j = [hc for i in idx_set for hc in banks[i]["ov_units"]]
            j_res = _try_lift_btga_layer_joint(
                lst, l, ly, layer_cache, head_kernels, pooled_j, ledger, x_tr, vs, cfg,
                env_tr=env_tr, bindings_cur=bindings_ov,
            )
            if j_res is not None:
                ex_j, k_j, dom_j, nt_j, isp_j = j_res
                rep_ki = banks[idx_set[0]]["kernel"]
                rm_set = set(idx_set)
                banks = [bk for i, bk in enumerate(banks) if i not in rm_set]
                banks.append({
                    "kind": k_j, "domain": dom_j, "expr": ex_j,
                    "ov_units": pooled_j, "kernel": rep_ki,
                    "is_pos": isp_j, "is_pos_clock": False,
                    "note": nt_j,
                })
                break

    return banks, ejected
