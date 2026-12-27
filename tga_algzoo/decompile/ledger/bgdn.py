"""bGDN head lifting for the Typed Stream Ledger."""

from __future__ import annotations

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
    _analyze_1d_curve,
    _attribute_unit_read,
    _attribute_vector,
    _classify_conv_taps,
    _corr,
    _eval_expr_on_env,
    _eval_simple_1d_pred,
    _features_from_sym,
    _fit_linear_proj,
    _r2,
    _r2_multi,
    _round_clean,
    _shift_array,
)


def _try_lift_bgdn_head(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    x_tr: torch.Tensor,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
    r_in_tr: torch.Tensor | None = None,
) -> list[tuple[Any, str, int | None, list[int], str, bool]]:
    """Stage 3b: Derive v4 candidate `(expr, kind, domain, ov_cols, note, is_pos)` circuits on `[:vs]`."""
    D = ly.head_dim
    active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
    if not active_ov:
        return []

    alpha_h = layer_cache["alpha"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    beta_h = layer_cache["beta"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    o_h = layer_cache["o"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    ov_h = layer_cache["ov"][:vs, :, h * D : (h + 1) * D].detach().cpu().numpy().astype(np.float64)
    k_h = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq, _ = o_h.shape
    T = alpha_h.shape[1]

    # True DeltaNet effective recurrence physics: S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    # Use median over time so 4-tap conv zero-padding transients at `t = 0, 1` don't skew steady-state `k_const`!
    if T >= 2:
        k_dot_prev = np.sum(k_h[:, 1:] * k_h[:, :-1], axis=-1)
        k_const = float(np.median(k_dot_prev))
        rho_eff_arr = alpha_h[:, 1:] * (1.0 - beta_h[:, 1:] * (k_dot_prev ** 2))
        rho_eff_med = float(np.median(rho_eff_arr))
        rho_eff_std = float(np.std(rho_eff_arr))
    else:
        k_const = 1.0
        rho_eff_arr = alpha_h * (1.0 - beta_h)
        rho_eff_med = float(np.median(rho_eff_arr))
        rho_eff_std = float(np.std(rho_eff_arr))

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}

    def _maybe_wrap_bgdn_gate(
        ex: Any, kind: str, dom: int | None, cols: list[int], note: str, is_p: bool
    ) -> tuple[Any, str, int | None, list[int], str, bool]:
        """If `W_g` cleanly binary-gates `cols` on a non-hole stream (e.g. `(= in 1)`), wrap as `(if pred ex 0)`."""
        if not cols or kind in ("vec", "dict"):
            return (ex, kind, dom, cols, note, is_p)
        g_stack = np.stack([
            1.0 / (1.0 + np.exp(-np.clip(nr_q @ ly.ov[h, c, 0].astype(np.float64), -40.0, 40.0)))
            for c in cols
        ], axis=-1)
        g_mean = g_stack.mean(axis=-1)
        if float(np.std(g_mean)) < 0.22:
            return (ex, kind, dom, cols, note, is_p)
        c_g0 = max(cols, key=lambda c: float(np.linalg.norm(ly.ov[h, c, 0])))
        g_at = _attribute_unit_read(
            f"L{l} OV {h}.{c_g0}", ("gate",), ly.ov[h, c_g0, 0], nr_q_map, nr_q,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if not g_at:
            return (ex, kind, dom, cols, note, is_p)
        gn = g_at[0][0]
        gs = ledger.get(gn)
        if gs is None or gs.is_hole or gs.kind in ("vec", "dict"):
            return (ex, kind, dom, cols, note, is_p)
        gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
        g_res = _analyze_1d_curve(gs_q, g_mean, gn, gs.kind, gs.domain)
        if g_res is None or g_res[2] != "bool":
            return (ex, kind, dom, cols, note, is_p)
        g_pred = g_res[0]
        ind = _eval_simple_1d_pred(g_pred, gs_q)
        on_m = ind > 0.5
        if on_m.any() and (~on_m).any():
            m_on = float(g_mean[on_m].mean())
            m_off = float(g_mean[~on_m].mean())
            if m_off > m_on + 0.35:
                g_pred = ["not", g_pred]
                m_on, m_off = m_off, m_on
            if m_on >= 0.55 and m_off <= 0.18:
                z_lit: Any = 0.0 if kind == "real" else (False if kind == "bool" else 0)
                return (["if", g_pred, ex, z_lit], kind, dom, cols, f"{note} (W_g gated)", False)
        return (ex, kind, dom, cols, note, is_p)

    # Lever 1: Use exact cached pre-RMSNorm_D `out_raw` directly from `base_run` when available!
    out_raw_all = layer_cache.get("out_raw")
    o_raw_h: np.ndarray | None = (
        out_raw_all[:vs, :, h].detach().cpu().numpy().astype(np.float64)
        if out_raw_all is not None
        else None
    )
    if o_raw_h is None and r_in_tr is not None and Tq == T and len(active_ov) <= 4:
        try:
            un_l = lens.unroll_bgdn_layer(ly, r_in_tr)
            o_raw_h = un_l.o_raw[:, :, h].detach().cpu().numpy().astype(np.float64)
        except Exception:
            o_raw_h = None

    def _dual_bgdn_r2(feats_3d: np.ndarray, cols_eval: list[int]) -> float:
        """Lever 1 helper: max held-out train-split R² across post-norm `o_h` and pre-norm `out_raw_h`."""
        if B_tr < 2:
            return 0.0
        half_d = max(1, B_tr // 2)
        fdim_d = feats_3d.shape[-1]
        X_d0 = feats_3d[:half_d].reshape(-1, fdim_d)
        X_d1 = feats_3d[half_d:].reshape(-1, fdim_d)
        Y_o0 = o_h[:half_d, :, cols_eval].reshape(-1, len(cols_eval))
        Y_o1 = o_h[half_d:, :, cols_eval].reshape(-1, len(cols_eval))
        yh_o, _ = _fit_linear_proj(X_d0, Y_o0, X_d1)
        best_r = _r2_multi(Y_o1, yh_o)
        if o_raw_h is not None:
            Y_r0 = o_raw_h[:half_d, :, cols_eval].reshape(-1, len(cols_eval))
            Y_r1 = o_raw_h[half_d:, :, cols_eval].reshape(-1, len(cols_eval))
            yh_r, _ = _fit_linear_proj(X_d0, Y_r0, X_d1)
            best_r = max(best_r, _r2_multi(Y_r1, yh_r))
        return best_r

    def attr_conv_read(w: np.ndarray, c_tap: np.ndarray, unit_name: str = "", side: str = "v") -> tuple[str, str, list[int]]:
        ck, lags = _classify_conv_taps(c_tap)
        if unit_name:
            at = _attribute_unit_read(
                unit_name, (side,), w, nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
            )
        else:
            at = _attribute_vector(w, nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
        return (at[0][0] if at else "one"), ck, lags

    def wrap_lag(sname: str, ck: str, lags: list[int]) -> Any:
        if ck == "shift" and lags and lags[0] > 0:
            return ["prev", sname, lags[0]]
        if ck == "diff" and len(lags) == 2:
            a_e = sname if lags[0] == 0 else ["prev", sname, lags[0]]
            b_e = sname if lags[1] == 0 else ["prev", sname, lags[1]]
            return ["-", a_e, b_e]
        return sname

    bindings_cur = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
    step_stream_nm = next((nm for nm, st in ledger.items() if st.is_pos_clock and not st.is_hole), None)

    # --- Regime 0: Per-Channel NoPE Positional Splitting (`pos_cols` vs `dyn_cols`) ---
    # Avoid FM3 (treating a multi-job head as one primitive): split out OV channels whose
    # activations are >= 82% batch-invariant (`pos_R2 >= 0.82`) into a positional circuit,
    # and run input-dependent Regimes 1..4c cleanly on the remaining `dyn_cols`!
    pos_results: list[tuple[Any, str, int | None, list[int], str, bool]] = []
    if (not lst.pos_embed) and Tq == T and T >= 2:
        pos_cols: list[int] = []
        dyn_cols: list[int] = []
        for c in active_ov:
            ov_c = ov_h[:, :, c]
            o_c = o_h[:, :, c]
            pm_ov_c = ov_c.mean(axis=0, keepdims=True)
            vp_ov_c = float(np.var(pm_ov_c))
            vr_ov_c = float(np.mean((ov_c - pm_ov_c) ** 2))
            r2_ov_c = vp_ov_c / (vp_ov_c + vr_ov_c + 1e-12) if vp_ov_c > 1e-8 else 0.0
            pm_o_c = o_c.mean(axis=0, keepdims=True)
            vp_o_c = float(np.var(pm_o_c))
            vr_o_c = float(np.mean((o_c - pm_o_c) ** 2))
            r2_o_c = vp_o_c / (vp_o_c + vr_o_c + 1e-12) if vp_o_c > 1e-8 else 0.0
            if max(r2_ov_c, r2_o_c) >= 0.82:
                pos_cols.append(c)
            else:
                dyn_cols.append(c)

        if pos_cols:
            ov_sub = ov_h[:, :, pos_cols]
            o_sub = o_h[:, :, pos_cols]
            pm_ov = ov_sub.mean(axis=0, keepdims=True)
            vp_ov = float(np.var(pm_ov))
            vr_ov = float(np.mean((ov_sub - pm_ov) ** 2))
            pos_r2_ov = vp_ov / (vp_ov + vr_ov + 1e-12) if vp_ov > 1e-8 else 0.0
            pm_o = o_sub.mean(axis=0, keepdims=True)
            vp_o = float(np.var(pm_o))
            vr_o = float(np.mean((o_sub - pm_o) ** 2))
            pos_r2_o = vp_o / (vp_o + vr_o + 1e-12) if vp_o > 1e-8 else 0.0
            pos_r2 = max(pos_r2_ov, pos_r2_o)
            p_arr = ov_sub if pos_r2_ov >= pos_r2_o else o_sub
            if pos_r2 > 0.84:
                p_ref = step_stream_nm if step_stream_nm is not None else ["step-index"]
                lifted_pos: tuple[Any, str, int | None, list[int], str, bool] | None = None
                if rho_eff_med < -0.50 and k_const > 0.85:
                    par_p = (np.arange(T) % 2 == 0).astype(np.float64)[None, :]
                    flat_p = p_arr.reshape(-1, len(pos_cols))
                    _, _, Vt_p = np.linalg.svd(flat_p - flat_p.mean(0), full_matrices=False)
                    pc1_p = (flat_p @ Vt_p[0]).reshape(B_tr, T)
                    r2_par_all = _corr(pc1_p, np.broadcast_to(par_p, (B_tr, T))) ** 2
                    r2_par_ss = _corr(pc1_p[:, 2:], np.broadcast_to(par_p[:, 2:], (B_tr, T - 2))) ** 2 if T >= 5 else 0.0
                    if r2_par_all > 0.85:
                        lifted_pos = (["=", ["%", p_ref, 2], 0], "bool", 2, pos_cols, "bgdn NoPE alternating parity", False)
                    elif r2_par_ss > 0.92:
                        # Steady-state `(-1)^step` with 4-tap conv startup phase at `t = 0, 1`:
                        mu_t = pc1_p.mean(axis=0)
                        mid_t = 0.5 * (float(mu_t.max()) + float(mu_t.min()))
                        bits_t = [bool(mu_t[ti] > mid_t) for ti in range(T)]
                        even_hi = bits_t[2]
                        par_expr: Any = ["=", ["%", p_ref, 2], 0 if even_hi else 1]
                        if bits_t[0] == even_hi and bits_t[1] != even_hi:
                            ex_par_ss = par_expr
                        else:
                            b0_e: Any = "#t" if bits_t[0] else "#f"
                            b1_e: Any = "#t" if bits_t[1] else "#f"
                            ex_par_ss = ["if", ["=", p_ref, 0], b0_e, ["if", ["=", p_ref, 1], b1_e, par_expr]]
                        lifted_pos = (ex_par_ss, "bool", 2, pos_cols, "bgdn NoPE alternating parity (conv-startup)", False)
                if lifted_pos is None and B_tr >= 2:
                    half = max(1, B_tr // 2)
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    centroids = p_arr[:half].mean(axis=0)
                    dists = np.sum((p_arr[half:, :, None, :] - centroids[None, None, :, :]) ** 2, axis=-1)
                    pos_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
                    if pos_acc >= 0.85:
                        ex_step: Any = ["step-index"] if step_stream_nm is None else step_stream_nm
                        lifted_pos = (ex_step, "int", T, pos_cols, f"bgdn NoPE step-index (probe={pos_acc:.2f})", True)
                if lifted_pos is None:
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    flat_p = p_arr.reshape(-1, len(pos_cols))
                    _, _, Vt_p = np.linalg.svd(flat_p - flat_p.mean(0), full_matrices=False)
                    pc1_p = (flat_p @ Vt_p[0]).reshape(B_tr, T)
                    rk1_p = float(np.var(pc1_p)) / (float(np.sum(np.var(flat_p, axis=0))) + 1e-12)
                    p_res = _analyze_1d_curve(pos_idx.astype(np.float64), pc1_p, p_ref, "int", T)
                    if p_res is not None and p_res[1] >= 0.985 and rk1_p >= 0.96:
                        pk = p_res[2]
                        lifted_pos = (p_res[0], pk, 2 if pk == "bool" else T, pos_cols, f"bgdn NoPE pos-feature (r2={p_res[1]:.2f})", False)
                    elif pos_r2 > 0.90 and B_tr >= 2:
                        half = max(1, B_tr // 2)
                        # 4-tap conv zero-padding prefix clock: `(min step k)` for `k in {1, 2, 3}` (strictly `k+1` states, never FM1 lookup!)
                        for k_clip in (1, 2, 3):
                            if k_clip >= T:
                                break
                            clip_idx = np.minimum(pos_idx, k_clip)
                            c_cents = np.stack([p_arr[:half][clip_idx[:half] == ci].mean(axis=0) for ci in range(k_clip + 1)], axis=0)
                            c_dists = np.sum((p_arr[half:, :, None, :] - c_cents[None, None, :, :]) ** 2, axis=-1)
                            if float((c_dists.argmin(-1) == clip_idx[half:]).mean()) >= 0.92:
                                lifted_pos = (["min", p_ref, k_clip], "int", k_clip + 1, pos_cols, f"bgdn NoPE conv-prefix min(step,{k_clip})", False)
                                break
                        if lifted_pos is None and 0.12 < rho_eff_med < 0.94:
                            dec_p = _round_clean(rho_eff_med)
                            lifted_pos = (["scan~", dec_p, 1.0], "real", None, pos_cols, f"bgdn NoPE pos-decay({dec_p})", False)
                    elif 0.12 < rho_eff_med < 0.94:
                        dec_p = _round_clean(rho_eff_med)
                        lifted_pos = (["scan~", dec_p, 1.0], "real", None, pos_cols, f"bgdn NoPE pos-decay({dec_p})", False)
                if lifted_pos is not None:
                    pos_results.append(lifted_pos)
                    if not dyn_cols:
                        return pos_results
                    active_ov = dyn_cols

    # --- Regime 1: Stateless causal shift/conv (`alpha ≈ 0` OR constant-key `beta ≈ 1` so `rho_eff ≈ 0`!) ---
    is_stateless = (
        float(np.quantile(alpha_h, 0.90)) < 0.15
        or (T >= 2 and k_const > 0.85 and abs(rho_eff_med) < 0.12 and rho_eff_std < 0.18)
    )
    if is_stateless:
        by_shift: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
        smooth_cols: list[tuple[int, str, list[int]]] = []
        for c in active_ov:
            sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
            if sn != "one" and not ledger[sn].is_hole:
                if ck in ("shift", "diff"):
                    by_shift.setdefault((sn, ck, tuple(lags)), []).append(c)
                elif ck == "smooth" and lags:
                    smooth_cols.append((c, sn, lags))
        out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
        for (sn, ck, lags_t), cols in by_shift.items():
            st = ledger[sn]
            ex = wrap_lag(sn, ck, list(lags_t))
            kind_s = st.kind if ck == "shift" else "real"
            dom_s = st.domain if ck == "shift" else None
            # Only lag-0 identity copy preserves `is_pos_clock` (lag > 0 is shifted, NOT `0..T-1`!)
            is_p_s = (st.is_pos_clock and (not lags_t or lags_t[0] == 0)) if ck == "shift" else False
            # Check rectified/thresholded `SiLU(v_conv)` for lag-0 continuous `x` or discrete indicator!
            if ck == "shift" and (not lags_t or lags_t[0] == 0) and len(cols) == 1:
                o_c = o_h[:, :, cols[0]]
                sq_s = st.sym[:vs, -1:] if (Tq == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
                c_1d = _analyze_1d_curve(sq_s, o_c, sn, st.kind, st.domain)
                if c_1d is not None and c_1d[1] >= 0.88 and c_1d[0] != sn:
                    ex, kind_s = c_1d[0], c_1d[2]
                    dom_s = 2 if kind_s == "bool" else (st.domain if kind_s == "int" else None)
                    is_p_s = False
            out.append(_maybe_wrap_bgdn_gate(ex, kind_s, dom_s, cols, "bgdn stateless conv prev", is_p_s))
        # Multi-tap smooth conv on a single real/int stream: check top-2 lags
        if smooth_cols:
            by_sm: dict[str, list[tuple[int, list[int]]]] = {}
            for c, sn, lags in smooth_cols:
                by_sm.setdefault(sn, []).append((c, lags))
            for sn, c_list in by_sm.items():
                st = ledger[sn]
                cols = [c for c, _ in c_list]
                if st.kind == "real" and Tq == T:
                    # Fit linear combo of top 2 taps on `o_h[:, :, cols]`
                    lag_cands = sorted({lg for _, lgs in c_list for lg in lgs[:2]})[:2]
                    if len(lag_cands) == 1:
                        lg0 = lag_cands[0]
                        ex_sm: Any = sn if lg0 == 0 else ["prev", sn, lg0]
                        out.append(_maybe_wrap_bgdn_gate(ex_sm, "real", None, cols, "bgdn stateless conv smooth", False))
                    elif len(lag_cands) == 2:
                        l0, l1 = lag_cands[0], lag_cands[1]
                        s0 = _shift_array(st.sym[:vs], l0)
                        s1 = _shift_array(st.sym[:vs], l1)
                        e0: Any = sn if l0 == 0 else ["prev", sn, l0]
                        e1: Any = sn if l1 == 0 else ["prev", sn, l1]
                        flat_sm = o_h[:, :, cols].reshape(-1, len(cols))
                        _, _, Vt_sm = np.linalg.svd(flat_sm - flat_sm.mean(0), full_matrices=False)
                        pc1_sm = (flat_sm @ Vt_sm[0]).reshape(B_tr, T)
                        X_2l = np.stack([s0.reshape(-1), s1.reshape(-1), np.ones(B_tr * T)], axis=1)
                        w_2l, *_ = np.linalg.lstsq(X_2l, pc1_sm.reshape(-1), rcond=None)
                        if _r2(pc1_sm.reshape(-1), X_2l @ w_2l) >= 0.80 and abs(w_2l[0]) > 1e-4:
                            rat = float(w_2l[1] / w_2l[0])
                            if abs(rat - 1.0) < 0.25:
                                ex_sm = ["+", e0, e1]
                            elif abs(rat + 1.0) < 0.25:
                                ex_sm = ["-", e0, e1]
                            else:
                                ex_sm = ["+", e0, ["*", _round_clean(rat), e1]]
                            out.append(_maybe_wrap_bgdn_gate(ex_sm, "real", None, cols, "bgdn stateless 2-tap conv", False))
        if out:
            return pos_results + out

    # --- Regime 2: Negative-eigenvalue `prefix-parity` / `scan-group` (`max(beta) > 1.25`) ---
    if float(np.quantile(beta_h, 0.95)) > 1.25:
        b_attr = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        # Constant `beta ≈ 2.0` Householder reflections (e.g. `s3_compose h1`!) carry the group element in `k`, NOT `b_read`!
        gen_name: str | None = b_attr[0][0] if (b_attr and not ledger[b_attr[0][0]].is_hole) else None
        if gen_name is None:
            k_votes: dict[str, float] = {}
            for j_k in range(D):
                if np.linalg.norm(ly.k[h, j_k]) <= cfg.active_eps:
                    continue
                sn_k, _, _ = attr_conv_read(ly.k[h, j_k], ly.k_conv[h, j_k], f"L{l} K {h}.{j_k}", "k")
                if sn_k != "one" and not ledger[sn_k].is_hole:
                    k_votes[sn_k] = k_votes.get(sn_k, 0.0) + float(np.linalg.norm(ly.k[h, j_k]))
            if k_votes:
                gen_name = max(k_votes, key=k_votes.get)

        if gen_name is not None:
            bs_name = gen_name
            bs = ledger[bs_name]
            bs_sym = bs.sym[:vs]
            if b_attr and b_attr[0][0] == bs_name:
                trig_res = _analyze_1d_curve(bs_sym, (beta_h > 1.2).astype(np.float64), bs_name, bs.kind, bs.domain)
                if trig_res is not None and trig_res[2] == "bool":
                    trig_expr = trig_res[0]
                    ex_par = ["prefix-parity", trig_expr]
                    sv_tog = _eval_expr_on_env(lst, ex_par, x_tr, bindings_cur)
                    if sv_tog is not None:
                        tog_v = sv_tog.data.cpu().numpy()
                        if Tq == 1:
                            tog_v = tog_v[:, -1:]
                        for is_post_g, o_cand in ((False, o_h[:, :, active_ov]), (True, ov_h[:, :, active_ov])):
                            flat_o = o_cand.reshape(-1, len(active_ov))
                            _, _, Vt = np.linalg.svd(flat_o - flat_o.mean(0), full_matrices=False)
                            pc1 = (flat_o @ Vt[0]).reshape(B_tr, Tq)
                            if _corr(pc1, tog_v) ** 2 > 0.85:
                                if is_post_g:
                                    return pos_results + [(ex_par, "bool", 2, active_ov, "bgdn Householder prefix-parity", False)]
                                return pos_results + [_maybe_wrap_bgdn_gate(ex_par, "bool", 2, active_ov, "bgdn Householder prefix-parity", False)]

            # 2b. Finite-group Cayley table & commutator verification (`(mod+ G)` / `s3-mul` / `d4-mul`)
            if bs.kind == "int" and bs.domain is not None and 2 <= bs.domain <= 8:
                kh = k_h
                G = bs.domain
                si = np.clip(np.rint(bs_sym).astype(np.int64), 0, G - 1)
                Ts: list[np.ndarray] = []
                for g in range(G):
                    mg = si == g
                    if mg.any():
                        kg = kh[mg]
                        ag = alpha_h[mg]
                        bg = beta_h[mg]
                        kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / max(1, kg.shape[0])
                        Ts.append(float(ag.mean()) * np.eye(D) - kkT)
                    else:
                        Ts.append(np.eye(D))
                max_comm = max(
                    float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
                    for i in range(G) for j in range(i + 1, G)
                )
                g_cands: list[Any] = []
                if G == 6 and max_comm > 0.15:
                    g_cands.append("s3-mul")
                elif G == 8 and max_comm > 0.15:
                    g_cands.append("d4-mul")
                g_cands.append(["mod+", G])
                for g_op in g_cands:
                    ex_g = ["scan-group", g_op, bs_name]
                    sv_g = _eval_expr_on_env(lst, ex_g, x_tr, bindings_cur)
                    if sv_g is not None:
                        gv = sv_g.data.cpu().numpy()
                        if Tq == 1:
                            gv = gv[:, -1:]
                        g_oh = np.eye(G, dtype=np.float64)[np.clip(np.rint(gv).astype(np.int64), 0, G - 1)]
                        if _dual_bgdn_r2(g_oh, active_ov) > 0.78:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_g, "int", G, active_ov, f"bgdn finite group {shrdlu.format_expr(g_op)}", False)]

    # --- Regime 3: Associative dict (`scan-dict` / `scan-dict~` / `dict-lookup`) ---
    active_k = [j for j in range(D) if np.linalg.norm(ly.k[h, j]) > cfg.active_eps]
    active_q = [i for i in range(D) if np.linalg.norm(ly.q[h, i]) > cfg.active_eps]
    if len(active_k) >= 2 and len(active_q) >= 2 and float(np.quantile(beta_h, 0.95)) > 0.15:
        def majority_stream(reads_mat: np.ndarray, convs_mat: np.ndarray, idxs: list[int], role: str) -> tuple[str, str, list[int]] | None:
            votes: dict[tuple[str, str, tuple[int, ...]], float] = {}
            side = "k" if role == "K" else "q"
            for idx in idxs:
                sn, ck, lags = attr_conv_read(reads_mat[idx], convs_mat[idx], f"L{l} {role} {h}.{idx}", side)
                if sn != "one" and ck == "shift":
                    votes[(sn, ck, tuple(lags))] = votes.get((sn, ck, tuple(lags)), 0.0) + float(np.linalg.norm(reads_mat[idx]))
            if not votes:
                return None
            best = max(votes.items(), key=lambda kv: kv[1])[0]
            return best[0], best[1], list(best[2])

        k_maj = majority_stream(ly.k[h], ly.k_conv[h], active_k, "K")
        q_maj = majority_stream(ly.q[h], ly.q_conv[h], active_q, "Q")

        if k_maj is not None and q_maj is not None:
            ks_n, k_ck, k_lags = k_maj
            qs_n, q_ck, q_lags = q_maj
            ks, qs = ledger[ks_n], ledger[qs_n]
            if ks.kind == "int" and qs.kind == "int" and ks.domain is not None and qs.domain is not None:
                k_lag = k_lags[0] if k_lags else 0
                q_lag = q_lags[0] if q_lags else 0
                qr_h = layer_cache["q_routed"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
                kh = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
                k_sym_lag = _shift_array(ks.sym[:vs], k_lag)
                q_sym_lag = _shift_array(qs.sym[:vs], q_lag)
                if Tq == 1:
                    q_sym_lag = q_sym_lag[:, -1:]
                K_dom = min(ks.domain, qs.domain)

                kv_matched = False
                best_matched: list[int] = []
                key_remap: dict[int, int] | None = None
                if K_dom <= cfg.max_discrete_table:
                    k_proto = np.zeros((K_dom, D), dtype=np.float64)
                    q_proto = np.zeros((K_dom, D), dtype=np.float64)
                    k_seen = np.zeros(K_dom, dtype=bool)
                    q_seen = np.zeros(K_dom, dtype=bool)
                    t0 = max(k_lag, 0)
                    ki_v = np.clip(np.rint(k_sym_lag[:, t0:]).astype(np.int64), 0, K_dom - 1)
                    qi_v = np.clip(np.rint(q_sym_lag).astype(np.int64), 0, K_dom - 1)
                    for c in range(K_dom):
                        mk = ki_v == c
                        if mk.any():
                            k_proto[c] = kh[:, t0:][mk].mean(axis=0)
                            k_seen[c] = True
                        mq = qi_v == c
                        if mq.any():
                            q_proto[c] = qr_h[mq].mean(axis=0)
                            q_seen[c] = True
                    sim = q_proto @ k_proto.T
                    for sgn in (1.0, -1.0):
                        S_m = sgn * sim
                        matched = []
                        for c in range(K_dom):
                            if not (k_seen[c] and q_seen[c]):
                                continue
                            others = [S_m[c, c2] for c2 in range(K_dom) if c2 != c and k_seen[c2]]
                            if others and S_m[c, c] > max(others) + 0.15 and S_m[c, c] > 0.25:
                                matched.append(c)
                        if len(matched) > len(best_matched):
                            best_matched = matched
                    kv_matched = len(best_matched) >= 2
                    # Non-diagonal B_h key remapping check when diagonal failed
                    if not kv_matched:
                        for sgn in (1.0, -1.0):
                            S_m = sgn * sim
                            rmap: dict[int, int] = {}
                            for c in range(K_dom):
                                if not q_seen[c]:
                                    continue
                                valid_k = [c2 for c2 in range(K_dom) if k_seen[c2]]
                                if len(valid_k) < 2:
                                    continue
                                pk = max(valid_k, key=lambda c2: float(S_m[c, c2]))
                                oth = [float(S_m[c, c2]) for c2 in valid_k if c2 != pk]
                                if float(S_m[c, pk]) > max(oth) + 0.18 and float(S_m[c, pk]) > 0.25:
                                    rmap[c] = pk
                            if len(rmap) >= 2 and any(k_c != v_c for k_c, v_c in rmap.items()):
                                key_remap = rmap
                                best_matched = sorted(rmap.values())
                                kv_matched = True
                                break
                else:
                    dots = np.matmul(qr_h, np.swapaxes(kh, -1, -2))
                    eq = np.rint(q_sym_lag[:, :, None]) == np.rint(k_sym_lag[:, None, :])
                    if Tq == T:
                        tril_b = np.tril(np.ones((T, T), dtype=bool))[None]
                        eq = eq & tril_b
                        neq = (~eq) & tril_b
                    else:
                        neq = ~eq
                    if eq.sum() >= 5 and neq.sum() >= 10:
                        if abs(float(dots[eq].mean() - dots[neq].mean())) > 0.35:
                            kv_matched = True
                            best_matched = list(range(K_dom))

                if kv_matched:
                    by_vlag: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
                    for c in active_ov:
                        sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
                        if sn != "one" and ck == "shift":
                            by_vlag.setdefault((sn, ck, tuple(lags)), []).append(c)
                    kv_results: list[tuple[Any, str, int | None, list[int], str, bool]] = []
                    k_expr_base = wrap_lag(ks_n, k_ck, k_lags)
                    q_expr: Any = wrap_lag(qs_n, q_ck, q_lags)
                    if key_remap is not None:
                        q_expr = ["case", q_expr, *[[kc, vc] for kc, vc in sorted(key_remap.items())], ["else", q_expr]]
                    k_expr: Any = k_expr_base
                    if K_dom <= cfg.max_discrete_table and len(best_matched) < K_dom and best_matched == list(range(len(best_matched))):
                        k_expr = ["if", ["<", k_expr_base, len(best_matched)], k_expr_base, "'none"]
                    else:
                        b_at = _attribute_vector(ly.b_read[h], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
                        if b_at and float(np.std(beta_h)) > 0.25:
                            bs_n = b_at[0][0]
                            bs_s = ledger[bs_n]
                            g_res = _analyze_1d_curve(bs_s.sym[:vs], (beta_h > 0.4).astype(np.float64), bs_n, bs_s.kind, bs_s.domain)
                            if g_res is not None and g_res[2] == "bool":
                                k_expr = ["if", g_res[0], k_expr_base, "'none"]

                    # Check dynamic partial decay `(if reset? dec_lo dec_hi)` vs constant decay
                    a_med = float(np.median(alpha_h))
                    dec_expr: Any = 1 if a_med >= 0.94 else _round_clean(a_med)
                    if float(np.std(alpha_h)) > 0.08 and float(np.quantile(alpha_h, 0.10)) > 0.10:
                        a_at_d = _attribute_unit_read(
                            f"L{l} ALPHA {h}", ("a",), ly.a_read[h], nr_by_stream, nr_total,
                            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                        )
                        if a_at_d:
                            as_n = a_at_d[0][0]
                            as_s = ledger[as_n]
                            a_mid = float(np.median(alpha_h))
                            dr = _analyze_1d_curve(as_s.sym[:vs], (alpha_h < a_mid).astype(np.float64), as_n, as_s.kind, as_s.domain)
                            if dr is not None and dr[2] == "bool":
                                lo_m = alpha_h < a_mid
                                d_lo = _round_clean(float(np.median(alpha_h[lo_m])))
                                d_hi = _round_clean(float(np.median(alpha_h[~lo_m])))
                                if abs(float(d_hi) - float(d_lo)) >= 0.10:
                                    dec_expr = ["if", dr[0], d_lo, d_hi]

                    # Detect `'flip` (`beta_q95 > 1.5`) or `'add` (`beta_med < 0.35`) dict mode
                    b_med_kv = float(np.median(beta_h))
                    b_q95_kv = float(np.quantile(beta_h, 0.95))
                    dict_mode = "flip" if b_q95_kv > 1.5 else ("add" if b_med_kv < 0.35 else "overwrite")

                    for (vs_n, v_ck, v_lags_t), v_cols in by_vlag.items():
                        vs_s = ledger[vs_n]
                        v_expr = wrap_lag(vs_n, v_ck, list(v_lags_t))
                        is_hard_dec = (dec_expr == 1)
                        if is_hard_dec and dict_mode == "overwrite":
                            ex_kv: Any = ["dict-lookup", k_expr, v_expr, q_expr, "'none"]
                            kv_results.append((ex_kv, vs_s.kind, vs_s.domain, v_cols, "bgdn associative dict-lookup", vs_s.is_pos))
                        elif dict_mode in ("add", "flip"):
                            v_real = ["one-hot", v_expr, vs_s.domain] if (vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table) else ["real", v_expr]
                            op_d = "scan-dict" if is_hard_dec else "scan-dict~"
                            ex_kv = ["ref", [op_d, dec_expr, k_expr, v_real, f"'{dict_mode}"], q_expr]
                            rk = "vec" if (isinstance(v_real, list) and v_real[0] == "one-hot") else "real"
                            kv_results.append((ex_kv, rk, vs_s.domain if rk == "vec" else None, v_cols, f"bgdn associative {op_d} '{dict_mode}", False))
                        else:
                            # Soft decaying `scan-dict~` requires real or vec-of-real values
                            if vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                                v_real = ["one-hot", v_expr, vs_s.domain]
                                ex_kv = ["ref", ["scan-dict~", dec_expr, k_expr, v_real], q_expr]
                                kv_results.append((ex_kv, "vec", vs_s.domain, v_cols, "bgdn soft scan-dict~", False))
                            else:
                                ex_kv = ["ref", ["scan-dict~", dec_expr, k_expr, ["real", v_expr]], q_expr]
                                kv_results.append((ex_kv, "real", None, v_cols, "bgdn soft scan-dict~", False))
                    if kv_results:
                        return pos_results + kv_results

    # --- Regime 4: Latches, Since (Reset-Count), NoPE step-index & Scans ---
    a_low = float(np.quantile(alpha_h, 0.10))
    a_high = float(np.quantile(alpha_h, 0.90))
    a_med = float(np.median(alpha_h))

    # 4a. Binary reset alpha (`latch` vs `since`)
    if a_low < 0.25 and a_high > 0.75:
        a_at = _attribute_unit_read(
            f"L{l} ALPHA {h}", ("a",), ly.a_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if a_at:
            as_n = a_at[0][0]
            as_s = ledger[as_n]
            rst_res = _analyze_1d_curve(as_s.sym[:vs], (alpha_h < 0.5).astype(np.float64), as_n, as_s.kind, as_s.domain)
            if rst_res is not None and rst_res[2] == "bool":
                rst_expr = rst_res[0]
                is_rst = alpha_h < 0.5
                b_on_rst = float(beta_h[is_rst].mean()) if is_rst.any() else 0.0
                b_off_rst = float(beta_h[~is_rst].mean()) if (~is_rst).any() else 0.0
                if b_on_rst > b_off_rst + 0.35:
                    v_votes: dict[str, float] = {}
                    for c in active_ov:
                        sn, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
                        if sn != "one":
                            v_votes[sn] = v_votes.get(sn, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
                    v_name = max(v_votes, key=v_votes.get) if v_votes else as_n
                    vs_s = ledger[v_name]
                    ex_l: Any = ["latch", rst_expr, v_name, "'none"]
                    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
                    rst_q = is_rst[:, -1:] if (Tq == 1 and is_rst.shape[1] > 1) else is_rst
                    if rst_q.any() and (~rst_q).any():
                        g_all = np.stack([
                            1.0 / (1.0 + np.exp(-np.clip(nr_q @ ly.ov[h, c, 0].astype(np.float64), -40.0, 40.0)))
                            for c in active_ov
                        ], axis=-1)
                        if float(g_all[rst_q].mean()) < 0.15 and float(g_all[~rst_q].mean()) > 0.70:
                            return pos_results + [(["if", ["not", rst_expr], ex_l, 0], vs_s.kind, vs_s.domain, active_ov, "bgdn gated hard latch", False)]
                    return pos_results + [(ex_l, vs_s.kind, vs_s.domain, active_ov, "bgdn hard latch", False)]
                else:
                    rc_expr = ["since", rst_expr]
                    sv_rc = _eval_expr_on_env(lst, rc_expr, x_tr, bindings_cur)
                    if sv_rc is not None:
                        rc_v = sv_rc.data.cpu().numpy()
                        if Tq == 1:
                            rc_v = rc_v[:, -1:]
                        rc_dom = int(lst.n) + 1
                        rc_oh = np.eye(rc_dom, dtype=np.float64)[np.clip(np.rint(rc_v).astype(np.int64), 0, rc_dom - 1)]
                        if _dual_bgdn_r2(rc_oh, active_ov) > 0.72:
                            return pos_results + [(rc_expr, "int", rc_dom, active_ov, "bgdn since (reset-count)", False)]

    # 4a(ii). Beta-modulated `prefix-any?` / `since` (trained or compiled bGDN with `alpha ≈ 1` and `beta` gated)
    b_low = float(np.quantile(beta_h, 0.10))
    b_high = float(np.quantile(beta_h, 0.90))
    if (b_high - b_low) > 0.35 and a_med > 0.50:
        b_at = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if b_at:
            bs_n = b_at[0][0]
            bs_s = ledger[bs_n]
            b_mid = 0.5 * (b_low + b_high)
            b_res = _analyze_1d_curve(bs_s.sym[:vs], (beta_h < b_mid).astype(np.float64), bs_n, bs_s.kind, bs_s.domain)
            if b_res is not None and b_res[2] == "bool":
                b_pred = b_res[0]
                if len(active_ov) == 1:
                    o_c = o_h[:, :, active_ov[0]]
                    for cand_p in (b_pred, ["not", b_pred]):
                        pa_ex_b = ["prefix-any?", cand_p]
                        sv_pa_b = _eval_expr_on_env(lst, pa_ex_b, x_tr, bindings_cur)
                        if sv_pa_b is None:
                            continue
                        pa_v_b = sv_pa_b.data.cpu().numpy()
                        if Tq == 1 and pa_v_b.shape[1] > 1:
                            pa_v_b = pa_v_b[:, -1:]
                        if _corr(o_c, pa_v_b) ** 2 > 0.90:
                            return pos_results + [(pa_ex_b, "bool", 2, active_ov, "bgdn beta-gated output_norm prefix-any?", False)]
                rc_dom = int(lst.n) + 1
                half = max(1, B_tr // 2)
                for cand_p in (b_pred, ["not", b_pred]):
                    rc_expr_b = ["since", cand_p]
                    sv_rc_b = _eval_expr_on_env(lst, rc_expr_b, x_tr, bindings_cur)
                    if sv_rc_b is None:
                        continue
                    rc_v_b = sv_rc_b.data.cpu().numpy()
                    if Tq == 1:
                        rc_v_b = rc_v_b[:, -1:]
                    rc_oh_b = np.eye(rc_dom, dtype=np.float64)[np.clip(np.rint(rc_v_b).astype(np.int64), 0, rc_dom - 1)]
                    if _dual_bgdn_r2(rc_oh_b, active_ov) > 0.72:
                        return pos_results + [(rc_expr_b, "int", rc_dom, active_ov, "bgdn beta-modulated since", False)]

    # 4a(iii). Salience-gated soft latch / running extrema (`beta_h` or `alpha_h` monotonic in continuous `x`)!
    if float(np.std(beta_h)) > 0.03 or float(np.std(alpha_h)) > 0.05:
        v_votes_s: dict[str, float] = {}
        for c in active_ov:
            sn_s, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
            if sn_s != "one" and not ledger[sn_s].is_hole:
                v_votes_s[sn_s] = v_votes_s.get(sn_s, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
        if v_votes_s:
            vn_s = max(v_votes_s, key=v_votes_s.get)
            vs_s = ledger[vn_s]
            if vs_s.kind == "real":
                xs_tr = vs_s.sym[:vs]
                cb_x = _corr(beta_h, xs_tr) if float(np.std(beta_h)) > 0.03 else 0.0
                ca_x = _corr(alpha_h, xs_tr) if float(np.std(alpha_h)) > 0.05 else 0.0
                if max(abs(cb_x), abs(ca_x)) > 0.40:
                    half = max(1, B_tr // 2)
                    Y_o_tr = o_h[:half, :, active_ov].reshape(-1, len(active_ov))
                    Y_o_va = o_h[half:, :, active_ov].reshape(-1, len(active_ov))
                    # Test exact causal `(max-of x)` / `(- (max-of (- x)))` (only on `hybrid`/`btga`, forbidden on `bgdn`!)
                    # and closed-form `(latch~ (<~ theta x) x)` (legal on all architectures including `bgdn`)!
                    sal_cands: list[tuple[Any, str]] = []
                    if lst.arch != "bgdn":
                        if cb_x > 0.35 or ca_x < -0.35:
                            sal_cands.append((["max-of", vn_s], "bgdn running-max"))
                        if cb_x < -0.35 or ca_x > 0.35:
                            sal_cands.append((["-", ["max-of", ["-", vn_s]]], "bgdn running-min"))
                    if abs(cb_x) > 0.40:
                        p_b = np.clip(beta_h / 2.0, 0.01, 0.99)
                        logit_b = np.log(p_b / (1.0 - p_b)).reshape(-1)
                        xf_b = xs_tr.reshape(-1)
                        slope_b, int_b = np.polyfit(xf_b, logit_b, 1)
                        if abs(slope_b) > 0.15:
                            th_b = _round_clean(-int_b / slope_b)
                            g_ex = ["<~", th_b, vn_s] if slope_b > 0 else ["<~", vn_s, th_b]
                            sal_cands.append((["latch~", g_ex, vn_s], "bgdn salience latch~"))
                    best_sal: tuple[float, Any, str] | None = None
                    for ex_sal, nt_sal in sal_cands:
                        sv_sal = _eval_expr_on_env(lst, ex_sal, x_tr, bindings_cur)
                        if sv_sal is None:
                            continue
                        sv_np = sv_sal.data.cpu().numpy().astype(np.float64)
                        if Tq == 1 and sv_np.shape[1] > 1:
                            sv_np = sv_np[:, -1:]
                        r2_sal = _dual_bgdn_r2(sv_np[..., None], active_ov)
                        if r2_sal > 0.72 and (best_sal is None or r2_sal > best_sal[0]):
                            best_sal = (r2_sal, ex_sal, nt_sal)
                    if best_sal is not None:
                        return pos_results + [_maybe_wrap_bgdn_gate(best_sal[1], "real", None, active_ov, best_sal[2], False)]

    # 4b. Z-transform pole-zero cancelled `(prev s k)` + NoPE `(step-index)` mixed head splitting!
    has_pos_stream = any(st.is_pos for st in ledger.values())
    if float(np.std(alpha_h)) < 0.12 and float(np.std(beta_h)) < 0.12 and a_med > 0.15 and Tq == T and T >= 2:
        rho_rec = float(a_med * (1.0 - float(np.median(beta_h))))
        zt_shifts: dict[tuple[str, int], list[int]] = {}
        zt_used: set[int] = set()
        if 0.05 < rho_rec < 0.995:
            for c in active_ov:
                taps = np.asarray(ly.v_conv[h, c], dtype=np.float64)
                K_t = taps.size
                if K_t >= 3:
                    p_idx = int(np.argmax(np.abs(taps)))
                    k_lag = K_t - 1 - p_idx
                    if k_lag >= 1 and p_idx >= 1 and abs(taps[p_idx]) > 1e-8:
                        ratio = float(taps[p_idx - 1] / taps[p_idx])
                        other_e = float(np.sum(taps ** 2) - taps[p_idx] ** 2 - taps[p_idx - 1] ** 2)
                        if abs(ratio + rho_rec) < 0.12 and other_e <= 0.05 * float(np.sum(taps ** 2)):
                            sn_z, _, _ = attr_conv_read(ly.ov[h, c, 1], taps, f"L{l} OV {h}.{c}", "v")
                            if sn_z != "one" and not ledger[sn_z].is_hole:
                                zt_shifts.setdefault((sn_z, k_lag), []).append(c)
                                zt_used.add(c)
        if zt_shifts:
            mixed_out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
            for (sn_z, k_lag), cols in zt_shifts.items():
                st_z = ledger[sn_z]
                mixed_out.append((["prev", sn_z, k_lag], st_z.kind, st_z.domain, cols, "bgdn Z-transform prev", st_z.is_pos))
            rem_ov = [c for c in active_ov if c not in zt_used]
            if rem_ov and (not lst.pos_embed) and not has_pos_stream:
                o_rem = o_h[:, :, rem_ov]
                pm_r = o_rem.mean(axis=0, keepdims=True)
                vp_r = float(np.var(pm_r))
                vr_r = float(np.mean((o_rem - pm_r) ** 2))
                if vp_r > 1e-8 and vp_r / (vp_r + vr_r) > 0.80:
                    half = max(1, B_tr // 2)
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    cents = o_rem[:half].mean(axis=0)
                    dists = np.sum((o_rem[half:, :, None, :] - cents[None, None, :, :]) ** 2, axis=-1)
                    p_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
                    if p_acc >= 0.85:
                        mixed_out.append((["step-index"], "int", T, rem_ov, f"bgdn NoPE step-index (probe={p_acc:.2f})", True))
            return pos_results + mixed_out

    # 4c. True effective-decay `scan` / `ema` / causal `hist` / signed counter / `output_norm` `prefix-any?`!
    eff_dec = rho_eff_med if (T >= 2 and k_const > 0.80) else a_med
    if float(np.std(alpha_h)) < 0.12 and eff_dec > 0.12:
        v_votes: dict[str, float] = {}
        for c in active_ov:
            sn, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
            if sn != "one" and not ledger[sn].is_hole:
                v_votes[sn] = v_votes.get(sn, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
        if v_votes:
            v_name = max(v_votes, key=v_votes.get)
            vs_s = ledger[v_name]
            dec = 1 if eff_dec >= 0.94 else _round_clean(eff_dec)

            # Multi-channel `vec` causal `hist` (`dec == 1`), `output_norm`-curved integer `prefix-count`, or `ema`!
            if (
                len(active_ov) >= 2 and vs_s.kind == "int"
                and vs_s.domain is not None and 2 <= vs_s.domain <= cfg.max_discrete_table
            ):
                half = max(1, B_tr // 2)
                Y_tr_v = o_h[:half, :, active_ov].reshape(-1, len(active_ov))
                Y_va_v = o_h[half:, :, active_ov].reshape(-1, len(active_ov))
                # First check `output_norm`-curved discrete `(prefix-count (= v k))` (domain = T+1, e.g. `prefix_count h2` R2=0.96!)
                if eff_dec >= 0.80 and vs_s.domain == 2 and (T + 1) <= cfg.max_discrete_table:
                    for k_tok in (1, 0):
                        ex_pc = ["prefix-count", ["=", v_name, k_tok]]
                        sv_pc = _eval_expr_on_env(lst, ex_pc, x_tr, bindings_cur)
                        if sv_pc is None:
                            continue
                        pc_np = sv_pc.data.cpu().numpy()
                        if Tq == 1 and pc_np.shape[1] > 1:
                            pc_np = pc_np[:, -1:]
                        pc_oh = np.eye(T + 1, dtype=np.float64)[np.clip(np.rint(pc_np).astype(np.int64), 0, T)]
                        if _dual_bgdn_r2(pc_oh, active_ov) >= 0.88:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_pc, "int", T + 1, active_ov, "bgdn output_norm prefix-count", False)]

                vec_cands: list[tuple[Any, str, int | None, str]] = []
                if dec == 1:
                    if lst.arch != "bgdn":
                        vec_cands.append((["hist", v_name], "vec", vs_s.domain, "bgdn causal vec hist"))
                    else:
                        vec_cands.append((["/", ["prefix-sum", ["one-hot", v_name, vs_s.domain]], ["real", ["cur-len"]]], "vec", vs_s.domain, "bgdn causal vec hist"))
                    vec_cands.append((["prefix-sum", ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, "bgdn causal vec prefix-sum"))
                    if vs_s.domain == 2:
                        vec_cands.append((["scan", 1, ["if", ["=", v_name, 0], 1, -1]], "int", None, "bgdn signed balance scan"))
                        vec_cands.append((["/", ["real", ["scan", 1, ["if", ["=", v_name, 0], 1, -1]]], ["real", ["cur-len"]]], "real", None, "bgdn normalized balance scan"))
                else:
                    vec_cands.append((["ema", dec, ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, f"bgdn multi-channel vec ema({dec})"))
                best_vc: tuple[float, Any, str, int | None, str] | None = None
                for ex_v, kv_v, dom_v, nt_v in vec_cands:
                    sv_v = _eval_expr_on_env(lst, ex_v, x_tr, bindings_cur)
                    if sv_v is None:
                        continue
                    ev_np = sv_v.data.cpu().numpy().astype(np.float64)
                    if Tq == 1 and ev_np.shape[1] > 1:
                        ev_np = ev_np[:, -1:]
                    ev_3d = ev_np if ev_np.ndim == 3 else ev_np[..., None]
                    r2_v = _dual_bgdn_r2(ev_3d, active_ov)
                    if r2_v > 0.74 and (best_vc is None or r2_v > best_vc[0]):
                        best_vc = (r2_v, ex_v, kv_v, dom_v, nt_v)
                if best_vc is not None:
                    _, ex_v, kv_v, dom_v, nt_v = best_vc
                    return pos_results + [_maybe_wrap_bgdn_gate(ex_v, kv_v, dom_v, active_ov, nt_v, False)]

            # Inspect 1-channel `output_norm` saturation (`o_raw` vs post-norm `o_h`) for `prefix-any?`!
            if vs_s.kind in ("real", "bool"):
                if vs_s.kind == "bool" and len(active_ov) == 1 and dec == 1:
                    c0 = active_ov[0]
                    o_c = o_h[:, :, c0]
                    pa_ex = ["prefix-any?", v_name]
                    sv_pa = _eval_expr_on_env(lst, pa_ex, x_tr, bindings_cur)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = _eval_expr_on_env(lst, ["prefix-count", v_name], x_tr, bindings_cur)
                        r2_pc = _corr(o_c, sv_pc.data.cpu().numpy()[:, -1:] if (sv_pc and Tq == 1) else (sv_pc.data.cpu().numpy() if sv_pc else pa_v)) ** 2
                        if r2_pa > 0.90 and (r2_pa > r2_pc + 0.05 or (o_raw_h is not None and _corr(o_raw_h[:, :, c0], pa_v) ** 2 < r2_pa - 0.05)):
                            return pos_results + [_maybe_wrap_bgdn_gate(pa_ex, "bool", 2, active_ov, "bgdn output_norm prefix-any?", False)]
                if dec == 1:
                    ex_s = ["prefix-count", v_name] if vs_s.kind == "bool" else ["prefix-sum", v_name]
                    return pos_results + [_maybe_wrap_bgdn_gate(ex_s, "int" if vs_s.kind == "bool" else "real", (T + 1) if vs_s.kind == "bool" else None, active_ov, "bgdn scan", False)]
                return pos_results + [_maybe_wrap_bgdn_gate(["ema", dec, v_name] if k_const > 0.80 else ["scan~", dec, v_name], "real", None, active_ov, f"bgdn eff-decay({dec})", False)]

            c0 = max(active_ov, key=lambda c: float(np.linalg.norm(ly.ov[h, c, 1])))
            v_proj = nr_total @ ly.ov[h, c0, 1].astype(np.float64)
            v_1d = _analyze_1d_curve(vs_s.sym[:vs], v_proj, v_name, vs_s.kind, vs_s.domain)
            if v_1d is not None and v_1d[2] == "bool":
                pred_e = v_1d[0]
                ind = _eval_simple_1d_pred(pred_e, vs_s.sym[:vs])
                m1 = float(v_proj[ind > 0.5].mean()) if (ind > 0.5).any() else 0.0
                m0 = float(v_proj[ind <= 0.5].mean()) if (ind <= 0.5).any() else 0.0
                if len(active_ov) == 1 and dec == 1:
                    o_c = o_h[:, :, active_ov[0]]
                    pa_ex = ["prefix-any?", pred_e]
                    sv_pa = _eval_expr_on_env(lst, pa_ex, x_tr, bindings_cur)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = _eval_expr_on_env(lst, ["prefix-count", pred_e], x_tr, bindings_cur)
                        pc_v = sv_pc.data.cpu().numpy() if sv_pc is not None else pa_v
                        if Tq == 1 and pc_v.shape[1] > 1:
                            pc_v = pc_v[:, -1:]
                        if r2_pa > 0.90 and r2_pa > (_corr(o_c, pc_v) ** 2) + 0.05:
                            return pos_results + [_maybe_wrap_bgdn_gate(pa_ex, "bool", 2, active_ov, "bgdn output_norm prefix-any?", False)]
                if m1 * m0 < 0 and abs(m1 + m0) < 0.3 * max(abs(m1), abs(m0), 1e-6):
                    op_s = "scan" if dec == 1 else "scan~"
                    return pos_results + [_maybe_wrap_bgdn_gate([op_s, dec, ["if", pred_e, 1, -1]], "int" if dec == 1 else "real", None, active_ov, f"bgdn signed {op_s}", False)]
                if dec == 1:
                    return pos_results + [_maybe_wrap_bgdn_gate(["prefix-count", pred_e], "int", T + 1, active_ov, "bgdn prefix-count", False)]
                return pos_results + [_maybe_wrap_bgdn_gate(["scan~", dec, ["if", pred_e, 1.0, 0.0]], "real", None, active_ov, f"bgdn predicate scan~({dec})", False)]

    # --- Lever 4a: Spectral / Operator Analysis of bGDN Transition Matrices `T_g` ---
    op_gen_votes: dict[str, float] = {}
    b_at_op = _attribute_unit_read(
        f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
        in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
    )
    if b_at_op and not ledger[b_at_op[0][0]].is_hole:
        op_gen_votes[b_at_op[0][0]] = op_gen_votes.get(b_at_op[0][0], 0.0) + 2.0
    for j_k in range(D):
        if np.linalg.norm(ly.k[h, j_k]) <= cfg.active_eps:
            continue
        sn_k, _, _ = attr_conv_read(ly.k[h, j_k], ly.k_conv[h, j_k], f"L{l} K {h}.{j_k}", "k")
        if sn_k != "one" and not ledger[sn_k].is_hole:
            op_gen_votes[sn_k] = op_gen_votes.get(sn_k, 0.0) + float(np.linalg.norm(ly.k[h, j_k]))
    if op_gen_votes:
        op_gen = max(op_gen_votes, key=op_gen_votes.get)
        op_res = decompile_composite.analyze_bgdn_operators(
            lst, alpha_h, beta_h, k_h, o_raw_h, o_h, active_ov,
            op_gen, ledger[op_gen], x_tr, bindings_cur, _eval_expr_on_env, vs,
        )
        if op_res is not None:
            ex_op, k_op, dom_op, cols_op, nt_op, isp_op, _ = op_res
            return pos_results + [_maybe_wrap_bgdn_gate(ex_op, k_op, dom_op, cols_op, nt_op, isp_op)]

    # --- Lever 4b: Weight-Active 4-Tap Conv Local Comparator / Rectified Feature Analysis ---
    v_real_votes: dict[str, float] = {}
    for c in active_ov:
        sn_r, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
        if sn_r != "one" and not ledger[sn_r].is_hole and ledger[sn_r].kind == "real":
            v_real_votes[sn_r] = v_real_votes.get(sn_r, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
    if v_real_votes:
        xr_nm = max(v_real_votes, key=v_real_votes.get)
        cj_res = decompile_composite.analyze_bgdn_conv_jacobian(
            ly, h, o_raw_h, o_h, active_ov, xr_nm, ledger[xr_nm].sym[:vs], vs,
        )
        if cj_res is not None:
            ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj, _ = cj_res
            return pos_results + [_maybe_wrap_bgdn_gate(ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj)]

    # --- Lever 3c: Sub-Head Channel Splitting on `active_ov` by `(v_stream, conv_lag_signature)` ---
    if len(active_ov) >= 2:
        sub_groups: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
        for c in active_ov:
            sn_s, ck_s, lgs_s = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
            if sn_s != "one" and not ledger[sn_s].is_hole:
                sub_groups.setdefault((sn_s, ck_s, tuple(lgs_s)), []).append(c)
        if len(sub_groups) >= 2:
            split_out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
            for (sn_s, ck_s, lgs_t), s_cols in sub_groups.items():
                st_s = ledger[sn_s]
                if ck_s in ("shift", "diff"):
                    ex_sp = wrap_lag(sn_s, ck_s, list(lgs_t))
                    sv_sp = _eval_expr_on_env(lst, ex_sp, x_tr, bindings_cur)
                    if sv_sp is not None:
                        sp_np = sv_sp.data.cpu().numpy().astype(np.float64)
                        if Tq == 1 and sp_np.shape[1] > 1:
                            sp_np = sp_np[:, -1:]
                        sp_k = st_s.kind if ck_s == "shift" else "real"
                        sp_dom = st_s.domain if ck_s == "shift" else None
                        sp_feats = _features_from_sym(sp_np, sp_k, sp_dom, max_one_hot=cfg.max_discrete_table)
                        if _dual_bgdn_r2(sp_feats, s_cols) >= 0.85:
                            is_p_sp = (st_s.is_pos_clock and (not lgs_t or lgs_t[0] == 0)) if ck_s == "shift" else False
                            split_out.append(_maybe_wrap_bgdn_gate(ex_sp, sp_k, sp_dom, s_cols, "bgdn sub-head split conv", is_p_sp))
                            continue
                if st_s.kind == "real":
                    cj_sub = decompile_composite.analyze_bgdn_conv_jacobian(
                        ly, h, o_raw_h, o_h, s_cols, sn_s, st_s.sym[:vs], vs,
                    )
                    if cj_sub is not None:
                        ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj, _ = cj_sub
                        split_out.append(_maybe_wrap_bgdn_gate(ex_cj, k_cj, dom_cj, cols_cj, f"split {nt_cj}", isp_cj))
            if split_out:
                return pos_results + split_out

    return pos_results


def _try_lift_bgdn_layer_joint(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    hole_heads: list[dict[str, Any]],
    ledger: dict[str, LedgerStream],
    x_tr: torch.Tensor,
    vs: int,
    cfg: DecompileConfig,
) -> tuple[Any, str, int | None, str, bool] | None:
    """Move 1a: Whole-layer multi-head `bGDN` joint lifting when >= 2 heads remain unfactored holes.

    Strictly gated on genuine `bGDN` operator / recurrence evidence (`alpha`, `beta`, `k` transition
    matrices `T_g = E[alpha (I - beta k k^T)]`) on train `[:vs]`; Stage 4 causal patching verifies on
    `[vs:]`. Covers ONLY operator-backed multi-head circuits:
    - Split-irrep `scan-group` (`s3-mul`, `d4-mul`, `(mod+ G)`), gated on orthogonal/reflection `T_g`
    - Multi-head `prefix-sum` (`one-hot`), gated on `alpha >= 0.85` integrator recurrence energy
    - Multi-head NoPE `(step-index)`, gated on active recurrence + batch-invariant positional probe
    """
    if len(hole_heads) < 2 or vs < 4:
        return None
    alpha_t = layer_cache.get("alpha")
    beta_t = layer_cache.get("beta")
    k_t = layer_cache.get("k")
    o_t = layer_cache.get("o")
    if o_t is None or alpha_t is None:
        return None

    d = lst.d
    D = ly.head_dim
    o_all = o_t[:vs].detach().cpu().numpy().astype(np.float64)
    alpha_all = alpha_t[:vs].detach().cpu().numpy().astype(np.float64)  # [vs, T, H]
    beta_all = beta_t[:vs].detach().cpu().numpy().astype(np.float64) if beta_t is not None else None
    k_all = k_t[:vs].detach().cpu().numpy().astype(np.float64) if k_t is not None else None
    B_tr, Tq = o_all.shape[0], o_all.shape[1]
    T = int(x_tr.shape[1])
    half = max(1, B_tr // 2)

    hole_h_ids = [int(hh["h"]) for hh in hole_heads]
    head_alpha_meds = [float(np.median(alpha_all[:, :, h_i])) for h_i in hole_h_ids]

    delta_joint = sum(hh["delta"][:vs].astype(np.float64) for hh in hole_heads)  # [vs, Tq, d]
    o_parts = [o_all[:, :, hh["h"], :][:, :, hh["cols"]] for hh in hole_heads if hh["cols"]]
    o_joint = np.concatenate(o_parts, axis=-1) if o_parts else None
    Y_d0 = delta_joint[:half].reshape(-1, d)
    Y_d1 = delta_joint[half:].reshape(-1, d)
    Y_o0 = o_joint[:half].reshape(-1, o_joint.shape[-1]) if o_joint is not None else None
    Y_o1 = o_joint[half:].reshape(-1, o_joint.shape[-1]) if o_joint is not None else None

    def _joint_r2(feats_3d: np.ndarray) -> float:
        fdim = feats_3d.shape[-1]
        X0 = feats_3d[:half].reshape(-1, fdim)
        X1 = feats_3d[half:].reshape(-1, fdim)
        yh_d, _ = _fit_linear_proj(X0, Y_d0, X1)
        r2_best = _r2_multi(Y_d1, yh_d)
        if Y_o0 is not None and Y_o1 is not None:
            yh_o, _ = _fit_linear_proj(X0, Y_o0, X1)
            r2_best = max(r2_best, _r2_multi(Y_o1, yh_o))
        return r2_best

    bindings_cur = [
        (k, v.expr) for k, v in ledger.items()
        if k not in ("in", "x", "pos", "one") and not v.is_hole and not v.is_feeder
        and not (isinstance(v.expr, list) and v.expr[:1] == ["?"])
    ]
    cands: list[tuple[Any, str, int | None, str, bool, float]] = []

    # 1. Multi-head split-irrep `scan-group` (`s3-mul`, `d4-mul`, `mod+`), strictly gated on
    #    genuine orthogonal/reflection `T_g = E[alpha (I - beta k k^T)]` operator evidence!
    if beta_all is not None and k_all is not None and max(head_alpha_meds) >= 0.70:
        disc_streams = [
            (nm, st) for nm, st in ledger.items()
            if not st.is_hole and not st.is_feeder and nm != "one" and st.kind == "int"
            and st.domain is not None and 2 <= st.domain <= 8 and not st.is_pos_clock
        ]
        disc_streams.sort(key=lambda kv: (0 if kv[0] == "in" else 1, kv[0]))
        eye_D = np.eye(D, dtype=np.float64)
        for sn, sst in disc_streams[:2]:
            G = int(sst.domain)
            si = np.clip(np.rint(sst.sym[:vs]).astype(np.int64), 0, G - 1)
            if si.shape != alpha_all.shape[:2]:
                continue
            # Measure real operator evidence across hole heads
            has_refl_or_orth = False
            max_comm_any = 0.0
            for h_i in hole_h_ids:
                ah = alpha_all[:, :, h_i]
                bh = beta_all[:, :, h_i]
                kh = k_all[:, :, h_i]
                if float(np.median(ah)) < 0.70:
                    continue
                Ts: list[np.ndarray] = []
                seen_g: list[int] = []
                for g in range(G):
                    mg = si == g
                    if int(mg.sum()) >= 4:
                        kg, ag, bg = kh[mg], ah[mg], bh[mg]
                        kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / float(kg.shape[0])
                        Ts.append(float(ag.mean()) * eye_D - kkT)
                        seen_g.append(g)
                    else:
                        Ts.append(eye_D.copy())
                if len(seen_g) < 2:
                    continue
                orth_err = max(float(np.linalg.norm(Ts[g].T @ Ts[g] - eye_D) / np.sqrt(D)) for g in seen_g)
                max_act = max(float(np.linalg.norm(Ts[g] - eye_D)) for g in seen_g)
                has_neg_eig = any(float(np.min(np.linalg.eigvalsh(0.5 * (Ts[g] + Ts[g].T)))) < -0.15 for g in seen_g)
                if (orth_err < 0.35 or float(np.quantile(bh, 0.95)) > 1.15 or has_neg_eig) and max_act > 0.15:
                    has_refl_or_orth = True
                if len(seen_g) >= 2:
                    comm_h = max(
                        float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
                        for idx_i, i in enumerate(seen_g) for j in seen_g[idx_i + 1 :]
                    )
                    max_comm_any = max(max_comm_any, comm_h)
            if not has_refl_or_orth:
                continue

            g_ops: list[Any] = []
            if G == 6 and max_comm_any > 0.10:
                g_ops.append("s3-mul")
            elif G == 8 and max_comm_any > 0.10:
                g_ops.append("d4-mul")
            g_ops.append(["mod+", G])
            for g_op in g_ops:
                base_ex: Any = ["scan-group", g_op, sn]
                for ex_g, tag_g in ((base_ex, ""), (["prev", base_ex, 1], " lag-1")):
                    sv_g = _eval_expr_on_env(lst, ex_g, x_tr, bindings_cur)
                    if sv_g is None:
                        continue
                    gv = sv_g.data.detach().cpu().numpy()
                    if Tq == 1 and gv.shape[1] > 1:
                        gv = gv[:, -1:]
                    gn_none = sv_g.is_none.detach().cpu().numpy() if sv_g.is_none is not None else None
                    if gn_none is not None and Tq == 1 and gn_none.shape[1] > 1:
                        gn_none = gn_none[:, -1:]
                    feats_g = _features_from_sym(gv, "int", G, gn_none, max_one_hot=cfg.max_discrete_table)
                    r2_g = _joint_r2(feats_g)
                    if r2_g >= 0.48:
                        cands.append((ex_g, "int", G, f"bgdn joint multi-head scan-group {shrdlu.format_expr(g_op)}{tag_g} (r2={r2_g:.2f})", False, r2_g))

    # 2. Multi-head `prefix-sum` (`one-hot`) & binary `prefix-count`, strictly gated on `alpha >= 0.85` retention!
    n_high_alpha = sum(1 for am in head_alpha_meds if am >= 0.85)
    if (
        n_high_alpha >= 2
        and "in" in ledger and not ledger["in"].is_hole and not ledger["in"].is_feeder
        and ledger["in"].domain is not None
    ):
        V_in = int(ledger["in"].domain)
        if V_in == 2 and (T + 1) <= cfg.max_discrete_table:
            for k_tok in (1, 0):
                ex_pc = ["prefix-count", ["=", "in", k_tok]]
                sv_pc = _eval_expr_on_env(lst, ex_pc, x_tr, bindings_cur)
                if sv_pc is not None:
                    pcv = sv_pc.data.detach().cpu().numpy()
                    if Tq == 1 and pcv.shape[1] > 1:
                        pcv = pcv[:, -1:]
                    pc_oh = np.eye(T + 1, dtype=np.float64)[np.clip(np.rint(pcv).astype(np.int64), 0, T)]
                    r2_pc = _joint_r2(pc_oh)
                    if r2_pc >= 0.78:
                        cands.append((ex_pc, "int", T + 1, f"bgdn joint multi-head prefix-count(in={k_tok}) (r2={r2_pc:.2f})", False, r2_pc))
        if 2 <= V_in <= cfg.max_discrete_table:
            ex_ps = ["prefix-sum", ["one-hot", "in", V_in]]
            sv_ps = _eval_expr_on_env(lst, ex_ps, x_tr, bindings_cur)
            if sv_ps is not None:
                psv = sv_ps.data.detach().cpu().numpy().astype(np.float64)
                if Tq == 1 and psv.shape[1] > 1:
                    psv = psv[:, -1:]
                r2_ps = _joint_r2(psv)
                if r2_ps >= 0.72:
                    cands.append((ex_ps, "vec", V_in, f"bgdn joint multi-head prefix-sum (r2={r2_ps:.2f})", False, r2_ps))

    # 3. Multi-head NoPE `(step-index)` when split across recurrent heads (`max(alpha_med) >= 0.50`)
    has_pos_clock = any(st.is_pos_clock and not st.is_hole and not st.is_feeder for st in ledger.values())
    if (not lst.pos_embed) and (not has_pos_clock) and Tq == T and T >= 2 and max(head_alpha_meds) >= 0.50:
        pm = delta_joint.mean(axis=0, keepdims=True)
        vp = float(np.var(pm))
        vr = float(np.mean((delta_joint - pm) ** 2))
        pos_r2 = vp / (vp + vr + 1e-12) if vp > 1e-8 else 0.0
        if pos_r2 >= 0.85:
            pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
            cents = delta_joint[:half].mean(axis=0)
            dists = np.sum((delta_joint[half:, :, None, :] - cents[None, None, :, :]) ** 2, axis=-1)
            p_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
            if p_acc >= 0.85:
                cands.append((["step-index"], "int", T, f"bgdn joint multi-head step-index (probe={p_acc:.2f})", True, pos_r2))

    if not cands:
        return None
    best = max(cands, key=lambda item: item[5])
    return best[0], best[1], best[2], best[3], best[4]
