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
    _eval_simple_1d_pred,
    _features_from_sym,
    _fit_linear_proj,
    _r2,
    _r2_multi,
    _round_clean,
    _shift_array,
)


def _cluster_bgdn_prenorm_subchannels(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    active_ov: list[int],
    o_raw_h: np.ndarray | None,
    o_h: np.ndarray,
    alpha_h: np.ndarray,
    beta_h: np.ndarray,
    k_const: float,
    eff_dec: float,
    ledger: dict[str, LedgerStream],
    attr_conv_read: Any,
    step_stream_nm: str | None,
    x_tr: torch.Tensor,
    bindings_cur: list[tuple[str, Any]],
    env_tr: dict[str, shrdlu.StreamVal] | None,
    vs: int,
    cfg: DecompileConfig,
) -> list[tuple[Any, str, int | None, list[int], str, bool]]:
    """Cluster `bGDN` pre-norm channels by temporal signature before declaring a head hole.

    Separates multiplexed heads carrying distinct coherent temporal signatures across channels:
      - `step-index` / positional prefix clock (batch-invariant in pre-norm `out_raw_h`)
      - `lag-k conv` / rectified diff (`prev`, `max 0 (- x (prev x 1))`)
      - `salience` (`max-of`, running-min, `latch~`)
      - `ema` / `scan~` / `prefix-sum` / `prefix-count`
    """
    sig_arr = o_raw_h if o_raw_h is not None else o_h
    B_tr, Tq, _ = sig_arr.shape
    T = int(alpha_h.shape[1])
    if len(active_ov) < 2 or B_tr < 4:
        return []
    half = max(1, B_tr // 2)

    def _fit_chan_r2(feats_3d: np.ndarray, cols: list[int]) -> float:
        fdim = feats_3d.shape[-1]
        X0 = feats_3d[:half].reshape(-1, fdim)
        X1 = feats_3d[half:].reshape(-1, fdim)
        Y0 = sig_arr[:half, :, cols].reshape(-1, len(cols))
        Y1 = sig_arr[half:, :, cols].reshape(-1, len(cols))
        yh, _ = _fit_linear_proj(X0, Y0, X1)
        best = _r2_multi(Y1, yh)
        if o_raw_h is not None:
            Yo0 = o_h[:half, :, cols].reshape(-1, len(cols))
            Yo1 = o_h[half:, :, cols].reshape(-1, len(cols))
            yho, _ = _fit_linear_proj(X0, Yo0, X1)
            best = max(best, _r2_multi(Yo1, yho))
        return best

    # Cache evaluated candidate symbolic feature tensors across channels so each expr runs once!
    cand_feat_cache: dict[str, np.ndarray | None] = {}

    def _eval_feats(ex: Any, kind: str, dom: int | None) -> np.ndarray | None:
        key = f"{kind}:{dom}:{shrdlu.format_expr(ex)}"
        if key in cand_feat_cache:
            return cand_feat_cache[key]
        sv = decompile_composite._eval_expr_cached(lst, ex, x_tr, bindings_cur, env_tr)
        if sv is None:
            cand_feat_cache[key] = None
            return None
        sym = sv.data.detach().cpu().numpy().astype(np.float64)
        isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        if Tq == 1 and sym.shape[1] > 1:
            sym = sym[:, -1:]
            if isn is not None:
                isn = isn[:, -1:]
        feats = _features_from_sym(sym, kind, dom, isn, max_one_hot=cfg.max_discrete_table)
        cand_feat_cache[key] = feats
        return feats

    # Pre-fit candidate salience threshold from `beta_h` / `alpha_h` if monotonic in a real stream
    def _salience_cands_for(sn: str, st: LedgerStream) -> list[tuple[str, Any, str, int | None, str]]:
        out_s: list[tuple[str, Any, str, int | None, str]] = []
        if st.kind != "real":
            return out_s
        if lst.arch != "bgdn":
            out_s.append(("salience", ["max-of", sn], "real", None, "running-max"))
            out_s.append(("salience", ["-", ["max-of", ["-", sn]]], "real", None, "running-min"))
        xs = st.sym[:vs]
        cb = _corr(beta_h, xs) if float(np.std(beta_h)) > 0.03 else 0.0
        ca = _corr(alpha_h, xs) if float(np.std(alpha_h)) > 0.05 else 0.0
        thetas: list[tuple[Any, bool]] = []
        if abs(cb) > 0.35:
            p_b = np.clip(beta_h / 2.0, 0.01, 0.99)
            sl, ic = np.polyfit(xs.reshape(-1), np.log(p_b / (1.0 - p_b)).reshape(-1), 1)
            if abs(sl) > 0.15:
                thetas.append((_round_clean(float(-ic / sl)), sl > 0))
        if abs(ca) > 0.35:
            p_a = np.clip(1.0 - alpha_h, 0.01, 0.99)
            sl, ic = np.polyfit(xs.reshape(-1), np.log(p_a / (1.0 - p_a)).reshape(-1), 1)
            if abs(sl) > 0.15:
                thetas.append((_round_clean(float(-ic / sl)), sl > 0))
        if not thetas and (float(np.std(beta_h)) > 0.03 or float(np.std(alpha_h)) > 0.05):
            thetas.append((0.0, cb >= 0.0))
        seen_t: set[tuple[Any, bool]] = set()
        for th, pdir in thetas:
            if (th, pdir) in seen_t:
                continue
            seen_t.add((th, pdir))
            g_ex = ["<~", th, sn] if pdir else ["<~", sn, th]
            out_s.append(("salience", ["latch~", g_ex, sn], "real", None, "salience latch~"))
        return out_s

    primary_streams = [
        nm for nm in ("x", "in") if nm in ledger and not ledger[nm].is_hole and not ledger[nm].is_feeder
    ]
    dec_cl = 1 if eff_dec >= 0.94 else _round_clean(eff_dec)

    step_cols: list[int] = []
    # Map `(bucket, expr_str)` -> `(expr, kind, dom, note, is_pos, cols)`
    grouped: dict[tuple[str, str], tuple[Any, str, int | None, str, bool, list[int]]] = {}

    for c in active_ov:
        y_c = sig_arr[:, :, c]
        if float(np.var(y_c)) < 1e-10:
            continue

        # 1. Step-index / positional temporal signature in pre-norm `out_raw_h`
        if (not lst.pos_embed) and Tq == T and T >= 2:
            pm_c = y_c.mean(axis=0, keepdims=True)
            vp_c = float(np.var(pm_c))
            vr_c = float(np.mean((y_c - pm_c) ** 2))
            pos_r2_c = vp_c / (vp_c + vr_c + 1e-12) if vp_c > 1e-8 else 0.0
            if pos_r2_c >= 0.82:
                step_cols.append(c)
                continue

        # 2. Input-dependent temporal signatures: conv vs salience vs ema/scan
        sn_c, _ck_c, lgs_c = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
        cand_sns: list[str] = []
        if sn_c != "one" and sn_c in ledger and not ledger[sn_c].is_hole:
            cand_sns.append(sn_c)
        for pnm in primary_streams:
            if pnm not in cand_sns:
                cand_sns.append(pnm)

        chan_cands: list[tuple[str, Any, str, int | None, str, bool]] = []
        for sn in cand_sns[:2]:
            st = ledger[sn]
            # (a) Lag-k conv / diff signature
            lags_try = list(dict.fromkeys([lg for lg in lgs_c if 0 <= lg < T] + ([0, 1] if T >= 2 else [0])))
            for lg in lags_try[:3]:
                ex_lg: Any = sn if lg == 0 else ["prev", sn, lg]
                is_p_lg = bool(st.is_pos_clock and lg == 0)
                chan_cands.append(("conv", ex_lg, st.kind, st.domain, f"conv lag-{lg}", is_p_lg))
            if st.kind == "real" and T >= 2:
                dp = _extract_diff_conv_lags(ly.v_conv[h, c])
                if dp is not None:
                    ea: Any = sn if dp[0] == 0 else ["prev", sn, dp[0]]
                    eb: Any = sn if dp[1] == 0 else ["prev", sn, dp[1]]
                    chan_cands.append(("conv", ["-", ea, eb], "real", None, "conv diff", False))
                    chan_cands.append(("conv", ["max", 0.0, ["-", ea, eb]], "real", None, "conv rectified", False))
                    chan_cands.append(("conv", ["max", 0.0, ["-", eb, ea]], "real", None, "conv rectified", False))
            # (b) Salience / running-max signature
            for bkt_s, ex_s, k_s, d_s, nt_s in _salience_cands_for(sn, st):
                chan_cands.append((bkt_s, ex_s, k_s, d_s, nt_s, False))
            # (c) EMA / scan / prefix-sum signature
            if st.kind == "real":
                if eff_dec >= 0.85:
                    chan_cands.append(("ema", ["prefix-sum", sn], "real", None, "prefix-sum", False))
                if 0.10 < float(dec_cl) < 0.96:
                    op_e = "ema" if k_const > 0.80 else "scan~"
                    chan_cands.append(("ema", [op_e, dec_cl, sn], "real", None, f"{op_e}({dec_cl})", False))
            elif st.kind == "bool":
                chan_cands.append(("ema", ["prefix-count", sn], "int", T + 1, "prefix-count", False))
                chan_cands.append(("ema", ["prefix-any?", sn], "bool", 2, "prefix-any?", False))
            elif st.kind == "int" and st.domain is not None and 2 <= st.domain <= cfg.max_discrete_table:
                if eff_dec >= 0.85:
                    chan_cands.append(("ema", ["prefix-sum", ["one-hot", sn, st.domain]], "vec", st.domain, "vec prefix-sum", False))
                if 0.10 < float(dec_cl) < 0.96:
                    chan_cands.append(("ema", ["ema", dec_cl, ["one-hot", sn, st.domain]], "vec", st.domain, f"vec ema({dec_cl})", False))
                if st.domain == 2 and (T + 1) <= cfg.max_discrete_table:
                    for kt in (1, 0):
                        chan_cands.append(("ema", ["prefix-count", ["=", sn, kt]], "int", T + 1, f"prefix-count(={kt})", False))

        best_c: tuple[float, str, Any, str, int | None, str, bool] | None = None
        seen_c: set[str] = set()
        for bkt, ex_c, k_c, dom_c, nt_c, isp_c in chan_cands:
            exs = shrdlu.format_expr(ex_c)
            if exs in seen_c:
                continue
            seen_c.add(exs)
            feats_c = _eval_feats(ex_c, k_c, dom_c)
            if feats_c is None:
                continue
            r2_c = _fit_chan_r2(feats_c, [c])
            if r2_c >= 0.78 and (best_c is None or r2_c > best_c[0]):
                best_c = (r2_c, bkt, ex_c, k_c, dom_c, nt_c, isp_c)
        if best_c is not None:
            _, bkt, ex_c, k_c, dom_c, nt_c, isp_c = best_c
            gkey = (bkt, shrdlu.format_expr(ex_c))
            if gkey not in grouped:
                grouped[gkey] = (ex_c, k_c, dom_c, nt_c, isp_c, [c])
            else:
                grouped[gkey][5].append(c)

    out_banks: list[tuple[Any, str, int | None, list[int], str, bool]] = []
    # Emit step-index / positional pre-norm cluster
    if step_cols:
        p_sub = sig_arr[:, :, step_cols]
        pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
        cents = p_sub[:half].mean(axis=0)
        dists = np.sum((p_sub[half:, :, None, :] - cents[None, None, :, :]) ** 2, axis=-1)
        pos_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
        p_ref: Any = step_stream_nm if step_stream_nm is not None else ["step-index"]
        # Also accept clean monotonic linear step-index ramp in pre-norm `out_raw_h`
        yh_lin_p, _ = _fit_linear_proj(
            p_sub[:half].reshape(-1, len(step_cols)),
            pos_idx[:half].reshape(-1, 1).astype(np.float64),
            p_sub[half:].reshape(-1, len(step_cols)),
        )
        pos_lin_r2 = _r2(pos_idx[half:].reshape(-1).astype(np.float64), yh_lin_p.reshape(-1))
        if pos_acc >= 0.85 or pos_lin_r2 >= 0.82:
            out_banks.append((
                ["step-index"] if step_stream_nm is None else step_stream_nm,
                "int", T, step_cols, f"bgdn pre-norm cluster step-index (probe={pos_acc:.2f}, lin={pos_lin_r2:.2f})", True,
            ))
        else:
            lifted_p = False
            for k_clip in (1, 2, 3):
                if k_clip >= T:
                    break
                clip_idx = np.minimum(pos_idx, k_clip)
                c_cents = np.stack([p_sub[:half][clip_idx[:half] == ci].mean(axis=0) for ci in range(k_clip + 1)], axis=0)
                c_dists = np.sum((p_sub[half:, :, None, :] - c_cents[None, None, :, :]) ** 2, axis=-1)
                if float((c_dists.argmin(-1) == clip_idx[half:]).mean()) >= 0.92:
                    out_banks.append((["min", p_ref, k_clip], "int", k_clip + 1, step_cols, f"bgdn pre-norm cluster min(step,{k_clip})", False))
                    lifted_p = True
                    break
            if not lifted_p and 0.12 < eff_dec < 0.94:
                out_banks.append((["scan~", _round_clean(eff_dec), 1.0], "real", None, step_cols, f"bgdn pre-norm cluster pos-decay({dec_cl})", False))

    # Emit verified input-dependent sub-banks
    for (bkt, _exs), (ex_g, k_g, dom_g, nt_g, isp_g, cols_g) in grouped.items():
        feats_g = _eval_feats(ex_g, k_g, dom_g)
        if feats_g is not None and _fit_chan_r2(feats_g, cols_g) >= 0.78:
            out_banks.append((ex_g, k_g, dom_g, cols_g, f"bgdn pre-norm cluster {nt_g}", isp_g))

    return out_banks


def _gate_derived_group_relabelings(
    g_op: Any,
    G: int,
    a_means: dict[int, float],
    b_means: dict[int, float],
) -> list[list[int]]:
    """Derive 0-numeric-DOF group element relabelings purely from `(alpha(g), beta(g))` classes.

    Maps observed token IDs `0..G-1` to canonical group indices by matching identity
    (`high alpha, low beta`) and Householder involution (`beta > 1.25`) classes.
    Returns a tiny deterministic list of non-identity permutations `perm` (`perm[tok] = grp_id`).
    """
    if len(a_means) < G or len(b_means) < G:
        return []
    ident = list(range(G))
    S_inv = sorted((g for g in range(G) if b_means[g] > 1.25), key=lambda g: -b_means[g])
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = {tuple(ident)}

    def _add_perm(p: list[int]) -> None:
        t = tuple(p)
        if t not in seen and sorted(p) == ident:
            seen.add(t)
            out.append(p)

    if g_op == "s3-mul" and G == 6:
        # Canonical S3: id={0}, 3-cycles={1,2}, involutions={3,4,5}
        if len(S_inv) == 3:
            rem = [g for g in range(6) if g not in S_inv]
            e1 = min(rem, key=lambda g: abs(1.0 - a_means[g]) + b_means[g])
            e2 = min(rem, key=lambda g: b_means[g])
            for e_c in dict.fromkeys((e1, e2)):
                c3 = [g for g in rem if g != e_c]
                for c3_a, c3_b in ((c3[0], c3[1]), (c3[1], c3[0])):
                    p = [0] * 6
                    p[e_c] = 0
                    p[c3_a] = 1
                    p[c3_b] = 2
                    p[S_inv[0]] = 3
                    p[S_inv[1]] = 4
                    p[S_inv[2]] = 5
                    _add_perm(p)
    elif g_op == "d4-mul" and G == 8:
        # Canonical D4: id={0}, rot90={1,3}, rot180={2}, reflections={4,5,6,7} (conjugacy pairs {4,6} & {5,7})
        if len(S_inv) == 4:
            rem = [g for g in range(8) if g not in S_inv]
            e_c = min(rem, key=lambda g: abs(1.0 - a_means[g]) + b_means[g])
            rem_ne = [g for g in rem if g != e_c]
            r2_c = max(rem_ne, key=lambda g: b_means[g])
            rot90 = [g for g in rem_ne if g != r2_c]
            s0, s1, s2, s3 = S_inv
            # Three pairings of the 4 reflections into D4's two reflection conjugacy classes {4,6} and {5,7},
            # paired with both rot90 orientations so valid D4 relabelings are never blocked by anti-automorphisms.
            for pair_a, pair_b in (((s0, s1), (s2, s3)), ((s0, s2), (s1, s3)), ((s0, s3), (s1, s2))):
                for r90_a, r90_b in ((rot90[0], rot90[1]), (rot90[1], rot90[0])):
                    p = [0] * 8
                    p[e_c] = 0
                    p[r90_a] = 1
                    p[r2_c] = 2
                    p[r90_b] = 3
                    p[pair_a[0]] = 4
                    p[pair_b[0]] = 5
                    p[pair_a[1]] = 6
                    p[pair_b[1]] = 7
                    _add_perm(p)
    elif isinstance(g_op, list) and len(g_op) == 2 and g_op[0] == "mod+" and 2 <= G <= 8:
        e_c = min(range(G), key=lambda g: abs(1.0 - a_means[g]) + b_means[g])
        if e_c != 0:
            _add_perm([(g - e_c) % G for g in range(G)])
        if G % 2 == 0 and len(S_inv) == 1:
            inv_g = S_inv[0]
            base_p = [(g - e_c) % G for g in range(G)]
            cur_half = base_p.index(G // 2)
            if cur_half != inv_g:
                sw = list(base_p)
                sw[cur_half], sw[inv_g] = sw[inv_g], sw[cur_half]
                _add_perm(sw)

    return out


def _extract_diff_conv_lags(c_tap: np.ndarray) -> tuple[int, int] | None:
    """Return `(lag_pos, lag_neg)` when a 4-tap conv has two dominant opposite-sign taps."""
    taps = np.asarray(c_tap, dtype=np.float64)
    K = taps.size
    e = taps ** 2
    tot = float(e.sum())
    if K < 2 or tot < 1e-10:
        return None
    top2 = np.argsort(-e)[:2]
    i0, i1 = int(top2[0]), int(top2[1])
    if taps[i0] * taps[i1] >= 0.0:
        return None
    if e[i0] < 0.15 * tot or e[i1] < 0.15 * tot or (e[i0] + e[i1]) < 0.78 * tot:
        return None
    l0, l1 = K - 1 - i0, K - 1 - i1
    return (l0, l1) if taps[i0] > 0.0 else (l1, l0)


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

    def _head_delta(cols_eval: list[int]) -> np.ndarray:
        Wo_ev = ly.ov[h, cols_eval, 2].astype(np.float64)
        return ov_h[:, :, cols_eval] @ Wo_ev

    def _full_bgdn_r2(feats_3d: np.ndarray, cols_eval: list[int]) -> float:
        """Held-out train-split R² across `o_h`, `out_raw_h`, post-gate `ov_h`, and `delta_h`."""
        best_r = _dual_bgdn_r2(feats_3d, cols_eval)
        if B_tr < 2 or not cols_eval:
            return best_r
        half_d = max(1, B_tr // 2)
        fdim_d = feats_3d.shape[-1]
        X_d0 = feats_3d[:half_d].reshape(-1, fdim_d)
        X_d1 = feats_3d[half_d:].reshape(-1, fdim_d)
        Y_v0 = ov_h[:half_d, :, cols_eval].reshape(-1, len(cols_eval))
        Y_v1 = ov_h[half_d:, :, cols_eval].reshape(-1, len(cols_eval))
        if float(np.var(Y_v1)) > 1e-10:
            yh_v, _ = _fit_linear_proj(X_d0, Y_v0, X_d1)
            best_r = max(best_r, _r2_multi(Y_v1, yh_v))
        d_ev = _head_delta(cols_eval)
        Y_d0 = d_ev[:half_d].reshape(-1, d_ev.shape[-1])
        Y_d1 = d_ev[half_d:].reshape(-1, d_ev.shape[-1])
        if float(np.var(Y_d1)) > 1e-10:
            yh_d, _ = _fit_linear_proj(X_d0, Y_d0, X_d1)
            best_r = max(best_r, _r2_multi(Y_d1, yh_d))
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
    env_tr = decompile_composite._build_ledger_env(ledger, x_tr, vs)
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

    # --- Regime 1: Stateless causal shift/conv (`alpha ≈ 0` OR constant/antipodal-key `beta ≈ 1` so `rho_eff ≈ 0`!) ---
    is_stateless = (
        float(np.quantile(alpha_h, 0.90)) < 0.15
        or (T >= 2 and abs(k_const) > 0.85 and abs(rho_eff_med) < 0.12 and rho_eff_std < 0.18)
    )
    if is_stateless:
        def _score_conv_cand(ex_c: Any, k_c: str, dom_c: int | None, cols_c: list[int]) -> float:
            sv_c = decompile_composite._eval_expr_cached(lst, ex_c, x_tr, bindings_cur, env_tr)
            if sv_c is None:
                return -1.0
            sym_c = sv_c.data.detach().cpu().numpy().astype(np.float64)
            isn_c = sv_c.is_none.detach().cpu().numpy() if sv_c.is_none is not None else None
            if Tq == 1 and sym_c.shape[1] > 1:
                sym_c = sym_c[:, -1:]
                if isn_c is not None:
                    isn_c = isn_c[:, -1:]
            feats_c = _features_from_sym(sym_c, k_c, dom_c, isn_c, max_one_hot=cfg.max_discrete_table)
            best_r = _dual_bgdn_r2(feats_c, cols_c)
            if B_tr >= 2:
                half_c = max(1, B_tr // 2)
                fdim_c = feats_c.shape[-1]
                yh_ov, _ = _fit_linear_proj(
                    feats_c[:half_c].reshape(-1, fdim_c),
                    ov_h[:half_c, :, cols_c].reshape(-1, len(cols_c)),
                    feats_c[half_c:].reshape(-1, fdim_c),
                )
                best_r = max(best_r, _r2_multi(ov_h[half_c:, :, cols_c].reshape(-1, len(cols_c)), yh_ov))
            return best_r

        # Collect dominant opposite-sign diff lags from `k_conv` and `q_conv` (for `S_t = v_t (k_t · q_t)` comparators!)
        kq_diffs_by_stream: dict[str, list[tuple[int, int]]] = {}
        for role_arr, conv_arr, role_nm, side_nm in (
            (ly.k[h], ly.k_conv[h], "K", "k"),
            (ly.q[h], ly.q_conv[h], "Q", "q"),
        ):
            for idx_kq in range(D):
                if float(np.linalg.norm(role_arr[idx_kq])) <= cfg.active_eps:
                    continue
                dp = _extract_diff_conv_lags(conv_arr[idx_kq])
                if dp is None:
                    continue
                sn_kq, _, _ = attr_conv_read(role_arr[idx_kq], conv_arr[idx_kq], f"L{l} {role_nm} {h}.{idx_kq}", side_nm)
                if sn_kq != "one" and not ledger[sn_kq].is_hole and ledger[sn_kq].kind == "real":
                    if dp not in kq_diffs_by_stream.get(sn_kq, ()):
                        kq_diffs_by_stream.setdefault(sn_kq, []).append(dp)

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
        resolved_r1: set[int] = set()
        step_ref_r1: Any = step_stream_nm if step_stream_nm is not None else ["step-index"]

        for (sn, ck, lags_t), cols in by_shift.items():
            st = ledger[sn]
            ex = wrap_lag(sn, ck, list(lags_t))
            kind_s = st.kind if ck == "shift" else "real"
            dom_s = st.domain if ck == "shift" else None
            # Only lag-0 identity copy preserves `is_pos_clock` (lag > 0 is shifted, NOT `0..T-1`!)
            is_p_s = (st.is_pos_clock and (not lags_t or lags_t[0] == 0)) if ck == "shift" else False

            # Check rectified / thresholded / compound comparator candidates derived from `v_conv`, `k_conv`, `q_conv`!
            kq_pairs = kq_diffs_by_stream.get(sn, [])
            v_diff_pair: tuple[int, int] | None = None
            if ck == "diff" and len(lags_t) == 2:
                v_diff_pair = (lags_t[0], lags_t[1])
            elif st.kind == "real":
                for c_v in cols:
                    v_diff_pair = _extract_diff_conv_lags(ly.v_conv[h, c_v])
                    if v_diff_pair is not None:
                        break

            if st.kind == "real" and (v_diff_pair is not None or kq_pairs):
                diff_cands: list[tuple[Any, str, int | None, str, float]] = []
                # Include baseline expression
                diff_cands.append((ex, kind_s, dom_s, "bgdn stateless conv prev", 0.0))

                def _add_diff_pair_cands(la: int, lb: int, src_tag: str) -> None:
                    ea: Any = sn if la == 0 else ["prev", sn, la]
                    eb: Any = sn if lb == 0 else ["prev", sn, lb]
                    l_hi = max(la, lb)
                    diff_cands.append((["-", ea, eb], "real", None, f"bgdn {src_tag} diff", 0.0))
                    diff_cands.append((["max", 0.0, ["-", ea, eb]], "real", None, f"bgdn {src_tag} rectified", 0.005))
                    diff_cands.append((["max", 0.0, ["-", eb, ea]], "real", None, f"bgdn {src_tag} rectified", 0.005))
                    diff_cands.append((["<", eb, ea], "bool", 2, f"bgdn {src_tag} cmp", 0.005))
                    diff_cands.append((["<", ea, eb], "bool", 2, f"bgdn {src_tag} cmp", 0.005))
                    # Causal zero-padding boundary `t < l_hi`: `o_h[:, :l_hi]` is constant when `prev` is zero-padded
                    if l_hi > 0 and Tq == T and T >= l_hi + 1:
                        pad_cond: Any = ["=", step_ref_r1, 0] if l_hi == 1 else ["<", step_ref_r1, l_hi]
                        o_pad_std = float(np.std(o_h[:, :l_hi, cols]))
                        o_tot_std = float(np.std(o_h[:, :, cols])) + 1e-8
                        if o_pad_std < 0.35 * o_tot_std:
                            diff_cands.append((["if", pad_cond, "#f", ["<", ea, eb]], "bool", 2, f"bgdn {src_tag} padded-cmp", 0.01))
                            diff_cands.append((["if", pad_cond, "#f", ["<", eb, ea]], "bool", 2, f"bgdn {src_tag} padded-cmp", 0.01))

                if v_diff_pair is not None:
                    _add_diff_pair_cands(v_diff_pair[0], v_diff_pair[1], "v_conv")
                for kq_la, kq_lb in kq_pairs[:2]:
                    _add_diff_pair_cands(kq_la, kq_lb, "kq_conv")
                    # Compound comparator `S_t = v_t (k_t · q_t)` when `v_conv` and `k/q_conv` diff distinct lags from 0!
                    if v_diff_pair is not None and 0 in v_diff_pair and 0 in (kq_la, kq_lb):
                        lv = v_diff_pair[1] if v_diff_pair[0] == 0 else v_diff_pair[0]
                        lk = kq_lb if kq_la == 0 else kq_la
                        if lv > 0 and lk > 0 and lv != lk:
                            l_s, l_b = min(lv, lk), max(lv, lk)
                            cmp_s = ["<", sn, ["prev", sn, l_s]]
                            cmp_b = ["<", sn, ["prev", sn, l_b]]
                            xor_ex = ["<>", cmp_s, cmp_b]
                            diff_cands.append((xor_ex, "bool", 2, "bgdn compound conv-cmp", 0.01))
                            if Tq == T and T >= l_b + 1:
                                c0_p: Any = ["=", step_ref_r1, 0] if l_s == 1 else ["<", step_ref_r1, l_s]
                                c1_p: Any = ["=", step_ref_r1, l_s] if l_b == l_s + 1 else ["<", step_ref_r1, l_b]
                                pad_xor = ["if", c0_p, "#f", ["if", c1_p, cmp_s, xor_ex]]
                                diff_cands.append((pad_xor, "bool", 2, "bgdn compound padded conv-cmp", 0.012))

                # Evaluate candidates strictly on train `[:vs]`; if `t < l_hi` is constant in `o_h`,
                # evaluate on `o_h` / `out_raw_h` / `ov_h` and prefer exact zero-padding match!
                best_d: tuple[float, float, Any, str, int | None, str] | None = None
                seen_ex: set[str] = set()
                for cand_ex, cand_k, cand_dom, cand_nt, pen in diff_cands:
                    k_ex = shrdlu.format_expr(cand_ex)
                    if k_ex in seen_ex:
                        continue
                    seen_ex.add(k_ex)
                    r2_c = _score_conv_cand(cand_ex, cand_k, cand_dom, cols)
                    # Extra check on `t=0` constant agreement for padded comparators
                    bonus = 0.0
                    if "padded" in cand_nt and Tq == T and T >= 2:
                        o0_std = float(np.std(o_h[:, 0, cols]))
                        o1_std = float(np.std(o_h[:, 1:, cols])) + 1e-8
                        if o0_std < 0.45 * o1_std and r2_c >= 0.65:
                            bonus = 0.04
                    sc_c = r2_c + bonus - pen
                    if best_d is None or sc_c > best_d[0]:
                        best_d = (sc_c, r2_c, cand_ex, cand_k, cand_dom, cand_nt)
                if best_d is not None and best_d[1] >= 0.65:
                    _, _, ex_b, k_b, dom_b, nt_b = best_d
                    out.append(_maybe_wrap_bgdn_gate(ex_b, k_b, dom_b, cols, nt_b, False))
                    resolved_r1.update(cols)
                    continue
                # Otherwise leave `cols` unresolved so Lever 4b (`analyze_bgdn_conv_jacobian`) can inspect them!
                continue

            # Check rectified/thresholded `SiLU(v_conv)` for lag-0 continuous `x` or discrete indicator!
            if ck == "shift" and (not lags_t or lags_t[0] == 0) and len(cols) == 1:
                o_c = o_h[:, :, cols[0]]
                sq_s = st.sym[:vs, -1:] if (Tq == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
                c_1d = _analyze_1d_curve(sq_s, o_c, sn, st.kind, st.domain)
                if c_1d is not None and c_1d[1] >= 0.88 and c_1d[0] != sn:
                    ex, kind_s = c_1d[0], c_1d[2]
                    dom_s = 2 if kind_s == "bool" else (st.domain if kind_s == "int" else None)
                    is_p_s = False
            # Verify shift fit before claiming so weak shifts fall through to Lever 4b!
            r2_sh = _score_conv_cand(ex, kind_s, dom_s, cols)
            if r2_sh >= 0.65 or st.kind == "int":
                out.append(_maybe_wrap_bgdn_gate(ex, kind_s, dom_s, cols, "bgdn stateless conv prev", is_p_s))
                resolved_r1.update(cols)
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
                        if _score_conv_cand(ex_sm, "real", None, cols) >= 0.70:
                            out.append(_maybe_wrap_bgdn_gate(ex_sm, "real", None, cols, "bgdn stateless conv smooth", False))
                            resolved_r1.update(cols)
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
                            resolved_r1.update(cols)
        if out:
            pos_results.extend(out)
            rem_r1 = [c for c in active_ov if c not in resolved_r1]
            if not rem_r1:
                return pos_results
            active_ov = rem_r1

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
                    sv_tog = decompile_composite._eval_expr_cached(lst, ex_par, x_tr, bindings_cur, env_tr)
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
                    sv_g = decompile_composite._eval_expr_cached(lst, ex_g, x_tr, bindings_cur, env_tr)
                    if sv_g is not None:
                        gv = sv_g.data.cpu().numpy()
                        if Tq == 1:
                            gv = gv[:, -1:]
                        g_oh = np.eye(G, dtype=np.float64)[np.clip(np.rint(gv).astype(np.int64), 0, G - 1)]
                        if _dual_bgdn_r2(g_oh, active_ov) > 0.78:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_g, "int", G, active_ov, f"bgdn finite group {shrdlu.format_expr(g_op)}", False)]

        # 2c. State-quotient finite-monoid lifter for `beta > 1.25` heads with multi-tap `k_conv`:
        #     When `mean(beta > 1.25) >= 0.20` and averaged `T_g` failed (because 4-tap `k_conv`
        #     rotates `k_t` per local window, collapsing `det(E[T_g])` and commutators), test
        #     named closed finite-group scans (`s3-mul`, `d4-mul`, `(mod+ V)`) plus 0-numeric-DOF
        #     identity/involution-class relabelings derived purely from `(alpha(g), beta(g))`!
        if float((beta_h > 1.25).mean()) >= 0.20:
            k_tap_e = np.sum(ly.k_conv[h].astype(np.float64) ** 2, axis=0) if ly.k_conv is not None else np.zeros(1)
            has_multitap_k = bool(k_tap_e.size >= 2 and float(k_tap_e.sum()) > 1e-10 and float(k_tap_e[:-1].sum()) >= 0.20 * float(k_tap_e.sum()))
            sq_streams: list[str] = []
            if gen_name is not None and gen_name in ledger:
                sq_streams.append(gen_name)
            if "in" in ledger and "in" not in sq_streams:
                sq_streams.append("in")

            best_grp: tuple[float, float, Any, int, str] | None = None
            best_par_q: tuple[float, Any, str] | None = None
            for sq_nm in sq_streams:
                sq_st = ledger[sq_nm]
                if (
                    sq_st.is_hole or sq_st.is_feeder or sq_st.kind != "int"
                    or sq_st.is_pos_clock or sq_st.domain is None
                    or not (2 <= sq_st.domain <= 8)
                    or sq_st.sym.ndim != 2 or sq_st.sym.shape[1] != T
                ):
                    continue
                G_sq = int(sq_st.domain)
                si_sq = np.clip(np.rint(sq_st.sym[:vs]).astype(np.int64), 0, G_sq - 1)
                si_flat = si_sq.ravel()
                g_cnts = np.bincount(si_flat, minlength=G_sq)
                a_sums = np.bincount(si_flat, weights=alpha_h.ravel(), minlength=G_sq)
                b_sums = np.bincount(si_flat, weights=beta_h.ravel(), minlength=G_sq)
                a_means_sq: dict[int, float] = {}
                b_means_sq: dict[int, float] = {}
                for g_v in np.flatnonzero(g_cnts >= 4).tolist():
                    a_means_sq[g_v] = float(a_sums[g_v] / g_cnts[g_v])
                    b_means_sq[g_v] = float(b_sums[g_v] / g_cnts[g_v])
                if len(b_means_sq) < 2:
                    continue

                # Sign-parity quotient purely from `beta(g) > 1.25` reflection class
                s_inv_sq = [g_v for g_v in sorted(b_means_sq) if b_means_sq[g_v] > 1.25]
                if 0 < len(s_inv_sq) < len(b_means_sq):
                    pred_inv: Any = (
                        ["=", sq_nm, s_inv_sq[0]]
                        if len(s_inv_sq) == 1
                        else ["in?", sq_nm, ["vec", *s_inv_sq]]
                    )
                    ex_pq = ["prefix-parity", pred_inv]
                    sv_pq = decompile_composite._eval_expr_cached(lst, ex_pq, x_tr, bindings_cur, env_tr)
                    if sv_pq is not None:
                        pq_v = sv_pq.data.detach().cpu().numpy().astype(np.float64)
                        if Tq == 1 and pq_v.shape[1] > 1:
                            pq_v = pq_v[:, -1:]
                        r2_pq = _full_bgdn_r2(pq_v[..., None], active_ov)
                        if r2_pq >= 0.85 and (best_par_q is None or r2_pq > best_par_q[0]):
                            best_par_q = (r2_pq, ex_pq, f"bgdn state-quotient beta-parity (r2={r2_pq:.2f})")

                # Closed named finite groups (`s3-mul` when V=6, `d4-mul` when V=8, `(mod+ V)`)
                g_ops_sq: list[Any] = []
                if G_sq == 6:
                    g_ops_sq.append("s3-mul")
                elif G_sq == 8:
                    g_ops_sq.append("d4-mul")
                g_ops_sq.append(["mod+", G_sq])

                for g_op in g_ops_sq:
                    elem_cands: list[tuple[Any, str, float]] = [(sq_nm, "", 0.0)]
                    for perm in _gate_derived_group_relabelings(g_op, G_sq, a_means_sq, b_means_sq):
                        elem_cands.append((["ref", ["vec", *perm], sq_nm], " relabeled", 0.015))
                    for elem_ex, rel_tag, pen_sq in elem_cands:
                        base_g: Any = ["scan-group", g_op, elem_ex]
                        lag_cands: list[tuple[Any, str, float]] = [(base_g, "", pen_sq)]
                        if has_multitap_k:
                            lag_cands.append((["prev", base_g, 1], " lag-1", pen_sq + 0.01))
                        for ex_sq, lag_tag, tot_pen in lag_cands:
                            sv_sq = decompile_composite._eval_expr_cached(lst, ex_sq, x_tr, bindings_cur, env_tr)
                            if sv_sq is None:
                                continue
                            gv_sq = sv_sq.data.detach().cpu().numpy()
                            isn_sq = sv_sq.is_none.detach().cpu().numpy() if sv_sq.is_none is not None else None
                            if Tq == 1 and gv_sq.shape[1] > 1:
                                gv_sq = gv_sq[:, -1:]
                                if isn_sq is not None:
                                    isn_sq = isn_sq[:, -1:]
                            feats_sq = _features_from_sym(gv_sq, "int", G_sq, isn_sq, max_one_hot=cfg.max_discrete_table)
                            r2_sq = _full_bgdn_r2(feats_sq, active_ov)
                            if r2_sq >= 0.78:
                                sc_sq = r2_sq - tot_pen
                                if best_grp is None or sc_sq > best_grp[0]:
                                    best_grp = (
                                        sc_sq, r2_sq, ex_sq, G_sq,
                                        f"bgdn state-quotient group {shrdlu.format_expr(g_op)}{rel_tag}{lag_tag} (r2={r2_sq:.2f})",
                                    )

            if best_grp is not None and (best_par_q is None or best_grp[1] > best_par_q[0] + 0.05):
                return pos_results + [_maybe_wrap_bgdn_gate(best_grp[2], "int", best_grp[3], active_ov, best_grp[4], False)]
            if best_par_q is not None:
                return pos_results + [_maybe_wrap_bgdn_gate(best_par_q[1], "bool", 2, active_ov, best_par_q[2], False)]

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
                    t0 = max(k_lag, 0)
                    ki_v = np.clip(np.rint(k_sym_lag[:, t0:]).astype(np.int64), 0, K_dom - 1)
                    qi_v = np.clip(np.rint(q_sym_lag).astype(np.int64), 0, K_dom - 1)
                    ki_flat = ki_v.ravel()
                    qi_flat = qi_v.ravel()
                    k_cnt = np.bincount(ki_flat, minlength=K_dom)
                    q_cnt = np.bincount(qi_flat, minlength=K_dom)
                    k_seen = k_cnt > 0
                    q_seen = q_cnt > 0
                    np.add.at(k_proto, ki_flat, kh[:, t0:].reshape(-1, D))
                    np.add.at(q_proto, qi_flat, qr_h.reshape(-1, D))
                    k_proto[k_seen] /= k_cnt[k_seen, None]
                    q_proto[q_seen] /= q_cnt[q_seen, None]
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

    # --- Regime 3b: Conditional-write `bGDN` depth-indexed stack (`scan-dict` indexed by push/pop depth) ---
    if max(float(np.median(alpha_h)), float(np.mean(alpha_h))) >= 0.85:
        b_at_stk = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        pref_stk = b_at_stk[0][0] if (b_at_stk and not ledger[b_at_stk[0][0]].is_hole) else None
        stk_res = decompile_composite.analyze_bgdn_conditional_stack(
            lst, alpha_h, beta_h, o_raw_h, o_h, ov_h, _head_delta(active_ov), active_ov,
            ledger, x_tr, bindings_cur,
            lambda l_a, ex_a, x_a, b_a: decompile_composite._eval_expr_cached(l_a, ex_a, x_a, b_a, env_tr),
            vs, cfg.max_discrete_table,
            preferred_stream=pref_stk,
        )
        if stk_res is not None:
            ex_st, k_st, dom_st, cols_st, nt_st, isp_st = stk_res
            return pos_results + [_maybe_wrap_bgdn_gate(ex_st, k_st, dom_st, cols_st, nt_st, isp_st)]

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
                    sv_rc = decompile_composite._eval_expr_cached(lst, rc_expr, x_tr, bindings_cur, env_tr)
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
                        sv_pa_b = decompile_composite._eval_expr_cached(lst, pa_ex_b, x_tr, bindings_cur, env_tr)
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
                    sv_rc_b = decompile_composite._eval_expr_cached(lst, rc_expr_b, x_tr, bindings_cur, env_tr)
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
                    th_fits: list[tuple[float, bool]] = []
                    xf_b = xs_tr.reshape(-1)
                    if abs(cb_x) > 0.40:
                        p_b = np.clip(beta_h / 2.0, 0.01, 0.99)
                        logit_b = np.log(p_b / (1.0 - p_b)).reshape(-1)
                        slope_b, int_b = np.polyfit(xf_b, logit_b, 1)
                        if abs(slope_b) > 0.15:
                            th_fits.append((float(-int_b / slope_b), slope_b > 0))
                    if abs(ca_x) > 0.40:
                        # Anti-correlated `alpha` (`1 - alpha` increases with salience `x`!)
                        p_a = np.clip(1.0 - alpha_h, 0.01, 0.99)
                        logit_a = np.log(p_a / (1.0 - p_a)).reshape(-1)
                        slope_a, int_a = np.polyfit(xf_b, logit_a, 1)
                        if abs(slope_a) > 0.15:
                            th_fits.append((float(-int_a / slope_a), slope_a > 0))
                    if len(th_fits) == 2 and th_fits[0][1] == th_fits[1][1]:
                        th_fits.append((0.5 * (th_fits[0][0] + th_fits[1][0]), th_fits[0][1]))
                    seen_th: set[tuple[Any, bool]] = set()
                    for th_raw, pos_dir in th_fits:
                        th_b = _round_clean(th_raw)
                        if (th_b, pos_dir) in seen_th:
                            continue
                        seen_th.add((th_b, pos_dir))
                        g_ex = ["<~", th_b, vn_s] if pos_dir else ["<~", vn_s, th_b]
                        sal_cands.append((["latch~", g_ex, vn_s], "bgdn salience latch~"))
                    best_sal: tuple[float, Any, str] | None = None
                    sal_eval_cache: list[tuple[Any, str, np.ndarray]] = []
                    for ex_sal, nt_sal in sal_cands:
                        sv_sal = decompile_composite._eval_expr_cached(lst, ex_sal, x_tr, bindings_cur, env_tr)
                        if sv_sal is None:
                            continue
                        sv_np = sv_sal.data.cpu().numpy().astype(np.float64)
                        if Tq == 1 and sv_np.shape[1] > 1:
                            sv_np = sv_np[:, -1:]
                        sal_eval_cache.append((ex_sal, nt_sal, sv_np[..., None]))
                        r2_sal = _dual_bgdn_r2(sv_np[..., None], active_ov)
                        if B_tr >= 2:
                            yh_ov_s, _ = _fit_linear_proj(
                                sv_np[:half].reshape(-1, 1),
                                ov_h[:half, :, active_ov].reshape(-1, len(active_ov)),
                                sv_np[half:].reshape(-1, 1),
                            )
                            r2_sal = max(r2_sal, _r2_multi(ov_h[half:, :, active_ov].reshape(-1, len(active_ov)), yh_ov_s))
                        if r2_sal > 0.72 and (best_sal is None or r2_sal > best_sal[0]):
                            best_sal = (r2_sal, ex_sal, nt_sal)
                    if best_sal is not None:
                        return pos_results + [_maybe_wrap_bgdn_gate(best_sal[1], "real", None, active_ov, best_sal[2], False)]
                    # Sub-channel salience check when only a subset of channels carry `latch~` / `max-of`!
                    if len(active_ov) >= 2 and sal_eval_cache:
                        best_sub_sal: tuple[float, list[int], Any, str] | None = None
                        for ex_sal, nt_sal, f3_sal in sal_eval_cache:
                            good_cols = [c_s for c_s in active_ov if _dual_bgdn_r2(f3_sal, [c_s]) >= 0.72]
                            if good_cols:
                                r2_g = _dual_bgdn_r2(f3_sal, good_cols)
                                if best_sub_sal is None or (len(good_cols), r2_g) > (len(best_sub_sal[1]), best_sub_sal[0]):
                                    best_sub_sal = (r2_g, good_cols, ex_sal, nt_sal)
                        if best_sub_sal is not None:
                            _, s_cols_sal, ex_sal, nt_sal = best_sub_sal
                            pos_results.append(_maybe_wrap_bgdn_gate(ex_sal, "real", None, s_cols_sal, nt_sal, False))
                            rem_sal = [c_s for c_s in active_ov if c_s not in set(s_cols_sal)]
                            if not rem_sal:
                                return pos_results
                            active_ov = rem_sal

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

            # Multi-channel or 1-channel `RMSNorm_D` `vec` causal `hist` / `prefix-sum` / set-membership `scan-dict` / `ema`!
            if (
                len(active_ov) >= 1 and vs_s.kind == "int"
                and vs_s.domain is not None and 2 <= vs_s.domain <= cfg.max_discrete_table
            ):
                # First check `output_norm`-curved discrete `(prefix-count (= v k))` (domain = T+1, e.g. `prefix_count h2` R2=0.96!)
                if len(active_ov) >= 2 and eff_dec >= 0.80 and vs_s.domain == 2 and (T + 1) <= cfg.max_discrete_table:
                    for k_tok in (1, 0):
                        ex_pc = ["prefix-count", ["=", v_name, k_tok]]
                        sv_pc = decompile_composite._eval_expr_cached(lst, ex_pc, x_tr, bindings_cur, env_tr)
                        if sv_pc is None:
                            continue
                        pc_np = sv_pc.data.cpu().numpy()
                        if Tq == 1 and pc_np.shape[1] > 1:
                            pc_np = pc_np[:, -1:]
                        pc_oh = np.eye(T + 1, dtype=np.float64)[np.clip(np.rint(pc_np).astype(np.int64), 0, T)]
                        if _dual_bgdn_r2(pc_oh, active_ov) >= 0.88:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_pc, "int", T + 1, active_ov, "bgdn output_norm prefix-count", False)]

                vec_cands: list[tuple[Any, str, int | None, str]] = []
                if dec == 1 or eff_dec >= 0.88:
                    if lst.arch != "bgdn":
                        vec_cands.append((["hist", v_name], "vec", vs_s.domain, "bgdn causal vec hist"))
                    else:
                        vec_cands.append((["/", ["prefix-sum", ["one-hot", v_name, vs_s.domain]], ["real", ["cur-len"]]], "vec", vs_s.domain, "bgdn causal vec hist"))
                    vec_cands.append((["prefix-sum", ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, "bgdn causal vec prefix-sum"))
                    # Set-membership `scan-dict` `(vec-of (i V) (ref (scan-dict 1 v 1.0 'overwrite) i 0.0))` (e.g. `count_distinct`!)
                    vec_cands.append((
                        ["vec-of", ["i", vs_s.domain], ["ref", ["scan-dict", 1, v_name, 1.0, "'overwrite"], "i", 0.0]],
                        "vec", vs_s.domain, "bgdn set-membership scan-dict",
                    ))
                    vec_cands.append((
                        ["vec-of", ["i", vs_s.domain], ["ref", ["scan-dict", 1, ["prev", v_name, 1, "'none"], 1.0, "'overwrite"], "i", 0.0]],
                        "vec", vs_s.domain, "bgdn set-membership scan-dict (lag-1)",
                    ))
                    if vs_s.domain == 2:
                        vec_cands.append((["scan", 1, ["if", ["=", v_name, 0], 1, -1]], "int", None, "bgdn signed balance scan"))
                        vec_cands.append((["/", ["real", ["scan", 1, ["if", ["=", v_name, 0], 1, -1]]], ["real", ["cur-len"]]], "real", None, "bgdn normalized balance scan"))
                if dec != 1:
                    vec_cands.append((["ema", dec, ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, f"bgdn multi-channel vec ema({dec})"))
                best_vc: tuple[float, Any, str, int | None, str] | None = None
                for ex_v, kv_v, dom_v, nt_v in vec_cands:
                    sv_v = decompile_composite._eval_expr_cached(lst, ex_v, x_tr, bindings_cur, env_tr)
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
                    sv_pa = decompile_composite._eval_expr_cached(lst, pa_ex, x_tr, bindings_cur, env_tr)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = decompile_composite._eval_expr_cached(lst, ["prefix-count", v_name], x_tr, bindings_cur, env_tr)
                        r2_pc = _corr(o_c, sv_pc.data.cpu().numpy()[:, -1:] if (sv_pc and Tq == 1) else (sv_pc.data.cpu().numpy() if sv_pc else pa_v)) ** 2
                        if r2_pa > 0.90 and (r2_pa > r2_pc + 0.05 or (o_raw_h is not None and _corr(o_raw_h[:, :, c0], pa_v) ** 2 < r2_pa - 0.05)):
                            return pos_results + [_maybe_wrap_bgdn_gate(pa_ex, "bool", 2, active_ov, "bgdn output_norm prefix-any?", False)]
                if dec == 1:
                    ex_s: Any = ["prefix-count", v_name] if vs_s.kind == "bool" else ["prefix-sum", v_name]
                    k_s_4c = "int" if vs_s.kind == "bool" else "real"
                    dom_s_4c = (T + 1) if vs_s.kind == "bool" else None
                    nt_s_4c = "bgdn scan"
                else:
                    ex_s = ["ema", dec, v_name] if k_const > 0.80 else ["scan~", dec, v_name]
                    k_s_4c = "real"
                    dom_s_4c = None
                    nt_s_4c = f"bgdn eff-decay({dec})"
                # On multi-channel heads, verify the monolithic scan fits ALL channels before returning
                # so multiplexed heads (e.g. half EMA + half step-index) reach pre-norm sub-channel clustering!
                can_claim_monolith = True
                if len(active_ov) >= 2 and B_tr >= 4:
                    sv_4c = decompile_composite._eval_expr_cached(lst, ex_s, x_tr, bindings_cur, env_tr)
                    if sv_4c is not None:
                        v4c = sv_4c.data.detach().cpu().numpy().astype(np.float64)
                        if Tq == 1 and v4c.shape[1] > 1:
                            v4c = v4c[:, -1:]
                        f4c = _features_from_sym(v4c, k_s_4c, dom_s_4c, max_one_hot=cfg.max_discrete_table)
                        if _dual_bgdn_r2(f4c, active_ov) < 0.65:
                            can_claim_monolith = False
                if can_claim_monolith:
                    return pos_results + [_maybe_wrap_bgdn_gate(ex_s, k_s_4c, dom_s_4c, active_ov, nt_s_4c, False)]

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
                    sv_pa = decompile_composite._eval_expr_cached(lst, pa_ex, x_tr, bindings_cur, env_tr)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = decompile_composite._eval_expr_cached(lst, ["prefix-count", pred_e], x_tr, bindings_cur, env_tr)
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
            op_gen, ledger[op_gen], x_tr, bindings_cur,
            lambda l_a, ex_a, x_a, b_a: decompile_composite._eval_expr_cached(l_a, ex_a, x_a, b_a, env_tr),
            vs,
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
                    sv_sp = decompile_composite._eval_expr_cached(lst, ex_sp, x_tr, bindings_cur, env_tr)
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

    # --- Pre-norm sub-channel clustering by temporal signature (cures FM3 on multiplexed bGDN heads!) ---
    if len(active_ov) >= 2:
        cl_banks = _cluster_bgdn_prenorm_subchannels(
            lst, l, h, ly, active_ov, o_raw_h, o_h, alpha_h, beta_h, k_const, eff_dec,
            ledger, attr_conv_read, step_stream_nm, x_tr, bindings_cur, env_tr, vs, cfg,
        )
        if cl_banks:
            return pos_results + [
                _maybe_wrap_bgdn_gate(ex_cl, k_cl, dom_cl, cols_cl, nt_cl, isp_cl)
                for ex_cl, k_cl, dom_cl, cols_cl, nt_cl, isp_cl in cl_banks
            ]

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
        if Y_o0 is not None and Y_o1 is not None and float(np.var(Y_o1)) > 1e-10:
            yh_o, _ = _fit_linear_proj(X0, Y_o0, X1)
            r2_best = max(r2_best, _r2_multi(Y_o1, yh_o))
        return r2_best

    bindings_cur = [
        (k, v.expr) for k, v in ledger.items()
        if k not in ("in", "x", "pos", "one") and not v.is_hole and not v.is_feeder
        and not (isinstance(v.expr, list) and v.expr[:1] == ["?"])
    ]
    env_tr = decompile_composite._build_ledger_env(ledger, x_tr, vs)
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
            has_strong_neg_beta = False
            max_comm_any = 0.0
            a_means_j: dict[int, float] = {}
            b_means_j: dict[int, float] = {}
            for h_i in hole_h_ids:
                ah = alpha_all[:, :, h_i]
                bh = beta_all[:, :, h_i]
                kh = k_all[:, :, h_i]
                if float((bh > 1.25).mean()) >= 0.20:
                    has_strong_neg_beta = True
                    has_refl_or_orth = True
                    if not b_means_j:
                        for g_j in range(G):
                            mg_j = si == g_j
                            if int(mg_j.sum()) >= 4:
                                a_means_j[g_j] = float(ah[mg_j].mean())
                                b_means_j[g_j] = float(bh[mg_j].mean())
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
            if G == 6 and (max_comm_any > 0.10 or has_strong_neg_beta):
                g_ops.append("s3-mul")
            elif G == 8 and (max_comm_any > 0.10 or has_strong_neg_beta):
                g_ops.append("d4-mul")
            g_ops.append(["mod+", G])
            for g_op in g_ops:
                elem_list_j: list[tuple[Any, str]] = [(sn, "")]
                if has_strong_neg_beta and a_means_j and b_means_j:
                    for perm_j in _gate_derived_group_relabelings(g_op, G, a_means_j, b_means_j):
                        elem_list_j.append((["ref", ["vec", *perm_j], sn], " relabeled"))
                for elem_j, rel_tag_j in elem_list_j:
                    base_ex: Any = ["scan-group", g_op, elem_j]
                    for ex_g, tag_g in ((base_ex, ""), (["prev", base_ex, 1], " lag-1")):
                        sv_g = decompile_composite._eval_expr_cached(lst, ex_g, x_tr, bindings_cur, env_tr)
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
                            cands.append((ex_g, "int", G, f"bgdn joint multi-head scan-group {shrdlu.format_expr(g_op)}{rel_tag_j}{tag_g} (r2={r2_g:.2f})", False, r2_g))

    # 2. Multi-head `prefix-sum` (`one-hot`), set-membership `scan-dict`, & binary `prefix-count`,
    #    strictly gated on `alpha >= 0.85` retention!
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
                sv_pc = decompile_composite._eval_expr_cached(lst, ex_pc, x_tr, bindings_cur, env_tr)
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
            sv_ps = decompile_composite._eval_expr_cached(lst, ex_ps, x_tr, bindings_cur, env_tr)
            if sv_ps is not None:
                psv = sv_ps.data.detach().cpu().numpy().astype(np.float64)
                if Tq == 1 and psv.shape[1] > 1:
                    psv = psv[:, -1:]
                r2_ps = _joint_r2(psv)
                if r2_ps >= 0.72:
                    cands.append((ex_ps, "vec", V_in, f"bgdn joint multi-head prefix-sum (r2={r2_ps:.2f})", False, r2_ps))
            # 2b. Multi-head set-membership `scan-dict` (e.g. `count_distinct` splitting keys across heads!)
            for key_ex, tag_sd in (("in", ""), (["prev", "in", 1, "'none"], " lag-1")):
                ex_sd = ["vec-of", ["i", V_in], ["ref", ["scan-dict", 1, key_ex, 1.0, "'overwrite"], "i", 0.0]]
                sv_sd = decompile_composite._eval_expr_cached(lst, ex_sd, x_tr, bindings_cur, env_tr)
                if sv_sd is not None:
                    sdv = sv_sd.data.detach().cpu().numpy().astype(np.float64)
                    if Tq == 1 and sdv.shape[1] > 1:
                        sdv = sdv[:, -1:]
                    r2_sd = _joint_r2(sdv)
                    if r2_sd >= 0.78:
                        cands.append((ex_sd, "vec", V_in, f"bgdn joint multi-head set-membership scan-dict{tag_sd} (r2={r2_sd:.2f})", False, r2_sd))

        # 2c. Multi-head associative `scan-dict` / `dict-lookup` (when `>= 2` heads have `alpha >= 0.85, q90(beta) >= 0.50, |kdot| < 0.35`,
        #     splitting keys across heads and decoding via post-gate `W_g(q)` as in `kv_overwrite`!)
        if beta_all is not None and k_all is not None and T >= 3 and 4 <= V_in <= cfg.max_discrete_table:
            assoc_h_ids: list[int] = []
            for h_i in hole_h_ids:
                ah_m = float(np.median(alpha_all[:, :, h_i]))
                bh_q90 = float(np.quantile(beta_all[:, :, h_i], 0.90))
                kd_m = float(np.median(np.sum(k_all[:, 1:, h_i] * k_all[:, :-1, h_i], axis=-1)))
                if ah_m >= 0.85 and bh_q90 >= 0.50 and abs(kd_m) < 0.35:
                    assoc_h_ids.append(h_i)
            if len(assoc_h_ids) >= 2:
                iv = np.rint(ledger["in"].sym[:vs]).astype(np.int64)
                kv_cands: list[tuple[Any, str, int | None, str]] = []
                # Mechanistically infer value-write predicate from model's own `beta` mask, `W_k`/`W_v` norms,
                # or position-agnostic token-domain split (NEVER assuming `T % 2 == 1` or even/odd positions!)
                wk_norms: np.ndarray | None = None
                wv_norms: np.ndarray | None = None
                if l == 0 and lst.embed is not None and lst.embed.shape[0] >= V_in:
                    emb_v = lst.embed[:V_in].astype(np.float64)
                    emb_n = emb_v / np.sqrt(np.mean(emb_v ** 2, axis=-1, keepdims=True) + 1e-6)
                    wk_n = np.zeros(V_in, dtype=np.float64)
                    wv_n = np.zeros(V_in, dtype=np.float64)
                    for h_i in assoc_h_ids:
                        wk_n += np.linalg.norm(emb_n @ ly.k[h_i].astype(np.float64).T, axis=-1)
                        wv_n += np.linalg.norm(emb_n @ ly.ov[h_i, :, 1].astype(np.float64).T, axis=-1)
                    wk_norms = wk_n / float(len(assoc_h_ids))
                    wv_norms = wv_n / float(len(assoc_h_ids))
                write_cands = decompile_composite._infer_kv_write_candidates(
                    iv, V_in,
                    beta_arr=beta_all[:, :, assoc_h_ids],
                    w_k_embed_norms=wk_norms,
                    w_v_embed_norms=wv_norms,
                )
                for w_pred, _v_cut, w_tag in write_cands:
                    ex_dl = ["dict-lookup", ["if", w_pred, ["prev", "in", 1], "'none"], "in", "in", "'none"]
                    kv_cands.append((ex_dl, "int", V_in, f"bgdn joint multi-head associative dict-lookup ({w_tag})"))
                kv_cands.append((
                    ["dict-lookup", ["prev", "in", 1], "in", "in", "'none"],
                    "int", V_in, "bgdn joint multi-head associative dict-lookup",
                ))
                # Also check post-gate `ov_joint` R² when `W_g(q)` couples query & recalled value!
                ov_t = layer_cache.get("ov")
                ov_joint_last: np.ndarray | None = None
                if ov_t is not None:
                    ov_np = ov_t[:vs].detach().cpu().numpy().astype(np.float64)
                    ov_cols_all = [hh["h"] * D + c for hh in hole_heads for c in hh["cols"]]
                    if ov_cols_all:
                        ov_joint_last = ov_np[:, -1:, ov_cols_all]
                for ex_kv, k_kv, dom_kv, nt_kv in kv_cands:
                    sv_kv = decompile_composite._eval_expr_cached(lst, ex_kv, x_tr, bindings_cur, env_tr)
                    if sv_kv is None:
                        continue
                    kvv = sv_kv.data.detach().cpu().numpy()
                    kvn = sv_kv.is_none.detach().cpu().numpy() if sv_kv.is_none is not None else None
                    if Tq == 1 and kvv.shape[1] > 1:
                        kvv = kvv[:, -1:]
                        if kvn is not None:
                            kvn = kvn[:, -1:]
                    feats_kv = _features_from_sym(kvv, k_kv, dom_kv, kvn, max_one_hot=cfg.max_discrete_table)
                    r2_kv = _joint_r2(feats_kv)
                    # For `readout="last"` models (`Tq == T > 1`), also evaluate at the associative query readout `t = -1`!
                    if lst.readout == "last" and Tq > 1:
                        fdim_k = feats_kv.shape[-1]
                        yh_last, _ = _fit_linear_proj(
                            feats_kv[:half, -1].reshape(-1, fdim_k),
                            delta_joint[:half, -1].reshape(-1, d),
                            feats_kv[half:, -1].reshape(-1, fdim_k),
                        )
                        r2_kv = max(r2_kv, _r2_multi(delta_joint[half:, -1].reshape(-1, d), yh_last))
                    # Also check post-gate `(q, y)` R² at last position (`t = -1`) to confirm gate-coupled key splitting!
                    r2_qy = 0.0
                    if ov_joint_last is not None and V_in <= 16:
                        q_last = np.clip(iv[:, -1], 0, V_in - 1)
                        y_last = np.clip(np.rint(kvv[:, -1]).astype(np.int64), 0, V_in - 1)
                        if kvn is not None:
                            y_last = np.where(kvn[:, -1], 0, y_last)
                        # Compact observed `(q, y)` pairs
                        pair_ids = q_last * V_in + y_last
                        uniq_p, inv_p = np.unique(pair_ids, return_inverse=True)
                        if 2 <= len(uniq_p) <= min(32, B_tr // 3):
                            p_oh = np.eye(len(uniq_p), dtype=np.float64)[inv_p]
                            yh_qy, _ = _fit_linear_proj(
                                p_oh[:half], ov_joint_last[:half, 0], p_oh[half:],
                            )
                            r2_qy = _r2_multi(ov_joint_last[half:, 0], yh_qy)
                    if r2_kv >= 0.52 or (r2_kv >= 0.40 and r2_qy >= 0.80):
                        sc_kv = max(r2_kv, 0.5 * (r2_kv + r2_qy))
                        cands.append((ex_kv, k_kv, dom_kv, f"{nt_kv} (r2={r2_kv:.2f}, qy={r2_qy:.2f})", False, sc_kv))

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
