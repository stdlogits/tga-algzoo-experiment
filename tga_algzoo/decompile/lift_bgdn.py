"""Unified bGDN physics lifter: joint q/k/v convs, bilinear comparators, Householder scans, spectral groups, scans, dicts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..etaoin import asm, interp
from .discover import classify_conv_taps
from .state import DecompileState, only_last_active
from .types import (
    CircuitCandidate,
    DecompileConfig,
    LiftProposal,
    Stream,
    corr_1d,
    features_from_sym,
    fit_linear_map,
    in_set_expr,
    r2_1d,
    r2_multi,
    round_clean,
    shift_array,
    slice_env,
    tensor_to_np,
    tok_lit,
)


def _cand_delta_tr(
    lst: asm.Listing,
    run: interp.Run,
    cand: CircuitCandidate,
    vs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(delta_tr [B, Tq, d], act_tr [B, Tq, k])` for `cand` (including coupled MLP units when `joint`)."""
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    D = ly.head_dim
    ov_t = tensor_to_np(l_run["ov"][:vs], np.float64)
    cols = [h * D + c for h, c in cand.ov_channels]
    if not cols:
        B_tr, Tq = ov_t.shape[0], ov_t.shape[1]
        delta = np.zeros((B_tr, Tq, lst.d), dtype=np.float64)
        act = np.zeros((B_tr, Tq, 0), dtype=np.float64)
    else:
        act = ov_t[:, :, cols]
        W_o = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in cand.ov_channels], axis=0)
        delta = act @ W_o
    if cand.mlp_units:
        m_act = tensor_to_np(l_run["mlp"][:vs], np.float64)[:, :, cand.mlp_units]
        W_m = np.stack([ly.mlp[m, 2].astype(np.float64) for m in cand.mlp_units], axis=0)
        delta = delta + (m_act @ W_m)
    return delta, act


def _derive_binary_pred_on_stream(
    mask_2d: np.ndarray,
    st: Stream,
    vs: int,
    *,
    use_str: bool = False,
    decode_token: Any | None = None,
    encode_token: Any | None = None,
    max_set: int = 16,
) -> tuple[Any, np.ndarray] | None:
    """Derive a clean boolean predicate on stream `st` matching `mask_2d [B, T]` (>= 90% accuracy)."""
    sym = st.sym[:vs]
    if sym.ndim != 2 or sym.shape != mask_2d.shape:
        return None
    frac_on = float(mask_2d.mean())
    if frac_on < 0.02 or frac_on > 0.98:
        return None
    if st.kind == "bool":
        b = sym > 0.5
        if float((b == mask_2d).mean()) >= 0.92:
            return st.name, b
        if float(((~b) == mask_2d).mean()) >= 0.92:
            return ["not", st.name], ~b
        return None
    if st.kind == "int" and st.domain is not None and st.domain >= 2:
        iv = np.rint(sym).astype(np.int64)
        valid_mask = (~st.is_none[:vs]) if (st.is_none is not None and st.is_none[:vs].shape == iv.shape) else np.ones(iv.shape, dtype=bool)
        if st.domain <= 64:
            on_toks: list[int] = []
            off_toks: list[int] = []
            for v in range(st.domain):
                mv = (iv == v) & valid_mask
                if int(mv.sum()) < 3:
                    continue
                r = float(mask_2d[mv].mean())
                if r >= 0.85:
                    on_toks.append(v)
                elif r <= 0.15:
                    off_toks.append(v)
            if not on_toks or not off_toks:
                return None
            pred_m = np.isin(iv, on_toks) & valid_mask
            if float((pred_m == mask_2d).mean()) < 0.90:
                return None
            # Prefer compact range inequalities `<` / `>=` when contiguous
            if on_toks == list(range(0, max(on_toks) + 1)) and max(on_toks) + 1 < st.domain:
                return ["<", st.name, max(on_toks) + 1], pred_m
            if on_toks == list(range(min(on_toks), st.domain)) and min(on_toks) > 0:
                return [">=", st.name, min(on_toks)], pred_m
            if len(on_toks) <= max_set:
                return in_set_expr(st.name, on_toks, use_str=use_str, decode_token=decode_token, encode_token=encode_token), pred_m
            if len(off_toks) <= max_set:
                return ["not", in_set_expr(st.name, off_toks, use_str=use_str, decode_token=decode_token, encode_token=encode_token)], pred_m
            return None
        else:
            # Large-vocab LM sparse token-set derivation from observed tokens on `mask_2d` (zero O(V) loop!)
            on_vals = iv[mask_2d & valid_mask]
            if on_vals.size < 3:
                return None
            uniq_on, cnt_on = np.unique(on_vals, return_counts=True)
            ord_on = np.argsort(cnt_on)[::-1]
            on_toks = []
            for idx in ord_on[: max_set * 2]:
                tok = int(uniq_on[idx])
                mv = (iv == tok) & valid_mask
                if int(mv.sum()) >= 3 and float(mask_2d[mv].mean()) >= 0.85:
                    on_toks.append(tok)
                    if len(on_toks) >= max_set:
                        break
            if on_toks:
                pred_m = np.isin(iv, on_toks) & valid_mask
                if float((pred_m == mask_2d).mean()) >= 0.90:
                    return in_set_expr(st.name, on_toks, use_str=use_str, decode_token=decode_token, encode_token=encode_token), pred_m
            return None
    if st.kind == "real":
        # 1D threshold sweep on sorted quantiles
        vals = sym.ravel()
        m_f = mask_2d.ravel()
        qs = np.quantile(vals, np.linspace(0.05, 0.95, 37))
        best: tuple[float, Any, np.ndarray] | None = None
        for th in np.unique(qs):
            m_gt = sym > th
            a_gt = float((m_gt == mask_2d).mean())
            a_lt = 1.0 - a_gt
            if a_gt >= 0.90 and (best is None or a_gt > best[0]):
                best = (a_gt, [">", st.name, round_clean(float(th))], m_gt)
            if a_lt >= 0.90 and (best is None or a_lt > best[0]):
                best = (a_lt, ["<", st.name, round_clean(float(th))], ~m_gt)
        if best is not None:
            return best[1], best[2]
    return None


def _score_expr_on_delta(
    state: DecompileState,
    x_tr: torch.Tensor,
    expr: Any,
    kind: str,
    domain: int | None,
    delta_tr: np.ndarray,
    M_sqrt: np.ndarray,
    cfg: DecompileConfig,
    *,
    feat_mode: str = "auto",
    is_pos: bool = False,
    env_tr: dict[str, shrdlu.StreamVal] | None = None,
    sv_cache: dict[str, Any] | None = None,
) -> float:
    """Fast train-split internal CV R^2_{M_down} score for ranking proposals within a candidate."""
    if sv_cache is not None:
        ekey = shrdlu.format_expr(expr, width=10_000)
        if ekey not in sv_cache:
            sv_cache[ekey] = state.eval_stream_for_batch(expr, x_tr, env=env_tr)
        sv = sv_cache[ekey]
    else:
        sv = state.eval_stream_for_batch(expr, x_tr, env=env_tr)
    if sv is None:
        return -1.0
    sym = sv.data.detach().cpu().numpy().astype(np.float64)
    isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
    B_tr, Tq, d = delta_tr.shape
    if Tq == 1 and sym.shape[1] > 1:
        sym = sym[:, -1:]
        if isn is not None:
            isn = isn[:, -1:]
    if sym.shape[:2] != (B_tr, Tq):
        return -1.0
    use_split = B_tr >= 2
    half = B_tr // 2 if use_split else B_tr
    feats, _, _ = features_from_sym(
        sym, kind, domain if domain is not None else sv.domain, isn,
        max_one_hot=cfg.max_discrete_table, max_features=cfg.max_bridge_features,
        feat_mode=feat_mode, embed_table=state.orig.embed, is_pos=is_pos,
        fit_slice=(half if use_split else None),
    )
    X0 = (feats[:half] if use_split else feats).reshape(-1, feats.shape[-1])
    X1 = (feats[half:] if use_split else feats).reshape(-1, feats.shape[-1])
    Y0 = (delta_tr[:half] if use_split else delta_tr).reshape(-1, d)
    Y1 = (delta_tr[half:] if use_split else delta_tr).reshape(-1, d)
    W, b = fit_linear_map(X0, Y0)
    return r2_multi(Y1, X1 @ W + b, M_sqrt)


def lift_bgdn_candidate(
    state: DecompileState,
    run: interp.Run,
    cand: CircuitCandidate,
    x_tr: torch.Tensor,
    M_sqrt: np.ndarray,
    *,
    cfg: DecompileConfig,
) -> list[LiftProposal]:
    """Derive symbolic `shrdlu v4` proposals for a `bGDN` circuit directly from conv & DeltaNet physics."""
    lst = state.remainder
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    vs = int(x_tr.shape[0])
    T = int(x_tr.shape[1])
    use_str = bool(state.tokenizer and state.decode_token is not None)
    _tlit = lambda tid: tok_lit(tid, use_str=use_str, decode_token=state.decode_token, encode_token=state.encode_token)

    delta_tr, _ = _cand_delta_tr(lst, run, cand, vs)
    if float(np.var(delta_tr)) < 1e-10:
        return []
    if only_last_active(lst, cand.layer) and delta_tr.shape[1] > 1:
        delta_tr = delta_tr[:, -1:]
    Tq = delta_tr.shape[1]
    hs = cand.heads
    if not hs:
        return []

    alpha_all = tensor_to_np(l_run["alpha"][:vs], np.float64)    # [B, T, H]
    beta_all = tensor_to_np(l_run["beta"][:vs], np.float64)      # [B, T, H]
    k_all = tensor_to_np(l_run["k"][:vs], np.float64)            # [B, T, H, D]
    o_all = tensor_to_np(l_run["o"][:vs], np.float64)            # [B, T, H, D]
    out_raw_all = tensor_to_np(l_run["out_raw"][:vs], np.float64) if "out_raw" in l_run else None

    proposals: list[LiftProposal] = []
    seen_exprs: set[str] = set()

    def _propose(
        expr: Any,
        kind: str,
        domain: int | None = None,
        *,
        is_pos: bool = False,
        is_pos_clock: bool = False,
        notes: str = "",
        prefer_prenorm: bool = False,
        feat_mode: str = "auto",
    ) -> None:
        key = shrdlu.format_expr(expr, width=10_000) + f"|{feat_mode}"
        if key in seen_exprs:
            return
        seen_exprs.add(key)
        proposals.append(LiftProposal(
            expr=expr,
            kind=kind,
            domain=domain,
            is_pos=is_pos,
            is_pos_clock=is_pos_clock,
            notes=notes,
            prefer_prenorm=prefer_prenorm,
            feat_mode=feat_mode,
        ))

    # --- Compute true DeltaNet effective recurrence across ALL cand's heads (anti-FM3!) ---
    h0 = hs[0]
    a_h = alpha_all[:, :, h0]
    b_h = beta_all[:, :, h0]
    k_h = k_all[:, :, h0, :]  # [B, T, D]
    k_dot = np.sum(k_h[:, 1:] * k_h[:, :-1], axis=-1) if T >= 2 else np.ones((vs, 1))
    k_const = float(np.median(k_dot))
    rho_arr = a_h[:, 1:] * (1.0 - b_h[:, 1:] * (k_dot ** 2)) if T >= 2 else a_h
    rho_eff = float(np.median(rho_arr))
    alpha_med = float(np.median(a_h))
    beta_med = float(np.median(b_h))
    beta_q90 = float(np.quantile(b_h, 0.90))
    if len(hs) >= 2:
        # Aggregate regime indicators across all heads in cross-head circuit
        rho_list = []
        for hi in hs:
            ai, bi = alpha_all[:, :, hi], beta_all[:, :, hi]
            ki = k_all[:, :, hi, :]
            kdi = np.sum(ki[:, 1:] * ki[:, :-1], axis=-1) if T >= 2 else np.ones((vs, 1))
            rho_i = float(np.median(ai[:, 1:] * (1.0 - bi[:, 1:] * (kdi ** 2)))) if T >= 2 else float(np.median(ai))
            rho_list.append(rho_i)
            alpha_med = max(alpha_med, float(np.median(ai)))
            beta_q90 = max(beta_q90, float(np.quantile(bi, 0.90)))
        rho_eff = max(rho_list, key=lambda r: abs(r))

    # Collect candidate parent streams from read_streams + fallback to input stream
    cand_parents: list[Stream] = [
        state.ledger[nm] for nm in cand.read_streams if nm in state.ledger and nm != "one"
    ]
    base_in_nm = "in" if "in" in state.ledger else ("x" if "x" in state.ledger else None)
    if base_in_nm and all(st.name != base_in_nm for st in cand_parents):
        cand_parents.append(state.ledger[base_in_nm])

    # Check W_g gating on cand's OV channels (pre-gate vs post-gate separation!)
    r_attn = run.resid.get(f"L{cand.layer} attn")
    gate_pred_expr: Any | None = None
    if r_attn is not None and len(cand.ov_channels) >= 1:
        r_np = tensor_to_np(r_attn[:vs], np.float64)
        rho_r = np.sqrt(np.mean(r_np * r_np, axis=-1, keepdims=True) + asm.EPS)
        nr_a = r_np / rho_r
        g_sigs = []
        for hi, ci in cand.ov_channels:
            g_lin = nr_a @ ly.ov[hi, ci, 0].astype(np.float64)
            g_sigs.append(1.0 / (1.0 + np.exp(-np.clip(g_lin, -30.0, 30.0))))
        g_mean = np.mean(g_sigs, axis=0)  # [B, Tq]
        if float(np.std(g_mean)) >= 0.15 and float((g_mean > 0.75).mean() + (g_mean < 0.25).mean()) >= 0.75:
            g_mask = g_mean > 0.5
            for st_g in cand_parents:
                if Tq == T:
                    gp = _derive_binary_pred_on_stream(
                        g_mask, st_g, vs, use_str=use_str,
                        decode_token=state.decode_token, encode_token=state.encode_token,
                        max_set=cfg.max_set_tokens,
                    )
                    if gp is not None:
                        gate_pred_expr = gp[0]
                        break

    # --- 1. NoPE Positional Clocks & Prefix Clocks (`not pos_embed`) ---
    if not lst.pos_embed and T > 1:
        tot_v = float(np.var(delta_tr))
        pos_mean = delta_tr.mean(axis=0, keepdims=True)
        pos_r2 = float(np.var(pos_mean) / max(tot_v, 1e-12))
        if pos_r2 >= 0.80 and Tq == T:
            # Check nearest-centroid position distinguishability -> `(step-index)` via O(vs*T^2) GEMM (avoids [vs,T,T,d] OOM!)
            centroids = pos_mean[0]  # [T, d]
            c_norm2 = np.sum(centroids * centroids, axis=-1)  # [T]
            scores_pos = (2.0 * (delta_tr.reshape(-1, lst.d) @ centroids.T) - c_norm2[None, :]).reshape(vs, T, T)
            pos_acc = float((np.argmax(scores_pos, axis=-1) == np.arange(T)[None, :]).mean())
            if pos_acc >= 0.85:
                _propose(["step-index"], "int", T, is_pos=True, is_pos_clock=True, notes=f"bgdn NoPE step-index (acc={pos_acc:.2f})", feat_mode="clock")
                if T <= 10:
                    _propose(["step-index"], "int", T, is_pos=True, is_pos_clock=True, notes=f"bgdn NoPE step-index-oh (acc={pos_acc:.2f})", feat_mode="onehot")
            if rho_eff < -0.50:
                _propose(["=", ["%", ["step-index"], 2], 0], "bool", 2, is_pos=True, notes="bgdn alternating parity clock")
            for k_c in (1, 2, 3):
                if k_c < T:
                    _propose(["min", ["step-index"], k_c], "int", k_c + 1, is_pos=True, notes=f"bgdn conv prefix clock min(step,{k_c})")
            if 0.05 < rho_eff < 0.99:
                _propose(["scan~", round_clean(rho_eff), 1.0], "real", is_pos=True, notes=f"bgdn pos decay({rho_eff:.2f})")

    # --- 2. Joint `q_conv` / `k_conv` / `v_conv` / `B_h` Local Window Physics ---
    # Inspect ALL THREE convs across cand's heads (fixes the `v_conv`-only blind spot!)
    active_lags_all: set[int] = set()
    diff_pairs_all: set[tuple[int, int]] = set()
    sum_pairs_all: set[tuple[int, int]] = set()
    q_diff_pairs: set[tuple[int, int]] = set()
    k_diff_pairs: set[tuple[int, int]] = set()
    v_multi_lags: set[int] = set()

    for hi in hs:
        for ci in range(ly.head_dim):
            if ly.q_conv is not None and float(np.abs(ly.q[hi, ci]).max()) > cfg.active_eps:
                ck, lags = classify_conv_taps(ly.q_conv[hi, ci], cfg.active_eps)
                active_lags_all.update(lags)
                if ck == "diff" and len(lags) == 2:
                    diff_pairs_all.add(lags)
                    q_diff_pairs.add(lags)
                elif ck == "sum" and len(lags) == 2:
                    sum_pairs_all.add(lags)
            if ly.k_conv is not None and float(np.abs(ly.k[hi, ci]).max()) > cfg.active_eps:
                ck, lags = classify_conv_taps(ly.k_conv[hi, ci], cfg.active_eps)
                active_lags_all.update(lags)
                if ck == "diff" and len(lags) == 2:
                    diff_pairs_all.add(lags)
                    k_diff_pairs.add(lags)
                elif ck == "sum" and len(lags) == 2:
                    sum_pairs_all.add(lags)
        for hi_o, ci_o in cand.ov_channels:
            if hi_o != hi or ly.v_conv is None:
                continue
            ck, lags = classify_conv_taps(ly.v_conv[hi_o, ci_o], cfg.active_eps)
            active_lags_all.update(lags)
            if ck == "diff" and len(lags) == 2:
                diff_pairs_all.add(lags)
            elif ck == "sum" and len(lags) == 2:
                sum_pairs_all.add(lags)
            elif ck == "multi":
                v_multi_lags.update(lags)

    is_stateless = abs(rho_eff) < 0.15 or alpha_med < 0.15

    # 2a. Lagged shifts `(prev s k)` and gated `(if pred (prev s k) default)`
    for st in cand_parents:
        if st.sym.ndim != 2:
            continue
        for lag in sorted(active_lags_all):
            if 0 < lag < T:
                ex_p: Any = ["prev", st.name, lag]
                _propose(ex_p, st.kind, st.domain, notes=f"bgdn conv prev(lag={lag})")
                if gate_pred_expr is not None:
                    def_v: Any = 0.0 if st.kind == "real" else (False if st.kind == "bool" else 0)
                    _propose(["if", gate_pred_expr, ex_p, def_v], st.kind, st.domain, notes=f"bgdn W_g-gated prev(lag={lag})")
                    if st.kind == "int":
                        _propose(["if", gate_pred_expr, ex_p, "'none"], "int", st.domain, notes=f"bgdn W_g-gated prev(lag={lag}, none)")

    # 2b. 2-tap differences, one-sided SiLU hinges, & 2-tap smoothing sums across q/k/v convs
    for st in cand_parents:
        if st.kind != "real" or st.sym.ndim != 2:
            continue
        for l1, l2 in sorted(diff_pairs_all):
            if l2 >= T:
                continue
            e1: Any = st.name if l1 == 0 else ["prev", st.name, l1]
            e2: Any = ["prev", st.name, l2]
            _propose(["-", e1, e2], "real", notes=f"bgdn conv diff({l1},{l2})")
            _propose(["-", e1, e2], "real", notes=f"bgdn conv diff-curve({l1},{l2})", feat_mode="curve")
            _propose(["max", 0.0, ["-", e1, e2]], "real", notes=f"bgdn conv hinge+({l1},{l2})")
            _propose(["max", 0.0, ["-", e2, e1]], "real", notes=f"bgdn conv hinge-({l1},{l2})")
            _propose(["<", e1, e2], "bool", 2, notes=f"bgdn conv cmp<({l1},{l2})")
            _propose([">", e1, e2], "bool", 2, notes=f"bgdn conv cmp>({l1},{l2})")
            # Guarded causal boundary (`t < l2` -> `#f`) for `readout="all"` or `step-index` consistency
            if l2 >= 1:
                _propose(
                    ["if", ["<", ["step-index"], l2], False, ["<", e1, e2]],
                    "bool", 2, notes=f"bgdn conv guarded cmp<({l1},{l2})",
                )
                _propose(
                    ["if", ["<", ["step-index"], l2], False, [">", e1, e2]],
                    "bool", 2, notes=f"bgdn conv guarded cmp>({l1},{l2})",
                )
        for l1, l2 in sorted(sum_pairs_all):
            if l2 >= T:
                continue
            e1 = st.name if l1 == 0 else ["prev", st.name, l1]
            e2 = ["prev", st.name, l2]
            _propose(["+", e1, e2], "real", notes=f"bgdn conv sum({l1},{l2})")
            _propose(["+", e1, e2], "real", notes=f"bgdn conv sum-curve({l1},{l2})", feat_mode="curve")
            if l1 == 0 and l2 == 1 and len(cand.ov_channels) >= 2:
                _propose(["window", 2, st.name], "vec", 2, notes="bgdn 2-tap linear window basis")

    # 2c. Bilinear `q_t · k_{t-s}` and DeltaNet Householder `k_t · k_{t-1}` sign-product XOR comparators
    # (pure 1-channel bGDN recurrence physics: `S_t = alpha S_{t-1}(I - beta k_t k_t^T) + beta v_t k_t^T`)
    if q_diff_pairs or k_diff_pairs:
        for st in cand_parents:
            if st.kind != "real" or st.sym.ndim != 2:
                continue
            for (ql1, ql2) in sorted(q_diff_pairs):
                if ql2 >= T:
                    continue
                qe1: Any = st.name if ql1 == 0 else ["prev", st.name, ql1]
                qe2: Any = ["prev", st.name, ql2]
                cmp_q = ["<", qe1, qe2]
                for (kl1, kl2) in sorted(k_diff_pairs):
                    # Direct readout `q_t · k_{t-s}` shifts `k_conv` lags by `s in {0, 1}`
                    for shift_k in (0, 1):
                        sk1, sk2 = kl1 + shift_k, kl2 + shift_k
                        if sk2 >= T or (ql1, ql2) == (sk1, sk2):
                            continue
                        ke1: Any = st.name if sk1 == 0 else ["prev", st.name, sk1]
                        ke2: Any = ["prev", st.name, sk2]
                        cmp_k = ["<", ke1, ke2]
                        _propose(["<>", cmp_q, cmp_k], "bool", 2, notes=f"bgdn bilinear q_t*k_{{t-{shift_k}}} XOR ({ql1},{ql2})x({sk1},{sk2})")
            # Householder delta-rule reflection `k_t · k_{t-1}` compares `k_conv` at `t` vs `t-1`
            for (kl1, kl2) in sorted(k_diff_pairs):
                if kl2 + 1 >= T:
                    continue
                ke1_0: Any = st.name if kl1 == 0 else ["prev", st.name, kl1]
                ke2_0: Any = ["prev", st.name, kl2]
                ke1_1: Any = ["prev", st.name, kl1 + 1]
                ke2_1: Any = ["prev", st.name, kl2 + 1]
                _propose(
                    ["<>", ["<", ke1_0, ke2_0], ["<", ke1_1, ke2_1]],
                    "bool", 2,
                    notes=f"bgdn delta-rule k_t*k_{{t-1}} XOR ({kl1},{kl2})x({kl1+1},{kl2+1})",
                )

    # 2d. Multi-channel linear window contrast basis (`(window K x)`) (`2nd_argmax/h3_n4`!)
    if len(cand.ov_channels) >= 2 and (len(v_multi_lags) >= 3 or len(active_lags_all) >= 3):
        max_lag = max(v_multi_lags | active_lags_all)
        K_win = min(T, max_lag + 1)
        if 2 <= K_win <= min(ly.v_conv.shape[-1] if ly.v_conv is not None else 4, 4):
            for st in cand_parents:
                if st.kind == "real" and st.sym.ndim == 2:
                    _propose(["window", K_win, st.name], "vec", K_win, notes=f"bgdn {K_win}-tap linear window basis")

    # 2e. Discrete conv n-gram detector `(ngram? (vec ...) in)` (both small-vocab & LM scale!)
    if is_stateless and len(active_lags_all) >= 2 and "in" in state.ledger and Tq == T:
        in_st = state.ledger["in"]
        iv = np.rint(in_st.sym[:vs]).astype(np.int64)
        # Project delta_tr onto its top principal direction to find peak firing bigrams/trigrams
        flat_d = delta_tr.reshape(-1, lst.d)
        flat_c = flat_d - flat_d.mean(axis=0, keepdims=True)
        try:
            _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
            pc1 = (flat_c @ Vt[0]).reshape(vs, T)
        except np.linalg.LinAlgError:
            pc1 = None
        if pc1 is not None and float(np.std(pc1)) > 1e-6:
            max_l = min(2, max(active_lags_all))
            for sgn in (1.0, -1.0):
                z = sgn * pc1
                thr = float(np.quantile(z, 0.96))
                hi = np.argwhere(z >= thr)
                if hi.shape[0] < 3:
                    continue
                # Extract most frequent `(x_{t-1}, x_t)` bigram at high-firing sites
                bigrams: dict[tuple[int, int], int] = {}
                for bi, ti in hi.tolist():
                    if ti >= 1:
                        bg = (int(iv[bi, ti - 1]), int(iv[bi, ti]))
                        bigrams[bg] = bigrams.get(bg, 0) + 1
                if bigrams:
                    top_bg, cnt_bg = max(bigrams.items(), key=lambda kv: kv[1])
                    if cnt_bg >= 3 and cnt_bg >= 0.45 * hi.shape[0]:
                        ex_ng = ["ngram?", ["vec", _tlit(top_bg[0]), _tlit(top_bg[1])], "in"]
                        _propose(ex_ng, "bool", 2, notes=f"bgdn conv bigram {top_bg}")
                if max_l >= 2:
                    trigrams: dict[tuple[int, int, int], int] = {}
                    for bi, ti in hi.tolist():
                        if ti >= 2:
                            tg = (int(iv[bi, ti - 2]), int(iv[bi, ti - 1]), int(iv[bi, ti]))
                            trigrams[tg] = trigrams.get(tg, 0) + 1
                    if trigrams:
                        top_tg, cnt_tg = max(trigrams.items(), key=lambda kv: kv[1])
                        if cnt_tg >= 3 and cnt_tg >= 0.45 * hi.shape[0]:
                            ex_tg = ["ngram?", ["vec", _tlit(top_tg[0]), _tlit(top_tg[1]), _tlit(top_tg[2])], "in"]
                            _propose(ex_tg, "bool", 2, notes=f"bgdn conv trigram {top_tg}")

    # --- 3. Negative-Eigenvalue Recurrence (`β > 1.25` & `α > 0.50`) ---
    if beta_q90 > 1.25 and alpha_med > 0.50:
        # 3a. Continuous alternating-sign Householder scan `(scan -1 x)`!
        #     Directly derives `2nd_argmax/{h6,h32}_n2` (`S_1 = -S_0 + 2 x_1 = 2(x_1 - x_0)`)!
        for st in cand_parents:
            if st.kind == "real" and st.sym.ndim == 2:
                _propose(["scan", -1, st.name], "real", notes=f"bgdn Householder alternating scan (beta={beta_med:.2f})")
                _propose([">", ["scan", -1, st.name], 0.0], "bool", 2, notes=f"bgdn output_norm sign(scan -1) (beta={beta_med:.2f})")
                _propose(["<", ["scan", -1, st.name], 0.0], "bool", 2, notes=f"bgdn output_norm sign(-scan -1) (beta={beta_med:.2f})")

        # 3b. Discrete operator spectral analysis: `T_g = E_{x=g}[alpha * (I - beta k k^T)]`
        D = ly.head_dim
        eye_D = np.eye(D, dtype=np.float64)
        for st in cand_parents:
            if st.kind != "int" or st.domain is None or not (2 <= st.domain <= 8) or st.sym.ndim != 2:
                continue
            G = int(st.domain)
            si = np.clip(np.rint(st.sym[:vs]).astype(np.int64), 0, G - 1)
            Ts: list[np.ndarray] = []
            seen_g: list[int] = []
            for g in range(G):
                mg = si == g
                if int(mg.sum()) >= 4:
                    kg = k_h[mg]
                    ag = a_h[mg]
                    bg = b_h[mg]
                    kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / float(kg.shape[0])
                    Ts.append(float(ag.mean()) * eye_D - kkT)
                    seen_g.append(g)
                else:
                    Ts.append(eye_D.copy())
            if len(seen_g) < 2:
                continue
            orth_err = max(float(np.linalg.norm(Ts[g].T @ Ts[g] - eye_D) / math.sqrt(D)) for g in seen_g)
            if orth_err < 0.30:
                # Determinant sign homomorphism -> `(prefix-parity ...)`
                odd_gens = [g for g in seen_g if float(np.linalg.det(Ts[g])) < 0.0]
                if 0 < len(odd_gens) < len(seen_g):
                    pred_odd = in_set_expr(st.name, odd_gens)
                    _propose(["prefix-parity", pred_odd], "bool", 2, notes=f"bgdn det(T_g)<0 parity (orth={orth_err:.2f})")
                # Check cyclic / non-Abelian group closure via matrix multiplication directly
                max_comm = max(
                    float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
                    for ii, i in enumerate(seen_g) for j in seen_g[ii + 1 :]
                )
                if max_comm <= 0.15:
                    _propose(["scan-group", ["mod+", G], st.name], "int", G, notes=f"bgdn Abelian group mod+{G}")
                else:
                    if G == 6:
                        _propose(["scan-group", "s3-mul", st.name], "int", 6, notes="bgdn non-Abelian S3 operator")
                    elif G == 8:
                        _propose(["scan-group", "d4-mul", st.name], "int", 8, notes="bgdn non-Abelian D4 operator")

    # --- 4. Recurrent Scans: Resets, Latches, Salience Extrema, Signed/Unsigned Sums, EMAs ---
    if alpha_med > 0.12 or float(np.max(a_h)) > 0.50:
        # 4a. Reset-gated `since` & hard `latch` (where `alpha_t` drops sharply on trigger tokens!)
        a_min, a_max = float(np.quantile(a_h, 0.05)), float(np.quantile(a_h, 0.95))
        if a_max - a_min >= 0.45:
            reset_mask = a_h < 0.5 * (a_min + a_max)
            for st in cand_parents:
                rp = _derive_binary_pred_on_stream(
                    reset_mask, st, vs, use_str=use_str,
                    decode_token=state.decode_token, encode_token=state.encode_token,
                    max_set=cfg.max_set_tokens,
                )
                if rp is not None:
                    pred_r, _ = rp
                    _propose(["since", pred_r], "int", T + 1, notes="bgdn alpha-reset since")
                    _propose(["since", pred_r], "int", T + 1, notes="bgdn alpha-reset since-curve", feat_mode="curve")
                    for st_v in cand_parents:
                        if st_v.sym.ndim == 2:
                            def_l: Any = "'none" if st_v.kind == "int" else (0.0 if st_v.kind == "real" else False)
                            _propose(["latch", pred_r, st_v.name, def_l], st_v.kind, st_v.domain, notes="bgdn alpha-reset latch")

        # 4b. Beta-gated writes (`beta_t` spikes on write tokens while `alpha_t ≈ 1`)
        b_min, b_max = float(np.quantile(b_h, 0.05)), float(np.quantile(b_h, 0.95))
        if alpha_med >= 0.75 and (b_max - b_min) >= 0.40:
            write_mask = b_h > 0.5 * (b_min + b_max)
            for st in cand_parents:
                wp = _derive_binary_pred_on_stream(
                    write_mask, st, vs, use_str=use_str,
                    decode_token=state.decode_token, encode_token=state.encode_token,
                    max_set=cfg.max_set_tokens,
                )
                if wp is not None:
                    pred_w, _ = wp
                    _propose(["prefix-any?", pred_w], "bool", 2, notes="bgdn beta-gated prefix-any?")
                    _propose(["prefix-count", pred_w], "int", T + 1, notes="bgdn beta-gated prefix-count", feat_mode="scalar")
                    for st_v in cand_parents:
                        if st_v.sym.ndim == 2:
                            def_l = "'none" if st_v.kind == "int" else (0.0 if st_v.kind == "real" else False)
                            _propose(["latch", pred_w, st_v.name, def_l], st_v.kind, st_v.domain, notes="bgdn beta-gated latch")

        # 4c. Continuous salience-gated extrema (`running_max` / `latch~`)
        for st in cand_parents:
            if st.kind == "real" and st.sym.ndim == 2:
                xv = st.sym[:vs]
                cb = corr_1d(b_h, xv)
                ca = corr_1d(a_h, xv)
                if max(abs(cb), abs(ca)) >= 0.45:
                    if cb > 0 or ca < 0:
                        if lst.arch == "hybrid":
                            _propose(["max-of", st.name], "real", notes=f"bgdn salience max-of (corr={cb:+.2f})")
                        _propose(["latch~", ["<~", 0.0, st.name], st.name], "real", notes="bgdn salience latch~")
                    else:
                        if lst.arch == "hybrid":
                            _propose(["-", ["max-of", ["-", st.name]]], "real", notes=f"bgdn salience min-of (corr={cb:+.2f})")
                        _propose(["latch~", ["<~", st.name, 0.0], st.name], "real", notes="bgdn salience min-latch~")

        # 4d. High-retention effective-decay scans (`rho_eff >= 0.75` or `alpha_med >= 0.85`):
        #     Per-channel `prefix-any?`, signed `+1/-1` balance sums (`dyck`/`bracket_match`/`dyck2`!),
        #     unsigned `prefix-count`, `hist`, and continuous `prefix-sum` / `mean`!
        if rho_eff >= 0.75 or alpha_med >= 0.85:
            for st in cand_parents:
                if st.kind == "real" and st.sym.ndim == 2:
                    _propose(["prefix-sum", st.name], "real", notes=f"bgdn prefix-sum (rho={rho_eff:.2f})")
                    if lst.arch != "bgdn":
                        _propose(["mean", st.name], "real", notes="bgdn causal mean")
                elif st.kind == "bool" and st.sym.ndim == 2:
                    _propose(["prefix-any?", st.name], "bool", 2, notes="bgdn prefix-any?(bool)")
                    _propose(["prefix-count", st.name], "int", T + 1, notes="bgdn prefix-count(bool)", feat_mode="scalar")
                    _propose(["prefix-sum", ["if", st.name, 1, -1]], "int", None, notes="bgdn signed balance(bool)")
                elif st.kind == "int" and st.domain is not None and 2 <= st.domain <= cfg.max_discrete_table and st.sym.ndim == 2:
                    V_d = int(st.domain)
                    # Derive per-token v-write signs directly from `W_v @ E_s` (weight-driven, zero search!)
                    # Project each OV channel's `w_v` onto the per-token residual mean of `st`
                    iv = np.clip(np.rint(st.sym[:vs]).astype(np.int64), 0, V_d - 1)
                    st_d = st.delta[:vs].astype(np.float64)  # [B, T, d]
                    tok_means = np.zeros((V_d, lst.d), dtype=np.float64)
                    tok_seen = np.zeros(V_d, dtype=bool)
                    for v in range(V_d):
                        mv = iv == v
                        if int(mv.sum()) >= 3:
                            tok_means[v] = st_d[mv].mean(axis=0)
                            tok_seen[v] = True
                    # Check signed `+1 / -1` split and single-token spikes from `w_v · tok_means`
                    for hi_o, ci_o in cand.ov_channels[:4]:
                        w_v = ly.ov[hi_o, ci_o, 1].astype(np.float64)
                        vc_sum = float(ly.v_conv[hi_o, ci_o].sum()) if ly.v_conv is not None else 1.0
                        scores_v = (tok_means @ w_v) * (1.0 if vc_sum >= 0 else -1.0)
                        if not tok_seen.any():
                            continue
                        seen_idx = np.flatnonzero(tok_seen)
                        sv_seen = scores_v[seen_idx]
                        pos_t = [int(v) for v in seen_idx if scores_v[v] > 0.15 * float(np.max(np.abs(sv_seen)) + 1e-8)]
                        neg_t = [int(v) for v in seen_idx if scores_v[v] < -0.15 * float(np.max(np.abs(sv_seen)) + 1e-8)]
                        # Signed +1/-1 balance scan (directly derives Dyck / bracket_match / Dyck2 depth!)
                        if pos_t and neg_t and (len(pos_t) + len(neg_t)) >= len(seen_idx) - 1:
                            p_pos = in_set_expr(st.name, pos_t)
                            _propose(
                                ["prefix-sum", ["if", p_pos, 1, -1]],
                                "int", None, notes=f"bgdn weight-derived signed balance ({pos_t} vs {neg_t})",
                            )
                            _propose(
                                ["prefix-sum", ["if", p_pos, 1, -1]],
                                "int", None, notes=f"bgdn weight-derived signed balance-curve ({pos_t} vs {neg_t})",
                                feat_mode="curve",
                            )
                            _propose(
                                ["prefix-count", p_pos],
                                "int", T + 1, notes=f"bgdn weight-derived prefix-count ({pos_t})", feat_mode="scalar",
                            )
                            _propose(
                                ["prefix-count", p_pos],
                                "int", T + 1, notes=f"bgdn weight-derived prefix-count-curve ({pos_t})", feat_mode="curve",
                            )
                        # Single-token / small-subset presence (`prefix-any?` via `output_norm`!)
                        top_v = int(seen_idx[int(np.argmax(np.abs(sv_seen)))])
                        _propose(["prefix-any?", ["=", st.name, top_v]], "bool", 2, notes=f"bgdn output_norm prefix-any?({top_v})")
                        _propose(["prefix-count", ["=", st.name, top_v]], "int", T + 1, notes=f"bgdn prefix-count({top_v})", feat_mode="scalar")
                        _propose(["prefix-count", ["=", st.name, top_v]], "int", T + 1, notes=f"bgdn prefix-count-curve({top_v})", feat_mode="curve")
                    # Also check per-token `prefix-any?` from channel activation peaks (covers `beta`-gated single-token channels!)
                    if len(cand.ov_channels) == 1 and V_d <= 16:
                        hi_o, ci_o = cand.ov_channels[0]
                        oc = o_all[:, :, hi_o, ci_o]
                        # Which token's `prefix-any?` correlates best with `oc`?
                        best_pa: tuple[float, int] | None = None
                        for v in range(V_d):
                            pa_v = np.maximum.accumulate((iv == v).astype(np.float64), axis=1)
                            if oc.shape[1] == 1 and pa_v.shape[1] > 1:
                                pa_v = pa_v[:, -1:]
                            cc = abs(corr_1d(oc, pa_v))
                            if cc >= 0.75 and (best_pa is None or cc > best_pa[0]):
                                best_pa = (cc, v)
                        if best_pa is not None:
                            _propose(["prefix-any?", ["=", st.name, best_pa[1]]], "bool", 2, notes=f"bgdn channel prefix-any?({best_pa[1]}, r={best_pa[0]:.2f})")
                            _propose(["prefix-count", ["=", st.name, best_pa[1]]], "int", T + 1, notes=f"bgdn channel prefix-count({best_pa[1]})", feat_mode="scalar")
                    # Negative-eigenvalue trajectory flip detection (`b_max >= 1.5`, works even with multi-tap `k_conv`!)
                    if b_max >= 1.50 and V_d <= 8 and Tq == T:
                        # Project delta onto its PC1 and check which token flips sign between t-1 and t
                        flat_d = delta_tr.reshape(-1, lst.d)
                        flat_c = flat_d - flat_d.mean(axis=0, keepdims=True)
                        if float(np.sum(flat_c * flat_c)) > 1e-10:
                            _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
                            pc = (delta_tr - delta_tr.mean(axis=(0, 1), keepdims=True)) @ Vt[0]  # [B, T]
                            flips = (pc[:, 1:] * pc[:, :-1]) < 0
                            flip_toks = [v for v in range(V_d) if int((iv[:, 1:] == v).sum()) >= 5 and float(flips[iv[:, 1:] == v].mean()) >= 0.65]
                            if flip_toks and len(flip_toks) < V_d:
                                _propose(["prefix-parity", in_set_expr(st.name, flip_toks)], "bool", 2, notes=f"bgdn trajectory flip parity({flip_toks})")
                            elif V_d == 2:
                                _propose(["prefix-parity", ["=", st.name, 1]], "bool", 2, notes="bgdn neg-eig binary parity(1)")
                                _propose(["prefix-parity", ["=", st.name, 0]], "bool", 2, notes="bgdn neg-eig binary parity(0)")
                    # Multi-channel vector histogram / distinct-set indicator vector
                    if len(cand.ov_channels) >= 2 and V_d <= 16:
                        if lst.arch != "bgdn":
                            _propose(["hist", st.name], "vec", V_d, notes="bgdn causal hist")
                        _propose(["prefix-sum", ["one-hot", st.name, V_d]], "vec", V_d, notes="bgdn causal prefix-sum one-hot")
                        _propose(
                            ["vec-of", ["i", V_d], ["if", ["prefix-any?", ["=", st.name, "i"]], 1.0, 0.0]],
                            "vec", V_d, notes="bgdn seen-token indicator vec",
                        )

        # 4e. Moderate effective-decay EMAs & decayed indicator scans (`0.12 <= rho_eff < 0.94`)
        if 0.12 <= rho_eff < 0.94:
            dec_r = round_clean(rho_eff, 3)
            for st in cand_parents:
                if st.kind == "real" and st.sym.ndim == 2:
                    _propose(["ema", dec_r, st.name], "real", notes=f"bgdn ema({dec_r})")
                    _propose(["scan~", dec_r, st.name], "real", notes=f"bgdn scan~({dec_r})")
                elif st.kind == "bool" and st.sym.ndim == 2:
                    _propose(["ema", dec_r, ["if", st.name, 1.0, 0.0]], "real", notes=f"bgdn bool ema({dec_r})")
                    _propose(["scan~", dec_r, ["if", st.name, 1.0, 0.0]], "real", notes=f"bgdn bool scan~({dec_r})")
                elif st.kind == "int" and st.domain is not None and 2 <= st.domain <= 16:
                    if len(cand.ov_channels) >= 2:
                        _propose(["ema", dec_r, ["one-hot", st.name, st.domain]], "vec", st.domain, notes=f"bgdn vec ema({dec_r})")
                    if st.domain <= 4:
                        for v in range(st.domain):
                            _propose(["scan~", dec_r, ["if", ["=", st.name, v], 1.0, 0.0]], "real", notes=f"bgdn decayed count({v}, rho={dec_r})")
                            _propose(["prefix-count", ["=", st.name, v]], "int", T + 1, notes=f"bgdn decayed prefix-count-curve({v})", feat_mode="curve")

        # 4f. Direct Linear State-Space Operator Fitting `S_t ≈ A_g S_{t-1} + b_g` (anti-FM2/FM3!)
        # Extracts counters/balances (`A_g ≈ I, rank-1 b_g`), parity flips (`det(A_g) < 0`), and
        # rotated/multi-head finite-group representations (`s3-mul`, `d4-mul`, `mod+ G`) directly
        # from the candidate's empirical state trajectory without assuming a single unrotated head!
        if Tq == T and T >= 3 and cand.ov_channels:
            S_src = out_raw_all if out_raw_all is not None else o_all
            S_ch = np.stack([S_src[:, :, hi_o, ci_o] for hi_o, ci_o in cand.ov_channels], axis=-1)  # [B, T, K]
            K_s = S_ch.shape[-1]
            # Project onto top principal state directions (rank <= 6) for fast, well-conditioned fitting
            S_flat = S_ch.reshape(-1, K_s)
            S_mu = S_flat.mean(axis=0, keepdims=True)
            S_c = S_flat - S_mu
            if float(np.sum(S_c * S_c)) > 1e-10:
                try:
                    _, s_sv, Vt_s = np.linalg.svd(S_c, full_matrices=False)
                    r_eff = max(1, min(6, int(np.sum(s_sv > 0.05 * float(s_sv[0])))))
                    Z = (S_c @ Vt_s[:r_eff].T).reshape(vs, T, r_eff)  # [B, T, r]
                except np.linalg.LinAlgError:
                    Z = None
                if Z is not None:
                    Z_prev = Z[:, :-1, :]  # [B, T-1, r]
                    Z_next = Z[:, 1:, :]   # [B, T-1, r]
                    r_d = Z.shape[-1]
                    eye_r = np.eye(r_d, dtype=np.float64)
                    for st in cand_parents:
                        if st.kind != "int" or st.domain is None or not (2 <= st.domain <= 8) or st.sym.ndim != 2:
                            continue
                        V_d = int(st.domain)
                        iv_next = np.clip(np.rint(st.sym[:vs, 1:]).astype(np.int64), 0, V_d - 1)
                        A_ops: dict[int, np.ndarray] = {}
                        b_ops: dict[int, np.ndarray] = {}
                        r2_ops: list[float] = []
                        for g in range(V_d):
                            mg = iv_next == g
                            if int(mg.sum()) < max(10, 2 * r_d + 2):
                                continue
                            Xg = Z_prev[mg]  # [N_g, r]
                            Yg = Z_next[mg]  # [N_g, r]
                            Wg, bg = fit_linear_map(Xg, Yg, ridge=1e-3)
                            A_g = Wg.T  # [r, r] such that y ≈ A_g x + b_g
                            pred_g = Xg @ Wg + bg
                            ss_t = float(np.sum((Yg - Yg.mean(axis=0, keepdims=True)) ** 2))
                            ss_r = float(np.sum((Yg - pred_g) ** 2))
                            if ss_t > 1e-10:
                                r2_ops.append(1.0 - ss_r / ss_t)
                            A_ops[g] = A_g
                            b_ops[g] = bg
                        if len(A_ops) < 2 or (r2_ops and float(np.mean(r2_ops)) < 0.70):
                            continue
                        seen_g = sorted(A_ops)
                        # Regime A: Additive counter / signed balance (`A_g ≈ I` and `b_g` rank-1)
                        id_err = float(np.mean([np.linalg.norm(A_ops[g] - eye_r) / math.sqrt(r_d) for g in seen_g]))
                        B_mat = np.stack([b_ops[g] for g in seen_g], axis=0)  # [G, r]
                        B_c = B_mat - B_mat.mean(axis=0, keepdims=True)
                        b_energy = float(np.sum(B_c * B_c))
                        if id_err <= 0.45 and b_energy > 1e-8:
                            _, sb_b, Vtb = np.linalg.svd(B_c, full_matrices=False)
                            if (float(sb_b[0]) ** 2) / b_energy >= 0.78:
                                proj_b = B_mat @ Vtb[0]
                                mx_b = float(np.max(np.abs(proj_b)))
                                pos_g = [g for g, pv in zip(seen_g, proj_b) if pv > 0.25 * mx_b]
                                neg_g = [g for g, pv in zip(seen_g, proj_b) if pv < -0.25 * mx_b]
                                if pos_g and neg_g:
                                    p_pos = in_set_expr(st.name, pos_g)
                                    if len(pos_g) + len(neg_g) == len(seen_g):
                                        ex_bal = ["prefix-sum", ["if", p_pos, 1, -1]]
                                    else:
                                        p_neg = in_set_expr(st.name, neg_g)
                                        ex_bal = ["prefix-sum", ["if", p_pos, 1, ["if", p_neg, -1, 0]]]
                                    _propose(ex_bal, "int", None, notes=f"bgdn ssm rank-1 balance({pos_g} vs {neg_g})")
                                    _propose(ex_bal, "int", None, notes=f"bgdn ssm rank-1 balance-curve({pos_g} vs {neg_g})", feat_mode="curve")

                        # Regime B: Orthogonal / finite-group / parity operator (`A_g^T A_g ≈ I`)
                        orth_err = float(np.mean([np.linalg.norm(A_ops[g].T @ A_ops[g] - eye_r) / math.sqrt(r_d) for g in seen_g]))
                        if orth_err <= 0.40:
                            odd_g = [g for g in seen_g if float(np.linalg.det(A_ops[g])) < 0.0]
                            if 0 < len(odd_g) < len(seen_g):
                                _propose(["prefix-parity", in_set_expr(st.name, odd_g)], "bool", 2, notes=f"bgdn ssm det(A_g)<0 parity({odd_g})")
                            if len(seen_g) == V_d:
                                max_comm = max(
                                    float(np.linalg.norm(A_ops[i] @ A_ops[j] - A_ops[j] @ A_ops[i]))
                                    for ii, i in enumerate(seen_g) for j in seen_g[ii + 1 :]
                                )
                                if max_comm <= 0.20:
                                    _propose(["scan-group", ["mod+", V_d], st.name], "int", V_d, notes=f"bgdn ssm Abelian mod+{V_d}")
                                elif V_d == 6:
                                    _propose(["scan-group", "s3-mul", st.name], "int", 6, notes="bgdn ssm non-Abelian S3")
                                elif V_d == 8:
                                    _propose(["scan-group", "d4-mul", st.name], "int", 8, notes="bgdn ssm non-Abelian D4")

    # --- 5. Associative Key-Value Dict (`dict-lookup` / `scan-dict` / `scan-dict~`) ---
    # Works on BOTH single-head AND cross-head merged `bGDN` dicts (`kv_overwrite`, `induction/h32`, LM recall!)
    if (k_const < 0.85 or len(hs) >= 2) and (alpha_med >= 0.50 or any(float(np.median(alpha_all[:, :, hi])) >= 0.50 for hi in hs)):
        # Determine dominant conv lags on k, q, v across cand's heads
        k_lags: set[int] = set()
        q_lags: set[int] = set()
        v_lags: set[int] = set()
        for hi in hs:
            for c_i in range(ly.head_dim):
                if ly.k_conv is not None and float(np.abs(ly.k[hi, c_i]).max()) > cfg.active_eps:
                    _, ls = classify_conv_taps(ly.k_conv[hi, c_i], cfg.active_eps)
                    k_lags.update(ls)
                if ly.q_conv is not None and float(np.abs(ly.q[hi, c_i]).max()) > cfg.active_eps:
                    _, ls = classify_conv_taps(ly.q_conv[hi, c_i], cfg.active_eps)
                    q_lags.update(ls)
        for hi_o, ci_o in cand.ov_channels:
            if ly.v_conv is not None:
                _, ls = classify_conv_taps(ly.v_conv[hi_o, ci_o], cfg.active_eps)
                v_lags.update(ls)
        k_lags = k_lags or {0}
        q_lags = q_lags or {0}
        v_lags = v_lags or {0}

        def _lag_ex(nm: str, lag: int) -> Any:
            return nm if lag == 0 else ["prev", nm, lag]

        for st_k in cand_parents:
            if st_k.kind != "int" or st_k.sym.ndim != 2:
                continue
            for kl in sorted(k_lags)[:2]:
                if kl >= T:
                    continue
                k_ex = _lag_ex(st_k.name, kl)
                for ql in sorted(q_lags)[:2]:
                    if ql >= T:
                        continue
                    q_ex = _lag_ex(st_k.name, ql)
                    for st_v in cand_parents:
                        if st_v.sym.ndim != 2:
                            continue
                        for vl in sorted(v_lags)[:2]:
                            if vl >= T:
                                continue
                            v_ex = _lag_ex(st_v.name, vl)
                            if st_v.kind == "int":
                                _propose(
                                    ["dict-lookup", k_ex, v_ex, q_ex, "'none"],
                                    "int", st_v.domain,
                                    notes=f"bgdn dict-lookup(k_lag={kl},v_lag={vl},q_lag={ql})",
                                )
                                # Check beta-gated or key-domain-split write guard (e.g. `kv_overwrite` `(if (< k K) k 'none)`)
                                if st_k.domain is not None and 4 <= st_k.domain <= 32:
                                    b_hi = beta_all[:, :, h0] > 0.5
                                    bp = _derive_binary_pred_on_stream(b_hi, st_k, vs, max_set=cfg.max_set_tokens)
                                    if bp is not None:
                                        k_g = ["if", bp[0], k_ex, "'none"]
                                        _propose(["dict-lookup", k_g, v_ex, q_ex, "'none"], "int", st_v.domain, notes="bgdn beta-guarded dict-lookup")
                                    # Check half-domain key/value partition when `k_lag > v_lag` and `v_lag >= 0`
                                    if kl > vl and st_k.name == st_v.name and st_k.domain % 2 == 0:
                                        half_v = st_k.domain // 2
                                        k_g2 = ["if", ["<", k_ex, half_v], k_ex, "'none"]
                                        _propose(["dict-lookup", k_g2, v_ex, q_ex, "'none"], "int", st_v.domain, notes=f"bgdn half-domain dict-lookup(K={half_v})")
                                        _propose(["-", ["dict-lookup", k_g2, v_ex, q_ex, "'none"], half_v], "int", half_v, notes=f"bgdn half-domain offset dict-lookup(K={half_v})")
                                        k_g3 = ["if", [">=", v_ex, half_v], k_ex, "'none"]
                                        _propose(["dict-lookup", k_g3, v_ex, q_ex, "'none"], "int", st_v.domain, notes=f"bgdn val-guarded dict-lookup(K={half_v})")
                            elif st_v.kind == "real":
                                _propose(["dict-lookup", k_ex, v_ex, q_ex, 0.0], "real", notes=f"bgdn real dict-lookup(k_lag={kl})")
            # Set-membership dict `(ref (scan-dict 1 k 1.0 'overwrite) q 0.0)`
            if st_k.domain is not None and 2 <= st_k.domain <= 16 and len(cand.ov_channels) >= 2:
                _propose(
                    ["vec-of", ["i", st_k.domain], ["ref", ["scan-dict", 1, st_k.name, 1.0, "'overwrite"], "i", 0.0]],
                    "vec", st_k.domain, notes="bgdn set-membership scan-dict vec",
                )

    # Rank proposals on train split using M_down-weighted CV R^2 and MDL tiebreaking (reusing `env_tr` + AST cache!)
    env_tr = slice_env(state.ledger_env, slice(0, vs)) if state.ledger_env else None
    sv_cache: dict[str, Any] = {}
    scored: list[tuple[float, LiftProposal]] = []
    for prop in proposals:
        r2_s = _score_expr_on_delta(
            state, x_tr, prop.expr, prop.kind, prop.domain, delta_tr, M_sqrt, cfg,
            feat_mode=prop.feat_mode, is_pos=prop.is_pos, env_tr=env_tr, sv_cache=sv_cache,
        )
        if r2_s >= 0.45:
            dom_pen = 0.0
            if prop.kind == "int" and prop.feat_mode not in ("scalar", "embed", "clock", "curve") and prop.domain is not None and prop.domain > 2:
                dom_pen = 0.008 * min(prop.domain - 2, 16)
            scored.append((r2_s - dom_pen, prop))
    scored.sort(key=lambda z: (-z[0], shrdlu.expr_dof(z[1].expr)))
    return [p for _, p in scored[:8]]
