"""Unified bTGA physics lifter: single- & cross-head bilinear score factoring, W_g separation, harmonic OV subspaces."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..etaoin import asm, interp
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
    r2_multi,
    round_clean,
    slice_env,
    tensor_to_np,
)


def _cand_btga_delta_tr(
    lst: asm.Listing,
    run: interp.Run,
    cand: CircuitCandidate,
    vs: int,
) -> tuple[np.ndarray, np.ndarray]:
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    D = ly.head_dim
    ov_t = tensor_to_np(l_run["ov"][:vs], np.float64)
    cols = [h * D + c for h, c in cand.ov_channels]
    if not cols:
        delta = np.zeros((ov_t.shape[0], ov_t.shape[1], lst.d), dtype=np.float64)
        act = np.zeros((ov_t.shape[0], ov_t.shape[1], 0), dtype=np.float64)
    else:
        act = ov_t[:, :, cols]
        W_o = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in cand.ov_channels], axis=0)
        delta = act @ W_o
    if cand.mlp_units:
        m_act = tensor_to_np(l_run["mlp"][:vs], np.float64)[:, :, cand.mlp_units]
        W_m = np.stack([ly.mlp[m, 2].astype(np.float64) for m in cand.mlp_units], axis=0)
        delta = delta + (m_act @ W_m)
    return delta, act


def _row_center(S: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
    mu = np.where(valid_mask, S, 0.0).sum(axis=-1, keepdims=True) / cnt
    return np.where(valid_mask, S - mu, 0.0)


def _factor_discrete_table(
    M: np.ndarray,
    counts: np.ndarray,
    u_name: Any,
    v_name: Any,
    u_is_pos: bool,
    v_is_pos: bool,
    n_seq: int,
    *,
    shift_streams: list[tuple[str, np.ndarray, int]] | None = None,
) -> list[tuple[Any, bool, str]]:
    """Algebraically factor a discrete `U x V` bilinear score surface `M[a, b]` into v4 score expressions.

    Returns list of `(score_expr, is_bool_pred, note)`.
    """
    U, V = M.shape
    seen_r = np.where(counts.sum(axis=1) > 0)[0]
    seen_c = np.where(counts.sum(axis=0) > 0)[0]
    if len(seen_r) < 1 or len(seen_c) < 2:
        return []
    Ms = M[np.ix_(seen_r, seen_c)]
    span = float(Ms.max() - Ms.min())
    if span < 0.05:
        return []

    out: list[tuple[Any, bool, str]] = []
    at_v: Any = ["at", "j", v_name]
    row_argmax = [int(seen_c[int(np.argmax(M[r, seen_c]))]) for r in seen_r]
    row_argmin = [int(seen_c[int(np.argmin(M[r, seen_c]))]) for r in seen_r]

    # 1. Constant column peak `(= (at j v) c0)`
    if len(set(row_argmax)) == 1 and len(seen_r) >= 2:
        c0 = row_argmax[0]
        mgs = [float(M[r, c0] - max(M[r, c] for c in seen_c if c != c0)) for r in seen_r]
        if float(np.median(mgs)) > 0.25 * span:
            out.append((["=", at_v, c0], True, f"const-col({c0})"))

    # 2. Bijective / permutation peak per row (and single-exclusion BOS/sink-skipping equality!)
    if len(seen_r) >= 2:
        mgs = [float(M[r, pk] - max(M[r, c] for c in seen_c if c != pk)) for r, pk in zip(seen_r, row_argmax)]
        med_mg = float(np.median(mgs))
        if med_mg > 0.18 * span:
            n_eq = sum(1 for r, pk in zip(seen_r, row_argmax) if pk == r)
            if n_eq >= 0.85 * len(seen_r):
                out.append((["=", u_name, at_v], True, "eq"))
            elif len(seen_r) >= 3 and n_eq == len(seen_r) - 1:
                # Single excluded token (e.g. BOS / sink / readout token skipped by this lookup circuit)
                skip_rs = [int(r) for r, pk in zip(seen_r, row_argmax) if pk != r]
                match_mgs = [
                    float(M[r, pk] - max(M[r, c] for c in seen_c if c != pk))
                    for r, pk in zip(seen_r, row_argmax) if pk == r
                ]
                if len(skip_rs) == 1 and float(np.median(match_mgs)) > 0.20 * span:
                    out.append((["and", ["<>", u_name, skip_rs[0]], ["=", u_name, at_v]], True, f"eq-skip({skip_rs[0]})"))
            if u_is_pos and v_is_pos:
                if sum(1 for r, pk in zip(seen_r, row_argmax) if pk == (n_seq - 1 - r)) >= 0.85 * len(seen_r):
                    out.append((["=", ["-", ["-", "n", 1], u_name], at_v], True, "reverse-pos"))
                diffs = [int(r - pk) for r, pk in zip(seen_r, row_argmax) if r > pk]
                if diffs:
                    c_sh = int(round(float(np.median(diffs))))
                    if c_sh > 0:
                        elig = [(r, pk) for r, pk in zip(seen_r, row_argmax) if r >= c_sh]
                        if len(elig) >= 2 and sum(1 for r, pk in elig if pk == r - c_sh) >= 0.85 * len(elig):
                            out.append((["=", ["-", u_name, c_sh], at_v], True, f"lag-{c_sh}"))
                rots = [(int(pk) - int(r)) % n_seq for r, pk in zip(seen_r, row_argmax)]
                c_rot = max(set(rots), key=rots.count)
                if 0 < c_rot < n_seq and rots.count(c_rot) >= 0.85 * len(seen_r):
                    out.append((["=", ["%", ["+", u_name, c_rot], "n"], at_v], True, f"rot-{c_rot}"))

    # 3. Unique diagonal minimum `(<> u (at j v))`
    if len(seen_r) >= 2:
        mgs_lo = [float(min(M[r, c] for c in seen_c if c != pk) - M[r, pk]) for r, pk in zip(seen_r, row_argmin)]
        if float(np.median(mgs_lo)) > 0.25 * span:
            if sum(1 for r, pk in zip(seen_r, row_argmin) if pk == r) >= 0.85 * len(seen_r):
                out.append((["<>", u_name, at_v], True, "neq"))

    # 4. Triangular / window positional predicates (`<`, `<=`, `between?`)
    if u_is_pos and v_is_pos and len(seen_r) >= 3:
        rr, cc = np.meshgrid(seen_r, seen_c, indexing="ij")
        for pred_name, pred_ex, mask_p in (
            ("<", ["<", at_v, u_name], cc < rr),
            ("<=", ["<=", at_v, u_name], cc <= rr),
            (">", [">", at_v, u_name], cc > rr),
        ):
            if mask_p.any() and (~mask_p).any():
                c_corr = corr_1d(Ms, mask_p.astype(np.float64))
                if c_corr >= 0.78:
                    out.append((pred_ex, True, f"tri({pred_name})"))
        for w in range(2, min(n_seq, 6)):
            mask_w = (cc <= rr) & (cc >= rr - (w - 1))
            if mask_w.any() and (~mask_w).any():
                if corr_1d(Ms, mask_w.astype(np.float64)) >= 0.78:
                    out.append((["between?", ["-", u_name, w - 1], at_v, u_name], True, f"win({w})"))

    return out


def _derive_kernel_scores_from_surface(
    lst: asm.Listing,
    A_comb: np.ndarray,
    S_comb: np.ndarray | None,
    valid_mask: np.ndarray,
    ledger: dict[str, Stream],
    cand: CircuitCandidate,
    vs: int,
    cfg: DecompileConfig,
) -> list[tuple[Any, bool, bool, str]]:
    """Factor a circuit's combined attention matrix `A_comb [B, Tq, T]` & score surface `S_comb` into v4 score exprs.

    Works identically for single-head AND cross-head merged `bTGA` circuits!
    Returns list of `(score_expr_or_uniform, is_hard, is_bool_filter, note)`.
    """
    B_tr, Tq, T = A_comb.shape
    v_cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
    unif_A = np.where(valid_mask, 1.0 / v_cnt, 0.0)
    max_unif_err = float(np.abs(A_comb - unif_A).mean())
    max_mass = float(A_comb.max(axis=-1).mean())
    is_hard_global = max_mass >= 0.78

    out: list[tuple[Any, bool, bool, str]] = []
    seen_k: set[str] = set()

    def _add(sc: Any, hard: bool, is_b: bool, nt: str) -> None:
        k = f"{hard}:{shrdlu.format_expr(sc, width=10_000)}"
        if k not in seen_k:
            seen_k.add(k)
            out.append((sc, hard, is_b, nt))

    # 0. Uniform attention (`0` active Q/K wires or flat attention)
    if max_unif_err < 0.04 or not cand.dep_units:
        _add(0, True, False, "uniform")

    # Build row-centered log-attention surface (works identically across 1 or multiple merged heads!)
    logA = np.log(np.clip(A_comb, 1e-8, 1.0))
    S_c = _row_center(S_comb if S_comb is not None else logA, valid_mask)
    logA_c = _row_center(logA, valid_mask)

    # Identify known strictly-upstream positional stream (APE `pos` or lifted NoPE `step-index`)
    pos_st = next((st for st in ledger.values() if st.is_pos_clock and st.layer < cand.layer), None)
    can_cur_pos = (lst.arch != "btga") or lst.pos_embed
    cp_ex: Any = pos_st.name if pos_st is not None else ("pos" if (lst.arch == "btga" and lst.pos_embed) else (["cur-pos"] if can_cur_pos else None))

    # 1. Pure positional batch-invariant attention (`pos_R2 >= 0.90`)
    if pos_st is not None or (lst.arch == "btga" and lst.pos_embed):
        A_mean = A_comb.mean(axis=0, keepdims=True)
        tot_va = float(np.var(A_comb))
        if tot_va > 1e-8 and float(np.var(A_mean) / tot_va) >= 0.88:
            p_name: Any = pos_st.name if pos_st is not None else "pos"
            if Tq == T:
                M_pos = logA_c.mean(axis=0)  # [T, T]
                cnt_pos = np.ones((T, T), dtype=np.float64) * float(B_tr)
                for sc_p, is_b, nt in _factor_discrete_table(M_pos, cnt_pos, p_name, p_name, True, True, T):
                    sc_full = ["if", sc_p, 0, float("-inf")] if is_b else sc_p
                    _add(sc_full, is_hard_global, is_b, f"pos-{nt}")
            elif Tq == 1:
                # Constant attended key position `j = c0` (e.g. `gather in 0` in `modadd` / `median_n2`)
                am = A_mean[0, 0]
                c0 = int(np.argmax(am))
                if float(am[c0]) >= 0.80:
                    _add(["if", ["=", ["at", "j", p_name], c0], 0, float("-inf")], True, True, f"pos-const({c0})")
                    if c0 == 0:
                        _add(["-", ["at", "j", p_name]], True, False, "pos-first")

    # Collect candidate Q and K streams from port_reads + ledger
    q_cands: list[Stream] = []
    k_cands: list[Stream] = []
    for nm, _ in cand.port_reads.get("q", ()):
        if nm in ledger and nm != "one" and ledger[nm] not in q_cands:
            q_cands.append(ledger[nm])
    for nm, _ in cand.port_reads.get("k", ()):
        if nm in ledger and nm != "one" and ledger[nm] not in k_cands:
            k_cands.append(ledger[nm])
    # Always include all strictly upstream non-trivial ledger streams if port_reads was sparse (e.g. merged heads)
    for st in ledger.values():
        if st.name == "one" or st.sym.ndim != 2 or st.layer >= cand.layer:
            continue
        if st not in q_cands and len(q_cands) < 5:
            q_cands.append(st)
        if st not in k_cands and len(k_cands) < 5:
            k_cands.append(st)

    # 2. Key-only 1D score `(at j f(v))` (e.g., `argmax-of x`, `argmin-of x`, `argmax-of (abs (- x mean))`, key-threshold `exists?`)
    var_over_q = float(np.var(S_c.mean(axis=0), axis=0).mean()) if Tq > 1 else 0.0
    tot_s_var = float(np.var(S_c[valid_mask])) if valid_mask.any() else 0.0
    if Tq == 1 or var_over_q < 0.15 * max(tot_s_var, 1e-8):
        argm = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)
        real_ks = [ks for ks in k_cands if (ks.kind == "real" or (ks.kind == "int" and ks.domain is None)) and ks.sym.ndim == 2]
        for ks in real_ks:
            kv = ks.sym[:vs]  # [B, T]
            idx_hi = np.argmax(np.where(valid_mask, kv[:, None, :], -1e9), axis=-1)
            idx_lo = np.argmin(np.where(valid_mask, kv[:, None, :], 1e9), axis=-1)
            if float((argm == idx_hi).mean()) >= 0.85 or corr_1d(S_c[valid_mask], np.broadcast_to(kv[:, None, :], S_c.shape)[valid_mask]) >= 0.80:
                _add(["at", "j", ks.name], is_hard_global, False, f"key-max({ks.name})")
            if float((argm == idx_lo).mean()) >= 0.85 or corr_1d(S_c[valid_mask], -np.broadcast_to(kv[:, None, :], S_c.shape)[valid_mask]) >= 0.80:
                _add(["-", ["at", "j", ks.name]], is_hard_global, False, f"key-min({ks.name})")
            # Key-only zero-threshold filter `(if (< (at j ks) 0) 0 -inf)` / `(> (at j ks) 0)` (`dyck` L1 prefix-any?!)
            for op_t, mask_t in (("<", kv[:, None, :] < 0.0), (">", kv[:, None, :] > 0.0)):
                vm_t = mask_t & valid_mask
                has_t = vm_t.any(axis=-1)
                if int(has_t.sum()) >= 8 and int((~has_t).sum()) >= 8:
                    mass_t = float((A_comb * vm_t).sum(axis=-1)[has_t].mean())
                    if mass_t >= 0.80:
                        _add(["if", [op_t, ["at", "j", ks.name], 0], 0, float("-inf")], True, True, f"key-thresh({op_t}0,{ks.name})")
        # 2-stream key contrast `abs(k1 - k2)` (e.g. `|x - mean(x)|` in `argoutlier`!)
        for ia in range(len(real_ks)):
            for ib in range(ia + 1, len(real_ks)):
                ka, kb = real_ks[ia], real_ks[ib]
                diff_ab = np.abs(ka.sym[:vs] - kb.sym[:vs])
                idx_hi = np.argmax(np.where(valid_mask, diff_ab[:, None, :], -1e9), axis=-1)
                idx_lo = np.argmin(np.where(valid_mask, diff_ab[:, None, :], 1e9), axis=-1)
                if float((argm == idx_hi).mean()) >= 0.85:
                    _add(["abs", ["-", ["at", "j", ka.name], ["at", "j", kb.name]]], is_hard_global, False, f"key-absdiff-max({ka.name},{kb.name})")
                if float((argm == idx_lo).mean()) >= 0.85:
                    _add(["-", ["abs", ["-", ["at", "j", ka.name], ["at", "j", kb.name]]]], is_hard_global, False, f"key-absdiff-min({ka.name},{kb.name})")

    # 3. Discrete × Discrete bilinear table factoring (exact table for small domains, observed pairs for large V!)
    for qs in q_cands:
        if qs.kind not in ("int", "bool") or qs.sym.ndim != 2:
            continue
        qu = np.rint(qs.sym[:vs, -1:] if (Tq == 1 and qs.sym.shape[1] > 1) else qs.sym[:vs]).astype(np.int64)
        U_dom = 2 if qs.kind == "bool" else (qs.domain or 0)
        for ks in k_cands:
            if ks.kind not in ("int", "bool") or ks.sym.ndim != 2:
                continue
            kv = np.rint(ks.sym[:vs]).astype(np.int64)
            V_dom = 2 if ks.kind == "bool" else (ks.domain or 0)
            if 2 <= U_dom <= cfg.max_discrete_table and 2 <= V_dom <= cfg.max_discrete_table:
                # Accumulate row-centered score table M[u, v]
                M_sum = np.zeros((U_dom, V_dom), dtype=np.float64)
                M_cnt = np.zeros((U_dom, V_dom), dtype=np.float64)
                qu_b = np.broadcast_to(qu[:, :, None], (B_tr, Tq, T))
                kv_b = np.broadcast_to(kv[:, None, :], (B_tr, Tq, T))
                vm = valid_mask & (qu_b >= 0) & (qu_b < U_dom) & (kv_b >= 0) & (kv_b < V_dom)
                if qs.is_none is not None:
                    qn = qs.is_none[:vs, -1:] if (Tq == 1 and qs.is_none.shape[1] > 1) else qs.is_none[:vs]
                    vm = vm & (~qn[:, :, None])
                if ks.is_none is not None:
                    vm = vm & (~ks.is_none[:vs, None, :])
                if int(vm.sum()) < 16:
                    continue
                np.add.at(M_sum, (qu_b[vm], kv_b[vm]), logA_c[vm])
                np.add.at(M_cnt, (qu_b[vm], kv_b[vm]), 1.0)
                M_avg = np.where(M_cnt > 0, M_sum / np.maximum(M_cnt, 1.0), 0.0)
                for sc_d, is_b, nt in _factor_discrete_table(M_avg, M_cnt, qs.name, ks.name, qs.is_pos, ks.is_pos, T):
                    if is_b:
                        # Check recency / causal tie-breaker (`lookup-last` / `prev-same`) when multiple keys match!
                        if lst.causal and cp_ex is not None and nt == "eq":
                            eq_m = (qu_b == kv_b) & valid_mask
                            strict_past = eq_m & (np.arange(T)[None, None, :] < (np.arange(T)[None, :, None] if Tq == T else T - 1))
                            has_sp = strict_past.any(axis=-1)
                            if int(has_sp.sum()) >= 8:
                                sp_mass = float((A_comb * strict_past).sum(axis=-1)[has_sp].mean())
                                if sp_mass >= 0.78:
                                    # Strictly-past match (e.g. `prev-same` or `induction`!)
                                    p_k = np.arange(T)[None, None, :]
                                    last_idx = np.argmax(np.where(strict_past, p_k, -1), axis=-1)
                                    argm_a = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)
                                    if float((argm_a[has_sp] == last_idx[has_sp]).mean()) >= 0.80:
                                        cond_sp = ["and", ["<", ["at", "j", cp_ex], cp_ex], sc_d]
                                        _add(["if", cond_sp, ["at", "j", cp_ex], float("-inf")], True, True, f"last-past-{nt}")
                            # Non-strict latest match (`lookup-last`)
                            has_eq = eq_m.any(axis=-1)
                            if int(has_eq.sum()) >= 8:
                                last_all = np.argmax(np.where(eq_m, np.arange(T)[None, None, :], -1), axis=-1)
                                argm_a = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)
                                if float((argm_a[has_eq] == last_all[has_eq]).mean()) >= 0.80:
                                    _add(["if", sc_d, ["at", "j", cp_ex], float("-inf")], True, True, f"lookup-last-{nt}")
                        _add(["if", sc_d, 0, float("-inf")], True, True, f"disc-{nt}")
                    else:
                        _add(sc_d, is_hard_global, False, f"disc-{nt}")

            elif U_dom > cfg.max_discrete_table and V_dom > cfg.max_discrete_table:
                # Large-vocab LM-safe equality & induction check (zero V x V table!)
                qu_b = np.broadcast_to(qu[:, :, None], (B_tr, Tq, T))
                kv_b = np.broadcast_to(kv[:, None, :], (B_tr, Tq, T))
                eq_m = (qu_b == kv_b) & valid_mask
                if lst.causal and Tq == T:
                    eq_m = eq_m & (np.arange(T)[None, None, :] < np.arange(T)[None, :, None])
                has_eq = eq_m.any(axis=-1)
                if int(has_eq.sum()) >= 8:
                    eq_mass = float((A_comb * eq_m).sum(axis=-1)[has_eq].mean())
                    if eq_mass >= 0.50:
                        cond_e: Any = ["=", qs.name, ["at", "j", ks.name]]
                        if lst.causal and cp_ex is not None:
                            cond_p = ["and", ["<", ["at", "j", cp_ex], cp_ex], cond_e]
                            _add(["if", cond_p, ["at", "j", cp_ex], float("-inf")], True, True, f"lm-last-match({qs.name},{ks.name})")
                        _add(["if", cond_e, 0, float("-inf")], True, True, f"lm-eq({qs.name},{ks.name})")

    # 4. Data-dependent cyclic positional shift `(= (% (+ pos shift) n) (at j pos))` (`rotate`!)
    if pos_st is not None and Tq == T:
        p_nm = pos_st.name
        argm = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)  # [B, T]
        pos_q = np.arange(T)[None, :]
        for sh_st in ledger.values():
            if sh_st.kind != "int" or sh_st.is_pos or sh_st.sym.ndim != 2:
                continue
            sv = np.rint(sh_st.sym[:vs]).astype(np.int64)
            # Check both `+ shift` and `- shift` mod T
            if float((argm == (pos_q + sv) % T).mean()) >= 0.85:
                _add(["if", ["=", ["%", ["+", p_nm, sh_st.name], "n"], ["at", "j", p_nm]], 0, float("-inf")], True, True, f"cyclic-shift(+{sh_st.name})")
            if float((argm == (pos_q - sv) % T).mean()) >= 0.85:
                _add(["if", ["=", ["%", ["-", p_nm, sh_st.name], "n"], ["at", "j", p_nm]], 0, float("-inf")], True, True, f"cyclic-shift(-{sh_st.name})")

    # 5. Continuous × Continuous bilinear geometry (`=~`, `<~`, `<`, `*`)
    for qs in q_cands:
        if qs.kind != "real" or qs.sym.ndim != 2:
            continue
        qu = qs.sym[:vs, -1:] if (Tq == 1 and qs.sym.shape[1] > 1) else qs.sym[:vs]
        for ks in k_cands:
            if ks.kind != "real" or ks.sym.ndim != 2:
                continue
            kv = ks.sym[:vs]
            diff = kv[:, None, :] - qu[:, :, None]  # v - u
            dv = diff[valid_mask]
            sv_m = logA_c[valid_mask]
            if dv.size < 16:
                continue
            # Proximity ridge `exp(-((v - u)/w)^2)`
            c_prox = corr_1d(np.exp(-(dv ** 2)), sv_m)
            if c_prox >= 0.72:
                _add(["=~", qs.name, ["at", "j", ks.name]], is_hard_global, False, f"cont-prox({qs.name},{ks.name})")
            # Order comparison `v < u` / `v > u`
            c_lt = corr_1d((dv < 0).astype(np.float64), sv_m)
            if abs(c_lt) >= 0.72:
                op_c = "<" if c_lt > 0 else ">"
                if lst.causal and cp_ex is not None and Tq == T:
                    # Check nearest-smaller/greater (strictly from the `op_c` geometry!)
                    mask_2d = (kv[:, None, :] < qu[:, :, None]) if c_lt > 0 else (kv[:, None, :] > qu[:, :, None])
                    mask_p = mask_2d & (np.arange(T)[None, None, :] < np.arange(T)[None, :, None])
                    has_p = mask_p.any(axis=-1)
                    if int(has_p.sum()) >= 8:
                        ns_idx = np.argmax(np.where(mask_p, np.arange(T)[None, None, :], -1), axis=-1)
                        argm_a = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)
                        if float((argm_a[has_p] == ns_idx[has_p]).mean()) >= 0.82:
                            cond_n = ["and", ["<", ["at", "j", cp_ex], cp_ex], [op_c, ["at", "j", ks.name], qs.name]]
                            _add(["if", cond_n, ["at", "j", cp_ex], float("-inf")], True, True, f"cont-nearest-{op_c}")
                _add(["if", [op_c, ["at", "j", ks.name], qs.name], 0, float("-inf")], is_hard_global, True, f"cont-ord-{op_c}")
            # Bilinear product `u * v`
            prod = (qu[:, :, None] * kv[:, None, :])[valid_mask]
            c_pr = corr_1d(prod, sv_m)
            if abs(c_pr) >= 0.78:
                sc_p = ["*", qs.name, ["at", "j", ks.name]] if c_pr > 0 else ["-", ["*", qs.name, ["at", "j", ks.name]]]
                _add(sc_p, is_hard_global, False, f"cont-bilinear({qs.name},{ks.name})")

    # 6. Mixed `pos` × `real` (`window-argmax` and `rank`-to-`pos` matching!)
    if cp_ex is not None and Tq == T:
        argm = np.argmax(np.where(valid_mask, A_comb, -1.0), axis=-1)
        p_q = np.arange(T)[None, :, None]
        p_k = np.arange(T)[None, None, :]
        for ks in k_cands:
            if ks.kind != "real" or ks.sym.ndim != 2:
                continue
            kv = ks.sym[:vs]
            # Check causal trailing windows `[pos - (w-1), pos]` on BOTH causal and bidirectional models
            for w in range(2, min(T, 6)):
                in_w = (p_k >= p_q - (w - 1)) & (p_k <= p_q) & valid_mask
                if float((A_comb * in_w).sum(axis=-1).mean()) >= 0.85:
                    idx_wh = np.argmax(np.where(in_w, kv[:, None, :], -1e9), axis=-1)
                    idx_wl = np.argmin(np.where(in_w, kv[:, None, :], 1e9), axis=-1)
                    if float((argm == idx_wh).mean()) >= 0.85:
                        _add(["if", ["between?", ["-", cp_ex, w - 1], ["at", "j", cp_ex], cp_ex], ["at", "j", ks.name], float("-inf")], True, False, f"win-{w}-max")
                    if float((argm == idx_wl).mean()) >= 0.85:
                        _add(["if", ["between?", ["-", cp_ex, w - 1], ["at", "j", cp_ex], cp_ex], ["-", ["at", "j", ks.name]], float("-inf")], True, False, f"win-{w}-min")
            # Centered windows `[pos - r, pos + r]` on bidirectional models
            if not lst.causal:
                for r in range(1, min(T // 2 + 1, 4)):
                    in_c = (p_k >= p_q - r) & (p_k <= p_q + r) & valid_mask
                    if float((A_comb * in_c).sum(axis=-1).mean()) >= 0.85:
                        idx_ch = np.argmax(np.where(in_c, kv[:, None, :], -1e9), axis=-1)
                        idx_cl = np.argmin(np.where(in_c, kv[:, None, :], 1e9), axis=-1)
                        if float((argm == idx_ch).mean()) >= 0.85:
                            _add(["if", ["between?", ["-", cp_ex, r], ["at", "j", cp_ex], ["+", cp_ex, r]], ["at", "j", ks.name], float("-inf")], True, False, f"cwin-{2*r+1}-max")
                        if float((argm == idx_cl).mean()) >= 0.85:
                            _add(["if", ["between?", ["-", cp_ex, r], ["at", "j", cp_ex], ["+", cp_ex, r]], ["-", ["at", "j", ks.name]], float("-inf")], True, False, f"cwin-{2*r+1}-min")
            if (not lst.causal) and pos_st is not None:
                rk_lt = (kv[:, None, :] < kv[:, :, None]).sum(axis=-1)
                rk_gt = (kv[:, None, :] > kv[:, :, None]).sum(axis=-1)
                pq_2d = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                if float((np.take_along_axis(rk_lt, argm, axis=-1) == pq_2d).mean()) >= 0.85:
                    _add(["if", ["=", pos_st.name, ["at", "j", ["rank", ks.name]]], 0, float("-inf")], True, True, "rank-pos-asc")
                if float((np.take_along_axis(rk_gt, argm, axis=-1) == pq_2d).mean()) >= 0.85:
                    _add(["if", ["=", pos_st.name, ["at", "j", ["rank", ["-", ks.name]]]], 0, float("-inf")], True, True, "rank-pos-desc")

    return out


def _derive_kernels_from_Bh(
    lst: asm.Listing,
    ly: asm.Layer,
    l_run: dict[str, Any],
    cand: CircuitCandidate,
    ledger: dict[str, Stream],
    valid_mask: np.ndarray,
    w_eff: np.ndarray,
    vs: int,
    Tq: int,
    T: int,
    cfg: DecompileConfig,
) -> list[tuple[Any, bool, bool, str]]:
    """Circuit-level bilinear score derivation from `(q_h, k_h, B_h)` via SVD additive decomposition.

    Combines pre-softmax score surfaces across all heads in `cand.heads` using the exact per-position
    gated write weights `w_eff [B, Tq, H_c]`, separates positional/recency singular modes `S_pos` from
    semantic match/order modes `S_match = S_total - S_pos`, and factors `S_match` once at circuit level.
    """
    if "q" not in l_run or "k" not in l_run or not cand.heads:
        return []
    pos_st = next((st for st in ledger.values() if st.is_pos_clock and st.layer < cand.layer), None)
    can_cur_pos = (lst.arch != "btga") or lst.pos_embed
    cp_ex: Any = pos_st.name if pos_st is not None else ("pos" if (lst.arch == "btga" and lst.pos_embed) else (["cur-pos"] if can_cur_pos else None))

    q_cands: list[Stream] = []
    k_cands: list[Stream] = []
    for nm, _ in cand.port_reads.get("q", ()):
        if nm in ledger and nm != "one" and ledger[nm].layer < cand.layer and ledger[nm] not in q_cands:
            q_cands.append(ledger[nm])
    for nm, _ in cand.port_reads.get("k", ()):
        if nm in ledger and nm != "one" and ledger[nm].layer < cand.layer and ledger[nm] not in k_cands:
            k_cands.append(ledger[nm])
    for st in ledger.values():
        if st.name == "one" or st.sym.ndim != 2 or st.layer >= cand.layer:
            continue
        if st not in q_cands and len(q_cands) < 5:
            q_cands.append(st)
        if st not in k_cands and len(k_cands) < 5:
            k_cands.append(st)

    out: list[tuple[Any, bool, bool, str]] = []
    seen: set[str] = set()

    def _add(sc: Any, is_hard: bool, is_bool_f: bool, note: str) -> None:
        key = f"{shrdlu.format_expr(sc, width=10_000)}|{int(is_hard)}"
        if key not in seen:
            seen.add(key)
            out.append((sc, is_hard, is_bool_f, note))

    p_k_grid = np.broadcast_to(np.arange(T, dtype=np.float64)[None, None, :], (vs, Tq, T))
    p_q_grid = np.broadcast_to(
        (np.arange(T, dtype=np.float64)[None, :, None] if Tq == T else np.full((1, 1, 1), float(T - 1))),
        (vs, Tq, T),
    )
    rel_grid = p_k_grid - p_q_grid
    if not bool(valid_mask.any()):
        return []

    D = ly.head_dim
    scale_d = 1.0 / math.sqrt(float(D))

    # 1. Combine `S_total` and positional singular modes `S_pos` across all heads in `cand.heads`
    S_total_c = np.zeros((vs, Tq, T), dtype=np.float64)
    S_pos_c = np.zeros((vs, Tq, T), dtype=np.float64)
    pos_sign = 0.0
    n_pos_modes = 0
    has_any_bh = False

    for idx_h, hi in enumerate(cand.heads):
        B_h = ly.B[hi].astype(np.float64)
        if float(np.abs(B_h).max()) < 1e-6:
            continue
        q_h = tensor_to_np(l_run["q"][:vs, :, hi, :], np.float64)
        if Tq == 1 and q_h.shape[1] > 1:
            q_h = q_h[:, -1:, :]
        k_h = tensor_to_np(l_run["k"][:vs, :, hi, :], np.float64)
        try:
            U_b, s_b, Vt_b = np.linalg.svd(B_h, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if len(s_b) == 0 or float(s_b[0]) < 1e-6:
            continue
        has_any_bh = True
        wh = w_eff[:, :, idx_h : idx_h + 1]  # [B, Tq, 1]
        for r in range(min(len(s_b), 8)):
            if float(s_b[r]) < 0.05 * float(s_b[0]):
                break
            qu_r = q_h @ U_b[:, r]
            kv_r = k_h @ Vt_b[r, :]
            S_r = (float(s_b[r]) * scale_d) * (qu_r[:, :, None] * kv_r[:, None, :])
            S_total_c += wh * S_r
            c_pk = corr_1d(S_r[valid_mask], p_k_grid[valid_mask])
            c_rel = corr_1d(S_r[valid_mask], rel_grid[valid_mask])
            if max(abs(c_pk), abs(c_rel)) >= 0.72:
                S_pos_c += wh * S_r
                pos_sign += (c_pk if abs(c_pk) >= abs(c_rel) else c_rel)
                n_pos_modes += 1

    if not has_any_bh:
        return []

    S_match = _row_center(S_total_c - S_pos_c, valid_mask)
    has_recency = n_pos_modes > 0 and pos_sign > 0.0 and cp_ex is not None

    # 2. Factor circuit-level de-biased match surface `S_match` on discrete (qs, ks) pairs
    if n_pos_modes > 0 and float(np.var(S_match[valid_mask])) > 1e-6:
        for qs in q_cands:
            if qs.kind not in ("int", "bool") or qs.sym.ndim != 2:
                continue
            U_dom = 2 if qs.kind == "bool" else (qs.domain or 0)
            if not (2 <= U_dom <= cfg.max_discrete_table):
                continue
            qu = np.rint(qs.sym[:vs, -1:] if (Tq == 1 and qs.sym.shape[1] > 1) else qs.sym[:vs]).astype(np.int64)
            for ks in k_cands:
                if ks.kind not in ("int", "bool") or ks.sym.ndim != 2:
                    continue
                V_dom = 2 if ks.kind == "bool" else (ks.domain or 0)
                if not (2 <= V_dom <= cfg.max_discrete_table):
                    continue
                kv = np.rint(ks.sym[:vs]).astype(np.int64)
                qu_b = np.broadcast_to(qu[:, :, None], (vs, Tq, T))
                kv_b = np.broadcast_to(kv[:, None, :], (vs, Tq, T))
                vm = valid_mask & (qu_b >= 0) & (qu_b < U_dom) & (kv_b >= 0) & (kv_b < V_dom)
                if qs.is_none is not None:
                    q_ok = ~qs.is_none[:vs, -1:] if (Tq == 1 and qs.is_none.shape[1] > 1) else ~qs.is_none[:vs]
                    vm = vm & q_ok[:, :, None]
                if ks.is_none is not None:
                    vm = vm & (~ks.is_none[:vs])[:, None, :]
                if int(vm.sum()) < 16:
                    continue
                M_sum = np.zeros((U_dom, V_dom), dtype=np.float64)
                M_cnt = np.zeros((U_dom, V_dom), dtype=np.float64)
                np.add.at(M_sum, (qu_b[vm], kv_b[vm]), S_match[vm])
                np.add.at(M_cnt, (qu_b[vm], kv_b[vm]), 1.0)
                M_avg = np.where(M_cnt > 0, M_sum / np.maximum(M_cnt, 1.0), 0.0)
                for sc_d, is_b, nt in _factor_discrete_table(M_avg, M_cnt, qs.name, ks.name, qs.is_pos, ks.is_pos, T):
                    if is_b and has_recency:
                        if lst.causal and Tq == T:
                            cond_sp = ["and", ["<", ["at", "j", cp_ex], cp_ex], sc_d]
                            _add(["if", cond_sp, ["at", "j", cp_ex], float("-inf")], True, True, f"Bh-svd-last-past-{nt}")
                        _add(["if", sc_d, ["at", "j", cp_ex], float("-inf")], True, True, f"Bh-svd-lookup-last-{nt}")
                    elif is_b:
                        _add(["if", sc_d, 0, float("-inf")], True, True, f"Bh-svd-{nt}")

        # Continuous order comparison on de-biased `S_match` (`nearest-smaller` / `nearest-greater`!)
        for qs in q_cands:
            if qs.kind != "real" or qs.sym.ndim != 2:
                continue
            qu = qs.sym[:vs, -1:] if (Tq == 1 and qs.sym.shape[1] > 1) else qs.sym[:vs]
            for ks in k_cands:
                if ks.kind != "real" or ks.sym.ndim != 2:
                    continue
                kv = ks.sym[:vs]
                diff = kv[:, None, :] - qu[:, :, None]
                c_lt = corr_1d((diff < 0).astype(np.float64)[valid_mask], S_match[valid_mask])
                if abs(c_lt) >= 0.65:
                    op_c = "<" if c_lt > 0 else ">"
                    if has_recency and lst.causal and Tq == T:
                        cond_n = ["and", ["<", ["at", "j", cp_ex], cp_ex], [op_c, ["at", "j", ks.name], qs.name]]
                        _add(["if", cond_n, ["at", "j", cp_ex], float("-inf")], True, True, f"Bh-svd-nearest-{op_c}")
                    _add(["if", [op_c, ["at", "j", ks.name], qs.name], 0, float("-inf")], True, True, f"Bh-svd-ord-{op_c}")

    # 3. Direct key-side U-shaped / quadratic curve check from circuit-level pre-softmax `S_total_c`
    s_k = _row_center(S_total_c, valid_mask).mean(axis=1)  # [B, T]
    if float(np.var(s_k)) > 1e-6:
        for ks in k_cands:
            if ks.kind != "real" or ks.sym.ndim != 2:
                continue
            kv = ks.sym[:vs]
            kv_c = kv - kv.mean(axis=1, keepdims=True)
            c_abs = corr_1d(np.abs(kv_c), s_k)
            c_sq = corr_1d(kv_c * kv_c, s_k)
            if max(c_abs, c_sq) >= 0.78:
                _add(["abs", ["-", ["at", "j", ks.name], ["mean", ks.name]]], True, False, f"Bh-key-outlier({ks.name})")
            elif min(c_abs, c_sq) <= -0.78:
                _add(["-", ["abs", ["-", ["at", "j", ks.name], ["mean", ks.name]]]], True, False, f"Bh-key-inlier({ks.name})")

    return out


def lift_btga_candidate(
    state: DecompileState,
    run: interp.Run,
    cand: CircuitCandidate,
    x_tr: torch.Tensor,
    M_sqrt: np.ndarray,
    *,
    cfg: DecompileConfig,
) -> list[LiftProposal]:
    """Derive symbolic `shrdlu v4` proposals for a single-head or cross-head `bTGA` circuit."""
    lst = state.remainder
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    vs = int(x_tr.shape[0])
    T = int(x_tr.shape[1])

    delta_tr, _ = _cand_btga_delta_tr(lst, run, cand, vs)
    if float(np.var(delta_tr)) < 1e-10:
        return []
    if only_last_active(lst, cand.layer) and delta_tr.shape[1] > 1:
        delta_tr = delta_tr[:, -1:]
    Tq = delta_tr.shape[1]

    hs = cand.heads
    if not hs:
        return []
    # Slice only candidate heads on-device before converting to NumPy (avoids copying all H heads!)
    A_sub = tensor_to_np(l_run["A"][:vs, hs], np.float64)  # [B, len(hs), Tq_raw, T]
    if Tq == 1 and A_sub.shape[2] > 1:
        A_sub = A_sub[:, :, -1:, :]

    # Build valid-key mask
    if lst.causal:
        if Tq == 1:
            valid_mask = np.ones((vs, 1, T), dtype=bool)
        else:
            valid_mask = np.broadcast_to(np.tril(np.ones((T, T), dtype=bool))[None], (vs, T, T)).copy()
    else:
        valid_mask = np.ones((vs, Tq, T), dtype=bool)

    # Combine attention matrices across heads weighted by each head's per-position gated OV write norm in M_down!
    D = ly.head_dim
    h_weights = []
    w_bh = np.zeros((vs, Tq, len(hs)), dtype=np.float64)
    ov_ten = l_run["ov"][:vs, -1:] if (Tq == 1 and l_run["ov"].shape[1] > 1) else l_run["ov"][:vs]
    for i, hi in enumerate(hs):
        cs_h = [c for h2, c in cand.ov_channels if h2 == hi]
        if cs_h:
            cols_h = [hi * D + c for c in cs_h]
            W_h = np.stack([ly.ov[hi, c, 2].astype(np.float64) for c in cs_h], axis=0)
            W_hM = W_h @ M_sqrt.T  # [k_h, r_M] — skips [B, T, d] intermediate!
            h_weights.append(max(1e-6, float(np.linalg.norm(W_hM))))
            ov_h = tensor_to_np(ov_ten[:, :, cols_h], np.float64)
            w_bh[:, :, i] = np.linalg.norm(ov_h @ W_hM, axis=-1)
        else:
            h_weights.append(1e-6)
    hw = np.asarray(h_weights, dtype=np.float64)
    hw = hw / hw.sum()
    if len(hs) == 1:
        w_eff = np.ones((vs, Tq, 1), dtype=np.float64)
        A_comb = A_sub[:, 0]
    else:
        w_sum = w_bh.sum(axis=-1, keepdims=True)
        w_eff = np.where(w_sum > 1e-8, w_bh / np.maximum(w_sum, 1e-8), hw[None, None, :])
        A_comb = np.einsum("bqh,bhqk->bqk", w_eff, A_sub)

    # Single-head exact bilinear score surface `S_h` when len(hs) == 1
    S_comb: np.ndarray | None = None
    if len(hs) == 1 and "q_routed" in l_run and "k" in l_run:
        hi = hs[0]
        qr = tensor_to_np(l_run["q_routed"][:vs, :, hi, :], np.float64)
        if Tq == 1 and qr.shape[1] > 1:
            qr = qr[:, -1:, :]
        kh = tensor_to_np(l_run["k"][:vs, :, hi, :], np.float64)
        S_comb = np.einsum("bqd,bkd->bqk", qr, kh) / math.sqrt(float(ly.head_dim))

    kernels = _derive_kernel_scores_from_surface(lst, A_comb, S_comb, valid_mask, state.ledger, cand, vs, cfg)
    bh_kernels = _derive_kernels_from_Bh(lst, ly, l_run, cand, state.ledger, valid_mask, w_eff, vs, Tq, T, cfg)
    if bh_kernels:
        seen_k = {f"{shrdlu.format_expr(sc, width=10_000)}|{int(ih)}" for sc, ih, _, _ in kernels}
        for k_item in bh_kernels:
            kk = f"{shrdlu.format_expr(k_item[0], width=10_000)}|{int(k_item[1])}"
            if kk not in seen_k:
                seen_k.add(kk)
                kernels.append(k_item)

    # Collect candidate value streams from v port reads + strictly upstream ledger streams
    val_streams: list[Stream] = []
    for nm, _ in cand.port_reads.get("v", ()):
        if nm in state.ledger and nm != "one" and state.ledger[nm].layer < cand.layer and state.ledger[nm] not in val_streams:
            val_streams.append(state.ledger[nm])
    for st in state.ledger.values():
        if st.name != "one" and st.sym.ndim == 2 and st.layer < cand.layer and st not in val_streams and len(val_streams) < 5:
            val_streams.append(st)

    # Check shared W_g gate stream for gated-OV patterns (disjoint `count-of`, continuous `rank`, or harmonic quadrature!)
    g_streams: list[Stream] = []
    for nm, _ in cand.port_reads.get("g", ()):
        if nm in state.ledger and nm != "one" and state.ledger[nm] not in g_streams:
            g_streams.append(state.ledger[nm])

    proposals: list[LiftProposal] = []
    seen_ex: set[str] = set()

    def _propose(ex: Any, kind: str, dom: int | None = None, *, notes: str = "", feat_mode: str = "auto") -> None:
        key = shrdlu.format_expr(ex, width=10_000) + f"|{feat_mode}"
        if key in seen_ex:
            return
        seen_ex.add(key)
        proposals.append(LiftProposal(expr=ex, kind=kind, domain=dom, notes=notes, feat_mode=feat_mode))

    # --- A. Standard OV fetches over derived kernels ---
    for sc_ex, is_hard, is_bool_f, k_note in kernels:
        op_att = "attend" if is_hard else "attend~"
        is_unif = sc_ex == 0
        for vs_st in val_streams:
            if is_unif:
                if vs_st.kind == "real":
                    _propose(["mean", vs_st.name], "real", notes=f"btga uniform mean({vs_st.name})")
                elif vs_st.kind == "bool":
                    _propose(["frac", vs_st.name], "real", notes=f"btga uniform frac({vs_st.name})")
                elif vs_st.kind == "int" and vs_st.domain is not None and 2 <= vs_st.domain <= cfg.max_discrete_table:
                    _propose(["hist", vs_st.name], "vec", vs_st.domain, notes=f"btga uniform hist({vs_st.name})")
                    if len(cand.ov_channels) >= 2:
                        # Gated OV self-count `(count-of in)` (0-QK gated OV fusion in `hist` / `count_prev`!)
                        _propose(["count-of", vs_st.name], "int", T + 1, notes=f"btga gated-OV count-of({vs_st.name})", feat_mode="scalar")
                        _propose(["count-of", vs_st.name], "int", T + 1, notes=f"btga gated-OV count-of-curve({vs_st.name})", feat_mode="curve")
                        _propose(["-", ["count-of", vs_st.name], 1], "int", T, notes=f"btga gated-OV count-prev({vs_st.name})", feat_mode="scalar")
                        _propose(["-", ["count-of", vs_st.name], 1], "int", T, notes=f"btga gated-OV count-prev-curve({vs_st.name})", feat_mode="curve")
            else:
                if is_hard:
                    def_v: Any = "'none" if vs_st.kind == "int" else (0.0 if vs_st.kind == "real" else False)
                    if is_bool_f:
                        ex_a = ["attend", ["j"], sc_ex, ["at", "j", vs_st.name], def_v]
                    else:
                        ex_a = ["attend", ["j"], sc_ex, ["at", "j", vs_st.name]]
                    _propose(ex_a, vs_st.kind, vs_st.domain, notes=f"btga {k_note} -> {vs_st.name}")
                    # Destructive subtraction `(- s (attend ...))`
                    if vs_st.kind == "real":
                        _propose(["-", vs_st.name, ex_a], "real", notes=f"btga high-pass {k_note}")
                else:
                    if vs_st.kind == "real":
                        _propose(["attend~", ["j"], sc_ex, ["at", "j", vs_st.name]], "real", notes=f"btga soft {k_note} -> {vs_st.name}")
                    elif vs_st.kind == "int" and vs_st.domain is not None and vs_st.domain <= cfg.max_discrete_table:
                        _propose(["attend~", ["j"], sc_ex, ["one-hot", ["at", "j", vs_st.name], vs_st.domain]], "vec", vs_st.domain, notes=f"btga soft {k_note} one-hot")
            # Existence / count on boolean-filter kernel
            if is_bool_f and is_hard and isinstance(sc_ex, list) and sc_ex[:1] == ["if"] and len(sc_ex) == 4:
                pred_f = sc_ex[1]
                _propose(["attend", ["j"], ["if", pred_f, 0, float("-inf")], True, False], "bool", 2, notes=f"btga exists? {k_note}")

        # General cross-stream discrete equality pooled uniformly (`frac (= a b)` for any two same-domain streams!)
        if is_unif:
            disc_vs = [st for st in val_streams if st.kind == "int" and st.domain is not None and 2 <= st.domain <= cfg.max_discrete_table]
            for ia in range(len(disc_vs)):
                for ib in range(ia + 1, len(disc_vs)):
                    sa, sb = disc_vs[ia], disc_vs[ib]
                    if sa.domain == sb.domain:
                        _propose(["frac", ["=", sa.name, sb.name]], "real", notes=f"btga uniform frac({sa.name}={sb.name})")
                        _propose(["frac", ["=", sa.name, sb.name]], "real", notes=f"btga uniform frac-curve({sa.name}={sb.name})", feat_mode="curve")

        # Continuous `x`-gated uniform/proximity OV -> `(rank x)` / `(rank (- x))`!
        if any(gs.kind == "real" for gs in g_streams) and (is_unif or "prox" in k_note or "ord" in k_note):
            for gs in g_streams:
                if gs.kind == "real":
                    _propose(["rank", gs.name], "int", T, notes=f"btga gated-OV rank({gs.name})", feat_mode="scalar")
                    _propose(["rank", gs.name], "int", T, notes=f"btga gated-OV rank-curve({gs.name})", feat_mode="curve")
                    _propose(["rank", ["-", gs.name]], "int", T, notes=f"btga gated-OV rank(-{gs.name})", feat_mode="scalar")
                    _propose(["rank", ["-", gs.name]], "int", T, notes=f"btga gated-OV rank-curve(-{gs.name})", feat_mode="curve")

    # --- B. Grouped Periodic / Fourier Quadrature OV Banks (`modadd/h32_n2`!) ---
    # Derived directly from 2D discrete Fourier spectral energy of `delta_tr(a, b)` when `W_g` and `W_v`
    # read the same cyclic discrete stream `in` (zero `T == 2` task hack: checks spectral concentration
    # on sum-frequency `k*(a + b) mod p` vs difference-frequency `k*(a - b) mod p`!)
    env_tr = slice_env(state.ledger_env, slice(0, vs)) if state.ledger_env else None
    if len(cand.ov_channels) >= 2 and "in" in state.ledger:
        in_st = state.ledger["in"]
        p = in_st.domain
        if p is not None and 3 <= p <= cfg.max_discrete_table and in_st.sym.ndim == 2:
            # Check if a shifted/gathered strictly-upstream companion stream `s_other` exists, OR `A_comb` cleanly fetches another position
            iv = np.clip(np.rint(in_st.sym[:vs]).astype(np.int64), 0, p - 1)
            other_cands: list[tuple[Any, np.ndarray]] = []
            for st_o in state.ledger.values():
                if st_o.name != "in" and st_o.layer < cand.layer and st_o.kind == "int" and st_o.domain == p and st_o.sym.ndim == 2:
                    ov_o = np.clip(np.rint(st_o.sym[:vs, -1:] if (Tq == 1 and st_o.sym.shape[1] > 1) else st_o.sym[:vs]).astype(np.int64), 0, p - 1)
                    other_cands.append((st_o.name, ov_o))
            # Companion streams: strictly from Ledger streams or derived hard attention kernels (no T == 2 special case)
            for sc_ex, is_hard, is_bool_f, _ in kernels:
                if is_hard and sc_ex != 0 and len(other_cands) < 4:
                    ex_k: Any = ["attend", ["j"], sc_ex, ["at", "j", "in"], "'none"] if is_bool_f else ["attend", ["j"], sc_ex, ["at", "j", "in"]]
                    sv_k = state.eval_stream_for_batch(ex_k, x_tr, env=env_tr)
                    if sv_k is not None and sv_k.kind == "int":
                        ko = np.clip(np.rint(sv_k.data.detach().cpu().numpy()).astype(np.int64), 0, p - 1)
                        if Tq == 1 and ko.shape[1] > 1:
                            ko = ko[:, -1:]
                        other_cands.append((ex_k, ko))
            cur_iv = iv[:, -1:] if Tq == 1 else iv
            half_b = max(1, vs // 2) if vs >= 2 else 0
            for o_ex, o_iv in other_cands:
                if o_iv.shape != cur_iv.shape or vs < 2:
                    continue
                # Spectral test: does `(cur_iv + o_iv) % p` explain `delta_tr` in M_down with much higher R^2 than `(cur_iv - o_iv) % p`?
                s_sum = (cur_iv + o_iv) % p
                s_dif = (cur_iv - o_iv) % p
                if len(np.unique(s_sum)) >= min(p, 4):
                    oh_s0 = np.eye(p, dtype=np.float64)[s_sum[:half_b].ravel()]
                    oh_s1 = np.eye(p, dtype=np.float64)[s_sum[half_b:].ravel()]
                    oh_d0 = np.eye(p, dtype=np.float64)[s_dif[:half_b].ravel()]
                    oh_d1 = np.eye(p, dtype=np.float64)[s_dif[half_b:].ravel()]
                    Yf0 = delta_tr[:half_b].reshape(-1, lst.d)
                    Yf1 = delta_tr[half_b:].reshape(-1, lst.d)
                    Ws, bs = fit_linear_map(oh_s0, Yf0)
                    Wd, bd = fit_linear_map(oh_d0, Yf0)
                    r2_s = r2_multi(Yf1, oh_s1 @ Ws + bs, M_sqrt)
                    r2_d = r2_multi(Yf1, oh_d1 @ Wd + bd, M_sqrt)
                    if r2_s >= 0.65 and r2_s > r2_d + 0.30:
                        _propose(["%", ["+", o_ex, "in"], p], "int", p, notes=f"btga Fourier quadrature Z_{p} (r2={r2_s:.2f})")
                    elif r2_d >= 0.65 and r2_d > r2_s + 0.30:
                        _propose(["%", ["-", "in", o_ex], p], "int", p, notes=f"btga Fourier diff Z_{p} (r2={r2_d:.2f})")

    # Rank proposals on train split in M_down metric (reusing sliced `env_tr` + state AST cache!)
    scored: list[tuple[float, LiftProposal]] = []
    use_split = vs >= 2
    half = vs // 2 if use_split else vs
    Y0 = (delta_tr[:half] if use_split else delta_tr).reshape(-1, lst.d)
    Y1 = (delta_tr[half:] if use_split else delta_tr).reshape(-1, lst.d)
    for prop in proposals:
        sv = state.eval_stream_for_batch(prop.expr, x_tr, env=env_tr)
        if sv is None:
            continue
        sym = sv.data.detach().cpu().numpy().astype(np.float64)
        isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        if Tq == 1 and sym.shape[1] > 1:
            sym = sym[:, -1:]
            if isn is not None:
                isn = isn[:, -1:]
        if sym.shape[:2] != (vs, Tq):
            continue
        feats, _, _ = features_from_sym(
            sym, prop.kind, prop.domain if prop.domain is not None else sv.domain, isn,
            max_one_hot=cfg.max_discrete_table, max_features=cfg.max_bridge_features,
            feat_mode=prop.feat_mode, embed_table=lst.embed, is_pos=prop.is_pos,
            fit_slice=(half if use_split else None),
        )
        X0 = (feats[:half] if use_split else feats).reshape(-1, feats.shape[-1])
        X1 = (feats[half:] if use_split else feats).reshape(-1, feats.shape[-1])
        W, b = fit_linear_map(X0, Y0)
        r2_s = r2_multi(Y1, X1 @ W + b, M_sqrt)
        if r2_s >= 0.45:
            scored.append((r2_s, prop))

    scored.sort(key=lambda z: (-z[0], shrdlu.expr_dof(z[1].expr)))
    return [p for _, p in scored[:6]]
