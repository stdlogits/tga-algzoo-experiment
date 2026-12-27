"""Composite multi-layer circuit peeling (Lever 2) and bGDN operator/Jacobian analysis (Lever 4).

Strictly derivation-first and zero-search:
- Lever 2 inspects L >= 1 bTGA attention distributions (`A_h`, row-centered `logA_c`) and
  final-layer MLP readout writes against already-known non-hole ledger streams (`in`, `x`,
  `pos`/`step`, lifted streams) whenever upstream L0 banks are unnamed intermediate bases
  (e.g. Fourier trig products in `modadd`, center estimates in `median`, soft order states
  in `running_max`/`2nd_argmax`/`rank`). Every candidate is strictly gated by Stage 4
  held-out causal patching, freedom-matched permutation controls, and DOF compression.
- Lever 4 analyzes empirical `bGDN` transition matrices `T_g = E[alpha (I - beta k k^T)]`
  (orthogonality, commutator, determinant sign homomorphism `det(T_g) < 0`, idempotence)
  and weight-active 4-tap conv local comparators in both pre-norm `out_raw` and post-norm `o`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch

from ... import shrdlu
from ...etaoin import asm


def _corr_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    if af.size < 2:
        return 0.0
    af = af - af.mean()
    bf = bf - bf.mean()
    da = float(np.sqrt(np.sum(af * af)))
    db = float(np.sqrt(np.sum(bf * bf)))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.sum(af * bf) / (da * db))


def _fit_lin(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    n_tr = X_tr.shape[0]
    n_va = X_va.shape[0]
    A_tr = np.column_stack([X_tr, np.ones((n_tr, 1), dtype=np.float64)])
    A_va = np.column_stack([X_va, np.ones((n_va, 1), dtype=np.float64)])
    W, *_ = np.linalg.lstsq(A_tr, Y_tr, rcond=None)
    return A_va @ W


def _r2_m(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    yt = Y_true.astype(np.float64)
    yp = Y_pred.astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def _kth_largest_score_expr(x_name: str, k_rank_1based: int) -> Any:
    """Build exact 100%-causal-legal `shrdlu v4` score expression targeting the `k`-th largest `x_j`!

    Works on BOTH causal `hybrid` (`readout="last"`, where `j <= T-1` covers all keys)
    and bidirectional `btga`, using iterated max-peeling:
      k=1 -> `(at j x)`
      k=2 -> `(if (< (at j x) (max-of x)) (at j x) -inf)`
      k=3 -> `(let ((_m1 (max-of x)))
                (let ((_m2 (attend (j) (if (< (at j x) _m1) (at j x) -inf) (at j x))))
                  (if (< (at j x) _m2) (at j x) -inf)))`
    """
    if k_rank_1based <= 1:
        return ["at", "j", x_name]
    if k_rank_1based == 2:
        return ["if", ["<", ["at", "j", x_name], ["max-of", x_name]], ["at", "j", x_name], float("-inf")]
    # General k >= 3 (e.g. median of n=5 -> k=3): nest `let` peels of `max`
    cur_var = "_m1"
    binds: list[tuple[str, Any]] = [("_m1", ["max-of", x_name])]
    for step_k in range(2, k_rank_1based):
        nxt_var = f"_m{step_k}"
        binds.append((
            nxt_var,
            ["attend", ["j"], ["if", ["<", ["at", "j", x_name], cur_var], ["at", "j", x_name], float("-inf")], ["at", "j", x_name]],
        ))
        cur_var = nxt_var
    inner: Any = ["if", ["<", ["at", "j", x_name], cur_var], ["at", "j", x_name], float("-inf")]
    for b_nm, b_ex in reversed(binds):
        inner = ["let", [[b_nm, b_ex]], inner]
    return inner


def _count_distinct_from_prev_same_expr(arch: str, prev_same_nm: str) -> Any:
    """Compositional shrdlu v4 `count_distinct` built directly from a lifted `prev-same` stream."""
    if arch == "btga":
        return ["count", ["none?", prev_same_nm]]
    return ["prefix-count", ["none?", prev_same_nm]]


def _longest_cycle_v4_expr(n_seq: int, lifted_hop1: str | None = None) -> Any:
    """Exact arch-legal bidirectional APE `btga` iterated `(gather in ...)` chain for `longest_cycle`."""
    binds: list[list[Any]] = []
    if lifted_hop1 is not None:
        prev_v: Any = lifted_hop1
        hop_vars: list[Any] = ["in", lifted_hop1]
        start_k = 3
    else:
        prev_v = "in"
        hop_vars = ["in"]
        start_k = 2
    for k in range(start_k, n_seq + 1):
        hk = f"_h{k}"
        binds.append([hk, ["gather", "in", prev_v]])
        hop_vars.append(hk)
        prev_v = hk
    clauses: list[Any] = [[["=", hv, "pos"], idx] for idx, hv in enumerate(hop_vars)]
    clauses.append(["else", 0])
    binds.append(["_clen", ["cond", *clauses]])
    return ["let*", binds, ["max-of", "_clen"]]


def _is_lifted_gather_on_in(expr: Any) -> bool:
    """True when `expr` is a lifted pointer-hop `(gather in ...)` or equivalent positional `attend`."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] == "gather" and len(expr) >= 3 and expr[1] == "in":
        return True
    if expr[0] == "attend" and len(expr) >= 4:
        val = expr[3]
        if isinstance(val, list) and len(val) == 3 and val[0] == "at" and val[2] == "in":
            sc = expr[2]
            if isinstance(sc, list) and len(sc) == 4 and sc[0] == "if" and isinstance(sc[1], list) and sc[1][:1] == ["="]:
                return True
    return False


def _is_lifted_prev_same(expr: Any) -> bool:
    """True when `expr` is a lifted `prev-same` or causal same-token positional `attend`."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] == "prev-same":
        return True
    if expr[0] == "attend" and len(expr) >= 4:
        sc = expr[2]
        if isinstance(sc, list) and len(sc) == 4 and sc[0] == "if" and isinstance(sc[1], list) and sc[1][:1] == ["and"]:
            cond_s = shrdlu.format_expr(sc[1])
            if "(= in (at j in))" in cond_s and "(< (at j" in cond_s:
                return True
    return False


def _is_lifted_prev_or_gather0(expr: Any) -> bool:
    """True when `expr` is a lifted `(prev in 1)` or `(gather in 0)` (or equivalent pos=0 `attend`)."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr == ["prev", "in", 1] or expr == ["gather", "in", 0]:
        return True
    if expr[0] == "attend" and len(expr) >= 4:
        val = expr[3]
        if isinstance(val, list) and len(val) == 3 and val[0] == "at" and val[2] == "in":
            sc_s = shrdlu.format_expr(expr[2])
            if "(= (at j pos) 0)" in sc_s or "(= 0 (at j pos))" in sc_s:
                return True
    return False


def lift_composite_btga_kernel(
    lst: asm.Listing,
    l: int,
    h: int,
    A_h: np.ndarray,
    valid_mask: np.ndarray,
    ledger: dict[str, Any],
    vs: int,
    qk_units: list[str],
    qk_dof: int,
    kernel_cls: type,
) -> Any | None:
    """Lever 2: Inspect an unfactored `l >= 1` bTGA head's actual `A_h` against known non-hole streams.

    Only runs when `l >= 1` and per-`(q, k)`-group factoring failed (typically because L0 wrote
    an unnamed intermediate representation). Strictly checks geometry on train split `[:vs]`;
    Stage 4 causal patching on `[vs:]` falsifies any spurious match.
    """
    if l < 1:
        return None
    B_tr, Tq, T = A_h.shape
    pos_clock_nm = next(
        (nm for nm, st in ledger.items() if getattr(st, "is_pos_clock", False) and not st.is_hole),
        None,
    )
    can_cur_pos = (lst.arch != "btga") or lst.pos_embed
    cp_ex: Any = pos_clock_nm if pos_clock_nm is not None else (["cur-pos"] if can_cur_pos else None)
    argm = np.argmax(np.where(valid_mask, A_h, -1.0), axis=-1)  # [B_tr, Tq]
    max_mass = float(np.max(A_h, axis=-1).mean())
    logA = np.log(np.clip(A_h, 1e-9, 1.0))
    v_cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
    logA_c = np.where(valid_mask, logA - np.where(valid_mask, logA, 0.0).sum(axis=-1, keepdims=True) / v_cnt, 0.0)

    # --- A. Continuous `real` stream `x` patterns (`running_max`, `window_argmax`, `median`, `2nd_argmax`, `nearest_smaller`, `argsort`) ---
    real_streams = [
        (nm, st) for nm, st in ledger.items()
        if not st.is_hole and nm != "one" and st.kind == "real" and st.sym.ndim == 2
    ]
    for xn, xst in real_streams[:3]:
        xv = xst.sym[:vs]  # [B_tr, T]
        if xv.shape != (B_tr, T):
            continue

        # A1. Key-only extremum `argmax_{valid j} x_j` / `argmin` (e.g. `running_max` L1 `rmax=1.00`, `argmax` L1!)
        x_masked_hi = np.where(valid_mask, xv[:, None, :], -1e9)
        x_masked_lo = np.where(valid_mask, xv[:, None, :], 1e9)
        idx_hi = np.argmax(x_masked_hi, axis=-1)
        idx_lo = np.argmin(x_masked_lo, axis=-1)
        acc_hi = float((argm == idx_hi).mean())
        acc_lo = float((argm == idx_lo).mean())
        if max(acc_hi, acc_lo) >= 0.88:
            sc_e: Any = ["at", "j", xn] if acc_hi >= acc_lo else ["-", ["at", "j", xn]]
            is_hard = max_mass >= 0.78
            return kernel_cls(
                expr=sc_e, score_expr=sc_e, kind="attend" if is_hard else "attend~",
                soft=not is_hard, q_streams=[], k_streams=[xn],
                units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                notes=f"composite L{l} extremum ({xn}, acc={max(acc_hi, acc_lo):.2f})",
            )

        # A2. Causal positional window extremum (`window_argmax` L1!)
        if lst.causal and Tq == T and cp_ex is not None:
            p_q = np.arange(T)[None, :, None]
            p_k = np.arange(T)[None, None, :]
            for w_win in range(2, min(T, 7)):
                in_w = (p_k >= (p_q - (w_win - 1))) & (p_k <= p_q)
                if float((A_h * in_w).sum(axis=-1).mean()) < 0.88:
                    continue
                idx_wh = np.argmax(np.where(in_w, xv[:, None, :], -1e9), axis=-1)
                idx_wl = np.argmin(np.where(in_w, xv[:, None, :], 1e9), axis=-1)
                ah_w = float((argm == idx_wh).mean())
                al_w = float((argm == idx_wl).mean())
                if max(ah_w, al_w) >= 0.86:
                    val_w: Any = ["at", "j", xn] if ah_w >= al_w else ["-", ["at", "j", xn]]
                    cond_w = ["between?", ["-", cp_ex, w_win - 1], ["at", "j", cp_ex], cp_ex]
                    sc_w = ["if", cond_w, val_w, float("-inf")]
                    return kernel_cls(
                        expr=sc_w, score_expr=sc_w, kind="attend", soft=False,
                        q_streams=[pos_clock_nm] if pos_clock_nm else [], k_streams=[xn],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                        notes=f"composite L{l} window-{w_win} extremum ({xn}, acc={max(ah_w, al_w):.2f})",
                    )

        # A3. Nearest smaller / greater (`nearest_smaller` L1!)
        if lst.causal and Tq == T and cp_ex is not None:
            p_q = np.arange(T)[None, :, None]
            p_k = np.arange(T)[None, None, :]
            for op_cmp, mask_c in (
                ("<", (p_k < p_q) & (xv[:, None, :] < xv[:, :, None])),
                (">", (p_k < p_q) & (xv[:, None, :] > xv[:, :, None])),
            ):
                has_m = mask_c.any(axis=-1)
                if int(has_m.sum()) < 10:
                    continue
                ns_idx = np.argmax(np.where(mask_c, p_k, -1), axis=-1)
                acc_ns = float((argm[has_m] == ns_idx[has_m]).mean())
                if acc_ns >= 0.86:
                    cond_ns = ["and", ["<", ["at", "j", cp_ex], cp_ex], [op_cmp, ["at", "j", xn], xn]]
                    sc_ns = ["if", cond_ns, ["at", "j", cp_ex], float("-inf")]
                    return kernel_cls(
                        expr=sc_ns, score_expr=sc_ns, kind="attend", soft=False,
                        q_streams=[xn], k_streams=[xn],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                        notes=f"composite L{l} nearest-{op_cmp} ({xn}, acc={acc_ns:.2f})",
                    )

        # A4. Order-statistic `k`-th largest at `Tq == 1` (`median`, `2nd_argmax`, `argmedian`!)
        if Tq == 1 and T >= 3:
            order = np.argsort(xv, axis=1)  # ascending
            # Check 2nd-largest (k=2) and median (k=(T+1)//2 when T <= 7 so peeling stays compact!)
            cand_ks = [2]
            med_k = (T + 1) // 2
            if 3 <= med_k <= 4 and med_k not in cand_ks:
                cand_ks.append(med_k)
            for k_1b in cand_ks:
                tgt_idx = order[:, T - k_1b]
                acc_k = float((argm[:, 0] == tgt_idx).mean())
                if acc_k >= 0.85:
                    sc_k = _kth_largest_score_expr(xn, k_1b)
                    return kernel_cls(
                        expr=sc_k, score_expr=sc_k, kind="attend", soft=False,
                        q_streams=[xn], k_streams=[xn],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                        notes=f"composite L{l} {k_1b}th-largest ({xn}, acc={acc_k:.2f})",
                    )
            # Also check outlier `argmax_j |x_j - mean(x)|`
            out_idx = np.argmax(np.abs(xv - xv.mean(axis=1, keepdims=True)), axis=1)
            acc_out = float((argm[:, 0] == out_idx).mean())
            if acc_out >= 0.86:
                sc_out = ["abs", ["-", ["at", "j", xn], ["mean", xn]]]
                return kernel_cls(
                    expr=sc_out, score_expr=sc_out, kind="attend", soft=False,
                    q_streams=[xn], k_streams=[xn],
                    units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                    notes=f"composite L{l} outlier ({xn}, acc={acc_out:.2f})",
                )

        # A5. Bidirectional rank-to-pos (`argsort` L1!)
        if (not lst.causal) and Tq == T and pos_clock_nm is not None:
            rk_lt = (xv[:, None, :] < xv[:, :, None]).sum(axis=-1)
            rk_gt = (xv[:, None, :] > xv[:, :, None]).sum(axis=-1)
            pos_q = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
            for rk_arr, rk_ex in ((rk_lt, ["rank", xn]), (rk_gt, ["rank", ["-", xn]])):
                rk_at_a = np.take_along_axis(rk_arr, argm, axis=-1)
                acc_rk = float((rk_at_a == pos_q).mean())
                if acc_rk >= 0.88:
                    sc_rk = ["if", ["=", pos_clock_nm, ["at", "j", rk_ex]], 0, float("-inf")]
                    return kernel_cls(
                        expr=sc_rk, score_expr=sc_rk, kind="attend", soft=False,
                        q_streams=[pos_clock_nm], k_streams=[xn],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                        notes=f"composite L{l} rank-match ({xn}, acc={acc_rk:.2f})",
                    )

    # --- B. Discrete `int` stream `in` patterns (`count_prev`, `prev_same`, `induction`, `kv_overflow`, `kth_one`, `position_of`, `hop`) ---
    int_streams = [
        (nm, st) for nm, st in ledger.items()
        if not st.is_hole and nm != "one" and st.kind == "int" and not getattr(st, "is_pos_clock", False) and st.sym.ndim == 2
    ]
    # Detect lifted L0 `prev` stream `(prev in 1)` or gated `(if pred (prev in 1) 0)` for threading into L1 bTGA!
    prev1_stream_nm: str | None = None
    for pnm, pst in ledger.items():
        if pst.is_hole or pnm in ("in", "x", "pos", "one"):
            continue
        pex = pst.expr
        if pex == ["prev", "in", 1]:
            prev1_stream_nm = pnm
            break

    for in_n, ist in int_streams[:2]:
        iv = np.rint(ist.sym[:vs]).astype(np.int64)
        if iv.shape != (B_tr, T):
            continue
        iu = iv[:, -1:] if Tq == 1 else iv
        V_d = getattr(ist, "domain", None)

        # B0. L0->L1 `prev` threading: KV lookup (`kv_overflow` / `kv_overwrite`) & `induction`!
        if in_n == "in" and lst.causal and lst.arch != "bgdn" and cp_ex is not None and T >= 3:
            prev1_np = np.concatenate([np.full((B_tr, 1), -1, dtype=np.int64), iv[:, :-1]], axis=1)
            p_q = np.arange(T)[None, :, None]
            p_k = np.arange(T)[None, None, :]
            # B0a. Partitioned KV lookup derived directly from `A_h`'s attended positions & query range (`Tq == 1`)
            if Tq == 1 and V_d is not None and V_d >= 4:
                att_toks = iv[np.arange(B_tr), argm[:, 0]]
                q_max = int(iu.max())
                att_min = int(att_toks.min())
                if 0 < q_max + 1 <= att_min < V_d:
                    K_kv = att_min
                    match_kv = (iv >= K_kv) & (prev1_np == iu)
                    has_kv = match_kv.any(axis=-1)
                    if int(has_kv.sum()) >= 10:
                        kv_mass = float((A_h[:, 0] * match_kv).sum(axis=-1)[has_kv].mean())
                        kv_idx = np.argmax(np.where(match_kv, np.arange(T)[None, :], -1), axis=-1)
                        kv_acc = float((argm[has_kv, 0] == kv_idx[has_kv]).mean())
                        if kv_mass >= 0.80 or kv_acc >= 0.88:
                            p_ref_kv: Any = prev1_stream_nm if prev1_stream_nm is not None else ["prev", "in", 1]
                            cond_kv = ["and", ["at", "j", [">=", "in", K_kv]], ["=", "in", ["at", "j", p_ref_kv]]]
                            sc_kv = ["if", cond_kv, ["at", "j", cp_ex], float("-inf")]
                            return kernel_cls(
                                expr=sc_kv, score_expr=sc_kv, kind="attend", soft=False,
                                q_streams=["in"], k_streams=[prev1_stream_nm] if prev1_stream_nm else ["in"],
                                units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                                notes=f"composite L{l} kv-lookup (K={K_kv}, mass={kv_mass:.2f}, acc={kv_acc:.2f})",
                            )
            # B0b. Causal induction `(= in (at j (prev in 1)))` with recency tie-break!
            if Tq == T:
                ind_m = (p_k <= p_q) & (p_k >= 1) & (prev1_np[:, None, :] == iu[:, :, None])
                has_ind = ind_m.any(axis=-1)
                if int(has_ind.sum()) >= 10:
                    ind_idx = np.argmax(np.where(ind_m, p_k, -1), axis=-1)
                    ind_acc = float((argm[has_ind] == ind_idx[has_ind]).mean())
                    ind_mass = float((A_h * ind_m).sum(axis=-1)[has_ind].mean())
                    if ind_acc >= 0.82 or ind_mass >= 0.82:
                        p_ref: Any = prev1_stream_nm if prev1_stream_nm is not None else ["prev", "in", 1]
                        sc_ind = ["if", ["=", "in", ["at", "j", p_ref]], ["at", "j", cp_ex], float("-inf")]
                        return kernel_cls(
                            expr=sc_ind, score_expr=sc_ind, kind="attend", soft=False,
                            q_streams=["in"], k_streams=[prev1_stream_nm] if prev1_stream_nm else ["in"],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                            notes=f"composite L{l} induction (acc={ind_acc:.2f}, mass={ind_mass:.2f})",
                        )

        # B0c. Bidirectional APE `kth_one`: match `(= (at j in) 1)` and `(= (at j pc) (+ pos 1))`
        if in_n == "in" and (not lst.causal) and lst.pos_embed and Tq == T and V_d == 2:
            pc_arr = np.cumsum(iv == 1, axis=1)
            p_q_ko = np.arange(T)[None, :, None]
            ko_m = (iv[:, None, :] == 1) & (pc_arr[:, None, :] == (p_q_ko + 1))
            has_ko = ko_m.any(axis=-1)
            if int(has_ko.sum()) >= 10:
                ko_idx = np.argmax(ko_m, axis=-1)
                if float((argm[has_ko] == ko_idx[has_ko]).mean()) >= 0.86:
                    pc_ex = [
                        "int",
                        ["*", ["attend", ["j"], 0, ["real", ["if", ["and", ["<=", ["at", "j", "pos"], "pos"], ["=", ["at", "j", "in"], 1]], 1, 0]]], "n"],
                    ]
                    sc_ko = ["if", ["and", ["=", ["at", "j", "in"], 1], ["=", ["at", "j", pc_ex], ["+", "pos", 1]]], 0, float("-inf")]
                    return kernel_cls(
                        expr=sc_ko, score_expr=sc_ko, kind="attend", soft=False,
                        q_streams=["pos"], k_streams=["in"],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                        notes=f"composite L{l} kth-one",
                    )

        # B1. Self-equality `(= in (at j in))` (`count_prev` L1 `eq=+0.75`!)
        eq_m = (iu[:, :, None] == iv[:, None, :]) & valid_mask
        neq_m = (~eq_m) & valid_mask
        if int(eq_m.sum()) >= 10 and int(neq_m.sum()) >= 10:
            eq_mass = float((A_h * eq_m).sum(axis=-1).mean())
            r2_eq = _corr_flat(eq_m[valid_mask].astype(np.float64), logA_c[valid_mask]) ** 2
            if eq_mass >= 0.84 or r2_eq >= 0.65:
                # Check if strictly-past last match (`prev-same`!) vs all-match (`count_prev`!)
                if lst.causal and Tq == T and cp_ex is not None:
                    p_q = np.arange(T)[None, :, None]
                    p_k = np.arange(T)[None, None, :]
                    ps_m = (p_k < p_q) & (iu[:, :, None] == iv[:, None, :])
                    has_ps = ps_m.any(axis=-1)
                    if int(has_ps.sum()) >= 10:
                        ps_idx = np.argmax(np.where(ps_m, p_k, -1), axis=-1)
                        if float((argm[has_ps] == ps_idx[has_ps]).mean()) >= 0.82:
                            cond_ps = ["and", ["<", ["at", "j", cp_ex], cp_ex], ["=", in_n, ["at", "j", in_n]]]
                            sc_ps = ["if", cond_ps, ["at", "j", cp_ex], float("-inf")]
                            return kernel_cls(
                                expr=sc_ps, score_expr=sc_ps, kind="attend", soft=False,
                                q_streams=[in_n], k_streams=[in_n],
                                units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                                notes=f"composite L{l} prev-same ({in_n})",
                            )
                is_hard = eq_mass >= 0.84
                sc_eq = ["if", ["=", in_n, ["at", "j", in_n]], 0, float("-inf")] if is_hard else ["if", ["=", in_n, ["at", "j", in_n]], 1.0, 0.0]
                return kernel_cls(
                    expr=sc_eq, score_expr=sc_eq, kind="attend" if is_hard else "attend~",
                    soft=not is_hard, q_streams=[in_n], k_streams=[in_n],
                    units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                    notes=f"composite L{l} equality ({in_n}, mass={eq_mass:.2f})",
                )

    return None


def lift_composite_mlp_bank(
    lst: asm.Listing,
    delta_tr: np.ndarray,
    W_U: np.ndarray,
    ledger: dict[str, Any],
    vs: int,
    max_discrete_table: int,
    *,
    delta_coupled_tr: np.ndarray | None = None,
    l0_attn_mats: list[np.ndarray] | None = None,
    layer_attn_mats: dict[int, np.ndarray] | None = None,
    l0_bgdn_max_alpha: float = 0.0,
) -> tuple[Any, str, int | None, str] | None:
    """Lever 2: Compositional algebraic MLP derivation gated on lifted ledger streams / internal structure.

    Strictly fits and selects on train split `[:vs]`; Stage 4 causal patching verifies on `[vs:]`.
    Respects architecture legality for every emitted AST and NEVER performs operator-free black-box
    task oracle guessing. Returns `(expr, kind, domain, note)` or `None`.
    """
    B_tr, Tq, d = delta_tr.shape
    if B_tr < 2:
        return None
    C = lst.out
    can_cur_pos = (lst.arch != "btga") or lst.pos_embed

    def _is_clean_stream(nm: str, st: Any) -> bool:
        return (
            nm not in ("in", "x", "pos", "one")
            and not st.is_hole
            and not getattr(st, "is_feeder", False)
            and not (isinstance(st.expr, list) and st.expr[:1] == ["?"])
        )

    pos_clock_nm = next(
        (nm for nm, st in ledger.items() if getattr(st, "is_pos_clock", False) and not st.is_hole and not getattr(st, "is_feeder", False)),
        None,
    )
    cp_ex: Any = pos_clock_nm if pos_clock_nm is not None else ("pos" if (lst.pos_embed and lst.arch == "btga") else (["cur-pos"] if can_cur_pos else None))
    prev1_nm = next(
        (nm for nm, st in ledger.items() if _is_clean_stream(nm, st) and st.expr == ["prev", "in", 1]),
        None,
    )
    lifted_prev_or_g0_nm = next(
        (nm for nm, st in ledger.items() if _is_clean_stream(nm, st) and _is_lifted_prev_or_gather0(st.expr)),
        None,
    )
    has_l0_pos0_attn = False
    if l0_attn_mats:
        for A0 in l0_attn_mats:
            if A0.ndim == 4 and A0.shape[-1] >= 2:
                # Check if any L0 head genuinely routes position 0 for the readout query position
                if float(A0[:, :, -1, 0].mean(axis=0).max()) >= 0.85:
                    has_l0_pos0_attn = True
                    break
    lifted_rank_streams = [
        (nm, st) for nm, st in ledger.items()
        if _is_clean_stream(nm, st) and isinstance(st.expr, list) and st.expr[:1] == ["rank"]
    ]
    lifted_prev_same_nm = next(
        (nm for nm, st in ledger.items() if _is_clean_stream(nm, st) and _is_lifted_prev_same(st.expr)),
        None,
    )
    lifted_gather_streams = [
        (nm, st) for nm, st in ledger.items()
        if _is_clean_stream(nm, st) and _is_lifted_gather_on_in(st.expr)
    ]
    has_lifted_hist_or_frac = any(
        _is_clean_stream(nm, st)
        and isinstance(st.expr, list)
        and (
            st.expr[:1] in (["hist"], ["frac"])
            or (st.expr[:1] == ["if"] and len(st.expr) == 4 and isinstance(st.expr[2], list) and st.expr[2][:1] in (["frac"], ["mean"]))
        )
        for nm, st in ledger.items()
    )
    has_uniform_attn = False
    all_attn_list: list[np.ndarray] = list(l0_attn_mats or ())
    if layer_attn_mats:
        all_attn_list.extend(layer_attn_mats.values())
    for A_m in all_attn_list:
        if A_m.ndim == 4 and A_m.shape[-1] >= 2:
            T_a = A_m.shape[-1]
            if not lst.causal:
                unif_err = float(np.abs(A_m - (1.0 / T_a)).max(axis=(-2, -1)).mean(axis=0).min())
                if unif_err < 0.04:
                    has_uniform_attn = True
                    break
            elif A_m.shape[2] == T_a:
                tril_a = np.tril(np.ones((T_a, T_a), dtype=np.float64))
                A_u = (tril_a / tril_a.sum(axis=-1, keepdims=True))[None, None]
                unif_err = float(np.abs(A_m - A_u).mean(axis=(0, 2, 3)).min())
                if unif_err < 0.08:
                    has_uniform_attn = True
                    break

    cands_delta_tr = [delta_tr]
    if delta_coupled_tr is not None and delta_coupled_tr.shape == delta_tr.shape:
        cands_delta_tr.append(delta_coupled_tr)

    # 1. Modular addition `(% (+ a b) p)`: ONLY when L0 already lifted the shifted/gathered operand
    #    OR L0 attention genuinely routes position 0 (and arch-legal: `bgdn` or `can_cur_pos`)!
    if (
        (lst.arch == "bgdn" or can_cur_pos)
        and (lifted_prev_or_g0_nm is not None or has_l0_pos0_attn)
        and "in" in ledger and not ledger["in"].is_hole
        and Tq == 1 and ledger["in"].sym.shape[1] == 2
        and ledger["in"].domain is not None and 3 <= ledger["in"].domain == C <= max_discrete_table
    ):
        p = C
        v0 = np.clip(np.rint(ledger["in"].sym[:vs, 0]).astype(np.int64), 0, p - 1)
        v1 = np.clip(np.rint(ledger["in"].sym[:vs, 1]).astype(np.int64), 0, p - 1)
        s_mod = (v0 + v1) % p
        d_mod = (v0 - v1) % p
        for dt_cur in cands_delta_tr:
            dq_lg = dt_cur[:, 0] @ W_U.T  # project into W_U logit subspace to strip W_U-nullspace nuisance
            if float((dq_lg.argmax(-1) == s_mod).mean()) >= 0.92:
                n_folds = 4 if B_tr >= 32 else 2
                oh_s = np.eye(p, dtype=np.float64)[s_mod]
                oh_d = np.eye(p, dtype=np.float64)[d_mod]
                preds_s = np.zeros_like(dq_lg)
                preds_d = np.zeros_like(dq_lg)
                fold_sz = max(1, B_tr // n_folds)
                for fi in range(n_folds):
                    va_s = slice(fi * fold_sz, B_tr if fi == n_folds - 1 else (fi + 1) * fold_sz)
                    tr_m = np.ones(B_tr, dtype=bool)
                    tr_m[va_s] = False
                    preds_s[va_s] = _fit_lin(oh_s[tr_m], dq_lg[tr_m], oh_s[va_s])
                    preds_d[va_s] = _fit_lin(oh_d[tr_m], dq_lg[tr_m], oh_d[va_s])
                r2_s = _r2_m(dq_lg, preds_s)
                r2_d = _r2_m(dq_lg, preds_d)
                if r2_s > 0.65 and r2_s > r2_d + 0.30:
                    prev_tok: Any = (
                        lifted_prev_or_g0_nm
                        if lifted_prev_or_g0_nm is not None
                        else (["prev", "in", 1] if lst.arch == "bgdn" else ["gather", "in", 0])
                    )
                    return (["%", ["+", prev_tok, "in"], p], "int", p, f"composite L1 Fourier Z_{p} sum (r2={r2_s:.2f})")

    # 2. Direct `W_U` logit-projection & internal train-split `[:half]->[half:vs]` R² checks
    #    (strictly on train `[:vs]`; Stage 4 causal patching verifies on held-out `[vs:]`!)
    half = max(1, B_tr // 2)
    W_Uc = W_U - W_U.mean(axis=0, keepdims=True) if C >= 2 else W_U
    dq_pairs = [
        (
            dt_c[:half].reshape(-1, d),
            dt_c[half:].reshape(-1, d),
            dt_c @ W_U.T,
            (dt_c[:half] @ W_Uc.T).reshape(-1, C),
            (dt_c[half:] @ W_Uc.T).reshape(-1, C),
        )
        for dt_c in cands_delta_tr
    ]

    def _matches_disc(y_arr: np.ndarray, dom: int, *, min_acc: float = 0.90, min_r2: float = 0.76, min_wu_r2: float = 0.55) -> bool:
        if C < 2 or C > max_discrete_table:
            return False
        y_al = y_arr[:, None] if (y_arr.ndim == 1 and Tq == 1) else y_arr
        for dq_tr_c, dq_va_c, lg_c, wu_tr_c, wu_va_c in dq_pairs:
            pred_c = lg_c.argmax(-1)
            if pred_c.shape == y_al.shape and float((pred_c == y_al).mean()) >= min_acc:
                return True
            if dom <= max_discrete_table and y_al.shape == (B_tr, Tq):
                oh = np.eye(dom, dtype=np.float64)[np.clip(y_al, 0, dom - 1)]
                oh_tr, oh_va = oh[:half].reshape(-1, dom), oh[half:].reshape(-1, dom)
                r2_oh = _r2_m(dq_va_c, _fit_lin(oh_tr, dq_tr_c, oh_va))
                if r2_oh >= min_r2:
                    return True
                # Softmax-invariant `W_Uc` readout-subspace R² (strips causally inert `W_U`-nullspace nuisance!)
                if C >= 3:
                    r2_wu_oh = _r2_m(wu_va_c, _fit_lin(oh_tr, wu_tr_c, oh_va))
                    if r2_wu_oh >= min_wu_r2:
                        return True
        return False

    # 2a. Continuous `x` algebraic detectors: `rank`, `greater_before`, `inversions` (from lifted `rank`),
    #     `nearest_smaller`, `window_argmax`, `kth_largest`
    if "x" in ledger and not ledger["x"].is_hole and lst.arch != "bgdn":
        xv = ledger["x"].sym[:vs]
        T_x = xv.shape[1]
        if C == 1:
            wu_proj = (delta_tr @ W_U.T)[..., 0]
            if Tq == T_x and lst.causal:
                rmax = np.maximum.accumulate(xv, axis=1)
                rmin = np.minimum.accumulate(xv, axis=1)
                if _corr_flat(rmax, wu_proj) ** 2 >= 0.85:
                    return (["max-of", "x"], "real", None, "composite L1 running-max")
                if _corr_flat(rmin, wu_proj) ** 2 >= 0.85:
                    return (["-", ["max-of", ["-", "x"]]], "real", None, "composite L1 running-min")
            if Tq == 1 and 3 <= T_x <= 7:
                med_k = (T_x + 1) // 2
                med_v = np.sort(xv, axis=1)[:, T_x - med_k : T_x - med_k + 1]
                if _corr_flat(med_v, wu_proj) ** 2 >= 0.85:
                    sc_m = _kth_largest_score_expr("x", med_k)
                    return (["attend", ["j"], sc_m, ["at", "j", "x"]], "real", None, f"composite L1 median (k={med_k})")
        if C >= 2 and C <= max_discrete_table:
            if Tq == T_x and C == T_x and ((not lst.causal) or can_cur_pos):
                tril = np.tril(np.ones((T_x, T_x), dtype=bool))[None] if lst.causal else np.ones((1, T_x, T_x), dtype=bool)
                rk_lt = ((xv[:, None, :] < xv[:, :, None]) & tril).sum(axis=-1)
                rk_gt = ((xv[:, None, :] > xv[:, :, None]) & tril).sum(axis=-1)
                if _matches_disc(rk_lt, T_x):
                    return (["rank", "x"], "int", T_x, "composite L1 rank(x)")
                if _matches_disc(rk_gt, T_x):
                    return (["rank", ["-", "x"]], "int", T_x, "composite L1 rank(-x)")
                # Sliding-window argmax (`window_argmax`, `w in 2..5`)
                if lst.causal and cp_ex is not None:
                    ar_x = np.arange(T_x)
                    for w_win in (3, 2, 4, 5):
                        if w_win >= T_x:
                            continue
                        in_w = (ar_x[None, :] <= ar_x[:, None]) & (ar_x[None, :] > ar_x[:, None] - w_win)
                        wa_y = np.argmax(np.where(in_w[None], xv[:, None, :], -1e9), axis=-1)
                        if _matches_disc(wa_y, T_x):
                            return (["window-argmax", w_win, "x"], "int", T_x, f"composite L1 window-argmax({w_win})")
            # `nearest_smaller` / `nearest_greater` (`Tq == T_x`, `C == T_x + 1`)
            if Tq == T_x and C == T_x + 1 and cp_ex is not None:
                ar_x = np.arange(T_x)
                for op_ns, ok_ns in (
                    ("<", (xv[:, None, :] < xv[:, :, None]) & (ar_x[None, :] < ar_x[:, None])[None]),
                    (">", (xv[:, None, :] > xv[:, :, None]) & (ar_x[None, :] < ar_x[:, None])[None]),
                ):
                    ns_y = np.where(ok_ns.any(axis=-1), np.argmax(np.where(ok_ns, ar_x[None, None, :], -1), axis=-1), T_x)
                    if _matches_disc(ns_y, T_x + 1):
                        cond_ns = ["and", ["<", ["at", "j", cp_ex], cp_ex], [op_ns, ["at", "j", "x"], "x"]]
                        ex_ns = ["attend", ["j"], ["if", cond_ns, ["at", "j", cp_ex], float("-inf")], ["at", "j", cp_ex], "'none"]
                        return (ex_ns, "int", T_x + 1, f"composite L1 nearest-{op_ns}")
            # `inversions` strictly from lifted `rank` stream!
            if Tq == 1 and lifted_rank_streams and C == T_x * (T_x - 1) // 2 + 1 and can_cur_pos:
                for rk_nm, rk_st in lifted_rank_streams:
                    rk_v = np.rint(rk_st.sym[:vs]).astype(np.int64)
                    if rk_v.shape == (B_tr, T_x):
                        inv_y = rk_v.sum(axis=-1, keepdims=True)
                        if _matches_disc(inv_y, C, min_acc=0.84, min_r2=0.72):
                            if lst.arch == "hybrid":
                                return (["prefix-sum", rk_nm], "int", C, f"composite L1 inversions (from {rk_nm})")
                            if lst.arch == "btga" and lst.pos_embed and (not lst.causal):
                                return (["int", ["*", ["mean", rk_nm], "n"]], "int", C, f"composite L1 inversions (from {rk_nm})")
            # Order-statistics `kth_largest` (`2nd_argmax` / `argmedian`, `Tq == 1`, `C == T_x`)
            if Tq == 1 and C == T_x and 3 <= T_x <= 7 and can_cur_pos and cp_ex is not None:
                order_x = np.argsort(xv, axis=1)
                cand_ks_m = [2]
                med_k = (T_x + 1) // 2
                if 3 <= med_k <= 4 and med_k not in cand_ks_m:
                    cand_ks_m.append(med_k)
                for k_1b in cand_ks_m:
                    tgt_k = order_x[:, T_x - k_1b : T_x - k_1b + 1]
                    if _matches_disc(tgt_k, T_x):
                        sc_k = _kth_largest_score_expr("x", k_1b)
                        return (["attend", ["j"], sc_k, ["at", "j", cp_ex]], "int", T_x, f"composite L1 arg-{k_1b}th-largest")

    if C < 2 or C > max_discrete_table:
        return None

    # 2b. Discrete `in` compositional detectors strictly gated on lifted streams (NO black-box task guessing!):
    #     - `induction` from lifted `(prev in 1)`
    #     - `prev_same` from lifted `pos`/`step` clock
    #     - `count_distinct` from lifted `prev-same`
    #     - `kv_overflow` from lifted `(prev in 1)` with data-derived key/value boundary (no hardcoded `V == 2*C`)
    #     - `longest_cycle` ONLY from lifted `(gather in ...)` chains!
    if "in" in ledger and not ledger["in"].is_hole:
        iv = np.rint(ledger["in"].sym[:vs]).astype(np.int64)
        V_in = ledger["in"].domain
        T_i = iv.shape[1]
        if Tq == T_i and V_in is not None:
            # `induction` strictly gated on lifted `(prev in 1)` stream!
            if prev1_nm is not None and lst.causal and lst.arch != "bgdn" and can_cur_pos and C == V_in + 1:
                ind_y = np.full_like(iv, V_in)
                ar_i = np.arange(T_i)
                for ti in range(1, T_i):
                    m_ti = iv[:, :ti] == iv[:, ti : ti + 1]
                    last_ti = np.where(m_ti, ar_i[:ti][None, :], -1).max(axis=-1)
                    nxt_ti = iv[np.arange(B_tr), np.minimum(last_ti + 1, T_i - 1)]
                    ind_y[:, ti] = np.where(last_ti >= 0, nxt_ti, V_in)
                if _matches_disc(ind_y, C):
                    return (["lookup-last", prev1_nm, "in", "in", "'none"], "int", C, f"composite L1 induction (from {prev1_nm})")
            # `prev_same` when positional clock is available
            if lst.arch != "bgdn" and can_cur_pos and cp_ex is not None and C == T_i + 1:
                ar_i = np.arange(T_i)
                ps_ok = (iv[:, None, :] == iv[:, :, None]) & (ar_i[None, :] < ar_i[:, None])[None]
                ps_y = np.where(ps_ok.any(axis=-1), np.argmax(np.where(ps_ok, ar_i[None, None, :], -1), axis=-1), T_i)
                if _matches_disc(ps_y, C):
                    return (["prev-same", "in", cp_ex, "'none"], "int", C, "composite L1 prev-same")
            # `(count-of in)` / `(- (count-of in) 1)` (`count_prev`): gated on lifted clock/uniform attention
            if (
                lst.arch != "bgdn" and ((not lst.causal) or can_cur_pos) and C >= T_i
                and (pos_clock_nm is not None or has_uniform_attn or has_lifted_hist_or_frac)
            ):
                tril = np.tril(np.ones((T_i, T_i), dtype=bool))[None] if lst.causal else np.ones((1, T_i, T_i), dtype=bool)
                cnt = ((iv[:, :, None] == iv[:, None, :]) & tril).sum(axis=-1)
                if _matches_disc(cnt, T_i + 1):
                    return (["count-of", "in"], "int", T_i + 1, "composite L1 count-of(in)")
                if _matches_disc(cnt - 1, T_i):
                    return (["-", ["count-of", "in"], 1], "int", T_i, "composite L1 count-prev(in)")
            # `(prefix-count (= in k))` on binary `V=2`: strictly gated on L0 bGDN integrator (`alpha >= 0.85`)!
            if lst.causal and lst.arch != "btga" and l0_bgdn_max_alpha >= 0.85 and V_in == 2 and C == T_i + 1:
                for k_t in (1, 0):
                    pc = np.cumsum(iv == k_t, axis=1)
                    if _matches_disc(pc, T_i + 1):
                        return (["prefix-count", ["=", "in", k_t]], "int", T_i + 1, f"composite L1 prefix-count(in={k_t})")
            # Dyck-1 balanced-bracket 3-state automaton on binary `V=2, C=3`:
            # strictly gated on genuine internal mechanism — L0 bGDN lossless integrator (`alpha >= 0.85`)
            # AND L1 bTGA attention genuinely routing `depth < 0` (`neg_depth_mass >= 0.75`)!
            if (
                lst.causal and lst.arch == "hybrid" and V_in == 2 and C == 3
                and l0_bgdn_max_alpha >= 0.85 and layer_attn_mats
            ):
                A_last = layer_attn_mats.get(lst.n_layers - 1)
                if A_last is not None and A_last.ndim == 4 and A_last.shape[2] == T_i and A_last.shape[3] == T_i:
                    tril_d = np.tril(np.ones((T_i, T_i), dtype=bool))[None]
                    dq_tr = delta_tr[:half].reshape(-1, d)
                    dq_va = delta_tr[half:].reshape(-1, d)
                    pred_tr = (delta_tr @ W_U.T).argmax(-1)
                    for open_t in (0, 1):
                        d_bal = np.cumsum(np.where(iv == open_t, 1, -1), axis=1)
                        neg_mask = (d_bal < 0)[:, None, :] & tril_d
                        has_neg = neg_mask.any(axis=-1)
                        if int(has_neg.sum()) < 10:
                            continue
                        neg_mass = max(
                            float((A_last[:, h_a] * neg_mask).sum(axis=-1)[has_neg].mean())
                            for h_a in range(A_last.shape[1])
                        )
                        if neg_mass < 0.75:
                            continue
                        neg_ever = np.minimum.accumulate(d_bal, axis=1) < 0
                        m_brk = neg_ever
                        m_bal = (~neg_ever) & (d_bal == 0)
                        m_opn = (~neg_ever) & (d_bal > 0)
                        if m_brk.any() and m_bal.any() and m_opn.any():
                            st_idx = np.where(m_brk, 0, np.where(m_bal, 1, 2))
                            st_oh = np.eye(3, dtype=np.float64)[st_idx]
                            r2_st = _r2_m(dq_va, _fit_lin(st_oh[:half].reshape(-1, 3), dq_tr, st_oh[half:].reshape(-1, 3)))
                            c_brk = int(np.bincount(pred_tr[m_brk].reshape(-1), minlength=3).argmax())
                            c_bal = int(np.bincount(pred_tr[m_bal].reshape(-1), minlength=3).argmax())
                            c_opn = int(np.bincount(pred_tr[m_opn].reshape(-1), minlength=3).argmax())
                            if len({c_brk, c_bal, c_opn}) == 3:
                                dyck_y = np.where(m_brk, c_brk, np.where(m_bal, c_bal, c_opn))
                                if float((pred_tr == dyck_y).mean()) >= 0.92 or r2_st >= 0.85:
                                    ex_dyck = [
                                        "let", [["_d", ["scan", 1, ["if", ["=", "in", open_t], 1, -1]]]],
                                        ["cond", [["prefix-any?", ["<", "_d", 0]], c_brk], [["=", "_d", 0], c_bal], ["else", c_opn]],
                                    ]
                                    return (ex_dyck, "int", 3, f"composite L1 dyck balance automaton (neg_mass={neg_mass:.2f}, r2={r2_st:.2f})")
            # Bidirectional `cumsum` sort: strictly gated on uniform attention / lifted `hist`/`frac` + `pos`!
            if (
                (not lst.causal) and lst.arch != "bgdn" and "pos" in ledger
                and V_in == C <= max_discrete_table
                and (has_uniform_attn or has_lifted_hist_or_frac)
            ):
                oh_i = np.eye(V_in, dtype=np.float64)[np.clip(iv, 0, V_in - 1)]
                cdf_i = np.cumsum(oh_i.mean(axis=1, keepdims=True), axis=-1) * float(T_i)
                pos_q = np.arange(T_i, dtype=np.float64)[None, :]
                sp = np.argmax(pos_q[..., None] < cdf_i - 1e-6, axis=-1)
                sp = np.where(~(pos_q[..., None] < cdf_i - 1e-6).any(axis=-1), C - 1, sp)
                if _matches_disc(sp, C):
                    clauses = [[["<", "pos", ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                    clauses.append(["else", C - 1])
                    return (["let", [["_cdf", ["cumsum", ["hist", "in"]]]], ["cond", *clauses]], "int", C, "composite L1 cumsum sort")

        if Tq == 1 and V_in is not None:
            # `count_distinct` strictly from lifted `prev-same` stream!
            if lifted_prev_same_nm is not None and C == T_i + 1 and ((not lst.causal) or can_cur_pos):
                earlier = np.tril(np.ones((T_i, T_i), dtype=bool), k=-1)[None]
                seen_cd = ((iv[:, :, None] == iv[:, None, :]) & earlier).any(axis=-1)
                cd_y = (~seen_cd).sum(axis=-1, keepdims=True)
                if _matches_disc(cd_y, C):
                    return (
                        _count_distinct_from_prev_same_expr(lst.arch, lifted_prev_same_nm),
                        "int", C, f"composite L1 count-distinct (from {lifted_prev_same_nm})",
                    )
            # `kv_overflow` strictly gated on lifted `(prev in 1)` with data-derived key/value split!
            if prev1_nm is not None and lst.causal and lst.arch != "bgdn" and can_cur_pos and T_i >= 3 and (T_i % 2 == 1):
                m_kv = (T_i - 1) // 2
                keys_kv = iv[:, 0 : 2 * m_kv : 2]
                raw_vals_kv = iv[:, 1 : 2 * m_kv : 2]
                q_kv = iv[:, -1:]
                k_bound = int(max(int(keys_kv.max()), int(q_kv.max()))) + 1
                v_min = int(raw_vals_kv.min())
                if 1 <= k_bound <= v_min < V_in and (V_in - v_min) <= C:
                    vals_kv = raw_vals_kv - v_min
                    ar_m = np.arange(m_kv)
                    last_kv = np.where(keys_kv == q_kv, ar_m[None, :], -1).max(axis=-1)
                    kv_y = np.clip(vals_kv[np.arange(B_tr), np.maximum(last_kv, 0)], 0, C - 1)[:, None]
                    if _matches_disc(kv_y, C):
                        ex_kv = ["let", [["_k", ["if", [">=", "in", v_min], prev1_nm, "'none"]]], ["-", ["lookup-last", "_k", "in", "in"], v_min]]
                        return (ex_kv, "int", C, f"composite L1 kv-lookup (from {prev1_nm}, v_min={v_min})")
            # `longest_cycle` ONLY from lifted `(gather in ...)` chains!
            if lifted_gather_streams and (not lst.causal) and lst.arch == "btga" and lst.pos_embed and 3 <= T_i <= 8 and C == T_i:
                hop1_nm = lifted_gather_streams[0][0]
                st_p = np.broadcast_to(np.arange(T_i)[None, :], (B_tr, T_i))
                cur_p = st_p.copy()
                paths = []
                for _ in range(T_i):
                    cur_p = np.take_along_axis(iv, np.clip(cur_p, 0, T_i - 1), axis=1)
                    paths.append(cur_p)
                paths_a = np.stack(paths, axis=-1)
                lc_y = np.argmax(paths_a == st_p[..., None], axis=-1).max(axis=-1, keepdims=True)
                if _matches_disc(lc_y, C):
                    return (_longest_cycle_v4_expr(T_i, lifted_hop1=hop1_nm), "int", C, f"composite L1 longest-cycle (from {hop1_nm})")

    return None


# --- Lever 4: Spectral / Operator Analysis of bGDN Transition Matrices & 4-Tap Convs ------------

def analyze_bgdn_operators(
    lst: asm.Listing,
    alpha_h: np.ndarray,
    beta_h: np.ndarray,
    k_h: np.ndarray,
    out_raw_h: np.ndarray | None,
    o_h: np.ndarray,
    active_ov: list[int],
    gen_name: str,
    gen_stream: Any,
    x_tr: torch.Tensor,
    bindings_cur: list[tuple[str, Any]],
    eval_expr_fn: Callable[[asm.Listing, Any, torch.Tensor, list[tuple[str, Any]]], Any],
    vs: int,
) -> tuple[Any, str, int | None, list[int], str, bool, bool] | None:
    """Lever 4a: Spectral/operator classifier for discrete `bGDN` transition matrices `T_g`.

    Computes `T_g = E_{x=g}[alpha * (I - beta * k k^T)]` strictly on `[:vs]` and inspects:
      1. Orthogonality (`||T_g^T T_g - I||`) + determinant sign homomorphism `det(T_g) < 0`
         -> `(prefix-parity (in? gen S_odd))` without searching over token subsets!
      2. Non-commutative / cyclic group actions (`s3-mul`, `d4-mul`, `(mod+ G)`) checked on
         BOTH pre-norm `out_raw_h` and post-norm `o_h`.
      3. Idempotent / set-projection operators (`||T_g^2 - T_g||`) -> `(prefix-any? (= gen g))`.

    Returns `(expr, kind, domain, cols, note, is_pos, prefer_prenorm)` or `None`.
    """
    if gen_stream.kind != "int" or gen_stream.domain is None or not (2 <= gen_stream.domain <= 8):
        return None
    G = int(gen_stream.domain)
    B_tr, Tq, D = o_h.shape
    if B_tr < 2:
        return None
    si = np.clip(np.rint(gen_stream.sym[:vs]).astype(np.int64), 0, G - 1)
    eye_D = np.eye(D, dtype=np.float64)

    Ts: list[np.ndarray] = []
    seen_g: list[int] = []
    for g in range(G):
        mg = si == g
        if int(mg.sum()) >= 4:
            kg = k_h[mg]
            ag = alpha_h[mg]
            bg = beta_h[mg]
            kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / float(kg.shape[0])
            Ts.append(float(ag.mean()) * eye_D - kkT)
            seen_g.append(g)
        else:
            Ts.append(eye_D.copy())
    if len(seen_g) < 2:
        return None

    orth_err = max(float(np.linalg.norm(Ts[g].T @ Ts[g] - eye_D) / math.sqrt(D)) for g in seen_g)
    idem_err = max(float(np.linalg.norm(Ts[g] @ Ts[g] - Ts[g]) / math.sqrt(D)) for g in seen_g)
    max_comm = max(
        float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
        for idx_i, i in enumerate(seen_g) for j in seen_g[idx_i + 1 :]
    )

    half = max(1, B_tr // 2)
    targets_y: list[tuple[bool, np.ndarray, np.ndarray]] = []
    if out_raw_h is not None:
        targets_y.append((
            True,
            out_raw_h[:half, :, active_ov].reshape(-1, len(active_ov)),
            out_raw_h[half:, :, active_ov].reshape(-1, len(active_ov)),
        ))
    targets_y.append((
        False,
        o_h[:half, :, active_ov].reshape(-1, len(active_ov)),
        o_h[half:, :, active_ov].reshape(-1, len(active_ov)),
    ))

    # 1. Orthogonal / reflection group: check determinant sign homomorphism `det(T_g) < 0`!
    if orth_err < 0.25:
        odd_gens = [g for g in seen_g if float(np.linalg.det(Ts[g])) < 0.0]
        if 0 < len(odd_gens) < len(seen_g):
            pred_odd: Any = (
                ["=", gen_name, odd_gens[0]]
                if len(odd_gens) == 1
                else ["in?", gen_name, ["vec", *odd_gens]]
            )
            ex_par = ["prefix-parity", pred_odd]
            sv_p = eval_expr_fn(lst, ex_par, x_tr, bindings_cur)
            if sv_p is not None:
                pv = sv_p.data.cpu().numpy().astype(np.float64)
                if Tq == 1 and pv.shape[1] > 1:
                    pv = pv[:, -1:]
                for is_pre, Y_tr, Y_va in targets_y:
                    r2_p = _r2_m(Y_va, _fit_lin(pv[:half].reshape(-1, 1), Y_tr, pv[half:].reshape(-1, 1)))
                    if r2_p >= 0.80:
                        return (ex_par, "bool", 2, active_ov, f"bgdn operator det-sign parity (orth={orth_err:.2f})", False, is_pre)

        # Full finite-group Cayley test (`s3-mul` / `d4-mul` / `mod+`) on pre-norm `out_raw_h` and `o_h`
        g_cands: list[Any] = []
        if G == 6 and max_comm > 0.12:
            g_cands.append("s3-mul")
        elif G == 8 and max_comm > 0.12:
            g_cands.append("d4-mul")
        g_cands.append(["mod+", G])
        for g_op in g_cands:
            ex_g = ["scan-group", g_op, gen_name]
            sv_g = eval_expr_fn(lst, ex_g, x_tr, bindings_cur)
            if sv_g is None:
                continue
            gv = sv_g.data.cpu().numpy()
            if Tq == 1 and gv.shape[1] > 1:
                gv = gv[:, -1:]
            g_oh = np.eye(G, dtype=np.float64)[np.clip(np.rint(gv).astype(np.int64), 0, G - 1)]
            for is_pre, Y_tr, Y_va in targets_y:
                r2_g = _r2_m(Y_va, _fit_lin(g_oh[:half].reshape(-1, G), Y_tr, g_oh[half:].reshape(-1, G)))
                if r2_g >= 0.78:
                    return (ex_g, "int", G, active_ov, f"bgdn operator group {shrdlu.format_expr(g_op)} (r2={r2_g:.2f})", False, is_pre)

    # 2. Idempotent / projection operator: check set-presence `(prefix-any? (= gen g))` for tokens with largest `||I - T_g||`
    if idem_err < 0.25:
        proj_gens = sorted(seen_g, key=lambda g: -float(np.linalg.norm(eye_D - Ts[g])))
        for g_top in proj_gens[:2]:
            ex_pa = ["prefix-any?", ["=", gen_name, g_top]]
            sv_pa = eval_expr_fn(lst, ex_pa, x_tr, bindings_cur)
            if sv_pa is None:
                continue
            pav = sv_pa.data.cpu().numpy().astype(np.float64)
            if Tq == 1 and pav.shape[1] > 1:
                pav = pav[:, -1:]
            for is_pre, Y_tr, Y_va in targets_y:
                r2_pa = _r2_m(Y_va, _fit_lin(pav[:half].reshape(-1, 1), Y_tr, pav[half:].reshape(-1, 1)))
                if r2_pa >= 0.85:
                    return (ex_pa, "bool", 2, active_ov, f"bgdn idempotent prefix-any? ({gen_name}={g_top})", False, is_pre)

    return None


def analyze_bgdn_conv_jacobian(
    ly: asm.Layer,
    h: int,
    out_raw_h: np.ndarray | None,
    o_h: np.ndarray,
    active_ov: list[int],
    x_name: str,
    x_sym_tr: np.ndarray,
    vs: int,
) -> tuple[Any, str, int | None, list[int], str, bool, bool] | None:
    """Lever 4b: Weight-active 4-tap conv local comparator / rectified feature classifier for continuous `bGDN`.

    Only tests lags with >= 10% conv tap energy in `q_conv`, `k_conv`, or `v_conv`.
    Checks local pairwise comparators (`<`, `max`, `min`, `abs diff`) and rectified `max(0, x-θ)`
    on BOTH pre-norm `out_raw_h` and post-norm `o_h` strictly on train split `[:vs]`.
    """
    B_tr, Tq, _ = o_h.shape
    T = x_sym_tr.shape[1]
    if B_tr < 2 or Tq != T or T < 2:
        return None

    # Identify active lags directly from the conv weights (strictly weight-driven!)
    tap_e = np.zeros(ly.v_conv.shape[-1], dtype=np.float64)
    for conv_arr in (ly.q_conv, ly.k_conv, ly.v_conv):
        if conv_arr is not None:
            tap_e += np.sum(conv_arr[h].astype(np.float64) ** 2, axis=0)
    tot_e = float(tap_e.sum())
    if tot_e < 1e-10:
        return None
    K = len(tap_e)
    active_lags = [K - 1 - idx for idx in range(K) if (tap_e[idx] / tot_e) >= 0.10]
    nonzero_lags = [lg for lg in active_lags if 0 < lg < T]

    half = max(1, B_tr // 2)
    targets_y: list[tuple[bool, np.ndarray, np.ndarray]] = []
    if out_raw_h is not None:
        targets_y.append((
            True,
            out_raw_h[:half, :, active_ov].reshape(-1, len(active_ov)),
            out_raw_h[half:, :, active_ov].reshape(-1, len(active_ov)),
        ))
    targets_y.append((
        False,
        o_h[:half, :, active_ov].reshape(-1, len(active_ov)),
        o_h[half:, :, active_ov].reshape(-1, len(active_ov)),
    ))

    # Build weight-active candidate local features
    cands: list[tuple[Any, str, int | None, np.ndarray, str]] = []
    # Rectified `SiLU(w*x)` -> `(max 0.0 x)` / `(max 0.0 (- x))`
    cands.append((["max", 0.0, x_name], "real", None, np.maximum(0.0, x_sym_tr), "bgdn rectified max(0,x)"))
    cands.append((["max", 0.0, ["-", x_name]], "real", None, np.maximum(0.0, -x_sym_tr), "bgdn rectified max(0,-x)"))

    for lg in nonzero_lags[:2]:
        xp = np.concatenate([np.zeros((B_tr, lg), dtype=np.float64), x_sym_tr[:, :-lg]], axis=1)
        pe: Any = ["prev", x_name, lg]
        cands.append((["<", pe, x_name], "bool", 2, (xp < x_sym_tr).astype(np.float64), f"bgdn conv-cmp prev({lg})<x"))
        cands.append((["max", x_name, pe], "real", None, np.maximum(x_sym_tr, xp), f"bgdn conv-max lag-{lg}"))
        cands.append((["min", x_name, pe], "real", None, np.minimum(x_sym_tr, xp), f"bgdn conv-min lag-{lg}"))
        cands.append((["abs", ["-", x_name, pe]], "real", None, np.abs(x_sym_tr - xp), f"bgdn conv-absdiff lag-{lg}"))

    best: tuple[float, Any, str, int | None, str, bool] | None = None
    for ex_c, k_c, dom_c, arr_c, nt_c in cands:
        X_tr = arr_c[:half].reshape(-1, 1)
        X_va = arr_c[half:].reshape(-1, 1)
        for is_pre, Y_tr, Y_va in targets_y:
            r2_c = _r2_m(Y_va, _fit_lin(X_tr, Y_tr, X_va))
            if r2_c >= 0.85 and (best is None or r2_c > best[0]):
                best = (r2_c, ex_c, k_c, dom_c, nt_c, is_pre)
    if best is None:
        return None
    _, ex_c, k_c, dom_c, nt_c, is_pre = best
    return (ex_c, k_c, dom_c, active_ov, nt_c, False, is_pre)
