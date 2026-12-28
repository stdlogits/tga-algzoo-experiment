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
from .types import _collect_refs, _eval_expr_on_env


def _build_ledger_env(
    ledger: dict[str, Any],
    x_tr: torch.Tensor,
    vs: int,
) -> dict[str, shrdlu.StreamVal]:
    """Build a cached `initial_env` mapping non-hole ledger streams to `StreamVal` tensors on `[:vs]`."""
    dev = x_tr.device
    float_dt = torch.float32 if dev.type == "mps" else torch.float64
    T = int(x_tr.shape[1])
    env_tr: dict[str, shrdlu.StreamVal] = {}
    for nm, st in ledger.items():
        if nm in ("in", "x", "pos", "one") or getattr(st, "is_hole", False) or getattr(st, "is_feeder", False):
            continue
        if st.kind == "dict" or st.sym.ndim not in (2, 3):
            continue
        if st.sym.shape[0] < vs or st.sym.shape[1] != T:
            continue
        arr = st.sym[:vs]
        isn: torch.Tensor | None = None
        if st.is_none is not None:
            if st.is_none.shape[0] < vs or st.is_none.shape[1] != T:
                continue
            isn = torch.as_tensor(st.is_none[:vs], dtype=torch.bool, device=dev)
        if st.kind == "int":
            safe_arr = np.where(st.is_none[:vs], 0, np.rint(np.nan_to_num(arr))) if st.is_none is not None else np.rint(np.nan_to_num(arr))
            data = torch.as_tensor(safe_arr.astype(np.int64), dtype=torch.long, device=dev)
            env_tr[nm] = shrdlu.StreamVal(data, "int", is_none=isn, domain=st.domain)
        elif st.kind == "bool":
            data = torch.as_tensor(arr > 0.5, dtype=torch.bool, device=dev)
            env_tr[nm] = shrdlu.StreamVal(data, "bool", is_none=isn, domain=2)
        elif st.kind == "vec" and arr.ndim == 3:
            data = torch.as_tensor(arr, dtype=float_dt, device=dev)
            env_tr[nm] = shrdlu.StreamVal(data, "vec", is_none=isn, domain=st.domain, elem="real")
        else:
            data = torch.as_tensor(arr, dtype=float_dt, device=dev)
            env_tr[nm] = shrdlu.StreamVal(data, "real", is_none=isn, domain=st.domain)
    return env_tr


def _eval_expr_cached(
    lst: asm.Listing,
    expr: Any,
    x_tr: torch.Tensor,
    bindings_cur: list[tuple[str, Any]],
    env_tr: dict[str, shrdlu.StreamVal] | None,
) -> shrdlu.StreamVal | None:
    """Evaluate `expr` using cached `initial_env=env_tr`, falling back to `bindings_cur` only if needed."""
    if env_tr is not None:
        binding_names = {nm for nm, _ in bindings_cur}
        if not binding_names:
            return _eval_expr_on_env(lst, expr, x_tr, [], initial_env=env_tr)
        refs: set[str] = set()
        _collect_refs(expr, refs)
        if (refs & binding_names).issubset(env_tr.keys()):
            return _eval_expr_on_env(lst, expr, x_tr, [], initial_env=env_tr)
    return _eval_expr_on_env(lst, expr, x_tr, bindings_cur)


def _infer_kv_write_candidates(
    iv: np.ndarray,
    V_in: int,
    *,
    beta_arr: np.ndarray | None = None,
    A_h_last: np.ndarray | None = None,
    w_k_embed_norms: np.ndarray | None = None,
    w_v_embed_norms: np.ndarray | None = None,
    prev1_expr: Any | None = None,
) -> list[tuple[Any, int | None, str]]:
    """Mechanistically infer KV value-write predicates `(write_pred, v_cut, source_tag)` without assuming `T % 2 == 1`.

    Inspects (in priority order):
    1. Model write-gate `beta` (when sparse `0.10 <= mean(beta > 0.5) <= 0.70`), deriving a token-domain
       threshold `(>= in cut)` / `(< in cut)` directly from which tokens trigger `beta > 0.5`.
    2. Lifted `prev1` guard `(if (>= in cut) (prev in 1) ...)` if already extracted upstream.
    3. `bTGA` attention-focused value tokens (`A_h[:, 0]` where `max_j A_h >= 0.70`).
    4. Embedding-projected `||W_v e_v|| / ||W_k e_v||` token-domain norm split.
    5. Position-agnostic query-to-context domain split (`cut = max(q) + 1`, requiring value tokens `>= cut`
       to occur in `t >= 1` and be preceded by `< cut` at `>= 95%` rate — works for ANY odd or even `T >= 3`).
    """
    B_tr, T = iv.shape
    if B_tr < 2 or T < 3 or V_in < 4:
        return []
    out: list[tuple[Any, int | None, str]] = []
    seen_keys: set[str] = set()

    def _add(pred: Any, cut: int | None, tag: str) -> None:
        k_s = shrdlu.format_expr(pred)
        if k_s not in seen_keys:
            seen_keys.add(k_s)
            out.append((pred, cut, tag))

    def _try_threshold_from_mask(mask_2d: np.ndarray, tag_prefix: str) -> None:
        frac_on = float(mask_2d.mean())
        if not (0.10 <= frac_on <= 0.70):
            return
        best_split: tuple[float, int, bool] | None = None
        for cut in range(1, V_in):
            m_ge = iv >= cut
            m_lt = ~m_ge
            if int(m_ge.sum()) < 8 or int(m_lt.sum()) < 8:
                continue
            r_ge = float(mask_2d[m_ge].mean())
            r_lt = float(mask_2d[m_lt].mean())
            if r_ge >= 0.75 and r_lt <= 0.25:
                sep = r_ge - r_lt
                if best_split is None or sep > best_split[0]:
                    best_split = (sep, cut, True)
            elif r_lt >= 0.75 and r_ge <= 0.25:
                sep = r_lt - r_ge
                if best_split is None or sep > best_split[0]:
                    best_split = (sep, cut, False)
        if best_split is not None:
            _, cut, is_ge = best_split
            if is_ge:
                _add([">=", "in", cut], cut, f"{tag_prefix}(in>={cut})")
            else:
                _add(["<", "in", cut], None, f"{tag_prefix}(in<{cut})")
            return
        # Non-contiguous token subset triggering `mask_2d`
        hi_toks = [
            v for v in range(V_in)
            if int((iv == v).sum()) >= 4 and float(mask_2d[iv == v].mean()) >= 0.75
        ]
        lo_toks = [
            v for v in range(V_in)
            if int((iv == v).sum()) >= 4 and float(mask_2d[iv == v].mean()) <= 0.25
        ]
        if hi_toks and lo_toks and (len(hi_toks) + len(lo_toks)) >= 0.85 * len({int(x) for x in np.unique(iv)}):
            pred_set: Any = ["=", "in", hi_toks[0]] if len(hi_toks) == 1 else ["in?", "in", ["vec", *hi_toks]]
            _add(pred_set, min(hi_toks) if hi_toks == list(range(min(hi_toks), V_in)) else None, f"{tag_prefix}(set)")

    # 1. Sparse write-gate `beta` (per-head or pooled)
    if beta_arr is not None:
        if beta_arr.ndim == 2 and beta_arr.shape == (B_tr, T):
            _try_threshold_from_mask(beta_arr > 0.5, "beta-gate")
        elif beta_arr.ndim == 3 and beta_arr.shape[:2] == (B_tr, T):
            _try_threshold_from_mask(beta_arr.mean(axis=-1) > 0.5, "beta-gate")
            for h_idx in range(beta_arr.shape[2]):
                _try_threshold_from_mask(beta_arr[:, :, h_idx] > 0.5, f"beta-h{h_idx}")

    # 2. Upstream lifted guarded `prev1` stream `(if (>= in cut) (prev in 1) ...)`
    if (
        isinstance(prev1_expr, list) and len(prev1_expr) == 4 and prev1_expr[0] == "if"
        and prev1_expr[2] == ["prev", "in", 1]
        and isinstance(prev1_expr[1], list) and len(prev1_expr[1]) == 3
        and prev1_expr[1][0] == ">=" and prev1_expr[1][1] == "in"
        and isinstance(prev1_expr[1][2], int) and not isinstance(prev1_expr[1][2], bool)
    ):
        cut_p = int(prev1_expr[1][2])
        if 1 <= cut_p < V_in:
            _add([">=", "in", cut_p], cut_p, f"lifted-prev-guard(K={cut_p})")

    # 3. `bTGA` attention-focused value tokens at readout `Tq == 1`
    if A_h_last is not None and A_h_last.shape == (B_tr, T):
        q_max = int(iv[:, -1].max())
        argm_l = np.argmax(A_h_last, axis=-1)
        att_all = iv[np.arange(B_tr), argm_l]
        att_min_all = int(att_all.min())
        if 0 < q_max + 1 <= att_min_all < V_in:
            _add([">=", "in", att_min_all], att_min_all, f"attn-focus(K={att_min_all})")
        hi_m = A_h_last.max(axis=-1) >= 0.70
        if int(hi_m.sum()) >= 8:
            att_hi_min = int(att_all[hi_m].min())
            if 0 < q_max + 1 <= att_hi_min < V_in:
                _add([">=", "in", att_hi_min], att_hi_min, f"attn-hi-focus(K={att_hi_min})")

    # 4. `W_v` vs `W_k` token-embedding norm split
    if (
        w_k_embed_norms is not None and w_v_embed_norms is not None
        and len(w_k_embed_norms) == V_in and len(w_v_embed_norms) == V_in
    ):
        ratio_vk = w_v_embed_norms / np.maximum(w_k_embed_norms, 1e-6)
        best_vk: tuple[float, int] | None = None
        for cut in range(1, V_in):
            lo_r, hi_r = ratio_vk[:cut], ratio_vk[cut:]
            if lo_r.size and hi_r.size and float(hi_r.min()) > 1.35 * float(lo_r.max()):
                gap_r = float(hi_r.mean() / max(float(lo_r.mean()), 1e-6))
                if best_vk is None or gap_r > best_vk[0]:
                    best_vk = (gap_r, cut)
        if best_vk is not None:
            _add([">=", "in", best_vk[1]], best_vk[1], f"wk-wv-norm(K={best_vk[1]})")

    # 5. Position-agnostic query-to-context token-domain split (no `T % 2 == 1` or even/odd indexing!)
    q_max = int(iv[:, -1].max())
    v_cut = q_max + 1
    if 1 <= v_cut < V_in:
        is_val_pos = iv[:, 1:] >= v_cut
        if int(is_val_pos.sum()) >= 8 and not bool((iv[:, 0] >= v_cut).any()):
            prev_is_key = float((iv[:, :-1][is_val_pos] < v_cut).mean())
            if prev_is_key >= 0.95:
                v_min_obs = int(iv[:, 1:][is_val_pos].min())
                if v_cut <= v_min_obs < V_in:
                    _add([">=", "in", v_min_obs], v_min_obs, f"domain-split(K={v_min_obs})")

    return out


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


def _order_stat_vec_binds(x_name: str) -> list[list[Any]]:
    """Constant-size `O(1)` `let*` bindings computing value vector `_xs` and strict descending ranks `_rk`."""
    return [
        ["_xs", ["vec-of", ["p", "n"], ["gather", x_name, "p"]]],
        [
            "_rk",
            [
                "vec-of", ["p", "n"],
                [
                    "+",
                    [
                        "vec-of", ["q", "n"],
                        [
                            "if",
                            [
                                "or",
                                [">", ["ref", "_xs", "q"], ["ref", "_xs", "p"]],
                                ["and", ["=", ["ref", "_xs", "q"], ["ref", "_xs", "p"]], ["<", "q", "p"]],
                            ],
                            1,
                            0,
                        ],
                    ],
                ],
            ],
        ],
    ]


def _order_stat_select_val(k_zero_based: int) -> Any:
    """Select the `(k_zero_based)`-th largest value from `_xs` / `_rk` in `O(1)` AST size."""
    return [
        "ref", "_xs",
        ["argmax", ["vec-of", ["p", "n"], ["if", ["=", ["ref", "_rk", "p"], k_zero_based], 1.0, 0.0]]],
    ]


def _kth_largest_score_expr(x_name: str, k_rank_1based: int, *, bidirectional: bool = False) -> Any:
    """Build exact `O(1)`-size `shrdlu v4` score expression targeting the `k`-th largest `x_j`.

    Works on BOTH causal `hybrid` (`readout="last"`) and bidirectional `btga`:
      k=1 -> `(at j x)`
      k>=2 -> tie-exact `O(1)` rank-based selector (never an `O(n)` sequential `let*` peel chain!)
    """
    if k_rank_1based <= 1:
        return ["at", "j", x_name]
    k0 = k_rank_1based - 1
    if bidirectional:
        return ["if", ["<=", ["at", "j", ["rank", ["-", x_name]]], k0], ["-", ["at", "j", x_name]], float("-inf")]
    return ["let*", _order_stat_vec_binds(x_name), ["if", ["=", ["at", "j", x_name], _order_stat_select_val(k0)], 0, float("-inf")]]


def _median_value_expr(x_name: str, n_seq: int, *, bidirectional: bool = False) -> Any:
    """Build exact `O(1)`-size arch-legal `shrdlu v4` scalar median expression for any `n_seq >= 2`."""
    if n_seq == 2:
        return ["mean", x_name]
    if bidirectional:
        if n_seq % 2 == 1:
            k0 = n_seq // 2
            return ["let", [["_rk", ["rank", ["-", x_name]]]], ["attend", ["j"], ["if", ["<=", ["at", "j", "_rk"], k0], ["-", ["at", "j", x_name]], float("-inf")], ["at", "j", x_name]]]
        k1, k2 = n_seq // 2 - 1, n_seq // 2
        return [
            "let", [["_rk", ["rank", ["-", x_name]]]],
            [
                "*", 0.5,
                [
                    "+",
                    ["attend", ["j"], ["if", ["<=", ["at", "j", "_rk"], k1], ["-", ["at", "j", x_name]], float("-inf")], ["at", "j", x_name]],
                    ["attend", ["j"], ["if", ["<=", ["at", "j", "_rk"], k2], ["-", ["at", "j", x_name]], float("-inf")], ["at", "j", x_name]],
                ],
            ],
        ]
    if n_seq % 2 == 1:
        k0 = n_seq // 2
        return ["let*", _order_stat_vec_binds(x_name), _order_stat_select_val(k0)]
    k1, k2 = n_seq // 2 - 1, n_seq // 2
    return [
        "let*",
        _order_stat_vec_binds(x_name),
        ["*", 0.5, ["+", _order_stat_select_val(k1), _order_stat_select_val(k2)]],
    ]


def _is_lifted_prev1_key(expr: Any) -> bool:
    """True when `expr` is `(prev in 1)` OR a guarded shifted-key `(if pred (prev in 1) fallback)`."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr == ["prev", "in", 1]:
        return True
    if expr[0] == "if" and len(expr) == 4 and expr[2] == ["prev", "in", 1]:
        return True
    return False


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

        # A4. Order-statistic `k`-th largest at `Tq == 1` for ANY `T >= 2` (`median`, `2nd_argmax`, `argmedian`!)
        if Tq == 1 and T >= 2:
            order = np.argsort(xv, axis=1)  # ascending
            if T == 2:
                # For `n = 2`, 2nd-largest == argmin(x)
                acc_min = float((argm[:, 0] == order[:, 0]).mean())
                if acc_min >= 0.85:
                    sc_min: Any = ["-", ["at", "j", xn]]
                    return kernel_cls(
                        expr=sc_min, score_expr=sc_min, kind="attend", soft=False,
                        q_streams=[xn], k_streams=[xn],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                        notes=f"composite L{l} 2th-largest/argmin ({xn}, acc={acc_min:.2f})",
                    )
            elif (not lst.causal) or can_cur_pos:
                cand_ks = [2]
                med_k = (T + 1) // 2
                if med_k >= 3 and med_k not in cand_ks:
                    cand_ks.append(med_k)
                for k_1b in cand_ks:
                    tgt_idx = order[:, T - k_1b]
                    acc_k = float((argm[:, 0] == tgt_idx).mean())
                    if acc_k >= 0.85:
                        sc_k = _kth_largest_score_expr(xn, k_1b, bidirectional=(not lst.causal))
                        return kernel_cls(
                            expr=sc_k, score_expr=sc_k, kind="attend", soft=False,
                            q_streams=[xn], k_streams=[xn],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=False,
                            notes=f"composite L{l} {k_1b}th-largest ({xn}, acc={acc_k:.2f})",
                        )
            # Also check outlier `argmax_j |x_j - mean(x)|`
            if T >= 3:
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
    # Detect lifted L0 `prev` stream `(prev in 1)` or guarded `(if pred (prev in 1) ...)` for threading into L1 bTGA!
    prev1_stream_nm: str | None = None
    for pnm, pst in ledger.items():
        if pst.is_hole or pnm in ("in", "x", "pos", "one"):
            continue
        if _is_lifted_prev1_key(pst.expr):
            prev1_stream_nm = pnm
            if pst.expr == ["prev", "in", 1]:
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
            # B0a. Partitioned KV lookup derived mechanistically from `A_h`, lifted `prev1` guard, or domain split (`Tq == 1`)
            if Tq == 1 and V_d is not None and V_d >= 4:
                prev1_ex_cand = ledger[prev1_stream_nm].expr if prev1_stream_nm is not None else None
                kv_cands_b0 = _infer_kv_write_candidates(
                    iv, V_d, A_h_last=A_h[:, 0], prev1_expr=prev1_ex_cand,
                )
                k_kv_cands = [cut for _, cut, _ in kv_cands_b0 if cut is not None]
                for K_kv in k_kv_cands:
                    match_kv = (iv >= K_kv) & (prev1_np == iu)
                    has_kv = match_kv.any(axis=-1)
                    if int(has_kv.sum()) < 10:
                        continue
                    kv_mass = float((A_h[:, 0] * match_kv).sum(axis=-1)[has_kv].mean())
                    kv_idx = np.argmax(np.where(match_kv, np.arange(T)[None, :], -1), axis=-1)
                    kv_acc = float((argm[has_kv, 0] == kv_idx[has_kv]).mean())
                    p_ref_kv: Any = prev1_stream_nm if prev1_stream_nm is not None else ["prev", "in", 1]
                    if kv_mass >= 0.80 or kv_acc >= 0.88:
                        cond_kv = ["and", ["at", "j", [">=", "in", K_kv]], ["=", "in", ["at", "j", p_ref_kv]]]
                        sc_kv = ["if", cond_kv, ["at", "j", cp_ex], float("-inf")]
                        return kernel_cls(
                            expr=sc_kv, score_expr=sc_kv, kind="attend", soft=False,
                            q_streams=["in"], k_streams=[prev1_stream_nm] if prev1_stream_nm else ["in"],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                            notes=f"composite L{l} kv-lookup (K={K_kv}, mass={kv_mass:.2f}, acc={kv_acc:.2f})",
                        )
                    # Key-partitioned multi-head KV lookup (e.g. `kv_overflow/h32` splitting keys across heads!)
                    handled_qs: list[int] = []
                    for qv in range(K_kv):
                        mq = has_kv & (iu[:, 0] == qv)
                        if int(mq.sum()) >= 3:
                            acc_q = float((argm[mq, 0] == kv_idx[mq]).mean())
                            mass_q = float((A_h[mq, 0] * match_kv[mq]).sum(axis=-1).mean())
                            if acc_q >= 0.88 and mass_q >= 0.72:
                                handled_qs.append(qv)
                    if len(handled_qs) >= 2:
                        q_guard: Any = ["in?", "in", ["vec", *handled_qs]]
                        cond_kv_p = ["and", q_guard, ["and", ["at", "j", [">=", "in", K_kv]], ["=", "in", ["at", "j", p_ref_kv]]]]
                        sc_kv_p = ["if", cond_kv_p, ["at", "j", cp_ex], float("-inf")]
                        return kernel_cls(
                            expr=sc_kv_p, score_expr=sc_kv_p, kind="attend", soft=False,
                            q_streams=["in"], k_streams=[prev1_stream_nm] if prev1_stream_nm else ["in"],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=True,
                            notes=f"composite L{l} key-partitioned kv-lookup (K={K_kv}, {len(handled_qs)}/{K_kv} keys)",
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
    if prev1_nm is None:
        prev1_nm = next(
            (nm for nm, st in ledger.items() if _is_clean_stream(nm, st) and _is_lifted_prev1_key(st.expr)),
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

    # 1. Modular addition `(% (+ a b) p)`: gated on lifted shifted/gathered operand,
    #    L0 position-0 routing, OR uniform-pooling over `n = 2` inputs (Fourier-circle + quadratic gating)!
    if (
        (lst.arch == "bgdn" or can_cur_pos)
        and (lifted_prev_or_g0_nm is not None or has_l0_pos0_attn or has_uniform_attn)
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
            acc_mod = float((dq_lg.argmax(-1) == s_mod).mean())
            if acc_mod >= 0.92 or has_uniform_attn:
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
                if (acc_mod >= 0.92 and r2_s > 0.65 and r2_s > r2_d + 0.30) or (r2_s >= 0.72 and r2_s > r2_d + 0.45):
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
            if Tq == 1 and T_x >= 2:
                sx = np.sort(xv, axis=1)
                is_bidir_m = (not lst.causal) and lst.arch == "btga"
                if T_x == 2:
                    med_cands: list[tuple[np.ndarray, Any, str]] = [
                        (xv.mean(axis=1, keepdims=True), ["mean", "x"], "composite L1 median/mean (n=2)"),
                    ]
                elif (not lst.causal) or can_cur_pos:
                    if T_x % 2 == 1:
                        med_k = (T_x + 1) // 2
                        med_cands = [
                            (sx[:, T_x - med_k : T_x - med_k + 1], _median_value_expr("x", T_x, bidirectional=is_bidir_m), f"composite L1 median (k={med_k})"),
                        ]
                    else:
                        k_lo = T_x // 2
                        avg_med = 0.5 * (sx[:, k_lo - 1 : k_lo] + sx[:, k_lo : k_lo + 1])
                        med_cands = [
                            (avg_med, _median_value_expr("x", T_x, bidirectional=is_bidir_m), f"composite L1 median (n={T_x})"),
                            (sx[:, k_lo - 1 : k_lo], ["attend", ["j"], _kth_largest_score_expr("x", k_lo + 1, bidirectional=is_bidir_m), ["at", "j", "x"]], f"composite L1 lower-median (k={k_lo + 1})"),
                        ]
                else:
                    med_cands = []
                best_med: tuple[float, Any, str] | None = None
                for dt_m in cands_delta_tr:
                    wp_m = (dt_m @ W_U.T)[..., 0]
                    for mv_arr, mv_ex, mv_nt in med_cands:
                        r2_m = _corr_flat(mv_arr, wp_m) ** 2
                        if r2_m >= 0.85 and (best_med is None or r2_m > best_med[0]):
                            best_med = (r2_m, mv_ex, mv_nt)
                if best_med is not None:
                    return (best_med[1], "real", None, best_med[2])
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
            # Order-statistics `kth_largest` for ANY `T_x >= 2` (`2nd_argmax` / `argmedian`, `Tq == 1`, `C == T_x`)
            if Tq == 1 and C == T_x and T_x >= 2 and can_cur_pos and cp_ex is not None:
                order_x = np.argsort(xv, axis=1)
                if T_x == 2:
                    # For `n = 2`, 2nd-largest == argmin(x)
                    if _matches_disc(order_x[:, 0:1], T_x):
                        return (["attend", ["j"], ["-", ["at", "j", "x"]], ["at", "j", cp_ex]], "int", T_x, "composite L1 arg-2th-largest (argmin)")
                else:
                    cand_ks_m = [2]
                    med_k = (T_x + 1) // 2
                    if med_k >= 3 and med_k not in cand_ks_m:
                        cand_ks_m.append(med_k)
                    for k_1b in cand_ks_m:
                        tgt_k = order_x[:, T_x - k_1b : T_x - k_1b + 1]
                        if _matches_disc(tgt_k, T_x):
                            sc_k = _kth_largest_score_expr("x", k_1b, bidirectional=(not lst.causal))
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
            # AND L1 bTGA attention EITHER sharply routing `depth < 0` (`neg_mass >= 0.75`) OR
            # uniform/0-QK causal pooling (`d_bal / (t + 1)` gated by L0 `neg_ever`)!
            if (
                lst.causal and lst.arch == "hybrid" and V_in == 2 and C == 3
                and l0_bgdn_max_alpha >= 0.85 and layer_attn_mats
            ):
                A_last = layer_attn_mats.get(lst.n_layers - 1)
                if A_last is not None and A_last.ndim == 4 and A_last.shape[2] == T_i and A_last.shape[3] == T_i:
                    tril_d = np.tril(np.ones((T_i, T_i), dtype=bool))[None]
                    tril_f = tril_d.astype(np.float64)
                    A_unif_d = tril_f / tril_f.sum(axis=-1, keepdims=True)
                    l1_is_causal_unif = any(
                        float(np.abs(A_last[:, h_a] - A_unif_d).mean()) < 0.05
                        for h_a in range(A_last.shape[1])
                    )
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
                        if neg_mass < 0.75 and not l1_is_causal_unif:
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
                                    mode_tag = f"neg_mass={neg_mass:.2f}" if neg_mass >= 0.75 else "uniform-L1"
                                    return (ex_dyck, "int", 3, f"composite L1 dyck balance automaton ({mode_tag}, r2={r2_st:.2f})")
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
            # `kv_overflow` strictly gated on lifted `(prev in 1)` with mechanistic key/value split (no `T % 2 == 1` assumption!)
            if prev1_nm is not None and lst.causal and lst.arch != "bgdn" and can_cur_pos and T_i >= 3:
                A_last_kv = None
                if layer_attn_mats and (lst.n_layers - 1) in layer_attn_mats:
                    A_l_last = layer_attn_mats[lst.n_layers - 1]
                    if A_l_last.ndim == 4 and A_l_last.shape[-1] == T_i:
                        A_last_kv = A_l_last[:, :, -1, :].mean(axis=1)
                kv_cands_m = _infer_kv_write_candidates(
                    iv, V_in, A_h_last=A_last_kv, prev1_expr=ledger[prev1_nm].expr,
                )
                prev1_iv = np.concatenate([np.full((B_tr, 1), -1, dtype=np.int64), iv[:, :-1]], axis=1)
                ar_t_kv = np.arange(T_i)[None, :]
                for _wpred, v_min, _tag in kv_cands_m:
                    if v_min is None or not (1 <= v_min < V_in) or (V_in - v_min) > C:
                        continue
                    is_val_w = iv >= v_min
                    is_val_w[:, 0] = False
                    match_kv = is_val_w & (prev1_iv == iv[:, -1:])
                    last_t_kv = np.where(match_kv, ar_t_kv, -1).max(axis=-1)
                    if not bool((last_t_kv >= 0).any()):
                        continue
                    kv_y = np.clip(iv[np.arange(B_tr), np.maximum(last_t_kv, 0)] - v_min, 0, C - 1)[:, None]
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
        cands.append((["<", x_name, pe], "bool", 2, (x_sym_tr < xp).astype(np.float64), f"bgdn conv-cmp x<prev({lg})"))
        cands.append((["max", 0.0, ["-", x_name, pe]], "real", None, np.maximum(0.0, x_sym_tr - xp), f"bgdn conv-rectified x-prev({lg})"))
        cands.append((["max", 0.0, ["-", pe, x_name]], "real", None, np.maximum(0.0, xp - x_sym_tr), f"bgdn conv-rectified prev({lg})-x"))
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


def analyze_bgdn_conditional_stack(
    lst: asm.Listing,
    alpha_h: np.ndarray,
    beta_h: np.ndarray,
    out_raw_h: np.ndarray | None,
    o_h: np.ndarray,
    ov_h: np.ndarray | None,
    delta_h: np.ndarray | None,
    active_ov: list[int],
    ledger: dict[str, Any],
    x_tr: torch.Tensor,
    bindings_cur: list[tuple[str, Any]],
    eval_expr_fn: Callable[[asm.Listing, Any, torch.Tensor, list[tuple[str, Any]]], Any],
    vs: int,
    max_discrete_table: int,
    *,
    preferred_stream: str | None = None,
) -> tuple[Any, str, int | None, list[int], str, bool] | None:
    """Conditional-write `bGDN` depth-indexed stack lifter (`scan-dict` indexed by push/pop depth).

    Triggers strictly from the head's own gate telemetry on train `[:vs]`:
      - High retention `median(alpha_h) >= 0.85` (or `mean >= 0.85`)
      - Bimodal `beta_h` across discrete tokens: non-empty write set `W = {t: mean(beta | t) > 0.50}`
        and non-empty read-only set `R = {t: mean(beta | t) < 0.20}` with `W ∩ R = ∅` covering
        `>= 90%` of tokens.
    Constructs running depth `_d = (prefix-sum (if (in? s W) 1 -1))` and evaluates depth-indexed
    `scan-dict` stack lookups on `out_raw_h` / `o_h` / `ov_h` / `delta_h` strictly on `[:vs]`.
    """
    if lst.arch == "btga" or not active_ov or vs < 4:
        return None
    B_tr, Tq, _ = o_h.shape
    T = int(alpha_h.shape[1])
    if B_tr < 4 or T < 2:
        return None
    if max(float(np.median(alpha_h)), float(np.mean(alpha_h))) < 0.85:
        return None

    half = max(1, B_tr // 2)
    targets_3d: list[tuple[str, np.ndarray]] = []
    if out_raw_h is not None and out_raw_h.shape[:2] == (B_tr, Tq):
        targets_3d.append(("out_raw", out_raw_h[:, :, active_ov]))
    targets_3d.append(("o", o_h[:, :, active_ov]))
    if ov_h is not None and ov_h.shape[:2] == (B_tr, Tq):
        targets_3d.append(("ov", ov_h[:, :, active_ov]))
    if delta_h is not None and delta_h.shape[:2] == (B_tr, Tq):
        targets_3d.append(("delta", delta_h))

    cand_streams: list[tuple[str, Any]] = []
    for nm, st in ledger.items():
        if (
            st.is_hole or getattr(st, "is_feeder", False) or nm == "one"
            or st.kind != "int" or getattr(st, "is_pos_clock", False)
            or st.domain is None or not (2 <= st.domain <= max_discrete_table)
            or st.sym.ndim != 2 or st.sym.shape[0] < vs or st.sym.shape[1] != T
        ):
            continue
        cand_streams.append((nm, st))
    cand_streams.sort(
        key=lambda kv: (
            0 if kv[0] == preferred_stream else (1 if kv[0] == "in" else 2),
            kv[0],
        )
    )

    best: tuple[float, Any, int, str] | None = None
    for sn, st in cand_streams[:3]:
        V = int(st.domain)
        iv = np.clip(np.rint(st.sym[:vs]).astype(np.int64), 0, V - 1)
        iv_flat = iv.ravel()
        tok_cnts = np.bincount(iv_flat, minlength=V)
        seen_toks = np.flatnonzero(tok_cnts >= 4).tolist()
        if len(seen_toks) < 2:
            continue
        b_sums = np.bincount(iv_flat, weights=beta_h.ravel(), minlength=V)
        b_means = {t: float(b_sums[t] / tok_cnts[t]) for t in seen_toks}
        W_set = [t for t in seen_toks if b_means[t] > 0.50]
        R_set = [t for t in seen_toks if b_means[t] < 0.20]
        if not W_set or not R_set or not set(W_set).isdisjoint(set(R_set)):
            continue
        cov = float(np.isin(iv, W_set + R_set).mean())
        if len(W_set) + len(R_set) < len(seen_toks) and cov < 0.90:
            continue

        w_pred: Any = ["=", sn, W_set[0]] if len(W_set) == 1 else ["in?", sn, ["vec", *W_set]]
        if len(W_set) + len(R_set) == len(seen_toks):
            delta_d: Any = ["if", w_pred, 1, -1]
        else:
            r_pred: Any = ["=", sn, R_set[0]] if len(R_set) == 1 else ["in?", sn, ["vec", *R_set]]
            delta_d = ["if", w_pred, 1, ["if", r_pred, -1, 0]]
        d_expr: Any = ["prefix-sum", delta_d]
        stk_expr: Any = ["scan-dict", 1, ["if", w_pred, "_d", "'none"], sn, "'overwrite"]

        stack_cands: list[tuple[Any, str, bool]] = [
            (
                ["let*", [["_d", d_expr], ["_stk", stk_expr]], ["ref", "_stk", ["+", "_d", 1], "'none"]],
                "pop(d+1)",
                False,
            ),
            (
                ["let*", [["_d", d_expr], ["_stk", stk_expr]], ["ref", "_stk", "_d", "'none"]],
                "peek(d)",
                True,
            ),
            (
                ["let*", [["_d", d_expr], ["_stk", stk_expr]], ["if", w_pred, "'none", ["ref", "_stk", ["+", "_d", 1], "'none"]]],
                "read-gated-pop(d+1)",
                False,
            ),
        ]

        iv_q = iv[:, -1:] if (Tq == 1 and T > 1) else iv
        is_r_q = np.isin(iv_q, R_set)

        for ex_s, tag_s, is_peek in stack_cands:
            sv_s = eval_expr_fn(lst, ex_s, x_tr, bindings_cur)
            if sv_s is None:
                continue
            sym_s = sv_s.data.detach().cpu().numpy()
            isn_s = sv_s.is_none.detach().cpu().numpy() if sv_s.is_none is not None else np.zeros_like(sym_s, dtype=bool)
            if Tq == 1 and sym_s.shape[1] > 1:
                sym_s = sym_s[:, -1:]
                isn_s = isn_s[:, -1:]
            si_s = np.clip(np.rint(sym_s).astype(np.int64), 0, V - 1)
            oh_s = np.where(isn_s[..., None], 0.0, np.eye(V, dtype=np.float64)[si_s])
            feats_s = np.concatenate([oh_s, isn_s.astype(np.float64)[..., None]], axis=-1)
            fdim = feats_s.shape[-1]
            X0 = feats_s[:half].reshape(-1, fdim)
            X1 = feats_s[half:].reshape(-1, fdim)

            # Evaluate full held-out train R² and read-step (`in in R`) non-triviality
            r_m0 = (is_r_q[:half] & (~isn_s[:half])).reshape(-1)
            r_m1 = (is_r_q[half:] & (~isn_s[half:])).reshape(-1)
            check_r = (int(r_m0.sum()) >= 12) and (int(r_m1.sum()) >= 12)

            best_r2_cand = -1.0
            best_src_nm = ""
            for src_nm, Y_3d in targets_3d:
                Y0 = Y_3d[:half].reshape(-1, Y_3d.shape[-1])
                Y1 = Y_3d[half:].reshape(-1, Y_3d.shape[-1])
                if float(np.var(Y1)) < 1e-10:
                    continue
                r2_full = _r2_m(Y1, _fit_lin(X0, Y0, X1))
                if r2_full < 0.72:
                    continue
                if check_r:
                    r2_r = _r2_m(Y1[r_m1], _fit_lin(X0[r_m0], Y0[r_m0], X1[r_m1]))
                    # For `peek(d)` (which equals `in` on push steps), require genuine read-step stack recall
                    if is_peek and r2_r < 0.65:
                        continue
                    if (not is_peek) and r2_r < 0.50:
                        continue
                if r2_full > best_r2_cand:
                    best_r2_cand = r2_full
                    best_src_nm = src_nm

            if best_r2_cand >= 0.72 and (best is None or best_r2_cand > best[0]):
                best = (
                    best_r2_cand,
                    ex_s,
                    V,
                    f"bgdn conditional-write stack {tag_s} (W={W_set}, R={R_set}, {best_src_nm} r2={best_r2_cand:.2f})",
                )

    if best is None:
        return None
    return (best[1], "int", best[2], active_ov, best[3], False)
