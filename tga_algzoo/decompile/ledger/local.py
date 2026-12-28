"""Local MLP bank lifting, macro folding, dead-binding pruning, readout extraction, and router lifting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ... import shrdlu
from ...etaoin import asm, interp
from . import composite as decompile_composite
from .types import (
    EPS,
    DecompileConfig,
    LedgerStream,
    _analyze_1d_curve,
    _analyze_2d_surface,
    _analyze_discrete_indicator,
    _can_use_cached_env,
    _cluster_by_write_dir,
    _collect_refs,
    _compute_br_router_weights,
    _corr,
    _derive_1d_bin_readout,
    _eval_expr_on_env,
    _expr_may_be_none,
    _fit_linear_proj,
    _hole_expr,
    _r2,
    _r2_multi,
    _round_clean,
)


def _derive_1d_crossover_bin(
    s_val: np.ndarray, logits_tr: np.ndarray, s_name: Any, n_classes: int
) -> tuple[Any, float] | None:
    """Derive v4 `(bin s (vec c1 ...))` strictly on train `[:vs]`, trying quantile gaps then adjacent class logit crossovers."""
    direct = _derive_1d_bin_readout(s_val, logits_tr, s_name, n_classes)
    if direct is not None:
        return direct
    sf = s_val.reshape(-1).astype(np.float64)
    lg = logits_tr.reshape(-1, n_classes).astype(np.float64)
    if float(np.var(sf)) < 1e-10 or sf.size < 2 * n_classes:
        return None
    preds = lg.argmax(-1)
    present = sorted(set(int(c) for c in preds))
    if len(present) < 2 or present[-1] >= n_classes or present != list(range(present[0], present[-1] + 1)):
        return None
    # Fit linear logit trend `a_c * s + b_c` per present class strictly on train `[:vs]`
    X1 = np.stack([sf, np.ones_like(sf)], axis=1)
    ab = np.linalg.lstsq(X1, lg[:, present], rcond=None)[0]  # [2, K]
    slopes, intercepts = ab[0], ab[1]
    inc = all(float(slopes[i + 1] - slopes[i]) > 1e-4 for i in range(len(present) - 1))
    dec = all(float(slopes[i + 1] - slopes[i]) < -1e-4 for i in range(len(present) - 1))
    if not (inc or dec):
        return None
    s_eff = sf if inc else -sf
    sl_eff = slopes if inc else -slopes
    expr_s = s_name if inc else ["-", s_name]
    cuts: list[int | float] = []
    for i in range(len(present) - 1):
        th = float((intercepts[i] - intercepts[i + 1]) / (sl_eff[i + 1] - sl_eff[i]))
        cuts.append(_round_clean(th, tol=0.08))
    if present[0] > 0 and cuts:
        step = float(cuts[1] - cuts[0]) if len(cuts) >= 2 else 1.0
        if step <= 0:
            return None
        prefix = [_round_clean(float(cuts[0]) - step * (present[0] - j), tol=0.08) for j in range(present[0])]
        cuts = prefix + cuts
    if any(float(cuts[i]) >= float(cuts[i + 1]) for i in range(len(cuts) - 1)):
        return None
    agree = float((np.digitize(s_eff, cuts) == preds).mean())
    if agree >= 0.95:
        return (["bin", expr_s, ["vec", *cuts]], agree)
    return None


def _quotient_clean_inputs(
    r_streams: tuple[str, ...],
    ledger: dict[str, LedgerStream],
    sym_tr_fn: Any,
    none_tr_fn: Any,
) -> tuple[str, ...]:
    """[Z1] Collapse redundant inputs when every `s ∈ r_streams` is a deterministic function of one base stream `b`.

    Uses AST dependency closure or train-only conditional variance `E_tr[Var(s | b)] / max(Var_tr(s), 1e-12) < 0.02`
    for discrete/categorical `b` with `domain <= 32`.
    """
    if len(r_streams) < 2:
        return r_streams

    _NON_POINTWISE_OPS = frozenset({
        "prev", "scan", "scan~", "scan-dict", "scan-dict~", "scan-group",
        "attend", "attend~", "gather", "lookup", "lookup-last", "prev-same",
        "mean", "sum", "frac", "count", "exists?", "argmax-of", "max-of",
        "rank", "kth-largest", "window", "ngram?", "window-argmax", "ptr-hop",
        "hist", "count-of", "mode", "cdf", "prefix-sum", "prefix-count",
        "prefix-any?", "prefix-parity", "since", "latch", "latch~", "ema",
        "dict-lookup", "step-index", "cur-pos", "cur-len",
    })

    def _is_pointwise_expr(ex: Any) -> bool:
        if not isinstance(ex, list) or not ex:
            return True
        if isinstance(ex[0], str) and ex[0] in _NON_POINTWISE_OPS:
            return False
        return all(_is_pointwise_expr(sub) for sub in ex[1:])

    def _ast_depends_only_on(nm: str, target_b: str, _seen: set[str] | None = None) -> bool:
        if nm == target_b:
            return True
        if nm in ("in", "x", "pos", "one"):
            return False
        st = ledger.get(nm)
        if st is None or st.is_hole or st.is_feeder:
            return False
        if not _is_pointwise_expr(st.expr):
            return False
        seen = set() if _seen is None else _seen
        if nm in seen:
            return False
        seen.add(nm)
        refs: set[str] = set()
        _collect_refs(st.expr, refs)
        ledger_refs = [r for r in refs if r in ledger and r != "one"]
        if not ledger_refs:
            return False
        return all(_ast_depends_only_on(r, target_b, seen) for r in ledger_refs)

    best_cand: tuple[tuple[int, int, int, int], str] | None = None
    for b_nm in r_streams:
        st_b = ledger.get(b_nm)
        if st_b is None or st_b.is_hole or st_b.is_feeder:
            continue
        if st_b.kind not in ("int", "bool"):
            continue
        dom_b = st_b.domain if st_b.domain is not None else (2 if st_b.kind == "bool" else None)
        if dom_b is None or not (2 <= dom_b <= 32):
            continue
        b_sym = sym_tr_fn(st_b)
        if b_sym.ndim != 2:
            continue
        b_code = np.clip(np.rint(b_sym).astype(np.int64), 0, dom_b - 1).reshape(-1)
        b_none = none_tr_fn(st_b)
        if b_none is not None and bool(b_none.any()):
            b_code = np.where(b_none.reshape(-1), dom_b, b_code)
        uniq_b = np.unique(b_code)
        if uniq_b.size < 2 or b_code.size < 4 * int(uniq_b.size):
            continue

        all_det = True
        for s_nm in r_streams:
            if s_nm == b_nm:
                continue
            if _ast_depends_only_on(s_nm, b_nm):
                continue
            st_s = ledger.get(s_nm)
            if st_s is None or st_s.is_hole or st_s.is_feeder:
                all_det = False
                break
            s_sym = sym_tr_fn(st_s).astype(np.float64)
            s_mat = s_sym.reshape(b_code.size, -1)
            s_none = none_tr_fn(st_s)
            if s_none is not None and bool(s_none.any()):
                s_mat = np.concatenate([s_mat, s_none.reshape(b_code.size, 1).astype(np.float64)], axis=1)
            v_tot = float(np.sum(np.var(s_mat, axis=0)))
            if v_tot < 1e-12:
                continue
            cond_var = 0.0
            n_tot = float(b_code.size)
            for cv in uniq_b:
                m = b_code == cv
                cnt = int(m.sum())
                if cnt > 1:
                    cond_var += (cnt / n_tot) * float(np.sum(np.var(s_mat[m], axis=0)))
            if cond_var / max(v_tot, 1e-12) >= 0.02:
                all_det = False
                break
        if all_det:
            rank_key = (
                1 if st_b.is_pos_clock else 0,
                1 if b_nm == "in" else 0,
                int(uniq_b.size),
                -int(st_b.layer),
            )
            if best_cand is None or rank_key > best_cand[0]:
                best_cand = (rank_key, b_nm)

    return (best_cand[1],) if best_cand is not None else r_streams


def _try_lift_vec_sum_discrete(
    delta_tr: np.ndarray,
    s1: LedgerStream,
    sq1: np.ndarray,
    W_U: np.ndarray,
    C: int,
    vs: int,
    lst: asm.Listing,
    l: int,
    cfg: DecompileConfig,
) -> tuple[Any, str] | None:
    """Lift multi-dim discrete classification readout of an integer-valued `vec` sum `(int (+ s1))`."""
    if s1.kind != "vec" or sq1.ndim != 3 or not (2 <= C <= cfg.max_discrete_table):
        return None
    V_len = int(sq1.shape[-1])
    if V_len < 1 or V_len > cfg.max_discrete_table:
        return None
    B_tr, Tq, d = delta_tr.shape
    sum_raw = sq1.sum(axis=-1)
    cands: list[tuple[Any, np.ndarray, str]] = []
    sum_int = np.rint(sum_raw).astype(np.int64)
    if (
        float(np.max(np.abs(sum_raw - sum_int))) <= 0.05
        and int(sum_int.min()) >= 0
        and int(sum_int.max()) < C
        and len(np.unique(sum_int)) >= 2
    ):
        cands.append((["int", ["+", s1.name]], sum_int, f"mlp discrete vec sum (+ {s1.name})"))
    elif V_len < C:
        cnt_gt = (sq1 > 0.5).sum(axis=-1).astype(np.int64)
        if len(np.unique(cnt_gt)) >= 2 and int(cnt_gt.max()) < C:
            ex_cnt: Any = [
                "int",
                ["+", ["vec-of", ["i", V_len], ["if", [">", ["ref", s1.name, "i"], 0.5], 1.0, 0.0]]],
            ]
            cands.append((ex_cnt, cnt_gt, f"mlp discrete vec count (> {s1.name} 0.5)"))
    if not cands:
        return None

    lg_b = delta_tr @ W_U.T
    pred_b = lg_b.argmax(-1)
    d_s1_tr = s1.delta[:vs, -1:] if (Tq == 1 and s1.delta.shape[1] > 1) else s1.delta[:vs]
    same_bank_s1 = (lst.routing_block_size == 0) or (s1.bank == (1 + l // lst.routing_block_size))
    pred_res = (
        ((d_s1_tr.astype(np.float64) + delta_tr) @ W_U.T).argmax(-1)
        if (same_bank_s1 and d_s1_tr.shape == delta_tr.shape)
        else None
    )
    W_Uc = W_U - W_U.mean(axis=0, keepdims=True)
    for ex_c, tgt, note_c in cands:
        ag_b = float((pred_b == tgt).mean())
        ag_res = float((pred_res == tgt).mean()) if pred_res is not None else 0.0
        ag_best = max(ag_b, ag_res)
        if ag_best < 0.88:
            continue
        r2_cv = 0.0
        if B_tr >= 4:
            half = max(1, B_tr // 2)
            oh = np.eye(C, dtype=np.float64)[tgt]
            yh, _ = _fit_linear_proj(
                oh[:half].reshape(-1, C),
                delta_tr[:half].reshape(-1, d),
                oh[half:].reshape(-1, C),
            )
            y_va = delta_tr[half:].reshape(-1, d)
            r2_cv = max(_r2_multi(y_va, yh), _r2_multi(y_va @ W_Uc.T, yh @ W_Uc.T))
        if ag_best >= 0.94 or (ag_best >= 0.88 and r2_cv >= 0.70):
            return ex_c, f"{note_c} (agree={ag_best:.3f}, r2={r2_cv:.2f})"
    return None


def _lift_local_banks(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    items_raw: list[dict[str, Any]],
    ledger: dict[str, LedgerStream],
    W_U: np.ndarray,
    G_U: np.ndarray,
    wu_rms_col: float,
    is_final_layer: bool,
    vs: int,
    cfg: DecompileConfig,
    upstream_hole_delta_tr: np.ndarray | None = None,
    l0_attn_mats: list[np.ndarray] | None = None,
    layer_attn_mats: dict[int, np.ndarray] | None = None,
    l0_bgdn_max_alpha: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive v4 local circuit banks from pre-attributed unit poles/writes."""
    d = lst.d
    C = lst.out
    null_temp: list[dict[str, Any]] = []
    by_reads: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    unattr: list[dict[str, Any]] = []

    for it in items_raw:
        if is_final_layer and it.get("check_null_temp", False):
            wd = it["wd"]
            wd_norm = float(np.linalg.norm(wd))
            if wd_norm > cfg.active_eps and wu_rms_col > 1e-10:
                proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
                if proj_norm / (wu_rms_col * wd_norm) < 0.08:
                    null_temp.append(it)
                    continue
        rs = it["reads"]
        if not rs:
            unattr.append(it)
        else:
            by_reads.setdefault(rs, []).append(it)

    banks: list[dict[str, Any]] = []

    # Lever 2 + Move 1a pooled final-layer composite MLP check: before fragmenting hole-reading final-layer
    # MLP units across 10-25 distinct upstream-hole subsets, test their combined residual write (and coupled
    # upstream-hole sum when residual cancellation splits logits across L0 + L1)!
    if is_final_layer and l >= 1:
        hole_rs_keys = [rs_k for rs_k in by_reads if any(ledger[rn].is_hole for rn in rs_k)]
        pooled_hole_items = [it for rs_k in hole_rs_keys for it in by_reads[rs_k]] + list(unattr)
        if pooled_hole_items:
            delta_pool = sum(it["write"] for it in pooled_hole_items)
            dc_pool = (
                (delta_pool[:vs] + upstream_hole_delta_tr)
                if (upstream_hole_delta_tr is not None and upstream_hole_delta_tr.shape == delta_pool[:vs].shape)
                else None
            )
            comp_pool = decompile_composite.lift_composite_mlp_bank(
                lst, delta_pool[:vs], W_U, ledger, vs, cfg.max_discrete_table,
                delta_coupled_tr=dc_pool, l0_attn_mats=l0_attn_mats,
                layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
            )
            if comp_pool is not None:
                ex_cp, k_cp, dom_cp, nt_cp = comp_pool
                all_rs = sorted({rn for rs_k in hole_rs_keys for rn in rs_k})
                banks.append({
                    "kind": k_cp, "domain": dom_cp, "expr": ex_cp,
                    "read_streams": all_rs,
                    "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in pooled_hole_items)),
                    "delta": delta_pool,
                    "dof": sum(it["dof"] for it in pooled_hole_items),
                    "is_composite": True,
                    "note": nt_cp,
                })
                for rs_k in hole_rs_keys:
                    del by_reads[rs_k]
                unattr = []
            else:
                # Check if pooled final-layer MLP units compute a discrete sum reduction `(int (+ vec_s))`
                # over a clean upstream `vec` stream shared by a majority of the pooled items.
                Tq_p = delta_pool.shape[1]
                clean_vec_counts: dict[str, int] = {}
                for it in pooled_hole_items:
                    for rn in it["reads"]:
                        st_r = ledger.get(rn)
                        if st_r is not None and not st_r.is_hole and not st_r.is_feeder and st_r.kind == "vec":
                            clean_vec_counts[rn] = clean_vec_counts.get(rn, 0) + 1
                for vn, vcnt in sorted(clean_vec_counts.items(), key=lambda kv: -kv[1]):
                    if vcnt * 2 < len(pooled_hole_items):
                        continue
                    st_v = ledger[vn]
                    sq_v = st_v.sym[:vs, -1:] if (Tq_p == 1 and st_v.sym.shape[1] > 1) else st_v.sym[:vs]
                    vs_res = _try_lift_vec_sum_discrete(delta_pool[:vs], st_v, sq_v, W_U, C, vs, lst, l, cfg)
                    if vs_res is not None:
                        ex_vs, nt_vs = vs_res
                        all_rs = sorted({rn for rs_k in hole_rs_keys for rn in rs_k})
                        banks.append({
                            "kind": "int", "domain": C, "expr": ex_vs,
                            "read_streams": all_rs,
                            "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in pooled_hole_items)),
                            "delta": delta_pool,
                            "dof": sum(it["dof"] for it in pooled_hole_items),
                            "is_composite": True,
                            "note": nt_vs,
                        })
                        for rs_k in hole_rs_keys:
                            del by_reads[rs_k]
                        unattr = []
                        break

    if unattr:
        delta_u = sum(it["write"] for it in unattr)
        if float(np.var(delta_u[:vs])) < 1e-10:
            banks.append({
                "kind": "dead", "expr": 0, "read_streams": [],
                "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in unattr)),
                "delta": delta_u, "dof": sum(it["dof"] for it in unattr),
                "note": "zero-variance dead local units",
            })
        else:
            banks.append({
                "kind": "hole",
                "expr": _hole_expr([], "real"),
                "read_streams": [],
                "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in unattr)),
                "delta": delta_u,
                "dof": sum(it["dof"] for it in unattr),
                "note": "unattributed local units",
            })

    # Merge subset-read units (e.g. SwiGLU bias-cancellation neurons reading only `s1`)
    # into a superset-read bank `(s0, s1)` whenever they write strictly into the same subspace!
    sup_keys = [k for k in by_reads if len(k) == 2]
    for rs_sub in [k for k in list(by_reads) if len(k) == 1]:
        s_sub = rs_sub[0]
        cands_sup = [k for k in sup_keys if s_sub in k and k in by_reads]
        if not cands_sup:
            continue
        rem_sub: list[dict[str, Any]] = []
        for it in by_reads[rs_sub]:
            wd_v = it["wd"].astype(np.float64)
            wn2 = float(np.dot(wd_v, wd_v))
            merged = False
            if wn2 > 1e-12:
                for rs_sup in cands_sup:
                    W_sup = np.stack([x_i["wd"].astype(np.float64) for x_i in by_reads[rs_sup]], axis=0)
                    _, sv_s, Vt_s = np.linalg.svd(W_sup, full_matrices=False)
                    r_s = int(np.sum(sv_s > 1e-4 * max(float(sv_s[0]), 1e-12)))
                    if r_s > 0:
                        proj = Vt_s[:r_s] @ wd_v
                        if float(np.dot(proj, proj)) / wn2 >= 0.80:
                            by_reads[rs_sup].append(it)
                            merged = True
                            break
            if not merged:
                rem_sub.append(it)
        if rem_sub:
            by_reads[rs_sub] = rem_sub
        else:
            del by_reads[rs_sub]

    # [Z1] Pooled final-layer `1D -> C`-class logit-decoder check: before fragmenting final-layer
    # MLPs reading the same verified scalar/`int` stream `s` (`count-of`, `prefix-count`, etc.) into
    # separate 1D curves, test the pooled `s`-reading bank as a `(bin s cutpoints)` / `one-hot(s)`
    # logit decoder strictly on train `[:vs]`!
    if is_final_layer and 3 <= C <= cfg.max_discrete_table:
        clean_keys = [k for k in by_reads if all((rn in ledger and not ledger[rn].is_hole) for rn in k)]
        cand_s_counts: dict[str, int] = {}
        for rs_k in clean_keys:
            for rn in rs_k:
                st_r = ledger[rn]
                if rn != "one" and st_r.kind in ("real", "int") and not st_r.is_feeder:
                    cand_s_counts[rn] = cand_s_counts.get(rn, 0) + len(by_reads[rs_k])
        W_Uc_p = W_U - W_U.mean(axis=0, keepdims=True)
        for s_nm, _cnt_s in sorted(cand_s_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if s_nm not in ledger:
                continue
            st_s = ledger[s_nm]
            matched_keys = [k for k in clean_keys if k in by_reads and s_nm in k]
            pooled_items = [it for k in matched_keys for it in by_reads[k]]
            if len(pooled_items) < 2:
                continue
            # Only pool across multiple distinct read-keys OR a multi-unit single-key bank
            if len(matched_keys) == 1 and len(matched_keys[0]) > 1:
                continue
            delta_pool = sum(it["write"] for it in pooled_items)
            delta_p_tr = delta_pool[:vs]
            B_tr_p, Tq_p, _ = delta_p_tr.shape
            if float(np.var(delta_p_tr)) < 1e-10:
                continue
            sq_s = st_s.sym[:vs, -1:] if (Tq_p == 1 and st_s.sym.shape[1] > 1) else st_s.sym[:vs]
            if sq_s.ndim != 2:
                continue
            nq_s = (
                (st_s.is_none[:vs, -1:] if (Tq_p == 1 and st_s.is_none.shape[1] > 1) else st_s.is_none[:vs])
                if st_s.is_none is not None
                else None
            )
            lg_pool = delta_p_tr @ W_U.T
            # Residual-summed write including same-bank exact-expression aliases of `s_nm`
            s_ex_str = shrdlu.format_expr(st_s.expr)
            cur_bank_p = (1 + l // lst.routing_block_size) if lst.routing_block_size > 0 else 0
            d_s_alias = np.zeros_like(delta_p_tr, dtype=np.float64)
            has_s_alias = False
            for st_al in ledger.values():
                if (
                    not st_al.is_hole and not st_al.is_feeder
                    and ((lst.routing_block_size == 0) or st_al.bank == cur_bank_p)
                    and shrdlu.format_expr(st_al.expr) == s_ex_str
                ):
                    da = st_al.delta[:vs, -1:] if (Tq_p == 1 and st_al.delta.shape[1] > 1) else st_al.delta[:vs]
                    if da.shape == delta_p_tr.shape:
                        d_s_alias = d_s_alias + da.astype(np.float64)
                        has_s_alias = True
            lg_res_p = (d_s_alias + delta_p_tr) @ W_U.T if has_s_alias else None

            pool_units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in pooled_items))
            pool_dof = sum(it["dof"] for it in pooled_items)
            pool_rs = sorted({rn for k in matched_keys for rn in k})

            # (a) Crossover / quantile `(bin s cutpoints)` decoder on `W_U @ delta_pool`
            bin_p = _derive_1d_crossover_bin(sq_s, lg_pool, s_nm, C)
            if bin_p is not None:
                banks.append({
                    "kind": "int", "domain": C, "expr": bin_p[0],
                    "read_streams": pool_rs, "units": pool_units, "delta": delta_pool,
                    "dof": pool_dof, "note": f"pooled 1D bin logit-decoder of {s_nm} (agree={bin_p[1]:.3f})",
                })
                for k in matched_keys:
                    del by_reads[k]
                continue

            # (b) Pooled `one-hot(s)` logit-decoder refinement for discrete `int` stream `s`
            if st_s.kind == "int" and st_s.domain is not None and 2 <= st_s.domain <= cfg.max_discrete_table and B_tr_p >= 4:
                half_p = max(1, B_tr_p // 2)
                si_p = np.clip(np.rint(sq_s).astype(np.int64), 0, st_s.domain - 1)
                oh_p = np.eye(st_s.domain, dtype=np.float64)[si_p]
                if nq_s is not None:
                    oh_p = np.where(nq_s[..., None], 0.0, oh_p)
                    oh_p = np.concatenate([oh_p, nq_s.astype(np.float64)[..., None]], axis=-1)
                yh_p, _ = _fit_linear_proj(
                    oh_p[:half_p].reshape(-1, oh_p.shape[-1]),
                    delta_p_tr[:half_p].reshape(-1, d),
                    oh_p[half_p:].reshape(-1, oh_p.shape[-1]),
                )
                y_va_p = delta_p_tr[half_p:].reshape(-1, d)
                r2_oh_p = max(_r2_multi(y_va_p, yh_p), _r2_multi(y_va_p @ W_Uc_p.T, yh_p @ W_Uc_p.T))
                if r2_oh_p >= 0.80:
                    tgt_p = np.rint(sq_s).astype(np.int64)
                    if nq_s is not None:
                        tgt_p = np.where(nq_s, C - 1, tgt_p)
                    ag_pool_p = float((lg_pool.argmax(-1) == tgt_p).mean()) if st_s.domain <= C else 0.0
                    ag_res_p = float((lg_res_p.argmax(-1) == tgt_p).mean()) if (lg_res_p is not None and st_s.domain <= C) else 0.0
                    ag_s_only = float(((d_s_alias @ W_U.T).argmax(-1) == tgt_p).mean()) if (has_s_alias and st_s.domain <= C) else 0.0
                    # Check whether `delta_pool` genuinely boosts true-class `s` logits in `W_U` space
                    # (anti-FM1: random MLPs reading discrete `s` do not align with `W_U[s]`!)
                    wu_aligned_p = False
                    if st_s.domain <= C:
                        top_lp = np.take_along_axis(lg_pool, np.clip(tgt_p, 0, C - 1)[..., None], axis=-1)[..., 0]
                        oth_lp = (lg_pool.sum(axis=-1) - top_lp) / max(1, C - 1)
                        if (
                            r2_oh_p >= 0.85
                            and has_s_alias
                            and ag_res_p > ag_s_only + 0.05
                            and float((top_lp - oth_lp).mean()) > 0.0
                        ):
                            wu_aligned_p = True
                    if max(ag_pool_p, ag_res_p) >= 0.94 or wu_aligned_p:
                        banks.append({
                            "kind": "cleanup", "expr": s_nm, "domain": st_s.domain,
                            "read_streams": pool_rs, "units": pool_units, "delta": delta_pool,
                            "dof": pool_dof,
                            "note": f"pooled one-hot({s_nm}) logit-decoder (r2={r2_oh_p:.2f}, agree={max(ag_pool_p, ag_res_p):.3f})",
                        })
                        for k in matched_keys:
                            del by_reads[k]
                        continue
                    if lg_res_p is not None:
                        bin_res_p = _derive_1d_crossover_bin(sq_s, lg_res_p, s_nm, C)
                        if bin_res_p is not None:
                            banks.append({
                                "kind": "int", "domain": C, "expr": bin_res_p[0],
                                "read_streams": pool_rs, "units": pool_units, "delta": delta_pool,
                                "dof": pool_dof,
                                "note": f"pooled residual 1D bin logit-decoder of {s_nm} (r2={r2_oh_p:.2f}, agree={bin_res_p[1]:.3f})",
                            })
                            for k in matched_keys:
                                del by_reads[k]
                            continue

    for r_streams, grp_items in by_reads.items():
        wd_mat = np.stack([it["wd"] for it in grp_items], axis=0)
        is_compressed_expand = (
            len(r_streams) == 1
            and ledger[r_streams[0]].kind == "int"
            and ledger[r_streams[0]].domain is not None
            and ledger[r_streams[0]].subspace_dim > 0
            and ledger[r_streams[0]].subspace_dim < ledger[r_streams[0]].domain - 1
        )
        if len(grp_items) > 1 and not is_final_layer and not is_compressed_expand:
            clusters = _cluster_by_write_dir(wd_mat, cos_thresh=0.25)
        else:
            clusters = [list(range(len(grp_items)))]

        for cl in clusters:
            sub_items = [grp_items[idx] for idx in cl]
            delta_b = sum(it["write"] for it in sub_items)
            delta_tr = delta_b[:vs]
            B_tr, Tq, _ = delta_tr.shape
            units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in sub_items))
            bank_dof = sum(it["dof"] for it in sub_items)
            if float(np.var(delta_tr)) < 1e-10:
                banks.append({
                    "kind": "hole", "expr": _hole_expr(list(r_streams), "real"),
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": "zero-variance local bank",
                })
                continue

            flat_tr = delta_tr.reshape(-1, d)
            _, svs, Vt = np.linalg.svd(flat_tr - flat_tr.mean(0), full_matrices=False)
            pc1_tr = (flat_tr @ Vt[0]).reshape(B_tr, Tq)
            rank1_frac = float(svs[0] ** 2 / max(1e-12, np.sum(svs**2)))
            eff_dim = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            def sym_tr(st: LedgerStream) -> np.ndarray:
                s_v = st.sym[:vs]
                return s_v[:, -1:] if (Tq == 1 and s_v.shape[1] > 1) else s_v

            def none_tr(st: LedgerStream) -> np.ndarray | None:
                if st.is_none is None:
                    return None
                n_v = st.is_none[:vs]
                return n_v[:, -1:] if (Tq == 1 and n_v.shape[1] > 1) else n_v

            derived = False
            # Lever 2: When an MLP bank reads a mix of clean streams and hole streams,
            # if the clean streams account for >= 80% of the bank's attributed read share
            # (minor orthogonal-residual holes), attempt lifting on the clean streams first
            # (still verified end-to-end by Stage 4 causal patching!).
            if any(ledger[rn].is_hole for rn in r_streams):
                clean_streams = tuple(rn for rn in r_streams if not ledger[rn].is_hole)
                tot_sh, clean_sh = 0.0, 0.0
                for it in sub_items:
                    for rn_i, sh_i in (it.get("read_shares") or {}).items():
                        if rn_i in ledger:
                            tot_sh += float(sh_i)
                            if not ledger[rn_i].is_hole:
                                clean_sh += float(sh_i)
                if clean_streams and tot_sh > 1e-12 and (clean_sh / tot_sh) >= 0.80:
                    r_streams = clean_streams
                else:
                    if is_final_layer and l >= 1:
                        comp_mlp = decompile_composite.lift_composite_mlp_bank(
                            lst, delta_tr, W_U, ledger, vs, cfg.max_discrete_table,
                            l0_attn_mats=l0_attn_mats,
                            layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
                        )
                        if comp_mlp is not None:
                            ex_cm, k_cm, dom_cm, nt_cm = comp_mlp
                            banks.append({
                                "kind": k_cm, "domain": dom_cm, "expr": ex_cm,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "is_composite": True, "note": nt_cm,
                            })
                            continue
                    htype_h: Any = "real" if eff_dim <= 1 else ["vec", max(1, eff_dim)]
                    banks.append({
                        "kind": "hole",
                        "expr": _hole_expr(list(r_streams), htype_h),
                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                        "dof": bank_dof, "note": f"local bank reading hole ({', '.join(r_streams)})",
                    })
                    continue

            # Pure positional clock cleanup: ONLY when ALL inputs are pure functions of the position clock
            # (never content-retrieved positions referencing `in`/`x`!) AND the bank preserves `0..T-1` (`pos_acc >= 0.85`)!
            def _is_pure_pos(nm_chk: str, _seen: set[str] | None = None) -> bool:
                st_chk = ledger.get(nm_chk)
                if st_chk is None or st_chk.is_hole or st_chk.is_feeder:
                    return False
                if st_chk.is_pos_clock:
                    return True
                if nm_chk in ("in", "x", "one"):
                    return False
                seen = set() if _seen is None else _seen
                if nm_chk in seen:
                    return False
                seen.add(nm_chk)
                refs_c: set[str] = set()
                _collect_refs(st_chk.expr, refs_c)
                if "in" in refs_c or "x" in refs_c:
                    return False
                return bool(refs_c) and all(_is_pure_pos(r_c, seen) for r_c in refs_c if r_c in ledger)

            pos_canon = next(
                (st_p for st_p in ledger.values() if st_p.is_pos_clock and not st_p.is_hole and not st_p.is_feeder),
                None,
            )
            if pos_canon is not None and Tq > 1 and all(_is_pure_pos(rn) for rn in r_streams):
                dm_pos = delta_tr.mean(axis=0, keepdims=True)
                vp_m = float(np.var(dm_pos))
                vr_m = float(np.mean((delta_tr - dm_pos) ** 2))
                if vp_m > 1e-10 and vp_m / (vp_m + vr_m + 1e-12) >= 0.94:
                    half_p = max(1, B_tr // 2)
                    p_idx_m = np.broadcast_to(np.arange(Tq)[None, :], (B_tr, Tq))
                    cents_m = delta_tr[:half_p].mean(axis=0)
                    dists_m = np.sum((delta_tr[half_p:, :, None, :] - cents_m[None, None, :, :]) ** 2, axis=-1)
                    if float((dists_m.argmin(-1) == p_idx_m[half_p:]).mean()) >= 0.85:
                        banks.append({
                            "kind": "cleanup", "expr": pos_canon.name, "domain": pos_canon.domain,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"positional basis cleanup of {pos_canon.name}",
                        })
                        continue

            # Collapse ONLY true duplicate `is_pos_clock` aliases (never content-retrieved `is_pos` streams!)
            orig_r_streams = r_streams
            if pos_canon is not None and len(r_streams) >= 2:
                dedup_r: list[str] = []
                seen_pos_r = False
                for rn in r_streams:
                    if ledger[rn].is_pos_clock:
                        if not seen_pos_r:
                            dedup_r.append(pos_canon.name)
                            seen_pos_r = True
                    else:
                        dedup_r.append(rn)
                r_streams = tuple(dedup_r)

            # [Z1] Functional-equivalence input quotienting: if every `s ∈ r_streams` is a deterministic
            # function of one discrete base stream `b ∈ r_streams`, collapse to `(b,)` for 1-input lifters!
            if len(r_streams) >= 2:
                r_streams = _quotient_clean_inputs(r_streams, ledger, sym_tr, none_tr)

            # --- Case 1: Single input stream `s1` ---
            if len(r_streams) == 1:
                s1 = ledger[r_streams[0]]
                sq1 = sym_tr(s1)

                # 1a. `vec` stream -> v4 `argmax` / `argmin` / `(ref v k)` / `(+ v)`
                if s1.kind == "vec" and sq1.ndim == 3:
                    V_len = int(sq1.shape[-1])
                    if C <= cfg.max_discrete_table and V_len == C:
                        sq1_max = sq1.max(-1)
                        sq1_min = sq1.min(-1)
                        sq1_non_const = (sq1_max - sq1_min) > 1e-6
                        sq1_argmax = sq1.argmax(-1)
                        sq1_argmin = sq1.argmin(-1)

                        def _tie_agree_vec(lg_arr: np.ndarray, *, minimize: bool = False) -> float:
                            pred_v = lg_arr.argmax(-1)
                            sq_at_p = np.take_along_axis(sq1, pred_v[..., None], axis=-1)[..., 0]
                            if minimize:
                                exact = pred_v == sq1_argmin
                                tie = sq1_non_const & ((sq_at_p - sq1_min) < 1e-4)
                            else:
                                exact = pred_v == sq1_argmax
                                tie = sq1_non_const & ((sq1_max - sq_at_p) < 1e-4)
                            return float((exact | tie).mean())

                        lg_b = delta_tr @ W_U.T
                        if _tie_agree_vec(lg_b, minimize=False) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmax", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmax",
                            })
                            derived = True
                        elif _tie_agree_vec(lg_b, minimize=True) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmin", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmin",
                            })
                            derived = True
                        elif is_final_layer:
                            d_s1_tr = s1.delta[:vs, -1:] if (Tq == 1 and s1.delta.shape[1] > 1) else s1.delta[:vs]
                            same_bank_s1 = (lst.routing_block_size == 0) or (s1.bank == (1 + l // lst.routing_block_size))
                            if same_bank_s1 and d_s1_tr.shape == delta_tr.shape:
                                lg_s1 = d_s1_tr.astype(np.float64) @ W_U.T
                                lg_res = (d_s1_tr.astype(np.float64) + delta_tr) @ W_U.T
                                for op_nm, is_min, am_arr in (
                                    ("argmax", False, sq1_argmax),
                                    ("argmin", True, sq1_argmin),
                                ):
                                    ag_res = _tie_agree_vec(lg_res, minimize=is_min)
                                    if ag_res < 0.95:
                                        continue
                                    ag_s1 = _tie_agree_vec(lg_s1, minimize=is_min)
                                    ok_ref = ag_res > ag_s1 + 0.01
                                    if not ok_ref and B_tr >= 4:
                                        half_a = max(1, B_tr // 2)
                                        oh_a = np.eye(C, dtype=np.float64)[am_arr]
                                        W_Uc_a = W_U - W_U.mean(axis=0, keepdims=True)
                                        # Test both delta_tr alone and residual-refined (d_s1_tr + delta_tr)
                                        # across layers sharing the same residual bank!
                                        for tgt_a in (delta_tr, d_s1_tr.astype(np.float64) + delta_tr):
                                            yh_a, _ = _fit_linear_proj(
                                                oh_a[:half_a].reshape(-1, C),
                                                tgt_a[:half_a].reshape(-1, d),
                                                oh_a[half_a:].reshape(-1, C),
                                            )
                                            y_va_a = tgt_a[half_a:].reshape(-1, d)
                                            r2_a = max(
                                                _r2_multi(y_va_a, yh_a),
                                                _r2_multi(y_va_a @ W_Uc_a.T, yh_a @ W_Uc_a.T),
                                            )
                                            if r2_a >= 0.50:
                                                ok_ref = True
                                                break
                                    if ok_ref:
                                        banks.append({
                                            "kind": "int", "domain": C, "expr": [op_nm, s1.name],
                                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                            "dof": bank_dof, "note": f"mlp residual {op_nm} (agree={ag_res:.3f})",
                                        })
                                        derived = True
                                        break
                        # [Z1] `vec`-argmax-sharpener cleanup in `W_U` space (strictly train-only CV + margin boost)
                        if not derived and B_tr >= 4:
                            half_m = max(1, B_tr // 2)
                            W_Uc_m = W_U - W_U.mean(axis=0, keepdims=True)
                            y_tr_m = delta_tr[:half_m].reshape(-1, d)
                            y_va_m = delta_tr[half_m:].reshape(-1, d)
                            yh_vec_m, _ = _fit_linear_proj(
                                sq1[:half_m].reshape(-1, V_len), y_tr_m, sq1[half_m:].reshape(-1, V_len),
                            )
                            r2_vec_m = max(
                                _r2_multi(y_va_m, yh_vec_m),
                                _r2_multi(y_va_m @ W_Uc_m.T, yh_vec_m @ W_Uc_m.T),
                            )
                            for op_nm, am_arr in (("argmax", sq1_argmax), ("argmin", sq1_argmin)):
                                oh_m = np.eye(C, dtype=np.float64)[am_arr]
                                yh_oh_m, _ = _fit_linear_proj(
                                    oh_m[:half_m].reshape(-1, C), y_tr_m, oh_m[half_m:].reshape(-1, C),
                                )
                                r2_oh_m = max(
                                    _r2_multi(y_va_m, yh_oh_m),
                                    _r2_multi(y_va_m @ W_Uc_m.T, yh_oh_m @ W_Uc_m.T),
                                )
                                if r2_oh_m < 0.55 or r2_oh_m < r2_vec_m + 0.05:
                                    continue
                                top1_m = np.take_along_axis(lg_b, am_arr[..., None], axis=-1)[..., 0]
                                other_m = (lg_b.sum(axis=-1) - top1_m) / max(1, C - 1)
                                margin_m = top1_m - other_m
                                if float(margin_m.mean()) > 0.0 and float((margin_m > 0.0).mean()) >= 0.70:
                                    banks.append({
                                        "kind": "int", "domain": C, "expr": [op_nm, s1.name],
                                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                        "dof": bank_dof,
                                        "note": f"mlp {op_nm} margin sharpener (r2={r2_oh_m:.2f})",
                                    })
                                    derived = True
                                    break
                    if not derived and is_final_layer:
                        vs_res1 = _try_lift_vec_sum_discrete(delta_tr, s1, sq1, W_U, C, vs, lst, l, cfg)
                        if vs_res1 is not None:
                            ex_vs1, nt_vs1 = vs_res1
                            banks.append({
                                "kind": "int", "domain": C, "expr": ex_vs1,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": nt_vs1,
                            })
                            derived = True
                    if not derived and rank1_frac > 0.78 and V_len <= cfg.max_discrete_table:
                        # Check single-component projection `(ref v k)` or total sum `(+ v)`
                        c_sum = _corr(sq1.sum(axis=-1), pc1_tr)
                        best_k_r2, best_k_idx = 0.0, -1
                        for kv in range(V_len):
                            ck = _corr(sq1[..., kv], pc1_tr)
                            if ck * ck > best_k_r2:
                                best_k_r2, best_k_idx = ck * ck, kv
                        if best_k_r2 >= 0.90 and best_k_r2 >= c_sum * c_sum + 0.05:
                            banks.append({
                                "kind": "real", "domain": None, "expr": ["ref", s1.name, best_k_idx],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp vec ref[{best_k_idx}]",
                            })
                            derived = True
                        elif c_sum * c_sum >= 0.90:
                            banks.append({
                                "kind": "real", "domain": None, "expr": ["+", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp vec sum",
                            })
                            derived = True

                # 1b. 1D -> C-class `bin` readout (quantile gap or adjacent class logit crossover)
                if not derived and is_final_layer and s1.kind in ("real", "int") and 3 <= C <= cfg.max_discrete_table:
                    lg_b = delta_tr @ W_U.T
                    bin_res = _derive_1d_crossover_bin(sq1, lg_b, s1.name, C)
                    if bin_res is not None:
                        banks.append({
                            "kind": "int", "domain": C, "expr": bin_res[0],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"mlp 1D bin readout (agree={bin_res[1]:.3f})",
                        })
                        derived = True

                # 1c. 1D scalar response geometry & [Z1] `'none`-aware discrete class/subset indicator
                if not derived and rank1_frac > 0.72 and s1.kind != "vec":
                    nq1_ind = none_tr(s1)
                    if (
                        s1.kind in ("int", "bool")
                        and s1.domain is not None
                        and 2 <= s1.domain <= cfg.max_discrete_table
                    ):
                        ind_res = _analyze_discrete_indicator(sq1, nq1_ind, pc1_tr, s1.name, s1.domain)
                        if ind_res is not None:
                            ex_ind, r2_ind, k_ind = ind_res
                            banks.append({
                                "kind": k_ind, "domain": 2, "expr": ex_ind,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp discrete indicator (r2={r2_ind:.2f})",
                            })
                            derived = True
                    if not derived:
                        res_1d = _analyze_1d_curve(sq1, pc1_tr, s1.name, s1.kind, s1.domain)
                        if res_1d is not None:
                            ex1, _r2v, k1 = res_1d
                            banks.append({
                                "kind": k1, "domain": 2 if k1 == "bool" else s1.domain, "expr": ex1,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp 1D curve",
                            })
                            derived = True

                # 1d. Invertible identity re-encoding / residual readout refinement / W_U-order-preserving cleanup of discrete `s1`
                if not derived and s1.kind == "int" and s1.domain is not None and 2 <= s1.domain <= cfg.max_discrete_table:
                    nq1 = none_tr(s1)
                    d_s1_tr = s1.delta[:vs, -1:] if (Tq == 1 and s1.delta.shape[1] > 1) else s1.delta[:vs]
                    same_bank_s1 = (lst.routing_block_size == 0) or (s1.bank == (1 + l // lst.routing_block_size))
                    if 2 <= C <= cfg.max_discrete_table:
                        lg_b = delta_tr @ W_U.T
                        lg_res = (
                            (d_s1_tr.astype(np.float64) + delta_tr) @ W_U.T
                            if (same_bank_s1 and d_s1_tr.shape == delta_tr.shape)
                            else None
                        )
                        r2_s1_mlp = 0.0
                        if B_tr >= 4:
                            half_1d = max(1, B_tr // 2)
                            si_1d = np.clip(np.rint(sq1).astype(np.int64), 0, s1.domain - 1)
                            oh_1d = np.eye(s1.domain, dtype=np.float64)[si_1d]
                            if nq1 is not None:
                                oh_1d = np.where(nq1[..., None], 0.0, oh_1d)
                                oh_1d = np.concatenate([oh_1d, nq1.astype(np.float64)[..., None]], axis=-1)
                            W_Uc_1d = W_U - W_U.mean(axis=0, keepdims=True)
                            targets_1d = [delta_tr]
                            if lg_res is not None:
                                targets_1d.append(d_s1_tr.astype(np.float64) + delta_tr)
                            for tgt_1d in targets_1d:
                                yh_1d, _ = _fit_linear_proj(
                                    oh_1d[:half_1d].reshape(-1, oh_1d.shape[-1]),
                                    tgt_1d[:half_1d].reshape(-1, d),
                                    oh_1d[half_1d:].reshape(-1, oh_1d.shape[-1]),
                                )
                                y_va_1d = tgt_1d[half_1d:].reshape(-1, d)
                                r2_s1_mlp = max(
                                    r2_s1_mlp,
                                    _r2_multi(y_va_1d, yh_1d),
                                    _r2_multi(y_va_1d @ W_Uc_1d.T, yh_1d @ W_Uc_1d.T),
                                )

                        if s1.domain <= C:
                            tgt_direct = np.rint(sq1).astype(np.int64)
                            if nq1 is not None:
                                tgt_direct = np.where(nq1, C - 1, tgt_direct)
                            if is_final_layer and float((lg_b.argmax(-1) == tgt_direct).mean()) >= 0.96:
                                banks.append({
                                    "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                    "dof": bank_dof, "note": f"identity readout cleanup of {s1.name}",
                                })
                                derived = True
                            elif lg_res is not None and r2_s1_mlp >= 0.85 and float((lg_res.argmax(-1) == tgt_direct).mean()) >= 0.96:
                                banks.append({
                                    "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                    "dof": bank_dof, "note": f"residual logit refinement of {s1.name} (r2={r2_s1_mlp:.2f})",
                                })
                                derived = True
                            elif lg_res is not None and r2_s1_mlp >= 0.70:
                                # [Z1] W_U-order-preserving cleanup (works on intermediate & final layers;
                                # strictly gated by Stage 4 causal patching!)
                                lg_s1_o = d_s1_tr.astype(np.float64) @ W_U.T
                                ag_res_o = float((lg_res.argmax(-1) == tgt_direct).mean())
                                ag_s1_o = float((lg_s1_o.argmax(-1) == tgt_direct).mean())
                                top_b = np.take_along_axis(lg_b, tgt_direct[..., None], axis=-1)[..., 0]
                                oth_b = (lg_b.sum(axis=-1) - top_b) / max(1, C - 1)
                                if ag_res_o >= 0.92 and ag_res_o >= ag_s1_o - 0.005 and (
                                    ag_res_o > ag_s1_o + 0.005 or float((top_b - oth_b).mean()) > 0.0
                                ):
                                    banks.append({
                                        "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                        "dof": bank_dof,
                                        "note": f"W_U-order-preserving cleanup of {s1.name} (r2={r2_s1_mlp:.2f}, agree={ag_res_o:.3f})",
                                    })
                                    derived = True
                        if not derived and is_final_layer and s1.domain > C:
                            valid_o = (~nq1) if nq1 is not None else np.ones_like(sq1, dtype=bool)
                            if valid_o.any():
                                cands_lg: list[tuple[np.ndarray, bool]] = [(lg_b, False)]
                                if lg_res is not None and r2_s1_mlp >= 0.85:
                                    cands_lg.append((lg_res, True))
                                for lg_cand, is_res_c in cands_lg:
                                    pred_c = lg_cand.argmax(-1)
                                    off = int(round(float(np.median(np.rint(sq1[valid_o]) - pred_c[valid_o]))))
                                    tgt_off = np.rint(sq1).astype(np.int64) - off
                                    if float(((tgt_off[valid_o] >= 0) & (tgt_off[valid_o] < C)).mean()) < 0.98:
                                        continue
                                    tgt_eff = np.clip(tgt_off, 0, C - 1)
                                    if nq1 is not None:
                                        tgt_eff = np.where(nq1, C - 1, tgt_eff)
                                    if float((pred_c == tgt_eff).mean()) >= 0.96:
                                        if off == 0:
                                            banks.append({
                                                "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                                "dof": bank_dof,
                                                "note": f"{'residual ' if is_res_c else ''}identity readout cleanup of {s1.name}",
                                            })
                                        else:
                                            off_ex: Any = ["-", s1.name, off] if off > 0 else ["+", s1.name, -off]
                                            banks.append({
                                                "kind": "int", "expr": off_ex, "domain": C,
                                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                                "dof": bank_dof,
                                                "note": f"{'residual ' if is_res_c else ''}offset readout refinement ({shrdlu.format_expr(off_ex)})",
                                            })
                                        derived = True
                                        break
                    if not derived and s1.subspace_dim > 0 and s1.subspace_dim < s1.domain - 1 and eff_dim >= min(2, s1.domain - 1):
                        half = max(1, B_tr // 2)
                        si_tr = np.clip(np.rint(sq1).astype(np.int64), 0, s1.domain - 1)
                        oh_s1 = np.eye(s1.domain, dtype=np.float64)[si_tr]
                        pred_s1, _ = _fit_linear_proj(
                            delta_tr[:half].reshape(-1, d),
                            oh_s1[:half].reshape(-1, s1.domain),
                            delta_tr[half:].reshape(-1, d),
                        )
                        inv_acc = float((pred_s1.argmax(-1) == si_tr[half:].reshape(-1)).mean())
                        if inv_acc >= 0.96:
                            banks.append({
                                "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"invertible expansion of {s1.name} (inv_acc={inv_acc:.3f})",
                            })
                            derived = True

            # --- Case 2: Two input streams `(s1, s2)` ---
            elif len(r_streams) == 2:
                s1, s2 = ledger[r_streams[0]], ledger[r_streams[1]]
                # 2a. `vec` + `pos` -> v4 `cumsum` + `ref` sort
                for v_cand, p_cand in ((s1, s2), (s2, s1)):
                    if v_cand.kind == "vec" and p_cand.is_pos and v_cand.domain is not None and v_cand.domain == C <= cfg.max_discrete_table:
                        vq, pq = sym_tr(v_cand), sym_tr(p_cand)
                        cdf = np.cumsum(vq, axis=-1) * float(lst.n)
                        sort_pred = np.argmax(pq[..., None] < cdf - 1e-6, axis=-1)
                        sort_pred = np.where(~(pq[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sort_pred)
                        lg_b = delta_tr @ W_U.T
                        cdf_ind = (pq[..., None] < cdf[..., : C - 1] - 1e-6).astype(np.float64)
                        half = max(1, B_tr // 2)
                        Y_hat_s, _ = _fit_linear_proj(
                            cdf_ind[:half].reshape(-1, C - 1),
                            delta_tr[:half].reshape(-1, d),
                            cdf_ind[half:].reshape(-1, C - 1),
                        )
                        r2_sort = _r2_multi(delta_tr[half:].reshape(-1, d), Y_hat_s)
                        if float((lg_b.argmax(-1) == sort_pred).mean()) >= 0.93 or r2_sort >= 0.90:
                            clauses = [
                                [["<", p_cand.name, ["*", ["ref", "_cdf", k], "n"]], k]
                                for k in range(C - 1)
                            ]
                            clauses.append(["else", C - 1])
                            banks.append({
                                "kind": "int", "domain": C,
                                "expr": ["let", [["_cdf", ["cumsum", v_cand.name]]], ["cond", *clauses]],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp cumsum sort",
                            })
                            derived = True
                            break

                # 2a(ii). `vec` + `int` index -> v4 `(ref vec_s idx_s)` (e.g. `hist`/`count_prev` lookup!)
                if not derived:
                    for v_cand, i_cand in ((s1, s2), (s2, s1)):
                        if (
                            v_cand.kind == "vec" and i_cand.kind == "int"
                            and v_cand.domain is not None and i_cand.domain is not None
                            and v_cand.domain == i_cand.domain
                        ):
                            vq = sym_tr(v_cand)
                            iq = np.clip(np.rint(sym_tr(i_cand)).astype(np.int64), 0, v_cand.domain - 1)
                            if vq.ndim == 3 and vq.shape[-1] == v_cand.domain:
                                ref_v = np.take_along_axis(vq, iq[..., None], axis=-1)[..., 0]
                                half = max(1, B_tr // 2)
                                Yh_rf, _ = _fit_linear_proj(
                                    ref_v[:half].reshape(-1, 1), delta_tr[:half].reshape(-1, d),
                                    ref_v[half:].reshape(-1, 1),
                                )
                                if _r2_multi(delta_tr[half:].reshape(-1, d), Yh_rf) >= 0.84:
                                    banks.append({
                                        "kind": "real", "domain": None, "expr": ["ref", v_cand.name, i_cand.name],
                                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                        "dof": bank_dof, "note": f"mlp vec ref ({v_cand.name}[{i_cand.name}])",
                                    })
                                    derived = True
                                    break

                # 2b. Fourier modular addition `(% (+ s1 s2) p)`
                if (
                    not derived and s1.kind == "int" and s2.kind == "int"
                    and s1.domain is not None and s1.domain == s2.domain
                    and s1.domain == C and 3 <= C <= cfg.max_discrete_table
                ):
                    p = C
                    sq1 = np.clip(np.rint(sym_tr(s1)).astype(np.int64), 0, p - 1)
                    sq2 = np.clip(np.rint(sym_tr(s2)).astype(np.int64), 0, p - 1)
                    ang_sum = (2.0 * math.pi / p) * ((sq1 + sq2) % p).reshape(-1)
                    ang_dif = (2.0 * math.pi / p) * ((sq1 - sq2) % p).reshape(-1)
                    B_sum = np.stack([np.cos(ang_sum), np.sin(ang_sum), np.cos(2 * ang_sum), np.sin(2 * ang_sum)], axis=1)
                    B_dif = np.stack([np.cos(ang_dif), np.sin(ang_dif), np.cos(2 * ang_dif), np.sin(2 * ang_dif)], axis=1)
                    half = max(1, B_tr // 2)
                    y_tr_f = pc1_tr[:half].reshape(-1, 1)
                    y_va_f = pc1_tr[half:].reshape(-1, 1)
                    n_h = y_tr_f.shape[0]
                    yh_sum, _ = _fit_linear_proj(B_sum[:n_h], y_tr_f, B_sum[n_h:])
                    yh_dif, _ = _fit_linear_proj(B_dif[:n_h], y_tr_f, B_dif[n_h:])
                    r2_sum = _r2(y_va_f, yh_sum)
                    r2_dif = _r2(y_va_f, yh_dif)
                    if r2_sum > 0.70 and r2_sum > r2_dif + 0.35:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == ((sq1 + sq2) % p)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": p, "expr": ["%", ["+", s1.name, s2.name], p],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp Fourier Z_{p} sum (harm_R2={r2_sum:.2f})",
                            })
                            derived = True

                # 2c. 2D scalar response geometry
                if not derived and rank1_frac > 0.72 and s1.kind != "vec" and s2.kind != "vec":
                    s1_q = LedgerStream(s1.name, s1.kind, s1.expr, s1.delta, sym_tr(s1), s1.domain, is_pos=s1.is_pos)
                    s2_q = LedgerStream(s2.name, s2.kind, s2.expr, s2.delta, sym_tr(s2), s2.domain, is_pos=s2.is_pos)
                    res_2d = _analyze_2d_surface(s1_q, s2_q, pc1_tr)
                    if res_2d is not None:
                        ex2, _r2v, k2 = res_2d
                        banks.append({
                            "kind": k2, "domain": 2 if k2 == "bool" else None, "expr": ex2,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp 2D surface",
                        })
                        derived = True

            # Post-lifted 1-DOF discrete indicator fallback for multi-input rank-1 local banks
            # (`(= s c)`, `(none? s)`, `(< s c)`, `(>= s c)` over already-lifted discrete/int streams)
            if not derived and rank1_frac > 0.72 and len(r_streams) >= 2:
                best_ind_m: tuple[float, Any, str] | None = None
                for rn_ind in r_streams:
                    st_ind = ledger.get(rn_ind)
                    if (
                        st_ind is None or st_ind.is_hole or st_ind.is_feeder
                        or st_ind.kind not in ("int", "bool")
                        or st_ind.domain is None or not (2 <= st_ind.domain <= cfg.max_discrete_table)
                    ):
                        continue
                    sq_i = sym_tr(st_ind)
                    if sq_i.ndim != 2:
                        continue
                    ind_m = _analyze_discrete_indicator(sq_i, none_tr(st_ind), pc1_tr, st_ind.name, st_ind.domain)
                    if ind_m is not None and (best_ind_m is None or ind_m[1] > best_ind_m[0]):
                        best_ind_m = (ind_m[1], ind_m[0], st_ind.name)
                if best_ind_m is not None:
                    banks.append({
                        "kind": "bool", "domain": 2, "expr": best_ind_m[1],
                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                        "dof": bank_dof, "note": f"mlp post-lifted 1-DOF indicator of {best_ind_m[2]} (r2={best_ind_m[0]:.2f})",
                    })
                    derived = True

            if not derived and is_final_layer and l >= 1:
                dc_single = (
                    (delta_tr + upstream_hole_delta_tr)
                    if (upstream_hole_delta_tr is not None and upstream_hole_delta_tr.shape == delta_tr.shape)
                    else None
                )
                comp_mlp2 = decompile_composite.lift_composite_mlp_bank(
                    lst, delta_tr, W_U, ledger, vs, cfg.max_discrete_table,
                    delta_coupled_tr=dc_single, l0_attn_mats=l0_attn_mats,
                    layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
                )
                if comp_mlp2 is not None:
                    ex_cm, k_cm, dom_cm, nt_cm = comp_mlp2
                    banks.append({
                        "kind": k_cm, "domain": dom_cm, "expr": ex_cm,
                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                        "dof": bank_dof, "is_composite": True, "note": nt_cm,
                    })
                    derived = True

            if not derived:
                htype: Any = "real" if eff_dim <= 1 else ["vec", max(1, eff_dim)]
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(list(orig_r_streams), htype),
                    "read_streams": list(orig_r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": f"unfactored local bank ({', '.join(orig_r_streams)})",
                })

    # Final-layer fallback: if >= 2 final-layer MLP banks remained holes (e.g., split across non-hole & hole reads),
    # pool all remaining hole MLP banks together and test composite derivation once more!
    if is_final_layer and l >= 1:
        rem_hole_idxs = [i_b for i_b, bk in enumerate(banks) if bk.get("kind") == "hole"]
        if len(rem_hole_idxs) >= 2:
            delta_all_h = sum(banks[i_b]["delta"] for i_b in rem_hole_idxs)
            dc_all_h = (
                (delta_all_h[:vs] + upstream_hole_delta_tr)
                if (upstream_hole_delta_tr is not None and upstream_hole_delta_tr.shape == delta_all_h[:vs].shape)
                else None
            )
            comp_all_h = decompile_composite.lift_composite_mlp_bank(
                lst, delta_all_h[:vs], W_U, ledger, vs, cfg.max_discrete_table,
                delta_coupled_tr=dc_all_h, l0_attn_mats=l0_attn_mats,
                layer_attn_mats=layer_attn_mats, l0_bgdn_max_alpha=l0_bgdn_max_alpha,
            )
            if comp_all_h is not None:
                ex_ah, k_ah, dom_ah, nt_ah = comp_all_h
                h_set = set(rem_hole_idxs)
                all_u_h = list(dict.fromkeys(u for i_b in rem_hole_idxs for u in banks[i_b]["units"]))
                all_rs_h = sorted({r for i_b in rem_hole_idxs for r in banks[i_b].get("read_streams", ())})
                all_dof_h = sum(int(banks[i_b]["dof"]) for i_b in rem_hole_idxs)
                banks = [bk for i_b, bk in enumerate(banks) if i_b not in h_set]
                banks.append({
                    "kind": k_ah, "domain": dom_ah, "expr": ex_ah,
                    "read_streams": all_rs_h, "units": all_u_h, "delta": delta_all_h,
                    "dof": all_dof_h, "is_composite": True, "note": nt_ah,
                })

    return banks, null_temp


# --- Stage 5: Dead-Stream Pruning & Native v4 Macro Folding --------------------------------------

def _has_unbound_at(node: Any, jv: str) -> bool:
    """Return True if `node` contains a free `(at jv ...)` reference."""
    if not isinstance(node, list) or not node:
        return False
    h = node[0]
    if h == "at" and len(node) >= 2 and node[1] == jv:
        return True
    if h in ("attend", "attend~") and len(node) >= 4 and isinstance(node[1], list) and jv in node[1]:
        return len(node) >= 5 and _has_unbound_at(node[4], jv)
    return any(_has_unbound_at(sub, jv) for sub in node[1:])


def _fold_macros_expr(expr: Any) -> Any:
    """Recursively fold canonical core shrdlu v4 forms into readable standard v4 macros."""
    if not isinstance(expr, list) or not expr:
        return expr
    e = [_fold_macros_expr(a) for a in expr]
    h = e[0]

    # (step-index)
    if h == "-" and len(e) == 3 and e[1] in (["scan", 1, 1], ["prefix-sum", 1]) and e[2] == 1:
        return ["step-index"]
    # (prefix-any? pred)
    if (
        h == "<" and len(e) == 3 and e[1] == 0
        and isinstance(e[2], list) and len(e[2]) == 2 and e[2][0] == "prefix-count"
    ):
        return ["prefix-any?", e[2][1]]
    # (prefix-parity pred)
    if (
        h == "<" and len(e) == 3 and e[1] == 0
        and isinstance(e[2], list) and len(e[2]) == 4 and e[2][0] == "scan"
        and e[2][2] == 0 and e[2][3] == -1
        and isinstance(e[2][1], list) and len(e[2][1]) == 4 and e[2][1][0] == "if"
        and e[2][1][2] == -1 and e[2][1][3] == 1
    ):
        return ["prefix-parity", e[2][1][1]]
    # (prefix-count pred) / (prefix-sum x) / (since r)
    if h == "scan" and len(e) == 3:
        if e[1] == 1:
            if isinstance(e[2], list) and len(e[2]) == 4 and e[2][0] == "if" and e[2][2] == 1 and e[2][3] == 0:
                return ["prefix-count", e[2][1]]
            return ["prefix-sum", e[2]]
        if (
            e[1] == e[2] and isinstance(e[1], list) and len(e[1]) == 4
            and e[1][0] == "if" and e[1][2] == 0 and e[1][3] == 1
        ):
            return ["since", e[1][1]]
    # (dict-lookup k v q [def])
    if (
        h == "ref" and len(e) in (3, 4)
        and isinstance(e[1], list) and len(e[1]) == 4 and e[1][0] == "scan-dict" and e[1][1] == 1
    ):
        out_dl = ["dict-lookup", e[1][2], e[1][3], e[2]]
        if len(e) == 4:
            out_dl.append(e[3])
        return out_dl
    # (mode s)
    if h == "argmax" and len(e) == 2 and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "hist":
        return ["mode", e[1][1]]
    # (hist s)
    if (
        h == "mean" and len(e) == 2 and isinstance(e[1], list)
        and len(e[1]) == 3 and e[1][0] == "one-hot"
        and e[1][2] == ["domain", e[1][1]]
    ):
        return ["hist", e[1][1]]
    # (attend (j) ...) -> mean / frac / gather / argmax-of / lookup / lookup-last
    if h == "attend" and len(e) in (4, 5) and isinstance(e[1], list) and len(e[1]) == 1:
        jv = e[1][0]
        sc, val = e[2], e[3]
        has_def = len(e) == 5
        def_ok = (not has_def) or (not _has_unbound_at(e[4], jv))
        # (mean x) / (frac pred)
        if not has_def and sc == 0 and isinstance(val, list) and len(val) == 2 and val[0] == "real":
            inner = val[1]
            if isinstance(inner, list) and len(inner) == 3 and inner[0] == "at" and inner[1] == jv:
                v0 = inner[2]
                if not _has_unbound_at(v0, jv):
                    if isinstance(v0, list) and len(v0) == 4 and v0[0] == "if" and v0[2] == 1.0 and v0[3] == 0.0:
                        return ["frac", v0[1]]
                    return ["mean", v0]
        if isinstance(val, list) and len(val) == 3 and val[0] == "at" and val[1] == jv:
            arr_e = val[2]
            if not _has_unbound_at(arr_e, jv):
                # (argmax-of score val)
                if (
                    not has_def and isinstance(sc, list) and len(sc) == 3
                    and sc[0] == "at" and sc[1] == jv and not _has_unbound_at(sc[2], jv)
                ):
                    return ["argmax-of", sc[2], arr_e]
                # (gather arr idx [def]) / (lookup k v q [def]) / (lookup-last k v q [def])
                if (
                    def_ok
                    and isinstance(sc, list) and len(sc) == 4 and sc[0] == "if"
                    and shrdlu._is_neg_inf(sc[3])
                    and isinstance(sc[1], list) and len(sc[1]) == 3 and sc[1][0] == "="
                ):
                    a1, a2 = sc[1][1], sc[1][2]
                    # Identify query side vs key side `(at j ...)`
                    q_side, k_inner = None, None
                    if isinstance(a2, list) and len(a2) == 3 and a2[0] == "at" and a2[1] == jv:
                        q_side, k_inner = a1, a2[2]
                    elif isinstance(a1, list) and len(a1) == 3 and a1[0] == "at" and a1[1] == jv:
                        q_side, k_inner = a2, a1[2]
                    if (
                        q_side is not None and k_inner is not None
                        and not _has_unbound_at(q_side, jv)
                        and not _has_unbound_at(k_inner, jv)
                    ):
                        is_pos_k = k_inner in ("pos", ["cur-pos"])
                        if sc[2] == 0:
                            if is_pos_k:
                                out_g = ["gather", arr_e, q_side]
                                if has_def:
                                    out_g.append(e[4])
                                return out_g
                            out_lu = ["lookup", k_inner, arr_e, q_side]
                            if has_def:
                                out_lu.append(e[4])
                            return out_lu
                        if isinstance(sc[2], list) and len(sc[2]) == 3 and sc[2][0] == "at" and sc[2][1] == jv and sc[2][2] in ("pos", ["cur-pos"]):
                            out_ll = ["lookup-last", k_inner, arr_e, q_side]
                            if has_def:
                                out_ll.append(e[4])
                            return out_ll
    return e


def _prune_dead_bindings(bindings: list[tuple[str, Any]], final_expr: Any) -> list[Any]:
    """Walk backwards from `final_expr`, keeping only transitively referenced bindings."""
    needed: set[str] = set()
    _collect_refs(final_expr, needed)
    kept_rev: list[tuple[str, Any]] = []
    for name, expr in reversed(bindings):
        if name in needed:
            kept_rev.append((name, expr))
            _collect_refs(expr, needed)
    kept = list(reversed(kept_rev))
    body: list[Any] = [["define", name, expr] for name, expr in kept]
    body.append(final_expr)
    return body


# --- Final Readout Derivation (Block AttnRes Weighted, O(d^2) Gram Matrix) -----------------------

def _extract_final_readout(
    lst: asm.Listing,
    base_run: interp.Run,
    ledger: dict[str, LedgerStream],
    G_U: np.ndarray,
    vs: int,
    x: torch.Tensor,
    cfg: DecompileConfig,
    *,
    superseded_streams: set[str] | None = None,
    ledger_env: dict[str, shrdlu.StreamVal] | None = None,
) -> tuple[Any, str, str, bool]:
    """Derive `(final_expr, final_kind, readout_note, can_be_none)` on `[:vs]`, verified on `[vs:]`."""
    C = lst.out
    r_out = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
    rho = np.sqrt(np.mean(r_out**2, axis=-1, keepdims=True) + EPS)
    base_lg = base_run.logits.detach().cpu().numpy().astype(np.float64)
    base_lg_3 = base_lg[:, None, :] if base_lg.ndim == 2 else base_lg
    Tq = base_lg_3.shape[1]
    base_pred = base_lg_3.argmax(-1) if C > 1 else base_lg_3[..., 0]
    sup = superseded_streams or set()

    def _is_live_non_hole(nm: str, st: LedgerStream) -> bool:
        return (
            not st.is_hole
            and not st.is_feeder
            and nm not in sup
            and not (isinstance(st.expr, list) and st.expr[:1] == ["?"])
        )

    # Block AttnRes readout bank weights on `[:vs]`
    ro_rw = (
        _compute_br_router_weights(base_run, "output", lst.readout_router, b_slice=slice(0, vs))
        if (lst.routing_block_size > 0 and lst.readout_router is not None)
        else None
    )

    stream_energy: list[tuple[str, float]] = []
    for name, st in ledger.items():
        if name == "one" or st.is_feeder or name in sup:
            continue
        d_s = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
        if d_s.shape[1] != Tq:
            continue
        d_eff = d_s.astype(np.float64)
        if ro_rw is not None and 0 <= st.bank < ro_rw.shape[0]:
            w_b = ro_rw[st.bank]
            if float(w_b.mean()) < 0.01:
                continue  # Static overwrite router: skip dead early bank!
            if w_b.shape[1] > Tq and Tq == 1:
                w_b = w_b[:, -1:]
            d_eff = d_eff * w_b[..., None]
        nr_s = (d_eff / rho[:vs]).reshape(-1, lst.d)
        nr_sc = nr_s - nr_s.mean(axis=0, keepdims=True)
        en = float(np.mean(np.sum((nr_sc @ G_U) * nr_sc, axis=-1)))
        if en > 1e-10:
            stream_energy.append((name, en))
    stream_energy.sort(key=lambda kv: -kv[1])

    def sym_slice(st: LedgerStream, sl: slice) -> np.ndarray:
        sv = st.sym[sl]
        return sv[:, -1:] if (Tq == 1 and sv.shape[1] > 1) else sv

    def none_slice(st: LedgerStream, sl: slice) -> np.ndarray | None:
        if st.is_none is None:
            return None
        nv = st.is_none[sl]
        return nv[:, -1:] if (Tq == 1 and nv.shape[1] > 1) else nv

    tr_sl, va_sl = slice(0, vs), slice(vs, None)
    env_tr = None if ledger_env is None else shrdlu.slice_env(ledger_env, tr_sl)
    env_va = None if ledger_env is None else shrdlu.slice_env(ledger_env, va_sl)

    def _eval_ro(
        expr_e: Any,
        x_e: torch.Tensor,
        b_e: list[tuple[str, Any]],
        env_e: dict[str, shrdlu.StreamVal] | None,
    ) -> shrdlu.StreamVal | None:
        if _can_use_cached_env(expr_e, b_e, x_e, env_e):
            return _eval_expr_on_env(lst, expr_e, x_e, [], initial_env=env_e)
        return _eval_expr_on_env(lst, expr_e, x_e, b_e)

    # Check ALL non-hole streams sorted by readout energy (plus any remaining non-hole ledger streams, e.g. L0 `since` refined in L1!)
    cand_names = [n for n, _ in stream_energy if _is_live_non_hole(n, ledger[n])]
    seen_cn = set(cand_names)
    for n_l, st_l in ledger.items():
        if n_l != "one" and _is_live_non_hole(n_l, st_l) and n_l not in seen_cn:
            cand_names.append(n_l)

    # --- Train-only selection (`tr_sl = [:vs]` ONLY; ZERO access to `va_sl` during ranking/selection!) ---
    # Each candidate stores `(sel_expr, sel_kind, sel_note_base, sel_can_none, va_score_fn, va_thresh)`.
    selected: tuple[Any, str, str, bool, Any, float] | None = None

    # 1. Single-stream readout candidates ranked strictly on `tr_sl`
    best_single: tuple[tuple[float, int, int], tuple[Any, str, str, bool, Any, float]] | None = None

    def _consider_single(
        score_tr: float,
        prio: int,
        c_idx: int,
        cand: tuple[Any, str, str, bool, Any, float],
    ) -> None:
        nonlocal best_single
        key = (round(float(score_tr), 6), prio, -c_idx)
        if best_single is None or key > best_single[0]:
            best_single = (key, cand)

    for c_idx, name in enumerate(cand_names):
        st = ledger[name]
        if not _is_live_non_hole(name, st):
            continue
        sq_tr = sym_slice(st, tr_sl)
        nq_tr = none_slice(st, tr_sl)
        has_none_tr = bool(nq_tr is not None and nq_tr.any())

        if C == 1:
            if sq_tr.ndim == 2:
                c_tr = _corr(sq_tr, base_pred[tr_sl])
                if c_tr * c_tr >= 0.94:
                    sx = sq_tr.reshape(-1)
                    sy = base_pred[tr_sl].reshape(-1)
                    xm, ym = float(sx.mean()), float(sy.mean())
                    denom = float(np.sum((sx - xm) ** 2))
                    a_fit = float(np.sum((sx - xm) * (sy - ym)) / denom) if denom > 1e-12 else (1.0 if c_tr >= 0 else -1.0)
                    b_fit = ym - a_fit * xm
                    a_cl = float(_round_clean(a_fit))
                    b_cl = float(_round_clean(b_fit))
                    if abs(a_cl - 1.0) <= 0.05 and abs(b_cl) <= 0.05:
                        ex_s: Any = name
                        pred_tr_s = sq_tr
                        va_fn_s = lambda st_c=st: _r2(base_pred[va_sl], sym_slice(st_c, va_sl))
                        prio_s = 4
                    elif abs(a_cl + 1.0) <= 0.05 and abs(b_cl) <= 0.05:
                        ex_s = ["-", name]
                        pred_tr_s = -sq_tr
                        va_fn_s = lambda st_c=st: _r2(base_pred[va_sl], -sym_slice(st_c, va_sl))
                        prio_s = 3
                    elif abs(b_cl) <= 0.05:
                        ex_s = ["*", a_cl, name]
                        pred_tr_s = a_cl * sq_tr
                        va_fn_s = lambda st_c=st, a_c=a_cl: _r2(base_pred[va_sl], a_c * sym_slice(st_c, va_sl))
                        prio_s = 2
                    else:
                        ex_s = ["+", ["*", a_cl, name], b_cl]
                        pred_tr_s = a_cl * sq_tr + b_cl
                        va_fn_s = lambda st_c=st, a_c=a_cl, b_c=b_cl: _r2(base_pred[va_sl], a_c * sym_slice(st_c, va_sl) + b_c)
                        prio_s = 1
                    r2_tr_s = _r2(base_pred[tr_sl], pred_tr_s)
                    if r2_tr_s >= 0.94:
                        _consider_single(
                            r2_tr_s, prio_s, c_idx,
                            (ex_s, "real", f"scalar regression readout ({shrdlu.format_expr(ex_s)}", False, va_fn_s, 0.94),
                        )
            continue

        if st.kind == "int" and sq_tr.ndim == 2:
            pred_tr_i = np.rint(sq_tr).astype(np.int64)
            if nq_tr is not None:
                pred_tr_i = np.where(nq_tr, C - 1, pred_tr_i)
            ag_tr_i = float((pred_tr_i == base_pred[tr_sl]).mean())
            if ag_tr_i >= cfg.min_causal_agree:
                def _va_int(st_c: LedgerStream = st) -> float:
                    sv_v = np.rint(sym_slice(st_c, va_sl)).astype(np.int64)
                    nv_v = none_slice(st_c, va_sl)
                    if nv_v is not None:
                        sv_v = np.where(nv_v, C - 1, sv_v)
                    return float((sv_v == base_pred[va_sl]).mean())

                _consider_single(
                    ag_tr_i, 4, c_idx,
                    (name, "int", f"direct discrete readout ({name}", has_none_tr or _expr_may_be_none(st.expr), _va_int, cfg.min_causal_agree),
                )
            elif st.domain is not None and st.domain > C:
                valid_o = np.ones_like(pred_tr_i, dtype=bool) if nq_tr is None else (~nq_tr)
                if valid_o.any():
                    off = int(round(float(np.median(pred_tr_i[valid_o] - base_pred[tr_sl][valid_o]))))
                    if off > 0:
                        raw_off_tr = pred_tr_i - off
                        if float(((raw_off_tr[valid_o] >= 0) & (raw_off_tr[valid_o] < C)).mean()) >= 0.98:
                            pred_off_tr = raw_off_tr
                            if nq_tr is not None:
                                pred_off_tr = np.where(nq_tr, C - 1, pred_off_tr)
                            ag_off_tr = float((pred_off_tr == base_pred[tr_sl]).mean())
                            if ag_off_tr >= cfg.min_causal_agree:
                                def _va_off(st_c: LedgerStream = st, off_c: int = off) -> float:
                                    sv_v = np.rint(sym_slice(st_c, va_sl)).astype(np.int64) - off_c
                                    nv_v = none_slice(st_c, va_sl)
                                    if nv_v is not None:
                                        sv_v = np.where(nv_v, C - 1, sv_v)
                                    return float((sv_v == base_pred[va_sl]).mean())

                                _consider_single(
                                    ag_off_tr, 3, c_idx,
                                    (["-", name, off], "int", f"offset discrete readout (- {name} {off}", has_none_tr or _expr_may_be_none(st.expr), _va_off, cfg.min_causal_agree),
                                )
            if isinstance(st.expr, list) and len(st.expr) == 4 and st.expr[0] == "if" and st.expr[3] == 0:
                inner_ex = st.expr[2]
                b_list = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and _is_live_non_hole(k, v)]
                sv_in_tr = _eval_ro(inner_ex, x[tr_sl], b_list, env_tr)
                if sv_in_tr is not None:
                    in_p_tr = np.rint(sv_in_tr.data.cpu().numpy()).astype(np.int64)
                    in_has_n_tr = False
                    if sv_in_tr.is_none is not None:
                        in_n_tr = sv_in_tr.is_none.cpu().numpy()
                        in_has_n_tr = bool(in_n_tr.any())
                        in_p_tr = np.where(in_n_tr, C - 1, in_p_tr)
                    if Tq == 1 and in_p_tr.shape[1] > 1:
                        in_p_tr = in_p_tr[:, -1:]
                    ag_in_tr = float((in_p_tr == base_pred[tr_sl]).mean())
                    if ag_in_tr >= cfg.min_causal_agree:
                        def _va_inner(in_ex_c: Any = inner_ex, bl_c: list[tuple[str, Any]] = b_list) -> float:
                            sv_v = _eval_ro(in_ex_c, x[va_sl], bl_c, env_va)
                            if sv_v is None:
                                return 0.0
                            ip_v = np.rint(sv_v.data.cpu().numpy()).astype(np.int64)
                            if sv_v.is_none is not None:
                                ip_v = np.where(sv_v.is_none.cpu().numpy(), C - 1, ip_v)
                            if Tq == 1 and ip_v.shape[1] > 1:
                                ip_v = ip_v[:, -1:]
                            return float((ip_v == base_pred[va_sl]).mean())

                        _consider_single(
                            ag_in_tr, 2, c_idx,
                            (inner_ex, "int", f"residual-summed inner readout ({name}", in_has_n_tr or _expr_may_be_none(inner_ex), _va_inner, cfg.min_causal_agree),
                        )

        if st.kind == "bool" and C == 2:
            b_tr = (sq_tr > 0.5).astype(np.int64)
            ag_p_tr = float((b_tr == base_pred[tr_sl]).mean())
            ag_n_tr = float(((1 - b_tr) == base_pred[tr_sl]).mean())
            if ag_p_tr >= ag_n_tr and ag_p_tr >= cfg.min_causal_agree:
                _consider_single(
                    ag_p_tr, 4, c_idx,
                    (name, "bool", f"bool readout ({name}", False, lambda st_c=st: float(((sym_slice(st_c, va_sl) > 0.5).astype(np.int64) == base_pred[va_sl]).mean()), cfg.min_causal_agree),
                )
            elif ag_n_tr > ag_p_tr and ag_n_tr >= cfg.min_causal_agree:
                _consider_single(
                    ag_n_tr, 3, c_idx,
                    (["not", name], "bool", f"inverted bool readout ((not {name})", False, lambda st_c=st: float(((1 - (sym_slice(st_c, va_sl) > 0.5).astype(np.int64)) == base_pred[va_sl]).mean()), cfg.min_causal_agree),
                )

        if st.kind == "vec" and sq_tr.ndim == 3 and sq_tr.shape[-1] == C:
            sq_at_b_tr = np.take_along_axis(sq_tr, base_pred[tr_sl][..., None], axis=-1)[..., 0]
            non_const_tr = (sq_tr.max(-1) - sq_tr.min(-1)) > 1e-6
            ag_max_tr = float(((sq_tr.argmax(-1) == base_pred[tr_sl]) | (non_const_tr & ((sq_tr.max(-1) - sq_at_b_tr) < 1e-6))).mean())
            ag_min_tr = float(((sq_tr.argmin(-1) == base_pred[tr_sl]) | (non_const_tr & ((sq_at_b_tr - sq_tr.min(-1)) < 1e-6))).mean())
            if ag_max_tr >= ag_min_tr and ag_max_tr >= cfg.min_causal_agree:
                def _va_argmax(st_c: LedgerStream = st) -> float:
                    sv_v = sym_slice(st_c, va_sl)
                    at_b = np.take_along_axis(sv_v, base_pred[va_sl][..., None], axis=-1)[..., 0]
                    nc = (sv_v.max(-1) - sv_v.min(-1)) > 1e-6
                    return float(((sv_v.argmax(-1) == base_pred[va_sl]) | (nc & ((sv_v.max(-1) - at_b) < 1e-6))).mean())

                _consider_single(ag_max_tr, 4, c_idx, (["argmax", name], "int", f"argmax readout ({name}", False, _va_argmax, cfg.min_causal_agree))
            elif ag_min_tr > ag_max_tr and ag_min_tr >= cfg.min_causal_agree:
                def _va_argmin(st_c: LedgerStream = st) -> float:
                    sv_v = sym_slice(st_c, va_sl)
                    at_b = np.take_along_axis(sv_v, base_pred[va_sl][..., None], axis=-1)[..., 0]
                    nc = (sv_v.max(-1) - sv_v.min(-1)) > 1e-6
                    return float(((sv_v.argmin(-1) == base_pred[va_sl]) | (nc & ((at_b - sv_v.min(-1)) < 1e-6))).mean())

                _consider_single(ag_min_tr, 3, c_idx, (["argmin", name], "int", f"argmin readout ({name}", False, _va_argmin, cfg.min_causal_agree))

        if st.kind == "vec" and sq_tr.ndim == 3 and C > 1 and sq_tr.shape[-1] <= cfg.max_discrete_table:
            s_tr_sum = sq_tr.sum(axis=-1)
            s_tr_int = np.rint(s_tr_sum).astype(np.int64)
            ag_vs_tr = float((s_tr_int == base_pred[tr_sl]).mean())
            if (
                float(np.max(np.abs(s_tr_sum - s_tr_int))) <= 0.05
                and int(s_tr_int.min()) >= 0
                and int(s_tr_int.max()) < C
                and ag_vs_tr >= cfg.min_causal_agree
            ):
                _consider_single(
                    ag_vs_tr, 3, c_idx,
                    (["int", ["+", name]], "int", f"vec sum discrete readout ((int (+ {name}))", False, lambda st_c=st: float((np.rint(sym_slice(st_c, va_sl).sum(axis=-1)).astype(np.int64) == base_pred[va_sl]).mean()), cfg.min_causal_agree),
                )

        if st.kind in ("real", "int") and sq_tr.ndim == 2 and 3 <= C <= cfg.max_discrete_table:
            bin_res = _derive_1d_bin_readout(sq_tr, base_lg_3[tr_sl], name, C)
            if bin_res is not None:
                b_ex = bin_res[0]
                is_neg_b = isinstance(b_ex[1], list) and b_ex[1][0] == "-"
                cuts_v = b_ex[2][1:]
                ag_b_tr = float((np.digitize(-sq_tr if is_neg_b else sq_tr, cuts_v) == base_pred[tr_sl]).mean())
                if ag_b_tr >= cfg.min_causal_agree:
                    def _va_bin(st_c: LedgerStream = st, neg_c: bool = is_neg_b, cv_c: Any = cuts_v) -> float:
                        sv_v = sym_slice(st_c, va_sl)
                        return float((np.digitize(-sv_v if neg_c else sv_v, cv_c) == base_pred[va_sl]).mean())

                    _consider_single(ag_b_tr, 1, c_idx, (b_ex, "int", f"1D bin readout ({name}", False, _va_bin, cfg.min_causal_agree))
            bin_sc = _derive_1d_bin_readout(sq_tr * float(lst.n), base_lg_3[tr_sl], ["*", name, "n"], C)
            if bin_sc is not None:
                b_ex_sc = bin_sc[0]
                is_neg_sc = isinstance(b_ex_sc[1], list) and b_ex_sc[1][0] == "-"
                cuts_sc = b_ex_sc[2][1:]
                sc_tr = sq_tr * float(lst.n)
                ag_sc_tr = float((np.digitize(-sc_tr if is_neg_sc else sc_tr, cuts_sc) == base_pred[tr_sl]).mean())
                if ag_sc_tr >= cfg.min_causal_agree:
                    def _va_bin_sc(st_c: LedgerStream = st, neg_c: bool = is_neg_sc, cv_c: Any = cuts_sc) -> float:
                        sv_v = sym_slice(st_c, va_sl) * float(lst.n)
                        return float((np.digitize(-sv_v if neg_c else sv_v, cv_c) == base_pred[va_sl]).mean())

                    _consider_single(ag_sc_tr, 0, c_idx, (b_ex_sc, "int", f"scaled 1D bin readout (* {name} n", False, _va_bin_sc, cfg.min_causal_agree))

    if best_single is not None:
        selected = best_single[1]

    # 2. [Z3] Residual-default merge at readout: strictly selected on train `[:vs]`!
    if selected is None and C > 1:
        def _stream_ord(st_o: LedgerStream) -> tuple[int, int]:
            sub_o = -1 if st_o.sublayer == "embed" else (0 if st_o.sublayer == "attn" else 1)
            return (int(st_o.layer), sub_o)

        best_merge: tuple[tuple[float, int], LedgerStream, LedgerStream] | None = None
        for nm_a in cand_names:
            sa = ledger[nm_a]
            if not _is_live_non_hole(nm_a, sa) or sa.kind != "int" or sa.is_none is None or sa.domain is None:
                continue
            nq_a_tr = none_slice(sa, tr_sl)
            if nq_a_tr is None:
                continue
            p_none_tr = float(nq_a_tr.mean())
            if not (0.02 < p_none_tr < 0.95):
                continue
            sq_a_tr = np.rint(sym_slice(sa, tr_sl)).astype(np.int64)
            if sq_a_tr.ndim != 2:
                continue
            ord_a = _stream_ord(sa)
            for nm_b in cand_names:
                if nm_b == nm_a:
                    continue
                sb = ledger[nm_b]
                if not _is_live_non_hole(nm_b, sb) or sb.kind != "int" or sb.domain != sa.domain:
                    continue
                if _stream_ord(sb) >= ord_a:
                    continue
                sq_b_tr = np.rint(sym_slice(sb, tr_sl)).astype(np.int64)
                if sq_b_tr.shape != sq_a_tr.shape:
                    continue
                nq_b_tr = none_slice(sb, tr_sl)
                pred_m_tr = np.where(nq_a_tr, sq_b_tr, sq_a_tr)
                if nq_b_tr is not None:
                    pred_m_tr = np.where(nq_a_tr & nq_b_tr, C - 1, pred_m_tr)
                ag_m_tr = float((pred_m_tr == base_pred[tr_sl]).mean())
                if ag_m_tr >= cfg.min_causal_agree:
                    key_m = (round(ag_m_tr, 6), 1 if nm_b == "in" else 0)
                    if best_merge is None or key_m > best_merge[0]:
                        best_merge = (key_m, sa, sb)
        if best_merge is not None:
            _, sa_m, sb_m = best_merge
            nq_a_tr_m = none_slice(sa_m, tr_sl)
            nq_b_tr_m = none_slice(sb_m, tr_sl)
            has_none_m = bool(nq_b_tr_m is not None and nq_a_tr_m is not None and (nq_a_tr_m & nq_b_tr_m).any())

            def _va_merge(sa_c: LedgerStream = sa_m, sb_c: LedgerStream = sb_m) -> float:
                nq_a_v = none_slice(sa_c, va_sl)
                assert nq_a_v is not None
                sq_a_v = np.rint(sym_slice(sa_c, va_sl)).astype(np.int64)
                sq_b_v = np.rint(sym_slice(sb_c, va_sl)).astype(np.int64)
                nq_b_v = none_slice(sb_c, va_sl)
                pm_v = np.where(nq_a_v, sq_b_v, sq_a_v)
                if nq_b_v is not None:
                    pm_v = np.where(nq_a_v & nq_b_v, C - 1, pm_v)
                return float((pm_v == base_pred[va_sl]).mean())

            selected = (
                ["if", ["none?", sa_m.name], sb_m.name, sa_m.name],
                "int",
                f"residual-default merge ((if (none? {sa_m.name}) {sb_m.name} {sa_m.name})",
                has_none_m,
                _va_merge,
                cfg.min_causal_agree,
            )

    # 3. Multi-stream final readout: select strictly on `tr_sl`!
    top_live = [n for n, _ in stream_energy[:5] if _is_live_non_hole(n, ledger[n])]
    T_seq = int(x.shape[1])
    can_cur_pos_ro = (lst.arch != "btga") or lst.pos_embed
    if selected is None and len(top_live) >= 2:
        best_multi: tuple[tuple[float, int], tuple[Any, str, str, bool, Any, float]] | None = None

        def _consider_multi(score_tr: float, prio: int, cand: tuple[Any, str, str, bool, Any, float]) -> None:
            nonlocal best_multi
            key = (round(float(score_tr), 6), prio)
            if best_multi is None or key > best_multi[0]:
                best_multi = (key, cand)

        # 3a. `(ref vec_s idx_s)` -> scalar or scaled integer count (e.g. `hist`, `count_prev`!)
        for i_a in range(len(top_live)):
            for i_b in range(len(top_live)):
                if i_a == i_b:
                    continue
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind == "vec" and sb.kind == "int" and sa.domain is not None and sb.domain == sa.domain:
                    vq_tr = sym_slice(sa, tr_sl)
                    if vq_tr.ndim == 3 and vq_tr.shape[-1] == sa.domain:
                        iq_tr = np.clip(np.rint(sym_slice(sb, tr_sl)).astype(np.int64), 0, sa.domain - 1)
                        rv_tr = np.take_along_axis(vq_tr, iq_tr[..., None], axis=-1)[..., 0]
                        if C > 1:
                            ag_raw_tr = float((np.rint(rv_tr).astype(np.int64) == base_pred[tr_sl]).mean())
                            if ag_raw_tr >= cfg.min_causal_agree:
                                def _va_ref_raw(sa_c: LedgerStream = sa, sb_c: LedgerStream = sb) -> float:
                                    iq_v = np.clip(np.rint(sym_slice(sb_c, va_sl)).astype(np.int64), 0, sa_c.domain - 1)
                                    rv_v = np.take_along_axis(sym_slice(sa_c, va_sl), iq_v[..., None], axis=-1)[..., 0]
                                    return float((np.rint(rv_v).astype(np.int64) == base_pred[va_sl]).mean())

                                _consider_multi(ag_raw_tr, 4, (["int", ["ref", sa.name, sb.name]], "int", f"readout vec ref ({sa.name}[{sb.name}]", False, _va_ref_raw, cfg.min_causal_agree))
                            if (not lst.causal) or Tq == 1 or can_cur_pos_ro:
                                clen = (np.arange(1, T_seq + 1, dtype=np.float64)[None, :] if (lst.causal and Tq > 1) else np.full((1, Tq), float(T_seq)))
                                ag_sc_tr = float((np.rint(rv_tr * clen).astype(np.int64) == base_pred[tr_sl]).mean())
                                if ag_sc_tr >= cfg.min_causal_agree:
                                    len_e: Any = ["cur-len"] if (lst.causal and Tq > 1) else "n"

                                    def _va_ref_sc(sa_c: LedgerStream = sa, sb_c: LedgerStream = sb, cl_c: np.ndarray = clen) -> float:
                                        iq_v = np.clip(np.rint(sym_slice(sb_c, va_sl)).astype(np.int64), 0, sa_c.domain - 1)
                                        rv_v = np.take_along_axis(sym_slice(sa_c, va_sl), iq_v[..., None], axis=-1)[..., 0]
                                        return float((np.rint(rv_v * cl_c).astype(np.int64) == base_pred[va_sl]).mean())

                                    _consider_multi(ag_sc_tr, 3, (["int", ["*", ["ref", sa.name, sb.name], len_e]], "int", f"readout scaled vec ref ({sa.name}[{sb.name}]", False, _va_ref_sc, cfg.min_causal_agree))
                            b_rv = _derive_1d_bin_readout(rv_tr, base_lg_3[tr_sl], ["ref", sa.name, sb.name], C)
                            if b_rv is not None:
                                cuts_rv = b_rv[0][2][1:]
                                is_neg_rv = isinstance(b_rv[0][1], list) and b_rv[0][1][0] == "-"
                                ag_brv_tr = float((np.digitize(-rv_tr if is_neg_rv else rv_tr, cuts_rv) == base_pred[tr_sl]).mean())
                                if ag_brv_tr >= cfg.min_causal_agree:
                                    def _va_ref_bin(sa_c: LedgerStream = sa, sb_c: LedgerStream = sb, neg_c: bool = is_neg_rv, cv_c: Any = cuts_rv) -> float:
                                        iq_v = np.clip(np.rint(sym_slice(sb_c, va_sl)).astype(np.int64), 0, sa_c.domain - 1)
                                        rv_v = np.take_along_axis(sym_slice(sa_c, va_sl), iq_v[..., None], axis=-1)[..., 0]
                                        return float((np.digitize(-rv_v if neg_c else rv_v, cv_c) == base_pred[va_sl]).mean())

                                    _consider_multi(ag_brv_tr, 1, (b_rv[0], "int", f"readout binned vec ref ({sa.name}[{sb.name}]", False, _va_ref_bin, cfg.min_causal_agree))
        # 3b. Pairwise integer / real / bool combinations (strictly selected on `tr_sl`!)
        for i_a in range(min(4, len(top_live))):
            for i_b in range(i_a + 1, min(4, len(top_live))):
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind in ("vec", "dict") or sb.kind in ("vec", "dict"):
                    continue
                qa_tr, qb_tr = sym_slice(sa, tr_sl), sym_slice(sb, tr_sl)
                if qa_tr.ndim != 2 or qb_tr.ndim != 2:
                    continue
                if C == 1:
                    for ex2, arr_tr, fn_v in (
                        (["+", sa.name, sb.name], qa_tr + qb_tr, lambda a, b: a + b),
                        (["-", sa.name, sb.name], qa_tr - qb_tr, lambda a, b: a - b),
                        (["-", sb.name, sa.name], qb_tr - qa_tr, lambda a, b: b - a),
                        (["max", sa.name, sb.name], np.maximum(qa_tr, qb_tr), np.maximum),
                        (["min", sa.name, sb.name], np.minimum(qa_tr, qb_tr), np.minimum),
                    ):
                        r2_2 = _r2(base_pred[tr_sl], arr_tr)
                        if r2_2 >= 0.94:
                            _consider_multi(
                                r2_2, 2,
                                (ex2, "real", f"readout 2-stream ({shrdlu.format_expr(ex2)}", False, lambda sa_c=sa, sb_c=sb, f_c=fn_v: _r2(base_pred[va_sl], f_c(sym_slice(sa_c, va_sl), sym_slice(sb_c, va_sl))), 0.94),
                            )
                elif C >= 3 and sa.kind == "int" and sb.kind == "int":
                    ia_tr, ib_tr = np.rint(qa_tr).astype(np.int64), np.rint(qb_tr).astype(np.int64)
                    for ex2, pr_tr, fn_v in (
                        (["%", ["+", sa.name, sb.name], C], (ia_tr + ib_tr) % C, lambda a, b: (a + b) % C),
                        (["%", ["-", sa.name, sb.name], C], (ia_tr - ib_tr) % C, lambda a, b: (a - b) % C),
                        (["%", ["-", sb.name, sa.name], C], (ib_tr - ia_tr) % C, lambda a, b: (b - a) % C),
                        (["+", sa.name, sb.name], ia_tr + ib_tr, lambda a, b: a + b),
                        (["max", sa.name, sb.name], np.maximum(ia_tr, ib_tr), np.maximum),
                        (["min", sa.name, sb.name], np.minimum(ia_tr, ib_tr), np.minimum),
                    ):
                        ag_2 = float((pr_tr == base_pred[tr_sl]).mean())
                        if ag_2 >= cfg.min_causal_agree:
                            _consider_multi(
                                ag_2, 2,
                                (ex2, "int", f"readout 2-stream ({shrdlu.format_expr(ex2)}", False, lambda sa_c=sa, sb_c=sb, f_c=fn_v: float((f_c(np.rint(sym_slice(sa_c, va_sl)).astype(np.int64), np.rint(sym_slice(sb_c, va_sl)).astype(np.int64)) == base_pred[va_sl]).mean()), cfg.min_causal_agree),
                            )
                elif C == 2 and sa.kind == "bool" and sb.kind == "bool":
                    ba_t, bb_t = qa_tr > 0.5, qb_tr > 0.5
                    for ex2, pr_tr, fn_v in (
                        (["and", sa.name, sb.name], (ba_t & bb_t).astype(np.int64), lambda a, b: (a & b).astype(np.int64)),
                        (["or", sa.name, sb.name], (ba_t | bb_t).astype(np.int64), lambda a, b: (a | b).astype(np.int64)),
                        (["<>", sa.name, sb.name], (ba_t ^ bb_t).astype(np.int64), lambda a, b: (a ^ b).astype(np.int64)),
                        (["=", sa.name, sb.name], (ba_t == bb_t).astype(np.int64), lambda a, b: (a == b).astype(np.int64)),
                    ):
                        ag_2 = float((pr_tr == base_pred[tr_sl]).mean())
                        if ag_2 >= cfg.min_causal_agree:
                            _consider_multi(
                                ag_2, 2,
                                (ex2, "bool", f"readout 2-bool ({shrdlu.format_expr(ex2)}", False, lambda sa_c=sa, sb_c=sb, f_c=fn_v: float((f_c(sym_slice(sa_c, va_sl) > 0.5, sym_slice(sb_c, va_sl) > 0.5) == base_pred[va_sl]).mean()), cfg.min_causal_agree),
                            )
        if best_multi is not None:
            selected = best_multi[1]

    # 4. Disjoint gated-frac streams -> v4 `(count-of v)` readout (selected strictly on `tr_sl`!)
    if selected is None and C > 1 and lst.arch != "bgdn" and can_cur_pos_ro:
        frac_by_var: dict[str, list[LedgerStream]] = {}
        for nm_f, _ in stream_energy[:12]:
            st_f = ledger[nm_f]
            if not _is_live_non_hole(nm_f, st_f):
                continue
            ex_f = st_f.expr
            if (
                isinstance(ex_f, list) and len(ex_f) == 4 and ex_f[0] == "if"
                and isinstance(ex_f[2], list) and len(ex_f[2]) == 2 and ex_f[2][0] == "frac"
                and isinstance(ex_f[1], list) and len(ex_f[1]) == 3 and ex_f[1][0] in ("=", "<>")
                and isinstance(ex_f[1][1], str) and ex_f[1][1] in ledger
            ):
                frac_by_var.setdefault(ex_f[1][1], []).append(st_f)
        b_list_ro = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and _is_live_non_hole(k, v)]
        best_co: tuple[float, tuple[Any, str, str, bool, Any, float]] | None = None
        for v_nm, st_list in frac_by_var.items():
            if len(st_list) >= 2 and ledger[v_nm].kind == "int":
                sv_co_tr = _eval_ro(["count-of", v_nm], x[tr_sl], b_list_ro, env_tr)
                if sv_co_tr is not None:
                    co_tr = np.rint(sv_co_tr.data.cpu().numpy()).astype(np.int64)
                    if Tq == 1 and co_tr.shape[1] > 1:
                        co_tr = co_tr[:, -1:]
                    ag_co_tr = float((co_tr == base_pred[tr_sl]).mean())
                    if ag_co_tr >= cfg.min_causal_agree and (best_co is None or ag_co_tr > best_co[0]):
                        def _va_co(v_c: str = v_nm, bl_c: list[tuple[str, Any]] = b_list_ro) -> float:
                            sv_v = _eval_ro(["count-of", v_c], x[va_sl], bl_c, env_va)
                            if sv_v is None:
                                return 0.0
                            co_v = np.rint(sv_v.data.cpu().numpy()).astype(np.int64)
                            if Tq == 1 and co_v.shape[1] > 1:
                                co_v = co_v[:, -1:]
                            return float((co_v == base_pred[va_sl]).mean())

                        best_co = (ag_co_tr, (["count-of", v_nm], "int", f"readout summed disjoint count-of ({v_nm}", False, _va_co, cfg.min_causal_agree))
        if best_co is not None:
            selected = best_co[1]

    # 5. 0-MLP `cumsum` sort at readout (strictly selected on `tr_sl`!)
    if selected is None:
        vec_names = [n for n, _ in stream_energy[:6] if _is_live_non_hole(n, ledger[n]) and ledger[n].kind == "vec"]
        pos_cand = next((st for nm_p, st in ledger.items() if st.is_pos and _is_live_non_hole(nm_p, st)), None)
        if vec_names and pos_cand is not None and C <= cfg.max_discrete_table:
            vn = vec_names[0]
            vs_s = ledger[vn]
            if vs_s.domain == C:
                vq_tr, pq_tr = sym_slice(vs_s, tr_sl), sym_slice(pos_cand, tr_sl)
                cdf_tr = np.cumsum(vq_tr, axis=-1) * float(lst.n)
                sp_tr = np.argmax(pq_tr[..., None] < cdf_tr - 1e-6, axis=-1)
                sp_tr = np.where(~(pq_tr[..., None] < cdf_tr - 1e-6).any(axis=-1), C - 1, sp_tr)
                if float((sp_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree:
                    clauses = [[["<", pos_cand.name, ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                    clauses.append(["else", C - 1])

                    def _va_cumsum(vs_c: LedgerStream = vs_s, pc_c: LedgerStream = pos_cand) -> float:
                        vq_v, pq_v = sym_slice(vs_c, va_sl), sym_slice(pc_c, va_sl)
                        cdf_v = np.cumsum(vq_v, axis=-1) * float(lst.n)
                        sp_v = np.argmax(pq_v[..., None] < cdf_v - 1e-6, axis=-1)
                        sp_v = np.where(~(pq_v[..., None] < cdf_v - 1e-6).any(axis=-1), C - 1, sp_v)
                        return float((sp_v == base_pred[va_sl]).mean())

                    selected = (
                        ["let", [["_cdf", ["cumsum", vn]]], ["cond", *clauses]],
                        "int",
                        "readout cumsum sort (",
                        False,
                        _va_cumsum,
                        cfg.min_causal_agree,
                    )

    # --- Single-shot held-out verification on `va_sl` for the ONE train-selected readout ---
    if selected is not None:
        sel_ex, sel_kind, sel_note_base, sel_can_none, va_score_fn, va_thresh = selected
        va_score = float(va_score_fn())
        if va_score >= va_thresh:
            tag_m = "R2" if C == 1 else "agree"
            sep_m = "" if sel_note_base.endswith("(") else ", "
            return (sel_ex, sel_kind, f"{sel_note_base}{sep_m}{tag_m}={va_score:.3f})", sel_can_none)

    top_in = [n for n, _ in stream_energy[:3]]
    htype: Any = "real" if C == 1 else ["vec", "out"]
    return (_hole_expr(top_in, htype), "hole", "unfactored readout", False)


# --- Dynamic Block AttnRes Router Lifter (Ledger Side) -------------------------------------------

def _try_lift_ledger_router(
    lst: asm.Listing,
    base_run: interp.Run,
    site: str,
    l: int | None,
    router: tuple[np.ndarray, np.ndarray] | None,
    ledger: dict[str, LedgerStream],
    vs: int,
    router_info: dict[str, Any] | None,
) -> tuple[Any, str, int | None, np.ndarray, str] | None:
    """Inspect a Block AttnRes router for dynamic bank switching (`Var(w_b(x)) > 0.02`).

    Returns `(expr, kind, domain, blended_delta, note)` when a clean `(if cond bank_a bank_b)`
    or `(if~ gate bank_a bank_b)` switch is found, else None.
    """
    if router is None:
        return None
    rw_all = _compute_br_router_weights(base_run, site, router)
    if rw_all is None or rw_all.shape[0] < 2:
        return None
    rw_tr = rw_all[:, :vs, :]  # [N_src, vs, Tq]
    var_by_bank = np.var(rw_tr, axis=(1, 2))
    max_var = float(var_by_bank.max())
    if max_var <= 0.02:
        return None

    # Find top 2 competing banks by variance
    order_b = np.argsort(-var_by_bank)
    b_hi, b_lo = int(order_b[0]), int(order_b[1])
    w_hi_tr = rw_tr[b_hi]

    # Find representative non-hole streams from bank `b_hi` and bank `b_lo`
    def _best_bank_stream(b_idx: int) -> LedgerStream | None:
        cands = [st for st in ledger.values() if not st.is_hole and not st.is_feeder and st.name != "one" and st.bank == b_idx]
        if not cands:
            return None
        return max(cands, key=lambda st: float(np.var(st.delta[:vs])))

    st_a = _best_bank_stream(b_hi)
    st_b = _best_bank_stream(b_lo)
    if st_a is None or st_b is None or st_a.kind != st_b.kind or st_a.kind == "dict":
        return None

    # Attribute `w_hi_tr` against existing scalar ledger streams
    best_cond: tuple[Any, float, str] | None = None
    for sn, st in ledger.items():
        if st.is_hole or st.is_feeder or sn == "one" or st.kind in ("vec", "dict"):
            continue
        s_tr = st.sym[:vs, -1:] if (w_hi_tr.shape[1] == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
        if s_tr.shape != w_hi_tr.shape:
            continue
        c1d = _analyze_1d_curve(s_tr, w_hi_tr, sn, st.kind, st.domain)
        if c1d is not None and c1d[1] >= 0.85:
            if best_cond is None or c1d[1] > best_cond[1]:
                best_cond = c1d

    if best_cond is None:
        return None
    cond_ex, r2_rt, cond_k = best_cond
    is_sharp = float(np.mean((w_hi_tr > 0.85) | (w_hi_tr < 0.15))) >= 0.80
    # Compute router's weighted output delta
    Tq = rw_all.shape[2]
    da = st_a.delta[:, -1:] if (Tq == 1 and st_a.delta.shape[1] > 1) else st_a.delta
    db = st_b.delta[:, -1:] if (Tq == 1 and st_b.delta.shape[1] > 1) else st_b.delta
    blend_delta = rw_all[b_hi][..., None] * da + rw_all[b_lo][..., None] * db

    if is_sharp and cond_k == "bool":
        ex_rt: Any = ["if", cond_ex, st_a.name, st_b.name]
        return (ex_rt, st_a.kind, st_a.domain, blend_delta, f"dynamic router sharp switch ({site}, bank {b_hi}/{b_lo}, r2={r2_rt:.2f})")
    if st_a.kind in ("real", "vec") and cond_k == "real":
        ex_rt = ["if~", cond_ex, st_a.name, st_b.name]
        return (ex_rt, st_a.kind, st_a.domain, blend_delta, f"dynamic router soft blend ({site}, bank {b_hi}/{b_lo}, r2={r2_rt:.2f})")
    return None
