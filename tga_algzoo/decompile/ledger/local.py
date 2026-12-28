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

            derived = False
            # Lever 2: When an `is_final_layer` MLP bank reads upstream hole streams (e.g. L0 Fourier trig products),
            # try input-anchored composite MLP lifting strictly on `[:vs]` before emitting a hole!
            if any(ledger[rn].is_hole for rn in r_streams):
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

            # --- Case 1: Single input stream `s1` ---
            if len(r_streams) == 1:
                s1 = ledger[r_streams[0]]
                sq1 = sym_tr(s1)

                # 1a. `vec` stream -> v4 `argmax` / `argmin` / `(ref v k)` / `(+ v)`
                if s1.kind == "vec" and sq1.ndim == 3:
                    V_len = int(sq1.shape[-1])
                    if C <= cfg.max_discrete_table and V_len == C:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == sq1.argmax(-1)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmax", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmax",
                            })
                            derived = True
                        elif float((lg_b.argmax(-1) == sq1.argmin(-1)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmin", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmin",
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

                # 1b. 1D -> C-class `bin` readout
                if not derived and is_final_layer and s1.kind in ("real", "int") and 3 <= C <= cfg.max_discrete_table:
                    lg_b = delta_tr @ W_U.T
                    bin_res = _derive_1d_bin_readout(sq1, lg_b, s1.name, C)
                    if bin_res is not None:
                        banks.append({
                            "kind": "int", "domain": C, "expr": bin_res[0],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"mlp 1D bin readout (agree={bin_res[1]:.3f})",
                        })
                        derived = True

                # 1c. 1D scalar response geometry
                if not derived and rank1_frac > 0.72 and s1.kind != "vec":
                    res_1d = _analyze_1d_curve(sq1, pc1_tr, s1.name, s1.kind, s1.domain)
                    if res_1d is not None:
                        ex1, _r2v, k1 = res_1d
                        banks.append({
                            "kind": k1, "domain": 2 if k1 == "bool" else s1.domain, "expr": ex1,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp 1D curve",
                        })
                        derived = True

                # 1d. Invertible identity re-encoding / readout cleanup of discrete `s1`
                if not derived and s1.kind == "int" and s1.domain is not None and 2 <= s1.domain <= 32:
                    if is_final_layer and s1.domain <= C <= cfg.max_discrete_table:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == np.rint(sq1)).mean()) >= 0.96:
                            banks.append({
                                "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"identity readout cleanup of {s1.name}",
                            })
                            derived = True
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
                    "expr": _hole_expr(list(r_streams), htype),
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": f"unfactored local bank ({', '.join(r_streams)})",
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
        # (mean x) / (frac pred)
        if not has_def and sc == 0 and isinstance(val, list) and len(val) == 2 and val[0] == "real":
            inner = val[1]
            if isinstance(inner, list) and len(inner) == 3 and inner[0] == "at" and inner[1] == jv:
                v0 = inner[2]
                if isinstance(v0, list) and len(v0) == 4 and v0[0] == "if" and v0[2] == 1.0 and v0[3] == 0.0:
                    return ["frac", v0[1]]
                return ["mean", v0]
        if isinstance(val, list) and len(val) == 3 and val[0] == "at" and val[1] == jv:
            arr_e = val[2]
            # (argmax-of score val)
            if not has_def and isinstance(sc, list) and len(sc) == 3 and sc[0] == "at" and sc[1] == jv:
                return ["argmax-of", sc[2], arr_e]
            # (gather arr idx [def]) / (lookup k v q [def]) / (lookup-last k v q [def])
            if (
                isinstance(sc, list) and len(sc) == 4 and sc[0] == "if"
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
                if q_side is not None and k_inner is not None:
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

    # Check ALL non-hole streams sorted by readout energy (plus any remaining non-hole ledger streams, e.g. L0 `since` refined in L1!)
    cand_names = [n for n, _ in stream_energy if _is_live_non_hole(n, ledger[n])]
    seen_cn = set(cand_names)
    for n_l, st_l in ledger.items():
        if n_l != "one" and _is_live_non_hole(n_l, st_l) and n_l not in seen_cn:
            cand_names.append(n_l)

    for name in cand_names:
        st = ledger[name]
        if not _is_live_non_hole(name, st):
            continue
        sq_tr, sq_va = sym_slice(st, tr_sl), sym_slice(st, va_sl)
        nq_tr, nq_va = none_slice(st, tr_sl), none_slice(st, va_sl)
        has_none = bool((nq_tr is not None and nq_tr.any()) or (nq_va is not None and nq_va.any()))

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
                        ex: Any = name
                        pred_v = sq_va
                    elif abs(a_cl + 1.0) <= 0.05 and abs(b_cl) <= 0.05:
                        ex = ["-", name]
                        pred_v = -sq_va
                    elif abs(b_cl) <= 0.05:
                        ex = ["*", a_cl, name]
                        pred_v = a_cl * sq_va
                    else:
                        ex = ["+", ["*", a_cl, name], b_cl]
                        pred_v = a_cl * sq_va + b_cl
                    r2_v = _r2(base_pred[va_sl], pred_v)
                    if r2_v >= 0.94:
                        return (ex, "real", f"scalar regression readout ({shrdlu.format_expr(ex)}, R2={r2_v:.3f})", False)
            continue

        if st.kind == "int" and sq_va.ndim == 2:
            pred_s = np.rint(sq_va).astype(np.int64)
            if nq_va is not None:
                pred_s = np.where(nq_va, C - 1, pred_s)
            agree = float((pred_s == base_pred[va_sl]).mean())
            if agree >= cfg.min_causal_agree:
                return (name, "int", f"direct discrete readout ({name}, agree={agree:.3f})", has_none or _expr_may_be_none(st.expr))
            if st.domain is not None and st.domain > C:
                pred_tr_s = np.rint(sq_tr).astype(np.int64)
                nq_tr = none_slice(st, tr_sl)
                valid_o = np.ones_like(pred_tr_s, dtype=bool) if nq_tr is None else (~nq_tr)
                if valid_o.any():
                    off = int(round(float(np.median(pred_tr_s[valid_o] - base_pred[tr_sl][valid_o]))))
                    if off > 0:
                        pred_off = np.clip(pred_s - off, 0, C - 1)
                        if nq_va is not None:
                            pred_off = np.where(nq_va, C - 1, pred_off)
                        agree_off = float((pred_off == base_pred[va_sl]).mean())
                        if agree_off >= cfg.min_causal_agree:
                            return (["-", name, off], "int", f"offset discrete readout (- {name} {off}, agree={agree_off:.3f})", has_none or _expr_may_be_none(st.expr))
            if isinstance(st.expr, list) and len(st.expr) == 4 and st.expr[0] == "if" and st.expr[3] == 0:
                inner_ex = st.expr[2]
                b_list = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and _is_live_non_hole(k, v)]
                sv_in = _eval_expr_on_env(lst, inner_ex, x[va_sl], b_list)
                if sv_in is not None:
                    in_p = np.rint(sv_in.data.cpu().numpy()).astype(np.int64)
                    in_has_n = False
                    if sv_in.is_none is not None:
                        in_n_np = sv_in.is_none.cpu().numpy()
                        in_has_n = bool(in_n_np.any())
                        in_p = np.where(in_n_np, C - 1, in_p)
                    if Tq == 1 and in_p.shape[1] > 1:
                        in_p = in_p[:, -1:]
                    ag_in = float((in_p == base_pred[va_sl]).mean())
                    if ag_in >= cfg.min_causal_agree:
                        return (inner_ex, "int", f"residual-summed inner readout ({name}, agree={ag_in:.3f})", in_has_n or _expr_may_be_none(inner_ex))

        if st.kind == "bool" and C == 2:
            b_val = (sq_va > 0.5).astype(np.int64)
            ag_p = float((b_val == base_pred[va_sl]).mean())
            ag_n = float(((1 - b_val) == base_pred[va_sl]).mean())
            if ag_p >= cfg.min_causal_agree:
                return (name, "bool", f"bool readout ({name}, agree={ag_p:.3f})", False)
            if ag_n >= cfg.min_causal_agree:
                return (["not", name], "bool", f"inverted bool readout ((not {name}), agree={ag_n:.3f})", False)

        if st.kind == "vec" and sq_va.ndim == 3 and sq_va.shape[-1] == C:
            sq_at_b = np.take_along_axis(sq_va, base_pred[va_sl][..., None], axis=-1)[..., 0]
            non_const = (sq_va.max(-1) - sq_va.min(-1)) > 1e-6
            ag_max = float(((sq_va.argmax(-1) == base_pred[va_sl]) | (non_const & ((sq_va.max(-1) - sq_at_b) < 1e-6))).mean())
            ag_min = float(((sq_va.argmin(-1) == base_pred[va_sl]) | (non_const & ((sq_at_b - sq_va.min(-1)) < 1e-6))).mean())
            if ag_max >= cfg.min_causal_agree:
                return (["argmax", name], "int", f"argmax readout ({name}, agree={ag_max:.3f})", False)
            if ag_min >= cfg.min_causal_agree:
                return (["argmin", name], "int", f"argmin readout ({name}, agree={ag_min:.3f})", False)

        if st.kind in ("real", "int") and sq_tr.ndim == 2 and 3 <= C <= cfg.max_discrete_table:
            bin_res = _derive_1d_bin_readout(sq_tr, base_lg_3[tr_sl], name, C)
            if bin_res is not None:
                b_ex = bin_res[0]
                s_va_eff = -sq_va if (isinstance(b_ex[1], list) and b_ex[1][0] == "-") else sq_va
                cuts_v = b_ex[2][1:]  # skip `"vec"` head
                ag_va = float((np.digitize(s_va_eff, cuts_v) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "int", f"1D bin readout ({name}, agree={ag_va:.3f})", False)
            bin_sc = _derive_1d_bin_readout(sq_tr * float(lst.n), base_lg_3[tr_sl], ["*", name, "n"], C)
            if bin_sc is not None:
                b_ex = bin_sc[0]
                sc_va = sq_va * float(lst.n)
                s_va_eff = -sc_va if (isinstance(b_ex[1], list) and b_ex[1][0] == "-") else sc_va
                cuts_v = b_ex[2][1:]
                ag_va = float((np.digitize(s_va_eff, cuts_v) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "int", f"scaled 1D bin readout (* {name} n, agree={ag_va:.3f})", False)

    # Multi-stream final readout: select strictly on `tr_sl`, THEN verify on held-out `va_sl` (zero val leakage!)
    top_live = [n for n, _ in stream_energy[:5] if _is_live_non_hole(n, ledger[n])]
    T_seq = int(x.shape[1])
    can_cur_pos_ro = (lst.arch != "btga") or lst.pos_embed
    if len(top_live) >= 2:
        # 2a. `(ref vec_s idx_s)` -> scalar or scaled integer count (e.g. `hist`, `count_prev`!)
        for i_a in range(len(top_live)):
            for i_b in range(len(top_live)):
                if i_a == i_b:
                    continue
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind == "vec" and sb.kind == "int" and sa.domain is not None and sb.domain == sa.domain:
                    vq_tr, vq_va = sym_slice(sa, tr_sl), sym_slice(sa, va_sl)
                    iq_tr = np.clip(np.rint(sym_slice(sb, tr_sl)).astype(np.int64), 0, sa.domain - 1)
                    iq_va = np.clip(np.rint(sym_slice(sb, va_sl)).astype(np.int64), 0, sa.domain - 1)
                    if vq_va.ndim == 3 and vq_va.shape[-1] == sa.domain:
                        rv_tr = np.take_along_axis(vq_tr, iq_tr[..., None], axis=-1)[..., 0]
                        rv_va = np.take_along_axis(vq_va, iq_va[..., None], axis=-1)[..., 0]
                        if C > 1:
                            # Unclipped exact match: select on `tr_sl`, verify on `va_sl`!
                            p_raw_tr = np.rint(rv_tr).astype(np.int64)
                            p_raw_va = np.rint(rv_va).astype(np.int64)
                            if (
                                float((p_raw_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                                and float((p_raw_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                            ):
                                return (["int", ["ref", sa.name, sb.name]], "int", f"readout vec ref ({sa.name}[{sb.name}])", False)
                            if (not lst.causal) or Tq == 1 or can_cur_pos_ro:
                                clen = (np.arange(1, T_seq + 1, dtype=np.float64)[None, :] if (lst.causal and Tq > 1) else np.full((1, Tq), float(T_seq)))
                                p_sc_tr = np.rint(rv_tr * clen).astype(np.int64)
                                p_sc_va = np.rint(rv_va * clen).astype(np.int64)
                                if (
                                    float((p_sc_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                                    and float((p_sc_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                                ):
                                    len_e: Any = ["cur-len"] if (lst.causal and Tq > 1) else "n"
                                    return (["int", ["*", ["ref", sa.name, sb.name], len_e]], "int", f"readout scaled vec ref ({sa.name}[{sb.name}])", False)
                            b_rv = _derive_1d_bin_readout(rv_tr, base_lg_3[tr_sl], ["ref", sa.name, sb.name], C)
                            if b_rv is not None:
                                cuts_rv = b_rv[0][2][1:]
                                s_eff_rv = -rv_va if (isinstance(b_rv[0][1], list) and b_rv[0][1][0] == "-") else rv_va
                                if float((np.digitize(s_eff_rv, cuts_rv) == base_pred[va_sl]).mean()) >= cfg.min_causal_agree:
                                    return (b_rv[0], "int", f"readout binned vec ref ({sa.name}[{sb.name}])", False)
        # 2b. Pairwise integer / real / bool combinations (strictly selected on `tr_sl`, verified on `va_sl`!)
        for i_a in range(min(4, len(top_live))):
            for i_b in range(i_a + 1, min(4, len(top_live))):
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind in ("vec", "dict") or sb.kind in ("vec", "dict"):
                    continue
                qa_tr, qb_tr = sym_slice(sa, tr_sl), sym_slice(sb, tr_sl)
                qa_va, qb_va = sym_slice(sa, va_sl), sym_slice(sb, va_sl)
                if qa_va.ndim != 2 or qb_va.ndim != 2:
                    continue
                if C == 1:
                    for ex2, arr_tr, arr_va in (
                        (["+", sa.name, sb.name], qa_tr + qb_tr, qa_va + qb_va),
                        (["-", sa.name, sb.name], qa_tr - qb_tr, qa_va - qb_va),
                        (["-", sb.name, sa.name], qb_tr - qa_tr, qb_va - qa_va),
                        (["max", sa.name, sb.name], np.maximum(qa_tr, qb_tr), np.maximum(qa_va, qb_va)),
                        (["min", sa.name, sb.name], np.minimum(qa_tr, qb_tr), np.minimum(qa_va, qb_va)),
                    ):
                        if _r2(base_pred[tr_sl], arr_tr) >= 0.94 and _r2(base_pred[va_sl], arr_va) >= 0.94:
                            return (ex2, "real", f"readout 2-stream ({shrdlu.format_expr(ex2)})", False)
                elif C >= 3 and sa.kind == "int" and sb.kind == "int":
                    ia_tr, ib_tr = np.rint(qa_tr).astype(np.int64), np.rint(qb_tr).astype(np.int64)
                    ia_va, ib_va = np.rint(qa_va).astype(np.int64), np.rint(qb_va).astype(np.int64)
                    for ex2, pr_tr, pr_va in (
                        (["%", ["+", sa.name, sb.name], C], (ia_tr + ib_tr) % C, (ia_va + ib_va) % C),
                        (["%", ["-", sa.name, sb.name], C], (ia_tr - ib_tr) % C, (ia_va - ib_va) % C),
                        (["%", ["-", sb.name, sa.name], C], (ib_tr - ia_tr) % C, (ib_va - ia_va) % C),
                        (["+", sa.name, sb.name], ia_tr + ib_tr, ia_va + ib_va),
                        (["max", sa.name, sb.name], np.maximum(ia_tr, ib_tr), np.maximum(ia_va, ib_va)),
                        (["min", sa.name, sb.name], np.minimum(ia_tr, ib_tr), np.minimum(ia_va, ib_va)),
                    ):
                        if (
                            float((pr_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                            and float((pr_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                        ):
                            return (ex2, "int", f"readout 2-stream ({shrdlu.format_expr(ex2)})", False)
                elif C == 2 and sa.kind == "bool" and sb.kind == "bool":
                    ba_t, bb_t = qa_tr > 0.5, qb_tr > 0.5
                    ba_v, bb_v = qa_va > 0.5, qb_va > 0.5
                    for ex2, pr_tr, pr_va in (
                        (["and", sa.name, sb.name], (ba_t & bb_t).astype(np.int64), (ba_v & bb_v).astype(np.int64)),
                        (["or", sa.name, sb.name], (ba_t | bb_t).astype(np.int64), (ba_v | bb_v).astype(np.int64)),
                        (["<>", sa.name, sb.name], (ba_t ^ bb_t).astype(np.int64), (ba_v ^ bb_v).astype(np.int64)),
                        (["=", sa.name, sb.name], (ba_t == bb_t).astype(np.int64), (ba_v == bb_v).astype(np.int64)),
                    ):
                        if (
                            float((pr_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                            and float((pr_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                        ):
                            return (ex2, "bool", f"readout 2-bool ({shrdlu.format_expr(ex2)})", False)

    # Disjoint gated-frac streams -> v4 `(count-of v)` readout (guarded on `can_cur_pos_ro` & `arch != "bgdn"`, selected on `tr_sl`!)
    if C > 1 and lst.arch != "bgdn" and can_cur_pos_ro:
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
        for v_nm, st_list in frac_by_var.items():
            if len(st_list) >= 2 and ledger[v_nm].kind == "int":
                sv_co_tr = _eval_expr_on_env(lst, ["count-of", v_nm], x[tr_sl], b_list_ro)
                sv_co_va = _eval_expr_on_env(lst, ["count-of", v_nm], x[va_sl], b_list_ro)
                if sv_co_tr is not None and sv_co_va is not None:
                    co_tr = np.rint(sv_co_tr.data.cpu().numpy()).astype(np.int64)
                    co_va = np.rint(sv_co_va.data.cpu().numpy()).astype(np.int64)
                    if Tq == 1 and co_tr.shape[1] > 1:
                        co_tr, co_va = co_tr[:, -1:], co_va[:, -1:]
                    if (
                        float((co_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                        and float((co_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                    ):
                        return (["count-of", v_nm], "int", f"readout summed disjoint count-of ({v_nm})", False)

    # 0-MLP `cumsum` sort at readout
    vec_names = [n for n, _ in stream_energy[:6] if _is_live_non_hole(n, ledger[n]) and ledger[n].kind == "vec"]
    pos_cand = next((st for nm_p, st in ledger.items() if st.is_pos and _is_live_non_hole(nm_p, st)), None)
    if vec_names and pos_cand is not None and C <= cfg.max_discrete_table:
        vn = vec_names[0]
        vs_s = ledger[vn]
        if vs_s.domain == C:
            vq, pq = sym_slice(vs_s, va_sl), sym_slice(pos_cand, va_sl)
            cdf = np.cumsum(vq, axis=-1) * float(lst.n)
            sp = np.argmax(pq[..., None] < cdf - 1e-6, axis=-1)
            sp = np.where(~(pq[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sp)
            if float((sp == base_pred[va_sl]).mean()) >= cfg.min_causal_agree:
                clauses = [[["<", pos_cand.name, ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                clauses.append(["else", C - 1])
                return (["let", [["_cdf", ["cumsum", vn]]], ["cond", *clauses]], "int", "readout cumsum sort", False)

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
