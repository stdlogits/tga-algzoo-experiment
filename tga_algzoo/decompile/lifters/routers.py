"""Block AttnRes dynamic router and R-lens draft refinement lifters."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ... import shrdlu
from ...analysis import lens
from ...etaoin import asm, interp
from ..ledger.types import (
    DecompileConfig,
    _CircuitEntry,
    _in_set_expr,
    _round_clean,
    _score_vote_expr,
    _tok_lit,
)
from .context import (
    LiftContext,
    _batch_sharp_dvecs,
    _bin_pos_r2,
    _build_token_index,
    _extract_slens_peaks_batch,
    _fast_isin,
    _gloss_tokens,
    _greedy_prune_tokens,
    _heldout_r2_1d,
    _make_isin_lut,
    _materialize_desc,
    _r_read_batch_tensor_for_layer,
    _rank_upstream_streams,
    _select_sharp_targets_batch,
    _slug_name,
    _spectral_s_read_tokens,
    _stream_lag_toks,
    _top_firing_tokens,
    _unit_dof_by_name,
    _unit_write_vec_by_name,
    recruit_units_for_features,
)


def _lift_rlens_draft_refinement(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    stream_info: dict[str, dict[str, Any]],
    refine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
) -> list[_CircuitEntry]:
    """Full late-layer batched R-lens draft refinement across unclaimed live MLP & OV units (v4)."""
    L, d, C = lst.n_layers, lst.d, lst.out
    if L < 2 or layer_draft_top1 is None:
        return []
    l_lo, l_hi = layer_range
    l_start = max(l_lo, max(1, L // 2))
    if l_start >= l_hi:
        return []

    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(16, max(8, cfg.max_set_tokens))
    r2_tr_floor = 0.45 if C <= 32 else 0.25
    r2_va_floor = 0.20

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, site: str, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, site, W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, site, W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    pos_map_0 = (
        lift_ctx.lag_pos_map(0)
        if (lift_ctx is not None and lift_ctx.lag_pos_map(0) is not None)
        else _build_token_index(x_tr)
    )
    added: list[_CircuitEntry] = []

    for l in range(l_start, l_hi):
        ly = lst.layers[l]
        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (not cfg.skip_local_causal) and (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32
        rcache = lift_ctx.recruit_cache(l) if lift_ctx is not None else None

        for site in ("mlp", "attn"):
            act_key = "mlp" if site == "mlp" else "ov"
            if f"L{l} {site}" not in base_run.resid or act_key not in base_run.layers[l]:
                continue
            if site == "mlp" and ly.mlp.shape[0] <= 0:
                continue

            act_all_l = _act_cpu(l, act_key)
            Tq = int(act_all_l.shape[1])
            last_only_l = (Tq == 1 and T > 1)
            if Tq != T and not last_only_l:
                continue

            d_all = layer_draft_top1(l, site)
            draft_tr_l = d_all[:vs, -1:] if last_only_l else d_all[:vs]
            draft_va_l = d_all[vs:, -1:] if last_only_l else d_all[vs:]
            x_tr_s = x_tr[:, -1:] if last_only_l else x_tr
            x_va_s = x_va[:, -1:] if last_only_l else x_va
            pmap_0_s = _build_token_index(x_tr_s) if last_only_l else pos_map_0
            draft_pos_map = _build_token_index(draft_tr_l)
            N_tr = int(draft_tr_l.size)

            unit_meta: list[tuple[float, str, int, int, int]] = []
            if site == "mlp":
                mlp_sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or f"L{l} MLP {m}" in layer_taken or not ly.mlp[m, 2].any():
                        continue
                    unit_meta.append((float(mlp_sc_l[m]), f"L{l} MLP {m}", m, 0, m))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_mlp_units, 128)]
            else:
                H_l, D_l = ly.heads, ly.head_dim
                ov_sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or f"L{l} OV {h}.{c}" in layer_taken or not ly.ov[h, c, 2].any():
                            continue
                        unit_meta.append((float(ov_sc_l[h, c]), f"L{l} OV {h}.{c}", h * D_l + c, h, c))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_ov_units, 128)]

            if not unit_meta:
                continue

            n_u = len(unit_meta)
            mlp_sl_reuse: dict[str, Any] | None = None
            if site == "mlp":
                m_ids = [z[4] for z in unit_meta]
                W_g = ly.mlp[m_ids, 0].astype(np.float32)
                W_u = ly.mlp[m_ids, 1].astype(np.float32)
                W_rd_pos = W_g + W_u
                W_rd_neg = W_g - W_u
                if lift_ctx is not None:
                    mlp_sl_reuse = lift_ctx.mlp_slens_peaks(l, m_ids, max_tokens=max_set, need_spectral=(V >= 64))
            else:
                W_v_list, W_g_list = [], []
                for _, _, _, h_i, c_i in unit_meta:
                    v_sc = 1.0
                    if ly.v_conv is not None:
                        vs_c = float(ly.v_conv[h_i, c_i].sum())
                        if abs(vs_c) > 1e-4:
                            v_sc = vs_c
                    W_v_list.append(ly.ov[h_i, c_i, 1] * v_sc)
                    W_g_list.append(ly.ov[h_i, c_i, 0])
                W_v_arr = np.stack(W_v_list, axis=0).astype(np.float32)
                W_g_arr = np.stack(W_g_list, axis=0).astype(np.float32)
                W_rd_pos = W_v_arr + W_g_arr
                W_rd_neg = -W_v_arr + W_g_arr

            rr_sharp_pos: list[list[int]] = []
            rr_sharp_neg: list[list[int]] = []
            rr_peaks_pos: list[list[int]] = []
            rr_peaks_neg: list[list[int]] = []
            rr_z_pos: list[float] = []
            rr_z_neg: list[float] = []
            sr_z_pos: list[float] = list(mlp_sl_reuse["gp_z"]) if mlp_sl_reuse is not None else []
            sr_z_neg: list[float] = list(mlp_sl_reuse["gm_z"]) if mlp_sl_reuse is not None else []
            sr_peaks_pos: list[list[int]] = [pk[0] for pk in mlp_sl_reuse["gp_peaks"]] if mlp_sl_reuse is not None else []
            sr_peaks_neg: list[list[int]] = [pk[0] for pk in mlp_sl_reuse["gm_peaks"]] if mlp_sl_reuse is not None else []

            def _max_z(mat_t: torch.Tensor) -> list[float]:
                mf = mat_t.float()
                mu = mf.mean(dim=-1)
                sd = mf.std(dim=-1, correction=0).clamp_min(1e-8)
                return ((mf.amax(dim=-1) - mu) / sd).cpu().tolist()

            for s0 in range(0, n_u, 256):
                e0 = min(n_u, s0 + 256)
                rr_p = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_pos[s0:e0], W_U_dt)
                sh_p = _select_sharp_targets_batch(rr_p, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_p = _extract_slens_peaks_batch(rr_p, max_tokens=max_set)
                rr_z_pos.extend(_max_z(rr_p))
                for (rp_pos, _), (pk_pos, _) in zip(sh_p, pk_p):
                    rr_sharp_pos.append(list(rp_pos[1]) if rp_pos[0] == "boost" else [])
                    rr_peaks_pos.append(pk_pos)
                del rr_p

                rr_n = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_neg[s0:e0], W_U_dt)
                sh_n = _select_sharp_targets_batch(rr_n, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_n = _extract_slens_peaks_batch(rr_n, max_tokens=max_set)
                rr_z_neg.extend(_max_z(rr_n))
                for (rn_pos, _), (pk_pos, _) in zip(sh_n, pk_n):
                    rr_sharp_neg.append(list(rn_pos[1]) if rn_pos[0] == "boost" else [])
                    rr_peaks_neg.append(pk_pos)
                del rr_n

                if mlp_sl_reuse is None:
                    sr_p = _sr_batch(l, site, W_rd_pos[s0:e0])
                    sr_z_pos.extend(_max_z(sr_p))
                    sr_peaks_pos.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_p, max_tokens=max_set)])
                    del sr_p

                    sr_n = _sr_batch(l, site, W_rd_neg[s0:e0])
                    sr_z_neg.extend(_max_z(sr_n))
                    sr_peaks_neg.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_n, max_tokens=max_set)])
                    del sr_n

            act_tr_l = act_all_l[:vs]
            act_va_l = act_all_l[vs:]
            sel_flat_u = [z[2] for z in unit_meta]
            up_bool_streams = _rank_upstream_streams(
                stream_info, l, site, x_tr.shape,
                w_read_mat=W_rd_pos,
                a_tr_mat=(act_tr_l[:, :, sel_flat_u].reshape(-1, n_u) if not last_only_l else None),
                max_k=12, bank_route_w_fn=bank_route_w_fn,
            )
            raw_cands: list[dict[str, Any]] = []

            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i) in enumerate(unit_meta):
                a_tr_raw = act_tr_l[:, :, flat_u].astype(np.float64)
                a_va_raw = act_va_l[:, :, flat_u].astype(np.float64)
                if float(a_tr_raw.std()) < 1e-5:
                    continue
                p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
                pole_signs = [1] if p_max >= n_max else [-1]
                if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                    pole_signs.append(-pole_signs[0])

                for sgn in pole_signs:
                    a_tr_p = a_tr_raw * sgn
                    a_va_p = a_va_raw * sgn
                    y_flat = a_tr_p.reshape(-1)
                    y_c = y_flat - y_flat.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue

                    cand_tok_lists: list[list[int]] = []
                    if sgn > 0:
                        if rr_sharp_pos[idx_u]:
                            cand_tok_lists.append(rr_sharp_pos[idx_u])
                        if rr_peaks_pos[idx_u]:
                            cand_tok_lists.append(rr_peaks_pos[idx_u])
                        rz_u, sz_u = rr_z_pos[idx_u], sr_z_pos[idx_u]
                        sr_pk_u = sr_peaks_pos[idx_u]
                    else:
                        if rr_sharp_neg[idx_u]:
                            cand_tok_lists.append(rr_sharp_neg[idx_u])
                        if rr_peaks_neg[idx_u]:
                            cand_tok_lists.append(rr_peaks_neg[idx_u])
                        rz_u, sz_u = rr_z_neg[idx_u], sr_z_neg[idx_u]
                        sr_pk_u = sr_peaks_neg[idx_u]

                    if not cand_tok_lists:
                        continue

                    best_s_draft: list[int] = []
                    best_r2_tr = 0.0
                    best_m_tr: np.ndarray | None = None
                    seen_sd: set[tuple[int, ...]] = set()
                    for raw_tl in cand_tok_lists:
                        pruned = _greedy_prune_tokens(
                            raw_tl, draft_pos_map, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.015, allow_weak_seed=False,
                        )
                        if not pruned:
                            continue
                        tk = tuple(pruned)
                        if tk in seen_sd:
                            continue
                        seen_sd.add(tk)
                        m_tr = _fast_isin(draft_tr_l, pruned, isin_lut)
                        n_m = int(m_tr.sum())
                        if n_m <= 0 or n_m >= N_tr:
                            continue
                        r2_t = _bin_pos_r2(n_m, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_t > best_r2_tr:
                            best_r2_tr = r2_t
                            best_s_draft = pruned
                            best_m_tr = m_tr

                    if not best_s_draft or best_m_tr is None or best_r2_tr < r2_tr_floor:
                        continue

                    if sz_u > 1.5 * max(rz_u, 1e-4) and sr_pk_u:
                        s_tok_p = _greedy_prune_tokens(
                            sr_pk_u, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.015, allow_weak_seed=False,
                        )
                        if s_tok_p:
                            m_tok_tr = _fast_isin(x_tr_s, s_tok_p, isin_lut)
                            r2_tok_tr = _bin_pos_r2(int(m_tok_tr.sum()), float(y_c[m_tok_tr.reshape(-1)].sum()), N_tr, y_ss)
                            if r2_tok_tr > best_r2_tr + 0.05:
                                continue

                    m_va = _fast_isin(draft_va_l, best_s_draft, isin_lut)
                    if not (m_va.any() and (~m_va).any()):
                        continue
                    f_tr = best_m_tr.astype(np.float64)
                    f_va = m_va.astype(np.float64)
                    r2_va = _heldout_r2_1d(f_tr, a_tr_p, f_va, a_va_p)
                    if r2_va < r2_va_floor:
                        continue

                    pred_in_desc: tuple[Any, ...] | None = None
                    pred_in_deps: list[str] = []
                    pred_in_gl = ""
                    best_conj_tr = best_r2_tr
                    best_conj_spec: tuple[tuple[Any, ...], np.ndarray, np.ndarray, list[str], str] | None = None

                    in_tok_cands: list[list[int]] = []
                    if sr_pk_u:
                        in_tok_cands.append(sr_pk_u)
                    st_l0 = _stream_lag_toks(stream_stats, l, act_key, flat_u, sgn, 0, max_set)
                    if st_l0:
                        in_tok_cands.append(st_l0)
                    for raw_in in in_tok_cands:
                        pr_in = _greedy_prune_tokens(
                            raw_in, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.04, min_gain=0.015, allow_weak_seed=True,
                        )
                        if not pr_in:
                            continue
                        mi_tr = _fast_isin(x_tr_s, pr_in, isin_lut)
                        mc_tr = best_m_tr & mi_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            mi_va = _fast_isin(x_va_s, pr_in, isin_lut)
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("tok", 0, tuple(pr_in)),
                                mc_tr,
                                m_va & mi_va,
                                [],
                                _gloss_tokens(pr_in[:3], decode_token),
                            )

                    for sn, si in up_bool_streams:
                        sb_tr = si["bool_tr"][:, -1:] if last_only_l else si["bool_tr"]
                        mc_tr = best_m_tr & sb_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            sb_va = si["bool_va"][:, -1:] if last_only_l else si["bool_va"]
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("seed", 0, sn, si["kind"] == "bool"),
                                mc_tr,
                                m_va & sb_va,
                                [sn],
                                sn,
                            )

                    if best_conj_spec is not None:
                        p_desc_c, mc_tr, mc_va, deps_c, gl_c = best_conj_spec
                        if mc_va.any() and (~mc_va).any():
                            r2_va_c = _heldout_r2_1d(mc_tr.astype(np.float64), a_tr_p, mc_va.astype(np.float64), a_va_p)
                            if r2_va_c >= max(r2_va_floor, r2_va):
                                best_r2_tr = best_conj_tr
                                r2_va = r2_va_c
                                best_m_tr = mc_tr
                                m_va = mc_va
                                f_tr = mc_tr.astype(np.float64)
                                f_va = mc_va.astype(np.float64)
                                pred_in_desc = p_desc_c
                                pred_in_deps = deps_c
                                pred_in_gl = gl_c

                    raw_cands.append({
                        "r2_tr": best_r2_tr, "r2_va": r2_va, "l": l, "site": site, "sc": sc_u,
                        "seed_uid": f"{base_uid}{'+' if sgn > 0 else '-'}",
                        "draft_toks": best_s_draft,
                        "pred_in_desc": pred_in_desc, "pred_in_deps": pred_in_deps, "pred_in_gl": pred_in_gl,
                        "f_tr": f_tr, "f_va": f_va, "a_tr": a_tr_p, "a_va": a_va_p, "last_only": last_only_l,
                    })

            if not raw_cands:
                continue

            raw_cands.sort(key=lambda z: -z["r2_tr"])
            by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rc in raw_cands:
                key_r = (tuple(rc["draft_toks"]), rc["pred_in_desc"])
                if key_r not in by_key:
                    rc["seed_uids"] = [rc["seed_uid"]]
                    by_key[key_r] = rc
                elif rc["seed_uid"] not in by_key[key_r]["seed_uids"]:
                    by_key[key_r]["seed_uids"].append(rc["seed_uid"])

            # Recruit & collect winning `w_r_sum` vectors, then batch ONE `W_U_dt` matmul per `(l, site)`!
            pending_rr: list[dict[str, Any]] = []
            seen_rr_units: set[str] = set(layer_taken)
            for cl in sorted(by_key.values(), key=lambda z: -z["r2_tr"])[:256]:
                seed_avail = [u_s for u_s in cl["seed_uids"] if u_s.rstrip("+-") not in seen_rr_units]
                if not seed_avail:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    cl["f_tr"][..., None], cl["f_va"][..., None], vs,
                    seed_avail, seen_rr_units,
                    min_r2_tr=0.25, min_r2_va=0.20, max_units=96, device=dev,
                    layer_cache=rcache,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in seen_rr_units]
                if not kept_units:
                    continue

                mask_tr = cl["f_tr"] > 0.5
                mask_va = cl["f_va"] > 0.5
                if not (mask_va.any() and (~mask_va).any()):
                    continue

                w_r_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_r_sum += a_sc_tr * _rw_d(info_w[0], info_w[1], info_w[2])
                for u_s in kept_units:
                    seen_rr_units.add(u_s.rstrip("+-"))
                pending_rr.append({
                    "cl": cl, "kept_units": kept_units, "mask_tr": mask_tr, "mask_va": mask_va, "w_r_sum": w_r_sum,
                })

            if pending_rr:
                rr_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_rr], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
                for p_it, (pol, tgt_r, ef_r, mean_r) in zip(pending_rr, rr_sharps):
                    if pol not in ("boost", "suppress") or not tgt_r:
                        continue
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) <= 0.05:
                        continue
                    cl = p_it["cl"]
                    kept_units = [u_s for u_s in p_it["kept_units"] if u_s.rstrip("+-") not in layer_taken]
                    if not kept_units:
                        continue
                    mask_tr = p_it["mask_tr"]
                    mask_va = p_it["mask_va"]

                    # v4: `top` is bound to `(argmax draft)` — NEVER bare `out`!
                    cond_draft = _in_set("top", cl["draft_toks"])
                    pred_in_ex_rl: Any | None = (
                        _materialize_desc(cl["pred_in_desc"], _in_set, _tlit)
                        if cl["pred_in_desc"] is not None
                        else None
                    )
                    if pred_in_ex_rl is not None:
                        cond_r: Any = ["and", cond_draft, pred_in_ex_rl]
                    else:
                        cond_r = cond_draft
                    rule = _score_vote_expr(
                        cond_r, tgt_r, float(w_eff), polarity=pol,
                        use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                    )

                    b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                    e_dof = shrdlu.expr_dof(rule)
                    if cfg.strict_dof and e_dof >= b_dof:
                        continue

                    kl_on_r: float | None = None
                    kl_off_r: float | None = None
                    if run_causal and n_causal_checks < max_causal_per_layer:
                        ab_grp: dict[str, torch.Tensor] = {}
                        for u_s in kept_units:
                            bu = u_s.rstrip("+-")
                            pts = bu.split()
                            if pts[1] == "MLP":
                                tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                            else:
                                hi, ci = (int(z) for z in pts[2].split(".", 1))
                                tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                            off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                            ab_grp[bu] = torch.full((1, int(tr_u.shape[1])), off_v, device=dev, dtype=dt)
                        assert val_kl_on_off is not None
                        mask_kl = mask_va if not cl["last_only"] else mask_va[:, 0]
                        kl_on_r, kl_off_r = val_kl_on_off(mask_kl, ablate=ab_grp)
                        n_causal_checks += 1
                        if cfg.verify_subcircuit:
                            if kl_on_r < max(1e-4, 2.0 * kl_off_r):
                                continue
                        elif kl_on_r <= max(1e-5, 1.3 * kl_off_r):
                            continue

                    for dep in cl["pred_in_deps"]:
                        _mat(dep)

                    cname = _slug_name("refine", [cl["draft_toks"][0], tgt_r[0]], decode_token, used_names)
                    gl = f"draft({_gloss_tokens(cl['draft_toks'][:4], decode_token)})"
                    if cl["pred_in_gl"]:
                        gl += f" & {cl['pred_in_gl']}"
                    gl += f" => {pol} {_gloss_tokens(tgt_r[:4], decode_token)}"

                    meta_rr: dict[str, Any] = {
                        "basis": "R->R", "draft_trig": list(cl["draft_toks"]), "targets": list(tgt_r),
                        "pol": pol, "r2_tr": round(float(cl["r2_tr"]), 4), "r2_va": round(float(cl["r2_va"]), 4),
                        "recruited": True, "n_units": len(kept_units),
                    }
                    if cl["pred_in_gl"]:
                        meta_rr["pred_in"] = cl["pred_in_gl"]
                    if pred_in_ex_rl is not None:
                        meta_rr["pred_in_expr"] = copy.deepcopy(pred_in_ex_rl)

                    entry = _CircuitEntry(
                        name=cname, kind="r-refine", expr=rule,
                        units=kept_units, layers=[l],
                        relp_score=float(cl["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                        ablate_kl=None if kl_on_r is None else round(kl_on_r, 5),
                        control_kl=None if kl_off_r is None else round(kl_off_r, 5),
                        metrics=meta_rr,
                        is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                        recruited=True,
                        score_expr=rule,
                        notes=f"[R->R] batched late-{site} draft refinement ({len(kept_units)} units): {gl}",
                    )
                    circuits.append(entry)
                    added.append(entry)
                    refine_rules.append((rule, gl))
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        layer_taken.add(bu)
                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                        pts = bu.split()
                        if pts[1] == "MLP":
                            claimed_mlp.add((l, int(pts[2])))
                        elif pts[1] == "OV":
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            claimed_ov.add((l, hi, ci))

    return added


def _lift_router_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    cfg: DecompileConfig,
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    router_importance: dict[str, dict[str, Any]] | None,
    layer_range: tuple[int, int],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Lift dynamic Block AttnRes routers (`Var(w_b(x)) > 0.02`) using `lens.s_read_router`/`r_read_router`."""
    if lst.routing_block_size <= 0 or not router_importance or rs_lenses is None:
        return []
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    added: list[_CircuitEntry] = []

    from ..ledger.types import _compute_br_router_weights

    for rname, rinfo in router_importance.items():
        max_var = float(rinfo.get("max_var", 0.0))
        if max_var <= 0.02:
            continue
        li = rinfo.get("layer")
        rkind = str(rinfo.get("kind", ""))
        if li is not None and not (l_lo <= int(li) < l_hi):
            continue
        if rkind == "readout_router":
            router_pair = lst.readout_router
            site_nm, sub_arg = "output", "readout"
        elif li is not None and rkind == "attn_router":
            router_pair = lst.layers[int(li)].attn_router
            site_nm, sub_arg = f"L{int(li)} attn", "attn"
        elif li is not None and rkind == "mlp_router":
            router_pair = lst.layers[int(li)].mlp_router
            site_nm, sub_arg = f"L{int(li)} mlp", "mlp"
        else:
            continue
        if router_pair is None:
            continue

        rw_all = _compute_br_router_weights(base_run, site_nm, router_pair)
        if rw_all is None or rw_all.shape[0] < 2:
            continue
        rw_tr, rw_va = rw_all[:, :vs, :], rw_all[:, vs:, :]
        var_b = np.var(rw_tr, axis=(1, 2))
        if float(var_b.max()) <= 0.02:
            continue
        ord_b = np.argsort(-var_b)
        b_hi, b_lo = int(ord_b[0]), int(ord_b[1])
        # When 2 banks tie in variance (e.g. N_src=2 where w_0 = 1 - w_1), pick the sparser spike bank!
        if abs(float(var_b[b_hi] - var_b[b_lo])) <= 1e-4 * max(float(var_b[b_hi]), 1e-8) and float(rw_tr[b_hi].mean()) > float(rw_tr[b_lo].mean()):
            b_hi, b_lo = b_lo, b_hi
        w_tr, w_va = rw_tr[b_hi], rw_va[b_hi]
        if w_tr.shape != x_tr.shape:
            continue

        rq_np = router_pair[0]
        sr_vec = rs_lenses.s_read_router(li, sub_arg, rq_np, W_E_dt)
        rr_vec = rs_lenses.r_read_router(li, sub_arg, rq_np, W_U_dt)
        sr_toks = _spectral_s_read_tokens(sr_vec, max_tokens=6)
        if not sr_toks:
            sr_toks = _top_firing_tokens(w_tr, x_tr, max_tokens=6)
        if not sr_toks:
            continue
        m_tr = _fast_isin(x_tr, sr_toks, isin_lut)
        m_va = _fast_isin(x_va, sr_toks, isin_lut)
        if not (m_tr.any() and (~m_tr).any() and m_va.any() and (~m_va).any()):
            continue
        r2_va = _heldout_r2_1d(m_tr.astype(np.float64), w_tr, m_va.astype(np.float64), w_va)
        if r2_va < 0.30:
            continue

        # Select representative causal real/bool streams from banks `b_hi` and `b_lo` if available, else 1.0/0.0 gate
        router_layer = lst.n_layers if li is None else int(li)
        K_br = lst.routing_block_size
        bank_streams = {
            sn: si for sn, si in stream_info.items()
            if si.get("kind") in ("real", "bool")
            and (
                int(si.get("layer", -1)) < router_layer
                or (
                    rkind == "mlp_router"
                    and int(si.get("layer", -1)) == router_layer
                    and str(si.get("sublayer", "")) in ("attn", "btga", "bgdn")
                )
            )
            and (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) in (b_hi, b_lo)
        }
        st_a = next((sn for sn, si in bank_streams.items() if (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) == b_hi), None)
        st_b = next((sn for sn, si in bank_streams.items() if (1 + int(si.get("layer", -1)) // K_br if int(si.get("layer", -1)) >= 0 else 0) == b_lo), None)

        cond_ex = _in_set("in", sr_toks)
        is_sharp = float(np.mean((w_tr > 0.85) | (w_tr < 0.15))) >= 0.75
        if st_a is not None and st_b is not None and stream_info[st_a]["kind"] == stream_info[st_b]["kind"]:
            if materialize_stream is not None:
                materialize_stream(st_a)
                materialize_stream(st_b)
            sa_tr = stream_info[st_a]["act_tr"].astype(np.float64)
            sb_tr = stream_info[st_b]["act_tr"].astype(np.float64)
            sa_va = stream_info[st_a]["act_va"].astype(np.float64)
            sb_va = stream_info[st_b]["act_va"].astype(np.float64)
            sym_tr = np.where(m_tr, sa_tr, sb_tr)
            sym_va = np.where(m_va, sa_va, sb_va)
            if is_sharp:
                ex_rt: Any = ["if", cond_ex, st_a, st_b]
                out_kind = stream_info[st_a]["kind"]
            else:
                ex_rt = ["if~", ["if", cond_ex, 1.0, 0.0], ["real", st_a], ["real", st_b]]
                out_kind = "real"
        else:
            ex_rt = cond_ex if is_sharp else ["if~", ["if", cond_ex, 1.0, 0.0], 1.0, 0.0]
            out_kind = "bool" if is_sharp else "real"
            sym_tr = m_tr.astype(np.float64)
            sym_va = m_va.astype(np.float64)

        b_dof = int(np.count_nonzero(np.abs(rq_np) > cfg.active_eps)) + len(router_pair[1])
        e_dof = shrdlu.expr_dof(ex_rt)
        if cfg.strict_dof and e_dof >= b_dof:
            continue

        cname = _slug_name("route", sr_toks[:2], decode_token, used_names)
        gl = f"dynamic block-router (banks {b_hi}/{b_lo}, var={max_var:.3f}, r2_va={r2_va:.2f})"
        entry = _CircuitEntry(
            name=cname, kind="router", expr=ex_rt,
            units=[rname], layers=[router_layer],
            relp_score=float(rinfo.get("relp", 0.0)),
            bank_dof=b_dof, expr_dof=e_dof,
            metrics={
                "basis": "S->router", "bank_hi": b_hi, "bank_lo": b_lo,
                "max_var": round(max_var, 4), "r2_va": round(r2_va, 4),
                "rr_peak": int(np.argmax(np.abs(rr_vec))) if rr_vec.size else -1,
            },
            is_hole=False, gloss=gl, layer=router_layer, sublayer=rkind,
            notes=f"[BlockAttnRes] {gl}",
        )
        circuits.append(entry)
        added.append(entry)
        stream_exprs.append((cname, ex_rt, "router", gl))
        # Store exact symbolic simulation (NEVER raw neural router weights!)
        stream_info[cname] = {
            "kind": out_kind, "act_tr": sym_tr, "act_va": sym_va,
            "bool_tr": sym_tr > 0.5, "bool_va": sym_va > 0.5, "gloss": gl,
            "layer": router_layer, "sublayer": rkind,
        }

    return added
