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
    layer_draft_margin: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_entropy: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
    lift_ctx: LiftContext | None = None,
    bank_route_w_fn: Callable[[int, int, str], float] | None = None,
    G_U: np.ndarray | None = None,
    wu_rms_col: float | None = None,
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
            return rs_lenses.r_write_dvec(li, site, v_d, W_U_dt)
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
    r_out_cache: np.ndarray | None = None
    G_U_use: np.ndarray | None = G_U
    wu_rms_use: float | None = wu_rms_col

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

                    # Decide unconditional vs conditional `r-refine` strictly on train (`[:vs]`), then evaluate held-out `r2_va` ONCE!
                    pred_in_desc: tuple[Any, ...] | None = None
                    pred_in_deps: list[str] = []
                    pred_in_gl = ""
                    best_conj_tr = best_r2_tr
                    best_conj_spec: tuple[tuple[Any, ...], np.ndarray, list[str], str, Any] | None = None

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
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("tok", 0, tuple(pr_in)),
                                mc_tr,
                                [],
                                _gloss_tokens(pr_in[:3], decode_token),
                                ("tok", pr_in),
                            )

                    for sn, si in up_bool_streams:
                        sb_tr = si["bool_tr"][:, -1:] if last_only_l else si["bool_tr"]
                        mc_tr = best_m_tr & sb_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("seed", 0, sn, si["kind"] == "bool"),
                                mc_tr,
                                [sn],
                                sn,
                                ("seed", si),
                            )

                    conj_va_ref: Any = None
                    if best_conj_spec is not None:
                        p_desc_c, mc_tr, deps_c, gl_c, va_ref_c = best_conj_spec
                        adopt_conj = True
                        if vs >= 4:
                            vs_in = vs // 2
                            r2_in_uncond = _heldout_r2_1d(
                                best_m_tr[:vs_in].astype(np.float64), a_tr_p[:vs_in],
                                best_m_tr[vs_in:].astype(np.float64), a_tr_p[vs_in:],
                            )
                            r2_in_conj = _heldout_r2_1d(
                                mc_tr[:vs_in].astype(np.float64), a_tr_p[:vs_in],
                                mc_tr[vs_in:].astype(np.float64), a_tr_p[vs_in:],
                            )
                            adopt_conj = r2_in_conj >= r2_in_uncond
                        if adopt_conj:
                            best_r2_tr = best_conj_tr
                            best_m_tr = mc_tr
                            pred_in_desc = p_desc_c
                            pred_in_deps = deps_c
                            pred_in_gl = gl_c
                            conj_va_ref = va_ref_c

                    m_va = _fast_isin(draft_va_l, best_s_draft, isin_lut)
                    if conj_va_ref is not None:
                        if conj_va_ref[0] == "tok":
                            m_va = m_va & _fast_isin(x_va_s, conj_va_ref[1], isin_lut)
                        else:
                            si_va = conj_va_ref[1]["bool_va"]
                            m_va = m_va & (si_va[:, -1:] if last_only_l else si_va)
                    if not (m_va.any() and (~m_va).any()):
                        continue
                    f_tr = best_m_tr.astype(np.float64)
                    f_va = m_va.astype(np.float64)
                    r2_va = _heldout_r2_1d(f_tr, a_tr_p, f_va, a_va_p)
                    if r2_va < r2_va_floor:
                        continue

                    raw_cands.append({
                        "r2_tr": best_r2_tr, "r2_va": r2_va, "l": l, "site": site, "sc": sc_u,
                        "seed_uid": f"{base_uid}{'+' if sgn > 0 else '-'}",
                        "draft_toks": best_s_draft,
                        "pred_in_desc": pred_in_desc, "pred_in_deps": pred_in_deps, "pred_in_gl": pred_in_gl,
                        "f_tr": f_tr, "f_va": f_va, "a_tr": a_tr_p, "a_va": a_va_p, "last_only": last_only_l,
                    })

            # Recruit & collect winning `w_r_sum` vectors, then batch ONE `W_U_dt` matmul per `(l, site)`!
            pending_rr: list[dict[str, Any]] = []
            if raw_cands:
                raw_cands.sort(key=lambda z: -z["r2_tr"])
                by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
                for rc in raw_cands:
                    key_r = (tuple(rc["draft_toks"]), rc["pred_in_desc"])
                    if key_r not in by_key:
                        rc["seed_uids"] = [rc["seed_uid"]]
                        by_key[key_r] = rc
                    elif rc["seed_uid"] not in by_key[key_r]["seed_uids"]:
                        by_key[key_r]["seed_uids"].append(rc["seed_uid"])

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
                        site_filter=("ov" if site == "attn" else "mlp"),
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
                            tq_orig = int(tr_u.shape[1])
                            if cl["last_only"] and tq_orig > 1:
                                tr_u = tr_u[:, -1:]
                            off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                            ab_grp[bu] = torch.full((1, tq_orig), off_v, device=dev, dtype=dt)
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

            if (layer_draft_margin is not None or layer_draft_entropy is not None) and C >= 2 and N_tr >= 8:
                m_tr_l: np.ndarray | None = None
                m_va_l: np.ndarray | None = None
                if layer_draft_margin is not None:
                    m_all = layer_draft_margin(l, site)
                    m_tr_cand = m_all[:vs, -1:] if last_only_l else m_all[:vs]
                    m_va_cand = m_all[vs:, -1:] if last_only_l else m_all[vs:]
                    if m_tr_cand.shape == x_tr_s.shape and m_va_cand.shape == x_va_s.shape:
                        m_tr_l, m_va_l = m_tr_cand, m_va_cand

                e_tr_l: np.ndarray | None = None
                e_va_l: np.ndarray | None = None
                if layer_draft_entropy is not None:
                    e_all = layer_draft_entropy(l, site)
                    e_tr_cand = e_all[:vs, -1:] if last_only_l else e_all[:vs]
                    e_va_cand = e_all[vs:, -1:] if last_only_l else e_all[vs:]
                    if e_tr_cand.shape == x_tr_s.shape and e_va_cand.shape == x_va_s.shape:
                        e_tr_l, e_va_l = e_tr_cand, e_va_cand

                if draft_tr_l.shape != x_tr_s.shape or (m_tr_l is None and e_tr_l is None):
                    continue
                t_sl_m = slice(1, None) if (lst.causal and not last_only_l and T >= 2) else slice(None)

                # --- [A3b] Radial / W_U-Null-Space Draft-Margin / Draft-Entropy `scale-temp` Lifter (late MLP & OV, t >= 1!) ---
                rad_stats: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                if m_tr_l is not None and m_va_l is not None:
                    m_sub_tr = m_tr_l[:, t_sl_m]
                    if m_sub_tr.size >= 4 and float(np.std(m_sub_tr)) > 1e-4:
                        rad_stats.append(("draft-margin", m_tr_l, m_va_l, m_sub_tr, m_va_l[:, t_sl_m]))
                if e_tr_l is not None and e_va_l is not None:
                    e_sub_tr = e_tr_l[:, t_sl_m]
                    if e_sub_tr.size >= 4 and float(np.std(e_sub_tr)) > 1e-4:
                        rad_stats.append(("draft-entropy", e_tr_l, e_va_l, e_sub_tr, e_va_l[:, t_sl_m]))

                if rad_stats and "output" in base_run.resid:
                    if r_out_cache is None:
                        r_out_cache = base_run.resid["output"].detach().float().cpu().numpy()
                    r_out_tr_rad = r_out_cache[:vs, -1:] if (last_only_l and r_out_cache.shape[1] > 1) else r_out_cache[:vs]
                    r_out_va_rad = r_out_cache[vs:, -1:] if (last_only_l and r_out_cache.shape[1] > 1) else r_out_cache[vs:]
                    if (
                        int(r_out_tr_rad.shape[1]) == int(act_tr_l.shape[1])
                        and int(r_out_va_rad.shape[1]) == int(act_va_l.shape[1])
                    ):
                        r_out_tr_sub = r_out_tr_rad[:, t_sl_m]
                        rem_rad = [
                            (idx_u, sc_u, base_uid, flat_u, h_i, c_i)
                            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i) in enumerate(unit_meta)
                            if base_uid not in layer_taken
                        ]
                        if rem_rad and r_out_tr_sub.shape[1] > 0:
                            mean_r_out = r_out_tr_sub.mean(axis=(0, 1)).astype(np.float64)
                            mr_norm = float(np.linalg.norm(mean_r_out))
                            r_hat = (mean_r_out / mr_norm) if mr_norm > 1e-12 else np.zeros(d, dtype=np.float64)

                            if G_U_use is None or wu_rms_use is None:
                                W_Uf = W_U_dt.float()
                                G_U_use = (W_Uf.T @ W_Uf).detach().cpu().numpy().astype(np.float64)
                                wu_rms_use = float(np.sqrt(max(0.0, float(np.trace(G_U_use)) / max(1, d))))

                            rem_flat_ids = [z[3] for z in rem_rad]
                            if site == "mlp":
                                W_o_rem = ly.mlp[rem_flat_ids, 2].astype(np.float64)
                            else:
                                W_o_rem = np.stack([ly.ov[z[4], z[5], 2] for z in rem_rad], axis=0).astype(np.float64)
                            wn_rem = np.linalg.norm(W_o_rem, axis=1)
                            rad_cos_arr = (W_o_rem @ r_hat) / np.maximum(wn_rem, 1e-12)
                            wu_proj_sq = np.sum((W_o_rem @ G_U_use) * W_o_rem, axis=1)
                            wu_ratio_arr = np.sqrt(np.maximum(0.0, wu_proj_sq)) / np.maximum(float(wu_rms_use) * wn_rem, 1e-12)
                            wu_null_thr = 0.50 if C > d else 0.30
                            geom_ok = (wn_rem > 1e-8) & ((np.abs(rad_cos_arr) >= 0.25) | (wu_ratio_arr < wu_null_thr))

                            geom_idx = np.flatnonzero(geom_ok)
                            if geom_idx.size >= 1:
                                g_flat_ids = [rem_flat_ids[int(gi)] for gi in geom_idx.tolist()]
                                with torch.no_grad():
                                    act_src_t = base_run.layers[l][act_key][:vs, t_sl_m]
                                    g_ids_t = torch.as_tensor(g_flat_ids, device=act_src_t.device, dtype=torch.long)
                                    A_g_t = act_src_t.index_select(-1, g_ids_t).reshape(-1, geom_idx.size).to(device=dev, dtype=torch.float32)
                                    A_g_c = A_g_t - A_g_t.mean(dim=0, keepdim=True)
                                    a_g_n = A_g_c.norm(dim=0).clamp_min(1e-12)
                                    S_rows = np.stack([st[3].reshape(-1).astype(np.float32) for st in rad_stats], axis=0)
                                    S_t = torch.as_tensor(np.ascontiguousarray(S_rows), device=dev, dtype=torch.float32)
                                    S_c = S_t - S_t.mean(dim=1, keepdim=True)
                                    s_n = S_c.norm(dim=1, keepdim=True).clamp_min(1e-12)
                                    r_corr_mat = ((S_c @ A_g_c) / (s_n * a_g_n.unsqueeze(0))).cpu().numpy().astype(np.float64)
                                    del A_g_t, A_g_c, a_g_n, S_t, S_c, s_n

                                # Group co-signed radial units per `(stat_idx, corr_sgn, rad_sgn)` with `|r| >= 0.35` on train `t >= 1`
                                rad_groups: dict[tuple[int, int, int], list[tuple[int, float, float, float, float]]] = {}
                                for loc_k, gi in enumerate(geom_idx.tolist()):
                                    col_r = r_corr_mat[:, loc_k]
                                    best_si = int(np.argmax(np.abs(col_r)))
                                    rv = float(col_r[best_si])
                                    if abs(rv) < 0.35:
                                        continue
                                    rc_v = float(rad_cos_arr[gi])
                                    wr_v = float(wu_ratio_arr[gi])
                                    corr_sgn = 1 if rv >= 0.0 else -1
                                    rad_sgn = 1 if rc_v >= 0.0 else -1
                                    rad_groups.setdefault((best_si, corr_sgn, rad_sgn), []).append((gi, rv, rc_v, wr_v, float(wn_rem[gi])))

                                vs_in = max(1, vs // 2)
                                has_in_split = vs >= 4
                                stat_splits: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]] = []
                                q_grid = [0.20, 0.35, 0.50, 0.65, 0.75, 0.85]
                                for s_nm, s_tr_full, s_va_full, s_tr_sub, s_va_sub in rad_stats:
                                    s_in_a = s_tr_sub[:vs_in]
                                    s_in_b = s_tr_sub[vs_in:] if has_in_split else s_tr_sub
                                    q_vals = np.quantile(s_in_a.reshape(-1), q_grid)
                                    taus_s = list(dict.fromkeys(float(_round_clean(float(qv), tol=0.05)) for qv in q_vals.tolist()))
                                    stat_splits.append((s_nm, s_tr_full, s_va_full, s_tr_sub, s_va_sub, s_in_a, s_in_b, taus_s))

                                N_sub_tr = int(rad_stats[0][3].size)
                                rw_bw_r = float(bank_route_w_fn(l, lst.n_layers, "readout")) if (bank_route_w_fn is not None and lst.routing_block_size > 0) else 1.0
                                rng_shuf = np.random.default_rng(cfg.seed + 1009 + l * 31)
                                draft_sub_tr = draft_tr_l[:, t_sl_m]
                                x_sub_tr = x_tr_s[:, t_sl_m]

                                for (_si_g, _corr_sgn, _rad_sgn), g_members in sorted(rad_groups.items(), key=lambda kv: -len(kv[1])):
                                    g_members.sort(key=lambda z: -abs(z[1]))
                                    g_members = g_members[:32]
                                    g_active = [z for z in g_members if rem_rad[z[0]][2] not in layer_taken]
                                    if not g_active:
                                        continue
                                    # Build unsigned-magnitude radial group trace (strictly fixed weights from train geometry)
                                    z_tr_grp = np.zeros((vs, int(act_tr_l.shape[1])), dtype=np.float64)
                                    z_va_grp = np.zeros((int(act_va_l.shape[0]), int(act_va_l.shape[1])), dtype=np.float64)
                                    mag_tr_grp = np.zeros((vs, int(act_tr_l.shape[1])), dtype=np.float64)
                                    for gi, rv, _, _, wn_u in g_active:
                                        f_id = rem_rad[gi][3]
                                        wt_u = wn_u * (1.0 if rv >= 0.0 else -1.0)
                                        a_tr_u = act_tr_l[:, :, f_id].astype(np.float64)
                                        a_va_u = act_va_l[:, :, f_id].astype(np.float64)
                                        z_tr_grp += wt_u * a_tr_u
                                        z_va_grp += wt_u * a_va_u
                                        mag_tr_grp += wn_u * np.abs(a_tr_u)
                                    z_tr_s = z_tr_grp[:, t_sl_m]
                                    z_va_s = z_va_grp[:, t_sl_m]
                                    z_a = z_tr_s[:vs_in]
                                    z_b = z_tr_s[vs_in:] if has_in_split else z_tr_s
                                    mag_a = mag_tr_grp[:vs_in, t_sl_m]

                                    # Select `(stat, op, tau)` STRICTLY on internal train split `[:vs//2]` vs `[vs//2:vs]`!
                                    # Always orient `op_s` toward the active (higher-|a|) side so `delta_on` is nonzero.
                                    best_in_r2 = -1.0
                                    best_stat_pack: tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
                                    best_op_r: str | None = None
                                    best_tau_r: float | None = None
                                    for s_nm, s_tr_full, s_va_full, s_tr_sub, s_va_sub, s_in_a, s_in_b, taus_s in stat_splits:
                                        for tau_v in taus_s:
                                            cm_gt_a = s_in_a > tau_v
                                            if int(cm_gt_a.sum()) < 2 or not (~cm_gt_a).any():
                                                continue
                                            op_s = ">" if float(mag_a[cm_gt_a].mean()) >= float(mag_a[~cm_gt_a].mean()) else "<"
                                            cm_tr_s = (s_tr_sub > tau_v) if op_s == ">" else (s_tr_sub < tau_v)
                                            n_c = int(cm_tr_s.sum())
                                            if n_c < 4 or n_c > N_sub_tr - 4:
                                                continue
                                            d_sel = draft_sub_tr[cm_tr_s]
                                            x_sel = x_sub_tr[cm_tr_s]
                                            if d_sel.size < 2 or d_sel.min() == d_sel.max() or x_sel.size < 2 or x_sel.min() == x_sel.max():
                                                continue
                                            cm_a = (s_in_a > tau_v) if op_s == ">" else (s_in_a < tau_v)
                                            cm_b = (s_in_b > tau_v) if op_s == ">" else (s_in_b < tau_v)
                                            if int(cm_a.sum()) < 2 or not (~cm_a).any() or int(cm_b.sum()) < 2 or not (~cm_b).any():
                                                continue
                                            r2_in = _heldout_r2_1d(cm_a.astype(np.float64), z_a, cm_b.astype(np.float64), z_b)
                                            if r2_in > best_in_r2:
                                                best_in_r2 = r2_in
                                                best_stat_pack = (s_nm, s_tr_full, s_va_full, s_tr_sub, s_va_sub)
                                                best_op_r = op_s
                                                best_tau_r = tau_v

                                    if best_stat_pack is None or best_op_r is None or best_tau_r is None or best_in_r2 < 0.12:
                                        continue

                                    best_stat_nm, s_tr_win, s_va_win, _s_tr_sub_w, s_va_sub_w = best_stat_pack
                                    cm_tr_full = (s_tr_win > best_tau_r) if best_op_r == ">" else (s_tr_win < best_tau_r)
                                    cm_va_full = (s_va_win > best_tau_r) if best_op_r == ">" else (s_va_win < best_tau_r)
                                    cm_tr_s = cm_tr_full[:, t_sl_m]
                                    cm_va_s = cm_va_full[:, t_sl_m]
                                    if int(cm_va_s.sum()) < 2 or not (~cm_va_s).any():
                                        continue

                                    r2_tr_r = _heldout_r2_1d(cm_tr_s.astype(np.float64), z_tr_s, cm_tr_s.astype(np.float64), z_tr_s)
                                    r2_va_r = _heldout_r2_1d(cm_tr_s.astype(np.float64), z_tr_s, cm_va_s.astype(np.float64), z_va_s)
                                    if r2_va_r < 0.15:
                                        continue

                                    # Shuffled-stat control beat on held-out `x_va`!
                                    s_va_shuf = rng_shuf.permutation(s_va_sub_w.reshape(-1)).reshape(s_va_sub_w.shape)
                                    cm_va_shuf = (s_va_shuf > best_tau_r) if best_op_r == ">" else (s_va_shuf < best_tau_r)
                                    r2_va_shuf = (
                                        _heldout_r2_1d(cm_tr_s.astype(np.float64), z_tr_s, cm_va_shuf.astype(np.float64), z_va_s)
                                        if (cm_va_shuf.any() and (~cm_va_shuf).any())
                                        else 0.0
                                    )
                                    if r2_va_r < r2_va_shuf + 0.10:
                                        continue

                                    # Compute exact RMSNorm temperature-scaling delta via ONE float32 GEMM!
                                    g_loc_active = [z[0] for z in g_active]
                                    g_f_active = [rem_rad[z[0]][3] for z in g_active]
                                    W_rad_kept = (W_o_rem[g_loc_active] * rw_bw_r).astype(np.float32, copy=False)
                                    A_tr_on_r = act_tr_l[:, t_sl_m, :][cm_tr_s][:, g_f_active].astype(np.float32, copy=False)
                                    A_va_on_r = act_va_l[:, t_sl_m, :][cm_va_s][:, g_f_active].astype(np.float32, copy=False)
                                    delta_on_tr_r = A_tr_on_r @ W_rad_kept
                                    delta_on_va_r = A_va_on_r @ W_rad_kept
                                    r_on_tr_r = r_out_tr_sub[cm_tr_s]
                                    r_on_va_r = r_out_va_rad[:, t_sl_m][cm_va_s]
                                    diff_tr_r = r_on_tr_r - delta_on_tr_r
                                    diff_va_r = r_on_va_r - delta_on_va_r
                                    rho_w_tr_r = np.sqrt(np.mean(r_on_tr_r * r_on_tr_r, axis=-1, dtype=np.float64) + asm.EPS)
                                    rho_wo_tr_r = np.sqrt(np.mean(diff_tr_r * diff_tr_r, axis=-1, dtype=np.float64) + asm.EPS)
                                    rho_w_va_r = np.sqrt(np.mean(r_on_va_r * r_on_va_r, axis=-1, dtype=np.float64) + asm.EPS)
                                    rho_wo_va_r = np.sqrt(np.mean(diff_va_r * diff_va_r, axis=-1, dtype=np.float64) + asm.EPS)
                                    sc_tr_r = float(np.median(rho_wo_tr_r / np.maximum(rho_w_tr_r, 1e-8))) - 1.0
                                    sc_va_r = float(np.median(rho_wo_va_r / np.maximum(rho_w_va_r, 1e-8))) - 1.0
                                    if not (abs(sc_tr_r) >= 0.03 and sc_tr_r * sc_va_r > 0.0 and abs(sc_tr_r - sc_va_r) < 0.25):
                                        continue
                                    d_clean_r = float(_round_clean(sc_tr_r))
                                    if abs(d_clean_r) < 0.03:
                                        continue

                                    cond_r_m: Any = [best_op_r, best_stat_nm, best_tau_r]
                                    rule_rad: Any = ["*", "draft", ["if", cond_r_m, d_clean_r, 0.0]]
                                    kept_rad_u = [
                                        f"{rem_rad[z[0]][2]}{'+' if z[1] >= 0.0 else '-'}"
                                        for z in g_active
                                    ]
                                    b_dof_r = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_rad_u)
                                    e_dof_r = shrdlu.expr_dof(rule_rad)
                                    if cfg.strict_dof and e_dof_r >= b_dof_r:
                                        continue

                                    kl_on_r2: float | None = None
                                    kl_off_r2: float | None = None
                                    if run_causal and n_causal_checks < max_causal_per_layer:
                                        ab_r: dict[str, torch.Tensor] = {}
                                        for z in g_active:
                                            bu = rem_rad[z[0]][2]
                                            f_id = rem_rad[z[0]][3]
                                            tr_u = act_tr_l[:, :, f_id]
                                            off_v = float(tr_u[:, t_sl_m][~cm_tr_s].mean()) if (~cm_tr_s).any() else float(tr_u.mean())
                                            ab_r[bu] = torch.full((1, int(tr_u.shape[1])), off_v, device=dev, dtype=dt)
                                        assert val_kl_on_off is not None
                                        mask_kl_r = cm_va_full if not last_only_l else cm_va_full[:, 0]
                                        kl_on_r2, kl_off_r2 = val_kl_on_off(mask_kl_r, ablate=ab_r)
                                        n_causal_checks += 1
                                        if cfg.verify_subcircuit:
                                            if kl_on_r2 < max(1e-4, 2.0 * kl_off_r2):
                                                continue
                                        elif kl_on_r2 <= max(1e-5, 1.3 * kl_off_r2):
                                            continue

                                    cname_r = _slug_name("conf-temp", [], decode_token, used_names)
                                    gl_r = f"({best_stat_nm} {best_op_r} {best_tau_r}) => radial-scale-draft({d_clean_r:+.2f}, {len(kept_rad_u)} units)"
                                    rad_metrics: dict[str, Any] = {
                                        "basis": "R->R",
                                        "stat": best_stat_nm,
                                        "stat_op": best_op_r,
                                        "stat_tau": best_tau_r,
                                        "action": "radial-temp-scale",
                                        "delta": d_clean_r,
                                        "r2_in": round(float(best_in_r2), 4),
                                        "r2_tr": round(float(r2_tr_r), 4),
                                        "r2_va": round(float(r2_va_r), 4),
                                        "r2_va_shuf": round(float(r2_va_shuf), 4),
                                        "corr_med": round(float(np.median([z[1] for z in g_active])), 4),
                                        "rad_cos_med": round(float(np.median([abs(z[2]) for z in g_active])), 4),
                                        "wu_ratio_med": round(float(np.median([z[3] for z in g_active])), 4),
                                        "recruited": True, "n_units": len(kept_rad_u),
                                    }
                                    if best_stat_nm == "draft-margin":
                                        rad_metrics["margin_op"] = best_op_r
                                        rad_metrics["margin_tau"] = best_tau_r
                                    else:
                                        rad_metrics["entropy_op"] = best_op_r
                                        rad_metrics["entropy_tau"] = best_tau_r
                                    entry_r = _CircuitEntry(
                                        name=cname_r, kind="r-confidence", expr=rule_rad,
                                        units=kept_rad_u, layers=[l],
                                        relp_score=sum(rem_rad[z[0]][1] for z in g_active),
                                        bank_dof=b_dof_r, expr_dof=e_dof_r,
                                        ablate_kl=None if kl_on_r2 is None else round(kl_on_r2, 5),
                                        control_kl=None if kl_off_r2 is None else round(kl_off_r2, 5),
                                        metrics=rad_metrics,
                                        is_hole=False, gloss=gl_r, layer=l, sublayer=site, head=None,
                                        recruited=True,
                                        score_expr=rule_rad,
                                        notes=f"[R->R] radial {best_stat_nm} temperature scaling ({len(kept_rad_u)} units): {gl_r}",
                                    )
                                    circuits.append(entry_r)
                                    added.append(entry_r)
                                    refine_rules.append((rule_rad, gl_r))
                                    for z in g_active:
                                        _, _, bu, _, h_u, c_u = rem_rad[z[0]]
                                        layer_taken.add(bu)
                                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                                        if site == "mlp":
                                            claimed_mlp.add((l, c_u))
                                        else:
                                            claimed_ov.add((l, h_u, c_u))

                m_tr_flat = m_tr_l.reshape(-1).astype(np.float64) if m_tr_l is not None else np.zeros(0, dtype=np.float64)
                if m_tr_l is not None and m_va_l is not None and float(np.std(m_tr_flat)) > 1e-4:
                    # Build compact deduplicated quantile thresholds strictly from `m_tr_l` (ZERO val peeking!)
                    raw_taus_q = np.quantile(m_tr_flat, [0.25, 0.50, 0.75, 0.85, 0.90])
                    raw_taus = [float(_round_clean(float(qv), tol=0.05)) for qv in raw_taus_q.tolist()]
                    tau_cands: list[tuple[str, float, np.ndarray]] = []
                    seen_tc: set[tuple[str, float]] = set()
                    for tau_v in raw_taus:
                        for op_s in (">", "<"):
                            if (op_s, tau_v) in seen_tc:
                                continue
                            cm_tr = (m_tr_l > tau_v) if op_s == ">" else (m_tr_l < tau_v)
                            n_cm = int(cm_tr.sum())
                            if n_cm < 4 or n_cm > N_tr - 4:
                                continue
                            # Must span >= 2 distinct draft tokens & input tokens (token-agnostic certainty!)
                            d_cm = draft_tr_l[cm_tr]
                            x_cm = x_tr_s[cm_tr]
                            if d_cm.size < 2 or d_cm.min() == d_cm.max() or x_cm.size < 2 or x_cm.min() == x_cm.max():
                                continue
                            seen_tc.add((op_s, tau_v))
                            tau_cands.append((op_s, tau_v, cm_tr))

                    if tau_cands:
                        rem_meta = [
                            (idx_u, sc_u, base_uid, flat_u, h_i, c_i)
                            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i) in enumerate(unit_meta)
                            if base_uid not in layer_taken
                        ]
                        if rem_meta:
                            M_tau = np.stack([tc[2].reshape(-1).astype(np.float32) for tc in tau_cands], axis=0)
                            M_tau_c = M_tau - M_tau.mean(axis=1, keepdims=True)
                            m_ss = np.einsum("kn,kn->k", M_tau_c.astype(np.float64), M_tau_c.astype(np.float64))
                            rem_flats = [z[3] for z in rem_meta]
                            Y_rem = act_tr_l[:, :, rem_flats].reshape(N_tr, len(rem_meta)).astype(np.float32)
                            Y_rem_c = Y_rem - Y_rem.mean(axis=0, keepdims=True)
                            y_ss_rem = np.einsum("nu,nu->u", Y_rem_c.astype(np.float64), Y_rem_c.astype(np.float64))
                            dots_m = (M_tau_c @ Y_rem_c).astype(np.float64)  # [K_tau, U_rem]
                            denom_m = np.maximum(m_ss[:, None] * y_ss_rem[None, :], 1e-12)
                            r2_abs_m = np.where(
                                (m_ss[:, None] > 1e-10) & (y_ss_rem[None, :] > 1e-10),
                                (dots_m * dots_m) / denom_m,
                                0.0,
                            )

                            conf_cands: list[dict[str, Any]] = []
                            for r_i, (idx_u, sc_u, base_uid, flat_u, h_i, c_i) in enumerate(rem_meta):
                                col_r2 = r2_abs_m[:, r_i]
                                best_ti = int(np.argmax(col_r2))
                                r2_t = float(col_r2[best_ti])
                                if r2_t < r2_tr_floor:
                                    continue
                                sgn_c = 1 if float(dots_m[best_ti, r_i]) >= 0.0 else -1
                                op_s, tau_v, cm_tr = tau_cands[best_ti]
                                cm_va = (m_va_l > tau_v) if op_s == ">" else (m_va_l < tau_v)
                                if int(cm_va.sum()) < 2 or not (~cm_va).any():
                                    continue
                                a_tr_p = act_tr_l[:, :, flat_u].astype(np.float64) * sgn_c
                                a_va_p = act_va_l[:, :, flat_u].astype(np.float64) * sgn_c

                                # Reject if a single input token explains this unit better than draft margin
                                sr_pk_u = sr_peaks_pos[idx_u] if sgn_c > 0 else sr_peaks_neg[idx_u]
                                if sr_pk_u:
                                    y_f_c = a_tr_p.reshape(-1)
                                    y_c_c = y_f_c - y_f_c.mean()
                                    y_ss_c = float(np.dot(y_c_c, y_c_c))
                                    s_tok_p = _greedy_prune_tokens(
                                        sr_pk_u, pmap_0_s, y_c_c, y_ss_c,
                                        max_tokens=max_set, first_min_r2=0.08, min_gain=0.015, allow_weak_seed=False,
                                    )
                                    if s_tok_p:
                                        m_tok_tr = _fast_isin(x_tr_s, s_tok_p, isin_lut)
                                        r2_tok_tr = _bin_pos_r2(int(m_tok_tr.sum()), float(y_c_c[m_tok_tr.reshape(-1)].sum()), N_tr, y_ss_c)
                                        if r2_tok_tr > r2_t - 0.05:
                                            continue

                                f_tr_m = cm_tr.astype(np.float64)
                                f_va_m = cm_va.astype(np.float64)
                                r2_v = _heldout_r2_1d(f_tr_m, a_tr_p, f_va_m, a_va_p)
                                if r2_v < r2_va_floor:
                                    continue
                                conf_cands.append({
                                    "r2_tr": r2_t, "r2_va": r2_v, "sc": sc_u,
                                    "seed_uid": f"{base_uid}{'+' if sgn_c > 0 else '-'}",
                                    "op": op_s, "tau": tau_v,
                                    "cm_tr": cm_tr, "cm_va": cm_va,
                                    "f_tr": f_tr_m, "f_va": f_va_m,
                                    "a_tr": a_tr_p, "a_va": a_va_p,
                                })

                            conf_cands.sort(key=lambda z: -z["r2_tr"])
                            by_conf_key: dict[tuple[str, float], dict[str, Any]] = {}
                            for cc in conf_cands:
                                ck = (cc["op"], cc["tau"])
                                if ck not in by_conf_key:
                                    cc["seed_uids"] = [cc["seed_uid"]]
                                    by_conf_key[ck] = cc
                                elif cc["seed_uid"] not in by_conf_key[ck]["seed_uids"]:
                                    by_conf_key[ck]["seed_uids"].append(cc["seed_uid"])

                            pending_conf: list[dict[str, Any]] = []
                            seen_conf_units: set[str] = set(layer_taken)
                            for cl_c in sorted(by_conf_key.values(), key=lambda z: -z["r2_tr"])[:32]:
                                seed_av = [u_s for u_s in cl_c["seed_uids"] if u_s.rstrip("+-") not in seen_conf_units]
                                if not seed_av:
                                    continue
                                rec_c = recruit_units_for_features(
                                    lst, base_run, l,
                                    cl_c["f_tr"][..., None], cl_c["f_va"][..., None], vs,
                                    seed_av, seen_conf_units,
                                    min_r2_tr=0.25, min_r2_va=0.20, max_units=96, device=dev,
                                    layer_cache=rcache,
                                    site_filter=("ov" if site == "attn" else "mlp"),
                                )
                                kept_c = [u_s for u_s in rec_c if u_s.rstrip("+-") not in seen_conf_units]
                                if not kept_c:
                                    continue
                                cm_tr = cl_c["cm_tr"]
                                a_sc_tr = float(cl_c["a_tr"][cm_tr].mean()) if cm_tr.any() else 1.0
                                w_r_sum = np.zeros(d, dtype=np.float64)
                                for u_s in kept_c:
                                    info_w = _unit_write_vec_by_name(lst, u_s)
                                    if info_w is not None:
                                        w_r_sum += a_sc_tr * _rw_d(info_w[0], info_w[1], info_w[2])
                                    seen_conf_units.add(u_s.rstrip("+-"))
                                pending_conf.append({"cl": cl_c, "kept_units": kept_c, "w_r_sum": w_r_sum})

                            if pending_conf:
                                conf_sharps = _batch_sharp_dvecs(
                                    W_U_dt, [p["w_r_sum"] for p in pending_conf],
                                    d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac,
                                )
                                for p_it, (pol_c, tgt_c, _, mean_c) in zip(pending_conf, conf_sharps):
                                    cl_c = p_it["cl"]
                                    kept_c = [u_s for u_s in p_it["kept_units"] if u_s.rstrip("+-") not in layer_taken]
                                    if not kept_c:
                                        continue
                                    cm_tr, cm_va = cl_c["cm_tr"], cl_c["cm_va"]
                                    cond_m: Any = [cl_c["op"], "draft-margin", cl_c["tau"]]
                                    rule_c: Any | None = None
                                    action_tag = ""
                                    action_gl = ""

                                    # Action 1: sharp W_U target vote
                                    if pol_c in ("boost", "suppress") and tgt_c:
                                        w_eff_c = float(_round_clean(abs(mean_c / max(rho_out_tr, 1e-6))))
                                        if w_eff_c > 0.05:
                                            rule_c = _score_vote_expr(
                                                cond_m, tgt_c, w_eff_c, polarity=pol_c,
                                                use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token,
                                            )
                                            action_tag = f"vote-{pol_c}"
                                            action_gl = f"{pol_c} {_gloss_tokens(tgt_c[:4], decode_token)}"

                                    # Action 2: consistent sharpening / damping of `top` itself (indexed float32 + ONE BLAS GEMM!)
                                    if rule_c is None:
                                        dtok_on = draft_tr_l[cm_tr]
                                        valid_dt = (dtok_on >= 0) & (dtok_on < C)
                                        if valid_dt.any():
                                            # Index `lst.reads` FIRST in float32 (zero full `[V, d]` float64 copy!)
                                            u_top_tr = lst.reads[dtok_on[valid_dt]].astype(np.float32, copy=False)
                                            a_cols_2: list[np.ndarray] = []
                                            w_rows_2: list[np.ndarray] = []
                                            for u_s in kept_c:
                                                bu = u_s.rstrip("+-")
                                                pts = bu.split()
                                                info_w = _unit_write_vec_by_name(lst, u_s)
                                                if info_w is None:
                                                    continue
                                                sgn_u = np.float32(-1.0 if u_s.endswith("-") else 1.0)
                                                if pts[1] == "MLP":
                                                    au_tr = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                                                else:
                                                    hi, ci = (int(z) for z in pts[2].split(".", 1))
                                                    au_tr = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                                                if last_only_l and au_tr.shape[1] > 1:
                                                    au_tr = au_tr[:, -1:]
                                                a_cols_2.append(au_tr[cm_tr][valid_dt].astype(np.float32, copy=False) * sgn_u)
                                                w_rows_2.append(_rw_d(info_w[0], info_w[1], info_w[2]).astype(np.float32, copy=False))
                                            if a_cols_2:
                                                A_kept_2 = np.stack(a_cols_2, axis=1).astype(np.float32, copy=False)
                                                W_kept_2 = np.stack(w_rows_2, axis=0).astype(np.float32, copy=False)
                                                w_eff_units = A_kept_2 @ W_kept_2  # [N_on, d] float32, ONE BLAS GEMM
                                                top_dots = np.sum(w_eff_units * u_top_tr, axis=-1, dtype=np.float64)
                                                pr_top = float((top_dots > 0.0).mean())
                                                mu_top = float(top_dots.mean()) / max(rho_out_tr, 1e-6)
                                                if (pr_top >= 0.65 and mu_top > 0.05) or (pr_top <= 0.35 and mu_top < -0.05):
                                                    w_top_c = float(_round_clean(mu_top))
                                                    if abs(w_top_c) > 0.05:
                                                        rule_c = ["*", ["one-hot", "top"], ["if", cond_m, w_top_c, 0.0]]
                                                        action_tag = "top-boost" if w_top_c > 0 else "top-damp"
                                                        action_gl = f"{action_tag}(w={w_top_c})"

                                    # Action 3: W_U-null-space / residual-norm temperature calibration (ONE float32 GEMM!)
                                    if rule_c is None and "output" in base_run.resid:
                                        rng_a3 = np.random.default_rng(cfg.seed + 2027 + l * 17)
                                        cm_va_shuf3 = rng_a3.permutation(cm_va.reshape(-1)).reshape(cm_va.shape)
                                        r2_shuf3 = (
                                            _heldout_r2_1d(cl_c["f_tr"], cl_c["a_tr"], cm_va_shuf3.astype(np.float64), cl_c["a_va"])
                                            if (cm_va_shuf3.any() and (~cm_va_shuf3).any())
                                            else 0.0
                                        )
                                        if float(cl_c["r2_va"]) >= max(0.25, r2_shuf3 + 0.15):
                                            if r_out_cache is None:
                                                r_out_cache = base_run.resid["output"].detach().float().cpu().numpy()
                                            r_out_tr = r_out_cache[:vs, -1:] if (last_only_l and r_out_cache.shape[1] > 1) else r_out_cache[:vs]
                                            r_out_va = r_out_cache[vs:, -1:] if (last_only_l and r_out_cache.shape[1] > 1) else r_out_cache[vs:]
                                            if int(r_out_tr.shape[1]) == int(cm_tr.shape[1]) and int(r_out_va.shape[1]) == int(cm_va.shape[1]):
                                                r_on_tr = r_out_tr[cm_tr]
                                                r_on_va = r_out_va[cm_va]
                                                rw_bw = float(bank_route_w_fn(l, lst.n_layers, "readout")) if (bank_route_w_fn is not None and lst.routing_block_size > 0) else 1.0
                                                a_tr_cols_3: list[np.ndarray] = []
                                                a_va_cols_3: list[np.ndarray] = []
                                                w_rows_3: list[np.ndarray] = []
                                                for u_s in kept_c:
                                                    bu = u_s.rstrip("+-")
                                                    pts = bu.split()
                                                    info_w = _unit_write_vec_by_name(lst, u_s)
                                                    if info_w is None:
                                                        continue
                                                    sgn_u = np.float32(-1.0 if u_s.endswith("-") else 1.0)
                                                    if pts[1] == "MLP":
                                                        a_u = _act_cpu(l, "mlp")[:, :, int(pts[2])]
                                                    else:
                                                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                                                        a_u = _act_cpu(l, "ov")[:, :, hi * ly.head_dim + ci]
                                                    a_u_tr = a_u[:vs, -1:] if (last_only_l and a_u.shape[1] > 1) else a_u[:vs]
                                                    a_u_va = a_u[vs:, -1:] if (last_only_l and a_u.shape[1] > 1) else a_u[vs:]
                                                    a_tr_cols_3.append(a_u_tr[cm_tr].astype(np.float32, copy=False) * sgn_u)
                                                    a_va_cols_3.append(a_u_va[cm_va].astype(np.float32, copy=False) * sgn_u)
                                                    w_rows_3.append((info_w[2] * rw_bw).astype(np.float32, copy=False))
                                                if a_tr_cols_3:
                                                    W_kept_3 = np.stack(w_rows_3, axis=0).astype(np.float32, copy=False)
                                                    delta_on_tr = np.stack(a_tr_cols_3, axis=1).astype(np.float32, copy=False) @ W_kept_3
                                                    delta_on_va = np.stack(a_va_cols_3, axis=1).astype(np.float32, copy=False) @ W_kept_3
                                                else:
                                                    delta_on_tr = np.zeros_like(r_on_tr)
                                                    delta_on_va = np.zeros_like(r_on_va)
                                                diff_tr = r_on_tr - delta_on_tr
                                                diff_va = r_on_va - delta_on_va
                                                rho_w_tr = np.sqrt(np.mean(r_on_tr * r_on_tr, axis=-1, dtype=np.float64) + asm.EPS)
                                                rho_wo_tr = np.sqrt(np.mean(diff_tr * diff_tr, axis=-1, dtype=np.float64) + asm.EPS)
                                                rho_w_va = np.sqrt(np.mean(r_on_va * r_on_va, axis=-1, dtype=np.float64) + asm.EPS)
                                                rho_wo_va = np.sqrt(np.mean(diff_va * diff_va, axis=-1, dtype=np.float64) + asm.EPS)
                                                sc_tr = float(np.median(rho_wo_tr / np.maximum(rho_w_tr, 1e-8))) - 1.0
                                                sc_va = float(np.median(rho_wo_va / np.maximum(rho_w_va, 1e-8))) - 1.0
                                                if abs(sc_tr) >= 0.03 and sc_tr * sc_va > 0.0 and abs(sc_tr - sc_va) < 0.25:
                                                    d_clean = float(_round_clean(sc_tr))
                                                    if abs(d_clean) >= 0.03:
                                                        rule_c = ["*", "draft", ["if", cond_m, d_clean, 0.0]]
                                                        action_tag = "temp-scale"
                                                        action_gl = f"scale-draft({d_clean:+.2f})"

                                    if rule_c is None:
                                        continue
                                    b_dof_c = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_c)
                                    e_dof_c = shrdlu.expr_dof(rule_c)
                                    if cfg.strict_dof and e_dof_c >= b_dof_c:
                                        continue

                                    kl_on_c: float | None = None
                                    kl_off_c: float | None = None
                                    if run_causal and n_causal_checks < max_causal_per_layer:
                                        ab_c: dict[str, torch.Tensor] = {}
                                        for u_s in kept_c:
                                            bu = u_s.rstrip("+-")
                                            pts = bu.split()
                                            if pts[1] == "MLP":
                                                tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                                            else:
                                                hi, ci = (int(z) for z in pts[2].split(".", 1))
                                                tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                                            tq_orig = int(tr_u.shape[1])
                                            if last_only_l and tq_orig > 1:
                                                tr_u = tr_u[:, -1:]
                                            off_v = float(tr_u[~cm_tr].mean()) if (~cm_tr).any() else float(tr_u.mean())
                                            ab_c[bu] = torch.full((1, tq_orig), off_v, device=dev, dtype=dt)
                                        assert val_kl_on_off is not None
                                        mask_kl_c = cm_va if not last_only_l else cm_va[:, 0]
                                        kl_on_c, kl_off_c = val_kl_on_off(mask_kl_c, ablate=ab_c)
                                        n_causal_checks += 1
                                        if cfg.verify_subcircuit:
                                            if kl_on_c < max(1e-4, 2.0 * kl_off_c):
                                                continue
                                        elif kl_on_c <= max(1e-5, 1.3 * kl_off_c):
                                            continue

                                    cname_c = _slug_name("conf", [], decode_token, used_names)
                                    gl_c = f"(draft-margin {cl_c['op']} {cl_c['tau']}) => {action_gl}"
                                    entry_c = _CircuitEntry(
                                        name=cname_c, kind="r-confidence", expr=rule_c,
                                        units=kept_c, layers=[l],
                                        relp_score=float(cl_c["sc"]), bank_dof=b_dof_c, expr_dof=e_dof_c,
                                        ablate_kl=None if kl_on_c is None else round(kl_on_c, 5),
                                        control_kl=None if kl_off_c is None else round(kl_off_c, 5),
                                        metrics={
                                            "basis": "R->R", "margin_op": cl_c["op"], "margin_tau": cl_c["tau"],
                                            "action": action_tag, "r2_tr": round(float(cl_c["r2_tr"]), 4),
                                            "r2_va": round(float(cl_c["r2_va"]), 4),
                                            "recruited": True, "n_units": len(kept_c),
                                        },
                                        is_hole=False, gloss=gl_c, layer=l, sublayer=site, head=None,
                                        recruited=True,
                                        score_expr=rule_c,
                                        notes=f"[R->R] draft-confidence calibration ({len(kept_c)} units): {gl_c}",
                                    )
                                    circuits.append(entry_c)
                                    added.append(entry_c)
                                    refine_rules.append((rule_c, gl_c))
                                    for u_s in kept_c:
                                        bu = u_s.rstrip("+-")
                                        layer_taken.add(bu)
                                        lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                                        pts = bu.split()
                                        if pts[1] == "MLP":
                                            claimed_mlp.add((l, int(pts[2])))
                                        elif pts[1] == "OV":
                                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                                            claimed_ov.add((l, hi, ci))

        if lift_ctx is not None:
            lift_ctx.evict_cpu(l)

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
