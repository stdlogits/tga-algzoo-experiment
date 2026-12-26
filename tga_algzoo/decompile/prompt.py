"""Single-prompt siphonophore zooid & representation circuit decompiler (`decompile_prompt`)."""

from __future__ import annotations

import re
import time
from typing import Any, Callable

import numpy as np
import torch

from .. import metrics_kl, shrdlu
from ..analysis import lens, unit_graph
from ..etaoin import asm, interp
from ..runtime import resolve_eval_device_dtype
from .dual_lens import EPS, _RESERVED_SHRDLU_NAMES
from .ledger import (
    DecompileConfig,
    DecompileResult,
    _CircuitEntry,
    _build_rep_graph,
    _hole_expr,
    _in_set_expr,
    _make_program,
    _round_clean,
    _score_sum_expr,
    _score_vote_expr,
    _tok_lit,
)
from .lifters import (
    _gloss_tokens,
    _mlp_unit_dof,
    _ov_unit_dof,
    _qk_pair_dof,
    _resolve_tokenizer_io,
    _select_sharp_targets,
    _slug_name,
    _tok_label,
)


def decompile_prompt(
    lst: asm.Listing,
    x_prompt: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    x_bg: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    config: DecompileConfig | None = None,
    max_zooids: int = 4,
    max_reps: int = 12,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> DecompileResult:
    """Decompile the mechanistic representation circuit of a single prompt (`B == 1`) into v4 `.shrdlu`."""
    t_start = time.perf_counter()
    tok_id_p, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_p = bool(tok_id_p and decode_token is not None)
    _in_set_p = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    _tlit_p = lambda tid: _tok_lit(
        tid, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    _vote_p = lambda cond, tids, w, pol="boost": _score_vote_expr(
        cond, tids, w, polarity=pol, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token
    )
    if x_prompt.ndim == 1:
        x_1 = x_prompt.unsqueeze(0)
    elif x_prompt.ndim == 2 and x_prompt.shape[0] == 1:
        x_1 = x_prompt
    else:
        raise ValueError(f"decompile_prompt expects [T] or [1, T], got shape {tuple(x_prompt.shape)}")
    if lst.vocab is None:
        raise ValueError("decompile_prompt currently requires a discrete-token listing (vocab is not None)")

    cfg = config or DecompileConfig()
    req_dev = device if device is not None else cfg.device
    req_dt = dtype if dtype is not None else cfg.dtype
    if req_dt is None:
        req_dt = torch.float32
    dev, dt = resolve_eval_device_dtype(req_dev, req_dt, fallback_device=x_1.device, work_size=x_1.numel() * lst.d)
    x_dev = x_1.to(dev)
    T = int(x_dev.shape[1])
    t_pos = target_pos if target_pos >= 0 else (T + target_pos)
    if not (0 <= t_pos < T):
        raise ValueError(f"target_pos={target_pos} out of range for prompt length {T}")

    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    x_np = x_1[0].detach().cpu().numpy()
    prep = interp.prepare_listing(lst, dev, dt, logits_only=False)
    base_run = interp.interpret(lst, x_dev, dtype=dt, device=dev, prepared=prep)

    base_lg_all = base_run.logits
    if base_lg_all.ndim == 3:
        lg_tgt = base_lg_all[0, t_pos].detach().float()
    else:
        lg_tgt = base_lg_all[0].detach().float()
    top2_ids = lg_tgt.topk(min(2, C)).indices.cpu().tolist()
    if target_tokens is None:
        ans_id = int(top2_ids[0])
        dist_id = int(top2_ids[1]) if len(top2_ids) > 1 else ans_id
        t_spec: tuple[int, int] | int | None = (ans_id, dist_id) if ans_id != dist_id else ans_id
    elif isinstance(target_tokens, tuple):
        ans_id, dist_id = int(target_tokens[0]), int(target_tokens[1])
        t_spec = (ans_id, dist_id)
    else:
        ans_id = int(target_tokens)
        dist_id = int(top2_ids[1]) if (len(top2_ids) > 1 and int(top2_ids[0]) == ans_id) else int(top2_ids[0])
        t_spec = ans_id

    base_margin = float((lg_tgt[ans_id] - lg_tgt[dist_id]).item()) if ans_id != dist_id else float(lg_tgt[ans_id].item())

    pm_1 = torch.zeros((1, T), dtype=torch.float32, device=dev)
    pm_1[0, t_pos] = 1.0

    unit_budget = {
        "ov": min(cfg.top_k_ov_units, 64),
        "mlp": min(cfg.top_k_mlp_units, 96),
        "q": min(cfg.top_k_qk_units, 48),
        "k": min(cfg.top_k_qk_units, 48),
        "alpha": min(cfg.top_k_ctrl_units, 16),
        "beta": min(cfg.top_k_ctrl_units, 16),
    }

    # --- Step 1: Primary signed single-prompt RelP trace ---
    ug_main, scores_main = unit_graph.trace_listing(
        lst,
        x_dev,
        scalar=(C == 1),
        min_edge=max(0.015, cfg.min_relp_edge),
        unit_budget=unit_budget,
        pos_mask=pm_1 if lst.readout == "all" else None,
        dtype=dt,
        device=dev,
        return_scores=True,
        signed=True,
        target_tokens=t_spec,
        include_routers=(lst.routing_block_size > 0),
    )
    all_edges: list[dict[str, Any]] = list(ug_main["edges"])

    # --- Step 2: Fit dual R/S lenses ---
    rs_lenses: lens.RSLenses | None = None
    if cfg.fit_rs_lens and L >= 1:
        x_lens = x_bg.to(dev) if x_bg is not None else x_dev
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_lens,
            device=dev,
            dtype=dt,
            skip_first=0 if x_bg is None else min(4, max(0, int(x_lens.shape[1]) // 8)),
            max_docs=min(int(x_lens.shape[0]), 16),
            max_seq=min(int(x_lens.shape[1]), 128),
        )

    W_U_dev = prep.reads.float()
    W_E_dev = prep.embed.float()
    r_out_1 = base_run.resid["output"][0].detach().float().cpu().numpy().astype(np.float64)
    rho_out = float(np.sqrt(np.mean(r_out_1[min(t_pos, len(r_out_1) - 1)] ** 2) + EPS))

    def _bank_rw(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _r_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_write(l, site, vec_d, W_U_dev)
        return (W_U_dev @ torch.as_tensor((vec_d * _bank_rw(l)).astype(np.float32), device=dev)).detach().cpu().numpy()

    def _s_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        return (W_E_dev @ torch.as_tensor(vec_d.astype(np.float32), device=dev)).detach().cpu().numpy()

    # --- Step 3: Siphonophore Zooid Discovery & Tracing ---
    spine_reads: list[dict[str, Any]] = []
    zooids: list[dict[str, Any]] = []
    zooid_units: set[str] = set()
    if max_zooids > 0 and L >= 2:
        prev_top = -1
        flip_cands: list[tuple[float, int, int, torch.Tensor]] = []
        for l in range(L - 1):
            r_key = f"L{l + 1} attn"
            if r_key not in base_run.resid:
                continue
            r_l = base_run.resid[r_key][0].detach().float()
            p_idx = min(t_pos, int(r_l.shape[0]) - 1)
            r_vec = r_l[p_idx]
            if rs_lenses is not None:
                R_m = torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                lg_l = (r_vec @ R_m.T) @ W_U_dev.T
            else:
                lg_l = (r_vec * _bank_rw(l)) @ W_U_dev.T
            top2_l = lg_l.topk(min(2, C))
            t1_l = int(top2_l.indices[0].item())
            gap_l = float((top2_l.values[0] - top2_l.values[1]).item()) if C > 1 else float(top2_l.values[0].item())
            spine_reads.append({
                "layer": l, "pos": p_idx, "top1": t1_l,
                "label": _tok_label(t1_l, decode_token), "margin": round(gap_l, 3),
            })
            if t1_l != prev_top and gap_l > 0.5:
                if rs_lenses is not None:
                    r_dir = W_U_dev[t1_l] @ torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                else:
                    r_dir = W_U_dev[t1_l]
                flip_cands.append((gap_l, l, t1_l, r_dir.detach()))
                prev_top = t1_l

        flip_cands.sort(key=lambda z: -z[0])
        for gap_l, l_z, tok_z, r_dir_z in flip_cands[:max_zooids]:
            z_graph, _ = unit_graph.trace_listing(
                lst, x_dev, scalar=(C == 1), min_edge=max(0.03, cfg.min_relp_edge),
                unit_budget={"ov": 24, "mlp": 32, "q": 16, "k": 16, "alpha": 8, "beta": 8},
                dtype=dt, device=dev, return_scores=True, signed=True,
                target_site=(l_z, t_pos, r_dir_z),
            )
            top_z_nodes = sorted(z_graph["nodes"], key=lambda n: -float(n["relp"]))[:8]
            z_unames = [str(n["name"]) for n in top_z_nodes if float(n["relp"]) > 0]
            zooid_units.update(z_unames)
            for e in z_graph["edges"]:
                e_copy = dict(e)
                e_copy["zooid"] = f"L{l_z}:{_tok_label(tok_z, decode_token)}"
                all_edges.append(e_copy)
            zooids.append({
                "layer": l_z, "pos": t_pos, "tok": tok_z,
                "label": _tok_label(tok_z, decode_token), "margin": round(gap_l, 3),
                "top_units": z_unames[:6], "n_edges": len(z_graph["edges"]),
            })

    # --- Step 4: Collect top prompt-active OV & MLP units and cluster into Representations ---
    out_by_src: dict[str, list[dict[str, Any]]] = {}
    for e in all_edges:
        out_by_src.setdefault(str(e["source"]), []).append(e)

    unit_records: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    cand_u_list: list[tuple[float, str, int, str, int, int]] = []
    for l, ly in enumerate(lst.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores_main["ov"][l, h, c])
                unm = f"L{l} OV {h}.{c}"
                if sc > 0 or unm in zooid_units:
                    cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "ov", h, c))
        for m in range(lst.mlp_dim):
            sc = float(scores_main["mlp"][l, m])
            unm = f"L{l} MLP {m}"
            if sc > 0 or unm in zooid_units:
                cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "mlp", 0, m))
    cand_u_list.sort(key=lambda z: -z[0])
    max_sc_p = cand_u_list[0][0] if cand_u_list else 1.0

    for sc, unm, l, kind_u, h, idx in cand_u_list[:48]:
        if unm in seen_u or sc < 0.02 * max(max_sc_p, 1e-12):
            continue
        seen_u.add(unm)
        ly = lst.layers[l]
        if kind_u == "ov":
            u_flat = h * ly.head_dim + idx
            act_1 = base_run.layers[l]["ov"][0, :, u_flat].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.ov[h, idx, 2].astype(np.float64)
            site_u = "attn"
            dof_u = _ov_unit_dof(ly, h, idx)
        else:
            act_1 = base_run.layers[l]["mlp"][0, :, idx].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.mlp[idx, 2].astype(np.float64)
            site_u = "mlp"
            dof_u = _mlp_unit_dof(ly, idx)

        p_len = len(act_1)
        a_tgt = float(act_1[min(t_pos, p_len - 1)])
        peak_p = int(np.argmax(np.abs(act_1)))
        a_peak = float(act_1[peak_p])
        eff_a = a_tgt if abs(a_tgt) >= 0.25 * max(abs(a_peak), 1e-8) else a_peak
        if abs(eff_a) < 1e-5:
            continue
        w_eff = w_out * eff_a
        u_r = _r_proj(l, site_u, w_eff)
        u_s = _s_proj(l, site_u, w_eff)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))
        m_push = float(u_r[ans_id] - u_r[dist_id]) if ans_id != dist_id else float(u_r[ans_id])
        bos_dom = (abs(float(act_1[0])) > 2.5 * (float(np.mean(np.abs(act_1[1:]))) + 1e-6)) if p_len >= 2 else False
        out_st = [e for e in out_by_src.get(unm, ()) if str(e.get("side", "")) in ("q", "k", "a", "b")]
        steer_out_sh = sum(float(e.get("share", 0.0)) for e in out_st)
        steer_targets = sorted({str(e["target"]) for e in out_st})

        r_norm = float(np.linalg.norm(u_r)) + 1e-12
        s_norm = float(np.linalg.norm(u_s)) + 1e-12
        unit_records.append({
            "unit": unm, "kind": kind_u, "l": l, "h": h, "idx": idx, "site": site_u,
            "relp": sc, "dof": dof_u, "act": act_1, "eff_a": eff_a, "peak_pos": peak_p,
            "peak_tok": int(x_np[min(peak_p, T - 1)]), "w_eff": w_eff,
            "u_r": u_r, "u_s": u_s, "r_unit": (u_r / r_norm).astype(np.float32), "s_unit": (u_s / s_norm).astype(np.float32),
            "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
            "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
            "margin_push": m_push, "bos_dom": bos_dom,
            "steer_out_sh": steer_out_sh, "steer_targets": set(steer_targets),
            "in_zooid": unm in zooid_units,
        })

    # Vectorized joint (R, S, blind-steer) representation clustering!
    clusters: list[list[dict[str, Any]]] = []
    if unit_records:
        n_ur = len(unit_records)
        R_mat = np.stack([u["r_unit"] for u in unit_records], axis=0)
        S_mat = np.stack([u["s_unit"] for u in unit_records], axis=0)
        W_mat = np.stack([u["w_eff"].astype(np.float32) for u in unit_records], axis=0)
        W_norm = W_mat / np.maximum(np.linalg.norm(W_mat, axis=1, keepdims=True), 1e-12)
        cos_r_m = R_mat @ R_mat.T
        cos_s_m = S_mat @ S_mat.T
        cos_w_m = W_norm @ W_norm.T
        adj_ur = np.minimum(cos_r_m, cos_s_m) >= 0.40
        for i in range(n_ur):
            if unit_records[i]["pol_r"] != "none":
                continue
            sti = unit_records[i]["steer_targets"]
            if not sti:
                continue
            for j in range(i + 1, n_ur):
                if unit_records[j]["pol_r"] == "none" and (sti & unit_records[j]["steer_targets"]) and cos_w_m[i, j] >= 0.35:
                    adj_ur[i, j] = adj_ur[j, i] = True
        used_ur: set[int] = set()
        for i in range(n_ur):
            if i in used_ur:
                continue
            grp_idx = [i]
            used_ur.add(i)
            for j in range(i + 1, n_ur):
                if j not in used_ur and adj_ur[i, j]:
                    grp_idx.append(j)
                    used_ur.add(j)
            clusters.append([unit_records[k] for k in grp_idx])

    used_names: set[str] = set(_RESERVED_SHRDLU_NAMES)
    circuits: list[_CircuitEntry] = []
    body: list[Any] = []
    gloss_map: dict[str, str] = {}
    combine_rules: list[Any] = []
    bos_ratios: dict[str, float] = {}
    rep_unit_set: set[str] = set()

    clusters.sort(key=lambda g: -sum(u["relp"] for u in g))
    for grp in clusters[:max_reps]:
        u_r_sum = sum(u["u_r"] for u in grp)
        u_s_sum = sum(u["u_s"] for u in grp)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        tot_mpush = sum(u["margin_push"] for u in grp)
        peak_toks = list(dict.fromkeys(u["peak_tok"] for u in grp))[:4]
        is_inh = all(u["bos_dom"] for u in grp)
        is_blind = (pol_r == "none" and sum(u["steer_out_sh"] for u in grp) >= 0.08)
        is_zooid = any(u["in_zooid"] for u in grp)

        if is_inh:
            rep_ex: Any = ["=", "in", _tlit_p(int(x_np[0]))]
            pref = "inh"
        elif peak_toks:
            rep_ex = _in_set_p("in", peak_toks)
            pref = "blind" if is_blind else ("zooid" if is_zooid else "rep")
        else:
            rep_ex = _hole_expr(["in"], "bool")
            pref = "rep"

        slug_t = tgt_r[:1] if tgt_r else peak_toks[:1]
        cname = _slug_name(pref, slug_t, decode_token, used_names)
        u_ids = [u["unit"] for u in grp]
        lyrs = sorted({u["l"] for u in grp})
        b_dof = sum(u["dof"] for u in grp)
        e_dof = shrdlu.expr_dof(rep_ex)
        basis_tag = "S->blind(steer)" if is_blind else ("S->S+R" if (pol_s != "none" and pol_r != "none") else ("S->R" if pol_r != "none" else ("S->S" if pol_s != "none" else "S->latent")))

        gl_parts = [f"in({_gloss_tokens(peak_toks[:3], decode_token) or peak_toks[:3]})"]
        if pol_r != "none" and tgt_r:
            gl_parts.append(f"{pol_r}({_gloss_tokens(tgt_r[:3], decode_token) or tgt_r[:3]})")
        elif is_blind:
            gl_parts.append(f"steer({len(set().union(*(u['steer_targets'] for u in grp)))} Q/K)")
        if is_inh:
            gl_parts.append("inherent/BOS")
        if is_zooid:
            gl_parts.append("zooid")
        gl = " -> ".join(gl_parts)

        bos_ratios[cname] = 5.0 if is_inh else 0.5
        body.append(["define", cname, rep_ex])
        gloss_map[cname] = gl
        rep_unit_set.update(u_ids)

        sc_p = None
        if pol_r in ("boost", "suppress") and tgt_r:
            w_p = _round_clean(max(0.1, abs(mean_r / max(rho_out, 1e-6))))
            sc_p = _vote_p(cname, tgt_r, w_p, pol=pol_r)
            combine_rules.append(sc_p)
        elif abs(tot_mpush) > 0.15 * max(abs(base_margin), 0.5):
            rk_m = "boost" if tot_mpush > 0 else "suppress"
            w_p = _round_clean(max(0.1, abs(tot_mpush / max(rho_out, 1e-6))))
            sc_p = _vote_p(cname, [ans_id], w_p, pol=rk_m)
            combine_rules.append(sc_p)

        circuits.append(_CircuitEntry(
            name=cname,
            kind="blind-rep" if is_blind else ("zooid-rep" if is_zooid else "prompt-rep"),
            expr=rep_ex, score_expr=sc_p, units=u_ids, layers=lyrs,
            relp_score=sum(u["relp"] for u in grp),
            bank_dof=b_dof, expr_dof=e_dof,
            metrics={
                "basis": basis_tag, "n_units": len(grp),
                "margin_push": round(tot_mpush, 4),
                "root_type": "inherent" if is_inh else "dependent",
                "in_zooid": is_zooid, "r_targets": tgt_r, "s_targets": tgt_s,
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="prompt-rep",
            notes=f"[{basis_tag}] prompt representation ({len(grp)} units, Δmargin={tot_mpush:+.3f}): {gl}",
        ))

    # --- Step 5: Lift Prompt Split-Q/K `bTGA` Steering Pathways (v4 `attend~`) ---
    btga_b_edges = []
    for e in all_edges:
        if str(e.get("side", "")) != "B":
            continue
        t_parts = str(e["target"]).split()
        if len(t_parts) == 3 and t_parts[0].startswith("L"):
            l_b = int(t_parts[0][1:])
            if 0 <= l_b < L and lst.layers[l_b].mixer == "btga":
                btga_b_edges.append(e)
    btga_b_edges.sort(key=lambda e: -float(e.get("score", 0.0)))
    seen_steer_pairs: set[tuple[int, int]] = set()
    for be in btga_b_edges[:16]:
        s_parts = str(be["source"]).split()
        t_parts = str(be["target"]).split()
        if len(s_parts) != 3 or len(t_parts) != 3:
            continue
        l_b = int(t_parts[0][1:])
        h_b, qi_b = (int(z) for z in t_parts[2].split("."))
        _, kj_b = (int(z) for z in s_parts[2].split("."))
        q_act_1 = base_run.layers[l_b]["q"][0, :, h_b, qi_b].detach().float().cpu().numpy()
        k_act_1 = base_run.layers[l_b]["k"][0, :, h_b, kj_b].detach().float().cpu().numpy()
        q_pk = min(t_pos, len(q_act_1) - 1)
        k_pk = int(np.argmax(np.abs(k_act_1[: t_pos + 1]))) if lst.causal else int(np.argmax(np.abs(k_act_1)))
        q_tok, k_tok = int(x_np[q_pk]), int(x_np[k_pk])
        if (q_tok, k_tok) in seen_steer_pairs:
            continue
        seen_steer_pairs.add((q_tok, k_tok))
        sc_w_p = 1.0 if float(be.get("weight", 1.0)) >= 0 else -1.0
        ex_st: Any = [
            "attend~", ["j"],
            ["if", ["and", ["=", "in", _tlit_p(q_tok)], ["at", "j", ["=", "in", _tlit_p(k_tok)]]], sc_w_p, 0.0],
            ["real", ["at", "j", "in"]],
        ]
        sname = _slug_name("steer", [q_tok, k_tok], decode_token, used_names)
        gl_st = f"Q({_tok_label(q_tok, decode_token)}) --B--> K({_tok_label(k_tok, decode_token)}@{k_pk})"
        body.append(["define", sname, ex_st])
        gloss_map[sname] = gl_st
        u_st = [str(be["target"]), str(be["source"])]
        routed_st = [str(e["target"]) for e in out_by_src.get(str(be["target"]), ()) if str(e.get("side", "")) == "route"]
        u_st.extend(routed_st[:4])
        circuits.append(_CircuitEntry(
            name=sname, kind="prompt-steer", expr=ex_st, units=u_st, layers=[l_b],
            relp_score=float(be.get("score", 0.0)),
            bank_dof=_qk_pair_dof(lst.layers[l_b], h_b, qi_b, kj_b),
            expr_dof=shrdlu.expr_dof(ex_st),
            metrics={"basis": "steer", "q_pos": q_pk, "k_pos": k_pk, "q_tok": q_tok, "k_tok": k_tok, "routed_ov": len(routed_st)},
            is_hole=False, gloss=gl_st, layer=l_b, sublayer="btga", head=h_b,
            notes=f"prompt split-Q/K steer ({gl_st})",
        ))
        if len(seen_steer_pairs) >= 4:
            break

    # --- Step 6: Prompt-Level Causal Ablation Verification ---
    rng = np.random.default_rng(cfg.seed)
    ab_circ: dict[str, torch.Tensor] = {}
    for unm in rep_unit_set:
        parts = unm.split()
        if len(parts) == 3 and parts[1] in ("OV", "MLP"):
            l_u = int(parts[0][1:])
            t_len = base_run.layers[l_u]["ov"].shape[1] if parts[1] == "OV" else base_run.layers[l_u]["mlp"].shape[1]
            ab_circ[unm] = torch.zeros((1, t_len), device=dev, dtype=dt)

    prompt_causal: dict[str, Any] = {
        "target_pos": t_pos,
        "ans_tok": ans_id,
        "ans_label": _tok_label(ans_id, decode_token),
        "dist_tok": dist_id,
        "dist_label": _tok_label(dist_id, decode_token),
        "base_margin": round(base_margin, 4),
        "n_circuit_units": len(ab_circ),
    }
    if ab_circ:
        lg_ab_c = interp.interpret(lst, x_dev, ablate=ab_circ, logits_only=True, prepared=prep).logits
        lg_c_t = lg_ab_c[0, t_pos].detach().float() if lg_ab_c.ndim == 3 else lg_ab_c[0].detach().float()
        c_margin = float((lg_c_t[ans_id] - lg_c_t[dist_id]).item()) if ans_id != dist_id else float(lg_c_t[ans_id].item())
        c_kl, _ = metrics_kl.kl_stats(lg_tgt.unsqueeze(0), lg_c_t.unsqueeze(0))
        prompt_causal["circuit_ablate_margin"] = round(c_margin, 4)
        prompt_causal["circuit_margin_drop"] = round(base_margin - c_margin, 4)
        prompt_causal["circuit_ablate_kl"] = round(c_kl, 5)

        all_ov_mlp = [u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP") and u not in ab_circ]
        if all_ov_mlp:
            k_r = min(len(ab_circ), len(all_ov_mlp))
            pick_r = rng.choice(len(all_ov_mlp), size=k_r, replace=False)
            ab_rand: dict[str, torch.Tensor] = {}
            for ri in pick_r.tolist():
                unm_r = all_ov_mlp[ri]
                parts_r = unm_r.split()
                l_r = int(parts_r[0][1:])
                t_len_r = base_run.layers[l_r]["ov"].shape[1] if parts_r[1] == "OV" else base_run.layers[l_r]["mlp"].shape[1]
                ab_rand[unm_r] = torch.zeros((1, t_len_r), device=dev, dtype=dt)
            lg_ab_r = interp.interpret(lst, x_dev, ablate=ab_rand, logits_only=True, prepared=prep).logits
            lg_r_t = lg_ab_r[0, t_pos].detach().float() if lg_ab_r.ndim == 3 else lg_ab_r[0].detach().float()
            r_margin = float((lg_r_t[ans_id] - lg_r_t[dist_id]).item()) if ans_id != dist_id else float(lg_r_t[ans_id].item())
            r_kl, _ = metrics_kl.kl_stats(lg_tgt.unsqueeze(0), lg_r_t.unsqueeze(0))
            prompt_causal["random_margin_drop"] = round(base_margin - r_margin, 4)
            prompt_causal["random_ablate_kl"] = round(r_kl, 5)

    # Assemble standalone v4 `.shrdlu` prompt circuit program
    hole_ins = [c.name for c in circuits[:8]] or ["in"]
    combine_rules.append(_hole_expr(hole_ins, ["vec", "out"]))
    body.append(_score_sum_expr(combine_rules))

    prog = _make_program(lst, T, body, tokenizer=tok_id_p)
    raw_text = shrdlu.format_program(prog)
    if gloss_map:
        out_lines = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog, vocab_size=V if tok_id_p else None)
    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, all_edges, bos_ratios=bos_ratios)
    rep_graph["zooids"] = zooids
    rep_graph["spine"] = spine_reads

    n_all_active = max(1, len([u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP")]))
    hole_frac = max(0.0, min(1.0, 1.0 - len(rep_unit_set) / n_all_active))

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=None,
        hole_fraction=round(hole_frac, 4),
        edges=all_edges,
        subcircuit_metrics=prompt_causal,
        rep_graph=rep_graph,
        stats={
            "pass": "prompt",
            "circuits_lifted": len(circuits),
            "zooids_traced": len(zooids),
            "edges_traced": len(all_edges),
            "rep_graph_summary": rep_graph["summary"],
            "prompt_causal": prompt_causal,
            "check_issues": issues,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        },
    )
