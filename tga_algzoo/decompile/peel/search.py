"""Residual RelP hotspot discovery (`find_hotspots`) and Tier-2 bounded circuit search."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from rslens import kl as rslens_kl

from tga_algzoo import shrdlu
from tga_algzoo.analysis import unit_graph
from tga_algzoo.decompile import ledger as ledger_mod, lifters as lifters_mod
from tga_algzoo.etaoin import asm, interp
from tga_algzoo.runtime import resolve_eval_device_dtype

from .bridges import (
    Hotspot,
    PeelConfig,
    PeeledCircuit,
    SiteBridge,
    _compute_cand_lse_hidden,
    _effective_max_cum_tail_kl,
    _effective_max_step_kl_inc,
    _effective_rd_cap_per_unit,
    _effective_search_r2,
    _effective_tail_cap,
    _fit_bridge,
    _interpret_logits_chunked,
    _kl_tail,
    _kl_tail_hidden,
    _precompute_lse,
    _resolve_kl_budget_from_entropy,
    _resolve_peel_cfg,
    _scalar_r2,
    _slice_tensor_map,
    _stream_to_features,
)
from .checkpoint import DecompileCheckpoint
from .prune import _units_dof, _zero_ablate_map


def _bank_act_and_W_from_run(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(act_k [B, Tq, k], W_k [k, d])` float64 factors for `units` at `(layer, sublayer)`."""
    ly = lst.layers[layer]
    d = lst.d
    if sublayer == "attn":
        ov_t = run.layers[layer]["ov"]
        D = ly.head_dim
        cols: list[int] = []
        W_rows: list[np.ndarray] = []
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                W_rows.append(ly.ov[h, c, 2].astype(np.float64))
        if not cols:
            return np.zeros((int(ov_t.shape[0]), int(ov_t.shape[1]), 0), dtype=np.float64), np.zeros((0, d), dtype=np.float64)
        act_k = ov_t[:, :, cols].detach().float().cpu().numpy().astype(np.float64)
        return act_k, np.stack(W_rows, axis=0)
    mlp_t = run.layers[layer]["mlp"]
    m_cols: list[int] = []
    W_m: list[np.ndarray] = []
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) == 3 and parts[1] == "MLP":
            m = int(parts[2])
            m_cols.append(m)
            W_m.append(ly.mlp[m, 2].astype(np.float64))
    if not m_cols:
        return np.zeros((int(mlp_t.shape[0]), int(mlp_t.shape[1]), 0), dtype=np.float64), np.zeros((0, d), dtype=np.float64)
    act_k = mlp_t[:, :, m_cols].detach().float().cpu().numpy().astype(np.float64)
    return act_k, np.stack(W_m, axis=0)


def _bank_delta_from_run_tensor(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
    *,
    prep: interp.PreparedListing | None = None,
) -> torch.Tensor:
    """Compute exact residual write `Δ_B [B, Tq, d]` as a float32 tensor on `run.layers[layer]`'s device."""
    ly = lst.layers[layer]
    d = lst.d
    act_t = run.layers[layer]["ov"] if sublayer == "attn" else run.layers[layer]["mlp"]
    dev_a = act_t.device
    cols: list[int] = []
    W_rows: list[np.ndarray] = []
    W_full: torch.Tensor | None = None
    if prep is not None:
        W_full = prep.layers[layer].Wo if sublayer == "attn" else prep.layers[layer].W_mlp_d
    use_prep_W = W_full is not None and W_full.device == dev_a
    if sublayer == "attn":
        D = ly.head_dim
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                if not use_prep_W:
                    W_rows.append(ly.ov[h, c, 2].astype(np.float32))
    else:
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "MLP":
                m = int(parts[2])
                cols.append(m)
                if not use_prep_W:
                    W_rows.append(ly.mlp[m, 2].astype(np.float32))
    if not cols:
        return torch.zeros((int(act_t.shape[0]), int(act_t.shape[1]), d), device=dev_a, dtype=torch.float32)
    cols_t = torch.as_tensor(cols, device=dev_a, dtype=torch.long)
    act_k_t = act_t.index_select(-1, cols_t).detach().float()
    if use_prep_W:
        assert W_full is not None
        W_k_t = W_full.index_select(0, cols_t).float()
    else:
        W_k_t = torch.as_tensor(np.ascontiguousarray(np.stack(W_rows, axis=0), dtype=np.float32), device=dev_a)
    return act_k_t @ W_k_t


def _bank_delta_from_run(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
    *,
    prep: interp.PreparedListing | None = None,
) -> np.ndarray:
    """Compute exact residual write `Δ_B [B, Tq, d]` contributed by `units` at `(layer, sublayer)`."""
    act_t = run.layers[layer]["ov"] if sublayer == "attn" else run.layers[layer]["mlp"]
    if act_t.device.type != "cpu":
        return _bank_delta_from_run_tensor(lst, run, units, layer, sublayer, prep=prep).cpu().numpy().astype(np.float64)
    act_k, W_k = _bank_act_and_W_from_run(lst, run, units, layer, sublayer)
    if W_k.shape[0] == 0:
        return np.zeros((act_k.shape[0], act_k.shape[1], lst.d), dtype=np.float64)
    return act_k @ W_k


def find_hotspots(
    ckpt: DecompileCheckpoint,
    x_tr: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run_tr: interp.Run | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    relp_scores: dict[str, np.ndarray] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[list[Hotspot], list[dict[str, Any]]]:
    """Run signed RelP on `ckpt.remainder` (peeled units zeroed!) and isolate top unexplained hotspots."""
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_tr.device, work_size=x_tr.numel() * ckpt.orig.d)
    relp_b = min(int(x_tr.shape[0]), max(1, int(pcfg.chunk_size)))
    x_relp = x_tr[:relp_b].to(dev)
    pm_relp = None if pos_mask is None else pos_mask[:relp_b].to(dev)

    if ckpt.remainder_units == 0:
        return [], []

    if relp_scores is not None and ug_edges is not None:
        scores = relp_scores
        edges = ug_edges
    else:
        unit_budget = {
            "ov": pcfg.top_k_ov_units,
            "mlp": pcfg.top_k_mlp_units,
            "q": 48,
            "k": 48,
            "alpha": 16,
            "beta": 16,
        }
        inj_relp = _slice_tensor_map(inject_resid, 0, relp_b, int(x_tr.shape[0]), dev, dt) if inject_resid else None
        ug, scores = unit_graph.trace_listing(
            ckpt.remainder,
            x_relp,
            scalar=(ckpt.orig.out == 1),
            min_edge=pcfg.min_relp_edge,
            unit_budget=unit_budget,
            pos_mask=pm_relp,
            dtype=dt,
            device=dev,
            return_scores=True,
            signed=True,
            inject_resid=inj_relp,
            include_routers=(ckpt.remainder.routing_block_size > 0),
        )
        edges = ug["edges"]

    # Map every already-peeled unit to its committed circuit name (plus input sources)
    unit_to_parent: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}
    for c in ckpt.circuits:
        for u in c.units:
            unit_to_parent[str(u).rstrip("+-")] = c.name

    in_by_tgt: dict[str, list[dict[str, Any]]] = {}
    for e in edges:
        in_by_tgt.setdefault(str(e["target"]), []).append(e)

    lo_l = 0 if layer_range is None else max(0, int(layer_range[0]))
    hi_l = ckpt.remainder.n_layers if layer_range is None else min(ckpt.remainder.n_layers, int(layer_range[1]))

    # Collect top-256 unexplained active OV and MLP units per (layer, sublayer) with positive RelP!
    peeled = ckpt.peeled_units
    default_p = ("in",) if ckpt.orig.vocab is not None else ("x",)
    raw_units: list[tuple[float, int, str, str, tuple[str, ...]]] = []
    _top_cap = 256
    for l in range(lo_l, hi_l):
        ly = ckpt.remainder.layers[l]
        ov_alive = ly.ov[:, :, 2].any(axis=-1)
        ov_sc = scores["ov"][l, : ly.heads, : ly.head_dim]
        ov_coords = np.argwhere(ov_alive & (ov_sc > 0))
        if ov_coords.shape[0] > _top_cap:
            ov_vals = ov_sc[ov_coords[:, 0], ov_coords[:, 1]]
            top_i = np.argpartition(-ov_vals, _top_cap - 1)[:_top_cap]
            ov_coords = ov_coords[top_i]
        for h, c in ov_coords.tolist():
            unm = f"L{l} OV {h}.{c}"
            if unm in peeled:
                continue
            sc = float(ov_sc[h, c])
            p_scores: dict[str, float] = {}
            for e in in_by_tgt.get(unm, ()):
                pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                if pn:
                    p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
            top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3]) or default_p
            raw_units.append((sc, l, "attn", unm, top_p))
        if ly.mlp.shape[0] > 0:
            mlp_alive = ly.mlp[:, 2].any(axis=-1)
            mlp_sc = scores["mlp"][l, : ly.mlp.shape[0]]
            mlp_idxs = np.flatnonzero(mlp_alive & (mlp_sc > 0))
            if mlp_idxs.size > _top_cap:
                m_vals = mlp_sc[mlp_idxs]
                top_m = np.argpartition(-m_vals, _top_cap - 1)[:_top_cap]
                mlp_idxs = mlp_idxs[top_m]
            for m in mlp_idxs.tolist():
                unm = f"L{l} MLP {m}"
                if unm in peeled:
                    continue
                sc = float(mlp_sc[m])
                p_scores = {}
                for e in in_by_tgt.get(unm, ()):
                    pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                    if pn:
                        p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
                top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3]) or default_p
                raw_units.append((sc, l, "mlp", unm, top_p))

    # Group by `(layer, sublayer, parent_tuple)` then sub-cluster by co-firing activation cosine
    # (`>= 0.55`) so distinct monosemantic LM units sharing `tok` don't get mashed into one hotspot!
    grouped: dict[tuple[int, str, tuple[str, ...]], list[tuple[float, str]]] = {}
    for sc, l, sub, unm, top_p in raw_units:
        grouped.setdefault((l, sub, top_p), []).append((sc, unm))

    B_tr_n = int(x_tr.shape[0])
    # Cache per-layer flattened activations `[N, U]` in float32 once so co-firing avoids fp64 copies!
    layer_act_cache: dict[tuple[int, str], np.ndarray] = {}

    def _get_layer_act_tensor(l: int, sub: str) -> torch.Tensor | None:
        if hyb_run_tr is None or l >= len(hyb_run_tr.layers):
            return None
        t_key = "ov" if sub == "attn" else "mlp"
        if t_key not in hyb_run_tr.layers[l]:
            return None
        t_mat = hyb_run_tr.layers[l][t_key][:B_tr_n].detach()
        return t_mat.reshape(-1, t_mat.shape[-1])

    def _get_layer_act(l: int, sub: str) -> np.ndarray | None:
        key_a = (l, sub)
        arr = layer_act_cache.get(key_a)
        if arr is not None:
            return arr
        t_mat = _get_layer_act_tensor(l, sub)
        if t_mat is None:
            return None
        arr = t_mat.float().cpu().numpy()
        layer_act_cache[key_a] = arr
        return arr

    def _unit_col(l: int, sub: str, unm: str) -> int | None:
        parts = unm.split()
        if sub == "attn" and parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            return h * ckpt.remainder.layers[l].head_dim + c
        if sub == "mlp" and parts[1] == "MLP":
            return int(parts[2])
        return None

    def _unit_act_flat(l: int, sub: str, unm: str) -> np.ndarray | None:
        mat = _get_layer_act(l, sub)
        if mat is None:
            return None
        col = _unit_col(l, sub, unm)
        if col is None or col >= mat.shape[1]:
            return None
        return mat[:, col]

    hotspots: list[Hotspot] = []
    for (l, sub, top_p), items in grouped.items():
        items.sort(key=lambda z: -z[0])
        pool = items[: max(pcfg.max_hotspot_units, 16)]
        # Co-firing sub-clustering when `hyb_run_tr` is available
        sub_clusters: list[list[tuple[float, str]]] = []
        if hyb_run_tr is not None and len(pool) > 1:
            vecs: list[np.ndarray | None] = [_unit_act_flat(l, sub, u) for _, u in pool]
            used_p: set[int] = set()
            for i in range(len(pool)):
                if i in used_p:
                    continue
                grp_i = [pool[i]]
                used_p.add(i)
                vi = vecs[i]
                ni = float(np.linalg.norm(vi)) + 1e-12 if vi is not None else 1.0
                for j in range(i + 1, len(pool)):
                    if j in used_p or len(grp_i) >= pcfg.max_hotspot_units:
                        continue
                    vj = vecs[j]
                    if vi is not None and vj is not None:
                        corr = abs(float(np.dot(vi, vj) / (ni * (float(np.linalg.norm(vj)) + 1e-12))))
                        if corr >= 0.55:
                            grp_i.append(pool[j])
                            used_p.add(j)
                sub_clusters.append(grp_i)
        else:
            sub_clusters.append(pool[: pcfg.max_hotspot_units])

        for chosen in sub_clusters:
            u_list = [u for _, u in chosen]
            max_sc = chosen[0][0]
            cluster_sc = max_sc * math.sqrt(len(chosen))
            q_ps: list[str] = []
            k_ps: list[str] = []
            if sub == "attn" and ckpt.remainder.layers[l].mixer == "btga":
                q_set: set[str] = set()
                k_set: set[str] = set()
                for u in u_list:
                    for e in in_by_tgt.get(u, ()):
                        if e.get("side") == "route":
                            q_u = str(e["source"])
                            for eq in in_by_tgt.get(q_u, ()):
                                if eq.get("side") == "q":
                                    pn = unit_to_parent.get(str(eq["source"]).rstrip("+-"))
                                    if pn:
                                        q_set.add(pn)
                                elif eq.get("side") == "B":
                                    k_u = str(eq["source"])
                                    for ek in in_by_tgt.get(k_u, ()):
                                        if ek.get("side") == "k":
                                            pn = unit_to_parent.get(str(ek["source"]).rstrip("+-"))
                                            if pn:
                                                k_set.add(pn)
                q_ps = sorted(q_set)[:2]
                k_ps = sorted(k_set)[:2]

            hotspots.append(
                Hotspot(
                    layer=l,
                    sublayer=sub,
                    units=u_list,
                    relp_score=cluster_sc,
                    parents=list(top_p),
                    q_parents=q_ps,
                    k_parents=k_ps,
                    bank_dof=_units_dof(ckpt.remainder, u_list),
                    note=f"L{l} {sub} ({len(u_list)} units, parents={','.join(top_p)})",
                )
            )
            if len(u_list) >= 2:
                u0 = u_list[0]
                hotspots.append(
                    Hotspot(
                        layer=l,
                        sublayer=sub,
                        units=[u0],
                        relp_score=max_sc * 1.05,
                        parents=list(top_p),
                        q_parents=q_ps,
                        k_parents=k_ps,
                        bank_dof=_units_dof(ckpt.remainder, [u0]),
                        note=f"L{l} {sub} (1 unit {u0}, parents={','.join(top_p)})",
                    )
                )

    # Vectorized on-device float32 per-layer excess kurtosis for high-sharpness monosemantic units!
    sharp_hotspots: list[Hotspot] = []
    if hyb_run_tr is not None and raw_units:
        seen_single = {tuple(h.units) for h in hotspots if len(h.units) == 1}
        layer_kurt_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for sc, l, sub, unm, top_p in raw_units:
            if (unm,) in seen_single:
                continue
            key_k = (l, sub)
            kv_pair = layer_kurt_cache.get(key_k)
            if kv_pair is None:
                t_mat = _get_layer_act_tensor(l, sub)
                if t_mat is None or int(t_mat.shape[0]) < 16:
                    layer_kurt_cache[key_k] = (np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
                    continue
                mf = t_mat.float()
                mc = mf - mf.mean(dim=0, keepdim=True)
                v2_t = mc.square().mean(dim=0)
                k_t = torch.where(
                    v2_t >= 1e-10,
                    mc.square().square().mean(dim=0) / v2_t.square().clamp_min(1e-24) - 3.0,
                    torch.full_like(v2_t, -1e9),
                )
                kv_pair = (k_t.cpu().numpy(), v2_t.cpu().numpy())
                layer_kurt_cache[key_k] = kv_pair
            kurt_arr, v2_arr = kv_pair
            col = _unit_col(l, sub, unm)
            if col is None or col >= kurt_arr.size or v2_arr[col] < 1e-10:
                continue
            kurt = float(kurt_arr[col])
            if kurt < 8.0:
                continue
            sharp_sc = sc * math.log1p(kurt)
            sharp_hotspots.append(
                Hotspot(
                    layer=l,
                    sublayer=sub,
                    units=[unm],
                    relp_score=sharp_sc,
                    parents=list(top_p),
                    q_parents=[],
                    k_parents=[],
                    bank_dof=_units_dof(ckpt.remainder, [unm]),
                    note=f"L{l} {sub} sharp({unm}, kurt={kurt:.0f}, parents={','.join(top_p)})",
                )
            )
            seen_single.add((unm,))
        sharp_hotspots.sort(key=lambda h: -h.relp_score)

    hotspots.sort(key=lambda h: -h.relp_score)
    if sharp_hotspots:
        n_sharp = min(len(sharp_hotspots), max(1, pcfg.max_hotspots // 2))
        n_relp = pcfg.max_hotspots - n_sharp
        out_hs: list[Hotspot] = []
        seen_u: set[tuple[str, ...]] = set()
        for h in sharp_hotspots[:n_sharp] + hotspots:
            ku = tuple(h.units)
            if ku in seen_u:
                continue
            seen_u.add(ku)
            out_hs.append(h)
            if len(out_hs) >= pcfg.max_hotspots:
                break
        return out_hs, edges
    return hotspots[: pcfg.max_hotspots], edges


def _enumerate_bounded_candidates(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    env: dict[str, Any],
    x_tr_np: np.ndarray,
    delta_tr: np.ndarray,
    *,
    hyb_run: interp.Run | None = None,
    act_tr_k: np.ndarray | None = None,
    W_k: np.ndarray | None = None,
    max_discrete_table: int = 64,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[tuple[Any, str]]:
    """Enumerate a tiny, non-combinatorial depth-1/2 `shrdlu` grammar over `hotspot`'s 1–3 RelP parents."""
    use_str = bool(ckpt.tokenizer and decode_token is not None)
    _tlit = lambda tid: ledger_mod._tok_lit(tid, use_str=use_str, decode_token=decode_token, encode_token=encode_token)
    parents = [p for p in hotspot.parents if p in env]
    if not parents:
        base_inp = "in" if ckpt.orig.vocab is not None else "x"
        if base_inp in env:
            parents = [base_inp]
    if not parents:
        return []

    cands: list[tuple[Any, str]] = []
    seen_keys: set[str] = set()

    def _add(ex: Any, def_head: str = "define") -> None:
        k = shrdlu.format_expr(ex, width=10_000)
        if k not in seen_keys:
            seen_keys.add(k)
            cands.append((ex, def_head))

    # Dominant 1D activity profile of `delta_tr = A_tr @ W_k` via rank-k `[k, k]` Gram eigendecomp
    # (0 ms for k=1, ~0.05 ms for k<=12 vs 7.4 ms for full 384x384 eigh — 100% mathematically exact!)
    B_tr, Tq, d = delta_tr.shape
    if act_tr_k is not None and W_k is not None and 1 <= W_k.shape[0] <= d:
        k_u = int(W_k.shape[0])
        A_flat = act_tr_k.reshape(-1, k_u).astype(np.float64)
        A_c = A_flat - A_flat.mean(axis=0, keepdims=True)
        if k_u == 1:
            w_norm = float(np.linalg.norm(W_k[0]))
            pc1 = (A_c[:, 0] * w_norm).reshape(B_tr, Tq)
        else:
            G_w = W_k @ W_k.T
            lam_w, Q_w = np.linalg.eigh(0.5 * (G_w + G_w.T))
            lam_w = np.maximum(lam_w, 0.0)
            R_w = np.sqrt(lam_w)[:, None] * Q_w.T  # [k, k], R_w.T @ R_w == W_k @ W_k.T
            G_a = A_c.T @ A_c
            M_k = R_w @ G_a @ R_w.T
            _, z_vecs = np.linalg.eigh(0.5 * (M_k + M_k.T))
            pc1 = (A_c @ (R_w.T @ z_vecs[:, -1])).reshape(B_tr, Tq)
    else:
        flat_d = delta_tr.reshape(-1, d).astype(np.float64)
        flat_c = flat_d - flat_d.mean(axis=0, keepdims=True)
        _, eigvecs = np.linalg.eigh(flat_c.T @ flat_c)
        pc1 = (flat_c @ eigvecs[:, -1]).reshape(B_tr, Tq)

    ly = ckpt.orig.layers[hotspot.layer]
    is_bgdn_attn = hotspot.sublayer == "attn" and ly.mixer == "bgdn"
    is_btga_attn = hotspot.sublayer == "attn" and ly.mixer == "btga"
    can_scan = ckpt.orig.arch != "btga"
    can_prev = ckpt.orig.arch != "btga" or bool(ckpt.orig.pos_embed)
    can_attend = ckpt.orig.arch != "bgdn"
    can_cur_pos = ckpt.orig.arch == "hybrid" or bool(ckpt.orig.pos_embed)
    is_large_vocab = ckpt.orig.vocab is not None and ckpt.orig.vocab > max_discrete_table

    # Read actual median bGDN decay `alpha` for this hotspot's head when available (mechanistic prior!)
    bgdn_decays: list[float | int] = [0.7, 0.9, 1]
    if is_bgdn_attn and hyb_run is not None and "alpha" in hyb_run.layers[hotspot.layer]:
        heads_h = sorted({
            int(u.split()[2].split(".")[0])
            for u in hotspot.units
            if len(u.split()) == 3 and u.split()[1] == "OV" and "." in u.split()[2]
        })
        if heads_h:
            a_vals = hyb_run.layers[hotspot.layer]["alpha"][:B_tr, :, heads_h].detach().float().cpu().numpy()
            a_med = float(np.median(a_vals))
            if 0.15 <= a_med <= 0.999:
                dec_m = 1 if a_med >= 0.985 else round(a_med, 3)
                if dec_m not in bgdn_decays:
                    bgdn_decays.insert(0, dec_m)

    found_tok_preds: list[Any] = []

    # 1. Unary & 1D threshold/predicate forms over each RelP parent (strictly v4 forms!)
    for p in parents[:3]:
        sv = env[p]
        if not isinstance(sv, shrdlu.StreamVal) or sv.data.ndim != 2:
            continue
        is_large_int = (
            sv.kind == "int"
            and ((sv.domain is not None and sv.domain > max_discrete_table) or (p == "in" and is_large_vocab))
        )
        # Never emit bare large-vocab `in` (would require dense embed(d) bridge -> overfitting!)
        if not is_large_int:
            _add(p, "define")
        if sv.kind == "bool":
            _add(["not", p], "define")
        if is_bgdn_attn and can_scan:
            if not is_large_int and can_prev:
                for lag in (1, 2):
                    if lag < int(x_tr_np.shape[1]):
                        _add(["prev", p, lag], "define")
            if sv.kind == "bool":
                _add(["since", p], "define")
                for dec_v in bgdn_decays[:3]:
                    if dec_v == 1:
                        _add(["scan", 1, ["if", p, 1, 0]], "define")
                    else:
                        _add(["scan~", dec_v, ["if", p, 1.0, 0.0]], "define")
            elif sv.kind == "real":
                for dec_v in bgdn_decays[:3]:
                    if dec_v == 1:
                        _add(["scan", 1, p], "define")
                    else:
                        _add(["scan~", dec_v, p], "define")
        if sv.kind == "int" and Tq == x_tr_np.shape[1]:
            p_np = sv.data[:B_tr].detach().cpu().numpy()
            if sv.domain is not None and sv.domain <= 32:
                # Top-firing discrete classes strictly from train pc1!
                top_pos = lifters_mod._top_firing_tokens(pc1, p_np.astype(np.int64), max_tokens=4)
                top_neg = lifters_mod._top_firing_tokens(-pc1, p_np.astype(np.int64), max_tokens=4)
                for ts in (top_pos, top_neg):
                    if ts:
                        eq_ex: Any = ["=", p, ts[0]]
                        _add(eq_ex, "define")
                        if len(ts) >= 2:
                            set_ex: Any = ["in?", p, ["vec", *ts[:4]]]
                            _add(set_ex, "define")
                        if can_scan and is_bgdn_attn:
                            _add(["since", eq_ex], "define")
                            _add(["latch", eq_ex, p, "'none"], "define")
                if sv.domain <= 16:
                    for cut in (1, 2, sv.domain // 2):
                        if 0 < cut < sv.domain:
                            _add(["<", p, cut], "define")
            elif p == "in":
                top_pos = lifters_mod._top_firing_tokens(pc1, x_tr_np.astype(np.int64), max_tokens=6)
                top_neg = lifters_mod._top_firing_tokens(-pc1, x_tr_np.astype(np.int64), max_tokens=6)
                # Sparse monosemantic neurons can fire on ~1–2% of tokens; check `q_hi=0.985` if `0.96` was empty!
                if not top_pos:
                    top_pos = lifters_mod._top_firing_tokens(pc1, x_tr_np.astype(np.int64), max_tokens=6, q_hi=0.985)
                if not top_neg:
                    top_neg = lifters_mod._top_firing_tokens(-pc1, x_tr_np.astype(np.int64), max_tokens=6, q_hi=0.985)
                for ts in (top_pos, top_neg):
                    if not ts:
                        continue
                    p1_eq: Any = ["=", "in", _tlit(ts[0])]
                    _add(p1_eq, "define")
                    found_tok_preds.append(p1_eq)
                    if len(ts) >= 2:
                        p_set: Any = ["in?", "in", ["vec", *(_tlit(t) for t in ts[:6])]]
                        _add(p_set, "define")
                        found_tok_preds.append(p_set)
                    # LM-native bGDN decaying topic/state directly over token predicates!
                    if can_scan and (is_bgdn_attn or ckpt.orig.arch in ("hybrid", "bgdn")):
                        pred_b = ["in?", "in", ["vec", *(_tlit(t) for t in ts[:5])]] if len(ts) >= 2 else p1_eq
                        _add(["since", pred_b], "define")
                        for dec_v in bgdn_decays[:3]:
                            if dec_v == 1:
                                _add(["scan", 1, ["if", pred_b, 1, 0]], "define")
                            else:
                                _add(["scan~", dec_v, ["if", pred_b, 1.0, 0.0]], "define")
                # Lag-1 / lag-2 shifted token predicates & conjunctive bigrams via v4 `(prev in lag)`!
                if can_prev and ckpt.orig.arch in ("hybrid", "bgdn") and Tq >= 3:
                    for lag in (1, 2):
                        x_lag = lifters_mod._lag_arr(x_tr_np, lag)
                        lag_pos = lifters_mod._top_firing_tokens(pc1, x_lag, max_tokens=4)
                        lag_neg = lifters_mod._top_firing_tokens(-pc1, x_lag, max_tokens=4)
                        if not lag_pos:
                            lag_pos = lifters_mod._top_firing_tokens(pc1, x_lag, max_tokens=4, q_hi=0.985)
                        if not lag_neg:
                            lag_neg = lifters_mod._top_firing_tokens(-pc1, x_lag, max_tokens=4, q_hi=0.985)
                        for lts, cts in ((lag_pos, top_pos), (lag_neg, top_neg)):
                            if not lts:
                                continue
                            prev_in = ["prev", "in", lag]
                            lp_ex: Any = (
                                ["=", prev_in, _tlit(lts[0])]
                                if len(lts) == 1
                                else ["in?", prev_in, ["vec", *(_tlit(t) for t in lts[:4])]]
                            )
                            _add(lp_ex, "define")
                            if cts:
                                cp_ex: Any = (
                                    ["=", "in", _tlit(cts[0])]
                                    if len(cts) == 1
                                    else ["in?", "in", ["vec", *(_tlit(t) for t in cts[:4])]]
                                )
                                _add(["and", lp_ex, cp_ex], "define")
        elif sv.kind == "real":
            _add(["abs", p], "define")
            _add(["*", p, p], "define")
            _add([">", p, 0.0], "define")

    # 1b. Multi-hop compositional predicates over committed reps (including train-correlated reps!)
    if ckpt.circuits:
        rep_parents = [p for p in parents if p in env and p not in ("in", "out", "x", "pos")]
        if not rep_parents:
            pc1_flat = pc1.reshape(-1)
            pc1_std = float(np.std(pc1_flat)) + 1e-12
            corr_reps: list[tuple[float, str]] = []
            for c_prev in ckpt.circuits:
                rsv_p = env.get(c_prev.name)
                if not isinstance(rsv_p, shrdlu.StreamVal) or rsv_p.data.ndim != 2 or rsv_p.kind not in ("bool", "real"):
                    continue
                rv = rsv_p.data[:B_tr].detach().float().cpu().numpy().reshape(-1).astype(np.float64)
                if rv.size != pc1_flat.size:
                    continue
                rv_std = float(np.std(rv))
                if rv_std < 1e-8:
                    continue
                cc = abs(float(np.mean((pc1_flat - pc1_flat.mean()) * (rv - rv.mean())) / (pc1_std * rv_std)))
                if cc >= 0.25:
                    corr_reps.append((cc, c_prev.name))
            corr_reps.sort(key=lambda z: -z[0])
            rep_parents = [nm_r for _, nm_r in corr_reps[:2]]
        for rp in rep_parents[:2]:
            rsv = env[rp]
            rp_bool: Any = rp if rsv.kind == "bool" else [">", rp, 0.5]
            _add(rp, "define")
            if can_scan and (is_bgdn_attn or ckpt.orig.arch in ("hybrid", "bgdn")):
                _add(["since", rp_bool], "define")
                for dec_v in bgdn_decays[:2]:
                    if dec_v != 1:
                        _add(["scan~", dec_v, ["if", rp_bool, 1.0, 0.0]], "define")
            for tp in found_tok_preds[:2]:
                _add(["and", rp_bool, tp], "define")
                _add(["and", ["not", rp_bool], tp], "define")

    # 2. Binary depth-2 compositions over pairs of RelP parents (strictly v4 forms!)
    if len(parents) >= 2:
        for i in range(min(3, len(parents))):
            for j in range(i + 1, min(3, len(parents))):
                p1, p2 = parents[i], parents[j]
                s1, s2 = env[p1], env[p2]
                if not (isinstance(s1, shrdlu.StreamVal) and isinstance(s2, shrdlu.StreamVal)):
                    continue
                if s1.data.ndim != 2 or s2.data.ndim != 2:
                    continue
                if s1.kind == "bool" and s2.kind == "bool":
                    for op in ("and", "or", "<>"):
                        _add([op, p1, p2], "define")
                elif s1.kind == "real" and s2.kind == "real":
                    for op in ("+", "-", "*", "min", "max"):
                        _add([op, p1, p2], "define")
                    _add(["<", p1, p2], "define")
                elif s1.kind == "bool" and s2.kind == "real":
                    _add(["if", p1, p2, 0.0], "define")
                elif s2.kind == "bool" and s1.kind == "real":
                    _add(["if", p2, p1, 0.0], "define")
                elif s1.kind == "int" and s2.kind == "int":
                    _add(["=", p1, p2], "define")
                    _add(["<", p1, p2], "define")

    # 3. Split-Q/K `attend` / `attend~` / `lookup-last` forms for `bTGA` attention hotspots (strictly v4!)
    if is_btga_attn and can_attend:
        q_ps = [p for p in (hotspot.q_parents or parents[:1]) if p in env]
        k_ps = [p for p in (hotspot.k_parents or parents[:1]) if p in env]
        v_p = parents[0]
        v_sv = env.get(v_p)
        v_is_large = (
            isinstance(v_sv, shrdlu.StreamVal)
            and v_sv.kind == "int"
            and ((v_sv.domain or 0) > max_discrete_table or (v_p == "in" and is_large_vocab))
        )
        v_is_scalar = (
            isinstance(v_sv, shrdlu.StreamVal)
            and v_sv.data.ndim == 2
            and v_sv.kind in ("bool", "real", "int")
        )
        v_default: Any = (
            False
            if (isinstance(v_sv, shrdlu.StreamVal) and v_sv.kind == "bool")
            else (0.0 if (isinstance(v_sv, shrdlu.StreamVal) and v_sv.kind == "real") else "'none")
        )
        for qp in q_ps[:2]:
            for kp in k_ps[:2]:
                sq, sk = env[qp], env[kp]
                if not (isinstance(sq, shrdlu.StreamVal) and isinstance(sk, shrdlu.StreamVal)):
                    continue
                if sq.data.ndim != 2 or sk.data.ndim != 2:
                    continue
                if sq.kind == "bool" and sk.kind == "bool":
                    use_unit_val = v_is_large or not v_is_scalar
                    v_real_j: Any = 1.0 if use_unit_val else ["real", ["at", "j", v_p]]
                    v_hard_j: Any = 1 if use_unit_val else ["at", "j", v_p]
                    v_hard_def: Any = 0 if use_unit_val else v_default
                    _add(
                        ["attend~", ["j"], ["if", ["and", qp, ["at", "j", kp]], 1.0, 0.0], v_real_j],
                        "define",
                    )
                    _add(
                        ["attend", ["j"], ["if", ["and", qp, ["at", "j", kp]], 0, float("-inf")], v_hard_j, v_hard_def],
                        "define",
                    )
                elif sq.kind == "int" and sk.kind == "int" and not v_is_large and v_is_scalar:
                    _add(
                        ["attend", ["j"], ["if", ["=", qp, ["at", "j", kp]], 0, float("-inf")], ["at", "j", v_p], v_default],
                        "define",
                    )
                    _add(
                        ["attend~", ["j"], ["if", ["=", qp, ["at", "j", kp]], 1.0, 0.0], ["real", ["at", "j", v_p]]],
                        "define",
                    )
                    if can_cur_pos:
                        _add(["lookup-last", kp, v_p, qp, v_default], "define")
        if not v_is_large and v_is_scalar:
            _add(["mean", v_p], "define")
        elif is_large_vocab and len(found_tok_preds) >= 1:
            # Binary split-Q/K presence attend over discovered token predicate (1D scalar output -> 1xd bridge!)
            for tp in found_tok_preds[:2]:
                _add(
                    ["attend~", ["j"], ["if", ["and", tp, ["at", "j", tp]], 1.0, 0.0], ["if", ["at", "j", tp], 1.0, 0.0]],
                    "define",
                )
                _add(["exists?", tp], "define")
                _add(["frac", tp], "define")

    return cands


def bounded_circuit_search(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run: interp.Run | None = None,
    base_ev: shrdlu.EvalResult | None = None,
    prepared_rem: interp.PreparedListing | None = None,
    prepared_orig: interp.PreparedListing | None = None,
    orig_logits_val: torch.Tensor | None = None,
    orig_lse_val: torch.Tensor | None = None,
    orig_ent_val: torch.Tensor | None = None,
    orig_expw_val: torch.Tensor | None = None,
    hyb_lse_val: torch.Tensor | None = None,
    hyb_ent_val: torch.Tensor | None = None,
    hyb_expw_val: torch.Tensor | None = None,
    cur_cum_kl: float | None = None,
    cur_cum_tail_kl: float | None = None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
    site_metric: tuple[np.ndarray, np.ndarray] | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    _out_metrics: dict[str, Any] | None = None,
) -> PeeledCircuit | None:
    """Tier-2 bounded, circuit-aware search over ONE isolated RelP hotspot and its 1–3 RelP parents.

    Enforces ALL THREE strict guardrails:
      1. `expr_dof < hotspot.bank_dof`
      2. Held-out subspace R^2 & local causal patch beating a joint-permuted control in `U_B`
      3. Cumulative fidelity check of the updated hybrid checkpoint against `ckpt.orig`!
    """
    if hotspot.bank_dof <= 2:
        return None
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    if B < 2:
        raise ValueError(f"bounded_circuit_search requires B >= 2 for held-out train/val split, got B={B}")
    vs = B // 2
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    rng = np.random.default_rng(pcfg.seed + hotspot.layer * 31 + len(ckpt.circuits))
    use_hidden_kl = ckpt.orig.out >= 4096

    # Run (or reuse cached) hybrid checkpoint on `x` to get exact bank write `Δ_B = A @ W`
    if hyb_run is None:
        hyb_run = ckpt.run_hybrid(
            x, device=dev, dtype=dt, logits_only=False, return_hidden=use_hidden_kl,
            cache_layers={hotspot.layer},
            prepared_rem=prepared_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
    act_all_k, W_k = _bank_act_and_W_from_run(ckpt.remainder, hyb_run, hotspot.units, hotspot.layer, hotspot.sublayer)
    d = ckpt.remainder.d
    delta_all = act_all_k @ W_k if W_k.shape[0] > 0 else np.zeros((act_all_k.shape[0], act_all_k.shape[1], d), dtype=np.float64)
    Tq = delta_all.shape[1]
    delta_tr = delta_all[:vs]
    delta_va = delta_all[vs:]
    if float(np.var(delta_tr)) < 1e-10:
        return None

    # Evaluate (or reuse cached) existing committed symbolic program on `x` to obtain parent StreamVals
    x_cpu = x.detach().cpu()
    if base_ev is None:
        base_env = ckpt._get_cached_env(x, encode_token=encode_token)
    else:
        base_env = base_ev.env
    cands = _enumerate_bounded_candidates(
        ckpt, hotspot, base_env, x_cpu[:vs].numpy(), delta_tr,
        hyb_run=hyb_run, act_tr_k=act_all_k[:vs], W_k=W_k,
        max_discrete_table=pcfg.max_discrete_table,
        decode_token=decode_token, encode_token=encode_token,
    )
    if not cands:
        return None

    # Score candidates strictly inside TRAIN split `[:vs]` ONLY using sliced `base_env` (O(1) per cand!),
    # banning dense `embed(d)` / high-`F` bridges so overfitting can never rank #1!
    env_tr = shrdlu.slice_env(base_env, 0, vs)
    x_tr_cpu = x_cpu[:vs]
    Y_tr = delta_tr.reshape(-1, d)
    Y_va = delta_va.reshape(-1, d)
    N_tr = Y_tr.shape[0]
    dev_cut = max(1, N_tr // 2)
    f_cap = min(pcfg.max_bridge_features, max(2, N_tr // 16))
    scored: list[tuple[float, int, Any, str, np.ndarray, np.ndarray, np.ndarray, str, int | None]] = []

    for ex, def_head in cands:
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= hotspot.bank_dof:
            continue
        sv_tr = ledger_mod._eval_expr_on_env(
            ckpt.orig, ex, x_tr_cpu, [],
            tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_tr,
        )
        if sv_tr is None:
            continue
        feats_tr, f_kind, f_dom = _stream_to_features(sv_tr, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex)
        # Ban dense `embed(d)` bridges and overly wide bridges in Tier-2 search (Failure-Mode-1 guard!)
        if f_kind == "embed" or feats_tr.shape[-1] > f_cap:
            continue
        if Tq == 1 and feats_tr.shape[1] > 1:
            feats_tr = feats_tr[:, -1:]
        X_tr = feats_tr.reshape(-1, feats_tr.shape[-1])
        if float(np.var(X_tr)) < 1e-10:
            continue
        # Rank strictly by internal dev R^2 inside `[:vs]` (zero peeking at `[vs:]`!)
        search_r2_floor = _effective_search_r2(pcfg)
        W_dev, b_dev = _fit_bridge(X_tr[:dev_cut], Y_tr[:dev_cut], site_metric=site_metric)
        r2_dev = ledger_mod._r2_multi(Y_tr[dev_cut:], X_tr[dev_cut:] @ W_dev.astype(np.float64) + b_dev.astype(np.float64))
        if r2_dev >= search_r2_floor * 0.75:
            W_br, b_br = _fit_bridge(X_tr, Y_tr, site_metric=site_metric)
            scored.append((r2_dev, -e_dof, ex, def_head, X_tr, W_br, b_br, f_kind, f_dom))

    if not scored:
        return None
    scored.sort(key=lambda z: (-z[0], -z[1]))

    prep_rem_eff = prepared_rem
    if use_hidden_kl and prep_rem_eff is None:
        prep_rem_eff = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    W_U_dt = prep_rem_eff.reads if (use_hidden_kl and prep_rem_eff is not None) else None

    hyb_out_val = hyb_run.logits[vs:]
    if use_hidden_kl:
        assert W_U_dt is not None
        if orig_ent_val is None or orig_expw_val is None:
            if orig_logits_val is not None:
                orig_ent_val, orig_expw_val = rslens_kl.precompute_hidden_kl_ref(orig_logits_val, W_U_dt)
            else:
                prep_o = prepared_orig if prepared_orig is not None else interp.prepare_listing(ckpt.orig, dev, dt, logits_only=True)
                orig_hid_v = _interpret_logits_chunked(
                    ckpt.orig, x[vs:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                    prepared=prep_o, return_hidden=True,
                )
                orig_ent_val, orig_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                    orig_hid_v, prep_o.reads, cand_reads=W_U_dt,
                )
        if hyb_ent_val is None or hyb_expw_val is None:
            if int(hyb_out_val.shape[-1]) == d:
                hyb_ent_val, hyb_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(hyb_out_val, W_U_dt)
            else:
                hyb_ent_val, hyb_expw_val = rslens_kl.precompute_hidden_kl_ref(hyb_out_val, W_U_dt)
        if cur_cum_kl is None:
            if int(hyb_out_val.shape[-1]) == d:
                cur_cum_kl, cur_tkl_tmp = _kl_tail_hidden(orig_ent_val, orig_expw_val, hyb_out_val, W_U_dt, pm_val)
                if cur_cum_tail_kl is None:
                    cur_cum_tail_kl = cur_tkl_tmp
            else:
                assert orig_logits_val is not None
                cur_cum_kl, cur_tkl_tmp = _kl_tail(orig_logits_val, hyb_out_val, pm_val)
                if cur_cum_tail_kl is None:
                    cur_cum_tail_kl = cur_tkl_tmp
    else:
        if orig_logits_val is None:
            orig_logits_val = _interpret_logits_chunked(
                ckpt.orig, x[vs:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt, prepared=prepared_orig,
            )
        if orig_lse_val is None:
            orig_lse_val = _precompute_lse(orig_logits_val)
        if hyb_lse_val is None:
            hyb_lse_val = _precompute_lse(hyb_out_val)
        if cur_cum_kl is None:
            cur_cum_kl, cur_tkl_tmp = _kl_tail(
                orig_logits_val, hyb_out_val, pm_val, base_lse=orig_lse_val,
            )
            if cur_cum_tail_kl is None:
                cur_cum_tail_kl = cur_tkl_tmp
    hyb_logits_val = hyb_out_val

    env_va = shrdlu.slice_env(base_env, vs, B)
    x_va_cpu = x_cpu[vs:]
    val_segs = base_val_segments if base_val_segments is not None else [(0, B - vs, hyb_run, vs, B)]
    used_names = {c.name for c in ckpt.circuits} | {"in", "out", "x", "pos", "n", "lg", "draft", "top"}

    # Evaluate & verify ONLY surviving top-3 train candidates on HELD-OUT `[vs:]`!
    for _, neg_dof, ex, def_head, X_tr, W_br, b_br, f_kind, f_dom in scored[:3]:
        e_dof = -neg_dof
        sv_va = ledger_mod._eval_expr_on_env(
            ckpt.orig, ex, x_va_cpu, [],
            tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_va,
        )
        if sv_va is None:
            continue
        feats_va, _, _ = _stream_to_features(sv_va, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex)
        if Tq == 1 and feats_va.shape[1] > 1:
            feats_va = feats_va[:, -1:]
        if feats_va.shape[-1] != W_br.shape[0]:
            continue
        X_va = feats_va.reshape(-1, feats_va.shape[-1])
        Y_va_hat = X_va @ W_br.astype(np.float64) + b_br.astype(np.float64)
        r2_va = ledger_mod._r2_multi(Y_va, Y_va_hat)
        if r2_va < _effective_search_r2(pcfg):
            continue

        # Freedom-matched joint-permuted control in U_B
        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        Wp, bp = _fit_bridge(X_tr[perm_tr], Y_tr, site_metric=site_metric)
        Yp_va = (X_va[perm_va] @ Wp.astype(np.float64) + bp.astype(np.float64)).reshape(B - vs, Tq, d)

        # Zero `hotspot.units` via fast GPU-resident rank-k delta skip (zero deepcopy!)
        ab_zero = _zero_ablate_map(ckpt.remainder, hotspot.units, T, dev, dt)
        k_h = (hotspot.layer, hotspot.sublayer)
        yh_t = torch.as_tensor(Y_va_hat.reshape(B - vs, Tq, d), device=dev, dtype=dt)
        yp_t = torch.as_tensor(Yp_va, device=dev, dtype=dt)

        out_cand = ckpt.run_hybrid(
            x[vs:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prep_rem_eff, ablate=ab_zero, extra_inject={k_h: yh_t},
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=val_segs,
        ).logits
        out_ctrl = ckpt.run_hybrid(
            x[vs:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prep_rem_eff, ablate=ab_zero, extra_inject={k_h: yp_t},
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=val_segs,
        ).logits

        cum_r2: float | None = None
        if use_hidden_kl:
            assert W_U_dt is not None and hyb_ent_val is not None and hyb_expw_val is not None
            assert orig_ent_val is not None and orig_expw_val is not None
            lse_cand = _compute_cand_lse_hidden(out_cand, W_U_dt)
            local_kl, _ = _kl_tail_hidden(
                hyb_ent_val, hyb_expw_val, out_cand, W_U_dt, pm_val, cand_lse=lse_cand,
            )
            ctrl_kl, _ = _kl_tail_hidden(
                hyb_ent_val, hyb_expw_val, out_ctrl, W_U_dt, pm_val,
            )
            cum_kl, cum_tail_kl = _kl_tail_hidden(
                orig_ent_val, orig_expw_val, out_cand, W_U_dt, pm_val, cand_lse=lse_cand,
            )
        else:
            assert orig_logits_val is not None
            local_kl, _ = _kl_tail(
                hyb_logits_val, out_cand, pm_val, base_lse=hyb_lse_val,
            )
            ctrl_kl, _ = _kl_tail(
                hyb_logits_val, out_ctrl, pm_val, base_lse=hyb_lse_val,
            )
            if ckpt.orig.out == 1:
                cum_r2 = _scalar_r2(orig_logits_val, out_cand, pm_val)
                cum_kl = max(0.0, 1.0 - cum_r2)
                cum_tail_kl = cum_kl
            else:
                cum_kl, cum_tail_kl = _kl_tail(
                    orig_logits_val, out_cand, pm_val, base_lse=orig_lse_val,
                )

        pcfg_eff, _ = _resolve_kl_budget_from_entropy(
            pcfg, ckpt.orig,
            orig_ent_val=orig_ent_val, orig_logits_val=orig_logits_val,
            orig_lse_val=orig_lse_val, pos_mask_val=pm_val,
        )
        ctrl_mult = 1.0 / max(0.10, 1.0 - min(0.85, 2.0 * max(0.0, float(pcfg_eff.min_explained))))
        beats_ctrl = ctrl_kl > local_kl * ctrl_mult + 1e-4
        if ckpt.orig.out == 1:
            assert cum_r2 is not None
            cum_ok = cum_r2 >= pcfg_eff.min_cum_r2
        else:
            eff_tail_cap = _effective_tail_cap(_effective_max_cum_tail_kl(pcfg_eff), cur_cum_tail_kl)
            eff_step = _effective_max_step_kl_inc(pcfg_eff)
            rd_cap_u = _effective_rd_cap_per_unit(pcfg_eff, ckpt.live_after_simplify_units)
            rd_eps = 5e-5 if out_cand.dtype in (torch.bfloat16, torch.float16) else 1e-5
            step_cap = (
                eff_step
                if rd_cap_u is None
                else min(eff_step, max(rd_eps, rd_cap_u * float(max(1, len(hotspot.units)))))
            )
            cum_ok = (
                cum_kl <= pcfg_eff.max_cum_kl
                and cum_tail_kl <= eff_tail_cap
                and (cum_kl - cur_cum_kl) <= step_cap + 1e-12
            )
        if beats_ctrl and cum_ok:
            nm = lifters_mod._slug_name("peel", [], decode_token, used_names)
            br = SiteBridge(layer=hotspot.layer, sublayer=hotspot.sublayer, feat_kind=f_kind, domain=f_dom, W=W_br, b=b_br)
            if _out_metrics is not None:
                _out_metrics["cum_kl"] = cum_kl
                _out_metrics["cum_tail_kl"] = cum_tail_kl
                if cum_r2 is not None:
                    _out_metrics["cum_r2"] = cum_r2
                _out_metrics["sv_va"] = sv_va
            return PeeledCircuit(
                name=nm, kind="search-circuit", expr=ex, def_head="define",
                units=list(hotspot.units), bridges=[br],
                bank_dof=hotspot.bank_dof, expr_dof=e_dof,
                round_added=ckpt.round_idx + 1, source="search",
                local_kl=round(local_kl, 5), ctrl_kl=round(ctrl_kl, 5),
                subspace_r2=round(r2_va, 4),
                gloss=f"circuit-search({hotspot.note}, R2={r2_va:.2f})",
            )

    return None
