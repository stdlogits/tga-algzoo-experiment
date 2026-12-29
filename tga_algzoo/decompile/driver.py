"""Unified circuit-centric iterative decompiler driver (`M = P_sym + M_rem`).

Runs the exact same frontier discovery -> physics derivation -> verification -> peeling loop
at both tiny algorithmic scale (one-shot `decompile()`) and 300M LM scale (multi-round /
multi-session `peel_step()`, `peel_loop()`, `peel_with_probes()`, `peel_active_discover()`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from rslens import kl as rslens_kl

from .. import shrdlu
from ..analysis import lens as rs_lens_mod
from ..analysis import stream_mine, unit_graph
from ..etaoin import asm, interp
from ..etaoin.simplify import simplify as simplify_listing
from ..runtime import resolve_eval_device_dtype
from ..shrdlu import opt as shrdlu_opt
from .discover import build_downstream_metric, discover_frontier_circuits
from .lift_bgdn import lift_bgdn_candidate
from .lift_btga import lift_btga_candidate
from .lift_local import extract_final_readout, lift_local_candidate
from .state import DecompileState, kl_and_tail, live_writer_units
from .types import (
    CircuitCandidate,
    DecompileConfig,
    DecompileResult,
    LiftProposal,
    hole_expr,
    make_program,
    prune_dead_bindings,
    tensor_to_np,
)
from .verify import _compute_cand_site_deltas, verify_and_build_circuit


def _sync_state_batch(
    state: DecompileState,
    x: torch.Tensor,
    dev: torch.device,
    dt: torch.dtype,
    *,
    base_run: interp.Run | None = None,
) -> interp.Run:
    """Ensure `state` has Layer-0 input ledger and evaluated committed streams for batch `x`."""
    B, T = int(x.shape[0]), int(x.shape[1])
    if base_run is None or state._ledger_x_key != state._batch_key(x) or not state.ledger:
        base_run = state.init_input_ledger(x, dev, dt)
    if state.circuits:
        from .types import Stream, features_from_sym, normalize_kind
        for cc in state.circuits:
            sv = state.ledger_env.get(cc.name)
            if sv is None or int(sv.data.shape[0]) != B or int(sv.data.shape[1]) != T:
                sv = state.eval_stream_for_batch(cc.expr, x)
            if sv is not None:
                state.ledger_env[cc.name] = sv
                sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
                isn_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
                if cc.name in state.ledger and state.ledger[cc.name].sym.shape[:2] == (B, T):
                    state.ledger[cc.name].sym = sym_np
                    state.ledger[cc.name].is_none = isn_np
                else:
                    # Reconstruct total bridge delta across ALL bridges (handles joint attn+mlp circuits too!)
                    delta = np.zeros((B, T, state.orig.d), dtype=np.float32)
                    eff_kind = normalize_kind(cc.kind or sv.kind)
                    for br in cc.bridges:
                        fmode = br.feat_kind if br.feat_kind in ("scalar", "onehot", "embed", "clock", "curve") else "auto"
                        emb_tab = state.orig.embed if (fmode == "embed" and state.orig.embed is not None) else None
                        feats, _, _ = features_from_sym(
                            sym_np, eff_kind, br.domain if br.domain is not None else sv.domain,
                            isn_np, max_one_hot=max(64, int(br.W.shape[0])),
                            max_features=max(64, int(br.W.shape[0])),
                            feat_mode=fmode, embed_table=emb_tab,
                            is_pos=cc.is_pos, force_has_none=br.has_none,
                        )
                        F_w = int(br.W.shape[0])
                        if feats.shape[-1] < F_w:
                            pad = np.zeros((*feats.shape[:-1], F_w - feats.shape[-1]), dtype=np.float64)
                            feats = np.concatenate([feats, pad], axis=-1)
                        elif feats.shape[-1] > F_w:
                            feats = feats[..., :F_w]
                        d_br = (feats @ br.W.astype(np.float64) + br.b.astype(np.float64)).astype(np.float32)
                        if d_br.shape[:2] == (B, T):
                            delta = delta + d_br
                        elif d_br.shape[1] == 1:
                            delta[:, -1:] = delta[:, -1:] + d_br
                    state.ledger[cc.name] = Stream(
                        name=cc.name,
                        kind=eff_kind,
                        expr=cc.expr,
                        delta=delta,
                        sym=sym_np,
                        domain=cc.domain,
                        is_none=isn_np,
                        is_pos=cc.is_pos,
                        is_pos_clock=cc.is_pos_clock,
                        layer=cc.layer,
                        sublayer=cc.sublayer,
                        bank=cc.bank,
                        units=list(cc.units),
                        notes=cc.notes,
                    )
    return base_run


def _propose_for_candidate(
    state: DecompileState,
    hyb_run: interp.Run,
    cand: CircuitCandidate,
    x_tr: torch.Tensor,
    M_sqrt: np.ndarray,
    cfg: DecompileConfig,
) -> list[LiftProposal]:
    """Dispatch a frontier candidate to its physics lifter (no search menus)."""
    if cand.sublayer in ("router", "mlp") or cand.mixer == "mlp":
        return lift_local_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
    ly = state.remainder.layers[cand.layer]
    if cand.sublayer == "joint":
        props_m = (
            lift_bgdn_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
            if ly.mixer == "bgdn"
            else lift_btga_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
        )
        props_l = lift_local_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
        seen: set[str] = set()
        merged: list[LiftProposal] = []
        for p in (*props_m, *props_l):
            k = shrdlu.format_expr(p.expr, width=10_000) + f"|{p.feat_mode}"
            if k not in seen:
                seen.add(k)
                merged.append(p)
        return merged[:8]
    if ly.mixer == "bgdn":
        props = lift_bgdn_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
        # If bGDN has stateless/0-conv pointwise OV units that didn't produce a recurrence proposal,
        # also allow local response-geometry proposals over already-known streams.
        if not props and cand.ov_channels:
            props = lift_local_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
        return props
    # bTGA attention
    props = lift_btga_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
    if not props and cand.ov_channels:
        props = lift_local_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg=cfg)
    return props


def peel_step(
    state: DecompileState,
    x: torch.Tensor,
    *,
    config: DecompileConfig | None = None,
    base_run: interp.Run | None = None,
    ref_hidden_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    max_commits: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Run one unified frontier round: trace -> discover circuits -> derive -> verify -> peel.

    Returns a diagnostics dictionary with committed circuits, rejected candidates, edges traced,
    and updated remainder KL / hole fraction.
    """
    cfg = config or DecompileConfig()
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    rng = rng or np.random.default_rng(cfg.seed + state.round_idx * 997)
    B, T = int(x.shape[0]), int(x.shape[1])
    vfrac = float(np.clip(cfg.val_frac, 0.1, 0.9))
    vs = max(1, min(B - 1, int(round(B * (1.0 - vfrac))))) if B >= 2 else 1
    val_sl = slice(vs, B) if B >= 2 else slice(0, B)
    x_tr = x[:vs]
    x_val = x[val_sl]
    is_scalar = state.orig.out == 1
    use_hidden = state.orig.out >= 4096

    base_run = _sync_state_batch(state, x, dev, dt, base_run=base_run)

    if state.remainder_units == 0:
        return {
            "round": state.round_idx,
            "committed": [],
            "rejected": [],
            "edges_traced": 0,
            "edges": [],
            "remainder_units": 0,
            "hole_fraction": 0.0,
        }

    prep_orig, prep_rem = state.ensure_prepared(dev, dt)
    reads_ref: torch.Tensor | None = None
    if use_hidden:
        reads_ref = prep_orig.reads if prep_orig.reads is not None else torch.as_tensor(state.orig.reads, device=dev, dtype=dt)
    ref_out_val = base_run.logits[val_sl]
    if use_hidden and ref_hidden_stats is None and reads_ref is not None:
        ref_hidden_stats = rslens_kl.precompute_hidden_kl_ref_from_hidden(ref_out_val, reads_ref)
    pos_mask_val = pos_mask[val_sl] if (pos_mask is not None and pos_mask.shape[0] == B) else pos_mask

    # Apply dimensionless `kl_frac` dial (`max_cum_kl = kl_frac * H(p_orig)`) for BOTH standard & hidden-space LM!
    eff_cfg = cfg
    if cfg.kl_frac is not None and not is_scalar:
        h_orig = 0.0
        if use_hidden and ref_hidden_stats is not None:
            ent_t = ref_hidden_stats[0].float()
            if pos_mask_val is not None and pos_mask_val.shape == ent_t.shape:
                ent_t = ent_t[pos_mask_val.to(ent_t.device)]
            if ent_t.numel() > 0:
                h_orig = float(ent_t.mean().item())
        elif not use_hidden:
            p0 = torch.softmax(ref_out_val.float(), dim=-1)
            ent_t = -(p0 * torch.log(p0.clamp_min(1e-12))).sum(dim=-1)
            if pos_mask_val is not None and pos_mask_val.shape == ent_t.shape:
                ent_t = ent_t[pos_mask_val.to(ent_t.device)]
            if ent_t.numel() > 0:
                h_orig = float(ent_t.mean().item())
        if h_orig > 1e-6:
            import dataclasses
            eff_cfg = dataclasses.replace(cfg, max_cum_kl=max(1e-4, float(cfg.kl_frac) * h_orig))

    # Reuse round telemetry (`inj_all`, `hyb_run`, `relp_scores`, `ug_edges`, `rs_lenses`, `metric_cache`)
    # across unchanged deferred-retry rounds (eliminates ~48% wasted recomputations bit-exactly!).
    cache_key = (state._batch_key(x), len(state.circuits), layer_range, cfg.trace_edges, cfg.fit_rs_lens)
    rc = state._round_cache
    if rc is not None and rc.get("key") == cache_key:
        inj_all = rc["inj_all"]
        hyb_run = rc["hyb_run"]
        relp_scores = rc["relp_scores"]
        ug_edges = rc["ug_edges"]
        edges_traced = rc["edges_traced"]
        rs_lenses = rc["rs_lenses"]
        metric_cache = rc["metric_cache"]
    else:
        # 1. Build committed bridge injections ONCE and run current hybrid model `M_rem + committed bridges`
        inj_all = state.build_inject_resid(x, dev=dev, dt=dt)
        c_layers = set(range(max(0, layer_range[0]), min(state.remainder.n_layers, layer_range[1]))) if layer_range is not None else None
        hyb_run = state.run_hybrid(
            x, dev=dev, dt=dt, logits_only=False, return_hidden=use_hidden,
            inject_resid=inj_all, cache_layers=c_layers,
        )

        # Count how many layers still have live writer units (skips redundant R-lens / edge passes on 1-layer remainders!)
        live_layers = [
            l for l, ly in enumerate(state.remainder.layers)
            if (ly.ov.size > 0 and float(np.abs(ly.ov[:, :, 2]).max()) > cfg.active_eps)
            or (ly.mlp.shape[0] > 0 and float(np.abs(ly.mlp[:, 2]).max()) > cfg.active_eps)
        ]

        # 2. Signed RelP attribution + causal unit graph strictly on TRAIN split `[:vs]` (zero val leakage!)
        relp_scores = None
        ug_edges = None
        edges_traced = 0
        need_trace = cfg.trace_edges and (
            len(live_layers) >= 2
            or state.remainder_units > (cfg.top_k_ov_units + cfg.top_k_mlp_units)
        )
        if need_trace:
            try:
                u_budget = None
                if state.remainder_units > (cfg.top_k_ov_units + cfg.top_k_mlp_units):
                    u_budget = {
                        "ov": cfg.top_k_ov_units,
                        "mlp": cfg.top_k_mlp_units,
                        "q": cfg.top_k_qk_units,
                        "k": cfg.top_k_qk_units,
                        "alpha": cfg.top_k_ctrl_units,
                        "beta": cfg.top_k_ctrl_units,
                    }
                n_tr_ug = min(vs, max(cfg.chunk_size, 64)) if state.orig.d >= 128 else vs
                inj_ug = {k: v[:n_tr_ug] for k, v in inj_all.items()} if inj_all else None
                g_out, scores = unit_graph.trace_listing(
                    state.remainder,
                    x[:n_tr_ug].to(dev),
                    scalar=is_scalar,
                    min_edge=cfg.min_relp_edge,
                    unit_budget=u_budget,
                    dtype=dt,
                    device=dev,
                    return_scores=True,
                    signed=True,
                    prepared=prep_rem,
                    inject_resid=inj_ug,
                    include_routers=any(
                        (ly.attn_router is not None or ly.mlp_router is not None) for ly in state.remainder.layers
                    ) or (state.remainder.readout_router is not None),
                )
                if isinstance(scores, dict):
                    relp_scores = scores
                if isinstance(g_out, dict):
                    raw_edges = g_out.get("edges") or []
                    ug_edges = [e for e in raw_edges if isinstance(e, dict) and "source" in e and "target" in e]
                    edges_traced = len(ug_edges)
            except Exception:
                relp_scores = None
                ug_edges = None

        # 3. Dual S/R-lenses strictly on TRAIN split `[:vs]` when >= 2 live layers remain (with `n_probes` cap at d>64!)
        rs_lenses = None
        if cfg.fit_rs_lens and len(live_layers) >= 2:
            try:
                n_lens = min(vs, 16)
                inj_lens = {k: v[:n_lens] for k, v in inj_all.items()} if inj_all else None
                n_probes = min(64, state.orig.d) if state.orig.d > 64 else None
                rs_lenses = rs_lens_mod.fit_rs_lenses(
                    state.remainder,
                    x[:n_lens].to(dev),
                    device=dev,
                    dtype=dt,
                    max_docs=n_lens,
                    max_seq=min(T, 128),
                    n_probes=n_probes,
                    inject_resid=inj_lens,
                    prepared=prep_rem,
                )
            except Exception:
                rs_lenses = None
        metric_cache: dict[tuple[int, str], np.ndarray] = {}
        state._round_cache = {
            "key": cache_key,
            "inj_all": inj_all,
            "hyb_run": hyb_run,
            "relp_scores": relp_scores,
            "ug_edges": ug_edges,
            "edges_traced": edges_traced,
            "rs_lenses": rs_lenses,
            "metric_cache": metric_cache,
        }

    inj_val_base = {k: v[val_sl] for k, v in inj_all.items()} if inj_all else None

    # 4. Circuit-first frontier discovery (sharing `metric_cache` — zero duplicate metric builds!)
    candidates = discover_frontier_circuits(
        state,
        hyb_run,
        vs,
        cfg=cfg,
        relp_scores=relp_scores,
        ug_edges=ug_edges,
        rs_lenses=rs_lenses,
        layer_range=layer_range,
        metric_cache=metric_cache,
    )

    def _get_metric(layer: int, sublayer: str) -> np.ndarray:
        key = (layer, sublayer)
        if key not in metric_cache:
            metric_cache[key] = build_downstream_metric(
                state.remainder, layer, sublayer, rs_lenses=rs_lenses
            )
        return metric_cache[key]

    committed_round: list[dict[str, Any]] = []
    rejected_round: list[dict[str, Any]] = []
    used_units_round: set[str] = set()
    earliest_commit_site: tuple[int, int] | None = None
    _site_ord = {"router": 0, "attn": 1, "mlp": 2, "joint": 2}

    for cand in candidates:
        if max_commits is not None and len(committed_round) >= max_commits:
            break
        if any(u in used_units_round for u in cand.units):
            continue
        # Once an earlier site commits this round, defer strictly downstream sites to the next round
        # so they see a fresh `hyb_run` and newly committed streams in `read_streams`!
        c_site = (cand.layer, _site_ord.get(cand.sublayer, 1))
        if earliest_commit_site is not None and c_site > earliest_commit_site:
            continue

        M_sqrt = _get_metric(cand.layer, "mlp" if cand.sublayer == "joint" else cand.sublayer)
        proposals = _propose_for_candidate(state, hyb_run, cand, x_tr, M_sqrt, cfg)
        if not proposals:
            rejected_round.append({
                "units": cand.units,
                "layer": cand.layer,
                "sublayer": cand.sublayer,
                "reason": "no_proposal",
            })
            continue

        best_rep = None
        last_reason = "no_verified"
        cand_site_deltas = (
            _compute_cand_site_deltas(state.remainder, hyb_run, cand)
            if cand.sublayer != "router"
            else None
        )
        for prop in proposals:
            rep = verify_and_build_circuit(
                state,
                hyb_run,
                ref_out_val,
                cand,
                prop,
                x,
                vs,
                M_sqrt,
                dev=dev,
                dt=dt,
                cfg=eff_cfg,
                rng=rng,
                pos_mask_val=pos_mask_val,
                reads_ref=reads_ref,
                ref_hidden_stats=ref_hidden_stats,
                inj_val_base=inj_val_base,
                site_deltas_full=cand_site_deltas,
            )
            if rep.accepted and rep.circuit is not None:
                if best_rep is None:
                    best_rep = rep
                else:
                    # Prefer substantially higher local_r2, then smaller total MDL (expr+bridge DOF), then lower causal_kl
                    new_key = (round(rep.local_r2, 2), -(rep.expr_dof + rep.bridge_dof), -rep.causal_kl)
                    old_key = (round(best_rep.local_r2, 2), -(best_rep.expr_dof + best_rep.bridge_dof), -best_rep.causal_kl)
                    if new_key > old_key:
                        best_rep = rep
                # Early exit on near-exact low-DOF lift
                if rep.local_r2 >= 0.995 and rep.causal_kl <= 0.02 and (rep.expr_dof + rep.bridge_dof) <= 4:
                    break
            else:
                last_reason = rep.reason

        if best_rep is not None and best_rep.circuit is not None and best_rep.sv_all is not None:
            cc = best_rep.circuit
            if cc.name == "_cand":
                prefix = "step" if cc.is_pos_clock else ("rt" if cc.sublayer == "router" else "s")
                cc.name = state.next_name(prefix)
            state.commit_circuit(cc, best_rep.sv_all, best_rep.delta_actual_all)
            # True O(1) incremental update of cached validation-split bridge injections!
            inj_val_base = state.build_inject_resid(
                x_val, dev=dev, dt=dt, b_slice=val_sl,
                base_inj=inj_val_base,
                extra_circuits=[(cc, best_rep.sv_all)] if cc.bridges else None,
            )
            used_units_round.update(cc.units)
            if earliest_commit_site is None or c_site < earliest_commit_site:
                earliest_commit_site = c_site
            committed_round.append({
                "name": cc.name,
                "expr": shrdlu.format_expr(cc.expr),
                "units": list(cc.units),
                "layer": cc.layer,
                "sublayer": cc.sublayer,
                "local_r2": round(cc.local_r2, 4),
                "causal_kl": round(cc.causal_kl, 4),
                "causal_tail_kl": round(cc.causal_tail_kl, 4),
                "ctrl_kl": round(cc.ctrl_kl, 4),
                "bank_dof": cc.bank_dof,
                "expr_dof": cc.expr_dof,
                "bridge_dof": cc.bridge_dof,
                "notes": cc.notes,
            })
        else:
            rejected_round.append({
                "units": cand.units,
                "layer": cand.layer,
                "sublayer": cand.sublayer,
                "reason": last_reason,
            })

    # Update deferred frontier tracking:
    # - If anything committed this round, clear deferred units (new streams may unblock stalled ones!).
    # - If nothing committed this round, defer the stalled candidates so deeper/other frontier circuits can try.
    if committed_round:
        state.deferred_units.clear()
    else:
        for rej in rejected_round:
            for u in rej["units"]:
                state.deferred_units.add(str(u))

    state.round_idx += 1
    return {
        "round": state.round_idx - 1,
        "committed": committed_round,
        "rejected": rejected_round,
        "edges_traced": edges_traced,
        "edges": list(ug_edges or ()),
        "remainder_units": state.remainder_units,
        "hole_fraction": state.hole_fraction,
    }


def peel_loop(
    state: DecompileState,
    x: torch.Tensor,
    *,
    config: DecompileConfig | None = None,
    max_rounds: int | None = None,
    layer_range: tuple[int, int] | None = None,
    checkpoint_dir: str | Path | None = None,
    pos_mask: torch.Tensor | None = None,
    base_run: interp.Run | None = None,
) -> tuple[DecompileState, list[dict[str, Any]]]:
    """Run iterative frontier peeling rounds on `state` until convergence or `max_rounds`."""
    cfg = config or DecompileConfig()
    rounds_cap = int(max_rounds if max_rounds is not None else cfg.max_rounds)
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    rng = np.random.default_rng(cfg.seed)

    base_run = _sync_state_batch(state, x, dev, dt, base_run=base_run)
    B = int(x.shape[0])
    vfrac = float(np.clip(cfg.val_frac, 0.1, 0.9))
    vs = max(1, min(B - 1, int(round(B * (1.0 - vfrac))))) if B >= 2 else 1
    ref_hidden_stats = None
    if state.orig.out >= 4096:
        prep_orig, _ = state.ensure_prepared(dev, dt)
        reads_ref = prep_orig.reads if prep_orig.reads is not None else torch.as_tensor(state.orig.reads, device=dev, dtype=dt)
        ref_hidden_stats = rslens_kl.precompute_hidden_kl_ref_from_hidden(base_run.logits[vs:], reads_ref)

    history: list[dict[str, Any]] = []
    stalled_streak = 0
    for _ in range(rounds_cap):
        if state.remainder_units == 0:
            break
        info = peel_step(
            state,
            x,
            config=cfg,
            base_run=base_run,
            ref_hidden_stats=ref_hidden_stats,
            pos_mask=pos_mask,
            layer_range=layer_range,
            rng=rng,
        )
        history.append(info)
        if checkpoint_dir is not None and info["committed"]:
            state.save(checkpoint_dir, write_etaoin=False)
        if info["committed"]:
            stalled_streak = 0
        else:
            stalled_streak += 1
            # Allow one extra step after deferring stalled frontier units so deeper unblocked banks get a turn
            if stalled_streak >= 2 or not info["rejected"]:
                break

    if checkpoint_dir is not None:
        state.save(checkpoint_dir, write_etaoin=True)
    return state, history


def peel_with_probes(
    state: DecompileState,
    corpus_x: torch.Tensor,
    probe_batches: dict[str, torch.Tensor],
    *,
    config: DecompileConfig | None = None,
    max_rounds_per_probe: int = 3,
    checkpoint_dir: str | Path | None = None,
) -> tuple[DecompileState, list[dict[str, Any]]]:
    """Run corpus peeling followed by targeted probe batches (induction, brackets, copies, etc.).

    Interleaves corpus rows symmetrically into both train and validation halves of each probe
    batch, and verifies cumulative KL on held-out `corpus_x` after each probe (rolling back
    if probe-discovered bridges regress corpus KL beyond `max_cum_kl`).
    """
    import copy
    cfg = config or DecompileConfig()
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    all_hist: list[dict[str, Any]] = []
    _, h0 = peel_loop(state, corpus_x, config=cfg, checkpoint_dir=checkpoint_dir)
    all_hist.extend(h0)

    # Precompute corpus reference logits for post-probe rollback verification
    use_hidden = state.orig.out >= 4096
    B_c = int(corpus_x.shape[0])
    vfrac = float(np.clip(cfg.val_frac, 0.1, 0.9))
    vs_c = max(1, min(B_c - 1, int(round(B_c * (1.0 - vfrac))))) if B_c >= 2 else 1
    corpus_base = state._base_run if state._ledger_x_key == state._batch_key(corpus_x) else state.init_input_ledger(corpus_x, dev, dt)
    prep_orig, _ = state.ensure_prepared(dev, dt)
    reads_ref = (prep_orig.reads if prep_orig.reads is not None else torch.as_tensor(state.orig.reads, device=dev, dtype=dt)) if use_hidden else None
    kl_cap = float(cfg.max_cum_kl if cfg.max_cum_kl is not None else cfg.max_causal_kl)

    for pname, px in probe_batches.items():
        if state.remainder_units == 0 or px.numel() == 0:
            break
        # Snapshot pre-probe state (including ledger/env!) so any corpus regression rolls back cleanly
        snap_circuits = list(state.circuits)
        snap_committed = set(state.committed_units)
        snap_rem_layers = copy.deepcopy(state.remainder.layers)
        snap_counter = state._stream_counter

        # Interleave corpus anchors strictly from `corpus_x[:vs_c]` (no held-out `corpus_x[vs_c:]` leakage!)
        if int(px.shape[1]) == int(corpus_x.shape[1]):
            n_anc = min(vs_c, max(2, int(px.shape[0]) // 2))
            hp_p = max(1, int(px.shape[0]) // 2)
            hp_c = max(1, n_anc // 2)
            mix_x = torch.cat([px[:hp_p], corpus_x[:hp_c], px[hp_p:], corpus_x[hp_c:n_anc]], dim=0)
        else:
            mix_x = px
        state.deferred_units.clear()
        _, hp = peel_loop(
            state,
            mix_x,
            config=cfg,
            max_rounds=max_rounds_per_probe,
            checkpoint_dir=None,
        )
        # Verify newly committed probe circuits do not degrade held-out `corpus_x[vs_c:]`
        if len(state.circuits) > len(snap_circuits) and corpus_base is not None:
            hyb_c = state.run_hybrid(corpus_x[vs_c:], dev=dev, dt=dt, logits_only=True, return_hidden=use_hidden)
            c_kl, _, _ = kl_and_tail(
                corpus_base.logits[vs_c:], hyb_c.logits,
                is_scalar=(state.orig.out == 1), reads_ref=reads_ref, return_hidden=use_hidden,
            )
            eff_probe_cap = min(kl_cap, 0.05) if state.orig.out == 1 else kl_cap
            if c_kl > eff_probe_cap:
                # Roll back probe commits AND clear ghost ledger/env entries
                state.circuits = snap_circuits
                state.committed_units = snap_committed
                state.remainder.layers = snap_rem_layers
                state._stream_counter = snap_counter
                state.ledger.clear()
                state.ledger_env.clear()
                state._ledger_x_key = None
                state._sv_cache.clear()
                state._invalidate_rem_cache()
                for rec in hp:
                    rec["rolled_back_corpus_kl"] = round(c_kl, 4)
        for rec in hp:
            rec["probe"] = pname
        all_hist.extend(hp)
        if checkpoint_dir is not None:
            state.save(checkpoint_dir, write_etaoin=False)
    if checkpoint_dir is not None:
        state.save(checkpoint_dir, write_etaoin=True)
    return state, all_hist


def peel_active_discover(
    state: DecompileState,
    stream_batches: Iterable[torch.Tensor],
    *,
    config: DecompileConfig | None = None,
    n_stratified: int = 32,
    top_rare_units: int = 16,
    max_batches: int = 64,
    checkpoint_dir: str | Path | None = None,
) -> tuple[DecompileState, list[dict[str, Any]]]:
    """LM-scale streaming discovery: mine rare-unit activating contexts via `stream_mine`, then peel."""
    cfg = config or DecompileConfig()
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    chunks: list[torch.Tensor] = []
    if isinstance(stream_batches, torch.Tensor):
        chunks.append(stream_batches)
    else:
        for bi, b in enumerate(stream_batches):
            if bi >= max_batches:
                break
            if isinstance(b, torch.Tensor) and b.numel() > 0:
                chunks.append(b if b.ndim == 2 else b.unsqueeze(0))
    if not chunks:
        return state, []
    x_stream = torch.cat(chunks, dim=0)
    _, prep_rem = state.ensure_prepared(dev, dt)
    inj_fn = (
        (lambda s, e: state.build_inject_resid(x_stream[s:e], dev=dev, dt=dt))
        if state.circuits
        else None
    )
    stats = stream_mine.mine_streaming_corpus(
        state.remainder,
        x_stream,
        prepared=prep_rem,
        inject_fn=inj_fn,
        chunk_size=cfg.chunk_size,
        device=dev,
        dtype=dt,
    )
    all_hist: list[dict[str, Any]] = []
    # Peel layer-by-layer from earliest live layer using stratified + rare-unit balanced batches
    for l in range(state.remainder.n_layers):
        if state.remainder_units == 0:
            break
        strat_x = stream_mine.build_stratified_batch(
            x_stream, stats, l, max_docs=n_stratified, seed=cfg.seed + l,
        )
        if strat_x is not None and strat_x.numel() > 0:
            _, h0 = peel_loop(state, strat_x, config=cfg, layer_range=(l, l + 1), checkpoint_dir=checkpoint_dir)
            all_hist.extend(h0)
        rare_batches = stream_mine.build_rare_unit_batches(
            x_stream, stats, l,
            batch_docs=n_stratified,
            max_batches=max(1, top_rare_units // 4),
            seed=cfg.seed + l,
            excluded_units=state.committed_units,
        )
        for covered_units, rx in rare_batches:
            if state.remainder_units == 0 or rx.numel() == 0:
                break
            state.deferred_units.clear()
            _, hr = peel_loop(
                state, rx, config=cfg, max_rounds=2, layer_range=(l, l + 1), checkpoint_dir=checkpoint_dir,
            )
            for rec in hr:
                rec["rare_units"] = list(covered_units)
            all_hist.extend(hr)
    return state, all_hist


def _evaluate_program_agreement(
    prog: shrdlu.Program,
    lst: asm.Listing,
    base_logits_val: torch.Tensor,
    x_val: torch.Tensor,
    *,
    tokenizer: str | None = None,
    encode_token: Any | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """Evaluate a hole-free final readout expression against `base_logits_val` on held-out `x_val`."""
    if not prog.body:
        return None, {"status": "empty_body"}
    last_form = prog.body[-1]
    if isinstance(last_form, list) and last_form and last_form[0] == "?":
        return None, {"status": "output_hole"}
    # Also check if any active binding contains a hole
    stack = list(prog.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, list):
            if cur and cur[0] == "?":
                return None, {"status": "has_hole"}
            stack.extend(cur)
    try:
        ev = shrdlu.eval_program(prog, x_val.detach().cpu(), encode_token=encode_token, vocab_size=lst.vocab)
        sv = ev.value
    except Exception as exc:
        return None, {"status": f"eval_error:{type(exc).__name__}:{exc}"}

    is_scalar = lst.out == 1
    ref_t = base_logits_val.detach().cpu()
    if is_scalar:
        pred_t = sv.data.detach().cpu().float()
        if lst.readout == "last" and pred_t.ndim == 2 and pred_t.shape[1] > 1:
            pred_t = pred_t[:, -1]
        pred_f = pred_t.reshape(-1)
        ref_f = ref_t.float().reshape(-1)
        if pred_f.numel() != ref_f.numel():
            return None, {"status": f"shape_mismatch:{tuple(pred_t.shape)}vs{tuple(ref_t.shape)}"}
        r2 = float(rslens_kl.scalar_r2(ref_f, pred_f))
        rmse = float(torch.sqrt(torch.mean((ref_f - pred_f) ** 2)).item())
        return r2, {"status": "ok", "metric": "r2", "r2": r2, "rmse": rmse}

    ref_cls = ref_t.argmax(dim=-1)
    if sv.kind == "vec":
        pred_t = sv.data.detach().cpu().float()
        if lst.readout == "last" and pred_t.ndim == 3 and pred_t.shape[1] > 1:
            pred_t = pred_t[:, -1, :]
        pred_cls = pred_t.argmax(dim=-1)
    elif sv.kind == "bool":
        pred_t = sv.data.detach().cpu().long()
        if lst.readout == "last" and pred_t.ndim == 2 and pred_t.shape[1] > 1:
            pred_t = pred_t[:, -1]
        pred_cls = (pred_t != 0).long()
    else:
        pred_t = sv.data.detach().cpu().long().clone()
        if sv.is_none is not None and prog.none_class_index is not None:
            pred_t = torch.where(sv.is_none.detach().cpu().bool(), torch.full_like(pred_t, int(prog.none_class_index)), pred_t)
        if lst.readout == "last" and pred_t.ndim == 2 and pred_t.shape[1] > 1:
            pred_t = pred_t[:, -1]
        pred_cls = pred_t

    if pred_cls.shape != ref_cls.shape:
        if pred_cls.numel() == ref_cls.numel():
            pred_cls = pred_cls.reshape(ref_cls.shape)
        else:
            return None, {"status": f"shape_mismatch:{tuple(pred_cls.shape)}vs{tuple(ref_cls.shape)}"}
    agree = float((pred_cls == ref_cls).float().mean().item())
    return agree, {"status": "ok", "metric": "agree", "agree": agree}


def decompile(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    config: DecompileConfig | None = None,
    tokenizer: str | None = None,
    decode_token: Any | None = None,
    encode_token: Any | None = None,
) -> DecompileResult:
    """Decompile an `etaoin` listing into a `shrdlu` program via the unified circuit-centric pipeline."""
    cfg = config or DecompileConfig()
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    B, T = int(x.shape[0]), int(x.shape[1])
    vfrac = float(np.clip(cfg.val_frac, 0.1, 0.9))
    vs = max(1, min(B - 1, int(round(B * (1.0 - vfrac))))) if B >= 2 else 1

    work_lst = lst
    if cfg.simplify_first:
        # Simplify strictly on the training split `[:vs]` (zero held-out leakage!)
        work_lst, _ = simplify_listing(
            lst,
            x[: min(vs, 256)],
            max_kl=float(cfg.simplify_max_kl if cfg.simplify_max_kl is not None else 0.025),
            max_tail_kl=float(cfg.simplify_max_tail_kl if cfg.simplify_max_tail_kl is not None else 0.20),
            min_score=float(cfg.simplify_min_score),
            max_rounds=int(cfg.simplify_max_rounds),
            dtype=dt,
            device=dev,
        )

    state = DecompileState(
        work_lst,
        tokenizer=tokenizer,
        decode_token=decode_token,
        encode_token=encode_token,
    )
    base_run = state.init_input_ledger(x, dev, dt)
    orig_units = len(state.orig_live_units)
    bank_dof = state.orig_bank_dof

    # Run unified iterative frontier peeling loop (reusing `base_run` — no double forward pass!)
    _, history = peel_loop(state, x, config=cfg, base_run=base_run)

    # Compute final hybrid remainder KL on held-out split (reuse cached `hyb_run` if nothing committed since!)
    val_sl = slice(vs, B) if B >= 2 else slice(0, B)
    use_hidden = state.orig.out >= 4096
    prep_orig, _ = state.ensure_prepared(dev, dt)
    reads_ref = (prep_orig.reads if prep_orig.reads is not None else torch.as_tensor(state.orig.reads, device=dev, dtype=dt)) if use_hidden else None
    rc_fin = state._round_cache
    if rc_fin is not None and rc_fin.get("hyb_run") is not None and rc_fin["hyb_run"].logits is not None and len(rc_fin["key"]) >= 2 and rc_fin["key"][1] == len(state.circuits):
        final_hyb_logits = rc_fin["hyb_run"].logits[val_sl]
    else:
        final_hyb = state.run_hybrid(x[val_sl], dev=dev, dt=dt, logits_only=True, return_hidden=use_hidden, b_slice=val_sl)
        final_hyb_logits = final_hyb.logits
    final_kl, final_tail_kl, hyb_agree = kl_and_tail(
        base_run.logits[val_sl],
        final_hyb_logits,
        is_scalar=(state.orig.out == 1),
        reads_ref=reads_ref,
        return_hidden=use_hidden,
    )

    # Extract final readout from lifted streams (never bypass a 100%-unpeeled model with a fake hole-free fit!)
    if state.remainder_units > 0 and len(state.circuits) == 0:
        out_type: Any = "real" if state.orig.out == 1 else ["vec", "out"]
        from_refs = ["in"] if state.orig.vocab is not None else ["x"]
        final_expr: Any = hole_expr(from_refs, out_type)
        readout_kind = "real" if state.orig.out == 1 else "vec"
        readout_score: float | None = None
        has_none_out = False
        readout_notes = "unpeeled_remainder_hole"
    else:
        final_expr, readout_kind, readout_score, has_none_out = extract_final_readout(
            state, base_run.logits, x, vs, cfg=cfg
        )
        readout_notes = "lm_hidden_readout" if use_hidden else f"kind={readout_kind}"

    # Recursively detect any `?` hole inside `final_expr` (covers both `(? ...)` and LM `(-> vote (+ (? ...)))`)
    def _contains_hole(node: Any) -> bool:
        if isinstance(node, list):
            if node and node[0] == "?":
                return True
            return any(_contains_hole(z) for z in node)
        return False

    bindings = state.current_bindings()
    is_output_hole = _contains_hole(final_expr)
    if not is_output_hole:
        body = prune_dead_bindings(bindings, final_expr)
    else:
        body = [["define", nm, ex] for nm, ex in bindings]
        body.append(final_expr)

    if is_output_hole:
        has_none_out = False
    prog = make_program(state.orig, T, body, tokenizer=tokenizer, has_none_out=has_none_out)
    if cfg.fold_macros and not is_output_hole:
        try:
            opt_prog = shrdlu_opt.simplify_shrdlu(prog)
            if not shrdlu.check_program(opt_prog):
                prog = opt_prog
        except Exception:
            pass

    # Compute exact held-out agreement of the emitted symbolic program
    if use_hidden:
        eval_agree = None
        sym_eval = {"status": "lm_hidden"}
    else:
        eval_agree, sym_eval = _evaluate_program_agreement(
            prog, state.orig, base_run.logits[val_sl], x[val_sl],
            tokenizer=tokenizer, encode_token=encode_token,
        )

    # Honest hole fraction: fraction of original active writer units STILL in `state.remainder`!
    # Also if the output readout itself is a hole while all units were peeled (e.g. unlifted final readout),
    # ensure hole_fraction reflects that honestly (never report 0.0 when output is a hole).
    hole_frac = state.hole_fraction
    if is_output_hole and orig_units > 0 and hole_frac == 0.0:
        hole_frac = 1.0 / float(orig_units + 1)

    edges_traced = sum(int(h.get("edges_traced", 0)) for h in history)
    last_edges = list(history[-1].get("edges") or ()) if history else []
    provenance: list[dict[str, Any]] = [
        {
            "name": c.name,
            "kind": c.kind,
            "expr": shrdlu.format_expr(c.expr),
            "units": list(c.units),
            "dep_units": list(c.dep_units),
            "layer": c.layer,
            "sublayer": c.sublayer,
            "bank_dof": c.bank_dof,
            "expr_dof": c.expr_dof,
            "bridge_dof": c.bridge_dof,
            "local_r2": round(c.local_r2, 4),
            "causal_kl": round(c.causal_kl, 4),
            "causal_tail_kl": round(c.causal_tail_kl, 4),
            "ctrl_kl": round(c.ctrl_kl, 4),
            "round": c.round_added,
            "notes": c.notes,
        }
        for c in state.circuits
    ]

    stats: dict[str, Any] = {
        "pass": "unified_circuit",
        "rounds": len(history),
        "active_units": orig_units,
        "units_lifted": orig_units - state.remainder_units,
        "remainder_units": state.remainder_units,
        "circuits_committed": len(state.circuits),
        "bank_dof": bank_dof,
        "program_dof": int(shrdlu.program_dof(prog)),
        "edges_traced": edges_traced,
        "hybrid_kl": round(final_kl, 5),
        "hybrid_tail_kl": round(final_tail_kl, 5),
        "hybrid_agree": hyb_agree,
        "readout_score": readout_score,
        "readout_notes": readout_notes,
        "symbolic_eval": sym_eval,
        "check_issues": list(shrdlu.check_program(prog)),
    }

    return DecompileResult(
        program=prog,
        text=shrdlu.format_program(prog),
        provenance=provenance,
        eval_agree=eval_agree,
        hole_fraction=hole_frac,
        stats=stats,
        edges=last_edges,
        state=state,
    )
