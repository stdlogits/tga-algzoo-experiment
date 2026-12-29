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
from .verify import verify_and_build_circuit


def _sync_state_batch(
    state: DecompileState,
    x: torch.Tensor,
    dev: torch.device,
    dt: torch.dtype,
) -> interp.Run:
    """Ensure `state` has Layer-0 input ledger and evaluated committed streams for batch `x`."""
    B, T = int(x.shape[0]), int(x.shape[1])
    base_run = state.init_input_ledger(x, dev, dt)
    if state.circuits:
        for cc in state.circuits:
            sv = state.eval_stream_for_batch(cc.expr, x)
            if sv is not None:
                state.ledger_env[cc.name] = sv
                if cc.name in state.ledger:
                    state.ledger[cc.name].sym = sv.data.detach().cpu().numpy().astype(np.float64)
                    state.ledger[cc.name].is_none = (
                        sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
                    )
                else:
                    # Reconstruct lightweight Stream entry (e.g. after DecompileState.load)
                    sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
                    isn_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
                    # Reconstruct delta from fitted bridges for downstream read attribution
                    delta = np.zeros((B, T, state.orig.d), dtype=np.float32)
                    if cc.bridges:
                        inj_c = state.build_inject_resid(
                            x, dev=torch.device("cpu"), dt=torch.float32,
                            extra_circuits=[],
                        )
                        # Compute just this circuit's bridge contribution
                        from .types import features_from_sym
                        br = cc.bridges[0]
                        feats, _, _ = features_from_sym(
                            sym_np, sv.kind, br.domain if br.domain is not None else sv.domain,
                            isn_np, max_one_hot=max(64, int(br.W.shape[0])),
                            max_features=max(64, int(br.W.shape[0])),
                        )
                        F_w = int(br.W.shape[0])
                        if feats.shape[-1] < F_w:
                            pad = np.zeros((*feats.shape[:-1], F_w - feats.shape[-1]), dtype=np.float64)
                            feats = np.concatenate([feats, pad], axis=-1)
                        elif feats.shape[-1] > F_w:
                            feats = feats[..., :F_w]
                        d_br = (feats @ br.W.astype(np.float64) + br.b.astype(np.float64)).astype(np.float32)
                        if d_br.shape[:2] == (B, T):
                            delta = d_br
                        elif d_br.shape[1] == 1:
                            delta[:, -1:] = d_br
                    from .types import Stream, normalize_kind
                    state.ledger[cc.name] = Stream(
                        name=cc.name,
                        kind=normalize_kind(cc.kind),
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
    if cand.sublayer in ("router", "mlp"):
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
    frac = 0.5 if cfg.kl_frac is None else float(cfg.kl_frac)
    vs = max(1, min(B - 1, int(round(B * (1.0 - frac))))) if B >= 2 else 1
    x_tr = x[:vs]
    x_val = x[vs:]
    is_scalar = state.orig.out == 1
    use_hidden = state.orig.out >= 4096

    if base_run is None or not state.ledger:
        base_run = _sync_state_batch(state, x, dev, dt)
    else:
        # Ensure newly loaded circuits have ledger_env entries matching `x`
        first_key = "in" if state.orig.vocab is not None else "x"
        if first_key not in state.ledger or state.ledger[first_key].sym.shape[:2] != (B, T):
            base_run = _sync_state_batch(state, x, dev, dt)

    if state.remainder_units == 0:
        return {
            "round": state.round_idx,
            "committed": [],
            "rejected": [],
            "edges_traced": 0,
            "remainder_units": 0,
            "hole_fraction": 0.0,
        }

    prep_orig, prep_rem = state.ensure_prepared(dev, dt)
    reads_ref: torch.Tensor | None = None
    if use_hidden:
        reads_ref = torch.as_tensor(state.orig.reads, device=dev, dtype=dt)
    ref_out_val = base_run.logits[vs:]
    if use_hidden and ref_hidden_stats is None and reads_ref is not None:
        ref_hidden_stats = rslens_kl.precompute_hidden_kl_ref_from_hidden(ref_out_val, reads_ref)
    pos_mask_val = pos_mask[vs:] if (pos_mask is not None and pos_mask.shape[0] == B) else pos_mask

    # 1. Run current hybrid model `M_rem + committed bridges` to get live activations
    hyb_run = state.run_hybrid(x, dev=dev, dt=dt, logits_only=False, return_hidden=use_hidden)
    inj_all = state.build_inject_resid(x, dev=dev, dt=dt)

    # 2. Signed RelP attribution + causal unit graph on the live remainder
    relp_scores: dict[str, float] | None = None
    ug_edges: list[tuple[str, str, float]] | None = None
    edges_traced = 0
    try:
        g_out, scores = unit_graph.trace_listing(
            state.remainder,
            x.to(dev),
            scalar=is_scalar,
            min_edge=0.01,
            dtype=dt,
            device=dev,
            return_scores=True,
            signed=True,
            prepared=prep_rem,
            inject_resid=inj_all or None,
            include_routers=any(
                (ly.attn_router is not None or ly.mlp_router is not None) for ly in state.remainder.layers
            ) or (state.remainder.readout_router is not None),
        )
        if isinstance(scores, dict):
            relp_scores = {str(k): float(v) for k, v in scores.items()}
        if isinstance(g_out, dict):
            raw_edges = g_out.get("edges") or []
            ug_edges = []
            for e in raw_edges:
                if isinstance(e, dict):
                    ug_edges.append((str(e.get("src", "")), str(e.get("dst", "")), float(e.get("weight", 0.0))))
                elif isinstance(e, (list, tuple)) and len(e) >= 3:
                    ug_edges.append((str(e[0]), str(e[1]), float(e[2])))
            edges_traced = len(ug_edges)
    except Exception:
        relp_scores = None
        ug_edges = None

    # 3. Dual S/R-lenses on the live remainder (for downstream metric M_down)
    rs_lenses = None
    try:
        n_lens = min(B, 32)
        inj_lens = {k: v[:n_lens] for k, v in inj_all.items()} if inj_all else None
        rs_lenses = rs_lens_mod.fit_rs_lenses(
            state.remainder,
            x[:n_lens].to(dev),
            device=dev,
            dtype=dt,
            max_docs=n_lens,
            max_seq=min(T, 128),
            inject_resid=inj_lens,
            prepared=prep_rem,
        )
    except Exception:
        rs_lenses = None

    # 4. Circuit-first frontier discovery (splits multiplexed heads, merges cooperative units)
    candidates = discover_frontier_circuits(
        state,
        hyb_run,
        vs,
        cfg=cfg,
        relp_scores=relp_scores,
        ug_edges=ug_edges,
        rs_lenses=rs_lenses,
        layer_range=layer_range,
    )

    metric_cache: dict[tuple[int, str], np.ndarray] = {}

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

    for cand in candidates:
        if max_commits is not None and len(committed_round) >= max_commits:
            break
        if any(u in used_units_round for u in cand.units):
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
                cfg=cfg,
                rng=rng,
                pos_mask_val=pos_mask_val,
                reads_ref=reads_ref,
                ref_hidden_stats=ref_hidden_stats,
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
            used_units_round.update(cc.units)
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
) -> tuple[DecompileState, list[dict[str, Any]]]:
    """Run iterative frontier peeling rounds on `state` until convergence or `max_rounds`."""
    cfg = config or DecompileConfig()
    rounds_cap = int(max_rounds if max_rounds is not None else cfg.max_rounds)
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    rng = np.random.default_rng(cfg.seed)

    base_run = _sync_state_batch(state, x, dev, dt)
    B = int(x.shape[0])
    frac = 0.5 if cfg.kl_frac is None else float(cfg.kl_frac)
    vs = max(1, min(B - 1, int(round(B * (1.0 - frac))))) if B >= 2 else 1
    ref_hidden_stats = None
    if state.orig.out >= 4096:
        reads_ref = torch.as_tensor(state.orig.reads, device=dev, dtype=dt)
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

    Every circuit discovered on a probe batch is still verified against `corpus_x` before
    remaining in the state, preventing probe-overfit bridges on large LMs.
    """
    cfg = config or DecompileConfig()
    all_hist: list[dict[str, Any]] = []
    _, h0 = peel_loop(state, corpus_x, config=cfg, checkpoint_dir=checkpoint_dir)
    all_hist.extend(h0)
    for pname, px in probe_batches.items():
        if state.remainder_units == 0 or px.numel() == 0:
            break
        # Concatenate a small corpus anchor slice with the probe batch so bridges stay grounded on corpus
        n_anc = min(int(corpus_x.shape[0]), max(4, int(px.shape[0]) // 2))
        if px.shape[1] == corpus_x.shape[1]:
            mix_x = torch.cat([px, corpus_x[:n_anc]], dim=0)
        else:
            mix_x = px
        state.deferred_units.clear()
        _, hp = peel_loop(
            state,
            mix_x,
            config=cfg,
            max_rounds=max_rounds_per_probe,
            checkpoint_dir=checkpoint_dir,
        )
        for rec in hp:
            rec["probe"] = pname
        all_hist.extend(hp)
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
    stats = stream_mine.mine_streaming_corpus(
        state.remainder,
        stream_batches,
        max_batches=max_batches,
        device=str(dev),
        dtype=dt,
    )
    all_hist: list[dict[str, Any]] = []
    strat_x = stream_mine.build_stratified_batch(stats, n_seqs=n_stratified)
    if strat_x is not None and strat_x.numel() > 0:
        _, h0 = peel_loop(state, strat_x, config=cfg, checkpoint_dir=checkpoint_dir)
        all_hist.extend(h0)
    rare_batches = stream_mine.build_rare_unit_batches(stats, top_k_units=top_rare_units)
    for uname, rx in rare_batches.items():
        if state.remainder_units == 0 or rx.numel() == 0:
            break
        state.deferred_units.clear()
        _, hr = peel_loop(
            state, rx, config=cfg, max_rounds=2, checkpoint_dir=checkpoint_dir,
        )
        for rec in hr:
            rec["rare_unit"] = uname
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
        ev = shrdlu.eval_program(prog, x_val.detach().cpu(), encode_token=encode_token)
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
    frac = 0.5 if cfg.kl_frac is None else float(cfg.kl_frac)
    vs = max(1, min(B - 1, int(round(B * (1.0 - frac))))) if B >= 2 else 1

    work_lst = lst
    if cfg.simplify_first:
        work_lst, _ = simplify_listing(lst, x[:min(B, 256)], dtype=dt, device=dev)

    state = DecompileState(
        work_lst,
        tokenizer=tokenizer,
        decode_token=decode_token,
        encode_token=encode_token,
    )
    base_run = state.init_input_ledger(x, dev, dt)
    orig_units = len(state.orig_live_units)
    bank_dof = state.orig_bank_dof

    # Run unified iterative frontier peeling loop
    _, history = peel_loop(state, x, config=cfg)

    # Compute final hybrid remainder KL on held-out split
    use_hidden = state.orig.out >= 4096
    reads_ref = torch.as_tensor(state.orig.reads, device=dev, dtype=dt) if use_hidden else None
    final_hyb = state.run_hybrid(x[vs:], dev=dev, dt=dt, logits_only=True, return_hidden=use_hidden, b_slice=slice(vs, B))
    final_kl, final_tail_kl, hyb_agree = kl_and_tail(
        base_run.logits[vs:],
        final_hyb.logits,
        is_scalar=(state.orig.out == 1),
        reads_ref=reads_ref,
        return_hidden=use_hidden,
    )

    # Extract final readout from lifted streams (or honest hole if unlifted remainder still drives output)
    if use_hidden:
        # Large-vocab LM: emit concrete readout only if 100% of units peeled; otherwise honest hole
        from_refs = [c.name for c in state.circuits[-4:]] or (["in"] if state.orig.vocab is not None else ["x"])
        final_expr: Any = hole_expr(from_refs, ["vec", "out"])
        readout_kind = "vec"
        readout_score: float | None = None
        has_none_out = False
        readout_notes = "lm_hidden_readout"
    else:
        final_expr, readout_kind, readout_score, has_none_out = extract_final_readout(
            state, base_run.logits, x, vs, cfg=cfg
        )
        readout_notes = f"kind={readout_kind}"

    # Assemble program (prune dead bindings when readout is concrete; keep lifted circuits when output is a hole
    # so the user can inspect everything that WAS cleanly lifted!)
    bindings = state.current_bindings()
    is_output_hole = isinstance(final_expr, list) and len(final_expr) > 0 and final_expr[0] == "?"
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
            prog, state.orig, base_run.logits[vs:], x[vs:],
            tokenizer=tokenizer, encode_token=encode_token,
        )

    # Honest hole fraction: fraction of original active writer units STILL in `state.remainder`!
    # Also if the output readout itself is a hole while all units were peeled (e.g. unlifted final readout),
    # ensure hole_fraction reflects that honestly (never report 0.0 when output is a hole).
    hole_frac = state.hole_fraction
    if is_output_hole and orig_units > 0 and hole_frac == 0.0:
        hole_frac = 1.0 / float(orig_units + 1)

    edges_traced = sum(int(h.get("edges_traced", 0)) for h in history)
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
        state=state,
    )
