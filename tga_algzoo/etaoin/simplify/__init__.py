"""Mechanistic etaoin -> etaoin simplifier for bTGA, Hybrid, and bGDN."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from sprout.diagnostics import excess_kurtosis, random_orthogonal
from sprout.gdn_ops import (
    causal_mask,
    fla_gdn_recurrence,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_wy_precompute,
    gdn_wy_query,
    l2norm,
    should_use_fla_gdn,
)

from ...analysis.relp import HALF_RULE_BETA, relp_attribution
from ...runtime import resolve_eval_device_dtype
from .. import asm, frame
from ..asm import (
    EPS,
    Layer,
    Listing,
    PreparedListing,
    Run,
    _causal_depthwise_conv,
    _is_eye_row,
    _site_order,
    interpret,
    prepare_listing,
)
from ..interp import PreparedLayer, _route_bank, br_state_with_delta

from .bgdn_drop import _drop_units_with_mean_absorb, _prune_bgdn_controls_and_convs
from .compact import (
    _compact_units,
    _layer_needs_compact,
    _prepare_sparsify_norms,
    _prune_downstream_nullspace_writes,
    _prune_width_d,
    _router_is_nondefault,
    _shrink_width_d,
    _simplify_routers,
    _stage_reframe_slots,
    _stage_sparsify_compact,
    _streaming_sparsify_forward,
    _thresh_listing,
    _zero_slots,
)
from .drop import (
    _apply_head_kqb,
    _apply_layer_kqb,
    _cleanup_dead_kq_head,
    _stage_coarse_drop,
    _stage_unit_drop,
)
from .eval import (
    _accept_split_batch,
    _bisect_step_tol,
    _drop_tail_adaptive,
    _init_resid_0,
    _route_br_sublayer,
    _silu_f32,
    _step_attn_sublayer,
    _step_skipped_layer_resid,
    DEFAULT_TAIL_KL_RATIO,
    Simplified,
    _BoundOk,
    _FastEval,
    _accept,
    _get_run,
    _logsumexp_f32,
    _np32,
    _np64,
    _ok,
    _pl_missing_full,
    _resolve_device_dtype,
    _to_like,
    default_cal_samples,
    kl_divergence,
    resolve_tail_kl,
    scalar_score,
)
from .gauge import (
    _basis_is_unprivileged,
    _center_router,
    _cleanup_dead_kq,
    _constant_anchor_slot,
    _constant_anchor_slot_from_resid,
    _diagonalize_B_head,
    _embed_bias_absorb_allowed,
    _eye_row,
    _finalize_stage_gauge,
    _fold_bgdn_const_alpha,
    _folded_bgdn_dt_bias,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _prune_k_head,
    _prune_q_head,
    _site_constant_slot,
    _zero_btga_qk,
    _zero_head,
    _zero_k_unit,
    _zero_mixer,
    _zero_ov_unit,
    _zero_q_unit,
    _zero_router,
    canonicalize_gauge,
    listing_stats,
)
from .merge import (
    _best_bilinear_merge_vectors,
    _best_bilinear_pair_merge,
    _find_bilinear_pair_merges,
    _find_cross_head_bilinear_merges,
    _find_linear_pair_merges,
    _find_shared_write_merges,
    _gram_prefilter_gate,
    _rank1_merge_err,
    _stage_merge_heads,
    _stage_merge_units,
)
from .snap import _stage_realign_subsets, _stage_snap_units

def simplify(
    lst: Listing,
    x: torch.Tensor,
    *,
    max_kl: float | None = 0.05,
    max_tail_kl: float | str | None = "auto",
    min_score: float | None = 0.985,
    scalar: bool = False,
    max_rounds: int = 3,
    prune_width: bool = True,
    compact: bool = True,
    layers: tuple[int, int] | list[int] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    ref_logits: torch.Tensor | None = None,
    ref_hidden: torch.Tensor | None = None,
    ref_reads: torch.Tensor | None = None,
    x_val: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Simplified:
    """Mechanistically simplify a bTGA, Hybrid, or bGDN etaoin listing to a sparse canonical form.

    Fidelity guards (all active constraints must hold against the ORIGINAL listing — or optional
    external `ref_logits`/`ref_hidden` — on `x`):
    - `max_kl`: maximum mean `KL(p_ref || p_new)` in nats (ignored when `scalar=True` or `None`).
    - `max_tail_kl`: maximum worst-1% mean KL (`CVaR_99`) in nats; `'auto'` scales as `20 * max_kl`
      (`None` disables; ignored when `scalar=True`).
    - `min_score`: minimum `1 - RMSE/sd` fidelity for scalar regression (`scalar=True`).
    - `max_rounds`: maximum number of structural rounds (2a–4a) before final Stage 4b sparsification
      and Stage 4c width compaction. Round 0 uses a conservative `0.70` round budget when `max_rounds > 1`
      (`0.95` on subsequent rounds or `max_rounds == 1`), and Stage 4b runs once after the structural
      loop converges so weight zeroing never starves later rounds of unit-drop headroom.
    - `prune_width`: when True (default), permutes active residual slots to `0..k-1` and shrinks
      `d -> k` with exact `sqrt(d / k)` read/router rescaling for minimal-width `.etaoin`
      (automatically skipped when `inject_resid` or `layers` is provided so residual coordinates stay aligned).
    - `compact`: when True (default), compacts live heads/units to contiguous indices `0, 1, ...` in
      Stage 4b (automatically forced `False` whenever `inject_resid` is provided so peeled unit
      indices never shift).
    - `layers`: optional `(lo, hi)` half-open layer range (2-tuple) or explicit list of layer indices
      restricting all pruning/dropping/merging/sparsification stages to those target layers while
      preserving all other layers and IO weights untouched.
    - `inject_resid`: optional `{(layer, "attn"|"mlp"): tensor}` residual injections kept live during
      every evaluation (e.g. committed `peel.py` bridges during mid-loop remainder simplification).
    - `ref_logits` / `ref_hidden`: optional external reference outputs/post-norm hidden states to
      measure KL / scalar score against instead of `lst`'s own initial outputs.
    - `x_val`: optional held-out validation batch; when provided, evaluates `lst` vs. final `out`
      on `x_val` and records `val_score` (scalar) or `val_kl`/`val_tail_kl` (classification) in `report`.
    - `dtype`/`device`: compute backend for candidate evaluation & RelP (defaults to `float32` on
      `x.device`; pass `device="auto"`/`"mps"`/`"cuda"` for GPU acceleration).
    """
    if any(ly.mixer == "bkda" for ly in lst.layers):
        raise NotImplementedError("simplify does not yet support bkda layers (waiting on RelP support)")
    scalar = bool(scalar or lst.out == 1)
    eff_tail_kl = None if scalar else resolve_tail_kl(max_kl, max_tail_kl)
    dev, dt = _resolve_device_dtype(lst, x, device, dtype)
    layer_set: set[int] | None = None
    if layers is not None:
        if isinstance(layers, tuple) and len(layers) == 2:
            layer_set = {l for l in range(int(layers[0]), int(layers[1])) if 0 <= l < lst.n_layers}
        else:
            layer_set = {int(l) for l in layers if 0 <= int(l) < lst.n_layers}

    ev = _FastEval(
        lst,
        x,
        max_kl=max_kl,
        max_tail_kl=eff_tail_kl,
        min_score=min_score,
        scalar=scalar,
        device=dev,
        dtype=dt,
        inject_resid=inject_resid,
        ref_logits=ref_logits,
        ref_hidden=ref_hidden,
        ref_reads=ref_reads,
    )
    has_inject = ev.inject_resid is not None
    eff_compact = bool(compact and not has_inject)
    io_stats_cache: dict[int, tuple[np.ndarray, int, np.ndarray]] = {}
    raw_stats = listing_stats(lst, _io_cache=io_stats_cache)
    stages: list[dict] = []

    def record(name: str, cur: Listing) -> dict[str, int]:
        sc, mkl, tkl = ev.current_metrics(cur)
        st = listing_stats(cur, _io_cache=io_stats_cache)
        row: dict = {"stage": name, **st}
        if scalar:
            row["score"] = sc
        else:
            row["kl"] = mkl
            row["tail_kl"] = tkl
        stages.append(row)
        return st

    # Stage 0: Exact gauge canonicalization (0-loss in FP32/FP64; gated under BF16/FP16 or strict/tight budgets)
    low_prec = dt in (torch.bfloat16, torch.float16)
    strict_gate = (
        low_prec
        or (max_kl is not None and (max_kl <= 0.0 or max_kl < 1e-4))
        or (eff_tail_kl is not None and (eff_tail_kl <= 0.0 or eff_tail_kl < 1e-4))
        or (min_score is not None and min_score >= 1.0)
        or (scalar and min_score is not None and (1.0 - min_score) < 1e-4)
        or (ref_logits is not None)
        or (ref_hidden is not None)
    )
    cand_0 = canonicalize_gauge(
        lst,
        center_reads=(layer_set is None and not scalar),
        rescale=(not low_prec),
        _copy_io=False,
        layers=layer_set,
    )
    if strict_gate:
        if ev._chunked_kl:
            ev.release_prep(drop_io=False)
        if ev.check(cand_0, frac=1.0):
            ev.set_current(cand_0)
            out = cand_0
        else:
            out = lst
    else:
        out = cand_0
        if out is not lst:
            ev.set_current(out)
    record("0_canonicalize", out)

    def _stats_key(st: dict[str, int]) -> tuple[int, int, int, int, int, int]:
        return (st["layers"], st["heads"], st["units"], st["b_nnz"], st["slots"], st["nnz"])

    # Iterative structural simplification loop (Stages 1–4a) until (layers, heads, units, b_nnz, slots, nnz)
    # converges, followed by a single final Stage 4b weight-sparsification + compaction pass so weight zeroing
    # never starves later structural rounds of KL/tail-KL headroom.
    n_rounds = max(1, max_rounds)
    rounds_run = 0
    for rnd in range(n_rounds):
        if layer_set is not None and not layer_set:
            break
        rounds_run = rnd + 1
        before = listing_stats(out, _io_cache=io_stats_cache)
        key_before = _stats_key(before)

        f_round = 0.70 if (rnd == 0 and n_rounds > 1) else 0.95
        f_coarse = 0.02 if rnd == 0 else 0.50
        tag = f"r{rnd + 1}"

        step_kl_cap = (
            (0.01 * max_kl)
            if (rnd == 0 and max_kl is not None and not scalar)
            else None
        )
        ok_coarse = ev.bind(f_coarse, max_step_kl=step_kl_cap)
        ok_round = ev.bind(f_round)

        # Stage 1: RelP attribution (reuses GPU weights via PreparedListing)
        scores = relp_attribution(
            out,
            ev.x,
            scalar=scalar,
            dtype=dt,
            device=dev,
            prepared=ev.ensure_prep(out, logits_only=True),
            inject_resid=ev.inject_resid,
        )
        scores_key = key_before

        # Stage 2a: Coarse drop (pos -> sublayers -> uniform bTGA heads -> dead heads -> routers)
        before_2a = out
        router_failed_cache: dict[tuple[int | None, str, bytes], float] = {}
        out = _stage_coarse_drop(out, scores, ok_coarse, layer_set=layer_set)
        out = _simplify_routers(out, ev.x, ok_coarse, failed_cache=router_failed_cache, layer_set=layer_set)
        st_2a = record(f"{tag}_2a_coarse_drop", out)
        after_2a = out

        # Stage 2b: Per-sublayer RelP unit drop (MLP, K, Q, B_h wires, OV)
        # Drop any Stage 2a `cur_run` & bank cache unconditionally before re-RelP / Stage 2b.
        ev.invalidate_run()
        if out is not before_2a:
            scores = relp_attribution(
                out,
                ev.x,
                scalar=scalar,
                dtype=dt,
                device=dev,
                prepared=ev.ensure_prep(out, logits_only=True),
                inject_resid=ev.inject_resid,
            )
            scores_key = _stats_key(st_2a)
        if rnd == 0:
            if layer_set is not None:
                target_ls = sorted(layer_set)
                if len(target_ls) > 1:
                    rank = {li: idx for idx, li in enumerate(target_ls)}
                    r0_layer_frac = lambda l, _r=rank, _nl=len(target_ls), _fr=f_round: (
                        0.25 + 0.75 * (_r[l] + 1) / _nl
                    ) * _fr
                else:
                    r0_layer_frac = None
            elif out.n_layers > 1:
                n_layers_out = out.n_layers
                r0_layer_frac = lambda l, _nl=n_layers_out, _fr=f_round: (
                    0.25 + 0.75 * (l + 1) / _nl
                ) * _fr
            else:
                r0_layer_frac = None
        else:
            r0_layer_frac = None
        out = _stage_unit_drop(
            out,
            ev.x,
            scores,
            ok_round,
            probe_last=(rnd > 0),
            layer_set=layer_set,
            layer_frac_fn=r0_layer_frac,
        )
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant K, constant-open OV/MLP, constant Q/V/up,
        # gamma≈1, collinear SwiGLU, bGDN constant alpha/beta & single-tap convs, and routers)
        nxt = _stage_snap_units(out, ev.x, ok_round, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            if ev.cur_lst is not out:
                ev.set_current(out)
        if out is not after_2a:
            router_failed_cache.clear()
        out = _simplify_routers(out, ev.x, ok_round, failed_cache=router_failed_cache, layer_set=layer_set)
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        nxt = _stage_realign_subsets(out, ev.x, ok_round, allow_same_rank=(rnd == 0), layer_set=layer_set)
        if nxt is not out:
            out = nxt
            if ev.cur_lst is not out:
                ev.set_current(out)
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge on bTGA & bGDN layers
        nxt = _stage_merge_heads(out, ev.x, ok_round, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            if ev.cur_lst is not out:
                ev.set_current(out)
        st_3c = record(f"{tag}_3c_merge_heads", out)
        key_3c = _stats_key(st_3c)

        # Stage 3d: Within-head OV / K / Q merges, cross-head OV merges, and within-layer MLP merges
        # Drop any Stage 3c `cur_run` & bank cache unconditionally before re-RelP / Stage 3d.
        ev.invalidate_run()
        if key_3c != scores_key:
            scores = relp_attribution(
                out,
                ev.x,
                scalar=scalar,
                dtype=dt,
                device=dev,
                prepared=ev.ensure_prep(out, logits_only=True),
                inject_resid=ev.inject_resid,
            )
            scores_key = key_3c
        nxt = _stage_merge_units(out, ev.x, ok_round, scores=scores, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            if ev.cur_lst is not out:
                ev.set_current(out)
        st_3d = record(f"{tag}_3d_merge_units", out)

        # Stage 4a: RelP-weighted reframe, downstream-nullspace write pruning & dead-slot elimination
        # (Skip coordinate reframing when external `inject_resid` bridges or `layers` band is live.)
        key_3d = _stats_key(st_3d)
        if not has_inject and layer_set is None:
            if key_3d != scores_key:
                ev.invalidate_run()
                scores = relp_attribution(
                    out,
                    ev.x,
                    scalar=scalar,
                    dtype=dt,
                    device=dev,
                    prepared=ev.ensure_prep(out, logits_only=True),
                    inject_resid=ev.inject_resid,
                )
                scores_key = key_3d
            out = _stage_reframe_slots(
                out,
                ev.x,
                ok_round,
                force_reframe=(rnd == 0),
                scores=scores,
                probe_last=(rnd > 0),
                io_cache=io_stats_cache,
            )
        out = _prune_downstream_nullspace_writes(out, ok_round, layer_set=layer_set)
        after = record(f"{tag}_4a_reframe_slots", out)

        key_after = _stats_key(after)
        # Always allow Round 1 (`f_round = 0.95`, `f_coarse = 0.50`) after Round 0's conservative budget.
        if rnd > 0 and key_after >= key_before:
            break

    # Final Stage 4b weight sparsification & index compaction (runs once after structural convergence),
    # followed by final nullspace write cleanup and Stage 4c minimal-width residual pruning (`d -> k`).
    ok_final = ev.bind(1.0)
    if layer_set is None or layer_set:
        ev.invalidate_run()
        out = _stage_sparsify_compact(out, ok_final, compact=eff_compact, layer_set=layer_set)
        if ev.cur_lst is not out or ev._metrics_stale:
            ev.cur_lst = out
            ev.cur_prep = None
            ev.invalidate_run()
            ev.cur_logits = None
            ev.cur_hidden = None
            ev._metrics_stale = True
        record("4b_sparsify_compact", out)
    out = _prune_downstream_nullspace_writes(out, ok_final, layer_set=layer_set)
    if prune_width and not has_inject and layer_set is None:
        out = _prune_width_d(out, ev.x, ok_final)
        record("4c_prune_width", out)

    final_score, final_kl, final_tail = ev.current_metrics(out)
    final_stats = listing_stats(out, _io_cache=io_stats_cache)
    logit_mae, logit_max = ev.final_logit_diff(out)
    report = {
        "max_kl": None if scalar else max_kl,
        "max_tail_kl": eff_tail_kl,
        "min_score": min_score if scalar else None,
        "metric": "1 - RMSE/sd" if scalar else "kl",
        "kl": final_kl,
        "tail_kl": final_tail,
        "score": final_score,
        "logit_mae": logit_mae,
        "logit_max": logit_max,
        "rounds": rounds_run,
        "raw": raw_stats,
        "simplified": final_stats,
        "stages": stages,
    }
    if x_val is not None:
        xv = x_val.to(dev) if x_val.device != dev else x_val
        chunked_kl = ev._chunked_kl
        if chunked_kl:
            ev.invalidate_run()
            ev.release_prep(drop_io=True)
            # Release all references to `ev` (including closure/BoundOk refs) BEFORE uploading `ev_val`.
            del ok_final, record
            ok_coarse = ok_mid = ok_late = None
            del ev
            ev_val = _FastEval(
                lst,
                xv,
                max_kl=max_kl,
                max_tail_kl=eff_tail_kl,
                min_score=min_score,
                scalar=False,
                device=dev,
                dtype=dt,
            )
            ev_val.release_prep(drop_io=True)
            _, val_kl, val_tail_kl = ev_val.current_metrics(out)
            del ev_val
            report["val_kl"] = val_kl
            report["val_tail_kl"] = val_tail_kl
        else:
            ref_val = interpret(lst, xv, logits_only=True, dtype=dt, device=dev).logits
            out_val = interpret(
                out, xv, logits_only=True, prepared=ev.ensure_prep(out, logits_only=True)
            ).logits
            if scalar:
                report["val_score"] = scalar_score(ref_val, out_val)
            else:
                val_kl, val_tail_kl = kl_divergence(ref_val, out_val)
                report["val_kl"] = val_kl
                report["val_tail_kl"] = val_tail_kl
    return Simplified(listing=out, report=report)


def simplify_model(
    model,
    *,
    n_samples: int | None = None,
    max_kl: float | None = 0.05,
    max_tail_kl: float | str | None = "auto",
    min_score: float | None = 0.985,
    prune_width: bool = True,
    x: torch.Tensor | None = None,
    x_val: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[Simplified, torch.Tensor]:
    """Disassemble and simplify a bTGA, Hybrid, or bGDN checkpoint on task inputs."""
    cfg = model.cfg
    n_cal = default_cal_samples(cfg) if n_samples is None else n_samples
    x = frame.inputs(cfg, n_cal) if x is None else x
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    res = simplify(
        lst,
        x,
        max_kl=max_kl,
        max_tail_kl=max_tail_kl,
        min_score=min_score,
        scalar=(cfg.task_type == "scalar"),
        prune_width=prune_width,
        x_val=x_val,
        dtype=dtype,
        device=device,
    )
    return res, x

