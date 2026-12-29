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

from .bgdn_drop import _drop_units_with_mean_absorb, _fold_bgdn_const_alpha, _folded_bgdn_dt_bias, _prune_bgdn_controls_and_convs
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
    _bisect_step_tol,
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
    _eye_row,
    _finalize_stage_gauge,
    _head_alive,
    _is_snapped_open_gate,
    _mixer_alive,
    _norm_resid,
    _prune_bgdn_ov_layer,
    _prune_k_head,
    _prune_q_head,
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
    tv_tol: float = 0.06,
    max_rounds: int = 3,
    prune_width: bool = True,
    compact: bool = True,
    layers: tuple[int, int] | list[int] | None = None,
    coarse_frac_r0: float | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    ref_logits: torch.Tensor | None = None,
    ref_hidden: torch.Tensor | None = None,
    ref_reads: torch.Tensor | None = None,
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
    - `prune_width`: when True (default), permutes active residual slots to `0..k-1` and shrinks
      `d -> k` with exact `sqrt(d / k)` read/router rescaling for minimal-width `.etaoin`
      (automatically skipped when `inject_resid` or `layers` is provided so residual coordinates stay aligned).
    - `compact`: when True (default), compacts live heads/units to contiguous indices `0, 1, ...` in
      Stage 4b (automatically forced `False` whenever `inject_resid` is provided so peeled unit
      indices never shift).
    - `layers`: optional `(lo, hi)` half-open layer range (2-tuple) or explicit list of layer indices
      restricting all pruning/dropping/merging/sparsification stages to those target layers while
      preserving all other layers and IO weights untouched.
    - `coarse_frac_r0`: optional Round-0 coarse-drop budget fraction (default `None` preserves `0.02`
      with conservative `0.01 * max_kl` step cap; pass e.g. `0.50` for aggressive single-round drop).
    - `inject_resid`: optional `{(layer, "attn"|"mlp"): tensor}` residual injections kept live during
      every evaluation (e.g. committed `peel.py` bridges during mid-loop remainder simplification).
    - `ref_logits` / `ref_hidden`: optional external reference outputs/post-norm hidden states to
      measure KL / scalar score against instead of `lst`'s own initial outputs.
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

    # Stage 0: Exact gauge canonicalization (0-loss)
    out = canonicalize_gauge(lst, center_reads=(layer_set is None), _copy_io=False, layers=layer_set)
    ev.cur_lst = out
    ev.cur_prep = None
    # Canonicalization changes per-unit gauges (v/up norms, signs, B_h perms), so invalidate
    # per-layer unit caches while preserving exact residuals and logits!
    ev.cur_layer_valid_upto = -1
    record("0_canonicalize", out)

    # Iterative simplification loop until (units, b_nnz, slots, nnz) converges
    rounds_run = 0
    for rnd in range(max(1, max_rounds)):
        if layer_set is not None and not layer_set:
            break
        rounds_run = rnd + 1
        before = listing_stats(out, _io_cache=io_stats_cache)
        key_before = (before["units"], before["b_nnz"], before["slots"], before["nnz"])

        f_coarse = (0.02 if coarse_frac_r0 is None else float(coarse_frac_r0)) if rnd == 0 else 0.95
        f_mid = 0.8 if rnd == 0 else 0.95
        f_late = 0.95
        tag = f"r{rnd + 1}"

        step_kl_cap = (
            (0.01 * max_kl)
            if (rnd == 0 and coarse_frac_r0 is None and max_kl is not None and not scalar)
            else None
        )
        ok_coarse = ev.bind(f_coarse, max_step_kl=step_kl_cap)
        ok_mid = ev.bind(f_mid)
        ok_late = ev.bind(f_late)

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
        router_failed_cache: dict[tuple[int | None, str, bytes], float] = {}
        out = _stage_coarse_drop(out, scores, ok_coarse, layer_set=layer_set)
        out = _simplify_routers(out, ev.x, ok_coarse, failed_cache=router_failed_cache, layer_set=layer_set)
        st_2a = record(f"{tag}_2a_coarse_drop", out)

        # Stage 2b: Per-sublayer RelP unit drop (MLP, K, Q, B_h wires, OV)
        if st_2a["units"] != before["units"]:
            # M7: drop cached `cur_run` & bank cache BEFORE re-RelP so old activations don't overlap!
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
            scores_key = (st_2a["units"], st_2a["b_nnz"], st_2a["slots"], st_2a["nnz"])
        out = _stage_unit_drop(out, ev.x, scores, ok_mid, probe_last=(rnd > 0), layer_set=layer_set)
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant K, constant-open OV/MLP, constant Q/V/up,
        # gamma≈1, collinear SwiGLU, bGDN constant alpha/beta & single-tap convs, and routers)
        nxt = _stage_snap_units(out, ev.x, ok_mid, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
            ev.cur_layer_valid_upto = -1
        out = _simplify_routers(out, ev.x, ok_mid, failed_cache=router_failed_cache, layer_set=layer_set)
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        nxt = _stage_realign_subsets(out, ev.x, ok_mid, allow_same_rank=(rnd == 0), layer_set=layer_set)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
            ev.cur_layer_valid_upto = -1
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge on bTGA & bGDN layers
        nxt = _stage_merge_heads(out, ev.x, ok_mid, tv_tol=tv_tol, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
            ev.cur_layer_valid_upto = -1
        record(f"{tag}_3c_merge_heads", out)

        # Stage 3d: Within-head OV / K / Q merges, cross-head OV merges, and within-layer MLP merges
        nxt = _stage_merge_units(out, ev.x, ok_mid, layer_set=layer_set)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
            ev.cur_layer_valid_upto = -1
        st_3d = record(f"{tag}_3d_merge_units", out)

        # Stage 4a: RelP-weighted reframe, downstream-nullspace write pruning & dead-slot elimination
        # (Skip coordinate reframing when external `inject_resid` bridges or `layers` band is live.)
        key_3d = (st_3d["units"], st_3d["b_nnz"], st_3d["slots"], st_3d["nnz"])
        if not has_inject and layer_set is None:
            out = _stage_reframe_slots(
                out,
                ev.x,
                ok_late,
                force_reframe=(rnd == 0),
                scores=scores if key_3d == scores_key else None,
                probe_last=(rnd > 0),
                io_cache=io_stats_cache,
            )
        out = _prune_downstream_nullspace_writes(out, ok_late, layer_set=layer_set)
        record(f"{tag}_4a_reframe_slots", out)

        # Stage 4b: Weight sparsification & optional exact index compaction
        ev.invalidate_run()
        out = _stage_sparsify_compact(out, ok_late, compact=eff_compact, layer_set=layer_set)
        ev.cur_lst = out
        ev.cur_prep = None
        ev.invalidate_run()
        ev.cur_logits = None
        ev.cur_hidden = None
        ev._metrics_stale = True
        after = record(f"{tag}_4b_sparsify_compact", out)

        key_after = (after["units"], after["b_nnz"], after["slots"], after["nnz"])
        # Always allow Round 1 (`f_coarse = 0.95`) after Round 0's conservative `f_coarse = 0.02`!
        if rnd > 0 and key_after >= key_before:
            break

    # Final nullspace write cleanup (catches writes newly orphaned by final round's 4b sparsification)
    # followed by Stage 4c minimal-width residual pruning (`d -> k`, skipped when `inject_resid` or `layers` is live)
    ok_final = ev.bind(1.0)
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
        dtype=dtype,
        device=device,
    )
    return res, x

