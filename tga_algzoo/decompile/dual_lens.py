"""Stage 2B Dual S/R-Lens & representation lifter pass and KL compat wrappers."""

from __future__ import annotations

import copy
import math
import re
import time
import weakref
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from rslens import kl as rslens_kl

from .. import shrdlu
from ..analysis import lens
from ..etaoin import asm, interp
from ..shrdlu import opt as shrdlu_opt
from .ledger import (
    DecompileConfig,
    DecompileResult,
    LedgerStream,
    _CircuitEntry,
    _build_rep_graph,
    _concat_br_objs,
    _corr,
    _fit_linear_proj,
    _hole_expr,
    _in_set_expr,
    _make_program,
    _normalize_kind,
    _r2_multi,
    _round_clean,
    _score_copy_expr,
    _score_sum_expr,
    _score_vote_expr,
    _slice_br_run,
    _tok_lit,
)
from .lifters.bgdn import _sim_latch_val
from .lifters.btga import _detect_btga_induction_gating, _strict_past_kv_match
from .lifters.context import _chunked_ema_scan_torch, _top_eigvecs_subspace_iter
from .lifters.mlp import _lift_bos_anchor_banks
from .lifters import (
    LiftContext,
    _batch_sharp_dvecs,
    _bin_pos_r2,
    _build_ordered_token_families,
    _build_structural_token_classes,
    _cluster_cosine_fast,
    _conv_lag_unit,
    _detect_value_manifold,
    _excess_kurtosis,
    _extract_slens_peaks_batch,
    _fast_isin,
    _filter_downstream_inject,
    _gloss_tokens,
    _head_bank_dof,
    _heldout_r2_1d,
    _lag_arr,
    _last_match_or_bos,
    _lift_bgdn_conv_circuits,
    _lift_bgdn_multislot_kv,
    _lift_btga_routing_circuits,
    _lift_polysemantic_branches,
    _lift_rlens_draft_refinement,
    _lift_router_circuits,
    _lift_split_swiglu_circuits,
    _lift_subspace_coop_banks,
    _make_isin_lut,
    _mlp_unit_dof,
    _ov_unit_dof,
    _prepare_ordered_families,
    _qk_pair_dof,
    _r_read_batch_tensor_for_layer,
    _resolve_tokenizer_io,
    _run_single_site_delta_chunk,
    _select_sharp_targets_batch,
    _sim_accum_decay,
    _slug_name,
    _spectral_s_read_tokens_batch,
    _tok_label,
    _top_firing_tokens,
    _try_single_site_delta_spec,
    _unit_dof_by_name,
    _unsigned_r2_1d,
)


EPS = asm.EPS


@torch.no_grad()
def _as_bool_mask(mask: np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        return mask
    return torch.as_tensor(np.asarray(mask, dtype=bool), dtype=torch.bool)


@torch.no_grad()
def _scalar_div_vec(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    ref_var: float | None = None,
) -> torch.Tensor:
    """Per-position variance-normalized MSE ``(y_ref - y_cand)^2 / (2 * var(y_ref))`` for ``out == 1``."""
    y_ref = ref_logits.detach().float().reshape(-1)
    y_cand = cand_logits.detach().to(device=y_ref.device, dtype=torch.float32).reshape(-1)
    if int(y_ref.numel()) != int(y_cand.numel()):
        raise ValueError(
            f"scalar divergence size mismatch: ref={int(y_ref.numel())}, cand={int(y_cand.numel())}"
        )
    if int(y_ref.numel()) == 0:
        return y_ref.new_empty(0)
    if ref_var is None:
        v_s = max(float(y_ref.var(unbiased=False).item()), 1e-8)
    else:
        v_s = max(float(ref_var), 1e-8)
    return (y_ref - y_cand).square() / (2.0 * v_s)


@torch.no_grad()
def _scalar_kl_stats(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    ref_var: float | None = None,
    tail_q: float = 0.99,
) -> tuple[float, float]:
    """Return ``(mean_div, tail_div)`` for scalar (``out == 1``) regression outputs."""
    kv = _scalar_div_vec(ref_logits, cand_logits, ref_var=ref_var)
    if pos_mask is not None:
        m = pos_mask.detach().to(device=kv.device, dtype=torch.bool).reshape(-1)
        if int(m.numel()) != int(kv.numel()):
            raise ValueError(f"pos_mask size {int(m.numel())} does not match position count {int(kv.numel())}")
        kv = kv[m]
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0
    k_top = max(1, int(math.ceil((1.0 - float(tail_q)) * n_tok)))
    mean_v = float(kv.mean().item())
    tail_v = float(kv.topk(k_top, sorted=False).values.mean().item())
    return max(0.0, mean_v), max(0.0, tail_v)


@torch.no_grad()
def _scalar_kl_on_off_masked(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    ref_var: float | None = None,
    tail_q: float = 0.99,
) -> tuple[float, float, float, float]:
    """Return ``(div_all, tail_all, div_on, div_off)`` for scalar (``out == 1``) regression outputs."""
    kv = _scalar_div_vec(ref_logits, cand_logits, ref_var=ref_var)
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = active_mask.detach().to(device=kv.device, dtype=torch.bool).reshape(-1)
    if int(m.numel()) != n_tok:
        raise ValueError(f"active_mask size {int(m.numel())} does not match position count {n_tok}")
    k_top = max(1, int(math.ceil((1.0 - float(tail_q)) * n_tok)))
    div_all = max(0.0, float(kv.mean().item()))
    tail_all = max(0.0, float(kv.topk(k_top, sorted=False).values.mean().item()))
    n_on = int(m.sum().item())
    n_off = n_tok - n_on
    if n_on == 0 or n_off == 0:
        return div_all, tail_all, div_all, div_all
    div_on = max(0.0, float(kv[m].mean().item()))
    div_off = max(0.0, float(kv[~m].mean().item()))
    return div_all, tail_all, div_on, div_off


@torch.no_grad()
def _kl_on_off_from_vec(
    kl_vec: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[float, float]:
    """Return ``(kl_on, kl_off)`` from a 1D per-position divergence vector ``[N]`` in ``O(N)``."""
    kv = kl_vec.detach().reshape(-1)
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0
    m = active_mask.detach().to(device=kv.device, dtype=torch.bool).reshape(-1)
    if int(m.numel()) != n_tok:
        raise ValueError(f"active_mask size {int(m.numel())} does not match position count {n_tok}")
    n_on = int(m.sum().item())
    n_off = n_tok - n_on
    kv_acc = kv if kv.device.type == "mps" else kv.double()
    if n_on == 0 or n_off == 0:
        kl_all = float(kv_acc.mean().item())
        kl_all = max(0.0, kl_all) if math.isfinite(kl_all) else kl_all
        return kl_all, kl_all
    sum_on = float(torch.where(m, kv_acc, 0.0).sum().item())
    sum_off = float(torch.where(m, 0.0, kv_acc).sum().item())
    kl_on = max(0.0, sum_on / n_on) if math.isfinite(sum_on) else (sum_on / n_on)
    kl_off = max(0.0, sum_off / n_off) if math.isfinite(sum_off) else (sum_off / n_off)
    return kl_on, kl_off


def _bank_readout_weight(
    routing_block_size: int,
    rs_lenses: lens.RSLenses | None,
    layer: int,
) -> float:
    """Return mean Block AttnRes weight from `layer`'s bank into final readout."""
    if routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
        return 1.0
    bi = 1 + (layer // routing_block_size)
    return float(rs_lenses.mean_readout_rw[bi]) if 0 <= bi < len(rs_lenses.mean_readout_rw) else 1.0


def _bank_route_weight(
    routing_block_size: int,
    rs_lenses: lens.RSLenses | None,
    src_layer: int,
    dst_layer: int,
    dst_sub: str,
) -> float:
    """Return mean Block AttnRes weight from `src_layer`'s bank into `(dst_layer, dst_sub)`."""
    if routing_block_size <= 0 or rs_lenses is None:
        return 1.0
    if dst_sub == "readout":
        return _bank_readout_weight(routing_block_size, rs_lenses, src_layer)
    src_bi = 1 + (src_layer // routing_block_size)
    dst_bi = 1 + (dst_layer // routing_block_size)
    if src_bi == dst_bi:
        return 1.0  # same partial block
    rw_arr = (
        getattr(rs_lenses, "mean_attn_rw", None)
        if dst_sub == "attn"
        else getattr(rs_lenses, "mean_mlp_rw", None)
    )
    if rw_arr is None or dst_layer >= len(rw_arr) or rw_arr[dst_layer] is None:
        return 1.0
    w_vec = rw_arr[dst_layer]
    return float(w_vec[src_bi]) if 0 <= src_bi < len(w_vec) else 1.0


@torch.no_grad()
def _kl_stats(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    pos_mask: torch.Tensor | np.ndarray | None = None,
    *,
    need_tail: bool = True,
    base_lse: torch.Tensor | None = None,
    pos_chunk: int = 256,
) -> tuple[float, float]:
    mask_t = _as_bool_mask(pos_mask)
    if ref_logits.shape[-1] == 1:
        return _scalar_kl_stats(ref_logits, cand_logits, pos_mask=mask_t)
    return rslens_kl.kl_stats(
        ref_logits, cand_logits, ref_lse=base_lse, pos_mask=mask_t, pos_chunk=pos_chunk
    )


@torch.no_grad()
def _kl_on_off_masked(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    mask_np: np.ndarray | torch.Tensor,
    *,
    base_lse: torch.Tensor | None = None,
    pos_chunk: int = 1024,
) -> tuple[float, float]:
    mask_t = _as_bool_mask(mask_np)
    assert mask_t is not None
    if ref_logits.shape[-1] == 1:
        _, _, kl_on, kl_off = _scalar_kl_on_off_masked(ref_logits, cand_logits, mask_t)
        return kl_on, kl_off
    _, _, kl_on, kl_off = rslens_kl.kl_on_off_masked(
        ref_logits, cand_logits, mask_t, ref_lse=base_lse, pos_chunk=pos_chunk
    )
    return kl_on, kl_off


def _eval_chunk_size(
    cfg_chunk_size: int,
    B: int,
    T: int,
    L: int,
    layer_range: tuple[int, int] | None,
    dev: torch.device,
) -> tuple[int, bool]:
    """Compute `(cs_eval, keep_on_dev)` with token-budget capping when not `keep_on_dev`."""
    keep_on_dev = (dev.type in ("cuda", "mps")) and (B * T <= 8192)
    cs_eval = max(1, int(cfg_chunk_size))
    if not keep_on_dev:
        tok_cap_cs = max(1, (4096 if (layer_range is None and L >= 12) else 8192) // max(1, T))
        cs_eval = max(1, min(cs_eval, tok_cap_cs))
    return cs_eval, keep_on_dev


def _filter_pure_induction_channels(
    chs: list[int],
    ov_tr_h: np.ndarray,
    eff_has_ind_tr: np.ndarray,
    *,
    min_on_off_ratio: float = 2.0,
    min_var_share: float = 0.25,
) -> list[int]:
    """Filter candidate induction OV channels to keep induction-dedicated channels that stay quiet off-induction.

    Separates pure induction channels from polysemantic BOS-sink channels so the latter stay unclaimed
    for their own circuits instead of inflating inactive residual variance.
    """
    if not chs:
        return []
    n_on = int(eff_has_ind_tr.sum())
    n_off = int((~eff_has_ind_tr).sum())
    if n_on == 0 or n_off == 0:
        return list(chs)
    sq = ov_tr_h[:, :, chs].astype(np.float64, copy=False) ** 2
    sq_all = sq.sum(axis=(0, 1))
    sq_on = sq[eff_has_ind_tr].sum(axis=0)
    sq_off = np.maximum(0.0, sq_all - sq_on)
    var_share = sq_on / np.maximum(sq_all, 1e-12)
    mean_sq_on = sq_on / float(n_on)
    mean_sq_off = sq_off / float(n_off)
    on_off_ratio = mean_sq_on / np.maximum(mean_sq_off, 1e-12)
    return [
        chs[i]
        for i in range(len(chs))
        if float(on_off_ratio[i]) >= min_on_off_ratio
        and (float(var_share[i]) >= min_var_share or float(on_off_ratio[i]) >= 5.0)
    ]


_RESERVED_SHRDLU_NAMES: frozenset[str] = frozenset(
    {
        "in", "out", "pos", "x", "n", "lg", "draft", "top", "draft-margin", "draft-entropy", "uniform",
        "define", "define-syntax", "let", "let*", "if", "if~", "and", "not",
        "+", "-", "*", "/", "div", "%", "max", "real", "int",
        "vec", "vec-of", "len", "ref", "at", "attend", "attend~",
        "prev", "scan", "scan~", "scan-dict", "scan-dict~", "scan-group",
        "paired?", "domain", "argmax", "else", "?", "from", "type",
        "btga", "hybrid", "bgdn", "val", "readout", "blocks", "tokenizer",
        "bidirectional", "ape", "s3-mul", "d4-mul", "mod+",
    }
    | set(shrdlu._MACRO_FORMS)
    | set(shrdlu._CMP_OPS)
    | set(shrdlu._SOFT_CMP_OPS)
    | set(shrdlu._FOLD_OPS)
)


def _lift_dual_lens_pass(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    relp_s: float,
    lens_s: float,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    layer_range: tuple[int, int] | None = None,
    t_start: float = 0.0,
    simp_stats: dict[str, Any] | None = None,
    seed_streams: dict[str, LedgerStream] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    prepared: interp.PreparedListing | None = None,
    base_run: interp.Run | None = None,
    base_logits_tr: torch.Tensor | None = None,
    base_logits_val: torch.Tensor | None = None,
    shared_io: dict[str, Any] | None = None,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    router_importance: dict[str, Any] | None = None,
) -> DecompileResult:
    """Fused RelP-driven Dual S/R-Lens & Representation unit-circuit lifter (Unified Stage 2B, v4)."""
    tok_id, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_lits = bool(tok_id and decode_token is not None)
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _tlit = lambda tid: _tok_lit(
        tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _vote_rule = lambda cond, tids, w, pol="boost", is_real=False, signed_real=False: _score_vote_expr(
        cond,
        tids,
        w,
        polarity=pol,
        stream_is_real=is_real,
        signed_real=signed_real,
        use_str=use_str_lits,
        decode_token=decode_token,
        encode_token=encode_token,
    )
    top_k_qk_heads = cfg.top_k_qk_heads
    top_k_btga_heads = cfg.top_k_btga_heads
    top_k_mlp_units = cfg.top_k_mlp_units
    skip_causal = bool(cfg.skip_local_causal)
    backbone_only = bool(getattr(cfg, "backbone_only", False))

    rng = np.random.default_rng(cfg.seed)
    x_dev = x.to(dev)
    B, T = x_dev.shape
    if B < 2:
        raise ValueError(f"_lift_dual_lens_pass requires B >= 2 for held-out train/val split, got B={B}")
    _normalized_last_to_all = False
    if lst.readout == "last" and base_run is None:
        lst = copy.copy(lst)
        lst.readout = "all"
        pm_last = torch.zeros((B, T), dtype=torch.bool, device=x_dev.device)
        pm_last[:, -1] = True
        pos_mask = pm_last if pos_mask is None else (pos_mask.to(x_dev.device).bool() & pm_last)
        prepared = None
        _normalized_last_to_all = True
    vs = B // 2
    x_tr_dev = x_dev[:vs]
    x_val = x_dev[vs:]
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    x_np = x.detach().cpu().numpy()
    x_tr, x_va = x_np[:vs], x_np[vs:]
    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    assert V is not None
    l_lo, l_hi = (0, L) if layer_range is None else (max(0, int(layer_range[0])), min(L, int(layer_range[1])))
    scan_all_eff = bool(scan_all_band_units) or (layer_range is not None and (l_hi - l_lo) <= 2)
    _in_layer_range = lambda l_i: l_lo <= l_i < l_hi
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)

    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    out_edges_by_source: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
        out_edges_by_source.setdefault(str(e["source"]), []).append(e)

    prep = prepared if prepared is not None else interp.prepare_listing(lst, dev, dt, logits_only=False)
    cs_eval, keep_on_dev = _eval_chunk_size(cfg.chunk_size, B, T, L, layer_range, dev)
    _use_hidden_kl = C >= 4096

    def _slice_override(ov_d: dict | None, s: int, e: int, n_tot: int) -> dict | None:
        if not ov_d:
            return ov_d
        out_d = {}
        for k, v in ov_d.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_tot:
                out_d[k] = v[s:e].to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            elif isinstance(v, torch.Tensor):
                out_d[k] = v.to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            else:
                out_d[k] = v
        return out_d

    inj_tr = _slice_override(inject_resid, 0, vs, B) if inject_resid else None
    inj_va = _slice_override(inject_resid, vs, B, B) if inject_resid else None

    # Precompute (or reuse via `shared_io`) W_U Gram `[d, d]` and persistent device-resident W_U/W_E!
    _io_key = (int(prep.reads.data_ptr()), int(prep.embed.data_ptr()), str(dev), str(dt))
    if shared_io is not None and shared_io.get("_key") == _io_key:
        W_U_dt = shared_io["W_U_dt"]
        W_E_dt = shared_io["W_E_dt"]
        W_U_dev = shared_io["W_U_dev"]
        W_E_dev = shared_io["W_E_dev"]
        G_U = shared_io["G_U"]
        W_U_np = shared_io["W_U_np"]
        wu_rms_col = shared_io["wu_rms_col"]
    else:
        W_U_dt = prep.reads
        W_E_dt = prep.embed
        W_U_dev = prep.reads.float()
        W_E_dev = prep.embed.float()
        G_U = (W_U_dev.T @ W_U_dev).detach().cpu().numpy().astype(np.float64)
        W_U_np = lst.reads.astype(np.float32)
        wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))
        if shared_io is not None:
            shared_io.clear()
            shared_io.update({
                "_key": _io_key,
                "W_U_dt": W_U_dt, "W_E_dt": W_E_dt,
                "W_U_dev": W_U_dev, "W_E_dev": W_E_dev,
                "G_U": G_U, "W_U_np": W_U_np, "wu_rms_col": wu_rms_col,
            })

    # Reuse caller-supplied `base_run` when available; otherwise run once with `defer_units=False`
    # and `return_hidden=_use_hidden_kl` so ZERO `[B, T, V]` logit tensor is EVER allocated when C >= 4096!
    base_hidden_tr: torch.Tensor | None = None
    base_hidden_val: torch.Tensor | None = None

    def _compute_nr_out(r_out_t: torch.Tensor) -> torch.Tensor:
        r_d = r_out_t.to(device=dev, dtype=dt)
        return F.rms_norm(r_d, (d,), None, EPS)

    owns_base_run = base_run is None
    if base_run is not None:
        if _use_hidden_kl:
            if base_logits_tr is not None and base_logits_tr.shape[-1] == d:
                base_hidden_tr = base_logits_tr
            elif "output" in base_run.resid:
                base_hidden_tr = _compute_nr_out(base_run.resid["output"][:vs])
            if base_logits_val is not None and base_logits_val.shape[-1] == d:
                base_hidden_val = base_logits_val
            elif "output" in base_run.resid:
                base_hidden_val = _compute_nr_out(base_run.resid["output"][vs:])
        else:
            if base_logits_tr is None:
                assert base_run.logits is not None
                base_logits_tr = base_run.logits[:vs]
            if base_logits_val is None:
                assert base_run.logits is not None
                base_logits_val = base_run.logits[vs:]
    else:
        # Unified key-dropping & CPU offload across BOTH unchunked (`B <= cs_eval`) and chunked paths!
        br_dev = dev if dev.type in ("cuda", "mps") else torch.device("cpu")
        _drop_layer_always = frozenset({"out_raw", "attn write", "mlp write", "out_raw_e2"})
        _drop_layer_btga_always = frozenset({"q_routed", "o"})
        _drop_layer_bgdn_always = frozenset({"q", "A"})
        _drop_layer_nonband = frozenset({"q", "q_routed", "k", "A", "o", "ov", "mlp", "alpha", "beta"})
        band_layers = frozenset(range(l_lo, l_hi)) if layer_range is not None else None

        def _offload_br(obj: Any, target_dev: torch.device) -> Any:
            if obj is None:
                return None
            if isinstance(obj, torch.Tensor):
                t_d = obj.detach()
                return t_d if t_d.device == target_dev else t_d.to(target_dev)
            if isinstance(obj, list):
                return [_offload_br(x_o, target_dev) for x_o in obj]
            if isinstance(obj, tuple):
                return tuple(_offload_br(x_o, target_dev) for x_o in obj)
            if isinstance(obj, dict):
                return {k_o: _offload_br(v_o, target_dev) for k_o, v_o in obj.items()}
            return obj

        if B <= cs_eval:
            r_full = interp.interpret(
                lst, x_dev, dtype=dt, device=dev, prepared=prep, defer_units=False,
                return_hidden=_use_hidden_kl,
                cache_layers=band_layers,
                drop_writes=True,
                inject_resid=_slice_override(inject_resid, 0, B, B) if inject_resid else None,
            )
            lg_f = r_full.logits.detach()
            if _use_hidden_kl:
                base_hidden_tr = lg_f[:vs].to(dev)
                base_hidden_val = lg_f[vs:].to(dev)
                base_logits_tr = None
                base_logits_val = None
                run_lg_stub = base_hidden_val
            else:
                elem_bytes = lg_f.element_size()
                n_c_lg = int(lg_f.shape[-1])
                val_lg_bytes = (B - vs) * T * n_c_lg * elem_bytes
                tr_lg_bytes = vs * T * n_c_lg * elem_bytes
                lg_val_dev = dev if (dev.type != "cpu" and val_lg_bytes <= 2_500_000_000) else torch.device("cpu")
                lg_tr_dev = dev if (dev.type != "cpu" and tr_lg_bytes <= 1_500_000_000) else torch.device("cpu")
                base_logits_tr = lg_f[:vs].to(lg_tr_dev)
                base_logits_val = lg_f[vs:].to(lg_val_dev)
                run_lg_stub = base_logits_val
            del lg_f

            res_all: dict[str, torch.Tensor] = {}
            for k_r in list(r_full.resid.keys()):
                v_r = r_full.resid.pop(k_r)
                if k_r.endswith(" write"):
                    continue
                res_all[k_r] = v_r.detach() if keep_on_dev else v_r.detach().cpu()

            ly_all: list[dict[str, Any]] = []
            for li in range(L):
                in_band_li = l_lo <= li < l_hi
                mx_li = lst.layers[li].mixer
                drop_mixer_li = (
                    _drop_layer_btga_always if mx_li == "btga"
                    else (_drop_layer_bgdn_always if mx_li == "bgdn" else frozenset())
                )
                src_li = r_full.layers[li]
                d_li: dict[str, Any] = {}
                for k_l in list(src_li.keys()):
                    v_l = src_li.pop(k_l)
                    if k_l in _drop_layer_always or k_l in drop_mixer_li or k_l.endswith(" write"):
                        continue
                    if (not in_band_li) and (k_l in _drop_layer_nonband):
                        continue
                    if isinstance(v_l, torch.Tensor):
                        d_li[k_l] = v_l.detach() if keep_on_dev else v_l.detach().cpu()
                    else:
                        d_li[k_l] = v_l
                ly_all.append(d_li)

            base_run = interp.Run(logits=run_lg_stub, resid=res_all, layers=ly_all, writes={}, units={})
            if lst.routing_block_size > 0:
                if getattr(r_full, "br_banks", None) is not None:
                    base_run.br_banks = _offload_br(r_full.br_banks, br_dev)
                if getattr(r_full, "br_state", None) is not None:
                    base_run.br_state = _offload_br(r_full.br_state, br_dev)
            del r_full
        else:
            # Chunked forward with immediate per-chunk CPU offload, unused-key dropping, and 1x-RAM cat!
            h_tr_parts: list[torch.Tensor] = []
            h_va_parts: list[torch.Tensor] = []
            tr_parts: list[torch.Tensor] = []
            va_parts: list[torch.Tensor] = []
            lg_val_dev: torch.device | None = None
            lg_tr_dev: torch.device | None = None
            res_parts: dict[str, list[torch.Tensor]] = {}
            ly_parts: list[dict[str, list[torch.Tensor]]] = [{} for _ in range(L)]
            ly_meta: list[dict[str, Any]] = [{} for _ in range(L)]
            br_banks_parts: list[Any] = []
            br_state_parts: list[Any] = []

            for s in range(0, B, cs_eval):
                e = min(B, s + cs_eval)
                r_sub = interp.interpret(
                    lst, x_dev[s:e], dtype=dt, device=dev, prepared=prep,
                    defer_units=False, return_hidden=_use_hidden_kl,
                    cache_layers=band_layers,
                    drop_writes=True,
                    inject_resid=_slice_override(inject_resid, s, e, B) if inject_resid else None,
                )
                lg_s = r_sub.logits.detach()
                if _use_hidden_kl:
                    if s < vs:
                        h_tr_parts.append(lg_s[: min(e, vs) - s].to(dev))
                    if e > vs:
                        h_va_parts.append(lg_s[max(s, vs) - s :].to(dev))
                else:
                    if lg_val_dev is None or lg_tr_dev is None:
                        elem_bytes = lg_s.element_size()
                        n_c_lg = int(lg_s.shape[-1])
                        val_lg_bytes = (B - vs) * T * n_c_lg * elem_bytes
                        tr_lg_bytes = vs * T * n_c_lg * elem_bytes
                        lg_val_dev = dev if (dev.type != "cpu" and val_lg_bytes <= 2_500_000_000) else torch.device("cpu")
                        lg_tr_dev = dev if (dev.type != "cpu" and tr_lg_bytes <= 1_500_000_000) else torch.device("cpu")
                    if s < vs:
                        tr_parts.append(lg_s[: min(e, vs) - s].to(lg_tr_dev))
                    if e > vs:
                        va_parts.append(lg_s[max(s, vs) - s :].to(lg_val_dev))
                del lg_s

                for k_r in list(r_sub.resid.keys()):
                    v_r = r_sub.resid.pop(k_r)
                    if k_r.endswith(" write"):
                        continue
                    t_r = v_r.detach() if keep_on_dev else v_r.detach().cpu()
                    res_parts.setdefault(k_r, []).append(t_r)

                for li in range(L):
                    in_band_li = l_lo <= li < l_hi
                    mx_li = lst.layers[li].mixer
                    drop_mixer_li = (
                        _drop_layer_btga_always if mx_li == "btga"
                        else (_drop_layer_bgdn_always if mx_li == "bgdn" else frozenset())
                    )
                    src_li = r_sub.layers[li]
                    for k_l in list(src_li.keys()):
                        v_l = src_li.pop(k_l)
                        if k_l in _drop_layer_always or k_l in drop_mixer_li or k_l.endswith(" write"):
                            continue
                        if (not in_band_li) and (k_l in _drop_layer_nonband):
                            continue
                        if isinstance(v_l, torch.Tensor):
                            t_l = v_l.detach() if keep_on_dev else v_l.detach().cpu()
                            ly_parts[li].setdefault(k_l, []).append(t_l)
                        elif k_l not in ly_meta[li]:
                            ly_meta[li][k_l] = v_l

                if lst.routing_block_size > 0:
                    if getattr(r_sub, "br_banks", None) is not None:
                        br_banks_parts.append(_offload_br(r_sub.br_banks, br_dev))
                    if getattr(r_sub, "br_state", None) is not None:
                        br_state_parts.append(_offload_br(r_sub.br_state, br_dev))
                del r_sub

            if _use_hidden_kl:
                base_hidden_tr = torch.cat(h_tr_parts, dim=0)
                h_tr_parts.clear()
                base_hidden_val = torch.cat(h_va_parts, dim=0)
                h_va_parts.clear()
                base_logits_tr = None
                base_logits_val = None
                run_lg_stub = base_hidden_val
            else:
                base_logits_tr = torch.cat(tr_parts, dim=0)
                tr_parts.clear()
                base_logits_val = torch.cat(va_parts, dim=0)
                va_parts.clear()
                run_lg_stub = base_logits_val
            del h_tr_parts, h_va_parts, tr_parts, va_parts

            res_all = {}
            for k_r in list(res_parts.keys()):
                parts_r = res_parts.pop(k_r)
                res_all[k_r] = torch.cat(parts_r, dim=0)
                parts_r.clear()
                del parts_r
            del res_parts
            ly_all = []
            for li in range(L):
                d_li = dict(ly_meta[li])
                ly_meta[li].clear()
                parts_map_li = ly_parts[li]
                for k_l in list(parts_map_li.keys()):
                    parts_l = parts_map_li.pop(k_l)
                    d_li[k_l] = torch.cat(parts_l, dim=0)
                    parts_l.clear()
                    del parts_l
                ly_all.append(d_li)
            del ly_parts, ly_meta

            base_run = interp.Run(logits=run_lg_stub, resid=res_all, layers=ly_all, writes={}, units={})
            if lst.routing_block_size > 0:
                if br_banks_parts:
                    base_run.br_banks = _concat_br_objs(br_banks_parts, target_dev=br_dev)
                if br_state_parts:
                    base_run.br_state = _concat_br_objs(br_state_parts, target_dev=br_dev)
            del br_banks_parts, br_state_parts

    base_lse_val: torch.Tensor | None = None
    base_h_val: torch.Tensor | None = None       # positive Shannon entropy H_ref >= 0 (`rslens.kl` convention)
    base_expw_val: torch.Tensor | None = None
    if not skip_causal:
        if _use_hidden_kl:
            if base_hidden_val is not None:
                base_h_val, base_expw_val = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                    base_hidden_val, W_U_dt
                )
            else:
                assert base_logits_val is not None
                base_h_val, base_expw_val = rslens_kl.precompute_hidden_kl_ref(base_logits_val, W_U_dt)
        elif C > 1:
            assert base_logits_val is not None
            base_lse_val = rslens_kl.precompute_lse(base_logits_val, chunk_size=256)

    _site_ord = interp._site_order(L, lst.mlp_dim)
    _site_names = list(_site_ord)
    _use_br = lst.routing_block_size > 0

    def _earliest_start_site(
        ablate: dict | None,
        patch_route: dict | None,
        patch_B: dict | None,
    ) -> str | None:
        min_idx: int | None = None
        if ablate:
            for k_ab in ablate:
                idx_s = _site_ord.get(interp._site(str(k_ab)))
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_route:
            for k_pr in patch_route:
                idx_s = _site_ord.get(f"L{int(k_pr[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_B:
            for k_pb in patch_B:
                idx_s = _site_ord.get(f"L{int(k_pb[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if min_idx is not None and min_idx > 0:
            s_nm = _site_names[min_idx]
            if _use_br:
                br_st = getattr(base_run, "br_state", None)
                if getattr(base_run, "br_banks", None) is not None and br_st is not None and s_nm in br_st:
                    return s_nm
            elif s_nm in base_run.resid:
                return s_nm
        return None

    def _run_split_logits(
        x_sp: torch.Tensor,
        b_offset: int,
        target_dev: torch.device,
        inj_sp: dict | None,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        n_sp = int(x_sp.shape[0])
        spec_d = _try_single_site_delta_spec(lst, ablate, None, patch_route, patch_B)
        st_site = None if spec_d is not None else _earliest_start_site(ablate, patch_route, patch_B)
        st_idx = _site_ord[st_site] if st_site is not None else 0
        r_src = (base_run.resid[st_site] if (st_site is not None and not _use_br) else None)
        out_dev = dev if return_hidden else target_dev

        def _exec_chunk(s: int, e: int) -> torch.Tensor:
            ab_c = _slice_override(ablate, s, e, n_sp)
            inj_c = _slice_override(inj_sp, s, e, n_sp) if inj_sp else None
            if spec_d is not None:
                spec_c = _try_single_site_delta_spec(lst, ab_c)
                if spec_c is not None:
                    lg_fast = _run_single_site_delta_chunk(
                        lst, prep, x_sp[s:e], base_run, b_offset + s, b_offset + e, spec_c,
                        extra_inj_chunk=None, base_inject_chunk=inj_c, dev=dev, dt=dt,
                        return_hidden=return_hidden,
                    )
                    if lg_fast is not None:
                        return lg_fast
            pr_c = _slice_override(patch_route, s, e, n_sp)
            if st_site is not None:
                down_inj = _filter_downstream_inject(lst, inj_c, st_idx)
                if _use_br:
                    base_c = _slice_br_run(base_run, b_offset + s, b_offset + e, dev, dt, (st_site,))
                    return interp.interpret(
                        lst, x_sp[s:e],
                        ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                        inject_resid=down_inj, base=base_c, start_site=st_site,
                        logits_only=True, return_hidden=return_hidden, prepared=prep,
                    ).logits
                assert r_src is not None
                return interp.interpret(
                    lst, x_sp[s:e],
                    ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                    inject_resid=down_inj, start_site=st_site,
                    r_init=r_src[b_offset + s : b_offset + e],
                    logits_only=True, return_hidden=return_hidden, prepared=prep,
                ).logits
            return interp.interpret(
                lst, x_sp[s:e],
                ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                inject_resid=inj_c, logits_only=True, return_hidden=return_hidden, prepared=prep,
            ).logits

        if n_sp <= cs_eval and out_dev == dev:
            return _exec_chunk(0, n_sp)
        chunks = []
        for s in range(0, n_sp, cs_eval):
            e = min(n_sp, s + cs_eval)
            c_out = _exec_chunk(s, e).detach()
            chunks.append(c_out if c_out.device == out_dev else c_out.to(out_dev))
        return torch.cat(chunks, dim=0)

    def _tr_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        t_dev = dev if (return_hidden or base_logits_tr is None) else base_logits_tr.device
        return _run_split_logits(
            x_tr_dev, 0, t_dev, inj_tr,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    def _val_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        v_dev = dev if (return_hidden or base_logits_val is None) else base_logits_val.device
        return _run_split_logits(
            x_val, vs, v_dev, inj_va,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    r_out_all = base_run.resid["output"].detach().float().cpu().numpy()
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs].astype(np.float64) ** 2, axis=-1) + EPS)))

    def _align_kl_mask(mask_t: torch.Tensor | None) -> torch.Tensor | None:
        if mask_t is None:
            return None
        if _use_hidden_kl:
            if base_h_val is not None and base_h_val.ndim == 2 and base_h_val.shape[1] == 1 and mask_t.ndim == 2 and mask_t.shape[1] > 1:
                return mask_t[:, -1:]
            if base_h_val is not None and base_h_val.ndim == 1 and mask_t.ndim == 2:
                return mask_t[:, -1]
        else:
            if base_logits_val is not None and base_logits_val.ndim == 2 and mask_t.ndim == 2:
                return mask_t[:, -1]
            if base_logits_val is not None and base_logits_val.ndim == 3 and base_logits_val.shape[1] == 1 and mask_t.ndim == 2 and mask_t.shape[1] > 1:
                return mask_t[:, -1:]
        return mask_t

    base_var_val: float | None = None
    if (not skip_causal) and C == 1 and base_logits_val is not None:
        y_ref_val = base_logits_val.detach().float().reshape(-1)
        pm_ref = _align_kl_mask(pm_val)
        if pm_ref is not None:
            m_ref = pm_ref.detach().to(device=y_ref_val.device, dtype=torch.bool).reshape(-1)
            if int(m_ref.numel()) == int(y_ref_val.numel()) and bool(m_ref.any().item()):
                y_ref_val = y_ref_val[m_ref]
        base_var_val = max(float(y_ref_val.var(unbiased=False).item()), 1e-8) if int(y_ref_val.numel()) > 0 else 1.0

    def _val_kl_stats(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        mask: torch.Tensor | None = None,
        need_tail: bool = False,
    ) -> tuple[float, float]:
        mask_t = _align_kl_mask(_as_bool_mask(mask))
        if _use_hidden_kl:
            assert base_h_val is not None and base_expw_val is not None
            hid_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=True)
            return rslens_kl.kl_stats_hidden(
                hid_v, base_h_val, base_expw_val, W_U_dt, pos_mask=mask_t,
            )
        assert base_logits_val is not None
        lg_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B)
        if C == 1:
            return _scalar_kl_stats(
                base_logits_val, lg_v, pos_mask=mask_t, ref_var=base_var_val,
            )
        return rslens_kl.kl_stats(
            base_logits_val, lg_v, ref_lse=base_lse_val, pos_mask=mask_t,
        )

    def _val_kl_vec_from_out(lg_v: torch.Tensor) -> torch.Tensor:
        """Compute compact 1D per-position divergence vector ``[N]`` on CPU from ablated output ``lg_v``."""
        if _use_hidden_kl:
            assert base_h_val is not None and base_expw_val is not None
            kv = rslens_kl.kl_vec_hidden(lg_v, base_h_val, base_expw_val, W_U_dt)
        elif C == 1:
            assert base_logits_val is not None
            kv = _scalar_div_vec(base_logits_val, lg_v, ref_var=base_var_val)
        else:
            assert base_logits_val is not None
            kv = rslens_kl.kl_vec(base_logits_val, lg_v, ref_lse=base_lse_val)
        return kv.detach().cpu()

    def _val_kl_on_off_from_vec(
        kl_pos: torch.Tensor,
        mask_np: np.ndarray,
    ) -> tuple[float, float]:
        mask_t = _align_kl_mask(_as_bool_mask(mask_np))
        assert mask_t is not None
        return _kl_on_off_from_vec(kl_pos, mask_t)

    def _val_kl_on_off_from_out(
        lg_v: torch.Tensor,
        mask_np: np.ndarray,
    ) -> tuple[float, float]:
        mask_t = _align_kl_mask(_as_bool_mask(mask_np))
        assert mask_t is not None
        if _use_hidden_kl:
            assert base_h_val is not None and base_expw_val is not None
            _, _, kl_on, kl_off = rslens_kl.kl_on_off_masked_hidden(
                lg_v, base_h_val, base_expw_val, W_U_dt, mask_t
            )
            return kl_on, kl_off
        assert base_logits_val is not None
        if C == 1:
            _, _, kl_on, kl_off = _scalar_kl_on_off_masked(
                base_logits_val, lg_v, mask_t, ref_var=base_var_val
            )
            return kl_on, kl_off
        _, _, kl_on, kl_off = rslens_kl.kl_on_off_masked(
            base_logits_val, lg_v, mask_t, ref_lse=base_lse_val
        )
        return kl_on, kl_off

    def _val_kl_on_off(
        mask_np: np.ndarray,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
    ) -> tuple[float, float]:
        if skip_causal:
            return 1.0, 0.0
        lg_v = _val_logits(
            ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=_use_hidden_kl
        )
        return _val_kl_on_off_from_out(lg_v, mask_np)

    # Lazy per-layer float32 CPU activation cache with LRU cap and explicit per-layer eviction (never caches `A`)!
    _layer_cpu_cache: dict[tuple[int, str], np.ndarray] = {}
    _layer_cpu_lru: list[int] = []
    _max_cpu_cache_layers = 1 if (B * T >= 8192) else 2

    def _evict_layer_cpu(l_i: int) -> None:
        for k_c in [k for k in _layer_cpu_cache if k[0] == l_i]:
            _layer_cpu_cache.pop(k_c, None)
        if l_i in _layer_cpu_lru:
            _layer_cpu_lru.remove(l_i)

    def _release_owned_layer_keys(mixer_kind: str, keys: tuple[str, ...]) -> None:
        """Drop dead intermediate tensors from owned `base_run.layers[l]` (never mutates caller-owned `base_run`)."""
        if not owns_base_run:
            return
        for l_r in range(l_lo, l_hi):
            if lst.layers[l_r].mixer != mixer_kind:
                continue
            ly_r = base_run.layers[l_r]
            for k_r in keys:
                ly_r.pop(k_r, None)
                _layer_cpu_cache.pop((l_r, k_r), None)

    def _layer_act_cpu(l_i: int, key_a: str) -> np.ndarray:
        if key_a == "A":
            return base_run.layers[l_i][key_a].detach().float().cpu().numpy()
        k_c = (l_i, key_a)
        arr = _layer_cpu_cache.get(k_c)
        if arr is None:
            if l_i not in _layer_cpu_lru:
                while len(_layer_cpu_lru) >= _max_cpu_cache_layers:
                    _evict_layer_cpu(_layer_cpu_lru[0])
                _layer_cpu_lru.append(l_i)
            arr = base_run.layers[l_i][key_a].detach().float().cpu().numpy()
            _layer_cpu_cache[k_c] = arr
        else:
            if l_i in _layer_cpu_lru and _layer_cpu_lru[-1] != l_i:
                _layer_cpu_lru.remove(l_i)
                _layer_cpu_lru.append(l_i)
        return arr

    def _layer_col_cpu(
        l_i: int,
        key_a: str,
        col_idx: int | tuple[int, ...],
        *,
        end_b: int | None = None,
    ) -> np.ndarray:
        """Fetch a single unit column on CPU: O(1) cache slice on hit, zero-thrash direct slice on miss."""
        idx_sl = (slice(None, end_b), slice(None)) + (col_idx if isinstance(col_idx, tuple) else (col_idx,))
        arr = _layer_cpu_cache.get((l_i, key_a))
        if arr is not None:
            return arr[idx_sl]
        return base_run.layers[l_i][key_a][idx_sl].detach().float().cpu().numpy()

    def _layer_cols_cpu(
        l_i: int,
        key_a: str,
        col_idxs: Sequence[int] | slice,
        *,
        end_b: int | None = None,
    ) -> np.ndarray:
        """Fetch selected unit columns on CPU: O(1) cache slice on hit, single batched D2H transfer on miss."""
        arr = _layer_cpu_cache.get((l_i, key_a))
        if arr is not None:
            sub = arr[:end_b] if end_b is not None else arr
            return sub[:, :, col_idxs]
        t_src = base_run.layers[l_i][key_a]
        if end_b is not None:
            t_src = t_src[:end_b]
        if isinstance(col_idxs, slice):
            return t_src[:, :, col_idxs].detach().float().cpu().numpy()
        cols_list = list(col_idxs)
        if not cols_list:
            return np.empty((int(t_src.shape[0]), int(t_src.shape[1]), 0), dtype=np.float32)
        idx_t = torch.as_tensor(cols_list, dtype=torch.long, device=t_src.device)
        return t_src.index_select(2, idx_t).detach().float().cpu().numpy()

    def _prefetch_cols_cpu(
        key_a: str,
        pairs: Iterable[tuple[int, int]],
        *,
        end_b: int | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[tuple[int, int], int]]:
        """Pre-gather requested `(layer, col)` columns via ONE batched D2H transfer per layer (zero LRU thrash)."""
        cols_by_l: dict[int, list[int]] = {}
        pos_map: dict[tuple[int, int], int] = {}
        for l_i, col_i in pairs:
            k_p = (l_i, col_i)
            if k_p not in pos_map:
                lst_c = cols_by_l.setdefault(l_i, [])
                pos_map[k_p] = len(lst_c)
                lst_c.append(col_i)
        bufs = {l_i: _layer_cols_cpu(l_i, key_a, cols_l, end_b=end_b) for l_i, cols_l in cols_by_l.items()}
        return bufs, pos_map

    def _bank_readout_w(l: int) -> float:
        return _bank_readout_weight(lst.routing_block_size, rs_lenses, l)

    def _bank_route_w(src_layer: int, dst_layer: int, dst_sub: str) -> float:
        """Return mean Block AttnRes weight from `src_layer`'s bank into `(dst_layer, dst_sub)`."""
        return _bank_route_weight(lst.routing_block_size, rs_lenses, src_layer, dst_layer, dst_sub)

    def _s_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_read(l, site, cov_d, W_E_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_E_dev @ c_t).detach().cpu().numpy()

    def _r_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_read(l, site, cov_d, W_U_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_U_dev @ (c_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _s_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is None:
            return vec_d.astype(np.float64)
        return rs_lenses.s_write_dvec(l, site, vec_d, W_E_dev)

    def _r_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is None:
            return vec_d.astype(np.float64) * _bank_readout_w(l)
        return rs_lenses.r_write_dvec(l, site, vec_d, W_U_dev)

    def _s_read_batch_tensor(l: int, site: str, W_cov: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(l, site, W_cov, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_cov, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _s_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_write_batch_tensor(l, site, W_vec, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _r_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.r_write_batch_tensor(l, site, W_vec, W_U_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec * _bank_readout_w(l), dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_U_dt.T

    def _sharp_from_dvec(
        W_t: torch.Tensor, v_d: np.ndarray, *, max_targets: int = 6, min_energy_frac: float | None = None
    ) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        ef = cfg.min_wu_energy_frac if min_energy_frac is None else min_energy_frac
        return _select_sharp_targets_batch(u_t, d_model=d, max_targets=max_targets, min_energy_frac=ef)[0][0]

    def _mlp_read_dir(l: int, m: int, sgn: int) -> np.ndarray:
        ly_m = lst.layers[l]
        g = ly_m.mlp[m, 0].astype(np.float64)
        up = ly_m.mlp[m, 1].astype(np.float64)
        cov = None if (rs_lenses is None or rs_lenses.cov_mlp is None) else rs_lenses.cov_mlp[l]
        if cov is not None:
            ng = math.sqrt(max(0.0, float(g @ (cov @ g)))) + 1e-12
            nu = math.sqrt(max(0.0, float(up @ (cov @ up)))) + 1e-12
        else:
            ng = float(np.linalg.norm(g)) + 1e-12
            nu = float(np.linalg.norm(up)) + 1e-12
        return (g / ng) + (1.0 if sgn > 0 else -1.0) * (up / nu)

    draft_top1_cache: dict[tuple[int, str], np.ndarray] = {}
    draft_margin_cache: dict[tuple[int, str], np.ndarray] = {}
    draft_entropy_cache: dict[tuple[int, str], np.ndarray] = {}
    if shared_io is not None:
        _prev_run_ref = shared_io.get("_draft_cache_run_ref")
        if _prev_run_ref is None or _prev_run_ref() is not base_run:
            shared_io["draft_top1_cache"] = {}
            shared_io["draft_margin_cache"] = {}
            shared_io["draft_entropy_cache"] = {}
            shared_io["_draft_cache_run_ref"] = weakref.ref(base_run)

    def _compute_draft_top1_and_margin(l: int, site: str, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (l, site)
        if key in draft_top1_cache and key in draft_margin_cache and key in draft_entropy_cache:
            return draft_top1_cache[key], draft_margin_cache[key], draft_entropy_cache[key]
        if shared_io is not None:
            _run_ref = shared_io.get("_draft_cache_run_ref")
            if _run_ref is None or _run_ref() is not base_run:
                shared_io["draft_top1_cache"] = {}
                shared_io["draft_margin_cache"] = {}
                shared_io["draft_entropy_cache"] = {}
                shared_io["_draft_cache_run_ref"] = weakref.ref(base_run)
            else:
                dt1_s = shared_io.get("draft_top1_cache", {}).get(key)
                dm_s = shared_io.get("draft_margin_cache", {}).get(key)
                de_s = shared_io.get("draft_entropy_cache", {}).get(key)
                if dt1_s is not None and dm_s is not None and de_s is not None:
                    draft_top1_cache[key] = dt1_s
                    draft_margin_cache[key] = dm_s
                    draft_entropy_cache[key] = de_s
                    return dt1_s, dm_s, de_s
        r_site = base_run.resid[f"L{l} {site}"].detach().to(device=dev, dtype=dt)
        if rs_lenses is not None:
            R_np = rs_lenses.r_draft_conditioned(l, site, W_U_dev)
            R_m = torch.as_tensor(np.ascontiguousarray(R_np), device=dev, dtype=dt)
            r_eff = r_site @ R_m.T
        else:
            r_eff = r_site * _bank_readout_w(l)
        r_flat = r_eff.reshape(-1, d)
        n_tok = int(r_flat.shape[0])
        out_ids_t = torch.empty(n_tok, dtype=torch.int64, device=dev)
        out_mar_t = torch.zeros(n_tok, dtype=torch.float32, device=dev)
        out_ent_t = torch.zeros(n_tok, dtype=torch.float32, device=dev)
        k_top = min(2, int(W_U_dt.shape[0]))
        with torch.no_grad():
            for s in range(0, n_tok, chunk):
                e = min(n_tok, s + chunk)
                lg_c = r_flat[s:e] @ W_U_dt.T
                lg_f = lg_c.float()
                if k_top >= 2:
                    tv, ti = lg_c.topk(2, dim=-1, largest=True, sorted=True)
                    out_ids_t[s:e] = ti[:, 0]
                    out_mar_t[s:e] = (tv[:, 0] - tv[:, 1]).float()
                    top1_val = tv[:, 0].float()
                else:
                    out_ids_t[s:e] = lg_c.argmax(dim=-1)
                    top1_val = lg_f.amax(dim=-1)
                # Exact match to emitted shrdlu AST:
                #   `(define draft-entropy (let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0)))`
                d_lg = top1_val.unsqueeze(-1) - lg_f
                out_ent_t[s:e] = (1.0 / (1.0 + d_lg * d_lg)).sum(dim=-1) - 1.0
        shape_2d = (int(r_site.shape[0]), int(r_site.shape[1]))
        res_top1 = out_ids_t.cpu().numpy().reshape(shape_2d)
        res_mar = out_mar_t.cpu().numpy().reshape(shape_2d)
        res_ent = out_ent_t.cpu().numpy().reshape(shape_2d)
        draft_top1_cache[key] = res_top1
        draft_margin_cache[key] = res_mar
        draft_entropy_cache[key] = res_ent
        if shared_io is not None:
            shared_io.setdefault("draft_top1_cache", {})[key] = res_top1
            shared_io.setdefault("draft_margin_cache", {})[key] = res_mar
            shared_io.setdefault("draft_entropy_cache", {})[key] = res_ent
        return res_top1, res_mar, res_ent

    def _layer_draft_top1(l: int, site: str, chunk: int = 1024) -> np.ndarray:
        return _compute_draft_top1_and_margin(l, site, chunk=chunk)[0]

    def _layer_draft_margin(l: int, site: str, chunk: int = 1024) -> np.ndarray:
        return _compute_draft_top1_and_margin(l, site, chunk=chunk)[1]

    def _layer_draft_entropy(l: int, site: str, chunk: int = 1024) -> np.ndarray:
        return _compute_draft_top1_and_margin(l, site, chunk=chunk)[2]

    def _classify_basis(reads_r: bool, pol_s: str, pol_r: str) -> str:
        r_src = "R" if reads_r else "S"
        has_s = pol_s != "none"
        has_r = pol_r != "none"
        if has_s and has_r:
            return f"{r_src}->S+R"
        if has_r:
            return f"{r_src}->R"
        if has_s:
            return f"{r_src}->S"
        return f"{r_src}->latent"

    # Shared per-layer LiftContext (S-lens W_g/W_u & OV reuse persisted in shared_io, bGDN unroll cache, batched quantiles, fast recruit cache)
    lift_ctx = LiftContext(
        lst, base_run, vs, dev, dt, W_E_dt, rs_lenses, _layer_act_cpu, _evict_layer_cpu, x_tr=x_tr,
        shared_io=shared_io,
    )

    # --- Rank INDIVIDUAL units (OV poles, MLP poles, bTGA Q/K/B pairs, bGDN QK heads) ---
    ov_rank: list[tuple[float, int, int, int, str]] = []
    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores["ov"][l, h, c])
                if sc > 0:
                    ov_rank.append((sc, l, h, c, ly.mixer))
    ov_rank.sort(key=lambda z: -z[0])
    max_ov_sc = ov_rank[0][0] if ov_rank else 1.0
    sel_ov_units = (
        ov_rank
        if scan_all_eff
        else [z for z in ov_rank[: cfg.top_k_ov_units] if z[0] >= cfg.min_relp_frac * max_ov_sc]
    )

    mlp_rank: list[tuple[float, int, int]] = []
    if lst.mlp_dim > 0 and l_lo < l_hi:
        ms = scores["mlp"][l_lo:l_hi]
        max_m_sc = float(ms.max()) if ms.size else 1.0
        n_pick = ms.size if scan_all_eff else min(top_k_mlp_units, ms.size)
        flat_idx = np.argsort(-ms.reshape(-1))[:n_pick]
        for fi in flat_idx.tolist():
            li_rel, mi = divmod(fi, lst.mlp_dim)
            li = l_lo + li_rel
            sc = float(ms[li_rel, mi])
            if sc > 0 and (scan_all_eff or sc >= cfg.min_relp_frac * max(max_m_sc, 1e-12)):
                mlp_rank.append((sc, li, mi))

    total_ov_cnt = sum(ly.heads * ly.head_dim for ly in lst.layers)
    total_mlp_cnt = L * lst.mlp_dim
    subcircuit_metrics: dict[str, Any] = {
        "n_total_ov_units": total_ov_cnt,
        "n_selected_ov_units": len(sel_ov_units),
        "n_total_mlp_units": total_mlp_cnt,
        "n_selected_mlp_units": len(mlp_rank),
        "relp_time_s": round(relp_s, 3),
        "rs_lens_time_s": round(lens_s, 3),
        "backbone_only": backbone_only,
    }
    if (
        cfg.verify_subcircuit
        and sel_ov_units
        and not skip_causal
        and layer_range is None
        and total_ov_cnt <= 2048
        and all("ov" in base_run.layers[l] for l in range(L))
    ):
        sel_ov_set = {(l, h, c) for _, l, h, c, _ in sel_ov_units}
        ab_ov_only: dict[str, torch.Tensor] = {}
        for l, ly in enumerate(lst.layers):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ov_mu = ov_tr.mean(dim=0, keepdim=True)
            for h in range(ly.heads):
                for c in range(ly.head_dim):
                    if (l, h, c) not in sel_ov_set:
                        ab_ov_only[f"L{l} OV {h}.{c}"] = ov_mu[:, :, h * ly.head_dim + c]
        ov_kl, ov_tail_kl = _val_kl_stats(ablate=ab_ov_only, mask=pm_val, need_tail=True)
        subcircuit_metrics["kept_ov_units_kl"] = round(ov_kl, 5)
        subcircuit_metrics["kept_ov_units_tail_kl"] = round(ov_tail_kl, 5)

    used_names: set[str] = set(_RESERVED_SHRDLU_NAMES)
    circuits: list[_CircuitEntry] = []
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    stream_exprs: list[tuple[str, Any, str, str]] = []
    combine_rules: list[tuple[Any, str]] = []
    refine_rules: list[tuple[Any, str]] = []
    lazy_streams: dict[str, tuple[Any, str, str]] = {}

    ext_insert_pos = [0]

    def _materialize_stream(s_nm: str, _visiting: set[str] | None = None) -> None:
        vis = _visiting if _visiting is not None else set()
        if s_nm in vis:
            return
        if s_nm in lazy_streams:
            vis.add(s_nm)
            ex_l, kd_l, gl_l = lazy_streams.pop(s_nm)
            deps_l: set[str] = set()
            shrdlu_opt._collect_free_refs(ex_l, deps_l)
            for dep in sorted(deps_l):
                if dep != s_nm and (dep in lazy_streams or (seed_streams and dep in seed_streams)):
                    _materialize_stream(dep, vis)
            stream_exprs.append((s_nm, ex_l, kd_l, gl_l))
            vis.discard(s_nm)
        elif s_nm in stream_info and stream_info[s_nm].get("external") and not any(x[0] == s_nm for x in stream_exprs):
            st_ext = seed_streams.get(s_nm) if seed_streams else None
            if st_ext is not None:
                vis.add(s_nm)
                deps_e: set[str] = set()
                shrdlu_opt._collect_free_refs(st_ext.expr, deps_e)
                for dep in sorted(deps_e):
                    if dep != s_nm and seed_streams and dep in seed_streams:
                        _materialize_stream(dep, vis)
                if not any(x[0] == s_nm for x in stream_exprs):
                    stream_exprs.insert(ext_insert_pos[0], (s_nm, st_ext.expr, "external-rep", st_ext.notes))
                    ext_insert_pos[0] += 1
                vis.discard(s_nm)

    unit_to_stream: dict[str, str] = {}
    stream_info: dict[str, dict[str, Any]] = {}
    bos_ratios: dict[str, float] = {}

    def _record_bos_ratio(cname: str, act_tr: np.ndarray) -> None:
        if act_tr.ndim == 2 and act_tr.shape[1] >= 2:
            m_bos = float(np.mean(np.abs(act_tr[:, 0])))
            m_rest = float(np.mean(np.abs(act_tr[:, 1:]))) + 1e-6
            bos_ratios[cname] = m_bos / m_rest

    # Ingest any verified algebraic Ledger streams OR committed external `peel` circuits!
    if seed_streams:
        for nm_s, st_s in seed_streams.items():
            if st_s.is_hole or st_s.sym.ndim != 2 or st_s.sym.shape[1] != T:
                continue
            used_names.add(nm_s)
            sym_tr_s = st_s.sym[:vs].astype(np.float32)
            sym_va_s = st_s.sym[vs:].astype(np.float32)
            stream_info[nm_s] = {
                "kind": _normalize_kind(st_s.kind),
                "act_tr": sym_tr_s,
                "act_va": sym_va_s,
                "bool_tr": sym_tr_s > 0.5,
                "bool_va": sym_va_s > 0.5,
                "gloss": st_s.notes,
                "layer": st_s.layer,
                "sublayer": st_s.sublayer,
                "write_dir": st_s.write_dir,
                "external": st_s.external,
            }
            _record_bos_ratio(nm_s, sym_tr_s)
            if not st_s.external:
                stream_exprs.append((nm_s, st_s.expr, "ledger-stream", st_s.notes))
                ext_insert_pos[0] += 1
                circuits.append(_CircuitEntry(
                    name=nm_s, kind="ledger-stream", expr=st_s.expr, units=list(st_s.units),
                    layers=[st_s.layer] if st_s.layer >= 0 else [],
                    relp_score=1.0, bank_dof=st_s.bank_dof, expr_dof=st_s.expr_dof,
                    causal_kl=round(st_s.causal_kl, 5), control_kl=round(st_s.control_kl, 5),
                    metrics={"basis": "Ledger", "subspace_r2": round(st_s.subspace_r2, 4)},
                    is_hole=False, gloss=st_s.notes, layer=st_s.layer, sublayer=st_s.sublayer,
                    notes=f"[Ledger->DualLens] {st_s.notes}",
                ))
            for uid in st_s.units:
                base_u = str(uid).rstrip("+-")
                unit_to_stream[base_u] = nm_s
                parts_u = base_u.split()
                if len(parts_u) == 3 and parts_u[0].startswith("L"):
                    li_u = int(parts_u[0][1:])
                    if parts_u[1] == "OV" and "." in parts_u[2]:
                        hh_u, cc_u = (int(z) for z in parts_u[2].split(".", 1))
                        claimed_ov.add((li_u, hh_u, cc_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _ov_unit_dof(lst.layers[li_u], hh_u, cc_u)
                    elif parts_u[1] == "MLP":
                        mm_u = int(parts_u[2])
                        claimed_mlp.add((li_u, mm_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _mlp_unit_dof(lst.layers[li_u], mm_u)

    # Precompute tokenizer-derived ordered families & structural token classes once!
    ordered_families = _prepare_ordered_families(
        _build_ordered_token_families(V, decode_token, encode_token), x_tr, x_va
    )
    _fam_tids_t: list[torch.Tensor] = [
        torch.as_tensor(fam["tok_ids"], dtype=torch.long, device=dev)
        for fam in ordered_families
    ]
    raw_struct_classes = _build_structural_token_classes(V, decode_token)
    struct_classes: list[dict[str, Any]] = [
        {**sc_d, "tids_t": torch.as_tensor(sc_d["tok_ids"], dtype=torch.long, device=dev)}
        for sc_d in raw_struct_classes
    ]
    lift_ctx.set_struct_classes(struct_classes)

    def _extract_fam_slice_from_sr(sr_t: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
        srf = sr_t.float()
        stds = srf.std(dim=-1, correction=0).cpu().numpy()
        f_mats = [srf.index_select(1, tids_t).cpu().numpy() for tids_t in _fam_tids_t]
        return stds, f_mats

    def _find_bridge_aligned_rep(
        layer_idx: int,
        sublayer_cur: str,
        w_read: np.ndarray,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        min_cos: float = 0.12,
        min_corr: float = 0.45,
    ) -> tuple[str, float] | None:
        """Bank-aware weight-space bridge alignment against committed upstream representations."""
        wn = float(np.linalg.norm(w_read))
        if wn < 1e-8 or not stream_info:
            return None
        a_f = a_tr.reshape(-1).astype(np.float32)
        an = float(np.linalg.norm(a_f)) + 1e-12
        best_m: tuple[str, float] | None = None
        best_sc = 0.0
        for sn, si in stream_info.items():
            wd_s = si.get("write_dir")
            if wd_s is None:
                continue
            sl_s = int(si.get("layer", -1))
            ssub_s = str(si.get("sublayer", ""))
            is_upstream = (sl_s < layer_idx) or (sl_s == layer_idx and ssub_s == "attn" and sublayer_cur == "mlp")
            if not is_upstream:
                continue
            # Block AttnRes bank-weight filter: skip dead early banks whose router weight < 0.01!
            bw_s = _bank_route_w(sl_s, layer_idx, sublayer_cur) if sl_s >= 0 else 1.0
            if bw_s < 0.01:
                continue
            wd_n = float(np.linalg.norm(wd_s))
            if wd_n < 1e-8:
                continue
            cos_w = abs(float(np.dot(w_read, wd_s) / (wn * wd_n)))
            if cos_w < min_cos:
                continue
            sf = si["act_tr"].reshape(-1).astype(np.float32)
            corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
            if corr_s < min_corr:
                continue
            mv = si["bool_va"]
            if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                sc_b = cos_w * corr_s * max(0.2, bw_s)
                if sc_b > best_sc:
                    best_sc = sc_b
                    best_m = (sn, cos_w)
        return best_m

    # =============================================================================================
    # FAMILY 0: Dynamic Block AttnRes Routers (`if` / `if~`)
    # =============================================================================================
    if lst.routing_block_size > 0:
        _lift_router_circuits(
            lst, base_run, x_tr, x_va,
            dev=dev, cfg=cfg,
            W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
            router_importance=router_importance,
            layer_range=(l_lo, l_hi),
            stream_info=stream_info, stream_exprs=stream_exprs,
            circuits=circuits, used_names=used_names,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            materialize_stream=_materialize_stream,
        )

    # =============================================================================================
    # FAMILY 0b [A3a]: BOS-Anchor Pre-Peel (`(= (cur-pos) 0)` banks on MLP & OV, t=0/t>=1 >= 25x)
    # =============================================================================================
    if lst.causal and (lst.arch != "btga" or lst.pos_embed) and T >= 2:
        _lift_bos_anchor_banks(
            lst, base_run, x_tr, x_va,
            dev=dev, dt=dt, cfg=cfg, scores=scores,
            W_U_dt=W_U_dt, rs_lenses=rs_lenses,
            layer_range=(l_lo, l_hi),
            claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
            lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
            stream_info=stream_info, stream_exprs=stream_exprs,
            combine_rules=combine_rules, circuits=circuits, used_names=used_names,
            rho_out_tr=rho_out_tr,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
            r_write_dvec=_r_write_dvec,
        )

    # =============================================================================================
    # FAMILY 1 & 2: bGDN Conv Window Lifter FIRST, then Remaining Individual OV-Channel Circuits!
    # =============================================================================================
    # --- Mechanism 3A: Bulk bGDN 4-Tap Conv Window / N-gram & Shifted-Composition Detector (R²-gated FIRST!) ---
    _lift_bgdn_conv_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
    )

    bgdn_state_candidates: list[dict[str, Any]] = []
    bgdn_ov_pool: dict[tuple[int, int, int], float] = {
        (l, h, c): sc for sc, l, h, c, mx in sel_ov_units
        if mx == "bgdn" and (l, h, c) not in claimed_ov
    }
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        ov_tr_raw = _layer_act_cpu(l, "ov")[:vs]
        if int(ov_tr_raw.shape[1]) != T:
            continue
        ov_tr_np = ov_tr_raw.reshape(-1, ly.heads * ly.head_dim)
        kurt = _excess_kurtosis(ov_tr_np)
        rms = np.sqrt(np.mean(ov_tr_np ** 2, axis=0))
        k_score = rms * np.clip(kurt, 0.0, 250.0)
        for u in np.argsort(-k_score)[: max(2, min(6, ly.heads * ly.head_dim))].tolist():
            h, c = divmod(int(u), ly.head_dim)
            if (l, h, c) not in bgdn_ov_pool and (l, h, c) not in claimed_ov and rms[u] > 0.05 and kurt[u] >= 12.0:
                bgdn_ov_pool[(l, h, c)] = float(scores["ov"][l, h, c])

    bgdn_ov_s_top: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_s_spec: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_g_peaks: dict[tuple[int, int, int], list[int]] = {}
    bgdn_ov_s_vm: dict[tuple[int, int, int], tuple[float, list[np.ndarray]]] = {}
    bgdn_ov_s_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_ov_r_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_by_layer: dict[int, list[tuple[int, int]]] = {}
    for (l_i, h_i, c_i) in bgdn_ov_pool:
        bgdn_by_layer.setdefault(l_i, []).append((h_i, c_i))
    _ov_spec_max_toks = min(24, cfg.max_set_tokens + 4)
    _ov_top_k = min(6, V)
    for l_i, hcs in bgdn_by_layer.items():
        ly_i = lst.layers[l_i]
        D_i = ly_i.head_dim
        flat_ids_i = [h_i * D_i + c_i for h_i, c_i in hcs]
        ov_sl_i = lift_ctx.ov_slens_peaks(
            l_i, flat_ids_i,
            max_tokens=_ov_spec_max_toks,
            need_spectral=(V >= 64),
            fam_tids_t=_fam_tids_t if ordered_families else None,
        )
        v_top_pos_l = ov_sl_i["v_top_pos"]
        v_top_neg_l = ov_sl_i["v_top_neg"]
        v_spec_l = ov_sl_i["v_specs"]
        g_pks_l = ov_sl_i["g_peaks"]
        fam_stds = ov_sl_i.get("fam_stds")
        fam_mats = ov_sl_i.get("fam_mats")
        W_o_l = np.stack([ly_i.ov[h_i, c_i, 2] for h_i, c_i in hcs], axis=0)
        sw_sharp_l = []
        rw_sharp_l = []
        for s0 in range(0, len(hcs), 256):
            e0 = min(len(hcs), s0 + 256)
            sw_t = _s_write_batch_tensor(l_i, "attn", W_o_l[s0:e0])
            sw_sharp_l.extend(_select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac))
            del sw_t
            rw_t = _r_write_batch_tensor(l_i, "attn", W_o_l[s0:e0])
            rw_sharp_l.extend(_select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac))
            del rw_t
        for idx_k, (h_i, c_i) in enumerate(hcs):
            key_u = (l_i, h_i, c_i)
            vcs = float(ly_i.v_conv[h_i, c_i].sum())
            v_sc = vcs if abs(vcs) > 1e-4 else 1.0
            if v_sc >= 0.0:
                bgdn_ov_s_top[key_u] = (list(v_top_pos_l[idx_k][:_ov_top_k]), list(v_top_neg_l[idx_k][:_ov_top_k]))
                bgdn_ov_s_spec[key_u] = v_spec_l[idx_k]
            else:
                bgdn_ov_s_top[key_u] = (list(v_top_neg_l[idx_k][:_ov_top_k]), list(v_top_pos_l[idx_k][:_ov_top_k]))
                bgdn_ov_s_spec[key_u] = (v_spec_l[idx_k][1], v_spec_l[idx_k][0])
            bgdn_ov_g_peaks[key_u] = g_pks_l[idx_k][0][: min(16, cfg.max_set_tokens)]
            if fam_stds is not None and fam_mats is not None:
                bgdn_ov_s_vm[key_u] = (abs(v_sc) * float(fam_stds[idx_k]), [v_sc * fm[idx_k] for fm in fam_mats])
            bgdn_ov_s_sharp[key_u] = sw_sharp_l[idx_k]
            bgdn_ov_r_sharp[key_u] = rw_sharp_l[idx_k]

    bgdn_ov_sorted = [
        ((l_i, h_i, c_i), sc_i)
        for (l_i, h_i, c_i), sc_i in sorted(bgdn_ov_pool.items(), key=lambda kv: -kv[1])
        if int(base_run.layers[l_i]["ov"].shape[1]) == T
    ]
    bgdn_ov_bufs, bgdn_ov_pos = _prefetch_cols_cpu(
        "ov",
        ((l_i, h_i * lst.layers[l_i].head_dim + c_i) for (l_i, h_i, c_i), _ in bgdn_ov_sorted),
    )
    bgdn_alpha_bufs, bgdn_alpha_pos = _prefetch_cols_cpu(
        "alpha",
        ((l_i, h_i) for (l_i, h_i, _), _ in bgdn_ov_sorted),
    )
    for (l, h, c), sc_u in bgdn_ov_sorted:
        ly = lst.layers[l]
        u = h * ly.head_dim + c
        act_all = bgdn_ov_bufs[l][:, :, bgdn_ov_pos[(l, u)]]
        act_tr, act_va = act_all[:vs], act_all[vs:]
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])
        alpha_h = bgdn_alpha_bufs[l][:, :, bgdn_alpha_pos[(l, h)]]
        a_med = float(np.median(alpha_h[:vs]))
        v_lag, v_lf = _conv_lag_unit(ly.v_conv[h, c])
        v_conv_sum = float(ly.v_conv[h, c].sum())
        v_conv_sc = v_conv_sum if abs(v_conv_sum) > 1e-4 else 1.0

        # --- Detector B: Bipolar Two-Class State Machines on high-alpha bGDN OV Channels ---
        if a_med >= 0.80 and min(p_max, n_max) >= max(0.5, 0.30 * max(p_max, n_max)) and T >= 4:
            act_tr_prev = np.zeros_like(act_tr)
            act_tr_prev[:, 1:] = act_tr[:, :-1]
            innov_tr = act_tr - a_med * act_tr_prev
            pos_toks = _top_firing_tokens(innov_tr, x_tr, max_tokens=6)
            neg_toks = _top_firing_tokens(-innov_tr, x_tr, max_tokens=6)
            neg_toks = [t for t in neg_toks if t not in set(pos_toks)]
            if pos_toks and neg_toks:
                pos_tr = _fast_isin(x_tr, pos_toks, isin_lut)
                neg_tr = _fast_isin(x_tr, neg_toks, isin_lut)
                pos_va = _fast_isin(x_va, pos_toks, isin_lut)
                neg_va = _fast_isin(x_va, neg_toks, isin_lut)
                if pos_tr.any() and neg_tr.any() and pos_va.any() and neg_va.any():
                    a_eff = 1.0 if a_med >= 0.96 else float(_round_clean(a_med, tol=0.02))

                    def _sim_counter(p_m: np.ndarray, n_m: np.ndarray, dec_v: float) -> np.ndarray:
                        return _sim_accum_decay(
                            dec_v, p_m.astype(np.float64) - n_m.astype(np.float64)
                        ).astype(np.float32)

                    def _sim_latch_b(p_m: np.ndarray, n_m: np.ndarray) -> np.ndarray:
                        return _sim_latch_val(p_m | n_m, p_m.astype(np.float64))[0].astype(np.float32)

                    s_cnt_tr = _sim_counter(pos_tr, neg_tr, a_eff)
                    s_lch_tr = _sim_latch_b(pos_tr, neg_tr)
                    r_cnt_tr = _corr(act_tr, s_cnt_tr)
                    r_lch_tr = _corr(act_tr, s_lch_tr)
                    if r_cnt_tr >= r_lch_tr:
                        sm_kind = "bipolar-counter"
                        s_tr_best = s_cnt_tr
                        s_va_best = _sim_counter(pos_va, neg_va, a_eff)
                        r_tr_b = r_cnt_tr
                        p_ex, n_ex = _in_set("in", pos_toks), _in_set("in", neg_toks)
                        step_ex = ["-", ["if", p_ex, 1, 0], ["if", n_ex, 1, 0]]
                        sm_ex: Any = ["prefix-sum", step_ex] if a_eff >= 0.999 else ["scan~", a_eff, step_ex]
                        sm_prefix = "depth"
                    else:
                        sm_kind = "bipolar-latch"
                        s_tr_best = s_lch_tr
                        s_va_best = _sim_latch_b(pos_va, neg_va)
                        r_tr_b = r_lch_tr
                        all_t = pos_toks + neg_toks
                        sm_ex = ["latch", _in_set("in", all_t), _in_set("in", pos_toks), "#f"]
                        sm_prefix = "mode"
                    r_va_b = _corr(act_va, s_va_best)
                    if r_tr_b >= 0.50 and r_va_b >= 0.50:
                        act_m_va = np.abs(s_va_best) > 0.25
                        if act_m_va.any() and (~act_m_va).any():
                            mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                            kl_on, kl_off = _val_kl_on_off(act_m_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                            b_dof_sm = _ov_unit_dof(ly, h, c)
                            e_dof_sm = shrdlu.expr_dof(sm_ex)
                            if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_sm < b_dof_sm:
                                cname = _slug_name(sm_prefix, [pos_toks[0], neg_toks[0]], decode_token, used_names)
                                gl = f"+{_gloss_tokens(pos_toks[:3], decode_token)} / -{_gloss_tokens(neg_toks[:3], decode_token)} (r_val={r_va_b:.2f})"
                                circuits.append(_CircuitEntry(
                                    name=cname, kind=sm_kind, expr=sm_ex,
                                    units=[f"L{l} OV {h}.{c}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof_sm, expr_dof=e_dof_sm,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={"basis": "S->S", "alpha_med": round(a_med, 3), "r_val": round(r_va_b, 3), "pos": pos_toks[:4], "neg": neg_toks[:4]},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[S->S] {sm_kind} ({gl})",
                                ))
                                stream_exprs.append((cname, sm_ex, sm_kind, gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_sm
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                stream_info[cname] = {
                                    "kind": "bool" if sm_kind == "bipolar-latch" else "real",
                                    "act_tr": s_tr_best, "act_va": s_va_best,
                                    "bool_tr": np.abs(s_tr_best) > 0.25, "bool_va": act_m_va,
                                    "gloss": gl, "layer": l, "sublayer": "attn",
                                }
                                continue

        # --- Detector A (OV): Ordered / Circular Value Manifold in S-space ---
        if ordered_families and (l, h, c) not in claimed_ov:
            sr_std_ov, sr_fams_ov = bgdn_ov_s_vm[(l, h, c)]
            vm_ov = _detect_value_manifold(
                None, act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_ov, sr_fam_vals=sr_fams_ov,
            )
            if vm_ov is not None:
                m_va_vm = vm_ov["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} OV {h}.{c}": mu_u})
                    b_dof_vm = _ov_unit_dof(ly, h, c)
                    e_dof_vm = shrdlu.expr_dof(vm_ov["expr"])
                    if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_ov['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_ov["kind"], expr=vm_ov["expr"],
                            units=[f"L{l} OV {h}.{c}"], layers=[l],
                            relp_score=sc_u, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_ov["family"], "mode": vm_ov["mode"], "weight_r2": vm_ov["weight_r2"], "val_corr": vm_ov["val_corr"]},
                            is_hole=False, gloss=vm_ov["gloss"], layer=l, sublayer="bgdn", head=h,
                            notes=f"[S->S] {vm_ov['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_ov["expr"], vm_ov["kind"], vm_ov["gloss"]))
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_vm
                        unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_ov["sym_tr"], "act_va": vm_ov["sym_va"],
                            "bool_tr": vm_ov["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_ov["gloss"], "layer": l, "sublayer": "attn",
                        }
                        continue

        s_top_pos, s_top_neg = bgdn_ov_s_top[(l, h, c)]
        s_spec_pos, s_spec_neg = bgdn_ov_s_spec[(l, h, c)]
        sw_pos_r, sw_neg_r = bgdn_ov_s_sharp[(l, h, c)]
        rw_pos_r, rw_neg_r = bgdn_ov_r_sharp[(l, h, c)]
        for sgn in pole_signs:
            a_tr_p = act_tr * sgn
            a_va_p = act_va * sgn
            wo_eff = ly.ov[h, c, 2] * sgn
            s_v_toks = s_top_pos if sgn > 0 else s_top_neg
            pol_s, tgt_s, ef_s, _ = sw_pos_r if sgn > 0 else sw_neg_r
            pol_r, tgt_r, ef_r, mean_r = rw_pos_r if sgn > 0 else rw_neg_r
            ov_basis = _classify_basis(False, pol_s, pol_r)

            trig0 = lift_ctx.top_firing_tokens(l, "ov", u, sgn, 0, a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            x_tr_lag = _lag_arr(x_tr, v_lag) if (1 <= v_lag < T) else x_tr
            trig_lag = (
                lift_ctx.top_firing_tokens(l, "ov", u, sgn, v_lag, a_tr_p, x_tr_lag, max_tokens=cfg.max_set_tokens)
                if (1 <= v_lag < T)
                else []
            )

            # --- Sub-family 1a: Conjunctive Conv Bigram (R²-gated: beats lag & lag-0 by +0.06, r2_tr>=0.20, r2_va>=0.14!) ---
            if 1 <= v_lag < T and v_lf >= 0.65 and trig_lag and trig0:
                x_va_lag = _lag_arr(x_va, v_lag)
                lag_m_tr = _fast_isin(x_tr_lag, trig_lag[:4], isin_lut)
                cur_m_tr = _fast_isin(x_tr, trig0[:4], isin_lut)
                conj_tr = lag_m_tr & cur_m_tr
                conj_va = _fast_isin(x_va_lag, trig_lag[:4], isin_lut) & _fast_isin(x_va, trig0[:4], isin_lut)
                if conj_tr.sum() >= 2 and conj_va.sum() >= 2 and (~conj_va).any():
                    y_bi = a_tr_p.reshape(-1).astype(np.float64)
                    yc_bi = y_bi - y_bi.mean()
                    yss_bi = float(np.dot(yc_bi, yc_bi))
                    N_bi = int(y_bi.size)
                    r2_conj_tr = _bin_pos_r2(int(conj_tr.sum()), float(yc_bi[conj_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_lag_tr = _bin_pos_r2(int(lag_m_tr.sum()), float(yc_bi[lag_m_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_0_tr = _bin_pos_r2(int(cur_m_tr.sum()), float(yc_bi[cur_m_tr.reshape(-1)].sum()), N_bi, yss_bi)
                    r2_conj_va = _heldout_r2_1d(conj_tr.astype(np.float64), a_tr_p, conj_va.astype(np.float64), a_va_p)
                    m_in_va = float(a_va_p[conj_va].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~conj_va])))
                    if (
                        r2_conj_tr >= max(0.20, max(r2_lag_tr, r2_0_tr) + 0.06)
                        and r2_conj_va >= 0.14
                        and m_in_va > 4.0 * (m_out_va + 1e-4)
                    ):
                        off_val = float(act_tr[~conj_tr].mean()) if (~conj_tr).any() else float(act_tr.mean())
                        mu_u = torch.full((1, T), off_val, device=dev, dtype=dt)
                        kl_on, kl_off = _val_kl_on_off(conj_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                        if skip_causal or kl_on > max(1e-5, 1.4 * kl_off):
                            ex = ["and", _in_set(["prev", "in", v_lag], trig_lag[:4]), _in_set("in", trig0[:4])]
                            b_dof = _ov_unit_dof(ly, h, c)
                            e_dof = shrdlu.expr_dof(ex)
                            if e_dof < b_dof:
                                cname = _slug_name("bigram", [trig_lag[0], trig0[0]], decode_token, used_names)
                                gl = f"{_gloss_tokens(trig_lag[:3], decode_token)} -> {_gloss_tokens(trig0[:3], decode_token)}"
                                sc_ex = None
                                if pol_r in ("boost", "suppress") and tgt_r:
                                    w_eff = _round_clean(abs(float(a_tr_p[conj_tr].mean()) * mean_r / max(rho_out_tr, 1e-6)))
                                    if float(w_eff) > 0.05:
                                        sc_ex = _vote_rule(cname, tgt_r, w_eff, pol=pol_r)
                                        gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                                        combine_rules.append((sc_ex, _gloss_tokens(tgt_r[:4], decode_token)))
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="bigram", expr=ex, score_expr=sc_ex,
                                    units=[f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof, expr_dof=e_dof,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={
                                        "basis": ov_basis, "v_lag": v_lag, "v_lag_frac": round(v_lf, 3),
                                        "r2_tr": round(r2_conj_tr, 4), "r2_va": round(r2_conj_va, 4),
                                        "s_v": s_v_toks[:4], "s_out": tgt_s[:4], "s_energy": round(ef_s, 3),
                                        "r_out": tgt_r[:4], "r_energy": round(ef_r, 3),
                                    },
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[{ov_basis}] conjunctive lag-{v_lag} OV bigram ({gl})",
                                ))
                                stream_exprs.append((cname, ex, "bigram", gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                # Store exact symbolic simulation (NEVER raw neural activations!)
                                stream_info[cname] = {
                                    "kind": "bool",
                                    "act_tr": conj_tr.astype(np.float64), "act_va": conj_va.astype(np.float64),
                                    "bool_tr": conj_tr, "bool_va": conj_va, "gloss": gl,
                                    "layer": l, "sublayer": "attn",
                                }
                                continue

            # --- Sub-family 1b: Monosemantic Decaying State / Topic / Syntactic OV Channel ---
            if not trig0 and V >= 64:
                eff_pos = (sgn > 0) == (v_conv_sc > 0)
                spec_ov = s_spec_pos if eff_pos else s_spec_neg
                if spec_ov:
                    trig0 = spec_ov
            if trig0:
                va_in = _fast_isin(x_va, trig0, isin_lut)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        bgdn_state_candidates.append({
                            "l": l, "h": h, "c": c, "u": u, "sgn": sgn, "sc": sc_u,
                            "a_med": a_med, "v_lag": v_lag, "v_lf": v_lf,
                            "trig": trig0, "g_toks": bgdn_ov_g_peaks.get((l, h, c), []),
                            "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                            "s_v": s_v_toks, "act_tr": a_tr_p, "act_va": a_va_p,
                            "wo": wo_eff, "dof": _ov_unit_dof(ly, h, c),
                        })
    del bgdn_ov_bufs, bgdn_ov_pos, bgdn_alpha_bufs, bgdn_alpha_pos

    # Vectorized cosine clustering for monosemantic bGDN OV channels across heads & layers!
    # Competes 4 exact v4 hypotheses on `[:vs]`/`[vs:]` by R²: (a) lag-0, (b) lag-k, (c) innov scan~, (d) W_g-gated scan~!
    if bgdn_state_candidates:
        n_sc_c = len(bgdn_state_candidates)
        vecs_sc = np.stack([c["act_tr"].reshape(-1) for c in bgdn_state_candidates], axis=0).astype(np.float32)
        extra_sc = np.zeros((n_sc_c, n_sc_c), dtype=bool)
        trig_sets_sc = [set(c["trig"]) for c in bgdn_state_candidates]
        inv_sc: dict[int, list[int]] = {}
        for i, st_i in enumerate(trig_sets_sc):
            for t in st_i:
                inv_sc.setdefault(t, []).append(i)
        for i, si_t in enumerate(trig_sets_sc):
            if not si_t:
                continue
            ai = bgdn_state_candidates[i]["a_med"]
            cand_js: set[int] = set()
            for t in si_t:
                for j in inv_sc[t]:
                    if j > i:
                        cand_js.add(j)
            for j in cand_js:
                if abs(ai - bgdn_state_candidates[j]["a_med"]) < 0.15:
                    sj_t = trig_sets_sc[j]
                    if len(si_t & sj_t) / max(1, min(len(si_t), len(sj_t))) >= 0.50:
                        extra_sc[i, j] = extra_sc[j, i] = True
        sc_groups = _cluster_cosine_fast(vecs_sc, 0.55, signed=True, extra_adj=extra_sc, device=dev)
        pending_sc: list[dict[str, Any]] = []
        for g_idx in sc_groups:
            grp = [bgdn_state_candidates[k] for k in g_idx]
            trig_merged: list[int] = []
            g_toks_merged: list[int] = []
            for g in grp:
                for t in g["trig"]:
                    if t not in trig_merged:
                        trig_merged.append(t)
                for gt in g.get("g_toks", ()):
                    if gt not in g_toks_merged:
                        g_toks_merged.append(gt)
            trig_merged = trig_merged[: cfg.max_set_tokens]
            g_toks_merged = g_toks_merged[: min(8, cfg.max_set_tokens)]
            tr_in_ov = _fast_isin(x_tr, trig_merged, isin_lut)
            va_in = _fast_isin(x_va, trig_merged, isin_lut)
            if not (tr_in_ov.any() and va_in.any() and (~va_in).any()):
                continue

            grp_act_tr = np.mean([g["act_tr"] for g in grp], axis=0).astype(np.float64)
            grp_act_va = np.mean([g["act_va"] for g in grp], axis=0).astype(np.float64)
            y_sc_f = grp_act_tr.reshape(-1)
            yc_sc = y_sc_f - y_sc_f.mean()
            yss_sc = float(np.dot(yc_sc, yc_sc))
            if yss_sc < 1e-10:
                continue

            # Select among the 4 hypotheses strictly on train (`[:vs]`, using internal split when `vs >= 4`),
            # then evaluate held-out `r2_va >= 0.14` ONCE on the winning hypothesis!
            use_in_split = (vs >= 4)
            vs_in = vs // 2

            def _in_tr_r2(f_tr_arr: np.ndarray, r2_full_tr: float) -> float:
                if not use_in_split:
                    return r2_full_tr
                return _heldout_r2_1d(
                    f_tr_arr[:vs_in], grp_act_tr[:vs_in],
                    f_tr_arr[vs_in:], grp_act_tr[vs_in:],
                )

            # Hypothesis (a): lag-0 instantaneous `(in? in trig_merged)`
            f_a_tr = tr_in_ov.astype(np.float64)
            f_a_va = va_in.astype(np.float64)
            r2_a_tr = _unsigned_r2_1d(f_a_tr, yc_sc, yss_sc)
            r2_a_in = _in_tr_r2(f_a_tr, r2_a_tr)
            best_inst = ("feature", "feat", _in_set("in", trig_merged), f_a_tr, f_a_va, tr_in_ov, va_in, trig_merged, r2_a_tr, r2_a_in)

            # Hypothesis (b): lag-k instantaneous `(in? (prev in k) trig_k)`
            v_lag_g = int(grp[0]["v_lag"])
            if 1 <= v_lag_g < T:
                x_tr_lk = _lag_arr(x_tr, v_lag_g)
                trig_k = _top_firing_tokens(grp_act_tr, x_tr_lk, max_tokens=cfg.max_set_tokens)
                if trig_k:
                    tr_k = _fast_isin(x_tr_lk, trig_k, isin_lut)
                    if tr_k.any() and (~tr_k).any():
                        f_b_tr = tr_k.astype(np.float64)
                        r2_b_tr = _unsigned_r2_1d(f_b_tr, yc_sc, yss_sc)
                        r2_b_in = _in_tr_r2(f_b_tr, r2_b_tr)
                        if r2_b_in > best_inst[9] + 0.01 and r2_b_tr > best_inst[8]:
                            va_k = _fast_isin(_lag_arr(x_va, v_lag_g), trig_k, isin_lut)
                            best_inst = ("feature", "feat", _in_set(["prev", "in", v_lag_g], trig_k), f_b_tr, va_k.astype(np.float64), tr_k, va_k, trig_k, r2_b_tr, r2_b_in)

            # Hypotheses (c) & (d): innovation-triggered `scan~` and `W_g`-output-gated `scan~`
            a_med_g = float(np.median([g["a_med"] for g in grp]))
            dec_c = round(min(0.994, max(0.05, float(a_med_g))), 3)  # NEVER snap >=0.99 to 1!
            best_scan: tuple[Any, ...] | None = None
            if a_med_g >= 0.35 and T >= 2:
                prev_tr = np.zeros_like(grp_act_tr)
                prev_tr[:, 1:] = grp_act_tr[:, :-1]
                innov_tr = grp_act_tr - dec_c * prev_tr
                trig_innov = _top_firing_tokens(innov_tr, x_tr, max_tokens=cfg.max_set_tokens) or trig_merged
                in_tr_i = _fast_isin(x_tr, trig_innov, isin_lut)
                if in_tr_i.any():
                    f_c_tr = _sim_accum_decay(dec_c, in_tr_i.astype(np.float64))
                    r2_c_tr = _unsigned_r2_1d(f_c_tr, yc_sc, yss_sc)
                    r2_c_in = _in_tr_r2(f_c_tr, r2_c_tr)
                    ex_c: Any = ["scan~", dec_c, ["if", _in_set("in", trig_innov), 1.0, 0.0]]
                    in_va_i = _fast_isin(x_va, trig_innov, isin_lut)
                    f_c_va = _sim_accum_decay(dec_c, in_va_i.astype(np.float64))
                    best_scan = ("topic-state", "ctx", ex_c, f_c_tr, f_c_va, f_c_tr > 0.1, f_c_va > 0.1, trig_innov, r2_c_tr, r2_c_in)

                    # Hypothesis (d): output-gated decay `(if (in? in g_toks) (scan~ dec ...) 0.0)`
                    if g_toks_merged:
                        g_tr = _fast_isin(x_tr, g_toks_merged, isin_lut)
                        if g_tr.any() and (~g_tr).any():
                            f_d_tr = np.where(g_tr, f_c_tr, 0.0)
                            r2_d_tr = _unsigned_r2_1d(f_d_tr, yc_sc, yss_sc)
                            r2_d_in = _in_tr_r2(f_d_tr, r2_d_tr)
                            if r2_d_in > r2_c_in + 0.02 and r2_d_tr > r2_c_tr + 0.02:
                                g_va = _fast_isin(x_va, g_toks_merged, isin_lut)
                                f_d_va = np.where(g_va, f_c_va, 0.0)
                                ex_d: Any = ["if", _in_set("in", g_toks_merged), ex_c, 0.0]
                                best_scan = ("topic-state", "ctx", ex_d, f_d_tr, f_d_va, f_d_tr > 0.1, f_d_va > 0.1, trig_innov, r2_d_tr, r2_d_in)

            # Emit `scan~` (`topic-state`) ONLY when it beats instantaneous by `>= +0.05 R²` on train; else emit `feature`!
            if (
                best_scan is not None
                and best_scan[8] >= best_inst[8] + 0.05
                and best_scan[9] >= best_inst[9] + 0.05
            ):
                ckind, pref, ex, best_f_tr, best_f_va, best_m_tr, best_m_va, best_trig, best_r2_tr, _ = best_scan
            else:
                ckind, pref, ex, best_f_tr, best_f_va, best_m_tr, best_m_va, best_trig, best_r2_tr, _ = best_inst

            if best_r2_tr < 0.18 or not (best_m_va.any() and (~best_m_va).any()):
                continue
            best_r2_va = _heldout_r2_1d(best_f_tr, grp_act_tr, best_f_va, grp_act_va)
            if best_r2_va < 0.14:
                continue

            b_dof = sum(g["dof"] for g in grp)
            e_dof = shrdlu.expr_dof(ex)
            if e_dof >= b_dof:
                continue

            ab_grp = {}
            if not skip_causal:
                for g in grp:
                    ov_tr_u = g["act_tr"] * g["sgn"]
                    off_val = float(ov_tr_u[~best_m_tr].mean()) if (~best_m_tr).any() else float(ov_tr_u.mean())
                    ab_grp[f"L{g['l']} OV {g['h']}.{g['c']}"] = torch.full((1, T), off_val, device=dev, dtype=dt)
            kl_on, kl_off = _val_kl_on_off(best_m_va, ablate=ab_grp)
            if not skip_causal and kl_on <= max(1e-5, 1.25 * kl_off):
                continue

            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][best_m_tr].mean()) if best_m_tr.any() else 1.0
                w_s_sum += a_sc * _s_write_dvec(g["l"], "attn", g["wo"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "attn", g["wo"])
            pending_sc.append({
                "grp": grp, "ckind": ckind, "pref": pref, "ex": ex,
                "best_f_tr": best_f_tr, "best_f_va": best_f_va,
                "best_m_tr": best_m_tr, "best_m_va": best_m_va,
                "best_trig": best_trig, "r2_tr": best_r2_tr, "r2_va": best_r2_va,
                "a_med_g": a_med_g, "dec_c": dec_c, "b_dof": b_dof, "e_dof": e_dof,
                "kl_on": kl_on, "kl_off": kl_off, "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })

        if pending_sc:
            sc_s_sharps = _batch_sharp_dvecs(W_E_dt, [p["w_s_sum"] for p in pending_sc], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            sc_r_sharps = _batch_sharp_dvecs(W_U_dt, [p["w_r_sum"] for p in pending_sc], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            for p_it, (pol_sg, tgt_sg, ef_sg, _), (pol_g, tgt_g, ef_g, mean_g) in zip(pending_sc, sc_s_sharps, sc_r_sharps):
                grp = p_it["grp"]
                ckind = p_it["ckind"]
                grp_basis = _classify_basis(False, pol_sg, pol_g)
                cname = _slug_name(p_it["pref"], p_it["best_trig"], decode_token, used_names)
                gl = _gloss_tokens(p_it["best_trig"][:4], decode_token)
                sc_ex_g = None
                if pol_g in ("boost", "suppress") and tgt_g:
                    acc_scale = 1.0
                    if ckind == "topic-state":
                        p_trig = float(p_it["best_m_tr"].mean())
                        eff_len = min(float(T), 1.0 / max(1e-3, 1.0 - p_it["dec_c"]))
                        acc_scale = max(1.0, p_trig * eff_len)
                    w_eff = _round_clean(abs(mean_g / (max(rho_out_tr, 1e-6) * acc_scale)))
                    if float(w_eff) > 0.05:
                        sc_ex_g = _vote_rule(cname, tgt_g, w_eff, pol=pol_g, is_real=(ckind == "topic-state"))
                        gl += f" => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                        combine_rules.append((sc_ex_g, _gloss_tokens(tgt_g[:4], decode_token)))
                u_ids = [f"L{g['l']} OV {g['h']}.{g['c']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind=ckind, expr=p_it["ex"], score_expr=sc_ex_g, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=p_it["b_dof"], expr_dof=p_it["e_dof"],
                    ablate_kl=round(p_it["kl_on"], 5), control_kl=round(p_it["kl_off"], 5),
                    metrics={
                        "basis": grp_basis, "alpha_med": round(p_it["a_med_g"], 4), "n_units": len(grp),
                        "r2_tr": round(p_it["r2_tr"], 4), "r2_va": round(p_it["r2_va"], 4),
                        "s_out": tgt_sg[:5], "s_energy": round(ef_sg, 3),
                        "r_out": tgt_g[:5], "r_energy": round(ef_g, 3),
                    },
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="bgdn",
                    head=grp[0]["h"] if len(grp) == 1 else None,
                    notes=f"[{grp_basis}] monosemantic {ckind} ({len(grp)} OV units, α={p_it['a_med_g']:.3f}): {gl}",
                ))
                stream_exprs.append((cname, p_it["ex"], ckind, gl))
                # Store exact symbolic simulation (NEVER raw neural activations!)
                stream_info[cname] = {
                    "kind": "real" if ckind == "topic-state" else "bool",
                    "act_tr": p_it["best_f_tr"], "act_va": p_it["best_f_va"],
                    "bool_tr": p_it["best_m_tr"], "bool_va": p_it["best_m_va"], "gloss": gl,
                    "decay": float(p_it["dec_c"]) if ckind == "topic-state" else 0.0,
                    "layer": lyrs[0], "sublayer": "attn",
                }
                for g in grp:
                    claimed_ov.add((g["l"], g["h"], g["c"]))
                    lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['c']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} OV {g['h']}.{g['c']}"] = cname

    # =============================================================================================
    # FAMILY 3: bGDN QK-Slot Associative Memory, Stateless Shift, Sharp-Reset Latch & Multi-Channel EMA
    # =============================================================================================
    bgdn_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum() + scores["alpha"][l, h] + scores["beta"][l, h])
            if sc > 0:
                bgdn_head_rank.append((sc, l, h))
    bgdn_head_rank.sort(key=lambda z: -z[0])

    def _qk_eq_neq_dot_stats(
        qr_sp: np.ndarray,
        kh_sp: np.ndarray,
        qt_sp: np.ndarray,
        kt_sp: np.ndarray,
        has_sp: np.ndarray,
        last_sp: np.ndarray,
    ) -> tuple[int, int, float, float, float]:
        """Compute `(cnt_eq, cnt_neq, mean_eq, mean_neq, std_neq)` without full `[B, T, T]` allocation."""
        B_sp = int(qr_sp.shape[0])
        if B_sp * T * T <= 2_000_000:
            tril_1 = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
            cs_b = max(1, 500_000 // max(1, T * T))
            cnt_eq, cnt_neq = 0, 0
            sum_eq, sum_neq, sum_sq_neq = 0.0, 0.0, 0.0
            for b0 in range(0, B_sp, cs_b):
                b1 = min(B_sp, b0 + cs_b)
                eq_c = (qt_sp[b0:b1, :, None] == kt_sp[b0:b1, None, :]) & (qt_sp[b0:b1, :, None] >= 0) & tril_1
                neq_c = (~eq_c) & tril_1
                n_e = int(eq_c.sum())
                n_ne = int(neq_c.sum())
                if n_e == 0 and n_ne == 0:
                    continue
                dots_c = np.matmul(qr_sp[b0:b1], np.swapaxes(kh_sp[b0:b1], -1, -2))
                if n_e > 0:
                    sum_eq += float(dots_c[eq_c].sum(dtype=np.float64))
                    cnt_eq += n_e
                if n_ne > 0:
                    d_ne = dots_c[neq_c].astype(np.float64)
                    sum_neq += float(d_ne.sum())
                    sum_sq_neq += float(np.dot(d_ne, d_ne))
                    cnt_neq += n_ne
            if cnt_eq == 0 or cnt_neq == 0:
                return cnt_eq, cnt_neq, 0.0, 0.0, 0.0
            m_eq = sum_eq / cnt_eq
            m_ne = sum_neq / cnt_neq
            v_ne = max(0.0, sum_sq_neq / cnt_neq - m_ne * m_ne)
            return cnt_eq, cnt_neq, m_eq, m_ne, math.sqrt(v_ne)
        # Large `B * T * T > 2M`: O(B * T log T) matched pairs + deterministic sampled unmatched strictly-past pairs!
        b_eq, t_eq = np.nonzero(has_sp)
        cnt_eq = int(b_eq.size)
        if cnt_eq == 0 or T < 2:
            return 0, 0, 0.0, 0.0, 0.0
        s_eq = last_sp[b_eq, t_eq]
        dots_eq = np.sum(qr_sp[b_eq, t_eq] * kh_sp[b_eq, s_eq], axis=-1, dtype=np.float64)
        n_samp = max(4096, min(32768, 4 * cnt_eq))
        b_u = rng.integers(0, B_sp, size=n_samp)
        t_u = rng.integers(1, T, size=n_samp)
        s_u = (rng.random(n_samp) * t_u).astype(np.int64)
        keep_u = (qt_sp[b_u, t_u] != kt_sp[b_u, s_u]) | (qt_sp[b_u, t_u] < 0)
        if not keep_u.any():
            return cnt_eq, 0, float(dots_eq.mean()), 0.0, 0.0
        dots_ne = np.sum(qr_sp[b_u[keep_u], t_u[keep_u]] * kh_sp[b_u[keep_u], s_u[keep_u]], axis=-1, dtype=np.float64)
        return cnt_eq, int(dots_ne.size), float(dots_eq.mean()), float(dots_ne.mean()), float(dots_ne.std())

    for sc_h, l, h in bgdn_head_rank[:top_k_qk_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        alpha = _layer_col_cpu(l, "alpha", h)
        beta = _layer_col_cpu(l, "beta", h)
        a_med = float(np.median(alpha[:vs]))
        a_q05 = float(np.quantile(alpha[:vs], 0.05))
        b_q95 = float(np.quantile(beta[:vs], 0.95))

        # Stateless shift (per-channel lag!)
        v_lags = [_conv_lag_unit(ly.v_conv[h, c]) for c in range(D)]
        v_active_e = np.sum(ly.v_conv[h].astype(np.float64) ** 2, axis=0)
        dom_v_lag = int(len(v_active_e) - 1 - int(np.argmax(v_active_e))) if float(v_active_e.sum()) > 1e-12 else 0
        dom_v_ch = [c for c, (vl, vf) in enumerate(v_lags) if vl == dom_v_lag and vf >= 0.70 and (l, h, c) not in claimed_ov]
        if a_med < 0.12 and 1 <= dom_v_lag < T and len(dom_v_ch) >= max(1, D // 4):
            ab_kl = 1.0
            if not skip_causal:
                ov_tr = base_run.layers[l]["ov"][:vs]
                ab_ch = {f"L{l} OV {h}.{c}": ov_tr[:, :, h * D + c].mean(dim=0, keepdim=True) for c in dom_v_ch}
                ab_kl, _ = _val_kl_stats(ablate=ab_ch, mask=pm_val, need_tail=False)
            if skip_causal or ab_kl > 1e-4:
                ex = ["prev", "in", dom_v_lag]
                b_dof_s = sum(_ov_unit_dof(ly, h, c) for c in dom_v_ch)
                e_dof_s = shrdlu.expr_dof(ex)
                if e_dof_s < b_dof_s:
                    cname = _slug_name(f"prev{dom_v_lag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in dom_v_ch]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="shift", expr=ex, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_s, expr_dof=e_dof_s,
                        ablate_kl=round(ab_kl, 5), metrics={"v_lag": dom_v_lag, "n_channels": len(dom_v_ch), "alpha_med": round(a_med, 4)},
                        is_hole=False, gloss=f"lag-{dom_v_lag} token shift", layer=l, sublayer="bgdn", head=h,
                        notes=f"stateless lag-{dom_v_lag} conv shift ({len(dom_v_ch)}/{D} OV channels, α={a_med:.3f})",
                    ))
                    stream_exprs.append((cname, ex, "shift", f"lag-{dom_v_lag} token shift"))
                    for c in dom_v_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Multi-channel decaying `vec` `ema` scan `(ema dec (one-hot in))` on unclaimed decaying OV banks (works for ALL V!)
        uncl_ch = [c for c in range(D) if (l, h, c) not in claimed_ov and ly.ov[h, c, 2].any()]
        if (
            0.35 <= a_med <= 0.985
            and float(np.std(alpha[:vs])) < 0.08
            and len(uncl_ch) >= max(4, D // 3)
            and int(base_run.layers[l]["ov"].shape[1]) == T
        ):
            dec_e = round(min(0.994, max(0.35, float(a_med))), 3)
            # Compute `ema_d` directly in R^d via O(B*T) chunked scan + randomized subspace iteration (ZERO `[T, T]` / MPS `eigh`!)
            with torch.no_grad():
                E_tr_t = _chunked_ema_scan_torch(
                    W_E_dev[x_tr_dev], dec_e, time_dim=1, scale_one_minus_a=True, chunk=64,
                ).reshape(-1, d)
                E_va_t = _chunked_ema_scan_torch(
                    W_E_dev[x_val], dec_e, time_dim=1, scale_one_minus_a=True, chunk=64,
                ).reshape(-1, d)
                r_proj = min(d, max(8, len(uncl_ch)), 32)
                if r_proj < d:
                    Xc_t = E_tr_t - E_tr_t.mean(dim=0, keepdim=True)
                    G_e = Xc_t.T @ Xc_t
                    U_r_t = _top_eigvecs_subspace_iter(G_e, r_proj, oversample=8, n_iter=3, seed=0)
                    X_ema_tr = (E_tr_t @ U_r_t).cpu().numpy().astype(np.float64)
                    X_ema_va = (E_va_t @ U_r_t).cpu().numpy().astype(np.float64)
                    del Xc_t, G_e, U_r_t
                else:
                    X_ema_tr = E_tr_t.cpu().numpy().astype(np.float64)
                    X_ema_va = E_va_t.cpu().numpy().astype(np.float64)
                del E_tr_t, E_va_t
            ov_h_all = _layer_cols_cpu(l, "ov", [h * D + c for c in uncl_ch])
            pred_ov_va, _ = _fit_linear_proj(
                X_ema_tr, ov_h_all[:vs].reshape(-1, len(uncl_ch)), X_ema_va, ridge=1e-2
            )
            r2_ema = _r2_multi(ov_h_all[vs:].reshape(-1, len(uncl_ch)), pred_ov_va)
            if r2_ema >= 0.72:
                ab_kl_e = 1.0
                if not skip_causal:
                    ov_tr_t = base_run.layers[l]["ov"][:vs]
                    ab_e = {f"L{l} OV {h}.{c}": ov_tr_t[:, :, h * D + c].mean(dim=0, keepdim=True) for c in uncl_ch}
                    ab_kl_e, _ = _val_kl_stats(ablate=ab_e, mask=pm_val, need_tail=False)
                ex_ema = ["ema", dec_e, ["one-hot", "in"]] if C == V else ["ema", dec_e, ["one-hot", "in", V]]
                b_dof_e = sum(_ov_unit_dof(ly, h, c) for c in uncl_ch)
                e_dof_e = shrdlu.expr_dof(ex_ema)
                if (skip_causal or ab_kl_e > 1e-4) and e_dof_e < b_dof_e:
                    cname = _slug_name("ema-tok", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in uncl_ch]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="vec-ema", expr=ex_ema, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_e, expr_dof=e_dof_e,
                        ablate_kl=round(ab_kl_e, 5),
                        metrics={"decay": dec_e, "n_channels": len(uncl_ch), "val_r2": round(r2_ema, 3)},
                        is_hole=False, gloss=f"multi-channel token EMA (decay={dec_e}, R²={r2_ema:.2f})",
                        layer=l, sublayer="bgdn", head=h,
                        notes=f"multi-channel vec ema ({len(uncl_ch)}/{D} OV chs, dec={dec_e}, val_r2={r2_ema:.3f})",
                    ))
                    stream_exprs.append((cname, ex_ema, "vec-ema", f"multi-channel token EMA (dec={dec_e})"))
                    for c in uncl_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Sharp-reset write-gated latch (`alpha -> 0` with `beta` active on trigger tokens)
        if a_q05 < 0.12 and a_med > 0.65:
            uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
            means = np.bincount(inv.reshape(-1), weights=alpha[:vs].reshape(-1)) / np.maximum(cnts, 1)
            rst = sorted(
                [(int(t), int(c), float(m)) for t, c, m in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()) if c >= 2 and m < 0.18],
                key=lambda z: (-z[1], z[2]),
            )
            trig_ids = [z[0] for z in rst[: cfg.max_set_tokens]]
            if trig_ids:
                tm_va = _fast_isin(x_va, trig_ids, isin_lut)
                if tm_va.any() and (~tm_va).any():
                    a_on, a_off = float(alpha[vs:][tm_va].mean()), float(alpha[vs:][~tm_va].mean())
                    b_on, b_off = float(beta[vs:][tm_va].mean()), float(beta[vs:][~tm_va].mean())
                    if a_on < 0.25 and a_off > 0.55 and b_on >= 0.30 and b_on >= 0.50 * b_off:
                        sym_kl, ctrl_kl = 0.0, 1.0
                        if not skip_causal:
                            a_hi = float(np.median(alpha[:vs][~_fast_isin(x_tr, trig_ids, isin_lut)]))
                            a_sym = np.where(tm_va, 0.0, a_hi).astype(np.float32)
                            ctrl_m = rng.permutation(tm_va.reshape(-1)).reshape(tm_va.shape)
                            a_ctrl = np.where(ctrl_m, 0.0, a_hi).astype(np.float32)
                            sym_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=dev)}, mask=pm_val, need_tail=False)
                            ctrl_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=dev)}, mask=pm_val, need_tail=False)
                        if skip_causal or (sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50):
                            v_src: Any = ["prev", "in", dom_v_lag] if (1 <= dom_v_lag < T and len(dom_v_ch) >= D // 2) else "in"
                            ex = ["latch", _in_set("in", trig_ids), v_src, "'none"]
                            b_dof_l = _head_bank_dof(ly, h)
                            e_dof_l = shrdlu.expr_dof(ex)
                            if e_dof_l < b_dof_l:
                                cname = _slug_name("latch", trig_ids, decode_token, used_names)
                                gl = _gloss_tokens(trig_ids[:4], decode_token)
                                u_ids = [f"L{l} ALPHA {h}", f"L{l} BETA {h}"] + [f"L{l} OV {h}.{c}" for c in range(D) if ly.ov[h, c, 2].any()]
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="latch", expr=ex, units=u_ids, layers=[l],
                                    relp_score=sc_h, bank_dof=b_dof_l, expr_dof=e_dof_l,
                                    causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5),
                                    metrics={"val_alpha_on": round(a_on, 4), "val_beta_on": round(b_on, 4)},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"write-gated sharp-reset latch ({gl}, c_kl={sym_kl:.4f} vs ctrl={ctrl_kl:.4f})",
                                ))
                                stream_exprs.append((cname, ex, "latch", gl))
                                lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_l
                                for c in range(D):
                                    claimed_ov.add((l, h, c))
                                continue

        # Associative QK-slot circuit (reusing cached `lift_ctx.bgdn_slot_ov(l)`!)
        q_e_tap = np.sum(ly.q_conv[h].astype(np.float64) ** 2, axis=0)
        k_e_tap = np.sum(ly.k_conv[h].astype(np.float64) ** 2, axis=0)
        q_lag = int(len(q_e_tap) - 1 - int(np.argmax(q_e_tap))) if float(q_e_tap.sum()) > 1e-12 else 0
        k_lag = int(len(k_e_tap) - 1 - int(np.argmax(k_e_tap))) if float(k_e_tap.sum()) > 1e-12 else 0
        if q_lag < T and k_lag < T and dom_v_lag < T:
            qr_t = base_run.layers[l]["q_routed"]
            kh_t = base_run.layers[l]["k"]
            if int(qr_t.shape[1]) != T or int(kh_t.shape[1]) != T:
                continue
            qr = qr_t[:, :, h].detach().float().cpu().numpy()
            kh = kh_t[:, :, h].detach().float().cpu().numpy()
            qt_tr, kt_tr = _lag_arr(x_tr, q_lag), _lag_arr(x_tr, k_lag)
            qt_va, kt_va = _lag_arr(x_va, q_lag), _lag_arr(x_va, k_lag)
            has_kv_tr, last_m_tr = _strict_past_kv_match(kt_tr, qt_tr)
            has_kv_va, last_m_va = _strict_past_kv_match(kt_va, qt_va)
            n_eq_tr, _, m_eq_tr, m_neq_tr, _ = _qk_eq_neq_dot_stats(qr[:vs], kh[:vs], qt_tr, kt_tr, has_kv_tr, last_m_tr)
            n_eq_va, n_neq_va, m_eq_va, m_neq_va, std_neq_va = _qk_eq_neq_dot_stats(qr[vs:], kh[vs:], qt_va, kt_va, has_kv_va, last_m_va)
            if n_eq_tr >= 8 and n_eq_va >= 8 and n_neq_va >= 20:
                diff_tr = float(m_eq_tr - m_neq_tr)
                diff_va = float(m_eq_va - m_neq_va)
                z_kv = abs(diff_va) / (std_neq_va + 1e-6)
                if diff_tr * diff_va > 0 and z_kv >= 2.2 and abs(diff_va) >= 0.12:
                    nw_kl = 1.0
                    if not skip_causal:
                        nw_kl, _ = _val_kl_stats(
                            ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=dev, dtype=torch.float32)},
                            mask=pm_val, need_tail=False,
                        )
                    if skip_causal or nw_kl > 1e-4:
                        s_ov_all = lift_ctx.bgdn_slot_ov(l)
                        if s_ov_all is not None:
                            slot_ov = s_ov_all[h]
                            slot_e = slot_ov.sum(axis=1)
                            ov_e = slot_ov.sum(axis=0)
                            top_slots = [int(c) for c in np.argsort(-slot_e)[: max(4, D // 4)] if slot_e[c] > 0.05 * max(float(slot_e.max()), 1e-12)]
                            top_ovs = [int(c) for c in np.argsort(-ov_e)[: max(4, D // 2)] if ov_e[c] > 0.05 * max(float(ov_e.max()), 1e-12)]
                        else:
                            top_slots = list(range(min(4, D)))
                            top_ovs = [c for c in range(D) if ly.ov[h, c, 2].any()]

                        vt_tr = _lag_arr(x_tr, dom_v_lag)
                        polarity = "neutral"
                        w_kv_eff = 1.0
                        if has_kv_tr.any() and top_ovs:
                            ov_tr_kv = _layer_cols_cpu(l, "ov", slice(h * D, (h + 1) * D), end_b=vs).astype(np.float64)
                            Wo_sel = ly.ov[h, top_ovs, 2].astype(np.float64)
                            Wo_kv = (
                                Wo_sel @ rs_lenses.r_conditioned(l, "attn", W_U_dev).T
                                if rs_lenses is not None
                                else (Wo_sel * _bank_readout_w(l))
                            )
                            b_i, t_i = np.where(has_kv_tr)
                            ret_tok = vt_tr[b_i, last_m_tr[b_i, t_i]]
                            val_m = (ret_tok >= 0) & (ret_tok < C)
                            if val_m.any():
                                w_kv = (ov_tr_kv[:, :, top_ovs] @ Wo_kv)[b_i[val_m], t_i[val_m]]
                                kv_dots = np.sum(w_kv * W_U_np[ret_tok[val_m]], axis=-1)
                                pr_kv = float((kv_dots > 0).mean())
                                dm_kv = float(kv_dots.mean())
                                if pr_kv >= max(0.55, cfg.min_copy_boost) and dm_kv > 0:
                                    polarity = "copy"
                                    w_kv_eff = float(_round_clean(max(0.1, dm_kv / max(rho_out_tr, 1e-6))))
                                elif pr_kv <= 0.35 and dm_kv < 0:
                                    polarity = "suppress"
                                    w_kv_eff = float(_round_clean(max(0.1, -dm_kv / max(rho_out_tr, 1e-6))))
                        k_ex: Any = ["prev", "in", k_lag] if k_lag > 0 else "in"
                        v_ex: Any = ["prev", "in", dom_v_lag] if dom_v_lag > 0 else "in"
                        q_ex: Any = ["prev", "in", q_lag] if q_lag > 0 else "in"
                        dec = _round_clean(a_med, tol=0.02)
                        is_hard_kv = float(dec) >= 0.98 or V > cfg.max_discrete_table
                        if is_hard_kv:
                            ex_kv: Any = ["dict-lookup", k_ex, v_ex, q_ex, "'none"]
                        elif C == V:
                            ex_kv = ["ref", ["scan-dict~", dec, k_ex, ["one-hot", v_ex]], q_ex]
                        else:
                            ex_kv = ["dict-lookup", k_ex, v_ex, q_ex, "'none"]
                            is_hard_kv = True
                        b_dof_kv = _head_bank_dof(ly, h)
                        e_dof_kv = shrdlu.expr_dof(ex_kv)
                        if e_dof_kv < b_dof_kv:
                            cname = _slug_name("kv-mem", [], decode_token, used_names)
                            u_ids = [f"L{l} QK {h}.{c}" for c in top_slots] + [f"L{l} OV {h}.{c}" for c in top_ovs]
                            sc_kv = None
                            if C >= V and polarity in ("copy", "suppress"):
                                if is_hard_kv:
                                    sc_kv = _score_copy_expr(cname, w_kv_eff, polarity=polarity)
                                else:
                                    w_s = w_kv_eff if polarity == "copy" else _round_clean(-abs(w_kv_eff))
                                    sc_kv = ["*", cname, w_s]
                                combine_rules.append((sc_kv, f"associative {polarity}"))
                            circuits.append(_CircuitEntry(
                                name=cname, kind="kv-get", expr=ex_kv, score_expr=sc_kv, units=u_ids, layers=[l],
                                relp_score=sc_h, bank_dof=b_dof_kv, expr_dof=e_dof_kv,
                                ablate_kl=round(nw_kl, 5),
                                metrics={"kv_z": round(z_kv, 2), "n_slots": len(top_slots), "n_ov": len(top_ovs), "readout_polarity": polarity, "beta_q95": round(b_q95, 2)},
                                is_hole=False, gloss=f"associative memory ({len(top_slots)} QK slots -> {len(top_ovs)} OV, {polarity})",
                                layer=l, sublayer="bgdn", head=h,
                                notes=f"QK-slot dict-lookup/scan-dict~ ({polarity}, z={z_kv:.2f}, {len(top_slots)} slots -> {len(top_ovs)} OVs)",
                            ))
                            stream_exprs.append((cname, ex_kv, "kv-get", f"associative memory ({polarity})"))
                            lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_kv
                            for c in top_ovs:
                                claimed_ov.add((l, h, c))

    _release_owned_layer_keys("bgdn", ("q_routed", "k"))

    # --- Mechanism 3A: Richer bGDN Multi-Slot KV / Latch / Reflections / Dynamic α_t / Since Lifter ---
    _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
        struct_classes=struct_classes,
    )
    _release_owned_layer_keys("bgdn", ("q", "q_routed", "k", "A", "o", "alpha", "beta"))

    # =============================================================================================
    # FAMILY 4: bTGA Attention-Neuron Circuits (Induction, Duplicate-Copy, Split-Q/K + Routed OV)
    # =============================================================================================
    btga_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum())
            if sc > 0:
                btga_head_rank.append((sc, l, h))
    btga_head_rank.sort(key=lambda z: -z[0])

    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        q_l_t = base_run.layers[l]["q"]
        k_l_t = base_run.layers[l]["k"]
        A_l_t = base_run.layers[l]["A"]
        if int(q_l_t.shape[1]) != T or int(k_l_t.shape[1]) != T or int(A_l_t.shape[2]) != T:
            continue
        if vs * ly.heads * T * T > 16_000_000:
            cs_pc = max(1, min(8, 16_000_000 // max(1, ly.heads * T * T)))
            rms_sq_acc: torch.Tensor | None = None
            sgn_acc: torch.Tensor | None = None
            for sb in range(0, vs, cs_pc):
                eb = min(vs, sb + cs_pc)
                rc_b, sc_b = lens.btga_pair_credits(
                    ly, q_l_t[sb:eb].to(dev), k_l_t[sb:eb].to(dev),
                    A_l_t[sb:eb].to(dev), causal=lst.causal,
                )
                w_b = float(eb - sb) / float(max(1, vs))
                r2_b = rc_b.float().square() * w_b
                s_b = sc_b.float() * w_b
                rms_sq_acc = r2_b if rms_sq_acc is None else (rms_sq_acc + r2_b)
                sgn_acc = s_b if sgn_acc is None else (sgn_acc + s_b)
                del rc_b, sc_b, r2_b, s_b
            assert rms_sq_acc is not None and sgn_acc is not None
            btga_credits[l] = (rms_sq_acc.clamp_min(0.0).sqrt().cpu().numpy(), sgn_acc.cpu().numpy())
        else:
            rms_c, sgn_c = lens.btga_pair_credits(
                ly, q_l_t[:vs].to(dev), k_l_t[:vs].to(dev),
                A_l_t[:vs].to(dev), causal=lst.causal,
            )
            btga_credits[l] = (rms_c.cpu().numpy(), sgn_c.cpu().numpy())

    can_cur_pos = bool(lst.pos_embed or lst.arch != "btga")
    pos_cur_ex: Any = "pos" if lst.pos_embed else ["cur-pos"]

    btga_head_iter = btga_head_rank if scan_all_eff else btga_head_rank[:top_k_btga_heads]
    if btga_head_iter:
        prev_tok_tr = _lag_arr(x_tr, 1)
        prev2_tr = _lag_arr(x_tr, 2) if T > 2 else prev_tok_tr
        prev_tok_va = _lag_arr(x_va, 1)
        prev2_va = _lag_arr(x_va, 2) if T > 2 else prev_tok_va

        # O(B * T log T) induction & duplicate match precomputation (zero `[B, T, T]` when `B * T * T > 2M`!)
        has_ind_tr, ind_s_tr = _strict_past_kv_match(prev_tok_tr, x_tr)
        has_ind_va, ind_s_va = _strict_past_kv_match(prev_tok_va, x_va)
        x_tr_nb = x_tr.copy()
        x_va_nb = x_va.copy()
        if T > 0:
            x_tr_nb[:, 0] = -1
            x_va_nb[:, 0] = -1
        has_dup_tr, dup_s_tr = _strict_past_kv_match(x_tr_nb, x_tr)
        has_dup_va, dup_s_va = _strict_past_kv_match(x_va_nb, x_va)
        _use_dense_btga_masks = (B * T * T <= 2_000_000)
        if _use_dense_btga_masks:
            tril_past_bt: np.ndarray | None = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
            ind_mask_tr: np.ndarray | None = (x_tr[:, :, None] == prev_tok_tr[:, None, :]) & (prev_tok_tr[:, None, :] >= 0) & tril_past_bt
            ind_mask_va: np.ndarray | None = (x_va[:, :, None] == prev_tok_va[:, None, :]) & (prev_tok_va[:, None, :] >= 0) & tril_past_bt
            dup_mask_tr: np.ndarray | None = (x_tr[:, :, None] == x_tr[:, None, :]) & tril_past_bt
            dup_mask_tr[:, :, 0] = False
        else:
            tril_past_bt = None
            ind_mask_tr = None
            ind_mask_va = None
            dup_mask_tr = None
        # Control match indices `tgt_k` (O(B * T log T), zero `[B, T, T]`!):
        ind_ctrl_f_va, ind_ctrl_s_va = _strict_past_kv_match(prev2_va, x_va)
        ind_ctrl_tgt_va = np.where(ind_ctrl_f_va, ind_ctrl_s_va, 0)
        ind_ctrl_f_tr, ind_ctrl_s_tr = _strict_past_kv_match(prev2_tr, x_tr)
        ind_ctrl_tgt_tr = np.where(ind_ctrl_f_tr, ind_ctrl_s_tr, 0)
        dup_sym_tgt_va = np.where(has_dup_va, dup_s_va, 0)
        dup_ctrl_f_va, dup_ctrl_s_va = _strict_past_kv_match(x_va_nb, prev2_va)
        dup_ctrl_tgt_va = np.where(dup_ctrl_f_va, dup_ctrl_s_va, 0)
        dup_ctrl_f_tr, dup_ctrl_s_tr = _strict_past_kv_match(x_tr_nb, prev2_tr)
        dup_ctrl_tgt_tr = np.where(dup_ctrl_f_tr, dup_ctrl_s_tr, 0)
        pos_j_f4 = np.arange(T, dtype=np.int64)[None, :]
        max_tok_f4 = max(int(x_tr.max()) if x_tr.size else 0, int(x_va.max()) if x_va.size else 0, 1)
        stride_bi_f4 = max_tok_f4 + 1
        k_bi_va_f4 = np.where((prev2_va >= 0) & (prev_tok_va >= 0), prev2_va.astype(np.int64) * stride_bi_f4 + prev_tok_va.astype(np.int64), -1)
        q_bi_va_f4 = np.where((prev_tok_va >= 0) & (x_va >= 0), prev_tok_va.astype(np.int64) * stride_bi_f4 + x_va.astype(np.int64), -1)
        bi_f_va_f4, bi_s_va_f4 = _strict_past_kv_match(k_bi_va_f4, q_bi_va_f4)

    for sc_h, l, h in btga_head_iter:
        ly = lst.layers[l]
        D = ly.head_dim
        if l not in btga_credits or int(base_run.layers[l]["A"].shape[2]) != T or int(base_run.layers[l]["ov"].shape[1]) != T:
            continue
        # Slice `A[:vs, h]` per-head directly instead of caching full `[B, H, T, T]` float32 in `_layer_cpu_cache`!
        A_tr = base_run.layers[l]["A"][:vs, h].detach().float().cpu().numpy()
        r_in_tr = base_run.resid[f"L{l} attn"][:vs].to(dev)
        r_in_va = base_run.resid[f"L{l} attn"][vs:].to(dev)
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=dev, dtype=r_in_va.dtype)
        v_h_tr = F.rms_norm(r_in_tr, (d,), None, EPS) @ Wv_h.T
        v_h_va = F.rms_norm(r_in_va, (d,), None, EPS) @ Wv_h.T
        ov_tr_h = _layer_cols_cpu(l, "ov", slice(h * D, (h + 1) * D), end_b=vs).astype(np.float64)

        def _gather_v_route(v_h: torch.Tensor, tgt_k_np: np.ndarray) -> torch.Tensor:
            """Exact O(B * T) replacement for `torch.matmul(_last_match_or_bos(mask), v_h)`."""
            B_v = int(v_h.shape[0])
            idx_t = torch.as_tensor(np.ascontiguousarray(tgt_k_np, dtype=np.int64), device=dev, dtype=torch.long)
            b_ar = torch.arange(B_v, device=dev, dtype=torch.long).unsqueeze(1)
            return v_h[b_ar, idx_t]

        def _patch_ch_route_val(tgt_sym_np: np.ndarray, tgt_ctrl_np: np.ndarray, chs: list[int], mask_np: np.ndarray) -> tuple[float, float]:
            if skip_causal:
                return 0.0, 1.0
            o_s = _gather_v_route(v_h_va, tgt_sym_np)
            o_c = _gather_v_route(v_h_va, tgt_ctrl_np)
            pr_s = {(l, h, c): o_s[:, :, c] for c in chs}
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            m_dev = dev if (_use_hidden_kl or base_logits_val is None) else base_logits_val.device
            mt = torch.as_tensor(mask_np, device=m_dev, dtype=torch.bool)
            if pm_val is not None:
                both = mt & pm_val.to(m_dev).bool()
                mt = both if both.any() else mt
            s_kl, _ = _val_kl_stats(patch_route=pr_s, mask=mt, need_tail=False)
            c_kl, _ = _val_kl_stats(patch_route=pr_c, mask=mt, need_tail=False)
            return s_kl, c_kl

        def _ctrl_logit_diff_tr(tgt_ctrl_np: np.ndarray, chs: list[int], bi_arr: np.ndarray, ti_arr: np.ndarray, tok_arr: np.ndarray) -> float:
            if bi_arr.size == 0 or skip_causal:
                return 0.0
            o_c = _gather_v_route(v_h_tr, tgt_ctrl_np)
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            if _use_hidden_kl:
                hid_c_tr = _tr_logits(patch_route=pr_c, return_hidden=True)
                last_only_h = (int(hid_c_tr.shape[1]) == 1 and T > 1)
                if last_only_h:
                    lm = (ti_arr == T - 1)
                    if not lm.any():
                        return 0.0
                    bi_arr, ti_arr, tok_arr = bi_arr[lm], np.zeros(int(lm.sum()), dtype=np.int64), tok_arr[lm]
                bt_d = torch.as_tensor(bi_arr, device=dev, dtype=torch.long)
                tt_d = torch.as_tensor(ti_arr, device=dev, dtype=torch.long)
                tk_d = torch.as_tensor(tok_arr, device=dev, dtype=torch.long)
                ctrl_sel = (hid_c_tr[bt_d, tt_d].float() * W_U_dev[tk_d]).sum(dim=-1)
                if base_hidden_tr is not None:
                    base_sel = (base_hidden_tr[bt_d, tt_d].float() * W_U_dev[tk_d]).sum(dim=-1)
                else:
                    assert base_logits_tr is not None
                    if base_logits_tr.ndim == 2:
                        base_sel = base_logits_tr[bt_d.to(base_logits_tr.device), tk_d.to(base_logits_tr.device)].float().to(dev)
                    else:
                        base_sel = base_logits_tr[bt_d.to(base_logits_tr.device), tt_d.to(base_logits_tr.device), tk_d.to(base_logits_tr.device)].float().to(dev)
                return float((base_sel - ctrl_sel).mean().item())
            assert base_logits_tr is not None
            if base_logits_tr.ndim == 2:
                lm = (ti_arr == T - 1)
                if not lm.any():
                    return 0.0
                bt_b = torch.as_tensor(bi_arr[lm], device=base_logits_tr.device, dtype=torch.long)
                tk_b = torch.as_tensor(tok_arr[lm], device=base_logits_tr.device, dtype=torch.long)
                base_sel = base_logits_tr[bt_b, tk_b].float()
                lg_c_tr = _tr_logits(patch_route=pr_c)
                return float((base_sel - lg_c_tr[bt_b, tk_b].float()).mean().item())
            bt_b = torch.as_tensor(bi_arr, device=base_logits_tr.device, dtype=torch.long)
            tt_b = torch.as_tensor(ti_arr, device=base_logits_tr.device, dtype=torch.long)
            tk_b = torch.as_tensor(tok_arr, device=base_logits_tr.device, dtype=torch.long)
            base_sel = base_logits_tr[bt_b, tt_b, tk_b].float()
            lg_c_tr = _tr_logits(patch_route=pr_c)
            return float((base_sel - lg_c_tr[bt_b, tt_b, tk_b].float()).mean().item())

        # --- 4a(i). Sub-head Conditional Induction (distributional BOS-sink / bigram gating from `A_h` on `x_tr`!) ---
        (
            ex_ind,
            eff_ind_mask_tr,
            eff_ind_mask_va,
            eff_has_ind_tr,
            eff_has_ind_va,
            ind_mass_tr,
            ind_gate_mode,
            ind_sink_toks,
        ) = _detect_btga_induction_gating(
            A_tr, x_tr, x_va,
            ind_mask_tr, ind_mask_va, has_ind_tr, has_ind_va,
            prev_tok_tr, prev2_tr, prev_tok_va, prev2_va,
            tril_past_bt, pos_cur_ex,
            min_induction_mass=cfg.min_induction_mass,
            max_set_tokens=cfg.max_set_tokens,
            in_set_fn=_in_set,
            isin_lut=isin_lut,
        )
        if can_cur_pos and T >= 3 and ind_mass_tr >= cfg.min_induction_mass and eff_has_ind_tr.any() and eff_has_ind_va.any():
            b_i, t_i = np.where(eff_has_ind_tr)
            if eff_ind_mask_tr is not None:
                a_ind_tr = np.where(eff_ind_mask_tr, A_tr, -1.0)
                s_star_tr = a_ind_tr.argmax(axis=-1)
            else:
                s_star_tr = np.zeros((vs, T), dtype=np.int64)
                use_bi_m = "bigram" in ind_gate_mode
                for s_ci in range(0, b_i.size, 1024):
                    e_ci = min(b_i.size, s_ci + 1024)
                    bh_c, th_c = b_i[s_ci:e_ci], t_i[s_ci:e_ci]
                    m_c = (prev_tok_tr[bh_c] == x_tr[bh_c, th_c][:, None]) & (prev_tok_tr[bh_c] >= 0) & (pos_j_f4 < th_c[:, None])
                    if use_bi_m:
                        m_c &= (prev2_tr[bh_c] == prev_tok_tr[bh_c, th_c][:, None]) & (prev2_tr[bh_c] >= 0)
                    s_star_tr[bh_c, th_c] = np.where(m_c, A_tr[bh_c, th_c], -1.0).argmax(axis=-1)
            copied_tok_tr = x_tr[b_i, s_star_tr[b_i, t_i]]
            valid_c = (copied_tok_tr >= 0) & (copied_tok_tr < C)
            copy_chs: list[int] = []
            supp_chs: list[int] = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_c.any():
                b_v, t_v, tok_v = b_i[valid_c], t_i[valid_c], copied_tok_tr[valid_c]
                u_cop = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (
                    Wo_h @ rs_lenses.r_conditioned(l, "attn", W_U_dev).T
                    if rs_lenses is not None
                    else (Wo_h * _bank_readout_w(l))
                )
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_cop @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)
            pair_cred_h = btga_credits[l][0][h]
            k_bp = min(16, pair_cred_h.size)
            top_b = np.argpartition(-pair_cred_h.reshape(-1), k_bp - 1)[:k_bp]
            top_b = top_b[np.argsort(-pair_cred_h.reshape(-1)[top_b])]
            b_units = [
                f"L{l} B {h}.{wi // D}->{wi % D}"
                for wi in top_b.tolist()
                if pair_cred_h.reshape(-1)[wi] > 0.02 * max(1e-6, float(pair_cred_h.max()))
            ]

            base_s_va = bi_s_va_f4 if ("bigram" in ind_gate_mode) else ind_s_va
            tgt_sym_va = np.where(eff_has_ind_va, base_s_va, 0)
            e_dof_ind = shrdlu.expr_dof(ex_ind)

            for pol_tag, raw_chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not raw_chs:
                    continue
                chs = list(raw_chs)
                b_dof_ind = sum(_ov_unit_dof(ly, h, c) for c in chs) + len(b_units)
                if e_dof_ind >= b_dof_ind:
                    continue
                used_pure = False
                pure_chs = _filter_pure_induction_channels(chs, ov_tr_h, eff_has_ind_tr)
                if len(pure_chs) >= 4 and len(pure_chs) < len(chs):
                    b_dof_pure = sum(_ov_unit_dof(ly, h, c) for c in pure_chs) + len(b_units)
                    if e_dof_ind < b_dof_pure:
                        full_dot = abs(float(per_ch_dot[:, chs].sum()))
                        pure_dot = abs(float(per_ch_dot[:, pure_chs].sum()))
                        if full_dot <= 1e-12 or pure_dot >= 0.75 * full_dot:
                            chs = pure_chs
                            b_dof_ind = b_dof_pure
                            used_pure = True
                s_kl, c_kl = _patch_ch_route_val(tgt_sym_va, ind_ctrl_tgt_va, chs, eff_has_ind_va)
                if skip_causal or (s_kl < 0.85 * c_kl and s_kl <= 0.50):
                    mt_ind_tr = eff_has_ind_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_ind_tr.any():
                        mt_ind_tr = eff_has_ind_tr
                    bi_m, ti_m = np.where(mt_ind_tr)
                    cop_m = x_tr[bi_m, s_star_tr[bi_m, ti_m]]
                    vm_m = (cop_m >= 0) & (cop_m < C)
                    causal_dl = _ctrl_logit_diff_tr(ind_ctrl_tgt_tr, chs, bi_m[vm_m], ti_m[vm_m], cop_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_ind_eff = float(_round_clean(raw_w))
                    if w_ind_eff < 0.05:
                        continue
                    cname = _slug_name(f"ind-{pol_tag}", [], decode_token, used_names)
                    u_ids = b_units[:8] + [f"L{l} OV {h}.{c}" for c in chs]
                    sc_ind = _score_copy_expr(cname, w_ind_eff, polarity=pol_tag) if C >= V else None
                    if sc_ind is not None:
                        combine_rules.append((sc_ind, f"induction {pol_tag}"))
                    ind_metrics: dict[str, Any] = {
                        "ind_mass": round(ind_mass_tr, 3),
                        "ind_gate_mode": ind_gate_mode,
                        "n_ov_channels": len(chs),
                        "n_ov_channels_unfiltered": len(raw_chs),
                        "pure_filtered": used_pure,
                        "readout_polarity": pol_tag,
                        "logit_weight": w_ind_eff,
                    }
                    if ind_sink_toks:
                        ind_metrics["sink_toks"] = list(ind_sink_toks)
                    circuits.append(_CircuitEntry(
                        name=cname, kind="induction", expr=ex_ind, score_expr=sc_ind, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_ind, expr_dof=e_dof_ind,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics=ind_metrics,
                        is_hole=False, gloss=f"conditional induction {pol_tag} ({ind_gate_mode}, {len(chs)}/{D} OV channels, w={w_ind_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head induction {pol_tag} ({ind_gate_mode}, {len(chs)}/{D} OV chs, w={w_ind_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_ind, "induction", f"conditional induction ({pol_tag})"))
                    for bu in b_units:
                        lifted_unit_dof[bu] = 1
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)

        # --- 4a(ii). Sub-head Duplicate-Token Copy/Suppress OV Banks ---
        if can_cur_pos and T >= 3 and has_dup_tr.any():
            if dup_mask_tr is not None:
                dup_mass_tr = float((A_tr * dup_mask_tr).sum(axis=-1)[has_dup_tr].mean())
            else:
                bd_i, td_i = np.nonzero(has_dup_tr)
                dm_sum = 0.0
                for s_ci in range(0, bd_i.size, 1024):
                    e_ci = min(bd_i.size, s_ci + 1024)
                    bh_c, th_c = bd_i[s_ci:e_ci], td_i[s_ci:e_ci]
                    m_c = (x_tr[bh_c] == x_tr[bh_c, th_c][:, None]) & (pos_j_f4 >= 1) & (pos_j_f4 < th_c[:, None])
                    dm_sum += float((A_tr[bh_c, th_c] * m_c).sum())
                dup_mass_tr = dm_sum / float(bd_i.size)
        else:
            dup_mass_tr = 0.0
        if can_cur_pos and T >= 3 and dup_mass_tr >= 0.30 and has_dup_tr.any() and has_dup_va.any():
            b_i, t_i = np.where(has_dup_tr)
            dup_tok_tr = x_tr[b_i, t_i]
            valid_d = (dup_tok_tr >= 0) & (dup_tok_tr < C)
            copy_chs = []
            supp_chs = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_d.any():
                b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dup_tok_tr[valid_d]
                u_dup = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (
                    Wo_h @ rs_lenses.r_conditioned(l, "attn", W_U_dev).T
                    if rs_lenses is not None
                    else (Wo_h * _bank_readout_w(l))
                )
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_dup @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)

            ex_dup: Any = ["prev-same", "in", "in", "'none"]
            e_dof_dup = shrdlu.expr_dof(ex_dup)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_dup = sum(_ov_unit_dof(ly, h, c) for c in chs)
                if e_dof_dup >= b_dof_dup:
                    continue
                s_kl, c_kl = _patch_ch_route_val(dup_sym_tgt_va, dup_ctrl_tgt_va, chs, has_dup_va)
                if skip_causal or (s_kl < 0.85 * c_kl and s_kl <= 0.50):
                    mt_dup_tr = has_dup_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_dup_tr.any():
                        mt_dup_tr = has_dup_tr
                    bi_m, ti_m = np.where(mt_dup_tr)
                    dt_m = x_tr[bi_m, ti_m]
                    vm_m = (dt_m >= 0) & (dt_m < C)
                    causal_dl = _ctrl_logit_diff_tr(dup_ctrl_tgt_tr, chs, bi_m[vm_m], ti_m[vm_m], dt_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_dup_eff = float(_round_clean(raw_w))
                    if w_dup_eff < 0.05:
                        continue
                    cname = _slug_name(f"dup-{pol_tag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in chs]
                    sc_dup = _score_copy_expr(cname, w_dup_eff, polarity=pol_tag) if C >= V else None
                    if sc_dup is not None:
                        combine_rules.append((sc_dup, f"duplicate {pol_tag}"))
                    circuits.append(_CircuitEntry(
                        name=cname, kind="dup-copy", expr=ex_dup, score_expr=sc_dup, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_dup, expr_dof=e_dof_dup,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"dup_mass": round(dup_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_dup_eff},
                        is_hole=False, gloss=f"duplicate-token {pol_tag} ({len(chs)}/{D} OV channels, w={w_dup_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head duplicate-token {pol_tag} ({len(chs)}/{D} OV chs, w={w_dup_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_dup, "dup-copy", f"duplicate-token ({pol_tag})"))
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)

    # --- 4b. Split-Q/K Steering Circuits `(Q_i --B_{h,ij}--> K_j -> OV)` (binds routed OV units for peel!) ---
    attn_pair_cands: list[tuple[float, int, int, int, int, float, float]] = []
    for l, (rms_c, sgn_c) in btga_credits.items():
        ly = lst.layers[l]
        for h in range(ly.heads):
            pmag = rms_c[h]
            c_max = float(pmag.max()) if pmag.size else 0.0
            if c_max <= 1e-4:
                continue
            k_pick = min(10, pmag.size)
            top_fi = np.argpartition(-pmag.reshape(-1), k_pick - 1)[:k_pick]
            for fi in top_fi.tolist():
                qi, kj = divmod(fi, ly.head_dim)
                cred = float(pmag[qi, kj])
                if cred >= max(0.05, 0.15 * c_max):
                    attn_pair_cands.append((cred, l, h, qi, kj, float(ly.B[h, qi, kj]), float(sgn_c[h, qi, kj])))
    attn_pair_cands.sort(key=lambda z: -z[0])

    def _resolve_qk_driver(
        unit_name: str,
        side: str,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        layer_idx: int,
        w_vec: np.ndarray,
    ) -> dict[str, Any] | None:
        if in_edges_by_target and stream_info:
            src_sc: dict[str, float] = {}
            for e in in_edges_by_target.get(unit_name, ()):
                if str(e.get("side", "")) != side:
                    continue
                sn = unit_to_stream.get(str(e["source"]).rstrip("+-"))
                if sn and sn in stream_info:
                    src_sc[sn] = src_sc.get(sn, 0.0) + float(e["share"])
            a_f = a_tr.reshape(-1).astype(np.float32)
            an = float(np.linalg.norm(a_f)) + 1e-12
            for sn, esc in sorted(src_sc.items(), key=lambda kv: -kv[1]):
                si = stream_info[sn]
                sf = si["act_tr"].reshape(-1).astype(np.float32)
                corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
                if corr_s >= 0.45:
                    mv = si["bool_va"]
                    if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                        _materialize_stream(sn)
                        return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": mv, "gloss": sn, "edge_share": esc}
        bm = _find_bridge_aligned_rep(layer_idx, "attn", w_vec.astype(np.float64), a_tr, a_va)
        if bm is not None:
            sn, cos_w = bm
            si = stream_info[sn]
            _materialize_stream(sn)
            return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": si["bool_va"], "gloss": sn, "edge_share": cos_w}
        toks = _top_firing_tokens(a_tr, x_tr, max_tokens=5)
        if not toks:
            return None
        mv = _fast_isin(x_va, toks, isin_lut)
        if not (mv.any() and (~mv).any()):
            return None
        if float(a_va[mv].mean()) <= 2.2 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
            return None
        return {"rep": None, "expr": _in_set("in", toks), "toks": toks, "mask_va": mv, "gloss": _gloss_tokens(toks[:3], decode_token), "edge_share": 0.0}

    raw_pairs: list[dict[str, Any]] = []
    for cred, l, h, qi, kj, bval, sgn_cred in attn_pair_cands[: cfg.top_k_attn_pairs]:
        ly = lst.layers[l]
        if int(base_run.layers[l]["q"].shape[1]) != T or int(base_run.layers[l]["k"].shape[1]) != T:
            continue
        q_col = _layer_col_cpu(l, "q", (h, qi))
        k_col = _layer_col_cpu(l, "k", (h, kj))
        qa_tr, qa_va = q_col[:vs], q_col[vs:]
        ka_tr, ka_va = k_col[:vs], k_col[vs:]
        q_drv = _resolve_qk_driver(f"L{l} Q {h}.{qi}", "q", qa_tr, qa_va, layer_idx=l, w_vec=ly.q[h, qi])
        k_drv = _resolve_qk_driver(f"L{l} K {h}.{kj}", "k", ka_tr, ka_va, layer_idx=l, w_vec=ly.k[h, kj])
        if q_drv is None or k_drv is None:
            continue
        pos_sgn = (sgn_cred >= 0) if abs(sgn_cred) > 1e-6 else (bval > 0)
        routed_ovs = [
            str(e["target"]) for e in out_edges_by_source.get(f"L{l} Q {h}.{qi}", ())
            if str(e.get("side", "")) == "route" and float(e.get("share", 0.0)) >= 0.05
        ]
        # Fallback: if RelP route edges weren't populated for this Q unit, bind top live OV channels in head (l, h)
        if not routed_ovs:
            ov_sc_h = scores["ov"][l, h, : ly.head_dim]
            ov_max_h = float(ov_sc_h.max()) if ov_sc_h.size else 0.0
            if ov_max_h > 0:
                top_c = np.argsort(-ov_sc_h)[: min(4, ly.head_dim)]
                routed_ovs = [
                    f"L{l} OV {h}.{int(ci)}" for ci in top_c.tolist()
                    if ov_sc_h[ci] >= 0.25 * ov_max_h and (l, h, int(ci)) not in claimed_ov
                ]
        raw_pairs.append({
            "cred": cred, "l": l, "h": h, "qi": qi, "kj": kj, "bval": bval, "sgn_cred": sgn_cred,
            "q_drv": q_drv, "k_drv": k_drv, "pos_sgn": pos_sgn, "routed_ovs": routed_ovs,
            "dof": _qk_pair_dof(ly, h, qi, kj),
        })

    used_rp: set[int] = set()
    for i, p0 in enumerate(raw_pairs):
        if i in used_rp:
            continue
        pgrp = [p0]
        used_rp.add(i)
        for j in range(i + 1, len(raw_pairs)):
            if j in used_rp:
                continue
            pj = raw_pairs[j]
            if pj["pos_sgn"] != p0["pos_sgn"]:
                continue
            q_same = (
                (p0["q_drv"]["rep"] is not None and p0["q_drv"]["rep"] == pj["q_drv"]["rep"])
                or (bool(p0["q_drv"]["toks"]) and bool(pj["q_drv"]["toks"]) and len(set(p0["q_drv"]["toks"]) & set(pj["q_drv"]["toks"])) / max(1, min(len(p0["q_drv"]["toks"]), len(pj["q_drv"]["toks"]))) >= 0.60)
            )
            k_same = (
                (p0["k_drv"]["rep"] is not None and p0["k_drv"]["rep"] == pj["k_drv"]["rep"])
                or (bool(p0["k_drv"]["toks"]) and bool(pj["k_drv"]["toks"]) and len(set(p0["k_drv"]["toks"]) & set(pj["k_drv"]["toks"])) / max(1, min(len(p0["k_drv"]["toks"]), len(pj["k_drv"]["toks"]))) >= 0.60)
            )
            if q_same and k_same:
                pgrp.append(pj)
                used_rp.add(j)

        if p0["q_drv"]["rep"] is not None:
            _materialize_stream(p0["q_drv"]["rep"])
            q_ex = p0["q_drv"]["expr"]
            q_merged: list[int] = []
            qm_va = p0["q_drv"]["mask_va"]
            q_gl = p0["q_drv"]["gloss"]
        else:
            q_merged = list(dict.fromkeys(t for p in pgrp for t in p["q_drv"]["toks"]))[:5]
            q_ex = _in_set("in", q_merged)
            qm_va = _fast_isin(x_va, q_merged, isin_lut)
            q_gl = _gloss_tokens(q_merged[:3], decode_token)

        if p0["k_drv"]["rep"] is not None:
            _materialize_stream(p0["k_drv"]["rep"])
            k_ex = p0["k_drv"]["expr"]
            k_merged: list[int] = []
            km_va = p0["k_drv"]["mask_va"]
            k_gl = p0["k_drv"]["gloss"]
        else:
            k_merged = list(dict.fromkeys(t for p in pgrp for t in p["k_drv"]["toks"]))[:5]
            k_ex = _in_set("in", k_merged)
            km_va = _fast_isin(x_va, k_merged, isin_lut)
            k_gl = _gloss_tokens(k_merged[:3], decode_token)

        has_k = (np.cumsum(km_va.astype(np.int32), axis=1) > 0) if lst.causal else np.broadcast_to(km_va.any(axis=1, keepdims=True), km_va.shape)
        pair_active = qm_va & has_k
        if not (pair_active.any() and (~pair_active).any()):
            continue
        pb_dict = {(p["l"], p["h"], p["qi"], p["kj"]): 0.0 for p in pgrp}
        kl_on, kl_off = _val_kl_on_off(pair_active, patch_B=pb_dict)
        if not skip_causal and kl_on <= max(1e-6, 1.3 * kl_off):
            continue

        sc_hit = 1.0 if p0["pos_sgn"] else -1.0
        ex_pair: Any = ["attend~", ["j"], ["if", ["and", q_ex, ["at", "j", k_ex]], sc_hit, 0.0], ["real", ["at", "j", "in"]]]
        routed_ov_all = list(dict.fromkeys(u for p in pgrp for u in p["routed_ovs"]))
        ov_dof_extra = sum(_unit_dof_by_name(lst, u) for u in routed_ov_all)
        b_dof = sum(p["dof"] for p in pgrp) + ov_dof_extra
        e_dof = shrdlu.expr_dof(ex_pair)
        if e_dof >= b_dof:
            continue
        slug_ids = (q_merged[:1] or []) + (k_merged[:1] or [])
        cname = _slug_name("steer", slug_ids, decode_token, used_names)
        gl = f"steer Q({q_gl}) -> K({k_gl})"
        u_ids: list[str] = []
        for p in pgrp:
            for uid in (f"L{p['l']} Q {p['h']}.{p['qi']}", f"L{p['l']} K {p['h']}.{p['kj']}", f"L{p['l']} B {p['h']}.{p['qi']}->{p['kj']}"):
                if uid not in u_ids:
                    u_ids.append(uid)
            lifted_unit_dof[f"L{p['l']} QKPAIR {p['h']}.{p['qi']}->{p['kj']}"] = p["dof"]
        # Bind routed OV units onto this circuit so `peel.py` can peel the full Q/K/B -> OV unit bank!
        for ov_u in routed_ov_all:
            if ov_u not in u_ids:
                u_ids.append(ov_u)
            lifted_unit_dof[ov_u] = _unit_dof_by_name(lst, ov_u)

        lyrs_p = sorted({p["l"] for p in pgrp})
        circuits.append(_CircuitEntry(
            name=cname, kind="attn-neuron", expr=ex_pair,
            units=u_ids, layers=lyrs_p,
            relp_score=sum(float(scores["q"][p["l"], p["h"], p["qi"]] + scores["k"][p["l"], p["h"], p["kj"]]) for p in pgrp),
            bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 6), control_kl=round(kl_off, 6),
            metrics={
                "n_pairs": len(pgrp), "pair_credit": round(sum(p["cred"] for p in pgrp), 4),
                "signed_credit": round(sum(p["sgn_cred"] for p in pgrp), 4),
                "q_toks": q_merged, "k_toks": k_merged,
                "q_rep": p0["q_drv"]["rep"], "k_rep": p0["k_drv"]["rep"],
                "routed_ov_count": len(routed_ov_all),
            },
            is_hole=False, gloss=gl, layer=lyrs_p[0], sublayer="btga",
            head=p0["h"] if len({(p["l"], p["h"]) for p in pgrp}) == 1 else None,
            notes=f"split-Q/K steer circuit ({len(pgrp)} Q/K pairs, {len(routed_ov_all)} routed OVs, credit={sum(p['cred'] for p in pgrp):.3f}, kl_on={kl_on:.5f} vs off={kl_off:.5f}): {gl}",
        ))
        stream_exprs.append((cname, ex_pair, "attn-neuron", gl))

    _release_owned_layer_keys("btga", ("q", "k"))

    # --- Mechanism 3B: Richer bTGA Routing Lifter (prev-token, R-lens copy-suppression, W_g gate, exists?/frac/lookup-last) ---
    _lift_btga_routing_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        btga_credits=btga_credits,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        stream_stats=stream_stats,
        bank_route_w_fn=_bank_route_w,
    )
    _release_owned_layer_keys("btga", ("q", "q_routed", "k", "A", "o"))

    # =============================================================================================
    # FAMILY 5: Dual S/R-Lens MLP-Pole Circuits Across ALL Layers
    #   Prioritized R²-gated lifters run FIRST:
    #     1. SwiGLU Pass 1 (genuine two-factor conjunctions; populates LiftContext S-lens cache)
    #     2. `_lift_rlens_draft_refinement` (batched late-layer R-lens draft refinement)
    #     3. SwiGLU Pass 2 (all-lag 0..3 single-factor, structural, tiered case & bipolar cond)
    #     4. `_lift_polysemantic_branches` (multi-branch polysemantic splitting)
    #     5. `_lift_subspace_coop_banks` (activation-space cooperative banks across MLP/bGDN/bTGA)
    #   Then legacy Family 5a-5e sweeps any remaining unclaimed MLPs with strict R² gates (`>=0.20/0.14`)
    #   reusing cached `LiftContext` S-lens & batched R-lens projections!
    # =============================================================================================
    swiglu_lifted = _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=False,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        struct_classes=struct_classes,
        bank_route_w_fn=_bank_route_w,
    )
    swiglu_mlp_set: set[tuple[int, int]] = set()
    for ce_sw in swiglu_lifted:
        for u_sw in ce_sw.units:
            pts_sw = str(u_sw).rstrip("+-").split()
            if len(pts_sw) == 3 and pts_sw[0].startswith("L") and pts_sw[1] == "MLP":
                swiglu_mlp_set.add((int(pts_sw[0][1:]), int(pts_sw[2])))

    # --- Mechanism 5: Full Late-Layer Batched R-Lens Draft Refinement (BEFORE legacy 5a-5e!) ---
    _lift_rlens_draft_refinement(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof,
        stream_info=stream_info, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        layer_draft_margin=_layer_draft_margin,
        layer_draft_entropy=_layer_draft_entropy,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        bank_route_w_fn=_bank_route_w,
        G_U=G_U,
        wu_rms_col=wu_rms_col,
    )

    # --- Mechanism 3B (Pass 2): Single-Factor, All-Lag, Tiered Case & Bipolar SwiGLU Sweep ---
    _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=True,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
        lift_ctx=lift_ctx,
        struct_classes=struct_classes,
        bank_route_w_fn=_bank_route_w,
    )

    # --- Mechanism 1: Multi-Branch Polysemantic Unit Splitting (skipped in Pass 1 `backbone_only=True`) ---
    if not backbone_only:
        _lift_polysemantic_branches(
            lst, base_run, x_tr, x_va,
            dev=dev, dt=dt, cfg=cfg, scores=scores,
            W_E_dt=W_E_dt, rs_lenses=rs_lenses,
            layer_range=(l_lo, l_hi),
            claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
            lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
            stream_info=stream_info, stream_exprs=stream_exprs,
            circuits=circuits, used_names=used_names,
            stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
            s_read_batch_tensor=_s_read_batch_tensor,
            materialize_stream=_materialize_stream,
            lift_ctx=lift_ctx,
            struct_classes=struct_classes,
            bank_route_w_fn=_bank_route_w,
        )

    # --- Subspace-First Cooperative Bank Lifter (skipped in Pass 1 `backbone_only=True`) ---
    if not backbone_only:
        _lift_subspace_coop_banks(
            lst, base_run, x_tr, x_va,
            dev=dev, dt=dt, cfg=cfg, scores=scores,
            W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
            layer_range=(l_lo, l_hi),
            claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
            lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
            stream_info=stream_info, stream_exprs=stream_exprs,
            combine_rules=combine_rules, circuits=circuits, used_names=used_names,
            rho_out_tr=rho_out_tr, scan_all_band_units=scan_all_eff,
            decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
            val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
            r_write_dvec=_r_write_dvec,
            stream_stats=stream_stats,
            s_read_batch_tensor=_s_read_batch_tensor,
            materialize_stream=_materialize_stream,
            lift_ctx=lift_ctx,
            bank_route_w_fn=_bank_route_w,
            ug_edges=ug_edges,
        )

    null_temp_units: list[tuple[int, int, float]] = []
    mlp_s_feat_cands: list[dict[str, Any]] = []
    mlp_mono_cands: list[dict[str, Any]] = []
    mlp_r_refine_cands: list[dict[str, Any]] = []
    superposed_mlp_pool: list[tuple[float, int, int, int]] = []

    mlp_live_items: list[tuple[float, int, int, np.ndarray]] = []
    mlp_by_layer: dict[int, list[int]] = {}
    # No hardcoded 192 cap when `scan_all_eff=True`!
    mlp_rank_family5 = mlp_rank if scan_all_eff else mlp_rank[: max(top_k_mlp_units, 192)]
    for sc, l, m in mlp_rank_family5:
        if (l, m) in swiglu_mlp_set or (l, m) in claimed_mlp:
            continue
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        if l == L - 1 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            null_th = 0.42 if C > d else 0.14
            if proj_norm / (wu_rms_col * wd_norm) < null_th:
                null_temp_units.append((l, m, sc))
                continue
        mlp_live_items.append((sc, l, m, wd))
        mlp_by_layer.setdefault(l, []).append(m)

    mlp_s_vm: dict[tuple[int, int], tuple[float, list[np.ndarray]]] = {}
    mlp_sr_z_spec: dict[tuple[int, int, int], tuple[float, list[int]]] = {}
    mlp_rr_z_top: dict[tuple[int, int, int], tuple[float, list[int]]] = {}
    _f5_spec_k = min(12, cfg.max_set_tokens + 4)
    _f5_rtop_k = min(max(8, cfg.max_set_tokens + 2), C)
    for l_i, ms_l in mlp_by_layer.items():
        # Reuse cached LiftContext S-lens for `gp_z`/`gm_z`, `gp_specs`/`gm_specs`, and `fam_stds`/`fam_mats`!
        # Defer `sw_t` / `rw_t` `[M, V]` projections until AFTER units pass the monosemanticity R² check!
        sl_pack = lift_ctx.mlp_slens_peaks(
            l_i, ms_l,
            max_tokens=_f5_spec_k,
            need_spectral=(V >= 64),
            struct_classes=struct_classes,
            fam_tids_t=_fam_tids_t if ordered_families else None,
        )
        fam_stds = sl_pack.get("fam_stds")
        fam_mats = sl_pack.get("fam_mats")
        gp_z_l = sl_pack["gp_z"]
        gm_z_l = sl_pack["gm_z"]
        gp_sp_l = sl_pack["gp_specs"]
        gm_sp_l = sl_pack["gm_specs"]
        # Batch R-read projections in <=256-row chunks per late layer (never materialize `[M, V]` unchunked!)
        if l_i >= max(1, L // 2) and f"L{l_i} mlp" in base_run.resid:
            bank_w_li = _bank_readout_w(l_i)
            for sgn_r in (1, -1):
                W_rd_l = np.stack([_mlp_read_dir(l_i, m_i, sgn_r) for m_i in ms_l], axis=0)
                for s0 in range(0, len(ms_l), 256):
                    e0 = min(len(ms_l), s0 + 256)
                    rr_t = _r_read_batch_tensor_for_layer(
                        rs_lenses, l_i, "mlp", W_rd_l[s0:e0], W_U_dt, bank_w=bank_w_li
                    ).float()
                    rr_mu = rr_t.mean(dim=-1)
                    rr_sd = rr_t.std(dim=-1, correction=0).clamp_min(1e-8)
                    rr_mx = rr_t.amax(dim=-1)
                    rr_zs = ((rr_mx - rr_mu) / rr_sd).cpu().numpy()
                    rr_tops = rr_t.topk(_f5_rtop_k, dim=-1).indices.cpu().numpy()
                    del rr_t
                    for j_k, m_i in enumerate(ms_l[s0:e0]):
                        mlp_rr_z_top[(l_i, m_i, sgn_r)] = (float(rr_zs[j_k]), rr_tops[j_k].tolist())
        for idx_k, m_i in enumerate(ms_l):
            mlp_sr_z_spec[(l_i, m_i, 1)] = (float(gp_z_l[idx_k]), gp_sp_l[idx_k][0] if idx_k < len(gp_sp_l) else [])
            mlp_sr_z_spec[(l_i, m_i, -1)] = (float(gm_z_l[idx_k]), gm_sp_l[idx_k][0] if idx_k < len(gm_sp_l) else [])
            if fam_stds is not None and fam_mats is not None:
                mlp_s_vm[(l_i, m_i)] = (float(fam_stds[idx_k]), [fm[idx_k] for fm in fam_mats])

    def _mask_pos_r2(act_arr: np.ndarray, mask_arr: np.ndarray) -> float:
        af = act_arr.reshape(-1).astype(np.float64)
        mf = mask_arr.reshape(-1)
        n_m = int(mf.sum())
        N_m = int(af.size)
        if n_m <= 0 or n_m >= N_m:
            return 0.0
        yc = af - af.mean()
        yss = float(np.dot(yc, yc))
        return _bin_pos_r2(n_m, float(yc[mf].sum()), N_m, yss)

    # Stage A: screen monosemanticity FIRST so `sw_t` / `rw_t` only project ~50 passing winners instead of 1,400 units!
    f5_screened: list[tuple[float, int, int, np.ndarray, list[int], list[tuple[int, dict[str, Any] | None, dict[str, Any] | None]]]] = []
    f5_need_proj_by_layer: dict[int, list[int]] = {}
    f5_need_proj_seen: set[tuple[int, int]] = set()

    f5_mlp_bufs, f5_mlp_pos = _prefetch_cols_cpu(
        "mlp",
        ((l, m) for _, l, m, _ in mlp_live_items if int(base_run.layers[l]["mlp"].shape[1]) == T),
    )
    for sc, l, m, wd in mlp_live_items:
        ly = lst.layers[l]
        if (l, m) not in f5_mlp_pos:
            continue
        act_all = f5_mlp_bufs[l][:, :, f5_mlp_pos[(l, m)]]
        act_tr, act_va = act_all[:vs], act_all[vs:]
        if ordered_families:
            sr_std_m, sr_fams_m = mlp_s_vm[(l, m)]
            vm_m = _detect_value_manifold(
                None, act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_m, sr_fam_vals=sr_fams_m,
            )
            if vm_m is not None:
                m_va_vm = vm_m["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_m = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} MLP {m}": mu_m})
                    b_dof_vm = _mlp_unit_dof(ly, m)
                    e_dof_vm = shrdlu.expr_dof(vm_m["expr"])
                    if (skip_causal or kl_on > max(1e-5, 1.3 * kl_off)) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_m['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_m["kind"], expr=vm_m["expr"],
                            units=[f"L{l} MLP {m}"], layers=[l],
                            relp_score=sc, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_m["family"], "mode": vm_m["mode"], "weight_r2": vm_m["weight_r2"], "val_corr": vm_m["val_corr"]},
                            is_hole=False, gloss=vm_m["gloss"], layer=l, sublayer="mlp", head=None,
                            notes=f"[S->S] {vm_m['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_m["expr"], vm_m["kind"], vm_m["gloss"]))
                        claimed_mlp.add((l, m))
                        lifted_unit_dof[f"L{l} MLP {m}"] = b_dof_vm
                        unit_to_stream[f"L{l} MLP {m}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_m["sym_tr"], "act_va": vm_m["sym_va"],
                            "bool_tr": vm_m["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_m["gloss"], "layer": l, "sublayer": "mlp",
                        }
                        continue

        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.5, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])

        pole_cands_m: list[tuple[int, dict[str, Any] | None, dict[str, Any] | None]] = []
        any_cand_m = False
        for sgn in pole_signs:
            a_tr_p, a_va_p = act_tr * sgn, act_va * sgn
            trig0 = lift_ctx.top_firing_tokens(l, "mlp", m, sgn, 0, a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)

            sel_tok_tr = 0.0
            tm_tr: np.ndarray | None = None
            if trig0:
                tm_tr = _fast_isin(x_tr, trig0, isin_lut)
                if tm_tr.any() and (~tm_tr).any():
                    sel_tok_tr = float(a_tr_p[tm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~tm_tr]))) + 1e-4)

            # --- 5a. Late `R->R` output-space draft refinement (`l >= L // 2`, R²-gated!) ---
            cand_5a: dict[str, Any] | None = None
            if l >= max(1, L // 2) and (l, m, sgn) in mlp_rr_z_top:
                draft_all = _layer_draft_top1(l, "mlp")
                draft_tr, draft_va = draft_all[:vs], draft_all[vs:]
                r_trig = _top_firing_tokens(a_tr_p, draft_tr, max_tokens=cfg.max_set_tokens)
                if r_trig:
                    dm_tr = _fast_isin(draft_tr, r_trig, isin_lut)
                    if dm_tr.any() and (~dm_tr).any():
                        r2_tr_d = _mask_pos_r2(a_tr_p, dm_tr)
                        if r2_tr_d >= 0.20:
                            sel_draft_tr = float(a_tr_p[dm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~dm_tr]))) + 1e-4)
                            rr_z, rr_top_all = mlp_rr_z_top[(l, m, sgn)]
                            sr_z, _ = mlp_sr_z_spec[(l, m, sgn)]
                            kk_r = min(max(4, len(r_trig) + 2), len(rr_top_all))
                            r_read_hit = bool(set(r_trig) & set(rr_top_all[:kk_r]))
                            prefers_draft = (
                                sel_draft_tr > max(2.5, 1.25 * sel_tok_tr)
                                or (
                                    sel_draft_tr >= max(2.5, 0.90 * sel_tok_tr)
                                    and len(r_trig) < len(trig0)
                                    and r_read_hit
                                    and rr_z > 1.2 * sr_z
                                )
                            )
                            if prefers_draft:
                                dm_va = _fast_isin(draft_va, r_trig, isin_lut)
                                if dm_va.any() and (~dm_va).any():
                                    r2_va_d = _mask_pos_r2(a_va_p, dm_va)
                                    m_in_dva = float(a_va_p[dm_va].mean())
                                    m_out_dva = float(np.mean(np.abs(a_va_p[~dm_va])))
                                    if r2_va_d >= 0.14 and m_in_dva > 2.5 * (m_out_dva + 1e-4):
                                        cand_5a = {
                                            "r_trig": r_trig, "r_read_hit": r_read_hit,
                                            "sel_draft_tr": sel_draft_tr, "sel_tok_tr": sel_tok_tr,
                                            "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                                        }

            # --- 5b. Input-space / Feature MLP poles (`S->R`, `S->S+R`, `S->S`, R²-gated!) ---
            cand_5b: dict[str, Any] | None = None
            trig0_b = trig0
            tm_tr_b = tm_tr
            if not trig0_b and V >= 64:
                _, spec_m = mlp_sr_z_spec[(l, m, sgn)]
                if spec_m:
                    trig0_b = spec_m
                    tm_tr_b = _fast_isin(x_tr, trig0_b, isin_lut)
            if trig0_b:
                if tm_tr_b is None:
                    tm_tr_b = _fast_isin(x_tr, trig0_b, isin_lut)
                va_in = _fast_isin(x_va, trig0_b, isin_lut)
                if tm_tr_b.any() and (~tm_tr_b).any() and va_in.any() and (~va_in).any():
                    r2_tr_0 = _mask_pos_r2(a_tr_p, tm_tr_b)
                    r2_va_0 = _mask_pos_r2(a_va_p, va_in)
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if r2_tr_0 >= 0.20 and r2_va_0 >= 0.14 and m_in_va > 2.8 * (m_out_va + 1e-4):
                        cand_5b = {
                            "trig": trig0_b, "act_tr": a_tr_p, "act_va": a_va_p,
                            "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                        }

            if cand_5a is not None or cand_5b is not None:
                any_cand_m = True
                pole_cands_m.append((sgn, cand_5a, cand_5b))

        if any_cand_m:
            if (l, m) not in f5_need_proj_seen:
                f5_need_proj_seen.add((l, m))
                f5_need_proj_by_layer.setdefault(l, []).append(m)
            f5_screened.append((sc, l, m, wd, pole_signs, pole_cands_m))
        else:
            superposed_mlp_pool.append((sc, l, m, pole_signs[0]))
    del f5_mlp_bufs, f5_mlp_pos

    # Stage B: batched `sw_t` / `rw_t` projection ONLY for units that passed monosemanticity R² gates!
    mlp_s_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    mlp_r_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    for l_i, ms_win in f5_need_proj_by_layer.items():
        ly_i = lst.layers[l_i]
        W_d_win = ly_i.mlp[ms_win, 2].astype(np.float64)
        sw_sharp_l = []
        rw_sharp_l = []
        for s0 in range(0, len(ms_win), 256):
            e0 = min(len(ms_win), s0 + 256)
            sw_t = _s_write_batch_tensor(l_i, "mlp", W_d_win[s0:e0])
            sw_sharp_l.extend(_select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac))
            del sw_t
            rw_t = _r_write_batch_tensor(l_i, "mlp", W_d_win[s0:e0])
            rw_sharp_l.extend(_select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac))
            del rw_t
        for idx_k, m_i in enumerate(ms_win):
            mlp_s_sharp[(l_i, m_i)] = sw_sharp_l[idx_k]
            mlp_r_sharp[(l_i, m_i)] = rw_sharp_l[idx_k]

    # Stage C: route passing winners identically into 5a / 5b / superposed_mlp_pool
    for sc, l, m, wd, pole_signs, pole_cands_m in f5_screened:
        sw_m_pos, sw_m_neg = mlp_s_sharp[(l, m)]
        rw_m_pos, rw_m_neg = mlp_r_sharp[(l, m)]
        any_mono = False
        for sgn, cand_5a, cand_5b in pole_cands_m:
            pol_s, tgt_s, ef_s, _ = sw_m_pos if sgn > 0 else sw_m_neg
            pol_r, tgt_r, ef_r, mean_r = rw_m_pos if sgn > 0 else rw_m_neg
            is_r_refine = False
            if cand_5a is not None and pol_r != "none":
                mlp_r_refine_cands.append({
                    "l": l, "m": m, "sgn": sgn, "sc": sc,
                    "r_trig": cand_5a["r_trig"], "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                    "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                    "r_read_hit": cand_5a["r_read_hit"],
                    "sel_draft_tr": cand_5a["sel_draft_tr"], "sel_tok_tr": cand_5a["sel_tok_tr"],
                    "act_tr": cand_5a["act_tr"], "act_va": cand_5a["act_va"],
                    "wd": cand_5a["wd"], "dof": cand_5a["dof"],
                })
                any_mono = True
                is_r_refine = True
            if not is_r_refine and cand_5b is not None:
                if pol_r != "none":
                    mlp_mono_cands.append({
                        "l": l, "m": m, "sgn": sgn, "sc": sc,
                        "trig": cand_5b["trig"], "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                        "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                        "act_tr": cand_5b["act_tr"], "act_va": cand_5b["act_va"],
                        "wd": cand_5b["wd"], "dof": cand_5b["dof"],
                    })
                    any_mono = True
                elif pol_s != "none" and l < L - 1:
                    mlp_s_feat_cands.append({
                        "l": l, "m": m, "sgn": sgn, "sc": sc,
                        "trig": cand_5b["trig"], "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                        "act_tr": cand_5b["act_tr"], "act_va": cand_5b["act_va"],
                        "wd": cand_5b["wd"], "dof": cand_5b["dof"],
                    })
                    any_mono = True
        if not any_mono:
            superposed_mlp_pool.append((sc, l, m, pole_signs[0]))
    superposed_mlp_pool.sort(key=lambda z: -z[0])

    # --- 5c. Early/mid `S->S` input-space MLP features (vectorized clustering, R²-gated!) ---
    mlp_s_feat_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_s_feat_cands:
        n_sf = len(mlp_s_feat_cands)
        vecs_sf = np.stack([c["act_tr"].reshape(-1) for c in mlp_s_feat_cands], axis=0).astype(np.float32)
        sf_groups = _cluster_cosine_fast(vecs_sf, 0.55, signed=True, device=dev)
        for g_idx in sf_groups:
            # Respect `|l_j - l_0| <= 2` proximity split
            sub_grps: list[list[dict[str, Any]]] = []
            for k in g_idx:
                ck = mlp_s_feat_cands[k]
                placed = False
                for sg in sub_grps:
                    if abs(ck["l"] - sg[0]["l"]) <= 2:
                        sg.append(ck)
                        placed = True
                        break
                if not placed:
                    sub_grps.append([ck])
            for grp in sub_grps:
                s0 = grp[0]
                trig_s = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
                va_in = _fast_isin(x_va, trig_s, isin_lut)
                if not (va_in.any() and (~va_in).any()):
                    continue
                tr_in_s = _fast_isin(x_tr, trig_s, isin_lut)
                grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
                grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
                r2_tr_sf = _mask_pos_r2(grp_a_tr, tr_in_s)
                r2_va_sf = _mask_pos_r2(grp_a_va, va_in)
                if r2_tr_sf < 0.20 or r2_va_sf < 0.14:
                    continue
                ab_grp = {}
                if not skip_causal:
                    for g in grp:
                        mt = g["act_tr"] * g["sgn"]
                        ov_f = float(mt[~tr_in_s].mean()) if (~tr_in_s).any() else float(mt.mean())
                        ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
                if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                    continue
                ex = _in_set("in", trig_s)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(ex)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("feat", trig_s, decode_token, used_names)
                gl = f"{_gloss_tokens(trig_s[:4], decode_token)} -> S({_gloss_tokens(s0['tgt_s'][:3], decode_token)})"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind="mlp-feature", expr=ex, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={"basis": "S->S", "n_units": len(grp), "s_out": s0["tgt_s"][:5], "s_energy": round(s0["ef_s"], 3), "trig": trig_s, "r2_tr": round(r2_tr_sf, 4), "r2_va": round(r2_va_sf, 4)},
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[S->S] input-space MLP feature ({len(grp)} poles): {gl}",
                ))
                stream_exprs.append((cname, ex, "mlp-feature", gl))
                stream_info[cname] = {
                    "kind": "bool",
                    "act_tr": tr_in_s.astype(np.float32), "act_va": va_in.astype(np.float32),
                    "bool_tr": tr_in_s, "bool_va": va_in, "gloss": gl,
                    "layer": lyrs[0], "sublayer": "mlp",
                }
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} MLP {g['m']}"] = cname

    # --- 5d. Topological `S->R` / `S->S+R` MLP rules (batched sharp projection & R²-gated!) ---
    mlp_mono_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_mono_cands:
        n_mc = len(mlp_mono_cands)
        vecs_mc = np.stack([c["act_tr"].reshape(-1) for c in mlp_mono_cands], axis=0).astype(np.float32)
        extra_mc = np.zeros((n_mc, n_mc), dtype=bool)
        trig_sets_mc = [set(c["trig"]) for c in mlp_mono_cands]
        tgt_sets_mc = [set(c["tgt_r"]) for c in mlp_mono_cands]
        inv_mc: dict[int, list[int]] = {}
        for i, ti_s in enumerate(trig_sets_mc):
            for t in ti_s:
                inv_mc.setdefault(t, []).append(i)
        for i, ti_s in enumerate(trig_sets_mc):
            if not ti_s:
                continue
            li_m = mlp_mono_cands[i]["l"]
            ri_s = tgt_sets_mc[i]
            cand_js: set[int] = set()
            for t in ti_s:
                for j in inv_mc[t]:
                    if j > i:
                        cand_js.add(j)
            for j in cand_js:
                if abs(li_m - mlp_mono_cands[j]["l"]) <= 2:
                    rj_s = tgt_sets_mc[j]
                    if len(ri_s & rj_s) / max(1, min(len(ri_s), len(rj_s))) >= 0.50:
                        extra_mc[i, j] = extra_mc[j, i] = True
        mc_groups = _cluster_cosine_fast(vecs_mc, 0.55, signed=True, extra_adj=extra_mc, device=dev)
        mc_ready: list[dict[str, Any]] = []
        for g_idx in mc_groups:
            grp = [mlp_mono_cands[k] for k in g_idx]
            trig_m = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
            va_in = _fast_isin(x_va, trig_m, isin_lut)
            if not (va_in.any() and (~va_in).any()):
                continue
            tr_in_m = _fast_isin(x_tr, trig_m, isin_lut)
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            r2_tr_mc = _mask_pos_r2(grp_a_tr, tr_in_m)
            r2_va_mc = _mask_pos_r2(grp_a_va, va_in)
            if r2_tr_mc < 0.20 or r2_va_mc < 0.14:
                continue
            ab_grp = {}
            if not skip_causal:
                for g in grp:
                    mt = g["act_tr"] * g["sgn"]
                    ov_f = float(mt[~tr_in_m].mean()) if (~tr_in_m).any() else float(mt.mean())
                    ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
            kl_on, kl_off = 1.0, 0.0
            kl_pos: torch.Tensor | None = None
            if not skip_causal:
                lg_ab = _val_logits(ablate=ab_grp, return_hidden=_use_hidden_kl)
                kl_pos = _val_kl_vec_from_out(lg_ab)
                del lg_ab
                kl_on, kl_off = _val_kl_on_off_from_vec(kl_pos, va_in)
                if kl_on <= max(1e-5, 1.3 * kl_off):
                    continue
            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][tr_in_m].mean())
                w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
            mc_ready.append({
                "grp": grp, "trig_m": trig_m, "tr_in_m": tr_in_m, "va_in": va_in,
                "grp_a_tr": grp_a_tr, "grp_a_va": grp_a_va,
                "r2_tr": r2_tr_mc, "r2_va": r2_va_mc,
                "kl_on": kl_on, "kl_off": kl_off, "kl_pos": kl_pos,
                "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })
        if mc_ready:
            mc_s_sharp = _batch_sharp_dvecs(
                W_E_dt, [z["w_s_sum"] for z in mc_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            mc_r_sharp = _batch_sharp_dvecs(
                W_U_dt, [z["w_r_sum"] for z in mc_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            for idx_mc, z in enumerate(mc_ready):
                grp = z["grp"]
                trig_m = z["trig_m"]
                tr_in_m = z["tr_in_m"]
                va_in = z["va_in"]
                kl_on, kl_off, kl_pos = z["kl_on"], z["kl_off"], z["kl_pos"]
                pol_sg, tgt_sg, ef_sg, _ = mc_s_sharp[idx_mc]
                pol_g, tgt_g, ef_g, mean_g = mc_r_sharp[idx_mc]
                if pol_g == "none" or not tgt_g:
                    continue
                w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                m_basis = _classify_basis(False, pol_sg, pol_g)

                composed_src: str | None = None
                composed_edge_sc: float = 0.0
                cond_ex: Any = _in_set("in", trig_m)
                if in_edges_by_target and stream_info:
                    best_src_sc: dict[str, float] = {}
                    for g in grp:
                        dst_nm = f"L{g['l']} MLP {g['m']}"
                        for e in in_edges_by_target.get(dst_nm, ()):
                            s_nm = unit_to_stream.get(str(e["source"]))
                            if s_nm is not None and s_nm in stream_info:
                                best_src_sc[s_nm] = best_src_sc.get(s_nm, 0.0) + float(e["share"])
                    if best_src_sc:
                        grp_flat = z["grp_a_tr"].reshape(-1).astype(np.float32)
                        gn_tr = float(np.linalg.norm(grp_flat)) + 1e-12
                        for s_nm, esc in sorted(best_src_sc.items(), key=lambda kv: -kv[1]):
                            si = stream_info[s_nm]
                            sa_tr = si["act_tr"].reshape(-1).astype(np.float32)
                            corr_s = float(np.dot(grp_flat, sa_tr) / (gn_tr * (float(np.linalg.norm(sa_tr)) + 1e-12)))
                            if corr_s >= 0.45:
                                sv_va = si["bool_va"]
                                if sv_va.any() and (~sv_va).any():
                                    ok_s = True
                                    if not skip_causal and kl_pos is not None:
                                        ks_on, ks_off = _val_kl_on_off_from_vec(kl_pos, sv_va)
                                        ok_s = ks_on > max(1e-5, 1.3 * ks_off)
                                    if ok_s:
                                        _materialize_stream(s_nm)
                                        composed_src = s_nm
                                        composed_edge_sc = esc
                                        cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]
                                        break
                if composed_src is None:
                    g0 = grp[0]
                    w_rd_g = _mlp_read_dir(g0["l"], g0["m"], g0["sgn"])
                    bm_m = _find_bridge_aligned_rep(g0["l"], "mlp", w_rd_g, z["grp_a_tr"], z["grp_a_va"])
                    if bm_m is not None:
                        s_nm, cos_w = bm_m
                        si = stream_info[s_nm]
                        sv_va = si["bool_va"]
                        if sv_va.any() and (~sv_va).any():
                            ok_s = True
                            if not skip_causal and kl_pos is not None:
                                ks_on, ks_off = _val_kl_on_off_from_vec(kl_pos, sv_va)
                                ok_s = ks_on > max(1e-5, 1.3 * ks_off)
                            if ok_s:
                                _materialize_stream(s_nm)
                                composed_src = s_nm
                                composed_edge_sc = cos_w
                                cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]

                rule = _vote_rule(cond_ex, tgt_g, w_eff, pol=pol_g)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("rule", [trig_m[0], tgt_g[0]], decode_token, used_names)
                if composed_src is not None:
                    gl = f"{composed_src} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)} (via RelP edge {composed_edge_sc:.2f})"
                else:
                    gl = f"{_gloss_tokens(trig_m[:4], decode_token)} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                meta_m: dict[str, Any] = {
                    "basis": m_basis, "n_units": len(grp),
                    "s_out": tgt_sg[:4], "s_energy": round(ef_sg, 3),
                    "r_energy": round(ef_g, 3), "trig": trig_m, "targets": tgt_g,
                    "cond_expr": copy.deepcopy(cond_ex),
                    "r2_tr": round(z["r2_tr"], 4), "r2_va": round(z["r2_va"], 4),
                }
                if composed_src is not None:
                    meta_m["composed_from"] = composed_src
                    meta_m["edge_score"] = round(composed_edge_sc, 3)
                circuits.append(_CircuitEntry(
                    name=cname, kind="mlp-rule", expr=rule, score_expr=rule, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics=meta_m,
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[{m_basis}] {'composed ' if composed_src else 'monosemantic '}MLP {pol_g} circuit ({len(grp)} poles): {gl}",
                ))
                combine_rules.append((rule, gl))
                lazy_nm: str | None = None
                if max(lyrs) < L - 1 and composed_src is None:
                    lazy_nm = _slug_name("feat", trig_m, decode_token, used_names)
                    lazy_streams[lazy_nm] = (_in_set("in", trig_m), "mlp-feature", _gloss_tokens(trig_m[:4], decode_token))
                    stream_info[lazy_nm] = {
                        "kind": "bool",
                        "act_tr": tr_in_m.astype(np.float32),
                        "act_va": va_in.astype(np.float32),
                        "bool_tr": tr_in_m, "bool_va": va_in,
                        "gloss": _gloss_tokens(trig_m[:4], decode_token),
                        "layer": lyrs[0], "sublayer": "mlp",
                    }
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
                    if lazy_nm is not None:
                        unit_to_stream[f"L{g['l']} MLP {g['m']}"] = lazy_nm

    # --- 5e. Late `R->R` output-space draft refinement (batched sharp projection & R²-gated!) ---
    mlp_r_refine_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    if mlp_r_refine_cands:
        n_rr = len(mlp_r_refine_cands)
        vecs_rr = np.stack([c["act_tr"].reshape(-1) for c in mlp_r_refine_cands], axis=0).astype(np.float32)
        extra_rr = np.zeros((n_rr, n_rr), dtype=bool)
        rtrig_sets_rr = [set(c["r_trig"]) for c in mlp_r_refine_cands]
        tgt_sets_rr = [set(c["tgt_r"]) for c in mlp_r_refine_cands]
        inv_rr: dict[int, list[int]] = {}
        for i, ti_s in enumerate(rtrig_sets_rr):
            for t in ti_s:
                inv_rr.setdefault(t, []).append(i)
        for i, ti_s in enumerate(rtrig_sets_rr):
            if not ti_s:
                continue
            gi_s = tgt_sets_rr[i]
            cand_js: set[int] = set()
            for t in ti_s:
                for j in inv_rr[t]:
                    if j > i:
                        cand_js.add(j)
            for j in cand_js:
                gj_s = tgt_sets_rr[j]
                if len(gi_s & gj_s) / max(1, min(len(gi_s), len(gj_s))) >= 0.50:
                    extra_rr[i, j] = extra_rr[j, i] = True
        rr_groups = _cluster_cosine_fast(vecs_rr, 0.55, signed=True, extra_adj=extra_rr, device=dev)
        rr_ready: list[dict[str, Any]] = []
        for g_idx in rr_groups:
            grp = [mlp_r_refine_cands[k] for k in g_idx]
            r_trig_m = list(dict.fromkeys(t for g in grp for t in g["r_trig"]))[: cfg.max_set_tokens]
            l_ref = min(g["l"] for g in grp)
            draft_ref = _layer_draft_top1(l_ref, "mlp")
            draft_ref_tr, draft_ref_va = draft_ref[:vs], draft_ref[vs:]
            va_in = _fast_isin(draft_ref_va, r_trig_m, isin_lut)
            if not (va_in.any() and (~va_in).any()):
                continue
            tr_in = _fast_isin(draft_ref_tr, r_trig_m, isin_lut)
            if not tr_in.any():
                continue
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            r2_tr_rr = _mask_pos_r2(grp_a_tr, tr_in)
            r2_va_rr = _mask_pos_r2(grp_a_va, va_in)
            if r2_tr_rr < 0.20 or r2_va_rr < 0.14:
                continue
            ab_grp = {}
            if not skip_causal:
                for g in grp:
                    mt = g["act_tr"] * g["sgn"]
                    ov_f = float(mt[~tr_in].mean()) if (~tr_in).any() else float(mt.mean())
                    ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
            kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
            if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                continue
            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            for g in grp:
                a_sc = float(g["act_tr"][tr_in].mean())
                w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
                w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
            rr_ready.append({
                "grp": grp, "r_trig_m": r_trig_m, "kl_on": kl_on, "kl_off": kl_off,
                "r2_tr": r2_tr_rr, "r2_va": r2_va_rr, "w_s_sum": w_s_sum, "w_r_sum": w_r_sum,
            })
        if rr_ready:
            rr_s_sharp = _batch_sharp_dvecs(
                W_E_dt, [z["w_s_sum"] for z in rr_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            rr_r_sharp = _batch_sharp_dvecs(
                W_U_dt, [z["w_r_sum"] for z in rr_ready], d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
            )
            for idx_rr, z in enumerate(rr_ready):
                grp = z["grp"]
                r_trig_m = z["r_trig_m"]
                kl_on, kl_off = z["kl_on"], z["kl_off"]
                pol_sg, tgt_sg, ef_sg, _ = rr_s_sharp[idx_rr]
                pol_g, tgt_g, ef_g, mean_g = rr_r_sharp[idx_rr]
                if pol_g == "none" or not tgt_g:
                    continue
                w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                r_basis = _classify_basis(True, pol_sg, pol_g)
                cond_r = _in_set("top", r_trig_m)
                rule = _vote_rule(cond_r, tgt_g, w_eff, pol=pol_g)
                b_dof = sum(g["dof"] for g in grp)
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof:
                    continue
                cname = _slug_name("refine", [r_trig_m[0], tgt_g[0]], decode_token, used_names)
                gl = f"draft({_gloss_tokens(r_trig_m[:4], decode_token)}) => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
                u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
                lyrs = sorted({g["l"] for g in grp})
                circuits.append(_CircuitEntry(
                    name=cname, kind="r-refine", expr=rule, score_expr=rule, units=u_ids, layers=lyrs,
                    relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={
                        "basis": r_basis, "n_units": len(grp),
                        "draft_trig": r_trig_m, "targets": tgt_g, "r_energy": round(ef_g, 3),
                        "r_read_hit": any(g["r_read_hit"] for g in grp),
                        "sel_draft_tr": round(float(np.mean([g["sel_draft_tr"] for g in grp])), 2),
                        "sel_tok_tr": round(float(np.mean([g["sel_tok_tr"] for g in grp])), 2),
                        "r2_tr": round(z["r2_tr"], 4), "r2_va": round(z["r2_va"], 4),
                    },
                    is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
                    notes=f"[{r_basis}] output-space draft refinement ({len(grp)} poles): {gl}",
                ))
                refine_rules.append((rule, gl))
                for g in grp:
                    claimed_mlp.add((g["l"], g["m"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]

    # =============================================================================================
    # FAMILY 5f: Blind / Readout-Null Steering Representations (no hardcoded caps when scan_all_eff!)
    # =============================================================================================
    if out_edges_by_source:
        steer_sides = {"q", "k", "a", "b"}
        blind_cands: list[dict[str, Any]] = []
        mlp_5f_pool = superposed_mlp_pool if scan_all_eff else superposed_mlp_pool[:96]
        ov_5f_pool = sel_ov_units if scan_all_eff else sel_ov_units[:64]
        mlp_5f_live: list[tuple[float, int, int, int, float, int]] = []
        for sc, l, m, sgn in mlp_5f_pool:
            if (l, m) in claimed_mlp or l >= L - 1:
                continue
            unm = f"L{l} MLP {m}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08 or int(base_run.layers[l]["mlp"].shape[1]) != T:
                continue
            mlp_5f_live.append((sc, l, m, sgn, steer_sh, len(out_st)))
        f5f_mlp_bufs, f5f_mlp_pos = _prefetch_cols_cpu("mlp", ((l, m) for _, l, m, _, _, _ in mlp_5f_live))
        for sc, l, m, sgn, steer_sh, n_steer in mlp_5f_live:
            ly = lst.layers[l]
            a_all = f5f_mlp_bufs[l][:, :, f5f_mlp_pos[(l, m)]]
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "mlp", "l": l, "h": 0, "idx": m, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": n_steer, "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _mlp_unit_dof(ly, m),
            })
        del f5f_mlp_bufs, f5f_mlp_pos

        ov_5f_live: list[tuple[float, int, int, int, int, float, int]] = []
        for sc, l, h, c, mx in ov_5f_pool:
            if (l, h, c) in claimed_ov or l >= L - 1:
                continue
            unm = f"L{l} OV {h}.{c}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08 or int(base_run.layers[l]["ov"].shape[1]) != T:
                continue
            ov_5f_live.append((sc, l, h, c, h * lst.layers[l].head_dim + c, steer_sh, len(out_st)))
        f5f_ov_bufs, f5f_ov_pos = _prefetch_cols_cpu("ov", ((l, u) for _, l, _, _, u, _, _ in ov_5f_live))
        for sc, l, h, c, u, steer_sh, n_steer in ov_5f_live:
            ly = lst.layers[l]
            a_all = f5f_ov_bufs[l][:, :, f5f_ov_pos[(l, u)]]
            sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "ov", "l": l, "h": h, "idx": c, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": n_steer, "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _ov_unit_dof(ly, h, c),
            })
        del f5f_ov_bufs, f5f_ov_pos

        blind_cands.sort(key=lambda z: -z["steer_share"])
        if blind_cands:
            vecs_bl = np.stack([c["act_tr"].reshape(-1) for c in blind_cands], axis=0).astype(np.float32)
            bl_groups = _cluster_cosine_fast(vecs_bl, 0.55, signed=True, device=dev)
            for g_idx in bl_groups:
                sub_grps_b: list[list[dict[str, Any]]] = []
                for k in g_idx:
                    ck = blind_cands[k]
                    placed = False
                    for sg in sub_grps_b:
                        if abs(ck["l"] - sg[0]["l"]) <= 2:
                            sg.append(ck)
                            placed = True
                            break
                    if not placed:
                        sub_grps_b.append([ck])
                for grp in sub_grps_b:
                    trig_m = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
                    tr_in_b = _fast_isin(x_tr, trig_m, isin_lut)
                    va_in_b = _fast_isin(x_va, trig_m, isin_lut)
                    if not (tr_in_b.any() and va_in_b.any() and (~va_in_b).any()):
                        continue
                    ab_bl: dict[str, torch.Tensor] = {}
                    u_ids_bl: list[str] = []
                    for g in grp:
                        if g["kind"] == "mlp":
                            if not skip_causal:
                                mt = g["act_tr"] * g["sgn"]
                                ov_f = float(mt[~tr_in_b].mean()) if (~tr_in_b).any() else float(mt.mean())
                                ab_bl[f"L{g['l']} MLP {g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_bl.append(f"L{g['l']} MLP {g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                        else:
                            if not skip_causal:
                                ot = g["act_tr"] * g["sgn"]
                                ov_f = float(ot[~tr_in_b].mean()) if (~tr_in_b).any() else float(ot.mean())
                                ab_bl[f"L{g['l']} OV {g['h']}.{g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_bl.append(f"L{g['l']} OV {g['h']}.{g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                    kl_on, kl_off = _val_kl_on_off(va_in_b, ablate=ab_bl)
                    if not skip_causal and kl_on <= max(1e-5, 1.3 * kl_off):
                        continue
                    ex_bl = _in_set("in", trig_m)
                    b_dof_bl = sum(g["dof"] for g in grp)
                    e_dof_bl = shrdlu.expr_dof(ex_bl)
                    if e_dof_bl >= b_dof_bl:
                        continue
                    cname = _slug_name("rep", trig_m, decode_token, used_names)
                    gl = f"blind-steer({_gloss_tokens(trig_m[:4], decode_token)}, out_steer={sum(g['steer_share'] for g in grp):.2f})"
                    lyrs_b = sorted({g["l"] for g in grp})
                    circuits.append(_CircuitEntry(
                        name=cname, kind="blind-rep", expr=ex_bl, units=u_ids_bl, layers=lyrs_b,
                        relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof_bl, expr_dof=e_dof_bl,
                        ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                        metrics={
                            "basis": "S->blind(steer)", "n_units": len(grp),
                            "steer_share": round(sum(g["steer_share"] for g in grp), 3),
                            "trig": trig_m,
                        },
                        is_hole=False, gloss=gl, layer=lyrs_b[0], sublayer="blind", head=None,
                        notes=f"[S->blind(steer)] readout-null steering representation ({len(grp)} units): {gl}",
                    ))
                    stream_exprs.append((cname, ex_bl, "blind-rep", gl))
                    grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
                    grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
                    _record_bos_ratio(cname, grp_a_tr)
                    stream_info[cname] = {
                        "kind": "bool", "act_tr": grp_a_tr, "act_va": grp_a_va,
                        "bool_tr": tr_in_b, "bool_va": va_in_b, "gloss": gl,
                        "layer": lyrs_b[0], "sublayer": "mlp",
                    }
                    for g in grp:
                        if g["kind"] == "mlp":
                            claimed_mlp.add((g["l"], g["idx"]))
                            lifted_unit_dof[f"L{g['l']} MLP {g['idx']}"] = g["dof"]
                            unit_to_stream[f"L{g['l']} MLP {g['idx']}"] = cname
                        else:
                            claimed_ov.add((g["l"], g["h"], g["idx"]))
                            lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['idx']}"] = g["dof"]
                            unit_to_stream[f"L{g['l']} OV {g['h']}.{g['idx']}"] = cname

    # =============================================================================================
    # FAMILY 6: Iterative-Peeling Superposition-Resolved Cooperative Circuits
    #   No hardcoded 96/64/16 caps when `scan_all_eff=True`!
    # =============================================================================================
    if (not backbone_only) and cfg.top_k_coop_contexts > 0 and superposed_mlp_pool:
        p_scale_c = float(C / d) if (d > 0 and C > d) else 1.0
        coop_found = 0
        used_coop_conds: set[str] = set()
        max_sel_coop = 32 if scan_all_eff else 16
        for peel_round in range(2):
            if coop_found >= cfg.top_k_coop_contexts:
                break
            pool_units: list[tuple[str, int, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
            mlp_c_pool = superposed_mlp_pool[:1024] if scan_all_eff else superposed_mlp_pool[:96]
            ov_c_pool = sel_ov_units[:1024] if scan_all_eff else sel_ov_units[:64]
            mlp_c_live = [
                (l, m, sgn)
                for _, l, m, sgn in mlp_c_pool
                if (l, m) not in claimed_mlp and int(base_run.layers[l]["mlp"].shape[1]) == T
            ]
            f6_mlp_bufs, f6_mlp_pos = _prefetch_cols_cpu("mlp", ((l, m) for l, m, _ in mlp_c_live))
            for l, m, sgn in mlp_c_live:
                ly = lst.layers[l]
                a_all = f6_mlp_bufs[l][:, :, f6_mlp_pos[(l, m)]]
                pool_units.append(("mlp", l, 0, m, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.mlp[m, 2] * sgn).astype(np.float64), _mlp_unit_dof(ly, m)))
            del f6_mlp_bufs, f6_mlp_pos

            ov_c_live = [
                (l, h, c, h * lst.layers[l].head_dim + c)
                for _, l, h, c, _ in ov_c_pool
                if (l, h, c) not in claimed_ov and int(base_run.layers[l]["ov"].shape[1]) == T
            ]
            f6_ov_bufs, f6_ov_pos = _prefetch_cols_cpu("ov", ((l, u) for l, _, _, u in ov_c_live))
            for l, h, c, u in ov_c_live:
                ly = lst.layers[l]
                a_all = f6_ov_bufs[l][:, :, f6_ov_pos[(l, u)]]
                sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
                pool_units.append(("ov", l, h, c, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.ov[h, c, 2] * sgn).astype(np.float64), _ov_unit_dof(ly, h, c)))
            del f6_ov_bufs, f6_ov_pos

            if len(pool_units) < 3:
                break

            coop_conds: list[tuple[str, Any, np.ndarray, np.ndarray, list[int], str]] = []
            if peel_round == 0:
                if pm_tr is not None:
                    pm_tr_np = pm_tr.detach().cpu().numpy().astype(bool)
                    cand_x = x_tr[pm_tr_np] if pm_tr_np.any() else x_tr.reshape(-1)
                else:
                    cand_x = x_tr.reshape(-1)
                u_toks, u_cnts = np.unique(cand_x, return_counts=True)
                cand_toks = [
                    int(t) for t, c in sorted(zip(u_toks.tolist(), u_cnts.tolist()), key=lambda z: -z[1])
                    if c >= 2
                ][: max(32, cfg.top_k_coop_contexts * 4)]
                for tid in cand_toks:
                    coop_conds.append((f"tok:{tid}", ["=", "in", _tlit(tid)], x_tr == tid, x_va == tid, [tid], _tok_label(tid, decode_token)))
            else:
                # Filter to strictly upstream streams (`layer < l_hi`) and cap at top-64 by variance/activity!
                N_tr_f = max(1, vs * T)
                rep_ranked: list[tuple[float, int, str, Any, np.ndarray, np.ndarray]] = []
                for sn, si in stream_info.items():
                    if int(si.get("layer", -1)) >= l_hi:
                        continue
                    bm_tr, bm_va = si["bool_tr"], si["bool_va"]
                    n_tr_on = int(bm_tr.sum())
                    if n_tr_on >= 2 and n_tr_on < N_tr_f and int(bm_va.sum()) >= 2 and (~bm_va).any():
                        p_on = float(n_tr_on) / float(N_tr_f)
                        var_on = p_on * (1.0 - p_on)
                        cex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                        rep_ranked.append((var_on, n_tr_on, sn, cex, bm_tr, bm_va))
                rep_ranked.sort(key=lambda z: (-z[0], -z[1]))
                for _, _, sn, cex, bm_tr, bm_va in rep_ranked[:64]:
                    coop_conds.append((f"rep:{sn}", cex, bm_tr, bm_va, [], sn))

            if len(pool_units) < 3 or not coop_conds:
                continue

            N_tr_flat = vs * T
            A_pool = np.stack([p[5].reshape(-1) for p in pool_units], axis=0).astype(np.float32)
            unit_z_mean_bg = np.mean(np.abs(A_pool), axis=1) + 1e-6
            n_conds = len(coop_conds)
            M_tok = np.zeros((N_tr_flat, n_conds), dtype=np.float32)
            n_m_arr = np.zeros(n_conds, dtype=np.float64)
            for ci_c, (_, _, tr_m_c, _, _, _) in enumerate(coop_conds):
                m_f = tr_m_c.reshape(-1)
                cnt_c = int(m_f.sum())
                n_m_arr[ci_c] = float(cnt_c)
                if cnt_c > 0:
                    M_tok[m_f, ci_c] = 1.0 / cnt_c
            if dev.type in ("cuda", "mps"):
                with torch.no_grad():
                    A_pool_t = torch.as_tensor(np.ascontiguousarray(A_pool), device=dev, dtype=torch.float32)
                    M_tok_t = torch.as_tensor(np.ascontiguousarray(M_tok), device=dev, dtype=torch.float32)
                    mean_on_mat = (A_pool_t @ M_tok_t).cpu().numpy()
                    y_mean_t = A_pool_t.mean(dim=1)
                    y_ss_pool = (A_pool_t - y_mean_t.unsqueeze(1)).square().sum(dim=1).cpu().numpy().astype(np.float64)
                    y_mean_pool = y_mean_t.cpu().numpy().astype(np.float64)
                    del A_pool_t, M_tok_t, y_mean_t
            else:
                mean_on_mat = A_pool @ M_tok
                y_mean_pool = A_pool.mean(axis=1, dtype=np.float64)
                A_pool_c = A_pool.astype(np.float64) - y_mean_pool[:, None]
                y_ss_pool = np.einsum("un,un->u", A_pool_c, A_pool_c)
                del A_pool_c
            ratio_mat = mean_on_mat / unit_z_mean_bg[:, None]
            # Exact vectorized positive-slope binary R² across ALL `(pool_unit, coop_cond)` pairs!
            n_m_row = n_m_arr[None, :]
            s_pos_mat = np.maximum(0.0, n_m_row * (mean_on_mat.astype(np.float64) - y_mean_pool[:, None]))
            denom_mat = np.maximum(n_m_row * (float(N_tr_flat) - n_m_row) * y_ss_pool[:, None], 1e-12)
            r2_mat = np.where(
                (n_m_row > 0.0) & (n_m_row < float(N_tr_flat)) & (y_ss_pool[:, None] >= 1e-12),
                (float(N_tr_flat) * (s_pos_mat * s_pos_mat)) / denom_mat,
                0.0,
            )

            W_r_pool = np.empty((len(pool_units), d), dtype=np.float64)
            pool_by_ls: dict[tuple[int, str], list[int]] = {}
            for pi, p in enumerate(pool_units):
                pool_by_ls.setdefault((p[1], "mlp" if p[0] == "mlp" else "attn"), []).append(pi)
            for (lp, sp), p_idxs in pool_by_ls.items():
                W_grp = np.stack([pool_units[pi][7] for pi in p_idxs], axis=0).astype(np.float64)
                W_r_pool[p_idxs] = _r_write_dvec(lp, sp, W_grp)
            te_pool = np.sum((W_r_pool @ G_U) * W_r_pool, axis=1)

            coop_stage1: list[dict[str, Any]] = []
            for ci_c, (ckey, cond_ex, tr_m, va_m, slug_tids, cond_gl) in enumerate(coop_conds):
                if ckey in used_coop_conds:
                    continue
                if int(va_m.sum()) < 2 or not (~va_m).any():
                    continue
                m_on_col = mean_on_mat[:, ci_c]
                rat_col = ratio_mat[:, ci_c]
                hit_pi = np.flatnonzero((rat_col >= 2.0) & (m_on_col > 0.1))
                if hit_pi.size < 3:
                    continue
                hit_sc = rat_col[hit_pi] * m_on_col[hit_pi]
                top_ord = hit_pi[np.argsort(-hit_sc)[:max_sel_coop]]
                # Filter to units with individual r2_tr >= 0.15 on `tr_m` so unrelated units aren't falsely zeroed!
                keep_r2 = r2_mat[top_ord, ci_c] >= 0.15
                if int(keep_r2.sum()) < 3:
                    continue
                pis_arr = top_ord[keep_r2]
                m_ons_arr = m_on_col[pis_arr].astype(np.float64)
                sel_idx = [(float(rat_col[pi] * m_on_col[pi]), int(pi), float(m_on_col[pi])) for pi in pis_arr.tolist()]
                w_sum = m_ons_arr @ W_r_pool[pis_arr]
                coop_stage1.append({
                    "ckey": ckey, "cond_ex": cond_ex, "tr_m": tr_m, "va_m": va_m,
                    "slug_tids": slug_tids, "cond_gl": cond_gl,
                    "pis_arr": pis_arr, "sel_idx": sel_idx, "w_sum": w_sum,
                })

            round_claimed_any = False
            if coop_stage1:
                coop_sharp_all = _batch_sharp_dvecs(
                    W_U_dt,
                    [z["w_sum"] for z in coop_stage1],
                    d_model=d, max_targets=4,
                    min_energy_frac=max(0.18, cfg.min_wu_energy_frac),
                )
                for idx_cs, z in enumerate(coop_stage1):
                    if coop_found >= cfg.top_k_coop_contexts:
                        break
                    ckey = z["ckey"]
                    if ckey in used_coop_conds:
                        continue
                    cond_ex, tr_m, va_m = z["cond_ex"], z["tr_m"], z["va_m"]
                    slug_tids, cond_gl = z["slug_tids"], z["cond_gl"]
                    pis_arr, sel_idx = z["pis_arr"], z["sel_idx"]
                    pol_c, tgt_c, ef_c, mean_c = coop_sharp_all[idx_cs]
                    if pol_c == "none" or not tgt_c:
                        continue
                    k_tgt = len(tgt_c)
                    te_sel = te_pool[pis_arr]
                    W_r_sel = W_r_pool[pis_arr]
                    same_num = np.sum((W_r_sel @ W_U_np[tgt_c].astype(np.float64).T) ** 2, axis=1)
                    U_sel_t = (torch.as_tensor(np.ascontiguousarray(W_r_sel, dtype=np.float32), device=dev, dtype=dt) @ W_U_dt.T).float()
                    topk_num = U_sel_t.square().topk(k_tgt, dim=-1).values.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
                    valid_te = te_sel >= 1e-12
                    indiv_same_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * same_num / np.maximum(te_sel, 1e-12)), 0.0)
                    indiv_topk_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * topk_num / np.maximum(te_sel, 1e-12)), 0.0)
                    mean_indiv = max(float(np.mean(indiv_same_efs)), float(np.mean(indiv_topk_efs)))
                    if ef_c <= 1.25 * mean_indiv:
                        continue

                    ab_bank: dict[str, torch.Tensor] = {}
                    u_ids_c: list[str] = []
                    lyrs_c: set[int] = set()
                    b_dof_c = 0
                    for _, pi, _ in sel_idx:
                        kind_p, lp, hp, idxp, sgnp, act_tr_p, _, _, dof_p = pool_units[pi]
                        lyrs_c.add(lp)
                        b_dof_c += dof_p
                        if kind_p == "mlp":
                            if not skip_causal:
                                mt = act_tr_p * sgnp
                                ov_f = float(mt[~tr_m].mean()) if (~tr_m).any() else float(mt.mean())
                                ab_bank[f"L{lp} MLP {idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_c.append(f"L{lp} MLP {idxp}{'+' if sgnp > 0 else '-'}")
                        else:
                            if not skip_causal:
                                ot = act_tr_p * sgnp
                                ov_f = float(ot[~tr_m].mean()) if (~tr_m).any() else float(ot.mean())
                                ab_bank[f"L{lp} OV {hp}.{idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                            u_ids_c.append(f"L{lp} OV {hp}.{idxp}{'+' if sgnp > 0 else '-'}")
                    kl_on, kl_off = _val_kl_on_off(va_m, ablate=ab_bank)
                    if not skip_causal and kl_on <= max(1e-4, 1.5 * kl_off):
                        continue

                    w_eff = _round_clean(abs(mean_c / max(rho_out_tr, 1e-6)))
                    if float(w_eff) <= 0.05:
                        continue
                    if ckey.startswith("rep:"):
                        _materialize_stream(ckey[4:])
                    rule = _vote_rule(cond_ex, tgt_c, w_eff, pol=pol_c)
                    e_dof = shrdlu.expr_dof(rule)
                    if e_dof >= b_dof_c:
                        continue
                    cname = _slug_name("coop", slug_tids + [tgt_c[0]], decode_token, used_names)
                    gl = f"{cond_gl} => {pol_c} {_gloss_tokens(tgt_c[:4], decode_token)} ({len(sel_idx)} superposed units, peel={peel_round}, sharpen {ef_c / max(mean_indiv, 1e-4):.1f}x)"
                    coop_metrics: dict[str, Any] = {
                        "basis": "S->R", "n_units": len(sel_idx), "peel_round": peel_round,
                        "sum_energy_frac": round(ef_c, 3), "mean_indiv_energy_frac": round(mean_indiv, 3),
                        "sharpen_ratio": round(ef_c / max(mean_indiv, 1e-4), 2),
                        "cond": cond_gl, "targets": tgt_c,
                        "cond_expr": copy.deepcopy(cond_ex),
                    }
                    if peel_round == 0:
                        coop_metrics["trig"] = list(slug_tids)
                    elif peel_round == 1 and ckey.startswith("rep:"):
                        coop_metrics["composed_from"] = ckey[4:]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="coop-rule", expr=rule, score_expr=rule, units=u_ids_c, layers=sorted(lyrs_c),
                        relp_score=float(kl_on), bank_dof=b_dof_c, expr_dof=e_dof,
                        ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                        metrics=coop_metrics,
                        is_hole=False, gloss=gl, layer=min(lyrs_c), sublayer="coop", head=None,
                        notes=f"peeled cooperative {pol_c} ({gl})",
                    ))
                    combine_rules.append((rule, gl))
                    used_coop_conds.add(ckey)
                    round_claimed_any = True
                    for _, pi, _ in sel_idx:
                        kind_p, lp, hp, idxp, _, _, _, _, dof_p = pool_units[pi]
                        if kind_p == "mlp":
                            claimed_mlp.add((lp, idxp))
                            lifted_unit_dof[f"L{lp} MLP {idxp}"] = dof_p
                        else:
                            claimed_ov.add((lp, hp, idxp))
                            lifted_unit_dof[f"L{lp} OV {hp}.{idxp}"] = dof_p
                    coop_found += 1
            if not round_claimed_any and peel_round == 0:
                continue

    # =============================================================================================
    # FAMILY 7: Final-Layer W_U-Null-Space Temperature / Entropy Control (`(/ lg T)`)
    # =============================================================================================
    scale_temp_entry: _CircuitEntry | None = None
    if null_temp_units:
        l_last = L - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act_all = _layer_cols_cpu(l_last, "mlp", m_idxs).astype(np.float64)
        rw_last = _bank_readout_w(l_last)
        nt_delta = (m_act_all @ ly_last.mlp[m_idxs, 2].astype(np.float64)) * rw_last
        r_out_64 = r_out_all.astype(np.float64)
        rho_w_tr = np.sqrt(np.mean(r_out_64[:vs] ** 2, axis=-1) + EPS)
        rho_wo_tr = np.sqrt(np.mean((r_out_64[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_tr = float(np.median(rho_w_tr / np.maximum(rho_wo_tr, 1e-8)))
        rho_w_va = np.sqrt(np.mean(r_out_64[vs:] ** 2, axis=-1) + EPS)
        rho_wo_va = np.sqrt(np.mean((r_out_64[vs:] - nt_delta[vs:]) ** 2, axis=-1) + EPS)
        t_ratio_va = rho_w_va / np.maximum(rho_wo_va, 1e-8)
        t_va = float(np.median(t_ratio_va))
        t_med = _round_clean(t_tr)
        st_ex = ["/", "lg", t_med]
        b_dof_st = sum(_mlp_unit_dof(ly_last, m) for m in m_idxs)
        e_dof_st = shrdlu.expr_dof(st_ex)
        if abs(float(t_med) - 1.0) > 0.03 and abs(t_va - t_tr) < 0.15 and float(np.std(t_ratio_va)) < 0.25 and e_dof_st < b_dof_st:
            scale_temp_entry = _CircuitEntry(
                name="temp-ctrl", kind="scale-temp", expr=st_ex,
                units=[f"L{l_last} MLP {m}" for m in m_idxs], layers=[l_last],
                relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=b_dof_st, expr_dof=e_dof_st,
                metrics={"n_units": len(m_idxs), "T_med": t_med, "T_val": round(t_va, 4), "rw_last": round(rw_last, 4)},
                is_hole=False, gloss=f"W_U-null-space output temperature T={t_med}",
                layer=l_last, sublayer="mlp", head=None,
                notes=f"{len(m_idxs)} W_U-null-space entropy/temperature units (T={t_med}, val={t_va:.3f})",
            )
            circuits.append(scale_temp_entry)
            for m in m_idxs:
                claimed_mlp.add((l_last, m))
                lifted_unit_dof[f"L{l_last} MLP {m}"] = _mlp_unit_dof(ly_last, m)

    # Free per-layer caches now that lifting is complete!
    for l_ev in range(l_lo, l_hi):
        lift_ctx.evict_layer(l_ev)

    unit_edges = ug_edges

    # =============================================================================================
    # Assemble Clean, Human-Readable, Executable v4 `.shrdlu` Program!
    # =============================================================================================
    body: list[Any] = []
    stream_names: list[str] = []
    gloss_map: dict[str, str] = {}
    for sname, sexpr, skind, sgloss in stream_exprs:
        body.append(["define", sname, sexpr])
        stream_names.append(sname)
        if sgloss:
            gloss_map[sname] = sgloss
        if sname in stream_info and sname not in bos_ratios:
            _record_bos_ratio(sname, stream_info[sname]["act_tr"])

    unclaimed_ov = [z for z in sel_ov_units if (z[1], z[2], z[3]) not in claimed_ov]
    unclaimed_mlp = [z for z in mlp_rank if (z[1], z[2]) not in claimed_mlp]
    has_residual = bool(unclaimed_ov or unclaimed_mlp or not combine_rules)

    all_terms: list[Any] = [r for r, _ in combine_rules]
    if has_residual:
        hole_ins = stream_names[:16] if stream_names else ["in"]
        hole_type: Any = "real" if lst.out == 1 else ["vec", "out"]
        all_terms.append(_hole_expr(hole_ins, hole_type))

    draft_expr = _score_sum_expr(all_terms)
    if refine_rules:
        body.append(["define", "draft", draft_expr])
        body.append(["define", "top", ["argmax", "draft"]])
        ref_refs: set[str] = set()
        for rr_ex, _ in refine_rules:
            shrdlu_opt._collect_free_refs(rr_ex, ref_refs)
        if "draft-margin" in ref_refs:
            body.append([
                "define",
                "draft-margin",
                [
                    "-",
                    ["ref", "draft", "top"],
                    [
                        "max",
                        [
                            "-",
                            "draft",
                            ["*", ["one-hot", "top"], ["+", 1, ["-", ["ref", "draft", "top"], ["min", "draft"]]]],
                        ],
                    ],
                ],
            ])
        if "draft-entropy" in ref_refs:
            body.append([
                "define",
                "draft-entropy",
                [
                    "let",
                    [["d", ["-", ["ref", "draft", "top"], "draft"]]],
                    ["-", ["+", ["/", 1.0, ["+", 1.0, ["*", "d", "d"]]]], 1.0],
                ],
            ])
        final_comb = _score_sum_expr([r for r, _ in refine_rules], init="draft")
        if scale_temp_entry is not None:
            body.append(["define", "lg", final_comb])
            body.append(["/", "lg", scale_temp_entry.metrics["T_med"]])
        else:
            body.append(final_comb)
    elif scale_temp_entry is not None:
        body.append(["define", "lg", draft_expr])
        body.append(["/", "lg", scale_temp_entry.metrics["T_med"]])
    else:
        body.append(draft_expr)

    prog = _make_program(lst, int(T), body, tokenizer=tok_id)
    raw_text = shrdlu.format_program(prog)
    if gloss_map:
        out_lines: list[str] = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog, vocab_size=V if tok_id else None)

    # Optionally execute the pure symbolic program on held-out `x_val` (zero full `[B, T, V]` alloc!)
    sym_eval_stats: dict[str, Any] = {}
    if cfg.eval_symbolic and not issues and (combine_rules or refine_rules):
        try:
            n_ev = min(int(x_val.shape[0]), 4, max(1, 4_000_000 // max(1, T * C)))
            xv_small = x_val[:n_ev].detach().cpu()
            ev = shrdlu.eval_program(
                prog,
                xv_small,
                encode_token=encode_token,
                vocab_size=(lst.vocab if lst.vocab is not None else C),
            )
            lg_sym = ev.value.data.float()
            if lg_sym.ndim == 2:
                lg_sym = lg_sym.unsqueeze(1)
            if pm_val is not None:
                pm_ev = pm_val[:n_ev].detach().cpu().bool()
                scope_m = pm_ev[:, -1:] if (lg_sym.shape[1] == 1 and pm_ev.shape[1] > 1) else pm_ev
            else:
                scope_m = torch.ones(lg_sym.shape[:2], dtype=torch.bool)
            pos_max = lg_sym.amax(dim=-1)
            active_m = scope_m & (pos_max > 0.5)
            frac_active = float(active_m.float().sum().item() / max(1, int(scope_m.sum().item())))
            sym_eval_stats["symbolic_active_pos_frac"] = round(frac_active, 4)
            if active_m.any():
                if _use_hidden_kl and base_hidden_val is not None:
                    bl_small = (base_hidden_val[:n_ev].to(device=dev, dtype=dt) @ W_U_dt.T).float().cpu()
                else:
                    assert base_logits_val is not None
                    bl_small = base_logits_val[:n_ev].detach().float().cpu()
                if bl_small.ndim == 2:
                    bl_small = bl_small.unsqueeze(1)
                sym_top1 = lg_sym.argmax(dim=-1)
                mod_top1 = bl_small.argmax(dim=-1)
                mod_top5 = bl_small.topk(min(5, C), dim=-1).indices
                ag1 = float((sym_top1[active_m] == mod_top1[active_m]).float().mean().item())
                ag5 = float((mod_top5[active_m] == sym_top1[active_m].unsqueeze(-1)).any(dim=-1).float().mean().item())
                sym_eval_stats["symbolic_active_top1_agree"] = round(ag1, 4)
                sym_eval_stats["symbolic_active_top5_agree"] = round(ag5, 4)
                conf_m = scope_m & (pos_max >= 2.0)
                if conf_m.any():
                    sym_eval_stats["symbolic_confident_pos_frac"] = round(float(conf_m.float().sum().item() / max(1, int(scope_m.sum().item()))), 4)
                    sym_eval_stats["symbolic_confident_top1_agree"] = round(float((sym_top1[conf_m] == mod_top1[conf_m]).float().mean().item()), 4)
                    sym_eval_stats["symbolic_confident_top5_agree"] = round(float((mod_top5[conf_m] == sym_top1[conf_m].unsqueeze(-1)).any(dim=-1).float().mean().item()), 4)
        except Exception as exc:
            sym_eval_stats["eval_error"] = str(exc)

    lifted_circuits = [c for c in circuits if not c.is_hole]
    total_bank_dof = sum(lifted_unit_dof.values()) if lifted_unit_dof else sum(c.bank_dof for c in lifted_circuits)
    lifted_dof = sum(c.expr_dof for c in lifted_circuits)
    total_lifted_units = len({u for c in lifted_circuits for u in c.units})

    kind_counts: dict[str, int] = {}
    basis_counts: dict[str, int] = {}
    for c in lifted_circuits:
        kind_counts[c.kind] = kind_counts.get(c.kind, 0) + 1
        b_tag = c.metrics.get("basis")
        if b_tag:
            basis_counts[b_tag] = basis_counts.get(b_tag, 0) + 1

    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, unit_edges, bos_ratios=bos_ratios)
    ev_ag = sym_eval_stats.get("symbolic_active_top1_agree")
    n_sel = max(1, len(sel_ov_units) + len(mlp_rank))
    n_cl = len(claimed_ov) + len(claimed_mlp)
    hole_frac = max(0.0, min(1.0, 1.0 - n_cl / n_sel))
    p_dof = shrdlu.program_dof(prog)
    out_stats: dict[str, Any] = {
        "pass": "dual_lens",
        "circuits_lifted": len(lifted_circuits),
        "circuits_by_kind": kind_counts,
        "circuits_by_basis": basis_counts,
        "units_lifted": total_lifted_units,
        "edges_traced": len(unit_edges),
        "rep_graph_summary": rep_graph["summary"],
        "seed_ledger_streams": len(seed_streams) if seed_streams else 0,
        "ov_units_claimed": len(claimed_ov),
        "ov_units_selected": len(sel_ov_units),
        "mlp_units_claimed": len(claimed_mlp),
        "mlp_units_selected": len(mlp_rank),
        "combine_rules": len(combine_rules),
        "refine_rules": len(refine_rules),
        "has_scale_temp": scale_temp_entry is not None,
        "bank_dof": total_bank_dof,
        "lifted_expr_dof": lifted_dof,
        "program_dof": p_dof,
        "dof_ratio": round(lifted_dof / max(1, total_bank_dof), 5) if total_bank_dof else 0.0,
        "symbolic_eval": sym_eval_stats,
        "check_issues": issues,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
    if simp_stats is not None:
        out_stats["simplified_first"] = True
        out_stats["simplify_stats"] = simp_stats
        out_stats["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))
        subcircuit_metrics["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))

    if _normalized_last_to_all:
        prog.readout = "last"
        text = text.replace("(readout all)", "(readout last)", 1)

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=ev_ag,
        hole_fraction=round(hole_frac, 4),
        stats=out_stats,
        edges=unit_edges,
        subcircuit_metrics=subcircuit_metrics,
        rep_graph=rep_graph,
    )
