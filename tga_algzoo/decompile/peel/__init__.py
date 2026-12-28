"""Modular, multi-session iterative decompilation workbench (`DecompileCheckpoint`, `peel_step`,
`bounded_circuit_search`, `peel_from_prompt`).

Turns decompilation from a one-shot pass into a persistent Ghidra-style workflow:

    M_k(x) = P_sym^(k)(x) [pure .shrdlu]  +  M_rem^(k)(x) [shrinking remainder .etaoin]

Each peeled circuit is zeroed out of `remainder` (`M_rem`), added to the growing pure `.shrdlu`
program (`P_sym`), and bridged back into downstream unpeeled layers via lightweight sidecar
projections (`bridges.etaoin` / `bridges.npz`) that vanish once downstream readers are peeled.
"""

from __future__ import annotations

from .prune import (
    _parse_router_unit,
    _zero_units_inplace,
    _zero_units_in_listing,
    prune_dead_remainder,
    _unit_site,
    _zero_ablate_map,
    _count_ov_mlp_units,
    _count_all_units,
    _units_dof,
    _refresh_prep_rem_layers,
)
from .bridges import (
    SiteBridge,
    _PostDraftEntry,
    PeeledCircuit,
    _is_post_draft,
    _has_site_r_refine_bridges,
    _is_v4_score_expr,
    _extract_v4_score_terms,
    PeelConfig,
    _RD_MULT_DEFAULT,
    _RD_MULT_BACKBONE,
    _compute_base_entropy,
    _resolve_kl_budget_from_entropy,
    _effective_max_cum_tail_kl,
    _effective_max_step_kl_inc,
    _effective_probe_max_kl_inc,
    _effective_tier1_r2,
    _effective_search_r2,
    _effective_backbone_r2,
    _effective_subspace_r2,
    _effective_recruit_r2,
    _effective_ma_ratios,
    _effective_ws_min_explained,
    _cand_effective_units,
    _effective_rd_cap_per_unit,
    _with_sub_budget,
    _effective_simplify_budgets,
    _effective_tail_cap,
    _resolve_peel_cfg,
    Hotspot,
    _slice_tensor_map,
    _expand_inject_for_br,
    _interpret_logits_chunked,
    _match_vec_ema_onehot,
    _is_large_vec_ema_expr,
    _eval_bindings_env,
    _save_listing_npz,
    _load_listing_npz,
    _cond_int_domain,
    _extract_bank_Wv_basis,
    _extract_bank_Wo_basis,
    _eval_vec_ema_proj_features,
    _eval_tok_proj_features,
    _eval_bridge_delta,
    _unit_active_mask_from_dev_norm_torch,
    _unit_active_mask_from_dev_norm_np,
    _stream_to_features,
    _isin_tensor,
    _draft_top1_from_hidden,
    _draft_top1_and_margin_from_hidden,
    _draft_stats_from_hidden,
    _margin_pred_mask,
    _apply_post_draft_hidden,
    _project_hidden_to_logits,
    _build_site_metric_factors,
    _fit_bridge,
    _precompute_lse,
    _scalar_r2,
    _kl_vec,
    _kl_tail,
    _precompute_hidden_ref_from_hidden,
    _compute_cand_lse_hidden,
    _kl_vec_hidden,
    _kl_tail_hidden,
)
from .checkpoint import (
    DecompileCheckpoint,
    _apply_weight_deltas_inplace,
    _restore_weight_snapshot_inplace,
    _recalibrate_site_bridges,
    _build_ckpt_seed_streams_and_inject,
    compact_checkpoint,
)
from .search import (
    _bank_act_and_W_from_run,
    _bank_delta_from_run_tensor,
    _bank_delta_from_run,
    find_hotspots,
    _enumerate_bounded_candidates,
    bounded_circuit_search,
)
from .commit import (
    _align_mask_to_kl_shape,
    _check_mean_ablate_beat,
    _check_weight_space_double_gate,
    _build_permuted_control_inject,
    _Tier1Candidate,
    _CommitBatchState,
    _record_site_commit,
    _build_cand_extra_inject_and_post,
    _commit_circuits_batched,
    _commit_circuit_if_cum_ok,
    _PeelCache,
    _ensure_prep_orig,
)
from .step import (
    _is_plain_lexical_kind,
    _fit_operator_wo_peel,
    _fit_vec_ema_operator_wo_peel,
    _fit_subspace_wo_peel,
    peel_step,
)
from .loop import (
    peel_loop,
    peel_with_probes,
    peel_from_prompt,
    peel_active_discover,
)

__all__ = [
    "SiteBridge",
    "PeeledCircuit",
    "PeelConfig",
    "Hotspot",
    "prune_dead_remainder",
    "DecompileCheckpoint",
    "find_hotspots",
    "bounded_circuit_search",
    "peel_step",
    "peel_loop",
    "peel_with_probes",
    "peel_from_prompt",
    "peel_active_discover",
    "compact_checkpoint",
]
