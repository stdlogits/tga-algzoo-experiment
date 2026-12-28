"""Core peel data structures, sidecar bridge evaluation/fitting, post-draft hooks, and KL helpers."""

from __future__ import annotations

import copy
import inspect
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rslens import kl as rslens_kl

from tga_algzoo import shrdlu
from tga_algzoo.analysis import lens
from tga_algzoo.decompile import ledger as ledger_mod
from tga_algzoo.etaoin import asm, interp


@dataclass
class SiteBridge:
    """Linear sidecar bridge mapping one peeled circuit's symbolic stream into `(layer, sublayer)`."""

    layer: int
    sublayer: str                       # "attn" | "mlp" | "output"
    feat_kind: str                      # "scalar" | "onehot" | "vec" | "embed" | "tok_scalar" | "tok_proj"
    domain: int | None
    W: np.ndarray                       # [F, d] float32 (for tok_scalar: [1, d] w_none)
    b: np.ndarray                       # [d] float32
    proj: np.ndarray | None = None      # tok_proj: [d, r] deterministic W_v/W_o SVD; tok_scalar: [2] or [2, d, d]; r-refine site: [d, d] R_site
    basis: str = "W_E"                  # tok_proj embedding table: "W_E" (S-space) | "W_U" (R-space)
    _w_dir_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _w_dir_key: tuple[int, int, tuple[int, ...], float, float] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def get_w_dir(self) -> np.ndarray | None:
        """Return cached primary write direction `[d]` (float64), invalidated whenever `self.W` changes."""
        if self.feat_kind == "tok_scalar":
            return None
        W = self.W
        sz = int(W.size)
        if sz == 0 or W.ndim != 2:
            return None
        key = (id(W), int(W.ctypes.data), tuple(W.shape), float(W.flat[0]), float(W.flat[-1]))
        if self._w_dir_cache is not None and self._w_dir_key == key:
            return self._w_dir_cache
        W_f64 = W.astype(np.float64)
        if W_f64.shape[0] == 1:
            w_row = W_f64[0]
        else:
            row_norms = np.linalg.norm(W_f64, axis=1)
            best_row = W_f64[int(np.argmax(row_norms))]
            try:
                _, s_w, Vt_w = np.linalg.svd(W_f64, full_matrices=False)
                if s_w.size > 0 and float(s_w[0]) > 1e-10:
                    v0 = Vt_w[0]
                    sgn_v = -1.0 if float(np.dot(v0, best_row)) < 0.0 else 1.0
                    w_row = (sgn_v * float(s_w[0])) * v0
                else:
                    w_row = best_row
            except np.linalg.LinAlgError:
                w_row = best_row
        self._w_dir_cache = w_row
        self._w_dir_key = key
        return w_row


@dataclass
class _PostDraftEntry:
    """Internal runtime entry for post-draft (`r-refine` / `r-confidence` / `copy-suppress`) hidden-space bridges."""

    draft_trig: list[int]
    bridge: SiteBridge
    pred_mask: torch.Tensor | None = None
    is_copy_suppress: bool = False
    draft_margin_pred: tuple[str, float] | None = None
    draft_stat_kind: str = "margin"     # "margin" | "entropy"


@dataclass
class PeeledCircuit:
    """One committed, causally verified circuit inside a `DecompileCheckpoint`."""

    name: str
    kind: str
    expr: Any
    def_head: str = "define"            # v4: always emits `"define"`
    units: list[str] = field(default_factory=list)
    bridges: list[SiteBridge] = field(default_factory=list)
    bank_dof: int = 1
    expr_dof: int = 1
    round_added: int = 0
    source: str = "mechanistic"         # "mechanistic" | "search" | "prompt"
    local_kl: float = 0.0
    ctrl_kl: float = 0.0
    subspace_r2: float = 1.0
    gloss: str = ""
    score_exprs: list[Any] = field(default_factory=list)
    draft_trig: list[int] = field(default_factory=list)
    pred_in_expr: Any | None = None
    draft_margin_pred: tuple[str, float] | None = None
    draft_stat_kind: str = "margin"     # "margin" | "entropy"
    peel_mode: str = "unit"             # "unit" | "operator" | "subspace"
    peeled_energy_frac: float = 0.0

    def __post_init__(self) -> None:
        # v4 has only `(define ...)`; normalize any legacy `"define-rep"` tag on construction.
        if self.def_head != "define":
            self.def_head = "define"
        if self.draft_margin_pred is not None:
            op_m, tau_m = self.draft_margin_pred
            self.draft_margin_pred = (str(op_m), float(tau_m))
        if self.draft_stat_kind not in ("margin", "entropy"):
            self.draft_stat_kind = "margin"
        if self.peel_mode not in ("unit", "operator", "subspace"):
            self.peel_mode = "unit"
        self.peeled_energy_frac = float(np.clip(float(self.peeled_energy_frac), 0.0, 1.0))

    @property
    def combine_rules(self) -> list[Any]:
        """Backwards-compatible alias for v4 `score_exprs`."""
        return self.score_exprs

    @combine_rules.setter
    def combine_rules(self, val: list[Any]) -> None:
        self.score_exprs = list(val)


def _is_post_draft(c: PeeledCircuit) -> bool:
    """True for post-draft `r-refine` / `r-confidence` / `copy-suppress` circuits operating on `draft`/`top`."""
    return (
        c.kind in ("r-refine", "r-confidence", "copy-suppress")
        or bool(c.draft_trig)
        or (c.draft_margin_pred is not None)
    )


def _has_site_r_refine_bridges(c: PeeledCircuit) -> bool:
    """True for `r-refine`/`r-confidence` circuits bridged directly at an intermediate site `(sl, 'attn'|'mlp')`."""
    return (
        _is_post_draft(c)
        and (
            (c.kind == "r-refine" and bool(c.draft_trig))
            or (c.kind == "r-confidence" and c.draft_margin_pred is not None)
        )
        and any(br.sublayer in ("attn", "mlp") for br in c.bridges)
    )


def _is_v4_score_expr(expr: Any) -> bool:
    """Return True if `expr` is a native shrdlu v4 score-vector term (`vote`, `(* (one-hot ...) w)`, or `(* draft w)`)."""
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h == "vote":
        return True
    if h == "*" and len(expr) == 3:
        return (
            (isinstance(expr[1], list) and expr[1][:1] == ["one-hot"])
            or (isinstance(expr[2], list) and expr[2][:1] == ["one-hot"])
            or expr[1] == "draft"
            or expr[2] == "draft"
        )
    if h == "one-hot":
        return True
    return False


def _extract_v4_score_terms(form: Any) -> list[Any]:
    """Flatten a v4 score-vector sum (`->`, binary `+`, or single term) into individual score terms, skipping holes."""
    out: list[Any] = []
    stack: list[Any] = [form]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h == "?":
            continue
        if h == "->":
            for step in reversed(cur[2:]):
                if isinstance(step, list) and len(step) == 2 and step[0] == "+":
                    stack.append(step[1])
            if len(cur) >= 2:
                stack.append(cur[1])
            continue
        if h == "+" and len(cur) == 3:
            stack.append(cur[2])
            stack.append(cur[1])
            continue
        if _is_v4_score_expr(cur):
            out.append(copy.deepcopy(cur))
    return out


_RD_MULT_DEFAULT: float = 32.0
_RD_MULT_BACKBONE: float = 8.0


@dataclass
class PeelConfig:
    """Unified 3-knob fidelity, validity, and rate-distortion config for iterative peeling & search.

    Three principled knobs govern acceptance (all secondary caps derive from them):
      1. Fidelity–coverage dial: `max_cum_kl` (nats) or dimensionless `kl_frac` (fraction of base
         output entropy `H(p_orig)`), plus `min_cum_r2` for scalar (`out == 1`) tasks.
      2. Mechanistic-validity bar: `min_explained` (dimensionless explained fraction
         `f_expl = 1 - KL_sym / KL_mean ≈ R²_{M_site}`), from which Tier-1/Tier-2/backbone/
         recruitment/subspace R² floors and held-out causal mean-ablation & double-gate beats derive.
      3. Parameter-free MDL / Anti-FM1 invariants: `strict_dof` (`expr_dof < bank_dof`) and
         `tier1_beat_mean_ablate` (held-out causal beat over mean-ablation / permuted control).

    Per-unit distortion is bounded by a scale-invariant rate-distortion cap
    `λ = rd_mult * (max_cum_kl / total_live_units)` (tighter in Pass-1 backbone, relaxed in Pass 2),
    replacing depth- and BAR-based heuristics.
    """

    # --- Knob 1: Fidelity–coverage dial ---
    max_cum_kl: float = 0.10                    # cumulative KL(orig || hybrid_k) ceiling in nats on held-out [vs:]
    kl_frac: float | None = None                # optional dimensionless dial: max_cum_kl = kl_frac * H(p_orig)
    min_cum_r2: float = 0.95                    # cumulative R^2 floor vs orig (scalar out == 1 tasks only)
    # Optional explicit KL overrides (None -> derived from `max_cum_kl`)
    max_cum_tail_kl: float | None = None        # None -> 10.0 * max_cum_kl
    max_step_kl_inc: float | None = None        # None -> 0.20 * max_cum_kl (single-circuit blast-radius ceiling)
    probe_max_kl_inc: float | None = None       # None -> 0.20 * max_cum_kl (OOD probe relative ΔKL budget)
    simplify_max_kl: float | None = None        # None -> min(0.015, 0.10 * max_cum_kl) (<= 0.005 if out < 256)
    simplify_max_tail_kl: float | None = None   # None -> min(0.15, 0.25 * eff_tail_kl) (<= 0.02 if out < 256)

    # --- Knob 2: Mechanistic-validity bar ---
    min_explained: float = 0.15                 # minimum explained fraction f_expl ≈ R^2_{M_site}

    # --- Knob 3: Parameter-free MDL & causal beat ---
    tier1_beat_mean_ablate: bool = True         # require Tier-1 commits to beat held-out mean-ablation

    # --- Scale-invariant rate-distortion cap & two-tier schedule ---
    rd_cap_mult: float | None = None            # None -> 32.0 (Pass 2 / single-pass), 8.0 in Pass-1 backbone; <=0/inf disables
    two_tier_schedule: bool = True              # Pass 1 high-precision backbone (0..L-1) before Pass 2 refinement (L >= 4)
    backbone_lexical_r2: float | None = None    # active Pass-1 lexical R^2 floor set internally by `peel_loop`

    # --- Structural & operational controls ---
    chunk_size: int = 32                        # mini-batch size for memory-safe streaming on multi-doc batches (B=128..256)
    max_hotspots: int = 8                       # top unexplained RelP hotspots inspected per peel_step
    max_commits_per_step: int = 32              # cap commits per peel_step call
    max_hotspot_units: int = 12                 # cap units grouped into one hotspot bank
    use_mechanistic: bool = True                # run Tier-1 mechanistic lifting on ckpt.remainder every round
    use_search: bool = True                     # enable Tier-2 bounded circuit-aware search on hotspots
    max_bridge_features: int = 16               # hard cap on search bridge feature width F (bans dense embed(d) overfitting!)
    max_discrete_table: int = 64
    min_relp_edge: float = 0.015
    top_k_ov_units: int = 96
    top_k_mlp_units: int = 128
    simplify_first: bool = True
    simplify_min_score: float = 0.985           # scalar (out == 1) 1 - RMSE/sd floor for simplify
    simplify_max_rounds: int = 2
    recruit_ensembles: bool = True
    max_ensemble_units: int = 96
    commit_batch_size: int = 8
    scan_all_band_units: bool = True
    use_metric_bridges: bool = True
    recalibrate_site_bridges: bool = True
    allow_operator_peel: bool = True            # additive weight-space ΔW_O subtraction for multiplexed tok_scalar banks
    allow_subspace_peel: bool = True            # static orthogonal subspace projection W_O (I - U U^T) for multiplexed banks
    peel_rare_tail: bool = False
    rare_max_fire_rate: float = 0.035
    rare_max_batches: int = 2
    rare_bridge_min_tr_active: int = 16         # refit Tier-1 bridges on x_stream stratified docs when x_tr fires < this
    seed: int = 0
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None


def _compute_base_entropy(
    *,
    orig_ent_val: torch.Tensor | None = None,
    orig_logits_val: torch.Tensor | None = None,
    orig_lse_val: torch.Tensor | None = None,
    pos_mask_val: torch.Tensor | None = None,
) -> float | None:
    """Compute exact mean held-out base output entropy `H(p_orig)` in nats."""
    ent: torch.Tensor | None = None
    if orig_ent_val is not None:
        ent = orig_ent_val.detach().float()
    elif orig_logits_val is not None and int(orig_logits_val.shape[-1]) > 1:
        lg = orig_logits_val.detach().float()
        lse = (
            orig_lse_val.detach().float()
            if orig_lse_val is not None
            else torch.logsumexp(lg, dim=-1, keepdim=True)
        )
        log_p = lg - lse
        ent = -(log_p.exp() * log_p).sum(dim=-1)
    if ent is None or ent.numel() == 0:
        return None
    if pos_mask_val is not None:
        pm = pos_mask_val.to(device=ent.device, dtype=torch.bool)
        if pm.shape == ent.shape:
            if bool(pm.any()):
                return float(ent[pm].mean().item())
        elif ent.ndim == 2 and ent.shape[1] == 1 and pm.ndim == 2 and pm.shape[0] == ent.shape[0]:
            pm_l = pm[:, -1:]
            if bool(pm_l.any()):
                return float(ent[pm_l].mean().item())
        elif ent.ndim == 1 and pm.ndim == 2 and pm.shape[0] == ent.shape[0]:
            pm_l = pm[:, -1]
            if bool(pm_l.any()):
                return float(ent[pm_l].mean().item())
    return float(ent.mean().item())


def _resolve_kl_budget_from_entropy(
    pcfg: PeelConfig,
    orig: asm.Listing,
    *,
    orig_ent_val: torch.Tensor | None = None,
    orig_logits_val: torch.Tensor | None = None,
    orig_lse_val: torch.Tensor | None = None,
    pos_mask_val: torch.Tensor | None = None,
) -> tuple[PeelConfig, float | None]:
    """Resolve `kl_frac * H(p_orig)` into a concrete `max_cum_kl` when `pcfg.kl_frac` is set."""
    if pcfg.kl_frac is None or orig.out == 1:
        return pcfg, None
    base_ent = _compute_base_entropy(
        orig_ent_val=orig_ent_val,
        orig_logits_val=orig_logits_val,
        orig_lse_val=orig_lse_val,
        pos_mask_val=pos_mask_val,
    )
    if base_ent is None:
        base_ent = 0.5 * math.log(max(2, int(orig.out)))
    eff_kl = max(0.0, float(pcfg.kl_frac) * max(0.0, float(base_ent)))
    rcfg = copy.copy(pcfg)
    rcfg.max_cum_kl = eff_kl
    rcfg.kl_frac = None
    return rcfg, float(base_ent)


def _effective_max_cum_tail_kl(pcfg: PeelConfig) -> float:
    """Resolve cumulative 99th-percentile tail KL ceiling (`10 * max_cum_kl` by default)."""
    if pcfg.max_cum_tail_kl is not None:
        return float(pcfg.max_cum_tail_kl)
    return 10.0 * max(0.0, float(pcfg.max_cum_kl))


def _effective_max_step_kl_inc(pcfg: PeelConfig) -> float:
    """Resolve single-circuit blast-radius KL ceiling (`0.20 * max_cum_kl` by default)."""
    if pcfg.max_step_kl_inc is not None:
        return float(pcfg.max_step_kl_inc)
    return 0.20 * max(0.0, float(pcfg.max_cum_kl))


def _effective_probe_max_kl_inc(pcfg: PeelConfig) -> float:
    """Resolve OOD probe-domain relative ΔKL budget (`0.20 * max_cum_kl` by default)."""
    if pcfg.probe_max_kl_inc is not None:
        return float(pcfg.probe_max_kl_inc)
    return 0.20 * max(0.0, float(pcfg.max_cum_kl))


def _effective_tier1_r2(pcfg: PeelConfig) -> float:
    """Tier-1 held-out subspace R² floor (= `min_explained`)."""
    return float(pcfg.min_explained)


def _effective_search_r2(pcfg: PeelConfig) -> float:
    """Tier-2 search held-out subspace R² floor derived from `min_explained` (0.45 at 0.15)."""
    f = float(pcfg.min_explained)
    base = f if f <= 0.0 else min(0.85, 3.0 * f)
    if pcfg.backbone_lexical_r2 is not None:
        return max(base, float(pcfg.backbone_lexical_r2))
    return base


def _effective_backbone_r2(pcfg: PeelConfig) -> float:
    """Pass-1 backbone lexical R² floor derived from `min_explained` (0.50 at 0.15)."""
    f = float(pcfg.min_explained)
    return f if f <= 0.0 else min(0.85, f + 0.35)


def _effective_subspace_r2(pcfg: PeelConfig) -> float:
    """Weight-space orthogonal subspace R² floor derived from `min_explained` (0.55 at 0.15)."""
    f = float(pcfg.min_explained)
    return f if f <= 0.0 else min(0.90, f + 0.40)


def _effective_recruit_r2(pcfg: PeelConfig) -> tuple[float, float]:
    """Ensemble recruitment `(min_r2_tr, min_r2_va)` derived from `min_explained` (0.35, 0.30 at 0.15)."""
    f = float(pcfg.min_explained)
    if f <= 0.0:
        return f, f
    r2_va = min(0.85, 2.0 * f)
    r2_tr = min(0.90, r2_va + 0.05)
    return r2_tr, r2_va


def _effective_ma_ratios(min_explained: float) -> tuple[float, float, float]:
    """Mean-ablation `(active_ratio, global_no_active_ratio, global_with_active_ratio)` from `min_explained`.

    At default `min_explained=0.15`, yields `(0.90, 0.95, 0.98)`.
    """
    f = max(0.0, min(0.90, float(min_explained)))
    return (
        1.0 - (2.0 / 3.0) * f,
        1.0 - (1.0 / 3.0) * f,
        1.0 - (2.0 / 15.0) * f,
    )


def _effective_ws_min_explained(min_explained: float) -> float:
    """Minimum active-token KL reduction required for weight-space (`operator`/`subspace`) peels.

    At default `min_explained=0.15`, yields `1/3` (`kl_sym <= (2/3) * kl_zero`, i.e., `kl_zero >= 1.5 * kl_sym`).
    """
    return max(1.0 / 3.0, min(0.90, 2.0 * max(0.0, float(min_explained))))


def _cand_effective_units(cand: PeeledCircuit) -> float:
    """Effective peeled unit count for rate-distortion budgeting (energy-weighted for weight-space peels)."""
    n_u = float(max(1, len(cand.units)))
    if cand.peel_mode != "unit" and float(cand.peeled_energy_frac) > 0.0:
        return max(1.0, n_u * min(1.0, float(cand.peeled_energy_frac)))
    return n_u


def _effective_rd_cap_per_unit(
    pcfg: PeelConfig,
    total_live_units: int,
) -> float | None:
    """Scale-invariant per-unit rate-distortion cap `λ = rd_mult * (max_cum_kl / total_live_units)`.

    Returns nats per peeled unit, or `None` when disabled (`rd_cap_mult <= 0` or non-finite).
    """
    mult = _RD_MULT_DEFAULT if pcfg.rd_cap_mult is None else float(pcfg.rd_cap_mult)
    if mult <= 0.0 or not math.isfinite(mult):
        return None
    n_live = max(1, int(total_live_units))
    return mult * (max(0.0, float(pcfg.max_cum_kl)) / float(n_live))


def _with_sub_budget(
    pcfg: PeelConfig,
    sub_max_cum_kl: float,
    total_live_units: int,
) -> PeelConfig:
    """Return a copy of `pcfg` with `max_cum_kl` capped at `sub_max_cum_kl` while preserving
    the global tail, step, probe, and per-unit rate-distortion caps."""
    sub_kl = float(sub_max_cum_kl)
    if sub_kl >= float(pcfg.max_cum_kl) - 1e-12:
        return pcfg
    scfg = copy.copy(pcfg)
    eff_tail = _effective_max_cum_tail_kl(pcfg)
    eff_step = _effective_max_step_kl_inc(pcfg)
    eff_probe = _effective_probe_max_kl_inc(pcfg)
    eff_rd = _effective_rd_cap_per_unit(pcfg, total_live_units)
    scfg.max_cum_kl = sub_kl
    scfg.max_cum_tail_kl = eff_tail
    scfg.max_step_kl_inc = eff_step
    scfg.probe_max_kl_inc = eff_probe
    if eff_rd is not None and sub_kl > 1e-12:
        scfg.rd_cap_mult = eff_rd * float(max(1, int(total_live_units))) / sub_kl
    return scfg


def _effective_simplify_budgets(pcfg: PeelConfig, orig: asm.Listing) -> tuple[float, float]:
    """Resolve effective `(max_kl, max_tail_kl)` for `simplify_initial`, preserving explicit caller overrides."""
    if pcfg.simplify_max_kl is not None:
        max_kl_eff = float(pcfg.simplify_max_kl)
    else:
        max_kl_eff = min(0.015, 0.10 * max(0.0, float(pcfg.max_cum_kl)))
        if orig.out < 256:
            max_kl_eff = min(max_kl_eff, 0.005)
    if pcfg.simplify_max_tail_kl is not None:
        max_tail_eff = float(pcfg.simplify_max_tail_kl)
    else:
        max_tail_eff = min(0.15, 0.25 * _effective_max_cum_tail_kl(pcfg))
        if orig.out < 256:
            max_tail_eff = min(max_tail_eff, 0.02)
    return max_kl_eff, max_tail_eff


def _effective_tail_cap(max_cum_tail_kl: float, cur_tail_kl: float | None) -> float:
    """Avoid deadlocking when post-simplify baseline tail KL already exceeds `max_cum_tail_kl`."""
    cap = float(max_cum_tail_kl)
    if cur_tail_kl is not None and float(cur_tail_kl) > cap:
        return max(cap, float(cur_tail_kl) + 0.05)
    return cap


def _resolve_peel_cfg(cfg: PeelConfig | None, orig: asm.Listing) -> PeelConfig:
    """Return `cfg` if given, else default `PeelConfig` scaled to `orig.out`."""
    if cfg is not None:
        return cfg
    return PeelConfig(
        max_commits_per_step=(256 if orig.out >= 4096 else 32),
    )


@dataclass
class Hotspot:
    """One unexplained high-RelP unit bank in `ckpt.remainder`, anchored to its real RelP parents."""

    layer: int
    sublayer: str                       # "attn" | "mlp"
    units: list[str]
    relp_score: float
    parents: list[str]                  # top 1-3 RelP parent streams (committed reps + tok/x/pos)
    q_parents: list[str] = field(default_factory=list)
    k_parents: list[str] = field(default_factory=list)
    bank_dof: int = 0
    note: str = ""


def _slice_tensor_map(
    m: dict[Any, Any] | None, s: int, e: int, B: int, dev: torch.device, dt: torch.dtype,
) -> dict[Any, Any] | None:
    if not m:
        return None
    out: dict[Any, Any] = {}
    for k, v in m.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        if v.ndim >= 1 and int(v.shape[0]) == 1:
            t = v
        elif v.ndim >= 1 and int(v.shape[0]) == B and (s != 0 or e != B):
            t = v[s:e]
        else:
            t = v
        out[k] = t if (t.device == dev and t.dtype == dt) else t.to(device=dev, dtype=dt)
    return out


def _expand_inject_for_br(
    inj: dict[tuple[int, str], torch.Tensor] | None,
    lst: asm.Listing,
    B_c: int,
    T_c: int,
) -> dict[tuple[int, str], torch.Tensor] | None:
    """Zero-copy `.expand(...)` of `[1, 1, d]` broadcast injections for block-routed `interp.interpret`."""
    if not inj or lst.routing_block_size <= 0:
        return inj
    out: dict[tuple[int, str], torch.Tensor] | None = None
    for k, v in inj.items():
        Tq_k = 1 if (lst.readout == "last" and k[0] == lst.n_layers - 1) else T_c
        if (
            v.ndim == 3
            and (int(v.shape[0]) == 1 or int(v.shape[1]) == 1)
            and (int(v.shape[0]) != B_c or int(v.shape[1]) != Tq_k)
        ):
            if out is None:
                out = dict(inj)
            out[k] = v.expand(B_c, Tq_k, int(v.shape[2]))
    return out if out is not None else inj


def _interpret_logits_chunked(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    chunk_size: int = 32,
    device: torch.device,
    dtype: torch.dtype,
    prepared: interp.PreparedListing | None = None,
    ablate: dict[str, torch.Tensor] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    return_hidden: bool = False,
) -> torch.Tensor:
    """Memory-safe `interpret(..., logits_only=True)` over arbitrarily large batches `B`."""
    B = int(x.shape[0])
    T_seq = int(x.shape[1])
    if B <= chunk_size:
        ab_d = _slice_tensor_map(ablate, 0, B, B, device, dtype)
        inj_d = _expand_inject_for_br(_slice_tensor_map(inject_resid, 0, B, B, device, dtype), lst, B, T_seq)
        return interp.interpret(
            lst, x.to(device), dtype=dtype, device=device, logits_only=True,
            return_hidden=return_hidden, prepared=prepared, ablate=ab_d, inject_resid=inj_d,
        ).logits
    prep = prepared if prepared is not None else interp.prepare_listing(lst, device=device, dtype=dtype, logits_only=True)
    if return_hidden:
        lg_dev = device
    else:
        elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
        est_bytes = B * T_seq * int(lst.out) * elem_bytes
        lg_dev = device if (device.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
    parts: list[torch.Tensor] = []
    for s in range(0, B, chunk_size):
        e = min(B, s + chunk_size)
        ab_c = _slice_tensor_map(ablate, s, e, B, device, dtype)
        inj_c = _expand_inject_for_br(_slice_tensor_map(inject_resid, s, e, B, device, dtype), lst, e - s, T_seq)
        lg = interp.interpret(
            lst, x[s:e].to(device), dtype=dtype, device=device, logits_only=True,
            return_hidden=return_hidden, prepared=prep, ablate=ab_c, inject_resid=inj_c,
        ).logits
        lg_d = lg.detach()
        parts.append(lg_d if lg_d.device == lg_dev else lg_d.to(lg_dev))
    return torch.cat(parts, dim=0)


def _match_vec_ema_onehot(expr: Any) -> tuple[float, Any, int | None] | None:
    """Match `(ema dec (one-hot src [C]))` returning `(float(dec), src_expr, C_or_None)`."""
    if not isinstance(expr, list) or len(expr) != 3 or expr[0] != "ema":
        return None
    dec_raw = expr[1]
    if isinstance(dec_raw, bool) or not isinstance(dec_raw, (int, float)):
        return None
    inner = expr[2]
    if not isinstance(inner, list) or len(inner) not in (2, 3) or inner[0] != "one-hot":
        return None
    c_val: int | None = None
    if len(inner) == 3 and isinstance(inner[2], int) and not isinstance(inner[2], bool):
        c_val = int(inner[2])
    return float(dec_raw), inner[1], c_val


def _one_hot_width(node: Any, vocab_size: int | None) -> int | None:
    """If `node` is `(one-hot src [C])`, return its effective width `C` (falling back to `vocab_size`)."""
    if not isinstance(node, list) or len(node) not in (2, 3) or node[0] != "one-hot":
        return None
    if len(node) == 3 and isinstance(node[2], int) and not isinstance(node[2], bool):
        return int(node[2])
    return vocab_size or 0


def _contains_large_one_hot(expr: Any, vocab_size: int | None, *, max_one_hot: int = 64) -> bool:
    """Return True if `expr` contains any `(one-hot ...)` with width > `max_one_hot`."""
    if not isinstance(expr, list) or not expr:
        return False
    w = _one_hot_width(expr, vocab_size)
    if w is not None and w > max_one_hot:
        return True
    return any(_contains_large_one_hot(ch, vocab_size, max_one_hot=max_one_hot) for ch in expr[1:])


def _contains_large_scan_dict_onehot(expr: Any, vocab_size: int | None, *, max_one_hot: int = 64) -> bool:
    """Return True if `expr` contains a `scan-dict~`/`scan-dict` with a `V > max_one_hot` `one-hot`."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] in ("scan-dict~", "scan-dict"):
        return _contains_large_one_hot(expr, vocab_size, max_one_hot=max_one_hot)
    return any(_contains_large_scan_dict_onehot(ch, vocab_size, max_one_hot=max_one_hot) for ch in expr[1:])


def _is_large_vec_ema_expr(expr: Any, vocab_size: int | None, *, max_one_hot: int = 64) -> bool:
    m = _match_vec_ema_onehot(expr)
    if m is not None:
        _, _, c_val = m
        eff_c = c_val if c_val is not None else (vocab_size or 0)
        if eff_c > max_one_hot:
            return True
    return _contains_large_scan_dict_onehot(expr, vocab_size, max_one_hot=max_one_hot)


_EVAL_PROG_EXP_SUPPORT_CACHE: tuple[int, bool] | None = None


def _eval_program_supports_already_expanded() -> bool:
    global _EVAL_PROG_EXP_SUPPORT_CACHE
    fn = shrdlu.eval_program
    fid = id(fn)
    if _EVAL_PROG_EXP_SUPPORT_CACHE is not None and _EVAL_PROG_EXP_SUPPORT_CACHE[0] == fid:
        return _EVAL_PROG_EXP_SUPPORT_CACHE[1]
    try:
        supported = "already_expanded" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        supported = False
    _EVAL_PROG_EXP_SUPPORT_CACHE = (fid, supported)
    return supported


def _build_bindings_program(
    prog: shrdlu.Program,
    seq_len: int,
    *,
    prepend_bindings: list[tuple[str, str, Any]] | None = None,
    vocab_size: int | None = None,
    initial_env: dict[str, Any] | None = None,
) -> shrdlu.Program:
    """Construct a binding-only `shrdlu.Program` (no `[B, T, V]` score allocations)."""
    out_eff = prog.out if prog.out is not None else (prog.vocab if prog.vocab is not None else vocab_size)
    bind_body: list[Any] = []
    seen_nms: set[str] = set(initial_env.keys()) if initial_env else set()
    if prepend_bindings:
        for _dh, nm, ex in prepend_bindings:
            if nm not in seen_nms:
                if _is_large_vec_ema_expr(ex, out_eff):
                    seen_nms.add(nm)
                    continue
                bind_body.append(["define", nm, ex])
                seen_nms.add(nm)
    for f in prog.body[:-1]:
        if isinstance(f, list) and len(f) == 3 and f[0] == "define" and f[1] not in ("draft", "top", "draft-margin", "draft-entropy", "lg"):
            nm_f = str(f[1])
            if nm_f not in seen_nms:
                if _is_large_vec_ema_expr(f[2], out_eff):
                    seen_nms.add(nm_f)
                    continue
                bind_body.append(["define", nm_f, f[2]])
                seen_nms.add(nm_f)
    bind_body.append(0)
    return shrdlu.Program(
        arch=prog.arch,
        n=int(seq_len),
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        body=bind_body,
        bidirectional=prog.bidirectional,
        ape=prog.ape,
        out_kind=prog.out_kind,
        out_labels=prog.out_labels,
        blocks=prog.blocks,
        tokenizer=prog.tokenizer,
    )


def _eval_bindings_env(
    prog: shrdlu.Program,
    x_cpu: torch.Tensor,
    *,
    prepend_bindings: list[tuple[str, str, Any]] | None = None,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    vocab_size: int | None = None,
    initial_env: dict[str, Any] | None = None,
    skip_check: bool = False,
    already_expanded: bool = False,
    dtype: torch.dtype | None = None,
) -> shrdlu.EvalResult:
    """Evaluate ONLY top-level `define` bindings without allocating `[B, T, V]` score vectors."""
    v_eff = vocab_size if vocab_size is not None else (prog.vocab if prog.vocab is not None else prog.out)
    B_e = int(x_cpu.shape[0])
    seq_len = int(x_cpu.shape[1])
    if (
        already_expanded
        and prepend_bindings is None
        and initial_env is None
        and prog.body
        and prog.body[-1] == 0
        and prog.n >= seq_len
    ):
        p_bind = prog
        is_exp = True
    else:
        p_bind = _build_bindings_program(
            prog, seq_len, prepend_bindings=prepend_bindings, vocab_size=v_eff, initial_env=initial_env,
        )
        is_exp = False
    tok_obj = None if isinstance(tokenizer, str) else tokenizer
    eval_dt = dtype if dtype is not None else (torch.float32 if (B_e * seq_len * seq_len > 2_000_000) else torch.float64)
    eval_kw: dict[str, Any] = {
        "tokenizer": tok_obj,
        "encode_token": encode_token,
        "vocab_size": v_eff,
        "initial_env": initial_env,
        "skip_check": skip_check,
        "dtype": eval_dt,
    }
    if is_exp and _eval_program_supports_already_expanded():
        eval_kw["already_expanded"] = True
    return shrdlu.eval_program(p_bind, x_cpu, **eval_kw)


def _save_listing_npz(lst: asm.Listing, path: Path) -> None:
    """Lossless compact binary serialization of any `Listing` (fast even at 86.5M+ scale)."""
    meta = {
        "arch": lst.arch,
        "n": lst.n,
        "readout": lst.readout,
        "causal": lst.causal,
        "pos_embed": lst.pos_embed,
        "heads": lst.heads,
        "head_dim": lst.head_dim,
        "mlp_dim": lst.mlp_dim,
        "d": lst.d,
        "vocab": lst.vocab,
        "out": lst.out,
        "conv_size": lst.conv_size,
        "routing_block_size": lst.routing_block_size,
        "has_val_bias": lst.val_bias is not None,
        "has_readout_router": lst.readout_router is not None,
        "mixers": [ly.mixer for ly in lst.layers],
        "layer_flags": [
            {
                "has_gamma": ly.gamma is not None,
                "has_a_read": ly.a_read is not None,
                "has_attn_router": ly.attn_router is not None,
                "has_mlp_router": ly.mlp_router is not None,
            }
            for ly in lst.layers
        ],
    }
    arrays: dict[str, np.ndarray] = {
        "__meta__": np.array(json.dumps(meta)),
        "embed": lst.embed,
        "pos": lst.pos,
        "reads": lst.reads,
    }
    if lst.val_bias is not None:
        arrays["val_bias"] = lst.val_bias
    if lst.readout_router is not None:
        arrays["rr_q"], arrays["rr_b"] = lst.readout_router
    for l, ly in enumerate(lst.layers):
        p = f"L{l}_"
        arrays[p + "q"] = ly.q
        arrays[p + "k"] = ly.k
        arrays[p + "B"] = ly.B
        arrays[p + "ov"] = ly.ov
        arrays[p + "mlp"] = ly.mlp
        if ly.gamma is not None:
            arrays[p + "gamma"] = ly.gamma
        if ly.a_read is not None:
            arrays[p + "a_read"] = ly.a_read
            arrays[p + "b_read"] = ly.b_read
            arrays[p + "A_log"] = ly.A_log
            arrays[p + "dt_bias"] = ly.dt_bias
            arrays[p + "q_conv"] = ly.q_conv
            arrays[p + "k_conv"] = ly.k_conv
            arrays[p + "v_conv"] = ly.v_conv
        if ly.attn_router is not None:
            arrays[p + "ar_q"], arrays[p + "ar_b"] = ly.attn_router
        if ly.mlp_router is not None:
            arrays[p + "mr_q"], arrays[p + "mr_b"] = ly.mlp_router
    np.savez(path, **arrays)


def _load_listing_npz(path: Path) -> asm.Listing:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"].item()))
        layers: list[asm.Layer] = []
        for l, (mx, lf) in enumerate(zip(meta["mixers"], meta["layer_flags"])):
            p = f"L{l}_"
            layers.append(
                asm.Layer(
                    mixer=mx,
                    q=z[p + "q"].copy(),
                    k=z[p + "k"].copy(),
                    B=z[p + "B"].copy(),
                    ov=z[p + "ov"].copy(),
                    mlp=z[p + "mlp"].copy(),
                    gamma=z[p + "gamma"].copy() if lf["has_gamma"] else None,
                    a_read=z[p + "a_read"].copy() if lf["has_a_read"] else None,
                    b_read=z[p + "b_read"].copy() if lf["has_a_read"] else None,
                    A_log=z[p + "A_log"].copy() if lf["has_a_read"] else None,
                    dt_bias=z[p + "dt_bias"].copy() if lf["has_a_read"] else None,
                    q_conv=z[p + "q_conv"].copy() if lf["has_a_read"] else None,
                    k_conv=z[p + "k_conv"].copy() if lf["has_a_read"] else None,
                    v_conv=z[p + "v_conv"].copy() if lf["has_a_read"] else None,
                    attn_router=(z[p + "ar_q"].copy(), z[p + "ar_b"].copy()) if lf["has_attn_router"] else None,
                    mlp_router=(z[p + "mr_q"].copy(), z[p + "mr_b"].copy()) if lf["has_mlp_router"] else None,
                )
            )
        return asm.Listing(
            arch=meta["arch"],
            n=meta["n"],
            readout=meta["readout"],
            causal=meta["causal"],
            pos_embed=meta["pos_embed"],
            heads=meta["heads"],
            head_dim=meta["head_dim"],
            mlp_dim=meta["mlp_dim"],
            d=meta["d"],
            vocab=meta["vocab"],
            out=meta["out"],
            conv_size=meta["conv_size"],
            embed=z["embed"].copy(),
            pos=z["pos"].copy(),
            layers=layers,
            reads=z["reads"].copy(),
            val_bias=z["val_bias"].copy() if meta["has_val_bias"] else None,
            routing_block_size=meta["routing_block_size"],
            readout_router=(z["rr_q"].copy(), z["rr_b"].copy()) if meta["has_readout_router"] else None,
        )


def _cond_int_domain(expr: Any, *, max_domain: int = 16) -> int | None:
    """Return `k + 1` when `expr` is a discrete integer-branched `(cond ...)` or `(case val ...)`."""
    if not isinstance(expr, list):
        return None
    if len(expr) >= 3 and expr[0] == "cond":
        clauses = expr[1:]
    elif len(expr) >= 4 and expr[0] == "case":
        clauses = expr[2:]
    else:
        return None
    vals: list[int] = []
    for cl in clauses:
        if not isinstance(cl, list) or len(cl) != 2:
            return None
        v = cl[1]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
            return None
        iv = int(v)
        if iv < 0 or iv >= max_domain:
            return None
        vals.append(iv)
    dom = max(vals) + 1
    return dom if 2 <= dom <= max_domain else None


def _extract_bank_Wv_basis(
    lst: asm.Listing,
    units: list[str],
    r_max: int,
) -> np.ndarray | None:
    """Deterministic top-`r` right singular vectors `U_r ∈ R^{d × r}` of `units`' own `W_v` / MLP read weights (0 data-fitted params)."""
    if r_max <= 0:
        return None
    rows: list[np.ndarray] = []
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < lst.n_layers):
            continue
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                rows.append(ly.ov[h, c, 1].astype(np.float64))
        elif parts[1] == "MLP":
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                rows.append(ly.mlp[m, 0].astype(np.float64))
                rows.append(ly.mlp[m, 1].astype(np.float64))
    if not rows:
        return None
    M = np.stack(rows, axis=0)
    _, s_vals, Vt = np.linalg.svd(M, full_matrices=False)
    if s_vals.size == 0 or float(s_vals[0]) <= 1e-10:
        return None
    n_pos = int(np.sum(s_vals > 1e-8 * float(s_vals[0])))
    r = min(int(r_max), n_pos, int(Vt.shape[0]))
    if r <= 0:
        return None
    return np.ascontiguousarray(Vt[:r].T, dtype=np.float32)  # [d, r]


def _extract_bank_Wo_basis(
    lst: asm.Listing,
    units: list[str],
    r_max: int,
    *,
    transport: np.ndarray | None = None,
) -> np.ndarray | None:
    """Deterministic top-`r` right singular vectors `U_r ∈ R^{d × r}` of `units`' own `W_o` / MLP write weights (0 data-fitted params).

    When `transport` (`R_l ∈ R^{d × d}`) is provided, transports write rows via `W_o @ R_l.T` before SVD.
    """
    if r_max <= 0:
        return None
    rows: list[np.ndarray] = []
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < lst.n_layers):
            continue
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                rows.append(ly.ov[h, c, 2].astype(np.float64))
        elif parts[1] == "MLP":
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                rows.append(ly.mlp[m, 2].astype(np.float64))
    if not rows:
        return None
    M = np.stack(rows, axis=0)
    if transport is not None and transport.ndim == 2 and transport.shape[1] == M.shape[1]:
        M = M @ transport.astype(np.float64, copy=False).T
    _, s_vals, Vt = np.linalg.svd(M, full_matrices=False)
    if s_vals.size == 0 or float(s_vals[0]) <= 1e-10:
        return None
    n_pos = int(np.sum(s_vals > 1e-8 * float(s_vals[0])))
    r = min(int(r_max), n_pos, int(Vt.shape[0]))
    if r <= 0:
        return None
    return np.ascontiguousarray(Vt[:r].T, dtype=np.float32)  # [d, r]


def _eval_vec_ema_proj_features(
    dec: float,
    src_expr: Any,
    U_r: np.ndarray,
    orig_lst: asm.Listing,
    x_cpu: torch.Tensor,
    env: dict[str, Any] | None = None,
    *,
    include_none_col: bool = True,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    basis: str = "W_E",
) -> np.ndarray | None:
    """Compute exact `ema(dec, table[src] @ U_r)` in `R^r` (`table = W_U` if `basis=='W_U'` else `W_E`) without `[B, T, V]`."""
    table = orig_lst.reads if basis == "W_U" else orig_lst.embed
    V_t, d_t = table.shape
    if U_r.ndim != 2 or U_r.shape[0] != d_t:
        return None
    is_n: np.ndarray | None = None
    if src_expr == "in":
        idx_raw = x_cpu.detach().cpu().numpy().astype(np.int64)
    elif isinstance(src_expr, str) and env is not None and isinstance(env.get(src_expr), shrdlu.StreamVal):
        sv_s = env[src_expr]
        idx_raw = np.rint(sv_s.data.detach().cpu().numpy()).astype(np.int64)
        is_n = sv_s.is_none.detach().cpu().numpy() if sv_s.is_none is not None else None
    else:
        sv_s = ledger_mod._eval_expr_on_env(
            orig_lst, src_expr, x_cpu, [],
            tokenizer=tokenizer, encode_token=encode_token, initial_env=env,
        )
        if sv_s is None or sv_s.data.ndim != 2:
            return None
        idx_raw = np.rint(sv_s.data.detach().cpu().numpy()).astype(np.int64)
        is_n = sv_s.is_none.detach().cpu().numpy() if sv_s.is_none is not None else None
    idx = np.clip(idx_raw, 0, V_t - 1)
    uids, inv = np.unique(idx, return_inverse=True)
    proj_u = table[uids].astype(np.float32, copy=False) @ U_r.astype(np.float32, copy=False)
    inp = proj_u[inv].reshape(*idx.shape, U_r.shape[1]).astype(np.float64)  # [B, T, r]
    if is_n is not None:
        inp = np.where(is_n[..., None], 0.0, inp)
    B_e, T_e, _ = inp.shape
    if T_e > 0:
        dec_f = float(dec)
        w_in = 1.0 - dec_f
        if dec_f == 0.0:
            y = w_in * inp
        else:
            try:
                from scipy.signal import lfilter
                y = lfilter([w_in], [1.0, -dec_f], inp, axis=1)
            except Exception:
                y = np.empty_like(inp)
                y[:, 0, :] = w_in * inp[:, 0, :]
                for t_i in range(1, T_e):
                    y[:, t_i, :] = dec_f * y[:, t_i - 1, :] + w_in * inp[:, t_i, :]
    else:
        y = np.empty_like(inp)
    if include_none_col:
        none_col = np.zeros((B_e, T_e, 1), dtype=np.float64)
        return np.concatenate([y, none_col], axis=-1)
    return y


def _eval_tok_proj_features(
    sv: shrdlu.StreamVal | None,
    expr: Any | None,
    U_r: np.ndarray,
    orig_lst: asm.Listing,
    x_cpu: torch.Tensor,
    env: dict[str, Any] | None = None,
    *,
    include_none_col: bool = True,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    basis: str = "W_E",
    precomputed_idx: tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[int, ...]] | None = None,
) -> np.ndarray | None:
    """Project a token-valued stream (or `vec-ema`) onto deterministic `[d, r]` basis `U_r` in `W_E` or `W_U` space."""
    if expr is not None:
        m_ema = _match_vec_ema_onehot(expr)
        if m_ema is not None:
            dec_v, src_ex, _ = m_ema
            return _eval_vec_ema_proj_features(
                dec_v, src_ex, U_r, orig_lst, x_cpu, env,
                include_none_col=include_none_col, encode_token=encode_token, tokenizer=tokenizer,
                basis=basis,
            )
    if sv is None or sv.data.ndim != 2:
        return None
    table = orig_lst.reads if basis == "W_U" else orig_lst.embed
    V_t, d_t = table.shape
    if U_r.ndim != 2 or U_r.shape[0] != d_t:
        return None
    if precomputed_idx is not None:
        uids, inv, is_n, arr_shape = precomputed_idx
        if uids.size > 0 and int(uids.max()) >= V_t:
            uids = np.clip(uids, 0, V_t - 1)
    else:
        arr = sv.data.detach().cpu().numpy()
        arr_shape = arr.shape
        is_n = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        idx = np.clip(np.rint(arr).astype(np.int64), 0, V_t - 1)
        uids, inv = np.unique(idx, return_inverse=True)
    proj_u = table[uids].astype(np.float32, copy=False) @ U_r.astype(np.float32, copy=False)
    fp = proj_u[inv].reshape(*arr_shape, U_r.shape[1]).astype(np.float64)  # [B, T, r]
    if is_n is not None:
        fp = np.where(is_n[..., None], 0.0, fp)
    if include_none_col:
        n_col = (
            is_n.astype(np.float64)[..., None]
            if is_n is not None
            else np.zeros((*arr_shape, 1), dtype=np.float64)
        )
        return np.concatenate([fp, n_col], axis=-1)
    return fp


def _eval_bridge_delta(
    br: SiteBridge,
    sv: shrdlu.StreamVal | None,
    orig_lst: asm.Listing,
    x_cpu: torch.Tensor,
    *,
    env: dict[str, Any] | None = None,
    max_one_hot: int = 64,
    expr: Any | None = None,
    cached_feats: np.ndarray | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
) -> np.ndarray | None:
    """Evaluate a `SiteBridge` (`scalar`/`onehot`/`vec`/`tok_scalar`/`tok_proj`) into float32 `[B, Tq, d]`."""
    d_m = int(br.b.shape[0])
    T_in = int(x_cpu.shape[1])
    Tq_b = 1 if (orig_lst.readout == "last" and br.layer == orig_lst.n_layers - 1) else T_in

    if br.feat_kind == "tok_scalar":
        if sv is None or sv.data.ndim != 2 or br.proj is None:
            return None
        arr = sv.data.detach().cpu().numpy()
        is_n = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        if Tq_b == 1 and arr.shape[1] > 1:
            arr = arr[:, -1:]
            if is_n is not None:
                is_n = is_n[:, -1:]
        V_e, d_e = orig_lst.embed.shape
        V_u, d_u = orig_lst.reads.shape
        idx_raw = np.rint(arr).astype(np.int64)
        idx_e = np.clip(idx_raw, 0, V_e - 1)
        idx_u = np.clip(idx_raw, 0, V_u - 1)
        out = np.zeros((*arr.shape, d_m), dtype=np.float32)
        if br.proj.ndim == 1:
            a0 = float(br.proj[0]) if br.proj.size >= 1 else 0.0
            a1 = float(br.proj[1]) if br.proj.size >= 2 else 0.0
            if abs(a0) > 1e-12 and d_e == d_m:
                out += a0 * orig_lst.embed[idx_e].astype(np.float32, copy=False)
            if abs(a1) > 1e-12 and d_u == d_m:
                out += a1 * orig_lst.reads[idx_u].astype(np.float32, copy=False)
        elif br.proj.ndim == 3 and br.proj.shape[0] == 2 and br.proj.shape[2] == d_m:
            use_e = d_e == br.proj.shape[1] and bool(np.any(br.proj[0]))
            use_u = d_u == br.proj.shape[1] and bool(np.any(br.proj[1]))
            uids_e: np.ndarray | None = None
            inv_e: np.ndarray | None = None
            if use_e:
                uids_e, inv_e = np.unique(idx_e, return_inverse=True)
                proj_e = orig_lst.embed[uids_e].astype(np.float32, copy=False) @ br.proj[0].astype(np.float32, copy=False)
                out += proj_e[inv_e].reshape(*arr.shape, d_m)
            if use_u:
                if uids_e is not None and inv_e is not None and V_e == V_u:
                    uids_u, inv_u = uids_e, inv_e
                else:
                    uids_u, inv_u = np.unique(idx_u, return_inverse=True)
                proj_u = orig_lst.reads[uids_u].astype(np.float32, copy=False) @ br.proj[1].astype(np.float32, copy=False)
                out += proj_u[inv_u].reshape(*arr.shape, d_m)
        if is_n is not None:
            w_none = br.W[0].astype(np.float32, copy=False) if br.W.shape[0] >= 1 else np.zeros(d_m, dtype=np.float32)
            out = np.where(is_n[..., None], w_none, out)
        out = out + br.b.astype(np.float32, copy=False)
        return out

    if br.feat_kind == "tok_proj":
        if cached_feats is not None:
            feats_p = cached_feats
        else:
            if br.proj is None or br.proj.ndim != 2:
                return None
            r_p = int(br.proj.shape[1])
            inc_none = int(br.W.shape[0]) == r_p + 1
            feats_p = _eval_tok_proj_features(
                sv, expr, br.proj, orig_lst, x_cpu, env,
                include_none_col=inc_none, encode_token=encode_token, tokenizer=tokenizer,
                basis=br.basis,
            )
        if feats_p is None or feats_p.shape[-1] != br.W.shape[0]:
            return None
        fv = feats_p[:, -1:] if (Tq_b == 1 and feats_p.shape[1] > 1) else feats_p
        return (fv.astype(np.float32, copy=False) @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False))

    cf = cached_feats
    if cf is None:
        if sv is None:
            return None
        cf, _, _ = _stream_to_features(sv, orig_lst, max_one_hot=max_one_hot, expr=expr)
    if cf.shape[-1] != br.W.shape[0]:
        return None
    fv = cf[:, -1:] if (Tq_b == 1 and cf.shape[1] > 1) else cf
    return (fv.astype(np.float32, copy=False) @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False))


def _eval_bridges_by_site(
    circ_bridges: list[tuple[str, Any, list[SiteBridge]]],
    orig_lst: asm.Listing,
    x_cpu: torch.Tensor,
    env: dict[str, Any],
    *,
    max_one_hot: int = 64,
    dev_t: torch.device,
    dt_t: torch.dtype,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict[tuple[int, str], torch.Tensor], bool]:
    """Accumulate bridge deltas per `(layer, sublayer)` before H2D (`<= 1` transfer per site).

    Batches all linear bridges (`scalar`/`onehot`/`vec`/`embed`/`tok_proj`) at each site into ONE
    `[B*Tq, sum_F] @ [sum_F, d]` GEMM (on `dev_t` when CUDA/MPS, BLAS on CPU), and accumulates any
    `tok_scalar` bridges into a single CPU `[B, Tq, d]` float32 buffer before a single transfer.
    Returns `(inject_by_site, all_ok)`.
    """
    if not circ_bridges:
        return {}, True
    B = int(x_cpu.shape[0])
    T_in = int(x_cpu.shape[1])
    d_m = int(orig_lst.d)
    feat_cache: dict[str, np.ndarray | None] = {}
    # Per-site buckets: linear `(fv_list, W_list, b_sum)` and CPU accumulator for `tok_scalar`
    lin_by_site: dict[tuple[int, str], tuple[int, list[np.ndarray], list[np.ndarray], np.ndarray]] = {}
    cpu_by_site: dict[tuple[int, str], np.ndarray] = {}
    all_ok = True

    for nm, expr, brs in circ_bridges:
        if not brs:
            continue
        sv = env.get(nm)
        for br in brs:
            site_k = (br.layer, br.sublayer)
            Tq_b = 1 if (orig_lst.readout == "last" and br.layer == orig_lst.n_layers - 1) else T_in
            if br.feat_kind == "tok_scalar":
                delta_np = _eval_bridge_delta(
                    br, sv, orig_lst, x_cpu, env=env, max_one_hot=max_one_hot,
                    expr=expr, encode_token=encode_token, tokenizer=tokenizer,
                )
                if delta_np is None:
                    all_ok = False
                    continue
                acc_c = cpu_by_site.get(site_k)
                if acc_c is None:
                    cpu_by_site[site_k] = delta_np.astype(np.float32, copy=True)
                else:
                    acc_c += delta_np
                continue

            if br.feat_kind == "tok_proj":
                if br.proj is None or br.proj.ndim != 2:
                    all_ok = False
                    continue
                r_p = int(br.proj.shape[1])
                inc_none = int(br.W.shape[0]) == r_p + 1
                feats_p = _eval_tok_proj_features(
                    sv, expr, br.proj, orig_lst, x_cpu, env,
                    include_none_col=inc_none, encode_token=encode_token, tokenizer=tokenizer,
                    basis=br.basis,
                )
                if feats_p is None or feats_p.shape[-1] != br.W.shape[0]:
                    all_ok = False
                    continue
                fv = feats_p[:, -1:] if (Tq_b == 1 and feats_p.shape[1] > 1) else feats_p
            else:
                if nm not in feat_cache:
                    if sv is None:
                        feat_cache[nm] = None
                    else:
                        cf_arr, _, _ = _stream_to_features(sv, orig_lst, max_one_hot=max_one_hot, expr=expr)
                        feat_cache[nm] = cf_arr.astype(np.float32, copy=False)
                cf = feat_cache[nm]
                if cf is None or cf.shape[-1] != br.W.shape[0]:
                    all_ok = False
                    continue
                fv = cf[:, -1:] if (Tq_b == 1 and cf.shape[1] > 1) else cf

            fv32 = fv.astype(np.float32, copy=False)
            W32 = br.W.astype(np.float32, copy=False)
            b32 = br.b.astype(np.float32, copy=False)
            bucket = lin_by_site.get(site_k)
            if bucket is None:
                lin_by_site[site_k] = (Tq_b, [fv32], [W32], b32.copy())
            else:
                bucket[1].append(fv32)
                bucket[2].append(W32)
                np.add(bucket[3], b32, out=bucket[3])

    inject_out: dict[tuple[int, str], torch.Tensor] = {}
    is_accel = dev_t.type in ("cuda", "mps")
    F_BLK = 512

    for site_k in set(lin_by_site.keys()) | set(cpu_by_site.keys()):
        lin_b = lin_by_site.get(site_k)
        cpu_acc = cpu_by_site.get(site_k)
        if lin_b is not None:
            Tq_b, fv_list, W_list, b_sum = lin_b
            N_bt = B * Tq_b
            d_site = int(b_sum.shape[0])
            if is_accel:
                site_t = torch.as_tensor(b_sum, device=dev_t, dtype=torch.float32).reshape(1, 1, d_site).expand(B, Tq_b, d_site).clone()
                # Chunk across feature columns to bound peak temp memory while keeping <= few tiny H2D transfers
                blk_f: list[np.ndarray] = []
                blk_w: list[np.ndarray] = []
                blk_cols = 0
                for fv_i, W_i in zip(fv_list, W_list):
                    c_i = int(W_i.shape[0])
                    if blk_cols > 0 and blk_cols + c_i > F_BLK:
                        F_cat = np.concatenate(blk_f, axis=-1).reshape(N_bt, blk_cols)
                        W_cat = np.concatenate(blk_w, axis=0)
                        F_g = torch.as_tensor(np.ascontiguousarray(F_cat), device=dev_t, dtype=torch.float32)
                        W_g = torch.as_tensor(np.ascontiguousarray(W_cat), device=dev_t, dtype=torch.float32)
                        site_t.add_((F_g @ W_g).reshape(B, Tq_b, d_site))
                        blk_f.clear()
                        blk_w.clear()
                        blk_cols = 0
                    blk_f.append(fv_i)
                    blk_w.append(W_i)
                    blk_cols += c_i
                if blk_f:
                    F_cat = (blk_f[0] if len(blk_f) == 1 else np.concatenate(blk_f, axis=-1)).reshape(N_bt, blk_cols)
                    W_cat = blk_w[0] if len(blk_w) == 1 else np.concatenate(blk_w, axis=0)
                    F_g = torch.as_tensor(np.ascontiguousarray(F_cat), device=dev_t, dtype=torch.float32)
                    W_g = torch.as_tensor(np.ascontiguousarray(W_cat), device=dev_t, dtype=torch.float32)
                    site_t.add_((F_g @ W_g).reshape(B, Tq_b, d_site))
                if cpu_acc is not None:
                    site_t.add_(torch.as_tensor(np.ascontiguousarray(cpu_acc), device=dev_t, dtype=torch.float32))
                inject_out[site_k] = site_t if dt_t == torch.float32 else site_t.to(dtype=dt_t)
            else:
                F_cat = (fv_list[0] if len(fv_list) == 1 else np.concatenate(fv_list, axis=-1)).reshape(N_bt, -1)
                W_cat = W_list[0] if len(W_list) == 1 else np.concatenate(W_list, axis=0)
                res_np = (F_cat @ W_cat).reshape(B, Tq_b, d_site)
                res_np += b_sum
                if cpu_acc is not None:
                    res_np += cpu_acc
                inject_out[site_k] = torch.as_tensor(res_np, device=dev_t, dtype=dt_t)
        elif cpu_acc is not None:
            inject_out[site_k] = torch.as_tensor(np.ascontiguousarray(cpu_acc), device=dev_t, dtype=dt_t)

    return inject_out, all_ok


def _unit_active_mask_from_dev_norm_torch(dev_n: torch.Tensor) -> torch.Tensor:
    """Return bool active mask `[B, T]` using `median + 2.0 * std` with branchless top-3% (min 16) fallback."""
    flat = dev_n.reshape(-1)
    n_tot = int(flat.numel())
    if n_tot == 0:
        return torch.zeros_like(dev_n, dtype=torch.bool)
    thr_n = flat.median() + 2.0 * flat.std(correction=0).clamp_min(1e-6)
    um = dev_n > thr_n
    k_fb = min(n_tot, max(16, int(0.03 * n_tot)))
    if k_fb <= 0:
        return um
    top_idx = torch.topk(flat, k_fb, sorted=False).indices
    um_flat = torch.zeros(n_tot, dtype=torch.bool, device=dev_n.device)
    um_flat.scatter_(0, top_idx, True)
    return torch.where(um.any(), um, um_flat.reshape(dev_n.shape))


def _unit_active_mask_from_dev_norm_np(dev_n: np.ndarray) -> np.ndarray:
    """Return bool active mask `[B, T]` using `median + 2.0 * std` with top-3% (min 16) fallback."""
    flat = dev_n.reshape(-1)
    n_tot = int(flat.size)
    if n_tot == 0:
        return np.zeros_like(dev_n, dtype=bool)
    thr_n = float(np.median(flat)) + 2.0 * max(float(np.std(flat)), 1e-6)
    um = dev_n > thr_n
    if bool(um.any()):
        return um
    k_fb = min(n_tot, max(16, int(0.03 * n_tot)))
    if k_fb <= 0:
        return um
    top_idx = np.argpartition(-flat, k_fb - 1)[:k_fb]
    um_flat = np.zeros(n_tot, dtype=bool)
    um_flat[top_idx] = True
    return um_flat.reshape(dev_n.shape)


def _stream_to_features(
    sv: shrdlu.StreamVal,
    lst: asm.Listing,
    *,
    max_one_hot: int = 64,
    expr: Any | None = None,
) -> tuple[np.ndarray, str, int | None]:
    """Convert a v4 `shrdlu.StreamVal` into a float64 feature matrix `[B, T, F]` for sidecar bridging."""
    arr = sv.data.detach().cpu().numpy().astype(np.float64)
    is_n = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
    if arr.ndim == 3:
        feats = arr
        if is_n is not None:
            feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
        return feats, "vec", int(arr.shape[-1])
    if sv.kind == "int" and sv.domain is not None and 2 <= sv.domain <= max_one_hot:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, sv.domain - 1)
        oh = np.eye(sv.domain, dtype=np.float64)[idx]
        if is_n is not None:
            oh = np.where(is_n[..., None], 0.0, oh)
            oh = np.concatenate([oh, is_n.astype(np.float64)[..., None]], axis=-1)
        return oh, "onehot", int(sv.domain)
    if expr is not None and arr.ndim == 2:
        cond_dom = _cond_int_domain(expr, max_domain=min(16, max_one_hot))
        if cond_dom is not None:
            idx = np.clip(np.rint(arr).astype(np.int64), 0, cond_dom - 1)
            oh = np.eye(cond_dom, dtype=np.float64)[idx]
            if is_n is not None:
                oh = np.where(is_n[..., None], 0.0, oh)
                oh = np.concatenate([oh, is_n.astype(np.float64)[..., None]], axis=-1)
            return oh, "onehot", int(cond_dom)
    if sv.kind == "int" and lst.vocab is not None and sv.domain is not None and sv.domain == lst.vocab:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, lst.vocab - 1)
        emb = lst.embed[idx].astype(np.float64)
        if is_n is not None:
            emb = np.where(is_n[..., None], 0.0, emb)
        return emb, "embed", int(lst.vocab)
    feats = arr[..., None]
    if is_n is not None:
        feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
    return feats, "scalar", sv.domain


def _isin_tensor(ids: torch.Tensor, vals: list[int]) -> torch.Tensor:
    """Return `[..., 1]` bool mask for `ids in vals` on `ids.device` (CPU/CUDA/MPS safe)."""
    if not vals:
        return torch.zeros((*ids.shape, 1), dtype=torch.bool, device=ids.device)
    if len(vals) == 1:
        return (ids == int(vals[0])).unsqueeze(-1)
    v_t = torch.tensor([int(v) for v in vals], dtype=ids.dtype, device=ids.device)
    return (ids.unsqueeze(-1) == v_t).any(dim=-1, keepdim=True)


def _draft_top1_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute `argmax(hid @ W_U.T)` in 256-token chunks on `W_U_dt.device` (zero `[B, T, V]` alloc)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    lead_shape = hid.shape[:-1]
    h_f = hid.detach()
    if h_f.device != dev or h_f.dtype != dt:
        h_f = h_f.to(device=dev, dtype=dt)
    h_f = h_f.reshape(-1, int(h_f.shape[-1]))
    n_tok = int(h_f.shape[0])
    out = torch.empty(n_tok, dtype=torch.long, device=dev)
    W_U_T = W_U_dt.T
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        out[s:e] = (h_f[s:e] @ W_U_T).argmax(dim=-1)
    return out.reshape(lead_shape)


def _draft_top1_and_margin_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(top1_ids, top1_val - top2_val)` in one `topk(2)` pass over 256-token chunks."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    lead_shape = hid.shape[:-1]
    h_f = hid.detach()
    if h_f.device != dev or h_f.dtype != dt:
        h_f = h_f.to(device=dev, dtype=dt)
    h_f = h_f.reshape(-1, int(h_f.shape[-1]))
    n_tok = int(h_f.shape[0])
    out_id = torch.empty(n_tok, dtype=torch.long, device=dev)
    out_mar = torch.zeros(n_tok, dtype=torch.float32, device=dev)
    W_U_T = W_U_dt.T
    k_top = min(2, int(W_U_dt.shape[0]))
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        lg_c = h_f[s:e] @ W_U_T
        if k_top >= 2:
            tv, ti = lg_c.topk(2, dim=-1, largest=True, sorted=True)
            out_id[s:e] = ti[:, 0]
            out_mar[s:e] = (tv[:, 0] - tv[:, 1]).float()
        else:
            out_id[s:e] = lg_c.argmax(dim=-1)
    return out_id.reshape(lead_shape), out_mar.reshape(lead_shape)


def _draft_stats_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(top1_ids, top1_val - top2_val, draft_entropy)` in ONE chunked `hid @ W_U.T` pass (0 extra matmuls).

    Matches the emitted zero-DOF shrdlu v4 `draft-entropy` AST identically:
    `(let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0))`
    i.e., `sum_v (1.0 / (1.0 + (lg_max - lg_v)^2)) - 1.0` in `[0, V - 1]`.
    """
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    lead_shape = hid.shape[:-1]
    h_f = hid.detach()
    if h_f.device != dev or h_f.dtype != dt:
        h_f = h_f.to(device=dev, dtype=dt)
    h_f = h_f.reshape(-1, int(h_f.shape[-1]))
    n_tok = int(h_f.shape[0])
    out_id = torch.empty(n_tok, dtype=torch.long, device=dev)
    out_mar = torch.zeros(n_tok, dtype=torch.float32, device=dev)
    out_ent = torch.zeros(n_tok, dtype=torch.float32, device=dev)
    W_U_T = W_U_dt.T
    k_top = min(2, int(W_U_dt.shape[0]))
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        lg_c = h_f[s:e] @ W_U_T
        lg_f = lg_c.float()
        if k_top >= 2:
            tv, ti = lg_f.topk(2, dim=-1, largest=True, sorted=True)
            out_id[s:e] = ti[:, 0]
            top1_val = tv[:, 0]
            out_mar[s:e] = top1_val - tv[:, 1]
        else:
            top1_val, ti0 = lg_f.max(dim=-1)
            out_id[s:e] = ti0
        d_lg = top1_val.unsqueeze(-1) - lg_f
        out_ent[s:e] = (1.0 / (1.0 + d_lg * d_lg)).sum(dim=-1) - 1.0
    return out_id.reshape(lead_shape), out_mar.reshape(lead_shape), out_ent.reshape(lead_shape)


def _margin_pred_mask(margin: torch.Tensor, pred: tuple[str, float]) -> torch.Tensor:
    """Return `[..., 1]` bool mask for `margin <op> tau` (`op` in `'>'`, `'>='`, `'<'`, `'<='`)."""
    op, tau = str(pred[0]), float(pred[1])
    if op == ">":
        m = margin > tau
    elif op == ">=":
        m = margin >= tau
    elif op == "<":
        m = margin < tau
    elif op == "<=":
        m = margin <= tau
    else:
        m = torch.zeros_like(margin, dtype=torch.bool)
    return m.unsqueeze(-1)


def _strict_past_has_match_torch(k_tok: torch.Tensor, q_tok: torch.Tensor) -> torch.Tensor:
    """Exact O(B * T log T) strict-past match `exists j < t : k_tok[b, j] == q_tok[b, t]` (zero `[B, T, T]` alloc)."""
    B_s, T_k = int(k_tok.shape[0]), int(k_tok.shape[1])
    T_q = int(q_tok.shape[1])
    if T_k == 0 or T_q == 0:
        return torch.zeros((B_s, T_q), dtype=torch.bool, device=q_tok.device)
    dev = q_tok.device
    k_i64 = k_tok.to(device=dev, dtype=torch.int64)
    q_i64 = q_tok.to(device=dev, dtype=torch.int64)
    k_sorted, order = torch.sort(k_i64, dim=1, stable=True)
    idx = torch.searchsorted(k_sorted, q_i64, right=False)
    in_bounds = idx < T_k
    idx_safe = idx.clamp(max=T_k - 1)
    matched_val = k_sorted.gather(1, idx_safe)
    first_pos = order.gather(1, idx_safe)
    pos_q = torch.arange(T_q, device=dev, dtype=torch.int64).unsqueeze(0)
    return in_bounds & (matched_val == q_i64) & (first_pos < pos_q)


def _apply_post_draft_hidden(
    draft_hidden: torch.Tensor,
    active_post_draft: list[Any],
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
    x_tok: torch.Tensor | None = None,
    W_E_dt: torch.Tensor | None = None,
    stack_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] | None = None,
    cache_key: Any = None,
) -> torch.Tensor:
    """Apply post-draft `r-refine`, `r-confidence`, & `copy-suppress` bridges onto post-norm `draft_hidden` `[B, Tq, d]`."""
    if not active_post_draft:
        return draft_hidden
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    h_base = draft_hidden.to(device=dev, dtype=dt)
    need_entropy = any(
        isinstance(it, _PostDraftEntry)
        and it.draft_margin_pred is not None
        and it.draft_stat_kind == "entropy"
        for it in active_post_draft
    )
    need_margin = any(
        isinstance(it, _PostDraftEntry)
        and it.draft_margin_pred is not None
        and it.draft_stat_kind != "entropy"
        for it in active_post_draft
    )
    if need_entropy:
        draft_top1, draft_margin, draft_entropy = _draft_stats_from_hidden(h_base, W_U_dt, chunk_size=chunk_size)
    elif need_margin:
        draft_top1, draft_margin = _draft_top1_and_margin_from_hidden(h_base, W_U_dt, chunk_size=chunk_size)
        draft_entropy = None
    else:
        draft_top1 = _draft_top1_from_hidden(h_base, W_U_dt, chunk_size=chunk_size)
        draft_margin = None
        draft_entropy = None
    delta_post: torch.Tensor | None = None
    B_h, Tq_h, d = int(h_base.shape[0]), int(h_base.shape[1]), int(h_base.shape[2])
    cs_has_past: torch.Tensor | None = None
    scalar_masks: list[torch.Tensor] = []
    scalar_brs: list[SiteBridge] = []
    for item in active_post_draft:
        if isinstance(item, _PostDraftEntry):
            d_trig = item.draft_trig
            br = item.bridge
            pred_mask = item.pred_mask
            is_cs = item.is_copy_suppress
            margin_pred = item.draft_margin_pred
            stat_kind = item.draft_stat_kind
        else:
            d_trig, br = item
            pred_mask = None
            is_cs = False
            margin_pred = None
            stat_kind = "margin"

        if is_cs and br.feat_kind == "tok_scalar" and br.proj is not None:
            if x_tok is None:
                continue
            if cs_has_past is None:
                xt = x_tok.to(device=dev, dtype=draft_top1.dtype)
                T_q = int(draft_top1.shape[1])
                T_k = int(xt.shape[1])
                if T_q == 1 and T_k > 1:
                    # readout == "last": strict past is j < T_k - 1
                    cs_has_past = (draft_top1 == xt[:, :-1]).any(dim=-1, keepdim=True)
                elif int(draft_top1.shape[0]) * T_q * T_k > 500_000:
                    cs_has_past = _strict_past_has_match_torch(xt, draft_top1)
                else:
                    eq = draft_top1.unsqueeze(-1) == xt.unsqueeze(-2)  # [B, T_q, T_k]
                    tril_past = torch.tril(
                        torch.ones((T_q, T_k), dtype=torch.bool, device=dev), diagonal=-1
                    )
                    cs_has_past = (eq & tril_past).any(dim=-1)  # [B, T_q]
            idx_u = draft_top1.clamp(0, int(W_U_dt.shape[0]) - 1)
            dp = torch.zeros_like(h_base)
            if br.proj.ndim == 1:
                a0 = float(br.proj[0]) if br.proj.size >= 1 else 0.0
                a1 = float(br.proj[1]) if br.proj.size >= 2 else 0.0
                if abs(a0) > 1e-12 and W_E_dt is not None and int(W_E_dt.shape[1]) == d:
                    idx_e = draft_top1.clamp(0, int(W_E_dt.shape[0]) - 1)
                    dp = dp + a0 * W_E_dt[idx_e].to(dtype=dt)
                if abs(a1) > 1e-12 and int(W_U_dt.shape[1]) == d:
                    dp = dp + a1 * W_U_dt[idx_u].to(dtype=dt)
            elif br.proj.ndim == 3 and br.proj.shape[0] == 2 and br.proj.shape[2] == d:
                M_E = torch.as_tensor(np.ascontiguousarray(br.proj[0], dtype=np.float32), device=dev, dtype=dt)
                M_U = torch.as_tensor(np.ascontiguousarray(br.proj[1], dtype=np.float32), device=dev, dtype=dt)
                if W_E_dt is not None and int(W_E_dt.shape[1]) == br.proj.shape[1]:
                    idx_e = draft_top1.clamp(0, int(W_E_dt.shape[0]) - 1)
                    dp = dp + W_E_dt[idx_e].to(dtype=dt) @ M_E
                if int(W_U_dt.shape[1]) == br.proj.shape[1]:
                    dp = dp + W_U_dt[idx_u].to(dtype=dt) @ M_U
            w_none_t = torch.as_tensor(
                np.ascontiguousarray(br.W[0] if br.W.shape[0] >= 1 else np.zeros(d, dtype=np.float32), dtype=np.float32),
                device=dev, dtype=dt,
            )
            b_t = torch.as_tensor(np.ascontiguousarray(br.b, dtype=np.float32), device=dev, dtype=dt)
            dp = torch.where(cs_has_past.unsqueeze(-1), dp, w_none_t) + b_t
            delta_post = dp if delta_post is None else (delta_post + dp)
            continue

        if br.W.shape[0] != 1 or br.W.shape[1] != d:
            continue
        if margin_pred is not None:
            stat_t = draft_entropy if stat_kind == "entropy" else draft_margin
            assert stat_t is not None
            m = _margin_pred_mask(stat_t, margin_pred).to(dtype=dt)
            if d_trig:
                m = m * _isin_tensor(draft_top1, d_trig).to(dtype=dt)
        else:
            m = _isin_tensor(draft_top1, d_trig).to(dtype=dt)  # [B, Tq, 1]
        if pred_mask is not None:
            pm = pred_mask.to(device=dev, dtype=dt)
            if pm.ndim == 2:
                pm = pm.unsqueeze(-1)
            if pm.shape[1] != m.shape[1] and m.shape[1] == 1:
                pm = pm[:, -1:]
            m = m * pm
        scalar_masks.append(m.squeeze(-1))
        scalar_brs.append(br)

    if scalar_masks:
        K_s = len(scalar_masks)
        M_cat = torch.stack(scalar_masks, dim=-1).reshape(B_h * Tq_h, K_s)
        stacked_wb: tuple[torch.Tensor, torch.Tensor] | None = None
        if stack_cache is not None and cache_key is not None:
            ent_wb = stack_cache.get(cache_key)
            if ent_wb is not None and ent_wb[0].shape == (K_s, d) and ent_wb[0].device == dev and ent_wb[0].dtype == dt:
                stacked_wb = ent_wb
        if stacked_wb is None:
            if K_s == 1:
                W_stack = torch.as_tensor(np.ascontiguousarray(scalar_brs[0].W, dtype=np.float32), device=dev, dtype=dt)
                b_sum = torch.as_tensor(np.ascontiguousarray(scalar_brs[0].b, dtype=np.float32), device=dev, dtype=dt)
            else:
                W_np = np.concatenate([br.W.astype(np.float32, copy=False) for br in scalar_brs], axis=0)
                b_np = np.sum([br.b.astype(np.float32, copy=False) for br in scalar_brs], axis=0, dtype=np.float32)
                W_stack = torch.as_tensor(np.ascontiguousarray(W_np, dtype=np.float32), device=dev, dtype=dt)
                b_sum = torch.as_tensor(np.ascontiguousarray(b_np, dtype=np.float32), device=dev, dtype=dt)
            if stack_cache is not None and cache_key is not None:
                if len(stack_cache) >= 32:
                    stack_cache.pop(next(iter(stack_cache)))
                stack_cache[cache_key] = (W_stack, b_sum)
        else:
            W_stack, b_sum = stacked_wb
        dp_s = (M_cat @ W_stack + b_sum).reshape(B_h, Tq_h, d)
        delta_post = dp_s if delta_post is None else (delta_post + dp_s)
    return h_base if delta_post is None else (h_base + delta_post)


def _project_hidden_to_logits(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    readout: str,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Project post-norm hidden `[B, Tq, d]` to `[B, Tq, V]` (or `[B, V]` for `readout == 'last'`)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    B = int(hid.shape[0])
    Tq = int(hid.shape[1])
    V = int(W_U_dt.shape[0])
    elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
    est_bytes = B * Tq * V * elem_bytes
    lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
    W_U_T = W_U_dt.T
    cs = max(1, int(chunk_size))
    if B <= cs and est_bytes <= 1_500_000_000:
        h_d = hid if (hid.device == dev and hid.dtype == dt) else hid.to(device=dev, dtype=dt)
        lg = h_d @ W_U_T
        if readout == "last":
            lg = lg[:, -1]
        return lg if lg.device == lg_dev else lg.to(lg_dev)
    parts: list[torch.Tensor] = []
    for s in range(0, B, cs):
        e = min(B, s + cs)
        hc = hid[s:e]
        if hc.device != dev or hc.dtype != dt:
            hc = hc.to(device=dev, dtype=dt)
        lg_c = (hc @ W_U_T).detach()
        if readout == "last":
            lg_c = lg_c[:, -1]
        parts.append(lg_c if lg_c.device == lg_dev else lg_c.to(lg_dev))
    return torch.cat(parts, dim=0)


def _build_site_metric_factors(
    lst: asm.Listing,
    rs_lenses: lens.RSLenses | None,
    layer: int,
    sublayer: str,
    *,
    W_U: np.ndarray | torch.Tensor | None = None,
    min_d: int = 33,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build cached eigendecomposition `(lam [d], Q [d, d])` of downstream importance metric `M_site`.

    Combines:
      1. R-lens readout pullback `R_l^T (W̄_U^T W̄_U) R_l` (reusing `rs_lenses.readout_gram_for`)
      2. Downstream live layer read rows (immediate next sublayer MLP/OV/QK reads)
      3. Downstream live Block AttnRes `router_q` outer products

    Returns `None` when `rs_lenses is None` or `lst.d < min_d` (default `33`, falling back to
    Euclidean OLS for `d <= 32`). Normalized to mean eigenvalue `1.0` with a `1e-3` floor.
    """
    d = int(lst.d)
    if rs_lenses is None or d < min_d or not (0 <= layer < lst.n_layers):
        return None
    if sublayer not in ("attn", "mlp"):
        return None
    W_U_eff = lst.reads if W_U is None else W_U
    gram = rs_lenses.readout_gram_for(W_U_eff)

    R = (rs_lenses.R_attn[layer] if sublayer == "attn" else rs_lenses.R_mlp[layer]).astype(np.float64)
    M_r = R.T @ gram.astype(np.float64) @ R
    M_r = 0.5 * (M_r + M_r.T)
    tr_r = float(np.trace(M_r)) / float(d)
    if tr_r > 1e-12:
        M_r = M_r / tr_r
    else:
        M_r = np.eye(d, dtype=np.float64)

    # Downstream live read rows from immediate next sublayer(s) (O(U * d^2) once per band!)
    M_down = np.zeros((d, d), dtype=np.float64)
    down_rows: list[np.ndarray] = []
    if sublayer == "attn":
        ly_cur = lst.layers[layer]
        if ly_cur.mlp.shape[0] > 0:
            m_live = ly_cur.mlp[:, 2].any(axis=-1)
            if m_live.any():
                down_rows.append(ly_cur.mlp[m_live, 0].astype(np.float64))
                down_rows.append(ly_cur.mlp[m_live, 1].astype(np.float64))
    if layer + 1 < lst.n_layers:
        ly_nxt = lst.layers[layer + 1]
        ov_live = ly_nxt.ov[:, :, 2].any(axis=-1)
        if ov_live.any():
            down_rows.append(ly_nxt.ov[ov_live, 0].astype(np.float64))
            down_rows.append(ly_nxt.ov[ov_live, 1].astype(np.float64))
            h_live = ov_live.any(axis=-1)
            if h_live.any():
                down_rows.append(ly_nxt.q[h_live].reshape(-1, d).astype(np.float64))
                down_rows.append(ly_nxt.k[h_live].reshape(-1, d).astype(np.float64))
    if down_rows:
        R_mat = np.concatenate(down_rows, axis=0)
        M_down = R_mat.T @ R_mat
        tr_d = float(np.trace(M_down)) / float(d)
        M_down = (M_down / tr_d) if tr_d > 1e-12 else np.zeros((d, d), dtype=np.float64)

    # Downstream live Block AttnRes `router_q` sensitivity
    M_rt = np.zeros((d, d), dtype=np.float64)
    if lst.routing_block_size > 0:
        rt_vecs: list[np.ndarray] = []
        if sublayer == "attn" and lst.layers[layer].mlp_router is not None:
            rq = lst.layers[layer].mlp_router[0].astype(np.float64)
            if float(np.linalg.norm(rq)) > 1e-8:
                rt_vecs.append(rq)
        for l2 in range(layer + 1, lst.n_layers):
            ly2 = lst.layers[l2]
            if ly2.attn_router is not None:
                rq = ly2.attn_router[0].astype(np.float64)
                if float(np.linalg.norm(rq)) > 1e-8:
                    rt_vecs.append(rq)
            if ly2.mlp_router is not None:
                rq = ly2.mlp_router[0].astype(np.float64)
                if float(np.linalg.norm(rq)) > 1e-8:
                    rt_vecs.append(rq)
        if lst.readout_router is not None:
            rq = lst.readout_router[0].astype(np.float64)
            if float(np.linalg.norm(rq)) > 1e-8:
                rt_vecs.append(rq)
        if rt_vecs:
            Q_rt = np.stack(rt_vecs, axis=0)
            M_rt = Q_rt.T @ Q_rt
            tr_rt = float(np.trace(M_rt)) / float(d)
            M_rt = (M_rt / tr_rt) if tr_rt > 1e-12 else np.zeros((d, d), dtype=np.float64)

    has_down = float(np.trace(M_down)) > 1e-12
    has_rt = float(np.trace(M_rt)) > 1e-12
    w_r = 0.60
    w_d = 0.25 if has_down else 0.0
    w_rt = 0.15 if has_rt else 0.0
    w_tot = w_r + w_d + w_rt
    M_site = (w_r * M_r + w_d * M_down + w_rt * M_rt) / w_tot
    M_site = 0.5 * (M_site + M_site.T)
    lam, Q = np.linalg.eigh(M_site)
    lam = np.maximum(lam, 0.0)
    mean_l = float(lam.mean())
    if mean_l <= 1e-12:
        return None
    lam = np.maximum(lam / mean_l, 1e-3)
    lam = lam / float(lam.mean())
    return lam.astype(np.float64), Q.astype(np.float64)


def _fit_bridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    ridge: float = 1e-4,
    *,
    site_metric: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `[F, d]` linear bridge + `[d]` bias strictly on train split `[:vs]`.

    When `site_metric=(lam, Q)` (eigendecomposition of downstream importance metric `M_site`) is
    given, solves the exact Sylvester equation `(Xc^T Xc) W M_site + ridge W = Xc^T Yc M_site`
    with unregularized intercept `b = y_bar - x_bar @ W` in `O(F^3 + F * d^2)`, focusing fit
    precision on readout-, downstream-read-, and router-sensitive directions while damping nullspace
    noise. Falls back to standard regularized Euclidean OLS when `site_metric is None`.
    """
    N, F_dim = X_tr.shape
    if site_metric is not None and Y_tr.shape[1] == site_metric[0].shape[0]:
        lam, Q = site_metric
        x_mu = X_tr.mean(axis=0, keepdims=True)
        y_mu = Y_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - x_mu
        Yc = Y_tr - y_mu
        S_xx = Xc.T @ Xc
        C_xy = Xc.T @ Yc  # [F, d]
        mu_x, U_x = np.linalg.eigh(0.5 * (S_xx + S_xx.T))
        mu_x = np.maximum(mu_x, 0.0)
        # Scale ridge gently with feature variance so nullspace modes (lam ~ 1e-3) are meaningfully damped
        eff_ridge = max(float(ridge), 1e-4 * max(1.0, float(mu_x.mean()) * 1e-2))
        C_uq = (U_x.T @ C_xy) @ Q  # [F, d]
        denom = mu_x[:, None] * lam[None, :] + eff_ridge
        W_uq = (lam[None, :] / denom) * C_uq
        W_fit = (U_x @ W_uq) @ Q.T
        b_fit = (y_mu - x_mu @ W_fit).reshape(-1)
        return W_fit.astype(np.float32), b_fit.astype(np.float32)

    Xa = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    W_aug = np.linalg.solve(G, Xa.T @ Y_tr)
    return W_aug[:-1].astype(np.float32), W_aug[-1].astype(np.float32)


def _precompute_lse(
    logits: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor | None:
    """Precompute `logsumexp [..., 1]` via `rslens.kl.precompute_lse`."""
    if logits.shape[-1] == 1:
        return None
    return rslens_kl.precompute_lse(logits, chunk_size=chunk_size)


def _scalar_r2(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | np.ndarray | None = None,
) -> float:
    """Compute exact held-out R^2 for scalar (`out == 1`) outputs via `rslens.kl.scalar_r2`."""
    m = None if pos_mask is None else torch.as_tensor(pos_mask, dtype=torch.bool)
    return rslens_kl.scalar_r2(base_logits, alt_logits, pos_mask=m)


def _kl_vec(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    *,
    base_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute per-token `kl_vec` preserving leading shape via `rslens.kl.kl_vec`."""
    lead_shape = base_logits.shape[:-1]
    kv = rslens_kl.kl_vec(base_logits, alt_logits, ref_lse=base_lse, pos_chunk=chunk_size)
    return kv.reshape(lead_shape)


def _kl_tail(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | np.ndarray | None = None,
    *,
    base_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Return `(mean_kl, tail_kl_99)` via `rslens.kl.kl_stats` (or `(1 - r2, 1 - r2)` for scalar)."""
    m = None if pos_mask is None else torch.as_tensor(pos_mask, dtype=torch.bool)
    if base_logits.shape[-1] == 1:
        r2 = rslens_kl.scalar_r2(base_logits, alt_logits, pos_mask=m)
        err = max(0.0, 1.0 - r2)
        return err, err
    return rslens_kl.kl_stats(
        base_logits, alt_logits, ref_lse=base_lse, pos_mask=m, pos_chunk=chunk_size,
    )


def _precompute_hidden_ref_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    lead_shape: tuple[int, ...] | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact positive-entropy `(H_ref, E_ref_w)` directly from post-norm `hid` via `rslens.kl`."""
    h_ref, expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(hid, W_U_dt, pos_chunk=chunk_size)
    if lead_shape is not None:
        h_ref = h_ref.reshape(lead_shape)
        expw = expw.reshape(*lead_shape, -1)
    return h_ref, expw


def _compute_cand_lse_hidden(
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor | None:
    """Compute reusable FP32 `logsumexp(alt_hidden @ W_U^T)` once via `rslens.kl.hidden_lse`, preserving `alt_hidden.shape[:-1]`."""
    lse = rslens_kl.hidden_lse(alt_hidden, W_U_dt, pos_chunk=chunk_size)
    return None if lse is None else lse.reshape(alt_hidden.shape[:-1])


def _kl_vec_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    cand_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute per-token `kl_vec` preserving `ref_ent.shape` directly from post-norm `alt_hidden` via `rslens.kl`."""
    if cand_lse is not None:
        kv = rslens_kl.kl_vec_hidden(
            alt_hidden, ref_ent, ref_expected_w, W_U_dt, cand_lse=cand_lse, pos_chunk=chunk_size,
        )
    else:
        kv = rslens_kl.kl_vec_hidden(alt_hidden, ref_ent, ref_expected_w, W_U_dt, pos_chunk=chunk_size)
    return kv.reshape(ref_ent.shape)


def _kl_tail_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    pos_mask: torch.Tensor | np.ndarray | None = None,
    *,
    cand_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Return `(mean_kl, tail_kl_99)` directly from post-norm `alt_hidden` via `rslens.kl.kl_stats_hidden`."""
    m = None if pos_mask is None else torch.as_tensor(pos_mask, dtype=torch.bool)
    if cand_lse is not None:
        return rslens_kl.kl_stats_hidden(
            alt_hidden, ref_ent, ref_expected_w, W_U_dt, pos_mask=m, cand_lse=cand_lse, pos_chunk=chunk_size,
        )
    return rslens_kl.kl_stats_hidden(
        alt_hidden, ref_ent, ref_expected_w, W_U_dt, pos_mask=m, pos_chunk=chunk_size,
    )


def _call_eval_bindings_env(*args: Any, **kwargs: Any) -> shrdlu.EvalResult:
    """Dispatch `_eval_bindings_env` via package namespace so monkeypatches on `peel._eval_bindings_env` apply."""
    pkg = sys.modules.get(__package__)
    fn = getattr(pkg, "_eval_bindings_env", None) if pkg is not None else None
    return (fn if fn is not None else _eval_bindings_env)(*args, **kwargs)
