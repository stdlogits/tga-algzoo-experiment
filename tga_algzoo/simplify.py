"""Mechanistic etaoin -> etaoin simplifier for bTGA, Hybrid, and bGDN (docs/shrdlu.md).

Converts a raw etaoin listing into a sparse, legible canonical listing using deterministic weight
and activation passes — no random search or gradient fine-tuning — while reporting the exact
fidelity cost of every pass via `asm.interpret`:

- Stage 0 (`canonicalize`): exact 0-loss gauge normalization (unit-scale balancing, sign alignment,
  bTGA `B_h`/gamma row normalization, bGDN read/conv balancing, dead-by-zero cleanup, and
  classification readout centering).
- Repeat until converged (bounded by `max_rounds`, always checking against the original logits):
  - Stage 1 (`relp`): single forward + RelP backward pass (`relp.py`) scoring every K, Q, B_h
    wire, bGDN alpha/beta control, OV unit, and MLP unit mechanistically.
  - Stage 2a (`coarse_drop`): RelP-ordered removal of unused `pos`, dead sublayers (plus adjacent
    cancelling sublayer pairs), uniform bTGA heads, and dead heads.
  - Stage 2b (`unit_drop`): per-sublayer RelP bisection (MLP, K, Q, individual `B_h` wires, OV).
  - Stage 3a (`snap_units`): snap always-closed OV/MLP/K/Q units to 0, key-constant bTGA K
    channels to 0 (exact softmax invariance), constant-open OV/MLP gates & constant bTGA Q
    queries to 1-term `one_slot`, and constant bGDN `alpha`/`beta` controls & near-lag-0 convs.
  - Stage 3b (`realign_subsets`): kurtosis-guarded SVD realignment of structurally constant-open
    (`one_slot`-snapped) bTGA OV subsets and constant-open MLP subsets.
  - Stage 3c (`merge_heads`): generalized TV-distance twin-head merging on bTGA layers (`A U B`
    with `A U C`: overlap folding, behavioral equivalence `Y_C ~= alpha * Y_B`, constant-open SVD
    merge, and free-slot migration).
  - Stage 3d (`merge_units`): activation-space functional merging of within-head bTGA OV pairs,
    separate K pairs and Q pairs (folding linear combinations into `B_h`), and within-layer MLP
    pairs.
  - Stage 4a (`reframe_slots`): RelP-weighted canonical re-framing and dead-slot elimination.
  - Stage 4b (`sparsify_compact`): relative weight sparsification (including `B_h` and bGDN convs)
    and exact contiguous unit/head compaction (permuting `B_h` rows/columns alongside Q/K).
- Stage 5 (`round`): clean decimal rounding (`sigfigs`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _triton = None
    _tl = None
    _HAS_TRITON = False

from . import asm, frame
from .asm import EPS, Layer, Listing, PreparedListing, Run, _causal_depthwise_conv, _is_eye_row, _site_order, interpret, prepare_listing
from .gdn_ops import (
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
from .inspect import excess_kurtosis, random_orthogonal
from .interp import PreparedLayer, _route_bank, br_state_with_delta
from .relp import HALF_RULE_BETA, relp_attribution
from .runtime import resolve_eval_device_dtype

DEFAULT_TAIL_KL_RATIO: float = 20.0


def resolve_tail_kl(max_kl: float | None, max_tail_kl: float | str | None) -> float | None:
    """Resolve `max_tail_kl` (`'auto'` -> `20.0 * max_kl`, `None` -> disabled, float -> exact)."""
    if max_tail_kl == "auto":
        return None if max_kl is None else float(DEFAULT_TAIL_KL_RATIO * max_kl)
    if max_tail_kl is None:
        return None
    return float(max_tail_kl)


if _HAS_TRITON:  # pragma: no cover (CUDA-only Triton kernel)

    @_triton.jit
    def _logsumexp_row_kernel(
        X_ptr,
        out_ptr,
        stride_m,
        V,
        BLOCK_V: _tl.constexpr,
    ):
        row = _tl.program_id(0).to(_tl.int64)
        row_ptr = X_ptr + row * stride_m
        m_i = _tl.full((), float("-inf"), _tl.float32)
        s_i = _tl.full((), 0.0, _tl.float32)
        offs_base = _tl.arange(0, BLOCK_V)
        for start in range(0, V, BLOCK_V):
            offs = start + offs_base
            mask = offs < V
            x = _tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(_tl.float32)
            m_blk = _tl.max(x, axis=0)
            m_new = _tl.maximum(m_i, m_blk)
            m_safe = _tl.where(m_new == -float("inf"), 0.0, m_new)
            s_i = s_i * _tl.exp(m_i - m_safe) + _tl.sum(_tl.where(mask, _tl.exp(x - m_safe), 0.0), axis=0)
            m_i = m_new
        _tl.store(out_ptr + row, m_i + _tl.log(s_i))


def _logsumexp_f32(lc: torch.Tensor) -> torch.Tensor:
    """Row-wise FP32 logsumexp reading BF16/FP16 directly on CUDA+Triton (avoiding `[M, V]` FP32 copy)."""
    if (
        _HAS_TRITON
        and lc.device.type == "cuda"
        and lc.dtype in (torch.bfloat16, torch.float16)
        and lc.ndim == 2
        and lc.is_contiguous()
    ):
        M_r, V = lc.shape
        out = torch.empty(M_r, dtype=torch.float32, device=lc.device)
        BLOCK_V = 4096 if V >= 4096 else max(128, int(_triton.next_power_of_2(V)))
        _logsumexp_row_kernel[(M_r,)](lc, out, lc.stride(0), V, BLOCK_V=BLOCK_V)
        return out
    return torch.logsumexp(lc.float(), dim=-1)


def _pl_missing_full(pl: PreparedLayer) -> bool:
    """Whether `pl` is missing any full-shape tensors needed by non-`logits_only` `interpret`."""
    if pl.mixer_alive:
        if pl.B is None or pl.Wo is None:
            return True
        if pl.mixer == "btga" and (pl.W_qg is None or pl.W_kv is None or pl.gamma is None):
            return True
        if pl.mixer == "bgdn" and (
            pl.W_all is None
            or pl.W_g is None
            or pl.qkv_conv is None
            or pl.A_log is None
            or pl.dt_bias_1d is None
        ):
            return True
    if pl.mlp_alive and (pl.W_mlp_gu is None or pl.W_mlp_d is None):
        return True
    return False


@dataclass
class Simplified:
    """Result of simplifying an etaoin listing, with per-stage fidelity accounting."""

    listing: Listing
    report: dict

    def text(
        self,
        x: torch.Tensor,
        *,
        dtype: torch.dtype | None = torch.float32,
        device: torch.device | str | None = None,
    ) -> str:
        """Commented etaoin source for the simplified listing."""
        return frame.slot_comments(self.listing, x, dtype=dtype, device=device) + asm.format_listing(self.listing)


def _resolve_device_dtype(
    lst: Listing,
    x: torch.Tensor,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> tuple[torch.device, torch.dtype]:
    return resolve_eval_device_dtype(
        device,
        dtype,
        fallback_device=x.device,
        work_size=x.numel() * lst.d,
    )


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


class _FastEval:
    """Device/dtype-aware suffix-caching evaluator for `simplify()`.

    Caches the reference logits/probabilities, the current accepted listing's `PreparedListing`
    (device-resident tensors) and `Run` (prefix residuals), so single-layer edits resume directly
    at `L{l} attn` / `L{l} mlp` and skip unchanged prefix layers and host->device copies.
    """

    def __init__(
        self,
        lst: Listing,
        x: torch.Tensor,
        *,
        max_kl: float | None,
        max_tail_kl: float | None,
        min_score: float | None,
        scalar: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.x = x.to(device) if x.device != device else x
        self.max_kl = max_kl
        self.max_tail_kl = max_tail_kl
        self.min_score = min_score
        self.scalar = scalar
        self.order = _site_order(lst.n_layers, lst.mlp_dim)
        self.sites = list(self.order)

        prep0 = prepare_listing(lst, device=device, dtype=dtype)
        run0 = interpret(lst, self.x, prepared=prep0, defer_units=False)
        self._chunked_kl = (not scalar) and (lst.out >= 4096)
        self._io_ref: tuple[Listing, PreparedListing] = (lst, prep0)
        self._ref_reads_arr: np.ndarray | None = None
        self._ref_W_U: torch.Tensor | None = None
        self.ref_expected_w: torch.Tensor | None = None
        if scalar:
            self.ref_logits = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_sd = float(self.ref_logits[..., 0].std().item())
            self.ref_p = None
            self.ref_ent = None
            self.k_tail = 1
        elif self._chunked_kl:
            # Large-vocab LM path (V >= 4096): precompute ref_ent [n_tok] and ref_expected_w = ref_p @ W_U [n_tok, d]
            # ONCE in 512-token chunks so subsequent trials only run return_hidden=True (zero [B, T, V] logits!).
            self.ref_logits = run0.logits.detach()
            self.ref_sd = 0.0
            rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
            n_pred = rf.shape[0]
            W_U_f32 = prep0.reads.float()
            self.ref_ent = torch.empty(n_pred, dtype=torch.float32, device=device)
            self.ref_expected_w = torch.empty((n_pred, lst.d), dtype=torch.float32, device=device)
            for s in range(0, n_pred, 512):
                e = min(n_pred, s + 512)
                rc = rf[s:e].float()
                lp = F.log_softmax(rc, dim=-1)
                p = lp.exp()
                self.ref_ent[s:e] = (p * lp).sum(dim=-1)
                self.ref_expected_w[s:e] = p @ W_U_f32
            self._ref_reads_arr = lst.reads
            self._ref_W_U = prep0.reads
            self.ref_p = None
            self.k_tail = max(1, math.ceil(0.01 * n_pred))
        else:
            self.ref_logits = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_sd = 0.0
            log_p = F.log_softmax(self.ref_logits, dim=-1)
            self.ref_p = log_p.exp()
            self.ref_ent = (self.ref_p * log_p).sum(dim=-1)
            n_pred = self.ref_ent.numel()
            self.k_tail = max(1, math.ceil(0.01 * n_pred))

        self.cur_lst: Listing = lst
        self.cur_prep: PreparedListing | None = prep0
        self.cur_run: Run | None = run0
        self.cur_resid_valid_upto: int = self.order["output"]
        self.cur_layer_valid_upto: int = self.order["output"]
        self.cur_logits: torch.Tensor | None = run0.logits
        self.cur_hidden: torch.Tensor | None = None
        self.cur_metrics: tuple[float | None, float | None, float | None] = (
            (1.0, None, None) if scalar else (None, 0.0, 0.0)
        )
        self._metrics_stale: bool = False
        self._last_metrics: tuple[float | None, float | None, float | None] = self.cur_metrics
        self._last_ok: tuple[
            Listing,
            torch.Tensor,
            bool,
            tuple[float | None, float | None, float | None],
            str | None,
            int | None,
            PreparedListing | None,
        ] | None = None
        self._br_bank_cache: tuple[
            tuple[int, ...],
            tuple[torch.Tensor, ...],
            list[torch.Tensor],
            tuple[torch.Tensor, torch.Tensor, int, int],
        ] | None = None

    def _sync_expected_w(self, reads_arr: np.ndarray, W_U_t: torch.Tensor) -> None:
        """Ensure `self.ref_expected_w` matches `W_U_t` (`reads_arr`) for exact hidden-state KL."""
        if not self._chunked_kl or reads_arr is self._ref_reads_arr:
            return
        rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
        n_pred = rf.shape[0]
        W_U_f32 = W_U_t.float()
        exp_w = torch.empty((n_pred, W_U_f32.shape[1]), dtype=torch.float32, device=self.device)
        for s in range(0, n_pred, 512):
            e = min(n_pred, s + 512)
            p = F.softmax(rf[s:e].float(), dim=-1)
            exp_w[s:e] = p @ W_U_f32
        self.ref_expected_w = exp_w
        self._ref_reads_arr = reads_arr
        self._ref_W_U = W_U_t

    def _chunked_kl_metrics(self, logits: torch.Tensor, chunk: int = 512) -> tuple[None, float, float]:
        rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
        lf = logits.reshape(-1, logits.shape[-1])
        n_tok = rf.shape[0]
        per_pred = torch.empty(n_tok, dtype=torch.float32, device=lf.device)
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            rc = rf[s:e].float()
            lc = lf[s:e].float()
            lp = F.log_softmax(rc, dim=-1)
            lq = F.log_softmax(lc, dim=-1)
            per_pred[s:e] = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
        mkl_t = per_pred.mean()
        tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
        mkl, tkl = (float(v) for v in torch.stack((mkl_t, tkl_t)).cpu().tolist())
        return None, mkl, tkl

    def _chunked_hidden_kl(
        self,
        hidden: torch.Tensor,
        W_U: torch.Tensor,
        *,
        reads_same: bool,
        chunk: int = 256,
        max_kl_sum: float | None = None,
    ) -> tuple[None, float, float]:
        """Exact chunked KL(p || q) from post-final-norm hidden state `[B, Tq, d]` in L2-friendly
        256-token chunks with optional fused BF16->FP32 Triton logsumexp and exact monotone
        early-abort when running KL sum already exceeds the budget."""
        hf = hidden.reshape(-1, hidden.shape[-1])
        n_tok = hf.shape[0]
        per_pred = torch.empty(n_tok, dtype=torch.float32, device=hf.device)
        W_U_T = W_U.T
        can_abort = (n_tok >= 4 * chunk) and (max_kl_sum is not None)
        check_points = {chunk, 3 * chunk} if can_abort else ()
        running_kl = torch.zeros((), dtype=torch.float32, device=hf.device) if can_abort else None

        if reads_same:
            assert self.ref_ent is not None and self.ref_expected_w is not None
            for s in range(0, n_tok, chunk):
                e = min(n_tok, s + chunk)
                hc = hf[s:e]
                lc = hc @ W_U_T
                lse = _logsumexp_f32(lc)
                dot = (self.ref_expected_w[s:e] * hc.float()).sum(dim=-1)
                pp = (self.ref_ent[s:e] + lse - dot).clamp_min(0.0)
                per_pred[s:e] = pp
                if can_abort:
                    assert running_kl is not None and max_kl_sum is not None
                    running_kl = running_kl + pp.sum()
                    if e in check_points:
                        rk = float(running_kl.item())
                        if rk > max_kl_sum:
                            return None, rk / float(n_tok), 0.0
        else:
            rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
            for s in range(0, n_tok, chunk):
                e = min(n_tok, s + chunk)
                hc = hf[s:e]
                lc = hc @ W_U_T
                lp = F.log_softmax(rf[s:e].float(), dim=-1)
                lq = F.log_softmax(lc.float(), dim=-1)
                pp = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
                per_pred[s:e] = pp
                if can_abort:
                    assert running_kl is not None and max_kl_sum is not None
                    running_kl = running_kl + pp.sum()
                    if e in check_points:
                        rk = float(running_kl.item())
                        if rk > max_kl_sum:
                            return None, rk / float(n_tok), 0.0
        mkl_t = per_pred.mean()
        tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
        mkl, tkl = (float(v) for v in torch.stack((mkl_t, tkl_t)).cpu().tolist())
        return None, mkl, tkl

    def metrics(self, logits: torch.Tensor) -> tuple[float | None, float | None, float | None]:
        if self._chunked_kl:
            return self._chunked_kl_metrics(logits)
        lg_f = logits.float() if logits.dtype == torch.bfloat16 else logits
        if self.scalar:
            if self.ref_sd <= 0:
                return 1.0, None, None
            rmse = float((lg_f[..., 0] - self.ref_logits[..., 0]).pow(2).mean().sqrt().item())
            return 1.0 - rmse / self.ref_sd, None, None
        per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
        mkl_t = per_pred.mean()
        tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
        if self.device.type != "cpu":
            mkl, tkl = torch.stack((mkl_t, tkl_t)).cpu().tolist()
            return None, float(mkl), float(tkl)
        return None, float(mkl_t.item()), float(tkl_t.item())

    def set_current(self, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
        if lst is self.cur_lst:
            return
        if self._last_ok is not None and self._last_ok[0] is lst:
            _, lg, is_hid, met, ok_site, ok_layer, ok_prep = self._last_ok
            eff_site = start_site if start_site is not None else ok_site
            self.cur_lst = lst
            if is_hid:
                self.cur_hidden = lg
                self.cur_logits = None
            else:
                self.cur_logits = lg
                self.cur_hidden = None
            self.cur_metrics = met
            self._metrics_stale = False
            self.cur_prep = ok_prep
            if ok_prep is not None:
                self._io_ref = (lst, ok_prep)
            if eff_site is not None and self.cur_run is not None:
                si = self.order[eff_site]
                self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
                self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
            else:
                self.cur_run = None
                self.cur_resid_valid_upto = -1
                self.cur_layer_valid_upto = -1
            self._last_ok = None
            return
        # Unchecked update (e.g. exact gauge canonicalization / compaction)
        self.cur_lst = lst
        self.cur_prep = None
        self._metrics_stale = True
        if start_site is not None and self.cur_run is not None:
            si = self.order[start_site]
            self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
            self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
        else:
            self.cur_run = None
            self.cur_resid_valid_upto = -1
            self.cur_layer_valid_upto = -1
        self.cur_logits = None
        self.cur_hidden = None

    def ensure_prep(self, lst: Listing, *, logits_only: bool = True) -> PreparedListing:
        if lst is self.cur_lst:
            if self.cur_prep is None:
                self.cur_prep = prepare_listing(
                    lst, device=self.device, dtype=self.dtype, logits_only=logits_only, reuse_io=self._io_ref
                )
                self._io_ref = (lst, self.cur_prep)
            elif not logits_only:
                missing = [i for i, pl in enumerate(self.cur_prep.layers) if _pl_missing_full(pl)]
                if missing:
                    self.cur_prep = self.cur_prep.with_layers(missing, lst, logits_only=False)
                    self._io_ref = (lst, self.cur_prep)
            if self._chunked_kl:
                self._sync_expected_w(lst.reads, self.cur_prep.reads)
            return self.cur_prep
        return prepare_listing(
            lst, device=self.device, dtype=self.dtype, logits_only=logits_only, reuse_io=self._io_ref
        )

    def ensure_run(self, lst: Listing, *, resid_site: str | None = None) -> Run:
        """Ensure `cur_run` is valid up to `resid_site` (or full run if `resid_site is None`)."""
        if lst is not self.cur_lst:
            self.set_current(lst)
        if resid_site is not None:
            need = self.order[resid_site]
            if self.cur_run is not None and self.cur_resid_valid_upto >= need:
                return self.cur_run
        elif self.cur_run is not None and self.cur_layer_valid_upto >= self.order["output"]:
            return self.cur_run

        prep = self.ensure_prep(lst, logits_only=False)
        ret_hid = self._chunked_kl
        if self.cur_run is not None and self.cur_resid_valid_upto > 0:
            resume_site = self.sites[self.cur_resid_valid_upto]
            run = interpret(
                lst,
                self.x,
                base=self.cur_run,
                start_site=resume_site,
                prepared=prep,
                defer_units=False,
                return_hidden=ret_hid,
            )
        else:
            run = interpret(lst, self.x, prepared=prep, defer_units=False, return_hidden=ret_hid)
        self.cur_run = run
        self.cur_resid_valid_upto = self.order["output"]
        self.cur_layer_valid_upto = self.order["output"]
        if ret_hid:
            self.cur_hidden = run.logits
            self.cur_logits = None
            if self._metrics_stale:
                self.cur_metrics = self._chunked_hidden_kl(
                    run.logits,
                    prep.reads,
                    reads_same=(lst.reads is self._ref_reads_arr),
                )
                self._metrics_stale = False
        else:
            self.cur_logits = run.logits
            self.cur_hidden = None
            if self._metrics_stale:
                self.cur_metrics = self.metrics(run.logits)
                self._metrics_stale = False
        return run

    def current_metrics(self, lst: Listing) -> tuple[float | None, float | None, float | None]:
        if lst is not self.cur_lst:
            self.set_current(lst)
        if self._chunked_kl:
            if self.cur_logits is None and self.cur_hidden is None:
                prep = self.ensure_prep(lst, logits_only=True)
                hid = interpret(lst, self.x, prepared=prep, logits_only=True, return_hidden=True).logits
                self.cur_hidden = hid
                self.cur_metrics = self._chunked_hidden_kl(
                    hid, prep.reads, reads_same=(lst.reads is self._ref_reads_arr)
                )
                self._metrics_stale = False
            elif self._metrics_stale:
                if self.cur_hidden is not None:
                    prep = self.ensure_prep(lst, logits_only=True)
                    self.cur_metrics = self._chunked_hidden_kl(
                        self.cur_hidden, prep.reads, reads_same=(lst.reads is self._ref_reads_arr)
                    )
                    self._metrics_stale = False
                elif self.cur_logits is not None:
                    self.cur_metrics = self._chunked_kl_metrics(self.cur_logits)
                    self._metrics_stale = False
            return self.cur_metrics
        if self.cur_logits is None:
            prep = self.ensure_prep(lst, logits_only=True)
            lg = interpret(lst, self.x, prepared=prep, logits_only=True).logits
            self.cur_logits = lg
            self.cur_metrics = self.metrics(lg)
            self._metrics_stale = False
        elif self._metrics_stale:
            self.cur_metrics = self.metrics(self.cur_logits)
            self._metrics_stale = False
        return self.cur_metrics

    def final_logit_diff(self, lst: Listing) -> tuple[float, float]:
        """Compute `(logit_mae, logit_max)` against `self.ref_logits`, chunked for large vocab."""
        if not self._chunked_kl:
            if self.cur_logits is None:
                self.current_metrics(lst)
            assert self.cur_logits is not None
            diff = (self.cur_logits - self.ref_logits).abs()
            return float(diff.mean().item()), float(diff.max().item())
        if self.cur_logits is not None:
            rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
            lf = self.cur_logits.reshape(-1, self.cur_logits.shape[-1])
            n_tok = rf.shape[0]
            sum_abs = torch.zeros((), dtype=torch.float64, device=lf.device)
            max_abs = torch.zeros((), dtype=torch.float32, device=lf.device)
            for s in range(0, n_tok, 512):
                e = min(n_tok, s + 512)
                d_c = (lf[s:e].float() - rf[s:e].float()).abs()
                sum_abs += d_c.sum(dtype=torch.float64)
                max_abs = torch.maximum(max_abs, d_c.amax())
            mae = float((sum_abs / float(rf.numel())).item())
            return mae, float(max_abs.item())
        if self.cur_hidden is None:
            self.current_metrics(lst)
        assert self.cur_hidden is not None
        prep = self.ensure_prep(lst, logits_only=True)
        hf = self.cur_hidden.reshape(-1, self.cur_hidden.shape[-1])
        rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
        W_U_T = prep.reads.T
        n_tok = hf.shape[0]
        sum_abs = torch.zeros((), dtype=torch.float64, device=hf.device)
        max_abs = torch.zeros((), dtype=torch.float32, device=hf.device)
        for s in range(0, n_tok, 512):
            e = min(n_tok, s + 512)
            d_c = ((hf[s:e] @ W_U_T).float() - rf[s:e].float()).abs()
            sum_abs += d_c.sum(dtype=torch.float64)
            max_abs = torch.maximum(max_abs, d_c.amax())
        mae = float((sum_abs / float(rf.numel())).item())
        return mae, float(max_abs.item())

    def _eval_hidden(
        self,
        hidden: torch.Tensor,
        W_U: torch.Tensor,
        cand: Listing | None,
        *,
        reads_same: bool,
        frac: float,
        start_site: str | None,
        edit_layer: int | None,
        prep_c: PreparedListing | None,
        max_step_kl: float | None = None,
    ) -> bool:
        cur_kl = self.cur_metrics[1]
        n_tok = hidden.numel() // hidden.shape[-1]
        kl_lim: float | None = None
        if self.max_kl is not None:
            kl_lim = self.max_kl * frac
        if max_step_kl is not None and cur_kl is not None:
            step_lim = cur_kl + max_step_kl
            kl_lim = step_lim if kl_lim is None else min(kl_lim, step_lim)
        max_kl_sum = None if kl_lim is None else (kl_lim * float(n_tok))

        _, mkl, tkl = self._chunked_hidden_kl(
            hidden,
            W_U,
            reads_same=reads_same,
            max_kl_sum=max_kl_sum,
        )
        self._last_metrics = (None, mkl, tkl)
        if self.max_kl is not None and mkl > self.max_kl * frac:
            return False
        if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
            return False
        if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
            return False
        if cand is not None:
            self._last_ok = (cand, hidden, True, (None, mkl, tkl), start_site, edit_layer, prep_c)
        return True

    def _eval_logits(
        self,
        lg: torch.Tensor,
        cand: Listing | None,
        *,
        frac: float,
        start_site: str | None,
        edit_layer: int | None,
        prep_c: PreparedListing | None,
        max_step_kl: float | None = None,
    ) -> bool:
        cur_kl = self.cur_metrics[1]
        if self._chunked_kl:
            _, mkl, tkl = self._chunked_kl_metrics(lg)
            self._last_metrics = (None, mkl, tkl)
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        lg_f = lg.float() if lg.dtype == torch.bfloat16 else lg
        if self.scalar:
            sc = (
                1.0
                if self.ref_sd <= 0
                else 1.0 - float((lg_f[..., 0] - self.ref_logits[..., 0]).pow(2).mean().sqrt().item()) / self.ref_sd
            )
            self._last_metrics = (sc, None, None)
            if self.min_score is not None and sc < 1.0 - (1.0 - self.min_score) * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (sc, None, None), start_site, edit_layer, prep_c)
            return True

        if self.device.type != "cpu":
            # Batch both scalar readouts into a single GPU->CPU synchronization.
            per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
            mkl_t = per_pred.mean()
            tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
            mkl, tkl = (float(v) for v in torch.stack((mkl_t, tkl_t)).cpu().tolist())
            self._last_metrics = (None, mkl, tkl)
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
        mkl = float(per_pred.mean().item())
        if self.max_kl is not None and mkl > self.max_kl * frac:
            return False
        if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
            return False
        tkl = float(per_pred.topk(self.k_tail, sorted=False).values.mean().item())
        if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
            return False

        self._last_metrics = (None, mkl, tkl)
        if cand is not None:
            self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
        return True

    def check(
        self,
        cand: Listing,
        *,
        frac: float = 1.0,
        start_site: str | None = None,
        edit_layer: int | None = None,
        edit_layers: Mapping[int, str] | Iterable[int] | None = None,
        max_step_kl: float | None = None,
    ) -> bool:
        prep_c: PreparedListing | None = None
        part = (
            "mlp"
            if (edit_layer is not None and start_site == f"L{edit_layer} mlp")
            else ("attn" if (edit_layer is not None and start_site == f"L{edit_layer} attn") else "both")
        )
        can_resume = (
            start_site is not None
            and self.cur_run is not None
            and cand.d == self.cur_lst.d
            and self.cur_resid_valid_upto >= self.order[start_site]
        )
        if edit_layers is not None and cand.d == self.cur_lst.d:
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = base_prep.with_layers(edit_layers, cand, logits_only=True)
        elif edit_layer is not None and cand.d == self.cur_lst.d:
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = base_prep.with_layer(edit_layer, cand.layers[edit_layer], cand, part=part, logits_only=True)
        elif self._chunked_kl:
            prep_c = prepare_listing(
                cand,
                device=self.device,
                dtype=self.dtype,
                logits_only=True,
                reuse_io=self._io_ref if cand.d == self._io_ref[0].d else None,
            )

        if can_resume:
            res = interpret(
                cand,
                self.x,
                base=self.cur_run,
                start_site=start_site,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                dtype=self.dtype,
                device=self.device,
            ).logits
        elif prep_c is not None:
            res = interpret(
                cand, self.x, logits_only=True, return_hidden=self._chunked_kl, prepared=prep_c
            ).logits
        else:
            res = interpret(
                cand, self.x, dtype=self.dtype, device=self.device, logits_only=True, return_hidden=self._chunked_kl
            ).logits

        if self._chunked_kl:
            reads_same = cand.reads is self._ref_reads_arr
            if reads_same and self._ref_W_U is not None:
                W_U_t = self._ref_W_U
            elif prep_c is not None:
                W_U_t = prep_c.reads
            else:
                W_U_t = torch.as_tensor(np.ascontiguousarray(cand.reads), dtype=self.dtype, device=self.device)
            return self._eval_hidden(
                res,
                W_U_t,
                cand,
                reads_same=reads_same,
                frac=frac,
                start_site=start_site,
                edit_layer=edit_layer,
                prep_c=prep_c,
                max_step_kl=max_step_kl,
            )

        return self._eval_logits(
            res, cand, frac=frac, start_site=start_site, edit_layer=edit_layer, prep_c=prep_c,
            max_step_kl=max_step_kl,
        )

    def check_from_resid(
        self,
        r_start: torch.Tensor,
        next_site: str,
        *,
        frac: float = 1.0,
        max_step_kl: float | None = None,
    ) -> tuple[bool, torch.Tensor]:
        """Evaluate fidelity from an already-computed post-sublayer residual `r_start` at `next_site`
        with zero weight re-uploads (downstream layers use `cur_prep`). Returns `(passed, logits_or_hidden)`."""
        prep = self.ensure_prep(self.cur_lst, logits_only=True)
        res = interpret(
            self.cur_lst,
            self.x,
            r_init=r_start,
            start_site=next_site,
            logits_only=True,
            return_hidden=self._chunked_kl,
            prepared=prep,
        ).logits
        if self._chunked_kl:
            ok = self._eval_hidden(
                res,
                prep.reads,
                None,
                reads_same=(self.cur_lst.reads is self._ref_reads_arr),
                frac=frac,
                start_site=None,
                edit_layer=None,
                prep_c=None,
                max_step_kl=max_step_kl,
            )
            return ok, res
        ok = self._eval_logits(
            res, None, frac=frac, start_site=None, edit_layer=None, prep_c=None,
            max_step_kl=max_step_kl,
        )
        return ok, res

    def check_from_br(
        self,
        br_state: tuple[list[torch.Tensor], torch.Tensor | None],
        next_site: str,
        *,
        frac: float = 1.0,
        max_step_kl: float | None = None,
    ) -> tuple[bool, torch.Tensor]:
        """Evaluate fidelity from an already-computed block-routing state `(banks, cell_partial)` at
        `next_site` with zero weight re-uploads (downstream layers use `cur_prep`)."""
        prep = self.ensure_prep(self.cur_lst, logits_only=True)
        banks, partial = br_state
        bank_cache: tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, int, int]] | None = None
        if (
            banks
            and all(b.device == self.device and b.dtype == self.dtype for b in banks)
            and all(b.shape[1] == banks[0].shape[1] for b in banks)
        ):
            key = tuple(id(b) for b in banks)
            cached = self._br_bank_cache
            if cached is not None and cached[0] == key:
                bank_cache = (cached[2], cached[3])
            else:
                acc_dt = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
                normed = []
                for b_t in banks:
                    s_acc = b_t if b_t.dtype == acc_dt else b_t.to(acc_dt)
                    s_inv = torch.rsqrt(s_acc.square().mean(dim=-1) + EPS)
                    normed.append(s_acc * s_inv.unsqueeze(-1))
                vals_btnd = torch.stack(banks, dim=-2)
                B_b, T_b, N_b, d_b = vals_btnd.shape
                norm_btnd = torch.stack(normed, dim=-2)
                stacked = (
                    vals_btnd.reshape(B_b * T_b, N_b, d_b),
                    norm_btnd.reshape(B_b * T_b, N_b, d_b),
                    B_b,
                    T_b,
                )
                self._br_bank_cache = (key, tuple(banks), normed, stacked)
                bank_cache = (normed, stacked)
        res = interpret(
            self.cur_lst,
            self.x,
            br_init=(banks, partial),
            br_bank_cache=bank_cache,
            start_site=next_site,
            logits_only=True,
            return_hidden=self._chunked_kl,
            prepared=prep,
        ).logits
        if self._chunked_kl:
            ok = self._eval_hidden(
                res,
                prep.reads,
                None,
                reads_same=(self.cur_lst.reads is self._ref_reads_arr),
                frac=frac,
                start_site=None,
                edit_layer=None,
                prep_c=None,
                max_step_kl=max_step_kl,
            )
            return ok, res
        ok = self._eval_logits(
            res, None, frac=frac, start_site=None, edit_layer=None, prep_c=None,
            max_step_kl=max_step_kl,
        )
        return ok, res

    def check_with_slot_mask(
        self,
        cand_base: Listing,
        prep_base: PreparedListing,
        slot_mask: torch.Tensor,
        *,
        frac: float = 1.0,
    ) -> bool:
        """Evaluate dead-slot pruning by masking the residual stream on-device with zero weight copies."""
        res = interpret(
            cand_base,
            self.x,
            logits_only=True,
            return_hidden=self._chunked_kl,
            prepared=prep_base,
            slot_mask=slot_mask,
        ).logits
        if self._chunked_kl:
            return self._eval_hidden(
                res,
                prep_base.reads,
                None,
                reads_same=(cand_base.reads is self._ref_reads_arr),
                frac=frac,
                start_site=None,
                edit_layer=None,
                prep_c=None,
            )
        return self._eval_logits(
            res, None, frac=frac, start_site=None, edit_layer=None, prep_c=None
        )

    def bind(
        self,
        frac: float,
        *,
        max_step_kl: float | None = None,
    ) -> _BoundOk:
        return _BoundOk(self, frac, max_step_kl=max_step_kl)


class _BoundOk:
    """Callable `ok_fn(cand)` bound to a `_FastEval` + budget fraction, also exposing suffix checks."""

    def __init__(
        self,
        ev: _FastEval,
        frac: float,
        *,
        max_step_kl: float | None = None,
    ) -> None:
        self.ev = ev
        self.frac = frac
        self.max_step_kl = max_step_kl

    def __call__(self, cand: Listing) -> bool:
        return self.ev.check(cand, frac=self.frac, max_step_kl=self.max_step_kl)

    def at(
        self,
        cand: Listing,
        start_site: str | None = None,
        edit_layer: int | None = None,
        edit_layers: Mapping[int, str] | Iterable[int] | None = None,
    ) -> bool:
        return self.ev.check(
            cand, frac=self.frac, start_site=start_site, edit_layer=edit_layer, edit_layers=edit_layers,
            max_step_kl=self.max_step_kl,
        )

    def accept(self, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
        self.ev.set_current(lst, start_site=start_site, edit_layer=edit_layer)


def _ok(
    ok_fn,
    cand: Listing,
    *,
    start_site: str | None = None,
    edit_layer: int | None = None,
    edit_layers: Mapping[int, str] | Iterable[int] | None = None,
) -> bool:
    if isinstance(ok_fn, _BoundOk):
        return ok_fn.at(cand, start_site=start_site, edit_layer=edit_layer, edit_layers=edit_layers)
    return bool(ok_fn(cand))


def _accept(ok_fn, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
    if isinstance(ok_fn, _BoundOk):
        ok_fn.accept(lst, start_site=start_site, edit_layer=edit_layer)


def _get_run(ok_fn, lst: Listing, x: torch.Tensor, *, resid_site: str | None = None) -> Run:
    if isinstance(ok_fn, _BoundOk):
        return ok_fn.ev.ensure_run(lst, resid_site=resid_site)
    return interpret(lst, x)


def _to_like(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=ref.dtype, device=ref.device)


# --- Low-level unit / layer helpers --------------------------------------------------------------

def _eye_row(D: int, c: int) -> np.ndarray:
    e = np.zeros(D, dtype=np.float32)
    e[c] = 1.0
    return e


def _zero_q_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.q.shape[1]
    ly.q[h, c] = 0.0
    ly.B[h, c] = _eye_row(D, c)
    if ly.mixer == "btga":
        ly.gamma[h, c] = 1.0
    else:
        ly.q_conv[h, c] = 0.0


def _zero_k_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.k.shape[1]
    ly.k[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.k_conv[h, c] = 0.0
    for i in range(D):
        if ly.q[h, i].any():
            ly.B[h, i, c] = 0.0


def _zero_ov_unit(ly: Layer, h: int, c: int) -> None:
    ly.ov[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.v_conv[h, c] = 0.0


def _zero_head(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.B[h] = np.eye(D, dtype=np.float32)
    ly.ov[h] = 0.0
    if ly.mixer == "btga":
        ly.gamma[h] = 1.0
    else:
        ly.q_conv[h] = 0.0
        ly.k_conv[h] = 0.0
        ly.v_conv[h] = 0.0
        ly.a_read[h] = 0.0
        ly.b_read[h] = 0.0
        ly.A_log[h] = 0.0
        ly.dt_bias[h] = 0.0


def _zero_mixer(ly: Layer) -> None:
    for h in range(ly.q.shape[0]):
        _zero_head(ly, h)


def _zero_btga_qk(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.gamma[h] = 1.0
    ly.B[h] = np.eye(D, dtype=np.float32)


def _head_alive(ly: Layer, h: int) -> bool:
    return bool(ly.ov[h, :, 2].any())


def _mixer_alive(ly: Layer) -> bool:
    return bool(ly.ov[:, :, 2].any())


def _cleanup_dead_kq(ly: Layer, h: int) -> None:
    """Clean up dead Q/K units and dead B_h wires inside head `h` (0-loss)."""
    D = ly.q.shape[1]
    eye = np.eye(D, dtype=np.float32)

    q_any = ly.q[h].any(axis=-1)
    b_row_any = ly.B[h].any(axis=-1)
    if ly.mixer == "btga":
        dead_q = (~q_any) | (~b_row_any) | (ly.gamma[h] == 0.0)
    else:
        dead_q = (~q_any) | (~b_row_any) | (~ly.q_conv[h].any(axis=-1))
    if dead_q.any():
        ly.q[h, dead_q] = 0.0
        ly.B[h, dead_q] = eye[dead_q]
        if ly.mixer == "btga":
            ly.gamma[h, dead_q] = 1.0
        else:
            ly.q_conv[h, dead_q] = 0.0
        q_any = q_any & (~dead_q)

    k_any = ly.k[h].any(axis=-1)
    if ly.mixer == "btga":
        dead_k = ~k_any
    else:
        dead_k = (~k_any) | (~ly.k_conv[h].any(axis=-1))
    if dead_k.any():
        ly.k[h, dead_k] = 0.0
        if ly.mixer == "bgdn":
            ly.k_conv[h, dead_k] = 0.0
        if q_any.any():
            ly.B[h][np.ix_(q_any, dead_k)] = 0.0
        k_any = k_any & (~dead_k)

    # Second pass: Q rows that lost all live K targets become dead
    dead_q2 = q_any & (~ly.B[h].any(axis=-1))
    if dead_q2.any():
        ly.q[h, dead_q2] = 0.0
        ly.B[h, dead_q2] = eye[dead_q2]
        if ly.mixer == "btga":
            ly.gamma[h, dead_q2] = 1.0
        else:
            ly.q_conv[h, dead_q2] = 0.0
        q_any = q_any & (~dead_q2)

    # On bTGA, K channels with zero column across all live Q rows never enter scores
    if ly.mixer == "btga" and k_any.any():
        if not q_any.any():
            ly.k[h, k_any] = 0.0
        else:
            dead_k2 = k_any & (~ly.B[h, q_any].any(axis=0))
            if dead_k2.any():
                ly.k[h, dead_k2] = 0.0


def listing_stats(
    lst: Listing,
    *,
    _io_cache: dict[int, tuple[np.ndarray, int, np.ndarray]] | None = None,
) -> dict[str, int]:
    """Structural size of a listing: active K/Q/OV/MLP units, active B_h wires, heads, layers,
    residual slots, and nonzero parameters."""
    M = lst.mlp_dim
    n_k = n_q = n_ov = n_mlp = n_b = n_heads = n_layers = nnz = 0
    used = np.zeros(lst.d, dtype=bool)

    def _track(arr: np.ndarray | None, *, cacheable: bool = False) -> None:
        nonlocal nnz
        if arr is None:
            return
        if cacheable and _io_cache is not None and arr.size >= 65536:
            key = id(arr)
            hit = _io_cache.get(key)
            if hit is not None and hit[0] is arr:
                nnz += hit[1]
                used[:] |= hit[2]
                return
            arr_nnz = int(np.count_nonzero(arr))
            arr_used = (arr != 0).any(axis=tuple(range(arr.ndim - 1)))
            _io_cache[key] = (arr, arr_nnz, arr_used)
            nnz += arr_nnz
            used[:] |= arr_used
            return
        nnz += int(np.count_nonzero(arr))
        used[:] |= (arr != 0).any(axis=tuple(range(arr.ndim - 1)))

    _track(lst.embed, cacheable=True)
    if lst.pos_embed:
        _track(lst.pos)
    if lst.val_bias is not None:
        _track(lst.val_bias)
    _track(lst.reads, cacheable=True)
    if lst.readout_router is not None:
        _track(lst.readout_router[0])
        nnz += int(np.count_nonzero(lst.readout_router[1]))

    for ly in lst.layers:
        lD = ly.head_dim
        eye_D = np.eye(lD, dtype=np.float32)
        if ly.attn_router is not None:
            _track(ly.attn_router[0])
            nnz += int(np.count_nonzero(ly.attn_router[1]))
        if ly.mlp_router is not None:
            _track(ly.mlp_router[0])
            nnz += int(np.count_nonzero(ly.mlp_router[1]))
        _track(ly.q)
        _track(ly.k)
        _track(ly.ov)
        if M > 0:
            _track(ly.mlp)
        if ly.mixer == "bgdn":
            _track(ly.a_read)
            _track(ly.b_read)
            nnz += int(np.count_nonzero(ly.q_conv))
            nnz += int(np.count_nonzero(ly.k_conv))
            nnz += int(np.count_nonzero(ly.v_conv))

        q_any = ly.q.any(axis=-1)           # [H, D]
        k_any = ly.k.any(axis=-1)           # [H, D]
        ov_any = ly.ov.any(axis=(-2, -1))   # [H, D]
        row_eye = (ly.B == eye_D[None, :, :]).all(axis=-1)  # [H, D]
        if (~row_eye).any():
            nnz += int(np.count_nonzero(ly.B[~row_eye]))

        if ly.mixer == "btga":
            head_live = ov_any.any(axis=-1)
            k_live = k_any
            q_live = q_any | (~row_eye) | (ly.gamma != 1.0)
            ov_live = ov_any
        else:
            vc_any = ly.v_conv.any(axis=-1)
            kc_any = ly.k_conv.any(axis=-1)
            qc_any = ly.q_conv.any(axis=-1)
            ov_live = ov_any | vc_any
            head_live = ov_live.any(axis=-1)
            k_live = k_any | kc_any
            q_live = q_any | (~row_eye) | qc_any

        n_heads += int(head_live.sum())
        n_k += int(k_live.sum())
        n_q += int(q_live.sum())
        n_ov += int(ov_live.sum())
        n_b += int(np.count_nonzero(ly.B & (q_any[:, :, None] & k_any[:, None, :]) if ly.B.dtype == bool else (ly.B != 0.0) & q_any[:, :, None] & k_any[:, None, :]))

        mlp_live = ly.mlp.any(axis=(-2, -1)) if M > 0 else np.zeros(0, dtype=bool)
        n_mlp_l = int(mlp_live.sum())
        n_mlp += n_mlp_l
        if bool(head_live.any()) or n_mlp_l > 0:
            n_layers += 1

    return {
        "units": n_k + n_q + n_ov + n_mlp,
        "k": n_k,
        "q": n_q,
        "ov": n_ov,
        "mlp": n_mlp,
        "b_nnz": n_b,
        "heads": n_heads,
        "layers": n_layers,
        "slots": int(used.sum()),
        "nnz": nnz,
    }


def scalar_score(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> float:
    """Scalar regression fidelity against reference outputs: `1 - RMSE/sd`."""
    sd = float(ref_logits[..., 0].float().std().item())
    if sd <= 0:
        return 1.0
    rmse = float((new_logits[..., 0].float() - ref_logits[..., 0].float()).pow(2).mean().sqrt().item())
    return 1.0 - rmse / sd


def kl_divergence(ref_logits: torch.Tensor, new_logits: torch.Tensor, *, chunk: int = 512) -> tuple[float, float]:
    """Mean and worst-1% mean (`CVaR_99`) per-prediction `KL(p_ref || p_new)` in nats."""
    V = ref_logits.shape[-1]
    if V >= 4096:
        rf = ref_logits.reshape(-1, V)
        nf = new_logits.reshape(-1, V)
        n_tok = rf.shape[0]
        per_pred = torch.empty(n_tok, dtype=torch.float32, device=nf.device)
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            lp = F.log_softmax(rf[s:e].float(), dim=-1)
            lq = F.log_softmax(nf[s:e].float(), dim=-1)
            per_pred[s:e] = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
    else:
        log_p = F.log_softmax(ref_logits.float(), dim=-1)
        log_q = F.log_softmax(new_logits.float(), dim=-1)
        per_pred = (log_p.exp() * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).reshape(-1)
    mean_kl = float(per_pred.mean().item())
    k = max(1, math.ceil(0.01 * len(per_pred)))
    tail_kl = float(per_pred.topk(k, sorted=False).values.mean().item())
    return mean_kl, tail_kl


def _diagonalize_B_head(ly: Layer, h: int) -> None:
    """Exact 0-KL gauge symmetry: permute K channels (and `k_conv` on bGDN) alongside columns of
    `B_h` so the maximum-weight 1-to-1 Q-K matching sits on the diagonal `(i, i)`."""
    D = ly.head_dim
    if D <= 1:
        return
    q_live = np.flatnonzero(ly.q[h].any(axis=-1))
    k_live = np.flatnonzero(ly.k[h].any(axis=-1))
    if len(q_live) == 0 or len(k_live) == 0:
        return
    B_sub = np.abs(ly.B[h][np.ix_(q_live, k_live)].astype(np.float64))
    if not B_sub.any():
        return
    from scipy.optimize import linear_sum_assignment

    r_ind, c_ind = linear_sum_assignment(-B_sub)
    # Build permutation `perm` of length D where new K slot `dst` gets old K slot `perm[dst]`.
    perm = [-1] * D
    used_old: set[int] = set()
    # Assign matched pairs with nonzero weight first so `q_i` lines up with `k_i`.
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        if B_sub[ri, ci] > 0.0:
            dst = int(q_live[ri])
            src = int(k_live[ci])
            perm[dst] = src
            used_old.add(src)
    # Fill remaining slots in order (preferring unused live K first, then dead K).
    rem_old = [int(k) for k in k_live if int(k) not in used_old] + [
        k for k in range(D) if k not in used_old and not ly.k[h, k].any()
    ]
    it = iter(rem_old)
    for dst in range(D):
        if perm[dst] == -1:
            perm[dst] = next(it)
    if perm == list(range(D)):
        return
    p = np.array(perm, dtype=np.int64)
    ly.k[h] = ly.k[h, p].copy()
    if ly.mixer == "bgdn":
        ly.k_conv[h] = ly.k_conv[h, p].copy()
    ly.B[h] = ly.B[h][:, p].copy()


def _zero_router(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if rt is None:
        return None
    return (np.zeros_like(rt[0]), np.zeros_like(rt[1]))


def _center_router(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if rt is None:
        return None
    q_r, b_r = rt
    if b_r.any():
        b64 = b_r.astype(np.float64)
        b_c = (b64 - b64.mean()).astype(np.float32)
        if np.max(np.abs(b_c)) < 1e-6:
            b_c = np.zeros_like(b_c)
        return (q_r, b_c)
    return rt


def canonicalize_gauge(lst: Listing, *, center_reads: bool = True, _copy_io: bool = True) -> Listing:
    """Exact 0-loss gauge normalization:
    - bTGA: `||v||=1` (OV), positive dominant write sign, unit-norm active `B_h` rows absorbed
      into `gamma` (with positive dominant `B` entry), dead-by-zero cleanup.
    - bGDN: positive-scale balancing `||q_read||=1`, `||k_read||=1`, `||v_read||=1` folded into
      `q_conv`/`k_conv`/`v_conv` (never flipping signs across SiLU), dead-by-zero cleanup without
      disturbing `RMSNorm_D(out_raw)` on live heads.
    - MLP: `||up||=1`, positive dominant write sign.
    - Readout: mean-centered rows for classification (`out > 1`).
    """
    out = lst.copy(copy_io=_copy_io)
    M = out.mlp_dim

    for ly in out.layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        for h in range(H):
            if not _head_alive(ly, h):
                _zero_head(ly, h)
                continue

            _cleanup_dead_kq(ly, h)

            if ly.mixer == "btga":
                q_live = ly.q[h].any(axis=-1)
                if q_live.any():
                    B64 = ly.B[h, q_live].astype(np.float64)
                    nb = np.linalg.norm(B64, axis=-1)
                    nz = nb > 0.0
                    if nz.any():
                        q_idx = np.flatnonzero(q_live)[nz]
                        rows = B64[nz]
                        nb_nz = nb[nz]
                        dom = np.argmax(np.abs(rows), axis=-1)
                        sgn = np.where(rows[np.arange(len(q_idx)), dom] >= 0.0, 1.0, -1.0)
                        b_new = ((rows / nb_nz[:, None]) * sgn[:, None]).astype(np.float32)
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_new, axis=-1) == 1) & np.all(
                            np.isclose(b_new, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            b_new[is_one_e] = e_rows[is_one_e]
                        ly.B[h, q_idx] = b_new
                        ly.gamma[h, q_idx] = (ly.gamma[h, q_idx].astype(np.float64) * nb_nz * sgn).astype(np.float32)

                v_h = ly.ov[h, :, 1]
                w_h = ly.ov[h, :, 2]
                nv = np.linalg.norm(v_h.astype(np.float64), axis=-1)
                nw = np.linalg.norm(w_h.astype(np.float64), axis=-1)
                dead_ov = (nv == 0.0) | (nw == 0.0)
                if dead_ov.any():
                    ly.ov[h, dead_ov] = 0.0
                live_ov = ~dead_ov
                if live_ov.any():
                    wl = w_h[live_ov]
                    dom = np.argmax(np.abs(wl), axis=-1)
                    sgn = np.where(wl[np.arange(len(wl)), dom] >= 0.0, 1.0, -1.0)
                    nvl = nv[live_ov]
                    ly.ov[h, live_ov, 1] = ((v_h[live_ov].astype(np.float64) / nvl[:, None]) * sgn[:, None]).astype(np.float32)
                    ly.ov[h, live_ov, 2] = ((wl.astype(np.float64) * nvl[:, None]) * sgn[:, None]).astype(np.float32)
                if not _head_alive(ly, h):
                    _zero_head(ly, h)
            else:  # bgdn
                nq = np.linalg.norm(ly.q[h].astype(np.float64), axis=-1)
                ql = nq > 0.0
                if ql.any():
                    ly.q[h, ql] = (ly.q[h, ql].astype(np.float64) / nq[ql, None]).astype(np.float32)
                    ly.q_conv[h, ql] = (ly.q_conv[h, ql].astype(np.float64) * nq[ql, None]).astype(np.float32)
                nk = np.linalg.norm(ly.k[h].astype(np.float64), axis=-1)
                kl = nk > 0.0
                if kl.any():
                    ly.k[h, kl] = (ly.k[h, kl].astype(np.float64) / nk[kl, None]).astype(np.float32)
                    ly.k_conv[h, kl] = (ly.k_conv[h, kl].astype(np.float64) * nk[kl, None]).astype(np.float32)
                nv = np.linalg.norm(ly.ov[h, :, 1].astype(np.float64), axis=-1)
                dead_v = (nv == 0.0) | (~ly.v_conv[h].any(axis=-1))
                if dead_v.any():
                    ly.ov[h, dead_v] = 0.0
                    ly.v_conv[h, dead_v] = 0.0
                live_v = ~dead_v
                if live_v.any():
                    ly.ov[h, live_v, 1] = (ly.ov[h, live_v, 1].astype(np.float64) / nv[live_v, None]).astype(np.float32)
                    ly.v_conv[h, live_v] = (ly.v_conv[h, live_v].astype(np.float64) * nv[live_v, None]).astype(np.float32)
                    zero_w = live_v & (~ly.ov[h, :, 2].any(axis=-1))
                    if zero_w.any():
                        ly.ov[h, zero_w, 0] = 0.0

        if M > 0:
            ng = np.linalg.norm(ly.mlp[:, 0].astype(np.float64), axis=-1)
            nu = np.linalg.norm(ly.mlp[:, 1].astype(np.float64), axis=-1)
            nw = np.linalg.norm(ly.mlp[:, 2].astype(np.float64), axis=-1)
            dead_m = (ng == 0.0) | (nu == 0.0) | (nw == 0.0)
            if dead_m.any():
                ly.mlp[dead_m] = 0.0
            live_m = ~dead_m
            if live_m.any():
                wm = ly.mlp[live_m, 2]
                dom = np.argmax(np.abs(wm), axis=-1)
                sgn = np.where(wm[np.arange(len(wm)), dom] >= 0.0, 1.0, -1.0)
                nul = nu[live_m]
                ly.mlp[live_m, 1] = ((ly.mlp[live_m, 1].astype(np.float64) / nul[:, None]) * sgn[:, None]).astype(np.float32)
                ly.mlp[live_m, 2] = ((wm.astype(np.float64) * nul[:, None]) * sgn[:, None]).astype(np.float32)

        # Diagonalize B_h on every live head (exact 0-KL K-channel permutation)
        for h in range(H):
            if _head_alive(ly, h):
                _diagonalize_B_head(ly, h)
                if ly.mixer == "btga":
                    # Re-snap exact identity rows after diagonalization
                    q_live = ly.q[h].any(axis=-1)
                    if q_live.any():
                        q_idx = np.flatnonzero(q_live)
                        b_rows = ly.B[h, q_idx]
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                            np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            ly.B[h, q_idx[is_one_e]] = e_rows[is_one_e]

        # Exact 0-KL router cleanup: dead sublayers drop their routers, live routers center bias
        if ly.attn_router is not None:
            ly.attn_router = _zero_router(ly.attn_router) if not _mixer_alive(ly) else _center_router(ly.attn_router)
        if ly.mlp_router is not None:
            mlp_alive_l = bool(M > 0 and ly.mlp[:, 2].any())
            ly.mlp_router = _zero_router(ly.mlp_router) if not mlp_alive_l else _center_router(ly.mlp_router)

    if out.readout_router is not None:
        out.readout_router = _center_router(out.readout_router)

    if center_reads and out.out > 1:
        r64 = out.reads.astype(np.float64)
        out.reads = (r64 - r64.mean(axis=0, keepdims=True)).astype(np.float32)
    return out


# --- Helpers: anchor slot, K/Q pruning, kurtosis privilege check, rank-1 merging -----------------

def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with the largest mean embedding magnitude (`one_slot`), if nonzero."""
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d)
    one_dir = _np32(emb.mean(0))
    if float(np.linalg.norm(one_dir)) <= 1e-6:
        return None
    return int(np.argmax(np.abs(one_dir)))


def _norm_resid(run: Run, site: str) -> torch.Tensor:
    r = run.resid[site]
    return F.rms_norm(r, (r.shape[-1],), None, EPS)


def _is_snapped_open_gate(gate_vec: np.ndarray, one_slot: int | None, nr_one: float) -> bool:
    """Purely structural check (no extra threshold): True iff `snap_units` snapped this unit's
    gate vector to a single positive-pre-activation entry along `one_slot`."""
    if one_slot is None or abs(nr_one) < 0.05:
        return False
    return int(np.count_nonzero(gate_vec)) == 1 and float(gate_vec[one_slot]) * nr_one > 1.5


def default_cal_samples(cfg) -> int:
    """Default calibration batch size for `simplify`: 4096 for `readout="last"` (so CVaR_99
    averages >= 41 predictions) and 2048 for `readout="all"` (which already has 2048 * T)."""
    return 4096 if getattr(cfg, "readout", "all") == "last" else 2048


def _prune_bgdn_ov_layer(
    lst: Listing,
    run: Run,
    l: int,
    keep_ov: set[tuple[int, int]],
    *,
    compensate: bool = True,
) -> Listing:
    """Keep only `(h, u) in keep_ov` OV units in layer `l`. For bGDN heads where at least one OV
    unit was dropped, optionally compensate surviving `ov_write` vectors for the `RMSNorm_D(out_raw)`
    denominator shift `sqrt(mean(o_kept^2) / mean(o_all^2))`."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    H, D = ly.heads, ly.head_dim
    o_l = run.layers[l]["o"] if (compensate and ly.mixer == "bgdn" and l < len(run.layers)) else None

    was_live_m = ly.ov.any(axis=(-2, -1))
    if ly.mixer == "bgdn":
        was_live_m = was_live_m | ly.v_conv.any(axis=-1)
    keep_m = np.zeros((H, D), dtype=bool)
    for h, u in keep_ov:
        keep_m[h, u] = True
    drop_m = was_live_m & (~keep_m)
    if drop_m.any():
        ly.ov[drop_m] = 0.0
        if ly.mixer == "bgdn":
            ly.v_conv[drop_m] = 0.0

    ov_w_any = ly.ov[:, :, 2].any(axis=-1)
    for h in range(H):
        if not ov_w_any[h].any():
            _zero_head(ly, h)
        elif compensate and ly.mixer == "bgdn" and drop_m[h].any() and o_l is not None:
            kept_h = np.flatnonzero(was_live_m[h] & keep_m[h]).tolist()
            if kept_h:
                was_live_h = np.flatnonzero(was_live_m[h]).tolist()
                o_h = o_l[:, :, h]
                tot = o_h[..., was_live_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                kept_e = o_h[..., kept_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                ratio = float(torch.sqrt((kept_e + EPS) / (tot + EPS)).item())
                if ratio != 1.0:
                    w_live = kept_h
                    ly.ov[h, w_live, 2] = (ly.ov[h, w_live, 2].astype(np.float64) * ratio).astype(np.float32)
    return out


def _prune_k_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` K channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all K channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for j in range(D):
                _zero_k_unit(ly, h, j)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        Wk = _to_like(ly.k[h], nr)
        ks = F.silu(nr @ Wk.T)
        ks_sq = ks.pow(2)
        tot = ks_sq.mean()
        kept_sum = ks_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for j in range(D):
        if j not in keep_set:
            _zero_k_unit(ly, h, j)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in range(D):
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _prune_q_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` Q channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all Q channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for i in range(D):
                _zero_q_unit(ly, h, i)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        at = slice(-1, None) if (out.readout == "last" and l == out.n_layers - 1) else slice(None)
        Wq = _to_like(ly.q[h], nr)
        qs = F.silu(nr[:, at] @ Wq.T)
        qs_sq = qs.pow(2)
        tot = qs_sq.mean()
        kept_sum = qs_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for i in range(D):
        if i not in keep_set:
            _zero_q_unit(ly, h, i)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in keep_idx:
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _basis_is_unprivileged(acts: torch.Tensor, *, n_rot: int = 4) -> bool:
    """Return True iff activations `[N, k]` show no excess-kurtosis basis privilege over
    deterministic Haar orthogonal rotations (same metric as `inspect.py`)."""
    k = acts.shape[-1]
    if k <= 1:
        return True
    acts_cpu = acts.detach().cpu().double()
    raw_k = excess_kurtosis(acts_cpu)
    raw_v = raw_k[~torch.isnan(raw_k)]
    if raw_v.numel() == 0:
        return True
    raw_med = float(torch.quantile(raw_v, 0.5).item())
    raw_p90 = float(torch.quantile(raw_v, 0.9).item())
    raw_max = float(raw_v.max().item())

    gen = torch.Generator().manual_seed(0)
    rots = [random_orthogonal(k, gen) for _ in range(n_rot)]
    R_all = torch.cat(rots, dim=1)
    all_rk = excess_kurtosis(acts_cpu @ R_all).reshape(n_rot, k)
    rot_meds, rot_p90s, rot_maxs = [], [], []
    for ri in range(n_rot):
        rv = all_rk[ri][~torch.isnan(all_rk[ri])]
        if rv.numel() == 0:
            continue
        rot_meds.append(float(torch.quantile(rv, 0.5).item()))
        rot_p90s.append(float(torch.quantile(rv, 0.9).item()))
        rot_maxs.append(float(rv.max().item()))
    if not rot_meds:
        return True
    r_med = float(np.mean(rot_meds))
    r_p90 = float(np.mean(rot_p90s))
    r_max = float(np.mean(rot_maxs))
    return (raw_med <= r_med + 0.25) and (raw_p90 <= r_p90 + 0.50) and (raw_max <= max(3.0, r_max + 1.5))


_ov_basis_is_unprivileged = _basis_is_unprivileged  # backwards-compatible alias


def _rank1_merge_err(
    a_new: np.ndarray, w_new: np.ndarray,
    a1: np.ndarray, w1: np.ndarray,
    a2: np.ndarray, w2: np.ndarray,
) -> float:
    """Exact Frobenius relative error `||a_new w_new^T - (a1 w1^T + a2 w2^T)||_F / ||a1 w1^T + a2 w2^T||_F`
    in `O(N + d)` without materializing `[N, d]` matrices."""
    s11, s22, s12 = float(np.dot(a1, a1)), float(np.dot(a2, a2)), float(np.dot(a1, a2))
    t11, t22, t12 = float(np.dot(w1, w1)), float(np.dot(w2, w2)), float(np.dot(w1, w2))
    snn, tnn = float(np.dot(a_new, a_new)), float(np.dot(w_new, w_new))
    sn1, sn2 = float(np.dot(a_new, a1)), float(np.dot(a_new, a2))
    tn1, tn2 = float(np.dot(w_new, w1)), float(np.dot(w_new, w2))
    target_sq = max(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    if target_sq <= 1e-24:
        return 0.0
    diff_sq = max(0.0, snn * tnn + target_sq - 2.0 * (sn1 * tn1 + sn2 * tn2))
    return math.sqrt(diff_sq / target_sq)


def _best_bilinear_merge_vectors(
    g1: np.ndarray, o1: np.ndarray, v1: np.ndarray, w1: np.ndarray,
    g2: np.ndarray, o2: np.ndarray, v2: np.ndarray, w2: np.ndarray,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    """Evaluate both exact rank-1 factorizations (shared read vs. shared write) for two bilinear
    units in activation space; return `(rel_err, mode, new_v, new_w)` for the tighter fit."""
    gg = float(np.dot(g1, g1))
    g2_sq = float(np.dot(g2, g2))
    if gg <= 1e-20 or g2_sq <= 1e-20:
        return None
    alpha = float(np.dot(g2, g1) / gg)
    if alpha <= 0.0:
        return None
    g_res = math.sqrt(max(0.0, g2_sq - alpha * alpha * gg) / g2_sq)
    if g_res > 0.30:
        return None

    a1, a2 = g1 * o1, g2 * o2
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None

    o1_sq = float(np.dot(o1, o1))
    if o1_sq > 1e-20:
        beta_v = float(np.dot(o2, o1) / o1_sq)
        w_new = w1 + (alpha * beta_v) * w2
        err_a = _rank1_merge_err(g1 * o1, w_new, a1, w1, a2, w2)
        best = (err_a, "w", v1, w_new)

    w1_sq = float(np.dot(w1, w1))
    if w1_sq > 1e-20:
        beta_w = float(np.dot(w2, w1) / w1_sq)
        v_new = v1 + (alpha * beta_w) * v2
        o_new = o1 + (alpha * beta_w) * o2
        err_b = _rank1_merge_err(g1 * o_new, w1, a1, w1, a2, w2)
        if best is None or err_b < best[0]:
            best = (err_b, "v", v_new, w1)

    return best


def _best_bilinear_pair_merge(
    g_acts: np.ndarray, v_acts: np.ndarray, vs: np.ndarray, ws: np.ndarray, i: int, j: int,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    return _best_bilinear_merge_vectors(
        g_acts[:, i], v_acts[:, i], vs[i], ws[i],
        g_acts[:, j], v_acts[:, j], vs[j], ws[j],
    )


def _gram_prefilter_gate(
    g_acts: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(iu_pass, ju_pass, alpha_pass)` for pairs with `alpha > 0` and `g_res <= 0.30`.
    Runs `G.T @ G` in FP32 on GPU/MPS to avoid copying large `[N, M]` matrices or stalling on FP64."""
    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        G_t = g_acts.detach().to(torch.float32)
        GG = G_t.T @ G_t
        k = GG.shape[0]
        g_sq = GG.diagonal()
        tri = torch.triu_indices(k, k, offset=1, device=dev)
        iu, ju = tri[0], tri[1]
        g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
        keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
        if not bool(keep.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_k, ju_k = iu[keep], ju[keep]
        alpha_k = g12[keep] / g1_sq[keep]
        res_sq = (g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]).clamp_min(0.0) / g2_sq[keep]
        pass_m = res_sq <= 0.0905
        if not bool(pass_m.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_p, ju_p, a_p, r_p = iu_k[pass_m], ju_k[pass_m], alpha_k[pass_m], res_sq[pass_m]
        if iu_p.numel() > 4096:
            top = torch.topk(r_p, 4096, largest=False).indices
            iu_p, ju_p, a_p = iu_p[top], ju_p[top], a_p[top]
        return (
            iu_p.cpu().numpy(),
            ju_p.cpu().numpy(),
            a_p.cpu().to(torch.float64).numpy(),
        )

    G = _np64(g_acts) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts, dtype=np.float64)
    k = G.shape[1]
    GG = G.T @ G
    g_sq = np.diag(GG)
    if not (g_sq > 1e-20).any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu, ju = np.triu_indices(k, k=1)
    g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
    keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
    if not keep.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu_k, ju_k = iu[keep], ju[keep]
    alpha_k = g12[keep] / g1_sq[keep]
    res_sq = np.maximum(0.0, g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]) / g2_sq[keep]
    pass_idx = np.flatnonzero(res_sq <= 0.09)
    if len(pass_idx) > 4096:
        top = np.argpartition(res_sq[pass_idx], 4096)[:4096]
        pass_idx = pass_idx[top]
    return iu_k[pass_idx], ju_k[pass_idx], alpha_k[pass_idx]


def _find_bilinear_pair_merges(
    g_acts: torch.Tensor | np.ndarray,
    v_acts: torch.Tensor | np.ndarray,
    vs: np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable bilinear unit pairs `(c1, c2)`.

    Scores all prefiltered pairs simultaneously via 6 small GEMMs (`G^T G`, `V^T V`, `A^T A`,
    `W W^T`, `(G^2)^T (V^2)`, `G^T (A*V)`) on GPU (FP32) or CPU (FP64) with zero `[N, m]`
    host transfers and zero per-pair dot-product loops.
    """
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    cmap = np.empty(k, dtype=np.int64)
    cmap[needed] = np.arange(len(needed), dtype=np.int64)
    ci_np = cmap[iu_p]
    cj_np = cmap[ju_p]

    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=dev)
        ci_t = torch.as_tensor(ci_np, dtype=torch.long, device=dev)
        cj_t = torch.as_tensor(cj_np, dtype=torch.long, device=dev)
        G_s = g_acts.detach().index_select(1, idx_t).float()
        V_s = (
            v_acts.detach().index_select(1, idx_t).float()
            if isinstance(v_acts, torch.Tensor)
            else torch.as_tensor(np.ascontiguousarray(v_acts[:, needed]), dtype=torch.float32, device=dev)
        )
        A_s = G_s * V_s
        W_s = torch.as_tensor(np.ascontiguousarray(ws[needed]), dtype=torch.float32, device=dev)
        GG = G_s.T @ G_s
        VV = V_s.T @ V_s
        AA = A_s.T @ A_s
        WW = W_s @ W_s.T
        G2V2 = (G_s * G_s).T @ (V_s * V_s)
        G_AV = G_s.T @ (A_s * V_s)

        g1_sq, g2_sq, g12 = GG[ci_t, ci_t], GG[cj_t, cj_t], GG[ci_t, cj_t]
        alpha = g12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905)

        s11, s22, s12 = AA[ci_t, ci_t], AA[cj_t, cj_t], AA[ci_t, cj_t]
        t11, t22, t12 = WW[ci_t, ci_t], WW[cj_t, cj_t], WW[ci_t, cj_t]
        target_sq = (s11 * t11 + s22 * t22 + 2.0 * s12 * t12).clamp_min(0.0)

        o1_sq, o12 = VV[ci_t, ci_t], VV[cj_t, ci_t]
        ok_a = g_ok & (o1_sq > 1e-20)
        c_a = alpha * (o12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22).clamp_min(0.0)
        inf_t = torch.full_like(diff_a, float("inf"))
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            inf_t,
        )

        ok_b = g_ok & (t11 > 1e-20)
        c_b = alpha * (t12 / t11.clamp_min(1e-30))
        b_sq, b_a2 = G2V2[ci_t, cj_t], G_AV[ci_t, cj_t]
        diff_b = (c_b * c_b * b_sq * t11 + s22 * t22 - 2.0 * c_b * b_a2 * t12).clamp_min(0.0)
        err_b = torch.where(
            ok_b,
            torch.where(target_sq > 1e-24, (diff_b / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_b)),
            inf_t,
        )

        use_b = err_b < err_a
        best_err = torch.where(use_b, err_b, err_a)
        surv = (best_err < max_err).nonzero(as_tuple=False).squeeze(-1)
        if surv.numel() == 0:
            return []
        s_idx = surv.cpu().tolist()
        s_err = best_err.index_select(0, surv).cpu().to(torch.float64).tolist()
        s_is_b = use_b.index_select(0, surv).cpu().tolist()
        s_coef = torch.where(use_b, c_b, c_a).index_select(0, surv).cpu().to(torch.float64).tolist()

        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for p_k, err_v, is_b_v, coef_v in zip(s_idx, s_err, s_is_b, s_coef):
            i, j = int(iu_p[p_k]), int(ju_p[p_k])
            if is_b_v:
                cands.append((err_v, act_ids[i], act_ids[j], vs[i] + coef_v * vs[j], ws[i]))
            else:
                cands.append((err_v, act_ids[i], act_ids[j], vs[i], ws[i] + coef_v * ws[j]))
        cands.sort(key=lambda t: t[0])
        return cands

    G_sub = _np64(g_acts[:, needed]) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    V_sub = _np64(v_acts[:, needed]) if isinstance(v_acts, torch.Tensor) else np.ascontiguousarray(v_acts[:, needed], dtype=np.float64)
    A_sub = G_sub * V_sub
    W_sub = np.ascontiguousarray(ws[needed], dtype=np.float64)

    GG = G_sub.T @ G_sub
    VV = V_sub.T @ V_sub
    AA = A_sub.T @ A_sub
    WW = W_sub @ W_sub.T
    G2V2 = (G_sub * G_sub).T @ (V_sub * V_sub)
    G_AV = G_sub.T @ (A_sub * V_sub)

    g1_sq, g2_sq, g12 = GG[ci_np, ci_np], GG[cj_np, cj_np], GG[ci_np, cj_np]
    alpha = g12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09)

    s11, s22, s12 = AA[ci_np, ci_np], AA[cj_np, cj_np], AA[ci_np, cj_np]
    t11, t22, t12 = WW[ci_np, ci_np], WW[cj_np, cj_np], WW[ci_np, cj_np]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)

    o1_sq, o12 = VV[ci_np, ci_np], VV[cj_np, ci_np]
    ok_a = g_ok & (o1_sq > 1e-20)
    c_a = alpha * (o12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    ok_b = g_ok & (t11 > 1e-20)
    c_b = alpha * (t12 / np.maximum(t11, 1e-300))
    b_sq, b_a2 = G2V2[ci_np, cj_np], G_AV[ci_np, cj_np]
    diff_b = np.maximum(0.0, c_b * c_b * b_sq * t11 + s22 * t22 - 2.0 * c_b * b_a2 * t12)
    err_b = np.where(
        ok_b,
        np.where(target_sq > 1e-24, np.sqrt(diff_b / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    use_b = err_b < err_a
    best_err = np.where(use_b, err_b, err_a)
    surv = np.flatnonzero(best_err < max_err)
    cands = []
    for p_k in surv.tolist():
        i, j = int(iu_p[p_k]), int(ju_p[p_k])
        if bool(use_b[p_k]):
            cands.append((float(best_err[p_k]), act_ids[i], act_ids[j], vs[i] + float(c_b[p_k]) * vs[j], ws[i]))
        else:
            cands.append((float(best_err[p_k]), act_ids[i], act_ids[j], vs[i], ws[i] + float(c_a[p_k]) * ws[j]))
    cands.sort(key=lambda t: t[0])
    return cands


def _find_shared_write_merges(
    g_acts: torch.Tensor | np.ndarray,
    o_acts: torch.Tensor | np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable OV pairs in shared-write mode only (valid for
    bGDN, where `v` passes through conv+SiLU and cannot be linearly combined in weight space)."""
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    cmap = np.empty(k, dtype=np.int64)
    cmap[needed] = np.arange(len(needed), dtype=np.int64)
    ci_np = cmap[iu_p]
    cj_np = cmap[ju_p]

    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=dev)
        ci_t = torch.as_tensor(ci_np, dtype=torch.long, device=dev)
        cj_t = torch.as_tensor(cj_np, dtype=torch.long, device=dev)
        G_s = g_acts.detach().index_select(1, idx_t).float()
        O_s = (
            o_acts.detach().index_select(1, idx_t).float()
            if isinstance(o_acts, torch.Tensor)
            else torch.as_tensor(np.ascontiguousarray(o_acts[:, needed]), dtype=torch.float32, device=dev)
        )
        A_s = G_s * O_s
        W_s = torch.as_tensor(np.ascontiguousarray(ws[needed]), dtype=torch.float32, device=dev)
        GG = G_s.T @ G_s
        OO = O_s.T @ O_s
        AA = A_s.T @ A_s
        WW = W_s @ W_s.T

        g1_sq, g2_sq, g12 = GG[ci_t, ci_t], GG[cj_t, cj_t], GG[ci_t, cj_t]
        alpha = g12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        o1_sq, o12 = OO[ci_t, ci_t], OO[cj_t, ci_t]
        ok_a = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905) & (o1_sq > 1e-20)

        s11, s22, s12 = AA[ci_t, ci_t], AA[cj_t, cj_t], AA[ci_t, cj_t]
        t11, t22, t12 = WW[ci_t, ci_t], WW[cj_t, cj_t], WW[ci_t, cj_t]
        target_sq = (s11 * t11 + s22 * t22 + 2.0 * s12 * t12).clamp_min(0.0)
        c_a = alpha * (o12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22).clamp_min(0.0)
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            torch.full_like(diff_a, float("inf")),
        )
        surv = (err_a < max_err).nonzero(as_tuple=False).squeeze(-1)
        if surv.numel() == 0:
            return []
        s_idx = surv.cpu().tolist()
        s_err = err_a.index_select(0, surv).cpu().to(torch.float64).tolist()
        s_coef = c_a.index_select(0, surv).cpu().to(torch.float64).tolist()
        cands = [
            (err_v, act_ids[int(iu_p[p_k])], act_ids[int(ju_p[p_k])], ws[int(iu_p[p_k])] + coef_v * ws[int(ju_p[p_k])])
            for p_k, err_v, coef_v in zip(s_idx, s_err, s_coef)
        ]
        cands.sort(key=lambda t: t[0])
        return cands

    G_sub = _np64(g_acts[:, needed]) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    O_sub = _np64(o_acts[:, needed]) if isinstance(o_acts, torch.Tensor) else np.ascontiguousarray(o_acts[:, needed], dtype=np.float64)
    A_sub = G_sub * O_sub
    W_sub = np.ascontiguousarray(ws[needed], dtype=np.float64)
    GG = G_sub.T @ G_sub
    OO = O_sub.T @ O_sub
    AA = A_sub.T @ A_sub
    WW = W_sub @ W_sub.T

    g1_sq, g2_sq, g12 = GG[ci_np, ci_np], GG[cj_np, cj_np], GG[ci_np, cj_np]
    alpha = g12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    o1_sq, o12 = OO[ci_np, ci_np], OO[cj_np, ci_np]
    ok_a = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09) & (o1_sq > 1e-20)
    s11, s22, s12 = AA[ci_np, ci_np], AA[cj_np, cj_np], AA[ci_np, cj_np]
    t11, t22, t12 = WW[ci_np, ci_np], WW[cj_np, cj_np], WW[ci_np, cj_np]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    c_a = alpha * (o12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * s12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )
    surv = np.flatnonzero(err_a < max_err)
    cands = [
        (float(err_a[p_k]), act_ids[int(iu_p[p_k])], act_ids[int(ju_p[p_k])], ws[int(iu_p[p_k])] + float(c_a[p_k]) * ws[int(ju_p[p_k])])
        for p_k in surv.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


def _find_linear_pair_merges(
    acts: torch.Tensor | np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.25,
) -> list[tuple[float, int, int, float]]:
    """Vectorized Gram-matrix search for collinear K or Q activation pairs `(i, j)`."""
    k = len(act_ids)
    if k <= 1:
        return []
    if isinstance(acts, torch.Tensor) and acts.device.type != "cpu":
        X_t = acts.detach().to(torch.float32)
        XX = (X_t.T @ X_t).cpu().to(torch.float64).numpy()
    else:
        X = _np64(acts) if isinstance(acts, torch.Tensor) else np.ascontiguousarray(acts, dtype=np.float64)
        XX = X.T @ X
    x_sq = np.diag(XX)
    iu, ju = np.triu_indices(k, k=1)
    x1s, x2s, x12 = x_sq[iu], x_sq[ju], XX[iu, ju]
    valid = (x1s > 1e-20) & (x2s > 1e-20)
    if not valid.any():
        return []
    iu_v, ju_v = iu[valid], ju[valid]
    c_val = x12[valid] / x1s[valid]
    err_sq = np.maximum(0.0, x2s[valid] - c_val * c_val * x1s[valid]) / x2s[valid]
    pass_idx = np.flatnonzero(err_sq < max_err * max_err)
    cands = [
        (math.sqrt(float(err_sq[p])), act_ids[int(iu_v[p])], act_ids[int(ju_v[p])], float(c_val[p]))
        for p in pass_idx.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


# --- Stage 2a / 2b: coarse drop & RelP unit drop -------------------------------------------------

def _stage_coarse_drop(lst: Listing, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform bTGA heads, and dead heads."""
    out = lst.copy(copy_io=False)
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac_c = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_c = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0

    if out.pos_embed and out.pos.any():
        c = out.copy(layers=(), copy_io=True)
        c.pos[:] = 0.0
        if _ok(ok_fn, c):
            out = c
            _accept(ok_fn, out)
        elif out.vocab is not None:
            # Constant positional bias on a discrete task folds cleanly into token embeddings
            c = out.copy(layers=(), copy_io=True)
            pos_mu = c.pos.astype(np.float64).mean(axis=0, keepdims=True)
            c.embed = (c.embed.astype(np.float64) + pos_mu).astype(np.float32)
            c.pos[:] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)

    sublayers: list[tuple[float, int, str]] = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            sublayers.append((float(scores["ov"][l].sum()), l, "attn"))
        if M > 0 and ly.mlp.any():
            sublayers.append((float(scores["mlp"][l].sum()), l, "mlp"))
    sublayers.sort(key=lambda t: (t[0], t[1]))

    def _zero_sub(c: Listing, l: int, kind: str) -> None:
        if kind == "mlp":
            c.layers[l].mlp[:] = 0.0
        else:
            _zero_mixer(c.layers[l])

    def _accept_fast_2a(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str, part: str) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False
        if ev.cur_prep is not None:
            ev.cur_prep = ev.cur_prep.with_layer(l_idx, new_out.layers[l_idx], new_out, part=part, logits_only=True)
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    run_2a: Run | None = None
    for _, l, kind in sublayers:
        ly = out.layers[l]
        if (kind == "mlp" and not ly.mlp.any()) or (kind == "attn" and not _mixer_alive(ly)):
            continue
        site = f"L{l} {kind}"
        if ev is not None:
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            w_key = "mlp write" if kind == "mlp" else "attn write"
            if w_key in run_2a.layers[l]:
                w_sub = run_2a.layers[l][w_key]
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site, -w_sub)
                    ok_s, res_s = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    next_site = (
                        f"L{l} mlp"
                        if (kind == "attn" and M > 0)
                        else (f"L{l + 1} attn" if l + 1 < L else "output")
                    )
                    at_l = slice(-1, None) if (kind == "attn" and out.readout == "last" and l == L - 1) else slice(None)
                    r_next = run_2a.resid[site][:, at_l] if kind == "attn" else run_2a.resid[site]
                    ok_s, res_s = ev.check_from_resid(
                        r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_s:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_sub(c, l, kind)
                    out = c
                    _accept_fast_2a(out, res_s, ev._last_metrics, l, site, kind)
                    run_2a = None
                continue
        c = out.copy(layers={l}, copy_io=False)
        _zero_sub(c, l, kind)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None

    # Multi-layer cancelling-pair check on surviving adjacent sublayers (O(L) forwards)
    surv = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and ly.mlp.any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        med_s = float(np.median([s[2] for s in surv]))
        for i in range(len(surv) - 1):
            l1, k1, s1 = surv[i]
            l2, k2, s2 = surv[i + 1]
            if s1 > med_s and s2 > med_s:
                continue
            ly1, ly2 = out.layers[l1], out.layers[l2]
            if ((k1 == "mlp" and not ly1.mlp.any()) or (k1 == "attn" and not _mixer_alive(ly1)) or
                    (k2 == "mlp" and not ly2.mlp.any()) or (k2 == "attn" and not _mixer_alive(ly2))):
                continue
            site = f"L{l1} {k1}"
            c = out.copy(layers={l1, l2}, copy_io=False)
            _zero_sub(c, l1, k1)
            _zero_sub(c, l2, k2)
            ed_map = {l1: "both"} if l1 == l2 else {l1: k1, l2: k2}
            if _ok(ok_fn, c, start_site=site, edit_layers=ed_map):
                out = c
                _accept(ok_fn, out, start_site=site)
                run_2a = None

    # Try uniform heads on bTGA layers (all Q/K dropped, B = I, gamma = 1)
    qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "btga"
        for h in range(ly.heads)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    qk_heads.sort(key=lambda t: (t[0], t[1]))
    for _, l, h in qk_heads:
        site = f"L{l} attn"
        c = out.copy(layers={l}, copy_io=False)
        _zero_btga_qk(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None

    # Drop dead heads (both bTGA and bGDN) — zero-upload via check_from_br / check_from_resid
    live_heads = [
        (float(scores["ov"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) for h in range(ly.heads)
        if _head_alive(ly, h)
    ]
    live_heads.sort(key=lambda t: (t[0], t[1]))
    for _, l, h in live_heads:
        if not _head_alive(out.layers[l], h):
            continue
        site = f"L{l} attn"
        if ev is not None:
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            if "ov" in run_2a.layers[l] and "attn write" in run_2a.layers[l]:
                ly_l = out.layers[l]
                D_l = ly_l.head_dim
                ov_h = run_2a.layers[l]["ov"][:, :, h * D_l : (h + 1) * D_l]
                prep_l = ev.ensure_prep(out, logits_only=True).layers[l]
                if prep_l.Wo is not None:
                    Wo_h = prep_l.Wo[h * D_l : (h + 1) * D_l]
                else:
                    Wo_h = _to_like(ly_l.ov[h, :, 2], ov_h)
                write_h = ov_h @ Wo_h
                if use_br:
                    next_site, br_cand = br_state_with_delta(out, run_2a, site, -write_h)
                    ok_h, res_h = ev.check_from_br(
                        br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                else:
                    next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                    at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
                    r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] - write_h)
                    ok_h, res_h = ev.check_from_resid(
                        r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_h:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_head(c.layers[l], h)
                    out = c
                    _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                    run_2a = None
                continue
        c = out.copy(layers={l}, copy_io=False)
        _zero_head(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None

    return out


def _cleanup_dead_kq_head(
    mixer: str,
    q_any: np.ndarray,
    k_any: np.ndarray,
    B_h: np.ndarray,
    gamma_h: np.ndarray | None,
    q_conv_any: np.ndarray | None,
    k_conv_any: np.ndarray | None,
    eye_D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Lightweight head-only equivalent of `_cleanup_dead_kq` operating on `[D]`/`[D, D]` arrays
    with zero `Layer.copy()` allocation."""
    ql = q_any.copy()
    kl = k_any.copy()
    B_n = B_h.copy()
    gm_n = None if gamma_h is None else gamma_h.copy()

    b_row_any = B_n.any(axis=-1)
    if mixer == "btga":
        assert gm_n is not None
        dead_q = (~ql) | (~b_row_any) | (gm_n == 0.0)
    else:
        assert q_conv_any is not None
        dead_q = (~ql) | (~b_row_any) | (~q_conv_any)
    if dead_q.any():
        B_n[dead_q] = eye_D[dead_q]
        if gm_n is not None:
            gm_n[dead_q] = 1.0
        ql[dead_q] = False

    if mixer == "btga":
        dead_k = ~kl
    else:
        assert k_conv_any is not None
        dead_k = (~kl) | (~k_conv_any)
    if dead_k.any():
        if ql.any():
            B_n[np.ix_(ql, dead_k)] = 0.0
        kl[dead_k] = False

    dead_q2 = ql & (~B_n.any(axis=-1))
    if dead_q2.any():
        B_n[dead_q2] = eye_D[dead_q2]
        if gm_n is not None:
            gm_n[dead_q2] = 1.0
        ql[dead_q2] = False

    if mixer == "btga" and kl.any():
        if not ql.any():
            kl[:] = False
        else:
            dead_k2 = kl & (~B_n[ql].any(axis=0))
            if dead_k2.any():
                kl[dead_k2] = False

    return ql, kl, B_n, gm_n


def _apply_head_kqb(
    out: Listing,
    l: int,
    h: int,
    ql: np.ndarray,
    kl: np.ndarray,
    B_n: np.ndarray,
    gm_n: np.ndarray | None,
) -> Listing:
    """Materialize a single `Layer.copy()` once on accept after lightweight K/Q/B bisection."""
    c = out.copy(layers={l}, copy_io=False)
    ly = c.layers[l]
    dead_q = ~ql
    dead_k = ~kl
    if dead_q.any():
        ly.q[h, dead_q] = 0.0
        if ly.mixer == "bgdn":
            ly.q_conv[h, dead_q] = 0.0
    if dead_k.any():
        ly.k[h, dead_k] = 0.0
        if ly.mixer == "bgdn":
            ly.k_conv[h, dead_k] = 0.0
    ly.B[h] = B_n
    if ly.mixer == "btga" and gm_n is not None:
        ly.gamma[h] = gm_n
    _cleanup_dead_kq(ly, h)
    return c


def _bisect_step_tol(n: int) -> int:
    """Relative bisection stopping tolerance for large pools (`N > 256`); strictly 1 for `N <= 256`."""
    return max(1, n // 128) if n > 256 else 1


def _apply_layer_kqb(
    out: Listing,
    l: int,
    lh: list[int],
    ql_all: np.ndarray,
    kl_all: np.ndarray,
    B_all: np.ndarray,
    gm_all: np.ndarray | None,
) -> Listing:
    """Materialize a single `Layer.copy()` once on accept after per-layer pooled K/Q/B bisection."""
    c = out.copy(layers={l}, copy_io=False)
    ly = c.layers[l]
    for hi, h in enumerate(lh):
        dead_q = ~ql_all[hi]
        dead_k = ~kl_all[hi]
        if dead_q.any():
            ly.q[h, dead_q] = 0.0
            if ly.mixer == "bgdn":
                ly.q_conv[h, dead_q] = 0.0
        if dead_k.any():
            ly.k[h, dead_k] = 0.0
            if ly.mixer == "bgdn":
                ly.k_conv[h, dead_k] = 0.0
        ly.B[h] = B_all[hi]
        if ly.mixer == "btga" and gm_all is not None:
            ly.gamma[h] = gm_all[hi]
        _cleanup_dead_kq(ly, h)
    return c


@torch.no_grad()
def _route_br_sublayer(
    banks: list[torch.Tensor],
    extra: torch.Tensor | None,
    router_q: torch.Tensor | None,
    router_b: torch.Tensor | None,
    at: slice,
) -> torch.Tensor:
    """Route `(banks, extra)` through a sublayer's banked depth router (or sum when unrouted)."""
    srcs = [s[:, at] if (at != slice(None) and s.shape[1] > 1) else s for s in banks]
    if router_q is not None and router_b is not None:
        all_srcs = srcs if extra is None else [*srcs, extra]
        return _route_bank(all_srcs, router_q, router_b)
    all_srcs = srcs if extra is None else [*srcs, extra]
    return sum(all_srcs[1:], all_srcs[0])


@torch.no_grad()
def _silu_f32(pre: torch.Tensor) -> torch.Tensor:
    return F.silu(pre.float()).to(pre.dtype) if pre.dtype in (torch.float16, torch.bfloat16) else F.silu(pre)


@torch.no_grad()
def _init_resid_0(lst: Listing, x: torch.Tensor, prep: PreparedListing) -> torch.Tensor:
    """Compute the initial post-embedding residual `[B, T, d]` at `L0 attn` directly on device."""
    B, T = x.shape
    r = prep.embed[x] if lst.vocab is not None else x.to(prep.dtype)[..., None] * prep.embed[0]
    if prep.val_bias is not None:
        r = r + prep.val_bias.expand(B, T, lst.d)
    if prep.pos is not None:
        r = r + prep.pos[:T].expand(B, T, lst.d)
    return r


@torch.no_grad()
def _step_attn_sublayer(
    ly: Layer,
    pl: PreparedLayer,
    r_a: torch.Tensor,
    nr_a: torch.Tensor,
    lst: Listing,
    l: int,
) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """Run layer `l`'s attention sublayer locally on device (1 sublayer only, zero downstream layers),
    returning `(ov_by_h [H entries of [B, Tq, D] | None], attn_write [B, Tq, d])`."""
    B, T = r_a.shape[0], r_a.shape[1]
    H, D = ly.heads, ly.head_dim
    dev, dt = r_a.device, r_a.dtype
    is_last_only = lst.readout == "last" and l == lst.n_layers - 1
    at = slice(-1, None) if is_last_only else slice(None)
    Tq = 1 if is_last_only else T
    lh = pl.live_heads
    Hl = len(lh)
    ov_by_h: list[torch.Tensor | None] = [None] * H

    if ly.mixer == "btga":
        Ol = len(pl.live_ov_cols)
        g_pre = nr_a[:, at] @ pl.W_g_sub.T
        v = (nr_a @ pl.W_v_sub.T).reshape(B, T, Hl, Ol)
        if pl.all_uniform:
            if not lst.causal or is_last_only:
                o = v.mean(dim=1, keepdim=True).expand(B, Tq, Hl, Ol)
            else:
                denom = torch.arange(1, T + 1, device=dev, dtype=dt).view(1, T, 1, 1)
                o = v.cumsum(dim=1) / denom
        else:
            Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
            q_act = F.silu((nr_a[:, at] @ pl.W_q_sub.T).reshape(B, Tq, Hl, Ql))
            if Ql == D:
                q = F.rms_norm(q_act, (D,), None, EPS) * pl.gamma_sub
            else:
                q = q_act * torch.rsqrt(q_act.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS) * pl.gamma_sub
            k_act = F.silu((nr_a @ pl.W_k_sub.T).reshape(B, T, Hl, Kl))
            if Kl == D:
                k = F.rms_norm(k_act, (D,), None, EPS)
            else:
                k = k_act * torch.rsqrt(k_act.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)
            q_h = q.transpose(1, 2) if pl.B_is_eye else torch.matmul(q.transpose(1, 2), pl.B_sub)
            if (
                dev.type == "cuda"
                and dt in (torch.bfloat16, torch.float16)
                and not is_last_only
                and Kl == Ol
                and T >= 32
            ):
                o = F.scaled_dot_product_attention(
                    q_h, k.transpose(1, 2), v.transpose(1, 2), is_causal=lst.causal, scale=1.0 / math.sqrt(D)
                ).transpose(1, 2)
            else:
                scores = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                if lst.causal:
                    scores = scores.masked_fill(causal_mask(T, dev)[at], float("-inf"))
                o = torch.matmul(scores.softmax(-1), v.transpose(1, 2)).transpose(1, 2)
        act_flat = torch.sigmoid(g_pre) * o.reshape(B, Tq, Hl * Ol)
        write = act_flat @ pl.Wo_sub
        act_4d = act_flat.reshape(B, Tq, Hl, Ol)
        if Ol == D:
            for hi, h in enumerate(lh):
                ov_by_h[h] = act_4d[:, :, hi]
        else:
            ov_cols_t = torch.tensor(pl.live_ov_cols, dtype=torch.long, device=dev)
            for hi, h in enumerate(lh):
                buf = r_a.new_zeros(B, Tq, D)
                buf[:, :, ov_cols_t] = act_4d[:, :, hi]
                ov_by_h[h] = buf
        return ov_by_h, write

    # bgdn
    HlD = Hl * D
    all_lin = nr_a @ pl.W_all_sub.T
    qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
    g_pre = nr_a[:, at] @ pl.W_g_sub.T
    q_full, k, v_act = fused_qkv_conv_silu_l2norm(qkv_lin, pl.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS)
    if (not is_last_only) and dt != torch.float64 and should_use_fla_gdn(dev, T, D):
        if pl.B_is_eye:
            q_routed = q_full
        else:
            B_q = pl.B_sub if pl.B_sub.dtype == q_full.dtype else pl.B_sub.to(q_full.dtype)
            q_routed = torch.matmul(q_full.transpose(1, 2), B_q).transpose(1, 2)
        out_raw, _ = fla_gdn_recurrence(
            q=q_routed,
            k=k,
            v=v_act,
            scale=D**-0.5,
            b_logits=raw_b,
            raw_decay=raw_a,
            A_log=pl.A_log_sub,
            dt_bias=pl.dt_bias_sub,
            need_state=False,
        )
    else:
        q = q_full[:, at]
        decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
        beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
        q_t = q.transpose(1, 2)
        if pl.B_is_eye:
            q_h = q_t * (D**-0.5)
        else:
            B_q = pl.B_sub if pl.B_sub.dtype == q.dtype else pl.B_sub.to(q.dtype)
            q_h = torch.matmul(q_t, B_q) * (D**-0.5)
        out_raw, _ = gdn_recurrence(
            q_h,
            k.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            beta.transpose(1, 2),
            decay_h=decay.transpose(1, 2),
            b_logits=raw_b,
            raw_decay=raw_a,
            A_log=pl.A_log_sub,
            dt_bias=pl.dt_bias_sub,
            last_only=is_last_only,
        )
    o = F.rms_norm(out_raw, (D,), None, EPS)
    if o.dtype != dt:
        o = o.to(dt)
    act_flat = torch.sigmoid(g_pre) * o.reshape(B, Tq, HlD)
    write = act_flat @ pl.Wo_sub
    act_4d = act_flat.reshape(B, Tq, Hl, D)
    for hi, h in enumerate(lh):
        ov_by_h[h] = act_4d[:, :, hi]
    return ov_by_h, write


def _stage_unit_drop(
    lst: Listing, x: torch.Tensor, scores: dict[str, np.ndarray], ok_fn, *, probe_last: bool = False,
) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (bottom-up: attn K/Q/`B_h`/OV, then MLP).

    Walks `L0 -> L(L-1)` so pruned early units clean the residual stream before later layers
    are tested. When backed by `_FastEval` (for both standard and block-routed listings), steps
    `(r_cur, br_banks, br_partial)` forward locally one sublayer at a time on GPU (zero `O(L^2)`
    `ensure_run` suffix refreshes!), pools K/Q/`B_h` across all live heads in layer `l` into
    batched SDPA / bGDN WY launches, avoids `Layer.copy()` inside bisection loops, and uses
    `step_tol = max(1, N // 128)` for large pools (`N > 256`).
    """
    out = lst.copy(copy_io=False)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    run_cur: Run | None
    r_cur: torch.Tensor | None = None
    br_banks_cur: list[torch.Tensor] = []
    br_partial_cur: torch.Tensor | None = None
    dirty_resid = False
    if ev is not None:
        prep_init = ev.ensure_prep(out, logits_only=True)
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                r_cur = run_cur.resid["L0 attn"]
                if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                    r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
            dirty_resid = False
        else:
            run_cur = None
            if use_br:
                if ev.cur_run is not None and 0 in ev.cur_run.br_banks:
                    b0 = ev.cur_run.br_banks[0]
                    if b0.device != ev.device or b0.dtype != ev.dtype:
                        b0 = b0.to(device=ev.device, dtype=ev.dtype)
                else:
                    b0 = _init_resid_0(out, ev.x, prep_init)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True
    else:
        run_cur = _get_run(ok_fn, out, x)

    earliest_edit_site: str | None = None
    dirty_parts: dict[int, str] = {}

    def _mark_dirty(l_idx: int, part: str) -> None:
        prev = dirty_parts.get(l_idx)
        if prev is None or prev == part:
            dirty_parts[l_idx] = part
        else:
            dirty_parts[l_idx] = "both"

    def _note_edit(site: str) -> None:
        nonlocal earliest_edit_site
        if ev is None:
            return
        if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
            earliest_edit_site = site
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    def _record_fast_state(new_out: Listing, res_t: torch.Tensor, met: tuple[float, float | None, float | None]) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False

    def _sync_fast_accept(
        new_out: Listing,
        res_t: torch.Tensor,
        met: tuple[float, float | None, float | None],
        l_idx: int,
        site: str,
        part: str,
    ) -> None:
        assert ev is not None
        _record_fast_state(new_out, res_t, met)
        _mark_dirty(l_idx, part)
        _note_edit(site)

    for l in range(L):
        H, D = out.layers[l].heads, out.layers[l].head_dim
        ly = out.layers[l]
        eye_D = np.eye(D, dtype=np.float32)

        site_a = f"L{l} attn"
        next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
        at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        is_last_only = out.readout == "last" and l == L - 1
        opens = use_br and (l % K_br == 0)
        closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))
        kqb_changed = False
        attn_changed = False

        if ev is not None:
            pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if use_br:
                if not dirty_resid and run_cur is not None:
                    r_a = run_cur.resid[site_a]
                    if r_a.device != ev.device or r_a.dtype != ev.dtype:
                        r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_a = _route_br_sublayer(
                        br_banks_cur,
                        None if opens else br_partial_cur,
                        pl_l.attn_router_q_acc if pl_l.attn_router_q_acc is not None else pl_l.attn_router_q,
                        pl_l.attn_router_b,
                        slice(None),
                    )
            else:
                assert r_cur is not None
                r_a = r_cur

            B_n, T_n = r_a.shape[0], r_a.shape[1]
            Tq_n = 1 if is_last_only else T_n

            def _eval_attn_write(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                if use_br:
                    cand_cp = cand_aw if opens else (br_partial_cur[:, at_l] + cand_aw)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at_l] + cand_aw, next_site_a, frac=frac)

            if not _mixer_alive(out.layers[l]):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            else:
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                inv_sqrt_d = 1.0 / math.sqrt(D)
                gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype

                if not dirty_resid and run_cur is not None:
                    attn_write_cur = run_cur.layers[l]["attn write"]
                    ov_run_l = run_cur.layers[l]["ov"]
                    ov_by_h: list[torch.Tensor | None] = [
                        ov_run_l[:, :, h * D : (h + 1) * D] if _head_alive(ly, h) else None
                        for h in range(H)
                    ]
                else:
                    ov_by_h, attn_write_cur = _step_attn_sublayer(ly, pl_l, r_a, nr_a, out, l)

                head_acts_btga: list[torch.Tensor | None] = [None] * H
                head_out_raw_bgdn: list[torch.Tensor | None] = [None] * H
                head_sig_g_bgdn: list[torch.Tensor | None] = [None] * H

                if Hl > 0 and ly.mixer == "btga":
                    # Per-layer batched precompute across all live heads in layer l
                    v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                    sig_g_all = torch.sigmoid(
                        nr_a[:, at_l] @ _to_like(ly.ov[lh, :, 0].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, Tq_n, Hl, D)
                    q_silu_all = F.silu(
                        nr_a[:, at_l] @ _to_like(ly.q[lh].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, Tq_n, Hl, D)
                    k_silu_all = F.silu(
                        nr_a @ _to_like(ly.k[lh].reshape(Hl * D, d), r_a).T
                    ).reshape(B_n, T_n, Hl, D)
                    Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)
                    for hi, h in enumerate(lh):
                        head_acts_btga[h] = ov_by_h[h]

                    k_ch_e = _np64(k_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    q_ch_e = _np64(q_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]

                    def _eval_btga_layer(
                        ql_all: np.ndarray,
                        kl_all: np.ndarray,
                        gm_all: np.ndarray,
                        B_all: np.ndarray,
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        unif_h = (~ql_all.any(axis=-1)) | (~kl_all.any(axis=-1))  # [Hl]
                        if unif_h.all():
                            if not out.causal or is_last_only:
                                o_all = v_all.mean(dim=1, keepdim=True).expand(B_n, Tq_n, Hl, D)
                            else:
                                denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                o_all = v_all.cumsum(dim=1) / denom
                        else:
                            q_act = q_silu_all if ql_all.all() else q_silu_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                            k_act = k_silu_all if kl_all.all() else k_silu_all * _to_like(kl_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                            q_n = F.rms_norm(q_act, (D,), None, EPS) * _to_like(gm_all, r_a).view(1, 1, Hl, D)
                            k_n = F.rms_norm(k_act, (D,), None, EPS)
                            q_h = torch.matmul(q_n.transpose(1, 2), _to_like(B_all, r_a))  # [B, Hl, Tq, D]
                            if (
                                r_a.device.type == "cuda"
                                and r_a.dtype in (torch.bfloat16, torch.float16)
                                and not is_last_only
                                and T_n >= 32
                            ):
                                o_all = F.scaled_dot_product_attention(
                                    q_h, k_n.transpose(1, 2), v_all.transpose(1, 2),
                                    is_causal=out.causal, scale=inv_sqrt_d,
                                ).transpose(1, 2)
                            else:
                                sc = torch.matmul(q_h, k_n.permute(0, 2, 3, 1)) * inv_sqrt_d
                                if cmask is not None:
                                    sc = sc.masked_fill(cmask[at_l], float("-inf"))
                                o_all = torch.matmul(sc.softmax(-1), v_all.transpose(1, 2)).transpose(1, 2)
                            if unif_h.any():
                                u_idx = np.flatnonzero(unif_h).tolist()
                                v_u = v_all[:, :, u_idx]
                                if not out.causal or is_last_only:
                                    o_u = v_u.mean(dim=1, keepdim=True).expand(B_n, Tq_n, len(u_idx), D)
                                else:
                                    denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                    o_u = v_u.cumsum(dim=1) / denom
                                o_all = o_all.clone()
                                o_all[:, :, u_idx] = o_u
                        act_all = sig_g_all * o_all
                        aw = act_all.reshape(B_n, Tq_n, Hl * D) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, act_all, aw, lg_l, ev._last_metrics

                    def _cleanup_btga_all(
                        q_m: np.ndarray, k_m: np.ndarray, B_m: np.ndarray, gm_m: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                        ql_o = np.empty_like(q_m)
                        kl_o = np.empty_like(k_m)
                        B_o = np.empty_like(B_m)
                        gm_o = np.empty_like(gm_m)
                        for hi in range(Hl):
                            ql_o[hi], kl_o[hi], B_o[hi], gm_h = _cleanup_dead_kq_head(
                                "btga", q_m[hi], k_m[hi], B_m[hi], gm_m[hi], None, None, eye_D
                            )
                            assert gm_h is not None
                            gm_o[hi] = gm_h
                        return ql_o, kl_o, B_o, gm_o

                    # 2a. Pooled K units across all live bTGA heads in layer l
                    q_any_k = ly.q[lh].any(axis=-1)  # [Hl, D]
                    k_any_k = ly.k[lh].any(axis=-1)  # [Hl, D]
                    kh_nz, ku_nz = np.nonzero(k_any_k)
                    if len(kh_nz) > 0:
                        k_sc = scores["k"][l, np.asarray(lh)[kh_nz], ku_nz]
                        k_perm = np.argsort(-k_sc, kind="stable")
                        ord_kh, ord_ku = kh_nz[k_perm], ku_nz[k_perm]
                        n_k = len(ord_kh)
                        k_tot_e = (k_ch_e * k_any_k).sum(axis=-1)  # [Hl]
                        step_k = _bisect_step_tol(n_k)
                        lo, hi = 0, n_k
                        best_k = None

                        def _try_btga_k_pool(mid_k: int):
                            kl_try = np.zeros((Hl, D), dtype=bool)
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_any_k, kl_try, ly.B[lh], ly.gamma[lh])
                            kept_e = (k_ch_e * kl_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (k_tot_e + EPS))
                            changed_h = (kl_try != k_any_k).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi, ql_c[hi]] = (gm_comp[hi, ql_c[hi]].astype(np.float64) * float(ratios[hi])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi])
                                if r_h != 1.0:
                                    gm_comp[hi, ql_c[hi]] = (gm_comp[hi, ql_c[hi]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_k is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_k
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2b. Pooled Q units across all live bTGA heads in layer l
                    ly = out.layers[l]
                    q_any_q = ly.q[lh].any(axis=-1)
                    k_any_q = ly.k[lh].any(axis=-1)
                    qh_nz, qu_nz = np.nonzero(q_any_q)
                    if len(qh_nz) > 0:
                        q_sc = scores["q"][l, np.asarray(lh)[qh_nz], qu_nz]
                        q_perm = np.argsort(-q_sc, kind="stable")
                        ord_qh, ord_qu = qh_nz[q_perm], qu_nz[q_perm]
                        n_q = len(ord_qh)
                        q_tot_e = (q_ch_e * q_any_q).sum(axis=-1)
                        step_q = _bisect_step_tol(n_q)
                        lo, hi = 0, n_q
                        best_q = None

                        def _try_btga_q_pool(mid_q: int):
                            ql_try = np.zeros((Hl, D), dtype=bool)
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(ql_try, k_any_q, ly.B[lh], ly.gamma[lh])
                            kept_e = (q_ch_e * ql_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (q_tot_e + EPS))
                            changed_h = (ql_try != q_any_q).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi, ql_c[hi]] = (gm_comp[hi, ql_c[hi]].astype(np.float64) * float(ratios[hi])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi])
                                if r_h != 1.0:
                                    gm_comp[hi, ql_c[hi]] = (gm_comp[hi, ql_c[hi]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bTGA heads (vectorized sort!)
                    ly = out.layers[l]
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    wh_nz, wi_nz, wj_nz = np.nonzero(wire_m)
                    n_b = len(wh_nz)
                    if n_b > 1:
                        b_sc = scores["B"][l, np.asarray(lh)[wh_nz], wi_nz, wj_nz]
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        n_q_before = q_live_b.sum(axis=-1)
                        n_k_before = k_live_b.sum(axis=-1)
                        q_tot_b = (q_ch_e * q_live_b).sum(axis=-1)
                        k_tot_b = (k_ch_e * k_live_b).sum(axis=-1)
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None

                        def _try_btga_b_pool(drop_h: np.ndarray, drop_i: np.ndarray, drop_j: np.ndarray):
                            B_try = ly.B[lh].copy()
                            B_try[drop_h, drop_i, drop_j] = 0.0
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_live_b, k_live_b, B_try, ly.gamma[lh])
                            n_qc = ql_c.sum(axis=-1)
                            n_kc = kl_c.sum(axis=-1)
                            shrunk = (n_qc > 0) & (n_kc > 0) & ((n_qc < n_q_before) | (n_kc < n_k_before))
                            if shrunk.any():
                                cq = np.sqrt(((q_ch_e * ql_c).sum(axis=-1) + EPS) / (q_tot_b + EPS))
                                ck = np.sqrt(((k_ch_e * kl_c).sum(axis=-1) + EPS) / (k_tot_b + EPS))
                                comps = cq * ck
                                if float(np.abs(comps[shrunk] - 1.0).max()) >= 1e-3:
                                    gm_comp = gm_c.copy()
                                    for hi in np.flatnonzero(shrunk).tolist():
                                        gm_comp[hi, ql_c[hi]] = (gm_comp[hi, ql_c[hi]].astype(np.float64) * float(comps[hi])).astype(np.float32)
                                    ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                    if ok_l:
                                        return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                            return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_b >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_btga_b_pool(ord_bh[mid : mid + 1], ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_btga_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_b is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_b
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True
                elif Hl > 0:  # bgdn: per-layer batched conv/SiLU/decay + query-independent WY cache across all Hl heads
                    HlD = Hl * D
                    all_lin = nr_a @ pl_l.W_all_sub.T
                    qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    qkv_conv_out = _silu_f32(_causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub))
                    q_act_full, k_act_all, v_act_all = (
                        t.reshape(B_n, T_n, Hl, D) for t in qkv_conv_out.split(HlD, dim=-1)
                    )
                    q_act_all = q_act_full[:, at_l]  # [B, Tq, Hl, D]
                    sig_g_all = torch.sigmoid(nr_a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D)
                    Wo_all = pl_l.Wo_sub  # [Hl*D, d]
                    decay_all = gdn_decay(raw_a_all, pl_l.A_log_sub, pl_l.dt_bias_sub).transpose(1, 2)  # [B, Hl, T]
                    beta_all = (2.0 * torch.sigmoid(raw_b_all.to(gate_dt))).transpose(1, 2)             # [B, Hl, T]
                    v_h4_all = v_act_all.transpose(1, 2)                                                 # [B, Hl, T, D]
                    for hi, h in enumerate(lh):
                        head_sig_g_bgdn[h] = sig_g_all[:, :, hi]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)  # [Hl, D]
                    kc_any_all = ly.k_conv[lh].any(axis=-1)  # [Hl, D]
                    use_fla_k = (not is_last_only) and r_a.dtype != torch.float64 and should_use_fla_gdn(r_a.device, T_n, D)

                    def _cleanup_bgdn_all(
                        q_m: np.ndarray, k_m: np.ndarray, B_m: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                        ql_o = np.empty_like(q_m)
                        kl_o = np.empty_like(k_m)
                        B_o = np.empty_like(B_m)
                        for hi in range(Hl):
                            ql_o[hi], kl_o[hi], B_o[hi], _ = _cleanup_dead_kq_head(
                                "bgdn", q_m[hi], k_m[hi], B_m[hi], None, qc_any_all[hi], kc_any_all[hi], eye_D
                            )
                        return ql_o, kl_o, B_o

                    def _eval_bgdn_k_layer(
                        ql_all: np.ndarray, kl_all: np.ndarray, B_all: np.ndarray
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        k_a = k_act_all if kl_all.all() else k_act_all * _to_like(kl_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u = l2norm(q_a, EPS)
                        k_u = l2norm(k_a, EPS)
                        B_t = _to_like(B_all, q_u)
                        q_routed = torch.einsum("bthd,hde->bthe", q_u, B_t)
                        if use_fla_k:
                            out_raw_all, _ = fla_gdn_recurrence(
                                q=q_routed,
                                k=k_u,
                                v=v_act_all,
                                scale=inv_sqrt_d,
                                b_logits=raw_b_all,
                                raw_decay=raw_a_all,
                                A_log=pl_l.A_log_sub,
                                dt_bias=pl_l.dt_bias_sub,
                                need_state=False,
                            )
                        else:
                            out_raw_all, _ = gdn_recurrence(
                                (q_routed * inv_sqrt_d).transpose(1, 2),
                                k_u.transpose(1, 2),
                                v_h4_all,
                                None,
                                beta_all,
                                decay_h=decay_all,
                                b_logits=raw_b_all,
                                raw_decay=raw_a_all,
                                A_log=pl_l.A_log_sub,
                                dt_bias=pl_l.dt_bias_sub,
                                last_only=is_last_only,
                            )
                        o_all = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                        aw = (sig_g_all * o_all).reshape(B_n, Tq_n, HlD) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, out_raw_all, aw, lg_l, ev._last_metrics

                    # 2a. Pooled K units across all live bGDN heads (pin top-1 live K per head -> lo=1 invariant)
                    q_any_k = ly.q[lh].any(axis=-1)
                    k_any_k = ly.k[lh].any(axis=-1)
                    pinned_k = np.zeros((Hl, D), dtype=bool)
                    for hi, h in enumerate(lh):
                        au = np.flatnonzero(k_any_k[hi])
                        if len(au) > 0:
                            u_pin = int(au[int(np.argmax(scores["k"][l, h, au]))])
                            pinned_k[hi, u_pin] = True
                    drop_pool_k = k_any_k & (~pinned_k)
                    kh_nz, ku_nz = np.nonzero(drop_pool_k)
                    if len(kh_nz) > 0:
                        k_sc = scores["k"][l, np.asarray(lh)[kh_nz], ku_nz]
                        k_perm = np.argsort(-k_sc, kind="stable")
                        ord_kh, ord_ku = kh_nz[k_perm], ku_nz[k_perm]
                        n_k = len(ord_kh)
                        step_k = _bisect_step_tol(n_k)
                        lo, hi = 0, n_k
                        best_k = None

                        def _try_bgdn_k_pool(mid_k: int):
                            kl_try = pinned_k.copy()
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_any_k, kl_try, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_k_layer(ql_c, kl_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_k is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_k
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Precompute query-independent WY chunk cache ONCE for ALL Hl heads in layer l!
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
                    kl_final = ly.k[lh].any(axis=-1) & kc_any_all
                    k_u_final = l2norm(
                        k_act_all if kl_final.all() else k_act_all * _to_like(kl_final.astype(np.float32), r_a).view(1, 1, Hl, D),
                        EPS,
                    ).transpose(1, 2)  # [B, Hl, T, D]
                    wy_cache_all = gdn_wy_precompute(k_u_final, v_h4_all, decay_all, beta_all, last_only=is_last_only)

                    def _eval_bgdn_qb_layer(
                        ql_all: np.ndarray, B_all: np.ndarray
                    ) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                        q_a = q_act_all if ql_all.all() else q_act_all * _to_like(ql_all.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u = l2norm(q_a, EPS)
                        q_r = torch.matmul(q_u.transpose(1, 2), _to_like(B_all, q_u)) * inv_sqrt_d
                        out_raw_all = gdn_wy_query(q_r, wy_cache_all, last_only=is_last_only)
                        o_all = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                        aw = (sig_g_all * o_all).reshape(B_n, Tq_n, HlD) @ Wo_all
                        ok_l, lg_l = _eval_attn_write(aw)
                        return ok_l, out_raw_all, aw, lg_l, ev._last_metrics

                    # 2b. Pooled Q units across all live bGDN heads (pin top-1 live Q per head -> lo=1 invariant)
                    k_any_q = ly.k[lh].any(axis=-1)
                    q_any_q = ly.q[lh].any(axis=-1)
                    pinned_q = np.zeros((Hl, D), dtype=bool)
                    for hi, h in enumerate(lh):
                        au = np.flatnonzero(q_any_q[hi])
                        if len(au) > 0:
                            u_pin = int(au[int(np.argmax(scores["q"][l, h, au]))])
                            pinned_q[hi, u_pin] = True
                    drop_pool_q = q_any_q & (~pinned_q)
                    qh_nz, qu_nz = np.nonzero(drop_pool_q)
                    if len(qh_nz) > 0:
                        q_sc = scores["q"][l, np.asarray(lh)[qh_nz], qu_nz]
                        q_perm = np.argsort(-q_sc, kind="stable")
                        ord_qh, ord_qu = qh_nz[q_perm], qu_nz[q_perm]
                        n_q = len(ord_qh)
                        step_q = _bisect_step_tol(n_q)
                        lo, hi = 0, n_q
                        best_q = None

                        def _try_bgdn_q_pool(mid_q: int):
                            ql_try = pinned_q.copy()
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(ql_try, k_any_q, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bGDN heads (pin top-1 wire per head; vectorized sort!)
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    pin_w_m = np.zeros_like(wire_m)
                    for hi, h in enumerate(lh):
                        wi_h, wj_h = np.nonzero(wire_m[hi])
                        if len(wi_h) > 0:
                            best_idx = int(np.argmax(scores["B"][l, h, wi_h, wj_h]))
                            pin_w_m[hi, wi_h[best_idx], wj_h[best_idx]] = True
                    drop_wire_m = wire_m & (~pin_w_m)
                    wh_nz, wi_nz, wj_nz = np.nonzero(drop_wire_m)
                    n_b = len(wh_nz)
                    if n_b > 0:
                        b_sc = scores["B"][l, np.asarray(lh)[wh_nz], wi_nz, wj_nz]
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None

                        def _try_bgdn_b_pool(drop_h: np.ndarray, drop_i: np.ndarray, drop_j: np.ndarray):
                            B_try = ly.B[lh].copy()
                            B_try[drop_h, drop_i, drop_j] = 0.0
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_live_b, k_live_b, B_try)
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        if (probe_last or n_b >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_bgdn_b_pool(ord_bh[mid : mid + 1], ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_bgdn_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_b is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_b
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Ensure we have final out_raw for all live heads for zero-recurrence OV bisection below
                    if any(head_out_raw_bgdn[h] is None for h in lh):
                        ly = out.layers[l]
                        ql_f = ly.q[lh].any(axis=-1) & ly.q_conv[lh].any(axis=-1)
                        q_u_f = l2norm(
                            q_act_all if ql_f.all() else q_act_all * _to_like(ql_f.astype(np.float32), r_a).view(1, 1, Hl, D),
                            EPS,
                        )
                        q_r_f = torch.matmul(q_u_f.transpose(1, 2), _to_like(ly.B[lh], q_u_f)) * inv_sqrt_d
                        or_all_f = gdn_wy_query(q_r_f, wy_cache_all, last_only=is_last_only)
                        for hi, h in enumerate(lh):
                            head_out_raw_bgdn[h] = or_all_f[:, :, hi]

                # 3. OV units across layer l (GPU-cached, zero attention / zero recurrence!)
                ly = out.layers[l]
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                if ov_live_m.any():
                    oh_nz, ou_nz = np.nonzero(ov_live_m)
                    ov_sc = scores["ov"][l, oh_nz, ou_nz]
                    ov_perm = np.argsort(-ov_sc, kind="stable")
                    order_ov_h = oh_nz[ov_perm]
                    order_ov_u = ou_nz[ov_perm]
                    order_ov = list(zip(order_ov_h.tolist(), order_ov_u.tolist()))
                    n_ov = len(order_ov)
                    step_ov = _bisect_step_tol(n_ov)
                    lo, hi = 0, n_ov
                    best_ov_res: tuple[int, bool, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]] | None = None

                    if ly.mixer == "btga":
                        act_parts = [
                            head_acts_btga[h] if head_acts_btga[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                            for h in range(H)
                        ]
                        act_ov_l = torch.cat(act_parts, dim=-1)  # [B, Tq, H*D]
                        Wo_l = _to_like(ly.ov[:, :, 2].reshape(H * D, d), r_a)
                        order_cols = (order_ov_h * D + order_ov_u).tolist()
                        act_ov_ord = act_ov_l[..., order_cols]
                        Wo_ord = Wo_l[order_cols]

                        def _try_btga_ov(mid_k: int) -> tuple[bool, torch.Tensor, torch.Tensor, tuple[float, float | None, float | None]]:
                            aw_o = r_a.new_zeros(B_n, Tq_n, d) if mid_k == 0 else (act_ov_ord[..., :mid_k] @ Wo_ord[:mid_k])
                            ok_o, lg_o = _eval_attn_write(aw_o)
                            return ok_o, lg_o, aw_o, ev._last_metrics

                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, lg_o, aw_o, met_o = _try_btga_ov(mid)
                            if ok_o:
                                best_ov_res = (mid, False, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_ov:
                            mid = (lo + hi) // 2
                            if mid == n_ov:
                                hi = mid - 1
                                continue
                            ok_o, lg_o, aw_o, met_o = _try_btga_ov(mid)
                            if ok_o:
                                best_ov_res = (mid, False, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_ov_res is not None:
                            b_mid, _, b_lg, b_aw, b_met = best_ov_res
                            keep_set = set(order_ov[:b_mid])
                            out = _prune_bgdn_ov_layer(out, Run(), l, keep_set, compensate=False)
                            _sync_fast_accept(out, b_lg, b_met, l, site_a, "attn")
                            attn_write_cur = b_aw
                            attn_changed = True
                            kqb_changed = False
                    else:  # bgdn: mask out_raw on GPU + exact RMSNorm_D compensation!
                        out_raw_l = torch.stack(
                            [
                                head_out_raw_bgdn[h] if head_out_raw_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                                for h in range(H)
                            ],
                            dim=2,
                        )  # [B, Tq, H, D]
                        sig_g_l = torch.stack(
                            [
                                head_sig_g_bgdn[h] if head_sig_g_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                                for h in range(H)
                            ],
                            dim=2,
                        )  # [B, Tq, H, D]
                        o_norm_l = F.rms_norm(out_raw_l, (D,), None, EPS)
                        o_sq_mean_ch_np = _np64(o_norm_l.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [H, D] on CPU
                        o_sq_tot_h_np = (o_sq_mean_ch_np * ov_live_m).sum(axis=-1)              # [H] on CPU
                        Wo_hd = _to_like(ly.ov[:, :, 2], r_a)                                   # [H, D, d]
                        ov_w_live = ly.ov[:, :, 2].any(axis=-1)                                 # [H, D]

                        def _try_bgdn_ov(mid_k: int):
                            keep_m = np.zeros((H, D), dtype=bool)
                            if mid_k > 0:
                                keep_m[order_ov_h[:mid_k], order_ov_u[:mid_k]] = True
                            head_surv = (keep_m & ov_w_live).any(axis=-1)  # [H]
                            eff_keep = keep_m & head_surv[:, None]
                            if not eff_keep.any():
                                aw_zero = r_a.new_zeros(B_n, Tq_n, d)
                                ok_o, lg_o = _eval_attn_write(aw_zero)
                                return ok_o, False, lg_o, aw_zero, ev._last_metrics
                            km_t = _to_like(eff_keep.astype(np.float32), out_raw_l)
                            o_m = F.rms_norm(out_raw_l * km_t, (D,), None, EPS).to(r_a.dtype)
                            act_base = sig_g_l * o_m * km_t  # [B, Tq, H, D]
                            dropped_h = (ov_live_m & (~eff_keep)).any(axis=-1) & head_surv
                            if dropped_h.any():
                                kept_e_h_np = (o_sq_mean_ch_np * (ov_live_m & eff_keep)).sum(axis=-1)
                                ratio_h_np = np.sqrt((kept_e_h_np + EPS) / (o_sq_tot_h_np + EPS))
                                scale_h_np = np.where(dropped_h, ratio_h_np, 1.0).astype(np.float32)
                                scale_h = _to_like(scale_h_np, r_a)
                                aw_comp = (act_base * scale_h.view(1, 1, H, 1)).reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                                ok_c, lg_c = _eval_attn_write(aw_comp)
                                if ok_c:
                                    return True, True, lg_c, aw_comp, ev._last_metrics
                                if float(np.abs(ratio_h_np[dropped_h] - 1.0).max()) < 1e-3:
                                    return False, False, None, None, None
                            aw_raw = act_base.reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                            ok_r, lg_r = _eval_attn_write(aw_raw)
                            return ok_r, False, lg_r, aw_raw, ev._last_metrics

                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov(mid)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                best_ov_res = (mid, comp_o, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while (hi - lo + 1) >= step_ov:
                            mid = (lo + hi) // 2
                            if mid == n_ov:
                                hi = mid - 1
                                continue
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov(mid)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                best_ov_res = (mid, comp_o, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_ov_res is not None:
                            b_mid, b_comp, b_lg, b_aw, b_met = best_ov_res
                            keep_set = set(order_ov[:b_mid])
                            run_fake = Run(layers=[{"o": o_norm_l} if idx_l == l else {} for idx_l in range(L)])
                            out = _prune_bgdn_ov_layer(out, run_fake, l, keep_set, compensate=b_comp)
                            _sync_fast_accept(out, b_lg, b_met, l, site_a, "attn")
                            attn_write_cur = b_aw
                            attn_changed = True
                            kqb_changed = False

                if kqb_changed:
                    attn_changed = True
                    _mark_dirty(l, "attn")

                if attn_changed:
                    dirty_resid = True

            # Step state forward past L{l} attn locally (ZERO full-suffix ensure_run!)
            if use_br:
                cp_after_attn = attn_write_cur if opens else (br_partial_cur[:, at_l] + attn_write_cur)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at_l] + attn_write_cur
        elif _mixer_alive(out.layers[l]):
            assert run_cur is not None
            nr_a = _norm_resid(run_cur, site_a) if out.layers[l].mixer == "btga" else None
            # Fallback path for custom non-_BoundOk callables
            for h in range(H):
                ly = out.layers[l]
                if not _head_alive(ly, h):
                    continue

                # 2a. K units
                alive_k = np.flatnonzero(ly.k[h].any(axis=-1)).tolist()
                if alive_k:
                    order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                    step_k = _bisect_step_tol(len(order_k))
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_k), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if (probe_last or len(order_k) >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_k:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2b. Q units
                ly = out.layers[l]
                alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                if alive_q:
                    order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                    step_q = _bisect_step_tol(len(order_q))
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_q), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if (probe_last or len(order_q) >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_q:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2c. Individual B_h[i, j] wires (vectorized sort)
                ly = out.layers[l]
                q_live_b = ly.q[h].any(axis=-1)
                k_live_b = ly.k[h].any(axis=-1)
                wi_nz, wj_nz = np.nonzero((ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :])
                if len(wi_nz) > 1:
                    b_sc = scores["B"][l, h, wi_nz, wj_nz]
                    b_perm = np.argsort(-b_sc, kind="stable")
                    ord_bi, ord_bj = wi_nz[b_perm], wj_nz[b_perm]
                    n_b = len(ord_bi)
                    step_b = _bisect_step_tol(n_b)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), n_b, out
                    n_q_before = int(q_live_b.sum())
                    n_k_before = int(k_live_b.sum())
                    qs_sq_b = ks_sq_b = None
                    if ly.mixer == "btga" and nr_a is not None:
                        qs_sq_b = F.silu(nr_a[:, at_l] @ _to_like(ly.q[h], nr_a).T).pow(2)
                        ks_sq_b = F.silu(nr_a @ _to_like(ly.k[h], nr_a).T).pow(2)

                    def _try_b_drop(drop_i: np.ndarray, drop_j: np.ndarray) -> Listing | None:
                        c_raw = out.copy(layers={l}, copy_io=False)
                        c_ly = c_raw.layers[l]
                        c_ly.B[h, drop_i, drop_j] = 0.0
                        _cleanup_dead_kq(c_ly, h)
                        if ly.mixer == "btga" and qs_sq_b is not None and ks_sq_b is not None:
                            keep_q = np.flatnonzero(c_ly.q[h].any(axis=-1)).tolist()
                            keep_k = np.flatnonzero(c_ly.k[h].any(axis=-1)).tolist()
                            if keep_q and keep_k and (len(keep_q) < n_q_before or len(keep_k) < n_k_before):
                                cq = float(torch.sqrt((qs_sq_b[..., keep_q].sum(-1).mean() / D + EPS) / (qs_sq_b.mean() + EPS)).item())
                                ck = float(torch.sqrt((ks_sq_b[..., keep_k].sum(-1).mean() / D + EPS) / (ks_sq_b.mean() + EPS)).item())
                                comp = cq * ck
                                if abs(comp - 1.0) > 1e-4:
                                    c_comp = c_raw.copy(layers={l}, copy_io=False)
                                    c_comp.layers[l].gamma[h, keep_q] = (
                                        c_comp.layers[l].gamma[h, keep_q].astype(np.float64) * comp
                                    ).astype(np.float32)
                                    if _ok(ok_fn, c_comp, start_site=site_a, edit_layer=l):
                                        return c_comp
                        if _ok(ok_fn, c_raw, start_site=site_a, edit_layer=l):
                            return c_raw
                        return None

                    if (probe_last or n_b >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        accepted = _try_b_drop(ord_bi[mid : mid + 1], ord_bj[mid : mid + 1])
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_b:
                        mid = (lo + hi) // 2
                        accepted = _try_b_drop(ord_bi[mid:], ord_bj[mid:])
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

            # 3. OV units across layer l (fallback)
            ly = out.layers[l]
            if ly.ov.any() or (ly.mixer == "bgdn" and ly.v_conv.any()):
                run_ov = _get_run(ok_fn, out, x) if (ly.mixer == "bgdn" and kqb_changed) else run_cur
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                oh_nz, ou_nz = np.nonzero(ov_live_m)
                ov_perm = np.argsort(-scores["ov"][l, oh_nz, ou_nz], kind="stable")
                order_ov = list(zip(oh_nz[ov_perm].tolist(), ou_nz[ov_perm].tolist()))
                step_ov = _bisect_step_tol(len(order_ov))
                lo, hi, best_cand = 0, len(order_ov), out
                ov_comps = (True, False) if ly.mixer == "bgdn" else (False,)
                if (probe_last or len(order_ov) >= 16) and hi - lo >= 2:
                    mid = hi - 1
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = hi + 1
                while (hi - lo + 1) >= step_ov:
                    mid = (lo + hi) // 2
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    attn_changed = True

            # Fallback refresh only when not backed by _FastEval
            if attn_changed and ((M > 0 and out.layers[l].mlp.any()) or l + 1 < L):
                run_cur = _get_run(ok_fn, out, x)

        # 2. MLP units in layer l (bottom-up: sees post-attn-pruned residual stream!)
        ly = out.layers[l]
        mlp_changed = False
        if M > 0:
            site_m = f"L{l} mlp"
            next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
            if ev is not None:
                if not ly.mlp.any():
                    if use_br and closes_l:
                        assert br_partial_cur is not None
                        br_banks_cur = [*br_banks_cur, br_partial_cur]
                        br_partial_cur = None
                else:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    if use_br:
                        if not dirty_resid and run_cur is not None:
                            r_m = run_cur.resid[site_m]
                            if r_m.device != ev.device or r_m.dtype != ev.dtype:
                                r_m = r_m.to(device=ev.device, dtype=ev.dtype)
                        else:
                            r_m = _route_br_sublayer(
                                br_banks_cur,
                                br_partial_cur,
                                pl_l.mlp_router_q_acc if pl_l.mlp_router_q_acc is not None else pl_l.mlp_router_q,
                                pl_l.mlp_router_b,
                                at_l,
                            )
                    else:
                        assert r_cur is not None
                        r_m = r_cur

                    alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                    order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
                    n_m = len(order)
                    step_m = _bisect_step_tol(n_m)
                    Wd_ord = _to_like(ly.mlp[order, 2], r_m)
                    if not dirty_resid and run_cur is not None:
                        act_ord = run_cur.layers[l]["mlp"][..., order]
                        mlp_write_orig = run_cur.layers[l]["mlp write"]
                    else:
                        nr_m = F.rms_norm(r_m, (d,), None, EPS)
                        W_gu_ord = _to_like(np.concatenate([ly.mlp[order, 0], ly.mlp[order, 1]], axis=0), r_m)
                        g_m, u_m = (nr_m @ W_gu_ord.T).split(n_m, dim=-1)
                        act_ord = F.silu(g_m) * u_m
                        mlp_write_orig = act_ord @ Wd_ord

                    def _eval_mlp_write(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                        if use_br:
                            assert br_partial_cur is not None
                            cand_cp = br_partial_cur + cand_mw
                            if closes_l:
                                return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                            return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                        return ev.check_from_resid(r_m + cand_mw, next_site_m, frac=frac)

                    lo, hi = 0, n_m
                    best_mid: int | None = None
                    best_lg_m: torch.Tensor | None = None
                    best_mw_m: torch.Tensor | None = None
                    best_met_m: tuple[float, float | None, float | None] | None = None

                    def _try_mlp_mid(mid_k: int):
                        mw_c = r_m.new_zeros(r_m.shape) if mid_k == 0 else (act_ord[..., :mid_k] @ Wd_ord[:mid_k])
                        ok_m, lg_m = _eval_mlp_write(mw_c)
                        return ok_m, lg_m, mw_c, ev._last_metrics

                    if (probe_last or n_m >= 16) and hi - lo >= 2:
                        mid = hi - 1
                        ok_m, lg_m, mw_m, met_m = _try_mlp_mid(mid)
                        if ok_m:
                            best_mid, best_lg_m, best_mw_m, best_met_m = mid, lg_m, mw_m, met_m
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while (hi - lo + 1) >= step_m:
                        mid = (lo + hi) // 2
                        if mid == n_m:
                            hi = mid - 1
                            continue
                        ok_m, lg_m, mw_m, met_m = _try_mlp_mid(mid)
                        if ok_m:
                            best_mid, best_lg_m, best_mw_m, best_met_m = mid, lg_m, mw_m, met_m
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_mid is not None and best_lg_m is not None and best_mw_m is not None and best_met_m is not None:
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].mlp[order[best_mid:]] = 0.0
                        out = c
                        _sync_fast_accept(out, best_lg_m, best_met_m, l, site_m, "mlp")
                        mlp_write_cur = best_mw_m
                        mlp_changed = True
                        dirty_resid = True
                    else:
                        mlp_write_cur = mlp_write_orig

                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mlp_write_cur
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mlp_write_cur
            elif ly.mlp.any():
                alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
                step_m = _bisect_step_tol(len(order))
                lo, hi, best_cand = 0, len(order), out
                if (probe_last or len(order) >= 16) and hi - lo >= 2:
                    mid = hi - 1
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = hi + 1
                while (hi - lo + 1) >= step_m:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid:]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                    mlp_changed = True

                # Fallback refresh only when not backed by _FastEval
                if mlp_changed and l + 1 < L:
                    run_cur = _get_run(ok_fn, out, x)

    if ev is not None:
        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, out, logits_only=True)
            ev._io_ref = (out, ev.cur_prep)
        if earliest_edit_site is not None and ev.cur_run is not None:
            si = ev.order[earliest_edit_site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    # Extended Stage 2b passes covering ALL remaining components:
    # 1. bGDN unqueried-K ballast, alpha/beta control pruning, and per-tap conv pruning.
    out = _prune_bgdn_controls_and_convs(out, x, ok_fn)
    # 2. Mild mean-write absorption (mean ablation) fallback for surviving low-RelP units/heads.
    out = _drop_units_with_mean_absorb(out, x, scores, ok_fn)
    return out


def _prune_bgdn_controls_and_convs(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Prune bGDN-specific controls and conv taps across all live bGDN layers:
    - unqueried K ballast channels (live K whose B_h column is all-zero),
    - `a_read` -> 0 / `alpha = 1` (`dt_bias = -25`) and `b_read` -> 0 (`beta = 1`),
    - per-tap pruning of non-dominant taps across `q_conv`, `k_conv`, `v_conv` via bisection.
    """
    out = lst
    for l, ly in enumerate(out.layers):
        if ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"

        # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0)
        unq_list: list[tuple[int, int]] = []
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            q_live = ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)
            k_live = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
            if not k_live.any():
                continue
            B_eff = ly.B[h][q_live] if q_live.any() else np.zeros((0, D), dtype=np.float32)
            k_queried = B_eff.any(axis=0) if B_eff.size else np.zeros(D, dtype=bool)
            for j in np.flatnonzero(k_live & ~k_queried).tolist():
                unq_list.append((h, j))
        if unq_list:
            # Try dropping all unqueried K ballast at once, else individually
            c = out.copy(layers={l}, copy_io=False)
            for h, j in unq_list:
                _zero_k_unit(c.layers[l], h, j)
                _cleanup_dead_kq(c.layers[l], h)
            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
            else:
                for h, j in unq_list:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_k_unit(c.layers[l], h, j)
                    _cleanup_dead_kq(c.layers[l], h)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

        # 2. bGDN alpha / beta control pruning (only snap alpha->1 when alpha is actually near 1,
        # never turning a stateless alpha~0 conv shift into alpha=1!)
        run_ctrl = _get_run(ok_fn, out, x)
        alpha_l = run_ctrl.layers[l].get("alpha")
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            a_mean = float(alpha_l[..., h].float().mean().item()) if alpha_l is not None else 0.5
            if a_mean > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                # Snap near-1 accumulator to exact alpha=1 (`a_read=0, A_log=0, dt_bias=-25`)
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].a_read[h] = 0.0
                c.layers[l].A_log[h] = np.float32(0.0)
                c.layers[l].dt_bias[h] = np.float32(-25.0)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    continue
            if a_mean < 0.05 and ly.a_read[h].any():
                # Snap near-0 stateless head to exact constant alpha~0 (`a_read=0, A_log=0, dt_bias=10`)
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].a_read[h] = 0.0
                c.layers[l].A_log[h] = np.float32(0.0)
                c.layers[l].dt_bias[h] = np.float32(10.0)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    continue
            if ly.a_read[h].any():
                # Try dropping a_read -> 0 while keeping constant A_log / dt_bias
                c2 = out.copy(layers={l}, copy_io=False)
                c2.layers[l].a_read[h] = 0.0
                if _ok(ok_fn, c2, start_site=site_a, edit_layer=l):
                    out = c2
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
            if ly.b_read[h].any():
                # Try beta = 1.0 (b_read = 0 -> omitted from .etaoin)
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].b_read[h] = 0.0
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

        # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv (keep dominant tap per channel)
        if out.conv_size > 1:
            taps: list[tuple[float, str, int, int, int]] = []
            for attr, live_fn in (
                ("q_conv", lambda h_i, c_i: bool(ly.q[h_i, c_i].any())),
                ("k_conv", lambda h_i, c_i: bool(ly.k[h_i, c_i].any())),
                ("v_conv", lambda h_i, c_i: bool(ly.ov[h_i, c_i, 1].any())),
            ):
                arr = getattr(ly, attr)
                for h in range(H):
                    if not _head_alive(ly, h):
                        continue
                    for c_i in range(D):
                        if not live_fn(h, c_i):
                            continue
                        row = arr[h, c_i]
                        nz = np.flatnonzero(row)
                        if len(nz) <= 1:
                            continue
                        dom = int(nz[np.argmax(np.abs(row[nz]))])
                        rn = float(np.linalg.norm(row)) + EPS
                        for t_i in nz.tolist():
                            if t_i == dom:
                                continue
                            taps.append((float(abs(row[t_i])) / rn, attr, h, c_i, t_i))
            if taps:
                taps.sort(key=lambda it: it[0])  # smallest relative tap first
                n_t = len(taps)
                lo, hi, best_k = 1, n_t, 0
                best_c = out
                while lo <= hi:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c_ly = c.layers[l]
                    for _, attr, h, c_i, t_i in taps[:mid]:
                        getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        best_k = mid
                        best_c = c
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best_k > 0:
                    out = best_c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)

    return out


def _drop_units_with_mean_absorb(
    lst: Listing,
    x: torch.Tensor,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    max_trials_per_sublayer: int = 12,
) -> Listing:
    """Mild mean-write absorption (mean ablation) when raw zero-ablation fails:
    attempts to drop surviving low-RelP OV units, MLP units, and heads by absorbing their
    calibration mean write `delta_mean` into (a) a nearly-constant surviving unit in the same
    sublayer, (b) `embed` / `val_bias` / `pos`, or (c) final-layer `reads[:, one_slot]`.
    """
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    run = _get_run(ok_fn, out, x)
    one_slot = _constant_anchor_slot(run, d)

    def _try_absorb_candidate(
        cur: Listing,
        base_drop: Listing,
        l_idx: int,
        sub: str,
        delta_mean: np.ndarray,
        cur_run: Run,
    ) -> Listing | None:
        if float(np.linalg.norm(delta_mean)) < 1e-4:
            return None
        site = f"L{l_idx} {sub}"
        c_ly = base_drop.layers[l_idx]

        # Target (a): absorb into a surviving nearly-constant unit in the SAME sublayer
        if sub == "attn" and _mixer_alive(c_ly) and "ov" in cur_run.layers[l_idx]:
            ov_act = cur_run.layers[l_idx]["ov"]
            H_l, D_l = c_ly.heads, c_ly.head_dim
            best_carrier: tuple[float, int, int, float] | None = None
            for h_i in range(H_l):
                for u_i in range(D_l):
                    if not c_ly.ov[h_i, u_i, 2].any():
                        continue
                    a_u = ov_act[..., h_i * D_l + u_i].reshape(-1).float()
                    mu = float(a_u.mean().item())
                    sd = float(a_u.std().item())
                    if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                        rel = sd / abs(mu)
                        if best_carrier is None or rel < best_carrier[0]:
                            best_carrier = (rel, h_i, u_i, mu)
            if best_carrier is not None:
                _, ch, cu, cmu = best_carrier
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].ov[ch, cu, 2] = (
                    cand.layers[l_idx].ov[ch, cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        if sub == "mlp" and M > 0 and c_ly.mlp[:, 2].any() and "mlp" in cur_run.layers[l_idx]:
            m_act = cur_run.layers[l_idx]["mlp"]
            best_m: tuple[float, int, float] | None = None
            for u_i in range(M):
                if not c_ly.mlp[u_i, 2].any():
                    continue
                a_u = m_act[..., u_i].reshape(-1).float()
                mu = float(a_u.mean().item())
                sd = float(a_u.std().item())
                if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                    rel = sd / abs(mu)
                    if best_m is None or rel < best_m[0]:
                        best_m = (rel, u_i, mu)
            if best_m is not None:
                _, cu, cmu = best_m
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].mlp[cu, 2] = (
                    cand.layers[l_idx].mlp[cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        # Target (b): absorb into constant input bias (`embed[:]`, `val_bias`, or `pos[:]`)
        if cur.vocab is not None:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.embed = (cand.embed.astype(np.float64) + delta_mean[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.val_bias is not None:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.val_bias = (cand.val_bias.astype(np.float64) + delta_mean).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.pos_embed and cur.pos is not None:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.pos = (cand.pos.astype(np.float64) + delta_mean[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand

        # Target (c): final-layer readout `one_slot` logit-bias absorption
        has_down = any(
            _mixer_alive(cur.layers[ll]) or (M > 0 and cur.layers[ll].mlp[:, 2].any())
            for ll in range(l_idx + 1, L)
        )
        if sub == "attn" and M > 0 and cur.layers[l_idx].mlp[:, 2].any():
            has_down = True
        if not has_down and one_slot is not None and "output" in cur_run.resid:
            nr_out = _norm_resid(cur_run, "output")
            nr_one = float(nr_out[..., one_slot].mean().item())
            if abs(nr_one) >= 0.05:
                r_out = cur_run.resid["output"].reshape(-1, d).float()
                rms_mean = float(torch.sqrt(r_out.square().mean(dim=-1) + EPS).mean().item())
                if rms_mean > 1e-4:
                    d_logits = (delta_mean / rms_mean) @ cur.reads.astype(np.float64).T
                    cand = base_drop.copy(layers=set(), copy_io=True)
                    cand.reads[:, one_slot] = (
                        cand.reads[:, one_slot].astype(np.float64) + d_logits / nr_one
                    ).astype(np.float32)
                    if _ok(ok_fn, cand):
                        _accept(ok_fn, cand)
                        return cand
        return None

    for l in range(L):
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        # 1. Surviving OV units (lowest-RelP first)
        if _mixer_alive(ly) and "ov" in run.layers[l]:
            ov_act = run.layers[l]["ov"]
            live_ov = [
                (float(scores["ov"][l, h, u]), h, u)
                for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any()
            ]
            live_ov.sort(key=lambda it: it[0])
            for _, h, u in live_ov[:max_trials_per_sublayer]:
                if not out.layers[l].ov[h, u, 2].any():
                    continue
                mu_act = float(ov_act[..., h * D + u].reshape(-1).float().mean().item())
                delta_mu = mu_act * out.layers[l].ov[h, u, 2].astype(np.float64)
                if float(np.linalg.norm(delta_mu)) < 1e-4:
                    continue
                if ly.mixer == "btga":
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_ov_unit(c_drop.layers[l], h, u)
                    if not _head_alive(c_drop.layers[l], h):
                        _zero_head(c_drop.layers[l], h)
                else:
                    keep_ov = {
                        (hh, uu) for hh in range(H) for uu in range(D)
                        if (hh != h or uu != u) and out.layers[l].ov[hh, uu, 2].any()
                    }
                    c_drop = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                accepted = _try_absorb_candidate(out, c_drop, l, "attn", delta_mu, run)
                if accepted is not None:
                    out = accepted
                    run = _get_run(ok_fn, out, x)
                    ov_act = run.layers[l].get("ov", ov_act)

        # 2. Surviving MLP units (lowest-RelP first)
        if M > 0 and out.layers[l].mlp[:, 2].any() and "mlp" in run.layers[l]:
            m_act = run.layers[l]["mlp"]
            live_m = [
                (float(scores["mlp"][l, u]), u)
                for u in range(M) if out.layers[l].mlp[u, 2].any()
            ]
            live_m.sort(key=lambda it: it[0])
            for _, u in live_m[:max_trials_per_sublayer]:
                if not out.layers[l].mlp[u, 2].any():
                    continue
                mu_act = float(m_act[..., u].reshape(-1).float().mean().item())
                delta_mu = mu_act * out.layers[l].mlp[u, 2].astype(np.float64)
                if float(np.linalg.norm(delta_mu)) < 1e-4:
                    continue
                c_drop = out.copy(layers={l}, copy_io=False)
                c_drop.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_drop, l, "mlp", delta_mu, run)
                if accepted is not None:
                    out = accepted
                    run = _get_run(ok_fn, out, x)
                    m_act = run.layers[l].get("mlp", m_act)

    return out


# --- Stage 3a: snap units (single owner of constant-open / constant-Q / always-closed criteria) --

def _stage_snap_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3a:
    1. Always-closed OV (`sigmoid(g) < 0.02`) & MLP (`g < -6.0`) units -> 0.
    2. Always-closed K/Q (`pre < -6.0`) and (for bTGA) key-constant K channels -> 0.
    3. Constant-open OV gates -> 1-term `one_slot`.
    4. Constant-gate MLP units -> 1-term `one_slot`.
    5. Constant-Q bTGA queries -> 1-term `one_slot`.
    6. bGDN constant `alpha` (fold mean into `dt_bias`, zero `a_read`), constant `beta`
       (zero `b_read` if `~1`, else 1-term `one_slot`), and near-lag-0 depthwise conv snapping.
    """
    init_out = out = lst
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    # 1. Always-closed OV & MLP units -> 0 (vectorized per layer; RMSNorm_D compensation on bGDN OV)
    c = out.copy(copy_io=False)
    c_comp = out.copy(copy_io=False)
    has_bgdn_closed = False
    n_closed = 0
    first_closed_site: str | None = None
    closed_layers: dict[int, str] = {}
    for l, ly in enumerate(c.layers):
        H, D = ly.heads, ly.head_dim
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        if ly.ov.any():
            live_ov = [(h, u) for h in range(H) for u in range(D) if ly.ov[h, u].any()]
            if live_ov:
                Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in live_ov], axis=0), nr_a)
                gp_all = nr_a[:, at] @ Wg.T  # [B, Tq, K]
                gmax = _np32(torch.sigmoid(gp_all).amax(dim=(0, 1)))
                closed_in_l: set[tuple[int, int]] = set()
                for idx, (h, u) in enumerate(live_ov):
                    if float(gmax[idx]) < 0.02:
                        _zero_ov_unit(ly, h, u)
                        closed_in_l.add((h, u))
                        n_closed += 1
                        if first_closed_site is None:
                            first_closed_site = f"L{l} attn"
                for h in range(H):
                    if not _head_alive(ly, h):
                        _zero_head(ly, h)
                if closed_in_l:
                    closed_layers[l] = "attn"
                    keep_ov = {
                        (h, u) for h in range(H) for u in range(D)
                        if (h, u) not in closed_in_l
                        and (out.layers[l].ov[h, u].any() or (ly.mixer == "bgdn" and out.layers[l].v_conv[h, u].any()))
                    }
                    c_comp.layers[l] = _prune_bgdn_ov_layer(c_comp, run, l, keep_ov, compensate=(ly.mixer == "bgdn")).layers[l]
                    if ly.mixer == "bgdn":
                        has_bgdn_closed = True
        if M > 0 and ly.mlp.any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            live_m = [u for u in range(M) if ly.mlp[u].any()]
            if live_m:
                Wg_m = _to_like(ly.mlp[live_m, 0], nr_m)
                gmax_m = _np32((nr_m @ Wg_m.T).amax(dim=(0, 1)))
                closed_m = False
                for idx, u in enumerate(live_m):
                    if float(gmax_m[idx]) < -6.0:
                        ly.mlp[u] = 0.0
                        c_comp.layers[l].mlp[u] = 0.0
                        n_closed += 1
                        closed_m = True
                        if first_closed_site is None:
                            first_closed_site = f"L{l} mlp"
                if closed_m:
                    closed_layers[l] = "both" if l in closed_layers else "mlp"
    if n_closed > 0:
        if has_bgdn_closed and _ok(ok_fn, c_comp, start_site=first_closed_site, edit_layers=closed_layers):
            out = c_comp
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif _ok(ok_fn, c, start_site=first_closed_site, edit_layers=closed_layers):
            out = c
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only)
    for l in range(L):
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            alive_k = [u for u in range(D) if ly.k[h, u].any()]
            if alive_k:
                drop_k: set[int] = set()
                if ly.mixer == "btga":
                    Wk = _to_like(ly.k[h, alive_k], nr_a)
                    k_pre_all = nr_a @ Wk.T
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    ks_all = F.silu(k_pre_all)
                    k_rms_all = _np32(ks_all.pow(2).mean(dim=(0, 1)).sqrt())
                    if ks_all.shape[1] > 1:
                        k_seq_std_all = _np32(ks_all.std(dim=1).pow(2).mean(dim=0).sqrt())
                    else:
                        k_seq_std_all = np.zeros(len(alive_k))
                    for idx, u in enumerate(alive_k):
                        if float(kmax[idx]) < -6.0:
                            drop_k.add(u)
                        elif float(k_rms_all[idx]) > 1e-8 and float(k_seq_std_all[idx]) < 0.02 * float(k_rms_all[idx]):
                            drop_k.add(u)
                else:
                    k_lin = nr_a @ _to_like(ly.k[h], nr_a).T
                    k_pre_all = _causal_depthwise_conv(k_lin, _to_like(ly.k_conv[h], nr_a))
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    for u in alive_k:
                        if float(kmax[u]) < -6.0:
                            drop_k.add(u)
                if drop_k:
                    keep_k = [u for u in alive_k if u not in drop_k]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_k_head(out, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            break

            alive_q = [u for u in range(D) if ly.q[h, u].any()]
            if alive_q:
                drop_q: set[int] = set()
                if ly.mixer == "btga":
                    Wq = _to_like(ly.q[h, alive_q], nr_a)
                    qmax = _np32((nr_a[:, at] @ Wq.T).amax(dim=(0, 1)))
                    for idx, u in enumerate(alive_q):
                        if float(qmax[idx]) < -6.0:
                            drop_q.add(u)
                else:
                    q_lin = nr_a @ _to_like(ly.q[h], nr_a).T
                    q_pre_all = _causal_depthwise_conv(q_lin, _to_like(ly.q_conv[h], nr_a))[:, at]
                    qmax = _np32(q_pre_all.amax(dim=(0, 1)))
                    for u in alive_q:
                        if float(qmax[u]) < -6.0:
                            drop_q.add(u)
                if drop_q:
                    keep_q = [u for u in alive_q if u not in drop_q]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_q_head(out, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            break

    run = _get_run(ok_fn, out, x)

    # 3. Constant-open OV gates -> 1-term one_slot
    if one_slot is not None:
        ov_snaps: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_ov = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.ov[h, u, 2].any() and not _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if not cand_ov:
                continue
            Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in cand_ov], axis=0), nr_a)
            gp = nr_a[:, at] @ Wg.T
            g = torch.sigmoid(gp)
            g_mu = _np32(g.mean(dim=(0, 1)))
            g_sd = _np32(g.reshape(-1, len(cand_ov)).std(dim=0))
            gp_mu = _np32(gp.mean(dim=(0, 1)))
            for idx, (h, u) in enumerate(cand_ov):
                if float(g_mu[idx]) > 0.90 and float(g_sd[idx]) < 0.03:
                    ov_snaps.setdefault((l, h), []).append((u, float(gp_mu[idx]) / nr_one))
        if ov_snaps:
            ov_ls = {l for l, _ in ov_snaps}
            min_l = min(ov_ls)
            c = out.copy(layers=ov_ls, copy_io=False)
            for (l, h), items in ov_snaps.items():
                for u, val in items:
                    c.layers[l].ov[h, u, 0] = 0.0
                    c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn", edit_layers={l: "attn" for l in ov_ls}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")
            else:
                for (l, h), items in ov_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].ov[h, u, 0] = 0.0
                        c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        # 4. Constant-gate MLP units -> 1-term one_slot
        mlp_snaps: dict[int, list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            if M == 0 or not ly.mlp.any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_m = [
                u for u in range(M)
                if ly.mlp[u].any() and not _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if not cand_m:
                continue
            Wg_m = _to_like(ly.mlp[cand_m, 0], nr_m)
            gp = (nr_m @ Wg_m.T).reshape(-1, len(cand_m))
            mu_all = _np32(gp.mean(dim=0))
            sd_all = _np32(gp.std(dim=0))
            for idx, u in enumerate(cand_m):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 1.5 and sd < 0.03 * mu:
                    mlp_snaps.setdefault(l, []).append((u, mu / nr_one))
        if mlp_snaps:
            min_l = min(mlp_snaps)
            c = out.copy(layers=set(mlp_snaps), copy_io=False)
            for l, items in mlp_snaps.items():
                for u, val in items:
                    c.layers[l].mlp[u, 0] = 0.0
                    c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} mlp", edit_layers={l: "mlp" for l in mlp_snaps}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} mlp")
            else:
                for l, items in mlp_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].mlp[u, 0] = 0.0
                        c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} mlp", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)

        # 5. Constant-Q channels on bTGA layers (`key`-only score factors) -> 1-term one_slot
        q_snaps: list[tuple[int, int, int, float]] = []
        for l, ly in enumerate(out.layers):
            if ly.mixer != "btga":
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_q = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.q[h, u].any() and not _is_snapped_open_gate(ly.q[h, u], one_slot, nr_one)
            ]
            if not cand_q:
                continue
            Wq = _to_like(np.stack([ly.q[h, u] for h, u in cand_q], axis=0), nr_a)
            qp = (nr_a[:, at] @ Wq.T).reshape(-1, len(cand_q))
            mu_all = _np32(qp.mean(dim=0))
            sd_all = _np32(qp.std(dim=0))
            for idx, (h, u) in enumerate(cand_q):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 0.5 and sd < 0.03 * mu:
                    q_snaps.append((l, h, u, mu / nr_one))
        if q_snaps:
            ls = {l for l, _, _, _ in q_snaps}
            min_l = min(ls)
            c = out.copy(layers=ls, copy_io=False)
            for l, h, u, val in q_snaps:
                c.layers[l].q[h, u] = 0.0
                c.layers[l].q[h, u, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn", edit_layers={l: "attn" for l in ls}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")

    # 6. bGDN control & depthwise conv snapping
    if any(ly.mixer == "bgdn" for ly in out.layers):
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if ly.mixer != "bgdn":
                continue
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            nr_a = _norm_resid(run, site_a)
            nr_one = float(nr_a[..., one_slot].mean().item()) if one_slot is not None else 0.0
            alpha_l = run.layers[l]["alpha"]
            beta_l = run.layers[l]["beta"]

            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                # 6a. Constant alpha -> fold mean(raw_a) into dt_bias and zero a_read
                if ly.a_read[h].any() and float(alpha_l[:, :, h].std().item()) < 0.01:
                    raw_a_mu = float((nr_a @ _to_like(ly.a_read[h], nr_a)).mean().item())
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].a_read[h] = 0.0
                    c.layers[l].dt_bias[h] = np.float32(float(c.layers[l].dt_bias[h]) + raw_a_mu)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

                # 6b. Constant beta -> 0 (exact beta = 1) or 1-term one_slot
                if ly.b_read[h].any() and float(beta_l[:, :, h].std().item()) < 0.01:
                    b_mu = float(beta_l[:, :, h].mean().item())
                    snapped_b = False
                    if abs(b_mu - 1.0) < 0.05:
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].b_read[h] = 0.0
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            snapped_b = True
                    if not snapped_b and one_slot is not None and abs(nr_one) >= 0.05:
                        if int(np.count_nonzero(ly.b_read[h])) > 1:
                            raw_b_mu = float((nr_a @ _to_like(ly.b_read[h], nr_a)).mean().item())
                            c = out.copy(layers={l}, copy_io=False)
                            c.layers[l].b_read[h] = 0.0
                            c.layers[l].b_read[h, one_slot] = np.float32(raw_b_mu / nr_one)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]

            # 6c. General single-tap lag-k depthwise conv snapping (any dominant tap, not just lag-0!)
            if out.conv_size > 1:
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                n_csnap = 0
                for conv_arr in (c_ly.q_conv, c_ly.k_conv, c_ly.v_conv):
                    abs_c = np.abs(conv_arr)
                    dom_idx = np.argmax(abs_c, axis=-1)  # [H, D]
                    dom_val = np.take_along_axis(abs_c, dom_idx[..., None], axis=-1)[..., 0]
                    tot_sq = np.square(conv_arr.astype(np.float64)).sum(axis=-1)
                    other_norm = np.sqrt(np.maximum(0.0, tot_sq - np.square(dom_val.astype(np.float64))))
                    n_nz = np.count_nonzero(conv_arr, axis=-1)
                    snap_m = (n_nz > 1) & (dom_val > 0.0) & (other_norm < 0.25 * dom_val)
                    if snap_m.any():
                        hs, ds = np.nonzero(snap_m)
                        for hi_s, di_s in zip(hs.tolist(), ds.tolist()):
                            j_dom = int(dom_idx[hi_s, di_s])
                            val_dom = conv_arr[hi_s, di_s, j_dom]
                            conv_arr[hi_s, di_s] = 0.0
                            conv_arr[hi_s, di_s, j_dom] = val_dom
                        n_csnap += len(hs)
                if n_csnap > 0:
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                    else:
                        # Per-head fallback so one sensitive head does not block clean heads
                        for h_s in range(H):
                            if not _head_alive(ly, h_s):
                                continue
                            c2 = out.copy(layers={l}, copy_io=False)
                            c2_ly = c2.layers[l]
                            n_hs = 0
                            for conv_arr in (c2_ly.q_conv, c2_ly.k_conv, c2_ly.v_conv):
                                abs_c = np.abs(conv_arr[h_s])
                                dom_idx = np.argmax(abs_c, axis=-1)
                                dom_val = np.take_along_axis(abs_c, dom_idx[..., None], axis=-1)[..., 0]
                                tot_sq = np.square(conv_arr[h_s].astype(np.float64)).sum(axis=-1)
                                other_norm = np.sqrt(np.maximum(0.0, tot_sq - np.square(dom_val.astype(np.float64))))
                                n_nz = np.count_nonzero(conv_arr[h_s], axis=-1)
                                snap_m = (n_nz > 1) & (dom_val > 0.0) & (other_norm < 0.25 * dom_val)
                                for di_s in np.flatnonzero(snap_m).tolist():
                                    j_dom = int(dom_idx[di_s])
                                    val_dom = conv_arr[h_s, di_s, j_dom]
                                    conv_arr[h_s, di_s] = 0.0
                                    conv_arr[h_s, di_s, j_dom] = val_dom
                                    n_hs += 1
                            if n_hs > 0 and _ok(ok_fn, c2, start_site=site_a, edit_layer=l):
                                out = c2
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]

            # 6d. Constant pre-conv Q / K / V reads -> 1-term one_slot & constant-input conv collapse
            if one_slot is not None and abs(nr_one) >= 0.05:
                for attr in ("q", "k"):
                    arr = getattr(ly, attr)
                    cand_u = [
                        (h, u)
                        for h in range(H) if _head_alive(ly, h)
                        for u in range(D)
                        if int(np.count_nonzero(arr[h, u])) > 1
                    ]
                    if not cand_u:
                        continue
                    W_u = _to_like(np.stack([arr[h, u] for h, u in cand_u], axis=0), nr_a)
                    lin_u = (nr_a @ W_u.T).reshape(-1, len(cand_u))
                    mu_all = _np32(lin_u.mean(dim=0))
                    sd_all = _np32(lin_u.std(dim=0))
                    snaps_u: list[tuple[int, int, float]] = []
                    for idx, (h, u) in enumerate(cand_u):
                        mu, sd = float(mu_all[idx]), float(sd_all[idx])
                        if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                            snaps_u.append((h, u, mu / nr_one))
                    if snaps_u:
                        c = out.copy(layers={l}, copy_io=False)
                        c_arr = getattr(c.layers[l], attr)
                        for h, u, val in snaps_u:
                            c_arr[h, u] = 0.0
                            c_arr[h, u, one_slot] = np.float32(val)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]

                # Collapse multi-tap conv on channels reading ONLY `one_slot` to lag-0 sum (rejected automatically if ramp matters!)
                if out.conv_size > 1:
                    for r_attr, c_attr in (("q", "q_conv"), ("k", "k_conv")):
                        r_arr = getattr(ly, r_attr)
                        c_arr = getattr(ly, c_attr)
                        for h in range(H):
                            if not _head_alive(ly, h):
                                continue
                            for u in range(D):
                                if (
                                    int(np.count_nonzero(r_arr[h, u])) == 1
                                    and r_arr[h, u, one_slot] != 0.0
                                    and int(np.count_nonzero(c_arr[h, u])) > 1
                                ):
                                    c_sum = float(c_arr[h, u].astype(np.float64).sum())
                                    cand = out.copy(layers={l}, copy_io=False)
                                    getattr(cand.layers[l], c_attr)[h, u] = 0.0
                                    getattr(cand.layers[l], c_attr)[h, u, -1] = np.float32(c_sum)
                                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                        out = cand
                                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                        ly = out.layers[l]

    # 7. Collinear SwiGLU snapping (`gate ≈ c * up` -> single shared read direction)
    if M > 0:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if not ly.mlp[:, 2].any():
                continue
            site_m = f"L{l} mlp"
            nr_m = _norm_resid(run, site_m)
            live_m = np.flatnonzero(ly.mlp[:, 2].any(axis=-1)).tolist()
            if not live_m:
                continue
            Wg = _to_like(ly.mlp[live_m, 0], nr_m)
            Wu = _to_like(ly.mlp[live_m, 1], nr_m)
            ga = (nr_m @ Wg.T).reshape(-1, len(live_m)).float()
            ua = (nr_m @ Wu.T).reshape(-1, len(live_m)).float()
            snaps_col: list[tuple[int, np.ndarray, np.ndarray]] = []
            for idx, u_i in enumerate(live_m):
                wg_v = ly.mlp[u_i, 0].astype(np.float64)
                wu_v = ly.mlp[u_i, 1].astype(np.float64)
                ng, nu = float(np.linalg.norm(wg_v)), float(np.linalg.norm(wu_v))
                if ng < 1e-8 or nu < 1e-8:
                    continue
                cos_w = abs(float(np.dot(wg_v, wu_v)) / (ng * nu))
                if cos_w >= 0.9999:
                    continue  # already exact collinear
                gv = ga[:, idx]
                uv = ua[:, idx]
                denom = float(gv.dot(gv).item())
                u_norm2 = float(uv.dot(uv).item())
                if denom < 1e-10 or u_norm2 < 1e-10:
                    continue
                alpha = float(gv.dot(uv).item()) / denom
                err_rel = float((uv - alpha * gv).pow(2).sum().item()) / u_norm2
                if err_rel <= 0.03 or cos_w >= 0.985:
                    # Snap w_u = sign(alpha) * (w_g / ||w_g||) and absorb |alpha| * ||w_g|| into w_down
                    sgn = 1.0 if alpha >= 0.0 else -1.0
                    new_wu = (sgn * wg_v / ng).astype(np.float32)
                    scale_d = abs(alpha) * ng
                    new_wd = (ly.mlp[u_i, 2].astype(np.float64) * scale_d).astype(np.float32)
                    snaps_col.append((u_i, new_wu, new_wd))
            if snaps_col:
                c = out.copy(layers={l}, copy_io=False)
                for u_i, new_wu, new_wd in snaps_col:
                    c.layers[l].mlp[u_i, 1] = new_wu
                    c.layers[l].mlp[u_i, 2] = new_wd
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                else:
                    for u_i, new_wu, new_wd in snaps_col:
                        c2 = out.copy(layers={l}, copy_io=False)
                        c2.layers[l].mlp[u_i, 1] = new_wu
                        c2.layers[l].mlp[u_i, 2] = new_wd
                        if _ok(ok_fn, c2, start_site=site_m, edit_layer=l):
                            out = c2
                            _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False, _copy_io=False)


# --- Stage 3b: kurtosis-guarded SVD realignment of constant-open OV & MLP subsets ----------------

def _stage_realign_subsets(lst: Listing, x: torch.Tensor, ok_fn, *, allow_same_rank: bool = True) -> Listing:
    """Stage 3b: SVD-realign structurally constant-open (`one_slot`-snapped) bTGA OV subsets
    inside any head and constant-open MLP subsets inside any layer whenever kurtosis vs. Haar
    rotations confirms the subset's basis is unprivileged. Gated units (and bGDN OV units, whose
    value conv/SiLU and RMSNorm make their basis privileged) stay untouched."""
    init_out = out = lst
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is None:
        return out

    # 1. Constant-open OV subsets within each bTGA head
    for l, ly in enumerate(out.layers):
        if ly.mixer != "btga":
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        A_l = run.layers[l]["A"]
        for h in range(H):
            open_ov = [
                u for u in range(D)
                if ly.ov[h, u].any() and _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if len(open_ov) <= 1:
                continue
            Wg = _to_like(ly.ov[h, open_ov, 0], nr_a)
            Wv = _to_like(ly.ov[h, open_ov, 1], nr_a)
            g_mean = _np32(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0))
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ ly.ov[h, open_ov, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_ov) if allow_same_rank else len(open_ov) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_ov:
                    c_ly.ov[h, u] = 0.0
                for r_i in range(mid):
                    dst = open_ov[r_i]
                    c_ly.ov[h, dst, 0] = gv
                    c_ly.ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]

    # 1b. Constant-open same-lag single-tap OV subsets within each bGDN head (kurtosis-guarded)
    run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05 or "o" not in run.layers[l]:
            continue
        o_l = run.layers[l]["o"]
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            by_lag: dict[int, list[tuple[int, float]]] = {}
            for u in range(D):
                if not ly.ov[h, u, 2].any() or not _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one):
                    continue
                nz_t = np.flatnonzero(ly.v_conv[h, u])
                if len(nz_t) == 1:
                    lag = int(nz_t[0])
                    by_lag.setdefault(lag, []).append((u, float(ly.v_conv[h, u, lag])))
            for lag, items in by_lag.items():
                if len(items) <= 1:
                    continue
                open_ov = [u for u, _ in items]
                o_open = o_l[:, :, h, open_ov].reshape(-1, len(open_ov))
                if not _basis_is_unprivileged(o_open):
                    continue
                Wg = _to_like(ly.ov[h, open_ov, 0], nr_a)
                g_mean = _np32(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0))
                taps_v = np.array([tv for _, tv in items], dtype=np.float64)
                # Try orthogonal SVD compression on `W_v_eff = diag(taps_v) @ W_v` vs `W_o * g_mean`
                M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ (
                    ly.ov[h, open_ov, 1].astype(np.float64) * taps_v[:, None]
                )
                U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
                nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                max_r = min(len(open_ov) - 1, nz_r)  # only accept strict rank drop on bGDN
                if max_r <= 0:
                    continue
                gv = np.zeros(d, dtype=np.float32)
                gv[one_slot] = np.float32(6.0 / nr_one)
                g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                tap_scale = float(np.sqrt(np.mean(np.square(taps_v))))
                if tap_scale < 1e-6:
                    continue
                lo, hi, best_cand = 1, max_r, None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c_ly = c.layers[l]
                    for u in open_ov:
                        c_ly.ov[h, u] = 0.0
                        c_ly.v_conv[h, u] = 0.0
                    for r_i in range(mid):
                        dst = open_ov[r_i]
                        c_ly.ov[h, dst, 0] = gv
                        c_ly.ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                        c_ly.v_conv[h, dst, lag] = np.float32(tap_scale)
                        c_ly.ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / (g_eff * tap_scale))).astype(np.float32)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not None:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run = _get_run(ok_fn, out, x)
                    o_l = run.layers[l]["o"]

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if not ly.mlp.any():
                continue
            site_m = f"L{l} mlp"
            nr_m = _norm_resid(run, site_m)
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            open_mlp = [
                u for u in range(M)
                if ly.mlp[u].any() and _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if len(open_mlp) <= 1:
                continue
            Wg = _to_like(ly.mlp[open_mlp, 0], nr_m)
            Wu = _to_like(ly.mlp[open_mlp, 1], nr_m)
            a_mean = _np32(F.silu(nr_m @ Wg.T).reshape(-1, len(open_mlp)).mean(0))
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (ly.mlp[open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ ly.mlp[open_mlp, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_mlp, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_mlp) if allow_same_rank else len(open_mlp) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            a_eff = float(6.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_mlp:
                    c_ly.mlp[u] = 0.0
                for r_i in range(mid):
                    dst = open_mlp[r_i]
                    c_ly.mlp[dst, 0] = gv
                    c_ly.mlp[dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.mlp[dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False, _copy_io=False)


# --- Stage 3c: generalized twin-head merging on bTGA layers --------------------------------------

def _stage_merge_heads(lst: Listing, x: torch.Tensor, ok_fn, *, tv_tol: float = 0.06) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A`.
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open`.
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    init_out = out = lst
    if not any(ly.mixer == "btga" for ly in out.layers):
        return out
    run = _get_run(ok_fn, out, x)
    L, d = out.n_layers, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = _to_like(ly_c.ov[h, units, 0], nr_a)
        Wv = _to_like(ly_c.ov[h, units, 1], nr_a)
        g_acts = _np64(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units)))
        o_acts = _np64(torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units)))
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_acts, o_acts, vs, ws

    for l in range(L):
        if out.layers[l].mixer != "btga":
            continue
        H, D = out.layers[l].heads, out.layers[l].head_dim
        site_a = f"L{l} attn"
        run = _get_run(ok_fn, out, x)
        A_l = run.layers[l]["A"]
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item()) if one_slot is not None else 0.0

        alive = [h for h in range(H) if _head_alive(out.layers[l], h)]
        pairs = []
        for idx, h1 in enumerate(alive):
            for h2 in alive[idx + 1:]:
                tv = float(0.5 * (A_l[:, h1] - A_l[:, h2]).abs().sum(-1).mean().item())
                if tv < tv_tol:
                    pairs.append((tv, h1, h2))
        pairs.sort(key=lambda t: t[0])

        dead_h: set[int] = set()
        for _, h1, h2 in pairs:
            if h1 in dead_h or h2 in dead_h:
                continue
            ly = out.layers[l]
            a1 = [u for u in range(D) if ly.ov[h1, u].any()]
            a2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if not a1 or not a2:
                continue

            # 1. Cross-head overlap folding (A)
            g1, o1, v1, w1 = _head_ov_acts(out, run, l, h1, a1)
            g2, o2, v2, w2 = _head_ov_acts(out, run, l, h2, a2)
            ov_pairs = []
            for i, u1 in enumerate(a1):
                for j, u2 in enumerate(a2):
                    res = _best_bilinear_merge_vectors(
                        g1[:, i], o1[:, i], v1[i], w1[i],
                        g2[:, j], o2[:, j], v2[j], w2[j],
                    )
                    if res is not None and res[0] < 0.35:
                        ov_pairs.append((res[0], u1, u2, res[2], res[3]))
            ov_pairs.sort(key=lambda t: t[0])
            matched1: set[int] = set()
            matched2: set[int] = set()
            for _, u1, u2, v_new, w_new in ov_pairs:
                if u1 in matched1 or u2 in matched2:
                    continue
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                c_ly.ov[h1, u1, 1] = v_new.astype(np.float32)
                c_ly.ov[h1, u1, 2] = w_new.astype(np.float32)
                c_ly.ov[h2, u2] = 0.0
                if not _head_alive(c_ly, h2):
                    _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    matched1.add(u1)
                    matched2.add(u2)

            if not _head_alive(out.layers[l], h2):
                dead_h.add(h2)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            ly = out.layers[l]
            B_u = [u for u in range(D) if ly.ov[h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if ly.ov[h2, u].any()]
            if B_u and C_u:
                gb, ob, _, wb = _head_ov_acts(out, run, l, h1, B_u)
                gc, oc, _, wc = _head_ov_acts(out, run, l, h2, C_u)
                YB = (gb * ob) @ wb
                YC = (gc * oc) @ wc
                yb_sq = float(np.sum(YB * YB))
                yc_sq = float(np.sum(YC * YC))
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float(np.sum(YC * YB) / yb_sq)
                    rel_err = math.sqrt(max(0.0, yc_sq - alpha * alpha * yb_sq) / yc_sq)
                    if rel_err < 0.30 and abs(alpha) > 1e-3:
                        if len(B_u) <= len(C_u):
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for u in B_u:
                                c_ly.ov[h1, u, 2] = (c_ly.ov[h1, u, 2].astype(np.float64) * (1.0 + alpha)).astype(np.float32)
                            for u in C_u:
                                c_ly.ov[h2, u] = 0.0
                            if not _head_alive(c_ly, h2):
                                _zero_head(c_ly, h2)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue
                        else:
                            free_plus_b = [u for u in range(D) if not ly.ov[h1, u].any()] + B_u
                            if len(C_u) <= len(free_plus_b):
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in B_u:
                                    c_ly.ov[h1, u] = 0.0
                                for dst, src in zip(free_plus_b, C_u):
                                    c_ly.ov[h1, dst] = c_ly.ov[h2, src]
                                    c_ly.ov[h1, dst, 2] = (
                                        c_ly.ov[h1, dst, 2].astype(np.float64) * (1.0 + 1.0 / alpha)
                                    ).astype(np.float32)
                                    c_ly.ov[h2, src] = 0.0
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    out = c
                                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                    if not _head_alive(out.layers[l], h2):
                                        dead_h.add(h2)
                                        continue

            # 3. SVD-merge structurally constant-open unprivileged sub-bundles B_open + C_open
            ly = out.layers[l]
            if one_slot is not None and abs(nr_one) >= 0.05:
                b_open = [u for u in range(D) if ly.ov[h1, u].any() and _is_snapped_open_gate(ly.ov[h1, u, 0], one_slot, nr_one)]
                c_open = [u for u in range(D) if ly.ov[h2, u].any() and _is_snapped_open_gate(ly.ov[h2, u, 0], one_slot, nr_one)]
                if c_open and len(b_open) + len(c_open) >= 2:
                    gbo, obo, vbo, wbo = (
                        _head_ov_acts(out, run, l, h1, b_open)
                        if b_open
                        else (np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((0, d)), np.zeros((0, d)))
                    )
                    gco, oco, vco, wco = _head_ov_acts(out, run, l, h2, c_open)
                    o_comb = torch.as_tensor(np.concatenate([obo, oco], axis=1) if b_open else oco, dtype=torch.float64)
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * gco.mean(0)[:, None]).T @ vco
                        if b_open:
                            M_comb = M_comb + (wbo * gbo.mean(0)[:, None]).T @ vbo
                        U, S, Vt = np.linalg.svd(M_comb, full_matrices=False)
                        free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
                        avail = b_open + free1
                        nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                        max_r = min(len(avail), nz_r)
                        if max_r > 0:
                            gv = np.zeros(d, dtype=np.float32)
                            gv[one_slot] = np.float32(6.0 / nr_one)
                            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                            lo, hi, best_cand = 1, max_r, None
                            while lo <= hi:
                                mid = (lo + hi) // 2
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in b_open:
                                    c_ly.ov[h1, u] = 0.0
                                for u in c_open:
                                    c_ly.ov[h2, u] = 0.0
                                for r_i in range(mid):
                                    dst = avail[r_i]
                                    c_ly.ov[h1, dst, 0] = gv
                                    c_ly.ov[h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    c_ly.ov[h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    best_cand = c
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                            if best_cand is not None:
                                out = best_cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue

            # 4. Migrate any remaining units in h2 into free slots of h1
            ly = out.layers[l]
            free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
            rem2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if rem2 and len(rem2) <= len(free1):
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for dc, sc in zip(free1, rem2):
                    c_ly.ov[h1, dc] = c_ly.ov[h2, sc]
                _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    dead_h.add(h2)

    # bGDN head merging: (1) behavioral head write folding into h1's OV units,
    # (2) compatible alpha/beta dynamics packing h2's live Q/K/OV channels into h1's free slots.
    run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        if H <= 1 or "ov" not in run.layers[l]:
            continue
        site_a = f"L{l} attn"
        alive_h = [h for h in range(H) if _head_alive(ly, h)]
        if len(alive_h) <= 1:
            continue
        ov_l = run.layers[l]["ov"]
        alpha_l = run.layers[l].get("alpha")
        beta_l = run.layers[l].get("beta")
        dead_bgdn: set[int] = set()
        for i_h, h1 in enumerate(alive_h):
            if h1 in dead_bgdn or not _head_alive(out.layers[l], h1):
                continue
            for h2 in alive_h[i_h + 1 :]:
                if h2 in dead_bgdn or not _head_alive(out.layers[l], h2):
                    continue
                ly = out.layers[l]
                ov1 = [u for u in range(D) if ly.ov[h1, u, 2].any()]
                ov2 = [u for u in range(D) if ly.ov[h2, u, 2].any()]
                if not ov1 or not ov2:
                    continue
                # Case 1: Behavioral head write folding (`write_h2 ≈ act_h1 @ C`)
                a1 = ov_l[..., [h1 * D + u for u in ov1]].reshape(-1, len(ov1)).float().cpu().numpy().astype(np.float64)
                a2 = ov_l[..., [h2 * D + u for u in ov2]].reshape(-1, len(ov2)).float().cpu().numpy().astype(np.float64)
                w2_mat = a2 @ ly.ov[h2, ov2, 2].astype(np.float64)
                w2_ss = float(np.square(w2_mat).sum())
                if w2_ss > 1e-12:
                    C_fit, _, _, _ = np.linalg.lstsq(a1, w2_mat, rcond=None)
                    err_r = float(np.square(w2_mat - a1 @ C_fit).sum()) / w2_ss
                    if err_r <= 0.15:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h1, ov1, 2] = (
                            cand.layers[l].ov[h1, ov1, 2].astype(np.float64) + C_fit
                        ).astype(np.float32)
                        _zero_head(cand.layers[l], h2)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            dead_bgdn.add(h2)
                            run = _get_run(ok_fn, out, x)
                            ov_l = run.layers[l]["ov"]
                            continue

                # Case 2: Compatible alpha/beta dynamics -> pack h2's Q/K/OV channels into h1's free slots
                if alpha_l is not None and beta_l is not None:
                    da = float((alpha_l[..., h1] - alpha_l[..., h2]).abs().mean().item())
                    db = float((beta_l[..., h1] - beta_l[..., h2]).abs().mean().item())
                    if da < 0.08 and db < 0.15:
                        q1 = [u for u in range(D) if ly.q[h1, u].any() and ly.q_conv[h1, u].any()]
                        q2 = [u for u in range(D) if ly.q[h2, u].any() and ly.q_conv[h2, u].any()]
                        k1 = [u for u in range(D) if ly.k[h1, u].any() and ly.k_conv[h1, u].any()]
                        k2 = [u for u in range(D) if ly.k[h2, u].any() and ly.k_conv[h2, u].any()]
                        v1 = [u for u in range(D) if ly.ov[h1, u, 1].any() and ly.v_conv[h1, u].any()]
                        v2 = [u for u in range(D) if ly.ov[h2, u, 1].any() and ly.v_conv[h2, u].any()]
                        free_q = [u for u in range(D) if u not in q1]
                        free_k = [u for u in range(D) if u not in k1]
                        free_v = [u for u in range(D) if u not in v1]
                        if len(v2) <= len(free_v):
                            o_l = run.layers[l].get("o")

                            def _norm_ratio(e1_t: torch.Tensor, e2_t: torch.Tensor) -> tuple[float, float]:
                                e_tot = e1_t + e2_t + EPS
                                m1 = e1_t > 1e-8
                                m2 = e2_t > 1e-8
                                r1 = float(torch.sqrt(e_tot[m1] / (e1_t[m1] + EPS)).mean().item()) if m1.any() else 1.0
                                r2 = float(torch.sqrt(e_tot[m2] / (e2_t[m2] + EPS)).mean().item()) if m2.any() else 1.0
                                return r1, r2

                            if o_l is not None and v1 and v2:
                                so1, so2 = _norm_ratio(
                                    o_l[:, :, h1, v1].float().square().sum(dim=-1),
                                    o_l[:, :, h2, v2].float().square().sum(dim=-1),
                                )
                            else:
                                so1, so2 = 1.0, 1.0

                            merged_h2 = False
                            # Subcase 2a: Twin-head OV packing — share h1's existing (q, k, B) and
                            # pack h2's OV/v_conv channels into h1's free OV slots (exact analog of
                            # bTGA twin-head merge; introduces zero L2norm(q)/L2norm(k) distortion!).
                            for wo1_s, wo2_s in ((so1, so2), (1.0, 1.0)):
                                cand = out.copy(layers={l}, copy_io=False)
                                c_ly = cand.layers[l]
                                v_map = dict(zip(v2, free_v[: len(v2)]))
                                if wo1_s != 1.0 and v1:
                                    c_ly.ov[h1, v1, 2] = (
                                        c_ly.ov[h1, v1, 2].astype(np.float64) * wo1_s
                                    ).astype(np.float32)
                                for sv, dv in v_map.items():
                                    c_ly.ov[h1, dv] = c_ly.ov[h2, sv]
                                    if wo2_s != 1.0:
                                        c_ly.ov[h1, dv, 2] = (
                                            c_ly.ov[h1, dv, 2].astype(np.float64) * wo2_s
                                        ).astype(np.float32)
                                    c_ly.v_conv[h1, dv] = c_ly.v_conv[h2, sv]
                                _zero_head(c_ly, h2)
                                if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                    out = cand
                                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                    dead_bgdn.add(h2)
                                    run = _get_run(ok_fn, out, x)
                                    ov_l = run.layers[l]["ov"]
                                    alpha_l = run.layers[l].get("alpha")
                                    beta_l = run.layers[l].get("beta")
                                    merged_h2 = True
                                    break
                            if merged_h2:
                                continue

                        if len(q2) <= len(free_q) and len(k2) <= len(free_k) and len(v2) <= len(free_v):
                            # Subcase 2b: General channel packing — pack h2's Q/K/B/OV into h1's free slots
                            # with empirical L2norm(q), L2norm(k), and RMSNorm_D(o) compensation.
                            nr_a = _norm_resid(run, site_a)
                            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

                            def _act_e2(arr_w, arr_c, h_i, cols, use_at: bool) -> torch.Tensor:
                                Wc = _to_like(arr_w[h_i, cols], nr_a)
                                cc = _to_like(arr_c[h_i, cols], nr_a)
                                pre = _causal_depthwise_conv(nr_a @ Wc.T, cc)
                                if use_at:
                                    pre = pre[:, at]
                                return F.silu(pre.float()).square().sum(dim=-1)  # [B, T]

                            sq1, sq2 = _norm_ratio(_act_e2(ly.q, ly.q_conv, h1, q1, True), _act_e2(ly.q, ly.q_conv, h2, q2, True)) if (q1 and q2) else (1.0, 1.0)
                            sk1, sk2 = _norm_ratio(_act_e2(ly.k, ly.k_conv, h1, k1, False), _act_e2(ly.k, ly.k_conv, h2, k2, False)) if (k1 and k2) else (1.0, 1.0)

                            for (b1_s, b2_s, wo1_s, wo2_s) in (
                                (sq1 * sk1, sq2 * sk2, so1, so2),
                                (sq1, sq2, so1, so2),
                                (1.0, 1.0, 1.0, 1.0),
                            ):
                                cand = out.copy(layers={l}, copy_io=False)
                                c_ly = cand.layers[l]
                                q_map = dict(zip(q2, free_q[: len(q2)]))
                                k_map = dict(zip(k2, free_k[: len(k2)]))
                                v_map = dict(zip(v2, free_v[: len(v2)]))
                                if b1_s != 1.0 and q1 and k1:
                                    c_ly.B[h1, np.ix_(q1, k1)] = (
                                        c_ly.B[h1, np.ix_(q1, k1)].astype(np.float64) * b1_s
                                    ).astype(np.float32)
                                if wo1_s != 1.0 and v1:
                                    c_ly.ov[h1, v1, 2] = (
                                        c_ly.ov[h1, v1, 2].astype(np.float64) * wo1_s
                                    ).astype(np.float32)
                                for sq, dq in q_map.items():
                                    c_ly.q[h1, dq] = c_ly.q[h2, sq]
                                    c_ly.q_conv[h1, dq] = c_ly.q_conv[h2, sq]
                                    c_ly.B[h1, dq] = 0.0
                                    for sk, dk in k_map.items():
                                        c_ly.B[h1, dq, dk] = np.float32(float(c_ly.B[h2, sq, sk]) * b2_s)
                                for sk, dk in k_map.items():
                                    c_ly.k[h1, dk] = c_ly.k[h2, sk]
                                    c_ly.k_conv[h1, dk] = c_ly.k_conv[h2, sk]
                                for sv, dv in v_map.items():
                                    c_ly.ov[h1, dv] = c_ly.ov[h2, sv]
                                    if wo2_s != 1.0:
                                        c_ly.ov[h1, dv, 2] = (
                                            c_ly.ov[h1, dv, 2].astype(np.float64) * wo2_s
                                        ).astype(np.float32)
                                    c_ly.v_conv[h1, dv] = c_ly.v_conv[h2, sv]
                                _zero_head(c_ly, h2)
                                if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                    out = cand
                                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                    dead_bgdn.add(h2)
                                    run = _get_run(ok_fn, out, x)
                                    ov_l = run.layers[l]["ov"]
                                    alpha_l = run.layers[l].get("alpha")
                                    beta_l = run.layers[l].get("beta")
                                    break

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False, _copy_io=False)


# --- Stage 3d: activation-space functional unit merging (OV, separate K & Q via B_h, MLP) --------

def _stage_merge_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3d: Activation-space functional merging of:
    - within-head bTGA OV pairs,
    - within-head bTGA K pairs (folding column `B_h[:, j2]` into `B_h[:, j1]`),
    - within-head bTGA Q pairs (folding row `gamma[i2] * B_h[i2, :]` into `gamma[i1] * B_h[i1, :]`),
    - within-head bGDN Q pairs (zero-recurrence WY fast path) & shared-write bGDN OV pairs
      (cached `out_raw` + `RMSNorm_D` fast path),
    - within-layer MLP pairs (all architectures).

    When backed by `_FastEval` (both standard and block-routed), steps `(r_cur, br_banks, br_partial)`
    locally across `l = 0..L-1` (zero `ensure_run` refreshes inside the loop) and batch-probes
    disjoint pairs across all heads in layer `l` before bisecting (`O(1)` when clean, `O(log P)` worst case).
    """
    init_out = out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    def _accept_delta(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str, part: str) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        if ev._chunked_kl:
            ev.cur_hidden = res_t
            ev.cur_logits = None
        else:
            ev.cur_logits = res_t
            ev.cur_hidden = None
        ev.cur_metrics = met
        ev._metrics_stale = False
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    def _batch_accept_prefix(items: list, try_batch):
        """Probe all disjoint pairs at once (1 forward if clean). If rejected and `len <= 4`,
        try individually to keep exact toy-model recall; otherwise binary search `1..len-1`."""
        n_p = len(items)
        if n_p == 0:
            return None
        res_all = try_batch(items)
        if res_all is not None:
            return (items, res_all)
        if n_p == 1:
            return None
        if n_p <= 4:
            return None  # Caller handles 1-by-1 fallback for small batches
        lo_p, hi_p, best_p = 1, n_p - 1, None
        while lo_p <= hi_p:
            mid_p = (lo_p + hi_p) // 2
            res_m = try_batch(items[:mid_p])
            if res_m is not None:
                best_p = (items[:mid_p], res_m)
                lo_p = mid_p + 1
            else:
                hi_p = mid_p - 1
        return best_p

    run_cur: Run | None = None
    r_cur: torch.Tensor | None = None
    br_banks_cur: list[torch.Tensor] = []
    br_partial_cur: torch.Tensor | None = None
    dirty_resid = False
    if ev is not None:
        prep_init = ev.ensure_prep(out, logits_only=True)
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                r_cur = run_cur.resid["L0 attn"]
                if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                    r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
            dirty_resid = False
        else:
            run_cur = None
            if use_br:
                if ev.cur_run is not None and 0 in ev.cur_run.br_banks:
                    b0 = ev.cur_run.br_banks[0]
                    if b0.device != ev.device or b0.dtype != ev.dtype:
                        b0 = b0.to(device=ev.device, dtype=ev.dtype)
                else:
                    b0 = _init_resid_0(out, ev.x, prep_init)
                br_banks_cur = [b0]
                br_partial_cur = None
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True

    for l in range(L):
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        is_last_only = out.readout == "last" and l == L - 1
        opens = use_br and (l % K_br == 0)
        closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))

        if ev is not None:
            pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if use_br:
                if not dirty_resid and run_cur is not None:
                    r_a = run_cur.resid[site_a]
                    if r_a.device != ev.device or r_a.dtype != ev.dtype:
                        r_a = r_a.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_a = _route_br_sublayer(
                        br_banks_cur,
                        None if opens else br_partial_cur,
                        pl_l.attn_router_q_acc if pl_l.attn_router_q_acc is not None else pl_l.attn_router_q,
                        pl_l.attn_router_b,
                        slice(None),
                    )
            else:
                assert r_cur is not None
                r_a = r_cur

            B_n, T_n = r_a.shape[0], r_a.shape[1]
            Tq_n = 1 if is_last_only else T_n
            inv_sqrt_d = 1.0 / math.sqrt(D)
            gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype

            def _eval_attn_write_3d(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                if use_br:
                    cand_cp = cand_aw if opens else (br_partial_cur[:, at] + cand_aw)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at] + cand_aw, next_site_a, frac=frac)

            if not _mixer_alive(ly):
                attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
            elif ly.mixer == "btga":
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                cmask = causal_mask(T_n, r_a.device) if out.causal else None
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

                # Compute per-head A, v, sig_g, q_silu, k_silu, ov_act locally on device
                v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                sig_g_all = torch.sigmoid(
                    nr_a[:, at] @ _to_like(ly.ov[lh, :, 0].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, Tq_n, Hl, D)
                q_silu_all = F.silu(
                    nr_a[:, at] @ _to_like(ly.q[lh].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, Tq_n, Hl, D)
                k_silu_all = F.silu(
                    nr_a @ _to_like(ly.k[lh].reshape(Hl * D, d), r_a).T
                ).reshape(B_n, T_n, Hl, D)
                Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)

                if not dirty_resid and run_cur is not None:
                    A_all = run_cur.layers[l]["A"][:, lh]  # [B, Hl, Tq, T]
                    ov_run_l = run_cur.layers[l]["ov"]
                    ov_all = torch.stack([ov_run_l[:, :, h * D : (h + 1) * D] for h in lh], dim=2)
                    attn_write_cur = run_cur.layers[l]["attn write"]
                else:
                    q_n0 = F.rms_norm(q_silu_all, (D,), None, EPS) * _to_like(ly.gamma[lh], r_a).view(1, 1, Hl, D)
                    k_n0 = F.rms_norm(k_silu_all, (D,), None, EPS)
                    q_h0 = torch.matmul(q_n0.transpose(1, 2), _to_like(ly.B[lh], r_a))
                    sc0 = torch.matmul(q_h0, k_n0.permute(0, 2, 3, 1)) * inv_sqrt_d
                    if cmask is not None:
                        sc0 = sc0.masked_fill(cmask[at], float("-inf"))
                    A_all = sc0.softmax(-1)  # [B, Hl, Tq, T]
                    o_all0 = torch.matmul(A_all, v_all.transpose(1, 2)).transpose(1, 2)
                    ov_all = sig_g_all * o_all0
                    attn_write_cur = ov_all.reshape(B_n, Tq_n, Hl * D) @ Wo_all

                # 1. bTGA OV merging pooled across all live heads in layer l
                pooled_ov: list[tuple[float, int, int, int, np.ndarray, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    v_acts = torch.bmm(A_all[:, hi], v_all[:, :, hi, act]).reshape(-1, len(act))
                    vs = ly.ov[h, act, 1].astype(np.float64)
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    cands = _find_bilinear_pair_merges(g_acts, v_acts, vs, ws, act, max_err=0.35)
                    touched: set[int] = set()
                    for err_v, c1, c2, v_new, w_new in cands:
                        if c1 not in touched and c2 not in touched:
                            pooled_ov.append((err_v, h, c1, c2, v_new, w_new))
                            touched.add(c1)
                            touched.add(c2)
                pooled_ov.sort(key=lambda t: t[0])

                if pooled_ov:
                    def _try_btga_ov_batch(batch):
                        delta_aw = r_a.new_zeros(B_n, Tq_n, d)
                        by_h: dict[int, list] = {}
                        for item in batch:
                            by_h.setdefault(item[1], []).append(item)
                        for h_b, h_items in by_h.items():
                            hi_b = h_to_hi[h_b]
                            old_u = [u for _, _, c1, c2, _, _ in h_items for u in (c1, c2)]
                            old_w = _to_like(np.stack([ly.ov[h_b, u, 2] for u in old_u], axis=0), r_a)
                            old_wr = ov_all[:, :, hi_b, old_u] @ old_w
                            g_c1 = sig_g_all[:, :, hi_b, [c1 for _, _, c1, _, _, _ in h_items]]
                            V_new = _to_like(np.stack([vn.astype(np.float32) for _, _, _, _, vn, _ in h_items], axis=0), r_a)
                            W_new = _to_like(np.stack([wn.astype(np.float32) for _, _, _, _, _, wn in h_items], axis=0), r_a)
                            o_new = torch.bmm(A_all[:, hi_b], nr_a @ V_new.T)
                            delta_aw = delta_aw + ((g_c1 * o_new) @ W_new - old_wr)
                        aw_c = attn_write_cur + delta_aw
                        ok_b, res_b = _eval_attn_write_3d(aw_c)
                        return (res_b, aw_c, ev._last_metrics) if ok_b else None

                    def _commit_btga_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, v_all, Wo_all
                        res_b, aw_c, met_b = res_tup
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, c2, v_new, w_new in batch:
                            cand.layers[l].ov[h_b, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h_b, c2] = 0.0
                        out = cand
                        ly = out.layers[l]
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_b, met_b, l, site_a, "attn")
                        v_all = (nr_a @ _to_like(ly.ov[lh, :, 1].reshape(Hl * D, d), r_a).T).reshape(B_n, T_n, Hl, D)
                        Wo_all = _to_like(ly.ov[lh, :, 2].reshape(Hl * D, d), r_a)

                    acc_ov = _batch_accept_prefix(pooled_ov, _try_btga_ov_batch)
                    if acc_ov is not None:
                        _commit_btga_ov(*acc_ov)
                    elif len(pooled_ov) <= 4:
                        for item in pooled_ov:
                            res_1 = _try_btga_ov_batch([item])
                            if res_1 is not None:
                                _commit_btga_ov([item], res_1)

                # Helper to evaluate bTGA K/Q merges on cached GPU tensors
                k_ch_e = _np64(k_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))
                q_ch_e = _np64(q_silu_all.pow(2).mean(dim=(0, 1)) * (1.0 / D))

                def _eval_btga_kq_cand(cand_ly: Layer, q_s: torch.Tensor, k_s: torch.Tensor):
                    q_live = cand_ly.q[lh].any(axis=-1)
                    k_live = cand_ly.k[lh].any(axis=-1)
                    unif_h = (~q_live.any(axis=-1)) | (~k_live.any(axis=-1))
                    if unif_h.all():
                        if not out.causal or is_last_only:
                            o_c = v_all.mean(dim=1, keepdim=True).expand(B_n, Tq_n, Hl, D)
                        else:
                            denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                            o_c = v_all.cumsum(dim=1) / denom
                    else:
                        q_a = q_s if q_live.all() else q_s * _to_like(q_live.astype(np.float32), r_a).view(1, 1, Hl, D)
                        k_a = k_s if k_live.all() else k_s * _to_like(k_live.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_n = F.rms_norm(q_a, (D,), None, EPS) * _to_like(cand_ly.gamma[lh], r_a).view(1, 1, Hl, D)
                        k_n = F.rms_norm(k_a, (D,), None, EPS)
                        q_h = torch.matmul(q_n.transpose(1, 2), _to_like(cand_ly.B[lh], r_a))
                        if (
                            r_a.device.type == "cuda"
                            and r_a.dtype in (torch.bfloat16, torch.float16)
                            and not is_last_only
                            and T_n >= 32
                        ):
                            o_c = F.scaled_dot_product_attention(
                                q_h, k_n.transpose(1, 2), v_all.transpose(1, 2),
                                is_causal=out.causal, scale=inv_sqrt_d,
                            ).transpose(1, 2)
                        else:
                            sc = torch.matmul(q_h, k_n.permute(0, 2, 3, 1)) * inv_sqrt_d
                            if cmask is not None:
                                sc = sc.masked_fill(cmask[at], float("-inf"))
                            o_c = torch.matmul(sc.softmax(-1), v_all.transpose(1, 2)).transpose(1, 2)
                        if unif_h.any():
                            u_idx = np.flatnonzero(unif_h).tolist()
                            v_u = v_all[:, :, u_idx]
                            if not out.causal or is_last_only:
                                o_u = v_u.mean(dim=1, keepdim=True).expand(B_n, Tq_n, len(u_idx), D)
                            else:
                                denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1, 1)
                                o_u = v_u.cumsum(dim=1) / denom
                            o_c = o_c.clone()
                            o_c[:, :, u_idx] = o_u
                    aw_c = (sig_g_all * o_c).reshape(B_n, Tq_n, Hl * D) @ Wo_all
                    ok_c, res_c = _eval_attn_write_3d(aw_c)
                    return ok_c, res_c, aw_c, ev._last_metrics

                # 2a. Pooled bTGA K neuron merging across all live heads
                pooled_k: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_k = [u for u in range(D) if ly.k[h, u].any()]
                    if len(act_k) <= 1:
                        continue
                    ks = k_silu_all[:, :, hi, act_k].reshape(-1, len(act_k))
                    k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                    touched_k: set[int] = set()
                    for err_v, j1, j2, bk in k_cands:
                        if j1 not in touched_k and j2 not in touched_k:
                            pooled_k.append((err_v, h, j1, j2, bk))
                            touched_k.add(j1)
                            touched_k.add(j2)
                pooled_k.sort(key=lambda t: t[0])

                if pooled_k:
                    def _try_btga_k_batch(batch):
                        # Mode 1: norm-preserving scale (sk = sqrt(1 + bk^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        k_s_mod = k_silu_all.clone()
                        for _, h_b, j1, j2, bk in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sk = math.sqrt(1.0 + bk * bk)
                            c_ly.k[h_b, j1] = (c_ly.k[h_b, j1].astype(np.float64) * sk).astype(np.float32)
                            q_l_h = c_ly.q[h_b].any(axis=-1)
                            if q_l_h.any():
                                c_ly.B[h_b, q_l_h, j1] = (
                                    (c_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * c_ly.B[h_b, q_l_h, j2].astype(np.float64)) / sk
                                ).astype(np.float32)
                                c_ly.B[h_b, q_l_h, j2] = 0.0
                            c_ly.k[h_b, j2] = 0.0
                            k_s_mod[:, :, hi_b, j1] = F.silu(nr_a @ _to_like(c_ly.k[h_b, j1], r_a))
                            k_s_mod[:, :, hi_b, j2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_ly, q_silu_all, k_s_mod)
                        if ok_c:
                            return (c_norm, k_s_mod, res_c, aw_c, met_c)

                        # Mode 2: unscaled fold + RMSNorm compensation (skip uncomp if |ratio - 1| < 1e-3)
                        c_un = out.copy(layers={l}, copy_io=False)
                        u_ly = c_un.layers[l]
                        k_tot_by_h = (k_ch_e * ly.k[lh].any(axis=-1)).sum(axis=-1)
                        for _, h_b, j1, j2, bk in batch:
                            q_l_h = u_ly.q[h_b].any(axis=-1)
                            if q_l_h.any():
                                u_ly.B[h_b, q_l_h, j1] = (
                                    u_ly.B[h_b, q_l_h, j1].astype(np.float64) + bk * u_ly.B[h_b, q_l_h, j2].astype(np.float64)
                                ).astype(np.float32)
                            u_ly.k[h_b, j2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(u_ly, h_b)
                        ratios = []
                        c_comp = c_un.copy(layers={l}, copy_io=False)
                        for h_b in touched_hs:
                            hi_b = h_to_hi[h_b]
                            kl_h = c_comp.layers[l].k[h_b].any(axis=-1)
                            ql_h = c_comp.layers[l].q[h_b].any(axis=-1)
                            if kl_h.any() and ql_h.any():
                                r_h = math.sqrt((float(k_ch_e[hi_b, kl_h].sum()) + EPS) / (float(k_tot_by_h[hi_b]) + EPS))
                                ratios.append(abs(r_h - 1.0))
                                c_comp.layers[l].gamma[h_b, ql_h] = (
                                    c_comp.layers[l].gamma[h_b, ql_h].astype(np.float64) * r_h
                                ).astype(np.float32)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_comp.layers[l], q_silu_all, k_silu_all)
                        if ok_c:
                            return (c_comp, k_silu_all, res_c, aw_c, met_c)
                        if ratios and max(ratios) >= 1e-3:
                            ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(u_ly, q_silu_all, k_silu_all)
                            if ok_c:
                                return (c_un, k_silu_all, res_c, aw_c, met_c)
                        return None

                    def _commit_btga_k(res_tup):
                        nonlocal out, ly, k_silu_all, attn_write_cur, dirty_resid
                        cand_k, k_s_new, res_c, aw_c, met_c = res_tup
                        out = cand_k
                        ly = out.layers[l]
                        k_silu_all = k_s_new
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_c, met_c, l, site_a, "attn")

                    acc_k = _batch_accept_prefix(pooled_k, _try_btga_k_batch)
                    if acc_k is not None:
                        _commit_btga_k(acc_k[1])
                    elif len(pooled_k) <= 4:
                        for item in pooled_k:
                            res_1 = _try_btga_k_batch([item])
                            if res_1 is not None:
                                _commit_btga_k(res_1)

                # 2b. Pooled bTGA Q neuron merging across all live heads
                pooled_q: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_silu_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_q.append((err_v, h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_q.sort(key=lambda t: t[0])

                if pooled_q:
                    def _try_btga_q_batch(batch):
                        # Mode 1: norm-preserving scale (sq = sqrt(1 + aq^2))
                        c_norm = out.copy(layers={l}, copy_io=False)
                        c_ly = c_norm.layers[l]
                        touched_hs: set[int] = set()
                        q_s_mod = q_silu_all.clone()
                        for _, h_b, i1, i2, aq in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sq = math.sqrt(1.0 + aq * aq)
                            row_comb = (
                                float(c_ly.gamma[h_b, i1]) * c_ly.B[h_b, i1].astype(np.float64)
                                + aq * float(c_ly.gamma[h_b, i2]) * c_ly.B[h_b, i2].astype(np.float64)
                            )
                            c_ly.q[h_b, i1] = (c_ly.q[h_b, i1].astype(np.float64) * sq).astype(np.float32)
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            c_ly.gamma[h_b, i1] = np.float32(1.0 / sq)
                            _zero_q_unit(c_ly, h_b, i2)
                            q_s_mod[:, :, hi_b, i1] = F.silu(nr_a[:, at] @ _to_like(c_ly.q[h_b, i1], r_a))
                            q_s_mod[:, :, hi_b, i2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_ly, q_s_mod, k_silu_all)
                        if ok_c:
                            return (c_norm, q_s_mod, res_c, aw_c, met_c)

                        # Mode 2: unscaled fold + RMSNorm compensation
                        c_un = out.copy(layers={l}, copy_io=False)
                        u_ly = c_un.layers[l]
                        q_tot_by_h = (q_ch_e * ly.q[lh].any(axis=-1)).sum(axis=-1)
                        for _, h_b, i1, i2, aq in batch:
                            row_comb = (
                                float(u_ly.gamma[h_b, i1]) * u_ly.B[h_b, i1].astype(np.float64)
                                + aq * float(u_ly.gamma[h_b, i2]) * u_ly.B[h_b, i2].astype(np.float64)
                            )
                            u_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            u_ly.gamma[h_b, i1] = np.float32(1.0)
                            _zero_q_unit(u_ly, h_b, i2)
                        for h_b in touched_hs:
                            _cleanup_dead_kq(u_ly, h_b)
                        ratios = []
                        c_comp = c_un.copy(layers={l}, copy_io=False)
                        for h_b in touched_hs:
                            hi_b = h_to_hi[h_b]
                            ql_h = c_comp.layers[l].q[h_b].any(axis=-1)
                            if ql_h.any():
                                r_h = math.sqrt((float(q_ch_e[hi_b, ql_h].sum()) + EPS) / (float(q_tot_by_h[hi_b]) + EPS))
                                ratios.append(abs(r_h - 1.0))
                                c_comp.layers[l].gamma[h_b, ql_h] = (
                                    c_comp.layers[l].gamma[h_b, ql_h].astype(np.float64) * r_h
                                ).astype(np.float32)
                        ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(c_comp.layers[l], q_silu_all, k_silu_all)
                        if ok_c:
                            return (c_comp, q_silu_all, res_c, aw_c, met_c)
                        if ratios and max(ratios) >= 1e-3:
                            ok_c, res_c, aw_c, met_c = _eval_btga_kq_cand(u_ly, q_silu_all, k_silu_all)
                            if ok_c:
                                return (c_un, q_silu_all, res_c, aw_c, met_c)
                        return None

                    def _commit_btga_q(res_tup):
                        nonlocal out, ly, q_silu_all, attn_write_cur, dirty_resid
                        cand_q, q_s_new, res_c, aw_c, met_c = res_tup
                        out = cand_q
                        ly = out.layers[l]
                        q_silu_all = q_s_new
                        attn_write_cur = aw_c
                        dirty_resid = True
                        _accept_delta(out, res_c, met_c, l, site_a, "attn")

                    acc_q = _batch_accept_prefix(pooled_q, _try_btga_q_batch)
                    if acc_q is not None:
                        _commit_btga_q(acc_q[1])
                    elif len(pooled_q) <= 4:
                        for item in pooled_q:
                            res_1 = _try_btga_q_batch([item])
                            if res_1 is not None:
                                _commit_btga_q(res_1)
            else:  # bgdn: GPU-cached zero-recurrence WY for Q merges & cached out_raw for OV merges!
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                lh = [h for h in range(H) if _head_alive(ly, h)]
                Hl = len(lh)
                HlD = Hl * D
                h_to_hi = {h: hi for hi, h in enumerate(lh)}

                all_lin = nr_a @ pl_l.W_all_sub.T
                qkv_lin, raw_a_all, raw_b_all = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                qkv_pre = _causal_depthwise_conv(qkv_lin, pl_l.qkv_conv_sub)
                q_pre_full, k_pre_all, v_pre_all = (t.reshape(B_n, T_n, Hl, D) for t in qkv_pre.split(HlD, dim=-1))
                q_pre_all = q_pre_full[:, at]   # [B, Tq, Hl, D]
                q_act_all = _silu_f32(q_pre_all)
                k_act_all = _silu_f32(k_pre_all)
                v_act_all = _silu_f32(v_pre_all)
                sig_g_all = torch.sigmoid(nr_a[:, at] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D)
                Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)  # [Hl, D, d]
                decay_all = gdn_decay(raw_a_all, pl_l.A_log_sub, pl_l.dt_bias_sub).transpose(1, 2)
                beta_all = (2.0 * torch.sigmoid(raw_b_all.to(gate_dt))).transpose(1, 2)
                k_u_all = l2norm(k_act_all, EPS).transpose(1, 2)
                v_h4_all = v_act_all.transpose(1, 2)

                # Precompute WY cache ONCE for layer l (zero recurrence during ALL Q trials!)
                wy_cache_all = gdn_wy_precompute(k_u_all, v_h4_all, decay_all, beta_all, last_only=is_last_only)
                q_r0 = torch.matmul(l2norm(q_act_all, EPS).transpose(1, 2), _to_like(ly.B[lh], q_act_all)) * inv_sqrt_d
                out_raw_all = gdn_wy_query(q_r0, wy_cache_all, last_only=is_last_only)  # [B, Tq, Hl, D]
                o_all_cur = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                attn_write_cur = (sig_g_all * o_all_cur).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)

                # 1. Pooled bGDN Q neuron merging across all live heads (zero recurrence!)
                pooled_gq: list[tuple[float, int, int, int, float]] = []
                for hi, h in enumerate(lh):
                    act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                    if len(act_q) <= 1:
                        continue
                    qs = q_act_all[:, :, hi, act_q].reshape(-1, len(act_q))
                    q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                    touched_q: set[int] = set()
                    for err_v, i1, i2, aq in q_cands:
                        if i1 not in touched_q and i2 not in touched_q:
                            pooled_gq.append((err_v, h, i1, i2, aq))
                            touched_q.add(i1)
                            touched_q.add(i2)
                pooled_gq.sort(key=lambda t: t[0])

                if pooled_gq:
                    def _eval_bgdn_q_batch(batch, *, norm_preserve: bool):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        q_pre_mod = q_pre_all.clone() if norm_preserve else None
                        q_act_mod = q_act_all.clone()
                        touched_hs: set[int] = set()
                        for _, h_b, i1, i2, aq in batch:
                            touched_hs.add(h_b)
                            hi_b = h_to_hi[h_b]
                            sq = math.sqrt(1.0 + aq * aq) if norm_preserve else 1.0
                            row_comb = (
                                c_ly.B[h_b, i1].astype(np.float64)
                                + aq * c_ly.B[h_b, i2].astype(np.float64)
                            ) / sq
                            if norm_preserve and sq != 1.0:
                                assert q_pre_mod is not None
                                c_ly.q_conv[h_b, i1] = (c_ly.q_conv[h_b, i1].astype(np.float64) * sq).astype(np.float32)
                                q_pre_mod[:, :, hi_b, i1] = q_pre_all[:, :, hi_b, i1] * sq
                                q_act_mod[:, :, hi_b, i1] = _silu_f32(q_pre_mod[:, :, hi_b, i1])
                            c_ly.B[h_b, i1] = row_comb.astype(np.float32)
                            _zero_q_unit(c_ly, h_b, i2)
                            q_act_mod[:, :, hi_b, i2] = 0.0
                        for h_b in touched_hs:
                            _cleanup_dead_kq(c_ly, h_b)
                        ql_m = c_ly.q[lh].any(axis=-1) & c_ly.q_conv[lh].any(axis=-1)
                        if not ql_m.all():
                            q_act_mod = q_act_mod * _to_like(ql_m.astype(np.float32), r_a).view(1, 1, Hl, D)
                        q_u_m = l2norm(q_act_mod, EPS)
                        q_r_m = torch.matmul(q_u_m.transpose(1, 2), _to_like(c_ly.B[lh], q_u_m)) * inv_sqrt_d
                        or_m = gdn_wy_query(q_r_m, wy_cache_all, last_only=is_last_only)
                        o_m = F.rms_norm(or_m, (D,), None, EPS).to(r_a.dtype)
                        aw_m = (sig_g_all * o_m).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)
                        ok_m, res_m = _eval_attn_write_3d(aw_m)
                        if ok_m:
                            return (cand, q_pre_mod if q_pre_mod is not None else q_pre_all, q_act_mod, or_m, o_m, aw_m, res_m, ev._last_metrics)
                        return None

                    def _try_bgdn_q_batch(batch):
                        res_np = _eval_bgdn_q_batch(batch, norm_preserve=True)
                        if res_np is not None:
                            return res_np
                        max_sq_dev = max(abs(math.sqrt(1.0 + aq * aq) - 1.0) for _, _, _, _, aq in batch)
                        if max_sq_dev >= 1e-3:
                            return _eval_bgdn_q_batch(batch, norm_preserve=False)
                        return None

                    def _commit_bgdn_q(res_tup):
                        nonlocal out, ly, q_pre_all, q_act_all, out_raw_all, o_all_cur, attn_write_cur, dirty_resid
                        cand_q, qp_n, qa_n, or_n, o_n, aw_n, res_n, met_n = res_tup
                        out = cand_q
                        ly = out.layers[l]
                        q_pre_all, q_act_all, out_raw_all, o_all_cur = qp_n, qa_n, or_n, o_n
                        attn_write_cur = aw_n
                        dirty_resid = True
                        _accept_delta(out, res_n, met_n, l, site_a, "attn")

                    acc_gq = _batch_accept_prefix(pooled_gq, _try_bgdn_q_batch)
                    if acc_gq is not None:
                        _commit_bgdn_q(acc_gq[1])
                    elif len(pooled_gq) <= 4:
                        for item in pooled_gq:
                            res_1 = _try_bgdn_q_batch([item])
                            if res_1 is not None:
                                _commit_bgdn_q(res_1)

                # 2. Pooled bGDN OV merging (shared-write mode, zero recurrence via cached out_raw_all!)
                pooled_gov: list[tuple[float, int, int, int, np.ndarray]] = []
                for hi, h in enumerate(lh):
                    act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                    if len(act) <= 1:
                        continue
                    g_acts = sig_g_all[:, :, hi, act].reshape(-1, len(act))
                    o_acts = o_all_cur[:, :, hi, act].reshape(-1, len(act))
                    ws = ly.ov[h, act, 2].astype(np.float64)
                    cands = _find_shared_write_merges(g_acts, o_acts, ws, act, max_err=0.35)
                    touched_o: set[int] = set()
                    for err_v, c1, c2, w_new in cands:
                        if c1 not in touched_o and c2 not in touched_o:
                            pooled_gov.append((err_v, h, c1, c2, w_new))
                            touched_o.add(c1)
                            touched_o.add(c2)
                pooled_gov.sort(key=lambda t: t[0])

                if pooled_gov:
                    ov_live_lh = ly.ov[lh].any(axis=(-2, -1)) | ly.v_conv[lh].any(axis=-1)
                    o_sq_ch = _np64(o_all_cur.pow(2).mean(dim=(0, 1)) * (1.0 / D))  # [Hl, D]
                    o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)                  # [Hl]

                    def _try_bgdn_ov_batch(batch):
                        keep_lh = ov_live_lh.copy()
                        Wo_mod = Wo_hd_lh.clone()
                        for _, h_b, c1, c2, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            keep_lh[hi_b, c2] = False
                            Wo_mod[hi_b, c1] = _to_like(w_new.astype(np.float32), r_a)
                            Wo_mod[hi_b, c2] = 0.0
                        km_t = _to_like(keep_lh.astype(np.float32), out_raw_all)
                        o_m = F.rms_norm(out_raw_all * km_t, (D,), None, EPS).to(r_a.dtype)
                        act_base = sig_g_all * o_m * km_t
                        dropped_h = (ov_live_lh & (~keep_lh)).any(axis=-1)
                        ratios_h = np.ones(Hl, dtype=np.float64)
                        if dropped_h.any():
                            kept_e = (o_sq_ch * (ov_live_lh & keep_lh)).sum(axis=-1)
                            ratios_h = np.sqrt((kept_e + EPS) / (o_sq_tot + EPS))
                            scale_h = _to_like(np.where(dropped_h, ratios_h, 1.0).astype(np.float32), r_a)
                            aw_comp = (act_base * scale_h.view(1, 1, Hl, 1)).reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                            ok_c, res_c = _eval_attn_write_3d(aw_comp)
                            if ok_c:
                                return (True, aw_comp, res_c, ev._last_metrics, Wo_mod, keep_lh, o_m)
                            if float(np.abs(ratios_h[dropped_h] - 1.0).max()) < 1e-3:
                                return None
                        aw_raw = act_base.reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                        ok_r, res_r = _eval_attn_write_3d(aw_raw)
                        if ok_r:
                            return (False, aw_raw, res_r, ev._last_metrics, Wo_mod, keep_lh, o_m)
                        return None

                    def _commit_bgdn_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, Wo_hd_lh, ov_live_lh, o_all_cur
                        comp_flag, aw_n, res_n, met_n, Wo_mod, keep_lh, o_m = res_tup
                        drop_pairs = {(h_b, c2) for _, h_b, _, c2, _ in batch}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh, uu) not in drop_pairs
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, _, w_new in batch:
                            base_m.layers[l].ov[h_b, c1, 2] = w_new.astype(np.float32)
                        o_full_l = r_a.new_zeros(B_n, Tq_n, H, D)
                        for hi_b, h_b in enumerate(lh):
                            o_full_l[:, :, h_b] = o_all_cur[:, :, hi_b]
                        run_fake = Run(layers=[{"o": o_full_l} if idx_l == l else {} for idx_l in range(L)])
                        out = _prune_bgdn_ov_layer(base_m, run_fake, l, keep_ov, compensate=comp_flag)
                        ly = out.layers[l]
                        attn_write_cur = aw_n
                        dirty_resid = True
                        Wo_hd_lh = _to_like(ly.ov[lh, :, 2], r_a)
                        ov_live_lh = keep_lh
                        o_all_cur = o_m
                        _accept_delta(out, res_n, met_n, l, site_a, "attn")

                    acc_gov = _batch_accept_prefix(pooled_gov, _try_bgdn_ov_batch)
                    if acc_gov is not None:
                        _commit_bgdn_ov(*acc_gov)
                    elif len(pooled_gov) <= 4:
                        for item in pooled_gov:
                            res_1 = _try_bgdn_ov_batch([item])
                            if res_1 is not None:
                                _commit_bgdn_ov([item], res_1)

            # Advance state past L{l} attn locally (ZERO ensure_run!)
            if use_br:
                cp_after_attn = attn_write_cur if opens else (br_partial_cur[:, at] + attn_write_cur)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at] + attn_write_cur

            # 3. MLP unit merging within layer l (GPU-cached rank-2 delta evals, both standard & block-routed!)
            ly = out.layers[l]
            if M > 0:
                site_m = f"L{l} mlp"
                next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
                if not ly.mlp.any():
                    if use_br and closes_l:
                        assert br_partial_cur is not None
                        br_banks_cur = [*br_banks_cur, br_partial_cur]
                        br_partial_cur = None
                else:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    if use_br:
                        if not dirty_resid and run_cur is not None:
                            r_m = run_cur.resid[site_m]
                            if r_m.device != ev.device or r_m.dtype != ev.dtype:
                                r_m = r_m.to(device=ev.device, dtype=ev.dtype)
                        else:
                            r_m = _route_br_sublayer(
                                br_banks_cur,
                                br_partial_cur,
                                pl_l.mlp_router_q_acc if pl_l.mlp_router_q_acc is not None else pl_l.mlp_router_q,
                                pl_l.mlp_router_b,
                                at,
                            )
                    else:
                        assert r_cur is not None
                        r_m = r_cur

                    nr_m = F.rms_norm(r_m, (d,), None, EPS)
                    act_m = [u for u in range(M) if ly.mlp[u].any()]
                    Wg_m = _to_like(ly.mlp[act_m, 0], nr_m)
                    Wu_m = _to_like(ly.mlp[act_m, 1], nr_m)
                    Wd_act = _to_like(ly.mlp[act_m, 2], nr_m)
                    g_m_3d = F.silu(nr_m @ Wg_m.T)
                    u_m_3d = nr_m @ Wu_m.T
                    act_m_3d = g_m_3d * u_m_3d
                    mlp_write_cur = act_m_3d @ Wd_act

                    if len(act_m) > 1:
                        g_acts = g_m_3d.reshape(-1, len(act_m))
                        u_acts = u_m_3d.reshape(-1, len(act_m))
                        us = ly.mlp[act_m, 1].astype(np.float64)
                        ws = ly.mlp[act_m, 2].astype(np.float64)
                        m_cands = _find_bilinear_pair_merges(g_acts, u_acts, us, ws, act_m, max_err=0.35)
                        disjoint_m: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                        touched_m: set[int] = set()
                        for item in m_cands:
                            _, c1, c2, _, _ = item
                            if c1 not in touched_m and c2 not in touched_m:
                                disjoint_m.append(item)
                                touched_m.add(c1)
                                touched_m.add(c2)

                        if disjoint_m:
                            act_pos = {u: idx for idx, u in enumerate(act_m)}

                            def _eval_mlp_write_3d(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                                if use_br:
                                    assert br_partial_cur is not None
                                    cand_cp = br_partial_cur + cand_mw
                                    if closes_l:
                                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                                return ev.check_from_resid(r_m + cand_mw, next_site_m, frac=frac)

                            def _try_mlp_batch(batch):
                                old_pos = [act_pos[u] for _, c1, c2, _, _ in batch for u in (c1, c2)]
                                old_w = _to_like(
                                    np.stack([ly.mlp[u, 2] for _, c1, c2, _, _ in batch for u in (c1, c2)], axis=0),
                                    nr_m,
                                )
                                old_write = act_m_3d[..., old_pos] @ old_w
                                g_c1 = g_m_3d[..., [act_pos[c1] for _, c1, _, _, _ in batch]]
                                U_new = _to_like(np.stack([u_new.astype(np.float32) for _, _, _, u_new, _ in batch], axis=0), nr_m)
                                W_new = _to_like(np.stack([w_new.astype(np.float32) for _, _, _, _, w_new in batch], axis=0), nr_m)
                                new_write = (g_c1 * (nr_m @ U_new.T)) @ W_new
                                mw_cand = mlp_write_cur + (new_write - old_write)
                                ok_b, res_b = _eval_mlp_write_3d(mw_cand)
                                return (res_b, mw_cand, ev._last_metrics) if ok_b else None

                            def _commit_mlp(batch, res_tup):
                                nonlocal out, ly, mlp_write_cur, dirty_resid
                                res_b, mw_cand, met_b = res_tup
                                cand = out.copy(layers={l}, copy_io=False)
                                for _, c1, c2, u_new, w_new in batch:
                                    cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                                    cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                                    cand.layers[l].mlp[c2] = 0.0
                                out = cand
                                ly = out.layers[l]
                                mlp_write_cur = mw_cand
                                dirty_resid = True
                                _accept_delta(out, res_b, met_b, l, site_m, "mlp")

                            acc_m = _batch_accept_prefix(disjoint_m, _try_mlp_batch)
                            if acc_m is not None:
                                _commit_mlp(*acc_m)
                            elif len(disjoint_m) <= 4:
                                for item in disjoint_m:
                                    res_1 = _try_mlp_batch([item])
                                    if res_1 is not None:
                                        _commit_mlp([item], res_1)

                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mlp_write_cur
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mlp_write_cur
            continue

        # Fallback path for custom non-_BoundOk callables
        if ly.mixer == "btga":
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            A_l = run.layers[l]["A"]

            for h in range(H):
                act = [u for u in range(D) if ly.ov[h, u].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                Wv = _to_like(ly.ov[h, act, 1], nr_a)
                g_3d = torch.sigmoid(nr_a[:, at] @ Wg.T)
                g_acts = g_3d.reshape(-1, len(act))
                v_acts = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(act))
                vs = ly.ov[h, act, 1].astype(np.float64)
                ws = ly.ov[h, act, 2].astype(np.float64)
                cands = _find_bilinear_pair_merges(g_acts, v_acts, vs, ws, act, max_err=0.35)
                disjoint: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                touched: set[int] = set()
                for item in cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched and c2 not in touched:
                        disjoint.append(item)
                        touched.add(c1)
                        touched.add(c2)
                if not disjoint:
                    continue
                if len(disjoint) <= 16:
                    for _, c1, c2, v_new, w_new in disjoint:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                        cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, v_new, w_new in disjoint[:mid_o]:
                            cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            best_o = cand
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

            for h in range(H):
                act_k = [u for u in range(D) if ly.k[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                touched_k: set[int] = set()
                for _, j1, j2, bk in k_cands:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sk = math.sqrt(1.0 + bk * bk)
                    c_ly.k[h, j1] = (c_ly.k[h, j1].astype(np.float64) * sk).astype(np.float32)
                    for qi in range(D):
                        if c_ly.q[h, qi].any():
                            c_ly.B[h, qi, j1] = np.float32((float(c_ly.B[h, qi, j1]) + bk * float(c_ly.B[h, qi, j2])) / sk)
                            c_ly.B[h, qi, j2] = 0.0
                    c_ly.k[h, j2] = 0.0
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_k.add(j1)
                        touched_k.add(j2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        for qi in range(D):
                            if b_ly.q[h, qi].any():
                                b_ly.B[h, qi, j1] = np.float32(float(b_ly.B[h, qi, j1]) + bk * float(b_ly.B[h, qi, j2]))
                        keep_k = [u for u in range(D) if b_ly.k[h, u].any() and u != j2]
                        for comp in (True, False):
                            cand = _prune_k_head(base, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_k.add(j1)
                                touched_k.add(j2)
                                accepted = True
                                break

            for h in range(H):
                act_q = [u for u in range(D) if ly.q[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q))
                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sq = math.sqrt(1.0 + aq * aq)
                    row_comb = (
                        float(c_ly.gamma[h, i1]) * c_ly.B[h, i1].astype(np.float64)
                        + aq * float(c_ly.gamma[h, i2]) * c_ly.B[h, i2].astype(np.float64)
                    )
                    c_ly.q[h, i1] = (c_ly.q[h, i1].astype(np.float64) * sq).astype(np.float32)
                    c_ly.B[h, i1] = row_comb.astype(np.float32)
                    c_ly.gamma[h, i1] = np.float32(1.0 / sq)
                    _zero_q_unit(c_ly, h, i2)
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_q.add(i1)
                        touched_q.add(i2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        row_comb = (
                            float(b_ly.gamma[h, i1]) * b_ly.B[h, i1].astype(np.float64)
                            + aq * float(b_ly.gamma[h, i2]) * b_ly.B[h, i2].astype(np.float64)
                        )
                        b_ly.B[h, i1] = row_comb.astype(np.float32)
                        b_ly.gamma[h, i1] = np.float32(1.0)
                        keep_q = [u for u in range(D) if b_ly.q[h, u].any() and u != i2]
                        for comp in (True, False):
                            cand = _prune_q_head(base, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_q.add(i1)
                                touched_q.add(i2)
                                accepted = True
                                break
        else:
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qc = _to_like(ly.q_conv[h, act_q], nr_a)
                q_pre = _causal_depthwise_conv(nr_a @ Wq.T, qc)[:, at]
                qs = F.silu(q_pre).reshape(-1, len(act_q))
                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    sq = math.sqrt(1.0 + aq * aq)
                    scales = (sq, 1.0) if abs(sq - 1.0) >= 1e-3 else (sq,)
                    for scale_q in scales:
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        row_comb = (
                            c_ly.B[h, i1].astype(np.float64)
                            + aq * c_ly.B[h, i2].astype(np.float64)
                        ) / scale_q
                        if scale_q != 1.0:
                            c_ly.q_conv[h, i1] = (c_ly.q_conv[h, i1].astype(np.float64) * scale_q).astype(np.float32)
                        c_ly.B[h, i1] = row_comb.astype(np.float32)
                        _zero_q_unit(c_ly, h, i2)
                        _cleanup_dead_kq(c_ly, h)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            touched_q.add(i1)
                            touched_q.add(i2)
                            break

            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            o_l = run.layers[l]["o"]
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act))
                o_acts = o_l[:, :, h, act].reshape(-1, len(act))
                ws = ly.ov[h, act, 2].astype(np.float64)
                cands = _find_shared_write_merges(g_acts, o_acts, ws, act, max_err=0.35)
                disjoint_o: list[tuple[float, int, int, np.ndarray]] = []
                touched_o: set[int] = set()
                for item in cands:
                    _, c1, c2, _ = item
                    if c1 not in touched_o and c2 not in touched_o:
                        disjoint_o.append(item)
                        touched_o.add(c1)
                        touched_o.add(c2)
                if len(disjoint_o) <= 16:
                    for _, c1, c2, w_new in disjoint_o:
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu != c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                break
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint_o), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        drop_c2 = {c2 for _, _, c2, _ in disjoint_o[:mid_o]}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu not in drop_c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, c1, _, w_new in disjoint_o[:mid_o]:
                            base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        accepted_o = None
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted_o = cand
                                break
                        if accepted_o is not None:
                            best_o = accepted_o
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

        ly = out.layers[l]
        if M > 1 and ly.mlp.any():
            act_m = [u for u in range(M) if ly.mlp[u].any()]
            if len(act_m) > 1:
                site_m = f"L{l} mlp"
                run = _get_run(ok_fn, out, x, resid_site=site_m)
                nr_m = _norm_resid(run, site_m)
                Wg_m = _to_like(ly.mlp[act_m, 0], nr_m)
                Wu_m = _to_like(ly.mlp[act_m, 1], nr_m)
                g_m_3d = F.silu(nr_m @ Wg_m.T)
                u_m_3d = nr_m @ Wu_m.T
                g_acts = g_m_3d.reshape(-1, len(act_m))
                u_acts = u_m_3d.reshape(-1, len(act_m))
                us = ly.mlp[act_m, 1].astype(np.float64)
                ws = ly.mlp[act_m, 2].astype(np.float64)
                m_cands = _find_bilinear_pair_merges(g_acts, u_acts, us, ws, act_m, max_err=0.35)
                disjoint_m = []
                touched_m: set[int] = set()
                for item in m_cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched_m and c2 not in touched_m:
                        disjoint_m.append(item)
                        touched_m.add(c1)
                        touched_m.add(c2)
                if not disjoint_m:
                    continue
                if len(disjoint_m) <= 16:
                    for _, c1, c2, u_new, w_new in disjoint_m:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                        cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                else:
                    lo_m, hi_m, best_m = 1, len(disjoint_m), None
                    while lo_m <= hi_m:
                        mid_m = (lo_m + hi_m) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, u_new, w_new in disjoint_m[:mid_m]:
                            cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                            cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            best_m = cand
                            lo_m = mid_m + 1
                        else:
                            hi_m = mid_m - 1
                    if best_m is not None:
                        out = best_m
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    # Extended Stage 3d passes: (1) bGDN K pair merging (folding B_h columns),
    # (2) cross-head collinear OV merging (both bTGA and bGDN, incl. constant-v OV-as-MLP pairs).
    run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

        # (1) bGDN K pair merging (folding column B_h[:, j2] into B_h[:, j1])
        if ly.mixer == "bgdn":
            nr_a = _norm_resid(run, site_a)
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    continue
                ly = out.layers[l]
                act_k = [u for u in range(D) if ly.k[h, u].any() and ly.k_conv[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                kc = _to_like(ly.k_conv[h, act_k], nr_a)
                k_pre = _causal_depthwise_conv(nr_a @ Wk.T, kc)
                ks = F.silu(k_pre).reshape(-1, len(act_k))
                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                touched_k: set[int] = set()
                for _, j1, j2, ak in k_cands:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    sk = math.sqrt(1.0 + ak * ak)
                    scales = (sk, 1.0) if abs(sk - 1.0) >= 1e-3 else (sk,)
                    for scale_k in scales:
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        col_comb = (
                            c_ly.B[h, :, j1].astype(np.float64)
                            + ak * c_ly.B[h, :, j2].astype(np.float64)
                        ) / scale_k
                        if scale_k != 1.0:
                            c_ly.k_conv[h, j1] = (c_ly.k_conv[h, j1].astype(np.float64) * scale_k).astype(np.float32)
                        c_ly.B[h, :, j1] = col_comb.astype(np.float32)
                        _zero_k_unit(c_ly, h, j2)
                        _cleanup_dead_kq(c_ly, h)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            touched_k.add(j1)
                            touched_k.add(j2)
                            run = _get_run(ok_fn, out, x)
                            break

        # (2) Collinear OV merging across ALL live OV units in layer l (within-head & cross-head!)
        ly = out.layers[l]
        if "ov" in run.layers[l]:
            ov_all = run.layers[l]["ov"]
            live_units = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any()
            ]
            if len(live_units) >= 2 and len(live_units) <= 64:
                flat_idx = [h * D + u for h, u in live_units]
                acts_ov = ov_all[..., flat_idx].reshape(-1, len(live_units))
                ov_cands = _find_linear_pair_merges(acts_ov, list(range(len(live_units))), max_err=0.12)
                touched_u: set[int] = set()
                for _, idx1, idx2, alpha_ov in ov_cands:
                    if idx1 in touched_u or idx2 in touched_u:
                        continue
                    h1, u1 = live_units[idx1]
                    h2, u2 = live_units[idx2]
                    if not out.layers[l].ov[h1, u1, 2].any() or not out.layers[l].ov[h2, u2, 2].any():
                        continue
                    if ly.mixer == "btga":
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h1, u1, 2] = (
                            cand.layers[l].ov[h1, u1, 2].astype(np.float64)
                            + alpha_ov * cand.layers[l].ov[h2, u2, 2].astype(np.float64)
                        ).astype(np.float32)
                        _zero_ov_unit(cand.layers[l], h2, u2)
                        if not _head_alive(cand.layers[l], h2):
                            _zero_head(cand.layers[l], h2)
                    else:
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h2 or uu != u2) and out.layers[l].ov[hh, uu, 2].any()
                        }
                        cand = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                        cand.layers[l].ov[h1, u1, 2] = (
                            cand.layers[l].ov[h1, u1, 2].astype(np.float64)
                            + alpha_ov * out.layers[l].ov[h2, u2, 2].astype(np.float64)
                        ).astype(np.float32)
                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        touched_u.add(idx1)
                        touched_u.add(idx2)
                        run = _get_run(ok_fn, out, x)

    if ev is not None and out is not init_out:
        ev.cur_prep = None
    return lst if out is init_out else canonicalize_gauge(out, center_reads=False, _copy_io=False)


# --- Stage 4a / 4b / 5: reframe & drop slots, sparsify & compact, round --------------------------

def _zero_slots(lst: Listing, dead: np.ndarray) -> None:
    """Zero residual coordinates `dead` across every embedding, read, and write vector."""
    lst.embed[..., dead] = 0.0
    if lst.pos_embed:
        lst.pos[..., dead] = 0.0
    if lst.val_bias is not None:
        lst.val_bias[..., dead] = 0.0
    lst.reads[..., dead] = 0.0
    if lst.readout_router is not None:
        lst.readout_router[0][..., dead] = 0.0
    for ly in lst.layers:
        ly.q[..., dead] = 0.0
        ly.k[..., dead] = 0.0
        ly.ov[..., dead] = 0.0
        ly.mlp[..., dead] = 0.0
        if ly.attn_router is not None:
            ly.attn_router[0][..., dead] = 0.0
        if ly.mlp_router is not None:
            ly.mlp_router[0][..., dead] = 0.0
        if ly.mixer == "bgdn":
            ly.a_read[..., dead] = 0.0
            ly.b_read[..., dead] = 0.0


def _router_is_nondefault(rt: tuple[np.ndarray, np.ndarray] | None) -> bool:
    return rt is not None and (bool(rt[0].any()) or bool(rt[1].any()))


def _simplify_routers(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Prune and snap Block AttnRes routers across all sublayers and readout:
    1. Dead sublayers -> `(0, 0)` (exact 0-KL; omitted in `.etaoin`).
    2. Live routers: try uniform default `(0, 0)` (exact residual sum), else hard single-bank
       pick (`q=0`, argmax bank = 0, others = -30 centered), else static weights (`q=0`, fitted
       log-mean bias), else drop bias (`b=0`) when `q` alone suffices.
    """
    if lst.routing_block_size <= 0:
        return lst
    out = lst
    L, M = out.n_layers, out.mlp_dim

    # Step 0: exact 0-KL cleanup on dead sublayers
    dead_fix = False
    for l, ly in enumerate(out.layers):
        if _router_is_nondefault(ly.attn_router) and not _mixer_alive(ly):
            dead_fix = True
        if _router_is_nondefault(ly.mlp_router) and not (M > 0 and ly.mlp[:, 2].any()):
            dead_fix = True
    if dead_fix:
        c = out.copy(copy_io=False)
        for ly in c.layers:
            if ly.attn_router is not None and not _mixer_alive(ly):
                ly.attn_router = _zero_router(ly.attn_router)
            if ly.mlp_router is not None and not (M > 0 and ly.mlp[:, 2].any()):
                ly.mlp_router = _zero_router(ly.mlp_router)
        out = c
        _accept(ok_fn, out)

    run: Run | None = None

    def _mean_router_weights(cur: Listing, site: str, rt: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
        nonlocal run
        if run is None:
            run = _get_run(ok_fn, cur, x)
        if not run.br_banks or site not in run.br_state:
            return None
        n_fin, cp = run.br_state[site]
        banks = [run.br_banks[k] for k in range(n_fin)]
        if cp is not None:
            banks.append(cp)
        q_r, b_r = rt
        if len(banks) != len(b_r):
            return None
        dev = banks[0].device
        q_t = torch.as_tensor(q_r, dtype=torch.float32, device=dev)
        b_t = torch.as_tensor(b_r, dtype=torch.float32, device=dev)
        T_min = min(b.shape[1] for b in banks)
        scores_list = []
        for k_i, bk in enumerate(banks):
            bk_s = bk[:, -1:] if (T_min == 1 and bk.shape[1] > 1) else bk
            bk_f = bk_s.float()
            bk_n = bk_f * torch.rsqrt(bk_f.square().mean(dim=-1, keepdim=True) + EPS)
            scores_list.append((bk_n * q_t).sum(dim=-1) + b_t[k_i])
        logits_r = torch.stack(scores_list, dim=-1)
        w = F.softmax(logits_r, dim=-1)
        return _np32(w.reshape(-1, len(banks)).mean(dim=0))

    def _try_router_site(cur: Listing, l_idx: int | None, kind: str) -> Listing:
        nonlocal run
        if kind == "readout":
            rt = cur.readout_router
            site = "output"
        elif kind == "attn":
            assert l_idx is not None
            rt = cur.layers[l_idx].attn_router
            site = f"L{l_idx} attn"
        else:
            assert l_idx is not None
            rt = cur.layers[l_idx].mlp_router
            site = f"L{l_idx} mlp"

        if not _router_is_nondefault(rt):
            return cur
        assert rt is not None
        q_r, b_r = rt

        def _make_cand(new_rt: tuple[np.ndarray, np.ndarray]) -> Listing:
            if kind == "readout":
                c = cur.copy(layers=set(), copy_io=False)
                c.readout_router = new_rt
                return c
            assert l_idx is not None
            c = cur.copy(layers={l_idx}, copy_io=False)
            if kind == "attn":
                c.layers[l_idx].attn_router = new_rt
            else:
                c.layers[l_idx].mlp_router = new_rt
            return c

        el = None if kind == "readout" else l_idx
        # 1. Try uniform default (0, 0) — exact residual sum, omitted from .etaoin!
        c0 = _make_cand((np.zeros_like(q_r), np.zeros_like(b_r)))
        if _ok(ok_fn, c0, start_site=site, edit_layer=el):
            _accept(ok_fn, c0, start_site=site, edit_layer=el)
            run = None
            return c0

        # 2. Try hard single-bank pick (q=0, one-hot bias with finite -30 floor)
        w_mean = _mean_router_weights(cur, site, rt)
        if w_mean is not None and len(w_mean) >= 2:
            pick = int(np.argmax(w_mean))
            b_hard = np.full_like(b_r, -30.0, dtype=np.float32)
            b_hard[pick] = 0.0
            b_hard = (b_hard.astype(np.float64) - b_hard.astype(np.float64).mean()).astype(np.float32)
            # Only test if it actually simplifies (drops q or changes non-hard bias)
            if q_r.any() or not np.allclose(b_r, b_hard, atol=1e-2):
                c_hard = _make_cand((np.zeros_like(q_r), b_hard))
                if _ok(ok_fn, c_hard, start_site=site, edit_layer=el):
                    _accept(ok_fn, c_hard, start_site=site, edit_layer=el)
                    run = None
                    return c_hard

        # 3. Try static constant weights (q=0, centered log-mean bias or existing bias)
        if q_r.any():
            b_cands = []
            if w_mean is not None:
                lw = np.log(np.clip(w_mean.astype(np.float64), 1e-12, 1.0))
                b_fit = (lw - lw.mean()).astype(np.float32)
                b_cands.append(b_fit)
            b_cands.append(_center_router((np.zeros_like(q_r), b_r))[1])
            for b_try in b_cands:
                c_stat = _make_cand((np.zeros_like(q_r), b_try))
                if _ok(ok_fn, c_stat, start_site=site, edit_layer=el):
                    _accept(ok_fn, c_stat, start_site=site, edit_layer=el)
                    run = None
                    return c_stat

        # 4. If q is still live and b is non-zero, try dropping b -> 0
        if q_r.any() and b_r.any():
            c_nob = _make_cand((q_r.copy(), np.zeros_like(b_r)))
            if _ok(ok_fn, c_nob, start_site=site, edit_layer=el):
                _accept(ok_fn, c_nob, start_site=site, edit_layer=el)
                run = None
                return c_nob

        return cur

    # Process routers bottom-up (layers 0..L-1 then readout)
    for l in range(L):
        out = _try_router_site(out, l, "attn")
        if M > 0:
            out = _try_router_site(out, l, "mlp")
    out = _try_router_site(out, None, "readout")
    return out


def _prune_downstream_nullspace_writes(lst: Listing, ok_fn) -> Listing:
    """Prune residual write coordinates never read by any downstream live unit, router, or readout
    (strictly gated by `ok_fn` so RMSNorm ballast is preserved whenever causally needed)."""
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d

    def _layer_reads_mask(ly: Layer, include_attn: bool, include_mlp: bool) -> np.ndarray:
        m = np.zeros(d, dtype=bool)
        if include_attn and _mixer_alive(ly):
            m |= ly.q.any(axis=(0, 1))
            m |= ly.k.any(axis=(0, 1))
            m |= ly.ov[:, :, 0].any(axis=(0, 1))
            m |= ly.ov[:, :, 1].any(axis=(0, 1))
            if ly.mixer == "bgdn":
                m |= ly.a_read.any(axis=0)
                m |= ly.b_read.any(axis=0)
            if ly.attn_router is not None:
                m |= ly.attn_router[0].astype(bool)
        if include_mlp and M > 0 and ly.mlp[:, 2].any():
            m |= ly.mlp[:, 0].any(axis=0)
            m |= ly.mlp[:, 1].any(axis=0)
            if ly.mlp_router is not None:
                m |= ly.mlp_router[0].astype(bool)
        return m

    # Accumulate slots read downstream of each sublayer walking backward from readout
    down_mask = out.reads.any(axis=0).copy()
    if out.readout_router is not None:
        down_mask |= out.readout_router[0].astype(bool)

    for l in range(L - 1, -1, -1):
        ly = out.layers[l]
        # L{l} mlp writes -> read by layers > l and readout (down_mask)
        if M > 0 and ly.mlp[:, 2].any():
            null_m = ~down_mask
            if null_m.any() and ly.mlp[:, 2, null_m].any():
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].mlp[:, 2, null_m] = 0.0
                if _ok(ok_fn, c, start_site=f"L{l} mlp", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)
                    ly = out.layers[l]
            down_mask |= _layer_reads_mask(ly, include_attn=False, include_mlp=True)

        # L{l} attn writes -> read by L{l} mlp, layers > l, and readout (down_mask)
        if _mixer_alive(ly):
            null_a = ~down_mask
            if null_a.any() and ly.ov[:, :, 2, null_a].any():
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].ov[:, :, 2, null_a] = 0.0
                if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                    ly = out.layers[l]
            down_mask |= _layer_reads_mask(ly, include_attn=True, include_mlp=False)

    # Embed / pos / val_bias writes in slots unread by ANY live unit/router/readout
    null_emb = ~down_mask
    if null_emb.any():
        has_any = bool(
            out.embed[..., null_emb].any()
            or (out.pos_embed and out.pos is not None and out.pos[..., null_emb].any())
            or (out.val_bias is not None and out.val_bias[..., null_emb].any())
        )
        if has_any:
            c = out.copy(layers=set(), copy_io=True)
            c.embed[..., null_emb] = 0.0
            if c.pos_embed and c.pos is not None:
                c.pos[..., null_emb] = 0.0
            if c.val_bias is not None:
                c.val_bias[..., null_emb] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)

    return out


def _shrink_width_d(lst: Listing, keep: np.ndarray) -> Listing:
    """Permute and shrink residual width `d -> k = len(keep)` with exact `sqrt(d / k)` rescaling
    of all read weights and router queries so `RMSNorm_k(x')` matches `RMSNorm_d(x)`."""
    d_old = lst.d
    k = int(len(keep))
    s = float(math.sqrt(d_old / k)) if k < d_old else 1.0
    p = np.asarray(keep, dtype=np.int64)

    def _scale_read(arr: np.ndarray) -> np.ndarray:
        sub = arr[..., p]
        return (sub.astype(np.float64) * s).astype(np.float32) if s != 1.0 else sub.copy()

    def _slice_rt(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        if rt is None:
            return None
        return (_scale_read(rt[0]), rt[1].copy())

    new_layers: list[Layer] = []
    for ly in lst.layers:
        ov_n = np.zeros((ly.heads, ly.head_dim, 3, k), dtype=np.float32)
        ov_n[:, :, 0] = _scale_read(ly.ov[:, :, 0])
        ov_n[:, :, 1] = _scale_read(ly.ov[:, :, 1])
        ov_n[:, :, 2] = ly.ov[:, :, 2, p].copy()
        if lst.mlp_dim > 0:
            mlp_n = np.zeros((lst.mlp_dim, 3, k), dtype=np.float32)
            mlp_n[:, 0] = _scale_read(ly.mlp[:, 0])
            mlp_n[:, 1] = _scale_read(ly.mlp[:, 1])
            mlp_n[:, 2] = ly.mlp[:, 2, p].copy()
        else:
            mlp_n = np.zeros((0, 3, k), dtype=np.float32)
        new_layers.append(
            Layer(
                mixer=ly.mixer,
                q=_scale_read(ly.q),
                k=_scale_read(ly.k),
                B=ly.B.copy(),
                ov=ov_n,
                mlp=mlp_n,
                gamma=None if ly.gamma is None else ly.gamma.copy(),
                q_conv=None if ly.q_conv is None else ly.q_conv.copy(),
                k_conv=None if ly.k_conv is None else ly.k_conv.copy(),
                v_conv=None if ly.v_conv is None else ly.v_conv.copy(),
                a_read=None if ly.a_read is None else _scale_read(ly.a_read),
                b_read=None if ly.b_read is None else _scale_read(ly.b_read),
                A_log=None if ly.A_log is None else ly.A_log.copy(),
                dt_bias=None if ly.dt_bias is None else ly.dt_bias.copy(),
                attn_router=_slice_rt(ly.attn_router),
                mlp_router=_slice_rt(ly.mlp_router),
            )
        )

    return Listing(
        arch=lst.arch,
        n=lst.n,
        readout=lst.readout,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        heads=lst.heads,
        head_dim=lst.head_dim,
        mlp_dim=lst.mlp_dim,
        d=k,
        vocab=lst.vocab,
        out=lst.out,
        embed=lst.embed[..., p].copy(),
        pos=None if lst.pos is None else lst.pos[..., p].copy(),
        layers=new_layers,
        reads=_scale_read(lst.reads),
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else lst.val_bias[..., p].copy(),
        routing_block_size=lst.routing_block_size,
        readout_router=_slice_rt(lst.readout_router),
    )


def _prune_width_d(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Permute active residual slots to contiguous `0..k-1` (keeping the constant anchor at 0
    when present) and shrink `lst.d -> k` for minimal-width `.etaoin`."""
    d = lst.d
    if d <= 1:
        return lst
    used = np.zeros(d, dtype=bool)
    energy = np.zeros(d, dtype=np.float64)

    def _acc(arr: np.ndarray | None) -> None:
        if arr is None or arr.size == 0:
            return
        nz = arr != 0
        if arr.ndim > 1:
            axes = tuple(range(arr.ndim - 1))
            used[:] |= nz.any(axis=axes)
            energy[:] += np.square(arr.astype(np.float64)).sum(axis=axes)
        else:
            used[:] |= nz
            energy[:] += np.square(arr.astype(np.float64))

    _acc(lst.embed)
    if lst.pos_embed:
        _acc(lst.pos)
    _acc(lst.val_bias)
    _acc(lst.reads)
    if lst.readout_router is not None:
        _acc(lst.readout_router[0])
    for ly in lst.layers:
        if _mixer_alive(ly):
            _acc(ly.q)
            _acc(ly.k)
            _acc(ly.ov)
            if ly.mixer == "bgdn":
                _acc(ly.a_read)
                _acc(ly.b_read)
            if ly.attn_router is not None:
                _acc(ly.attn_router[0])
        if lst.mlp_dim > 0 and ly.mlp[:, 2].any():
            _acc(ly.mlp)
            if ly.mlp_router is not None:
                _acc(ly.mlp_router[0])

    live = np.flatnonzero(used)
    if len(live) == 0:
        live = np.array([0], dtype=np.int64)

    # Preserve constant anchor at slot 0 if present, sort remaining slots by descending energy.
    one_slot: int | None = None
    try:
        run = _get_run(ok_fn, lst, x)
        one_slot = _constant_anchor_slot(run, d)
    except Exception:
        one_slot = None

    order_list = sorted(live.tolist(), key=lambda i: (-energy[i], i))
    if one_slot is not None and one_slot in order_list:
        order_list.remove(one_slot)
        order_list.insert(0, one_slot)

    keep = np.array(order_list, dtype=np.int64)
    if len(keep) == d and np.array_equal(keep, np.arange(d)):
        return lst

    cand = _shrink_width_d(lst, keep)
    cand = canonicalize_gauge(cand, center_reads=False, _copy_io=False)
    if _ok(ok_fn, cand):
        _accept(ok_fn, cand)
        return cand
    return lst


def _stage_reframe_slots(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    force_reframe: bool = True,
    scores: dict[str, np.ndarray] | None = None,
    probe_last: bool = False,
) -> Listing:
    """Stage 4a: RelP-weighted canonical re-framing of the active circuit + dead-slot elimination."""
    out = lst
    d = out.d
    cur_slots = listing_stats(out)["slots"]
    if not force_reframe and cur_slots <= 1:
        return out
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run = _get_run(ok_fn, out, x)
    dev = ev.device if ev is not None else x.device
    dt = ev.dtype if ev is not None else None
    x_eval = ev.x if ev is not None else x

    prep_4a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    Q, W_rot, R_rot = frame.canonical_frame_with_mats(
        out, x_eval, run=run, scores=scores, dtype=dt, device=dev, prepared=prep_4a,
    )
    if not W_rot and not R_rot:
        return out
    cand = canonicalize_gauge(asm.reframe(out, Q, device=dev))
    slot_imp = np.zeros(d)
    for mat in (*W_rot.values(), *R_rot.values()):
        slot_imp += np.diag(mat)
    s_order = np.argsort(-slot_imp)
    lo, hi, best_s, best_cand = 1, d, d, cand

    if ev is not None:
        # Prepare reframed listing ONCE on device and test dead-slot masks with zero re-uploads.
        prep_cand = prepare_listing(cand, device=dev, dtype=ev.dtype, logits_only=True)
        if ev._chunked_kl:
            ev._sync_expected_w(cand.reads, prep_cand.reads)
        frac_s = ok_fn.frac

        def _check_slots(mid_k: int) -> bool:
            mask_np = np.zeros(d, dtype=np.float32)
            mask_np[s_order[:mid_k]] = 1.0
            mask_t = torch.as_tensor(mask_np, dtype=ev.dtype, device=dev)
            return ev.check_with_slot_mask(cand, prep_cand, mask_t, frac=frac_s)

        if probe_last and not force_reframe and cur_slots > 1:
            mid = cur_slots - 1
            if _check_slots(mid):
                best_s = mid
                hi = mid - 1
            else:
                return out
        while lo <= hi:
            mid = (lo + hi) // 2
            if _check_slots(mid):
                best_s = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if not force_reframe and best_s >= cur_slots:
            return out
        if best_s < d:
            best_cand = cand.copy()
            _zero_slots(best_cand, s_order[best_s:])
        if best_cand is not out:
            ev.set_current(best_cand)
        return best_cand

    if probe_last and not force_reframe and cur_slots > 1:
        mid = cur_slots - 1
        c = cand.copy()
        _zero_slots(c, s_order[mid:])
        if _ok(ok_fn, c):
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            return out
    while lo <= hi:
        mid = (lo + hi) // 2
        dead = s_order[mid:]
        c = cand.copy()
        _zero_slots(c, dead)
        if _ok(ok_fn, c):
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            lo = mid + 1
    if not force_reframe and best_s >= cur_slots:
        return out
    if best_cand is not out:
        _accept(ok_fn, best_cand)
    return best_cand


def _compact_units(lst: Listing) -> Listing:
    """Exact gauge symmetry: permute live heads, K neurons (and `B_h` columns), Q neurons (and
    `B_h` rows & `gamma`), OV units (and `v_conv`), and MLP units to contiguous indices 0, 1, ..."""
    out = lst.copy(copy_io=False)
    M = out.mlp_dim

    for ly in out.layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        # 1. Compact live heads
        live_h = np.flatnonzero(ly.ov[:, :, 2].any(axis=(1, 2))).tolist()
        nh_live = len(live_h)
        if nh_live and live_h != list(range(nh_live)):
            q_n = np.zeros_like(ly.q)
            k_n = np.zeros_like(ly.k)
            B_n = np.broadcast_to(eye_D, ly.B.shape).copy()
            ov_n = np.zeros_like(ly.ov)
            q_n[:nh_live] = ly.q[live_h]
            k_n[:nh_live] = ly.k[live_h]
            B_n[:nh_live] = ly.B[live_h]
            ov_n[:nh_live] = ly.ov[live_h]
            ly.q, ly.k, ly.B, ly.ov = q_n, k_n, B_n, ov_n
            if ly.mixer == "btga":
                gm_n = np.ones_like(ly.gamma)
                gm_n[:nh_live] = ly.gamma[live_h]
                ly.gamma = gm_n
            else:
                for attr in ("q_conv", "k_conv", "v_conv", "a_read", "b_read", "A_log", "dt_bias"):
                    arr = getattr(ly, attr)
                    arr_n = np.zeros_like(arr)
                    arr_n[:nh_live] = arr[live_h]
                    setattr(ly, attr, arr_n)

        # 2. Compact K, Q (jointly permuting B_h columns and rows), and OV within each head
        k_any_h = ly.k.any(axis=-1)
        q_any_h = ly.q.any(axis=-1)
        ov_any_h = ly.ov.any(axis=(-2, -1))
        if ly.mixer == "bgdn":
            ov_any_h = ov_any_h | ly.v_conv.any(axis=-1)

        for h in range(H):
            keep_k = np.flatnonzero(k_any_h[h])
            keep_q = np.flatnonzero(q_any_h[h])
            nk, nq = len(keep_k), len(keep_q)

            k_n = np.zeros_like(ly.k[h])
            if nk:
                k_n[:nk] = ly.k[h, keep_k]
            ly.k[h] = k_n

            q_n = np.zeros_like(ly.q[h])
            if nq:
                q_n[:nq] = ly.q[h, keep_q]
            ly.q[h] = q_n

            B_n = eye_D.copy()
            if nq:
                B_n[:nq] = 0.0
                if nk:
                    B_n[:nq, :nk] = ly.B[h][np.ix_(keep_q, keep_k)]
            ly.B[h] = B_n

            if ly.mixer == "btga":
                g_n = np.ones_like(ly.gamma[h])
                if nq:
                    g_n[:nq] = ly.gamma[h, keep_q]
                ly.gamma[h] = g_n
            else:
                kc_n = np.zeros_like(ly.k_conv[h])
                if nk:
                    kc_n[:nk] = ly.k_conv[h, keep_k]
                ly.k_conv[h] = kc_n
                qc_n = np.zeros_like(ly.q_conv[h])
                if nq:
                    qc_n[:nq] = ly.q_conv[h, keep_q]
                ly.q_conv[h] = qc_n

            # Exact 0-KL Hungarian matching to put strongest 1-to-1 Q-K pairs on the diagonal
            if nq and nk:
                _diagonalize_B_head(ly, h)
                if ly.mixer == "btga":
                    b_rows = ly.B[h, :nq]
                    e_rows = eye_D[:nq]
                    is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                        np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                    )
                    if is_one_e.any():
                        ly.B[h, np.flatnonzero(is_one_e)] = e_rows[is_one_e]

            keep_o = np.flatnonzero(ov_any_h[h])
            no = len(keep_o)
            o_n = np.zeros_like(ly.ov[h])
            if no:
                o_n[:no] = ly.ov[h, keep_o]
            ly.ov[h] = o_n
            if ly.mixer == "bgdn":
                vc_n = np.zeros_like(ly.v_conv[h])
                if no:
                    vc_n[:no] = ly.v_conv[h, keep_o]
                ly.v_conv[h] = vc_n

        # 3. Compact live MLP units
        if M > 0:
            keep_m = np.flatnonzero(ly.mlp.any(axis=(-2, -1)))
            nm = len(keep_m)
            m_n = np.zeros_like(ly.mlp)
            if nm:
                m_n[:nm] = ly.mlp[keep_m]
            ly.mlp = m_n

    return out


def _stage_sparsify_compact(lst: Listing, ok_fn) -> Listing:
    """Stage 4b: Relative weight sparsification (vectors, live `B_h` rows, bGDN convs) + exact
    contiguous unit/head compaction."""
    def _thresh_arr(arr: np.ndarray, w_tol: float) -> None:
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        arr[np.abs(arr) < w_tol * nrm] = 0.0

    def _thresh(base: Listing, w_tol: float) -> Listing:
        c = base.copy()
        _thresh_arr(c.embed, w_tol)
        if c.pos_embed:
            _thresh_arr(c.pos, w_tol)
        if c.val_bias is not None:
            _thresh_arr(c.val_bias, w_tol)
        _thresh_arr(c.reads, w_tol)
        if c.readout_router is not None:
            _thresh_arr(c.readout_router[0], w_tol)
            _thresh_arr(c.readout_router[1], w_tol)
            c.readout_router = _center_router(c.readout_router)
        for ly in c.layers:
            _thresh_arr(ly.q, w_tol)
            _thresh_arr(ly.k, w_tol)
            _thresh_arr(ly.ov, w_tol)
            if c.mlp_dim > 0:
                _thresh_arr(ly.mlp, w_tol)
            if ly.attn_router is not None:
                _thresh_arr(ly.attn_router[0], w_tol)
                _thresh_arr(ly.attn_router[1], w_tol)
                ly.attn_router = _center_router(ly.attn_router)
            if ly.mlp_router is not None:
                _thresh_arr(ly.mlp_router[0], w_tol)
                _thresh_arr(ly.mlp_router[1], w_tol)
                ly.mlp_router = _center_router(ly.mlp_router)
            for h in range(ly.heads):
                live_q = [i for i in range(ly.head_dim) if ly.q[h, i].any()]
                if not live_q:
                    continue
                if ly.mixer == "btga":
                    for i in live_q:
                        _thresh_arr(ly.B[h, i], w_tol)
                else:
                    # bGDN has no per-row gamma, so threshold live B_h rows against head max row norm
                    max_rn = max(float(np.linalg.norm(ly.B[h, i])) for i in live_q)
                    if max_rn > 0.0:
                        thr = w_tol * max_rn
                        for i in live_q:
                            row = ly.B[h, i]
                            row[np.abs(row) < thr] = 0.0
            if ly.mixer == "bgdn":
                _thresh_arr(ly.a_read, w_tol)
                _thresh_arr(ly.b_read, w_tol)
                _thresh_arr(ly.q_conv, w_tol)
                _thresh_arr(ly.k_conv, w_tol)
                _thresh_arr(ly.v_conv, w_tol)
        return c

    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    if ev is not None:
        # Run all 7 bisection weight-threshold trials directly on GPU PreparedListing tensors
        # (zero CPU Listing.copy() and zero host->device uploads), applying CPU _thresh ONCE on best_tol!
        base_prep = ev.ensure_prep(lst, logits_only=True)
        dev, dt = base_prep.device, base_prep.dtype
        frac_w = ok_fn.frac

        def _row_nrm(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.float().norm(dim=-1, keepdim=True)

        def _t_mask(t: torch.Tensor | None, nrm: torch.Tensor | None, w_tol: float) -> torch.Tensor | None:
            if t is None or nrm is None:
                return t
            return torch.where(t.float().abs() < w_tol * nrm, torch.zeros_like(t), t)

        emb_nrm = _row_nrm(base_prep.embed)
        pos_nrm = _row_nrm(base_prep.pos)
        vb_nrm = _row_nrm(base_prep.val_bias)
        reads_nrm = _row_nrm(base_prep.reads)
        ro_q_nrm = _row_nrm(base_prep.readout_router_q)
        ro_b_nrm = _row_nrm(base_prep.readout_router_b)

        layer_nrms: list[dict[str, torch.Tensor | None]] = []
        for l_i, (ly, pl) in enumerate(zip(lst.layers, base_prep.layers)):
            info: dict[str, torch.Tensor | None] = {
                "ar_q": _row_nrm(pl.attn_router_q),
                "ar_b": _row_nrm(pl.attn_router_b),
                "mr_q": _row_nrm(pl.mlp_router_q),
                "mr_b": _row_nrm(pl.mlp_router_b),
            }
            if pl.mixer_alive:
                if ly.mixer == "btga":
                    info["W_g"] = _row_nrm(pl.W_g_sub)
                    info["W_v"] = _row_nrm(pl.W_v_sub)
                    info["Wo"] = _row_nrm(pl.Wo_sub)
                    if not pl.all_uniform:
                        info["W_q"] = _row_nrm(pl.W_q_sub)
                        info["W_k"] = _row_nrm(pl.W_k_sub)
                        lh = list(pl.live_heads)
                        lq = list(pl.live_q_cols)
                        b_full_nrm = np.linalg.norm(ly.B[lh][:, lq], axis=-1, keepdims=True).astype(np.float32)
                        info["B"] = torch.as_tensor(np.ascontiguousarray(b_full_nrm), dtype=torch.float32, device=dev)
                else:
                    info["W_all"] = _row_nrm(pl.W_all_sub)
                    info["W_g"] = _row_nrm(pl.W_g_sub)
                    info["Wo"] = _row_nrm(pl.Wo_sub)
                    info["qkv_conv"] = _row_nrm(pl.qkv_conv_sub)
                    info["B_rn"] = None if pl.B_sub is None else pl.B_sub.float().norm(dim=-1)
            if pl.mlp_alive:
                info["W_gu"] = _row_nrm(pl.W_mlp_gu_sub)
                info["W_d"] = _row_nrm(pl.W_mlp_d_sub)
            layer_nrms.append(info)

        lo_w, hi_w = 0.0, 0.35
        best_tol: float | None = None
        d_m = lst.d
        for _ in range(7):
            mid_w = 0.5 * (lo_w + hi_w)
            new_layers: list[PreparedLayer] = []
            for ly, pl, info in zip(lst.layers, base_prep.layers, layer_nrms):
                ar_q_t = _t_mask(pl.attn_router_q, info["ar_q"], mid_w)
                ar_b_t = _t_mask(pl.attn_router_b, info["ar_b"], mid_w)
                mr_q_t = _t_mask(pl.mlp_router_q, info["mr_q"], mid_w)
                mr_b_t = _t_mask(pl.mlp_router_b, info["mr_b"], mid_w)
                pl_t = PreparedLayer(
                    mixer=pl.mixer,
                    mixer_alive=pl.mixer_alive,
                    live_heads=pl.live_heads,
                    all_uniform=pl.all_uniform,
                    B_is_eye=False,
                    live_k_cols=pl.live_k_cols,
                    live_q_cols=pl.live_q_cols,
                    live_ov_cols=pl.live_ov_cols,
                    gamma_sub=pl.gamma_sub,
                    A_log_sub=pl.A_log_sub,
                    dt_bias_sub=pl.dt_bias_sub,
                    mlp_alive=pl.mlp_alive,
                    live_mlp=pl.live_mlp,
                    attn_router_q=ar_q_t,
                    attn_router_q_acc=None if ar_q_t is None else ar_q_t.to(pl.attn_router_q_acc.dtype if pl.attn_router_q_acc is not None else ar_q_t.dtype),
                    attn_router_b=ar_b_t,
                    mlp_router_q=mr_q_t,
                    mlp_router_q_acc=None if mr_q_t is None else mr_q_t.to(pl.mlp_router_q_acc.dtype if pl.mlp_router_q_acc is not None else mr_q_t.dtype),
                    mlp_router_b=mr_b_t,
                )
                if pl.mixer_alive:
                    Hl = len(pl.live_heads)
                    if ly.mixer == "btga":
                        pl_t.W_g_sub = _t_mask(pl.W_g_sub, info["W_g"], mid_w)
                        pl_t.W_v_sub = _t_mask(pl.W_v_sub, info["W_v"], mid_w)
                        pl_t.Wo_sub = _t_mask(pl.Wo_sub, info["Wo"], mid_w)
                        if not pl.all_uniform:
                            pl_t.W_q_sub = _t_mask(pl.W_q_sub, info["W_q"], mid_w)
                            pl_t.W_k_sub = _t_mask(pl.W_k_sub, info["W_k"], mid_w)
                            if pl.B_sub is not None and pl_t.W_q_sub is not None and info["B"] is not None:
                                Ql = len(pl.live_q_cols)
                                q_live = (pl_t.W_q_sub.view(Hl, Ql, d_m) != 0).any(dim=-1, keepdim=True)
                                pl_t.B_sub = torch.where(
                                    q_live & (pl.B_sub.float().abs() < mid_w * info["B"]),
                                    torch.zeros_like(pl.B_sub),
                                    pl.B_sub,
                                )
                    else:
                        pl_t.W_all_sub = _t_mask(pl.W_all_sub, info["W_all"], mid_w)
                        pl_t.W_g_sub = _t_mask(pl.W_g_sub, info["W_g"], mid_w)
                        pl_t.Wo_sub = _t_mask(pl.Wo_sub, info["Wo"], mid_w)
                        pl_t.qkv_conv_sub = _t_mask(pl.qkv_conv_sub, info["qkv_conv"], mid_w)
                        if pl.B_sub is not None and pl_t.W_all_sub is not None and info["B_rn"] is not None:
                            D_l = ly.head_dim
                            HlD = Hl * D_l
                            q_live = (pl_t.W_all_sub[:HlD].view(Hl, D_l, d_m) != 0).any(dim=-1)
                            max_rn = torch.where(
                                q_live, info["B_rn"], torch.zeros_like(info["B_rn"])
                            ).amax(dim=-1, keepdim=True).unsqueeze(-1)
                            pl_t.B_sub = torch.where(
                                q_live.unsqueeze(-1) & (pl.B_sub.float().abs() < mid_w * max_rn),
                                torch.zeros_like(pl.B_sub),
                                pl.B_sub,
                            )
                if pl.mlp_alive:
                    pl_t.W_mlp_gu_sub = _t_mask(pl.W_mlp_gu_sub, info["W_gu"], mid_w)
                    pl_t.W_mlp_d_sub = _t_mask(pl.W_mlp_d_sub, info["W_d"], mid_w)
                new_layers.append(pl_t)

            reads_t = _t_mask(base_prep.reads, reads_nrm, mid_w)
            assert reads_t is not None
            embed_t = _t_mask(base_prep.embed, emb_nrm, mid_w)
            assert embed_t is not None
            ro_q_t = _t_mask(base_prep.readout_router_q, ro_q_nrm, mid_w)
            ro_b_t = _t_mask(base_prep.readout_router_b, ro_b_nrm, mid_w)
            prep_try = PreparedListing(
                device=dev,
                dtype=dt,
                embed=embed_t,
                val_bias=_t_mask(base_prep.val_bias, vb_nrm, mid_w),
                pos=_t_mask(base_prep.pos, pos_nrm, mid_w),
                reads=reads_t,
                layers=new_layers,
                readout_router_q=ro_q_t,
                readout_router_q_acc=None if ro_q_t is None else ro_q_t.to(base_prep.readout_router_q_acc.dtype if base_prep.readout_router_q_acc is not None else ro_q_t.dtype),
                readout_router_b=ro_b_t,
            )
            res_w = interpret(
                lst, ev.x, logits_only=True, return_hidden=ev._chunked_kl, prepared=prep_try
            ).logits
            if ev._chunked_kl:
                ok_w = ev._eval_hidden(
                    res_w, reads_t, None, reads_same=False, frac=frac_w, start_site=None, edit_layer=None, prep_c=None
                )
            else:
                ok_w = ev._eval_logits(
                    res_w, None, frac=frac_w, start_site=None, edit_layer=None, prep_c=None
                )
            if ok_w:
                best_tol = mid_w
                lo_w = mid_w
            else:
                hi_w = mid_w

        best_w = _thresh(lst, best_tol) if best_tol is not None else lst
        if best_w is not lst:
            best_w = canonicalize_gauge(best_w, center_reads=False, _copy_io=False)
        return _compact_units(best_w)

    lo_w, hi_w, best_w = 0.0, 0.35, lst
    for _ in range(7):
        mid_w = 0.5 * (lo_w + hi_w)
        cand = _thresh(lst, mid_w)
        if _ok(ok_fn, cand):
            best_w = cand
            lo_w = mid_w
        else:
            hi_w = mid_w
    if best_w is not lst:
        best_w = canonicalize_gauge(best_w, center_reads=False, _copy_io=False)
    return _compact_units(best_w)


def _round_sig(arr: np.ndarray, sig: int) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    nz = out != 0
    if not nz.any():
        return arr.copy()
    vals = out[nz]
    mag = np.floor(np.log10(np.abs(vals)))
    scale = 10.0 ** (sig - 1 - mag)
    out[nz] = np.round(vals * scale) / scale
    return out.astype(np.float32)


def _round_listing(lst: Listing, sf: int) -> Listing:
    c = lst.copy()
    c.embed = _round_sig(c.embed, sf)
    if c.pos_embed:
        c.pos = _round_sig(c.pos, sf)
    if c.val_bias is not None:
        c.val_bias = _round_sig(c.val_bias, sf)
    c.reads = _round_sig(c.reads, sf)
    if c.readout_router is not None:
        c.readout_router = _center_router((_round_sig(c.readout_router[0], sf), _round_sig(c.readout_router[1], sf)))
    for ly in c.layers:
        ly.q = _round_sig(ly.q, sf)
        ly.k = _round_sig(ly.k, sf)
        ly.B = _round_sig(ly.B, sf)
        ly.ov = _round_sig(ly.ov, sf)
        ly.mlp = _round_sig(ly.mlp, sf)
        if ly.attn_router is not None:
            ly.attn_router = _center_router((_round_sig(ly.attn_router[0], sf), _round_sig(ly.attn_router[1], sf)))
        if ly.mlp_router is not None:
            ly.mlp_router = _center_router((_round_sig(ly.mlp_router[0], sf), _round_sig(ly.mlp_router[1], sf)))
        if ly.mixer == "btga":
            ly.gamma = _round_sig(ly.gamma, sf)
        else:
            ly.q_conv = _round_sig(ly.q_conv, sf)
            ly.k_conv = _round_sig(ly.k_conv, sf)
            ly.v_conv = _round_sig(ly.v_conv, sf)
            ly.a_read = _round_sig(ly.a_read, sf)
            ly.b_read = _round_sig(ly.b_read, sf)
            ly.A_log = _round_sig(ly.A_log, sf)
            ly.dt_bias = _round_sig(ly.dt_bias, sf)
    return c


# --- Public entry points -------------------------------------------------------------------------

def simplify(
    lst: Listing,
    x: torch.Tensor,
    *,
    max_kl: float | None = 0.05,
    max_tail_kl: float | str | None = "auto",
    min_score: float | None = 0.985,
    scalar: bool = False,
    sigfigs: int | None = 2,
    tv_tol: float = 0.06,
    max_rounds: int = 3,
    prune_width: bool = True,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Simplified:
    """Mechanistically simplify a bTGA, Hybrid, or bGDN etaoin listing to a sparse canonical form.

    Fidelity guards (all active constraints must hold against the ORIGINAL listing on `x`):
    - `max_kl`: maximum mean `KL(p_ref || p_new)` in nats (ignored when `scalar=True` or `None`).
    - `max_tail_kl`: maximum worst-1% mean KL (`CVaR_99`) in nats; `'auto'` scales as `20 * max_kl`
      (`None` disables; ignored when `scalar=True`).
    - `min_score`: minimum `1 - RMSE/sd` fidelity for scalar regression (`scalar=True`).
    - `prune_width`: when True (default), permutes active residual slots to `0..k-1` and shrinks
      `d -> k` with exact `sqrt(d / k)` read/router rescaling for minimal-width `.etaoin`.
    - `dtype`/`device`: compute backend for candidate evaluation & RelP (defaults to `float32` on
      `x.device`; pass `device="auto"`/`"mps"`/`"cuda"` for GPU acceleration).
    """
    eff_tail_kl = None if scalar else resolve_tail_kl(max_kl, max_tail_kl)
    dev, dt = _resolve_device_dtype(lst, x, device, dtype)
    ev = _FastEval(
        lst,
        x,
        max_kl=max_kl,
        max_tail_kl=eff_tail_kl,
        min_score=min_score,
        scalar=scalar,
        device=dev,
        dtype=dt,
    )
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
    out = canonicalize_gauge(lst, _copy_io=False)
    ev.cur_lst = out
    ev.cur_prep = None
    # Canonicalization preserves logits exactly; keep cur_metrics/cur_logits without re-running.
    record("0_canonicalize", out)

    # Iterative simplification loop until (units, b_nnz, slots, nnz) converges
    rounds_run = 0
    for rnd in range(max(1, max_rounds)):
        rounds_run = rnd + 1
        before = listing_stats(out, _io_cache=io_stats_cache)
        key_before = (before["units"], before["b_nnz"], before["slots"], before["nnz"])

        f_coarse = 0.02 if rnd == 0 else 0.95
        f_mid = 0.8 if rnd == 0 else 0.95
        f_late = 0.95
        tag = f"r{rnd + 1}"

        step_kl_cap = (0.01 * max_kl) if (rnd == 0 and max_kl is not None and not scalar) else None
        ok_coarse = ev.bind(f_coarse, max_step_kl=step_kl_cap)
        ok_mid = ev.bind(f_mid)
        ok_late = ev.bind(f_late)

        # Stage 1: RelP attribution (reuses GPU weights via PreparedListing)
        scores = relp_attribution(out, ev.x, scalar=scalar, dtype=dt, device=dev, prepared=ev.ensure_prep(out, logits_only=True))
        scores_key = key_before

        # Stage 2a: Coarse drop (pos -> sublayers -> uniform bTGA heads -> dead heads -> routers)
        out = _stage_coarse_drop(out, scores, ok_coarse)
        out = _simplify_routers(out, ev.x, ok_coarse)
        st_2a = record(f"{tag}_2a_coarse_drop", out)

        # Stage 2b: Per-sublayer RelP unit drop (MLP, K, Q, B_h wires, OV)
        if st_2a["units"] != before["units"]:
            scores = relp_attribution(out, ev.x, scalar=scalar, dtype=dt, device=dev, prepared=ev.ensure_prep(out, logits_only=True))
            scores_key = (st_2a["units"], st_2a["b_nnz"], st_2a["slots"], st_2a["nnz"])
        out = _stage_unit_drop(out, ev.x, scores, ok_mid, probe_last=(rnd > 0))
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant K, constant-open OV/MLP, constant Q,
        # collinear SwiGLU, bGDN constant alpha/beta & single-tap convs, and routers)
        nxt = _stage_snap_units(out, ev.x, ok_mid)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        out = _simplify_routers(out, ev.x, ok_mid)
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        nxt = _stage_realign_subsets(out, ev.x, ok_mid, allow_same_rank=(rnd == 0))
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge on bTGA layers
        nxt = _stage_merge_heads(out, ev.x, ok_mid, tv_tol=tv_tol)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        record(f"{tag}_3c_merge_heads", out)

        # Stage 3d: Within-head OV / K / Q merges and within-layer MLP merges
        nxt = _stage_merge_units(out, ev.x, ok_mid)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        st_3d = record(f"{tag}_3d_merge_units", out)

        # Stage 4a: RelP-weighted reframe, downstream-nullspace write pruning & dead-slot elimination
        key_3d = (st_3d["units"], st_3d["b_nnz"], st_3d["slots"], st_3d["nnz"])
        out = _stage_reframe_slots(
            out,
            ev.x,
            ok_late,
            force_reframe=(rnd == 0),
            scores=scores if key_3d == scores_key else None,
            probe_last=(rnd > 0),
        )
        out = _prune_downstream_nullspace_writes(out, ok_late)
        record(f"{tag}_4a_reframe_slots", out)

        # Stage 4b: Weight sparsification & exact index compaction
        out = _stage_sparsify_compact(out, ok_late)
        ev.cur_lst = out
        ev.cur_prep = None
        ev.cur_run = None
        ev.cur_resid_valid_upto = -1
        ev.cur_layer_valid_upto = -1
        ev.cur_logits = None
        ev.cur_hidden = None
        ev._metrics_stale = True
        after = record(f"{tag}_4b_sparsify_compact", out)

        key_after = (after["units"], after["b_nnz"], after["slots"], after["nnz"])
        if key_after >= key_before:
            break

    # Stage 4c: Permute active residual slots to 0..k-1 and shrink d -> k (minimal width)
    ok_final = ev.bind(1.0)
    if prune_width:
        out = _prune_width_d(out, ev.x, ok_final)
        record("4c_prune_width", out)

    # Stage 5: Final decimal rounding (outside the loop)
    used_sigfigs: int | None = None
    if sigfigs is not None:
        for sf in (sigfigs, sigfigs + 1, sigfigs + 2):
            c = _round_listing(out, sf)
            if ok_final(c):
                out = c
                ev.set_current(out)
                used_sigfigs = sf
                break
        record("5_round", out)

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
        "sigfigs": used_sigfigs,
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
    sigfigs: int | None = 2,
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
        sigfigs=sigfigs,
        prune_width=prune_width,
        dtype=dtype,
        device=device,
    )
    return res, x
