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
  - Stage 4a (`reframe_slots`): RelP-weighted canonical re-framing, downstream-nullspace write
    pruning, and dead-slot elimination.
  - Stage 4b (`sparsify_compact`): relative weight sparsification (including `B_h`, bGDN convs,
    routers, `pos`, and softmax-nullspace `reads`) and exact contiguous unit/head compaction
    (permuting `B_h` rows/columns alongside Q/K).
- Stage 4c (`prune_width`): final downstream-nullspace write cleanup and minimal-width residual
  pruning (`d -> k`) with exact `sqrt(d / k)` read/router rescaling.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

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
        inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
        ref_logits: torch.Tensor | None = None,
        ref_hidden: torch.Tensor | None = None,
        ref_reads: torch.Tensor | None = None,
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

        if inject_resid:
            B_in, T_in = int(self.x.shape[0]), int(self.x.shape[1])
            use_br_init = lst.routing_block_size > 0
            inj_norm: dict[tuple[int, str], torch.Tensor] = {}
            for k_inj, v_inj in inject_resid.items():
                t_inj = v_inj.detach()
                if t_inj.device != device or t_inj.dtype != dtype:
                    t_inj = t_inj.to(device=device, dtype=dtype)
                if use_br_init:
                    Tq_k = 1 if (lst.readout == "last" and (k_inj[0] == lst.n_layers - 1 or k_inj[1] == "output")) else T_in
                    if t_inj.ndim == 1:
                        t_inj = t_inj.view(1, 1, int(t_inj.shape[0]))
                    elif t_inj.ndim == 2:
                        t_inj = t_inj.unsqueeze(0)
                    if t_inj.ndim == 3:
                        if int(t_inj.shape[1]) != Tq_k and Tq_k == 1:
                            t_inj = t_inj[:, -1:]
                        if (int(t_inj.shape[0]) == 1 or int(t_inj.shape[1]) == 1) and (
                            int(t_inj.shape[0]) != B_in or int(t_inj.shape[1]) != Tq_k
                        ):
                            t_inj = t_inj.expand(B_in, Tq_k, int(t_inj.shape[2]))
                inj_norm[k_inj] = t_inj
            self.inject_resid: dict[tuple[int, str], torch.Tensor] | None = inj_norm
        else:
            self.inject_resid = None

        self._chunked_kl = (not scalar) and (lst.out >= 4096)
        prep0 = prepare_listing(lst, device=device, dtype=dtype, logits_only=True)
        run0 = interpret(
            lst,
            self.x,
            prepared=prep0,
            logits_only=True,
            return_hidden=self._chunked_kl,
            inject_resid=self.inject_resid,
        )
        self._io_ref: tuple[Listing, PreparedListing] | None = self._io_only_ref(lst, prep0)
        self._ref_reads_arr: np.ndarray | None = None
        self._ref_W_U: torch.Tensor | None = None
        self._orig_W_U: torch.Tensor | None = None
        self.ref_hidden: torch.Tensor | None = None
        self._ext_ref_logits: torch.Tensor | None = None
        self.ref_expected_w: torch.Tensor | None = None
        has_ext_ref = (ref_logits is not None) or (ref_hidden is not None)
        if scalar:
            if ref_logits is not None:
                rl0 = ref_logits.detach().to(device=device, dtype=torch.float32 if dtype == torch.bfloat16 else dtype)
            elif ref_hidden is not None:
                rh_lg = ref_hidden.detach().to(device=device, dtype=dtype) @ prep0.reads.T
                if lst.readout == "last" and rh_lg.ndim == 3 and rh_lg.shape[1] == 1:
                    rh_lg = rh_lg[:, -1]
                rl0 = rh_lg.float() if dtype == torch.bfloat16 else rh_lg
            else:
                rl0 = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_logits = rl0
            self.ref_sd = float(self.ref_logits[..., 0].std().item())
            self.ref_p = None
            self.ref_ent = None
            self.k_tail = 1
        elif self._chunked_kl:
            # Large-vocab LM path (V >= 4096): keep ONLY ref_hidden [n_tok, d] (~16 MB) instead
            # of pinning [B, T, V] ref_logits (0.8-3.3 GB VRAM!), precomputing ref_ent and
            # ref_expected_w = ref_p @ W_U ONCE in 512-token chunks.
            self.ref_logits = None
            self.ref_sd = 0.0
            W_U_f32 = prep0.reads.float()
            W_U_ref_f32 = ref_reads.detach().to(device=device, dtype=torch.float32) if ref_reads is not None else W_U_f32
            self._orig_W_U = W_U_ref_f32
            W_U_ref_T = W_U_ref_f32.T
            d_ref_h = int(W_U_ref_f32.shape[1])
            if ref_hidden is not None:
                self.ref_hidden = ref_hidden.detach().to(device=device, dtype=torch.float32).reshape(-1, d_ref_h)
                n_pred = self.ref_hidden.shape[0]
            elif ref_logits is not None:
                self.ref_hidden = None
                self._ext_ref_logits = ref_logits.detach().reshape(-1, lst.out)
                n_pred = self._ext_ref_logits.shape[0]
            else:
                self.ref_hidden = run0.logits.detach().float().reshape(-1, lst.d)
                n_pred = self.ref_hidden.shape[0]
            self.ref_ent = torch.empty(n_pred, dtype=torch.float32, device=device)
            self.ref_expected_w = torch.empty((n_pred, lst.d), dtype=torch.float32, device=device)
            for s in range(0, n_pred, 512):
                e = min(n_pred, s + 512)
                if self.ref_hidden is not None:
                    rc = self.ref_hidden[s:e] @ W_U_ref_T
                else:
                    assert self._ext_ref_logits is not None
                    rc = self._ext_ref_logits[s:e].to(device=device, dtype=torch.float32)
                lp = F.log_softmax(rc, dim=-1)
                p = lp.exp()
                self.ref_ent[s:e] = (p * lp).sum(dim=-1)
                self.ref_expected_w[s:e] = p @ W_U_f32
            self._ref_reads_arr = lst.reads
            self._ref_W_U = prep0.reads
            self.ref_p = None
            self.k_tail = max(1, math.ceil(0.01 * n_pred))
        else:
            if ref_logits is not None:
                rl0 = ref_logits.detach().to(device=device, dtype=torch.float32 if dtype == torch.bfloat16 else dtype)
            elif ref_hidden is not None:
                rh_lg = ref_hidden.detach().to(device=device, dtype=dtype) @ prep0.reads.T
                if lst.readout == "last" and rh_lg.ndim == 3 and rh_lg.shape[1] == 1:
                    rh_lg = rh_lg[:, -1]
                rl0 = rh_lg.float() if dtype == torch.bfloat16 else rh_lg
            else:
                rl0 = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_logits = rl0
            self.ref_sd = 0.0
            log_p = F.log_softmax(self.ref_logits, dim=-1)
            self.ref_p = log_p.exp()
            self.ref_ent = (self.ref_p * log_p).sum(dim=-1)
            n_pred = self.ref_ent.numel()
            self.k_tail = max(1, math.ceil(0.01 * n_pred))

        self.cur_lst: Listing = lst
        self.cur_prep: PreparedListing | None = prep0
        self.cur_run: Run | None = None
        self.cur_resid_valid_upto: int = -1
        self.cur_layer_valid_upto: int = -1
        self.cur_logits: torch.Tensor | None = None if self._chunked_kl else run0.logits
        self.cur_hidden: torch.Tensor | None = run0.logits if self._chunked_kl else None
        if not has_ext_ref:
            self.cur_metrics: tuple[float | None, float | None, float | None] = (
                (1.0, None, None) if scalar else (None, 0.0, 0.0)
            )
        elif self._chunked_kl:
            self.cur_metrics = self._chunked_hidden_kl(run0.logits, prep0.reads, reads_same=True)
        else:
            self.cur_metrics = self.metrics(run0.logits)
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

    def _inject_at(self, l: int, kind: str, Tq: int) -> torch.Tensor | None:
        if not self.inject_resid:
            return None
        t = self.inject_resid.get((l, kind))
        if t is None:
            return None
        if t.shape[1] != Tq and Tq == 1:
            return t[:, -1:]
        return t

    def _ref_n_tok(self) -> int:
        if self.ref_hidden is not None:
            return int(self.ref_hidden.shape[0])
        if self._ext_ref_logits is not None:
            return int(self._ext_ref_logits.shape[0])
        assert self.ref_ent is not None
        return int(self.ref_ent.numel())

    def _ref_logits_chunk(self, s: int, e: int) -> torch.Tensor:
        if self.ref_hidden is not None:
            assert self._orig_W_U is not None
            return (self.ref_hidden[s:e] @ self._orig_W_U.T).float()
        assert self._ext_ref_logits is not None
        return self._ext_ref_logits[s:e].to(device=self.device, dtype=torch.float32)

    def _sync_expected_w(self, reads_arr: np.ndarray, W_U_t: torch.Tensor) -> None:
        """Ensure `self.ref_expected_w` matches `W_U_t` (`reads_arr`) for exact hidden-state KL."""
        if not self._chunked_kl or reads_arr is self._ref_reads_arr:
            return
        n_pred = self._ref_n_tok()
        W_U_f32 = W_U_t.float()
        exp_w = torch.empty((n_pred, W_U_f32.shape[1]), dtype=torch.float32, device=self.device)
        for s in range(0, n_pred, 512):
            e = min(n_pred, s + 512)
            p = F.softmax(self._ref_logits_chunk(s, e), dim=-1)
            exp_w[s:e] = p @ W_U_f32
        self.ref_expected_w = exp_w
        self._ref_reads_arr = reads_arr
        self._ref_W_U = W_U_t

    def _chunked_kl_metrics(self, logits: torch.Tensor, chunk: int = 512) -> tuple[None, float, float]:
        lf = logits.reshape(-1, logits.shape[-1])
        n_tok = self._ref_n_tok()
        per_pred = torch.empty(n_tok, dtype=torch.float32, device=lf.device)
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            rc = self._ref_logits_chunk(s, e)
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
            assert self.ref_ent is not None
            for s in range(0, n_tok, chunk):
                e = min(n_tok, s + chunk)
                hc = hf[s:e]
                lc = hc @ W_U_T
                lse = _logsumexp_f32(lc)
                p_ref = F.softmax(self._ref_logits_chunk(s, e), dim=-1)
                dot = (p_ref * lc.float()).sum(dim=-1)
                pp = (self.ref_ent[s:e] + lse - dot).clamp_min(0.0)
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

    @staticmethod
    def _io_only_ref(lst: Listing, prep: PreparedListing) -> tuple[Listing, PreparedListing]:
        """Keep ONLY IO fields (embed/pos/val_bias/reads/readout_router) so `_io_ref` never pins layers."""
        return (replace(lst, layers=[]), replace(prep, layers=[]))

    @staticmethod
    def _router_changed(prev_lst: Listing, lst: Listing, site: str) -> bool:
        if lst.routing_block_size <= 0 and prev_lst.routing_block_size <= 0:
            return False
        if site == "output":
            r0, r1 = prev_lst.readout_router, lst.readout_router
        else:
            parts = site.split()
            li = int(parts[0][1:])
            ly0, ly1 = prev_lst.layers[li], lst.layers[li]
            if parts[1] == "mlp":
                r0, r1 = ly0.mlp_router, ly1.mlp_router
            else:
                r0, r1 = ly0.attn_router, ly1.attn_router
        if r0 is r1:
            return False
        if r0 is None or r1 is None:
            return True
        return not (
            (r0[0] is r1[0] or np.array_equal(r0[0], r1[0]))
            and (r0[1] is r1[1] or np.array_equal(r0[1], r1[1]))
        )

    def release_prep(self, *, drop_io: bool = False) -> None:
        """Drop cached `cur_prep` / `_last_ok` (and optionally `_io_ref`) to free GPU/CPU weights."""
        self.cur_prep = None
        self._last_ok = None
        if drop_io:
            self._io_ref = None

    def set_current(self, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
        if lst is self.cur_lst:
            return
        prev_lst = self.cur_lst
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
                self._io_ref = self._io_only_ref(lst, ok_prep)
            if eff_site is not None and self.cur_run is not None:
                si = self.order[eff_site]
                self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
                self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
                if self._router_changed(prev_lst, lst, eff_site) and eff_site in self.cur_run.resid:
                    self.cur_run.resid = {k: v for k, v in self.cur_run.resid.items() if k != eff_site}
            else:
                self.cur_run = None
                self.cur_resid_valid_upto = -1
                self.cur_layer_valid_upto = -1
            self._br_bank_cache = None
            self._last_ok = None
            return
        # Unchecked update (e.g. exact gauge canonicalization / compaction)
        self.cur_lst = lst
        self.cur_prep = None
        self._metrics_stale = True
        self._br_bank_cache = None
        if start_site is not None and self.cur_run is not None:
            si = self.order[start_site]
            self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
            self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
            if self._router_changed(prev_lst, lst, start_site) and start_site in self.cur_run.resid:
                self.cur_run.resid = {k: v for k, v in self.cur_run.resid.items() if k != start_site}
        else:
            self.cur_run = None
            self.cur_resid_valid_upto = -1
            self.cur_layer_valid_upto = -1
        self.cur_logits = None
        self.cur_hidden = None

    def invalidate_run(self) -> None:
        """Drop cached `cur_run` and block-routing bank cache to release GPU activations."""
        self.cur_run = None
        self.cur_resid_valid_upto = -1
        self.cur_layer_valid_upto = -1
        self._br_bank_cache = None

    def ensure_prep(self, lst: Listing, *, logits_only: bool = True) -> PreparedListing:
        if lst is self.cur_lst:
            if self.cur_prep is None:
                self.cur_prep = prepare_listing(
                    lst, device=self.device, dtype=self.dtype, logits_only=logits_only, reuse_io=self._io_ref
                )
                self._io_ref = self._io_only_ref(lst, self.cur_prep)
            elif not logits_only:
                missing = [i for i, pl in enumerate(self.cur_prep.layers) if _pl_missing_full(pl)]
                if missing:
                    self.cur_prep = self.cur_prep.with_layers(missing, lst, logits_only=False)
                    self._io_ref = self._io_only_ref(lst, self.cur_prep)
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
            if (
                self.cur_run is not None
                and self.cur_resid_valid_upto >= need
                and resid_site in self.cur_run.resid
            ):
                return self.cur_run
        elif self.cur_run is not None and self.cur_layer_valid_upto >= self.order["output"]:
            return self.cur_run

        prep = self.ensure_prep(lst, logits_only=True)
        ret_hid = self._chunked_kl
        resume_idx = (
            min(self.cur_resid_valid_upto, self.cur_layer_valid_upto + 1)
            if resid_site is None
            else self.cur_resid_valid_upto
        )
        if self.cur_run is not None and resume_idx > 0:
            resume_site = self.sites[resume_idx]
            # M1: prune dead suffix entries strictly after `resume_idx` before resuming so old
            # suffix activations don't overlap with newly computed suffix activations in VRAM.
            base_run = self.cur_run
            base_run.logits = None
            for s_dead in self.sites[resume_idx + 1 :]:
                base_run.resid.pop(s_dead, None)
                base_run.br_state.pop(s_dead, None)
            if lst.routing_block_size > 0 and resume_site in base_run.br_state:
                n_fin_keep = base_run.br_state[resume_site][0]
                for k_b in list(base_run.br_banks):
                    if k_b >= n_fin_keep:
                        base_run.br_banks.pop(k_b, None)
            M_l = lst.mlp_dim
            for l_i in range(min(lst.n_layers, len(base_run.layers))):
                if self.order[f"L{l_i} attn"] >= resume_idx:
                    base_run.layers[l_i].clear()
                elif M_l > 0 and self.order[f"L{l_i} mlp"] >= resume_idx:
                    for k_m in [k for k in base_run.layers[l_i] if k.startswith("mlp")]:
                        base_run.layers[l_i].pop(k_m, None)
            self._br_bank_cache = None
            run = interpret(
                lst,
                self.x,
                base=base_run,
                start_site=resume_site,
                prepared=prep,
                defer_units=False,
                return_hidden=ret_hid,
                slim_cache=True,
                inject_resid=self.inject_resid,
            )
            layers_valid = resume_idx <= self.cur_layer_valid_upto + 1
        else:
            self.cur_run = None
            self._br_bank_cache = None
            run = interpret(
                lst,
                self.x,
                prepared=prep,
                defer_units=False,
                return_hidden=ret_hid,
                slim_cache=True,
                inject_resid=self.inject_resid,
            )
            layers_valid = True
        self.cur_run = run
        self.cur_resid_valid_upto = self.order["output"]
        if layers_valid:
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
                hid = interpret(
                    lst, self.x, prepared=prep, logits_only=True, return_hidden=True, inject_resid=self.inject_resid
                ).logits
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
            lg = interpret(lst, self.x, prepared=prep, logits_only=True, inject_resid=self.inject_resid).logits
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
            lf = self.cur_logits.reshape(-1, self.cur_logits.shape[-1])
            n_tok = self._ref_n_tok()
            V = lf.shape[-1]
            if lf.device.type == "mps":
                sum_abs_f = 0.0
                max_abs_f = 0.0
                for s in range(0, n_tok, 512):
                    e = min(n_tok, s + 512)
                    d_c = (lf[s:e].float() - self._ref_logits_chunk(s, e)).abs()
                    sum_abs_f += float(d_c.sum().item())
                    max_abs_f = max(max_abs_f, float(d_c.max().item()))
                return sum_abs_f / float(n_tok * V), max_abs_f
            sum_abs = torch.zeros((), dtype=torch.float64, device=lf.device)
            max_abs = torch.zeros((), dtype=torch.float32, device=lf.device)
            for s in range(0, n_tok, 512):
                e = min(n_tok, s + 512)
                d_c = (lf[s:e].float() - self._ref_logits_chunk(s, e)).abs()
                sum_abs += d_c.sum(dtype=torch.float64)
                max_abs = torch.maximum(max_abs, d_c.amax())
            mae = float((sum_abs / float(n_tok * V)).item())
            return mae, float(max_abs.item())
        if self.cur_hidden is None:
            self.current_metrics(lst)
        assert self.cur_hidden is not None
        prep = self.ensure_prep(lst, logits_only=True)
        hf = self.cur_hidden.reshape(-1, self.cur_hidden.shape[-1])
        W_U_T = prep.reads.T
        n_tok = hf.shape[0]
        V = prep.reads.shape[0]
        if hf.device.type == "mps":
            sum_abs_f = 0.0
            max_abs_f = 0.0
            for s in range(0, n_tok, 512):
                e = min(n_tok, s + 512)
                d_c = ((hf[s:e] @ W_U_T).float() - self._ref_logits_chunk(s, e)).abs()
                sum_abs_f += float(d_c.sum().item())
                max_abs_f = max(max_abs_f, float(d_c.max().item()))
            return sum_abs_f / float(n_tok * V), max_abs_f
        sum_abs = torch.zeros((), dtype=torch.float64, device=hf.device)
        max_abs = torch.zeros((), dtype=torch.float32, device=hf.device)
        for s in range(0, n_tok, 512):
            e = min(n_tok, s + 512)
            d_c = ((hf[s:e] @ W_U_T).float() - self._ref_logits_chunk(s, e)).abs()
            sum_abs += d_c.sum(dtype=torch.float64)
            max_abs = torch.maximum(max_abs, d_c.amax())
        mae = float((sum_abs / float(n_tok * V)).item())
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
            if cand.reads is not self.cur_lst.reads and hasattr(prep_c, "with_reads"):
                prep_c = prep_c.with_reads(cand.reads)
            if cand.readout_router is not self.cur_lst.readout_router and hasattr(prep_c, "with_readout_router"):
                prep_c = prep_c.with_readout_router(cand.readout_router)
        elif edit_layer is not None and cand.d == self.cur_lst.d:
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = base_prep.with_layer(edit_layer, cand.layers[edit_layer], cand, part=part, logits_only=True)
            if cand.reads is not self.cur_lst.reads and hasattr(prep_c, "with_reads"):
                prep_c = prep_c.with_reads(cand.reads)
            if cand.readout_router is not self.cur_lst.readout_router and hasattr(prep_c, "with_readout_router"):
                prep_c = prep_c.with_readout_router(cand.readout_router)
        elif (
            start_site == "output"
            and cand.d == self.cur_lst.d
            and cand.reads is self.cur_lst.reads
            and hasattr(self.ensure_prep(self.cur_lst, logits_only=True), "with_readout_router")
        ):
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = base_prep.with_readout_router(cand.readout_router)
        elif (
            start_site == "output"
            and cand.d == self.cur_lst.d
            and cand.readout_router is self.cur_lst.readout_router
            and hasattr(self.ensure_prep(self.cur_lst, logits_only=True), "with_reads")
        ):
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = base_prep.with_reads(cand.reads)
        elif self._chunked_kl:
            prep_c = prepare_listing(
                cand,
                device=self.device,
                dtype=self.dtype,
                logits_only=True,
                reuse_io=self._io_ref if (self._io_ref is not None and cand.d == self._io_ref[0].d) else None,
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
                inject_resid=self.inject_resid,
            ).logits
        elif prep_c is not None:
            res = interpret(
                cand,
                self.x,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                inject_resid=self.inject_resid,
            ).logits
        else:
            res = interpret(
                cand,
                self.x,
                dtype=self.dtype,
                device=self.device,
                logits_only=True,
                return_hidden=self._chunked_kl,
                inject_resid=self.inject_resid,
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
            inject_resid=self.inject_resid,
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
            inject_resid=self.inject_resid,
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
            inject_resid=self.inject_resid,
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

    def check_routers(
        self,
        cand: Listing,
        updates: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray] | None]],
        *,
        start_site: str | None = None,
        frac: float = 1.0,
        max_step_kl: float | None = None,
    ) -> bool:
        """Evaluate router-only edits via `PreparedListing.with_router` (4 KB upload, zero layer copies)."""
        base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
        prep_c = base_prep
        has_wr = hasattr(prep_c, "with_router")
        fallback_layers: dict[int, str] = {}
        for l_idx, kind, rt in updates:
            if kind == "readout":
                prep_c = prep_c.with_readout_router(rt)
            elif has_wr:
                assert l_idx is not None
                prep_c = prep_c.with_router(l_idx, kind, rt)
            else:
                assert l_idx is not None
                prev = fallback_layers.get(l_idx)
                fallback_layers[l_idx] = kind if (prev is None or prev == kind) else "both"
        if fallback_layers:
            prep_c = prep_c.with_layers(fallback_layers, cand, logits_only=True)
        can_resume = (
            start_site is not None
            and self.cur_run is not None
            and cand.d == self.cur_lst.d
            and self.cur_resid_valid_upto >= self.order[start_site]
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
                inject_resid=self.inject_resid,
            ).logits
        else:
            res = interpret(
                cand,
                self.x,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                inject_resid=self.inject_resid,
            ).logits
        el = updates[0][0] if len(updates) == 1 else None
        if self._chunked_kl:
            reads_same = cand.reads is self._ref_reads_arr
            W_U_t = self._ref_W_U if (reads_same and self._ref_W_U is not None) else prep_c.reads
            return self._eval_hidden(
                res,
                W_U_t,
                cand,
                reads_same=reads_same,
                frac=frac,
                start_site=start_site,
                edit_layer=el,
                prep_c=prep_c,
                max_step_kl=max_step_kl,
            )
        return self._eval_logits(
            res,
            cand,
            frac=frac,
            start_site=start_site,
            edit_layer=el,
            prep_c=prep_c,
            max_step_kl=max_step_kl,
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


def _cleanup_dead_kq(ly: Layer, h: int, *, preserve_rmsnorm_ballast: bool = False) -> None:
    """Clean up dead Q/K units and dead B_h wires inside head `h`.

    When `preserve_rmsnorm_ballast=True` (used by strictly 0-KL `canonicalize_gauge`), nonzero
    `btga` Q/K vectors that have zero `B_h` row/col or `gamma == 0` are preserved whenever the
    head still has any nonzero score contribution (since they still enter `RMSNorm_D(q/k)` and
    alter softmax temperature); only genuinely zero-activation channels or completely dead-score
    heads are zeroed.
    """
    D = ly.q.shape[1]
    eye = np.eye(D, dtype=np.float32)

    q_any = ly.q[h].any(axis=-1)
    b_row_any = ly.B[h].any(axis=-1)
    if ly.mixer == "btga":
        if preserve_rmsnorm_ballast:
            k_any0 = ly.k[h].any(axis=-1)
            eff_q = q_any & b_row_any & (ly.gamma[h] != 0.0)
            has_score = bool(eff_q.any() and k_any0.any() and ly.B[h][np.ix_(eff_q, k_any0)].any())
            if not has_score:
                # Entire score matrix is identically zero -> uniform attention, 0-KL to drop all Q/K
                ly.q[h] = 0.0
                ly.k[h] = 0.0
                ly.B[h] = eye
                ly.gamma[h] = 1.0
                return
            dead_q = ~q_any
        else:
            dead_q = (~q_any) | (~b_row_any) | (ly.gamma[h] == 0.0)
    else:
        q_conv_any = ly.q_conv[h].any(axis=-1)
        if preserve_rmsnorm_ballast:
            k_eff0 = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
            eff_q = q_any & q_conv_any & b_row_any
            has_score = bool(eff_q.any() and k_eff0.any() and ly.B[h][np.ix_(eff_q, k_eff0)].any())
            if not has_score:
                ly.q[h] = 0.0
                ly.k[h] = 0.0
                ly.q_conv[h] = 0.0
                ly.k_conv[h] = 0.0
                ly.B[h] = eye
                return
            dead_q = (~q_any) | (~q_conv_any)
        else:
            dead_q = (~q_any) | (~b_row_any) | (~q_conv_any)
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

    # Second pass: Q rows that lost all live K targets become dead (skip when preserving norm ballast)
    if not preserve_rmsnorm_ballast:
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
        if ly.mixer == "btga":
            nnz += int(np.count_nonzero(ly.gamma != 1.0))
        else:
            _track(ly.a_read)
            _track(ly.b_read)
            nnz += int(np.count_nonzero(ly.A_log))
            nnz += int(np.count_nonzero(ly.dt_bias))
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
    """Exact 0-KL gauge symmetry: jointly permute Q channels (rows of `B_h`, plus `gamma`/`q_conv`)
    and K channels (columns of `B_h`, plus `k_conv`) so the maximum-weight 1-to-1 Q-K matching sits
    contiguously on the diagonal `(0, 0) .. (m-1, m-1)`, while keeping every dead Q row at exact
    identity `e_i`."""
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
    # O(D) fast-path: skip scipy linear_sum_assignment if Q/K are already contiguous at 0..m-1
    # and B_sub is strictly diagonal (common on compiled/already-canonicalized heads!).
    nq_l, nk_l = len(q_live), len(k_live)
    m_min = min(nq_l, nk_l)
    if (
        int(q_live[-1]) == nq_l - 1
        and int(k_live[-1]) == nk_l - 1
        and (B_sub > 0).sum() == m_min
    ):
        diag_sub = np.diag(B_sub[:m_min, :m_min])
        if (diag_sub > 0).all() and (m_min <= 1 or bool(np.all(diag_sub[:-1] >= diag_sub[1:]))):
            return
    from scipy.optimize import linear_sum_assignment

    r_ind, c_ind = linear_sum_assignment(-B_sub)
    matched: list[tuple[float, int, int]] = []
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        w = float(B_sub[ri, ci])
        if w > 0.0:
            matched.append((w, int(q_live[ri]), int(k_live[ci])))
    if not matched:
        return
    # Order matched pairs by descending matching weight so strongest pairs sit at 0..m-1
    matched.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_q = {qi for _, qi, _ in matched}
    used_k = {ki for _, _, ki in matched}
    q_perm = (
        [qi for _, qi, _ in matched]
        + [int(qi) for qi in q_live if int(qi) not in used_q]
        + [i for i in range(D) if i not in used_q and not ly.q[h, i].any()]
    )
    k_perm = (
        [ki for _, _, ki in matched]
        + [int(ki) for ki in k_live if int(ki) not in used_k]
        + [j for j in range(D) if j not in used_k and not ly.k[h, j].any()]
    )
    if q_perm == list(range(D)) and k_perm == list(range(D)):
        return
    pq = np.array(q_perm, dtype=np.int64)
    pk = np.array(k_perm, dtype=np.int64)
    ly.q[h] = ly.q[h, pq].copy()
    ly.k[h] = ly.k[h, pk].copy()
    if ly.mixer == "btga":
        ly.gamma[h] = ly.gamma[h, pq].copy()
    else:
        ly.q_conv[h] = ly.q_conv[h, pq].copy()
        ly.k_conv[h] = ly.k_conv[h, pk].copy()
    ly.B[h] = ly.B[h][np.ix_(pq, pk)].copy()
    # Restore every dead Q row to exact identity `e_i` so no phantom Q units are ever emitted!
    dead_q = ~ly.q[h].any(axis=-1)
    if dead_q.any():
        ly.B[h, dead_q] = np.eye(D, dtype=np.float32)[dead_q]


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


def canonicalize_gauge(
    lst: Listing,
    *,
    center_reads: bool = True,
    _copy_io: bool = True,
    in_place: bool = False,
    layers: Iterable[int] | None = None,
) -> Listing:
    """Exact 0-loss gauge normalization:
    - bTGA: `||v||=1` (OV), positive dominant write sign, unit-norm active `B_h` rows absorbed
      into `gamma` (with positive dominant `B` entry), dead-by-zero cleanup.
    - bGDN: positive-scale balancing `||q_read||=1`, `||k_read||=1`, `||v_read||=1` folded into
      `q_conv`/`k_conv`/`v_conv` (never flipping signs across SiLU), dead-by-zero cleanup without
      disturbing `RMSNorm_D(out_raw)` on live heads.
    - MLP: `||up||=1`, positive dominant write sign.
    - Readout: mean-centered rows for classification (`out > 1`).
    """
    layer_idx = None if layers is None else set(layers)
    out = lst if in_place else lst.copy(layers=layer_idx, copy_io=_copy_io)
    M = out.mlp_dim
    target_layers = out.layers if layer_idx is None else [out.layers[l] for l in sorted(layer_idx)]

    for ly in target_layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        for h in range(H):
            if not _head_alive(ly, h):
                _zero_head(ly, h)
                continue

            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)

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
                # Exact 0-KL positive-scale balancing + joint sign orientation (dominant conv tap > 0)
                nq = np.linalg.norm(ly.q[h].astype(np.float64), axis=-1)
                ql = nq > 0.0
                if ql.any():
                    q_idx = np.flatnonzero(ql)
                    qc = ly.q_conv[h, q_idx]
                    dom_q = qc[np.arange(len(q_idx)), np.argmax(np.abs(qc), axis=-1)]
                    sgn_q = np.where(dom_q < 0.0, -1.0, 1.0)
                    ly.q[h, q_idx] = ((ly.q[h, q_idx].astype(np.float64) / nq[q_idx, None]) * sgn_q[:, None]).astype(np.float32)
                    ly.q_conv[h, q_idx] = ((qc.astype(np.float64) * nq[q_idx, None]) * sgn_q[:, None]).astype(np.float32)
                nk = np.linalg.norm(ly.k[h].astype(np.float64), axis=-1)
                kl = nk > 0.0
                if kl.any():
                    k_idx = np.flatnonzero(kl)
                    kc = ly.k_conv[h, k_idx]
                    dom_k = kc[np.arange(len(k_idx)), np.argmax(np.abs(kc), axis=-1)]
                    sgn_k = np.where(dom_k < 0.0, -1.0, 1.0)
                    ly.k[h, k_idx] = ((ly.k[h, k_idx].astype(np.float64) / nk[k_idx, None]) * sgn_k[:, None]).astype(np.float32)
                    ly.k_conv[h, k_idx] = ((kc.astype(np.float64) * nk[k_idx, None]) * sgn_k[:, None]).astype(np.float32)
                nv = np.linalg.norm(ly.ov[h, :, 1].astype(np.float64), axis=-1)
                dead_v = (nv == 0.0) | (~ly.v_conv[h].any(axis=-1))
                if dead_v.any():
                    ly.ov[h, dead_v] = 0.0
                    ly.v_conv[h, dead_v] = 0.0
                live_v = ~dead_v
                if live_v.any():
                    v_idx = np.flatnonzero(live_v)
                    vc = ly.v_conv[h, v_idx]
                    dom_v = vc[np.arange(len(v_idx)), np.argmax(np.abs(vc), axis=-1)]
                    sgn_v = np.where(dom_v < 0.0, -1.0, 1.0)
                    ly.ov[h, v_idx, 1] = ((ly.ov[h, v_idx, 1].astype(np.float64) / nv[v_idx, None]) * sgn_v[:, None]).astype(np.float32)
                    ly.v_conv[h, v_idx] = ((vc.astype(np.float64) * nv[v_idx, None]) * sgn_v[:, None]).astype(np.float32)
                    zero_w = live_v & (~ly.ov[h, :, 2].any(axis=-1))
                    if zero_w.any():
                        ly.ov[h, zero_w, 0] = 0.0
                # Exact 0-KL constant-alpha gauge: when a_read == 0, fold (A_log, dt_bias) into A_log = 0
                if not ly.a_read[h].any() and float(ly.A_log[h]) != 0.0:
                    dt_b = float(ly.dt_bias[h])
                    sp = dt_b if dt_b > 20.0 else math.log1p(math.exp(max(dt_b, -50.0)))
                    g_abs = math.exp(float(ly.A_log[h])) * sp
                    ly.A_log[h] = np.float32(0.0)
                    if g_abs <= 1e-10:
                        ly.dt_bias[h] = np.float32(-25.0)
                    elif g_abs > 20.0:
                        ly.dt_bias[h] = np.float32(g_abs)
                    else:
                        ly.dt_bias[h] = np.float32(math.log(math.expm1(g_abs)))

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

        # Diagonalize B_h on every live head (exact 0-KL Q/K-channel permutation)
        for h in range(H):
            if _head_alive(ly, h):
                _diagonalize_B_head(ly, h)
                q_live = ly.q[h].any(axis=-1)
                if ly.mixer == "btga":
                    if q_live.any():
                        q_idx = np.flatnonzero(q_live)
                        b_rows = ly.B[h, q_idx]
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                            np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            ly.B[h, q_idx[is_one_e]] = e_rows[is_one_e]
                else:  # bgdn: exact 0-KL sign normalization of B_h (exact even with RMSNorm eps!);
                    # positive global scale normalization is gated by ok_fn in Stage 3a!
                    if q_live.any():
                        q_idx = np.flatnonzero(q_live)
                        b_live = ly.B[h, q_idx].astype(np.float64)
                        diag_vals = np.array([b_live[ii, qi] for ii, qi in enumerate(q_idx)], dtype=np.float64)
                        if np.abs(diag_vals).max() > 1e-8:
                            c_dom = float(diag_vals[int(np.argmax(np.abs(diag_vals)))])
                        else:
                            flat_i = int(np.argmax(np.abs(b_live)))
                            c_dom = float(b_live.reshape(-1)[flat_i])
                        if c_dom < -1e-8:
                            ly.B[h, q_idx] = (-b_live).astype(np.float32)
                            ly.ov[h, :, 2] = (-ly.ov[h, :, 2].astype(np.float64)).astype(np.float32)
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

    if layer_idx is None and out.readout_router is not None:
        out.readout_router = _center_router(out.readout_router)

    if center_reads and out.out > 1:
        r_mu = out.reads.mean(axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
        if np.any(r_mu != 0.0):
            r_c = out.reads - r_mu
            # Do not densify already-sparse clean readouts (e.g. one-hot / binary single-slot readouts)
            if int(np.count_nonzero(r_c)) <= int(np.count_nonzero(out.reads)):
                out.reads = r_c
    return out


def _finalize_stage_gauge(lst: Listing, out: Listing, init_out: Listing) -> Listing:
    """Canonicalize ONLY layers modified by a stage (already private copies, never aliasing `init_out`)."""
    if out is init_out:
        return lst
    edited = [l for l, ly in enumerate(out.layers) if ly is not init_out.layers[l]]
    return canonicalize_gauge(out, center_reads=False, _copy_io=False, in_place=True, layers=edited)


# --- Helpers: anchor slot, K/Q pruning, kurtosis privilege check, rank-1 merging -----------------

def _constant_anchor_slot_from_resid(r_emb: torch.Tensor, d: int) -> int | None:
    """Slot with a genuinely near-constant nonzero mean embedding (`one_slot`) from `[B, T, d]`."""
    emb = r_emb.reshape(-1, d).float()
    mu = _np32(emb.mean(0))
    sd = _np32(emb.std(0))
    abs_mu = np.abs(mu)
    max_rms = float(np.sqrt(np.mean(mu * mu + sd * sd)))
    if max_rms <= 1e-6:
        return None
    strong = abs_mu > 1e-3 * max_rms
    # Prefer strictly near-constant slots (`sd < 0.2 * |mu|`), picking largest `|mu|`
    strict = strong & (sd < 0.2 * abs_mu)
    if strict.any():
        idx = np.flatnonzero(strict)
        return int(idx[int(np.argmax(abs_mu[idx]))])
    # Mild fallback (`sd < 0.5 * |mu|`), maximizing signal-to-variation ratio
    mild = strong & (sd < 0.5 * abs_mu)
    if mild.any():
        idx = np.flatnonzero(mild)
        score = abs_mu[idx] / (sd[idx] + 0.1 * abs_mu[idx])
        return int(idx[int(np.argmax(score))])
    return None


def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with a genuinely near-constant nonzero mean embedding (`one_slot`), guarding against
    picking a high-variance non-zero-mean input coordinate over a true constant bias slot."""
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes)
    return _constant_anchor_slot_from_resid(emb, d)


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
            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)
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
            _cleanup_dead_kq(ly, h, preserve_rmsnorm_ballast=True)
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
        n_pairs = len(ci_np)
        n_need = len(needed)
        if n_need >= 64 and n_pairs < (n_need * n_need) // 8:
            # Sparse pair regime (e.g. M=2752 MLP with <=4096 surviving pairs): compute only the
            # needed pair dots in 512-pair chunks instead of 6 dense [n_need, n_need] GEMMs!
            g_sq_all = (G_s * G_s).sum(dim=0)
            v_sq_all = (V_s * V_s).sum(dim=0)
            a_sq_all = (A_s * A_s).sum(dim=0)
            w_sq_all = (W_s * W_s).sum(dim=1)
            g1_sq = g_sq_all[ci_t]
            g2_sq = g_sq_all[cj_t]
            o1_sq = v_sq_all[ci_t]
            s11 = a_sq_all[ci_t]
            s22 = a_sq_all[cj_t]
            t11 = w_sq_all[ci_t]
            t22 = w_sq_all[cj_t]
            g12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            o12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            s12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            t12 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            b_sq = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            b_a2 = torch.empty(n_pairs, dtype=torch.float32, device=dev)
            for s_p in range(0, n_pairs, 512):
                e_p = min(n_pairs, s_p + 512)
                ci_c = ci_t[s_p:e_p]
                cj_c = cj_t[s_p:e_p]
                Gi, Gj = G_s[:, ci_c], G_s[:, cj_c]
                Vi, Vj = V_s[:, ci_c], V_s[:, cj_c]
                Ai, Aj = A_s[:, ci_c], A_s[:, cj_c]
                g12[s_p:e_p] = (Gi * Gj).sum(dim=0)
                o12[s_p:e_p] = (Vi * Vj).sum(dim=0)
                s12[s_p:e_p] = (Ai * Aj).sum(dim=0)
                t12[s_p:e_p] = (W_s[ci_c] * W_s[cj_c]).sum(dim=1)
                b_sq[s_p:e_p] = ((Gi * Gi) * (Vj * Vj)).sum(dim=0)
                b_a2[s_p:e_p] = (Gi * (Aj * Vj)).sum(dim=0)
        else:
            GG = G_s.T @ G_s
            VV = V_s.T @ V_s
            AA = A_s.T @ A_s
            WW = W_s @ W_s.T
            G2V2 = (G_s * G_s).T @ (V_s * V_s)
            G_AV = G_s.T @ (A_s * V_s)

            g1_sq, g2_sq, g12 = GG[ci_t, ci_t], GG[cj_t, cj_t], GG[ci_t, cj_t]
            s11, s22, s12 = AA[ci_t, ci_t], AA[cj_t, cj_t], AA[ci_t, cj_t]
            t11, t22, t12 = WW[ci_t, ci_t], WW[cj_t, cj_t], WW[ci_t, cj_t]
            o1_sq, o12 = VV[ci_t, ci_t], VV[cj_t, ci_t]
            b_sq, b_a2 = G2V2[ci_t, cj_t], G_AV[ci_t, cj_t]

        alpha = g12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905)

        target_sq = (s11 * t11 + s22 * t22 + 2.0 * s12 * t12).clamp_min(0.0)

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


def _find_cross_head_bilinear_merges(
    g1: torch.Tensor,
    o1: torch.Tensor,
    v1: np.ndarray,
    w1: np.ndarray,
    a1: list[int],
    g2: torch.Tensor,
    o2: torch.Tensor,
    v2: np.ndarray,
    w2: np.ndarray,
    a2: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
    """Vectorized rectangular Gram prefilter + scorer for cross-head bilinear OV merges (`h1` vs `h2`).

    Matches the exact algebra of `_best_bilinear_merge_vectors` via 6 rectangular GEMMs
    (`G1^T G2`, `O1^T O2`, `A1^T A2`, `W1 W2^T`, `(G1^2)^T (O2^2)`, `G1^T (A2*O2)`) directly on
    device tensors, replacing the `O(D^2)` Python double loop.
    """
    if not a1 or not a2:
        return []
    if g1.device.type != "cpu":
        dev = g1.device
        G1_f = g1.detach().float()
        G2_f = g2.detach().float()
        G12 = G1_f.T @ G2_f
        g1_sq = (G1_f * G1_f).sum(dim=0)[:, None]
        g2_sq = (G2_f * G2_f).sum(dim=0)[None, :]
        alpha = G12 / g1_sq.clamp_min(1e-30)
        g_res_sq = (g2_sq - alpha * alpha * g1_sq).clamp_min(0.0) / g2_sq.clamp_min(1e-30)
        g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.0905)
        if not bool(g_ok.any().item()):
            return []

        O1_f = o1.detach().float()
        O2_f = o2.detach().float()
        A1_f = G1_f * O1_f
        A2_f = G2_f * O2_f
        W1_f = torch.as_tensor(np.ascontiguousarray(w1), dtype=torch.float32, device=dev)
        W2_f = torch.as_tensor(np.ascontiguousarray(w2), dtype=torch.float32, device=dev)

        O12 = O1_f.T @ O2_f
        A12 = A1_f.T @ A2_f
        W12 = W1_f @ W2_f.T
        G2O2 = (G1_f * G1_f).T @ (O2_f * O2_f)
        G1_A2O2 = G1_f.T @ (A2_f * O2_f)

        o1_sq = (O1_f * O1_f).sum(dim=0)[:, None]
        s11 = (A1_f * A1_f).sum(dim=0)[:, None]
        s22 = (A2_f * A2_f).sum(dim=0)[None, :]
        t11 = (W1_f * W1_f).sum(dim=1)[:, None]
        t22 = (W2_f * W2_f).sum(dim=1)[None, :]
        target_sq = (s11 * t11 + s22 * t22 + 2.0 * A12 * W12).clamp_min(0.0)
        inf_t = torch.full_like(G12, float("inf"))

        ok_a = g_ok & (o1_sq > 1e-20)
        c_a = alpha * (O12 / o1_sq.clamp_min(1e-30))
        diff_a = ((c_a * c_a * s11 - 2.0 * c_a * A12 + s22) * t22).clamp_min(0.0)
        err_a = torch.where(
            ok_a,
            torch.where(target_sq > 1e-24, (diff_a / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_a)),
            inf_t,
        )

        ok_b = g_ok & (t11 > 1e-20)
        c_b = alpha * (W12 / t11.clamp_min(1e-30))
        diff_b = (c_b * c_b * G2O2 * t11 + s22 * t22 - 2.0 * c_b * G1_A2O2 * W12).clamp_min(0.0)
        err_b = torch.where(
            ok_b,
            torch.where(target_sq > 1e-24, (diff_b / target_sq.clamp_min(1e-24)).sqrt(), torch.zeros_like(diff_b)),
            inf_t,
        )

        use_b = err_b < err_a
        best_err = torch.where(use_b, err_b, err_a)
        surv = (best_err < max_err).nonzero(as_tuple=False)
        if surv.numel() == 0:
            return []
        si = surv[:, 0]
        sj = surv[:, 1]
        s_ij = surv.cpu().tolist()
        s_err = best_err[si, sj].cpu().to(torch.float64).tolist()
        s_is_b = use_b[si, sj].cpu().tolist()
        s_coef = torch.where(use_b, c_b, c_a)[si, sj].cpu().to(torch.float64).tolist()
        cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for (i, j), err_v, is_b_v, coef_v in zip(s_ij, s_err, s_is_b, s_coef):
            if is_b_v:
                cands.append((err_v, a1[i], a2[j], v1[i] + coef_v * v2[j], w1[i]))
            else:
                cands.append((err_v, a1[i], a2[j], v1[i], w1[i] + coef_v * w2[j]))
        cands.sort(key=lambda t: t[0])
        return cands

    G1_n = _np64(g1)
    G2_n = _np64(g2)
    G12 = G1_n.T @ G2_n
    g1_sq = np.sum(G1_n * G1_n, axis=0)[:, None]
    g2_sq = np.sum(G2_n * G2_n, axis=0)[None, :]
    alpha = G12 / np.maximum(g1_sq, 1e-300)
    g_res_sq = np.maximum(0.0, g2_sq - alpha * alpha * g1_sq) / np.maximum(g2_sq, 1e-300)
    g_ok = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (alpha > 0.0) & (g_res_sq <= 0.09)
    if not g_ok.any():
        return []

    O1_n = _np64(o1)
    O2_n = _np64(o2)
    A1_n = G1_n * O1_n
    A2_n = G2_n * O2_n
    O12 = O1_n.T @ O2_n
    A12 = A1_n.T @ A2_n
    W12 = w1 @ w2.T
    G2O2 = (G1_n * G1_n).T @ (O2_n * O2_n)
    G1_A2O2 = G1_n.T @ (A2_n * O2_n)

    o1_sq = np.sum(O1_n * O1_n, axis=0)[:, None]
    s11 = np.sum(A1_n * A1_n, axis=0)[:, None]
    s22 = np.sum(A2_n * A2_n, axis=0)[None, :]
    t11 = np.sum(w1 * w1, axis=1)[:, None]
    t22 = np.sum(w2 * w2, axis=1)[None, :]
    target_sq = np.maximum(0.0, s11 * t11 + s22 * t22 + 2.0 * A12 * W12)

    ok_a = g_ok & (o1_sq > 1e-20)
    c_a = alpha * (O12 / np.maximum(o1_sq, 1e-300))
    diff_a = np.maximum(0.0, (c_a * c_a * s11 - 2.0 * c_a * A12 + s22) * t22)
    err_a = np.where(
        ok_a,
        np.where(target_sq > 1e-24, np.sqrt(diff_a / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    ok_b = g_ok & (t11 > 1e-20)
    c_b = alpha * (W12 / np.maximum(t11, 1e-300))
    diff_b = np.maximum(0.0, c_b * c_b * G2O2 * t11 + s22 * t22 - 2.0 * c_b * G1_A2O2 * W12)
    err_b = np.where(
        ok_b,
        np.where(target_sq > 1e-24, np.sqrt(diff_b / np.maximum(target_sq, 1e-24)), 0.0),
        np.inf,
    )

    use_b = err_b < err_a
    best_err = np.where(use_b, err_b, err_a)
    si_n, sj_n = np.nonzero(best_err < max_err)
    cands = []
    for i, j in zip(si_n.tolist(), sj_n.tolist()):
        if bool(use_b[i, j]):
            cands.append((float(best_err[i, j]), a1[i], a2[j], v1[i] + float(c_b[i, j]) * v2[j], w1[i]))
        else:
            cands.append((float(best_err[i, j]), a1[i], a2[j], v1[i], w1[i] + float(c_a[i, j]) * w2[j]))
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

def _stage_coarse_drop(
    lst: Listing,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform bTGA heads, dead heads, and depleted head-finish cleanup."""
    out = lst
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac_c = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    max_step_kl_c = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None
    use_br = out.routing_block_size > 0

    if layer_set is None and out.pos_embed and out.pos.any():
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
        if out.pos.any():
            # On compact discrete tasks, fold exact 0-KL median positional offset into `embed` so
            # BOS/EOS-only models expose zero rows in `pos` before per-position pruning!
            if out.vocab is not None and out.vocab <= 256:
                pos_med = np.median(out.pos.astype(np.float64), axis=0, keepdims=True)
                if np.abs(pos_med).max() > 1e-6:
                    c_med = out.copy(layers=(), copy_io=True)
                    c_med.embed = (c_med.embed.astype(np.float64) + pos_med).astype(np.float32)
                    c_med.pos = (c_med.pos.astype(np.float64) - pos_med).astype(np.float32)
                    c_med.pos[np.abs(c_med.pos) < 1e-6] = 0.0
                    if (
                        float(np.square(c_med.pos.astype(np.float64)).sum())
                        < 0.99 * float(np.square(out.pos.astype(np.float64)).sum())
                        and _ok(ok_fn, c_med)
                    ):
                        out = c_med
                        _accept(ok_fn, out)
            # Per-position pruning by ascending row norm (e.g. BOS-only pos[0] with pos[1:] -> 0)
            live_p = np.flatnonzero(out.pos.any(axis=-1))
            if len(live_p) > 1:
                p_nrm = np.linalg.norm(out.pos[live_p].astype(np.float64), axis=-1)
                ord_p = live_p[np.argsort(p_nrm, kind="stable")]
                lo_p, hi_p, best_p = 1, len(ord_p) - 1, None
                while lo_p <= hi_p:
                    mid_p = (lo_p + hi_p) // 2
                    c = out.copy(layers=(), copy_io=True)
                    c.pos[ord_p[:mid_p]] = 0.0
                    if _ok(ok_fn, c):
                        best_p = c
                        lo_p = mid_p + 1
                    else:
                        hi_p = mid_p - 1
                if best_p is not None:
                    out = best_p
                    _accept(ok_fn, out)

    if layer_set is None and out.val_bias is not None and out.val_bias.any():
        c = out.copy(layers=(), copy_io=True)
        c.val_bias[:] = 0.0
        if _ok(ok_fn, c):
            out = c
            _accept(ok_fn, out)

    sublayers: list[tuple[float, int, str]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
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
                    inj_s = ev._inject_at(l, kind, int(r_next.shape[1]))
                    if inj_s is not None:
                        r_next = r_next + inj_s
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
        if layer_set is not None and l not in layer_set:
            continue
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
        for l, ly in enumerate(out.layers) if ly.mixer == "btga" and (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    qk_heads.sort(key=lambda t: (t[0], t[1]))
    if len(qk_heads) < 16:
        for _, l, h in qk_heads:
            site = f"L{l} attn"
            c = out.copy(layers={l}, copy_io=False)
            _zero_btga_qk(c.layers[l], h)
            if _ok(ok_fn, c, start_site=site, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site, edit_layer=l)
                run_2a = None
    else:
        # W2b: RelP-ordered probe-1 + bisection + bounded max_miss=3 tail scan on large head counts
        def _try_unif_prefix(pref: list[tuple[float, int, int]]) -> tuple[Listing, str] | None:
            l_set = {l_i for _, l_i, _ in pref}
            min_l = min(l_set)
            site_p = f"L{min_l} attn"
            c_p = out.copy(layers=l_set, copy_io=False)
            for _, l_i, h_i in pref:
                _zero_btga_qk(c_p.layers[l_i], h_i)
            ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
            if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                return c_p, site_p
            return None

        best_k_u = 0
        best_u_res: tuple[Listing, str] | None = None
        failed_u_k: set[int] = set()
        r1_u = _try_unif_prefix(qk_heads[:1])
        if r1_u is not None:
            best_k_u = 1
            best_u_res = r1_u
            lo_u, hi_u = 2, len(qk_heads)
            while lo_u <= hi_u:
                mid_u = (lo_u + hi_u) // 2
                rm_u = _try_unif_prefix(qk_heads[:mid_u])
                if rm_u is not None:
                    best_k_u = mid_u
                    best_u_res = rm_u
                    lo_u = mid_u + 1
                else:
                    failed_u_k.add(mid_u)
                    hi_u = mid_u - 1
        else:
            failed_u_k.add(1)
        if best_k_u > 0 and best_u_res is not None:
            out, site_u = best_u_res
            _accept(ok_fn, out, start_site=site_u)
            run_2a = None
        misses_u = 0
        for idx_u in range(best_k_u, len(qk_heads)):
            if misses_u >= 3:
                break
            if idx_u == best_k_u and (best_k_u + 1) in failed_u_k:
                misses_u += 1
                continue
            _, l, h = qk_heads[idx_u]
            site = f"L{l} attn"
            c = out.copy(layers={l}, copy_io=False)
            _zero_btga_qk(c.layers[l], h)
            if _ok(ok_fn, c, start_site=site, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site, edit_layer=l)
                run_2a = None
                misses_u = 0
            else:
                misses_u += 1

    # Try constant-QK / uniform-recurrence head collapse on bGDN layers (exact bGDN analogue of
    # uniform bTGA heads: collapses entire Q/K/q_conv/k_conv/B_h to 1-channel `one_slot` pair!)
    bgdn_qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "bgdn" and (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h)
        and (
            int(ly.q[h].any(axis=-1).sum()) > 1
            or int(ly.k[h].any(axis=-1).sum()) > 1
            or int(np.count_nonzero(ly.q[h])) > 1
            or int(np.count_nonzero(ly.k[h])) > 1
            or int(np.count_nonzero(ly.q_conv[h])) > 1
            or int(np.count_nonzero(ly.k_conv[h])) > 1
        )
    ]
    if bgdn_qk_heads and ev is not None:
        if run_2a is None:
            run_2a = ev.ensure_run(out)
        one_s_2a = _constant_anchor_slot(run_2a, out.d)
        if one_s_2a is not None:
            bgdn_qk_heads.sort(key=lambda t: (t[0], t[1]))
            prefilter_qk = len(bgdn_qk_heads) > 16
            bgdn_layer_cache: dict[int, tuple] = {}
            misses_bgdn = 0
            for _, l, h in bgdn_qk_heads:
                if not _head_alive(out.layers[l], h):
                    continue
                site = f"L{l} attn"
                if run_2a is None:
                    run_2a = ev.ensure_run(out)
                    bgdn_layer_cache.clear()
                ly_l = out.layers[l]
                D_l = ly_l.head_dim
                is_last_l = out.readout == "last" and l == L - 1
                at_l = slice(-1, None) if is_last_l else slice(None)
                if l not in bgdn_layer_cache:
                    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
                    lh = list(pl_l.live_heads)
                    h_to_hi = {hh: idx for idx, hh in enumerate(lh)}
                    nr_a_2a = _norm_resid(run_2a, site)
                    B_n, T_n = nr_a_2a.shape[0], nr_a_2a.shape[1]
                    Tq_n = 1 if is_last_l else T_n
                    Hl = len(lh)
                    HlD = Hl * D_l
                    all_lin = nr_a_2a @ pl_l.W_all_sub.T
                    qkv_lin, raw_a_l, raw_b_l = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                    q_full_l, k_full_l, v_act_l = fused_qkv_conv_silu_l2norm(
                        qkv_lin, pl_l.qkv_conv_sub, n_heads=Hl, head_dim=D_l, eps=EPS
                    )
                    sig_g_l = torch.sigmoid(nr_a_2a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, Hl, D_l)
                    q_var_l = _np32(1.0 - q_full_l[:, at_l].float().mean(dim=(0, 1)).square().sum(dim=-1))
                    k_var_l = _np32(1.0 - k_full_l.float().mean(dim=(0, 1)).square().sum(dim=-1))
                    nr_one_2a = float(nr_a_2a[..., one_s_2a].mean().item())
                    bgdn_layer_cache[l] = (
                        pl_l, h_to_hi, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l, q_var_l, k_var_l, nr_one_2a,
                    )
                pl_l, h_to_hi, nr_a_2a, raw_a_l, raw_b_l, v_act_l, sig_g_l, q_var_l, k_var_l, nr_one_2a = bgdn_layer_cache[l]
                if h not in h_to_hi or abs(nr_one_2a) < 0.05:
                    continue
                hi = h_to_hi[h]
                if prefilter_qk and (float(q_var_l[hi]) >= 0.5 or float(k_var_l[hi]) >= 0.5):
                    continue
                sgn_one = 1.0 if nr_one_2a >= 0.0 else -1.0
                B_n, T_n = nr_a_2a.shape[0], nr_a_2a.shape[1]
                Tq_n = 1 if is_last_l else T_n
                ov_h = run_2a.layers[l]["ov"][:, :, h * D_l : (h + 1) * D_l]
                Wo_h = pl_l.Wo_sub[hi * D_l : (hi + 1) * D_l]
                write_old_h = ov_h @ Wo_h

                q_act_0 = _silu_f32(nr_a_2a[..., one_s_2a] * (4.0 * sgn_one))
                q_u_0 = l2norm(q_act_0.unsqueeze(-1), EPS).squeeze(-1)
                q_1 = nr_a_2a.new_zeros(B_n, Tq_n, 1, D_l)
                q_1[:, :, 0, 0] = q_u_0[:, at_l]
                k_1 = nr_a_2a.new_zeros(B_n, T_n, 1, D_l)
                k_1[:, :, 0, 0] = q_u_0
                v_1 = v_act_l[:, :, hi : hi + 1]
                raw_a_1 = raw_a_l[:, :, hi : hi + 1]
                raw_b_1 = raw_b_l[:, :, hi : hi + 1]
                A_log_1 = pl_l.A_log_sub[hi : hi + 1]
                dt_b_1 = pl_l.dt_bias_sub[hi : hi + 1]
                gate_dt = torch.float32 if nr_a_2a.dtype in (torch.float16, torch.bfloat16) else nr_a_2a.dtype
                if (not is_last_l) and nr_a_2a.dtype != torch.float64 and should_use_fla_gdn(nr_a_2a.device, T_n, D_l):
                    out_raw_1, _ = fla_gdn_recurrence(
                        q=q_1, k=k_1, v=v_1, scale=D_l**-0.5,
                        b_logits=raw_b_1, raw_decay=raw_a_1, A_log=A_log_1, dt_bias=dt_b_1, need_state=False,
                    )
                else:
                    decay_1 = gdn_decay(raw_a_1, A_log_1, dt_b_1).transpose(1, 2)
                    beta_1 = (2.0 * torch.sigmoid(raw_b_1.to(gate_dt))).transpose(1, 2)
                    out_raw_1, _ = gdn_recurrence(
                        (q_1 * (D_l**-0.5)).transpose(1, 2),
                        k_1.transpose(1, 2),
                        v_1.transpose(1, 2),
                        None,
                        beta_1,
                        decay_h=decay_1,
                        b_logits=raw_b_1,
                        raw_decay=raw_a_1,
                        A_log=A_log_1,
                        dt_bias=dt_b_1,
                        last_only=is_last_l,
                    )
                o_1 = F.rms_norm(out_raw_1, (D_l,), None, EPS).to(nr_a_2a.dtype)[:, :, 0]
                write_new_h = (sig_g_l[:, :, hi] * o_1) @ Wo_h

                accepted_h = False
                for w_sign in (1.0, -1.0):
                    delta_w = (write_new_h if w_sign > 0.0 else -write_new_h) - write_old_h
                    if use_br:
                        next_site, br_cand = br_state_with_delta(out, run_2a, site, delta_w)
                        ok_h, res_h = ev.check_from_br(
                            br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    else:
                        next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                        r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] + delta_w)
                        inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                        if inj_a is not None:
                            r_next = r_next + inj_a
                        ok_h, res_h = ev.check_from_resid(
                            r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                        )
                    if ok_h:
                        c = out.copy(layers={l}, copy_io=False)
                        c_ly = c.layers[l]
                        c_ly.q[h] = 0.0
                        c_ly.k[h] = 0.0
                        c_ly.q_conv[h] = 0.0
                        c_ly.k_conv[h] = 0.0
                        c_ly.B[h] = np.eye(D_l, dtype=np.float32)
                        c_ly.q[h, 0, one_s_2a] = np.float32(sgn_one)
                        c_ly.k[h, 0, one_s_2a] = np.float32(sgn_one)
                        c_ly.q_conv[h, 0, -1] = np.float32(4.0)
                        c_ly.k_conv[h, 0, -1] = np.float32(4.0)
                        if w_sign < 0.0:
                            c_ly.ov[h, :, 2] = (-c_ly.ov[h, :, 2].astype(np.float64)).astype(np.float32)
                        out = c
                        _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                        run_2a = None
                        bgdn_layer_cache.clear()
                        accepted_h = True
                        misses_bgdn = 0
                        break
                if not accepted_h:
                    misses_bgdn += 1
                    if prefilter_qk and misses_bgdn >= 4:
                        break

    # Drop dead heads (both bTGA and bGDN) — zero-upload via check_from_br / check_from_resid
    live_heads = [
        (float(scores["ov"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if (layer_set is None or l in layer_set)
        for h in range(ly.heads)
        if _head_alive(ly, h)
    ]
    live_heads.sort(key=lambda t: (t[0], t[1]))

    def _try_drop_single_head(l: int, h: int) -> bool:
        nonlocal out, run_2a
        if not _head_alive(out.layers[l], h):
            return False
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
                    inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                    if inj_a is not None:
                        r_next = r_next + inj_a
                    ok_h, res_h = ev.check_from_resid(
                        r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c
                    )
                if ok_h:
                    c = out.copy(layers={l}, copy_io=False)
                    _zero_head(c.layers[l], h)
                    out = c
                    _accept_fast_2a(out, res_h, ev._last_metrics, l, site, "attn")
                    run_2a = None
                    return True
                return False
        c = out.copy(layers={l}, copy_io=False)
        _zero_head(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)
            run_2a = None
            return True
        return False

    if len(live_heads) < 16:
        for _, l, h in live_heads:
            _try_drop_single_head(l, h)
    else:
        # W2b: RelP-ordered probe-1 + bisection + bounded max_miss=3 tail scan on large head counts
        start_idx_dh = 0
        misses_dh = 0
        failed_dh_k: set[int] = set()
        if _try_drop_single_head(live_heads[0][1], live_heads[0][2]):
            start_idx_dh = 1
            rem_dh = live_heads[1:]

            def _try_dead_prefix(pref: list[tuple[float, int, int]]) -> tuple[Listing, str] | None:
                l_set = {l_i for _, l_i, _ in pref}
                min_l = min(l_set)
                site_p = f"L{min_l} attn"
                c_p = out.copy(layers=l_set, copy_io=False)
                for _, l_i, h_i in pref:
                    _zero_head(c_p.layers[l_i], h_i)
                ed_kw = {"edit_layer": min_l} if len(l_set) == 1 else {"edit_layers": {l_i: "attn" for l_i in l_set}}
                if _ok(ok_fn, c_p, start_site=site_p, **ed_kw):
                    return c_p, site_p
                return None

            best_k_dh = 0
            best_dh_res: tuple[Listing, str] | None = None
            if rem_dh:
                lo_d, hi_d = 1, len(rem_dh)
                while lo_d <= hi_d:
                    mid_d = (lo_d + hi_d) // 2
                    rm_d = _try_dead_prefix(rem_dh[:mid_d])
                    if rm_d is not None:
                        best_k_dh = mid_d
                        best_dh_res = rm_d
                        lo_d = mid_d + 1
                    else:
                        failed_dh_k.add(mid_d)
                        hi_d = mid_d - 1
            if best_k_dh > 0 and best_dh_res is not None:
                out, site_d = best_dh_res
                _accept(ok_fn, out, start_site=site_d)
                run_2a = None
            start_idx_dh = 1 + best_k_dh
            for idx_d in range(start_idx_dh, len(live_heads)):
                if misses_dh >= 3:
                    break
                if idx_d == start_idx_dh and (best_k_dh + 1) in failed_dh_k:
                    misses_dh += 1
                    continue
                if _try_drop_single_head(live_heads[idx_d][1], live_heads[idx_d][2]):
                    misses_dh = 0
                else:
                    misses_dh += 1
        else:
            misses_dh = 1
            for idx_d in range(1, len(live_heads)):
                if misses_dh >= 3:
                    break
                if _try_drop_single_head(live_heads[idx_d][1], live_heads[idx_d][2]):
                    misses_dh = 0
                else:
                    misses_dh += 1

    # Head-finish cleanup: when a head has >=50% of its OV channels already zeroed (e.g. peeled)
    # and <=16 live OV channels left, explicitly test dropping the remaining live OV channels
    # (raw zero-drop first, then mean-absorbed drop) as a single coarse move to free all Q/K/B/convs.
    finish_heads: list[tuple[float, int, int]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        D_l = ly.head_dim
        for h in range(ly.heads):
            if not _head_alive(ly, h):
                continue
            n_live_ov = int(ly.ov[h, :, 2].any(axis=-1).sum())
            if 0 < n_live_ov <= 16 and 2 * n_live_ov <= D_l:
                finish_heads.append((float(scores["ov"][l, h, :D_l].sum()), l, h))
    finish_heads.sort(key=lambda t: (t[0], t[1]))
    if finish_heads:
        for _, l, h in finish_heads:
            if not _head_alive(out.layers[l], h):
                continue
            if _try_drop_single_head(l, h):
                continue
            # Mean-absorbed whole-head finish check
            if ev is None:
                continue
            site = f"L{l} attn"
            if run_2a is None:
                run_2a = ev.ensure_run(out)
            if "ov" not in run_2a.layers[l] or "attn write" not in run_2a.layers[l]:
                continue
            ly_l = out.layers[l]
            H_l, D_l = ly_l.heads, ly_l.head_dim
            ov_all_l = run_2a.layers[l]["ov"]
            ov_h = ov_all_l[:, :, h * D_l : (h + 1) * D_l]
            prep_l = ev.ensure_prep(out, logits_only=True).layers[l]
            if prep_l.Wo is not None:
                Wo_h = prep_l.Wo[h * D_l : (h + 1) * D_l]
            else:
                Wo_h = _to_like(ly_l.ov[h, :, 2], ov_h)
            write_h = ov_h @ Wo_h
            wh_mu_t = write_h.reshape(-1, out.d).float().mean(dim=0)
            wh_mu_np = _np64(wh_mu_t)
            if float(np.linalg.norm(wh_mu_np)) < 1e-4:
                continue
            # Fast GPU pre-check: if ideal mean-ablation of head h fails, skip carrier search!
            delta_m = wh_mu_t.view(1, 1, out.d).to(write_h.dtype) - write_h
            if use_br:
                next_site, br_cand = br_state_with_delta(out, run_2a, site, delta_m)
                ok_m, _ = ev.check_from_br(br_cand, next_site, frac=frac_c, max_step_kl=max_step_kl_c)
            else:
                next_site = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
                at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
                r_next = run_2a.resid[site][:, at_l] + (run_2a.layers[l]["attn write"] + delta_m)
                inj_a = ev._inject_at(l, "attn", int(r_next.shape[1]))
                if inj_a is not None:
                    r_next = r_next + inj_a
                ok_m, _ = ev.check_from_resid(r_next, next_site, frac=frac_c, max_step_kl=max_step_kl_c)
            if not ok_m:
                continue

            c_drop = out.copy(layers={l}, copy_io=False)
            _zero_head(c_drop.layers[l], h)
            absorbed = False

            # Target (a): same-layer constant-open surviving OV carrier in another head ch != h
            if _mixer_alive(c_drop.layers[l]):
                ov_f = ov_all_l.reshape(-1, H_l * D_l).float()
                ov_mu = _np32(ov_f.mean(dim=0))
                ov_sd = _np32(ov_f.std(dim=0))
                live_m = c_drop.layers[l].ov[:, :, 2].any(axis=-1).reshape(-1)
                abs_mu = np.abs(ov_mu)
                ok_car = live_m & (abs_mu > 0.1) & (ov_sd < 0.05 * abs_mu)
                if ok_car.any():
                    cand_i = np.flatnonzero(ok_car)
                    best_ci = int(cand_i[int(np.argmin(ov_sd[cand_i] / abs_mu[cand_i]))])
                    ch, cu = best_ci // D_l, best_ci % D_l
                    cmu = float(ov_mu[best_ci])
                    cand = c_drop.copy(layers={l}, copy_io=False)
                    cand.layers[l].ov[ch, cu, 2] = (
                        cand.layers[l].ov[ch, cu, 2].astype(np.float64) + wh_mu_np / cmu
                    ).astype(np.float32)
                    if _ok(ok_fn, cand, start_site=site, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site, edit_layer=l)
                        run_2a = None
                        absorbed = True

            # Target (b): IO constant bias (only in full-model mode when `layer_set is None`)
            if not absorbed and layer_set is None:
                if out.vocab is not None and out.vocab <= 64:
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.embed = (cand.embed.astype(np.float64) + wh_mu_np[None, :]).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True
                elif out.val_bias is not None:
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.val_bias = (cand.val_bias.astype(np.float64) + wh_mu_np).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True
                elif out.pos_embed and out.pos is not None and out.pos.any():
                    cand = c_drop.copy(layers=set(), copy_io=True)
                    cand.pos = (cand.pos.astype(np.float64) + wh_mu_np[None, :]).astype(np.float32)
                    if _ok(ok_fn, cand):
                        out = cand
                        _accept(ok_fn, out)
                        run_2a = None
                        absorbed = True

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


def _step_skipped_layer_resid(
    out: Listing,
    ev: _FastEval,
    l: int,
    r_cur: torch.Tensor | None,
    br_banks_cur: list[torch.Tensor],
    br_partial_cur: torch.Tensor | None,
    run_cur: Run | None,
    dirty_resid: bool,
) -> tuple[torch.Tensor | None, list[torch.Tensor], torch.Tensor | None]:
    """Advance local `(r_cur, br_banks_cur, br_partial_cur)` across an untouched layer `l`."""
    L, M, d = out.n_layers, out.mlp_dim, out.d
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size
    ly = out.layers[l]
    pl_l = ev.ensure_prep(out, logits_only=True).layers[l]
    site_a = f"L{l} attn"
    site_m = f"L{l} mlp"
    is_last_only = out.readout == "last" and l == L - 1
    at_l = slice(-1, None) if is_last_only else slice(None)
    opens = use_br and (l % K_br == 0)
    closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))

    if use_br:
        if not dirty_resid and run_cur is not None and site_a in run_cur.resid:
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
    if not _mixer_alive(ly):
        aw = r_a.new_zeros(B_n, Tq_n, d)
    elif not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
        aw = run_cur.layers[l]["attn write"]
        if aw.device != ev.device or aw.dtype != ev.dtype:
            aw = aw.to(device=ev.device, dtype=ev.dtype)
    else:
        nr_a = F.rms_norm(r_a, (d,), None, EPS)
        _, aw = _step_attn_sublayer(ly, pl_l, r_a, nr_a, out, l)

    inj_a = ev._inject_at(l, "attn", Tq_n)
    aw_step = aw if inj_a is None else (aw + inj_a)
    if use_br:
        cp_after_a = aw_step if opens else (br_partial_cur[:, at_l] + aw_step)
        if M == 0:
            if closes_l:
                return r_cur, [*br_banks_cur, cp_after_a], None
            return r_cur, br_banks_cur, cp_after_a
        br_partial_cur = cp_after_a
    else:
        r_cur = r_a[:, at_l] + aw_step
        if M == 0:
            return r_cur, br_banks_cur, br_partial_cur

    inj_m = ev._inject_at(l, "mlp", Tq_n)
    if not ly.mlp.any():
        if use_br:
            assert br_partial_cur is not None
            cp_m = br_partial_cur if inj_m is None else (br_partial_cur + inj_m)
            if closes_l:
                return r_cur, [*br_banks_cur, cp_m], None
            return r_cur, br_banks_cur, cp_m
        if inj_m is not None:
            assert r_cur is not None
            r_cur = r_cur + inj_m
        return r_cur, br_banks_cur, br_partial_cur

    if use_br:
        if not dirty_resid and run_cur is not None and site_m in run_cur.resid:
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

    if not dirty_resid and run_cur is not None and "mlp write" in run_cur.layers[l]:
        mw = run_cur.layers[l]["mlp write"]
        if mw.device != ev.device or mw.dtype != ev.dtype:
            mw = mw.to(device=ev.device, dtype=ev.dtype)
    else:
        nr_m = F.rms_norm(r_m, (d,), None, EPS)
        Ml_l = len(pl_l.live_mlp)
        g_m, u_m = (nr_m @ pl_l.W_mlp_gu_sub.T).split(Ml_l, dim=-1)
        mw = (F.silu(g_m) * u_m) @ pl_l.W_mlp_d_sub

    mw_step = mw if inj_m is None else (mw + inj_m)
    if use_br:
        assert br_partial_cur is not None
        cp_after_m = br_partial_cur + mw_step
        if closes_l:
            return r_cur, [*br_banks_cur, cp_after_m], None
        return r_cur, br_banks_cur, cp_after_m
    return r_m + mw_step, br_banks_cur, br_partial_cur


def _stage_unit_drop(
    lst: Listing,
    x: torch.Tensor,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    probe_last: bool = False,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (bottom-up: attn K/Q/`B_h`/OV, then MLP).

    Walks `L0 -> L(L-1)` so pruned early units clean the residual stream before later layers
    are tested. When backed by `_FastEval` (for both standard and block-routed listings), steps
    `(r_cur, br_banks, br_partial)` forward locally one sublayer at a time on GPU (zero `O(L^2)`
    `ensure_run` suffix refreshes!), pools K/Q/`B_h` across all live heads in layer `l` into
    batched SDPA / bGDN WY launches, avoids `Layer.copy()` inside bisection loops, and uses
    `step_tol = max(1, N // 128)` for large pools (`N > 256`).
    """
    out = lst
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

    max_target_l = max(layer_set) if layer_set else (L - 1)
    if layer_set is not None and not layer_set:
        return out

    for l in range(L):
        if layer_set is not None:
            if l > max_target_l:
                break
            if l not in layer_set:
                if ev is not None:
                    r_cur, br_banks_cur, br_partial_cur = _step_skipped_layer_resid(
                        out, ev, l, r_cur, br_banks_cur, br_partial_cur, run_cur, dirty_resid
                    )
                continue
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
            inj_a_l = ev._inject_at(l, "attn", Tq_n)

            def _eval_attn_write(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_l is None else (cand_aw + inj_a_l)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at_l] + aw_eff, next_site_a, frac=frac)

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
                        best_mid_k = n_k
                        tested_fail_k: set[int] = set()

                        def _try_btga_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(q_any_k, kl_try, ly.B[lh], ly.gamma[lh])
                            kept_e = (k_ch_e * kl_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (k_tot_e + EPS))
                            changed_h = (kl_try != k_any_k).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi_i in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(ratios[hi_i])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi_i in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi_i])
                                if r_h != 1.0:
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_btga_k_pool(mid_k: int):
                            kl_try = np.zeros((Hl, D), dtype=bool)
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            return _try_btga_k_mask(kl_try)

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_k.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_btga_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_k.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA K units
                        cur_kl = np.zeros((Hl, D), dtype=bool)
                        if best_mid_k > 0:
                            cur_kl[ord_kh[:best_mid_k], ord_ku[:best_mid_k]] = True
                        n_skip_k = min(8, best_mid_k)
                        max_miss_k = 2 if n_k >= 16 else n_skip_k
                        consec_miss_k = 0
                        skip_k_changed = False
                        for idx_s in range(best_mid_k - 1, best_mid_k - 1 - n_skip_k, -1):
                            if consec_miss_k >= max_miss_k:
                                break
                            if idx_s == best_mid_k - 1 and (best_mid_k - 1) in tested_fail_k and not skip_k_changed:
                                consec_miss_k += 1
                                continue
                            trial_kl = cur_kl.copy()
                            trial_kl[ord_kh[idx_s], ord_ku[idx_s]] = False
                            acc_s = _try_btga_k_mask(trial_kl)
                            if acc_s is not None:
                                cur_kl = trial_kl
                                best_k = acc_s
                                skip_k_changed = True
                                consec_miss_k = 0
                            else:
                                consec_miss_k += 1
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
                        best_mid_q = n_q
                        tested_fail_q: set[int] = set()

                        def _try_btga_q_mask(ql_try: np.ndarray):
                            ql_c, kl_c, B_c, gm_c = _cleanup_btga_all(ql_try, k_any_q, ly.B[lh], ly.gamma[lh])
                            kept_e = (q_ch_e * ql_try).sum(axis=-1)
                            ratios = np.sqrt((kept_e + EPS) / (q_tot_e + EPS))
                            changed_h = (ql_try != q_any_q).any(axis=-1) & ql_c.any(axis=-1) & kl_c.any(axis=-1)
                            max_dev = float(np.abs(ratios[changed_h] - 1.0).max()) if changed_h.any() else 0.0
                            if max_dev >= 1e-3:
                                gm_comp = gm_c.copy()
                                for hi_i in np.flatnonzero(changed_h).tolist():
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(ratios[hi_i])).astype(np.float32)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                                if ok_l:
                                    return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l)
                                ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_c, B_c)
                                return (ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l) if ok_l else None
                            gm_comp = gm_c.copy()
                            for hi_i in np.flatnonzero(changed_h).tolist():
                                r_h = float(ratios[hi_i])
                                if r_h != 1.0:
                                    gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * r_h).astype(np.float32)
                            ok_l, act_l, aw_l, lg_l, met_l = _eval_btga_layer(ql_c, kl_c, gm_comp, B_c)
                            return (ql_c, kl_c, B_c, gm_comp, act_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_btga_q_pool(mid_q: int):
                            ql_try = np.zeros((Hl, D), dtype=bool)
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            return _try_btga_q_mask(ql_try)

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_q.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_btga_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_q.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA Q units
                        cur_ql = np.zeros((Hl, D), dtype=bool)
                        if best_mid_q > 0:
                            cur_ql[ord_qh[:best_mid_q], ord_qu[:best_mid_q]] = True
                        n_skip_q = min(8, best_mid_q)
                        max_miss_q = 2 if n_q >= 16 else n_skip_q
                        consec_miss_q = 0
                        skip_q_changed = False
                        for idx_s in range(best_mid_q - 1, best_mid_q - 1 - n_skip_q, -1):
                            if consec_miss_q >= max_miss_q:
                                break
                            if idx_s == best_mid_q - 1 and (best_mid_q - 1) in tested_fail_q and not skip_q_changed:
                                consec_miss_q += 1
                                continue
                            trial_ql = cur_ql.copy()
                            trial_ql[ord_qh[idx_s], ord_qu[idx_s]] = False
                            acc_s = _try_btga_q_mask(trial_ql)
                            if acc_s is not None:
                                cur_ql = trial_ql
                                best_q = acc_s
                                skip_q_changed = True
                                consec_miss_q = 0
                            else:
                                consec_miss_q += 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, gm_c, act_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, gm_c)
                            for hi, h in enumerate(lh):
                                head_acts_btga[h] = act_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bTGA heads (sole-wire ballast weighted + skip-over!)
                    ly = out.layers[l]
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    wh_nz, wi_nz, wj_nz = np.nonzero(wire_m)
                    n_b = len(wh_nz)
                    if n_b > 1:
                        lh_arr = np.asarray(lh)
                        h_w = lh_arr[wh_nz]
                        b_sc = scores["B"][l, h_w, wi_nz, wj_nz].copy()
                        row_cnt = wire_m.sum(axis=-1)
                        col_cnt = wire_m.sum(axis=-2)
                        sole_q = row_cnt[wh_nz, wi_nz] == 1
                        sole_k = col_cnt[wh_nz, wj_nz] == 1
                        if sole_q.any():
                            b_sc[sole_q] = np.maximum(b_sc[sole_q], scores["q"][l, h_w[sole_q], wi_nz[sole_q]])
                        if sole_k.any():
                            b_sc[sole_k] = np.maximum(b_sc[sole_k], scores["k"][l, h_w[sole_k], wj_nz[sole_k]])
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        n_q_before = q_live_b.sum(axis=-1)
                        n_k_before = k_live_b.sum(axis=-1)
                        q_tot_b = (q_ch_e * q_live_b).sum(axis=-1)
                        k_tot_b = (k_ch_e * k_live_b).sum(axis=-1)
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None
                        best_mid_b = n_b
                        tested_fail_b: set[int] = set()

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
                                    for hi_i in np.flatnonzero(shrunk).tolist():
                                        gm_comp[hi_i, ql_c[hi_i]] = (gm_comp[hi_i, ql_c[hi_i]].astype(np.float64) * float(comps[hi_i])).astype(np.float32)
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
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_b.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_btga_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_b.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bTGA B_h wires
                        cur_drop_b = np.zeros_like(wire_m)
                        if best_mid_b < n_b:
                            cur_drop_b[ord_bh[best_mid_b:], ord_bi[best_mid_b:], ord_bj[best_mid_b:]] = True
                        n_skip_b = min(8, best_mid_b)
                        max_miss_b = 2 if n_b >= 16 else n_skip_b
                        consec_miss_b = 0
                        skip_b_changed = False
                        for idx_s in range(best_mid_b - 1, best_mid_b - 1 - n_skip_b, -1):
                            if consec_miss_b >= max_miss_b:
                                break
                            if idx_s == best_mid_b - 1 and (best_mid_b - 1) in tested_fail_b and not skip_b_changed:
                                consec_miss_b += 1
                                continue
                            trial_drop = cur_drop_b.copy()
                            trial_drop[ord_bh[idx_s], ord_bi[idx_s], ord_bj[idx_s]] = True
                            dh_s, di_s, dj_s = np.nonzero(trial_drop)
                            acc_s = _try_btga_b_pool(dh_s, di_s, dj_s)
                            if acc_s is not None:
                                cur_drop_b = trial_drop
                                best_b = acc_s
                                skip_b_changed = True
                                consec_miss_b = 0
                            else:
                                consec_miss_b += 1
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
                        best_mid_k = n_k
                        tested_fail_gk: set[int] = set()

                        def _try_bgdn_k_mask(kl_try: np.ndarray):
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(q_any_k, kl_try, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_k_layer(ql_c, kl_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_bgdn_k_pool(mid_k: int):
                            kl_try = pinned_k.copy()
                            if mid_k > 0:
                                kl_try[ord_kh[:mid_k], ord_ku[:mid_k]] = True
                            return _try_bgdn_k_mask(kl_try)

                        if (probe_last or n_k >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_gk.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_k:
                            mid = (lo + hi) // 2
                            if mid == n_k:
                                hi = mid - 1
                                continue
                            acc_k = _try_bgdn_k_pool(mid)
                            if acc_k is not None:
                                best_k = acc_k
                                best_mid_k = mid
                                hi = mid - 1
                            else:
                                tested_fail_gk.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN K units
                        cur_kl_g = pinned_k.copy()
                        if best_mid_k > 0:
                            cur_kl_g[ord_kh[:best_mid_k], ord_ku[:best_mid_k]] = True
                        n_skip_gk = min(8, best_mid_k)
                        max_miss_gk = 2 if n_k >= 16 else n_skip_gk
                        consec_miss_gk = 0
                        skip_gk_changed = False
                        for idx_s in range(best_mid_k - 1, best_mid_k - 1 - n_skip_gk, -1):
                            if consec_miss_gk >= max_miss_gk:
                                break
                            if idx_s == best_mid_k - 1 and (best_mid_k - 1) in tested_fail_gk and not skip_gk_changed:
                                consec_miss_gk += 1
                                continue
                            trial_kl = cur_kl_g.copy()
                            trial_kl[ord_kh[idx_s], ord_ku[idx_s]] = False
                            acc_s = _try_bgdn_k_mask(trial_kl)
                            if acc_s is not None:
                                cur_kl_g = trial_kl
                                best_k = acc_s
                                skip_gk_changed = True
                                consec_miss_gk = 0
                            else:
                                consec_miss_gk += 1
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
                        best_mid_q = n_q
                        tested_fail_gq: set[int] = set()

                        def _try_bgdn_q_mask(ql_try: np.ndarray):
                            ql_c, kl_c, B_c = _cleanup_bgdn_all(ql_try, k_any_q, ly.B[lh])
                            ok_l, or_l, aw_l, lg_l, met_l = _eval_bgdn_qb_layer(ql_c, B_c)
                            return (ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l) if ok_l else None

                        def _try_bgdn_q_pool(mid_q: int):
                            ql_try = pinned_q.copy()
                            if mid_q > 0:
                                ql_try[ord_qh[:mid_q], ord_qu[:mid_q]] = True
                            return _try_bgdn_q_mask(ql_try)

                        if (probe_last or n_q >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_gq.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_q:
                            mid = (lo + hi) // 2
                            if mid == n_q:
                                hi = mid - 1
                                continue
                            acc_q = _try_bgdn_q_pool(mid)
                            if acc_q is not None:
                                best_q = acc_q
                                best_mid_q = mid
                                hi = mid - 1
                            else:
                                tested_fail_gq.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN Q units
                        cur_ql_g = pinned_q.copy()
                        if best_mid_q > 0:
                            cur_ql_g[ord_qh[:best_mid_q], ord_qu[:best_mid_q]] = True
                        n_skip_gq = min(8, best_mid_q)
                        max_miss_gq = 2 if n_q >= 16 else n_skip_gq
                        consec_miss_gq = 0
                        skip_gq_changed = False
                        for idx_s in range(best_mid_q - 1, best_mid_q - 1 - n_skip_gq, -1):
                            if consec_miss_gq >= max_miss_gq:
                                break
                            if idx_s == best_mid_q - 1 and (best_mid_q - 1) in tested_fail_gq and not skip_gq_changed:
                                consec_miss_gq += 1
                                continue
                            trial_ql = cur_ql_g.copy()
                            trial_ql[ord_qh[idx_s], ord_qu[idx_s]] = False
                            acc_s = _try_bgdn_q_mask(trial_ql)
                            if acc_s is not None:
                                cur_ql_g = trial_ql
                                best_q = acc_s
                                skip_gq_changed = True
                                consec_miss_gq = 0
                            else:
                                consec_miss_gq += 1
                        if best_q is not None:
                            ql_c, kl_c, B_c, or_l, aw_l, lg_l, met_l = best_q
                            out = _apply_layer_kqb(out, l, lh, ql_c, kl_c, B_c, None)
                            for hi, h in enumerate(lh):
                                head_out_raw_bgdn[h] = or_l[:, :, hi]
                            attn_write_cur = aw_l
                            _record_fast_state(out, lg_l, met_l)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Pooled B_h[i, j] wires across all live bGDN heads (sole-wire ballast weighted + skip-over!)
                    ly = out.layers[l]
                    qc_any_all = ly.q_conv[lh].any(axis=-1)
                    kc_any_all = ly.k_conv[lh].any(axis=-1)
                    q_live_b = ly.q[lh].any(axis=-1)
                    k_live_b = ly.k[lh].any(axis=-1)
                    wire_m = (ly.B[lh] != 0.0) & q_live_b[:, :, None] & k_live_b[:, None, :]
                    row_cnt_g = wire_m.sum(axis=-1)
                    pin_w_m = np.zeros_like(wire_m)
                    for hi, h in enumerate(lh):
                        wi_h, wj_h = np.nonzero(wire_m[hi])
                        if len(wi_h) > 0:
                            sc_h = scores["B"][l, h, wi_h, wj_h].copy()
                            sq_h = row_cnt_g[hi, wi_h] == 1
                            if sq_h.any():
                                sc_h[sq_h] = np.maximum(sc_h[sq_h], scores["q"][l, h, wi_h[sq_h]])
                            best_idx = int(np.argmax(sc_h))
                            pin_w_m[hi, wi_h[best_idx], wj_h[best_idx]] = True
                    drop_wire_m = wire_m & (~pin_w_m)
                    wh_nz, wi_nz, wj_nz = np.nonzero(drop_wire_m)
                    n_b = len(wh_nz)
                    if n_b > 0:
                        h_w = np.asarray(lh)[wh_nz]
                        b_sc = scores["B"][l, h_w, wi_nz, wj_nz].copy()
                        sole_q = row_cnt_g[wh_nz, wi_nz] == 1
                        if sole_q.any():
                            b_sc[sole_q] = np.maximum(b_sc[sole_q], scores["q"][l, h_w[sole_q], wi_nz[sole_q]])
                        b_perm = np.argsort(-b_sc, kind="stable")
                        ord_bh, ord_bi, ord_bj = wh_nz[b_perm], wi_nz[b_perm], wj_nz[b_perm]
                        step_b = _bisect_step_tol(n_b)
                        lo, hi = 0, n_b
                        best_b = None
                        best_mid_b = n_b
                        tested_fail_gb: set[int] = set()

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
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_gb.add(mid)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_b:
                            mid = (lo + hi) // 2
                            if mid == n_b:
                                hi = mid - 1
                                continue
                            acc_b = _try_bgdn_b_pool(ord_bh[mid:], ord_bi[mid:], ord_bj[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                best_mid_b = mid
                                hi = mid - 1
                            else:
                                tested_fail_gb.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN B_h wires
                        cur_drop_gb = np.zeros_like(wire_m)
                        if best_mid_b < n_b:
                            cur_drop_gb[ord_bh[best_mid_b:], ord_bi[best_mid_b:], ord_bj[best_mid_b:]] = True
                        n_skip_gb = min(8, best_mid_b)
                        max_miss_gb = 2 if n_b >= 16 else n_skip_gb
                        consec_miss_gb = 0
                        skip_gb_changed = False
                        for idx_s in range(best_mid_b - 1, best_mid_b - 1 - n_skip_gb, -1):
                            if consec_miss_gb >= max_miss_gb:
                                break
                            if idx_s == best_mid_b - 1 and (best_mid_b - 1) in tested_fail_gb and not skip_gb_changed:
                                consec_miss_gb += 1
                                continue
                            trial_drop = cur_drop_gb.copy()
                            trial_drop[ord_bh[idx_s], ord_bi[idx_s], ord_bj[idx_s]] = True
                            dh_s, di_s, dj_s = np.nonzero(trial_drop)
                            acc_s = _try_bgdn_b_pool(dh_s, di_s, dj_s)
                            if acc_s is not None:
                                cur_drop_gb = trial_drop
                                best_b = acc_s
                                skip_gb_changed = True
                                consec_miss_gb = 0
                            else:
                                consec_miss_gb += 1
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

                        tested_fail_ov: set[int] = set()
                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, lg_o, aw_o, met_o = _try_btga_ov(mid)
                            if ok_o:
                                best_ov_res = (mid, False, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_ov.add(mid)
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
                                tested_fail_ov.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving OV units using cached act_ov_ord @ Wo_ord
                        kept_ov_n = best_ov_res[0] if best_ov_res is not None else n_ov
                        keep_ov_idx = list(range(kept_ov_n))
                        cur_aw_ov = best_ov_res[3] if best_ov_res is not None else attn_write_cur
                        best_ov_lg = best_ov_res[2] if best_ov_res is not None else None
                        best_ov_met = best_ov_res[4] if best_ov_res is not None else None
                        skip_ov_changed = False
                        n_skip_ov = min(8, kept_ov_n)
                        max_miss_ov = 2 if n_ov >= 16 else n_skip_ov
                        consec_miss_ov = 0
                        for idx_s in range(kept_ov_n - 1, kept_ov_n - 1 - n_skip_ov, -1):
                            if consec_miss_ov >= max_miss_ov:
                                break
                            if idx_s == kept_ov_n - 1 and (kept_ov_n - 1) in tested_fail_ov and not skip_ov_changed:
                                consec_miss_ov += 1
                                continue
                            if len(keep_ov_idx) == 1:
                                aw_try = r_a.new_zeros(B_n, Tq_n, d)
                            else:
                                aw_try = cur_aw_ov - act_ov_ord[..., idx_s : idx_s + 1] @ Wo_ord[idx_s : idx_s + 1]
                            ok_s, lg_s = _eval_attn_write(aw_try)
                            if ok_s:
                                keep_ov_idx.remove(idx_s)
                                cur_aw_ov = aw_try
                                best_ov_lg = lg_s
                                best_ov_met = ev._last_metrics
                                skip_ov_changed = True
                                consec_miss_ov = 0
                            else:
                                consec_miss_ov += 1
                        if best_ov_res is not None or skip_ov_changed:
                            assert best_ov_lg is not None and best_ov_met is not None
                            keep_set = {order_ov[i] for i in keep_ov_idx}
                            out = _prune_bgdn_ov_layer(out, Run(), l, keep_set, compensate=False)
                            _sync_fast_accept(out, best_ov_lg, best_ov_met, l, site_a, "attn")
                            attn_write_cur = cur_aw_ov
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

                        def _try_bgdn_ov_mask(keep_m: np.ndarray):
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

                        def _try_bgdn_ov(mid_k: int):
                            keep_m = np.zeros((H, D), dtype=bool)
                            if mid_k > 0:
                                keep_m[order_ov_h[:mid_k], order_ov_u[:mid_k]] = True
                            return _try_bgdn_ov_mask(keep_m)

                        tested_fail_gov: set[int] = set()
                        if (probe_last or n_ov >= 16) and hi - lo >= 2:
                            mid = hi - 1
                            ok_o, comp_o, lg_o, aw_o, met_o = _try_bgdn_ov(mid)
                            if ok_o and lg_o is not None and aw_o is not None and met_o is not None:
                                best_ov_res = (mid, comp_o, lg_o, aw_o, met_o)
                                hi = mid - 1
                            else:
                                tested_fail_gov.add(mid)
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
                                tested_fail_gov.add(mid)
                                lo = mid + 1
                        # Bounded O(8) skip-over on lowest surviving bGDN OV units
                        kept_gov_n = best_ov_res[0] if best_ov_res is not None else n_ov
                        cur_keep_m = np.zeros((H, D), dtype=bool)
                        if kept_gov_n > 0:
                            cur_keep_m[order_ov_h[:kept_gov_n], order_ov_u[:kept_gov_n]] = True
                        best_gov_comp = best_ov_res[1] if best_ov_res is not None else False
                        best_gov_lg = best_ov_res[2] if best_ov_res is not None else None
                        best_gov_aw = best_ov_res[3] if best_ov_res is not None else None
                        best_gov_met = best_ov_res[4] if best_ov_res is not None else None
                        skip_gov_changed = False
                        n_skip_gov = min(8, kept_gov_n)
                        max_miss_gov = 2 if n_ov >= 16 else n_skip_gov
                        consec_miss_gov = 0
                        for idx_s in range(kept_gov_n - 1, kept_gov_n - 1 - n_skip_gov, -1):
                            if consec_miss_gov >= max_miss_gov:
                                break
                            if idx_s == kept_gov_n - 1 and (kept_gov_n - 1) in tested_fail_gov and not skip_gov_changed:
                                consec_miss_gov += 1
                                continue
                            trial_m = cur_keep_m.copy()
                            trial_m[order_ov_h[idx_s], order_ov_u[idx_s]] = False
                            ok_s, comp_s, lg_s, aw_s, met_s = _try_bgdn_ov_mask(trial_m)
                            if ok_s and lg_s is not None and aw_s is not None and met_s is not None:
                                cur_keep_m = trial_m
                                best_gov_comp = comp_s
                                best_gov_lg = lg_s
                                best_gov_aw = aw_s
                                best_gov_met = met_s
                                skip_gov_changed = True
                                consec_miss_gov = 0
                            else:
                                consec_miss_gov += 1
                        if best_ov_res is not None or skip_gov_changed:
                            assert best_gov_lg is not None and best_gov_aw is not None and best_gov_met is not None
                            kh_f, ku_f = np.nonzero(cur_keep_m)
                            keep_set = set(zip(kh_f.tolist(), ku_f.tolist()))
                            run_fake = Run(layers=[{"o": o_norm_l} if idx_l == l else {} for idx_l in range(L)])
                            out = _prune_bgdn_ov_layer(out, run_fake, l, keep_set, compensate=best_gov_comp)
                            _sync_fast_accept(out, best_gov_lg, best_gov_met, l, site_a, "attn")
                            attn_write_cur = best_gov_aw
                            attn_changed = True
                            kqb_changed = False

                if kqb_changed:
                    attn_changed = True
                    _mark_dirty(l, "attn")

                if attn_changed:
                    dirty_resid = True

            # Step state forward past L{l} attn locally (ZERO full-suffix ensure_run!)
            aw_step = attn_write_cur if inj_a_l is None else (attn_write_cur + inj_a_l)
            if use_br:
                cp_after_attn = aw_step if opens else (br_partial_cur[:, at_l] + aw_step)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at_l] + aw_step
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

                # 2c. Individual B_h[i, j] wires (sole-wire ballast weighted + skip-over!)
                ly = out.layers[l]
                q_live_b = ly.q[h].any(axis=-1)
                k_live_b = ly.k[h].any(axis=-1)
                wire_m_h = (ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :]
                wi_nz, wj_nz = np.nonzero(wire_m_h)
                if len(wi_nz) > 1:
                    b_sc = scores["B"][l, h, wi_nz, wj_nz].copy()
                    row_cnt_h = wire_m_h.sum(axis=-1)
                    col_cnt_h = wire_m_h.sum(axis=-2)
                    sole_q_h = row_cnt_h[wi_nz] == 1
                    if sole_q_h.any():
                        b_sc[sole_q_h] = np.maximum(b_sc[sole_q_h], scores["q"][l, h, wi_nz[sole_q_h]])
                    if ly.mixer == "btga":
                        sole_k_h = col_cnt_h[wj_nz] == 1
                        if sole_k_h.any():
                            b_sc[sole_k_h] = np.maximum(b_sc[sole_k_h], scores["k"][l, h, wj_nz[sole_k_h]])
                    b_perm = np.argsort(-b_sc, kind="stable")
                    ord_bi, ord_bj = wi_nz[b_perm], wj_nz[b_perm]
                    n_b = len(ord_bi)
                    step_b = _bisect_step_tol(n_b)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), n_b, out
                    best_mid_b_fb = n_b
                    tested_fail_b_fb: set[int] = set()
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
                            best_mid_b_fb = mid
                            hi = mid - 1
                        else:
                            tested_fail_b_fb.add(mid)
                            lo = hi + 1
                    while (hi - lo + 1) >= step_b:
                        mid = (lo + hi) // 2
                        accepted = _try_b_drop(ord_bi[mid:], ord_bj[mid:])
                        if accepted is not None:
                            best_cand = accepted
                            best_mid_b_fb = mid
                            hi = mid - 1
                        else:
                            tested_fail_b_fb.add(mid)
                            lo = mid + 1
                    # Bounded O(8) skip-over on lowest surviving B_h wires
                    cur_drop_b_fb = np.zeros_like(wire_m_h)
                    if best_mid_b_fb < n_b:
                        cur_drop_b_fb[ord_bi[best_mid_b_fb:], ord_bj[best_mid_b_fb:]] = True
                    min_keep_b = 0 if ly.mixer == "btga" else 1
                    n_skip_b_fb = min(8, max(0, best_mid_b_fb - min_keep_b))
                    max_miss_b_fb = 2 if n_b >= 16 else n_skip_b_fb
                    consec_miss_b_fb = 0
                    skip_b_fb_changed = False
                    for idx_s in range(best_mid_b_fb - 1, best_mid_b_fb - 1 - n_skip_b_fb, -1):
                        if consec_miss_b_fb >= max_miss_b_fb:
                            break
                        if idx_s == best_mid_b_fb - 1 and (best_mid_b_fb - 1) in tested_fail_b_fb and not skip_b_fb_changed:
                            consec_miss_b_fb += 1
                            continue
                        trial_drop = cur_drop_b_fb.copy()
                        trial_drop[ord_bi[idx_s], ord_bj[idx_s]] = True
                        di_s, dj_s = np.nonzero(trial_drop)
                        accepted = _try_b_drop(di_s, dj_s)
                        if accepted is not None:
                            cur_drop_b_fb = trial_drop
                            best_cand = accepted
                            skip_b_fb_changed = True
                            consec_miss_b_fb = 0
                        else:
                            consec_miss_b_fb += 1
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
                best_mid_ov = len(order_ov)
                tested_fail_ov_fb: set[int] = set()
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
                        best_mid_ov = mid
                        hi = mid - 1
                    else:
                        tested_fail_ov_fb.add(mid)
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
                        best_mid_ov = mid
                        hi = mid - 1
                    else:
                        tested_fail_ov_fb.add(mid)
                        lo = mid + 1
                # Bounded O(8) skip-over on lowest surviving OV units
                keep_set_fb = set(order_ov[:best_mid_ov])
                skip_fb_changed = False
                n_skip_fb = min(8, best_mid_ov)
                max_miss_ov_fb = 2 if len(order_ov) >= 16 else n_skip_fb
                consec_miss_ov_fb = 0
                for idx_s in range(best_mid_ov - 1, best_mid_ov - 1 - n_skip_fb, -1):
                    if consec_miss_ov_fb >= max_miss_ov_fb:
                        break
                    if idx_s == best_mid_ov - 1 and (best_mid_ov - 1) in tested_fail_ov_fb and not skip_fb_changed:
                        consec_miss_ov_fb += 1
                        continue
                    trial_set = keep_set_fb - {order_ov[idx_s]}
                    dropped_s = False
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, trial_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            best_cand = cand
                            keep_set_fb = trial_set
                            skip_fb_changed = True
                            dropped_s = True
                            break
                    if dropped_s:
                        consec_miss_ov_fb = 0
                    else:
                        consec_miss_ov_fb += 1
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
                inj_m_l = ev._inject_at(l, "mlp", Tq_n)
                if not ly.mlp.any():
                    if use_br:
                        assert br_partial_cur is not None
                        cp_dead = br_partial_cur if inj_m_l is None else (br_partial_cur + inj_m_l)
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_dead]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_dead
                    elif inj_m_l is not None:
                        assert r_cur is not None
                        r_cur = r_cur + inj_m_l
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
                    if not dirty_resid and run_cur is not None and "mlp" in run_cur.layers[l]:
                        act_ord = run_cur.layers[l]["mlp"][..., order]
                        mlp_write_orig = run_cur.layers[l]["mlp write"]
                    else:
                        nr_m = F.rms_norm(r_m, (d,), None, EPS)
                        W_gu_ord = _to_like(np.concatenate([ly.mlp[order, 0], ly.mlp[order, 1]], axis=0), r_m)
                        g_m, u_m = (nr_m @ W_gu_ord.T).split(n_m, dim=-1)
                        act_ord = F.silu(g_m) * u_m
                        mlp_write_orig = act_ord @ Wd_ord

                    def _eval_mlp_write(cand_mw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                        mw_eff = cand_mw if inj_m_l is None else (cand_mw + inj_m_l)
                        if use_br:
                            assert br_partial_cur is not None
                            cand_cp = br_partial_cur + mw_eff
                            if closes_l:
                                return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                            return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                        return ev.check_from_resid(r_m + mw_eff, next_site_m, frac=frac)

                    lo, hi = 0, n_m
                    best_mid: int | None = None
                    best_lg_m: torch.Tensor | None = None
                    best_mw_m: torch.Tensor | None = None
                    best_met_m: tuple[float, float | None, float | None] | None = None
                    tested_fail_m: set[int] = set()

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
                            tested_fail_m.add(mid)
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
                            tested_fail_m.add(mid)
                            lo = mid + 1
                    # Bounded O(8) skip-over on lowest surviving MLP units using cached act_ord @ Wd_ord
                    kept_m_n = best_mid if best_mid is not None else n_m
                    keep_m_idx = list(range(kept_m_n))
                    cur_mw = best_mw_m if best_mw_m is not None else mlp_write_orig
                    skip_m_changed = False
                    n_skip_m = min(8, kept_m_n)
                    max_miss_m = 2 if n_m >= 16 else n_skip_m
                    consec_miss_m = 0
                    for idx_s in range(kept_m_n - 1, kept_m_n - 1 - n_skip_m, -1):
                        if consec_miss_m >= max_miss_m:
                            break
                        if idx_s == kept_m_n - 1 and (kept_m_n - 1) in tested_fail_m and not skip_m_changed:
                            consec_miss_m += 1
                            continue
                        if len(keep_m_idx) == 1:
                            mw_try = r_m.new_zeros(r_m.shape)
                        else:
                            mw_try = cur_mw - act_ord[..., idx_s : idx_s + 1] @ Wd_ord[idx_s : idx_s + 1]
                        ok_s, lg_s = _eval_mlp_write(mw_try)
                        if ok_s:
                            keep_m_idx.remove(idx_s)
                            cur_mw = mw_try
                            best_lg_m = lg_s
                            best_met_m = ev._last_metrics
                            skip_m_changed = True
                            consec_miss_m = 0
                        else:
                            consec_miss_m += 1
                    if (best_mid is not None or skip_m_changed) and best_lg_m is not None and best_met_m is not None:
                        keep_m_set = set(keep_m_idx)
                        drop_m_u = [order[i] for i in range(n_m) if i not in keep_m_set]
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].mlp[drop_m_u] = 0.0
                        out = c
                        _sync_fast_accept(out, best_lg_m, best_met_m, l, site_m, "mlp")
                        mlp_write_cur = cur_mw
                        mlp_changed = True
                        dirty_resid = True
                    else:
                        mlp_write_cur = mlp_write_orig

                    mw_step = mlp_write_cur if inj_m_l is None else (mlp_write_cur + inj_m_l)
                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mw_step
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mw_step
            elif ly.mlp.any():
                alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
                order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
                step_m = _bisect_step_tol(len(order))
                lo, hi, best_cand = 0, len(order), out
                best_mid_m_fb = len(order)
                tested_fail_m_fb: set[int] = set()
                if (probe_last or len(order) >= 16) and hi - lo >= 2:
                    mid = hi - 1
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        best_mid_m_fb = mid
                        hi = mid - 1
                    else:
                        tested_fail_m_fb.add(mid)
                        lo = hi + 1
                while (hi - lo + 1) >= step_m:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid:]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        best_mid_m_fb = mid
                        hi = mid - 1
                    else:
                        tested_fail_m_fb.add(mid)
                        lo = mid + 1
                # Bounded O(8) skip-over on lowest surviving MLP units
                skip_m_fb_changed = False
                n_skip_m_fb = min(8, best_mid_m_fb)
                max_miss_m_fb = 2 if len(order) >= 16 else n_skip_m_fb
                consec_miss_m_fb = 0
                for idx_s in range(best_mid_m_fb - 1, best_mid_m_fb - 1 - n_skip_m_fb, -1):
                    if consec_miss_m_fb >= max_miss_m_fb:
                        break
                    if idx_s == best_mid_m_fb - 1 and (best_mid_m_fb - 1) in tested_fail_m_fb and not skip_m_fb_changed:
                        consec_miss_m_fb += 1
                        continue
                    c = best_cand.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[idx_s]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        skip_m_fb_changed = True
                        consec_miss_m_fb = 0
                    else:
                        consec_miss_m_fb += 1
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
            ev._io_ref = ev._io_only_ref(out, ev.cur_prep)
        if earliest_edit_site is not None and ev.cur_run is not None:
            si = ev.order[earliest_edit_site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
        ev._br_bank_cache = None

    # Extended Stage 2b passes covering ALL remaining components:
    # 1. bGDN unqueried-K ballast, alpha/beta control pruning (RelP-ordered + bisected), and per-tap conv pruning.
    out = _prune_bgdn_controls_and_convs(out, x, ok_fn, scores=scores, layer_set=layer_set)
    # 2. Mild mean-write absorption (variance-ordered near-constant batch + whole-head + per-unit fallback).
    out = _drop_units_with_mean_absorb(out, x, scores, ok_fn, layer_set=layer_set)
    return out


def _folded_bgdn_dt_bias(a_log_val: float, dt_b_val: float) -> float:
    """Exact folded `dt_bias'` equivalent to `(A_log, dt_bias)` with `A_log' = 0.0`."""
    sp = dt_b_val if dt_b_val > 20.0 else math.log1p(math.exp(max(dt_b_val, -50.0)))
    g_abs = math.exp(a_log_val) * sp
    if g_abs <= 1e-10:
        return -25.0
    if g_abs > 20.0:
        return g_abs
    return math.log(math.expm1(g_abs))


def _fold_bgdn_const_alpha(ly: Layer, h: int) -> None:
    """Exact 0-KL fold of `(A_log, dt_bias)` into `(0.0, dt_bias')` when `a_read[h] == 0`."""
    if ly.a_read[h].any() or float(ly.A_log[h]) == 0.0:
        return
    ly.dt_bias[h] = np.float32(_folded_bgdn_dt_bias(float(ly.A_log[h]), float(ly.dt_bias[h])))
    ly.A_log[h] = np.float32(0.0)


def _prune_bgdn_controls_and_convs(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    scores: dict[str, np.ndarray] | None = None,
    layer_set: set[int] | None = None,
) -> Listing:
    """Prune bGDN-specific controls and conv taps across all live bGDN layers:
    - unqueried K ballast channels (live K whose B_h column is all-zero; batched + bisected),
    - `a_read` -> 0 / `alpha = 1` (`dt_bias = -25`) / `alpha ≈ 0` (`dt_bias = 10`) / default `alpha = 0.5`
      and `b_read` -> 0 (`beta = 1`) / near-reflection `beta ≈ 2` -> 1-term `one_slot`
      (RelP-ordered + bisected with probe-1, zero O(H) linear scan on all-live LMs!),
    - per-tap pruning of non-dominant taps across `q_conv`, `k_conv`, `v_conv` via probe-1 + bisection.

    When backed by `_FastEval`, caches `qkv_lin, raw_a, raw_b, sig_g, Wo, B, q_routed, k, v_act`
    once per layer on GPU and evaluates trials via `check_from_br` / `check_from_resid` (zero
    `prepare_layer`, zero `Layer.copy()` during bisection, zero `ensure_run` refreshes).
    """
    out = lst
    bgdn_targets = [
        l for l, ly in enumerate(out.layers)
        if (layer_set is None or l in layer_set) and ly.mixer == "bgdn" and _mixer_alive(ly)
    ]
    if not bgdn_targets:
        return out

    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    if ev is not None:
        L, M, d = out.n_layers, out.mlp_dim, out.d
        frac = ok_fn.frac
        use_br = out.routing_block_size > 0
        K_br = out.routing_block_size
        last_bgdn_l = max(bgdn_targets)

        prep_init = ev.ensure_prep(out, logits_only=True)
        run_cur: Run | None
        r_cur: torch.Tensor | None = None
        br_banks_cur: list[torch.Tensor] = []
        br_partial_cur: torch.Tensor | None = None
        dirty_resid = False
        if ev.cur_run is not None and ev.cur_layer_valid_upto >= ev.order["output"]:
            run_cur = ev.cur_run
            if use_br:
                b0 = run_cur.br_banks[0]
                if b0.device != ev.device or b0.dtype != ev.dtype:
                    b0 = b0.to(device=ev.device, dtype=ev.dtype)
                br_banks_cur = [b0]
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
            else:
                if ev.cur_run is not None and ev.cur_resid_valid_upto >= 0 and "L0 attn" in ev.cur_run.resid:
                    r_cur = ev.cur_run.resid["L0 attn"]
                    if r_cur.device != ev.device or r_cur.dtype != ev.dtype:
                        r_cur = r_cur.to(device=ev.device, dtype=ev.dtype)
                else:
                    r_cur = _init_resid_0(out, ev.x, prep_init)
            dirty_resid = True

        r0_emb = br_banks_cur[0] if use_br else r_cur
        assert r0_emb is not None
        one_slot = _constant_anchor_slot_from_resid(r0_emb, d)

        earliest_edit_site: str | None = None
        dirty_parts: dict[int, str] = {}

        def _sync_bgdn_accept(new_out: Listing, res_t: torch.Tensor, met, l_idx: int, site: str) -> None:
            nonlocal earliest_edit_site
            ev.cur_lst = new_out
            if ev._chunked_kl:
                ev.cur_hidden = res_t
                ev.cur_logits = None
            else:
                ev.cur_logits = res_t
                ev.cur_hidden = None
            ev.cur_metrics = met
            ev._metrics_stale = False
            prev_p = dirty_parts.get(l_idx)
            dirty_parts[l_idx] = "attn" if (prev_p is None or prev_p == "attn") else "both"
            if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
                earliest_edit_site = site
            if ev.cur_run is not None:
                si = ev.order[site]
                ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
                ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

        for l in range(last_bgdn_l + 1):
            ly = out.layers[l]
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
            is_last_only = out.readout == "last" and l == L - 1
            at_l = slice(-1, None) if is_last_only else slice(None)
            opens = use_br and (l % K_br == 0)
            closes_l = use_br and (((l + 1) % K_br == 0) or (l == L - 1))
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
            attn_write_cur: torch.Tensor | None = None

            if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
                if l < last_bgdn_l:
                    if not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
                        attn_write_cur = run_cur.layers[l]["attn write"]
                    elif not _mixer_alive(ly):
                        attn_write_cur = r_a.new_zeros(B_n, Tq_n, d)
                    else:
                        nr_a_s = F.rms_norm(r_a, (d,), None, EPS)
                        _, attn_write_cur = _step_attn_sublayer(ly, pl_l, r_a, nr_a_s, out, l)
            else:
                lh = list(pl_l.live_heads)
                Hl = len(lh)
                HlD = Hl * D
                h_to_hi = {h: hi for hi, h in enumerate(lh)}
                nr_a = F.rms_norm(r_a, (d,), None, EPS)
                all_lin = nr_a @ pl_l.W_all_sub.T
                qkv_lin, raw_a_cur, raw_b_cur = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                sig_g = torch.sigmoid(nr_a[:, at_l] @ pl_l.W_g_sub.T).reshape(B_n, Tq_n, HlD)
                Wo_sub = pl_l.Wo_sub
                B_sub = pl_l.B_sub
                B_is_eye = pl_l.B_is_eye
                qkv_conv_cur = pl_l.qkv_conv_sub
                qkv_conv_np = np.concatenate(
                    [
                        ly.q_conv[lh].reshape(HlD, out.conv_size),
                        ly.k_conv[lh].reshape(HlD, out.conv_size),
                        ly.v_conv[lh].reshape(HlD, out.conv_size),
                    ],
                    axis=0,
                ).astype(np.float32, copy=True)
                A_log_cur = pl_l.A_log_sub.clone()
                dt_bias_cur = pl_l.dt_bias_sub.clone()
                gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype
                use_fla = (not is_last_only) and r_a.dtype != torch.float64 and should_use_fla_gdn(r_a.device, T_n, D)
                inv_sqrt_d = D**-0.5

                q_full_cur, k_cur, v_act_cur = fused_qkv_conv_silu_l2norm(
                    qkv_lin, qkv_conv_cur, n_heads=Hl, head_dim=D, eps=EPS
                )

                def _route_q(q_f: torch.Tensor) -> torch.Tensor:
                    q_sl = q_f[:, at_l]
                    if B_is_eye:
                        return q_sl
                    B_q = B_sub if B_sub.dtype == q_sl.dtype else B_sub.to(q_sl.dtype)
                    return torch.matmul(q_sl.transpose(1, 2), B_q).transpose(1, 2)

                q_routed_cur = _route_q(q_full_cur)
                if not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
                    attn_write_cur = run_cur.layers[l]["attn write"]

                def _gdn_attn_write(
                    q_r_t: torch.Tensor,
                    k_t: torch.Tensor,
                    v_t: torch.Tensor,
                    ra_t: torch.Tensor,
                    rb_t: torch.Tensor,
                    al_t: torch.Tensor,
                    dtb_t: torch.Tensor,
                ) -> torch.Tensor:
                    if use_fla:
                        out_raw, _ = fla_gdn_recurrence(
                            q=q_r_t,
                            k=k_t,
                            v=v_t,
                            scale=inv_sqrt_d,
                            b_logits=rb_t,
                            raw_decay=ra_t,
                            A_log=al_t,
                            dt_bias=dtb_t,
                            need_state=False,
                        )
                    else:
                        decay = gdn_decay(ra_t, al_t, dtb_t).transpose(1, 2)
                        beta = (2.0 * torch.sigmoid(rb_t.to(gate_dt))).transpose(1, 2)
                        out_raw, _ = gdn_recurrence(
                            (q_r_t * inv_sqrt_d).transpose(1, 2),
                            k_t.transpose(1, 2),
                            v_t.transpose(1, 2),
                            None,
                            beta,
                            decay_h=decay,
                            b_logits=rb_t,
                            raw_decay=ra_t,
                            A_log=al_t,
                            dt_bias=dtb_t,
                            last_only=is_last_only,
                        )
                    o = F.rms_norm(out_raw, (D,), None, EPS)
                    if o.dtype != r_a.dtype:
                        o = o.to(r_a.dtype)
                    return (sig_g * o.reshape(B_n, Tq_n, HlD)) @ Wo_sub

                inj_a_b = ev._inject_at(l, "attn", Tq_n)

                def _eval_aw_bgdn(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                    aw_eff = cand_aw if inj_a_b is None else (cand_aw + inj_a_b)
                    if use_br:
                        cand_cp = aw_eff if opens else (br_partial_cur[:, at_l] + aw_eff)
                        if M == 0 and closes_l:
                            return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                        return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                    return ev.check_from_resid(r_a[:, at_l] + aw_eff, next_site_a, frac=frac)

                # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), batched + bisected
                unq_list: list[tuple[float, int, int]] = []
                for h in lh:
                    q_live = ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)
                    k_live = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
                    if not k_live.any():
                        continue
                    B_eff = ly.B[h][q_live] if q_live.any() else np.zeros((0, D), dtype=np.float32)
                    k_queried = B_eff.any(axis=0) if B_eff.size else np.zeros(D, dtype=bool)
                    for j in np.flatnonzero(k_live & ~k_queried).tolist():
                        mag = float(np.linalg.norm(ly.k_conv[h, j]))
                        unq_list.append((mag, h, j))
                if unq_list:
                    unq_list.sort(key=lambda it: it[0])

                    def _try_unq_prefix(prefix: list[tuple[float, int, int]]):
                        qc_try = qkv_conv_np.copy()
                        for _, h_u, j_u in prefix:
                            qc_try[HlD + h_to_hi[h_u] * D + j_u] = 0.0
                        qc_t = _to_like(qc_try, r_a)
                        qf_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
                            qkv_lin, qc_t, n_heads=Hl, head_dim=D, eps=EPS
                        )
                        qr_t = _route_q(qf_t)
                        aw_t = _gdn_attn_write(qr_t, k_t, v_t, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur)
                        ok_u, res_u = _eval_aw_bgdn(aw_t)
                        return (qc_try, qc_t, qr_t, k_t, v_t, aw_t, res_u, ev._last_metrics) if ok_u else None

                    best_unq_k = 0
                    best_unq_res = _try_unq_prefix(unq_list)
                    if best_unq_res is not None:
                        best_unq_k = len(unq_list)
                    elif len(unq_list) > 1:
                        r1 = _try_unq_prefix(unq_list[:1])
                        if r1 is not None:
                            best_unq_k = 1
                            best_unq_res = r1
                            lo_u, hi_u = 2, len(unq_list) - 1
                            while lo_u <= hi_u:
                                mid_u = (lo_u + hi_u) // 2
                                rm = _try_unq_prefix(unq_list[:mid_u])
                                if rm is not None:
                                    best_unq_k = mid_u
                                    best_unq_res = rm
                                    lo_u = mid_u + 1
                                else:
                                    hi_u = mid_u - 1
                    if best_unq_k > 0 and best_unq_res is not None:
                        qkv_conv_np, qkv_conv_cur, q_routed_cur, k_cur, v_act_cur, aw_u, res_u, met_u = best_unq_res
                        c = out.copy(layers={l}, copy_io=False)
                        touched_h: set[int] = set()
                        for _, h_u, j_u in unq_list[:best_unq_k]:
                            _zero_k_unit(c.layers[l], h_u, j_u)
                            _cleanup_dead_kq(c.layers[l], h_u, preserve_rmsnorm_ballast=True)
                            touched_h.add(h_u)
                        # Sync qkv_conv_np if preserve_rmsnorm_ballast=True zeroed a dead-score head
                        # (`has_score == False`), keeping Step 3 conv tap pruning bit-exact.
                        conv_synced = False
                        for h_u in touched_h:
                            hi_u = h_to_hi[h_u]
                            q_sl = c.layers[l].q_conv[h_u]
                            k_sl = c.layers[l].k_conv[h_u]
                            if not np.array_equal(qkv_conv_np[hi_u * D : (hi_u + 1) * D], q_sl):
                                qkv_conv_np[hi_u * D : (hi_u + 1) * D] = q_sl
                                conv_synced = True
                            if not np.array_equal(qkv_conv_np[HlD + hi_u * D : HlD + (hi_u + 1) * D], k_sl):
                                qkv_conv_np[HlD + hi_u * D : HlD + (hi_u + 1) * D] = k_sl
                                conv_synced = True
                        if conv_synced:
                            qkv_conv_cur = _to_like(qkv_conv_np, r_a)
                            qf_s, k_cur, v_act_cur = fused_qkv_conv_silu_l2norm(
                                qkv_lin, qkv_conv_cur, n_heads=Hl, head_dim=D, eps=EPS
                            )
                            q_routed_cur = _route_q(qf_s)
                        out = c
                        ly = out.layers[l]
                        attn_write_cur = aw_u
                        dirty_resid = True
                        _sync_bgdn_accept(out, res_u, met_u, l, site_a)

                # 2. bGDN alpha / beta control pruning (RelP-ordered + bisected, GPU-cached!)
                need_ctrl = any(
                    ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
                    or (-20.0 < float(ly.dt_bias[h]) < 9.5)
                    for h in lh
                )
                if need_ctrl:
                    alpha_l = gdn_decay(raw_a_cur, A_log_cur, dt_bias_cur).exp()
                    beta_l = 2.0 * torch.sigmoid(raw_b_cur.to(gate_dt))
                    a_means_sub = _np32(alpha_l.float().mean(dim=(0, 1)))
                    b_means_sub = _np32(beta_l.float().mean(dim=(0, 1)))
                    sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
                    sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

                    def _bisect_ctrl_gpu(items: list, patch_fn, apply_fn) -> None:
                        nonlocal out, ly, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, attn_write_cur, dirty_resid
                        if not items:
                            return

                        def _try_pref(pref: list):
                            ra_t, rb_t, al_t, dtb_t = patch_fn(pref)
                            aw_t = _gdn_attn_write(q_routed_cur, k_cur, v_act_cur, ra_t, rb_t, al_t, dtb_t)
                            ok_c, res_c = _eval_aw_bgdn(aw_t)
                            return (ra_t, rb_t, al_t, dtb_t, aw_t, res_c, ev._last_metrics) if ok_c else None

                        best_k = 0
                        best_r = _try_pref(items)
                        if best_r is not None:
                            best_k = len(items)
                        elif len(items) > 1:
                            r1 = _try_pref(items[:1])
                            if r1 is not None:
                                best_k = 1
                                best_r = r1
                                lo_h, hi_h = 2, len(items) - 1
                                while lo_h <= hi_h:
                                    mid_h = (lo_h + hi_h) // 2
                                    rm = _try_pref(items[:mid_h])
                                    if rm is not None:
                                        best_k = mid_h
                                        best_r = rm
                                        lo_h = mid_h + 1
                                    else:
                                        hi_h = mid_h - 1
                        if best_k > 0 and best_r is not None:
                            raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur, aw_c, res_c, met_c = best_r
                            c = out.copy(layers={l}, copy_io=False)
                            for it in items[:best_k]:
                                apply_fn(c.layers[l], it)
                            out = c
                            ly = out.layers[l]
                            attn_write_cur = aw_c
                            dirty_resid = True
                            _sync_bgdn_accept(out, res_c, met_c, l, site_a)

                    # 2a. Snap near-1 / near-0 / near-0.5 alpha
                    a_edits: list[tuple[float, int, float]] = []
                    for hi, h in enumerate(lh):
                        am = float(a_means_sub[hi])
                        sa = float(sc_a[h]) if sc_a is not None else float(h)
                        if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                            a_edits.append((sa, h, -25.0))
                        elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                            a_edits.append((sa, h, 10.0))
                        elif 0.42 < am < 0.58 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0):
                            a_edits.append((sa, h, 0.0))
                    a_edits.sort(key=lambda it: it[0])

                    def _patch_a_snap(pref: list[tuple[float, int, float]]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for _, h_i, dtb in pref:
                            hi_i = h_to_hi[h_i]
                            ra_t[:, :, hi_i] = 0.0
                            al_t[hi_i] = 0.0
                            dtb_t[hi_i] = dtb
                        return ra_t, raw_b_cur, al_t, dtb_t

                    def _apply_a_snap_g(c_ly: Layer, it: tuple[float, int, float]) -> None:
                        _, h_i, dtb = it
                        c_ly.a_read[h_i] = 0.0
                        c_ly.A_log[h_i] = np.float32(0.0)
                        c_ly.dt_bias[h_i] = np.float32(dtb)

                    _bisect_ctrl_gpu(a_edits, _patch_a_snap, _apply_a_snap_g)

                    # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately)
                    rem_a = sorted(
                        [h for h in lh if ly.a_read[h].any()],
                        key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
                    )

                    def _patch_a_zero(pref: list[int]):
                        ra_t = raw_a_cur.clone()
                        al_t = A_log_cur.clone()
                        dtb_t = dt_bias_cur.clone()
                        for h_i in pref:
                            hi_i = h_to_hi[h_i]
                            ra_t[:, :, hi_i] = 0.0
                            if float(ly.A_log[h_i]) != 0.0:
                                dtb_t[hi_i] = _folded_bgdn_dt_bias(float(ly.A_log[h_i]), float(ly.dt_bias[h_i]))
                                al_t[hi_i] = 0.0
                        return ra_t, raw_b_cur, al_t, dtb_t

                    def _apply_a_zero_g(c_ly: Layer, h_i: int) -> None:
                        c_ly.a_read[h_i] = 0.0
                        _fold_bgdn_const_alpha(c_ly, h_i)

                    _bisect_ctrl_gpu(rem_a, _patch_a_zero, _apply_a_zero_g)

                    # 2c. `b_read -> 0` (`beta = 1`) + near-reflection `beta > 1.85` -> 1-term `one_slot`
                    b1_hs = sorted(
                        [h for hi, h in enumerate(lh) if ly.b_read[h].any() and float(b_means_sub[hi]) <= 1.85],
                        key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
                    )

                    def _patch_b1(pref: list[int]):
                        rb_t = raw_b_cur.clone()
                        for h_i in pref:
                            rb_t[:, :, h_to_hi[h_i]] = 0.0
                        return raw_a_cur, rb_t, A_log_cur, dt_bias_cur

                    _bisect_ctrl_gpu(
                        b1_hs, _patch_b1, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0)
                    )

                    b2_hs = [
                        h for hi, h in enumerate(lh)
                        if float(b_means_sub[hi]) > 1.85 and int(np.count_nonzero(ly.b_read[h])) > 1
                    ]
                    if b2_hs and one_slot is not None:
                        nr_one_t = nr_a[..., one_slot]
                        nr_one = float(nr_one_t.mean().item())
                        if abs(nr_one) >= 0.05:
                            rb_mu = _np32(raw_b_cur[:, :, [h_to_hi[h] for h in b2_hs]].float().mean(dim=(0, 1)))
                            b2_items = [(h, float(rb_mu[idx_b]) / nr_one) for idx_b, h in enumerate(b2_hs)]

                            def _patch_b2(pref: list[tuple[int, float]]):
                                rb_t = raw_b_cur.clone()
                                for h_i, val in pref:
                                    rb_t[:, :, h_to_hi[h_i]] = nr_one_t * val
                                return raw_a_cur, rb_t, A_log_cur, dt_bias_cur

                            def _apply_b2_g(c_ly: Layer, it: tuple[int, float]) -> None:
                                h_i, val = it
                                c_ly.b_read[h_i] = 0.0
                                c_ly.b_read[h_i, one_slot] = np.float32(val)

                            _bisect_ctrl_gpu(b2_items, _patch_b2, _apply_b2_g)

                # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv (GPU-cached!)
                if out.conv_size > 1:
                    taps: list[tuple[tuple[int, float, float], str, int, int, int, int]] = []
                    n_q_by_h = {
                        h: int((ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)).sum())
                        for h in lh
                    }
                    n_k_by_h = {
                        h: int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum())
                        for h in lh
                    }
                    for attr, sc_key, base_off, live_fn in (
                        ("q_conv", "q", 0, lambda h_i, c_i: bool(ly.q[h_i, c_i].any())),
                        ("k_conv", "k", HlD, lambda h_i, c_i: bool(ly.k[h_i, c_i].any())),
                        ("v_conv", "ov", 2 * HlD, lambda h_i, c_i: bool(ly.ov[h_i, c_i, 1].any())),
                    ):
                        arr = getattr(ly, attr)
                        tap_sc_arr = (
                            scores[attr][l]
                            if (
                                scores is not None
                                and attr in scores
                                and scores[attr].ndim == 4
                                and scores[attr].shape[-1] == out.conv_size
                            )
                            else None
                        )
                        sc_arr = scores[sc_key][l] if (scores is not None and sc_key in scores) else None
                        for hi, h in enumerate(lh):
                            is_1ch_head = (
                                (n_q_by_h[h] == 1)
                                if attr == "q_conv"
                                else ((n_k_by_h[h] == 1) if attr == "k_conv" else False)
                            )
                            for c_i in range(D):
                                if not live_fn(h, c_i):
                                    continue
                                row = arr[h, c_i]
                                nz = np.flatnonzero(row)
                                if len(nz) <= 1:
                                    continue
                                dom = int(nz[np.argmax(np.abs(row[nz]))])
                                minlag_t = int(nz[-1])
                                rn = float(np.linalg.norm(row)) + EPS
                                flat_row = base_off + hi * D + c_i
                                u_relp = float(sc_arr[h, c_i]) if sc_arr is not None else 1.0
                                for t_i in nz.tolist():
                                    if t_i == dom:
                                        continue
                                    rel_mag = float(abs(row[t_i])) / rn
                                    tap_score = (
                                        float(tap_sc_arr[h, c_i, t_i])
                                        if tap_sc_arr is not None
                                        else (u_relp * rel_mag)
                                    )
                                    is_1ch_minlag = 1 if (is_1ch_head and t_i == minlag_t) else 0
                                    taps.append(
                                        ((is_1ch_minlag, tap_score, rel_mag), attr, h, c_i, t_i, flat_row)
                                    )
                    if taps:
                        taps.sort(key=lambda it: it[0])
                        n_t = len(taps)
                        step_t = _bisect_step_tol(n_t)

                        def _try_taps_idx(drop_idx: list[int]):
                            qc_try = qkv_conv_np.copy()
                            for idx_d in drop_idx:
                                _, _, _, _, t_i, f_row = taps[idx_d]
                                qc_try[f_row, t_i] = 0.0
                            qc_t = _to_like(qc_try, r_a)
                            qf_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
                                qkv_lin, qc_t, n_heads=Hl, head_dim=D, eps=EPS
                            )
                            qr_t = _route_q(qf_t)
                            aw_t = _gdn_attn_write(qr_t, k_t, v_t, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur)
                            ok_t, res_t = _eval_aw_bgdn(aw_t)
                            return (aw_t, res_t, ev._last_metrics) if ok_t else None

                        lo, hi, best_k = 1, n_t, 0
                        best_t_res = None
                        tested_fail_t: set[int] = set()
                        if n_t >= 16:
                            r1 = _try_taps_idx([0])
                            if r1 is not None:
                                best_k = 1
                                best_t_res = r1
                                lo = 2
                            else:
                                tested_fail_t.add(1)
                                lo = hi + 1
                        while (hi - lo + 1) >= step_t:
                            mid = (lo + hi) // 2
                            rm = _try_taps_idx(list(range(mid)))
                            if rm is not None:
                                best_k = mid
                                best_t_res = rm
                                lo = mid + 1
                            else:
                                tested_fail_t.add(mid)
                                hi = mid - 1
                        # Bounded O(8) skip-over on lowest surviving non-dominant taps (reusing GPU qkv_lin!)
                        dropped_t_idx = list(range(best_k))
                        n_skip_t = min(8, n_t - best_k)
                        max_miss_t = 2 if n_t >= 16 else n_skip_t
                        consec_miss_t = 0
                        skip_t_changed = False
                        for idx_s in range(best_k, best_k + n_skip_t):
                            if consec_miss_t >= max_miss_t:
                                break
                            if idx_s == best_k and (best_k + 1) in tested_fail_t and not skip_t_changed:
                                consec_miss_t += 1
                                continue
                            trial_drop = [*dropped_t_idx, idx_s]
                            rm_s = _try_taps_idx(trial_drop)
                            if rm_s is not None:
                                dropped_t_idx = trial_drop
                                best_t_res = rm_s
                                skip_t_changed = True
                                consec_miss_t = 0
                            else:
                                consec_miss_t += 1
                        if dropped_t_idx and best_t_res is not None:
                            aw_t, res_t, met_t = best_t_res
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for idx_d in dropped_t_idx:
                                _, attr, h, c_i, t_i, _ = taps[idx_d]
                                getattr(c_ly, attr)[h, c_i, t_i] = 0.0
                            out = c
                            attn_write_cur = aw_t
                            dirty_resid = True
                            _sync_bgdn_accept(out, res_t, met_t, l, site_a)

                if l < last_bgdn_l and attn_write_cur is None:
                    attn_write_cur = _gdn_attn_write(
                        q_routed_cur, k_cur, v_act_cur, raw_a_cur, raw_b_cur, A_log_cur, dt_bias_cur
                    )

            # Advance residual / block-routing state locally if more bGDN layers remain
            if l < last_bgdn_l:
                assert attn_write_cur is not None
                inj_a_step = ev._inject_at(l, "attn", Tq_n)
                aw_step_b = attn_write_cur if inj_a_step is None else (attn_write_cur + inj_a_step)
                if use_br:
                    cp_after_attn = aw_step_b if opens else (br_partial_cur[:, at_l] + aw_step_b)
                    if M == 0:
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_attn]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_attn
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    r_cur = r_a[:, at_l] + aw_step_b

                if M > 0:
                    site_m = f"L{l} mlp"
                    inj_m_b = ev._inject_at(l, "mlp", Tq_n)
                    if not ly.mlp[:, 2].any() or not pl_l.mlp_alive or pl_l.W_mlp_gu_sub is None or pl_l.W_mlp_d_sub is None:
                        if use_br:
                            assert br_partial_cur is not None
                            cp_dead = br_partial_cur if inj_m_b is None else (br_partial_cur + inj_m_b)
                            if closes_l:
                                br_banks_cur = [*br_banks_cur, cp_dead]
                                br_partial_cur = None
                            else:
                                br_partial_cur = cp_dead
                        elif inj_m_b is not None:
                            assert r_cur is not None
                            r_cur = r_cur + inj_m_b
                    else:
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

                        if not dirty_resid and run_cur is not None and "mlp write" in run_cur.layers[l]:
                            mw_l = run_cur.layers[l]["mlp write"]
                        else:
                            nr_m = F.rms_norm(r_m, (d,), None, EPS)
                            Ml_l = len(pl_l.live_mlp)
                            g_m, u_m = (nr_m @ pl_l.W_mlp_gu_sub.T).split(Ml_l, dim=-1)
                            mw_l = (F.silu(g_m) * u_m) @ pl_l.W_mlp_d_sub

                        mw_step_b = mw_l if inj_m_b is None else (mw_l + inj_m_b)
                        if use_br:
                            assert br_partial_cur is not None
                            cp_after_mlp = br_partial_cur + mw_step_b
                            if closes_l:
                                br_banks_cur = [*br_banks_cur, cp_after_mlp]
                                br_partial_cur = None
                            else:
                                br_partial_cur = cp_after_mlp
                        else:
                            r_cur = r_m + mw_step_b

        if ev.cur_prep is not None and dirty_parts:
            ev.cur_prep = ev.cur_prep.with_layers(dirty_parts, out, logits_only=True)
            ev._io_ref = ev._io_only_ref(out, ev.cur_prep)
        if earliest_edit_site is not None and ev.cur_run is not None:
            si = ev.order[earliest_edit_site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)
        ev._br_bank_cache = None
        return out

    one_slot: int | None = None
    run_ctrl: Run | None = None

    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"

        # 1. Unqueried K ballast channels (column j of B_h[q_live] is all 0), batched + bisected
        unq_list: list[tuple[float, int, int]] = []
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
                mag = float(np.linalg.norm(ly.k_conv[h, j]))
                unq_list.append((mag, h, j))
        if unq_list:
            unq_list.sort(key=lambda it: it[0])
            c = out.copy(layers={l}, copy_io=False)
            for _, h, j in unq_list:
                _zero_k_unit(c.layers[l], h, j)
                _cleanup_dead_kq(c.layers[l], h, preserve_rmsnorm_ballast=True)
            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                out = c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_ctrl = None
            elif len(unq_list) > 1:
                lo_u, hi_u, best_u = 1, len(unq_list) - 1, None
                c1 = out.copy(layers={l}, copy_io=False)
                _zero_k_unit(c1.layers[l], unq_list[0][1], unq_list[0][2])
                _cleanup_dead_kq(c1.layers[l], unq_list[0][1], preserve_rmsnorm_ballast=True)
                if _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                    best_u = c1
                    lo_u = 2
                    while lo_u <= hi_u:
                        mid_u = (lo_u + hi_u) // 2
                        c2 = out.copy(layers={l}, copy_io=False)
                        for _, h, j in unq_list[:mid_u]:
                            _zero_k_unit(c2.layers[l], h, j)
                            _cleanup_dead_kq(c2.layers[l], h, preserve_rmsnorm_ballast=True)
                        if _ok(ok_fn, c2, start_site=site_a, edit_layer=l):
                            best_u = c2
                            lo_u = mid_u + 1
                        else:
                            hi_u = mid_u - 1
                if best_u is not None:
                    out = best_u
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_ctrl = None

        # 2. bGDN alpha / beta control pruning (RelP-ordered + bisected with probe-1!)
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        need_ctrl = any(
            ly.a_read[h].any() or ly.b_read[h].any() or float(ly.A_log[h]) != 0.0
            or (-20.0 < float(ly.dt_bias[h]) < 9.5)
            for h in live_hs
        )
        if live_hs and need_ctrl:
            if run_ctrl is None:
                run_ctrl = _get_run(ok_fn, out, x)
                if one_slot is None:
                    one_slot = _constant_anchor_slot(run_ctrl, out.d)
            alpha_l = run_ctrl.layers[l].get("alpha")
            beta_l = run_ctrl.layers[l].get("beta")
            a_means = (
                _np32(alpha_l.float().mean(dim=(0, 1)))
                if alpha_l is not None
                else np.full(H, 0.5, dtype=np.float32)
            )
            b_means = (
                _np32(beta_l.float().mean(dim=(0, 1)))
                if beta_l is not None
                else np.full(H, 1.0, dtype=np.float32)
            )
            sc_a = scores.get("alpha")[l] if (scores is not None and "alpha" in scores) else None
            sc_b = scores.get("beta")[l] if (scores is not None and "beta" in scores) else None

            def _bisect_head_edits(items: list, apply_fn) -> None:
                nonlocal out, ly, run_ctrl
                if not items:
                    return
                c_all = out.copy(layers={l}, copy_io=False)
                for it in items:
                    apply_fn(c_all.layers[l], it)
                if _ok(ok_fn, c_all, start_site=site_a, edit_layer=l):
                    out = c_all
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]
                    run_ctrl = None
                    return
                if len(items) == 1:
                    return
                c1 = out.copy(layers={l}, copy_io=False)
                apply_fn(c1.layers[l], items[0])
                if not _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                    return
                best_c = c1
                lo_h, hi_h = 2, len(items) - 1
                while lo_h <= hi_h:
                    mid_h = (lo_h + hi_h) // 2
                    cm = out.copy(layers={l}, copy_io=False)
                    for it in items[:mid_h]:
                        apply_fn(cm.layers[l], it)
                    if _ok(ok_fn, cm, start_site=site_a, edit_layer=l):
                        best_c = cm
                        lo_h = mid_h + 1
                    else:
                        hi_h = mid_h - 1
                out = best_c
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]
                run_ctrl = None

            # 2a. Snap near-1 accumulators (`alpha=1`), near-0 stateless heads (`alpha~0`),
            # and near-default `alpha=0.5` (`(0, 0, 0)` -> omitted from .etaoin!)
            a_edits: list[tuple[float, int, float]] = []
            for h in live_hs:
                am = float(a_means[h])
                sa = float(sc_a[h]) if sc_a is not None else float(h)
                if am > 0.85 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) > -20.0):
                    a_edits.append((sa, h, -25.0))
                elif am < 0.05 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) < 9.5):
                    a_edits.append((sa, h, 10.0))
                elif 0.42 < am < 0.58 and (ly.a_read[h].any() or float(ly.A_log[h]) != 0.0 or float(ly.dt_bias[h]) != 0.0):
                    a_edits.append((sa, h, 0.0))
            a_edits.sort(key=lambda it: it[0])

            def _apply_a_snap(c_ly: Layer, it: tuple[float, int, float]) -> None:
                _, h_i, dtb = it
                c_ly.a_read[h_i] = 0.0
                c_ly.A_log[h_i] = np.float32(0.0)
                c_ly.dt_bias[h_i] = np.float32(dtb)

            _bisect_head_edits(a_edits, _apply_a_snap)

            # 2b. Remaining live `a_read -> 0` (folding `A_log -> 0` immediately, RelP-ordered + bisected)
            rem_a = sorted(
                [h for h in live_hs if ly.a_read[h].any()],
                key=lambda h: float(sc_a[h]) if sc_a is not None else float(h),
            )

            def _apply_a_zero(c_ly: Layer, h_i: int) -> None:
                c_ly.a_read[h_i] = 0.0
                _fold_bgdn_const_alpha(c_ly, h_i)

            _bisect_head_edits(rem_a, _apply_a_zero)

            # 2c. `b_read -> 0` (`beta = 1`, RelP-ordered + bisected) + near-reflection `beta > 1.85` -> 1-term `one_slot`
            b1_hs = sorted(
                [h for h in live_hs if ly.b_read[h].any() and float(b_means[h]) <= 1.85],
                key=lambda h: float(sc_b[h]) if sc_b is not None else float(h),
            )
            _bisect_head_edits(b1_hs, lambda c_ly, h_i: c_ly.b_read[h_i].__setitem__(slice(None), 0.0))

            b2_hs = [
                h for h in live_hs
                if float(b_means[h]) > 1.85 and int(np.count_nonzero(ly.b_read[h])) > 1
            ]
            if b2_hs and one_slot is not None:
                if run_ctrl is None:
                    run_ctrl = _get_run(ok_fn, out, x)
                nr_a = _norm_resid(run_ctrl, site_a)
                nr_one = float(nr_a[..., one_slot].mean().item())
                if abs(nr_one) >= 0.05:
                    Wb2 = _to_like(ly.b_read[b2_hs], nr_a)
                    rb_mu = _np32((nr_a @ Wb2.T).mean(dim=(0, 1)))
                    b2_items = [(h, float(rb_mu[idx_b]) / nr_one) for idx_b, h in enumerate(b2_hs)]

                    def _apply_b2(c_ly: Layer, it: tuple[int, float]) -> None:
                        h_i, val = it
                        c_ly.b_read[h_i] = 0.0
                        c_ly.b_read[h_i, one_slot] = np.float32(val)

                    _bisect_head_edits(b2_items, _apply_b2)

        # 3. Per-tap conv pruning across all live q_conv / k_conv / v_conv (probe-1 + bisection + skip-over!)
        if out.conv_size > 1:
            taps: list[tuple[tuple[int, float, float], str, int, int, int]] = []
            n_q_by_h_fb = {
                h: int((ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)).sum())
                for h in range(H)
                if _head_alive(ly, h)
            }
            n_k_by_h_fb = {
                h: int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum())
                for h in range(H)
                if _head_alive(ly, h)
            }
            for attr, sc_key, live_fn in (
                ("q_conv", "q", lambda h_i, c_i: bool(ly.q[h_i, c_i].any())),
                ("k_conv", "k", lambda h_i, c_i: bool(ly.k[h_i, c_i].any())),
                ("v_conv", "ov", lambda h_i, c_i: bool(ly.ov[h_i, c_i, 1].any())),
            ):
                arr = getattr(ly, attr)
                tap_sc_arr = (
                    scores[attr][l]
                    if (
                        scores is not None
                        and attr in scores
                        and scores[attr].ndim == 4
                        and scores[attr].shape[-1] == out.conv_size
                    )
                    else None
                )
                sc_arr = scores[sc_key][l] if (scores is not None and sc_key in scores) else None
                for h in range(H):
                    if not _head_alive(ly, h):
                        continue
                    is_1ch_head = (
                        (n_q_by_h_fb[h] == 1)
                        if attr == "q_conv"
                        else ((n_k_by_h_fb[h] == 1) if attr == "k_conv" else False)
                    )
                    for c_i in range(D):
                        if not live_fn(h, c_i):
                            continue
                        row = arr[h, c_i]
                        nz = np.flatnonzero(row)
                        if len(nz) <= 1:
                            continue
                        dom = int(nz[np.argmax(np.abs(row[nz]))])
                        minlag_t = int(nz[-1])
                        rn = float(np.linalg.norm(row)) + EPS
                        u_relp = float(sc_arr[h, c_i]) if sc_arr is not None else 1.0
                        for t_i in nz.tolist():
                            if t_i == dom:
                                continue
                            rel_mag = float(abs(row[t_i])) / rn
                            tap_score = (
                                float(tap_sc_arr[h, c_i, t_i])
                                if tap_sc_arr is not None
                                else (u_relp * rel_mag)
                            )
                            is_1ch_minlag = 1 if (is_1ch_head and t_i == minlag_t) else 0
                            taps.append(((is_1ch_minlag, tap_score, rel_mag), attr, h, c_i, t_i))
            if taps:
                taps.sort(key=lambda it: it[0])  # smallest RelP-weighted relative tap first
                n_t = len(taps)
                step_t = _bisect_step_tol(n_t)
                lo, hi, best_k = 1, n_t, 0
                best_c = out
                tested_fail_t_fb: set[int] = set()
                if n_t >= 16:
                    c1 = out.copy(layers={l}, copy_io=False)
                    _, a1, h1, ci1, ti1 = taps[0]
                    getattr(c1.layers[l], a1)[h1, ci1, ti1] = 0.0
                    if _ok(ok_fn, c1, start_site=site_a, edit_layer=l):
                        best_k = 1
                        best_c = c1
                        lo = 2
                    else:
                        tested_fail_t_fb.add(1)
                        lo = hi + 1
                while (hi - lo + 1) >= step_t:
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
                        tested_fail_t_fb.add(mid)
                        hi = mid - 1
                # Bounded O(8) skip-over on lowest surviving non-dominant taps
                n_skip_t_fb = min(8, n_t - best_k)
                max_miss_t_fb = 2 if n_t >= 16 else n_skip_t_fb
                consec_miss_t_fb = 0
                skip_t_fb_changed = False
                for idx_s in range(best_k, best_k + n_skip_t_fb):
                    if consec_miss_t_fb >= max_miss_t_fb:
                        break
                    if idx_s == best_k and (best_k + 1) in tested_fail_t_fb and not skip_t_fb_changed:
                        consec_miss_t_fb += 1
                        continue
                    c = best_c.copy(layers={l}, copy_io=False)
                    _, attr, h, c_i, t_i = taps[idx_s]
                    getattr(c.layers[l], attr)[h, c_i, t_i] = 0.0
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        best_c = c
                        skip_t_fb_changed = True
                        consec_miss_t_fb = 0
                    else:
                        consec_miss_t_fb += 1
                if best_c is not out:
                    out = best_c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    run_ctrl = None

    return out


def _drop_units_with_mean_absorb(
    lst: Listing,
    x: torch.Tensor,
    scores: dict[str, np.ndarray],
    ok_fn,
    *,
    max_trials_per_sublayer: int = 8,
    max_consecutive_misses: int = 2,
    layer_set: set[int] | None = None,
) -> Listing:
    """Mild mean-write absorption (mean ablation) when raw zero-ablation fails:
    prioritizes genuinely near-constant units by ascending coefficient of variation `sd / |mu|`
    (trying a batch of strictly constant `sd < 0.05 * |mu|` units and whole-head constant writes
    first!) before falling back to low-RelP units. Absorbs `delta_mean` into:
    (a) a vectorized nearly-constant surviving carrier in the same sublayer (O(1) suffix-only),
    (c) final-layer `reads[:, one_slot]` (Block AttnRes scaled & centered, suffix-only),
    (b) `val_bias` / live `pos` / compact-vocab `embed` (`V <= 64`, Block AttnRes scaled).
    """
    out = lst
    L, M, d = out.n_layers, out.mlp_dim, out.d
    run = _get_run(ok_fn, out, x)
    one_slot = _constant_anchor_slot(run, d)
    use_br = out.routing_block_size > 0
    K_br = out.routing_block_size

    ro_w: np.ndarray | None = None
    if use_br and run.br_banks and "output" in run.br_state:
        n_fin, cp = run.br_state["output"]
        banks_o = [run.br_banks[k] for k in range(n_fin)]
        if cp is not None:
            banks_o.append(cp)
        n_b = len(banks_o)
        if n_b >= 1:
            if out.readout_router is None or (not out.readout_router[0].any() and not out.readout_router[1].any()):
                ro_w = np.full(n_b, 1.0 / n_b, dtype=np.float64)
            else:
                q_r, b_r = out.readout_router
                if len(b_r) == n_b:
                    dev_r = banks_o[0].device
                    q_t = torch.as_tensor(q_r, dtype=torch.float32, device=dev_r)
                    b_t = torch.as_tensor(b_r, dtype=torch.float32, device=dev_r)
                    T_min = min(bk.shape[1] for bk in banks_o)
                    sc_l = []
                    for ki, bk in enumerate(banks_o):
                        bks = bk[:, -1:] if (T_min == 1 and bk.shape[1] > 1) else bk
                        bkf = bks.float()
                        bkn = bkf * torch.rsqrt(bkf.square().mean(dim=-1, keepdim=True) + EPS)
                        sc_l.append((bkn * q_t).sum(dim=-1) + b_t[ki])
                    ro_w = _np64(F.softmax(torch.stack(sc_l, dim=-1), dim=-1).reshape(-1, n_b).mean(dim=0))

    nr_one_out: float = 0.0
    rms_out_mean: float = 0.0
    if one_slot is not None and "output" in run.resid:
        nr_out = _norm_resid(run, "output")
        nr_one_out = float(nr_out[..., one_slot].mean().item())
        r_out = run.resid["output"].reshape(-1, d).float()
        rms_out_mean = float(torch.sqrt(r_out.square().mean(dim=-1) + EPS).mean().item())

    allow_embed_absorb = bool(out.vocab is not None and out.vocab <= 64)
    total_live = sum(
        int(ly.ov[:, :, 2].any(axis=-1).sum()) + (int(ly.mlp[:, 2].any(axis=-1).sum()) if M > 0 else 0)
        for ly in out.layers
    )
    eff_trials = min(max_trials_per_sublayer, 4 if total_live > 512 else max_trials_per_sublayer)

    def _find_ov_carrier(cur_ly: Layer, ov_mu: np.ndarray, ov_sd: np.ndarray) -> tuple[int, int, float] | None:
        H_l, D_l = cur_ly.heads, cur_ly.head_dim
        live_m = cur_ly.ov[:, :, 2].any(axis=-1).reshape(-1)
        abs_mu = np.abs(ov_mu)
        ok_m = live_m & (abs_mu > 0.1) & (ov_sd < 0.03 * abs_mu)
        if not ok_m.any():
            return None
        cand_i = np.flatnonzero(ok_m)
        best_idx = int(cand_i[int(np.argmin(ov_sd[cand_i] / abs_mu[cand_i]))])
        return best_idx // D_l, best_idx % D_l, float(ov_mu[best_idx])

    def _find_mlp_carrier(cur_ly: Layer, m_mu: np.ndarray, m_sd: np.ndarray) -> tuple[int, float] | None:
        live_m = cur_ly.mlp[:, 2].any(axis=-1)
        abs_mu = np.abs(m_mu)
        ok_m = live_m & (abs_mu > 0.1) & (m_sd < 0.03 * abs_mu)
        if not ok_m.any():
            return None
        cand_i = np.flatnonzero(ok_m)
        best_idx = int(cand_i[int(np.argmin(m_sd[cand_i] / abs_mu[cand_i]))])
        return best_idx, float(m_mu[best_idx])

    def _try_absorb_candidate(
        cur: Listing,
        base_drop: Listing,
        l_idx: int,
        sub: str,
        delta_mean: np.ndarray,
        ov_stats: tuple[np.ndarray, np.ndarray] | None,
        mlp_stats: tuple[np.ndarray, np.ndarray] | None,
    ) -> Listing | None:
        if float(np.linalg.norm(delta_mean)) < 1e-4:
            return None
        site = f"L{l_idx} {sub}"
        c_ly = base_drop.layers[l_idx]

        # Target (a): vectorized same-sublayer constant-open carrier (O(1) suffix-only)
        if sub == "attn" and _mixer_alive(c_ly) and ov_stats is not None:
            carrier = _find_ov_carrier(c_ly, ov_stats[0], ov_stats[1])
            if carrier is not None:
                ch, cu, cmu = carrier
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].ov[ch, cu, 2] = (
                    cand.layers[l_idx].ov[ch, cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        if sub == "mlp" and M > 0 and c_ly.mlp[:, 2].any() and mlp_stats is not None:
            carrier_m = _find_mlp_carrier(c_ly, mlp_stats[0], mlp_stats[1])
            if carrier_m is not None:
                cu, cmu = carrier_m
                cand = base_drop.copy(layers={l_idx}, copy_io=False)
                cand.layers[l_idx].mlp[cu, 2] = (
                    cand.layers[l_idx].mlp[cu, 2].astype(np.float64) + delta_mean / cmu
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        # Target (c) & Target (b): IO/readout absorption (only when `layer_set is None`)
        if layer_set is not None:
            return None

        # Target (c): final-layer readout `one_slot` logit-bias absorption (Block AttnRes scaled & centered)
        has_down = any(
            _mixer_alive(cur.layers[ll]) or (M > 0 and cur.layers[ll].mlp[:, 2].any())
            for ll in range(l_idx + 1, L)
        )
        if sub == "attn" and M > 0 and cur.layers[l_idx].mlp[:, 2].any():
            has_down = True
        if not has_down and one_slot is not None and abs(nr_one_out) >= 0.05 and rms_out_mean > 1e-4:
            w_scale = 1.0
            if use_br and ro_w is not None:
                bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
                w_scale = float(ro_w[bank_idx])
            if w_scale > 1e-3:
                d_logits = ((delta_mean * w_scale) / rms_out_mean) @ cur.reads.astype(np.float64).T
                if cur.out > 1:
                    d_logits = d_logits - d_logits.mean()
                cand = base_drop.copy(layers={l_idx}, copy_io=True)
                cand.reads[:, one_slot] = (
                    cand.reads[:, one_slot].astype(np.float64) + d_logits / nr_one_out
                ).astype(np.float32)
                if _ok(ok_fn, cand, start_site=site, edit_layer=l_idx):
                    _accept(ok_fn, cand, start_site=site, edit_layer=l_idx)
                    return cand

        # Target (b): constant input bias (`val_bias`, already-live `pos`, or compact-vocab `embed`)
        emb_scale = 1.0
        if use_br and ro_w is not None and len(ro_w) >= 2:
            bank_idx = min(len(ro_w) - 1, 1 + (l_idx // K_br))
            if ro_w[0] > 0.05:
                emb_scale = float(np.clip(ro_w[bank_idx] / ro_w[0], 0.25, 4.0))
        d_in = delta_mean * emb_scale
        if allow_embed_absorb:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.embed = (cand.embed.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.val_bias is not None:
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.val_bias = (cand.val_bias.astype(np.float64) + d_in).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        elif cur.pos_embed and cur.pos is not None and cur.pos.any():
            cand = base_drop.copy(layers=set(), copy_io=True)
            cand.pos = (cand.pos.astype(np.float64) + d_in[None, :]).astype(np.float32)
            if _ok(ok_fn, cand):
                _accept(ok_fn, cand)
                return cand
        return None

    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        layer_changed = False

        # 1. Surviving OV heads & units (whole-head constant/depleted -> CV batch -> per-unit CV -> low-RelP)
        if _mixer_alive(ly) and "ov" in run.layers[l]:
            ov_f = run.layers[l]["ov"].reshape(-1, H * D).float()
            ov_mu = _np32(ov_f.mean(dim=0))
            ov_sd = _np32(ov_f.std(dim=0))

            # 1a. Whole-head near-constant write absorption AND depleted head-finish cleanup
            # (>=50% OV zeroed and <=16 live OV left -> test raw drop + mean-absorbed drop)
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    continue
                ov_h = [u for u in range(D) if out.layers[l].ov[h, u, 2].any()]
                is_depleted = 0 < len(ov_h) <= 16 and 2 * len(ov_h) <= D
                if not is_depleted and len(ov_h) < 2:
                    continue
                if is_depleted:
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_head(c_drop.layers[l], h)
                    if _ok(ok_fn, c_drop, start_site=f"L{l} attn", edit_layer=l):
                        out = c_drop
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                        layer_changed = True
                        continue
                ah = ov_f[:, [h * D + u for u in ov_h]]
                wh = ah @ torch.as_tensor(out.layers[l].ov[h, ov_h, 2], dtype=torch.float32, device=ah.device)
                wh_mu = wh.mean(dim=0)
                wh_mu_n = float(wh_mu.norm().item())
                wh_sd_n = float((wh - wh_mu).square().sum(dim=-1).mean().sqrt().item())
                if (wh_mu_n > 1e-3 and wh_sd_n < 0.10 * wh_mu_n) or (is_depleted and wh_mu_n > 1e-4):
                    c_drop = out.copy(layers={l}, copy_io=False)
                    _zero_head(c_drop.layers[l], h)
                    accepted = _try_absorb_candidate(
                        out, c_drop, l, "attn", _np64(wh_mu), (ov_mu, ov_sd), None
                    )
                    if accepted is not None:
                        out = accepted
                        layer_changed = True

            # 1b. Batch-try strictly near-constant OV units (`sd < 0.05 * |mu|`) first
            const_ov = [
                (float(ov_sd[h * D + u]) / (abs(float(ov_mu[h * D + u])) + 1e-6), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any()
                and abs(float(ov_mu[h * D + u])) > 1e-3
                and float(ov_sd[h * D + u]) < 0.05 * abs(float(ov_mu[h * D + u]))
            ]
            if len(const_ov) >= 2:
                const_ov.sort(key=lambda it: it[0])
                drop_set = {(h, u) for _, h, u in const_ov}
                delta_tot = sum(
                    float(ov_mu[h * D + u]) * out.layers[l].ov[h, u, 2].astype(np.float64)
                    for _, h, u in const_ov
                )
                if ly.mixer == "btga":
                    c_b = out.copy(layers={l}, copy_io=False)
                    for h, u in drop_set:
                        _zero_ov_unit(c_b.layers[l], h, u)
                    for h in {h for h, _ in drop_set}:
                        if not _head_alive(c_b.layers[l], h):
                            _zero_head(c_b.layers[l], h)
                else:
                    keep_ov = {
                        (hh, uu) for hh in range(H) for uu in range(D)
                        if (hh, uu) not in drop_set
                        and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                    }
                    c_b = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                accepted = _try_absorb_candidate(out, c_b, l, "attn", delta_tot, (ov_mu, ov_sd), None)
                if accepted is not None:
                    out = accepted
                    layer_changed = True

            # 1c. Per-unit trials: near-constant CV (`sd < 0.25 * |mu|`) first, then low-RelP fallback
            cv_ov = [
                (float(ov_sd[h * D + u]) / (abs(float(ov_mu[h * D + u])) + 1e-6), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any()
                and abs(float(ov_mu[h * D + u])) > 1e-3
                and float(ov_sd[h * D + u]) < 0.25 * abs(float(ov_mu[h * D + u]))
            ]
            cv_ov.sort(key=lambda it: it[0])
            seen_ov = {(h, u) for _, h, u in cv_ov}
            relp_ov = [
                (float(scores["ov"][l, h, u]), h, u)
                for h in range(H) for u in range(D)
                if out.layers[l].ov[h, u, 2].any() and (h, u) not in seen_ov
            ]
            relp_ov.sort(key=lambda it: it[0])
            order_ov = [(h, u) for _, h, u in cv_ov[:eff_trials]] + [(h, u) for _, h, u in relp_ov[:eff_trials]]
            misses = 0
            for h, u in order_ov[: max(eff_trials, len(cv_ov[:eff_trials]) + 2)]:
                if not out.layers[l].ov[h, u, 2].any():
                    continue
                mu_act = float(ov_mu[h * D + u])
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
                        if (hh != h or uu != u)
                        and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                    }
                    c_drop = _prune_bgdn_ov_layer(out, run, l, keep_ov)
                accepted = _try_absorb_candidate(out, c_drop, l, "attn", delta_mu, (ov_mu, ov_sd), None)
                if accepted is not None:
                    out = accepted
                    layer_changed = True
                    misses = 0
                else:
                    misses += 1
                    if misses >= max_consecutive_misses and (h, u) not in seen_ov:
                        break

        if layer_changed:
            run = _get_run(ok_fn, out, x)
            layer_changed = False

        # 2. Surviving MLP units (CV batch -> per-unit CV -> low-RelP fallback)
        if M > 0 and out.layers[l].mlp[:, 2].any() and ("mlp_mu" in run.layers[l] or "mlp" in run.layers[l]):
            if "mlp_mu" in run.layers[l] and "mlp_sd" in run.layers[l]:
                m_mu = _np32(run.layers[l]["mlp_mu"])
                m_sd = _np32(run.layers[l]["mlp_sd"])
            else:
                m_f = run.layers[l]["mlp"].reshape(-1, M).float()
                m_mu = _np32(m_f.mean(dim=0))
                m_sd = _np32(m_f.std(dim=0))

            const_m = [
                (float(m_sd[u]) / (abs(float(m_mu[u])) + 1e-6), u)
                for u in range(M)
                if out.layers[l].mlp[u, 2].any()
                and abs(float(m_mu[u])) > 1e-3
                and float(m_sd[u]) < 0.05 * abs(float(m_mu[u]))
            ]
            if len(const_m) >= 2:
                delta_tot_m = sum(
                    float(m_mu[u]) * out.layers[l].mlp[u, 2].astype(np.float64)
                    for _, u in const_m
                )
                c_bm = out.copy(layers={l}, copy_io=False)
                for _, u in const_m:
                    c_bm.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_bm, l, "mlp", delta_tot_m, None, (m_mu, m_sd))
                if accepted is not None:
                    out = accepted
                    layer_changed = True

            cv_m = [
                (float(m_sd[u]) / (abs(float(m_mu[u])) + 1e-6), u)
                for u in range(M)
                if out.layers[l].mlp[u, 2].any()
                and abs(float(m_mu[u])) > 1e-3
                and float(m_sd[u]) < 0.25 * abs(float(m_mu[u]))
            ]
            cv_m.sort(key=lambda it: it[0])
            seen_m = {u for _, u in cv_m}
            relp_m = [
                (float(scores["mlp"][l, u]), u)
                for u in range(M) if out.layers[l].mlp[u, 2].any() and u not in seen_m
            ]
            relp_m.sort(key=lambda it: it[0])
            order_m = [u for _, u in cv_m[:eff_trials]] + [u for _, u in relp_m[:eff_trials]]
            misses = 0
            for u in order_m[: max(eff_trials, len(cv_m[:eff_trials]) + 2)]:
                if not out.layers[l].mlp[u, 2].any():
                    continue
                mu_act = float(m_mu[u])
                delta_mu = mu_act * out.layers[l].mlp[u, 2].astype(np.float64)
                if float(np.linalg.norm(delta_mu)) < 1e-4:
                    continue
                c_drop = out.copy(layers={l}, copy_io=False)
                c_drop.layers[l].mlp[u] = 0.0
                accepted = _try_absorb_candidate(out, c_drop, l, "mlp", delta_mu, None, (m_mu, m_sd))
                if accepted is not None:
                    out = accepted
                    layer_changed = True
                    misses = 0
                else:
                    misses += 1
                    if misses >= max_consecutive_misses and u not in seen_m:
                        break

        if layer_changed and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    return out


# --- Stage 3a: snap units (single owner of constant-open / constant-Q / always-closed criteria) --

def _stage_snap_units(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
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
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _probe1_bisect_layer(l_idx: int, site: str, items: list, apply_fn) -> None:
        nonlocal out
        if len(items) <= 1:
            return
        c1 = out.copy(layers={l_idx}, copy_io=False)
        apply_fn(c1.layers[l_idx], items[0])
        if not _ok(ok_fn, c1, start_site=site, edit_layer=l_idx):
            return
        best_c = c1
        lo_p, hi_p = 2, len(items) - 1
        while lo_p <= hi_p:
            mid_p = (lo_p + hi_p) // 2
            cm = out.copy(layers={l_idx}, copy_io=False)
            for it in items[:mid_p]:
                apply_fn(cm.layers[l_idx], it)
            if _ok(ok_fn, cm, start_site=site, edit_layer=l_idx):
                best_c = cm
                lo_p = mid_p + 1
            else:
                hi_p = mid_p - 1
        out = best_c
        _accept(ok_fn, out, start_site=site, edit_layer=l_idx)

    # 1. Always-closed OV & MLP units -> 0 (vectorized per layer; reuses device weights when resident)
    prep_3a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    closed_ov_by_l: dict[int, set[tuple[int, int]]] = {}
    closed_m_by_l: dict[int, list[int]] = {}
    first_closed_site: str | None = None
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        H, D = ly.heads, ly.head_dim
        pl = prep_3a.layers[l] if prep_3a is not None else None
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        if ly.ov.any():
            live_ov = [(h, u) for h in range(H) for u in range(D) if ly.ov[h, u].any()]
            if live_ov:
                Wg = None
                if pl is not None and pl.mixer_alive and pl.W_g_sub is not None:
                    if ly.mixer == "bgdn":
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        if all(h in h_to_hi for h, _ in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(len(pl.live_heads), D)
                            closed_in_l = {
                                (h, u) for h, u in live_ov if float(gmax_sub[h_to_hi[h], u]) < 0.02
                            }
                            Wg = pl.W_g_sub  # sentinel indicating already computed
                    else:
                        h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                        u_to_oi = {uu: oi for oi, uu in enumerate(pl.live_ov_cols)}
                        if all(h in h_to_hi and u in u_to_oi for h, u in live_ov):
                            gp_sub = nr_a[:, at] @ pl.W_g_sub.T
                            gmax_sub = _np32(torch.sigmoid(gp_sub).amax(dim=(0, 1))).reshape(
                                len(pl.live_heads), len(pl.live_ov_cols)
                            )
                            closed_in_l = {
                                (h, u) for h, u in live_ov if float(gmax_sub[h_to_hi[h], u_to_oi[u]]) < 0.02
                            }
                            Wg = pl.W_g_sub
                if Wg is None:
                    Wg_t = _to_like(np.stack([ly.ov[h, u, 0] for h, u in live_ov], axis=0), nr_a)
                    gp_all = nr_a[:, at] @ Wg_t.T  # [B, Tq, K]
                    gmax = _np32(torch.sigmoid(gp_all).amax(dim=(0, 1)))
                    closed_in_l = {live_ov[idx] for idx in np.flatnonzero(gmax < 0.02).tolist()}
                if closed_in_l:
                    closed_ov_by_l[l] = closed_in_l
                    if first_closed_site is None:
                        first_closed_site = f"L{l} attn"
        if M > 0 and ly.mlp.any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            live_m = [u for u in range(M) if ly.mlp[u].any()]
            if live_m:
                if (
                    pl is not None
                    and pl.mlp_alive
                    and pl.W_mlp_gu_sub is not None
                    and len(pl.live_mlp) == len(live_m)
                    and list(pl.live_mlp) == live_m
                ):
                    Wg_m = pl.W_mlp_gu_sub[: len(live_m)]
                else:
                    Wg_m = _to_like(ly.mlp[live_m, 0], nr_m)
                gmax_m = _np32((nr_m @ Wg_m.T).amax(dim=(0, 1)))
                cm = [live_m[idx] for idx in np.flatnonzero(gmax_m < -6.0).tolist()]
                if cm:
                    closed_m_by_l[l] = cm
                    if first_closed_site is None:
                        first_closed_site = f"L{l} mlp"
    if closed_ov_by_l or closed_m_by_l:
        edit_ls = set(closed_ov_by_l) | set(closed_m_by_l)
        closed_layers: dict[int, str] = {
            l: ("both" if (l in closed_ov_by_l and l in closed_m_by_l) else ("attn" if l in closed_ov_by_l else "mlp"))
            for l in edit_ls
        }
        c = out.copy(layers=edit_ls, copy_io=False)
        has_bgdn_closed = any(out.layers[l].mixer == "bgdn" for l in closed_ov_by_l)
        c_comp = out.copy(layers=edit_ls, copy_io=False) if has_bgdn_closed else None
        for l, closed_in_l in closed_ov_by_l.items():
            ly_c = c.layers[l]
            H, D = ly_c.heads, ly_c.head_dim
            for h, u in closed_in_l:
                _zero_ov_unit(ly_c, h, u)
            for h in range(H):
                if not _head_alive(ly_c, h):
                    _zero_head(ly_c, h)
            if c_comp is not None:
                keep_ov = {
                    (h, u) for h in range(H) for u in range(D)
                    if (h, u) not in closed_in_l
                    and (out.layers[l].ov[h, u].any() or (ly_c.mixer == "bgdn" and out.layers[l].v_conv[h, u].any()))
                }
                c_comp.layers[l] = _prune_bgdn_ov_layer(c_comp, run, l, keep_ov, compensate=(ly_c.mixer == "bgdn")).layers[l]
        for l, cm in closed_m_by_l.items():
            c.layers[l].mlp[cm] = 0.0
            if c_comp is not None:
                c_comp.layers[l].mlp[cm] = 0.0
        if c_comp is not None and _ok(ok_fn, c_comp, start_site=first_closed_site, edit_layers=closed_layers):
            out = c_comp
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif _ok(ok_fn, c, start_site=first_closed_site, edit_layers=closed_layers):
            out = c
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif has_bgdn_closed:
            # Fallback for bGDN closed OV units whose v/v_conv acts as output_norm ballast:
            # zero ONLY gate (`ov[h, u, 0]`) and write (`ov[h, u, 2]`), preserving `v`/`v_conv`!
            c_bal = out.copy(layers=edit_ls, copy_io=False)
            for l, closed_in_l in closed_ov_by_l.items():
                ly_b = c_bal.layers[l]
                for h, u in closed_in_l:
                    if ly_b.mixer == "bgdn":
                        ly_b.ov[h, u, 0] = 0.0
                        ly_b.ov[h, u, 2] = 0.0
                    else:
                        _zero_ov_unit(ly_b, h, u)
                for h in range(ly_b.heads):
                    if not _head_alive(ly_b, h):
                        _zero_head(ly_b, h)
            for l, cm in closed_m_by_l.items():
                c_bal.layers[l].mlp[cm] = 0.0
            if _ok(ok_fn, c_bal, start_site=first_closed_site, edit_layers=closed_layers):
                out = c_bal
                _accept(ok_fn, out, start_site=first_closed_site)
                run = _get_run(ok_fn, out, x)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only), batched per layer
    prep_step2 = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        ly = out.layers[l]
        if not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        pl = prep_step2.layers[l] if prep_step2 is not None else None
        live_hs = [h for h in range(H) if _head_alive(ly, h)]
        if not live_hs:
            continue

        drop_k_by_h: dict[int, set[int]] = {}
        drop_q_by_h: dict[int, set[int]] = {}
        if ly.mixer == "btga":
            live_k_pairs = [(h, u) for h in live_hs for u in range(D) if ly.k[h, u].any()]
            if live_k_pairs:
                k_pre_all = None
                if pl is not None and pl.mixer_alive and not pl.all_uniform and pl.W_k_sub is not None:
                    h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                    u_to_ki = {uu: ki for ki, uu in enumerate(pl.live_k_cols)}
                    if all(h in h_to_hi and u in u_to_ki for h, u in live_k_pairs):
                        Kl = len(pl.live_k_cols)
                        k_pre_sub = nr_a @ pl.W_k_sub.T
                        kmax_sub = _np32(k_pre_sub.amax(dim=(0, 1))).reshape(len(pl.live_heads), Kl)
                        ks_sub = F.silu(k_pre_sub)
                        k_rms_sub = _np32(ks_sub.pow(2).mean(dim=(0, 1)).sqrt()).reshape(len(pl.live_heads), Kl)
                        if ks_sub.shape[1] > 1:
                            k_std_sub = _np32(ks_sub.std(dim=1).pow(2).mean(dim=0).sqrt()).reshape(len(pl.live_heads), Kl)
                        else:
                            k_std_sub = np.zeros_like(k_rms_sub)
                        for h, u in live_k_pairs:
                            hi_k, ki_k = h_to_hi[h], u_to_ki[u]
                            if float(kmax_sub[hi_k, ki_k]) < -6.0 or (
                                float(k_rms_sub[hi_k, ki_k]) > 1e-8
                                and float(k_std_sub[hi_k, ki_k]) < 0.02 * float(k_rms_sub[hi_k, ki_k])
                            ):
                                drop_k_by_h.setdefault(h, set()).add(u)
                        k_pre_all = k_pre_sub
                if k_pre_all is None:
                    Wk = _to_like(np.stack([ly.k[h, u] for h, u in live_k_pairs], axis=0), nr_a)
                    k_pre_all = nr_a @ Wk.T
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    ks_all = F.silu(k_pre_all)
                    k_rms_all = _np32(ks_all.pow(2).mean(dim=(0, 1)).sqrt())
                    if ks_all.shape[1] > 1:
                        k_seq_std_all = _np32(ks_all.std(dim=1).pow(2).mean(dim=0).sqrt())
                    else:
                        k_seq_std_all = np.zeros(len(live_k_pairs))
                    for idx, (h, u) in enumerate(live_k_pairs):
                        if float(kmax[idx]) < -6.0 or (
                            float(k_rms_all[idx]) > 1e-8 and float(k_seq_std_all[idx]) < 0.02 * float(k_rms_all[idx])
                        ):
                            drop_k_by_h.setdefault(h, set()).add(u)

            live_q_pairs = [(h, u) for h in live_hs for u in range(D) if ly.q[h, u].any()]
            if live_q_pairs:
                qmax_done = False
                if pl is not None and pl.mixer_alive and not pl.all_uniform and pl.W_q_sub is not None:
                    h_to_hi = {hh: hi for hi, hh in enumerate(pl.live_heads)}
                    u_to_qi = {uu: qi for qi, uu in enumerate(pl.live_q_cols)}
                    if all(h in h_to_hi and u in u_to_qi for h, u in live_q_pairs):
                        Ql = len(pl.live_q_cols)
                        qmax_sub = _np32((nr_a[:, at] @ pl.W_q_sub.T).amax(dim=(0, 1))).reshape(len(pl.live_heads), Ql)
                        for h, u in live_q_pairs:
                            if float(qmax_sub[h_to_hi[h], u_to_qi[u]]) < -6.0:
                                drop_q_by_h.setdefault(h, set()).add(u)
                        qmax_done = True
                if not qmax_done:
                    Wq = _to_like(np.stack([ly.q[h, u] for h, u in live_q_pairs], axis=0), nr_a)
                    qmax = _np32((nr_a[:, at] @ Wq.T).amax(dim=(0, 1)))
                    for idx, (h, u) in enumerate(live_q_pairs):
                        if float(qmax[idx]) < -6.0:
                            drop_q_by_h.setdefault(h, set()).add(u)
        else:  # bgdn: 1 batched GPU pass per layer reusing pl.W_all_sub / pl.qkv_conv_sub!
            if pl is not None and pl.mixer_alive and pl.W_all_sub is not None and pl.qkv_conv_sub is not None:
                lh_g = list(pl.live_heads)
                Hl_g = len(lh_g)
                HlD_g = Hl_g * D
                qk_lin = nr_a @ pl.W_all_sub[: 2 * HlD_g].T
                qk_pre = _causal_depthwise_conv(qk_lin, pl.qkv_conv_sub[: 2 * HlD_g])
            else:
                lh_g = live_hs
                Hl_g = len(lh_g)
                HlD_g = Hl_g * D
                W_qk = _to_like(
                    np.concatenate([ly.q[lh_g].reshape(HlD_g, d), ly.k[lh_g].reshape(HlD_g, d)], axis=0), nr_a
                )
                qk_conv = _to_like(
                    np.concatenate(
                        [ly.q_conv[lh_g].reshape(HlD_g, out.conv_size), ly.k_conv[lh_g].reshape(HlD_g, out.conv_size)],
                        axis=0,
                    ),
                    nr_a,
                )
                qk_pre = _causal_depthwise_conv(nr_a @ W_qk.T, qk_conv)
            q_pre_l, k_pre_l = qk_pre.split(HlD_g, dim=-1)
            qmax_l = _np32(q_pre_l[:, at].amax(dim=(0, 1))).reshape(Hl_g, D)
            kmax_l = _np32(k_pre_l.amax(dim=(0, 1))).reshape(Hl_g, D)
            for hi_g, h in enumerate(lh_g):
                for u in range(D):
                    if ly.k[h, u].any() and float(kmax_l[hi_g, u]) < -6.0:
                        drop_k_by_h.setdefault(h, set()).add(u)
                    if ly.q[h, u].any() and float(qmax_l[hi_g, u]) < -6.0:
                        drop_q_by_h.setdefault(h, set()).add(u)

        for h in live_hs:
            drop_k = drop_k_by_h.get(h)
            if drop_k:
                alive_k = [u for u in range(D) if ly.k[h, u].any()]
                keep_k = [u for u in alive_k if u not in drop_k]
                comps = (True, False) if ly.mixer == "btga" else (False,)
                for comp in comps:
                    cand = _prune_k_head(out, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                    if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                        out = cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        break
            drop_q = drop_q_by_h.get(h)
            if drop_q:
                alive_q = [u for u in range(D) if ly.q[h, u].any()]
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
            if layer_set is not None and l not in layer_set:
                continue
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
            if (layer_set is not None and l not in layer_set) or M == 0 or not ly.mlp.any():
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
            if (layer_set is not None and l not in layer_set) or ly.mixer != "btga":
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
                if ly.q[h, u].any()
                and not (int(np.count_nonzero(ly.q[h, u])) == 1 and ly.q[h, u, one_slot] != 0.0)
            ]
            if not cand_q:
                continue
            Wq = _to_like(np.stack([ly.q[h, u] for h, u in cand_q], axis=0), nr_a)
            qp = (nr_a[:, at] @ Wq.T).reshape(-1, len(cand_q))
            mu_all = _np32(qp.mean(dim=0))
            sd_all = _np32(qp.std(dim=0))
            for idx, (h, u) in enumerate(cand_q):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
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
            elif len(ls) > 1 or len(q_snaps) > 1:
                by_lh_q: dict[tuple[int, int], list[tuple[int, float]]] = {}
                for l, h, u, val in q_snaps:
                    by_lh_q.setdefault((l, h), []).append((u, val))
                for (l, h), items in by_lh_q.items():
                    c2 = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c2.layers[l].q[h, u] = 0.0
                        c2.layers[l].q[h, u, one_slot] = np.float32(val)
                    if _ok(ok_fn, c2, start_site=f"L{l} attn", edit_layer=l):
                        out = c2
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        # 5b. Constant-v (bTGA) and constant-up (MLP) reads -> 1-term `one_slot`, plus bTGA `gamma ≈ 1` snap
        v_snaps: list[tuple[int, int, int, float]] = []
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or ly.mixer != "btga" or not _mixer_alive(ly):
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            nr_one = float(nr_a[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_v = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
            ]
            if not cand_v:
                continue
            Wv = _to_like(np.stack([ly.ov[h, u, 1] for h, u in cand_v], axis=0), nr_a)
            vp = (nr_a @ Wv.T).reshape(-1, len(cand_v))
            mu_all = _np32(vp.mean(dim=0))
            sd_all = _np32(vp.std(dim=0))
            for idx, (h, u) in enumerate(cand_v):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                    v_snaps.append((l, h, u, mu / nr_one))
        if v_snaps:
            ls_v = {l for l, _, _, _ in v_snaps}
            min_lv = min(ls_v)
            c = out.copy(layers=ls_v, copy_io=False)
            for l, h, u, val in v_snaps:
                c.layers[l].ov[h, u, 1] = 0.0
                c.layers[l].ov[h, u, 1, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_lv} attn", edit_layers={l: "attn" for l in ls_v}):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_lv} attn")
            elif len(ls_v) > 1 or len(v_snaps) > 1:
                by_lh_v: dict[tuple[int, int], list[tuple[int, float]]] = {}
                for l, h, u, val in v_snaps:
                    by_lh_v.setdefault((l, h), []).append((u, val))
                for (l, h), items in by_lh_v.items():
                    c2 = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c2.layers[l].ov[h, u, 1] = 0.0
                        c2.layers[l].ov[h, u, 1, one_slot] = np.float32(val)
                    if _ok(ok_fn, c2, start_site=f"L{l} attn", edit_layer=l):
                        out = c2
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        up_snaps: dict[int, list[tuple[int, float]]] = {}
        if M > 0:
            for l, ly in enumerate(out.layers):
                if (layer_set is not None and l not in layer_set) or not ly.mlp[:, 2].any():
                    continue
                nr_m = _norm_resid(run, f"L{l} mlp")
                nr_one = float(nr_m[..., one_slot].mean().item())
                if abs(nr_one) < 0.05:
                    continue
                cand_u = [
                    u for u in range(M)
                    if ly.mlp[u, 2].any() and int(np.count_nonzero(ly.mlp[u, 1])) > 1
                ]
                if not cand_u:
                    continue
                Wu_m = _to_like(ly.mlp[cand_u, 1], nr_m)
                up_p = (nr_m @ Wu_m.T).reshape(-1, len(cand_u))
                mu_all = _np32(up_p.mean(dim=0))
                sd_all = _np32(up_p.std(dim=0))
                for idx, u in enumerate(cand_u):
                    mu, sd = float(mu_all[idx]), float(sd_all[idx])
                    if abs(mu) > 0.1 and sd < 0.03 * abs(mu):
                        up_snaps.setdefault(l, []).append((u, mu / nr_one))
            if up_snaps:
                min_lu = min(up_snaps)
                c = out.copy(layers=set(up_snaps), copy_io=False)
                for l, items in up_snaps.items():
                    for u, val in items:
                        c.layers[l].mlp[u, 1] = 0.0
                        c.layers[l].mlp[u, 1, one_slot] = np.float32(val)
                if _ok(ok_fn, c, start_site=f"L{min_lu} mlp", edit_layers={l: "mlp" for l in up_snaps}):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{min_lu} mlp")
                elif len(up_snaps) > 1:
                    for l, items in up_snaps.items():
                        c2 = out.copy(layers={l}, copy_io=False)
                        for u, val in items:
                            c2.layers[l].mlp[u, 1] = 0.0
                            c2.layers[l].mlp[u, 1, one_slot] = np.float32(val)
                        if _ok(ok_fn, c2, start_site=f"L{l} mlp", edit_layer=l):
                            out = c2
                            _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)

    # 5c. Snap bTGA `gamma ≈ 1.0` -> exact `1.0` and normalize bGDN `B_h` global scale & diagonal `≈ 1.0`
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or not _mixer_alive(ly):
            continue
        if ly.mixer == "btga":
            q_live = ly.q.any(axis=-1)
            snap_g = q_live & (ly.gamma != 1.0) & (np.abs(ly.gamma - 1.0) < 0.15)
            if snap_g.any():
                c = out.copy(layers={l}, copy_io=False)
                c.layers[l].gamma[snap_g] = np.float32(1.0)
                if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
        else:  # bgdn: positive global-scale normalization + near-1 diagonal row snap (gated by ok_fn)
            H_b, D_b = ly.heads, ly.head_dim
            eye_Db = np.eye(D_b, dtype=np.float32)
            c = out.copy(layers={l}, copy_io=False)
            c_ly = c.layers[l]
            scaled_hs: list[int] = []
            for h in range(H_b):
                if not _head_alive(c_ly, h):
                    continue
                q_live_h = c_ly.q[h].any(axis=-1)
                if not q_live_h.any():
                    continue
                q_idx = np.flatnonzero(q_live_h)
                b_live = c_ly.B[h, q_idx].astype(np.float64)
                diag_vals = np.array([b_live[ii, qi] for ii, qi in enumerate(q_idx)], dtype=np.float64)
                if np.abs(diag_vals).max() > 1e-8:
                    c_dom = float(diag_vals[int(np.argmax(np.abs(diag_vals)))])
                else:
                    c_dom = float(b_live.reshape(-1)[int(np.argmax(np.abs(b_live)))])
                changed_h = False
                if abs(c_dom) > 1e-8 and abs(abs(c_dom) - 1.0) > 1e-4:
                    b_norm = (b_live / abs(c_dom)).astype(np.float32)
                    e_rows = eye_Db[q_idx]
                    is_one_e = (np.count_nonzero(b_norm, axis=-1) == 1) & np.all(
                        np.isclose(b_norm, e_rows, atol=1e-6), axis=-1
                    )
                    if is_one_e.any():
                        b_norm[is_one_e] = e_rows[is_one_e]
                    c_ly.B[h, q_idx] = b_norm
                    changed_h = True
                # Also snap single-nonzero diagonal rows with |B[h, i, i] - 1.0| < 0.15 to exact e_i
                for qi in q_idx.tolist():
                    row = c_ly.B[h, qi]
                    if int(np.count_nonzero(row)) == 1 and row[qi] != 0.0 and abs(float(row[qi]) - 1.0) < 0.15 and float(row[qi]) != 1.0:
                        c_ly.B[h, qi] = eye_Db[qi]
                        changed_h = True
                if changed_h:
                    scaled_hs.append(h)
            if scaled_hs:
                if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                elif len(scaled_hs) > 1:
                    scaled_items = sorted(
                        scaled_hs,
                        key=lambda h_i: float(np.linalg.norm(c.layers[l].B[h_i] - out.layers[l].B[h_i])),
                    )
                    _probe1_bisect_layer(
                        l,
                        f"L{l} attn",
                        scaled_items,
                        lambda c_ly_x, h_i: c_ly_x.B[h_i].__setitem__(slice(None), c.layers[l].B[h_i]),
                    )

    # 6. bGDN control & depthwise conv snapping
    if any(ly.mixer == "bgdn" and (layer_set is None or l in layer_set) for l, ly in enumerate(out.layers)):
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn":
                continue
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            nr_a = _norm_resid(run, site_a)
            nr_one = float(nr_a[..., one_slot].mean().item()) if one_slot is not None else 0.0
            alpha_l = run.layers[l]["alpha"]
            beta_l = run.layers[l]["beta"]
            # Vectorized per-layer std/mean (1 host transfer instead of 2*H .item() syncs!)
            a_std_h = _np32(alpha_l.float().std(dim=(0, 1)))
            b_std_h = _np32(beta_l.float().std(dim=(0, 1)))
            b_mu_h = _np32(beta_l.float().mean(dim=(0, 1)))

            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                # 6a. Constant alpha -> fold mean(raw_a) into dt_bias and zero a_read
                if ly.a_read[h].any() and float(a_std_h[h]) < 0.01:
                    raw_a_mu = float((nr_a @ _to_like(ly.a_read[h], nr_a)).mean().item())
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].a_read[h] = 0.0
                    c.layers[l].dt_bias[h] = np.float32(float(c.layers[l].dt_bias[h]) + raw_a_mu)
                    _fold_bgdn_const_alpha(c.layers[l], h)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

                # 6b. Constant beta -> 0 (exact beta = 1) or 1-term one_slot
                if ly.b_read[h].any() and float(b_std_h[h]) < 0.01:
                    b_mu = float(b_mu_h[h])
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
                        # Probe-1 + bisection over heads ordered by smallest non-dominant conv energy ratio
                        head_conv_items: list[tuple[float, int]] = []
                        for h_s in range(H):
                            if not _head_alive(ly, h_s):
                                continue
                            max_r = -1.0
                            for attr_c in ("q_conv", "k_conv", "v_conv"):
                                src_a = getattr(ly, attr_c)[h_s]
                                dst_a = getattr(c.layers[l], attr_c)[h_s]
                                if not np.array_equal(src_a, dst_a):
                                    diff_n = float(np.linalg.norm((src_a - dst_a).astype(np.float64)))
                                    src_n = float(np.linalg.norm(src_a.astype(np.float64))) + EPS
                                    max_r = max(max_r, diff_n / src_n)
                            if max_r >= 0.0:
                                head_conv_items.append((max_r, h_s))
                        if len(head_conv_items) > 1:
                            head_conv_items.sort(key=lambda it: it[0])

                            def _apply_h_conv(c_ly_x: Layer, it: tuple[float, int]) -> None:
                                h_s_i = it[1]
                                c_ly_x.q_conv[h_s_i] = c.layers[l].q_conv[h_s_i]
                                c_ly_x.k_conv[h_s_i] = c.layers[l].k_conv[h_s_i]
                                c_ly_x.v_conv[h_s_i] = c.layers[l].v_conv[h_s_i]

                            _probe1_bisect_layer(l, site_a, head_conv_items, _apply_h_conv)
                            ly = out.layers[l]

            # 6d. Constant pre-conv Q / K / V reads -> 1-term one_slot & constant-input conv collapse
            if one_slot is not None and abs(nr_one) >= 0.05:
                for label_r in ("q", "k", "v"):
                    if label_r == "v":
                        cand_u = [
                            (h, u)
                            for h in range(H) if _head_alive(ly, h)
                            for u in range(D)
                            if ly.ov[h, u, 2].any() and int(np.count_nonzero(ly.ov[h, u, 1])) > 1
                        ]
                        get_vec = lambda ly_x, h_i, u_i: ly_x.ov[h_i, u_i, 1]
                    else:
                        arr = getattr(ly, label_r)
                        cand_u = [
                            (h, u)
                            for h in range(H) if _head_alive(ly, h)
                            for u in range(D)
                            if int(np.count_nonzero(arr[h, u])) > 1
                        ]
                        get_vec = lambda ly_x, h_i, u_i, a=label_r: getattr(ly_x, a)[h_i, u_i]
                    if not cand_u:
                        continue
                    W_u = _to_like(np.stack([get_vec(ly, h, u) for h, u in cand_u], axis=0), nr_a)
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
                        for h, u, val in snaps_u:
                            vec = get_vec(c.layers[l], h, u)
                            vec[:] = 0.0
                            vec[one_slot] = np.float32(val)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]

                # Collapse multi-tap conv on Q/K/V channels reading ONLY `one_slot` to lag-0 sum
                # (batched per layer first, per-channel fallback; rejected automatically if ramp matters!)
                if out.conv_size > 1:
                    cc_items: list[tuple[float, str, int, int, float]] = []
                    for c_attr, r_is_one in (
                        ("q_conv", lambda h_i, u_i: int(np.count_nonzero(ly.q[h_i, u_i])) == 1 and ly.q[h_i, u_i, one_slot] != 0.0),
                        ("k_conv", lambda h_i, u_i: int(np.count_nonzero(ly.k[h_i, u_i])) == 1 and ly.k[h_i, u_i, one_slot] != 0.0),
                        ("v_conv", lambda h_i, u_i: int(np.count_nonzero(ly.ov[h_i, u_i, 1])) == 1 and ly.ov[h_i, u_i, 1, one_slot] != 0.0),
                    ):
                        c_arr = getattr(ly, c_attr)
                        for h in range(H):
                            if not _head_alive(ly, h):
                                continue
                            for u in range(D):
                                if r_is_one(h, u) and int(np.count_nonzero(c_arr[h, u])) > 1:
                                    row = c_arr[h, u].astype(np.float64)
                                    older_frac = float(np.linalg.norm(row[:-1]) / (np.linalg.norm(row) + EPS))
                                    cc_items.append((older_frac, c_attr, h, u, float(row.sum())))
                    if cc_items:
                        cc_items.sort(key=lambda it: it[0])
                        cand_all = out.copy(layers={l}, copy_io=False)
                        for _, c_attr, h, u, c_sum in cc_items:
                            getattr(cand_all.layers[l], c_attr)[h, u] = 0.0
                            getattr(cand_all.layers[l], c_attr)[h, u, -1] = np.float32(c_sum)
                        if _ok(ok_fn, cand_all, start_site=site_a, edit_layer=l):
                            out = cand_all
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                        elif len(cc_items) > 1:
                            def _apply_cc(c_ly_x: Layer, it: tuple[float, str, int, int, float]) -> None:
                                _, c_attr_i, h_i, u_i, c_sum_i = it
                                getattr(c_ly_x, c_attr_i)[h_i, u_i] = 0.0
                                getattr(c_ly_x, c_attr_i)[h_i, u_i, -1] = np.float32(c_sum_i)

                            _probe1_bisect_layer(l, site_a, cc_items, _apply_cc)
                            ly = out.layers[l]

    # 7. Vectorized Collinear SwiGLU snapping (`gate ≈ c * up` -> single shared read direction)
    if M > 0:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or not ly.mlp[:, 2].any():
                continue
            site_m = f"L{l} mlp"
            nr_m = _norm_resid(run, site_m)
            live_m = np.flatnonzero(ly.mlp[:, 2].any(axis=-1))
            if len(live_m) == 0:
                continue
            wg_np = ly.mlp[live_m, 0].astype(np.float64)
            wu_np = ly.mlp[live_m, 1].astype(np.float64)
            ng_np = np.linalg.norm(wg_np, axis=-1)
            nu_np = np.linalg.norm(wu_np, axis=-1)
            valid_w = (ng_np >= 1e-8) & (nu_np >= 1e-8)
            cos_w = np.zeros(len(live_m), dtype=np.float64)
            if valid_w.any():
                cos_w[valid_w] = np.abs(np.sum(wg_np[valid_w] * wu_np[valid_w], axis=-1)) / (
                    ng_np[valid_w] * nu_np[valid_w]
                )
            check_mask = valid_w & (cos_w < 0.9999)
            if not check_mask.any():
                continue
            check_idx = np.flatnonzero(check_mask)
            check_u = live_m[check_idx]
            Wg = _to_like(ly.mlp[check_u, 0], nr_m)
            Wu = _to_like(ly.mlp[check_u, 1], nr_m)
            ga = (nr_m @ Wg.T).reshape(-1, len(check_u)).float()
            ua = (nr_m @ Wu.T).reshape(-1, len(check_u)).float()
            # Single batched GPU reduction -> 1 host transfer (zero per-unit .item() syncs!)
            denom_t = (ga * ga).sum(dim=0)
            un2_t = (ua * ua).sum(dim=0)
            dot_t = (ga * ua).sum(dim=0)
            alpha_t = dot_t / denom_t.clamp_min(1e-12)
            err_t = (ua - ga * alpha_t.unsqueeze(0)).square().sum(dim=0) / un2_t.clamp_min(1e-12)
            denom_np, un2_np, alpha_np, err_np = (
                _np64(denom_t), _np64(un2_t), _np64(alpha_t), _np64(err_t)
            )
            snaps_col: list[tuple[float, int, np.ndarray, np.ndarray]] = []
            for j, ci in enumerate(check_idx.tolist()):
                if denom_np[j] < 1e-10 or un2_np[j] < 1e-10:
                    continue
                if err_np[j] <= 0.03 or cos_w[ci] >= 0.985:
                    u_i = int(live_m[ci])
                    alpha_v = float(alpha_np[j])
                    sgn = 1.0 if alpha_v >= 0.0 else -1.0
                    new_wu = (sgn * wg_np[ci] / ng_np[ci]).astype(np.float32)
                    scale_d = abs(alpha_v) * ng_np[ci]
                    new_wd = (ly.mlp[u_i, 2].astype(np.float64) * scale_d).astype(np.float32)
                    snaps_col.append((float(err_np[j]), u_i, new_wu, new_wd))
            if snaps_col:
                snaps_col.sort(key=lambda it: it[0])  # cleanest collinear matches first
                c = out.copy(layers={l}, copy_io=False)
                for _, u_i, new_wu, new_wd in snaps_col:
                    c.layers[l].mlp[u_i, 1] = new_wu
                    c.layers[l].mlp[u_i, 2] = new_wd
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                elif len(snaps_col) > 1:
                    # Bisect cleanest prefix when full layer batch exceeds tolerance
                    lo_s, hi_s, best_s = 1, len(snaps_col) - 1, None
                    while lo_s <= hi_s:
                        mid_s = (lo_s + hi_s) // 2
                        c2 = out.copy(layers={l}, copy_io=False)
                        for _, u_i, new_wu, new_wd in snaps_col[:mid_s]:
                            c2.layers[l].mlp[u_i, 1] = new_wu
                            c2.layers[l].mlp[u_i, 2] = new_wd
                        if _ok(ok_fn, c2, start_site=site_m, edit_layer=l):
                            best_s = c2
                            lo_s = mid_s + 1
                        else:
                            hi_s = mid_s - 1
                    if best_s is not None:
                        out = best_s
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return _finalize_stage_gauge(lst, out, init_out)


# --- Stage 3b: kurtosis-guarded SVD realignment of constant-open OV & MLP subsets ----------------

def _stage_realign_subsets(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    allow_same_rank: bool = True,
    layer_set: set[int] | None = None,
) -> Listing:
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
        if (layer_set is not None and l not in layer_set) or ly.mixer != "btga":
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
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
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
                # Orient SVD modes so `mean(nr_a @ Vt[r_i]) >= 0` (avoids 50% SiLU sign-crush!)
                # and compute empirical RMSNorm_D energy compensation across head h!
                nr_mu = _np64(nr_a.reshape(-1, d).float().mean(dim=0))
                U_o = U.copy()
                Vt_o = Vt.copy()
                for r_i in range(max_r):
                    if float(np.dot(Vt_o[r_i], nr_mu)) < 0.0:
                        Vt_o[r_i] = -Vt_o[r_i]
                        U_o[:, r_i] = -U_o[:, r_i]
                o_h_all = o_l[:, :, h].float()
                e_open_before = float(o_h_all[..., open_ov].square().sum(dim=-1).mean().item())
                other_ov = [u for u in range(D) if u not in open_ov and (ly.ov[h, u].any() or ly.v_conv[h, u].any())]
                e_other = float(o_h_all[..., other_ov].square().sum(dim=-1).mean().item()) if other_ov else 0.0
                e_tot_before = e_open_before + e_other + EPS
                lo, hi, best_cand = 1, max_r, None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    # Approximate retained open-subset energy by singular value share
                    s_frac = float(np.square(S[:mid]).sum() / (np.square(S).sum() + 1e-12))
                    rms_ratio = math.sqrt((e_other + e_open_before * s_frac + EPS) / e_tot_before)
                    found_mid = None
                    for r_scale in ((rms_ratio, 1.0) if abs(rms_ratio - 1.0) > 1e-3 else (1.0,)):
                        c = out.copy(layers={l}, copy_io=False)
                        c_ly = c.layers[l]
                        for u in open_ov:
                            c_ly.ov[h, u] = 0.0
                            c_ly.v_conv[h, u] = 0.0
                        if r_scale != 1.0 and other_ov:
                            c_ly.ov[h, other_ov, 2] = (
                                c_ly.ov[h, other_ov, 2].astype(np.float64) * r_scale
                            ).astype(np.float32)
                        for r_i in range(mid):
                            dst = open_ov[r_i]
                            c_ly.ov[h, dst, 0] = gv
                            c_ly.ov[h, dst, 1] = Vt_o[r_i].astype(np.float32)
                            c_ly.v_conv[h, dst, lag] = np.float32(tap_scale)
                            c_ly.ov[h, dst, 2] = (U_o[:, r_i] * (S[r_i] * r_scale / (g_eff * tap_scale))).astype(np.float32)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            found_mid = c
                            break
                    if found_mid is not None:
                        best_cand = found_mid
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not None:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if (layer_set is not None and l not in layer_set) or not ly.mlp.any():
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

    return _finalize_stage_gauge(lst, out, init_out)


# --- Stage 3c: generalized twin-head merging on bTGA layers --------------------------------------

def _stage_merge_heads(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    tv_tol: float = 0.06,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A`.
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open`.
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    init_out = out = lst
    has_btga = any(ly.mixer == "btga" for ly in out.layers)
    has_bgdn = any(ly.mixer == "bgdn" for ly in out.layers)
    if not has_btga and not has_bgdn:
        return out
    run = _get_run(ok_fn, out, x)
    L, d = out.n_layers, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts_dev(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = _to_like(ly_c.ov[h, units, 0], nr_a)
        Wv = _to_like(ly_c.ov[h, units, 1], nr_a)
        g_t = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units))
        o_t = torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units))
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_t, o_t, vs, ws

    for l in range(L):
        if (layer_set is not None and l not in layer_set) or out.layers[l].mixer != "btga":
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
        if len(alive) >= 2:
            ly_cur = out.layers[l]
            pair_hs: list[tuple[int, int]] = []
            tv_tensors: list[torch.Tensor] = []
            for idx, ha in enumerate(alive):
                for hb in alive[idx + 1 :]:
                    pair_hs.append((ha, hb))
                    tv_tensors.append(0.5 * (A_l[:, ha] - A_l[:, hb]).abs().sum(-1).mean())
            tv_vals = torch.stack(tv_tensors).cpu().tolist()
            for (ha, hb), tv in zip(pair_hs, tv_vals):
                if tv < tv_tol:
                    # Target head `h1` = fewer (Q + K) units (prefer keeping uniform/lighter QK head!),
                    # tie-breaking by more OV units.
                    qk_a = int(ly_cur.q[ha].any(axis=-1).sum() + ly_cur.k[ha].any(axis=-1).sum())
                    qk_b = int(ly_cur.q[hb].any(axis=-1).sum() + ly_cur.k[hb].any(axis=-1).sum())
                    ov_a = int(ly_cur.ov[ha, :, 2].any(axis=-1).sum())
                    ov_b = int(ly_cur.ov[hb, :, 2].any(axis=-1).sum())
                    if (qk_b, -ov_b) < (qk_a, -ov_a):
                        pairs.append((float(tv), hb, ha))
                    else:
                        pairs.append((float(tv), ha, hb))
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

            # 1. Cross-head overlap folding (A) — vectorized rectangular GPU Gram scorer
            g1_t, o1_t, v1, w1 = _head_ov_acts_dev(out, run, l, h1, a1)
            g2_t, o2_t, v2, w2 = _head_ov_acts_dev(out, run, l, h2, a2)
            ov_pairs = _find_cross_head_bilinear_merges(
                g1_t, o1_t, v1, w1, a1,
                g2_t, o2_t, v2, w2, a2,
                max_err=0.35,
            )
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
                gb_t, ob_t, _, wb = _head_ov_acts_dev(out, run, l, h1, B_u)
                gc_t, oc_t, _, wc = _head_ov_acts_dev(out, run, l, h2, C_u)
                wb_t = torch.as_tensor(np.ascontiguousarray(wb), dtype=torch.float32, device=gb_t.device)
                wc_t = torch.as_tensor(np.ascontiguousarray(wc), dtype=torch.float32, device=gc_t.device)
                YB_t = (gb_t.float() * ob_t.float()) @ wb_t
                YC_t = (gc_t.float() * oc_t.float()) @ wc_t
                yb_sq = float((YB_t * YB_t).sum().item())
                yc_sq = float((YC_t * YC_t).sum().item())
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float((YC_t * YB_t).sum().item() / yb_sq)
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
                    if b_open:
                        gbo_t, obo_t, vbo, wbo = _head_ov_acts_dev(out, run, l, h1, b_open)
                    else:
                        gbo_t = obo_t = None
                        vbo = np.zeros((0, d))
                        wbo = np.zeros((0, d))
                    gco_t, oco_t, vco, wco = _head_ov_acts_dev(out, run, l, h2, c_open)
                    o_comb = torch.cat([obo_t, oco_t], dim=1) if obo_t is not None else oco_t
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * _np64(gco_t.float().mean(0))[:, None]).T @ vco
                        if gbo_t is not None:
                            M_comb = M_comb + (wbo * _np64(gbo_t.float().mean(0))[:, None]).T @ vbo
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

    # bGDN head merging: (1) vectorized [D, D] Gram-algebra behavioral write folding (both directions,
    # zero [N, d] VRAM, 1 CPU transfer per layer!), (2) compatible alpha/beta twin/packed head merging
    # using vectorized [H, H] da/db and true pre-RMSNorm `out_raw_e2` / `out_raw`!
    if has_bgdn:
        run = _get_run(ok_fn, out, x)
    for l, ly in enumerate(out.layers):
        if (layer_set is not None and l not in layer_set) or ly.mixer != "bgdn" or not _mixer_alive(ly):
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
        out_raw_e2_l = run.layers[l].get("out_raw_e2")
        out_raw_l = run.layers[l].get("out_raw")
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

        # ONE [H*D, H*D] Gram GEMM + [H, H] da/db + pre-norm energies ONCE per layer!
        dev_m = ov_l.device
        ov_flat = ov_l.reshape(-1, H * D).float()
        G_ov = ov_flat.T @ ov_flat  # [H*D, H*D]
        ov_u_map: dict[int, list[int]] = {}
        Wo_h_map: dict[int, torch.Tensor] = {}
        WW_h_map: dict[int, torch.Tensor] = {}
        w_ss_t_list: list[tuple[int, torch.Tensor]] = []
        oraw_e2: dict[int, torch.Tensor] = {}
        for h_i in alive_h:
            ov_u = [u for u in range(D) if ly.ov[h_i, u, 2].any()]
            if not ov_u:
                continue
            ov_u_map[h_i] = ov_u
            idx_h = [h_i * D + u for u in ov_u]
            Wo_t = torch.as_tensor(ly.ov[h_i, ov_u, 2], dtype=torch.float32, device=dev_m)
            WW_t = Wo_t @ Wo_t.T  # [k_h, k_h]
            G_hh = G_ov[idx_h][:, idx_h]
            Wo_h_map[h_i] = Wo_t
            WW_h_map[h_i] = WW_t
            w_ss_t_list.append((h_i, (G_hh * WW_t).sum()))
            if out_raw_e2_l is not None:
                oraw_e2[h_i] = out_raw_e2_l[:, :, h_i].float()
            elif out_raw_l is not None:
                v_u = [u for u in range(D) if ly.ov[h_i, u, 1].any() and ly.v_conv[h_i, u].any()]
                if v_u:
                    oraw_e2[h_i] = out_raw_l[:, :, h_i, v_u].float().square().sum(dim=-1)
        w_ss_map: dict[int, float] = {}
        if w_ss_t_list:
            w_ss_vals = torch.stack([t for _, t in w_ss_t_list]).cpu().tolist()
            w_ss_map = {h_i: float(v) for (h_i, _), v in zip(w_ss_t_list, w_ss_vals)}

        # Precompute exact Case-1 Gram solve errors for ALL directed pairs (src -> dst) on GPU
        # with ONE scalar-stack GPU sync per layer (zero per-pair `.item()` stalls!).
        raw_pairs: list[tuple[int, int, torch.Tensor]] = []
        err_tensors: list[torch.Tensor] = []
        live_list = [h_i for h_i in alive_h if h_i in ov_u_map]
        for dst_h in live_list:
            idx_d = [dst_h * D + u for u in ov_u_map[dst_h]]
            G_dd = G_ov[idx_d][:, idx_d]
            reg_t = 1e-6 * G_dd.diagonal().mean() + 1e-8
            G_reg = G_dd + torch.eye(len(idx_d), dtype=torch.float32, device=dev_m) * reg_t
            other_hs = [s_h for s_h in live_list if s_h != dst_h and w_ss_map[s_h] > 1e-12]
            if not other_hs:
                continue
            src_slices: list[tuple[int, int, int]] = []
            all_s_idx: list[int] = []
            for s_h in other_hs:
                st = len(all_s_idx)
                all_s_idx.extend(s_h * D + u for u in ov_u_map[s_h])
                src_slices.append((s_h, st, len(all_s_idx)))
            G_ds = G_ov[idx_d][:, all_s_idx]  # [k_d, sum k_s]
            try:
                X_all = torch.linalg.solve(G_reg, G_ds)
            except RuntimeError:
                continue
            for s_h, st, en in src_slices:
                X = X_all[:, st:en]
                idx_s = all_s_idx[st:en]
                G_ss = G_ov[idx_s][:, idx_s]
                G_d_s = G_ds[:, st:en]
                # Residual Gram: E = G_ss - G_sd X - X^T G_ds + X^T G_dd X; err = tr(E @ WW_s) / w_ss_s
                E_mat = G_ss - G_d_s.T @ X - X.T @ G_d_s + X.T @ (G_dd @ X)
                raw_pairs.append((dst_h, s_h, X))
                err_tensors.append((E_mat * WW_h_map[s_h]).sum() / w_ss_map[s_h])
        fold_cands: list[tuple[float, int, int, np.ndarray]] = []  # (err_r, dst_h, src_h, C_np)
        if err_tensors:
            err_vals = torch.stack(err_tensors).clamp_(min=0.0).cpu().tolist()
            for (dst_h, s_h, X), err_r in zip(raw_pairs, err_vals):
                if err_r <= 0.15:
                    C_np = _np64(X @ Wo_h_map[s_h])
                    fold_cands.append((float(err_r), dst_h, s_h, C_np))
        fold_cands.sort(key=lambda t: t[0])

        dead_bgdn: set[int] = set()
        layer_merged = False
        for _, dst_h, src_h, C_np in fold_cands:
            if dst_h in dead_bgdn or src_h in dead_bgdn:
                continue
            if not _head_alive(out.layers[l], dst_h) or not _head_alive(out.layers[l], src_h):
                continue
            ov_d = ov_u_map[dst_h]
            cand = out.copy(layers={l}, copy_io=False)
            cand.layers[l].ov[dst_h, ov_d, 2] = (
                cand.layers[l].ov[dst_h, ov_d, 2].astype(np.float64) + C_np
            ).astype(np.float32)
            _zero_head(cand.layers[l], src_h)
            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                out = cand
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                dead_bgdn.add(src_h)
                layer_merged = True

        # Vectorized [H, H] pairwise alpha/beta distance matrices (1 transfer per layer!)
        if alpha_l is not None and beta_l is not None:
            af = alpha_l.float().reshape(-1, H)
            bf = beta_l.float().reshape(-1, H)
            da_mat = _np32((af.unsqueeze(2) - af.unsqueeze(1)).abs().mean(dim=0))
            db_mat = _np32((bf.unsqueeze(2) - bf.unsqueeze(1)).abs().mean(dim=0))
        else:
            da_mat = db_mat = None

        def _norm_ratio(e1_t: torch.Tensor, e2_t: torch.Tensor) -> tuple[float, float]:
            e_tot = e1_t + e2_t + EPS
            m1 = e1_t > 1e-8
            m2 = e2_t > 1e-8
            r1 = float(torch.sqrt(e_tot[m1] / (e1_t[m1] + EPS)).mean().item()) if m1.any() else 1.0
            r2 = float(torch.sqrt(e_tot[m2] / (e2_t[m2] + EPS)).mean().item()) if m2.any() else 1.0
            return r1, r2

        def _act_e2(arr_w, arr_c, h_i: int, cols: list[int], use_at: bool) -> torch.Tensor:
            Wc = _to_like(arr_w[h_i, cols], nr_a)
            cc = _to_like(arr_c[h_i, cols], nr_a)
            pre = _causal_depthwise_conv(nr_a @ Wc.T, cc)
            if use_at:
                pre = pre[:, at]
            return F.silu(pre.float()).square().sum(dim=-1)

        if da_mat is not None and db_mat is not None:
            for i_h, h1 in enumerate(alive_h):
                if h1 in dead_bgdn or not _head_alive(out.layers[l], h1):
                    continue
                for h2 in alive_h[i_h + 1 :]:
                    if h2 in dead_bgdn or not _head_alive(out.layers[l], h2):
                        continue
                    if float(da_mat[h1, h2]) >= 0.08 or float(db_mat[h1, h2]) >= 0.15:
                        continue
                    ly = out.layers[l]
                    q1 = [u for u in range(D) if ly.q[h1, u].any() and ly.q_conv[h1, u].any()]
                    q2 = [u for u in range(D) if ly.q[h2, u].any() and ly.q_conv[h2, u].any()]
                    k1 = [u for u in range(D) if ly.k[h1, u].any() and ly.k_conv[h1, u].any()]
                    k2 = [u for u in range(D) if ly.k[h2, u].any() and ly.k_conv[h2, u].any()]
                    v1 = [u for u in range(D) if ly.ov[h1, u, 1].any() and ly.v_conv[h1, u].any()]
                    v2 = [u for u in range(D) if ly.ov[h2, u, 1].any() and ly.v_conv[h2, u].any()]
                    free_q = [u for u in range(D) if u not in q1]
                    free_k = [u for u in range(D) if u not in k1]
                    free_v = [u for u in range(D) if u not in v1]
                    if len(v2) > len(free_v):
                        continue
                    if h1 in oraw_e2 and h2 in oraw_e2:
                        so1, so2 = _norm_ratio(oraw_e2[h1], oraw_e2[h2])
                    else:
                        so1, so2 = math.sqrt(2.0), math.sqrt(2.0)

                    # Subcase 2a: Twin-head OV packing (share h1's q/k/B; try both +wo2_s and -wo2_s!)
                    merged_h2 = False
                    for wo1_s, wo2_s in ((so1, so2), (so1, -so2), (1.0, 1.0)):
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
                            if h1 in oraw_e2 and h2 in oraw_e2:
                                oraw_e2[h1] = oraw_e2[h1] + oraw_e2[h2]
                            layer_merged = True
                            merged_h2 = True
                            break
                    if merged_h2:
                        continue

                    if len(q2) <= len(free_q) and len(k2) <= len(free_k):
                        # Subcase 2b: General channel packing (Q/K/B/OV into h1's free slots)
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
                                c_ly.B[h1][np.ix_(q1, k1)] = (
                                    c_ly.B[h1][np.ix_(q1, k1)].astype(np.float64) * b1_s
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
                                if h1 in oraw_e2 and h2 in oraw_e2:
                                    oraw_e2[h1] = oraw_e2[h1] + oraw_e2[h2]
                                layer_merged = True
                                break
        if layer_merged and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    return _finalize_stage_gauge(lst, out, init_out)


# --- Stage 3d: activation-space functional unit merging (OV, separate K & Q via B_h, MLP) --------

def _stage_merge_units(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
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

    if layer_set is not None and not layer_set:
        return out
    max_target_l = max(layer_set) if layer_set else (L - 1)

    for l in range(L):
        if layer_set is not None:
            if l > max_target_l:
                break
            if l not in layer_set:
                if ev is not None:
                    r_cur, br_banks_cur, br_partial_cur = _step_skipped_layer_resid(
                        out, ev, l, r_cur, br_banks_cur, br_partial_cur, run_cur, dirty_resid
                    )
                continue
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
            inj_a_3d = ev._inject_at(l, "attn", Tq_n)

            def _eval_attn_write_3d(cand_aw: torch.Tensor) -> tuple[bool, torch.Tensor]:
                aw_eff = cand_aw if inj_a_3d is None else (cand_aw + inj_a_3d)
                if use_br:
                    cand_cp = aw_eff if opens else (br_partial_cur[:, at] + aw_eff)
                    if M == 0 and closes_l:
                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_a, frac=frac)
                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_a, frac=frac)
                return ev.check_from_resid(r_a[:, at] + aw_eff, next_site_a, frac=frac)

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

                # 1. Find bGDN Q merge candidates FIRST so we only pay gdn_wy_precompute when needed!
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

                q_r0 = torch.matmul(l2norm(q_act_all, EPS).transpose(1, 2), _to_like(ly.B[lh], q_act_all)) * inv_sqrt_d
                if pooled_gq:
                    wy_cache_all = gdn_wy_precompute(k_u_all, v_h4_all, decay_all, beta_all, last_only=is_last_only)
                    out_raw_all = gdn_wy_query(q_r0, wy_cache_all, last_only=is_last_only)  # [B, Tq, Hl, D]
                else:
                    wy_cache_all = None
                    out_raw_all, _ = gdn_recurrence(
                        q_r0,
                        k_u_all,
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
                o_all_cur = F.rms_norm(out_raw_all, (D,), None, EPS).to(r_a.dtype)
                attn_write_cur = (sig_g_all * o_all_cur).reshape(B_n, Tq_n, HlD) @ Wo_hd_lh.reshape(HlD, d)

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
                    head_scale = np.ones(Hl, dtype=np.float64)

                    def _try_bgdn_ov_batch(batch):
                        keep_lh = ov_live_lh.copy()
                        Wo_mod = Wo_hd_lh.clone()
                        for _, h_b, c1, c2, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            keep_lh[hi_b, c2] = False
                            Wo_mod[hi_b, c1] = _to_like((w_new * head_scale[hi_b]).astype(np.float32), r_a)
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
                                return (True, aw_comp, res_c, ev._last_metrics, Wo_mod, keep_lh, o_m, ratios_h, dropped_h)
                            if float(np.abs(ratios_h[dropped_h] - 1.0).max()) < 1e-3:
                                return None
                        aw_raw = act_base.reshape(B_n, Tq_n, HlD) @ Wo_mod.reshape(HlD, d)
                        ok_r, res_r = _eval_attn_write_3d(aw_raw)
                        if ok_r:
                            return (False, aw_raw, res_r, ev._last_metrics, Wo_mod, keep_lh, o_m, ratios_h, dropped_h)
                        return None

                    def _commit_bgdn_ov(batch, res_tup):
                        nonlocal out, ly, attn_write_cur, dirty_resid, Wo_hd_lh, ov_live_lh, o_all_cur, o_sq_ch, o_sq_tot
                        comp_flag, aw_n, res_n, met_n, Wo_mod, keep_lh, o_m, ratios_h, dropped_h = res_tup
                        drop_pairs = {(h_b, c2) for _, h_b, _, c2, _ in batch}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh, uu) not in drop_pairs
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, h_b, c1, _, w_new in batch:
                            hi_b = h_to_hi[h_b]
                            base_m.layers[l].ov[h_b, c1, 2] = (w_new * head_scale[hi_b]).astype(np.float32)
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
                        # Recompute o_sq_ch/o_sq_tot and cumulative head_scale so subsequent 1-by-1
                        # commits in the same head match _try_bgdn_ov_batch bit-for-bit!
                        o_sq_ch = _np64(o_all_cur.pow(2).mean(dim=(0, 1)) * (1.0 / D))
                        o_sq_tot = (o_sq_ch * ov_live_lh).sum(axis=-1)
                        if comp_flag and dropped_h.any():
                            head_scale[dropped_h] *= ratios_h[dropped_h]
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
            aw_step_3d = attn_write_cur if inj_a_3d is None else (attn_write_cur + inj_a_3d)
            if use_br:
                cp_after_attn = aw_step_3d if opens else (br_partial_cur[:, at] + aw_step_3d)
                if M == 0:
                    if closes_l:
                        br_banks_cur = [*br_banks_cur, cp_after_attn]
                        br_partial_cur = None
                    else:
                        br_partial_cur = cp_after_attn
                else:
                    br_partial_cur = cp_after_attn
            else:
                r_cur = r_a[:, at] + aw_step_3d

            # 3. MLP unit merging within layer l (GPU-cached rank-2 delta evals, both standard & block-routed!)
            ly = out.layers[l]
            if M > 0:
                site_m = f"L{l} mlp"
                next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
                inj_m_3d = ev._inject_at(l, "mlp", Tq_n)
                if not ly.mlp.any():
                    if use_br:
                        assert br_partial_cur is not None
                        cp_dead = br_partial_cur if inj_m_3d is None else (br_partial_cur + inj_m_3d)
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_dead]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_dead
                    elif inj_m_3d is not None:
                        assert r_cur is not None
                        r_cur = r_cur + inj_m_3d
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
                                mw_eff = cand_mw if inj_m_3d is None else (cand_mw + inj_m_3d)
                                if use_br:
                                    assert br_partial_cur is not None
                                    cand_cp = br_partial_cur + mw_eff
                                    if closes_l:
                                        return ev.check_from_br(([*br_banks_cur, cand_cp], None), next_site_m, frac=frac)
                                    return ev.check_from_br((br_banks_cur, cand_cp), next_site_m, frac=frac)
                                return ev.check_from_resid(r_m + mw_eff, next_site_m, frac=frac)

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

                    mw_step_3d = mlp_write_cur if inj_m_3d is None else (mlp_write_cur + inj_m_3d)
                    if use_br:
                        assert br_partial_cur is not None
                        cp_after_mlp = br_partial_cur + mw_step_3d
                        if closes_l:
                            br_banks_cur = [*br_banks_cur, cp_after_mlp]
                            br_partial_cur = None
                        else:
                            br_partial_cur = cp_after_mlp
                    else:
                        r_cur = r_m + mw_step_3d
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

    # Flush deferred cur_prep invalidation BEFORE Extended Stage 3d so `_get_run` and `_ok`
    # see the exact post-merge weights from the main loop above (prevents stale cur_prep!).
    if ev is not None and out is not init_out:
        ev.cur_prep = None

    # Extended Stage 3d passes: (1) bGDN K pair merging (folding B_h columns),
    # (2) cross-head collinear OV merging (both bTGA and bGDN, incl. constant-v OV-as-MLP pairs).
    need_ext_3d = any(
        (layer_set is None or l in layer_set)
        and _mixer_alive(ly)
        and (
            int(ly.ov[:, :, 2].any(axis=-1).sum()) >= 2
            or (ly.mixer == "bgdn" and any(int((ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)).sum()) >= 2 for h in range(ly.heads)))
        )
        for l, ly in enumerate(out.layers)
    )
    if need_ext_3d:
        run = _get_run(ok_fn, out, x)
    for l, ly in (enumerate(out.layers) if need_ext_3d else ()):
        if (layer_set is not None and l not in layer_set) or not _mixer_alive(ly):
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        layer_k_changed = False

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
                for _, j1, j2, ak in k_cands[:16]:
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
                            layer_k_changed = True
                            break

        if layer_k_changed:
            run = _get_run(ok_fn, out, x)

        # (2) Collinear OV merging across ALL live OV units in layer l (within-head & cross-head;
        # works at LM scale by capping tested pairs per layer instead of skipping > 64 units!)
        ly = out.layers[l]
        layer_ov_changed = False
        if "ov" in run.layers[l]:
            ov_all = run.layers[l]["ov"]
            live_units = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u, 2].any()
            ]
            if len(live_units) >= 2:
                flat_idx = [h * D + u for h, u in live_units]
                acts_ov = ov_all[..., flat_idx].reshape(-1, len(live_units))
                ov_cands = _find_linear_pair_merges(acts_ov, list(range(len(live_units))), max_err=0.12)
                touched_u: set[int] = set()
                tested_ov = 0
                for _, idx1, idx2, alpha_ov in ov_cands:
                    if idx1 in touched_u or idx2 in touched_u:
                        continue
                    if tested_ov >= 16:
                        break
                    h1, u1 = live_units[idx1]
                    h2, u2 = live_units[idx2]
                    if not out.layers[l].ov[h1, u1, 2].any() or not out.layers[l].ov[h2, u2, 2].any():
                        continue
                    tested_ov += 1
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
                            if (hh != h2 or uu != u2)
                            and (out.layers[l].ov[hh, uu].any() or out.layers[l].v_conv[hh, uu].any())
                        }
                        if h1 == h2:
                            base_m = out.copy(layers={l}, copy_io=False)
                            base_m.layers[l].ov[h1, u1, 2] = (
                                base_m.layers[l].ov[h1, u1, 2].astype(np.float64)
                                + alpha_ov * base_m.layers[l].ov[h2, u2, 2].astype(np.float64)
                            ).astype(np.float32)
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov)
                        else:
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
                        layer_ov_changed = True
        if layer_ov_changed and l + 1 < L:
            run = _get_run(ok_fn, out, x)

    if ev is not None and out is not init_out:
        ev.cur_prep = None
    return _finalize_stage_gauge(lst, out, init_out)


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


def _simplify_routers(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    failed_cache: dict[tuple[int | None, str, bytes], float] | None = None,
    layer_set: set[int] | None = None,
) -> Listing:
    """Prune and snap Block AttnRes routers across all sublayers and readout:
    1. Dead sublayers -> `(0, 0)` (exact 0-KL; omitted in `.etaoin`).
    2. Batch-probe uniform default `(0, 0)` across all live routers first (`with_router`, 4 KB upload).
    3. Per live router: try uniform `(0, 0)`, else hard single-bank pick (gated on `max(w_mean) > 0.85`),
       else static constant weights (gated on `max_bank_std < 0.15`), else drop bias (`b=0`).
    """
    if lst.routing_block_size <= 0:
        return lst
    out = lst
    L, M = out.n_layers, out.mlp_dim
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    frac_r = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    step_cap_r = ok_fn.max_step_kl if isinstance(ok_fn, _BoundOk) else None

    # Step 0: exact 0-KL cleanup on dead sublayers
    dead_fix = False
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _router_is_nondefault(ly.attn_router) and not _mixer_alive(ly):
            dead_fix = True
        if _router_is_nondefault(ly.mlp_router) and not (M > 0 and ly.mlp[:, 2].any()):
            dead_fix = True
    if dead_fix:
        c = out.copy(layers=layer_set, copy_io=False)
        for l, ly in enumerate(c.layers):
            if layer_set is not None and l not in layer_set:
                continue
            if ly.attn_router is not None and not _mixer_alive(ly):
                ly.attn_router = _zero_router(ly.attn_router)
            if ly.mlp_router is not None and not (M > 0 and ly.mlp[:, 2].any()):
                ly.mlp_router = _zero_router(ly.mlp_router)
        out = c
        _accept(ok_fn, out)

    def _router_key(l_idx: int | None, kind: str, rt: tuple[np.ndarray, np.ndarray]) -> tuple[int | None, str, bytes]:
        return (l_idx, kind, rt[0].tobytes() + rt[1].tobytes())

    def _check_rt(
        cand: Listing,
        updates: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray] | None]],
        site: str,
    ) -> bool:
        if ev is not None:
            return ev.check_routers(cand, updates, start_site=site, frac=frac_r, max_step_kl=step_cap_r)
        el = updates[0][0] if len(updates) == 1 else None
        return _ok(ok_fn, cand, start_site=site, edit_layer=el)

    # Step 1: Batch-probe uniform `(0, 0)` across all live non-default routers in 1 forward!
    live_rts: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray], str]] = []
    for l, ly in enumerate(out.layers):
        if layer_set is not None and l not in layer_set:
            continue
        if _router_is_nondefault(ly.attn_router):
            assert ly.attn_router is not None
            live_rts.append((l, "attn", ly.attn_router, f"L{l} attn"))
        if M > 0 and _router_is_nondefault(ly.mlp_router):
            assert ly.mlp_router is not None
            live_rts.append((l, "mlp", ly.mlp_router, f"L{l} mlp"))
    if layer_set is None and _router_is_nondefault(out.readout_router):
        assert out.readout_router is not None
        live_rts.append((None, "readout", out.readout_router, "output"))

    if len(live_rts) >= 2 and not (
        failed_cache is not None
        and any(failed_cache.get(_router_key(l_i, k_i, rt_i), -1.0) >= frac_r for l_i, k_i, rt_i, _ in live_rts)
    ):
        l_set = {l_i for l_i, _, _, _ in live_rts if l_i is not None}
        c_all0 = out.copy(layers=l_set, copy_io=False)
        updates_all: list[tuple[int | None, str, tuple[np.ndarray, np.ndarray] | None]] = []
        for l_i, k_i, rt_i, _ in live_rts:
            z_rt = (np.zeros_like(rt_i[0]), np.zeros_like(rt_i[1]))
            updates_all.append((l_i, k_i, z_rt))
            if k_i == "readout":
                c_all0.readout_router = z_rt
            elif k_i == "attn":
                assert l_i is not None
                c_all0.layers[l_i].attn_router = z_rt
            else:
                assert l_i is not None
                c_all0.layers[l_i].mlp_router = z_rt
        first_site = live_rts[0][3]
        if _check_rt(c_all0, updates_all, first_site):
            _accept(ok_fn, c_all0, start_site=first_site)
            return c_all0

    run: Run | None = None

    def _router_weight_stats(
        cur: Listing, site: str, rt: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, float] | None:
        nonlocal run
        if ev is not None:
            run = ev.ensure_run(cur, resid_site=site)
        elif run is None:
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
        w_flat = w.reshape(-1, len(banks))
        w_mean = _np32(w_flat.mean(dim=0))
        w_std = float(w_flat.std(dim=0, unbiased=False).max().item()) if w_flat.shape[0] > 1 else 0.0
        return w_mean, w_std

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
        rt_key = _router_key(l_idx, kind, rt)
        if failed_cache is not None and failed_cache.get(rt_key, -1.0) >= frac_r:
            return cur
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
        all_over_full = ev is not None and not ev.scalar and ev.max_kl is not None

        def _track_fail() -> None:
            nonlocal all_over_full
            if not all_over_full or ev is None:
                return
            mkl_f = ev._last_metrics[1]
            tkl_f = ev._last_metrics[2]
            over_kl = ev.max_kl is not None and mkl_f is not None and mkl_f > ev.max_kl
            over_tail = ev.max_tail_kl is not None and tkl_f is not None and tkl_f > ev.max_tail_kl
            if not (over_kl or over_tail):
                all_over_full = False

        # 1. Try uniform default (0, 0) — exact residual sum, omitted from .etaoin!
        z_rt = (np.zeros_like(q_r), np.zeros_like(b_r))
        c0 = _make_cand(z_rt)
        if _check_rt(c0, [(l_idx, kind, z_rt)], site):
            _accept(ok_fn, c0, start_site=site, edit_layer=el)
            if ev is None:
                run = None
            return c0
        _track_fail()

        # 2. Try hard single-bank pick (q=0, one-hot bias with finite -30 floor), gated on max(w_mean) > 0.85
        stats = _router_weight_stats(cur, site, rt)
        w_mean = stats[0] if stats is not None else None
        w_std = stats[1] if stats is not None else None
        if w_mean is not None and len(w_mean) >= 2 and float(w_mean.max()) > 0.85:
            pick = int(np.argmax(w_mean))
            b_hard = np.full_like(b_r, -30.0, dtype=np.float32)
            b_hard[pick] = 0.0
            b_hard = (b_hard.astype(np.float64) - b_hard.astype(np.float64).mean()).astype(np.float32)
            if q_r.any() or not np.allclose(b_r, b_hard, atol=1e-2):
                hard_rt = (np.zeros_like(q_r), b_hard)
                c_hard = _make_cand(hard_rt)
                if _check_rt(c_hard, [(l_idx, kind, hard_rt)], site):
                    _accept(ok_fn, c_hard, start_site=site, edit_layer=el)
                    if ev is None:
                        run = None
                    return c_hard
                _track_fail()

        # 3. Try static constant weights (q=0, centered log-mean bias or existing bias), gated on low w_std < 0.15
        if q_r.any() and (w_std is None or w_std < 0.15):
            b_cands: list[np.ndarray] = []
            if w_mean is not None:
                lw = np.log(np.clip(w_mean.astype(np.float64), 1e-12, 1.0))
                b_fit = (lw - lw.mean()).astype(np.float32)
                b_cands.append(b_fit)
            b_cent = _center_router((np.zeros_like(q_r), b_r))[1]
            if not b_cands or not np.allclose(b_cent, b_cands[0], atol=1e-2):
                b_cands.append(b_cent)
            for b_try in b_cands:
                stat_rt = (np.zeros_like(q_r), b_try)
                c_stat = _make_cand(stat_rt)
                if _check_rt(c_stat, [(l_idx, kind, stat_rt)], site):
                    _accept(ok_fn, c_stat, start_site=site, edit_layer=el)
                    if ev is None:
                        run = None
                    return c_stat
                _track_fail()

        # 4. If q is still live and b is non-zero, try dropping b -> 0
        if q_r.any() and b_r.any():
            nob_rt = (q_r.copy(), np.zeros_like(b_r))
            c_nob = _make_cand(nob_rt)
            if _check_rt(c_nob, [(l_idx, kind, nob_rt)], site):
                _accept(ok_fn, c_nob, start_site=site, edit_layer=el)
                if ev is None:
                    run = None
                return c_nob
            _track_fail()

        if failed_cache is not None:
            eff_f = 1.0 if all_over_full else (frac_r if step_cap_r is None else min(frac_r, 0.01))
            failed_cache[rt_key] = max(failed_cache.get(rt_key, -1.0), eff_f)
        return cur

    # Process routers bottom-up (layers 0..L-1 then readout)
    for l in range(L):
        if layer_set is not None and l not in layer_set:
            continue
        out = _try_router_site(out, l, "attn")
        if M > 0:
            out = _try_router_site(out, l, "mlp")
    if layer_set is None:
        out = _try_router_site(out, None, "readout")
    return out


def _prune_downstream_nullspace_writes(
    lst: Listing,
    ok_fn,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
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

    if layer_set is not None and not layer_set:
        return out
    min_target_l = min(layer_set) if layer_set is not None else 0

    for l in range(L - 1, -1, -1):
        if l < min_target_l:
            break
        ly = out.layers[l]
        can_edit_l = layer_set is None or l in layer_set
        # L{l} mlp writes -> read by layers > l and readout (down_mask)
        if M > 0 and ly.mlp[:, 2].any():
            if can_edit_l:
                null_m = ~down_mask
                null_m_idx = np.flatnonzero(null_m & ly.mlp[:, 2].any(axis=0))
                if len(null_m_idx) > 0:
                    def _clean_mlp_zombies(c_ly: Layer) -> None:
                        dead_m = ~c_ly.mlp[:, 2].any(axis=-1)
                        if dead_m.any():
                            c_ly.mlp[dead_m] = 0.0

                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[:, 2, null_m_idx] = 0.0
                    _clean_mlp_zombies(c.layers[l])
                    if _ok(ok_fn, c, start_site=f"L{l} mlp", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)
                        ly = out.layers[l]
                    elif len(null_m_idx) > 1:
                        # Per-slot fallback so one RMSNorm-ballast slot doesn't block all other dead coords
                        for s_i in null_m_idx.tolist():
                            c2 = out.copy(layers={l}, copy_io=False)
                            c2.layers[l].mlp[:, 2, s_i] = 0.0
                            _clean_mlp_zombies(c2.layers[l])
                            if _ok(ok_fn, c2, start_site=f"L{l} mlp", edit_layer=l):
                                out = c2
                                _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)
                                ly = out.layers[l]
            down_mask |= _layer_reads_mask(ly, include_attn=False, include_mlp=True)

        # L{l} attn writes -> read by L{l} mlp, layers > l, and readout (down_mask)
        if _mixer_alive(ly):
            if can_edit_l:
                null_a = ~down_mask
                null_a_idx = np.flatnonzero(null_a & ly.ov[:, :, 2].any(axis=(0, 1)))
                if len(null_a_idx) > 0:
                    def _clean_attn_zombies(c_ly: Layer) -> None:
                        dead_ov = ~c_ly.ov[:, :, 2].any(axis=-1)
                        if dead_ov.any():
                            if c_ly.mixer == "btga":
                                c_ly.ov[dead_ov] = 0.0
                            else:
                                # On bGDN, dead-write OV gate does nothing (0-KL), while v/v_conv may be output_norm ballast
                                c_ly.ov[dead_ov, 0] = 0.0
                        # Zero completely dead heads on BOTH btga and bgdn (no zombie bGDN heads!)
                        for h_i in range(c_ly.heads):
                            if not _head_alive(c_ly, h_i):
                                _zero_head(c_ly, h_i)

                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].ov[:, :, 2, null_a_idx] = 0.0
                    _clean_attn_zombies(c.layers[l])
                    if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                        ly = out.layers[l]
                    elif len(null_a_idx) > 1:
                        for s_i in null_a_idx.tolist():
                            c2 = out.copy(layers={l}, copy_io=False)
                            c2.layers[l].ov[:, :, 2, s_i] = 0.0
                            _clean_attn_zombies(c2.layers[l])
                            if _ok(ok_fn, c2, start_site=f"L{l} attn", edit_layer=l):
                                out = c2
                                _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)
                                ly = out.layers[l]
            down_mask |= _layer_reads_mask(ly, include_attn=True, include_mlp=False)

    # Embed / pos / val_bias writes in slots unread by ANY live unit/router/readout
    null_emb = ~down_mask
    if layer_set is None and null_emb.any():
        emb_any = out.embed.any(axis=0)
        if out.pos_embed and out.pos is not None:
            emb_any = emb_any | out.pos.any(axis=0)
        if out.val_bias is not None:
            emb_any = emb_any | out.val_bias.astype(bool)
        null_e_idx = np.flatnonzero(null_emb & emb_any)
        if len(null_e_idx) > 0:
            c = out.copy(layers=set(), copy_io=True)
            c.embed[..., null_e_idx] = 0.0
            if c.pos_embed and c.pos is not None:
                c.pos[..., null_e_idx] = 0.0
            if c.val_bias is not None:
                c.val_bias[..., null_e_idx] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)
            elif len(null_e_idx) > 1 and (out.vocab is None or out.vocab <= 256):
                for s_i in null_e_idx.tolist():
                    c2 = out.copy(layers=set(), copy_io=True)
                    c2.embed[..., s_i] = 0.0
                    if c2.pos_embed and c2.pos is not None:
                        c2.pos[..., s_i] = 0.0
                    if c2.val_bias is not None:
                        c2.val_bias[..., s_i] = 0.0
                    if _ok(ok_fn, c2):
                        out = c2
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

    # M6 + W2c: fast early-out for large-vocab models when all slots are live (skip anchor + full forward!)
    if len(live) == d and lst.vocab is not None and lst.vocab > 256:
        return lst

    # Compute constant anchor `one_slot` directly from the input embedding residual (zero transformer layers!).
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    one_slot: int | None = None
    try:
        if ev is not None and ev.cur_prep is not None and ev.cur_lst is lst:
            r0 = _init_resid_0(lst, ev.x, ev.cur_prep)
            one_slot = _constant_anchor_slot_from_resid(r0, d)
            del r0
        else:
            if lst.vocab is not None:
                x_np = x.detach().cpu().numpy()
                r_np = lst.embed[x_np].astype(np.float32, copy=True)
            else:
                x_np = x.detach().cpu().numpy().astype(np.float32, copy=False)
                r_np = x_np[..., None] * lst.embed[0].astype(np.float32, copy=False)
            if lst.val_bias is not None:
                r_np = r_np + lst.val_bias.astype(np.float32, copy=False)
            if lst.pos_embed and lst.pos is not None:
                r_np = r_np + lst.pos[: x.shape[1]].astype(np.float32, copy=False)
            one_slot = _constant_anchor_slot_from_resid(torch.from_numpy(r_np), d)
    except Exception:
        one_slot = None

    order_list = sorted(live.tolist(), key=lambda i: (-energy[i], i))
    if one_slot is not None and one_slot in order_list:
        order_list.remove(one_slot)
        order_list.insert(0, one_slot)

    keep = np.array(order_list, dtype=np.int64)
    if len(keep) == d and (np.array_equal(keep, np.arange(d)) or (lst.vocab is not None and lst.vocab > 256)):
        return lst

    cand = _shrink_width_d(lst, keep)
    cand = canonicalize_gauge(cand, center_reads=False, _copy_io=False, in_place=True)
    if ev is not None and len(keep) < d:
        ev.invalidate_run()
        ev.release_prep(drop_io=True)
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
    io_cache: dict[int, tuple[np.ndarray, int, np.ndarray]] | None = None,
) -> Listing:
    """Stage 4a: RelP-weighted canonical re-framing of the active circuit + dead-slot elimination."""
    out = lst
    d = out.d
    cur_slots = listing_stats(out, _io_cache=io_cache)["slots"]
    if not force_reframe and cur_slots <= 1:
        return out
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    dev = ev.device if ev is not None else x.device
    dt = ev.dtype if ev is not None else None
    x_eval = ev.x if ev is not None else x

    if ev is not None and scores is None and out.reads.any():
        ev.invalidate_run()
        scores = relp_attribution(
            out,
            x_eval,
            scalar=ev.scalar,
            dtype=dt,
            device=dev,
            prepared=ev.ensure_prep(out, logits_only=True),
            inject_resid=ev.inject_resid,
        )

    run = _get_run(ok_fn, out, x)
    prep_4a = ev.ensure_prep(out, logits_only=True) if ev is not None else None
    Q, slot_imp = frame.canonical_frame_with_imp(
        out, x_eval, run=run, scores=scores, dtype=dt, device=dev, prepared=prep_4a,
    )
    del run, prep_4a
    if ev is not None:
        ev.invalidate_run()
    if not np.any(slot_imp):
        return out
    cand = canonicalize_gauge(asm.reframe(out, Q, device=dev), _copy_io=False, in_place=True)
    s_order = np.argsort(-slot_imp)
    lo, hi, best_s, best_cand = 1, d, d, cand
    any_ok = False

    if ev is not None:
        # Release old GPU/CPU layer weights unconditionally BEFORE uploading reframed `cand` so two
        # 300M GPU models never overlap in VRAM! Keep `saved_ref` for `_restore_ref()`.
        saved_ref = (ev.ref_expected_w, ev._ref_reads_arr, ev._ref_W_U)
        ev.release_prep(drop_io=True)
        # Prepare reframed listing ONCE on device and test dead-slot masks with zero re-uploads.
        prep_cand = prepare_listing(cand, device=dev, dtype=ev.dtype, logits_only=True)
        if ev._chunked_kl:
            ev._sync_expected_w(cand.reads, prep_cand.reads)
        frac_s = ok_fn.frac

        def _restore_ref() -> None:
            if ev._chunked_kl:
                ev.ref_expected_w, ev._ref_reads_arr, ev._ref_W_U = saved_ref

        def _check_dead_mask(dead_m: np.ndarray) -> bool:
            mask_np = (~dead_m).astype(np.float32)
            mask_t = torch.as_tensor(mask_np, dtype=ev.dtype, device=dev)
            return ev.check_with_slot_mask(cand, prep_cand, mask_t, frac=frac_s)

        def _check_slots(mid_k: int) -> bool:
            dead_m = np.zeros(d, dtype=bool)
            if mid_k < d:
                dead_m[s_order[mid_k:]] = True
            return _check_dead_mask(dead_m)

        best_prefix = d
        tested_fail_prefix: set[int] = set()
        if probe_last and not force_reframe and cur_slots > 1:
            mid = cur_slots - 1
            if _check_slots(mid):
                any_ok = True
                best_prefix = mid
                best_s = mid
                hi = mid - 1
            else:
                tested_fail_prefix.add(mid)
                best_prefix = cur_slots
                best_s = cur_slots
                lo = hi + 1
        elif force_reframe and d >= 16:
            # Probe `d - 1` first on large d so an all-live LM pays 1 forward instead of log2(d)!
            if _check_slots(d - 1):
                any_ok = True
                best_prefix = d - 1
                best_s = d - 1
                hi = d - 2
            else:
                tested_fail_prefix.add(d - 1)
                if _check_slots(d):
                    any_ok = True
                    best_prefix = d
                    best_s = d
                else:
                    tested_fail_prefix.add(d)
                lo = hi + 1

        while lo <= hi:
            mid = (lo + hi) // 2
            if _check_slots(mid):
                any_ok = True
                best_prefix = mid
                best_s = mid
                hi = mid - 1
            else:
                tested_fail_prefix.add(mid)
                lo = mid + 1

        # Bounded O(16) skip-over over lowest surviving slots using zero-copy check_with_slot_mask
        dead_slots = np.zeros(d, dtype=bool)
        if best_prefix < d:
            dead_slots[s_order[best_prefix:]] = True
        if d not in tested_fail_prefix:
            n_skip = min(16, best_prefix)
            max_miss = 4 if d >= 64 else n_skip
            consec_miss = 0
            skip_dropped = False
            for idx_s in range(best_prefix - 1, best_prefix - 1 - n_skip, -1):
                if best_s <= 1 or consec_miss >= max_miss:
                    break
                if idx_s == best_prefix - 1 and (best_prefix - 1) in tested_fail_prefix and not skip_dropped:
                    consec_miss += 1
                    continue
                trial_dead = dead_slots.copy()
                trial_dead[s_order[idx_s]] = True
                if _check_dead_mask(trial_dead):
                    dead_slots = trial_dead
                    any_ok = True
                    best_s -= 1
                    skip_dropped = True
                    consec_miss = 0
                else:
                    consec_miss += 1

        if not any_ok or (not force_reframe and best_s >= cur_slots):
            del prep_cand
            _restore_ref()
            return out
        dead_idx = np.flatnonzero(dead_slots)
        if len(dead_idx) > 0:
            # M3: mutate freshly-created `cand` in place (avoid 3rd simultaneous 300M CPU Listing copy!)
            _zero_slots(cand, dead_idx)
            if ev._chunked_kl:
                ev._ref_reads_arr = None
                ev._ref_W_U = None
                ev.ref_expected_w = None
            del prep_cand
            best_cand = cand
            ev.set_current(best_cand)
        else:
            # Preserve already-uploaded `prep_cand` so Stage 4b avoids a redundant 300M re-upload!
            ev.set_current(best_cand)
            ev.cur_prep = prep_cand
            ev._io_ref = ev._io_only_ref(best_cand, prep_cand)
        return best_cand

    best_prefix = d
    tested_fail_prefix_cpu: set[int] = set()
    if probe_last and not force_reframe and cur_slots > 1:
        mid = cur_slots - 1
        c = cand.copy()
        _zero_slots(c, s_order[mid:])
        if _ok(ok_fn, c):
            any_ok = True
            best_prefix = mid
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            tested_fail_prefix_cpu.add(mid)
            best_prefix = cur_slots
            best_s = cur_slots
            lo = hi + 1
    while lo <= hi:
        mid = (lo + hi) // 2
        dead = s_order[mid:]
        c = cand.copy()
        _zero_slots(c, dead)
        if _ok(ok_fn, c):
            any_ok = True
            best_prefix = mid
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            tested_fail_prefix_cpu.add(mid)
            lo = mid + 1
    dead_slots_cpu = np.zeros(d, dtype=bool)
    if best_prefix < d:
        dead_slots_cpu[s_order[best_prefix:]] = True
    if d not in tested_fail_prefix_cpu:
        n_skip_cpu = min(16, best_prefix)
        skip_dropped_cpu = False
        for idx_s in range(best_prefix - 1, best_prefix - 1 - n_skip_cpu, -1):
            if best_s <= 1:
                break
            if idx_s == best_prefix - 1 and (best_prefix - 1) in tested_fail_prefix_cpu and not skip_dropped_cpu:
                continue
            trial_dead = dead_slots_cpu.copy()
            trial_dead[s_order[idx_s]] = True
            c = cand.copy()
            _zero_slots(c, np.flatnonzero(trial_dead))
            if _ok(ok_fn, c):
                dead_slots_cpu = trial_dead
                best_cand = c
                any_ok = True
                best_s -= 1
                skip_dropped_cpu = True
    if not any_ok or (not force_reframe and best_s >= cur_slots):
        return out
    if best_cand is not out:
        _accept(ok_fn, best_cand)
    return best_cand


def _layer_needs_compact(ly: Layer, M: int) -> bool:
    """Return True iff `_compact_units` would modify any array in layer `ly`."""
    H, D = ly.heads, ly.head_dim
    eye_D = np.eye(D, dtype=np.float32)
    live_h = np.flatnonzero(ly.ov[:, :, 2].any(axis=(1, 2))).tolist()
    nh_live = len(live_h)
    if nh_live and live_h != list(range(nh_live)):
        return True
    live_h_set = set(live_h)
    for h_i in range(H):
        if h_i not in live_h_set:
            if (
                ly.q[h_i].any()
                or ly.k[h_i].any()
                or ly.ov[h_i].any()
                or not np.array_equal(ly.B[h_i], eye_D)
            ):
                return True
            if ly.mixer == "btga":
                if not np.all(ly.gamma[h_i] == 1.0):
                    return True
            else:
                if (
                    ly.q_conv[h_i].any()
                    or ly.k_conv[h_i].any()
                    or ly.v_conv[h_i].any()
                    or ly.a_read[h_i].any()
                    or ly.b_read[h_i].any()
                    or float(ly.A_log[h_i]) != 0.0
                    or float(ly.dt_bias[h_i]) != 0.0
                ):
                    return True
    k_any_h = ly.k.any(axis=-1)
    q_any_h = ly.q.any(axis=-1)
    ov_any_h = ly.ov.any(axis=(-2, -1))
    if ly.mixer == "bgdn":
        ov_any_h = ov_any_h | ly.v_conv.any(axis=-1)
    for h in live_h:
        keep_k = np.flatnonzero(k_any_h[h])
        keep_q = np.flatnonzero(q_any_h[h])
        keep_o = np.flatnonzero(ov_any_h[h])
        nk, nq, no = len(keep_k), len(keep_q), len(keep_o)
        if nk and int(keep_k[-1]) != nk - 1:
            return True
        if nq and int(keep_q[-1]) != nq - 1:
            return True
        if no and int(keep_o[-1]) != no - 1:
            return True
        if nq < D and not np.array_equal(ly.B[h, nq:], eye_D[nq:]):
            return True
        if nq and nk < D and ly.B[h, :nq, nk:].any():
            return True
        if ly.mixer == "btga":
            if nq < D and not np.all(ly.gamma[h, nq:] == 1.0):
                return True
            if nq and nk:
                b_rows = ly.B[h, :nq]
                e_rows = eye_D[:nq]
                is_one_e = (np.count_nonzero(b_rows, axis=-1) == 1) & np.all(
                    np.isclose(b_rows, e_rows, atol=1e-6), axis=-1
                )
                if is_one_e.any() and not np.array_equal(b_rows[is_one_e], e_rows[is_one_e]):
                    return True
        else:
            if nk < D and ly.k_conv[h, nk:].any():
                return True
            if nq < D and ly.q_conv[h, nq:].any():
                return True
            if no < D and ly.v_conv[h, no:].any():
                return True
        if nq and nk and D > 1:
            B_sub = np.abs(ly.B[h, :nq, :nk].astype(np.float64))
            if B_sub.any():
                m_min = min(nq, nk)
                diag_sub = np.diag(B_sub[:m_min, :m_min])
                if not (
                    (B_sub > 0).sum() == m_min
                    and (diag_sub > 0).all()
                    and (m_min <= 1 or bool(np.all(diag_sub[:-1] >= diag_sub[1:])))
                ):
                    from scipy.optimize import linear_sum_assignment

                    r_ind, c_ind = linear_sum_assignment(-B_sub)
                    matched = [
                        (float(B_sub[ri, ci]), int(ri), int(ci))
                        for ri, ci in zip(r_ind.tolist(), c_ind.tolist())
                        if float(B_sub[ri, ci]) > 0.0
                    ]
                    if matched:
                        matched.sort(key=lambda t: (-t[0], t[1], t[2]))
                        used_q = {qi for _, qi, _ in matched}
                        used_k = {ki for _, _, ki in matched}
                        q_perm = (
                            [qi for _, qi, _ in matched]
                            + [i for i in range(nq) if i not in used_q]
                            + list(range(nq, D))
                        )
                        k_perm = (
                            [ki for _, _, ki in matched]
                            + [j for j in range(nk) if j not in used_k]
                            + list(range(nk, D))
                        )
                        if q_perm != list(range(D)) or k_perm != list(range(D)):
                            return True
    if M > 0:
        keep_m = np.flatnonzero(ly.mlp.any(axis=(-2, -1)))
        nm = len(keep_m)
        if nm and int(keep_m[-1]) != nm - 1:
            return True
    return False


def _compact_units(
    lst: Listing,
    *,
    in_place: bool = False,
    layer_set: set[int] | None = None,
) -> Listing:
    """Exact gauge symmetry: permute live heads, K neurons (and `B_h` columns), Q neurons (and
    `B_h` rows & `gamma`), OV units (and `v_conv`), and MLP units to contiguous indices 0, 1, ..."""
    M = lst.mlp_dim
    if not in_place:
        dirty_layers = [
            l for l, ly in enumerate(lst.layers)
            if (layer_set is None or l in layer_set) and _layer_needs_compact(ly, M)
        ]
        if not dirty_layers:
            return lst
        out = lst.copy(layers=set(dirty_layers), copy_io=False)
        target_layers = [out.layers[l] for l in dirty_layers]
    else:
        out = lst
        target_layers = (
            out.layers
            if layer_set is None
            else [out.layers[l] for l in sorted(layer_set) if 0 <= l < len(out.layers)]
        )

    for ly in target_layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        # 1. Zero any dead heads unconditionally, then compact live heads to 0..nh_live-1
        for h_i in range(H):
            if not _head_alive(ly, h_i):
                _zero_head(ly, h_i)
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


def _thresh_listing(
    base: Listing,
    w_tol: float,
    *,
    layer_set: set[int] | None = None,
) -> Listing:
    """Apply relative per-row weight thresholding `|w| < w_tol * ||row||` to a copy of `base`."""
    def _thresh_arr(arr: np.ndarray) -> None:
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        arr[np.abs(arr) < w_tol * nrm] = 0.0

    c = base.copy(layers=layer_set, copy_io=(layer_set is None))
    if layer_set is None:
        _thresh_arr(c.embed)
        if c.pos_embed:
            _thresh_arr(c.pos)
        if c.val_bias is not None:
            _thresh_arr(c.val_bias)
        _thresh_arr(c.reads)
        if c.readout_router is not None:
            # Only threshold router query `q_r`, NEVER shift-invariant bias `b_r`!
            _thresh_arr(c.readout_router[0])
    for l_i, ly in enumerate(c.layers):
        if layer_set is not None and l_i not in layer_set:
            continue
        _thresh_arr(ly.q)
        _thresh_arr(ly.k)
        _thresh_arr(ly.ov)
        if c.mlp_dim > 0:
            _thresh_arr(ly.mlp)
        if ly.attn_router is not None:
            _thresh_arr(ly.attn_router[0])
        if ly.mlp_router is not None:
            _thresh_arr(ly.mlp_router[0])
        for h in range(ly.heads):
            live_q = [i for i in range(ly.head_dim) if ly.q[h, i].any()]
            if not live_q:
                continue
            if ly.mixer == "btga":
                for i in live_q:
                    _thresh_arr(ly.B[h, i])
            else:
                # bGDN has no per-row gamma, so threshold live B_h rows against head max row norm
                max_rn = max(float(np.linalg.norm(ly.B[h, i])) for i in live_q)
                if max_rn > 0.0:
                    thr = w_tol * max_rn
                    for i in live_q:
                        row = ly.B[h, i]
                        row[np.abs(row) < thr] = 0.0
        if ly.mixer == "bgdn":
            _thresh_arr(ly.a_read)
            _thresh_arr(ly.b_read)
            _thresh_arr(ly.q_conv)
            _thresh_arr(ly.k_conv)
            _thresh_arr(ly.v_conv)
    return c


def _prepare_sparsify_norms(
    lst: Listing,
    base_prep: PreparedListing,
    *,
    layer_set: set[int] | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    list[dict[str, torch.Tensor | None]],
]:
    """Precompute per-row L2 norms for streaming Stage 4b weight-threshold trials."""
    dev = base_prep.device

    def _row_nrm(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.float().norm(dim=-1, keepdim=True)

    if layer_set is None:
        emb_nrm = _row_nrm(base_prep.embed)
        pos_nrm = _row_nrm(base_prep.pos)
        vb_nrm = _row_nrm(base_prep.val_bias)
        reads_nrm = _row_nrm(base_prep.reads)
        ro_q_nrm = _row_nrm(base_prep.readout_router_q)
    else:
        emb_nrm = pos_nrm = vb_nrm = reads_nrm = ro_q_nrm = None

    layer_nrms: list[dict[str, torch.Tensor | None]] = []
    for l_i, (ly, pl) in enumerate(zip(lst.layers, base_prep.layers)):
        if layer_set is not None and l_i not in layer_set:
            layer_nrms.append({
                "ar_q": None,
                "mr_q": None,
                "W_g": None,
                "W_v": None,
                "Wo": None,
                "W_q": None,
                "W_k": None,
                "B": None,
                "W_all": None,
                "qkv_conv": None,
                "B_rn": None,
                "W_gu": None,
                "W_d": None,
            })
            continue
        info: dict[str, torch.Tensor | None] = {
            "ar_q": _row_nrm(pl.attn_router_q),
            "mr_q": _row_nrm(pl.mlp_router_q),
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
    return emb_nrm, pos_nrm, vb_nrm, reads_nrm, ro_q_nrm, layer_nrms


@torch.no_grad()
def _streaming_sparsify_forward(
    lst: Listing,
    x: torch.Tensor,
    base_prep: PreparedListing,
    w_tol: float,
    norms: tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[dict[str, torch.Tensor | None]],
    ],
    *,
    return_hidden: bool = False,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """M2: streaming layer-by-layer weight-thresholded forward on GPU (peak extra VRAM = 1 layer)."""
    emb_nrm, pos_nrm, vb_nrm, reads_nrm, ro_q_nrm, layer_nrms = norms
    dev, dt = base_prep.device, base_prep.dtype
    d_m = lst.d
    B_s, T_s = x.shape
    L_s = lst.n_layers
    last_s = lst.readout == "last"
    use_br_s = lst.routing_block_size > 0
    K_br_s = lst.routing_block_size
    br_acc_dt_s = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
    cmask_s = causal_mask(T_s, dev) if lst.causal else None
    every_s = slice(None)

    def _t_mask(t: torch.Tensor | None, nrm: torch.Tensor | None) -> torch.Tensor | None:
        if t is None or nrm is None:
            return t
        return torch.where(t.abs() < (w_tol * nrm).to(t.dtype), 0, t)

    if lst.vocab is not None:
        r = _t_mask(base_prep.embed[x], emb_nrm[x] if emb_nrm is not None else None)
    else:
        emb0 = _t_mask(base_prep.embed[:1], emb_nrm[:1] if emb_nrm is not None else None)[0]
        r = x.to(dt)[..., None] * emb0
    assert r is not None
    if lst.val_bias is not None:
        vb_t = _t_mask(base_prep.val_bias, vb_nrm)
        assert vb_t is not None
        r = r + vb_t.expand(B_s, T_s, d_m)
        del vb_t
    if lst.pos_embed and base_prep.pos is not None:
        pos_t = _t_mask(base_prep.pos[:T_s], pos_nrm[:T_s] if pos_nrm is not None else None)
        assert pos_t is not None
        r = r + pos_t.expand(B_s, T_s, d_m)
        del pos_t

    bank_sources: list[torch.Tensor] = []
    bank_normed: list[torch.Tensor] = []
    bank_stacked: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
    cell_partial: torch.Tensor | None = None

    def _append_bank_s(s_t: torch.Tensor) -> None:
        nonlocal bank_stacked
        s_acc = s_t if s_t.dtype == br_acc_dt_s else s_t.to(br_acc_dt_s)
        s_inv = torch.rsqrt(s_acc.square().mean(dim=-1) + EPS)
        bank_sources.append(s_t)
        bank_normed.append(s_acc * s_inv.unsqueeze(-1))
        bank_stacked = None

    def _get_bank_cached_s(at_s: slice) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        nonlocal bank_stacked
        if at_s == every_s:
            if bank_stacked is None:
                vals_btnd = torch.stack(bank_sources, dim=-2)
                B_b, T_b, N_b, d_b = vals_btnd.shape
                norm_btnd = torch.stack(bank_normed, dim=-2)
                bank_stacked = (
                    vals_btnd.reshape(B_b * T_b, N_b, d_b),
                    norm_btnd.reshape(B_b * T_b, N_b, d_b),
                    B_b,
                    T_b,
                )
            return bank_stacked
        s_sl = [s_t[:, at_s] if s_t.shape[1] > 1 else s_t for s_t in bank_sources]
        n_sl = [n_t[:, at_s] if n_t.shape[1] > 1 else n_t for n_t in bank_normed]
        vals_btnd = torch.stack(s_sl, dim=-2)
        B_b, T_b, N_b, d_b = vals_btnd.shape
        norm_btnd = torch.stack(n_sl, dim=-2)
        return (
            vals_btnd.reshape(B_b * T_b, N_b, d_b),
            norm_btnd.reshape(B_b * T_b, N_b, d_b),
            B_b,
            T_b,
        )

    if use_br_s:
        _append_bank_s(r)

    for l_i, (ly, pl, info) in enumerate(zip(lst.layers, base_prep.layers, layer_nrms)):
        D_l = ly.head_dim
        M_l = ly.mlp.shape[0]
        at = slice(-1, None) if (last_s and l_i == L_s - 1) else every_s
        Tq = 1 if at != every_s else T_s
        is_last_only = last_s and l_i == L_s - 1
        opens = use_br_s and (l_i % K_br_s == 0)

        if use_br_s:
            if ly.attn_router is not None and pl.attn_router_q is not None and pl.attn_router_b is not None:
                ar_q = _t_mask(pl.attn_router_q, info["ar_q"])
                assert ar_q is not None
                rq = ar_q if ar_q.dtype == br_acc_dt_s else ar_q.to(br_acc_dt_s)
                r = _route_bank(
                    bank_sources,
                    rq,
                    pl.attn_router_b,
                    cached=_get_bank_cached_s(every_s),
                    extra=None if opens else cell_partial,
                )
                del ar_q, rq
            else:
                attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
                r = sum(attn_srcs[1:], attn_srcs[0])

        r_attn_in = r
        attn_write_br: torch.Tensor | None = None
        if not pl.mixer_alive:
            r = r[:, at]
        else:
            nr = F.rms_norm(r, (d_m,), None, EPS)
            Hl = len(pl.live_heads)
            if ly.mixer == "btga":
                Ol = len(pl.live_ov_cols)
                W_g = _t_mask(pl.W_g_sub, info["W_g"])
                W_v = _t_mask(pl.W_v_sub, info["W_v"])
                assert W_g is not None and W_v is not None
                g_pre = nr[:, at] @ W_g.T
                v = (nr @ W_v.T).reshape(B_s, T_s, Hl, Ol)
                del W_g, W_v
                if pl.all_uniform:
                    if not lst.causal or is_last_only:
                        o = v.mean(dim=1, keepdim=True).expand(B_s, Tq, Hl, Ol)
                    else:
                        denom = torch.arange(1, T_s + 1, device=dev, dtype=dt).view(1, T_s, 1, 1)
                        o = v.cumsum(dim=1) / denom
                else:
                    Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
                    W_q = _t_mask(pl.W_q_sub, info["W_q"])
                    W_k = _t_mask(pl.W_k_sub, info["W_k"])
                    assert W_q is not None and W_k is not None
                    q_act = F.silu((nr[:, at] @ W_q.T).reshape(B_s, Tq, Hl, Ql))
                    if Ql == D_l:
                        q = F.rms_norm(q_act, (D_l,), None, EPS) * pl.gamma_sub
                    else:
                        q = q_act * torch.rsqrt(q_act.pow(2).sum(-1, keepdim=True) * (1.0 / D_l) + EPS) * pl.gamma_sub
                    k_act = F.silu((nr @ W_k.T).reshape(B_s, T_s, Hl, Kl))
                    if Kl == D_l:
                        k = F.rms_norm(k_act, (D_l,), None, EPS)
                    else:
                        k = k_act * torch.rsqrt(k_act.pow(2).sum(-1, keepdim=True) * (1.0 / D_l) + EPS)
                    if pl.B_sub is not None and info["B"] is not None:
                        q_live = (W_q.view(Hl, Ql, d_m) != 0).any(dim=-1, keepdim=True)
                        B_t = torch.where(
                            q_live & (pl.B_sub.float().abs() < w_tol * info["B"]),
                            torch.zeros_like(pl.B_sub),
                            pl.B_sub,
                        )
                    else:
                        B_t = pl.B_sub
                    del W_q, W_k
                    q_h = torch.matmul(q.transpose(1, 2), B_t)
                    del B_t
                    if (
                        dev.type == "cuda"
                        and dt in (torch.bfloat16, torch.float16)
                        and not is_last_only
                        and Kl == Ol
                        and T_s >= 32
                    ):
                        o = F.scaled_dot_product_attention(
                            q_h, k.transpose(1, 2), v.transpose(1, 2),
                            is_causal=lst.causal, scale=1.0 / math.sqrt(D_l),
                        ).transpose(1, 2)
                    else:
                        sc = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D_l))
                        if lst.causal and cmask_s is not None:
                            sc = sc.masked_fill(cmask_s[at], float("-inf"))
                        o = torch.matmul(sc.softmax(-1), v.transpose(1, 2)).transpose(1, 2)
                act = torch.sigmoid(g_pre) * o.reshape(B_s, Tq, Hl * Ol)
                Wo = _t_mask(pl.Wo_sub, info["Wo"])
                assert Wo is not None
                attn_write_br = act @ Wo
                del Wo, act, o, g_pre, v
                r = r[:, at] + attn_write_br
            else:  # bgdn
                HlD = Hl * D_l
                W_all = _t_mask(pl.W_all_sub, info["W_all"])
                W_g = _t_mask(pl.W_g_sub, info["W_g"])
                qkv_conv = _t_mask(pl.qkv_conv_sub, info["qkv_conv"])
                assert W_all is not None and W_g is not None and qkv_conv is not None
                all_lin = nr @ W_all.T
                qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                g_pre = nr[:, at] @ W_g.T
                if pl.B_sub is not None and info["B_rn"] is not None:
                    q_live = (W_all[:HlD].view(Hl, D_l, d_m) != 0).any(dim=-1)
                    max_rn = torch.where(
                        q_live, info["B_rn"], torch.zeros_like(info["B_rn"])
                    ).amax(dim=-1, keepdim=True).unsqueeze(-1)
                    B_t = torch.where(
                        q_live.unsqueeze(-1) & (pl.B_sub.float().abs() < w_tol * max_rn),
                        torch.zeros_like(pl.B_sub),
                        pl.B_sub,
                    )
                else:
                    B_t = pl.B_sub
                del W_all, W_g
                q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                    qkv_lin, qkv_conv, n_heads=Hl, head_dim=D_l, eps=EPS
                )
                del qkv_conv, qkv_lin
                if (not is_last_only) and dt != torch.float64 and should_use_fla_gdn(dev, T_s, D_l):
                    B_q = B_t if B_t.dtype == q_full.dtype else B_t.to(q_full.dtype)
                    q_routed = torch.matmul(q_full.transpose(1, 2), B_q).transpose(1, 2)
                    out_raw, _ = fla_gdn_recurrence(
                        q=q_routed,
                        k=k,
                        v=v_act,
                        scale=D_l**-0.5,
                        b_logits=raw_b,
                        raw_decay=raw_a,
                        A_log=pl.A_log_sub,
                        dt_bias=pl.dt_bias_sub,
                        need_state=False,
                    )
                else:
                    q = q_full[:, at]
                    decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
                    beta = 2.0 * torch.sigmoid(
                        raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                    )
                    B_q = B_t if B_t.dtype == q.dtype else B_t.to(q.dtype)
                    q_h = torch.matmul(q.transpose(1, 2), B_q) * (D_l**-0.5)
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
                del B_t
                o = F.rms_norm(out_raw, (D_l,), None, EPS)
                if o.dtype != dt:
                    o = o.to(dt)
                act = torch.sigmoid(g_pre) * o.reshape(B_s, Tq, HlD)
                Wo = _t_mask(pl.Wo_sub, info["Wo"])
                assert Wo is not None
                attn_write_br = act @ Wo
                del Wo, act, o, out_raw, g_pre, q_full, k, v_act
                r = r[:, at] + attn_write_br

        if inject_resid and (l_i, "attn") in inject_resid:
            inj_a = inject_resid[(l_i, "attn")]
            if inj_a.device != dev or inj_a.dtype != dt:
                inj_a = inj_a.to(device=dev, dtype=dt)
            if inj_a.shape[1] != Tq and Tq == 1:
                inj_a = inj_a[:, -1:]
            attn_write_br = inj_a if attn_write_br is None else (attn_write_br + inj_a)
            if not use_br_s:
                r = r + inj_a

        if use_br_s:
            aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r_attn_in[:, at])
            cell_partial = aw if opens else (cell_partial[:, at] + aw)

        mlp_write_br: torch.Tensor | None = None
        if M_l:
            if use_br_s:
                if ly.mlp_router is not None and pl.mlp_router_q is not None and pl.mlp_router_b is not None:
                    mr_q = _t_mask(pl.mlp_router_q, info["mr_q"])
                    assert mr_q is not None
                    rq = mr_q if mr_q.dtype == br_acc_dt_s else mr_q.to(br_acc_dt_s)
                    r = _route_bank(
                        bank_sources,
                        rq,
                        pl.mlp_router_b,
                        cached=_get_bank_cached_s(at),
                        extra=cell_partial,
                    )
                    del mr_q, rq
                else:
                    mlp_srcs = [*[s_t[:, at] for s_t in bank_sources], cell_partial]
                    r = sum(mlp_srcs[1:], mlp_srcs[0])
            if pl.mlp_alive:
                Ml = len(pl.live_mlp)
                W_gu = _t_mask(pl.W_mlp_gu_sub, info["W_gu"])
                W_d = _t_mask(pl.W_mlp_d_sub, info["W_d"])
                assert W_gu is not None and W_d is not None
                gate, up = (F.rms_norm(r, (d_m,), None, EPS) @ W_gu.T).split(Ml, -1)
                mlp_write_br = (F.silu(gate) * up) @ W_d
                del W_gu, W_d, gate, up
                r = r + mlp_write_br

        if inject_resid and (l_i, "mlp") in inject_resid:
            inj_m = inject_resid[(l_i, "mlp")]
            if inj_m.device != dev or inj_m.dtype != dt:
                inj_m = inj_m.to(device=dev, dtype=dt)
            if inj_m.shape[1] != Tq and Tq == 1:
                inj_m = inj_m[:, -1:]
            mlp_write_br = inj_m if mlp_write_br is None else (mlp_write_br + inj_m)
            if not use_br_s:
                r = r + inj_m

        if use_br_s:
            if mlp_write_br is not None:
                cell_partial = cell_partial + mlp_write_br
            if (l_i + 1) % K_br_s == 0 or l_i == L_s - 1:
                _append_bank_s(cell_partial)
                cell_partial = None

    if use_br_s:
        at_f = slice(-1, None) if last_s else every_s
        if lst.readout_router is not None and base_prep.readout_router_q is not None and base_prep.readout_router_b is not None:
            ro_q = _t_mask(base_prep.readout_router_q, ro_q_nrm)
            assert ro_q is not None
            rq = ro_q if ro_q.dtype == br_acc_dt_s else ro_q.to(br_acc_dt_s)
            r = _route_bank(bank_sources, rq, base_prep.readout_router_b, cached=_get_bank_cached_s(at_f))
            del ro_q, rq
        else:
            final_srcs = [s_t[:, at_f] if s_t.shape[1] > 1 and at_f != every_s else s_t for s_t in bank_sources]
            r = sum(final_srcs[1:], final_srcs[0])

    nr_out = F.rms_norm(r, (d_m,), None, EPS)
    reads_t = _t_mask(base_prep.reads, reads_nrm)
    assert reads_t is not None
    if return_hidden:
        hid_w = nr_out if lst.readout == "all" else nr_out[:, -1:]
        return hid_w, reads_t
    logits_w = nr_out @ reads_t.T
    del reads_t
    res_out = logits_w if lst.readout == "all" else logits_w[:, -1]
    return res_out, None


def _stage_sparsify_compact(
    lst: Listing,
    ok_fn,
    *,
    compact: bool = True,
    layer_set: set[int] | None = None,
) -> Listing:
    """Stage 4b: Relative weight sparsification (vectors, live `B_h` rows, bGDN convs) + optional
    exact contiguous unit/head compaction."""
    # Before weight thresholding, prune softmax-invariant near-constant columns of `reads` (out > 1)
    if layer_set is None and lst.out > 1 and lst.reads.any():
        r_mu = lst.reads.mean(axis=0, dtype=np.float64)
        r_sd = lst.reads.std(axis=0, dtype=np.float64)
        const_cols = np.flatnonzero((np.abs(r_mu) > 1e-6) & (r_sd < 0.05 * np.abs(r_mu)))
        if len(const_cols) > 0:
            c_rc = lst.copy(layers=set(), copy_io=True)
            c_rc.reads[:, const_cols] = 0.0
            if _ok(ok_fn, c_rc, start_site="output"):
                lst = c_rc
                _accept(ok_fn, lst, start_site="output")

    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    if ev is not None:
        # Run all 7 bisection weight-threshold trials directly on GPU via streaming layer-masked
        # forward (peak extra VRAM = 1 layer, zero CPU Listing.copy()), applying CPU _thresh_listing ONCE!
        base_prep = ev.ensure_prep(lst, logits_only=True)
        frac_w = ok_fn.frac
        norms = _prepare_sparsify_norms(lst, base_prep, layer_set=layer_set)

        lo_w, hi_w = 0.0, 0.35
        best_tol: float | None = None
        for _ in range(7):
            mid_w = 0.5 * (lo_w + hi_w)
            res_w, reads_w = _streaming_sparsify_forward(
                lst,
                ev.x,
                base_prep,
                mid_w,
                norms,
                return_hidden=ev._chunked_kl,
                inject_resid=ev.inject_resid,
            )
            if ev._chunked_kl:
                assert reads_w is not None
                ok_w = ev._eval_hidden(
                    res_w, reads_w, None, reads_same=False, frac=frac_w, start_site=None, edit_layer=None, prep_c=None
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
            del res_w, reads_w

        del base_prep, norms

        best_w = lst
        accepted = False
        if best_tol is not None:
            # Release old GPU/CPU model layers BEFORE verifying CPU `cand_w` so two 300M GPU models don't overlap!
            ev.release_prep(drop_io=True)
            cand_w = None
            for mult in (1.0, 0.85):
                cand_w = None
                cand_w = _thresh_listing(lst, best_tol * mult, layer_set=layer_set)
                cand_w = canonicalize_gauge(
                    cand_w, center_reads=False, _copy_io=False, in_place=True, layers=layer_set
                )
                if compact:
                    cand_w = _compact_units(cand_w, in_place=True, layer_set=layer_set)
                if _ok(ok_fn, cand_w):
                    best_w = cand_w
                    _accept(ok_fn, best_w)
                    accepted = True
                    break
            if not accepted:
                cand_w = None
        if not accepted:
            best_w = _compact_units(lst, layer_set=layer_set) if compact else lst
        return best_w

    lo_w, hi_w, best_w = 0.0, 0.35, lst
    for _ in range(7):
        mid_w = 0.5 * (lo_w + hi_w)
        cand = _thresh_listing(lst, mid_w, layer_set=layer_set)
        if _ok(ok_fn, cand):
            best_w = cand
            lo_w = mid_w
        else:
            hi_w = mid_w
    if best_w is not lst:
        cand_w = canonicalize_gauge(best_w, center_reads=False, _copy_io=False, layers=layer_set)
        if compact:
            cand_w = _compact_units(cand_w, layer_set=layer_set)
        if _ok(ok_fn, cand_w):
            return cand_w
        return _compact_units(best_w, layer_set=layer_set) if compact else best_w
    return _compact_units(best_w, layer_set=layer_set) if compact else best_w


# --- Public entry points -------------------------------------------------------------------------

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
