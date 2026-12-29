"""Fast cached evaluator, KL/scalar fidelity gates, and Triton logsumexp helpers."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from rslens.kl import (
    kl_stats as _rslens_kl_stats,
    kl_vec_hidden as _rslens_kl_vec_hidden,
    logsumexp_f32 as _logsumexp_f32,
    precompute_hidden_kl_ref as _rslens_precompute_hidden_kl_ref,
    precompute_hidden_kl_ref_from_hidden as _rslens_precompute_hidden_kl_ref_from_hidden,
)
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


def _head_alive(ly: Layer, h: int) -> bool:
    return bool(ly.ov[h, :, 2].any())


def _mixer_alive(ly: Layer) -> bool:
    return bool(ly.ov[:, :, 2].any())


DEFAULT_TAIL_KL_RATIO: float = 20.0


def resolve_tail_kl(max_kl: float | None, max_tail_kl: float | str | None) -> float | None:
    """Resolve `max_tail_kl` (`'auto'` -> `20.0 * max_kl`, `None` -> disabled, float -> exact)."""
    if max_tail_kl == "auto":
        return None if max_kl is None else float(DEFAULT_TAIL_KL_RATIO * max_kl)
    if max_tail_kl is None:
        return None
    return float(max_tail_kl)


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


def _project_logits_f32(hc: torch.Tensor, W_U: torch.Tensor, *, v_chunk: int = 8192) -> torch.Tensor:
    """Compute exact FP32 ``hc @ W_U.T`` without pinning a full FP32 copy of ``W_U`` in VRAM."""
    dev = W_U.device
    hc_f = hc if (hc.device == dev and hc.dtype == torch.float32) else hc.to(device=dev, dtype=torch.float32)
    if W_U.dtype == torch.float32:
        return hc_f @ W_U.T
    vocab = int(W_U.shape[0])
    if vocab <= v_chunk:
        return hc_f @ W_U.detach().float().T
    out = torch.empty((int(hc_f.shape[0]), vocab), dtype=torch.float32, device=dev)
    for v0 in range(0, vocab, v_chunk):
        v1 = min(vocab, v0 + v_chunk)
        out[:, v0:v1] = hc_f @ W_U[v0:v1].detach().float().T
    return out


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
                if t_inj.ndim == 1:
                    t_inj = t_inj.view(1, 1, int(t_inj.shape[0]))
                elif t_inj.ndim == 2:
                    t_inj = t_inj.unsqueeze(0)
                if use_br_init:
                    Tq_k = 1 if (lst.readout == "last" and (k_inj[0] == lst.n_layers - 1 or k_inj[1] == "output")) else T_in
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
        self._ref_h_ent: torch.Tensor | None = None
        has_ext_ref = (ref_logits is not None) or (ref_hidden is not None)
        ref_dt = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        if scalar:
            if ref_logits is not None:
                rl0 = ref_logits.detach().to(device=device, dtype=ref_dt)
            elif ref_hidden is not None:
                W_ref = (
                    ref_reads.detach().to(device=device, dtype=ref_dt)
                    if ref_reads is not None
                    else prep0.reads.to(dtype=ref_dt)
                )
                rh_lg = ref_hidden.detach().to(device=device, dtype=ref_dt) @ W_ref.T
                if lst.readout == "last" and rh_lg.ndim == 3 and rh_lg.shape[1] == 1:
                    rh_lg = rh_lg[:, -1]
                rl0 = rh_lg
            else:
                rl0 = run0.logits.float() if dtype in (torch.bfloat16, torch.float16) else run0.logits
            self.ref_logits = rl0
            self.ref_sd = float(self.ref_logits.std(unbiased=False).item()) if self.ref_logits.numel() > 1 else 0.0
            self.ref_p = None
            self.ref_ent = None
            self.k_tail = 1
        elif self._chunked_kl:
            # Large-vocab LM path (V >= 4096): keep ONLY ref_hidden [n_tok, d] (~16 MB) instead
            # of pinning [B, T, V] ref_logits (0.8-3.3 GB VRAM!) or a duplicate FP32 W_U copy,
            # delegating exact chunked (H_ref, E_ref_w) precomputation to `rslens.kl`.
            self.ref_logits = None
            self.ref_sd = 0.0
            W_U_ref = ref_reads.detach().to(device=device) if ref_reads is not None else prep0.reads
            self._orig_W_U = W_U_ref
            d_ref_h = int(W_U_ref.shape[1])
            h_dt = (
                W_U_ref.dtype
                if (device.type == "cuda" and W_U_ref.dtype in (torch.bfloat16, torch.float16))
                else (torch.float64 if (device.type != "mps" and W_U_ref.dtype == torch.float64) else torch.float32)
            )
            if ref_hidden is not None:
                self.ref_hidden = ref_hidden.detach().to(device=device, dtype=h_dt).reshape(-1, d_ref_h)
                n_pred = int(self.ref_hidden.shape[0])
                ref_h_ent, exp_w = _rslens_precompute_hidden_kl_ref_from_hidden(
                    self.ref_hidden,
                    W_U_ref,
                    cand_reads=None if ref_reads is None else prep0.reads,
                    pos_chunk=512,
                )
            elif ref_logits is not None:
                self.ref_hidden = None
                self._ext_ref_logits = ref_logits.detach().reshape(-1, lst.out)
                n_pred = int(self._ext_ref_logits.shape[0])
                ref_h_ent, exp_w = _rslens_precompute_hidden_kl_ref(
                    self._ext_ref_logits,
                    prep0.reads,
                    pos_chunk=512,
                )
            else:
                self.ref_hidden = run0.logits.detach().to(device=device, dtype=h_dt).reshape(-1, lst.d)
                n_pred = int(self.ref_hidden.shape[0])
                ref_h_ent, exp_w = _rslens_precompute_hidden_kl_ref_from_hidden(
                    self.ref_hidden,
                    W_U_ref,
                    pos_chunk=512,
                )
            self._ref_h_ent = ref_h_ent
            self.ref_ent = -ref_h_ent.float()
            self.ref_expected_w = exp_w
            self._ref_reads_arr = lst.reads
            self._ref_W_U = prep0.reads
            self.ref_p = None
            self.k_tail = max(1, math.ceil(0.01 * n_pred))
        else:
            if ref_logits is not None:
                rl0 = ref_logits.detach().to(device=device, dtype=ref_dt)
            elif ref_hidden is not None:
                W_ref = (
                    ref_reads.detach().to(device=device, dtype=ref_dt)
                    if ref_reads is not None
                    else prep0.reads.to(dtype=ref_dt)
                )
                rh_lg = ref_hidden.detach().to(device=device, dtype=ref_dt) @ W_ref.T
                if lst.readout == "last" and rh_lg.ndim == 3 and rh_lg.shape[1] == 1:
                    rh_lg = rh_lg[:, -1]
                rl0 = rh_lg
            else:
                rl0 = run0.logits.float() if dtype in (torch.bfloat16, torch.float16) else run0.logits
            self.ref_logits = rl0
            self.ref_sd = 0.0
            log_p = F.log_softmax(self.ref_logits, dim=-1)
            self.ref_p = log_p.exp()
            self.ref_ent = torch.where(
                self.ref_p == 0.0, torch.zeros_like(self.ref_p), self.ref_p * log_p
            ).sum(dim=-1)
            n_pred = self.ref_ent.numel()
            self.k_tail = max(1, math.ceil(0.01 * n_pred))

        self.cur_lst: Listing = lst
        self.cur_prep: PreparedListing | None = prep0
        self.cur_run: Run | None = None
        self.cur_cache_mode: str = "none"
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
        ] | None = None

    def _inject_at(self, l: int, kind: str, Tq: int) -> torch.Tensor | None:
        if not self.inject_resid:
            return None
        t = self.inject_resid.get((l, kind))
        if t is None:
            return None
        if t.ndim == 3 and t.shape[1] != Tq and Tq == 1:
            return t[:, -1:]
        return t

    def _inject_post_attn(self, l: int, M: int, Tq: int) -> torch.Tensor | None:
        inj_a = self._inject_at(l, "attn", Tq)
        if M == 0:
            inj_m = self._inject_at(l, "mlp", Tq)
            if inj_m is not None:
                return inj_m if inj_a is None else (inj_a + inj_m)
        return inj_a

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
            return _project_logits_f32(self.ref_hidden[s:e], self._orig_W_U)
        assert self._ext_ref_logits is not None
        return self._ext_ref_logits[s:e].to(device=self.device, dtype=torch.float32)

    def _sync_expected_w(self, reads_arr: np.ndarray, W_U_t: torch.Tensor) -> None:
        """Ensure `self.ref_expected_w` matches `W_U_t` (`reads_arr`) for exact hidden-state KL."""
        if not self._chunked_kl or reads_arr is self._ref_reads_arr:
            return
        if self.ref_hidden is not None:
            assert self._orig_W_U is not None
            _, exp_w = _rslens_precompute_hidden_kl_ref_from_hidden(
                self.ref_hidden,
                self._orig_W_U,
                cand_reads=W_U_t,
                pos_chunk=512,
            )
        else:
            assert self._ext_ref_logits is not None
            _, exp_w = _rslens_precompute_hidden_kl_ref(
                self._ext_ref_logits,
                W_U_t,
                pos_chunk=512,
            )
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
            p = lp.exp()
            per_pred[s:e] = torch.where(p > 0.0, p * (lp - lq), 0.0).sum(dim=-1).clamp_min(0.0)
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
    ) -> tuple[None, float, float | None]:
        """Exact FP32 chunked KL(p || q) from post-final-norm hidden state `[B, Tq, d]` matching
        `rslens.kl` semantics (without pinning a full FP32 `[V, d]` copy in VRAM) with exact
        monotone early-abort when running KL sum already exceeds the budget. When `reads_same=False`,
        streams vocab-outer so each `[v_chunk, d]` slice of `W_U` / `_orig_W_U` is upcast once."""
        hf = hidden.reshape(-1, hidden.shape[-1])
        n_tok = int(hf.shape[0])
        can_abort = (n_tok >= 4 * chunk) and (max_kl_sum is not None)

        if reads_same:
            assert self._ref_h_ent is not None and self.ref_expected_w is not None
            if not can_abort:
                per_pred = _rslens_kl_vec_hidden(
                    hf, self._ref_h_ent, self.ref_expected_w, W_U, pos_chunk=chunk
                ).float()
            else:
                assert max_kl_sum is not None
                per_pred = torch.empty(n_tok, dtype=torch.float32, device=hf.device)
                running_kl = torch.zeros((), dtype=torch.float32, device=hf.device)
                bounds = ((0, chunk), (chunk, 3 * chunk), (3 * chunk, n_tok))
                for b_idx, (s, e) in enumerate(bounds):
                    pp = _rslens_kl_vec_hidden(
                        hf[s:e],
                        self._ref_h_ent[s:e],
                        self.ref_expected_w[s:e],
                        W_U,
                        pos_chunk=chunk,
                    ).float()
                    per_pred[s:e] = pp
                    if b_idx < 2:
                        running_kl = running_kl + pp.sum()
                        rk = float(running_kl.item())
                        if (not math.isfinite(rk)) or rk > max_kl_sum:
                            return (
                                None,
                                (rk / float(n_tok) if math.isfinite(rk) else float("inf")),
                                (None if math.isfinite(rk) else float("inf")),
                            )
        else:
            dev = hf.device
            vocab = int(W_U.shape[0])
            v_chunk = 8192
            use_tc_c = (
                dev.type == "cuda"
                and W_U.dtype in (torch.bfloat16, torch.float16)
                and hf.dtype == W_U.dtype
            )
            use_tc_r = (
                self.ref_hidden is not None
                and self._orig_W_U is not None
                and dev.type == "cuda"
                and self._orig_W_U.dtype in (torch.bfloat16, torch.float16)
                and self.ref_hidden.dtype == self._orig_W_U.dtype
            )
            hf_work = hf if use_tc_c else hf.float()
            rh_work = (
                None
                if self.ref_hidden is None
                else (self.ref_hidden if use_tc_r else self.ref_hidden.to(device=dev, dtype=torch.float32))
            )

            def _kl_block_vocab_outer(bs: int, be: int) -> torch.Tensor:
                n_b = be - bs
                p_step = min(1024, n_b)
                m_r = torch.full((n_b,), float("-inf"), dtype=torch.float32, device=dev)
                z_r = torch.zeros(n_b, dtype=torch.float32, device=dev)
                num_rq = torch.zeros(n_b, dtype=torch.float32, device=dev)
                m_q = torch.full((n_b,), float("-inf"), dtype=torch.float32, device=dev)
                z_q = torch.zeros(n_b, dtype=torch.float32, device=dev)
                for v0 in range(0, vocab, v_chunk):
                    v1 = min(vocab, v0 + v_chunk)
                    Wc_T = W_U[v0:v1].T if use_tc_c else W_U[v0:v1].detach().float().T
                    Wr_T = (
                        None
                        if rh_work is None
                        else (
                            self._orig_W_U[v0:v1].T
                            if use_tc_r
                            else self._orig_W_U[v0:v1].detach().float().T
                        )
                    )
                    for o0 in range(0, n_b, p_step):
                        o1 = min(n_b, o0 + p_step)
                        s, e = bs + o0, bs + o1
                        hc_s = hf_work[s:e]
                        lc = torch.mm(hc_s, Wc_T, out_dtype=torch.float32) if use_tc_c else (hc_s @ Wc_T)
                        if rh_work is not None:
                            assert Wr_T is not None
                            rh_s = rh_work[s:e]
                            rc = torch.mm(rh_s, Wr_T, out_dtype=torch.float32) if use_tc_r else (rh_s @ Wr_T)
                        else:
                            assert self._ext_ref_logits is not None
                            rc = self._ext_ref_logits[s:e, v0:v1].to(device=dev, dtype=torch.float32)
                        cm_r = rc.amax(dim=-1)
                        mr_old = m_r[o0:o1]
                        nm_r = torch.maximum(mr_old, cm_r)
                        al_r = torch.where(torch.isfinite(mr_old), torch.exp(mr_old - nm_r), 0.0)
                        er = torch.exp(rc - nm_r.unsqueeze(-1))
                        z_r[o0:o1] = z_r[o0:o1] * al_r + er.sum(dim=-1)
                        num_rq[o0:o1] = num_rq[o0:o1] * al_r + (er * (rc - lc)).sum(dim=-1)
                        m_r[o0:o1] = nm_r

                        cm_q = lc.amax(dim=-1)
                        mq_old = m_q[o0:o1]
                        nm_q = torch.maximum(mq_old, cm_q)
                        al_q = torch.where(torch.isfinite(mq_old), torch.exp(mq_old - nm_q), 0.0)
                        z_q[o0:o1] = z_q[o0:o1] * al_q + torch.exp(lc - nm_q.unsqueeze(-1)).sum(dim=-1)
                        m_q[o0:o1] = nm_q
                    del Wc_T, Wr_T
                lse_r = m_r + torch.log(z_r)
                lse_q = m_q + torch.log(z_q)
                return ((lse_q - lse_r) + num_rq / z_r).clamp_min(0.0)

            per_pred = torch.empty(n_tok, dtype=torch.float32, device=dev)
            if not can_abort:
                per_pred[:] = _kl_block_vocab_outer(0, n_tok)
            else:
                assert max_kl_sum is not None
                running_kl = torch.zeros((), dtype=torch.float32, device=dev)
                bounds = ((0, chunk), (chunk, 3 * chunk), (3 * chunk, n_tok))
                for b_idx, (bs, be) in enumerate(bounds):
                    pp = _kl_block_vocab_outer(bs, be)
                    per_pred[bs:be] = pp
                    if b_idx < 2:
                        running_kl = running_kl + pp.sum()
                        rk = float(running_kl.item())
                        if (not math.isfinite(rk)) or rk > max_kl_sum:
                            return (
                                None,
                                (rk / float(n_tok) if math.isfinite(rk) else float("inf")),
                                (None if math.isfinite(rk) else float("inf")),
                            )
        mkl_t = per_pred.mean()
        tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
        mkl, tkl = (float(v) for v in torch.stack((mkl_t, tkl_t)).cpu().tolist())
        return None, mkl, tkl

    def metrics(self, logits: torch.Tensor) -> tuple[float | None, float | None, float | None]:
        if self._chunked_kl:
            return self._chunked_kl_metrics(logits)
        lg_f = logits.float() if logits.dtype in (torch.bfloat16, torch.float16) else logits
        if self.scalar:
            rmse = float((lg_f - self.ref_logits).pow(2).mean().sqrt().item())
            if not math.isfinite(rmse):
                return -float("inf"), None, None
            if self.ref_sd <= 0:
                return (1.0 if rmse <= 1e-12 else -float("inf")), None, None
            return 1.0 - rmse / self.ref_sd, None, None
        lq = F.log_softmax(lg_f, dim=-1)
        ce = torch.where(self.ref_p == 0.0, 0.0, self.ref_p * lq).sum(dim=-1)
        per_pred = (self.ref_ent - ce).clamp_min(0.0).reshape(-1)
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
                self.cur_cache_mode = "none"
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
            self.cur_cache_mode = "none"
            self.cur_resid_valid_upto = -1
            self.cur_layer_valid_upto = -1
        self.cur_logits = None
        self.cur_hidden = None

    def invalidate_run(self) -> None:
        """Drop cached `cur_run` and block-routing bank cache to release GPU activations."""
        self.cur_run = None
        self.cur_cache_mode = "none"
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

    def ensure_run(
        self,
        lst: Listing,
        *,
        resid_site: str | None = None,
        cache_mode: str | None = None,
    ) -> Run:
        """Ensure `cur_run` is valid up to `resid_site` (or full run if `resid_site is None`).

        `cache_mode`:
          - `"resid_only"` (default when `resid_site is not None`): retain only `resid`, `br_state`,
            and `br_banks` (`cache_layers=frozenset()`), avoiding per-layer `A`/`o`/`ov`/`writes`.
          - `"writes_only"`: retain `resid`, `br_state`, `br_banks`, and `"attn write"`/`"mlp write"`.
          - `"full"` (default when `resid_site is None`): retain `slim_cache=True` layer caches.
        """
        if lst is not self.cur_lst:
            self.set_current(lst)
        mode = ("resid_only" if resid_site is not None else "full") if cache_mode is None else cache_mode
        _rank = {"none": 0, "resid_only": 1, "writes_only": 2, "full": 3}
        if mode == "resid_only":
            need_site = resid_site if resid_site is not None else "output"
            need = self.order[need_site]
            if (
                self.cur_run is not None
                and self.cur_resid_valid_upto >= need
                and need_site in self.cur_run.resid
            ):
                # Downgrade sticky `writes_only`/`full` layer caches when caller only wants `resid_only`
                # so dead write/A tensors (4+ GiB at 300M) do not stay pinned across later stages.
                if self.cur_cache_mode != "resid_only":
                    for ld_old in self.cur_run.layers:
                        ld_old.clear()
                    self.cur_layer_valid_upto = -1
                    self.cur_cache_mode = "resid_only"
                return self.cur_run
        elif (
            self.cur_run is not None
            and self.cur_layer_valid_upto >= self.order["output"]
            and _rank.get(self.cur_cache_mode, 0) >= _rank[mode]
        ):
            return self.cur_run

        prep = self.ensure_prep(lst, logits_only=True)
        ret_hid = self._chunked_kl
        can_reuse_prefix = (
            self.cur_run is not None
            and (mode == "resid_only" or _rank.get(self.cur_cache_mode, 0) >= _rank[mode])
        )
        resume_idx = (
            (self.cur_resid_valid_upto if mode == "resid_only" else min(self.cur_resid_valid_upto, self.cur_layer_valid_upto + 1))
            if can_reuse_prefix
            else -1
        )
        stop_site_arg = (
            resid_site
            if (mode == "resid_only" and resid_site is not None and resid_site != "output")
            else None
        )
        interp_kw: dict = {
            "prepared": prep,
            "defer_units": False,
            "return_hidden": ret_hid,
            "slim_cache": True,
            "inject_resid": self.inject_resid,
        }
        if mode == "resid_only":
            interp_kw["cache_layers"] = frozenset()
            if stop_site_arg is not None:
                interp_kw["stop_site"] = stop_site_arg
        elif mode == "writes_only":
            interp_kw["writes_only"] = True

        if can_reuse_prefix and resume_idx > 0:
            assert self.cur_run is not None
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
                **interp_kw,
            )
            layers_valid = (mode != "resid_only") and (resume_idx <= self.cur_layer_valid_upto + 1)
            if mode == "resid_only":
                # `interpret(..., cache_layers=frozenset())` clears `run.layers` for all layers
                # including prefix layers `< resume_idx`, so reset layer cache metadata unconditionally.
                self.cur_layer_valid_upto = -1
                self.cur_cache_mode = "resid_only"
            else:
                self.cur_cache_mode = mode if _rank[mode] < _rank.get(self.cur_cache_mode, 0) else self.cur_cache_mode
        else:
            self.cur_run = None
            self.cur_cache_mode = "none"
            self.cur_resid_valid_upto = -1
            self.cur_layer_valid_upto = -1
            self._br_bank_cache = None
            run = interpret(lst, self.x, **interp_kw)
            layers_valid = mode != "resid_only"
            self.cur_cache_mode = mode
        self.cur_run = run
        self.cur_resid_valid_upto = (
            self.order[stop_site_arg] if stop_site_arg is not None else self.order["output"]
        )
        if layers_valid:
            self.cur_layer_valid_upto = self.order["output"]
        if stop_site_arg is None:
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
        hf = self.cur_hidden.reshape(-1, self.cur_hidden.shape[-1]).float()
        n_tok = hf.shape[0]
        V = prep.reads.shape[0]
        dev = hf.device
        rh_f = self.ref_hidden.to(device=dev, dtype=torch.float32) if self.ref_hidden is not None else None
        v_chunk = 8192
        p_chunk = 1024
        if dev.type == "mps":
            sum_abs_f = 0.0
            max_abs_f = 0.0
            for v0 in range(0, V, v_chunk):
                v1 = min(V, v0 + v_chunk)
                Wc_f = prep.reads[v0:v1].detach().float()
                Wr_f = self._orig_W_U[v0:v1].detach().float() if rh_f is not None else None
                for s in range(0, n_tok, p_chunk):
                    e = min(n_tok, s + p_chunk)
                    lc = hf[s:e] @ Wc_f.T
                    rc = (
                        rh_f[s:e] @ Wr_f.T
                        if rh_f is not None
                        else self._ext_ref_logits[s:e, v0:v1].to(device=dev, dtype=torch.float32)
                    )
                    d_c = (lc - rc).abs()
                    sum_abs_f += float(d_c.sum().item())
                    max_abs_f = max(max_abs_f, float(d_c.max().item()))
                del Wc_f, Wr_f
            return sum_abs_f / float(n_tok * V), max_abs_f
        sum_abs = torch.zeros((), dtype=torch.float64, device=dev)
        max_abs = torch.zeros((), dtype=torch.float32, device=dev)
        for v0 in range(0, V, v_chunk):
            v1 = min(V, v0 + v_chunk)
            Wc_f = prep.reads[v0:v1].detach().float()
            Wr_f = self._orig_W_U[v0:v1].detach().float() if rh_f is not None else None
            for s in range(0, n_tok, p_chunk):
                e = min(n_tok, s + p_chunk)
                lc = hf[s:e] @ Wc_f.T
                rc = (
                    rh_f[s:e] @ Wr_f.T
                    if rh_f is not None
                    else self._ext_ref_logits[s:e, v0:v1].to(device=dev, dtype=torch.float32)
                )
                d_c = (lc - rc).abs()
                sum_abs += d_c.sum(dtype=torch.float64)
                max_abs = torch.maximum(max_abs, d_c.amax())
            del Wc_f, Wr_f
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
        if tkl is None or not (math.isfinite(mkl) and math.isfinite(tkl)):
            return False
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
            if not (math.isfinite(mkl) and math.isfinite(tkl)):
                return False
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        lg_f = lg.float() if lg.dtype in (torch.bfloat16, torch.float16) else lg
        if self.scalar:
            rmse = float((lg_f - self.ref_logits).pow(2).mean().sqrt().item())
            if not math.isfinite(rmse):
                self._last_metrics = (-float("inf"), None, None)
                return False
            sc = (1.0 if rmse <= 1e-12 else -float("inf")) if self.ref_sd <= 0 else (1.0 - rmse / self.ref_sd)
            self._last_metrics = (sc, None, None)
            if not math.isfinite(sc):
                return False
            if self.min_score is not None and sc < 1.0 - (1.0 - self.min_score) * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (sc, None, None), start_site, edit_layer, prep_c)
            return True

        if self.device.type != "cpu":
            # Batch both scalar readouts into a single GPU->CPU synchronization.
            lq = F.log_softmax(lg_f, dim=-1)
            ce = torch.where(self.ref_p > 0.0, self.ref_p * lq, 0.0).sum(dim=-1)
            per_pred = (self.ref_ent - ce).clamp_min(0.0).reshape(-1)
            mkl_t = per_pred.mean()
            tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
            mkl, tkl = (float(v) for v in torch.stack((mkl_t, tkl_t)).cpu().tolist())
            self._last_metrics = (None, mkl, tkl)
            if not (math.isfinite(mkl) and math.isfinite(tkl)):
                return False
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        lq = F.log_softmax(lg_f, dim=-1)
        ce = torch.where(self.ref_p == 0.0, 0.0, self.ref_p * lq).sum(dim=-1)
        per_pred = (self.ref_ent - ce).clamp_min(0.0).reshape(-1)
        mkl = float(per_pred.mean().item())
        if (not math.isfinite(mkl)) or (self.max_kl is not None and mkl > self.max_kl * frac):
            self._last_metrics = (None, mkl, None)
            return False
        if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
            self._last_metrics = (None, mkl, None)
            return False
        tkl = float(per_pred.topk(self.k_tail, sorted=False).values.mean().item())
        self._last_metrics = (None, mkl, tkl)
        if (not math.isfinite(tkl)) or (self.max_tail_kl is not None and tkl > self.max_tail_kl * frac):
            return False

        if cand is not None:
            self._last_ok = (cand, lg, False, (None, mkl, tkl), start_site, edit_layer, prep_c)
        return True

    def _patch_prep_io(self, prep: PreparedListing, cand: Listing) -> PreparedListing:
        """Shallow-patch changed IO tensors (`embed`, `pos`, `val_bias`, `reads`, `readout_router`)
        onto `prep` relative to `self.cur_lst` with zero layer weight re-uploads."""
        cur = self.cur_lst
        need_emb = cand.embed is not cur.embed
        need_pos = (cand.pos_embed != cur.pos_embed) or (cand.pos is not cur.pos)
        need_vb = cand.val_bias is not cur.val_bias
        if need_emb or need_pos or need_vb:
            embed_t = (
                prep.embed
                if not need_emb
                else torch.as_tensor(np.ascontiguousarray(cand.embed), dtype=self.dtype, device=self.device)
            )
            if not cand.pos_embed or cand.pos is None:
                pos_t = None
            elif not need_pos:
                pos_t = prep.pos
            else:
                pos_t = torch.as_tensor(np.ascontiguousarray(cand.pos), dtype=self.dtype, device=self.device)
            if cand.val_bias is None:
                vb_t = None
            elif not need_vb:
                vb_t = prep.val_bias
            else:
                vb_t = torch.as_tensor(np.ascontiguousarray(cand.val_bias), dtype=self.dtype, device=self.device)
            prep = replace(prep, embed=embed_t, pos=pos_t, val_bias=vb_t)
        if cand.reads is not cur.reads and hasattr(prep, "with_reads"):
            prep = prep.with_reads(cand.reads)
        if self._router_changed(cur, cand, "output") and hasattr(prep, "with_readout_router"):
            prep = prep.with_readout_router(cand.readout_router)
        return prep

    def check(
        self,
        cand: Listing,
        *,
        frac: float = 1.0,
        start_site: str | None = None,
        edit_layer: int | None = None,
        edit_layers: Mapping[int, str] | Iterable[int] | None = None,
        max_step_kl: float | None = None,
        r_init: torch.Tensor | None = None,
        br_init: tuple[list[torch.Tensor], torch.Tensor | None] | None = None,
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
            prep_c = self._patch_prep_io(base_prep.with_layers(edit_layers, cand, logits_only=True), cand)
        elif edit_layer is not None and cand.d == self.cur_lst.d:
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            prep_c = self._patch_prep_io(
                base_prep.with_layer(edit_layer, cand.layers[edit_layer], cand, part=part, logits_only=True),
                cand,
            )
        elif start_site == "output" and cand.d == self.cur_lst.d:
            base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
            reads_changed = cand.reads is not self.cur_lst.reads
            router_changed = self._router_changed(self.cur_lst, cand, "output")
            if (not reads_changed or hasattr(base_prep, "with_reads")) and (
                not router_changed or hasattr(base_prep, "with_readout_router")
            ):
                prep_c = self._patch_prep_io(base_prep, cand)
            elif self._chunked_kl:
                prep_c = prepare_listing(
                    cand,
                    device=self.device,
                    dtype=self.dtype,
                    logits_only=True,
                    reuse_io=self._io_ref if (self._io_ref is not None and cand.d == self._io_ref[0].d) else None,
                )
        elif cand.d == self.cur_lst.d and len(cand.layers) == len(self.cur_lst.layers):
            changed_ls = [
                i for i, (a, b) in enumerate(zip(cand.layers, self.cur_lst.layers)) if a is not b
            ]
            if len(changed_ls) <= max(1, len(cand.layers) // 2):
                # Incremental IO-only or few-layer+IO patch onto `ensure_prep(cur_lst)` so we never
                # fall through to a full 300M `prepare_listing` (2x VRAM overlap).
                base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
                prep_l = base_prep.with_layers(changed_ls, cand, logits_only=True) if changed_ls else base_prep
                prep_c = self._patch_prep_io(prep_l, cand)
            elif self._chunked_kl:
                prep_c = prepare_listing(
                    cand,
                    device=self.device,
                    dtype=self.dtype,
                    logits_only=True,
                    reuse_io=self._io_ref if (self._io_ref is not None and cand.d == self._io_ref[0].d) else None,
                )
        elif self._chunked_kl:
            prep_c = prepare_listing(
                cand,
                device=self.device,
                dtype=self.dtype,
                logits_only=True,
                reuse_io=self._io_ref if (self._io_ref is not None and cand.d == self._io_ref[0].d) else None,
            )

        # 0-layer output-only shortcut for large-vocab `_chunked_kl`: when ONLY `cand.reads` changed
        # and `cur_hidden` is already populated, evaluate directly on `self.cur_hidden` (0 layers).
        if (
            self._chunked_kl
            and start_site == "output"
            and self.cur_hidden is not None
            and cand.d == self.cur_lst.d
            and len(cand.layers) == len(self.cur_lst.layers)
            and not self._router_changed(self.cur_lst, cand, "output")
            and cand.embed is self.cur_lst.embed
            and cand.pos is self.cur_lst.pos
            and cand.pos_embed == self.cur_lst.pos_embed
            and cand.val_bias is self.cur_lst.val_bias
            and all(a is b for a, b in zip(cand.layers, self.cur_lst.layers))
        ):
            res = self.cur_hidden
        elif r_init is not None and start_site is not None and prep_c is not None:
            res = interpret(
                cand,
                self.x,
                r_init=r_init,
                start_site=start_site,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                inject_resid=self.inject_resid,
            ).logits
        elif br_init is not None and start_site is not None and prep_c is not None:
            res = interpret(
                cand,
                self.x,
                br_init=br_init,
                br_bank_cache=self._get_br_bank_cache(br_init[0]),
                start_site=start_site,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                inject_resid=self.inject_resid,
            ).logits
        elif can_resume:
            res = interpret(
                cand,
                self.x,
                base=self.cur_run,
                br_bank_cache=self._resume_br_cache(cand, start_site),
                start_site=start_site,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                dtype=self.dtype,
                device=self.device,
                inject_resid=self.inject_resid,
            ).logits
        elif prep_c is not None:
            # Release stale `_br_bank_cache` before a full start=0 run so two bank stacks don't overlap.
            self._br_bank_cache = None
            res = interpret(
                cand,
                self.x,
                logits_only=True,
                return_hidden=self._chunked_kl,
                prepared=prep_c,
                inject_resid=self.inject_resid,
            ).logits
        else:
            self._br_bank_cache = None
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

    def _get_br_bank_cache(
        self, banks: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """Build or reuse per-bank `[B, T]` FP32 `inv_rms` cache (~1 MiB at 300M instead of multi-GB stacks)."""
        if not (
            banks
            and all(b.device == self.device and b.dtype == self.dtype for b in banks)
            and all(b.shape[1] == banks[0].shape[1] for b in banks)
        ):
            return None
        key = tuple(id(b) for b in banks)
        cached = self._br_bank_cache
        if cached is not None and cached[0] == key:
            return cached[2]
        acc_dt = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
        prev_map = (
            {id(b_old): iv_old for b_old, iv_old in zip(cached[1], cached[2])}
            if cached is not None
            else {}
        )
        self._br_bank_cache = None
        cached = None
        inv_list: list[torch.Tensor] = []
        for b_t in banks:
            iv_hit = prev_map.get(id(b_t))
            if iv_hit is not None:
                inv_list.append(iv_hit)
            else:
                s_acc = b_t if b_t.dtype == acc_dt else b_t.to(acc_dt)
                inv_list.append(torch.rsqrt(s_acc.square().mean(dim=-1) + EPS))
        del prev_map
        self._br_bank_cache = (key, tuple(banks), inv_list)
        return inv_list

    def _resume_br_cache(self, cand: Listing, start_site: str | None) -> list[torch.Tensor] | None:
        if (
            cand.routing_block_size <= 0
            or start_site is None
            or self.cur_run is None
            or self.order[start_site] <= 0
            or start_site not in self.cur_run.br_state
        ):
            return None
        n_fin = self.cur_run.br_state[start_site][0]
        if n_fin <= 0 or any(k not in self.cur_run.br_banks for k in range(n_fin)):
            return None
        return self._get_br_bank_cache([self.cur_run.br_banks[k] for k in range(n_fin)])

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
        bank_cache = self._get_br_bank_cache(banks)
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
                br_bank_cache=self._resume_br_cache(cand, start_site),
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


def _get_run(
    ok_fn,
    lst: Listing,
    x: torch.Tensor,
    *,
    resid_site: str | None = None,
    cache_mode: str | None = None,
) -> Run:
    if isinstance(ok_fn, _BoundOk):
        return ok_fn.ev.ensure_run(lst, resid_site=resid_site, cache_mode=cache_mode)
    return interpret(lst, x)


def _to_like(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=ref.dtype, device=ref.device)


def scalar_score(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> float:
    """Scalar regression fidelity against reference outputs: `1 - RMSE/sd` across all output channels."""
    ref_v = ref_logits.float() if ref_logits.dtype in (torch.float16, torch.bfloat16) else ref_logits
    new_v = new_logits.float() if new_logits.dtype in (torch.float16, torch.bfloat16) else new_logits
    sd = float(ref_v.std(unbiased=False).item()) if ref_v.numel() > 1 else 0.0
    rmse = float((new_v - ref_v).pow(2).mean().sqrt().item())
    if not math.isfinite(rmse):
        return -float("inf")
    if sd <= 0:
        return 1.0 if rmse <= 1e-12 else -float("inf")
    return 1.0 - rmse / sd


def kl_divergence(ref_logits: torch.Tensor, new_logits: torch.Tensor, *, chunk: int = 512) -> tuple[float, float]:
    """Mean and worst-1% mean (`CVaR_99`) per-prediction `KL(p_ref || p_new)` in nats."""
    return _rslens_kl_stats(ref_logits, new_logits, tail_q=0.99, pos_chunk=chunk)


def default_cal_samples(cfg) -> int:
    """Default calibration batch size for `simplify`: 4096 for `readout="last"` (so CVaR_99
    averages >= 41 predictions) and 2048 for `readout="all"` (which already has 2048 * T)."""
    return 4096 if getattr(cfg, "readout", "all") == "last" else 2048


def _bisect_step_tol(n: int) -> int:
    """Relative bisection stopping tolerance for large pools (`N > 256`); strictly 1 for `N <= 256`."""
    return max(1, n // 128) if n > 256 else 1


def _accept_split_batch(
    items: list,
    try_batch,
    commit_batch,
    *,
    max_evals: int = 32,
) -> int:
    """Order-aware adaptive batch acceptance for cleanest-first sorted pools:
    1. Probes the full batch in 1 eval (commits all if clean).
    2. On failure, for small pools (`n <= 8`) splits exhaustively so every valid item is isolated.
    3. For larger pools (`n > 8`), probes the safest item `rem[0]`:
       - If `rem[0]` fails, immediately probes `rem[1:]` (commits `n - 1` items in 3 evals when
         only index `0` is bad), and exits in <= 5 evals if 3 safest items all fail.
       - Once `rem[0]` passes, binary-searches the longest passing prefix in `O(log n)` and
         continues on the remaining tail within `max_evals`.
    """
    rem = list(items)
    n = len(rem)
    if n == 0 or max_evals <= 0:
        return 0
    evals = 0
    accepted = 0

    evals += 1
    res = try_batch(rem)
    if res is not None:
        commit_batch(rem, res)
        return len(rem)
    if n == 1:
        return 0

    if n <= 8:
        q: deque[list] = deque([rem[: n // 2], rem[n // 2 :]])
        while q and evals < max_evals:
            sub = q.popleft()
            if not sub:
                continue
            evals += 1
            r_sub = try_batch(sub)
            if r_sub is not None:
                commit_batch(sub, r_sub)
                accepted += len(sub)
                continue
            if len(sub) > 1:
                mid = len(sub) // 2
                q.append(sub[:mid])
                q.append(sub[mid:])
        return accepted

    consec_head_miss = 0
    max_head_miss = 3
    while rem and evals < max_evals and consec_head_miss < max_head_miss:
        evals += 1
        r0 = try_batch(rem[:1])
        if r0 is None:
            consec_head_miss += 1
            rem = rem[1:]
            if not rem or evals >= max_evals:
                break
            if consec_head_miss == 1 and len(rem) > 1:
                evals += 1
                r_tail = try_batch(rem)
                if r_tail is not None:
                    commit_batch(rem, r_tail)
                    accepted += len(rem)
                    break
            continue

        consec_head_miss = 0
        commit_batch(rem[:1], r0)
        accepted += 1
        rem = rem[1:]
        if not rem or evals >= max_evals:
            break

        lo, hi = 1, len(rem)
        best_k = 0
        best_r = None
        while lo <= hi and evals < max_evals:
            mid = (lo + hi) // 2
            evals += 1
            r_mid = try_batch(rem[:mid])
            if r_mid is not None:
                best_k = mid
                best_r = r_mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best_k > 0 and best_r is not None:
            commit_batch(rem[:best_k], best_r)
            accepted += best_k
            rem = rem[best_k:]
        else:
            consec_head_miss += 1
            rem = rem[1:]

    return accepted


def _drop_tail_adaptive(
    n: int,
    try_keep_mask,
    *,
    min_keep: int = 0,
    step_tol: int | None = None,
    max_skip: int = 8,
    max_miss: int = 3,
):
    """Adaptive tail-probing + binary search + bounded skip-over over a RelP-ordered pool `0..n-1`
    (index 0 = most important, index `n - 1` = least important).

    Keeps O(1) cost (<= 4 evals) when nothing can drop, while surviving both tail cancelling pairs
    (probing `(n-2, n-1)` together if `n-1` fails) and individual RelP outliers (pinning failed tail
    items and resuming binary search on the remaining pool). Same algorithm at every scale `n`.
    """
    if n <= min_keep:
        return None, None
    st = _bisect_step_tol(n) if step_tol is None else max(1, int(step_tol))
    pinned = np.zeros(n, dtype=bool)
    n_pinned = 0
    tested_single_fail: set[int] = set()
    best_mask: np.ndarray | None = None
    best_res = None
    best_k = n

    def _prefix_mask(k: int) -> np.ndarray:
        m = pinned.copy()
        if k > 0:
            m[:k] = True
        return m

    search_hi = n - 1
    can_bisect = False

    if n - 1 >= min_keep:
        m1 = _prefix_mask(n - 1)
        r1 = try_keep_mask(m1)
        if r1 is not None:
            best_mask, best_res, best_k = m1, r1, n - 1
            search_hi = n - 2
            can_bisect = True
        else:
            tested_single_fail.add(n - 1)

    if not can_bisect and n - 2 >= min_keep:
        m2 = _prefix_mask(n - 2)
        r2 = try_keep_mask(m2)
        if r2 is not None:
            best_mask, best_res, best_k = m2, r2, n - 2
            search_hi = n - 3
            can_bisect = True

    if not can_bisect and n - 1 >= min_keep:
        pinned[n - 1] = True
        n_pinned = 1
        misses = 1
        idx = n - 2
        while idx >= max(0, min_keep - n_pinned) and misses < max_miss:
            m_try = _prefix_mask(idx)
            r_try = try_keep_mask(m_try)
            if r_try is not None:
                best_mask, best_res, best_k = m_try, r_try, idx
                search_hi = idx - 1
                can_bisect = True
                break
            tested_single_fail.add(idx)
            pinned[idx] = True
            n_pinned += 1
            misses += 1
            idx -= 1

    if can_bisect:
        eff_min = max(0, min_keep - n_pinned)
        lo, hi = eff_min, search_hi
        while (hi - lo + 1) >= st and lo <= hi:
            mid = (lo + hi) // 2
            if mid >= best_k:
                hi = mid - 1
                continue
            m_mid = _prefix_mask(mid)
            if int(m_mid.sum()) < min_keep:
                lo = mid + 1
                continue
            r_mid = try_keep_mask(m_mid)
            if r_mid is not None:
                best_mask, best_res, best_k = m_mid, r_mid, mid
                hi = mid - 1
            else:
                if mid == best_k - 1 and not pinned[mid]:
                    tested_single_fail.add(mid)
                lo = mid + 1

    if best_mask is not None and best_k > 0 and int(best_mask.sum()) > min_keep:
        cur_mask = best_mask.copy()
        n_skip = min(max_skip, best_k)
        consec_miss = 0
        skip_changed = False
        for idx_s in range(best_k - 1, best_k - 1 - n_skip, -1):
            if consec_miss >= max_miss or int(cur_mask.sum()) <= min_keep:
                break
            if not cur_mask[idx_s] or pinned[idx_s]:
                continue
            if idx_s == best_k - 1 and idx_s in tested_single_fail and not skip_changed:
                consec_miss += 1
                continue
            trial = cur_mask.copy()
            trial[idx_s] = False
            r_s = try_keep_mask(trial)
            if r_s is not None:
                cur_mask = trial
                best_mask, best_res = trial, r_s
                skip_changed = True
                consec_miss = 0
            else:
                consec_miss += 1

    return best_mask, best_res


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
                q_f = q_act.float() if q_act.dtype in (torch.bfloat16, torch.float16) else q_act
                q = (q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(q_act.dtype) * pl.gamma_sub
            k_act = F.silu((nr_a @ pl.W_k_sub.T).reshape(B, T, Hl, Kl))
            if Kl == D:
                k = F.rms_norm(k_act, (D,), None, EPS)
            else:
                k_f = k_act.float() if k_act.dtype in (torch.bfloat16, torch.float16) else k_act
                k = (k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(k_act.dtype)
            q_h = q.transpose(1, 2) if pl.B_is_eye else torch.matmul(q.transpose(1, 2), pl.B_sub)
            if (
                (
                    (dev.type == "cuda" and dt in (torch.bfloat16, torch.float16))
                    or (dev.type == "mps" and dt == torch.float32)
                )
                and not is_last_only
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
            output_final_state=False,
        )
    else:
        q = q_full[:, at]
        decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
        beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
        q_t = q.transpose(1, 2)
        if pl.B_is_eye:
            q_h = q_t
        else:
            B_q = pl.B_sub if pl.B_sub.dtype == q.dtype else pl.B_sub.to(q.dtype)
            q_h = torch.matmul(q_t, B_q)
        out_raw, _ = gdn_recurrence(
            q_h,
            k.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            beta.transpose(1, 2),
            scale=D**-0.5,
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
    if not _mixer_alive(ly) or not pl_l.mixer_alive:
        aw = r_a.new_zeros(B_n, Tq_n, d)
    elif not dirty_resid and run_cur is not None and "attn write" in run_cur.layers[l]:
        aw = run_cur.layers[l]["attn write"]
        if aw.device != ev.device or aw.dtype != ev.dtype:
            aw = aw.to(device=ev.device, dtype=ev.dtype)
    else:
        nr_a = F.rms_norm(r_a, (d,), None, EPS)
        _, aw = _step_attn_sublayer(ly, pl_l, r_a, nr_a, out, l)

    inj_a = ev._inject_post_attn(l, M, Tq_n)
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
    if (
        not ly.mlp[:, 2].any()
        or not pl_l.mlp_alive
        or pl_l.W_mlp_gu_sub is None
        or pl_l.W_mlp_d_sub is None
    ):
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


@torch.no_grad()
def _bgdn_layer_alpha_beta(
    ly: Layer,
    pl: PreparedLayer,
    r_a: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute full `[B, T, H]` `(alpha, beta)` for one bGDN layer from `r_a` (0 conv, 0 recurrence)."""
    B, T, d = r_a.shape
    H, D = ly.heads, ly.head_dim
    dev = r_a.device
    alpha_full = torch.ones((B, T, H), dtype=torch.float32, device=dev)
    beta_full = torch.zeros((B, T, H), dtype=torch.float32, device=dev)
    if not pl.mixer_alive or not pl.live_heads or pl.W_all_sub is None:
        return alpha_full, beta_full
    lh = pl.live_heads
    Hl = len(lh)
    HlD = Hl * D
    nr_a = F.rms_norm(r_a, (d,), None, EPS)
    W_ab = pl.W_all_sub[3 * HlD :]
    ab_lin = nr_a @ W_ab.T
    raw_a, raw_b = ab_lin.split((Hl, Hl), dim=-1)
    decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
    d_acc = decay.float() if decay.dtype in (torch.float16, torch.bfloat16) else decay
    b_acc = raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
    alpha_lh = d_acc.exp()
    beta_lh = 2.0 * torch.sigmoid(b_acc)
    if Hl == H:
        return alpha_lh, beta_lh
    alpha_full = torch.ones((B, T, H), dtype=alpha_lh.dtype, device=dev)
    beta_full = torch.zeros((B, T, H), dtype=beta_lh.dtype, device=dev)
    lh_t = torch.tensor(lh, dtype=torch.long, device=dev)
    alpha_full[:, :, lh_t] = alpha_lh
    beta_full[:, :, lh_t] = beta_lh
    return alpha_full, beta_full


@torch.no_grad()
def _layer_attn_cache(
    lst: Listing,
    pl: PreparedLayer,
    l: int,
    r_a: torch.Tensor,
    *,
    need_A: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute single-layer attention cache (`ov`, `attn write`, plus bGDN `o`/`alpha`/`beta`/`out_raw_e2`
    or bTGA `A`/`o` when `need_A=True`) for layer `l` from `r_a` without caching all `L` layers."""
    ly = lst.layers[l]
    B, T, d = r_a.shape
    H, D = ly.heads, ly.head_dim
    is_last_only = lst.readout == "last" and l == lst.n_layers - 1
    at = slice(-1, None) if is_last_only else slice(None)
    Tq = 1 if is_last_only else T
    dev, dt = r_a.device, r_a.dtype

    ov_full = r_a.new_zeros(B, Tq, H, D)
    write = r_a.new_zeros(B, Tq, d)
    if not _mixer_alive(ly) or not pl.mixer_alive or not pl.live_heads:
        out_d: dict[str, torch.Tensor] = {"ov": ov_full, "attn write": write}
        if ly.mixer == "btga" and need_A:
            if lst.causal:
                cm = causal_mask(T, dev)[at]
                A_u = torch.zeros((1, 1, Tq, T), dtype=dt, device=dev).masked_fill(cm, float("-inf")).softmax(-1)
            else:
                A_u = torch.full((1, 1, Tq, T), 1.0 / T, dtype=dt, device=dev)
            out_d["A"] = A_u.expand(B, H, Tq, T).contiguous()
            out_d["o"] = r_a.new_zeros(B, Tq, H, D)
        elif ly.mixer == "bgdn":
            out_d["o"] = r_a.new_zeros(B, Tq, H, D)
            out_d["alpha"] = torch.ones((B, T, H), dtype=torch.float32, device=dev)
            out_d["beta"] = torch.zeros((B, T, H), dtype=torch.float32, device=dev)
            out_d["out_raw_e2"] = torch.zeros((B, Tq, H), dtype=torch.float32, device=dev)
        return out_d

    nr_a = F.rms_norm(r_a, (d,), None, EPS)
    lh = pl.live_heads
    Hl = len(lh)
    lh_t = None if Hl == H else torch.tensor(lh, dtype=torch.long, device=dev)

    if ly.mixer == "btga":
        Ol = len(pl.live_ov_cols)
        g_pre = nr_a[:, at] @ pl.W_g_sub.T
        v = (nr_a @ pl.W_v_sub.T).reshape(B, T, Hl, Ol)
        A_full: torch.Tensor | None = None
        if pl.all_uniform:
            if lst.causal:
                if is_last_only:
                    o = v.mean(dim=1, keepdim=True)
                else:
                    inv_t = (1.0 / torch.arange(1, T + 1, device=dev, dtype=dt)).view(1, T, 1, 1)
                    o = v.cumsum(dim=1) * inv_t
            else:
                o = v.mean(dim=1, keepdim=True).expand(B, Tq, Hl, Ol)
            if need_A:
                if lst.causal:
                    cm = causal_mask(T, dev)[at]
                    A_u = torch.zeros((1, 1, Tq, T), dtype=dt, device=dev).masked_fill(cm, float("-inf")).softmax(-1)
                else:
                    A_u = torch.full((1, 1, Tq, T), 1.0 / T, dtype=dt, device=dev)
                A_full = A_u.expand(B, H, Tq, T).contiguous()
        else:
            Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
            q_act = F.silu((nr_a[:, at] @ pl.W_q_sub.T).reshape(B, Tq, Hl, Ql))
            if Ql == D:
                q = F.rms_norm(q_act, (D,), None, EPS) * pl.gamma_sub
            else:
                q_f = q_act.float() if q_act.dtype in (torch.bfloat16, torch.float16) else q_act
                q = (q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(q_act.dtype) * pl.gamma_sub
            k_act = F.silu((nr_a @ pl.W_k_sub.T).reshape(B, T, Hl, Kl))
            if Kl == D:
                k = F.rms_norm(k_act, (D,), None, EPS)
            else:
                k_f = k_act.float() if k_act.dtype in (torch.bfloat16, torch.float16) else k_act
                k = (k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)).to(k_act.dtype)
            q_h = q.transpose(1, 2) if pl.B_is_eye else torch.matmul(q.transpose(1, 2), pl.B_sub)
            if (
                (not need_A)
                and (
                    (dev.type == "cuda" and dt in (torch.bfloat16, torch.float16))
                    or (dev.type == "mps" and dt == torch.float32)
                )
                and not is_last_only
                and T >= 32
            ):
                o = F.scaled_dot_product_attention(
                    q_h, k.transpose(1, 2), v.transpose(1, 2), is_causal=lst.causal, scale=1.0 / math.sqrt(D)
                ).transpose(1, 2)
            else:
                scores = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                if lst.causal:
                    scores.masked_fill_(causal_mask(T, dev)[at], float("-inf"))
                A_lh = scores.softmax(-1)
                del scores
                o = torch.matmul(A_lh, v.transpose(1, 2)).transpose(1, 2)
                if need_A:
                    if Hl == H:
                        A_full = A_lh
                    else:
                        if lst.causal:
                            cm = causal_mask(T, dev)[at]
                            A_u = torch.zeros((1, 1, Tq, T), dtype=dt, device=dev).masked_fill(cm, float("-inf")).softmax(-1)
                        else:
                            A_u = torch.full((1, 1, Tq, T), 1.0 / T, dtype=dt, device=dev)
                        A_full = A_u.expand(B, H, Tq, T).clone()
                        assert lh_t is not None
                        A_full[:, lh_t] = A_lh
        act_flat = torch.sigmoid(g_pre) * o.reshape(B, Tq, Hl * Ol)
        write = act_flat @ pl.Wo_sub
        act_4d = act_flat.reshape(B, Tq, Hl, Ol)
        if Hl == H and Ol == D:
            ov_full = act_4d
        elif Ol == D:
            assert lh_t is not None
            ov_full[:, :, lh_t] = act_4d
        else:
            ov_cols_t = torch.tensor(pl.live_ov_cols, dtype=torch.long, device=dev)
            if Hl == H:
                ov_full[:, :, :, ov_cols_t] = act_4d
            else:
                for hi, h in enumerate(lh):
                    ov_full[:, :, h, ov_cols_t] = act_4d[:, :, hi]
        out_d = {"ov": ov_full, "attn write": write}
        if need_A:
            assert A_full is not None
            out_d["A"] = A_full
            o_full = r_a.new_zeros(B, Tq, H, D)
            if Hl == H and Ol == D:
                o_full = o
            elif Ol == D:
                assert lh_t is not None
                o_full[:, :, lh_t] = o
            else:
                ov_cols_t = torch.tensor(pl.live_ov_cols, dtype=torch.long, device=dev)
                if Hl == H:
                    o_full[:, :, :, ov_cols_t] = o
                else:
                    for hi, h in enumerate(lh):
                        o_full[:, :, h, ov_cols_t] = o[:, :, hi]
            out_d["o"] = o_full
        return out_d

    # bgdn
    HlD = Hl * D
    all_lin = nr_a @ pl.W_all_sub.T
    qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
    raw_a = raw_a.clone()
    raw_b = raw_b.clone()
    g_pre = nr_a[:, at] @ pl.W_g_sub.T
    q_full, k, v_act = fused_qkv_conv_silu_l2norm(qkv_lin, pl.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS)
    del all_lin, qkv_lin
    decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
    d_acc = decay.float() if decay.dtype in (torch.float16, torch.bfloat16) else decay
    b_acc = raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
    alpha_lh = d_acc.exp()
    beta_lh = 2.0 * torch.sigmoid(b_acc)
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
            output_final_state=False,
        )
    else:
        q = q_full[:, at]
        q_t = q.transpose(1, 2)
        if pl.B_is_eye:
            q_h = q_t
        else:
            B_q = pl.B_sub if pl.B_sub.dtype == q.dtype else pl.B_sub.to(q.dtype)
            q_h = torch.matmul(q_t, B_q)
        out_raw, _ = gdn_recurrence(
            q_h,
            k.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            beta_lh.transpose(1, 2),
            scale=D**-0.5,
            decay_h=decay.transpose(1, 2),
            b_logits=raw_b,
            raw_decay=raw_a,
            A_log=pl.A_log_sub,
            dt_bias=pl.dt_bias_sub,
            last_only=is_last_only,
        )
    out_raw_e2_lh = out_raw.float().square().sum(dim=-1)
    o_lh = F.rms_norm(out_raw, (D,), None, EPS)
    if o_lh.dtype != dt:
        o_lh = o_lh.to(dt)
    act_flat = torch.sigmoid(g_pre) * o_lh.reshape(B, Tq, HlD)
    write = act_flat @ pl.Wo_sub
    act_4d = act_flat.reshape(B, Tq, Hl, D)
    if Hl == H:
        ov_full = act_4d
        o_full = o_lh
        alpha_full = alpha_lh
        beta_full = beta_lh
        e2_full = out_raw_e2_lh
    else:
        assert lh_t is not None
        ov_full[:, :, lh_t] = act_4d
        o_full = r_a.new_zeros(B, Tq, H, D)
        o_full[:, :, lh_t] = o_lh
        alpha_full = torch.ones((B, T, H), dtype=alpha_lh.dtype, device=dev)
        alpha_full[:, :, lh_t] = alpha_lh
        beta_full = torch.zeros((B, T, H), dtype=beta_lh.dtype, device=dev)
        beta_full[:, :, lh_t] = beta_lh
        e2_full = torch.zeros((B, Tq, H), dtype=torch.float32, device=dev)
        e2_full[:, :, lh_t] = out_raw_e2_lh
    return {
        "ov": ov_full,
        "attn write": write,
        "o": o_full,
        "alpha": alpha_full,
        "beta": beta_full,
        "out_raw_e2": e2_full,
    }


def _get_layer_attn_cache(
    ok_fn,
    lst: Listing,
    x: torch.Tensor,
    l: int,
    *,
    need_A: bool = False,
) -> tuple[Run, dict[str, torch.Tensor]]:
    """Fetch `run` in `cache_mode='resid_only'` plus single-layer attention cache for layer `l`
    (never caching `[B, H, T, T]` `A` or `o`/`ov` across all `L` layers)."""
    if isinstance(ok_fn, _BoundOk):
        ev = ok_fn.ev
        site_a = f"L{l} attn"
        run = ev.ensure_run(lst, resid_site=site_a, cache_mode="resid_only")
        pl = ev.ensure_prep(lst, logits_only=True).layers[l]
        r_a = run.resid[site_a]
        if r_a.device != ev.device or r_a.dtype != ev.dtype:
            r_a = r_a.to(device=ev.device, dtype=ev.dtype)
        return run, _layer_attn_cache(lst, pl, l, r_a, need_A=need_A)
    run = interpret(lst, x)
    return run, run.layers[l]


