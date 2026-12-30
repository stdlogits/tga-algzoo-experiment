"""Shared RelP attribution engine for bTGA, Hybrid, and bGDN etaoin listings.

Used by both `frame.py` (RelP-weighted canonical frame discovery) and `simplify.py` (RelP-ordered
coarse and unit pruning).

Follows `neuron-lens`'s exact RelP derivative rules (`neuron_lens/rules.py`, arXiv:2508.21258) in
float64:
- **LN rule:** pre-sublayer residual RMSNorms hold their `rsqrt` constant (detached denominator) on
  feature paths (`v`, `mlp`, `q`/`k` pre-SiLU).
- **Identity rule:** every SiLU (MLP gate, bTGA Q/K, and bGDN post-conv Q/K/V) linearizes as
  `z * sigmoid(z).detach()`.
- **Half rule (`beta = 0.5`):** SwiGLU MLP (`SiLU(gate) * up`) passes half of each factor's change.
- **True derivative** on output gates, scalar/mixing weights, and score/head norms: both bTGA and
  bGDN output gates (`o * sigmoid(g)`) use the true product rule with true `sigmoid(g)` and read
  the true-derivative pre-sublayer RMSNorm (`_exact_norm(r)`, A1) so radial residual perturbations
  cannot leak spurious gradients into `W_gate`; bTGA Q/K
  RMSNorms (including pre-norm `qs`/`ks` denominator-ballast RelP), bilinear scores
  `q @ B_h @ k^T / sqrt(D)`, softmax attention weights, Block AttnRes router key RMSNorms, bGDN L2
  norms, the pre-sublayer RMSNorm feeding bGDN `a_read`/`b_read` (`_scores_norm`), the entire bGDN
  delta-rule recurrence (`q`, `k`, `v`, `alpha`, `beta`), and bGDN's per-head output RMSNorm.
  Keeping the true derivative on score/head norms cancels the spurious radial component introduced
  by the pre-sublayer LN rule and preserves denominator-ballast attribution.

Two pruning-specific choices sit on top of `neuron-lens`'s rules:
- The final RMSNorm before `W_U` keeps its exact derivative (+ `0.15 * logit_spread` for
  classification) so `W_U`-null-space temperature/entropy neurons receive nonzero attribution.
- Per-example attributions are aggregated with `RMS + 0.5 * CVaR_99` (top-1% mean) so rare-branch
  circuits are not drowned out by common-case noise.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from relp.ops import relp_bar_router, relp_half, relp_rms_norm, relp_silu
from relp.rules import HALF_RULE_BETA
from relp.spec import RouterSpec
from sprout.gdn_ops import causal_depthwise_conv, causal_mask, gdn_decay, gdn_recurrence, l2norm, should_use_fla_gdn

from tga_algzoo.etaoin.asm import EPS, Listing, PreparedListing
from tga_algzoo.runtime import configure_cuda_backend

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _tail_agg_lassq_kernel(
        x_ptr,
        out_ptr,
        B,
        N,
        stride_b,
        inv_B,
        ADD_HALF_MAX: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        row_ptr = x_ptr + offs.to(tl.int64)
        scale = tl.zeros((BLOCK_N,), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        has_nan = tl.zeros((BLOCK_N,), dtype=tl.int1)
        has_inf = tl.zeros((BLOCK_N,), dtype=tl.int1)
        for _ in range(B):
            v = tl.load(row_ptr, mask=mask, other=0.0).to(tl.float32)
            row_ptr += stride_b
            has_nan = has_nan | (v != v)  # noqa: PLR0124
            av = tl.abs(v)
            is_inf = av == float("inf")
            has_inf = has_inf | is_inf
            is_fin_pos = (av > 0.0) & (av < float("inf"))
            gt = is_fin_pos & (av > scale)
            safe_av = tl.where(gt, av, 1.0)
            safe_sc = tl.where(scale > 0.0, scale, 1.0)
            r_up = scale / safe_av
            r_dn = tl.where(is_fin_pos, av, 0.0) / safe_sc
            sum_sq = tl.where(
                gt,
                sum_sq * (r_up * r_up) + 1.0,
                tl.where(is_fin_pos & (scale > 0.0), sum_sq + r_dn * r_dn, sum_sq),
            )
            scale = tl.where(gt, av, scale)
        rms = tl.sqrt(sum_sq * inv_B) * scale
        res = rms + 0.5 * scale if ADD_HALF_MAX else rms
        res = tl.where(has_nan, float("nan"), tl.where(has_inf, float("inf"), res))
        tl.store(out_ptr + offs, res, mask=mask)


def _relp_norm(r: torch.Tensor) -> torch.Tensor:
    """RMSNorm under the LN rule: exact forward, detached rsqrt denominator."""
    return relp_rms_norm(r, None, eps=EPS, rules="relp")


def _exact_norm(r: torch.Tensor) -> torch.Tensor:
    """Exact RMSNorm (used at the final readout so W_U-null-space temperature units get grad)."""
    return relp_rms_norm(r, None, eps=EPS, rules="standard")


def _relp_silu(z: torch.Tensor) -> torch.Tensor:
    """SiLU under the identity rule: exact forward, derivative `sigmoid(z)`."""
    return relp_silu(z, rules="relp")


def _relp_half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise gate product under the half rule (`beta = 0.5`)."""
    return relp_half(a, b, beta=HALF_RULE_BETA, rules="relp")


def _topk_vals_dim0(pb: torch.Tensor, k: int, acc_dt: torch.dtype) -> torch.Tensor:
    """Return top-`k` values along batch dim 0 with coalesced transpose along `dim=-1`."""
    B = pb.shape[0]
    out_shape = pb.shape[1:]
    N = pb.numel() // max(1, B)
    if N <= 1:
        return pb.topk(k, dim=0, sorted=False).values.to(acc_dt)
    pb2 = pb.reshape(B, N)
    tile_n = max(1, (16 * 1024 * 1024) // max(1, B * pb.element_size()))
    if N <= tile_n:
        vals = pb2.transpose(0, 1).contiguous().topk(k, dim=-1, sorted=False).values.to(acc_dt)
        return vals.transpose(0, 1).contiguous().view(k, *out_shape)
    out = torch.empty((k, N), dtype=acc_dt, device=pb.device)
    for n0 in range(0, N, tile_n):
        n1 = min(N, n0 + tile_n)
        vals = pb2[:, n0:n1].transpose(0, 1).contiguous().topk(k, dim=-1, sorted=False).values.to(acc_dt)
        out[:, n0:n1] = vals.transpose(0, 1)
    return out.view(k, *out_shape)


def _topk_mean_dim0(pb: torch.Tensor, k: int, acc_dt: torch.dtype) -> torch.Tensor:
    """Mean of top-`k` values along batch dim 0 using coalesced transpose tiles."""
    B = pb.shape[0]
    out_shape = pb.shape[1:]
    N = pb.numel() // max(1, B)
    if N <= 1:
        return pb.topk(k, dim=0, sorted=False).values.to(acc_dt).mean(dim=0)
    pb2 = pb.reshape(B, N)
    tile_n = max(1, (16 * 1024 * 1024) // max(1, B * pb.element_size()))
    if N <= tile_n:
        return (
            pb2.transpose(0, 1)
            .contiguous()
            .topk(k, dim=-1, sorted=False)
            .values.to(acc_dt)
            .mean(dim=-1)
            .view(out_shape)
        )
    out = torch.empty(N, dtype=acc_dt, device=pb.device)
    for n0 in range(0, N, tile_n):
        n1 = min(N, n0 + tile_n)
        out[n0:n1] = (
            pb2[:, n0:n1]
            .transpose(0, 1)
            .contiguous()
            .topk(k, dim=-1, sorted=False)
            .values.to(acc_dt)
            .mean(dim=-1)
        )
    return out.view(out_shape)


def _tail_agg_tensor(per_batch: torch.Tensor) -> torch.Tensor:
    """On-device `RMS + 0.5 * CVaR_99` reduction over batch dimension 0 (returns a detached tensor)."""
    pb = per_batch.detach()
    acc_dt = torch.float32 if pb.dtype in (torch.float16, torch.bfloat16) else pb.dtype
    B = pb.shape[0]
    out_shape = pb.shape[1:]
    if B == 0:
        return torch.zeros(out_shape, dtype=acc_dt, device=pb.device)
    if B == 1:
        return pb[0].abs().to(acc_dt)

    k = max(1, math.ceil(0.01 * B)) if B > 4 else 0
    N = pb.numel() // B
    if N == 0:
        return torch.empty(out_shape, dtype=acc_dt, device=pb.device)

    # Fused 1-pass coalesced BLAS `lassq` Triton kernel on CUDA (zero FP32 intermediate, overflow-free)
    if pb.is_cuda and _HAS_TRITON and acc_dt == torch.float32 and N >= 512 and B <= 256:
        pb2 = pb.reshape(B, N)
        if pb2.stride(1) != 1:
            pb2 = pb2.contiguous()
        out_flat = torch.empty(N, dtype=torch.float32, device=pb.device)
        block_n = 256 if N >= 1024 else 128
        grid = ((N + block_n - 1) // block_n,)
        with torch.cuda.device(pb.device):
            _tail_agg_lassq_kernel[grid](
                pb2,
                out_flat,
                B,
                N,
                pb2.stride(0),
                1.0 / float(B),
                ADD_HALF_MAX=(k == 1),
                BLOCK_N=block_n,
            )
        res = out_flat.view(out_shape)
        if k > 1:
            return res + 0.5 * _topk_mean_dim0(pb.abs(), k, acc_dt)
        return res

    # Fast pure-PyTorch path (CPU / MPS / float64 / non-Triton / small-N large-B):
    # `vector_norm` reads bf16/fp16 directly into fp32 without materializing intermediate copies.
    rms = torch.linalg.vector_norm(pb, dim=0, dtype=acc_dt) * (1.0 / math.sqrt(B))
    pb_abs = pb.abs() if k >= 1 else None
    scale = pb_abs.amax(dim=0).to(acc_dt) if (k == 1 and pb_abs is not None) else None
    if acc_dt in (torch.float32, torch.float64) and bool(((~torch.isfinite(rms)) | (rms == 0)).any().item()):
        if pb_abs is None:
            pb_abs = pb.abs()
        if scale is None:
            scale = pb_abs.amax(dim=0).to(acc_dt)
        bad = torch.isfinite(scale) & ((~torch.isfinite(rms)) | ((scale > 0) & (rms == 0)))
        if bool(bad.any().item()):
            fin_pos = torch.isfinite(scale) & (scale > 0)
            s_nz = torch.where(fin_pos, scale, torch.ones_like(scale))
            scaled_pb = torch.where(
                fin_pos.unsqueeze(0),
                pb_abs.to(acc_dt) / s_nz.unsqueeze(0),
                torch.zeros_like(pb_abs, dtype=acc_dt),
            )
            rms_fb = scaled_pb.pow(2).mean(dim=0).sqrt() * scale
            rms = torch.where(bad, rms_fb, rms)

    if k == 0:
        return rms
    if k == 1:
        assert scale is not None
        return rms + 0.5 * scale
    assert pb_abs is not None
    return rms + 0.5 * _topk_mean_dim0(pb_abs, k, acc_dt)


def _tail_agg(per_batch: torch.Tensor) -> np.ndarray:
    """Aggregate per-example attribution `[B, ...]` combining RMS and top-1% mean (`CVaR_99`) so
    units firing strongly on rare (`<= 1%`) branches are not drowned out by common-case noise.

    Runs on-device with max-scaling so `pow(2)` never overflows float32 on CUDA/MPS and only the
    reduced tensor crosses device->host.
    """
    return _tail_agg_tensor(per_batch).cpu().to(torch.float64).numpy()


class _StreamingTailAgg:
    """Chunk-streaming equivalent of `_tail_agg` over batch dimension 0.

    Avoids materializing `[B, ...]` concatenations across chunks and reduces `topk` work by
    keeping only each chunk's top-`k` values (`k = ceil(0.01 * B)`). For `k == 1` (`4 < B <= 100`),
    skips `topk` completely because the running max `_scale` already is the exact top-1 value.
    """

    def __init__(self, total_B: int) -> None:
        self.total_B = total_B
        self.k = max(1, math.ceil(0.01 * total_B)) if total_B > 4 else 0
        self._scale: torch.Tensor | None = None
        self._sum_sq_scaled: torch.Tensor | None = None
        self._top_chunks: list[torch.Tensor] = []

    def update(self, chunk: torch.Tensor) -> None:
        pb = chunk.detach()
        acc_dt = torch.float32 if pb.dtype in (torch.float16, torch.bfloat16) else pb.dtype
        pb_abs = pb.abs().to(acc_dt)
        c_max = pb_abs.amax(dim=0)
        fin_pos_c = torch.isfinite(c_max) & (c_max > 0)
        s_c = torch.where(fin_pos_c, c_max, torch.ones_like(c_max))
        # Branchless overflow/underflow-proof scaled L2 norm (0 GPU->CPU syncs per call)
        scaled_norm = (pb_abs / s_c.unsqueeze(0)).square().sum(dim=0).sqrt()
        c_norm_scaled = torch.where(
            torch.isnan(c_max),
            c_max,
            torch.where(
                torch.isinf(c_max),
                torch.ones_like(scaled_norm),
                torch.where(fin_pos_c, scaled_norm, torch.zeros_like(scaled_norm)),
            ),
        )
        if self._scale is None:
            self._scale = c_max
            self._sum_sq_scaled = c_norm_scaled * c_norm_scaled
        else:
            new_scale = torch.maximum(self._scale, c_max)
            fin_pos_new = torch.isfinite(new_scale) & (new_scale > 0)
            inf_new = torch.isinf(new_scale)
            s_nz = torch.where(fin_pos_new, new_scale, torch.ones_like(new_scale))
            r_old = torch.where(
                inf_new,
                torch.where(torch.isinf(self._scale), torch.ones_like(c_norm_scaled), torch.zeros_like(c_norm_scaled)),
                torch.where(fin_pos_new, self._scale / s_nz, torch.zeros_like(c_norm_scaled)),
            )
            r_new = torch.where(
                inf_new,
                torch.where(torch.isinf(c_max), torch.ones_like(c_norm_scaled), torch.zeros_like(c_norm_scaled)),
                torch.where(fin_pos_new, c_norm_scaled * (c_max / s_nz), torch.zeros_like(c_norm_scaled)),
            )
            self._sum_sq_scaled = self._sum_sq_scaled * (r_old * r_old) + r_new * r_new
            self._scale = new_scale
        if self.k > 1:
            ck = min(self.k, pb.shape[0])
            self._top_chunks.append(_topk_vals_dim0(pb_abs, ck, acc_dt))

    def finalize_tensor(self) -> torch.Tensor:
        assert self._scale is not None and self._sum_sq_scaled is not None
        rms = (self._sum_sq_scaled / float(self.total_B)).sqrt() * self._scale
        if self.k == 1:
            return rms + 0.5 * self._scale
        if self.k > 1:
            merged = self._top_chunks[0] if len(self._top_chunks) == 1 else torch.cat(self._top_chunks, dim=0)
            top1 = (
                merged.mean(dim=0)
                if merged.shape[0] <= self.k
                else _topk_mean_dim0(merged, self.k, merged.dtype)
            )
            return rms + 0.5 * top1
        return rms

    def finalize(self) -> np.ndarray:
        return self.finalize_tensor().cpu().to(torch.float64).numpy()


def _relp_route_bank(
    sources: list[torch.Tensor],
    query: torch.Tensor,
    bias: torch.Tensor,
    *,
    return_weights: bool = False,
    retain_router_grads: bool = False,
):
    """Banked depth routing under RelP: true derivative on key RMSNorm & softmax, linear values."""
    if not return_weights and not retain_router_grads:
        return relp_bar_router(RouterSpec(query=query, bias=bias, eps=EPS), sources, rules="relp")
    values = torch.stack(sources, dim=0)
    acc_dt = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    v_acc = values.to(acc_dt)
    q_acc = query.to(acc_dt)
    dots = (v_acc * q_acc).sum(dim=-1)
    inv_rms = torch.rsqrt(v_acc.square().mean(dim=-1) + EPS)
    weights = (dots * inv_rms + bias.to(acc_dt)[:, None, None]).softmax(dim=0)
    if retain_router_grads:
        dots.retain_grad()
        weights.retain_grad()
    routed = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=0)
    if retain_router_grads:
        return routed, weights, dots, v_acc.detach(), inv_rms.detach(), q_acc.detach()
    return routed, weights.detach().to(values.dtype)


def _align_inject_resid(
    t: torch.Tensor,
    B: int,
    Tq: int,
    d: int,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    expand_br: bool = False,
) -> torch.Tensor:
    """Align a detached `inject_resid` contribution to `(B, Tq, d)` on `(dev, dtype)`."""
    out = t.detach()
    if out.device != dev or out.dtype != dtype:
        out = out.to(device=dev, dtype=dtype)
    if out.ndim == 1:
        out = out.view(1, 1, d)
    elif out.ndim == 2:
        out = out.unsqueeze(0)
    if out.ndim == 3:
        if out.shape[1] != Tq and Tq == 1:
            out = out[:, -1:]
        if expand_br and (out.shape[0] != B or out.shape[1] != Tq):
            out = out.expand(B, Tq, d)
    return out


def _slice_inject_resid(
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None,
    b0: int,
    b1: int,
    B: int,
) -> dict[tuple[int | None, str], torch.Tensor] | None:
    """Microbatch-slice `inject_resid` along batch dim 0 when matching full batch `B`."""
    if not inject_resid:
        return None
    out: dict[tuple[int | None, str], torch.Tensor] = {}
    for k, v in inject_resid.items():
        if v.ndim == 3 and int(v.shape[0]) == B and (b0 != 0 or b1 != B):
            out[k] = v[b0:b1]
        else:
            out[k] = v
    return out


@torch.no_grad()
def _compute_C_U(W_U_t: torch.Tensor, acc_dt: torch.dtype, chunk_rows: int = 4096) -> torch.Tensor:
    """Compute readout covariance `C_U = (1/V) (W - mu)^T (W - mu)` in row chunks (~16 MB peak)."""
    V, d = W_U_t.shape
    dev = W_U_t.device
    mu = torch.zeros(d, dtype=acc_dt, device=dev)
    for r0 in range(0, V, chunk_rows):
        mu.add_(W_U_t[r0 : r0 + chunk_rows].to(acc_dt).sum(dim=0))
    mu.mul_(1.0 / float(V))
    C_U = torch.zeros((d, d), dtype=acc_dt, device=dev)
    for r0 in range(0, V, chunk_rows):
        w_c = W_U_t[r0 : r0 + chunk_rows].to(acc_dt) - mu
        C_U.addmm_(w_c.T, w_c)
    C_U.mul_(1.0 / float(V))
    return C_U


@torch.no_grad()
def _get_cached_C_U(
    W_U_t: torch.Tensor,
    acc_dt: torch.dtype,
    prepared: PreparedListing | None = None,
) -> torch.Tensor:
    """Return `C_U`, caching on `prepared._relp_C_U_cache` whenever `W_U_t` matches `prepared.reads`."""
    if (
        prepared is not None
        and int(W_U_t.data_ptr()) == int(prepared.reads.data_ptr())
        and W_U_t.shape == prepared.reads.shape
        and W_U_t.dtype == prepared.reads.dtype
        and W_U_t.device == prepared.reads.device
    ):
        cache = getattr(prepared, "_relp_C_U_cache", None)
        if cache is None:
            cache = {}
            prepared._relp_C_U_cache = cache
        key = (int(prepared.reads.data_ptr()), int(prepared.reads._version), str(acc_dt), str(W_U_t.device))
        cached = cache.get(key)
        if cached is not None:
            return cached
        C_U = _compute_C_U(W_U_t, acc_dt)
        cache[key] = C_U
        return C_U
    return _compute_C_U(W_U_t, acc_dt)


def _conv_tap_attribution(
    x_lin: torch.Tensor,
    g_pre: torch.Tensor,
    w_conv: torch.Tensor,
    Hl: int,
    D: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact unsigned per-tap bGDN conv attribution `[B, Hl, D, K]` for `(q_conv, k_conv, v_conv)`."""
    B, T, C3 = g_pre.shape
    acc_dt = torch.float32 if g_pre.dtype in (torch.float16, torch.bfloat16) else g_pre.dtype
    x_acc = x_lin.to(acc_dt)
    g_acc = g_pre.to(acc_dt)
    w_acc = w_conv.to(acc_dt)
    K_c = w_acc.shape[-1]
    tap_b = torch.zeros((B, C3, K_c), dtype=acc_dt, device=g_pre.device)
    for k_idx in range(K_c):
        lag = K_c - 1 - k_idx
        if lag == 0:
            s_t = (x_acc * g_acc).abs().sum(dim=1)
        elif lag < T:
            s_t = (x_acc[:, : T - lag, :] * g_acc[:, lag:, :]).abs().sum(dim=1)
        else:
            continue
        tap_b[:, :, k_idx] = s_t * w_acc[:, k_idx].abs().unsqueeze(0)
    qc_b, kc_b, vc_b = tap_b.view(B, 3, Hl, D, K_c).unbind(dim=1)
    return qc_b, kc_b, vc_b


def _estimate_relp_bytes_per_sample(
    lst: Listing,
    T: int,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> int:
    """Estimate actual autograd saved-tensor + retained-grad memory per batch element for microbatch
    sizing (including FP32 saved tensors under BF16/FP16, Block AttnRes `O(L^2 / K_br)` router
    stacks, and non-FLA WY recurrence intermediates)."""
    elem = torch.empty((), dtype=dtype).element_size()
    acc_elem = 4 if dtype in (torch.bfloat16, torch.float16) else elem
    d, M = lst.d, lst.mlp_dim
    use_sdpa = (
        device is not None
        and T >= 32
        and (
            (device.type == "cuda" and dtype in (torch.bfloat16, torch.float16))
            or (device.type == "mps" and dtype == torch.float32)
        )
    )
    total_bytes = 0
    K_br = lst.routing_block_size
    n_banks = 1
    for l_i, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        hd = H * D
        if ly.mixer == "btga":
            # Saved activations + retained grads (native + FP32 phi/norm intermediates)
            total_bytes += (14 * T * hd) * elem + (6 * T * hd) * acc_elem
            if not use_sdpa:
                total_bytes += (4 * H * T * T) * acc_elem
        else:
            # bGDN: saved conv/silu/l2norm/out_raw + retained grads (mostly FP32 phi/l2norm/rms)
            total_bytes += (18 * T * hd) * elem + (14 * T * hd) * acc_elem
            use_fla = (
                device is not None
                and dtype != torch.float64
                and should_use_fla_gdn(device, T, D)
            )
            if not use_fla:
                # `gdn_recurrence_wy` saves ~39 * T * hd FP32 chunk factors per layer
                total_bytes += (40 * T * hd) * acc_elem
        # MLP (relp_silu FP32 phi + gate/up/act + grads) + layer residual stream
        total_bytes += (6 * T * M + 4 * T * d) * elem + (4 * T * M) * acc_elem
        if K_br > 0:
            opens = (l_i % K_br) == 0
            s_attn = n_banks + (0 if opens else 1)
            if s_attn >= 2 and ly.attn_router is not None:
                total_bytes += s_attn * T * d * acc_elem
            if M > 0 and ly.mlp_router is not None:
                total_bytes += (n_banks + 1) * T * d * acc_elem
            if (l_i + 1) % K_br == 0 or l_i == lst.n_layers - 1:
                n_banks += 1
    if K_br > 0 and lst.readout_router is not None and n_banks >= 2:
        total_bytes += n_banks * T * d * acc_elem
    return max(1, total_bytes)


@torch.enable_grad()
def _relp_pass(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    collect_trace: bool = False,
    need_logits: bool = True,
    need_preds: bool = False,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
    prepared: PreparedListing | None = None,
    precomputed_C_U: torch.Tensor | None = None,
    precomputed_W_U: torch.Tensor | None = None,
    stream_state: dict | None = None,
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None = None,
) -> tuple[dict[str, np.ndarray], dict | None]:
    if any(ly.mixer == "bkda" for ly in lst.layers):
        raise NotImplementedError("relp_attribution does not yet support bkda layers")
    if prepared is not None and device is None:
        dev = prepared.device
    else:
        dev = x.device if device is None else torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    if dtype is None:
        if prepared is not None:
            dtype = prepared.dtype
        else:
            dtype = torch.float32 if dev.type == "mps" else torch.float64
    elif dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    if x.device != dev:
        x = x.to(dev)
    use_prep = prepared is not None and prepared.device == dev and prepared.dtype == dtype

    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=dev)
    B, T = x.shape
    L, d, M = lst.n_layers, lst.d, lst.mlp_dim
    max_H = max((ly.heads for ly in lst.layers), default=lst.heads)
    max_D = max((ly.head_dim for ly in lst.layers), default=lst.head_dim)
    max_K = max(
        (ly.q_conv.shape[-1] for ly in lst.layers if ly.mixer == "bgdn" and ly.q_conv is not None),
        default=0,
    )
    last = lst.readout == "last"
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    causal = causal_mask(T, dev) if lst.causal else None
    every = slice(None)

    W_U_t = precomputed_W_U if precomputed_W_U is not None else (prepared.reads if use_prep else T_(lst.reads))
    V = W_U_t.shape[0]
    acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
    need_C_U = (target_site is None) and (target_tokens is None) and (not scalar) and (V > 1)
    C_U = precomputed_C_U
    if need_C_U and C_U is None:
        C_U = _get_cached_C_U(W_U_t, acc_dt, prepared=prepared)

    emb_writes: dict[str, torch.Tensor] = {}
    emb_t = prepared.embed if use_prep else T_(lst.embed)
    if lst.vocab is not None:
        w_tok = emb_t[x]
        r = w_tok
        if collect_trace:
            emb_writes["token"] = w_tok.detach()
    else:
        w_x = x.to(dtype)[..., None] * emb_t[0]
        r = w_x
        if collect_trace:
            emb_writes["x"] = w_x.detach()
    if lst.val_bias is not None:
        vb_t = prepared.val_bias if (use_prep and prepared.val_bias is not None) else T_(lst.val_bias)
        r = r + vb_t
        if collect_trace and bool(vb_t.any().item()):
            emb_writes["bias"] = vb_t.detach().view(1, 1, d).expand(B, T, d)
    if lst.pos_embed:
        pos_t = prepared.pos if (use_prep and prepared.pos is not None) else T_(lst.pos)
        w_pos = pos_t[:T].unsqueeze(0).expand(B, T, d)
        r = r + w_pos
        if collect_trace:
            emb_writes["pos"] = w_pos.detach()
    r = r.requires_grad_(True)

    q_list: list[torch.Tensor | None] = []
    qs_list: list[torch.Tensor | None] = []
    qr_list: list[torch.Tensor | None] = []
    k_list: list[torch.Tensor | None] = []
    ks_list: list[torch.Tensor | None] = []
    a_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    b_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    conv_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    ov_acts: list[torch.Tensor | None] = []
    out_raw_list: list[torch.Tensor | None] = []
    mlp_acts: list[torch.Tensor | None] = []
    live_heads_per_layer: list[list[int]] = []
    live_mlp_per_layer: list[list[int]] = []
    layer_traces: list[dict] = []
    attn_rt_refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    mlp_rt_refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    ro_rt_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    zooid_r: torch.Tensor | None = None

    bank_sources: list[torch.Tensor] = [r] if use_br else []
    cell_partial: torch.Tensor | None = None

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        pl = prepared.layers[l] if use_prep else None
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        opens = use_br and (l % K_br == 0)
        rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        attn_rw_t: torch.Tensor | None = None
        attn_rt_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
            if ly.attn_router is not None:
                rq = pl.attn_router_q if (pl is not None and pl.attn_router_q is not None) else T_(ly.attn_router[0])
                rb = pl.attn_router_b if (pl is not None and pl.attn_router_b is not None) else torch.as_tensor(ly.attn_router[1], dtype=rt_b_dt, device=dev)
                if collect_trace:
                    r, attn_w_live, attn_dots_live, attn_v_det, attn_inv_rms, attn_rq_acc = _relp_route_bank(
                        attn_srcs, rq, rb, retain_router_grads=True
                    )
                    attn_rw_t = attn_w_live.detach().to(dtype)
                    attn_rt_ref = (attn_w_live, attn_dots_live, attn_v_det, attn_inv_rms, attn_rq_acc)
                else:
                    r = _relp_route_bank(attn_srcs, rq, rb)
            else:
                r = sum(attn_srcs[1:], attn_srcs[0])
            if target_site is not None and l == target_site[0] + 1:
                zooid_r = r
        attn_rt_refs.append(attn_rt_ref)

        lh = list(pl.live_heads) if pl is not None else [h for h in range(H) if ly.ov[h, :, 2].any()]
        live_heads_per_layer.append(lh)
        lt: dict = {"mixer": ly.mixer, "lh": lh, "at": at} if collect_trace else {}
        if collect_trace and attn_rw_t is not None:
            lt["attn_rw"] = attn_rw_t
        attn_write_br: torch.Tensor | None = None
        if not lh:
            q_list.append(None)
            qs_list.append(None)
            qr_list.append(None)
            k_list.append(None)
            ks_list.append(None)
            a_list.append(None)
            b_list.append(None)
            conv_list.append(None)
            ov_acts.append(None)
            out_raw_list.append(None)
            r = r[:, at]
        else:
            Hl = len(lh)
            HlD = Hl * D
            inv_rms_a = torch.rsqrt(r.detach().to(acc_dt).pow(2).mean(-1, keepdim=True) + EPS)
            nr = (r.to(acc_dt) * inv_rms_a).to(dtype) if dtype != acc_dt else (r * inv_rms_a)
            if collect_trace:
                lt["inv_rms_attn"] = inv_rms_a
                lt["r_attn"] = r.detach()

            if ly.mixer == "btga":
                if (
                    pl is not None
                    and Hl == H
                    and pl.W_qg is not None
                    and pl.W_kv is not None
                    and pl.gamma is not None
                    and pl.B is not None
                    and pl.Wo is not None
                ):
                    W_q, W_g = pl.W_qg.split(HlD, dim=0)
                    gamma_t = pl.gamma
                    B_mat = pl.B
                    Wo_t = pl.Wo
                    k_pre_f, v_f = (nr @ pl.W_kv.T).split(HlD, dim=-1)
                elif (
                    pl is not None
                    and not pl.all_uniform
                    and len(pl.live_q_cols) == D
                    and len(pl.live_k_cols) == D
                    and len(pl.live_ov_cols) == D
                    and pl.W_q_sub is not None
                    and pl.W_g_sub is not None
                    and pl.W_k_sub is not None
                    and pl.W_v_sub is not None
                    and pl.gamma_sub is not None
                    and pl.B_sub is not None
                    and pl.Wo_sub is not None
                ):
                    W_q = pl.W_q_sub
                    W_g = pl.W_g_sub
                    gamma_t = pl.gamma_sub
                    B_mat = pl.B_sub
                    Wo_t = pl.Wo_sub
                    k_pre_f = nr @ pl.W_k_sub.T
                    v_f = nr @ pl.W_v_sub.T
                else:
                    btga_cache = stream_state.setdefault("btga_w", {}) if stream_state is not None else None
                    cached_w = btga_cache.get(l) if btga_cache is not None else None
                    if cached_w is not None:
                        W_q, W_g, W_kv, gamma_t, B_mat, Wo_t = cached_w
                    else:
                        W_q = T_(ly.q[lh].reshape(HlD, d))
                        W_g = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                        W_kv = T_(np.concatenate([ly.k[lh].reshape(HlD, d), ly.ov[lh, :, 1].reshape(HlD, d)], axis=0))
                        gamma_t = T_(ly.gamma[lh])
                        B_mat = T_(ly.B[lh])
                        Wo_t = T_(ly.ov[lh, :, 2].reshape(HlD, d))
                        if btga_cache is not None:
                            btga_cache[l] = (W_q, W_g, W_kv, gamma_t, B_mat, Wo_t)
                    k_pre_f, v_f = (nr @ W_kv.T).split(HlD, dim=-1)
                q_pre_f = nr[:, at] @ W_q.T
                nr_g = _exact_norm(r[:, at])
                g_pre = nr_g @ W_g.T
                if collect_trace:
                    lt["nr_exact"] = nr_g.detach()
                    q_pre_f.retain_grad()
                    k_pre_f.retain_grad()
                    v_f.retain_grad()
                    g_pre.retain_grad()
                q_pre = q_pre_f.reshape(B, Tq, Hl, D)
                k_pre = k_pre_f.reshape(B, T, Hl, D)
                qs, ks = _relp_silu(q_pre), _relp_silu(k_pre)
                qs.retain_grad()
                ks.retain_grad()
                # Q/K norms keep their true derivative (neuron-lens: include_qk_norms=False)
                qs_acc = qs.to(acc_dt) if dtype != acc_dt else qs
                ks_acc = ks.to(acc_dt) if dtype != acc_dt else ks
                q = (qs_acc * torch.rsqrt(qs_acc.pow(2).mean(-1, keepdim=True) + EPS)).to(dtype) * gamma_t
                k = (ks_acc * torch.rsqrt(ks_acc.pow(2).mean(-1, keepdim=True) + EPS)).to(dtype)
                q.retain_grad()
                k.retain_grad()

                # Bilinear scores and softmax keep their true derivative (promoted to acc_dt for FP16/BF16 stability)
                q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                q_routed_h.retain_grad()
                v = v_f.reshape(B, T, Hl, D)
                g = torch.sigmoid(g_pre)
                if (
                    (not collect_trace)
                    and (not is_last_only)
                    and T >= 32
                    and (
                        (dev.type == "cuda" and dtype in (torch.bfloat16, torch.float16))
                        or (dev.type == "mps" and dtype == torch.float32)
                    )
                ):
                    o_h = F.scaled_dot_product_attention(
                        q_routed_h,
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        is_causal=lst.causal,
                        scale=1.0 / math.sqrt(D),
                    ).transpose(1, 2)
                else:
                    scores = torch.matmul(q_routed_h.to(acc_dt), k.to(acc_dt).permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                    if lst.causal:
                        scores = scores.masked_fill(causal[at], float("-inf"))
                    A = scores.softmax(-1).to(dtype)
                    o_h = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2)
                o = o_h.reshape(B, Tq, HlD)
                act_ov = o * g
                act_ov.retain_grad()

                q_list.append(q)
                qs_list.append(qs)
                qr_list.append(q_routed_h)
                k_list.append(k)
                ks_list.append(ks)
                a_list.append(None)
                b_list.append(None)
                conv_list.append(None)
                ov_acts.append(act_ov)
                out_raw_list.append(None)
                if collect_trace:
                    lt.update({
                        "q_pre": q_pre_f,
                        "k_pre": k_pre_f,
                        "v_pre": v_f,
                        "g_pre": g_pre,
                        "A": A.detach(),
                        "v": v.detach(),
                        "o": o_h.detach(),
                        "sig_g": g.detach().reshape(B, Tq, Hl, D),
                        "B_mat": B_mat.detach(),
                    })
                attn_write_br = act_ov @ Wo_t
                r = r[:, at] + attn_write_br
            else:  # bgdn
                decay_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                if (
                    pl is not None
                    and pl.W_all_sub is not None
                    and pl.W_g_sub is not None
                    and pl.qkv_conv_sub is not None
                    and pl.A_log_sub is not None
                    and pl.dt_bias_sub is not None
                    and pl.Wo_sub is not None
                    and pl.B_sub is not None
                ):
                    W_all = pl.W_all_sub
                    W_g = pl.W_g_sub
                    qkv_conv = pl.qkv_conv_sub
                    A_log_t = pl.A_log_sub
                    dt_bias_t = pl.dt_bias_sub
                    Wo_t = pl.Wo_sub
                    B_mat = pl.B_sub
                else:
                    W_all = T_(
                        np.concatenate(
                            [
                                ly.q[lh].reshape(HlD, d),
                                ly.k[lh].reshape(HlD, d),
                                ly.ov[lh, :, 1].reshape(HlD, d),
                                ly.a_read[lh],
                                ly.b_read[lh],
                            ],
                            axis=0,
                        )
                    )
                    W_g = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                    qkv_conv = T_(
                        np.concatenate(
                            [
                                ly.q_conv[lh].reshape(HlD, lst.conv_size),
                                ly.k_conv[lh].reshape(HlD, lst.conv_size),
                                ly.v_conv[lh].reshape(HlD, lst.conv_size),
                            ],
                            axis=0,
                        )
                    )
                    A_log_t = torch.as_tensor(np.ascontiguousarray(ly.A_log[lh]), dtype=decay_dt, device=dev)
                    dt_bias_t = torch.as_tensor(np.ascontiguousarray(ly.dt_bias[lh]), dtype=decay_dt, device=dev)
                    Wo_t = T_(ly.ov[lh, :, 2].reshape(HlD, d))
                    B_mat = T_(ly.B[lh])

                # Feature/normed paths (`q`, `k`, `v`) read LN-rule `nr`; un-normed mixing
                # controls (`a_read`, `b_read`, output gate `g`) read true-derivative
                # `_exact_norm(r)` (`_scores_norm`) so radial residual perturbations cannot leak
                # spurious gradients into `alpha`/`beta`/`W_gate`.
                qkv_lin = nr @ W_all[: 3 * HlD].T
                nr_scores = _exact_norm(r)
                raw_a, raw_b = (nr_scores @ W_all[3 * HlD :].T).split((Hl, Hl), dim=-1)
                g_pre = nr_scores[:, at] @ W_g.T
                if collect_trace:
                    lt["nr_exact"] = nr_scores.detach()
                    qkv_lin.retain_grad()
                    raw_a.retain_grad()
                    raw_b.retain_grad()
                    g_pre.retain_grad()

                qkv_pre = causal_depthwise_conv(qkv_lin, qkv_conv)
                qkv_pre.retain_grad()
                q_act, k_act, v_act = _relp_silu(qkv_pre).split(HlD, dim=-1)
                q_act = q_act.reshape(B, T, Hl, D)
                k_act = k_act.reshape(B, T, Hl, D)
                v_act = v_act.reshape(B, T, Hl, D)

                # L2 norms, alpha/beta, and the delta-rule recurrence keep their true derivative
                q_full = l2norm(q_act, eps=EPS)
                k = l2norm(k_act, eps=EPS)
                q = q_full[:, at]
                q.retain_grad()
                k.retain_grad()

                decay = gdn_decay(raw_a, A_log_t, dt_bias_t)
                decay.retain_grad()
                alpha = decay.exp()
                raw_b_f = raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                raw_b_f.retain_grad()
                beta = 2.0 * torch.sigmoid(raw_b_f)
                alpha.retain_grad()
                beta.retain_grad()

                q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                q_routed_h.retain_grad()
                q_h = q_routed_h * (D ** -0.5)
                out_raw, _ = gdn_recurrence(
                    q_h, k.transpose(1, 2), v_act.transpose(1, 2),
                    alpha.transpose(1, 2), beta.transpose(1, 2),
                    decay_h=decay.transpose(1, 2),
                    b_logits=raw_b_f,
                    last_only=is_last_only,
                )
                # Output RMSNorm keeps its exact derivative (rotation-invariant in the privileged
                # head-channel basis, matching Q/K norms) so denominator-ballast OV channels receive
                # exact RelP; output gate takes the true product rule with true sigmoid.
                out_raw.retain_grad()
                o = F.rms_norm(out_raw.to(acc_dt), (D,), None, EPS)
                if o.dtype != dtype:
                    o = o.to(dtype)
                g = torch.sigmoid(g_pre)
                act_ov = o.reshape(B, Tq, HlD) * g
                act_ov.retain_grad()

                q_list.append(q)
                qs_list.append(None)
                qr_list.append(q_routed_h)
                k_list.append(k)
                ks_list.append(None)
                a_list.append((alpha, decay))
                b_list.append((beta, raw_b_f))
                conv_list.append((qkv_lin.detach(), qkv_pre, qkv_conv.detach()))
                ov_acts.append(act_ov)
                out_raw_list.append(out_raw)
                if collect_trace:
                    inv_rms_o = torch.rsqrt(out_raw.detach().to(acc_dt).pow(2).mean(-1, keepdim=True) + EPS)
                    lt.update({
                        "qkv_lin": qkv_lin,
                        "raw_a": raw_a,
                        "raw_b": raw_b,
                        "g_pre": g_pre,
                        "v_act": v_act.detach(),
                        "alpha": alpha.detach(),
                        "decay": decay.detach(),
                        "beta": beta.detach(),
                        "inv_rms_o": inv_rms_o,
                        "sig_g": g.detach().reshape(B, Tq, Hl, D),
                        "B_mat": B_mat.detach(),
                        "is_last_only": is_last_only,
                    })
                attn_write_br = act_ov @ Wo_t
                r = r[:, at] + attn_write_br

        if inject_resid and (l, "attn") in inject_resid:
            inj_a = _align_inject_resid(inject_resid[(l, "attn")], B, Tq, d, dev, dtype, expand_br=use_br)
            attn_write_br = inj_a if attn_write_br is None else (attn_write_br + inj_a)
            if not use_br:
                r = r + inj_a

        mlp_rt_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r)
            cell_partial = aw if opens else cell_partial[:, at] + aw
            mlp_srcs = [*[s[:, at] for s in bank_sources], cell_partial]
            if ly.mlp_router is not None:
                rq = pl.mlp_router_q if (pl is not None and pl.mlp_router_q is not None) else T_(ly.mlp_router[0])
                rb = pl.mlp_router_b if (pl is not None and pl.mlp_router_b is not None) else torch.as_tensor(ly.mlp_router[1], dtype=rt_b_dt, device=dev)
                if collect_trace:
                    r, mlp_w_live, mlp_dots_live, mlp_v_det, mlp_inv_rms, mlp_rq_acc = _relp_route_bank(
                        mlp_srcs, rq, rb, retain_router_grads=True
                    )
                    lt["mlp_rw"] = mlp_w_live.detach().to(dtype)
                    mlp_rt_ref = (mlp_w_live, mlp_dots_live, mlp_v_det, mlp_inv_rms, mlp_rq_acc)
                else:
                    r = _relp_route_bank(mlp_srcs, rq, rb)
            else:
                r = sum(mlp_srcs[1:], mlp_srcs[0])
        mlp_rt_refs.append(mlp_rt_ref)

        mlp_write_br: torch.Tensor | None = None
        lm = (
            list(pl.live_mlp)
            if (pl is not None and M > 0)
            else (np.flatnonzero(ly.mlp[:, 2].any(axis=-1)).tolist() if M > 0 else [])
        )
        live_mlp_per_layer.append(lm)
        if M > 0 and lm:
            Ml = len(lm)
            inv_rms_m = torch.rsqrt(r.detach().to(acc_dt).pow(2).mean(-1, keepdim=True) + EPS)
            nrm = (r.to(acc_dt) * inv_rms_m).to(dtype) if dtype != acc_dt else (r * inv_rms_m)
            if pl is not None and pl.W_mlp_gu_sub is not None and pl.W_mlp_d_sub is not None:
                W_gu = pl.W_mlp_gu_sub
                W_d = pl.W_mlp_d_sub
            elif Ml < M:
                W_gu = T_(ly.mlp[lm, :2].transpose(1, 0, 2).reshape(2 * Ml, d))
                W_d = T_(ly.mlp[lm, 2])
            else:
                W_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
                W_d = T_(ly.mlp[:, 2])
            g_m, u_m = (nrm @ W_gu.T).split(Ml, dim=-1)
            if collect_trace:
                g_m.retain_grad()
                u_m.retain_grad()
                lt["inv_rms_mlp"] = inv_rms_m
                lt["r_mlp"] = r.detach()
                lt["mlp_g_pre"] = g_m
                lt["mlp_u_pre"] = u_m
                lt["live_mlp"] = lm
            act_m = _relp_half(_relp_silu(g_m), u_m)
            act_m.retain_grad()
            mlp_acts.append(act_m)
            mlp_write_br = act_m @ W_d
            r = r + mlp_write_br
        else:
            mlp_acts.append(None)
        if inject_resid and (l, "mlp") in inject_resid:
            inj_m = _align_inject_resid(inject_resid[(l, "mlp")], B, Tq, d, dev, dtype, expand_br=use_br)
            mlp_write_br = inj_m if mlp_write_br is None else (mlp_write_br + inj_m)
            if not use_br:
                r = r + inj_m
        if use_br:
            if mlp_write_br is not None:
                cell_partial = cell_partial + mlp_write_br
            if (l + 1) % K_br == 0 or l == L - 1:
                bank_sources.append(cell_partial)
                cell_partial = None
        elif target_site is not None and l == target_site[0]:
            zooid_r = r
        if collect_trace:
            layer_traces.append(lt)

    readout_rw_t: torch.Tensor | None = None
    if use_br:
        at_f = slice(-1, None) if last else every
        final_srcs = [s[:, at_f] if s.shape[1] > 1 and at_f != every else s for s in bank_sources]
        if lst.readout_router is not None:
            rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            rq = prepared.readout_router_q if (use_prep and prepared.readout_router_q is not None) else T_(lst.readout_router[0])
            rb = prepared.readout_router_b if (use_prep and prepared.readout_router_b is not None) else torch.as_tensor(lst.readout_router[1], dtype=rt_b_dt, device=dev)
            if collect_trace:
                r, ro_w_live, ro_dots_live, ro_v_det, ro_inv_rms, ro_rq_acc = _relp_route_bank(
                    final_srcs, rq, rb, retain_router_grads=True
                )
                readout_rw_t = ro_w_live.detach().to(dtype)
                ro_rt_ref = (ro_w_live, ro_dots_live, ro_v_det, ro_inv_rms, ro_rq_acc)
            else:
                r = _relp_route_bank(final_srcs, rq, rb)
        else:
            r = sum(final_srcs[1:], final_srcs[0])
        if target_site is not None and target_site[0] >= L - 1:
            zooid_r = r

    if inject_resid:
        for out_key in ((None, "output"), (-1, "output")):
            if out_key in inject_resid:
                inj_o = _align_inject_resid(inject_resid[out_key], B, r.shape[1], d, dev, dtype, expand_br=False)
                r = r + inj_o

    nr_out = _exact_norm(r)
    if collect_trace:
        r_out_det = r.detach()
        nr_out_det = nr_out.detach()
        inv_rms_out = torch.rsqrt(r_out_det.to(acc_dt).pow(2).mean(-1, keepdim=True) + EPS)

    logits: torch.Tensor | None = None
    preds: torch.Tensor | None = None
    g_nr_out_saved: torch.Tensor | None = None

    def _chunked_preds(nr_src: torch.Tensor) -> torch.Tensor:
        nr_e = nr_src[:, -1:] if (last and nr_src.shape[1] > 1) else nr_src
        nr_f = nr_e.reshape(-1, d)
        N_p = nr_f.shape[0]
        p_out = torch.empty(N_p, dtype=torch.long, device=dev)
        W_U_T_loc = W_U_t.T
        for s in range(0, N_p, 256):
            e = min(N_p, s + 256)
            p_out[s:e] = (nr_f[s:e] @ W_U_T_loc).argmax(dim=-1)
        p_v = p_out.view(B, nr_e.shape[1])
        return p_v[:, -1] if last else p_v

    # Siphonophore zooid target: trace an intermediate residual direction at `(layer_l, pos_t)`!
    if target_site is not None:
        if collect_trace:
            nr_out.retain_grad()
        _z_l, z_pos, z_dir = target_site
        z_dir_t = z_dir.to(device=dev, dtype=dtype)
        z_r = zooid_r if zooid_r is not None else r
        z_idx = 0 if (z_r.shape[1] == 1 and last and z_pos in (-1, T - 1)) else z_pos
        obj = (z_r[:, z_idx] @ z_dir_t).sum()
        if collect_trace:
            with torch.no_grad():
                if need_logits:
                    logits = nr_out.detach() @ W_U_t.T
                    if last:
                        logits = logits[:, -1]
                elif need_preds:
                    preds = _chunked_preds(nr_out.detach())
        obj.backward()
        if collect_trace:
            g_nr_out_saved = nr_out.grad.detach() if nr_out.grad is not None else torch.zeros_like(nr_out)
    else:
        # Exact analytic chunked readout gradient: zero [B, T, V] autograd graph!
        with torch.no_grad():
            nr_det = nr_out.detach()
            nr_eff = nr_det[:, -1:] if (last and nr_det.shape[1] > 1) else nr_det
            nr_flat = nr_eff.reshape(-1, d)
            if pos_mask is not None:
                if last:
                    if pos_mask.ndim >= 2:
                        pm_src = pos_mask[:, -1]
                    elif pos_mask.shape[0] == B:
                        pm_src = pos_mask
                    else:
                        pm_src = pos_mask[-1:].expand(B)
                    pm = pm_src.to(device=dev, dtype=acc_dt).reshape(-1)
                else:
                    pm = pos_mask.to(device=dev, dtype=acc_dt).reshape(-1)
                nz = pm > 0
                nr_work = nr_flat[nz]
                pm_w: torch.Tensor | None = pm[nz]
            else:
                nz = None
                nr_work = nr_flat
                pm_w = None

            N_work = nr_work.shape[0]
            logits_chunks: list[torch.Tensor] | None = (
                [] if (collect_trace and need_logits and nz is None) else None
            )
            preds_chunks: list[torch.Tensor] | None = (
                [] if (collect_trace and need_preds and not need_logits and nz is None) else None
            )

            if N_work == 0:
                g_work = torch.empty((0, d), dtype=acc_dt, device=dev)
                logits_chunks = None
                preds_chunks = None
            elif target_tokens is not None:
                if isinstance(target_tokens, tuple):
                    w_dir = W_U_t[target_tokens[0]].to(acc_dt) - W_U_t[target_tokens[1]].to(acc_dt)
                else:
                    w_dir = W_U_t[int(target_tokens)].to(acc_dt)
                g_work = w_dir.unsqueeze(0).expand(N_work, d)
                if pm_w is not None:
                    g_work = g_work * pm_w.unsqueeze(-1)
                logits_chunks = None
                preds_chunks = None
            elif V == 1:
                w_dir = W_U_t[0].to(acc_dt)
                g_work = w_dir.unsqueeze(0).expand(N_work, d)
                if pm_w is not None:
                    g_work = g_work * pm_w.unsqueeze(-1)
                logits_chunks = None
                preds_chunks = None
            elif scalar:
                # Multi-output scalar regression (`V > 1`): attribute across ALL V output channels
                # via the unit-norm output gradient `d||y||_2 / d(nr)` (never collapsing to channel 0).
                g_work = torch.empty((N_work, d), dtype=acc_dt, device=dev)
                chunk = 256
                W_U_acc = W_U_t.to(acc_dt)
                W_U_acc_T = W_U_acc.T
                for s in range(0, N_work, chunk):
                    e = min(N_work, s + chunk)
                    h_acc = nr_work[s:e].to(acc_dt)
                    y_c = h_acc @ W_U_acc_T
                    if logits_chunks is not None:
                        logits_chunks.append(y_c.to(dtype))
                    y_nrm = torch.sqrt(y_c.square().sum(dim=-1, keepdim=True) + 1e-12)
                    g_c = (y_c / y_nrm) @ W_U_acc
                    if pm_w is not None:
                        g_c = g_c * pm_w[s:e].unsqueeze(-1)
                    g_work[s:e] = g_c
                preds_chunks = None
            else:
                assert C_U is not None
                g_work = torch.empty((N_work, d), dtype=acc_dt, device=dev)
                chunk = 256
                W_U_T = W_U_t.T
                for s in range(0, N_work, chunk):
                    e = min(N_work, s + chunk)
                    h_c = nr_work[s:e]
                    lg_c = h_c @ W_U_T
                    if logits_chunks is not None:
                        logits_chunks.append(lg_c)
                    top2 = lg_c.topk(2, dim=-1).indices
                    if preds_chunks is not None:
                        preds_chunks.append(top2[:, 0])
                    g_margin = W_U_t[top2[:, 0]].to(acc_dt) - W_U_t[top2[:, 1]].to(acc_dt)
                    h_acc = h_c.to(acc_dt)
                    u_c = h_acc @ C_U
                    var_c = (h_acc * u_c).sum(dim=-1).clamp_min(0.0)
                    spread_c = torch.sqrt(var_c + 1e-12)
                    g_c = g_margin + (0.15 / spread_c).unsqueeze(-1) * u_c
                    if pm_w is not None:
                        g_c = g_c * pm_w[s:e].unsqueeze(-1)
                    g_work[s:e] = g_c

            if nz is not None:
                g_flat = torch.zeros_like(nr_flat)
                g_flat[nz] = g_work.to(dtype)
                g_eff = g_flat.view_as(nr_eff)
            else:
                g_eff = g_work.to(dtype).view_as(nr_eff)

            if last and nr_det.shape[1] > 1:
                g_nr_out_saved = torch.zeros_like(nr_det)
                g_nr_out_saved[:, -1:] = g_eff
            else:
                g_nr_out_saved = g_eff

            if collect_trace:
                if need_logits:
                    if logits_chunks is not None:
                        logits = (
                            logits_chunks[0] if len(logits_chunks) == 1 else torch.cat(logits_chunks, dim=0)
                        ).view(B, nr_eff.shape[1], V)
                        if last:
                            logits = logits[:, -1]
                    else:
                        logits = nr_det @ W_U_t.T
                        if last:
                            logits = logits[:, -1]
                elif need_preds:
                    if preds_chunks is not None:
                        preds = (
                            preds_chunks[0] if len(preds_chunks) == 1 else torch.cat(preds_chunks, dim=0)
                        ).view(B, nr_eff.shape[1])
                        if last:
                            preds = preds[:, -1]
                    else:
                        preds = _chunked_preds(nr_det)

        nr_out.backward(g_nr_out_saved)

    q_s = np.zeros((L, max_H, max_D))
    k_s = np.zeros((L, max_H, max_D))
    B_s = np.zeros((L, max_H, max_D, max_D))
    ov_s = np.zeros((L, max_H, max_D))
    mlp_s = np.zeros((L, M))
    a_s = np.zeros((L, max_H))
    b_s = np.zeros((L, max_H))
    q_conv_s = np.zeros((L, max_H, max_D, max_K))
    k_conv_s = np.zeros((L, max_H, max_D, max_K))
    v_conv_s = np.zeros((L, max_H, max_D, max_K))

    # Accumulate all reduced score tensors on-device and transfer in ONE GPU->CPU sync.
    packed_parts: list[torch.Tensor] = []
    packed_meta: list[tuple[str, int, list[int] | None, tuple[int, ...]]] = []

    def _enqueue(name: str, layer_i: int, lh_i: list[int] | None, t: torch.Tensor, shape: tuple[int, ...]) -> None:
        packed_parts.append(t.reshape(-1))
        packed_meta.append((name, layer_i, lh_i, shape))

    def _g(t: torch.Tensor) -> torch.Tensor:
        return t.grad.detach() if t.grad is not None else torch.zeros_like(t)

    if stream_state is not None:
        total_B: int = stream_state["total_B"]
        for l, ly in enumerate(lst.layers):
            D = ly.head_dim
            lh = live_heads_per_layer[l]
            if lh and ov_acts[l] is not None:
                Hl = len(lh)
                stream_state["lh"][l] = lh
                ov_g = _g(ov_acts[l])
                ov_abs = (ov_acts[l].detach().to(acc_dt) * ov_g.to(acc_dt)).abs()
                if out_raw_list[l] is not None:
                    or_t = out_raw_list[l]
                    or_abs = (or_t.detach().to(acc_dt) * _g(or_t).to(acc_dt)).abs().reshape_as(ov_abs)
                    ov_abs = torch.maximum(ov_abs, or_abs)
                ov_b = ov_abs.sum(dim=1)
                stream_state["ov"].setdefault(l, _StreamingTailAgg(total_B)).update(ov_b)

                q_d, g_q = q_list[l].detach().to(acc_dt), _g(q_list[l]).to(acc_dt)
                q_abs = (q_d * g_q).abs()
                if qs_list[l] is not None:
                    qs_d, g_qs = qs_list[l].detach().to(acc_dt), _g(qs_list[l]).to(acc_dt)
                    q_abs = torch.maximum(q_abs, (qs_d * g_qs).abs())
                elif ly.mixer == "bgdn":
                    qg = q_d * g_q
                    q_pre_relp = qg - (q_d * q_d) * qg.sum(dim=-1, keepdim=True)
                    q_abs = torch.maximum(q_abs, q_pre_relp.abs())
                stream_state["q"].setdefault(l, _StreamingTailAgg(total_B)).update(q_abs.sum(dim=1))

                k_d, g_k = k_list[l].detach().to(acc_dt), _g(k_list[l]).to(acc_dt)
                k_eff = (k_d - k_d.mean(dim=1, keepdim=True)) if ly.mixer == "btga" else k_d
                k_abs = (k_eff * g_k).abs()
                if ks_list[l] is not None:
                    ks_d, g_ks = ks_list[l].detach().to(acc_dt), _g(ks_list[l]).to(acc_dt)
                    k_abs = torch.maximum(k_abs, (ks_d * g_ks).abs())
                elif ly.mixer == "bgdn":
                    kg = k_d * g_k
                    k_pre_relp = kg - (k_d * k_d) * kg.sum(dim=-1, keepdim=True)
                    k_abs = torch.maximum(k_abs, k_pre_relp.abs())
                stream_state["k"].setdefault(l, _StreamingTailAgg(total_B)).update(k_abs.sum(dim=1))

                g_qr = _g(qr_list[l]).to(acc_dt)
                Tq_l = q_d.shape[1]
                qa_flat = q_d.abs().transpose(1, 2).reshape(B * Hl, Tq_l, D)
                ga_flat = g_qr.abs().reshape(B * Hl, Tq_l, D)
                B_raw = torch.bmm(qa_flat.transpose(1, 2), ga_flat).view(B, Hl, D, D)
                stream_state["B"].setdefault(l, _StreamingTailAgg(total_B)).update(B_raw)

                if a_list[l] is not None:
                    a_t, d_t = a_list[l]
                    a_d = a_t.detach()
                    if a_t.grad is not None:
                        g_a = a_t.grad.detach()
                    elif d_t.grad is not None:
                        dg = d_t.grad.detach()
                        g_a = torch.where(a_d > 1e-4, dg / a_d.clamp_min(1e-4), torch.zeros_like(dg))
                    else:
                        g_a = torch.zeros_like(a_d)
                    stream_state["alpha"].setdefault(l, []).append((a_d, g_a))
                if b_list[l] is not None:
                    b_t, rb_t = b_list[l]
                    b_d = b_t.detach()
                    if b_t.grad is not None:
                        g_b = b_t.grad.detach()
                    elif rb_t.grad is not None:
                        rbg = rb_t.grad.detach()
                        dbeta_drb = b_d * (1.0 - 0.5 * b_d)
                        g_b = torch.where(dbeta_drb > 1e-4, rbg / dbeta_drb.clamp_min(1e-4), torch.zeros_like(rbg))
                    else:
                        g_b = torch.zeros_like(b_d)
                    stream_state["beta"].setdefault(l, []).append((b_d, g_b))

                conv_entry = conv_list[l]
                conv_list[l] = None
                if conv_entry is not None:
                    x_lin, qkv_pre_t, w_conv = conv_entry
                    qc_b, kc_b, vc_b = _conv_tap_attribution(x_lin, _g(qkv_pre_t), w_conv, Hl, D)
                    del x_lin, qkv_pre_t, w_conv, conv_entry
                    stream_state["q_conv"].setdefault(l, _StreamingTailAgg(total_B)).update(qc_b)
                    stream_state["k_conv"].setdefault(l, _StreamingTailAgg(total_B)).update(kc_b)
                    stream_state["v_conv"].setdefault(l, _StreamingTailAgg(total_B)).update(vc_b)
                    del qc_b, kc_b, vc_b

            if M > 0 and mlp_acts[l] is not None:
                lm = live_mlp_per_layer[l]
                stream_state["lm"][l] = lm
                m_g = _g(mlp_acts[l])
                m_b = (mlp_acts[l].detach().to(acc_dt) * m_g.to(acc_dt)).abs().sum(dim=1)
                stream_state["mlp"].setdefault(l, _StreamingTailAgg(total_B)).update(m_b)
        return {}, None

    for l, ly in enumerate(lst.layers):
        D = ly.head_dim
        lh = live_heads_per_layer[l]
        if lh and ov_acts[l] is not None:
            Hl = len(lh)
            ov_g = _g(ov_acts[l])
            ov_abs = (ov_acts[l].detach().to(acc_dt) * ov_g.to(acc_dt)).abs()
            if out_raw_list[l] is not None:
                or_t = out_raw_list[l]
                or_abs = (or_t.detach().to(acc_dt) * _g(or_t).to(acc_dt)).abs().reshape_as(ov_abs)
                ov_abs = torch.maximum(ov_abs, or_abs)
            ov_b = ov_abs.sum(dim=1)
            _enqueue("ov", l, lh, _tail_agg_tensor(ov_b), (Hl, D))

            q_d_raw = q_list[l].detach()
            q_d, g_q = q_d_raw.to(acc_dt), _g(q_list[l]).to(acc_dt)
            q_abs = (q_d * g_q).abs()
            if qs_list[l] is not None:
                qs_d, g_qs = qs_list[l].detach().to(acc_dt), _g(qs_list[l]).to(acc_dt)
                q_abs = torch.maximum(q_abs, (qs_d * g_qs).abs())
            elif ly.mixer == "bgdn":
                qg = q_d * g_q
                q_pre_relp = qg - (q_d * q_d) * qg.sum(dim=-1, keepdim=True)
                q_abs = torch.maximum(q_abs, q_pre_relp.abs())
            _enqueue("q", l, lh, _tail_agg_tensor(q_abs.sum(dim=1)), (Hl, D))

            k_d_raw = k_list[l].detach()
            k_d, g_k = k_d_raw.to(acc_dt), _g(k_list[l]).to(acc_dt)
            if ly.mixer == "btga":
                # Softmax is shift-invariant across keys: centering k scores key-constant channels at 0
                # while keeping static positional keys nonzero.
                k_eff = k_d - k_d.mean(dim=1, keepdim=True)
            else:
                # In bGDN, a constant key is a valid accumulator key.
                k_eff = k_d
            k_abs = (k_eff * g_k).abs()
            if ks_list[l] is not None:
                ks_d, g_ks = ks_list[l].detach().to(acc_dt), _g(ks_list[l]).to(acc_dt)
                k_abs = torch.maximum(k_abs, (ks_d * g_ks).abs())
            elif ly.mixer == "bgdn":
                kg = k_d * g_k
                k_pre_relp = kg - (k_d * k_d) * kg.sum(dim=-1, keepdim=True)
                k_abs = torch.maximum(k_abs, k_pre_relp.abs())
            _enqueue("k", l, lh, _tail_agg_tensor(k_abs.sum(dim=1)), (Hl, D))

            g_qr = _g(qr_list[l]).to(acc_dt)  # [B, Hl, Tq, D]
            Tq_l = q_d.shape[1]
            qa_flat = q_d.abs().transpose(1, 2).reshape(B * Hl, Tq_l, D)
            ga_flat = g_qr.abs().reshape(B * Hl, Tq_l, D)
            B_raw = torch.bmm(qa_flat.transpose(1, 2), ga_flat).view(B, Hl, D, D)
            _enqueue("B", l, lh, _tail_agg_tensor(B_raw), (Hl, D, D))

            if a_list[l] is not None:
                a_t, d_t = a_list[l]
                a_d = a_t.detach()
                if a_t.grad is not None:
                    g_a = a_t.grad.detach()
                elif d_t.grad is not None:
                    # WY/FLA differentiates through decay = log(alpha); mask alpha <= 1e-4 where
                    # dL/d(decay) = alpha * dL/d(alpha) is dominated by cumsum cancellation noise.
                    dg = d_t.grad.detach()
                    g_a = torch.where(a_d > 1e-4, dg / a_d.clamp_min(1e-4), torch.zeros_like(dg))
                else:
                    g_a = torch.zeros_like(a_d)
                a_cent = a_d - a_d.mean(dim=(0, 1), keepdim=True)
                _enqueue("alpha", l, lh, _tail_agg_tensor((a_cent * g_a).abs().sum(dim=1)), (Hl,))
            if b_list[l] is not None:
                b_t, rb_t = b_list[l]
                b_d = b_t.detach()
                if b_t.grad is not None:
                    g_b = b_t.grad.detach()
                elif rb_t.grad is not None:
                    # FLA differentiates through pre-sigmoid beta logits; mask saturated sigmoid tails.
                    rbg = rb_t.grad.detach()
                    dbeta_drb = b_d * (1.0 - 0.5 * b_d)
                    g_b = torch.where(dbeta_drb > 1e-4, rbg / dbeta_drb.clamp_min(1e-4), torch.zeros_like(rbg))
                else:
                    g_b = torch.zeros_like(b_d)
                b_cent = b_d - b_d.mean(dim=(0, 1), keepdim=True)
                _enqueue("beta", l, lh, _tail_agg_tensor((b_cent * g_b).abs().sum(dim=1)), (Hl,))

            conv_entry = conv_list[l]
            conv_list[l] = None
            if conv_entry is not None:
                x_lin, qkv_pre_t, w_conv = conv_entry
                lK = w_conv.shape[-1]
                qc_b, kc_b, vc_b = _conv_tap_attribution(x_lin, _g(qkv_pre_t), w_conv, Hl, D)
                del x_lin, qkv_pre_t, w_conv, conv_entry
                _enqueue("q_conv", l, lh, _tail_agg_tensor(qc_b), (Hl, D, lK))
                _enqueue("k_conv", l, lh, _tail_agg_tensor(kc_b), (Hl, D, lK))
                _enqueue("v_conv", l, lh, _tail_agg_tensor(vc_b), (Hl, D, lK))
                del qc_b, kc_b, vc_b

            if collect_trace:
                lt = layer_traces[l]
                lt["ov_act"] = ov_acts[l].detach()
                lt["ov_grad"] = ov_g.reshape(B, -1, Hl, D)
                if out_raw_list[l] is not None:
                    lt["out_raw_grad"] = _g(out_raw_list[l])
                lt["q"] = q_d_raw
                lt["k"] = k_d_raw
                if ly.mixer == "btga":
                    lt["g_q_pre"] = _g(lt.pop("q_pre"))
                    lt["g_k_pre"] = _g(lt.pop("k_pre"))
                    lt["g_v_pre"] = _g(lt.pop("v_pre"))
                    g_pre_t = lt.pop("g_pre")
                    lt["z_g_pre"] = g_pre_t.detach()
                    lt["g_g_pre"] = _g(g_pre_t)
                else:
                    g_qkv = _g(lt.pop("qkv_lin"))
                    lt["g_q_pre"], lt["g_k_pre"], lt["g_v_pre"] = g_qkv.split(Hl * D, dim=-1)
                    raw_a_t = lt.pop("raw_a")
                    raw_b_t = lt.pop("raw_b")
                    g_pre_t = lt.pop("g_pre")
                    lt["z_a_pre"] = raw_a_t.detach()
                    lt["z_b_pre"] = raw_b_t.detach()
                    lt["z_g_pre"] = g_pre_t.detach()
                    lt["g_a_pre"] = _g(raw_a_t)
                    lt["g_b_pre"] = _g(raw_b_t)
                    lt["g_g_pre"] = _g(g_pre_t)

        if M > 0 and mlp_acts[l] is not None:
            lm = live_mlp_per_layer[l]
            m_g = _g(mlp_acts[l])
            m_b = (mlp_acts[l].detach().to(acc_dt) * m_g.to(acc_dt)).abs().sum(dim=1)
            _enqueue("mlp", l, None if len(lm) == M else lm, _tail_agg_tensor(m_b), (len(lm),))
            if collect_trace:
                lt = layer_traces[l]
                lt["mlp_act"] = mlp_acts[l].detach()
                lt["g_mlp_g_pre"] = _g(lt.pop("mlp_g_pre"))
                lt["g_mlp_u_pre"] = _g(lt.pop("mlp_u_pre"))

    def _pack_router_trace(
        rt_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_l, d_l, v_det, inv_rms, rq_acc = rt_ref
        rw_grad = _g(w_l)
        gd = _g(d_l)
        coeff = gd * (inv_rms * inv_rms) * (d_l.detach() * (1.0 / float(d)))
        rv_key_grad = gd.unsqueeze(-1) * rq_acc.view(1, 1, 1, d) - coeff.unsqueeze(-1) * v_det
        rv_dot_g = (v_det * rv_key_grad).sum(dim=-1)
        w_f = w_l.detach()
        n_src, B_r, T_r = w_f.shape
        if B_r * T_r == 1:
            w_cent = w_f - (1.0 / float(n_src))
        else:
            w_cent = w_f - w_f.mean(dim=(1, 2), keepdim=True)
        dr_router = w_cent[0].unsqueeze(-1) * v_det[0]
        for k_i in range(1, n_src):
            dr_router.addcmul_(w_cent[k_i].unsqueeze(-1), v_det[k_i])
        return rw_grad, gd, rv_key_grad, rv_dot_g, dr_router

    if collect_trace:
        for l in range(L):
            lt = layer_traces[l]
            if attn_rt_refs[l] is not None:
                aw_g, gd_a, avk_g, avd_g, dr_a = _pack_router_trace(attn_rt_refs[l])
                attn_rt_refs[l] = None
                lt["attn_rw_grad"] = aw_g
                lt["attn_rdots_grad"] = gd_a
                lt["attn_rv_key_grad"] = avk_g
                lt["attn_rv_dot_g"] = avd_g
                lt["attn_dr_router"] = dr_a
            if mlp_rt_refs[l] is not None:
                mw_g, gd_m, mvk_g, mvd_g, dr_m = _pack_router_trace(mlp_rt_refs[l])
                mlp_rt_refs[l] = None
                lt["mlp_rw_grad"] = mw_g
                lt["mlp_rdots_grad"] = gd_m
                lt["mlp_rv_key_grad"] = mvk_g
                lt["mlp_rv_dot_g"] = mvd_g
                lt["mlp_dr_router"] = dr_m

    if packed_parts:
        flat_cpu = torch.cat(packed_parts, dim=0).cpu().to(torch.float64).numpy()
        off = 0
        target_map = {
            "q": q_s,
            "k": k_s,
            "B": B_s,
            "ov": ov_s,
            "mlp": mlp_s,
            "alpha": a_s,
            "beta": b_s,
            "q_conv": q_conv_s,
            "k_conv": k_conv_s,
            "v_conv": v_conv_s,
        }
        for name, layer_i, lh_i, shape in packed_meta:
            sz = math.prod(shape)
            arr = flat_cpu[off : off + sz].reshape(shape)
            off += sz
            lD = lst.layers[layer_i].head_dim
            if name == "B":
                assert lh_i is not None
                B_s[layer_i, lh_i, :lD, :lD] = arr * np.abs(lst.layers[layer_i].B[lh_i]).astype(np.float64)
            elif name in ("q_conv", "k_conv", "v_conv"):
                assert lh_i is not None
                lK = shape[-1]
                target_map[name][layer_i, lh_i, :lD, :lK] = arr
            elif name in ("q", "k", "ov"):
                assert lh_i is not None
                target_map[name][layer_i, lh_i, :lD] = arr
            elif lh_i is not None:
                target_map[name][layer_i, lh_i] = arr
            else:
                target_map[name][layer_i] = arr

    scores_out = {
        "q": q_s,
        "k": k_s,
        "B": B_s,
        "ov": ov_s,
        "mlp": mlp_s,
        "alpha": a_s,
        "beta": b_s,
        "q_conv": q_conv_s,
        "k_conv": k_conv_s,
        "v_conv": v_conv_s,
    }
    if not collect_trace:
        return scores_out, None
    assert g_nr_out_saved is not None
    if need_logits:
        assert logits is not None
    ro_rw_grad: torch.Tensor | None = None
    ro_rdots_grad: torch.Tensor | None = None
    ro_rv_key_grad: torch.Tensor | None = None
    ro_rv_dot_g: torch.Tensor | None = None
    ro_dr_router: torch.Tensor | None = None
    if ro_rt_ref is not None:
        ro_rw_grad, ro_rdots_grad, ro_rv_key_grad, ro_rv_dot_g, ro_dr_router = _pack_router_trace(ro_rt_ref)
        ro_rt_ref = None
    trace = {
        "device": dev,
        "dtype": dtype,
        "logits": None if logits is None else logits.detach(),
        "preds": preds,
        "emb_writes": emb_writes,
        "layers": layer_traces,
        "r_out": r_out_det,
        "nr_out": nr_out_det,
        "inv_rms_out": inv_rms_out,
        "g_nr_out": g_nr_out_saved,
        "readout_rw": readout_rw_t,
        "readout_rw_grad": ro_rw_grad,
        "readout_rdots_grad": ro_rdots_grad,
        "readout_rv_key_grad": ro_rv_key_grad,
        "readout_rv_dot_g": ro_rv_dot_g,
        "readout_dr_router": ro_dr_router,
    }
    return scores_out, trace


@torch.enable_grad()
def relp_attribution(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
    prepared: PreparedListing | None = None,
    microbatch: int | None = None,
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Single forward + RelP backward pass (automatically microbatched on large models) ranking
    every K, Q, B_h, alpha, beta, OV, and MLP unit."""
    if any(ly.mixer == "bkda" for ly in lst.layers):
        raise NotImplementedError("relp_attribution does not yet support bkda layers")
    if prepared is not None and device is None:
        dev = prepared.device
    else:
        dev = x.device if device is None else torch.device(device)
    if dtype is None:
        if prepared is not None:
            eff_dt = prepared.dtype
        else:
            eff_dt = torch.float32 if dev.type == "mps" else torch.float64
    elif dev.type == "mps" and dtype == torch.float64:
        eff_dt = torch.float32
    else:
        eff_dt = dtype

    B, T = x.shape
    if microbatch is not None:
        mb = max(1, min(B, int(microbatch))) if B > 0 else 0
    elif B <= 1:
        mb = B
    else:
        target_bytes = int(1.5 * 1024 * 1024 * 1024)
        if dev.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(dev)
                target_bytes = max(target_bytes, min(8 * 1024 * 1024 * 1024, int(0.40 * free_b)))
            except Exception:
                pass
        est_per_sample = _estimate_relp_bytes_per_sample(lst, T, eff_dt, device=dev)
        mb = max(1, min(B, target_bytes // est_per_sample))

    if mb >= B or B <= 1:
        scores, _ = _relp_pass(
            lst, x, scalar=scalar, dtype=eff_dt, device=dev, collect_trace=False,
            pos_mask=pos_mask, target_tokens=target_tokens, target_site=target_site,
            prepared=prepared, inject_resid=inject_resid,
        )
        return scores

    if dev.type == "cuda":
        configure_cuda_backend(dev)
    use_prep = prepared is not None and prepared.device == dev and prepared.dtype == eff_dt
    W_U_t = (
        prepared.reads
        if use_prep
        else torch.as_tensor(np.ascontiguousarray(lst.reads), dtype=eff_dt, device=dev)
    )
    V = W_U_t.shape[0]
    acc_dt = torch.float64 if eff_dt == torch.float64 else torch.float32
    C_U = (
        _get_cached_C_U(W_U_t, acc_dt, prepared=prepared)
        if (target_site is None and target_tokens is None and not scalar and V > 1)
        else None
    )

    stream_state: dict = {
        "total_B": B,
        "lh": {},
        "lm": {},
        "ov": {},
        "q": {},
        "k": {},
        "B": {},
        "mlp": {},
        "alpha": {},
        "beta": {},
        "q_conv": {},
        "k_conv": {},
        "v_conv": {},
    }
    for b0 in range(0, B, mb):
        b1 = min(B, b0 + mb)
        x_mb = x[b0:b1]
        pm_mb = pos_mask[b0:b1] if (pos_mask is not None and pos_mask.shape[0] == B) else pos_mask
        inj_mb = _slice_inject_resid(inject_resid, b0, b1, B)
        _relp_pass(
            lst, x_mb, scalar=scalar, dtype=eff_dt, device=dev, collect_trace=False,
            pos_mask=pm_mb, target_tokens=target_tokens, target_site=target_site,
            prepared=prepared, precomputed_C_U=C_U, precomputed_W_U=W_U_t,
            stream_state=stream_state, inject_resid=inj_mb,
        )
    stream_state.pop("btga_w", None)

    L, M = lst.n_layers, lst.mlp_dim
    max_H = max((ly.heads for ly in lst.layers), default=lst.heads)
    max_D = max((ly.head_dim for ly in lst.layers), default=lst.head_dim)
    max_K = max(
        (ly.q_conv.shape[-1] for ly in lst.layers if ly.mixer == "bgdn" and ly.q_conv is not None),
        default=0,
    )
    q_s = np.zeros((L, max_H, max_D))
    k_s = np.zeros((L, max_H, max_D))
    B_s = np.zeros((L, max_H, max_D, max_D))
    ov_s = np.zeros((L, max_H, max_D))
    mlp_s = np.zeros((L, M))
    a_s = np.zeros((L, max_H))
    b_s = np.zeros((L, max_H))
    q_conv_s = np.zeros((L, max_H, max_D, max_K))
    k_conv_s = np.zeros((L, max_H, max_D, max_K))
    v_conv_s = np.zeros((L, max_H, max_D, max_K))

    packed_parts: list[torch.Tensor] = []
    packed_meta: list[tuple[str, int, list[int] | None, tuple[int, ...]]] = []

    def _enqueue(name: str, layer_i: int, lh_i: list[int] | None, t: torch.Tensor, shape: tuple[int, ...]) -> None:
        packed_parts.append(t.reshape(-1))
        packed_meta.append((name, layer_i, lh_i, shape))

    for l, ly in enumerate(lst.layers):
        D = ly.head_dim
        lh = stream_state["lh"].get(l)
        if lh:
            Hl = len(lh)
            _enqueue("ov", l, lh, stream_state["ov"][l].finalize_tensor(), (Hl, D))
            _enqueue("q", l, lh, stream_state["q"][l].finalize_tensor(), (Hl, D))
            _enqueue("k", l, lh, stream_state["k"][l].finalize_tensor(), (Hl, D))
            _enqueue("B", l, lh, stream_state["B"][l].finalize_tensor(), (Hl, D, D))
            if l in stream_state["alpha"]:
                a_chunks = stream_state["alpha"][l]
                a_all = torch.cat([p[0] for p in a_chunks], dim=0)
                ga_all = torch.cat([p[1] for p in a_chunks], dim=0)
                a_cent = a_all - a_all.mean(dim=(0, 1), keepdim=True)
                _enqueue("alpha", l, lh, _tail_agg_tensor((a_cent * ga_all).abs().sum(dim=1)), (Hl,))
            if l in stream_state["beta"]:
                b_chunks = stream_state["beta"][l]
                b_all = torch.cat([p[0] for p in b_chunks], dim=0)
                gb_all = torch.cat([p[1] for p in b_chunks], dim=0)
                b_cent = b_all - b_all.mean(dim=(0, 1), keepdim=True)
                _enqueue("beta", l, lh, _tail_agg_tensor((b_cent * gb_all).abs().sum(dim=1)), (Hl,))
            if l in stream_state["q_conv"]:
                assert ly.q_conv is not None
                lK = ly.q_conv.shape[-1]
                _enqueue("q_conv", l, lh, stream_state["q_conv"][l].finalize_tensor(), (Hl, D, lK))
                _enqueue("k_conv", l, lh, stream_state["k_conv"][l].finalize_tensor(), (Hl, D, lK))
                _enqueue("v_conv", l, lh, stream_state["v_conv"][l].finalize_tensor(), (Hl, D, lK))
        if M > 0 and l in stream_state["mlp"]:
            lm = stream_state["lm"][l]
            _enqueue("mlp", l, None if len(lm) == M else lm, stream_state["mlp"][l].finalize_tensor(), (len(lm),))

    if packed_parts:
        flat_cpu = torch.cat(packed_parts, dim=0).cpu().to(torch.float64).numpy()
        off = 0
        target_map = {
            "q": q_s,
            "k": k_s,
            "B": B_s,
            "ov": ov_s,
            "mlp": mlp_s,
            "alpha": a_s,
            "beta": b_s,
            "q_conv": q_conv_s,
            "k_conv": k_conv_s,
            "v_conv": v_conv_s,
        }
        for name, layer_i, lh_i, shape in packed_meta:
            sz = math.prod(shape)
            arr = flat_cpu[off : off + sz].reshape(shape)
            off += sz
            lD = lst.layers[layer_i].head_dim
            if name == "B":
                assert lh_i is not None
                B_s[layer_i, lh_i, :lD, :lD] = arr * np.abs(lst.layers[layer_i].B[lh_i]).astype(np.float64)
            elif name in ("q_conv", "k_conv", "v_conv"):
                assert lh_i is not None
                lK = shape[-1]
                target_map[name][layer_i, lh_i, :lD, :lK] = arr
            elif name in ("q", "k", "ov"):
                assert lh_i is not None
                target_map[name][layer_i, lh_i, :lD] = arr
            elif lh_i is not None:
                target_map[name][layer_i, lh_i] = arr
            else:
                target_map[name][layer_i] = arr

    return {
        "q": q_s,
        "k": k_s,
        "B": B_s,
        "ov": ov_s,
        "mlp": mlp_s,
        "alpha": a_s,
        "beta": b_s,
        "q_conv": q_conv_s,
        "k_conv": k_conv_s,
        "v_conv": v_conv_s,
    }


@torch.enable_grad()
def relp_trace(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    need_logits: bool = True,
    need_preds: bool = False,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
    prepared: PreparedListing | None = None,
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run `relp_attribution` and also return the detached pre-activation gradients and forward
    activations needed for `neuron-lens`-style residual push and intra-head routing edges."""
    scores, trace = _relp_pass(
        lst, x, scalar=scalar, dtype=dtype, device=device, collect_trace=True,
        need_logits=need_logits, need_preds=need_preds,
        pos_mask=pos_mask, target_tokens=target_tokens, target_site=target_site,
        prepared=prepared, inject_resid=inject_resid,
    )
    assert trace is not None
    return scores, trace
