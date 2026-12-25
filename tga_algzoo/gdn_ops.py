"""Shared Bilinear Gated DeltaNet (bGDN) kernels and attention masks.

Single authoritative implementation of causal depthwise conv, fused QKV conv+SiLU+L2Norm,
decay gate, parallel chunked WY recurrence, sequential reference recurrence, and optional
CUDA flash-linear-attention (FLA) dispatch. Shared by `models.py`, `batched.py`, `interp.py`,
and `relp.py`.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn.functional as F

GDN_WY_CHUNK_SIZE = 64

# --- Optional CUDA FLA kernel discovery (graceful fallback if not installed) ---------------------

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn
except (ImportError, OSError):
    _fla_chunk_gdn = None

try:
    from fla.ops.gated_delta_rule import fused_gdn_gate as _fla_fused_gdn_gate
except (ImportError, OSError):
    _fla_fused_gdn_gate = None

try:
    from fla.modules.causal_conv1d import causal_conv1d as _fla_causal_conv1d
except (ImportError, OSError):
    _fla_causal_conv1d = None


def _has_params(fn: Any, names: tuple[str, ...]) -> bool:
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return all(name in sig.parameters for name in names)


_FLA_GDN_HAS_NEG_EIG = _has_params(
    _fla_chunk_gdn, ("allow_neg_eigval", "use_beta_sigmoid_in_kernel")
)
_FLA_CONV_HAS_FUSED_L2NORM = _has_params(
    _fla_causal_conv1d, ("l2norm_head_dim", "l2norm_channels", "split_outputs")
)


def fla_gdn_available() -> bool:
    """Whether optional CUDA FLA gated delta rule kernels with negative eigenvalues are available."""
    return _fla_chunk_gdn is not None and _FLA_GDN_HAS_NEG_EIG


def fla_conv_available() -> bool:
    """Whether optional CUDA FLA causal_conv1d kernels are available."""
    return _fla_causal_conv1d is not None


def should_use_fla_gdn(device: torch.device, seq_len: int, head_dim: int) -> bool:
    """Dispatch to FLA on CUDA at scale-ladder shapes (T >= 32 or head_dim >= 32) where it beats WY."""
    return (
        fla_gdn_available()
        and device.type == "cuda"
        and (seq_len >= 32 or head_dim >= 32)
    )


def should_use_fla_conv(
    device: torch.device,
    seq_len: int,
    conv_size: int,
    head_dim: int,
    *,
    fused_l2norm: bool = False,
) -> bool:
    """Dispatch to FLA Triton causal_conv1d on CUDA when shape fits kernel constraints."""
    if _fla_causal_conv1d is None or device.type != "cuda":
        return False
    if conv_size not in (2, 3, 4) or seq_len < 4:
        return False
    if fused_l2norm:
        return (
            _FLA_CONV_HAS_FUSED_L2NORM
            and head_dim >= 4
            and (head_dim & (head_dim - 1)) == 0
            and (seq_len >= 16 or head_dim >= 32)
        )
    return seq_len >= 16 or head_dim >= 32


# --- Cached masks & normalization ----------------------------------------------------------------

_GDN_TRIL_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
_CAUSAL_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def gdn_tril_mask(
    size: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Cached lower-triangular mask `[size, size]` for WY GDN chunks."""
    key = (size, device, dtype)
    cached = _GDN_TRIL_CACHE.get(key)
    if cached is not None:
        return cached
    tril = torch.tril(torch.ones((size, size), dtype=dtype, device=device), diagonal=0)
    _GDN_TRIL_CACHE[key] = tril
    return tril


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """Cached strict upper-triangular boolean causal mask `[size, size]`."""
    key = (size, device)
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    m = torch.triu(torch.ones((size, size), dtype=torch.bool, device=device), diagonal=1)
    _CAUSAL_MASK_CACHE[key] = m
    return m


class _L2NormFn(torch.autograd.Function):
    """Exact analytical backward for `x * rsqrt(sum(x^2) + eps)` (holds for any eps >= 0)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        inv = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)
        y = x * inv
        ctx.save_for_backward(y, inv)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        y, inv = ctx.saved_tensors
        return inv * (dy - y * (dy * y).sum(dim=-1, keepdim=True)), None


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head L2 normalization along the last axis (computed in FP32 for lower-precision inputs)."""
    if x.dtype in (torch.float16, torch.bfloat16):
        f = x.float()
        if f.requires_grad and torch.is_grad_enabled() and f.device.type == "mps":
            return _L2NormFn.apply(f, eps).to(x.dtype)
        return (f * torch.rsqrt(f.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)
    if x.requires_grad and torch.is_grad_enabled() and x.device.type == "mps":
        return _L2NormFn.apply(x, eps)
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


# --- Depthwise causal conv & fused QKV conv+SiLU+L2Norm ------------------------------------------

@torch.compiler.disable
def _fla_conv_call(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    activation: str | None = None,
    l2norm_head_dim: int | None = None,
    l2norm_channels: int | None = None,
    l2norm_eps: float = 1e-6,
    split_outputs: tuple[int, ...] | None = None,
):
    assert _fla_causal_conv1d is not None
    kwargs: dict[str, Any] = {
        "x": x.contiguous(),
        "weight": w.contiguous(),
        "activation": activation,
        "backend": "triton",
    }
    if l2norm_head_dim is not None:
        kwargs["l2norm_head_dim"] = l2norm_head_dim
        kwargs["l2norm_channels"] = l2norm_channels
        kwargs["l2norm_eps"] = l2norm_eps
        if split_outputs is not None:
            kwargs["split_outputs"] = split_outputs
    out, _ = _fla_causal_conv1d(**kwargs)
    return out


def causal_depthwise_conv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact causal depthwise conv1d on `x [B, T, C]` with weights `w [C, K]` (oldest tap to lag 0)."""
    T = x.shape[1]
    K = w.shape[1]
    if K == 1:
        return x * w[:, 0]
    if x.device.type == "cuda" and x.dtype != torch.float64 and should_use_fla_conv(
        x.device, T, K, head_dim=x.shape[-1], fused_l2norm=False
    ):
        return _fla_conv_call(x, w.to(x.dtype))
    if x.device.type in ("mps", "cuda"):
        return F.conv1d(
            x.transpose(1, 2), w.to(x.dtype).unsqueeze(1), padding=K - 1, groups=x.shape[-1]
        )[:, :, :T].transpose(1, 2)
    if not x.requires_grad:
        out = x * w[:, K - 1]
        for lag in range(1, K):
            wl = w[:, K - 1 - lag]
            if lag < T and bool(wl.any()):
                out[:, lag:] += x[:, : T - lag] * wl
        return out
    xp = F.pad(x, (0, 0, K - 1, 0))
    out = xp[:, K - 1 :] * w[:, K - 1]
    for lag in range(1, K):
        wl = w[:, K - 1 - lag]
        if bool(wl.any()):
            out = out + xp[:, K - 1 - lag : T + K - 1 - lag] * wl
    return out


def fused_qkv_conv_silu_l2norm(
    qkv: torch.Tensor,
    w_qkv: torch.Tensor,
    *,
    n_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal depthwise conv + SiLU + per-head L2-norm on Q & K, returning `(q, k, v)` `[B, T, H, D]`.

    Uses FLA's fused Triton `causal_conv1d(activation='silu', l2norm_head_dim=..., split_outputs=...)`
    on CUDA when supported, eliminating intermediate `[B, T, 3*d]` copies and transposes.
    """
    B, T, C3 = qkv.shape
    d = n_heads * head_dim
    K = w_qkv.shape[1]
    if (
        qkv.device.type == "cuda"
        and qkv.dtype != torch.float64
        and should_use_fla_conv(qkv.device, T, K, head_dim, fused_l2norm=True)
    ):
        q_f, k_f, v_f = _fla_conv_call(
            qkv,
            w_qkv.to(qkv.dtype),
            activation="silu",
            l2norm_head_dim=head_dim,
            l2norm_channels=2 * d,
            l2norm_eps=eps,
            split_outputs=(d, d, d),
        )
        return (
            q_f.view(B, T, n_heads, head_dim),
            k_f.view(B, T, n_heads, head_dim),
            v_f.view(B, T, n_heads, head_dim),
        )

    qkv_pre = causal_depthwise_conv(qkv, w_qkv)
    qkv_act = F.silu(qkv_pre.float()) if qkv_pre.dtype in (torch.float16, torch.bfloat16) else F.silu(qkv_pre)
    qk_act, v_act = qkv_act.split((2 * d, d), dim=-1)
    qk_norm = l2norm(qk_act.view(B, T, 2 * n_heads, head_dim), eps)
    q_unit, k_unit = qk_norm.split((n_heads, n_heads), dim=2)
    out_dt = qkv.dtype
    return q_unit.to(out_dt), k_unit.to(out_dt), v_act.view(B, T, n_heads, head_dim).to(out_dt)


# --- Decay gate & recurrences --------------------------------------------------------------------

@torch.compiler.disable
def _fla_gate_call(
    raw_a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, output_dtype: torch.dtype
) -> torch.Tensor:
    assert _fla_fused_gdn_gate is not None
    return _fla_fused_gdn_gate(raw_a.contiguous(), A_log, dt_bias, output_dtype=output_dtype)


def gdn_decay(raw_a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """Compute log-decay `g = -exp(A_log) * softplus(raw_a + dt_bias)` (`[B, T, H]`, <= 0)."""
    if (
        _fla_fused_gdn_gate is not None
        and raw_a.device.type == "cuda"
        and raw_a.dtype != torch.float64
        and raw_a.ndim == 3
    ):
        return _fla_gate_call(raw_a, A_log.float(), dt_bias.float(), torch.float32)
    a_f = raw_a.float() if raw_a.dtype in (torch.float16, torch.bfloat16) else raw_a
    al_f = A_log.to(a_f.dtype)
    dt_f = dt_bias.to(a_f.dtype)
    return -torch.exp(al_f)[None, None, :] * F.softplus(a_f + dt_f[None, None, :])


@torch.compiler.disable
def fla_gdn_recurrence(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    b_logits: torch.Tensor,
    decay: torch.Tensor | None = None,
    raw_decay: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    need_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run FLA's fused `chunk_gated_delta_rule` on CUDA with negative eigenvalues.

    Accepts `[B, T, H, D]` layout for `q, k, v` and `[B, T, H]` for `b_logits` (pre-sigmoid) and
    `decay`/`raw_decay`. FLA's `allow_neg_eigval=True` path requires `use_beta_sigmoid_in_kernel=True`.
    """
    assert _fla_chunk_gdn is not None
    compute_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
    kwargs: dict[str, Any] = {
        "q": q.to(compute_dtype).contiguous(),
        "k": k.to(compute_dtype).contiguous(),
        "v": v.to(compute_dtype).contiguous(),
        "beta": b_logits.float().contiguous(),
        "scale": scale,
        "output_final_state": need_state,
        "use_qk_l2norm_in_kernel": False,
        "use_beta_sigmoid_in_kernel": True,
        "allow_neg_eigval": True,
        "state_v_first": False,
        "disable_recompute": False,
    }
    if raw_decay is not None and A_log is not None and dt_bias is not None:
        kwargs["g"] = raw_decay.contiguous()
        kwargs["A_log"] = A_log
        kwargs["dt_bias"] = dt_bias
        kwargs["use_gate_in_kernel"] = True
    else:
        assert decay is not None
        kwargs["g"] = decay.float().contiguous()
        kwargs["use_gate_in_kernel"] = False
    return _fla_chunk_gdn(**kwargs)


def gdn_recurrence_seq(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
    need_state: bool = False,
    return_bhtd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact sequential delta-rule recurrence (`[B, H, T, D]` -> `[B, Tq, H, D]` or `[B, H, Tq, D]`)."""
    B, H, T, D = k_h.shape
    BH = B * H
    work_dtype = torch.float32 if k_h.dtype in (torch.float16, torch.bfloat16) else k_h.dtype
    q_w = q_h.to(work_dtype)
    k_w = k_h.to(work_dtype)
    v_w = v_h.to(work_dtype)
    a_w = alpha_h.to(work_dtype)
    b_w = beta_h.to(work_dtype)

    ks = k_w.reshape(BH, T, D).unbind(1)
    bks = (b_w.unsqueeze(-1) * k_w).reshape(BH, T, D).unbind(1)
    vs = v_w.reshape(BH, T, D).unbind(1)
    alphas = a_w.reshape(BH, T, 1, 1).unbind(1)

    state = k_w.new_zeros(BH, D, D)
    if last_only:
        for t in range(T):
            state = state * alphas[t]
            res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
            state = state + torch.bmm(bks[t].unsqueeze(2), res)
        q_last = q_w[:, :, -1:].reshape(BH, 1, D)
        out = torch.bmm(q_last, state).view(B, H, 1, D)
        if not return_bhtd:
            out = out.transpose(1, 2)
        return out.to(q_h.dtype), (state.view(B, H, D, D) if need_state else None)

    qs = q_w.reshape(BH, T, D).unbind(1)
    outputs = []
    for t in range(T):
        state = state * alphas[t]
        res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
        state = state + torch.bmm(bks[t].unsqueeze(2), res)
        outputs.append(torch.bmm(qs[t].unsqueeze(1), state).squeeze(1))
    out = torch.stack(outputs, dim=1).view(B, H, T, D)
    if not return_bhtd:
        out = out.transpose(1, 2)
    return out.to(q_h.dtype), (state.view(B, H, D, D) if need_state else None)


def gdn_wy_precompute(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """Precompute query-independent WY chunk factors `(kc, decay_causal, U, G, state_in, e_in)`
    for repeated exact `q_h` / `B_h` evaluations on fixed `(k_h, v_h, decay_h, beta_h)`."""
    _B, _H, T, _D = k_h.shape
    work_dtype = torch.float32 if k_h.dtype in (torch.float16, torch.bfloat16) else k_h.dtype
    k_w = k_h.to(work_dtype)
    v_w = v_h.to(work_dtype)
    g_w = decay_h.to(work_dtype)
    b_w = beta_h.to(work_dtype)

    state: torch.Tensor | None = None
    chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
    for start in range(0, T, GDN_WY_CHUNK_SIZE):
        end = min(start + GDN_WY_CHUNK_SIZE, T)
        C = end - start
        is_last = end == T
        tril = gdn_tril_mask(C, k_w.device, work_dtype)

        kc = k_w[:, :, start:end]
        vc = v_w[:, :, start:end]
        gc = g_w[:, :, start:end]
        bc = b_w[:, :, start:end]

        G = gc.cumsum(dim=-1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        decay_causal = (diff * tril).exp() * tril

        kk = torch.matmul(kc, kc.transpose(-2, -1))
        M = (bc.unsqueeze(-1) * decay_causal) * kk
        state_in = state
        if state_in is None:
            rhs = bc.unsqueeze(-1) * vc
            e_in = None
        else:
            e_in = G.exp().unsqueeze(-1)
            rhs = bc.unsqueeze(-1) * (vc - torch.matmul(e_in * kc, state_in))

        U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        if not last_only or is_last:
            chunks.append((kc, decay_causal, U, G, state_in, e_in))

        if not is_last:
            G_end = G[:, :, -1:]
            end_decay = (G_end - G).exp().unsqueeze(-1)
            state_write = torch.matmul(kc.transpose(-2, -1), end_decay * U)
            state = state_write if state_in is None else G_end.exp().unsqueeze(-1) * state_in + state_write

    return chunks


def gdn_wy_query(
    q_h: torch.Tensor,
    cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Evaluate exact bGDN output `[B, Tq, H, D]` for `q_h [B, H, Tq, D]` using `gdn_wy_precompute`."""
    work_dtype = cache[0][0].dtype
    q_w = q_h.to(work_dtype)
    if last_only:
        kc, decay_causal, U, G, state_in, _ = cache[-1]
        qc_last = q_w[:, :, -1:]
        a_last = decay_causal[:, :, -1:, :] * torch.matmul(qc_last, kc.transpose(-2, -1))
        oc = torch.matmul(a_last, U)
        if state_in is not None:
            e_last = G[:, :, -1:].exp().unsqueeze(-1)
            oc = oc + torch.matmul(e_last * qc_last, state_in)
        return oc.transpose(1, 2).to(q_h.dtype)

    chunks_out: list[torch.Tensor] = []
    pos = 0
    for kc, decay_causal, U, _G, state_in, e_in in cache:
        C = kc.shape[2]
        qc = q_w[:, :, pos : pos + C]
        pos += C
        a = decay_causal * torch.matmul(qc, kc.transpose(-2, -1))
        oc = torch.matmul(a, U)
        if state_in is not None and e_in is not None:
            oc = oc + torch.matmul(e_in * qc, state_in)
        chunks_out.append(oc)
    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    return out_h.transpose(1, 2).to(q_h.dtype)


def gdn_recurrence_wy(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
    need_state: bool = False,
    return_bhtd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact parallel chunked WY delta-rule recurrence (differentiable, GPU & CPU fast path)."""
    B, H, T, D = k_h.shape
    work_dtype = torch.float32 if k_h.dtype in (torch.float16, torch.bfloat16) else k_h.dtype
    q_w = q_h.to(work_dtype)
    k_w = k_h.to(work_dtype)
    v_w = v_h.to(work_dtype)
    g_w = decay_h.to(work_dtype)
    b_w = beta_h.to(work_dtype)

    if T <= GDN_WY_CHUNK_SIZE and not need_state:
        BH = B * H
        tril = gdn_tril_mask(T, k_w.device, work_dtype)
        k3 = k_w.reshape(BH, T, D)
        v3 = v_w.reshape(BH, T, D)
        g3 = g_w.reshape(BH, T)
        b3 = b_w.reshape(BH, T)

        G = g3.cumsum(dim=-1)
        decay_causal = ((G.unsqueeze(-1) - G.unsqueeze(-2)) * tril).exp() * tril
        M = (b3.unsqueeze(-1) * decay_causal) * torch.bmm(k3, k3.transpose(-2, -1))
        U = torch.linalg.solve_triangular(M, b3.unsqueeze(-1) * v3, upper=False, unitriangular=True)

        if last_only:
            q3 = q_w[:, :, -1:].reshape(BH, 1, D)
            a_last = decay_causal[:, -1:, :] * torch.bmm(q3, k3.transpose(-2, -1))
            out_h = torch.bmm(a_last, U).view(B, H, 1, D)
        else:
            q3 = q_w.reshape(BH, T, D)
            a = decay_causal * torch.bmm(q3, k3.transpose(-2, -1))
            out_h = torch.bmm(a, U).view(B, H, T, D)
        if not return_bhtd:
            out_h = out_h.transpose(1, 2)
        return out_h.to(q_h.dtype), None

    state: torch.Tensor | None = None
    chunks_out: list[torch.Tensor] = []

    for start in range(0, T, GDN_WY_CHUNK_SIZE):
        end = min(start + GDN_WY_CHUNK_SIZE, T)
        C = end - start
        is_last = end == T
        tril = gdn_tril_mask(C, k_w.device, work_dtype)

        kc = k_w[:, :, start:end]
        vc = v_w[:, :, start:end]
        gc = g_w[:, :, start:end]
        bc = b_w[:, :, start:end]

        G = gc.cumsum(dim=-1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        decay_causal = (diff * tril).exp() * tril

        kk = torch.matmul(kc, kc.transpose(-2, -1))
        M = (bc.unsqueeze(-1) * decay_causal) * kk
        if state is None:
            rhs = bc.unsqueeze(-1) * vc
        else:
            e_c = G.exp().unsqueeze(-1)
            rhs = bc.unsqueeze(-1) * (vc - torch.matmul(e_c * kc, state))

        U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

        if not last_only or is_last:
            if last_only:
                qc_last = q_w[:, :, -1:]
                a_last = decay_causal[:, :, -1:, :] * torch.matmul(qc_last, kc.transpose(-2, -1))
                oc = torch.matmul(a_last, U)
                if state is not None:
                    e_last = G[:, :, -1:].exp().unsqueeze(-1)
                    oc = oc + torch.matmul(e_last * qc_last, state)
                chunks_out.append(oc)
            else:
                qc = q_w[:, :, start:end]
                a = decay_causal * torch.matmul(qc, kc.transpose(-2, -1))
                oc = torch.matmul(a, U)
                if state is not None:
                    e_c = G.exp().unsqueeze(-1)
                    oc = oc + torch.matmul(e_c * qc, state)
                chunks_out.append(oc)

        if not is_last or need_state:
            G_end = G[:, :, -1:]
            end_decay = (G_end - G).exp().unsqueeze(-1)
            state_write = torch.matmul(kc.transpose(-2, -1), end_decay * U)
            state = state_write if state is None else G_end.exp().unsqueeze(-1) * state + state_write

    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    if not return_bhtd:
        out_h = out_h.transpose(1, 2)
    return out_h.to(q_h.dtype), state


def gdn_recurrence(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor | None,
    beta_h: torch.Tensor,
    *,
    decay_h: torch.Tensor | None = None,
    b_logits: torch.Tensor | None = None,
    raw_decay: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    last_only: bool = False,
    need_state: bool = False,
    allow_fla: bool = True,
    return_bhtd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified exact bGDN recurrence dispatcher (FLA on CUDA -> WY -> sequential fallback).

    Inputs use `[B, H, T, D]` layout (`q_h` already routed by `B_h` and scaled by `D**-0.5`);
    returns `(output [B, Tq, H, D] or [B, H, Tq, D] if return_bhtd, final_state [B, H, D, D] | None)`.
    """
    T, D = k_h.shape[2], k_h.shape[3]
    if (
        allow_fla
        and not last_only
        and b_logits is not None
        and (decay_h is not None or (raw_decay is not None and A_log is not None and dt_bias is not None))
        and k_h.dtype != torch.float64
        and should_use_fla_gdn(k_h.device, T, D)
    ):
        out, st = fla_gdn_recurrence(
            q=q_h.transpose(1, 2),
            k=k_h.transpose(1, 2),
            v=v_h.transpose(1, 2),
            scale=1.0,
            b_logits=b_logits,
            decay=None if (raw_decay is not None and A_log is not None and dt_bias is not None) else decay_h.transpose(1, 2),
            raw_decay=raw_decay,
            A_log=A_log,
            dt_bias=dt_bias,
            need_state=need_state,
        )
        out = out.transpose(1, 2) if return_bhtd else out
        return out.to(q_h.dtype), st

    if decay_h is not None and (k_h.device.type != "cpu" or D > 8 or T >= 4):
        return gdn_recurrence_wy(
            q_h, k_h, v_h, decay_h, beta_h, last_only=last_only, need_state=need_state, return_bhtd=return_bhtd
        )

    assert alpha_h is not None or decay_h is not None
    alpha_eff = decay_h.exp() if alpha_h is None else alpha_h
    return gdn_recurrence_seq(
        q_h, k_h, v_h, alpha_eff, beta_h, last_only=last_only, need_state=need_state, return_bhtd=return_bhtd
    )
