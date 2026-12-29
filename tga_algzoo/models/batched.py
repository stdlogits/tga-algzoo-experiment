"""Batched multi-seed training for identical model configurations.

Stacks S independently initialized seeds of the same ``ModelConfig`` along a leading
seed axis so all S models execute in the same GPU/CPU kernels (one ``bmm``/``conv1d``/
``SDPA``/``solve_triangular`` and one unified ``NorMuonH`` + ``NAdam`` step per
iteration). Gradients, optimizer states, data streams, and exported checkpoints are
mathematically identical to S separate ``train()`` runs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from sprout.gdn_ops import (
    causal_mask,
    fla_gdn_recurrence,
    gdn_recurrence,
    l2norm as _l2norm,
    should_use_fla_gdn,
)
from sprout.kda_ops import fla_kda_recurrence, kda_recurrence, should_use_fla_kda
from .arch import ModelConfig, build_model, count_parameters
from .optim import (
    DEFAULT_LR,
    WSDSchedule,
    apply_schedule,
    build_optimizers_from_named,
)
from tga_algzoo.runtime import (
    autocast_ctx,
    configure_cuda_backend,
    parse_amp_dtype,
    resolve_device,
    save_state_dict_checkpoint,
    to_device_async,
)
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    sample_batch,
    sample_inputs,
    seed_step_generator,
    step_generator,
    task_targets,
)
from .train import TrainConfig


class _MPSBatchedLinear(torch.autograd.Function):
    """Zero-stack batched linear on MPS using direct MPSMatrixMultiplication (`torch.mm(..., out=...)`).

    Avoids both `torch.stack` output/grad copies and MPSGraph cache thrashing from `torch.bmm`.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        S = x.shape[0]
        in_dim = w.shape[2]
        out_dim = w.shape[1]
        x2 = x.reshape(S, -1, in_dim)
        w_t = w if w.dtype == x2.dtype else w.to(x2.dtype)
        ctx.save_for_backward(x2, w_t)
        ctx.x_shape = x.shape
        ctx.w_dtype = w.dtype
        out = x2.new_empty(S, x2.shape[1], out_dim)
        wt = w_t.transpose(1, 2)
        for s in range(S):
            torch.mm(x2[s], wt[s], out=out[s])
        return out.view(*x.shape[:-1], out_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w_t = ctx.saved_tensors
        S = x2.shape[0]
        g2 = grad_out.reshape(S, -1, w_t.shape[1])
        gx = None
        gw = None
        if ctx.needs_input_grad[0]:
            gx = x2.new_empty(x2.shape)
            for s in range(S):
                torch.mm(g2[s], w_t[s], out=gx[s])
            gx = gx.view(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            gw = w_t.new_empty(w_t.shape)
            for s in range(S):
                torch.mm(g2[s].t(), x2[s], out=gw[s])
            if gw.dtype != ctx.w_dtype:
                gw = gw.to(ctx.w_dtype)
        return gx, gw


def _blinear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Batched linear over leading seed dim S: x [S, ..., in] @ w [S, out, in]^T."""
    if x.device.type == "mps":
        return _MPSBatchedLinear.apply(x, w)
    S = x.shape[0]
    out_dim = w.shape[1]
    in_dim = w.shape[2]
    y = torch.bmm(x.reshape(S, -1, in_dim), w.transpose(1, 2))
    return y.view(*x.shape[:-1], out_dim)


def _brmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Batched RMSNorm over leading seed dim S: x [S, ..., d], weight [S, d]."""
    d = weight.shape[-1]
    view_shape = (weight.shape[0],) + (1,) * (x.ndim - 2) + (d,)
    return (F.rms_norm(x.float(), (d,), None, eps) * weight.float().view(view_shape)).to(x.dtype)


class _BatchedBlockRouter(nn.Module):
    def __init__(self, routers: list[nn.Module]) -> None:
        super().__init__()
        r0 = routers[0]
        self.d_model = r0.d_model
        self.n_sources = r0.n_sources
        self.eps = r0.eps
        self.query = nn.Parameter(torch.stack([r.query.detach() for r in routers]))  # [S, d]
        self.bias = nn.Parameter(torch.stack([r.bias.detach() for r in routers]))    # [S, N]

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        return [
            (f"{prefix}.query", self.query),
            (f"{prefix}.bias", self.bias),
        ]

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        # sources: list of N tensors shaped [S, B, T, d]
        if self.n_sources == 2:
            s0, s1 = sources
            S = s0.shape[0]
            q = self.query.to(s0.dtype).view(S, 1, 1, self.d_model)
            l0 = (s0 * q).float().sum(dim=-1) * torch.rsqrt(s0.float().square().mean(dim=-1) + self.eps)
            l1 = (s1 * q).float().sum(dim=-1) * torch.rsqrt(s1.float().square().mean(dim=-1) + self.eps)
            db = (self.bias[:, 1] - self.bias[:, 0]).float().view(S, 1, 1)
            w1 = torch.sigmoid(l1 - l0 + db).to(s0.dtype).unsqueeze(-1)
            return s0 + w1 * (s1 - s0)
        values = torch.stack(sources, dim=0)  # [N, S, B, T, d]
        q = self.query.to(values.dtype).view(1, values.shape[1], 1, 1, self.d_model)
        dots = (values * q).float().sum(dim=-1)
        inv_rms = torch.rsqrt(values.float().square().mean(dim=-1) + self.eps)
        b = self.bias.float().transpose(0, 1).unsqueeze(-1).unsqueeze(-1)  # [N, S, 1, 1]
        logits = dots * inv_rms + b
        weights = logits.softmax(dim=0)
        return (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=0)


class _BatchedBTGAAttention(nn.Module):
    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        m0 = modules[0]
        self.d_model = m0.d_model
        self.n_heads = m0.n_heads
        self.n_kv_heads = m0.n_kv_heads
        self.head_dim = m0.head_dim
        self.q_dim = m0.q_dim
        self.kv_dim = m0.kv_dim
        self.kv_repeat = m0.kv_repeat
        self.causal = m0.causal
        self.eps = m0.eps

        self.q_proj = nn.Parameter(torch.stack([m.q_proj.weight.detach() for m in modules]))
        self.k_proj = nn.Parameter(torch.stack([m.k_proj.weight.detach() for m in modules]))
        self.v_proj = nn.Parameter(torch.stack([m.v_proj.weight.detach() for m in modules]))
        self.o_proj = nn.Parameter(torch.stack([m.o_proj.weight.detach() for m in modules]))
        self.gate_proj = nn.Parameter(torch.stack([m.gate_proj.weight.detach() for m in modules]))
        self.q_norm = nn.Parameter(torch.stack([m.q_norm.weight.detach() for m in modules]))
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.stack([m.qk_bilinear.detach() for m in modules]).reshape(-1, self.head_dim, self.head_dim)
            )
            if m0.qk_bilinear is not None
            else None
        )

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries = [
            (f"{prefix}.q_proj.weight", self.q_proj),
            (f"{prefix}.k_proj.weight", self.k_proj),
            (f"{prefix}.v_proj.weight", self.v_proj),
            (f"{prefix}.o_proj.weight", self.o_proj),
            (f"{prefix}.gate_proj.weight", self.gate_proj),
            (f"{prefix}.q_norm.weight", self.q_norm),
        ]
        if self.qk_bilinear is not None:
            entries.append((f"{prefix}.qk_bilinear", self.qk_bilinear))
        return entries

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        S, B, T, _ = x.shape
        if T == 0:
            return x.new_empty((S, B, 0, self.d_model))
        H, H_kv, D_h = self.n_heads, self.n_kv_heads, self.head_dim
        q_dim, kv_dim = self.q_dim, self.kv_dim
        b_mat = self.qk_bilinear.view(S, H, D_h, D_h).float() if self.qk_bilinear is not None else None

        if last_only:
            kv = _blinear(x, torch.cat((self.k_proj, self.v_proj), dim=1))
            k_pre, v = kv.split((kv_dim, kv_dim), dim=-1)
            k_pre = k_pre.view(S, B, T, H_kv, D_h)
            v = v.view(S, B, T, H_kv, D_h)

            x_last = x[:, :, -1:]
            qg = _blinear(x_last, torch.cat((self.q_proj, self.gate_proj), dim=1))
            q_pre, g_pre = qg.split((q_dim, q_dim), dim=-1)
            q_pre = q_pre.view(S, B, 1, H, D_h)

            q = F.rms_norm(F.silu(q_pre.float().contiguous()), (D_h,), None, self.eps) * self.q_norm.float().view(
                S, 1, 1, H, D_h
            )
            if b_mat is not None:
                q_sh = q.squeeze(2).transpose(1, 2).reshape(S * H, B, D_h)
                q_h = (
                    torch.bmm(q_sh, (b_mat * (1.0 / math.sqrt(D_h))).reshape(S * H, D_h, D_h))
                    .view(S, H, B, 1, D_h)
                    .transpose(1, 2)
                    .reshape(S * B * H, 1, D_h)
                )
            else:
                q_h = (q.transpose(2, 3) * (1.0 / math.sqrt(D_h))).reshape(S * B * H, 1, D_h)
            k = F.rms_norm(F.silu(k_pre.float().contiguous()), (D_h,), None, self.eps)

            if self.kv_repeat > 1:
                k = k.repeat_interleave(self.kv_repeat, dim=3)
                v = v.repeat_interleave(self.kv_repeat, dim=3)

            k_h = k.transpose(2, 3).reshape(S * B * H, T, D_h)
            v_h = v.transpose(2, 3).float().reshape(S * B * H, T, D_h)
            scores = torch.bmm(q_h, k_h.transpose(-2, -1))
            attn_out = (
                torch.bmm(F.softmax(scores, dim=-1), v_h)
                .view(S, B, H, 1, D_h)
                .transpose(2, 3)
                .reshape(S, B, 1, q_dim)
                .to(x.dtype)
            )
            attn_gate = torch.sigmoid(g_pre.float().contiguous()).to(x.dtype)
            return _blinear(attn_gate * attn_out, self.o_proj)

        qkvg = _blinear(
            x, torch.cat((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), dim=1)
        )
        if H_kv == H:
            qk_pre, v, g_pre = qkvg.split((2 * q_dim, kv_dim, q_dim), dim=-1)
            qk_norm = F.rms_norm(
                F.silu(qk_pre.float().contiguous()).view(S, B, T, 2 * H, D_h), (D_h,), None, self.eps
            )
            q_base, k = qk_norm.split((H, H), dim=3)
            q = q_base * self.q_norm.float().view(S, 1, 1, H, D_h)
        else:
            q_pre, k_pre, v, g_pre = qkvg.split(
                (q_dim, kv_dim, kv_dim, q_dim), dim=-1
            )
            q = F.rms_norm(
                F.silu(q_pre.float().contiguous()).view(S, B, T, H, D_h), (D_h,), None, self.eps
            ) * self.q_norm.float().view(S, 1, 1, H, D_h)
            k = F.rms_norm(
                F.silu(k_pre.float().contiguous()).view(S, B, T, H_kv, D_h), (D_h,), None, self.eps
            )

        if b_mat is not None:
            q_sh = q.to(x.dtype).permute(0, 3, 1, 2, 4).reshape(S * H, B * T, D_h)
            q_routed = torch.bmm(q_sh, b_mat.to(x.dtype).reshape(S * H, D_h, D_h)).view(S, H, B, T, D_h)
        else:
            q_routed = q.to(x.dtype).permute(0, 3, 1, 2, 4).contiguous()
        attn_gate = torch.sigmoid(g_pre.float().contiguous()).to(x.dtype)

        if x.device.type == "mps" and T <= 32:
            k_sh = k.to(x.dtype).permute(0, 3, 1, 2, 4)
            v_sh = v.view(S, B, T, H_kv, D_h).permute(0, 3, 1, 2, 4)
            if self.kv_repeat > 1:
                k_sh = k_sh.repeat_interleave(self.kv_repeat, dim=1)
                v_sh = v_sh.repeat_interleave(self.kv_repeat, dim=1)
            n_shb = S * H * B
            scores = torch.bmm(
                q_routed.reshape(n_shb, T, D_h),
                k_sh.reshape(n_shb, T, D_h).transpose(-2, -1),
            ) * (D_h**-0.5)
            if self.causal:
                scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
            attn_out = (
                torch.bmm(F.softmax(scores, dim=-1), v_sh.reshape(n_shb, T, D_h))
                .view(S, H, B, T, D_h)
                .permute(0, 2, 3, 1, 4)
                .reshape(S, B, T, q_dim)
                .to(x.dtype)
            )
        else:
            q_h = q_routed.transpose(1, 2).reshape(S * B, H, T, D_h)
            k_h = k.to(x.dtype).transpose(2, 3).reshape(S * B, H_kv, T, D_h)
            v_h = v.view(S, B, T, H_kv, D_h).transpose(2, 3).reshape(S * B, H_kv, T, D_h)
            attn_out = (
                F.scaled_dot_product_attention(
                    q_h,
                    k_h,
                    v_h,
                    is_causal=self.causal,
                    enable_gqa=(self.kv_repeat > 1),
                )
                .transpose(1, 2)
                .reshape(S, B, T, q_dim)
                .to(x.dtype)
            )
        return _blinear(attn_gate * attn_out, self.o_proj)


class _BatchedGatedDeltaNet(nn.Module):
    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        m0 = modules[0]
        self.d_model = m0.d_model
        self.n_heads = m0.n_heads
        self.head_dim = m0.head_dim
        self.n_v_heads = m0.n_v_heads
        self.v_head_dim = m0.v_head_dim
        self.v_repeat = m0.v_repeat
        self.key_dim = m0.key_dim
        self.value_dim = m0.value_dim
        self.projection_size = m0.projection_size
        self.conv_size = m0.conv_size
        self.eps = m0.eps

        self.q_proj = nn.Parameter(torch.stack([m.q_proj.weight.detach() for m in modules]))
        self.k_proj = nn.Parameter(torch.stack([m.k_proj.weight.detach() for m in modules]))
        self.v_proj = nn.Parameter(torch.stack([m.v_proj.weight.detach() for m in modules]))
        self.q_conv = nn.Parameter(torch.stack([m.q_conv.weight.detach() for m in modules]))
        self.k_conv = nn.Parameter(torch.stack([m.k_conv.weight.detach() for m in modules]))
        self.v_conv = nn.Parameter(torch.stack([m.v_conv.weight.detach() for m in modules]))
        self.a_proj = nn.Parameter(torch.stack([m.a_proj.weight.detach() for m in modules]))
        self.b_proj = nn.Parameter(torch.stack([m.b_proj.weight.detach() for m in modules]))
        self.g_proj = nn.Parameter(torch.stack([m.g_proj.weight.detach() for m in modules]))
        self.A_log = nn.Parameter(torch.stack([m.A_log.detach() for m in modules]))
        self.dt_bias = nn.Parameter(torch.stack([m.dt_bias.detach() for m in modules]))
        self.output_norm = nn.Parameter(torch.stack([m.output_norm.weight.detach() for m in modules]))
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.stack([m.qk_bilinear.detach() for m in modules]).reshape(-1, self.head_dim, self.head_dim)
            )
            if m0.qk_bilinear is not None
            else None
        )
        self.o_proj = nn.Parameter(torch.stack([m.o_proj.weight.detach() for m in modules]))

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries = [
            (f"{prefix}.q_proj.weight", self.q_proj),
            (f"{prefix}.k_proj.weight", self.k_proj),
            (f"{prefix}.v_proj.weight", self.v_proj),
            (f"{prefix}.q_conv.weight", self.q_conv),
            (f"{prefix}.k_conv.weight", self.k_conv),
            (f"{prefix}.v_conv.weight", self.v_conv),
            (f"{prefix}.a_proj.weight", self.a_proj),
            (f"{prefix}.b_proj.weight", self.b_proj),
            (f"{prefix}.g_proj.weight", self.g_proj),
            (f"{prefix}.A_log", self.A_log),
            (f"{prefix}.dt_bias", self.dt_bias),
            (f"{prefix}.output_norm.weight", self.output_norm),
            (f"{prefix}.o_proj.weight", self.o_proj),
        ]
        if self.qk_bilinear is not None:
            entries.append((f"{prefix}.qk_bilinear", self.qk_bilinear))
        return entries

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        """Batched causal depthwise conv on [S, B, T, 2*key_dim + value_dim]."""
        S, B, T, C3 = qkv.shape
        K = self.conv_size
        w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)  # [S, C3, 1, K]
        if K == 1:
            return qkv * w_cat.reshape(S, 1, 1, C3)
        wf = w_cat.squeeze(2).permute(2, 0, 1).unsqueeze(2).unsqueeze(3)  # [K, S, 1, 1, C3]
        xp = F.pad(qkv, (0, 0, K - 1, 0))
        out = xp[:, :, K - 1 :] * wf[K - 1]
        for lag in range(1, K):
            out = out + xp[:, :, K - 1 - lag : T + K - 1 - lag] * wf[K - 1 - lag]
        return out

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        S, B, T, _ = x.shape
        if T == 0:
            return x.new_empty((S, B, 0, self.d_model))
        H_k, D_k = self.n_heads, self.head_dim
        H_v, D_v = self.n_v_heads, self.v_head_dim
        k_dim, v_dim = self.key_dim, self.value_dim
        qkv_dim = 2 * k_dim + v_dim

        if last_only:
            qkvab = _blinear(
                x, torch.cat((self.q_proj, self.k_proj, self.v_proj, self.a_proj, self.b_proj), dim=1)
            )
            qkv, raw_decay, b_logits = qkvab.split((qkv_dim, H_v, H_v), dim=-1)
            gate_logits = _blinear(x[:, :, -1:], self.g_proj)
        else:
            qkvabg = _blinear(
                x,
                torch.cat(
                    (self.q_proj, self.k_proj, self.v_proj, self.a_proj, self.b_proj, self.g_proj),
                    dim=1,
                ),
            )
            qkv, raw_decay, b_logits, gate_logits = qkvabg.split(
                (qkv_dim, H_v, H_v, v_dim), dim=-1
            )

        rec_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else torch.float32
        b_mat = (
            self.qk_bilinear.view(S, H_k, D_k, D_k).to(rec_dtype)
            if self.qk_bilinear is not None
            else None
        )
        decay = -self.A_log.float().exp().view(S, 1, 1, H_v) * F.softplus(
            raw_decay.float() + self.dt_bias.float().view(S, 1, 1, H_v)
        )
        # On MPS with autograd and T > 1, running the full recurrence and slicing the last token
        # reuses the same bmm shapes as non-last layers, avoiding MPS's 15-entry bmm cache cliff.
        rec_last_only = last_only and not (
            x.device.type == "mps" and torch.is_grad_enabled() and T > 1
        )
        rec_t = 1 if rec_last_only else T
        out_t = 1 if last_only else T
        use_fla = (
            not rec_last_only
            and qkv.dtype != torch.float64
            and should_use_fla_gdn(x.device, T, D_k)
        )
        scale = D_k**-0.5

        if use_fla:
            if self.conv_size > 1:
                K = self.conv_size
                w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)
                x_bct = qkv.permute(1, 0, 3, 2).reshape(B, S * qkv_dim, T)
                y_bct = F.conv1d(x_bct, w_cat.reshape(S * qkv_dim, 1, K), padding=K - 1, groups=S * qkv_dim)[:, :, :T]
                y_act = F.silu(y_bct.float())
                qk_act_b, v_act_b = y_act.view(B, S, qkv_dim, T).split((2 * k_dim, v_dim), dim=2)
                if b_mat is not None:
                    q_act_b, k_act_b = qk_act_b.view(B, S, 2, H_k, D_k, T).unbind(2)
                    q_sh = (
                        _l2norm(q_act_b.permute(1, 2, 0, 4, 3).contiguous(), self.eps)
                        .to(rec_dtype)
                        .reshape(S * H_k, B * T, D_k)
                    )
                    q_bthd = (
                        torch.bmm(q_sh, b_mat.reshape(S * H_k, D_k, D_k))
                        .view(S, H_k, B, T, D_k)
                        .permute(0, 2, 3, 1, 4)
                        .contiguous()
                        .reshape(S * B, T, H_k, D_k)
                    )
                    k_bthd = (
                        _l2norm(k_act_b.permute(1, 0, 4, 2, 3).contiguous(), self.eps)
                        .to(rec_dtype)
                        .reshape(S * B, T, H_k, D_k)
                    )
                else:
                    qk_bthd = qk_act_b.view(B, S, 2, H_k, D_k, T).permute(2, 1, 0, 5, 3, 4).contiguous()
                    qk_norm = _l2norm(qk_bthd, self.eps)
                    q_bthd = qk_norm[0].to(rec_dtype).reshape(S * B, T, H_k, D_k)
                    k_bthd = qk_norm[1].to(rec_dtype).reshape(S * B, T, H_k, D_k)
                v_bthd = (
                    v_act_b.view(B, S, H_v, D_v, T)
                    .permute(1, 0, 4, 2, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, T, H_v, D_v)
                )
            else:
                qkv_pre = self._fused_causal_conv(qkv)
                qkv_act = F.silu(qkv_pre.float())
                qk_act, v_act = qkv_act.split((2 * k_dim, v_dim), dim=-1)
                qk_norm = _l2norm(qk_act.view(S, B, T, 2 * H_k, D_k), self.eps)
                q_f_unit, k_f = qk_norm.split((H_k, H_k), dim=3)
                if b_mat is not None:
                    q_bthd = (
                        torch.matmul(q_f_unit.to(rec_dtype).transpose(2, 3), b_mat.unsqueeze(1))
                        .transpose(2, 3)
                        .contiguous()
                        .reshape(S * B, T, H_k, D_k)
                    )
                else:
                    q_bthd = q_f_unit.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                        S * B, T, H_k, D_k
                    )
                k_bthd = k_f.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, T, H_k, D_k
                )
                v_bthd = v_act.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, T, H_v, D_v
                )
            out_rec, _ = fla_gdn_recurrence(
                q=q_bthd,
                k=k_bthd,
                v=v_bthd,
                scale=scale,
                b_logits=b_logits.reshape(S * B, T, H_v),
                decay=decay.reshape(S * B, T, H_v),
            )
            normalized = (
                F.rms_norm(out_rec.reshape(S, B, out_t, H_v, D_v).float(), (D_v,), None, self.eps)
                * self.output_norm.float().view(S, 1, 1, 1, D_v)
            ).to(x.dtype)
        else:
            if qkv.device.type in ("mps", "cuda") and self.conv_size > 1:
                K = self.conv_size
                w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)
                x_bct = qkv.permute(1, 0, 3, 2).reshape(B, S * qkv_dim, T)
                y_bct = F.conv1d(x_bct, w_cat.reshape(S * qkv_dim, 1, K), padding=K - 1, groups=S * qkv_dim)[:, :, :T]
                y_act = F.silu(y_bct.float())
                qk_act_b, v_act_b = y_act.view(B, S, qkv_dim, T).split((2 * k_dim, v_dim), dim=2)
                qk_h = qk_act_b.view(B, S, 2, H_k, D_k, T).permute(2, 1, 0, 3, 5, 4).contiguous()
                qk_norm = _l2norm(qk_h, self.eps)
                q_src = qk_norm[0][:, :, :, -1:] if rec_last_only else qk_norm[0]
                if b_mat is not None:
                    q_sh = (
                        q_src.transpose(1, 2)
                        .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                        .reshape(S * H_k, B * rec_t, D_k)
                    )
                    q_h = (
                        torch.bmm(q_sh, (b_mat * scale).reshape(S * H_k, D_k, D_k))
                        .view(S, H_k, B, rec_t, D_k)
                        .transpose(1, 2)
                        .reshape(S * B, H_k, rec_t, D_k)
                    )
                else:
                    q_h = (q_src.to(rec_dtype) * scale).reshape(S * B, H_k, rec_t, D_k)
                k_h = qk_norm[1].to(rec_dtype).reshape(S * B, H_k, T, D_k)
                v_h = (
                    v_act_b.view(B, S, H_v, D_v, T)
                    .permute(1, 0, 2, 4, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, H_v, T, D_v)
                )
            else:
                qkv_pre = self._fused_causal_conv(qkv)
                qkv_act = F.silu(qkv_pre.float())
                qk_act, v_act = qkv_act.split((2 * k_dim, v_dim), dim=-1)
                qk_norm = _l2norm(qk_act.view(S, B, T, 2 * H_k, D_k), self.eps)
                q_f_unit, k_f = qk_norm.split((H_k, H_k), dim=3)
                k_h = k_f.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, H_k, T, D_k
                )
                v_h = (
                    v_act.view(S, B, T, H_v, D_v)
                    .transpose(2, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, H_v, T, D_v)
                )
                q_in = q_f_unit[:, :, -1:] if rec_last_only else q_f_unit
                if b_mat is not None:
                    q_h = torch.matmul(
                        q_in.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format),
                        (b_mat * scale).unsqueeze(1),
                    ).reshape(S * B, H_k, rec_t, D_k)
                else:
                    q_h = (
                        q_in.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format) * scale
                    ).reshape(S * B, H_k, rec_t, D_k)

            decay_h = decay.transpose(2, 3).reshape(S * B, H_v, T)
            beta_h = (2.0 * torch.sigmoid(b_logits.float())).transpose(2, 3).reshape(S * B, H_v, T)

            out_rec, _ = gdn_recurrence(
                q_h,
                k_h,
                v_h,
                None,
                beta_h,
                decay_h=decay_h,
                b_logits=None,
                last_only=rec_last_only,
                allow_fla=False,
                return_bhtd=True,
            )
            if last_only and not rec_last_only:
                out_rec = out_rec[:, :, -1:]
            # Apply RMSNorm on contiguous [S, B, H_v, out_t, D_v] before transposing H_v and T.
            normalized = (
                F.rms_norm(out_rec.reshape(S, B, H_v, out_t, D_v).float(), (D_v,), None, self.eps)
                * self.output_norm.float().view(S, 1, 1, 1, D_v)
            ).transpose(2, 3).to(x.dtype)
        attn_gate = torch.sigmoid(
            gate_logits.view(S, B, out_t, H_v, D_v).to(dtype=torch.float32, memory_format=torch.contiguous_format)
        ).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(S, B, out_t, v_dim)
        return _blinear(ov_units, self.o_proj)


class _BatchedKimiDeltaAttention(nn.Module):
    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        m0 = modules[0]
        self.d_model = m0.d_model
        self.n_heads = m0.n_heads
        self.head_dim = m0.head_dim
        self.n_v_heads = m0.n_v_heads
        self.v_head_dim = m0.v_head_dim
        self.v_repeat = m0.v_repeat
        self.key_dim = m0.key_dim
        self.value_dim = m0.value_dim
        self.gate_dim = m0.gate_dim
        self.projection_size = m0.projection_size
        self.conv_size = m0.conv_size
        self.decay_lower_bound = m0.decay_lower_bound
        self.safe_gate = m0.safe_gate
        self.eps = m0.eps

        self.q_proj = nn.Parameter(torch.stack([m.q_proj.weight.detach() for m in modules]))
        self.k_proj = nn.Parameter(torch.stack([m.k_proj.weight.detach() for m in modules]))
        self.v_proj = nn.Parameter(torch.stack([m.v_proj.weight.detach() for m in modules]))
        self.q_conv = nn.Parameter(torch.stack([m.q_conv.weight.detach() for m in modules]))
        self.k_conv = nn.Parameter(torch.stack([m.k_conv.weight.detach() for m in modules]))
        self.v_conv = nn.Parameter(torch.stack([m.v_conv.weight.detach() for m in modules]))
        self.f_proj = nn.Parameter(torch.stack([m.f_proj.weight.detach() for m in modules]))
        self.b_proj = nn.Parameter(torch.stack([m.b_proj.weight.detach() for m in modules]))
        self.g_proj = nn.Parameter(torch.stack([m.g_proj.weight.detach() for m in modules]))
        self.A_log = nn.Parameter(torch.stack([m.A_log.detach() for m in modules]))
        self.dt_bias = nn.Parameter(torch.stack([m.dt_bias.detach() for m in modules]))
        self.output_norm = nn.Parameter(torch.stack([m.output_norm.weight.detach() for m in modules]))
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.stack([m.qk_bilinear.detach() for m in modules]).reshape(-1, self.head_dim, self.head_dim)
            )
            if m0.qk_bilinear is not None
            else None
        )
        self.o_proj = nn.Parameter(torch.stack([m.o_proj.weight.detach() for m in modules]))

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries = [
            (f"{prefix}.q_proj.weight", self.q_proj),
            (f"{prefix}.k_proj.weight", self.k_proj),
            (f"{prefix}.v_proj.weight", self.v_proj),
            (f"{prefix}.q_conv.weight", self.q_conv),
            (f"{prefix}.k_conv.weight", self.k_conv),
            (f"{prefix}.v_conv.weight", self.v_conv),
            (f"{prefix}.f_proj.weight", self.f_proj),
            (f"{prefix}.b_proj.weight", self.b_proj),
            (f"{prefix}.g_proj.weight", self.g_proj),
            (f"{prefix}.A_log", self.A_log),
            (f"{prefix}.dt_bias", self.dt_bias),
            (f"{prefix}.output_norm.weight", self.output_norm),
            (f"{prefix}.o_proj.weight", self.o_proj),
        ]
        if self.qk_bilinear is not None:
            entries.append((f"{prefix}.qk_bilinear", self.qk_bilinear))
        return entries

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        """Batched causal depthwise conv on [S, B, T, 2*key_dim + value_dim]."""
        S, B, T, C3 = qkv.shape
        K = self.conv_size
        w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)  # [S, C3, 1, K]
        if K == 1:
            return qkv * w_cat.reshape(S, 1, 1, C3)
        wf = w_cat.squeeze(2).permute(2, 0, 1).unsqueeze(2).unsqueeze(3)  # [K, S, 1, 1, C3]
        xp = F.pad(qkv, (0, 0, K - 1, 0))
        out = xp[:, :, K - 1 :] * wf[K - 1]
        for lag in range(1, K):
            out = out + xp[:, :, K - 1 - lag : T + K - 1 - lag] * wf[K - 1 - lag]
        return out

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        S, B, T, _ = x.shape
        if T == 0:
            return x.new_empty((S, B, 0, self.d_model))
        H_k, D_k = self.n_heads, self.head_dim
        H_v, D_v = self.n_v_heads, self.v_head_dim
        k_dim, v_dim, g_dim = self.key_dim, self.value_dim, self.gate_dim
        qkv_dim = 2 * k_dim + v_dim

        if last_only:
            qkvfb = _blinear(
                x, torch.cat((self.q_proj, self.k_proj, self.v_proj, self.f_proj, self.b_proj), dim=1)
            )
            qkv, raw_decay_flat, b_logits = qkvfb.split((qkv_dim, g_dim, H_v), dim=-1)
            gate_logits = _blinear(x[:, :, -1:], self.g_proj)
        else:
            qkvfbg = _blinear(
                x,
                torch.cat(
                    (self.q_proj, self.k_proj, self.v_proj, self.f_proj, self.b_proj, self.g_proj),
                    dim=1,
                ),
            )
            qkv, raw_decay_flat, b_logits, gate_logits = qkvfbg.split(
                (qkv_dim, g_dim, H_v, v_dim), dim=-1
            )

        rec_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16) else torch.float32
        b_mat = (
            self.qk_bilinear.view(S, H_k, D_k, D_k).to(rec_dtype)
            if self.qk_bilinear is not None
            else None
        )
        raw_decay = raw_decay_flat.view(S, B, T, H_v, D_k).float()
        shifted = raw_decay + self.dt_bias.float().view(S, 1, 1, H_v, D_k)
        a_exp = self.A_log.float().exp().view(S, 1, 1, H_v, 1)
        if self.decay_lower_bound is not None:
            decay = float(self.decay_lower_bound) * torch.sigmoid(a_exp * shifted)
        else:
            decay = -a_exp * F.softplus(shifted)
        # On MPS with autograd and T > 1, running the full recurrence and slicing the last token
        # reuses the same bmm shapes as non-last layers, avoiding MPS's 15-entry bmm cache cliff.
        rec_last_only = last_only and not (
            x.device.type == "mps" and torch.is_grad_enabled() and T > 1
        )
        rec_t = 1 if rec_last_only else T
        out_t = 1 if last_only else T
        use_fla = (
            not rec_last_only
            and qkv.dtype != torch.float64
            and should_use_fla_kda(x.device, T, D_k)
        )
        scale = D_k**-0.5

        if use_fla:
            if self.conv_size > 1:
                K = self.conv_size
                w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)
                x_bct = qkv.permute(1, 0, 3, 2).reshape(B, S * qkv_dim, T)
                y_bct = F.conv1d(x_bct, w_cat.reshape(S * qkv_dim, 1, K), padding=K - 1, groups=S * qkv_dim)[:, :, :T]
                y_act = F.silu(y_bct.float())
                qk_act_b, v_act_b = y_act.view(B, S, qkv_dim, T).split((2 * k_dim, v_dim), dim=2)
                if b_mat is not None:
                    q_act_b, k_act_b = qk_act_b.view(B, S, 2, H_k, D_k, T).unbind(2)
                    q_sh = (
                        _l2norm(q_act_b.permute(1, 2, 0, 4, 3).contiguous(), self.eps)
                        .to(rec_dtype)
                        .reshape(S * H_k, B * T, D_k)
                    )
                    q_bthd = (
                        torch.bmm(q_sh, b_mat.reshape(S * H_k, D_k, D_k))
                        .view(S, H_k, B, T, D_k)
                        .permute(0, 2, 3, 1, 4)
                        .contiguous()
                        .reshape(S * B, T, H_k, D_k)
                    )
                    k_bthd = (
                        _l2norm(k_act_b.permute(1, 0, 4, 2, 3).contiguous(), self.eps)
                        .to(rec_dtype)
                        .reshape(S * B, T, H_k, D_k)
                    )
                else:
                    qk_bthd = qk_act_b.view(B, S, 2, H_k, D_k, T).permute(2, 1, 0, 5, 3, 4).contiguous()
                    qk_norm = _l2norm(qk_bthd, self.eps)
                    q_bthd = qk_norm[0].to(rec_dtype).reshape(S * B, T, H_k, D_k)
                    k_bthd = qk_norm[1].to(rec_dtype).reshape(S * B, T, H_k, D_k)
                v_bthd = (
                    v_act_b.view(B, S, H_v, D_v, T)
                    .permute(1, 0, 4, 2, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, T, H_v, D_v)
                )
            else:
                qkv_pre = self._fused_causal_conv(qkv)
                qkv_act = F.silu(qkv_pre.float())
                qk_act, v_act = qkv_act.split((2 * k_dim, v_dim), dim=-1)
                qk_norm = _l2norm(qk_act.view(S, B, T, 2 * H_k, D_k), self.eps)
                q_f_unit, k_f = qk_norm.split((H_k, H_k), dim=3)
                if b_mat is not None:
                    q_bthd = (
                        torch.matmul(q_f_unit.to(rec_dtype).transpose(2, 3), b_mat.unsqueeze(1))
                        .transpose(2, 3)
                        .contiguous()
                        .reshape(S * B, T, H_k, D_k)
                    )
                else:
                    q_bthd = q_f_unit.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                        S * B, T, H_k, D_k
                    )
                k_bthd = k_f.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, T, H_k, D_k
                )
                v_bthd = v_act.to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, T, H_v, D_v
                )
            out_rec, _ = fla_kda_recurrence(
                q=q_bthd,
                k=k_bthd,
                v=v_bthd,
                scale=scale,
                b_logits=b_logits.reshape(S * B, T, H_v),
                decay=decay.reshape(S * B, T, H_v, D_k),
                lower_bound=self.decay_lower_bound,
                safe_gate=self.safe_gate,
            )
            normalized = (
                F.rms_norm(out_rec.reshape(S, B, out_t, H_v, D_v).float(), (D_v,), None, self.eps)
                * self.output_norm.float().view(S, 1, 1, 1, D_v)
            ).to(x.dtype)
        else:
            if qkv.device.type in ("mps", "cuda") and self.conv_size > 1:
                K = self.conv_size
                w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)
                x_bct = qkv.permute(1, 0, 3, 2).reshape(B, S * qkv_dim, T)
                y_bct = F.conv1d(x_bct, w_cat.reshape(S * qkv_dim, 1, K), padding=K - 1, groups=S * qkv_dim)[:, :, :T]
                y_act = F.silu(y_bct.float())
                qk_act_b, v_act_b = y_act.view(B, S, qkv_dim, T).split((2 * k_dim, v_dim), dim=2)
                qk_h = qk_act_b.view(B, S, 2, H_k, D_k, T).permute(2, 1, 0, 3, 5, 4).contiguous()
                qk_norm = _l2norm(qk_h, self.eps)
                q_src = qk_norm[0][:, :, :, -1:] if rec_last_only else qk_norm[0]
                if b_mat is not None:
                    q_sh = (
                        q_src.transpose(1, 2)
                        .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                        .reshape(S * H_k, B * rec_t, D_k)
                    )
                    q_h = (
                        torch.bmm(q_sh, (b_mat * scale).reshape(S * H_k, D_k, D_k))
                        .view(S, H_k, B, rec_t, D_k)
                        .transpose(1, 2)
                        .reshape(S * B, H_k, rec_t, D_k)
                    )
                else:
                    q_h = (q_src.to(rec_dtype) * scale).reshape(S * B, H_k, rec_t, D_k)
                k_h = qk_norm[1].to(rec_dtype).reshape(S * B, H_k, T, D_k)
                v_h = (
                    v_act_b.view(B, S, H_v, D_v, T)
                    .permute(1, 0, 2, 4, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, H_v, T, D_v)
                )
            else:
                qkv_pre = self._fused_causal_conv(qkv)
                qkv_act = F.silu(qkv_pre.float())
                qk_act, v_act = qkv_act.split((2 * k_dim, v_dim), dim=-1)
                qk_norm = _l2norm(qk_act.view(S, B, T, 2 * H_k, D_k), self.eps)
                q_f_unit, k_f = qk_norm.split((H_k, H_k), dim=3)
                k_h = k_f.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format).reshape(
                    S * B, H_k, T, D_k
                )
                v_h = (
                    v_act.view(S, B, T, H_v, D_v)
                    .transpose(2, 3)
                    .to(dtype=rec_dtype, memory_format=torch.contiguous_format)
                    .reshape(S * B, H_v, T, D_v)
                )
                q_in = q_f_unit[:, :, -1:] if rec_last_only else q_f_unit
                if b_mat is not None:
                    q_h = torch.matmul(
                        q_in.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format),
                        (b_mat * scale).unsqueeze(1),
                    ).reshape(S * B, H_k, rec_t, D_k)
                else:
                    q_h = (
                        q_in.transpose(2, 3).to(dtype=rec_dtype, memory_format=torch.contiguous_format) * scale
                    ).reshape(S * B, H_k, rec_t, D_k)

            decay_h = decay.transpose(2, 3).reshape(S * B, H_v, T, D_k)
            beta_h = (2.0 * torch.sigmoid(b_logits.float())).transpose(2, 3).reshape(S * B, H_v, T)

            out_rec, _ = kda_recurrence(
                q_h,
                k_h,
                v_h,
                None,
                beta_h,
                decay_h=decay_h,
                b_logits=None,
                lower_bound=self.decay_lower_bound,
                safe_gate=self.safe_gate,
                last_only=rec_last_only,
                allow_fla=False,
                return_bhtd=True,
            )
            if last_only and not rec_last_only:
                out_rec = out_rec[:, :, -1:]
            normalized = (
                F.rms_norm(out_rec.reshape(S, B, H_v, out_t, D_v).float(), (D_v,), None, self.eps)
                * self.output_norm.float().view(S, 1, 1, 1, D_v)
            ).transpose(2, 3).to(x.dtype)
        attn_gate = torch.sigmoid(
            gate_logits.view(S, B, out_t, H_v, D_v).to(dtype=torch.float32, memory_format=torch.contiguous_format)
        ).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(S, B, out_t, v_dim)
        return _blinear(ov_units, self.o_proj)


class _BatchedSwiGLUMLP(nn.Module):
    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        self.gate_proj = nn.Parameter(torch.stack([m.gate_proj.weight.detach() for m in modules]))
        self.up_proj = nn.Parameter(torch.stack([m.up_proj.weight.detach() for m in modules]))
        self.down_proj = nn.Parameter(torch.stack([m.down_proj.weight.detach() for m in modules]))

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        return [
            (f"{prefix}.gate_proj.weight", self.gate_proj),
            (f"{prefix}.up_proj.weight", self.up_proj),
            (f"{prefix}.down_proj.weight", self.down_proj),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = _blinear(x, torch.cat((self.gate_proj, self.up_proj), dim=1)).chunk(2, dim=-1)
        units = F.silu(gate.float()).to(x.dtype) * up
        return _blinear(units, self.down_proj)


class _BatchedBlock(nn.Module):
    def __init__(self, blocks: list[nn.Module], eps: float) -> None:
        super().__init__()
        b0 = blocks[0]
        self.eps = eps
        self.branch_scale = float(b0.branch_scale)
        self.attn_scale = nn.Parameter(torch.stack([b.attn_scale.detach() for b in blocks]))
        self.pre_attn_norm = nn.Parameter(
            torch.stack([b.pre_attn_norm.weight.detach() for b in blocks])
        )
        if b0.mixer == "bgdn":
            self.attn: nn.Module = _BatchedGatedDeltaNet([b.attn for b in blocks])
        elif b0.mixer == "bkda":
            self.attn = _BatchedKimiDeltaAttention([b.attn for b in blocks])
        else:
            self.attn = _BatchedBTGAAttention([b.attn for b in blocks])
        if b0.mlp is not None:
            self.pre_mlp_norm: nn.Parameter | None = nn.Parameter(
                torch.stack([b.pre_mlp_norm.weight.detach() for b in blocks])
            )
            self.mlp: _BatchedSwiGLUMLP | None = _BatchedSwiGLUMLP([b.mlp for b in blocks])
            self.mlp_scale: nn.Parameter | None = nn.Parameter(
                torch.stack([b.mlp_scale.detach() for b in blocks])
            )
        else:
            self.pre_mlp_norm = None
            self.mlp = None
            self.mlp_scale = None
        self.attn_router: _BatchedBlockRouter | None = (
            _BatchedBlockRouter([b.attn_router for b in blocks]) if b0.attn_router is not None else None
        )
        self.mlp_router: _BatchedBlockRouter | None = (
            _BatchedBlockRouter([b.mlp_router for b in blocks]) if b0.mlp_router is not None else None
        )

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries: list[tuple[str, nn.Parameter]] = [
            (f"{prefix}.attn_scale", self.attn_scale),
            (f"{prefix}.pre_attn_norm.weight", self.pre_attn_norm),
        ]
        entries.extend(self.attn.export_entries(f"{prefix}.attn"))
        if self.mlp is not None:
            assert self.pre_mlp_norm is not None and self.mlp_scale is not None
            entries.append((f"{prefix}.pre_mlp_norm.weight", self.pre_mlp_norm))
            entries.extend(self.mlp.export_entries(f"{prefix}.mlp"))
            entries.append((f"{prefix}.mlp_scale", self.mlp_scale))
        if self.attn_router is not None:
            entries.extend(self.attn_router.export_entries(f"{prefix}.attn_router"))
        if self.mlp_router is not None:
            entries.extend(self.mlp_router.export_entries(f"{prefix}.mlp_router"))
        return entries

    def forward(
        self,
        banks: list[torch.Tensor],
        cell_partial: torch.Tensor | None,
        *,
        opens: bool,
        last_only: bool = False,
    ) -> torch.Tensor:
        attn_sources = banks if opens else [*banks, cell_partial]
        x_attn = attn_sources[0] if self.attn_router is None else self.attn_router(attn_sources)
        a_scale = (self.branch_scale * self.attn_scale).to(x_attn.dtype).view(-1, 1, 1, 1)
        a = a_scale * self.attn(_brmsnorm(x_attn, self.pre_attn_norm, self.eps), last_only=last_only)
        if opens:
            partial = a
        else:
            assert cell_partial is not None
            partial = (cell_partial[:, :, -1:] if last_only else cell_partial) + a
        if self.mlp is not None:
            assert self.pre_mlp_norm is not None and self.mlp_scale is not None and self.mlp_router is not None
            mlp_banks = [s[:, :, -1:] for s in banks] if last_only else banks
            x_mlp = self.mlp_router([*mlp_banks, partial])
            m_scale = (self.branch_scale * self.mlp_scale).to(x_mlp.dtype).view(-1, 1, 1, 1)
            partial = partial + m_scale * self.mlp(_brmsnorm(x_mlp, self.pre_mlp_norm, self.eps))
        return partial


class BatchedModel(nn.Module):
    """Stacks S seed models of the same ``ModelConfig`` for parallel training."""

    def __init__(self, cfg: ModelConfig, models: list[nn.Module]) -> None:
        super().__init__()
        if cfg.arch not in ("btga", "hybrid", "bgdn", "bkda", "khybrid"):
            raise ValueError(f"BatchedModel supports btga/hybrid/bgdn/bkda/khybrid, got {cfg.arch!r}")
        if not models:
            raise ValueError("BatchedModel requires at least one model")
        self.cfg = cfg
        self.n_seeds = len(models)
        self.eps = cfg.eps

        m0 = models[0]
        if m0.embed is not None:
            self.embed: nn.Parameter | None = nn.Parameter(
                torch.stack([m.embed.weight.detach() for m in models])
            )
            self.val_weight: nn.Parameter | None = None
            self.val_bias: nn.Parameter | None = None
        else:
            self.embed = None
            self.val_weight = nn.Parameter(
                torch.stack([m.val_embed.weight.detach() for m in models])
            )
            self.val_bias = (
                nn.Parameter(torch.stack([m.val_embed.bias.detach() for m in models]))
                if m0.val_embed.bias is not None
                else None
            )

        self.pos_embed: nn.Parameter | None = (
            nn.Parameter(torch.stack([m.pos_embed.weight.detach() for m in models]))
            if getattr(m0, "pos_embed", None) is not None
            else None
        )
        self.blocks = nn.ModuleList(
            [_BatchedBlock([m.blocks[i] for m in models], cfg.eps) for i in range(cfg.n_layers)]
        )
        self.readout_router = _BatchedBlockRouter([m.readout_router for m in models])
        self.final_norm = nn.Parameter(torch.stack([m.final_norm.weight.detach() for m in models]))
        self.unembed = nn.Parameter(torch.stack([m.unembed.weight.detach() for m in models]))

        entries: list[tuple[str, nn.Parameter]] = []
        if self.embed is not None:
            entries.append(("embed.weight", self.embed))
        else:
            assert self.val_weight is not None
            entries.append(("val_embed.weight", self.val_weight))
            if self.val_bias is not None:
                entries.append(("val_embed.bias", self.val_bias))
        if self.pos_embed is not None:
            entries.append(("pos_embed.weight", self.pos_embed))
        for i, blk in enumerate(self.blocks):
            entries.extend(blk.export_entries(f"blocks.{i}"))
        entries.extend(self.readout_router.export_entries("readout_router"))
        entries.append(("final_norm.weight", self.final_norm))
        entries.append(("unembed.weight", self.unembed))
        self._param_entries = entries

    def canonical_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return self._param_entries

    def export_state_dicts(self) -> list[dict[str, torch.Tensor]]:
        out: list[dict[str, torch.Tensor]] = []
        for s in range(self.n_seeds):
            sd: dict[str, torch.Tensor] = {}
            for name, p in self._param_entries:
                if name.endswith(".qk_bilinear"):
                    sd[name] = (
                        p.detach()
                        .cpu()
                        .view(self.n_seeds, -1, p.shape[-2], p.shape[-1])[s]
                        .clone()
                    )
                else:
                    sd[name] = p[s].detach().cpu().clone()
            out.append(sd)
        return out

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        S, B, T = x.shape
        if self.embed is not None:
            d = self.embed.shape[-1]
            idx = x.reshape(S, B * T, 1).expand(-1, -1, d)
            h = self.embed.gather(1, idx).view(S, B, T, d)
        else:
            assert self.val_weight is not None
            d = self.val_weight.shape[1]
            h = x.unsqueeze(-1) * self.val_weight.view(S, 1, 1, d)
            if self.val_bias is not None:
                h = h + self.val_bias.view(S, 1, 1, d)
        if self.pos_embed is not None:
            h = h + self.pos_embed[:, :T].unsqueeze(1)
        return h

    def _readout(self, h_top: torch.Tensor) -> torch.Tensor:
        normed = _brmsnorm(h_top, self.final_norm, self.eps)
        ratio = self.cfg.mup_ratio
        if ratio != 1.0:
            normed = normed * ratio
        return _blinear(normed, self.unembed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed_inputs(x)
        k_blk = self.cfg.layers_per_block or self.cfg.n_layers
        n_layers = len(self.blocks)
        banks: list[torch.Tensor] = [h]
        partial: torch.Tensor | None = None
        for l, block in enumerate(self.blocks):
            is_last = (self.cfg.readout != "all") and (l == n_layers - 1)
            opens = (l % k_blk) == 0
            partial = block(banks, partial, opens=opens, last_only=is_last)
            if (l + 1) % k_blk == 0 or l == n_layers - 1:
                banks.append(partial)
                partial = None
        if self.cfg.readout == "all":
            h_top = self.readout_router(banks)
        else:
            ro_sources = [s[:, :, -1:] if s.shape[2] > 1 else s for s in banks]
            h_top = self.readout_router(ro_sources)[:, :, 0]
        return self._readout(h_top)


def build_batched_optimizers(
    model: BatchedModel,
    *,
    lr: float = DEFAULT_LR,
    compile: bool = False,
    compile_mode: str = "default",
    bf16_ns: bool = False,
) -> list[torch.optim.Optimizer]:
    """Partition BatchedModel's stacked parameters identically to single-seed build_optimizers."""
    return build_optimizers_from_named(
        model.canonical_parameters(),
        lr=lr,
        mup_ratio=model.cfg.mup_ratio,
        compile=compile,
        compile_mode=compile_mode,
        bf16_ns=bf16_ns,
        batched_dim=True,
    )


def _batched_loss(
    out: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
    *,
    per_seed: bool = False,
    z_loss_coef: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return (sum_loss_for_backward, per_seed_loss, per_seed_metric)."""
    S = out.shape[0]
    if not per_seed:
        if task_type == "dist":
            C = out.shape[-1]
            flat_out = out.reshape(-1, C)
            loss = F.cross_entropy(flat_out, targets.reshape(-1)) * S
            if z_loss_coef > 0.0:
                loss = loss + z_loss_coef * torch.logsumexp(flat_out, dim=-1).square().mean() * S
            return loss, None, None
        return F.mse_loss(out.reshape(-1), targets.reshape(-1).float()) * S, None, None

    if task_type == "dist":
        C = out.shape[-1]
        flat_out = out.reshape(-1, C)
        flat_tgt = targets.reshape(-1)
        losses = F.cross_entropy(flat_out, flat_tgt, reduction="none").view(S, -1).mean(dim=1)
        accs = (flat_out.argmax(dim=-1) == flat_tgt).float().view(S, -1).mean(dim=1)
        total = losses.sum()
        if z_loss_coef > 0.0:
            total = total + z_loss_coef * torch.logsumexp(flat_out, dim=-1).square().view(S, -1).mean(dim=1).sum()
        return total, losses.detach(), accs.detach()

    losses = (
        F.mse_loss(out.reshape(S, -1), targets.reshape(S, -1).float(), reduction="none")
        .mean(dim=1)
    )
    rmses = losses.detach().clamp_min(0.0).sqrt()
    return losses.sum(), losses.detach(), rmses


@torch.inference_mode()
def evaluate_batched(
    model: BatchedModel,
    cfg: ModelConfig,
    *,
    n_samples: int = 16_384,
    batch_size: int = 2048,
    data_seed: int = 999_999,
    exact_eval_max: int = 100_000,
    device: torch.device,
    precomputed_exact: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> list[dict]:
    """Evaluate all S seeds in one batched forward pass; returns one dict per seed."""
    model.eval()
    S = model.n_seeds
    spec = get_task(cfg.task)
    exact = precomputed_exact is not None or can_enumerate_discrete(
        cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_eval_max
    )

    total_loss = torch.zeros(S, dtype=torch.float32, device=device)
    total_correct = torch.zeros(S, dtype=torch.long, device=device)

    if exact:
        x_all, y_all = (
            precomputed_exact
            if precomputed_exact is not None
            else enumerate_discrete(
                cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_eval_max, device=device
            )
        )
        total = y_all.numel()
        for start in range(0, x_all.shape[0], batch_size):
            xb = x_all[start : start + batch_size]
            yb = y_all[start : start + batch_size]
            x_s = xb.unsqueeze(0).expand(S, *xb.shape)
            out = model(x_s)
            if spec.task_type == "dist":
                C = out.shape[-1]
                y_s = yb.unsqueeze(0).expand(S, *yb.shape)
                losses = F.cross_entropy(out.reshape(-1, C), y_s.reshape(-1), reduction="none").view(S, -1)
                total_loss += losses.sum(dim=1)
                total_correct += (out.reshape(S, -1, C).argmax(dim=-1) == y_s.reshape(S, -1)).sum(dim=1)
            else:
                y_s = yb.unsqueeze(0).expand(S, *yb.shape).float()
                total_loss += F.mse_loss(out.reshape(S, -1), y_s.reshape(S, -1), reduction="none").sum(dim=1)
        mean_losses = (total_loss / total).cpu().tolist()
        if spec.task_type == "dist":
            accs = (total_correct.float() / total).cpu().tolist()
            return [{"loss": l, "exact": True, "n_eval": total, "accuracy": a} for l, a in zip(mean_losses, accs)]
        return [
            {"loss": l, "exact": True, "n_eval": total, "rmse": math.sqrt(max(l, 0.0))}
            for l in mean_losses
        ]

    total, seen = 0, 0
    n_batches = math.ceil(n_samples / batch_size)
    for b_idx in range(n_batches):
        cur = min(batch_size, n_samples - seen)
        seen += cur
        xb, yb = sample_batch(
            cfg.task,
            cfg.seq_len,
            cur,
            generator=step_generator(data_seed, b_idx),
            device=device,
            input_range=cfg.input_range,
        )
        x_s = xb.unsqueeze(0).expand(S, *xb.shape)
        out = model(x_s)
        if spec.task_type == "dist":
            C = out.shape[-1]
            y_s = yb.unsqueeze(0).expand(S, *yb.shape)
            losses = F.cross_entropy(out.reshape(-1, C), y_s.reshape(-1), reduction="none").view(S, -1)
            total_loss += losses.sum(dim=1)
            total_correct += (out.reshape(S, -1, C).argmax(dim=-1) == y_s.reshape(S, -1)).sum(dim=1)
        else:
            y_s = yb.unsqueeze(0).expand(S, *yb.shape).float()
            total_loss += F.mse_loss(out.reshape(S, -1), y_s.reshape(S, -1), reduction="none").sum(dim=1)
        total += yb.numel()

    mean_losses = (total_loss / total).cpu().tolist()
    if spec.task_type == "dist":
        accs = (total_correct.float() / total).cpu().tolist()
        return [{"loss": l, "exact": False, "n_eval": total, "accuracy": a} for l, a in zip(mean_losses, accs)]
    return [
        {"loss": l, "exact": False, "n_eval": total, "rmse": math.sqrt(max(l, 0.0))}
        for l in mean_losses
    ]


def train_batched(
    model_cfg: ModelConfig,
    seeds: list[int],
    base_train_cfg: TrainConfig,
    run_dirs: list[str | Path],
    *,
    compile_mode: str | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Train S seeds of the same ``ModelConfig`` together, writing standard per-seed checkpoints."""
    assert len(seeds) == len(run_dirs) and len(seeds) >= 1
    dev = resolve_device(base_train_cfg.device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    amp_dt = parse_amp_dtype(base_train_cfg.amp_dtype)
    eff_compile_mode = base_train_cfg.compile_mode if compile_mode is None else compile_mode
    S = len(seeds)

    single_models = [build_model(model_cfg, seed=s) for s in seeds]
    n_params = count_parameters(single_models[0])
    raw_model = BatchedModel(model_cfg, single_models).to(dev)
    del single_models

    per_seed_tcs: list[TrainConfig] = []
    run_paths = [Path(d) for d in run_dirs]
    for s, rp in zip(seeds, run_paths):
        rp.mkdir(parents=True, exist_ok=True)
        tc_s = TrainConfig(
            **{**base_train_cfg.to_dict(), "seed": s, "data_seed": s, "compile_mode": eff_compile_mode}
        )
        per_seed_tcs.append(tc_s)
        config_doc = {
            "model_config": model_cfg.to_dict(),
            "train_config": tc_s.to_dict(),
            "n_params": n_params,
            "device": str(dev),
        }
        (rp / "config.json").write_text(json.dumps(config_doc, indent=2) + "\n")

    use_compile = bool(base_train_cfg.compile) and dev.type in ("cuda", "cpu")
    use_cudagraph = use_compile and dev.type == "cuda" and eff_compile_mode == "reduce-overhead"
    optimizers = build_batched_optimizers(
        raw_model,
        lr=base_train_cfg.lr,
        compile=use_compile,
        compile_mode=eff_compile_mode,
        bf16_ns=(dev.type == "cuda" and amp_dt == torch.bfloat16),
    )
    model: nn.Module = (
        torch.compile(raw_model, mode=eff_compile_mode) if use_compile else raw_model
    )
    schedule = WSDSchedule(
        total_steps=base_train_cfg.steps,
        warmup_frac=base_train_cfg.warmup_frac,
        cooldown_frac=base_train_cfg.cooldown_frac,
    )

    precomputed_exact: tuple[torch.Tensor, torch.Tensor] | None = None
    if can_enumerate_discrete(
        model_cfg.task,
        model_cfg.seq_len,
        input_range=model_cfg.input_range,
        max_total=base_train_cfg.exact_eval_max,
    ):
        precomputed_exact = enumerate_discrete(
            model_cfg.task,
            model_cfg.seq_len,
            input_range=model_cfg.input_range,
            max_total=base_train_cfg.exact_eval_max,
            device=dev,
        )

    save_steps: set[int] = set()
    if base_train_cfg.save_intermediate > 0 and base_train_cfg.steps > 1:
        for i in range(1, base_train_cfg.save_intermediate + 1):
            frac = i / (base_train_cfg.save_intermediate + 1)
            save_steps.add(max(1, round(frac * base_train_cfg.steps)))

    metric_name = "accuracy" if model_cfg.task_type == "dist" else "rmse"
    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    batch_gen = torch.Generator(device="cpu")
    async_prefetch = dev.type in ("cuda", "mps")

    def _next_batch(step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs = []
        spec = None
        high = 0
        for s in seeds:
            seed_step_generator(batch_gen, s, step_idx)
            xb, spec, high = sample_inputs(
                model_cfg.task,
                model_cfg.seq_len,
                base_train_cfg.batch_size,
                generator=batch_gen,
                input_range=model_cfg.input_range,
            )
            xs.append(xb)
        assert spec is not None
        x_cat = torch.stack(xs, dim=0)
        if dev.type == "mps":
            x_dev = x_cat.to(dev, non_blocking=True)
            y_flat = task_targets(
                spec, x_dev.reshape(S * base_train_cfg.batch_size, model_cfg.seq_len), high
            )
            return x_dev, y_flat.view(S, base_train_cfg.batch_size, *y_flat.shape[1:])
        if dev.type == "cuda":
            x_dev = to_device_async(x_cat, dev)
            y_flat = task_targets(
                spec, x_dev.reshape(S * base_train_cfg.batch_size, model_cfg.seq_len), high
            )
            return x_dev, y_flat.view(S, base_train_cfg.batch_size, *y_flat.shape[1:])
        y_flat = task_targets(spec, x_cat.reshape(S * base_train_cfg.batch_size, model_cfg.seq_len), high)
        y_cat = y_flat.view(S, base_train_cfg.batch_size, *y_flat.shape[1:])
        return x_cat, y_cat

    raw_model.train()
    rates: dict[str, float] = {}
    last_mult: float | None = None
    last_evals: list[dict] = [{} for _ in range(S)]
    start_time = time.perf_counter()
    next_batch = _next_batch(0) if (async_prefetch and base_train_cfg.steps >= 1) else None

    log_files = [(rp / "metrics.jsonl").open("w") for rp in run_paths]
    try:
        for step in range(1, base_train_cfg.steps + 1):
            mult = schedule.multiplier(step)
            if mult != last_mult:
                rates = apply_schedule(optimizers, schedule, step)
                last_mult = mult

            if async_prefetch:
                assert next_batch is not None
                x, targets = next_batch
            else:
                x, targets = _next_batch(step - 1)

            if use_cudagraph:
                torch.compiler.cudagraph_mark_step_begin()

            with autocast_ctx(dev, amp_dt):
                out = model(x)
            out_f = out.float() if out.dtype != torch.float32 else out
            is_eval = (
                step == 1
                or step == base_train_cfg.steps
                or (base_train_cfg.eval_every > 0 and step % base_train_cfg.eval_every == 0)
            )
            z_coef = (
                base_train_cfg.cooldown_z_loss
                if (base_train_cfg.cooldown_z_loss > 0.0 and schedule.phase(step) == "cooldown")
                else 0.0
            )
            loss_sum, losses_s, metrics_s = _batched_loss(
                out_f, targets, model_cfg.task_type, per_seed=is_eval, z_loss_coef=z_coef
            )

            for p in trainable_params:
                p.grad = None
            loss_sum.backward()
            for opt in optimizers:
                opt.step()

            if async_prefetch and step < base_train_cfg.steps:
                next_batch = _next_batch(step)

            if is_eval:
                evs = evaluate_batched(
                    raw_model,
                    model_cfg,
                    n_samples=base_train_cfg.eval_samples,
                    exact_eval_max=base_train_cfg.exact_eval_max,
                    device=dev,
                    precomputed_exact=precomputed_exact,
                )
                raw_model.train()
                last_evals = evs
                elapsed = time.perf_counter() - start_time
                assert losses_s is not None and metrics_s is not None
                train_losses = losses_s.cpu().tolist()
                train_metrics = metrics_s.cpu().tolist()
                phase = schedule.phase(step)
                for idx in range(S):
                    record = {
                        "step": step,
                        "phase": phase,
                        "elapsed_s": round(elapsed, 3),
                        "lr_nadam": rates["nadam"],
                        "lr_normuonh": rates["normuonh"],
                        "train_loss": train_losses[idx],
                        f"train_{metric_name}": train_metrics[idx],
                        "eval_loss": evs[idx]["loss"],
                        f"eval_{metric_name}": evs[idx][metric_name],
                        "eval_exact": evs[idx]["exact"],
                    }
                    log_files[idx].write(json.dumps(record) + "\n")
                    log_files[idx].flush()
                if verbose:
                    mean_m = sum(e[metric_name] for e in evs) / S
                    print(
                        f"step {step:>6d}/{base_train_cfg.steps} (S={S}) | "
                        f"mean eval_{metric_name}={mean_m:.4f} | t={elapsed:.1f}s"
                    )

            if step in save_steps:
                evs_ckpt = (
                    last_evals
                    if is_eval
                    else evaluate_batched(
                        raw_model,
                        model_cfg,
                        n_samples=base_train_cfg.eval_samples,
                        exact_eval_max=base_train_cfg.exact_eval_max,
                        device=dev,
                        precomputed_exact=precomputed_exact,
                    )
                )
                raw_model.train()
                sds = raw_model.export_state_dicts()
                for idx in range(S):
                    save_state_dict_checkpoint(
                        run_paths[idx] / f"checkpoint_step{step}.pt",
                        sds[idx],
                        model_cfg,
                        per_seed_tcs[idx],
                        n_params=n_params,
                        step=step,
                        eval_metrics=evs_ckpt[idx],
                    )
    finally:
        for f in log_files:
            f.close()

    final_sds = raw_model.export_state_dicts()
    results: list[dict] = []
    for idx in range(S):
        ckpt_path = run_paths[idx] / "checkpoint.pt"
        save_state_dict_checkpoint(
            ckpt_path,
            final_sds[idx],
            model_cfg,
            per_seed_tcs[idx],
            n_params=n_params,
            step=base_train_cfg.steps,
            eval_metrics=last_evals[idx],
        )
        results.append(
            {
                "checkpoint": str(ckpt_path),
                "n_params": n_params,
                "eval_metrics": last_evals[idx],
            }
        )
    return results
