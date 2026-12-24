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

from .models import (
    GDN_WY_CHUNK_SIZE,
    ModelConfig,
    _gdn_tril_mask,
    _l2norm,
    build_model,
    count_parameters,
    fla_gdn_recurrence,
    should_use_fla_gdn,
)
from .optim import (
    CONTROL_LR_SCALE,
    DEFAULT_LR,
    FREE_CONTROL_GROUP,
    NORMUONH_LR_RATIO,
    OPTIMIZER_GROUPS,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    is_hyperball_group,
    matrix_rate_name,
    nadam_rate_name,
)
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    sample_batch,
    seed_step_generator,
    step_generator,
)
from .train import TrainConfig, resolve_device


def _blinear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Batched linear over leading seed dim S: x [S, ..., in] @ w [S, out, in]^T."""
    S = x.shape[0]
    if x.device.type == "mps":
        # Avoid an Apple MPS batched-matmul backward stall on large [S, B*T, d] projections.
        return torch.stack([F.linear(x[s], w[s]) for s in range(S)], dim=0)
    out_dim = w.shape[1]
    in_dim = w.shape[2]
    y = torch.bmm(x.reshape(S, -1, in_dim), w.transpose(1, 2))
    return y.view(*x.shape[:-1], out_dim)


def _brmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Batched RMSNorm over leading seed dim S: x [S, ..., d], weight [S, d]."""
    d = weight.shape[-1]
    view_shape = (weight.shape[0],) + (1,) * (x.ndim - 2) + (d,)
    return (F.rms_norm(x.float(), (d,), None, eps) * weight.float().view(view_shape)).to(x.dtype)


class _BatchedBTGAAttention(nn.Module):
    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        m0 = modules[0]
        self.d_model = m0.d_model
        self.n_heads = m0.n_heads
        self.n_kv_heads = m0.n_kv_heads
        self.head_dim = m0.head_dim
        self.kv_repeat = m0.kv_repeat
        self.causal = m0.causal
        self.eps = m0.eps

        self.q_proj = nn.Parameter(torch.stack([m.q_proj.weight.detach() for m in modules]))
        self.k_proj = nn.Parameter(torch.stack([m.k_proj.weight.detach() for m in modules]))
        self.v_proj = nn.Parameter(torch.stack([m.v_proj.weight.detach() for m in modules]))
        self.o_proj = nn.Parameter(torch.stack([m.o_proj.weight.detach() for m in modules]))
        self.gate_proj = nn.Parameter(torch.stack([m.gate_proj.weight.detach() for m in modules]))
        self.q_norm = nn.Parameter(torch.stack([m.q_norm.detach() for m in modules]))
        self.qk_bilinear = nn.ParameterList(
            [
                nn.Parameter(torch.stack([m.qk_bilinear[h].detach() for m in modules]))
                for h in range(self.n_heads)
            ]
        )

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries = [
            (f"{prefix}.q_proj.weight", self.q_proj),
            (f"{prefix}.k_proj.weight", self.k_proj),
            (f"{prefix}.v_proj.weight", self.v_proj),
            (f"{prefix}.o_proj.weight", self.o_proj),
            (f"{prefix}.gate_proj.weight", self.gate_proj),
            (f"{prefix}.q_norm", self.q_norm),
        ]
        for h, p in enumerate(self.qk_bilinear):
            entries.append((f"{prefix}.qk_bilinear.{h}", p))
        return entries

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        S, B, T, _ = x.shape
        H, H_kv, D_h = self.n_heads, self.n_kv_heads, self.head_dim
        kv_dim = H_kv * D_h
        b_mat = torch.stack(tuple(self.qk_bilinear), dim=1).float()  # [S, H, D_h, D_h]

        if last_only:
            kv = _blinear(x, torch.cat((self.k_proj, self.v_proj), dim=1))
            k_pre, v = kv.split((kv_dim, kv_dim), dim=-1)
            k_pre = k_pre.view(S, B, T, H_kv, D_h)
            v = v.view(S, B, T, H_kv, D_h)

            x_last = x[:, :, -1:]
            qg = _blinear(x_last, torch.cat((self.q_proj, self.gate_proj), dim=1))
            q_pre, g_pre = qg.split((self.d_model, self.d_model), dim=-1)
            q_pre = q_pre.view(S, B, 1, H, D_h)

            q = F.rms_norm(F.silu(q_pre.float()), (D_h,), None, self.eps) * self.q_norm.float().view(
                S, 1, 1, H, D_h
            )
            q_h = torch.matmul(
                q.transpose(2, 3), (b_mat * (1.0 / math.sqrt(D_h))).unsqueeze(1)
            )  # [S, B, H, 1, D_h]
            k = F.rms_norm(F.silu(k_pre.float()), (D_h,), None, self.eps)

            if self.kv_repeat > 1:
                k = k.repeat_interleave(self.kv_repeat, dim=3)
                v = v.repeat_interleave(self.kv_repeat, dim=3)

            k_h = k.transpose(2, 3)         # [S, B, H, T, D_h]
            v_h = v.transpose(2, 3).float()
            scores = torch.matmul(q_h, k_h.transpose(-2, -1))
            attn_out = (
                torch.matmul(F.softmax(scores, dim=-1), v_h)
                .transpose(2, 3)
                .reshape(S, B, 1, self.d_model)
                .to(x.dtype)
            )
            attn_gate = torch.sigmoid(g_pre.float()).to(x.dtype)
            return _blinear(attn_gate * attn_out, self.o_proj)

        qkvg = _blinear(
            x, torch.cat((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), dim=1)
        )
        if H_kv == H:
            qk_pre, v, g_pre = qkvg.split((2 * self.d_model, kv_dim, self.d_model), dim=-1)
            qk_norm = F.rms_norm(
                F.silu(qk_pre.float()).view(S, B, T, 2 * H, D_h), (D_h,), None, self.eps
            )
            q_base, k = qk_norm.split((H, H), dim=3)
            q = q_base * self.q_norm.float().view(S, 1, 1, H, D_h)
        else:
            q_pre, k_pre, v, g_pre = qkvg.split(
                (self.d_model, kv_dim, kv_dim, self.d_model), dim=-1
            )
            q = F.rms_norm(
                F.silu(q_pre.float()).view(S, B, T, H, D_h), (D_h,), None, self.eps
            ) * self.q_norm.float().view(S, 1, 1, H, D_h)
            k = F.rms_norm(F.silu(k_pre.float()).view(S, B, T, H_kv, D_h), (D_h,), None, self.eps)

        q_h = torch.matmul(q.transpose(2, 3), b_mat.unsqueeze(1)).reshape(S * B, H, T, D_h)
        k_h = k.transpose(2, 3).reshape(S * B, H_kv, T, D_h)
        v_h = v.view(S, B, T, H_kv, D_h).transpose(2, 3).reshape(S * B, H_kv, T, D_h).float()
        attn_gate = torch.sigmoid(g_pre.float()).to(x.dtype)
        attn_out = (
            F.scaled_dot_product_attention(
                q_h,
                k_h,
                v_h,
                is_causal=self.causal,
                enable_gqa=(self.kv_repeat > 1),
            )
            .transpose(1, 2)
            .reshape(S, B, T, self.d_model)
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
        self.output_norm = nn.Parameter(torch.stack([m.output_norm.detach() for m in modules]))
        self.qk_bilinear = nn.ParameterList(
            [
                nn.Parameter(torch.stack([m.qk_bilinear[h].detach() for m in modules]))
                for h in range(self.n_heads)
            ]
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
            (f"{prefix}.output_norm", self.output_norm),
            (f"{prefix}.o_proj.weight", self.o_proj),
        ]
        for h, p in enumerate(self.qk_bilinear):
            entries.append((f"{prefix}.qk_bilinear.{h}", p))
        return entries

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        """Batched causal depthwise conv on [S, B, T, 3*d_model]."""
        S, B, T, C3 = qkv.shape
        K = self.conv_size
        w_cat = torch.cat((self.q_conv, self.k_conv, self.v_conv), dim=1)  # [S, 3*d, 1, K]
        if K == 1:
            return qkv * w_cat.reshape(S, 1, 1, C3)
        if qkv.device.type in ("mps", "cuda"):
            # Pack seed and channel dims into grouped conv1d: [B, S*3*d, T]
            x_bct = qkv.permute(1, 0, 3, 2).reshape(B, S * C3, T)
            w_grp = w_cat.reshape(S * C3, 1, K)
            y_bct = F.conv1d(x_bct, w_grp, padding=K - 1, groups=S * C3)[:, :, :T]
            return y_bct.view(B, S, C3, T).permute(1, 0, 3, 2)
        wf = w_cat.squeeze(2).permute(2, 0, 1).unsqueeze(2).unsqueeze(3)  # [K, S, 1, 1, 3*d]
        xp = F.pad(qkv, (0, 0, K - 1, 0))
        out = xp[:, :, K - 1 :] * wf[K - 1]
        for lag in range(1, K):
            out = out + xp[:, :, K - 1 - lag : T + K - 1 - lag] * wf[K - 1 - lag]
        return out

    def _recurrence_cpu(
        self,
        q_h: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        alpha_h: torch.Tensor,
        beta_h: torch.Tensor,
        *,
        last_only: bool = False,
    ) -> torch.Tensor:
        SB, H, T, D_h = k_h.shape
        SBH = SB * H
        ks = k_h.reshape(SBH, T, D_h).unbind(1)
        bks = (beta_h.unsqueeze(-1) * k_h).reshape(SBH, T, D_h).unbind(1)
        vs = v_h.reshape(SBH, T, D_h).unbind(1)
        alphas = alpha_h.reshape(SBH, T, 1, 1).unbind(1)

        state = k_h.new_zeros(SBH, D_h, D_h)
        if last_only:
            for t in range(T):
                state = state * alphas[t]
                res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
                state = state + torch.bmm(bks[t].unsqueeze(2), res)
            q_last = q_h[:, :, -1:].reshape(SBH, 1, D_h)
            return torch.bmm(q_last, state).view(SB, H, 1, D_h).transpose(1, 2)

        qs = q_h.reshape(SBH, T, D_h).unbind(1)
        outputs = []
        for t in range(T):
            state = state * alphas[t]
            res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
            state = state + torch.bmm(bks[t].unsqueeze(2), res)
            outputs.append(torch.bmm(qs[t].unsqueeze(1), state).squeeze(1))
        return torch.stack(outputs, dim=1).view(SB, H, T, D_h).transpose(1, 2)

    def _recurrence_wy(
        self,
        q_h: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        g_h: torch.Tensor,
        b_h: torch.Tensor,
        *,
        last_only: bool = False,
    ) -> torch.Tensor:
        _SB, _H, T, _D_h = k_h.shape
        state: torch.Tensor | None = None
        chunks_out: list[torch.Tensor] = []
        for start in range(0, T, GDN_WY_CHUNK_SIZE):
            end = min(start + GDN_WY_CHUNK_SIZE, T)
            C = end - start
            is_last_chunk = end == T
            tril_f = _gdn_tril_mask(C, k_h.device)

            kc = k_h[:, :, start:end]
            vc = v_h[:, :, start:end]
            gc = g_h[:, :, start:end]
            bc = b_h[:, :, start:end]

            G = gc.cumsum(dim=-1)
            diff = G.unsqueeze(-1) - G.unsqueeze(-2)
            decay_causal = (diff * tril_f).exp() * tril_f

            kk = torch.matmul(kc, kc.transpose(-2, -1))
            M = (bc.unsqueeze(-1) * decay_causal) * kk
            if state is None:
                rhs = bc.unsqueeze(-1) * vc
            else:
                e_c = G.exp().unsqueeze(-1)
                rhs = bc.unsqueeze(-1) * (vc - torch.matmul(e_c * kc, state))

            U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

            if not last_only or is_last_chunk:
                if last_only:
                    qc_last = q_h[:, :, -1:]
                    a_last = decay_causal[:, :, -1:, :] * torch.matmul(qc_last, kc.transpose(-2, -1))
                    oc = torch.matmul(a_last, U)
                    if state is not None:
                        e_last = G[:, :, -1:].exp().unsqueeze(-1)
                        oc = oc + torch.matmul(e_last * qc_last, state)
                    chunks_out.append(oc)
                else:
                    qc = q_h[:, :, start:end]
                    A = decay_causal * torch.matmul(qc, kc.transpose(-2, -1))
                    oc = torch.matmul(A, U)
                    if state is not None:
                        e_c = G.exp().unsqueeze(-1)
                        oc = oc + torch.matmul(e_c * qc, state)
                    chunks_out.append(oc)

            if not is_last_chunk:
                g_end = G[:, :, -1:]
                decay_end = (g_end - G).exp().unsqueeze(-1)
                state_write = torch.matmul(kc.transpose(-2, -1), decay_end * U)
                if state is None:
                    state = state_write
                else:
                    state = g_end.exp().unsqueeze(-1) * state + state_write

        out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
        return out_h.transpose(1, 2)

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        S, B, T, _ = x.shape
        H, D_h = self.n_heads, self.head_dim

        if last_only:
            qkvab = _blinear(
                x, torch.cat((self.q_proj, self.k_proj, self.v_proj, self.a_proj, self.b_proj), dim=1)
            )
            qkv, raw_decay, b_logits = qkvab.split((3 * self.d_model, H, H), dim=-1)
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
                (3 * self.d_model, H, H, self.d_model), dim=-1
            )

        qkv_pre = self._fused_causal_conv(qkv)
        qkv_act = F.silu(qkv_pre.float())
        qk_act, v_act = qkv_act.split((2 * self.d_model, self.d_model), dim=-1)
        qk_norm = _l2norm(qk_act.view(S, B, T, 2 * H, D_h), self.eps)
        q_f_unit, k_f = qk_norm.split((H, H), dim=3)

        b_mat = torch.stack(tuple(self.qk_bilinear), dim=1).float()  # [S, H, D_h, D_h]
        decay = -self.A_log.float().exp().view(S, 1, 1, H) * F.softplus(
            raw_decay.float() + self.dt_bias.float().view(S, 1, 1, H)
        )
        beta = 2.0 * torch.sigmoid(b_logits.float())

        if should_use_fla_gdn(x.device, T, D_h) and not last_only:
            q_routed = torch.matmul(q_f_unit.transpose(2, 3), b_mat.unsqueeze(1)).transpose(2, 3)
            out_sb, _ = fla_gdn_recurrence(
                q=q_routed.reshape(S * B, T, H, D_h),
                k=k_f.reshape(S * B, T, H, D_h),
                v=v_act.reshape(S * B, T, H, D_h),
                b_logits=b_logits.reshape(S * B, T, H),
                decay=decay.reshape(S * B, T, H),
                scale=D_h**-0.5,
                need_state=False,
            )
            output = out_sb.view(S, B, T, H, D_h)
        else:
            k_h = k_f.transpose(2, 3).reshape(S * B, H, T, D_h)
            v_h = v_act.reshape(S, B, T, H, D_h).transpose(2, 3).reshape(S * B, H, T, D_h)
            decay_h = decay.transpose(2, 3).reshape(S * B, H, T)
            beta_h = beta.transpose(2, 3).reshape(S * B, H, T)
            if last_only:
                q_h = torch.matmul(
                    q_f_unit[:, :, -1:].transpose(2, 3), (b_mat * (D_h**-0.5)).unsqueeze(1)
                ).reshape(S * B, H, 1, D_h)
            else:
                q_h = torch.matmul(
                    q_f_unit.transpose(2, 3), (b_mat * (D_h**-0.5)).unsqueeze(1)
                ).reshape(S * B, H, T, D_h)

            if x.device.type in ("mps", "cuda") or D_h > 8:
                out_sb = self._recurrence_wy(q_h, k_h, v_h, decay_h, beta_h, last_only=last_only)
            else:
                out_sb = self._recurrence_cpu(
                    q_h, k_h, v_h, decay_h.exp(), beta_h, last_only=last_only
                )
            out_t = 1 if last_only else T
            output = out_sb.view(S, B, out_t, H, D_h)

        out_t = 1 if last_only else T
        gate_logits = gate_logits.view(S, B, out_t, H, D_h)
        normalized = (
            F.rms_norm(output, (D_h,), None, self.eps) * self.output_norm.float().view(S, 1, 1, 1, D_h)
        ).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.float()).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(S, B, out_t, self.d_model)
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
        self.pre_attn_norm = nn.Parameter(
            torch.stack([b.pre_attn_norm.weight.detach() for b in blocks])
        )
        if b0.mixer == "bgdn":
            self.attn: nn.Module = _BatchedGatedDeltaNet([b.attn for b in blocks])
        else:
            self.attn = _BatchedBTGAAttention([b.attn for b in blocks])
        if b0.mlp is not None:
            self.pre_mlp_norm: nn.Parameter | None = nn.Parameter(
                torch.stack([b.pre_mlp_norm.weight.detach() for b in blocks])
            )
            self.mlp: _BatchedSwiGLUMLP | None = _BatchedSwiGLUMLP([b.mlp for b in blocks])
        else:
            self.pre_mlp_norm = None
            self.mlp = None

    def export_entries(self, prefix: str) -> list[tuple[str, nn.Parameter]]:
        entries: list[tuple[str, nn.Parameter]] = [(f"{prefix}.pre_attn_norm.weight", self.pre_attn_norm)]
        entries.extend(self.attn.export_entries(f"{prefix}.attn"))
        if self.mlp is not None:
            assert self.pre_mlp_norm is not None
            entries.append((f"{prefix}.pre_mlp_norm.weight", self.pre_mlp_norm))
            entries.extend(self.mlp.export_entries(f"{prefix}.mlp"))
        return entries

    def forward(self, x: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        normed = _brmsnorm(x, self.pre_attn_norm, self.eps)
        if last_only:
            h = x[:, :, -1:] + self.attn(normed, last_only=True)
        else:
            h = x + self.attn(normed)
        if self.mlp is not None:
            assert self.pre_mlp_norm is not None
            h = h + self.mlp(_brmsnorm(h, self.pre_mlp_norm, self.eps))
        return h


class BatchedModel(nn.Module):
    """Stacks S seed models of the same ``ModelConfig`` for parallel training."""

    def __init__(self, cfg: ModelConfig, models: list[nn.Module]) -> None:
        super().__init__()
        if cfg.arch not in ("btga", "hybrid", "bgdn"):
            raise ValueError(f"BatchedModel supports btga/hybrid/bgdn, got {cfg.arch!r}")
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
        entries.append(("final_norm.weight", self.final_norm))
        entries.append(("unembed.weight", self.unembed))
        self._param_entries = entries

    def canonical_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return self._param_entries

    def export_state_dicts(self) -> list[dict[str, torch.Tensor]]:
        return [
            {name: p[s].detach().cpu().clone() for name, p in self._param_entries}
            for s in range(self.n_seeds)
        ]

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed_inputs(x)
        if self.cfg.readout == "all":
            for block in self.blocks:
                h = block(h)
            return _blinear(_brmsnorm(h, self.final_norm, self.eps), self.unembed)
        for block in self.blocks[:-1]:
            h = block(h)
        h_last = self.blocks[-1](h, last_only=True)[:, :, 0]  # [S, B, d]
        return _blinear(_brmsnorm(h_last, self.final_norm, self.eps), self.unembed)


def build_batched_optimizers(
    model: BatchedModel,
    *,
    lr: float = DEFAULT_LR,
    compile: bool = False,
    compile_mode: str = "default",
) -> list[torch.optim.Optimizer]:
    """Partition BatchedModel's stacked parameters identically to single-seed build_optimizers."""
    groups: dict[str, list[nn.Parameter]] = {
        name: [] for names in OPTIMIZER_GROUPS for name in names
    }
    for orig_name, param in model.canonical_parameters():
        if not param.requires_grad:
            continue
        # Evaluate matrix_rate_name on a single seed's slice so ndim matches the unbatched param.
        rate_name = matrix_rate_name(orig_name, param[0]) or nadam_rate_name(orig_name)
        groups[rate_name].append(param)

    budget = lr * NORMUONH_LR_RATIO
    rates = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        "nadam": lr,
        "nadam_gain": budget,
    }

    def make_group(name: str, **extra) -> dict:
        return {
            "params": groups[name],
            "lr": rates[name],
            "rate_name": name,
            "stable_lr": rates[name],
            **extra,
        }

    normuonh = NorMuonH(
        [make_group(name, hyperball=is_hyperball_group(name)) for name in OPTIMIZER_GROUPS[0]],
        lr=budget,
        compile=compile,
        compile_mode=compile_mode,
    )
    nadam = NAdam([make_group(name) for name in OPTIMIZER_GROUPS[1]], lr=lr)
    return [normuonh, nadam]


def _batched_loss(
    out: torch.Tensor, targets: torch.Tensor, task_type: str, *, per_seed: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return (sum_loss_for_backward, per_seed_loss, per_seed_metric)."""
    S = out.shape[0]
    if not per_seed:
        if task_type == "dist":
            C = out.shape[-1]
            return F.cross_entropy(out.reshape(-1, C), targets.reshape(-1)) * S, None, None
        return F.mse_loss(out.reshape(-1), targets.reshape(-1).float()) * S, None, None

    if task_type == "dist":
        C = out.shape[-1]
        flat_out = out.reshape(-1, C)
        flat_tgt = targets.reshape(-1)
        losses = F.cross_entropy(flat_out, flat_tgt, reduction="none").view(S, -1).mean(dim=1)
        accs = (flat_out.argmax(dim=-1) == flat_tgt).float().view(S, -1).mean(dim=1)
        return losses.sum(), losses.detach(), accs.detach()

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


def _save_state_dict_checkpoint(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    n_params: int,
    step: int,
    eval_metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": step,
        "n_params": n_params,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "eval_metrics": eval_metrics,
        "state_dict": state_dict,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_batched(
    model_cfg: ModelConfig,
    seeds: list[int],
    base_train_cfg: TrainConfig,
    run_dirs: list[str | Path],
    *,
    compile_mode: str = "default",
    verbose: bool = False,
) -> list[dict]:
    """Train S seeds of the same ``ModelConfig`` together, writing standard per-seed checkpoints."""
    assert len(seeds) == len(run_dirs) and len(seeds) >= 1
    dev = resolve_device(base_train_cfg.device)
    S = len(seeds)

    single_models = [build_model(model_cfg, seed=s) for s in seeds]
    n_params = count_parameters(single_models[0])
    raw_model = BatchedModel(model_cfg, single_models).to(dev)
    del single_models

    per_seed_tcs: list[TrainConfig] = []
    run_paths = [Path(d) for d in run_dirs]
    for s, rp in zip(seeds, run_paths):
        rp.mkdir(parents=True, exist_ok=True)
        tc_s = TrainConfig(**{**base_train_cfg.to_dict(), "seed": s, "data_seed": s})
        per_seed_tcs.append(tc_s)
        config_doc = {
            "model_config": model_cfg.to_dict(),
            "train_config": tc_s.to_dict(),
            "n_params": n_params,
            "device": str(dev),
        }
        (rp / "config.json").write_text(json.dumps(config_doc, indent=2) + "\n")

    use_compile = bool(base_train_cfg.compile) and dev.type in ("cuda", "cpu")
    use_cudagraph = use_compile and dev.type == "cuda" and compile_mode == "reduce-overhead"
    optimizers = build_batched_optimizers(
        raw_model, lr=base_train_cfg.lr, compile=use_compile, compile_mode=compile_mode
    )
    model: nn.Module = (
        torch.compile(raw_model, mode=compile_mode) if use_compile else raw_model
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
        xs, ys = [], []
        for s in seeds:
            seed_step_generator(batch_gen, s, step_idx)
            xb, yb = sample_batch(
                model_cfg.task,
                model_cfg.seq_len,
                base_train_cfg.batch_size,
                generator=batch_gen,
                device="cpu",
                input_range=model_cfg.input_range,
            )
            xs.append(xb)
            ys.append(yb)
        x_cat = torch.stack(xs, dim=0)
        y_cat = torch.stack(ys, dim=0)
        if dev.type == "cpu":
            return x_cat, y_cat
        if dev.type == "cuda":
            return (
                x_cat.pin_memory().to(dev, non_blocking=True),
                y_cat.pin_memory().to(dev, non_blocking=True),
            )
        return x_cat.to(dev), y_cat.to(dev)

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

            out = model(x)
            is_eval = (
                step == 1
                or step == base_train_cfg.steps
                or (base_train_cfg.eval_every > 0 and step % base_train_cfg.eval_every == 0)
            )
            loss_sum, losses_s, metrics_s = _batched_loss(
                out, targets, model_cfg.task_type, per_seed=is_eval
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
                    _save_state_dict_checkpoint(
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
        _save_state_dict_checkpoint(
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
