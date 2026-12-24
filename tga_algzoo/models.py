"""Small bTGA + SwiGLU, Hybrid (bGDN + bTGA), bGDN, and reference organisms."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from .gdn_ops import (
    GDN_WY_CHUNK_SIZE,
    causal_depthwise_conv,
    fla_gdn_available,
    fla_gdn_recurrence,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_tril_mask as _gdn_tril_mask,
    l2norm as _l2norm,
    should_use_fla_gdn,
)
from .optim import (
    BASE_NORMAL_INIT_STD,
    CONTROL_LR_SCALE,
    is_control_matrix,
    is_hyperball_group,
    matrix_rate_name,
)
from .tasks import InputType, TaskType, get_task

ArchType = Literal["btga", "hybrid", "bgdn", "rnn"]
MixerType = Literal["btga", "bgdn"]

DECAY_STEP_RANGE = (1e-3, 1e-1)


@dataclass
class ModelConfig:
    task: str
    seq_len: int
    arch: ArchType = "btga"
    d_model: int = 8
    n_layers: int = 2
    n_heads: int = 2
    n_kv_heads: int | None = None
    mlp_dim: int = 16
    gdn_conv_size: int = 4
    causal: bool = False
    pos_embed: bool = True
    input_range: int | None = None
    eps: float = 1e-6
    readout: str = ""   # "last" or "all" (every token answers); "" takes the task's

    def __post_init__(self) -> None:
        spec = get_task(self.task)
        if self.input_range is None and spec.input_type == "discrete":
            self.input_range = spec.vocab if spec.vocab is not None else self.seq_len
        if not self.readout:
            self.readout = spec.readout
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.arch in ("btga", "hybrid", "bgdn"):
            if self.d_model % self.n_heads != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
                )
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
                )
            if self.mlp_dim < 0:
                raise ValueError(f"mlp_dim must be >= 0, got {self.mlp_dim}")
            if self.arch in ("hybrid", "bgdn"):
                if self.arch == "hybrid" and self.n_layers < 2:
                    raise ValueError(f"hybrid requires n_layers >= 2, got {self.n_layers}")
                if self.arch == "bgdn" and self.n_layers < 1:
                    raise ValueError(f"bgdn requires n_layers >= 1, got {self.n_layers}")
                if self.gdn_conv_size < 1:
                    raise ValueError(f"gdn_conv_size must be >= 1, got {self.gdn_conv_size}")
                self.pos_embed = False
                self.causal = True
        elif self.arch == "rnn":
            if spec.input_type != "continuous":
                raise ValueError("AlgZooRNN only supports continuous-input tasks")
        else:
            raise ValueError(f"Unsupported arch: {self.arch!r}")

    @property
    def input_type(self) -> InputType:
        return get_task(self.task).input_type

    @property
    def task_type(self) -> TaskType:
        return get_task(self.task).task_type

    @property
    def output_size(self) -> int:
        return get_task(self.task).n_classes(self.seq_len, self.input_range)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        return cls(**data)


@dataclass
class LayerCache:
    q_pre: torch.Tensor                 # [B, T, H, D_h]
    q: torch.Tensor                     # [B, T, H, D_h]
    k_pre: torch.Tensor                 # [B, T, H_kv, D_h]
    k: torch.Tensor                     # [B, T, H_kv, D_h]
    v: torch.Tensor                     # [B, T, H_kv, D_h]
    attn_weights: torch.Tensor | None   # [B, H, T, T] for TGA, None for GDN
    attn_gate: torch.Tensor             # [B, T, d_model]
    ov_units: torch.Tensor              # [B, T, d_model] (post-gate mixer output before W_o)
    mlp_gate: torch.Tensor | None       # [B, T, mlp_dim]
    mlp_up: torch.Tensor | None         # [B, T, mlp_dim]
    mlp_units: torch.Tensor | None      # [B, T, mlp_dim]
    resid_mid: torch.Tensor             # [B, T, d_model]
    resid_out: torch.Tensor             # [B, T, d_model]
    mixer: MixerType = "btga"
    q_routed: torch.Tensor | None = None         # [B, T, H, D_h] post-B_h queries for bTGA / bGDN
    gdn_alpha: torch.Tensor | None = None        # [B, T, H]
    gdn_beta: torch.Tensor | None = None         # [B, T, H]
    gdn_final_state: torch.Tensor | None = None  # [B, H, D_h, D_h]


@dataclass
class ModelCache:
    layers: list[LayerCache]
    final_hidden: torch.Tensor      # [B, d_model]
    rnn_states: torch.Tensor | None = None  # [B, T, d_model] for AlgZooRNN


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gain-free RMS normalization in FP32, matching pretrain-experiment."""
    return F.rms_norm(x.float(), (x.shape[-1],), None, eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x.float(), (self.weight.shape[0],), self.weight.float(), self.eps
        ).to(x.dtype)


class BTGAAttention(nn.Module):
    """Bilinear Triply Gated Attention (bTGA) matching pretrain-experiment condition DB.

    SiLU + per-head RMSNorm on queries and keys, per-head identity-initialized Hyperball
    bilinear routing matrix B_h right-multiplying gated queries (q_h @ B_h) before SDPA,
    and a per-channel sigmoid output gate before W_o.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        causal: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.causal = causal
        self.eps = eps

        kv_dim = n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.qk_bilinear = nn.ParameterList(
            [nn.Parameter(torch.eye(self.head_dim)) for _ in range(n_heads)]
        )

    def _route_q(self, q: torch.Tensor) -> torch.Tensor:
        """Apply per-head bilinear routing q_h @ B_h on [B, T_q, H, D_h]."""
        b_mat = torch.stack(tuple(self.qk_bilinear), dim=0).to(q.dtype)
        return torch.matmul(q.transpose(1, 2), b_mat).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False, last_only: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        H, H_kv, D_h = self.n_heads, self.n_kv_heads, self.head_dim
        kv_dim = H_kv * D_h

        if last_only and not return_cache:
            # Final-layer fast path: only position T-1 needs Q, gate, O, and softmax output.
            kv = F.linear(x, torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0))
            k_pre, v = kv.split((kv_dim, kv_dim), dim=-1)
            k_pre = k_pre.view(B, T, H_kv, D_h)
            v = v.view(B, T, H_kv, D_h)

            x_last = x[:, -1:]
            qg = F.linear(x_last, torch.cat((self.q_proj.weight, self.gate_proj.weight), dim=0))
            q_pre, g_pre = qg.split((self.d_model, self.d_model), dim=-1)
            q_pre = q_pre.view(B, 1, H, D_h)

            q = F.rms_norm(F.silu(q_pre.float()), (D_h,), None, self.eps) * self.q_norm.float()
            b_mat = torch.stack(tuple(self.qk_bilinear), dim=0).float() * (1.0 / math.sqrt(D_h))
            q_h = torch.matmul(q.transpose(1, 2), b_mat)  # [B, H, 1, D_h]
            k = F.rms_norm(F.silu(k_pre.float()), (D_h,), None, self.eps)

            if self.kv_repeat > 1:
                k = k.repeat_interleave(self.kv_repeat, dim=2)
                v = v.repeat_interleave(self.kv_repeat, dim=2)

            k_h = k.transpose(1, 2)               # [B, H, T, D_h]
            v_h = v.transpose(1, 2).float()       # [B, H, T, D_h]
            scores = torch.matmul(q_h, k_h.transpose(-2, -1))
            attn_out = (
                torch.matmul(F.softmax(scores, dim=-1), v_h)
                .transpose(1, 2)
                .reshape(B, 1, self.d_model)
                .to(x.dtype)
            )
            attn_gate = torch.sigmoid(g_pre.float()).to(x.dtype)
            return self.o_proj(attn_gate * attn_out)

        qkvg = F.linear(
            x,
            torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.gate_proj.weight),
                dim=0,
            ),
        )

        if not return_cache:
            if H_kv == H:
                qk_pre, v, g_pre = qkvg.split((2 * self.d_model, kv_dim, self.d_model), dim=-1)
                qk_norm = F.rms_norm(
                    F.silu(qk_pre.float()).view(B, T, 2 * H, D_h), (D_h,), None, self.eps
                )
                q_base, k = qk_norm.split((H, H), dim=2)
                q = q_base * self.q_norm.float()
            else:
                q_pre, k_pre, v, g_pre = qkvg.split((self.d_model, kv_dim, kv_dim, self.d_model), dim=-1)
                q = (
                    F.rms_norm(F.silu(q_pre.float()).view(B, T, H, D_h), (D_h,), None, self.eps)
                    * self.q_norm.float()
                )
                k = F.rms_norm(F.silu(k_pre.float()).view(B, T, H_kv, D_h), (D_h,), None, self.eps)

            b_mat = torch.stack(tuple(self.qk_bilinear), dim=0).to(x.dtype)
            q_h = torch.matmul(q.to(x.dtype).transpose(1, 2), b_mat)
            k_h = k.to(x.dtype).transpose(1, 2)
            v_h = v.view(B, T, H_kv, D_h).transpose(1, 2)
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
                .reshape(B, T, self.d_model)
                .to(x.dtype)
            )
            return self.o_proj(attn_gate * attn_out)

        q_pre, k_pre, v, g_pre = qkvg.split((self.d_model, kv_dim, kv_dim, self.d_model), dim=-1)
        q_pre = q_pre.view(B, T, H, D_h)
        k_pre = k_pre.view(B, T, H_kv, D_h)
        v = v.view(B, T, H_kv, D_h)

        q_act = F.silu(q_pre.float())
        q = (F.rms_norm(q_act, (D_h,), None, self.eps) * self.q_norm.float()).to(x.dtype)
        q_routed = self._route_q(q)
        k_act = F.silu(k_pre.float())
        k = F.rms_norm(k_act, (D_h,), None, self.eps).to(x.dtype)
        attn_gate = torch.sigmoid(g_pre.float()).to(x.dtype)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=2)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=2)
        else:
            k_attn = k
            v_attn = v

        # [B, H, T, D_h]
        q_h = q_routed.transpose(1, 2).float()
        k_h = k_attn.transpose(1, 2).float()
        v_h = v_attn.transpose(1, 2).float()

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * (1.0 / math.sqrt(D_h))
        if self.causal:
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, v_h).transpose(1, 2).reshape(B, T, self.d_model)
        attn_out = attn_out.to(x.dtype)

        ov_units = attn_gate * attn_out
        out = self.o_proj(ov_units)
        return out, {
            "q_pre": q_pre,
            "q": q,
            "q_routed": q_routed,
            "k_pre": k_pre,
            "k": k,
            "v": v,
            "attn_weights": attn_weights.to(x.dtype),
            "attn_gate": attn_gate,
            "ov_units": ov_units,
        }


class GatedDeltaNet(nn.Module):
    """Bilinear Gated DeltaNet (bGDN) with negative eigenvalues matching pretrain-experiment condition C.

    Scalar per-head decay alpha = exp(-exp(A_log) * softplus(a_proj(x) + dt_bias)),
    update step beta = 2 * sigmoid(b_proj(x)) in (0, 2) (transition eigenvalues
    1 - beta in (-1, 1)), and per-head identity-initialized Hyperball routing
    matrix B_h right-multiplying L2-normalized queries before the recurrence:
        S_t = alpha_t S_{t-1} + beta_t k_t (v_t - (alpha_t S_{t-1})^T k_t)^T
        o_t = S_t^T ((q_t B_h) / sqrt(head_dim))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        conv_size: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_size = conv_size
        self.eps = eps

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_conv = nn.Conv1d(d_model, d_model, conv_size, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, conv_size, groups=d_model, bias=False)
        self.v_conv = nn.Conv1d(d_model, d_model, conv_size, groups=d_model, bias=False)

        self.a_proj = nn.Linear(d_model, n_heads, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)

        self.A_log = nn.Parameter(torch.empty(n_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(n_heads, dtype=torch.float32))

        self.output_norm = nn.Parameter(torch.ones(self.head_dim))
        self.qk_bilinear = nn.ParameterList(
            [nn.Parameter(torch.eye(self.head_dim)) for _ in range(n_heads)]
        )
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.reset_recurrence_parameters()

    @torch.no_grad()
    def reset_recurrence_parameters(self) -> None:
        self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1.0, 16.0).log())
        low, high = DECAY_STEP_RANGE
        dt = torch.empty_like(self.dt_bias).uniform_(math.log(low), math.log(high)).exp()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        """Fused causal depthwise conv on [B, T, 3*d_model] via shared `gdn_ops`."""
        w_cat = torch.cat((self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0).squeeze(1)
        return causal_depthwise_conv(qkv, w_cat)

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False, last_only: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, T, _ = x.shape
        H, D_h = self.n_heads, self.head_dim
        fast_last = last_only and not return_cache

        if fast_last:
            qkvab = F.linear(
                x,
                torch.cat(
                    (
                        self.q_proj.weight,
                        self.k_proj.weight,
                        self.v_proj.weight,
                        self.a_proj.weight,
                        self.b_proj.weight,
                    ),
                    dim=0,
                ),
            )
            qkv, raw_decay, b_logits = qkvab.split((3 * self.d_model, H, H), dim=-1)
            gate_logits = self.g_proj(x[:, -1:])
        else:
            qkvabg = F.linear(
                x,
                torch.cat(
                    (
                        self.q_proj.weight,
                        self.k_proj.weight,
                        self.v_proj.weight,
                        self.a_proj.weight,
                        self.b_proj.weight,
                        self.g_proj.weight,
                    ),
                    dim=0,
                ),
            )
            qkv, raw_decay, b_logits, gate_logits = qkvabg.split(
                (3 * self.d_model, H, H, self.d_model), dim=-1
            )

        if not return_cache:
            w_qkv = torch.cat((self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0).squeeze(1)
            q_f_unit, k_f, v_act = fused_qkv_conv_silu_l2norm(
                qkv, w_qkv, n_heads=H, head_dim=D_h, eps=self.eps
            )
            qkv_pre = None
        else:
            qkv_pre = self._fused_causal_conv(qkv)
            qkv_act = F.silu(qkv_pre.float())
            qk_act, v_act_flat = qkv_act.split((2 * self.d_model, self.d_model), dim=-1)
            qk_norm = _l2norm(qk_act.view(B, T, 2 * H, D_h), self.eps)
            q_f_unit, k_f = qk_norm.split((H, H), dim=2)
            v_act = v_act_flat.view(B, T, H, D_h)

        rec_dtype = q_f_unit.dtype
        b_mat = torch.stack(tuple(self.qk_bilinear), dim=0).to(rec_dtype)
        decay = gdn_decay(raw_decay, self.A_log, self.dt_bias)
        beta = 2.0 * torch.sigmoid(b_logits.float())

        if fast_last:
            q_h = torch.matmul(q_f_unit[:, -1:].transpose(1, 2), b_mat * (D_h**-0.5))
            q_routed_h = None
        elif not return_cache:
            q_h = torch.matmul(q_f_unit.transpose(1, 2), b_mat * (D_h**-0.5))
            q_routed_h = None
        else:
            q_routed_h = torch.matmul(q_f_unit.transpose(1, 2), b_mat)
            q_h = q_routed_h * (D_h**-0.5)

        output, state = gdn_recurrence(
            q_h,
            k_f.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            beta.transpose(1, 2),
            decay_h=decay.transpose(1, 2),
            b_logits=b_logits,
            raw_decay=raw_decay,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            last_only=fast_last,
            need_state=return_cache,
            allow_fla=not return_cache,
        )

        out_t = 1 if fast_last else T
        gate_logits = gate_logits.view(B, out_t, H, D_h)
        normalized = F.rms_norm(output.float(), (D_h,), self.output_norm.float(), self.eps).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.float()).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(B, out_t, self.d_model)
        out = self.o_proj(ov_units)

        if not return_cache:
            return out
        assert qkv_pre is not None and q_routed_h is not None
        q_pre, k_pre, v_pre = qkv_pre.split((self.d_model, self.d_model, self.d_model), dim=-1)
        return out, {
            "q_pre": q_pre.view(B, T, H, D_h),
            "q": q_f_unit.to(x.dtype),
            "q_routed": q_routed_h.transpose(1, 2).to(x.dtype),
            "k_pre": k_pre.view(B, T, H, D_h),
            "k": k_f.to(x.dtype),
            "v": v_act.to(x.dtype),
            "attn_weights": None,
            "attn_gate": attn_gate.reshape(B, T, self.d_model),
            "ov_units": ov_units,
            "gdn_alpha": decay.exp().to(x.dtype),
            "gdn_beta": beta.to(x.dtype),
            "gdn_final_state": state,
        }


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, mlp_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gate, up = F.linear(
            x, torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
        ).chunk(2, dim=-1)
        units = F.silu(gate.float()).to(x.dtype) * up
        out = self.down_proj(units)
        if not return_cache:
            return out
        return out, {"mlp_gate": gate, "mlp_up": up, "mlp_units": units}


class TGABlock(nn.Module):
    def __init__(self, cfg: ModelConfig, *, mixer: MixerType = "btga") -> None:
        super().__init__()
        self.mixer: MixerType = mixer
        self.pre_attn_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        if mixer == "bgdn":
            self.attn: nn.Module = GatedDeltaNet(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                conv_size=cfg.gdn_conv_size,
                eps=cfg.eps,
            )
        else:
            self.attn = BTGAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
                causal=cfg.causal,
                eps=cfg.eps,
            )
        if cfg.mlp_dim > 0:
            self.pre_mlp_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
            self.mlp = SwiGLUMLP(cfg.d_model, cfg.mlp_dim)
        else:
            self.pre_mlp_norm = None
            self.mlp = None

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False, last_only: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, LayerCache]:
        if not return_cache:
            if last_only:
                h = x[:, -1:] + self.attn(self.pre_attn_norm(x), last_only=True)
            else:
                h = x + self.attn(self.pre_attn_norm(x))
            if self.mlp is not None:
                h = h + self.mlp(self.pre_mlp_norm(h))
            return h

        attn_out, ac = self.attn(self.pre_attn_norm(x), return_cache=True)
        resid_mid = x + attn_out
        if self.mlp is not None:
            mlp_out, mc = self.mlp(self.pre_mlp_norm(resid_mid), return_cache=True)
            resid_out = resid_mid + mlp_out
        else:
            mc = {"mlp_gate": None, "mlp_up": None, "mlp_units": None}
            resid_out = resid_mid

        cache = LayerCache(
            q_pre=ac["q_pre"],
            q=ac["q"],
            k_pre=ac["k_pre"],
            k=ac["k"],
            v=ac["v"],
            attn_weights=ac["attn_weights"],
            attn_gate=ac["attn_gate"],
            ov_units=ac["ov_units"],
            mlp_gate=mc["mlp_gate"],
            mlp_up=mc["mlp_up"],
            mlp_units=mc["mlp_units"],
            resid_mid=resid_mid,
            resid_out=resid_out,
            mixer=self.mixer,
            q_routed=ac.get("q_routed"),
            gdn_alpha=ac.get("gdn_alpha"),
            gdn_beta=ac.get("gdn_beta"),
            gdn_final_state=ac.get("gdn_final_state"),
        )
        return resid_out, cache


class BTGATransformer(nn.Module):
    """Small pre-RMSNorm bTGA + SwiGLU transformer organism (condition DB)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.input_type == "discrete":
            assert cfg.input_range is not None
            self.embed = nn.Embedding(cfg.input_range, cfg.d_model)
            self.val_embed = None
        else:
            self.embed = None
            self.val_embed = nn.Linear(1, cfg.d_model, bias=False)

        if cfg.pos_embed:
            self.pos_embed = nn.Embedding(cfg.seq_len, cfg.d_model)
        else:
            self.pos_embed = None

        self.blocks = nn.ModuleList([TGABlock(cfg, mixer="btga") for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights to match pretrain-experiment's NorMuonH/NAdam scaling.

        - Bilinear QK routing matrices: identity (zero RNG draws, radius sqrt(head_dim))
        - Hyperball matrices: Normal(0, 1 / sqrt(fan_in))
        - Free-norm output gates: Normal(0, CONTROL_LR_SCALE / sqrt(fan_in))
        - Embeddings (embed, pos_embed, val_embed): Normal(0, 1)
        - Untied readout (unembed): Normal(0, 0.02)
        - Norm/query gains: ones
        """
        with torch.no_grad():
            for name, p in self.named_parameters():
                rate = matrix_rate_name(name, p)
                if ".attn.qk_bilinear." in name:
                    nn.init.eye_(p)
                elif rate is not None and is_hyperball_group(rate):
                    nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.shape[1]))
                elif is_control_matrix(name):
                    nn.init.normal_(p, mean=0.0, std=CONTROL_LR_SCALE / math.sqrt(p.shape[1]))
                elif name == "unembed.weight":
                    nn.init.normal_(p, mean=0.0, std=BASE_NORMAL_INIT_STD)
                elif name in ("embed.weight", "pos_embed.weight", "val_embed.weight"):
                    nn.init.normal_(p, mean=0.0, std=1.0)
                elif name.endswith((".pre_attn_norm.weight", ".pre_mlp_norm.weight", "final_norm.weight", ".attn.q_norm")):
                    nn.init.ones_(p)

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            h = self.embed(x)
        else:
            assert self.val_embed is not None
            h = self.val_embed(x[..., None])

        if self.pos_embed is not None:
            seq_len = h.shape[1]
            if seq_len > self.pos_embed.num_embeddings:
                raise ValueError(
                    f"Sequence length {seq_len} exceeds pos_embed size {self.pos_embed.num_embeddings}"
                )
            h = h + self.pos_embed.weight[:seq_len].unsqueeze(0)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed_inputs(x)
        if self.cfg.readout == "all":
            for block in self.blocks:
                h = block(h)
            return self.unembed(self.final_norm(h))
        for block in self.blocks[:-1]:
            h = block(h)
        h_last = self.blocks[-1](h, last_only=True)[:, 0]
        return self.unembed(self.final_norm(h_last))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        h = self._embed_inputs(x)
        layer_caches: list[LayerCache] = []
        for block in self.blocks:
            h, lc = block(h, return_cache=True)
            layer_caches.append(lc)
        final_h = self.final_norm(h if self.cfg.readout == "all" else h[:, -1])
        out = self.unembed(final_h)
        return out, ModelCache(layers=layer_caches, final_hidden=final_h)


class _NoPETransformer(nn.Module):
    """Shared NoPE causal backbone for GDN-based organisms (hybrid and pure GDN)."""

    def __init__(self, cfg: ModelConfig, mixers: list[MixerType]) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.input_type == "discrete":
            assert cfg.input_range is not None
            self.embed = nn.Embedding(cfg.input_range, cfg.d_model)
            self.val_embed = None
        else:
            self.embed = None
            # The bias is a learned constant token vector. Without a position embedding, x * w is collinear
            # for every x, and layer 0's RMSNorm would leave only sign(x); the constant keeps |x| visible.
            self.val_embed = nn.Linear(1, cfg.d_model, bias=True)

        self.pos_embed = None

        self.blocks = nn.ModuleList([TGABlock(cfg, mixer=m) for m in mixers])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights to match pretrain-experiment's NorMuonH/NAdam scaling."""
        with torch.no_grad():
            for name, p in self.named_parameters():
                rate = matrix_rate_name(name, p)
                if ".attn.qk_bilinear." in name:
                    nn.init.eye_(p)
                elif rate is not None and is_hyperball_group(rate):
                    nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.shape[1]))
                elif is_control_matrix(name):
                    nn.init.normal_(p, mean=0.0, std=CONTROL_LR_SCALE / math.sqrt(p.shape[1]))
                elif name == "unembed.weight":
                    nn.init.normal_(p, mean=0.0, std=BASE_NORMAL_INIT_STD)
                elif name in ("embed.weight", "val_embed.weight", "val_embed.bias"):
                    nn.init.normal_(p, mean=0.0, std=1.0)
                elif name.endswith(
                    (
                        ".pre_attn_norm.weight",
                        ".pre_mlp_norm.weight",
                        "final_norm.weight",
                        ".attn.q_norm",
                        ".attn.output_norm",
                    )
                ):
                    nn.init.ones_(p)

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            return self.embed(x)
        assert self.val_embed is not None
        return self.val_embed(x[..., None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed_inputs(x)
        if self.cfg.readout == "all":
            for block in self.blocks:
                h = block(h)
            return self.unembed(self.final_norm(h))
        for block in self.blocks[:-1]:
            h = block(h)
        h_last = self.blocks[-1](h, last_only=True)[:, 0]
        return self.unembed(self.final_norm(h_last))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        h = self._embed_inputs(x)
        layer_caches: list[LayerCache] = []
        for block in self.blocks:
            h, lc = block(h, return_cache=True)
            layer_caches.append(lc)
        final_h = self.final_norm(h if self.cfg.readout == "all" else h[:, -1])
        out = self.unembed(final_h)
        return out, ModelCache(layers=layer_caches, final_hidden=final_h)


class HybridTransformer(_NoPETransformer):
    """Pre-RMSNorm hybrid organism: bGDN for layers 0..L-2, NoPE bTGA for layer L-1 (condition DBC)."""

    def __init__(self, cfg: ModelConfig) -> None:
        mixers: list[MixerType] = ["bgdn" if i < cfg.n_layers - 1 else "btga" for i in range(cfg.n_layers)]
        super().__init__(cfg, mixers)


class BGDNTransformer(_NoPETransformer):
    """Pre-RMSNorm pure bGDN organism: bilinear GDN (negative eigenvalues + qk_bilinear) on every layer, NoPE."""

    def __init__(self, cfg: ModelConfig) -> None:
        mixers: list[MixerType] = ["bgdn" for _ in range(cfg.n_layers)]
        super().__init__(cfg, mixers)


class AlgZooRNN(nn.Module):
    """Reference 1-layer bias-free ReLU RNN matching ARC's AlgZoo OneLayerRNN."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=cfg.d_model,
            nonlinearity="relu",
            bias=False,
            batch_first=True,
        )
        self.linear = nn.Linear(cfg.d_model, cfg.output_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, final_state = self.rnn(x[..., None])
        return self.linear(final_state.squeeze(0))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        outputs, final_state = self.rnn(x[..., None])
        final_h = final_state.squeeze(0)
        out = self.linear(final_h)
        return out, ModelCache(layers=[], final_hidden=final_h, rnn_states=outputs)


def build_model(cfg: ModelConfig, *, seed: int | None = None) -> nn.Module:
    """Build a model with optional deterministic initialization seed."""
    if seed is not None:
        torch.manual_seed(seed)
    if cfg.arch == "btga":
        return BTGATransformer(cfg)
    if cfg.arch == "hybrid":
        return HybridTransformer(cfg)
    if cfg.arch == "bgdn":
        return BGDNTransformer(cfg)
    if cfg.arch == "rnn":
        return AlgZooRNN(cfg)
    raise ValueError(f"Unknown arch: {cfg.arch!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
