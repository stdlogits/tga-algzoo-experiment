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
    causal_mask,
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
    MUP_READOUT_BASE_DIM,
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
    btga_head_dim: int | None = None
    mlp_dim: int = 16
    gdn_heads: int | None = None
    gdn_head_dim: int | None = None
    gdn_conv_size: int = 4
    n_blocks: int | None = None
    layers_per_block: int | None = None
    branch_scale: float | None = None
    mup_base_dim: int | None = None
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
            if self.btga_head_dim is None and self.d_model % self.n_heads != 0:
                if not (self.arch == "bgdn" and self.gdn_heads is not None and self.gdn_head_dim is not None):
                    raise ValueError(
                        f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
                    )
            if self.btga_head_dim is not None and self.btga_head_dim < 1:
                raise ValueError(f"btga_head_dim must be >= 1, got {self.btga_head_dim}")
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
                )
            if self.mlp_dim < 0:
                raise ValueError(f"mlp_dim must be >= 0, got {self.mlp_dim}")

            # Resolve block layout (n_blocks * layers_per_block == n_layers).
            if self.n_blocks is not None and self.layers_per_block is not None:
                if self.n_blocks < 1 or self.layers_per_block < 1:
                    raise ValueError(
                        f"n_blocks ({self.n_blocks}) and layers_per_block ({self.layers_per_block}) must be >= 1"
                    )
                expected_l = self.n_blocks * self.layers_per_block
                if self.n_layers != expected_l:
                    if self.n_layers == 2:
                        self.n_layers = expected_l
                    else:
                        raise ValueError(
                            f"n_layers ({self.n_layers}) != n_blocks * layers_per_block ({expected_l})"
                        )
            elif self.layers_per_block is not None:
                if self.layers_per_block < 1:
                    raise ValueError(f"layers_per_block must be >= 1, got {self.layers_per_block}")
                if self.n_layers < 1 or self.n_layers % self.layers_per_block != 0:
                    raise ValueError(
                        f"n_layers ({self.n_layers}) must be divisible by layers_per_block ({self.layers_per_block})"
                    )
                self.n_blocks = self.n_layers // self.layers_per_block
            elif self.n_blocks is not None:
                if self.n_blocks < 1:
                    raise ValueError(f"n_blocks must be >= 1, got {self.n_blocks}")
                if self.n_layers < 1 or self.n_layers % self.n_blocks != 0:
                    raise ValueError(
                        f"n_layers ({self.n_layers}) must be divisible by n_blocks ({self.n_blocks})"
                    )
                self.layers_per_block = self.n_layers // self.n_blocks
            else:
                self.n_blocks = 1
                self.layers_per_block = self.n_layers

            if self.n_layers < 1:
                raise ValueError(f"{self.arch} requires n_layers >= 1, got {self.n_layers}")
            if self.arch == "hybrid" and self.layers_per_block < 2:
                raise ValueError(
                    f"hybrid requires layers_per_block >= 2 (got {self.layers_per_block}, n_layers={self.n_layers})"
                )

            # Resolve bGDN geometry: 2xH / 0.5xD relative to bTGA when D_btga >= 8 (and even).
            if self.arch == "hybrid":
                d_btga = self.btga_head_dim if self.btga_head_dim is not None else (self.d_model // self.n_heads)
                if self.gdn_heads is None and self.gdn_head_dim is None:
                    if d_btga >= 8 and d_btga % 2 == 0:
                        self.gdn_heads = 2 * self.n_heads
                        self.gdn_head_dim = d_btga // 2
                    else:
                        self.gdn_heads = self.n_heads
                        self.gdn_head_dim = d_btga
                elif self.gdn_heads is None:
                    assert self.gdn_head_dim is not None
                    if self.gdn_head_dim < 1 or self.d_model % self.gdn_head_dim != 0:
                        raise ValueError(
                            f"gdn_head_dim ({self.gdn_head_dim}) must divide d_model ({self.d_model}) when gdn_heads is omitted"
                        )
                    self.gdn_heads = self.d_model // self.gdn_head_dim
                elif self.gdn_head_dim is None:
                    if self.gdn_heads < 1 or self.d_model % self.gdn_heads != 0:
                        raise ValueError(
                            f"gdn_heads ({self.gdn_heads}) must divide d_model ({self.d_model}) when gdn_head_dim is omitted"
                        )
                    self.gdn_head_dim = self.d_model // self.gdn_heads
                elif self.gdn_heads < 1 or self.gdn_head_dim < 1:
                    raise ValueError(
                        f"gdn_heads ({self.gdn_heads}) and gdn_head_dim ({self.gdn_head_dim}) must be >= 1"
                    )
            elif self.arch == "bgdn":
                if self.gdn_heads is None:
                    self.gdn_heads = self.n_heads
                if self.gdn_head_dim is None:
                    self.gdn_head_dim = self.d_model // self.n_heads
                if self.gdn_heads < 1 or self.gdn_head_dim < 1:
                    raise ValueError(
                        f"gdn_heads ({self.gdn_heads}) and gdn_head_dim ({self.gdn_head_dim}) must be >= 1"
                    )

            if self.arch in ("hybrid", "bgdn"):
                if self.gdn_conv_size < 1:
                    raise ValueError(f"gdn_conv_size must be >= 1, got {self.gdn_conv_size}")
                self.pos_embed = False
                self.causal = True

            if self.branch_scale is None:
                self.branch_scale = math.sqrt(2.0 / self.n_layers)
            elif self.branch_scale <= 0.0:
                raise ValueError(f"branch_scale must be > 0, got {self.branch_scale}")
            if self.mup_base_dim is None:
                self.mup_base_dim = MUP_READOUT_BASE_DIM
            elif self.mup_base_dim < 0:
                raise ValueError(f"mup_base_dim must be >= 0, got {self.mup_base_dim}")
        elif self.arch == "rnn":
            if spec.input_type != "continuous":
                raise ValueError("AlgZooRNN only supports continuous-input tasks")
            if self.branch_scale is None:
                self.branch_scale = 1.0
            if self.mup_base_dim is None:
                self.mup_base_dim = 0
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
        if self.btga_head_dim is not None:
            return self.btga_head_dim
        return self.d_model // self.n_heads

    @property
    def mup_ratio(self) -> float:
        if not self.mup_base_dim:
            return 1.0
        return self.mup_base_dim / self.d_model

    @property
    def routing_block_size(self) -> int:
        if self.arch == "rnn" or not self.layers_per_block:
            return 0
        return int(self.layers_per_block)

    def layer_mixers(self) -> list[MixerType]:
        if self.arch == "btga":
            return ["btga"] * self.n_layers
        if self.arch == "bgdn":
            return ["bgdn"] * self.n_layers
        if self.arch == "hybrid":
            k = self.layers_per_block or self.n_layers
            return ["btga" if (l + 1) % k == 0 else "bgdn" for l in range(self.n_layers)]
        return []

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


class BlockRouter(nn.Module):
    """Single-head Block AttnRes router: RMS-normed bank keys scored by query + static bias."""

    def __init__(self, d_model: int, n_sources: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if n_sources < 2:
            raise ValueError(f"BlockRouter needs at least 2 sources, got {n_sources}")
        self.d_model = d_model
        self.n_sources = n_sources
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(d_model))
        self.bias = nn.Parameter(torch.zeros(n_sources))

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        if len(sources) != self.n_sources:
            raise ValueError(f"BlockRouter expected {self.n_sources} sources, got {len(sources)}")
        if self.n_sources == 2:
            s0, s1 = sources
            q = self.query.to(s0.dtype)
            l0 = (s0 * q).float().sum(dim=-1) * torch.rsqrt(s0.float().square().mean(dim=-1) + self.eps)
            l1 = (s1 * q).float().sum(dim=-1) * torch.rsqrt(s1.float().square().mean(dim=-1) + self.eps)
            b = self.bias.float()
            w1 = torch.sigmoid(l1 - l0 + (b[1] - b[0])).to(s0.dtype).unsqueeze(-1)
            return s0 + w1 * (s1 - s0)
        values = torch.stack(sources, dim=0)  # [N, B, T, d]
        q = self.query.to(values.dtype)
        dots = (values * q).float().sum(dim=-1)
        inv_rms = torch.rsqrt(values.float().square().mean(dim=-1) + self.eps)
        logits = dots * inv_rms + self.bias.float()[:, None, None]
        weights = logits.softmax(dim=0)
        return (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=0)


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
        head_dim: int | None = None,
        causal: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads if head_dim is None else head_dim
        self.q_dim = n_heads * self.head_dim
        self.kv_repeat = n_heads // n_kv_heads
        self.causal = causal
        self.eps = eps

        kv_dim = n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, self.q_dim, bias=False)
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
            q_pre, g_pre = qg.split((self.q_dim, self.q_dim), dim=-1)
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
                .reshape(B, 1, self.q_dim)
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
                qk_pre, v, g_pre = qkvg.split((2 * self.q_dim, kv_dim, self.q_dim), dim=-1)
                qk_norm = F.rms_norm(
                    F.silu(qk_pre.float()).view(B, T, 2 * H, D_h), (D_h,), None, self.eps
                )
                q_base, k = qk_norm.split((H, H), dim=2)
                q = q_base * self.q_norm.float()
            else:
                q_pre, k_pre, v, g_pre = qkvg.split((self.q_dim, kv_dim, kv_dim, self.q_dim), dim=-1)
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
            if x.device.type == "mps" and T <= 32:
                if self.kv_repeat > 1:
                    k_h = k_h.repeat_interleave(self.kv_repeat, dim=1)
                    v_h = v_h.repeat_interleave(self.kv_repeat, dim=1)
                bh = B * H
                scores = torch.bmm(q_h.reshape(bh, T, D_h), k_h.reshape(bh, T, D_h).transpose(-2, -1)) * (
                    D_h**-0.5
                )
                if self.causal:
                    scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
                attn_out = (
                    torch.bmm(F.softmax(scores, dim=-1), v_h.reshape(bh, T, D_h))
                    .view(B, H, T, D_h)
                    .transpose(1, 2)
                    .reshape(B, T, self.q_dim)
                    .to(x.dtype)
                )
            else:
                attn_out = (
                    F.scaled_dot_product_attention(
                        q_h,
                        k_h,
                        v_h,
                        is_causal=self.causal,
                        enable_gqa=(self.kv_repeat > 1),
                    )
                    .transpose(1, 2)
                    .reshape(B, T, self.q_dim)
                    .to(x.dtype)
                )
            return self.o_proj(attn_gate * attn_out)

        q_pre, k_pre, v, g_pre = qkvg.split((self.q_dim, kv_dim, kv_dim, self.q_dim), dim=-1)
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
        attn_out = torch.matmul(attn_weights, v_h).transpose(1, 2).reshape(B, T, self.q_dim)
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
        head_dim: int | None = None,
        conv_size: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads if head_dim is None else head_dim
        self.projection_size = n_heads * self.head_dim
        self.conv_size = conv_size
        self.eps = eps

        proj = self.projection_size
        self.q_proj = nn.Linear(d_model, proj, bias=False)
        self.k_proj = nn.Linear(d_model, proj, bias=False)
        self.v_proj = nn.Linear(d_model, proj, bias=False)

        self.q_conv = nn.Conv1d(proj, proj, conv_size, groups=proj, bias=False)
        self.k_conv = nn.Conv1d(proj, proj, conv_size, groups=proj, bias=False)
        self.v_conv = nn.Conv1d(proj, proj, conv_size, groups=proj, bias=False)

        self.a_proj = nn.Linear(d_model, n_heads, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads, bias=False)
        self.g_proj = nn.Linear(d_model, proj, bias=False)

        self.A_log = nn.Parameter(torch.empty(n_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(n_heads, dtype=torch.float32))

        self.output_norm = nn.Parameter(torch.ones(self.head_dim))
        self.qk_bilinear = nn.ParameterList(
            [nn.Parameter(torch.eye(self.head_dim)) for _ in range(n_heads)]
        )
        self.o_proj = nn.Linear(proj, d_model, bias=False)

        self.reset_recurrence_parameters()

    @torch.no_grad()
    def reset_recurrence_parameters(self) -> None:
        self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1.0, 16.0).log())
        low, high = DECAY_STEP_RANGE
        dt = torch.empty_like(self.dt_bias).uniform_(math.log(low), math.log(high)).exp()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        """Fused causal depthwise conv on [B, T, 3*projection_size] via shared `gdn_ops`."""
        w_cat = torch.cat((self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0).squeeze(1)
        return causal_depthwise_conv(qkv, w_cat)

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False, last_only: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, T, _ = x.shape
        H, D_h = self.n_heads, self.head_dim
        proj = self.projection_size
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
            qkv, raw_decay, b_logits = qkvab.split((3 * proj, H, H), dim=-1)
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
                (3 * proj, H, H, proj), dim=-1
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
            qk_act, v_act_flat = qkv_act.split((2 * proj, proj), dim=-1)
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
            return_bhtd=not return_cache,
        )

        out_t = 1 if fast_last else T
        gate_logits = gate_logits.view(B, out_t, H, D_h)
        if not return_cache:
            normalized = (
                F.rms_norm(output.float(), (D_h,), self.output_norm.float(), self.eps)
                .transpose(1, 2)
                .to(x.dtype)
            )
        else:
            normalized = F.rms_norm(output.float(), (D_h,), self.output_norm.float(), self.eps).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.float()).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(B, out_t, proj)
        out = self.o_proj(ov_units)

        if not return_cache:
            return out
        assert qkv_pre is not None and q_routed_h is not None
        q_pre, k_pre, v_pre = qkv_pre.split((proj, proj, proj), dim=-1)
        return out, {
            "q_pre": q_pre.view(B, T, H, D_h),
            "q": q_f_unit.to(x.dtype),
            "q_routed": q_routed_h.transpose(1, 2).to(x.dtype),
            "k_pre": k_pre.view(B, T, H, D_h),
            "k": k_f.to(x.dtype),
            "v": v_act.to(x.dtype),
            "attn_weights": None,
            "attn_gate": attn_gate.reshape(B, T, proj),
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
    def __init__(self, cfg: ModelConfig, *, mixer: MixerType = "btga", layer_idx: int = 0) -> None:
        super().__init__()
        self.mixer: MixerType = mixer
        self.layer_idx = layer_idx
        self.branch_scale = float(
            cfg.branch_scale if cfg.branch_scale is not None else math.sqrt(2.0 / cfg.n_layers)
        )
        self.attn_scale = nn.Parameter(torch.ones(()))
        self.pre_attn_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        if mixer == "bgdn":
            self.attn: nn.Module = GatedDeltaNet(
                d_model=cfg.d_model,
                n_heads=cfg.gdn_heads or cfg.n_heads,
                head_dim=cfg.gdn_head_dim,
                conv_size=cfg.gdn_conv_size,
                eps=cfg.eps,
            )
        else:
            self.attn = BTGAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
                head_dim=cfg.head_dim,
                causal=cfg.causal,
                eps=cfg.eps,
            )
        if cfg.mlp_dim > 0:
            self.pre_mlp_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
            self.mlp = SwiGLUMLP(cfg.d_model, cfg.mlp_dim)
            self.mlp_scale: nn.Parameter | None = nn.Parameter(torch.ones(()))
        else:
            self.pre_mlp_norm = None
            self.mlp = None
            self.mlp_scale = None

        k_blk = cfg.layers_per_block or cfg.n_layers
        n_banks = 1 + (layer_idx // k_blk)
        opens = (layer_idx % k_blk) == 0
        n_attn_src = n_banks if opens else (n_banks + 1)
        self.attn_router: BlockRouter | None = (
            None if n_attn_src < 2 else BlockRouter(cfg.d_model, n_attn_src, eps=cfg.eps)
        )
        self.mlp_router: BlockRouter | None = (
            BlockRouter(cfg.d_model, n_banks + 1, eps=cfg.eps) if self.mlp is not None else None
        )

    def _make_cache(
        self,
        ac: dict[str, torch.Tensor | None],
        mc: dict[str, torch.Tensor | None],
        resid_mid: torch.Tensor,
        resid_out: torch.Tensor,
    ) -> LayerCache:
        return LayerCache(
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

    def forward(
        self,
        banks: list[torch.Tensor],
        cell_partial: torch.Tensor | None,
        *,
        opens: bool,
        return_cache: bool = False,
        last_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, LayerCache]:
        attn_sources = banks if opens else [*banks, cell_partial]
        x_attn = attn_sources[0] if self.attn_router is None else self.attn_router(attn_sources)
        a_scale = self.branch_scale * self.attn_scale

        if not return_cache:
            a = a_scale * self.attn(self.pre_attn_norm(x_attn), last_only=last_only)
            if opens:
                partial = a
            else:
                assert cell_partial is not None
                partial = (cell_partial[:, -1:] if last_only else cell_partial) + a
            if self.mlp is not None:
                assert self.pre_mlp_norm is not None and self.mlp_scale is not None and self.mlp_router is not None
                mlp_banks = [s[:, -1:] for s in banks] if last_only else banks
                x_mlp = self.mlp_router([*mlp_banks, partial])
                m = (self.branch_scale * self.mlp_scale) * self.mlp(self.pre_mlp_norm(x_mlp))
                partial = partial + m
            return partial

        attn_out, ac = self.attn(self.pre_attn_norm(x_attn), return_cache=True)
        a = a_scale * attn_out
        if opens:
            resid_mid = a
        else:
            assert cell_partial is not None
            resid_mid = cell_partial + a
        if self.mlp is not None:
            assert self.pre_mlp_norm is not None and self.mlp_scale is not None and self.mlp_router is not None
            x_mlp = self.mlp_router([*banks, resid_mid])
            mlp_out, mc = self.mlp(self.pre_mlp_norm(x_mlp), return_cache=True)
            resid_out = resid_mid + (self.branch_scale * self.mlp_scale) * mlp_out
        else:
            mc = {"mlp_gate": None, "mlp_up": None, "mlp_units": None}
            resid_out = resid_mid
        return resid_out, self._make_cache(ac, mc, resid_mid, resid_out)


class _TrunkMixin:
    cfg: ModelConfig
    blocks: nn.ModuleList
    final_norm: RMSNorm
    unembed: nn.Linear
    readout_router: BlockRouter | None

    def _init_common_weights(self, embed_names: tuple[str, ...]) -> None:
        with torch.no_grad():
            for name, p in self.named_parameters():
                rate = matrix_rate_name(name, p)
                if ".attn.qk_bilinear." in name:
                    nn.init.eye_(p)
                elif name.endswith(("_router.query", "_router.bias")):
                    nn.init.zeros_(p)
                elif name.endswith((".attn_scale", ".mlp_scale")):
                    nn.init.ones_(p)
                elif rate is not None and is_hyperball_group(rate):
                    nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.shape[1]))
                elif is_control_matrix(name):
                    nn.init.normal_(p, mean=0.0, std=CONTROL_LR_SCALE / math.sqrt(p.shape[1]))
                elif name == "unembed.weight":
                    nn.init.normal_(p, mean=0.0, std=BASE_NORMAL_INIT_STD)
                elif name in embed_names:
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

    def _readout_logits(self, h_top: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        final_h = self.final_norm(h_top)
        ratio = self.cfg.mup_ratio
        logits = self.unembed(final_h * ratio if ratio != 1.0 else final_h)
        return logits, final_h

    def _forward_trunk(self, h: torch.Tensor) -> torch.Tensor:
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
            ro_sources = [s[:, -1:] if s.shape[1] > 1 else s for s in banks]
            h_top = self.readout_router(ro_sources)[:, 0]
        return self._readout_logits(h_top)[0]

    def _forward_trunk_with_cache(self, h: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        layer_caches: list[LayerCache] = []
        k_blk = self.cfg.layers_per_block or self.cfg.n_layers
        n_layers = len(self.blocks)
        banks: list[torch.Tensor] = [h]
        partial: torch.Tensor | None = None
        for l, block in enumerate(self.blocks):
            opens = (l % k_blk) == 0
            partial, lc = block(banks, partial, opens=opens, return_cache=True)
            layer_caches.append(lc)
            if (l + 1) % k_blk == 0 or l == n_layers - 1:
                banks.append(partial)
                partial = None
        h_all = self.readout_router(banks)
        h_top = h_all if self.cfg.readout == "all" else h_all[:, -1]
        out, final_h = self._readout_logits(h_top)
        return out, ModelCache(layers=layer_caches, final_hidden=final_h)


class BTGATransformer(_TrunkMixin, nn.Module):
    """Small pre-RMSNorm bTGA + SwiGLU transformer organism."""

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

        self.blocks = nn.ModuleList(
            [TGABlock(cfg, mixer="btga", layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.readout_router = BlockRouter(cfg.d_model, 1 + (cfg.n_blocks or 1), eps=cfg.eps)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_common_weights(("embed.weight", "pos_embed.weight", "val_embed.weight"))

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
        return self._forward_trunk(self._embed_inputs(x))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        return self._forward_trunk_with_cache(self._embed_inputs(x))


class _NoPETransformer(_TrunkMixin, nn.Module):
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

        self.blocks = nn.ModuleList(
            [TGABlock(cfg, mixer=m, layer_idx=i) for i, m in enumerate(mixers)]
        )
        self.readout_router = BlockRouter(cfg.d_model, 1 + (cfg.n_blocks or 1), eps=cfg.eps)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_common_weights(("embed.weight", "val_embed.weight", "val_embed.bias"))

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            return self.embed(x)
        assert self.val_embed is not None
        return self.val_embed(x[..., None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_trunk(self._embed_inputs(x))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        return self._forward_trunk_with_cache(self._embed_inputs(x))


class HybridTransformer(_NoPETransformer):
    """Pre-RMSNorm hybrid organism: repeating blocks of (K-1) bGDN + 1 NoPE bTGA."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg, cfg.layer_mixers())


class BGDNTransformer(_NoPETransformer):
    """Pre-RMSNorm pure bGDN organism: bilinear GDN (negative eigenvalues + qk_bilinear) on every layer, NoPE."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg, cfg.layer_mixers())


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
