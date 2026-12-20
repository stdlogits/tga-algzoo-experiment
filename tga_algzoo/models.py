"""Small TGA + SwiGLU model organisms and AlgZoo reference baselines."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .optim import (
    BASE_NORMAL_INIT_STD,
    CONTROL_LR_SCALE,
    is_control_matrix,
    is_hyperball_group,
    matrix_rate_name,
)
from .tasks import InputType, TaskType, get_task

ArchType = Literal["tga", "rnn"]


@dataclass
class ModelConfig:
    task: str
    seq_len: int
    arch: ArchType = "tga"
    d_model: int = 8
    n_layers: int = 2
    n_heads: int = 2
    n_kv_heads: int | None = None
    mlp_dim: int = 16
    causal: bool = False
    pos_embed: bool = True
    eot_token: bool = False
    eot_hidden: bool = False  # value tokens may not attend to the EOT token (it reads, but is not read)
    input_range: int | None = None
    eps: float = 1e-6

    def __post_init__(self) -> None:
        spec = get_task(self.task)
        if self.input_range is None and spec.input_type == "discrete":
            self.input_range = self.seq_len
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.eot_hidden and not self.eot_token:
            raise ValueError("eot_hidden needs eot_token")
        if self.arch == "tga":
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
        return self.seq_len if self.task_type == "dist" else 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def total_seq_len(self) -> int:
        return self.seq_len + (1 if (self.arch == "tga" and self.eot_token) else 0)

    def attention_block(self) -> torch.Tensor | None:
        """[T, T] bool, True where a query token may not attend to a key token (None: no block)."""
        if not self.eot_hidden:
            return None
        m = torch.zeros(self.total_seq_len, self.total_seq_len, dtype=torch.bool)
        m[: self.seq_len, self.seq_len :] = True
        return m

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        return cls(**data)


@dataclass
class LayerCache:
    q_pre: torch.Tensor        # [B, T, H, D_h]
    q: torch.Tensor            # [B, T, H, D_h]
    k_pre: torch.Tensor        # [B, T, H_kv, D_h]
    k: torch.Tensor            # [B, T, H_kv, D_h]
    v: torch.Tensor            # [B, T, H_kv, D_h]
    attn_weights: torch.Tensor # [B, H, T, T]
    attn_gate: torch.Tensor    # [B, T, d_model]
    ov_units: torch.Tensor     # [B, T, d_model] (post-gate attention output before W_o)
    mlp_gate: torch.Tensor | None   # [B, T, mlp_dim]
    mlp_up: torch.Tensor | None     # [B, T, mlp_dim]
    mlp_units: torch.Tensor | None  # [B, T, mlp_dim]
    resid_mid: torch.Tensor    # [B, T, d_model]
    resid_out: torch.Tensor    # [B, T, d_model]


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


class TGAAttention(nn.Module):
    """Canonical Triply Gated Attention matching pretrain-experiment condition S."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        causal: bool = False,
        block: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.register_buffer("block", block, persistent=False)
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

    def _blocked(self, T: int, device) -> torch.Tensor:
        """[T, T] bool: pairs that get no attention (causal future and/or the config's block)."""
        m = torch.zeros((T, T), dtype=torch.bool, device=device)
        if self.causal:
            m = torch.triu(torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1)
        if self.block is not None:
            m = m | self.block.to(device)
        return m

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        q_pre = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k_pre = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        q_act = F.silu(q_pre.float())
        q = (F.rms_norm(q_act, (self.head_dim,), None, self.eps) * self.q_norm.float()).to(x.dtype)
        k_act = F.silu(k_pre.float())
        k = F.rms_norm(k_act, (self.head_dim,), None, self.eps).to(x.dtype)

        if not return_cache:
            q_h = q.transpose(1, 2).float()
            k_h = k.transpose(1, 2).float()
            v_h = v.transpose(1, 2).float()
            attn_out = (
                F.scaled_dot_product_attention(
                    q_h,
                    k_h,
                    v_h,
                    attn_mask=None if self.block is None else ~self._blocked(T, x.device),
                    is_causal=self.causal and self.block is None,
                    enable_gqa=(self.kv_repeat > 1),
                )
                .transpose(1, 2)
                .reshape(B, T, self.d_model)
                .to(x.dtype)
            )
            attn_gate = torch.sigmoid(self.gate_proj(x).float()).to(x.dtype)
            return self.o_proj(attn_gate * attn_out)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=2)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=2)
        else:
            k_attn = k
            v_attn = v

        # [B, H, T, D_h]
        q_h = q.transpose(1, 2).float()
        k_h = k_attn.transpose(1, 2).float()
        v_h = v_attn.transpose(1, 2).float()

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if self.causal or self.block is not None:
            scores = scores.masked_fill(self._blocked(T, x.device), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, v_h).transpose(1, 2).reshape(B, T, self.d_model)
        attn_out = attn_out.to(x.dtype)

        attn_gate = torch.sigmoid(self.gate_proj(x).float()).to(x.dtype)
        ov_units = attn_gate * attn_out
        out = self.o_proj(ov_units)
        return out, {
            "q_pre": q_pre,
            "q": q,
            "k_pre": k_pre,
            "k": k,
            "v": v,
            "attn_weights": attn_weights.to(x.dtype),
            "attn_gate": attn_gate,
            "ov_units": ov_units,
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
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        units = F.silu(gate.float()).to(x.dtype) * up
        out = self.down_proj(units)
        if not return_cache:
            return out
        return out, {"mlp_gate": gate, "mlp_up": up, "mlp_units": units}


class TGABlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.pre_attn_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.attn = TGAAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
            causal=cfg.causal,
            block=cfg.attention_block(),
            eps=cfg.eps,
        )
        if cfg.mlp_dim > 0:
            self.pre_mlp_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
            self.mlp = SwiGLUMLP(cfg.d_model, cfg.mlp_dim)
        else:
            self.pre_mlp_norm = None
            self.mlp = None

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, LayerCache]:
        if not return_cache:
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
        )
        return resid_out, cache


class TGATransformer(nn.Module):
    """Small pre-RMSNorm TGA + SwiGLU transformer organism."""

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
            self.pos_embed = nn.Embedding(cfg.total_seq_len, cfg.d_model)
        else:
            self.pos_embed = None

        if cfg.eot_token:
            self.eot_embed = nn.Parameter(torch.empty(1, 1, cfg.d_model))
        else:
            self.eot_embed = None

        self.blocks = nn.ModuleList([TGABlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights to match pretrain-experiment's NorMuonH/NAdam scaling.

        - Hyperball matrices: Normal(0, 1 / sqrt(fan_in))
        - Free-norm output gates: Normal(0, CONTROL_LR_SCALE / sqrt(fan_in))
        - Embeddings (embed, pos_embed, eot_embed, val_embed): Normal(0, 1)
        - Untied readout (unembed): Normal(0, 0.02)
        - Norm/query gains: ones
        """
        with torch.no_grad():
            for name, p in self.named_parameters():
                rate = matrix_rate_name(name, p)
                if rate is not None and is_hyperball_group(rate):
                    nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.shape[1]))
                elif is_control_matrix(name):
                    nn.init.normal_(p, mean=0.0, std=CONTROL_LR_SCALE / math.sqrt(p.shape[1]))
                elif name == "unembed.weight":
                    nn.init.normal_(p, mean=0.0, std=BASE_NORMAL_INIT_STD)
                elif name in ("embed.weight", "pos_embed.weight", "eot_embed", "val_embed.weight"):
                    nn.init.normal_(p, mean=0.0, std=1.0)
                elif name.endswith((".pre_attn_norm.weight", ".pre_mlp_norm.weight", "final_norm.weight", ".attn.q_norm")):
                    nn.init.ones_(p)

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            h = self.embed(x)
        else:
            assert self.val_embed is not None
            h = self.val_embed(x[..., None])

        if self.eot_embed is not None:
            eot = self.eot_embed.expand(h.shape[0], 1, -1)
            h = torch.cat([h, eot], dim=1)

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
        for block in self.blocks:
            h = block(h)
        return self.unembed(self.final_norm(h[:, -1]))

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        h = self._embed_inputs(x)
        layer_caches: list[LayerCache] = []
        for block in self.blocks:
            h, lc = block(h, return_cache=True)
            layer_caches.append(lc)
        final_h = self.final_norm(h[:, -1])
        out = self.unembed(final_h)
        return out, ModelCache(layers=layer_caches, final_hidden=final_h)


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
    if cfg.arch == "tga":
        return TGATransformer(cfg)
    if cfg.arch == "rnn":
        return AlgZooRNN(cfg)
    raise ValueError(f"Unknown arch: {cfg.arch!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
