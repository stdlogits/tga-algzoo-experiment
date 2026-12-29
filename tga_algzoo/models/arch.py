"""Small bTGA + SwiGLU, Hybrid (bGDN/bKDA + bTGA), bGDN, bKDA, and reference AlgZooRNN organisms.

Reuses ``sprout.blocks`` and ``sprout.models`` for all Transformer/bGDN/bKDA organisms while
providing the task-aware :class:`ModelConfig` wrapper and reference :class:`AlgZooRNN`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch
from sprout.blocks import (
    DECAY_STEP_RANGE,
    BGDNMixer,
    BKDAMixer,
    BlockRouter,
    BTGAAttention,
    HeadRMSNorm,
    RMSNorm,
    SwiGLUMLP,
)
from sprout.gdn_ops import fla_gdn_available, rms_normalize
from sprout.kda_ops import fla_kda_available
from sprout.models import BGDNTransformer as _SproutBGDN
from sprout.models import BKDATransformer as _SproutBKDA
from sprout.models import BTGATransformer as _SproutBTGA
from sprout.models import HybridTransformer as _SproutHybrid
from sprout.models import (
    LayerCache,
    LinearMixerType,
    MixerType,
    OrganismBlock,
    OrganismConfig,
    count_parameters,
)
from sprout.models import ModelCache as _SproutModelCache
from sprout.optim import MUP_READOUT_BASE_DIM
from torch import nn

from .tasks import InputType, TaskType, get_task

ArchType = Literal["btga", "hybrid", "bgdn", "bkda", "khybrid", "rnn"]
GatedDeltaNet = BGDNMixer
KimiDeltaAttention = BKDAMixer
TGABlock = OrganismBlock


@dataclass
class ModelConfig:
    """Task-aware configuration for bTGA, Hybrid, bGDN, bKDA, kHybrid, and reference AlgZooRNN organisms."""

    task: str
    seq_len: int
    arch: ArchType = "btga"
    d_model: int = 8
    n_layers: int | None = None
    n_heads: int = 2
    n_kv_heads: int | None = None
    btga_head_dim: int | None = None
    mlp_dim: int = 16
    gdn_heads: int | None = None
    gdn_head_dim: int | None = None
    gdn_v_heads: int | None = None
    gdn_v_head_dim: int | None = None
    gdn_conv_size: int = 4
    kda_decay_lower_bound: float | None = None
    kda_safe_gate: bool = False
    n_blocks: int | None = None
    layers_per_block: int | None = None
    branch_scale: float | None = None
    mup_base_dim: int | None = None
    causal: bool = False
    pos_embed: bool = True
    input_range: int | None = None
    eps: float = 1e-6
    readout: str = ""  # "last" or "all" (every token answers); "" takes the task's

    def __post_init__(self) -> None:
        spec = get_task(self.task)
        if self.input_range is None and spec.input_type == "discrete":
            self.input_range = spec.vocab if spec.vocab is not None else self.seq_len
        if not self.readout:
            self.readout = spec.readout
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.arch in ("btga", "hybrid", "bgdn", "bkda", "khybrid"):
            org = self.to_organism_config()
            self.n_layers = org.n_layers
            self.n_blocks = org.n_blocks
            self.layers_per_block = org.layers_per_block
            self.gdn_heads = org.gdn_heads
            self.gdn_head_dim = org.gdn_head_dim
            self.gdn_v_heads = org.gdn_v_heads
            self.gdn_v_head_dim = org.gdn_v_head_dim
            self.kda_safe_gate = org.kda_safe_gate
            self.pos_embed = org.pos_embed
            self.causal = org.causal
            self.branch_scale = org.branch_scale
            self.mup_base_dim = org.mup_base_dim
        elif self.arch == "rnn":
            if self.n_layers is None:
                self.n_layers = 2
            if spec.input_type != "continuous":
                raise ValueError("AlgZooRNN only supports continuous-input tasks")
            if self.branch_scale is None:
                self.branch_scale = 1.0
            if self.mup_base_dim is None:
                self.mup_base_dim = 0
        else:
            raise ValueError(f"Unsupported arch: {self.arch!r}")

    def to_organism_config(self) -> OrganismConfig:
        """Convert this task-aware config into a pure ``sprout.models.OrganismConfig``."""
        if self.arch == "rnn":
            raise ValueError("AlgZooRNN does not map to OrganismConfig")
        org_arch: Literal["btga", "hybrid", "bgdn", "bkda"] = (
            "hybrid" if self.arch == "khybrid" else self.arch
        )
        linear_mixer: LinearMixerType = "bkda" if self.arch in ("bkda", "khybrid") else "bgdn"
        return OrganismConfig(
            arch=org_arch,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            btga_head_dim=self.btga_head_dim,
            mlp_dim=self.mlp_dim,
            linear_mixer=linear_mixer,
            gdn_heads=self.gdn_heads,
            gdn_head_dim=self.gdn_head_dim,
            gdn_v_heads=self.gdn_v_heads,
            gdn_v_head_dim=self.gdn_v_head_dim,
            gdn_conv_size=self.gdn_conv_size,
            kda_decay_lower_bound=self.kda_decay_lower_bound,
            kda_safe_gate=self.kda_safe_gate,
            n_blocks=self.n_blocks,
            layers_per_block=self.layers_per_block,
            use_bar=True,
            branch_scale=self.branch_scale,
            mup_base_dim=self.mup_base_dim if self.mup_base_dim is not None else MUP_READOUT_BASE_DIM,
            input_type=self.input_type,
            vocab_size=self.input_range if self.input_type == "discrete" else None,
            output_size=self.output_size,
            seq_len=self.seq_len,
            causal=self.causal,
            pos_embed=self.pos_embed,
            readout="all" if self.readout == "all" else "last",
            eps=self.eps,
        )

    @property
    def use_bar(self) -> bool:
        return self.arch != "rnn"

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
        if self.arch == "bkda":
            return ["bkda"] * self.n_layers
        if self.arch in ("hybrid", "khybrid"):
            lin: MixerType = "bkda" if self.arch == "khybrid" else "bgdn"
            k = self.layers_per_block or self.n_layers
            return ["btga" if (l + 1) % k == 0 else lin for l in range(self.n_layers)]
        return []

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        return cls(**data)


@dataclass
class ModelCache(_SproutModelCache):
    """Activation cache returned by ``forward_with_cache`` (with optional ``rnn_states``)."""

    rnn_states: torch.Tensor | None = None  # [B, T, d_model] for AlgZooRNN


class BTGATransformer(_SproutBTGA):
    """Small pre-RMSNorm bTGA + SwiGLU transformer organism accepting :class:`ModelConfig`."""

    cfg: ModelConfig  # type: ignore[assignment]

    def __init__(self, cfg: ModelConfig | OrganismConfig) -> None:
        org_cfg = cfg.to_organism_config() if isinstance(cfg, ModelConfig) else cfg
        super().__init__(org_cfg)
        self.cfg = cfg  # type: ignore[assignment]


class HybridTransformer(_SproutHybrid):
    """Pre-RMSNorm hybrid organism accepting :class:`ModelConfig`."""

    cfg: ModelConfig  # type: ignore[assignment]

    def __init__(self, cfg: ModelConfig | OrganismConfig) -> None:
        org_cfg = cfg.to_organism_config() if isinstance(cfg, ModelConfig) else cfg
        super().__init__(org_cfg)
        self.cfg = cfg  # type: ignore[assignment]


class BGDNTransformer(_SproutBGDN):
    """Pre-RMSNorm pure bGDN organism accepting :class:`ModelConfig`."""

    cfg: ModelConfig  # type: ignore[assignment]

    def __init__(self, cfg: ModelConfig | OrganismConfig) -> None:
        org_cfg = cfg.to_organism_config() if isinstance(cfg, ModelConfig) else cfg
        super().__init__(org_cfg)
        self.cfg = cfg  # type: ignore[assignment]


class BKDATransformer(_SproutBKDA):
    """Pre-RMSNorm pure bKDA organism accepting :class:`ModelConfig`."""

    cfg: ModelConfig  # type: ignore[assignment]

    def __init__(self, cfg: ModelConfig | OrganismConfig) -> None:
        org_cfg = cfg.to_organism_config() if isinstance(cfg, ModelConfig) else cfg
        super().__init__(org_cfg)
        self.cfg = cfg  # type: ignore[assignment]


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
        outputs, final_state = self.rnn(x[..., None])
        h = outputs if self.cfg.readout == "all" else final_state.squeeze(0)
        return self.linear(h)

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        outputs, final_state = self.rnn(x[..., None])
        final_h = outputs if self.cfg.readout == "all" else final_state.squeeze(0)
        out = self.linear(final_h)
        return out, ModelCache(layers=[], final_hidden=final_h, rnn_states=outputs)


def build_model(cfg: ModelConfig, *, seed: int | None = None) -> nn.Module:
    """Build a model with optional deterministic initialization seed."""
    if seed is not None:
        torch.manual_seed(seed)
    if cfg.arch == "btga":
        return BTGATransformer(cfg)
    if cfg.arch in ("hybrid", "khybrid"):
        return HybridTransformer(cfg)
    if cfg.arch == "bgdn":
        return BGDNTransformer(cfg)
    if cfg.arch == "bkda":
        return BKDATransformer(cfg)
    if cfg.arch == "rnn":
        return AlgZooRNN(cfg)
    raise ValueError(f"Unknown arch: {cfg.arch!r}")


__all__ = [
    "DECAY_STEP_RANGE",
    "AlgZooRNN",
    "ArchType",
    "BGDNMixer",
    "BGDNTransformer",
    "BKDAMixer",
    "BKDATransformer",
    "BTGAAttention",
    "BTGATransformer",
    "BlockRouter",
    "GatedDeltaNet",
    "HeadRMSNorm",
    "HybridTransformer",
    "KimiDeltaAttention",
    "LayerCache",
    "LinearMixerType",
    "MixerType",
    "ModelCache",
    "ModelConfig",
    "OrganismBlock",
    "OrganismConfig",
    "RMSNorm",
    "SwiGLUMLP",
    "TGABlock",
    "build_model",
    "count_parameters",
    "fla_gdn_available",
    "fla_kda_available",
    "rms_normalize",
]
