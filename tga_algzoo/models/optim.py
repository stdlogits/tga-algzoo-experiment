"""Optimizer stack and WSD schedule delegating to ``sprout.optim``.

Re-exports :class:`NorMuonH`, :class:`NAdam`, :class:`WSDSchedule`, :func:`apply_schedule`,
and :func:`build_optimizers` from ``sprout.optim``, adding only :func:`build_optimizers_from_named`
for multi-seed :class:`tga_algzoo.models.batched.BatchedModel`.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from sprout.optim import (
    BASE_NORMAL_INIT_STD,
    CONTROL_LR_SCALE,
    DEFAULT_LR,
    FREE_CONTROL_GROUP,
    MUP_BASE_DIM,
    MUP_READOUT_BASE_DIM,
    NORMUONH_LR_RATIO,
    NS_COEFFS,
    OPTIMIZER_GROUPS,
    SPECTRAL_POWER_STEPS,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    build_optimizers,
    group_parameters,
    is_control_matrix,
    is_hyperball_group,
)
from torch import Tensor

_GAIN_EXACT_NAMES = frozenset(
    {
        "embed.weight",
        "pos_embed.weight",
        "val_embed.weight",
        "val_embed.bias",
        "rnn.weight_ih_l0",
    }
)
_GAIN_SUFFIXES = (
    ".pre_attn_norm.weight",
    ".pre_mlp_norm.weight",
    "final_norm.weight",
    ".attn.q_norm",
    ".attn.q_norm.weight",
    ".attn.output_norm",
    ".attn.output_norm.weight",
    ".attn.A_log",
    ".attn.dt_bias",
    ".attn.q_conv.weight",
    ".attn.k_conv.weight",
    ".attn.v_conv.weight",
    ".attn_scale",
    ".mlp_scale",
    "_router.bias",
)


def matrix_rate_name(name: str, parameter: Tensor) -> str | None:
    """NorMuonH rate group for a trainable 2D/3D matrix, or None if NAdam owns it."""
    if (
        not parameter.requires_grad
        or parameter.ndim not in (2, 3)
        or name in ("unembed.weight", "linear.weight")
        or name in _GAIN_EXACT_NAMES
        or name.endswith(_GAIN_SUFFIXES)
    ):
        return None
    if is_control_matrix(name):
        return FREE_CONTROL_GROUP
    return "normuonh"


def nadam_rate_name(name: str) -> str:
    """NAdam rate group for parameters not owned by NorMuonH."""
    if name.endswith("_router.query"):
        return "nadam_router"
    if name in _GAIN_EXACT_NAMES or name.endswith(_GAIN_SUFFIXES):
        return "nadam_gain"
    return "nadam"


def split_parameters(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    """Partition trainable model parameters into NorMuonH and NAdam rate groups."""
    return group_parameters(model)


def build_optimizers_from_named(
    named_params: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    lr: float = DEFAULT_LR,
    mup_ratio: float = 1.0,
    compile: bool = False,
    compile_mode: str = "default",
    bf16_ns: bool = False,
    batched_dim: bool = False,
) -> list[torch.optim.Optimizer]:
    """Build ``[NorMuonH, NAdam]`` from ``(name, param)`` pairs (used by :class:`BatchedModel`)."""
    groups: dict[str, list[torch.nn.Parameter]] = {
        name: [] for names in OPTIMIZER_GROUPS for name in names
    }
    for name, parameter in named_params:
        if not parameter.requires_grad:
            continue
        probe = parameter[0] if batched_dim else parameter
        rate_name = matrix_rate_name(name, probe) or nadam_rate_name(name)
        groups[rate_name].append(parameter)

    budget = lr * NORMUONH_LR_RATIO
    rates = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        "nadam": lr,
        "nadam_router": lr * mup_ratio,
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
        bf16_ns=bf16_ns,
    )
    nadam = NAdam(
        [make_group(name) for name in OPTIMIZER_GROUPS[1]],
        lr=lr,
        compile=compile,
        compile_mode=compile_mode,
    )
    return [normuonh, nadam]


__all__ = [
    "BASE_NORMAL_INIT_STD",
    "CONTROL_LR_SCALE",
    "DEFAULT_LR",
    "FREE_CONTROL_GROUP",
    "MUP_BASE_DIM",
    "MUP_READOUT_BASE_DIM",
    "NORMUONH_LR_RATIO",
    "NS_COEFFS",
    "OPTIMIZER_GROUPS",
    "SPECTRAL_POWER_STEPS",
    "NAdam",
    "NorMuonH",
    "WSDSchedule",
    "apply_schedule",
    "build_optimizers",
    "build_optimizers_from_named",
    "group_parameters",
    "is_control_matrix",
    "is_hyperball_group",
    "matrix_rate_name",
    "nadam_rate_name",
    "split_parameters",
]
