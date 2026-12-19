"""Optimizer stack and WSD schedule matching pretrain-experiment.

- NorMuonH: Nesterov momentum (0.95), 5-step quintic Newton-Schulz
  orthogonalization, longer-axis second-moment adaptation (0.95), and
  spectrally scaled updates (3 power iterations with strongest-row restart).
  Hyperball groups take tangent steps retracted onto each matrix's initial
  FP32 Frobenius sphere; free-norm control groups (output gates, RNN
  recurrent matrices) take the full step so their norm can set temperatures.
- NAdam: constant-momentum Nesterov Adam (momentum=0.95, beta2=0.95, no
  momentum-warming ramp). O(1)-scale parameters (embeddings, norm gains,
  query gains) run at the NorMuonH rate (20 * lr); the 0.02-scale readout
  runs at base lr.
- No weight decay in any group.
- WSD schedule: linear warmup -> constant stable phase -> 1 - sqrt(u) cooldown
  reaching zero at the final step.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import Tensor

NS_COEFFS = (3.4445, -4.7750, 2.0315)
SPECTRAL_POWER_STEPS = 3

DEFAULT_LR = 5e-4
NORMUONH_LR_RATIO = 20.0
BASE_NORMAL_INIT_STD = 0.02
MUP_BASE_DIM = 1536
CONTROL_LR_SCALE = BASE_NORMAL_INIT_STD * math.sqrt(MUP_BASE_DIM)

FREE_CONTROL_GROUP = "normuon_control"

_GAIN_EXACT_NAMES = frozenset(
    {
        "embed.weight",
        "pos_embed.weight",
        "eot_embed",
        "val_embed.weight",
        "rnn.weight_ih_l0",
    }
)
_GAIN_SUFFIXES = (
    ".pre_attn_norm.weight",
    ".pre_mlp_norm.weight",
    "final_norm.weight",
    ".attn.q_norm",
)


def is_control_matrix(name: str) -> bool:
    """Free-norm 2D matrices whose scale sets sigmoid temperature or RNN gain."""
    return name.endswith(".attn.gate_proj.weight") or name == "rnn.weight_hh_l0"


def matrix_rate_name(name: str, parameter: Tensor) -> str | None:
    """NorMuonH rate group for a trainable 2D matrix, or None if NAdam owns it."""
    if (
        not parameter.requires_grad
        or parameter.ndim != 2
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
    if name in _GAIN_EXACT_NAMES or name.endswith(_GAIN_SUFFIXES):
        return "nadam_gain"
    return "nadam"


def is_hyperball_group(rate_name: str) -> bool:
    return rate_name.startswith("normuonh")


def _orthogonalize(direction: Tensor, steps: int = 5) -> Tensor:
    """Quintic Newton-Schulz orthogonalization on the smaller matrix side."""
    a, b, c = NS_COEFFS
    transposed = direction.shape[-2] > direction.shape[-1]
    x = direction.mT if transposed else direction
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if transposed else x


def _spectral_norm(
    matrix: Tensor,
    vector: Tensor,
    eps: float,
    steps: int = SPECTRAL_POWER_STEPS,
) -> tuple[Tensor, Tensor]:
    """Estimate spectral norm of a 2D matrix via 3 power iterations with energy-row restart."""
    row = matrix.square().sum(dim=-1).argmax()
    restart = matrix[row]
    restart = restart / restart.norm().clamp_min(eps)

    warm_image = matrix @ vector
    restart_image = matrix @ restart
    use_warm = warm_image.square().sum() > restart_image.square().sum()
    image = torch.where(use_warm, warm_image, restart_image)
    cur_vec = vector
    for iteration in range(steps):
        if iteration:
            image = matrix @ cur_vec
        left = image / image.norm().clamp_min(eps)
        cur_vec = matrix.mT @ left
        cur_vec = cur_vec / cur_vec.norm().clamp_min(eps)
    image = matrix @ cur_vec
    return image.norm(), cur_vec


def _spectral_tangent_step(
    parameter: Tensor,
    update: Tensor,
    radius: Tensor,
    vector: Tensor,
    lr: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Normalize tangent trial step, scale by spectral norm and aspect ratio, retract to sphere."""
    update = update / update.norm().clamp_min(eps)
    weight_sq = parameter.square().sum()
    radial = (parameter * update).sum() / weight_sq.clamp_min(eps)
    tangent = update - radial * parameter
    tangent_norm = tangent.norm()
    moving = tangent_norm > (32.0 * torch.finfo(parameter.dtype).eps)
    if not bool(moving) or lr == 0.0:
        return parameter, vector
    tangent = tangent / tangent_norm.clamp_min(eps)
    sigma, vector = _spectral_norm(tangent, vector, eps)
    factor = math.sqrt(parameter.shape[-2] / parameter.shape[-1])
    trial = parameter - (lr * factor) * tangent / sigma.clamp_min(eps)
    projected = radius * trial / trial.norm().clamp_min(eps)
    return projected, vector


def _spectral_free_step(
    parameter: Tensor,
    update: Tensor,
    vector: Tensor,
    lr: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Take full spectrally scaled step including radial component (no sphere retraction)."""
    if lr == 0.0:
        return parameter, vector
    update_norm = update.norm()
    if not bool(update_norm > (32.0 * torch.finfo(parameter.dtype).eps)):
        return parameter, vector
    update = update / update_norm.clamp_min(eps)
    sigma, vector = _spectral_norm(update, vector, eps)
    factor = math.sqrt(parameter.shape[-2] / parameter.shape[-1])
    trial = parameter - (lr * factor) * update / sigma.clamp_min(eps)
    return trial, vector


class NorMuonH(torch.optim.Optimizer):
    """Spectrally scaled NorMuon with Hyperball sphere retraction or free norm."""

    def __init__(
        self,
        params,
        lr: float = DEFAULT_LR * NORMUONH_LR_RATIO,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = 5,
        hyperball: bool = True,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "beta2": beta2,
            "eps": eps,
            "ns_steps": ns_steps,
            "hyperball": hyperball,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr: float = group["lr"]
            mu: float = group["momentum"]
            beta2: float = group["beta2"]
            eps: float = group["eps"]
            ns_steps: int = group["ns_steps"]
            hyperball: bool = group["hyperball"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().float()
                state = self.state[p]
                if not state:
                    master = p.detach().float().clone()
                    rows, cols = master.shape
                    v_shape = (rows, 1) if rows >= cols else (1, cols)
                    vec = torch.zeros(cols, dtype=torch.float32, device=p.device)
                    vec[0] = 1.0
                    state["master"] = master
                    state["momentum"] = torch.zeros_like(master)
                    state["second_moment"] = torch.zeros(
                        v_shape, dtype=torch.float32, device=p.device
                    )
                    state["radius"] = master.norm()
                    state["spectral_vector"] = vec

                master = state["master"]
                mom = state["momentum"]
                sec = state["second_moment"]
                radius = state["radius"]
                vec = state["spectral_vector"]

                updated_mom = torch.lerp(mom, grad, 1.0 - mu)
                direction = torch.lerp(grad, updated_mom, mu)
                update = _orthogonalize(direction, steps=ns_steps)

                reduce_dim = -1 if update.shape[-2] >= update.shape[-1] else -2
                updated_sec = torch.lerp(
                    sec, update.square().mean(dim=reduce_dim, keepdim=True), 1.0 - beta2
                )
                adapted = update / (updated_sec.sqrt() + eps)

                if hyperball:
                    new_master, new_vec = _spectral_tangent_step(
                        master, adapted, radius, vec, lr, eps
                    )
                else:
                    new_master, new_vec = _spectral_free_step(
                        master, adapted, vec, lr, eps
                    )

                mom.copy_(updated_mom)
                sec.copy_(updated_sec)
                vec.copy_(new_vec)
                master.copy_(new_master)
                p.copy_(new_master.to(p.dtype))
        return loss


class NAdam(torch.optim.Optimizer):
    """Constant-momentum Nesterov Adam matching pretrain-experiment (no warming ramp)."""

    def __init__(
        self,
        params,
        lr: float = DEFAULT_LR,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        defaults = {"lr": lr, "momentum": momentum, "beta2": beta2, "eps": eps}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr: float = group["lr"]
            mu: float = group["momentum"]
            beta2: float = group["beta2"]
            eps: float = group["eps"]

            buckets = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                step = state["step"] + 1
                buckets[(p.device, p.dtype, step)].append(p)

            for (_, _, step), params in buckets.items():
                states = [self.state[p] for p in params]
                grads = [p.grad.detach().float() for p in params]
                exp_avgs = [s["exp_avg"] for s in states]
                exp_avg_sqs = [s["exp_avg_sq"] for s in states]

                torch._foreach_lerp_(exp_avgs, grads, 1.0 - mu)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1.0 - beta2)

                denom = torch._foreach_div(exp_avg_sqs, 1.0 - beta2**step)
                torch._foreach_sqrt_(denom)
                torch._foreach_add_(denom, eps)

                if lr != 0.0:
                    g_coeff = -lr * (1.0 - mu) / (1.0 - mu**step)
                    m_coeff = -lr * mu / (1.0 - mu ** (step + 1))
                    for p, g, m, d in zip(params, grads, exp_avgs, denom):
                        delta = (g_coeff * g + m_coeff * m) / d
                        p.add_(delta.to(p.dtype))

                for s in states:
                    s["step"] = step
        return loss


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup -> Stable -> Cooldown (1 - sqrt(u)) schedule over 1..total_steps."""

    total_steps: int
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.25

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not 0.0 <= self.warmup_frac <= 1.0:
            raise ValueError(f"warmup_frac must be in [0, 1], got {self.warmup_frac}")
        if not 0.0 <= self.cooldown_frac <= 1.0:
            raise ValueError(f"cooldown_frac must be in [0, 1], got {self.cooldown_frac}")
        if self.warmup_steps + self.cooldown_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + cooldown_steps ({self.cooldown_steps}) "
                f"exceeds total_steps ({self.total_steps})"
            )

    @property
    def warmup_steps(self) -> int:
        return int(round(self.warmup_frac * self.total_steps))

    @property
    def cooldown_steps(self) -> int:
        return int(round(self.cooldown_frac * self.total_steps))

    @property
    def stable_end(self) -> int:
        return self.total_steps - self.cooldown_steps

    def multiplier(self, step: int) -> float:
        """Pure function of 1-indexed global step in 1..total_steps."""
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        w = self.warmup_steps
        if w > 0 and step <= w:
            return step / w
        if step <= self.stable_end:
            return 1.0
        u = (step - self.stable_end) / self.cooldown_steps
        return 1.0 - math.sqrt(u)

    def phase(self, step: int) -> str:
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return "warmup"
        if step <= self.stable_end:
            return "stable"
        return "cooldown"


OPTIMIZER_GROUPS = (
    ("normuonh", FREE_CONTROL_GROUP),
    ("nadam", "nadam_gain"),
)


def split_parameters(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    groups = {name: [] for names in OPTIMIZER_GROUPS for name in names}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate_name = matrix_rate_name(name, parameter) or nadam_rate_name(name)
        groups[rate_name].append(parameter)
    return groups


def build_optimizers(
    model: torch.nn.Module,
    *,
    lr: float = DEFAULT_LR,
) -> list[torch.optim.Optimizer]:
    """Build the NorMuonH + NAdam stack with stable rates keyed to one base lr."""
    parameters = split_parameters(model)
    budget = lr * NORMUONH_LR_RATIO
    rates = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        "nadam": lr,
        "nadam_gain": budget,
    }

    def make_group(name: str, **extra) -> dict:
        return {
            "params": parameters[name],
            "lr": rates[name],
            "rate_name": name,
            "stable_lr": rates[name],
            **extra,
        }

    normuonh = NorMuonH(
        [make_group(name, hyperball=is_hyperball_group(name)) for name in OPTIMIZER_GROUPS[0]],
        lr=budget,
    )
    nadam = NAdam([make_group(name) for name in OPTIMIZER_GROUPS[1]], lr=lr)
    return [normuonh, nadam]


def apply_schedule(
    optimizers: list[torch.optim.Optimizer],
    schedule: WSDSchedule,
    step: int,
) -> dict[str, float]:
    """Set every parameter group's lr from the shared WSD multiplier at 1-indexed step."""
    mult = schedule.multiplier(step)
    rates: dict[str, float] = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            rate = group["stable_lr"] * mult
            group["lr"] = rate
            rates[group["rate_name"]] = rate
    return rates
