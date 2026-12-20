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
FREE_EXPANSION_GROUP = "normuon_expansion"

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
    ".attn.output_norm",
    ".attn.output_gate_up.bias",
    ".attn.A_log",
    ".attn.dt_bias",
    ".attn.q_conv.weight",
    ".attn.k_conv.weight",
    ".attn.v_conv.weight",
)


def is_control_matrix(name: str) -> bool:
    """Free-norm 2D matrices whose scale sets sigmoid/softplus temperature or RNN gain."""
    return (
        name.endswith((".attn.gate_proj.weight", ".attn.a_proj.weight", ".attn.b_proj.weight"))
        or name == "rnn.weight_hh_l0"
    )


def is_expansion_matrix(name: str) -> bool:
    """Free-norm 2D output-gate expansion matrix in GatedDeltaNet."""
    return name.endswith(".attn.output_gate_up.weight")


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
    if is_expansion_matrix(name):
        return FREE_EXPANSION_GROUP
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


def _spectral_norm_batched(
    matrix: Tensor,
    vector: Tensor,
    eps: float,
    steps: int = SPECTRAL_POWER_STEPS,
) -> tuple[Tensor, Tensor]:
    """Estimate spectral norms of batched 2D matrices [N, R, C] via power iteration."""
    row = matrix.square().sum(dim=-1).argmax(dim=-1)
    idx = row[:, None, None].expand(-1, 1, matrix.shape[-1])
    restart = matrix.gather(1, idx).squeeze(1)
    restart = restart / restart.norm(dim=-1, keepdim=True).clamp_min(eps)

    warm_image = torch.bmm(matrix, vector.unsqueeze(-1)).squeeze(-1)
    restart_image = torch.bmm(matrix, restart.unsqueeze(-1)).squeeze(-1)
    use_warm = warm_image.square().sum(dim=-1, keepdim=True) > restart_image.square().sum(
        dim=-1, keepdim=True
    )
    image = torch.where(use_warm, warm_image, restart_image)
    cur_vec = vector
    m_t = matrix.mT
    for iteration in range(steps):
        if iteration:
            image = torch.bmm(matrix, cur_vec.unsqueeze(-1)).squeeze(-1)
        left = image / image.norm(dim=-1, keepdim=True).clamp_min(eps)
        cur_vec = torch.bmm(m_t, left.unsqueeze(-1)).squeeze(-1)
        cur_vec = cur_vec / cur_vec.norm(dim=-1, keepdim=True).clamp_min(eps)
    image = torch.bmm(matrix, cur_vec.unsqueeze(-1)).squeeze(-1)
    return image.norm(dim=-1, keepdim=True).unsqueeze(-1), cur_vec


def _batched_normuonh_step(
    master: Tensor,
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    radius: Tensor,
    vec: Tensor,
    step_scale: Tensor,
    mu: float,
    beta2: float,
    eps: float,
    ns_steps: int,
    hyperball: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Branchless, sync-free batched NorMuonH update for [N, R, C] matrices."""
    updated_mom = torch.lerp(mom, grad, 1.0 - mu)
    direction = torch.lerp(grad, updated_mom, mu)
    update = _orthogonalize(direction, steps=ns_steps)

    reduce_dim = -1 if update.shape[-2] >= update.shape[-1] else -2
    updated_sec = torch.lerp(
        sec, update.square().mean(dim=reduce_dim, keepdim=True), 1.0 - beta2
    )
    adapted = update / (updated_sec.sqrt() + eps)

    tiny = 32.0 * torch.finfo(master.dtype).eps
    if hyperball:
        u = adapted / adapted.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
        weight_sq = master.square().sum(dim=(-2, -1), keepdim=True)
        radial = (master * u).sum(dim=(-2, -1), keepdim=True) / weight_sq.clamp_min(eps)
        tangent = u - radial * master
        t_norm = tangent.norm(dim=(-2, -1), keepdim=True)
        moving = t_norm > tiny
        t_unit = tangent / t_norm.clamp_min(eps)
        sigma, cand_vec = _spectral_norm_batched(t_unit, vec, eps)
        trial = master - step_scale * t_unit / sigma.clamp_min(eps)
        projected = radius * trial / trial.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
        new_master = torch.where(moving, projected, master)
        new_vec = torch.where(moving.squeeze(-1), cand_vec, vec)
    else:
        u_norm = adapted.norm(dim=(-2, -1), keepdim=True)
        moving = u_norm > tiny
        u_unit = adapted / u_norm.clamp_min(eps)
        sigma, cand_vec = _spectral_norm_batched(u_unit, vec, eps)
        trial = master - step_scale * u_unit / sigma.clamp_min(eps)
        new_master = torch.where(moving, trial, master)
        new_vec = torch.where(moving.squeeze(-1), cand_vec, vec)
    return new_master, updated_mom, updated_sec, new_vec


def _batched_normuonh_moments_only(
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    mu: float,
    beta2: float,
    ns_steps: int,
) -> tuple[Tensor, Tensor]:
    """Update momentum and second moment when lr == 0 (preserves weights byte-for-byte)."""
    updated_mom = torch.lerp(mom, grad, 1.0 - mu)
    direction = torch.lerp(grad, updated_mom, mu)
    update = _orthogonalize(direction, steps=ns_steps)
    reduce_dim = -1 if update.shape[-2] >= update.shape[-1] else -2
    updated_sec = torch.lerp(
        sec, update.square().mean(dim=reduce_dim, keepdim=True), 1.0 - beta2
    )
    return updated_mom, updated_sec


@dataclass
class _ShapeBucket:
    params: list[Tensor]
    master: Tensor
    momentum: Tensor
    second_moment: Tensor
    radius: Tensor
    spectral_vector: Tensor
    step_scale: Tensor
    aspect_factor: float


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
        compile: bool = False,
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
        self._bucket_cache: dict[tuple[int, tuple[int, ...]], _ShapeBucket] = {}
        self._step_fn = torch.compile(_batched_normuonh_step) if compile else _batched_normuonh_step

    def _get_or_build_bucket(self, group_idx: int, params: list[Tensor]) -> _ShapeBucket:
        key = (group_idx, tuple(id(p) for p in params))
        bucket = self._bucket_cache.get(key)
        if bucket is not None:
            # Verify state_dict wasn't externally reloaded with new tensors.
            first_state = self.state.get(params[0])
            if (
                first_state
                and first_state["master"].data_ptr() == bucket.master.data_ptr()
                and first_state["master"].device == params[0].device
            ):
                return bucket

        n = len(params)
        rows, cols = params[0].shape
        dev = params[0].device
        v_shape = (n, rows, 1) if rows >= cols else (n, 1, cols)

        master = torch.empty((n, rows, cols), dtype=torch.float32, device=dev)
        mom = torch.zeros((n, rows, cols), dtype=torch.float32, device=dev)
        sec = torch.zeros(v_shape, dtype=torch.float32, device=dev)
        radius = torch.empty((n, 1, 1), dtype=torch.float32, device=dev)
        vec = torch.zeros((n, cols), dtype=torch.float32, device=dev)
        vec[:, 0] = 1.0

        for i, p in enumerate(params):
            st = self.state[p]
            if st:
                master[i].copy_(st["master"].to(dev, dtype=torch.float32))
                mom[i].copy_(st["momentum"].to(dev, dtype=torch.float32))
                sec[i].copy_(st["second_moment"].to(dev, dtype=torch.float32))
                radius[i].copy_(st["radius"].to(dev, dtype=torch.float32).reshape(1, 1))
                vec[i].copy_(st["spectral_vector"].to(dev, dtype=torch.float32))
            else:
                master[i].copy_(p.detach().float())
                radius[i].fill_(master[i].norm())

            # Store zero-copy views back into self.state[p] for state_dict compatibility.
            st["master"] = master[i]
            st["momentum"] = mom[i]
            st["second_moment"] = sec[i]
            st["radius"] = radius[i].squeeze()
            st["spectral_vector"] = vec[i]

        bucket = _ShapeBucket(
            params=params,
            master=master,
            momentum=mom,
            second_moment=sec,
            radius=radius,
            spectral_vector=vec,
            step_scale=torch.zeros((), dtype=torch.float32, device=dev),
            aspect_factor=math.sqrt(rows / cols),
        )
        self._bucket_cache[key] = bucket
        return bucket

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group_idx, group in enumerate(self.param_groups):
            lr: float = group["lr"]
            mu: float = group["momentum"]
            beta2: float = group["beta2"]
            eps: float = group["eps"]
            ns_steps: int = group["ns_steps"]
            hyperball: bool = group["hyperball"]

            by_shape: dict[tuple[torch.device, torch.dtype, torch.Size], list[Tensor]] = (
                defaultdict(list)
            )
            for p in group["params"]:
                if p.grad is not None:
                    by_shape[(p.device, p.dtype, p.shape)].append(p)

            for (_, dtype, _), params in by_shape.items():
                bucket = self._get_or_build_bucket(group_idx, params)
                grad = torch.stack([p.grad.detach().float() for p in params])

                if lr == 0.0:
                    updated_mom, updated_sec = _batched_normuonh_moments_only(
                        grad, bucket.momentum, bucket.second_moment, mu, beta2, ns_steps
                    )
                    bucket.momentum.copy_(updated_mom)
                    bucket.second_moment.copy_(updated_sec)
                    continue

                bucket.step_scale.fill_(lr * bucket.aspect_factor)
                new_master, updated_mom, updated_sec, new_vec = self._step_fn(
                    bucket.master,
                    grad,
                    bucket.momentum,
                    bucket.second_moment,
                    bucket.radius,
                    bucket.spectral_vector,
                    bucket.step_scale,
                    mu,
                    beta2,
                    eps,
                    ns_steps,
                    hyperball,
                )
                bucket.momentum.copy_(updated_mom)
                bucket.second_moment.copy_(updated_sec)
                bucket.spectral_vector.copy_(new_vec)
                bucket.master.copy_(new_master)

                src = new_master if dtype == torch.float32 else new_master.to(dtype)
                torch._foreach_copy_(params, list(src.unbind(0)))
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
                    if params[0].dtype == torch.float32:
                        torch._foreach_addcdiv_(params, grads, denom, value=g_coeff)
                        torch._foreach_addcdiv_(params, exp_avgs, denom, value=m_coeff)
                    else:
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
    ("normuonh", FREE_CONTROL_GROUP, FREE_EXPANSION_GROUP),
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
    compile: bool = False,
) -> list[torch.optim.Optimizer]:
    """Build the NorMuonH + NAdam stack with stable rates keyed to one base lr."""
    parameters = split_parameters(model)
    budget = lr * NORMUONH_LR_RATIO
    expansion_params = parameters[FREE_EXPANSION_GROUP]
    head_dim = (
        expansion_params[0].shape[1]
        if expansion_params
        else getattr(getattr(model, "cfg", None), "head_dim", 1)
    )
    expansion_lr_scale = BASE_NORMAL_INIT_STD * math.sqrt(head_dim)
    rates = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        FREE_EXPANSION_GROUP: budget * expansion_lr_scale,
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
        compile=compile,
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
