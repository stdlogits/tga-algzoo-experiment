"""AlgZoo task definitions and deterministic data samplers.

Task functions mirror ARC's alignment-research-center/alg-zoo verbatim so
organisms trained here are directly comparable to AlgZoo models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch

InputType = Literal["continuous", "discrete"]
TaskType = Literal["dist", "scalar"]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    fn: Callable[[torch.Tensor], torch.Tensor]
    input_type: InputType
    task_type: TaskType


def task_2nd_argmax(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(-1)[..., -2]


def task_argmax(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(-1)[..., -1]


def task_argmedian(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(-1)[..., x.shape[-1] // 2]


def task_median(x: torch.Tensor) -> torch.Tensor:
    middle = x.sort(-1).values[..., (x.shape[-1] - 1) // 2 : (x.shape[-1] + 2) // 2]
    if x.shape[-1] % 2 == 0:
        if not middle.is_floating_point():
            middle = middle.float()
        return middle.mean(-1)
    return middle.squeeze(-1)


def task_argoutlier(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(-1)[..., None]).abs().argsort(-1)[..., -1]


def task_longest_cycle(x: torch.Tensor) -> torch.Tensor:
    # Longest cycle length is at least 1; subtract 1 so targets lie in range(n).
    n = x.shape[1]
    start_pos = torch.arange(n, device=x.device)[None].expand(*x.shape)
    pos = start_pos
    paths = []
    for _ in range(n):
        pos = x.gather(1, pos)
        paths.append(pos)
    paths_t = torch.stack(paths, dim=-1)
    return (paths_t == start_pos[..., None]).to(torch.long).argmax(-1).amax(-1)


TASK_REGISTRY: dict[str, TaskSpec] = {
    "2nd_argmax": TaskSpec("2nd_argmax", task_2nd_argmax, "continuous", "dist"),
    "argmax": TaskSpec("argmax", task_argmax, "continuous", "dist"),
    "argmedian": TaskSpec("argmedian", task_argmedian, "continuous", "dist"),
    "median": TaskSpec("median", task_median, "continuous", "scalar"),
    "argoutlier": TaskSpec("argoutlier", task_argoutlier, "continuous", "dist"),
    "longest_cycle": TaskSpec("longest_cycle", task_longest_cycle, "discrete", "dist"),
}


def get_task(name: str) -> TaskSpec:
    if name not in TASK_REGISTRY:
        valid = ", ".join(sorted(TASK_REGISTRY))
        raise ValueError(f"Unknown task {name!r}; expected one of: {valid}")
    return TASK_REGISTRY[name]


def seed_step_generator(gen: torch.Generator, data_seed: int, step: int) -> torch.Generator:
    """Reseed an existing CPU generator deterministically for (data_seed, step)."""
    # Mix seed and step with splitmix-style constant so nearby seeds do not collide.
    mixed = (data_seed * 0x9E3779B97F4A7C15 + (step + 1) * 0xBF58476D1CE4E5B9) & ((1 << 63) - 1)
    gen.manual_seed(mixed)
    return gen


def step_generator(data_seed: int, step: int) -> torch.Generator:
    """Create a deterministic CPU generator keyed by (data_seed, step)."""
    return seed_step_generator(torch.Generator(device="cpu"), data_seed, step)


def sample_batch(
    task_name: str,
    seq_len: int,
    batch_size: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    input_range: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample inputs on CPU (for cross-device determinism) and compute targets."""
    spec = get_task(task_name)
    if spec.input_type == "continuous":
        x = torch.randn((batch_size, seq_len), dtype=torch.float32, generator=generator)
    else:
        high = seq_len if input_range is None else input_range
        x = torch.randint(
            low=0,
            high=high,
            size=(batch_size, seq_len),
            dtype=torch.long,
            generator=generator,
        )
    targets = spec.fn(x)
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cpu":
        return x, targets
    if dev.type == "cuda":
        return (
            x.pin_memory().to(dev, non_blocking=True),
            targets.pin_memory().to(dev, non_blocking=True),
        )
    return x.to(dev), targets.to(dev)


def can_enumerate_discrete(
    task_name: str,
    seq_len: int,
    *,
    input_range: int | None = None,
    max_total: int = 100_000,
) -> bool:
    spec = get_task(task_name)
    if spec.input_type != "discrete":
        return False
    high = seq_len if input_range is None else input_range
    return (high**seq_len) <= max_total


def enumerate_discrete(
    task_name: str,
    seq_len: int,
    *,
    input_range: int | None = None,
    max_total: int = 100_000,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enumerate every possible discrete sequence when high**seq_len <= max_total."""
    spec = get_task(task_name)
    if spec.input_type != "discrete":
        raise ValueError(f"Task {task_name!r} is continuous and cannot be enumerated")
    high = seq_len if input_range is None else input_range
    total = high**seq_len
    if total > max_total:
        raise ValueError(
            f"Enumeration size {high}^{seq_len} = {total} exceeds max_total={max_total}"
        )
    idx = torch.arange(total, dtype=torch.long)
    cols = []
    for pos in range(seq_len - 1, -1, -1):
        cols.append((idx // (high**pos)) % high)
    x = torch.stack(cols, dim=-1)
    targets = spec.fn(x)
    dev = torch.device(device)
    if dev.type == "cuda":
        return (
            x.pin_memory().to(dev, non_blocking=True),
            targets.pin_memory().to(dev, non_blocking=True),
        )
    if dev.type == "cpu":
        return x, targets
    return x.to(dev), targets.to(dev)
