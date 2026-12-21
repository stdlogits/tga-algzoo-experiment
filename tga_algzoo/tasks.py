"""Task definitions and deterministic data samplers.

The AlgZoo tasks mirror ARC's alignment-research-center/alg-zoo verbatim so organisms trained
here are directly comparable to AlgZoo models. The tasks after them are classic small sequence
algorithms (histograms, sorting, balanced brackets, induction), several answered at every token
rather than at the last one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

InputType = Literal["continuous", "discrete"]
TaskType = Literal["dist", "scalar"]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    fn: Callable[[torch.Tensor], torch.Tensor]
    input_type: InputType
    task_type: TaskType
    readout: Literal["last", "all"] = "last"   # answer at the last token, or at every token
    vocab: int | None = None                   # discrete input values (None: the sequence length)
    classes: Callable[[int, int], int] | None = None  # output classes from (n, vocab); None: n positions

    def n_classes(self, n: int, vocab: int | None) -> int:
        if self.task_type == "scalar":
            return 1
        return n if self.classes is None else self.classes(n, vocab if vocab is not None else n)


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


# --------------------------------------------------------------------------- beyond AlgZoo
def task_hist(x: torch.Tensor) -> torch.Tensor:
    """At every token: how many tokens share its value (itself included)."""
    return (x[:, :, None] == x[:, None, :]).sum(-1)


def task_count_prev(x: torch.Tensor) -> torch.Tensor:
    """At every token: how many earlier tokens share its value."""
    n = x.shape[1]
    earlier = torch.ones(n, n, dtype=torch.bool, device=x.device).tril(-1)
    return ((x[:, :, None] == x[:, None, :]) & earlier).sum(-1)


def task_sort(x: torch.Tensor) -> torch.Tensor:
    """At token j: the j-th smallest value."""
    return x.sort(-1).values


def task_reverse(x: torch.Tensor) -> torch.Tensor:
    return x.flip(-1)


def task_mode(x: torch.Tensor, vocab: int | None = None) -> torch.Tensor:
    """The most frequent value (the smallest of those tied)."""
    V = int(x.max()) + 1 if vocab is None else vocab
    counts = torch.nn.functional.one_hot(x, max(V, 1)).sum(1)
    return counts.argmax(-1)


def task_dyck(x: torch.Tensor) -> torch.Tensor:
    """Brackets (0 opens, 1 closes). At every token: 0 if the prefix has closed more than it
    opened at some point, 1 if it is still open, 2 if it is balanced."""
    depth = (1 - 2 * x).cumsum(-1)
    broken = depth.cummin(-1).values < 0
    return torch.where(broken, 0, torch.where(depth == 0, 2, 1))


def task_induction(x: torch.Tensor, vocab: int | None = None) -> torch.Tensor:
    """At every token: the token that followed the latest earlier occurrence of its value, or
    `vocab` (none) if it has not occurred before."""
    _B, n = x.shape
    V = int(x.max()) + 1 if vocab is None else vocab
    out = torch.full_like(x, V)
    for i in range(1, n):
        match = x[:, :i] == x[:, i : i + 1]
        idx = torch.arange(i, device=x.device)
        last = torch.where(match, idx, torch.full_like(idx, -1)).amax(-1)
        nxt = x.gather(1, (last + 1).clamp(max=n - 1)[:, None])[:, 0]
        out[:, i] = torch.where(last >= 0, nxt, torch.full_like(nxt, V))
    return out


def task_argsort(x: torch.Tensor) -> torch.Tensor:
    """At token j: the position of the j-th smallest value."""
    return x.argsort(-1)


TASK_REGISTRY: dict[str, TaskSpec] = {
    "2nd_argmax": TaskSpec("2nd_argmax", task_2nd_argmax, "continuous", "dist"),
    "argmax": TaskSpec("argmax", task_argmax, "continuous", "dist"),
    "argmedian": TaskSpec("argmedian", task_argmedian, "continuous", "dist"),
    "median": TaskSpec("median", task_median, "continuous", "scalar"),
    "argoutlier": TaskSpec("argoutlier", task_argoutlier, "continuous", "dist"),
    "longest_cycle": TaskSpec("longest_cycle", task_longest_cycle, "discrete", "dist"),
    "hist": TaskSpec("hist", task_hist, "discrete", "dist", "all", 4, lambda n, V: n + 1),
    "count_prev": TaskSpec("count_prev", task_count_prev, "discrete", "dist", "all", 4, lambda n, V: n),
    "sort": TaskSpec("sort", task_sort, "discrete", "dist", "all", 6, lambda n, V: V),
    "reverse": TaskSpec("reverse", task_reverse, "discrete", "dist", "all", 6, lambda n, V: V),
    "mode": TaskSpec("mode", task_mode, "discrete", "dist", "last", 4, lambda n, V: V),
    "dyck": TaskSpec("dyck", task_dyck, "discrete", "dist", "all", 2, lambda n, V: 3),
    "induction": TaskSpec("induction", task_induction, "discrete", "dist", "all", 4, lambda n, V: V + 1),
    "argsort": TaskSpec("argsort", task_argsort, "continuous", "dist", "all"),
}


def task_targets(spec: TaskSpec, x: torch.Tensor, vocab: int | None) -> torch.Tensor:
    """The task's answers; tasks whose answer names a value get the vocabulary size."""
    if spec.fn in (task_mode, task_induction):
        return spec.fn(x, vocab)
    return spec.fn(x)


def input_vocab(task_name: str, seq_len: int, input_range: int | None = None) -> int:
    spec = get_task(task_name)
    if input_range is not None:
        return input_range
    return spec.vocab if spec.vocab is not None else seq_len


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
    high = input_vocab(task_name, seq_len, input_range)
    if spec.input_type == "continuous":
        x = torch.randn((batch_size, seq_len), dtype=torch.float32, generator=generator)
    else:
        x = torch.randint(
            low=0,
            high=high,
            size=(batch_size, seq_len),
            dtype=torch.long,
            generator=generator,
        )
    targets = task_targets(spec, x, high)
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
    high = input_vocab(task_name, seq_len, input_range)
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
    high = input_vocab(task_name, seq_len, input_range)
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
    targets = task_targets(spec, x, high)
    dev = torch.device(device)
    if dev.type == "cuda":
        return (
            x.pin_memory().to(dev, non_blocking=True),
            targets.pin_memory().to(dev, non_blocking=True),
        )
    if dev.type == "cpu":
        return x, targets
    return x.to(dev), targets.to(dev)
