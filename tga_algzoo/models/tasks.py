"""Task definitions and deterministic data samplers.

The AlgZoo tasks mirror ARC's alignment-research-center/alg-zoo verbatim so organisms trained
here are directly comparable to AlgZoo models. The tasks after them are classic small sequence
algorithms (histograms, sorting, balanced brackets, induction), several answered at every token
rather than at the last one, and then the census tasks (`census.py`), each chosen to show how a
trained model computes one kind of thing that shrdlu has to be able to say.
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
    uses_vocab: bool = False                   # the answer depends on the vocabulary size
    sampler: Callable[[int, int, torch.Generator | None], torch.Tensor] | None = None  # inputs, when not uniform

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


# --------------------------------------------------------------------------- census
def task_position_of(x: torch.Tensor) -> torch.Tensor:
    """At token i: the first position holding the value i, or n (none) if no token does."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    match = x[:, None, :] == ar[None, :, None]                      # [B, i, j]: x_j == i
    return torch.where(match, ar, n).amin(-1)


def task_nearest_smaller(x: torch.Tensor) -> torch.Tensor:
    """At token i: the nearest earlier position j < i with x_j < x_i, or n (none)."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    ok = (x[:, None, :] < x[:, :, None]) & (ar[None, :] < ar[:, None])  # [B, i, j]
    return torch.where(ok, ar, -1).amax(-1).masked_fill_(~ok.any(-1), n)


def _hop(k: int) -> Callable[[torch.Tensor], torch.Tensor]:
    def task(x: torch.Tensor) -> torch.Tensor:
        p = torch.arange(x.shape[1], device=x.device).expand(*x.shape)
        for _ in range(k):
            p = x.gather(1, p)
        return p

    task.__doc__ = f"At token i: x applied {k} times to i (x as a function on positions)."
    return task


def task_modadd(x: torch.Tensor, vocab: int | None = None) -> torch.Tensor:
    """The sum of the tokens mod the vocabulary size (n = 2 is (a + b) mod p)."""
    V = int(x.max()) + 1 if vocab is None else vocab
    return x.sum(-1) % V


def task_prefix_count(x: torch.Tensor) -> torch.Tensor:
    """At token i: how many of x_0..x_i are 1."""
    return (x == 1).long().cumsum(-1)


def task_prefix_parity(x: torch.Tensor) -> torch.Tensor:
    """At token i: the parity of how many of x_0..x_i are 1."""
    return (x == 1).long().cumsum(-1) % 2


def task_majority(x: torch.Tensor) -> torch.Tensor:
    """1 if more than half the tokens are 1."""
    return ((x == 1).long().sum(-1) * 2 > x.shape[1]).long()


def task_count_distinct(x: torch.Tensor) -> torch.Tensor:
    """How many distinct values the sequence holds."""
    n = x.shape[1]
    earlier = torch.ones(n, n, dtype=torch.bool, device=x.device).tril(-1)
    seen = ((x[:, :, None] == x[:, None, :]) & earlier).any(-1)     # x_i occurred before i
    return (~seen).long().sum(-1)


def task_flip_flop(x: torch.Tensor) -> torch.Tensor:
    """Tokens 0 and 1 write that bit; larger tokens are ignored. At token i: the bit last written
    at or before i, or 2 (none) if nothing has been written yet."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    write = x < 2
    last = torch.where(write, ar, -1).cummax(-1).values
    bit = x.gather(1, last.clamp(min=0))
    return torch.where(last >= 0, bit, 2)


def task_since_zero(x: torch.Tensor) -> torch.Tensor:
    """At token i: how many tokens since the latest 0 at or before i (0 at a 0), or i + 1 if none."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    last = torch.where(x == 0, ar, -1).cummax(-1).values
    return ar - last


def task_dyck2(x: torch.Tensor) -> torch.Tensor:
    """Two bracket types: 0 "(", 1 ")", 2 "[", 3 "]". At every token: 0 if the prefix has closed a
    bracket that wasn't open or doesn't match, 1 if it is still open, 2 if it is balanced."""
    B, n = x.shape
    stack = torch.zeros(B, n + 1, dtype=torch.long, device=x.device)
    depth = torch.zeros(B, dtype=torch.long, device=x.device)
    broken = torch.zeros(B, dtype=torch.bool, device=x.device)
    rows = torch.arange(B, device=x.device)
    out = torch.empty_like(x)
    for t in range(n):
        tok = x[:, t]
        opens, kind = tok % 2 == 0, tok // 2
        top = stack[rows, (depth - 1).clamp(min=0)]
        bad = ~opens & ((depth == 0) | (top != kind))
        broken |= bad
        stack[rows, depth] = torch.where(opens, kind, stack[rows, depth])
        depth = torch.where(opens, depth + 1, torch.where(bad, depth, depth - 1))
        out[:, t] = torch.where(broken, 0, torch.where(depth == 0, 2, 1))
    return out


def sample_dyck2(batch: int, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Brackets that mostly balance, so the answer needs a stack: each step opens a random kind
    when nothing is open or with probability 1/2, and otherwise closes the innermost. Then half
    the sequences get one token replaced by a different one, so breaks come at every position and
    of both kinds (a close that doesn't match, a close with nothing open)."""
    rand = lambda *shape: torch.rand(shape, generator=generator)
    stack = torch.zeros(batch, n + 1, dtype=torch.long)
    depth = torch.zeros(batch, dtype=torch.long)
    rows = torch.arange(batch)
    x = torch.empty(batch, n, dtype=torch.long)
    for t in range(n):
        kind = (rand(batch) < 0.5).long()
        opens = (depth == 0) | (rand(batch) < 0.5)
        top = stack[rows, (depth - 1).clamp(min=0)]
        x[:, t] = torch.where(opens, 2 * kind, 2 * top + 1)
        stack[rows, depth] = torch.where(opens, kind, stack[rows, depth])
        depth = torch.where(opens, depth + 1, depth - 1)
    hit = rand(batch) < 0.5
    pos = torch.randint(0, n, (batch,), generator=generator)
    new = (x[rows, pos] + torch.randint(1, 4, (batch,), generator=generator)) % 4
    x[rows[hit], pos[hit]] = new[hit]
    return x


def task_rotate(x: torch.Tensor) -> torch.Tensor:
    """At token i: the token at position (i + x_0) mod n."""
    n = x.shape[1]
    idx = (torch.arange(n, device=x.device)[None] + x[:, :1]) % n
    return x.gather(1, idx)


def task_rank(x: torch.Tensor) -> torch.Tensor:
    """At token i: how many tokens hold a smaller value."""
    return (x[:, None, :] < x[:, :, None]).sum(-1)


def task_greater_before(x: torch.Tensor) -> torch.Tensor:
    """At token i: how many earlier tokens j < i hold a larger value."""
    n = x.shape[1]
    earlier = torch.ones(n, n, dtype=torch.bool, device=x.device).tril(-1)
    return ((x[:, None, :] > x[:, :, None]) & earlier).sum(-1)


def task_inversions(x: torch.Tensor) -> torch.Tensor:
    """How many pairs j < i have x_j > x_i."""
    return task_greater_before(x).sum(-1)


def task_prev_same(x: torch.Tensor) -> torch.Tensor:
    """At token i: the latest earlier position j < i with x_j = x_i, or n (none)."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    ok = (x[:, None, :] == x[:, :, None]) & (ar[None, :] < ar[:, None])  # [B, i, j]
    return torch.where(ok, ar, -1).amax(-1).masked_fill_(~ok.any(-1), n)


def task_kth_one(x: torch.Tensor) -> torch.Tensor:
    """At token i: the position of the (i+1)-th 1, or n if there are fewer."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    count = (x == 1).long().cumsum(-1)                              # ones at or before j
    hit = (x[:, None, :] == 1) & (count[:, None, :] == ar[None, :, None] + 1)   # [B, i, j]
    return torch.where(hit, ar, n).amin(-1)


WINDOW = 3


def task_window_argmax(x: torch.Tensor) -> torch.Tensor:
    """At token i: the position of the largest of the last WINDOW tokens, x_(i-2)..x_i."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    inside = (ar[None, :] <= ar[:, None]) & (ar[None, :] > ar[:, None] - WINDOW)   # [i, j]
    return x[:, None, :].masked_fill(~inside, float("-inf")).argmax(-1)


def task_kv_lookup(x: torch.Tensor, vocab: int | None = None) -> torch.Tensor:
    """Alternating (key, value) pairs followed by a final query key (odd length n >= 3).
    Keys are 0..K-1, values are K..2K-1 (K = vocab // 2). Output is the latest value ID (0..K-1)
    written for the query key."""
    V = int(x.max()) + 1 if vocab is None else vocab
    K = V // 2
    m = (x.shape[1] - 1) // 2
    keys = x[:, 0 : 2 * m : 2]
    vals = x[:, 1 : 2 * m : 2] - K
    q = x[:, -1:]
    ar = torch.arange(m, device=x.device)
    last = torch.where(keys == q, ar, -1).amax(-1)
    return vals.gather(1, last.clamp(min=0)[:, None])[:, 0].clamp(min=0, max=K - 1)


def _make_kv_overwrite_sampler(K: int) -> Callable[[int, int, torch.Generator | None], torch.Tensor]:
    def sample(batch: int, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        m = (n - 1) // 2
        keys = torch.randint(0, K, (batch, m), generator=generator)
        vals = torch.randint(0, K, (batch, m), generator=generator)
        rows = torch.arange(batch)
        if m >= 2:
            i = torch.randint(0, m - 1, (batch,), generator=generator)
            span = (m - 1 - i).clamp(min=1)
            j = i + 1 + (torch.rand(batch, generator=generator) * span).long()
            force = torch.rand(batch, generator=generator) < 0.75
            keys[rows, j] = torch.where(force, keys[rows, i], keys[rows, j])
            new_v = (vals[rows, i] + torch.randint(1, K, (batch,), generator=generator)) % K
            vals[rows, j] = torch.where(force, new_v, vals[rows, j])
            rand_idx = torch.randint(0, m, (batch,), generator=generator)
            q = torch.where(force, keys[rows, j], keys[rows, rand_idx])
        else:
            q = keys[:, 0]
        x = torch.empty((batch, n), dtype=torch.long)
        x[:, 0 : 2 * m : 2] = keys
        x[:, 1 : 2 * m : 2] = vals + K
        x[:, -1] = q
        return x

    return sample


def _make_kv_overflow_sampler(K: int) -> Callable[[int, int, torch.Generator | None], torch.Tensor]:
    def sample(batch: int, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        m = (n - 1) // 2
        chunks = []
        rem = m
        while rem > 0:
            take = min(rem, K)
            perm = torch.rand((batch, K), generator=generator).argsort(-1)[:, :take]
            chunks.append(perm)
            rem -= take
        keys = torch.cat(chunks, dim=1)
        vals = torch.randint(0, K, (batch, m), generator=generator)
        rows = torch.arange(batch)
        q = keys[rows, torch.randint(0, m, (batch,), generator=generator)]
        x = torch.empty((batch, n), dtype=torch.long)
        x[:, 0 : 2 * m : 2] = keys
        x[:, 1 : 2 * m : 2] = vals + K
        x[:, -1] = q
        return x

    return sample


_S3_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (2, 1, 0), (0, 2, 1))
_S3_TABLE = torch.tensor(
    [[_S3_PERMS.index(tuple(a[b[i]] for i in range(3))) for b in _S3_PERMS] for a in _S3_PERMS],
    dtype=torch.long,
)


def task_s3_compose(x: torch.Tensor) -> torch.Tensor:
    """Non-Abelian S_3 word problem: at token t, the running group product x_0 * x_1 * ... * x_t."""
    B, n = x.shape
    table = _S3_TABLE.to(x.device)
    state = torch.zeros(B, dtype=torch.long, device=x.device)
    out = torch.empty_like(x)
    for t in range(n):
        state = table[state, x[:, t]]
        out[:, t] = state
    return out


def task_bracket_match(x: torch.Tensor) -> torch.Tensor:
    """Labeled Dyck-2: tokens 0..3 are open brackets (_A, (_B, [_A, [_B (kind = tok // 2,
    payload = tok % 2); tokens 4, 5 are close brackets ) and ] (kind = tok - 4). At each valid
    close, output its matching open bracket's payload (0 or 1); otherwise 2 (open or broken)."""
    B, n = x.shape
    stack_kind = torch.zeros(B, n + 1, dtype=torch.long, device=x.device)
    stack_pay = torch.zeros(B, n + 1, dtype=torch.long, device=x.device)
    depth = torch.zeros(B, dtype=torch.long, device=x.device)
    broken = torch.zeros(B, dtype=torch.bool, device=x.device)
    rows = torch.arange(B, device=x.device)
    out = torch.full_like(x, 2)
    for t in range(n):
        tok = x[:, t]
        opens = tok < 4
        kind = torch.where(opens, tok // 2, tok - 4)
        pay = tok % 2
        top_idx = (depth - 1).clamp(min=0)
        top_kind = stack_kind[rows, top_idx]
        top_pay = stack_pay[rows, top_idx]
        ok_close = (~opens) & (~broken) & (depth > 0) & (top_kind == kind)
        bad_close = (~opens) & (~ok_close)
        broken |= bad_close
        stack_kind[rows, depth] = torch.where(opens & (~broken), kind, stack_kind[rows, depth])
        stack_pay[rows, depth] = torch.where(opens & (~broken), pay, stack_pay[rows, depth])
        depth = torch.where(opens & (~broken), depth + 1, torch.where(ok_close, depth - 1, depth))
        out[:, t] = torch.where(ok_close, top_pay, 2)
    return out


def sample_bracket_match(batch: int, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Balanced labeled Dyck-2 sequences (20% with a single random token flip for unmatched closes)."""
    stack_kind = torch.zeros(batch, n + 1, dtype=torch.long)
    depth = torch.zeros(batch, dtype=torch.long)
    rows = torch.arange(batch)
    x = torch.empty(batch, n, dtype=torch.long)
    for t in range(n):
        rem = n - t
        must_close = depth >= rem
        must_open = depth == 0
        opens = (~must_close) & (must_open | (torch.rand(batch, generator=generator) < 0.5))
        kind = torch.randint(0, 2, (batch,), generator=generator)
        pay = torch.randint(0, 2, (batch,), generator=generator)
        top_kind = stack_kind[rows, (depth - 1).clamp(min=0)]
        x[:, t] = torch.where(opens, 2 * kind + pay, 4 + top_kind)
        stack_kind[rows, depth] = torch.where(opens, kind, stack_kind[rows, depth])
        depth = torch.where(opens, depth + 1, (depth - 1).clamp(min=0))
    hit = torch.rand(batch, generator=generator) < 0.2
    pos = torch.randint(0, n, (batch,), generator=generator)
    new = (x[rows, pos] + torch.randint(1, 6, (batch,), generator=generator)) % 6
    x[rows[hit], pos[hit]] = new[hit]
    return x


def task_running_max(x: torch.Tensor) -> torch.Tensor:
    """At token t: the running maximum max(x_0..x_t)."""
    return x.cummax(dim=-1).values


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
    "mode": TaskSpec("mode", task_mode, "discrete", "dist", "last", 4, lambda n, V: V, uses_vocab=True),
    "dyck": TaskSpec("dyck", task_dyck, "discrete", "dist", "all", 2, lambda n, V: 3),
    "induction": TaskSpec("induction", task_induction, "discrete", "dist", "all", 4, lambda n, V: V + 1,
                          uses_vocab=True),
    "argsort": TaskSpec("argsort", task_argsort, "continuous", "dist", "all"),
    # census
    "position_of": TaskSpec("position_of", task_position_of, "discrete", "dist", "all", None, lambda n, V: n + 1),
    "nearest_smaller": TaskSpec("nearest_smaller", task_nearest_smaller, "continuous", "dist", "all", None,
                                lambda n, V: n + 1),
    **{f"hop{k}": TaskSpec(f"hop{k}", _hop(k), "discrete", "dist", "all") for k in range(2, 9)},
    "modadd": TaskSpec("modadd", task_modadd, "discrete", "dist", "last", 17, lambda n, V: V, uses_vocab=True),
    "prefix_count": TaskSpec("prefix_count", task_prefix_count, "discrete", "dist", "all", 2, lambda n, V: n + 1),
    "prefix_parity": TaskSpec("prefix_parity", task_prefix_parity, "discrete", "dist", "all", 2, lambda n, V: 2),
    "majority": TaskSpec("majority", task_majority, "discrete", "dist", "last", 2, lambda n, V: 2),
    "count_distinct": TaskSpec("count_distinct", task_count_distinct, "discrete", "dist", "last", 6,
                               lambda n, V: n + 1),
    "flip_flop": TaskSpec("flip_flop", task_flip_flop, "discrete", "dist", "all", 8, lambda n, V: 3),
    "since_zero": TaskSpec("since_zero", task_since_zero, "discrete", "dist", "all", 4, lambda n, V: n + 1),
    "dyck2": TaskSpec("dyck2", task_dyck2, "discrete", "dist", "all", 4, lambda n, V: 3, sampler=sample_dyck2),
    "rotate": TaskSpec("rotate", task_rotate, "discrete", "dist", "all", None, lambda n, V: V),
    "rank": TaskSpec("rank", task_rank, "continuous", "dist", "all"),
    "greater_before": TaskSpec("greater_before", task_greater_before, "continuous", "dist", "all"),
    "inversions": TaskSpec("inversions", task_inversions, "continuous", "dist", "last", None,
                           lambda n, V: n * (n - 1) // 2 + 1),
    "prev_same": TaskSpec("prev_same", task_prev_same, "discrete", "dist", "all", 4, lambda n, V: n + 1),
    "kth_one": TaskSpec("kth_one", task_kth_one, "discrete", "dist", "all", 2, lambda n, V: n + 1),
    "window_argmax": TaskSpec("window_argmax", task_window_argmax, "continuous", "dist", "all"),
    "kv_overwrite": TaskSpec("kv_overwrite", task_kv_lookup, "discrete", "dist", "last", 8, lambda n, V: V // 2,
                             uses_vocab=True, sampler=_make_kv_overwrite_sampler(4)),
    "kv_overflow": TaskSpec("kv_overflow", task_kv_lookup, "discrete", "dist", "last", 20, lambda n, V: V // 2,
                            uses_vocab=True, sampler=_make_kv_overflow_sampler(10)),
    "s3_compose": TaskSpec("s3_compose", task_s3_compose, "discrete", "dist", "all", 6, lambda n, V: 6),
    "bracket_match": TaskSpec("bracket_match", task_bracket_match, "discrete", "dist", "all", 6, lambda n, V: 3,
                              sampler=sample_bracket_match),
    "running_max": TaskSpec("running_max", task_running_max, "continuous", "scalar", "all"),
}


def task_targets(spec: TaskSpec, x: torch.Tensor, vocab: int | None) -> torch.Tensor:
    """The task's answers; tasks whose answer names a value get the vocabulary size."""
    return spec.fn(x, vocab) if spec.uses_vocab else spec.fn(x)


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


def sample_inputs(
    task_name: str,
    seq_len: int,
    batch_size: int,
    *,
    generator: torch.Generator | None = None,
    input_range: int | None = None,
) -> tuple[torch.Tensor, TaskSpec, int]:
    """Sample CPU inputs deterministically without computing targets yet."""
    spec = get_task(task_name)
    high = input_vocab(task_name, seq_len, input_range)
    if spec.sampler is not None:
        x = spec.sampler(batch_size, seq_len, generator)
    elif spec.input_type == "continuous":
        x = torch.randn((batch_size, seq_len), dtype=torch.float32, generator=generator)
    else:
        x = torch.randint(
            low=0,
            high=high,
            size=(batch_size, seq_len),
            dtype=torch.long,
            generator=generator,
        )
    return x, spec, high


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
    x, spec, high = sample_inputs(
        task_name, seq_len, batch_size, generator=generator, input_range=input_range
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
    if spec.input_type != "discrete" or spec.sampler is not None:   # enumeration would weigh inputs uniformly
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
