"""The census: small TGA models trained on tasks chosen to show how a trained model computes each
kind of thing shrdlu can say.

Each entry is a task at one length and vocabulary, with the shrdlu question it bears on; each is
trained at two widths (`s`: d 8, `l`: d 32, both with 2 heads) from 3 seeds.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import torch

from .models import ModelConfig
from .train import TrainConfig, train

WIDTHS = {"s": {"d_model": 8, "n_heads": 2, "mlp_dim": 16}, "l": {"d_model": 32, "n_heads": 2, "mlp_dim": 64}}
SEEDS = 3
TRAIN = {"steps": 10_000, "batch_size": 1024, "eval_every": 1000}


@dataclass(frozen=True)
class Entry:
    task: str
    n: int
    question: str
    vocab: int | None = None   # input range, when not the task's default
    layers: int = 2
    causal: bool = False       # TGA's causal mask: a query sees only keys at or before it
    arch: str = "btga"

    @property
    def name(self) -> str:
        v = "" if self.vocab is None else f"_v{self.vocab}"
        if self.arch == "btga":
            return f"census_{self.task}_n{self.n}{v}_L{self.layers}" + ("_c" if self.causal else "")
        return f"census_{self.arch}_{self.task}_n{self.n}{v}_L{self.layers}"

    def config(self, width: str) -> ModelConfig:
        if self.arch in ("hybrid", "bgdn"):
            return ModelConfig(task=self.task, seq_len=self.n, arch=self.arch, n_layers=self.layers,
                               input_range=self.vocab, causal=True, pos_embed=False, **WIDTHS[width])
        return ModelConfig(task=self.task, seq_len=self.n, arch=self.arch, n_layers=self.layers,
                           input_range=self.vocab, causal=self.causal, **WIDTHS[width])

    def run(self, width: str, seed: int) -> str:
        return f"{self.name}_{width}_s{seed}"


BATCHES: dict[int, list[Entry]] = {
    1: [
        # selection: which idioms pick a position, and does `the` see duplicates
        Entry("argmax", 8, "selection"),
        Entry("2nd_argmax", 8, "selection"),
        Entry("argmedian", 7, "selection"),
        Entry("argsort", 6, "selection"),
        Entry("sort", 6, "selection: counting sort when n = vocab"),
        Entry("sort", 6, "selection: counting sort when n > vocab", vocab=4),
        Entry("sort", 6, "selection: counting sort when n < vocab", vocab=9),
        Entry("position_of", 6, "`first` with duplicates and absences"),
        Entry("nearest_smaller", 6, "`last` under a condition mixing position and value"),
        # aggregation: counts, means, soft against hard
        Entry("hist", 6, "aggregation"),
        Entry("count_prev", 6, "aggregation under a causal condition"),
        Entry("mode", 6, "aggregation then selection"),
        Entry("majority", 7, "soft against hard: a threshold on a mean"),
        Entry("count_distinct", 6, "two-level aggregation"),
        Entry("prefix_count", 8, "aggregation under a causal condition"),
        Entry("median", 5, "soft against hard: a value, not a position"),
        # per-position functions
        Entry("prefix_parity", 8, "per-position functions: mod 2 of a count"),
        Entry("modadd", 2, "per-position functions: (a + b) mod 17"),
        Entry("argoutlier", 6, "per-position functions: abs"),
        # gathers and iteration
        Entry("reverse", 6, "gather by position arithmetic"),
        Entry("rotate", 6, "gather by an index mixing position and value"),
        Entry("induction", 6, "gather after a match"),
        Entry("hop2", 6, "`repeat`: one gather by value"),
        Entry("hop4", 6, "`repeat`: doubling in two layers"),
        Entry("hop4", 6, "`repeat`: doubling or one step per layer", layers=3),
        Entry("hop8", 8, "`repeat`: doubling in three layers", layers=3),
        Entry("longest_cycle", 5, "`repeat` over several streams"),
        # causal state
        Entry("dyck", 8, "causal state: a running sum"),
        Entry("dyck2", 8, "causal state: a stack"),
        Entry("flip_flop", 8, "causal state: the latest write"),
        Entry("since_zero", 8, "causal state: distance to the latest reset"),
    ],
    2: [
        # repeat: does k steps follow k's binary expansion?
        Entry("hop3", 8, "`repeat`: 3 = 2 + 1 in two layers"),
        Entry("hop5", 8, "`repeat`: 5 = 4 + 1 in three layers", layers=3),
        Entry("hop6", 8, "`repeat`: 6 = 4 + 2 in three layers", layers=3),
        Entry("hop7", 8, "`repeat`: 7 = 4 + 2 + 1 in three layers", layers=3),
        # last, first and argmax under a condition
        Entry("prev_same", 8, "`last` under an equality between query and key"),
        Entry("nearest_smaller", 6, "`last` under a comparison, given a third layer", layers=3),
        Entry("kth_one", 8, "`first` by a running count: the (i+1)-th 1"),
        Entry("window_argmax", 8, "`argmax` over a bounded range"),
        # comparisons
        Entry("rank", 6, "comparison: count the smaller tokens"),
        Entry("greater_before", 6, "comparison under a causal condition"),
        Entry("inversions", 6, "comparison over every pair, summed"),
        # a stack
        Entry("dyck2", 8, "causal state: a stack, given a third layer", layers=3),
        # the causal arm: the tasks that read a prefix, under TGA's causal mask
        Entry("prefix_count", 8, "causal arm: aggregation under j <= i", causal=True),
        Entry("prefix_parity", 8, "causal arm: mod 2 of a count", causal=True),
        Entry("count_prev", 6, "causal arm: aggregation under j < i", causal=True),
        Entry("flip_flop", 8, "causal arm: the latest write", causal=True),
        Entry("since_zero", 8, "causal arm: distance to the latest reset", causal=True),
        Entry("dyck", 8, "causal arm: a running sum", causal=True),
        Entry("dyck2", 8, "causal arm: a stack", causal=True),
        Entry("dyck2", 8, "causal arm: a stack, given a third layer", layers=3, causal=True),
        Entry("induction", 6, "causal arm: gather after a match", causal=True),
        Entry("nearest_smaller", 6, "causal arm: `last` under a comparison", causal=True),
        Entry("prev_same", 8, "causal arm: `last` under an equality", causal=True),
        Entry("greater_before", 6, "causal arm: comparison under j < i", causal=True),
    ],
    3: [
        # hybrid (bGDN + bTGA NoPE) arm: causal prefix/state tasks (1:1 with batch 2's causal arm)
        Entry("prefix_count", 8, "hybrid causal arm: aggregation under j <= i", arch="hybrid"),
        Entry("prefix_parity", 8, "hybrid causal arm: mod 2 of a count", arch="hybrid"),
        Entry("count_prev", 6, "hybrid causal arm: aggregation under j < i", arch="hybrid"),
        Entry("flip_flop", 8, "hybrid causal arm: the latest write", arch="hybrid"),
        Entry("since_zero", 8, "hybrid causal arm: distance to the latest reset", arch="hybrid"),
        Entry("dyck", 8, "hybrid causal arm: a running sum", arch="hybrid"),
        Entry("dyck2", 8, "hybrid causal arm: a stack", arch="hybrid"),
        Entry("dyck2", 8, "hybrid causal arm: a stack, given a third layer", layers=3, arch="hybrid"),
        Entry("induction", 6, "hybrid causal arm: gather after a match", arch="hybrid"),
        Entry("nearest_smaller", 6, "hybrid causal arm: `last` under a comparison", arch="hybrid"),
        Entry("prev_same", 8, "hybrid causal arm: `last` under an equality", arch="hybrid"),
        Entry("greater_before", 6, "hybrid causal arm: comparison under j < i", arch="hybrid"),
        # hybrid readout='last' tasks (causal-compatible at the last token)
        Entry("argmax", 8, "hybrid last-readout: selection", arch="hybrid"),
        Entry("2nd_argmax", 8, "hybrid last-readout: selection (AlgZoo RNN)", arch="hybrid"),
        Entry("argmedian", 7, "hybrid last-readout: selection (AlgZoo RNN)", arch="hybrid"),
        Entry("median", 5, "hybrid last-readout: soft against hard (AlgZoo RNN)", arch="hybrid"),
        Entry("mode", 6, "hybrid last-readout: aggregation then selection", arch="hybrid"),
        Entry("majority", 7, "hybrid last-readout: threshold on a mean", arch="hybrid"),
        Entry("count_distinct", 6, "hybrid last-readout: two-level aggregation", arch="hybrid"),
        Entry("modadd", 2, "hybrid last-readout: (a + b) mod 17", arch="hybrid"),
        Entry("argoutlier", 6, "hybrid last-readout: abs", arch="hybrid"),
        Entry("longest_cycle", 5, "hybrid last-readout: pointer chase", arch="hybrid"),
        Entry("inversions", 6, "hybrid last-readout: pair comparisons summed", arch="hybrid"),
    ],
}


def entries(batches=None) -> list[Entry]:
    return [e for b, es in sorted(BATCHES.items()) if batches is None or b in batches for e in es]


def find_entry(run: str) -> Entry:
    name = run.rsplit("_", 2)[0]    # a run is <entry>_<width>_s<seed>
    for e in entries():
        if e.name == name:
            return e
    raise KeyError(run)


# ------------------------------------------------------------------------------------- training
_DEVICE = "cpu"


def _init_worker(devices, threads: int) -> None:
    global _DEVICE
    _DEVICE = devices.get()
    torch.set_num_threads(threads)


def train_one(job: tuple[str, str, int, str]) -> str:
    """Train one (entry, width, seed); skipped if its checkpoint exists. Returns the run directory."""
    run, width, seed, runs_dir = job
    e = find_entry(run)
    run_dir = Path(runs_dir) / run
    if (run_dir / "checkpoint.pt").exists():
        return f"{run} (exists)"
    tc = TrainConfig(**TRAIN, seed=seed, data_seed=seed, device=_DEVICE)
    out = train(e.config(width), tc, run_dir, verbose=False)
    m = out["eval_metrics"]
    return f"{run} [{_DEVICE}] " + (f"acc {m['accuracy']:.4f}" if "accuracy" in m else f"rmse {m['rmse']:.4f}")


def train_batches(batches=None, *, mps: int = 6, cpu: int = 10, threads: int = 1, runs_dir: str = "runs") -> None:
    """Train every run of the given batches on a pool of MPS and CPU workers (biggest first)."""
    jobs = [(e.run(w, s), w, s, runs_dir) for e in entries(batches) for w in WIDTHS for s in range(SEEDS)]
    jobs.sort(key=lambda j: (j[1] != "l", -find_entry(j[0]).layers))
    ctx = mp.get_context("spawn")
    devices = ctx.Manager().Queue()
    for d in ["mps"] * mps + ["cpu"] * cpu:
        devices.put(d)
    with ctx.Pool(mps + cpu, initializer=_init_worker, initargs=(devices, threads)) as pool:
        for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)
