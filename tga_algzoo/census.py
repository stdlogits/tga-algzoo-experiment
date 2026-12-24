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
        # bTGA arm: strictly non-causal / bidirectional tasks where hybrid is not applicable
        # non-causal readout='all' selection, aggregation, comparison
        Entry("argsort", 6, "selection"),
        Entry("sort", 6, "selection: counting sort when n = vocab"),
        Entry("position_of", 6, "`first` with duplicates and absences"),
        Entry("kth_one", 8, "`first` by a running count: the (i+1)-th 1"),
        Entry("hist", 6, "aggregation"),
        Entry("rank", 6, "comparison: count the smaller tokens"),
        # non-causal gathers and pointer chasing
        Entry("reverse", 6, "gather by position arithmetic"),
        Entry("rotate", 6, "gather by an index mixing position and value"),
        Entry("hop2", 6, "`repeat`: one gather by value"),
        Entry("hop4", 6, "`repeat`: doubling in two layers"),
        Entry("hop4", 6, "`repeat`: doubling or one step per layer", layers=3),
        Entry("hop8", 8, "`repeat`: doubling in three layers", layers=3),
        Entry("longest_cycle", 5, "`repeat` over several streams (AlgZoo transformer)"),
        # 2-token per-position arithmetic
        Entry("modadd", 2, "per-position functions: (a + b) mod 17"),
    ],
    2: [
        # hybrid (bGDN + bTGA NoPE) arm: every task where causal hybrid is applicable
        # continuous selection & order statistics (includes AlgZoo RNN tasks)
        Entry("argmax", 8, "hybrid: selection", arch="hybrid"),
        Entry("2nd_argmax", 8, "hybrid: selection (AlgZoo RNN)", arch="hybrid"),
        Entry("argmedian", 7, "hybrid: selection (AlgZoo RNN)", arch="hybrid"),
        Entry("median", 5, "hybrid: soft against hard (AlgZoo RNN)", arch="hybrid"),
        Entry("argoutlier", 6, "hybrid: per-position abs outlier", arch="hybrid"),
        # causal and last-token aggregation & comparison
        Entry("mode", 6, "hybrid: aggregation then selection", arch="hybrid"),
        Entry("count_distinct", 6, "hybrid: two-level aggregation", arch="hybrid"),
        Entry("inversions", 6, "hybrid: pair comparisons summed", arch="hybrid"),
        Entry("prefix_count", 8, "hybrid: aggregation under j <= i", arch="hybrid"),
        Entry("prefix_parity", 8, "hybrid: mod 2 of a count (negative eigenvalues)", arch="hybrid"),
        Entry("count_prev", 6, "hybrid: aggregation under j < i", arch="hybrid"),
        Entry("greater_before", 6, "hybrid: comparison under j < i", arch="hybrid"),
        # causal state, automata, and stacks
        Entry("flip_flop", 8, "hybrid: latest write to a register", arch="hybrid"),
        Entry("since_zero", 8, "hybrid: distance to the latest reset", arch="hybrid"),
        Entry("dyck", 8, "hybrid: running depth counter", arch="hybrid"),
        Entry("dyck2", 8, "hybrid: two-bracket stack", arch="hybrid"),
        Entry("dyck2", 8, "hybrid: two-bracket stack, given a third layer", layers=3, arch="hybrid"),
        Entry("s3_compose", 8, "hybrid: non-Abelian S_3 group state tracking", arch="hybrid"),
        # causal lookup and associative memory
        Entry("induction", 6, "hybrid: gather after a match", arch="hybrid"),
        Entry("prev_same", 8, "hybrid: `last` under an equality", arch="hybrid"),
        Entry("nearest_smaller", 6, "hybrid: `last` under a comparison", arch="hybrid"),
        Entry("nearest_smaller", 6, "hybrid: `last` under a comparison, given a third layer", layers=3, arch="hybrid"),
        Entry("window_argmax", 8, "hybrid: `argmax` over a causal window", arch="hybrid"),
        Entry("kv_overwrite", 13, "hybrid: multi-key associative store with overwrites (K <= d_h)", arch="hybrid"),
        Entry("kv_overflow", 21, "hybrid: capacity-overflow recall (K > d_h at d=8, bTGA handoff)", arch="hybrid"),
        Entry("bracket_match", 8, "hybrid: asymmetric labeled bracket payload retrieval", arch="hybrid"),
        # continuous causal state
        Entry("running_max", 8, "hybrid: continuous causal running maximum", arch="hybrid"),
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
