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

from .batched import train_batched
from .models import ModelConfig
from .train import TrainConfig, train

WIDTHS = {"s": {"d_model": 8, "n_heads": 2, "mlp_dim": 16}, "l": {"d_model": 32, "n_heads": 2, "mlp_dim": 64}}
SEEDS = 3
TRAIN = {"steps": 10_000, "batch_size": 1024, "eval_every": 2000, "eval_samples": 8192}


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


def train_one(job: tuple[str, str, tuple[int, ...], str, bool, str]) -> str:
    """Train all missing seeds for one (entry, width) (batched on MPS/CUDA, sequential on CPU)."""
    entry_name, width, seeds, runs_dir, compile_flag, compile_mode = job
    e = find_entry(f"{entry_name}_{width}_s0")
    missing: list[tuple[int, Path]] = []
    for s in seeds:
        rd = Path(runs_dir) / e.run(width, s)
        if not (rd / "checkpoint.pt").exists():
            missing.append((s, rd))
    if not missing:
        return f"{entry_name}_{width} (all {len(seeds)} exist)"
    base_kwargs = {
        **TRAIN,
        "device": _DEVICE,
        "compile": compile_flag,
        "compile_mode": compile_mode,
    }
    if len(missing) > 1 and _DEVICE in ("mps", "cuda"):
        m_seeds = [s for s, _ in missing]
        m_dirs = [rd for _, rd in missing]
        tc = TrainConfig(**base_kwargs)
        outs = train_batched(e.config(width), m_seeds, tc, m_dirs, compile_mode=compile_mode, verbose=False)
        ms = [o["eval_metrics"] for o in outs]
        key = "accuracy" if "accuracy" in ms[0] else "rmse"
        vals = "/".join(f"{m[key]:.3f}" for m in ms)
        return f"{entry_name}_{width} x{len(m_seeds)} [{_DEVICE}, batched] {key} {vals}"
    outs = []
    for s, rd in missing:
        tc = TrainConfig(**base_kwargs, seed=s, data_seed=s)
        outs.append(train(e.config(width), tc, rd, verbose=False))
    ms = [o["eval_metrics"] for o in outs]
    key = "accuracy" if "accuracy" in ms[0] else "rmse"
    vals = "/".join(f"{m[key]:.3f}" for m in ms)
    return f"{entry_name}_{width} x{len(missing)} [{_DEVICE}] {key} {vals}"


def train_batches(
    batches=None,
    *,
    mps: int = 3,
    cpu: int = 8,
    cuda: int = 0,
    threads: int = 1,
    runs_dir: str = "runs",
    compile: bool = False,
    compile_mode: str = "default",
) -> None:
    """Train every run of the given batches (grouped by entry+width so GPU workers batch all seeds)."""
    seed_tuple = tuple(range(SEEDS))
    jobs = [(e.name, w, seed_tuple, runs_dir, compile, compile_mode) for e in entries(batches) for w in WIDTHS]
    jobs.sort(key=lambda j: (j[1] != "l", -find_entry(f"{j[0]}_{j[1]}_s0").layers))
    n_workers = cuda + mps + cpu
    ctx = mp.get_context("spawn")
    with ctx.Manager() as mgr:
        devices = mgr.Queue()
        for d in ["cuda"] * cuda + ["mps"] * mps + ["cpu"] * cpu:
            devices.put(d)
        with ctx.Pool(n_workers, initializer=_init_worker, initargs=(devices, threads)) as pool:
            for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
                print(f"[{i}/{len(jobs)}] {r}", flush=True)
