"""Parameter-matched TGA twins of ARC's AlgZoo models.

ARC's AlgZoo (`alignment-research-center/alg-zoo`, MIT-0) holds 116 tiny models: ReLU RNNs for
`2nd_argmax`, `argmedian` and `median`, and two-layer attention-only transformers for
`longest_cycle`, each the best of 5 seeds over a grid of hidden size x sequence length. A twin
here is a two-layer TGA model on the same task and sequence length whose parameter count is
the closest available to the ARC model's (in log ratio), with an EOT readout token. Cells whose
ARC model is smaller than any TGA model that can attend get the smallest one, and the ratio says
so. Each twin is trained from 5 seeds with the section 1 recipe; the best seed on a fixed
evaluation set is the published one.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .models import ModelConfig, build_model, count_parameters
from .train import TrainConfig, evaluate, load_checkpoint, train

FAMILIES: dict[str, dict] = {
    "2nd_argmax": {"hidden": (2, 3, 4, 5, 6, 8, 16, 32), "seq": (2, 3, 4, 5, 6, 8, 10), "arc_arch": "ReLU RNN"},
    "argmedian": {"hidden": (2, 4, 8, 16, 32), "seq": (3, 5, 7, 11), "arc_arch": "ReLU RNN"},
    "median": {"hidden": (2, 4, 8, 16, 32), "seq": (2, 3, 5, 10), "arc_arch": "ReLU RNN"},
    "longest_cycle": {"hidden": (2, 3, 4, 6, 8), "seq": (3, 4, 5, 6), "arc_arch": "attention-only transformer"},
}
SEEDS = 5
ZOO_TRAIN = dict(steps=10_000, batch_size=2048, lr=1e-3)


def arc_params(task: str, h: int, n: int) -> int:
    """Parameter count of ARC's model (all bias-free)."""
    if task == "longest_cycle":  # embed + pos (n h each), 2 layers of 4 h^2, unembed h n
        return 3 * n * h + 8 * h * h
    if task == "median":  # input h, recurrence h^2, scalar readout h
        return h * h + 2 * h
    return h + h * h + h * n  # input h, recurrence h^2, readout h n


def _candidates(task: str, n: int):
    for d in (2, 3, 4, 5, 6, 8, 10, 12, 16):
        for heads in (1, 2):
            if d % heads or d // heads < 2:
                continue
            for mlp in (0, d, 2 * d):
                yield ModelConfig(task=task, seq_len=n, d_model=d, n_layers=2, n_heads=heads, n_kv_heads=heads,
                                  mlp_dim=mlp, eot_token=True)


_PARAMS: dict = {}


def tga_params(cfg: ModelConfig) -> int:
    key = json.dumps(cfg.to_dict(), sort_keys=True)
    if key not in _PARAMS:
        _PARAMS[key] = count_parameters(build_model(cfg, seed=0))
    return _PARAMS[key]


def twin_config(task: str, h: int, n: int) -> ModelConfig:
    """The TGA config closest in parameter count to ARC's model (fewer parameters wins a tie)."""
    target = arc_params(task, h, n)
    return min(_candidates(task, n), key=lambda c: (abs(math.log(tga_params(c) / target)), tga_params(c)))


@dataclass(frozen=True)
class Cell:
    task: str
    hidden: int
    seq_len: int

    @property
    def name(self) -> str:
        return f"zoo_{self.task}_h{self.hidden}_n{self.seq_len}"

    @property
    def config(self) -> ModelConfig:
        return twin_config(self.task, self.hidden, self.seq_len)

    def run(self, seed: int) -> str:
        """Run name, keyed by the twin's config: cells that share a config share its runs."""
        c = self.config
        return f"zoo_{self.task}_n{self.seq_len}_d{c.d_model}_h{c.n_heads}_m{c.mlp_dim}_s{seed}"


def cells(tasks=None) -> list[Cell]:
    return [Cell(t, h, n) for t, f in FAMILIES.items() if tasks is None or t in tasks for h in f["hidden"] for n in f["seq"]]


def plan(tasks=None) -> list[dict]:
    rows = []
    for c in cells(tasks):
        cfg = twin_config(c.task, c.hidden, c.seq_len)
        rows.append({"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "run": c.run(0)[:-3], "arc_params": arc_params(c.task, c.hidden, c.seq_len), "tga_params": tga_params(cfg),
                     "d_model": cfg.d_model, "n_heads": cfg.n_heads, "mlp_dim": cfg.mlp_dim})
    return rows


def train_one(job: tuple[str, int, int, int, str, str, int]) -> str:
    """Train one (cell config, seed); skipped if its checkpoint exists. Returns the run directory."""
    task, h, n, seed, runs_dir, device, threads = job
    torch.set_num_threads(threads)
    c = Cell(task, h, n)
    run_dir = Path(runs_dir) / c.run(seed)
    if (run_dir / "checkpoint.pt").exists():
        return str(run_dir)
    tc = TrainConfig(**ZOO_TRAIN, seed=seed, data_seed=seed, device=device)
    train(c.config, tc, run_dir, verbose=False)
    return str(run_dir)


def train_grid(tasks=None, *, seeds: int = SEEDS, workers: int = 8, threads: int = 2,
               runs_dir: str = "runs", device: str = "cpu") -> None:
    jobs, seen = [], set()
    for c in cells(tasks):
        for s in range(seeds):
            if c.run(s) not in seen:
                seen.add(c.run(s))
                jobs.append((c.task, c.hidden, c.seq_len, s, runs_dir, device, threads))
    jobs.sort(key=lambda j: -tga_params(twin_config(j[0], j[1], j[2])))  # big ones first
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def select_best(tasks=None, *, seeds: int = SEEDS, runs_dir: str = "runs", n_eval: int = 200_000) -> list[dict]:
    """Evaluate every seed of every cell on one fixed set; the best (accuracy, or lowest RMSE) is the twin."""
    rows = []
    for c in cells(tasks):
        evals = []
        for s in range(seeds):
            ck = Path(runs_dir) / c.run(s) / "checkpoint.pt"
            if not ck.exists():
                continue
            model, cfg, _ = load_checkpoint(str(ck), device="cpu")
            torch.manual_seed(12345)
            evals.append((s, evaluate(model, cfg, n_samples=n_eval)))
        if not evals:
            continue
        scalar = "rmse" in evals[0][1]
        key = (lambda e: e[1]["rmse"]) if scalar else (lambda e: -e[1]["accuracy"])
        best = min(evals, key=key)
        rows.append({"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "best_seed": best[0], "run": c.run(best[0]),
                     "metric": "rmse" if scalar else "accuracy",
                     "by_seed": {s: (e["rmse"] if scalar else e["accuracy"]) for s, e in evals}})
    return rows
