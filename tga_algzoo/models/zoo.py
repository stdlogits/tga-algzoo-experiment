"""Width-matched bTGA/Hybrid twins of ARC's AlgZoo models.

ARC's AlgZoo (`alignment-research-center/alg-zoo`, MIT-0) holds 116 tiny models: ReLU RNNs for
`2nd_argmax`, `argmedian` and `median`, and two-layer attention-only transformers for
`longest_cycle`, each the best of 5 seeds over a grid of hidden size x sequence length. A twin
here is a two-layer model on the same task and sequence length aligned by stream width (`d_model = h`,
`mlp_dim = 2h`, `n_heads = 2` for even `h >= 4` and `1` for `h in {2, 3, 5}`), matching the census
conventions (`h=8` matches census `s`, `h=32` matches census `l`), using `hybrid` (`bGDN + bTGA`)
for ARC's RNN families and `btga` for `longest_cycle`. Each twin is trained from 5 seeds with
`ZOO_TRAIN`; the best seed on a fixed evaluation set is the cell's twin.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .batched import BatchedModel, evaluate_batched, train_batched
from .arch import ModelConfig, build_model, count_parameters
from tga_algzoo.runtime import ETAOIN_DOC, configure_cuda_backend, parse_eval_dtype, resolve_device, run_device_pool, worker_device
from .train import TrainConfig, evaluate, load_checkpoint, train

FAMILIES: dict[str, dict] = {
    "2nd_argmax": {"hidden": (2, 3, 4, 5, 6, 8, 16, 32), "seq": (2, 3, 4, 5, 6, 8, 10), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "argmedian": {"hidden": (2, 4, 8, 16, 32), "seq": (3, 5, 7, 11), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "median": {"hidden": (2, 4, 8, 16, 32), "seq": (2, 3, 5, 10), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "longest_cycle": {"hidden": (2, 3, 4, 6, 8), "seq": (3, 4, 5, 6), "arc_arch": "attention-only transformer", "arch": "btga"},
}
HYBRID_FAMILIES: tuple[str, ...] = ("2nd_argmax", "argmedian", "median")
SEEDS = 5
ZOO_TRAIN = {
    "steps": 6_000,
    "batch_size": 2048,
    "lr": 1.5e-3,
    "cooldown_z_loss": 1e-5,
    "eval_every": 1500,
    "eval_samples": 4096,
}


def arc_params(task: str, h: int, n: int) -> int:
    """Parameter count of ARC's model (all bias-free)."""
    if task == "longest_cycle":  # embed + pos (n h each), 2 layers of 4 h^2, unembed h n
        return 3 * n * h + 8 * h * h
    if task == "median":  # input h, recurrence h^2, scalar readout h
        return h * h + 2 * h
    return h + h * h + h * n  # input h, recurrence h^2, readout h n


_PARAMS: dict = {}


def tga_params(cfg: ModelConfig) -> int:
    key = json.dumps(cfg.to_dict(), sort_keys=True)
    if key not in _PARAMS:
        _PARAMS[key] = count_parameters(build_model(cfg, seed=0))
    return _PARAMS[key]


def twin_config(task: str, h: int, n: int, arch: str = "btga") -> ModelConfig:
    """Width-matched twin config: d_model = h, mlp_dim = 2h, n_heads = 2 (1 when h < 4 or odd)."""
    heads = 2 if (h >= 4 and h % 2 == 0) else 1
    extra = {"causal": True, "pos_embed": False} if arch in ("hybrid", "bgdn", "bkda", "khybrid") else {}
    return ModelConfig(
        task=task,
        seq_len=n,
        arch=arch,
        d_model=h,
        n_layers=2,
        n_heads=heads,
        n_kv_heads=heads,
        mlp_dim=2 * h,
        **extra,
    )


@dataclass(frozen=True)
class Cell:
    task: str
    hidden: int
    seq_len: int
    arch: str | None = None

    @property
    def resolved_arch(self) -> str:
        return FAMILIES[self.task]["arch"] if self.arch in (None, "auto") else self.arch

    @property
    def name(self) -> str:
        return f"zoo_{self.task}_h{self.hidden}_n{self.seq_len}"

    @property
    def config(self) -> ModelConfig:
        """The twin's config."""
        return twin_config(self.task, self.hidden, self.seq_len, arch=self.resolved_arch)

    def run(self, seed: int, steps: int | None = None) -> str:
        """Run name, keyed by the twin's config: cells that share a config share its runs. A training
        length other than the grid's adds `_t<steps>`."""
        c = self.config
        prefix = "" if self.resolved_arch == "btga" else f"{self.resolved_arch}_"
        t = "" if steps in (None, ZOO_TRAIN["steps"]) else f"_t{steps}"
        return f"zoo_{prefix}{self.task}_n{self.seq_len}_d{c.d_model}_h{c.n_heads}_m{c.mlp_dim}{t}_s{seed}"


def cells(tasks=None, names=None, *, arch: str = "auto") -> list[Cell]:
    default_tasks = (
        HYBRID_FAMILIES if (tasks is None and arch in ("hybrid", "khybrid", "bgdn", "bkda")) else tuple(FAMILIES)
    )
    selected = default_tasks if tasks is None else tasks
    return [
        c
        for c in (
            Cell(t, h, n, arch=(f["arch"] if arch == "auto" else arch))
            for t, f in FAMILIES.items()
            if t in selected
            for h in f["hidden"]
            for n in f["seq"]
        )
        if names is None or c.name in names
    ]


def plan(tasks=None, *, arch: str = "auto") -> list[dict]:
    rows = []
    for c in cells(tasks, arch=arch):
        cfg = c.config
        rows.append({"cell": c.name, "arch": c.resolved_arch, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "run": c.run(0)[:-3], "arc_params": arc_params(c.task, c.hidden, c.seq_len), "tga_params": tga_params(cfg),
                     "d_model": cfg.d_model, "n_heads": cfg.n_heads, "mlp_dim": cfg.mlp_dim})
    return rows


def _deque_worker(
    worker_fn: Callable[[Any], Any],
    device: str,
    threads: int,
    jobs: Sequence[Any],
    lock,
    head,
    tail,
    result_queue,
) -> None:
    from tga_algzoo import runtime as _rt

    _rt._WORKER_DEVICE = device
    torch.set_num_threads(threads)
    if device.startswith("cuda"):
        configure_cuda_backend(device)
    is_gpu = device.startswith(("cuda", "mps"))
    while True:
        with lock:
            if head.value >= tail.value:
                return
            if is_gpu:
                idx = head.value
                head.value += 1
            else:
                tail.value -= 1
                idx = tail.value
        try:
            res = worker_fn(jobs[idx])
        except Exception:
            result_queue.put((False, traceback.format_exc()))
            return
        result_queue.put((True, res))


def run_heterogeneous_pool(
    worker_fn: Callable[[Any], Any],
    jobs: Sequence[Any],
    *,
    devices: list[str] | None = None,
    workers: int = 1,
    threads: int = 1,
    on_result: Callable[[int, int, Any], None] | None = None,
) -> list[Any]:
    """Run sorted-heaviest-first `jobs` across heterogeneous workers using a double-ended queue.

    GPU (`cuda`/`mps`) workers pull from the front (heaviest cells) while CPU workers pull from
    the back (lightest cells), meeting in the middle without leaving CPU workers stranded on
    large models. Falls back to `run_device_pool` when all workers share the same device tier.
    """
    if not jobs:
        return []
    has_gpu = bool(devices) and any(d.startswith(("cuda", "mps")) for d in devices)
    has_cpu = bool(devices) and any(not d.startswith(("cuda", "mps")) for d in devices)
    if not (has_gpu and has_cpu):
        return run_device_pool(
            worker_fn,
            jobs,
            devices=devices,
            workers=workers,
            threads=threads,
            on_result=on_result,
        )
    assert devices is not None
    ctx = mp.get_context("spawn")
    n_total = len(jobs)
    lock = ctx.Lock()
    head = ctx.Value("i", 0)
    tail = ctx.Value("i", n_total)
    result_queue = ctx.Queue()
    job_tuple = tuple(jobs)
    procs = [
        ctx.Process(
            target=_deque_worker,
            args=(worker_fn, dev, threads, job_tuple, lock, head, tail, result_queue),
        )
        for dev in devices
    ]
    for p in procs:
        p.start()
    results: list[Any] = []
    try:
        for i in range(1, n_total + 1):
            ok, payload = result_queue.get()
            if not ok:
                raise RuntimeError(f"Worker failed:\n{payload}")
            results.append(payload)
            if on_result is not None:
                on_result(i, n_total, payload)
    finally:
        for p in procs:
            p.join()
    return results


def train_one(job: tuple[str, int, int, tuple[int, ...], str, str | None, int, int, str, bool, str, str]) -> str:
    """Train all missing seeds for one cell config (batched on MPS/CUDA and small CPU widths)."""
    task, h, n, seeds, runs_dir, device, threads, steps, arch, compile_flag, compile_mode, amp_dtype = job
    if device is not None:
        torch.set_num_threads(threads)
    dev = worker_device("cpu") if device is None else device
    c = Cell(task, h, n, arch=arch)
    missing: list[tuple[int, Path]] = []
    for s in seeds:
        rd = Path(runs_dir) / c.run(s, steps)
        if not (rd / "checkpoint.pt").exists():
            missing.append((s, rd))
    if not missing:
        return f"{c.run(seeds[0], steps)[:-3]} (all {len(seeds)} exist)"
    eval_every = min(ZOO_TRAIN["eval_every"], max(500, steps // 4))
    base_kwargs = {
        **ZOO_TRAIN,
        "steps": steps,
        "eval_every": eval_every,
        "device": dev,
        "compile": compile_flag,
        "compile_mode": compile_mode,
        "amp_dtype": amp_dtype,
    }
    cfg = c.config
    if len(missing) > 1 and (dev.startswith(("mps", "cuda")) or cfg.d_model <= 16):
        m_seeds = [s for s, _ in missing]
        m_dirs = [rd for _, rd in missing]
        tc = TrainConfig(**base_kwargs)
        train_batched(cfg, m_seeds, tc, m_dirs, compile_mode=compile_mode, verbose=False)
        return f"{c.run(m_seeds[0], steps)[:-3]} x{len(m_seeds)} [{dev}, batched]"
    for s, rd in missing:
        tc = TrainConfig(**base_kwargs, seed=s, data_seed=s)
        train(cfg, tc, rd, verbose=False)
    return f"{c.run(missing[0][0], steps)[:-3]} x{len(missing)} [{dev}]"


def train_grid(
    tasks=None,
    *,
    names=None,
    arch: str = "auto",
    steps: int = ZOO_TRAIN["steps"],
    seeds: int = SEEDS,
    workers: int = 8,
    threads: int = 2,
    mps: int = 0,
    cuda: int = 0,
    runs_dir: str = "runs",
    device: str = "cpu",
    compile: bool = False,
    compile_mode: str = "default",
    amp_dtype: str = "none",
) -> None:
    jobs, seen = [], set()
    heterogeneous = (mps > 0) or (cuda > 0)
    dev_arg = None if heterogeneous else device
    seed_tuple = tuple(range(seeds))
    for c in cells(tasks, names, arch=arch):
        base_run = c.run(0, steps)[:-3]
        if base_run not in seen:
            seen.add(base_run)
            jobs.append(
                (c.task, c.hidden, c.seq_len, seed_tuple, runs_dir, dev_arg, threads, steps,
                 c.resolved_arch, compile, compile_mode, amp_dtype)
            )
    jobs.sort(key=lambda j: -tga_params(twin_config(j[0], j[1], j[2], arch=j[8])))  # big ones first
    devices = (["cuda"] * cuda + ["mps"] * mps + [device] * workers) if heterogeneous else None
    run_heterogeneous_pool(
        train_one,
        jobs,
        devices=devices,
        workers=workers,
        threads=threads,
        on_result=lambda i, n, r: print(f"[{i}/{n}] {r}", flush=True),
    )


@torch.no_grad()
def select_best(tasks=None, *, names=None, arch: str = "auto", steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS,
                runs_dir: str = "runs", n_eval: int = 200_000, device: str = "auto") -> list[dict]:
    """Evaluate every seed of every cell on one fixed set; the best (accuracy, or lowest RMSE) is the twin."""
    dev = resolve_device(device)
    rows = []
    for c in cells(tasks, names, arch=arch):
        loaded_seeds: list[int] = []
        loaded_models: list[torch.nn.Module] = []
        cfg = None
        for s in range(seeds):
            ck = Path(runs_dir) / c.run(s, steps) / "checkpoint.pt"
            if not ck.exists():
                continue
            model, cfg, _ = load_checkpoint(str(ck), device="cpu")
            loaded_seeds.append(s)
            loaded_models.append(model)
        if not loaded_models or cfg is None:
            continue
        if len(loaded_models) > 1 and cfg.arch in ("btga", "hybrid", "bgdn", "bkda", "khybrid"):
            batched = BatchedModel(cfg, loaded_models).to(dev)
            evs = evaluate_batched(batched, cfg, n_samples=n_eval, device=dev)
            evals = list(zip(loaded_seeds, evs))
        else:
            evals = [
                (s, evaluate(m.to(dev), cfg, n_samples=n_eval, device=dev))
                for s, m in zip(loaded_seeds, loaded_models)
            ]
        scalar = "rmse" in evals[0][1]
        key = (lambda e: e[1]["rmse"]) if scalar else (lambda e: -e[1]["accuracy"])
        best = min(evals, key=key)
        rows.append({"cell": c.name, "arch": c.resolved_arch, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "best_seed": best[0], "run": c.run(best[0], steps), "steps": steps,
                     "metric": "rmse" if scalar else "accuracy",
                     "by_seed": {s: (e["rmse"] if scalar else e["accuracy"]) for s, e in evals}})
    return rows


ZOO_CIRCUITS = "data/summary/zoo_circuits"
ZOO_SIMPLIFIED = "data/summary/zoo_simplified"


def circuit_one(job: tuple[str, str, int, str, str]) -> str:
    """Simplify one twin and trace its unit circuit into `<out_dir>/<run>.json` + simplified listing."""
    run, runs_dir, threads, out_dir, eval_dtype_str = job
    torch.set_num_threads(threads)
    dev = worker_device("cpu")
    eval_dt = parse_eval_dtype(eval_dtype_str)
    out = Path(out_dir) / f"{run}.json"
    simp_dir = Path(ZOO_SIMPLIFIED)
    simp_etaoin = simp_dir / f"{run}.etaoin"
    if out.exists() and simp_etaoin.exists():
        return str(out)
    import numpy as np

    from tga_algzoo.etaoin import frame, simplify
    from tga_algzoo.etaoin.asm import disassemble
    from tga_algzoo.analysis.unit_graph import circuit_report

    model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    raw_lst = disassemble(model, np.eye(cfg.d_model))
    x_cal = frame.inputs(cfg, simplify.default_cal_samples(cfg))
    simp = simplify.simplify(raw_lst, x_cal, scalar=(cfg.task_type == "scalar"), dtype=eval_dt, device=dev)
    g = circuit_report(simp, cfg, raw_listing=raw_lst, dtype=eval_dt, device=dev)
    g["run"] = run
    out.parent.mkdir(parents=True, exist_ok=True)
    simp_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g) + "\n")
    simp_etaoin.write_text(simp.text(x_cal, dtype=eval_dt or torch.float32, device=dev))
    return str(out)


def circuit_grid(
    select_path: str = "data/summary/zoo_select.json",
    *,
    workers: int = 8,
    cuda: int = 0,
    mps: int = 0,
    threads: int = 1,
    runs_dir: str = "runs",
    dtype: str = "fp32",
) -> None:
    """Trace the unit circuit of every seed of every selected cell (cells that share a config share its runs)."""
    sel = json.loads(Path(select_path).read_text())
    jobs = sorted({
        (Cell(r["task"], r["hidden"], r["seq_len"], arch=r.get("arch")).run(int(s), r.get("steps")), runs_dir, threads, ZOO_CIRCUITS, dtype)
        for r in sel
        for s in r["by_seed"]
    })
    devices = (["cuda"] * cuda + ["mps"] * mps + ["cpu"] * workers) if (cuda > 0 or mps > 0) else None
    run_device_pool(
        circuit_one,
        jobs,
        devices=devices,
        workers=workers,
        threads=threads,
        on_result=lambda i, n, r: print(f"[{i}/{n}] {r}", flush=True),
    )


# ---------------------------------------------------------------- export for the Hugging Face model repo
def _export_zoo_seed_one(job: tuple[str, str, int, int, str, int, bool, str, float, str, str, str, int, str]) -> dict:
    """Export one AlgZoo twin seed straight into `<out>/<task>/h<h>_n<n>/seed<s>/` (resumable)."""
    import numpy as np
    from safetensors.torch import save_file

    from tga_algzoo.etaoin import asm, frame, simplify
    from . import figures
    from tga_algzoo.analysis import unit_graph

    cell, task, hidden, seq_len, arch, seed, is_best, metric, value, run, runs_dir, out_dir, threads, eval_dtype_str = job
    torch.set_num_threads(threads)
    dev = worker_device("cpu")
    eval_dt = parse_eval_dtype(eval_dtype_str)

    rel_path = f"{task}/h{hidden}_n{seq_len}"
    sd = Path(out_dir) / rel_path / f"seed{seed}"
    required = (
        "model.safetensors",
        "config.json",
        "model.etaoin",
        "simplified.etaoin",
        "circuit.json",
        "circuit.png",
    )
    if all((sd / f).exists() for f in required):
        g = json.loads((sd / "circuit.json").read_text())
        sr = g.get("simplify") or {}
        return {
            "cell": cell,
            "seed": seed,
            "metric_value": value,
            "circuit_units": len(g["nodes"]),
            "units": sr.get("raw", {}).get("units", g["n_units"]),
            "simplified_units": sr.get("simplified", {}).get("units", len(g["nodes"])),
            "circuit_kl": g.get("circuit_kl"),
            "circuit_tail_kl": g.get("circuit_tail_kl"),
            "circuit_score": g.get("circuit_score"),
            "kl": sr.get("kl", g.get("kl")),
            "tail_kl": sr.get("tail_kl", g.get("tail_kl")),
            "score": sr.get("score", g.get("score")),
            "path": f"{rel_path}/seed{seed}",
            "cached": True,
        }

    model, cfg, payload = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    sd.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(sd / "model.safetensors"))

    cached_circ = Path(ZOO_CIRCUITS) / f"{run}.json"
    cached_simp = Path(ZOO_SIMPLIFIED) / f"{run}.etaoin"
    if cached_circ.exists() and cached_simp.exists():
        g = json.loads(cached_circ.read_text())
        simp_text = cached_simp.read_text()
    else:
        raw_lst = asm.disassemble(model, np.eye(cfg.d_model))
        x_cal = frame.inputs(cfg, simplify.default_cal_samples(cfg))
        simp = simplify.simplify(raw_lst, x_cal, scalar=(cfg.task_type == "scalar"), dtype=eval_dt, device=dev)
        g = unit_graph.circuit_report(simp, cfg, raw_listing=raw_lst, dtype=eval_dt, device=dev)
        g["run"] = run
        simp_text = simp.text(x_cal, dtype=eval_dt or torch.float32, device=dev)

    (sd / "model.etaoin").write_text(
        f"; {cell}, seed {seed}, in etaoin ({ETAOIN_DOC})\n"
        + frame.disassembly(model, dtype=eval_dt or torch.float32, device=dev)
    )
    (sd / "simplified.etaoin").write_text(
        f"; {cell}, seed {seed}, simplified etaoin ({ETAOIN_DOC})\n" + simp_text
    )
    (sd / "circuit.json").write_text(json.dumps(g) + "\n")
    figures.draw_circuit(g, sd / "circuit.png", figures.circuit_title(f"{cell}, seed {seed}", g))
    (sd / "config.json").write_text(
        json.dumps(
            {
                "cell": cell,
                "task": task,
                "arch": arch,
                "seed": seed,
                "best": is_best,
                "params": count_parameters(model),
                "model_config": cfg.to_dict(),
                "train": payload.get("train_config", {**ZOO_TRAIN, "seed": seed, "data_seed": seed}),
                metric: value,
            },
            indent=2,
        )
        + "\n"
    )
    sr = g.get("simplify") or {}
    return {
        "cell": cell,
        "seed": seed,
        "metric_value": value,
        "circuit_units": len(g["nodes"]),
        "units": sr.get("raw", {}).get("units", g["n_units"]),
        "simplified_units": sr.get("simplified", {}).get("units", len(g["nodes"])),
        "circuit_kl": g.get("circuit_kl"),
        "circuit_tail_kl": g.get("circuit_tail_kl"),
        "circuit_score": g.get("circuit_score"),
        "kl": sr.get("kl", g.get("kl")),
        "tail_kl": sr.get("tail_kl", g.get("tail_kl")),
        "score": sr.get("score", g.get("score")),
        "path": f"{rel_path}/seed{seed}",
        "cached": False,
    }


def export(
    select_path: str = "data/summary/zoo_select.json",
    out: str = "export/tga-algzoo",
    runs_dir: str = "runs",
    *,
    workers: int = 6,
    cuda: int = 0,
    mps: int = 0,
    threads: int = 1,
    dtype: str = "fp32",
) -> list[dict]:
    """Export the full AlgZoo twins folder in parallel (resumable). Per cell, writes `cell.json`
    and per seed `seed<k>/` with weights (safetensors), config, raw & simplified etaoin listings,
    and unit circuit (JSON and diagram), then updates `index.json`, figures, and `README.md`."""
    from .figures import zoo_figures

    arc = json.loads(Path("data/summary/arc_zoo_reference.json").read_text())["cells"]
    selections = json.loads(Path(select_path).read_text())

    jobs = []
    for sel in selections:
        c = Cell(sel["task"], sel["hidden"], sel["seq_len"], arch=sel.get("arch"))
        for s in sorted(int(k) for k in sel["by_seed"]):
            run = c.run(s, sel.get("steps"))
            jobs.append((
                sel["cell"],
                sel["task"],
                sel["hidden"],
                sel["seq_len"],
                c.resolved_arch,
                s,
                s == sel["best_seed"],
                sel["metric"],
                sel["by_seed"][str(s)],
                run,
                runs_dir,
                out,
                threads,
                dtype,
            ))
    # Heaviest models (largest hidden size and seq_len) first for smooth parallel load balancing.
    jobs.sort(key=lambda j: (-j[2], -j[3], j[5]))

    def _fmt_seed(r: dict) -> str:
        if r["cached"]:
            return "cached"
        if r.get("circuit_score") is not None:
            fid = f"score={r['circuit_score']:.3f}"
        elif r.get("circuit_kl") is not None:
            fid = f"kl={r['circuit_kl']:.4f}"
        else:
            fid = ""
        return f"{r['units']}->{r['simplified_units']}u" + (f", {fid}" if fid else "")

    devices = (["cuda"] * cuda + ["mps"] * mps + ["cpu"] * workers) if (cuda > 0 or mps > 0) else None
    seed_results = run_device_pool(
        _export_zoo_seed_one,
        jobs,
        devices=devices,
        workers=workers,
        threads=threads,
        on_result=lambda i, n, r: print(
            f"[{i}/{n}] {r['path']} ({_fmt_seed(r)})",
            flush=True,
        ),
    )

    by_cell: dict[str, list[dict]] = {}
    for r in seed_results:
        by_cell.setdefault(r["cell"], []).append(r)

    rows = []
    for sel in selections:
        cell = sel["cell"]
        c = Cell(sel["task"], sel["hidden"], sel["seq_len"], arch=sel.get("arch"))
        path = f"{sel['task']}/h{sel['hidden']}_n{sel['seq_len']}"
        d = Path(out) / path
        seeds = sorted(by_cell.get(cell, []), key=lambda r: r["seed"])
        clean_seeds = [{k: v for k, v in e.items() if k not in ("cell", "cached")} for e in seeds]
        meta = {
            "cell": cell,
            "task": sel["task"],
            "arch": c.resolved_arch,
            "arc_hidden_size": sel["hidden"],
            "seq_len": sel["seq_len"],
            "arc_params": arc_params(sel["task"], sel["hidden"], sel["seq_len"]),
            "params": tga_params(c.config),
            "model_config": c.config.to_dict(),
            "run": c.run(0, sel.get("steps"))[:-3],
            "train": dict(ZOO_TRAIN),
            "metric": sel["metric"],
            "arc_metric": arc.get(cell),
            "best_seed": sel["best_seed"],
            "seeds": [{k: v for k, v in e.items() if k != "path"} for e in clean_seeds],
        }
        d.mkdir(parents=True, exist_ok=True)
        (d / "cell.json").write_text(json.dumps(meta, indent=2) + "\n")
        best = next(e for e in clean_seeds if e["seed"] == sel["best_seed"])
        rows.append({
            **meta,
            "metric_value": best["metric_value"],
            "circuit_units": best["circuit_units"],
            "units": best["units"],
            "simplified_units": best["simplified_units"],
            "path": path,
            "seeds": clean_seeds,
        })
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "index.json").write_text(json.dumps(rows, indent=2) + "\n")
    zoo_figures(rows, Path(out) / "figures")
    card(rows, out)
    return rows


def load_twin(path: str | Path, seed: int | None = None):
    """Load an exported twin as (model, ModelConfig): a cell folder (its best seed, or `seed`) or a seed folder."""
    from safetensors.torch import load_file

    p = Path(path)
    if (p / "cell.json").exists():
        p = p / f"seed{json.loads((p / 'cell.json').read_text())['best_seed'] if seed is None else seed}"
    cfg = ModelConfig.from_dict(json.loads((p / "config.json").read_text())["model_config"])
    model = build_model(cfg, seed=0)
    model.load_state_dict(load_file(str(p / "model.safetensors")))
    return model.eval(), cfg


CARD_HEAD = """---
license: mit
library_name: pytorch
tags:
- interpretability
- mechanistic-interpretability
- algorithmic-reasoning
- triply-gated-attention
- gated-deltanet
- alg-zoo
---

# bTGA & Hybrid AlgZoo twins (plus algorithmic census)

Width-matched **Bilinear Triply Gated Attention (bTGA)** and **Hybrid (bGDN + bTGA NoPE)** twins
of the {n_cells} models in ARC's [AlgZoo](https://github.com/alignment-research-center/alg-zoo),
together with a census of small algorithmic organisms — every seed published with its raw and
mechanistically simplified [etaoin](https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/etaoin.md)
listings and its unit-level `k -> q -> ov -> mlp` circuit.

AlgZoo is a set of tiny models on algorithmic tasks (`2nd_argmax`, `argmedian`, `median`,
`longest_cycle`), trained by ARC as targets for mechanistic interpretability and estimation: ReLU
RNNs for the first three, two-layer attention-only transformers for `longest_cycle`, over a grid of
hidden size × sequence length. For every cell of that grid this repository holds a two-layer twin
aligned by stream width (`d_model = h`, `mlp_dim = 2h`, `n_heads = 2` for even `h ≥ 4` and `1`
otherwise) — using **Hybrid** (`bGDN` on layer 0 + causal NoPE `bTGA` on layer 1) for ARC's RNN
families and **bTGA** for `longest_cycle`, reading out at its last token as ARC's models do,
trained from {seeds} seeds. Every seed is here, and the cell's twin is its best seed (highest
accuracy, or lowest RMSE for `median`). Training is not data-matched: these twins see {n_seq}
sequences each ({steps:,} steps × {batch:,}), where ARC's models see 2^30.

In **bTGA**, queries and keys pass through SiLU and RMSNorm before a per-head bilinear routing
matrix `B_h` mixes Q into K, and a sigmoid output gate multiplies each head's value output; in
**bGDN**, depthwise-convolved SiLU + L2-normalized Q/K feed a negative-eigenvalue Gated DeltaNet
recurrence with `B_h` routing (using `2×H / 0.5×D` head geometry relative to bTGA whenever
`D_btga ≥ 8`, falling back to equal geometry on smaller widths). Models use Block AttnRes residual
routing across `(blocks B K)`, `√(2/L)` residual branch scaling with learnable per-sublayer output
scales, muP width-scaled readouts, and cooldown z-loss (`1e-5`). Because the nonlinearities, norms,
and gates act channelwise, Q units, K units, OV units, SwiGLU MLP units, and bGDN α/β controls sit
in a privileged basis. The code is in
[stdlogits/tga-algzoo-experiment](https://github.com/stdlogits/tga-algzoo-experiment).

![twins beside ARC's models](figures/zoo_vs_arc.png)

ARC's numbers are read from the text labels of the charts in their repository (accuracy, or RMSE
for `median`, rounded as they show it).

{glance}

## Simplification and circuits

Each seed is mechanistically simplified (`simplify.py`) into `simplified.etaoin` using deterministic
RelP-ordered pruning, snapping, head/unit merging, canonical slot reframing, downstream-nullspace
cleanup, weight sparsification, and minimal-width `d -> k` pruning while
preserving fidelity on calibration inputs (default mean KL ≤ {max_kl} nats,
worst-1% tail KL ≤ {max_tail_kl} nats; or 1 − RMSE/sd ≥ {min_score:.1%} for scalar tasks). Its unit circuit (`circuit.json`, `circuit.png`) is then traced
directly on the simplified listing using `neuron-lens`-style single-pass RelP attribution: direct
residual read pushes (`w_write · w_read` weighted by RelP pre-activation gradients), bilinear
`K -> Q` (`B_h`) routing attribution, and first-order intra-head `Q / α / β -> OV` routing shares.
Each node in `circuit.png` plots the unit's mean activation by token group and by network answer.

## Listings

Every seed includes both its exact canonical-frame disassembly (`model.etaoin`, reconstructing the
weights to float32 rounding) and its sparse simplified disassembly (`simplified.etaoin`), written in
[etaoin](https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/etaoin.md) with per-slot
writer/reader comments.

## AlgZoo Cells

| Cell | Task | Arch | d_model (= h) | n | Twin params | Twin (best seed) | Seeds | ARC | Simplified units (best seed) | Folder |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
"""


def _at_least_arc(r: dict) -> bool:
    """The twin's best seed matches or beats ARC's model, compared at the precision ARC's charts show."""
    if r["metric"] == "rmse":
        return round(r["metric_value"], 3) <= r["arc_metric"]
    return round(100 * r["metric_value"], 1) >= round(100 * r["arc_metric"], 1)


def _glance(rows: list[dict]) -> str:
    L = [
        "| Task | Arch | Cells | Twin ≥ ARC | Median simplified units (of raw) |",
        "|---|---|---:|---:|---:|",
    ]
    for task in FAMILIES:
        R = [r for r in rows if r["task"] == task]
        if not R:
            continue
        arch = R[0].get("arch", FAMILIES[task]["arch"])
        kept = sorted(e["circuit_units"] / max(1, e["units"]) for r in R for e in r["seeds"])
        L.append(
            f"| `{task}` | `{arch}` | {len(R)} | {sum(map(_at_least_arc, R))} / {len(R)} | {kept[len(kept) // 2]:.0%} |"
        )
    return (
        "At a glance (twin ≥ ARC: the best seed matches or beats ARC's model at the precision ARC shows; "
        "simplified units over every seed):\n\n" + "\n".join(L)
    )


def _census_section(out: str | Path) -> str:
    idx_path = Path(out) / "census_index.json"
    if not idx_path.exists():
        return ""
    groups = json.loads(idx_path.read_text())
    if not groups:
        return ""
    n_seeds = sum(len(g.get("seeds", [])) for g in groups)
    lines = [
        "\n## Algorithmic Census\n",
        f"Alongside the AlgZoo families under the same `<task>/h<d>_n<n>[_L<L>]/` layout, {len(groups)} "
        f"additional cells ({n_seeds} trained seeds across `d=8` and `d=32`, 3 seeds each; the 7 configs "
        "overlapping AlgZoo are already covered by the 5-seed cells above) span the algorithmic primitives "
        "targeted by `shrdlu` (selection, aggregation, comparison, pointer chasing, state tracking, stacks, "
        "and associative recall). Every cell has the identical `cell.json` + `seed<k>/` layout and loads "
        "directly with `load_twin()`.\n",
        "| Task | Arch | d_model | n | L | Params | Best seed | Units (raw → simplified) | Folder |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in sorted(groups, key=lambda r: (r["task"], r.get("arch", ""), r.get("layers", 2), r.get("d_model", 0), r["seq_len"])):
        val = f"{g['metric_value']:.4f}" if g["metric"] == "rmse" else f"{100 * g['metric_value']:.1f}%"
        d_val = g.get("d_model", 8 if g.get("width") == "s" else 32)
        units_str = (
            f"{g['raw_units']} → {g['simplified_units']}"
            if g.get("simplified_units") is not None
            else f"{g['raw_units']} (raw)"
        )
        lines.append(
            f"| `{g['task']}` | `{g['arch']}` | {d_val} | {g['seq_len']} | {g['layers']} | {g['params']:,} | "
            f"{val} (seed {g['best_seed']}) | {units_str} | "
            f"[{g['path']}]({g['path']}) |"
        )
    return "\n".join(lines) + "\n"


CARD_TAIL = """
## Files

Every task sits at the top level under `<task>/h<d>_n<n>[_L<L>]/` with `cell.json` (model config,
every seed's score and simplified unit count, the best seed, and ARC's reference number for AlgZoo
cells) and one folder per seed, `seed<k>/`:

- `model.safetensors`, `config.json`: weights, model config, training seed, and score.
- `model.etaoin`: exact canonical-frame etaoin listing with per-slot writer/reader comments.
- `simplified.etaoin`: sparse, mechanistically simplified etaoin listing.
- `circuit.json`, `circuit.png`: the simplified listing's unit circuit (`k -> q -> ov -> mlp`),
  per-stage simplification report, unit activation profiles, and readout diagnostics.

Top-level metadata: `index.json` (116 AlgZoo cells), `census_index.json` (75 additional census
cells), and `figures/zoo_vs_arc.png`.

## Use

```bash
pip install git+https://github.com/stdlogits/tga-algzoo-experiment
```

```python
from huggingface_hub import snapshot_download
from tga_algzoo.models.zoo import load_twin

path = snapshot_download("stdlogits/tga-algzoo", allow_patterns="2nd_argmax/h16_n10/*")
model, cfg = load_twin(f"{path}/2nd_argmax/h16_n10")          # the best seed
model, cfg = load_twin(f"{path}/2nd_argmax/h16_n10", seed=2)  # any other

from tga_algzoo.etaoin.asm import assemble, parse

text = open(f"{path}/2nd_argmax/h16_n10/seed2/simplified.etaoin").read()
model = assemble(parse(text), "2nd_argmax")                    # simplified circuit, runnable in PyTorch
```

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Twins, census, simplifier, circuit
tracer, etaoin and cards by a9lim and treetowntree (Standard Logits).
"""


def card(rows: list[dict], out: str | Path) -> str:
    def m(r, v):
        if v is None:
            return "–"
        return f"{v:.4f}" if r["metric"] == "rmse" else f"{100 * v:.1f}%"

    order = {t: i for i, t in enumerate(FAMILIES)}
    lines = []
    for r in sorted(rows, key=lambda r: (order[r["task"]], r["arc_hidden_size"], r["seq_len"])):
        arch = r.get("arch", FAMILIES[r["task"]]["arch"])
        vals = [e["metric_value"] for e in r["seeds"]]
        spread = f"{m(r, min(vals))}–{m(r, max(vals))}" if len(vals) > 1 else "–"
        lines.append(
            f"| `{r['cell']}` | {r['task']} | `{arch}` | {r['arc_hidden_size']} | {r['seq_len']} | "
            f"{r['params']:,} | {m(r, r['metric_value'])} (seed {r['best_seed']}) | {spread} | "
            f"{m(r, r['arc_metric'])} | {r['circuit_units']} of {r['units']} | [{r['path']}]({r['path']}) |"
        )
    import inspect

    from tga_algzoo.etaoin.simplify import resolve_tail_kl
    from tga_algzoo.analysis.unit_graph import circuit_report

    params = inspect.signature(circuit_report).parameters
    max_kl = params["max_kl"].default
    max_tail_kl = resolve_tail_kl(max_kl, params["max_tail_kl"].default)
    min_score = params["min_score"].default
    text = CARD_HEAD.format(
        glance=_glance(rows),
        n_cells=len(rows),
        seeds=SEEDS,
        n_seq=f"{ZOO_TRAIN['steps'] * ZOO_TRAIN['batch_size'] / 1e6:.1f}M",
        steps=ZOO_TRAIN["steps"],
        batch=ZOO_TRAIN["batch_size"],
        max_kl=max_kl,
        max_tail_kl=max_tail_kl,
        min_score=min_score,
    )
    text += "\n".join(lines) + "\n\nSeeds: the range of the metric over the cell's seeds.\n"
    text += _census_section(out) + CARD_TAIL
    Path(out, "README.md").write_text(text)
    return text


def refresh_card(out: str | Path = "export/tga-algzoo") -> str:
    """Regenerate `<out>/README.md` from `<out>/index.json` (and `<out>/census/index.json` if present)."""
    rows = json.loads(Path(out, "index.json").read_text())
    return card(rows, out)
