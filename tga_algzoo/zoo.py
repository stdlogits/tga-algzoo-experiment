"""Parameter-matched TGA twins of ARC's AlgZoo models.

ARC's AlgZoo (`alignment-research-center/alg-zoo`, MIT-0) holds 116 tiny models: ReLU RNNs for
`2nd_argmax`, `argmedian` and `median`, and two-layer attention-only transformers for
`longest_cycle`, each the best of 5 seeds over a grid of hidden size x sequence length. A twin
here is a two-layer TGA model on the same task and sequence length whose parameter count is
the closest available to the ARC model's (in log ratio), reading out at its last token. Cells whose
ARC model is smaller than any TGA model that can attend get the smallest one, and the ratio says
so. Each twin is trained from 5 seeds with `ZOO_TRAIN`; the best seed on a fixed evaluation set
is the cell's twin. Every seed's unit circuit (QK channels, OV units, MLP units and the causal
edges between them) is traced with `unit_graph.circuit_report`.
"""

from __future__ import annotations

import json
import math
import re
import time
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
ZOO_TRAIN = {"steps": 10_000, "batch_size": 2048, "lr": 1e-3}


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
                                  mlp_dim=mlp)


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
        """The twin's config."""
        return twin_config(self.task, self.hidden, self.seq_len)

    def run(self, seed: int, steps: int | None = None) -> str:
        """Run name, keyed by the twin's config: cells that share a config share its runs. A training
        length other than the grid's adds `_t<steps>`."""
        c = self.config
        t = "" if steps in (None, ZOO_TRAIN["steps"]) else f"_t{steps}"
        return f"zoo_{self.task}_n{self.seq_len}_d{c.d_model}_h{c.n_heads}_m{c.mlp_dim}{t}_s{seed}"


def cells(tasks=None, names=None) -> list[Cell]:
    return [c for c in (Cell(t, h, n) for t, f in FAMILIES.items() if tasks is None or t in tasks for h in f["hidden"]
                        for n in f["seq"]) if names is None or c.name in names]


def plan(tasks=None) -> list[dict]:
    rows = []
    for c in cells(tasks):
        cfg = twin_config(c.task, c.hidden, c.seq_len)
        rows.append({"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "run": c.run(0)[:-3], "arc_params": arc_params(c.task, c.hidden, c.seq_len), "tga_params": tga_params(cfg),
                     "d_model": cfg.d_model, "n_heads": cfg.n_heads, "mlp_dim": cfg.mlp_dim})
    return rows


def train_one(job: tuple[str, int, int, int, str, str, int, int]) -> str:
    """Train one (cell config, seed); skipped if its checkpoint exists. Returns the run directory."""
    task, h, n, seed, runs_dir, device, threads, steps = job
    torch.set_num_threads(threads)
    c = Cell(task, h, n)
    run_dir = Path(runs_dir) / c.run(seed, steps)
    if (run_dir / "checkpoint.pt").exists():
        return str(run_dir)
    tc = TrainConfig(**{**ZOO_TRAIN, "steps": steps}, eval_every=max(500, steps // 32), seed=seed, data_seed=seed, device=device)
    train(c.config, tc, run_dir, verbose=False)
    return str(run_dir)


def train_grid(tasks=None, *, names=None, steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS, workers: int = 8,
               threads: int = 2, runs_dir: str = "runs", device: str = "cpu") -> None:
    jobs, seen = [], set()
    for c in cells(tasks, names):
        for s in range(seeds):
            if c.run(s, steps) not in seen:
                seen.add(c.run(s, steps))
                jobs.append((c.task, c.hidden, c.seq_len, s, runs_dir, device, threads, steps))
    jobs.sort(key=lambda j: -tga_params(twin_config(j[0], j[1], j[2])))  # big ones first
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def select_best(tasks=None, *, names=None, steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS, runs_dir: str = "runs",
                n_eval: int = 200_000) -> list[dict]:
    """Evaluate every seed of every cell on one fixed set; the best (accuracy, or lowest RMSE) is the twin."""
    rows = []
    for c in cells(tasks, names):
        evals = []
        for s in range(seeds):
            ck = Path(runs_dir) / c.run(s, steps) / "checkpoint.pt"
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
                     "best_seed": best[0], "run": c.run(best[0], steps), "steps": steps,
                     "metric": "rmse" if scalar else "accuracy",
                     "by_seed": {s: (e["rmse"] if scalar else e["accuracy"]) for s, e in evals}})
    return rows


ZOO_CIRCUITS = "data/summary/zoo_circuits"


def circuit_one(job: tuple[str, str, int, str]) -> str:
    """Trace one twin's unit circuit into <out_dir>/<run>.json (skipped if present)."""
    run, runs_dir, threads, out_dir = job
    torch.set_num_threads(threads)
    out = Path(out_dir) / f"{run}.json"
    if out.exists():
        return str(out)
    from .unit_graph import circuit_report

    model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    g = circuit_report(model, cfg)
    g["run"] = run
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g) + "\n")
    return str(out)


def circuit_grid(select_path: str = "data/summary/zoo_select.json", *, workers: int = 8, threads: int = 1,
                 runs_dir: str = "runs") -> None:
    """Trace the unit circuit of every seed of every selected cell (cells that share a config share its runs)."""
    sel = json.loads(Path(select_path).read_text())
    jobs = sorted({(Cell(r["task"], r["hidden"], r["seq_len"]).run(int(s), r.get("steps")), runs_dir, threads, ZOO_CIRCUITS)
                   for r in sel for s in r["by_seed"]})
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(circuit_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


ZOO_PROGRAMS = "data/summary/zoo_programs"


def decompile_one(job: tuple[str, str, int, str, bool]) -> str:
    """Decompile one twin seed into <out_dir>/<run>.py (the program) and <run>.json (its report); a seed
    already decompiled is kept unless `redo`."""
    run, runs_dir, threads, out_dir, redo = job
    torch.set_num_threads(threads)
    out = Path(out_dir) / f"{run}.json"
    if out.exists() and not redo:
        return str(out)
    from .decompile import decompile

    model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    d = decompile(model, cfg.task, cfg.seq_len)
    out.parent.mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{run}.py").write_text(d.source())
    out.write_text(json.dumps({"run": run, **d.to_dict()}) + "\n")
    return str(out)


def decompile_grid(select_path: str = "data/summary/zoo_select.json", *, tasks=None, workers: int = 8, threads: int = 1,
                   runs_dir: str = "runs", out_dir: str = ZOO_PROGRAMS, redo: bool = False) -> None:
    """Decompile every seed of every selected cell (cells that share a config share its runs). Seeds
    already decompiled are skipped unless `redo`."""
    sel = json.loads(Path(select_path).read_text())
    jobs = sorted({(Cell(r["task"], r["hidden"], r["seq_len"]).run(int(s), r.get("steps")), runs_dir, threads, out_dir, redo)
                   for r in sel for s in r["by_seed"] if tasks is None or r["task"] in tasks})
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(decompile_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def round_trip_one(job: tuple) -> dict:
    """Compile one decompiled program and compare the compiled model with the program and with the
    network it came from, on 65,536 fresh inputs. A program whose tables hold more than
    `max_table_rows` rows in all is not compiled: each row costs the compiled model units, and such
    tables come from weak seeds whose decompile is itself a lookup."""
    from .compile import CompileError, agreement, compile_program, run_chunked
    from .program import Program
    from .tasks import get_task, sample_batch, step_generator

    path, runs_dir, threads, max_table_rows = job
    torch.set_num_threads(threads)
    t0 = time.time()
    r = json.loads(Path(path).read_text())
    prog = Program.from_dict(r["program"])
    row = {"run": r["run"], "fidelity": r["fidelity"], "program_vs_network": round(r["agreement"], 4)}
    rows = sum(t.count(":") for t in set(re.findall(r"\{[^{}]*\}", prog.source())))  # each table once
    if rows > max_table_rows:
        return {**row, "compiled": False, "why": f"tables of {rows} rows"}
    try:
        m = compile_program(prog)
    except CompileError as e:
        return {**row, "compiled": False, "why": str(e)}
    net, cfg, _ = load_checkpoint(str(Path(runs_dir) / r["run"] / "checkpoint.pt"), device="cpu")
    x, _ = sample_batch(cfg.task, cfg.seq_len, 65_536, generator=step_generator(40_000, 0))
    p, c = prog.run(x), run_chunked(m, x)
    if get_task(cfg.task).task_type == "dist":
        vs_prog = float((c.argmax(-1) == p).float().mean())
    else:
        vs_prog = 1.0 - float(((c[:, 0] - p) ** 2).mean().sqrt() / p.std())
    mc = m.cfg
    return {**row, "compiled": True, "compiled_vs_program": round(vs_prog, 4),
            "compiled_vs_network": round(agreement(m, net, cfg.task, cfg.seq_len), 4),
            "compiled_size": {"d_model": mc.d_model, "n_layers": mc.n_layers, "n_heads": mc.n_heads,
                              "mlp_dim": mc.mlp_dim, "params": sum(q.numel() for q in m.parameters())},
            "seconds": round(time.time() - t0, 1)}


def round_trip_grid(programs_dir: str = ZOO_PROGRAMS, runs_dir: str = "runs",
                    out: str = "data/summary/zoo_round_trip.json", workers: int = 8, threads: int = 1,
                    max_table_rows: int = 2048) -> list[dict]:
    """Compile every decompiled program back into a TGA model and compare it with the network it came
    from (and with the program). A program the compiler cannot build is recorded with the reason."""
    jobs = [(str(f), runs_dir, threads, max_table_rows) for f in sorted(Path(programs_dir).glob("*.json"))]
    ctx = torch.multiprocessing.get_context("spawn")
    rows = []
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(round_trip_one, jobs), 1):
            rows.append(r)
            print(f"[{i}/{len(jobs)}] {r['run']} {r.get('seconds', '-')}s", flush=True)
    rows.sort(key=lambda r: r["run"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    return rows


# ---------------------------------------------------------------- export for the Hugging Face model repo
def export(select_path: str = "data/summary/zoo_select.json", out: str = "export/tga-algzoo", runs_dir: str = "runs") -> list[dict]:
    """Write the model repo. Per cell, `cell.json` (ARC's numbers, every seed's score, the best seed) and one
    folder per seed, `seed<k>/`, with weights (safetensors), config and unit circuit (JSON and diagram)."""
    from safetensors.torch import save_file

    from .figures import circuit_title, draw_circuit, zoo_figures

    arc = json.loads(Path("data/summary/arc_zoo_reference.json").read_text())["cells"]
    rows = []
    for sel in json.loads(Path(select_path).read_text()):
        cell, c = sel["cell"], Cell(sel["task"], sel["hidden"], sel["seq_len"])
        path = f"{sel['task']}/h{sel['hidden']}_n{sel['seq_len']}"
        d = Path(out) / path
        seeds = []
        for s in sorted(int(k) for k in sel["by_seed"]):
            run = c.run(s)
            model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
            sd = d / f"seed{s}"
            sd.mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(sd / "model.safetensors"))
            value = sel["by_seed"][str(s)]
            (sd / "config.json").write_text(json.dumps({
                "cell": cell, "task": sel["task"], "seed": s, "best": s == sel["best_seed"], "params": count_parameters(model),
                "model_config": cfg.to_dict(), "train": {**ZOO_TRAIN, "seed": s, "data_seed": s},
                sel["metric"]: value}, indent=2) + "\n")
            g = json.loads((Path(ZOO_CIRCUITS) / f"{run}.json").read_text())
            (sd / "circuit.json").write_text(json.dumps(g) + "\n")
            draw_circuit(g, sd / "circuit.png", circuit_title(f"{cell}, seed {s}", g))
            prog = None
            pj = Path(ZOO_PROGRAMS) / f"{run}.json"
            if pj.exists():
                pr = json.loads(pj.read_text())
                (sd / "program.json").write_text(json.dumps(pr, indent=1) + "\n")
                (sd / "program.py").write_text((Path(ZOO_PROGRAMS) / f"{run}.py").read_text())
                prog = {"fidelity": pr["fidelity"], "agreement": round(pr["agreement"], 4)}
            seeds.append({"seed": s, "metric_value": value, "circuit_units": len(g["nodes"]), "units": g["n_units"],
                          "circuit_agree": g["circuit_agree"], "program": prog, "path": f"{path}/seed{s}"})
        meta = {"cell": cell, "task": sel["task"], "arc_hidden_size": sel["hidden"], "seq_len": sel["seq_len"],
                "arc_params": arc_params(sel["task"], sel["hidden"], sel["seq_len"]), "params": tga_params(c.config),
                "model_config": c.config.to_dict(), "run": c.run(0)[:-3], "train": dict(ZOO_TRAIN),
                "metric": sel["metric"], "arc_metric": arc.get(cell), "best_seed": sel["best_seed"],
                "seeds": [{k: v for k, v in e.items() if k != "path"} for e in seeds]}
        (d / "cell.json").write_text(json.dumps(meta, indent=2) + "\n")
        best = next(e for e in seeds if e["seed"] == sel["best_seed"])
        rows.append({**meta, "metric_value": best["metric_value"], "circuit_units": best["circuit_units"], "units": best["units"],
                     "program": best["program"], "path": path, "seeds": seeds})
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
- alg-zoo
---

# TGA AlgZoo twins

Parameter-matched **Triply Gated Attention (TGA) + SwiGLU** twins of the {n_cells} models in ARC's
[AlgZoo](https://github.com/alignment-research-center/alg-zoo), every seed published with its unit
circuit (the QK channels, OV units and MLP units it needs, and the causal edges between them) and
its decompiled program: plain Python, read automatically off the network's weights and activations.

AlgZoo is a set of tiny models on algorithmic tasks (`2nd_argmax`, `argmedian`, `median`,
`longest_cycle`), trained by ARC as targets for mechanistic interpretability and estimation: ReLU
RNNs for the first three, two-layer attention-only transformers for `longest_cycle`, over a grid of
hidden size × sequence length. For every cell of that grid this repository holds a two-layer TGA
model on the same task and sequence length, with the parameter count closest to ARC's model (in log
ratio), reading out at its last token as ARC's models do, trained from {seeds} seeds. Every seed is
here, and the cell's twin is its best seed (highest accuracy, or lowest RMSE for `median`).
Neighbouring cells that map to the same TGA config share its runs. Training is not data-matched:
these twins see {n_seq} sequences each ({steps:,} steps × {batch:,}), where ARC's models see 2^30.

TGA puts SiLU on queries and keys, normalizes them, and gates each head's output with a sigmoid, so
attention scores and writes sit in a privileged basis: each query-key channel adds its own term to
the score, and each gated value channel writes on its own. The code is in
[stdlogits/tga-algzoo-experiment](https://github.com/stdlogits/tga-algzoo-experiment).

![twins beside ARC's models](figures/zoo_vs_arc.png)

ARC's numbers are read from the text labels of the charts in their repository (accuracy, or RMSE
for `median`, rounded as they show it). Some small cells have no TGA twin as small as ARC's model,
since a two-layer TGA model with attention needs about 64 parameters at least; those are marked in
the figure and the table.

{glance}

## Circuits

Each seed's circuit is found by mean ablation over its units: per-channel QK score terms, gated OV
units and SwiGLU MLP units. Starting from the least important, units are replaced by their mean
over inputs while the network's answers survive ({keep:.0%} agreement, or for `median`
1 − RMSE / sd of the output). An edge from one unit to another is scored by path patching inside the
circuit: the target's read on one side (query or key, value or gate, gate or up) sees the source's
write replaced by its mean, and the edge's weight is how much agreement falls. Each node in
`circuit.png` plots what the unit does by token group (rank, or for `longest_cycle` the cycle a
node's walk reaches) and by the network's answer.

## Programs

Each seed is also decompiled, with no one looking at it, into a short program in plain Python
(`program.py`), read off the network sublayer by sublayer with no hypothesis about its task: each
head becomes a pointer, a count or a mean over the keys a predicate (or the largest score) selects,
each MLP a class variable, and the readout a function of a few variables. The decompiler's report,
how much of each sublayer's units its variables explain, follows the program as comments, and
`program.json` holds both. A program is labeled **exact** when it matches the network on at least
99.99% of inputs (for `median`, 1 − RMSE / sd), **behavioral** at 99%, and **approximate** below;
soft attention heads, which spread their weight over keys rather than choosing some, are the usual
reason for the last.
[docs/decompile.md](https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/decompile.md)
reads the programs.

## Cells

| Cell | Task | ARC hidden | n | ARC params | Twin params | Twin (best seed) | Seeds | ARC | Circuit units (best seed) | Program (best seed) | Folder |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
"""


def _at_least_arc(r: dict) -> bool:
    """The twin's best seed matches or beats ARC's model, compared at the precision ARC's charts show."""
    if r["metric"] == "rmse":
        return round(r["metric_value"], 3) <= r["arc_metric"]
    return round(100 * r["metric_value"], 1) >= round(100 * r["arc_metric"], 1)


def _glance(rows: list[dict]) -> str:
    L = ["| Task | Cells | Twin ≥ ARC | of them param-matched (≤ 1.25×) | Median circuit (units kept of all) | Programs: exact / behavioral / approximate |",
         "|---|---:|---:|---:|---:|---:|"]
    for task in FAMILIES:
        R = [r for r in rows if r["task"] == task]
        if not R:
            continue
        pm = [r for r in R if r["params"] <= 1.25 * r["arc_params"]]
        kept = sorted(e["circuit_units"] / e["units"] for r in R for e in r["seeds"])
        runs = {e["path"].split("/")[-1] + r["run"]: e for r in R for e in r["seeds"]}  # a config's seeds once
        fid = [e["program"]["fidelity"] for e in runs.values() if e.get("program")]
        progs = " / ".join(str(fid.count(f)) for f in ("exact", "behavioral", "approximate")) if fid else "–"
        L.append(f"| `{task}` | {len(R)} | {sum(map(_at_least_arc, R))} | {sum(map(_at_least_arc, pm))} of {len(pm)} | "
                 f"{kept[len(kept) // 2]:.0%} | {progs} |")
    return ("At a glance (twin ≥ ARC: the best seed matches or beats ARC's model at the precision ARC shows; "
            "circuits over every seed; programs over every seed, once per config):\n\n" + "\n".join(L))


CARD_TAIL = """
## Files

Each cell folder `<task>/h<hidden>_n<n>/` holds `cell.json` (ARC's numbers, the model config,
every seed's score and circuit size, and the best seed) and one folder per seed, `seed<k>/`, with:

- `model.safetensors`, `config.json`: weights, model config, training seed and score.
- `circuit.json`, `circuit.png`: the seed's unit circuit, with each unit's profile by token group
  and by answer. `circuit.json` also records how sharply the readout points at the answer, and how
  many answers change when a token may not attend to itself in layer 0.
- `program.py`, `program.json`: the seed's decompiled program, its label, and its report.

## Use

```bash
pip install git+https://github.com/stdlogits/tga-algzoo-experiment
```

```python
from huggingface_hub import snapshot_download
from tga_algzoo.zoo import load_twin

path = snapshot_download("stdlogits/tga-algzoo", allow_patterns="2nd_argmax/h16_n10/*")
model, cfg = load_twin(f"{path}/2nd_argmax/h16_n10")          # the best seed
model, cfg = load_twin(f"{path}/2nd_argmax/h16_n10", seed=2)  # any other
```

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Twins, circuit tracer, decompiler,
compiler and cards by a9lim and treetowntree (Standard Logits), with Claude.
"""


def card(rows: list[dict], out: str | Path) -> str:
    def m(r, v):
        if v is None:
            return "–"
        return f"{v:.4f}" if r["metric"] == "rmse" else f"{100 * v:.1f}%"

    def prog(r):
        p = r.get("program")
        return f"{p['fidelity']}, {100 * p['agreement']:.1f}%" if p else "–"

    order = {t: i for i, t in enumerate(FAMILIES)}
    lines = []
    for r in sorted(rows, key=lambda r: (order[r["task"]], r["arc_hidden_size"], r["seq_len"])):
        over = " ▲" if r["params"] > 1.25 * r["arc_params"] else ""
        vals = [e["metric_value"] for e in r["seeds"]]
        spread = f"{m(r, min(vals))}–{m(r, max(vals))}" if len(vals) > 1 else "–"
        lines.append(f"| `{r['cell']}` | {r['task']} | {r['arc_hidden_size']} | {r['seq_len']} | {r['arc_params']:,} | "
                     f"{r['params']:,}{over} | {m(r, r['metric_value'])} (seed {r['best_seed']}) | {spread} | {m(r, r['arc_metric'])} | "
                     f"{r['circuit_units']} of {r['units']} | {prog(r)} | [{r['path']}]({r['path']}) |")
    import inspect

    from .unit_graph import circuit_report

    keep = inspect.signature(circuit_report).parameters["keep"].default
    text = CARD_HEAD.format(glance=_glance(rows), n_cells=len(rows), seeds=SEEDS, n_seq=f"{ZOO_TRAIN['steps'] * ZOO_TRAIN['batch_size'] / 1e6:.1f}M",
                            steps=ZOO_TRAIN["steps"], batch=ZOO_TRAIN["batch_size"], keep=keep)
    text += "\n".join(lines) + ("\n\nSeeds: the range of the metric over the cell's seeds. "
                                "▲ twin has more than 1.25× ARC's parameters.\n") + CARD_TAIL
    Path(out, "README.md").write_text(text)
    return text
