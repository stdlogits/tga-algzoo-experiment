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
from dataclasses import dataclass
from pathlib import Path

import torch

from .batched import train_batched
from .models import ModelConfig, build_model, count_parameters
from .train import TrainConfig, evaluate, load_checkpoint, train

FAMILIES: dict[str, dict] = {
    "2nd_argmax": {"hidden": (2, 3, 4, 5, 6, 8, 16, 32), "seq": (2, 3, 4, 5, 6, 8, 10), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "argmedian": {"hidden": (2, 4, 8, 16, 32), "seq": (3, 5, 7, 11), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "median": {"hidden": (2, 4, 8, 16, 32), "seq": (2, 3, 5, 10), "arc_arch": "ReLU RNN", "arch": "hybrid"},
    "longest_cycle": {"hidden": (2, 3, 4, 6, 8), "seq": (3, 4, 5, 6), "arc_arch": "attention-only transformer", "arch": "btga"},
}
HYBRID_FAMILIES: tuple[str, ...] = ("2nd_argmax", "argmedian", "median")
SEEDS = 5
ZOO_TRAIN = {"steps": 10_000, "batch_size": 2048, "lr": 1e-3, "eval_every": 2500, "eval_samples": 4096}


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
    extra = {"causal": True, "pos_embed": False} if arch in ("hybrid", "bgdn") else {}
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
    default_tasks = HYBRID_FAMILIES if (tasks is None and arch == "hybrid") else tuple(FAMILIES)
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


_ZOO_DEVICE = "cpu"


def _init_zoo_worker(devices, threads: int) -> None:
    global _ZOO_DEVICE
    _ZOO_DEVICE = devices.get()
    torch.set_num_threads(threads)


def train_one(job: tuple[str, int, int, tuple[int, ...], str, str | None, int, int, str, bool, str]) -> str:
    """Train all missing seeds for one cell config (batched on MPS/CUDA, sequential on CPU)."""
    task, h, n, seeds, runs_dir, device, threads, steps, arch, compile_flag, compile_mode = job
    if device is not None:
        torch.set_num_threads(threads)
    dev = _ZOO_DEVICE if device is None else device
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
    }
    if len(missing) > 1 and dev in ("mps", "cuda"):
        m_seeds = [s for s, _ in missing]
        m_dirs = [rd for _, rd in missing]
        tc = TrainConfig(**base_kwargs)
        train_batched(c.config, m_seeds, tc, m_dirs, compile_mode=compile_mode, verbose=False)
        return f"{c.run(m_seeds[0], steps)[:-3]} x{len(m_seeds)} [{dev}, batched]"
    for s, rd in missing:
        tc = TrainConfig(**base_kwargs, seed=s, data_seed=s)
        train(c.config, tc, rd, verbose=False)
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
    runs_dir: str = "runs",
    device: str = "cpu",
    compile: bool = False,
    compile_mode: str = "default",
) -> None:
    jobs, seen = [], set()
    dev_arg = None if mps > 0 else device
    seed_tuple = tuple(range(seeds))
    for c in cells(tasks, names, arch=arch):
        base_run = c.run(0, steps)[:-3]
        if base_run not in seen:
            seen.add(base_run)
            jobs.append(
                (c.task, c.hidden, c.seq_len, seed_tuple, runs_dir, dev_arg, threads, steps,
                 c.resolved_arch, compile, compile_mode)
            )
    jobs.sort(key=lambda j: -tga_params(twin_config(j[0], j[1], j[2], arch=j[8])))  # big ones first
    ctx = torch.multiprocessing.get_context("spawn")
    if mps > 0:
        with ctx.Manager() as mgr:
            devices = mgr.Queue()
            for d in ["mps"] * mps + [device] * workers:
                devices.put(d)
            with ctx.Pool(mps + workers, initializer=_init_zoo_worker, initargs=(devices, threads)) as pool:
                for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
                    print(f"[{i}/{len(jobs)}] {r}", flush=True)
    else:
        with ctx.Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
                print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def select_best(tasks=None, *, names=None, arch: str = "auto", steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS,
                runs_dir: str = "runs", n_eval: int = 200_000) -> list[dict]:
    """Evaluate every seed of every cell on one fixed set; the best (accuracy, or lowest RMSE) is the twin."""
    rows = []
    for c in cells(tasks, names, arch=arch):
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
        rows.append({"cell": c.name, "arch": c.resolved_arch, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "best_seed": best[0], "run": c.run(best[0], steps), "steps": steps,
                     "metric": "rmse" if scalar else "accuracy",
                     "by_seed": {s: (e["rmse"] if scalar else e["accuracy"]) for s, e in evals}})
    return rows


ZOO_CIRCUITS = "data/summary/zoo_circuits"
ZOO_SIMPLIFIED = "data/summary/zoo_simplified"
ETAOIN_DOC = "https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/etaoin.md"


def circuit_one(job: tuple[str, str, int, str]) -> str:
    """Simplify one twin and trace its unit circuit into `<out_dir>/<run>.json` + simplified listing."""
    run, runs_dir, threads, out_dir = job
    torch.set_num_threads(threads)
    out = Path(out_dir) / f"{run}.json"
    simp_dir = Path(ZOO_SIMPLIFIED)
    simp_etaoin = simp_dir / f"{run}.etaoin"
    simp_json = simp_dir / f"{run}.json"
    if out.exists() and simp_etaoin.exists() and simp_json.exists():
        return str(out)
    import numpy as np

    from . import frame, simplify
    from .asm import disassemble
    from .unit_graph import circuit_report

    model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    raw_lst = disassemble(model, np.eye(cfg.d_model))
    x_cal = frame.inputs(cfg, 2048)
    simp = simplify.simplify(raw_lst, x_cal, scalar=(cfg.task_type == "scalar"))
    g = circuit_report(simp, cfg, raw_listing=raw_lst)
    g["run"] = run
    out.parent.mkdir(parents=True, exist_ok=True)
    simp_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g) + "\n")
    simp_etaoin.write_text(simp.text(x_cal))
    simp_json.write_text(json.dumps(simp.report, indent=2) + "\n")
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


# ---------------------------------------------------------------- export for the Hugging Face model repo
def export(select_path: str = "data/summary/zoo_select.json", out: str = "export/tga-algzoo", runs_dir: str = "runs") -> list[dict]:
    """Write the model repo. Per cell, `cell.json` (ARC's numbers, every seed's score, the best seed) and one
    folder per seed, `seed<k>/`, with weights (safetensors), config, unit circuit (JSON and diagram)
    and etaoin listing."""
    from safetensors.torch import save_file

    from .figures import circuit_title, draw_circuit, zoo_figures
    from .frame import disassembly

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
            (sd / "model.etaoin").write_text(f"; {cell}, seed {s}, in etaoin ({ETAOIN_DOC})\n" + disassembly(model))
            simp_src = Path(ZOO_SIMPLIFIED) / f"{run}.etaoin"
            simp_rep = Path(ZOO_SIMPLIFIED) / f"{run}.json"
            if simp_src.exists():
                (sd / "simplified.etaoin").write_text(
                    f"; {cell}, seed {s}, simplified etaoin ({ETAOIN_DOC})\n" + simp_src.read_text()
                )
            if simp_rep.exists():
                (sd / "simplify.json").write_text(simp_rep.read_text())
            seeds.append({"seed": s, "metric_value": value, "circuit_units": len(g["nodes"]), "units": g["n_units"],
                          "circuit_agree": g["circuit_agree"], "path": f"{path}/seed{s}"})
        meta = {"cell": cell, "task": sel["task"], "arc_hidden_size": sel["hidden"], "seq_len": sel["seq_len"],
                "arc_params": arc_params(sel["task"], sel["hidden"], sel["seq_len"]), "params": tga_params(c.config),
                "model_config": c.config.to_dict(), "run": c.run(0)[:-3], "train": dict(ZOO_TRAIN),
                "metric": sel["metric"], "arc_metric": arc.get(cell), "best_seed": sel["best_seed"],
                "seeds": [{k: v for k, v in e.items() if k != "path"} for e in seeds]}
        (d / "cell.json").write_text(json.dumps(meta, indent=2) + "\n")
        best = next(e for e in seeds if e["seed"] == sel["best_seed"])
        rows.append({**meta, "metric_value": best["metric_value"], "circuit_units": best["circuit_units"], "units": best["units"],
                     "path": path, "seeds": seeds})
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
circuit: the QK channels, OV units and MLP units it needs, and the causal edges between them.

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

## Listings

Every seed is also written out as `model.etaoin`, in
[etaoin](https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/etaoin.md), an assembly
language for TGA in s-expressions: one form per QK channel, OV unit and MLP unit, each of its reads
and writes a sum of residual slots. The residual is written in a canonical frame, the rotation that
makes every writer's write energy and every reader's read matrix as diagonal as possible at once,
and a comment line per slot names the writers and readers that hold the most of theirs there. A
listing is exact: assembled, it gives the seed's model back to float32 rounding.

## Cells

| Cell | Task | ARC hidden | n | ARC params | Twin params | Twin (best seed) | Seeds | ARC | Circuit units (best seed) | Folder |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
"""


def _at_least_arc(r: dict) -> bool:
    """The twin's best seed matches or beats ARC's model, compared at the precision ARC's charts show."""
    if r["metric"] == "rmse":
        return round(r["metric_value"], 3) <= r["arc_metric"]
    return round(100 * r["metric_value"], 1) >= round(100 * r["arc_metric"], 1)


def _glance(rows: list[dict]) -> str:
    L = ["| Task | Cells | Twin ≥ ARC | of them param-matched (≤ 1.25×) | Median circuit (units kept of all) |",
         "|---|---:|---:|---:|---:|"]
    for task in FAMILIES:
        R = [r for r in rows if r["task"] == task]
        if not R:
            continue
        pm = [r for r in R if r["params"] <= 1.25 * r["arc_params"]]
        kept = sorted(e["circuit_units"] / e["units"] for r in R for e in r["seeds"])
        L.append(f"| `{task}` | {len(R)} | {sum(map(_at_least_arc, R))} | {sum(map(_at_least_arc, pm))} of {len(pm)} | "
                 f"{kept[len(kept) // 2]:.0%} |")
    return ("At a glance (twin ≥ ARC: the best seed matches or beats ARC's model at the precision ARC shows; "
            "circuits over every seed):\n\n" + "\n".join(L))


CARD_TAIL = """
## Files

Each cell folder `<task>/h<hidden>_n<n>/` holds `cell.json` (ARC's numbers, the model config,
every seed's score and circuit size, and the best seed) and one folder per seed, `seed<k>/`, with:

- `model.safetensors`, `config.json`: weights, model config, training seed and score.
- `circuit.json`, `circuit.png`: the seed's unit circuit, with each unit's profile by token group
  and by answer. `circuit.json` also records how sharply the readout points at the answer, and how
  many answers change when a token may not attend to itself in layer 0.
- `model.etaoin`: the seed's etaoin listing, in the canonical frame with each slot commented.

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

from tga_algzoo.asm import assemble, parse

text = open(f"{path}/2nd_argmax/h16_n10/seed2/model.etaoin").read()
model = assemble(parse(text), "2nd_argmax")                    # the same seed, from its listing
```

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Twins, circuit tracer, etaoin and
cards by a9lim and treetowntree (Standard Logits).
"""


def card(rows: list[dict], out: str | Path) -> str:
    def m(r, v):
        if v is None:
            return "–"
        return f"{v:.4f}" if r["metric"] == "rmse" else f"{100 * v:.1f}%"

    order = {t: i for i, t in enumerate(FAMILIES)}
    lines = []
    for r in sorted(rows, key=lambda r: (order[r["task"]], r["arc_hidden_size"], r["seq_len"])):
        over = " ▲" if r["params"] > 1.25 * r["arc_params"] else ""
        vals = [e["metric_value"] for e in r["seeds"]]
        spread = f"{m(r, min(vals))}–{m(r, max(vals))}" if len(vals) > 1 else "–"
        lines.append(f"| `{r['cell']}` | {r['task']} | {r['arc_hidden_size']} | {r['seq_len']} | {r['arc_params']:,} | "
                     f"{r['params']:,}{over} | {m(r, r['metric_value'])} (seed {r['best_seed']}) | {spread} | {m(r, r['arc_metric'])} | "
                     f"{r['circuit_units']} of {r['units']} | [{r['path']}]({r['path']}) |")
    import inspect

    from .unit_graph import circuit_report

    keep = inspect.signature(circuit_report).parameters["keep"].default
    text = CARD_HEAD.format(glance=_glance(rows), n_cells=len(rows), seeds=SEEDS, n_seq=f"{ZOO_TRAIN['steps'] * ZOO_TRAIN['batch_size'] / 1e6:.1f}M",
                            steps=ZOO_TRAIN["steps"], batch=ZOO_TRAIN["batch_size"], keep=keep)
    text += "\n".join(lines) + ("\n\nSeeds: the range of the metric over the cell's seeds. "
                                "▲ twin has more than 1.25× ARC's parameters.\n") + CARD_TAIL
    Path(out, "README.md").write_text(text)
    return text
