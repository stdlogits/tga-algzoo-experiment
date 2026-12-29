"""The census: small TGA models trained on tasks chosen to show how a trained model computes each
kind of thing shrdlu can say.

Each entry is a task at one length and vocabulary, with the shrdlu question it bears on; each is
trained at two widths (`s`: d 8, `l`: d 32, both with 2 heads) from 3 seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .batched import train_batched
from .arch import ModelConfig
from tga_algzoo.runtime import ETAOIN_DOC, parse_eval_dtype, run_device_pool, worker_device
from .train import TrainConfig, train

WIDTHS = {"s": {"d_model": 8, "n_heads": 2, "mlp_dim": 16}, "l": {"d_model": 32, "n_heads": 2, "mlp_dim": 64}}
SEEDS = 3
BATCH_SIZE_BY_READOUT = {"last": 2048, "all": 1024}
TRAIN = {
    "steps": 6_000,
    "batch_size": 1024,
    "lr": 1.5e-3,
    "cooldown_z_loss": 1e-5,
    "eval_every": 1500,
    "eval_samples": 8192,
}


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
        if self.arch in ("hybrid", "bgdn", "bkda", "khybrid"):
            return ModelConfig(task=self.task, seq_len=self.n, arch=self.arch, n_layers=self.layers,
                               input_range=self.vocab, causal=True, pos_embed=False, **WIDTHS[width])
        return ModelConfig(task=self.task, seq_len=self.n, arch=self.arch, n_layers=self.layers,
                           input_range=self.vocab, causal=self.causal, **WIDTHS[width])

    def run(self, width: str, seed: int) -> str:
        return f"{self.name}_{width}_s{seed}"

    def export_path(self, width: str) -> str:
        """Uniform HF repo folder path: `<task>/h<d>_n<n>[_v<vocab>][_L<layers>][_c]`
        for primary arms (`btga`, `hybrid`), and `<arch>/<task>/...` for parallel arms (`khybrid`, etc.)."""
        d = WIDTHS[width]["d_model"]
        v = "" if self.vocab is None else f"_v{self.vocab}"
        L = "" if self.layers == 2 else f"_L{self.layers}"
        c = "_c" if (self.arch == "btga" and self.causal) else ""
        base = f"{self.task}/h{d}_n{self.n}{v}{L}{c}"
        if self.arch in ("btga", "hybrid"):
            return base
        return f"{self.arch}/{base}"


_HYBRID_ENTRIES: list[Entry] = [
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
]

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
    2: _HYBRID_ENTRIES,
    3: [
        # khybrid (bKDA + bTGA NoPE) parallel arm mirroring Batch 2 task-for-task
        Entry(
            e.task,
            e.n,
            e.question.replace("hybrid:", "khybrid:", 1),
            vocab=e.vocab,
            layers=e.layers,
            causal=e.causal,
            arch="khybrid",
        )
        for e in _HYBRID_ENTRIES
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


def train_one(job: tuple[str, str, tuple[int, ...], str, bool, str, str]) -> str:
    """Train all missing seeds for one (entry, width) (batched on MPS/CUDA, sequential on CPU)."""
    entry_name, width, seeds, runs_dir, compile_flag, compile_mode, amp_dtype = job
    dev = worker_device("cpu")
    e = find_entry(f"{entry_name}_{width}_s0")
    missing: list[tuple[int, Path]] = []
    for s in seeds:
        rd = Path(runs_dir) / e.run(width, s)
        if not (rd / "checkpoint.pt").exists():
            missing.append((s, rd))
    if not missing:
        return f"{entry_name}_{width} (all {len(seeds)} exist)"
    cfg = e.config(width)
    base_kwargs = {
        **TRAIN,
        "batch_size": BATCH_SIZE_BY_READOUT.get(cfg.readout, TRAIN["batch_size"]),
        "device": dev,
        "compile": compile_flag,
        "compile_mode": compile_mode,
        "amp_dtype": amp_dtype,
    }
    if len(missing) > 1 and (dev.startswith(("mps", "cuda")) or cfg.d_model <= 16):
        m_seeds = [s for s, _ in missing]
        m_dirs = [rd for _, rd in missing]
        tc = TrainConfig(**base_kwargs)
        outs = train_batched(cfg, m_seeds, tc, m_dirs, compile_mode=compile_mode, verbose=False)
        ms = [o["eval_metrics"] for o in outs]
        key = "accuracy" if "accuracy" in ms[0] else "rmse"
        vals = "/".join(f"{m[key]:.3f}" for m in ms)
        return f"{entry_name}_{width} x{len(m_seeds)} [{dev}, batched] {key} {vals}"
    outs = []
    for s, rd in missing:
        tc = TrainConfig(**base_kwargs, seed=s, data_seed=s)
        outs.append(train(cfg, tc, rd, verbose=False))
    ms = [o["eval_metrics"] for o in outs]
    key = "accuracy" if "accuracy" in ms[0] else "rmse"
    vals = "/".join(f"{m[key]:.3f}" for m in ms)
    return f"{entry_name}_{width} x{len(missing)} [{dev}] {key} {vals}"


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
    amp_dtype: str = "none",
    skip_zoo_overlaps: bool = False,
) -> None:
    """Train every run of the given batches (grouped by entry+width so GPU workers batch all seeds)."""
    from .zoo import cells as zoo_cells, run_heterogeneous_pool

    zoo_paths = {f"{c.task}/h{c.hidden}_n{c.seq_len}" for c in zoo_cells()} if skip_zoo_overlaps else set()
    seed_tuple = tuple(range(SEEDS))
    jobs = [
        (e.name, w, seed_tuple, runs_dir, compile, compile_mode, amp_dtype)
        for e in entries(batches)
        for w in WIDTHS
        if e.export_path(w) not in zoo_paths
    ]
    # Sort heaviest first (d=32 hybrid longest sequences -> d=32 btga -> d=8 hybrid -> d=8 btga)
    # so GPU workers pull from the heavy front and CPU workers pull from the light back.
    def _job_weight(j: tuple) -> tuple:
        e = find_entry(f"{j[0]}_{j[1]}_s0")
        return (j[1] != "l", e.arch not in ("hybrid", "khybrid", "bgdn", "bkda"), -e.layers, -e.n)

    jobs.sort(key=_job_weight)
    devices = ["cuda"] * cuda + ["mps"] * mps + ["cpu"] * cpu
    run_heterogeneous_pool(
        train_one,
        jobs,
        devices=devices,
        threads=threads,
        on_result=lambda i, n, r: print(f"[{i}/{n}] {r}", flush=True),
    )


# ------------------------------------------------------------------------------------- export


def _export_seed_one(job: tuple[str, str, int, str, str, int, str]) -> dict:
    """Export one census seed into `<out>/<task>/h<d>_n<n>[_L<L>]/seed<k>/` (resumable)."""
    import json
    import numpy as np
    from safetensors.torch import save_file

    from tga_algzoo.etaoin import asm, frame, simplify
    from . import figures
    from tga_algzoo.analysis import unit_graph
    from .arch import count_parameters
    from .train import load_checkpoint

    entry_name, width, seed, runs_dir, out_dir, threads, eval_dtype_str = job
    torch.set_num_threads(threads)
    dev = worker_device("cpu")
    eval_dt = parse_eval_dtype(eval_dtype_str)
    e = find_entry(f"{entry_name}_{width}_s0")
    slug = entry_name.removeprefix("census_")
    rel_path = e.export_path(width)
    cell_label = rel_path.replace("/", "_")
    run = e.run(width, seed)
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
        meta = json.loads((sd / "config.json").read_text())
        g = json.loads((sd / "circuit.json").read_text())
        sr = g.get("simplify") or {}
        metric = "rmse" if "rmse" in meta else "accuracy"
        return {
            "entry": entry_name,
            "slug": slug,
            "width": width,
            "seed": seed,
            "run": run,
            "metric": metric,
            "metric_value": meta[metric],
            "params": meta["params"],
            "raw_units": sr.get("raw", {}).get("units", g["n_units"]),
            "simplified_units": sr.get("simplified", {}).get("units", len(g["nodes"])),
            "circuit_units": len(g["nodes"]),
            "circuit_kl": g.get("circuit_kl"),
            "circuit_tail_kl": g.get("circuit_tail_kl"),
            "circuit_score": g.get("circuit_score"),
            "kl": sr.get("kl", g.get("kl")),
            "tail_kl": sr.get("tail_kl", g.get("tail_kl")),
            "score": sr.get("score", g.get("score")),
            "path": f"{rel_path}/seed{seed}",
            "cached": True,
        }

    ck_path = Path(runs_dir) / run / "checkpoint.pt"
    model, cfg, payload = load_checkpoint(str(ck_path), device="cpu")
    eval_m = payload.get("eval_metrics", {})
    metric = "rmse" if "rmse" in eval_m else "accuracy"
    metric_val = float(eval_m[metric])
    n_params = count_parameters(model)

    raw_required = ("model.safetensors", "config.json", "model.etaoin")
    was_raw_cached = all((sd / f).exists() for f in raw_required)

    sd.mkdir(parents=True, exist_ok=True)
    if not (sd / "model.safetensors").exists():
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(sd / "model.safetensors"))

    raw_lst = asm.disassemble(model, np.eye(cfg.d_model))
    if not (sd / "model.etaoin").exists():
        (sd / "model.etaoin").write_text(
            f"; {rel_path}, seed {seed}, in etaoin ({ETAOIN_DOC})\n"
            + frame.disassembly(model, dtype=eval_dt or torch.float32, device=dev)
        )

    x_cal = frame.inputs(cfg, simplify.default_cal_samples(cfg))
    try:
        simp = simplify.simplify(raw_lst, x_cal, scalar=(cfg.task_type == "scalar"), dtype=eval_dt, device=dev)
        g = unit_graph.circuit_report(simp, cfg, raw_listing=raw_lst, dtype=eval_dt, device=dev)
    except NotImplementedError:
        # Architectures without RelP/simplify support (e.g. bkda/khybrid) export weights,
        # canonical-frame listing, and config now, and upgrade in place once RelP lands.
        raw_units = int(simplify.listing_stats(raw_lst)["units"])
        if not (sd / "config.json").exists():
            (sd / "config.json").write_text(
                json.dumps(
                    {
                        "cell": cell_label,
                        "entry": entry_name,
                        "slug": slug,
                        "task": e.task,
                        "arch": e.arch,
                        "width": width,
                        "seed": seed,
                        "params": n_params,
                        "model_config": cfg.to_dict(),
                        "train": payload.get("train_config", {**TRAIN, "seed": seed, "data_seed": seed}),
                        metric: metric_val,
                    },
                    indent=2,
                )
                + "\n"
            )
        return {
            "entry": entry_name,
            "slug": slug,
            "width": width,
            "seed": seed,
            "run": run,
            "metric": metric,
            "metric_value": metric_val,
            "params": n_params,
            "raw_units": raw_units,
            "simplified_units": None,
            "circuit_units": None,
            "circuit_kl": None,
            "circuit_tail_kl": None,
            "circuit_score": None,
            "kl": None,
            "tail_kl": None,
            "score": None,
            "path": f"{rel_path}/seed{seed}",
            "cached": was_raw_cached,
        }

    g["run"] = run
    (sd / "simplified.etaoin").write_text(
        f"; {rel_path}, seed {seed}, simplified etaoin ({ETAOIN_DOC})\n"
        + simp.text(x_cal, dtype=eval_dt or torch.float32, device=dev)
    )
    (sd / "circuit.json").write_text(json.dumps(g) + "\n")
    figures.draw_circuit(g, sd / "circuit.png", figures.circuit_title(f"{cell_label}, seed {seed}", g))
    (sd / "config.json").write_text(
        json.dumps(
            {
                "cell": cell_label,
                "entry": entry_name,
                "slug": slug,
                "task": e.task,
                "arch": e.arch,
                "width": width,
                "seed": seed,
                "params": n_params,
                "model_config": cfg.to_dict(),
                "train": payload.get("train_config", {**TRAIN, "seed": seed, "data_seed": seed}),
                metric: metric_val,
            },
            indent=2,
        )
        + "\n"
    )
    return {
        "entry": entry_name,
        "slug": slug,
        "width": width,
        "seed": seed,
        "run": run,
        "metric": metric,
        "metric_value": metric_val,
        "params": n_params,
        "raw_units": simp.report["raw"]["units"],
        "simplified_units": simp.report["simplified"]["units"],
        "circuit_units": len(g["nodes"]),
        "circuit_kl": g.get("circuit_kl"),
        "circuit_tail_kl": g.get("circuit_tail_kl"),
        "circuit_score": g.get("circuit_score"),
        "kl": simp.report.get("kl"),
        "tail_kl": simp.report.get("tail_kl"),
        "score": simp.report.get("score"),
        "path": f"{rel_path}/seed{seed}",
        "cached": False,
    }


def export(
    batches=None,
    *,
    out: str = "export/tga-algzoo",
    runs_dir: str = "runs",
    workers: int = 5,
    cuda: int = 0,
    mps: int = 0,
    threads: int = 1,
    dtype: str = "fp32",
    skip_zoo_overlaps: bool = True,
) -> list[dict]:
    """Export trained census models into the uniform top-level layout `<out>/<task>/h<d>_n<n>[_L<L>]/`
    (weights, raw & simplified etaoin, simplify report, circuit JSON & PNG, `cell.json`) in parallel.

    By default skips the 7 `(task, h, n)` configs already covered by 5-seed AlgZoo cells.
    """
    import json

    from .zoo import cells as zoo_cells

    zoo_paths = {f"{c.task}/h{c.hidden}_n{c.seq_len}" for c in zoo_cells()} if skip_zoo_overlaps else set()
    es = entries(batches)
    jobs = [
        (e.name, w, s, runs_dir, out, threads, dtype)
        for e in es
        for w in WIDTHS
        if e.export_path(w) not in zoo_paths
        for s in range(SEEDS)
        if (Path(runs_dir) / e.run(w, s) / "checkpoint.pt").exists()
    ]
    # Run heaviest (d=32, L=3) first so parallel workers balance cleanly.
    jobs.sort(key=lambda j: (j[1] != "l", -find_entry(f"{j[0]}_{j[1]}_s0").layers))

    def _fmt_row(row: dict) -> str:
        if row["cached"]:
            return "cached"
        if row.get("simplified_units") is None:
            return f"{row['raw_units']}u (raw)"
        if row.get("circuit_score") is not None:
            fid = f"score={row['circuit_score']:.3f}"
        elif row.get("circuit_kl") is not None:
            fid = f"kl={row['circuit_kl']:.4f}"
        else:
            fid = ""
        return f"{row['raw_units']}->{row['simplified_units']}u" + (f", {fid}" if fid else "")

    devices = (["cuda"] * cuda + ["mps"] * mps + ["cpu"] * workers) if (cuda > 0 or mps > 0) else None
    seed_rows = run_device_pool(
        _export_seed_one,
        jobs,
        devices=devices,
        workers=workers,
        threads=threads,
        on_result=lambda i, n, row: print(
            f"[{i}/{n}] {row['path']} ({_fmt_row(row)})",
            flush=True,
        ),
    )

    by_group: dict[tuple[str, str], list[dict]] = {}
    for r in seed_rows:
        by_group.setdefault((r["entry"], r["width"]), []).append(r)

    summary_rows: list[dict] = []
    for e in es:
        slug = e.name.removeprefix("census_")
        for w in WIDTHS:
            rel_path = e.export_path(w)
            if rel_path in zoo_paths:
                continue
            rows = sorted(by_group.get((e.name, w), []), key=lambda r: r["seed"])
            if not rows:
                continue
            metric = rows[0]["metric"]
            best = min(rows, key=(lambda r: r["metric_value"]) if metric == "rmse" else (lambda r: -r["metric_value"]))
            for r in rows:
                cfg_p = Path(out) / rel_path / f"seed{r['seed']}" / "config.json"
                doc = json.loads(cfg_p.read_text())
                doc["best"] = r["seed"] == best["seed"]
                cfg_p.write_text(json.dumps(doc, indent=2) + "\n")
            meta = {
                "cell": rel_path.replace("/", "_"),
                "entry": e.name,
                "slug": slug,
                "task": e.task,
                "arch": e.arch,
                "d_model": WIDTHS[w]["d_model"],
                "seq_len": e.n,
                "layers": e.layers,
                "vocab": e.vocab,
                "question": e.question,
                "width": w,
                "params": best["params"],
                "model_config": e.config(w).to_dict(),
                "metric": metric,
                "best_seed": best["seed"],
                "metric_value": best["metric_value"],
                "raw_units": best["raw_units"],
                "simplified_units": best["simplified_units"],
                "circuit_units": best["circuit_units"],
                "path": rel_path,
                "seeds": [
                    {k: v for k, v in r.items() if k not in ("entry", "slug", "width", "cached")}
                    for r in rows
                ],
            }
            group_dir = Path(out) / rel_path
            group_dir.mkdir(parents=True, exist_ok=True)
            (group_dir / "cell.json").write_text(json.dumps(meta, indent=2) + "\n")
            summary_rows.append(meta)

    Path(out).mkdir(parents=True, exist_ok=True)
    idx_path = Path(out) / "census_index.json"
    if batches is not None and idx_path.exists():
        existing = json.loads(idx_path.read_text())
        merged = {r["path"]: r for r in existing}
        for r in summary_rows:
            merged[r["path"]] = r
        idx_path.write_text(json.dumps(list(merged.values()), indent=2) + "\n")
    else:
        idx_path.write_text(json.dumps(summary_rows, indent=2) + "\n")
    if (Path(out) / "index.json").exists():
        from .zoo import refresh_card

        refresh_card(out)
    return summary_rows
