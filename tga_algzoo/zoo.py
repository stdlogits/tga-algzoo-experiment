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

import dataclasses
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
# How a twin reads out: from its EOT token (the grid's twins), from its last value token (no EOT), or
# from an EOT token that value tokens may not attend to. The name is a suffix on runs and summaries.
READOUTS = {"eot": "", "none": "_noeot", "hidden": "_eothid"}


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
    readout: str = "eot"

    @property
    def name(self) -> str:
        return f"zoo_{self.task}_h{self.hidden}_n{self.seq_len}"

    @property
    def config(self) -> ModelConfig:
        """The twin's config. Other readouts keep the EOT twin's shape (d, heads, MLP width)."""
        c = twin_config(self.task, self.hidden, self.seq_len)
        if self.readout == "none":
            return dataclasses.replace(c, eot_token=False)
        return dataclasses.replace(c, eot_hidden=True) if self.readout == "hidden" else c

    def run(self, seed: int, steps: int | None = None) -> str:
        """Run name, keyed by the twin's config: cells that share a config share its runs. A training
        length other than the grid's adds `_t<steps>`."""
        c = self.config
        t = "" if steps in (None, ZOO_TRAIN["steps"]) else f"_t{steps}"
        return f"zoo_{self.task}_n{self.seq_len}_d{c.d_model}_h{c.n_heads}_m{c.mlp_dim}{t}{READOUTS[self.readout]}_s{seed}"


def cells(tasks=None, names=None, readout: str = "eot") -> list[Cell]:
    return [c for c in (Cell(t, h, n, readout) for t, f in FAMILIES.items() if tasks is None or t in tasks for h in f["hidden"]
                        for n in f["seq"]) if names is None or c.name in names]


def summary_dir_for(steps: int | None, readout: str = "eot") -> str:
    return (ZOO_SUMMARY if steps in (None, ZOO_TRAIN["steps"]) else f"{ZOO_SUMMARY}_t{steps}") + READOUTS[readout]


def plan(tasks=None) -> list[dict]:
    rows = []
    for c in cells(tasks):
        cfg = twin_config(c.task, c.hidden, c.seq_len)
        rows.append({"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len,
                     "run": c.run(0)[:-3], "arc_params": arc_params(c.task, c.hidden, c.seq_len), "tga_params": tga_params(cfg),
                     "d_model": cfg.d_model, "n_heads": cfg.n_heads, "mlp_dim": cfg.mlp_dim})
    return rows


def train_one(job: tuple[str, int, int, int, str, str, int, int, str]) -> str:
    """Train one (cell config, seed); skipped if its checkpoint exists. Returns the run directory."""
    task, h, n, seed, runs_dir, device, threads, steps, readout = job
    torch.set_num_threads(threads)
    c = Cell(task, h, n, readout)
    run_dir = Path(runs_dir) / c.run(seed, steps)
    if (run_dir / "checkpoint.pt").exists():
        return str(run_dir)
    tc = TrainConfig(**{**ZOO_TRAIN, "steps": steps}, eval_every=max(500, steps // 32), seed=seed, data_seed=seed, device=device)
    train(c.config, tc, run_dir, verbose=False)
    return str(run_dir)


def train_grid(tasks=None, *, names=None, steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS, workers: int = 8,
               threads: int = 2, runs_dir: str = "runs", device: str = "cpu", readout: str = "eot") -> None:
    jobs, seen = [], set()
    for c in cells(tasks, names, readout):
        for s in range(seeds):
            if c.run(s, steps) not in seen:
                seen.add(c.run(s, steps))
                jobs.append((c.task, c.hidden, c.seq_len, s, runs_dir, device, threads, steps, readout))
    jobs.sort(key=lambda j: -tga_params(twin_config(j[0], j[1], j[2])))  # big ones first
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def select_best(tasks=None, *, names=None, steps: int = ZOO_TRAIN["steps"], seeds: int = SEEDS, runs_dir: str = "runs",
                n_eval: int = 200_000, readout: str = "eot") -> list[dict]:
    """Evaluate every seed of every cell on one fixed set; the best (accuracy, or lowest RMSE) is the twin."""
    rows = []
    for c in cells(tasks, names, readout):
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
                     "best_seed": best[0], "run": c.run(best[0], steps), "steps": steps, "readout": readout,
                     "metric": "rmse" if scalar else "accuracy",
                     "by_seed": {s: (e["rmse"] if scalar else e["accuracy"]) for s, e in evals}})
    return rows


def _curve(run_dir: Path, metric: str, batch: int) -> list[list[float]]:
    """[[sequences seen, eval metric], ...] from a run's metrics log (evals on 16,384 fresh inputs)."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return [[r["step"] * batch, r[f"eval_{metric}"]] for r in rows if f"eval_{metric}" in r]


def compare_lengths(names, steps: int, *, runs_dir: str = "runs", seeds: int = SEEDS) -> list[dict]:
    """The grid's runs beside longer ones of the same cells: every seed's final score (200,000 inputs),
    decompile depth and training curve, with ARC's number."""
    arc = json.loads(Path("data/summary/arc_zoo_reference.json").read_text())["cells"]
    lengths = (ZOO_TRAIN["steps"], steps)
    sel = {L: {r["cell"]: r for r in select_best(names=names, steps=L, seeds=seeds, runs_dir=runs_dir)} for L in lengths}
    rows = []
    for c in cells(names=names):
        row = {"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len, "params": tga_params(c.config),
               "arc_params": arc_params(c.task, c.hidden, c.seq_len), "arc_metric": arc.get(c.name),
               "metric": sel[lengths[0]][c.name]["metric"], "by_length": {}}
        for L in lengths:
            seeds_ = {}
            for s, v in sel[L][c.name]["by_seed"].items():
                run = c.run(int(s), L)
                summ = Path(summary_dir_for(L)) / f"{run}.json"
                d = depth_of(json.loads(summ.read_text())) if summ.exists() else None
                seeds_[s] = {"metric_value": v, "level": d and d["level"], "depth": d and d["depth"],
                             "curve": _curve(Path(runs_dir) / run, row["metric"], ZOO_TRAIN["batch_size"])}
            row["by_length"][str(L)] = {"sequences": L * ZOO_TRAIN["batch_size"], "best_seed": sel[L][c.name]["best_seed"], "seeds": seeds_}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- decompile depth
DEPTHS = ("network only", "position-free layer 0", "token states", "pointer or one-hop state", "ridge", "closed form")
AGREE_MIN = 0.97  # a step counts if it agrees with the network on at least this share of inputs (pointer tasks, longest_cycle)


def depth_of(rep: dict) -> dict:
    """The deepest decompile step that stays faithful to the network, and its fidelity.

    Pointer tasks: agreement with the network's answers >= AGREE_MIN. `median`: RMSE against the
    network <= the network's own RMSE clipped to [0.01, 0.05]. `longest_cycle`: the one-hop state
    (i, f(i), f(f(i)), predecessor set), else the fewest context numbers per head, at >= AGREE_MIN.
    """
    if rep["task"] == "longest_cycle":
        fs = {"+".join(s["features"]): s["agree"] for s in rep["feature_states"]}
        if fs["i+f+f2+preds"] >= AGREE_MIN:
            return {"level": 3, "depth": "one-hop state (i, f(i), f(f(i)), predecessors)", "fidelity": fs["i+f+f2+preds"]}
        for k, a in enumerate(rep["context_agree"]):
            if a >= AGREE_MIN:
                return {"level": 2, "depth": f"token states, {k} context number(s) per head", "fidelity": a}
        return {"level": 0, "depth": "network only", "fidelity": None}
    if rep["task"] == "median":
        tol = min(max(rep["network_rmse"], 0.01), 0.05)
        ok = lambda d: d is not None and d["rmse_vs_network"] <= tol
        p = rep["pointer"]
        steps = [(5, "closed form", rep.get("closed_form", {}).get("soft")), (4, "ridge", rep.get("ridge", {}).get("soft")),
                 (3, "soft pointer", p["soft_pointer_readout_query"]), (2, "token states", p["state_readout"]),
                 (1, "position-free layer 0", rep["position_free_l0"])]
        for level, name, d in steps:
            if ok(d):
                return {"level": level, "depth": name, "fidelity": d["rmse_vs_network"], "fidelity_kind": "rmse_vs_network"}
        return {"level": 0, "depth": "network only", "fidelity": None}
    ok = lambda d: d is not None and d["agree"] >= AGREE_MIN
    steps = [(5, "closed form", rep.get("closed_form")), (4, "ridge", rep.get("ridge")), (3, "pointer program", rep["pointer"]),
             (1, "position-free layer 0", rep["position_free_l0"])]
    for level, name, d in steps:
        if ok(d):
            return {"level": level, "depth": name, "fidelity": d["agree"], "fidelity_kind": "agree"}
    return {"level": 0, "depth": "network only", "fidelity": None}


ZOO_CIRCUITS = "data/summary/zoo_circuits"
ZOO_SUMMARY = "data/summary/zoo"


def decompile_one(job: tuple[str, str, int, str]) -> str:
    """Decompile one twin run into <summary_dir>/<run>.json (skipped if present)."""
    run, runs_dir, threads, summary_dir = job
    torch.set_num_threads(threads)
    out = Path(summary_dir) / f"{run}.json"
    if out.exists():
        return str(out)
    from .decompile import decompile_report
    from .decompile_graph import decompile_graph_report

    model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
    try:
        if cfg.task == "longest_cycle":
            rep = decompile_graph_report(model, cfg)
        else:
            rep = decompile_report(model, cfg, n_eval=100_000, n_fit=60_000, fit_steps=2000, units=False)
        rep.update(depth_of(rep))
    except Exception as e:  # recorded, so the cell shows as not decompiled rather than vanishing
        rep = {"task": cfg.task, "seq_len": cfg.seq_len, "error": repr(e), "level": 0, "depth": "network only", "fidelity": None}
    rep["run"] = run
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    return str(out)


def decompile_grid(select_path: str = "data/summary/zoo_select.json", *, workers: int = 8, threads: int = 2,
                   runs_dir: str = "runs") -> None:
    """Decompile every seed of every selected cell into the summary folder for its training length."""
    sel = json.loads(Path(select_path).read_text())
    ro = lambda r: r.get("readout", "eot")  # noqa: E731
    jobs = sorted({(Cell(r["task"], r["hidden"], r["seq_len"], ro(r)).run(int(s), r.get("steps")), runs_dir, threads,
                    summary_dir_for(r.get("steps"), ro(r))) for r in sel for s in r["by_seed"]})
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(decompile_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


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


def circuit_grid(min_level: int = 4, *, readout: str = "eot", workers: int = 8, threads: int = 1, runs_dir: str = "runs") -> None:
    """Trace the unit circuit of every decompiled seed at depth >= min_level (grid length)."""
    summary_dir, out_dir = summary_dir_for(None, readout), ZOO_CIRCUITS + READOUTS[readout]
    jobs = sorted((p.stem, runs_dir, threads, out_dir) for p in Path(summary_dir).glob("*.json")
                  if json.loads(p.read_text()).get("level", 0) >= min_level)
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(circuit_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


# ---------------------------------------------------------------- export for the Hugging Face model repo
def _signed(v: float) -> str:
    return f"- {-v:.4f}" if v < 0 else f"+ {v:.4f}"


def _program_text(cell: str, rep: dict) -> tuple[str, str | None]:
    """A human-readable program at the depth reached, and standalone Python when a closed form exists."""
    t, d = rep["task"], rep.get("depth", "network only")
    lines = [f"# {cell}", "", f"Task `{t}`, n = {rep['seq_len']}. Decompile depth: **{d}**."]
    py = None
    if "error" in rep:
        lines += ["", f"The decompile raised `{rep['error']}`; the network stands as it is."]
    elif t == "longest_cycle":
        fs = {"+".join(s["features"]): s["agree"] for s in rep["feature_states"]}
        lines += ["", f"Checked on all {rep['n_inputs']:,} inputs; network accuracy {rep['network_acc']:.4f}.", "",
                  "Agreement with the network when each node's layer-0 state is replaced by the mean over nodes that share",
                  "these features:", "",
                  "Layer 0, per node i, keeps:", "",
                  f"- (i, f(i)) alone: {fs['i+f']:.4f}",
                  f"- (i, f(i), f(f(i))): {fs['i+f+f2']:.4f}",
                  f"- (i, f(i), f(f(i)), in-degree): {fs['i+f+f2+indeg']:.4f}",
                  f"- (i, f(i), f(f(i)), predecessor set): {fs['i+f+f2+preds']:.4f}",
                  "", "Context numbers per layer-0 head, agreement for k = 0..: " + ", ".join(f"{a:.4f}" for a in rep["context_agree"]),
                  "", "Layer 0 heads, attention mass by relation (relations overlap, so a head's masses can sum past 1):"]
        for h in rep["l0_heads"]:
            lines.append(f"- head {h['head']}: " + ", ".join(f"{k} {v:.2f}" for k, v in h["mass_by_relation"].items()))
        rd = rep.get("readout")
        if rd:
            cb = rd["cycle_class_bag"]
            lo = "–" if cb["agree_long"] is None else f"{cb['agree_long']:.4f}"
            lines += ["", "Layer 1 reads a bag of node states at the readout token. A node's local cycle class is 1 if f(i) = i,",
                      "2 if f(f(i)) = i, 3 if f(f(i)) is a predecessor of i, else 0. The local rule answers the largest class",
                      "seen, or 4 if there is none.", "",
                      f"- local rule: accuracy {rd['local_rule']['acc']:.4f}, agrees with the network {rd['local_rule']['agree']:.4f}",
                      f"- layer-1 keys and values replaced by their means per local cycle class: agreement {cb['agree_short']:.4f} "
                      f"where the longest cycle is <= 3, {lo} where it is >= 4 ({rd['long_share']:.1%} of inputs)",
                      f"- all layer-1 attention uniform: agreement {rd['uniform_attention_agree']:.4f}"]
    else:
        k = rep["k"]
        scalar = t == "median"
        net = f"network RMSE {rep['network_rmse']:.4f}" if scalar else f"network accuracy {rep['network_acc']:.4f}"
        fmt = (lambda s: f"RMSE vs network {s['rmse_vs_network']:.4f}") if scalar else (lambda s: f"agreement {s['agree']:.4f}")
        lines += ["", f"Checked on {rep['n_eval']:,} random inputs; {net}.", "", "The ladder:", "",
                  f"1. Layer 0 averaged over positions: {fmt(rep['position_free_l0'])}",
                  "2. Context numbers kept per layer-0 head: " + ", ".join(str(c["numbers_kept"]) for c in rep["context"]),
                  f"3. Pointer head {rep['pointer']['head']}, top-{k} of its score over token states: {fmt(rep['pointer'])}"]
        if scalar:
            lines += [f"   - readout rebuilt from token states: {fmt(rep['pointer']['state_readout'])}",
                      f"   - soft pointer, y = sum_i softmax(score)_i x_i: {fmt(rep['pointer']['soft_pointer_readout_query'])}"]
        ans = "the token with the smallest |z|" if k == 1 else f"the {k} tokens with the smallest |z|"
        if rep.get("ridge", {}).get("form") == "units":
            r, prm = rep["ridge"], rep["ridge"]["params"]
            u = ", ".join(r["inputs"])
            lines += [f"4. Unit ridge over u = ({u}), {r['units']} unit(s), answer = {ans}: {fmt(r.get('soft', r) if scalar else r)}",
                      "   (c0, c1, ... are the context numbers of step 2, in the order of the heads; held-out agreement by number of units: "
                      + ", ".join(f"{K} {a:.4f}" for K, a in r["held_out_agree_by_units"].items()) + ")", "", "```",
                      "z = " + " ".join(f"{_signed(v)} {nm}" for v, nm in zip(prm["lin"], r["inputs"])) + f" {_signed(prm['beta'])}"
                      + "".join(f"\n    {_signed(a_)} silu(" + " ".join(f"{_signed(v)} {nm}" for v, nm in zip(w_, r["inputs"]))
                                + f" {_signed(b_)})" for a_, w_, b_ in zip(prm["a"], prm["W"], prm["b"])),
                      (f"y = sum_i softmax(-{r['soft']['lambda']:.4f} z^2)_i x_i" if scalar else f"answer = {ans}"), "```"]
        elif "ridge" in rep:
            r = rep["ridge"]
            lines.append(f"4. Ridge: z = c - ({r['alpha']:.4f} x {_signed(r['beta'])}), answer = {ans}: {fmt(r.get('soft', r) if scalar else r)}")
            cf = rep["closed_form"]
            p = cf["params"]
            lines += [f"5. Closed form (R^2 {cf['r2_vs_network_z']:.3f} against the network's z): {fmt(cf.get('soft', cf) if scalar else cf)}", "",
                      "```", "z_i = sum_j w_ij psi_ij / sum_j w_ij,   d_ij = x_j - x_i",
                      f"log w_ij = {p['kappa']:.4f} exp(-(d_ij - {p['mu']:.4f})^2 / (2 * {p['sig']:.4f}^2))    (j != i)",
                      f"psi_ij   = {p['A']:.4f} tanh(d_ij / {p['tau']:.4f}) {_signed(p['B'])} d_ij {_signed(p['C'])}   (j != i)",
                      f"log w_ii = {p['ls']:.4f},   psi_ii = {p['ps']:.4f}",
                      (f"y = sum_i softmax(-{cf['soft']['lambda']:.4f} z^2)_i x_i" if scalar else f"answer = {ans}"),
                      "```"]
            soft = f"\n    w = np.exp(-{cf['soft']['lambda']!r} * z**2)\n    return (w * x).sum(-1) / w.sum(-1)" if scalar else \
                f"\n    return np.argsort(np.abs(z), axis=-1)[..., :{k}]"
            py = (f'"""{cell}: the closed-form program (decompile depth: {d}). x has shape [..., {rep["seq_len"]}]."""\n'
                  "import numpy as np\n\n"
                  f"P = {json.dumps(p, indent=4)}\n\n\n"
                  "def z(x):\n"
                  "    x = np.asarray(x, dtype=np.float64)\n"
                  "    d = x[..., None, :] - x[..., :, None]  # d[..., i, j] = x_j - x_i\n"
                  "    eye = np.eye(x.shape[-1], dtype=bool)\n"
                  "    logw = np.where(eye, P['ls'], P['kappa'] * np.exp(-(d - P['mu']) ** 2 / (2 * P['sig'] ** 2)))\n"
                  "    psi = np.where(eye, P['ps'], P['A'] * np.tanh(d / P['tau']) + P['B'] * d + P['C'])\n"
                  "    w = np.exp(logw - logw.max(-1, keepdims=True))\n"
                  "    return (w * psi).sum(-1) / w.sum(-1)\n\n\n"
                  "def answer(x):\n"
                  "    z_ = z(x)" + (soft.replace("z**2", "z_**2") if scalar else soft.replace("np.abs(z)", "np.abs(z_)")) + "\n")
    return "\n".join(lines) + "\n", py


def export(select_path: str = "data/summary/zoo_select.json", out: str = "export/tga-algzoo", runs_dir: str = "runs",
           summary_dir: str = ZOO_SUMMARY) -> list[dict]:
    """Write the model repo. Per cell, `cell.json` (ARC's numbers, every seed's score, the best seed) and one
    folder per seed, `seed<k>/`, with weights (safetensors), config, decompile summary, program and, where traced, circuit."""
    from safetensors.torch import save_file

    arc = json.loads(Path("data/summary/arc_zoo_reference.json").read_text())["cells"]
    rows = []
    for sel in json.loads(Path(select_path).read_text()):
        cell, c = sel["cell"], Cell(sel["task"], sel["hidden"], sel["seq_len"])
        path = f"{sel['task']}/h{sel['hidden']}_n{sel['seq_len']}"
        d = Path(out) / path
        seeds = []
        for s in sorted(int(k) for k in sel["by_seed"]):
            run = c.run(s)
            rep = json.loads((Path(summary_dir) / f"{run}.json").read_text())
            model, cfg, _ = load_checkpoint(str(Path(runs_dir) / run / "checkpoint.pt"), device="cpu")
            sd = d / f"seed{s}"
            sd.mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(sd / "model.safetensors"))
            value = sel["by_seed"][str(s)]
            (sd / "config.json").write_text(json.dumps({
                "cell": cell, "task": sel["task"], "seed": s, "best": s == sel["best_seed"], "params": count_parameters(model),
                "model_config": cfg.to_dict(), "train": {**ZOO_TRAIN, "seed": s, "data_seed": s},
                sel["metric"]: value}, indent=2) + "\n")
            (sd / "decompile.json").write_text(json.dumps(rep, indent=2) + "\n")
            text, py = _program_text(f"{cell}, seed {s}", rep)
            (sd / "program.md").write_text(text)
            if py:
                (sd / "program.py").write_text(py)
            circ = Path(ZOO_CIRCUITS) / f"{run}.json"
            if circ.exists():
                from .figures import circuit_title, draw_circuit

                g = json.loads(circ.read_text())
                (sd / "circuit.json").write_text(json.dumps(g) + "\n")
                draw_circuit(g, sd / "circuit.png", circuit_title(f"{cell}, seed {s}", g))
            seeds.append({"seed": s, "metric_value": value, "level": rep.get("level", 0), "depth": rep.get("depth", "network only"),
                          "fidelity": rep.get("fidelity"), "path": f"{path}/seed{s}"})
        meta = {"cell": cell, "task": sel["task"], "arc_hidden_size": sel["hidden"], "seq_len": sel["seq_len"],
                "arc_params": arc_params(sel["task"], sel["hidden"], sel["seq_len"]), "params": tga_params(c.config),
                "model_config": c.config.to_dict(), "run": c.run(0)[:-3], "train": dict(ZOO_TRAIN),
                "metric": sel["metric"], "arc_metric": arc.get(cell), "best_seed": sel["best_seed"],
                "seeds": [{k: v for k, v in e.items() if k != "path"} for e in seeds]}
        (d / "cell.json").write_text(json.dumps(meta, indent=2) + "\n")
        best = next(e for e in seeds if e["seed"] == sel["best_seed"])
        rows.append({**meta, "metric_value": best["metric_value"], "level": best["level"], "depth": best["depth"],
                     "fidelity": best["fidelity"], "path": path, "seeds": seeds})
    (Path(out) / "index.json").write_text(json.dumps(rows, indent=2) + "\n")
    from .figures import zoo_figures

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
[AlgZoo](https://github.com/alignment-research-center/alg-zoo), each published with a symbolic
translation and the agreement that checks it against the network.

AlgZoo is a set of tiny models on algorithmic tasks (`2nd_argmax`, `argmedian`, `median`,
`longest_cycle`), trained by ARC as targets for mechanistic interpretability and estimation: ReLU
RNNs for the first three, two-layer attention-only transformers for `longest_cycle`, over a grid of
hidden size × sequence length. For every cell of that grid this repository holds a two-layer TGA
model on the same task and sequence length, with the parameter count closest to ARC's model (in log
ratio) and a readout token, trained from {seeds} seeds. Every seed is here, each with its own decompile,
and the cell's twin is its best seed (highest accuracy, or lowest RMSE for `median`). Neighbouring cells
that map to the same TGA config share its runs. Training is not data-matched: these twins see
{n_seq} sequences each ({steps:,} steps × {batch:,}), where ARC's models see 2^30.

TGA puts SiLU on queries and keys, normalizes them, and gates each head's output with a sigmoid, so
attention scores and writes sit in a privileged basis. The code, the decompiler and the findings
behind these cards are in
[stdlogits/tga-algzoo-experiment](https://github.com/stdlogits/tga-algzoo-experiment)
(`docs/findings.md`, sections 4, 5, 7 and 8).

## Decompile depth

Each twin is decompiled down a ladder of stand-ins, each simpler than the one before, and each
checked against the network's own answers (random inputs for the pointer tasks; every input for
`longest_cycle`). A cell's depth is the deepest step that stays faithful: agreement with the network
of at least {agree:.0%}, or for `median` an RMSE against the network no larger than the network's
own error, clipped to between 0.01 and 0.05.

| Depth | Step | What replaces the network |
|---:|---|---|
| 5 | closed form | a nine-number formula over token values (`program.py`, standalone numpy) |
| 4 | ridge | each token reduces to one number z: z = c − (αx + β) for one context number c, or a few SiLU units over (x, c) for more; answer = argmin \\|z\\| |
| 3 | pointer / one-hop state | the readout as a pointer over reduced token states (`median`: a soft pointer); for `longest_cycle`, each node's layer-0 state reduced to (i, f(i), f(f(i)), predecessor set) |
| 2 | token states | each token's layer-0 output reduced to a few context numbers per head |
| 1 | position-free layer 0 | layer 0's q, k, v and gate averaged over positions |
| 0 | network only | nothing simpler stays faithful |

![decompile depth by cell](figures/zoo_depth.png)

![twins beside ARC's models](figures/zoo_vs_arc.png)

ARC's numbers are read from the text labels of the charts in their repository (accuracy, or RMSE
for `median`, rounded as they show it). Some small cells have no TGA twin as small as ARC's model,
since a two-layer TGA model with attention needs about 64 parameters at least; those are marked in
the figures and the table.

{glance}

## Cells

| Cell | Task | ARC hidden | n | ARC params | Twin params | Twin (best seed) | Seeds | ARC | Depth (seeds as deep) | Fidelity | Folder |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
"""

def _at_least_arc(r: dict) -> bool:
    """The twin's best seed matches or beats ARC's model, compared at the precision ARC's charts show."""
    if r["metric"] == "rmse":
        return round(r["metric_value"], 3) <= r["arc_metric"]
    return round(100 * r["metric_value"], 1) >= round(100 * r["arc_metric"], 1)


def _glance(rows: list[dict]) -> str:
    L = ["| Task | Cells | Twin ≥ ARC | of them param-matched (≤ 1.25×) | Best seed at depth ≥ 4 | Some seed at depth ≥ 4 |",
         "|---|---:|---:|---:|---:|---:|"]
    for task in FAMILIES:
        R = [r for r in rows if r["task"] == task]
        if not R:
            continue
        pm = [r for r in R if r["params"] <= 1.25 * r["arc_params"]]
        L.append(f"| `{task}` | {len(R)} | {sum(map(_at_least_arc, R))} | {sum(map(_at_least_arc, pm))} of {len(pm)} | "
                 f"{sum(r['level'] >= 4 for r in R)} | {sum(max(s['level'] for s in r['seeds']) >= 4 for r in R)} |")
    return ("At a glance (twin ≥ ARC: the best seed matches or beats ARC's model at the precision ARC shows; "
            "`longest_cycle` stops at depth 3):\n\n" + "\n".join(L) + "\n\nAt matched size the twins trail ARC's RNNs most around 70–130 "
            "parameters: `2nd_argmax` at hidden size 6–8 with n ≥ 4 (up to 49 points) and `argmedian` at hidden size 8. "
            "They also trail on `median` wherever ARC's model is near exact. At matched size they lead most on `argmedian` "
            "at hidden size 16–32 with n ≥ 7 (up to 45 points). Where the smallest twin is larger than ARC's model (▲), "
            "it leads by up to 52 points.")


CARD_TAIL = """
## Files

Each cell folder `<task>/h<hidden>_n<n>/` holds `cell.json` (ARC's numbers, the model config,
every seed's score and decompile depth, and the best seed) and one folder per seed, `seed<k>/`, with:

- `model.safetensors`, `config.json`: weights, model config, training seed and score.
- `decompile.json`: the full decompile report.
- `program.md`: the decompile ladder for that seed in words and numbers.
- `program.py`: the closed-form program, where the seed reaches depth 5.
- `circuit.json`, `circuit.png`: the unit circuit, where the seed reaches depth 4 or 5. These are the QK
  channels, OV units and MLP units that greedy mean ablation keeps, with causal edges between them
  from path patching. `circuit.json` also records how sharply the readout points at the answer, and
  how many answers change when layer 0 may not attend to the readout token.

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

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Twins, decompiler and cards by
a9lim and treetowntree (Standard Logits), with Claude.
"""


def card(rows: list[dict], out: str | Path) -> str:
    def m(r, v):
        if v is None:
            return "–"
        return f"{v:.4f}" if r["metric"] == "rmse" else f"{100 * v:.1f}%"

    def fid(r):
        f = r["fidelity"]
        return "–" if f is None else (f"RMSE {f:.4f}" if r["task"] == "median" else f"{100 * f:.2f}%")

    order = {t: i for i, t in enumerate(FAMILIES)}
    lines = []
    for r in sorted(rows, key=lambda r: (order[r["task"]], r["arc_hidden_size"], r["seq_len"])):
        over = " ▲" if r["params"] > 1.25 * r["arc_params"] else ""
        vals = [e["metric_value"] for e in r["seeds"]]
        spread = f"{m(r, min(vals))}–{m(r, max(vals))}" if len(vals) > 1 else "–"
        deep = sum(e["level"] >= r["level"] for e in r["seeds"])
        lines.append(f"| `{r['cell']}` | {r['task']} | {r['arc_hidden_size']} | {r['seq_len']} | {r['arc_params']:,} | "
                     f"{r['params']:,}{over} | {m(r, r['metric_value'])} (seed {r['best_seed']}) | {spread} | {m(r, r['arc_metric'])} | "
                     f"{r['depth']} ({deep}/{len(vals)}) | {fid(r)} | [{r['path']}]({r['path']}) |")
    text = CARD_HEAD.format(glance=_glance(rows), n_cells=len(rows), seeds=SEEDS, n_seq=f"{ZOO_TRAIN['steps'] * ZOO_TRAIN['batch_size'] / 1e6:.1f}M",
                            steps=ZOO_TRAIN["steps"], batch=ZOO_TRAIN["batch_size"], agree=AGREE_MIN)
    text += "\n".join(lines) + ("\n\nSeeds: the range of the metric over the cell's seeds. Depth: the best seed's, and how many "
                                "seeds reach at least that depth. ▲ twin has more than 1.25× ARC's parameters.\n") + CARD_TAIL
    Path(out, "README.md").write_text(text)
    return text
