"""CLI entry point for tga-algzoo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .inspect import format_report, inspect_model
from .models import ModelConfig
from .optim import DEFAULT_LR
from .tasks import TASK_REGISTRY
from .train import TrainConfig, evaluate, evaluate_weight_noise, load_checkpoint, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tga-algzoo",
        description="Train, evaluate, inspect, and trace the circuits of small TGA + SwiGLU AlgZoo organisms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a small model organism.")
    p_train.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    p_train.add_argument("--seq-len", type=int, required=True)
    p_train.add_argument("--arch", choices=("tga", "hybrid", "gdn", "rnn"), default="tga")
    p_train.add_argument("--d-model", type=int, default=8)
    p_train.add_argument("--n-layers", type=int, default=2)
    p_train.add_argument("--n-heads", type=int, default=2)
    p_train.add_argument("--n-kv-heads", type=int, default=None)
    p_train.add_argument("--mlp-dim", type=int, default=16)
    p_train.add_argument(
        "--gdn-conv-size",
        type=int,
        default=4,
        help="Depthwise causal conv width for GDN layers (--arch hybrid or gdn).",
    )
    p_train.add_argument("--causal", action="store_true")
    p_train.add_argument("--no-pos-embed", action="store_true")
    p_train.add_argument("--steps", type=int, default=10_000)
    p_train.add_argument("--batch-size", type=int, default=1024)
    p_train.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="Base NAdam rate; NorMuonH and O(1) gains run at 20 * lr.",
    )
    p_train.add_argument("--warmup-frac", type=float, default=0.02)
    p_train.add_argument("--cooldown-frac", type=float, default=0.25)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--data-seed", type=int, default=0)
    p_train.add_argument("--eval-every", type=int, default=500)
    p_train.add_argument("--eval-samples", type=int, default=16_384)
    p_train.add_argument("--save-intermediate", type=int, default=0)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile for model and batched NorMuonH updates.",
    )
    p_train.add_argument("--run", required=True, help="Run directory name under runs/ (or path).")

    p_eval = sub.add_parser("eval", help="Evaluate a checkpoint (and optional weight noise).")
    p_eval.add_argument("checkpoint", type=str)
    p_eval.add_argument("--n-samples", type=int, default=32_768)
    p_eval.add_argument("--noise-stds", type=float, nargs="*", default=[])
    p_eval.add_argument("--noise-trials", type=int, default=16)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Inspect unit cleanliness and top activations.")
    p_insp.add_argument("checkpoint", type=str)
    p_insp.add_argument("--n-samples", type=int, default=4096)
    p_insp.add_argument("--top-examples", type=int, default=3)
    p_insp.add_argument("--top-units", type=int, default=3)
    p_insp.add_argument("--seed", type=int, default=0)
    p_insp.add_argument("--device", default="auto")
    p_insp.add_argument("--json", action="store_true")
    p_insp.add_argument("--out", type=str, default=None, help="Optional JSON output path.")

    p_zoo = sub.add_parser("zoo", help="Parameter-matched TGA twins of ARC's AlgZoo models.")
    p_zoo.add_argument("action", choices=["plan", "train", "select", "circuits", "decompile", "round-trip", "export"])
    p_zoo.add_argument("--tasks", nargs="*", default=None)
    p_zoo.add_argument("--cells", nargs="*", default=None, help="Only these cells, e.g. zoo_2nd_argmax_h8_n4 (train, select).")
    p_zoo.add_argument("--steps", type=int, default=None, help="Training length (train, select); default the grid's.")
    p_zoo.add_argument("--seeds", type=int, default=5)
    p_zoo.add_argument("--workers", type=int, default=8)
    p_zoo.add_argument("--threads", type=int, default=2, help="Torch threads per worker.")
    p_zoo.add_argument("--device", type=str, default="cpu")
    p_zoo.add_argument("--runs-dir", type=str, default="runs")
    p_zoo.add_argument("--out", type=str, default=None, help="JSON output path (plan, select); selection to read (circuits, decompile, export).")
    p_zoo.add_argument("--redo", action="store_true", help="Decompile seeds that already have a program (decompile).")

    p_circ = sub.add_parser("circuit", help="Trace a unit circuit (QK, OV, MLP units and causal edges) and draw it.")
    p_circ.add_argument("checkpoint", type=str)
    p_circ.add_argument("--out", type=str, required=True, help="PNG path for the diagram.")
    p_circ.add_argument("--json", type=str, default=None, help="Optional JSON path for the graph.")
    p_circ.add_argument("--n-samples", type=int, default=8192)
    p_circ.add_argument("--keep", type=float, default=0.97, help="Agreement the circuit must keep.")
    p_circ.add_argument("--min-edge", type=float, default=0.05, help="Smallest edge drawn.")
    p_circ.add_argument("--title", type=str, default=None)

    p_dec = sub.add_parser("decompile", help="Decompile a two-layer checkpoint into a program (printed as Python).")
    p_dec.add_argument("checkpoint", type=str)
    p_dec.add_argument("--json", type=str, default=None, help="Optional JSON path for the report and program.")

    p_lift = sub.add_parser("lift", help="Lift any TGA checkpoint into a program, layer by layer (printed as Python).")
    p_lift.add_argument("checkpoint", type=str)
    p_lift.add_argument("--json", type=str, default=None, help="Optional JSON path for the report and program.")

    p_comp = sub.add_parser("compile", help="Compile a decompiled program (a decompile JSON) into a TGA checkpoint.")
    p_comp.add_argument("program", type=str, help="JSON from `decompile --json` or data/summary/zoo_programs.")
    p_comp.add_argument("--out", type=str, required=True, help="Checkpoint path to write.")

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.command == "train":
        model_cfg = ModelConfig(
            task=args.task,
            seq_len=args.seq_len,
            arch=args.arch,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            mlp_dim=args.mlp_dim,
            gdn_conv_size=args.gdn_conv_size,
            causal=args.causal,
            pos_embed=not args.no_pos_embed,
        )
        train_cfg = TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_frac=args.warmup_frac,
            cooldown_frac=args.cooldown_frac,
            seed=args.seed,
            data_seed=args.data_seed,
            eval_every=args.eval_every,
            eval_samples=args.eval_samples,
            save_intermediate=args.save_intermediate,
            device=args.device,
            compile=args.compile,
        )
        run_dir = Path(args.run) if "/" in args.run else Path("runs") / args.run
        train(model_cfg, train_cfg, run_dir)
        return

    if args.command == "eval":
        model, cfg, payload = load_checkpoint(args.checkpoint, device=args.device)
        res = evaluate(model, cfg, n_samples=args.n_samples)
        out_doc: dict = {
            "checkpoint": args.checkpoint,
            "step": payload.get("step"),
            "n_params": sum(p.numel() for p in model.parameters()),
            "eval": res,
        }
        if args.noise_stds:
            out_doc["weight_noise"] = evaluate_weight_noise(
                model,
                cfg,
                args.noise_stds,
                n_trials=args.noise_trials,
                n_samples=args.n_samples,
            )
        if args.json:
            print(json.dumps(out_doc, indent=2))
        else:
            print(f"Checkpoint: {args.checkpoint} (params={out_doc['n_params']})")
            print("Eval:", ", ".join(f"{k}={v}" for k, v in res.items()))
            for row in out_doc.get("weight_noise", []):
                print("Noise:", ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        return

    if args.command == "inspect":
        model, cfg, _ = load_checkpoint(args.checkpoint, device=args.device)
        report = inspect_model(
            model,
            cfg,
            n_samples=args.n_samples,
            top_examples=args.top_examples,
            top_units=args.top_units,
            seed=args.seed,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_report(report))
        return

    if args.command == "circuit":
        from .figures import circuit_title, draw_circuit
        from .unit_graph import circuit_report

        model, cfg, _ = load_checkpoint(args.checkpoint, device="cpu")
        title = args.title or Path(args.checkpoint).parent.name
        g = circuit_report(model, cfg, n_samples=args.n_samples, keep=args.keep)
        draw_circuit(g, Path(args.out), circuit_title(title, g), min_edge=args.min_edge)
        if args.json:
            Path(args.json).write_text(json.dumps(g, indent=2) + "\n")
        print(f"{title}: {len(g['nodes'])} of {g['n_units']} units, circuit {g['circuit_agree']:.4f}; drew {args.out}")
        return

    if args.command == "decompile":
        from .decompile import decompile

        model, cfg, _ = load_checkpoint(args.checkpoint, device="cpu")
        d = decompile(model, cfg)
        print(d.program.source())
        r = d.report
        print(f"# {r['fidelity']}: agrees with the network on {r['agreement']:.3f}; layer-0 sufficiency of "
              f"{r['variable']} {r['sufficiency']:.3f} (floor {r['sufficiency_floor']:.3f})")
        if args.json:
            Path(args.json).write_text(json.dumps({**r, "program": d.program.to_dict()}, indent=2) + "\n")
        return

    if args.command == "lift":
        from .lift import lift

        model, cfg, _ = load_checkpoint(args.checkpoint, device="cpu")
        L = lift(model, cfg.task, cfg.seq_len)
        print(L.program.source())
        print("\n".join("# " + line for line in L.report().splitlines()))
        if args.json:
            Path(args.json).write_text(json.dumps({"agreement": L.agreement, "fidelity": L.fidelity, "report": L.report(),
                                                   "program": L.program.to_dict()}, indent=2) + "\n")
        return

    if args.command == "compile":
        import torch

        from .compile import check, compile_program
        from .program import Program

        prog = Program.from_dict(json.loads(Path(args.program).read_text())["program"])
        model = compile_program(prog)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_config": model.cfg.to_dict(), "state_dict": model.state_dict()}, args.out)
        c = model.cfg
        print(f"compiled {prog.name}: d_model {c.d_model}, {c.n_layers} layers, {c.n_heads} heads, mlp {c.mlp_dim}; "
              + ", ".join(f"{k} {v:.4f}" for k, v in check(prog, model, 16_384).items()))
        return

    if args.command == "zoo":
        from . import zoo

        if args.action == "train":
            zoo.train_grid(args.tasks, names=args.cells, steps=args.steps or zoo.ZOO_TRAIN["steps"], seeds=args.seeds,
                           workers=args.workers, threads=args.threads, runs_dir=args.runs_dir, device=args.device)
            return
        if args.action == "export":
            rows = zoo.export(args.out or "data/summary/zoo_select.json", "export/tga-algzoo", runs_dir=args.runs_dir)
            print(f"exported {len(rows)} cells to export/tga-algzoo")
            return
        if args.action == "decompile":
            zoo.decompile_grid(args.out or "data/summary/zoo_select.json", tasks=args.tasks, workers=args.workers,
                               threads=args.threads, runs_dir=args.runs_dir, redo=args.redo)
            return
        if args.action == "round-trip":
            rows = zoo.round_trip_grid(runs_dir=args.runs_dir)
            done = [r for r in rows if r["compiled"]]
            print(f"compiled {len(done)} of {len(rows)} programs")
            return
        if args.action == "circuits":
            zoo.circuit_grid(args.out or "data/summary/zoo_select.json", workers=args.workers, threads=args.threads,
                             runs_dir=args.runs_dir)
            return
        rows = zoo.plan(args.tasks) if args.action == "plan" else zoo.select_best(
            args.tasks, names=args.cells, steps=args.steps or zoo.ZOO_TRAIN["steps"], seeds=args.seeds, runs_dir=args.runs_dir)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
        for r in rows:
            print(json.dumps(r))
        return


if __name__ == "__main__":
    main()
