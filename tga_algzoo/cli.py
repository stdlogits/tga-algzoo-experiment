"""CLI entry point for tga-algzoo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .circuit import benchmark_estimator, format_trace, mechanistic_estimate, trace_circuit
from .cycles import cycle_report, format_cycle_report
from .decompile import decompile_report, format_decompile_report
from .decompile_graph import decompile_graph_report, format_decompile_graph_report
from .inspect import format_report, inspect_model
from .models import ModelConfig
from .optim import DEFAULT_LR
from .tasks import TASK_REGISTRY
from .train import TrainConfig, evaluate, evaluate_weight_noise, load_checkpoint, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tga-algzoo",
        description="Train, evaluate, and inspect small TGA + SwiGLU AlgZoo organisms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a small model organism.")
    p_train.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    p_train.add_argument("--seq-len", type=int, required=True)
    p_train.add_argument("--arch", choices=("hybrid", "tga", "gdn", "rnn"), default="hybrid")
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
    p_train.add_argument("--eot-token", action="store_true")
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

    p_trace = sub.add_parser(
        "trace",
        help="Trace TGA circuit in QK, OV, and MLP neurons plus subspace factorization.",
    )
    p_trace.add_argument("checkpoint", type=str)
    p_trace.add_argument("--n-samples", type=int, default=4096)
    p_trace.add_argument("--seed", type=int, default=0)
    p_trace.add_argument("--device", default="auto")
    p_trace.add_argument("--json", action="store_true")
    p_trace.add_argument("--out", type=str, default=None, help="Optional JSON output path.")

    p_cyc = sub.add_parser(
        "cycles",
        help="Read a longest_cycle organism: lookups, attention by graph relation, feature probes.",
    )
    p_cyc.add_argument("checkpoint", type=str)
    p_cyc.add_argument("--n-read", type=int, default=32_768, help="Inputs for attention reads.")
    p_cyc.add_argument("--n-probe", type=int, default=24_000, help="Inputs for linear probes.")
    p_cyc.add_argument(
        "--long-min", type=int, default=4,
        help="Cycle length from which the error read counts a cycle as long (window reach + 1).",
    )
    p_cyc.add_argument("--n-error", type=int, default=400_000, help="Random inputs for the error read.")
    p_cyc.add_argument("--seed", type=int, default=0)
    p_cyc.add_argument("--device", default="cpu")
    p_cyc.add_argument("--json", action="store_true")
    p_cyc.add_argument("--out", type=str, default=None, help="Optional JSON output path.")

    p_dec = sub.add_parser(
        "decompile",
        help="Decompile a two-layer pointer (selection, median) or longest_cycle organism and verify each step.",
    )
    p_dec.add_argument("checkpoint", type=str)
    p_dec.add_argument("--n-eval", type=int, default=200_000, help="Random inputs for agreement checks.")
    p_dec.add_argument("--n-fit", type=int, default=100_000, help="Random inputs for the context basis.")
    p_dec.add_argument("--fit-steps", type=int, default=3000, help="Adam steps for the closed-form fit.")
    p_dec.add_argument("--no-units", action="store_true", help="Skip the per-unit reads.")
    p_dec.add_argument("--seed", type=int, default=0)
    p_dec.add_argument("--json", action="store_true")
    p_dec.add_argument("--out", type=str, default=None, help="Optional JSON output path.")

    p_zoo = sub.add_parser("zoo", help="Parameter-matched TGA twins of ARC's AlgZoo models.")
    p_zoo.add_argument("action", choices=["plan", "train", "select", "decompile", "circuits", "export", "compare"])
    p_zoo.add_argument("--tasks", nargs="*", default=None)
    p_zoo.add_argument("--cells", nargs="*", default=None, help="Only these cells, e.g. zoo_2nd_argmax_h8_n4 (train, select).")
    p_zoo.add_argument("--steps", type=int, default=None, help="Training length (train, select); default the grid's.")
    p_zoo.add_argument("--seeds", type=int, default=5)
    p_zoo.add_argument("--workers", type=int, default=8)
    p_zoo.add_argument("--threads", type=int, default=2, help="Torch threads per worker.")
    p_zoo.add_argument("--device", type=str, default="cpu")
    p_zoo.add_argument("--runs-dir", type=str, default="runs")
    p_zoo.add_argument("--out", type=str, default=None, help="JSON output path (plan, select).")
    p_zoo.add_argument("--readout", choices=["eot", "none", "hidden"], default="eot",
                       help="Twin readout: EOT token (the grid), last value token, or an EOT that value tokens cannot attend to.")
    p_zoo.add_argument("--min-level", type=int, default=0, help="Trace circuits of seeds decompiled at least this deep (circuits).")

    p_circ = sub.add_parser("circuit", help="Trace a unit circuit (QK, OV, MLP units and causal edges) and draw it.")
    p_circ.add_argument("checkpoint", type=str)
    p_circ.add_argument("--out", type=str, required=True, help="PNG path for the diagram.")
    p_circ.add_argument("--json", type=str, default=None, help="Optional JSON path for the graph.")
    p_circ.add_argument("--n-samples", type=int, default=8192)
    p_circ.add_argument("--keep", type=float, default=0.97, help="Agreement the circuit must keep.")
    p_circ.add_argument("--min-edge", type=float, default=0.05, help="Smallest edge drawn.")
    p_circ.add_argument("--title", type=str, default=None)

    p_fig = sub.add_parser("figures", help="Redraw the findings figures into docs/figures (needs matplotlib).")
    p_fig.add_argument("--only", nargs="*", default=None, help="Figure names (default: all).")
    p_fig.add_argument("--out", type=str, default="docs/figures")

    p_est = sub.add_parser(
        "estimate",
        help="Deductively estimate accuracy/RMSE via symmetry reduction and order-stat quadrature.",
    )
    p_est.add_argument("checkpoint", type=str)
    p_est.add_argument("--n-mid", type=int, default=3, help="Quadrature nodes for target order stat.")
    p_est.add_argument("--n-hi", type=int, default=5, help="Quadrature nodes for upper gap.")
    p_est.add_argument("--n-lo", type=int, default=5, help="Quadrature nodes for lower gap.")
    p_est.add_argument(
        "--no-pairs",
        action="store_true",
        help="Use L cyclic shifts instead of all L*(L-1) ordered target/competitor pairs.",
    )
    p_est.add_argument(
        "--compare-mc",
        action="store_true",
        help="Compare against ground-truth evaluation and FLOP-matched Monte Carlo SE.",
    )
    p_est.add_argument("--ground-truth-samples", type=int, default=16_384)
    p_est.add_argument("--noise-stds", type=float, nargs="*", default=[])
    p_est.add_argument("--noise-trials", type=int, default=8)
    p_est.add_argument("--seed", type=int, default=0)
    p_est.add_argument("--device", default="auto")
    p_est.add_argument("--json", action="store_true")
    p_est.add_argument("--out", type=str, default=None, help="Optional JSON output path.")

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
            eot_token=args.eot_token,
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
            "n_params": payload.get("n_params"),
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

    if args.command == "trace":
        model, cfg, _ = load_checkpoint(args.checkpoint, device=args.device)
        report = trace_circuit(
            model,
            cfg,
            n_samples=args.n_samples,
            seed=args.seed,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_trace(report))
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

    if args.command == "figures":
        from .figures import draw

        print("drew", ", ".join(draw(args.only, args.out)))
        return

    if args.command == "zoo":
        from . import zoo

        if args.action == "train":
            zoo.train_grid(args.tasks, names=args.cells, steps=args.steps or zoo.ZOO_TRAIN["steps"], seeds=args.seeds,
                           workers=args.workers, threads=args.threads, runs_dir=args.runs_dir, device=args.device,
                           readout=args.readout)
            return
        if args.action == "compare":
            rows = zoo.compare_lengths(args.cells, args.steps, runs_dir=args.runs_dir, seeds=args.seeds)
            out = Path(args.out or f"data/summary/zoo_compare_t{args.steps}.json")
            out.write_text(json.dumps(rows) + "\n")
            for r in rows:
                L = list(r["by_length"].values())
                print(r["cell"], r["arc_metric"], *(max(v["metric_value"] for v in x["seeds"].values()) if r["metric"] == "accuracy"
                                                      else min(v["metric_value"] for v in x["seeds"].values()) for x in L))
            return
        if args.action == "export":
            rows = zoo.export(args.out or "data/summary/zoo_select.json", "export/tga-algzoo", runs_dir=args.runs_dir)
            print(f"exported {len(rows)} cells to export/tga-algzoo")
            return
        if args.action == "circuits":
            zoo.circuit_grid(args.min_level, readout=args.readout, workers=args.workers, threads=args.threads, runs_dir=args.runs_dir)
            return
        if args.action == "decompile":
            zoo.decompile_grid(args.out or "data/summary/zoo_select.json", workers=args.workers, threads=args.threads,
                               runs_dir=args.runs_dir)
            return
        rows = zoo.plan(args.tasks) if args.action == "plan" else zoo.select_best(
            args.tasks, names=args.cells, steps=args.steps or zoo.ZOO_TRAIN["steps"], seeds=args.seeds, runs_dir=args.runs_dir,
            readout=args.readout)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
        for r in rows:
            print(json.dumps(r))
        return

    if args.command == "decompile":
        model, cfg, _ = load_checkpoint(args.checkpoint, device="cpu")
        graph = cfg.task == "longest_cycle"
        if graph:
            report = decompile_graph_report(model, cfg)
        else:
            report = decompile_report(
                model,
                cfg,
                n_eval=args.n_eval,
                n_fit=args.n_fit,
                seed=args.seed,
                fit_steps=args.fit_steps,
                units=not args.no_units,
            )
        report["checkpoint"] = args.checkpoint
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_decompile_graph_report(report) if graph else format_decompile_report(report))
        return

    if args.command == "cycles":
        model, cfg, _ = load_checkpoint(args.checkpoint, device=args.device)
        report = cycle_report(
            model,
            cfg,
            n_read=args.n_read,
            n_probe=args.n_probe,
            long_min=args.long_min,
            n_error=args.n_error,
            seed=args.seed,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_cycle_report(report))
        return

    if args.command == "estimate":
        model, cfg, payload = load_checkpoint(args.checkpoint, device=args.device)
        est = mechanistic_estimate(
            model,
            cfg,
            n_mid=args.n_mid,
            n_hi=args.n_hi,
            n_lo=args.n_lo,
            use_pairs=not args.no_pairs,
        )
        out_doc: dict = {
            "checkpoint": args.checkpoint,
            "n_params": payload.get("n_params"),
            "estimate": est,
        }
        if args.compare_mc and not args.noise_stds:
            gt = evaluate(model, cfg, n_samples=args.ground_truth_samples)
            out_doc["ground_truth"] = gt
            if cfg.task_type == "dist":
                p = gt["accuracy"]
                out_doc["mc_se_same_budget"] = (p * (1.0 - p) / est["forward_equiv"]) ** 0.5
        if args.noise_stds:
            out_doc["benchmark"] = benchmark_estimator(
                model,
                cfg,
                noise_stds=args.noise_stds,
                n_trials=args.noise_trials,
                n_mid=args.n_mid,
                n_hi=args.n_hi,
                n_lo=args.n_lo,
                use_pairs=not args.no_pairs,
                ground_truth_samples=args.ground_truth_samples,
                seed=args.seed,
            )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out_doc, indent=2) + "\n")
        if args.json:
            print(json.dumps(out_doc, indent=2))
        else:
            mk = "accuracy" if cfg.task_type == "dist" else "rmse"
            print(
                f"Checkpoint: {args.checkpoint} (params={out_doc['n_params']}, "
                f"task={cfg.task} L={cfg.seq_len})"
            )
            budget = est["forward_equiv"]
            print(
                f"Mechanistic estimate (budget = {budget:.1f} forward-pass FLOP equivalents; "
                f"{est['q_points']} quad points, {est['shift_passes']} shifts): "
                f"{mk}={est[mk]:.4f}, loss={est['loss']:.4f}"
            )
            if "ground_truth" in out_doc:
                gt_v = out_doc["ground_truth"][mk]
                err = est[mk] - gt_v
                extra = (
                    f", MC({budget:.0f}) SE={out_doc['mc_se_same_budget']:.4f}"
                    if "mc_se_same_budget" in out_doc
                    else ""
                )
                print(f"Ground truth (n={args.ground_truth_samples}): {mk}={gt_v:.4f} (err={err:+.4f}{extra})")
            for row in out_doc.get("benchmark", []):
                null_s = f", null RMSE={row['null_rmse']:.4f}" if "null_rmse" in row else ""
                mc_s = (
                    f", MC({row['forward_equiv']:.0f}) SE={row['mc_se_same_budget']:.4f} "
                    f"({row['rmse_ratio_mc_over_mech']:.2f}x)"
                    if "mc_se_same_budget" in row
                    else ""
                )
                print(
                    f"  sigma={row['noise_std']:.3f} (n={row['n_trials']}): "
                    f"true={row[f'true_{mk}_mean']:.4f}±{row[f'true_{mk}_std']:.4f}, "
                    f"est={row[f'est_{mk}_mean']:.4f}, Mech RMSE={row['mech_rmse']:.4f}{null_s}{mc_s}"
                )
        return


if __name__ == "__main__":
    main()
