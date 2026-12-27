"""CLI entry point for tga-algzoo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis.inspect import format_report, inspect_model
from .models import ModelConfig
from .models.optim import DEFAULT_LR
from .runtime import parse_eval_dtype
from .models.tasks import TASK_REGISTRY
from .models.train import TrainConfig, evaluate, evaluate_weight_noise, load_checkpoint, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tga-algzoo",
        description="Train, evaluate, inspect, read the residual streams of, trace the circuits of, and disassemble small TGA + SwiGLU AlgZoo organisms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a small model organism.")
    p_train.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    p_train.add_argument("--seq-len", type=int, required=True)
    p_train.add_argument("--arch", choices=("btga", "hybrid", "bgdn", "rnn"), default="btga")
    p_train.add_argument("--d-model", type=int, default=8)
    p_train.add_argument("--n-layers", type=int, default=2)
    p_train.add_argument("--n-heads", type=int, default=2)
    p_train.add_argument("--n-kv-heads", type=int, default=None)
    p_train.add_argument("--mlp-dim", type=int, default=16)
    p_train.add_argument("--gdn-heads", type=int, default=None)
    p_train.add_argument("--gdn-head-dim", type=int, default=None)
    p_train.add_argument(
        "--gdn-conv-size",
        type=int,
        default=4,
        help="Depthwise causal conv width for bGDN layers (--arch hybrid or bgdn).",
    )
    p_train.add_argument("--n-blocks", type=int, default=None)
    p_train.add_argument("--layers-per-block", type=int, default=None)
    p_train.add_argument("--causal", action="store_true")
    p_train.add_argument("--input-range", type=int, default=None,
                         help="Token vocabulary for discrete tasks (default: the task's own).")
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
    p_train.add_argument("--cooldown-z-loss", type=float, default=1e-5)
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
    p_train.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead"],
        help="torch.compile mode (reduce-overhead enables CUDA Graphs on CUDA).",
    )
    p_train.add_argument(
        "--amp-dtype",
        type=str,
        default="none",
        choices=["none", "bf16"],
        help="Mixed-precision autocast dtype on CUDA (bf16 enables Hopper Tensor Core BF16 + Flash SDPA).",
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

    p_zoo = sub.add_parser("zoo", help="Parameter-matched twins of ARC's AlgZoo models.")
    p_zoo.add_argument("action", choices=["plan", "train", "select", "circuits", "export"])
    p_zoo.add_argument("--arch", choices=["auto", "btga", "hybrid"], default="auto",
                       help="Twin architecture (auto: hybrid for RNN families, btga for longest_cycle).")
    p_zoo.add_argument("--tasks", nargs="*", default=None)
    p_zoo.add_argument("--cells", nargs="*", default=None, help="Only these cells, e.g. zoo_2nd_argmax_h8_n4 (train, select).")
    p_zoo.add_argument("--steps", type=int, default=None, help="Training length (train, select); default the grid's.")
    p_zoo.add_argument("--seeds", type=int, default=5)
    p_zoo.add_argument("--workers", type=int, default=8)
    p_zoo.add_argument("--mps", type=int, default=0, help="Additional MPS workers alongside --workers CPU workers.")
    p_zoo.add_argument("--cuda", type=int, default=0, help="Additional CUDA workers alongside --workers CPU workers.")
    p_zoo.add_argument("--threads", type=int, default=2, help="Torch threads per worker.")
    p_zoo.add_argument("--device", type=str, default="cpu")
    p_zoo.add_argument("--compile", action="store_true", help="Enable torch.compile (CUDA/CPU).")
    p_zoo.add_argument("--compile-mode", type=str, default="default", choices=["default", "reduce-overhead"])
    p_zoo.add_argument("--amp-dtype", type=str, default="none", choices=["none", "bf16"])
    p_zoo.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"],
                       help="Evaluation dtype for `zoo circuits`.")
    p_zoo.add_argument("--export-dir", type=str, default="export/tga-algzoo",
                       help="Output directory for `zoo export`.")
    p_zoo.add_argument("--runs-dir", type=str, default="runs")
    p_zoo.add_argument("--out", type=str, default=None, help="JSON output path (plan, select); selection to read (circuits, export).")

    p_cen = sub.add_parser("census", help="Train or export the census: small models on tasks chosen to cover what shrdlu can say.")
    p_cen.add_argument("action", choices=["train", "export"])
    p_cen.add_argument("--batches", type=int, nargs="*", default=None, help="Census batches (default all).")
    p_cen.add_argument("--mps", type=int, default=None, help="MPS workers (train default 3; export default 0).")
    p_cen.add_argument("--cpu", type=int, default=8, help="CPU training workers.")
    p_cen.add_argument("--cuda", type=int, default=0, help="CUDA workers (train batches seeds; export runs simplify/graph on CUDA).")
    p_cen.add_argument("--workers", type=int, default=5, help="Parallel CPU workers for `census export`.")
    p_cen.add_argument("--threads", type=int, default=1, help="Torch threads per worker for `census export`.")
    p_cen.add_argument("--out", type=str, default="export/tga-algzoo", help="Output folder for `census export`.")
    p_cen.add_argument("--compile", action="store_true", help="Enable torch.compile (CUDA/CPU).")
    p_cen.add_argument("--compile-mode", type=str, default="default", choices=["default", "reduce-overhead"])
    p_cen.add_argument("--amp-dtype", type=str, default="none", choices=["none", "bf16"])
    p_cen.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"],
                       help="Evaluation dtype for `census export`.")
    p_cen.add_argument("--runs-dir", type=str, default="runs")

    p_circ = sub.add_parser("circuit", help="Trace a unit circuit (K, Q, OV, MLP, and bGDN α/β units and causal edges) and draw it.")
    p_circ.add_argument("checkpoint", type=str, help="A checkpoint, or an etaoin listing (with --task).")
    p_circ.add_argument("--task", choices=sorted(TASK_REGISTRY), default=None, help="The task, for a listing.")
    p_circ.add_argument("--out", type=str, required=True, help="PNG path for the diagram.")
    p_circ.add_argument("--json", type=str, default=None, help="Optional JSON path for the graph.")
    p_circ.add_argument("--n-samples", type=int, default=8192)
    p_circ.add_argument("--max-kl", type=float, default=0.05, help="Maximum mean KL(p_ref || p_new) in nats (<= 0 disables).")
    p_circ.add_argument("--max-tail-kl", type=float, default=-1.0, help="Maximum worst-1%% mean KL (CVaR_99) in nats (< 0 auto-scales 20x max-kl; 0 disables).")
    p_circ.add_argument("--min-score", type=float, default=0.985, help="Minimum 1 - RMSE/sd score for scalar tasks (<= 0 disables).")
    p_circ.add_argument("--min-edge", type=float, default=0.05, help="Smallest edge drawn.")
    p_circ.add_argument("--title", type=str, default=None)
    p_circ.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps, cuda, auto).")
    p_circ.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"], help="Evaluation dtype.")

    p_dis = sub.add_parser("disasm", help="Disassemble a bTGA/Hybrid/bGDN checkpoint into an etaoin listing in the canonical "
                                          "frame, each slot commented with its writers and readers (docs/etaoin.md).")
    p_dis.add_argument("checkpoint", type=str)
    p_dis.add_argument("--n-samples", type=int, default=4096, help="Inputs the frame and slot comments run on.")
    p_dis.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps, cuda).")
    p_dis.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"], help="Evaluation dtype.")
    p_dis.add_argument("--out", type=str, default=None, help="Write the listing here instead of printing it.")

    p_asm = sub.add_parser("asm", help="Assemble an etaoin listing into a bTGA/Hybrid/bGDN checkpoint.")
    p_asm.add_argument("listing", type=str)
    p_asm.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    p_asm.add_argument("--out", type=str, required=True, help="Checkpoint path.")

    p_simp = sub.add_parser("simplify", help="Mechanistically simplify a TGA checkpoint or etaoin listing "
                                             "into a sparse, canonical listing (tga_algzoo/simplify.py).")
    p_simp.add_argument("source", type=str, help="A checkpoint (.pt) or an etaoin listing (with --task).")
    p_simp.add_argument("--task", choices=sorted(TASK_REGISTRY), default=None, help="The task, for a listing.")
    p_simp.add_argument("--n-samples", type=int, default=0,
                        help="Calibration inputs for simplification (0 = 4096 for readout=last, 2048 for readout=all).")
    p_simp.add_argument("--max-kl", type=float, default=0.05, help="Maximum mean KL(p_ref || p_new) in nats (<= 0 disables).")
    p_simp.add_argument("--max-tail-kl", type=float, default=-1.0, help="Maximum worst-1%% mean KL (CVaR_99) in nats (< 0 auto-scales 20x max-kl; 0 disables).")
    p_simp.add_argument("--min-score", type=float, default=0.985, help="Minimum 1 - RMSE/sd score for scalar tasks (<= 0 disables).")
    p_simp.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps, cuda, auto).")
    p_simp.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"], help="Evaluation dtype.")
    p_simp.add_argument("--out", type=str, default=None, help="Write the simplified listing here instead of printing it.")
    p_simp.add_argument("--json", type=str, default=None, help="Optional JSON path for the per-stage simplification report.")

    p_ev_s = sub.add_parser("eval-shrdlu", help="Check a shrdlu program and optionally evaluate it against a task or etaoin listing.")
    p_ev_s.add_argument("program", type=str, help="Path to a .shrdlu program.")
    p_ev_s.add_argument("--task", choices=sorted(TASK_REGISTRY), default=None, help="Optional task to evaluate exact accuracy/R^2 on.")
    p_ev_s.add_argument("--etaoin", type=str, default=None, help="Optional .etaoin listing to compare predictions against.")
    p_ev_s.add_argument("--n-samples", type=int, default=256)
    p_ev_s.add_argument("--seed", type=int, default=0)

    p_comp = sub.add_parser("compile", help="Mechanistically compile a shrdlu program into an etaoin listing.")
    p_comp.add_argument("program", type=str, help="Path to a .shrdlu program.")
    p_comp.add_argument("--conv-size", type=int, default=4, help="Causal conv width for hybrid/bgdn models.")
    p_comp.add_argument("--out", type=str, default=None, help="Write the compiled .etaoin listing here instead of printing it.")
    p_comp.add_argument("--verify", action="store_true", help="Verify compiled listing against shrdlu.eval_program.")
    p_comp.add_argument("--n-samples", type=int, default=128)
    p_comp.add_argument("--seed", type=int, default=0)

    p_dec = sub.add_parser("decompile", help="Mechanistically decompile an etaoin listing or checkpoint into a shrdlu program.")
    p_dec.add_argument("source", type=str, help="An .etaoin listing or .pt checkpoint.")
    p_dec.add_argument("--task", choices=sorted(TASK_REGISTRY), default=None, help="Optional task for realistic input sampling (label-free).")
    p_dec.add_argument("--n-samples", type=int, default=256, help="Unlabeled calibration+held-out inputs (split 50/50).")
    p_dec.add_argument("--seed", type=int, default=0)
    p_dec.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64"], help="Evaluation dtype.")
    p_dec.add_argument("--out", type=str, default=None, help="Write the .shrdlu program here instead of printing it.")
    p_dec.add_argument("--json", type=str, default=None, help="Optional JSON path for provenance and verification metrics.")

    p_dexp = sub.add_parser(
        "decompile-export",
        help="Batch decompile and detranspile exported models (`simplified.etaoin -> program.shrdlu -> program.py + decompile.json`).",
    )
    p_dexp.add_argument("--export-dir", type=str, default="export/tga-algzoo", help="Export directory containing index.json / census_index.json.")
    p_dexp.add_argument("--suite", choices=["all", "zoo", "census"], default="all", help="Which exported suite(s) to process.")
    p_dexp.add_argument("--all-seeds", action="store_true", help="Decompile every exported seed per cell (default: best seed only).")
    p_dexp.add_argument("--tasks", nargs="*", default=None, help="Optional list of task names to include.")
    p_dexp.add_argument("--cells", nargs="*", default=None, help="Optional list of cell names or paths to include.")
    p_dexp.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p_dexp.add_argument("--threads", type=int, default=1, help="Torch CPU threads per worker.")
    p_dexp.add_argument("--n-samples", type=int, default=256, help="Unlabeled calibration+held-out inputs per seed.")
    p_dexp.add_argument("--seed", type=int, default=0, help="Deterministic sampling seed.")
    p_dexp.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32", help="Evaluation dtype.")
    p_dexp.add_argument("--device", type=str, default="cpu", help="Compute device.")
    p_dexp.add_argument("--overwrite", action="store_true", help="Re-run seeds that already have decompile.json + program.shrdlu.")

    p_dlm = sub.add_parser("decompile-lm", help="Decompile a prompt/behavior-scoped sparse RelP subcircuit of an LM-scale etaoin listing.")
    p_dlm.add_argument("listing", type=str, help="Path to an .etaoin listing.")
    p_dlm.add_argument("--tokens", type=str, default=None, help="Optional .npy or .pt int token batch [B, T].")
    p_dlm.add_argument("--n-samples", type=int, default=32, help="Fallback synthetic batch size if --tokens is omitted.")
    p_dlm.add_argument("--seq-len", type=int, default=0, help="Fallback sequence length if --tokens is omitted (0 = listing n).")
    p_dlm.add_argument("--top-k-heads", type=int, default=12)
    p_dlm.add_argument("--top-k-mlps", type=int, default=24)
    p_dlm.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps, cuda).")
    p_dlm.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp64", "bf16"])
    p_dlm.add_argument("--seed", type=int, default=0)
    p_dlm.add_argument("--out", type=str, default=None, help="Write the .shrdlu program here instead of printing it.")
    p_dlm.add_argument("--json", type=str, default=None, help="Optional JSON path for subcircuit provenance and metrics.")

    p_det = sub.add_parser("detranspile", help="Detranspile a .shrdlu program into standalone, runnable Python source.")
    p_det.add_argument("program", type=str, help="Path to a .shrdlu program.")
    p_det.add_argument("-o", "--out", type=str, default=None, help="Write the .py file here instead of printing it.")
    p_det.add_argument("--func-name", type=str, default="run", help="Name of the emitted Python function.")
    p_det.add_argument("--harden", action="store_true", help="Lower disjoint mutually-exclusive rule groups into if/elif chains.")
    p_det.add_argument("--no-simplify", action="store_true", help="Skip shrdlu_opt simplification before emitting Python.")
    p_det.add_argument("--no-decorator", action="store_true", help="Omit the @shrdlu_program(...) decorator.")

    p_tr = sub.add_parser("transpile", help="Transpile a @shrdlu_program Python file into .shrdlu (and optionally compile to .etaoin).")
    p_tr.add_argument("source", type=str, help="Path to a Python file defining a @shrdlu_program function.")
    p_tr.add_argument("-o", "--out", type=str, default=None, help="Write the .shrdlu program here instead of printing it.")
    p_tr.add_argument("--compile", dest="compile_out", type=str, default=None, help="Also compile to an .etaoin listing at this path.")
    p_tr.add_argument("--no-simplify", action="store_true", help="Skip shrdlu_opt simplification after lowering.")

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
            gdn_heads=args.gdn_heads,
            gdn_head_dim=args.gdn_head_dim,
            gdn_conv_size=args.gdn_conv_size,
            n_blocks=args.n_blocks,
            layers_per_block=args.layers_per_block,
            causal=args.causal,
            pos_embed=not args.no_pos_embed,
            input_range=args.input_range,
        )
        train_cfg = TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_frac=args.warmup_frac,
            cooldown_frac=args.cooldown_frac,
            cooldown_z_loss=args.cooldown_z_loss,
            seed=args.seed,
            data_seed=args.data_seed,
            eval_every=args.eval_every,
            eval_samples=args.eval_samples,
            save_intermediate=args.save_intermediate,
            device=args.device,
            compile=args.compile,
            compile_mode=args.compile_mode,
            amp_dtype=args.amp_dtype,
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
        from .etaoin.asm import config, disassemble, parse
        from .models.figures import circuit_title, draw_circuit
        from .analysis.unit_graph import circuit_report

        if args.checkpoint.endswith(".pt"):
            model, cfg, _ = load_checkpoint(args.checkpoint, device="cpu")
            lst, title = disassemble(model, np.eye(cfg.d_model)), Path(args.checkpoint).parent.name   # circuits ignore the frame
        else:
            if args.task is None:
                raise SystemExit("a listing needs --task")
            lst = parse(Path(args.checkpoint).read_text())
            cfg, title = config(lst, args.task), Path(args.checkpoint).stem
        title = args.title or title
        max_kl = None if args.max_kl <= 0 else args.max_kl
        max_tail_kl = "auto" if args.max_tail_kl < 0 else (None if args.max_tail_kl == 0 else args.max_tail_kl)
        min_score = None if args.min_score <= 0 else args.min_score
        g = circuit_report(
            lst,
            cfg,
            n_samples=args.n_samples,
            max_kl=max_kl,
            max_tail_kl=max_tail_kl,
            min_score=min_score,
            device=args.device,
            dtype=parse_eval_dtype(args.dtype),
        )
        draw_circuit(g, Path(args.out), circuit_title(title, g), min_edge=args.min_edge)
        if args.json:
            Path(args.json).write_text(json.dumps(g, indent=2) + "\n")
        if g.get("metric") == "1 - RMSE/sd":
            fid_s = f"score {g['circuit_score']:.4f}"
        else:
            fid_s = f"KL {g['circuit_kl']:.4f} (tail {g['circuit_tail_kl']:.4f})"
        print(f"{title}: {len(g['nodes'])} of {g['n_units']} units, circuit {fid_s}; drew {args.out}")
        return

    if args.command == "disasm":
        from .etaoin.frame import disassembly

        model, _, _ = load_checkpoint(args.checkpoint, device="cpu")
        text = disassembly(model, n_samples=args.n_samples, device=args.device, dtype=parse_eval_dtype(args.dtype))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
        else:
            print(text, end="")
        return

    if args.command == "asm":
        import torch

        from .etaoin.asm import assemble, parse

        model = assemble(parse(Path(args.listing).read_text()), args.task)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "step": 0, "n_params": sum(p.numel() for p in model.parameters()),
                    "model_config": model.cfg.to_dict(),
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, args.out)
        print(f"assembled {args.listing} ({model.cfg.task}) into {args.out}")
        return

    if args.command == "simplify":
        from .etaoin.asm import config, disassemble, parse
        from .etaoin.frame import inputs
        from .etaoin.simplify import default_cal_samples, simplify

        if args.source.endswith(".pt"):
            model, cfg, _ = load_checkpoint(args.source, device="cpu")
            lst = disassemble(model, np.eye(cfg.d_model))
        else:
            if args.task is None:
                raise SystemExit("a listing needs --task")
            lst = parse(Path(args.source).read_text())
            cfg = config(lst, args.task)
        n_cal = default_cal_samples(cfg) if args.n_samples <= 0 else args.n_samples
        x = inputs(cfg, n_cal)
        max_kl = None if args.max_kl <= 0 else args.max_kl
        max_tail_kl = "auto" if args.max_tail_kl < 0 else (None if args.max_tail_kl == 0 else args.max_tail_kl)
        min_score = None if args.min_score <= 0 else args.min_score
        res = simplify(
            lst,
            x,
            max_kl=max_kl,
            max_tail_kl=max_tail_kl,
            min_score=min_score,
            scalar=(cfg.task_type == "scalar"),
            device=args.device,
            dtype=parse_eval_dtype(args.dtype),
        )
        text = res.text(x, dtype=parse_eval_dtype(args.dtype) or None, device=args.device)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(res.report, indent=2) + "\n")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
            r0, r1 = res.report["raw"], res.report["simplified"]
            if res.report["score"] is not None:
                fid_s = f"{res.report['metric']} {res.report['score']:.4f}"
            else:
                fid_s = f"kl {res.report['kl']:.4f} (tail {res.report['tail_kl']:.4f})"
            print(f"simplified {args.source}: units {r0['units']} -> {r1['units']} "
                  f"(k {r1['k']}, q {r1['q']}, B {r1['b_nnz']}, ov {r1['ov']}, mlp {r1['mlp']}), "
                  f"nnz {r0['nnz']} -> {r1['nnz']}, slots {r1['slots']}/{lst.d}, "
                  f"{fid_s}; wrote {args.out}")
        else:
            print(text, end="")
        return

    if args.command == "eval-shrdlu":
        import torch

        from .etaoin import asm
        from . import shrdlu
        from .models.tasks import sample_batch

        prog = shrdlu.parse_program(Path(args.program).read_text())
        issues = shrdlu.check_program(prog)
        dof = shrdlu.program_dof(prog)
        if issues:
            print(f"INVALID ({len(issues)} issues): " + "; ".join(issues))
            raise SystemExit(1)
        ran_check = False
        if args.task is not None:
            g = torch.Generator().manual_seed(args.seed)
            x, y = sample_batch(args.task, prog.n, args.n_samples, generator=g, input_range=prog.vocab)
            res = shrdlu.eval_program(prog, x)
            is_scalar = prog.out_kind == "real" or prog.out == 1
            if is_scalar:
                yv = y.float().reshape(-1)
                pv = res.preds.float().reshape(-1)
                r2 = float(1.0 - ((yv - pv) ** 2).sum() / (((yv - yv.mean()) ** 2).sum() + 1e-12))
                print(f"ok (dof={dof}, holes={res.has_holes}): task {args.task} R2={r2:.5f}")
            else:
                acc = float((res.preds == y).float().mean().item())
                print(f"ok (dof={dof}, holes={res.has_holes}): task {args.task} acc={acc:.5f}")
            ran_check = True
        if args.etaoin is not None:
            lst = asm.parse(Path(args.etaoin).read_text())
            eff_vocab = prog.vocab
            exp_out = 1 if prog.out_kind == "real" else prog.out
            if prog.tokenizer is not None:
                tok_vocab: int | None = None
                _res_tok = getattr(shrdlu, "resolve_tokenizer", None)
                tok_obj = (
                    _res_tok(prog.tokenizer)
                    if callable(_res_tok)
                    else shrdlu._load_hf_tokenizer(prog.tokenizer)
                )
                if tok_obj is not None:
                    tok_vocab = int(getattr(tok_obj, "vocab_size", 0) or len(tok_obj))
                if eff_vocab is None:
                    eff_vocab = lst.vocab if lst.vocab is not None else tok_vocab
                if prog.out_kind == "tokenizer" and exp_out is None:
                    exp_out = lst.out if lst.out is not None else eff_vocab
            if (lst.readout, lst.n, lst.vocab, lst.out) != (prog.readout, prog.n, eff_vocab, exp_out):
                raise SystemExit(
                    f"program/listing mismatch: shrdlu has (readout={prog.readout}, n={prog.n}, "
                    f"vocab={eff_vocab}, out={exp_out}) vs etaoin (readout={lst.readout}, "
                    f"n={lst.n}, vocab={lst.vocab}, out={lst.out})"
                )
            if prog.tokenizer is not None and eff_vocab is None:
                raise SystemExit(
                    f"cannot resolve vocabulary size for tokenized program (tokenizer={prog.tokenizer!r})"
                )
            g = torch.Generator().manual_seed(args.seed)
            x = (
                torch.randint(0, eff_vocab, (args.n_samples, prog.n), generator=g)
                if eff_vocab is not None
                else torch.randn(args.n_samples, prog.n, generator=g)
            )
            res = shrdlu.eval_program(prog, x, vocab_size=exp_out)
            run = asm.interpret(lst, x)
            if prog.out_kind == "real" or exp_out == 1:
                mv = run.logits.float().reshape(-1)
                pv = res.preds.float().reshape(-1)
                r2 = float(1.0 - ((mv - pv) ** 2).sum() / (((mv - mv.mean()) ** 2).sum() + 1e-12))
                print(f"ok (dof={dof}, holes={res.has_holes}): vs {args.etaoin} R2={r2:.5f}")
            else:
                acc = float((res.preds == run.logits.argmax(-1)).float().mean().item())
                print(f"ok (dof={dof}, holes={res.has_holes}): vs {args.etaoin} agree={acc:.5f}")
            ran_check = True
        if not ran_check:
            print(f"ok ({prog.arch}, n={prog.n}, out={prog.out}, dof={dof})")
        return

    if args.command == "compile":
        import sys
        import torch

        from .etaoin import asm
        from . import shrdlu
        from .shrdlu.compile import compile_program

        prog = shrdlu.parse_program(Path(args.program).read_text())
        lst = compile_program(prog, conv_size=args.conv_size)
        text = asm.format_listing(lst)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
            print(f"compiled {args.program} -> {args.out} (arch={lst.arch}, L={lst.n_layers}, d={lst.d}, H={lst.heads}, D={lst.head_dim}, M={lst.mlp_dim})")
        else:
            print(text, end="")
        if args.verify:
            g = torch.Generator().manual_seed(args.seed)
            x = (
                torch.randint(0, prog.vocab, (args.n_samples, prog.n), generator=g)
                if prog.vocab is not None
                else torch.randn(args.n_samples, prog.n, generator=g)
            )
            ev = shrdlu.eval_program(prog, x)
            run = asm.interpret(lst, x)
            v_stream = sys.stdout if args.out else sys.stderr
            if prog.out_kind == "real" or prog.out == 1:
                yv = ev.preds.float().reshape(-1)
                mv = run.logits.float().reshape(-1)
                r2 = float(1.0 - ((yv - mv) ** 2).sum() / (((yv - yv.mean()) ** 2).sum() + 1e-12))
                print(f"verify: R2={r2:.5f}", file=v_stream)
            else:
                agree = float((ev.preds == run.logits.argmax(-1)).float().mean().item())
                print(f"verify: agree={agree:.5f}", file=v_stream)
        return

    if args.command == "decompile":
        import torch

        from .etaoin.asm import config, disassemble, parse
        from .decompile import DecompileConfig, decompile
        from .models.tasks import sample_batch

        g = torch.Generator().manual_seed(args.seed)
        if args.source.endswith(".pt"):
            model, cfg, _ = load_checkpoint(args.source, device="cpu")
            lst = disassemble(model, np.eye(cfg.d_model))
            x, _ = sample_batch(cfg.task, cfg.seq_len, args.n_samples, generator=g, input_range=cfg.input_range)
        else:
            lst = parse(Path(args.source).read_text())
            if args.task is not None:
                cfg = config(lst, args.task)
                x, _ = sample_batch(cfg.task, cfg.seq_len, args.n_samples, generator=g, input_range=cfg.input_range)
            else:
                x = (
                    torch.randint(0, lst.vocab, (args.n_samples, lst.n), generator=g)
                    if lst.vocab is not None
                    else torch.randn(args.n_samples, lst.n, generator=g)
                )
        res = decompile(
            lst,
            x,
            config=DecompileConfig(seed=args.seed),
            dtype=parse_eval_dtype(args.dtype) or torch.float32,
        )
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps({
                "eval_agree": res.eval_agree,
                "hole_fraction": res.hole_fraction,
                "stats": res.stats,
                "provenance": res.provenance,
            }, indent=2) + "\n")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(res.text)
            ag_s = f"{res.eval_agree:.4f}" if res.eval_agree is not None else "n/a (holes)"
            print(
                f"decompiled {args.source} -> {args.out}: agree={ag_s}, "
                f"holes={res.hole_fraction:.2%}, dof={res.stats['program_dof']}/{res.stats['bank_dof']} "
                f"({res.stats['elapsed_s']:.2f}s)"
            )
        else:
            print(res.text, end="")
        return

    if args.command == "decompile-export":
        from .models.decompile_export import export_decompiled

        doc = export_decompiled(
            export_dir=args.export_dir,
            suite=args.suite,
            best_only=not args.all_seeds,
            tasks=args.tasks,
            cells=args.cells,
            workers=args.workers,
            threads=args.threads,
            n_samples=args.n_samples,
            seed=args.seed,
            dtype=args.dtype,
            device=args.device,
            overwrite=args.overwrite,
        )
        s = doc["summary"]
        print(
            f"decompile-export: {s['n_seeds']} seeds ({s['n_cells']} cells), "
            f"agree>=0.94: {s['n_agree_94']}, zero-hole: {s['n_zero_hole']}, "
            f"py_ok: {s['n_py_ok']}, issues: {s['n_check_issues']}; "
            f"wrote {Path(args.export_dir) / 'decompile_index.json'}"
        )
        return

    if args.command == "decompile-lm":
        import torch

        from .etaoin.asm import parse
        from .decompile import DecompileConfig, decompile

        lst = parse(Path(args.listing).read_text())
        if lst.vocab is None:
            raise SystemExit("decompile-lm requires a discrete-token listing")
        if lst.readout != "all":
            raise SystemExit(f"decompile-lm requires readout='all', got {lst.readout!r}")
        if args.tokens is not None:
            tp = Path(args.tokens)
            arr = np.load(tp) if tp.suffix == ".npy" else torch.load(tp, map_location="cpu", weights_only=True)
            x = torch.as_tensor(arr, dtype=torch.long)
        else:
            T = args.seq_len if args.seq_len > 0 else lst.n
            g = torch.Generator().manual_seed(args.seed)
            x = torch.randint(0, lst.vocab, (args.n_samples, T), generator=g)
        if x.ndim != 2 or x.shape[0] < 2:
            raise SystemExit(f"decompile-lm requires a 2D token batch [B, T] with B >= 2, got {tuple(x.shape)}")
        if lst.pos_embed and x.shape[1] > lst.n:
            raise SystemExit(f"sequence length {x.shape[1]} exceeds listing pos_embed length {lst.n}")
        cfg = DecompileConfig(
            top_k_qk_heads=args.top_k_heads,
            top_k_btga_heads=args.top_k_heads,
            top_k_mlp_units=args.top_k_mlps,
            device=args.device,
            dtype=parse_eval_dtype(args.dtype) or torch.float32,
            seed=args.seed,
        )
        res = decompile(lst, x, config=cfg)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps({
                "subcircuit_metrics": res.subcircuit_metrics,
                "stats": res.stats,
                "circuits": res.provenance,
                "edges": res.edges,
            }, indent=2) + "\n")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(res.text)
            n_lifted = res.stats.get("circuits_lifted", len(res.provenance))
            n_units = res.stats.get("units_lifted", res.stats.get("active_units", 0))
            print(
                f"decompiled LM {args.listing} -> {args.out}: "
                f"lifted {n_lifted} circuits ({n_units} units, "
                f"{res.stats['edges_traced']} RelP edges), "
                f"dof={res.stats['program_dof']}/{res.stats['bank_dof']} ({res.stats['elapsed_s']:.2f}s)"
            )
        else:
            print(res.text, end="")
        return

    if args.command == "detranspile":
        from .transpile.shrdlu_to_py import detranspile
        from .shrdlu import parse_program

        prog = parse_program(Path(args.program).read_text())
        py_src = detranspile(
            prog,
            simplify=not args.no_simplify,
            func_name=args.func_name,
            include_decorator=not args.no_decorator,
            harden=args.harden,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(py_src)
            print(f"detranspiled {args.program} -> {args.out} ({len(py_src.splitlines())} lines)")
        else:
            print(py_src, end="")
        return

    if args.command == "transpile":
        from .shrdlu.compile import compile_program
        from .shrdlu import format_program
        from .transpile.py_to_shrdlu import transpile

        src = Path(args.source).read_text()
        prog = transpile(src, simplify=not args.no_simplify)
        text = format_program(prog)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
            print(f"transpiled {args.source} -> {args.out}")
        elif not args.compile_out:
            print(text, end="")
        if args.compile_out:
            from .etaoin.asm import format_listing

            lst = compile_program(prog)
            Path(args.compile_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.compile_out).write_text(format_listing(lst))
            print(f"compiled {args.source} -> {args.compile_out}")
        return

    if args.command == "census":
        from .models import census

        if args.action == "export":
            rows = census.export(
                args.batches,
                out=args.out,
                runs_dir=args.runs_dir,
                workers=args.workers,
                cuda=args.cuda,
                mps=0 if args.mps is None else args.mps,
                threads=args.threads,
                dtype=args.dtype,
            )
            print(f"exported {len(rows)} census groups to {args.out}")
            return
        census.train_batches(
            args.batches,
            mps=3 if args.mps is None else args.mps,
            cpu=args.cpu,
            cuda=args.cuda,
            runs_dir=args.runs_dir,
            compile=args.compile,
            compile_mode=args.compile_mode,
            amp_dtype=args.amp_dtype,
        )
        return

    if args.command == "zoo":
        from .models import zoo

        if args.action == "train":
            zoo.train_grid(
                args.tasks,
                names=args.cells,
                arch=args.arch,
                steps=args.steps or zoo.ZOO_TRAIN["steps"],
                seeds=args.seeds,
                workers=args.workers,
                threads=args.threads,
                mps=args.mps,
                cuda=args.cuda,
                runs_dir=args.runs_dir,
                device=args.device,
                compile=args.compile,
                compile_mode=args.compile_mode,
                amp_dtype=args.amp_dtype,
            )
            return
        if args.action == "export":
            rows = zoo.export(
                args.out or "data/summary/zoo_select.json",
                args.export_dir,
                runs_dir=args.runs_dir,
                workers=args.workers,
                cuda=args.cuda,
                mps=args.mps,
                threads=args.threads,
                dtype=args.dtype,
            )
            print(f"exported {len(rows)} cells to {args.export_dir}")
            return
        if args.action == "circuits":
            zoo.circuit_grid(
                args.out or "data/summary/zoo_select.json",
                workers=args.workers,
                cuda=args.cuda,
                mps=args.mps,
                threads=args.threads,
                runs_dir=args.runs_dir,
                dtype=args.dtype,
            )
            return
        rows = zoo.plan(args.tasks, arch=args.arch) if args.action == "plan" else zoo.select_best(
            args.tasks, names=args.cells, arch=args.arch, steps=args.steps or zoo.ZOO_TRAIN["steps"],
            seeds=args.seeds, runs_dir=args.runs_dir)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
        for r in rows:
            print(json.dumps(r))
        return


if __name__ == "__main__":
    main()
