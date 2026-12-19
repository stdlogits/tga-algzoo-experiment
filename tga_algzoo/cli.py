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
        description="Train, evaluate, and inspect small TGA + SwiGLU AlgZoo organisms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a small model organism.")
    p_train.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    p_train.add_argument("--seq-len", type=int, required=True)
    p_train.add_argument("--arch", choices=("transformer", "rnn"), default="transformer")
    p_train.add_argument("--d-model", type=int, default=8)
    p_train.add_argument("--n-layers", type=int, default=2)
    p_train.add_argument("--n-heads", type=int, default=2)
    p_train.add_argument("--n-kv-heads", type=int, default=None)
    p_train.add_argument("--mlp-dim", type=int, default=16)
    p_train.add_argument("--attn-mode", choices=("tga", "ga", "vanilla"), default="tga")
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
            attn_mode=args.attn_mode,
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


if __name__ == "__main__":
    main()
