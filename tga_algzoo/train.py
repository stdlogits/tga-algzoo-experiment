"""Training, evaluation, checkpointing, and weight-noise probes."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import ModelConfig, build_model, count_parameters
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    sample_batch,
    step_generator,
)


@dataclass
class TrainConfig:
    steps: int = 10_000
    batch_size: int = 1024
    lr: float = 3e-3
    weight_decay: float = 1e-3
    warmup_frac: float = 0.05
    min_lr_mult: float = 0.01
    seed: int = 0
    data_seed: int = 0
    eval_every: int = 500
    eval_samples: int = 16_384
    exact_eval_max: int = 100_000
    save_intermediate: int = 0
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        return cls(**data)


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_mult: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_mult + (1.0 - min_mult) * cosine


def compute_loss_and_metric(
    out: torch.Tensor, targets: torch.Tensor, task_type: str
) -> tuple[torch.Tensor, float]:
    if task_type == "dist":
        loss = F.cross_entropy(out, targets)
        acc = (out.argmax(dim=-1) == targets).float().mean().item()
        return loss, acc
    preds = out.squeeze(-1)
    loss = F.mse_loss(preds, targets.float())
    rmse = math.sqrt(max(loss.item(), 0.0))
    return loss, rmse


@torch.no_grad()
def evaluate(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_samples: int = 16_384,
    batch_size: int = 2048,
    data_seed: int = 999_999,
    exact_eval_max: int = 100_000,
    device: torch.device | str | None = None,
) -> dict:
    """Evaluate exact population loss/metric (small discrete) or deterministic MC sample."""
    model.eval()
    dev = next(model.parameters()).device if device is None else torch.device(device)
    spec = get_task(cfg.task)

    exact = can_enumerate_discrete(
        cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_eval_max
    )
    if exact:
        x_all, y_all = enumerate_discrete(
            cfg.task,
            cfg.seq_len,
            input_range=cfg.input_range,
            max_total=exact_eval_max,
            device="cpu",
        )
        total = x_all.shape[0]
        total_loss = 0.0
        total_correct = 0
        for start in range(0, total, batch_size):
            xb = x_all[start : start + batch_size].to(dev)
            yb = y_all[start : start + batch_size].to(dev)
            out = model(xb)
            if spec.task_type == "dist":
                total_loss += F.cross_entropy(out, yb, reduction="sum").item()
                total_correct += (out.argmax(dim=-1) == yb).sum().item()
            else:
                total_loss += F.mse_loss(out.squeeze(-1), yb.float(), reduction="sum").item()
        mean_loss = total_loss / total
        result = {"loss": mean_loss, "exact": True, "n_eval": total}
        if spec.task_type == "dist":
            result["accuracy"] = total_correct / total
        else:
            result["rmse"] = math.sqrt(max(mean_loss, 0.0))
        return result

    total = 0
    total_loss = 0.0
    total_correct = 0
    n_batches = math.ceil(n_samples / batch_size)
    for b_idx in range(n_batches):
        cur = min(batch_size, n_samples - total)
        gen = step_generator(data_seed, b_idx)
        xb, yb = sample_batch(
            cfg.task,
            cfg.seq_len,
            cur,
            generator=gen,
            device=dev,
            input_range=cfg.input_range,
        )
        out = model(xb)
        if spec.task_type == "dist":
            total_loss += F.cross_entropy(out, yb, reduction="sum").item()
            total_correct += (out.argmax(dim=-1) == yb).sum().item()
        else:
            total_loss += F.mse_loss(out.squeeze(-1), yb.float(), reduction="sum").item()
        total += cur

    mean_loss = total_loss / total
    result = {"loss": mean_loss, "exact": False, "n_eval": total}
    if spec.task_type == "dist":
        result["accuracy"] = total_correct / total
    else:
        result["rmse"] = math.sqrt(max(mean_loss, 0.0))
    return result


@torch.no_grad()
def evaluate_weight_noise(
    model: nn.Module,
    cfg: ModelConfig,
    noise_stds: list[float],
    *,
    n_trials: int = 16,
    n_samples: int = 16_384,
    seed: int = 0,
    exact_eval_max: int = 100_000,
) -> list[dict]:
    """Measure loss/metric sensitivity under isotropic Gaussian weight perturbations.

    Mirrors ARC's weight-noise benchmark for evaluating mechanistic accuracy
    estimators across perturbed checkpoints.
    """
    dev = next(model.parameters()).device
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    metric_key = "accuracy" if cfg.task_type == "dist" else "rmse"

    rows = []
    for idx, std in enumerate(noise_stds):
        losses = []
        metrics = []
        gen = step_generator(seed + 17_293, idx)
        for _ in range(n_trials):
            for p in model.parameters():
                noise = torch.randn(p.shape, dtype=p.dtype, generator=gen).to(dev) * std
                p.add_(noise)
            res = evaluate(
                model,
                cfg,
                n_samples=n_samples,
                exact_eval_max=exact_eval_max,
                device=dev,
            )
            losses.append(res["loss"])
            metrics.append(res[metric_key])
            model.load_state_dict(base_state)
        losses_t = torch.tensor(losses, dtype=torch.float64)
        metrics_t = torch.tensor(metrics, dtype=torch.float64)
        rows.append(
            {
                "noise_std": std,
                "n_trials": n_trials,
                "loss_mean": losses_t.mean().item(),
                "loss_std": losses_t.std(unbiased=False).item(),
                f"{metric_key}_mean": metrics_t.mean().item(),
                f"{metric_key}_std": metrics_t.std(unbiased=False).item(),
            }
        )
    return rows


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    step: int,
    eval_metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": step,
        "n_params": count_parameters(model),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "eval_metrics": eval_metrics,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path, *, device: str = "auto"
) -> tuple[nn.Module, ModelConfig, dict]:
    dev = resolve_device(device)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(payload["model_config"])
    model = build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(dev)
    model.eval()
    return model, cfg, payload


def train(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    run_dir: str | Path,
    *,
    verbose: bool = True,
) -> dict:
    """Train a model organism with deterministic paired init and online batches."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(train_cfg.device)
    model = build_model(model_cfg, seed=train_cfg.seed).to(dev)
    n_params = count_parameters(model)

    config_doc = {
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "n_params": n_params,
        "device": str(dev),
    }
    (run_path / "config.json").write_text(json.dumps(config_doc, indent=2) + "\n")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    warmup_steps = int(round(train_cfg.steps * train_cfg.warmup_frac))

    save_steps: set[int] = set()
    if train_cfg.save_intermediate > 0 and train_cfg.steps > 1:
        for i in range(1, train_cfg.save_intermediate + 1):
            frac = i / (train_cfg.save_intermediate + 1)
            save_steps.add(max(1, int(round(frac * train_cfg.steps))))

    metrics_file = run_path / "metrics.jsonl"
    metric_name = "accuracy" if model_cfg.task_type == "dist" else "rmse"
    start_time = time.perf_counter()

    if verbose:
        print(
            f"Training {model_cfg.arch} ({model_cfg.attn_mode}, mlp={model_cfg.mlp_dim}) "
            f"on {model_cfg.task} L={model_cfg.seq_len} | params={n_params} | device={dev}"
        )

    last_eval: dict = {}
    with metrics_file.open("w") as f_log:
        for step in range(1, train_cfg.steps + 1):
            model.train()
            mult = lr_multiplier(step - 1, train_cfg.steps, warmup_steps, train_cfg.min_lr_mult)
            cur_lr = train_cfg.lr * mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            gen = step_generator(train_cfg.data_seed, step - 1)
            x, targets = sample_batch(
                model_cfg.task,
                model_cfg.seq_len,
                train_cfg.batch_size,
                generator=gen,
                device=dev,
                input_range=model_cfg.input_range,
            )
            out = model(x)
            loss, batch_metric = compute_loss_and_metric(out, targets, model_cfg.task_type)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            is_eval = (
                step == 1
                or step == train_cfg.steps
                or (train_cfg.eval_every > 0 and step % train_cfg.eval_every == 0)
            )
            if is_eval:
                ev = evaluate(
                    model,
                    model_cfg,
                    n_samples=train_cfg.eval_samples,
                    exact_eval_max=train_cfg.exact_eval_max,
                    device=dev,
                )
                last_eval = ev
                elapsed = time.perf_counter() - start_time
                record = {
                    "step": step,
                    "elapsed_s": round(elapsed, 3),
                    "lr": cur_lr,
                    "train_loss": loss.item(),
                    f"train_{metric_name}": batch_metric,
                    "eval_loss": ev["loss"],
                    f"eval_{metric_name}": ev[metric_name],
                    "eval_exact": ev["exact"],
                }
                f_log.write(json.dumps(record) + "\n")
                f_log.flush()
                if verbose:
                    tag = "exact" if ev["exact"] else f"mc{ev['n_eval']}"
                    print(
                        f"step {step:>6d}/{train_cfg.steps} | "
                        f"train_loss={loss.item():.4f} | "
                        f"eval_loss({tag})={ev['loss']:.4f} | "
                        f"eval_{metric_name}={ev[metric_name]:.4f} | "
                        f"t={elapsed:.1f}s"
                    )

            if step in save_steps:
                ev_ckpt = last_eval if is_eval else evaluate(
                    model,
                    model_cfg,
                    n_samples=train_cfg.eval_samples,
                    exact_eval_max=train_cfg.exact_eval_max,
                    device=dev,
                )
                save_checkpoint(
                    run_path / f"checkpoint_step{step}.pt",
                    model,
                    model_cfg,
                    train_cfg,
                    step=step,
                    eval_metrics=ev_ckpt,
                )

    ckpt_path = run_path / "checkpoint.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_cfg,
        train_cfg,
        step=train_cfg.steps,
        eval_metrics=last_eval,
    )
    return {
        "checkpoint": str(ckpt_path),
        "n_params": n_params,
        "eval_metrics": last_eval,
    }
