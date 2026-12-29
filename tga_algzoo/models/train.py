"""Training, evaluation, checkpointing, and weight-noise probes."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .arch import ModelConfig, build_model, count_parameters
from .optim import DEFAULT_LR, WSDSchedule, apply_schedule, build_optimizers
from tga_algzoo.runtime import (
    autocast_ctx,
    configure_cuda_backend,
    parse_amp_dtype,
    resolve_device,
    save_state_dict_checkpoint,
    to_device_async,
)
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    get_task,
    sample_batch,
    sample_inputs,
    seed_step_generator,
    step_generator,
    task_targets,
)


@dataclass
class TrainConfig:
    steps: int = 10_000
    batch_size: int = 1024
    lr: float = DEFAULT_LR
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.25
    cooldown_z_loss: float = 1e-5
    seed: int = 0
    data_seed: int = 0
    eval_every: int = 500
    eval_samples: int = 16_384
    exact_eval_max: int = 100_000
    save_intermediate: int = 0
    device: str = "auto"
    compile: bool = False
    compile_mode: str = "default"
    amp_dtype: str = "none"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        return cls(**data)


def _flat(out: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Answers at every token count as separate examples: [B, T, C] -> [B T, C]."""
    if targets.dim() == 2 and out.dim() == 3:
        return out.reshape(-1, out.shape[-1]), targets.reshape(-1)
    if targets.dim() == 2 and out.dim() == 2 and out.shape == targets.shape:
        return out.reshape(-1, 1), targets.reshape(-1)
    return out, targets


def compute_loss(
    out: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
    *,
    z_loss_coef: float = 0.0,
) -> torch.Tensor:
    """Compute scalar loss tensor without forcing a device-to-host sync."""
    out, targets = _flat(out, targets)
    if task_type == "dist":
        loss = F.cross_entropy(out, targets)
        if z_loss_coef > 0.0:
            lse = torch.logsumexp(out, dim=-1)
            loss = loss + z_loss_coef * lse.square().mean()
        return loss
    return F.mse_loss(out.squeeze(-1), targets.float())


def compute_loss_and_metric(
    out: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
    *,
    z_loss_coef: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    out, targets = _flat(out, targets)
    if task_type == "dist":
        ce = F.cross_entropy(out, targets)
        acc = (out.argmax(dim=-1) == targets).float().mean().item()
        loss = ce + z_loss_coef * torch.logsumexp(out, dim=-1).square().mean() if z_loss_coef > 0.0 else ce
        return loss, ce.item(), acc
    preds = out.squeeze(-1)
    loss = F.mse_loss(preds, targets.float())
    loss_val = loss.item()
    rmse = math.sqrt(max(loss_val, 0.0))
    return loss, loss_val, rmse


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_samples: int = 16_384,
    batch_size: int = 2048,
    data_seed: int = 999_999,
    exact_eval_max: int = 100_000,
    device: torch.device | str | None = None,
    precomputed_exact: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict:
    """Evaluate exact population loss/metric (small discrete) or deterministic MC sample."""
    model.eval()
    dev = next(model.parameters()).device if device is None else torch.device(device)
    spec = get_task(cfg.task)

    exact = precomputed_exact is not None or can_enumerate_discrete(
        cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_eval_max
    )
    if exact:
        if precomputed_exact is not None:
            x_all, y_all = precomputed_exact
        else:
            x_all, y_all = enumerate_discrete(
                cfg.task,
                cfg.seq_len,
                input_range=cfg.input_range,
                max_total=exact_eval_max,
                device="cpu",
            )
        total = y_all.numel()
        total_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
        total_correct_t = torch.zeros((), dtype=torch.long, device=dev)
        for start in range(0, x_all.shape[0], batch_size):
            xb = x_all[start : start + batch_size].to(dev)
            yb = y_all[start : start + batch_size].to(dev)
            out, yb = _flat(model(xb), yb)
            if spec.task_type == "dist":
                total_loss_t += F.cross_entropy(out, yb, reduction="sum")
                total_correct_t += (out.argmax(dim=-1) == yb).sum()
            else:
                total_loss_t += F.mse_loss(out.squeeze(-1), yb.float(), reduction="sum")
        mean_loss = total_loss_t.item() / total
        result = {"loss": mean_loss, "exact": True, "n_eval": total}
        if spec.task_type == "dist":
            result["accuracy"] = total_correct_t.item() / total
        else:
            result["rmse"] = math.sqrt(max(mean_loss, 0.0))
        return result

    total, seen = 0, 0
    total_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
    total_correct_t = torch.zeros((), dtype=torch.long, device=dev)
    n_batches = math.ceil(n_samples / batch_size)
    for b_idx in range(n_batches):
        cur = min(batch_size, n_samples - seen)
        seen += cur
        gen = step_generator(data_seed, b_idx)
        xb, yb = sample_batch(
            cfg.task,
            cfg.seq_len,
            cur,
            generator=gen,
            device=dev,
            input_range=cfg.input_range,
        )
        out, yb = _flat(model(xb), yb)
        if spec.task_type == "dist":
            total_loss_t += F.cross_entropy(out, yb, reduction="sum")
            total_correct_t += (out.argmax(dim=-1) == yb).sum()
        else:
            total_loss_t += F.mse_loss(out.squeeze(-1), yb.float(), reduction="sum")
        total += yb.shape[0]

    mean_loss = total_loss_t.item() / total
    result = {"loss": mean_loss, "exact": False, "n_eval": total}
    if spec.task_type == "dist":
        result["accuracy"] = total_correct_t.item() / total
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
    save_state_dict_checkpoint(
        path,
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        model_cfg,
        train_cfg,
        n_params=count_parameters(model),
        step=step,
        eval_metrics=eval_metrics,
    )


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
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    amp_dt = parse_amp_dtype(train_cfg.amp_dtype)
    raw_model = build_model(model_cfg, seed=train_cfg.seed).to(dev)
    n_params = count_parameters(raw_model)

    config_doc = {
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "n_params": n_params,
        "device": str(dev),
    }
    (run_path / "config.json").write_text(json.dumps(config_doc, indent=2) + "\n")

    use_compile = bool(train_cfg.compile) and dev.type in ("cuda", "cpu")
    use_cudagraph = (
        use_compile and dev.type == "cuda" and train_cfg.compile_mode == "reduce-overhead"
    )
    optimizers = build_optimizers(
        raw_model,
        lr=train_cfg.lr,
        compile=use_compile,
        compile_mode=train_cfg.compile_mode,
        bf16_ns=(dev.type == "cuda" and amp_dt == torch.bfloat16),
    )
    model: nn.Module = (
        torch.compile(raw_model, mode=train_cfg.compile_mode) if use_compile else raw_model
    )
    schedule = WSDSchedule(
        total_steps=train_cfg.steps,
        warmup_frac=train_cfg.warmup_frac,
        cooldown_frac=train_cfg.cooldown_frac,
    )

    precomputed_exact: tuple[torch.Tensor, torch.Tensor] | None = None
    if can_enumerate_discrete(
        model_cfg.task,
        model_cfg.seq_len,
        input_range=model_cfg.input_range,
        max_total=train_cfg.exact_eval_max,
    ):
        precomputed_exact = enumerate_discrete(
            model_cfg.task,
            model_cfg.seq_len,
            input_range=model_cfg.input_range,
            max_total=train_cfg.exact_eval_max,
            device=dev,
        )

    save_steps: set[int] = set()
    if train_cfg.save_intermediate > 0 and train_cfg.steps > 1:
        for i in range(1, train_cfg.save_intermediate + 1):
            frac = i / (train_cfg.save_intermediate + 1)
            save_steps.add(max(1, round(frac * train_cfg.steps)))

    metrics_file = run_path / "metrics.jsonl"
    metric_name = "accuracy" if model_cfg.task_type == "dist" else "rmse"
    start_time = time.perf_counter()

    if verbose:
        if model_cfg.arch == "btga":
            arch_desc = (
                f"btga (d={model_cfg.d_model}, L={model_cfg.n_layers}, "
                f"H={model_cfg.n_heads}, mlp={model_cfg.mlp_dim})"
            )
        elif model_cfg.arch in ("hybrid", "khybrid"):
            blk_s = f"{model_cfg.n_blocks}x{model_cfg.layers_per_block}"
            lin_name = "bkda" if model_cfg.arch == "khybrid" else "bgdn"
            extra = ""
            if model_cfg.arch == "khybrid" and model_cfg.kda_decay_lower_bound is not None:
                extra = f", decay_lb={model_cfg.kda_decay_lower_bound:g}"
                if model_cfg.kda_safe_gate:
                    extra += " (safe_gate)"
            arch_desc = (
                f"{model_cfg.arch} (d={model_cfg.d_model}, blocks={blk_s}, "
                f"{lin_name}={model_cfg.gdn_heads}x{model_cfg.gdn_head_dim}, "
                f"btga={model_cfg.n_heads}x{model_cfg.head_dim}, "
                f"mlp={model_cfg.mlp_dim}, conv={model_cfg.gdn_conv_size}{extra})"
            )
        elif model_cfg.arch in ("bgdn", "bkda"):
            extra = ""
            if model_cfg.arch == "bkda" and model_cfg.kda_decay_lower_bound is not None:
                extra = f", decay_lb={model_cfg.kda_decay_lower_bound:g}"
                if model_cfg.kda_safe_gate:
                    extra += " (safe_gate)"
            arch_desc = (
                f"{model_cfg.arch} (d={model_cfg.d_model}, L={model_cfg.n_layers}, "
                f"H={model_cfg.gdn_heads}x{model_cfg.gdn_head_dim}, "
                f"mlp={model_cfg.mlp_dim}, conv={model_cfg.gdn_conv_size}{extra})"
            )
        else:
            arch_desc = f"rnn (h={model_cfg.d_model})"
        comp_tag = " [compiled]" if train_cfg.compile else ""
        print(
            f"Training {arch_desc} "
            f"on {model_cfg.task} L={model_cfg.seq_len} | params={n_params} | "
            f"opt=NorMuonH+NAdam (base_lr={train_cfg.lr:g}, WSD 1-sqrt) | device={dev}{comp_tag}"
        )

    last_eval: dict = {}
    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    batch_gen = torch.Generator(device="cpu")
    async_prefetch = dev.type in ("cuda", "mps")

    def _next_batch(step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seed_step_generator(batch_gen, train_cfg.data_seed, step_idx)
        xb, spec, high = sample_inputs(
            model_cfg.task,
            model_cfg.seq_len,
            train_cfg.batch_size,
            generator=batch_gen,
            input_range=model_cfg.input_range,
        )
        if dev.type == "mps":
            x_dev = xb.to(dev, non_blocking=True)
            return x_dev, task_targets(spec, x_dev, high)
        if dev.type == "cuda":
            x_dev = to_device_async(xb, dev)
            return x_dev, task_targets(spec, x_dev, high)
        return xb, task_targets(spec, xb, high)

    raw_model.train()
    rates: dict[str, float] = {}
    last_mult: float | None = None
    next_batch = _next_batch(0) if (async_prefetch and train_cfg.steps >= 1) else None

    with metrics_file.open("w") as f_log:
        for step in range(1, train_cfg.steps + 1):
            mult = schedule.multiplier(step)
            if mult != last_mult:
                rates = apply_schedule(optimizers, schedule, step)
                last_mult = mult

            if async_prefetch:
                assert next_batch is not None
                x, targets = next_batch
            else:
                x, targets = _next_batch(step - 1)

            if use_cudagraph:
                torch.compiler.cudagraph_mark_step_begin()

            with autocast_ctx(dev, amp_dt):
                out = model(x)
            out_f = out.float() if out.dtype != torch.float32 else out
            is_eval = (
                step == 1
                or step == train_cfg.steps
                or (train_cfg.eval_every > 0 and step % train_cfg.eval_every == 0)
            )
            z_coef = (
                train_cfg.cooldown_z_loss
                if (train_cfg.cooldown_z_loss > 0.0 and schedule.phase(step) == "cooldown")
                else 0.0
            )
            if is_eval:
                loss, train_loss_val, batch_metric = compute_loss_and_metric(
                    out_f, targets, model_cfg.task_type, z_loss_coef=z_coef
                )
            else:
                loss = compute_loss(out_f, targets, model_cfg.task_type, z_loss_coef=z_coef)
                train_loss_val = 0.0
                batch_metric = 0.0

            for p in trainable_params:
                p.grad = None
            loss.backward()
            for opt in optimizers:
                opt.step()

            # Overlap next step's CPU sampling with asynchronous GPU execution.
            if async_prefetch and step < train_cfg.steps:
                next_batch = _next_batch(step)

            if is_eval:
                ev = evaluate(
                    raw_model,
                    model_cfg,
                    n_samples=train_cfg.eval_samples,
                    exact_eval_max=train_cfg.exact_eval_max,
                    device=dev,
                    precomputed_exact=precomputed_exact,
                )
                raw_model.train()
                last_eval = ev
                elapsed = time.perf_counter() - start_time
                record = {
                    "step": step,
                    "phase": schedule.phase(step),
                    "elapsed_s": round(elapsed, 3),
                    "lr_nadam": rates["nadam"],
                    "lr_normuonh": rates["normuonh"],
                    "train_loss": train_loss_val,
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
                        f"step {step:>6d}/{train_cfg.steps} ({schedule.phase(step):<8s}) | "
                        f"train_loss={train_loss_val:.4f} | "
                        f"eval_loss({tag})={ev['loss']:.4f} | "
                        f"eval_{metric_name}={ev[metric_name]:.4f} | "
                        f"t={elapsed:.1f}s"
                    )

            if step in save_steps:
                ev_ckpt = last_eval if is_eval else evaluate(
                    raw_model,
                    model_cfg,
                    n_samples=train_cfg.eval_samples,
                    exact_eval_max=train_cfg.exact_eval_max,
                    device=dev,
                    precomputed_exact=precomputed_exact,
                )
                raw_model.train()
                save_checkpoint(
                    run_path / f"checkpoint_step{step}.pt",
                    raw_model,
                    model_cfg,
                    train_cfg,
                    step=step,
                    eval_metrics=ev_ckpt,
                )

    ckpt_path = run_path / "checkpoint.pt"
    save_checkpoint(
        ckpt_path,
        raw_model,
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
