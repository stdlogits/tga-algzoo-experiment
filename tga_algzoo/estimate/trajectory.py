"""Training-trajectory ("inductive step") benchmark for zero-sample mechanistic estimation.

Trains a model from random initialization to convergence using the repository's standard
NorMuonH + NAdam WSD loop, captures raw *unsimplified* `etaoin.Listing` checkpoints along the
SGD trajectory, and evaluates Tier 2 zero-sample mechanistic estimation at every checkpoint:
- Automatic zero-sample regime promotion (`auto_m`: 0 -> 1 -> 2) via L1 score sharpness
  and L0->L1 impulse coupling.
- Pointwise and cumulative squared error (CSE) vs equal-FLOP Monte Carlo on:
  1. Model-level expected logits (strictly using `auto_m` with zero task info).
  2. Task-level expected accuracy and cross-entropy (using `m = max(auto_m, target_rank)` so
     early smooth checkpoints still evaluate through smooth Schwinger-Laplace softmax).
- Inductive step tracking: correlation and RMSE of step-to-step deltas `mu(t_{k+1}) - mu(t_k)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..etaoin import asm
from ..models.arch import ModelConfig, build_model
from ..models.optim import WSDSchedule, apply_schedule, build_optimizers
from ..models.tasks import sample_batch, step_generator
from ..models.train import compute_loss
from ..runtime import resolve_device
from .advice import StructuralAdvice, extract_tier2_advice
from .propagator import EstimateConfig, estimate_listing


@dataclass
class TrajectoryPoint:
    step: int
    # Pure zero-sample structural order parameters from Tier 2 advice
    auto_m: int
    max_score_std: float
    max_sharp_imp_dsc: float
    sharp_heads: list[tuple[int, int]]
    advice_equiv_mc: float
    # Ground truth (high-precision MC on fixed held-out batch)
    gt_acc: float
    gt_ce: float
    gt_ce_var: float
    gt_logits_mean: np.ndarray
    gt_logits_var: float
    # Label-free estimate (strictly at auto_m, zero task info)
    est_logits_auto: np.ndarray
    equiv_mc_auto: float
    logits_mse_auto: float
    mc_logits_mse_auto: float
    # Task-level estimate (at m = max(auto_m, target_rank); still uses smooth SL when L1 is smooth)
    task_m: int
    est_acc: float
    est_ce: float
    equiv_mc_task: float
    acc_sq_err: float
    mc_acc_mse_same_flops: float
    ce_sq_err: float
    mc_ce_mse_same_flops: float


@dataclass
class TrajectoryResult:
    name: str
    task: str
    model_cfg: ModelConfig
    points: list[TrajectoryPoint] = field(default_factory=list)
    # Cumulative Squared Error (CSE) summary across all checkpoints
    cse_logits_auto: float = 0.0
    mc_cse_logits_auto: float = 0.0
    cum_flop_adv_logits_auto: float = 0.0
    cse_acc: float = 0.0
    mc_cse_acc: float = 0.0
    cum_flop_adv_acc: float = 0.0
    cse_ce: float = 0.0
    mc_cse_ce: float = 0.0
    cum_flop_adv_ce: float = 0.0
    # Inductive step (step-to-step delta) tracking
    delta_acc_corr: float = float("nan")
    delta_acc_rmse: float = float("nan")
    delta_ce_corr: float = float("nan")
    delta_ce_rmse: float = float("nan")


def _task_target_fn(task: str):
    if task == "argmax":
        return 1, (lambda j: j[0])
    if task == "2nd_argmax":
        return 2, (lambda j: j[1])
    raise ValueError(f"Unsupported trajectory task: {task}")


def evaluate_checkpoint_listing(
    lst: asm.Listing,
    *,
    step: int,
    task: str,
    x_gt: torch.Tensor,
    y_gt: torch.Tensor,
    model_logits: torch.Tensor,
    cfg_auto: EstimateConfig,
    cfg_task: EstimateConfig,
    include_advice_flops: bool = True,
) -> TrajectoryPoint:
    """Evaluate a raw unsimplified listing checkpoint with pure Tier 2 zero-sample estimation."""
    target_rank, target_fn = _task_target_fn(task)

    # Ground-truth statistics on held-out inputs
    lg_np = model_logits.detach().cpu().numpy().astype(np.float64)
    gt_logits_mean = lg_np.mean(axis=0)
    gt_logits_var = float(lg_np.var(axis=0).mean())
    gt_acc = float((model_logits.argmax(dim=-1) == y_gt).float().mean().item())
    ce_per = F.cross_entropy(model_logits, y_gt, reduction="none").detach().cpu().numpy().astype(np.float64)
    gt_ce = float(ce_per.mean())
    gt_ce_var = float(ce_per.var())

    # 1. Pure Tier 2 zero-sample structural advice
    adv: StructuralAdvice = extract_tier2_advice(lst)

    # 2. Label-free model-level estimation strictly at auto_m
    res_auto = estimate_listing(
        lst,
        adv,
        target_fn=None,
        cfg=EstimateConfig(
            q_bulk=cfg_auto.q_bulk,
            q_piv1=cfg_auto.q_piv1,
            q_piv2=cfg_auto.q_piv2,
            q_next=cfg_auto.q_next,
            q_lap=cfg_auto.q_lap,
            q_act=cfg_auto.q_act,
            q_readout=cfg_auto.q_readout,
            track_bulk_var=cfg_auto.track_bulk_var,
            track_kv_var=cfg_auto.track_kv_var,
            fast_dirty_conv=cfg_auto.fast_dirty_conv,
            resolve_contender=cfg_auto.resolve_contender,
            contender_mode=cfg_auto.contender_mode,
            pivot_order_override=adv.pivot_order,
        ),
    )
    adv_equiv = float(adv.advice_flops) / max(float(res_auto.forward_flops), 1.0)
    equiv_auto = res_auto.equiv_mc_samples + (adv_equiv if include_advice_flops else 0.0)
    logits_mse_auto = float(np.mean((res_auto.expected_logits - gt_logits_mean) ** 2))
    mc_logits_mse_auto = gt_logits_var / max(equiv_auto, 1e-9)

    # 3. Task-level accuracy & CE estimation at m = max(auto_m, target_rank)
    task_m = max(adv.pivot_order, target_rank)
    res_task = estimate_listing(
        lst,
        adv,
        target_fn=target_fn,
        cfg=EstimateConfig(
            q_bulk=cfg_task.q_bulk,
            q_piv1=cfg_task.q_piv1 if task_m == 1 else min(cfg_task.q_piv1, 2),
            q_piv2=cfg_task.q_piv2,
            q_next=cfg_task.q_next,
            q_lap=cfg_task.q_lap,
            q_act=cfg_task.q_act,
            q_readout=cfg_task.q_readout,
            track_bulk_var=cfg_task.track_bulk_var,
            track_kv_var=cfg_task.track_kv_var,
            fast_dirty_conv=cfg_task.fast_dirty_conv,
            resolve_contender=cfg_task.resolve_contender,
            contender_mode=cfg_task.contender_mode,
            pivot_order_override=task_m,
        ),
    )
    equiv_task = res_task.equiv_mc_samples + (adv_equiv if include_advice_flops else 0.0)
    est_acc = float(res_task.expected_accuracy if res_task.expected_accuracy is not None else 0.0)
    est_ce = float(res_task.expected_ce if res_task.expected_ce is not None else 0.0)
    acc_sq_err = (est_acc - gt_acc) ** 2
    mc_acc_mse = (gt_acc * (1.0 - gt_acc)) / max(equiv_task, 1e-9)
    ce_sq_err = (est_ce - gt_ce) ** 2
    mc_ce_mse = gt_ce_var / max(equiv_task, 1e-9)

    return TrajectoryPoint(
        step=step,
        auto_m=adv.pivot_order,
        max_score_std=adv.max_score_std,
        max_sharp_imp_dsc=adv.max_sharp_imp_dsc,
        sharp_heads=sorted(adv.sharp_attn_heads.keys()),
        advice_equiv_mc=adv_equiv,
        gt_acc=gt_acc,
        gt_ce=gt_ce,
        gt_ce_var=gt_ce_var,
        gt_logits_mean=gt_logits_mean,
        gt_logits_var=gt_logits_var,
        est_logits_auto=res_auto.expected_logits,
        equiv_mc_auto=equiv_auto,
        logits_mse_auto=logits_mse_auto,
        mc_logits_mse_auto=mc_logits_mse_auto,
        task_m=task_m,
        est_acc=est_acc,
        est_ce=est_ce,
        equiv_mc_task=equiv_task,
        acc_sq_err=acc_sq_err,
        mc_acc_mse_same_flops=mc_acc_mse,
        ce_sq_err=ce_sq_err,
        mc_ce_mse_same_flops=mc_ce_mse,
    )


def run_trajectory_experiment(
    model_cfg: ModelConfig,
    *,
    name: str,
    steps: int = 6000,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    cooldown_z_loss: float = 1e-5,
    seed: int = 4,
    checkpoint_steps: list[int] | None = None,
    n_gt_samples: int = 16384,
    cfg_auto: EstimateConfig | None = None,
    cfg_task: EstimateConfig | None = None,
    device: str = "auto",
    include_advice_flops: bool = True,
    save_dir: str | Path | None = None,
) -> TrajectoryResult:
    """Train from step 0 -> `steps` and evaluate Tier 2 zero-sample estimation at every checkpoint."""
    dev = resolve_device(device)
    if checkpoint_steps is None:
        checkpoint_steps = [0, 25, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4500, steps]
    ckpt_set = sorted(set(s for s in checkpoint_steps if 0 <= s <= steps))

    if cfg_auto is None:
        cfg_auto = EstimateConfig(q_bulk=5, q_piv1=3, q_piv2=2, q_lap=5, track_bulk_var=False)
    if cfg_task is None:
        cfg_task = EstimateConfig(q_bulk=5, q_piv1=3, q_piv2=2, q_lap=5, track_bulk_var=False)

    # Fixed held-out ground-truth batch
    gen_gt = step_generator(999_999, 0)
    x_gt, y_gt = sample_batch(
        model_cfg.task,
        model_cfg.seq_len,
        n_gt_samples,
        generator=gen_gt,
        device=dev,
        input_range=model_cfg.input_range,
    )

    model = build_model(model_cfg, seed=seed).to(dev)
    optimizers = build_optimizers(model, lr=lr)
    schedule = WSDSchedule(total_steps=steps, warmup_frac=0.02, cooldown_frac=0.25)

    points: list[TrajectoryPoint] = []

    save_path = Path(save_dir) if save_dir is not None else None
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

    def _capture(step: int) -> None:
        model.eval()
        with torch.inference_mode():
            lg = model(x_gt)
            if lg.ndim == 3:
                lg = lg[:, -1]
        model_cpu = build_model(model_cfg, seed=seed)
        model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        model_cpu.eval()
        lst = asm.disassemble(model_cpu)
        if save_path is not None:
            (save_path / f"step_{step:05d}.etaoin").write_text(asm.format_listing(lst))
        pt = evaluate_checkpoint_listing(
            lst,
            step=step,
            task=model_cfg.task,
            x_gt=x_gt,
            y_gt=y_gt,
            model_logits=lg,
            cfg_auto=cfg_auto,
            cfg_task=cfg_task,
            include_advice_flops=include_advice_flops,
        )
        points.append(pt)
        model.train()

    if 0 in ckpt_set:
        _capture(0)

    for step in range(1, steps + 1):
        apply_schedule(optimizers, schedule, step)
        gen = step_generator(seed, step - 1)
        xb, yb = sample_batch(
            model_cfg.task,
            model_cfg.seq_len,
            batch_size,
            generator=gen,
            device=dev,
            input_range=model_cfg.input_range,
        )
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        out = model(xb)
        z_coef = cooldown_z_loss if (cooldown_z_loss > 0.0 and schedule.phase(step) == "cooldown") else 0.0
        loss = compute_loss(out, yb, "dist", z_loss_coef=z_coef)
        loss.backward()
        for opt in optimizers:
            opt.step()

        if step in ckpt_set:
            _capture(step)

    # Aggregate CSE & inductive-step delta metrics
    cse_lg = float(sum(p.logits_mse_auto for p in points))
    mc_cse_lg = float(sum(p.mc_logits_mse_auto for p in points))
    cse_acc = float(sum(p.acc_sq_err for p in points))
    mc_cse_acc = float(sum(p.mc_acc_mse_same_flops for p in points))
    cse_ce = float(sum(p.ce_sq_err for p in points))
    mc_cse_ce = float(sum(p.mc_ce_mse_same_flops for p in points))

    d_gt_acc = np.diff([p.gt_acc for p in points])
    d_est_acc = np.diff([p.est_acc for p in points])
    d_gt_ce = np.diff([p.gt_ce for p in points])
    d_est_ce = np.diff([p.est_ce for p in points])

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    return TrajectoryResult(
        name=name,
        task=model_cfg.task,
        model_cfg=model_cfg,
        points=points,
        cse_logits_auto=cse_lg,
        mc_cse_logits_auto=mc_cse_lg,
        cum_flop_adv_logits_auto=mc_cse_lg / max(cse_lg, 1e-18),
        cse_acc=cse_acc,
        mc_cse_acc=mc_cse_acc,
        cum_flop_adv_acc=mc_cse_acc / max(cse_acc, 1e-18),
        cse_ce=cse_ce,
        mc_cse_ce=mc_cse_ce,
        cum_flop_adv_ce=mc_cse_ce / max(cse_ce, 1e-18),
        delta_acc_corr=_corr(d_gt_acc, d_est_acc),
        delta_acc_rmse=float(np.sqrt(np.mean((d_est_acc - d_gt_acc) ** 2))) if len(d_gt_acc) else float("nan"),
        delta_ce_corr=_corr(d_gt_ce, d_est_ce),
        delta_ce_rmse=float(np.sqrt(np.mean((d_est_ce - d_gt_ce) ** 2))) if len(d_gt_ce) else float("nan"),
    )
