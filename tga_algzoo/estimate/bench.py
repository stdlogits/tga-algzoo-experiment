"""ARC-style mechanistic estimation benchmark harness.

Evaluates zero-sample deductive estimation `G(theta', pi, budget)` against Monte Carlo sampling on:
1. Weight-noise ensemble (`theta^(k) = theta + xi^(k)`): MSE vs FLOPs & correlation `R^2` across
   noise draws (ARC's AlgZoo footnote [9] protocol — prevents memorizing one scalar accuracy).
2. Low-probability tail / error-rate estimation: relative error on `p_err` and margin tails
   `P(margin < -tau)` where Monte Carlo suffers catastrophic `1/sqrt(N*p)` relative variance.
3. Expected logits `E[M_theta(x)]` and cross-entropy loss `E[CE]`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from ..etaoin import asm, interp
from .advice import StructuralAdvice, extract_tier1_advice
from .propagator import EstimateConfig, estimate_listing


def perturb_listing_weights(
    lst: asm.Listing,
    noise_std: float,
    rng: np.random.Generator,
    *,
    relative: bool = True,
) -> asm.Listing:
    """Create a noisy copy `theta' = theta + xi` perturbing all live weight tensors."""
    out = lst.copy()

    def _add(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None or arr.size == 0:
            return arr
        a = arr.astype(np.float64)
        mask = np.abs(a) > 1e-7
        if not mask.any():
            return arr
        scale = float(np.sqrt(np.mean(a[mask] ** 2))) if relative else 1.0
        noise = rng.normal(0.0, noise_std * scale, size=a.shape)
        res = a + noise * mask
        return res.astype(arr.dtype)

    out.embed = _add(out.embed)
    out.val_bias = _add(out.val_bias)
    out.reads = _add(out.reads)
    for ly in out.layers:
        ly.q = _add(ly.q)
        ly.k = _add(ly.k)
        ly.B = _add(ly.B)
        ly.ov = _add(ly.ov)
        ly.mlp = _add(ly.mlp)
        ly.gamma = _add(ly.gamma)
        ly.q_conv = _add(ly.q_conv)
        ly.k_conv = _add(ly.k_conv)
        ly.v_conv = _add(ly.v_conv)
        ly.a_read = _add(ly.a_read)
        ly.b_read = _add(ly.b_read)
    return out


@dataclass
class NoiseBenchmarkResult:
    model_name: str
    n_models: int
    noise_std: float
    gt_accs: list[float]
    est_accs: list[float]
    gt_ces: list[float]
    est_ces: list[float]
    gt_tails: dict[float, list[float]] = field(default_factory=dict)
    est_tails: dict[float, list[float]] = field(default_factory=dict)
    mean_flops: float = 0.0
    mean_equiv_mc: float = 0.0
    # Summary stats
    acc_mse_est: float = 0.0
    acc_mse_mc_same_flops: float = 0.0
    acc_r2: float = 0.0
    acc_corr: float = 0.0
    ce_mse_est: float = 0.0
    ce_mse_mc_same_flops: float = 0.0
    logits_mse_est: float = 0.0
    logits_mse_mc_same_flops: float = 0.0
    flop_advantage_acc: float = 0.0
    flop_advantage_ce: float = 0.0
    flop_advantage_logits: float = 0.0


def run_weight_noise_benchmark(
    lst: asm.Listing,
    model_name: str,
    *,
    task: str,
    noise_std: float = 0.08,
    n_draws: int = 20,
    n_gt_samples: int = 32768,
    cfg: EstimateConfig | None = None,
    advice: StructuralAdvice | None = None,
    seed: int = 0,
    tail_thresholds: tuple[float, ...] = (0.0, 2.0),
) -> NoiseBenchmarkResult:
    """Run ARC's weight-noise MSE-vs-FLOPs benchmark comparing our deductive estimator to MC.

    Advice `pi` is extracted ONCE from the clean model `lst` (NEVER re-extracted on noisy draws!).
    """
    if advice is None:
        advice = extract_tier1_advice(lst, seed=seed)
    if cfg is None:
        cfg = EstimateConfig(tail_margin_thresholds=tail_thresholds)
    else:
        cfg = EstimateConfig(**{**cfg.__dict__, "tail_margin_thresholds": tail_thresholds})

    if task == "argmax":
        tgt_fn: Callable[[tuple[int, ...]], int] = lambda p: p[0]
        y_gt_fn = lambda x: torch.argmax(x, dim=-1)
    elif task == "2nd_argmax":
        tgt_fn = lambda p: p[1]
        y_gt_fn = lambda x: torch.argsort(x, dim=-1)[:, -2]
    else:
        raise ValueError(f"Unsupported benchmark task: {task}")

    rng = np.random.default_rng(seed)
    # Fixed large evaluation batch for low-noise ground truth (NEVER seen by estimator!)
    torch.manual_seed(seed + 10000)
    x_gt = torch.randn(n_gt_samples, lst.n)
    y_gt = y_gt_fn(x_gt)
    idx_ar = torch.arange(n_gt_samples)

    gt_accs, est_accs = [], []
    gt_ces, est_ces = [], []
    mc_acc_vars, mc_ce_vars, mc_lg_vars = [], [], []
    est_lg_sq_errs = []
    flops_list, equiv_list = [], []
    gt_tails: dict[float, list[float]] = {tau: [] for tau in tail_thresholds}
    est_tails: dict[float, list[float]] = {tau: [] for tau in tail_thresholds}

    for k in range(n_draws):
        lst_k = lst if k == 0 else perturb_listing_weights(lst, noise_std, rng, relative=True)

        # Ground truth via huge MC batch (scoring only!)
        run_gt = interp.interpret(lst_k, x_gt, logits_only=True)
        lg_gt = run_gt.logits[:, -1, :] if run_gt.logits.ndim == 3 else run_gt.logits
        preds = lg_gt.argmax(dim=-1)
        correct = (preds == y_gt).float()
        acc_k = float(correct.mean().item())
        ce_per = torch.nn.functional.cross_entropy(lg_gt, y_gt, reduction="none")
        ce_k = float(ce_per.mean().item())
        ce_var_k = float(ce_per.var(unbiased=False).item())
        mu_lg_k = lg_gt.mean(dim=0).numpy()
        lg_var_k = float(lg_gt.var(dim=0, unbiased=False).mean().item())

        # Exact margin = l_target - max_{c != target} l_c
        l_tgt = lg_gt[idx_ar, y_gt]
        lg_masked = lg_gt.clone()
        lg_masked[idx_ar, y_gt] = -1e9
        margin = l_tgt - lg_masked.max(dim=-1).values
        for tau in tail_thresholds:
            gt_tails[tau].append(float((margin < -tau).float().mean().item()))

        # Zero-sample mechanistic estimate!
        res = estimate_listing(lst_k, advice, target_fn=tgt_fn, cfg=cfg)

        gt_accs.append(acc_k)
        est_accs.append(float(res.expected_accuracy))
        gt_ces.append(ce_k)
        est_ces.append(float(res.expected_ce))
        est_lg_sq_errs.append(float(np.mean((res.expected_logits - mu_lg_k) ** 2)))
        for tau in tail_thresholds:
            est_tails[tau].append(float(res.tail_probs.get(tau, 0.0)))

        flops_list.append(float(res.flops))
        equiv_list.append(float(res.equiv_mc_samples))
        N_eq = max(float(res.equiv_mc_samples), 1.0)
        mc_acc_vars.append(acc_k * (1.0 - acc_k) / N_eq)
        mc_ce_vars.append(ce_var_k / N_eq)
        mc_lg_vars.append(lg_var_k / N_eq)

    gt_a = np.array(gt_accs)
    es_a = np.array(est_accs)
    gt_c = np.array(gt_ces)
    es_c = np.array(est_ces)

    acc_mse = float(np.mean((es_a - gt_a) ** 2))
    acc_mse_mc = float(np.mean(mc_acc_vars))
    var_gt_a = float(np.var(gt_a))
    acc_r2 = 1.0 - acc_mse / max(var_gt_a, 1e-12)
    acc_corr = float(np.corrcoef(gt_a, es_a)[0, 1]) if (np.std(gt_a) > 1e-9 and np.std(es_a) > 1e-9) else 0.0

    ce_mse = float(np.mean((es_c - gt_c) ** 2))
    ce_mse_mc = float(np.mean(mc_ce_vars))
    lg_mse = float(np.mean(est_lg_sq_errs))
    lg_mse_mc = float(np.mean(mc_lg_vars))

    return NoiseBenchmarkResult(
        model_name=model_name,
        n_models=n_draws,
        noise_std=noise_std,
        gt_accs=gt_accs,
        est_accs=est_accs,
        gt_ces=gt_ces,
        est_ces=est_ces,
        gt_tails=gt_tails,
        est_tails=est_tails,
        mean_flops=float(np.mean(flops_list)),
        mean_equiv_mc=float(np.mean(equiv_list)),
        acc_mse_est=acc_mse,
        acc_mse_mc_same_flops=acc_mse_mc,
        acc_r2=acc_r2,
        acc_corr=acc_corr,
        ce_mse_est=ce_mse,
        ce_mse_mc_same_flops=ce_mse_mc,
        logits_mse_est=lg_mse,
        logits_mse_mc_same_flops=lg_mse_mc,
        flop_advantage_acc=acc_mse_mc / max(acc_mse, 1e-15),
        flop_advantage_ce=ce_mse_mc / max(ce_mse, 1e-15),
        flop_advantage_logits=lg_mse_mc / max(lg_mse, 1e-15),
    )
