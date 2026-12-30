"""Unit tests for zero-sample mechanistic estimation (`tga_algzoo.estimate`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tga_algzoo.estimate import (
    EstimateConfig,
    estimate_listing,
    extract_tier1_advice,
    extract_tier2_advice,
    listing_forward_flops,
)
from tga_algzoo.estimate.bench import run_weight_noise_benchmark
from tga_algzoo.estimate.flops import FlopCounter
from tga_algzoo.estimate.primitives import (
    bulk_max_quad,
    gaussian_argmax_prob,
    gaussian_ce_loss,
    order_stat_top1_quad,
    order_stat_top2_quad,
    rmsnorm_pushforward,
    schwinger_laplace_softmax,
    silu_moments,
    swiglu_moments,
    trunc_norm_moments,
    trunc_norm_quad,
)
from tga_algzoo.etaoin import asm, interp
from tga_algzoo.models.arch import ModelConfig, build_model


def test_trunc_norm_and_order_stat_quadratures() -> None:
    # Truncated normal exact moments vs quadrature
    mu, var = trunc_norm_moments(1.1)
    xq, wq = trunc_norm_quad(1.1, q=15)
    assert math.isclose(float(np.sum(wq)), 1.0, rel_tol=1e-10)
    assert abs(float(np.sum(wq * xq)) - mu) < 2e-3
    assert abs(float(np.sum(wq * (xq - mu) ** 2)) - var) < 1e-2

    # Order-stat top-1 and top-2 exact means vs large MC check
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50000, 8))
    Xs = np.sort(X, axis=1)
    x1, w1 = order_stat_top1_quad(8, q=9)
    assert math.isclose(float(w1.sum()), 1.0, rel_tol=1e-10)
    assert abs(float(np.sum(w1 * x1)) - float(Xs[:, -1].mean())) < 0.02

    x1_2, x2_2, w12 = order_stat_top2_quad(8, q1=6, q2=6)
    assert math.isclose(float(w12.sum()), 1.0, rel_tol=1e-10)
    assert np.all(x1_2 >= x2_2 - 1e-12)
    assert abs(float(np.sum(w12 * x1_2)) - float(Xs[:, -1].mean())) < 0.02
    assert abs(float(np.sum(w12 * x2_2)) - float(Xs[:, -2].mean())) < 0.02

    # Bulk max quadrature
    un, uw = bulk_max_quad(1.0, 6, q=7)
    assert math.isclose(float(uw.sum()), 1.0, rel_tol=1e-10)
    assert np.all(un <= 1.0 + 1e-9)


def test_stein_and_schwinger_primitives() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(0.5, 1.2, size=80000)
    y = z / (1.0 + np.exp(-z))
    m_y, v_y, g_y = silu_moments(np.array([0.5]), np.array([1.2**2]), q=9)
    assert abs(float(m_y[0]) - float(y.mean())) < 0.02
    assert abs(float(v_y[0]) - float(y.var())) < 0.05
    # Stein's lemma: Cov(SiLU(Z), Z) / Var(Z) == E[SiLU'(Z)]
    cov_zy = float(np.mean((y - y.mean()) * (z - z.mean())))
    assert abs(float(g_y[0]) - cov_zy / float(z.var())) < 0.02

    # SwiGLU exact correlated pushforward
    cov2 = np.array([[1.0, 0.6], [0.6, 1.4]])
    G, U = rng.multivariate_normal([0.3, -0.4], cov2, size=80000).T
    H = (G / (1.0 + np.exp(-G))) * U
    mh, vh, _, _ = swiglu_moments(
        np.array([0.3]), np.array([1.0]), np.array([-0.4]), np.array([1.4]), np.array([0.6]), q=9
    )
    assert abs(float(mh[0]) - float(H.mean())) < 0.03
    assert abs(float(vh[0]) - float(H.var())) < 0.08

    # Schwinger-Laplace softmax expectation vs MC
    xq, wq = trunc_norm_quad(float("inf"), q=9)
    Z_det = np.array([math.exp(1.2)])
    V_det = np.array([[2.0, -1.0]])
    # 3 independent bulk positions with Z_j = exp(0.8 * x_j), V_j = [x_j, x_j^2]
    Z_b = np.tile(np.exp(0.8 * xq)[None, :], (3, 1))
    V_b = np.tile(np.stack([xq, xq * xq], axis=-1)[None, :, :], (3, 1, 1))
    o_sl, a_det = schwinger_laplace_softmax(Z_det, V_det, Z_b, V_b, wq, q_lap=14)
    xb = rng.standard_normal((50000, 3))
    Zb_mc = np.exp(0.8 * xb)
    Ztot = Z_det[0] + Zb_mc.sum(axis=1)
    a_det_mc = float(np.mean(Z_det[0] / Ztot))
    o0_mc = float(np.mean((Z_det[0] * 2.0 + (Zb_mc * xb).sum(axis=1)) / Ztot))
    assert abs(float(a_det[0]) - a_det_mc) < 0.01
    assert abs(float(o_sl[0]) - o0_mc) < 0.02

    # Analytical Gaussian argmax prob & CE loss
    mu = np.array([1.5, 0.2, -0.3, 0.8])
    A = np.array([[1.0, 0.3, 0.1, 0.2], [0.0, 0.8, 0.2, 0.1], [0.0, 0.0, 0.9, 0.3], [0.0, 0.0, 0.0, 0.7]])
    cov = A @ A.T
    S = rng.multivariate_normal(mu, cov, size=60000)
    p_mc = float((S.argmax(axis=1) == 0).mean())
    p_an = gaussian_argmax_prob(mu, cov, 0, q=11)
    assert abs(p_an - p_mc) < 0.02
    lse = np.log(np.exp(S - S.max(axis=1, keepdims=True)).sum(axis=1)) + S.max(axis=1)
    ce_mc = float(np.mean(lse - S[:, 0]))
    ce_an = gaussian_ce_loss(mu, cov, 0, q=9)
    assert abs(ce_an - ce_mc) < 0.05

    # RMSNorm pushforward
    mu_r = np.array([1.2, -0.8, 0.5, 0.3])
    cov_r = 0.04 * np.eye(4)
    my_r, cy_r, _ = rmsnorm_pushforward(mu_r, cov_r)
    Xr = rng.multivariate_normal(mu_r, cov_r, size=40000)
    Yr = Xr / np.sqrt(np.mean(Xr * Xr, axis=1, keepdims=True) + 1e-6)
    assert np.linalg.norm(my_r - Yr.mean(0)) < 0.02
    assert np.linalg.norm(np.diag(cy_r) - Yr.var(0)) < 0.02


def test_random_btga_and_hybrid_zero_sample_estimation() -> None:
    for arch in ("btga", "hybrid"):
        torch.manual_seed(3)
        mcfg = ModelConfig(
            task="argmax",
            seq_len=5,
            arch=arch,
            d_model=8,
            n_layers=2,
            n_heads=2,
            mlp_dim=16,
            causal=(arch == "hybrid"),
            pos_embed=(arch == "btga"),
            readout="last",
        )
        model = build_model(mcfg)
        lst = asm.disassemble(model)
        assert listing_forward_flops(lst) > 0

        adv1 = extract_tier1_advice(lst, n_probe=32, seed=0)
        adv2 = extract_tier2_advice(lst)
        assert adv1.tier == "tier1" and adv2.tier == "tier2"
        assert adv2.advice_bits_approx > 0

        cfg = EstimateConfig(q_bulk=5, q_lap=6, track_bulk_var=False, pivot_order_override=0)
        res = estimate_listing(lst, adv2, target_fn=None, cfg=cfg)
        assert res.flops > 0 and res.equiv_mc_samples > 0
        assert res.expected_logits.shape == (lst.out,)
        assert np.all(np.isfinite(res.expected_logits))

        # Verify expected logits are close to MC truth
        torch.manual_seed(99)
        x = torch.randn(4096, lst.n)
        lg = interp.interpret(lst, x, logits_only=True).logits
        if lg.ndim == 3:
            lg = lg[:, -1]
        mu_gt = lg.mean(0).numpy()
        assert float(np.sqrt(np.mean((res.expected_logits - mu_gt) ** 2))) < 0.15


def test_weight_noise_benchmark_smoke() -> None:
    torch.manual_seed(5)
    mcfg = ModelConfig(
        task="argmax",
        seq_len=4,
        arch="hybrid",
        d_model=4,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        causal=True,
        pos_embed=False,
        readout="last",
    )
    lst = asm.disassemble(build_model(mcfg))
    adv2 = extract_tier2_advice(lst, pivot_order=1)
    cfg = EstimateConfig(q_bulk=5, q_piv1=3, q_lap=5, track_bulk_var=False, pivot_order_override=1)
    res = run_weight_noise_benchmark(
        lst,
        "smoke_hybrid",
        task="argmax",
        noise_std=0.05,
        n_draws=3,
        n_gt_samples=512,
        cfg=cfg,
        advice=adv2,
        seed=0,
        tail_thresholds=(0.0,),
    )
    assert res.n_models == 3
    assert res.mean_flops > 0
    assert all(0.0 <= a <= 1.0 for a in res.est_accs)


def test_single_pivot_prefix_and_pooled_contender() -> None:
    torch.manual_seed(7)
    mcfg = ModelConfig(
        task="2nd_argmax",
        seq_len=6,
        arch="hybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
        causal=True,
        pos_embed=False,
        readout="last",
    )
    lst = asm.disassemble(build_model(mcfg))
    adv = extract_tier2_advice(lst, pivot_order=2)
    # Run m=2 with no contender and pooled contender; check finiteness and sanity
    cfg_no = EstimateConfig(
        q_bulk=5, q_piv1=2, q_piv2=2, q_lap=5, track_bulk_var=False,
        resolve_contender=False, pivot_order_override=2,
    )
    cfg_pool = EstimateConfig(
        q_bulk=5, q_piv1=2, q_piv2=2, q_lap=5, track_bulk_var=False,
        resolve_contender=True, contender_mode="pooled", pivot_order_override=2,
    )
    r_no = estimate_listing(lst, adv, target_fn=lambda j: j[1], cfg=cfg_no)
    r_pool = estimate_listing(lst, adv, target_fn=lambda j: j[1], cfg=cfg_pool)
    assert np.all(np.isfinite(r_no.expected_logits))
    assert np.all(np.isfinite(r_pool.expected_logits))
    assert 0.0 <= (r_no.expected_accuracy or 0.0) <= 1.0
    assert 0.0 <= (r_pool.expected_accuracy or 0.0) <= 1.0
    assert r_no.flops > 0 and r_pool.flops >= r_no.flops


def test_trajectory_experiment_smoke() -> None:
    from tga_algzoo.estimate import run_trajectory_experiment

    mcfg = ModelConfig(
        task="argmax",
        seq_len=4,
        arch="hybrid",
        d_model=4,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        causal=True,
        pos_embed=False,
        readout="last",
    )
    res = run_trajectory_experiment(
        mcfg,
        name="smoke_traj",
        steps=4,
        batch_size=32,
        checkpoint_steps=[0, 4],
        n_gt_samples=256,
        cfg_auto=EstimateConfig(q_bulk=3, q_piv1=2, q_piv2=2, q_lap=4, track_bulk_var=False),
        cfg_task=EstimateConfig(q_bulk=3, q_piv1=2, q_piv2=2, q_lap=4, track_bulk_var=False),
        device="cpu",
    )
    assert len(res.points) == 2
    assert res.points[0].step == 0 and res.points[1].step == 4
    assert all(0.0 <= p.est_acc <= 1.0 for p in res.points)
    assert math.isfinite(res.cse_acc) and math.isfinite(res.cse_logits_auto)
