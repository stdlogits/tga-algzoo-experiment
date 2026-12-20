import math

import pytest
import torch

from tga_algzoo.circuit import (
    benchmark_estimator,
    build_rank_quadrature,
    estimator_cost,
    format_trace,
    measure_subspace_split,
    mechanistic_estimate,
    trace_circuit,
)
from tga_algzoo.models import ModelConfig, build_model


def test_rank_quadrature_order_and_moments():
    # Standard normal order-statistic means for L=5: ~[1.163, 0.495, 0.0, -0.495, -1.163]
    x_q, w_q = build_rank_quadrature(5, target_rank=2, n_mid=6, n_hi=6, n_lo=6)
    assert x_q.shape == (216, 5)
    assert math.isclose(w_q.sum().item(), 1.0, rel_tol=1e-5)
    assert torch.all(x_q[:, :-1] >= x_q[:, 1:])
    ex = (w_q[:, None] * x_q).sum(dim=0)
    assert abs(ex[2].item()) < 0.02
    assert abs(ex[1].item() - 0.495) < 0.03
    assert abs(ex[3].item() + 0.495) < 0.03

    # argmax (r*=0) uses 2D quadrature
    x0, w0 = build_rank_quadrature(6, target_rank=0, n_mid=4, n_lo=5)
    assert x0.shape == (20, 6)
    assert math.isclose(w0.sum().item(), 1.0, rel_tol=1e-5)
    assert torch.all(x0[:, :-1] >= x0[:, 1:])


@pytest.mark.parametrize("task,seq_len,eot", [
    ("argmax", 5, False),
    ("2nd_argmax", 6, True),
    ("argmedian", 5, True),
    ("median", 5, False),
    ("median", 5, True),
    ("longest_cycle", 4, False),
])
def test_trace_circuit_and_format(task, seq_len, eot):
    cfg = ModelConfig(
        task=task,
        seq_len=seq_len,
        arch="tga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=8,
        eot_token=eot,
    )
    model = build_model(cfg, seed=0)
    report = trace_circuit(model, cfg, n_samples=128, seed=0)
    assert len(report["layers"]) == 2
    assert len(report["layers"][0]["qk_neurons"]) == 8
    assert len(report["layers"][0]["ov_neurons"]) == 8
    assert len(report["layers"][0]["mlp_neurons"]) == 8
    sub = measure_subspace_split(model)
    assert sub["available"] is (task != "longest_cycle")
    text = format_trace(report)
    assert "Layer 0" in text and "Layer 1" in text


@pytest.mark.parametrize("task,seq_len,eot,n_layers,mlp_dim", [
    ("argmax", 5, False, 2, 8),
    ("2nd_argmax", 6, True, 3, 8),
    ("2nd_argmax", 6, False, 2, 0),
    ("argmedian", 5, True, 2, 8),
    ("median", 5, False, 2, 8),
    ("median", 5, True, 2, 8),
])
def test_mechanistic_estimate_shapes_and_bounds(task, seq_len, eot, n_layers, mlp_dim):
    cfg = ModelConfig(
        task=task,
        seq_len=seq_len,
        arch="tga",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
        eot_token=eot,
    )
    model = build_model(cfg, seed=1)
    est = mechanistic_estimate(model, cfg, n_mid=2, n_hi=3, n_lo=3)
    if cfg.task_type == "dist":
        assert 0.0 <= est["accuracy"] <= 1.0
        assert est["shift_passes"] == seq_len
    else:
        assert est["rmse"] >= 0.0
        assert est["shift_passes"] == 0
    assert est["forward_equiv"] > 0.0
    assert math.isfinite(est["loss"])


@pytest.mark.parametrize("seq_len,eot,n_layers,mlp_dim", [(6, True, 2, 8), (10, False, 3, 0)])
def test_estimator_cost_counts_every_matmul(seq_len, eot, n_layers, mlp_dim):
    d, out = 8, seq_len
    cfg = ModelConfig(
        task="2nd_argmax", seq_len=seq_len, arch="tga", d_model=d, n_layers=n_layers, n_heads=2,
        mlp_dim=mlp_dim, eot_token=eot,
    )
    model = build_model(cfg, seed=0)
    cost = estimator_cost(model, cfg, n_mid=2, n_hi=2, n_lo=2)
    t = cfg.total_seq_len
    per_layer = t * (5 * d * d + 3 * d * mlp_dim) + 2 * t * t * d  # projections, MLP, QK and AV
    assert cost["forward_flops"] == 2 * (n_layers * per_layer + seq_len * d + d * out)
    est = mechanistic_estimate(model, cfg, n_mid=2, n_hi=2, n_lo=2)
    # The Q x L(L-1) readout evaluations cost more than the quadrature and shift passes alone.
    assert est["forward_equiv"] > est["q_points"] + est["shift_passes"]


def test_benchmark_estimator_runs():
    cfg = ModelConfig(task="2nd_argmax", seq_len=5, arch="tga", d_model=6, n_layers=2, n_heads=2, mlp_dim=6, eot_token=True)
    model = build_model(cfg, seed=0)
    rows = benchmark_estimator(
        model,
        cfg,
        noise_stds=[0.0, 0.01],
        n_trials=2,
        n_mid=2,
        n_hi=2,
        n_lo=2,
        ground_truth_samples=256,
    )
    assert len(rows) == 2
    assert rows[0]["n_trials"] == 1
    assert rows[1]["n_trials"] == 2
    assert rows[1]["mc_se_same_budget"] > 0.0
    assert "null_rmse" not in rows[0] and rows[1]["null_rmse"] >= 0.0
    assert rows[0]["forward_equiv"] == rows[1]["forward_equiv"] > 0.0
