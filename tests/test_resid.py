import json

import numpy as np
import pytest
import torch

from tga_algzoo.cli import main
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.resid import (
    _gen_eigh,
    basis_privilege,
    format_residual_report,
    residual_report,
    residual_stream,
)
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.train import TrainConfig, train


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="2nd_argmax", seq_len=5, d_model=4, n_layers=2, n_heads=1, mlp_dim=8),
        ModelConfig(task="longest_cycle", seq_len=4, d_model=4, n_layers=2, n_heads=2, mlp_dim=0, input_range=4),
        ModelConfig(task="sort", seq_len=4, d_model=8, n_layers=1, n_heads=2, mlp_dim=8),
    ],
)
def test_writes_add_up_to_the_residual(cfg):
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0), input_range=cfg.input_range)
    sites, writes = residual_stream(model, x)
    total = sum(writes.values())
    assert torch.allclose(total, sites[-1]["resid"], atol=1e-5)
    h = total[:, -1] if cfg.readout == "last" else total
    with torch.no_grad():
        assert torch.allclose(model.unembed(model.final_norm(h)), model(x), atol=1e-5)


def test_basis_privilege_sees_axes():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 6)) * np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25])
    aligned = basis_privilege(X)
    assert aligned["score"] > 0.9 and aligned["p"] == 0.0
    assert aligned["spread"] > aligned["spread_rotated"]
    Q = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    assert basis_privilege(X @ Q)["p"] > 0.05


def test_generalized_eigenvectors():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((5, 5)), rng.standard_normal((5, 5))
    A, B = a @ a.T, b @ b.T + np.eye(5)
    lam, V = _gen_eigh(A, B)
    assert np.allclose(A @ V, B @ V * lam, atol=1e-8)
    assert np.all(np.diff(lam) >= 0)


def test_report_and_cli(tmp_path):
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, d_model=8, n_layers=2, n_heads=1, mlp_dim=4)
    run = tmp_path / "2nd_resid"
    train(cfg, TrainConfig(steps=60, batch_size=256, eval_every=60, eval_samples=256, device="cpu"), run, verbose=False)
    model = build_model(cfg, seed=0)
    model.load_state_dict(torch.load(run / "checkpoint.pt", weights_only=True)["state_dict"])
    rep = residual_report(model, cfg, n_samples=512, init_seed=0)
    held = rep["held"]
    assert held["span"] <= cfg.d_model and held["n_held"] == sum(r < -1.5 for r in held["spectrum"])
    assert len(held["directions"]) == cfg.d_model
    assert sorted(held["spectrum"]) == held["spectrum"]
    ap = rep["address_patch"]
    assert ap is None or all(0.0 <= ap[k] <= 1.0 for k in ("held", "random", "rest", "position_embedding"))
    assert "Across block 0" in format_residual_report(rep) and "at init" in format_residual_report(rep)
    out = tmp_path / "resid.json"
    main(["resid", str(run / "checkpoint.pt"), "--n-samples", "256", "--out", str(out)])
    assert json.loads(out.read_text())["held_at_init"]["d"] == cfg.d_model
