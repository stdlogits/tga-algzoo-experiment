import numpy as np
import pytest
import torch

from tga_algzoo import asm, frame
from tga_algzoo.models import ModelConfig, build_model

CONFIGS = [
    ModelConfig(task="hist", seq_len=6, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="longest_cycle", seq_len=4, arch="btga", d_model=6, n_layers=3, n_heads=3, mlp_dim=4, input_range=4),
    ModelConfig(task="count_prev", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=2, mlp_dim=3, causal=True),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="dyck", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.arch}_{c.task}")
def test_canonical_frame_is_exact(cfg):
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 256)
    own = asm.disassemble(model, np.eye(cfg.d_model))
    Q = frame.canonical_frame(own, x)
    assert np.allclose(Q.T @ Q, np.eye(cfg.d_model), atol=1e-9)
    moved = asm.reframe(own, Q)
    dis = asm.disassemble(model, Q)
    assert np.allclose(moved.layers[0].q, dis.layers[0].q, atol=1e-6)
    assert np.allclose(moved.layers[0].ov, dis.layers[0].ov, atol=1e-6)
    assert torch.allclose(asm.interpret(moved, x).logits, asm.interpret(own, x).logits, atol=1e-4)
    assert np.array_equal(frame.canonical_frame(asm.disassemble(model, Q), x), np.eye(cfg.d_model))


def test_joint_diagonalize_finds_a_shared_basis():
    rng = np.random.default_rng(0)
    Q0 = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    As = [Q0 @ np.diag(rng.normal(size=6)) @ Q0.T for _ in range(5)]
    Q = frame.joint_diagonalize(As)
    for A in As:
        B = Q.T @ A @ Q
        assert np.abs(B - np.diag(np.diag(B))).max() < 1e-3
    assert np.array_equal(frame.joint_diagonalize([np.diag(rng.normal(size=6)) for _ in range(3)]), np.eye(6))


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[4], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
def test_slot_map_and_comments(cfg):
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 256)
    lst = asm.disassemble(model, x=x)
    names, n_w, M = frame.slot_map(lst, x)
    assert M.shape == (cfg.d_model, len(names)) and names[0] == "one" and "out" in names[n_w:]
    assert np.allclose(M.sum(0), 1.0, atol=1e-9)
    text = frame.slot_comments(lst, x)
    assert text.count("\n") == cfg.d_model and text.startswith("; (d 0)  w: ")
    assert asm.parse(text + asm.format_listing(lst)).d == cfg.d_model
