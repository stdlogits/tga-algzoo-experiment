import numpy as np
import pytest
import torch

from tga_algzoo import asm, frames
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator

CONFIGS = [
    ModelConfig(task="hist", seq_len=6, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=6, n_layers=3, n_heads=3, mlp_dim=4,
                input_range=4),
    ModelConfig(task="count_prev", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=3, causal=True),
]


def _setup(cfg, n=512):
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(0, 0), input_range=cfg.input_range)
    return model, asm.disassemble(model), x


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
@pytest.mark.parametrize("kind", ["writers", "quartimax", "joint"])
def test_frames_are_exact(cfg, kind):
    model, lst, x = _setup(cfg)
    frame = {"writers": lambda: frames.writer_frame(lst, x)[0], "quartimax": lambda: frames.quartimax_frame(lst, x),
             "joint": lambda: frames.joint_frame(lst, x)}[kind]()
    assert np.allclose(frame.Q.T @ frame.Q, np.eye(cfg.d_model), atol=1e-9) and sum(frame.blocks) == cfg.d_model
    moved = asm.reframe(lst, frame)
    assert np.allclose(moved.qk, asm.disassemble(model, frame).qk, atol=1e-6)
    assert torch.allclose(asm.interpret(moved, x).logits, asm.interpret(lst, x).logits, atol=1e-4)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
def test_writer_frame_blocks(cfg):
    _, lst, x = _setup(cfg)
    frame, names = frames.writer_frame(lst, x)
    assert len(names) == len(frame.blocks) and names[0] == "one"
    moved = asm.reframe(lst, frame)
    run = asm.interpret(moved, x)
    mean = sum(run.writes[s] for s in ("token", "x", "pos") if s in run.writes).reshape(-1, cfg.d_model).mean(0)
    assert mean[0] > 0 and mean[1:].abs().max() < 1e-6 * mean[0]   # the first block holds the constant
    assert frames.block_comment(names).startswith("; blocks by first writer: (d 0) the constant")


def test_joint_diagonalize_finds_a_shared_basis():
    rng = np.random.default_rng(0)
    Q0 = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    As = [Q0 @ np.diag(rng.normal(size=6)) @ Q0.T for _ in range(5)]
    Q = frames.joint_diagonalize(As)
    for A in As:
        B = Q.T @ A @ Q
        assert np.abs(B - np.diag(np.diag(B))).max() < 1e-8


def test_slot_map_and_comments():
    cfg = CONFIGS[0]
    _, lst, x = _setup(cfg)
    lst = asm.reframe(lst, frames.joint_frame(lst, x))
    names, n_w, M = frames.slot_map(lst, x)
    assert M.shape == (cfg.d_model, len(names)) and names[0] == "one" and "out" in names[n_w:]
    assert np.allclose(M.sum(0), 1.0, atol=1e-9)
    text = frames.slot_comments(lst, x)
    assert text.count("\n") == cfg.d_model and text.startswith("; (d 0 0)  w: ")
    assert asm.parse(text + asm.format_listing(lst)).d == cfg.d_model    # comments don't disturb the reader
