import numpy as np
import pytest
import torch

from tga_algzoo import asm, frame, relp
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


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[4], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
def test_relp_rotation_invariance_and_coverage(cfg):
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 128)
    own = asm.disassemble(model, np.eye(cfg.d_model))
    rng = np.random.default_rng(42)
    Q = np.linalg.qr(rng.normal(size=(cfg.d_model, cfg.d_model)))[0]
    rot = asm.reframe(own, Q)
    s1 = relp.relp_attribution(own, x, scalar=(cfg.task_type == "scalar"))
    s2 = relp.relp_attribution(rot, x, scalar=(cfg.task_type == "scalar"))
    for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta"):
        assert np.allclose(s1[key], s2[key], rtol=1e-4, atol=1e-5), f"mismatch in {key}"
    assert s1["ov"].sum() > 0 and s1["q"].sum() > 0 and s1["k"].sum() > 0 and s1["B"].sum() > 0
    if cfg.arch in ("hybrid", "bgdn"):
        assert s1["alpha"][0].sum() > 0 and s1["beta"][0].sum() > 0


def test_canonical_frame_relp_ignores_dead_nullspace_unit():
    # Scalar 1-layer listing in d=4:
    # - Active signal: x lives on slot 1, read directly by readout (slot 1).
    # - Huge dead MLP unit writes 50x amplitude into a tilted combination of slots 2 & 3,
    #   orthogonal to readout; because its RelP is 0, it must not claim a writer matrix in W.
    n, d, H, D, M = 4, 4, 1, 2, 1
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 5.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # Active MLP writes along slot 1? No, keep MLP purely in the dead orthogonal subspace (slots 2 & 3)
    # Wait: writing into slots 2 & 3 changes final RMSNorm rho! So put the dead unit with zero write
    # on a second layer vs reading dead slots: instead, give a live L0 MLP writing to slot 1 and a
    # second dead MLP with zero write (0 RelP) reading a tilted vector in slots 1+2+3.
    ly.mlp = np.zeros((2, 3, d), dtype=np.float32)
    ly.mlp[0, 0, 0] = 6.0
    ly.mlp[0, 1, 1] = 1.0
    ly.mlp[0, 2, 1] = 2.0
    # Unit 1 has huge gate/up reads on tilted slots (2 + 3) but tiny-zero write -> 0 RelP
    ly.mlp[1, 0] = [0.0, 0.0, 10.0, 10.0]
    ly.mlp[1, 1] = [0.0, 0.0, 10.0, 10.0]
    ly.mlp[1, 2] = 0.0
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 1] = 4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=2, d=d, vocab=None, out=1,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randn(128, n, generator=torch.Generator().manual_seed(0))
    sc = relp.relp_attribution(lst, x, scalar=True)
    assert sc["mlp"][0, 0] > 0.0 and sc["mlp"][0, 1] == 0.0
    W, R = frame.channel_matrices(lst, asm.interpret(lst, x), x=x, scores=sc)
    # Dead unit's tilted slots 2 & 3 contribute zero energy to L0 mlp gate/up read matrices
    assert np.allclose(R["L0 mlp gate"][2:, 2:], 0.0)
    assert np.allclose(R["L0 up"][2:, 2:], 0.0)


def test_frame_handles_all_zero_listing():
    n, d, H, D = 4, 4, 1, 2
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.zeros((H, D, D), dtype=np.float32),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=n,
        embed=np.zeros((1, d), dtype=np.float32),
        pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly],
        reads=np.zeros((n, d), dtype=np.float32),
    )
    x = torch.zeros(16, n)
    Q = frame.canonical_frame(lst, x)
    assert Q.shape == (d, d) and np.allclose(Q.T @ Q, np.eye(d), atol=1e-9)
    names, n_w, M = frame.slot_map(lst, x)
    assert M.shape == (d, len(names)) and n_w == 0
    assert frame.slot_comments(lst, x).count("\n") == d
