import numpy as np
import pytest
import torch

from tga_algzoo.etaoin import asm, frame
from tga_algzoo.analysis import relp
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
    for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta", "q_conv", "k_conv", "v_conv"):
        assert np.allclose(s1[key], s2[key], rtol=1e-4, atol=1e-5), f"mismatch in {key}"
    assert s1["ov"].sum() > 0 and s1["q"].sum() > 0 and s1["k"].sum() > 0 and s1["B"].sum() > 0
    if cfg.arch in ("hybrid", "bgdn"):
        assert s1["alpha"][0].sum() > 0 and s1["beta"][0].sum() > 0
        assert s1["q_conv"].shape[-1] == own.conv_size
        assert s1["q_conv"][0].sum() > 0 and s1["k_conv"][0].sum() > 0 and s1["v_conv"][0].sum() > 0
    else:
        assert s1["q_conv"].shape[-1] == 0 and s1["k_conv"].shape[-1] == 0 and s1["v_conv"].shape[-1] == 0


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


def test_channel_matrices_and_canonical_frame_include_routers():
    """Block AttnRes router queries (`attn_router`, `mlp_router`, `readout_router`) contribute to
    `R` in `channel_matrices` and `canonical_frame`, giving a router-only residual slot non-zero
    reader importance while ignoring routers on dead sublayers."""
    n, d, H, D, M = 4, 5, 1, 2, 1
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    embed[0, 2] = 0.7  # router-only signal written on slot 2 (not read by any Q/K/V/gate/MLP/out)
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 3.0

    # Layer 0: live OV writing slot 1, live MLP writing slot 1 with mlp_router reading slot 2.
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly0.ov[0, 0, 0, 0] = 2.0
    ly0.ov[0, 0, 1, 1] = 1.0
    ly0.ov[0, 0, 2, 1] = 1.0
    ly0.mlp[0, 0, 0] = 2.0
    ly0.mlp[0, 1, 1] = 1.0
    ly0.mlp[0, 2, 1] = 1.0
    ly0.mlp_router = (np.array([0.0, 0.0, 1.5, 0.0, 0.0], dtype=np.float32), np.array([0.1, -0.1], dtype=np.float32))

    # Layer 1: live OV with attn_router reading slot 2; DEAD MLP whose router reads slot 4 (must be ignored).
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly1.ov[0, 0, 0, 0] = 2.0
    ly1.ov[0, 0, 1, 1] = 1.0
    ly1.ov[0, 0, 2, 1] = 1.0
    ly1.attn_router = (np.array([0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float32), np.array([-0.2, 0.2], dtype=np.float32))
    ly1.mlp_router = (np.array([0.0, 0.0, 0.0, 0.0, 3.0], dtype=np.float32), np.array([0.0, 0.1, -0.1], dtype=np.float32))

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 1] = 4.0
    # readout_router reads a tilted combination of slots 2 and 3 (both otherwise unread!)
    ro_q = np.array([0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    ro_b = np.array([0.0, 0.2, -0.2], dtype=np.float32)

    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=None, out=1,
        embed=embed, pos=pos, layers=[ly0, ly1], reads=reads,
        routing_block_size=1,
        readout_router=(ro_q, ro_b),
    )
    x = torch.randn(128, n, generator=torch.Generator().manual_seed(0))
    run = asm.interpret(lst, x)
    W, R = frame.channel_matrices(lst, run, x=x)

    assert "L0 mlp_router" in R
    assert "L1 attn_router" in R
    assert "readout_router" in R
    assert "L1 mlp_router" not in R  # dead MLP's router must not pollute R
    assert np.isclose(R["L0 mlp_router"][2, 2], 1.0)
    assert np.isclose(R["L1 attn_router"][2, 2], 1.0)
    assert np.isclose(np.trace(R["readout_router"]), 1.0)
    assert R["readout_router"][2, 2] > 0.4 and R["readout_router"][3, 3] > 0.4

    # Non-RelP fallback path (x=None, scores=None) also includes live routers and skips dead ones.
    _, R_rms = frame.channel_matrices(lst, run)
    assert "L0 mlp_router" in R_rms and "L1 attn_router" in R_rms and "readout_router" in R_rms
    assert "L1 mlp_router" not in R_rms

    # Canonical frame aligns and preserves non-zero reader importance for router-only directions
    # and is idempotent under reframing.
    Q, W_rot, R_rot = frame.canonical_frame_with_mats(lst, x)
    assert np.allclose(Q.T @ Q, np.eye(d), atol=1e-9)
    for k in ("L0 mlp_router", "L1 attn_router", "readout_router"):
        assert k in R_rot and np.isclose(np.trace(R_rot[k]), 1.0)
    reframed = asm.reframe(lst, Q)
    assert np.array_equal(frame.canonical_frame(reframed, x), np.eye(d))
    comments = frame.slot_comments(reframed, x)
    assert "readout_router" in comments and "L1 attn_router" in comments


def test_default_frame_samples_caps_large_configs():
    small = ModelConfig(task="hist", seq_len=6, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6)
    census_32 = ModelConfig(task="hist", seq_len=16, arch="btga", d_model=32, n_layers=4, n_heads=4, mlp_dim=64)
    large = ModelConfig(
        task="hist", seq_len=64, arch="hybrid", d_model=256, n_layers=4, n_heads=4, mlp_dim=512, input_range=2048
    )
    assert frame.default_frame_samples(small) == 4096
    assert frame.default_frame_samples(census_32) == 4096
    n_large = frame.default_frame_samples(large)
    assert 16 <= n_large <= 128
    assert frame.inputs(large).shape == (n_large, 64)
    assert frame.inputs(large, 10).shape == (10, 64)


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[5]], ids=lambda c: f"{c.arch}_{c.task}")
def test_channel_matrices_reads_shift_invariant(cfg):
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 128)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    assert lst.out > 1
    reads_before = lst.reads.copy()
    run = asm.interpret(lst, x)
    sc = relp.relp_attribution(lst, x, scalar=False)
    _, R_orig = frame.channel_matrices(lst, run, x=x, scores=sc)
    assert np.array_equal(lst.reads, reads_before)

    rng = np.random.default_rng(123)
    shift = rng.normal(scale=2.5, size=(1, lst.d)).astype(np.float32)
    shifted = lst.copy()
    shifted.reads = (lst.reads.astype(np.float64) + shift.astype(np.float64)).astype(np.float32)
    shifted_before = shifted.reads.copy()
    run_s = asm.interpret(shifted, x)
    _, R_shift = frame.channel_matrices(shifted, run_s, x=x, scores=sc)
    assert np.array_equal(shifted.reads, shifted_before)
    assert np.allclose(R_shift["out"], R_orig["out"], atol=1e-5)


def test_channel_matrices_reads_chunked_large_out_and_scalar_uncentered():
    rng = np.random.default_rng(7)
    d, out = 8, 5000
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    reads = rng.normal(size=(out, d)).astype(np.float32)
    lst = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=None, out=out,
        embed=np.ones((1, d), dtype=np.float32),
        pos=np.zeros((4, d), dtype=np.float32),
        layers=[ly],
        reads=reads.copy(),
    )
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(0))
    run = asm.interpret(lst, x)
    _, R1 = frame.channel_matrices(lst, run)

    shift = rng.normal(scale=3.0, size=(1, d)).astype(np.float32)
    lst_s = lst.copy()
    lst_s.reads = (reads.astype(np.float64) + shift.astype(np.float64)).astype(np.float32)
    _, R2 = frame.channel_matrices(lst_s, asm.interpret(lst_s, x))
    assert np.allclose(R1["out"], R2["out"], atol=1e-5)

    # Scalar readout (out == 1) must NOT be centered away to zero.
    lst_scalar = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=None, out=1,
        embed=np.ones((1, d), dtype=np.float32),
        pos=np.zeros((4, d), dtype=np.float32),
        layers=[ly],
        reads=reads[:1].copy(),
    )
    _, R_sc = frame.channel_matrices(lst_scalar, asm.interpret(lst_scalar, x))
    assert "out" in R_sc and np.isclose(np.trace(R_sc["out"]), 1.0)


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[4], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
def test_canonical_frame_with_imp_matches_mats(cfg):
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 128)
    own = asm.disassemble(model, np.eye(cfg.d_model))
    run = asm.interpret(own, x)
    Q_imp, slot_imp = frame.canonical_frame_with_imp(own, x, run=run)
    Q_mats, W_rot, R_rot = frame.canonical_frame_with_mats(own, x, run=run)
    assert np.allclose(Q_imp, Q_mats, atol=1e-9)
    _, _, w_meta, r_meta = frame._channel_matrices_with_meta(own, run, x=x)
    weights = frame._compute_slot_imp_weights([*w_meta, *r_meta])
    expected = sum(w * np.diag(m) for w, m in zip(weights, (*W_rot.values(), *R_rot.values())))
    assert np.allclose(slot_imp, expected, atol=1e-5)
    assert np.all(slot_imp >= 0.0) and float(slot_imp.sum()) > 0.0


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[5], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
def test_relp_microbatch_parity(cfg):
    model = build_model(cfg, seed=3).eval()
    x = frame.inputs(cfg, 25)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    scalar = cfg.task_type == "scalar"
    full = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, microbatch=25)
    for mb in (1, 2, 7):
        part = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, microbatch=mb)
        for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta", "q_conv", "k_conv", "v_conv"):
            assert np.allclose(part[key], full[key], rtol=1e-5, atol=1e-5), f"mb={mb} mismatch in {key}"
    if cfg.readout == "all":
        pm = torch.zeros((25, cfg.seq_len), dtype=torch.float32)
        pm[:, -2:] = 1.0
        full_pm = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, pos_mask=pm, microbatch=25)
        part_pm = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, pos_mask=pm, microbatch=4)
        for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta", "q_conv", "k_conv", "v_conv"):
            assert np.allclose(part_pm[key], full_pm[key], rtol=1e-5, atol=1e-5), f"pos_mask mismatch in {key}"


def test_relp_bgdn_output_norm_ballast_ov():
    """A nearly-closed bGDN OV channel whose `v` acts as an `output_norm` denominator ballast
    receives non-trivial RelP via exact `F.rms_norm(out_raw)` backward."""
    n, d, H, D = 5, 4, 1, 2
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    val_bias = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ly = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        q_conv=np.zeros((H, D, 4), dtype=np.float32),
        k_conv=np.zeros((H, D, 4), dtype=np.float32),
        v_conv=np.zeros((H, D, 4), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros((H,), dtype=np.float32),
        dt_bias=np.zeros((H,), dtype=np.float32),
    )
    ly.q_conv[:, :, -1] = 1.0
    ly.k_conv[:, :, -1] = 1.0
    ly.v_conv[:, :, -1] = 1.0
    # Both Q/K channels active on anchor slot 0 so delta-rule recurrence writes both channels.
    ly.q[0, 0, 0] = 2.0
    ly.k[0, 0, 0] = 2.0
    # Channel 0: open gate, reads x on v, writes to readout slot 2.
    ly.ov[0, 0, 0, 0] = 4.0   # gate ~ sigmoid(4) ~ 0.98
    ly.ov[0, 0, 1, 1] = 2.0   # v reads x
    ly.ov[0, 0, 2, 2] = 3.0   # W_o writes slot 2
    # Channel 1: nearly-closed gate (sigmoid(-6) ~ 0.0025), ZERO W_o write, strong v ballast on slot 0.
    ly.ov[0, 1, 0, 0] = -6.0
    ly.ov[0, 1, 1, 0] = 2.5   # large v -> builds out_raw[..., 1] denominator ballast!
    ly.ov[0, 1, 2, :] = 0.0   # zero direct write -> act_ov.grad is identically 0!

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 5.0
    lst = asm.Listing(
        arch="bgdn", n=n, readout="last", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=1, conv_size=4,
        embed=embed, val_bias=val_bias, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads,
    )
    x = torch.randn(64, n, generator=torch.Generator().manual_seed(0)) + 1.5
    # Verify channel 1 genuinely affects output logits via output_norm denominator.
    lst_no_ballast = lst.copy()
    lst_no_ballast.layers[0].ov[0, 1, 1] = 0.0
    diff = (asm.interpret(lst, x).logits - asm.interpret(lst_no_ballast, x).logits).abs().max().item()
    assert diff > 0.1

    sc = relp.relp_attribution(lst, x, scalar=True, dtype=torch.float64)
    assert sc["ov"][0, 0, 0] > 0.1
    assert sc["ov"][0, 0, 1] > 0.05 * sc["ov"][0, 0, 0]

    # Exact orthogonal rotation invariance still holds with exact output_norm RelP.
    Q = np.linalg.qr(np.random.default_rng(9).normal(size=(d, d)))[0]
    sc_rot = relp.relp_attribution(asm.reframe(lst, Q), x, scalar=True, dtype=torch.float64)
    assert np.allclose(sc["ov"], sc_rot["ov"], rtol=1e-4, atol=1e-5)


def test_canonical_frame_with_imp_slim_cache_and_non_equalized_slot_imp():
    # 1. slim_cache=True with all-zero RelP (zero readout) and nonzero layers must not KeyError on 'q' or 'mlp'.
    cfg = CONFIGS[0]
    model = build_model(cfg, seed=0).eval()
    x = frame.inputs(cfg, 32)
    lst_zero_rd = asm.disassemble(model, np.eye(cfg.d_model))
    lst_zero_rd.reads[:] = 0.0
    run_slim = asm.interpret(lst_zero_rd, x, slim_cache=True)
    assert "q" not in run_slim.layers[0] and "k" not in run_slim.layers[0] and "mlp" not in run_slim.layers[0]
    Q0, imp0 = frame.canonical_frame_with_imp(lst_zero_rd, x, run=run_slim)
    assert Q0.shape == (cfg.d_model, cfg.d_model) and np.allclose(Q0.T @ Q0, np.eye(cfg.d_model), atol=1e-7)
    assert np.all(np.isfinite(imp0)) and np.all(imp0 >= 0.0)

    # All-zero layers listing with slim_cache=True also succeeds cleanly.
    lst_zero_ly = asm.disassemble(model, np.eye(cfg.d_model))
    for ly in lst_zero_ly.layers:
        ly.q[:] = 0.0
        ly.k[:] = 0.0
        ly.ov[:] = 0.0
        ly.mlp[:] = 0.0
    run_slim_z = asm.interpret(lst_zero_ly, x, slim_cache=True)
    Qz, impz = frame.canonical_frame_with_imp(lst_zero_ly, x, run=run_slim_z)
    assert Qz.shape == (cfg.d_model, cfg.d_model) and np.allclose(Qz.T @ Qz, np.eye(cfg.d_model), atol=1e-7)
    assert np.all(np.isfinite(impz)) and float(impz.sum()) > 0.0

    # 2. Non-equalized slot_imp: a weak 1-unit K group on slot 2 with tiny RelP must NOT rival
    #    the load-bearing OV/MLP/out slots (0 & 1).
    n, d, H, D, M = 4, 4, 1, 2, 1
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 3.0
    pos[:, 2] = np.linspace(-0.2, 0.2, n, dtype=np.float32)  # small pos variation on slot 2
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # Strong OV + MLP on slots 0 & 1
    ly.ov[0, 0, 0, 0] = 4.0
    ly.ov[0, 0, 1, 1] = 2.0
    ly.ov[0, 0, 2, 1] = 3.0
    ly.mlp[0, 0, 0] = 4.0
    ly.mlp[0, 1, 1] = 2.0
    ly.mlp[0, 2, 1] = 3.0
    # Tiny 1-unit K on slot 2 with minuscule B coupling (nonzero RelP ~ 1e-4, vs OV/MLP ~ 10)
    ly.q[0, 0, 0] = 1.0
    ly.k[0, 0, 2] = 1.0
    ly.B[0, 0, 0] = 1e-4
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 1] = 4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=None, out=1,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    xs = torch.randn(64, n, generator=torch.Generator().manual_seed(0))
    sc = relp.relp_attribution(lst, xs, scalar=True, dtype=torch.float64)
    assert sc["k"][0, 0, 0] > 0.0 and sc["k"][0, 0, 0] < 1e-2 * sc["ov"][0, 0, 0]
    Q_ne, imp_ne = frame.canonical_frame_with_imp(lst, xs, scores=sc)
    # Map original slot directions through Q_ne to inspect importance on slot 1 (live) vs slot 2 (weak K)
    live_proj = np.abs(Q_ne[1])
    weak_proj = np.abs(Q_ne[2])
    live_idx = int(np.argmax(live_proj))
    weak_idx = int(np.argmax(weak_proj))
    assert live_idx != weak_idx
    assert imp_ne[weak_idx] < 0.05 * imp_ne[live_idx]

    # 3. Exercise GPU-packed d >= 128 path on MPS/CUDA if available and verify CPU parity.
    gpu_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if gpu_dev is not None:
        cfg_big = ModelConfig(task="2nd_argmax", seq_len=4, arch="hybrid", d_model=128, n_layers=2, n_heads=2, mlp_dim=64)
        m_big = build_model(cfg_big, seed=1).eval()
        x_big = frame.inputs(cfg_big, 8)
        lst_big = asm.disassemble(m_big, np.eye(128))
        sc_big = relp.relp_attribution(lst_big, x_big, dtype=torch.float32, device="cpu")
        run_cpu = asm.interpret(lst_big, x_big, dtype=torch.float32, device="cpu", slim_cache=True)
        run_gpu = asm.interpret(lst_big, x_big, dtype=torch.float32, device=gpu_dev, slim_cache=True)
        Q_cpu, imp_cpu = frame.canonical_frame_with_imp(lst_big, x_big, run=run_cpu, scores=sc_big, device="cpu")
        Q_gpu, imp_gpu = frame.canonical_frame_with_imp(lst_big, x_big, run=run_gpu, scores=sc_big, device=gpu_dev)
        assert Q_gpu.shape == (128, 128) and np.allclose(Q_gpu.T @ Q_gpu, np.eye(128), atol=1e-5)
        assert np.all(np.isfinite(imp_gpu)) and np.all(imp_gpu >= 0.0)
        assert np.isclose(float(imp_gpu.sum()), float(imp_cpu.sum()), rtol=1e-3)


def test_canonical_frame_with_imp_empty():
    d = 4
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.zeros((1, 2, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=None, out=4,
        embed=np.zeros((1, d), dtype=np.float32),
        pos=np.zeros((4, d), dtype=np.float32),
        layers=[ly],
        reads=np.zeros((4, d), dtype=np.float32),
    )
    x = torch.zeros(8, 4)
    Q, slot_imp = frame.canonical_frame_with_imp(lst, x)
    assert Q.dtype == np.float32 and np.array_equal(Q, np.eye(d, dtype=np.float32))
    assert slot_imp.dtype == np.float64 and np.array_equal(slot_imp, np.zeros(d, dtype=np.float64))


def test_jacobi_early_stopping_large_d():
    rng = np.random.default_rng(11)
    d = 128
    Q0 = np.linalg.qr(rng.normal(size=(d, d)))[0]
    As = [Q0 @ np.diag(rng.normal(size=d)) @ Q0.T for _ in range(4)]
    Q = frame.joint_diagonalize(As)
    assert Q.shape == (d, d)
    assert np.allclose(Q.T @ Q, np.eye(d), atol=1e-7)
    init_obj = sum(float(np.sum(np.diag(A) ** 2)) for A in As)
    final_obj = sum(float(np.sum(np.diag(Q.T @ A @ Q) ** 2)) for A in As)
    assert final_obj > init_obj

    # Also directly exercise _jacobi_numpy_rr with rel_tol early stopping.
    A_rr = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))
    Q_rr = np.eye(d, dtype=np.float64)
    frame._jacobi_numpy_rr(A_rr, Q_rr, 200, 1e-7, rel_tol=1e-4)
    assert np.allclose(Q_rr.T @ Q_rr, np.eye(d), atol=1e-7)
    rr_obj = sum(float(np.sum(np.diag(Q_rr.T @ A @ Q_rr) ** 2)) for A in As)
    assert rr_obj > init_obj


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[4]], ids=lambda c: f"{c.arch}_{c.task}")
def test_relp_target_site_and_no_grad(cfg):
    """Bug 2: `relp_attribution(..., target_site=(0, ...))` matches `relp_trace(..., target_site=(0, ...))`
    on both `readout='all'` and `readout='last'` (including microbatched mode).
    Bug 3: `relp_trace` works cleanly inside `with torch.no_grad():`."""
    model = build_model(cfg, seed=2).eval()
    x = frame.inputs(cfg, 16)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    z_dir = torch.randn(cfg.d_model, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    z_pos = 1 if cfg.readout == "all" else -1
    site = (0, z_pos, z_dir)

    sc_attr = relp.relp_attribution(lst, x, dtype=torch.float64, target_site=site)
    sc_attr_mb = relp.relp_attribution(lst, x, dtype=torch.float64, target_site=site, microbatch=5)
    sc_trace, trace = relp.relp_trace(lst, x, dtype=torch.float64, target_site=site)

    for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta"):
        assert np.allclose(sc_attr[key], sc_trace[key], rtol=1e-5, atol=1e-6), f"target_site mismatch in {key}"
        assert np.allclose(sc_attr_mb[key], sc_trace[key], rtol=1e-5, atol=1e-6), f"microbatch mismatch in {key}"
        # Layer 1 sits strictly downstream of target_site layer 0, so its attribution must be 0.
        assert np.allclose(sc_attr[key][1], 0.0, atol=1e-12), f"downstream layer 1 nonzero for {key}"
    assert sc_attr["ov"][0].sum() > 0.0
    assert trace["logits"] is not None

    # Bug 3: relp_trace inside torch.no_grad() succeeds and matches normal relp_trace.
    sc_ref, tr_ref = relp.relp_trace(lst, x, dtype=torch.float64)
    with torch.no_grad():
        sc_ng, tr_ng = relp.relp_trace(lst, x, dtype=torch.float64)
        sc_ng_ts, _ = relp.relp_trace(lst, x, dtype=torch.float64, target_site=site)
    for key in ("q", "k", "B", "ov", "mlp", "alpha", "beta"):
        assert np.allclose(sc_ng[key], sc_ref[key], rtol=1e-6, atol=1e-7)
        assert np.allclose(sc_ng_ts[key], sc_trace[key], rtol=1e-6, atol=1e-7)
    assert torch.allclose(tr_ng["logits"], tr_ref["logits"], atol=1e-9)


def test_relp_btga_prenorm_qk_ballast():
    """Track 2 Gap 1a: bTGA pre-norm Q and K channels that act as RMSNorm_D softmax-temperature
    ballast (with zero B row/column or zero gamma) receive strong pre-norm RelP, while genuinely
    dead K channels (B[:, j] == 0 and no temperature ballast impact) still score 0."""
    n, d, H, D = 5, 4, 1, 3
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 2.0
    pos[:, 2] = np.linspace(-1.5, 1.5, n, dtype=np.float32)

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.zeros((H, D, D), dtype=np.float32),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.array([[3.0, 0.0, 1.0]], dtype=np.float32),  # Q ch 1 has gamma == 0!
    )
    # Only (Q 0, K 0) is wired in B_h.
    ly.B[0, 0, 0] = 1.5
    # Q ch 0 reads constant anchor; Q ch 1 is strong varying RMSNorm_D ballast with gamma=0 & B[1,:]=0!
    ly.q[0, 0, 0] = 2.0
    ly.q[0, 1, 1] = 3.0
    # K ch 0 reads varying x; K ch 1 is strong RMSNorm_D ballast with B[:,1]=0; K ch 2 is dead (0).
    ly.k[0, 0, 1] = 2.0
    ly.k[0, 1, 2] = 3.0
    ly.k[0, 1, 0] = 1.5
    # OV ch 0 reads pos variation on slot 2 and writes to readout slot 3.
    ly.ov[0, 0, 0, 0] = 4.0
    ly.ov[0, 0, 1, 2] = 2.0
    ly.ov[0, 0, 2, 3] = 4.0

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 3] = 5.0
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=1,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randn(48, n, generator=torch.Generator().manual_seed(3)) + 0.5

    # Confirm both Q1 and K1 genuinely affect logits via RMSNorm_D softmax temperature.
    lst_no_q1 = lst.copy()
    lst_no_q1.layers[0].q[0, 1] = 0.0
    lst_no_k1 = lst.copy()
    lst_no_k1.layers[0].k[0, 1] = 0.0
    y_ref = asm.interpret(lst, x).logits
    assert (y_ref - asm.interpret(lst_no_q1, x).logits).abs().max().item() > 0.1
    assert (y_ref - asm.interpret(lst_no_k1, x).logits).abs().max().item() > 0.1

    sc = relp.relp_attribution(lst, x, scalar=True, dtype=torch.float64)
    sc_mb = relp.relp_attribution(lst, x, scalar=True, dtype=torch.float64, microbatch=11)
    for key in ("q", "k"):
        assert np.allclose(sc[key], sc_mb[key], rtol=1e-5, atol=1e-6)

    # Pre-norm Q ballast (ch 1) and K ballast (ch 1) both get strong RelP; dead ch 2 stays 0.
    assert sc["q"][0, 0, 0] > 0.05
    assert sc["q"][0, 0, 1] > 0.05 * sc["q"][0, 0, 0]
    assert sc["q"][0, 0, 2] == 0.0
    assert sc["k"][0, 0, 0] > 0.05
    assert sc["k"][0, 0, 1] > 0.05 * sc["k"][0, 0, 0]
    assert sc["k"][0, 0, 2] == 0.0

    # Genuinely dead K channel (B == 0, nonzero ly.k, zero temperature ballast impact) still scores 0.
    lst_dead_k = lst.copy()
    lst_dead_k.layers[0].B[:] = 0.0
    sc_dead = relp.relp_attribution(lst_dead_k, x, scalar=True, dtype=torch.float64)
    assert np.allclose(sc_dead["k"], 0.0, atol=1e-12)
    assert np.allclose(sc_dead["q"], 0.0, atol=1e-12)

    # Rotation invariance holds with pre-norm Q/K ballast enabled.
    Q = np.linalg.qr(np.random.default_rng(19).normal(size=(d, d)))[0]
    sc_rot = relp.relp_attribution(asm.reframe(lst, Q), x, scalar=True, dtype=torch.float64)
    assert np.allclose(sc["q"], sc_rot["q"], rtol=1e-4, atol=1e-5)
    assert np.allclose(sc["k"], sc_rot["k"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("d", [64, 65, 128])
def test_jacobi_numba_fp32_rr_orthogonality_and_quality(d):
    """Track 3 W3: parallel Numba FP32 round-robin `_jacobi_numba_fp32_rr` produces orthonormal Q
    (`||Q^T Q - I|| < 1e-6`), decreases off-diagonal energy, matches serial objective quality,
    and leaves already-diagonal inputs at exact identity."""
    rng = np.random.default_rng(200 + d)
    Q0 = np.linalg.qr(rng.normal(size=(d, d)))[0]
    As = [Q0 @ np.diag(rng.normal(size=d)) @ Q0.T for _ in range(6)]
    A32 = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float32), 0, -1))
    Q = frame._jacobi_numba_fp32_rr(A32, 200, 1e-7, rel_tol=1e-5)
    assert Q.shape == (d, d)
    assert np.abs(Q.T @ Q - np.eye(d)).max() < 1e-6

    init_obj = sum(float(np.sum(np.diag(A) ** 2)) for A in As)
    par_obj = sum(float(np.sum(np.diag(Q.T @ A @ Q) ** 2)) for A in As)
    true_obj = sum(float(np.sum(np.diag(Q0.T @ A @ Q0) ** 2)) for A in As)
    assert par_obj > init_obj
    assert par_obj >= 0.99 * true_obj

    # Compare directly against serial FP64 _jacobi objective quality at d=64.
    if d == 64:
        A64 = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))
        QT = np.eye(d, dtype=np.float64)
        frame._jacobi(A64, QT, 200, 1e-7, 1e-5)
        Q_ser = np.ascontiguousarray(QT.T)
        ser_obj = sum(float(np.sum(np.diag(Q_ser.T @ A @ Q_ser) ** 2)) for A in As)
        assert np.isclose(par_obj, ser_obj, rtol=1e-3)

    # Already-diagonal matrices stay at exact identity.
    As_diag = [np.diag(rng.normal(size=d)) for _ in range(4)]
    assert np.array_equal(frame.joint_diagonalize(As_diag), np.eye(d))


def test_streaming_rank32_svd_multi_block_gpu_packed():
    """Track 3 M4: streaming 64->32 block-incremental Gram compression & zero-W_gpu writer-only
    ordering pass match CPU `slot_imp` total when `K > 64` channel matrices stream through."""
    gpu_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if gpu_dev is None:
        pytest.skip("requires CUDA or MPS")
    # 8 layers * (~10 matrices/layer) > 80 matrices > 64 -> triggers multiple 64->32 compressions!
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="hybrid", d_model=128, n_layers=8, n_heads=2, mlp_dim=64)
    model = build_model(cfg, seed=4).eval()
    x = frame.inputs(cfg, 8)
    lst = asm.disassemble(model, np.eye(128))
    assert frame._max_channel_matrices(lst, asm.interpret(lst, x, dtype=torch.float32, slim_cache=True)) > 64
    sc = relp.relp_attribution(lst, x, dtype=torch.float32, device="cpu")
    run_cpu = asm.interpret(lst, x, dtype=torch.float32, device="cpu", slim_cache=True)
    run_gpu = asm.interpret(lst, x, dtype=torch.float32, device=gpu_dev, slim_cache=True)
    Q_cpu, imp_cpu = frame.canonical_frame_with_imp(lst, x, run=run_cpu, scores=sc, device="cpu")
    Q_gpu, imp_gpu = frame.canonical_frame_with_imp(lst, x, run=run_gpu, scores=sc, device=gpu_dev)
    assert Q_gpu.shape == (128, 128) and np.allclose(Q_gpu.T @ Q_gpu, np.eye(128), atol=1e-5)
    assert np.all(np.isfinite(imp_gpu)) and np.all(imp_gpu >= 0.0)
    assert np.isclose(float(imp_gpu.sum()), float(imp_cpu.sum()), rtol=1e-3)


def test_relp_bgdn_per_tap_conv_scores_and_microbatch_parity():
    """Track 2 Gap 2b: exact unsigned per-tap bGDN conv RelP (`q_conv`, `k_conv`, `v_conv`),
    microbatch parity (`atol=1e-10` in float64), exact lag/sign attribution, and scale-invariant
    `v_conv` scoring on a 1-OV-channel bGDN head."""
    # 1. Exact float64 microbatch=2 vs full-batch parity on bgdn and hybrid (including btga layer = 0).
    for cfg in (CONFIGS[5], CONFIGS[6]):
        model = build_model(cfg, seed=5).eval()
        x = frame.inputs(cfg, 19)
        lst = asm.disassemble(model, np.eye(cfg.d_model))
        scalar = cfg.task_type == "scalar"
        full = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, microbatch=19)
        part = relp.relp_attribution(lst, x, scalar=scalar, dtype=torch.float64, microbatch=2)
        for key in ("q_conv", "k_conv", "v_conv"):
            assert full[key].shape == (lst.n_layers, lst.heads, lst.head_dim, lst.conv_size)
            assert np.allclose(part[key], full[key], rtol=0.0, atol=1e-10), f"{cfg.arch} mismatch in {key}"
            assert full[key][0].sum() > 0.0
            if cfg.arch == "hybrid":
                assert np.allclose(full[key][1], 0.0, atol=0.0)
        # Also verify PreparedListing + partial live-head subset (Hl < H) parity.
        if cfg.arch == "bgdn" and lst.heads >= 2:
            lst_sub = lst.copy()
            lst_sub.layers[0].ov[0, :, 2] = 0.0
            prep = asm.prepare_listing(lst_sub, dtype=torch.float64, device="cpu")
            sc_raw = relp.relp_attribution(lst_sub, x, scalar=scalar, dtype=torch.float64, microbatch=19)
            sc_prep = relp.relp_attribution(lst_sub, x, scalar=scalar, dtype=torch.float64, prepared=prep, microbatch=2)
            for key in ("q_conv", "k_conv", "v_conv"):
                assert np.allclose(sc_prep[key], sc_raw[key], rtol=0.0, atol=1e-10)
                assert np.allclose(sc_raw[key][0, 0], 0.0, atol=0.0)
                assert sc_raw[key][0, 1].sum() > 0.0

    # 2. Exact sign/lag correctness: single nonzero lag-2 tap k_conv[0, 0, K-3] scores nonzero ONLY
    #    at index K-3 and 0.0 at all other lags (both positive and negative tap weight); and lag
    #    indexing is not reversed (lag-3 tap at index 0 scores 0.0 when T=4 and x[:, 0] == 0).
    K = 4
    n, d, H, D = 4, 4, 1, 2
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    val_bias = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ly = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        q_conv=np.zeros((H, D, K), dtype=np.float32),
        k_conv=np.zeros((H, D, K), dtype=np.float32),
        v_conv=np.zeros((H, D, K), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros((H,), dtype=np.float32),
        dt_bias=np.zeros((H,), dtype=np.float32),
    )
    ly.q_conv[:, :, K - 1] = 1.0
    ly.k_conv[0, 0, K - 3] = 1.5  # single nonzero lag-2 tap on K ch 0
    ly.k_conv[0, 1, K - 1] = 1.0  # K ch 1 keeps L2-norm non-degenerate
    ly.v_conv[:, :, K - 1] = 1.0
    ly.q[0, 0, 0] = 2.0
    ly.q[0, 1, 1] = 1.5
    ly.k[0, 0, 1] = 2.0  # reads ONLY x (slot 1, where val_bias == 0)
    ly.k[0, 1, 0] = 2.0
    ly.ov[0, 0, 0, 0] = 3.0
    ly.ov[0, 0, 1, 1] = 2.0
    ly.ov[0, 0, 2, 2] = 3.0
    ly.ov[0, 1, 0, 0] = 2.0
    ly.ov[0, 1, 1, 0] = 2.0  # 2nd active v channel so output_norm does not collapse v
    ly.ov[0, 1, 2, 3] = 1.5

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 4.0
    lst_lag = asm.Listing(
        arch="bgdn", n=n, readout="last", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=1, conv_size=K,
        embed=embed, val_bias=val_bias, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads,
    )
    x_lag = torch.randn(32, n, generator=torch.Generator().manual_seed(11)) + 1.0
    for sign in (1.0, -1.0):
        lst_s = lst_lag.copy()
        lst_s.layers[0].k_conv[0, 0, :] = 0.0
        lst_s.layers[0].k_conv[0, 0, K - 3] = sign * 1.5
        sc_s = relp.relp_attribution(lst_s, x_lag, scalar=True, dtype=torch.float64)
        sc_s_mb = relp.relp_attribution(lst_s, x_lag, scalar=True, dtype=torch.float64, microbatch=2)
        assert np.allclose(sc_s["k_conv"], sc_s_mb["k_conv"], rtol=0.0, atol=1e-10)
        kc = sc_s["k_conv"][0, 0, 0]
        assert kc[K - 3] > 1e-3
        for idx in range(K):
            if idx != K - 3:
                assert kc[idx] == 0.0

    # Verify lag direction is not reversed: with T=4, K=4, and x[:, 0] == 0, k_lin[:, 0, 0] == 0,
    # so oldest tap idx=0 (lag 3, pairing only t_in=0 -> t_out=3) must score 0.0 even when nonzero.
    lst_dir = lst_lag.copy()
    lst_dir.layers[0].k_conv[0, 0, 0] = 2.0      # lag 3 -> only sees t_in=0
    lst_dir.layers[0].k_conv[0, 0, K - 3] = 1.5  # lag 2 -> sees t_in=0,1
    x_z0 = x_lag.clone()
    x_z0[:, 0] = 0.0
    sc_dir = relp.relp_attribution(lst_dir, x_z0, scalar=True, dtype=torch.float64)
    assert sc_dir["k_conv"][0, 0, 0, 0] == 0.0
    assert sc_dir["k_conv"][0, 0, 0, K - 3] > 1e-3

    # 3. On a 1-OV-channel bGDN head (F.rms_norm(out_raw) makes v_conv scale-invariant),
    #    scores["v_conv"] scores invariant taps at ~0 (< 1e-4 relative to scores["ov"]).
    ly1 = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, 1, d), dtype=np.float32),
        k=np.zeros((1, 1, d), dtype=np.float32),
        B=np.ones((1, 1, 1), dtype=np.float32),
        ov=np.zeros((1, 1, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((1, 1), dtype=np.float32),
        q_conv=np.zeros((1, 1, K), dtype=np.float32),
        k_conv=np.zeros((1, 1, K), dtype=np.float32),
        v_conv=np.array([[[0.2, 0.4, 0.6, 1.5]]], dtype=np.float32),
        a_read=np.zeros((1, d), dtype=np.float32),
        b_read=np.zeros((1, d), dtype=np.float32),
        A_log=np.zeros((1,), dtype=np.float32),
        dt_bias=np.zeros((1,), dtype=np.float32),
    )
    ly1.q_conv[0, 0, K - 1] = 1.0
    ly1.k_conv[0, 0, K - 1] = 1.0
    ly1.q[0, 0, 0] = 2.0
    ly1.k[0, 0, 0] = 2.0
    ly1.ov[0, 0, 0, 0] = 4.0  # open output gate -> large scores["ov"]
    ly1.ov[0, 0, 1, 0] = 3.0  # large positive v -> out_raw >> sqrt(EPS) -> RMSNorm saturates to +1
    ly1.ov[0, 0, 1, 1] = 0.5
    ly1.ov[0, 0, 2, 2] = 4.0
    lst_1ch = asm.Listing(
        arch="bgdn", n=n, readout="last", causal=True, pos_embed=False,
        heads=1, head_dim=1, mlp_dim=0, d=d, vocab=None, out=1, conv_size=K,
        embed=embed, val_bias=val_bias, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly1], reads=reads,
    )
    x_pos = torch.rand(32, n, generator=torch.Generator().manual_seed(13)) + 1.0
    sc_1ch = relp.relp_attribution(lst_1ch, x_pos, scalar=True, dtype=torch.float64)
    assert sc_1ch["ov"][0, 0, 0] > 0.5
    assert sc_1ch["v_conv"][0, 0, 0].max() < 1e-4 * sc_1ch["ov"][0, 0, 0]


@pytest.mark.parametrize("arch", ["btga", "bgdn"])
def test_relp_a1_output_gate_radial_invariance(arch):
    """A1: output gate `g_pre = W_gate · RMSNorm_true(r)` has zero directional derivative along
    pure radial residual scaling `r -> (1 + eps) * r` on both `btga` and `bgdn`."""
    d, n, K = 4, 4, 4
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 1.0  # readout reads ONLY slot 2 (OV write)

    ly0 = asm.Layer(
        mixer=arch,
        q=np.zeros((1, 1, d), dtype=np.float32),
        k=np.zeros((1, 1, d), dtype=np.float32),
        B=np.ones((1, 1, 1), dtype=np.float32),
        ov=np.zeros((1, 1, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
        gamma=np.ones((1, 1), dtype=np.float32),
        q_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        k_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        v_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        a_read=np.zeros((1, d), dtype=np.float32) if arch == "bgdn" else None,
        b_read=np.zeros((1, d), dtype=np.float32) if arch == "bgdn" else None,
        A_log=np.zeros((1,), dtype=np.float32) if arch == "bgdn" else None,
        dt_bias=np.zeros((1,), dtype=np.float32) if arch == "bgdn" else None,
    )
    ly0.mlp[0, 0, 0] = 1.0
    ly0.mlp[0, 1, 0] = 1.0
    ly0.mlp[0, 2, 0] = 0.5  # writes strictly radially along slot 0!

    ly1 = asm.Layer(
        mixer=arch,
        q=np.zeros((1, 1, d), dtype=np.float32),
        k=np.zeros((1, 1, d), dtype=np.float32),
        B=np.ones((1, 1, 1), dtype=np.float32),
        ov=np.zeros((1, 1, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
        gamma=np.ones((1, 1), dtype=np.float32),
        q_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        k_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        v_conv=np.zeros((1, 1, K), dtype=np.float32) if arch == "bgdn" else None,
        a_read=np.zeros((1, d), dtype=np.float32) if arch == "bgdn" else None,
        b_read=np.zeros((1, d), dtype=np.float32) if arch == "bgdn" else None,
        A_log=np.zeros((1,), dtype=np.float32) if arch == "bgdn" else None,
        dt_bias=np.zeros((1,), dtype=np.float32) if arch == "bgdn" else None,
    )
    if arch == "bgdn":
        embed = np.zeros((1, d), dtype=np.float32)
        embed[0, 0] = 2.0
        pos = np.zeros((n, d), dtype=np.float32)
        ly1.q_conv[0, 0, K - 1] = 1.0
        ly1.k_conv[0, 0, K - 1] = 1.0
        ly1.v_conv[0, 0, K - 1] = 1.0
        ly1.q[0, 0, 0] = 2.0
        ly1.k[0, 0, 0] = 2.0
        ly1.ov[0, 0, 0, 0] = 0.5  # W_gate reads slot 0 (sigma'(g) ~ 0.25)
        ly1.ov[0, 0, 1, 0] = 1.0  # 1-ch RMSNorm saturates to +1 (radial deriv = 0)
    else:
        # At t=0: r_0 = 2*e_1 (ly0.mlp=0, v_0=2); at t=n-1: r_{n-1} = 3*e_0 (ly0.mlp writes
        # purely radially along e_0, v_{n-1}=0). Under A1, ly0.mlp at t=n-1 cannot leak radial
        # RelP through W_gate(e_0) into ly1 OV!
        embed = np.zeros((1, d), dtype=np.float32)
        pos = np.zeros((n, d), dtype=np.float32)
        pos[0, 1] = 2.0
        pos[-1, 0] = 3.0
        ly1.ov[0, 0, 0, 0] = 0.5
        ly1.ov[0, 0, 1, 1] = 1.0
    ly1.ov[0, 0, 2, 2] = 2.0

    # Use routing_block_size=1 with readout_router dropping bank 1 (ly0.mlp) while keeping bank 0
    # (for non-degenerate RMSNorm at readout) and bank 2 (ly1's write) so the ONLY path from
    # ly0.mlp to logits is through ly1's W_gate!
    if arch == "bgdn":
        val_bias = np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float32)
        ly0.mlp[0, 2, 3] = 0.0  # keep radial strictly along r_t: wait, r_t has slot 0 and slot 3!
        # Match radial ratio (slot 0 = 2*1.5 = 3.0, slot 3 = 2.0) -> write proportional to (3, 0, 0, 2)!
        ly0.mlp[0, 2, 0] = 0.3
        ly0.mlp[0, 2, 3] = 0.2
    else:
        val_bias = None
        pos[-1, 3] = 2.0
        ly0.mlp[0, 2, 0] = 0.3
        ly0.mlp[0, 2, 3] = 0.2
    ly1.attn_router = (np.zeros(d, dtype=np.float32), np.zeros(2, dtype=np.float32))
    ly1.mlp_router = (np.zeros(d, dtype=np.float32), np.array([0.0, -30.0, 0.0], dtype=np.float32))
    ro_router = (np.zeros(d, dtype=np.float32), np.array([0.0, -30.0, 0.0], dtype=np.float32))

    lst = asm.Listing(
        arch=arch, n=n, readout="last", causal=(arch == "bgdn"), pos_embed=(arch == "btga"),
        heads=1, head_dim=1, mlp_dim=1, d=d, vocab=None, out=1,
        conv_size=K if arch == "bgdn" else 0,
        embed=embed, val_bias=val_bias,
        pos=pos, layers=[ly0, ly1], reads=reads,
        routing_block_size=1, readout_router=ro_router,
    )
    x = torch.full((4, n), 1.5, dtype=torch.float32)
    sc = relp.relp_attribution(lst, x, scalar=True, dtype=torch.float64)
    assert sc["ov"][1, 0, 0] > 0.2
    assert sc["mlp"][0, 0] < 1e-4 * sc["ov"][1, 0, 0]


def test_canonical_frame_and_with_mats_streaming_large_d():
    """Regression: canonical_frame delegates to canonical_frame_with_imp, and
    canonical_frame_with_mats streams 1D diagonal shares for d >= 128 without [K, d, d] allocation."""
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="hybrid", d_model=128, n_layers=2, n_heads=2, mlp_dim=32)
    model = build_model(cfg, seed=5).eval()
    x = frame.inputs(cfg, 8)
    own = asm.disassemble(model, np.eye(128))
    sc = relp.relp_attribution(own, x, dtype=torch.float32, device="cpu")
    run_cpu = asm.interpret(own, x, dtype=torch.float32, device="cpu", slim_cache=True)

    Q_imp, _ = frame.canonical_frame_with_imp(own, x, run=run_cpu, scores=sc, device="cpu")
    Q_cf = frame.canonical_frame(own, x, run=run_cpu, scores=sc, device="cpu")
    assert np.array_equal(Q_cf, Q_imp)

    Q_m, W_sh, R_sh = frame.canonical_frame_with_mats(own, x, run=run_cpu, scores=sc, device="cpu")
    assert np.array_equal(Q_m, Q_imp)
    assert len(W_sh) > 0 and len(R_sh) > 0
    W_ref, R_ref = frame.channel_matrices(own, run_cpu, x=x, scores=sc, device="cpu")
    assert set(W_sh) == set(W_ref) and set(R_sh) == set(R_ref)
    for k, sh in W_sh.items():
        assert sh.shape == (128,)
        assert np.allclose(sh, np.diag(Q_m.T @ W_ref[k] @ Q_m), atol=1e-5)
    for k, sh in R_sh.items():
        assert sh.shape == (128,)
        assert np.allclose(sh, np.diag(Q_m.T @ R_ref[k] @ Q_m), atol=1e-5)

    # _slot_comments_from_mats & disassembly consume streamed 1D shares cleanly!
    comments = frame._slot_comments_from_mats(W_sh, R_sh, 128)
    assert comments.count("; (d ") == 128

    gpu_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if gpu_dev is not None:
        run_gpu = asm.interpret(own, x, dtype=torch.float32, device=gpu_dev, slim_cache=True)
        Q_g_imp, _ = frame.canonical_frame_with_imp(own, x, run=run_gpu, scores=sc, device=gpu_dev)
        Q_g_cf = frame.canonical_frame(own, x, run=run_gpu, scores=sc, device=gpu_dev)
        Q_g_m, W_g, R_g = frame.canonical_frame_with_mats(own, x, run=run_gpu, scores=sc, device=gpu_dev)
        assert np.array_equal(Q_g_cf, Q_g_imp)
        assert np.array_equal(Q_g_m, Q_g_imp)
        for _k, sh in (*W_g.items(), *R_g.items()):
            assert sh.shape == (128,) and np.isclose(float(sh.sum()), 1.0, atol=1e-4)

