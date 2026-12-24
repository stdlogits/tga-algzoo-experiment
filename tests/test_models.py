import pytest
import torch

from tga_algzoo.models import (
    BGDNTransformer,
    BHybridTransformer,
    BTGAAttention,
    BTGATransformer,
    GatedDeltaNet,
    GDNTransformer,
    HybridTransformer,
    ModelConfig,
    build_model,
    count_parameters,
)
from tga_algzoo.tasks import sample_batch, step_generator


def test_deterministic_seed_reproducible():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=16,
    )
    m1 = build_model(cfg, seed=123)
    m2 = build_model(cfg, seed=123)
    assert count_parameters(m1) == count_parameters(m2)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k]), f"Mismatch on {k}"


def _assert_l2_unit(u: torch.Tensor, pre: torch.Tensor) -> None:
    """GDN's per-head L2 norm gives unit rows, up to its eps where the SiLU activation is near zero."""
    act = torch.nn.functional.silu(pre.float()).square().sum(-1)
    expect = (act / (act + 1e-6)).sqrt()
    assert torch.allclose(u.float().norm(dim=-1), expect, atol=1e-4)


@pytest.mark.parametrize("mlp_dim", [0, 12])
@pytest.mark.parametrize("causal", [False, True])
def test_forward_with_cache_matches_forward_discrete(mlp_dim, causal):
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=4,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
        causal=causal,
    )
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch("longest_cycle", 4, 16, generator=step_generator(0, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (16, 4)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == 2


def test_btga_qk_rms_and_output_gate():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=42).eval()
    x, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(1, 0))
    _, cache = model.forward_with_cache(x)
    lc = cache.layers[0]

    # At init, q_norm is ones and qk_bilinear is I, so Q, q_routed, and K are unit-RMS per head.
    q_rms = lc.q.pow(2).mean(dim=-1).sqrt()
    k_rms = lc.k.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(q_rms, torch.ones_like(q_rms), atol=1e-3)
    assert torch.allclose(k_rms, torch.ones_like(k_rms), atol=1e-3)
    assert lc.q_routed is not None and torch.allclose(lc.q_routed, lc.q, atol=1e-6)

    with torch.no_grad():
        model.blocks[0].attn.gate_proj.weight.zero_()
    _, cache_half = model.forward_with_cache(x)
    assert torch.allclose(
        cache_half.layers[0].attn_gate,
        torch.full_like(cache_half.layers[0].attn_gate, 0.5),
    )


def test_causal_mask_blocks_future_tokens():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        causal=True,
    )
    model = build_model(cfg, seed=7).eval()
    x1, _ = sample_batch("2nd_argmax", 5, 8, generator=step_generator(2, 0))
    x2 = x1.clone()
    x2[:, -1] += 10.0

    _, c1 = model.forward_with_cache(x1)
    _, c2 = model.forward_with_cache(x2)
    assert torch.allclose(
        c1.layers[-1].resid_out[:, :-1], c2.layers[-1].resid_out[:, :-1], atol=1e-6
    )
    assert not torch.allclose(c1.layers[-1].resid_out[:, -1], c2.layers[-1].resid_out[:, -1])


def test_algzoo_rnn_cache_matches_forward():
    cfg = ModelConfig(task="median", seq_len=5, arch="rnn", d_model=8)
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch("median", 5, 12, generator=step_generator(0, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (12, 1)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert cache.rnn_states is not None
    assert cache.rnn_states.shape == (12, 5, 8)


@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("mlp_dim", [0, 12])
def test_hybrid_structure_nope_and_cache_equivalence(n_layers, mlp_dim):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
    )
    assert cfg.pos_embed is False
    assert cfg.causal is True

    model = build_model(cfg, seed=11).eval()
    assert isinstance(model, HybridTransformer)
    assert model.pos_embed is None
    for idx, block in enumerate(model.blocks):
        if idx < n_layers - 1:
            assert isinstance(block.attn, GatedDeltaNet)
            assert block.mixer == "gdn"
            assert block.attn.qk_bilinear is None
        else:
            assert isinstance(block.attn, BTGAAttention)
            assert block.mixer == "btga"
            assert len(block.attn.qk_bilinear) == 2

    x, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(3, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (16, 5)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == n_layers
    for idx, lc in enumerate(cache.layers):
        if idx < n_layers - 1:
            assert lc.mixer == "gdn"
            assert lc.attn_weights is None
            assert lc.q_routed is None
            assert lc.gdn_alpha is not None and lc.gdn_beta is not None
        else:
            assert lc.mixer == "btga"
            assert lc.attn_weights is not None
            assert lc.q_routed is not None
            assert lc.gdn_alpha is None and lc.gdn_beta is None

    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", n_layers=1)


def test_hybrid_gdn_negative_eigenvalues_and_causality():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
    )
    model = build_model(cfg, seed=7).eval()
    x1, _ = sample_batch("2nd_argmax", 5, 12, generator=step_generator(4, 0))
    x2 = x1.clone()
    x2[:, -1] += 10.0

    _, c1 = model.forward_with_cache(x1)
    _, c2 = model.forward_with_cache(x2)
    for lc1, lc2 in zip(c1.layers, c2.layers):
        assert torch.allclose(lc1.resid_out[:, :-1], lc2.resid_out[:, :-1], atol=1e-6)
        assert not torch.allclose(lc1.resid_out[:, -1], lc2.resid_out[:, -1])

    gdn_lc = c1.layers[0]
    _assert_l2_unit(gdn_lc.q, gdn_lc.q_pre)
    _assert_l2_unit(gdn_lc.k, gdn_lc.k_pre)
    assert (gdn_lc.gdn_alpha > 0.0).all() and (gdn_lc.gdn_alpha <= 1.0).all()
    assert (gdn_lc.gdn_beta > 0.0).all() and (gdn_lc.gdn_beta < 2.0).all()
    # Beta = 2 * sigmoid(b_logits) spans (0, 2) so 1 - beta can be negative: with larger logits it
    # falls on both sides of 1.
    betas = []
    for scale in (50.0, -1.0):  # b_proj scaled by 50, then by -50
        with torch.no_grad():
            model.blocks[0].attn.b_proj.weight.mul_(scale)
        betas.append(model.forward_with_cache(x1)[1].layers[0].gdn_beta)
    beta = torch.cat(betas)
    assert (beta > 1.0).any() and (beta < 1.0).any()


def test_hybrid_deterministic_seed_reproducible():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
    )
    m1 = build_model(cfg, seed=99)
    m2 = build_model(cfg, seed=99)
    assert count_parameters(m1) == count_parameters(m2)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k]), f"Mismatch on {k}"


def test_default_arch_is_btga_and_removed_arches_rejected():
    cfg = ModelConfig(task="2nd_argmax", seq_len=5)
    assert cfg.arch == "btga"
    assert cfg.pos_embed is True
    assert cfg.causal is False
    assert isinstance(build_model(cfg, seed=0), BTGATransformer)
    for old_arch in ("tga", "stga", "shybrid"):
        with pytest.raises(ValueError):
            ModelConfig(task="2nd_argmax", seq_len=5, arch=old_arch)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_layers", [1, 2])
@pytest.mark.parametrize("mlp_dim", [0, 12])
def test_gdn_structure_nope_causality_and_cache_equivalence(n_layers, mlp_dim):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="gdn",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        mlp_dim=mlp_dim,
    )
    assert cfg.pos_embed is False
    assert cfg.causal is True

    model = build_model(cfg, seed=13).eval()
    assert isinstance(model, GDNTransformer)
    assert model.pos_embed is None
    for block in model.blocks:
        assert isinstance(block.attn, GatedDeltaNet)
        assert block.mixer == "gdn"

    x1, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(5, 0))
    out = model(x1)
    out_c, cache = model.forward_with_cache(x1)
    assert out.shape == (16, 5)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == n_layers
    for lc in cache.layers:
        assert lc.mixer == "gdn"
        assert lc.attn_weights is None
        assert lc.gdn_alpha is not None and lc.gdn_beta is not None
        _assert_l2_unit(lc.q, lc.q_pre)
        _assert_l2_unit(lc.k, lc.k_pre)
        assert (lc.gdn_beta > 1.0).any()

    x2 = x1.clone()
    x2[:, -1] += 10.0
    _, c2 = model.forward_with_cache(x2)
    for lc1, lc2 in zip(cache.layers, c2.layers):
        assert torch.allclose(lc1.resid_out[:, :4], lc2.resid_out[:, :4], atol=1e-6)
        assert not torch.allclose(lc1.resid_out[:, 4], lc2.resid_out[:, 4])

    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="gdn", n_layers=0)


@pytest.mark.parametrize("seq_len", [10, 70])
@pytest.mark.parametrize("last_only", [False, True])
def test_gdn_wy_chunked_matches_cpu_recurrence(seq_len, last_only):
    torch.manual_seed(0)
    gdn = GatedDeltaNet(d_model=8, n_heads=2, conv_size=4).eval()
    B, H, D = 4, 2, 4
    q_f = torch.nn.functional.normalize(torch.randn(B, seq_len, H, D), dim=-1) * (D**-0.5)
    k_f = torch.nn.functional.normalize(torch.randn(B, seq_len, H, D), dim=-1)
    v_f = torch.randn(B, seq_len, H, D)
    decay = -torch.nn.functional.softplus(torch.randn(B, seq_len, H))
    beta = 2.0 * torch.sigmoid(torch.randn(B, seq_len, H))

    out_cpu, st_cpu = gdn._recurrence_cpu(
        q_f, k_f, v_f, decay.exp(), beta, last_only=last_only, need_state=True
    )
    out_wy, st_wy = gdn._recurrence_wy(
        q_f, k_f, v_f, decay, beta, last_only=last_only, need_state=True
    )
    assert torch.allclose(out_cpu, out_wy, atol=1e-5)
    assert st_cpu is not None and st_wy is not None
    assert torch.allclose(st_cpu, st_wy, atol=1e-5)


def test_nope_layer0_sees_value_magnitude():
    # without the value embedding's constant, RMSNorm(x w) is sign(x) w / rms(w) for every x
    cfg = ModelConfig(task="2nd_argmax", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=1, mlp_dim=8)
    model = build_model(cfg, seed=0).eval()
    x = torch.tensor([[0.3, -1.2, 0.8, 2.0, -0.1, 0.5]])
    with torch.no_grad():
        n0 = model.blocks[0].pre_attn_norm(model._embed_inputs(x))
        n1 = model.blocks[0].pre_attn_norm(model._embed_inputs(3.0 * x))
    assert (n0 - n1).abs().max() > 0.05


@pytest.mark.parametrize("readout", ["last", "all"])
def test_btga_bilinear_routing_and_cache_parity(readout):
    task = "hist" if readout == "all" else "2nd_argmax"
    cfg = ModelConfig(
        task=task,
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=12,
    )
    model = build_model(cfg, seed=17).eval()
    assert isinstance(model, BTGATransformer)
    for blk in model.blocks:
        assert blk.mixer == "btga"
        assert isinstance(blk.attn, BTGAAttention)
        assert len(blk.attn.qk_bilinear) == 2
        for p in blk.attn.qk_bilinear:
            assert torch.equal(p, torch.eye(4))

    x, _ = sample_batch(task, 5, 16, generator=step_generator(9, 0))
    with torch.no_grad():
        out_id = model(x)
        gen = torch.Generator().manual_seed(23)
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                pert = torch.randn(4, 4, generator=gen)
                p.copy_(pert * (2.0 / pert.norm()))
        out = model(x)
        out_c, cache = model.forward_with_cache(x)
        assert torch.allclose(out, out_c, atol=1e-6)
        assert not torch.allclose(out, out_id, atol=1e-4)
        for blk, lc in zip(model.blocks, cache.layers):
            assert lc.mixer == "btga"
            assert lc.q_routed is not None
            b_mat = torch.stack(tuple(blk.attn.qk_bilinear), dim=0)
            expected_qr = torch.matmul(lc.q.transpose(1, 2), b_mat).transpose(1, 2)
            assert torch.allclose(lc.q_routed, expected_qr, atol=1e-6)


@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("readout", ["last", "all"])
def test_bhybrid_paired_init_step0_and_gdn_bilinear(n_layers, readout):
    task = "hist" if readout == "all" else "2nd_argmax"
    cfg_h = ModelConfig(
        task=task,
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        mlp_dim=12,
    )
    cfg_bh = ModelConfig(
        task=task,
        seq_len=5,
        arch="bhybrid",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        mlp_dim=12,
    )
    m_h = build_model(cfg_h, seed=19).eval()
    m_bh = build_model(cfg_bh, seed=19).eval()
    assert isinstance(m_bh, BHybridTransformer)

    # Every shared parameter must match byte-for-byte (identity GDN B_h draws zero RNG).
    sd_h = m_h.state_dict()
    sd_bh = m_bh.state_dict()
    for k, v in sd_h.items():
        assert torch.equal(sd_bh[k], v), f"Paired init mismatch on {k}"

    for li, blk in enumerate(m_bh.blocks):
        if li < n_layers - 1:
            assert blk.mixer == "bgdn"
            assert isinstance(blk.attn, GatedDeltaNet)
            assert blk.attn.qk_bilinear is not None and len(blk.attn.qk_bilinear) == 2
        else:
            assert blk.mixer == "btga"
            assert isinstance(blk.attn, BTGAAttention)
            assert len(blk.attn.qk_bilinear) == 2
        for p in blk.attn.qk_bilinear:
            assert torch.equal(p, torch.eye(4))

    x, _ = sample_batch(task, 5, 16, generator=step_generator(11, 0))
    # Step 0 (GDN B_h = I): bhybrid matches hybrid identically.
    with torch.no_grad():
        assert torch.allclose(m_bh(x), m_h(x), atol=1e-6)

        # Perturb GDN B_h off identity and verify forward vs forward_with_cache and q_routed.
        gen = torch.Generator().manual_seed(31)
        for blk in m_bh.blocks:
            for p in blk.attn.qk_bilinear:
                pert = torch.randn(4, 4, generator=gen)
                p.copy_(pert * (2.0 / pert.norm()))
        out = m_bh(x)
        out_c, cache = m_bh.forward_with_cache(x)
        assert torch.allclose(out, out_c, atol=1e-6)
        assert not torch.allclose(out, m_h(x), atol=1e-4)
        for li, (blk, lc) in enumerate(zip(m_bh.blocks, cache.layers)):
            assert lc.mixer == ("bgdn" if li < n_layers - 1 else "btga")
            assert lc.q_routed is not None
            b_mat = torch.stack(tuple(blk.attn.qk_bilinear), dim=0)
            expected_qr = torch.matmul(lc.q.transpose(1, 2), b_mat).transpose(1, 2)
            assert torch.allclose(lc.q_routed, expected_qr, atol=1e-6)

    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="bhybrid", n_layers=1)


def test_bgdn_paired_init_step0_and_cache():
    cfg_g = ModelConfig(task="2nd_argmax", seq_len=5, arch="gdn", d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
    cfg_bg = ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
    assert cfg_bg.pos_embed is False and cfg_bg.causal is True
    m_g = build_model(cfg_g, seed=5).eval()
    m_bg = build_model(cfg_bg, seed=5).eval()
    assert isinstance(m_bg, BGDNTransformer)
    for k, v in m_g.state_dict().items():
        assert torch.equal(m_bg.state_dict()[k], v), f"Paired init mismatch on {k}"
    x, _ = sample_batch("2nd_argmax", 5, 12, generator=step_generator(6, 0))
    with torch.no_grad():
        assert torch.allclose(m_bg(x), m_g(x), atol=1e-6)
        gen = torch.Generator().manual_seed(7)
        for blk in m_bg.blocks:
            assert blk.mixer == "bgdn" and blk.attn.qk_bilinear is not None
            for p in blk.attn.qk_bilinear:
                pert = torch.randn(4, 4, generator=gen)
                p.copy_(pert * (2.0 / pert.norm()))
        out = m_bg(x)
        out_c, cache = m_bg.forward_with_cache(x)
        assert torch.allclose(out, out_c, atol=1e-6)
        assert not torch.allclose(out, m_g(x), atol=1e-4)
        assert all(lc.mixer == "bgdn" and lc.q_routed is not None for lc in cache.layers)
    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", n_layers=0)
