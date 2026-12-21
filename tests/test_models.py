import pytest
import torch

from tga_algzoo.models import (
    GatedDeltaNet,
    GDNTransformer,
    HybridTransformer,
    ModelConfig,
    TGAAttention,
    TGATransformer,
    build_model,
    count_parameters,
)
from tga_algzoo.tasks import sample_batch, step_generator


def test_deterministic_seed_reproducible():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="tga",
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
        arch="tga",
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


def test_tga_qk_rms_and_output_gate():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="tga",
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=42).eval()
    x, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(1, 0))
    _, cache = model.forward_with_cache(x)
    lc = cache.layers[0]

    # At init, q_norm is ones, so both Q and K are unit-RMS per head.
    q_rms = lc.q.pow(2).mean(dim=-1).sqrt()
    k_rms = lc.k.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(q_rms, torch.ones_like(q_rms), atol=1e-3)
    assert torch.allclose(k_rms, torch.ones_like(k_rms), atol=1e-3)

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
        arch="tga",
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
        else:
            assert isinstance(block.attn, TGAAttention)
            assert block.mixer == "tga"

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
            assert lc.gdn_alpha is not None and lc.gdn_beta is not None
        else:
            assert lc.mixer == "tga"
            assert lc.attn_weights is not None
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


def test_default_arch_is_tga():
    cfg = ModelConfig(task="2nd_argmax", seq_len=5)
    assert cfg.arch == "tga"
    assert cfg.pos_embed is True
    assert cfg.causal is False
    assert isinstance(build_model(cfg, seed=0), TGATransformer)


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
