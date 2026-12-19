import pytest
import torch

from tga_algzoo.models import ModelConfig, build_model, count_parameters
from tga_algzoo.tasks import sample_batch, step_generator


def test_paired_init_tga_vs_ga():
    cfg_tga = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=16,
        attn_mode="tga",
    )
    cfg_ga = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=16,
        attn_mode="ga",
    )
    m_tga = build_model(cfg_tga, seed=123)
    m_ga = build_model(cfg_ga, seed=123)

    sd_tga = m_tga.state_dict()
    sd_ga = m_ga.state_dict()
    assert list(sd_tga.keys()) == list(sd_ga.keys())
    assert count_parameters(m_tga) == count_parameters(m_ga)
    for k in sd_tga:
        assert torch.equal(sd_tga[k], sd_ga[k]), f"Mismatch on {k}"


@pytest.mark.parametrize("attn_mode", ["tga", "ga", "vanilla"])
@pytest.mark.parametrize("mlp_dim", [0, 12])
@pytest.mark.parametrize("eot_token", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_forward_with_cache_matches_forward_discrete(attn_mode, mlp_dim, eot_token, causal):
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=4,
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
        attn_mode=attn_mode,
        eot_token=eot_token,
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
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=16,
        attn_mode="tga",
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

    # Zeroing the output gate via a large negative gate_proj collapses OV units to ~0.
    with torch.no_grad():
        attn = model.blocks[0].attn
        attn.gate_proj.weight.zero_()
        # With zero logits, sigmoid(0) == 0.5 exactly.
    _, cache_half = model.forward_with_cache(x)
    assert torch.allclose(
        cache_half.layers[0].attn_gate,
        torch.full_like(cache_half.layers[0].attn_gate, 0.5),
    )


def test_causal_mask_blocks_future_tokens():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        attn_mode="tga",
        causal=True,
    )
    model = build_model(cfg, seed=7).eval()
    x1, _ = sample_batch("2nd_argmax", 5, 8, generator=step_generator(2, 0))
    x2 = x1.clone()
    x2[:, -1] += 10.0

    _, c1 = model.forward_with_cache(x1)
    _, c2 = model.forward_with_cache(x2)
    assert torch.allclose(c1.layers[-1].resid_out[:, :-1], c2.layers[-1].resid_out[:, :-1], atol=1e-6)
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
