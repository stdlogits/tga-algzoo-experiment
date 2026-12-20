import pytest
import torch

from tga_algzoo.decompile import (
    Decompiler,
    binned_r2,
    closed_form_z,
    decompile_report,
    format_decompile_report,
    run_position_free_l0,
)
from tga_algzoo.models import ModelConfig, build_model


def _tiny(eot: bool, heads: int) -> tuple:
    cfg = ModelConfig(
        task="2nd_argmax", seq_len=6, d_model=8, n_layers=2, n_heads=heads, n_kv_heads=heads, mlp_dim=8, eot_token=eot
    )
    return build_model(cfg, seed=0).eval(), cfg


@pytest.mark.parametrize("eot", [False, True])
def test_position_free_l0_is_exact_when_positions_agree(eot):
    model, cfg = _tiny(eot, 2)
    with torch.no_grad():
        model.pos_embed.weight[: cfg.seq_len] = model.pos_embed.weight[0].clone()
    x = torch.randn(64, cfg.seq_len, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, cache = model.forward_with_cache(x)
        assert torch.allclose(run_position_free_l0(model, cfg, x), logits, atol=1e-5)
        D = Decompiler(model, cfg, n_fit=2_000, n_bins=20)
        write = model.blocks[0].attn.o_proj(cache.layers[0].ov_units)[:, : cfg.seq_len]
        assert torch.allclose(D.l0_writes(x).sum(2), write, atol=1e-5)


def test_closed_form_reduces_to_mean_gap():
    # uniform weights and psi(d) = d (self term 0): z_i = (sum_{j != i} (x_j - x_i)) / n = mean(x) - x_i
    p = {k: torch.tensor(v) for k, v in dict(kappa=0.0, mu=0.0, sig=1.0, A=0.0, tau=1.0, B=1.0, C=0.0, ls=0.0, ps=0.0).items()}
    x = torch.randn(32, 7)
    assert torch.allclose(closed_form_z(x, p), x.mean(-1, keepdim=True) - x, atol=1e-5)


def test_binned_r2_of_a_function_of_an_integer_key():
    k = torch.randint(0, 5, (4000,))
    assert binned_r2(k.float() ** 2, k) == pytest.approx(1.0, abs=1e-6)
    assert binned_r2(torch.randn(4000), k) < 0.02
    # held out: many cells of pure noise do not raise R^2
    assert binned_r2(torch.randn(4000), torch.randn(4000), torch.randn(4000), bins=20) < 0.02
    # a key laid out like token positions (period 10 in the flattened order) is still read
    pos = torch.arange(10).repeat(400)
    assert binned_r2(pos.float().sin(), pos) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("eot,heads", [(False, 1), (True, 2)])
def test_decompile_report_and_format(eot, heads):
    model, cfg = _tiny(eot, heads)
    rep = decompile_report(model, cfg, n_eval=2_000, n_fit=2_000, fit_steps=10)
    for key in ("position_free_l0", "pointer"):
        assert 0.0 <= rep[key]["agree"] <= 1.0
    assert len(rep["context"]) == heads
    one = sum(h["numbers_kept"] for h in rep["context"]) == 1
    assert ("ridge" in rep) == one and ("closed_form" in rep) == one
    assert {u["unit"] for u in rep["units"]} == {"q", "k", "v", "gate", "OV", "MLP"}
    text = format_decompile_report(rep)
    assert "state program" in text and "units:" in text
