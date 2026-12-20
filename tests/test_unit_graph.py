import pytest
import torch

from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.unit_graph import circuit_report, unit_forward, unit_graph, unit_means


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="2nd_argmax", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=8),
        ModelConfig(task="median", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=0),
        ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=4, input_range=4),
    ],
)
def test_unit_forward_matches_the_model(cfg):
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0), input_range=cfg.input_range)
    with torch.no_grad():
        run = unit_forward(model, x)
        assert torch.allclose(run.logits, model(x), atol=1e-5)
        # patching a writer that is the same in every input changes nothing
        wm = {k: v.mean(0) for k, v in run.writes.items()}
        if "pos" in wm:
            out = unit_forward(model, x, patch={(("qk", 1, 0, 0), "q"): ["pos"], (("out",), "output"): ["pos"]}, write_means=wm)
            assert torch.allclose(out.logits, run.logits, atol=1e-5)


def test_unit_graph_keeps_the_answers():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    model = build_model(cfg, seed=1).eval()
    g = unit_graph(model, cfg, n_samples=512, keep=0.9)
    assert g["circuit_agree"] >= 0.9 or len(g["nodes"]) == g["n_units"]
    assert all(e["drop"] >= 0.01 for e in g["edges"])
    rep = circuit_report(model, cfg, n_samples=512, keep=0.9)
    assert "x" in rep["profiles"] and rep["tok_label"].startswith("rank")
    rd = rep["readout"]
    assert 0.0 <= rd["pointer"]["attention_on_answer"] <= 1.0
    assert 0.0 <= rd["self"]["block_l0_changed"] <= 1.0


def test_blocking_attention():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0))
    T = cfg.seq_len
    with torch.no_grad():
        base = unit_forward(model, x)
        none = unit_forward(model, x, block={0: torch.zeros(T, T, dtype=torch.bool)})
        assert torch.allclose(none.logits, base.logits, atol=1e-6)
        m = torch.eye(T, dtype=torch.bool)
        A = unit_forward(model, x, block={0: m}).layers[0]["A"]
        assert A[:, :, torch.arange(T), torch.arange(T)].abs().max() == 0
        assert torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-5)


def test_cycle_reached():
    from tga_algzoo.unit_graph import cycle_reached

    x = torch.tensor([[1, 0, 2, 2], [1, 2, 3, 0]])  # a 2-cycle, a fixed point and a tail into it; a 4-cycle
    assert cycle_reached(x).tolist() == [[1, 1, 0, 0], [3, 3, 3, 3]]
