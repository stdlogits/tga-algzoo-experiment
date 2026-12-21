import pytest
import torch

from tga_algzoo.asm import disassemble, interpret
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.unit_graph import circuit_report, unit_graph, unit_key, unit_kind


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="2nd_argmax", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=8),
        ModelConfig(task="median", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=0),
        ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=4, input_range=4),
    ],
)
def test_patching_a_constant_writer_changes_nothing(cfg):
    model = build_model(cfg, seed=0).eval()
    lst = disassemble(model)
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0), input_range=cfg.input_range)
    run = interpret(lst, x)
    pos = run.writes["pos"].mean(0)  # the same in every input
    out = interpret(lst, x, patch={("L1 QK 0.0", "q"): {"pos": pos}, ("output", "read"): {"pos": pos}})
    assert torch.allclose(out.logits, run.logits, atol=1e-10)


def test_unit_names_and_keys():
    assert unit_kind("L1 QK 0.3") == ("qk", 1) and unit_kind("output") == ("out", -1)
    assert unit_key("L1 QK 1.2", 4) == ["qk", 1, 1, 2]
    assert unit_key("L0 OV 1.2", 4) == ["ov", 0, 6]
    assert unit_key("L1 MLP 5", 4) == ["mlp", 1, 5]


def test_unit_graph_keeps_the_answers():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=1).eval())
    g = unit_graph(lst, cfg, n_samples=512, keep=0.9)
    assert g["circuit_agree"] >= 0.9 or len(g["nodes"]) == g["n_units"]
    assert all(e["drop"] >= 0.01 for e in g["edges"])
    rep = circuit_report(lst, cfg, n_samples=512, keep=0.9)
    assert "x" in rep["profiles"] and rep["tok_label"].startswith("rank")
    rd = rep["readout"]
    assert 0.0 <= rd["pointer"]["attention_on_answer"] <= 1.0
    assert 0.0 <= rd["self"]["block_l0_changed"] <= 1.0


def test_unit_graph_judges_every_token_with_readout_all():
    cfg = ModelConfig(task="hist", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=0).eval())
    rep = circuit_report(lst, cfg, n_samples=256, keep=0.9)
    assert rep["circuit_agree"] >= 0.9 or len(rep["nodes"]) == rep["n_units"]
    assert rep["ans_label"] == "network answer"


def test_blocking_attention():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=0).eval())
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0))
    T = cfg.seq_len
    base = interpret(lst, x)
    none = interpret(lst, x, block={0: torch.zeros(T, T, dtype=torch.bool)})
    assert torch.allclose(none.logits, base.logits, atol=1e-12)
    A = interpret(lst, x, block={0: torch.eye(T, dtype=torch.bool)}).layers[0]["A"]
    assert A[:, :, torch.arange(T), torch.arange(T)].abs().max() == 0
    assert torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-12)


def test_cycle_reached():
    from tga_algzoo.unit_graph import cycle_reached

    x = torch.tensor([[1, 0, 2, 2], [1, 2, 3, 0]])  # a 2-cycle, a fixed point and a tail into it; a 4-cycle
    assert cycle_reached(x).tolist() == [[1, 1, 0, 0], [3, 3, 3, 3]]
