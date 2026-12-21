import numpy as np
import torch

from tga_algzoo.asm import disassemble, interpret
from tga_algzoo.census import (
    _softmax_fit,
    allowed_keys,
    brackets,
    features,
    find_entry,
    read_heads,
    read_units,
    relations,
)
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator


def test_relations_name_what_they_say():
    cfg = ModelConfig(task="hop2", seq_len=5, d_model=8, n_heads=2, mlp_dim=8)
    x = torch.tensor([[1, 2, 0, 0, 3]])
    R = relations(cfg, x)
    assert R["j = x^1(i)"][0, 0].nonzero().flatten().tolist() == [1]
    assert R["j = x^2(i)"][0, 0].nonzero().flatten().tolist() == [2]
    assert R["j <= i & x_j = 0"][0, 3].nonzero().flatten().tolist() == [2, 3]
    assert R["j = last (j <= i & x_j = 0)"][0, 3].nonzero().flatten().tolist() == [3]
    assert R["j = first (j >= i & x_j = 0)"][0, 0].nonzero().flatten().tolist() == [2]
    assert R["x_j = answer"][0, 0].nonzero().flatten().tolist() == [1]      # hop2 at 0 is 2, held at 1


def test_reader_on_a_random_model():
    cfg = ModelConfig(task="induction", seq_len=6, d_model=8, n_heads=2, mlp_dim=8)
    lst = disassemble(build_model(cfg, seed=0), np.eye(8))
    x, _ = sample_batch(cfg.task, 6, 256, generator=step_generator(0, 0), input_range=cfg.input_range)
    run = interpret(lst, x)
    heads = read_heads(lst, cfg, x, run)
    assert len(heads) == 4 and all(len(h["relations"]) == 3 for h in heads)
    assert all(0 <= h["max_weight"] <= 1 for h in heads)
    units = read_units(lst, cfg, x, ["L0 OV 0.1", "L1 MLP 3"], run)
    assert set(units) == {"L0 OV 0.1", "L1 MLP 3"}
    F = features(cfg, x)
    assert all(v.shape == x.shape for v in F.values())


def test_brackets_follow_the_stack():
    cfg = ModelConfig(task="dyck2", seq_len=6, d_model=8, n_heads=2, mlp_dim=8)
    b = brackets(cfg, torch.tensor([[0, 2, 3, 1, 2, 1]]))                # ( [ ] ) [ )
    assert b["inner"].tolist() == [[6, 0, 1, 0, 6, 4]]                  # the open each token sees
    assert b["top"].tolist() == [[0, 1, 0, 2, 1, 1]]                    # ) doesn't match [: no pop
    assert (b["depth"] - 6).tolist() == [[1, 2, 1, 0, 1, 0]]


def test_causal_runs_and_their_keys():
    assert find_entry("census_flip_flop_n8_L2_c_l_s0").causal
    assert not find_entry("census_flip_flop_n8_L2_l_s0").causal
    cfg = ModelConfig(task="flip_flop", seq_len=4, d_model=8, n_heads=2, mlp_dim=8, causal=True)
    assert allowed_keys(cfg, 2).tolist() == [[True, True, True, False], [True, True, True, True]]


def test_softmax_fit_recovers_a_planted_head():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 6, 3, generator=g, dtype=torch.float64)
    beta = torch.tensor([2.0, -1.0, 0.5], dtype=torch.float64)
    ok = torch.ones(512, 6, dtype=torch.bool)
    ok[:, 4:] = torch.arange(512)[:, None] % 2 == 0                     # some queries see fewer keys
    a = (X @ beta).masked_fill(~ok, float("-inf")).softmax(-1)
    assert torch.allclose(_softmax_fit(X, a, ok), beta, atol=1e-2)


def test_reader_on_a_causal_model():
    cfg = ModelConfig(task="flip_flop", seq_len=6, d_model=8, n_heads=2, mlp_dim=8, causal=True)
    lst = disassemble(build_model(cfg, seed=0), np.eye(8))
    x, _ = sample_batch(cfg.task, 6, 256, generator=step_generator(0, 0), input_range=cfg.input_range)
    heads = read_heads(lst, cfg, x)
    assert all(-0.01 <= h["fit"]["single"][0][0] <= 1.01 for h in heads)
    assert all(not r["rel"].startswith("j > i") for h in heads for r in h["relations"])
