import numpy as np
import torch

from tga_algzoo.asm import disassemble, interpret
from tga_algzoo.census import features, read_heads, read_units, relations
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
