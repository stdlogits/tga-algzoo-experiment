import json

import pytest
import torch

from tga_algzoo.compile import check, compile_program, hand_argmax
from tga_algzoo.decompile import Probe, decompile
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.program import Average, Count, Decide, Let, Point, Program, Reduce, check_source
from tga_algzoo.tasks import get_task, sample_batch, step_generator

TEXTBOOK = [
    Program("2nd_argmax", 5, [Count("above", "x[k] > x[i]")], Point("above[j] == 1")),
    Program("argmedian", 5, [Count("above", "x[k] > x[i]")], Point("above[j] == 2")),
    Program("median", 4, [Count("above", "x[k] > x[i]")], Average("x[j]", "above[j] in (1, 2)")),
    Program("2nd_argmax", 6, [Reduce("top_at", "argmax", "x[k]")], Point("(top_at[j] != j, x[j])")),
]


@pytest.mark.parametrize("prog", TEXTBOOK)
def test_textbook_programs_solve_their_tasks_and_print_as_python(prog):
    x, y = sample_batch(prog.task, prog.n, 2048, generator=step_generator(0, 0))
    out = prog.run(x)
    if get_task(prog.task).task_type == "dist":
        assert (out == y).all()
    else:
        assert torch.allclose(out, y, atol=1e-6)
    assert check_source(prog, x[:100]) == 1.0
    again = Program.from_dict(json.loads(json.dumps(prog.to_dict())))
    assert torch.equal(again.run(x), out)


@pytest.mark.parametrize("prog", TEXTBOOK)
def test_compiled_models_run_their_programs(prog):
    model = compile_program(prog)
    assert model.cfg.n_layers == 2
    c = check(prog, model, n_samples=8192)
    if get_task(prog.task).task_type == "dist":
        assert c["model_vs_program"] >= 0.995
    else:
        assert c["model_vs_program"] <= 0.02


def test_hand_written_argmax():
    model = hand_argmax(6)
    x, y = sample_batch("argmax", 6, 4096, generator=step_generator(1, 0))
    with torch.no_grad():
        assert (model(x).argmax(-1) == y).float().mean() >= 0.999


def test_decompiling_a_compiled_model_recovers_its_program():
    prog = TEXTBOOK[0]
    model = compile_program(prog)
    d = decompile(model, model.cfg, n_samples=8192)
    assert d.report["agreement"] >= 0.99
    assert d.report["variable"].startswith(("above", "min(above"))
    x, _ = sample_batch(prog.task, prog.n, 200, generator=step_generator(2, 0))
    assert check_source(d.program, x) == 1.0


def test_longest_cycle_decompile_runs_and_prints():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4, input_range=4)
    model = build_model(cfg, seed=0).eval()
    d = decompile(model, cfg)
    assert isinstance(d.program.ret, Decide)
    x, _ = sample_batch("longest_cycle", 4, 200, generator=step_generator(3, 0), input_range=4)
    assert check_source(d.program, x) == 1.0
    assert 0.0 <= d.report["agreement"] <= 1.0


def test_decide_tree_prints_as_ifs():
    prog = Program("longest_cycle", 4, [Let("fixed", "x[i] == i")],
                   Decide(["fixed"], {"if": ["fixed", 1], "then": {"return": 0}, "else": {"return": 3}}))
    assert "if n_fixed >= 1:" in prog.source()
    x = torch.tensor([[0, 2, 3, 1], [1, 2, 3, 0]])
    assert prog.run(x).tolist() == [0, 3]


@pytest.mark.parametrize("prog", [
    Program("argmax", 5, [], Point("x[j]")),
    Program("2nd_argmax", 4, [Count("ge", "x[k] >= x[i]")], Point("ge[j] == 2")),
    Program("median", 5, [], Average("x[j]")),
])
def test_compiler_edge_cases(prog):
    c = check(prog, compile_program(prog), n_samples=4096)
    if get_task(prog.task).task_type == "dist":
        assert c["model_vs_program"] >= 0.995
    else:
        assert c["model_vs_program"] <= 1e-3


def test_sufficiency_is_not_fooled_by_an_identifier():
    # a random label with many values tells layer 1 nothing; in-sample cell means would hand each token
    # its own write back (sufficiency 1), leaving the token out keeps it near the floor
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="tga", d_model=6, n_layers=2, n_heads=1, mlp_dim=0)
    model = build_model(cfg, seed=0).eval()
    x, y = sample_batch("2nd_argmax", 4, 2048, generator=step_generator(4, 0))
    with torch.no_grad():
        pr = Probe(model, x, y, False)
        label = torch.randint(0, 5000, x.shape, generator=torch.Generator().manual_seed(0))
        assert pr.sufficiency(label) <= pr.sufficiency() + 0.05
