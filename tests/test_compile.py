import json

import pytest
import torch

from tga_algzoo.compile import check, compile_program, hand_argmax, trace_errors
from tga_algzoo.fuzz import random_program
from tga_algzoo.program import (
    Average,
    Count,
    Decide,
    Gather,
    Let,
    Point,
    Program,
    Reduce,
    Seq,
    Value,
    check_source,
)
from tga_algzoo.tasks import get_task, sample_batch, step_generator

# the AlgZoo tasks, as one would write them
TEXTBOOK = [
    Program("2nd_argmax", 5, [Count("above", "x[k] > x[i]")], Point("above[j] == 1")),
    Program("argmedian", 5, [Count("above", "x[k] > x[i]")], Point("above[j] == 2")),
    Program("median", 4, [Count("above", "x[k] > x[i]")], Average("x[j]", "above[j] in (1, 2)")),
    Program("2nd_argmax", 6, [Reduce("top_at", "argmax", "x[k]")], Point("(top_at[j] != j, x[j])")),
]

# RASP-style programs for the tasks beyond AlgZoo
PROGRAMS = [
    Program("hist", 6, [Count("h", "x[k] == x[i]")], Seq("h[j]")),
    Program("count_prev", 6, [Count("c", "x[k] == x[i] and k < i")], Seq("c[j]")),
    Program("reverse", 6, [Gather("r", "x", "n - 1 - i")], Seq("r[j]")),
    Program("sort", 6, [Count("p", "x[k] < x[i] or (x[k] == x[i] and k < i)"),
                        Reduce("s", "max", "x[k]", "p[k] == i")], Seq("s[j]")),
    Program("mode", 6, [Count("h", "x[k] == x[i]"), Let("score", "h[i] * 8 - x[i]"),
                        Reduce("top", "max", "score[k]"), Let("m", "(-top[i]) % 8")], Value("m[j]")),
    Program("dyck", 6, [Count("op", "x[k] == 0 and k <= i"), Let("depth", "2 * op[i] - i - 1"),
                        Count("neg", "depth[k] < 0 and k <= i"),
                        Let("out", "0 if neg[i] > 0 else (2 if depth[i] == 0 else 1)")], Seq("out[j]")),
    Program("induction", 6, [Gather("prev", "x", "i - 1"),
                             Reduce("hit", "argmax", "k", "prev[k] == x[i] and k >= 1 and k <= i", -1),
                             Let("out", "x[hit[i]] if hit[i] >= 0 else 4")], Seq("out[j]")),
    Program("argsort", 5, [Count("rank", "x[k] < x[i]"), Reduce("p", "argmax", "k", "rank[k] == i")], Seq("p[j]")),
]


@pytest.mark.parametrize("prog", PROGRAMS, ids=lambda p: p.task)
def test_programs_beyond_algzoo_solve_their_tasks_and_compile(prog):
    x, y = sample_batch(prog.task, prog.n, 2048)
    assert (prog.run(x) == y).float().mean() == 1.0
    assert check_source(prog, x[:200]) == 1.0
    c = check(prog, compile_program(prog), n_samples=4096)
    assert c["model_vs_program"] >= (0.995 if prog.task == "argsort" else 1.0)


@pytest.mark.parametrize("seed", range(24))
def test_random_programs_compile_sequence_by_sequence(seed):
    errs = trace_errors(random_program(seed), n_samples=1024)
    bad = {k: v for k, v in errs.items() if v["bad"] > 0.005}
    assert not bad, bad


@pytest.mark.parametrize("expr,tol", [("x[i] ** 2", 0.03), ("x[i] * x[i] * i", 0.1), ("abs(x[i]) ** 0.5", 0.02),
                                      ("x[i] * 3 % 2", 0.01), ("(x[i] > 0) - (x[i] < -1)", 0.02)])
def test_numerical_maps(expr, tol):
    from tga_algzoo.program import Point
    errs = trace_errors(Program("2nd_argmax", 5, [Let("u", expr)], Point("u[j]")), n_samples=2048)
    assert errs["u:num"]["bad"] < tol, errs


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
def test_compiled_textbook_models_run_their_programs(prog):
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
