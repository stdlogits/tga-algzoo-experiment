import pytest

from tga_algzoo.compile import check, compile_program, trace_errors
from tga_algzoo.fuzz import random_program
from tga_algzoo.program import Count, Gather, Let, Program, Reduce, Seq, Value, check_source
from tga_algzoo.tasks import sample_batch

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
