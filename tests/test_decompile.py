import importlib.util
from pathlib import Path

import pytest
import torch

from tga_algzoo.compile import compile_program
from tga_algzoo.decompile import _atoms, decide, decompile, monotone, simplify, synth
from tga_algzoo.fuzz import random_program
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.program import check_source
from tga_algzoo.tasks import sample_batch, step_generator

_spec = importlib.util.spec_from_file_location("tc", Path(__file__).with_name("test_compile.py"))
_tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tc)
PROGRAMS = {p.task: p for p in _tc.PROGRAMS}
TEXTBOOK = _tc.TEXTBOOK


@pytest.mark.parametrize("task,expect", [
    ("hist", "x[k] == x[i]"),
    ("count_prev", "min(c00_x_eq_x[i], i)"),
    ("reverse", "k == n - 1 - i"),
    ("mode", "c00_x_eq_x[k] * 4 - x[k]"),
    ("argsort", "rank[k] == i"),
])
def test_compiled_programs_decompile_back_legibly(task, expect):
    prog = PROGRAMS[task]
    L = decompile(compile_program(prog), prog.task, prog.n)
    assert L.agreement == 1.0 or (task == "argsort" and L.agreement > 0.999)  # argsort: near-ties
    src = L.program.source()
    assert expect in src and "}.get(" not in src, src


@pytest.mark.parametrize("task,expect", [("sort", "x[k] < x[i]"), ("dyck", "x[k] == 0"), ("induction", "k == i - 1")])
def test_compiled_programs_decompile_back_exactly(task, expect):
    prog = PROGRAMS[task]
    L = decompile(compile_program(prog), prog.task, prog.n)
    assert L.agreement == 1.0
    assert expect in L.program.source()


@pytest.mark.parametrize("seed", [0, 2, 3, 9, 12, 18])
def test_random_compiled_programs_decompile_exactly(seed):
    prog = random_program(seed)
    assert decompile(compile_program(prog), prog.task, prog.n).agreement == 1.0


@pytest.mark.parametrize("i,expect", [(0, "rank[k] == 3"), (1, "rank[k] == 2"), (3, "rank[k] == 4")])
def test_compiled_textbook_models_decompile_to_their_selection(i, expect):
    prog = TEXTBOOK[i]
    d = decompile(compile_program(prog), prog.task, prog.n)
    assert d.agreement >= 0.999 and expect in d.program.source()
    x, _ = sample_batch(prog.task, prog.n, 200, generator=step_generator(2, 0))
    assert check_source(d.program, x) == 1.0


def test_a_continuous_answer_is_read_as_a_value():
    prog = TEXTBOOK[2]  # median n4: the mean of the middle two values
    d = decompile(compile_program(prog), prog.task, prog.n)
    src = d.program.source()
    assert "rank[k] == 1 or rank[k] == 2" in src and "x[k] for k in range(n)" in src
    assert d.agreement >= 0.98


def test_longest_cycle_decompiles_and_prints():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4,
                      input_range=4)
    d = decompile(build_model(cfg, seed=0).eval(), "longest_cycle", 4)
    x, _ = sample_batch("longest_cycle", 4, 200, generator=step_generator(3, 0), input_range=4)
    assert check_source(d.program, x) == 1.0
    assert 0.0 <= d.agreement <= 1.0 and d.source().startswith("def longest_cycle_n4(x):")


def test_search_pieces():
    i = torch.arange(6.0).repeat_interleave(6)
    k = torch.arange(6.0).repeat(6)
    cols = torch.stack([i, k], 1)
    assert synth(_atoms(["i", "k"], cols, 6), (k <= i) & (k != 2)) in ("k <= i and k != 2", "k != 2 and k <= i")
    assert simplify(["a[i]", "b[i]"], cols, 2 * i - k - 1, 6)[0] == "2 * a[i] - b[i] - 1"
    assert decide(["a[i]"], i[:, None], torch.where(i < 2, 0.0, torch.where(i == 4, 2.0, 1.0)), 6) is not None
    lv = (k == 3).double() * 10 + k   # the level orders keys by (k == 3, k)
    assert monotone(["i", "k"], cols, lv, 1) is None
    assert monotone(["i", "k"], cols, k, 1)[0] == "k"
