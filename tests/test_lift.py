import importlib.util
from pathlib import Path

import pytest
import torch

from tga_algzoo.compile import compile_program
from tga_algzoo.fuzz import random_program
from tga_algzoo.lift import decide, lift, monotone, simplify, synth, _atoms

_spec = importlib.util.spec_from_file_location("tc", Path(__file__).with_name("test_compile.py"))
_tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tc)
PROGRAMS = {p.task: p for p in _tc.PROGRAMS}


@pytest.mark.parametrize("task,expect", [
    ("hist", "x[k] == x[i]"),
    ("count_prev", "min(c00_x_eq_x[i], i)"),
    ("reverse", "k == n - 1 - i"),
    ("mode", "c00_x_eq_x[k] * 4 - x[k]"),
    ("argsort", "rank[k] == i"),
])
def test_compiled_programs_lift_back_legibly(task, expect):
    prog = PROGRAMS[task]
    L = lift(compile_program(prog), prog.task, prog.n)
    assert L.agreement == 1.0 or (task == "argsort" and L.agreement > 0.999)  # argsort: near-ties
    src = L.program.source()
    assert expect in src and "}[" not in src, src


@pytest.mark.parametrize("task,expect", [("sort", "x[k] < x[i]"), ("dyck", "x[k] == 0"), ("induction", "k == i - 1")])
def test_compiled_programs_lift_back_exactly(task, expect):
    prog = PROGRAMS[task]
    L = lift(compile_program(prog), prog.task, prog.n)
    assert L.agreement == 1.0
    assert expect in L.program.source()


@pytest.mark.parametrize("seed", [0, 2, 3, 9, 12, 18])
def test_random_compiled_programs_lift_exactly(seed):
    prog = random_program(seed)
    assert lift(compile_program(prog), prog.task, prog.n).agreement == 1.0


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
