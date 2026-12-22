"""shrdlu's programs give their tasks' answers, and the compiler's listings give the programs'."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm, shrdlu
from tga_algzoo.cli import main
from tga_algzoo.compile import CannotCompile, compile_program, inputs, right, units
from tga_algzoo.decompile import decompile
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import TASK_REGISTRY, input_vocab, task_targets

PROGRAMS = Path(__file__).parent.parent / "programs"
NONE = {"flip_flop": lambda n, V: 2, "induction": lambda n, V: V}
SIZES = {"modadd": 2, "majority": 7}


def program(name: str):
    return shrdlu.load(PROGRAMS / f"{name}.shrdlu")


@pytest.mark.parametrize("name", sorted(p.stem for p in PROGRAMS.glob("*.shrdlu")))
def test_programs_answer_their_tasks(name):
    task = {"mode_by_token": "mode"}.get(name, name)
    spec, n = TASK_REGISTRY[task], SIZES.get(task, 6)
    real = spec.input_type == "continuous"
    V = None if real else input_vocab(task, n)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, n)) if real else rng.integers(0, V, (500, n))
    want = task_targets(spec, torch.as_tensor(x), V).numpy()
    none = NONE.get(task, lambda n, V: n)(n, V)
    assert np.array_equal(shrdlu.run(program(name), x, V, none=none), want)


def test_true_adds_as_one():
    p = shrdlu.parse("(define (f x) (+ (= (x 0) 1) (= (x 1) 1)))")
    assert shrdlu.run(p, [[1, 1], [1, 0], [0, 0]]).tolist() == [2, 1, 0]


def test_a_program_prints_as_it_reads():
    p = program("sort")
    q = shrdlu.parse(f"(define (sort x) {shrdlu.show(p.body)})")
    assert q.body == p.body and shrdlu.size(q.body) == shrdlu.size(p.body)


# (program, n, vocab, classes, none, causal): (QK, OV, MLP units), layers
SMALL = {
    ("sort", 6, 4, 4, None, False): ((0, 3, 0), 1),
    ("hist", 6, 4, 7, None, False): ((0, 4, 0), 1),
    ("mode", 6, 4, 4, None, False): ((0, 3, 0), 1),
    ("majority", 7, 2, 2, None, False): ((0, 1, 0), 1),
    ("prefix_count", 8, 2, 9, None, True): ((0, 1, 0), 1),
    ("dyck", 8, 2, 3, None, True): ((0, 2, 1), 2),
    ("reverse", 6, 6, 6, None, False): ((2, 1, 0), 1),
    ("hop4", 6, 6, 6, None, False): ((4, 2, 0), 2),
    ("rotate", 5, 5, 5, None, False): ((3, 2, 2), 2),
    ("flip_flop", 6, 4, 3, 2, True): ((0, 1, 1), 2),
    ("since_zero", 6, 3, 7, None, True): ((0, 1, 1), 2),
    ("modadd", 2, 17, 17, None, False): ((0, 1, 2), 1),
}


@pytest.mark.parametrize("case", SMALL, ids=lambda c: c[0])
def test_compiled_listings_are_exact_and_small(case):
    name, n, V, classes, none, causal = case
    p = program(name)
    lst = compile_program(p, n, V, classes, none, causal=causal)
    x = inputs(n, V)
    assert right(lst, p, x, none).all()
    want, layers = SMALL[case]
    got = units(lst)
    assert sum(got.values()) <= sum(want) and lst.n_layers <= layers, got

    again = asm.parse(asm.format_listing(lst))                     # as text, and as a float32 model
    model = asm.assemble(again, name)
    with torch.no_grad():
        out = torch.cat([model(torch.as_tensor(b)) for b in np.array_split(x, 8)]).argmax(-1).numpy()
    assert (out.reshape(len(x), -1) == shrdlu.run(p, x, V, none=n if none is None else none).reshape(len(x), -1)).all()


def test_what_no_pattern_covers_is_an_error():
    p = shrdlu.parse("(define (f x) (each i (prod j (+ 1 (x j)))))")
    with pytest.raises(CannotCompile):
        compile_program(p, 3, 3, 28)


# what the decompiler reads back from the compiler's listing, no longer than the program that went in
READ_BACK = {
    ("reverse", 6, 6, 6, None, False): "(each i (x (- n 1 i)))",
    ("majority", 7, 2, 2, None, False): "(< 3 (sum j (x j)))",
    ("hop2", 6, 6, 6, None, False): "(each i (x (x i)))",
    ("prefix_count", 8, 2, 9, None, True): "(each i (sum (j (<= j i)) (x j)))",
    ("sort", 6, 4, 4, None, False): "(each i (count (v values) (<= (count j (<= (x j) v)) i)))",
    ("since_zero", 6, 3, 7, None, True): "(each i (- i (last (j (& (<= j i) (= (x j) 0))) j -1)))",
}


@pytest.mark.parametrize("case", READ_BACK, ids=lambda c: c[0])
def test_compiled_listings_read_back_as_short_programs(case):
    name, n, V, classes, none, causal = case
    p = program(name)
    lst = compile_program(p, n, V, classes, none, causal=causal)
    x = inputs(n, V)
    read = decompile(lst, np.random.default_rng(0).permutation(x)[:1200], none=n, name=name)
    assert read.agree == 1 and right(lst, read.program, x, none).all()
    assert shrdlu.show(read.program.body) == READ_BACK[case] and read.size <= shrdlu.size(p)
    assert not read.leftover()


def test_a_listing_no_program_explains_says_so():
    model = build_model(ModelConfig(task="hist", seq_len=4, input_range=3, d_model=4, n_layers=1, n_heads=1, mlp_dim=4), seed=0).eval()   # untrained
    read = decompile(asm.disassemble(model, np.eye(4)), inputs(4, 3), none=4)
    assert read.agree < 1 and read.leftover()
    assert "closest program" in read.report() and "unexplained" in read.report()


def test_compile_and_decompile_from_the_command_line(tmp_path, capsys):
    out = str(tmp_path / "reverse.etaoin")
    main(["compile", str(PROGRAMS / "reverse.shrdlu"), "--seq-len", "5", "--vocab", "5", "--classes", "5", "--out", out])
    main(["decompile", out, "--name", "reverse"])
    assert capsys.readouterr().out.endswith("(define (reverse x) (each i (x (- n 1 i))))\n")
