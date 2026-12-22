"""shrdlu's programs give their tasks' answers, and the compiler's listings give the programs'."""

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm, shrdlu
from tga_algzoo.cli import main
from tga_algzoo.compile import CannotCompile, compile_program, inputs, right, units
from tga_algzoo.decompile import decompile
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.swap import swap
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


# steps to the end of each token's list: the link and the count double together
LENGTH = """(define (length x)
  (repeat 2 ((p x                      (each i (p (p i))))
             (d (each i (!= (x i) i))  (each i (+ (d i) (d (p i))))))
    d))"""


def test_repeat_runs_several_streams_together():
    x = np.array([[1, 2, 3, 3], [0, 0, 1, 1], [0, 1, 2, 3]])
    assert shrdlu.run(shrdlu.parse(LENGTH), x, 4).tolist() == [[3, 2, 1, 0], [0, 1, 2, 2], [0, 0, 0, 0]]
    one, short = (shrdlu.parse(f"(define (f x) {b})") for b in
                  ("(repeat 2 ((p x (each i (p (p i))))) p)", "(repeat 2 (p x) (each i (p (p i))))"))
    assert (shrdlu.run(one, x, 4) == shrdlu.run(short, x, 4)).all()


def test_a_repeat_over_several_streams_compiles():
    p = shrdlu.parse(LENGTH.replace("repeat 2", "repeat 3"))
    x = np.array(list(itertools.product(*(range(i, 7) for i in range(7)))))   # links that never point back, so every list ends
    lst = compile_program(p, 7, 7, 7, None, x=x)
    assert len(x) == 5040 and right(lst, p, x, None).all()


COUNTS = "(define (f x) (let* ((counts (each (v values) (count j (= (x j) v))))) {}))"


@pytest.mark.parametrize("name, body, classes", [
    ("hist", "(each i (counts (x i)))", 7),
    ("mode", "(first (v values (= (counts v) (maximum (u values) (counts u)))) v none)", 4),
    ("count_distinct", "(count (v values) (> (counts v) 0))", 5)])
def test_a_list_over_values_runs_and_compiles(name, body, classes):
    p, x = shrdlu.parse(COUNTS.format(body)), inputs(6, 4)
    assert (shrdlu.run(p, x, 4) == shrdlu.run(program(name), x, 4)).all()
    lst = compile_program(p, 6, 4, classes)
    assert right(lst, p, x).all()
    assert sum(units(lst).values()) == sum(units(compile_program(program(name), 6, 4, classes)).values())
    with pytest.raises(ValueError):
        shrdlu.run(shrdlu.parse(COUNTS.format("counts")), x, 4)


def test_a_hole_is_named_and_cannot_run():
    p = shrdlu.parse("(define (f x) (each i (+ (x i) (? L1 H0))))")
    assert shrdlu.holes(p) == ["(? L1 H0)"] and shrdlu.holes(program("hist")) == []
    with pytest.raises(ValueError, match="hole"):
        shrdlu.run(p, [[1, 2]], 3)
    with pytest.raises(CannotCompile, match="hole"):
        compile_program(p, 2, 3, 3)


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
    assert read.explains and read.source == "answers"


def test_the_swap_test_asks_where_the_heads_look():
    x = np.random.default_rng(0).permutation(inputs(6, 4))[:800]
    byval, mode, hop2, reverse = (program(k) for k in ("mode_by_token", "mode", "hop2", "reverse"))
    lst = compile_program(byval, 6, 4, 4, None)
    assert swap(lst, byval, x).explains
    s = swap(lst, mode, x)                                         # the same answers, computed another way
    assert s.agree == 1 and s.kept < 0.9 and s.alone and not s.explains
    lst = compile_program(hop2, 4, 4, 4, None)
    s = swap(lst, hop2, inputs(4, 4))
    assert s.explains and s.bare < 0.9 and s.heads["L0 H0"].read == "(x (x i))"
    assert swap(lst, reverse, inputs(4, 4)).kept < 0.9
    lst = compile_program(mode, 6, 4, 4, None)                     # heads that only add evenly suit any program
    assert swap(lst, mode, x).bare == 1


def test_a_listing_no_program_explains_says_so():
    model = build_model(ModelConfig(task="hist", seq_len=4, input_range=3, d_model=4, n_layers=1, n_heads=1, mlp_dim=4), seed=0).eval()   # untrained
    read = decompile(asm.disassemble(model, np.eye(4)), inputs(4, 3), none=4)
    assert read.agree < 1 and not read.explains and "closest program" in read.report()


def test_compile_and_decompile_from_the_command_line(tmp_path, capsys):
    out = str(tmp_path / "reverse.etaoin")
    main(["compile", str(PROGRAMS / "reverse.shrdlu"), "--seq-len", "5", "--vocab", "5", "--classes", "5", "--out", out])
    main(["decompile", out, "--name", "reverse"])
    assert capsys.readouterr().out.endswith("(define (reverse x) (each i (x (- n 1 i))))\n")
