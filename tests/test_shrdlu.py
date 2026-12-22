"""shrdlu's programs give their tasks' answers."""

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import shrdlu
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


COUNTS = "(define (f x) (let* ((counts (each (v values) (count j (= (x j) v))))) {}))"


@pytest.mark.parametrize("name, body", [
    ("hist", "(each i (counts (x i)))"),
    ("mode", "(first (v values (= (counts v) (maximum (u values) (counts u)))) v none)"),
    ("count_distinct", "(count (v values) (> (counts v) 0))")])
def test_a_list_over_values(name, body):
    p, x = shrdlu.parse(COUNTS.format(body)), np.array(list(itertools.product(range(4), repeat=6)))
    assert (shrdlu.run(p, x, 4) == shrdlu.run(program(name), x, 4)).all()
    with pytest.raises(ValueError):
        shrdlu.run(shrdlu.parse(COUNTS.format("counts")), x, 4)


def test_a_hole_is_named_and_cannot_run():
    p = shrdlu.parse("(define (f x) (each i (+ (x i) (? L1 H0))))")
    assert shrdlu.holes(p) == ["(? L1 H0)"] and shrdlu.holes(program("hist")) == []
    with pytest.raises(ValueError, match="hole"):
        shrdlu.run(p, [[1, 2]], 3)


def test_a_program_prints_as_it_reads():
    p = program("sort")
    q = shrdlu.parse(f"(define (sort x) {shrdlu.show(p.body)})")
    assert q.body == p.body and shrdlu.size(q.body) == shrdlu.size(p.body)
