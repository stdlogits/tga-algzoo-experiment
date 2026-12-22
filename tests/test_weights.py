"""Short weights: the terms are found with their numbers, a table isn't, and wrong names don't pass."""

from __future__ import annotations

import numpy as np
import pytest

from tga_algzoo import shrdlu
from tga_algzoo.asm import interpret
from tga_algzoo.compile import compile_program, inputs
from tga_algzoo.reader import _Reader
from tga_algzoo.swap import depths, looks
from tga_algzoo.weights import Weights, _between, _Head, _shapes, weigh

N, V = 6, 6


def _head(score, seed=0):
    """A head on random inputs whose softmax has this score, with the fixed weights' features."""
    x = np.random.default_rng(seed).integers(0, V, (400, N))
    place = np.broadcast_to(np.arange(N), x.shape)
    s = score(place[:, :, None], place[:, None], x[:, :, None], x[:, None]) * np.ones((1, N, 1))
    A = np.exp(s - s.max(-1, keepdims=True))
    F = np.concatenate([np.eye(V)[x], np.broadcast_to(np.eye(N), (len(x), N, N))], -1)
    head = _Head(A / A.sum(-1, keepdims=True), np.ones((N, N), bool), F)
    sides = [("i", place.astype(float)), (["x", "i"], x.astype(float))], [("_j", place.astype(float)), (["x", "_j"], x.astype(float))]
    asks, keys = ([s for e, d in side for s in _shapes(e, d)] for side in sides)
    return head, asks, keys, [p for k, kd in sides[1] for q, qd in sides[0] for p in _between(k, q, kd, qd)]


def _grow(head, asks, keys, pairs, most):
    terms = []
    for _ in range(most):
        terms = head.add(terms, asks, keys, pairs)
    return {shrdlu.show(e): c for (e, _), c in zip(terms, head.t[V + N:], strict=True)}


def test_finds_the_terms_and_their_numbers():
    found = _grow(*_head(lambda i, j, xi, xj: 1.5 * (xj == xi) - 0.4 * np.abs(i - j) + 0.3 * xj), 2)
    assert set(found) == {"(= (x _j) (x i))", "(abs (- i _j))"}
    assert found["(= (x _j) (x i))"] == pytest.approx(1.5, abs=0.05)
    assert found["(abs (- i _j))"] == pytest.approx(-0.4, abs=0.02)


def test_finds_a_ramp_on_one_side():
    found = _grow(*_head(lambda i, j, xi, xj: 1.2 * (i == 0) * xj), 1)
    assert list(found) == ["(* (= i 0) (x _j))"]


def test_a_table_of_weights_has_no_short_terms():
    table = np.random.default_rng(3).normal(0, 1.5, (N, V))
    head, *rest = _head(lambda i, j, xi, xj: table[i, xj])
    lean = np.abs(head.P - head.A).sum(-1).mean()
    _grow(head, *rest, 3)
    assert np.abs(head.P - head.A).sum(-1).mean() > 0.4 * lean


def test_the_names_have_to_beat_wrong_ones():
    assert Weights(0.995, 0.97, 0.8, {}).holds
    assert not Weights(0.991, 0.989, 0.8, {}).holds                           # too close to what wrong names keep
    assert not Weights(0.999, 0.995, 0.8, {}).holds                           # wrong names pass as well
    assert not Weights(0.98, 0.5, 0.5, {}).holds


def test_weighs_a_compiled_listing():
    p = shrdlu.parse("(define (f x) (each i (x (- n 1 i))))")
    lst = compile_program(p, 4, 4, 5, 4)
    x = inputs(4, 4)
    r = _Reader(lst, x, None)
    reads = looks(p, x, 4, False)
    held = [[r.term("i"), r.term(["x", "i"])]] * lst.n_layers
    w = weigh(lst, x, interpret(lst, r.t), held, r.key, reads, depths(reads))
    assert w.kept >= 0.99 > w.lean
    assert "(- n 1 i)" in w.text("L0 H0")
