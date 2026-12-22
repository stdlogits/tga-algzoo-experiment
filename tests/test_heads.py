"""What each head does: the terms of its score are found with their numbers, a table isn't, and wrong names don't pass."""

from __future__ import annotations

import numpy as np
import pytest

from tga_algzoo import shrdlu
from tga_algzoo.asm import interpret
from tga_algzoo.compile import compile_program, inputs
from tga_algzoo.decompile import _Layers
from tga_algzoo.heads import Does, Heads, _between, _Describer, _Head, _shapes, describe
from tga_algzoo.swap import silence, turns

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
    assert Heads(0.995, {}, 0.97, 0.4).holds
    assert Heads(0.995, {}, None, 0.4).holds                                  # no head needs terms
    assert not Heads(0.991, {}, 0.98, 0.4).holds                              # too close to what wrong names keep
    assert not Heads(0.999, {}, 0.995, 0.4).holds                             # wrong names pass as well
    assert not Heads(0.98, {}, None, 0.4).holds
    assert not Heads(0.995, {}, None, 0.95).holds                             # the heads hardly matter


def _compiled(body, n=4, V=4):
    p = shrdlu.parse(f"(define (f x) {body})")
    lst, x = compile_program(p, n, V, n + 1, n), inputs(n, V)
    r = _Layers(lst, x, None)
    return lst, p, x, interpret(lst, r.t), [[r.term("i"), r.term(["x", "i"])]] * lst.n_layers, r


def test_describes_a_compiled_listing():
    found = describe(*_compiled("(each i (x (- n 1 i)))"))
    assert found.kept == 1 and found.silent < 0.5
    assert found.does["L0 H0"].text == "looks where (x (- n 1 i)) does"


def test_a_short_score_does_the_work_of_a_look():
    d = _Describer(*_compiled("(each i (x (- n 1 i)))"))
    assert d.play({(0, 0): "1"}) >= 0.99
    assert "(- n 1 i)" in d.option(0, 0, "1")[0].text
    assert max(d.play({(0, 0): "1"}, draw=r) for r in range(3)) < 0.9


def test_says_which_value_a_head_looks_for():
    sharp, flat = np.r_[0, 0, 5, 0, np.zeros(4)], np.zeros(8)
    assert Does("lean", weights=sharp, values=4).text == "looks for (= (x j) 2), and evenly where there is none"
    assert Does("own", weights=flat, last=sharp, values=4).text == "looks evenly; the last token looks for (= (x j) 2), and evenly where there is none"
    assert Does("lean", weights=sharp[::-1], values=4).text == "looks for (= j 1), and evenly where there is none"


def test_a_head_that_takes_turns_says_one_constant_for_each_place_off_duty():
    pick = np.eye(3)[np.random.default_rng(0).integers(0, 3, (500, 3))]       # where the read looks, from each of 3 places
    A = np.where(pick.argmax(-1)[..., None] < 2, pick, 1 / 3)                 # the head does so unless it's place 2
    read, duty = turns(A, {"r": pick, "s": pick[::-1]})
    assert read == "r" and (duty == (pick.argmax(-1) < 2)).all()
    old = np.random.default_rng(1).normal(size=(500, 3))
    said = silence(np.zeros((500, 3)), old, duty).numpy()
    assert (said[duty] == 0).all() and all(len(np.unique(said[~duty[:, i], i])) == 1 for i in range(3))
