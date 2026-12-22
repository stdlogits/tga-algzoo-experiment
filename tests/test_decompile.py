"""The decompiler: compiled listings read back layer by layer, holes, and what keeps tables out."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.asm import disassemble, interpret
from tga_algzoo.asm import read as sexprs
from tga_algzoo.compile import compile_program, inputs
from tga_algzoo.decompile import (
    _fitted,
    _Layers,
    _shorter_than_table,
    average,
    codes,
    decompile,
    guess,
)
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.swap import _depth, swap
from tga_algzoo.terms import Term

PROGRAMS = {                                                                  # what a token holds after each layer, and the program
    "reverse": ("(each i (x (- n 1 i)))", 4, 4),
    "hop4": ("(each i (x (x (x (x i)))))", 4, 4),
    "hist": ("(each i (count j (= (x j) (x i))))", 4, 3),
    "sort": ("(each i (count (v values) (<= (count j (<= (x j) v)) i)))", 4, 3),
    "rotate": ("(each i (x (% (+ i (x 0)) n)))", 4, 4),
}


def _listing(name: str):
    body, n, V = PROGRAMS[name]
    return compile_program(shrdlu.parse(f"(define (f x) {body})"), n, V, max(n, V) + 1, n)


@pytest.mark.parametrize("name", PROGRAMS)
def test_reads_a_compiled_listing(name):
    lst = _listing(name)
    r = decompile(lst, none=lst.n)
    x = inputs(lst.n, lst.vocab)
    want = shrdlu.run(shrdlu.parse(f"(define (f x) {PROGRAMS[name][0]})"), x, lst.vocab, none=lst.n)
    assert r.right and r.swap.agree == 1
    assert (shrdlu.run(r.program, x, lst.vocab, none=lst.n) == want).all()
    assert all(layer.kept >= 0.99 > layer.wrong for layer in r.layers)
    assert shrdlu.size(r.program) <= shrdlu.size(shrdlu.parse(f"(define (f x) {PROGRAMS[name][0]})"))


def test_a_pointer_is_followed_twice():
    r = decompile(_listing("hop4"), none=4)
    assert shrdlu.show(r.program.body) == PROGRAMS["hop4"][0]
    assert ["x", ["x", "i"]] in [t.expr for t in r.layers[0].held]
    assert r.layers[1].looks["L1 H0"][0].text == "(= j (x (x i)))"


def test_what_has_no_name_is_a_hole():
    """An untrained model computes nothing short, so the program has a hole and no table."""
    cfg = ModelConfig(task="hist", seq_len=5, d_model=8, n_layers=1, n_heads=2, mlp_dim=8)
    torch.manual_seed(0)
    r = decompile(disassemble(build_model(cfg), np.eye(8)), none=5)
    assert not r.right and not r.explains and shrdlu.holes(r.program)
    assert "not read" in r.report()
    with pytest.raises(ValueError, match="hole"):
        shrdlu.run(r.program, np.zeros((1, 5), int), 5)


def test_holding_the_residual():
    lst = _listing("hop4")
    x = torch.as_tensor(inputs(4, 4))
    run = interpret(lst, x)
    same = interpret(lst, x, hold={"L1 attn": lambda r: r}, base=run)
    torch.testing.assert_close(same.logits, run.logits)
    flat = {"L1 attn": lambda r: r.mean((0, 1), keepdim=True).expand_as(r)}
    held = interpret(lst, x, hold=flat, base=run)
    torch.testing.assert_close(held.logits, interpret(lst, x, hold=flat).logits)
    assert (held.logits == held.logits[:1, :1]).all()                          # nothing about the input gets past the hold
    torch.testing.assert_close(held.resid["L1 attn"], run.resid["L1 attn"])    # what was there before is kept for reading


def test_states():
    like = np.zeros((2, 3))
    a, b = Term("a", np.array([[0., 1, 0], [1, 1, 0]])), Term("b", np.array([[0., 0, 0], [1, 0, 0]]))
    c = codes([a, b], like)
    assert len(np.unique(c)) == 3 and c[0, 0] == c[0, 2] == c[1, 2] and c[0, 1] == c[1, 1] != c[1, 0]
    z = torch.arange(6, dtype=torch.float64).reshape(2, 3, 1)
    assert average(c, z)[0, 0, 0] == (0 + 2 + 5) / 3 and average(c, z)[1, 0, 0] == 3


def test_a_state_is_judged_by_the_other_tokens_in_it():
    rng = np.random.default_rng(0)
    b, s = rng.integers(0, 4, (300, 5)).astype(float), rng.normal(size=(300, 5))
    x = Term(["x", "i"], b)
    see, z = torch.eye(2, dtype=torch.float64), torch.as_tensor(np.stack([b**2, s], -1))
    out = guess([x], z, see)
    torch.testing.assert_close(out[..., 0], z[..., 0])                        # settled by x, so the others say it
    assert float(((out - z)[..., 1] ** 2).mean()) > 0.9                       # a token's own noise is not
    every = Term("s", np.arange(1500.0).reshape(300, 5))                      # a state for every token gives nothing away
    assert float(((guess([x, every], z, see) - z)[..., 1] ** 2).mean()) > 0.9


def test_counts_seen_once_are_added_up():
    x = np.random.default_rng(0).integers(0, 6, (400, 8))
    lists = np.repeat((x[:, :, None] == np.arange(6)).sum(1)[:, None], 8, 1).astype(float)
    t = Term(["count", "_j", ["=", ["x", "_j"], "v"]], lists)
    assert (np.bincount(codes([t], x).reshape(-1)) == 8).mean() > 0.4         # many inputs have counts no other has
    z = torch.as_tensor(np.stack([(lists > 0).sum(-1), lists @ np.arange(6.0)], -1), dtype=torch.float64)
    torch.testing.assert_close(guess([t], z, torch.eye(2, dtype=torch.float64)), z, atol=0.05, rtol=0)


def test_wrong_names_move_every_place_and_value():
    lst = _listing("hop4")
    r = _Layers(lst, inputs(4, 4), None)
    t, rng = r.term(["x", ["x", "i"]]), np.random.default_rng(0)
    d = r.wrong(t, rng).data
    b = np.arange(len(r.x))[:, None]
    to = [{int(u) for u in np.unique(np.flatnonzero([(d[r.x == v] == r.x[np.nonzero(r.x == v)[0], w]).all() for w in range(4)]))} for v in range(4)]
    assert all(len(w) == 1 and v not in w for v, w in enumerate(to)) and (r.x[b, r.x] == t.data).all()
    first = r.term(["x", 0.0])
    assert np.isin(r.wrong(first, rng).data, first.data).all()                # dealt to other inputs


def test_tables_are_kept_out():
    s = Term("s", np.arange(6.0)[None])
    listed = "s"
    for v, w in enumerate([3, 1, 4, 1, 5, 9]):
        listed = ["if", ["=", "s", v], w, listed]
    assert not _shorter_than_table(listed, [s], s.data)
    assert _shorter_than_table(["%", ["+", "s", 1], "n"], [s], s.data)
    assert _fitted(["&", [">", "_j", 3.0], ["=", ["x", "_j"], ["-", ["x", "i"], 1]]]) == 1


def test_a_layer_only_gets_looks_it_could_know():
    depth = lambda e: _depth(sexprs(e)[0])
    assert [depth(e) for e in ("(x i)", "(x 0)", "(x (x i))", "(x (x (x i)))", "(maximum (v values) (count j (= (x j) v)))")] == [0, 1, 1, 2, 1]
    lst = _listing("hop4")
    w = swap(lst, shrdlu.parse(f"(define (f x) {PROGRAMS['hop4'][0]})"), inputs(4, 4), none=4)
    assert w.explains and w.heads["L0 H0"].read == "(x (x i))" and w.heads["L1 H0"].read != "(x (x i))"
