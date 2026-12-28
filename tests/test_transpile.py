"""Comprehensive CPU-only test suite for shrdlu v4 `transpile.py` and `detranspile.py`."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest
import torch

from tga_algzoo.transpile import shrdlu_to_py as detranspile, py_to_shrdlu as transpile
from tga_algzoo import shrdlu
from tga_algzoo.models.tasks import sample_batch, step_generator
from tga_algzoo.transpile.py_to_shrdlu import (
    TranspileError,
    bin_of,
    cdf,
    count_of,
    d4_mul,
    gather,
    hist,
    kth_largest,
    mode,
    one_hot,
    opaque_hole,
    paired,
    ptr_hop,
    rank,
    s3_mul,
    shrdlu_program,
    soft_eq,
    soft_if,
    soft_lt,
    transpile_to_text,
    vote,
)

# Forbidden v3 forms that must NEVER appear in any v4 transpiled output
_LEGACY_V3_TOKENS = frozenset(
    {
        "fetch", "select", "where", "lex", "steer", "anti", "shift",
        "accum", "accum~", "toggle", "kv-store", "kv-get", "combine",
        "scale-temp", "define-rep", "causal", "nope", "lambda", "map",
        "prefix-or", "reset-count", "hist-of", "quantize", "argmax-vec",
        "cumsum-vec", "vec-ref",
    }
)


def _assert_pure_v4(prog: shrdlu.Program, *, vocab_size: int | None = None) -> None:
    """Assert `prog` passes v4 check_program and contains zero legacy v3 forms."""
    assert shrdlu.check_program(prog, vocab_size=vocab_size) == []
    text = shrdlu.format_program(prog)
    reparsed = shrdlu.parse_program(text)
    assert shrdlu.check_program(reparsed, vocab_size=vocab_size) == []

    def _walk(expr):
        if isinstance(expr, list) and expr:
            h = expr[0]
            if isinstance(h, str):
                assert h not in _LEGACY_V3_TOKENS, f"legacy v3 form `{h}` emitted in:\n{text}"
            for a in expr[1:]:
                _walk(a)

    for stmt in prog.body:
        _walk(stmt)


# ---------------------------------------------------------------------------
# 1. Detranspiler: EVERY worked example in `docs/shrdlu.md`
# ---------------------------------------------------------------------------

def test_detranspile_every_doc_example():
    """Every standalone program in docs/shrdlu.md detranspiles to standalone Python and matches eval_program."""
    doc = (Path(__file__).parent.parent / "docs" / "shrdlu.md").read_text()
    blocks = re.findall(r"```scheme\n(.*?)```", doc, re.DOTALL)

    lm_words = [".", " of", " the", " same", " first", " for", " course", "course", " a", " ", "cat", "sat"]
    tok_to_id = {w: i for i, w in enumerate(lm_words)}
    id_to_tok = {i: w for i, w in enumerate(lm_words)}

    verified = 0
    for blk in blocks:
        first = blk.strip().split()[0].lstrip("(")
        if first not in shrdlu.ARCHES or "body ..." in blk:
            continue
        prog = shrdlu.parse_program(blk)
        gen = torch.Generator().manual_seed(17)
        if prog.tokenizer is not None:
            seq = torch.tensor(
                [[tok_to_id[w] for w in ["cat", ".", " of", " the", " ", " for", "cat", "sat"]]],
                dtype=torch.long,
            )
            rep = detranspile.verify_detranspiled(
                prog,
                seq,
                decode_token=lambda i: id_to_tok[i],
                encode_token=lambda s: tok_to_id[s],
                vocab_size=len(lm_words),
            )
        elif prog.vocab is not None:
            x = torch.randint(0, prog.vocab, (16, prog.n), generator=gen)
            rep = detranspile.verify_detranspiled(prog, x)
        else:
            x = torch.randn((16, prog.n), generator=gen)
            rep = detranspile.verify_detranspiled(prog, x)
        assert rep["exact"], f"Doc example mismatch:\n{blk}\n-> {rep['agree']} err={rep['max_abs_err']}\n{rep['code']}"
        # Verify zero runtime dependency on tga_algzoo or torch
        assert "tga_algzoo" not in rep["code"]
        assert "torch" not in rep["code"]
        verified += 1
    assert verified >= 18


# ---------------------------------------------------------------------------
# 2. Detranspiler exactness across full algorithmic task suite + edge cases
# ---------------------------------------------------------------------------

_TASK_SUITE: list[tuple[str, int, int | None, str]] = [
    ("prefix_parity", 8, 2, "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"),
    ("prefix_count", 8, 2, "(hybrid (n 8) (in 2) (out 9) (readout all) (prefix-count (= in 1)))"),
    ("flip_flop", 8, 8, "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))"),
    ("since_zero", 8, 4, "(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))"),
    (
        "dyck", 8, 2,
        """(hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
          (define d (prefix-sum (if (= in 0) 1 -1)))
          (cond ((prefix-any? (< d 0)) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))""",
    ),
    (
        "dyck2", 8, 4,
        """(hybrid (n 8) (in 4) (out (broken open balanced)) (readout all)
          (define opens (= (% in 2) 0))
          (define kind (div in 2))
          (define d (prefix-sum (if opens 1 -1)))
          (define stk (scan-dict 1 (if opens (- d 1) 'none) kind))
          (define top (ref stk d 'none))
          (define bad (and (not opens) (or (< d 0) (<> top kind))))
          (cond ((prefix-any? bad) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))""",
    ),
    (
        "kv_overwrite", 13, 8,
        """(hybrid (n 13) (in 8) (out 4) (readout last)
          (define k (prev in 2))
          (define v (prev in 1))
          (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))""",
    ),
    ("induction", 6, 4, "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))"),
    ("kv_overflow", 21, 20, "(hybrid (n 21) (in 20) (out 10) (readout last) (- (lookup-last (prev in) in in) 10))"),
    ("argmax", 8, None, "(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))"),
    ("running_max", 8, None, "(hybrid (n 8) val (out real) (readout all) (max-of x))"),
    ("mode", 6, 4, "(hybrid (n 6) (in 4) (out 4) (readout last) (mode in))"),
    ("s3_compose", 8, 6, "(hybrid (n 8) (in 6) (out 6) (readout all) (scan-group s3-mul in))"),
    ("hist", 6, 4, "(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))"),
    ("argoutlier", 6, None, "(btga (n 6) val (out 6) (readout last) bidirectional ape (-> x (- (mean x)) (abs) (argmax-of pos)))"),
    ("2nd_argmax", 8, None, "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 2 x))"),
    (
        "median", 6, None,
        """(btga (n 6) val (out real) (readout last) bidirectional ape
          (define rk (rank x))
          (define lo (attend (j) (if (= (at j rk) (div (- n 1) 2)) 0 -inf) (at j x)))
          (define hi (attend (j) (if (= (at j rk) (div n 2)) 0 -inf) (at j x)))
          (/ (+ lo hi) 2))""",
    ),
    ("window_argmax", 8, None, "(btga (n 8) val (out 8) (readout all) bidirectional ape (window-argmax 3 x))"),
    ("reverse", 6, 6, "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))"),
    ("hop8", 8, 8, "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 8 pos in))"),
    ("sort", 6, 6, "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (bin pos (* (cdf in) n)))"),
    ("modadd", 2, 17, "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))"),
    (
        "count_distinct", 6, 6,
        """(bgdn (n 6) (in 6) (out 7) (readout last)
          (define seen (scan-dict 1 (prev in) #t))
          (prefix-count (not (ref seen in #f))))""",
    ),
    ("prev_same", 6, 4, "(btga (n 6) (in 4) (out 6 none) (readout all) bidirectional ape (prev-same in pos 'none))"),
    (
        "kth_one", 6, 2,
        """(btga (n 6) (in 2) (out 6 none) (readout all) bidirectional ape
          (define c (int (* (attend (j) 0 (if (and (<= (at j pos) pos) (= (at j in) 1)) 1.0 0.0)) n)))
          (attend (j) (if (and (= (at j in) 1) (= (at j c) (+ pos 1))) (at j pos) -inf) (at j pos) 'none))""",
    ),
]


@pytest.mark.parametrize(("task", "seq_len", "vocab", "src"), _TASK_SUITE, ids=[t[0] for t in _TASK_SUITE])
def test_detranspile_exactness_task_suite(task, seq_len, vocab, src):
    prog = shrdlu.parse_program(src)
    x, _ = sample_batch(task, seq_len, 32, generator=step_generator(17, 0), input_range=vocab)
    rep = detranspile.verify_detranspiled(prog, x, atol=1e-5)
    assert rep["exact"], f"{task}: agree={rep['agree']} err={rep['max_abs_err']}\n{rep['code']}"
    assert "tga_algzoo" not in rep["code"]
    assert "torch" not in rep["code"]


def test_detranspile_lm_fragment_holes_and_v4_edge_cases():
    """Verify LM score algebra, holes, paired?, case, scan-dict 'flip/'add/composite, 'none, nested attend."""
    # 1. LM circuit fragment with mock tokenizer + holes
    words = [".", " of", " the", " same", " first", " for", " course", "course", " a", " ", "cat", "sat"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    src_lm = """(hybrid (n 16) (tokenizer "mock/demo") (readout all)
      (define prev-tok (prev in))
      (define sent-end (= in "."))
      (define sent-ctx (latch (= prev-tok ".") in))
      (define past-mem (scan-dict~ (if sent-end 0.5 0.99) (prev in 2) (one-hot (prev in 1))))
      (define draft
        (-> (ref past-mem in)
            (+ (one-hot (lookup-last (prev in 2) (prev in 1) in 'none)))
            (- (ema 0.7 (one-hot in)))
            (+ (vote (ngram? (vec " of" " the") in) (vec " same" " first") 0.3))
            (+ (vote (in? in (vec " of" " for")) (vec " course" "course") 0.2))
            (+ (? (from in prev-tok sent-ctx) (type (vec out))))))
      (define top (argmax draft))
      (* (+ draft (vote (= top " the") (vec " a") -0.4))
         (if (= in " ") 0.55 1)))"""
    seq = torch.tensor([[t2i[w] for w in ["cat", ".", " of", " the", " ", " for", "cat", "sat"]]], dtype=torch.long)
    rep_lm = detranspile.verify_detranspiled(
        src_lm, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=len(words)
    )
    assert rep_lm["exact"], f"LM mismatch: {rep_lm['agree']} {rep_lm['max_abs_err']}\n{rep_lm['code']}"
    assert "opaque_hole" in rep_lm["code"]

    # 2. Edge cases
    edge_cases = [
        (
            "nested_attend_inside_at",
            """(btga (n 5) val (out 5) (readout all) bidirectional ape
              (attend (j1)
                (if (= (at j1 (int (* (attend (j2) 0 (if (< (at j2 x) x) 1.0 0.0)) n))) 2) 0 -inf)
                (at j1 pos)))""",
            torch.randn(12, 5, generator=torch.Generator().manual_seed(7)),
        ),
        (
            "soft_attend_if_cmp",
            """(btga (n 5) val (out real) (readout all) bidirectional ape
              (define a (attend~ (j) (* (=~ x (at j x)) 2.0) (at j x)))
              (if~ (<~ a x 0.5) a x))""",
            torch.randn(12, 5, generator=torch.Generator().manual_seed(9)),
        ),
        (
            "composite_flip_dict",
            """(bgdn (n 6) (in 4) (out real) (readout all)
              (define k (vec (prev in) in))
              (define d (scan-dict 1 k 0.5 'flip))
              (ref d k))""",
            torch.tensor([[1, 2, 1, 2, 1, 2], [0, 0, 1, 1, 0, 0]]),
        ),
        (
            "add_dict_reset",
            """(bgdn (n 6) (in 4) (out real) (readout all)
              (define d (scan-dict (if (= in 0) 0 1) in 1.0 'add))
              (ref d in))""",
            torch.tensor([[1, 2, 1, 0, 1, 1], [3, 3, 3, 2, 0, 3]]),
        ),
        (
            "paired_case_d4",
            """(hybrid (n 6) (in 8) (out 8) (readout all)
              (define g (scan-group d4-mul in))
              (define m (paired? (vec 0 2 4) (vec 1 3 5) in (prev in)))
              (case (if m 1 0) (1 g) ((vec 0) (% g 4)) (else 0)))""",
            torch.randint(0, 8, (16, 6), generator=torch.Generator().manual_seed(11)),
        ),
        (
            "none_edge_cases",
            """(hybrid (n 5) (in 4) (out 2) (readout all)
              (define p (prev in))
              (or (<= p 10) (or (>= p -10) (between? -10 p 10))))""",
            torch.randint(0, 4, (16, 5), generator=torch.Generator().manual_seed(13)),
        ),
        (
            "mod_plus_group_and_blocks",
            """(bgdn (n 6) (in 5) (out 5) (readout all) (blocks 2 2)
              (scan-group (mod+ 5) in))""",
            torch.randint(0, 5, (16, 6), generator=torch.Generator().manual_seed(15)),
        ),
    ]
    for ename, esrc, ex in edge_cases:
        rep = detranspile.verify_detranspiled(esrc, ex)
        assert rep["exact"], f"{ename}: agree={rep['agree']} err={rep['max_abs_err']}\n{rep['code']}"


# ---------------------------------------------------------------------------
# 3. Forward transpiler: Python -> shrdlu v4 -> shrdlu.eval_program (20 tasks!)
# ---------------------------------------------------------------------------

@shrdlu_program(arch="hybrid", n=8, vocab=2, out=2, readout="all")
def _py_prefix_parity(tokens):
    parity = False
    outputs = []
    for tok in tokens:
        if tok == 1:
            parity = not parity
        outputs.append(parity)
    return outputs


@shrdlu_program(arch="hybrid", n=8, vocab=8, out=(2, "none"), readout="all")
def _py_flip_flop(tokens):
    state = None
    outputs = []
    for tok in tokens:
        if tok < 2:
            state = tok
        outputs.append(state)
    return outputs


@shrdlu_program(arch="hybrid", n=8, vocab=4, out=9, readout="all")
def _py_since_zero(tokens):
    cnt = 0
    outputs = []
    for tok in tokens:
        if tok == 0:
            cnt = 0
        else:
            cnt = cnt + 1
        outputs.append(cnt)
    return outputs


BROKEN = 0
OPEN = 1
BALANCED = 2


@shrdlu_program(arch="hybrid", n=8, vocab=2, out=("broken", "open", "balanced"), readout="all")
def _py_dyck(tokens):
    d = 0
    broken = False
    outputs = []
    for tok in tokens:
        d += 1 if tok == 0 else -1
        if d < 0:
            broken = True
        if broken:
            res = BROKEN
        elif d == 0:
            res = BALANCED
        else:
            res = OPEN
        outputs.append(res)
    return outputs


@shrdlu_program(arch="hybrid", n=13, vocab=8, out=4, readout="last")
def _py_kv_overwrite(tokens):
    prev1 = None
    prev2 = None
    mem = {}
    ans = 0
    for tok in tokens:
        if prev2 is not None and prev2 < 4:
            mem[prev2] = prev1 - 4
        ans = mem.get(tok, 0)
        prev2 = prev1
        prev1 = tok
    return ans


@shrdlu_program(arch="hybrid", n=6, vocab=4, out=(4, "none"), readout="all")
def _py_induction(tokens):
    prev_tok = None
    mem = {}
    outputs = []
    for tok in tokens:
        if prev_tok is not None:
            mem[prev_tok] = tok
        pred = mem.get(tok, None)
        outputs.append(pred)
        prev_tok = tok
    return outputs


@shrdlu_program(arch="hybrid", n=21, vocab=20, out=10, readout="last")
def _py_kv_overflow(tokens):
    n = len(tokens)
    prev_k = [tokens[t - 1] if t >= 1 else None for t in range(n)]
    found = [next((tokens[j] for j in reversed(range(t + 1)) if tokens[t] == prev_k[j]), 10) for t in range(n)]
    return [found[t] - 10 for t in range(n)][-1]


@shrdlu_program(arch="hybrid", n=8, val=True, out=8, readout="last")
def _py_argmax(xs):
    n = len(xs)
    return [max(range(t + 1), key=lambda j: xs[j]) for t in range(n)][-1]


@shrdlu_program(arch="hybrid", n=8, val=True, out="real", readout="all")
def _py_running_max(xs):
    n = len(xs)
    return [max(xs[j] for j in range(t + 1)) for t in range(n)]


@shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="last")
def _py_mode(tokens):
    return mode(tokens, 4, bidirectional=False)[-1]


@shrdlu_program(arch="hybrid", n=8, vocab=6, out=6, readout="all")
def _py_s3_compose(tokens):
    state = 0
    outputs = []
    for tok in tokens:
        state = s3_mul(state, tok)
        outputs.append(state)
    return outputs


@shrdlu_program(arch="btga", n=6, vocab=4, out=7, readout="all", bidirectional=True, ape=True)
def _py_hist(tokens):
    return count_of(tokens, bidirectional=True)


@shrdlu_program(arch="btga", n=6, val=True, out=6, readout="last", bidirectional=True, ape=True)
def _py_argoutlier(xs):
    n = len(xs)
    mu = [sum(xs[j] for j in range(n)) / n for t in range(n)]
    dev = [abs(xs[t] - mu[t]) for t in range(n)]
    return [max(range(n), key=lambda j: dev[j]) for t in range(n)][-1]


@shrdlu_program(arch="btga", n=8, val=True, out=8, readout="last", bidirectional=True, ape=True)
def _py_2nd_argmax(xs):
    return kth_largest(2, xs)[-1]


@shrdlu_program(arch="btga", n=8, val=True, out=8, readout="all", bidirectional=True, ape=True)
def _py_window_argmax(xs):
    n = len(xs)
    return [max(range(max(0, t - 2), t + 1), key=lambda j: xs[j]) for t in range(n)]


@shrdlu_program(arch="btga", n=6, vocab=6, out=6, readout="all", bidirectional=True, ape=True)
def _py_reverse(tokens):
    n = len(tokens)
    return [tokens[n - 1 - t] for t in range(n)]


@shrdlu_program(arch="btga", n=8, vocab=8, out=8, readout="all", bidirectional=True, ape=True)
def _py_hop8(tokens):
    n = len(tokens)
    pos = list(range(n))
    return ptr_hop(8, pos, tokens)


@shrdlu_program(arch="btga", n=6, vocab=6, out=6, readout="all", bidirectional=True, ape=True)
def _py_sort(tokens):
    n = len(tokens)
    c = cdf(tokens, 6, bidirectional=True)
    return [bin_of(t, [v * n for v in c[t]]) for t in range(n)]


@shrdlu_program(arch="btga", n=2, vocab=17, out=17, readout="last", bidirectional=True, ape=True)
def _py_modadd(tokens):
    n = len(tokens)
    return [(tokens[0] + tokens[t]) % 17 for t in range(n)][-1]


@shrdlu_program(arch="bgdn", n=6, vocab=6, out=7, readout="last")
def _py_count_distinct(tokens):
    seen = {}
    cnt = 0
    for tok in tokens:
        if not seen.get(tok, False):
            cnt += 1
        seen[tok] = True
    return cnt


_FORWARD_TASKS = [
    ("prefix_parity", 8, 2, _py_prefix_parity, None),
    ("flip_flop", 8, 8, _py_flip_flop, 2),
    ("since_zero", 8, 4, _py_since_zero, None),
    ("dyck", 8, 2, _py_dyck, None),
    ("kv_overwrite", 13, 8, _py_kv_overwrite, None),
    ("induction", 6, 4, _py_induction, 4),
    ("kv_overflow", 21, 20, _py_kv_overflow, None),
    ("argmax", 8, None, _py_argmax, None),
    ("running_max", 8, None, _py_running_max, None),
    ("mode", 6, 4, _py_mode, None),
    ("s3_compose", 8, 6, _py_s3_compose, None),
    ("hist", 6, 4, _py_hist, None),
    ("argoutlier", 6, None, _py_argoutlier, None),
    ("2nd_argmax", 8, None, _py_2nd_argmax, None),
    ("window_argmax", 8, None, _py_window_argmax, None),
    ("reverse", 6, 6, _py_reverse, None),
    ("hop8", 8, 8, _py_hop8, None),
    ("sort", 6, 6, _py_sort, None),
    ("modadd", 2, 17, _py_modadd, None),
    ("count_distinct", 6, 6, _py_count_distinct, None),
]


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "py_fn", "none_cls"),
    _FORWARD_TASKS,
    ids=[t[0] for t in _FORWARD_TASKS],
)
def test_forward_transpile_20_tasks_exact(task, seq_len, vocab, py_fn, none_cls):
    prog = transpile.transpile(py_fn)
    _assert_pure_v4(prog)
    text = transpile_to_text(py_fn)
    assert shrdlu.check_program(shrdlu.parse_program(text)) == []

    x, y = sample_batch(task, seq_len, 48, generator=step_generator(41, 0), input_range=vocab)

    # 1. Direct Python execution agrees with ground truth
    for b in range(8):
        raw = py_fn(x[b].tolist())
        if prog.out_kind == "real":
            if prog.readout == "last":
                assert abs(float(raw) - float(y[b].item())) < 1e-5
            else:
                assert torch.allclose(torch.tensor(raw, dtype=torch.float64), y[b].to(torch.float64), atol=1e-5)
        elif prog.readout == "last":
            got = none_cls if (raw is None and none_cls is not None) else int(raw)
            assert got == int(y[b].item()), f"{task} Python mismatch at b={b}"
        else:
            got_list = [none_cls if (v is None and none_cls is not None) else int(v) for v in raw]
            assert got_list == y[b].tolist(), f"{task} Python mismatch at b={b}"

    # 2. Transpiled shrdlu v4 `eval_program` agrees with ground truth
    ev = shrdlu.eval_program(prog, x)
    if prog.out_kind == "real":
        assert torch.allclose(ev.preds, y.to(ev.preds.dtype), atol=1e-5), f"{task} shrdlu eval mismatch"
    else:
        assert torch.equal(ev.preds, y.to(torch.long)), f"{task} shrdlu eval mismatch"


def test_forward_transpile_lm_score_algebra_and_v4_constructs():
    """Verify LM score dicts, match/case, between?, div/%, d4_mul, mod+, scan-dict add/flip, paired?, soft ops."""
    # 1. LM score-algebra Python function (lowers to pure v4 vec algebra, ZERO `combine` / `scale-temp`)
    src_lm = """
    SRC = frozenset({0, 1})
    TGTS = (2, 3)

    @shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
    def lm_score(tokens):
        mem = {}
        prev_tok = None
        outputs = []
        for tok in tokens:
            pred = mem.get(tok, None)
            if prev_tok is not None:
                mem[prev_tok] = tok
            logits = {}
            if pred is not None:
                logits[pred] = logits.get(pred, 0.0) + 2.0
            if tok in SRC:
                for tgt in TGTS:
                    logits[tgt] = logits.get(tgt, 0.0) + 1.5
            if tok == 3:
                logits[0] = logits.get(0, 0.0) - 1.0
            logits = {k: v * (0.5 if tok == 2 else 1.0) for k, v in logits.items()}
            outputs.append(logits)
            prev_tok = tok
        return outputs
    """
    prog_lm = transpile.transpile(src_lm)
    _assert_pure_v4(prog_lm)
    x = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(53))
    ev = shrdlu.eval_program(prog_lm, x)
    assert ev.logits is not None and ev.logits.shape == (16, 6, 4)
    # Verify exact float values against executing the Python source directly
    fn_lm = detranspile.exec_detranspiled(
        "def shrdlu_program(**_): return lambda f: f\n" + textwrap.dedent(src_lm), func_name="lm_score"
    )
    for b in range(8):
        py_rows = fn_lm(x[b].tolist())
        for t in range(6):
            for c in range(4):
                assert abs(float(ev.logits[b, t, c].item()) - py_rows[t].get(c, 0.0)) < 1e-6

    # 2. match/case, between?, div/%, d4_mul, mod+, scan-dict 'add & 'flip, paired?, soft ops
    src_misc = """
    @shrdlu_program(arch="hybrid", n=6, vocab=8, out=8, readout="all")
    def misc_fn(tokens):
        g = 0
        m = 0
        counts = {}
        outputs = []
        for t, tok in enumerate(tokens):
            g = d4_mul(g, tok)
            m = (m + tok) % 5
            counts[tok] = counts.get(tok, 0) + 1
            if 1 <= tok <= 3:
                v = tok // 2
            else:
                match tok:
                    case 0:
                        v = g
                    case 4 | 5:
                        v = m
                    case _:
                        v = counts.get(tok, 0) % 8
            outputs.append(v)
        return outputs
    """
    prog_misc = transpile.transpile(src_misc)
    _assert_pure_v4(prog_misc)
    fmt_misc = shrdlu.format_program(prog_misc)
    assert "d4-mul" in fmt_misc
    assert "mod+" in fmt_misc
    assert "'add" in fmt_misc
    assert "between?" in fmt_misc
    assert "case" in fmt_misc
    assert "div" in fmt_misc

    xm = torch.randint(0, 8, (16, 6), generator=torch.Generator().manual_seed(61))
    ev_m = shrdlu.eval_program(prog_misc, xm)
    for b in range(16):
        g, m, counts, expected = 0, 0, {}, []
        for tok in xm[b].tolist():
            g = d4_mul(g, tok)
            m = (m + tok) % 5
            counts[tok] = counts.get(tok, 0) + 1
            if 1 <= tok <= 3:
                v = tok // 2
            elif tok == 0:
                v = g
            elif tok in (4, 5):
                v = m
            else:
                v = counts.get(tok, 0) % 8
            expected.append(v)
        assert ev_m.preds[b].tolist() == expected

    # 3. scan-dict 'flip + composite tuple keys + paired? + soft_if/soft_eq/soft_lt
    src_flip = """
    @shrdlu_program(arch="bgdn", n=6, vocab=4, out="real", readout="all")
    def flip_fn(tokens):
        d = {}
        outputs = []
        for t, tok in enumerate(tokens):
            prev_t = tokens[t - 1] if t >= 1 else None
            if prev_t is not None:
                d[(prev_t, tok)] = 2.0 * 0.5 - d.get((prev_t, tok), 0.0)
            v = d.get((prev_t, tok), 0.0) if prev_t is not None else 0.0
            outputs.append(v)
        return outputs
    """
    prog_flip = transpile.transpile(src_flip)
    _assert_pure_v4(prog_flip)
    assert "'flip" in shrdlu.format_program(prog_flip)
    xf = torch.tensor([[1, 2, 1, 2, 1, 2]])
    ev_f = shrdlu.eval_program(prog_flip, xf)
    assert torch.allclose(ev_f.preds[0], torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float64))

    # 4. paired? and soft_eq / soft_lt / soft_if
    @shrdlu_program(arch="btga", n=5, val=True, out="real", readout="all", bidirectional=True, ape=True)
    def py_soft(xs):
        n = len(xs)
        return [soft_if(soft_lt(xs[t], 0.0, 0.5), soft_eq(xs[t], 1.0, 0.5), xs[t]) for t in range(n)]

    p_soft = transpile.transpile(py_soft)
    _assert_pure_v4(p_soft)
    xs = torch.randn(8, 5, generator=torch.Generator().manual_seed(67))
    ev_s = shrdlu.eval_program(p_soft, xs)
    for b in range(8):
        assert torch.allclose(ev_s.preds[b], torch.tensor(py_soft(xs[b].tolist()), dtype=torch.float64), atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Full round-trip: shrdlu v4 -> Python -> shrdlu v4 -> shrdlu.eval_program
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("task", "seq_len", "vocab", "src"), _TASK_SUITE, ids=[t[0] for t in _TASK_SUITE])
def test_full_roundtrip_shrdlu_python_shrdlu(task, seq_len, vocab, src):
    p_orig = shrdlu.parse_program(src)
    py_code = detranspile.detranspile(p_orig)
    p_rt = transpile.transpile(py_code)
    _assert_pure_v4(p_rt)

    x, _ = sample_batch(task, seq_len, 32, generator=step_generator(79, 0), input_range=vocab)
    r_orig = shrdlu.eval_program(p_orig, x).preds
    r_rt = shrdlu.eval_program(p_rt, x).preds
    if p_orig.out_kind == "real":
        assert torch.allclose(r_orig, r_rt, atol=1e-5), f"{task} round-trip float mismatch"
    else:
        assert torch.equal(r_orig, r_rt), f"{task} round-trip mismatch"


def test_full_roundtrip_lm_circuit_fragment():
    """Round-trip the complete LM circuit fragment (tokenizer, scan-dict~, lookup-last, ema, ngram?, vote, hole)."""
    words = [".", " of", " the", " same", " first", " for", " course", "course", " a", " ", "cat", "sat"]
    t2i = {w: i for i, w in enumerate(words)}
    src_lm = """(hybrid (n 16) (tokenizer "mock/demo") (readout all)
      (define prev-tok (prev in))
      (define sent-end (= in "."))
      (define sent-ctx (latch (= prev-tok ".") in))
      (define past-mem (scan-dict~ (if sent-end 0.5 0.99) (prev in 2) (one-hot (prev in 1))))
      (define draft
        (-> (ref past-mem in)
            (+ (one-hot (lookup-last (prev in 2) (prev in 1) in 'none)))
            (- (ema 0.7 (one-hot in)))
            (+ (vote (ngram? (vec " of" " the") in) (vec " same" " first") 0.3))
            (+ (vote (in? in (vec " of" " for")) (vec " course" "course") 0.2))
            (+ (? (from in prev-tok sent-ctx) (type (vec out))))))
      (define top (argmax draft))
      (* (+ draft (vote (= top " the") (vec " a") -0.4))
         (if (= in " ") 0.55 1)))"""
    p_orig = shrdlu.parse_program(src_lm)
    py_code = detranspile.detranspile(p_orig, vocab_size=len(words))
    p_rt = transpile.transpile(py_code, vocab_size=len(words))
    _assert_pure_v4(p_rt, vocab_size=len(words))

    seq = torch.tensor([[t2i[w] for w in ["cat", ".", " of", " the", " ", " for", "cat", "sat"]]], dtype=torch.long)
    ev1 = shrdlu.eval_program(p_orig, seq, encode_token=lambda s: t2i[s], vocab_size=len(words))
    ev2 = shrdlu.eval_program(p_rt, seq, encode_token=lambda s: t2i[s], vocab_size=len(words))
    assert ev1.logits is not None and ev2.logits is not None
    assert torch.allclose(ev1.logits, ev2.logits, atol=1e-6)
    assert torch.equal(ev1.preds, ev2.preds)


# ---------------------------------------------------------------------------
# 5. Strict TranspileError rejections (exact `.lineno` & `.reason`)
# ---------------------------------------------------------------------------

_REJECTION_CASES = [
    (
        "while_loop",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            i = 0
            while i < len(tokens):
                i += 1
            return i
        """,
        5,
        "while",
    ),
    (
        "recursion",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            return bad(tokens)
        """,
        4,
        "recursive",
    ),
    (
        "nested_dict_literal",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            mem = {}
            out = []
            for tok in tokens:
                mem[tok] = {}
                out.append(tok)
            return out
        """,
        7,
        "nested dict",
    ),
    (
        "nested_dict_subscript",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            mem = {}
            out = []
            for tok in tokens:
                mem[tok][0] = tok
                out.append(tok)
            return out
        """,
        7,
        "nested dict",
    ),
    (
        "dynamic_list_pop",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            stack = []
            for tok in tokens:
                stack.pop()
            return stack
        """,
        6,
        "pop",
    ),
    (
        "dynamic_list_clear",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            out = []
            for tok in tokens:
                out.clear()
            return out
        """,
        6,
        "clear",
    ),
    (
        "dynamic_list_extend",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            out = []
            for tok in tokens:
                out.extend([tok, tok])
            return out
        """,
        6,
        "extend",
    ),
    (
        "conditional_list_append",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            out = []
            for tok in tokens:
                if tok == 1:
                    out.append(tok)
            return out
        """,
        7,
        "append",
    ),
    (
        "double_list_append",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            out = []
            for tok in tokens:
                out.append(tok)
                out.append(tok)
            return out
        """,
        7,
        "append",
    ),
    (
        "unsupported_try",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            try:
                return tokens
            except Exception:
                return tokens
        """,
        4,
        "try",
    ),
    (
        "dynamic_mod_divisor",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            return [tokens[t] % (tokens[t] + 1) for t in range(len(tokens))]
        """,
        4,
        "%",
    ),
    (
        "legacy_causal_flag",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4, causal=True)
        def bad(tokens):
            return tokens
        """,
        3,
        "causal",
    ),
    (
        "bidir_on_hybrid",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4, bidirectional=True)
        def bad(tokens):
            return tokens
        """,
        3,
        "bidirectional",
    ),
]


@pytest.mark.parametrize(("name", "src", "expected_lineno", "substr"), _REJECTION_CASES, ids=[c[0] for c in _REJECTION_CASES])
def test_transpile_rejections(name, src, expected_lineno, substr):
    with pytest.raises(TranspileError) as exc_info:
        transpile.transpile(src)
    err = exc_info.value
    assert err.lineno == expected_lineno, f"{name}: expected lineno {expected_lineno}, got {err.lineno} ({err})"
    assert substr in err.reason.lower(), f"{name}: expected {substr!r} in {err.reason!r}"


# ---------------------------------------------------------------------------
# 6. CLI smoke test (`detranspile` & `transpile`)
# ---------------------------------------------------------------------------

def test_cli_detranspile_and_transpile(tmp_path):
    """CLI `detranspile` and `transpile` round-trip smoke test."""
    from tga_algzoo.cli import main as cli_main

    sh_in = tmp_path / "parity.shrdlu"
    py_out = tmp_path / "parity.py"
    sh_out = tmp_path / "parity_rt.shrdlu"
    sh_in.write_text("(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))\n")

    cli_main(["detranspile", str(sh_in), "-o", str(py_out)])
    assert py_out.exists()
    cli_main(["transpile", str(py_out), "-o", str(sh_out)])
    assert sh_out.exists()

    p_rt = shrdlu.parse_program(sh_out.read_text())
    _assert_pure_v4(p_rt)
    x, y = sample_batch("prefix_parity", 8, 16, generator=step_generator(91, 0), input_range=2)
    assert torch.equal(shrdlu.eval_program(p_rt, x).preds, y)


def test_detranspile_sparse_dict_vadd_vsub_vdiv_regression():
    """`_vadd`/`_vsub`/`_vdiv` preserve scalar-left + dict-right and dict-left + dict-right semantics."""
    ns: dict = {}
    for name in ("_sdiv", "_vadd", "_vsub", "_vdiv"):
        exec(detranspile._HELPER_DEFS[name], ns)
    _vadd, _vsub, _vdiv = ns["_vadd"], ns["_vsub"], ns["_vdiv"]

    # _vadd: scalar + dict, dict + scalar, dict + dict
    assert _vadd(2.0, {"a": 1.0, "b": 3.0}) == {"a": 3.0, "b": 5.0}
    assert _vadd({"a": 1.0, "b": 3.0}, 2.0) == {"a": 3.0, "b": 5.0}
    assert _vadd({"a": 1.0}, {"a": 2.0, "b": 4.0}) == {"a": 3.0, "b": 4.0}

    # _vsub: scalar - dict, dict - scalar, dict - dict
    assert _vsub(10.0, {"a": 1.0, "b": 3.0}) == {"a": 9.0, "b": 7.0}
    assert _vsub({"a": 1.0, "b": 3.0}, 2.0) == {"a": -1.0, "b": 1.0}
    assert _vsub({"a": 5.0}, {"a": 2.0, "b": 4.0}) == {"a": 3.0, "b": -4.0}

    # _vdiv: scalar / dict, dict / scalar, dict / dict
    assert _vdiv(12.0, {"a": 2.0, "b": 4.0}) == {"a": 6.0, "b": 3.0}
    assert _vdiv({"a": 6.0, "b": 8.0}, 2.0) == {"a": 3.0, "b": 4.0}
    assert _vdiv({"a": 6.0, "c": 1.0}, {"a": 2.0, "b": 5.0}) == {"a": 3.0}

    # End-to-end tokenizer-backed sparse-out program using scalar-left `+`, `-`, `/` on sparse score dicts
    src_sp = """(hybrid (n 4) (tokenizer "gpt2") (readout all)
      (define v (vote (= in "a") (vec "b") 2.0))
      (define s1 (+ 1.0 v))
      (define s2 (- 10.0 s1))
      (/ 14.0 s2))"""
    p_sp = shrdlu.parse_program(src_sp)
    py_code = detranspile.detranspile(p_sp, func_name="sparse_ops")
    fn = detranspile.exec_detranspiled(py_code, func_name="sparse_ops")
    out = fn(["a", "x"])
    # At t=0 ("a"): v={"b": 2.0} -> s1={"b": 3.0} -> s2={"b": 7.0} -> 14.0/7.0 = 2.0
    assert abs(out[0]["b"] - 2.0) < 1e-9
    assert out[1] == {}


def test_detranspile_none_propagation_vadd_vsub_vmul_vdiv_regression():
    """`_vadd`/`_vsub`/`_vmul`/`_vdiv`/`_vneg` guard `None` elements and scalars in all `list` and `dict` branches."""
    ns: dict = {}
    for name in ("_sdiv", "_vadd", "_vsub", "_vmul", "_vdiv", "_vneg"):
        exec(detranspile._HELPER_DEFS[name], ns)
    _vadd, _vsub, _vmul, _vdiv, _vneg = ns["_vadd"], ns["_vsub"], ns["_vmul"], ns["_vdiv"], ns["_vneg"]

    # List branches with None elements and None scalars
    assert _vdiv([None, 6.0], [2.0, None]) == [None, None]
    assert _vdiv([None, 6.0], 2.0) == [None, 3.0]
    assert _vdiv([4.0, 6.0], None) == [None, None]
    assert _vdiv(12.0, [None, 3.0]) == [None, 4.0]
    assert _vdiv(None, [2.0, 3.0]) == [None, None]
    assert _vdiv(None, 2.0) is None
    assert _vdiv(2.0, None) is None

    # Sparse dict branches with None values and None scalars
    for fn in (_vadd, _vsub, _vmul, _vdiv):
        assert fn({"a": None, "b": 4.0}, 2.0)["a"] is None
        assert fn({"a": 2.0}, None) == {"a": None}
        assert fn(2.0, {"a": None, "b": 4.0})["a"] is None
        assert fn(None, {"a": 2.0}) == {"a": None}
        assert fn({"a": None, "b": 4.0}, {"a": 2.0, "b": None}) == {"a": None, "b": None}
    assert _vneg({"a": None, "b": 3.0}) == {"a": None, "b": -3.0}

    # End-to-end detranspiled program dividing vec containing `'none` and dividing by `'none` scalar
    src = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define p (prev in))
      (define v1 (/ (vec p 4) 2))
      (define v2 (/ (vec 4 8) (if (none? p) 2 p)))
      (define v3 (/ 4 (vec (if (none? p) 2 p) 2)))
      (+ (ref v1 1) (+ (ref v2 0) (ref v3 1))))"""
    p = shrdlu.parse_program(src)
    assert shrdlu.check_program(p) == []
    x = torch.tensor([[1, 2, 1, 2]], dtype=torch.long)
    rep = detranspile.verify_detranspiled(p, x, atol=1e-6)
    assert rep["exact"], f"None div mismatch: {rep['agree']} err={rep['max_abs_err']}\n{rep['code']}"


def test_detranspile_safe_sdiv_and_recursive_dict_ops_regression():
    """`_sdiv` matches IEEE-754 masked zero division and `_vadd`/`_vsub`/`_vmul`/`_vdiv`/`_vneg` recurse on nested dict values."""
    import math

    ns: dict = {}
    for name in ("_sdiv", "_vadd", "_vsub", "_vmul", "_vdiv", "_vneg"):
        exec(detranspile._HELPER_DEFS[name], ns)
    _sdiv, _vadd, _vsub, _vmul, _vdiv, _vneg = (
        ns["_sdiv"], ns["_vadd"], ns["_vsub"], ns["_vmul"], ns["_vdiv"], ns["_vneg"],
    )

    # 1. `_sdiv` IEEE-754 edge cases
    assert _sdiv(1.0, 0.0) == float("inf")
    assert _sdiv(-1.0, 0.0) == float("-inf")
    assert math.isnan(_sdiv(0.0, 0.0))
    assert math.isnan(_sdiv(float("nan"), 0.0))
    assert _sdiv(None, 0.0) is None
    assert _sdiv(1.0, None) is None
    assert _sdiv(6.0, 2.0) == 3.0

    # 2. End-to-end masked-out zero denominator matches `shrdlu.eval_program` without ZeroDivisionError
    src_masked_div = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define z (/ 1.0 (real in)))
      (if (= in 0) 0.0 z))"""
    p_md = shrdlu.parse_program(src_masked_div)
    assert shrdlu.check_program(p_md) == []
    x_md = torch.tensor([[0, 1, 2, 0], [2, 0, 3, 1]], dtype=torch.long)
    rep_md = detranspile.verify_detranspiled(p_md, x_md, atol=1e-6)
    assert rep_md["exact"], f"Masked zero div mismatch: {rep_md['agree']} err={rep_md['max_abs_err']}\n{rep_md['code']}"

    # 3. Vector division with masked-out zero denominator
    src_vdiv_zero = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define v (/ (vec 1.0 2.0) (real in)))
      (if (= in 0) 0.0 (ref v 1)))"""
    p_vd = shrdlu.parse_program(src_vdiv_zero)
    assert shrdlu.check_program(p_vd) == []
    rep_vd = detranspile.verify_detranspiled(p_vd, x_md, atol=1e-6)
    assert rep_vd["exact"], f"Masked vec zero div mismatch: {rep_vd['agree']} err={rep_vd['max_abs_err']}\n{rep_vd['code']}"

    # 4. Recursive dict-of-list operations in `_vadd`, `_vsub`, `_vmul`, `_vdiv`, `_vneg`
    d1 = {"a": [1.0, 2.0], "c": [3.0, None]}
    d2 = {"a": [4.0, 5.0], "b": [6.0, -7.0]}
    assert _vadd(d1, d2) == {"a": [5.0, 7.0], "c": [3.0, None], "b": [6.0, -7.0]}
    assert _vadd(d1, 10.0) == {"a": [11.0, 12.0], "c": [13.0, None]}
    assert _vadd(10.0, d2) == {"a": [14.0, 15.0], "b": [16.0, 3.0]}
    assert _vsub(d1, d2) == {"a": [-3.0, -3.0], "c": [3.0, None], "b": [-6.0, 7.0]}
    assert _vsub(d1, 1.0) == {"a": [0.0, 1.0], "c": [2.0, None]}
    assert _vsub(10.0, d2) == {"a": [6.0, 5.0], "b": [4.0, 17.0]}
    assert _vmul(d1, d2) == {"a": [4.0, 10.0]}
    assert _vmul(d1, 2.0) == {"a": [2.0, 4.0], "c": [6.0, None]}
    assert _vmul(2.0, d2) == {"a": [8.0, 10.0], "b": [12.0, -14.0]}
    assert _vdiv({"a": [8.0, 10.0]}, {"a": [2.0, 5.0], "b": [1.0, 1.0]}) == {"a": [4.0, 2.0]}
    assert _vdiv({"a": [8.0, 1.0]}, {"a": [2.0, 0.0]}) == {"a": [4.0, float("inf")]}
    assert _vdiv(12.0, {"a": [3.0, 4.0]}) == {"a": [4.0, 3.0]}
    assert _vdiv({"a": [6.0, None]}, 2.0) == {"a": [3.0, None]}
    assert _vneg(d1) == {"a": [-1.0, -2.0], "c": [-3.0, None]}


def test_transpile_detranspile_sdiv_roundtrip_regression():
    """`transpile(detranspile(prog))` recognizes `_sdiv` for dynamic and zero scalar division."""
    cases = [
        # Dynamic scalar denominator (may be zero, masked out)
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define z (/ 1.0 (real in)))
          (if (= in 0) 0.0 z))""",
        # Literal zero denominator masked out
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define z (/ (real in) 0.0))
          (if (= in 0) 0.0 (if (< in 4) (real in) z)))""",
    ]
    x = torch.tensor([[0, 1, 2, 0], [2, 0, 3, 1]], dtype=torch.long)
    for src in cases:
        orig = shrdlu.parse_program(src)
        assert shrdlu.check_program(orig) == []
        py_code = detranspile.detranspile(orig)
        assert "_sdiv(" in py_code
        rt = transpile.transpile(py_code)
        _assert_pure_v4(rt)
        assert shrdlu.check_program(rt) == []
        ev_orig = shrdlu.eval_program(orig, x)
        ev_rt = shrdlu.eval_program(rt, x)
        assert torch.allclose(ev_orig.preds, ev_rt.preds, atol=1e-6)


def test_transpile_streaming_loop_vec_of_roundtrip_regression():
    """Round-5 regression: `vec-of`, `one-hot`, and `scan-dict` refs inside streaming loops round-trip cleanly."""
    cases = [
        # `_sdiv` inside `vec-of` referencing `in` (`tok`) in streaming loop
        """(hybrid (n 6) (in 4) (out 4) (readout all)
          (vec-of (c 4) (if (= in 0) 0.0 (/ (real c) (real in)))))""",
        # `_vdiv` on `one-hot` with dynamic divisor in streaming loop
        """(hybrid (n 6) (in 4) (out 4) (readout all)
          (if (= in 0) (vec 0.0 0.0 0.0 0.0) (/ (one-hot in 4) in)))""",
        # `vec-of` reading a `scan-dict` inside streaming loop
        """(hybrid (n 6) (in 4) (out 4) (readout all)
          (define d (scan-dict 1 in 1.0))
          (vec-of (c 4) (ref d c 0.0)))""",
    ]
    x = torch.tensor([[0, 1, 2, 3, 1, 0], [2, 1, 0, 3, 2, 1]], dtype=torch.long)
    for src in cases:
        orig = shrdlu.parse_program(src)
        assert shrdlu.check_program(orig) == []
        py_code = detranspile.detranspile(orig)
        rt = transpile.transpile(py_code)
        _assert_pure_v4(rt)
        assert shrdlu.check_program(rt) == []
        ev_orig = shrdlu.eval_program(orig, x)
        ev_rt = shrdlu.eval_program(rt, x)
        assert torch.allclose(ev_orig.value.data, ev_rt.value.data, atol=1e-6)

    # Nested cross-dict read inside `vec-of`: `d1.get(d2.get(c, 0), 0.0)`
    src_nested_dict = """
    @shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
    def nested_dict_fn(tokens):
        d1 = {}
        d2 = {}
        outputs = []
        for t, tok in enumerate(tokens):
            d1[tok] = float(t + 10)
            d2[tok] = (tok + 1) % 4
            v = [d1.get(d2.get(c, 0), 0.0) for c in range(4)]
            outputs.append(v)
        return outputs
    """
    p_nd = transpile.transpile(src_nested_dict)
    _assert_pure_v4(p_nd)
    assert shrdlu.check_program(p_nd) == []
    ev_nd = shrdlu.eval_program(p_nd, x)
    # Round-trip through detranspile -> transpile as well
    p_nd_rt = transpile.transpile(detranspile.detranspile(p_nd))
    assert shrdlu.check_program(p_nd_rt) == []
    assert torch.allclose(ev_nd.value.data, shrdlu.eval_program(p_nd_rt, x).value.data, atol=1e-6)

    # Comprehension binder shadowing a score-dict variable `c` in `sc_c`
    src_shadow_sc = """
    @shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
    def shadow_sc_fn(tokens):
        outputs = []
        for t, tok in enumerate(tokens):
            c = {}
            c[tok] = c.get(tok, 0.0) + 1.0
            v = [float(c) for c in range(4)]
            outputs.append(v)
        return outputs
    """
    p_sc = transpile.transpile(src_shadow_sc)
    _assert_pure_v4(p_sc)
    assert shrdlu.check_program(p_sc) == []
    ev_sc = shrdlu.eval_program(p_sc, x)
    assert ev_sc.value.data[0, 0].tolist() == [0.0, 1.0, 2.0, 3.0]

    # Round-7: positional list-comp, generator, and lambda shadowing outer `t`
    x4 = torch.tensor([[0, 1, 2, 1]], dtype=torch.long)
    src_pos_lc = """
    @shrdlu_program(arch="btga", n=4, vocab=4, out=4, readout="all", bidirectional=True, ape=True)
    def pos_lc_shadow(tokens):
        n = len(tokens)
        return [[float(tokens[t]) for t in range(4)] for t in range(n)]
    """
    p_plc = transpile.transpile(src_pos_lc)
    assert shrdlu.check_program(p_plc) == []
    assert shrdlu.eval_program(p_plc, x4).value.data[0].tolist() == [[0.0, 1.0, 2.0, 1.0]] * 4

    src_pos_sum = """
    @shrdlu_program(arch="btga", n=4, vocab=4, out="real", readout="all", bidirectional=True, ape=True)
    def pos_sum_shadow(tokens):
        n = len(tokens)
        return [float(sum(tokens[t] for t in range(n))) for t in range(n)]
    """
    p_ps = transpile.transpile(src_pos_sum)
    assert shrdlu.check_program(p_ps) == []
    assert shrdlu.eval_program(p_ps, x4).value.data[0].tolist() == [4.0, 4.0, 4.0, 4.0]

    src_pos_lam = """
    @shrdlu_program(arch="btga", n=4, vocab=4, out=4, readout="all", bidirectional=True, ape=True)
    def pos_lam_shadow(tokens):
        n = len(tokens)
        return [max(range(4), key=lambda t: tokens[t]) for t in range(n)]
    """
    p_pl = transpile.transpile(src_pos_lam)
    assert shrdlu.check_program(p_pl) == []
    assert shrdlu.eval_program(p_pl, x4).preds[0].tolist() == [2, 2, 2, 2]





