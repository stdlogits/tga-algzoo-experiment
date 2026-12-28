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

    # _vdiv: scalar / dict, dict / scalar, dict / dict (missing key in b divides by 0.0 -> inf)
    assert _vdiv(12.0, {"a": 2.0, "b": 4.0}) == {"a": 6.0, "b": 3.0}
    assert _vdiv({"a": 6.0, "b": 8.0}, 2.0) == {"a": 3.0, "b": 4.0}
    assert _vdiv({"a": 6.0, "c": 1.0}, {"a": 2.0, "b": 5.0}) == {"a": 3.0, "c": float("inf")}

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


def test_detranspile_let_hoisted_stream_and_gather_scoping() -> None:
    """Round-2 regression: hoisted `let`/`let*` streams inside `attend`, inline `gather` walrus in
    non-unrolled comprehensions (`n=65`), and non-stream array expressions inside `gather`."""
    from tga_algzoo.decompile.ledger import composite as dc

    # 1. Bidirectional `let` / `let*` binding hoisted `(rank (- x))` inside `attend` and indexing `(at j _rk)` + bare `_rk`
    x_bidir = torch.tensor(
        [
            [1.0, 5.0, 3.0, 2.0, 4.0],
            [5.0, 5.0, 3.0, 1.0, 2.0],
            [5.0, 5.0, 5.0, 5.0, 5.0],
            [-2.5, 0.0, 4.2, -1.1, 3.3],
        ],
        dtype=torch.float32,
    )
    src_let_rk = """
    (btga (n 5) val (out real) (readout last) bidirectional
      (attend (j)
        (let ((_rk (rank (- x))))
          (if (<= (at j _rk) 2) (- (at j x)) -inf))
        (at j x)))
    """
    p_let_rk = shrdlu.parse_program(src_let_rk)
    assert shrdlu.check_program(p_let_rk) == []
    ver_let = detranspile.verify_detranspiled(p_let_rk, x_bidir, simplify=False)
    assert ver_let["exact"], f"let hoisted stream mismatch: {ver_let}\n{ver_let['code']}"

    # `let*` using both `(at j _rk)` and bare `_rk` (and shadowing an outer scalar local `v`)
    src_lets_rk = """
    (btga (n 5) val (out real) (readout all) bidirectional
      (attend (j)
        (let ((v 99))
          (let* ((v (rank (- x)))
                 (diff (- (at j v) v)))
            (if (= diff 0) 1.0 -inf)))
        (at j x)))
    """
    p_lets_rk = shrdlu.parse_program(src_lets_rk)
    assert shrdlu.check_program(p_lets_rk) == []
    ver_lets = detranspile.verify_detranspiled(p_lets_rk, x_bidir, simplify=False)
    assert ver_lets["exact"], f"let* hoisted stream mismatch: {ver_lets}\n{ver_lets['code']}"

    # Simplified bidirectional `_kth_largest_score_expr` (no single-use `let`) round-trips through detranspile
    for k_rank in (2, 3):
        sc_k = dc._kth_largest_score_expr("x", k_rank, bidirectional=True)
        assert not (isinstance(sc_k, list) and sc_k[:1] == ["let"])
        p_k = shrdlu.Program(
            arch="btga", n=5, vocab=None, out=None, readout="last",
            bidirectional=True, body=[["attend", ["j"], sc_k, ["at", "j", "x"]]], out_kind="real",
        )
        ver_k = detranspile.verify_detranspiled(p_k, x_bidir, simplify=False)
        assert ver_k["exact"], f"bidir k={k_rank} mismatch: {ver_k}\n{ver_k['code']}"

    # 2. Non-unrolled `vec-of` (`n=65`) containing `(gather x (+ p 1))` must use inline walrus (zero `NameError`)
    x_65 = torch.randn(4, 65, generator=torch.Generator().manual_seed(6501))
    src_g65 = """
    (hybrid (n 65) val (out real) (readout last)
      (ref (vec-of (p n) (gather x (+ p 1))) 10))
    """
    p_g65 = shrdlu.parse_program(src_g65)
    assert shrdlu.check_program(p_g65) == []
    ver_g65 = detranspile.verify_detranspiled(p_g65, x_65, simplify=False)
    assert ver_g65["exact"], f"n=65 gather comprehension failed: {ver_g65}\n{ver_g65['code']}"

    # Same inside `attend` at `n=65`
    src_g65_attn = """
    (btga (n 65) val (out real) (readout last) bidirectional ape
      (attend (j) 0.0
        (ref (vec-of (p n) (gather x (+ p 1))) (at j (cur-pos)))))
    """
    p_g65_attn = shrdlu.parse_program(src_g65_attn)
    assert shrdlu.check_program(p_g65_attn) == []
    ver_g65_a = detranspile.verify_detranspiled(p_g65_attn, x_65[:2], simplify=False)
    assert ver_g65_a["exact"], f"n=65 attend gather comprehension failed: {ver_g65_a}\n{ver_g65_a['code']}"

    # 3. Non-stream array expression inside `gather`: `(gather (+ x 1.0) (at j (cur-pos)))` and inside `vec-of`
    x_small = torch.randn(6, 5, generator=torch.Generator().manual_seed(6502))
    for hdr in (
        "(btga (n 5) val (out real) (readout last) bidirectional ape {body})",
        "(hybrid (n 5) val (out real) (readout last) {body})",
    ):
        p_ga = shrdlu.parse_program(hdr.format(body="(attend (j) (at j x) (gather (+ x 1.0) (at j (cur-pos))))"))
        assert shrdlu.check_program(p_ga) == []
        fn_ga = detranspile.exec_detranspiled(detranspile.detranspile(p_ga, simplify=False))
        got_ga = torch.tensor([fn_ga(row.tolist()) for row in x_small], dtype=torch.float32)
        assert torch.allclose(got_ga, x_small.max(dim=1).values + 1.0, atol=1e-5)

        p_ga0 = shrdlu.parse_program(hdr.format(body="(attend (j) 0.0 (gather (+ x 1.0) (at j (cur-pos))))"))
        assert shrdlu.check_program(p_ga0) == []
        ver_ga0 = detranspile.verify_detranspiled(p_ga0, x_small, simplify=False)
        assert ver_ga0["exact"], f"non-stream gather in attend failed: {ver_ga0}\n{ver_ga0['code']}"

        p_gv = shrdlu.parse_program(hdr.format(body="(attend (j) 0.0 (ref (vec-of (p n) (gather (+ x 1.0) p)) (at j (cur-pos))))"))
        assert shrdlu.check_program(p_gv) == []
        ver_gv = detranspile.verify_detranspiled(p_gv, x_small, simplify=False)
        assert ver_gv["exact"], f"non-stream gather in unrolled vec-of failed: {ver_gv}\n{ver_gv['code']}"

    p_gv65 = shrdlu.parse_program("(hybrid (n 65) val (out real) (readout last) (ref (vec-of (p n) (gather (+ x 1.0) (+ p 1))) 7))")
    assert shrdlu.check_program(p_gv65) == []
    ver_gv65 = detranspile.verify_detranspiled(p_gv65, x_65, simplify=False)
    assert ver_gv65["exact"], f"non-stream gather in n=65 vec-of failed: {ver_gv65}\n{ver_gv65['code']}"


# ---------------------------------------------------------------------------
# 10. Wave 3A regressions: cond/case stmts, vec-of dynamic bounds, streaming init/prev,
#     let-in-attend (at j local), 7 parity fixes, and O(T) causal accumulators
# ---------------------------------------------------------------------------

def test_detranspile_cond_case_statement_emitting_subexprs():
    """Nested cond/case/let and stateful scans inside cond/case branches & elif conditions emit valid exact Python."""
    x = torch.randint(0, 4, (12, 8), generator=torch.Generator().manual_seed(7101))

    cases = [
        # Nested cond inside branch AND inside elif condition (streaming mode)
        """(bgdn (n 8) (in 4) (out 10) (readout all)
          (cond
            ((= in 0) (cond ((= (prev in) 1) 1) (else 2)))
            ((cond ((= in 1) #t) ((= in 2) (= (prev in) 0)) (else #f))
             (let ((z (+ in 3))) (case z (4 4) (else 5))))
            (else (prefix-count (= in 3)))))""",
        # Stateful scan inside elif condition and branch in streaming mode must step on EVERY t
        """(bgdn (n 8) (in 4) (out 10) (readout all)
          (cond
            ((= in 0) 0)
            ((prefix-any? (= in 2)) (prefix-count (= in 1)))
            (else 9)))""",
        # Nested case inside cond inside attend (SSA mode)
        """(btga (n 8) (in 4) (out 10) (readout all) bidirectional ape
          (attend (j)
            (if (= (at j in) in) 0.0 -inf)
            (cond
              ((= (at j in) 0) (case in (0 1) (else 2)))
              ((cond ((= (at j in) 1) #t) (else #f)) 3)
              (else 4))))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"cond/case mismatch: {rep['agree']} err={rep['max_abs_err']}\n{rep['code']}"


def test_detranspile_vec_of_dynamic_bound_and_runtime_n():
    """vec-of never folds loop var `iv` to 0 and never hardcodes `prog.n` when T < prog.n."""
    # 1. Inner vec-of bound `(+ i 1)` depends on outer loop var `i`: must NOT fold to `1`!
    p_dyn = shrdlu.parse_program(
        """(bgdn (n 8) (in 4) (out 30) (readout all)
          (define sums (vec-of (i 4) (+ (vec-of (k (+ i 1)) k))))
          (ref sums in))"""
    )
    x_full = torch.tensor([[0, 1, 2, 3, 2, 1, 0, 3]], dtype=torch.long)
    rep_dyn = detranspile.verify_detranspiled(p_dyn, x_full, simplify=False)
    assert rep_dyn["exact"], f"vec-of dynamic bound mismatch:\n{rep_dyn['code']}"
    assert "range(1)" not in rep_dyn["code"]

    # 2. `(vec-of (i n) ...)` and indirect `(define m (- n 1)) (vec-of (i m) ...)` at runtime T < prog.n!
    p_n = shrdlu.parse_program(
        """(bgdn (n 12) (in 4) (out 30) (readout all)
          (define v (vec-of (i n) (+ i 1)))
          (len v))"""
    )
    x_short = torch.tensor([[0, 1, 2, 3, 1]], dtype=torch.long)  # T = 5 < prog.n = 12
    rep_n = detranspile.verify_detranspiled(p_n, x_short, simplify=False)
    assert rep_n["exact"], f"vec-of runtime n mismatch:\n{rep_n['code']}"
    assert "range(n)" in rep_n["code"]

    p_m = shrdlu.parse_program(
        """(bgdn (n 12) (in 4) (out 30) (readout all)
          (define m (- n 1))
          (define v (vec-of (i m) (+ i 1)))
          (len v))"""
    )
    rep_m = detranspile.verify_detranspiled(p_m, x_short, simplify=False)
    assert rep_m["exact"], f"vec-of indirect n mismatch:\n{rep_m['code']}"
    assert "range(11)" not in rep_m["code"]


def test_detranspile_streaming_init_and_prev_shadowing():
    """Stream-dependent scan/latch/scan-group init never raises UnboundLocalError; let-shadowed prev never collides."""
    x_int = torch.randint(0, 6, (10, 6), generator=torch.Generator().manual_seed(7103))
    x_flt = torch.randn(10, 6, generator=torch.Generator().manual_seed(7104))

    for src, x_in in [
        ("(bgdn (n 6) val (out real) (readout all) (scan 1 x x))", x_flt),
        ("(bgdn (n 6) (in 6) (out 6) (readout all) (latch (< in 2) in in))", x_int),
        ("(bgdn (n 6) (in 6) (out 6) (readout all) (scan-group s3-mul in in))", x_int),
        (
            """(bgdn (n 6) (in 6) (out 30) (readout all)
              (define a (let ((y (+ in 1))) (prev y 1 0)))
              (define b (let ((y (* in 2))) (prev y 1 0)))
              (+ a b))""",
            x_int,
        ),
    ]:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x_in, simplify=False)
        assert rep["exact"], f"streaming init/prev shadow failed:\n{rep['code']}"


def test_detranspile_let_inside_attend_at_j_local():
    """(let ((y (+ in 1))) ... (at j y)) and transitive let* inside attend index y[j], not t-scalar y."""
    x = torch.randint(0, 5, (10, 6), generator=torch.Generator().manual_seed(7105))

    for src in (
        """(btga (n 6) (in 5) (out 10) (readout all) bidirectional ape
          (attend (j)
            (let ((y (+ in 1)))
              (if (= (at j y) (+ in 1)) (at j pos) -inf))
            (at j pos)))""",
        """(btga (n 6) (in 5) (out 10) (readout all) bidirectional ape
          (attend (j)
            (let* ((a (+ in 1))
                   (b (* a 2)))
              (if (< (at j b) b) (at j b) -inf))
            (at j pos)
            0))""",
    ):
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"let-in-attend (at j local) mismatch:\n{rep['code']}"


def test_detranspile_all_seven_parity_fixes():
    """Verify exact eval_program parity for all 7 detranspiler parity fixes."""
    gen = torch.Generator().manual_seed(7106)

    # 1. Causal ptr-hop (must match pointer-doubling: 0 <= nxt[j] <= j at j, NOT <= t!)
    x_hop = torch.tensor(
        [
            [2, 0, 1, 0, 2, 3],
            [5, 0, 0, 1, 2, 0],
            [1, 0, 1, 2, 0, 4],
        ],
        dtype=torch.long,
    )
    for k_hop in (2, 3, 4):
        p_hop = shrdlu.parse_program(f"(hybrid (n 6) (in 6) (out 6 none) (readout all) (ptr-hop {k_hop} (cur-pos) in))")
        rep_hop = detranspile.verify_detranspiled(p_hop, x_hop, simplify=False)
        assert rep_hop["exact"], f"causal ptr-hop k={k_hop} mismatch:\n{rep_hop['code']}"

    # 2. `ref` on `vec` clamps out-of-bounds negative & >= len indices (including inside vec-of)
    p_vref = shrdlu.parse_program(
        """(bgdn (n 6) (in 6) (out 10) (readout all)
          (define v (vec 10 20 30))
          (define idx (- in 2))
          (+ (ref v idx) (ref (vec-of (i 3) (ref v (- i 1))) 0)))"""
    )
    x_vref = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long)
    rep_vref = detranspile.verify_detranspiled(p_vref, x_vref, simplify=False)
    assert rep_vref["exact"], f"ref-on-vec clamping mismatch:\n{rep_vref['code']}"

    # 3. `ref` on `scan-dict ... 'add` with `int` & `vec`-of-`int` values keeps int 0 default (not 0.0)
    p_dadd = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out 10) (readout all)
          (define d (scan-dict 1 (prev in) 1 'add))
          (ref d in))"""
    )
    x_dadd = torch.tensor([[0, 1, 0, 2, 1, 3]], dtype=torch.long)
    rep_dadd = detranspile.verify_detranspiled(p_dadd, x_dadd, simplify=False)
    assert rep_dadd["exact"], f"scan-dict 'add int mismatch:\n{rep_dadd['code']}"
    fn_dadd = detranspile.exec_detranspiled(rep_dadd["code"])
    out_dadd = fn_dadd([0, 1, 0, 2, 1, 3])
    assert all(type(v) is int for v in out_dadd), f"expected int defaults, got {out_dadd!r}"

    p_dadd_vec = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out 10) (readout all)
          (define d (scan-dict 1 (prev in) (vec 1 2) 'add))
          (ref (ref d in) 1))"""
    )
    rep_dadd_v = detranspile.verify_detranspiled(p_dadd_vec, x_dadd, simplify=False)
    assert rep_dadd_v["exact"], f"scan-dict 'add vec-int mismatch:\n{rep_dadd_v['code']}"

    # 4. `argmax-of` on discrete val: all-`-inf` returns None and `1e-10` ties break by smallest j
    p_am = shrdlu.parse_program(
        """(btga (n 5) val (out 5 none) (readout all) bidirectional ape
          (argmax-of (if (< x -10.0) x -inf) pos))"""
    )
    x_am = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [-11.0, -11.0 + 1e-10, 0.0, 1.0, 2.0]], dtype=torch.float64)
    rep_am = detranspile.verify_detranspiled(p_am, x_am, simplify=False)
    assert rep_am["exact"], f"argmax-of discrete mismatch:\n{rep_am['code']}"

    # 5. `window-argmax` and `kth-largest` handle `k <= 0` and `k = 'none` without ValueError/TypeError
    p_wa = shrdlu.parse_program(
        """(btga (n 5) val (out 5 none) (readout all) bidirectional ape
          (define k (if (= pos 0) 0 (if (= pos 1) 'none 2)))
          (window-argmax k x))"""
    )
    x_wk = torch.randn(6, 5, generator=gen)
    rep_wa = detranspile.verify_detranspiled(p_wa, x_wk, simplify=False)
    assert rep_wa["exact"], f"window-argmax k<=0/none mismatch:\n{rep_wa['code']}"

    p_kl = shrdlu.parse_program(
        """(btga (n 5) val (out 5 none) (readout all) bidirectional ape
          (define k (if (= pos 0) 0 (if (= pos 1) 'none 2)))
          (kth-largest k x))"""
    )
    rep_kl = detranspile.verify_detranspiled(p_kl, x_wk, simplify=False)
    assert rep_kl["exact"], f"kth-largest k<=0/none mismatch:\n{rep_kl['code']}"

    # 6. `ngram?` matches `prev`-padding at `t < k - 1` and `_eq` float tolerance
    p_ng_none = shrdlu.parse_program(
        """(bgdn (n 5) (in 4) (out 2) (readout all)
          (ngram? (vec 'none 1) in))"""
    )
    x_ng_i = torch.tensor([[1, 2, 1, 0, 1], [0, 1, 2, 3, 1]], dtype=torch.long)
    rep_ng_n = detranspile.verify_detranspiled(p_ng_none, x_ng_i, simplify=False)
    assert rep_ng_n["exact"], f"ngram? prev-none pad mismatch:\n{rep_ng_n['code']}"

    p_ng_flt = shrdlu.parse_program(
        """(bgdn (n 4) val (out 2) (readout all)
          (ngram? (vec 0.0 1.5) x))"""
    )
    x_ng_f = torch.tensor([[1.5 + 1e-8, 0.0, 1.5 - 1e-8, 2.0]], dtype=torch.float64)
    rep_ng_f = detranspile.verify_detranspiled(p_ng_flt, x_ng_f, simplify=False)
    assert rep_ng_f["exact"], f"ngram? real pad/tol mismatch:\n{rep_ng_f['code']}"

    # 7. Sparse `argmin` emits `_svec_argmin` and matches `eval_program`
    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    p_smin = shrdlu.parse_program(
        """(bgdn (n 4) (tokenizer "mock/argmin") (readout all)
          (define scores (+ (vote (= in "a") (vec "b") -2.0)
                            (+ (vote (= in "a") (vec "c") 3.0)
                               (vote (<> in "a") (vec "d") -1.0))))
          (argmin scores))"""
    )
    seq_sm = torch.tensor([[t2i["a"], t2i["b"], t2i["a"], t2i["d"]]], dtype=torch.long)
    rep_sm = detranspile.verify_detranspiled(
        p_smin, seq_sm, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
    )
    assert rep_sm["exact"], f"sparse argmin mismatch:\n{rep_sm['code']}"
    assert "_svec_argmin" in rep_sm["code"]
    # Standalone `_svec_argmin` returns `0` on empty sparse dict without `decode_token` (matching `_svec_argmax`);
    # when `decode_token` + `vocab_size` are provided (`verify_detranspiled`), it returns smallest unlisted 0.0 token (`"a"` -> 0).
    p_smin_empty = shrdlu.parse_program(
        """(bgdn (n 4) (tokenizer "mock/argmin") (readout all)
          (define scores (+ (vote (= in "a") (vec "b") -2.0)
                            (vote (= in "a") (vec "c") 3.0)))
          (argmin scores))"""
    )
    fn_smin_e = detranspile.exec_detranspiled(detranspile.detranspile(p_smin_empty, vocab_size=4, simplify=False))
    assert fn_smin_e(["a", "b", "a", "d"]) == ["b", 0, "b", 0]
    rep_sm_e = detranspile.verify_detranspiled(
        p_smin_empty, seq_sm, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
    )
    assert rep_sm_e["exact"], f"sparse argmin empty-dict fallback mismatch:\n{rep_sm_e['code']}"


def test_detranspile_causal_o_t_accumulators():
    """Causal mean/sum/frac/count/exists?/lookup-last/prev-same/count-of emit O(T) loops with exact parity."""
    gen = torch.Generator().manual_seed(7107)
    x_i = torch.randint(0, 4, (8, 12), generator=gen)
    x_f = torch.randn(8, 12, generator=gen)

    cases = [
        ("mean", "(hybrid (n 12) val (out real) (readout all) (mean x))", x_f),
        ("sum", "(hybrid (n 12) val (out real) (readout all) (sum x))", x_f),
        ("mean_vec", "(hybrid (n 12) val (out real) (readout all) (ref (mean (vec x (* x 2.0))) 1))", x_f),
        ("frac", "(hybrid (n 12) (in 4) (out real) (readout all) (frac (= in 1)))", x_i),
        ("count", "(hybrid (n 12) (in 4) (out 13) (readout all) (count (= in 1)))", x_i),
        ("exists", "(hybrid (n 12) (in 4) (out 2) (readout all) (exists? (= in 2)))", x_i),
        ("lookup_last", "(hybrid (n 12) (in 4) (out 12 none) (readout all) (lookup-last (prev in) (cur-pos) in 'none))", x_i),
        ("prev_same", "(hybrid (n 12) (in 4) (out 12 none) (readout all) (prev-same in (cur-pos) 'none))", x_i),
        ("count_of", "(hybrid (n 12) (in 4) (out 13) (readout all) (count-of in))", x_i),
    ]
    for name, src, x_in in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x_in, simplify=False)
        assert rep["exact"], f"{name} O(T) accumulator mismatch:\n{rep['code']}"
        # Confirm no O(T^2) `for j in range(t + 1)` nested scan was emitted
        assert "for j in range(t + 1)" not in rep["code"], f"{name} fell back to O(T^2):\n{rep['code']}"
        assert "for j in reversed(range(t))" not in rep["code"], f"{name} fell back to O(T^2):\n{rep['code']}"
        # Confirm round-trip through py_to_shrdlu still passes cleanly!
        p_rt = transpile.transpile(rep["code"])
        _assert_pure_v4(p_rt)
        r1 = shrdlu.eval_program(prog, x_in).preds
        r2 = shrdlu.eval_program(p_rt, x_in).preds
        if prog.out_kind == "real":
            assert torch.allclose(r1, r2, atol=1e-5), f"{name} roundtrip float mismatch"
        else:
            assert torch.equal(r1, r2), f"{name} roundtrip mismatch"


# ---------------------------------------------------------------------------
# 11. Wave 4A regressions (Items 7-17)
# ---------------------------------------------------------------------------

def test_wave4a_vec_of_stmt_body_and_non_unrollable_stateful():
    """vec-of with inner let/cond/case emits explicit for-loop; non-unrollable stateful vec-of disables streaming."""
    x = torch.randint(0, 4, (8, 6), generator=torch.Generator().manual_seed(4107))

    for src in (
        # Streaming vec-of with inner let + cond
        """(bgdn (n 6) (in 4) (out 20) (readout all)
          (define v (vec-of (i 4) (let ((z (+ i in))) (cond ((= z 0) 10) (else z)))))
          (ref v in))""",
        # Streaming vec-of with inner case
        """(bgdn (n 6) (in 4) (out 20) (readout all)
          (define v (vec-of (i 4) (case (+ i in) (0 9) ((vec 1 2) 5) (else i))))
          (+ (ref v 0) (ref v 3)))""",
        # SSA vec-of inside attend with inner let + cond
        """(btga (n 6) (in 4) (out 20) (readout all) bidirectional ape
          (attend (j) 0
            (ref (vec-of (i 4) (let ((z (+ i (at j in)))) (cond ((= z 0) 7) (else z)))) in)))""",
        # Non-unrollable vec-of (bound `n`) containing `prev` forces SSA mode cleanly
        """(bgdn (n 8) (in 4) (out 20) (readout all)
          (define v (vec-of (i n) (+ (prev in 1 0) i)))
          (ref v 1))""",
    ):
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"vec-of stmt/stateful failed:\n{rep['code']}"


def test_wave4a_hoist_nonlocal_case_and_ptr_hop_nullable():
    """`_hoist_nonlocal` walks `case` clauses; `ptr-hop` marks output `nullable=True` in `_TypeInferer`."""
    x_i = torch.tensor([[2, 0, 1, 0, 2, 3], [5, 0, 0, 1, 2, 0]], dtype=torch.long)

    # 1. `_hoist_nonlocal` inside `case` clauses inside `attend`
    p_case = shrdlu.parse_program(
        """(btga (n 6) (in 6) (out real) (readout all) bidirectional ape
          (attend (j)
            0.0
            (case (at j in)
              (0 (mean (real in)))
              ((vec 1 2) (real (rank in)))
              (else 0.0))))"""
    )
    assert shrdlu.check_program(p_case) == []
    rep_c = detranspile.verify_detranspiled(p_case, x_i, simplify=False)
    assert rep_c["exact"], f"case hoisting in attend failed:\n{rep_c['code']}"

    # 2. `ptr-hop` nullable propagation into arithmetic `+`
    p_hop = shrdlu.parse_program(
        """(hybrid (n 6) (in 6) (out 10 none) (readout all)
          (+ (ptr-hop 2 (cur-pos) in) 1))"""
    )
    assert shrdlu.check_program(p_hop) == []
    rep_h = detranspile.verify_detranspiled(p_hop, x_i, simplify=False)
    assert rep_h["exact"], f"ptr-hop nullable arithmetic failed:\n{rep_h['code']}"


def test_wave4a_dynamic_length_vector_scans():
    """Dynamic-length vector scans (`n`, `(- n 1)`) initialize accumulators cleanly in streaming & SSA modes."""
    x_short = torch.randint(0, 4, (6, 5), generator=torch.Generator().manual_seed(4110))  # T=5 < prog.n=10

    cases = [
        # Streaming mode with bound `n` and dynamic `(- n 1)`
        """(bgdn (n 10) (in 4) (out real) (readout all)
          (define s (prefix-sum (vec-of (i (- n 1)) (real (+ in i)))))
          (ref s 2))""",
        """(bgdn (n 10) (in 4) (out real) (readout all)
          (define s (ema 0.5 (vec-of (i (- n 1)) (real (+ in i)))))
          (ref s 2))""",
        """(bgdn (n 10) (in 4) (out real) (readout all)
          (define s (scan 0.5 (vec-of (i (- n 1)) (real (+ in i)))))
          (ref s 2))""",
        # SSA mode (forced via `mean`) with bound `n` and `(- n 1)`
        """(hybrid (n 10) (in 4) (out real) (readout all)
          (define mu (mean (real in)))
          (define s (prefix-sum (vec-of (i n) (+ mu (real i)))))
          (ref s 2))""",
        """(hybrid (n 10) (in 4) (out real) (readout all)
          (define mu (mean (real in)))
          (define s (prefix-sum (vec-of (i (- n 1)) (+ mu (real i)))))
          (ref s 2))""",
        """(hybrid (n 10) (in 4) (out real) (readout all)
          (define mu (mean (real in)))
          (define s (scan 0.5 (vec-of (i (- n 1)) (+ mu (real i)))))
          (ref s 2))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x_short, simplify=False)
        assert rep["exact"], f"dynamic-length vec scan failed:\n{rep['code']}"


def test_wave4a_sparse_tokenizer_vec_ops_and_vocab_size():
    """Sparse tokenizer vec (`dict`) supports max/min/abs/ref, `(vec-of (c out) 0.0)`, and forwarded `vocab_size`."""
    words = ["a", "b", "c", "d", "e", "f"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    seq = torch.tensor([[t2i["a"], t2i["b"], t2i["c"], t2i["a"]]], dtype=torch.long)

    # 1. Sparse max, min, abs, zero-vec `(vec-of (c out) 0.0)`
    src_sp = """(bgdn (n 4) (tokenizer "mock/sparse") (readout all)
      (define v1 (+ (vote (= in "a") (vec "b") -2.0) (vote (= in "a") (vec "c") 3.0)))
      (define v2 (+ (vote (= in "a") (vec "b") 1.0) (vote (= in "a") (vec "d") -4.0)))
      (define z (vec-of (c out) 0.0))
      (+ (abs (min v1 v2)) (+ (max v1 z) (max v1 v2))))"""
    rep_sp = detranspile.verify_detranspiled(
        src_sp, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=len(words), simplify=False
    )
    assert rep_sp["exact"], f"sparse max/min/abs/zero-vec failed:\n{rep_sp['code']}"

    # 2. Sparse `ref` + `(domain in)` with forwarded `vocab_size`
    src_ref = """(bgdn (n 4) (tokenizer "mock/sparse") (readout all)
      (define v (vote (= in "a") (vec "b") 2.5))
      (+ (ref v "b") (real (domain in))))"""
    rep_ref = detranspile.verify_detranspiled(
        src_ref, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=len(words), simplify=False
    )
    assert rep_ref["exact"], f"sparse ref/domain failed:\n{rep_ref['code']}"


def test_wave4a_latch_writing_none_resets_to_init():
    """`latch` writing `'none` resets state back to `init` in streaming and SSA (const & stream-dependent init)."""
    x = torch.tensor([[1, 2, 0, 3, 0, 1], [0, 3, 2, 0, 1, 2]], dtype=torch.long)

    cases = [
        # Streaming mode, constant init=7
        """(bgdn (n 6) (in 4) (out 10) (readout all)
          (latch (< in 3) (if (= in 0) 'none in) 7))""",
        # SSA mode, constant init=7
        """(hybrid (n 6) (in 4) (out 10) (readout all)
          (define c (count (= in 1)))
          (+ (latch (< in 3) (if (= in 0) 'none in) 7) (- c c)))""",
        # SSA mode, stream-dependent init=(+ in 5)
        """(bgdn (n 6) (in 4) (out 15) (readout all)
          (latch (< in 3) (if (= in 0) 'none in) (+ in 5)))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"latch writing 'none mismatch:\n{rep['code']}"


def test_wave4a_nullable_operands_across_ops():
    """Nullable int operands coalesce `None -> 0/0.0` matching `eval_program` in attend, argmax, =~/ <~, prefix-sum, scan-dict."""
    x = torch.tensor([[1, 2, 0, 3, 1, 2], [0, 1, 3, 2, 0, 1]], dtype=torch.long)

    cases = [
        # attend score with nullable int
        """(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape
          (attend (j) (if (= (at j in) 1) (prev in) -inf) (at j in) 0))""",
        # argmax on vec containing nullable int
        """(bgdn (n 6) (in 4) (out 3) (readout all)
          (argmax (vec (prev in) in 1)))""",
        # =~ and <~ on nullable int
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (+ (=~ (prev in) in) (<~ (prev in) in)))""",
        # prefix-sum on nullable int (streaming & SSA)
        """(bgdn (n 6) (in 4) (out 30) (readout all)
          (prefix-sum (prev in)))""",
        """(hybrid (n 6) (in 4) (out 30) (readout all)
          (define c (count (= in 1)))
          (+ (prefix-sum (prev in)) (- c c)))""",
        # real scan-dict~ & flip scan-dict with nullable `(real (prev in))` values
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d (scan-dict~ 0.9 in (real (prev in))))
          (ref d in 0.0))""",
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d (scan-dict 1 in (real (prev in)) 'flip))
          (ref d in))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"nullable operand mismatch:\n{rep['code']}"


def test_wave4a_prev_inside_attend_with_at_j_detranspile():
    """`prev` inside `attend` referencing `(at j ...)` detranspiles cleanly and matches `eval_program`."""
    x = torch.tensor([[1, 2, 3, 0], [3, 1, 0, 2]], dtype=torch.long)

    for src in (
        """(btga (n 4) (in 4) (out 10) (readout all) bidirectional ape
          (attend (j) 0 (prev (+ in (at j in)) 1 0)))""",
        """(btga (n 4) (in 4) (out 10) (readout all) bidirectional ape
          (attend (j) (real (at j pos)) (prev (let ((z (+ in (at j in)))) (cond ((= z 0) 9) (else z))) 1 0)))""",
    ):
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        rep = detranspile.verify_detranspiled(prog, x, simplify=False)
        assert rep["exact"], f"prev-in-attend detranspile mismatch:\n{rep['code']}"


def test_wave4a_in_real_and_harden():
    """`in?` on real uses `_eq` tolerance; `harden=True` hardens soft forms."""
    # 1. `in?` on real with 1e-8 perturbation matches `eval_program`
    p_in = shrdlu.parse_program(
        """(bgdn (n 4) val (out 2) (readout all)
          (in? x (vec 1.0 2.0)))"""
    )
    x_f = torch.tensor([[1.0 + 1e-8, 2.0 - 1e-8, 1.5, 0.0]], dtype=torch.float64)
    rep_in = detranspile.verify_detranspiled(p_in, x_f, simplify=False)
    assert rep_in["exact"], f"in? on real mismatch:\n{rep_in['code']}"
    assert "_eq(" in rep_in["code"]

    # 2. `harden=True` replaces soft forms (`attend~`, `if~`, `=~`, `<~`, `latch~`, `scan~`, `scan-dict~`)
    p_soft = shrdlu.parse_program(
        """(hybrid (n 5) val (out real) (readout all)
          (define a (attend~ (j) (* (=~ x (at j x)) 2.0) (at j x)))
          (define s (scan~ 0.5 a))
          (define l (latch~ (<~ s x 0.5) a))
          (if~ (<~ l x 0.5) l s))"""
    )
    code_hard = detranspile.detranspile(p_soft, harden=True, simplify=False)
    for soft_helper in ("_attend_soft", "_soft_if", "_soft_eq", "_soft_lt"):
        assert soft_helper not in code_hard, f"harden=True left {soft_helper} in:\n{code_hard}"
    fn_hard = detranspile.exec_detranspiled(code_hard)
    out_hard = fn_hard([0.1, 0.5, -0.2, 1.0, 0.3])
    assert len(out_hard) == 5


def test_wave4a_verify_detranspiled_large_vocab_sparse_and_lazy_dict():
    """Sparsified `verify_detranspiled` handles V=50_000 fast; fused `dict-lookup` & lazy `scan-dict~` stay O(T)."""
    # 1. Large-vocab V=50_000 sparse LM verification (with negative-only step exercising sparse argmax tie-break!)
    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    V_large = 50_000
    src_50k = """(bgdn (n 8) (tokenizer "mock/50k") (readout all)
      (+ (vote (= in "a") (vec "b") 1.5)
         (+ (vote (= in "b") (vec "a") -2.0)
            (vote (= in "c") (vec "c" "d") 0.5))))"""
    seq_50k = torch.tensor(
        [[t2i["a"], t2i["b"], t2i["c"], t2i["d"], t2i["b"], t2i["a"], t2i["c"], t2i["d"]]] * 4,
        dtype=torch.long,
    )
    rep_50k = detranspile.verify_detranspiled(
        src_50k,
        seq_50k,
        decode_token=lambda i: i2t[i],
        encode_token=lambda s: t2i[s],
        vocab_size=V_large,
        simplify=False,
    )
    assert rep_50k["exact"], f"50k sparse verify failed: {rep_50k}"

    # 2. Fused O(T) `dict-lookup` in SSA mode has zero `dict(_mem_` snapshots and round-trips cleanly!
    x_dl = torch.randint(0, 6, (8, 12), generator=torch.Generator().manual_seed(4117))
    p_dl = shrdlu.parse_program(
        """(hybrid (n 12) (in 6) (out 12) (readout all)
          (define c (count (= in 0)))
          (+ (dict-lookup (prev in) in in 0) (- c c)))"""
    )
    rep_dl = detranspile.verify_detranspiled(p_dl, x_dl, simplify=False)
    assert rep_dl["exact"], f"fused dict-lookup mismatch:\n{rep_dl['code']}"
    assert "dict(_mem_" not in rep_dl["code"], f"dict-lookup still snapshotting:\n{rep_dl['code']}"
    p_dl_rt = transpile.transpile(rep_dl["code"])
    _assert_pure_v4(p_dl_rt)
    assert torch.equal(shrdlu.eval_program(p_dl, x_dl).preds, shrdlu.eval_program(p_dl_rt, x_dl).preds)

    # 3. Lazy cumulative decay scale for streaming `scan-dict~` (overwrite, add, flip; resets & underflow guard T=500!)
    x_sd = torch.randint(0, 6, (6, 20), generator=torch.Generator().manual_seed(4118))
    x_sd[0, 5] = 0
    for mode_s in ("", " 'add", " 'flip"):
        ref_e = "(ref d in 0.0)" if mode_s == "" else "(ref d in)"
        p_sd = shrdlu.parse_program(
            f"""(bgdn (n 20) (in 6) (out real) (readout all)
              (define dec (if (= in 0) 0.0 0.85))
              (define d (scan-dict~ dec (prev in) (real (+ in 1)){mode_s}))
              {ref_e})"""
        )
        rep_sd = detranspile.verify_detranspiled(p_sd, x_sd, simplify=False)
        assert rep_sd["exact"], f"lazy scale scan-dict~ ({mode_s}) mismatch:\n{rep_sd['code']}"
        assert "1e-100" in rep_sd["code"], f"expected lazy scale renormalization guard:\n{rep_sd['code']}"

    # Long T=500 with dec=0.5 exercises the 1e-100 renormalization guard cleanly (0.5**500 << 1e-100)!
    x_long = torch.randint(0, 8, (2, 500), generator=torch.Generator().manual_seed(4119))
    p_long = shrdlu.parse_program(
        """(bgdn (n 500) (in 8) (out real) (readout all)
          (define d (scan-dict~ 0.5 (prev in) (real (+ in 1)) 'add))
          (ref d in))"""
    )
    rep_long = detranspile.verify_detranspiled(p_long, x_long, simplify=False)
    assert rep_long["exact"], f"lazy scale T=500 underflow guard mismatch: err={rep_long['max_abs_err']}"


def test_wave5a_no_walrus_in_comprehension_and_conditional_dict_scale():
    """No `:=` inside comprehension iterables (composite scaled dict, bin/vote/in?/dot/vec-of); `(if cond d1 d2)` preserves lazy scales."""
    x = torch.tensor([[0, 1, 2, 0, 1, 2, 1, 0], [2, 0, 1, 2, 0, 1, 0, 2]], dtype=torch.long)

    # 1. Composite-key scaled `scan-dict~` (used to emit `all(... for _e in (_qk_ := tuple(...)))` -> SyntaxError!)
    p_comp = shrdlu.parse_program(
        """(bgdn (n 8) (in 4) (out real) (readout all)
          (define d (scan-dict~ 0.8 (vec (prev in) in) (real (+ in 1)) 'add))
          (ref d (vec (prev in 2) in)))"""
    )
    rep_comp = detranspile.verify_detranspiled(p_comp, x, simplify=False)
    assert rep_comp["exact"], f"composite-key scaled scan-dict~ failed:\n{rep_comp['code']}"

    # 2. Nullable expressions inside `bin`, `in?`, `dot`, `vote`, `vec-of` compile without SyntaxError
    p_comp2 = shrdlu.parse_program(
        """(bgdn (n 8) (in 4) (out real) (readout all)
          (define d (scan-dict~ 0.9 (prev in) (vec (real in) 2.0)))
          (define a (bin (real in) (ref d (+ in 0) (vec 0.0 1.0))))
          (define b (if (in? (real in) (ref d (+ in 0) (vec 0.0 1.0))) 1.0 0.0))
          (+ (real a) (+ b (dot (ref d (+ in 0) (vec 1.0 2.0)) (vec 1.0 1.0)))))"""
    )
    rep_comp2 = detranspile.verify_detranspiled(p_comp2, x, simplify=False)
    assert rep_comp2["exact"], f"comprehension iterable hoisting failed:\n{rep_comp2['code']}"

    # 3. `(if cond d1 d2)` and `let`-bound conditional dict preserve per-branch lazy scales!
    p_cd = shrdlu.parse_program(
        """(bgdn (n 8) (in 4) (out real) (readout all)
          (define d1 (scan-dict~ 0.5 (prev in) 1.0 'add))
          (define d2 (scan-dict~ 0.9 (prev in) 2.0 'add))
          (define d3 (scan-dict 1 (prev in) 3.0 'add))
          (let ((d (if (= in 0) d1 (if (= in 1) d2 d3))))
            (ref d in)))"""
    )
    rep_cd = detranspile.verify_detranspiled(p_cd, x, simplify=False)
    assert rep_cd["exact"], f"conditional dict scale preservation failed:\n{rep_cd['code']}"


def test_wave5a_scan_dict_decay_classification_and_sints_shadowing():
    """`scan-dict` decay typing matches `eval.py` (int decay=2 / dynamic int -> real; decay=-1 + bool -> int); shadowed `sints` do not leak."""
    x = torch.tensor([[0, 1, 2, 0, 1, 2], [2, 1, 0, 2, 1, 0]], dtype=torch.long)

    # 1. Non-unit int decay `2` promotes to `real` (miss -> 0.0)
    p_d2 = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d (scan-dict 2 (prev in) (+ in 1)))
          (ref d in))"""
    )
    rep_d2 = detranspile.verify_detranspiled(p_d2, x, simplify=False)
    assert rep_d2["exact"], f"scan-dict decay=2 mismatch:\n{rep_d2['code']}"

    # 2. Dynamic int decay `in` promotes to `real` (miss -> 0.0)
    p_ddyn = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d (scan-dict in (prev in) (+ in 1)))
          (ref d in))"""
    )
    rep_ddyn = detranspile.verify_detranspiled(p_ddyn, x, simplify=False)
    assert rep_ddyn["exact"], f"scan-dict dynamic int decay mismatch:\n{rep_ddyn['code']}"

    # 3. Signed unit decay `-1` with `bool` values promotes to `int` (miss -> None, hits -> int +/-1 or 0)
    p_dm1 = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out 4) (readout all)
          (define d (scan-dict -1 (prev in) (= in 1)))
          (ref d in))"""
    )
    rep_dm1 = detranspile.verify_detranspiled(p_dm1, x, simplify=False)
    assert rep_dm1["exact"], f"scan-dict decay=-1 bool mismatch:\n{rep_dm1['code']}"

    # 4. Shadowing a static int name with dynamic `n` clears stale `sints`!
    p_shad = shrdlu.parse_program(
        """(bgdn (n 8) (in 4) (out 20) (readout all)
          (define m 3)
          (let ((m n))
            (len (vec-of (i m) 0.0))))"""
    )
    rep_shad = detranspile.verify_detranspiled(p_shad, x, simplify=False)
    assert rep_shad["exact"], f"sints shadowing leaked stale static int:\n{rep_shad['code']}"


def test_wave5a_nested_let_prev_grid_var_and_subst_preserve():
    """Transitive nested `let` hoisting, `let`+`prev`, `let`-bound grid var `(at k a)`, and `_subst_var_preserve` scoping."""
    x = torch.tensor([[0, 1, 2, 3, 1, 2], [3, 2, 1, 0, 2, 1]], dtype=torch.long)

    # 1. Transitive nested `let`: outer `a` used by inner `b` which is read inside `(at j b)`
    p_nested = shrdlu.parse_program(
        """(btga (n 6) (in 4) (out 20) (readout all) bidirectional ape
          (attend (j)
            (let ((a (+ in 1)))
              (let ((b (* a 2)))
                (if (= (+ in 1) (div (at j b) 2)) 0.0 -inf)))
            (at j pos)
            0))"""
    )
    rep_nested = detranspile.verify_detranspiled(p_nested, x, simplify=False)
    assert rep_nested["exact"], f"nested let hoisting failed:\n{rep_nested['code']}"

    # 2. `let` + `prev` inside SSA/attend (both j-independent and j-dependent!)
    p_lp1 = shrdlu.parse_program(
        """(btga (n 6) (in 4) (out 20) (readout all) bidirectional ape
          (attend (j)
            (if (= (at j pos) pos) 0.0 -inf)
            (let ((a (+ in 1))) (prev a 1 0))
            0))"""
    )
    rep_lp1 = detranspile.verify_detranspiled(p_lp1, x, simplify=False)
    assert rep_lp1["exact"], f"let+prev (j-indep) failed:\n{rep_lp1['code']}"

    p_lp2 = shrdlu.parse_program(
        """(btga (n 6) (in 4) (out 20) (readout all) bidirectional ape
          (attend (j)
            (if (= (at j pos) 0) 0.0 -inf)
            (let ((a (+ in (at j in)))) (prev a 1 0))
            0))"""
    )
    rep_lp2 = detranspile.verify_detranspiled(p_lp2, x, simplify=False)
    assert rep_lp2["exact"], f"let+prev (j-dep) failed:\n{rep_lp2['code']}"

    # 3. `let`-bound grid var `a` depending on `in` and `(at j in)` read via `(at k a)` in inner `attend (k)`
    p_grid = shrdlu.parse_program(
        """(btga (n 6) (in 4) (out 20) (readout all) bidirectional ape
          (attend (j)
            (if (= (at j pos) 1) 0.0 -inf)
            (let ((a (+ in (at j in))))
              (attend (k)
                (real (at k a))
                (at k a)
                0))
            0))"""
    )
    rep_grid = detranspile.verify_detranspiled(p_grid, x, simplify=False)
    assert rep_grid["exact"], f"let-bound grid var `(at k a)` failed:\n{rep_grid['code']}"

    # 4. `_subst_var_preserve` unit checks for `let`, `let*`, and `attend` default
    s_let = detranspile._subst_var_preserve(["let", [["x", ["+", "x", 1]]], "x"], "x", 5)
    assert s_let == ["let", [["x", ["+", 5, 1]]], "x"]
    s_lets = detranspile._subst_var_preserve(
        ["let*", [["y", ["+", "x", 1]], ["x", ["+", "x", 2]], ["z", ["+", "x", 3]]], "x"], "x", 5
    )
    assert s_lets == ["let*", [["y", ["+", 5, 1]], ["x", ["+", 5, 2]], ["z", ["+", "x", 3]]], "x"]
    s_att = detranspile._subst_var_preserve(["attend", ["j"], ["at", "j", "in"], ["at", "j", "in"], "j"], "j", 2)
    assert s_att == ["attend", ["j"], ["at", "j", "in"], ["at", "j", "in"], 2]


def test_wave5a_cumsum_dot_sparse_argmax_bcast_case_and_verify_none():
    """`_cumsum`/`dot` on nullable int vecs & sparse dicts; `_svec_argmax` tie-break & zero fallback; sparse scalar bcast; `case` float/vec eq; `verify_detranspiled` `'none` on real/vec."""
    x = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)

    # 1. `cumsum` and `dot` on nullable int vecs
    p_cs = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 3) (readout all)
          (cumsum (vec 1 (prev in) in)))"""
    )
    rep_cs = detranspile.verify_detranspiled(p_cs, x, simplify=False)
    assert rep_cs["exact"], f"nullable cumsum mismatch:\n{rep_cs['code']}"

    p_dot = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 20) (readout all)
          (dot (vec 1 (prev in)) (vec 2 in)))"""
    )
    rep_dot = detranspile.verify_detranspiled(p_dot, x, simplify=False)
    assert rep_dot["exact"], f"nullable int dot mismatch:\n{rep_dot['code']}"

    # 2. `dot` on sparse tokenizer dicts
    p_sdot = shrdlu.parse_program(
        """(bgdn (n 4) (tokenizer "mock/dot") (out real) (readout all)
          (dot (+ (one-hot in) (* (one-hot (prev in)) 2.0)) (one-hot in)))"""
    )
    rep_sdot = detranspile.verify_detranspiled(p_sdot, x, vocab_size=8, simplify=False)
    assert rep_sdot["exact"], f"sparse dict dot mismatch:\n{rep_sdot['code']}"

    # 3. `_svec_argmax` positive tie-break by smallest token ID & zero fallback when empty/non-positive
    ns: dict = {}
    exec(detranspile._HELPER_DEFS["_svec_argmax"], ns)
    _svec_argmax = ns["_svec_argmax"]
    assert _svec_argmax({3: 2.0, 1: 2.0, 2: 1.0}) == 1
    assert _svec_argmax({}) == 0
    assert _svec_argmax({0: -1.0, 2: -0.5}) == 1
    assert _svec_argmax({0: 0.0, 1: -1.0}) == 0

    # 4. Sparse tokenizer non-zero scalar broadcast falls back to dense list matching eval.py!
    p_sbcast = shrdlu.parse_program(
        """(bgdn (n 4) (tokenizer "mock/bcast") (readout all)
          (+ (one-hot in) 1.5))"""
    )
    rep_sbcast = detranspile.verify_detranspiled(p_sbcast, x, vocab_size=6, simplify=False)
    assert rep_sbcast["exact"], f"sparse scalar broadcast mismatch:\n{rep_sbcast['code']}"

    # 5. `case` float/vec equality uses `_eq` (matching `torch.isclose`)
    p_case_f = shrdlu.parse_program(
        """(bgdn (n 4) val (out 3) (readout all)
          (case (+ x 0.1)
            (0.3 1)
            ((vec 0.4 0.5) 2)
            (else 0)))"""
    )
    xf = torch.tensor([[0.2, 0.3, 0.4, 0.9]], dtype=torch.float64)
    rep_cf = detranspile.verify_detranspiled(p_case_f, xf, simplify=False)
    assert rep_cf["exact"], f"case float eq mismatch:\n{rep_cf['code']}"
    assert "_eq(" in rep_cf["code"]

    # 6. `verify_detranspiled` handles `'none` on `real` and dense `vec` outputs without crashing
    p_rnone = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (/ (real (prev in)) 2.0))"""
    )
    rep_rn = detranspile.verify_detranspiled(p_rnone, x, simplify=False)
    assert rep_rn["exact"], f"verify_detranspiled real 'none failed:\n{rep_rn['code']}"

    p_vnone = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (/ (vec (prev in) in) 2.0))"""
    )
    rep_vn = detranspile.verify_detranspiled(p_vnone, x, simplify=False)
    assert rep_vn["exact"], f"verify_detranspiled vec 'none failed:\n{rep_vn['code']}"


def test_wave5a_300m_perf_additive_chain_chunked_verify_causal_hist_and_btga_scan():
    """Balanced `_expand_pipes` + `_vadd_inplace` on K=600 terms; chunked `verify_detranspiled`; O(T) causal hist/mode/cdf & causal btga scans."""
    # 1. K = 600 additive terms via `(-> ...)` pipe: no RecursionError and uses `_vadd_inplace`
    K = 600
    terms = "\n".join(f"            (+ (vote (= in {i % 4}) (vec {(i + 1) % 4}) 0.01))" for i in range(K))
    src_600 = f"""(bgdn (n 4) (tokenizer "mock/k600") (readout all)
      (-> (vec-of (c out) 0.0)
{terms}))"""
    p_600 = shrdlu.parse_program(src_600)
    x4 = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    rep_600 = detranspile.verify_detranspiled(p_600, x4, vocab_size=8, simplify=False)
    assert rep_600["exact"], f"K=600 additive chain failed: err={rep_600['max_abs_err']}"
    assert "_vadd_inplace" in rep_600["code"]

    # 2. Chunked `verify_detranspiled` when `B * T * V_out > 4_000_000` (with constant-stride zero-vec too!)
    V_big = 50_304
    p_chunk = shrdlu.parse_program(
        """(bgdn (n 16) (tokenizer "mock/chunk") (readout all)
          (vec-of (c out) 0.0))"""
    )
    x_chunk = torch.randint(0, 8, (8, 16), generator=torch.Generator().manual_seed(5001))
    # 8 * 16 * 50_304 = 6_438_912 > 4_000_000 -> exercises chunking + zero-stride sparse diff check!
    rep_chunk = detranspile.verify_detranspiled(p_chunk, x_chunk, vocab_size=V_big, simplify=False)
    assert rep_chunk["exact"] and rep_chunk["n_seqs"] == 8

    # 3. O(T) causal `hist`, `mode`, `cdf` emit running count dict loops (no O(T^2) nested sum comprehensions!)
    x_hmc = torch.randint(0, 6, (4, 16), generator=torch.Generator().manual_seed(5002))
    # Tie-free prefix counts for `mode` so float64 softmax summation order in `eval.py` never flips an exact tie
    x_mode = torch.tensor(
        [
            [2, 2, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3, 3, 3, 4, 5],
            [5, 5, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 3],
        ],
        dtype=torch.long,
    )
    for name, out_s, body, x_use in (
        ("hist", "real", "(ref (hist in) 0)", x_hmc),
        ("mode", "6", "(mode in)", x_mode),
        ("cdf", "real", "(ref (cdf in) 2)", x_hmc),
    ):
        p_hmc = shrdlu.parse_program(f"(hybrid (n 16) (in 6) (out {out_s}) (readout all) {body})")
        rep_hmc = detranspile.verify_detranspiled(p_hmc, x_use, simplify=False)
        assert rep_hmc["exact"], f"causal {name} mismatch:\n{rep_hmc['code']}"
        assert "range(t + 1)" not in rep_hmc["code"], f"causal {name} still O(T^2):\n{rep_hmc['code']}"
    # Also verify full vector output of causal `hist` and `cdf` to machine precision (no tie-flip flake)
    for name, body in (("hist_vec", "(hist in)"), ("cdf_vec", "(cdf in)")):
        p_hv = shrdlu.parse_program(f"(hybrid (n 16) (in 6) (out 6) (readout all) {body})")
        rep_hv = detranspile.verify_detranspiled(p_hv, x_hmc, simplify=False)
        assert rep_hv["max_abs_err"] < 1e-12, f"causal {name} err={rep_hv['max_abs_err']}"
        assert "range(t + 1)" not in rep_hv["code"]

    # 4. Causal `btga` uses O(T) running-accumulator / dict scans (not O(T^2) comprehensions!)
    for name, src_b in (
        ("btga_mean", "(btga (n 16) val (out real) (readout all) ape (mean x))"),
        ("btga_count", "(btga (n 16) (in 6) (out 17) (readout all) ape (count (= in 1)))"),
        ("btga_lookup_last", "(btga (n 16) (in 6) (out 6 none) (readout all) ape (lookup-last (prev in) in in 'none))"),
    ):
        p_b = shrdlu.parse_program(src_b)
        xb = torch.randn(4, 16) if "val" in src_b else x_hmc
        rep_b = detranspile.verify_detranspiled(p_b, xb, simplify=False)
        assert rep_b["exact"], f"causal {name} mismatch:\n{rep_b['code']}"
        assert "range(t + 1)" not in rep_b["code"], f"causal {name} still O(T^2):\n{rep_b['code']}"


def test_wave6a_nonlocal_in_attend_and_vec_of():
    """Wave 6A [P0-1]: Non-local forms inside `attend` and dynamic `vec-of` hoist or lower inline cleanly."""
    x = torch.tensor([[1, 2, 1, 0], [0, 1, 2, 3], [2, 2, 0, 1]], dtype=torch.long)
    cases = [
        # All 4 audit repros:
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) 0 (let ((a (+ in (at j in)))) (count (= in a)))))",
        "(btga (n 4) (in 4) (out real) (readout all) bidirectional ape (attend (j) 0 (let ((a (+ in (at j in)))) (count (= in a)))))",
        "(hybrid (n 4) (in 4) (out 4 none) (readout all) (attend (j) 0 (lookup in in (at j in))))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) 0 (scan 1 (+ in (at j in)))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (argmax (vec-of (i n) (count (= in i)))))",
        # Extra dependent forms inside attend: vec scan, scan-group, window, independent hoist inside attend
        "(hybrid (n 4) (in 4) (out 2) (readout all) (attend (j) 0 (scan 0.5 (vec (real (+ in (at j in))) 1.0))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (attend (j) 0 (scan-group (mod+ 4) (+ in (at j in)))))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) 0 (+ (real (window 2 (+ in (at j in)))))))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) 0 (+ (at j in) (count (= in 1)))))",
    ]
    for src in cases:
        p = shrdlu.parse_program(src)
        assert shrdlu.check_program(p) == [], f"check failed for {src}"
        rep = detranspile.verify_detranspiled(p, x, simplify=False)
        assert rep["exact"], f"mismatch for {src}:\n{rep['code']}"


def test_wave6a_nullable_real_vec_scan_dict_decay_let_and_mixed_dict_modes():
    """Wave 6A [P0-2..P0-5]: nullable real vec, scan-dict 'add -1 decay, let decay forwarding, mixed dict modes."""
    x = torch.tensor([[1, 1, 2, 1, 0, 3], [0, 2, 2, 3, 1, 0]], dtype=torch.long)

    # [P0-2] `(real (window 2 in))` and folds on nullable real vec
    for src in (
        "(bgdn (n 6) (in 4) (out 2) (readout all) (real (window 2 in)))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (+ (real (window 2 in))))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (* (real (window 2 in))))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (max (real (window 2 in))))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (min (real (window 2 in))))",
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(p, x, simplify=False)
        assert rep["exact"], f"[P0-2] mismatch for {src}:\n{rep['code']}"

    # [P0-3] `scan-dict` `'add` mode with nullable int values & non-1 (`-1` / dynamic `±1`) decay
    for dec_s in ("-1", "(if (= in 0) -1 1)"):
        p_sd = shrdlu.parse_program(
            f"(bgdn (n 6) (in 4) (out 10 none) (readout all)\n"
            f"  (define d (scan-dict {dec_s} in (prev in 1) 'add))\n"
            f"  (ref d in))"
        )
        rep_sd = detranspile.verify_detranspiled(p_sd, x, simplify=False)
        assert rep_sd["exact"], f"[P0-3] mismatch for dec={dec_s}:\n{rep_sd['code']}"

    # [P0-4] `_TypeInferer` & codegen forward `dec_classes` & `const_sints` inside `let`/`let*` (Mode A & Mode B)
    for src in (
        "(bgdn (n 6) (in 4) (out 4 none) (readout all) (let ((d 1)) (ref (scan-dict d in in) (+ in 1))))",
        "(bgdn (n 6) (in 4) (out 4 none) (readout all) (let* ((d 1)) (ref (scan-dict d in in) (+ in 1))))",
        "(hybrid (n 6) (in 4) (out 4 none) (readout all) (define c (count (= in 0))) (let ((d 1)) (ref (scan-dict d in in) (+ in 1))))",
    ):
        p_let = shrdlu.parse_program(src)
        assert shrdlu.check_program(p_let) == []
        rep_let = detranspile.verify_detranspiled(p_let, x, simplify=False)
        assert rep_let["exact"], f"[P0-4] mismatch for {src}:\n{rep_let['code']}"

    # [P0-5] `if`/`cond`/`case` selecting between `dict` streams of different modes (`'overwrite`, `'add`, `'flip`)
    for src in (
        # Mode A: bound `if` selecting 'add vs 'overwrite
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 (prev in) 1.0 'add))
          (define d2 (scan-dict 1 (prev in) 2.0 'overwrite))
          (define dm (if (= in 0) d1 d2))
          (ref dm (+ in 2) 9.5))""",
        # Mode A: `cond` selecting 'overwrite vs 'add vs 'flip
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 (prev in) 1.0 'overwrite))
          (define d2 (scan-dict 1 (prev in) 2.0 'add))
          (define d3 (scan-dict 1 (prev in) 3.0 'flip))
          (define dm (cond ((= in 0) d1) ((= in 1) d2) (else d3)))
          (ref dm (+ in 2) 7.5))""",
        # Mode A: `case` selecting 'add vs 'overwrite with int values
        """(bgdn (n 6) (in 4) (out 20 none) (readout all)
          (define d1 (scan-dict 1 (prev in) 1 'add))
          (define d2 (scan-dict 1 (prev in) 2 'overwrite))
          (let ((dm (case in (0 d1) (else d2))))
            (ref dm (+ in 2) 11)))""",
        # Mode B (with `attend` reading `(at j dm)`): mixed-mode dict stream!
        """(hybrid (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 (prev in) 1.0 'add))
          (define d2 (scan-dict 1 (prev in) 2.0 'overwrite))
          (define dm (if (= in 0) d1 d2))
          (attend (j) 0 (ref (at j dm) (+ in 2) 5.5)))""",
    ):
        p_dm = shrdlu.parse_program(src)
        assert shrdlu.check_program(p_dm) == []
        rep_dm = detranspile.verify_detranspiled(p_dm, x, simplify=False)
        assert rep_dm["exact"], f"[P0-5] mismatch:\n{rep_dm['code']}"


def test_wave6a_dynamic_n_domain_bool_and_or_none_coercion_and_inf():
    """Wave 6A [P0-6, P0-7, P1-4, P2-1]: dynamic `n` domain & mode/hist/cdf, bool and/or, none coercion, ±inf."""
    x_full = torch.tensor([[1, 2, 1, 0], [3, 1, 2, 3]], dtype=torch.long)
    x_short = torch.tensor([[1, 2], [0, 1]], dtype=torch.long)

    # [P0-6] Dynamic `n` domain & `hist`/`mode`/`cdf` on `(% in n)` and `(scan-group (mod+ n) in)`
    for src in (
        "(hybrid (n 4) (in 4) (out 10) (readout all) (domain n))",
        "(hybrid (n 4) (in 4) (out 10) (readout all) (domain (% in n)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (mode (% in n)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (mode (scan-group (mod+ n) in)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (argmax (hist (% in n))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (argmax (cdf (% in n))))",
    ):
        p = shrdlu.parse_program(src)
        assert shrdlu.check_program(p) == []
        for x_use in (x_full, x_short):
            rep = detranspile.verify_detranspiled(p, x_use, simplify=False)
            assert rep["exact"], f"[P0-6] mismatch on T={x_use.shape[1]} for {src}:\n{rep['code']}"

    # [P0-7] Binary `and`/`or` on non-bool operands return Python `bool` (`True`/`False`)
    for src in (
        "(bgdn (n 4) (in 4) (out 2) (readout all) (and in 2))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (or (prev in 1) 3))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (or (prev in 1) in))",
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(p, x_full, simplify=False)
        assert rep["exact"], f"[P0-7] mismatch for {src}:\n{rep['code']}"
        fn = detranspile.exec_detranspiled(rep["code"])
        out_py = fn([0, 2, 1, 3])
        assert all(type(v) is bool for v in out_py), f"expected pure bools, got {out_py!r}"

    # [P1-4] `'none` coercion parity for `latch` with `real` value and mixed `int`/`real` `vec`/`vec-of`
    for src in (
        "(bgdn (n 4) (in 4) (out real) (readout all) (latch #t (real (prev in)) 5.0))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (latch (= in 2) (real (prev in)) (real (prev in))))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (define c (count (= in 1))) (+ (latch #t (real (prev in)) 5.0) (- c c)))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (vec (prev in) 1.0))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (vec-of (i 2) (real (prev in))))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (vec-of (i 2) (if (= i 0) (prev in) 1.0)))",
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(p, x_full, simplify=False)
        assert rep["exact"], f"[P1-4] mismatch for {src}:\n{rep['code']}"

    # [P2-1] `verify_detranspiled` treats exact matching `±inf` as equal
    for src in (
        "(bgdn (n 4) (in 4) (out real) (readout all) (if (= in 0) (/ 1.0 0.0) (if (= in 1) (/ -1.0 0.0) (real in))))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (if (= in 0) -inf (real in)))",
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(p, x_full, simplify=False)
        assert rep["exact"], f"[P2-1] ±inf mismatch for {src}:\n{rep['code']}"


def test_wave6a_tokenizer_explicit_out_and_sparse_vec_fixes():
    """Wave 6A [P1-2, P1-3]: tokenizer explicit `(out C)`, sparse vote skipping None, scalar broadcast with lits, `_svec_argmax`/`_svec_argmin`."""
    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    seq = torch.tensor([[0, 1, 2, 3], [3, 0, 1, 2]], dtype=torch.long)

    # [P1-2] Tokenizer-backed programs with explicit `(out 4)` (both without and with string literals)
    for src in (
        '(bgdn (n 4) (tokenizer "mock/exp") (out 4) (readout all) (one-hot in))',
        '(bgdn (n 4) (tokenizer "mock/exp") (out 4) (readout all) (if (= in "a") (one-hot in) (one-hot "b")))',
        '(bgdn (n 4) (tokenizer "mock/exp") (out 4) (readout all) (vote (= in "a") (vec "b" "c") 2.0))',
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(
            p, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep["exact"], f"[P1-2] mismatch for {src}:\n{rep['code']}"

    # [P1-3a] Sparse `vote` skips `None` keys
    p_vnone = shrdlu.parse_program(
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (vote #t (vec (prev in) "a") 2.0))'
    )
    rep_vn = detranspile.verify_detranspiled(
        p_vnone, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
    )
    assert rep_vn["exact"], f"[P1-3a] sparse vote None key mismatch:\n{rep_vn['code']}"

    # [P1-3b] `_should_force_dense_out` detects scalar broadcast `+`/`-`/`/`/`max`/`min` even with string literals
    for src in (
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (+ (vote (= in "a") (vec "b") 2.0) 1.5))',
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (max (one-hot "a") 1.0))',
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (min (one-hot "a") -1.0))',
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(
            p, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep["exact"], f"[P1-3b] scalar broadcast mismatch for {src}:\n{rep['code']}"

    # [P1-3c] `_svec_argmax` / `_svec_argmin` on string-keyed sparse dicts when all entries are <0 / >0
    ns: dict = {}
    exec(detranspile._HELPER_DEFS["_svec_argmax"], ns)
    exec(detranspile._HELPER_DEFS["_svec_argmin"], ns)
    _smax, _smin = ns["_svec_argmax"], ns["_svec_argmin"]
    assert _smax({"a": -1.0, "c": -0.5}, vocab_size=4, decode_token=lambda i: i2t[i]) == "b"
    assert _smax({"a": -1.0, "b": -2.0, "c": -0.5, "d": -3.0}, vocab_size=4, decode_token=lambda i: i2t[i]) == "c"
    assert _smin({"a": 1.0, "c": 2.0}, vocab_size=4, decode_token=lambda i: i2t[i]) == "b"
    assert _smin({"a": 2.0, "b": 1.0, "c": 3.0, "d": 4.0}, vocab_size=4, decode_token=lambda i: i2t[i]) == "b"

    for src in (
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (argmax (vote #t (vec "a" "c") -1.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp") (readout all) (argmin (vote #t (vec "a" "c") 1.0)))',
    ):
        p = shrdlu.parse_program(src)
        rep = detranspile.verify_detranspiled(
            p, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep["exact"], f"[P1-3c] sparse argmax/argmin fallback mismatch for {src}:\n{rep['code']}"


def test_wave6a_perf_deep_pipes_cond_case_vote_set_and_mode_b_lazy_scale():
    """Wave 6A [P0-3, P1-3, P2-6 Perf]: K=1200 pipe/+/cond/case detranspile, dense vote set, Mode B lazy scan-dict scale."""
    K = 1200
    x_tiny = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    # 1. Deep `->` pipe with trailing `(argmax)`
    pipe_steps = " ".join("(+ (vec 0.0 1.0))" for _ in range(K))
    p_pipe = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2) (readout all) (-> (vec 100.0 0.0) {pipe_steps} (argmax)))"
    )
    rep_pipe = detranspile.verify_detranspiled(p_pipe, x_tiny, simplify=False)
    assert rep_pipe["exact"]

    # 2. Raw left-nested 1200-deep binary `+`
    add_expr = "1"
    for _ in range(K):
        add_expr = f"(+ {add_expr} 1)"
    p_add = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2000) (readout all) {add_expr})")
    rep_add = detranspile.verify_detranspiled(p_add, x_tiny, simplify=False)
    assert rep_add["exact"]

    # 3. 1200-clause `cond` and 1200-clause `case`
    cond_clauses = " ".join(f"((= in {i + 10}) {i})" for i in range(K))
    p_cond = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2000) (readout all) (cond {cond_clauses} ((= in 2) 42) (else 7)))"
    )
    rep_cond = detranspile.verify_detranspiled(p_cond, x_tiny, simplify=False)
    assert rep_cond["exact"]

    case_clauses = " ".join(f"({i + 10} {i})" for i in range(K))
    p_case = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2000) (readout all) (case in {case_clauses} (3 99) (else 5)))"
    )
    rep_case = detranspile.verify_detranspiled(p_case, x_tiny, simplify=False)
    assert rep_case["exact"]

    # 4. Dense `vote` emits O(1) Python `set` membership (not list)
    p_vote = shrdlu.parse_program(
        "(bgdn (n 4) (in 4) (out 8) (readout all) (vote (= in 1) (vec 0 2 5 7) 1.5))"
    )
    rep_vote = detranspile.verify_detranspiled(p_vote, x_tiny, simplify=False)
    assert rep_vote["exact"]
    assert "{0, 2, 5, 7}" in rep_vote["code"], f"expected set literal in dense vote:\n{rep_vote['code']}"

    # 5. Mode B `define`d decaying `real` `scan-dict~` uses lazy `scale_var` (`1e-100` guard) at n > 32
    x_long = torch.randint(0, 8, (2, 64), generator=torch.Generator().manual_seed(6001))
    p_mb = shrdlu.parse_program(
        """(hybrid (n 64) (in 8) (out real) (readout all)
          (define c (count (= in 0)))
          (define mem (scan-dict~ 0.85 (prev in) (real (+ in 1)) 'add))
          (+ (ref mem in) (- c c)))"""
    )
    rep_mb = detranspile.verify_detranspiled(p_mb, x_long, simplify=False)
    assert rep_mb["exact"], f"Mode B lazy scan-dict~ mismatch:\n{rep_mb['code']}"
    assert "1e-100" in rep_mb["code"], f"expected Mode B lazy scale guard:\n{rep_mb['code']}"


def test_wave7a_prev_compound_none_sparse_vec_and_verify_str_int():
    """Wave 7A [P0-1, P0-2, P0-3, P1-1]: `prev` compound index `alt_lines`, `'none` sinks, sparse tokenizer ops, `verify_detranspiled` str/int."""
    x = torch.tensor([[1, 2, 3, 0], [3, 0, 2, 1]], dtype=torch.long)

    # 1. [P0-1] `emit_scalar_at` `prev` never drops emitted lines when re-emitting with compound index `(j - 1)`
    p_prev = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 4) (readout all) ape
          (attend (j) 0 (at j (prev (gather in pos) 1 0))))"""
    )
    rep_prev = detranspile.verify_detranspiled(p_prev, x, simplify=False)
    assert rep_prev["exact"], f"[P0-1] prev compound-index mismatch:\n{rep_prev['code']}"

    # 2. [P0-2] `'none` payload zeroing matches between `eval.py` and `shrdlu_to_py.py`
    for src_n in (
        "(bgdn (n 4) (in 4) (out 50) (readout all) (prefix-sum (+ 10 (prev in 1))))",
        "(bgdn (n 4) (in 4) (out 5) (readout all) (scan-group (mod+ 5) (+ 10 (prev in 1))))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (argmax (vec (+ 10 (prev in 1)) 1)))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (dot (vec (+ 10 (prev in 1)) 1.0) (vec 1.0 1.0)))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (=~ (+ 10 (prev in 1)) 0.0))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (<~ (+ 10 (prev in 1)) 1.0))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (if~ 0.5 (+ 10.0 (real (prev in 1))) 2.0))",
    ):
        rep_n = detranspile.verify_detranspiled(src_n, x, simplify=False)
        assert rep_n["exact"], f"[P0-2] 'none sink mismatch for {src_n}:\n{rep_n['code']}"

    # 3. [P0-3] Sparse tokenizer `vec` ops: `out`, non-zero `vec-of (c out)`, 1-arg `+`/`*`/`max`/`min`, `len`, `=`, `ref`
    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    seq = torch.tensor([[0, 1, 2, 3], [3, 0, 1, 2]], dtype=torch.long)

    sparse_cases = [
        # Direct `out` binding
        '(bgdn (n 4) (tokenizer "mock/sp7") (readout all) (if (= in "a") out 0))',
        # Non-zero `(vec-of (c out) ...)` forced dense when vocab_size known
        '(bgdn (n 4) (tokenizer "mock/sp7") (readout all) (vec-of (c out) 1.5))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (readout all) (vec-of (c out) (real c)))',
        # 1-arg `+`, `*`, `max`, `min` on sparse dicts (partial and full vocab!)
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (+ (vote (= in "a") (vec "b" "c") 2.5)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (* (vote (= in "a") (vec "b" "c") 2.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (* (vote #t (vec "a" "b" "c" "d") 2.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (max (vote (= in "a") (vec "b" "c") -2.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (max (vote #t (vec "a" "b" "c" "d") -2.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (min (vote (= in "a") (vec "b" "c") 2.0)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (min (vote #t (vec "a" "b" "c" "d") 2.0)))',
        # `(len v)` on sparse dict
        '(bgdn (n 4) (tokenizer "mock/sp7") (readout all) (len (one-hot "a")))',
        # `(= v1 v2)` ignoring explicit `0.0` entries and handling int/str keys
        '(bgdn (n 4) (tokenizer "mock/sp7") (out 2) (readout all) (if (= (vote (= in "a") (vec "b") 0.0) (vec-of (c out) 0.0)) 1 0))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out 2) (readout all) (if (= (one-hot "a") (one-hot 0)) 1 0))',
        # `(ref v idx)` returning None when idx is None and handling int/str keys consistently
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (ref (one-hot "a") (prev in)))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (ref (one-hot "a") 0))',
        '(bgdn (n 4) (tokenizer "mock/sp7") (out real) (readout all) (ref (one-hot 0) "a"))',
    ]
    for src_sp in sparse_cases:
        rep_sp = detranspile.verify_detranspiled(
            src_sp, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep_sp["exact"], f"[P0-3] sparse vec mismatch for {src_sp}:\n{rep_sp['code']}"

    # 4. [P1-1] `verify_detranspiled` str-vs-int mismatch (all 3 audit repros!)
    repros_p11 = [
        # (a) Piped scalar broadcast (`_should_force_dense_out` must run on pipe-expanded program!)
        '(bgdn (n 4) (tokenizer "mock/p11") (readout all) (-> (one-hot in) (+ 1.0)))',
        # (b) No string token literals + integer arithmetic on `in`
        '(bgdn (n 4) (tokenizer "mock/p11") (readout all) (+ in 1))',
        '(bgdn (n 4) (tokenizer "mock/p11") (readout all) (one-hot (% (+ in 1) out)))',
        # (c) String token literal + integer arithmetic / ordering on `in`
        '(bgdn (n 4) (tokenizer "mock/p11") (readout all) (if (= in "a") (+ in 1) in))',
        '(bgdn (n 4) (tokenizer "mock/p11") (readout all) (if (< in "c") (one-hot "a") (one-hot in)))',
    ]
    for src_r in repros_p11:
        rep_r = detranspile.verify_detranspiled(
            src_r, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep_r["exact"], f"[P1-1] str/int verify mismatch for {src_r}:\n{rep_r['code']}"


def test_wave7a_cond_decay_nullable_bin_cond_dict_paired_and_perf():
    """Wave 7A [P1-2, P1-3, P1-4, P1-6, P2-1, P0-3, P1-2, P1-3 Perf]: `cond`/`case` decay, nullable `bin`, mixed-type cond dict, `paired?` warnings, depth-1200, vec-key `scan-dict`, O(1)/step `mode`."""
    import warnings

    x = torch.tensor([[0, 1, 2, 0, 1], [1, 2, 0, 2, 1]], dtype=torch.long)

    # 1. [P1-2] `scan-dict` with unexpanded `cond`/`case` decay matches `eval.py`
    for dec_e in ("(cond ((= in 0) 0) (else 1))", "(case in (0 0) (else 1))"):
        src_cd = f"""(bgdn (n 5) (in 4) (out 4 none) (readout all)
          (define d (scan-dict {dec_e} in in 'overwrite))
          (ref d 2))"""
        rep_cd = detranspile.verify_detranspiled(src_cd, x, simplify=False)
        assert rep_cd["exact"], f"[P1-2] cond/case decay mismatch:\n{rep_cd['code']}"

    # 2. [P1-3] `(bin x cutpoints)` with nullable `cutpoints` never raises TypeError
    p_bin = shrdlu.parse_program(
        "(bgdn (n 5) (in 4) (out 4) (readout all) (bin in (vec (prev in) 1 3)))"
    )
    rep_bin = detranspile.verify_detranspiled(p_bin, x, simplify=False)
    assert rep_bin["exact"], f"[P1-3] nullable bin cutpoints mismatch:\n{rep_bin['code']}"

    # 3. [P1-4] Conditional dict `(if c d1 d2)` (and `cond`) with differing branch value kinds preserves per-branch miss default
    for src_cd in (
        # Streaming: int dict (miss=None) vs real dict (miss=0.0)
        """(bgdn (n 5) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 in in 'overwrite))
          (define d2 (scan-dict 1 in (real in) 'overwrite))
          (define d (if (= in 0) d1 d2))
          (ref d 3))""",
        # Streaming: bool dict (miss=False) vs int dict (miss=None)
        """(bgdn (n 5) (in 4) (out 4 none) (readout all)
          (define d1 (scan-dict 1 in (= in 1) 'overwrite))
          (define d2 (scan-dict 1 in in 'overwrite))
          (define d (if (= in 0) d1 d2))
          (ref d 3))""",
        # Mode B SSA with `attend`: int dict vs real dict via `cond`
        """(hybrid (n 5) (in 4) (out real) (readout all)
          (define c (count (= in 1)))
          (define d1 (scan-dict 1 in in 'overwrite))
          (define d2 (scan-dict 1 in (real in) 'overwrite))
          (define d (cond ((= in 0) d1) (else d2)))
          (if (= c -1) 0.0 (ref d 3)))""",
    ):
        rep_cd = detranspile.verify_detranspiled(src_cd, x, simplify=False)
        assert rep_cd["exact"], f"[P1-4] cond dict differing branch defaults mismatch:\n{rep_cd['code']}"

    # 4. [P1-6 & P2-1] `paired?` float comparison & zero Python 3.13 `SyntaxWarning` on literal operands
    p_pl = shrdlu.parse_program(
        "(bgdn (n 5) (in 4) (out 2) (readout all) (if (paired? (vec 0 1) (vec 1 2) 1 in) 1 0))"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_pl = detranspile.verify_detranspiled(p_pl, x, simplify=False)
    syntax_warns = [w for w in caught if issubclass(w.category, SyntaxWarning)]
    assert not syntax_warns, f"[P2-1] unexpected SyntaxWarning: {syntax_warns}\n{rep_pl['code']}"
    assert rep_pl["exact"]

    xf = torch.tensor([[0.0, 0.25, 0.5, 1.75]], dtype=torch.float64)
    p_pf = shrdlu.parse_program(
        "(btga (n 4) val (out 2) (readout all) (if (paired? (vec 0.25 1.75) (vec 0.5 2.0) x (+ x 0.25)) 1 0))"
    )
    rep_pf = detranspile.verify_detranspiled(p_pf, xf, simplify=False)
    assert rep_pf["exact"], f"[P1-6] float paired? mismatch:\n{rep_pf['code']}"

    # 5. [P0-3 Perf] Depth-1200 right-nested `if` and left-nested `or` chains survive simplify + harden + detranspile + verify!
    K = 1200
    x_tiny = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    if_expr = "7"
    for i in range(K - 1, -1, -1):
        if_expr = f"(if (= in {i + 10}) {i} {if_expr})"
    p_if = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2000) (readout all) {if_expr})")
    rep_if = detranspile.verify_detranspiled(p_if, x_tiny, simplify=True, harden=True)
    assert rep_if["exact"]

    or_expr = "(= in 2)"
    for i in range(K):
        or_expr = f"(or {or_expr} (= in {i + 10}))"
    p_or = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2) (readout all) (if {or_expr} 1 0))")
    rep_or = detranspile.verify_detranspiled(p_or, x_tiny, simplify=True, harden=True)
    assert rep_or["exact"]

    # Also Mode B SSA `_hoist_nonlocal` on depth-1200 `if` inside `attend`
    p_if_ssa = shrdlu.parse_program(f"(hybrid (n 4) (in 4) (out 2000) (readout all) (attend (j) 0 (at j {if_expr})))")
    rep_if_ssa = detranspile.verify_detranspiled(p_if_ssa, x_tiny, simplify=False)
    assert rep_if_ssa["exact"]

    # 6. [P1-2 Perf] Vector-key `scan-dict` matches detranspiled Python across modes & decays
    x_vk = torch.randint(0, 5, (3, 16), generator=torch.Generator().manual_seed(7004))
    for mode_s, dec_s, val_e, out_s in (
        ("'overwrite", "(if (= in 0) 0 1)", "in", "5 none"),
        ("'add", "1", "(+ in 1)", "200"),
        ("'flip", "0.8", "(real (+ in 1))", "real"),
    ):
        src_vk = f"""(bgdn (n 16) (in 5) (out {out_s}) (readout all)
          (define d (scan-dict {dec_s} (vec (prev in 2) (prev in 1)) {val_e} {mode_s}))
          (ref d (vec (prev in 1) in)))"""
        rep_vk = detranspile.verify_detranspiled(src_vk, x_vk, simplify=False)
        assert rep_vk["exact"], f"[P1-2] vec-key scan-dict mismatch for {mode_s}/{dec_s}:\n{rep_vk['code']}"

    # 7. [P1-3 Perf] O(1)/step causal `mode` & O(T) bidirectional `mode` (tie-break, nullable, and V=50_000!)
    x_mode_ties = torch.tensor([[3, 1, 1, 3, 2, 2, 2, 0]], dtype=torch.long)
    p_mc = shrdlu.parse_program("(hybrid (n 8) (in 6) (out 6) (readout all) (mode in))")
    rep_mc = detranspile.verify_detranspiled(p_mc, x_mode_ties, simplify=False)
    assert rep_mc["exact"], f"[P1-3] causal mode mismatch:\n{rep_mc['code']}"
    assert "range(6)" not in rep_mc["code"], f"causal mode still scans range(V):\n{rep_mc['code']}"

    p_mb = shrdlu.parse_program("(btga (n 8) (in 6) (out 6) (readout all) bidirectional (mode in))")
    rep_mb2 = detranspile.verify_detranspiled(p_mb, x_mode_ties, simplify=False)
    assert rep_mb2["exact"], f"[P1-3] bidir mode mismatch:\n{rep_mb2['code']}"
    assert "range(6)" not in rep_mb2["code"], f"bidir mode still scans range(V):\n{rep_mb2['code']}"

    # Large domain V=50_000 executes in O(T) without scanning range(50_000)
    p_m50k = shrdlu.parse_program("(hybrid (n 8) (in 50000) (out 50000) (readout all) (mode in))")
    code_50k = detranspile.detranspile(p_m50k, simplify=False)
    assert "range(50000)" not in code_50k
    fn_50k = detranspile.exec_detranspiled(code_50k)
    assert fn_50k([40000, 100, 100, 40000, 40000, 5, 5, 5]) == [40000, 100, 100, 100, 40000, 40000, 40000, 5]


def test_wave8a_sparse_vec_dict_lookup_div_mod_init_scan_gather():
    """Wave 8A [P0-2, P0-3, P0-5, P1-1, P1-2, P1-3]: sparse edge cases, dict-lookup real, div/%, Mode A init, scan real init, gather real idx."""
    import math

    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    seq = torch.tensor([[0, 1, 2, 3], [3, 0, 1, 2]], dtype=torch.long)

    # 1. [P0-2] Runtime helpers: `_svec_argmin({})`, `_svec_all`, `_svec_any`, mixed dict/list coercion, sparse/sparse `_vdiv`
    ns: dict = {"math": math, "_VOCAB_SIZE": 4, "_ENCODE_TOKEN": lambda s: t2i[s], "_DECODE_TOKEN": lambda i: i2t[i]}
    for hname in ("_sdiv", "_svec_to_dense", "_eq", "_svec_eq", "_vadd", "_vsub", "_vmul", "_vdiv", "_svec_argmin", "_svec_all", "_svec_any"):
        exec(detranspile._HELPER_DEFS[hname], ns)
    ns_no_dec: dict = {"_VOCAB_SIZE": 4}
    exec(detranspile._HELPER_DEFS["_svec_argmin"], ns_no_dec)
    assert ns_no_dec["_svec_argmin"]({}) == 0
    assert ns["_svec_argmin"]({}) == "a"
    assert ns["_svec_all"]({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}, 4) is True
    assert ns["_svec_all"]({"a": 1.0, "b": 2.0}, 4) is False
    assert ns["_svec_all"]({"a": 1.0, "b": 0.0, "c": 1.0, "d": 1.0}, 4) is False
    assert ns["_svec_any"]({"a": 0.0, "b": 0.0}) is False
    assert ns["_svec_any"]({"a": 0.0, "b": 1.5}) is True
    assert ns["_vadd"]({"b": 2.0}, [1.0, 3.0, 5.0, 7.0]) == [1.0, 5.0, 5.0, 7.0]
    assert ns["_vsub"]([1.0, 3.0, 5.0, 7.0], {"b": 2.0}) == [1.0, 1.0, 5.0, 7.0]
    assert ns["_vmul"]({"c": 3.0}, [1.0, 2.0, 4.0, 5.0]) == [0.0, 0.0, 12.0, 0.0]
    assert ns["_vdiv"]({"b": 6.0}, [1.0, 2.0, 3.0, 4.0]) == [0.0, 3.0, 0.0, 0.0]
    assert ns["_svec_eq"]({"b": 2.0}, [0.0, 2.0, 0.0, 0.0]) is True
    assert ns["_svec_eq"]({"b": 2.0}, [0.0, 3.0, 0.0, 0.0]) is False
    vd_res = ns["_vdiv"]({"a": 2.0, "b": -3.0, "c": 0.0}, {"a": 1.0})
    assert vd_res["a"] == 2.0 and vd_res["b"] == float("-inf") and math.isnan(vd_res["c"])

    # End-to-end sparse edge cases (prog.out is None -> use_sparse_out=True!):
    # 1-arg and/or (stays sparse via _svec_all/_svec_any), sparse /, cumsum, bin, in?, paired?, mixed sparse+dense
    for src_sp in (
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (and (vote #t (vec "a" "b" "c" "d") 1.0)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (and (vote #t (vec "a" "b") 1.0)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (or (vote (= in "a") (vec "b") 0.0)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (or (vote (= in "a") (vec "b") 1.0)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (cumsum (one-hot in)))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (= (bin 0.5 (one-hot in)) 1) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (in? 1.0 (one-hot in)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (paired? (one-hot in) (one-hot "a") 1.0 1.0) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (+ (one-hot in) (vec 1.0 2.0 3.0 4.0)))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (= in "a") (one-hot in) (vec 1.0 2.0 3.0 4.0)))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if~ 0.5 (one-hot in) (vec 1.0 2.0 3.0 4.0)))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (/ (one-hot in) (vec 1.0 2.0 3.0 4.0)))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (= (one-hot "b") (vec 0.0 1.0 0.0 0.0)) "b" "a"))',
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (cond ((= in "a") (one-hot in)) (else (vec 1.0 2.0 3.0 4.0))))',
    ):
        rep_sp = detranspile.verify_detranspiled(
            src_sp, seq, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep_sp["exact"], f"[P0-2] mismatch for {src_sp}:\n{rep_sp['code']}"
    # Confirm 1-arg `and`/`or` on sparse vec actually emit `_svec_all` / `_svec_any`
    assert "_svec_all(" in detranspile.detranspile(
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (and (vote #t (vec "a" "b") 1.0)) "b" "a"))',
        vocab_size=4, simplify=False,
    )
    assert "_svec_any(" in detranspile.detranspile(
        '(bgdn (n 4) (tokenizer "mock/w8") (readout all) (if (or (vote (= in "a") (vec "b") 0.0)) "b" "a"))',
        vocab_size=4, simplify=False,
    )

    # 2. [P0-3] Mode A & Mode B `dict-lookup` with nullable `real` values stores 0.0 instead of None
    x_i = torch.tensor([[0, 1, 0, 2, 1, 3], [2, 2, 1, 0, 3, 2]], dtype=torch.long)
    for src_dl in (
        # Mode A
        "(bgdn (n 6) (in 4) (out real) (readout all) (dict-lookup in (real (prev in)) in))",
        # Mode B (forced via `count`)
        """(hybrid (n 6) (in 4) (out real) (readout all)
          (define c (count (= in 0)))
          (+ (dict-lookup in (real (prev in)) in) (- c c)))""",
    ):
        rep_dl = detranspile.verify_detranspiled(src_dl, x_i, simplify=False)
        assert rep_dl["exact"], f"[P0-3] dict-lookup real mismatch for {src_dl}:\n{rep_dl['code']}"

    # 3. [P0-5] `div` and `%` on `real` dividends and float-integer divisors `2.0`
    x_f = torch.tensor([[-0.5, 0.5, -2.7, 2.7, -3.1, 3.9]], dtype=torch.float64)
    for src_dm, x_use in (
        ("(bgdn (n 6) val (out real) (readout all) (real (div x 2)))", x_f),
        ("(bgdn (n 6) val (out 4) (readout all) (% x 2))", x_f),
        ("(bgdn (n 6) (in 4) (out 10) (readout all) (ref (vec 10 20) (% in 2.0)))", x_i),
        ("(bgdn (n 6) (in 4) (out 10 none) (readout all) (div (real (prev in)) 2.0))", x_i),
    ):
        rep_dm = detranspile.verify_detranspiled(src_dm, x_use, simplify=False)
        assert rep_dm["exact"], f"[P0-5] div/% mismatch for {src_dm}:\n{rep_dm['code']}"

    # 4. [P1-1] Mode A streaming `latch`/`scan`/`scan~`/`scan-group` constant `init` emitting helper statements
    sum_10 = "(+ 1 (+ 1 (+ 1 (+ 1 (+ 1 (+ 1 (+ 1 (+ 1 (+ 1 1)))))))))"
    vec_sum_10 = " ".join(f"(+ (vec 1.0 0.0))" for _ in range(10))
    for src_init in (
        f"(bgdn (n 6) (in 4) (out 20) (readout all) (latch (= in 1) in (let ((z 3)) (cond ((= z 3) 7) (else 2)))))",
        f"(bgdn (n 6) (in 4) (out 2) (readout all) (scan 1 (vec 1.0 0.0) (-> (vec 0.0 1.0) {vec_sum_10})))",
        f"(bgdn (n 6) (in 4) (out 2) (readout all) (scan~ 0.5 (vec 1.0 0.0) (-> (vec 0.0 1.0) {vec_sum_10})))",
        f"(bgdn (n 6) (in 4) (out 50) (readout all) (scan 1 in (let ((a 2)) (cond ((= a 2) {sum_10}) (else 0)))))",
        f"(bgdn (n 6) (in 4) (out 6) (readout all) (scan-group s3-mul in (let ((z 1)) (cond ((= z 1) 2) (else 0)))))",
    ):
        rep_init = detranspile.verify_detranspiled(src_init, x_i, simplify=False)
        assert rep_init["exact"], f"[P1-1] Mode A constant init mismatch:\n{rep_init['code']}"

    # 5. [P1-2] `scan` with `real` `init`
    for src_sr in (
        "(bgdn (n 6) (in 4) (out real) (readout all) (scan 1 in 0.5))",
        "(hybrid (n 6) (in 4) (out real) (readout all) (define c (count (= in 0))) (+ (scan 1 in 0.5) (- c c)))",
    ):
        rep_sr = detranspile.verify_detranspiled(src_sr, x_i, simplify=False)
        assert rep_sr["exact"], f"[P1-2] scan real init mismatch:\n{rep_sr['code']}"

    # 6. [P1-3] `gather` with `real` index (integer float, non-integer float, dynamic real, inside attend)
    for src_gr in (
        "(hybrid (n 6) (in 4) (out 10) (readout all) (gather in (real (- (cur-pos) 1)) 9))",
        "(hybrid (n 6) (in 4) (out 10) (readout all) (gather in (if (= in 0) 2.5 1.0) 9))",
        "(btga (n 6) (in 4) (out 10) (readout all) bidirectional ape (attend (j) 0 (gather in (real (at j pos)) 9)))",
    ):
        rep_gr = detranspile.verify_detranspiled(src_gr, x_i, simplify=False)
        assert rep_gr["exact"], f"[P1-3] gather real idx mismatch:\n{rep_gr['code']}"


def test_wave8a_perf_depth1200_sparse_hist_and_causal_macros():
    """Wave 8A [P0-1, P0-2, P1-3 Perf]: iterative AST helpers at depth 1200, sparse O(T) hist, O(T) causal lookup/argmax-of/max-of & O(T*k) window-argmax."""
    # 1. [P0-1 Perf] Iterative `_subst_var_preserve`, `_has_bare_stream_ref`, `_used_inside_at` at depth 1200+
    expr_deep: list = ["+", "a", 1]
    for _ in range(1250):
        expr_deep = ["+", expr_deep, 1]
    subbed = detranspile._subst_var_preserve(expr_deep, "a", "b")
    assert subbed is not expr_deep
    untouched = detranspile._subst_var_preserve(expr_deep, "zzz", "b")
    assert untouched is expr_deep  # preserves id(...)!
    assert detranspile._has_bare_stream_ref(expr_deep, {"a"}) is True
    assert detranspile._has_bare_stream_ref(expr_deep, {"zzz"}) is False
    at_deep: list = ["at", "j", "a"]
    for _ in range(1250):
        at_deep = ["+", at_deep, 1]
    assert detranspile._used_inside_at(at_deep, "a") is True
    assert detranspile._used_inside_at(expr_deep, "a") is False
    # Transitive `let*` check
    assert detranspile._used_inside_at(["let*", [["u", ["+", "a", 1]], ["v", ["*", "u", 2]]], ["at", "j", "v"]], "a") is True
    assert detranspile._used_inside_at(["let*", [["u", ["+", "a", 1]], ["u", 5]], ["at", "j", "u"]], "a") is False

    # 2. [P0-2 Perf] Sparse O(T) `(hist in)` at V=50_304 (causal and bidirectional)
    V_big = 50_304
    x_h = torch.tensor([[10, 20, 10, 30, 10, 20, 40, 10]], dtype=torch.long)
    for hdr in (
        '(hybrid (n 8) (tokenizer "mock/h50k") (readout all) (hist in))',
        '(btga (n 8) (tokenizer "mock/h50k") (readout all) bidirectional (hist in))',
    ):
        p_h = shrdlu.parse_program(hdr)
        code_h = detranspile.detranspile(p_h, vocab_size=V_big, simplify=False)
        assert f"range({V_big})" not in code_h, f"sparse hist scanned range({V_big}):\n{code_h}"
        rep_h = detranspile.verify_detranspiled(p_h, x_h, vocab_size=V_big, simplify=False)
        assert rep_h["exact"], f"sparse hist mismatch:\n{rep_h['code']}"

    # 3. [P1-3 Perf] O(T) causal `lookup`, `argmax-of`, `max-of` (n=40 > 32, including 1e-9 tie ladder & -inf), O(T*k) `window-argmax`
    x_lk = torch.tensor([[1, 2, 1, 3, 2, 1, 0, 3], [0, 0, 1, 2, 3, 1, 0, 2]], dtype=torch.long)
    for src_lk in (
        "(hybrid (n 8) (in 4) (out 8 none) (readout all) (lookup (prev in) (cur-pos) in 'none))",
        "(hybrid (n 8) (in 4) (out 8 none) (readout all) (lookup (vec (prev in 2) (prev in 1)) (cur-pos) (vec (prev in 1) in) 'none))",
    ):
        rep_lk = detranspile.verify_detranspiled(src_lk, x_lk, simplify=False)
        assert rep_lk["exact"], f"causal lookup mismatch:\n{rep_lk['code']}"
        assert "range(t + 1)" not in rep_lk["code"], f"causal lookup still O(T^2):\n{rep_lk['code']}"

    # Causal `argmax-of` and `max-of` at n=40 (>32) including exact 1e-9 tie-breaking ladder `[0.0, 0.6e-9, 1.2e-9]` & `-inf`
    x_40 = torch.randn(2, 40, generator=torch.Generator().manual_seed(8001), dtype=torch.float64)
    x_40[0, 0] = -100.0
    x_40[0, 1] = 0.0
    x_40[0, 2] = 0.6e-9
    x_40[0, 3] = 1.2e-9
    for src_am in (
        "(hybrid (n 40) val (out 40 none) (readout all) (argmax-of (if (< x -50.0) -inf x) (cur-pos)))",
        "(hybrid (n 40) val (out real) (readout all) (argmax-of x (real (cur-pos))))",
        "(hybrid (n 40) val (out real) (readout all) (max-of (if (< x -50.0) -inf x)))",
    ):
        rep_am = detranspile.verify_detranspiled(src_am, x_40, simplify=False)
        assert rep_am["exact"], f"O(T) causal argmax-of/max-of mismatch:\n{rep_am['code']}"
        assert "_causal_argmax_of(" in rep_am["code"]
        assert "range(t + 1)" not in rep_am["code"]

    # O(T*k) `window-argmax` (static k=3 and dynamic k with 0/'none) + `py_to_shrdlu` roundtrip!
    p_wa = shrdlu.parse_program("(hybrid (n 16) val (out 16 none) (readout all) (window-argmax 3 x))")
    x_wa = torch.randn(3, 16, generator=torch.Generator().manual_seed(8002), dtype=torch.float64)
    rep_wa = detranspile.verify_detranspiled(p_wa, x_wa, simplify=False)
    assert rep_wa["exact"], f"O(T*k) window-argmax mismatch:\n{rep_wa['code']}"
    assert "range(max(0, t - 2), t + 1)" in rep_wa["code"]
    # Verify round-trip through py_to_shrdlu still passes cleanly
    p_wa_rt = transpile.transpile(rep_wa["code"])
    assert torch.equal(shrdlu.eval_program(p_wa, x_wa).preds, shrdlu.eval_program(p_wa_rt, x_wa).preds)


def test_wave9a_perf_draft_entropy_dense_scatter_and_if_ladder():
    """Wave 9A [P0-1, P2-2 Perf]: sparse Lorentzian `draft-entropy`, dense `+` in-place scatter, O(K) `_should_force_dense_out`."""
    import math
    import time

    V_big = 50_304
    x_tok = torch.tensor([[10, 20, 10, 30, 10, 42]], dtype=torch.long)

    # 1. [P0-1a] `draft-entropy` stays in sparse dict mode & matches `eval.py` to < 1e-12 on V=50_304!
    src_de = """(bgdn (n 6) (tokenizer "mock/de50k") (readout all)
      (define draft (+ (vote #t (vec 10 20) 2.5) (vote (= in 10) (vec 30) 1.0)))
      (define top (argmax draft))
      (define draft-entropy (let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0)))
      (+ draft (vote (> draft-entropy 1.0) (vec 42) 5.0)))"""
    p_de = shrdlu.parse_program(src_de)
    assert shrdlu.check_program(p_de, vocab_size=V_big) == []
    assert not detranspile._should_force_dense_out(p_de, V_big), "draft-entropy should NOT force dense!"
    code_de = detranspile.detranspile(p_de, vocab_size=V_big, simplify=False)
    assert "_svec_lorentzian_entropy(" in code_de, f"expected sparse Lorentzian helper:\n{code_de}"
    assert f"range({V_big})" not in code_de

    # Verify `< 1e-12` exact match of `draft-entropy` scalar value against `eval_program`!
    src_de_val = """(bgdn (n 6) (tokenizer "mock/de50k") (out real) (readout all)
      (define draft (+ (vote #t (vec 10 20) 2.5) (vote (= in 10) (vec 30) 1.0)))
      (define top (argmax draft))
      (let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0)))"""
    p_de_val = shrdlu.parse_program(src_de_val)
    ev_de = shrdlu.eval_program(p_de_val, x_tok, vocab_size=V_big)
    code_de_val = detranspile.detranspile(p_de_val, vocab_size=V_big, simplify=False)
    assert "_svec_lorentzian_entropy(" in code_de_val
    fn_de_val = detranspile.exec_detranspiled(code_de_val)
    py_de = fn_de_val(x_tok[0].tolist())
    for t_i in range(6):
        assert math.isclose(py_de[t_i], float(ev_de.value.data[0, t_i].item()), rel_tol=1e-12, abs_tol=1e-12)

    # Also verify Mode B (with `attend`) emits `_svec_lorentzian_entropy` and matches `eval.py`
    src_de_b = """(hybrid (n 6) (tokenizer "mock/de50k") (out real) (readout all)
      (define c (count (= in 10)))
      (define draft (vote #t (vec 10 20) (real (+ c 1))))
      (define top (argmax draft))
      (let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0)))"""
    p_de_b = shrdlu.parse_program(src_de_b)
    assert not detranspile._should_force_dense_out(p_de_b, V_big)
    code_de_b = detranspile.detranspile(p_de_b, vocab_size=V_big, simplify=False)
    assert "_svec_lorentzian_entropy(" in code_de_b
    rep_de_b = detranspile.verify_detranspiled(p_de_b, x_tok, vocab_size=V_big, simplify=False)
    assert rep_de_b["exact"]

    # 2. [P0-1b] Dense `+` accumulation lowers `vote` / `one-hot` / `(* (one-hot s) w)` to in-place scatter (zero range(V) per term!)
    src_dense_sc = """(bgdn (n 6) (in 100) (out 50304) (readout all)
      (-> (vec-of (c out) 0.0)
          (+ (vote (= in 10) (vec 3 7 3) 2.5))
          (+ (* (one-hot in) 1.5))
          (+ (one-hot (+ in 1)))
          (+ (vote #t (vec -1 50304 5) 4.0))))"""
    p_dsc = shrdlu.parse_program(src_dense_sc)
    code_dsc = detranspile.detranspile(p_dsc, simplify=False)
    assert "for _c in range(50304)" not in code_dsc, f"dense scatter regressed to range(V):\n{code_dsc}"
    fn_dsc = detranspile.exec_detranspiled(code_dsc)
    t0 = time.perf_counter()
    res_dsc = fn_dsc([10, 20, 10, 30, 10, 42])
    assert time.perf_counter() - t0 < 1.0
    assert res_dsc[0][3] == 2.5 and res_dsc[0][7] == 2.5 and res_dsc[0][10] == 1.5 and res_dsc[0][11] == 1.0 and res_dsc[0][5] == 4.0
    assert res_dsc[1][3] == 0.0 and res_dsc[1][20] == 1.5 and res_dsc[1][21] == 1.0 and res_dsc[1][5] == 4.0

    # Verify exact parity with `eval.py` on small dense vocab (including duplicate/out-of-range targets & dynamic weights)
    p_dsc_sm = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 6) (readout all)
          (-> (vec-of (c out) 0.0)
              (+ (vote (= in 1) (vec 2 2 5 -1 99) 2.0))
              (+ (* (one-hot in) 1.5))
              (+ (one-hot (prev in)))
              (+ (* (vote #t (vec in (prev in)) 0.5) 3.0))))"""
    )
    x_sm = torch.tensor([[0, 1, 2, 3], [1, 1, 0, 2]], dtype=torch.long)
    rep_dsc_sm = detranspile.verify_detranspiled(p_dsc_sm, x_sm, simplify=False)
    assert rep_dsc_sm["exact"], f"dense scatter parity mismatch:\n{rep_dsc_sm['code']}"

    # 3. [P2-2 Perf] `_should_force_dense_out` peels depth-1200 right-nested `if` chain in O(K)
    K = 1200
    if_ch = "(one-hot in)"
    for i in range(K - 1, -1, -1):
        if_ch = f"(if (= in {i + 100}) (one-hot {i}) {if_ch})"
    p_if_sp = shrdlu.parse_program(f'(bgdn (n 4) (tokenizer "mock/ifk") (readout all) {if_ch})')
    t1 = time.perf_counter()
    assert not detranspile._should_force_dense_out(p_if_sp, V_big)
    assert time.perf_counter() - t1 < 1.5


def test_wave9a_correctness_transpile_fixes():
    """Wave 9A [P0-1, P1-4, P1-5, P1-6, P1-7, P1-8, P1-9]: scan parity, Mode B shadowing, if-ladder stateful, tokenizer fixes, real defaults, cumsum, window-argmax, n-derived mode/hist/cdf."""
    x = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1]], dtype=torch.long)

    # 1. [P0-1] `scan` int/real & vec-elem parity across eval_program and verify_detranspiled (Mode A & Mode B)
    for src_s in (
        "(bgdn (n 4) (in 4) (out real) (readout all) (prev (scan 2 1) 1))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (prev (scan 1.0 1) 1))",
        "(bgdn (n 4) (in 4) (out 2) (readout all) (prev (scan 1 (vec 1 2)) 1))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (prev (scan 2 1 1) 1))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (define c (count (= in 0))) (+ (prev (scan 2 1) 1) (- c c)))",
        "(hybrid (n 4) (in 4) (out 2) (readout all) (define c (count (= in 0))) (if (= c -1) (vec 0 0) (prev (scan 1 (vec 1 2)) 1)))",
    ):
        p_s = shrdlu.parse_program(src_s)
        assert shrdlu.check_program(p_s) == []
        rep_s = detranspile.verify_detranspiled(p_s, x, simplify=False)
        assert rep_s["exact"], f"[P0-1] scan parity mismatch for {src_s}:\n{rep_s['code']}"

    # 2. [P1-4] Mode B `emit_scalar_at` honors `define`/`let` shadowing `pos`, `n`, `out`
    for src_sh in (
        "(btga (n 4) (in 4) (out 20) (readout all) ape (define pos (+ in 5)) (attend (j) 0 (at j pos)))",
        "(btga (n 4) (in 4) (out 20) (readout all) ape (define n (+ in 7)) (attend (j) 0 (at j n)))",
        "(btga (n 4) (in 4) (out 20) (readout all) ape (define out (+ in 9)) (attend (j) 0 (at j out)))",
        "(btga (n 4) (in 4) (out 20) (readout all) ape (attend (j) 0 (let ((pos 3) (n 2) (out 1)) (+ pos (+ n out)))))",
    ):
        p_sh = shrdlu.parse_program(src_sh)
        assert shrdlu.check_program(p_sh) == []
        rep_sh = detranspile.verify_detranspiled(p_sh, x, simplify=False)
        assert rep_sh["exact"], f"[P1-4] Mode B shadow mismatch for {src_sh}:\n{rep_sh['code']}"

    # 3. [P1-5] `_has_branch_local_stateful` catches `if` (including depth >= 16 `if` ladder) wrapping stateful `let`
    ladder = "(let ((z (prefix-sum in))) (+ z 1))"
    for i in range(18):
        ladder = f"(if (= in {i + 10}) {i} {ladder})"
    p_ifl = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 100) (readout all) {ladder})")
    assert detranspile._has_branch_local_stateful(p_ifl.body[-1])
    rep_ifl = detranspile.verify_detranspiled(p_ifl, x, simplify=False)
    assert rep_ifl["exact"], f"[P1-5] deep if-ladder stateful let mismatch:\n{rep_ifl['code']}"

    # 4. [P1-6] Tokenizer fixes: (a) `(ref dense_vec in)`, (b) mixed str/int `vote`/`one-hot`, (c) sparse out-of-range key dropping
    words = ["a", "b", "c", "d"]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    for src_tok in (
        # (a) `(ref dense_vec in)` forces int token mode even with string literals present
        '(bgdn (n 4) (tokenizer "mock/t9") (out 20) (readout all) (if (= in "a") 99 (ref (vec 10 11 12 13) in)))',
        # (b) Mixed string literal + integer token targets in `vote` and `one-hot`
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (+ (vote (= in "a") (vec 0) 2.0) (vote (= in "b") (vec "c") 1.0)))',
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (vote (= in "a") (vec 0 "c") 2.0))',
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (if (= in "a") (one-hot 1) (one-hot "c")))',
        # (c) Sparse `one-hot` / `vote` drop out-of-range int keys (`< 0` or `>= vocab_size`)
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (argmax (one-hot (- in 1))))',
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (argmax (one-hot (+ in 3))))',
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (argmax (vote #t (vec -1) 2.0)))',
        '(bgdn (n 4) (tokenizer "mock/t9") (readout all) (argmax (vote #t (vec 4 -2) 2.0)))',
    ):
        p_t = shrdlu.parse_program(src_tok)
        rep_t = detranspile.verify_detranspiled(
            p_t, x, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=4, simplify=False
        )
        assert rep_t["exact"], f"[P1-6] tokenizer mismatch for {src_tok}:\n{rep_t['code']}"

    # 5. [P1-7] Coalesce nullable `int` defaults to `0.0` for `real`-valued attend/attend~/gather/lookup/lookup-last/prev-same/ref-dict
    for src_rd in (
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) -inf 1.5 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend~ (j) -inf 1.5 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend~ (j) -inf (real in) (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (gather (real in) 99 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (lookup in (real in) 99 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (lookup-last in (real in) 99 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (prev-same in (real in) (prev in)))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (define d (scan-dict 1 in (real in))) (ref d 99 (prev in)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (define c (count (= in 0))) (+ (ref (scan-dict 1 in (real in)) 99 (prev in)) (- c c)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (attend (j) 0 (gather (real in) 99 (prev in))))",
    ):
        p_rd = shrdlu.parse_program(src_rd)
        assert shrdlu.check_program(p_rd) == []
        rep_rd = detranspile.verify_detranspiled(p_rd, x, simplify=False)
        assert rep_rd["exact"], f"[P1-7] real default coercion mismatch for {src_rd}:\n{rep_rd['code']}"

    # 6. [P1-8] `_cumsum` on `(vec real)` masks `None -> 0.0` while `(vec int)` propagates `None`
    for src_cs in (
        "(bgdn (n 4) (in 4) (out 3) (readout all) (cumsum (vec (prev in) 1.5 2.0)))",
        "(bgdn (n 4) (in 4) (out 3) (readout all) (cumsum (vec 1 (prev in) 2)))",
    ):
        p_cs = shrdlu.parse_program(src_cs)
        rep_cs = detranspile.verify_detranspiled(p_cs, x, simplify=False)
        assert rep_cs["exact"], f"[P1-8] cumsum mismatch for {src_cs}:\n{rep_cs['code']}"

    # 7. [P1-9] `window-argmax` with `real` `k` AND `n`-derived `p` in `mode`/`hist`/`cdf`
    xf = torch.tensor([[0.1, 0.9, 0.4, 0.8], [0.5, 0.2, 0.7, 0.3]], dtype=torch.float64)
    for src_wa in (
        "(hybrid (n 4) val (out 4 none) (readout all) (window-argmax 2.5 x))",
        "(hybrid (n 4) val (out 4 none) (readout all) (window-argmax (if (< x 0.3) 0.5 2.5) x))",
    ):
        p_wa = shrdlu.parse_program(src_wa)
        assert shrdlu.check_program(p_wa) == []
        rep_wa = detranspile.verify_detranspiled(p_wa, xf, simplify=False)
        assert rep_wa["exact"], f"[P1-9] window-argmax real k mismatch for {src_wa}:\n{rep_wa['code']}"

    x_short = torch.tensor([[1, 2], [0, 1]], dtype=torch.long)
    for src_nd in (
        "(hybrid (n 4) (in 4) (out 10) (readout all) (define p (+ n 1)) (define s (scan-group (mod+ p) in)) (mode s))",
        "(hybrid (n 4) (in 4) (out 10) (readout all) (define p (+ (* n 2) 1)) (define s (scan-group (mod+ p) in)) (argmax (hist s)))",
        "(hybrid (n 4) (in 4) (out 10) (readout all) (define p (max (+ n 1) 2)) (define s (scan-group (mod+ p) in)) (argmax (cdf s)))",
    ):
        p_nd = shrdlu.parse_program(src_nd)
        assert shrdlu.check_program(p_nd) == []
        for x_use in (x, x_short):
            rep_nd = detranspile.verify_detranspiled(p_nd, x_use, simplify=False)
            assert rep_nd["exact"], f"[P1-9] n-derived p mismatch on T={x_use.shape[1]} for {src_nd}:\n{rep_nd['code']}"


def test_wave10a_transpile_correctness_and_perf(monkeypatch):
    """Wave 10A [P0-1, P0-2, P1-3, P1-5, P1-6, P2-9, Perf P2#1]: nullable real ops, real-target vote, sparse scan nonzero init, gather/lookup-last/prev-same real none, nullable scatter weights, soft_eq/lt w=0, verify_detranspiled single macro expansion."""
    x = torch.tensor([[0, 1, 2, 3, 1, 0], [2, 0, 3, 1, 2, 3]], dtype=torch.long)

    # 1. [P0-1] Parity of `none?`, `= 'none`, `<> 'none`, `<=`, `>=`, `between?`, `bin` on nullable `real` streams
    for src_nr in (
        "(bgdn (n 6) (in 4) (out 2) (readout all) (none? (+ (prev in 1) 0.5)))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (= (real (prev in 1)) 'none))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (<> (real (prev in 1)) 'none))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (<= (+ (prev in 1) 0.5) 2.0))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (>= (+ (prev in 1) 0.5) 1.0))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (between? 0.5 (+ (prev in 1) 0.5) 2.5))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (bin (+ (prev in 1) 0.5) (vec 0.0 1.5 2.5)))",
        "(bgdn (n 6) (in 4) (out 2) (readout all) (<= (if (= in 0) 'none 1.5) 2.0))",
    ):
        p_nr = shrdlu.parse_program(src_nr)
        assert shrdlu.check_program(p_nr) == []
        rep_nr = detranspile.verify_detranspiled(p_nr, x, simplify=False)
        assert rep_nr["exact"], f"[P0-1] nullable real comparison mismatch for {src_nr}:\n{rep_nr['code']}"

    # 2. [P0-2] `detranspile` rejects `(in? k dict)` and `(len dict)`
    for src_bad_d in (
        "(bgdn (n 6) (in 4) (out 2) (readout all) (define d (scan-dict 1 in in)) (in? in d))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (define d (scan-dict 1 in in)) (len d))",
    ):
        with pytest.raises(ValueError, match="requires vec"):
            detranspile.detranspile(shrdlu.parse_program(src_bad_d), simplify=False)

    # 3. [P1-3] Dense standalone `vote` and dense-scatter `vote` inside `+` (both normal & hoisted) with `real` targets
    for src_vr in (
        "(bgdn (n 6) (in 4) (out 4) (readout all) (vote #t (vec (+ (real in) 0.0) 1.5 2.00000001 -inf) 2.0))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (one-hot in) (vote #t (vec (+ (real in) 0.0) 1.5 2.00000001 -inf) 3.0)))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (one-hot in) (vote (= in 1) (vec (real (prev in 1)) 1.5 2.0) 2.5)))",
    ):
        p_vr = shrdlu.parse_program(src_vr)
        assert shrdlu.check_program(p_vr) == []
        rep_vr = detranspile.verify_detranspiled(p_vr, x, simplify=False)
        assert rep_vr["exact"], f"[P1-3] real-target dense vote mismatch for {src_vr}:\n{rep_vr['code']}"

    # 4. [P1-5] Sparse tokenizer `scan`/`scan~` with nonzero scalar `init` forces dense output and matches exactly
    words = [f"w{i}" for i in range(16)]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}
    for src_sc in (
        '(hybrid (n 6) (tokenizer "mock/t10") (readout all) (scan 0.5 (one-hot in) 1.0))',
        '(hybrid (n 6) (tokenizer "mock/t10") (readout all) (scan~ 0.5 (one-hot in) (real in)))',
        '(hybrid (n 6) (tokenizer "mock/t10") (readout all) (scan 0.5 (one-hot in) 0.0))',
    ):
        p_sc = shrdlu.parse_program(src_sc)
        rep_sc = detranspile.verify_detranspiled(
            p_sc, x, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=16, simplify=False
        )
        assert rep_sc["exact"], f"[P1-5] sparse scan nonzero init mismatch for {src_sc}:\n{rep_sc['code']}"

    # 5. [P1-6] Nullable `real` values masked to `0.0` in `gather` (stream + attend), `lookup-last`, `prev-same`,
    #    AND nullable weights in standalone & dense-scatter `+` `one-hot` / `vote`
    for src_p6 in (
        "(hybrid (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (gather r 0))",
        "(btga (n 6) (in 4) (out real) (readout all) bidirectional ape (define r (+ (prev in 1) 0.5)) (attend (j) 0 (gather r (at j pos))))",
        "(hybrid (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (lookup-last in r in))",
        "(btga (n 6) (in 4) (out real) (readout all) bidirectional ape (define r (+ (prev in 1) 0.5)) (lookup-last in r in))",
        "(hybrid (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (prev-same in r))",
        "(btga (n 6) (in 4) (out real) (readout all) bidirectional ape (define r (+ (prev in 1) 0.5)) (prev-same in r))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (one-hot 0) (* (one-hot in) (prev in 1))))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (* (one-hot in) (prev in 1)) (one-hot 0)))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (one-hot 0) (vote #t (vec 1 2) (prev in 1))))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (one-hot 0) (* (vote (= in 1) (vec 1 2) 2.0) (prev in 1))))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (vote (= in 1) (vec 1 2) (prev in 1)))",
    ):
        p_p6 = shrdlu.parse_program(src_p6)
        assert shrdlu.check_program(p_p6) == []
        rep_p6 = detranspile.verify_detranspiled(p_p6, x, simplify=False)
        assert rep_p6["exact"], f"[P1-6] mismatch for {src_p6}:\n{rep_p6['code']}"

    # 6. [P2-9] `_soft_eq` and `_soft_lt` guard `w == 0.0` and `w is None` without ZeroDivisionError
    for src_sw in (
        "(bgdn (n 6) (in 4) (out real) (readout all) (=~ in 1 0.0))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (=~ in 1 (prev in 1)))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (<~ in 1 0.0))",
        "(bgdn (n 6) (in 4) (out real) (readout all) (<~ in 1 (prev in 1)))",
    ):
        p_sw = shrdlu.parse_program(src_sw)
        assert shrdlu.check_program(p_sw) == []
        rep_sw = detranspile.verify_detranspiled(p_sw, x, simplify=False)
        assert rep_sw["exact"], f"[P2-9] soft_eq/soft_lt w=0/None mismatch for {src_sw}:\n{rep_sw['code']}"

    # 7. [Perf P2 #1] `verify_detranspiled` pre-expands macros ONCE across all batch chunks
    # B=16, T=8, V=50304 -> B * T * V = 6_438_912 > 4_000_000 -> b_chunk = 9 -> 2 chunks!
    orig_expand = shrdlu.expand_macros
    expand_calls = 0

    def _counting_expand(prog_in):
        nonlocal expand_calls
        expand_calls += 1
        return orig_expand(prog_in)

    monkeypatch.setattr(shrdlu, "expand_macros", _counting_expand)
    x_mc = torch.randint(0, 10, (16, 8), dtype=torch.long)
    p_mc = shrdlu.parse_program('(bgdn (n 8) (tokenizer "mock/mc") (readout all) (one-hot in))')
    rep_mc = detranspile.verify_detranspiled(
        p_mc,
        x_mc,
        decode_token=lambda i: f"t{i}",
        encode_token=lambda s: int(s[1:]),
        vocab_size=50304,
        simplify=False,
    )
    assert rep_mc["exact"]
    assert expand_calls == 1, f"Expected expand_macros to run once across multi-chunk verify, got {expand_calls}"


def test_wave11a_transpile_fixes():
    """Wave 11A [P0-1..5, P1-1, P1-5..8, P2-1..2]: comprehensive transpile correctness regressions."""
    import warnings
    from tga_algzoo.transpile.shrdlu_to_py import _uses_int_token_mode

    x = torch.tensor([[0, 1, 2, 3, 1, 0], [2, 0, 3, 1, 2, 3]], dtype=torch.long)
    words = [f"w{i}" for i in range(16)]
    t2i = {w: i for i, w in enumerate(words)}
    i2t = {i: w for i, w in enumerate(words)}

    # 1. [P0-1] `prefix-sum` & inline `scan` on `(vec int)` emit `int` lists (not `float`)
    for src_vi in (
        # Streaming mode (`bgdn`)
        "(bgdn (n 6) (in 4) (out 4) (readout all) (define ps (prefix-sum (vec in 1))) (ref ps 0))",
        # Array SSA mode (`hybrid` with `attend`)
        "(hybrid (n 6) (in 4) (out 4) (readout all) (define a (attend (j) 0 (at j in))) (define ps (prefix-sum (vec in a))) (ref ps 0))",
        # Inline `scan` inside `attend` (dependent on `j`)
        "(hybrid (n 6) (in 4) (out 4) (readout all) (attend (j) 0 (ref (scan 1 (vec (at j in) in)) 0)))",
    ):
        p_vi = shrdlu.parse_program(src_vi)
        assert shrdlu.check_program(p_vi) == []
        code_vi = detranspile.detranspile(p_vi, simplify=False)
        fn_body_vi = code_vi.split("def run(")[1]
        assert "[0.0]" not in fn_body_vi, f"[P0-1] Expected int list init (not [0.0]) for {src_vi}:\n{code_vi}"
        fn_vi = detranspile.exec_detranspiled(code_vi)
        res_vi = fn_vi([0, 1, 2, 3, 1, 0])
        assert all(type(v) is int for v in res_vi), f"[P0-1] Expected int outputs, got {res_vi}"
        rep_vi = detranspile.verify_detranspiled(p_vi, x, simplify=False)
        assert rep_vi["exact"], f"[P0-1] mismatch for {src_vi}:\n{rep_vi['code']}"

    # 2. [P0-2] `_svec_argmax` / `_svec_argmin` return int `0` (not `str`) on empty `{}` in `int_token_mode`
    for op_arg in ("argmax", "argmin"):
        src_em = (
            f'(hybrid (n 6) (tokenizer "mock/t11") (readout all) '
            f'(define k (+ in 1)) '
            f'({op_arg} (vote (= k 999) (vec "w1"))))'
        )
        p_em = shrdlu.parse_program(src_em)
        assert _uses_int_token_mode(p_em)
        rep_em = detranspile.verify_detranspiled(
            p_em, x, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=16, simplify=False
        )
        assert rep_em["exact"], f"[P0-2] {op_arg} empty sparse dict failed:\n{rep_em['code']}"
        # Even if caller manually injects _DECODE_TOKEN into globals, int_mode=True returns int 0!
        fn_em = detranspile.exec_detranspiled(rep_em["code"])
        fn_em.__globals__["_VOCAB_SIZE"] = 16
        fn_em.__globals__["_ENCODE_TOKEN"] = lambda s: t2i[s]
        fn_em.__globals__["_DECODE_TOKEN"] = lambda i: i2t[i]
        out_em = fn_em([0, 1, 2, 3, 1, 0])
        assert all(type(v) is int and v == 0 for v in out_em), f"[P0-2] Expected int 0s, got {out_em}"

    # 3. [P0-3] `_uses_int_token_mode` detects numeric/ordering/dict-arithmetic ops on tokens
    int_mode_cases = [
        '(bgdn (n 6) (tokenizer "mock/t11") (out real) (readout all) (define _f (= in "w1")) (dot (window 2 in) (vec 1 2)))',
        '(bgdn (n 6) (tokenizer "mock/t11") (out real) (readout all) (define _f (= in "w1")) (ref (cumsum (window 2 in)) 1))',
        '(hybrid (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (max-of in))',
        '(hybrid (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (argmax-of in "w2"))',
        '(hybrid (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (window-argmax 3 in))',
        '(hybrid (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (attend (j) (at j in) (at j in)))',
        '(bgdn (n 6) (tokenizer "mock/t11") (out 2) (readout all) (define _f (= in "w1")) (argmax (vec in "w2")))',
        '(bgdn (n 6) (tokenizer "mock/t11") (out 2) (readout all) (define _f (= in "w1")) (argmin (vec in "w2")))',
        '(bgdn (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (define d (scan-dict 1 in in \'add)) (ref d in))',
        '(bgdn (n 6) (tokenizer "mock/t11") (out real) (readout all) (define _f (= in "w1")) (define d (scan-dict 0.5 in in)) (ref d in))',
        '(bgdn (n 6) (tokenizer "mock/t11") (readout all) (define _f (= in "w1")) (define d (scan-dict -1 in in)) (ref d in))',
    ]
    for src_im in int_mode_cases:
        p_im = shrdlu.parse_program(src_im)
        assert shrdlu.check_program(p_im, vocab_size=16) == []
        assert _uses_int_token_mode(p_im), f"[P0-3] Expected int_token_mode=True for:\n{src_im}"
        rep_im = detranspile.verify_detranspiled(
            p_im, x, decode_token=lambda i: i2t[i], encode_token=lambda s: t2i[s], vocab_size=16, simplify=False
        )
        assert rep_im["exact"], f"[P0-3] verification failed for {src_im}:\n{rep_im['code']}"

    # Non-arithmetic string-mode programs still stay in string token mode
    for src_sm in (
        '(hybrid (n 6) (tokenizer "mock/t11") (readout all) (attend (j) (if (= (at j in) "w1") 0 -inf) (at j in)))',
        '(bgdn (n 6) (tokenizer "mock/t11") (readout all) (define d (scan-dict 1 in "w1")) (ref d in))',
    ):
        p_sm = shrdlu.parse_program(src_sm)
        assert not _uses_int_token_mode(p_sm), f"[P0-3] Expected string token mode for:\n{src_sm}"

    # 4. [P0-4] `window` on nullable `real` coalesces `None -> 0.0` in streaming, SSA, and inline `attend`
    for src_wr in (
        "(bgdn (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (+ (window 3 r)))",
        "(hybrid (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (define _a (attend (j) 0 (at j in))) (+ (window 3 r)))",
        "(hybrid (n 6) (in 4) (out real) (readout all) (define r (+ (prev in 1) 0.5)) (attend (j) 0 (+ (window 3 (+ r (at j in))))))",
    ):
        p_wr = shrdlu.parse_program(src_wr)
        assert shrdlu.check_program(p_wr) == []
        rep_wr = detranspile.verify_detranspiled(p_wr, x, simplify=False)
        assert rep_wr["exact"], f"[P0-4] window on nullable real failed for {src_wr}:\n{rep_wr['code']}"

    # 5. [P0-5] `bool -> int` promotion in `if`, `cumsum`, `abs`
    for src_bi in (
        "(bgdn (n 6) (in 4) (out 4) (readout all) (define vm (if (= in 0) (vec (= in 0) (= in 1)) (vec in (+ in 1)))) (+ vm))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (define cs (cumsum (vec (= in 0) (= in 1) (= in 2)))) (ref cs 2))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (abs (= in 1)))",
        "(bgdn (n 6) (in 4) (out 4) (readout all) (+ (abs (vec (= in 0) (= in 1)))))",
    ):
        p_bi = shrdlu.parse_program(src_bi)
        assert shrdlu.check_program(p_bi) == []
        rep_bi = detranspile.verify_detranspiled(p_bi, x, simplify=False)
        assert rep_bi["exact"], f"[P0-5] bool->int promotion failed for {src_bi}:\n{rep_bi['code']}"
        fn_bi = detranspile.exec_detranspiled(rep_bi["code"])
        out_bi = fn_bi([0, 1, 2, 3, 1, 0])
        assert all(type(v) is int for v in out_bi), f"[P0-5] Expected int results for {src_bi}, got {out_bi}"

    # 6. [P1-1] `emit_scalar_at` `gather` respects local `vec-of` shadowing
    src_gsh = (
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape "
        "(define v (+ in 10)) "
        "(attend (j) 0 (+ (vec-of (v 3) (gather v (at j pos))))))"
    )
    p_gsh = shrdlu.parse_program(src_gsh)
    assert shrdlu.check_program(p_gsh) == []
    rep_gsh = detranspile.verify_detranspiled(p_gsh, x, simplify=False)
    assert rep_gsh["exact"], f"[P1-1] gather local vec-of shadowing failed:\n{rep_gsh['code']}"

    # 7. [P1-5] `_dot` on all-`None` `(vec real)` returns `0.0` (not `None`)
    src_dot_nr = (
        "(bgdn (n 6) (in 4) (out real) (readout all) "
        "(define vr (+ (prev (vec in in) 1) 0.5)) "
        "(dot vr (vec 1 2)))"
    )
    p_dot_nr = shrdlu.parse_program(src_dot_nr)
    assert shrdlu.check_program(p_dot_nr) == []
    rep_dot_nr = detranspile.verify_detranspiled(p_dot_nr, x, simplify=False)
    assert rep_dot_nr["exact"], f"[P1-5] _dot all-None (vec real) failed:\n{rep_dot_nr['code']}"
    assert "_dot(" in rep_dot_nr["code"] and "real=True" in rep_dot_nr["code"]
    fn_dot_nr = detranspile.exec_detranspiled(rep_dot_nr["code"])
    out_dot_nr = fn_dot_nr([0, 1, 2, 3, 1, 0])
    assert out_dot_nr[0] == 0.0 and type(out_dot_nr[0]) is float, f"[P1-5] Expected 0.0 at t=0, got {out_dot_nr}"

    # 8. [P1-6] `argmax-of` on `(vec int)` marked nullable (handles all-`-inf` scores cleanly)
    src_amv = (
        "(hybrid (n 6) (in 4) (out 4) (readout all) "
        "(define mv (argmax-of (if (= in 9) 1.0 -inf) (vec in (+ in 1)))) "
        "(+ (ref mv 0) 1))"
    )
    p_amv = shrdlu.parse_program(src_amv)
    assert shrdlu.check_program(p_amv) == []
    rep_amv = detranspile.verify_detranspiled(p_amv, x, simplify=False)
    assert rep_amv["exact"], f"[P1-6] argmax-of (vec int) nullability failed:\n{rep_amv['code']}"

    # 9. [P1-7] `emit_scalar_at` dependent macro fallback preserves hygiene when `pos`/`n`/`out` are shadowed
    for src_sh in (
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (define pos 0) (define n 99) (attend (j) 0 (count (= (at j in) in))))",
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (define pos 99) (attend (j) 0 (prev-same in (at j in) 0)))",
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (define out 99) (attend (j) 0 (argmax (vote (= (at j in) in) (vec in)))))",
    ):
        p_sh = shrdlu.parse_program(src_sh)
        assert shrdlu.check_program(p_sh) == []
        rep_sh = detranspile.verify_detranspiled(p_sh, x, simplify=False)
        assert rep_sh["exact"], f"[P1-7] shadowed pos/n/out dependent macro failed for {src_sh}:\n{rep_sh['code']}"

    # 10. [P1-8] `(gather arr (cur-pos))` & `(gather arr pos)` on nullable `real` with `simplify=False` preserve `None`
    for src_gc in (
        "(hybrid (n 6) (in 4) (out 2) (readout all) (define r (+ (prev in 1) 0.5)) (none? (gather r (cur-pos))))",
        "(btga (n 6) (in 4) (out 2) (readout all) bidirectional ape (define r (+ (prev in 1) 0.5)) (none? (gather r pos)))",
        "(btga (n 6) (in 4) (out 2) (readout all) bidirectional ape (define r (+ (prev in 1) 0.5)) (attend (j) 0 (if (none? (gather r (cur-pos))) 1 0)))",
    ):
        p_gc = shrdlu.parse_program(src_gc)
        assert shrdlu.check_program(p_gc) == []
        rep_gc = detranspile.verify_detranspiled(p_gc, x, simplify=False)
        assert rep_gc["exact"], f"[P1-8] gather cur-pos nullable real failed for {src_gc}:\n{rep_gc['code']}"

    # 11. [P2-1] Dense `one-hot` with `real` token uses `math.isclose`
    src_ohr = "(bgdn (n 6) (in 4) (out 4) (readout all) (one-hot (+ (real in) 1e-8) 4))"
    p_ohr = shrdlu.parse_program(src_ohr)
    assert shrdlu.check_program(p_ohr) == []
    rep_ohr = detranspile.verify_detranspiled(p_ohr, x, simplify=False)
    assert rep_ohr["exact"], f"[P2-1] dense one-hot real isclose failed:\n{rep_ohr['code']}"
    assert "math.isclose" in rep_ohr["code"]

    # 12. [P2-2] `none?`, `= 'none`, `<> 'none` on literal int/real emit `False`/`True` without Python 3.13 `SyntaxWarning`
    src_lit_none = (
        "(bgdn (n 6) (in 4) (out 2) (readout all) "
        "(or (or (none? 1) (= 1 'none)) (not (<> 1.5 'none))))"
    )
    p_ln = shrdlu.parse_program(src_lit_none)
    assert shrdlu.check_program(p_ln) == []
    code_ln = detranspile.detranspile(p_ln, simplify=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compile(code_ln, "<test_p2_2>", "exec")
    syn_warns = [w for w in caught if issubclass(w.category, SyntaxWarning)]
    assert not syn_warns, f"[P2-2] Unexpected SyntaxWarning(s): {syn_warns}\n{code_ln}"
    rep_ln = detranspile.verify_detranspiled(p_ln, x, simplify=False)
    assert rep_ln["exact"], f"[P2-2] literal none check mismatch:\n{rep_ln['code']}"














