"""Comprehensive tests for shrdlu v4 (`tga_algzoo/shrdlu.py` & `tga_algzoo/shrdlu_opt.py`).

Tests:
1. Every standalone program in `docs/shrdlu.md` parses, typechecks cleanly, formats, and round-trips.
2. Exact symbolic execution of all tasks in `TASK_REGISTRY` against `tga_algzoo/tasks.py` ground truth.
3. Realistic LM circuit fragment (including large-vocab fast paths, mock tokenizer, decaying dict, holes).
4. All Round 1–3 static legality checks, type errors, `'none` sentinel rules, `scan-dict` modes,
   `d4-mul`/`mod+` group scans, `paired?`, `case`, `if~`, `attend~`, and `shrdlu_opt` passes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.shrdlu import opt as shrdlu_opt
from tga_algzoo.models import tasks


# --- 1. Doc round-trip ---------------------------------------------------------------------------

def test_doc_examples_parse_check_and_roundtrip():
    """Every standalone program in docs/shrdlu.md parses, checks with 0 issues, and round-trips."""
    doc = (Path(__file__).parent.parent / "docs" / "shrdlu.md").read_text()
    blocks = re.findall(r"```scheme\n(.*?)```", doc, re.DOTALL)
    parsed = 0
    for blk in blocks:
        first = blk.strip().split()[0].lstrip("(")
        if first not in shrdlu.ARCHES or "body ..." in blk:
            continue
        prog = shrdlu.parse_program(blk)
        issues = shrdlu.check_program(prog, vocab_size=1024 if prog.tokenizer else None)
        assert issues == [], f"Issues in doc block:\n{blk}\n-> {issues}"
        fmt = shrdlu.format_program(prog)
        prog2 = shrdlu.parse_program(fmt)
        assert shrdlu.format_program(prog2) == fmt
        parsed += 1
    assert parsed >= 18


# --- 2. All TASK_REGISTRY tasks verified exactly against tasks.py --------------------------------

TASK_PROGRAMS: list[tuple[str, int, int | None, str]] = [
    ("prefix_parity", 8, 2, "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"),
    ("prefix_count", 8, 2, "(hybrid (n 8) (in 2) (out 9) (readout all) (prefix-count (= in 1)))"),
    ("flip_flop", 8, 8, "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))"),
    ("since_zero", 8, 4, "(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))"),
    (
        "dyck",
        8,
        2,
        """(hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
          (define d (prefix-sum (if (= in 0) 1 -1)))
          (cond ((prefix-any? (< d 0)) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))""",
    ),
    (
        "dyck2",
        8,
        4,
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
        "bracket_match",
        8,
        6,
        """(hybrid (n 8) (in 6) (out 2 none) (readout all)
          (define opens (< in 4))
          (define kind (if opens (div in 2) (- in 4)))
          (define pay (% in 2))
          (define d (prefix-sum (if opens 1 -1)))
          (define stk-k (scan-dict 1 (if opens (- d 1) 'none) kind))
          (define stk-p (scan-dict 1 (if opens (- d 1) 'none) pay))
          (define top-k (ref stk-k d 'none))
          (define top-p (ref stk-p d 'none))
          (define bad (and (not opens) (or (< d 0) (<> top-k kind))))
          (define ok (and (not opens) (and (not (prefix-any? bad)) (= top-k kind))))
          (if ok top-p 'none))""",
    ),
    (
        "kv_overwrite",
        13,
        8,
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
    ("count_prev", 6, 4, "(btga (n 6) (in 4) (out 6) (readout all) ape (- (count-of in) 1))"),
    ("argoutlier", 6, None, "(btga (n 6) val (out 6) (readout last) bidirectional ape (-> x (- (mean x)) (abs) (argmax-of pos)))"),
    ("2nd_argmax", 8, None, "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 2 x))"),
    ("argmedian", 7, None, "(btga (n 7) val (out 7) (readout last) bidirectional ape (attend (j) (if (= (at j (rank x)) (div n 2)) 0 -inf) (at j pos)))"),
    (
        "median",
        6,
        None,
        """(btga (n 6) val (out real) (readout last) bidirectional ape
          (define rk (rank x))
          (define lo (attend (j) (if (= (at j rk) (div (- n 1) 2)) 0 -inf) (at j x)))
          (define hi (attend (j) (if (= (at j rk) (div n 2)) 0 -inf) (at j x)))
          (/ (+ lo hi) 2))""",
    ),
    ("window_argmax", 8, None, "(btga (n 8) val (out 8) (readout all) bidirectional ape (window-argmax 3 x))"),
    ("reverse", 6, 6, "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))"),
    ("hop2", 8, 8, "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 2 pos in))"),
    ("hop4", 8, 8, "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 4 pos in))"),
    ("hop8", 8, 8, "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 8 pos in))"),
    ("sort", 6, 6, "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (bin pos (* (cdf in) n)))"),
    ("argsort", 6, None, "(btga (n 6) val (out 6) (readout all) bidirectional ape (lookup (rank x) pos pos))"),
    ("modadd", 2, 17, "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))"),
    ("majority", 7, 2, "(btga (n 7) (in 2) (out 2) (readout last) bidirectional ape (> (* (count (= in 1)) 2) n))"),
    (
        "count_distinct",
        6,
        6,
        """(bgdn (n 6) (in 6) (out 7) (readout last)
          (define seen (scan-dict 1 (prev in) #t))
          (prefix-count (not (ref seen in #f))))""",
    ),
    ("rotate", 6, 6, "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (% (+ pos (gather in 0)) n)))"),
    ("rank", 6, None, "(btga (n 6) val (out 6) (readout all) bidirectional ape (rank x))"),
    ("greater_before", 6, None, "(btga (n 6) val (out 6) (readout all) ape (rank (- x)))"),
    (
        "inversions",
        6,
        None,
        """(btga (n 6) val (out 16) (readout last) bidirectional ape
          (define gb (int (* (attend (j) 0 (if (and (< (at j pos) pos) (< x (at j x))) 1.0 0.0)) n)))
          (int (sum gb)))""",
    ),
    ("prev_same", 6, 4, "(btga (n 6) (in 4) (out 6 none) (readout all) bidirectional ape (prev-same in pos 'none))"),
    (
        "position_of",
        6,
        6,
        "(btga (n 6) (in 6) (out 6 none) (readout all) bidirectional ape (lookup in pos pos 'none))",
    ),
    (
        "nearest_smaller",
        6,
        None,
        """(btga (n 6) val (out 6 none) (readout all) bidirectional ape
          (attend (j) (if (and (< (at j pos) pos) (< (at j x) x)) (at j pos) -inf) (at j pos) 'none))""",
    ),
    (
        "kth_one",
        6,
        2,
        """(btga (n 6) (in 2) (out 6 none) (readout all) bidirectional ape
          (define c (int (* (attend (j) 0 (if (and (<= (at j pos) pos) (= (at j in) 1)) 1.0 0.0)) n)))
          (attend (j) (if (and (= (at j in) 1) (= (at j c) (+ pos 1))) (at j pos) -inf) (at j pos) 'none))""",
    ),
    (
        "longest_cycle",
        6,
        6,
        """(btga (n 6) (in 6) (out 6) (readout last) bidirectional ape
          (define hits (vec-of (k 6) (if (= (ptr-hop (+ k 1) pos in) pos) 1.0 0.0)))
          (max-of (argmax hits)))""",
    ),
]


@pytest.mark.parametrize("task_name,seq_len,vocab,src", TASK_PROGRAMS, ids=[t[0] for t in TASK_PROGRAMS])
def test_task_exact_match(task_name, seq_len, vocab, src):
    prog = shrdlu.parse_program(src)
    issues = shrdlu.check_program(prog)
    assert issues == [], f"{task_name}: check issues {issues}"

    gen = torch.Generator().manual_seed(42)
    x, y = tasks.sample_batch(task_name, seq_len, 64, generator=gen, input_range=vocab)
    ev = shrdlu.eval_program(prog, x)
    if prog.out_kind == "real":
        assert torch.allclose(ev.preds, y.to(ev.preds.dtype), atol=1e-5), f"{task_name} mismatch"
    else:
        assert torch.equal(ev.preds, y.to(torch.long)), (
            f"{task_name} mismatch:\npred={ev.preds[:4]}\ntrue={y[:4]}"
        )


# --- 3. LM circuit fragment with mock tokenizer & large-vocab fast path --------------------------

def test_lm_circuit_fragment_eval():
    vocab_words = [".", " of", " the", " same", " first", " for", " course", "course", " a", " ", "cat", "sat"]
    tok_to_id = {w: i for i, w in enumerate(vocab_words)}
    V = 4096  # large enough to verify fast vectorized one-hot & vote scatter

    src = """(hybrid (n 16) (tokenizer "mock/demo") (readout all)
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

    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog, vocab_size=V) == []
    seq = torch.tensor(
        [[tok_to_id[w] for w in ["cat", ".", " of", " the", " ", " for", "cat", "sat"]]],
        dtype=torch.long,
    )
    ev = shrdlu.eval_program(prog, seq, encode_token=lambda s: tok_to_id[s], vocab_size=V)
    assert ev.logits is not None and ev.logits.shape == (1, 8, V)
    # At t=3 (" of" " the"), " same" and " first" should get +0.3 boost from ngram?
    assert float(ev.logits[0, 3, tok_to_id[" same"]]) == pytest.approx(0.3, abs=1e-5)
    # At t=5 (" for"), " course" gets +0.2 boost
    assert float(ev.logits[0, 5, tok_to_id[" course"]]) == pytest.approx(0.2, abs=1e-5)
    # At t=4 (" "), confidence scale 0.55 applied
    assert float(ev.logits[0, 4, tok_to_id[" "]]) < 0.0


# --- 4. Edge cases, legality checks, scan-dict modes, d4-mul, paired?, case, shrdlu_opt ---------

@pytest.mark.parametrize(
    "bad_src",
    [
        "(hybrid (n 4) (in 4) (out 4) (readout all) causal in)",            # removed flag
        "(hybrid (n 4) (in 4) (out 4) (readout all) nope in)",              # removed flag
        "(hybrid (n 4) (in 4) (out 4) (readout all) bidirectional in)",     # forbidden on hybrid
        "(bgdn (n 4) (in 4) (out 4) (readout all) ape in)",                 # forbidden on bgdn
        "(btga (n 4) (in 4) (out 4) (readout all) (scan 1 in))",            # scan forbidden on btga
        "(bgdn (n 4) (in 4) (out 4) (readout all) (mean in))",              # attend forbidden on bgdn
        "(btga (n 4) (in 4) (out 4) (readout all) pos)",                    # pos unbound without ape
        "(btga (n 4) (in 4) (out 4) (readout all) (cur-pos))",              # cur-pos illegal on NoPE btga
        "(btga (n 4) (in 4) (out 4) (readout all) (prev in))",              # prev illegal on NoPE btga
        "(btga (n 4) (in 4) (out 4) (readout all) ape (attend (j) 0 j))",   # opaque j used bare
        "(hybrid (n 4) val (out 4) (readout last) (kth-largest 2 x))",      # kth-largest requires bidirectional
        "(btga (n 4) (in 4) (out 4) (readout all) ape (+ in in in))",       # variadic + forbidden
        "(btga (n 4) (in 4) (out 4) (readout all) ape (< in in in))",       # variadic < forbidden
        "(btga (n 4) (in 4) (out 4) (readout all) ape (cond ((= in 0) 1)))",# cond missing else
        "(btga (n 4) (in 4) (out 4) (readout all) ape (case in (0 1)))",    # case missing else
        "(btga (n 4) (in 4) (out 4) (readout all) ape (attend (j) 'none (at j in)))",  # 'none in score
    ],
)
def test_static_rejections(bad_src):
    try:
        prog = shrdlu.parse_program(bad_src)
    except SyntaxError:
        return
    issues = shrdlu.check_program(prog)
    assert issues, f"Expected error for:\n{bad_src}"


def test_none_rules_and_composite_dict_and_flip_mode():
    # `'none` order comparisons return `#f`; `<=`/`>=`/`between?` are `'none`-safe
    src_none = """(hybrid (n 4) (in 4) (out 2) (readout all)
      (define p (prev in))
      (or (<= p 10) (or (>= p -10) (between? -10 p 10))))"""
    ev = shrdlu.eval_program(shrdlu.parse_program(src_none), torch.tensor([[1, 2, 3, 0]]))
    assert ev.preds[0, 0].item() == 0  # at t=0, p is 'none -> all order comparisons #f!
    assert ev.preds[0, 1].item() == 1  # at t=1, p=1 -> #t

    # Composite vec key skips writes when any coordinate is `'none`, and `'flip` toggles 0 <-> 1
    src_flip = """(bgdn (n 6) (in 4) (out real) (readout all)
      (define k (vec (prev in) in))
      (define d (scan-dict 1 k 0.5 'flip))
      (ref d k))"""
    p_flip = shrdlu.parse_program(src_flip)
    assert shrdlu.check_program(p_flip) == []
    # pairs: t=0 ('none, 1) skip; t=1 (1,2) -> 1; t=2 (2,1) -> 1; t=3 (1,2) -> 0; t=4 (2,1) -> 0; t=5 (1,2) -> 1
    x = torch.tensor([[1, 2, 1, 2, 1, 2]])
    ev_f = shrdlu.eval_program(p_flip, x)
    assert torch.allclose(ev_f.preds[0], torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float64))

    # `scan-dict` decay=0 resets BEFORE step t's write
    src_rst = """(bgdn (n 5) (in 4) (out 4 none) (readout all)
      (define d (scan-dict (if (= in 0) 0 1) 1 in))
      (ref d 1 'none))"""
    ev_r = shrdlu.eval_program(shrdlu.parse_program(src_rst), torch.tensor([[2, 3, 0, 1, 2]]))
    assert ev_r.preds[0].tolist() == [2, 3, 0, 1, 2]


def test_paired_case_d4_and_shrdlu_opt():
    # paired? + case + d4-mul
    src = """(hybrid (n 4) (in 8) (out 8) (readout all)
      (define g (scan-group d4-mul in))
      (define m (paired? (vec 0 2) (vec 1 3) in (prev in)))
      (case (if m 1 0) (1 g) ((vec 0) (% g 4)) (else 0)))"""
    p = shrdlu.parse_program(src)
    assert shrdlu.check_program(p) == []
    ev = shrdlu.eval_program(p, torch.tensor([[1, 0, 3, 2]]))
    assert ev.preds.shape == (1, 4)

    # shrdlu_opt: constant folding, dedup, dead-binding pruning, hole preservation, linter
    raw = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (define a (+ in 0))
      (define b (+ in 0))
      (define L0 (* in 1))
      (define h (? (from a) (type (int 4))))
      (gather b pos))"""
    pr = shrdlu.parse_program(raw)
    lint = shrdlu_opt.lint_shrdlu(pr)
    assert any("L0" in msg for msg in lint)
    assert any("unused" in msg for msg in lint)

    simp = shrdlu_opt.simplify_shrdlu(pr)
    assert len(simp.body) == 2  # only `a` (kept) and final `a`!
    assert shrdlu.format_expr(simp.body[-1]) == "a"
