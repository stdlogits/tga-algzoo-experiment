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


def test_scan_dict_add_int_and_one_hot_regression():
    """`'add`-mode integer `scan-dict` keeps `torch.long` dtype and feeds `one-hot` cleanly."""
    src = """(bgdn (n 5) (in 4) (out 4) (readout all)
      (define d (scan-dict 1 in 1 'add))
      (define c (ref d in))
      (one-hot c))"""
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []
    x = torch.tensor([[1, 2, 1, 1, 0], [3, 3, 2, 3, 2]], dtype=torch.long)
    ev = shrdlu.eval_program(prog, x)
    assert ev.env["c"].kind == "int"
    assert ev.env["c"].data.dtype == torch.long
    # Expected cumulative occurrence counts of current token:
    # row 0: [1, 1, 2, 3, 1]; row 1: [1, 2, 1, 3, 2]
    expected_c = torch.tensor([[1, 1, 2, 3, 1], [1, 2, 1, 3, 2]], dtype=torch.long)
    assert torch.equal(ev.env["c"].data, expected_c)
    assert ev.logits is not None and ev.logits.shape == (2, 5, 4)
    assert torch.equal(ev.logits.argmax(dim=-1), expected_c)

    # Also verify `'add`-mode `vec` of `int` preserves `torch.long`
    src_v = """(bgdn (n 4) (in 3) (out 3) (readout all)
      (define dv (scan-dict 1 in (vec 1 2 0) 'add))
      (define rv (ref dv in))
      (ref rv 0))"""
    pv = shrdlu.parse_program(src_v)
    assert shrdlu.check_program(pv) == []
    xv = torch.tensor([[0, 1, 0, 0]], dtype=torch.long)
    ev_v = shrdlu.eval_program(pv, xv)
    assert ev_v.env["rv"].data.dtype == torch.long
    assert ev_v.preds.tolist() == [[1, 1, 2, 3]]


def test_vec_of_fast_in_set_clamped_none_and_oob_regression():
    """Clamped `'none` and out-of-range targets in Pattern 2 `(vec-of (i C) (if (in? i t) hi lo))` must not clobber 0 or C-1."""
    src = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (define t (vec (if (= in 0) 0 'none) 'none (if (= in 0) 3 2) 99))
      (vec-of (i 4) (if (in? i t) 1.0 0.0)))"""
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []
    x = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    ev = shrdlu.eval_program(prog, x)
    assert ev.logits is not None
    # At pos 0 and 3 (`in == 0`): targets = [0, 'none, 3, 99] -> classes {0, 3} must be 1.0!
    assert ev.logits[0, 0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert ev.logits[0, 3].tolist() == [1.0, 0.0, 0.0, 1.0]
    # At pos 1 and 2 (`in != 0`): targets = ['none, 'none, 2, 99] -> ONLY class {2} is 1.0!
    assert ev.logits[0, 1].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert ev.logits[0, 2].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_attend_grid_alignment_if_soft_cmp_ref_and_none_vec():
    """Grid alignment inside `attend`/`attend~` handles `if~`, `=~`/`<~` width, `ref` 3D/4D, and `(= vec4d 'none)`."""
    x = torch.tensor([[0, 1, 2, 1], [2, 2, 0, 1]], dtype=torch.long)

    # 1. `if~` with grid gate and non-grid branches (both scalar and vec)
    p_if = shrdlu.parse_program("""(btga (n 4) (in 3) (out 3) (readout all) bidirectional ape
      (define w (real (+ in 1)))
      (define oh (one-hot in))
      (define s1 (attend~ (j) (if~ (=~ (at j in) in 1.0) w 0.0) (if~ (=~ (at j in) in 1.0) 2.0 0.0)))
      (define v1 (attend~ (j) (if~ (=~ (at j in) in w) 1.0 0.0) (if~ (<~ (at j pos) pos w) oh (vec 0.0 0.0 0.0))))
      (+ v1 s1))""")
    assert shrdlu.check_program(p_if) == []
    ev_if = shrdlu.eval_program(p_if, x)
    assert ev_if.logits is not None and ev_if.logits.shape == (2, 4, 3)

    # 2. `=~` / `<~` where width `w` is on the grid while `a, b` are non-grid
    p_w = shrdlu.parse_program("""(btga (n 4) (in 3) (out 3) (readout all) bidirectional ape
      (define r (attend~ (j) (=~ in 1 (real (+ (at j in) 1))) (<~ in 2 (real (+ (at j pos) 1)))))
      (vec-of (i 3) (+ r (real i))))""")
    assert shrdlu.check_program(p_w) == []
    ev_w = shrdlu.eval_program(p_w, x)
    assert ev_w.logits is not None and ev_w.logits.shape == (2, 4, 3)

    # 3. `ref` on 3D non-grid `vec` indexed by 3D grid `k_idx` AND 4D grid `vec` indexed by 2D `k_idx`
    p_ref = shrdlu.parse_program("""(btga (n 4) (in 3) (out 3) (readout all) bidirectional ape
      (define oh (one-hot in))
      (define a1 (attend (j) (ref oh (at j in)) (at j in) 0))
      (define a2 (attend (j) (ref (at j oh) in) (at j in) 0))
      (one-hot (if (= a1 a2) a1 0)))""")
    assert shrdlu.check_program(p_ref) == []
    ev_ref = shrdlu.eval_program(p_ref, x)
    assert ev_ref.logits is not None and ev_ref.logits.shape == (2, 4, 3)
    assert torch.equal(ev_ref.env["a1"].data, ev_ref.env["a2"].data)

    # 4. `(= a 'none)` where `a` is a 4D grid `vec` inside `attend`
    p_nv = shrdlu.parse_program("""(btga (n 4) (in 3) (out 3) (readout all) bidirectional ape
      (define oh (one-hot in))
      (attend (j) (if (= (at j oh) 'none) -inf (real (at j pos))) (at j in) 0))""")
    assert shrdlu.check_program(p_nv) == []
    ev_nv = shrdlu.eval_program(p_nv, x)
    assert ev_nv.preds.tolist() == [[1, 1, 1, 1], [1, 1, 1, 1]]


def test_shrdlu_opt_float_folding_canonical_key_and_shadowing_dedup():
    """`simplify_shrdlu` preserves float types, distinguishes `1` vs `1.0`, and handles shadowed `define`s."""
    # 1. `_canonical_key` distinguishes int vs float vs bool
    assert shrdlu_opt._canonical_key(1) != shrdlu_opt._canonical_key(1.0)
    assert shrdlu_opt._canonical_key(0) != shrdlu_opt._canonical_key(0.0)
    assert shrdlu_opt._canonical_key(True) != shrdlu_opt._canonical_key(1)

    # 2. Constant folding keeps float types so `check_program` on `attend~`/`scan-dict~` never breaks
    src_f = """(hybrid (n 4) (in 4) (out 4) (readout all)
      (define decay (+ 0.5 0.5))
      (define negf (- 2.0))
      (define subf (- 5.0 2.0))
      (define mulf (* 2.0 3.0))
      (define keep_real (+ in 0.0))
      (define keep_mul (* in 1.0))
      (define keep_div (/ in 1))
      (define d (scan-dict~ decay in (+ keep_real (+ keep_mul (+ keep_div (+ negf (+ subf mulf)))))))
      (vec-of (i 4) (ref d i)))"""
    pf = shrdlu.parse_program(src_f)
    assert shrdlu.check_program(pf) == []
    sf = shrdlu_opt.simplify_shrdlu(pf)
    assert shrdlu.check_program(sf) == []
    x = torch.tensor([[0, 1, 2, 1], [3, 2, 1, 0]], dtype=torch.long)
    assert torch.allclose(shrdlu.eval_program(pf, x).logits, shrdlu.eval_program(sf, x).logits, atol=1e-6)

    # Distinct int vs float bindings must not be deduplicated into one another
    src_if_k = """(hybrid (n 4) (in 4) (out 4) (readout all)
      (define a 1)
      (define b 1.0)
      (define d (scan-dict~ b in (real a)))
      (vec-of (i 4) (ref d i)))"""
    pik = shrdlu.parse_program(src_if_k)
    assert shrdlu.check_program(pik) == []
    sik = shrdlu_opt.simplify_shrdlu(pik)
    assert shrdlu.check_program(sik) == []

    # 3. `dedup_bindings` preserves exact semantics across ALL shadowed-`define` patterns
    shadow_cases = [
        # Case A: expr references a name that gets shadowed later
        """(hybrid (n 4) (in 4) (out 16) (readout all)
          (define x (+ in 1))
          (define y (+ x 2))
          (define x (+ in 3))
          (define z (+ x 2))
          (+ y z))""",
        # Case B: previously deduped alias name is later shadowed
        """(hybrid (n 4) (in 4) (out 16) (readout all)
          (define a (+ in 1))
          (define b (+ in 1))
          (define b (+ in 3))
          (+ a b))""",
        # Case C: dedup target name is later shadowed
        """(hybrid (n 4) (in 4) (out 16) (readout all)
          (define a (+ in 1))
          (define b (+ in 1))
          (define a (+ in 3))
          (+ b a))""",
        # Case D: self-shadowing `(define a (+ a 1))`
        """(hybrid (n 4) (in 4) (out 16) (readout all)
          (define a (+ in 1))
          (define a (+ a 1))
          (define b (+ a 1))
          (+ a b))""",
    ]
    for idx_c, src_s in enumerate(shadow_cases):
        ps = shrdlu.parse_program(src_s)
        assert shrdlu.check_program(ps) == []
        ss = shrdlu_opt.simplify_shrdlu(ps)
        assert shrdlu.check_program(ss) == []
        ev_orig = shrdlu.eval_program(ps, x)
        ev_simp = shrdlu.eval_program(ss, x)
        assert torch.equal(ev_orig.preds, ev_simp.preds), f"shadow case {idx_c} diverged after simplify_shrdlu"


def test_vec_of_fast_float_targets_and_float_literal_elem_regression():
    """`_eval_vec_of_fast` must not truncate non-integer float targets or coerce `1.0`/`0.0` to `int`."""
    x = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    # Bug 1: Pattern 2 constant-literal float targets must reject non-integers (1.5, -0.5, -inf)
    src_p2_flt = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (vec-of (i 4) (if (in? i (vec 1.5 2.0 -0.5 0.0 -inf)) 1 0)))"""
    p_flt = shrdlu.parse_program(src_p2_flt)
    assert shrdlu.check_program(p_flt) == []
    ev_flt = shrdlu.eval_program(p_flt, x)
    assert ev_flt.value.elem == "int"
    assert ev_flt.value.data.dtype == torch.long
    # Only 0.0 -> idx 0 and 2.0 -> idx 2 match; 1.5 must NOT truncate to 1!
    assert ev_flt.value.data[0, 0].tolist() == [1, 0, 1, 0]

    # Bug 4: Pattern 1 & Pattern 2 with `1.0`/`0.0` preserve `elem="real"` and `float64` dtype
    src_p1_f = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (vec-of (i 4) (if (= i in) 1.0 0.0)))"""
    ev_p1 = shrdlu.eval_program(shrdlu.parse_program(src_p1_f), x)
    assert ev_p1.value.elem == "real"
    assert ev_p1.value.data.dtype == torch.float64
    assert ev_p1.value.data[0, 1].tolist() == [0.0, 1.0, 0.0, 0.0]

    src_p2_const_f = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (vec-of (i 4) (if (in? i (vec 1 3)) 1.0 0.0)))"""
    ev_p2c = shrdlu.eval_program(shrdlu.parse_program(src_p2_const_f), x)
    assert ev_p2c.value.elem == "real"
    assert ev_p2c.value.data.dtype == torch.float64
    assert ev_p2c.value.data[0, 0].tolist() == [0.0, 1.0, 0.0, 1.0]

    src_p2_dyn_f = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (define t (vec in 2))
      (vec-of (i 4) (if (in? i t) 1.0 0.0)))"""
    ev_p2d = shrdlu.eval_program(shrdlu.parse_program(src_p2_dyn_f), x)
    assert ev_p2d.value.elem == "real"
    assert ev_p2d.value.data.dtype == torch.float64
    assert ev_p2d.value.data[0, 0].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_scan_dict_bool_add_and_continuous_decay_regression():
    """`scan-dict` promotes `bool -> int` in `'add` mode and promotes `int`/`bool` to `real` under continuous decay."""
    # 1. Scalar-key `'add` on `bool` values
    src_sb = """(bgdn (n 5) (in 4) (out 4) (readout all)
      (define d (scan-dict 1 in (= in 1) 'add))
      (ref d in))"""
    p_sb = shrdlu.parse_program(src_sb)
    out_t_sb, issues_sb = shrdlu.infer_types(p_sb)
    assert issues_sb == []
    assert out_t_sb.kind == "int"
    ev_sb = shrdlu.eval_program(p_sb, torch.tensor([[0, 1, 2, 1, 0]], dtype=torch.long))
    assert ev_sb.value.kind == "int"
    assert ev_sb.value.data.dtype == torch.long
    assert ev_sb.preds.tolist() == [[0, 1, 0, 2, 0]]

    # 2. Composite-key `'add` on `bool` values (must match scalar-key exact int counts)
    src_cb = """(bgdn (n 5) (in 4) (out 4) (readout all)
      (define k (vec (prev in) in))
      (define d (scan-dict 1 k (= in 1) 'add))
      (ref d k))"""
    p_cb = shrdlu.parse_program(src_cb)
    out_t_cb, issues_cb = shrdlu.infer_types(p_cb)
    assert issues_cb == []
    assert out_t_cb.kind == "int"
    ev_cb = shrdlu.eval_program(p_cb, torch.tensor([[0, 1, 0, 1, 2]], dtype=torch.long))
    assert ev_cb.value.kind == "int"
    assert ev_cb.value.data.dtype == torch.long
    assert ev_cb.preds.tolist() == [[0, 1, 0, 2, 0]]

    # 3. Continuous decay `'add` on `int` values (scalar key & composite key)
    x_dec = torch.tensor([[0, 1, 2, 1, 0]], dtype=torch.long)
    expected_dec = torch.tensor([[1.0, 1.0, 1.0, 1.25, 1.0625]], dtype=torch.float64)
    for src_d in (
        """(bgdn (n 5) (in 4) (out real) (readout all)
          (define d (scan-dict 0.5 in 1 'add))
          (ref d in))""",
        """(bgdn (n 5) (in 4) (out real) (readout all)
          (define k (vec 0 in))
          (define d (scan-dict 0.5 k 1 'add))
          (ref d k))""",
    ):
        pd = shrdlu.parse_program(src_d)
        out_td, issues_d = shrdlu.infer_types(pd)
        assert issues_d == []
        assert out_td.kind == "real"
        ev_d = shrdlu.eval_program(pd, x_dec)
        assert ev_d.value.kind == "real"
        assert ev_d.value.data.dtype == torch.float64
        assert torch.allclose(ev_d.preds, expected_dec, atol=1e-12)

    # 4. Continuous decay `'overwrite` on `int` values (including explicit int default `0`)
    for src_ow in (
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 0.5 in 1))
          (ref d (prev in) 0))""",
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 0.5 (vec 0 in) 1))
          (ref d (vec 0 (prev in)) 0))""",
    ):
        pow_p = shrdlu.parse_program(src_ow)
        out_ow, issues_ow = shrdlu.infer_types(pow_p)
        assert issues_ow == []
        assert out_ow.kind == "real"
        # x = [0, 1, 2, 2]:
        # t=0: prev='none -> 0.0
        # t=1: prev=0 written at t=0 -> 1.0 * 0.5 = 0.5
        # t=2: prev=1 written at t=1 -> 1.0 * 0.5 = 0.5
        # t=3: prev=2 overwritten at t=3 -> 1.0
        ev_ow = shrdlu.eval_program(pow_p, torch.tensor([[0, 1, 2, 2]], dtype=torch.long))
        assert ev_ow.value.kind == "real"
        assert ev_ow.value.data.dtype == torch.float64
        assert torch.allclose(ev_ow.preds, torch.tensor([[0.0, 0.5, 0.5, 1.0]], dtype=torch.float64), atol=1e-12)


def test_ref_dict_inside_attend_grid_regression():
    """`ref` on `dict` inside `attend`/`attend~` supports 3D scalar keys, 4D composite keys, and `(at j d)`."""
    x = torch.tensor([[1, 2, 1, 0]], dtype=torch.long)

    # 1. Scalar-key dict at query time `t` queried with 3D `(at j in)` in `'add` and `'overwrite` modes
    # Counts in d at t=3 (full seq [1, 2, 1, 0]): {1: 2, 2: 1, 0: 1}.
    # attend~ with score 0 averages d[t][in[j]] over j<=t (causal hybrid):
    # t=0: j=0 -> d[0][1]=1 -> mean=1.0
    # t=1: j=0(1)->1, j=1(2)->1 -> mean=1.0
    # t=2: d[2]={1:2, 2:1}; j=0(1)->2, j=1(2)->1, j=2(1)->2 -> mean=5/3
    # t=3: d[3]={1:2, 2:1, 0:1}; j=0(1)->2, j=1(2)->1, j=2(1)->2, j=3(0)->1 -> mean=6/4=1.5
    src_s_add = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define d (scan-dict 1 in 1 'add))
      (attend (j) 0 (real (ref d (at j in)))))"""
    p_sa = shrdlu.parse_program(src_s_add)
    assert shrdlu.check_program(p_sa) == []
    ev_sa = shrdlu.eval_program(p_sa, x)
    assert torch.allclose(ev_sa.preds, torch.tensor([[1.0, 1.0, 5.0 / 3.0, 1.5]], dtype=torch.float64), atol=1e-9)

    # 2. Scalar-key dict `'overwrite` with continuous decay & vec values inside `attend`
    src_s_ow = """(hybrid (n 4) (in 4) (out 4) (readout all)
      (define d (scan-dict 1 in (cur-pos)))
      (attend (j) (real (ref d (at j in) -1)) (at j in) 0))"""
    p_sow = shrdlu.parse_program(src_s_ow)
    assert shrdlu.check_program(p_sow) == []
    ev_sow = shrdlu.eval_program(p_sow, x)
    # At t=0: d[0]={1:0}, max at j=0 -> in[0]=1
    # At t=1: d[1]={1:0, 2:1}, max at j=1 -> in[1]=2
    # At t=2: d[2]={1:2, 2:1}, max at j=0,2 (tie -> smallest j=0) -> in[0]=1
    # At t=3: d[3]={1:2, 2:1, 0:3}, max at j=3 -> in[3]=0
    assert ev_sow.preds.tolist() == [[1, 2, 1, 0]]

    # 3. Composite-key dict queried with 4D `(vec (at j in) in)` inside `attend`
    src_comp = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define k (vec (prev in) in))
      (define d (scan-dict 1 k 1 'add))
      (attend (j) 0 (real (ref d (vec (at j in) in)))))"""
    p_comp = shrdlu.parse_program(src_comp)
    assert shrdlu.check_program(p_comp) == []
    ev_comp = shrdlu.eval_program(p_comp, torch.tensor([[1, 2, 1, 2]], dtype=torch.long))
    # Pairs written: t=0 skip; t=1 (1,2)->1; t=2 (2,1)->1; t=3 (1,2)->2
    # Queries (in[j], in[t]) for j<=t:
    # t=0: (1,1) not in d[0] -> 0 -> mean=0.0
    # t=1: d[1]={(1,2):1}; j=0:(1,2)->1, j=1:(2,2)->0 -> mean=0.5
    # t=2: d[2]={(1,2):1,(2,1):1}; j=0:(1,1)->0, j=1:(2,1)->1, j=2:(1,1)->0 -> mean=1/3
    # t=3: d[3]={(1,2):2,(2,1):1}; j=0:(1,2)->2, j=1:(2,2)->0, j=2:(1,2)->2, j=3:(2,2)->0 -> mean=1.0
    assert torch.allclose(ev_comp.preds, torch.tensor([[0.0, 0.5, 1.0 / 3.0, 1.0]], dtype=torch.float64), atol=1e-9)

    # 4. `(ref (at j d) in)` queries dict state at key time `j` (distinct from query time `t`!)
    for src_at_j in (
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 1 in 1 'add))
          (attend (j) 0 (real (ref (at j d) in))))""",
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 1 (vec 0 in) 1 'add))
          (attend (j) 0 (real (ref (at j d) (vec 0 in)))))""",
    ):
        p_aj = shrdlu.parse_program(src_at_j)
        assert shrdlu.check_program(p_aj) == []
        ev_aj = shrdlu.eval_program(p_aj, x)
        # x = [1, 2, 1, 0]; d[0]={1:1}, d[1]={1:1,2:1}, d[2]={1:2,2:1}, d[3]={1:2,2:1,0:1}
        # t=0 (in=1): j=0 -> d[0][1]=1 -> mean=1.0
        # t=1 (in=2): j=0 -> d[0][2]=0, j=1 -> d[1][2]=1 -> mean=0.5
        # t=2 (in=1): j=0 -> 1, j=1 -> 1, j=2 -> 2 -> mean=4/3
        # t=3 (in=0): j=0..2 -> 0, j=3 -> 1 -> mean=0.25
        assert torch.allclose(ev_aj.preds, torch.tensor([[1.0, 0.5, 4.0 / 3.0, 0.25]], dtype=torch.float64), atol=1e-9)


def test_shrdlu_opt_identity_fold_preserves_bool_to_int_promotion_regression():
    """`simplify_shrdlu` must not fold `(+ 0 b)`, `(- b 0)`, `(* 1 b)`, or `(- (- b))` when `b` may be `bool`."""
    src = """(hybrid (n 4) (in 4) (out 4) (readout all)
      (define flag (= in 1))
      (define k1 (+ 0 (= in 1)))
      (define k2 (- flag 0))
      (define k3 (* 1 (= in 2)))
      (define k4 (- (- flag)))
      (define d1 (scan-dict 1 k1 in))
      (define d2 (scan-dict 1 k2 in))
      (define d3 (scan-dict 1 k3 in))
      (define d4 (scan-dict 1 k4 in))
      (define ok (+ in 0))
      (+ (ref d1 k1 0) (+ (ref d2 k2 0) (+ (ref d3 k3 0) (+ (ref d4 k4 0) (* ok 1))))))"""
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []

    simp = shrdlu_opt.simplify_shrdlu(prog)
    assert shrdlu.check_program(simp) == []

    x = torch.tensor([[0, 1, 2, 1], [2, 2, 0, 3]], dtype=torch.long)
    ev_orig = shrdlu.eval_program(prog, x)
    ev_simp = shrdlu.eval_program(simp, x)
    assert torch.equal(ev_orig.preds, ev_simp.preds)

    # Known non-bool identity folds still fire (`(+ in 0)` -> `in`, `(* in 1)` -> `in`)
    simp_txt = shrdlu.format_program(simp)
    assert "(+ in 0)" not in simp_txt
    assert "(* ok 1)" not in simp_txt


def test_eval_vec_of_fast_and_in_set_float32_and_nonfinite_regression():
    """`_eval_vec_of_fast` (Pattern 1 & 2) and `_eval_in_set` work in float32 and guard non-finite reals."""
    # Pattern 1: `(vec-of (i 4) (if (= i r) 1.0 0.0))` with float32 & non-finite values
    src_p1 = """(btga (n 4) val (out 4) (readout all) bidirectional ape
      (vec-of (i 4) (if (= i x) 1.0 0.0)))"""
    p1 = shrdlu.parse_program(src_p1)
    assert shrdlu.check_program(p1) == []
    x_f = torch.tensor([[1.0, float("inf"), float("-inf"), float("nan")]], dtype=torch.float32)
    ev1 = shrdlu.eval_program(p1, x_f, dtype=torch.float32)
    assert ev1.value.data.dtype == torch.float32
    assert ev1.value.data[0, 0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert ev1.value.data[0, 1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert ev1.value.data[0, 2].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert ev1.value.data[0, 3].tolist() == [0.0, 0.0, 0.0, 0.0]

    # Pattern 2 dynamic & const-lit: `(vec-of (i 4) (if (in? i targets) 1.0 0.0))` in float32
    src_p2_dyn = """(btga (n 4) val (out 4) (readout all) bidirectional ape
      (vec-of (i 4) (if (in? i (vec x 2.0)) 1.0 0.0)))"""
    p2d = shrdlu.parse_program(src_p2_dyn)
    assert shrdlu.check_program(p2d) == []
    ev2d = shrdlu.eval_program(p2d, x_f, dtype=torch.float32)
    assert ev2d.value.data.dtype == torch.float32
    assert ev2d.value.data[0, 0].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert ev2d.value.data[0, 1].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert ev2d.value.data[0, 2].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert ev2d.value.data[0, 3].tolist() == [0.0, 0.0, 1.0, 0.0]

    # `_eval_in_set` const literal with real `x` in float32
    src_in = """(btga (n 4) val (out 2) (readout all) bidirectional ape
      (in? x (vec 1.0 2.0)))"""
    pin = shrdlu.parse_program(src_in)
    assert shrdlu.check_program(pin) == []
    ev_in = shrdlu.eval_program(pin, x_f, dtype=torch.float32)
    assert ev_in.value.kind == "bool"
    assert ev_in.value.data[0].tolist() == [True, False, False, False]


def test_scan_dict_static_runtime_type_parity_regression():
    """`infer_types` and `eval_program` agree 100% on `scan-dict` `(kind, elem, dtype)` across all decays/values/modes."""
    x_varied = torch.tensor([[0, 1, 2, 1], [1, 1, 1, 1]], dtype=torch.long)

    # 1. Static `-1` decay with `(vec bool)` in `'overwrite` mode promotes to `(vec int)` / `torch.long`
    src_vb_neg = """(bgdn (n 4) (in 4) (out 2) (readout all)
      (define d (scan-dict -1 in (vec (= in 1) (= in 2))))
      (ref d (prev in)))"""
    p_vb_neg = shrdlu.parse_program(src_vb_neg)
    t_vb_neg, issues_vb_neg = shrdlu.infer_types(p_vb_neg)
    assert issues_vb_neg == []
    assert t_vb_neg.kind == "vec" and t_vb_neg.elem == "int"
    ev_vb_neg = shrdlu.eval_program(p_vb_neg, torch.tensor([[1, 2, 1, 1]], dtype=torch.long))
    assert ev_vb_neg.value.kind == "vec" and ev_vb_neg.value.elem == "int"
    assert ev_vb_neg.value.data.dtype == torch.long
    # At t=1: prev=1, written at t=0 as [1, 0], scaled by -1 once -> [-1, 0]
    assert ev_vb_neg.value.data[0, 1].tolist() == [-1, 0]

    # 2. Exhaustive parity grid over decays x value types x modes x scalar/composite keys
    decays = [
        "1",
        "0",
        "-1",
        "2",
        "0.5",
        "(if (= in 0) 0 1)",
        "(if (= in 0) -1 1)",
        "(if (= in 0) 2 1)",
        "(- in 1)",
        "in",
        "(if (= in 0) 0.5 0.99)",
    ]
    vals = [
        ("bool", "(= in 1)", "(out 2)"),
        ("int", "in", "(out 4)"),
        ("real", "(real in)", "(out real)"),
        ("vec_bool", "(vec (= in 1) (= in 2))", "(out 2)"),
        ("vec_int", "(vec in 1)", "(out 2)"),
        ("vec_real", "(vec (real in) 1.0)", "(out 2)"),
    ]
    for dec_e in decays:
        for v_tag, val_e, out_decl in vals:
            for mode in ("overwrite", "add", "flip"):
                if mode == "flip" and v_tag not in ("real", "vec_real"):
                    continue
                for key_e in ("in", "(vec 0 in)"):
                    eff_out = "(out real)" if (not v_tag.startswith("vec") and out_decl != "(out real)") else out_decl
                    mode_tok = "" if mode == "overwrite" else f" '{mode}"
                    src = (
                        f"(bgdn (n 4) (in 4) {eff_out} (readout all)\n"
                        f"  (define dec {dec_e})\n"
                        f"  (define d (scan-dict dec {key_e} {val_e}{mode_tok}))\n"
                        f"  (ref d {key_e}))"
                    )
                    prog = shrdlu.parse_program(src)
                    inferred, issues = shrdlu.infer_types(prog)
                    assert issues == [], f"Unexpected issues for {src}: {issues}"
                    for xb in (x_varied[:1], x_varied[1:]):
                        ev = shrdlu.eval_program(prog, xb)
                        assert ev.value.kind == inferred.kind, (
                            f"kind mismatch ({dec_e}, {v_tag}, {mode}, {key_e}): "
                            f"static={inferred} vs runtime=({ev.value.kind}, {ev.value.elem})"
                        )
                        assert ev.value.elem == inferred.elem, (
                            f"elem mismatch ({dec_e}, {v_tag}, {mode}, {key_e}): "
                            f"static={inferred} vs runtime=({ev.value.kind}, {ev.value.elem})"
                        )
                        exp_dt = (
                            torch.float64
                            if (inferred.kind == "real" or inferred.elem == "real")
                            else (torch.long if (inferred.kind == "int" or inferred.elem == "int") else torch.bool)
                        )
                        assert ev.value.data.dtype == exp_dt


def test_ref_dict_default_validation_and_runtime_hardening_regression():
    """`(ref dict key default)` validates default against dict value type and never leaks `is_none` onto real/bool."""
    # 1. Static typechecker rejects `'none` on real, bool, and vec dicts (and mismatched defaults)
    bad_progs = [
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 1 in (real in)))
          (ref d (prev in) 'none))""",
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (= in 1)))
          (ref d (prev in) 'none))""",
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1.0 2.0)))
          (ref d (prev in) 'none))""",
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1.0 2.0)))
          (ref d (prev in) (vec 0.0 0.0 0.0)))""",
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (= in 1)))
          (ref d (prev in) 0))""",
    ]
    for src in bad_progs:
        issues = shrdlu.check_program(shrdlu.parse_program(src))
        assert issues, f"Expected type error for mismatched dict default:\n{src}"

    # 2. Direct `eval_program` (without `check_program`) never leaks `is_none` onto `real`/`bool` dicts
    x = torch.tensor([[1, 2, 1, 0]], dtype=torch.long)
    for key_e, q_e in (("in", "(prev in)"), ("(vec 0 in)", "(vec 0 (prev in))")):
        src_real = f"""(bgdn (n 4) (in 4) (out real) (readout all)
          (define d (scan-dict 1 {key_e} (real in)))
          (define v (ref d {q_e} 'none))
          (if (and (not (= v 'none)) (and (= v 0.0) (< v 1.0))) 1.0 0.0))"""
        ev_r = shrdlu.eval_program(shrdlu.parse_program(src_real), x)
        # At t=0: prev='none -> miss -> sanitized 0.0 with is_none=None -> condition is #t -> 1.0
        assert ev_r.env["v"].kind == "real"
        assert ev_r.env["v"].is_none is None
        assert ev_r.preds[0, 0].item() == 1.0

        src_bool = f"""(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 {key_e} (= in 1)))
          (define v (ref d {q_e} 'none))
          v)"""
        ev_b = shrdlu.eval_program(shrdlu.parse_program(src_bool), x)
        assert ev_b.value.kind == "bool"
        assert ev_b.value.is_none is None
        assert ev_b.value.data[0, 0].item() is False

        src_vec = f"""(bgdn (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 {key_e} (vec 1.0 2.0)))
          (ref d {q_e} 'none))"""
        with pytest.raises(ValueError, match="vec"):
            shrdlu.eval_program(shrdlu.parse_program(src_vec), x)


def test_shrdlu_opt_dedup_bindings_capture_avoiding_regression():
    """`dedup_bindings` and `_rename_expr` never capture a local binder in `let`/`let*`/`vec-of`/`attend`."""
    x = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)

    capturing_cases = [
        # `let` shadows `a`
        """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
          (define a (+ in 1))
          (define b (+ in 1))
          (let ((a 99)) (+ a b)))""",
        # `let*` shadows `a` before referencing `b`
        """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
          (define a (+ in 1))
          (define b (+ in 1))
          (let* ((a 99) (c b)) (+ a c)))""",
        # `vec-of` loop var shadows `a`
        """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
          (define a (+ in 1))
          (define b (+ in 1))
          (vec-of (a 4) (+ a b)))""",
        # `attend` handle shadows `a`
        """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
          (define a (+ in 1))
          (define b (+ in 1))
          (attend (a) (if (= (at a pos) pos) 0 -inf) (+ (at a in) b)))""",
    ]
    for src in capturing_cases:
        orig = shrdlu.parse_program(src)
        assert shrdlu.check_program(orig) == []
        simp = shrdlu_opt.simplify_shrdlu(orig)
        assert shrdlu.check_program(simp) == []
        ev_orig = shrdlu.eval_program(orig, x)
        ev_simp = shrdlu.eval_program(simp, x)
        assert torch.equal(ev_orig.preds, ev_simp.preds), (
            f"Capture bug!\norig:\n{src}\nsimp:\n{shrdlu.format_program(simp)}"
        )

    # Non-capturing re-shadow of `b` itself still deduplicates cleanly
    safe_src = """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
      (define a (+ in 1))
      (define b (+ in 1))
      (+ (let ((a 99) (b 5)) (+ a b)) b))"""
    p_safe = shrdlu.parse_program(safe_src)
    simp_safe = shrdlu_opt.simplify_shrdlu(p_safe)
    assert "(define b " not in shrdlu.format_program(simp_safe)
    assert torch.equal(shrdlu.eval_program(p_safe, x).preds, shrdlu.eval_program(simp_safe, x).preds)

    # Defensive `_rename_expr` never substitutes `b -> a` when `a` is already in `bound`
    assert shrdlu_opt._rename_expr(["let", [["a", 99]], ["+", "a", "b"]], {"b": "a"}) == [
        "let",
        [["a", 99]],
        ["+", "a", "b"],
    ]


def test_scan_dict_decay_static_runtime_parity_derived_and_len_regression():
    """Static `infer_types` and runtime `eval_program` agree on `scan-dict` decay for derived `n`/loop vars and non-var `len`/`domain`."""
    x_len1 = torch.tensor([[0]], dtype=torch.long)
    x_len4 = torch.tensor([[0, 1, 2, 1], [3, 2, 1, 0]], dtype=torch.long)

    # 1. Derived from `n` (even when n=1, `(define d n)` and `(- d 0)` must classify as `real` in both check & eval)
    src_n = """(hybrid (n 1) (in 4) (out real) (readout all)
      (define d n)
      (define d2 (+ d 0))
      (define m1 (scan-dict d in #t))
      (define m2 (scan-dict d2 in #t))
      (+ (ref m1 in 0.5) (ref m2 in 0.5)))"""
    p_n = shrdlu.parse_program(src_n)
    assert shrdlu.check_program(p_n) == []
    ev_n = shrdlu.eval_program(p_n, x_len1)
    assert ev_n.value.kind == "real"

    # Check `infer_types` directly reports `real` output for derived-`n` decay (matching `eval_program`)
    src_n_out = """(hybrid (n 1) (in 4) (out real) (readout all)
      (define d n)
      (define m (scan-dict d in #t))
      (ref m in 0.5))"""
    p_n_out = shrdlu.parse_program(src_n_out)
    out_t_n, issues_n = shrdlu.infer_types(p_n_out)
    assert issues_n == [] and out_t_n.kind == "real"

    # 2. Derived from `vec-of` loop var (even when outer `i` was a pure constant `1`!)
    src_loop = """(hybrid (n 4) (in 4) (out 2) (readout all)
      (define i 1)
      (vec-of (i 2)
        (let ((d i))
          (let* ((d2 (+ d 0)))
            (ref (scan-dict d2 in #t) in 0.5)))))"""
    p_loop = shrdlu.parse_program(src_loop)
    out_t_loop, issues_loop = shrdlu.infer_types(p_loop)
    assert issues_loop == [] and out_t_loop.kind == "vec" and out_t_loop.elem == "real"
    ev_loop = shrdlu.eval_program(p_loop, x_len4)
    assert ev_loop.value.kind == "vec" and ev_loop.value.elem == "real"

    # 3. Non-variable `(len ...)` / `(domain ...)` expressions in decay must classify identically in check & eval
    for dec_expr in ("(len (vec-of (i 1) in))", "(len (prev (vec 1)))", "(domain (% in 1))", "(domain (if #t in in))"):
        src_nvl = f"""(hybrid (n 4) (in 1) (out real) (readout all)
          (define m (scan-dict {dec_expr} in #t))
          (ref m in 0.5))"""
        p_nvl = shrdlu.parse_program(src_nvl)
        out_t_nvl, issues_nvl = shrdlu.infer_types(p_nvl)
        assert issues_nvl == [] and out_t_nvl.kind == "real"
        ev_nvl = shrdlu.eval_program(p_nvl, torch.zeros((2, 4), dtype=torch.long))
        assert ev_nvl.value.kind == "real"

    # 4. Pure compile-time constant arithmetic STILL classifies accurately as exact unit decay
    for dec_expr, expected_kind, def_expr in [
        ("(- 2 1)", "bool", "#f"),
        ("(- 0 (- 2 1))", "int", "0"),
        ("(len (vec 42))", "bool", "#f"),
    ]:
        src_pure = f"""(hybrid (n 4) (in 4) (out 4) (readout all)
          (define dec {dec_expr})
          (define d (scan-dict dec in (= in 1)))
          (ref d in {def_expr}))"""
        p_pure = shrdlu.parse_program(src_pure)
        out_t_pure, issues_pure = shrdlu.infer_types(p_pure)
        assert issues_pure == [] and out_t_pure.kind == expected_kind
        ev_pure = shrdlu.eval_program(p_pure, x_len4)
        assert ev_pure.value.kind == expected_kind


def test_shrdlu_opt_if_type_preserving_and_hole_vec_bool_regression():
    """`simplify_shrdlu` preserves branch type widening in `(if #t/#f ...)` and treats bool-vec holes as possibly bool."""
    # (3a) `_is_definitely_non_bool` must return False for bool-element vector holes
    assert not shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", "bool"]], frozenset())
    assert not shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", ["vec", "4:bool"]]], frozenset())
    assert not shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", ["vec", 4, "bool"]]], frozenset())
    assert not shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", ["vec", "bool"]]], frozenset())
    assert shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", ["vec", 4]]], frozenset())
    assert shrdlu_opt._is_definitely_non_bool(["?", ["from", "in"], ["type", "real"]], frozenset())

    x = torch.tensor([[0, 1, 2, 1], [3, 2, 1, 0]], dtype=torch.long)

    # (3b) `(if #t 1 2.0)` and `(if #f 2.0 1)` inside `scan-dict` must stay `real` after `simplify_shrdlu`
    for expr_str in ("(if #t 1 2.0)", "(if #f 2.0 1)"):
        src_real = f"""(hybrid (n 4) (in 4) (out real) (readout all)
          (define v {expr_str})
          (define d (scan-dict 1 in v))
          (ref d in 0.5))"""
        p = shrdlu.parse_program(src_real)
        assert shrdlu.check_program(p) == []
        s = shrdlu_opt.simplify_shrdlu(p)
        assert shrdlu.check_program(s) == []
        ev_p = shrdlu.eval_program(p, x)
        ev_s = shrdlu.eval_program(s, x)
        assert ev_p.value.kind == ev_s.value.kind == "real"
        assert torch.allclose(ev_p.value.data, ev_s.value.data, atol=1e-6)

    # `(if #t #t 0)` and `(if #f 0 #t)` inside `scan-dict` must stay `int` (so int default `0` remains valid)
    for expr_str in ("(if #t #t 0)", "(if #f 0 #t)"):
        src_int = f"""(hybrid (n 4) (in 4) (out 4) (readout all)
          (define v {expr_str})
          (define d (scan-dict 1 in v))
          (ref d in 0))"""
        p = shrdlu.parse_program(src_int)
        assert shrdlu.check_program(p) == []
        s = shrdlu_opt.simplify_shrdlu(p)
        assert shrdlu.check_program(s) == []
        ev_p = shrdlu.eval_program(p, x)
        ev_s = shrdlu.eval_program(s, x)
        assert ev_p.value.kind == ev_s.value.kind == "int"
        assert torch.equal(ev_p.value.data, ev_s.value.data)

    # `(if #t 1 2.0)` as `scan-dict` decay must remain `real` decay
    src_dec = """(hybrid (n 4) (in 4) (out real) (readout all)
      (define d (scan-dict (if #t 1 2.0) in #t))
      (ref d in 0.5))"""
    p_dec = shrdlu.parse_program(src_dec)
    assert shrdlu.check_program(p_dec) == []
    s_dec = shrdlu_opt.simplify_shrdlu(p_dec)
    out_t_dec, issues_dec = shrdlu.infer_types(s_dec)
    assert issues_dec == [] and out_t_dec.kind == "real"
    ev_p_dec = shrdlu.eval_program(p_dec, x)
    ev_s_dec = shrdlu.eval_program(s_dec, x)
    assert ev_p_dec.value.kind == ev_s_dec.value.kind == "real"
    assert torch.allclose(ev_p_dec.value.data, ev_s_dec.value.data, atol=1e-6)


def test_ref_vec_dict_default_elem_validation_regression():
    """`(ref vec_dict key default)` validates `vt.elem` vs `dt.elem` mirroring scalar dict rules."""
    # Invalid: float vec default for int vec dict
    bad_int_float = """(hybrid (n 4) (in 4) (out 2) (readout all)
      (define d (scan-dict 1 in (vec 1 2)))
      (ref d in (vec 1.5 2.5)))"""
    errs = shrdlu.check_program(shrdlu.parse_program(bad_int_float))
    assert errs, "expected type error for float vec default on int vec dict"

    # Invalid: int vec default for bool vec dict
    bad_bool_int = """(hybrid (n 4) (in 4) (out 2) (readout all)
      (define d (scan-dict 1 in (vec (= in 0) (= in 1))))
      (ref d in (vec 1 2)))"""
    errs = shrdlu.check_program(shrdlu.parse_program(bad_bool_int))
    assert errs, "expected type error for int vec default on bool vec dict"

    # Invalid: float vec default for bool vec dict
    bad_bool_float = """(hybrid (n 4) (in 4) (out 2) (readout all)
      (define d (scan-dict 1 in (vec (= in 0) (= in 1))))
      (ref d in (vec 0.0 1.0)))"""
    errs = shrdlu.check_program(shrdlu.parse_program(bad_bool_float))
    assert errs, "expected type error for float vec default on bool vec dict"

    # Valid: matching or widening defaults (bool->bool, bool/int->int, bool/int/real->real)
    valid_cases = [
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec (= in 0) (= in 1))))
          (ref d in (vec #f #f)))""",
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1 2)))
          (ref d in (vec #f #t)))""",
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1 2)))
          (ref d in (vec 0 0)))""",
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1.0 2.0)))
          (ref d in (vec #f #f)))""",
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1.0 2.0)))
          (ref d in (vec 0 0)))""",
        """(hybrid (n 4) (in 4) (out 2) (readout all)
          (define d (scan-dict 1 in (vec 1.0 2.0)))
          (ref d in (vec 0.5 1.5)))""",
    ]
    for src in valid_cases:
        assert shrdlu.check_program(shrdlu.parse_program(src)) == [], f"unexpected error for:\n{src}"


def test_shrdlu_opt_polymorphic_macros_and_domain_if_fold_regression():
    """Round-5 regression: polymorphic macro heads and domain-observing `(if #t/#f ...)` preserve types & domains."""
    x = torch.tensor([[0, 1, 2, 3, 0, 2]], dtype=torch.long)

    # (a) dot on int vecs stays int (bool scan-dict does not flip to real)
    p1 = shrdlu.parse_program(
        "(hybrid (n 6) (in 4) (out 2) (readout all)\n"
        "  (define d (scan-dict (if #t 1 (dot (vec 1 2) (vec 3 4))) in #t))\n"
        "  (ref d in #f))"
    )
    assert shrdlu.check_program(p1) == []
    s1 = shrdlu_opt.simplify_shrdlu(p1)
    assert shrdlu.check_program(s1) == []
    assert shrdlu.eval_program(p1, x).value.kind == shrdlu.eval_program(s1, x).value.kind == "bool"

    # (b) prev-same / argmax-of returning real keep real widening in `(if #t 1 ...)`
    for expr_s in ("(prev-same in 1.5 0.0)", "(argmax-of in 1.5)"):
        p2 = shrdlu.parse_program(
            f"(hybrid (n 6) (in 4) (out 2) (readout all)\n"
            f"  (define d (scan-dict (if #t 1 {expr_s}) in #t))\n"
            f"  (ref d in 0.0))"
        )
        assert shrdlu.check_program(p2) == []
        s2 = shrdlu_opt.simplify_shrdlu(p2)
        assert shrdlu.check_program(s2) == []
        assert shrdlu.eval_program(p2, x).value.kind == shrdlu.eval_program(s2, x).value.kind == "real"

    # (c) max-of / prev-same / argmax-of / ptr-hop returning bool preserve `(+ 0 ...)` int promotion
    for expr_s in (
        "(max-of (= in 0))",
        "(prev-same in (= in 0) #f)",
        "(argmax-of in (= in 0))",
        "(ptr-hop 0 (= in 0) in)",
    ):
        p3 = shrdlu.parse_program(
            f"(hybrid (n 6) (in 4) (out 2) (readout all)\n"
            f"  (define d (scan-dict 1 in (+ 0 {expr_s})))\n"
            f"  (ref d in 0))"
        )
        assert shrdlu.check_program(p3) == []
        s3 = shrdlu_opt.simplify_shrdlu(p3)
        assert shrdlu.check_program(s3) == []
        assert shrdlu.eval_program(p3, x).value.kind == shrdlu.eval_program(s3, x).value.kind == "int"

    # (d) `(domain (if #t in pos))` preserves static domain union `max(4, 6) == 6`
    p4 = shrdlu.parse_program(
        "(btga (n 6) (in 4) (out 6) (readout all) bidirectional ape\n"
        "  (domain (if #t in pos)))"
    )
    assert shrdlu.check_program(p4) == []
    s4 = shrdlu_opt.simplify_shrdlu(p4)
    assert shrdlu.check_program(s4) == []
    assert shrdlu.eval_program(p4, x).preds.tolist() == shrdlu.eval_program(s4, x).preds.tolist() == [[6] * 6]

    # (e) Ill-typed `(if #t 1.0 (vec 1.0 2.0))` is not silently rewritten into valid scalar `1.0`
    p5 = shrdlu.parse_program("(hybrid (n 4) (in 4) (out real) (readout all) (if #t 1.0 (vec 1.0 2.0)))")
    assert shrdlu.check_program(p5) != []
    assert shrdlu.check_program(shrdlu_opt.simplify_shrdlu(p5)) != []

    # (f) Round-6: boolean coercion preserved on int/real operands in `not`/`and`/`or`
    x4 = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    for expr_s in ("(not (not in))", "(and #t in)", "(or #f in)"):
        pb = shrdlu.parse_program(f"(hybrid (n 4) (in 4) (out 4) (readout all) {expr_s})")
        sb = shrdlu_opt.simplify_shrdlu(pb)
        ev_pb = shrdlu.eval_program(pb, x4)
        ev_sb = shrdlu.eval_program(sb, x4)
        assert ev_pb.value.kind == ev_sb.value.kind == "bool"
        assert ev_pb.preds.tolist() == ev_sb.preds.tolist() == [[0, 1, 1, 1]]

    # (g) Round-6: arithmetic/`prev` identity folds don't alter `_classify_scan_dict_decay`
    for dec_wrap in ("(+ 0 dec)", "(- dec 0)", "(* 1 dec)", "(- 0 dec)", "(prev dec 0)"):
        pd = shrdlu.parse_program(
            f"(hybrid (n 4) (in 4) (out real) (readout all)\n"
            f"  (define dec (if (= in 0) 0 1))\n"
            f"  (define d (scan-dict {dec_wrap} in 1))\n"
            f"  (ref d in 0.5))"
        )
        assert shrdlu.check_program(pd) == []
        sd = shrdlu_opt.simplify_shrdlu(pd)
        assert shrdlu.check_program(sd) == []
        assert shrdlu.eval_program(pd, x4).value.kind == shrdlu.eval_program(sd, x4).value.kind == "real"

    p_dd = shrdlu.parse_program(
        "(hybrid (n 4) (in 4) (out 4) (readout all)\n"
        "  (define dec (if (= in 0) 0 1))\n"
        "  (define d (scan-dict (- (- dec)) (if (= in 1) 1 'none) #t))\n"
        "  (ref d 2))"
    )
    assert shrdlu.check_program(p_dd) == []
    s_dd = shrdlu_opt.simplify_shrdlu(p_dd)
    assert shrdlu.check_program(s_dd) == []
    assert shrdlu.eval_program(p_dd, x4).value.kind == shrdlu.eval_program(s_dd, x4).value.kind == "int"

    # (h) Round-6: bare-atom pipe `(-> ... domain/hist)` prevents domain-shrinking `if` fold
    p_pipe = shrdlu.parse_program(
        "(hybrid (n 4) (in 4) (out 16) (readout all) (-> (if #t in (% in 8)) domain))"
    )
    assert shrdlu.eval_program(p_pipe, x4).preds.tolist() == shrdlu.eval_program(shrdlu_opt.simplify_shrdlu(p_pipe), x4).preds.tolist() == [[8] * 4]

    # (i) Round-6: `out` is unbound on `val` + `(out real)`, so `(if #t 1 out)` stays ill-typed
    p_out = shrdlu.parse_program("(hybrid (n 4) val (out real) (readout all) (if #t 1 out))")
    assert shrdlu.check_program(p_out) != []
    assert shrdlu.check_program(shrdlu_opt.simplify_shrdlu(p_out)) != []

    # (j) Round-7: piped `(-> ... (scan-dict ...))` and syntactic decay exprs (`not`, `let`, `if`) stay untouched
    round7_decay_cases = [
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define dec (+ (if (= in 1) 1 0) 0))
          (define d1 (-> dec (scan-dict in 1)))
          (define d2 (scan-dict~ 0.5 in (ref d1 in 0)))
          (ref d2 in 0.0))""",
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define d1 (-> (+ (if (= in 1) 1 0) 0) (scan-dict in 1)))
          (define d2 (scan-dict~ 0.5 in (ref d1 in 0)))
          (ref d2 in 0.0))""",
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict (if (not #f) 1 2) in 1))
          (define d2 (scan-dict~ 0.5 in (ref d1 in 0)))
          (ref d2 in 0.0))""",
        """(hybrid (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict (let ((k 1)) (+ 0 1)) in 1))
          (define d2 (scan-dict~ 0.5 in (ref d1 in 0)))
          (ref d2 in 0.0))""",
    ]
    for src_r7 in round7_decay_cases:
        pr7 = shrdlu.parse_program(src_r7)
        assert shrdlu.check_program(pr7) == []
        sr7 = shrdlu_opt.simplify_shrdlu(pr7)
        assert shrdlu.check_program(sr7) == []
        assert torch.allclose(shrdlu.eval_program(pr7, x4).value.data, shrdlu.eval_program(sr7, x4).value.data, atol=1e-6)

    p_r7_bool = shrdlu.parse_program(
        "(hybrid (n 4) (in 4) (out 2) (readout all) (define d1 (scan-dict (if (not #f) 1 -1) in #t)) (ref d1 in #f))"
    )
    s_r7_bool = shrdlu_opt.simplify_shrdlu(p_r7_bool)
    assert shrdlu.eval_program(p_r7_bool, x4).value.kind == shrdlu.eval_program(s_r7_bool, x4).value.kind == "int"

    # (k) Round-8: piped `(- 1)` and `(case ((vec 0 1) 2) (else 3))` steps fold safely with and without `scan-dict`
    for src_pipe_step in (
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> 1 (scan-dict in 1) (ref in 0) (- 1)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> 1 (scan-dict in 1) (ref in 0) (case ((vec 0 1) 2) (else 3))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> in (- 0)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> in (case ((vec 0 1) 2) (else 3))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> in (-> (- 1) (+ 2))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (-> in (-> (- (- in)))))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (define d1 (-> (+ (if (= in 1) 1 0) 0) (-> (scan-dict in 1)))) (define d2 (scan-dict~ 0.5 in (ref d1 in 0))) (ref d2 in 0.0))",
        "(hybrid (n 4) (in 4) (out 16) (readout all) (-> (if #t in (% in 8)) (-> domain)))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (define k 1) (-> in (case (k 2) (else 3))))",
        "(hybrid (n 4) (in 4) (out 4) (readout all) (define a 1) (define k 1) (-> in (case (k 2) (else 3))))",
    ):
        pp = shrdlu.parse_program(src_pipe_step)
        assert shrdlu.check_program(pp) == []
        sp = shrdlu_opt.simplify_shrdlu(pp)
        assert shrdlu.check_program(sp) == []
        assert torch.allclose(shrdlu.eval_program(pp, x4).value.data.double(), shrdlu.eval_program(sp, x4).value.data.double(), atol=1e-6)

    # (l) Round-9/10: ill-typed `'flip` value / non-literal mode and piped `(? (type real))` stay safe
    for src_bad_flip in (
        "(hybrid (n 4) (in 4) (out real) (readout all) (-> 1 (scan-dict in (+ 0 1) 'flip) (ref in 0.0)))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (ref (scan-dict 1 in (+ 0 1) 'flip) in 0.0))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (ref (scan-dict 1 in (+ 0 1) (if #t 'flip 'overwrite)) in 0.0))",
        "(hybrid (n 4) (in 4) (out real) (readout all) (-> 1 (scan-dict in (+ 0 1) (if #t 'flip 'overwrite)) (ref in 0.0)))",
    ):
        pf = shrdlu.parse_program(src_bad_flip)
        assert shrdlu.check_program(pf) != []
        assert shrdlu.check_program(shrdlu_opt.simplify_shrdlu(pf)) != []

    p_piped_hole = shrdlu.parse_program(
        "(hybrid (n 4) (in 4) (out real) (readout all) (define x1 1) (define real 1) (define a (real in)) (-> (from a) (? (type real))))"
    )
    assert shrdlu.check_program(p_piped_hole) == []
    assert shrdlu.check_program(shrdlu_opt.simplify_shrdlu(p_piped_hole)) == []


# --- 5. Wave 3A regressions: MPS float32, nested attend scoping/dict pinning/perf, vec-int none, chunked attend ---

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device not available")
def test_eval_program_mps_float64_normalization():
    """eval_program normalizes float64 -> float32 on MPS without TypeError across scans, dicts, and attend."""
    mps = torch.device("mps")
    gen = torch.Generator().manual_seed(301)

    p_real = shrdlu.parse_program(
        """(btga (n 6) val (out real) (readout all) bidirectional ape
          (define a (attend~ (j) (* (=~ x (at j x)) 1.5) (at j x)))
          (if~ (<~ a x 0.5) a (+ (mean x) 0.25)))"""
    )
    x_cpu = torch.randn(4, 6, generator=gen, dtype=torch.float32)
    r_cpu = shrdlu.eval_program(p_real, x_cpu)
    r_mps = shrdlu.eval_program(p_real, x_cpu.to(mps))
    assert r_mps.preds.device.type == "mps"
    assert r_mps.preds.dtype == torch.float32
    assert torch.allclose(r_mps.preds.cpu().double(), r_cpu.preds.double(), atol=1e-4)

    p_dict = shrdlu.parse_program(
        """(hybrid (n 8) (in 4) (out real) (readout all)
          (define d (scan-dict~ 0.8 (prev in) (real in)))
          (ref d in 0.0))"""
    )
    xi_cpu = torch.randint(0, 4, (4, 8), generator=gen)
    rd_cpu = shrdlu.eval_program(p_dict, xi_cpu)
    rd_mps = shrdlu.eval_program(p_dict, xi_cpu.to(mps))
    assert rd_mps.preds.device.type == "mps"
    assert torch.allclose(rd_mps.preds.cpu().double(), rd_cpu.preds.double(), atol=1e-4)

    # Transferring a float64 CPU initial_env into an MPS eval also normalizes cleanly
    rd_mps_env = shrdlu.eval_program(p_dict, xi_cpu.to(mps), initial_env=rd_cpu.env)
    assert torch.allclose(rd_mps_env.preds.cpu().double(), rd_cpu.preds.double(), atol=1e-4)


def test_nested_attend_shadowed_handle_and_dict_pinning():
    """Inner (attend (j) ...) is never hijacked by outer pinned_j['j'], and (at j d) pins dict snapshot time."""
    # 1. Shadowed handle `j` inside a pinned outer `j` loop:
    # Outer `attend (j)` triggers pinning `j` via `(attend (k) ... (at j ...) ...)`, and inside that inner `attend`,
    # another `(attend (j) ... (at j x) ...)` shadows `j` — it MUST read its own `j`, NOT outer `j_idx`!
    src_shadow = """(btga (n 5) val (out real) (readout all) bidirectional ape
      (attend (j)
        0.0
        (attend (k)
          (if (= (at k pos) (at j pos)) 0.0 -inf)
          (+ (at j x) (attend (j) (at j x) (at j x))))))"""
    p_shadow = shrdlu.parse_program(src_shadow)
    assert shrdlu.check_program(p_shadow) == []
    x = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0], [-2.0, -1.0, 7.0, 0.0, 3.0]], dtype=torch.float64)
    ev = shrdlu.eval_program(p_shadow, x)
    # Inner `(attend (j) (at j x) (at j x))` is global max(x) = [5.0, 7.0].
    # Outer averages `(x[j] + max(x))` over j = mean(x) + max(x).
    expected = (x.mean(dim=1, keepdim=True) + x.max(dim=1, keepdim=True).values).expand_as(x)
    assert torch.allclose(ev.preds, expected, atol=1e-6), f"got {ev.preds}, expected {expected}"

    # 2. Dict pinning: `(at j d)` inside nested attend must query snapshot `d[j]`, NOT `d[t]`!
    # For both scalar-key `_ScalarDictState` and composite-key dict, in overwrite & add modes.
    for mode, init_d, expect_fn in [
        (
            "scalar_overwrite",
            "(define d (scan-dict 1 in (cur-pos)))",
            lambda seq, j, q: max((s for s in range(j + 1) if seq[s] == q), default=-1),
        ),
        (
            "scalar_add",
            "(define d (scan-dict 1 in 1 'add))",
            lambda seq, j, q: sum(1 for s in range(j + 1) if seq[s] == q),
        ),
        (
            "composite_overwrite",
            "(define d (scan-dict 1 (vec in (% in 2)) (cur-pos)))",
            lambda seq, j, q: max((s for s in range(j + 1) if (seq[s], seq[s] % 2) == (q, q % 2)), default=-1),
        ),
    ]:
        key_expr = "(vec (at k in) (% (at k in) 2))" if "composite" in mode else "(at k in)"
        ref_expr = (
            f"(ref (at j d) {key_expr} -1)" if "overwrite" in mode else f"(ref (at j d) {key_expr})"
        )
        src_dp = f"""(hybrid (n 5) (in 3) (out 10) (readout all)
          {init_d}
          (attend (j)
            (if (= (at j (cur-pos)) 1) 0.0 -inf)
            (attend (k)
              (if (= (at k (cur-pos)) (cur-pos)) 0.0 -inf)
              {ref_expr}
              -1)
            -1))"""
        p_dp = shrdlu.parse_program(src_dp)
        assert shrdlu.check_program(p_dp) == [], f"{mode}: {shrdlu.check_program(p_dp)}"
        seq_t = torch.tensor([[0, 1, 0, 2, 1], [2, 2, 1, 0, 2]], dtype=torch.long)
        ev_dp = shrdlu.eval_program(p_dp, seq_t)
        for b in range(2):
            row = seq_t[b].tolist()
            for t in range(5):
                # Causal outer attend: j=1 is only visible for t >= 1
                exp = -1 if t < 1 else expect_fn(row, 1, row[t])
                got = int(ev_dp.preds[b, t].item())
                assert got == exp, f"{mode} b={b} t={t}: got {got}, expected {exp}"


def test_dict_vec_of_int_preserves_per_element_is_none():
    """Both _ScalarDictState and composite-key dict preserve per-element [B, T, L] is_none on overwrite & add."""
    x = torch.tensor([[0, 1, 0, 2, 1]], dtype=torch.long)

    # 1. Scalar-key overwrite: store `(vec in (if (= in 1) 'none 7))` at key `in`
    p_so = shrdlu.parse_program(
        """(bgdn (n 5) (in 3) (out 10 none) (readout all)
          (define v (vec in (if (= in 1) 'none 7)))
          (define d (scan-dict 1 in v))
          (ref (ref d in (vec 0 0)) 1))"""
    )
    assert shrdlu.check_program(p_so) == []
    ev_so = shrdlu.eval_program(p_so, x)
    # t=0 (in=0): v=[0, 7] -> 7; t=1 (in=1): v=[1, 'none] -> 'none (idx 10);
    # t=2 (in=0): 7; t=3 (in=2): 7; t=4 (in=1): 'none (idx 10)
    assert ev_so.value.is_none is not None
    assert ev_so.value.is_none[0].tolist() == [False, True, False, False, True]
    assert ev_so.preds[0].tolist() == [7, 10, 7, 7, 10]

    # 2. Scalar-key add: element 1 becomes 'none once any matching write has 'none, element 0 stays valid!
    p_sa = shrdlu.parse_program(
        """(bgdn (n 5) (in 3) (out 10 none) (readout all)
          (define v (vec 1 (if (= (cur-pos) 2) 'none 2)))
          (define d (scan-dict 1 in v 'add))
          (ref (ref d in) 1))"""
    )
    assert shrdlu.check_program(p_sa) == []
    ev_sa = shrdlu.eval_program(p_sa, x)
    # key=0 written at t=0 ([1, 2]) and t=2 ([1, 'none]): at t=0 -> 2 (not none), at t=2 -> 'none!
    assert ev_sa.value.is_none is not None
    assert ev_sa.value.is_none[0].tolist() == [False, False, True, False, False]
    assert int(ev_sa.preds[0, 0].item()) == 2
    assert int(ev_sa.preds[0, 2].item()) == 10
    assert int(ev_sa.preds[0, 4].item()) == 4  # key=1 written at t=1 (2) and t=4 (2) -> 4

    # 3. Composite-key overwrite & add preserve per-element is_none too
    p_co = shrdlu.parse_program(
        """(bgdn (n 5) (in 3) (out 10 none) (readout all)
          (define k (vec in in))
          (define v (vec in (if (= in 1) 'none 7)))
          (define d (scan-dict 1 k v))
          (ref (ref d k (vec 0 0)) 1))"""
    )
    assert shrdlu.check_program(p_co) == []
    ev_co = shrdlu.eval_program(p_co, x)
    assert ev_co.value.is_none is not None
    assert ev_co.value.is_none[0].tolist() == [False, True, False, False, True]
    assert ev_co.preds[0].tolist() == [7, 10, 7, 7, 10]

    p_ca = shrdlu.parse_program(
        """(bgdn (n 5) (in 3) (out 10 none) (readout all)
          (define k (vec in in))
          (define v (vec 1 (if (= (cur-pos) 2) 'none 2)))
          (define d (scan-dict 1 k v 'add))
          (ref (ref d k) 1))"""
    )
    assert shrdlu.check_program(p_ca) == []
    ev_ca = shrdlu.eval_program(p_ca, x)
    assert ev_ca.value.is_none is not None
    assert ev_ca.value.is_none[0].tolist() == [False, False, True, False, False]
    assert int(ev_ca.preds[0, 4].item()) == 4


def test_nested_attend_fastpath_and_causal_soundness():
    """Bidirectional i-independent nested attend uses O(B*T^2) fast-path; causal nested attend stays exact."""
    gen = torch.Generator().manual_seed(304)
    x = torch.randn(4, 16, generator=gen)

    # Bidirectional i-independent inner attend: for each j1, count j2 with x[j2] < x[j1], then argmax over j1
    p_bidir = shrdlu.parse_program(
        """(btga (n 16) val (out 16) (readout all) bidirectional ape
          (attend (j1)
            (attend (j2) 0.0 (if (< (at j2 x) (at j1 x)) 1.0 0.0))
            (at j1 pos)))"""
    )
    ev_b = shrdlu.eval_program(p_bidir, x)
    # Maximum rank is the argmax of x!
    exp_b = x.argmax(dim=-1, keepdim=True).expand_as(x)
    assert torch.equal(ev_b.preds, exp_b)

    # Causal nested attend: inner attend over j2 <= i MUST respect i, NOT fast-path to j2 <= j1!
    p_causal = shrdlu.parse_program(
        """(btga (n 6) val (out real) (readout all) ape
          (attend (j1)
            0.0
            (attend (j2)
              (if (< (at j2 x) (at j1 x)) 0.0 -inf)
              (at j2 x)
              0.0)))"""
    )
    xc = torch.tensor([[3.0, 1.0, 2.0, 0.5, 4.0, 1.5]], dtype=torch.float64)
    ev_c = shrdlu.eval_program(p_causal, xc)
    row = xc[0].tolist()
    for i in range(6):
        vals = []
        for j1 in range(i + 1):
            cands = [row[j2] for j2 in range(i + 1) if row[j2] < row[j1]]
            vals.append(sum(cands) / len(cands) if cands else 0.0)
        assert float(ev_c.preds[0, i].item()) == pytest.approx(sum(vals) / len(vals), abs=1e-6)


def test_chunked_attend_matches_unchunked_exactly():
    """Chunked attend/attend~ (B*T*T > 8_000_000, T >= 1024) matches B=1 unchunked evaluation bit-for-bit."""
    gen = torch.Generator().manual_seed(305)
    B, T = 8, 1024  # B * T * T = 8_388_608 > 8_000_000 -> exercises both B and T_q chunking
    x = torch.randn(B, T, generator=gen, dtype=torch.float32)

    for src in (
        f"(btga (n {T}) val (out real) (readout last) bidirectional ape (mean x))",
        f"(btga (n {T}) val (out {T}) (readout last) ape (argmax-of x pos))",
        f"(btga (n {T}) val (out real) (readout last) ape (attend~ (j) (* (at j x) 0.5) (at j x)))",
    ):
        prog = shrdlu.parse_program(src)
        ev_chunked = shrdlu.eval_program(prog, x, dtype=torch.float32)
        # Compare slice 0 and slice B-1 against B=1 unchunked evaluation (1 * 1024^2 = 1M <= 8M)
        for bi in (0, B - 1):
            ev_ref = shrdlu.eval_program(prog, x[bi : bi + 1], dtype=torch.float32)
            if prog.out_kind == "real":
                assert torch.allclose(ev_chunked.preds[bi], ev_ref.preds[0], atol=1e-5)
            else:
                assert int(ev_chunked.preds[bi].item()) == int(ev_ref.preds[0].item())


# --- 6. Wave 4A regressions: let-bound (at j dict), nested (at outer_jvar), prev-in-attend,
#        if (vec bool)+(vec int), dynamic/empty paired?, O(B*T log T) _ScalarDictState & lookup-last ---

def test_wave4a_let_bound_at_j_dict_in_nested_attend():
    """Let-bound `(let ((dj (at j d))) (attend (k) ... (ref dj ...)))` preserves `j_idx` snapshot time."""
    seq_t = torch.tensor([[0, 1, 0, 2, 1], [2, 2, 1, 0, 2]], dtype=torch.long)
    for is_comp in (False, True):
        if is_comp:
            init_d = "(define d (scan-dict 1 (vec in (% in 2)) (cur-pos)))"
            q_e = "(vec (at k in) (% (at k in) 2))"
            exp_fn = lambda row, j, q: max((s for s in range(j + 1) if (row[s], row[s] % 2) == (q, q % 2)), default=-1)
        else:
            init_d = "(define d (scan-dict 1 in (cur-pos)))"
            q_e = "(at k in)"
            exp_fn = lambda row, j, q: max((s for s in range(j + 1) if row[s] == q), default=-1)
        src = f"""(hybrid (n 5) (in 3) (out 10) (readout all)
          {init_d}
          (attend (j)
            (if (= (at j (cur-pos)) 1) 0.0 -inf)
            (let ((dj (at j d)))
              (attend (k)
                (if (= (at k (cur-pos)) (cur-pos)) 0.0 -inf)
                (ref dj {q_e} -1)
                -1))
            -1))"""
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        ev = shrdlu.eval_program(prog, seq_t)
        for b in range(2):
            row = seq_t[b].tolist()
            for t in range(5):
                exp = -1 if t < 1 else exp_fn(row, 1, row[t])
                assert int(ev.preds[b, t].item()) == exp


def test_wave4a_strip_at_jvar_nested_outer_at():
    """`_strip_at_jvar_if_i_independent` handles nested `(at outer_jvar ...)` without shape/scoping bugs."""
    src = """(btga (n 5) val (out real) (readout all) bidirectional ape
      (attend (j1)
        0.0
        (attend (j2)
          0.0
          (+ (at j2 x) (at j1 (+ x (at j1 x)))))))"""
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [-1.0, 0.5, 2.5, -2.0, 4.0]], dtype=torch.float64)
    ev = shrdlu.eval_program(prog, x)
    # `(at j1 (+ x (at j1 x)))` evaluates `2 * x[j1]`; averaging `x[j2] + 2 * x[j1]` over j1, j2 = 3 * mean(x)
    expected = (3.0 * x.mean(dim=1, keepdim=True)).expand_as(x)
    assert torch.allclose(ev.preds, expected, atol=1e-6)


def test_wave4a_prev_inside_attend_with_at_j():
    """`prev` inside `attend` referencing `(at j ...)` aligns grid dims for scalar, vec, and default `'none` pad."""
    x = torch.tensor([[1, 2, 3, 0], [3, 1, 0, 2]], dtype=torch.long)

    # 1. Scalar with explicit pad
    p_sc = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 10) (readout all) bidirectional ape
          (attend (j) 0 (prev (+ in (at j in)) 1 0)))"""
    )
    assert shrdlu.check_program(p_sc) == []
    ev_sc = shrdlu.eval_program(p_sc, x)
    for b in range(2):
        row = x[b].tolist()
        for t in range(4):
            # Discrete attend with constant score 0 breaks tie by smallest j=0
            exp = 0 if t == 0 else (row[t - 1] + row[0])
            assert int(ev_sc.preds[b, t].item()) == exp

    # 2. Vector with explicit pad
    p_vec = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 10) (readout all) bidirectional ape
          (define v (attend (j) (real (at j pos)) (prev (vec in (at j in)) 1 (vec 0 0))))
          (+ (ref v 0) (ref v 1)))"""
    )
    assert shrdlu.check_program(p_vec) == []
    ev_vec = shrdlu.eval_program(p_vec, x)
    for b in range(2):
        row = x[b].tolist()
        for t in range(4):
            exp = 0 if t == 0 else (row[t - 1] + row[3])
            assert int(ev_vec.preds[b, t].item()) == exp

    # 3. Default `'none` pad
    p_none = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 10 none) (readout all) bidirectional ape
          (attend (j) (real (at j pos)) (prev (+ in (at j in)))))"""
    )
    assert shrdlu.check_program(p_none) == []
    ev_none = shrdlu.eval_program(p_none, x)
    assert ev_none.value.is_none is not None
    assert ev_none.value.is_none[:, 0].all()
    assert (~ev_none.value.is_none[:, 1:]).all()


def test_wave4a_if_vec_bool_and_vec_int_promotion():
    """`if` combining `(vec bool)` and `(vec int)` promotes to `int` (`torch.long`), never truncating ints to bool."""
    src = """(bgdn (n 4) (in 4) (out 10) (readout all)
      (define v (if (= in 0) (vec #t #f) (vec 2 3)))
      (+ (ref v 0) (ref v 1)))"""
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []
    x = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    ev = shrdlu.eval_program(prog, x)
    assert ev.env["v"].elem == "int"
    assert ev.env["v"].data.dtype == torch.long
    assert ev.preds[0].tolist() == [1, 5, 5, 1]


def test_wave4a_paired_dynamic_grid_and_empty_batches():
    """`paired?` supports dynamic per-(b,t) ks/vs, `[B, T, T, M]` grid ks/vs, and empty B=0 / T=0 tensors."""
    # 1. Dynamic ks/vs varying per (b, t)
    p_dyn = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (paired? (vec in (% (+ in 1) 4)) (vec (% (+ in 2) 4) 3) (prev in) 3))"""
    )
    assert shrdlu.check_program(p_dyn) == []
    x = torch.tensor([[0, 1, 2, 3], [2, 3, 1, 0]], dtype=torch.long)
    ev = shrdlu.eval_program(p_dyn, x)
    for b in range(2):
        row = x[b].tolist()
        for t in range(4):
            prev_v = None if t == 0 else row[t - 1]
            ks = [row[t], (row[t] + 1) % 4]
            vs = [(row[t] + 2) % 4, 3]
            exp = int(prev_v is not None and (prev_v, 3) in zip(ks, vs))
            assert int(ev.preds[b, t].item()) == exp

    # 2. Grid ks/vs inside `attend`
    p_grid = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape
          (attend (j)
            (if (paired? (vec (at j in) 0) (vec in 1) (at j in) in) (real (at j pos)) -inf)
            (at j pos)
            0))"""
    )
    assert shrdlu.check_program(p_grid) == []
    ev_g = shrdlu.eval_program(p_grid, x)
    assert ev_g.preds.tolist() == [[3, 3, 3, 3], [3, 3, 3, 3]]

    # 3. Empty B == 0 and T == 0 batches never raise IndexError
    p_lit = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (paired? (vec 0 2) (vec 1 3) in (prev in)))"""
    )
    ev_b0 = shrdlu.eval_program(p_lit, torch.empty((0, 4), dtype=torch.long))
    assert ev_b0.preds.shape == (0, 4)
    ev_t0 = shrdlu.eval_program(p_lit, torch.empty((2, 0), dtype=torch.long))
    assert ev_t0.preds.shape == (2, 0)
    ev_dyn_b0 = shrdlu.eval_program(p_dyn, torch.empty((0, 4), dtype=torch.long))
    assert ev_dyn_b0.preds.shape == (0, 4)
    ev_dyn_t0 = shrdlu.eval_program(p_dyn, torch.empty((2, 0), dtype=torch.long))
    assert ev_dyn_t0.preds.shape == (2, 0)


def test_wave4a_scalar_dict_o_bt_log_t_exact_parity_all_modes():
    """O(B * T log T) `_ScalarDictState` `ref` matches exact step-by-step reference across all modes/decays/nones."""
    gen = torch.Generator().manual_seed(4041)
    B, T = 4, 24
    # Token stream in 0..5, using 0 as reset trigger, 5 as 'none key/val trigger
    x = torch.randint(0, 6, (B, T), generator=gen)
    # Force reset at t=0 on row 0 and consecutive resets on row 1
    x[0, 0] = 0
    x[1, 3] = 0
    x[1, 4] = 0

    def _py_ref_scalar_dict(dec_mat, key_mat, kn_mat, val_mat, vn_mat, q_mat, qn_mat, mode, def_val, is_vec):
        out_v = []
        out_n = []
        for b in range(len(dec_mat)):
            st: dict = {}
            row_v, row_n = [], []
            for t in range(len(dec_mat[b])):
                d = dec_mat[b][t]
                if d == 0.0:
                    st = {}
                elif d != 1.0:
                    if is_vec:
                        st = {kk: ([vv * d for vv in v_arr], n_arr) for kk, (v_arr, n_arr) in st.items()}
                    else:
                        st = {kk: (vv * d, nn) for kk, (vv, nn) in st.items()}
                if not kn_mat[b][t]:
                    k = key_mat[b][t]
                    v = val_mat[b][t]
                    vn = vn_mat[b][t] if vn_mat is not None else (([False] * len(v)) if is_vec else False)
                    if mode == "overwrite":
                        if (not is_vec) and vn:
                            st.pop(k, None)
                        else:
                            st[k] = (list(v) if is_vec else v, list(vn) if is_vec else False)
                    elif mode == "add":
                        if k in st:
                            pv, pn = st[k]
                            if is_vec:
                                st[k] = ([a + c for a, c in zip(pv, v)], [a or c for a, c in zip(pn, vn)])
                            else:
                                st[k] = (pv + v, pn or vn)
                        else:
                            st[k] = (list(v) if is_vec else v, list(vn) if is_vec else vn)
                    elif mode == "flip":
                        if k in st:
                            pv, _ = st[k]
                            if is_vec:
                                st[k] = ([2.0 * c - a for a, c in zip(pv, v)], [False] * len(v))
                            else:
                                st[k] = (2.0 * v - pv, False)
                        else:
                            if is_vec:
                                st[k] = ([2.0 * c for c in v], [False] * len(v))
                            else:
                                st[k] = (2.0 * v, False)
                q = q_mat[b][t]
                if (not qn_mat[b][t]) and (q in st):
                    rv, rn = st[q]
                    row_v.append(list(rv) if is_vec else rv)
                    row_n.append(list(rn) if is_vec else rn)
                else:
                    row_v.append(list(def_val) if is_vec else def_val)
                    row_n.append(([False] * len(def_val)) if is_vec else (def_val is None))
            out_v.append(row_v)
            out_n.append(row_n)
        return out_v, out_n

    # Test overwrite, add, flip with mixed decays (0.0, 0.5, 1.0, -0.7), 'none keys, 'none values, negative keys, vec values
    cases = [
        ("ow_mixed_dec", "(define dec (cond ((= in 0) 0.0) ((= in 1) 0.5) ((= in 2) -0.7) (else 1.0)))", "overwrite", "(real (+ in 1))", "0.0", False),
        ("add_mixed_dec", "(define dec (cond ((= in 0) 0.0) ((= in 1) 0.5) ((= in 2) -0.7) (else 1.0)))", "add", "(real (+ in 1))", "0.0", False),
        ("flip_mixed_dec", "(define dec (cond ((= in 0) 0.0) ((= in 1) 0.5) ((= in 2) -0.7) (else 1.0)))", "flip", "(real (+ in 1))", "0.0", False),
        ("flip_01_reset", "(define dec (if (= in 0) 0 1))", "flip", "(real (+ in 1))", "0.0", False),
        ("add_vec_mixed", "(define dec (cond ((= in 0) 0.0) ((= in 1) 0.6) (else -0.8)))", "add", "(vec (real in) 1.5)", "(vec 0.0 0.0)", True),
        ("flip_vec_mixed", "(define dec (cond ((= in 0) 0.0) ((= in 1) 0.6) (else 1.0)))", "flip", "(vec (real in) 0.5)", "(vec 0.0 0.0)", True),
        ("ow_int_del_none", "(define dec (if (= in 0) 0 1))", "overwrite", "(if (= in 4) 'none (+ in 10))", "-99", False),
        ("add_vec_int_none", "(define dec (if (= in 0) 0 1))", "add", "(vec 1 (if (= in 4) 'none 2))", "(vec 0 0)", True),
    ]
    for name, dec_def, mode, val_e, def_e, is_vec in cases:
        mode_s = "" if mode == "overwrite" else f" '{mode}"
        ref_e = f"(ref d q {def_e})" if mode == "overwrite" else "(ref d q)"
        out_spec = "(out 2)" if is_vec else ("(out 30)" if "int_del" in name else "(out real)")
        sd_head = "scan-dict~" if "mixed" in name else "scan-dict"
        src = f"""(bgdn (n {T}) (in 6) {out_spec} (readout all)
          {dec_def}
          (define k (if (= in 5) 'none (- in 3)))
          (define q (if (= (prev in) 5) 'none (- (prev in 1 0) 3)))
          (define v {val_e})
          (define d ({sd_head} dec k v{mode_s}))
          {ref_e})"""
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == [], f"{name}: {shrdlu.check_program(prog)}"
        ev = shrdlu.eval_program(prog, x)

        dec_sv = ev.env["dec"]
        k_sv = ev.env["k"]
        q_sv = ev.env["q"]
        v_sv = ev.env["v"]
        use_real = ("mixed" in name) or (mode == "flip")
        vn_mat = None if (v_sv.is_none is None or use_real) else v_sv.is_none.tolist()
        kn_mat = k_sv.is_none.tolist() if k_sv.is_none is not None else [[False] * T for _ in range(B)]
        qn_mat = q_sv.is_none.tolist() if q_sv.is_none is not None else [[False] * T for _ in range(B)]
        def_py = [0.0, 0.0] if (is_vec and use_real) else ([0, 0] if is_vec else (-99 if "int_del" in name else 0.0))
        ref_v, ref_n = _py_ref_scalar_dict(
            dec_sv.data.to(torch.float64).tolist(),
            k_sv.data.tolist(),
            kn_mat,
            v_sv.data.to(torch.float64 if use_real else torch.long).tolist(),
            vn_mat,
            q_sv.data.tolist(),
            qn_mat,
            mode,
            def_py,
            is_vec,
        )
        got_t = ev.value.data.to(torch.float64)
        ref_t = torch.tensor(ref_v, dtype=torch.float64)
        if ev.value.is_none is not None and not use_real:
            got_n = ev.value.is_none.tolist()
            assert got_n == ref_n, f"{name} is_none mismatch"
            valid_m = ~ev.value.is_none
            assert torch.allclose(got_t[valid_m], ref_t[valid_m], atol=1e-6), f"{name} value mismatch"
        else:
            assert torch.allclose(got_t, ref_t, atol=1e-6), f"{name} value mismatch:\n{got_t[0]}\nvs\n{ref_t[0]}"

    # Large sequence T=2048 runs in O(B * T log T) without O(T^2) memory blowup
    T_big = 2048
    x_big = torch.randint(0, 32, (2, T_big), generator=gen)
    p_big = shrdlu.parse_program(
        f"""(bgdn (n {T_big}) (in 32) (out real) (readout last)
          (define d (scan-dict~ 0.99 (prev in) (real in) 'add))
          (ref d in))"""
    )
    ev_big = shrdlu.eval_program(p_big, x_big)
    assert ev_big.preds.shape == (2,) and torch.isfinite(ev_big.preds).all()


def test_wave4a_lookup_last_and_prev_same_fastpath_parity():
    """O(B * T log T) fast path for causal `lookup-last` & `prev-same` (`B*T*T > 500_000`) matches dense path bit-for-bit."""
    gen = torch.Generator().manual_seed(4042)
    B, T = 2, 520  # B * T * T = 540_800 > 500_000 (fast path); B=1 has 270_400 <= 500_000 (dense path!)
    x = torch.randint(0, 16, (B, T), generator=gen)

    cases = [
        # 1. Causal lookup-last (discrete int with 'none keys matching 'none!)
        f"(hybrid (n {T}) (in 16) (out {T} none) (readout all) (lookup-last (prev in) (cur-pos) (prev in 2) 'none))",
        # 2. Bidirectional prev-same (discrete int)
        f"(btga (n {T}) (in 16) (out {T} none) (readout all) bidirectional ape (prev-same in pos 'none))",
        # 3. Causal prev-same with real score cast `(real (at j (cur-pos)))` and vec values
        f"""(hybrid (n {T}) (in 16) (out 2) (readout all)
          (attend (j)
            (if (and (< (at j (cur-pos)) (cur-pos)) (= in (at j in))) (real (at j (cur-pos))) -inf)
            (at j (vec (real in) (real (cur-pos))))
            (vec -1.0 -1.0)))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        ev_fast = shrdlu.eval_program(prog, x)
        for bi in range(B):
            ev_dense = shrdlu.eval_program(prog, x[bi : bi + 1])
            assert torch.equal(ev_fast.preds[bi], ev_dense.preds[0])
            if ev_dense.logits is not None:
                assert ev_fast.logits is not None
                assert torch.allclose(ev_fast.logits[bi], ev_dense.logits[0], atol=1e-7)
            if ev_dense.value.is_none is not None:
                assert ev_fast.value.is_none is not None
                assert torch.equal(ev_fast.value.is_none[bi], ev_dense.value.is_none[0])


def test_wave5a_vec_of_const_fastpath_and_pattern2_single_alloc():
    """`ivar`-independent `vec-of` returns zero-copy `.expand` view (respecting shadowing); Pattern 2 handles invalid/none targets without clobbering index 0."""
    # 1. Zero-copy fast path on 50,304-vocab constant body (no 50k Python loop!)
    V = 50_304
    p_zero = shrdlu.parse_program(
        f"""(bgdn (n 4) (in 8) (out {V}) (readout all)
          (vec-of (c out) 0.0))"""
    )
    x = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    ev_zero = shrdlu.eval_program(p_zero, x)
    assert ev_zero.value.data.shape == (1, 4, V)
    assert ev_zero.value.data.stride(-1) == 0
    assert float(ev_zero.value.data.abs().max().item()) == 0.0

    # 2. Inner shadowing of `ivar` by `let` does NOT block fast path when `ivar` is not free;
    #    outer `ivar` in `let` RHS DOES block fast path!
    p_shad = shrdlu.parse_program(
        """(bgdn (n 4) (in 8) (out 50304) (readout all)
          (vec-of (c out) (let ((c (prev in))) c)))"""
    )
    ev_shad = shrdlu.eval_program(p_shad, x)
    assert ev_shad.value.data.stride(-1) == 0
    assert ev_shad.value.is_none is not None and ev_shad.value.is_none.stride(-1) == 0
    assert bool(ev_shad.value.is_none[0, 0, 0].item()) is True
    assert bool(ev_shad.value.is_none[0, 1, 0].item()) is False
    assert int(ev_shad.value.data[0, 1, 50303].item()) == 0

    p_free = shrdlu.parse_program(
        """(bgdn (n 4) (in 8) (out 5) (readout all)
          (vec-of (c out) (let ((c (+ c 1))) (real c))))"""
    )
    ev_free = shrdlu.eval_program(p_free, x)
    assert ev_free.value.data[0, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]

    # 3. Pattern 2 non-literal targets with valid index 0 alongside invalid/none targets does not clobber index 0
    p_p2 = shrdlu.parse_program(
        """(bgdn (n 4) (in 8) (out 6) (readout all)
          (define tgts (vec (prev in) 0 (- 0 1) 99))
          (vec-of (c out) (if (in? c tgts) 2.5 0.0)))"""
    )
    ev_p2 = shrdlu.eval_program(p_p2, torch.tensor([[3, 2, 1, 4]], dtype=torch.long))
    # t=0: tgts=['none, 0, -1, 99] -> only 0 is hit
    assert ev_p2.value.data[0, 0].tolist() == [2.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    # t=1: tgts=[3, 0, -1, 99] -> 0 and 3 are hit
    assert ev_p2.value.data[0, 1].tolist() == [2.5, 0.0, 0.0, 2.5, 0.0, 0.0]


def test_wave5a_empty_batch_len_domain_bindings():
    """`B == 0` does not crash on `define`/`let`/`let*` binding `(len ...)` or `(domain ...)`."""
    x_empty = torch.zeros((0, 4), dtype=torch.long)
    cases = [
        """(bgdn (n 4) (in 6) (out 3) (readout all)
          (define k (len (+ (vec in 1 2) 1)))
          (vec-of (i k) (real i)))""",
        """(bgdn (n 4) (in 6) (out 5) (readout all)
          (define d (domain (% in 5)))
          (vec-of (i d) 0.0))""",
        """(bgdn (n 4) (in 6) (out 5) (readout all)
          (let ((k (len (+ (vec in 1 2) 1)))
                (d (domain (% in 5))))
            (vec-of (i d) (real k))))""",
        """(bgdn (n 4) (in 6) (out 5) (readout all)
          (let* ((k (len (+ (vec in 1 2) 1)))
                 (d (domain (% in 5))))
            (vec-of (i d) (real k))))""",
    ]
    for src in cases:
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        ev = shrdlu.eval_program(prog, x_empty)
        assert ev.preds.shape[0] == 0


def test_wave5a_conditional_dict_if_and_bare_int_hole_and_vec_div_none():
    """`(if cond d1 d2)` works (including nested, let-bound, and inside attend); bare `(type int)` hole returns nullable int; vec `/` propagates `'none`."""
    x = torch.tensor([[0, 1, 2, 0, 1, 2], [1, 2, 0, 1, 2, 0]], dtype=torch.long)

    # 1. Nested `(if c1 d1 (if c2 d2 d3))` and `let`-bound conditional dict
    p_cd = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict~ 0.5 (prev in) 1.0 'add))
          (define d2 (scan-dict~ 0.9 (prev in) 10.0 'add))
          (define d3 (scan-dict 1 (prev in) 100.0))
          (let ((d (if (= in 0) d1 (if (= in 1) d2 d3))))
            (ref d in 0.0)))"""
    )
    assert shrdlu.check_program(p_cd) == []
    ev_cd = shrdlu.eval_program(p_cd, x)
    # Compare against explicit branch-wise evaluation
    p_ref = shrdlu.parse_program(
        """(bgdn (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict~ 0.5 (prev in) 1.0 'add))
          (define d2 (scan-dict~ 0.9 (prev in) 10.0 'add))
          (define d3 (scan-dict 1 (prev in) 100.0))
          (if (= in 0) (ref d1 in) (if (= in 1) (ref d2 in) (ref d3 in 0.0))))"""
    )
    ev_ref = shrdlu.eval_program(p_ref, x)
    assert torch.allclose(ev_cd.preds, ev_ref.preds, atol=1e-7)

    # Conditional dict inside `attend` with `(at j (if ...))` and `slice_env`
    p_cda = shrdlu.parse_program(
        """(hybrid (n 6) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 (prev in) (real (+ in 1))))
          (define d2 (scan-dict 1 (prev in) (real (+ in 10))))
          (define dc (if (= in 0) d1 d2))
          (attend (j) (if (= (at j in) in) 0.0 -inf) (ref (at j dc) in 0.0) 0.0))"""
    )
    assert shrdlu.check_program(p_cda) == []
    ev_cda = shrdlu.eval_program(p_cda, x)
    assert ev_cda.preds.shape == (2, 6)
    sliced = shrdlu.slice_env(ev_cda.env, 0, 1)
    assert sliced["dc"].dict_state.cond_mask.shape == (1, 6)

    # 2. Bare `(type int)` hole returns kind="int" with is_none=True
    p_hole = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (define h (? (from in) (type int)))
          (none? h))"""
    )
    assert shrdlu.check_program(p_hole) == []
    ev_hole = shrdlu.eval_program(p_hole, x[:, :4])
    assert ev_hole.env["h"].kind == "int"
    assert ev_hole.env["h"].is_none is not None and bool(ev_hole.env["h"].is_none.all().item())
    assert bool(ev_hole.preds.all().item())

    # 3. `'none` propagation on vec division (vec/scalar, scalar/vec, vec/vec)
    p_vdiv = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (/ (vec (prev in) (+ in 1)) 2.0))"""
    )
    ev_vd = shrdlu.eval_program(p_vdiv, x[:, :4])
    assert ev_vd.value.is_none is not None
    assert ev_vd.value.is_none[0, 0].tolist() == [True, False]
    assert ev_vd.value.is_none[0, 1].tolist() == [False, False]

    p_svdiv = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 2) (readout all)
          (/ (vec 2.0 4.0) (prev in)))"""
    )
    ev_svd = shrdlu.eval_program(p_svdiv, torch.tensor([[1, 2, 1, 2]], dtype=torch.long))
    assert ev_svd.value.is_none is not None
    assert ev_svd.value.is_none[0, 0].tolist() == [True, True]
    assert ev_svd.value.is_none[0, 1].tolist() == [False, False]


def test_wave6a_logic_vec_rejection_grid_vec_scan_and_deep_ast_no_recursion():
    """Wave 6A: vec rejected in not/2-arg and/or; vec scan inside attend; K=1200 pipes/+/cond/case without RecursionError."""
    # 1. [P0-7] `not`, 2-arg `and`, and 2-arg `or` reject `vec` operands; 1-arg folds & scalar operands pass
    for bad_expr in (
        "(not (vec #t #f))",
        "(and (vec #t #f) (vec #f #t))",
        "(or (vec #t #f) (vec #f #t))",
        "(and #t (vec #t #f))",
    ):
        p_bad = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2) (readout all) {bad_expr})")
        issues = shrdlu.check_program(p_bad)
        assert issues, f"expected check_program error for {bad_expr}"
        with pytest.raises(ValueError):
            shrdlu.eval_program(p_bad, torch.tensor([[0, 1, 2, 3]], dtype=torch.long))

    x4 = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    for ok_expr, expected in (
        ("(and (vec #t #f))", [[0, 0, 0, 0]]),
        ("(or (vec #t #f))", [[1, 1, 1, 1]]),
        ("(not (+ 'none 5))", [[1, 1, 1, 1]]),
        ("(and (+ 'none 5) #t)", [[0, 0, 0, 0]]),
    ):
        p_ok = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2) (readout all) {ok_expr})")
        assert shrdlu.check_program(p_ok) == []
        assert shrdlu.eval_program(p_ok, x4).preds.tolist() == expected

    # 2. [P1-1] `scan`/`scan~` of a `vec` inside `attend` (const, binary, time-varying decays + init)
    x_sc = torch.tensor([[1, 2, 1, 0], [0, 1, 3, 2]], dtype=torch.long)
    for dec_s, init_s in (
        ("0.5", ""),
        ("0.5", " (vec 1.0 2.0)"),
        ("(if (= in (at j in)) 0 1)", ""),
        ("(if (= in (at j in)) 0.3 0.7)", " (vec 0.5 -0.5)"),
    ):
        p_gvs = shrdlu.parse_program(
            f"(hybrid (n 4) (in 4) (out 2) (readout all)\n"
            f"  (attend (j) 0 (scan {dec_s} (vec (real (+ in (at j in))) 1.0){init_s})))"
        )
        assert shrdlu.check_program(p_gvs) == []
        ev_gvs = shrdlu.eval_program(p_gvs, x_sc)
        assert ev_gvs.logits is not None and ev_gvs.logits.shape == (2, 4, 2)
        # Exact manual reference: causal mean over j=0..t of s_t(j) = dec(t,j)*s_{t-1}(j) + [x[t]+x[j], 1.0]
        for b in range(2):
            seq = x_sc[b].tolist()
            for t in range(4):
                acc_v = [0.0, 0.0]
                for j in range(t + 1):
                    s = [1.0, 2.0] if init_s == " (vec 1.0 2.0)" else ([0.5, -0.5] if "0.5 -0.5" in init_s else [0.0, 0.0])
                    for u in range(t + 1):
                        if dec_s == "0.5":
                            d = 0.5
                        elif "0 1" in dec_s:
                            d = 0.0 if seq[u] == seq[j] else 1.0
                        else:
                            d = 0.3 if seq[u] == seq[j] else 0.7
                        s = [d * s[0] + float(seq[u] + seq[j]), d * s[1] + 1.0]
                    acc_v[0] += s[0] / (t + 1)
                    acc_v[1] += s[1] / (t + 1)
                assert torch.allclose(
                    ev_gvs.logits[b, t], torch.tensor(acc_v, dtype=ev_gvs.logits.dtype), atol=1e-9
                )

    # 3. [P0-3 Perf] K=1200 `->` pipe with trailing `(argmax)`, left-nested binary `+`, `cond`, and `case`
    K = 1200
    x_tiny = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    # (a) `->` pipe with 1200 `(+ ...)` steps followed by trailing `(argmax)`
    pipe_steps = " ".join("(+ (vec 0.0 1.0))" for _ in range(K))
    p_pipe = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2) (readout all) (-> (vec 100.0 0.0) {pipe_steps} (argmax)))"
    )
    assert shrdlu.check_program(p_pipe) == []
    assert shrdlu.eval_program(p_pipe, x_tiny).preds.tolist() == [[1, 1, 1, 1]]
    assert shrdlu.program_dof(p_pipe) == 1

    # (b) Raw left-nested 1200-deep binary `(+ (+ ... (+ 1 1) ...) 1)`
    add_expr = "1"
    for _ in range(K):
        add_expr = f"(+ {add_expr} 1)"
    p_add = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2000) (readout all) {add_expr})")
    assert shrdlu.check_program(p_add) == []
    assert shrdlu.eval_program(p_add, x_tiny).preds.tolist() == [[K + 1] * 4]
    assert shrdlu.program_dof(p_add) == 0

    # (c) 1200-clause `cond`
    cond_clauses = " ".join(f"((= in {i + 10}) {i})" for i in range(K))
    p_cond = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2000) (readout all) (cond {cond_clauses} ((= in 2) 42) (else 7)))"
    )
    assert shrdlu.check_program(p_cond) == []
    assert shrdlu.eval_program(p_cond, x_tiny).preds.tolist() == [[7, 7, 42, 7]]
    assert shrdlu.program_dof(p_cond) > 0

    # (d) 1200-clause `case`
    case_clauses = " ".join(f"({i + 10} {i})" for i in range(K))
    p_case = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2000) (readout all) (case in {case_clauses} (3 99) (else 5)))"
    )
    assert shrdlu.check_program(p_case) == []
    assert shrdlu.eval_program(p_case, x_tiny).preds.tolist() == [[5, 5, 5, 99]]
    assert shrdlu.program_dof(p_case) > 0


def test_wave7a_none_payload_zeroing_paired_float_and_pos_hygiene():
    """Wave 7A [P0-2, P1-2, P1-5, P1-6, P1-7]: `'none` zeroing, `cond`/`case` decay, `pos` hygiene, float `paired?`, static checks."""
    x = torch.tensor([[1, 2, 3, 0], [3, 0, 2, 1]], dtype=torch.long)

    # 1. [P0-2] Arithmetic operators zero `data` where `is_none` is True, and numeric sinks mask `is_none` to 0
    for src, t0_expect in (
        ("(bgdn (n 4) (in 4) (out 50) (readout all) (prefix-sum (+ 10 (prev in 1))))", 0),
        ("(bgdn (n 4) (in 4) (out 5) (readout all) (scan-group (mod+ 5) (+ 10 (prev in 1))))", 0),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (argmax (vec (+ 10 (prev in 1)) 1)))", 1),
        ("(bgdn (n 4) (in 4) (out real) (readout all) (dot (vec (+ 10 (prev in 1)) 1.0) (vec 1.0 1.0)))", 1.0),
        ("(bgdn (n 4) (in 4) (out real) (readout all) (=~ (+ 10 (prev in 1)) 0.0))", 1.0),
        ("(bgdn (n 4) (in 4) (out real) (readout all) (if~ 0.5 (+ 10.0 (real (prev in 1))) 2.0))", 1.0),
    ):
        p = shrdlu.parse_program(src)
        assert shrdlu.check_program(p) == []
        ev = shrdlu.eval_program(p, x)
        if isinstance(t0_expect, float):
            assert torch.allclose(ev.preds[:, 0], torch.full((2,), t0_expect, dtype=ev.preds.dtype), atol=1e-6), src
        else:
            assert ev.preds[:, 0].tolist() == [t0_expect, t0_expect], src

    # Direct check that arithmetic ops zero underlying data at 'none positions
    for op_e in ("(+ 10 (prev in 1))", "(- 10 (prev in 1))", "(* 10 (prev in 1))", "(/ 10.0 (real (prev in 1)))", "(max 10 (prev in 1))", "(min -10 (prev in 1))"):
        p_op = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out real) (readout all) {op_e})")
        ev_op = shrdlu.eval_program(p_op, x)
        assert ev_op.value.is_none is not None and bool(ev_op.value.is_none[:, 0].all().item())
        assert torch.all(ev_op.value.data[:, 0] == 0), f"non-zero payload leaked in {op_e}: {ev_op.value.data[:, 0]}"

    # 2. [P1-2] `_classify_scan_dict_decay` handles unexpanded `cond` and `case`
    from tga_algzoo.shrdlu.check import _classify_scan_dict_decay

    cond_dec = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 4) (readout all) (cond ((= in 0) 0) (else 1)))").body[0]
    case_dec = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 4) (readout all) (case in (0 0) (else 1)))").body[0]
    cond_signed = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 4) (readout all) (cond ((= in 0) -1) (else 1)))").body[0]
    assert _classify_scan_dict_decay(cond_dec, "int", lambda _: None) == "unit_nonneg"
    assert _classify_scan_dict_decay(case_dec, "int", lambda _: None) == "unit_nonneg"
    assert _classify_scan_dict_decay(cond_signed, "int", lambda _: None) == "unit_signed"

    # 3. [P1-5] `_MacroExpander` & `simplify_shrdlu` hygiene when `pos` is shadowed
    for src_pos, expected in (
        ("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (let ((pos 0)) (gather in pos)))", [[1, 1, 1, 1], [3, 3, 3, 3]]),
        ("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (let ((pos 2)) (gather in pos)))", [[3, 3, 3, 3], [2, 2, 2, 2]]),
        ("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (let* ((pos 2)) (gather in pos)))", [[3, 3, 3, 3], [2, 2, 2, 2]]),
        ("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (define pos 2) (gather in pos))", [[3, 3, 3, 3], [2, 2, 2, 2]]),
        ("(btga (n 4) (in 4) (out 3) (readout all) bidirectional ape (vec-of (pos 3) (gather in pos)))", None),
    ):
        p_pos = shrdlu.parse_program(src_pos)
        assert shrdlu.check_program(p_pos) == []
        ev_pos = shrdlu.eval_program(p_pos, x)
        if expected is not None:
            assert ev_pos.preds.tolist() == expected, f"pos shadow failed for {src_pos}: {ev_pos.preds.tolist()}"
            p_simp = shrdlu_opt.simplify_shrdlu(p_pos)
            assert shrdlu.eval_program(p_simp, x).preds.tolist() == expected
        else:
            assert ev_pos.logits is not None
            assert ev_pos.logits[0, 0].tolist() == [1.0, 2.0, 3.0]
            assert ev_pos.logits[1, 3].tolist() == [3.0, 0.0, 2.0]

    # 4. [P1-6] `paired?` compares floats with `torch.isclose` instead of truncating to long
    xf = torch.tensor([[0.0, 0.25, 0.5, 1.75]], dtype=torch.float64)
    p_pf_lit = shrdlu.parse_program(
        "(btga (n 4) val (out 2) (readout all) (if (paired? (vec 0.25 1.75) (vec 0.5 2.0) x (+ x 0.25)) 1 0))"
    )
    assert shrdlu.check_program(p_pf_lit) == []
    assert shrdlu.eval_program(p_pf_lit, xf).preds.tolist() == [[0, 1, 0, 1]]

    p_pf_dyn = shrdlu.parse_program(
        """(btga (n 4) val (out 2) (readout all)
          (define ks (vec 0.25 (+ 1.5 0.25)))
          (define vs (vec 0.5 (+ 1.5 0.5)))
          (if (paired? ks vs x (+ x 0.25)) 1 0))"""
    )
    assert shrdlu.check_program(p_pf_dyn) == []
    assert shrdlu.eval_program(p_pf_dyn, xf).preds.tolist() == [[0, 1, 0, 1]]

    # 5. [P1-7] Missing static validations in `check.py`
    bad_programs = [
        # (a) vec-of static bound checked at i = C - 1 as well as i = 0
        "(bgdn (n 5) (in 4) (out 4) (readout all) (vec-of (i 4) (prev in (- 1 i))))",
        # (b) prev / attend pad/default type mismatch
        "(bgdn (n 5) (in 4) (out 4) (readout all) (prev in 1 (vec 0 1)))",
        "(bgdn (n 5) (in 4) (out 4) (readout all) (prev in 1 0.5))",
        "(hybrid (n 5) (in 4) (out 4) (readout all) (attend (j) 0 (at j in) (vec 0 1)))",
        "(hybrid (n 5) (in 4) (out 4) (readout all) (attend (j) 0 (at j in) 0.5))",
        # (c) 1-arg max/min/argmax/argmin on empty (vec)
        "(bgdn (n 5) (in 4) (out real) (readout all) (max (vec)))",
        "(bgdn (n 5) (in 4) (out real) (readout all) (min (vec)))",
        "(bgdn (n 5) (in 4) (out 4) (readout all) (argmax (vec)))",
        "(bgdn (n 5) (in 4) (out 4) (readout all) (argmin (vec)))",
    ]
    for bad in bad_programs:
        issues = shrdlu.check_program(shrdlu.parse_program(bad))
        assert issues, f"expected static validation error for {bad!r}"


def test_wave7a_perf_sparse_add_attend_chunk_depth1200_and_vec_key_scan_dict():
    """Wave 7A [P0-1, P0-3, P1-2 Perf]: sparse in-place `+`, `attend` `L_eff` chunking, depth-1200 `if`/`or`, O(B*T log T) vec-key `scan-dict`."""
    from tga_algzoo.shrdlu.eval import _ScalarDictState

    # 1. [P0-1a] Sparse in-place `vote` + `one-hot` accumulation in `+` on V=50_304 (including duplicate targets & mixed terms)
    V_big = 50_304
    K_sp = 100
    terms = "\n".join(
        f"        (+ (vote (= in {i % 4}) (vec {(i * 7) % 100} {(i * 7) % 100} {(i * 13 + 1) % 100}) 0.25))"
        for i in range(K_sp)
    )
    src_sp = f"""(bgdn (n 8) (tokenizer "mock/sp50k") (readout all)
      (-> (vec-of (c out) 0.0)
{terms}
        (+ (* (one-hot in) 2.0))
        (+ (one-hot (prev in)))))"""
    p_sp = shrdlu.parse_program(src_sp)
    x_sp = torch.tensor([[0, 1, 2, 3, 0, 2, 1, 3]], dtype=torch.long)
    ev_sp = shrdlu.eval_program(p_sp, x_sp, vocab_size=V_big)
    assert ev_sp.logits is not None and ev_sp.logits.shape == (1, 8, V_big)
    # Verify exact accumulated values at t=1 (in=1, prev in=0)
    expected_t1 = torch.zeros(V_big, dtype=ev_sp.logits.dtype)
    for i in range(K_sp):
        if i % 4 == 1:
            for tgt in {(i * 7) % 100, (i * 13 + 1) % 100}:
                expected_t1[tgt] += 0.25
    expected_t1[1] += 2.0
    expected_t1[0] += 1.0
    assert torch.allclose(ev_sp.logits[0, 1], expected_t1, atol=1e-9)

    # 2. [P0-1b] `attend` chunking divides `b_step` by `L_eff` for large `V`
    p_att = shrdlu.parse_program(
        '(hybrid (n 16) (tokenizer "mock/att") (readout last) (mean (one-hot in)))'
    )
    x_att = torch.randint(0, 8, (4, 16), generator=torch.Generator().manual_seed(7001))
    # 4 * 16 * 16 * 50_304 = 51.5M > 8M -> exercises L_eff chunking path!
    ev_att = shrdlu.eval_program(p_att, x_att, vocab_size=V_big)
    assert ev_att.logits is not None and ev_att.logits.shape == (4, V_big)
    for b in range(4):
        for c in range(8):
            exp_freq = float((x_att[b] == c).sum().item()) / 16.0
            assert abs(float(ev_att.logits[b, c].item()) - exp_freq) < 1e-9

    # 3. [P0-3] Iterative depth-1200 right-nested `if` and left-nested `or` chains across parse/format/check/eval/opt
    K = 1200
    x_tiny = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    if_expr = "7"
    for i in range(K - 1, -1, -1):
        if_expr = f"(if (= in {i + 10}) {i} {if_expr})"
    p_if = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2000) (readout all) {if_expr})")
    assert shrdlu.check_program(p_if) == []
    assert shrdlu.eval_program(p_if, x_tiny).preds.tolist() == [[7, 7, 7, 7]]
    fmt_if = shrdlu.format_program(p_if)
    assert "(if " in fmt_if
    simp_if = shrdlu_opt.simplify_shrdlu(p_if)
    assert shrdlu.eval_program(simp_if, x_tiny).preds.tolist() == [[7, 7, 7, 7]]

    or_expr = "(= in 2)"
    for i in range(K):
        or_expr = f"(or {or_expr} (= in {i + 10}))"
    p_or = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 2) (readout all) (if {or_expr} 1 0))")
    assert shrdlu.check_program(p_or) == []
    assert shrdlu.eval_program(p_or, x_tiny).preds.tolist() == [[0, 0, 1, 0]]
    fmt_or = shrdlu.format_program(p_or)
    assert "(or " in fmt_or
    simp_or = shrdlu_opt.simplify_shrdlu(p_or)
    assert shrdlu.eval_program(simp_or, x_tiny).preds.tolist() == [[0, 0, 1, 0]]

    # 4. [P1-2] Vector-key `scan-dict` uses O(B * T log T) `_ScalarDictState` for L_k <= 8 (all modes & decays!)
    x_vk = torch.randint(0, 6, (4, 32), generator=torch.Generator().manual_seed(7002))
    for mode_s in ("'overwrite", "'add", "'flip"):
        for dec_s in ("1", "(if (= in 0) 0 1)", "0.85"):
            val_e = "(real (+ in 1))" if (mode_s == "'flip" or dec_s == "0.85") else "(+ in 1)"
            out_s = "real" if (mode_s == "'flip" or dec_s == "0.85") else "200"
            src_vk = f"""(bgdn (n 32) (in 6) (out {out_s}) (readout all)
              (define d (scan-dict {dec_s} (vec (prev in 2) (prev in 1)) {val_e} {mode_s}))
              (ref d (vec (prev in 1) in)))"""
            p_vk = shrdlu.parse_program(src_vk)
            assert shrdlu.check_program(p_vk) == []
            ev_vk = shrdlu.eval_program(p_vk, x_vk)
            assert isinstance(ev_vk.env["d"].dict_state, _ScalarDictState), f"expected _ScalarDictState for {mode_s}/{dec_s}"

    # Verify exactness against a pure Python reference on bigram induction + grid query inside `attend`
    p_vk_ref = shrdlu.parse_program(
        """(bgdn (n 16) (in 4) (out 4 none) (readout all)
          (define d (scan-dict (if (= in 0) 0 1) (vec (prev in 2) (prev in 1)) in 'overwrite))
          (ref d (vec (prev in 1) in)))"""
    )
    x_bi = torch.randint(0, 4, (3, 16), generator=torch.Generator().manual_seed(7003))
    ev_bi = shrdlu.eval_program(p_vk_ref, x_bi)
    assert isinstance(ev_bi.env["d"].dict_state, _ScalarDictState)
    for b in range(3):
        row = x_bi[b].tolist()
        mem: dict[tuple[int, int], int] = {}
        for t in range(16):
            if row[t] == 0:
                mem.clear()
            if t >= 2:
                mem[(row[t - 2], row[t - 1])] = row[t]
            got = int(ev_bi.preds[b, t].item())
            exp = mem.get((row[t - 1], row[t]), 4) if t >= 1 else 4
            assert got == exp, f"bigram scan-dict mismatch at b={b}, t={t}: got={got}, exp={exp}"


def test_wave8a_correctness_and_perf():
    """Wave 8A: opt core-named bindings, scan-dict in attend, scan real init, depth-1200, O(K) opt, bmm attend, Python vote dedup."""
    import time

    # 1. [P0-1] `_collect_free_refs` keeps user bindings named `sum`/`count`/`min`/`max`/etc.
    src_core_names = """(bgdn (n 4) (in 4) (out 20) (readout all)
      (define sum (+ in 1))
      (define count (* sum 2))
      (define min (+ count 1))
      (define max (+ min 1))
      max)"""
    p_cn = shrdlu.parse_program(src_core_names)
    assert shrdlu.check_program(p_cn) == []
    assert shrdlu_opt.lint_shrdlu(p_cn) == []
    s_cn = shrdlu_opt.simplify_shrdlu(p_cn)
    x4 = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    assert torch.equal(shrdlu.eval_program(p_cn, x4).preds, shrdlu.eval_program(s_cn, x4).preds)

    # 2. [P0-4] `scan-dict` inside `attend` with grid-dependent `[B, T, T]` scalar key & vec key
    src_sd_sc = """(hybrid (n 5) (in 4) (out 10 none) (readout all)
      (attend (j) 0 (ref (scan-dict 1 (+ in (at j in)) in) (+ in (at j in)))))"""
    p_sd_sc = shrdlu.parse_program(src_sd_sc)
    assert shrdlu.check_program(p_sd_sc) == []
    x5 = torch.tensor([[1, 2, 0, 3, 1], [0, 0, 2, 1, 3]], dtype=torch.long)
    ev_sd_sc = shrdlu.eval_program(p_sd_sc, x5)
    # At every (b, t), for every j <= t, `scan-dict` writes key `in[t] + in[j]` -> `in[t]`, then reads the same key, so result is `in[t]`!
    assert torch.equal(ev_sd_sc.preds, x5)

    # Non-trivial grid-dependent scalar key where query differs from current write key (`add` mode)
    src_sd_add = """(hybrid (n 5) (in 4) (out real) (readout all)
      (attend (j) (if (= (at j in) in) 0.0 -inf)
        (ref (scan-dict 1 (+ in (at j in)) 1.0 'add) (+ in (at j in)))))"""
    p_sd_add = shrdlu.parse_program(src_sd_add)
    assert shrdlu.check_program(p_sd_add) == []
    ev_sd_add = shrdlu.eval_program(p_sd_add, x5)
    for b in range(2):
        row = x5[b].tolist()
        for t in range(5):
            # Winning j <= t are those with row[j] == row[t]; for any such j, in[s] + in[j] == 2*row[t] iff row[s] == row[t]
            exp_cnt = float(sum(1 for s in range(t + 1) if row[s] == row[t]))
            assert abs(float(ev_sd_add.preds[b, t].item()) - exp_cnt) < 1e-6

    # Grid-dependent vector key `[B, T, T, 2]` inside `attend`
    src_sd_vk = """(hybrid (n 5) (in 4) (out 10 none) (readout all)
      (attend (j) 0 (ref (scan-dict 1 (vec in (at j in)) in) (vec in (at j in)))))"""
    p_sd_vk = shrdlu.parse_program(src_sd_vk)
    assert shrdlu.check_program(p_sd_vk) == []
    assert torch.equal(shrdlu.eval_program(p_sd_vk, x5).preds, x5)

    # 3. [P1-2] `scan` type inference includes `real` `init`
    p_sc_r = shrdlu.parse_program("(bgdn (n 4) (in 4) (out real) (readout all) (scan 1 in 0.5))")
    t_sc_r, errs_sc_r = shrdlu.infer_types(p_sc_r)
    assert errs_sc_r == [] and t_sc_r.kind == "real"
    p_sc_vr = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 2) (readout all) (scan 1 (vec in 1) (vec 0.5 0.0)))")
    t_sc_vr, errs_sc_vr = shrdlu.infer_types(p_sc_vr)
    assert errs_sc_vr == [] and t_sc_vr.kind == "vec" and t_sc_vr.elem == "real"

    # 4. [P0-1 Perf & P1-1 Perf] Depth-1200 `Program.copy()`, `_refs_under_bound`, `_deep_copy_expr`, O(K) `simplify_shrdlu`
    K = 1200
    deep_if = "7"
    for i in range(K - 1, -1, -1):
        deep_if = f"(if (= in {i + 10}) {i} {deep_if})"
    p_deep = shrdlu.parse_program(
        f"(bgdn (n 4) (in 4) (out 2000) (readout all)\n"
        f"  (define a (+ in 1))\n"
        f"  (define b (+ in 1))\n"
        f"  (define d (scan-dict 1 in {deep_if}))\n"
        f"  (let ((a 5)) (+ {deep_if} (ref d in 0))))"
    )
    p_copy = p_deep.copy()
    assert p_copy.body == p_deep.body
    assert not shrdlu_opt._refs_under_bound(p_deep.body[-1], "b", "a")
    assert shrdlu_opt._refs_under_bound(["let", [["a", 5]], ["+", p_deep.body[-1], "b"]], "b", "a")
    t0 = time.perf_counter()
    s_deep = shrdlu_opt.simplify_shrdlu(p_deep)
    assert shrdlu.eval_program(s_deep, x4).preds.tolist() == shrdlu.eval_program(p_deep, x4).preds.tolist()
    # 1500 sequential defines with duplicates & redefinitions stay fast O(K)
    defs_k = "\n".join(f"  (define u{i} (+ in {i % 50}))" for i in range(1500))
    p_many = shrdlu.parse_program(f"(bgdn (n 4) (in 4) (out 200) (readout all)\n{defs_k}\n  (+ u0 u1499))")
    t1 = time.perf_counter()
    s_many = shrdlu_opt.simplify_shrdlu(p_many)
    elapsed = time.perf_counter() - t1
    assert elapsed < 3.0, f"simplify_shrdlu O(K) regressed: {elapsed:.2f}s"
    assert torch.equal(shrdlu.eval_program(p_many, x4).preds, shrdlu.eval_program(s_many, x4).preds)

    # 5. [P1-2 Perf] `torch.bmm` key-only `attend` & `attend~` (with and without `is_none`, discrete & continuous)
    x_att = torch.tensor([[0, 1, 2, 1, 3, 2, 0, 1], [3, 2, 1, 0, 1, 2, 3, 0]], dtype=torch.long)
    for src_a in (
        '(hybrid (n 8) (in 4) (out 4) (readout all) (attend~ (j) (if (= (at j in) in) 2.0 0.0) (at j (one-hot in 4))))',
        '(hybrid (n 8) (in 4) (out 4) (readout all) (attend (j) (if (= (at j in) in) 1.0 -inf) (at j (one-hot in 4))))',
        '(hybrid (n 8) (in 4) (out 2) (readout all) (attend (j) 0.0 (at j (vec (prev in) 1))))',
        '(hybrid (n 8) (in 4) (out 2) (readout all) (attend~ (j) 0.0 (at j (vec (real (prev in)) 1.0))))',
    ):
        pa = shrdlu.parse_program(src_a)
        assert shrdlu.check_program(pa) == []
        ev_a = shrdlu.eval_program(pa, x_att)
        assert ev_a.value.kind == "vec"
    # Verify key-only bmm matches exact softmax weights on V=50_304
    V_big = 50_304
    p_bmm = shrdlu.parse_program(
        '(hybrid (n 8) (tokenizer "mock/bmm") (readout last) (attend~ (j) (if (= (at j in) in) 1.0 0.0) (at j (one-hot in))))'
    )
    ev_bmm = shrdlu.eval_program(p_bmm, x_att, vocab_size=V_big)
    assert ev_bmm.logits is not None and ev_bmm.logits.shape == (2, V_big)
    for b in range(2):
        row = x_att[b].tolist()
        sc = torch.tensor([1.0 if row[j] == row[-1] else 0.0 for j in range(8)], dtype=torch.float64)
        w = torch.softmax(sc, dim=0)
        for tok in range(4):
            exp_w = sum(float(w[j].item()) for j in range(8) if row[j] == tok)
            assert abs(float(ev_bmm.logits[b, tok].item()) - exp_w) < 1e-6

    # 6. [P2-2 Perf] Python `u_tids` dedup in sparse `+` (single target, dup targets, float-int, non-int float, 'none, out-of-range)
    p_vdedup = shrdlu.parse_program(
        """(bgdn (n 4) (tokenizer "mock/vdedup") (readout all)
          (-> (vec-of (c out) 0.0)
              (+ (vote #t (vec 2) 1.5))
              (+ (vote #t (vec 1 1 1.0 1.5 'none -1 99999 3.0) 2.0))))"""
    )
    ev_vd = shrdlu.eval_program(p_vdedup, x4, vocab_size=16)
    assert ev_vd.logits is not None
    assert abs(float(ev_vd.logits[0, 0, 1].item()) - 2.0) < 1e-9
    assert abs(float(ev_vd.logits[0, 0, 2].item()) - 1.5) < 1e-9
    assert abs(float(ev_vd.logits[0, 0, 3].item()) - 2.0) < 1e-9
    assert abs(float(ev_vd.logits[0, 0, 0].item()) - 0.0) < 1e-9


def test_wave9a_correctness_and_perf_shrdlu():
    """Wave 9A [P0-1, P0-2, P0-3, P1-10, P2-4, P2-12, P2-13, P2-14]: eval/check/opt fixes."""
    import time

    x4 = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1]], dtype=torch.long)

    # 1. [P0-1] `scan` int/real & vec-elem parity across check_program and eval_program (all 4 audit repros)
    p_s1 = shrdlu.parse_program("(bgdn (n 4) (in 4) (out real) (readout all) (prev (scan 2 1) 1))")
    t_s1, errs_s1 = shrdlu.infer_types(p_s1)
    assert errs_s1 == [] and t_s1.kind == "real"
    ev_s1 = shrdlu.eval_program(p_s1, x4)
    assert ev_s1.value.kind == "real" and ev_s1.value.is_none is None
    assert torch.allclose(ev_s1.value.data[0], torch.tensor([0.0, 1.0, 3.0, 7.0], dtype=torch.float64))

    p_s2 = shrdlu.parse_program("(bgdn (n 4) (in 4) (out real) (readout all) (prev (scan 1.0 1) 1))")
    t_s2, errs_s2 = shrdlu.infer_types(p_s2)
    assert errs_s2 == [] and t_s2.kind == "real"
    ev_s2 = shrdlu.eval_program(p_s2, x4)
    assert ev_s2.value.kind == "real" and ev_s2.value.is_none is None
    assert torch.allclose(ev_s2.value.data[0], torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64))

    p_s3 = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 2) (readout all) (prev (scan 1 (vec 1 2)) 1))")
    t_s3, errs_s3 = shrdlu.infer_types(p_s3)
    assert errs_s3 == [] and t_s3.kind == "vec" and t_s3.elem == "int"
    ev_s3 = shrdlu.eval_program(p_s3, x4)
    assert ev_s3.value.kind == "vec" and ev_s3.value.elem == "int"
    assert ev_s3.value.is_none is not None and bool(ev_s3.value.is_none[0, 0].all())
    assert not bool(ev_s3.value.is_none[0, 1:].any())
    assert ev_s3.value.data[0, 1:].tolist() == [[1, 2], [2, 4], [3, 6]]

    # 4th repro: `(scan 0.5 (vec in 1))` is `(vec real)` so `scan-dict` rejects it as a key!
    p_s4 = shrdlu.parse_program("(bgdn (n 4) (in 4) (out 4) (readout all) (ref (scan-dict 1 (scan 0.5 (vec in 1)) in) (vec 1 1) 0))")
    errs_s4 = shrdlu.check_program(p_s4)
    assert any("key must be int or vec of int/bool" in e for e in errs_s4), f"expected key error, got {errs_s4}"

    # 2. [P0-2 Perf] Depth-1250+ expanded `cond`/`if` inside `attend` never hits RecursionError in `_mentions_any_var` / `_collect_cacheable_at_subexprs`
    K = 1260
    deep_cond = " ".join(f"((= (at j in) {i + 10}) {i})" for i in range(K))
    p_deep_at = shrdlu.parse_program(
        f"(hybrid (n 4) (in 4) (out 2000) (readout all) (attend (j) 0 (cond {deep_cond} (else (at j in)))))"
    )
    ev_deep_at = shrdlu.eval_program(p_deep_at, x4)
    assert torch.equal(ev_deep_at.preds, x4[:, :1].expand_as(x4))

    # 3. [P0-2 Correctness] `v_key_only` `attend` / `attend~` does NOT leak `0.0 * (-inf) = NaN` across causal mask
    for op_a in ("attend", "attend~"):
        p_inf = shrdlu.parse_program(
            f"""(hybrid (n 4) (in 4) (out 2) (readout all)
              (define vv (vec (if (= in 3) -inf 1.0) (if (= in 3) (/ 1.0 0.0) 2.0)))
              ({op_a} (j) (if (= (at j in) 3) -inf 0.0) (at j vv)))"""
        )
        assert shrdlu.check_program(p_inf) == []
        ev_inf = shrdlu.eval_program(p_inf, x4)
        assert torch.isfinite(ev_inf.value.data).all(), f"{op_a} leaked NaN/inf: {ev_inf.value.data}"
        assert torch.allclose(ev_inf.value.data[0, :3], torch.tensor([[1.0, 2.0]] * 3, dtype=torch.float64))

    # 4. [P0-3 Correctness] `_match_lookup_last_or_prev_same` refuses fast path when `pos` is shadowed (B*T*T > 500_000!)
    x_big = torch.zeros((4, 400), dtype=torch.long)
    x_big[:, 0] = 1
    x_big[:, 1] = 2
    x_big[:, 2] = 1
    p_sh_pos = shrdlu.parse_program(
        """(btga (n 400) (in 4) (out 4 none) (readout all) ape
          (define pos (- 400 pos))
          (attend (j) (if (= in (at j in)) (at j pos) -inf) (at j (prev in 1 0))))"""
    )
    assert shrdlu.check_program(p_sh_pos) == []
    ev_sh_pos = shrdlu.eval_program(p_sh_pos, x_big)
    # Because `pos` is reversed (`400 - t`), the HIGHEST `at j pos` among matching `j <= t` is the FIRST occurrence (j=0 -> prev=0), NOT last (j=2 -> prev=2)!
    assert int(ev_sh_pos.preds[0, 2].item()) == 0

    # 5. [P1-10 Correctness] `opt.py` `let*` propagates `pos_shadowed` across sequential bindings
    p_ls_pos = shrdlu.parse_program(
        "(btga (n 4) (in 4) (out 4 none) (readout all) bidirectional ape (let* ((pos 1) (v (gather in pos))) v))"
    )
    assert shrdlu.check_program(p_ls_pos) == []
    s_ls_pos = shrdlu_opt.simplify_shrdlu(p_ls_pos)
    ev_orig = shrdlu.eval_program(p_ls_pos, x4)
    ev_simp = shrdlu.eval_program(s_ls_pos, x4)
    assert torch.equal(ev_orig.preds, x4[:, 1:2].expand_as(x4))
    assert torch.equal(ev_orig.preds, ev_simp.preds)

    # 6. [P2-4 Perf] `_scan_dict_decay_vars` runs in O(K) on long chain of 1500 defines
    chain_defs = ["  (define d0 (+ in 1))"] + [f"  (define d{i} (+ d{i - 1} 1))" for i in range(1, 1500)]
    p_chain = shrdlu.parse_program(
        "(bgdn (n 4) (in 4) (out 4 none) (readout all)\n"
        + "\n".join(chain_defs)
        + "\n  (define m (scan-dict d1499 in in))\n  (ref m in))"
    )
    t0 = time.perf_counter()
    dvars = shrdlu_opt._scan_dict_decay_vars(p_chain.body)
    assert time.perf_counter() - t0 < 1.0
    assert "d0" in dvars and "d1499" in dvars

    # 7. [P2-12 Correctness] Empty-vector `+`, `*` on `int` vec and `(bin x (vec))` return `kind="int"`
    for src_e, exp_v in (
        ("(bgdn (n 4) (in 4) (out 4) (readout all) (+ (vec-of (i 0) 1)))", 0),
        ("(bgdn (n 4) (in 4) (out 4) (readout all) (* (vec-of (i 0) 1)))", 1),
        ("(bgdn (n 4) (in 4) (out 4) (readout all) (bin in (vec)))", 0),
    ):
        pe = shrdlu.parse_program(src_e)
        assert shrdlu.check_program(pe) == []
        eve = shrdlu.eval_program(pe, x4)
        assert eve.value.kind == "int", f"expected int for {src_e}, got {eve.value.kind}"
        assert bool((eve.value.data == exp_v).all())

    # 8. [P2-13 Correctness] Length->8 `vec` key in `scan-dict` constructed inside `attend` (4D `[B, T, T, K]`)
    p_sd9 = shrdlu.parse_program(
        """(hybrid (n 4) (in 4) (out 4 none) (readout all)
          (attend (j) 0
            (ref (scan-dict 1 (vec in (at j in) 0 1 2 3 4 5 6) in) (vec in (at j in) 0 1 2 3 4 5 6))))"""
    )
    assert shrdlu.check_program(p_sd9) == []
    ev_sd9 = shrdlu.eval_program(p_sd9, x4)
    assert torch.equal(ev_sd9.preds, x4)

    # 9. [P2-14 Correctness] Shadowed `n`/`out` in `_MacroExpander` do not corrupt expanded macros
    p_sh_out = shrdlu.parse_program(
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define out 1) (vote #t (vec 2) 3.0))"
    )
    assert shrdlu.check_program(p_sh_out) == []
    ev_sh_out = shrdlu.eval_program(p_sh_out, x4)
    assert ev_sh_out.logits is not None and ev_sh_out.logits.shape == (2, 4, 4)
    assert torch.all(ev_sh_out.preds == 2)

    p_sh_out_let = shrdlu.parse_program(
        "(bgdn (n 4) (in 4) (out 4) (readout all) (let ((out 1)) (one-hot (+ out 1))))"
    )
    assert shrdlu.check_program(p_sh_out_let) == []
    ev_sh_out_let = shrdlu.eval_program(p_sh_out_let, x4)
    assert ev_sh_out_let.logits is not None and ev_sh_out_let.logits.shape == (2, 4, 4)
    assert torch.all(ev_sh_out_let.preds == 2)

    p_sh_n = shrdlu.parse_program(
        "(btga (n 4) (in 4) (out 10) (readout all) bidirectional (define n 1) (+ n (count-of in)))"
    )
    assert shrdlu.check_program(p_sh_n) == []
    ev_sh_n = shrdlu.eval_program(p_sh_n, x4)
    # Each element in [0,1,2,3] appears once, so count-of == 1, plus shadowed n == 1 -> 2
    assert torch.all(ev_sh_n.preds == 2)


def test_wave10a_shrdlu_correctness_and_perf():
    """Wave 10A [P0-1, P0-2, P1-4, P2-7, P2-8, Perf P0#1]: nullable real comparisons, vec-of/len/in? checks, scan decay opt, dict if merge, empty vec-of dict, attend pre-chunking."""
    x4 = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1]], dtype=torch.long)

    # 1. [P0-1] `= 'none` / `none?` / `<=` / `>=` / `between?` / `bin` on nullable `real` streams
    for src_nr, expected_t0 in (
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (none? (+ (prev in 1) 0.5)))", 1),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (none? (real (prev in 1))))", 1),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (<= (+ (prev in 1) 0.5) 10.0))", 0),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (>= (+ (prev in 1) 0.5) -10.0))", 0),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (between? -10.0 (+ (prev in 1) 0.5) 10.0))", 0),
        ("(bgdn (n 4) (in 4) (out 4) (readout all) (bin (+ (prev in 1) 0.5) (vec -1.0 0.0 1.0)))", 0),
        ("(bgdn (n 4) (in 4) (out 2) (readout all) (<= (if (= in 0) 'none 1.5) 2.0))", None),
    ):
        p_nr = shrdlu.parse_program(src_nr)
        assert shrdlu.check_program(p_nr) == []
        ev_nr = shrdlu.eval_program(p_nr, x4)
        if expected_t0 is not None:
            assert torch.all(ev_nr.preds[:, 0] == expected_t0), f"t=0 mismatch for {src_nr}: {ev_nr.preds}"
        else:
            # Row 0: in=[0,1,2,3] -> t=0 is 'none -> False (0); t=1..3 is 1.5 <= 2.0 -> True (1)
            assert ev_nr.preds[0].tolist() == [0, 1, 1, 1]
            # Row 1: in=[2,0,3,1] -> t=1 is 'none -> False (0); others True (1)
            assert ev_nr.preds[1].tolist() == [1, 0, 1, 1]

    # 2. [P0-2] `vec-of` bound validation, `(len dict)`, and `(in? k dict)`
    bad_bound_progs = [
        "(bgdn (n 4) (in 4) (out 2) (readout all) (define d (scan-dict 1 in in)) (in? in d))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define d (scan-dict 1 in in)) (len d))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (vec-of (i unbound_var) 1))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (vec-of (i in) 1))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (vec-of (i 1.5) 1))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define d (scan-dict 1 in in)) (vec-of (i d) 1))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (vec-of (i -1) 1))",
    ]
    for src_bad in bad_bound_progs:
        issues = shrdlu.check_program(shrdlu.parse_program(src_bad))
        assert issues, f"Expected static check failure for:\n{src_bad}"

    # Runtime `eval_program` also rejects `(in? k dict)` and `(len dict)` cleanly
    for src_rt_bad in (
        "(bgdn (n 4) (in 4) (out 2) (readout all) (define d (scan-dict 1 in in)) (in? in d))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define d (scan-dict 1 in in)) (len d))",
    ):
        with pytest.raises(ValueError, match="requires vec"):
            shrdlu.eval_program(shrdlu.parse_program(src_rt_bad), x4)

    # Valid symbolic `vec-of` bounds (including tokenizer `out`, `(domain in)`, `(len v)`) still pass check_program
    for src_ok in (
        '(hybrid (n 4) (tokenizer "gpt2") (readout all) (vec-of (c out) 0.0))',
        '(hybrid (n 4) (tokenizer "gpt2") (readout all) (hist in))',
        '(hybrid (n 4) (tokenizer "gpt2") (readout all) (define v (one-hot in)) (define k (len v)) (vec-of (i k) 0.0))',
    ):
        assert shrdlu.check_program(shrdlu.parse_program(src_ok)) == []

    # 3. [P1-4] `simplify_shrdlu` preserves `scan` decay shape so `(* 1 (if (= in 0) 0 1))` stays `real`
    for src_sc in (
        "(bgdn (n 4) (in 4) (out real) (readout all) (scan (* 1 (if (= in 0) 0 1)) 1))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (define dec (* 1 (if (= in 0) 0 1))) (scan dec 1))",
        "(bgdn (n 4) (in 4) (out real) (readout all) (-> (* 1 (if (= in 0) 0 1)) (scan 1)))",
    ):
        p_raw = shrdlu.parse_program(src_sc)
        p_opt = shrdlu_opt.simplify_shrdlu(p_raw)
        ev_raw = shrdlu.eval_program(p_raw, x4)
        ev_opt = shrdlu.eval_program(p_opt, x4)
        assert ev_raw.value.kind == "real"
        assert ev_opt.value.kind == "real", f"simplify_shrdlu flipped scan kind for {src_sc}: {shrdlu.format_program(p_opt)}"
        assert torch.allclose(ev_raw.preds, ev_opt.preds)

    # 4. [P2-7] `_merge_if_types` checks dict key_type and val_type recursively
    for src_dbad in (
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 in in))
          (define d2 (scan-dict 1 in (vec 1.0 2.0 3.0 4.0)))
          (ref (if (= in 0) d1 d2) in 0))""",
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 in in))
          (define d2 (scan-dict 1 (vec in in) in))
          (ref (if (= in 0) d1 d2) in 0))""",
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 in in))
          (if (= in 0) d1 1.0))""",
    ):
        assert shrdlu.check_program(shrdlu.parse_program(src_dbad)), f"Expected dict if-merge error for:\n{src_dbad}"

    # Compatible dict(int->int) and dict(int->real) still merges cleanly
    p_dok = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out real) (readout all)
          (define d1 (scan-dict 1 in in))
          (define d2 (scan-dict 1 in (real in)))
          (ref (if (= in 0) d1 d2) in 0.0))"""
    )
    assert shrdlu.check_program(p_dok) == []

    # 5. [P2-8] Empty `vec-of` (`C == 0`) with dict in scope passes `val_type` properly (`t_dict(val_type=dv_t)`)
    p_ev0 = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 4) (readout all)
          (define d (scan-dict 1 in in))
          (define v0 (vec-of (i 0) (ref d in 0)))
          (+ v0))"""
    )
    ev_ev0 = shrdlu.eval_program(p_ev0, x4)
    assert ev_ev0.env["v0"].kind == "vec" and ev_ev0.env["v0"].elem == "int" and ev_ev0.env["v0"].data.shape == (2, 4, 0)
    assert ev_ev0.value.kind == "int" and bool((ev_ev0.value.data == 0).all())

    # 6. [Perf P0 #1] `attend` pre-chunking estimates large `V` in `(hist in)` / `(mean (one-hot in))`
    # B=16, T=16, V=50304 -> B*T*T = 4096 (small), but B*T*V = 12_877_824 > 8_000_000 -> triggers pre-chunking!
    x_bigv = torch.randint(0, 50, (16, 16), dtype=torch.long)
    p_hist_v = shrdlu.parse_program('(hybrid (n 16) (tokenizer "mock/v") (readout last) (argmax (hist in)))')
    ev_hv = shrdlu.eval_program(p_hist_v, x_bigv, vocab_size=50304, dtype=torch.float32)
    # Exact mode of each row (ties broken by smallest token id)
    for b in range(16):
        counts = torch.bincount(x_bigv[b], minlength=50)
        assert int(ev_hv.preds[b].item()) == int(counts.argmax().item())


def test_wave11a_shrdlu_fixes():
    """Wave 11A [P0-5, P1-2, P1-3, P1-4]: bool->int vec promotion, hole type-expr refs, scan-dict 'add domain drop, _static_int env."""
    from tga_algzoo.shrdlu.check import _TypeChecker

    x4 = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1]], dtype=torch.long)

    # 1. [P0-5] `(vec bool)` + `(vec int)` merges to `(vec int)` in both `check.py` and `eval.py` (direct & dict values)
    p_vb_vi = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 4) (readout all)
          (define vb (vec (= in 0) (= in 1)))
          (define vi (vec in (+ in 1)))
          (define vm (if (= in 0) vb vi))
          (ref vm 0))"""
    )
    assert shrdlu.check_program(p_vb_vi) == []
    tc_m = _TypeChecker(shrdlu.expand_macros(p_vb_vi))
    tc_m.check_body(tc_m.prog.body)
    assert tc_m._merge_if_types("if", shrdlu.t_vec(2, "bool"), shrdlu.t_vec(2, "int")) == shrdlu.t_vec(2, "int")
    assert tc_m._merge_if_types("if", shrdlu.t_vec(2, "int"), shrdlu.t_vec(2, "bool")) == shrdlu.t_vec(2, "int")
    ev_vb_vi = shrdlu.eval_program(p_vb_vi, x4)
    assert ev_vb_vi.env["vm"].kind == "vec" and ev_vb_vi.env["vm"].elem == "int"

    # Dict with `(vec bool)` merged with dict with `(vec int)` in `eval.py:_merge_if_pair`
    p_dvb_dvi = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 4) (readout all)
          (define d1 (scan-dict 1 in (vec (= in 0) (= in 1))))
          (define d2 (scan-dict 1 in (vec in (+ in 1))))
          (define dm (if (= in 0) d1 d2))
          (ref (ref dm in (vec 0 0)) 0))"""
    )
    assert shrdlu.check_program(p_dvb_dvi) == []
    ev_dvb = shrdlu.eval_program(p_dvb_dvi, x4)
    assert ev_dvb.env["dm"].kind == "dict" and ev_dvb.env["dm"].dict_val_elem == "int"
    assert ev_dvb.preds[0].tolist() == [1, 1, 2, 3]

    # 2. [P1-2] `simplify_shrdlu` preserves & renames variable refs inside hole `(type (vec k))` / `(type (int k))`
    p_hole_k = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 4) (readout last)
          (define k 4)
          (define h (? (from in) (type (vec k))))
          (argmax h))"""
    )
    assert shrdlu.check_program(p_hole_k) == []
    p_hole_opt = shrdlu_opt.simplify_shrdlu(p_hole_k)
    assert shrdlu.check_program(p_hole_opt) == [], (
        f"simplify_shrdlu broke hole type-expr ref:\n{shrdlu.format_program(p_hole_opt)}"
    )

    p_hole_alias = shrdlu.parse_program(
        """(btga (n 4) (in 4) (out 4) (readout last)
          (define a 4)
          (define b a)
          (define h (? (from in) (type (int b))))
          h)"""
    )
    assert shrdlu.check_program(p_hole_alias) == []
    p_hole_alias_opt = shrdlu_opt.simplify_shrdlu(p_hole_alias)
    assert shrdlu.check_program(p_hole_alias_opt) == [], (
        f"simplify_shrdlu failed renaming hole type-expr alias:\n{shrdlu.format_program(p_hole_alias_opt)}"
    )

    # 3. [P1-3] `scan-dict` `'add` mode drops `domain` on `int` values in `check.py`
    p_sd_add = shrdlu.parse_program(
        """(bgdn (n 4) (in 4) (out 4) (readout all)
          (define d (scan-dict 1 in in 'add))
          (ref d in))"""
    )
    assert shrdlu.check_program(p_sd_add) == []
    tc_sd = _TypeChecker(shrdlu.expand_macros(p_sd_add))
    out_t_sd = tc_sd.check_body(tc_sd.prog.body)
    assert out_t_sd.kind == "int" and out_t_sd.domain is None, f"Expected domain=None for scan-dict 'add, got {out_t_sd}"

    # 4. [P1-4] `_static_int` receives `env` at all 5 call sites (`div`, `%`, `prev`, `scan-group mod+`, hole `type`)
    for src_si in (
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define v (vec 1 2 3)) (div in (len v)))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define v (vec 1 2 3)) (% in (len v)))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define v (vec 1 2)) (prev in (len v)))",
        "(bgdn (n 4) (in 4) (out 4) (readout all) (define v (vec 1 2 3)) (scan-group (mod+ (len v)) in))",
        "(btga (n 4) (in 4) (out 4) (readout last) (define v (vec 1 2 3 4)) (argmax (? (from in) (type (vec (len v))))))",
        "(btga (n 4) (in 4) (out 4) (readout last) (define s (% in 3)) (? (from in) (type (int (domain s)))))",
    ):
        p_si = shrdlu.parse_program(src_si)
        issues_si = shrdlu.check_program(p_si)
        assert issues_si == [], f"Expected valid _static_int with env for {src_si}, got {issues_si}"













