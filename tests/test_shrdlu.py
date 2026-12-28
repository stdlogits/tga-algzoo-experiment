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





