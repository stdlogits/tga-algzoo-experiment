import re
from pathlib import Path

import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.tasks import sample_batch, step_generator


def test_parse_format_roundtrip_and_doc_examples():
    """Every standalone program in docs/shrdlu.md parses, formats, and round-trips cleanly."""
    doc = (Path(__file__).parent.parent / "docs" / "shrdlu.md").read_text()
    blocks = re.findall(r"```scheme\n(.*?)```", doc, re.DOTALL)
    parsed_count = 0
    for blk in blocks:
        first = blk.strip().split()[0].lstrip("(")
        if first not in shrdlu.ARCHES or "body ..." in blk:
            continue
        prog = shrdlu.parse_program(blk)
        assert shrdlu.check_program(prog) == []
        again = shrdlu.parse_program(shrdlu.format_program(prog))
        assert again.arch == prog.arch and again.n == prog.n and again.out == prog.out
        assert shrdlu.program_dof(prog) >= 1
        parsed_count += 1
    assert parsed_count >= 16


def test_nope_rejects_unbound_pos():
    bad = """
    (hybrid (n 8) val (out 8) (readout last) causal nope
      (fetch (select (key x)) pos))
    """
    prog = shrdlu.parse_program(bad)
    issues = shrdlu.check_program(prog)
    assert any("nope" in s and "pos" in s for s in issues)
    with pytest.raises(ValueError):
        shrdlu.eval_program(prog, torch.randn(4, 8))


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "src", "min_acc"),
    [
        (
            "prefix_parity", 8, 2,
            "(hybrid (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))",
            1.0,
        ),
        (
            "flip_flop", 8, 8,
            "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))",
            1.0,
        ),
        (
            "since_zero", 8, 4,
            "(hybrid (n 8) (in 4) (out 9) (readout all) causal nope (reset-count (= in 0)))",
            1.0,
        ),
        (
            "kv_overwrite", 13, 8,
            """(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
                 (define k (shift 2 in))
                 (define v (shift 1 in))
                 (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))""",
            1.0,
        ),
        (
            "kv_overflow", 21, 20,
            """(hybrid (n 21) (in 20) (out 10) (readout last) causal nope
                 (define prev-k (shift 1 in))
                 (- (fetch (select (= in (key prev-k))) in) 10))""",
            1.0,
        ),
        (
            "induction", 6, 4,
            """(hybrid (n 6) (in 4) (out 5) (readout all) causal nope
                 (kv-get (kv-store (shift 1 in) in) in 'none))""",
            1.0,
        ),
        (
            "argmax", 8, None,
            """(hybrid (n 8) val (out 8) (readout last) causal nope
                 (define pos (step-index))
                 (fetch (select (key x)) pos))""",
            1.0,
        ),
        (
            "s3_compose", 8, 6,
            "(hybrid (n 8) (in 6) (out 6) (readout all) causal nope (scan-group s3-mul in))",
            1.0,
        ),
        (
            "hist", 6, 4,
            """(btga (n 6) (in 4) (out 7) (readout all)
                 (define freq (hist-of in))
                 (quantize (* freq n) 6))""",
            1.0,
        ),
        (
            "mode", 6, 4,
            """(hybrid (n 6) (in 4) (out 4) (readout last) causal nope
                 (argmax-vec (mean (one-hot in))))""",
            0.95,  # tie-breaking on equal counts
        ),
        (
            "sort", 6, 4,
            """(btga (n 6) (in 4) (out 4) (readout all)
                 (define cdf (cumsum-vec (mean (one-hot in))))
                 (cond ((< pos (* (vec-ref cdf 0) n)) 0)
                       ((< pos (* (vec-ref cdf 1) n)) 1)
                       ((< pos (* (vec-ref cdf 2) n)) 2)
                       (else 3)))""",
            1.0,
        ),
        (
            "2nd_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout last)
                 (define rk (rank~ x))
                 (define is2 (< 0.5 rk 1.5))
                 (fetch (select (key is2)) pos))""",
            0.98,
        ),
        (
            "argoutlier", 6, None,
            """(btga (n 6) val (out 6) (readout last)
                 (define mu (mean x))
                 (define dev2 (sq (- x mu)))
                 (fetch (-select (key dev2)) pos))""",
            1.0,
        ),
        (
            "window_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout all)
                 (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))""",
            1.0,
        ),
        (
            "dyck", 8, 2,
            """(hybrid (n 8) (in 2) (out 3) (readout all) causal nope
                 (define bal (prefix-sum (if (= in 0) 1 -1)))
                 (define brk (prefix-or~ (< bal 0)))
                 (cond (brk       'broken)
                       ((= bal 0) 'balanced)
                       (else      'open)))""",
            1.0,
        ),
        (
            "modadd", 2, 17,
            """(btga (n 2) (in 17) (out 17) (readout last)
                 (define a (gather 0 in))
                 (% (+ a in) 17))""",
            1.0,
        ),
        (
            "hop8", 8, 8,
            """(btga (n 8) (in 8) (out 8) (readout all)
                 (define f2 (gather in in))
                 (define f4 (gather f2 f2))
                 (gather f4 f4))""",
            1.0,
        ),
        (
            "count_distinct", 6, 6,
            """(btga (n 6) (in 6) (out 7) (readout last)
                 (define p0 (at (< pos 5) (exists? (= in 0))))
                 (define p3 (at (< pos 5) (exists? (= in 3))))
                 (define p1 (at (= pos 5) (exists? (= in 1))))
                 (define p2 (at (= pos 5) (exists? (= in 2))))
                 (define p4 (exists? (= in 4)))
                 (define p5 (exists? (= in 5)))
                 (define cnt (+ p1 p2 p4 p5 (fetch (select (key (< pos 5))) (+ p0 p3))))
                 (quantize cnt 6))""",
            1.0,
        ),
    ],
)
def test_shrdlu_programs_match_tasks(task, seq_len, vocab, src, min_acc):
    prog = shrdlu.parse_program(src)
    x, y = sample_batch(task, seq_len, 256, generator=step_generator(0, 0), input_range=vocab)
    res = shrdlu.eval_program(prog, x)
    acc = (res.preds == y).float().mean().item()
    assert acc >= min_acc, f"{task}: acc={acc:.4f} < {min_acc}"


def test_running_max_and_combine_and_scale_temp():
    src = """
    (hybrid (n 8) val (out 1) (readout all) causal nope
      (fetch (select (key x)) x))
    """
    prog = shrdlu.parse_program(src)
    x, y = sample_batch("running_max", 8, 128, generator=step_generator(1, 0))
    res = shrdlu.eval_program(prog, x)
    assert torch.allclose(res.preds, y, atol=1e-5)

    # Test combine + scale-temp + (?) hole
    lm = """
    (hybrid (n 6) (in 4) (out 4) (readout all) causal nope
      (define prev (shift 1 in))
      (define lg (combine (boost (= in 0) (out 1) 2.0) (suppress (= prev 2) (out 2) 1.5) (copy in 0.5) (? (in in) (out logits))))
      (scale-temp lg (if (= in 0) 2.0 1.0)))
    """
    p_lm = shrdlu.parse_program(lm)
    x_lm = torch.tensor([[0, 2, 1, 3, 0, 1]])
    r_lm = shrdlu.eval_program(p_lm, x_lm)
    assert r_lm.has_holes
    assert r_lm.value.data.shape == (1, 6, 4)
    # At t=0 (tok=0), logit[1] = 2.0/2.0 = 1.0, logit[0] = 0.5/2.0 = 0.25 -> pred = 1
    assert r_lm.preds[0, 0].item() == 1


def test_gate1_regressions():
    # 1. Batch-independent exact lex tie-narrowing
    prog_lex = shrdlu.parse_program("""
        (btga (n 4) (in 4) (out 4) (readout last)
          (fetch (select (lex (key in) (key pos))) pos))
    """)
    x_one = torch.tensor([[2, 2, 0, 1]])
    x_two = torch.tensor([[2, 2, 0, 1], [3, 0, 0, 0]])
    r1 = shrdlu.eval_program(prog_lex, x_one)
    r2 = shrdlu.eval_program(prog_lex, x_two)
    assert r1.preds[0].item() == 1
    assert r2.preds[0].item() == 1
    assert r2.preds[1].item() == 0

    # 2. kv-store decay on enum does not corrupt integer IDs; decay=0 clears entry
    prog_kv = shrdlu.parse_program("""
        (hybrid (n 4) (in 4) (out 5) (readout all) causal nope
          (kv-get (kv-store (shift 1 in) in 0.5) in 'none))
    """)
    x_kv = torch.tensor([[1, 3, 2, 1]])
    r_kv = shrdlu.eval_program(prog_kv, x_kv)
    # At t=3 (tok=1), key=1 was stored at t=1 with val=3; decay 0.5^2 keeps discrete value 3!
    assert r_kv.preds[0, 3].item() == 3

    prog_kv0 = shrdlu.parse_program("""
        (hybrid (n 4) (in 4) (out 5) (readout all) causal nope
          (kv-get (kv-store (shift 1 in) in 0.0) in 'none))
    """)
    r_kv0 = shrdlu.eval_program(prog_kv0, x_kv)
    assert r_kv0.preds[0, 3].item() == 4  # 'none

    # 3. 1-arg suppress/boost in combine
    prog_1arg = shrdlu.parse_program("""
        (btga (n 3) (in 3) (out 3) (readout all)
          (combine (copy (one-hot in) 1.0) (suppress 0 5.0)))
    """)
    r_1a = shrdlu.eval_program(prog_1arg, torch.tensor([[0, 1, 2]]))
    assert r_1a.preds[0, 0].item() != 0 and r_1a.preds[0, 1].item() == 1

    # 4. Hygienic macro expansion (nested quantize / sq with no capture)
    prog_hyg = shrdlu.parse_program("""
        (btga (n 4) val (out 4) (readout all)
          (define _x 99)
          (+ _x (sq x)))
    """)
    expanded = shrdlu.expand_macros(prog_hyg)
    r_hyg = shrdlu.eval_program(expanded, torch.tensor([[2.0, -3.0, 0.0, 1.0]]))
    assert torch.allclose(r_hyg.value.data, torch.tensor([[103.0, 108.0, 99.0, 100.0]], dtype=torch.float64))

    # 5. DOF counts bin cutpoints & case multi-patterns
    p_bin = shrdlu.parse_program("(btga (n 4) val (out 4) (readout last) (bin x (0.1 0.5 0.9)))")
    assert shrdlu.program_dof(p_bin) >= 3
    # 6. Unknown form caught by check_program
    p_bad = shrdlu.parse_program("(btga (n 4) (in 4) (out 4) (readout last) (made-up-op in))")
    assert any("unknown shrdlu form" in m for m in shrdlu.check_program(p_bad))


def test_in_set_and_combine_target_set_macros():
    """`(in? in (c1 c2 ...))` and `(boost cond (t1 t2 ...) w)` expand cleanly and count DOF honestly."""
    src = """
    (hybrid (n 4) (in 8) (out 8) (readout all) causal nope
      (define trig? (in? in (1 3 5)))
      (combine
        (boost trig? (2 6) 2.5)
        (suppress (not trig?) (2 6) 1.0)))
    """
    prog = shrdlu.parse_program(src)
    assert shrdlu.check_program(prog) == []
    assert shrdlu.program_dof(prog) >= 12
    x = torch.tensor([[1, 2, 3, 4]])
    ev = shrdlu.eval_program(prog, x)
    assert ev.value.data[0, 0, 2].item() > 2.0
    assert ev.value.data[0, 0, 6].item() > 2.0
    assert ev.value.data[0, 1, 2].item() < -0.5

    # Also verify `(where (when ...) 1)` evaluates cleanly in eval_program!
    src_w = """
    (btga (n 4) (in 6) (out 7) (readout all) causal
      (fetch (select~ (where (when (= in 2) (key (= in 1))) 1)) in 'none))
    """
    pw = shrdlu.parse_program(src_w)
    assert shrdlu.check_program(pw) == []
    ev_w = shrdlu.eval_program(pw, torch.tensor([[1, 3, 2, 0]]))
    assert ev_w.preds[0, 2].item() == 1 and ev_w.preds[0, 3].item() == 6  # 'none

    # Multi-key enum fetch inside `(copy ...)` must scatter exact token distribution (never average IDs!)
    src_sc = """
    (hybrid (n 5) (in 10) (out 10) (readout all) causal nope
      (define ind (fetch (select~ (where (= in (key (shift 1 in))) 1)) in 'none))
      (combine (copy ind 4.0)))
    """
    psc = shrdlu.parse_program(src_sc)
    # Token 1 followed by 2 at pos 1 and by 8 at pos 3; querying 1 at pos 4 must put +2.0 on 2 AND +2.0 on 8 (NOT +4.0 on 5!)
    ev_sc = shrdlu.eval_program(psc, torch.tensor([[1, 2, 1, 8, 1]]))
    lg4 = ev_sc.value.data[0, 4]
    assert abs(lg4[2].item() - 2.0) < 1e-4 and abs(lg4[8].item() - 2.0) < 1e-4 and abs(lg4[5].item()) < 1e-6


def test_gate4_shrdlu_edge_cases():
    """Gate 4 regressions: in? in score, quoted target lists, sparse_dist is_none/default/if/f32/out<vocab."""
    # 1. `in?` inside a score predicate (must NOT introduce `let` inside score!)
    src_in_sc = """
    (btga (n 4) (in 6) (out 7) (readout all) causal
      (fetch (select~ (where (in? (key in) (1 3)) 1)) in 'none))
    """
    p_is = shrdlu.parse_program(src_in_sc)
    assert shrdlu.check_program(p_is) == []
    ev_is = shrdlu.eval_program(p_is, torch.tensor([[2, 1, 4, 3]]))
    assert ev_is.preds[0, 0].item() == 6  # 'none (no match yet)
    assert ev_is.preds[0, 1].item() == 1

    # 2. Quoted symbol target list & 3-arg list-target DOF
    p_sym = shrdlu.parse_program("""
    (btga (n 3) (in 4) (out 5) (readout all) causal
      (combine (boost (= in 1) (2 3) 2.0) (suppress (= in 0) (1 2))))
    """)
    assert shrdlu.check_program(p_sym) == []
    # 3-arg `(suppress (= in 0) (1 2))` must count both targets in DOF
    assert shrdlu.expr_dof(["suppress", ["=", "in", 0], ["out", [1, 2]]]) >= 4
    # Quoted symbol targets expand cleanly into individual combine rules
    p_qsym = shrdlu.parse_program("""
    (btga (n 3) (in 4) (out 5) (readout all) causal
      (combine (boost (= in 1) ('none 1) 2.0)))
    """)
    assert shrdlu.check_program(p_qsym) == []
    ex_q = shrdlu.expand_macros(p_qsym)
    assert len(ex_q.body[-1]) == 3  # (combine (boost ... 'none 2.0) (boost ... 1 2.0))

    # 3. `sparse_dist` masks `val.is_none` keys (e.g. `(shift 1 in)` at pos 0)
    src_none_v = """
    (hybrid (n 4) (in 6) (out 6) (readout all) causal nope
      (define s (fetch (select~ (where (= in (key in)) 1)) (shift 1 in) 'none))
      (combine (copy s 4.0)))
    """
    ev_nv = shrdlu.eval_program(shrdlu.parse_program(src_none_v), torch.tensor([[2, 5, 2, 0]]))
    # At pos 2, keys 0 and 2 both match tok=2; pos 0 has (shift 1 in)='none, pos 2 has 5 -> ONLY token 5 gets mass!
    lg2 = ev_nv.value.data[0, 2]
    assert lg2[5].item() > 1.5 and abs(lg2[0].item()) < 1e-6

    # 4. Non-'none default preserved in sparse_dist when no key matches, and preserved through `(if ...)`
    src_def = """
    (hybrid (n 4) (in 6) (out 6) (readout all) causal nope
      (define pos (step-index))
      (define f (fetch (select~ (where (= in (key (shift 1 in))) 1)) in 4))
      (define g (if (> pos 0) f 'none))
      (combine (copy g 3.0)))
    """
    ev_def = shrdlu.eval_program(shrdlu.parse_program(src_def), torch.tensor([[1, 2, 1, 3]]))
    # At pos 1 (no match), default=4 must receive +3.0! At pos 0 (if false -> 'none), all 0.
    assert abs(ev_def.value.data[0, 1, 4].item() - 3.0) < 1e-5
    assert ev_def.value.data[0, 0].abs().max().item() < 1e-6

    # 5. Latest-key tie-breaking on tied enum fetch works identically in float32
    p_tie = shrdlu.parse_program("""
    (btga (n 6) (in 6) (out 7) (readout all) causal
      (fetch (select (where (= (key in) 1) 1)) (shift 1 in) 'none))
    """)
    # Positions 1, 3, 5 have tok==1 with (shift 1 in) == 2, 3, 4; latest tied winner at pos 5 must be 4!
    ev_f32 = shrdlu.eval_program(p_tie, torch.tensor([[2, 1, 3, 1, 4, 1]]), dtype=torch.float32)
    assert ev_f32.preds[0, 5].item() == 4

    # 6. `copy` with out < vocab skips out-of-range tokens instead of clamping onto class out-1
    src_oob = """
    (hybrid (n 4) (in 8) (out 3) (readout all) causal nope
      (define ind (fetch (select~ (where (= in (key (shift 1 in))) 1)) in 'none))
      (combine (copy ind 4.0)))
    """
    ev_oob = shrdlu.eval_program(shrdlu.parse_program(src_oob), torch.tensor([[1, 7, 1, 7]]))
    # Token 7 >= out=3 must NOT clamp onto class 2!
    assert ev_oob.value.data[0, 2, 2].item() < 1e-6

    # 7. `(attend~ q? k? val [default])` macro expands cleanly with `in?` inside score
    src_att = """
    (btga (n 5) (in 6) (out 7) (readout all) causal
      (attend~ (in? in (2 4)) (in? in (1 5)) in))
    """
    p_att = shrdlu.parse_program(src_att)
    assert shrdlu.check_program(p_att) == []
    ev_att = shrdlu.eval_program(p_att, torch.tensor([[3, 1, 0, 2, 4]]))
    assert ev_att.preds[0, 3].item() == 1 and ev_att.preds[0, 2].item() == 6  # 'none

    # 8. Output-space `(combine draft ...)` refinement reading `(argmax-vec draft)` and `(vec-ref draft c)`
    src_ref = """
    (hybrid (n 4) (in 6) (out 6) (readout all) causal nope
      (define draft (combine (boost (= in 1) 3 4.0) (boost (= in 1) 4 2.5)))
      (combine draft
        (suppress (= (argmax-vec draft) 3) 3 3.0)
        (boost (> (vec-ref draft 4) 1.0) 4 1.0)))
    """
    p_ref = shrdlu.parse_program(src_ref)
    assert shrdlu.check_program(p_ref) == []
    ev_ref = shrdlu.eval_program(p_ref, torch.tensor([[0, 1, 2, 1]]))
    # On tok==1: draft puts 4.0 on 3 and 2.5 on 4 -> refinement suppresses 3 (-3.0 -> 1.0) and boosts 4 (+1.0 -> 3.5) -> pred 4!
    assert ev_ref.preds[0, 1].item() == 4 and abs(ev_ref.value.data[0, 1, 3].item() - 1.0) < 1e-5

    # 9. Split-Q/K `(steer q k [w])` inside `select`/`select~` and strictly symbolic `(define-rep ...)`
    src_steer = """
    (btga (n 5) (in 6) (out 7) (readout all) causal
      (define-rep q-rep (in? in (2 4)))
      (define-rep k-rep (in? in (1 5)))
      (fetch (select (where (steer q-rep k-rep) 1)) in 'none))
    """
    p_st = shrdlu.parse_program(src_steer)
    assert shrdlu.check_program(p_st) == []
    ev_st = shrdlu.eval_program(p_st, torch.tensor([[3, 1, 0, 2, 4]]))
    assert ev_st.preds[0, 3].item() == 1 and ev_st.preds[0, 2].item() == 6  # 'none
    # Multi-factor bilinear `(steer ...)` weighting inside `select~`
    src_st2 = """
    (btga (n 4) (in 6) (out 6) (readout all) causal
      (define-rep q-a (= in 4))
      (define-rep k-hi (= in 2))
      (define-rep k-lo (= in 1))
      (fetch (select (+ (steer q-a k-hi 2.0) (steer q-a k-lo 0.5))) in))
    """
    p_st2 = shrdlu.parse_program(src_st2)
    assert shrdlu.check_program(p_st2) == []
    ev_st2 = shrdlu.eval_program(p_st2, torch.tensor([[1, 2, 0, 4]]))
    assert ev_st2.preds[0, 3].item() == 2
    # `(steer ...)` outside an attention score is rejected by static checker
    p_bad = shrdlu.parse_program("(btga (n 4) (in 4) (out 4) (readout all) (steer in in))")
    assert any("steer" in msg for msg in shrdlu.check_program(p_bad))


def test_tokenizer_header_string_literals_and_explicit_out():
    """`(tokenizer "ID")` replaces `(in V)` & `(out C)`, string literals support spaces/parens/semicolons,
    and `(out ...)` + `out` stream work cleanly in `(combine ...)`."""
    vocab_map = {
        " of": 0, " for": 1, " course": 2, " (": 3, ";": 4,
        "\"hi\"": 5, " was": 6, " were": 7,
    }
    inv_map = {v: k for k, v in vocab_map.items()}
    enc = lambda s: [vocab_map[s]] if s in vocab_map else []
    dec = lambda i: inv_map.get(i, "")

    # Lossless round-trip check: valid token -> quoted string; non-round-tripping token -> int
    assert shrdlu.token_literal(0, dec, enc) == '" of"'
    assert shrdlu.token_literal(4, dec, enc) == '";"'
    assert shrdlu.token_literal(5, dec, enc) == '"\\"hi\\""'
    assert shrdlu.token_literal(99, dec, enc) == 99

    src = """
    (hybrid (n 4) (tokenizer "mock/demo-tok") (readout all) causal nope
      (define draft
        (combine
          (boost (in? in (" of" " for")) (out (" course" " (")) 2.0)
          (boost (= in ";") (out (" was")) 3.0)
          (boost (= in "\\"hi\\"") (out " were") 1.5)))
      (combine draft
        (suppress (= out " was") (out " was") 4.0)
        (boost (= out " was") (out " were") 2.5)))
    """
    prog = shrdlu.parse_program(src)
    assert prog.tokenizer == "mock/demo-tok"
    assert shrdlu.check_program(prog) == []
    # Format round-trip keeps `(tokenizer "mock/demo-tok")` (replacing `(in N)` and `(out N)`)
    fmt = shrdlu.format_program(prog)
    assert '(tokenizer "mock/demo-tok")' in fmt
    assert "(in 8)" not in fmt
    prog2 = shrdlu.parse_program(fmt)
    assert shrdlu.format_program(prog2) == fmt

    x = torch.tensor([[0, 4, 5, 1]])
    ev = shrdlu.eval_program(prog, x, encode_token=enc, vocab_size=8)
    # pos 0 (" of") -> boosts " course"(2) and " ("(3) equally (tie -> 2)
    assert int(ev.preds[0, 0].item()) == 2
    # pos 1 (";") -> draft picks " was"(6), refinement suppresses " was" (-4.0 -> -1.0) and boosts " were"(7, +2.5)!
    assert int(ev.preds[0, 1].item()) == 7
    # pos 2 ("\"hi\"") -> boosts " were"(7)
    assert int(ev.preds[0, 2].item()) == 7


def test_shrdlu_opt_accum_bool_fold_and_disjoint_combine_merge():
    """Exact rewrites: `(accum~ d (if bool 1 0))` -> `(accum~ d bool)`, disjoint `combine` rules merge,
    and overlapping `combine` rules stay separate so double-boosted tokens remain bit-exact."""
    from tga_algzoo import shrdlu_opt

    src = """
    (hybrid (n 5) (in 6) (out 6) (readout all) causal nope
      (define-rep s1 (accum~ 0.7 (if (= in 1) 1 0)))
      (combine
        (boost (in? in (0 1)) (out 4) 1.5)
        (boost (= in 2) (out 4) 1.5)
        (boost (in? in (0 3)) (out 5) 2.0)
        (boost (in? in (3 4)) (out 5) 2.0)
        (boost (> s1 0.5) (out 0) 0.5)))
    """
    prog = shrdlu.parse_program(src)
    simp = shrdlu_opt.simplify_shrdlu(prog, prune_dead=False, dedup_bindings=False)
    txt = shrdlu.format_program(simp)
    # 1. Boolean `(if (= in 1) 1 0)` folded cleanly inside `accum~`
    assert "(accum~ 0.7 (= in 1))" in txt
    # 2. Provably disjoint `(in? in (0 1))` + `(= in 2)` with identical `(out 4) 1.5` merged!
    assert "(boost (in? in (0 1 2)) (out 4) 1.5)" in txt
    # 3. Overlapping `(in? in (0 3))` and `(in? in (3 4))` MUST NOT merge (token 3 gets 4.0, not 2.0)!
    assert "(boost (in? in (0 3)) (out 5) 2)" in txt
    assert "(boost (in? in (3 4)) (out 5) 2)" in txt
    # Exact numerical equivalence on all tokens including overlap token 3
    x = torch.tensor([[0, 1, 2, 3, 4], [3, 1, 1, 0, 2]])
    ev_raw = shrdlu.eval_program(prog, x)
    ev_simp = shrdlu.eval_program(simp, x)
    assert torch.allclose(ev_raw.value.data, ev_simp.value.data, atol=1e-12)










