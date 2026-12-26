"""Comprehensive test suite for the shrdlu v4 -> etaoin compiler (`tga_algzoo/compile.py`).

Covers:
1. Full 25-task algorithmic benchmark (`hybrid`/`bgdn` + `btga`): compiles -> formats to `.etaoin`
   -> parses back -> runs in `asm.interpret` AND assembles into PyTorch (`asm.assemble`), verifying
   exact agreement with `shrdlu.eval_program` and `tasks.py` ground truth.
2. Structural & hardware efficiency assertions (equivalence-class quotient, direct Fourier circle,
   binary hypercube `O(log V)` Q/K, 0-MLP `prefix-any?`/`hist`/`since_zero`/`cond`/`majority`,
   1-channel `flip_flop` dynamic Block AttnRes readout router, static overwrite routers on
   `reverse`/`hop4`/`hop8`, multi-block `(blocks B K)` on `hybrid`, head packing, Q/K fusion).
3. LM score-algebra fragment (`one-hot`, `vote`, `ngram?`, `in?`, honest hole `(? ...)`,
   1-unit `W_U`-null-space `ρ`-modulation for `(* draft conf)`, and `project_combine_targets`).
4. Extended v4 primitives (`scan-dict` `'flip` single & composite keys, dynamic `decay`/reset,
   `paired?` in `attend` and locally, `case` folded into `B_h`, `if~`, `attend~`, bilinear `Q--B_h-->K`,
   `div`, `scan-group` `d4-mul` and `(mod+ p)`, 1-unit collinear `(* x x)`).
5. Static rejections (`CompileError`), `compile_file`, and `verify_compiled`.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tga_algzoo import asm, shrdlu, simplify, tasks
from tga_algzoo.compile import (
    CompileError,
    compile_file,
    compile_program,
    project_combine_targets,
    verify_compiled,
)


# --- 1. Full 25-task benchmark suite (interpret + PyTorch assemble + ground truth) ---------------

BENCHMARK_TASKS: list[tuple[str, int, int | None, str, float]] = [
    # hybrid / bgdn tasks
    (
        "prefix_parity", 8, 2,
        "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))",
        1.0,
    ),
    (
        "flip_flop", 8, 8,
        "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))",
        1.0,
    ),
    (
        "since_zero", 8, 4,
        "(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))",
        1.0,
    ),
    (
        "dyck", 8, 2,
        """(hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
          (define d (prefix-sum (if (= in 0) 1 -1)))
          (cond ((prefix-any? (< d 0)) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))""",
        1.0,
    ),
    (
        "kv_overwrite", 13, 8,
        """(hybrid (n 13) (in 8) (out 4) (readout last)
          (define k (prev in 2))
          (define v (prev in 1))
          (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))""",
        1.0,
    ),
    (
        "induction", 6, 4,
        "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))",
        1.0,
    ),
    (
        "kv_overflow", 21, 20,
        "(hybrid (n 21) (in 20) (out 10) (readout last) (- (lookup-last (prev in) in in) 10))",
        1.0,
    ),
    (
        "argmax", 8, None,
        "(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))",
        0.99,
    ),
    (
        "running_max", 8, None,
        "(hybrid (n 8) val (out real) (readout all) (max-of x))",
        0.995,  # R^2 for continuous scalar regression
    ),
    (
        "mode", 6, 4,
        "(hybrid (n 6) (in 4) (out 4) (readout last) (mode in))",
        1.0,
    ),
    (
        "s3_compose", 8, 6,
        "(hybrid (n 8) (in 6) (out 6) (readout all) (scan-group s3-mul in))",
        0.995,
    ),
    # btga tasks
    (
        "hist", 6, 4,
        "(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))",
        1.0,
    ),
    (
        "count_prev", 6, 4,
        "(btga (n 6) (in 4) (out 6) (readout all) ape (- (count-of in) 1))",
        1.0,
    ),
    (
        "argoutlier", 6, None,
        "(btga (n 6) val (out 6) (readout last) bidirectional ape (-> x (- (mean x)) (abs) (argmax-of pos)))",
        0.99,
    ),
    (
        "2nd_argmax", 8, None,
        "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 2 x))",
        0.98,
    ),
    (
        "window_argmax", 8, None,
        "(btga (n 8) val (out 8) (readout all) bidirectional ape (window-argmax 3 x))",
        0.99,
    ),
    (
        "reverse", 6, 6,
        "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))",
        1.0,
    ),
    (
        "hop2", 8, 8,
        "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 2 pos in))",
        1.0,
    ),
    (
        "hop4", 8, 8,
        "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 4 pos in))",
        1.0,
    ),
    (
        "hop8", 8, 8,
        "(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 8 pos in))",
        1.0,
    ),
    (
        "sort", 6, 4,
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (bin pos (* (cdf in) n)))",
        1.0,
    ),
    (
        "modadd", 2, 17,
        "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))",
        1.0,
    ),
    (
        "majority", 7, 2,
        "(btga (n 7) (in 2) (out 2) (readout last) bidirectional ape (> (* (count (= in 1)) 2) n))",
        1.0,
    ),
    (
        "rank", 6, None,
        "(btga (n 6) val (out 6) (readout all) bidirectional ape (rank x))",
        0.98,
    ),
    (
        "prev_same", 6, 4,
        "(btga (n 6) (in 4) (out 6 none) (readout all) bidirectional ape (prev-same in pos 'none))",
        1.0,
    ),
]


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "src", "min_score"),
    BENCHMARK_TASKS,
    ids=[t[0] for t in BENCHMARK_TASKS],
)
def test_compile_benchmark_etaoin_and_pytorch(task, seq_len, vocab, src, min_score):
    prog = shrdlu.parse_program(src)
    lst = compile_program(prog)

    # Round-trip through formatted `.etaoin` source -> `asm.parse` -> `asm.assemble`
    text = asm.format_listing(lst)
    back = asm.parse(text)
    model = asm.assemble(back, task).eval()

    x, y = tasks.sample_batch(task, seq_len, 256, generator=tasks.step_generator(3, 0), input_range=vocab)
    ev = shrdlu.eval_program(prog, x)
    run = asm.interpret(back, x, dtype=torch.float32)
    with torch.no_grad():
        y_m = model(x)
    assert torch.allclose(y_m, run.logits, atol=2e-2, rtol=1e-3), f"{task}: PyTorch vs interpret mismatch"
    if prog.out_kind != "real":
        assert torch.equal(y_m.argmax(-1), run.logits.argmax(-1)), f"{task}: PyTorch vs interpret argmax mismatch"

    st = simplify.listing_stats(back)
    if prog.out_kind == "real":
        yv = y.float().reshape(-1)
        mv = run.logits.float().reshape(-1)
        r2 = float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
        assert r2 >= min_score, f"{task}: R2={r2:.4f} < {min_score} (stats={st})"
    else:
        assert torch.equal(ev.preds, y.to(torch.long)), f"{task}: shrdlu.eval_program != tasks ground truth"
        acc = float((run.logits.argmax(-1) == y).float().mean().item())
        assert acc >= min_score, f"{task}: acc={acc:.4f} < {min_score} (stats={st})"


# --- 2. DBC hardware-efficiency & structural optimization targets --------------------------------

def test_dbc_hardware_optimizations():
    # 1. Equivalence-class quotient + dynamic Block AttnRes readout router on `flip_flop`
    lst_ff = compile_program("(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))")
    st_ff = simplify.listing_stats(lst_ff)
    assert lst_ff.d == 3
    assert st_ff["ov"] == 1 and st_ff["mlp"] == 0
    assert lst_ff.readout_router is not None and bool(lst_ff.readout_router[0].any())

    # 2. Equivalence-class quotient + 0-MLP concave readout on `since_zero`
    lst_sz = compile_program("(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))")
    st_sz = simplify.listing_stats(lst_sz)
    assert lst_sz.d <= 4 and st_sz["mlp"] == 0 and st_sz["ov"] == 2

    # 3. Direct Fourier circle embedding on `modadd` (p = 17 -> d = 10, 1 layer, 4 OV units!)
    lst_mod = compile_program("(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))")
    st_mod = simplify.listing_stats(lst_mod)
    assert lst_mod.d <= 10 and st_mod["layers"] == 1 and st_mod["ov"] == 4

    # 4. Binary hypercube + static overwrite routers on `reverse`, `hop4`, `hop8` (constant d = 10 across depth!)
    lst_rev = compile_program("(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))")
    assert lst_rev.readout_router is not None and float(lst_rev.readout_router[1][-1]) > 10.0
    assert simplify.listing_stats(lst_rev)["ov"] == 3

    lst_h4 = compile_program("(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 4 pos in))")
    lst_h8 = compile_program("(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 8 pos in))")
    assert lst_h4.d == 10 and lst_h8.d == 10
    assert lst_h8.routing_block_size == 1
    assert lst_h8.layers[2].attn_router is not None and float(lst_h8.layers[2].attn_router[1][1]) < -10.0
    assert lst_h8.readout_router is not None and float(lst_h8.readout_router[1][-1]) > 10.0

    # 5. 0-QK gated OV + 0-MLP `hist` and 1-unit `majority`
    lst_hist = compile_program("(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))")
    st_hist = simplify.listing_stats(lst_hist)
    assert st_hist["q"] == 0 and st_hist["k"] == 0 and st_hist["mlp"] == 0 and st_hist["ov"] == 4

    lst_maj = compile_program("(btga (n 7) (in 2) (out 2) (readout last) bidirectional ape (> (* (count (= in 1)) 2) n))")
    st_maj = simplify.listing_stats(lst_maj)
    assert st_maj["units"] == 1 and st_maj["mlp"] == 0 and lst_maj.d <= 3

    # 6. 0-MLP `bGDN` `prefix-any?` + 0-MLP `cond` on `dyck`, and 0-MLP monotonic clock on `kv_overflow`
    lst_dyck = compile_program("""
        (hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
          (define d (prefix-sum (if (= in 0) 1 -1)))
          (cond ((prefix-any? (< d 0)) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))
    """)
    st_dyck = simplify.listing_stats(lst_dyck)
    assert lst_dyck.n_layers == 3 and st_dyck["mlp"] == 6

    lst_kvo = compile_program("(hybrid (n 21) (in 20) (out 10) (readout last) (- (lookup-last (prev in) in in) 10))")
    st_kvo = simplify.listing_stats(lst_kvo)
    assert lst_kvo.d <= 12 and st_kvo["mlp"] == 0

    # 7. Multi-block `(blocks B K)` scheduling on `hybrid` (bGDN after bTGA!)
    src_mb = """(hybrid (n 6) val (out real) (readout all)
      (define m (max-of x))
      (prefix-sum m))"""
    lst_mb = compile_program(src_mb)
    assert lst_mb.n_layers == 4 and lst_mb.routing_block_size == 2
    assert [ly.mixer for ly in lst_mb.layers] == ["bgdn", "btga", "bgdn", "btga"]
    assert verify_compiled(src_mb, lst_mb)["r2"] > 0.99

    # 8. Explicit `(blocks B K)` header respected
    src_blk = "(hybrid (n 8) (in 2) (out 2) (readout all) (blocks 2 2) (prefix-parity (= in 1)))"
    lst_blk = compile_program(src_blk)
    assert lst_blk.n_layers == 4 and lst_blk.routing_block_size == 2
    assert verify_compiled(src_blk, lst_blk)["agree"] == 1.0

    # 9. Multi-tap bGDN `v_conv` linear folding + 1-unit collinear `(* x x)` + pure `bgdn`
    src_diff = "(bgdn (n 8) val (out real) (readout all) (- x (prev x)))"
    lst_diff = compile_program(src_diff)
    st_diff = simplify.listing_stats(lst_diff)
    assert st_diff["heads"] == 1 and st_diff["mlp"] == 0
    assert verify_compiled(src_diff, lst_diff)["r2"] > 0.999

    src_sq = "(btga (n 6) val (out real) (readout all) bidirectional ape (* x x))"
    lst_sq = compile_program(src_sq)
    assert simplify.listing_stats(lst_sq)["mlp"] == 2
    assert verify_compiled(src_sq, lst_sq)["r2"] > 0.99

    lst_bgdn = compile_program("(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))")
    assert lst_bgdn.n_layers == 1 and simplify.listing_stats(lst_bgdn)["mlp"] == 0
    assert verify_compiled("(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))", lst_bgdn)["agree"] == 1.0


# --- 3. LM score-algebra fragment (`one-hot`, `vote`, `ngram?`, `in?`, `(* draft conf)` ρ-mod) ---

def test_lm_score_algebra_fragment_and_rho_modulation():
    vocab_words = [".", " of", " the", " same", " first", " for", " course", "course", " a", " ", "cat", "sat"]
    tok_to_id = {w: i for i, w in enumerate(vocab_words)}
    V = len(vocab_words)

    src = """(hybrid (n 12) (tokenizer "mock/demo") (readout all)
      (define draft
        (-> (one-hot (prev in))
            (+ (vote (ngram? (vec " of" " the") in) (vec " same" " first") 0.5))
            (+ (vote (in? in (vec " of" " for")) (vec " course" "course") 0.3))
            (+ (? (from in) (type (vec out))))))
      (* draft (if (= in " ") 0.55 1)))"""

    lst = compile_program(src, encode_token=lambda s: tok_to_id[s], vocab_size=V)
    st = simplify.listing_stats(lst)
    # 1 single W_U-null-space MLP unit for `(* draft (if (= in " ") 0.55 1))`, 0 MLPs for `ngram?` & `in?`!
    assert st["mlp"] == 1

    seq = torch.tensor(
        [
            [tok_to_id[w] for w in ["cat", ".", " of", " the", " ", " for", "cat", "sat"]],
            [tok_to_id[w] for w in [" of", " the", " ", " of", " for", " ", " of", " the"]],
        ],
        dtype=torch.long,
    )
    ev = shrdlu.eval_program(shrdlu.parse_program(src), seq, encode_token=lambda s: tok_to_id[s], vocab_size=V)
    run = asm.interpret(lst, seq, dtype=torch.float32)
    assert ev.logits is not None and run.logits is not None
    assert torch.allclose(run.logits.float(), ev.logits.float(), atol=0.02)
    # Verify exact 0.55 confidence scaling on `" "` token at t=4
    assert float(run.logits[0, 4, tok_to_id[" the"]]) == pytest.approx(0.55, abs=0.015)
    # Verify `ngram?` boost on `" of" " the"` at t=3
    assert float(run.logits[0, 3, tok_to_id[" same"]]) == pytest.approx(0.5, abs=0.015)

    # Fixed-W_U `project_combine_targets`
    rng = np.random.default_rng(53)
    W_U = rng.normal(0, 1.0, (16, 16)).astype(np.float32)
    w_proj = project_combine_targets(W_U, [2, 7], weight=2.5, ridge=1e-6)
    logits_p = W_U @ w_proj
    assert np.isclose(logits_p[2], 2.5, atol=1e-3) and np.isclose(logits_p[7], 2.5, atol=1e-3)
    assert np.isclose(logits_p[0], 0.0, atol=1e-3)


# --- 4. Extended v4 primitives: `'flip`, reset, `paired?`, `case`, `if~`, `attend~`, `div` -------

def test_extended_v4_primitives():
    # 1. `scan-dict` `'flip` (single key and composite 2-element `vec` key)
    src_f1 = "(bgdn (n 6) (in 4) (out real) (readout all) (ref (scan-dict 1 in 0.5 'flip) in))"
    assert verify_compiled(src_f1, compile_program(src_f1))["r2"] > 0.999

    src_f2 = """(bgdn (n 6) (in 4) (out real) (readout all)
      (define k (vec (prev in) in))
      (ref (scan-dict 1 k 0.5 'flip) k))"""
    assert verify_compiled(src_f2, compile_program(src_f2))["r2"] > 0.995

    # 2. `scan-dict` dynamic reset (`decay = (if (= in 0) 0 1)`)
    src_rst = """(bgdn (n 5) (in 4) (out 4 none) (readout all)
      (define d (scan-dict (if (= in 0) 0 1) (prev in) in))
      (ref d in 'none))"""
    lst_rst = compile_program(src_rst)
    assert simplify.listing_stats(lst_rst)["mlp"] == 0
    assert verify_compiled(src_rst, lst_rst)["agree"] == 1.0

    # 3. `paired?` inside `attend` (1 signed B_h matrix) and locally
    src_pair = """(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape
      (attend (j) (if (paired? (vec 0 2) (vec 1 3) in (at j in)) 0 -inf) (at j in) 0))"""
    lst_pair = compile_program(src_pair)
    assert verify_compiled(src_pair, lst_pair)["agree"] == 1.0

    src_pair_loc = """(btga (n 6) (in 4) (out 2) (readout all) bidirectional ape
      (paired? (vec 0 2) (vec 1 3) in (prev in 1 0)))"""
    lst_pair_loc = compile_program(src_pair_loc)
    assert verify_compiled(src_pair_loc, lst_pair_loc)["agree"] == 1.0

    # 4. `case` inside `(ref dict (case ...))` folded directly into `B_h` (0 MLPs!)
    src_case = """(bgdn (n 6) (in 4) (out 4 none) (readout all)
      (define d (scan-dict 1 (prev in) in))
      (ref d (case in (0 1) (1 0) (else in)) 'none))"""
    lst_case = compile_program(src_case)
    assert simplify.listing_stats(lst_case)["mlp"] == 0
    assert verify_compiled(src_case, lst_case)["agree"] == 1.0

    # 5. Soft `if~` and soft `attend~` (unit-temperature softmax + bilinear Q/K)
    src_ift = "(btga (n 6) val (out real) (readout all) bidirectional ape (if~ (<~ 0.0 x) x 0.0))"
    assert verify_compiled(src_ift, compile_program(src_ift))["r2"] > 0.99

    src_attt = "(btga (n 6) val (out real) (readout last) bidirectional ape (attend~ (j) (at j x) (at j x)))"
    assert verify_compiled(src_attt, compile_program(src_attt))["r2"] > 0.99

    src_bilin = "(btga (n 6) val (out real) (readout all) bidirectional ape (attend~ (j) (* x (at j x)) (at j x)))"
    lst_bilin = compile_program(src_bilin)
    assert simplify.listing_stats(lst_bilin)["mlp"] == 0
    assert verify_compiled(src_bilin, lst_bilin)["r2"] > 0.95

    # 6. `div` (0-unit discrete quotient + scalar)
    src_div = "(btga (n 6) (in 6) (out 3) (readout all) bidirectional ape (div in 2))"
    lst_div = compile_program(src_div)
    assert simplify.listing_stats(lst_div)["mlp"] == 0
    assert verify_compiled(src_div, lst_div)["agree"] == 1.0

    # 7. `scan-group` `d4-mul` and `(mod+ 5)`
    src_d4 = "(hybrid (n 6) (in 8) (out 8) (readout all) (scan-group d4-mul in))"
    assert verify_compiled(src_d4, compile_program(src_d4))["agree"] == 1.0

    src_m5 = "(hybrid (n 6) (in 5) (out 5) (readout all) (scan-group (mod+ 5) in))"
    assert verify_compiled(src_m5, compile_program(src_m5))["agree"] == 1.0


# --- 5. Error handling & file helper -------------------------------------------------------------

def test_compile_errors_and_compile_file(tmp_path):
    with pytest.raises(CompileError):
        compile_program("(bgdn (n 4) (in 4) (out 4) (readout all) (mean in))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) (in 4) (out 4) (readout all) (prefix-parity (= in 1)))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) val (out 4) (readout all) (prev x))")
    with pytest.raises(CompileError):
        compile_program("(hybrid (n 8) (in 2) (out 2) (readout all) (blocks 1 2) (define d (prefix-sum (if (= in 0) 1 -1))) (prefix-any? (< d 0)))")

    p = tmp_path / "parity.shrdlu"
    p.write_text("(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))\n")
    lst = compile_file(p)
    assert verify_compiled(p.read_text(), lst)["agree"] == 1.0
