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

from tga_algzoo.etaoin import asm, simplify
from tga_algzoo import shrdlu
from tga_algzoo.models import tasks
from tga_algzoo.shrdlu.compile import (
    CompileError,
    compile_file,
    compile_program,
    project_combine_targets,
    realism_diagnostics,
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
        0.99,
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
        0.99,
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
    assert lst_sz.d == 4 and st_sz["mlp"] == 0 and st_sz["ov"] == 2

    # 3. Direct single-harmonic Fourier circle + 4-MLP high-bias Karatsuba + rank-1 gather on `modadd`
    lst_mod = compile_program("(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))")
    st_mod = simplify.listing_stats(lst_mod)
    assert lst_mod.d == 6 and st_mod["layers"] == 1 and st_mod["ov"] == 2 and st_mod["mlp"] == 4 and st_mod["units"] == 8

    # 4. 2D circle `pos` + high-gain dead `bank_0` reuse + static overwrite routers on `reverse`, `hop2/4/8` (constant `d = 6`!)
    lst_rev = compile_program("(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))")
    st_rev = simplify.listing_stats(lst_rev)
    assert lst_rev.readout_router is not None and float(lst_rev.readout_router[1][-1]) > 10.0
    assert lst_rev.d == 5 and st_rev["ov"] == 3 and st_rev["units"] == 7

    lst_h2 = compile_program("(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 2 pos in))")
    lst_h4 = compile_program("(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 4 pos in))")
    lst_h8 = compile_program("(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape (ptr-hop 8 pos in))")
    assert lst_h2.d == 6 and simplify.listing_stats(lst_h2)["units"] == 9
    assert lst_h4.d == 6 and simplify.listing_stats(lst_h4)["units"] == 18
    assert lst_h8.d == 6 and simplify.listing_stats(lst_h8)["units"] == 27
    assert lst_h8.routing_block_size == 1
    assert lst_h8.layers[2].attn_router is not None and float(lst_h8.layers[2].attn_router[1][1]) < -10.0
    assert lst_h8.readout_router is not None and float(lst_h8.readout_router[1][-1]) > 10.0

    # 5. Integer-margin coalescing + 0-MLP dynamic `(bin x cs)` + 2D circle value-only `pos` + 0-MLP `prev_same`
    lst_hist = compile_program("(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))")
    st_hist = simplify.listing_stats(lst_hist)
    assert lst_hist.d == 4 and st_hist["q"] == 0 and st_hist["k"] == 0 and st_hist["mlp"] == 0 and st_hist["ov"] == 4

    lst_cp = compile_program("(btga (n 6) (in 4) (out 6) (readout all) ape (- (count-of in) 1))")
    st_cp = simplify.listing_stats(lst_cp)
    assert lst_cp.d == 5 and st_cp["units"] == 4 and st_cp["mlp"] == 0

    lst_maj = compile_program("(btga (n 7) (in 2) (out 2) (readout last) bidirectional ape (> (* (count (= in 1)) 2) n))")
    st_maj = simplify.listing_stats(lst_maj)
    assert st_maj["units"] == 1 and st_maj["mlp"] == 0 and lst_maj.d == 3

    lst_mode = compile_program("(hybrid (n 6) (in 4) (out 4) (readout last) (mode in))")
    st_mode = simplify.listing_stats(lst_mode)
    assert lst_mode.d == 4 and st_mode["ov"] == 3 and st_mode["units"] == 3 and st_mode["mlp"] == 0

    lst_sort = compile_program("(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (bin pos (* (cdf in) n)))")
    st_sort = simplify.listing_stats(lst_sort)
    assert lst_sort.d == 5 and st_sort["units"] == 3 and st_sort["ov"] == 3 and st_sort["mlp"] == 0

    lst_ao = compile_program("(btga (n 6) val (out 6) (readout last) bidirectional ape (-> x (- (mean x)) (abs) (argmax-of pos)))")
    st_ao = simplify.listing_stats(lst_ao)
    assert lst_ao.d == 5 and st_ao["units"] == 7 and st_ao["mlp"] == 0

    lst_ps = compile_program("(btga (n 6) (in 4) (out 6 none) (readout all) bidirectional ape (prev-same in pos 'none))")
    st_ps = simplify.listing_stats(lst_ps)
    assert lst_ps.n_layers == 1 and lst_ps.d == 7 and st_ps["units"] == 18 and st_ps["mlp"] == 0 and st_ps["b_nnz"] == 17

    # 6. Round 2 DBC benchmarks: 0-MLP causal bTGA `prefix-any?` (`dyck`), 2D circle `S^1` + Z-transform merged L0
    #    (`kv_overflow`), hypercube `{-0.25,+0.25}^b` `scan-dict` (`kv_overwrite`, `induction`), 1-head 2D circle `argmax`,
    #    2D circle `pos` peeling `2nd_argmax`, B=8 partial-bank-dropping `rank`, and idle-bTGA step-OV `s3_compose`
    lst_dyck = compile_program("""
        (hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
          (define d (prefix-sum (if (= in 0) 1 -1)))
          (cond ((prefix-any? (< d 0)) 'broken)
                ((= d 0) 'balanced)
                (else 'open)))
    """)
    st_dyck = simplify.listing_stats(lst_dyck)
    assert lst_dyck.n_layers == 2 and lst_dyck.d == 4 and st_dyck["units"] == 9 and st_dyck["mlp"] == 1

    lst_kvo = compile_program("(hybrid (n 21) (in 20) (out 10) (readout last) (- (lookup-last (prev in) in in) 10))")
    st_kvo = simplify.listing_stats(lst_kvo)
    assert lst_kvo.n_layers == 2 and lst_kvo.d == 6 and st_kvo["heads"] == 2 and st_kvo["units"] == 14 and st_kvo["mlp"] == 0

    lst_kvw = compile_program("""(hybrid (n 13) (in 8) (out 4) (readout last)
      (define k (prev in 2)) (define v (prev in 1))
      (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))""")
    st_kvw = simplify.listing_stats(lst_kvw)
    assert lst_kvw.d == 4 and st_kvw["units"] == 10 and st_kvw["ov"] == 2 and st_kvw["mlp"] == 0

    lst_ind = compile_program("(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))")
    st_ind = simplify.listing_stats(lst_ind)
    assert lst_ind.d == 5 and st_ind["units"] == 10 and st_ind["ov"] == 2 and st_ind["mlp"] == 0

    lst_am = compile_program("(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))")
    st_am = simplify.listing_stats(lst_am)
    assert lst_am.n_layers == 2 and lst_am.d == 4 and st_am["heads"] == 2 and st_am["units"] == 9 and st_am["mlp"] == 0

    lst_2nd = compile_program("(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 2 x))")
    st_2nd = simplify.listing_stats(lst_2nd)
    assert lst_2nd.n_layers == 2 and lst_2nd.d == 5 and st_2nd["units"] == 10 and st_2nd["mlp"] == 0

    lst_rk = compile_program("(btga (n 6) val (out 6) (readout all) bidirectional ape (rank x))")
    st_rk = simplify.listing_stats(lst_rk)
    assert lst_rk.n_layers == 2 and lst_rk.d == 11 and st_rk["units"] == 30 and st_rk["mlp"] == 0
    assert lst_rk.head_dim == 2
    assert lst_rk.readout_router is not None and float(lst_rk.readout_router[1][-1]) > 10.0

    lst_s3 = compile_program("(hybrid (n 8) (in 6) (out 6) (readout all) (scan-group s3-mul in))")
    st_s3 = simplify.listing_stats(lst_s3)
    assert lst_s3.n_layers == 3 and lst_s3.d <= 7 and st_s3["units"] == 14 and st_s3["mlp"] == 1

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
    assert simplify.listing_stats(lst_sq)["mlp"] == 1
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

    # Compact `O(d)` residual-basis `_emit_bgdn_shift` on wide vocab `V = 64` (2 OVs instead of 64!)
    src_od = """(hybrid (n 8) (in 64) (out 64) (readout all)
      (define v (vote (= in 0) (vec 3 7 15) 1.0))
      (prev v))"""
    lst_od = compile_program(src_od)
    st_od = simplify.listing_stats(lst_od)
    assert lst_od.d <= 4 and st_od["ov"] <= 4 and st_od["mlp"] == 0
    v_od = verify_compiled(src_od, lst_od, n_samples=128)
    assert v_od["max_logit_diff"] < 0.01


def test_large_batch_numerical_accuracy():
    """High-sample (`n = 1024`/`4096`) float32 numerical accuracy & PyTorch equivalence checks."""
    checks = [
        ("argoutlier", 6, "(btga (n 6) val (out 6) (readout last) bidirectional ape (-> x (- (mean x)) (abs) (argmax-of pos)))", 0.999, 1024),
        ("2nd_argmax", 8, "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 2 x))", 0.997, 4096),
        ("window_argmax", 8, "(btga (n 8) val (out 8) (readout all) bidirectional ape (window-argmax 3 x))", 0.9995, 4096),
        ("argmax", 8, "(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))", 0.999, 4096),
        ("running_max", 8, "(hybrid (n 8) val (out real) (readout all) (max-of x))", 0.9999, 4096),
        ("rank", 6, "(btga (n 6) val (out 6) (readout all) bidirectional ape (rank x))", 0.993, 4096),
        ("argmedian", 5, "(btga (n 5) val (out 5) (readout last) bidirectional ape (kth-largest 3 x))", 0.995, 4096),
        ("median", 5, "(btga (n 5) val (out real) (readout last) bidirectional ape (attend (j) (if (= (at j (rank (- x))) 2) 0 -inf) (at j x)))", 0.993, 4096),
    ]
    for name, seq_len, src, min_sc, n_samples in checks:
        prog = shrdlu.parse_program(src)
        lst = compile_program(prog)
        back = asm.parse(asm.format_listing(lst))
        model = asm.assemble(back, name).eval()
        g = tasks.step_generator(3, 0)
        x = torch.randn(n_samples, seq_len, generator=g)
        ev = shrdlu.eval_program(prog, x)
        run = asm.interpret(back, x, dtype=torch.float32)
        with torch.no_grad():
            y_m = model(x)
        assert torch.allclose(y_m, run.logits, atol=2e-2, rtol=1e-3), f"{name}: float32 PyTorch vs interpret drift"
        if prog.out_kind == "real":
            yv = ev.preds.float().reshape(-1)
            mv = run.logits.float().reshape(-1)
            r2 = float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
            assert r2 >= min_sc, f"{name}: R2={r2:.4f} < {min_sc}"
        else:
            assert torch.equal(y_m.argmax(-1), run.logits.argmax(-1)), f"{name}: PyTorch vs interpret argmax diff"
            acc = float((run.logits.argmax(-1) == ev.preds).float().mean().item())
            assert acc >= min_sc, f"{name}: acc={acc:.4f} < {min_sc}"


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


    # 8. 2D circle `rotate` and 3-layer 0-MLP `kth-largest 3`
    src_rot = "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (% (+ pos 2) n)))"
    lst_rot = compile_program(src_rot)
    assert lst_rot.d == 5 and simplify.listing_stats(lst_rot)["units"] == 7
    assert verify_compiled(src_rot, lst_rot)["agree"] == 1.0

    src_k3 = "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 3 x))"
    lst_k3 = compile_program(src_k3)
    assert lst_k3.n_layers == 3 and simplify.listing_stats(lst_k3)["mlp"] == 0
    assert verify_compiled(src_k3, lst_k3, n_samples=256)["agree"] >= 0.97


# --- 5. Error handling & file helper -------------------------------------------------------------

def test_compile_errors_and_compile_file(tmp_path):
    with pytest.raises(CompileError):
        compile_program("(bgdn (n 4) (in 4) (out 4) (readout all) (mean in))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) (in 4) (out 4) (readout all) (prefix-parity (= in 1)))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) val (out 4) (readout all) (prev x))")
    with pytest.raises(CompileError):
        compile_program("(hybrid (n 8) (in 2) (out 2) (readout all) (blocks 1 2) (define d (prefix-sum (if (= in 0) 1 -1))) (prefix-parity (< d 0)))")

    p = tmp_path / "parity.shrdlu"
    p.write_text("(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))\n")
    lst = compile_file(p)
    assert verify_compiled(p.read_text(), lst)["agree"] == 1.0


# --- 6. Anti-FM1/FM2/FM3, Hyperball realism, polish, and roundtrip tests -------------------------

def test_no_fm2_cliffs():
    """Small semantic perturbations must degrade smoothly instead of hitting 3-8x cliffs."""
    # 1. `modadd + 1` (constant offset -> 0 extra units!), `modsub`, and 3-arg `modadd`
    src_m1 = "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (+ (gather in 0) in) 1) 17))"
    lst_m1 = compile_program(src_m1)
    st_m1 = simplify.listing_stats(lst_m1)
    assert lst_m1.d == 6 and st_m1["ov"] == 2 and st_m1["mlp"] == 4 and st_m1["units"] == 8
    assert verify_compiled(src_m1, lst_m1, n_samples=256)["agree"] == 1.0

    src_msub = "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (- in (gather in 0)) 17))"
    lst_msub = compile_program(src_msub)
    st_msub = simplify.listing_stats(lst_msub)
    assert lst_msub.d == 6 and st_msub["ov"] == 2 and st_msub["mlp"] == 4
    assert verify_compiled(src_msub, lst_msub, n_samples=256)["agree"] == 1.0

    src_m3 = "(btga (n 3) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) (+ (gather in 1) in)) 17))"
    lst_m3 = compile_program(src_m3)
    st_m3 = simplify.listing_stats(lst_m3)
    assert lst_m3.d <= 10 and st_m3["ov"] <= 4 and st_m3["mlp"] == 8
    assert verify_compiled(src_m3, lst_m3, n_samples=256)["agree"] == 1.0

    # 2. Arbitrary-k peeling: `kth-largest 4` stays 0-MLP and d = 5 (no cliff at k = 4!)
    src_k4 = "(btga (n 8) val (out 8) (readout last) bidirectional ape (kth-largest 4 x))"
    lst_k4 = compile_program(src_k4)
    st_k4 = simplify.listing_stats(lst_k4)
    assert lst_k4.n_layers == 4 and lst_k4.d == 5 and st_k4["mlp"] == 0
    assert verify_compiled(src_k4, lst_k4, n_samples=512)["agree"] >= 0.98

    # 3. General K-class simplex latch + dynamic Block AttnRes router: `(< in 3)` -> d=4, ov=2, mlp=0
    src_ff3 = "(hybrid (n 8) (in 8) (out 3 none) (readout all) (latch (< in 3) in 'none))"
    lst_ff3 = compile_program(src_ff3)
    st_ff3 = simplify.listing_stats(lst_ff3)
    assert lst_ff3.d == 4 and st_ff3["ov"] == 2 and st_ff3["mlp"] == 0
    assert lst_ff3.readout_router is not None and bool(lst_ff3.readout_router[0].any())
    assert verify_compiled(src_ff3, lst_ff3, n_samples=256)["agree"] == 1.0

    # 4. Wrapped `s3_compose` with dead identity branch `(if (= in 0) in in)` preserves mlp == 1
    src_s3w = """(hybrid (n 8) (in 6) (out 6) (readout all)
      (define g (if (= in 0) in in))
      (scan-group s3-mul g))"""
    lst_s3w = compile_program(src_s3w)
    st_s3w = simplify.listing_stats(lst_s3w)
    assert st_s3w["mlp"] == 1
    assert verify_compiled(src_s3w, lst_s3w, n_samples=256)["agree"] >= 0.995

    # 5. Zero-MLP `bGDN` conv-difference comparison + bilinear XNOR (`2nd_argmax` on n = 3 in pure `bgdn`)
    src_2nd_bgdn = """(bgdn (n 3) val (out 3) (readout last)
      (define c01 (< (prev x 2) (prev x 1)))
      (define c02 (< (prev x 2) x))
      (define c12 (< (prev x 1) x))
      (define is2 (not (= c02 c12)))
      (define is1 (= c01 c12))
      (define is0 (not (= c01 c02)))
      (argmax (vec (real is0) (real is1) (real is2))))"""
    lst_2nd_bgdn = compile_program(src_2nd_bgdn)
    st_2nd_bgdn = simplify.listing_stats(lst_2nd_bgdn)
    assert st_2nd_bgdn["mlp"] == 0
    assert verify_compiled(src_2nd_bgdn, lst_2nd_bgdn, n_samples=512)["agree"] >= 0.98


def test_distribution_free_rank_and_soft_proximity():
    """FM1 check: `rank` and `=~` must not depend on a hardcoded N(0, 1) quantile grid."""
    src_rk = "(btga (n 6) val (out 6) (readout all) bidirectional ape (rank x))"
    prog_rk = shrdlu.parse_program(src_rk)
    lst_rk = compile_program(prog_rk)
    g = torch.Generator().manual_seed(7)
    dists = {
        "N(0,1)": torch.randn(512, 6, generator=g),
        "N(5,2)": torch.randn(512, 6, generator=g) * 2.0 + 5.0,
        "N(-20,3)": torch.randn(512, 6, generator=g) * 3.0 - 20.0,
        "Unif[-10,10]": torch.rand(512, 6, generator=g) * 20.0 - 10.0,
        "Unif[0,1]": torch.rand(512, 6, generator=g),
        "Clustered[0,0.2]": torch.rand(512, 6, generator=g) * 0.2,
    }
    for dname, x in dists.items():
        v = verify_compiled(prog_rk, lst_rk, x)
        assert v["agree"] >= 0.99, f"rank failed on {dname}: {v}"


def test_fm3_bgdn_multiplexing_and_cse():
    """FM3 check: compatible bGDN scans multiplex into 1 head, and duplicate pure expressions CSE."""
    src_mux = "(bgdn (n 8) val (out real) (readout all) (+ (scan 0.5 x) (scan 0.5 (* 2.0 x))))"
    lst_mux = compile_program(src_mux)
    assert simplify.listing_stats(lst_mux)["heads"] == 1
    assert verify_compiled(src_mux, lst_mux, n_samples=256)["r2"] > 0.995

    src_one = "(bgdn (n 8) val (out real) (readout all) (scan 0.5 x))"
    src_dup = "(bgdn (n 8) val (out real) (readout all) (+ (scan 0.5 x) (scan 0.5 x)))"
    lst_one = compile_program(src_one)
    lst_dup = compile_program(src_dup)
    assert simplify.listing_stats(lst_dup)["units"] == simplify.listing_stats(lst_one)["units"]
    assert verify_compiled(src_dup, lst_dup, n_samples=256)["r2"] > 0.995


def test_hyperball_realism_frame_and_polish():
    """Verify exact ||B_h||_F == sqrt(D) across all benchmarks, realistic_frame, and optional polish."""
    for task, _n, _v, src, _min_sc in BENCHMARK_TASKS:
        prog = shrdlu.parse_program(src)
        lst = compile_program(prog)
        diag = realism_diagnostics(lst)
        assert diag["max_B_frob_err"] < 1e-5, f"{task}: ||B_h||_F != sqrt(D): {diag}"
        if prog.out_kind != "real":
            assert diag["max_reads"] <= 24.5, f"{task}: reads scale unnormalized: {diag}"

    # `realistic_frame=True`: exact O(d) rotation removes 1-hot slot coordinates with zero accuracy loss
    src_maj = "(btga (n 7) (in 2) (out 2) (readout last) bidirectional ape (> (* (count (= in 1)) 2) n))"
    lst_rot = compile_program(src_maj, realistic_frame=True, frame_seed=42)
    assert realism_diagnostics(lst_rot)["write_1hot_frac"] == 0.0
    assert realism_diagnostics(lst_rot)["max_B_frob_err"] < 1e-5
    assert verify_compiled(src_maj, lst_rot, n_samples=256)["agree"] == 1.0

    # `polish=True`: frozen-mask Hyperball calibration preserves accuracy and Hyperball invariant
    src_par = "(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"
    lst_pol = compile_program(src_par, polish=True, polish_steps=20)
    assert realism_diagnostics(lst_pol)["max_B_frob_err"] < 1e-5
    assert verify_compiled(src_par, lst_pol, n_samples=256)["agree"] == 1.0


def test_audit_edge_case_regressions():
    """Regressions from independent fresh-eyes audit (CSE UIDs, sints shadowing, alloc padding,
    multi-block bank dropping, SiLU negative monotonicity, mod non-Fourier, ties, and prev pad)."""
    cases = [
        # CSE memory-address reuse across 32 vec-of iterations + int/float kind separation
        ("(btga (n 4) val (out real) (readout last) bidirectional ape (+ (vec-of (i 32) (+ x (real i)))))", "r2", 0.995, None),
        ("(btga (n 4) (in 4) (out 2) (readout all) bidirectional ape (let ((a (if (= in 0) 1.0 0.0))) (< (if (= in 0) 1 0) 1)))", "agree", 1.0, None),
        # Shadowed sints in let
        ("(btga (n 4) (in 4) (out real) (readout all) bidirectional ape (define v (vec 10.0 20.0 30.0 40.0)) (define k 0) (let ((k in)) (ref v k)))", "r2", 0.999, None),
        ("(btga (n 4) (in 4) (out 5) (readout all) bidirectional ape (define k 1) (let ((k in)) (+ k 1)))", "agree", 1.0, None),
        # _alloc padding in local =~, vec =, and cond scalar materialization
        ("(btga (n 6) (in 4) (out 2) (readout all) bidirectional ape (= (vec in 1) (vec 1 in)))", "agree", 1.0, None),
        ("(btga (n 6) (in 4) (out 5) (readout all) bidirectional ape (+ (cond ((= in 0) 1) ((= in 1) 2) (else 3)) 1))", "agree", 1.0, None),
        # Multi-block hybrid partial-bank drop inside block
        ("(hybrid (n 6) val (out real) (readout all) (define m (max-of x)) (define s (prefix-sum m)) (mean s))", "r2", 0.99, None),
        # Shifted negative continuous distribution (no SiLU fold-back)
        ("(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))", "agree", 0.99, torch.randn(256, 8, generator=torch.Generator().manual_seed(9)) - 6.0),
        # Unary/offset/non-Fourier mod
        ("(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ in 1) 17))", "agree", 1.0, None),
        ("(btga (n 2) (in 10) (out 5) (readout last) bidirectional ape (% (+ in 1) 5))", "agree", 1.0, None),
        ("(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (- in) 17))", "agree", 1.0, None),
        ("(btga (n 2) (in 10) (out 5) (readout last) bidirectional ape (% (- in (gather in 0)) 5))", "agree", 1.0, None),
        # K-class latch guard, discrete rank ties, rank+1 shifted, bGDN XNOR/conv-diff edge cases
        ("(hybrid (n 8) (in 8) (out 3 none) (readout all) (define u1 (= in 1)) (latch (or (= in 0) (= in 2)) in 'none))", "agree", 1.0, None),
        ("(btga (n 6) (in 4) (out 6) (readout all) bidirectional ape (rank in))", "agree", 1.0, None),
        ("(btga (n 6) val (out 7) (readout all) bidirectional ape (+ (rank x) 1))", "agree", 0.99, torch.randn(256, 6, generator=torch.Generator().manual_seed(11)) * 3.0 - 20.0),
        ("(bgdn (n 6) (in 2) (out 2) (readout all) (= (prev (= in 1) 1) (= in 1)))", "agree", 1.0, None),
        ("(bgdn (n 6) val (out 2) (readout all) (not (< (prev x 2) (prev x 1))))", "agree", 1.0, None),
        # Superposed prev & if
        ("(btga (n 8) (in 4) (out 4) (readout all) bidirectional ape (prev in 1 0))", "agree", 1.0, None),
        ("(btga (n 6) (in 14) (out 14) (readout all) bidirectional ape (if (< pos 3) in 0))", "agree", 1.0, None),
        # Large-amplitude & multi-scan bGDN multiplexing
        ("(bgdn (n 8) val (out real) (readout all) (scan 0.5 (* 15.0 x)))", "r2", 0.98, None),
    ]
    for src, metric, min_val, x in cases:
        lst = compile_program(src)
        v = verify_compiled(src, lst, x, n_samples=256)
        assert v[metric] >= min_val, f"regression failed for {src}: {v}"


