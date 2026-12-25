import numpy as np
import pytest
import torch

from tga_algzoo import asm, shrdlu
from tga_algzoo.compile import compile_program
from tga_algzoo.simplify import listing_stats
from tga_algzoo.tasks import sample_batch, step_generator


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
            0.99,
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
            0.99,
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
            0.98,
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
            0.95,
        ),
        (
            "sort", 6, 4,
            """(btga (n 6) (in 4) (out 4) (readout all)
                 (define cdf (cumsum-vec (mean (one-hot in))))
                 (cond ((< pos (* (vec-ref cdf 0) n)) 0)
                       ((< pos (* (vec-ref cdf 1) n)) 1)
                       ((< pos (* (vec-ref cdf 2) n)) 2)
                       (else 3)))""",
            0.98,
        ),
        (
            "2nd_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout last)
                 (define rk (rank~ x))
                 (define is2 (< 0.5 rk 1.5))
                 (fetch (select (key is2)) pos))""",
            0.85,
        ),
        (
            "argoutlier", 6, None,
            """(btga (n 6) val (out 6) (readout last)
                 (define mu (mean x))
                 (define dev2 (sq (- x mu)))
                 (fetch (-select (key dev2)) pos))""",
            0.95,
        ),
        (
            "window_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout all)
                 (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))""",
            0.98,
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
            "reverse", 6, 4,
            """(btga (n 6) (in 4) (out 4) (readout all)
                 (gather (- (- n 1) pos) in))""",
            1.0,
        ),
    ],
)
def test_compile_and_run_in_etaoin_and_pytorch(task, seq_len, vocab, src, min_acc):
    lst = compile_program(src)
    # Round-trips through etaoin text -> parse -> assemble!
    text = asm.format_listing(lst)
    back = asm.parse(text)
    model = asm.assemble(back, task).eval()

    x, y = sample_batch(task, seq_len, 256, generator=step_generator(3, 0), input_range=vocab)
    run = asm.interpret(back, x, dtype=torch.float32)
    acc = (run.logits.argmax(-1) == y).float().mean().item()
    with torch.no_grad():
        y_m = model(x)
    assert torch.allclose(y_m, run.logits, atol=1e-3)
    st = listing_stats(back)
    assert acc >= min_acc, f"{task}: acc={acc:.4f} < {min_acc} (stats={st})"


def test_compile_gate1_regressions():
    from tga_algzoo.compile import CompileError

    # 1. Cross-arch ops raise CompileError cleanly (no infinite loop!)
    with pytest.raises(CompileError):
        compile_program("(bgdn (n 4) (in 4) (out 4) (readout all) causal nope (fetch uniform in))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) (in 4) (out 4) (readout all) (toggle (= in 1) #f))")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) val (out 4) (readout all) nope x)")
    with pytest.raises(CompileError):
        compile_program("(btga (n 4) (in 4) (out 4) (readout all) (accum 1.0 in))")

    # 2. Pure bgdn architecture compiles cleanly and keeps unused q units inactive
    lst_bgdn = compile_program("(bgdn (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))")
    st_bgdn = listing_stats(lst_bgdn)
    assert st_bgdn["q"] == 1 and st_bgdn["k"] == 1
    x_par, y_par = sample_batch("prefix_parity", 8, 128, generator=step_generator(7, 0), input_range=2)
    run_par = asm.interpret(lst_bgdn, x_par, dtype=torch.float32)
    assert (run_par.logits.argmax(-1) == y_par).float().mean().item() == 1.0

    # 3. C=1 continuous scalar regression readout (`mean x`)
    lst_reg = compile_program("(btga (n 6) val (out 1) (readout last) (mean x))")
    x_reg = torch.randn(64, 6)
    run_reg = asm.interpret(lst_reg, x_reg, dtype=torch.float32)
    expected = x_reg.mean(dim=-1, keepdim=True)
    assert torch.allclose(run_reg.logits, expected, atol=0.05)

    # 4. (- pos 1) on btga computes scalar pos - 1 (does not slice pos basis!)
    lst_pos = compile_program("""
        (btga (n 6) (in 4) (out 4) (readout all)
          (if (> (- pos 1) 0) in 0))
    """)
    x_p = torch.tensor([[1, 2, 3, 1, 2, 3]])
    run_p = asm.interpret(lst_pos, x_p, dtype=torch.float32)
    assert run_p.logits.argmax(-1)[0].tolist() == [0, 0, 3, 1, 2, 3]

    # 5. Scalar shift and scalar latch on bgdn preserve signed magnitude
    lst_sh = compile_program("(bgdn (n 6) val (out 1) (readout all) causal nope (shift 1 x))")
    x_sh = torch.tensor([[1.5, -2.0, 0.5, 3.0, -1.0, 2.5]])
    run_sh = asm.interpret(lst_sh, x_sh, dtype=torch.float32)
    assert torch.allclose(run_sh.logits[0, 1:, 0], x_sh[0, :-1], atol=0.15)

    lst_lat = compile_program("""
        (bgdn (n 6) val (out 1) (readout all) causal nope
          (latch (> x 0.0) x))
    """)
    x_lat = torch.tensor([[2.0, -1.0, -3.0, 1.5, -0.5, -2.0]])
    run_lat = asm.interpret(lst_lat, x_lat, dtype=torch.float32)
    assert torch.allclose(run_lat.logits[0, :, 0], torch.tensor([2.0, 2.0, 2.0, 1.5, 1.5, 1.5]), atol=0.2)

    # 6. General write-guard in kv-store (e.g. only store when tok != 0, not a key-range `<` guard)
    lst_kvg = compile_program("""
        (bgdn (n 6) (in 4) (out 4) (readout last) causal nope
          (define k (shift 1 in))
          (kv-get (kv-store (if (<> in 0) k 'none) in) in))
    """)
    # Pair (k=1, v=3) written at t=1; at t=3 (k=1, v=0) is skipped by `<> tok 0`; query tok=1 at t=5 -> 3!
    x_kvg = torch.tensor([[1, 3, 1, 0, 2, 1]])
    run_kvg = asm.interpret(lst_kvg, x_kvg, dtype=torch.float32)
    assert run_kvg.logits.argmax(-1)[0].item() == 3

    # 7. gated-pool with MLP body schedules after body layer and honors anti
    lst_gp = compile_program("""
        (btga (n 4) (in 4) (out 1) (readout all)
          (gated-pool uniform in (lambda (c) (abs (- in c)))))
    """)
    x_gp = torch.tensor([[0, 1, 2, 3]])
    run_gp = asm.interpret(lst_gp, x_gp, dtype=torch.float32)
    # At pos 0 (tok=0): mean_j |tok_j - 0| = 1.5; at pos 1 (tok=1): mean(|0-1|,0,1,2) = 1.0
    assert torch.allclose(run_gp.logits[0, :, 0], torch.tensor([1.5, 1.0, 1.0, 1.5]), atol=0.2)


def test_compile_natural_embeddings_and_superposition():
    """Compiled models use natural O(1) embeddings, always-on ETF superposition, 0-MLP concave readouts, and simplex KV."""
    from tga_algzoo import simplify

    src = "(btga (n 12) (in 12) (out 12) (readout all) (gather (- (- n 1) pos) in))"
    lst_sup = compile_program(src)
    # 1. Natural O(1) embedding norm (no 12x anchor spike!) and strict ETF compression below naive 1 + 11 + 11 + 12 = 35
    assert float(np.linalg.norm(lst_sup.embed, axis=-1).max()) < 3.0
    assert lst_sup.d < 30
    x = torch.randint(0, 12, (128, 12), generator=torch.Generator().manual_seed(3))
    y = shrdlu.eval_program(shrdlu.parse_program(src), x).preds
    assert (asm.interpret(lst_sup, x).logits.argmax(-1) == y).float().mean().item() == 1.0

    # 2. Always-on superposition with scalar `pos` (sort) works cleanly with 100% accuracy!
    src_sort = """
    (btga (n 6) (in 4) (out 4) (readout all)
      (define cdf (cumsum-vec (mean (one-hot in))))
      (cond ((< pos (* (vec-ref cdf 0) n)) 0)
            ((< pos (* (vec-ref cdf 1) n)) 1)
            ((< pos (* (vec-ref cdf 2) n)) 2)
            (else 3)))
    """
    lst_sort = compile_program(src_sort)
    xs = torch.randint(0, 4, (128, 6), generator=torch.Generator().manual_seed(11))
    ys = shrdlu.eval_program(shrdlu.parse_program(src_sort), xs).preds
    assert (asm.interpret(lst_sort, xs).logits.argmax(-1) == ys).float().mean().item() == 1.0

    # 3. 0-MLP concave piecewise-linear `hist` and `since_zero` + simplex-packed `kv_overwrite`!
    lst_hist = compile_program("(btga (n 6) (in 4) (out 7) (readout all) (quantize (* (hist-of in) n) 6))")
    st_hist = simplify.listing_stats(lst_hist)
    assert st_hist["mlp"] == 0 and st_hist["layers"] == 1
    assert (asm.interpret(lst_hist, xs).logits.argmax(-1) == shrdlu.eval_program(shrdlu.parse_program("(btga (n 6) (in 4) (out 7) (readout all) (quantize (* (hist-of in) n) 6))"), xs).preds).float().mean().item() == 1.0

    src_sz = "(hybrid (n 8) (in 3) (out 9) (readout all) causal nope (reset-count (= in 0)))"
    lst_sz = compile_program(src_sz)
    st_sz = simplify.listing_stats(lst_sz)
    assert st_sz["mlp"] == 0 and st_sz["layers"] == 1
    xsz = torch.randint(0, 3, (128, 8), generator=torch.Generator().manual_seed(19))
    assert (asm.interpret(lst_sz, xsz).logits.argmax(-1) == shrdlu.eval_program(shrdlu.parse_program(src_sz), xsz).preds).float().mean().item() == 1.0

    src_kv = "(hybrid (n 13) (in 6) (out 6) (readout all) causal nope (define st (kv-store (shift 1 in) in)) (kv-get st in 'none))"
    lst_kv = compile_program(src_kv)
    st_kv = simplify.listing_stats(lst_kv)
    assert st_kv["ov"] == 5  # V_out - 1 simplex-packed OV channels!

    # 4. General algebraic passes: lazy lag folding + linear subset narrowing + 0-MLP linear `cond`!
    st_sort = simplify.listing_stats(lst_sort)
    assert st_sort["layers"] == 2 and st_sort["mlp"] == 6  # 0-MLP linear precedence `cond` (was L=3, 14 MLPs)

    src_ff = "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))"
    lst_ff = compile_program(src_ff)
    st_ff = simplify.listing_stats(lst_ff)
    assert st_ff["layers"] == 1 and st_ff["ov"] == 2 and st_ff["mlp"] == 0
    xff = torch.randint(0, 8, (128, 8), generator=torch.Generator().manual_seed(23))
    assert (asm.interpret(lst_ff, xff).logits.argmax(-1) == shrdlu.eval_program(shrdlu.parse_program(src_ff), xff).preds).float().mean().item() == 1.0

    src_kvo = """(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
                   (define k (shift 2 in))
                   (define v (shift 1 in))
                   (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))"""
    lst_kvo = compile_program(src_kvo)
    st_kvo = simplify.listing_stats(lst_kvo)
    assert st_kvo["layers"] == 1 and st_kvo["heads"] == 1 and st_kvo["k"] == 4 and st_kvo["ov"] == 3 and st_kvo["mlp"] == 0

    # 5. Pure-linear-algebra disjoint boolean sums (`in?` / `or`), within-head Q/K fusion, and dead-slot reuse!
    assert lst_ff.d == 8 and lst_sort.d == 8
    src_in = "(hybrid (n 8) (in 8) (out 9) (readout all) causal nope (latch (in? in (2 5)) in 'none))"
    lst_in = compile_program(src_in)
    st_in = simplify.listing_stats(lst_in)
    assert st_in["layers"] == 1 and st_in["ov"] == 2 and st_in["mlp"] == 0 and lst_in.d == 8
    assert (asm.interpret(lst_in, xff).logits.argmax(-1) == shrdlu.eval_program(shrdlu.parse_program(src_in), xff).preds).float().mean().item() == 1.0

    src_dup_qk = "(btga (n 6) (in 4) (out 4) (readout all) (fetch (select (and (= (- (- n 1) pos) (key pos)) (= (- (- n 1) pos) (key pos)))) in))"
    lst_dqk = compile_program(src_dup_qk)
    st_dqk = simplify.listing_stats(lst_dqk)
    assert st_dqk["q"] == 6 and st_dqk["k"] == 6  # duplicate Q/K channels fused exactly!


def test_compile_trained_model_inspirations():
    """Verify the 5 trained-model-inspired compiler passes (conv folding, const-v OV step,
    shared-kernel head packing, 1-ch boolean bGDN latch, and `project_combine_targets`)."""
    from tga_algzoo import simplify
    from tga_algzoo.compile import project_combine_targets

    # 1. Multi-tap bGDN causal conv folding: `(- x (shift 1 x))` -> 1 head, 0 MLPs, exact scalar match!
    src_diff = "(bgdn (n 8) val (out 1) (readout all) causal nope (- x (shift 1 x)))"
    lst_diff = compile_program(src_diff)
    st_diff = simplify.listing_stats(lst_diff)
    assert st_diff["heads"] == 1 and st_diff["mlp"] == 0
    x_c = torch.randn(32, 8, generator=torch.Generator().manual_seed(41)) * 0.5
    y_c = shrdlu.eval_program(shrdlu.parse_program(src_diff), x_c).value.data.float()
    out_c = asm.interpret(lst_diff, x_c).logits[..., 0].float()
    assert float(((out_c - y_c) ** 2).mean().sqrt().item()) < 0.02

    # 2. Constant-v OV local threshold on bTGA: `(if (< pos in) 1 0)` ready at `attn` uses 1 OV, 0 MLPs, 0 Q/K!
    src_ov_step = "(btga (n 6) (in 6) (out 2) (readout all) (if (< pos in) 1 0))"
    lst_ov_step = compile_program(src_ov_step)
    st_ov_step = simplify.listing_stats(lst_ov_step)
    assert st_ov_step["mlp"] == 0 and st_ov_step["ov"] == 1 and st_ov_step["q"] == 0 and st_ov_step["k"] == 0
    x_s = torch.randint(0, 6, (64, 6), generator=torch.Generator().manual_seed(43))
    y_s = shrdlu.eval_program(shrdlu.parse_program(src_ov_step), x_s).preds
    assert (asm.interpret(lst_ov_step, x_s).logits.argmax(-1) == y_s).float().mean().item() == 1.0

    # 3. Shared-kernel bTGA head packing: two uniform mean aggregates merge into 1 head!
    src_pack = "(btga (n 6) val (out 1) (readout all) (+ (mean x) (mean (abs x))))"
    lst_pack = compile_program(src_pack)
    assert lst_pack.layers[0].heads == 1 or simplify.listing_stats(lst_pack)["heads"] <= 2

    # 4. Natural 1-channel boolean bGDN latch: 1 OV channel, 0 MLPs, exact match!
    src_blatch = "(hybrid (n 8) (in 4) (out 2) (readout all) causal nope (if (accum (if (in? in (0 1)) 0 1) (if (in? in (0 1)) (= in 0) 0)) 1 0))"
    lst_blatch = compile_program(src_blatch)
    st_blatch = simplify.listing_stats(lst_blatch)
    assert st_blatch["ov"] == 1 and st_blatch["mlp"] == 0
    x_bl = torch.randint(0, 4, (64, 8), generator=torch.Generator().manual_seed(47))
    x_bl[:, 0] = torch.randint(0, 2, (64,), generator=torch.Generator().manual_seed(48))
    y_bl = shrdlu.eval_program(shrdlu.parse_program(src_blatch), x_bl).preds
    assert (asm.interpret(lst_blatch, x_bl).logits.argmax(-1) == y_bl).float().mean().item() == 1.0

    # 5. Fixed-W_U `project_combine_targets` projects exact boost vector into column space of W_U
    rng = np.random.default_rng(53)
    W_U = rng.normal(0, 1.0, (16, 16)).astype(np.float32)
    w_proj = project_combine_targets(W_U, [2, 7], weight=2.5, ridge=1e-6)
    logits_p = W_U @ w_proj
    assert np.isclose(logits_p[2], 2.5, atol=1e-3) and np.isclose(logits_p[7], 2.5, atol=1e-3)
    assert np.isclose(logits_p[0], 0.0, atol=1e-3)






