"""Comprehensive CPU-only test suite for `transpile.py` and `detranspile.py`."""

from __future__ import annotations

from bisect import bisect_right

import pytest
import torch

from tga_algzoo import asm, detranspile, shrdlu, transpile
from tga_algzoo.compile import compile_program
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.transpile import (
    Rule,
    TranspileError,
    apply_rules,
    compile_python,
    d4_mul,
    hist_of,
    opaque_hole,
    quantize,
    s3_mul,
    scale_temp,
    shrdlu_program,
    transpile_to_text,
    z2_add,
)


# ---------------------------------------------------------------------------
# 1. Detranspiler exactness across 16 diverse shrdlu programs (CPU-only)
# ---------------------------------------------------------------------------

_DETRANSPILE_CASES = [
    (
        "prefix_parity", 8, 2,
        "(hybrid (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))",
    ),
    (
        "flip_flop", 8, 8,
        "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))",
    ),
    (
        "since_zero", 8, 4,
        "(hybrid (n 8) (in 4) (out 9) (readout all) causal nope (reset-count (= in 0)))",
    ),
    (
        "induction", 6, 4,
        "(hybrid (n 6) (in 4) (out 5) (readout all) causal nope (kv-get (kv-store (shift 1 in) in) in 'none))",
    ),
    (
        "kv_overwrite", 13, 8,
        """(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
             (define k (shift 2 in))
             (define v (shift 1 in))
             (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))""",
    ),
    (
        "s3_compose", 8, 6,
        "(hybrid (n 8) (in 6) (out 6) (readout all) causal nope (scan-group s3-mul in))",
    ),
    (
        "hist", 6, 4,
        """(btga (n 6) (in 4) (out 7) (readout all)
             (define freq (hist-of in))
             (quantize (* freq n) 6))""",
    ),
    (
        "mode", 6, 4,
        "(hybrid (n 6) (in 4) (out 4) (readout last) causal nope (argmax-vec (mean (one-hot in))))",
    ),
    (
        "sort", 6, 4,
        """(btga (n 6) (in 4) (out 4) (readout all)
             (define cdf (cumsum-vec (mean (one-hot in))))
             (cond ((< pos (* (vec-ref cdf 0) n)) 0)
                   ((< pos (* (vec-ref cdf 1) n)) 1)
                   ((< pos (* (vec-ref cdf 2) n)) 2)
                   (else 3)))""",
    ),
    (
        "2nd_argmax", 8, None,
        """(btga (n 8) val (out 8) (readout last)
             (define rk (rank~ x))
             (define is2 (< 0.5 rk 1.5))
             (fetch (select (key is2)) pos))""",
    ),
    (
        "argoutlier", 6, None,
        """(btga (n 6) val (out 6) (readout last)
             (define mu (mean x))
             (define dev2 (sq (- x mu)))
             (fetch (-select (key dev2)) pos))""",
    ),
    (
        "dyck", 8, 2,
        """(hybrid (n 8) (in 2) (out 3) (readout all) causal nope
             (define bal (prefix-sum (if (= in 0) 1 -1)))
             (define brk (prefix-or~ (< bal 0)))
             (cond (brk 'broken)
                   ((= bal 0) 'balanced)
                   (else 'open)))""",
    ),
    (
        "modadd", 2, 17,
        """(btga (n 2) (in 17) (out 17) (readout last)
             (define a (gather 0 in))
             (% (+ a in) 17))""",
    ),
    (
        "window_argmax", 8, None,
        """(btga (n 8) val (out 8) (readout all)
             (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))""",
    ),
]


@pytest.mark.parametrize(("task", "seq_len", "vocab", "src"), _DETRANSPILE_CASES)
def test_detranspile_exactness_algorithmic(task, seq_len, vocab, src):
    prog = shrdlu.parse_program(src)
    x, _ = sample_batch(task, seq_len, 32, generator=step_generator(17, 0), input_range=vocab)
    res = detranspile.verify_detranspiled(prog, x, atol=1e-5)
    assert res["exact"], f"{task}: agree={res['agree']} max_abs_err={res['max_abs_err']}\n{res['code']}"
    assert res["agree"] == 1.0
    assert res["max_abs_err"] <= 1e-5


def test_detranspile_lm_combine_stage2_and_holes():
    """LM `(combine ...)` with Stage-2 `draft` refinement, `(scale-temp ...)`, and `(?)` holes."""
    src = """
    (hybrid (n 8) (in 8) (out 8) (readout all) causal nope
      (define-rep prep (in? in (0 1)))
      (define ctx (accum~ 0.6 (in? in (2 3))))
      (define past-mem (kv-store (shift 2 in) (shift 1 in)))
      (define draft
        (combine
          (copy (kv-get past-mem in 'none) 1.5)
          (boost prep (out (4 5)) 1.25)
          (suppress (= in 6) (out (0 1)) 0.8)
          (? (in in ctx) (out logits))))
      (define refined
        (combine draft
          (boost (= out 4) (out 5) 0.75)
          (suppress (in? out (0 1)) (out 7) 0.5)
          (? (in in draft) (out logits))))
      (scale-temp refined (if (= in 7) 1.5 1)))
    """
    prog = shrdlu.parse_program(src)
    x = torch.randint(0, 8, (24, 8), generator=torch.Generator().manual_seed(29))
    res = detranspile.verify_detranspiled(prog, x, atol=1e-5)
    assert res["exact"], f"LM combine mismatch: {res['agree']} err={res['max_abs_err']}\n{res['code']}"
    assert "opaque_hole" in res["code"]

    # Also test `harden=True` runs cleanly and produces valid executable Python
    hard_code = detranspile.detranspile(prog, harden=True)
    fn_hard = detranspile.exec_detranspiled(hard_code)
    out_hard = fn_hard(x[0].tolist())
    assert len(out_hard) == 8


def test_detranspile_polysemantic_cond():
    """Polysemantic multi-branch `(cond ...)` with overlapping predicates & arithmetic branches."""
    src = """
    (btga (n 6) (in 6) (out 6) (readout all)
      (define prev-gt (> (shift 1 in) in))
      (define mid (<= 1 pos 4))
      (cond ((and mid (= in 0)) 5)
            ((and (not mid) (in? in (1 2))) 4)
            ((or prev-gt (= in 3)) (% (+ in pos) 6))
            ((< in 2) (+ in 1))
            (else 0)))
    """
    prog = shrdlu.parse_program(src)
    x = torch.randint(0, 6, (32, 6), generator=torch.Generator().manual_seed(31))
    res = detranspile.verify_detranspiled(prog, x, atol=1e-5)
    assert res["exact"], f"polysemantic cond mismatch: {res['agree']} err={res['max_abs_err']}\n{res['code']}"


# ---------------------------------------------------------------------------
# 2. Forward transpiler: Python -> shrdlu -> eval_program -> compile -> etaoin -> PyTorch
# ---------------------------------------------------------------------------

_LM_SRC_SET = frozenset({0, 1})
_LM_TGT_PAIR = (2, 3)
_LM_RULES = [
    Rule(frozenset({0, 1}), (2, 3), 1.5),
    Rule(3, 0, -1.0),
]


@shrdlu_program(arch="hybrid", n=8, vocab=2, out=2, readout="all")
def _py_prefix_parity(tokens):
    parity = False
    outputs = []
    for tok in tokens:
        if tok == 1:
            parity = not parity
        outputs.append(int(parity))
    return outputs


@shrdlu_program(arch="hybrid", n=8, vocab=8, out=3, readout="all")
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


@shrdlu_program(arch="hybrid", n=6, vocab=4, out=5, readout="all")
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


@shrdlu_program(arch="hybrid", n=8, vocab=6, out=6, readout="all")
def _py_s3_compose(tokens):
    state = 0
    outputs = []
    for tok in tokens:
        state = s3_mul(state, tok)
        outputs.append(state)
    return outputs


@shrdlu_program(arch="btga", n=6, vocab=4, out=7, readout="all")
def _py_hist(tokens):
    n = len(tokens)
    freq = hist_of(tokens)
    return [quantize(f * n, 6) for f in freq]


@shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
def _py_lm_rules(tokens):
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
        if tok in _LM_SRC_SET:
            for tgt in _LM_TGT_PAIR:
                logits[tgt] = logits.get(tgt, 0.0) + 1.5
        if tok == 3:
            logits[0] = logits.get(0, 0.0) - 1.0
        outputs.append(logits)
        prev_tok = tok
    return outputs


@shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
def _py_lm_declarative_rules(tokens):
    outputs = []
    for tok in tokens:
        logits = {}
        apply_rules(logits, _LM_RULES, tok)
        logits = scale_temp(logits, 1.5 if tok == 2 else 1.0)
        opaque_hole(inputs=(tok,), out_type="vocab")
        outputs.append(logits)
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


@shrdlu_program(arch="btga", n=2, vocab=17, out=17, readout="last")
def _py_modadd(tokens):
    return [(tokens[0] + tokens[t]) % 17 for t in range(len(tokens))][-1]


@shrdlu_program(arch="btga", n=6, vocab=4, out=4, readout="all")
def _py_reverse(tokens):
    n = len(tokens)
    return [tokens[n - 1 - t] for t in range(n)]


@shrdlu_program(arch="btga", n=8, vocab=None, out=8, readout="all")
def _py_window_argmax(xs):
    n = len(xs)
    return [max((xs[j], j) for j in range(max(0, t - 2), t + 1))[1] for t in range(n)]


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "py_fn", "none_cls", "can_compile"),
    [
        ("prefix_parity", 8, 2, _py_prefix_parity, None, True),
        ("flip_flop", 8, 8, _py_flip_flop, 2, True),
        ("since_zero", 8, 4, _py_since_zero, None, True),
        ("induction", 6, 4, _py_induction, 4, True),
        ("s3_compose", 8, 6, _py_s3_compose, None, False),
        ("hist", 6, 4, _py_hist, None, True),
        ("kv_overwrite", 13, 8, _py_kv_overwrite, None, True),
        ("modadd", 2, 17, _py_modadd, None, True),
        ("reverse", 6, 4, _py_reverse, None, True),
        ("window_argmax", 8, None, _py_window_argmax, None, True),
    ],
)
def test_forward_transpile_eval_compile_and_assemble(task, seq_len, vocab, py_fn, none_cls, can_compile):
    prog = transpile.transpile(py_fn)
    assert shrdlu.check_program(prog) == []

    # Pretty-printed `.shrdlu` text must re-parse cleanly
    text = transpile_to_text(py_fn)
    reparsed = shrdlu.parse_program(text)
    assert shrdlu.check_program(reparsed) == []

    x, y = sample_batch(task, seq_len, 48, generator=step_generator(41, 0), input_range=vocab)

    # 1. Raw Python function agrees with ground truth
    for b in range(8):
        raw_out = py_fn(x[b].tolist())
        if prog.readout == "last":
            got = none_cls if (raw_out is None and none_cls is not None) else int(raw_out)
            assert got == int(y[b].item()), f"{task} raw Python mismatch at b={b}"
        else:
            got_list = [none_cls if (v is None and none_cls is not None) else int(v) for v in raw_out]
            assert got_list == y[b].tolist(), f"{task} raw Python mismatch at b={b}"

    # 2. Transpiled shrdlu `eval_program` agrees with ground truth
    ev = shrdlu.eval_program(prog, x)
    assert (ev.preds == y).all(), f"{task} shrdlu eval mismatch"

    # 3. Compiled `etaoin` listing (`asm.interpret`) + assembled PyTorch model (`asm.assemble`) agree!
    if can_compile:
        prog2, lst = compile_python(py_fn)
        assert shrdlu.check_program(prog2) == []
        run = asm.interpret(lst, x, dtype=torch.float32)
        acc = (run.logits.argmax(-1) == y).float().mean().item()
        min_acc = 0.98 if task == "window_argmax" else 1.0
        assert acc >= min_acc, f"{task}: compiled etaoin acc={acc:.4f} < {min_acc}"

        model = asm.assemble(lst, task).eval()
        with torch.no_grad():
            y_model = model(x)
        assert torch.allclose(y_model, run.logits, atol=1e-3), f"{task}: PyTorch model != etaoin interpret"


def test_forward_transpile_lm_rules_and_compile():
    """LM scoring (`boost`, `suppress`, `copy`, read-before-write `kv-store`) compiles end-to-end."""
    prog, lst = compile_python(_py_lm_rules)
    assert shrdlu.check_program(prog) == []

    x = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(53))
    ev = shrdlu.eval_program(prog, x)

    # Exact float agreement between raw Python dicts and shrdlu.eval_program
    for b in range(8):
        py_rows = _py_lm_rules(x[b].tolist())
        for t in range(6):
            for c in range(4):
                assert abs(ev.value.data[b, t, c].item() - py_rows[t].get(c, 0.0)) < 1e-6

    # Compiled etaoin + assembled PyTorch model execute cleanly and agree with each other
    run = asm.interpret(lst, x, dtype=torch.float32)
    model = asm.assemble(lst, "reverse").eval()
    with torch.no_grad():
        y_m = model(x)
    assert torch.allclose(y_m, run.logits, atol=1e-3)
    assert run.logits.shape == (16, 6, 4)

    # Declarative `Rule` + `apply_rules` + `scale_temp` + `opaque_hole`
    prog_dec = transpile.transpile(_py_lm_declarative_rules)
    assert shrdlu.check_program(prog_dec) == []
    ev_dec = shrdlu.eval_program(prog_dec, x)
    assert ev_dec.has_holes
    for b in range(4):
        py_rows = _py_lm_declarative_rules(x[b].tolist())
        for t in range(6):
            for c in range(4):
                assert abs(ev_dec.value.data[b, t, c].item() - py_rows[t].get(c, 0.0)) < 1e-6


def test_forward_transpile_additional_python_constructs():
    """Verify accum~, chained comparisons, bisect_right, XOR toggle, z2_add/d4_mul, sum/mean, any, if/elif/else."""
    src = """
    CUTS = (0.25, 0.9, 1.8)
    ACTIVE = frozenset({1, 2})

    @shrdlu_program(arch="hybrid", n=6, vocab=4, out=4, readout="all")
    def fn(tokens):
        ema = 0.0
        flag = False
        outputs = []
        for tok in tokens:
            ema = 0.5 * ema + (1.0 if tok in ACTIVE else 0.0)
            flag ^= (tok == 3)
            if flag:
                v = 3
            elif 0.5 < ema < 1.5:
                v = 1
            else:
                v = bisect_right(CUTS, ema)
            outputs.append(v)
        return outputs
    """
    prog = transpile.transpile(src)
    assert shrdlu.check_program(prog) == []
    text = shrdlu.format_program(prog)
    assert "accum~" in text
    assert "toggle" in text
    assert "bin" in text

    # Execute same logic directly in Python and verify exact match with `eval_program`
    x = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(61))
    ev = shrdlu.eval_program(prog, x)
    for b in range(16):
        ema = 0.0
        flag = False
        expected = []
        for tok in x[b].tolist():
            ema = 0.5 * ema + (1.0 if tok in {1, 2} else 0.0)
            flag ^= (tok == 3)
            if flag:
                v = 3
            elif 0.5 < ema < 1.5:
                v = 1
            else:
                v = bisect_right((0.25, 0.9, 1.8), ema)
            expected.append(v)
        assert ev.preds[b].tolist() == expected

    # z2_add group scan compiles cleanly end-to-end; d4_mul evaluates cleanly
    @shrdlu_program(arch="hybrid", n=8, vocab=2, out=2, readout="all")
    def py_z2(tokens):
        st = 0
        out = []
        for tok in tokens:
            st = z2_add(st, tok)
            out.append(st)
        return out

    p_z2, l_z2 = compile_python(py_z2)
    xz, yz = sample_batch("prefix_parity", 8, 32, generator=step_generator(63, 0), input_range=2)
    assert (shrdlu.eval_program(p_z2, xz).preds == yz).all()
    assert (asm.interpret(l_z2, xz).logits.argmax(-1) == yz).all()

    @shrdlu_program(arch="hybrid", n=6, vocab=8, out=8, readout="all")
    def py_d4(tokens):
        st = 0
        out = []
        for tok in tokens:
            st = d4_mul(st, tok)
            out.append(st)
        return out

    p_d4 = transpile.transpile(py_d4)
    xd4 = torch.randint(0, 8, (12, 6), generator=torch.Generator().manual_seed(67))
    ev_d4 = shrdlu.eval_program(p_d4, xd4)
    for b in range(12):
        assert ev_d4.preds[b].tolist() == py_d4(xd4[b].tolist())

    # Comprehension reductions: `sum(...) / n`, `any(...)`, `x ** 2`, `abs`, `min`, `max`
    src_red = """
    @shrdlu_program(arch="btga", n=6, vocab=None, out=1, readout="last")
    def red(xs):
        n = len(xs)
        mu = [sum(xs[j] for j in range(n)) / n for t in range(n)]
        return [min(abs(xs[t] - mu[t]), (xs[t] - mu[t]) ** 2) for t in range(n)][-1]
    """
    p_red = transpile.transpile(src_red)
    assert shrdlu.check_program(p_red) == []
    xr = torch.randn(8, 6, generator=torch.Generator().manual_seed(71))
    ev_red = shrdlu.eval_program(p_red, xr)
    for b in range(8):
        row = xr[b].tolist()
        mu_v = sum(row) / 6.0
        d = row[-1] - mu_v
        exp = min(abs(d), d * d)
        assert abs(ev_red.preds[b].item() - exp) < 1e-5


# ---------------------------------------------------------------------------
# 3. Full round-trip: shrdlu -> detranspile -> Python -> transpile -> shrdlu
# ---------------------------------------------------------------------------

_ROUNDTRIP_CASES = [
    ("prefix_parity", 8, 2, "(hybrid (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))", True),
    ("flip_flop", 8, 8, "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))", True),
    ("since_zero", 8, 4, "(hybrid (n 8) (in 4) (out 9) (readout all) causal nope (reset-count (= in 0)))", True),
    ("induction", 6, 4, "(hybrid (n 6) (in 4) (out 5) (readout all) causal nope (kv-get (kv-store (shift 1 in) in) in 'none))", True),
    ("s3_compose", 8, 6, "(hybrid (n 8) (in 6) (out 6) (readout all) causal nope (scan-group s3-mul in))", False),
    ("hist", 6, 4, "(btga (n 6) (in 4) (out 7) (readout all) (define freq (hist-of in)) (quantize (* freq n) 6))", True),
    ("mode", 6, 4, "(hybrid (n 6) (in 4) (out 4) (readout last) causal nope (argmax-vec (mean (one-hot in))))", True),
    (
        "kv_overwrite", 13, 8,
        """(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
             (define k (shift 2 in))
             (define v (shift 1 in))
             (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))""",
        True,
    ),
    (
        "dyck", 8, 2,
        """(hybrid (n 8) (in 2) (out 3) (readout all) causal nope
             (define bal (prefix-sum (if (= in 0) 1 -1)))
             (define brk (prefix-or~ (< bal 0)))
             (cond (brk 'broken) ((= bal 0) 'balanced) (else 'open)))""",
        False,
    ),
    (
        "modadd", 2, 17,
        """(btga (n 2) (in 17) (out 17) (readout last)
             (define a (gather 0 in))
             (% (+ a in) 17))""",
        True,
    ),
    (
        "sort", 6, 4,
        """(btga (n 6) (in 4) (out 4) (readout all)
             (define cdf (cumsum-vec (mean (one-hot in))))
             (cond ((< pos (* (vec-ref cdf 0) n)) 0)
                   ((< pos (* (vec-ref cdf 1) n)) 1)
                   ((< pos (* (vec-ref cdf 2) n)) 2)
                   (else 3)))""",
        True,
    ),
    (
        "2nd_argmax", 8, None,
        """(btga (n 8) val (out 8) (readout last)
             (define rk (rank~ x))
             (define is2 (< 0.5 rk 1.5))
             (fetch (select (key is2)) pos))""",
        False,
    ),
    (
        "argoutlier", 6, None,
        """(btga (n 6) val (out 6) (readout last)
             (define mu (mean x))
             (define dev2 (sq (- x mu)))
             (fetch (-select (key dev2)) pos))""",
        False,
    ),
    (
        "window_argmax", 8, None,
        """(btga (n 8) val (out 8) (readout all)
             (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))""",
        True,
    ),
    (
        "kv_overflow", 21, 20,
        """(hybrid (n 21) (in 20) (out 10) (readout last) causal nope
             (define prev-k (shift 1 in))
             (- (fetch (select (= in (key prev-k))) in) 10))""",
        True,
    ),
    (
        "induction_attn", 6, 4,
        """(hybrid (n 6) (in 4) (out 5) (readout all) causal nope
             (define prev (shift 1 in))
             (fetch (select (where (= prev (key in)) (key (step-index)))) in 'none))""",
        False,
    ),
]


@pytest.mark.parametrize(("task", "seq_len", "vocab", "src", "check_compile"), _ROUNDTRIP_CASES)
def test_full_roundtrip_shrdlu_detranspile_transpile(task, seq_len, vocab, src, check_compile):
    p_orig = shrdlu.parse_program(src)
    py_code = detranspile.detranspile(p_orig)
    p_rt = transpile.transpile(py_code)
    assert shrdlu.check_program(p_rt) == []

    if task == "induction_attn":
        x = torch.randint(0, vocab, (48, seq_len), generator=torch.Generator().manual_seed(79))
    else:
        x, _ = sample_batch(task, seq_len, 48, generator=step_generator(79, 0), input_range=vocab)
    r_orig = shrdlu.eval_program(p_orig, x).preds
    r_rt = shrdlu.eval_program(p_rt, x).preds
    assert (r_orig == r_rt).all(), (
        f"{task}: round-trip shrdlu mismatch!\n"
        f"ORIG:\n{shrdlu.format_program(p_orig)}\nRT:\n{shrdlu.format_program(p_rt)}"
    )

    if check_compile:
        lst_rt = compile_program(p_rt)
        run_rt = asm.interpret(lst_rt, x, dtype=torch.float32)
        acc = (run_rt.logits.argmax(-1) == r_orig).float().mean().item()
        min_acc = 0.95 if task in ("mode", "window_argmax", "kv_overflow") else 1.0
        assert acc >= min_acc, f"{task}: round-trip compiled acc={acc:.4f} < {min_acc}"


def test_full_roundtrip_hybrid_kv_attn_combine():
    """Round-trip hybrid LM circuit combining kv-store, attention induction, ema~ suppression, rules, holes, and scale-temp."""
    src = """
    (hybrid (n 12) (tokenizer "example/tokenizer") (readout all) causal nope
      (define prev (shift 1 in))
      (define sent-ctx (latch (= in ".") in))
      (define past-mem (kv-store (shift 1 prev) (shift 1 in) 0.99))
      (define logits
        (combine
          (copy     (kv-get past-mem in))
          (copy     (fetch (select (where (= prev (key in)) (key (step-index))))
                           in 'none))
          (suppress (fetch (ema~ 0.3) in))
          (boost    (in? in (" of" " for")) (out (" course" "course")) 0.2)
          (? (in in prev sent-ctx) (out logits))))
      (scale-temp logits (if (= in " ") 1.8 1)))
    """
    p_orig = shrdlu.parse_program(src)
    py_code = detranspile.detranspile(p_orig)
    p_rt = transpile.transpile(py_code)
    assert shrdlu.check_program(p_rt) == []

    vocab_list = [" ", ".", " of", " for", " course", "course", "a", "b"]
    enc = lambda s: [vocab_list.index(s)] if s in vocab_list else [0]
    x = torch.randint(0, len(vocab_list), (16, 12), generator=torch.Generator().manual_seed(83))
    r_orig = shrdlu.eval_program(p_orig, x, encode_token=enc, vocab_size=len(vocab_list))
    r_rt = shrdlu.eval_program(p_rt, x, encode_token=enc, vocab_size=len(vocab_list))
    assert r_rt.has_holes
    assert torch.allclose(r_orig.value.data, r_rt.value.data, atol=1e-6)
    assert (r_orig.preds == r_rt.preds).all()


# ---------------------------------------------------------------------------
# 4. Strict TranspileError rejections (verifying `.lineno` and diagnostics)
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
        "dynamic_division",
        """
        @shrdlu_program(arch="btga", n=8, vocab=None, out=1)
        def bad(xs):
            return [xs[t] / (xs[t] + 1.0) for t in range(len(xs))]
        """,
        4,
        "division",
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
        "unsupported_yield",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            for tok in tokens:
                yield tok
        """,
        5,
        "yield",
    ),
    (
        "unsupported_import",
        """
        @shrdlu_program(arch="hybrid", n=8, vocab=4, out=4)
        def bad(tokens):
            import math
            return tokens
        """,
        4,
        "import",
    ),
]


@pytest.mark.parametrize(("name", "src", "expected_lineno", "substr"), _REJECTION_CASES)
def test_transpile_rejects_unbounded_constructs(name, src, expected_lineno, substr):
    with pytest.raises(TranspileError) as exc_info:
        transpile.transpile(src)
    err = exc_info.value
    assert err.lineno == expected_lineno, f"{name}: got lineno={err.lineno}, expected {expected_lineno} ({err})"
    assert substr in str(err).lower(), f"{name}: expected {substr!r} in {str(err)!r}"


def test_detranspile_hybrid_kv_store_and_post_loop_combine():
    """Post-loop combine with kv-store snapshots and non-identifier rule args stays exact."""
    prog = shrdlu.parse_program("""
    (hybrid (n 6) (in 6) (out 6) (readout all) causal nope
      (define prev (shift 1 in))
      (define mem (kv-store prev in))
      (define m (fetch (select (key in)) in))
      (combine (copy (kv-get mem in 'none)) (boost (= in 0) (1) 0.5) (boost (= m 5) (2) 0.3)))
    """)
    g = torch.Generator().manual_seed(99)
    x = torch.randint(0, 6, (32, 6), generator=g)
    rep = detranspile.verify_detranspiled(prog, x)
    assert rep["exact"], rep
    assert rep["max_abs_err"] < 1e-6


def test_cli_detranspile_and_transpile(tmp_path):
    """CLI `detranspile` and `transpile --compile` smoke test."""
    from tga_algzoo.cli import main as cli_main

    sh_in = tmp_path / "parity.shrdlu"
    py_out = tmp_path / "parity.py"
    sh_out = tmp_path / "parity_rt.shrdlu"
    et_out = tmp_path / "parity.etaoin"
    sh_in.write_text("(hybrid (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))\n")

    cli_main(["detranspile", str(sh_in), "-o", str(py_out)])
    assert py_out.exists()
    cli_main(["transpile", str(py_out), "-o", str(sh_out), "--compile", str(et_out)])
    assert sh_out.exists() and et_out.exists()
    p_rt = shrdlu.parse_program(sh_out.read_text())
    assert shrdlu.check_program(p_rt) == []
    lst = asm.parse(et_out.read_text())
    x, _ = sample_batch("prefix_parity", 8, 32, generator=step_generator(3, 0), input_range=2)
    y_ref = shrdlu.eval_program(shrdlu.parse_program(sh_in.read_text()), x).value.data.long()
    y_et = asm.interpret(lst, x).logits.argmax(-1)
    assert torch.equal(y_ref, y_et)

