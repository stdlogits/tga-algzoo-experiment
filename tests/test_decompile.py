"""Tests for the derivation-first mechanistic decompiler (`tga_algzoo/decompile.py`)."""

from __future__ import annotations

import os
import re

import pytest
import torch

from tga_algzoo import asm, shrdlu
from tga_algzoo.compile import compile_program
from tga_algzoo.decompile import DecompileConfig, decompile
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "src"),
    [
        ("prefix_parity", 8, 2, "(hybrid (n 8) (in 2) (out 2) (readout all) causal nope (toggle (= in 1) #f))"),
        ("flip_flop", 8, 8, "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))"),
        ("since_zero", 8, 4, "(hybrid (n 8) (in 4) (out 9) (readout all) causal nope (reset-count (= in 0)))"),
        (
            "kv_overwrite", 13, 8,
            """(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
                 (define k (shift 2 in))
                 (define v (shift 1 in))
                 (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))""",
        ),
        (
            "kv_overflow", 21, 20,
            """(hybrid (n 21) (in 20) (out 10) (readout last) causal nope
                 (define prev-k (shift 1 in))
                 (- (fetch (select (= in (key prev-k))) in) 10))""",
        ),
        (
            "induction", 6, 4,
            """(hybrid (n 6) (in 4) (out 5) (readout all) causal nope
                 (kv-get (kv-store (shift 1 in) in) in 'none))""",
        ),
        (
            "argmax", 8, None,
            """(hybrid (n 8) val (out 8) (readout last) causal nope
                 (define pos (step-index))
                 (fetch (select (key x)) pos))""",
        ),
        (
            "hist", 6, 4,
            """(btga (n 6) (in 4) (out 7) (readout all)
                 (define freq (hist-of in))
                 (quantize (* freq n) 6))""",
        ),
        (
            "mode", 6, 4,
            """(hybrid (n 6) (in 4) (out 4) (readout last) causal nope
                 (argmax-vec (mean (one-hot in))))""",
        ),
        (
            "argoutlier", 6, None,
            """(btga (n 6) val (out 6) (readout last)
                 (define mu (mean x))
                 (define dev2 (sq (- x mu)))
                 (fetch (-select (key dev2)) pos))""",
        ),
        (
            "window_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout all)
                 (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))""",
        ),
        (
            "modadd", 2, 17,
            """(btga (n 2) (in 17) (out 17) (readout last)
                 (define a (gather 0 in))
                 (% (+ a in) 17))""",
        ),
        (
            "reverse", 6, 4,
            """(btga (n 6) (in 4) (out 4) (readout all)
                 (gather (- (- n 1) pos) in))""",
        ),
        (
            "hop8", 8, 8,
            """(btga (n 8) (in 8) (out 8) (readout all)
                 (define f2 (gather in in))
                 (define f4 (gather f2 f2))
                 (gather f4 f4))""",
        ),
    ],
)
def test_decompile_compiled_roundtrip(task, seq_len, vocab, src):
    """shrdlu -> etaoin -> shrdlu round-trip with strict DOF compression and zero holes."""
    lst = compile_program(src)
    x, _ = sample_batch(task, seq_len, 256, generator=step_generator(9, 0), input_range=vocab)
    res = decompile(lst, x)

    # Re-parses cleanly and passes static checks (including NoPE pos scoping!)
    parsed = shrdlu.parse_program(res.text)
    assert shrdlu.check_program(parsed) == []
    # No etaoin provenance leakage into the standalone shrdlu text!
    assert not re.search(r"\bL\d+\b|\bOV\b|\bMLP\b|\bALPHA\b|\bBETA\b", res.text)
    # Zero holes, strict DOF compression, and near-exact behavioral agreement!
    assert res.hole_fraction == 0.0, f"{task}: holes={res.hole_fraction}, prov={res.provenance}"
    assert res.stats["program_dof"] < res.stats["bank_dof"]
    assert res.eval_agree is not None and res.eval_agree >= 0.98, f"{task}: agree={res.eval_agree}\n{res.text}"


def test_decompile_random_model_emits_honest_holes():
    """An untrained random model must NOT be hallucinated into symbolic code — it emits (?)."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        task="induction", arch="hybrid", d_model=8, n_heads=2, n_layers=2, mlp_dim=8,
        seq_len=6, input_range=4, readout="all", causal=True, pos_embed=False,
    )
    m = build_model(cfg)
    lst = asm.disassemble(m)
    x = torch.randint(0, 4, (128, 6))
    res = decompile(lst, x)
    assert res.hole_fraction >= 0.80
    assert "(?" in res.text
    assert shrdlu.eval_program(res.program, x).has_holes


@pytest.mark.parametrize(
    ("task", "rel_path"),
    [
        ("prefix_parity", "export/tga-algzoo/prefix_parity/h8_n8/seed0/simplified.etaoin"),
        ("flip_flop", "export/tga-algzoo/flip_flop/h8_n8/seed0/simplified.etaoin"),
        ("kv_overwrite", "export/tga-algzoo/kv_overwrite/h32_n13/seed0/simplified.etaoin"),
        ("mode", "export/tga-algzoo/mode/h8_n6/seed0/simplified.etaoin"),
        ("reverse", "export/tga-algzoo/reverse/h32_n6/seed0/simplified.etaoin"),
        ("hop2", "export/tga-algzoo/hop2/h8_n6/seed2/simplified.etaoin"),
        ("since_zero", "export/tga-algzoo/since_zero/h8_n8/seed0/simplified.etaoin"),
    ],
)
def test_decompile_real_simplified_models(task, rel_path):
    """Real trained & simplified models from export/tga-algzoo decompile cleanly."""
    if not os.path.exists(rel_path):
        pytest.skip(f"{rel_path} not present locally")
    try:
        lst = asm.parse(open(rel_path).read())
    except SyntaxError:
        pytest.skip("stale legacy export file")
    x, _ = sample_batch(task, lst.n, 256, generator=step_generator(5, 0), input_range=lst.vocab)
    res = decompile(lst, x, simplify_first=False)
    parsed = shrdlu.parse_program(res.text)
    assert shrdlu.check_program(parsed) == []
    assert res.eval_agree is not None and res.eval_agree >= 0.96
    assert res.stats["program_dof"] < res.stats["bank_dof"]


def test_decompile_gate2_adversarial_regressions():
    """Adversarial regressions from Gate 2 review."""
    from tga_algzoo.decompile import _collect_refs, _prune_dead_bindings

    # 1. Random 1-layer btga MLP on discrete `tok` (vocab=4) must emit honest holes, NEVER "cleanup"!
    torch.manual_seed(7)
    cfg_r = ModelConfig(
        task="hist", arch="btga", d_model=8, n_heads=2, n_layers=1, mlp_dim=16,
        seq_len=6, input_range=4, readout="all", causal=False, pos_embed=True,
    )
    m_r = build_model(cfg_r)
    lst_r = asm.disassemble(m_r)
    x_r = torch.randint(0, 4, (128, 6))
    res_r = decompile(lst_r, x_r)
    assert res_r.hole_fraction >= 0.85, f"random discrete MLP escaped as non-hole! {res_r.provenance}"
    assert "(?" in res_r.text

    # 2. C=1 continuous scalar regression (`mean x` and `bgdn shift 1 x`)
    lst_reg = compile_program("(btga (n 6) val (out 1) (readout last) (mean x))")
    x_reg = torch.randn(128, 6)
    res_reg = decompile(lst_reg, x_reg)
    assert res_reg.hole_fraction == 0.0
    assert res_reg.eval_agree is not None and res_reg.eval_agree >= 0.97

    lst_sh = compile_program("(bgdn (n 6) val (out 1) (readout all) causal nope (shift 1 x))")
    res_sh = decompile(lst_sh, x_reg)
    assert res_sh.hole_fraction == 0.0
    assert res_sh.eval_agree is not None and res_sh.eval_agree >= 0.97

    # 3. `_collect_refs` preserves variables referenced inside `cond` tests, `bin` cutpoints, and `?`
    refs: set[str] = set()
    _collect_refs(["cond", [["<", "pos", "s0"], 0], ["else", 1]], refs)
    assert "pos" in refs and "s0" in refs
    refs2: set[str] = set()
    _collect_refs(["bin", "s1", ["c0", "c1"]], refs2)
    assert {"s1", "c0", "c1"} <= refs2
    body = _prune_dead_bindings([("pos", ["step-index"]), ("dead", 1)], ["cond", [["<", "pos", 2], 0], ["else", 1]])
    assert any(isinstance(b, list) and b[:2] == ["define", "pos"] for b in body)
    assert not any(isinstance(b, list) and b[:2] == ["define", "dead"] for b in body)

    # 4. Causal btga `argmin-of` (`- (key x)`) must NOT be misclassified as anti-pointer `-select`
    lst_min = compile_program("(btga (n 6) val (out 6) (readout all) causal (fetch (select (- (key x))) pos))")
    x_min = torch.randn(128, 6)
    res_min = decompile(lst_min, x_min)
    assert "-select" not in res_min.text
    assert res_min.eval_agree is not None and res_min.eval_agree >= 0.96

    # 5. Large-vocab (V=100 > max_discrete_table=64) causal induction via observed-pair equality (0 V^2 table!)
    lst_big = compile_program("""
        (btga (n 8) (in 100) (out 100) (readout all) causal
          (define prev (fetch (select (= (- pos 1) (key pos))) in))
          (fetch (select (= in (key prev))) in))
    """)
    # Generate sequences with guaranteed repeated bigrams
    g = torch.Generator().manual_seed(11)
    x_big = torch.randint(0, 100, (128, 8), generator=g)
    x_big[:, 4] = x_big[:, 0]
    x_big[:, 5] = x_big[:, 1]
    res_big = decompile(lst_big, x_big, config=DecompileConfig(max_discrete_table=32))
    assert shrdlu.check_program(res_big.program) == []


def test_unified_decompile_auto_dispatch_and_superposed_compile():
    """Unified S/R/Ledger `decompile()` handles compact and heterogeneous block-routed models with real RelP edges."""
    from test_lm_decompile import _make_heterogeneous_routed_listing

    # 1. Compact superposed compiled `reverse` model decompiles cleanly with real RelP edges!
    src_rev = "(btga (n 6) (in 6) (out 6) (readout all) (gather (- (- n 1) pos) in))"
    lst_sup = compile_program(src_rev)
    x_rev = torch.randint(0, 6, (256, 6), generator=torch.Generator().manual_seed(5))
    res_sup = decompile(lst_sup, x_rev)
    assert res_sup.hole_fraction == 0.0
    assert res_sup.eval_agree is not None and res_sup.eval_agree >= 0.99
    assert len(res_sup.edges) > 0 and all("share" in e and "side" in e for e in res_sup.edges)

    # 2. Heterogeneous block-routed listing flows through the SAME unified `decompile()` with real RelP edges!
    lst_lm = _make_heterogeneous_routed_listing(seed=13)
    x_lm = torch.randint(0, 32, (16, 12), generator=torch.Generator().manual_seed(7))
    res_lm = decompile(lst_lm, x_lm)
    assert "program_dof" in res_lm.stats
    assert res_lm.stats["check_issues"] == []
    assert len(res_lm.edges) > 0 and all("share" in e and "side" in e for e in res_lm.edges)


def test_decompile_simplify_first_end_to_end():
    """`decompile(..., simplify_first=True)` simplifies on train split `[:vs]` then lifts clean shrdlu."""
    src = "(hybrid (n 8) (in 4) (out 4) (readout all) causal nope (shift 1 in))"
    lst = compile_program(src)
    x = torch.randint(0, 4, (32, 8), generator=torch.Generator().manual_seed(5))
    res = decompile(lst, x, simplify_first=True, simplify_kwargs={"max_rounds": 1})
    assert res.stats.get("simplified_first") is True
    assert "simplify_stats" in res.stats
    assert "circuits_by_basis" in res.stats
    assert res.stats["check_issues"] == []
    assert res.eval_agree is not None and res.eval_agree >= 0.99


def test_fused_rep_graph_and_prompt_zooid_decompile():
    """Fused decompiler emits signed `carry`/`steer` `rep_graph` and `decompile_prompt` lifts single-prompt zooid circuits."""
    from test_lm_decompile import _make_heterogeneous_routed_listing
    from tga_algzoo.decompile import decompile_prompt

    # 1. Corpus-level fused decompile produces a valid `rep_graph` with carry/steer edge breakdown!
    src_ind = "(hybrid (n 6) (in 4) (out 5) (readout all) causal nope (kv-get (kv-store (shift 1 in) in) in 'none))"
    lst_ind = compile_program(src_ind)
    x_ind = torch.randint(0, 4, (64, 6), generator=torch.Generator().manual_seed(17))
    res_ind = decompile(lst_ind, x_ind)
    assert res_ind.hole_fraction == 0.0
    assert "nodes" in res_ind.rep_graph and "edges" in res_ind.rep_graph
    assert res_ind.rep_graph["summary"]["n_reps"] >= 1
    assert any("pos_frac" in e for e in res_ind.edges if e["side"] not in ("B", "route"))

    # 2. Prompt-level zooid decompiler works on heterogeneous block-routed models (`B == 1`)!
    lst_lm = _make_heterogeneous_routed_listing(seed=19)
    x_bg = torch.randint(0, 32, (8, 12), generator=torch.Generator().manual_seed(21))
    x_one = x_bg[0]
    p_res = decompile_prompt(lst_lm, x_one, x_bg=x_bg, max_zooids=3)
    assert p_res.stats["pass"] == "prompt"
    assert p_res.stats["check_issues"] == []
    assert shrdlu.check_program(shrdlu.parse_program(p_res.text)) == []
    assert not re.search(r"\bL\d+\b|\bOV\b|\bMLP\b|\bALPHA\b|\bBETA\b", p_res.text)
    assert len(p_res.edges) > 0
    assert "zooids" in p_res.rep_graph and "spine" in p_res.rep_graph
    assert "circuit_margin_drop" in p_res.subcircuit_metrics


def test_multi_doc_diversity_and_spectral_s_lens():
    """`_top_firing_tokens` filters 1-doc repeats under multi-doc batches, and `_spectral_s_read_tokens`
    extracts planted sharp weight classes while rejecting diffuse Gaussian spectra."""
    from tga_algzoo.decompile import _spectral_s_read_tokens, _top_firing_tokens
    import numpy as np

    rng = np.random.default_rng(71)
    B, T = 32, 32
    toks = rng.integers(10, 200, size=(B, T), dtype=np.int64)
    # Token 1 repeats 25 times inside ONLY doc 0 (single-doc stopword artifact!)
    toks[0, :25] = 1
    # Token 2 appears once in each of 12 diverse docs
    for bi in range(1, 13):
        toks[bi, 5] = 2
    act = rng.normal(0.0, 0.05, size=(B, T))
    act[toks == 1] = 5.0
    act[toks == 2] = 4.5
    top = _top_firing_tokens(act, toks, max_tokens=6)
    assert 2 in top
    assert 1 not in top  # rejected by automatic multi-doc `min_docs=3` guard!

    # Spectral S-lens extractor: sharp planted 3-token class vs diffuse Gaussian spectrum
    s_sharp = rng.normal(0.0, 0.1, size=256).astype(np.float64)
    s_sharp[[17, 42, 199]] = [3.8, 3.5, 3.2]
    cls_toks = _spectral_s_read_tokens(s_sharp, max_tokens=6)
    assert set(cls_toks) == {17, 42, 199}

    s_diffuse = rng.normal(0.0, 1.0, size=256).astype(np.float64)
    assert _spectral_s_read_tokens(s_diffuse, max_tokens=6) == []


def test_value_manifold_detector_linear_and_modular():
    """Detector A recovers linear and Fourier-modular digit manifolds in S-space and rejects noise."""
    from tga_algzoo.decompile import _build_ordered_token_families, _detect_value_manifold
    import numpy as np

    vocab = [str(k) for k in range(10)] + [f"w{k}" for k in range(54)]
    dec = lambda i: vocab[i]
    fams = _build_ordered_token_families(len(vocab), dec)
    assert any(f["name"] == "digit" for f in fams)

    rng = np.random.default_rng(101)
    x = rng.integers(0, len(vocab), size=(32, 16), dtype=np.int64)
    # Plant digits frequently across train and val
    x[:, ::2] = rng.integers(0, 10, size=(32, 8), dtype=np.int64)
    x_tr, x_va = x[:16], x[16:]

    # 1. Linear digit manifold
    s_lin = rng.normal(0.0, 0.1, size=len(vocab))
    for k in range(10):
        s_lin[k] = 0.5 * k - 2.0
    act_lin = np.where(x < 10, 0.5 * x - 2.0, 0.0) + rng.normal(0.0, 0.05, size=x.shape)
    res_l = _detect_value_manifold(s_lin, act_lin[:16], act_lin[16:], x_tr, x_va, fams, tlit_fn=lambda i: i)
    assert res_l is not None and res_l["mode"] == "linear" and res_l["family"] == "digit"

    # 2. Modular (mod-3) Fourier digit manifold
    s_mod = rng.normal(0.0, 0.05, size=len(vocab))
    for k in range(10):
        s_mod[k] = 2.0 * np.cos(2.0 * np.pi * k / 3.0)
    act_mod = np.where(x < 10, 2.0 * np.cos(2.0 * np.pi * x / 3.0), 0.0) + rng.normal(0.0, 0.05, size=x.shape)
    res_m = _detect_value_manifold(s_mod, act_mod[:16], act_mod[16:], x_tr, x_va, fams, tlit_fn=lambda i: i)
    assert res_m is not None and res_m["period"] == 3 and res_m["kind"] == "modular-manifold"

    # 3. Diffuse noise returns None
    s_noise = rng.normal(0.0, 1.0, size=len(vocab))
    act_noise = rng.normal(0.0, 1.0, size=x.shape)
    assert _detect_value_manifold(s_noise, act_noise[:16], act_noise[16:], x_tr, x_va, fams, tlit_fn=lambda i: i) is None


def test_decompile_mechanisms_1_to_5_smoke():
    """Fast CPU smoke test for Mechanisms 1–5: `stream_mine.build_rare_unit_batches`,
    `lens.r_read_batch_tensor`, polysemantic `(cond ...)`, `bGDN`/`bTGA` routing, and gated `(if pred cont 0)`."""
    import numpy as np
    from tga_algzoo import decompile as dec_mod, lens, stream_mine

    dev = torch.device("cpu")
    dt = torch.float32

    # 1. `stream_mine.build_rare_unit_batches` packs a rare unit (~0.8% fire rate) into train/val-balanced batches
    d, V, n = 16, 16, 8
    ly0 = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        a_read=np.zeros((1, d), dtype=np.float32),
        b_read=np.zeros((1, d), dtype=np.float32),
        A_log=np.zeros((1,), dtype=np.float32),
        dt_bias=np.zeros((1,), dtype=np.float32),
        q_conv=np.zeros((1, 2, 2), dtype=np.float32),
        k_conv=np.zeros((1, 2, 2), dtype=np.float32),
        v_conv=np.zeros((1, 2, 2), dtype=np.float32),
    )
    ly0.mlp[0, 0, 15] = 4.0
    ly0.mlp[0, 1, 15] = 4.0
    ly0.mlp[0, 2, 14] = 2.0
    lst_rare = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=2,
        embed=np.eye(V, d, dtype=np.float32), pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0], reads=np.eye(V, d, dtype=np.float32) * 2.0,
    )
    g = torch.Generator().manual_seed(211)
    x_stream = torch.randint(0, 15, (96, n), generator=g)
    for di in range(6):
        x_stream[di * 12, 3] = 15
    st = stream_mine.mine_streaming_corpus(lst_rare, x_stream, chunk_size=32, device=dev, dtype=dt)
    batches = stream_mine.build_rare_unit_batches(x_stream, st, 0, max_fire_rate=0.02, batch_docs=16, max_batches=2, seed=0)
    assert len(batches) >= 1
    cov_u, x_b = batches[0]
    assert "L0 MLP 0" in cov_u
    assert x_b.shape == (16, n)
    # Rare token 15 must appear in BOTH train half `[:8]` and held-out half `[8:]`!
    assert bool((x_b[:8] == 15).any()) and bool((x_b[8:] == 15).any())

    # 2. `lens.r_read_batch_tensor` matches row-by-row `r_read` closely on CPU
    lst_ind = compile_program(
        "(hybrid (n 6) (in 4) (out 5) (readout all) causal nope (kv-get (kv-store (shift 1 in) in) in 'none))"
    )
    x_ind = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(213))
    rsl = lens.fit_rs_lenses(lst_ind, x_ind, device=dev, dtype=dt)
    rng = np.random.default_rng(215)
    W_probe = rng.normal(0, 1.0, size=(4, lst_ind.d)).astype(np.float64)
    W_U_t = torch.as_tensor(lst_ind.reads, dtype=dt, device=dev)
    batched_rr = rsl.r_read_batch_tensor(0, "mlp", W_probe, W_U_t).cpu().numpy()
    single_rr = np.stack([rsl.r_read(0, "mlp", W_probe[i], lst_ind.reads) for i in range(4)], axis=0)
    assert np.allclose(batched_rr, single_rr, atol=1e-4, rtol=1e-3)

    # 3. Polysemantic `(cond (p1 1) (p2 2) (else 0))` evaluation & multi-feature OLS held-out R^2
    cond_p = shrdlu.parse_program(
        "(hybrid (n 6) (in 6) (out 6) (readout all) causal nope (cond ((= in 1) 1) ((= in 2) 2) (else 0)))"
    )
    assert shrdlu.check_program(cond_p) == []
    x_c = torch.randint(0, 6, (32, 6), generator=torch.Generator().manual_seed(217))
    ev_c = shrdlu.eval_program(cond_p, x_c)
    y_c = np.where(x_c.numpy() == 1, 3.0, np.where(x_c.numpy() == 2, -2.5, 0.0))
    X_oh = np.stack([(ev_c.value.data.numpy() == 1).astype(np.float64), (ev_c.value.data.numpy() == 2).astype(np.float64)], axis=-1)
    assert dec_mod._heldout_r2_multi(X_oh[:16], y_c[:16], X_oh[16:], y_c[16:]) > 0.999

    # 4. bGDN multi-slot / bTGA routing simulation primitives & fast CPU decompile
    k_s = x_c.numpy()
    v_s = np.roll(k_s, -1, axis=1)
    vals_kv, found_kv = dec_mod._sim_kv_get(k_s, v_s, k_s)
    assert found_kv.all() and vals_kv.shape == k_s.shape
    rc_s = dec_mod._sim_reset_count(k_s == 0)
    assert rc_s.shape == k_s.shape and float(rc_s[k_s == 0].max()) == 0.0
    lw_v, lw_f = dec_mod._sim_last_where(k_s == 1, v_s.astype(np.float64), causal=True)
    assert lw_v.shape == k_s.shape and lw_f.shape == k_s.shape
    sel_v = dec_mod._sim_select_soft_eq(k_s.astype(np.float64), k_s.astype(np.float64), v_s.astype(np.float64), causal=True)
    assert sel_v.shape == k_s.shape

    # 5. Gated continuous `(if pred cont 0)` upgrade detector beats bare predicate on held-out split
    pred_tr = (x_c[:16].numpy() == 1).astype(np.float64)
    pred_va = (x_c[16:].numpy() == 1).astype(np.float64)
    cont_tr = dec_mod._sim_accum_decay(0.7, (x_c[:16].numpy() == 0).astype(np.float64))
    cont_va = dec_mod._sim_accum_decay(0.7, (x_c[16:].numpy() == 0).astype(np.float64))
    a_tr = np.where(pred_tr > 0.5, 2.0 * cont_tr + 0.1, 0.0)
    a_va = np.where(pred_va > 0.5, 2.0 * cont_va + 0.1, 0.0)
    r2_p_tr = dec_mod._heldout_r2_1d(pred_tr, a_tr, pred_tr, a_tr)
    r2_p_va = dec_mod._heldout_r2_1d(pred_tr, a_tr, pred_va, a_va)
    up = dec_mod._find_best_gated_cont_upgrade(
        ("tok", 0, (1,)), pred_tr, pred_va, a_tr, a_va, r2_p_tr, r2_p_va,
        [("ctx0", {"act_tr": cont_tr, "act_va": cont_va, "kind": "real", "layer": 0})],
        b_dof=32, strict_dof=True,
    )
    assert up is not None and up[4] > max(0.95, r2_p_va + 0.05) and up[5] == "ctx0"
    gated_p = shrdlu.parse_program(
        "(hybrid (n 6) (in 6) (out 6) (readout all) causal nope (define-rep c (accum~ 0.7 (= in 0))) (if (= in 1) c 0))"
    )
    assert shrdlu.check_program(gated_p) == []
    assert shrdlu.eval_program(gated_p, x_c[:4]).value.kind == "real"







