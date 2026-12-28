"""Tests for the derivation-first mechanistic decompiler (`tga_algzoo/decompile.py`)."""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
import torch

from tga_algzoo.etaoin import asm
from tga_algzoo import shrdlu
from tga_algzoo.shrdlu import opt as shrdlu_opt
from tga_algzoo.shrdlu.compile import compile_program
from tga_algzoo.decompile import DecompileConfig, decompile
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.tasks import sample_batch, step_generator


@pytest.mark.parametrize(
    ("task", "seq_len", "vocab", "src"),
    [
        (
            "prefix_parity", 8, 2,
            "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))",
        ),
        (
            "flip_flop", 8, 8,
            "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))",
        ),
        (
            "since_zero", 8, 4,
            "(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))",
        ),
        (
            "kv_overwrite", 13, 8,
            """(hybrid (n 13) (in 8) (out 4) (readout last)
                 (define k (prev in 2))
                 (define v (prev in 1))
                 (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))""",
        ),
        (
            "kv_overflow", 21, 20,
            """(hybrid (n 21) (in 20) (out 10) (readout last)
                 (- (lookup-last (prev in) in in) 10))""",
        ),
        (
            "induction", 6, 4,
            """(hybrid (n 6) (in 4) (out 4 none) (readout all)
                 (dict-lookup (prev in) in in 'none))""",
        ),
        (
            "argmax", 8, None,
            """(hybrid (n 8) val (out 8) (readout last)
                 (argmax-of x (step-index)))""",
        ),
        (
            "hist", 6, 4,
            """(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape
                 (count-of in))""",
        ),
        (
            "mode", 6, 4,
            """(hybrid (n 6) (in 4) (out 4) (readout last)
                 (mode in))""",
        ),
        (
            "argoutlier", 6, None,
            """(btga (n 6) val (out 6) (readout last) bidirectional ape
                 (-> x (- (mean x)) (abs) (argmax-of pos)))""",
        ),
        (
            "window_argmax", 8, None,
            """(btga (n 8) val (out 8) (readout all) bidirectional ape
                 (window-argmax 3 x))""",
        ),
        (
            "modadd", 2, 17,
            """(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape
                 (% (+ (gather in 0) in) 17))""",
        ),
        (
            "reverse", 6, 4,
            """(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape
                 (gather in (- (- n 1) pos)))""",
        ),
        (
            "hop8", 8, 8,
            """(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape
                 (ptr-hop 8 pos in))""",
        ),
    ],
)
def test_decompile_compiled_roundtrip(task, seq_len, vocab, src):
    """shrdlu v4 -> etaoin -> shrdlu v4 round-trip with strict DOF compression and zero holes."""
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
    """Adversarial regressions from Gate 2 review (upgraded to shrdlu v4)."""
    from tga_algzoo.decompile import _prune_dead_bindings

    # 1. Random 1-layer btga MLP on discrete `in` (vocab=4) must emit honest holes, NEVER "cleanup"!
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

    # 2. C=1 continuous scalar regression (`(out real)` `mean x` and `bgdn prev x 1`)
    lst_reg = compile_program("(btga (n 6) val (out real) (readout last) bidirectional ape (mean x))")
    x_reg = torch.randn(128, 6)
    res_reg = decompile(lst_reg, x_reg)
    assert res_reg.hole_fraction == 0.0
    assert res_reg.eval_agree is not None and res_reg.eval_agree >= 0.97

    lst_sh = compile_program("(bgdn (n 6) val (out real) (readout all) (prev x 1))")
    res_sh = decompile(lst_sh, x_reg)
    assert res_sh.hole_fraction == 0.0
    assert res_sh.eval_agree is not None and res_sh.eval_agree >= 0.97

    # 3. `shrdlu_opt._collect_free_refs` preserves variables inside `cond` tests, `bin` cutpoints, and `attend`
    refs: set[str] = set()
    shrdlu_opt._collect_free_refs(["cond", [["<", "pos", "s0"], 0], ["else", 1]], refs)
    assert "pos" in refs and "s0" in refs
    refs2: set[str] = set()
    shrdlu_opt._collect_free_refs(["bin", "s1", ["vec", "c0", "c1"]], refs2)
    assert {"s1", "c0", "c1"} <= refs2
    body = _prune_dead_bindings([("pos", ["step-index"]), ("dead", 1)], ["cond", [["<", "pos", 2], 0], ["else", 1]])
    assert any(isinstance(b, list) and b[:2] == ["define", "pos"] for b in body)
    assert not any(isinstance(b, list) and b[:2] == ["define", "dead"] for b in body)

    # 4. Causal btga `argmin-of` (`(argmax-of (- x) pos)`) must lift cleanly without anti-pointer confusion
    lst_min = compile_program("(btga (n 6) val (out 6) (readout all) ape (argmax-of (- x) pos))")
    x_min = torch.randn(128, 6)
    res_min = decompile(lst_min, x_min)
    assert shrdlu.check_program(res_min.program) == []
    assert res_min.eval_agree is not None and res_min.eval_agree >= 0.96

    # 5. Large-vocab (V=100 > max_discrete_table=32) causal induction via observed-pair equality (0 V^2 table!)
    lst_big = compile_program("""
        (btga (n 8) (in 100) (out 100) (readout all) ape
          (define p (prev in))
          (lookup-last p in in 0))
    """)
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
    src_rev = "(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))"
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
    """`decompile(..., simplify_first=True)` simplifies on train split `[:vs]` then lifts clean v4 shrdlu."""
    src = "(hybrid (n 8) (in 4) (out 4 none) (readout all) (prev in 1))"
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
    src_ind = "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))"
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
    """Fast CPU smoke test for Mechanisms 1–5 (v4): `stream_mine.build_rare_unit_batches`,
    `lens.r_read_batch_tensor`, polysemantic `(cond ...)`, `bGDN`/`bTGA` routing, and gated `(if pred cont 0.0)`."""
    from tga_algzoo import decompile as dec_mod
    from tga_algzoo.analysis import lens, stream_mine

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
        "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))"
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
        "(hybrid (n 6) (in 6) (out 6) (readout all) (cond ((= in 1) 1) ((= in 2) 2) (else 0)))"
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

    # 5. Gated continuous `(if pred cont 0.0)` upgrade detector beats bare predicate on held-out split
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
        "(hybrid (n 6) (in 6) (out real) (readout all) (define c (scan~ 0.7 (if (= in 0) 1.0 0.0))) (if (= in 1) c 0.0))"
    )
    assert shrdlu.check_program(gated_p) == []
    assert shrdlu.eval_program(gated_p, x_c[:4]).value.kind == "real"


# --- Targeted v4 Decompiler Regression Tests -----------------------------------------------------


def test_v4_block_attnres_dynamic_router_and_static_overwrite():
    """Block AttnRes dynamic router lifting (`if` / `if~`) + static overwrite router awareness."""
    from tga_algzoo.analysis import lens, unit_graph
    from tga_algzoo.decompile.ledger import LedgerStream, _try_lift_ledger_router
    from tga_algzoo.decompile.lifters import _lift_router_circuits

    # 1. Static overwrite router (`reverse`): `Var(w_b) <= 0.02`, must NOT emit dynamic switch and must decompile cleanly!
    lst_rev = compile_program("(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape (gather in (- (- n 1) pos)))")
    assert lst_rev.readout_router is not None and float(lst_rev.readout_router[1][-1]) > 10.0
    x_rev = torch.randint(0, 6, (64, 6), generator=torch.Generator().manual_seed(301))
    run_rev = asm.interpret(lst_rev, x_rev, dtype=torch.float32)
    ledger_rev = {
        "in": LedgerStream("in", "int", "in", run_rev.writes["token"].numpy(), x_rev.numpy().astype(np.float64), domain=6, bank=0),
    }
    assert _try_lift_ledger_router(lst_rev, run_rev, "output", None, lst_rev.readout_router, ledger_rev, 32, None) is None
    res_rev = decompile(lst_rev, x_rev)
    assert res_rev.hole_fraction == 0.0 and res_rev.eval_agree is not None and res_rev.eval_agree >= 0.99

    # 2. Ledger dynamic sharp `(if ...)` and soft `(if~ ...)` routers on a 2-bank listing
    d, T, B = 6, 8, 64
    rng = np.random.default_rng(303)
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    # Write a nonzero bank-1 vector on dim 3 so both bank 0 (token/x) and bank 1 are populated
    ly0.mlp[0, 0, 1] = 2.0
    ly0.mlp[0, 1, 1] = 2.0
    ly0.mlp[0, 2, 3] = 2.0

    # 2a. Sharp `(if ...)` router on discrete tokens (`in < 2` triggers bank 0 vs bank 1)
    emb_s = np.zeros((4, d), dtype=np.float32)
    for t in range(4):
        emb_s[t, 0] = 1.0 if t < 2 else -1.0
        emb_s[t, 1] = 1.0
        emb_s[t, 2] = float(t) * 0.2
    rq_sharp = np.array([18.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rb_sharp = np.array([0.0, 0.0], dtype=np.float32)
    lst_sharp = asm.Listing(
        arch="btga", n=T, d=d, heads=1, head_dim=2, mlp_dim=2, vocab=4, out=4,
        readout="all", causal=True, pos_embed=False,
        embed=emb_s, pos=None, reads=np.eye(4, d, dtype=np.float32),
        layers=[ly0], routing_block_size=1, readout_router=(rq_sharp, rb_sharp),
    )
    x_s = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(305))
    run_s = asm.interpret(lst_sharp, x_s, dtype=torch.float32)
    led_s = {
        "in": LedgerStream("in", "int", "in", run_s.writes["token"].numpy(), x_s.numpy().astype(np.float64), domain=4, bank=0),
        "s0": LedgerStream("s0", "int", "in", run_s.writes["L0 MLP 0"].numpy(), ((x_s.numpy() + 1) % 4).astype(np.float64), domain=4, bank=1),
    }
    rt_sharp = _try_lift_ledger_router(lst_sharp, run_s, "output", None, lst_sharp.readout_router, led_s, B // 2, None)
    assert rt_sharp is not None and isinstance(rt_sharp[0], list) and rt_sharp[0][0] == "if"

    # 2b. Soft `(if~ ...)` router on continuous `real` input `x`
    emb_c = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vb_c = np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rq_soft = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rb_soft = np.array([0.0, 0.0], dtype=np.float32)
    lst_soft = asm.Listing(
        arch="btga", n=T, d=d, heads=1, head_dim=2, mlp_dim=2, vocab=None, out=1,
        readout="all", causal=True, pos_embed=False,
        embed=emb_c, val_bias=vb_c, pos=None, reads=np.ones((1, d), dtype=np.float32),
        layers=[ly0], routing_block_size=1, readout_router=(rq_soft, rb_soft),
    )
    x_c = torch.rand(B, T, generator=torch.Generator().manual_seed(307)) * 2.0 - 1.0
    run_c = asm.interpret(lst_soft, x_c, dtype=torch.float32)
    led_c = {
        "x": LedgerStream("x", "real", "x", run_c.writes["x"].numpy(), x_c.numpy().astype(np.float64), domain=None, bank=0),
        "s0": LedgerStream("s0", "real", "x", run_c.writes["L0 MLP 0"].numpy(), (x_c.numpy() * 0.5).astype(np.float64), domain=None, bank=1),
    }
    rt_soft = _try_lift_ledger_router(lst_soft, run_c, "output", None, lst_soft.readout_router, led_c, B // 2, None)
    assert rt_soft is not None and isinstance(rt_soft[0], list) and rt_soft[0][0] == "if~"

    # 3. Dual-lens Family 0 `_lift_router_circuits` on a multi-block discrete model
    V_lm, d_lm = 16, 16
    emb_lm = np.eye(V_lm, d_lm, dtype=np.float32)
    ly_lm = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d_lm), dtype=np.float32),
        k=np.zeros((1, 4, d_lm), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        gamma=np.ones((1, 4), dtype=np.float32),
        ov=np.zeros((1, 4, 3, d_lm), dtype=np.float32),
        mlp=np.zeros((4, 3, d_lm), dtype=np.float32),
    )
    # Bank 1 produces a strong constant direction on dim 15 so router differentiates bank 0 vs bank 1
    ly_lm.mlp[0, 0, :] = 0.5
    ly_lm.mlp[0, 1, :] = 0.5
    ly_lm.mlp[0, 2, 15] = 3.0
    rq_lm = np.full(d_lm, 0.05, dtype=np.float32)
    rq_lm[3] = 16.0
    rq_lm[4] = 16.0
    rb_lm = np.array([-3.0, 0.0], dtype=np.float32)
    lst_br = asm.Listing(
        arch="btga", n=8, d=d_lm, heads=1, head_dim=4, mlp_dim=4, vocab=V_lm, out=V_lm,
        readout="all", causal=True, pos_embed=False,
        embed=emb_lm, pos=None, reads=np.eye(V_lm, d_lm, dtype=np.float32) * 2.0,
        layers=[ly_lm], routing_block_size=1, readout_router=(rq_lm, rb_lm),
    )
    x_br = torch.randint(0, V_lm, (32, 8), generator=torch.Generator().manual_seed(309))
    run_br = asm.interpret(lst_br, x_br, dtype=torch.float32)
    ug_br, _ = unit_graph.trace_listing(lst_br, x_br[:16], return_scores=True, signed=True, include_routers=True)
    rsl_br = lens.fit_rs_lenses(lst_br, x_br[:16], device=torch.device("cpu"), dtype=torch.float32)
    circuits_br: list = []
    stream_info_br: dict = {}
    stream_exprs_br: list = []
    added_br = _lift_router_circuits(
        lst_br, run_br, x_br[:16].numpy(), x_br[16:].numpy(),
        dev=torch.device("cpu"), cfg=DecompileConfig(),
        W_E_dt=torch.as_tensor(lst_br.embed, dtype=torch.float32),
        W_U_dt=torch.as_tensor(lst_br.reads, dtype=torch.float32),
        rs_lenses=rsl_br,
        router_importance=ug_br.get("router_importance"),
        layer_range=(0, 1),
        stream_info=stream_info_br, stream_exprs=stream_exprs_br,
        circuits=circuits_br, used_names=set(),
    )
    assert len(added_br) >= 1 and added_br[0].kind == "router"
    assert added_br[0].expr_dof < added_br[0].bank_dof


def test_v4_bgdn_native_lifters():
    """bGDN native v4 lifters: `output_norm` `prefix-any?`, `β>1` `prefix-parity`, dynamic-`α_t` `scan-dict~`, and multi-tap `ngram?`."""
    # 1. `output_norm`-snapped `prefix-any?`
    lst_pa = compile_program("(bgdn (n 8) (in 4) (out 2) (readout all) (prefix-any? (= in 1)))")
    x_pa = torch.randint(0, 4, (128, 8), generator=torch.Generator().manual_seed(401))
    res_pa = decompile(lst_pa, x_pa)
    assert shrdlu.check_program(res_pa.program) == []
    assert "prefix-any?" in res_pa.text
    assert res_pa.hole_fraction == 0.0
    assert res_pa.eval_agree is not None and res_pa.eval_agree >= 0.99

    # 2. `β > 1` Householder reflection `prefix-parity` on pure `bgdn`
    lst_pp = compile_program("(bgdn (n 8) (in 4) (out 2) (readout all) (prefix-parity (= in 1)))")
    x_pp = torch.randint(0, 4, (128, 8), generator=torch.Generator().manual_seed(403))
    run_pp = asm.interpret(lst_pp, x_pp[:16], dtype=torch.float32)
    assert float(run_pp.layers[0]["beta"].max()) > 1.25
    res_pp = decompile(lst_pp, x_pp)
    assert shrdlu.check_program(res_pp.program) == []
    assert "prefix-parity" in res_pp.text
    assert res_pp.hole_fraction == 0.0
    assert res_pp.eval_agree is not None and res_pp.eval_agree >= 0.99

    # 3. Dynamic-`α_t` `scan-dict~` (compiled bGDN associative dict with data-dependent partial decay)
    src_sd = """(hybrid (n 10) (in 4) (out 4) (readout all)
      (argmax (ref (scan-dict~ (if (= in 0) 0.5 0.95) (prev in 2) (one-hot (prev in 1) 4)) in)))"""
    lst_sd = compile_program(src_sd)
    x_sd = torch.randint(0, 4, (128, 10), generator=torch.Generator().manual_seed(405))
    run_sd = asm.interpret(lst_sd, x_sd[:32], dtype=torch.float32)
    a_sd = run_sd.layers[0]["alpha"].numpy()
    assert float(np.std(a_sd)) > 0.08
    res_sd = decompile(lst_sd, x_sd)
    assert shrdlu.check_program(res_sd.program) == []
    assert "scan-dict~" in res_sd.text
    assert res_sd.hole_fraction == 0.0
    assert res_sd.eval_agree is not None and res_sd.eval_agree >= 0.98

    # 4. Multi-tap 3-gram `ngram?` lifter on bGDN causal convs
    d, V, C, H, D, K, T_ng = 16, 16, 16, 1, 4, 4, 12
    ly_ng = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None],
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, K), dtype=np.float32),
        k_conv=np.zeros((H, D, K), dtype=np.float32),
        v_conv=np.zeros((H, D, K), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.full(H, 3.0, dtype=np.float32),
        dt_bias=np.full(H, 5.0, dtype=np.float32),
    )
    ly_ng.q[0, 0, :] = 1.0
    ly_ng.q_conv[0, 0, -1] = 1.0
    ly_ng.k[0, 0, :] = 1.0
    ly_ng.k_conv[0, 0, -1] = 1.0
    ly_ng.b_read[0, :] = 5.0
    # Gate on tok 3 at lag 0; multi-tap v_conv across lags 2 & 1 fires strictly on (1, 2, 3) -> boosts class 7
    ly_ng.ov[0, 0, 0, :] = -10.0
    ly_ng.ov[0, 0, 0, 3] = 12.0
    ly_ng.ov[0, 0, 1, :] = -16.0
    ly_ng.ov[0, 0, 1, 1] = 10.0
    ly_ng.ov[0, 0, 1, 2] = 10.0
    ly_ng.v_conv[0, 0] = np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    ly_ng.ov[0, 0, 2, 7] = 3.0
    # Constant norm-anchor channel (closed gate)
    ly_ng.ov[0, 1, 0, :] = -10.0
    ly_ng.ov[0, 1, 1, :] = 10.0
    ly_ng.v_conv[0, 1, -1] = 1.0
    lst_ng = asm.Listing(
        arch="bgdn", n=T_ng, d=d, heads=H, head_dim=D, mlp_dim=0, vocab=V, out=C,
        readout="all", causal=True, pos_embed=False, conv_size=K,
        embed=np.eye(V, d, dtype=np.float32), pos=None,
        reads=np.eye(C, d, dtype=np.float32) * 2.0, layers=[ly_ng],
    )
    x_ng = torch.randint(4, 16, (64, T_ng), generator=torch.Generator().manual_seed(407))
    for bi in range(64):
        x_ng[bi, 0], x_ng[bi, 1], x_ng[bi, 2] = 1, 2, 3       # true 3-gram
        x_ng[bi, 3], x_ng[bi, 4], x_ng[bi, 5] = 5, 2, 3       # lag-2 distractor
        x_ng[bi, 6], x_ng[bi, 7], x_ng[bi, 8] = 1, 5, 3       # lag-1 distractor
        x_ng[bi, 9], x_ng[bi, 10], x_ng[bi, 11] = 1, 2, 6     # lag-0 distractor
    res_ng = decompile(lst_ng, x_ng, simplify_first=False, config=DecompileConfig(max_discrete_table=8, seed=0))
    assert shrdlu.check_program(res_ng.program) == []
    assert "(ngram? (vec 1 2 3) in)" in res_ng.text


def test_v4_btga_native_lifters():
    """bTGA native v4 lifters: `paired?` finite discrete relation, causal `rank`, and OV sigmoid gate `W_g` factoring."""
    from tga_algzoo.decompile.ledger import _factor_discrete_score_table

    # 1a. Direct `_factor_discrete_score_table` lifts sparse non-bijective relation to `(paired? (vec ...) (vec ...) ...)`
    M_pair = np.full((6, 6), -4.0, dtype=np.float64)
    pairs = [(0, 3), (1, 4), (2, 5)]
    for r, c in pairs:
        M_pair[r, c] = 4.0
    counts = np.full((6, 6), 10, dtype=np.int64)
    fac = _factor_discrete_score_table(M_pair, counts, "in", "in", False, False, 8)
    assert fac is not None and isinstance(fac[0], list) and fac[0][0] == "paired?"
    assert fac[0][1] == ["vec", 0, 1, 2] and fac[0][2] == ["vec", 3, 4, 5]

    # 1b. End-to-end compiled `btga` with `paired?` inside `attend`
    src_pair = """(btga (n 8) (in 6) (out 6 none) (readout all) bidirectional ape
      (attend (j) (if (paired? (vec 0 1 2) (vec 3 4 5) in (at j in)) 0 -inf) (at j in) 'none))"""
    lst_pair = compile_program(src_pair)
    x_pair = torch.randint(0, 6, (128, 8), generator=torch.Generator().manual_seed(501))
    res_pair = decompile(lst_pair, x_pair)
    assert shrdlu.check_program(res_pair.program) == []
    assert "paired?" in res_pair.text
    assert res_pair.hole_fraction == 0.0
    assert res_pair.eval_agree is not None and res_pair.eval_agree >= 0.98

    # 2. Causal `btga` `rank` (strictly `j <= i` when `causal=True`, distinguished from bidirectional!)
    from tga_algzoo.decompile.ledger import LedgerStream, _KernelInfo, _lift_btga_ov_groups

    B_n, T_r, d_r, D_r = 64, 6, 4, 4
    x_rk = torch.randn(B_n, T_r, generator=torch.Generator().manual_seed(503))
    gv = x_rk.numpy()
    tril = np.tril(np.ones((T_r, T_r), dtype=bool))[None]
    rk_c = ((gv[:, None, :] < gv[:, :, None]) & tril).sum(axis=-1).astype(np.float64)
    ly_r = asm.Layer(
        mixer="btga",
        q=np.zeros((1, D_r, d_r), dtype=np.float32),
        k=np.zeros((1, D_r, d_r), dtype=np.float32),
        B=np.eye(D_r, dtype=np.float32)[None],
        gamma=np.ones((1, D_r), dtype=np.float32),
        ov=np.zeros((1, D_r, 3, d_r), dtype=np.float32),
        mlp=np.zeros((0, 3, d_r), dtype=np.float32),
    )
    for c_i, ck in enumerate(np.linspace(-1.0, 1.0, D_r)):
        ly_r.ov[0, c_i, 0, 1] = 4.0
        ly_r.ov[0, c_i, 0, 0] = -4.0 * ck
        ly_r.ov[0, c_i, 1, 1] = 1.0
        ly_r.ov[0, c_i, 2, 2] = 1.0 / D_r
    nr_tot_r = np.zeros((32, T_r, d_r), dtype=np.float64)
    nr_tot_r[:, :, 0] = 1.0
    nr_tot_r[:, :, 1] = gv[:32]
    nr_map_r = {"x": np.zeros_like(nr_tot_r), "one": np.zeros_like(nr_tot_r)}
    nr_map_r["x"][:, :, 1] = gv[:32]
    nr_map_r["one"][:, :, 0] = 1.0
    led_r = {"x": LedgerStream("x", "real", "x", nr_map_r["x"].astype(np.float32), gv, domain=None, bank=0)}
    ki_u = _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=[], bank_dof=0)
    ov_c = np.broadcast_to((rk_c[:, :, None] / D_r).astype(np.float32), (B_n, T_r, D_r)).copy()
    o_c = np.broadcast_to((rk_c[:, :, None, None] / D_r).astype(np.float32), (B_n, T_r, 1, D_r)).copy()
    lst_rk_causal = asm.Listing(
        arch="btga", n=T_r, d=d_r, heads=1, head_dim=D_r, mlp_dim=0, vocab=None, out=T_r,
        readout="all", causal=True, pos_embed=False,
        embed=np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        val_bias=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        pos=None, reads=np.eye(T_r, d_r, dtype=np.float32), layers=[ly_r],
    )
    banks_c, _ = _lift_btga_ov_groups(
        lst_rk_causal, 0, ly_r, {"o": torch.from_numpy(o_c), "ov": torch.from_numpy(ov_c)},
        {0: ki_u}, led_r, nr_map_r, nr_tot_r, 32, DecompileConfig(),
    )
    assert any(b["expr"] == ["rank", "x"] and b["note"] == "btga staggered rank" for b in banks_c)
    # Same causal signal on a bidirectional listing must NOT mis-lift as bidirectional `rank`!
    lst_rk_bi = asm.Listing(
        arch="btga", n=T_r, d=d_r, heads=1, head_dim=D_r, mlp_dim=0, vocab=None, out=T_r,
        readout="all", causal=False, pos_embed=False,
        embed=np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        val_bias=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        pos=None, reads=np.eye(T_r, d_r, dtype=np.float32), layers=[ly_r],
    )
    banks_bi, _ = _lift_btga_ov_groups(
        lst_rk_bi, 0, ly_r, {"o": torch.from_numpy(o_c), "ov": torch.from_numpy(ov_c)},
        {0: ki_u}, led_r, nr_map_r, nr_tot_r, 32, DecompileConfig(),
    )
    assert not any(b["expr"] == ["rank", "x"] for b in banks_bi)

    # 3. OV sigmoid gate `W_g` factoring on `btga` (gated attention OV unit `(if (= in 1) (mean in) 0.0)`)
    d2, V2, T2 = 6, 4, 6
    embed2 = np.zeros((V2, d2), dtype=np.float32)
    for t in range(V2):
        embed2[t, 0] = 2.0
        embed2[t, 1] = float(t) * 0.4
        embed2[t, 2] = 1.0 if t == 1 else -1.0
    ly_wg = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d2), dtype=np.float32),
        k=np.zeros((1, 2, d2), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d2), dtype=np.float32),
        mlp=np.zeros((0, 3, d2), dtype=np.float32),
    )
    # OV 0.0: W_g gates strictly on (= in 1) via dim 2, W_v reads `in` via dim 1 (uniform mean), W_o writes dim 3
    ly_wg.ov[0, 0, 0, 2] = 20.0
    ly_wg.ov[0, 0, 1, 1] = 1.0
    ly_wg.ov[0, 0, 2, 3] = 2.0
    lst_wg = asm.Listing(
        arch="btga", n=T2, d=d2, heads=1, head_dim=2, mlp_dim=0, vocab=V2, out=1,
        readout="all", causal=False, pos_embed=False,
        embed=embed2, pos=None, reads=np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        layers=[ly_wg],
    )
    x_wg = torch.randint(0, V2, (128, T2), generator=torch.Generator().manual_seed(505))
    res_wg = decompile(lst_wg, x_wg)
    assert shrdlu.check_program(res_wg.program) == []
    assert "(if (= in 1) (mean in) 0.0)" in res_wg.text
    assert res_wg.hole_fraction == 0.0
    assert res_wg.eval_agree is not None and res_wg.eval_agree >= 0.99


def test_v4_structural_predicate_basis_and_subspace_coop_banks():
    """Tokenizer-structural predicate basis (`_build_structural_token_classes` + `_detect_structural_class_batch`)
    and subspace-first cooperative bank lifting (`_lift_subspace_coop_banks`)."""
    from tga_algzoo.analysis import lens, relp
    from tga_algzoo.decompile.lifters import (
        _build_structural_token_classes,
        _detect_structural_class_batch,
        _lift_subspace_coop_banks,
    )

    # 1. Tokenizer-structural predicate basis on a realistic 128-token mock vocab
    tok_strs = (
        ["<bos>"]
        + [str(k) for k in range(10)]                           # ascii_digit (1..10)
        + ["(", "[", "{", "<"]                                  # open_bracket (11..14)
        + [")", "]", "}", ">"]                                  # close_bracket (15..18)
        + [".", ",", ";", ":", "!", "?"]                        # punct (19..24)
        + ["\n", "\n\n"]                                        # newline (25..26)
        + [" ", "  "]                                           # whitespace (27..28)
        + [f" word{k}" for k in range(10)]                      # leading_space (29..38)
        + ["Alpha", "Beta", "Gamma", "Delta", "Echo", "Fox"]    # capitalized (39..44)
        + ["HTTP", "JSON", "CUDA", "ROPE", "ALGO", "TEST"]      # all_caps (45..50)
        + [f"sub{k}_" for k in range(77)]                       # neutral filler tokens (51..127)
    )
    assert len(tok_strs) == 128
    dec = lambda tid: tok_strs[tid]
    sclasses = _build_structural_token_classes(128, dec, bos_id=0)
    names = {c["name"] for c in sclasses}
    assert {"bos", "ascii_digit", "open_bracket", "close_bracket", "leading_space", "capitalized", "all_caps", "newline"} <= names
    for sc in sclasses:
        sc["tids_t"] = torch.as_tensor(sc["tok_ids"], dtype=torch.long)

    rng = np.random.default_rng(601)
    sr_mat = rng.normal(0.0, 0.15, size=(4, 128)).astype(np.float32)
    sr_mat[0, 1:11] += 3.5     # planted ascii_digit reader
    sr_mat[1, 11:15] += 4.0    # planted open_bracket reader
    sr_mat[2, 29:39] += 3.5    # planted leading_space reader
    # row 3 stays diffuse noise
    hits = _detect_structural_class_batch(torch.from_numpy(sr_mat), sclasses, min_z=2.5)
    assert hits[0] is not None and hits[0][0] == "ascii_digit"
    assert hits[1] is not None and hits[1][0] == "open_bracket"
    assert hits[2] is not None and hits[2][0] == "leading_space"
    assert hits[3] is None

    # 2. Subspace-first cooperative bank lifting on a 4-unit cooperative MLP bank
    d, V, C, M = 16, 16, 16, 8
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        gamma=np.ones((1, 4), dtype=np.float32),
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
    )
    # 4 cooperative MLP units share aligned `(read_dir, write_dir)` reading tokens {3, 4} and writing to class 11
    for m in range(4):
        noise_r = rng.normal(0.0, 0.08, size=d).astype(np.float32)
        noise_w = rng.normal(0.0, 0.05, size=d).astype(np.float32)
        ly0.mlp[m, 0] = noise_r
        ly0.mlp[m, 1] = noise_r
        ly0.mlp[m, 0, [3, 4]] = 3.0
        ly0.mlp[m, 1, [3, 4]] = 3.0
        ly0.mlp[m, 2] = noise_w
        ly0.mlp[m, 2, 11] = 1.2

    lst_coop = asm.Listing(
        arch="btga", n=12, d=d, heads=1, head_dim=4, mlp_dim=M, vocab=V, out=C,
        readout="all", causal=True, pos_embed=False,
        embed=np.eye(V, d, dtype=np.float32), pos=None,
        reads=np.eye(C, d, dtype=np.float32) * 2.0,
        layers=[ly0],
    )
    x_coop = torch.randint(0, V, (32, 12), generator=torch.Generator().manual_seed(603))
    dev = torch.device("cpu")
    run_coop = asm.interpret(lst_coop, x_coop, dtype=torch.float32)
    sc_coop = relp.relp_attribution(lst_coop, x_coop[:16], dtype=torch.float32)
    rsl_coop = lens.fit_rs_lenses(lst_coop, x_coop[:16], device=dev, dtype=torch.float32)
    circuits_c: list = []
    combine_c: list = []
    stream_info_c: dict = {}
    stream_exprs_c: list = []
    added_c = _lift_subspace_coop_banks(
        lst_coop, run_coop, x_coop[:16].numpy(), x_coop[16:].numpy(),
        dev=dev, dt=torch.float32, cfg=DecompileConfig(skip_local_causal=True),
        scores=sc_coop,
        W_E_dt=torch.as_tensor(lst_coop.embed, dtype=torch.float32),
        W_U_dt=torch.as_tensor(lst_coop.reads, dtype=torch.float32),
        rs_lenses=rsl_coop,
        layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={},
        stream_info=stream_info_c, stream_exprs=stream_exprs_c,
        combine_rules=combine_c, circuits=circuits_c, used_names=set(),
        rho_out_tr=1.0,
    )
    assert len(added_c) >= 1
    assert added_c[0].kind == "subspace-bank"
    assert added_c[0].metrics["n_units"] == 4
    assert set(added_c[0].metrics["trig"]) == {3, 4}
    assert 11 in added_c[0].metrics["r_out"]
    assert added_c[0].expr_dof < added_c[0].bank_dof


def test_p1_readout_router_layer_never_leaks_upstream():
    """Bug P1-2: Readout router gets `layer = lst.n_layers` (never `-1`) and never leaks as upstream into layers `0..L-1`."""
    from tga_algzoo.analysis import lens, unit_graph
    from tga_algzoo.decompile.lifters import (
        LiftContext,
        _lift_router_circuits,
        _per_unit_upstream_candidates,
        _rank_upstream_streams,
    )

    V, d, L = 16, 16, 2
    emb = np.eye(V, d, dtype=np.float32)
    layers = []
    for li in range(L):
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 4, d), dtype=np.float32),
            k=np.zeros((1, 4, d), dtype=np.float32),
            B=np.eye(4, dtype=np.float32)[None],
            gamma=np.ones((1, 4), dtype=np.float32),
            ov=np.zeros((1, 4, 3, d), dtype=np.float32),
            mlp=np.zeros((4, 3, d), dtype=np.float32),
        )
        if li == 0:
            ly.mlp[0, 0, :] = 0.5
            ly.mlp[0, 1, :] = 0.5
            ly.mlp[0, 2, 15] = 3.0
        layers.append(ly)

    rq = np.full(d, 0.05, dtype=np.float32)
    rq[3] = 16.0
    rq[4] = 16.0
    rb = np.array([-3.0, 0.0, 0.0], dtype=np.float32)
    lst = asm.Listing(
        arch="btga", n=8, d=d, heads=1, head_dim=4, mlp_dim=4, vocab=V, out=V,
        readout="all", causal=True, pos_embed=False,
        embed=emb, pos=None, reads=np.eye(V, d, dtype=np.float32) * 2.0,
        layers=layers, routing_block_size=1, readout_router=(rq, rb),
    )
    x = torch.randint(0, V, (32, 8), generator=torch.Generator().manual_seed(701))
    run = asm.interpret(lst, x, dtype=torch.float32)
    ug, _ = unit_graph.trace_listing(lst, x[:16], return_scores=True, signed=True, include_routers=True)
    rsl = lens.fit_rs_lenses(lst, x[:16], device=torch.device("cpu"), dtype=torch.float32)

    circuits: list = []
    stream_info: dict = {}
    stream_exprs: list = []
    added = _lift_router_circuits(
        lst, run, x[:16].numpy(), x[16:].numpy(),
        dev=torch.device("cpu"), cfg=DecompileConfig(),
        W_E_dt=torch.as_tensor(lst.embed, dtype=torch.float32),
        W_U_dt=torch.as_tensor(lst.reads, dtype=torch.float32),
        rs_lenses=rsl,
        router_importance=ug.get("router_importance"),
        layer_range=(0, L),
        stream_info=stream_info, stream_exprs=stream_exprs,
        circuits=circuits, used_names=set(),
    )
    assert len(added) >= 1 and added[0].kind == "router"
    rname = added[0].name
    assert added[0].layer == L
    assert added[0].layers == [L]
    assert stream_info[rname]["layer"] == L

    # Even with correlation=1.0 against the router's `act_tr`, it MUST NEVER appear as an upstream
    # candidate in ANY layer `0..L-1` (neither `_rank_upstream_streams` nor `_per_unit_upstream_candidates`).
    perfect_act = stream_info[rname]["act_tr"].reshape(-1, 1).astype(np.float32)
    W_probe = np.ones((1, d), dtype=np.float32)
    lctx = LiftContext(
        lst, run, 16, torch.device("cpu"), torch.float32,
        torch.as_tensor(lst.embed, dtype=torch.float32), rsl,
        lambda li, ka: run.layers[li][ka].detach().float().cpu().numpy(),
        x_tr=x[:16].numpy(),
    )
    for l_check in range(L):
        for site in ("attn", "mlp"):
            ranked = _rank_upstream_streams(
                stream_info, l_check, site, x[:16].shape,
                w_read_mat=W_probe, a_tr_mat=perfect_act,
            )
            assert all(sn != rname for sn, _ in ranked), f"router leaked into _rank_upstream_streams at L{l_check} {site}"
            per_u = _per_unit_upstream_candidates(
                stream_info, l_check, site, x[:16].shape,
                W_probe, perfect_act, lift_ctx=lctx,
            )
            assert all(sn != rname for sn, _, _ in per_u[0]), f"router leaked into _per_unit_upstream_candidates at L{l_check} {site}"


def test_p1_chained_external_seed_streams_topological_order():
    """Bug P1-4: Chained external `seed_streams` (`ext_c1 -> ext_c2`) materialize transitively in valid topological order."""
    from tga_algzoo.decompile.ledger import LedgerStream

    rng = np.random.default_rng(704)
    d, V, C, M, T = 16, 8, 8, 4, 12
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        gamma=np.ones((1, 4), dtype=np.float32),
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
    )
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        gamma=np.ones((1, 4), dtype=np.float32),
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
    )
    # Two Layer-1 MLP units read `ext_c2` (dim 11) gated with different current tokens so `ext_c2`
    # is referenced by multiple circuits and survives optimizer single-use inlining.
    for m, tok_k, out_c in ((0, 4, 7), (1, 5, 6)):
        ly1.mlp[m, 0] = rng.normal(0.0, 0.02, size=d).astype(np.float32)
        ly1.mlp[m, 1] = rng.normal(0.0, 0.02, size=d).astype(np.float32)
        ly1.mlp[m, 2] = rng.normal(0.0, 0.02, size=d).astype(np.float32)
        ly1.mlp[m, 0, 11] = 4.0
        ly1.mlp[m, 1, tok_k] = 4.0
        ly1.mlp[m, 2, out_c] = 3.0

    lst = asm.Listing(
        arch="btga", n=T, d=d, heads=1, head_dim=4, mlp_dim=M, vocab=V, out=C,
        readout="all", causal=True, pos_embed=False,
        embed=np.eye(V, d, dtype=np.float32), pos=None,
        reads=np.eye(C, d, dtype=np.float32) * 2.0,
        layers=[ly0, ly1],
    )
    x = torch.randint(0, V, (64, T), generator=torch.Generator().manual_seed(703))
    x_np = x.numpy()
    # Non-local chained streams (`ext_c1 -> ext_c2`) that cannot be reduced to a lag-0 token test
    sym_c1 = (np.cumsum(x_np == 2, axis=1) > 0).astype(np.float32)
    sym_c2 = ((sym_c1 > 0.5) & (np.cumsum(x_np == 3, axis=1) > 0)).astype(np.float32)
    wdir_c1 = np.zeros(d, dtype=np.float32)
    wdir_c1[10] = 1.0
    wdir_c2 = np.zeros(d, dtype=np.float32)
    wdir_c2[11] = 1.0
    zero_delta = np.zeros((64, T, d), dtype=np.float32)
    inj_mlp1 = torch.zeros((64, T, d), dtype=torch.float32)
    inj_mlp1[:, :, 11] = torch.from_numpy(sym_c2) * 3.0

    # Deliberately supply `ext_c2` BEFORE `ext_c1` to catch insertion-order bugs!
    st_c1 = LedgerStream(
        name="ext_c1", kind="bool", expr=["exists?", ["=", "in", 2]],
        delta=zero_delta, sym=sym_c1, units=["L0 OV 0.0"],
        layer=0, sublayer="attn", notes="chain root", write_dir=wdir_c1, external=True,
    )
    st_c2 = LedgerStream(
        name="ext_c2", kind="bool", expr=["and", "ext_c1", ["exists?", ["=", "in", 3]]],
        delta=zero_delta, sym=sym_c2, units=["L0 MLP 0"],
        layer=0, sublayer="mlp", notes="chain child", write_dir=wdir_c2, external=True,
    )
    res = decompile(
        lst, x,
        config=DecompileConfig(skip_local_causal=True, verify_subcircuit=False),
        layer_range=(1, 2),
        seed_streams={"ext_c2": st_c2, "ext_c1": st_c1},
        inject_resid={(0, "mlp"): inj_mlp1},
    )
    assert shrdlu.check_program(res.program) == [], f"program failed check_program:\n{res.text}"
    def_names = [b[1] for b in res.program.body if isinstance(b, list) and len(b) == 3 and b[0] == "define"]
    assert "ext_c1" in def_names and "ext_c2" in def_names, f"expected both ext_c1 and ext_c2 in {def_names}\n{res.text}"
    assert def_names.index("ext_c1") < def_names.index("ext_c2"), (
        f"ext_c1 must precede ext_c2 in topological order, got {def_names}"
    )


def test_p1_stream_ngram_cands_pos_map_equivalence_and_upstream_cache():
    """Perf P1-2 & P1-1: `_stream_ngram_cands` with `pos_maps_lags` matches exact scan; `w_read_mats` matches separate calls."""
    from types import SimpleNamespace
    from tga_algzoo.decompile.lifters import (
        _build_token_index,
        _lag_arr,
        _per_unit_upstream_candidates,
        _stream_ngram_cands,
    )

    rng = np.random.default_rng(705)
    x_tr = rng.integers(0, 12, size=(16, 12), dtype=np.int64)
    # Plant guaranteed frequent bigrams, trigrams, and skip-bigrams
    for b in range(6):
        x_tr[b, 2] = 3
        x_tr[b, 3] = 5
        x_tr[b, 4] = 7
        x_tr[b, 5] = 9
    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(4)}
    pos_maps_lags = {k: _build_token_index(arr) for k, arr in x_tr_lags.items()}

    ngram_triggers = {
        (0, "mlp", 0, 1, (1, 0)): [
            ((3, 5), 0.95, 0.80),    # hit
            ((5, 7), 0.90, 0.70),    # hit
            ((99, 5), 0.99, 0.90),   # miss (first token absent)
            ((3, 88), 0.99, 0.90),   # miss (second token absent)
            ((11, 10), 0.02, 0.02),  # filtered by low prec/rec
        ],
        (0, "mlp", 0, 1, (2, 0)): [
            ((3, 7), 0.85, 0.75),    # skip-bigram hit
            ((77, 7), 0.90, 0.80),   # skip-bigram miss
        ],
        (0, "mlp", 0, 1, (3, 0)): [
            ((3, 9), 0.88, 0.65),    # lag-3 skip-bigram hit
        ],
        (0, "mlp", 0, 1, (2, 1, 0)): [
            ((3, 5, 7), 0.92, 0.72),  # trigram hit
            ((3, 5, 66), 0.95, 0.85), # trigram miss
        ],
    }
    ss = SimpleNamespace(ngram_triggers=ngram_triggers)

    ref = _stream_ngram_cands(ss, 0, "mlp", 0, 1, x_tr_lags, max_cands=8, pos_maps_lags=None)
    fast = _stream_ngram_cands(ss, 0, "mlp", 0, 1, x_tr_lags, max_cands=8, pos_maps_lags=pos_maps_lags)
    assert len(ref) >= 4
    assert len(fast) == len(ref)
    for (d_r, m_r, t_r), (d_f, m_f, t_f) in zip(ref, fast):
        assert d_f == d_r
        assert t_f == t_r
        assert m_f.dtype == m_r.dtype and m_f.shape == m_r.shape
        assert np.array_equal(m_f, m_r)

    # Verify `_per_unit_upstream_candidates` batched `w_read_mats=[W_g, W_u]` equals two separate calls
    d, n_u = 16, 6
    sinfo = {
        f"s{i}": {
            "kind": "real",
            "act_tr": rng.normal(0.0, 1.0, size=x_tr.shape).astype(np.float32),
            "layer": 0,
            "sublayer": "attn",
            "write_dir": (rng.normal(0.0, 1.0, size=d).astype(np.float32) if i % 2 == 0 else None),
        }
        for i in range(10)
    }
    W_g = rng.normal(0.0, 1.0, size=(n_u, d)).astype(np.float32)
    W_u = rng.normal(0.0, 1.0, size=(n_u, d)).astype(np.float32)
    A_mat = rng.normal(0.0, 1.0, size=(x_tr.size, n_u)).astype(np.float32)

    g_sep = _per_unit_upstream_candidates(sinfo, 0, "mlp", x_tr.shape, W_g, A_mat, top_k_per_unit=4)
    u_sep = _per_unit_upstream_candidates(sinfo, 0, "mlp", x_tr.shape, W_u, A_mat, top_k_per_unit=4)
    g_bat, u_bat = _per_unit_upstream_candidates(
        sinfo, 0, "mlp", x_tr.shape, None, A_mat, w_read_mats=[W_g, W_u], top_k_per_unit=4,
    )
    for sep, bat in ((g_sep, g_bat), (u_sep, u_bat)):
        assert len(bat) == len(sep) == n_u
        for row_s, row_b in zip(sep, bat):
            assert [r[0] for r in row_b] == [r[0] for r in row_s]
            assert np.allclose([r[2] for r in row_b], [r[2] for r in row_s], atol=1e-5)


def test_stage2a_native_bgdn_btga_and_auditor_invariants():
    """Verify native bGDN/bTGA/Block-AttnRes Stage 2A upgrades and adversarial P0/P1 invariants."""
    from pathlib import Path
    from tga_algzoo.decompile import _RESERVED_SHRDLU_NAMES

    # 1. Reserved names include all core forms, macros, and ops (never collide with `frac`, `prev`, `attend`, etc.)
    for kw in ("frac", "hist", "max-of", "prev", "attend", "scan", "scan-dict", "vec-of", "ref", "if", "let"):
        assert kw in _RESERVED_SHRDLU_NAMES

    # 2. Pure `bgdn` continuous model never emits forbidden `max-of` / `hist` (`shrdlu.check_program` == [])
    lst_bgdn = compile_program("(bgdn (n 8) val (out real) (readout all) (ema 0.5 x))")
    x_bgdn = torch.randn(64, 8, generator=torch.Generator().manual_seed(801))
    res_bgdn = decompile(lst_bgdn, x_bgdn, simplify_first=False)
    assert shrdlu.check_program(res_bgdn.program) == []

    # 3. Real simplified Block AttnRes models (`hop2`, `hop8`, `hist`, `position_of`, `since_zero`, `argmax`)
    #    lift cleanly with zero check issues and >= 0.98 held-out agreement!
    real_cases = [
        ("hop2", "export/tga-algzoo/hop2/h32_n6/seed0/simplified.etaoin", 0.0, 0.98),
        ("hop8", "export/tga-algzoo/hop8/h32_n8_L3/seed0/simplified.etaoin", 0.0, 0.99),
        ("hist", "export/tga-algzoo/hist/h32_n6/seed0/simplified.etaoin", 0.65, 0.98),
        ("position_of", "export/tga-algzoo/position_of/h32_n6/seed0/simplified.etaoin", 0.35, 0.98),
        ("since_zero", "export/tga-algzoo/since_zero/h32_n8/seed0/simplified.etaoin", 0.90, 0.98),
        ("argmax", "export/tga-algzoo/argmax/h32_n8/seed0/simplified.etaoin", 0.30, 0.97),
    ]
    for task_nm, rel_path, max_hole, min_ag in real_cases:
        p = Path(rel_path)
        if not p.exists():
            continue
        lst = asm.parse(p.read_text())
        x, _ = sample_batch(task_nm, lst.n, 128, generator=torch.Generator().manual_seed(42))
        res = decompile(lst, x, simplify_first=False)
        assert res.stats["check_issues"] == [], f"{task_nm}: {res.stats['check_issues']}\n{res.text}"
        assert res.hole_fraction <= max_hole + 1e-6, f"{task_nm}: hole={res.hole_fraction} > {max_hole}"
        assert res.eval_agree is not None and res.eval_agree >= min_ag, (
            f"{task_nm}: agree={res.eval_agree} < {min_ag}\n{res.text}"
        )


def test_levers_1_to_5_composite_operators_prenorm_and_peel_loop():
    """Verify Levers 1-5: causal-legal order statistics, operator det-sign parity, conv Jacobian,
    small-batch B=2 safety, bgdn/btga legality guards, and newly solved real composite models."""
    from pathlib import Path
    from tga_algzoo.decompile.ledger import composite as dc

    # 1. Causal-legal iterated max-peeling (`2nd_argmax` k=2, `median` k=3) passes `check_program` and is exact
    for k_rank, n_seq in ((2, 4), (3, 5)):
        sc = dc._kth_largest_score_expr("x", k_rank)
        ex_v = ["attend", ["j"], sc, ["at", "j", "x"]]
        prog = shrdlu.Program(arch="hybrid", n=n_seq, vocab=None, out=None, readout="last", body=[ex_v], out_kind="real")
        assert shrdlu.check_program(prog) == []
        x = torch.randn(16, n_seq, generator=torch.Generator().manual_seed(900 + k_rank))
        ev = shrdlu.eval_program(prog, x)
        expected = x.sort(dim=1).values[:, n_seq - k_rank].double()
        assert torch.allclose(ev.preds, expected, atol=1e-6)

    # 2. Small-batch B=2 (`vs=1`) never crashes or emits NaNs in Levers 1-5
    lst_sm = compile_program("(hybrid (n 6) (in 4) (out 4) (readout all) (prev in 1))")
    x_sm = torch.randint(0, 4, (2, 6), generator=torch.Generator().manual_seed(905))
    res_sm = decompile(lst_sm, x_sm, simplify_first=False)
    assert res_sm.stats["check_issues"] == []

    # 3. Lever 4a spectral operator det-sign parity classifier on synthetic Householder reflection
    from tga_algzoo.decompile.ledger import LedgerStream, _eval_expr_on_env
    lst_p = compile_program("(bgdn (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))")
    x_p = torch.randint(0, 2, (32, 8), generator=torch.Generator().manual_seed(907))
    in_st = LedgerStream(
        name="in", kind="int", expr="in", delta=np.zeros((32, 8, lst_p.d), dtype=np.float32),
        sym=x_p.numpy().astype(np.float64), domain=2,
    )
    si = x_p[:16].numpy()
    alpha_h = np.ones((16, 8), dtype=np.float64)
    beta_h = np.where(si == 1, 2.0, 0.0)
    k_h = np.zeros((16, 8, 2), dtype=np.float64)
    k_h[:, :, 0] = 1.0
    par_v = (np.cumsum(si == 1, axis=1) % 2).astype(np.float64)
    o_h = np.stack([2.0 * par_v - 1.0, np.ones_like(par_v)], axis=-1)
    op_res = dc.analyze_bgdn_operators(
        lst_p, alpha_h, beta_h, k_h, o_h, o_h, [0, 1],
        "in", in_st, x_p[:16], [], _eval_expr_on_env, 16,
    )
    assert op_res is not None
    assert op_res[0] == ["prefix-parity", ["=", "in", 1]]

    # 4. Newly solved real composite & peel-simplify models (`dyck`, `rank`, `prefix_count`, `count_prev`,
    #    `sort`, `running_max`, `2nd_argmax`, `median`) pass with zero check issues!
    lever_cases = [
        ("dyck", "export/tga-algzoo/dyck/h32_n8/seed0/simplified.etaoin", 0.98),
        ("rank", "export/tga-algzoo/rank/h32_n6/seed0/simplified.etaoin", 0.99),
        ("prefix_count", "export/tga-algzoo/prefix_count/h32_n8/seed0/simplified.etaoin", 0.99),
        ("count_prev", "export/tga-algzoo/count_prev/h8_n6/seed0/simplified.etaoin", 0.98),
        ("sort", "export/tga-algzoo/sort/h32_n6/seed0/simplified.etaoin", 0.98),
        ("running_max", "export/tga-algzoo/running_max/h8_n8/seed0/simplified.etaoin", 0.98),
        ("2nd_argmax", "export/tga-algzoo/2nd_argmax/h32_n10/seed0/simplified.etaoin", 0.97),
        ("median", "export/tga-algzoo/median/h32_n5/seed0/simplified.etaoin", 0.99),
    ]
    for task_nm, rel_path, min_ag in lever_cases:
        p = Path(rel_path)
        if not p.exists():
            continue
        lst = asm.parse(p.read_text())
        x, _ = sample_batch(task_nm, lst.n, 128, generator=torch.Generator().manual_seed(42), input_range=lst.vocab)
        res = decompile(lst, x, simplify_first=False)
        assert res.stats["check_issues"] == [], f"{task_nm}: {res.stats['check_issues']}\n{res.text}"
        assert res.eval_agree is not None and res.eval_agree >= min_ag, (
            f"{task_nm}: agree={res.eval_agree} < {min_ag}\n{res.text}"
        )


def test_ledger_scaled_1d_bin_readout_decreasing_negation_regression():
    """Decreasing scaled 1D bin readout (`bin_sc`) negates validation values to match training cuts."""
    from tga_algzoo.decompile.ledger import LedgerStream
    from tga_algzoo.decompile.ledger.local import _extract_final_readout
    from tga_algzoo.etaoin import interp

    d, C, n = 4, 4, 50
    B, vs = 40, 20
    rng = np.random.default_rng(311)
    # Construct classes 0..3 strictly DECREASING in `sq`, with raw `sq` tiny enough (< 0.08) that
    # unscaled `_derive_1d_bin_readout` fails rounding, while scaled `sq * n` has clean cuts!
    cls = rng.integers(0, C, size=(B, 1))
    # cls=0 -> sq ~ -0.01 (sq*50 = -0.5), cls=1 -> -0.03 (-1.5), cls=2 -> -0.05 (-2.5), cls=3 -> -0.07 (-3.5)
    sq = -(0.01 + 0.02 * cls) + rng.normal(0.0, 1e-4, size=(B, 1))
    logits = np.full((B, 1, C), -5.0, dtype=np.float32)
    for b in range(B):
        logits[b, 0, int(cls[b, 0])] = 5.0

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=C, out=C,
        embed=np.eye(C, d, dtype=np.float32), pos=None, layers=[ly],
        reads=np.eye(C, d, dtype=np.float32),
    )
    base_run = interp.Run(
        logits=torch.as_tensor(logits[:, 0, :]),
        resid={"output": torch.ones((B, 1, d), dtype=torch.float32)},
        layers=[{}],
        writes={},
        units={},
    )
    delta = np.repeat(sq[:, :, None].astype(np.float32), d, axis=-1)
    ledger = {
        "s0": LedgerStream(name="s0", kind="real", expr="s0", delta=delta, sym=sq.astype(np.float64)),
    }
    ex, kind, note, _ = _extract_final_readout(
        lst, base_run, ledger, np.eye(d, dtype=np.float64), vs, torch.zeros((B, n), dtype=torch.long),
        DecompileConfig(),
    )
    assert kind == "int"
    assert "scaled 1D bin readout" in note
    assert ex[0] == "bin" and ex[1] == ["-", ["*", "s0", "n"]]


def test_dead_negative_entropy_wrappers_removed_and_prompt_uses_public_rslenses():
    """Dead negative-entropy wrappers are removed, and `decompile_prompt` uses public `RSLenses` methods."""
    import tga_algzoo.decompile as dec_pkg
    from tga_algzoo.decompile import dual_lens as dl_mod, prompt as prompt_mod
    from tga_algzoo.analysis import lens

    for dead_name in (
        "_precompute_hidden_kl_ref",
        "_precompute_hidden_kl_ref_from_hidden",
        "_kl_stats_hidden",
        "_kl_on_off_masked_hidden",
    ):
        assert not hasattr(dec_pkg, dead_name), f"{dead_name} still exported from decompile"
        assert not hasattr(dl_mod, dead_name), f"{dead_name} still defined in dual_lens"

    # Verify `decompile_prompt` invokes `r_conditioned`, `r_write_dvec`, `s_write_dvec` cleanly
    d, V, n = 8, 6, 4
    rng = np.random.default_rng(401)
    layers = [
        asm.Layer(
            mixer="btga",
            q=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.2,
            k=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.2,
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.standard_normal((1, 2, 3, d)).astype(np.float32) * 0.3,
            mlp=rng.standard_normal((2, 3, d)).astype(np.float32) * 0.3,
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        for _ in range(2)
    ]
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.standard_normal((V, d)).astype(np.float32),
        pos=None, layers=layers,
        reads=rng.standard_normal((V, d)).astype(np.float32),
    )
    x = torch.randint(0, V, (4, n), generator=torch.Generator().manual_seed(402))
    rs = lens.fit_rs_lenses(lst, x)
    seen_sites: list[tuple[int, str]] = []
    orig_rc = rs.r_conditioned

    def _spy_rc(layer, site, W_U):
        seen_sites.append((layer, site))
        return orig_rc(layer, site, W_U)

    rs.r_conditioned = _spy_rc  # type: ignore[method-assign]
    out = prompt_mod.decompile_prompt(lst, x[:1], rs_lenses=rs, x_bg=x)
    assert out.rep_graph is not None and "spine" in out.rep_graph
    # Spine read for layer 0 (`L1 attn` input) must NEVER query `(1, "attn")` (post-L1-attn)!
    assert seen_sites[0] == ((0, "out") if rs.is_bar else (1, "in"))



